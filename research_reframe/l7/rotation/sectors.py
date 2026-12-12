"""Polars streaming sector index builder for L7 ROTATION (I084 / E067).

Spec: `research_reframe/l7_design/L7_ROTATION_SYNTHESIS_v0.2.md` §1, §5, §10.
- Strictly single-version PIT SW membership (2014 for 2013-2021, 2021 for 2022-2024; NEVER spliced).
- Sector returns weighted by PIT `float_mcap` at `t-1` (strictly lagged weights, zero lookahead).
- Equal-weight sector return included as descriptive only.
- V-auction entry fill price strictly uses 09:31-09:35 VWAP (1m bars), NEVER the open price.
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Sequence

import numpy as np
import polars as pl

from research_reframe.common.reference import SW_MAX_RESEARCH_DATE, attach_sw_members_pit


def _attach_pit_float_mcap_pl(
    stock_df: pl.DataFrame,
    share_capital_df: pl.DataFrame,
    *,
    max_date: dt.date,
) -> pl.DataFrame:
    """Attach strictly PIT `float_shares` (`available_date <= date`) and compute `float_mcap`."""
    cap = (
        share_capital_df.with_columns(
            pl.col("available_date").cast(pl.Date),
            pl.col("float_shares").cast(pl.Float64),
            pl.col("total_shares").cast(pl.Float64),
        )
        .filter(pl.col("available_date") <= pl.lit(max_date))
        .sort(["symbol", "available_date"])
        .unique(subset=["symbol", "available_date"], keep="last", maintain_order=True)
        .select(["symbol", "available_date", "float_shares", "total_shares"])
    )
    df = stock_df.with_columns(pl.col("date").cast(pl.Date)).sort(["symbol", "date"])
    joined = df.join_asof(
        cap,
        left_on="date",
        right_on="available_date",
        by="symbol",
        strategy="backward",
    )
    sh = pl.when(pl.col("float_shares").is_not_null() & (pl.col("float_shares") > 0.0)).then(
        pl.col("float_shares")
    ).otherwise(pl.col("total_shares"))
    return joined.with_columns((pl.col("close").cast(pl.Float64) * sh).alias("float_mcap")).drop(
        ["available_date", "float_shares", "total_shares"]
    )


def build_sector_indices_from_frame(
    stock_df: pl.DataFrame,
    members_df: pl.DataFrame,
    share_capital_df: pl.DataFrame,
    *,
    version: str,
    sector_col: str = "l2_code",
    max_date: dt.date = SW_MAX_RESEARCH_DATE,
) -> pl.DataFrame:
    """Build daily float-mcap-weighted (`t-1` weights) sector indices from a stock 1d frame.

    Required columns in `stock_df`: `symbol`, `date`, `open`, `high`, `low`, `close`, `amount`.
    Optional: `factor` (defaults to 1.0), `ret1` (computed causally from `close * factor` if absent).
    """
    if max_date > SW_MAX_RESEARCH_DATE:
        raise PermissionError(f"max_date={max_date} > {SW_MAX_RESEARCH_DATE}")

    df = stock_df.with_columns(pl.col("date").cast(pl.Date)).filter(pl.col("date") <= pl.lit(max_date))
    if "factor" not in df.columns:
        df = df.with_columns(pl.lit(1.0, dtype=pl.Float64).alias("factor"))

    # Attach strictly PIT single-version SW sector membership
    df = attach_sw_members_pit(df, members_df, version=version, sector_col=sector_col, max_date=max_date)
    # Attach strictly PIT float_mcap
    df = _attach_pit_float_mcap_pl(df, share_capital_df, max_date=max_date)

    # Sort by (symbol, date) and compute strictly causal lagged t-1 float_mcap weight + returns
    df = df.sort(["symbol", "date"]).with_columns(
        (pl.col("close").cast(pl.Float64) * pl.col("factor").cast(pl.Float64)).alias("_c_adj"),
        (pl.col("open").cast(pl.Float64) * pl.col("factor").cast(pl.Float64)).alias("_o_adj"),
        (pl.col("high").cast(pl.Float64) * pl.col("factor").cast(pl.Float64)).alias("_h_adj"),
        (pl.col("low").cast(pl.Float64) * pl.col("factor").cast(pl.Float64)).alias("_l_adj"),
    )
    df = df.with_columns(
        pl.col("float_mcap").shift(1).over("symbol").alias("w_mcap_t1"),
        pl.col("_c_adj").shift(1).over("symbol").alias("_prev_c_adj"),
    )
    df = df.with_columns(
        pl.when(pl.col("_prev_c_adj").is_not_null() & (pl.col("_prev_c_adj") > 0.0))
        .then(pl.col("_c_adj") / pl.col("_prev_c_adj") - 1.0)
        .otherwise(None)
        .alias("_ret_c2c"),
        pl.when(pl.col("_prev_c_adj").is_not_null() & (pl.col("_prev_c_adj") > 0.0))
        .then(pl.col("_o_adj") / pl.col("_prev_c_adj") - 1.0)
        .otherwise(None)
        .alias("_ret_open"),
        pl.when(pl.col("_prev_c_adj").is_not_null() & (pl.col("_prev_c_adj") > 0.0))
        .then(pl.col("_h_adj") / pl.col("_prev_c_adj") - 1.0)
        .otherwise(None)
        .alias("_ret_high"),
        pl.when(pl.col("_prev_c_adj").is_not_null() & (pl.col("_prev_c_adj") > 0.0))
        .then(pl.col("_l_adj") / pl.col("_prev_c_adj") - 1.0)
        .otherwise(None)
        .alias("_ret_low"),
    )

    valid = df.filter(
        pl.col(sector_col).is_not_null()
        & pl.col("w_mcap_t1").is_not_null()
        & (pl.col("w_mcap_t1") > 0.0)
        & pl.col("_ret_c2c").is_not_null()
    )

    # Market-level float-mcap weighted return & total market amount (per day)
    mkt = valid.group_by("date").agg(
        ((pl.col("w_mcap_t1") * pl.col("_ret_c2c")).sum() / pl.col("w_mcap_t1").sum()).alias("mkt_ret"),
        pl.col("amount").cast(pl.Float64).sum().alias("mkt_amount"),
    )

    # Sector-level aggregation (weighted strictly by t-1 float_mcap)
    sec = valid.group_by(["date", sector_col]).agg(
        ((pl.col("w_mcap_t1") * pl.col("_ret_c2c")).sum() / pl.col("w_mcap_t1").sum()).alias("ret"),
        ((pl.col("w_mcap_t1") * pl.col("_ret_open")).sum() / pl.col("w_mcap_t1").sum()).alias("ret_open"),
        ((pl.col("w_mcap_t1") * pl.col("_ret_high")).sum() / pl.col("w_mcap_t1").sum()).alias("ret_high"),
        ((pl.col("w_mcap_t1") * pl.col("_ret_low")).sum() / pl.col("w_mcap_t1").sum()).alias("ret_low"),
        pl.col("_ret_c2c").mean().alias("ew_ret"),
        pl.col("amount").cast(pl.Float64).sum().alias("amount"),
        (pl.col("_ret_c2c") > 0.0).mean().alias("up_frac"),
        pl.len().alias("n_constituents"),
        pl.col("w_mcap_t1").sum().alias("sector_mcap_t1"),
    )

    # Unified v0.4 benchmark: Equal-weight average across eligible sectors (n_constituents >= 10;
    # falls back to all sectors on a day only if no sector has >= 10 constituents, e.g. tiny synthetic tests).
    ew_ge10 = (
        sec.filter(pl.col("n_constituents") >= 10)
        .group_by("date")
        .agg(
            pl.col("ret").mean().alias("_ew_sec_ret_ge10"),
            pl.col("ret_open").mean().alias("_ew_sec_ret_open_ge10"),
        )
    )
    ew_all = sec.group_by("date").agg(
        pl.col("ret").mean().alias("_ew_sec_ret_all"),
        pl.col("ret_open").mean().alias("_ew_sec_ret_open_all"),
    )
    ew_bench = (
        ew_all.join(ew_ge10, on="date", how="left")
        .with_columns(
            pl.coalesce([pl.col("_ew_sec_ret_ge10"), pl.col("_ew_sec_ret_all")]).alias("ew_sec_ret"),
            pl.coalesce([pl.col("_ew_sec_ret_open_ge10"), pl.col("_ew_sec_ret_open_all")]).alias("ew_sec_ret_open"),
        )
        .select(["date", "ew_sec_ret", "ew_sec_ret_open"])
        .sort("date")
        .with_columns(
            (1.0 + pl.col("ew_sec_ret")).cum_prod().alias("ew_sec_close_idx"),
        )
        .with_columns(
            (pl.col("ew_sec_close_idx").shift(1).fill_null(1.0) * (1.0 + pl.col("ew_sec_ret_open"))).alias("ew_sec_open_idx")
        )
    )

    sec = sec.join(mkt, on="date", how="left").join(ew_bench, on="date", how="left").with_columns(
        (pl.col("ret") - pl.col("ew_sec_ret")).alias("excess_ret"),
        (pl.col("ret") - pl.col("mkt_ret")).alias("excess_ret_mkt"),
        pl.when(pl.col("mkt_amount") > 0.0)
        .then(pl.col("amount") / pl.col("mkt_amount"))
        .otherwise(0.0)
        .alias("amount_share"),
    )

    # Cumulative price indices per sector (strictly causal cumprod starting at 1.0)
    sec = sec.sort([sector_col, "date"]).with_columns(
        (1.0 + pl.col("ret")).cum_prod().over(sector_col).alias("close_idx"),
        (1.0 + pl.col("excess_ret")).cum_prod().over(sector_col).alias("excess_idx"),
    )
    sec = sec.with_columns(
        pl.col("close_idx").shift(1).over(sector_col).fill_null(1.0).alias("_prev_idx")
    ).with_columns(
        (pl.col("_prev_idx") * (1.0 + pl.col("ret_open"))).alias("open_idx"),
        (pl.col("_prev_idx") * (1.0 + pl.col("ret_high"))).alias("high_idx"),
        (pl.col("_prev_idx") * (1.0 + pl.col("ret_low"))).alias("low_idx"),
    ).drop("_prev_idx")

    # Strictly causal rolling 120-day OLS beta_hat against ew_sec_ret using ONLY <= t-1 (v0.4 §1.2)
    sec = (
        sec.sort([sector_col, "date"])
        .with_columns(
            pl.col("ret").shift(1).over(sector_col).alias("_r_lag"),
            pl.col("ew_sec_ret").shift(1).over(sector_col).alias("_b_lag"),
        )
        .with_columns(
            (pl.col("_r_lag") * pl.col("_b_lag")).alias("_rb_lag"),
            (pl.col("_b_lag") * pl.col("_b_lag")).alias("_bb_lag"),
        )
        .with_columns(
            pl.col("_r_lag").rolling_mean(120, min_samples=60).over(sector_col).alias("_mr"),
            pl.col("_b_lag").rolling_mean(120, min_samples=60).over(sector_col).alias("_mb"),
            pl.col("_rb_lag").rolling_mean(120, min_samples=60).over(sector_col).alias("_mrb"),
            pl.col("_bb_lag").rolling_mean(120, min_samples=60).over(sector_col).alias("_mbb"),
        )
        .with_columns(
            pl.when((pl.col("_mbb") - pl.col("_mb") * pl.col("_mb")) > 1e-12)
            .then((pl.col("_mrb") - pl.col("_mr") * pl.col("_mb")) / (pl.col("_mbb") - pl.col("_mb") * pl.col("_mb")))
            .otherwise(None)
            .alias("beta_hat")
        )
        .drop(["_r_lag", "_b_lag", "_rb_lag", "_bb_lag", "_mr", "_mb", "_mrb", "_mbb"])
    )

    return sec.rename({sector_col: "sector"})


def build_sector_indices_streaming(
    year_parquet_paths: Sequence[Path],
    members_df: pl.DataFrame,
    share_capital_df: pl.DataFrame,
    *,
    version: str,
    sector_col: str = "l2_code",
    max_date: dt.date = SW_MAX_RESEARCH_DATE,
    adj_path: Path | None = None,
    adj_df: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Stream yearly 1d parquet files (carrying 1-day boundary state for exact t-1 weights).

    Adjustment factors, in order of precedence:
    `adj_df`: an already-loaded factor EVENT table with columns (`symbol`, `date`, `factor`), as returned by
    `common.daily_source.load_adj_factors()` — this is what every caller should pass, because it follows the
    `QUANT_DAILY_SOURCE` switch. Rows are filtered to `max_date` and sorted by (`symbol`, `date`) here.
    `adj_path`: explicit legacy `adj_factor/history/all.parquet`; kept for callers that only have a path.
    Passing both raises `ValueError`. Passing neither keeps the historical location-based inference (which cannot
    see `data_quark/` files, so callers fed by `common.daily_source.daily_year_path` must pass one of the two).
    """
    if adj_df is not None and adj_path is not None:
        raise ValueError("pass either adj_df or adj_path, not both")
    if adj_df is not None:
        missing = [c for c in ("symbol", "date", "factor") if c not in adj_df.columns]
        if missing:
            raise ValueError(f"adj_df must carry columns ('symbol', 'date', 'factor'); missing {missing}")

    chunks: list[pl.DataFrame] = []
    prev_tail: pl.DataFrame | None = None
    cols = ["symbol", "date", "open", "high", "low", "close", "amount"]

    adj_p: Path | None = None
    if adj_path is not None:
        adj_p = Path(adj_path)
        if not adj_p.exists():
            raise FileNotFoundError(f"adj_path does not exist: {adj_p}")
    elif adj_df is None and year_parquet_paths:
        adj_p = year_parquet_paths[0].parent.parent / "adj_factor" / "history" / "all.parquet"

    factors: pl.DataFrame | None = None
    if adj_df is not None:
        factors = (
            adj_df.select(["symbol", pl.col("date").cast(pl.Date), pl.col("factor").cast(pl.Float64)])
            .filter(pl.col("date") <= pl.lit(max_date))
            .sort(["symbol", "date"])
        )
    elif adj_p is not None and adj_p.exists():
        factors = (
            pl.read_parquet(adj_p, columns=["symbol", "d", "hfq_factor"])
            .filter(pl.col("d") <= pl.lit(max_date))
            .rename({"d": "date", "hfq_factor": "factor"})
            .sort(["symbol", "date"])
        )

    for p in sorted(year_parquet_paths):
        sc = pl.scan_parquet(p)
        avail = sc.collect_schema().names()
        if "date" in avail:
            sel = [c for c in cols + ["factor"] if c in avail]
            yr_df = sc.select(sel).with_columns(pl.col("date").cast(pl.Date)).filter(pl.col("date") <= pl.lit(max_date)).collect(engine="streaming")
        elif "ts" in avail:
            sel = ["ts"] + [c for c in cols + ["factor"] if c in avail and c != "date"]
            yr_df = (
                sc.select(sel)
                .with_columns(pl.from_epoch(pl.col("ts"), time_unit="ms").dt.date().alias("date"))
                .drop("ts")
                .filter(pl.col("date") <= pl.lit(max_date))
                .collect(engine="streaming")
            )
        else:
            raise KeyError(f"{p} missing both 'date' and 'ts' columns: {avail}")
        if yr_df.height == 0:
            continue
        if "factor" not in yr_df.columns:
            if factors is None:
                raise ValueError(
                    f"{p} has no 'factor' column and no adjustment factors were supplied (adj_df/adj_path/"
                    "adj_factor/history/all.parquet). Refusing to compute unadjusted sector returns (F06 fail-closed)."
                )
            yr_df = (
                yr_df.sort(["symbol", "date"])
                .join_asof(factors, on="date", by="symbol", strategy="backward")
                .with_columns(pl.col("factor").fill_null(1.0))
            )
        min_d = yr_df["date"].min()
        work_df = pl.concat([prev_tail, yr_df], how="diagonal") if prev_tail is not None else yr_df
        sec_chunk = build_sector_indices_from_frame(
            work_df, members_df, share_capital_df, version=version, sector_col=sector_col, max_date=max_date
        )
        # Keep only dates >= min_d (avoid duplicating prev_tail's last date)
        chunks.append(sec_chunk.filter(pl.col("date") >= pl.lit(min_d)))
        # Carry each symbol's last row into next year for exact t-1 weight & return continuity
        prev_tail = yr_df.sort(["symbol", "date"]).group_by("symbol").tail(1)

    if not chunks:
        return pl.DataFrame()

    out = pl.concat(chunks, how="vertical").sort(["sector", "date"])
    # Recompute continuous cumulative indices & 120d causal beta_hat across year boundaries
    ew_d = (
        out.select(["date", "ew_sec_ret", "ew_sec_ret_open"])
        .unique(subset=["date"])
        .sort("date")
        .with_columns((1.0 + pl.col("ew_sec_ret")).cum_prod().alias("ew_sec_close_idx"))
        .with_columns(
            (pl.col("ew_sec_close_idx").shift(1).fill_null(1.0) * (1.0 + pl.col("ew_sec_ret_open"))).alias("ew_sec_open_idx")
        )
        .select(["date", "ew_sec_close_idx", "ew_sec_open_idx"])
    )
    out = (
        out.drop(["ew_sec_close_idx", "ew_sec_open_idx", "beta_hat"])
        .join(ew_d, on="date", how="left")
        .sort(["sector", "date"])
        .with_columns(
            (1.0 + pl.col("ret")).cum_prod().over("sector").alias("close_idx"),
            (1.0 + pl.col("excess_ret")).cum_prod().over("sector").alias("excess_idx"),
        )
        .with_columns(pl.col("close_idx").shift(1).over("sector").fill_null(1.0).alias("_prev_idx"))
        .with_columns(
            (pl.col("_prev_idx") * (1.0 + pl.col("ret_open"))).alias("open_idx"),
            (pl.col("_prev_idx") * (1.0 + pl.col("ret_high"))).alias("high_idx"),
            (pl.col("_prev_idx") * (1.0 + pl.col("ret_low"))).alias("low_idx"),
            pl.col("ret").shift(1).over("sector").alias("_r_lag"),
            pl.col("ew_sec_ret").shift(1).over("sector").alias("_b_lag"),
        )
        .with_columns(
            (pl.col("_r_lag") * pl.col("_b_lag")).alias("_rb_lag"),
            (pl.col("_b_lag") * pl.col("_b_lag")).alias("_bb_lag"),
        )
        .with_columns(
            pl.col("_r_lag").rolling_mean(120, min_samples=60).over("sector").alias("_mr"),
            pl.col("_b_lag").rolling_mean(120, min_samples=60).over("sector").alias("_mb"),
            pl.col("_rb_lag").rolling_mean(120, min_samples=60).over("sector").alias("_mrb"),
            pl.col("_bb_lag").rolling_mean(120, min_samples=60).over("sector").alias("_mbb"),
        )
        .with_columns(
            pl.when((pl.col("_mbb") - pl.col("_mb") * pl.col("_mb")) > 1e-12)
            .then((pl.col("_mrb") - pl.col("_mr") * pl.col("_mb")) / (pl.col("_mbb") - pl.col("_mb") * pl.col("_mb")))
            .otherwise(None)
            .alias("beta_hat")
        )
        .drop(["_prev_idx", "_r_lag", "_b_lag", "_rb_lag", "_bb_lag", "_mr", "_mb", "_mrb", "_mbb"])
    )
    return out


def compute_v_auction_fill_price(
    bars_1m: pl.DataFrame,
    *,
    fill_mode: str = "vwap_0931_0935",
) -> float:
    """Compute V-auction execution fill price strictly from 09:31-09:35 1m VWAP (§5 & §10).

    Explicitly FORBIDS filling at the 09:25/09:30 open price (raises `ValueError`).
    Required columns in `bars_1m`: `minute` (str 'HH:MM' or int HHMM, e.g. '09:31'..'09:35'),
    `amount` (float), `volume` (float) — or `vwap`/`close` + `volume`.
    """
    if fill_mode != "vwap_0931_0935":
        raise ValueError(
            f"V-auction forbids fill_mode={fill_mode!r}; MUST fill at 09:31-09:35 VWAP (never open price)."
        )
    if "minute" not in bars_1m.columns:
        raise KeyError("bars_1m must include 'minute' column ('HH:MM' or HHMM)")

    allowed_str = {"09:31", "09:32", "09:33", "09:34", "09:35"}
    allowed_int = {931, 932, 933, 934, 935}
    if bars_1m.schema["minute"] == pl.Utf8:
        sub = bars_1m.filter(pl.col("minute").str.slice(0, 5).is_in(list(allowed_str)))
    else:
        sub = bars_1m.filter(pl.col("minute").cast(pl.Int32).is_in(list(allowed_int)))

    if sub.height == 0:
        return float("nan")
    vol = sub["volume"].cast(pl.Float64).to_numpy()
    if "amount" in sub.columns:
        amt = sub["amount"].cast(pl.Float64).to_numpy()
        tot_v = float(np.nansum(vol))
        return float(np.nansum(amt) / tot_v) if tot_v > 0.0 else float("nan")
    px = sub["close"].cast(pl.Float64).to_numpy()
    tot_v = float(np.nansum(vol))
    return float(np.nansum(px * vol) / tot_v) if tot_v > 0.0 else float("nan")
