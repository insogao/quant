"""Strictly causal, boundary-guarded data loader for L7 Roles study.

Enforces:
- Hard date boundary < 2025-01-01 pushed down to parquet readers AND asserted on outputs.
- Zero interpolation of missing/suspended days; contiguous 1-day adjusted returns only.
- Point-in-time Shenwan L1 attachment (start_date <= date, recode-unified).
- Strictly causal trailing 60-trading-day turnover [t-60, t-1] for Core-10 vs Rest split.
"""
from __future__ import annotations

import datetime as dt
import gc
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pyarrow.parquet as pq

from research_reframe.data.ext_build.cleaning import (
    SW_RECODE_MAP,
    assert_no_post_cutoff,
    attach_sw_pit_unified,
    clean_raw_daily_frame,
)

from .config import (
    BIG6_BANKS,
    CORE_TOP_K,
    DAILY_EXT_PATH,
    FACTOR_PATH,
    HARD_CUTOFF_DATE,
    INDEX_PARQUET_DIR,
    INDEX_SYMBOLS,
    MARKET_DAILY_PATH,
    PANEL_PATH,
    STOCK_LOAD_START_DATE,
    SW_L1_META,
    SW_PIT_PATH,
    TRAIL_AMT_WINDOW,
)


def load_index_daily(
    index_dir: Path = INDEX_PARQUET_DIR,
    symbols: tuple[str, ...] = INDEX_SYMBOLS,
    cutoff: dt.date = HARD_CUTOFF_DATE,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Load index daily closes strictly < cutoff, dedupe by (symbol, date), compute daily returns."""
    parquet_files: list[Path] = []
    for p in sorted(index_dir.rglob("*.parquet")):
        # Guard against reading any >= 2025 partition folder
        parts_lower = [part.lower() for part in p.parts]
        skip = False
        for part in parts_lower:
            if part.startswith("year="):
                try:
                    yr = int(part.split("=", 1)[1])
                    if yr >= cutoff.year:
                        skip = True
                        break
                except ValueError:
                    pass
        if not skip:
            parquet_files.append(p)

    if not parquet_files:
        raise FileNotFoundError(f"No eligible index parquet files found under {index_dir}")

    frames: list[pl.DataFrame] = []
    for pf in parquet_files:
        tbl = pq.read_table(
            pf,
            columns=["symbol", "trading_date", "close", "collected_at"],
            filters=[("trading_date", "<", cutoff)],
        )
        if tbl.num_rows > 0:
            frames.append(pl.from_arrow(tbl))

    raw = pl.concat(frames, how="vertical") if frames else pl.DataFrame()
    raw = raw.rename({"trading_date": "date"}).filter(pl.col("symbol").is_in(list(symbols)))
    assert_no_post_cutoff(raw, "date", cutoff=cutoff)

    n_before_dedup = len(raw)
    deduped = (
        raw.sort(["symbol", "date", "collected_at"], nulls_last=False)
        .unique(subset=["symbol", "date"], keep="last", maintain_order=True)
        .sort(["symbol", "date"])
        .with_columns(
            pl.col("close").cast(pl.Float64),
        )
        .with_columns(
            (pl.col("close") / pl.col("close").shift(1).over("symbol") - 1.0).alias("idx_ret")
        )
        .select("symbol", "date", "close", "idx_ret")
    )
    assert_no_post_cutoff(deduped, "date", cutoff=cutoff)

    audit = {
        "files_read": [str(p) for p in parquet_files],
        "n_rows_pre_dedup": int(n_before_dedup),
        "n_rows_post_dedup": int(len(deduped)),
        "n_dups_removed": int(n_before_dedup - len(deduped)),
        "min_date": str(deduped["date"].min()),
        "max_date": str(deduped["date"].max()),
        "symbols": sorted(deduped["symbol"].unique().to_list()),
    }
    return deduped, audit


def _load_factors_pre_cutoff(cutoff: dt.date = HARD_CUTOFF_DATE) -> pl.DataFrame:
    fac = (
        pl.scan_parquet(FACTOR_PATH)
        .filter(pl.col("d") < pl.lit(cutoff))
        .select(
            pl.col("symbol").cast(pl.Utf8),
            pl.col("d").cast(pl.Date).alias("fac_date"),
            pl.col("hfq_factor").cast(pl.Float64).alias("adj_factor"),
        )
        .collect(engine="streaming")
    )
    assert_no_post_cutoff(fac, "fac_date", cutoff=cutoff)
    return fac.sort(["symbol", "fac_date"]).unique(subset=["symbol", "fac_date"], keep="last").sort(["symbol", "fac_date"])


def _load_sw_pit_pre_cutoff(cutoff: dt.date = HARD_CUTOFF_DATE) -> pl.DataFrame:
    sw = (
        pl.scan_parquet(SW_PIT_PATH)
        .filter(pl.col("start_date") < pl.lit(cutoff))
        .collect(engine="streaming")
    )
    assert_no_post_cutoff(sw, "start_date", cutoff=cutoff)
    return sw


def compute_causal_trailing_amount(
    stock_df: pl.DataFrame,
    window: int = TRAIL_AMT_WINDOW,
) -> pl.DataFrame:
    """Compute exact sum of daily turnover `amount` over calendar trading days [day_id - W, day_id - 1].

    Uses a dense (T_cal, N_sym) cumulative sum so suspended/non-traded days contribute 0,
    day `t` itself is strictly excluded, and zero future information leaks.
    """
    if len(stock_df) == 0:
        return stock_df.with_columns(pl.lit(0.0, dtype=pl.Float64).alias("trail_amt_60d"))

    syms = stock_df["symbol"].unique().sort().to_list()
    sym_to_idx = {s: i for i, s in enumerate(syms)}
    n_sym = len(syms)
    max_day = int(stock_df["day_id"].max())
    n_days = max_day + 1

    day_arr = stock_df["day_id"].to_numpy()
    sym_arr = np.fromiter(
        (sym_to_idx[s] for s in stock_df["symbol"].to_list()),
        dtype=np.int32,
        count=len(stock_df),
    )
    amt_arr = stock_df["amount"].to_numpy().astype(np.float64, copy=False)
    amt_arr = np.where(np.isfinite(amt_arr) & (amt_arr > 0.0), amt_arr, 0.0)

    # Dense grid (n_days + 1, n_sym) for O(1) prefix sums: cs[d, s] = sum_{k < d} amount[k, s]
    cs = np.zeros((n_days + 1, n_sym), dtype=np.float64)
    np.add.at(cs[1:], (day_arr, sym_arr), amt_arr)
    np.cumsum(cs, axis=0, out=cs)

    hi_idx = day_arr  # exclusive end = day_id => sums up to day_id - 1
    lo_idx = np.maximum(0, day_arr - window)  # inclusive start = max(0, day_id - window)
    trail_amt = cs[hi_idx, sym_arr] - cs[lo_idx, sym_arr]

    del cs
    gc.collect()
    return stock_df.with_columns(pl.Series("trail_amt_60d", trail_amt, dtype=pl.Float64))


def load_stock_panel_2018_2024(
    start_date: dt.date = STOCK_LOAD_START_DATE,
    cutoff: dt.date = HARD_CUTOFF_DATE,
) -> tuple[pl.DataFrame, pl.DataFrame, dict[str, Any]]:
    """Load unified, cleaned, PIT-industry-tagged tradable stock panel for 2018-01-01..2024-12-31.

    Returns `(stock_df, calendar_df, audit)`.
    """
    factors = _load_factors_pre_cutoff(cutoff=cutoff)
    sw_pit = _load_sw_pit_pre_cutoff(cutoff=cutoff)

    # 1. 2018-2019 from daily_ext_2011_2019.parquet (already cleaned, PIT sw_l1 attached)
    ext_1819 = (
        pl.scan_parquet(DAILY_EXT_PATH)
        .filter(
            (pl.col("date") >= pl.lit(start_date))
            & (pl.col("date") < pl.lit(dt.date(2020, 1, 1)))
            & pl.col("is_tradable")
        )
        .select(
            pl.col("symbol").cast(pl.Utf8),
            pl.col("date").cast(pl.Date),
            pl.col("close").cast(pl.Float64),
            pl.col("volume").cast(pl.Float64),
            pl.col("amount").cast(pl.Float64),
            pl.col("adj_factor").cast(pl.Float64),
            pl.col("sw_l1").cast(pl.Utf8),
        )
        .collect(engine="streaming")
    )
    assert_no_post_cutoff(ext_1819, "date", cutoff=cutoff)

    # 2. 2020-2024 from panel.parquet, year by year to keep RSS low
    panel_parts: list[pl.DataFrame] = []
    panel_clean_audits: dict[int, dict[str, int]] = {}
    for year in range(2020, 2025):
        lo = dt.date(year, 1, 1)
        hi = min(dt.date(year + 1, 1, 1), cutoff)
        raw_y = (
            pl.scan_parquet(PANEL_PATH)
            .filter((pl.col("date") >= pl.lit(lo)) & (pl.col("date") < pl.lit(hi)))
            .select("symbol", "date", "open", "high", "low", "close", "volume", "amount")
            .collect(engine="streaming")
        )
        assert_no_post_cutoff(raw_y, "date", cutoff=cutoff)
        cleaned_y, counts_y = clean_raw_daily_frame(raw_y, cutoff=cutoff)
        panel_clean_audits[year] = counts_y
        del raw_y

        valid_mask = (
            pl.col("open").is_finite() & (pl.col("open") > 0.0)
            & pl.col("high").is_finite() & (pl.col("high") > 0.0)
            & pl.col("low").is_finite() & (pl.col("low") > 0.0)
            & pl.col("close").is_finite() & (pl.col("close") > 0.0)
            & pl.col("volume").is_finite() & (pl.col("volume") > 0.0)
            & pl.col("amount").is_finite() & (pl.col("amount") > 0.0)
        )
        trad_y = cleaned_y.filter(valid_mask).select(
            pl.col("symbol").cast(pl.Utf8),
            pl.col("date").cast(pl.Date),
            pl.col("close").cast(pl.Float64),
            pl.col("volume").cast(pl.Float64),
            pl.col("amount").cast(pl.Float64),
        )
        del cleaned_y

        # Attach PIT SW L1 and point-in-time adjustment factor (backward join_asof: fac_date <= date)
        trad_y = attach_sw_pit_unified(trad_y, sw_pit, recode_map=SW_RECODE_MAP, cutoff=cutoff)
        trad_y = (
            trad_y.sort(["symbol", "date"])
            .join_asof(
                factors,
                left_on="date",
                right_on="fac_date",
                by="symbol",
                strategy="backward",
                check_sortedness=False,
            )
        )
        bad_fac = trad_y.filter(
            pl.col("fac_date").is_not_null() & (pl.col("fac_date") > pl.col("date"))
        ).height
        if bad_fac > 0:
            raise RuntimeError(f"Lookahead violation in factor join_asof: {bad_fac} rows")
        trad_y = trad_y.drop("fac_date")
        panel_parts.append(
            trad_y.select("symbol", "date", "close", "volume", "amount", "adj_factor", "sw_l1")
        )
        del trad_y
        gc.collect()

    del factors, sw_pit
    gc.collect()

    stock_df = pl.concat([ext_1819, *panel_parts], how="vertical")
    del ext_1819, panel_parts
    gc.collect()
    assert_no_post_cutoff(stock_df, "date", cutoff=cutoff)

    # Build contiguous trading calendar (2018-01-02..2024-12-31)
    cal = (
        stock_df.select("date")
        .unique()
        .sort("date")
        .with_row_index("day_id")
        .with_columns(pl.col("day_id").cast(pl.Int32))
    )

    stock_df = (
        stock_df.join(cal, on="date", how="inner")
        .sort(["symbol", "day_id"])
        .with_columns(
            (pl.col("close") * pl.col("adj_factor")).alias("adj_close"),
        )
        .with_columns(
            pl.col("day_id").shift(1).over("symbol").alias("_prev_day_id"),
            pl.col("adj_close").shift(1).over("symbol").alias("_prev_adj_close"),
        )
        .with_columns(
            pl.when(
                (pl.col("day_id") - pl.col("_prev_day_id") == 1)
                & pl.col("adj_close").is_finite()
                & (pl.col("adj_close") > 0.0)
                & pl.col("_prev_adj_close").is_finite()
                & (pl.col("_prev_adj_close") > 0.0)
            )
            .then(pl.col("adj_close") / pl.col("_prev_adj_close") - 1.0)
            .otherwise(None)
            .cast(pl.Float64)
            .alias("ret_1d")
        )
        .drop(["_prev_day_id", "_prev_adj_close", "adj_close", "volume", "close", "adj_factor"])
    )

    # Strictly causal trailing 60-trading-day turnover [day_id - 60, day_id - 1]
    stock_df = compute_causal_trailing_amount(stock_df, window=TRAIL_AMT_WINDOW)

    audit = {
        "min_date": str(stock_df["date"].min()),
        "max_date": str(stock_df["date"].max()),
        "n_trading_days": int(len(cal)),
        "n_stock_days": int(len(stock_df)),
        "n_symbols": int(stock_df["symbol"].n_unique()),
        "n_valid_ret_1d": int(stock_df["ret_1d"].is_not_null().sum()),
        "n_2020_01_02_valid_ret": int(
            stock_df.filter(
                (pl.col("date") == dt.date(2020, 1, 2)) & pl.col("ret_1d").is_not_null()
            ).height
        ),
        "panel_clean_audits": panel_clean_audits,
    }
    return stock_df, cal, audit


def build_group_returns(
    stock_df: pl.DataFrame,
    index_df: pl.DataFrame,
    *,
    core_top_k: int = CORE_TOP_K,
    cutoff: dt.date = HARD_CUTOFF_DATE,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Construct daily unbiased returns for Big-6 Banks, SW-L1 Full, SW-L1 Core-10, and SW-L1 Rest.

    Aligned strictly to index return dates (2018-08-27 .. 2024-12-31).
    No interpolation: missing dates/groups remain absent (NaN when pivoted).
    """
    idx_dates = (
        index_df.filter(pl.col("idx_ret").is_not_null())
        .select("date")
        .unique()
        .sort("date")
    )
    assert_no_post_cutoff(idx_dates, "date", cutoff=cutoff)

    # Restrict stock rows to index return dates and valid contiguous 1-day returns
    valid = (
        stock_df.join(idx_dates, on="date", how="inner")
        .filter(pl.col("ret_1d").is_not_null() & pl.col("ret_1d").is_finite())
    )

    # 1. Big-6 state banks (equal-weight primary + trailing-60d-amount-weight sensitivity)
    b6_sub = valid.filter(pl.col("symbol").is_in(list(BIG6_BANKS)))
    b6_ew = (
        b6_sub.group_by("date")
        .agg(
            pl.col("ret_1d").mean().alias("ret"),
            pl.len().cast(pl.Int32).alias("n_valid"),
        )
        .with_columns(
            pl.lit("BIG6_BANKS").alias("group_id"),
            pl.lit("special").alias("group_type"),
            pl.lit("BIG6").alias("sw_l1"),
        )
    )
    b6_taw = (
        b6_sub.filter(pl.col("trail_amt_60d") > 0.0)
        .group_by("date")
        .agg(
            (
                (pl.col("ret_1d") * pl.col("trail_amt_60d")).sum()
                / pl.col("trail_amt_60d").sum()
            ).alias("ret"),
            pl.len().cast(pl.Int32).alias("n_valid"),
        )
        .with_columns(
            pl.lit("BIG6_BANKS_TAW").alias("group_id"),
            pl.lit("special_sensitivity").alias("group_type"),
            pl.lit("BIG6").alias("sw_l1"),
        )
    )

    # 2. SW-L1 sectors: Full (EW), Core-10 (EW of top-10 by causal trail_amt_60d), Rest (EW of rank > 10)
    sw_valid = valid.filter(
        pl.col("sw_l1").is_not_null() & pl.col("sw_l1").is_in(list(SW_L1_META.keys()))
    )

    sw_all = (
        sw_valid.group_by(["date", "sw_l1"])
        .agg(
            pl.col("ret_1d").mean().alias("ret"),
            pl.len().cast(pl.Int32).alias("n_valid"),
        )
        .with_columns(
            (pl.lit("SW_ALL:") + pl.col("sw_l1")).alias("group_id"),
            pl.lit("sw_all").alias("group_type"),
        )
    )

    # Deterministic causal ranking within (date, sw_l1) by trail_amt_60d desc, symbol asc
    ranked = (
        sw_valid.sort(["date", "sw_l1", "trail_amt_60d", "symbol"], descending=[False, False, True, False])
        .with_columns(
            pl.int_range(1, pl.len() + 1).over(["date", "sw_l1"]).alias("_rank")
        )
    )

    sw_core = (
        ranked.filter(pl.col("_rank") <= core_top_k)
        .group_by(["date", "sw_l1"])
        .agg(
            pl.col("ret_1d").mean().alias("ret"),
            pl.len().cast(pl.Int32).alias("n_valid"),
        )
        .with_columns(
            (pl.lit("SW_CORE:") + pl.col("sw_l1")).alias("group_id"),
            pl.lit("sw_core").alias("group_type"),
        )
    )

    sw_rest = (
        ranked.filter(pl.col("_rank") > core_top_k)
        .group_by(["date", "sw_l1"])
        .agg(
            pl.col("ret_1d").mean().alias("ret"),
            pl.len().cast(pl.Int32).alias("n_valid"),
        )
        .with_columns(
            (pl.lit("SW_REST:") + pl.col("sw_l1")).alias("group_id"),
            pl.lit("sw_rest").alias("group_type"),
        )
    )

    cols = ["date", "group_id", "group_type", "sw_l1", "ret", "n_valid"]
    group_df = pl.concat(
        [
            b6_ew.select(cols),
            b6_taw.select(cols),
            sw_all.select(cols),
            sw_core.select(cols),
            sw_rest.select(cols),
        ],
        how="vertical",
    ).sort(["group_id", "date"])
    assert_no_post_cutoff(group_df, "date", cutoff=cutoff)

    # Validate reconstructed SW_ALL ew_ret against market_daily_2011_2024.parquet and quantify aw_ret bias
    md_sw = (
        pl.scan_parquet(MARKET_DAILY_PATH)
        .filter(
            (pl.col("scope") == "sw_l1")
            & (pl.col("date") >= pl.lit(idx_dates["date"].min()))
            & (pl.col("date") < pl.lit(cutoff))
        )
        .select("date", "sw_l1", "ew_ret", "aw_ret")
        .collect(engine="streaming")
    )
    chk = sw_all.select("date", "sw_l1", pl.col("ret").alias("recon_ew")).join(
        md_sw, on=["date", "sw_l1"], how="inner"
    )
    diff = (chk["recon_ew"] - chk["ew_ret"]).abs()
    corr_ew = float(np.corrcoef(chk["recon_ew"].to_numpy(), chk["ew_ret"].to_numpy())[0, 1])
    aw_bias_daily_pp = float((chk["aw_ret"] - chk["ew_ret"]).mean() * 100.0)
    aw_mean_daily_pp = float(chk["aw_ret"].mean() * 100.0)
    ew_mean_daily_pp = float(chk["ew_ret"].mean() * 100.0)

    audit = {
        "n_groups_total": int(group_df["group_id"].n_unique()),
        "group_type_counts": {
            row["group_type"]: int(row["n"])
            for row in group_df.group_by("group_type")
            .agg(pl.col("group_id").n_unique().alias("n"))
            .to_dicts()
        },
        "min_date": str(group_df["date"].min()),
        "max_date": str(group_df["date"].max()),
        "sw_all_vs_market_daily_n": int(len(chk)),
        "sw_all_vs_market_daily_mae": float(diff.mean()),
        "sw_all_vs_market_daily_max_diff": float(diff.max()),
        "sw_all_vs_market_daily_corr": corr_ew,
        "market_daily_aw_mean_daily_pp": aw_mean_daily_pp,
        "market_daily_ew_mean_daily_pp": ew_mean_daily_pp,
        "market_daily_aw_minus_ew_daily_pp": aw_bias_daily_pp,
    }
    return group_df, audit
