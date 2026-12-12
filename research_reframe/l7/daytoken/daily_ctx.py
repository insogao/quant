"""E072 DAYTOKEN: shared daily context (official 1d bars + PIT reference + V1 meta alignment), <= 2024-12-31.

Used by the stage-0 audit report and the stage-1 block-tensor builder. No label column is ever projected
from V1 meta; no forward-looking quantity is computed (ATR20 uses t-1 and earlier only).
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import polars as pl

from research_reframe.common.config import MAX_ALLOWED_DATE, assert_max_date_le_2024
from research_reframe.common.exec_v2 import statutory_limit_rate
from research_reframe.common.paths import quant_root
from research_reframe.common.reference import load_securities_master, load_share_capital, load_st_history
from research_reframe.l7.noise.step0_audit import resolve_noise_paths

YEARS = range(2011, 2025)
CB_DAYS = (dt.date(2016, 1, 4), dt.date(2016, 1, 7))
META_COLS = ["symbol", "date", "eligible", "sw_l1"]  # NEVER project label columns (y_rank*, hold_resid*)
BOARD_REP_SYMBOL = {"main_SH": "600000.XSHG", "main_SZ": "000001.XSHE", "chinext": "300001.XSHE", "star": "688001.XSHG", "bse": "920001.XBSE"}


def input_paths(root: Path | None = None) -> dict[str, Path]:
    root = root or quant_root()
    p = resolve_noise_paths(root)
    out = {f"1d_{y}": root / "datahub" / "stock" / "1d" / f"{y}.parquet" for y in YEARS}
    out.update(
        adj=root / "datahub" / "stock" / "adj_factor" / "history" / "all.parquet",
        secmaster=root / "datahub" / "reference" / "securities_master.parquet",
        st=root / "datahub" / "reference" / "st_history.parquet",
        capital=root / "datahub" / "reference" / "share_capital.parquet",
        meta_11_21=p["meta_11_21"],
        meta_20_24=p["meta_20_24"],
    )
    return out


def load_1d(root: Path | None = None) -> pl.DataFrame:
    """Official raw 1d bars 2011..2024 (B shares dropped) + hfq factor + causal ATR20 + limit reference price."""
    ip = input_paths(root)
    fr = [
        pl.scan_parquet(ip[f"1d_{y}"])
        .select(["ts", "symbol", "open", "high", "low", "close", "volume", "amount"])
        .with_columns(pl.from_epoch(pl.col("ts"), time_unit="ms").dt.date().alias("date"))
        .drop("ts")
        .filter(pl.col("date") <= MAX_ALLOWED_DATE)
        .collect()
        for y in YEARS
    ]
    d = pl.concat(fr).filter(~pl.col("symbol").str.starts_with("200") & ~pl.col("symbol").str.starts_with("900")).sort(["symbol", "date"])
    assert_max_date_le_2024(d, "1d_official")
    adj = (
        pl.scan_parquet(ip["adj"])
        .select(["symbol", pl.col("d").alias("date"), pl.col("hfq_factor")])
        .filter(pl.col("date") <= MAX_ALLOWED_DATE)
        .collect()
        .sort(["symbol", "date"])
    )
    d = d.join_asof(adj, on="date", by="symbol", strategy="backward").with_columns(pl.col("hfq_factor").fill_null(1.0))
    return add_causal_daily_cols(d)


def add_causal_daily_cols(d: pl.DataFrame) -> pl.DataFrame:
    """Per-symbol causal columns on a (symbol, date)-sorted frame with raw OHLC + `hfq_factor`:
    `close_prev_raw`, `ref_prev_close` (prev close re-based to today's share basis), `range_atr`
    (today's adjusted range / mean TR over t-20..t-1). Row t uses rows <= t only (append-invariant)."""
    d = d.sort(["symbol", "date"])
    d = d.with_columns(
        (pl.col("high") * pl.col("hfq_factor")).alias("_ha"),
        (pl.col("low") * pl.col("hfq_factor")).alias("_la"),
        (pl.col("close") * pl.col("hfq_factor")).alias("_ca"),
        pl.col("close").shift(1).over("symbol").alias("close_prev_raw"),
        pl.col("hfq_factor").shift(1).over("symbol").alias("_f_prev"),
    ).with_columns(pl.col("_ca").shift(1).over("symbol").alias("_ca_prev"))
    d = d.with_columns(
        (pl.max_horizontal("_ha", "_ca_prev") - pl.min_horizontal("_la", "_ca_prev")).alias("_tr"),
        # exchange reference price on day t = prev close re-based to day-t share basis (ex-right adjusted)
        (pl.col("close_prev_raw") * pl.col("_f_prev") / pl.col("hfq_factor")).alias("ref_prev_close"),
    ).with_columns(
        pl.col("_tr").shift(1).rolling_mean(window_size=20, min_samples=15).over("symbol").alias("_atr20_prev"),
    ).with_columns(((pl.col("_ha") - pl.col("_la")) / pl.col("_atr20_prev")).alias("range_atr"))
    return d.drop([c for c in d.columns if c.startswith("_")])


def attach_reference(d: pl.DataFrame) -> pl.DataFrame:
    """Attach board/exchange, PIT ST, pre-BSE flag, IPO age, PIT float-mcap quintile, statutory limit prices."""
    sm = load_securities_master(MAX_ALLOWED_DATE).select(["symbol", "exchange", "board", "list_date", "delist_date", "pre_bse_cutoff_date"])
    d = d.join(sm, on="symbol", how="left").with_columns(pl.col("board").fill_null("unknown"))
    st = load_st_history(MAX_ALLOWED_DATE).select(["symbol", "start_date", "end_date"])
    st_rows = (
        d.select(["symbol", "date"]).filter(pl.col("symbol").is_in(st["symbol"].unique().implode()))
        .join(st, on="symbol", how="inner")
        .filter((pl.col("date") >= pl.col("start_date")) & (pl.col("end_date").is_null() | (pl.col("date") <= pl.col("end_date"))))
        .select(["symbol", "date"]).unique().with_columns(pl.lit(True).alias("is_st"))
    )
    d = d.join(st_rows, on=["symbol", "date"], how="left").with_columns(pl.col("is_st").fill_null(False))
    d = d.with_columns(
        (pl.col("board").eq("bse") & (pl.col("date") < pl.col("pre_bse_cutoff_date"))).fill_null(False).alias("pre_bse"),
        pl.col("date").cum_count().over("symbol").cast(pl.Int32).alias("_k"),
        (pl.col("list_date") < dt.date(2020, 1, 1)).fill_null(True).alias("ipo_pre_2020"),
        pl.col("date").is_in(list(CB_DAYS)).alias("cb_day"),
    )
    # IPO age in trading days: rows since first 1d row, valid only if the first row is the listing day (listed >= 2011)
    first = d.group_by("symbol").agg(pl.col("date").min().alias("_first"))
    d = d.join(first, on="symbol").with_columns(
        pl.when(pl.col("list_date").is_not_null() & (pl.col("_first") <= pl.col("list_date") + pl.duration(days=10)))
        .then(pl.col("_k") - 1).otherwise(pl.lit(999)).cast(pl.Int32).alias("ipo_age_tdays")
    ).drop(["_k", "_first"])
    cap = (
        load_share_capital(MAX_ALLOWED_DATE)
        .select(["symbol", pl.col("available_date").cast(pl.Date).alias("date"), "float_shares"])
        .filter(pl.col("float_shares").is_not_null() & (pl.col("float_shares") > 0))
        .sort(["symbol", "date"])
    )
    d = d.sort(["symbol", "date"]).join_asof(cap, on="date", by="symbol", strategy="backward")
    d = d.with_columns((pl.col("float_shares") * pl.col("close")).alias("fmcap")).with_columns(
        pl.when(pl.col("fmcap").is_not_null())
        .then(((pl.col("fmcap").rank("ordinal").over("date") - 1) * 5 // pl.col("fmcap").count().over("date")) + 1)
        .cast(pl.Int8).alias("mcap_q")
    )
    return attach_limit_prices(d)


def _rep_symbol(board: str, exchange: str | None) -> str:
    if board == "main":
        return BOARD_REP_SYMBOL["main_SH" if exchange == "XSHG" else "main_SZ"]
    return BOARD_REP_SYMBOL.get(board, "600000.XSHG")


def attach_limit_prices(d: pl.DataFrame) -> pl.DataFrame:
    """limit_up_px / limit_down_px via `exec_v2.statutory_limit_rate` (called once per unique rule key) and the
    exact `statutory_limit_price` rounding `floor(ref*(1±r)*100 + 0.500000001)/100`. Equality with the scalar
    function is unit-tested on a random sample."""
    key_cols = ["board", "exchange", "date", "is_st", "_age5", "ipo_pre_2020"]
    d = d.with_columns(pl.col("ipo_age_tdays").clip(upper_bound=5).alias("_age5"))
    keys = d.select(key_cols).unique()
    rates = []
    for b, ex, day, st, age, pre in keys.iter_rows():
        rates.append(statutory_limit_rate(_rep_symbol(b, ex), day, is_st=bool(st), ipo_age_days=float(age), ipo_pre_2020=bool(pre)))
    keys = keys.with_columns(pl.Series("_rate", rates, dtype=pl.Float64))
    d = d.join(keys, on=key_cols, how="left")
    ref = pl.col("ref_prev_close")
    ok = ref.is_finite() & (ref > 0) & pl.col("_rate").is_not_null()
    up = ((ref * (1.0 + pl.col("_rate")) * 100.0 + 0.500000001).floor() / 100.0)
    dn = ((ref * (1.0 - pl.col("_rate")) * 100.0 + 0.500000001).floor() / 100.0)
    return d.with_columns(
        pl.when(ok).then(up).alias("limit_up_px"), pl.when(ok).then(dn).alias("limit_down_px"), pl.col("_rate").alias("limit_rate")
    ).drop(["_rate", "_age5"])


def load_meta(root: Path | None = None) -> pl.DataFrame:
    ip = input_paths(root)
    m1 = pl.read_parquet(ip["meta_11_21"], columns=META_COLS)
    m2 = pl.read_parquet(ip["meta_20_24"], columns=META_COLS).filter(pl.col("date") >= dt.date(2022, 1, 1))
    m = pl.concat([m1, m2]).rename({"eligible": "meta_eligible"}).with_columns(pl.lit(True).alias("in_meta"))
    assert_max_date_le_2024(m, "meta")
    return m


def build_daily_ctx(root: Path | None = None) -> pl.DataFrame:
    """Full daily context table (one row per official 1d symbol-day, 2011..2024, B shares dropped)."""
    d = attach_reference(load_1d(root))
    d = d.join(load_meta(root), on=["symbol", "date"], how="left").with_columns(
        pl.col("in_meta").fill_null(False), pl.col("meta_eligible").fill_null(False)
    )
    d = d.with_columns(
        (pl.col("high") == pl.col("low")).alias("one_price"),
        (pl.col("range_atr") < 0.15).fill_null(False).alias("lowrange"),
        pl.when(pl.col("exchange") == "XSHG").then(pl.lit("SH")).when(pl.col("exchange") == "XSHE").then(pl.lit("SZ"))
        .when(pl.col("exchange") == "XBSE").then(pl.lit("BJ")).otherwise(pl.lit("?")).alias("exch"),
    )
    assert_max_date_le_2024(d, "daily_ctx")
    return d.sort(["date", "symbol"])


def limit_price_scalar_check(d: pl.DataFrame, n: int = 2000, seed: int = 0) -> int:
    """Return #mismatches between vectorised limit prices and `exec_v2.statutory_limit_price` on a sample."""
    from research_reframe.common.exec_v2 import statutory_limit_price

    s = d.filter(pl.col("ref_prev_close").is_not_null()).sample(n=min(n, d.height), seed=seed)
    bad = 0
    for r in s.iter_rows(named=True):
        for up, col in ((True, "limit_up_px"), (False, "limit_down_px")):
            v = statutory_limit_price(r["symbol"], r["date"], float(r["ref_prev_close"]), up, is_st=bool(r["is_st"]),
                                      ipo_age_days=float(r["ipo_age_tdays"]), ipo_pre_2020=bool(r["ipo_pre_2020"]))
            w = r[col]
            if (v is None) != (w is None) or (v is not None and abs(v - w) > 1e-9):
                bad += 1
    return bad


__all__ = ["YEARS", "CB_DAYS", "input_paths", "load_1d", "attach_reference", "attach_limit_prices", "load_meta", "build_daily_ctx", "limit_price_scalar_check", "np"]
