"""Strictly causal convertible-bond daily edge features for L5 Stage E0' (C3).

Specification (L5_ROUND1_SYNTHESIS.md §3, C3):
- Source: `cb_quant_db` daily convertible-bond data (2020-2024; strictly `< 2025-01-01`).
- Features attached to each A-share `(symbol, date)`:
  1. `cb_exists`: 1.0 if stock has an active trading CB (`close > 0` and `volume > 0`) on date `t`, else 0.0
  2. `cb_premium_pct`: conversion premium rate (%) on date `t` (mean across active CBs if >1)
  3. `cb_excess_ret1`: 1-day CB return minus 1-day underlying stock return (`cb_ret1 - ret1`)
  4. `cb_excess_ret5`: 5-day CB return minus 5-day underlying stock return (`cb_ret5 - ret5`)
- Strictly causal: uses ONLY bond and stock observations at or before `t`.
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import duckdb
import numpy as np
import polars as pl

from ...dataset import ROOT

CB_DATA_DIR = ROOT / "cb_quant_db" / "data"
CB_FEATURE_NAMES: list[str] = [
    "cb_exists",
    "cb_premium_pct",
    "cb_excess_ret1",
    "cb_excess_ret5",
]
HOLDOUT_START = dt.date(2026, 10, 1)


def _underlying_to_panel_symbol(col: pl.Expr) -> pl.Expr:
    """Map 6-digit underlying stock code in instrument_master to panel.parquet symbol format."""
    c = col.cast(pl.Utf8).str.strip_chars().str.zfill(6)
    return (
        pl.when(c.str.starts_with("200") | c.str.starts_with("900"))
        .then(None)
        .when(c.str.starts_with("6"))
        .then(c + ".XSHG")
        .when(c.str.slice(0, 1).is_in(["0", "3"]))
        .then(c + ".XSHE")
        .when(c.str.slice(0, 2).is_in(["92", "43", "83", "87", "82"]))
        .then(c + ".XBSE")
        .otherwise(None)
    )


def compute_cb_stock_table(
    bond_daily: pl.DataFrame,
    instrument_master: pl.DataFrame,
    valuation_audit: pl.DataFrame,
    max_date: dt.date = dt.date(2024, 12, 31),
) -> pl.DataFrame:
    """Pure, testable function computing causal per-(symbol, date) CB features from raw tables.

    All three inputs are explicitly filtered to `date <= max_date` (and `< HOLDOUT_START`)
    BEFORE any lagging or aggregation.
    """
    if max_date >= HOLDOUT_START:
        raise ValueError(f"max_date {max_date} violates holdout boundary {HOLDOUT_START}")

    b = (
        bond_daily.with_columns(pl.col("date").cast(pl.Date))
        .filter((pl.col("date") <= pl.lit(max_date)) & (pl.col("close") > 0) & (pl.col("volume") > 0))
        .unique(subset=["symbol", "date"], keep="last")
        .sort(["symbol", "date"])
    )
    m = (
        instrument_master.select("symbol", "underlying_code")
        .unique(subset=["symbol"], keep="last")
        .with_columns(_underlying_to_panel_symbol(pl.col("underlying_code")).alias("stock"))
        .filter(pl.col("stock").is_not_null())
        .select("symbol", "stock")
    )
    v = (
        valuation_audit.with_columns(pl.col("date").cast(pl.Date))
        .filter(pl.col("date") <= pl.lit(max_date))
        .unique(subset=["bond_code", "date"], keep="last")
        .select("bond_code", "date", pl.col("premium_pct").cast(pl.Float64))
    )

    # Compute strictly backward-looking 1-day and 5-day CB returns within each bond
    b = b.with_columns(
        pl.col("symbol").str.slice(2).alias("bond_code"),
        pl.col("close").cast(pl.Float64).shift(1).over("symbol").alias("prev_close1"),
        pl.col("date").shift(1).over("symbol").alias("prev_date1"),
        pl.col("close").cast(pl.Float64).shift(5).over("symbol").alias("prev_close5"),
        pl.col("date").shift(5).over("symbol").alias("prev_date5"),
    ).with_columns(
        pl.when(
            pl.col("prev_close1").is_not_null()
            & (pl.col("prev_close1") > 0)
            & ((pl.col("date") - pl.col("prev_date1")).dt.total_days() <= 15)
        )
        .then(pl.col("close").cast(pl.Float64) / pl.col("prev_close1") - 1.0)
        .otherwise(None)
        .alias("cb_ret1"),
        pl.when(
            pl.col("prev_close5").is_not_null()
            & (pl.col("prev_close5") > 0)
            & ((pl.col("date") - pl.col("prev_date5")).dt.total_days() <= 30)
        )
        .then(pl.col("close").cast(pl.Float64) / pl.col("prev_close5") - 1.0)
        .otherwise(None)
        .alias("cb_ret5"),
    )

    b = (
        b.join(m, on="symbol", how="inner")
        .join(v, on=["bond_code", "date"], how="left")
        .with_columns(
            pl.when(pl.col("premium_pct").is_finite())
            .then(pl.col("premium_pct"))
            .otherwise(None)
            .alias("premium_pct")
        )
    )

    # Aggregate to (stock, date) using only day-t active CBs
    agg = (
        b.group_by(["stock", "date"])
        .agg(
            pl.lit(1.0).cast(pl.Float32).alias("cb_exists"),
            pl.col("premium_pct").mean().cast(pl.Float32).alias("cb_premium_pct"),
            pl.col("cb_ret1").mean().cast(pl.Float32).alias("cb_ret1"),
            pl.col("cb_ret5").mean().cast(pl.Float32).alias("cb_ret5"),
        )
        .rename({"stock": "symbol"})
        .sort(["symbol", "date"])
    )
    return agg


def load_cb_stock_table(
    cb_dir: Path | str = CB_DATA_DIR,
    start_date: dt.date = dt.date(2019, 12, 1),
    max_date: dt.date = dt.date(2024, 12, 31),
) -> pl.DataFrame:
    """Load `cb_quant_db` tables strictly <= `max_date` and compute causal CB stock-day table."""
    if max_date >= HOLDOUT_START:
        raise ValueError(f"max_date {max_date} violates holdout boundary {HOLDOUT_START}")
    cb = Path(cb_dir)
    con = duckdb.connect(config={"memory_limit": "1.5GB", "threads": 3})
    try:
        bond_daily = con.sql(
            f"""
            SELECT symbol, trading_date AS date, close, volume
            FROM read_parquet('{(cb / 'parquet/bond_daily').as_posix()}/**/*.parquet',
                              hive_partitioning=1, union_by_name=1)
            WHERE trading_date >= DATE '{start_date.isoformat()}'
              AND trading_date <= DATE '{max_date.isoformat()}'
            """
        ).pl()
        master = con.sql(
            f"""
            SELECT symbol, underlying_code
            FROM read_parquet('{(cb / 'parquet/instrument_master/source=eastmoney').as_posix()}/**/*.parquet')
            """
        ).pl()
        val = con.sql(
            f"""
            SELECT bond_code, trading_date AS date, premium_pct
            FROM read_parquet('{(cb / 'valuation_audit.parquet').as_posix()}')
            WHERE trading_date >= DATE '{start_date.isoformat()}'
              AND trading_date <= DATE '{max_date.isoformat()}'
            """
        ).pl()
    finally:
        con.close()

    return compute_cb_stock_table(bond_daily, master, val, max_date=max_date)


def attach_cb_edge_features(
    panel_df: pl.DataFrame,
    cb_stock_table: pl.DataFrame,
) -> pl.DataFrame:
    """Attach the 4 causal CB edge features aligned row-for-row with `panel_df`.

    `panel_df` must contain `['symbol', 'date', 'ret1', 'ret5']`.
    Returns DataFrame with `['symbol', 'date', *CB_FEATURE_NAMES]` in exact input order.
    """
    joined = panel_df.select("symbol", "date", "ret1", "ret5").join(
        cb_stock_table, on=["symbol", "date"], how="left", maintain_order="left"
    )
    out = joined.select(
        "symbol",
        "date",
        pl.col("cb_exists").fill_null(0.0).cast(pl.Float32).alias("cb_exists"),
        pl.col("cb_premium_pct").cast(pl.Float32).alias("cb_premium_pct"),
        (pl.col("cb_ret1").cast(pl.Float64) - pl.col("ret1").cast(pl.Float64))
        .cast(pl.Float32)
        .alias("cb_excess_ret1"),
        (pl.col("cb_ret5").cast(pl.Float64) - pl.col("ret5").cast(pl.Float64))
        .cast(pl.Float32)
        .alias("cb_excess_ret5"),
    )
    return out
