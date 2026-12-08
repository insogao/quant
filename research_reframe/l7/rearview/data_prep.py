"""Unified 2011–2024 daily panel, causal ST/limit fixes, pre-window features, I060 flags, & VWAP5 cache for L7 REARVIEW.

Strictly enforces `date <= 2024-12-31` on every load, never touches `D:\\quant\\qmt`,
and reuses canonical EXEC_v2 limit/board rules from `research_reframe.common.exec_v2`.
"""
from __future__ import annotations

import datetime as dt
import gc
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pandas as pd

from research_reframe.common.config import (
    MAX_ALLOWED_DATE,
    QUANT_ROOT,
    REFRAME_ROOT,
    assert_max_date_le_2024,
)
DAILY_EXT_PATH: Path = REFRAME_ROOT / "data" / "daily_ext_2011_2019.parquet"
from research_reframe.common.data import (
    is_b_share_expr,
    is_bse_expr,
    load_truncated_panel,
)
from research_reframe.common.exec_v2 import (
    BSE_LAUNCH_DATE,
    CHINEXT_20PCT_DATE,
    MAIN_REG_IPO_DATE,
    is_bse_sym,
)
from research_reframe.l7.ind1.audit_a import AUCTION_CACHE_PATH
from research_reframe.l7.ind1.date_guard import IND1_MAX_DATE, list_minute_parquets_le_2024
from research_reframe.l7.ind1.study_d import CST_OFFSET_MS, M5_VWAP_20_21_CACHE
from research_reframe.l7.rearview.exits import MarketMatrices

REARVIEW_DIR: Path = REFRAME_ROOT / "l7" / "rearview"
RESULTS_DIR: Path = REARVIEW_DIR / "results"
M5_VWAP_13_19_CACHE: Path = RESULTS_DIR / "m5_vwap_2013_2019.parquet"
PANEL_CACHE_PATH: Path = RESULTS_DIR / "rearview_panel_2011_2024.parquet"

# 46 strictly causal pre-window K-line features (20/60/120/250d) used for GMM + LGBM
FEATURE_COLS: list[str] = [
    # Return paths (12)
    "ret_1d", "ret_5d", "ret_10d", "ret_20d", "ret_60d", "ret_120d", "ret_250d",
    "ret_20_60", "pos_in_60d", "pos_in_250d", "dd_from_60d_hi", "dd_from_250d_hi",
    # Volatility & compression (8)
    "vol_5d", "vol_20d", "vol_60d", "vol_ratio_5_20", "vol_ratio_20_60",
    "atr14_pct", "hl_range_20_60", "bb_width_20",
    # Volume shrink / expand & size proxy (8)
    "vol_ratio_1_20", "vol_ratio_5_20_v", "vol_ratio_5_60_v", "vol_ratio_20_60_v",
    "max_vol20_over_med60", "amt20_log", "amt_ratio_5_20", "down_vol_share_20",
    # Candlestick / shadows (7)
    "body_pct", "abs_body_pct", "upper_shadow_pct", "lower_shadow_pct",
    "upper_shadow_m20", "lower_shadow_m20", "up_days_share_20",
    # Limit counts (5)
    "lu_cnt_5", "lu_cnt_20", "lu_cnt_60", "ld_cnt_20", "ld_cnt_60",
    # MA shape & Z-ge trend indicators (6)
    "c_over_ma5", "c_over_ma20", "c_over_ma60", "ma5_over_ma20", "ma20_over_ma60",
    "white_over_yellow",
    # Relative strength & price level (4)
    "rs_20_mkt", "rs_60_mkt", "rs_20_sw1", "price_log",
]


# ---------------------------------------------------------------------------
# Pure Formula Helpers (shared with unit tests)
# ---------------------------------------------------------------------------

def compute_i060_flags_exprs() -> list[pl.Expr]:
    """Polars expressions for Amendment v0.2a (I060) indicators, strictly causal per symbol.

    Assumes dataframe is sorted by `["symbol", "date"]` and has `adj_open`, `adj_low`,
    `adj_close`, `adj_vol` (`amount / adj_close`).
    """
    white = (
        pl.col("adj_close")
        .ewm_mean(span=10, adjust=False, min_samples=1)
        .over("symbol")
        .ewm_mean(span=10, adjust=False, min_samples=1)
        .over("symbol")
    )
    ma14 = pl.col("adj_close").rolling_mean(14, min_samples=14).over("symbol")
    ma28 = pl.col("adj_close").rolling_mean(28, min_samples=28).over("symbol")
    ma57 = pl.col("adj_close").rolling_mean(57, min_samples=57).over("symbol")
    ma114 = pl.col("adj_close").rolling_mean(114, min_samples=114).over("symbol")
    yellow = (ma14 + ma28 + ma57 + ma114) / 4.0

    # Strictly prior t-20..t-1 max volume and prior t-60..t-1 median volume
    max_v20_prev = pl.col("adj_vol").shift(1).rolling_max(20, min_samples=20).over("symbol")
    med_v60_prev = pl.col("adj_vol").shift(1).rolling_median(60, min_samples=60).over("symbol")
    prev_v = pl.col("adj_vol").shift(1).over("symbol")

    return [
        white.alias("white_line"),
        yellow.alias("yellow_line"),
        max_v20_prev.alias("_max_v20_prev"),
        med_v60_prev.alias("_med_v60_prev"),
        prev_v.alias("_prev_adj_vol"),
    ]


def attach_i060_booleans(df: pl.DataFrame) -> pl.DataFrame:
    """Compute exact frozen Amendment v0.2a (I060) A, B, C booleans on a symbol-sorted frame."""
    out = df.with_columns(compute_i060_flags_exprs()).with_columns(
        (pl.col("white_line") > pl.col("yellow_line")).fill_null(False).alias("i060_A"),
        (
            (pl.col("_med_v60_prev") > 0.0)
            & (pl.col("_max_v20_prev") >= 2.0 * pl.col("_med_v60_prev"))
        ).fill_null(False).alias("i060_B"),
        (
            (pl.col("adj_vol") < pl.col("_prev_adj_vol"))
            & (((pl.col("adj_close") - pl.col("adj_open")).abs() / pl.col("adj_open")) < 0.02)
            & (pl.col("adj_low") <= pl.col("white_line"))
            & (pl.col("adj_close") >= pl.col("yellow_line"))
        ).fill_null(False).alias("i060_C"),
        (
            pl.when(pl.col("_med_v60_prev") > 0.0)
            .then(pl.col("_max_v20_prev") / pl.col("_med_v60_prev"))
            .otherwise(None)
        ).alias("max_vol20_over_med60"),
        (
            pl.when(pl.col("yellow_line") > 0.0)
            .then(pl.col("white_line") / pl.col("yellow_line") - 1.0)
            .otherwise(None)
        ).alias("white_over_yellow"),
    ).drop(["_max_v20_prev", "_med_v60_prev", "_prev_adj_vol"])
    return out


def attach_i060b_booleans(df: pl.DataFrame) -> pl.DataFrame:
    """Compute exact frozen Amendment v0.2b (I060b) booleans on a symbol-sorted frame.

    Requires columns: `symbol`, `date`, `adj_open`, `adj_high`, `adj_low`, `adj_close`, `adj_vol`.
    If `white_line` / `yellow_line` are absent, computes them identically to `attach_i060_booleans`.
    """
    base = df
    if "white_line" not in base.columns or "yellow_line" not in base.columns:
        base = base.with_columns(compute_i060_flags_exprs()).drop(
            [c for c in ("_max_v20_prev", "_med_v60_prev", "_prev_adj_vol") if c in base.columns]
        )

    prev_v = pl.col("adj_vol").shift(1).over("symbol")
    prev_c = pl.col("adj_close").shift(1).over("symbol")
    prev_h = pl.col("adj_high").shift(1).over("symbol")
    med_v60_prev = pl.col("adj_vol").shift(1).rolling_median(60, min_samples=60).over("symbol")
    max_v20_prev = pl.col("adj_vol").shift(1).rolling_max(20, min_samples=20).over("symbol")
    low_120 = pl.col("adj_low").rolling_min(120, min_samples=120).over("symbol")

    # Standard 9-day KDJ (TDX SMA(X, 3, 1) == ewm_mean(alpha=1/3, adjust=False))
    llv9 = pl.col("adj_low").rolling_min(9, min_samples=9).over("symbol")
    hhv9 = pl.col("adj_high").rolling_max(9, min_samples=9).over("symbol")
    rsv = (
        pl.when((hhv9 - llv9) > 1e-12)
        .then((pl.col("adj_close") - llv9) / (hhv9 - llv9) * 100.0)
        .otherwise(50.0)
        .fill_null(50.0)
    )

    # Day-level volume events (evaluated at each day u before shifting into [t-20..t-1])
    is_tianliang_u = (med_v60_prev > 0.0) & (pl.col("adj_vol") >= 4.0 * med_v60_prev)
    is_hi_vol_down_u = (prev_v > 0.0) & (pl.col("adj_vol") >= 2.0 * prev_v) & (pl.col("adj_close") < prev_c)
    is_valid_up_beiliang_u = (
        (prev_v > 0.0)
        & (med_v60_prev > 0.0)
        & (pl.col("adj_vol") >= 2.0 * prev_v)
        & (pl.col("adj_close") > prev_c)
        & (~is_tianliang_u)
    )

    out = (
        base.with_columns(
            rsv.alias("_rsv9"),
            is_valid_up_beiliang_u.fill_null(False).cast(pl.Int32).alias("_is_up_bl"),
            (is_tianliang_u | is_hi_vol_down_u).fill_null(False).cast(pl.Int32).alias("_is_bad_vol"),
            pl.when(is_valid_up_beiliang_u.fill_null(False))
            .then(pl.col("adj_vol"))
            .otherwise(None)
            .alias("_up_bl_vol"),
            max_v20_prev.alias("_max_v20_prev_b"),
            prev_h.alias("_prev_adj_high"),
            low_120.alias("_low_120"),
            pl.col("yellow_line").shift(5).over("symbol").alias("_yellow_lag5"),
        )
        .with_columns(
            pl.col("_rsv9").ewm_mean(alpha=1.0 / 3.0, adjust=False, min_samples=1).over("symbol").alias("_kdj_k"),
        )
        .with_columns(
            pl.col("_kdj_k").ewm_mean(alpha=1.0 / 3.0, adjust=False, min_samples=1).over("symbol").alias("_kdj_d"),
        )
        .with_columns(
            (3.0 * pl.col("_kdj_k") - 2.0 * pl.col("_kdj_d")).alias("kdj_j9"),
            pl.col("_is_up_bl").shift(1).rolling_sum(20, min_samples=20).over("symbol").alias("_cnt_up_bl_20"),
            pl.col("_is_bad_vol").shift(1).rolling_sum(20, min_samples=20).over("symbol").alias("_cnt_bad_vol_20"),
            # Most recent valid up-day 倍量 volume in strictly [t-20..t-1]
            pl.col("_up_bl_vol").forward_fill(limit=19).over("symbol").shift(1).over("symbol").alias("_recent_bl_vol"),
        )
        .with_columns(
            pl.coalesce([pl.col("_recent_bl_vol"), pl.col("_max_v20_prev_b")]).alias("_ref_burst_vol"),
        )
        .with_columns(
            # Exclusions: no gap-up, no long upper shadow (<3%), cumulative rise from 120d low < 75%
            (
                (pl.col("adj_open") <= pl.col("_prev_adj_high"))
                & (
                    (pl.col("adj_high") - pl.max_horizontal("adj_open", "adj_close"))
                    / pl.col("adj_close").clip(lower_bound=1e-9)
                    < 0.03
                )
                & (pl.col("_low_120") > 0.0)
                & ((pl.col("adj_close") / pl.col("_low_120") - 1.0) < 0.75)
            )
            .fill_null(False)
            .alias("i060b_excl_pass"),
            # A_b: Uptrend (white > yellow AND yellow 5d slope >= 0)
            (
                (pl.col("white_line") > pl.col("yellow_line"))
                & (pl.col("yellow_line") >= pl.col("_yellow_lag5"))
            )
            .fill_null(False)
            .alias("i060b_A_raw"),
            # B_b: >=1 valid up-day 倍量 in [t-20..t-1] AND 0 天量/high-vol-down days in [t-20..t-1]
            (
                (pl.col("_cnt_up_bl_20") >= 1)
                & (pl.col("_cnt_bad_vol_20") == 0)
            )
            .fill_null(False)
            .alias("i060b_B_raw"),
            # C_b: Quiet pullback (J < 13, vol <= 0.5*burst_vol, |C-O|/O < 2%, low <= white, close >= yellow)
            (
                (pl.col("kdj_j9") < 13.0)
                & (pl.col("_ref_burst_vol") > 0.0)
                & (pl.col("adj_vol") <= 0.5 * pl.col("_ref_burst_vol"))
                & (((pl.col("adj_close") - pl.col("adj_open")).abs() / pl.col("adj_open")) < 0.02)
                & (pl.col("adj_low") <= pl.col("white_line"))
                & (pl.col("adj_close") >= pl.col("yellow_line"))
            )
            .fill_null(False)
            .alias("i060b_C_raw"),
        )
        .with_columns(
            (pl.col("i060b_A_raw") & pl.col("i060b_excl_pass")).alias("i060b_A"),
            (pl.col("i060b_B_raw") & pl.col("i060b_excl_pass")).alias("i060b_B"),
            (pl.col("i060b_C_raw") & pl.col("i060b_excl_pass")).alias("i060b_C"),
        )
        .drop([
            "_rsv9", "_kdj_k", "_kdj_d", "_is_up_bl", "_is_bad_vol", "_up_bl_vol",
            "_max_v20_prev_b", "_prev_adj_high", "_low_120", "_yellow_lag5",
            "_cnt_up_bl_20", "_cnt_bad_vol_20", "_recent_bl_vol", "_ref_burst_vol",
        ])
    )
    return out


# ---------------------------------------------------------------------------
# 09:31–09:35 VWAP5 Cache (2013–2019 + existing 2020–2024 caches)
# ---------------------------------------------------------------------------

def build_or_load_m5_vwap_all() -> pl.DataFrame:
    """Return 09:31–09:35 `m5_vwap` across 2013–2024 (strictly <= 2024-12-31)."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if not M5_VWAP_13_19_CACHE.exists():
        print("[REARVIEW] Streaming 09:31–09:35 m5_vwap for 2013–2019...", flush=True)
        parts: list[pl.DataFrame] = []
        for yr, path in list_minute_parquets_le_2024(2013, 2019):
            ty = time.perf_counter()
            morn = (
                pl.scan_parquet(path)
                .select("symbol", "ts", "volume", "amount")
                .filter(~is_b_share_expr("symbol"))
                .with_columns(
                    (((pl.col("ts") + CST_OFFSET_MS) // 60000) % 1440).cast(pl.Int16).alias("cst_min"),
                    ((pl.col("ts") + CST_OFFSET_MS) // 86400000).cast(pl.Date).alias("date"),
                )
                .filter(
                    (pl.col("date") <= pl.lit(IND1_MAX_DATE))
                    & (pl.col("cst_min") >= 571)
                    & (pl.col("cst_min") <= 575)
                )
                .group_by(["symbol", "date"])
                .agg(
                    pl.col("amount").sum().cast(pl.Float64).alias("m5_amt"),
                    pl.col("volume").sum().cast(pl.Float64).alias("m5_vol"),
                )
                .with_columns(
                    pl.when((pl.col("m5_vol") > 0.0) & (pl.col("m5_amt") > 0.0))
                    .then((pl.col("m5_amt") / pl.col("m5_vol")).cast(pl.Float32))
                    .otherwise(pl.lit(None, dtype=pl.Float32))
                    .alias("m5_vwap")
                )
                .select("symbol", "date", "m5_vwap")
                .collect(engine="streaming")
            )
            assert_max_date_le_2024(morn, f"m5_vwap_{yr}", "date")
            parts.append(morn)
            print(f"  [m5_vwap {yr}] {len(morn):,} rows in {time.perf_counter()-ty:.1f}s", flush=True)
        df_13_19 = pl.concat(parts, how="vertical").sort(["date", "symbol"])
        df_13_19.write_parquet(M5_VWAP_13_19_CACHE, compression="zstd")
    else:
        df_13_19 = pl.read_parquet(M5_VWAP_13_19_CACHE).select("symbol", "date", pl.col("m5_vwap").cast(pl.Float32))
        assert_max_date_le_2024(df_13_19, "m5_vwap_13_19_cache", "date")

    df_20_21 = pl.read_parquet(M5_VWAP_20_21_CACHE).select("symbol", "date", pl.col("m5_vwap").cast(pl.Float32))
    df_22_24 = pl.read_parquet(AUCTION_CACHE_PATH).select("symbol", "date", pl.col("m5_vwap").cast(pl.Float32))
    assert_max_date_le_2024(df_20_21, "m5_vwap_20_21", "date")
    assert_max_date_le_2024(df_22_24, "m5_vwap_22_24", "date")

    out = pl.concat([df_13_19, df_20_21, df_22_24], how="vertical").unique(subset=["symbol", "date"], keep="last")
    assert_max_date_le_2024(out, "m5_vwap_all", "date")
    return out
# ---------------------------------------------------------------------------
# Unified 2011–2024 Panel Builder (Causal ST, Limits, Features, I060)
# ---------------------------------------------------------------------------

def _classify_board_pl(sym_col: str = "symbol") -> pl.Expr:
    s = pl.col(sym_col)
    return (
        pl.when(is_bse_expr(sym_col))
        .then(pl.lit("bse"))
        .when(s.str.starts_with("688") | s.str.starts_with("689"))
        .then(pl.lit("star"))
        .when(s.str.starts_with("300") | s.str.starts_with("301") | s.str.starts_with("302"))
        .then(pl.lit("chinext"))
        .otherwise(pl.lit("main"))
    )


def build_or_load_unified_panel(use_cache: bool = True) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Build or load the unified 2011–2024 daily panel with EXEC_v2 limits, causal ST, features, & I060."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    st_audit_path = RESULTS_DIR / "st_proxy_audit.json"
    if use_cache and PANEL_CACHE_PATH.exists() and st_audit_path.exists():
        import json
        df = pl.read_parquet(PANEL_CACHE_PATH)
        assert_max_date_le_2024(df, "rearview_panel_cache", "date")
        audit = json.loads(st_audit_path.read_text(encoding="utf-8"))
        return df, audit

    t0 = time.perf_counter()
    print("[REARVIEW] Building unified 2011–2024 daily panel (hard cap <= 2024-12-31)...", flush=True)

    # 1. Load 2011–2019 daily_ext
    d11_19 = (
        pl.scan_parquet(DAILY_EXT_PATH)
        .filter(
            (pl.col("date") >= pl.lit(dt.date(2011, 1, 1)))
            & (pl.col("date") <= pl.lit(dt.date(2019, 12, 31)))
            & pl.col("is_tradable").fill_null(False)
            & (~is_b_share_expr("symbol"))
            & (pl.col("amount") > 0.0)
            & pl.col("close").is_finite()
            & (pl.col("close") > 0.0)
            & (pl.col("open") > 0.0)
        )
        .select(
            pl.col("symbol").cast(pl.Utf8),
            pl.col("date").cast(pl.Date),
            pl.col("open").cast(pl.Float64),
            pl.col("high").cast(pl.Float64),
            pl.col("low").cast(pl.Float64),
            pl.col("close").cast(pl.Float64),
            pl.col("volume").cast(pl.Float64),
            pl.col("amount").cast(pl.Float64),
            pl.col("adj_factor").cast(pl.Float64).alias("factor"),
            pl.col("sw_l1").cast(pl.Utf8),
            pl.col("actual_action").fill_null(False).alias("actual_action"),
            pl.col("suspect_action_v2").fill_null(False).alias("suspect_action"),
            pl.col("is_present_on_start_date").fill_null(False).alias("present_2011_start"),
            pl.lit(None, dtype=pl.Boolean).alias("loader_st_proxy"),
        )
        .collect(engine="streaming")
    )
    assert_max_date_le_2024(d11_19, "rearview_2011_2019", "date")

    # 2. Load 2020–2024 truncated panel (zero pre-launch BSE rows)
    cols_20_24 = [
        "symbol", "date", "open", "high", "low", "close", "volume", "amount",
        "factor", "sw_l1", "suspect_action", "st_proxy",
    ]
    d20_24 = (
        load_truncated_panel(use_cache=True, columns=cols_20_24)
        .filter(
            (pl.col("date") >= pl.lit(dt.date(2020, 1, 1)))
            & (pl.col("date") <= pl.lit(MAX_ALLOWED_DATE))
            & (~is_b_share_expr("symbol"))
            & (pl.col("amount") > 0.0)
            & pl.col("close").is_finite()
            & (pl.col("close") > 0.0)
            & (pl.col("open") > 0.0)
        )
        .select(
            pl.col("symbol").cast(pl.Utf8),
            pl.col("date").cast(pl.Date),
            pl.col("open").cast(pl.Float64),
            pl.col("high").cast(pl.Float64),
            pl.col("low").cast(pl.Float64),
            pl.col("close").cast(pl.Float64),
            pl.col("volume").cast(pl.Float64),
            pl.col("amount").cast(pl.Float64),
            pl.col("factor").cast(pl.Float64),
            pl.col("sw_l1").cast(pl.Utf8),
            pl.lit(False).alias("actual_action"),
            pl.col("suspect_action").fill_null(False).alias("suspect_action"),
            pl.lit(False).alias("present_2011_start"),
            pl.col("st_proxy").cast(pl.Boolean).alias("loader_st_proxy"),
        )
    )
    assert_max_date_le_2024(d20_24, "rearview_2020_2024", "date")

    # 3. Concatenate seamlessly & unify symbol-level metadata
    df = pl.concat([d11_19, d20_24], how="vertical").sort(["symbol", "date"])
    del d11_19, d20_24
    gc.collect()

    # Global trading calendar day_id (0 .. T-1)
    cal = df.select("date").unique().sort("date").with_row_index("day_id").with_columns(pl.col("day_id").cast(pl.Int32))
    df = df.join(cal, on="date", how="left").sort(["symbol", "date"])

    # Determine present_on_2011_start per symbol across full span & continuous obs_day_num
    df = df.with_columns(
        pl.col("present_2011_start").any().over("symbol").alias("is_seasoned_2011"),
        pl.col("date").min().over("symbol").alias("_first_date"),
        pl.int_range(0, pl.len()).over("symbol").cast(pl.Int32).alias("ipo_age_raw"),
        _classify_board_pl("symbol").alias("board"),
        is_bse_expr("symbol").alias("is_bse"),
    ).with_columns(
        # Effective listing age in traded sessions: seasoned 2011-01-04 stocks get +1000 so >= 60 is always True
        pl.when(pl.col("is_seasoned_2011") | (pl.col("_first_date") <= pl.lit(dt.date(2011, 1, 10))))
        .then(pl.col("ipo_age_raw") + 1000)
        .otherwise(pl.col("ipo_age_raw"))
        .alias("obs_day_num"),
    ).drop("_first_date")

    # Adjusted prices & strictly causal reference_close / ret_1d across the full 2011-2024 span
    df = df.with_columns(
        (pl.col("open") * pl.col("factor")).alias("adj_open"),
        (pl.col("high") * pl.col("factor")).alias("adj_high"),
        (pl.col("low") * pl.col("factor")).alias("adj_low"),
        (pl.col("close") * pl.col("factor")).alias("adj_close"),
        (pl.col("amount") / (pl.col("close") * pl.col("factor"))).alias("adj_vol"),
    ).with_columns(
        (
            pl.col("close").shift(1).over("symbol")
            * pl.col("factor").shift(1).over("symbol")
            / pl.col("factor")
        ).alias("ref_close"),
        (pl.col("adj_close") / pl.col("adj_close").shift(1).over("symbol") - 1.0).alias("ret_1d"),
        (
            (pl.col("factor") - pl.col("factor").shift(1).over("symbol")).abs()
            / pl.col("factor").shift(1).over("symbol").clip(lower_bound=1e-9)
            > 1e-4
        ).fill_null(False).alias("_factor_changed"),
    )

    # Uncapped IPO day (EXEC_v2 rule)
    is_uncapped_ipo = (
        (pl.col("obs_day_num") < 1000)
        & (
            ((pl.col("board") == "bse") & (pl.col("ipo_age_raw") == 0))
            | ((pl.col("board") == "star") & (pl.col("ipo_age_raw") < 5))
            | ((pl.col("board") == "chinext") & (pl.col("date") >= pl.lit(CHINEXT_20PCT_DATE)) & (pl.col("ipo_age_raw") < 5))
            | ((pl.col("board") == "chinext") & (pl.col("date") < pl.lit(CHINEXT_20PCT_DATE)) & (pl.col("ipo_age_raw") == 0))
            | ((pl.col("board") == "main") & (pl.col("date") >= pl.lit(MAIN_REG_IPO_DATE)) & (pl.col("ipo_age_raw") < 5))
            | ((pl.col("board") == "main") & (pl.col("date") < pl.lit(MAIN_REG_IPO_DATE)) & (pl.col("ipo_age_raw") == 0))
        )
    ).fill_null(False)
    df = df.with_columns(is_uncapped_ipo.alias("is_uncapped_ipo"))

    # 4. Causal ST proxy (REARVIEW v0.2 §1 exact rule: >=3 closes at +-5% limit in prior 60d & max|ret| <= 5.5%)
    ref_up5 = (pl.col("ref_close") * 1.05).round(2)
    ref_dn5 = (pl.col("ref_close") * 0.95).round(2)
    is_hit5_day = (
        (pl.col("board") == "main")
        & (~pl.col("is_uncapped_ipo"))
        & (~pl.col("actual_action"))
        & (~pl.col("_factor_changed"))
        & (~pl.col("suspect_action"))
        & pl.col("ref_close").is_finite()
        & (pl.col("ret_1d").abs() >= 0.045)
        & (pl.col("ret_1d").abs() <= 0.055)
        & (
            ((pl.col("close") - ref_up5).abs() <= 0.0101)
            | ((pl.col("close") - ref_dn5).abs() <= 0.0101)
        )
    ).cast(pl.Int32).fill_null(0)

    clean_abs_ret = (
        pl.when(
            (~pl.col("is_uncapped_ipo"))
            & (~pl.col("suspect_action"))
            & (~pl.col("_factor_changed"))
            & pl.col("ret_1d").is_finite()
        )
        .then(pl.col("ret_1d").abs())
        .otherwise(None)
    )

    df = df.with_columns(
        is_hit5_day.alias("_hit5"),
        clean_abs_ret.alias("_clean_abs_ret"),
    ).with_columns(
        pl.col("_hit5").shift(1).rolling_sum(60, min_samples=1).over("symbol").alias("_hits5_60d"),
        pl.col("_clean_abs_ret").shift(1).rolling_max(60, min_samples=1).over("symbol").alias("_max_ret_60d"),
    ).with_columns(
        (
            (pl.col("board") == "main")
            & (pl.col("_hits5_60d").fill_null(0) >= 3)
            & (pl.col("_max_ret_60d").fill_null(0.0) <= 0.055)
        ).alias("st_proxy_v2")
    ).drop(["_hit5", "_clean_abs_ret", "_hits5_60d", "_max_ret_60d", "_factor_changed"])

    # Audit st_proxy_v2 against loader_st_proxy on 2020-2024 Main board
    sub_audit = df.filter((pl.col("date") >= pl.lit(dt.date(2020, 1, 1))) & (pl.col("board") == "main"))
    tp = int(sub_audit.filter(pl.col("st_proxy_v2") & pl.col("loader_st_proxy").fill_null(False)).height)
    fp = int(sub_audit.filter(pl.col("st_proxy_v2") & (~pl.col("loader_st_proxy").fill_null(False))).height)
    fn = int(sub_audit.filter((~pl.col("st_proxy_v2")) & pl.col("loader_st_proxy").fill_null(False)).height)
    tn = int(sub_audit.filter((~pl.col("st_proxy_v2")) & (~pl.col("loader_st_proxy").fill_null(False))).height)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    st_rate_11_19 = float(df.filter((pl.col("date") <= pl.lit(dt.date(2019, 12, 31))) & (pl.col("board") == "main"))["st_proxy_v2"].mean())
    st_rate_20_24_v2 = float(sub_audit["st_proxy_v2"].mean())
    st_rate_20_24_loader = float(sub_audit["loader_st_proxy"].fill_null(False).mean())
    st_audit = {
        "note": "No dated official ST name-prefix table exists on disk (IND1-A P1-19). Comparing REARVIEW v0.2 strict causal proxy (>=3 +-5% limit hits in 60d & max|ret|_60d<=5.5%) vs data_loader.py 1-hit/20d st_proxy on 2020-2024 Main board.",
        "main_2020_2024_n": tp + fp + fn + tn,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision_vs_loader_st_proxy": round(prec, 4),
        "recall_vs_loader_st_proxy": round(rec, 4),
        "f1_vs_loader_st_proxy": round(f1, 4),
        "st_rate_2011_2019_main_v2": round(st_rate_11_19, 5),
        "st_rate_2020_2024_main_v2": round(st_rate_20_24_v2, 5),
        "st_rate_2020_2024_main_loader": round(st_rate_20_24_loader, 5),
    }
    print(f"  [ST audit] 2011-19 v2 rate={st_rate_11_19:.3%}, 2020-24 v2={st_rate_20_24_v2:.3%} vs loader={st_rate_20_24_loader:.3%} (prec={prec:.3f}, rec={rec:.3f})", flush=True)

    # Active ST flag: st_proxy_v2 across 2011-2024 (consistent causal rule without 2020 seam jump!)
    df = df.with_columns(pl.col("st_proxy_v2").alias("st_as_of_t"))

    # 5. Recompute EXEC_v2 statutory limit prices (0.01 RMB rounded)
    lim_rate = (
        pl.when(pl.col("is_uncapped_ipo"))
        .then(pl.lit(None, dtype=pl.Float64))
        .when(pl.col("board") == "bse")
        .then(pl.when(pl.col("date") >= pl.lit(BSE_LAUNCH_DATE)).then(0.30).otherwise(None))
        .when(pl.col("board") == "star")
        .then(0.20)
        .when(pl.col("board") == "chinext")
        .then(pl.when(pl.col("date") >= pl.lit(CHINEXT_20PCT_DATE)).then(0.20).otherwise(0.10))
        .otherwise(pl.when(pl.col("st_as_of_t")).then(0.05).otherwise(0.10))
    )
    df = df.with_columns(
        lim_rate.alias("lim_rate"),
        (pl.col("ref_close") * (1.0 + lim_rate)).round(2).alias("lim_up"),
        (pl.col("ref_close") * (1.0 - lim_rate)).round(2).alias("lim_dn"),
    ).with_columns(
        (pl.col("lim_up").is_not_null() & (pl.col("close") >= pl.col("lim_up") - 0.005)).fill_null(False).alias("is_lu_close"),
        (pl.col("lim_dn").is_not_null() & (pl.col("close") <= pl.col("lim_dn") + 0.005)).fill_null(False).alias("is_ld_close"),
        (pl.col("lim_up").is_not_null() & (pl.col("open") >= pl.col("lim_up") - 0.01 - 1e-6)).fill_null(False).alias("is_lu_open"),
        (pl.col("lim_dn").is_not_null() & (pl.col("open") <= pl.col("lim_dn") + 0.005)).fill_null(False).alias("is_ld_open"),
    )

    # 6. Causal delisting-arrangement detector (seasoned stock with non-split crash in prior 30 sessions)
    crash_thr = pl.when(pl.col("lim_rate").fill_null(0.10) >= 0.20).then(-0.35).otherwise(-0.25)
    is_crash = (
        (pl.col("obs_day_num") >= 60)
        & (~pl.col("is_uncapped_ipo"))
        & (~pl.col("suspect_action"))
        & (~pl.col("actual_action"))
        & (pl.col("ret_1d") < crash_thr)
    ).cast(pl.Int32).fill_null(0)
    df = df.with_columns(
        (is_crash.shift(1).rolling_max(30, min_samples=1).over("symbol").fill_null(0) > 0).alias("is_delist_arrange")
    )

    # 7. Strictly causal 20/60/120/250d pre-window K-line features + Amendment v0.2a (I060)
    print("  Computing 46 causal pre-window features + I060 flags...", flush=True)
    df = attach_i060_booleans(df)

    # Auxiliary series for rolling calculations
    prev_ac = pl.col("adj_close").shift(1).over("symbol")
    tr_pct = (
        pl.max_horizontal(
            pl.col("adj_high") - pl.col("adj_low"),
            (pl.col("adj_high") - prev_ac).abs(),
            (pl.col("adj_low") - prev_ac).abs(),
        )
        / prev_ac.clip(lower_bound=1e-9)
    )
    hl_pct = (pl.col("adj_high") - pl.col("adj_low")) / pl.col("adj_close").clip(lower_bound=1e-9)
    body_pct = (pl.col("adj_close") - pl.col("adj_open")) / pl.col("adj_open").clip(lower_bound=1e-9)
    up_sh = (pl.col("adj_high") - pl.max_horizontal("adj_open", "adj_close")) / pl.col("adj_close").clip(lower_bound=1e-9)
    dn_sh = (pl.min_horizontal("adj_open", "adj_close") - pl.col("adj_low")) / pl.col("adj_close").clip(lower_bound=1e-9)

    df = df.with_columns(
        tr_pct.alias("_tr_pct"),
        hl_pct.alias("_hl_pct"),
        body_pct.alias("body_pct"),
        body_pct.abs().alias("abs_body_pct"),
        up_sh.alias("upper_shadow_pct"),
        dn_sh.alias("lower_shadow_pct"),
        (pl.col("ret_1d") > 0.0).cast(pl.Float64).alias("_is_up"),
        pl.when(pl.col("ret_1d") < 0.0).then(pl.col("adj_vol")).otherwise(0.0).alias("_dn_vol"),
    ).with_columns(
        # Return paths
        (pl.col("adj_close") / pl.col("adj_close").shift(5).over("symbol") - 1.0).alias("ret_5d"),
        (pl.col("adj_close") / pl.col("adj_close").shift(10).over("symbol") - 1.0).alias("ret_10d"),
        (pl.col("adj_close") / pl.col("adj_close").shift(20).over("symbol") - 1.0).alias("ret_20d"),
        (pl.col("adj_close") / pl.col("adj_close").shift(60).over("symbol") - 1.0).alias("ret_60d"),
        (pl.col("adj_close") / pl.col("adj_close").shift(120).over("symbol") - 1.0).alias("ret_120d"),
        (pl.col("adj_close") / pl.col("adj_close").shift(250).over("symbol") - 1.0).alias("ret_250d"),
        pl.col("adj_high").rolling_max(60, min_samples=20).over("symbol").alias("_hi60"),
        pl.col("adj_low").rolling_min(60, min_samples=20).over("symbol").alias("_lo60"),
        pl.col("adj_high").rolling_max(250, min_samples=120).over("symbol").alias("_hi250"),
        pl.col("adj_low").rolling_min(250, min_samples=120).over("symbol").alias("_lo250"),
        # Volatilities
        pl.col("ret_1d").rolling_std(5, min_samples=5).over("symbol").alias("vol_5d"),
        pl.col("ret_1d").rolling_std(20, min_samples=15).over("symbol").alias("vol_20d"),
        pl.col("ret_1d").rolling_std(60, min_samples=40).over("symbol").alias("vol_60d"),
        pl.col("_tr_pct").rolling_mean(14, min_samples=10).over("symbol").alias("atr14_pct"),
        pl.col("_hl_pct").rolling_mean(20, min_samples=15).over("symbol").alias("_hl20"),
        pl.col("_hl_pct").rolling_mean(60, min_samples=40).over("symbol").alias("_hl60"),
        pl.col("adj_close").rolling_std(20, min_samples=15).over("symbol").alias("_cstd20"),
        # Volume & Amount
        pl.col("adj_vol").rolling_mean(5, min_samples=5).over("symbol").alias("_v5"),
        pl.col("adj_vol").rolling_mean(20, min_samples=15).over("symbol").alias("_v20"),
        pl.col("adj_vol").rolling_mean(60, min_samples=40).over("symbol").alias("_v60"),
        pl.col("_dn_vol").rolling_sum(20, min_samples=15).over("symbol").alias("_dn_v20"),
        pl.col("adj_vol").rolling_sum(20, min_samples=15).over("symbol").alias("_tot_v20"),
        pl.col("amount").rolling_mean(5, min_samples=5).over("symbol").alias("_amt5"),
        pl.col("amount").rolling_mean(20, min_samples=15).over("symbol").alias("amount20"),
        # Shadows & Up days
        pl.col("upper_shadow_pct").rolling_mean(20, min_samples=15).over("symbol").alias("upper_shadow_m20"),
        pl.col("lower_shadow_pct").rolling_mean(20, min_samples=15).over("symbol").alias("lower_shadow_m20"),
        pl.col("_is_up").rolling_mean(20, min_samples=15).over("symbol").alias("up_days_share_20"),
        # Limit counts
        pl.col("is_lu_close").cast(pl.Float64).rolling_sum(5, min_samples=5).over("symbol").alias("lu_cnt_5"),
        pl.col("is_lu_close").cast(pl.Float64).rolling_sum(20, min_samples=15).over("symbol").alias("lu_cnt_20"),
        pl.col("is_lu_close").cast(pl.Float64).rolling_sum(60, min_samples=40).over("symbol").alias("lu_cnt_60"),
        pl.col("is_ld_close").cast(pl.Float64).rolling_sum(20, min_samples=15).over("symbol").alias("ld_cnt_20"),
        pl.col("is_ld_close").cast(pl.Float64).rolling_sum(60, min_samples=40).over("symbol").alias("ld_cnt_60"),
        # Moving averages
        pl.col("adj_close").rolling_mean(5, min_samples=5).over("symbol").alias("_ma5"),
        pl.col("adj_close").rolling_mean(20, min_samples=15).over("symbol").alias("_ma20"),
        pl.col("adj_close").rolling_mean(60, min_samples=40).over("symbol").alias("_ma60"),
    ).with_columns(
        (pl.col("ret_60d") - pl.col("ret_20d")).alias("ret_20_60"),
        ((pl.col("adj_close") - pl.col("_lo60")) / (pl.col("_hi60") - pl.col("_lo60")).clip(lower_bound=1e-9)).alias("pos_in_60d"),
        ((pl.col("adj_close") - pl.col("_lo250")) / (pl.col("_hi250") - pl.col("_lo250")).clip(lower_bound=1e-9)).alias("pos_in_250d"),
        (pl.col("adj_close") / pl.col("_hi60").clip(lower_bound=1e-9) - 1.0).alias("dd_from_60d_hi"),
        (pl.col("adj_close") / pl.col("_hi250").clip(lower_bound=1e-9) - 1.0).alias("dd_from_250d_hi"),
        (pl.col("vol_5d") / pl.col("vol_20d").clip(lower_bound=1e-6)).alias("vol_ratio_5_20"),
        (pl.col("vol_20d") / pl.col("vol_60d").clip(lower_bound=1e-6)).alias("vol_ratio_20_60"),
        (pl.col("_hl20") / pl.col("_hl60").clip(lower_bound=1e-6)).alias("hl_range_20_60"),
        (4.0 * pl.col("_cstd20") / pl.col("_ma20").clip(lower_bound=1e-9)).alias("bb_width_20"),
        (pl.col("adj_vol") / pl.col("_v20").clip(lower_bound=1e-6)).alias("vol_ratio_1_20"),
        (pl.col("_v5") / pl.col("_v20").clip(lower_bound=1e-6)).alias("vol_ratio_5_20_v"),
        (pl.col("_v5") / pl.col("_v60").clip(lower_bound=1e-6)).alias("vol_ratio_5_60_v"),
        (pl.col("_v20") / pl.col("_v60").clip(lower_bound=1e-6)).alias("vol_ratio_20_60_v"),
        pl.col("amount20").clip(lower_bound=1.0).log().alias("amt20_log"),
        (pl.col("_amt5") / pl.col("amount20").clip(lower_bound=1.0)).alias("amt_ratio_5_20"),
        (pl.col("_dn_v20") / pl.col("_tot_v20").clip(lower_bound=1e-6)).alias("down_vol_share_20"),
        (pl.col("adj_close") / pl.col("_ma5").clip(lower_bound=1e-9) - 1.0).alias("c_over_ma5"),
        (pl.col("adj_close") / pl.col("_ma20").clip(lower_bound=1e-9) - 1.0).alias("c_over_ma20"),
        (pl.col("adj_close") / pl.col("_ma60").clip(lower_bound=1e-9) - 1.0).alias("c_over_ma60"),
        (pl.col("_ma5") / pl.col("_ma20").clip(lower_bound=1e-9) - 1.0).alias("ma5_over_ma20"),
        (pl.col("_ma20") / pl.col("_ma60").clip(lower_bound=1e-9) - 1.0).alias("ma20_over_ma60"),
        pl.col("close").clip(lower_bound=0.01).log().alias("price_log"),
    ).drop([
        "_tr_pct", "_hl_pct", "_is_up", "_dn_vol", "_hi60", "_lo60", "_hi250", "_lo250",
        "_hl20", "_hl60", "_cstd20", "_v5", "_v20", "_v60", "_dn_v20", "_tot_v20",
        "_amt5", "_ma5", "_ma20", "_ma60",
    ])

    # Cross-sectional relative strength (strictly within day t)
    df = df.with_columns(
        (pl.col("ret_20d") - pl.col("ret_20d").mean().over("date")).alias("rs_20_mkt"),
        (pl.col("ret_60d") - pl.col("ret_60d").mean().over("date")).alias("rs_60_mkt"),
        (pl.col("ret_20d") - pl.col("ret_20d").mean().over(["date", "sw_l1"])).alias("rs_20_sw1"),
    )

    # Causal eligibility as of signal day t (before checking t+1 open!)
    # Note: 250d features (ret_250d) are required for 2012+ folds; keep explicit `eligible_sig_t`
    df = df.with_columns(
        (
            (~pl.col("st_as_of_t"))
            & (pl.col("obs_day_num") >= 60)
            & (~pl.col("is_delist_arrange"))
            & pl.col("vol_20d").is_finite()
            & (pl.col("vol_20d") > 0.0)
            & pl.col("amount20").is_finite()
            & (pl.col("amount20") > 0.0)
            & pl.col("ret_250d").is_finite()
        ).alias("eligible_sig_t")
    )

    # Within-day terciles for vol20, amount20, and raw close (computed strictly over eligible_sig_t!)
    def _tercile_expr(col_name: str, out_name: str) -> pl.Expr:
        rk = (
            pl.when(pl.col("eligible_sig_t"))
            .then(pl.col(col_name).rank(method="average").over(["date", "eligible_sig_t"]))
            .otherwise(None)
        )
        cnt = pl.col("eligible_sig_t").sum().over("date").cast(pl.Float64).clip(lower_bound=1.0)
        pct = rk / cnt
        return (
            pl.when(pct.is_null())
            .then(pl.lit(-1, dtype=pl.Int8))
            .when(pct <= 1.0 / 3.0)
            .then(pl.lit(0, dtype=pl.Int8))
            .when(pct <= 2.0 / 3.0)
            .then(pl.lit(1, dtype=pl.Int8))
            .otherwise(pl.lit(2, dtype=pl.Int8))
            .alias(out_name)
        )

    df = df.with_columns(
        _tercile_expr("vol_20d", "vol20_tercile"),
        _tercile_expr("amount20", "amt20_tercile"),
        _tercile_expr("close", "price_tercile"),
    )

    # Attach 09:31–09:35 m5_vwap
    m5 = build_or_load_m5_vwap_all()
    df = df.join(m5, on=["symbol", "date"], how="left")
    del m5
    gc.collect()

    # Cast feature columns to float32 to keep disk & RAM compact (< 2.0 GiB)
    cast_cols = list(dict.fromkeys([
        *[c for c in FEATURE_COLS if c in df.columns],
        "open", "high", "low", "close", "factor", "ref_close", "lim_up", "lim_dn",
        "amount20", "vol_20d", "white_line", "yellow_line",
    ]))
    cast_exprs = [pl.col(c).cast(pl.Float32) for c in cast_cols if c in df.columns]
    df = df.with_columns(cast_exprs).sort(["date", "symbol"])
    assert_max_date_le_2024(df, "rearview_panel_final", "date")

    import json
    st_audit_path.write_text(json.dumps(st_audit, indent=2, ensure_ascii=False), encoding="utf-8")
    df.write_parquet(PANEL_CACHE_PATH, compression="zstd")
    print(f"[REARVIEW] Cached unified panel: {len(df):,} rows, {df['symbol'].n_unique():,} symbols in {time.perf_counter()-t0:.1f}s", flush=True)
    return df, st_audit


def build_market_matrices(df: pl.DataFrame) -> tuple[MarketMatrices, dict[str, int], dict[dt.date, int]]:
    """Convert unified daily Polars DataFrame into compact `(T, S)` NumPy matrices for fast simulation."""
    dates = sorted(df["date"].unique().to_list())
    symbols = sorted(df["symbol"].unique().to_list())
    T = len(dates)
    S = len(symbols)
    date_to_idx = {d: i for i, d in enumerate(dates)}
    sym_to_idx = {s: i for i, s in enumerate(symbols)}

    d_idx = df["date"].replace_strict(date_to_idx).to_numpy()
    s_idx = df["symbol"].replace_strict(sym_to_idx).to_numpy()

    def _fill_f32(col: str, fill_val: float = np.nan) -> np.ndarray:
        arr = np.full((T, S), fill_val, dtype=np.float32)
        arr[d_idx, s_idx] = df[col].to_numpy().astype(np.float32, copy=False)
        return arr

    def _fill_bool(col: str) -> np.ndarray:
        arr = np.zeros((T, S), dtype=bool)
        arr[d_idx, s_idx] = df[col].fill_null(False).to_numpy()
        return arr

    open_px = _fill_f32("open")
    high_px = _fill_f32("high")
    low_px = _fill_f32("low")
    close_px = _fill_f32("close")
    adj_f = _fill_f32("factor")
    ref_c = _fill_f32("ref_close")
    lim_up = _fill_f32("lim_up")
    lim_dn = _fill_f32("lim_dn")
    vol20 = _fill_f32("vol_20d")
    amt20 = _fill_f32("amount20")
    m5_vwap = _fill_f32("m5_vwap")

    tradable = np.zeros((T, S), dtype=bool)
    tradable[d_idx, s_idx] = True

    open_buy_blk = _fill_bool("is_lu_open")
    open_sell_blk = _fill_bool("is_ld_open")

    # NearLimit50 flags: within 1% of statutory limit (matching common/exec_v2.is_near_limit_exec_v2)
    near_lim_up = np.isfinite(lim_up) & np.isfinite(open_px) & (open_px >= lim_up * 0.99)
    near_lim_dn = np.isfinite(lim_dn) & np.isfinite(open_px) & (open_px <= lim_dn * 1.01)

    is_bse_arr = np.array([is_bse_sym(s) for s in symbols], dtype=bool)
    date_ts = [pd.Timestamp(d) for d in dates]

    mkt = MarketMatrices(
        dates=dates,
        date_ts=date_ts,
        symbols=symbols,
        is_bse_sym_arr=is_bse_arr,
        open_px=open_px,
        high_px=high_px,
        low_px=low_px,
        close_px=close_px,
        adj_factor=adj_f,
        ref_close=ref_c,
        lim_up=lim_up,
        lim_dn=lim_dn,
        vol20=vol20,
        amt20=amt20,
        m5_vwap=m5_vwap,
        tradable=tradable,
        open_buy_blocked=open_buy_blk,
        open_sell_blocked=open_sell_blk,
        near_lim_up=near_lim_up,
        near_lim_dn=near_lim_dn,
    )
    return mkt, sym_to_idx, date_to_idx
