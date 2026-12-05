"""Module O (`l7/o`) morning minute-bar & daily candidate data builder (strictly <= 2024-12-31)."""
from __future__ import annotations

import datetime as dt
import gc
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from research_reframe.common.config import (
    MAX_ALLOWED_DATE,
    QUANT_ROOT,
    REFRAME_ROOT,
    assert_max_date_le_2024,
)
from research_reframe.common.data import (
    is_bse_expr,
    load_explicit_predictions,
    load_truncated_panel,
)

O_DIR = REFRAME_ROOT / "l7" / "o"
RESULTS_DIR = O_DIR / "results"
SNAP_CACHE_PATH = RESULTS_DIR / "morning_snap_2022_2024.parquet"
RDIP_CACHE_PATH = RESULTS_DIR / "rdip_cand_bars_2022_2024.parquet"

CST_OFFSET_MS = 8 * 3600 * 1000
WINDOWS: tuple[int, ...] = (0, 1, 3, 5, 15, 30)
# Signal minute (end-time, CST minutes from midnight) and fill minute (first bar strictly after w)
SIGNAL_MIN: dict[int, int] = {1: 571, 3: 573, 5: 575, 15: 585, 30: 600}  # 09:31, 09:33, 09:35, 09:45, 10:00
FILL_MIN: dict[int, int] = {1: 572, 3: 574, 5: 576, 15: 586, 30: 601}    # 09:32, 09:34, 09:36, 09:46, 10:01
RDIP_FALLBACK_MIN: int = 631                                              # 10:31 VWAP
KEY_MINUTES: tuple[int, ...] = (570, 571, 572, 573, 574, 575, 576, 585, 586, 600, 601, 631)


def is_b_share_expr(col: str = "symbol") -> pl.Expr:
    """Exclude A-share market B-shares (`2xxxxx.XSHE`, `9xxxxx.XSHG`)."""
    return (
        (pl.col(col).str.starts_with("2") & pl.col(col).str.ends_with(".XSHE"))
        | (pl.col(col).str.starts_with("9") & pl.col(col).str.ends_with(".XSHG"))
    )


def limit_band_expr(sym_col: str = "symbol", date_col: str = "date") -> pl.Expr:
    """Exact A-share board price-limit band (0.30 BSE, 0.20 STAR/ChiNext>=2020-08-24, 0.10 Main)."""
    is_bse = pl.col(sym_col).str.contains("XBSE")
    is_star = pl.col(sym_col).str.starts_with("688") | pl.col(sym_col).str.starts_with("689")
    is_chinext = (
        (pl.col(sym_col).str.starts_with("300") | pl.col(sym_col).str.starts_with("301"))
        & (pl.col(date_col) >= pl.lit(dt.date(2020, 8, 24)))
    )
    return pl.when(is_bse).then(0.30).when(is_star | is_chinext).then(0.20).otherwise(0.10)


def compute_pit_rdip_levels(panel: pl.DataFrame) -> pl.DataFrame:
    """Compute yesterday's (signal-day `t`) MA5, MA10, and daily VWAP in PIT factor-adjusted units,
    then shift by 1 trading day per symbol onto entry day `t+1` and convert to day `t+1` raw price space:
    `L_raw(t+1) = L_adj(t) / factor(t+1)`. Strictly causal (`<= t` data only; uses `factor[t+1]` known
    before `t+1` open on ex-dividend date).
    """
    p = panel.sort(["symbol", "date"]).with_columns(
        (pl.col("close") * pl.col("factor")).alias("_adj_c"),
        pl.when((pl.col("volume") > 0.0) & (pl.col("amount") > 0.0))
        .then((pl.col("amount") / pl.col("volume")) * pl.col("factor"))
        .otherwise(pl.col("close") * pl.col("factor"))
        .alias("_adj_vwap"),
    )
    p = p.with_columns(
        pl.col("_adj_c").rolling_mean(window_size=5, min_samples=5).over("symbol").alias("_ma5_adj"),
        pl.col("_adj_c").rolling_mean(window_size=10, min_samples=10).over("symbol").alias("_ma10_adj"),
    )
    # Shift yesterday's (t) levels onto entry day (t+1) and express in day (t+1) unadjusted price space
    p = p.with_columns(
        (pl.col("_ma5_adj").shift(1).over("symbol") / pl.col("factor")).cast(pl.Float32).alias("L_ma5"),
        (pl.col("_ma10_adj").shift(1).over("symbol") / pl.col("factor")).cast(pl.Float32).alias("L_ma10"),
        (pl.col("_adj_vwap").shift(1).over("symbol") / pl.col("factor")).cast(pl.Float32).alias("L_vwap"),
        pl.col("factor").shift(1).over("symbol").alias("_prev_factor"),
    )
    # Exact split/dividend-adjusted reference close (matches decision_v2.prepare_market adjust_limit_reference=True)
    p = p.with_columns(
        pl.when(pl.col("_prev_factor").is_finite() & (pl.col("factor") > 0.0))
        .then((pl.col("prev_close") * pl.col("_prev_factor") / pl.col("factor")).cast(pl.Float32))
        .otherwise(pl.col("prev_close").cast(pl.Float32))
        .alias("ref_close")
    )
    return p.drop(["_adj_c", "_adj_vwap", "_ma5_adj", "_ma10_adj", "_prev_factor"])


def build_or_load_o_minute_caches(
    cand_keys_df: pl.DataFrame,
    *,
    force_rebuild: bool = False,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Stream `{2022, 2023, 2024}.parquet` (strictly `<= 2024-12-31`, ex B-shares) to build:
    1. `snap_df`: one row per `(symbol, date)` with close/vwap/high/low/vol at KEY_MINUTES.
    2. `rdip_df`: candidate-only (`~72k` stock-days) 1-minute bars in `09:31..10:30` (`cst_min in [571, 630]`).
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if not force_rebuild and SNAP_CACHE_PATH.exists() and RDIP_CACHE_PATH.exists():
        snap = pl.read_parquet(SNAP_CACHE_PATH)
        rdip = pl.read_parquet(RDIP_CACHE_PATH)
        assert_max_date_le_2024(snap, "o_snap_cache")
        assert_max_date_le_2024(rdip, "o_rdip_cache")
        return snap, rdip

    t0 = time.perf_counter()
    snap_parts: list[pl.DataFrame] = []
    rdip_parts: list[pl.DataFrame] = []
    cand_set = cand_keys_df.select("symbol", "date").unique()

    for yr in (2022, 2023, 2024):
        t_y = time.perf_counter()
        p_path = QUANT_ROOT / f"{yr}.parquet"
        assert p_path.exists(), f"Missing minute parquet: {p_path}"

        # Stream-filter strictly to morning window 09:30..10:31 CST, ex B-shares, <= 2024-12-31
        morn = (
            pl.scan_parquet(p_path)
            .filter(~is_b_share_expr("symbol"))
            .with_columns(
                (((pl.col("ts") + CST_OFFSET_MS) // 60000) % 1440).cast(pl.Int16).alias("cst_min"),
                ((pl.col("ts") + CST_OFFSET_MS) // 86400000).cast(pl.Date).alias("date"),
            )
            .filter(
                (pl.col("date") <= pl.lit(MAX_ALLOWED_DATE))
                & (pl.col("cst_min") >= 570)
                & (pl.col("cst_min") <= 631)
            )
            .select(
                "symbol",
                "date",
                "cst_min",
                pl.col("high").cast(pl.Float32),
                pl.col("low").cast(pl.Float32),
                pl.col("close").cast(pl.Float32),
                pl.col("volume").cast(pl.Float32),
                pl.col("amount").cast(pl.Float32),
            )
            .collect(engine="streaming")
        )
        assert_max_date_le_2024(morn, f"o_morn_{yr}")

        # 1. Extract KEY_MINUTES snapshot for ALL stocks (for sw_l1 EW return, EW_univ(w), and fill VWAPs)
        km = (
            morn.filter(pl.col("cst_min").is_in(list(KEY_MINUTES)))
            .with_columns(
                pl.when((pl.col("volume") > 0.0) & (pl.col("amount") > 0.0))
                .then((pl.col("amount") / pl.col("volume")).cast(pl.Float32))
                .otherwise(pl.lit(None, dtype=pl.Float32))
                .alias("vwap")
            )
        )
        agg_exprs: list[pl.Expr] = []
        for m_val in KEY_MINUTES:
            is_m = pl.col("cst_min") == m_val
            if m_val in SIGNAL_MIN.values():
                agg_exprs.append(pl.col("close").filter(is_m).first().alias(f"c_{m_val}"))
            if m_val in FILL_MIN.values() or m_val == RDIP_FALLBACK_MIN:
                agg_exprs.extend(
                    [
                        pl.col("vwap").filter(is_m).first().alias(f"v_{m_val}"),
                        pl.col("high").filter(is_m).first().alias(f"h_{m_val}"),
                        pl.col("low").filter(is_m).first().alias(f"l_{m_val}"),
                        pl.col("close").filter(is_m).first().alias(f"c_{m_val}"),
                        pl.col("volume").filter(is_m).first().alias(f"vol_{m_val}"),
                    ]
                )
        snap_y = km.group_by(["symbol", "date"]).agg(agg_exprs)
        snap_parts.append(snap_y)

        # 2. Extract 09:31..10:30 bars ONLY for the top K=100 candidates (for exact R-dip trade-through!)
        yr_cands = cand_set.filter(pl.col("date").dt.year() == yr)
        rdip_y = (
            morn.filter((pl.col("cst_min") >= 571) & (pl.col("cst_min") <= 630))
            .join(yr_cands, on=["symbol", "date"], how="inner")
            .sort(["date", "symbol", "cst_min"])
        )
        rdip_parts.append(rdip_y)
        print(
            f"  [O Minute {yr}] snap={len(snap_y):,} stock-days, rdip_bars={len(rdip_y):,} in {time.perf_counter()-t_y:.1f}s",
            flush=True,
        )
        del morn, km
        gc.collect()

    snap_df = pl.concat(snap_parts, how="vertical").sort(["date", "symbol"])
    rdip_df = pl.concat(rdip_parts, how="vertical").sort(["date", "symbol", "cst_min"])
    snap_df.write_parquet(SNAP_CACHE_PATH, compression="zstd")
    rdip_df.write_parquet(RDIP_CACHE_PATH, compression="zstd")
    print(f"[O Minute] Cached snap ({len(snap_df):,}) & rdip ({len(rdip_df):,}) in {time.perf_counter()-t0:.1f}s.", flush=True)
    return snap_df, rdip_df


def load_o_workspace_data(*, force_rebuild: bool = False) -> dict[str, Any]:
    """Load & align all Module O data (strictly <= 2024-12-31, ex B-shares)."""
    # 1. Explicit C1_POS predictions (2022-2024) excluding B-shares
    pred = (
        load_explicit_predictions()
        .filter(~is_b_share_expr("symbol") & pl.col("prediction").is_finite())
        .select("date", "symbol", "prediction")
    )
    assert_max_date_le_2024(pred, "o_pred")

    # 2. Daily panel from 2021-12-01..2024-12-31 (for MA5/MA10/VWAP warm-up & PIT sw_l1), ex B-shares
    p_cols = [
        "date", "symbol", "day_id", "open", "high", "low", "close", "volume",
        "amount", "prev_close", "factor", "vol20", "size_proxy", "suspect_action", "sw_l1",
    ]
    panel_raw = (
        load_truncated_panel(use_cache=True, columns=p_cols)
        .filter((pl.col("date") >= pl.lit(dt.date(2021, 12, 1))) & (~is_b_share_expr("symbol")))
    )
    assert_max_date_le_2024(panel_raw, "o_panel")
    panel = compute_pit_rdip_levels(panel_raw).filter(pl.col("date") >= pl.lit(dt.date(2022, 1, 1)))
    del panel_raw
    gc.collect()

    # Map each signal day t to entry day t+1 so we know which (symbol, t+1) pairs are top K=100 candidates!
    cal = sorted(panel["date"].unique().to_list())
    next_day_map = {cal[i]: cal[i + 1] for i in range(len(cal) - 1)}
    next_df = pl.DataFrame({"sig_date": list(next_day_map.keys()), "date": list(next_day_map.values())})

    # Top K=100 per signal day (both Full and ex-BSE top-100 union so ex-BSE has full K=100 candidates!)
    top_full = (
        pred.sort(["date", "prediction", "symbol"], descending=[False, True, False])
        .group_by("date", maintain_order=True)
        .head(100)
        .rename({"date": "sig_date"})
        .join(next_df, on="sig_date", how="inner")
    )
    top_exbse = (
        pred.filter(~is_bse_expr("symbol"))
        .sort(["date", "prediction", "symbol"], descending=[False, True, False])
        .group_by("date", maintain_order=True)
        .head(100)
        .rename({"date": "sig_date"})
        .join(next_df, on="sig_date", how="inner")
    )
    cand_union = pl.concat([top_full.select("symbol", "date"), top_exbse.select("symbol", "date")]).unique()

    # 3. Build/load morning minute snapshots and candidate R-dip bars
    snap_df, rdip_df = build_or_load_o_minute_caches(cand_union, force_rebuild=force_rebuild)

    return {
        "calendar": cal,
        "panel": panel,
        "pred": pred,
        "top_full": top_full,
        "top_exbse": top_exbse,
        "snap_df": snap_df,
        "rdip_df": rdip_df,
    }
