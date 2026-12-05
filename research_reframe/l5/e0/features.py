"""Cross-sectional feature construction for L5 Stage E0' (C1: L3_CS).

Strictly contemporaneous per trading day `t`:
- Uses only day-`t` features over contemporaneous `quality` stocks (`bars >= 200 & amount > 0`),
  NEVER conditioned on future label availability.
- Missing Shenwan PIT industry (`sw_l1 is null`) yields NULL for industry mean & residual
  (never groups missing-industry stocks together or backfills from future intervals).
"""
from __future__ import annotations

import gc
from typing import Sequence

import numpy as np
import polars as pl

from ...dataset import CLASSIC, FILTERS

BASE_74: list[str] = list(CLASSIC) + list(FILTERS)
CORE_22: list[str] = list(CLASSIC) + ["log_amount", "rv"]


def c1_feature_names(
    base_cols: Sequence[str] = BASE_74,
    group_cols: Sequence[str] = CORE_22,
) -> list[str]:
    """Deterministic ordered list of C1 (L3_CS) feature column names."""
    names = list(base_cols)
    names.extend(f"{c}_cs_rank" for c in base_cols)
    for c in group_cols:
        names.extend(
            [
                f"{c}_mkt_mean",
                f"{c}_mkt_resid",
                f"{c}_sz_mean",
                f"{c}_sz_resid",
                f"{c}_sw_mean",
                f"{c}_sw_resid",
            ]
        )
    return names


def _clean_quality_expr(col: str, quality_col: str = "_q") -> pl.Expr:
    """Return finite value on quality stocks, else NULL (prevents non-quality/inf contamination)."""
    e = pl.col(col).cast(pl.Float64)
    return pl.when(pl.col(quality_col) & e.is_finite()).then(e).otherwise(None)


def compute_cs_features_chunk(
    df: pl.DataFrame,
    base_cols: Sequence[str] = BASE_74,
    group_cols: Sequence[str] = CORE_22,
    sw_col: str = "sw_l1",
    size_col: str = "size_group",
) -> pl.DataFrame:
    """Compute C1 cross-sectional features for a DataFrame containing complete trading days.

    Input `df` must include `date`, `bars`, `amount`, `sw_col`, `size_col`,
    and all columns in `base_cols` and `group_cols`.
    Returns a DataFrame aligned row-for-row with `df` containing only the NEW C1 columns
    (i.e. excluding `base_cols`, to minimize memory duplication).
    """
    q_expr = ((pl.col("bars") >= 200) & (pl.col("amount") > 0)).alias("_q")
    work = df.select(
        list(
            dict.fromkeys(
                ["date", "bars", "amount", sw_col, size_col, *base_cols, *group_cols]
            )
        )
    ).with_columns(q_expr)

    # 1. Cross-sectional ranks for all 74 base features (centered in [-0.5, 0.5])
    rank_exprs: list[pl.Expr] = []
    for c in base_cols:
        v = _clean_quality_expr(c)
        cnt = v.count().over("date")
        rnk = (
            pl.when(v.is_not_null() & (cnt >= 2))
            .then(((v.rank(method="average").over("date") - 1.0) / (cnt - 1.0)) - 0.5)
            .otherwise(None)
            .cast(pl.Float32)
            .alias(f"{c}_cs_rank")
        )
        rank_exprs.append(rnk)

    # 2. Market mean, size_group mean, sw_l1 PIT mean, and residuals for CORE_22
    group_exprs: list[pl.Expr] = []
    has_sz = pl.col(size_col).is_not_null()
    has_sw = pl.col(sw_col).is_not_null()

    for c in group_cols:
        v = _clean_quality_expr(c)
        raw_f = pl.when(pl.col(c).cast(pl.Float64).is_finite()).then(pl.col(c).cast(pl.Float64)).otherwise(None)

        # Market mean & residual (over all contemporaneous quality stocks on date)
        mkt_cnt = v.count().over("date")
        mkt_mean = pl.when(mkt_cnt >= 2).then(v.mean().over("date")).otherwise(None)
        mkt_resid = raw_f - mkt_mean

        # Size-group mean & residual
        sz_v = pl.when(has_sz).then(v).otherwise(None)
        sz_cnt = sz_v.count().over(["date", size_col])
        sz_mean = pl.when(has_sz & (sz_cnt >= 2)).then(sz_v.mean().over(["date", size_col])).otherwise(None)
        sz_resid = raw_f - sz_mean

        # Shenwan L1 PIT industry mean & residual (strictly NULL when sw_l1 is missing or <2 peers)
        sw_v = pl.when(has_sw).then(v).otherwise(None)
        sw_cnt = sw_v.count().over(["date", sw_col])
        sw_mean = pl.when(has_sw & (sw_cnt >= 2)).then(sw_v.mean().over(["date", sw_col])).otherwise(None)
        sw_resid = raw_f - sw_mean

        group_exprs.extend(
            [
                mkt_mean.cast(pl.Float32).alias(f"{c}_mkt_mean"),
                mkt_resid.cast(pl.Float32).alias(f"{c}_mkt_resid"),
                sz_mean.cast(pl.Float32).alias(f"{c}_sz_mean"),
                sz_resid.cast(pl.Float32).alias(f"{c}_sz_resid"),
                sw_mean.cast(pl.Float32).alias(f"{c}_sw_mean"),
                sw_resid.cast(pl.Float32).alias(f"{c}_sw_resid"),
            ]
        )

    out = work.select(rank_exprs + group_exprs)
    del work
    return out


def extract_c1_matrices(
    df: pl.DataFrame,
    it: np.ndarray,
    iv: np.ndarray,
    base_cols: Sequence[str] = BASE_74,
    group_cols: Sequence[str] = CORE_22,
    extra_cols: Sequence[str] = (),
    sw_col: str = "sw_l1",
    size_col: str = "size_group",
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Memory-efficient extraction of (xtr, xv) float32 matrices for C1 (+ optional extra cols).

    Processes one calendar year at a time so full-panel intermediate CS tables never
    exceed ~300 MB in memory, writing directly into pre-allocated (len(it), P) and
    (len(iv), P) float32 arrays.
    """
    feat_names = c1_feature_names(base_cols, group_cols) + list(extra_cols)
    n_feat = len(feat_names)
    n_base = len(base_cols)
    n_cs = n_feat - n_base - len(extra_cols)
    n_extra = len(extra_cols)

    xtr = np.empty((len(it), n_feat), dtype=np.float32)
    xv = np.empty((len(iv), n_feat), dtype=np.float32)

    # Map global row index -> position in xtr / xv (-1 if not selected)
    n_total = len(df)
    tr_pos = np.full(n_total, -1, dtype=np.int32)
    tr_pos[it] = np.arange(len(it), dtype=np.int32)
    va_pos = np.full(n_total, -1, dtype=np.int32)
    va_pos[iv] = np.arange(len(iv), dtype=np.int32)

    years = df["date"].dt.year().to_numpy()
    unique_years = sorted(np.unique(years).tolist())
    needed_cols = list(
        dict.fromkeys(
            ["date", "bars", "amount", sw_col, size_col, *base_cols, *group_cols, *extra_cols]
        )
    )

    for yr in unique_years:
        yr_idx = np.flatnonzero(years == yr)
        tp = tr_pos[yr_idx]
        vp = va_pos[yr_idx]
        has_tr = np.any(tp >= 0)
        has_va = np.any(vp >= 0)
        if not has_tr and not has_va:
            continue

        chunk = df.select(needed_cols)[yr_idx]
        cs_chunk = compute_cs_features_chunk(
            chunk,
            base_cols=base_cols,
            group_cols=group_cols,
            sw_col=sw_col,
            size_col=size_col,
        )

        if has_tr:
            loc = np.flatnonzero(tp >= 0)
            dst = tp[loc]
            xtr[dst, :n_base] = chunk.select(base_cols)[loc].to_numpy().astype(np.float32, copy=False)
            xtr[dst, n_base : n_base + n_cs] = cs_chunk[loc].to_numpy().astype(np.float32, copy=False)
            if n_extra:
                xtr[dst, n_base + n_cs :] = chunk.select(extra_cols)[loc].to_numpy().astype(np.float32, copy=False)

        if has_va:
            loc = np.flatnonzero(vp >= 0)
            dst = vp[loc]
            xv[dst, :n_base] = chunk.select(base_cols)[loc].to_numpy().astype(np.float32, copy=False)
            xv[dst, n_base : n_base + n_cs] = cs_chunk[loc].to_numpy().astype(np.float32, copy=False)
            if n_extra:
                xv[dst, n_base + n_cs :] = chunk.select(extra_cols)[loc].to_numpy().astype(np.float32, copy=False)

        del chunk, cs_chunk
        gc.collect()

    return xtr, xv, feat_names
