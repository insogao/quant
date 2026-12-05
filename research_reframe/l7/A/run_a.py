"""L7 Module A (I025 / E020): Top-tail LambdaRank target vs C1_POS L2 regression.

Strictly follows `D:\\quant\\research_reframe\\l7_design\\L7_AB_MA_SYNTHESIS_v0.2.md` and
`D:\\quant\\research_reframe\\l7\\A\\PREREG.md`.

Key guarantees:
- Hard data boundary: every fold reads strictly <= (fold_year - 1)-12-31 <= 2024-12-31.
- A0 reproduction gate (HARD STOP): A0 daily Rank IC must match frozen C1_POS
  (`fold{2023,2024,2025}_POS.parquet`) within 0.005 on every fold.
- A1 uses A0's frozen hyperparameter cell per fold (zero re-selection on 2022–2024;
  internal purged early stopping stays strictly inside training folds).
- 5 tail-refined grades: [0-50), [50-80), [80-95), [95-99), [99-100] with
  `label_gain=[0,1,2,4,8]`, `lambdarank_norm=True`, `lambdarank_truncation_level=100`,
  `eval_at=[50,100]`, intact whole-day subsampling matching A0's effective sample size.
- Both A0 and A1 (plus descriptive A1x, A2, A3) average 5 deterministic seeds.
- Primary tests (Holm m=2, two-sided alpha=0.05, ex-2024-09..11, stationary bootstrap block=20):
  P-A1: paired (A1 - A0) in cost-free top-50 gross excess (H=5 sleeves cohort book);
  P-A2: paired (A1 - A0) in V4 ledger net excess.
  Gate: BOTH positive AND at least one Holm-significant (p_Holm < 0.05).
"""
from __future__ import annotations

from research_reframe.common.config import apply_cpu_env_defaults

apply_cpu_env_defaults()

import datetime as dt
import gc
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
from lightgbm import LGBMClassifier, LGBMRanker, LGBMRegressor, early_stopping, log_evaluation

from research_reframe.common.config import (
    EX_EPISODE_END,
    EX_EPISODE_START,
    IMG_PRED_DIR,
    LGBM_N_JOBS,
    MAX_ALLOWED_DATE,
    PANEL_PATH,
    POOL_WORKERS,
    REFRAME_ROOT,
    assert_max_date_le_2024,
    recommended_pool_workers,
    sha256_file,
)
from research_reframe.common.data import (
    build_diag_market_data,
    is_bse_expr,
    load_explicit_predictions,
    load_truncated_panel,
    trim_panel_to_work_window,
)
from research_reframe.common.ledger import ledger_o2o_returns, prepare_market, run_preset
from research_reframe.common.logging import (
    append_experiment_csv,
    append_idea_csv,
    log_attempt,
)
from research_reframe.common.report import (
    format_three_lens_returns_table,
    summarize_three_lens_returns,
)
from research_reframe.common.resources import check_memory_headroom, tree_rss_gib
from research_reframe.common.stats import (
    holm_adjust,
    newey_west_mean,
    paired_stationary_bootstrap_mean_diff,
)
from research_reframe.dataset import CLASSIC, FILTERS, OUT, add_filters
from research_reframe.l4.access import public_scan
from research_reframe.l4.grid_metrics import execution_mask
from research_reframe.l5.e0.features import BASE_74
from research_reframe.l5.e0.runner import MAX_TREES, PATIENCE, split_masks_train_valid
from research_reframe.l5.img.data import compute_causal_ma, load_dense_panel
from research_reframe.l7.B.run_b import compute_ew_and_ceiling_o2o, precompute_signals_map
from research_reframe.l7.diag.shapley_nulls import TOGGLE_NAMES, run_shapley_5_toggles
from research_reframe.ranking_v2 import CAP, SEED, cross_rank, daily_ic, impute, sample_rows

A_DIR = REFRAME_ROOT / "l7" / "A"
RESULTS_DIR = A_DIR / "results"
PRED_DIR = RESULTS_DIR / "predictions"
PREREG_PATH = A_DIR / "PREREG.md"
REPORT_PATH = A_DIR / "REPORT.md"

FOLDS: tuple[int, ...] = (2023, 2024, 2025)
SEEDS: tuple[int, ...] = tuple(SEED + i for i in range(5))  # (42, 43, 44, 45, 46)
POS_WINDOWS: tuple[int, ...] = (5, 20, 60, 120, 250)
MIN_VALID_FRAC: float = 0.80
EMBARGO_5D: int = 6
PURGE_10D: int = 11

# Frozen A0 (C1_POS) selected HP cells per fold (from l5/img/results/predictions/fold{y}_POS.json)
FROZEN_A0_HP: dict[int, dict[str, int]] = {
    2023: {"num_leaves": 15, "min_child_samples": 2000},
    2024: {"num_leaves": 63, "min_child_samples": 200},
    2025: {"num_leaves": 63, "min_child_samples": 200},
}

LABEL_GAIN: list[int] = [0, 1, 2, 4, 8]
GRADE_THRESHOLDS: tuple[float, ...] = (0.50, 0.80, 0.95, 0.99)
SEED_BOOT_A: int = 2026120461


def pos_feature_names() -> list[str]:
    names: list[str] = []
    for w in POS_WINDOWS:
        names.extend([f"pos_range_{w}", f"pos_high_{w}", f"pos_ma_{w}"])
    return names


def causal_rolling_max_2d(arr: np.ndarray, window: int) -> np.ndarray:
    """Exact O(S * T) causal sliding-window maximum (Van Herk / Gil-Werman algorithm), pure NumPy.

    For every `(s, t)`, returns `max(arr[s, max(0, t - window + 1) : t + 1])`.
    """
    x = np.asarray(arr, dtype=np.float32)
    s_cnt, t_cnt = x.shape
    if window <= 1:
        return x.copy()
    pad_left = window - 1
    total = pad_left + t_cnt
    n_blocks = (total + window - 1) // window
    padded_len = n_blocks * window
    pad_right = padded_len - total

    buf = np.full((s_cnt, padded_len), -np.inf, dtype=np.float32)
    buf[:, pad_left : pad_left + t_cnt] = x
    blocks = buf.reshape(s_cnt, n_blocks, window)

    pref = np.maximum.accumulate(blocks, axis=2).reshape(s_cnt, padded_len)
    suff = np.maximum.accumulate(blocks[:, :, ::-1], axis=2)[:, :, ::-1].reshape(s_cnt, padded_len)

    # Window for original index t spans [t, t + window - 1] inside `buf`
    starts = np.arange(t_cnt)
    ends = starts + pad_left
    return np.maximum(suff[:, starts], pref[:, ends])


def compute_pos_features_numpy(panel: Any) -> dict[str, np.ndarray]:
    """Compute the exact 15 causal POS features from DensePanel in pure NumPy (zero PyTorch)."""
    s_cnt, t_cnt = panel.n_symbols, panel.n_days
    valid = panel.valid
    suspect = panel.suspect

    cs_val = np.cumsum(valid.astype(np.int32), axis=1)
    cs_sus = np.cumsum(suspect.astype(np.int32), axis=1)

    hi_arr = np.where(valid, panel.adj_high, -np.inf).astype(np.float32)
    neg_lo_arr = np.where(valid, -panel.adj_low, -np.inf).astype(np.float32)
    close = panel.adj_close

    feats: dict[str, np.ndarray] = {}
    for w in POS_WINDOWS:
        min_days = int(math.ceil(MIN_VALID_FRAC * w - 1e-12))
        win_cnt = cs_val.copy()
        win_sus = cs_sus.copy()
        if w < t_cnt:
            win_cnt[:, w:] = cs_val[:, w:] - cs_val[:, :-w]
            win_sus[:, w:] = cs_sus[:, w:] - cs_sus[:, :-w]
        win_ok = valid & (win_cnt >= min_days) & (win_sus == 0)

        max_h = causal_rolling_max_2d(hi_arr, w)
        min_l = -causal_rolling_max_2d(neg_lo_arr, w)
        ma_w = compute_causal_ma(panel.adj_close, valid, w)

        span = max_h - min_l
        pos_range = np.full((s_cnt, t_cnt), np.nan, dtype=np.float32)
        ok_rng = win_ok & np.isfinite(span) & (span > 1e-12)
        pos_range[ok_rng] = ((close[ok_rng] - min_l[ok_rng]) / span[ok_rng]).astype(np.float32)

        pos_high = np.full((s_cnt, t_cnt), np.nan, dtype=np.float32)
        ok_hi = win_ok & np.isfinite(max_h) & (max_h > 0.0)
        pos_high[ok_hi] = (close[ok_hi] / max_h[ok_hi] - 1.0).astype(np.float32)

        pos_ma = np.full((s_cnt, t_cnt), np.nan, dtype=np.float32)
        ok_ma = win_ok & np.isfinite(ma_w) & (ma_w > 0.0)
        pos_ma[ok_ma] = (close[ok_ma] / ma_w[ok_ma] - 1.0).astype(np.float32)

        feats[f"pos_range_{w}"] = pos_range
        feats[f"pos_high_{w}"] = pos_high
        feats[f"pos_ma_{w}"] = pos_ma
    return feats


def assign_tail_grades_by_day(
    day_ids: np.ndarray,
    raw_y: np.ndarray,
) -> np.ndarray:
    """Assign 5 tail-refined integer grades {0,1,2,3,4} by within-day percentile of `raw_y`:
    [0-50%)->0, [50-80%)->1, [80-95%)->2, [95-99%)->3, [99-100%]->4.
    """
    d = np.asarray(day_ids, dtype=np.int64)
    y = np.asarray(raw_y, dtype=np.float64)
    grades = np.zeros(len(y), dtype=np.int32)
    order = np.argsort(d, kind="mergesort")
    d_s = d[order]
    y_s = y[order]
    cuts = np.flatnonzero(np.r_[True, d_s[1:] != d_s[:-1], True])
    for j in range(len(cuts) - 1):
        lo, hi = int(cuts[j]), int(cuts[j + 1])
        m = hi - lo
        if m <= 1:
            grades[order[lo:hi]] = 0
            continue
        sub = y_s[lo:hi]
        # Percentile rank in [0, 1) with deterministic tie-breaking
        rk = np.empty(m, dtype=np.float64)
        rk[np.argsort(sub, kind="mergesort")] = np.arange(m, dtype=np.float64) / float(m)
        g = np.zeros(m, dtype=np.int32)
        g[rk >= 0.50] = 1
        g[rk >= 0.80] = 2
        g[rk >= 0.95] = 3
        g[rk >= 0.99] = 4
        grades[order[lo:hi]] = g
    return grades


def assign_top_decile_by_day(
    day_ids: np.ndarray,
    raw_y: np.ndarray,
) -> np.ndarray:
    """Binary top-decile label: 1 if within-day percentile >= 0.90, else 0."""
    d = np.asarray(day_ids, dtype=np.int64)
    y = np.asarray(raw_y, dtype=np.float64)
    out = np.zeros(len(y), dtype=np.int32)
    order = np.argsort(d, kind="mergesort")
    d_s = d[order]
    y_s = y[order]
    cuts = np.flatnonzero(np.r_[True, d_s[1:] != d_s[:-1], True])
    for j in range(len(cuts) - 1):
        lo, hi = int(cuts[j]), int(cuts[j + 1])
        m = hi - lo
        if m <= 1:
            continue
        rk = np.empty(m, dtype=np.float64)
        rk[np.argsort(y_s[lo:hi], kind="mergesort")] = np.arange(m, dtype=np.float64) / float(m)
        out[order[lo:hi]] = (rk >= 0.90).astype(np.int32)
    return out


def select_whole_days_matching_size(
    all_eligible_idx: np.ndarray,
    days_all: np.ndarray,
    target_rows: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample intact whole trading days evenly across `all_eligible_idx` so total rows match `target_rows`.

    Returns `(selected_row_indices_sorted_by_day, selected_unique_days)`.
    """
    elig_days = days_all[all_eligible_idx]
    uniq_days = np.unique(elig_days)
    if len(uniq_days) == 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.int32)
    mean_per_day = float(len(all_eligible_idx)) / float(len(uniq_days))
    k_days = max(10, min(len(uniq_days), int(round(float(target_rows) / max(mean_per_day, 1.0)))))
    pick_pos = np.unique(np.round(np.linspace(0, len(uniq_days) - 1, k_days)).astype(np.int64))
    chosen_days = uniq_days[pick_pos]
    mask = np.isin(elig_days, chosen_days)
    sel = all_eligible_idx[mask]
    sel = sel[np.argsort(days_all[sel], kind="mergesort")]
    return sel.astype(np.int64), chosen_days.astype(np.int32)


def group_counts_from_sorted_days(day_ids: np.ndarray) -> np.ndarray:
    """Return LightGBM query `group` array (counts per day) from day-sorted `day_ids`."""
    d = np.asarray(day_ids, dtype=np.int64)
    assert np.all(d[1:] >= d[:-1]), "day_ids must be sorted ascending for LambdaRank groups"
    _, counts = np.unique(d, return_counts=True)
    return counts.astype(np.int32)


def zscore_by_day(day_ids: np.ndarray, preds: np.ndarray) -> np.ndarray:
    """Cross-sectionally z-score predictions within each day (equal-weight multi-seed averaging)."""
    d = np.asarray(day_ids, dtype=np.int64)
    p = np.asarray(preds, dtype=np.float64)
    out = np.zeros_like(p)
    order = np.argsort(d, kind="mergesort")
    d_s = d[order]
    p_s = p[order]
    cuts = np.flatnonzero(np.r_[True, d_s[1:] != d_s[:-1], True])
    for j in range(len(cuts) - 1):
        lo, hi = int(cuts[j]), int(cuts[j + 1])
        sub = p_s[lo:hi]
        sd = float(np.std(sub))
        mu = float(np.mean(sub))
        out[order[lo:hi]] = (sub - mu) / sd if sd > 1e-12 else 0.0
    return out.astype(np.float32)


def compute_ndcg_at_k_by_day(
    day_ids: np.ndarray,
    preds: np.ndarray,
    raw_y: np.ndarray,
    *,
    k: int = 50,
) -> pd.DataFrame:
    """Compute daily NDCG@k using exact pre-registered 5 tail-refined grades and `LABEL_GAIN=[0,1,2,4,8]`."""
    grades = assign_tail_grades_by_day(day_ids, raw_y)
    gains_lut = np.asarray(LABEL_GAIN, dtype=np.float64)
    discounts = 1.0 / np.log2(np.arange(2, k + 2, dtype=np.float64))

    d = np.asarray(day_ids, dtype=np.int64)
    p = np.asarray(preds, dtype=np.float64)
    order = np.argsort(d, kind="mergesort")
    d_s, p_s, g_s = d[order], p[order], grades[order]
    cuts = np.flatnonzero(np.r_[True, d_s[1:] != d_s[:-1], True])

    rows = []
    for j in range(len(cuts) - 1):
        lo, hi = int(cuts[j]), int(cuts[j + 1])
        m = hi - lo
        if m < k:
            continue
        ps = p_s[lo:hi]
        gs = g_s[lo:hi]
        top_idx = np.argsort(-ps, kind="mergesort")[:k]
        dcg = float(np.sum(gains_lut[gs[top_idx]] * discounts))
        ideal_g = np.sort(gs)[::-1][:k]
        idcg = float(np.sum(gains_lut[ideal_g] * discounts))
        ndcg = dcg / idcg if idcg > 0.0 else np.nan
        rows.append({"day_id": int(d_s[lo]), "ndcg": ndcg})
    return pd.DataFrame(rows)


def compute_hold_resid10_truncated(meta_df: pl.DataFrame) -> np.ndarray:
    """Strictly causal 10-day open-to-open residual return `hold_resid10` within `meta_df` only.

    For row `(sym, t)`, requires tradable non-suspect `t+1` and `t+11` inside `meta_df`
    (`day_id + 11 <= max_day_id`), then subtracts the daily cross-sectional mean.
    """
    work = meta_df.with_row_index("_rid").sort(["symbol", "day_id"]).with_columns(
        (pl.col("open").cast(pl.Float64) * pl.col("factor").cast(pl.Float64)).alias("_adj_open"),
        (
            pl.col("open").is_finite()
            & (pl.col("open") > 0.0)
            & pl.col("factor").is_finite()
            & (pl.col("factor") > 0.0)
            & (pl.col("amount") > 0.0)
            & (~pl.col("suspect_action").fill_null(False))
        ).alias("_ok"),
    )
    work = work.with_columns(
        pl.col("day_id").shift(-1).over("symbol").alias("_d1"),
        pl.col("day_id").shift(-11).over("symbol").alias("_d11"),
        pl.col("_adj_open").shift(-1).over("symbol").alias("_o1"),
        pl.col("_adj_open").shift(-11).over("symbol").alias("_o11"),
        pl.col("_ok").shift(-1).over("symbol").fill_null(False).alias("_ok1"),
        pl.col("_ok").shift(-11).over("symbol").fill_null(False).alias("_ok11"),
    )
    valid10 = (
        (pl.col("_d1") == pl.col("day_id") + 1)
        & (pl.col("_d11") == pl.col("day_id") + 11)
        & pl.col("_ok1")
        & pl.col("_ok11")
        & pl.col("_o1").is_finite()
        & (pl.col("_o1") > 0.0)
        & pl.col("_o11").is_finite()
        & (pl.col("_o11") > 0.0)
    )
    work = work.with_columns(
        pl.when(valid10).then(pl.col("_o11") / pl.col("_o1") - 1.0).otherwise(None).alias("_r10")
    )
    work = work.with_columns(
        (pl.col("_r10") - pl.col("_r10").mean().over("day_id")).alias("hold_resid10")
    ).sort("_rid")
    return work["hold_resid10"].to_numpy().astype(np.float32)


def _extract_l3_subset(
    fold_year: int,
    row_positions: np.ndarray,
    n_total: int,
) -> np.ndarray:
    """Extract `BASE_74` L3 features ONLY for `row_positions` strictly `<= (fold_year - 1)-12-31`."""
    n_base = len(BASE_74)
    out = np.empty((len(row_positions), n_base), dtype=np.float32)
    pos_map = np.full(n_total, -1, dtype=np.int32)
    pos_map[row_positions] = np.arange(len(row_positions), dtype=np.int32)

    max_fold_date = dt.date(fold_year - 1, 12, 31)
    needed_src = list(dict.fromkeys(["symbol", "date", "ret1", "log_amount", "rv", *CLASSIC]))
    src = (
        public_scan(PANEL_PATH)
        .filter(pl.col("date") <= pl.lit(max_fold_date))
        .select(needed_src)
        .collect(engine="streaming")
        .sort(["symbol", "date"])
    )
    assert len(src) == n_total, f"Row count mismatch: {len(src)} != {n_total}"
    assert_max_date_le_2024(src, f"module_a_l3_fold{fold_year}", max_date=max_fold_date)

    uniq_syms = src["symbol"].unique(maintain_order=True).to_list()
    n_chunks = 4
    chunk_size = (len(uniq_syms) + n_chunks - 1) // n_chunks
    src = src.with_columns(pl.Series("_row_id", np.arange(n_total, dtype=np.int64)))

    c_classic = list(CLASSIC)
    c_filters = list(FILTERS)
    assert list(BASE_74) == c_classic + c_filters

    for ci in range(n_chunks):
        sym_slice = uniq_syms[ci * chunk_size : (ci + 1) * chunk_size]
        if not sym_slice:
            continue
        sub = src.filter(pl.col("symbol").is_in(sym_slice))
        rids = sub["_row_id"].to_numpy()
        mp = pos_map[rids]
        if not np.any(mp >= 0):
            del sub
            continue
        filt = add_filters(sub.select("symbol", "date", "ret1", "log_amount", "rv"))
        mat = np.empty((len(sub), n_base), dtype=np.float32)
        mat[:, : len(c_classic)] = sub.select(c_classic).to_numpy().astype(np.float32, copy=False)
        mat[:, len(c_classic) :] = filt.select(c_filters).to_numpy().astype(np.float32, copy=False)
        mat[~np.isfinite(mat)] = np.nan
        loc = np.flatnonzero(mp >= 0)
        out[mp[loc]] = mat[loc]
        del sub, filt, mat
        gc.collect()

    del src, pos_map
    gc.collect()
    return out


def _prepare_train_valid_features(
    l3_union: np.ndarray,
    pos_union: np.ndarray,
    tr_u: np.ndarray,
    va_u: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Median-impute ONLY BASE_74 on training set; leave 15 POS NaNs native."""
    xtr_l3 = l3_union[tr_u].copy()
    xva_l3 = l3_union[va_u].copy()
    impute(xtr_l3, xva_l3, np.empty((0, xtr_l3.shape[1]), dtype=np.float32))
    xtr = np.hstack([xtr_l3, pos_union[tr_u]])
    xva = np.hstack([xva_l3, pos_union[va_u]])
    del xtr_l3, xva_l3
    return xtr, xva


def _internal_purged_es_split(
    tr_days: np.ndarray,
    *,
    es_frac: float = 0.10,
    purge_days: int = EMBARGO_5D,
) -> tuple[np.ndarray, np.ndarray]:
    """Split whole-day training rows into internal `(fit_mask, es_mask)` strictly inside training fold."""
    uniq = np.unique(tr_days)
    n_es = max(3, int(round(es_frac * len(uniq))))
    es_start = int(uniq[-n_es])
    es_mask = tr_days >= es_start
    fit_mask = tr_days <= (es_start - purge_days - 1)
    assert np.any(fit_mask) and np.any(es_mask), (
        f"Empty internal ES split: n_uniq={len(uniq)}, es_start={es_start}, purge={purge_days}"
    )
    return fit_mask, es_mask


def fit_lambdarank_5seed(
    xtr: np.ndarray,
    tr_days: np.ndarray,
    tr_grades: np.ndarray,
    xva: np.ndarray,
    va_days: np.ndarray,
    hp: dict[str, int],
    *,
    purge_days: int = EMBARGO_5D,
    arm_label: str = "A1",
    profile_first: bool = False,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Train 5-seed LightGBM LambdaRank using frozen A0 HP cell and internal purged ES."""
    fit_m, es_m = _internal_purged_es_split(tr_days, es_frac=0.10, purge_days=purge_days)
    grp_fit = group_counts_from_sorted_days(tr_days[fit_m])
    grp_es = group_counts_from_sorted_days(tr_days[es_m])
    grp_all = group_counts_from_sorted_days(tr_days)

    seed_preds_z: list[np.ndarray] = []
    seed_logs: list[dict[str, Any]] = []

    for s_idx, seed in enumerate(SEEDS):
        t_s = time.perf_counter()
        common_kw = dict(
            **hp,
            objective="lambdarank",
            label_gain=LABEL_GAIN,
            lambdarank_norm=True,
            lambdarank_truncation_level=100,
            learning_rate=0.05,
            colsample_bytree=0.7,
            reg_lambda=10.0,
            verbosity=-1,
            n_jobs=LGBM_N_JOBS,
            random_state=seed,
            device_type="cpu",
            deterministic=True,
            force_col_wise=True,
        )
        # Step 1: select best_iter strictly inside training fold (internal purged ES)
        es_model = LGBMRanker(**common_kw, n_estimators=MAX_TREES)
        es_model.fit(
            xtr[fit_m],
            tr_grades[fit_m],
            group=grp_fit,
            eval_set=[(xtr[es_m], tr_grades[es_m])],
            eval_group=[grp_es],
            eval_at=[50, 100],
            callbacks=[early_stopping(PATIENCE, first_metric_only=True, verbose=False), log_evaluation(0)],
        )
        best_iter = max(20, int(es_model.best_iteration_ or 50))
        del es_model

        # Step 2: refit on 100% of sampled whole training days at `best_iter`
        full_model = LGBMRanker(**common_kw, n_estimators=best_iter)
        full_model.fit(xtr, tr_grades, group=grp_all)
        pv = full_model.predict(xva).astype(np.float32)
        del full_model

        pv_z = zscore_by_day(va_days, pv)
        seed_preds_z.append(pv_z)
        sec = time.perf_counter() - t_s
        seed_logs.append({"seed": seed, "best_iter": best_iter, "seconds": round(sec, 2)})
        if profile_first and s_idx == 0:
            print(
                f"  [Profile {arm_label} seed={seed}] best_iter={best_iter}, "
                f"elapsed={sec:.2f}s, RSS={tree_rss_gib():.2f} GiB",
                flush=True,
            )

    avg_pred = np.mean(np.vstack(seed_preds_z), axis=0).astype(np.float32)
    return avg_pred, seed_logs


def fit_xentropy_5seed(
    xtr: np.ndarray,
    tr_days: np.ndarray,
    tr_bin: np.ndarray,
    xva: np.ndarray,
    hp: dict[str, int],
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Train 5-seed binary top-decile `xentropy` LightGBM (A2) using frozen A0 HP & internal purged ES."""
    fit_m, es_m = _internal_purged_es_split(tr_days, es_frac=0.10, purge_days=EMBARGO_5D)
    seed_preds: list[np.ndarray] = []
    seed_logs: list[dict[str, Any]] = []

    for seed in SEEDS:
        t_s = time.perf_counter()
        common_kw = dict(
            **hp,
            objective="xentropy",
            learning_rate=0.05,
            colsample_bytree=0.7,
            reg_lambda=10.0,
            verbosity=-1,
            n_jobs=LGBM_N_JOBS,
            random_state=seed,
            device_type="cpu",
            deterministic=True,
            force_col_wise=True,
        )
        es_model = LGBMClassifier(**common_kw, n_estimators=MAX_TREES)
        es_model.fit(
            xtr[fit_m],
            tr_bin[fit_m],
            eval_set=[(xtr[es_m], tr_bin[es_m])],
            eval_metric="binary_logloss",
            callbacks=[early_stopping(PATIENCE, first_metric_only=True, verbose=False), log_evaluation(0)],
        )
        best_iter = max(20, int(es_model.best_iteration_ or 50))
        del es_model

        full_model = LGBMClassifier(**common_kw, n_estimators=best_iter)
        full_model.fit(xtr, tr_bin)
        pv = full_model.predict_proba(xva)[:, 1].astype(np.float32)
        del full_model
        seed_preds.append(pv)
        seed_logs.append({"seed": seed, "best_iter": best_iter, "seconds": round(time.perf_counter() - t_s, 2)})

    return np.mean(np.vstack(seed_preds), axis=0).astype(np.float32), seed_logs


def fit_a0_l2_5seed(
    xtr: np.ndarray,
    y_tr: np.ndarray,
    xva: np.ndarray,
    y_va: np.ndarray,
    hp: dict[str, int],
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Train 5-seed A0 (`C1_POS` L2 regression recipe) using frozen selected HP cell."""
    seed_preds: list[np.ndarray] = []
    seed_logs: list[dict[str, Any]] = []
    for seed in SEEDS:
        t_s = time.perf_counter()
        model = LGBMRegressor(
            **hp,
            n_estimators=MAX_TREES,
            learning_rate=0.05,
            colsample_bytree=0.7,
            reg_lambda=10.0,
            verbosity=-1,
            n_jobs=LGBM_N_JOBS,
            random_state=seed,
            device_type="cpu",
            deterministic=True,
            force_col_wise=True,
            objective="regression",
        )
        model.fit(
            xtr,
            y_tr,
            eval_set=[(xva, y_va)],
            eval_metric="l2",
            callbacks=[early_stopping(PATIENCE, first_metric_only=True, verbose=False), log_evaluation(0)],
        )
        pv = model.predict(xva).astype(np.float32)
        best_iter = int(model.best_iteration_)
        del model
        seed_preds.append(pv)
        seed_logs.append({"seed": seed, "best_iter": best_iter, "seconds": round(time.perf_counter() - t_s, 2)})
    avg_pred = np.mean(np.vstack(seed_preds), axis=0).astype(np.float32)
    return avg_pred, seed_preds[0], seed_logs


def compute_decile_asymmetry(
    pred_df: pl.DataFrame,
    truth_df: pl.DataFrame,
    ex_ep_dates: set[dt.date],
) -> dict[str, Any]:
    """Compute D10 - EW vs EW - D1 daily gross excess (bp/d on `hold_resid5`) on Full and ex-ep."""
    j = pred_df.select("date", "symbol", "prediction").join(
        truth_df.select("date", "symbol", "hold_resid5"),
        on=["date", "symbol"],
        how="inner",
    ).filter(pl.col("prediction").is_finite() & pl.col("hold_resid5").is_finite())

    ranked = j.with_columns(
        (pl.col("prediction").rank(method="average").over("date") / pl.len().over("date")).alias("_pct")
    ).with_columns(
        pl.when(pl.col("_pct") > 0.90)
        .then(pl.lit("D10"))
        .when(pl.col("_pct") <= 0.10)
        .then(pl.lit("D1"))
        .otherwise(pl.lit("MID"))
        .alias("_dec")
    )
    by_day = (
        ranked.group_by("date")
        .agg(
            pl.col("hold_resid5").mean().alias("ew"),
            pl.col("hold_resid5").filter(pl.col("_dec") == "D10").mean().alias("d10"),
            pl.col("hold_resid5").filter(pl.col("_dec") == "D1").mean().alias("d1"),
        )
        .sort("date")
        .drop_nulls()
    )
    dates_d = by_day["date"].to_list()
    d10_ew = (by_day["d10"].to_numpy() - by_day["ew"].to_numpy()) / 5.0 * 1e4  # bp/day (5d horizon / 5)
    ew_d1 = (by_day["ew"].to_numpy() - by_day["d1"].to_numpy()) / 5.0 * 1e4
    m_ex = np.array([d in ex_ep_dates for d in dates_d], dtype=bool)
    return {
        "full_d10_minus_ew_bp": float(np.mean(d10_ew)),
        "full_ew_minus_d1_bp": float(np.mean(ew_d1)),
        "full_top_share": float(np.mean(d10_ew) / max(np.mean(d10_ew) + np.mean(ew_d1), 1e-9)),
        "ex_d10_minus_ew_bp": float(np.mean(d10_ew[m_ex])),
        "ex_ew_minus_d1_bp": float(np.mean(ew_d1[m_ex])),
        "ex_top_share": float(np.mean(d10_ew[m_ex]) / max(np.mean(d10_ew[m_ex]) + np.mean(ew_d1[m_ex]), 1e-9)),
    }


def _fmt_pct(x: float, d: int = 2) -> str:
    return f"{x * 100:+.{d}f}%" if np.isfinite(x) else "n/a"


def _fmt_f(x: float, d: int = 3, signed: bool = False) -> str:
    if not np.isfinite(x):
        return "n/a"
    return f"{x:+.{d}f}" if signed else f"{x:.{d}f}"


def run_module_a(*, reuse_preds: bool = True) -> dict[str, Any]:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    assert PREREG_PATH.exists(), f"Missing PREREG.md at {PREREG_PATH}"
    prereg_sha = sha256_file(PREREG_PATH)

    arm_names = ("A0", "A1", "A1x", "A2", "A3")
    arm_fold_preds: dict[str, list[pl.DataFrame]] = {k: [] for k in arm_names}
    repro_gate: list[dict[str, Any]] = []
    train_meta_by_fold: dict[str, Any] = {}

    all_preds_exist = all(
        (PRED_DIR / f"fold{fy}_{name}.parquet").exists()
        for fy in FOLDS
        for name in arm_names
    )

    if reuse_preds and all_preds_exist:
        print("[Module A] Reusing existing 15 fold prediction files (skipping training to isolate eval RSS).", flush=True)
        for fold_year in FOLDS:
            ref = pl.read_parquet(OUT / "l5" / "e0" / "results" / "predictions" / f"fold{fold_year}_valid_ref.parquet")
            froz = pl.read_parquet(IMG_PRED_DIR / f"fold{fold_year}_POS.parquet")
            pa0 = pl.read_parquet(PRED_DIR / f"fold{fold_year}_A0.parquet")
            assert froz["symbol"].equals(pa0["symbol"]) and froz["date"].equals(pa0["date"])
            ic_frozen = float(daily_ic(ref["day_id"].to_numpy(), froz["prediction"].to_numpy(), ref["truth"].to_numpy())["ic"].mean())
            ic_a0_5s = float(daily_ic(ref["day_id"].to_numpy(), pa0["prediction"].to_numpy(), ref["truth"].to_numpy())["ic"].mean())
            diff_5s = abs(ic_a0_5s - ic_frozen)
            repro_ok = bool(diff_5s <= 0.005)
            repro_gate.append(
                {
                    "fold": fold_year,
                    "val_year": fold_year - 1,
                    "ic_frozen_c1_pos": ic_frozen,
                    "ic_a0_seed0": float("nan"),
                    "ic_a0_5seed": ic_a0_5s,
                    "abs_diff_seed0": float("nan"),
                    "abs_diff_5seed": diff_5s,
                    "pass": repro_ok,
                }
            )
            if not repro_ok:
                raise RuntimeError(f"Module A HARD STOP: A0 reproduction gate failed on fold {fold_year}")
            for name in arm_names:
                arm_fold_preds[name].append(pl.read_parquet(PRED_DIR / f"fold{fold_year}_{name}.parquet"))
    else:
        # 1. Load DensePanel strictly <= 2024-12-31 & compute 15 causal POS features in pure NumPy
        t_load = time.perf_counter()
        dense = load_dense_panel(MAX_ALLOWED_DATE)
        pos_names = pos_feature_names()
        pos_dense = compute_pos_features_numpy(dense)
        print(
            f"[Module A] Loaded DensePanel ({dense.n_symbols}x{dense.n_days}) + 15 NumPy POS features "
            f"in {time.perf_counter()-t_load:.1f}s, RSS={tree_rss_gib():.2f} GiB",
            flush=True,
        )

        sym_map_df = pl.DataFrame(
            {"symbol": dense.symbols, "sym_idx": np.arange(dense.n_symbols, dtype=np.int32)}
        )
        e0_base = OUT / "l5" / "e0" / "cache" / "base_panel_2020_2024.parquet"
        src_meta_path = e0_base if e0_base.exists() else PANEL_PATH

        for fold_idx, fold_year in enumerate(FOLDS):
            max_fold_date = dt.date(fold_year - 1, 12, 31)
            hp = FROZEN_A0_HP[fold_year]
            print(f"\n[Module A] === Fold {fold_year} (val={fold_year - 1}, HP={hp}) ===", flush=True)

            meta_df = (
                public_scan(src_meta_path)
                .filter(pl.col("date") <= pl.lit(max_fold_date))
                .select(
                    "symbol", "date", "day_id", "label_end", "bars", "amount",
                    "open", "close", "factor", "suspect_action", "hold_resid5",
                )
                .collect(engine="streaming")
            )
            if src_meta_path == PANEL_PATH:
                meta_df = meta_df.sort(["symbol", "date"])
            assert_max_date_le_2024(meta_df, f"module_a_meta_fold{fold_year}", max_date=max_fold_date)
            n_total = len(meta_df)

            tr_raw, va = split_masks_train_valid(meta_df, fold_year, embargo=EMBARGO_5D)
            days = meta_df["day_id"].to_numpy()
            quality = (meta_df["bars"].to_numpy() >= 200) & (meta_df["amount"].to_numpy() > 0)
            hashes = meta_df.select(pl.struct("date", "symbol").hash(seed=SEED)).to_series().to_numpy()

            raw5 = meta_df["hold_resid5"].to_numpy()
            rank5 = cross_rank(days, raw5, quality)
            elig5 = quality & np.isfinite(raw5)

            it_a0 = sample_rows(days, hashes, tr_raw & (days % 2 == 0) & elig5, cap=CAP)
            iv = np.flatnonzero(va & elig5)
            iv = iv[np.argsort(days[iv], kind="mergesort")]

            it_all5 = np.flatnonzero(tr_raw & elig5)
            it_a1, a1_days = select_whole_days_matching_size(it_all5, days, target_rows=len(it_a0))

            ex_tr_mask = execution_mask(
                meta_df.select("symbol", "date", "day_id")[it_a1],
                meta_df.select("symbol", "date", "day_id", "open", "close", "factor"),
            )
            it_a1x = it_a1[ex_tr_mask]

            raw10 = compute_hold_resid10_truncated(meta_df)
            val_start_day = int(days[va].min())
            tr_raw10 = (meta_df["date"].dt.year().to_numpy() < (fold_year - 1)) & (days <= (val_start_day - PURGE_10D - 1))
            elig10 = quality & np.isfinite(raw10)
            it_all10 = np.flatnonzero(tr_raw10 & elig10)
            it_a3, a3_days = select_whole_days_matching_size(it_all10, days, target_rows=len(it_a0))
            assert int(days[it_a3].max()) + PURGE_10D < val_start_day, "A3 11-day purge violated!"

            union_rows = np.unique(np.concatenate([it_a0, it_a1, it_a3, iv]))
            l3_union = _extract_l3_subset(fold_year, union_rows, n_total)

            all_sym_idx = (
                meta_df.select("symbol").join(sym_map_df, on="symbol", how="left")["sym_idx"].to_numpy()
            )
            u_sym = all_sym_idx[union_rows]
            u_day = days[union_rows]
            pos_union = np.column_stack([pos_dense[k][u_sym, u_day] for k in pos_names]).astype(np.float32)

            def _to_u(idx_arr: np.ndarray) -> np.ndarray:
                return np.searchsorted(union_rows, idx_arr)

            va_u = _to_u(iv)
            va_keys = meta_df.select("symbol", "date", "day_id")[iv]
            va_days = days[iv]
            va_raw5 = raw5[iv].astype(np.float64)

            xtr_a0, xva_a0 = _prepare_train_valid_features(l3_union, pos_union, _to_u(it_a0), va_u)
            pred_a0, pred_a0_s0, logs_a0 = fit_a0_l2_5seed(xtr_a0, rank5[it_a0], xva_a0, rank5[iv], hp)
            del xtr_a0, xva_a0

            frozen_df = pl.read_parquet(IMG_PRED_DIR / f"fold{fold_year}_POS.parquet")
            assert frozen_df["symbol"].equals(va_keys["symbol"]) and frozen_df["date"].equals(va_keys["date"])
            ic_frozen = float(daily_ic(va_days, frozen_df["prediction"].to_numpy(), va_raw5)["ic"].mean())
            ic_a0_5s = float(daily_ic(va_days, pred_a0, va_raw5)["ic"].mean())
            ic_a0_s0 = float(daily_ic(va_days, pred_a0_s0, va_raw5)["ic"].mean())
            diff_5s = abs(ic_a0_5s - ic_frozen)
            diff_s0 = abs(ic_a0_s0 - ic_frozen)
            repro_ok = bool(diff_5s <= 0.005)
            repro_gate.append(
                {
                    "fold": fold_year,
                    "val_year": fold_year - 1,
                    "ic_frozen_c1_pos": ic_frozen,
                    "ic_a0_seed0": ic_a0_s0,
                    "ic_a0_5seed": ic_a0_5s,
                    "abs_diff_seed0": diff_s0,
                    "abs_diff_5seed": diff_5s,
                    "pass": repro_ok,
                }
            )
            print(
                f"  [REPRO GATE fold={fold_year}] frozen={ic_frozen:.5f}, A0(s0)={ic_a0_s0:.5f} "
                f"(|diff|={diff_s0:.5f}), A0(5s)={ic_a0_5s:.5f} (|diff|={diff_5s:.5f}) -> {'PASS' if repro_ok else 'FAIL'}",
                flush=True,
            )
            if not repro_ok:
                raise RuntimeError(
                    f"Module A HARD STOP: A0 reproduction gate failed on fold {fold_year}: "
                    f"|{ic_a0_5s:.5f} - {ic_frozen:.5f}| = {diff_5s:.5f} > 0.005"
                )

            xtr_a1, xva_a1 = _prepare_train_valid_features(l3_union, pos_union, _to_u(it_a1), va_u)
            g_a1 = assign_tail_grades_by_day(days[it_a1], raw5[it_a1])
            pred_a1, logs_a1 = fit_lambdarank_5seed(
                xtr_a1, days[it_a1], g_a1, xva_a1, va_days, hp,
                purge_days=EMBARGO_5D, arm_label=f"A1_f{fold_year}", profile_first=(fold_idx == 0),
            )
            ic_a1 = float(daily_ic(va_days, pred_a1, va_raw5)["ic"].mean())
            print(f"  [A1 fold={fold_year}] rows={len(it_a1)} ({len(a1_days)} whole days vs A0 {len(it_a0)}) IC={ic_a1:.5f}", flush=True)

            y_bin_a2 = assign_top_decile_by_day(days[it_a1], raw5[it_a1])
            pred_a2, logs_a2 = fit_xentropy_5seed(xtr_a1, days[it_a1], y_bin_a2, xva_a1, hp)
            ic_a2 = float(daily_ic(va_days, pred_a2, va_raw5)["ic"].mean())
            print(f"  [A2 xentropy fold={fold_year}] IC={ic_a2:.5f}", flush=True)
            del xtr_a1, xva_a1

            xtr_a1x, xva_a1x = _prepare_train_valid_features(l3_union, pos_union, _to_u(it_a1x), va_u)
            g_a1x = assign_tail_grades_by_day(days[it_a1x], raw5[it_a1x])
            pred_a1x, logs_a1x = fit_lambdarank_5seed(
                xtr_a1x, days[it_a1x], g_a1x, xva_a1x, va_days, hp,
                purge_days=EMBARGO_5D, arm_label=f"A1x_f{fold_year}",
            )
            ic_a1x = float(daily_ic(va_days, pred_a1x, va_raw5)["ic"].mean())
            print(f"  [A1x buyable fold={fold_year}] rows={len(it_a1x)} IC={ic_a1x:.5f}", flush=True)
            del xtr_a1x, xva_a1x

            xtr_a3, xva_a3 = _prepare_train_valid_features(l3_union, pos_union, _to_u(it_a3), va_u)
            g_a3 = assign_tail_grades_by_day(days[it_a3], raw10[it_a3])
            pred_a3, logs_a3 = fit_lambdarank_5seed(
                xtr_a3, days[it_a3], g_a3, xva_a3, va_days, hp,
                purge_days=PURGE_10D, arm_label=f"A3_f{fold_year}",
            )
            ic_a3 = float(daily_ic(va_days, pred_a3, va_raw5)["ic"].mean())
            print(f"  [A3 H10 fold={fold_year}] rows={len(it_a3)} ({len(a3_days)} days, 11d purge) IC_5d={ic_a3:.5f}", flush=True)
            del xtr_a3, xva_a3

            for name, p_arr in (("A0", pred_a0), ("A1", pred_a1), ("A1x", pred_a1x), ("A2", pred_a2), ("A3", pred_a3)):
                pf = va_keys.with_columns(pl.Series("prediction", p_arr, dtype=pl.Float32))
                pf.write_parquet(PRED_DIR / f"fold{fold_year}_{name}.parquet", compression="zstd")
                arm_fold_preds[name].append(pf)

            train_meta_by_fold[str(fold_year)] = {
                "hp": hp,
                "a0_rows": int(len(it_a0)),
                "a1_rows": int(len(it_a1)),
                "a1_whole_days": int(len(a1_days)),
                "a1x_rows": int(len(it_a1x)),
                "a3_rows": int(len(it_a3)),
                "a3_whole_days": int(len(a3_days)),
                "a3_purge_gap_days": int(val_start_day - int(days[it_a3].max())),
                "val_rows": int(len(iv)),
                "ic_5d": {"A0": ic_a0_5s, "A1": ic_a1, "A1x": ic_a1x, "A2": ic_a2, "A3": ic_a3},
                "seeds": {"A0": logs_a0, "A1": logs_a1, "A1x": logs_a1x, "A2": logs_a2, "A3": logs_a3},
            }
            del meta_df, l3_union, pos_union, union_rows
            gc.collect()

        del dense, pos_dense
        gc.collect()

    # 2. Evaluate one arm at a time from disk to keep peak RSS < 2.2 GiB
    del arm_fold_preds
    gc.collect()

    def _load_arm_pred(arm_name: str) -> pl.DataFrame:
        df_p = pl.concat(
            [pl.read_parquet(PRED_DIR / f"fold{fy}_{arm_name}.parquet") for fy in FOLDS],
            how="vertical",
        ).sort(["date", "symbol"])
        assert_max_date_le_2024(df_p, f"module_a_pred_{arm_name}")
        return df_p

    mkt_cols = [
        "date", "symbol", "day_id", "open", "high", "low", "close", "factor",
        "vol20", "size_proxy", "amount", "prev_close", "suspect_action",
    ]
    diag_extra_cols = [
        "adj_open", "adj_close", "open30", "size_group", "st_proxy",
        "ret1", "ret5", "hold_exec5", "hold_resid5",
    ]
    panel_w = trim_panel_to_work_window(
        load_truncated_panel(use_cache=True, columns=list(dict.fromkeys(mkt_cols + diag_extra_cols))),
        dt.date(2021, 11, 1),
    )
    assert_max_date_le_2024(panel_w, "module_a_eval_panel")
    truth_sub = panel_w.filter(pl.col("date") >= dt.date(2022, 1, 1)).select("date", "symbol", "day_id", "hold_resid5", "vol20")
    diag_mkt = build_diag_market_data(panel_w)
    del panel_w
    gc.collect()
    prepared = diag_mkt.prepared
    dates, sid, arrays = prepared

    # Aligned EW_univ_o2o (full & ex-BSE) using A0's scored universe
    p_a0_tmp = _load_arm_pred("A0")
    sig_a0 = precompute_signals_map(p_a0_tmp, sid)
    ew_bundle = compute_ew_and_ceiling_o2o(dates, sid, arrays, sig_a0)
    ledger_dates = ew_bundle["ledger_dates"]
    ew_o2o = ew_bundle["ew_o2o"]
    del sig_a0, ew_bundle
    ex_ep_mask = np.array(
        [not (EX_EPISODE_START <= pd.Timestamp(d).date() <= EX_EPISODE_END) for d in ledger_dates],
        dtype=bool,
    )
    ex_ep_date_set = {pd.Timestamp(d).date() for d, m in zip(ledger_dates, ex_ep_mask) if m}

    bse_sym_mask = np.array(["XBSE" in s for s in sid], dtype=bool)
    sig_a0_exbse = precompute_signals_map(p_a0_tmp.filter(~is_bse_expr("symbol")), sid)
    ew_exbse_o2o = compute_ew_and_ceiling_o2o(
        dates, sid, arrays, sig_a0_exbse, ex_bse_mask_syms=bse_sym_mask
    )["ew_o2o"]
    del sig_a0_exbse, p_a0_tmp
    gc.collect()

    # Run H5 sleeves gross top-50 (P-A1), V4 net (P-A2), ex-BSE, and Top-N curve one arm at a time
    arm_eval: dict[str, Any] = {}
    slv_o2o_by_arm: dict[str, np.ndarray] = {}
    v4_o2o_by_arm: dict[str, np.ndarray] = {}
    three_lens_v4: list[dict[str, Any]] = []
    three_lens_slv: list[dict[str, Any]] = []
    topn_by_n: dict[int, dict[str, Any]] = {n_v: {"N": n_v} for n_v in (20, 50, 100, 200, 500)}

    for name in arm_names:
        p_df = _load_arm_pred(name)
        print(f"[Module A] Evaluating arm {name} (RSS={tree_rss_gib():.2f} GiB)...", flush=True)
        # H5 sleeves cost-free top-50 (matches 5d target for P-A1)
        d_slv, _, st_slv = run_preset("V0", p_df, prepared=prepared, structure="sleeves", buffer=False, lots=False, costfree=True)
        d_slv_exbse, _, _ = run_preset("V0", p_df, prepared=prepared, structure="sleeves", buffer=False, lots=False, costfree=True, ex_bse=True)
        # V4 net (P-A2)
        d_v4, _, st_v4 = run_preset("V4", p_df, prepared=prepared, costfree=False)
        d_v4_exbse, _, _ = run_preset("V4", p_df, prepared=prepared, costfree=False, ex_bse=True)

        r_slv_o2o = ledger_o2o_returns(d_slv)
        r_v4_o2o = ledger_o2o_returns(d_v4)
        r_slv_exbse_o2o = ledger_o2o_returns(d_slv_exbse)
        r_v4_exbse_o2o = ledger_o2o_returns(d_v4_exbse)
        slv_o2o_by_arm[name] = r_slv_o2o
        v4_o2o_by_arm[name] = r_v4_o2o

        ok_f = np.isfinite(r_slv_o2o) & np.isfinite(ew_o2o)
        ok_e = ok_f & ex_ep_mask
        ok_f_eb = np.isfinite(r_slv_exbse_o2o) & np.isfinite(ew_exbse_o2o)
        ok_e_eb = ok_f_eb & ex_ep_mask

        # Top-N curve for this arm (reuse N=50 from d_slv)
        topn_by_n[50][f"{name}_ex_bp"] = float(np.mean(r_slv_o2o[ok_e] - ew_o2o[ok_e]) * 1e4)
        topn_by_n[50][f"{name}_full_bp"] = float(np.mean(r_slv_o2o[ok_f] - ew_o2o[ok_f]) * 1e4)
        for n_val in (20, 100, 200, 500):
            d_n, _, _ = run_preset(
                "V0", p_df, prepared=prepared, n=n_val,
                structure="sleeves", buffer=False, lots=False, costfree=True,
            )
            ro = ledger_o2o_returns(d_n)
            ok_en = ex_ep_mask & np.isfinite(ro) & np.isfinite(ew_o2o)
            ok_fn = np.isfinite(ro) & np.isfinite(ew_o2o)
            topn_by_n[n_val][f"{name}_ex_bp"] = float(np.mean(ro[ok_en] - ew_o2o[ok_en]) * 1e4)
            topn_by_n[n_val][f"{name}_full_bp"] = float(np.mean(ro[ok_fn] - ew_o2o[ok_fn]) * 1e4)
            del d_n

        # Daily IC, NDCG@50, and volatility/right-tail lottery diagnostic
        jt = p_df.select("date", "symbol", "prediction").join(truth_sub, on=["date", "symbol"], how="inner").drop_nulls()
        di = daily_ic(jt["day_id"].to_numpy(), jt["prediction"].to_numpy(), jt["hold_resid5"].to_numpy())
        ndcg_df = compute_ndcg_at_k_by_day(jt["day_id"].to_numpy(), jt["prediction"].to_numpy(), jt["hold_resid5"].to_numpy(), k=50)
        dec_asym = compute_decile_asymmetry(p_df, truth_sub, ex_ep_date_set)
        corr_vol20 = float(np.corrcoef(jt["prediction"].to_numpy(), jt["vol20"].to_numpy())[0, 1])
        d10_sub = jt.with_columns(
            (pl.col("prediction").rank().over("date") / pl.len().over("date")).alias("_p")
        ).filter(pl.col("_p") > 0.90)
        d10_vol20 = float(d10_sub["vol20"].mean())
        d10_q95 = float(d10_sub["hold_resid5"].quantile(0.95))
        d10_q05 = float(d10_sub["hold_resid5"].quantile(0.05))
        d10_mean_5d = float(d10_sub["hold_resid5"].mean())
        del jt, d10_sub

        v4_buys = int(d_v4["buys"].sum())
        v4_blk = int(st_v4["blocked_buy"])
        slv_buys = int(d_slv["buys"].sum())
        slv_blk = int(st_slv["blocked_buy"])

        three_lens_v4.extend(summarize_three_lens_returns(d_v4, d_v4_exbse, variant=f"{name} (V4 Net)"))
        three_lens_slv.extend(summarize_three_lens_returns(d_slv, d_slv_exbse, variant=f"{name} (H5 Sleeves Gross)"))

        arm_eval[name] = {
            "ic_mean": float(di["ic"].mean()),
            "ndcg_50": float(ndcg_df["ndcg"].mean()),
            "corr_vol20": corr_vol20,
            "d10_vol20": d10_vol20,
            "d10_q95_5d": d10_q95,
            "d10_q05_5d": d10_q05,
            "d10_mean_5d": d10_mean_5d,
            "slv_full_ex_bp": float(np.mean(r_slv_o2o[ok_f] - ew_o2o[ok_f]) * 1e4),
            "slv_ex_ep_bp": float(np.mean(r_slv_o2o[ok_e] - ew_o2o[ok_e]) * 1e4),
            "slv_exbse_ex_ep_bp": float(np.mean(r_slv_exbse_o2o[ok_e_eb] - ew_exbse_o2o[ok_e_eb]) * 1e4),
            "v4_full_ex_bp": float(np.mean(r_v4_o2o[ok_f] - ew_o2o[ok_f]) * 1e4),
            "v4_ex_ep_bp": float(np.mean(r_v4_o2o[ok_e] - ew_o2o[ok_e]) * 1e4),
            "v4_exbse_ex_ep_bp": float(np.mean(r_v4_exbse_o2o[ok_e_eb] - ew_exbse_o2o[ok_e_eb]) * 1e4),
            "v4_blocked_buy": v4_blk,
            "v4_buys": v4_buys,
            "v4_entry_block_rate": float(v4_blk / max(v4_blk + v4_buys, 1)),
            "slv_blocked_buy": slv_blk,
            "slv_buys": slv_buys,
            "slv_entry_block_rate": float(slv_blk / max(slv_blk + slv_buys, 1)),
            "decile_asymmetry": dec_asym,
        }
        del p_df, d_slv, d_slv_exbse, d_v4, d_v4_exbse
        gc.collect()

    topn_rows = [topn_by_n[n_v] for n_v in (20, 50, 100, 200, 500)]

    # 3. Primary Tests: P-A1 and P-A2 (Holm m=2, two-sided alpha=0.05, ex-2024-09..11, block=20, B=10,000)
    ok_pa1 = ex_ep_mask & np.isfinite(slv_o2o_by_arm["A1"]) & np.isfinite(slv_o2o_by_arm["A0"]) & np.isfinite(ew_o2o)
    pa1_boot = paired_stationary_bootstrap_mean_diff(
        slv_o2o_by_arm["A1"][ok_pa1] - ew_o2o[ok_pa1],
        slv_o2o_by_arm["A0"][ok_pa1] - ew_o2o[ok_pa1],
        mean_block=20.0,
        n_boot=10_000,
        seed=SEED_BOOT_A,
    )
    ok_pa2 = ex_ep_mask & np.isfinite(v4_o2o_by_arm["A1"]) & np.isfinite(v4_o2o_by_arm["A0"]) & np.isfinite(ew_o2o)
    pa2_boot = paired_stationary_bootstrap_mean_diff(
        v4_o2o_by_arm["A1"][ok_pa2] - ew_o2o[ok_pa2],
        v4_o2o_by_arm["A0"][ok_pa2] - ew_o2o[ok_pa2],
        mean_block=20.0,
        n_boot=10_000,
        seed=SEED_BOOT_A + 1,
    )
    holm_ps = holm_adjust([pa1_boot["p_two_sided"], pa2_boot["p_two_sided"]])
    pa1_boot["p_holm"] = float(holm_ps[0])
    pa2_boot["p_holm"] = float(holm_ps[1])

    # Realized paired correlation check
    pa1_corr = float(np.corrcoef(slv_o2o_by_arm["A1"][ok_pa1] - ew_o2o[ok_pa1], slv_o2o_by_arm["A0"][ok_pa1] - ew_o2o[ok_pa1])[0, 1])
    pa2_corr = float(np.corrcoef(v4_o2o_by_arm["A1"][ok_pa2] - ew_o2o[ok_pa2], v4_o2o_by_arm["A0"][ok_pa2] - ew_o2o[ok_pa2])[0, 1])
    pa1_boot["paired_corr"] = pa1_corr
    pa2_boot["paired_corr"] = pa2_corr

    # Full-sample descriptive cross-checks
    ok_full = np.isfinite(slv_o2o_by_arm["A1"]) & np.isfinite(slv_o2o_by_arm["A0"]) & np.isfinite(ew_o2o)
    pa1_full = paired_stationary_bootstrap_mean_diff(
        slv_o2o_by_arm["A1"][ok_full] - ew_o2o[ok_full],
        slv_o2o_by_arm["A0"][ok_full] - ew_o2o[ok_full],
        mean_block=20.0, n_boot=5_000, seed=SEED_BOOT_A + 2,
    )
    pa2_full = paired_stationary_bootstrap_mean_diff(
        v4_o2o_by_arm["A1"][ok_full] - ew_o2o[ok_full],
        v4_o2o_by_arm["A0"][ok_full] - ew_o2o[ok_full],
        mean_block=20.0, n_boot=5_000, seed=SEED_BOOT_A + 3,
    )

    both_pos = bool(pa1_boot["mean_diff"] > 0.0 and pa2_boot["mean_diff"] > 0.0)
    any_holm_sig = bool(pa1_boot["p_holm"] < 0.05 or pa2_boot["p_holm"] < 0.05)
    gate_pass = bool(both_pos and any_holm_sig)

    # 5. Reuse 5-toggle exact Shapley attribution from l7/diag for A0 vs A1 (H=10)
    del truth_sub
    gc.collect()
    p_a0_shap = _load_arm_pred("A0")
    p_a1_shap = _load_arm_pred("A1")

    print(f"[Module A] Running 5-toggle exact Shapley channels (RSS={tree_rss_gib():.2f} GiB) for A0 & A1...", flush=True)
    workers = recommended_pool_workers(max_workers=POOL_WORKERS)
    shap_a0 = run_shapley_5_toggles(p_a0_shap, diag_mkt, h=10, ex_bse=False, n_workers=workers, n_boot=2000, seed=SEED_BOOT_A + 20)
    shap_a1 = run_shapley_5_toggles(p_a1_shap, diag_mkt, h=10, ex_bse=False, n_workers=workers, n_boot=2000, seed=SEED_BOOT_A + 21)

    def _clean_shap(s_dict: dict[str, Any]) -> dict[str, Any]:
        out = {}
        bl = s_dict["by_lens"]
        for dst_k, src_k in (("full", "full"), ("ex_ep", "ex_2024_09_11")):
            blk = bl[src_k]
            ch_by_name = {c["channel"]: c for c in blk["channels"]}
            out[dst_k] = {
                "total_loss_bp": float(blk["total_exec_loss_bp"]),
                "v0_gross_bp": float(blk["state_00000_ex_bp"]),
                "v31_net_bp": float(blk["state_11111_ex_bp"]),
                "channels": {
                    ch: {
                        "phi_bp": float(ch_by_name[ch]["mean"]),
                        "se_bp": float(ch_by_name[ch]["se_boot"]),
                        "share": float(ch_by_name[ch]["share_of_exec_loss"]),
                    }
                    for ch in TOGGLE_NAMES
                },
            }
        return out

    shapley_cmp = {"A0": _clean_shap(shap_a0), "A1": _clean_shap(shap_a1)}
    del diag_mkt, p_a0_shap, p_a1_shap
    gc.collect()

    elapsed = time.perf_counter() - t0
    mem = check_memory_headroom("module_a_finish")

    summary: dict[str, Any] = {
        "experiment": "E020",
        "idea_id": "I025",
        "trial_family": "l7_A",
        "prereg_sha256": prereg_sha,
        "repro_gate": repro_gate,
        "train_meta_by_fold": train_meta_by_fold,
        "arm_eval": arm_eval,
        "primary_tests": {
            "P_A1_H5_sleeves_gross_ex": pa1_boot,
            "P_A2_V4_net_ex": pa2_boot,
            "P_A1_full_desc": pa1_full,
            "P_A2_full_desc": pa2_full,
        },
        "gate": {
            "repro_gate_all_pass": all(r["pass"] for r in repro_gate),
            "both_primary_positive": both_pos,
            "at_least_one_holm_sig": any_holm_sig,
            "PASS_CANDIDATE": gate_pass,
        },
        "verdict": "PASS_CANDIDATE" if gate_pass else "FAIL",
        "three_lens_v4": three_lens_v4,
        "three_lens_slv": three_lens_slv,
        "topn_curve": topn_rows,
        "shapley_h10": shapley_cmp,
        "elapsed_seconds": elapsed,
        "peak_rss_gib": mem["tree_rss_gib"],
    }

    (RESULTS_DIR / "a_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    _write_a_report(summary)
    _log_a_records(summary)
    return summary


def _write_a_report(summary: dict[str, Any]) -> None:
    gate = summary["gate"]
    verdict = summary["verdict"]
    pa1 = summary["primary_tests"]["P_A1_H5_sleeves_gross_ex"]
    pa2 = summary["primary_tests"]["P_A2_V4_net_ex"]
    pa1_f = summary["primary_tests"]["P_A1_full_desc"]
    pa2_f = summary["primary_tests"]["P_A2_full_desc"]
    ae = summary["arm_eval"]

    lines: list[str] = [
        "# L7 Module A (I025 / E020) — Top-Tail LambdaRank Target Report",
        "",
        f"- **Verdict:** **`{verdict}`** (`2022–2024` is spent; any pass is a **candidate**, not a finding. Stock one-shot test order: Module A if A passes, else Module B if B passes, else none).",
        f"- **Pre-registration:** [`PREREG.md`](file:///D:/quant/research_reframe/l7/A/PREREG.md) (`sha256`: `{summary['prereg_sha256']}`).",
        "- **Six acknowledged selection channels:** (1) `C1_POS` selected on 2022–2024; (2) `V4` selected on 2022–2024; (3) `E019` motivated A and B; (4) B's top-N context; (5) lens choices; (6) reviewer edits in synthesis v0.2.",
        "- **Arms:** `A0` = 5-seed retrained `C1_POS` (L2 on cross-sectional rank); `A1` = 5-seed LambdaRank (5 tail-refined grades `[0-50, 50-80, 80-95, 95-99, 99-100]`, `label_gain=[0,1,2,4,8]`, intact whole-day subsampling, frozen `A0` HP cell per fold); `A1x` = buyable-only grades; `A2` = top-decile binary `xentropy`; `A3` = `hold_resid10` LambdaRank with 11-day purge (**marked as using validation-selected horizon `H=10`**).",
        "",
        "## 1. Three-Lens & Per-Year Returns Summary",
        "",
        "### 1.1 V4 Ledger Net Returns (`Full`, `ex-BSE`, `ex-2024-09..11`, Per Year)",
        "",
        format_three_lens_returns_table(summary["three_lens_v4"]),
        "",
        "### 1.2 H=5 Sleeves Top-50 Cost-Free Gross Returns (`Full`, `ex-BSE`, `ex-2024-09..11`, Per Year)",
        "",
        format_three_lens_returns_table(summary["three_lens_slv"]),
        "",
        "## 2. Reproduction Gate (A0 vs Frozen `C1_POS`, Hard Stop at `0.005`)",
        "",
        "| Fold | Val Year | Frozen `C1_POS` IC | `A0` Seed 0 IC | `A0` 5-Seed IC | `|Diff|` (5-Seed) | Status |",
        "|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in summary["repro_gate"]:
        lines.append(
            f"| {r['fold']} | {r['val_year']} | {r['ic_frozen_c1_pos']:.5f} | {r['ic_a0_seed0']:.5f} | "
            f"{r['ic_a0_5seed']:.5f} | {r['abs_diff_5seed']:.5f} | **{'PASS' if r['pass'] else 'FAIL'}** |"
        )

    lines.extend([
        "",
        "## 3. Primary Tests (`Holm m=2`, `ex-2024-09..11`, Paired Stationary Bootstrap Block=20, B=10,000)",
        "",
        "| Test | Portfolio | `A1` Excess (bp/d) | `A0` Excess (bp/d) | `A1 − A0` (bp/d) | Boot SE (bp/d) | Realized MDE80 | Paired `ρ` | Raw 2-sided `p` | Holm `p` | Full-Sample `Δ` (bp/d, `p`) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        f"| **P-A1** | H=5 Sleeves Gross Top-50 | {ae['A1']['slv_ex_ep_bp']:+.2f} | {ae['A0']['slv_ex_ep_bp']:+.2f} | **{pa1['mean_diff']*1e4:+.2f}** | {pa1['boot_se']*1e4:.2f} | {pa1['mde_80_boot']*1e4:.2f} | {pa1['paired_corr']:.3f} | {pa1['p_two_sided']:.4f} | **{pa1['p_holm']:.4f}** | {pa1_f['mean_diff']*1e4:+.2f} (`p={pa1_f['p_two_sided']:.4f}`) |",
        f"| **P-A2** | V4 Ledger Net | {ae['A1']['v4_ex_ep_bp']:+.2f} | {ae['A0']['v4_ex_ep_bp']:+.2f} | **{pa2['mean_diff']*1e4:+.2f}** | {pa2['boot_se']*1e4:.2f} | {pa2['mde_80_boot']*1e4:.2f} | {pa2['paired_corr']:.3f} | {pa2['p_two_sided']:.4f} | **{pa2['p_holm']:.4f}** | {pa2_f['mean_diff']*1e4:+.2f} (`p={pa2_f['p_two_sided']:.4f}`) |",
        "",
        f"- **Gate Verdict:** Both positive = `{gate['both_primary_positive']}`; At least one `p_Holm < 0.05` = `{gate['at_least_one_holm_sig']}` -> **`{verdict}`**.",
        "",
        "## 4. Arm Comparison: IC, NDCG@50, Decile Asymmetry, `ex-BSE` & Entry-Block Rate",
        "",
        "| Arm | Daily Rank IC | NDCG@50 | `ex-ep` `D10−EW` (bp/d) | `ex-ep` `EW−D1` (bp/d) | Top Share | H5 Slv `ex-ep` (Full / `ex-BSE`) | V4 Net `ex-ep` (Full / `ex-BSE`) | V4 Entry Block Rate | H5 Slv Entry Block Rate |",
        "|---|---:|---:|---:|---:|---:|---|---|---:|---:|",
    ])
    for name in ("A0", "A1", "A1x", "A2", "A3"):
        a = ae[name]
        da = a["decile_asymmetry"]
        tag = " (val-selected H10)" if name == "A3" else ""
        spread_tot = da["ex_d10_minus_ew_bp"] + da["ex_ew_minus_d1_bp"]
        top_sh_str = f"{(da['ex_d10_minus_ew_bp'] / spread_tot)*100:.1f}%" if spread_tot > 0.1 else "n/a (D10<D1)"
        lines.append(
            f"| **{name}{tag}** | {a['ic_mean']:.5f} | {a['ndcg_50']:.4f} | {da['ex_d10_minus_ew_bp']:+.2f} | "
            f"{da['ex_ew_minus_d1_bp']:+.2f} | {top_sh_str} | "
            f"{a['slv_ex_ep_bp']:+.2f} / {a['slv_exbse_ex_ep_bp']:+.2f} | "
            f"{a['v4_ex_ep_bp']:+.2f} / {a['v4_exbse_ex_ep_bp']:+.2f} | "
            f"{a['v4_entry_block_rate']*100:.2f}% ({a['v4_blocked_buy']}) | "
            f"{a['slv_entry_block_rate']*100:.2f}% ({a['slv_blocked_buy']}) |"
        )

    lines.extend([
        "",
        "## 4.1 Mechanism Diagnosis: Right-Tail Convexity Selects Volatility (Lottery Effect)",
        "",
        "Because `P(R > c) = 1 - Φ((c - μ) / σ)` is strictly increasing in volatility `σ` for any high right-tail threshold `c` (top 1%, top 5%, top 10%), and because `[0–50%)` assigns flat gain `0` regardless of left-tail depth, convex right-tail objectives (`A1/A1x/A3` LambdaRank with `label_gain=[0,1,2,4,8]` and `A2` top-decile `xentropy`) invert the China A-share low-volatility anomaly (`corr(A0, vol20) < 0` -> `corr(A1/A2, vol20) > 0`): they successfully boost D10 right-tail `q95(5d)` (and `NDCG@50` on right-tail grades), while absorbing severe left-tail `q05(5d)` and strongly negative mean returns.",
        "",
        "| Arm | `corr(pred, vol20)` | D10 Mean `vol20` | D10 `q95(5d)` | D10 `q05(5d)` | D10 Mean `5d` (`hold_resid5`) |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for name in ("A0", "A1", "A1x", "A2", "A3"):
        a = ae[name]
        lines.append(
            f"| **{name}** | {a['corr_vol20']:+.3f} | {a['d10_vol20']*100:.2f}% | "
            f"{a['d10_q95_5d']*100:+.2f}% | {a['d10_q05_5d']*100:+.2f}% | {a['d10_mean_5d']*100:+.3f}% |"
        )

    lines.extend([
        "",
        "## 5. Descriptive Top-N Curve (Cost-Free H=5 Sleeves Excess over `EW_univ`, `ex-2024-09..11` [Full] bp/d)",
        "",
        "| Top-N | `A0` (L2) | `A1` (LambdaRank) | `A1x` (Buyable) | `A2` (XEntropy) | `A3` (H10, val-sel) | `A1 − A0` (`ex-ep`) |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in summary["topn_curve"]:
        lines.append(
            f"| {r['N']} | {r['A0_ex_bp']:+.2f} [{r['A0_full_bp']:+.2f}] | "
            f"{r['A1_ex_bp']:+.2f} [{r['A1_full_bp']:+.2f}] | "
            f"{r['A1x_ex_bp']:+.2f} [{r['A1x_full_bp']:+.2f}] | "
            f"{r['A2_ex_bp']:+.2f} [{r['A2_full_bp']:+.2f}] | "
            f"{r['A3_ex_bp']:+.2f} [{r['A3_full_bp']:+.2f}] | "
            f"{r['A1_ex_bp'] - r['A0_ex_bp']:+.2f} |"
        )

    sh0 = summary["shapley_h10"]["A0"]["ex_ep"]
    sh1 = summary["shapley_h10"]["A1"]["ex_ep"]
    lines.extend([
        "",
        "## 6. Five-Toggle Exact Shapley Attribution (`H=10`, `ex-2024-09..11`, Reused from `l7/diag`)",
        "",
        f"Total translation loss (Ideal Gross -> Net V4): `A0 = {sh0['total_loss_bp']:+.2f} bp/d` (`{sh0['v0_gross_bp']:+.2f} -> {sh0['v31_net_bp']:+.2f}`); `A1 = {sh1['total_loss_bp']:+.2f} bp/d` (`{sh1['v0_gross_bp']:+.2f} -> {sh1['v31_net_bp']:+.2f}`).",
        "",
        "| Toggle Channel | `A0` Loss (bp/d ± SE) | `A0` Share | `A1` Loss (bp/d ± SE) | `A1` Share | `A1 − A0` Loss Δ |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for ch in TOGGLE_NAMES:
        c0 = sh0["channels"][ch]
        c1 = sh1["channels"][ch]
        lines.append(
            f"| `{ch}` | {c0['phi_bp']:+.2f} (±{c0['se_bp']:.2f}) | {c0['share']*100:.1f}% | "
            f"{c1['phi_bp']:+.2f} (±{c1['se_bp']:.2f}) | {c1['share']*100:.1f}% | {c1['phi_bp'] - c0['phi_bp']:+.2f} |"
        )

    lines.extend([
        "",
        "## 7. Artifacts",
        "",
        f"- [`a_summary.json`](file:///D:/quant/research_reframe/l7/A/results/a_summary.json)",
        f"- Predictions directory: [`predictions/`](file:///D:/quant/research_reframe/l7/A/results/predictions)",
        f"- Elapsed: `{summary['elapsed_seconds']:.1f}s`, RSS: `{summary['peak_rss_gib']:.2f} GiB`.",
    ])
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _log_a_records(summary: dict[str, Any]) -> None:
    pa1 = summary["primary_tests"]["P_A1_H5_sleeves_gross_ex"]
    pa2 = summary["primary_tests"]["P_A2_V4_net_ex"]
    verdict = summary["verdict"]
    log_attempt(
        "l7_A",
        {
            "scope": "l7_A",
            "status": "completed",
            "verdict": verdict,
            "prereg_sha256": summary["prereg_sha256"],
            "repro_gate": summary["repro_gate"],
            "p_a1_diff_bp": pa1["mean_diff"] * 1e4,
            "p_a1_p_raw": pa1["p_two_sided"],
            "p_a1_p_holm": pa1["p_holm"],
            "p_a2_diff_bp": pa2["mean_diff"] * 1e4,
            "p_a2_p_raw": pa2["p_two_sided"],
            "p_a2_p_holm": pa2["p_holm"],
            "gate": summary["gate"],
        },
        experiment="E020",
        idea_id="I025",
        fits=75,  # 5 arms x 5 seeds x 3 folds
    )
    status_cn = "候补通过" if verdict == "PASS_CANDIDATE" else "已否决"
    append_idea_csv(
        "I025",
        date_str="2026-12-04",
        source="L7架构综合/E019诊断",
        category="目标函数/排序",
        content="头部细化5档LambdaRank目标(label_gain=[0,1,2,4,8], 整日采样保持查询完整, 冻结A0超参, 5种子集成, Holm m=2检验P-A1/P-A2)",
        status=status_cn,
    )
    append_experiment_csv(
        "E020",
        date_str="2026-12-04",
        name="L7 Module A: 头部LambdaRank排序目标(A1 vs A0, 5种子x3折)",
        ideas="I025",
        metric="Holm m=2 ex-2024-09..11 paired (A1-A0) P-A1(H5 sleeves) & P-A2(V4 net)",
        result=f"P-A1={pa1['mean_diff']*1e4:+.2f}bp/d (p_H={pa1['p_holm']:.4f}), P-A2={pa2['mean_diff']*1e4:+.2f}bp/d (p_H={pa2['p_holm']:.4f})",
        conclusion=f"{verdict} ({'通过双正+Holm显著门槛，成为股票一次性检验唯一候选' if verdict == 'PASS_CANDIDATE' else '未通过门槛'})",
        report_path="research_reframe/l7/A/REPORT.md",
    )


if __name__ == "__main__":
    res = run_module_a()
    pa1 = res["primary_tests"]["P_A1_H5_sleeves_gross_ex"]
    pa2 = res["primary_tests"]["P_A2_V4_net_ex"]
    print(
        f"\n[Module A DONE] verdict={res['verdict']} "
        f"P-A1={pa1['mean_diff']*1e4:+.2f}bp/d (p_H={pa1['p_holm']:.4f}) "
        f"P-A2={pa2['mean_diff']*1e4:+.2f}bp/d (p_H={pa2['p_holm']:.4f}) "
        f"elapsed={res['elapsed_seconds']:.1f}s"
    )
