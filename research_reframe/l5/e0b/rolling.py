"""Quarterly rolling-retrain planning, embargo enforcement, and fitting for L5 Stage E0'' (D3).

Protocol (L5_ROUND1_SYNTHESIS.md §6 & E0'' leakage rules):
- Within each validation year `val_year = fold_year - 1`, partition validation rows into
  the 4 calendar quarters `q in {1, 2, 3, 4}`.
- For quarter `q`, let `q_start_day` be the first trading day (`min(day_id)`) of calendar
  quarter `q` in `val_year` (across all trading days of `val_year`, before any start-of-year
  validation embargo; thus `q_start_day <= min(valid_days_in_q)` always holds, and for Q1
  `q_start_day == min(val_year_days)` so Q1's training window is identical to C0's).
- Retrain training mask: strictly `label_end < q_start_day - embargo` (with `embargo = 6`).
  No sample with `label_end >= q_start_day - embargo` is ever eligible for quarter `q`'s fit.
- Subsampling: identical to C0 (`day_id % 2 == 0`, deterministic hash cap up to 1024 stocks/day).
- Imputation: training-period frozen median computed solely on quarter `q`'s training rows.
- Hyperparameters & stopping:
  - Tree hyperparameters (`num_leaves`, `min_child_samples`, etc.) stay identical to C0 on the
    same fold.
  - Boosting rounds (`n_estimators`) are fixed to `c0_best_iteration` (the boosting round count
    chosen by early stopping for C0 on the same fold), with NO `eval_set` and NO early stopping
    on quarter `q`'s validation data or any later data.
"""
from __future__ import annotations

from dataclasses import dataclass
import datetime as dt
import gc
import time
import traceback
from typing import Any, Callable

import numpy as np
import polars as pl
from lightgbm import LGBMRegressor

from ...ranking_v2 import CAP, SEED, daily_ic, impute, sample_rows

DEFAULT_EMBARGO = 6
QUARTERS = (1, 2, 3, 4)


@dataclass(frozen=True)
class QuarterSlice:
    """Strictly leak-free index slice for one calendar quarter of a validation year."""

    quarter: int
    val_year: int
    q_start_day: int
    cutoff_label_end_exclusive: int
    max_train_label_end: int
    max_train_day_id: int
    min_valid_day_id: int
    max_valid_day_id: int
    it: np.ndarray  # Global row indices (into fold panel) for quarterly training
    iv_pos: np.ndarray  # Positions into fold-level `iv` belonging to this quarter
    iv_global: np.ndarray  # Global row indices (into fold panel) for this quarter's validation


def assert_quarter_embargo(
    label_end: np.ndarray,
    days: np.ndarray,
    it: np.ndarray,
    q_start_day: int,
    valid_days_q: np.ndarray,
    embargo: int = DEFAULT_EMBARGO,
) -> None:
    """Hard runtime guard: verify no training sample violates the quarter embargo."""
    if len(it) == 0:
        raise ValueError(f"Empty training set for q_start_day={q_start_day}")
    if len(valid_days_q) == 0:
        raise ValueError(f"Empty validation set for q_start_day={q_start_day}")

    cutoff = int(q_start_day) - int(embargo)
    tr_label_end = np.asarray(label_end[it])
    tr_days = np.asarray(days[it])
    min_val_day = int(np.min(valid_days_q))

    if int(q_start_day) > min_val_day:
        raise ValueError(
            f"q_start_day ({q_start_day}) exceeds min validation day ({min_val_day})"
        )
    if np.any(tr_label_end >= cutoff):
        bad = int(np.max(tr_label_end))
        raise ValueError(
            f"Embargo violation: training sample has label_end={bad} >= q_start_day({q_start_day}) - embargo({embargo}) = {cutoff}"
        )
    if np.any(tr_label_end >= min_val_day - int(embargo)):
        bad = int(np.max(tr_label_end))
        raise ValueError(
            f"Validation embargo violation: training sample has label_end={bad} >= min_valid_day({min_val_day}) - embargo({embargo})"
        )
    if np.any(tr_days % 2 != 0):
        raise ValueError("Even-day subsample violation: odd day_id present in quarterly training set")


def build_quarter_retrain_plan(
    dates: np.ndarray,
    days: np.ndarray,
    label_end: np.ndarray,
    hashes: np.ndarray,
    eligible: np.ndarray,
    iv: np.ndarray,
    val_year: int,
    embargo: int = DEFAULT_EMBARGO,
    cap: int = CAP,
) -> list[QuarterSlice]:
    """Construct the 4 quarterly train/validation slices for one validation year.

    Every row in `iv` is assigned to exactly one quarter `q in {1, 2, 3, 4}`.
    Each quarter's training set `it` uses all eligible, even-day, hash-capped rows
    with `label_end < q_start_day - embargo`.
    """
    date_ser = pl.Series("date", dates).cast(pl.Date)
    years_arr = date_ser.dt.year().to_numpy()
    quarters_arr = date_ser.dt.quarter().to_numpy()

    if np.any(years_arr > val_year):
        raise ValueError(
            f"Panel contains rows after validation year {val_year}: max year={int(years_arr.max())}"
        )

    iv_arr = np.asarray(iv, dtype=np.int64)
    if np.any(years_arr[iv_arr] != val_year):
        raise ValueError(f"Validation indices `iv` contain rows outside validation year {val_year}")

    even_eligible = (days % 2 == 0) & eligible
    iv_quarters = quarters_arr[iv_arr]
    slices: list[QuarterSlice] = []
    covered = np.zeros(len(iv_arr), dtype=bool)

    for q in QUARTERS:
        # First trading day of calendar quarter q in val_year (across ALL rows of val_year)
        cal_q_mask = (years_arr == val_year) & (quarters_arr == q)
        if not np.any(cal_q_mask):
            raise ValueError(f"No calendar trading days found for {val_year} Q{q}")
        q_start_day = int(days[cal_q_mask].min())

        iv_pos = np.flatnonzero(iv_quarters == q)
        if len(iv_pos) == 0:
            raise ValueError(f"No eligible validation rows found for {val_year} Q{q}")
        iv_global = iv_arr[iv_pos]
        covered[iv_pos] = True

        cutoff = q_start_day - int(embargo)
        tr_q_mask = (label_end < cutoff) & even_eligible
        it_q = sample_rows(days, hashes, tr_q_mask, cap=cap)

        assert_quarter_embargo(
            label_end=label_end,
            days=days,
            it=it_q,
            q_start_day=q_start_day,
            valid_days_q=days[iv_global],
            embargo=embargo,
        )

        slices.append(
            QuarterSlice(
                quarter=q,
                val_year=val_year,
                q_start_day=q_start_day,
                cutoff_label_end_exclusive=cutoff,
                max_train_label_end=int(label_end[it_q].max()),
                max_train_day_id=int(days[it_q].max()),
                min_valid_day_id=int(days[iv_global].min()),
                max_valid_day_id=int(days[iv_global].max()),
                it=it_q,
                iv_pos=iv_pos,
                iv_global=iv_global,
            )
        )

    if not np.all(covered):
        raise ValueError(f"Quarterly slices failed to cover {int((~covered).sum())} validation rows")

    return slices


def fit_predict_rolling_d3(
    fold_year: int,
    plan: list[QuarterSlice],
    feature_matrix: np.ndarray,
    row_to_local: np.ndarray,
    y_rank_all: np.ndarray,
    raw_valid: np.ndarray,
    day_valid: np.ndarray,
    ex_mask_valid: np.ndarray,
    feature_names: list[str],
    c0_params: dict[str, Any],
    c0_best_iteration: int,
    lgbm_threads: int = 6,
    log_fn: Callable[[dict[str, Any]], None] | None = None,
    disk_check_fn: Callable[[], float] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fit D3 (quarterly rolling retrain) on one fold using C0's frozen params and tree count.

    Parameters
    ----------
    feature_matrix:
        Compact `(M, P)` float32 matrix containing all rows referenced by `row_to_local`.
    row_to_local:
        Integer array mapping global panel row index -> row index in `feature_matrix`.
    """
    n_valid = len(day_valid)
    preds = np.full(n_valid, np.nan, dtype=np.float32)
    quarter_metas: list[dict[str, Any]] = []
    start_all = time.perf_counter()

    n_estimators = int(c0_best_iteration)
    if n_estimators < 1:
        raise ValueError(f"Invalid c0_best_iteration={c0_best_iteration}")

    for sl in plan:
        if disk_check_fn is not None:
            disk_check_fn()
        t0 = time.perf_counter()
        loc_tr = row_to_local[sl.it]
        loc_va = row_to_local[sl.iv_global]
        if np.any(loc_tr < 0) or np.any(loc_va < 0):
            raise RuntimeError(f"Unmapped feature row in fold {fold_year} Q{sl.quarter}")

        xtr_q = feature_matrix[loc_tr].copy()
        xv_q = feature_matrix[loc_va].copy()
        y_tr_q = y_rank_all[sl.it].astype(np.float32, copy=False)

        # Training-period frozen median imputation strictly from quarter q's training set
        med = impute(xtr_q, xv_q, np.empty((0, xtr_q.shape[1]), dtype=np.float32))
        del med

        base_log = dict(
            fold=fold_year,
            validation_year=fold_year - 1,
            group="D3",
            quarter=sl.quarter,
            target="hold_resid5",
            objective="regression",
            target_transform="rank",
            params=dict(c0_params),
            fixed_n_estimators=n_estimators,
            early_stopping_method="fixed_to_c0_fold_best_iteration",
            n_features=len(feature_names),
            train_rows=int(len(xtr_q)),
            valid_rows=int(len(xv_q)),
            q_start_day=sl.q_start_day,
            cutoff_label_end_exclusive=sl.cutoff_label_end_exclusive,
            max_train_label_end=sl.max_train_label_end,
            max_train_day_id=sl.max_train_day_id,
            min_valid_day_id=sl.min_valid_day_id,
            max_valid_day_id=sl.max_valid_day_id,
            weighted=False,
        )
        if log_fn is not None:
            log_fn({**base_log, "status": "started"})

        try:
            model = LGBMRegressor(
                **c0_params,
                n_estimators=n_estimators,
                learning_rate=0.05,
                colsample_bytree=0.7,
                reg_lambda=10.0,
                verbosity=-1,
                n_jobs=lgbm_threads,
                random_state=SEED,
                device_type="cpu",
                deterministic=True,
                force_col_wise=True,
                objective="regression",
            )
            # Strictly NO eval_set and NO early_stopping on validation quarter
            model.fit(xtr_q, y_tr_q)
            pq = model.predict(xv_q).astype(np.float32)
            preds[sl.iv_pos] = pq

            d_q_all = daily_ic(day_valid[sl.iv_pos], pq, raw_valid[sl.iv_pos])
            ex_q = ex_mask_valid[sl.iv_pos]
            d_q_ex = daily_ic(day_valid[sl.iv_pos][ex_q], pq[ex_q], raw_valid[sl.iv_pos][ex_q])
            q_ic_all = float(d_q_all["ic"].mean()) if len(d_q_all) else float("nan")
            q_ic_ex = float(d_q_ex["ic"].mean()) if len(d_q_ex) else float("nan")
            secs = time.perf_counter() - t0

            q_rec = dict(
                quarter=sl.quarter,
                q_start_day=sl.q_start_day,
                cutoff_label_end_exclusive=sl.cutoff_label_end_exclusive,
                max_train_label_end=sl.max_train_label_end,
                max_train_day_id=sl.max_train_day_id,
                min_valid_day_id=sl.min_valid_day_id,
                max_valid_day_id=sl.max_valid_day_id,
                train_rows=int(len(xtr_q)),
                valid_rows=int(len(xv_q)),
                n_estimators=n_estimators,
                validation_rankic_all=q_ic_all,
                validation_rankic_ex=q_ic_ex,
                seconds=secs,
            )
            quarter_metas.append(q_rec)
            if log_fn is not None:
                log_fn(
                    {
                        **base_log,
                        "status": "completed",
                        "validation_rankic": q_ic_all,
                        "validation_rankic_ex": q_ic_ex,
                        "best_iteration": n_estimators,
                        "seconds": secs,
                        "full_params": model.get_params(),
                    }
                )
            del model, xtr_q, xv_q
            gc.collect()
        except Exception:
            if log_fn is not None:
                log_fn(
                    {
                        **base_log,
                        "status": "failed",
                        "seconds": time.perf_counter() - t0,
                        "error": traceback.format_exc(),
                    }
                )
            raise

    if not np.all(np.isfinite(preds)):
        raise RuntimeError(f"Non-finite D3 predictions in fold {fold_year}")

    d_all = daily_ic(day_valid, preds, raw_valid)
    d_ex = daily_ic(day_valid[ex_mask_valid], preds[ex_mask_valid], raw_valid[ex_mask_valid])
    val_all = float(d_all["ic"].mean()) if len(d_all) else float("nan")
    val_ex = float(d_ex["ic"].mean()) if len(d_ex) else float("nan")
    total_secs = time.perf_counter() - start_all

    meta = dict(
        fold=fold_year,
        validation_year=fold_year - 1,
        group="D3",
        n_features=len(feature_names),
        selected_params=dict(c0_params),
        best_iteration=n_estimators,
        early_stopping_method="fixed_to_c0_fold_best_iteration",
        validation_rankic_all=val_all,
        validation_rankic_ex=val_ex,
        train_rows_by_quarter=[q["train_rows"] for q in quarter_metas],
        valid_rows=int(n_valid),
        seconds=total_secs,
        quarters=quarter_metas,
    )
    if log_fn is not None:
        log_fn({**meta, "status": "selected"})
    return preds, meta
