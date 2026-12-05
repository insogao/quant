r"""L6 Step 2b (A0-VOL): CPU-only long-window price-volume (`VOLPOS`) ablation.

Follows `D:\quant\research_reframe\l6\a0_vol\A0VOL_PREREG.md` verbatim:
- Feature block `VOLPOS` (18 strictly causal daily features: 6 types x w in {60, 120, 250}):
    1. `vol_pos_{w}`         = (log(amt_ma5) - min_w(log(amt_ma5))) / (max_w - min_w)
    2. `vol_ratio_{w}`       = amt_ma5 / amt_ma_w
    3. `vol_up_share_{w}`    = sum(amount on up days) / sum(amount) over w
    4. `vol_pv_corr_{w}`     = corr(ret, delta_log_amount) over w
    5. `vol_vwap_dist_{w}`   = adj_close / VWAP_w - 1, where VWAP_w = sum(amount) / sum(amount / adj_close)
    6. `vol_pos_x_ratio_{w}` = pos_range_{w} * vol_ratio_{w}
  All features use `amount` (split-invariant turnover) and backward-adjusted `adj_close`, never raw volume;
  strictly causal (`<= t`), `< 80%` valid days or any `suspect_action` in window -> native `NaN`, no interpolation.
- Primary confirmatory Holm family (m = 2):
    `(C1_POS + VOLPOS) - C1_POS` on `ex_open_limit` and `all` (HAC6, TOST +-0.004).
- Descriptive arms:
    - Per-window split on `C1_POS`: `C1_POS_VOL_60`, `C1_POS_VOL_120`, `C1_POS_VOL_250`, `C1_POS_VOL_120_250`
    - Daily-only baseline + VOLPOS: `D1_VOLPOS` (`DAILY_L3_47 + POS + VOLPOS`)
- Reuses exact `l5/img/stage_a_pos.py` and `l6/a0/run_a0.py` machinery, hyperparameters, splits, and evaluation.
- Hard boundary: `date <= 2024-12-31` (never reads >= 2025-01-01 or >= 2026-10-01).
- Every fit logged to `D:\quant\research_reframe\research_log\attempts.jsonl`.
"""
from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import datetime as dt
import gc
import json
import math
import time
import traceback
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from lightgbm import LGBMRegressor, early_stopping, log_evaluation

from ...dataset import OUT, disk_check
from ...ranking_v2 import SEED, daily_ic, impute
from ...l5.e0.features import BASE_74
from ...l5.e0.runner import GRID, MAX_TREES, PATIENCE
from ...l5.e0.stats import (
    DEFAULT_EQ_BOUND,
    DEFAULT_LAGS,
    hac_stats,
    holm_adjust,
    paired_comparison,
    tost_conclusion,
)
from ...l5.img.config import (
    ATTEMPTS_PATH,
    FOLDS,
    LGBM_THREADS,
    MAX_ALLOWED_DATE,
    MAX_RSS_GIB,
    MEASURES,
    MIN_VALID_FRAC,
    PRED_DIR as IMG_PRED_DIR,
)
from ...l5.img.data import DensePanel, E0_PRED_DIR, build_fold_split, load_dense_panel
from ...l5.img.stage_a_pos import (
    _extract_c0_l3_matrices,
    compute_pos_features_dense,
    pos_feature_names,
)
from ...l5.probe.data import tree_rss_gib
from ..a0.run_a0 import DAILY_L3_47, DAILY_L3_INDICES, PRED_DIR as A0_PRED_DIR

A0_VOL_DIR = OUT / "l6" / "a0_vol"
RESULTS_DIR = A0_VOL_DIR / "results"
PRED_DIR = RESULTS_DIR / "predictions"

VOLPOS_WINDOWS: tuple[int, ...] = (60, 120, 250)
VOLPOS_TYPES: tuple[str, ...] = (
    "vol_pos",
    "vol_ratio",
    "vol_up_share",
    "vol_pv_corr",
    "vol_vwap_dist",
    "vol_pos_x_ratio",
)


def volpos_names_for_windows(windows: Sequence[int] = VOLPOS_WINDOWS) -> list[str]:
    names: list[str] = []
    for w in windows:
        for t in VOLPOS_TYPES:
            names.append(f"{t}_{w}")
    return names


VOLPOS_ALL_NAMES: tuple[str, ...] = tuple(volpos_names_for_windows(VOLPOS_WINDOWS))


def _window_sum(cs: np.ndarray, w: int) -> np.ndarray:
    out = cs.copy()
    if w < cs.shape[1]:
        out[:, w:] = cs[:, w:] - cs[:, :-w]
    return out


def compute_volpos_features_dense(
    panel: DensePanel,
    pos_dense: dict[str, np.ndarray] | None = None,
    windows: Sequence[int] = VOLPOS_WINDOWS,
) -> dict[str, np.ndarray]:
    """Compute the 18 strictly causal daily VOLPOS features on `DensePanel` (float32, NaN if invalid).

    Rules (matching `A0VOL_PREREG.md` §2):
    - Strictly causal (`<= t`), no interpolation, native NaN when invalid.
    - Uses backward-adjusted `adj_close` and split-invariant RMB turnover `amount` (never raw `volume`).
    - Requires `valid[s, t]`, `>= ceil(0.80 * w)` valid days in `[t - w + 1, t]`, and zero `suspect_action`
      days in `[t - w + 1, t]` (and `>= 4/5` valid days with zero suspect for `amt_ma5`).
    """
    if pos_dense is None:
        pos_dense = compute_pos_features_dense(panel)

    s_cnt, t_cnt = panel.n_symbols, panel.n_days
    close = panel.adj_close.astype(np.float64, copy=False)
    amount = panel.amount.astype(np.float64, copy=False)
    valid = panel.valid & np.isfinite(amount) & (amount > 0.0) & np.isfinite(close) & (close > 0.0)
    suspect = panel.suspect

    cs_val = np.cumsum(valid.astype(np.int32), axis=1)
    cs_sus = np.cumsum(suspect.astype(np.int32), axis=1)
    amt_zero = np.where(valid, amount, 0.0)
    cs_amt = np.cumsum(amt_zero, axis=1)

    # Split-adjusted share volume: amount / adj_close = raw_volume / hfq_factor (immune to split jumps)
    adj_shares = np.where(valid, amount / np.where(valid, close, 1.0), 0.0)
    cs_shares = np.cumsum(adj_shares, axis=1)
    del adj_shares

    # 5-day causal average amount & log(amt_ma5)
    w5 = 5
    min_5 = int(math.ceil(MIN_VALID_FRAC * w5 - 1e-12))  # 4
    cnt_5 = _window_sum(cs_val, w5)
    sus_5 = _window_sum(cs_sus, w5)
    sum_amt_5 = _window_sum(cs_amt, w5)
    ok_5 = valid & (cnt_5 >= min_5) & (sus_5 == 0) & (sum_amt_5 > 0.0)

    amt_ma5 = np.full((s_cnt, t_cnt), np.nan, dtype=np.float64)
    amt_ma5[ok_5] = sum_amt_5[ok_5] / cnt_5[ok_5].astype(np.float64)
    log_amt_ma5 = np.full((s_cnt, t_cnt), np.nan, dtype=np.float64)
    log_amt_ma5[ok_5] = np.log(amt_ma5[ok_5])
    cs_ok5 = np.cumsum(ok_5.astype(np.int32), axis=1)
    del cnt_5, sus_5, sum_amt_5

    # Tensors for causal min/max of log_amt_ma5 (float64 for exact precision)
    lam_hi_t = torch.from_numpy(np.where(ok_5, log_amt_ma5, -np.inf)).unsqueeze(1)
    lam_neg_lo_t = torch.from_numpy(np.where(ok_5, -log_amt_ma5, -np.inf)).unsqueeze(1)

    # Causal daily return & daily log-amount change between consecutive valid days
    day_grid = np.broadcast_to(np.arange(t_cnt, dtype=np.int32), (s_cnt, t_cnt))
    last_valid_idx = np.maximum.accumulate(np.where(valid, day_grid, -1), axis=1)
    prev_valid_idx = np.full((s_cnt, t_cnt), -1, dtype=np.int32)
    prev_valid_idx[:, 1:] = last_valid_idx[:, :-1]
    row_idx = np.arange(s_cnt, dtype=np.int32)[:, None]

    safe_prev = np.maximum(prev_valid_idx, 0)
    prev_close = close[row_idx, safe_prev]
    prev_amt = amount[row_idx, safe_prev]
    ret_valid = (
        valid
        & (prev_valid_idx >= 0)
        & (prev_close > 0.0)
        & np.isfinite(prev_close)
        & (prev_amt > 0.0)
        & np.isfinite(prev_amt)
    )

    ret_arr = np.full((s_cnt, t_cnt), np.nan, dtype=np.float64)
    ret_arr[ret_valid] = close[ret_valid] / prev_close[ret_valid] - 1.0
    dlog_amt_arr = np.full((s_cnt, t_cnt), np.nan, dtype=np.float64)
    dlog_amt_arr[ret_valid] = np.log(amount[ret_valid]) - np.log(prev_amt[ret_valid])
    del last_valid_idx, prev_valid_idx, safe_prev, prev_close, prev_amt

    # Cumulative sums for up-volume share and price-volume correlation
    cs_rval = np.cumsum(ret_valid.astype(np.int32), axis=1)
    cs_amt_rvalid = np.cumsum(np.where(ret_valid, amount, 0.0), axis=1)
    cs_amt_up = np.cumsum(np.where(ret_valid & (ret_arr > 0.0), amount, 0.0), axis=1)

    r_zero = np.where(ret_valid, ret_arr, 0.0)
    da_zero = np.where(ret_valid, dlog_amt_arr, 0.0)
    cs_r = np.cumsum(r_zero, axis=1)
    cs_r2 = np.cumsum(r_zero * r_zero, axis=1)
    cs_da = np.cumsum(da_zero, axis=1)
    cs_da2 = np.cumsum(da_zero * da_zero, axis=1)
    cs_rda = np.cumsum(r_zero * da_zero, axis=1)
    del ret_arr, dlog_amt_arr, r_zero, da_zero, amt_zero

    feats: dict[str, np.ndarray] = {}
    for w in windows:
        min_d = int(math.ceil(MIN_VALID_FRAC * w - 1e-12))
        win_cnt = _window_sum(cs_val, w)
        win_sus = _window_sum(cs_sus, w)
        win_ok = valid & (win_cnt >= min_d) & (win_sus == 0)

        # 1. vol_pos_{w}: (log_amt_ma5 - min_w) / (max_w - min_w)
        cnt_ok5_w = _window_sum(cs_ok5, w)
        max_lam = (
            F.max_pool1d(F.pad(lam_hi_t, (w - 1, 0), value=-float("inf")), kernel_size=w, stride=1)
            .squeeze(1)
            .numpy()
        )
        min_lam = (
            -F.max_pool1d(F.pad(lam_neg_lo_t, (w - 1, 0), value=-float("inf")), kernel_size=w, stride=1)
            .squeeze(1)
            .numpy()
        )
        span_lam = max_lam - min_lam
        vol_pos = np.full((s_cnt, t_cnt), np.nan, dtype=np.float32)
        ok_vp = ok_5 & (cnt_ok5_w >= min_d) & (win_sus == 0) & np.isfinite(span_lam) & (span_lam > 1e-12)
        vol_pos[ok_vp] = ((log_amt_ma5[ok_vp] - min_lam[ok_vp]) / span_lam[ok_vp]).astype(np.float32)
        feats[f"vol_pos_{w}"] = vol_pos

        # 2. vol_ratio_{w}: amt_ma5 / amt_ma_w
        win_amt_sum = _window_sum(cs_amt, w)
        vol_ratio_f64 = np.full((s_cnt, t_cnt), np.nan, dtype=np.float64)
        ok_vr = ok_5 & win_ok & (win_amt_sum > 0.0) & np.isfinite(win_amt_sum)
        amt_ma_w = win_amt_sum[ok_vr] / win_cnt[ok_vr].astype(np.float64)
        vol_ratio_f64[ok_vr] = amt_ma5[ok_vr] / amt_ma_w
        feats[f"vol_ratio_{w}"] = vol_ratio_f64.astype(np.float32)

        # 3. vol_up_share_{w}: sum(amount on up days) / sum(amount) over ret_valid days in w
        rcnt = _window_sum(cs_rval, w)
        r_amt_sum = _window_sum(cs_amt_rvalid, w)
        up_amt_sum = _window_sum(cs_amt_up, w)
        vol_up = np.full((s_cnt, t_cnt), np.nan, dtype=np.float32)
        ok_up = valid & (rcnt >= min_d) & (win_sus == 0) & (r_amt_sum > 0.0)
        vol_up[ok_up] = np.clip(up_amt_sum[ok_up] / r_amt_sum[ok_up], 0.0, 1.0).astype(np.float32)
        feats[f"vol_up_share_{w}"] = vol_up

        # 4. vol_pv_corr_{w}: Pearson corr(ret, delta_log_amt) over ret_valid days in w
        sum_r = _window_sum(cs_r, w)
        sum_r2 = _window_sum(cs_r2, w)
        sum_da = _window_sum(cs_da, w)
        sum_da2 = _window_sum(cs_da2, w)
        sum_rda = _window_sum(cs_rda, w)

        vol_corr = np.full((s_cnt, t_cnt), np.nan, dtype=np.float32)
        ok_rc = valid & (rcnt >= min_d) & (rcnt >= 2) & (win_sus == 0)
        if np.any(ok_rc):
            n_ok = rcnt[ok_rc].astype(np.float64)
            s_r = sum_r[ok_rc]
            s_da = sum_da[ok_rc]
            ss_r = sum_r2[ok_rc] - (s_r * s_r) / n_ok
            ss_da = sum_da2[ok_rc] - (s_da * s_da) / n_ok
            sp_rda = sum_rda[ok_rc] - (s_r * s_da) / n_ok
            good_v = (ss_r > 1e-18) & (ss_da > 1e-18)
            corr_vals = np.full(len(n_ok), np.nan, dtype=np.float64)
            corr_vals[good_v] = np.clip(
                sp_rda[good_v] / np.sqrt(ss_r[good_v] * ss_da[good_v]), -1.0, 1.0
            )
            vol_corr[ok_rc] = corr_vals.astype(np.float32)
        feats[f"vol_pv_corr_{w}"] = vol_corr

        # 5. vol_vwap_dist_{w}: adj_close / VWAP_w - 1, VWAP_w = sum(amount) / sum(amount / adj_close)
        win_sh_sum = _window_sum(cs_shares, w)
        vwap_dist = np.full((s_cnt, t_cnt), np.nan, dtype=np.float32)
        ok_vw = win_ok & (win_amt_sum > 0.0) & (win_sh_sum > 0.0) & np.isfinite(win_amt_sum) & np.isfinite(win_sh_sum)
        vwap_w = win_amt_sum[ok_vw] / win_sh_sum[ok_vw]
        vwap_dist[ok_vw] = (close[ok_vw] / vwap_w - 1.0).astype(np.float32)
        feats[f"vol_vwap_dist_{w}"] = vwap_dist

        # 6. vol_pos_x_ratio_{w}: pos_range_{w} * vol_ratio_{w}
        pos_rng = pos_dense[f"pos_range_{w}"].astype(np.float64, copy=False)
        vol_pxr = np.full((s_cnt, t_cnt), np.nan, dtype=np.float32)
        ok_int = np.isfinite(pos_rng) & np.isfinite(vol_ratio_f64)
        vol_pxr[ok_int] = (pos_rng[ok_int] * vol_ratio_f64[ok_int]).astype(np.float32)
        feats[f"vol_pos_x_ratio_{w}"] = vol_pxr

    expected = volpos_names_for_windows(windows)
    assert list(feats.keys()) == expected
    return feats


def log_a0_vol_attempt(row: dict[str, Any]) -> None:
    record = {
        "trial_family": "l6_a0_vol",
        "scope": "l6_a0_vol",
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        "test_access": False,
        "holdout_access": False,
        "rss_gib": round(tree_rss_gib(), 3),
        **row,
    }
    with ATTEMPTS_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=str, allow_nan=True, ensure_ascii=False) + "\n")


def fit_a0_vol_lgbm(
    group: str,
    fold_year: int,
    xtr_base: np.ndarray,
    xv_base: np.ndarray,
    base_names: list[str],
    xtr_pos: np.ndarray,
    xv_pos: np.ndarray,
    pos_names: list[str],
    xtr_volpos: np.ndarray,
    xv_volpos: np.ndarray,
    volpos_names: list[str],
    y_train: np.ndarray,
    y_valid: np.ndarray,
    raw_valid: np.ndarray,
    day_valid: np.ndarray,
    ex_mask_valid: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run C0's exact 4-point LightGBM grid on `[base (median-imputed), POS (native NaN), VOLPOS (native NaN)]`."""
    disk_check()
    xtr_b = xtr_base.copy()
    xv_b = xv_base.copy()
    impute(xtr_b, xv_b, np.empty((0, xtr_b.shape[1]), dtype=np.float32))

    xtr = np.hstack([xtr_b, xtr_pos.astype(np.float32, copy=False), xtr_volpos.astype(np.float32, copy=False)])
    xv = np.hstack([xv_b, xv_pos.astype(np.float32, copy=False), xv_volpos.astype(np.float32, copy=False)])
    del xtr_b, xv_b
    gc.collect()

    n_base = len(base_names)
    n_pos = len(pos_names)
    n_volpos = len(volpos_names)
    pos_end = n_base + n_pos
    feat_names = list(base_names) + list(pos_names) + list(volpos_names)

    start_all = time.perf_counter()
    best: tuple[float, np.ndarray, dict[str, Any], int, dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]] | None = None
    trial_logs: list[dict[str, Any]] = []

    for params in GRID:
        t0 = time.perf_counter()
        base_log = dict(
            stage="l6_a0_vol",
            fold=fold_year,
            validation_year=fold_year - 1,
            group=group,
            target="hold_resid5",
            objective="regression",
            target_transform="rank",
            params=params,
            n_features=len(feat_names),
            train_rows=int(len(xtr)),
            valid_rows=int(len(xv)),
        )
        log_a0_vol_attempt({**base_log, "status": "started"})
        try:
            common = dict(
                **params,
                n_estimators=MAX_TREES,
                learning_rate=0.05,
                colsample_bytree=0.7,
                reg_lambda=10.0,
                verbosity=-1,
                n_jobs=LGBM_THREADS,
                random_state=SEED,
                device_type="cpu",
                deterministic=True,
                force_col_wise=True,
                objective="regression",
            )
            model = LGBMRegressor(**common)
            model.fit(
                xtr,
                y_train,
                eval_set=[(xv, y_valid)],
                eval_metric="l2",
                callbacks=[early_stopping(PATIENCE, first_metric_only=True, verbose=False), log_evaluation(0)],
            )
            pv = model.predict(xv).astype(np.float32)
            best_iter = int(model.best_iteration_)

            d_all = daily_ic(day_valid, pv, raw_valid)
            d_ex = daily_ic(day_valid[ex_mask_valid], pv[ex_mask_valid], raw_valid[ex_mask_valid])
            val_all = float(d_all["ic"].mean()) if len(d_all) else float("nan")
            val_ex = float(d_ex["ic"].mean()) if len(d_ex) else float("nan")
            score = val_all if np.isfinite(val_all) else -1.0
            secs = time.perf_counter() - t0

            gains = model.booster_.feature_importance(importance_type="gain", iteration=best_iter).astype(np.float64)
            total_gain = max(float(gains.sum()), 1e-12)
            pos_gain_share = float(gains[n_base:pos_end].sum() / total_gain)
            volpos_gain_share = float(gains[pos_end:].sum() / total_gain)
            extra_gain_share = float(gains[n_base:].sum() / total_gain)

            pos_imp = [
                dict(
                    feature=pos_names[j],
                    gain=float(gains[n_base + j]),
                    gain_share=float(gains[n_base + j] / total_gain),
                )
                for j in range(n_pos)
            ]
            volpos_imp = [
                dict(
                    feature=volpos_names[j],
                    gain=float(gains[pos_end + j]),
                    gain_share=float(gains[pos_end + j] / total_gain),
                )
                for j in range(n_volpos)
            ]

            t_rec = dict(
                params=params,
                validation_rankic_all=val_all,
                validation_rankic_ex=val_ex,
                best_iteration=best_iter,
                pos_gain_share=pos_gain_share,
                volpos_gain_share=volpos_gain_share,
                extra_gain_share=extra_gain_share,
                seconds=secs,
            )
            trial_logs.append(t_rec)
            log_a0_vol_attempt(
                {
                    **base_log,
                    "status": "completed",
                    "validation_rankic": val_all,
                    "validation_rankic_ex": val_ex,
                    "best_iteration": best_iter,
                    "pos_gain_share": pos_gain_share,
                    "volpos_gain_share": volpos_gain_share,
                    "extra_gain_share": extra_gain_share,
                    "seconds": secs,
                }
            )
            if best is None or score > best[0]:
                best = (
                    score,
                    pv,
                    params,
                    best_iter,
                    dict(
                        val_all=val_all,
                        val_ex=val_ex,
                        pos_gain_share=pos_gain_share,
                        volpos_gain_share=volpos_gain_share,
                        extra_gain_share=extra_gain_share,
                    ),
                    pos_imp,
                    volpos_imp,
                )
            del model
            gc.collect()
        except Exception:
            log_a0_vol_attempt(
                {**base_log, "status": "failed", "seconds": time.perf_counter() - t0, "error": traceback.format_exc()}
            )
            raise

    assert best is not None
    _, best_pred, best_params, best_iter, best_ics, best_pos_imp, best_volpos_imp = best
    total_secs = time.perf_counter() - start_all
    meta = dict(
        stage="l6_a0_vol",
        fold=fold_year,
        validation_year=fold_year - 1,
        group=group,
        n_features=len(feat_names),
        n_base_features=n_base,
        n_pos_features=n_pos,
        n_volpos_features=n_volpos,
        selected_params=best_params,
        best_iteration=best_iter,
        validation_rankic_all=best_ics["val_all"],
        validation_rankic_ex=best_ics["val_ex"],
        pos_gain_share=best_ics["pos_gain_share"],
        volpos_gain_share=best_ics["volpos_gain_share"],
        extra_gain_share=best_ics["extra_gain_share"],
        pos_importance=best_pos_imp,
        volpos_importance=best_volpos_imp,
        train_rows=int(len(xtr)),
        valid_rows=int(len(xv)),
        seconds=total_secs,
        trials=trial_logs,
    )
    log_a0_vol_attempt({**meta, "status": "selected"})
    print(
        f"[A0-VOL {group:<18s}] fold={fold_year} (val={fold_year-1}) P={len(feat_names):3d} "
        f"IC_all={best_ics['val_all']:.5f} IC_ex={best_ics['val_ex']:.5f} "
        f"pos_g={best_ics['pos_gain_share']*100:5.2f}% vol_g={best_ics['volpos_gain_share']*100:5.2f}% "
        f"trees={best_iter:3d} {total_secs:.1f}s RSS={tree_rss_gib():.2f}G",
        flush=True,
    )
    del xtr, xv
    gc.collect()
    return best_pred, meta


def _gather_dense(
    feat_dict: dict[str, np.ndarray],
    names: Sequence[str],
    sym_idx: np.ndarray,
    day_id: np.ndarray,
) -> np.ndarray:
    if not names:
        return np.empty((len(sym_idx), 0), dtype=np.float32)
    return np.column_stack([feat_dict[k][sym_idx, day_id] for k in names]).astype(np.float32)


def run_a0_vol() -> dict[str, Any]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    assert MAX_ALLOWED_DATE == dt.date(2024, 12, 31), f"Unexpected MAX_ALLOWED_DATE={MAX_ALLOWED_DATE}"
    panel = load_dense_panel(MAX_ALLOWED_DATE)
    assert panel.max_date <= dt.date(2024, 12, 31), f"Panel max_date violation: {panel.max_date}"

    pos_dense = compute_pos_features_dense(panel)
    volpos_dense = compute_volpos_features_dense(panel, pos_dense=pos_dense)
    peak_rss = tree_rss_gib()
    print(
        f"[A0-VOL] Loaded panel ({panel.n_symbols} syms x {panel.n_days} days, max_date={panel.max_date}), "
        f"15 POS + 18 VOLPOS features in {time.perf_counter()-t_start:.1f}s, RSS={peak_rss:.2f} GiB",
        flush=True,
    )

    pos_all_names = pos_feature_names()
    arm_specs: list[tuple[str, bool, list[str]]] = [
        # (group_name, use_full_l3_74, volpos_feature_names)
        ("C1_POS_VOLPOS", True, volpos_names_for_windows((60, 120, 250))),
        ("C1_POS_VOL_60", True, volpos_names_for_windows((60,))),
        ("C1_POS_VOL_120", True, volpos_names_for_windows((120,))),
        ("C1_POS_VOL_250", True, volpos_names_for_windows((250,))),
        ("C1_POS_VOL_120_250", True, volpos_names_for_windows((120, 250))),
        ("D1_VOLPOS", False, volpos_names_for_windows((60, 120, 250))),
    ]

    fold_metas: dict[str, list[dict[str, Any]]] = {name: [] for name, _, _ in arm_specs}
    volpos_nan_rates: dict[str, dict[str, float]] = {}

    for fold_year in FOLDS:
        rss = tree_rss_gib()
        peak_rss = max(peak_rss, rss)
        if rss > MAX_RSS_GIB:
            raise MemoryError(f"RSS {rss:.2f} GiB exceeded {MAX_RSS_GIB} GiB")

        pending = [
            spec
            for spec in arm_specs
            if not (
                (PRED_DIR / f"fold{fold_year}_{spec[0]}.parquet").exists()
                and (PRED_DIR / f"fold{fold_year}_{spec[0]}.json").exists()
            )
        ]
        if not pending:
            for name, _, _ in arm_specs:
                meta = json.loads((PRED_DIR / f"fold{fold_year}_{name}.json").read_text(encoding="utf-8"))
                fold_metas[name].append(meta)
            print(f"[A0-VOL] Reusing all existing predictions for fold {fold_year}", flush=True)
            continue

        split = build_fold_split(fold_year, panel)
        xtr_l3_74, xv_l3_74 = _extract_c0_l3_matrices(fold_year, split.tr_row_pos, split.va_row_pos, split.n_total_rows)
        xtr_l3_47 = xtr_l3_74[:, DAILY_L3_INDICES].copy()
        xv_l3_47 = xv_l3_74[:, DAILY_L3_INDICES].copy()

        xtr_pos = _gather_dense(pos_dense, pos_all_names, split.tr_sym_idx, split.tr_day_id)
        xv_pos = _gather_dense(pos_dense, pos_all_names, split.va_sym_idx, split.va_day_id)

        # Record VOLPOS NaN rates once per fold
        vp_tr = _gather_dense(volpos_dense, VOLPOS_ALL_NAMES, split.tr_sym_idx, split.tr_day_id)
        vp_va = _gather_dense(volpos_dense, VOLPOS_ALL_NAMES, split.va_sym_idx, split.va_day_id)
        volpos_nan_rates[str(fold_year)] = {
            **{f"tr_{k}": float(np.isnan(vp_tr[:, j]).mean()) for j, k in enumerate(VOLPOS_ALL_NAMES)},
            **{f"va_{k}": float(np.isnan(vp_va[:, j]).mean()) for j, k in enumerate(VOLPOS_ALL_NAMES)},
        }
        del vp_tr, vp_va

        for name, use_full_l3, vp_names in arm_specs:
            pred_file = PRED_DIR / f"fold{fold_year}_{name}.parquet"
            meta_file = PRED_DIR / f"fold{fold_year}_{name}.json"
            if pred_file.exists() and meta_file.exists():
                fold_metas[name].append(json.loads(meta_file.read_text(encoding="utf-8")))
                continue

            rss = tree_rss_gib()
            peak_rss = max(peak_rss, rss)
            if rss > MAX_RSS_GIB:
                raise MemoryError(f"RSS {rss:.2f} GiB exceeded {MAX_RSS_GIB} GiB")

            if use_full_l3:
                xtr_b, xv_b, b_names = xtr_l3_74, xv_l3_74, list(BASE_74)
            else:
                xtr_b, xv_b, b_names = xtr_l3_47, xv_l3_47, list(DAILY_L3_47)

            xtr_vp = _gather_dense(volpos_dense, vp_names, split.tr_sym_idx, split.tr_day_id)
            xv_vp = _gather_dense(volpos_dense, vp_names, split.va_sym_idx, split.va_day_id)

            preds, meta = fit_a0_vol_lgbm(
                group=name,
                fold_year=fold_year,
                xtr_base=xtr_b,
                xv_base=xv_b,
                base_names=b_names,
                xtr_pos=xtr_pos,
                xv_pos=xv_pos,
                pos_names=pos_all_names,
                xtr_volpos=xtr_vp,
                xv_volpos=xv_vp,
                volpos_names=vp_names,
                y_train=split.tr_rank_y,
                y_valid=split.va_rank_y,
                raw_valid=split.va_raw_y.astype(np.float64),
                day_valid=split.va_day_id,
                ex_mask_valid=split.va_ex_mask,
            )
            peak_rss = max(peak_rss, tree_rss_gib())
            split.va_keys.with_columns(pl.Series("prediction", preds, dtype=pl.Float32)).write_parquet(
                pred_file, compression="zstd"
            )
            meta_file.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            fold_metas[name].append(meta)
            del xtr_vp, xv_vp, preds
            gc.collect()

        del split, xtr_l3_74, xv_l3_74, xtr_l3_47, xv_l3_47, xtr_pos, xv_pos
        gc.collect()

    # Evaluate all 10 groups (4 reused references + 6 new VOLPOS arms) across 672 pooled days
    group_sources: list[tuple[str, Path, str]] = [
        ("C0", E0_PRED_DIR, "C0"),
        ("C1_POS", IMG_PRED_DIR, "POS"),
        ("C1_POS_VOLPOS", PRED_DIR, "C1_POS_VOLPOS"),
        ("C1_POS_VOL_60", PRED_DIR, "C1_POS_VOL_60"),
        ("C1_POS_VOL_120", PRED_DIR, "C1_POS_VOL_120"),
        ("C1_POS_VOL_250", PRED_DIR, "C1_POS_VOL_250"),
        ("C1_POS_VOL_120_250", PRED_DIR, "C1_POS_VOL_120_250"),
        ("D0_DAILY_L3", A0_PRED_DIR, "D0_DAILY_L3"),
        ("D1", A0_PRED_DIR, "D1"),
        ("D1_VOLPOS", PRED_DIR, "D1_VOLPOS"),
    ]

    daily_ics: dict[tuple[str, str], pl.DataFrame] = {}
    by_fold: dict[tuple[str, str, int], dict[str, Any]] = {}
    for grp, src_dir, suffix in group_sources:
        for measure in MEASURES:
            parts: list[pl.DataFrame] = []
            for fold_year in FOLDS:
                ref = pl.read_parquet(E0_PRED_DIR / f"fold{fold_year}_valid_ref.parquet")
                pred = pl.read_parquet(src_dir / f"fold{fold_year}_{suffix}.parquet")
                assert ref["symbol"].equals(pred["symbol"]) and ref["date"].equals(pred["date"]), (
                    f"Key mismatch for {grp} fold {fold_year}"
                )
                z = ref.with_columns(pred["prediction"])
                if measure == "ex_open_limit":
                    z = z.filter(pl.col("ex_open_limit"))
                di = daily_ic(z["day_id"].to_numpy(), z["prediction"].to_numpy(), z["truth"].to_numpy())
                dmap = z.select("day_id", "date").unique()
                di = (
                    di.join(dmap, left_on="day", right_on="day_id", how="left")
                    .with_columns(pl.lit(fold_year).alias("fold"), pl.lit(fold_year - 1).alias("val_year"))
                    .sort("day")
                )
                parts.append(di)
                by_fold[(grp, measure, fold_year)] = hac_stats(di["ic"].to_numpy(), lags=DEFAULT_LAGS)
            pooled = pl.concat(parts, how="vertical").sort("day")
            assert pooled["day"].n_unique() == len(pooled) == 672
            daily_ics[(grp, measure)] = pooled

    group_stats: dict[str, Any] = {}
    for grp, _, _ in group_sources:
        group_stats[grp] = {}
        for measure in MEASURES:
            st = hac_stats(daily_ics[(grp, measure)]["ic"].to_numpy(), lags=DEFAULT_LAGS)
            group_stats[grp][measure] = {
                **st,
                "by_fold": {str(f): by_fold[(grp, measure, f)] for f in FOLDS},
            }

    def _compare(a: str, b: str, label: str, measure: str) -> dict[str, Any]:
        cmp = paired_comparison(
            daily_ics[(a, measure)],
            daily_ics[(b, measure)],
            key_col="day",
            lags=DEFAULT_LAGS,
            eq_bound=DEFAULT_EQ_BOUND,
        )
        bf_delta = {}
        for fold_year in FOLDS:
            da = daily_ics[(a, measure)].filter(pl.col("fold") == fold_year)
            db = daily_ics[(b, measure)].filter(pl.col("fold") == fold_year)
            bf_delta[str(fold_year)] = paired_comparison(
                da, db, key_col="day", lags=DEFAULT_LAGS, eq_bound=DEFAULT_EQ_BOUND
            )
        return dict(comparison=label, a=a, b=b, measure=measure, **cmp, by_fold=bf_delta)

    # 1. Primary confirmatory Holm family (m = 2): (C1_POS + VOLPOS) - C1_POS on ex_open_limit & all
    primary_comparisons: list[dict[str, Any]] = [
        _compare("C1_POS_VOLPOS", "C1_POS", "(C1_POS + VOLPOS) - C1_POS", m) for m in MEASURES
    ]
    holm_ps = holm_adjust([r["p_two_sided"] for r in primary_comparisons])
    for r, hp in zip(primary_comparisons, holm_ps):
        r["holm_p"] = hp
        r["tost_conclusion"] = tost_conclusion(r["delta"], hp, r["tost_p"], alpha=0.05, eq_bound=DEFAULT_EQ_BOUND)

    # 2. Descriptive comparisons (unadjusted p_two_sided, outside primary Holm family)
    descriptive_pairs: list[tuple[str, str, str]] = [
        ("C1_POS_VOL_60", "C1_POS", "(C1_POS + VOLPOS{60}) - C1_POS"),
        ("C1_POS_VOL_120", "C1_POS", "(C1_POS + VOLPOS{120}) - C1_POS"),
        ("C1_POS_VOL_250", "C1_POS", "(C1_POS + VOLPOS{250}) - C1_POS"),
        ("C1_POS_VOL_120_250", "C1_POS", "(C1_POS + VOLPOS{120,250}) - C1_POS"),
        ("C1_POS_VOLPOS", "C1_POS_VOL_60", "(C1_POS + VOLPOS{60,120,250}) - (C1_POS + VOLPOS{60})"),
        ("C1_POS_VOLPOS", "C0", "(C1_POS + VOLPOS) - C0"),
        ("D1_VOLPOS", "D1", "(D1 + VOLPOS) - D1"),
        ("D1_VOLPOS", "D0_DAILY_L3", "(D1 + VOLPOS) - D0_DAILY_L3"),
        ("D1_VOLPOS", "C0", "(D1 + VOLPOS) - C0"),
        ("D1_VOLPOS", "C1_POS", "(D1 + VOLPOS) - C1_POS"),
        ("D1_VOLPOS", "C1_POS_VOLPOS", "(D1 + VOLPOS) - (C1_POS + VOLPOS) (minute gap)"),
    ]
    descriptive_comparisons: list[dict[str, Any]] = []
    for a, b, label in descriptive_pairs:
        for m in MEASURES:
            r = _compare(a, b, label, m)
            r["tost_conclusion_unadj"] = tost_conclusion(
                r["delta"], r["p_two_sided"], r["tost_p"], alpha=0.05, eq_bound=DEFAULT_EQ_BOUND
            )
            descriptive_comparisons.append(r)

    summary = dict(
        stage="L6 Step 2b — A0-VOL (Long-Window Price-Volume VOLPOS Ablation)",
        prereg="l6/a0_vol/A0VOL_PREREG.md",
        folds=list(FOLDS),
        validation_years=[f - 1 for f in FOLDS],
        holm_family_size=len(primary_comparisons),
        eq_bound=DEFAULT_EQ_BOUND,
        hac_lags=DEFAULT_LAGS,
        volpos_windows=list(VOLPOS_WINDOWS),
        volpos_types=list(VOLPOS_TYPES),
        volpos_features=list(VOLPOS_ALL_NAMES),
        volpos_nan_rates=volpos_nan_rates,
        group_stats=group_stats,
        primary_comparisons=primary_comparisons,
        descriptive_comparisons=descriptive_comparisons,
        fold_metas=fold_metas,
        elapsed_seconds=time.perf_counter() - t_start,
        peak_rss_gib=max(peak_rss, tree_rss_gib()),
    )
    (RESULTS_DIR / "a0_vol_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    s = run_a0_vol()
    print("\n=== A0-VOL PRIMARY HOLM FAMILY (m = 2) ===")
    for r in s["primary_comparisons"]:
        print(
            f"{r['measure']:<14s}: delta={r['delta']:+.5f} se={r['se']:.5f} "
            f"t={r['hac_t']:+.3f} p={r['p_two_sided']:.4f} holm_p={r['holm_p']:.4f} "
            f"tost_p={r['tost_p']:.4f} CI90=[{r['ci90_lo']:+.5f},{r['ci90_hi']:+.5f}] -> {r['tost_conclusion']}"
        )
    print("\n=== A0-VOL GROUP SUMMARY (ex_open_limit) ===")
    for grp, gdata in s["group_stats"].items():
        st = gdata["ex_open_limit"]
        print(f"{grp:<20s}: mean={st['mean']:.5f} se={st['se']:.5f} t={st['t']:+.2f}")
