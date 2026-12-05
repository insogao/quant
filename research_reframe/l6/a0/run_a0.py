r"""L6 Step 2 (A0): CPU-only POS window ablation, literature long-window features, and D1 baseline.

Follows `D:\quant\research_reframe\l6\a0\A0_PREREG.md` verbatim:
- Primary confirmatory Holm family (m = 2):
    `(C0 + POS{5,20,60,120,250}) - (C0 + POS{5,20,60})` on `ex_open_limit` and `all`.
- Descriptive arms:
    - POS window splits: `C0_POS_5_20`, `C0_POS_60`, `C0_POS_5_20_60`, `C0_POS_120_250`
    - Literature long-window features: `C0_LIT`, `C1_POS_LIT`
    - Daily-only L3 baselines: `D0_DAILY_L3` (47 daily L3), `D1` (47 daily L3 + 15 POS)
- Reuses exact `l5/img/stage_a_pos.py` machinery, hyperparameters, splits, and evaluation.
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
from numpy.lib.stride_tricks import sliding_window_view

from ...dataset import OUT, SCALES, disk_check
from ...ranking_v2 import SEED, daily_ic, impute
from ...l5.e0.features import BASE_74
from ...l5.e0.runner import GRID, MAX_TREES, PATIENCE
from ...l5.e0.stats import DEFAULT_EQ_BOUND, DEFAULT_LAGS, hac_stats, holm_adjust, paired_comparison, tost_conclusion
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
    POS_WINDOWS,
    _extract_c0_l3_matrices,
    compute_pos_features_dense,
    pos_feature_names,
)
from ...l5.probe.data import tree_rss_gib

A0_DIR = OUT / "l6" / "a0"
RESULTS_DIR = A0_DIR / "results"
PRED_DIR = RESULTS_DIR / "predictions"

# Daily-computable L3 features (47 of 74), audited from dataset.py lines 19-39 & 64-97.
DAILY_CLASSIC_11: tuple[str, ...] = (
    "ret1",
    "ret5",
    "ret20",
    "vol5",
    "vol20",
    "range",
    "intraday",
    "overnight",
    "amount_ratio",
    "volume_ratio",
    "close_location",
)
MINUTE_CLASSIC_9: tuple[str, ...] = (
    "open30",
    "close30",
    "morning",
    "afternoon",
    "min_skew",
    "down_share",
    "pv_corr",
    "open_volume_share",
    "close_volume_share",
)
DAILY_FILTERS_36: tuple[str, ...] = tuple(
    f"{s}_{kind}{k}" for s in ("ret1", "log_amount") for k in SCALES for kind in ("ema", "diff", "z")
)
MINUTE_FILTERS_18: tuple[str, ...] = tuple(
    f"rv_{kind}{k}" for k in SCALES for kind in ("ema", "diff", "z")
)
DAILY_L3_47: tuple[str, ...] = DAILY_CLASSIC_11 + DAILY_FILTERS_36
MINUTE_L3_27: tuple[str, ...] = MINUTE_CLASSIC_9 + MINUTE_FILTERS_18
DAILY_L3_INDICES: tuple[int, ...] = tuple(BASE_74.index(c) for c in DAILY_L3_47)

assert len(DAILY_L3_47) == 47
assert len(MINUTE_L3_27) == 27
assert set(DAILY_L3_47) | set(MINUTE_L3_27) == set(BASE_74)
assert set(DAILY_L3_47).isdisjoint(set(MINUTE_L3_27))

LIT_LONG_NAMES: tuple[str, ...] = (
    "mom_12_1",
    "mom_6_1",
    "dist_52w_high",
    "dist_52w_low",
    "days_since_52w_high",
    "max1_21",
    "max5_21",
    "min1_21",
    "vol_60",
    "vol_120",
    "vol_250",
    "amihud_60",
    "amihud_250",
)
# Exclude dist_52w_high when stacking on C1_POS (identical to pos_high_250)
LIT_LONG_EXTRA_NAMES: tuple[str, ...] = tuple(c for c in LIT_LONG_NAMES if c != "dist_52w_high")


def pos_names_for_windows(windows: Sequence[int]) -> list[str]:
    names: list[str] = []
    for w in windows:
        names.extend([f"pos_range_{w}", f"pos_high_{w}", f"pos_ma_{w}"])
    return names


def compute_lit_long_features_dense(
    panel: DensePanel,
    pos_dense: dict[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    """Compute the 13 strictly causal daily literature long-window features on `DensePanel`.

    Rules (matching A0_PREREG.md §4.2):
    - Strictly causal (`<= t`), no interpolation, native NaN when invalid.
    - Requires `valid[s, t]`, `>= ceil(0.80 * span_len)` valid days in the target sub-window,
      and zero `suspect_action` days over the full lookback span.
    """
    s_cnt, t_cnt = panel.n_symbols, panel.n_days
    valid = panel.valid
    suspect = panel.suspect
    close = panel.adj_close.astype(np.float64, copy=False)
    amount = panel.amount.astype(np.float64, copy=False)

    cs_val = np.cumsum(valid.astype(np.int32), axis=1)
    cs_sus = np.cumsum(suspect.astype(np.int32), axis=1)

    # 1. Last valid index <= t, and next valid index >= t (used strictly within [t-L, t-21] < t)
    day_grid = np.broadcast_to(np.arange(t_cnt, dtype=np.int32), (s_cnt, t_cnt))
    last_valid_idx = np.maximum.accumulate(np.where(valid, day_grid, -1), axis=1)
    next_valid_idx = np.minimum.accumulate(
        np.where(valid[:, ::-1], day_grid[:, ::-1], t_cnt), axis=1
    )[:, ::-1]

    # Causal daily adjusted return between consecutive valid days: r[s, t] = close[s, t] / close[s, prev_valid] - 1
    prev_valid_idx = np.full((s_cnt, t_cnt), -1, dtype=np.int32)
    prev_valid_idx[:, 1:] = last_valid_idx[:, :-1]
    row_idx = np.arange(s_cnt, dtype=np.int32)[:, None]

    ret_valid = valid & (prev_valid_idx >= 0)
    safe_prev = np.maximum(prev_valid_idx, 0)
    prev_close = close[row_idx, safe_prev]
    ret_valid &= (prev_close > 0.0) & np.isfinite(close) & np.isfinite(prev_close)
    ret_arr = np.full((s_cnt, t_cnt), np.nan, dtype=np.float64)
    ret_arr[ret_valid] = close[ret_valid] / prev_close[ret_valid] - 1.0

    cs_rval = np.cumsum(ret_valid.astype(np.int32), axis=1)
    r_zero = np.where(ret_valid, ret_arr, 0.0)
    cs_r = np.cumsum(r_zero, axis=1)
    cs_r2 = np.cumsum(r_zero * r_zero, axis=1)

    def _window_sum(cs: np.ndarray, w: int) -> np.ndarray:
        out = cs.copy()
        if w < t_cnt:
            out[:, w:] = cs[:, w:] - cs[:, :-w]
        return out

    feats: dict[str, np.ndarray] = {}

    # 2. Jegadeesh & Titman (1993) 12-1 and 6-1 momentum (skipping most recent 21 trading days)
    for feat_name, start_lag, skip_lag in (("mom_12_1", 251, 21), ("mom_6_1", 125, 21)):
        span_len = start_lag - skip_lag + 1
        min_days = int(math.ceil(MIN_VALID_FRAC * span_len - 1e-12))
        out = np.full((s_cnt, t_cnt), np.nan, dtype=np.float32)

        t_arr = np.arange(t_cnt, dtype=np.int32)
        end_t = t_arr - skip_lag
        start_t = np.maximum(0, t_arr - start_lag)
        ok_t = end_t >= 0
        if np.any(ok_t):
            t_idx = t_arr[ok_t]
            et = end_t[ok_t]
            st = start_t[ok_t]

            u_end = last_valid_idx[:, et]          # [S, K]
            u_start = next_valid_idx[:, st]        # [S, K]

            # Valid days in [st, et]
            cnt_end = cs_val[:, et]
            cnt_before = np.where(st > 0, cs_val[:, np.maximum(st - 1, 0)], 0)
            sub_cnt = cnt_end - cnt_before

            # Zero suspect days in [st, t]
            sus_t = cs_sus[:, t_idx]
            sus_before = np.where(st > 0, cs_sus[:, np.maximum(st - 1, 0)], 0)
            full_sus = sus_t - sus_before

            ok = (
                valid[:, t_idx]
                & (sub_cnt >= min_days)
                & (full_sus == 0)
                & (u_start >= st[None, :])
                & (u_end <= et[None, :])
                & (u_start < u_end)
            )
            if np.any(ok):
                s_ok, k_ok = np.nonzero(ok)
                c_start = close[s_ok, u_start[s_ok, k_ok]]
                c_end = close[s_ok, u_end[s_ok, k_ok]]
                good = (c_start > 0.0) & np.isfinite(c_start) & np.isfinite(c_end)
                out[s_ok[good], t_idx[k_ok[good]]] = (c_end[good] / c_start[good] - 1.0).astype(np.float32)
        feats[feat_name] = out

    # 3. 52-week high/low distance (George & Hwang 2004) + recency of 52-week high
    w250 = 250
    min_250 = int(math.ceil(MIN_VALID_FRAC * w250 - 1e-12))
    win_cnt_250 = _window_sum(cs_val, w250)
    win_sus_250 = _window_sum(cs_sus, w250)
    win_ok_250 = valid & (win_cnt_250 >= min_250) & (win_sus_250 == 0)

    if pos_dense is not None and "pos_high_250" in pos_dense:
        feats["dist_52w_high"] = pos_dense["pos_high_250"].copy()
    else:
        hi_arr = np.where(valid, panel.adj_high, -np.inf).astype(np.float32)
        hi_t = torch.from_numpy(hi_arr).unsqueeze(1)
        max_h_250 = F.max_pool1d(F.pad(hi_t, (w250 - 1, 0), value=-float("inf")), kernel_size=w250, stride=1).squeeze(1).numpy()
        d52h = np.full((s_cnt, t_cnt), np.nan, dtype=np.float32)
        ok_h = win_ok_250 & np.isfinite(max_h_250) & (max_h_250 > 0.0)
        d52h[ok_h] = (panel.adj_close[ok_h] / max_h_250[ok_h] - 1.0).astype(np.float32)
        feats["dist_52w_high"] = d52h

    neg_lo_arr = np.where(valid, -panel.adj_low, -np.inf).astype(np.float32)
    neg_lo_t = torch.from_numpy(neg_lo_arr).unsqueeze(1)
    min_l_250 = (-F.max_pool1d(F.pad(neg_lo_t, (w250 - 1, 0), value=-float("inf")), kernel_size=w250, stride=1).squeeze(1)).numpy()
    d52l = np.full((s_cnt, t_cnt), np.nan, dtype=np.float32)
    ok_l = win_ok_250 & np.isfinite(min_l_250) & (min_l_250 > 0.0)
    d52l[ok_l] = (panel.adj_close[ok_l] / min_l_250[ok_l] - 1.0).astype(np.float32)
    feats["dist_52w_low"] = d52l

    # days_since_52w_high: chunked sliding_window_view for exact most-recent tie-breaking with low RAM
    hi_for_arg = np.where(valid, panel.adj_high, -np.inf).astype(np.float32)
    dsh = np.full((s_cnt, t_cnt), np.nan, dtype=np.float32)
    chunk_s = 128
    for s0 in range(0, s_cnt, chunk_s):
        s1 = min(s_cnt, s0 + chunk_s)
        pad = np.pad(hi_for_arg[s0:s1], ((0, 0), (w250 - 1, 0)), mode="constant", constant_values=-np.inf)
        win = sliding_window_view(pad, window_shape=w250, axis=1)  # [C, T, 250]
        # Reverse last axis so argmax returns days since MOST RECENT high (0 = today, 249 = 249d ago)
        age = np.argmax(win[:, :, ::-1], axis=-1).astype(np.float32) / float(w250)
        ok_c = win_ok_250[s0:s1]
        dsh[s0:s1][ok_c] = age[ok_c]
    feats["days_since_52w_high"] = dsh

    # 4. Bali, Cakici & Whitelaw (2011) MAX(1), MAX(5), MIN(1) over 21 trading days
    w21 = 21
    min_21 = int(math.ceil(MIN_VALID_FRAC * w21 - 1e-12))  # 17
    rcnt_21 = _window_sum(cs_rval, w21)
    wsus_21 = _window_sum(cs_sus, w21)
    win_ok_21 = valid & (rcnt_21 >= min_21) & (wsus_21 == 0)

    max1_21 = np.full((s_cnt, t_cnt), np.nan, dtype=np.float32)
    max5_21 = np.full((s_cnt, t_cnt), np.nan, dtype=np.float32)
    min1_21 = np.full((s_cnt, t_cnt), np.nan, dtype=np.float32)
    ret_f32 = ret_arr.astype(np.float32)
    for s0 in range(0, s_cnt, 256):
        s1 = min(s_cnt, s0 + 256)
        pad = np.pad(ret_f32[s0:s1], ((0, 0), (w21 - 1, 0)), mode="constant", constant_values=np.nan)
        win = sliding_window_view(pad, window_shape=w21, axis=1)  # [C, T, 21]
        win_hi = np.where(np.isfinite(win), win, -np.inf)
        win_lo = np.where(np.isfinite(win), win, np.inf)
        ok_c = win_ok_21[s0:s1]
        if np.any(ok_c):
            m1 = np.max(win_hi, axis=-1)
            part = np.partition(win_hi, w21 - 5, axis=-1)[..., -5:]
            m5 = np.mean(part, axis=-1)
            mn1 = np.min(win_lo, axis=-1)
            max1_21[s0:s1][ok_c] = m1[ok_c].astype(np.float32)
            max5_21[s0:s1][ok_c] = m5[ok_c].astype(np.float32)
            min1_21[s0:s1][ok_c] = mn1[ok_c].astype(np.float32)
    feats["max1_21"] = max1_21
    feats["max5_21"] = max5_21
    feats["min1_21"] = min1_21

    # 5. Long-window daily return volatility: vol_60, vol_120, vol_250 (sample std, ddof=1)
    for w in (60, 120, 250):
        min_d = int(math.ceil(MIN_VALID_FRAC * w - 1e-12))
        rcnt = _window_sum(cs_rval, w)
        wsus = _window_sum(cs_sus, w)
        sum_r = _window_sum(cs_r, w)
        sum_r2 = _window_sum(cs_r2, w)
        ok = valid & (rcnt >= min_d) & (rcnt >= 2) & (wsus == 0)
        vol = np.full((s_cnt, t_cnt), np.nan, dtype=np.float32)
        n_ok = rcnt[ok].astype(np.float64)
        var = (sum_r2[ok] - (sum_r[ok] * sum_r[ok]) / n_ok) / (n_ok - 1.0)
        vol[ok] = np.sqrt(np.maximum(var, 0.0)).astype(np.float32)
        feats[f"vol_{w}"] = vol

    # 6. Amihud (2002) illiquidity ratio over 60d and 250d: log1p(mean(|r| / (amount / 1e6)))
    am_valid = ret_valid & (amount > 0.0) & np.isfinite(amount)
    illiq = np.where(am_valid, np.abs(ret_arr) / np.where(am_valid, amount / 1e6, 1.0), 0.0)
    cs_am_cnt = np.cumsum(am_valid.astype(np.int32), axis=1)
    cs_illiq = np.cumsum(illiq, axis=1)
    for w in (60, 250):
        min_d = int(math.ceil(MIN_VALID_FRAC * w - 1e-12))
        acnt = _window_sum(cs_am_cnt, w)
        asum = _window_sum(cs_illiq, w)
        wsus = _window_sum(cs_sus, w)
        ok = valid & (acnt >= min_d) & (wsus == 0)
        am = np.full((s_cnt, t_cnt), np.nan, dtype=np.float32)
        am[ok] = np.log1p(asum[ok] / acnt[ok].astype(np.float64)).astype(np.float32)
        feats[f"amihud_{w}"] = am

    assert list(feats.keys()) == list(LIT_LONG_NAMES)
    return feats


def log_a0_attempt(row: dict[str, Any]) -> None:
    record = {
        "trial_family": "l6_a0",
        "scope": "l6_a0",
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        "test_access": False,
        "holdout_access": False,
        "rss_gib": round(tree_rss_gib(), 3),
        **row,
    }
    with ATTEMPTS_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=str, allow_nan=True, ensure_ascii=False) + "\n")


def fit_a0_lgbm(
    group: str,
    fold_year: int,
    xtr_base: np.ndarray,
    xv_base: np.ndarray,
    base_names: list[str],
    xtr_extra: np.ndarray | None,
    xv_extra: np.ndarray | None,
    extra_names: list[str],
    y_train: np.ndarray,
    y_valid: np.ndarray,
    raw_valid: np.ndarray,
    day_valid: np.ndarray,
    ex_mask_valid: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run C0's exact 4-point LightGBM grid on `[base (median-imputed), extra (native NaN)]`."""
    disk_check()
    xtr_b = xtr_base.copy()
    xv_b = xv_base.copy()
    impute(xtr_b, xv_b, np.empty((0, xtr_b.shape[1]), dtype=np.float32))

    if xtr_extra is not None and xtr_extra.shape[1] > 0:
        assert xv_extra is not None
        xtr = np.hstack([xtr_b, xtr_extra.astype(np.float32, copy=False)])
        xv = np.hstack([xv_b, xv_extra.astype(np.float32, copy=False)])
    else:
        xtr = xtr_b
        xv = xv_b
    del xtr_b, xv_b
    gc.collect()

    n_base = len(base_names)
    feat_names = list(base_names) + list(extra_names)
    start_all = time.perf_counter()
    best: tuple[float, np.ndarray, dict[str, Any], int, dict[str, Any], list[dict[str, Any]]] | None = None
    trial_logs: list[dict[str, Any]] = []

    for params in GRID:
        t0 = time.perf_counter()
        base_log = dict(
            stage="l6_a0",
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
        log_a0_attempt({**base_log, "status": "started"})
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
            total_gain = float(gains.sum())
            extra_gain_share = float(gains[n_base:].sum() / max(total_gain, 1e-12)) if extra_names else 0.0
            extra_imp = [
                dict(
                    feature=extra_names[j],
                    gain=float(gains[n_base + j]),
                    gain_share=float(gains[n_base + j] / max(total_gain, 1e-12)),
                )
                for j in range(len(extra_names))
            ]

            t_rec = dict(
                params=params,
                validation_rankic_all=val_all,
                validation_rankic_ex=val_ex,
                best_iteration=best_iter,
                extra_gain_share=extra_gain_share,
                seconds=secs,
            )
            trial_logs.append(t_rec)
            log_a0_attempt(
                {
                    **base_log,
                    "status": "completed",
                    "validation_rankic": val_all,
                    "validation_rankic_ex": val_ex,
                    "best_iteration": best_iter,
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
                    dict(val_all=val_all, val_ex=val_ex, extra_gain_share=extra_gain_share),
                    extra_imp,
                )
            del model
            gc.collect()
        except Exception:
            log_a0_attempt({**base_log, "status": "failed", "seconds": time.perf_counter() - t0, "error": traceback.format_exc()})
            raise

    assert best is not None
    _, best_pred, best_params, best_iter, best_ics, best_extra_imp = best
    total_secs = time.perf_counter() - start_all
    meta = dict(
        stage="l6_a0",
        fold=fold_year,
        validation_year=fold_year - 1,
        group=group,
        n_features=len(feat_names),
        n_base_features=n_base,
        n_extra_features=len(extra_names),
        selected_params=best_params,
        best_iteration=best_iter,
        validation_rankic_all=best_ics["val_all"],
        validation_rankic_ex=best_ics["val_ex"],
        extra_gain_share=best_ics["extra_gain_share"],
        extra_importance=best_extra_imp,
        train_rows=int(len(xtr)),
        valid_rows=int(len(xv)),
        seconds=total_secs,
        trials=trial_logs,
    )
    log_a0_attempt({**meta, "status": "selected"})
    print(
        f"[A0 {group:<15s}] fold={fold_year} (val={fold_year-1}) P={len(feat_names):3d} "
        f"IC_all={best_ics['val_all']:.5f} IC_ex={best_ics['val_ex']:.5f} "
        f"extra_gain={best_ics['extra_gain_share']*100:5.2f}% trees={best_iter:3d} "
        f"{total_secs:.1f}s RSS={tree_rss_gib():.2f}G",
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


def run_a0() -> dict[str, Any]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    panel = load_dense_panel(MAX_ALLOWED_DATE)
    pos_dense = compute_pos_features_dense(panel)
    lit_dense = compute_lit_long_features_dense(panel, pos_dense=pos_dense)
    all_extra_dense: dict[str, np.ndarray] = {**pos_dense, **lit_dense}
    print(
        f"[A0] Loaded panel ({panel.n_symbols} syms x {panel.n_days} days), "
        f"15 POS + 13 LIT_LONG features in {time.perf_counter()-t_start:.1f}s, "
        f"RSS={tree_rss_gib():.2f} GiB",
        flush=True,
    )

    # Arm specifications to train in A0 (C0 and C1_POS are reused from prior frozen predictions)
    pos_all_names = pos_feature_names()
    arm_specs: list[tuple[str, bool, list[str]]] = [
        # (group_name, use_full_l3_74, extra_feature_names)
        ("C0_POS_5_20", True, pos_names_for_windows((5, 20))),
        ("C0_POS_60", True, pos_names_for_windows((60,))),
        ("C0_POS_5_20_60", True, pos_names_for_windows((5, 20, 60))),
        ("C0_POS_120_250", True, pos_names_for_windows((120, 250))),
        ("C0_LIT", True, list(LIT_LONG_NAMES)),
        ("C1_POS_LIT", True, pos_all_names + list(LIT_LONG_EXTRA_NAMES)),
        ("D0_DAILY_L3", False, []),
        ("D1", False, pos_all_names),
    ]

    fold_metas: dict[str, list[dict[str, Any]]] = {name: [] for name, _, _ in arm_specs}
    extra_nan_rates: dict[str, dict[str, float]] = {}

    for fold_year in FOLDS:
        rss = tree_rss_gib()
        if rss > MAX_RSS_GIB:
            raise MemoryError(f"RSS {rss:.2f} GiB exceeded {MAX_RSS_GIB} GiB")

        pending = [
            spec
            for spec in arm_specs
            if not ((PRED_DIR / f"fold{fold_year}_{spec[0]}.parquet").exists() and (PRED_DIR / f"fold{fold_year}_{spec[0]}.json").exists())
        ]
        if not pending:
            for name, _, _ in arm_specs:
                meta = json.loads((PRED_DIR / f"fold{fold_year}_{name}.json").read_text(encoding="utf-8"))
                fold_metas[name].append(meta)
            print(f"[A0] Reusing all existing predictions for fold {fold_year}", flush=True)
            continue

        split = build_fold_split(fold_year, panel)
        xtr_l3_74, xv_l3_74 = _extract_c0_l3_matrices(fold_year, split.tr_row_pos, split.va_row_pos, split.n_total_rows)
        xtr_l3_47 = xtr_l3_74[:, DAILY_L3_INDICES].copy()
        xv_l3_47 = xv_l3_74[:, DAILY_L3_INDICES].copy()

        # Record LIT_LONG NaN rates on this fold once
        lit_tr = _gather_dense(lit_dense, LIT_LONG_NAMES, split.tr_sym_idx, split.tr_day_id)
        lit_va = _gather_dense(lit_dense, LIT_LONG_NAMES, split.va_sym_idx, split.va_day_id)
        extra_nan_rates[str(fold_year)] = {
            **{f"tr_{k}": float(np.isnan(lit_tr[:, j]).mean()) for j, k in enumerate(LIT_LONG_NAMES)},
            **{f"va_{k}": float(np.isnan(lit_va[:, j]).mean()) for j, k in enumerate(LIT_LONG_NAMES)},
        }
        del lit_tr, lit_va

        for name, use_full_l3, extra_names in arm_specs:
            pred_file = PRED_DIR / f"fold{fold_year}_{name}.parquet"
            meta_file = PRED_DIR / f"fold{fold_year}_{name}.json"
            if pred_file.exists() and meta_file.exists():
                fold_metas[name].append(json.loads(meta_file.read_text(encoding="utf-8")))
                continue

            rss = tree_rss_gib()
            if rss > MAX_RSS_GIB:
                raise MemoryError(f"RSS {rss:.2f} GiB exceeded {MAX_RSS_GIB} GiB")

            if use_full_l3:
                xtr_b, xv_b, b_names = xtr_l3_74, xv_l3_74, list(BASE_74)
            else:
                xtr_b, xv_b, b_names = xtr_l3_47, xv_l3_47, list(DAILY_L3_47)

            xtr_ex = _gather_dense(all_extra_dense, extra_names, split.tr_sym_idx, split.tr_day_id) if extra_names else None
            xv_ex = _gather_dense(all_extra_dense, extra_names, split.va_sym_idx, split.va_day_id) if extra_names else None

            preds, meta = fit_a0_lgbm(
                group=name,
                fold_year=fold_year,
                xtr_base=xtr_b,
                xv_base=xv_b,
                base_names=b_names,
                xtr_extra=xtr_ex,
                xv_extra=xv_ex,
                extra_names=extra_names,
                y_train=split.tr_rank_y,
                y_valid=split.va_rank_y,
                raw_valid=split.va_raw_y.astype(np.float64),
                day_valid=split.va_day_id,
                ex_mask_valid=split.va_ex_mask,
            )
            split.va_keys.with_columns(pl.Series("prediction", preds, dtype=pl.Float32)).write_parquet(
                pred_file, compression="zstd"
            )
            meta_file.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            fold_metas[name].append(meta)
            del xtr_ex, xv_ex, preds
            gc.collect()

        del split, xtr_l3_74, xv_l3_74, xtr_l3_47, xv_l3_47
        gc.collect()

    # Evaluate all 10 groups across 672 pooled days on both measures
    group_sources: list[tuple[str, Path, str]] = [
        ("C0", E0_PRED_DIR, "C0"),
        ("C0_POS_5_20", PRED_DIR, "C0_POS_5_20"),
        ("C0_POS_60", PRED_DIR, "C0_POS_60"),
        ("C0_POS_5_20_60", PRED_DIR, "C0_POS_5_20_60"),
        ("C0_POS_120_250", PRED_DIR, "C0_POS_120_250"),
        ("C1_POS", IMG_PRED_DIR, "POS"),
        ("C0_LIT", PRED_DIR, "C0_LIT"),
        ("C1_POS_LIT", PRED_DIR, "C1_POS_LIT"),
        ("D0_DAILY_L3", PRED_DIR, "D0_DAILY_L3"),
        ("D1", PRED_DIR, "D1"),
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

    # 1. Primary confirmatory Holm family (m = 2): C1_POS - C0_POS_5_20_60 on ex_open_limit & all
    primary_comparisons: list[dict[str, Any]] = [
        _compare("C1_POS", "C0_POS_5_20_60", "(C0 + POS{5,20,60,120,250}) - (C0 + POS{5,20,60})", m)
        for m in MEASURES
    ]
    holm_ps = holm_adjust([r["p_two_sided"] for r in primary_comparisons])
    for r, hp in zip(primary_comparisons, holm_ps):
        r["holm_p"] = hp
        r["tost_conclusion"] = tost_conclusion(r["delta"], hp, r["tost_p"], alpha=0.05, eq_bound=DEFAULT_EQ_BOUND)

    # 2. Descriptive comparisons (unadjusted p_two_sided, NOT in primary Holm family)
    descriptive_pairs: list[tuple[str, str, str]] = [
        ("C0_POS_5_20", "C0", "(C0 + POS{5,20}) - C0"),
        ("C0_POS_60", "C0", "(C0 + POS{60}) - C0"),
        ("C0_POS_5_20_60", "C0", "(C0 + POS{5,20,60}) - C0"),
        ("C0_POS_120_250", "C0", "(C0 + POS{120,250}) - C0"),
        ("C1_POS", "C0", "C1_POS - C0"),
        ("C0_POS_5_20_60", "C0_POS_5_20", "(C0 + POS{5,20,60}) - (C0 + POS{5,20})"),
        ("C0_LIT", "C0", "(C0 + LIT_LONG) - C0"),
        ("C0_LIT", "C1_POS", "(C0 + LIT_LONG) - C1_POS"),
        ("C1_POS_LIT", "C1_POS", "(C1_POS + LIT_LONG) - C1_POS"),
        ("C1_POS_LIT", "C0", "(C1_POS + LIT_LONG) - C0"),
        ("D0_DAILY_L3", "C0", "D0_DAILY_L3 - C0 (minute feature gap)"),
        ("D1", "D0_DAILY_L3", "D1 - D0_DAILY_L3 (POS gain on daily L3)"),
        ("D1", "C0", "D1 - C0"),
        ("D1", "C1_POS", "D1 - C1_POS (minute feature gap with POS)"),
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
        stage="L6 Step 2 — A0 (POS Window Ablation, LIT_LONG, D1)",
        prereg="l6/a0/A0_PREREG.md",
        folds=list(FOLDS),
        validation_years=[f - 1 for f in FOLDS],
        holm_family_size=len(primary_comparisons),
        eq_bound=DEFAULT_EQ_BOUND,
        hac_lags=DEFAULT_LAGS,
        daily_l3_features=list(DAILY_L3_47),
        minute_l3_features=list(MINUTE_L3_27),
        lit_long_features=list(LIT_LONG_NAMES),
        lit_nan_rates=extra_nan_rates,
        group_stats=group_stats,
        primary_comparisons=primary_comparisons,
        descriptive_comparisons=descriptive_comparisons,
        fold_metas=fold_metas,
        elapsed_seconds=time.perf_counter() - t_start,
        peak_rss_gib=tree_rss_gib(),
    )
    (RESULTS_DIR / "a0_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    s = run_a0()
    print("\n=== A0 PRIMARY HOLM FAMILY (m = 2) ===")
    for r in s["primary_comparisons"]:
        print(
            f"{r['measure']:<14s}: delta={r['delta']:+.5f} se={r['se']:.5f} "
            f"t={r['hac_t']:+.3f} p={r['p_two_sided']:.4f} holm_p={r['holm_p']:.4f} "
            f"tost_p={r['tost_p']:.4f} CI90=[{r['ci90_lo']:+.5f},{r['ci90_hi']:+.5f}] -> {r['tost_conclusion']}"
        )
    print("\n=== A0 GROUP SUMMARY (ex_open_limit) ===")
    for grp, gdata in s["group_stats"].items():
        st = gdata["ex_open_limit"]
        print(f"{grp:<16s}: mean={st['mean']:.5f} se={st['se']:.5f} t={st['t']:+.2f}")
