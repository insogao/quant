r"""L6 Step 2c (A0-ACC): CPU-only second-derivative / acceleration (`ACC`) ablation.

Follows `D:\quant\research_reframe\l6\a0_acc\A0ACC_PREREG.md` verbatim:
- Feature block `ACC` (31 strictly causal daily features = 20 price + 11 log-amount = 17 std + 14 slow):
  1. Price MACD at standard `(12, 26, 9)` (vol20, cap60) and slow `(60, 130, 45)` (vol60, cap250):
     `dif`, `dea`, `hist` (/ close), `dhist1`, `dhist3` (/ sigma_v), `hist_age` (capped), `dif_turn` (+1/-1/0).
  2. Price MA5/MA20/MA60 (steps h=1, 5, 15) 1st-derivative slope and 2nd-derivative slope-change (/ sigma_v).
  3. Log-amount MACD HIST (`hist`, `dhist1`, `dhist3`, `hist_age`) at standard & slow speeds,
     plus MA5/MA20/MA60 slope-change (/ sigma_amt_v).
  All features use backward-adjusted `adj_close` and split-invariant RMB turnover `amount`, never raw volume;
  strictly causal (`<= t`), `< 80%` valid days or any `suspect_action` in window -> native `NaN`, no interpolation.
- Primary confirmatory Holm family (m = 2):
    `(C1_POS + ACC) - C1_POS` on `ex_open_limit` and `all` (HAC6, TOST +-0.004).
- Descriptive arms:
    - Speed split on `C1_POS`: `C1_POS_ACC_STD` (17), `C1_POS_ACC_SLOW` (14)
    - Modality split on `C1_POS`: `C1_POS_ACC_PRICE` (20), `C1_POS_ACC_AMT` (11)
    - Daily-only baseline + ACC: `D1_ACC` (`DAILY_L3_47 + POS + ACC`)
- Reuses exact `l5/img/stage_a_pos.py`, `l6/a0/run_a0.py`, and `l6/a0_vol/run_a0_vol.py` protocol & hyperparams.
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

A0_ACC_DIR = OUT / "l6" / "a0_acc"
RESULTS_DIR = A0_ACC_DIR / "results"
PRED_DIR = RESULTS_DIR / "predictions"

# MACD speed specs: (label, fast, slow, sig, vol_win, age_cap)
MACD_SPECS: tuple[tuple[str, int, int, int, int, int], ...] = (
    ("std", 12, 26, 9, 20, 60),
    ("slow", 60, 130, 45, 60, 250),
)

# MA slope / slope-change specs: (window, step_h, vol_win, speed_tag)
MA_SPECS: tuple[tuple[int, int, int, str], ...] = (
    (5, 1, 20, "std"),
    (20, 5, 20, "std"),
    (60, 15, 60, "slow"),
)

ACC_PRICE_STD_NAMES: tuple[str, ...] = (
    "acc_p_macd_dif_std",
    "acc_p_macd_dea_std",
    "acc_p_macd_hist_std",
    "acc_p_macd_dhist1_std",
    "acc_p_macd_dhist3_std",
    "acc_p_macd_hist_age_std",
    "acc_p_macd_dif_turn_std",
    "acc_p_ma_slope_5",
    "acc_p_ma_acc_5",
    "acc_p_ma_slope_20",
    "acc_p_ma_acc_20",
)
ACC_PRICE_SLOW_NAMES: tuple[str, ...] = (
    "acc_p_macd_dif_slow",
    "acc_p_macd_dea_slow",
    "acc_p_macd_hist_slow",
    "acc_p_macd_dhist1_slow",
    "acc_p_macd_dhist3_slow",
    "acc_p_macd_hist_age_slow",
    "acc_p_macd_dif_turn_slow",
    "acc_p_ma_slope_60",
    "acc_p_ma_acc_60",
)
ACC_AMT_STD_NAMES: tuple[str, ...] = (
    "acc_a_macd_hist_std",
    "acc_a_macd_dhist1_std",
    "acc_a_macd_dhist3_std",
    "acc_a_macd_hist_age_std",
    "acc_a_ma_acc_5",
    "acc_a_ma_acc_20",
)
ACC_AMT_SLOW_NAMES: tuple[str, ...] = (
    "acc_a_macd_hist_slow",
    "acc_a_macd_dhist1_slow",
    "acc_a_macd_dhist3_slow",
    "acc_a_macd_hist_age_slow",
    "acc_a_ma_acc_60",
)

ACC_PRICE_NAMES: tuple[str, ...] = ACC_PRICE_STD_NAMES + ACC_PRICE_SLOW_NAMES
ACC_AMT_NAMES: tuple[str, ...] = ACC_AMT_STD_NAMES + ACC_AMT_SLOW_NAMES
ACC_STD_NAMES: tuple[str, ...] = ACC_PRICE_STD_NAMES + ACC_AMT_STD_NAMES
ACC_SLOW_NAMES: tuple[str, ...] = ACC_PRICE_SLOW_NAMES + ACC_AMT_SLOW_NAMES
ACC_ALL_NAMES: tuple[str, ...] = ACC_PRICE_NAMES + ACC_AMT_NAMES

assert len(ACC_PRICE_NAMES) == 20
assert len(ACC_AMT_NAMES) == 11
assert len(ACC_STD_NAMES) == 17
assert len(ACC_SLOW_NAMES) == 14
assert len(ACC_ALL_NAMES) == 31
assert set(ACC_STD_NAMES) | set(ACC_SLOW_NAMES) == set(ACC_ALL_NAMES)
assert set(ACC_STD_NAMES).isdisjoint(set(ACC_SLOW_NAMES))
assert set(ACC_PRICE_NAMES) | set(ACC_AMT_NAMES) == set(ACC_ALL_NAMES)
assert set(ACC_PRICE_NAMES).isdisjoint(set(ACC_AMT_NAMES))


def _window_sum(cs: np.ndarray, w: int) -> np.ndarray:
    out = cs.copy()
    if w < cs.shape[1]:
        out[:, w:] = cs[:, w:] - cs[:, :-w]
    return out


def _compute_causal_macd(
    series: np.ndarray,
    valid: np.ndarray,
    fast: int,
    slow: int,
    sig: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal event-time EMA MACD (DIF, DEA, HIST) with zero interpolation.

    Updates EMA states only on `valid` days; leaves invalid/halted days as NaN without
    interpolating or corrupting the running EMA state.
    """
    s_cnt, t_cnt = series.shape
    af = 2.0 / (fast + 1.0)
    as_ = 2.0 / (slow + 1.0)
    am = 2.0 / (sig + 1.0)

    dif = np.full((s_cnt, t_cnt), np.nan, dtype=np.float64)
    dea = np.full((s_cnt, t_cnt), np.nan, dtype=np.float64)
    hist = np.full((s_cnt, t_cnt), np.nan, dtype=np.float64)

    ema_f = np.zeros(s_cnt, dtype=np.float64)
    ema_s = np.zeros(s_cnt, dtype=np.float64)
    ema_m = np.zeros(s_cnt, dtype=np.float64)
    init = np.zeros(s_cnt, dtype=bool)

    for t in range(t_cnt):
        m = valid[:, t]
        if not np.any(m):
            continue
        x = series[m, t]
        inited_m = init[m]
        new_f = np.where(inited_m, af * x + (1.0 - af) * ema_f[m], x)
        new_s = np.where(inited_m, as_ * x + (1.0 - as_) * ema_s[m], x)
        d_val = new_f - new_s
        new_m = np.where(inited_m, am * d_val + (1.0 - am) * ema_m[m], d_val)
        h_val = d_val - new_m

        ema_f[m] = new_f
        ema_s[m] = new_s
        ema_m[m] = new_m
        init[m] = True

        dif[m, t] = d_val
        dea[m, t] = new_m
        hist[m, t] = h_val

    return dif, dea, hist


def _compute_hist_sign_age(
    hist_norm: np.ndarray,
    valid: np.ndarray,
    macd_ok: np.ndarray,
    cap: int,
    eps: float = 1e-12,
) -> np.ndarray:
    """Strictly causal normalized trading days since last HIST sign change, capped at `cap`."""
    s_cnt, t_cnt = hist_norm.shape
    out = np.full((s_cnt, t_cnt), np.nan, dtype=np.float32)
    prev_sgn = np.zeros(s_cnt, dtype=np.int8)
    age = np.zeros(s_cnt, dtype=np.int32)
    started = np.zeros(s_cnt, dtype=bool)
    inv_cap = 1.0 / float(cap)

    for t in range(t_cnt):
        age[started] += 1
        m = valid[:, t] & np.isfinite(hist_norm[:, t])
        if np.any(m):
            m_idx = np.flatnonzero(m)
            h = hist_norm[m_idx, t]
            sgn = np.where(h > eps, 1, np.where(h < -eps, -1, 0)).astype(np.int8)
            nz = sgn != 0
            if np.any(nz):
                nz_idx = m_idx[nz]
                s_nz = sgn[nz]
                p_nz = prev_sgn[nz_idx]
                reset_mask = (p_nz == 0) | (s_nz != p_nz)
                age[nz_idx[reset_mask]] = 0
                prev_sgn[nz_idx] = s_nz
                started[nz_idx] = True

        ok_t = macd_ok[:, t] & started
        if np.any(ok_t):
            out[ok_t, t] = (np.minimum(age[ok_t], cap).astype(np.float32) * inv_cap)

    return out


def compute_acc_features_dense(panel: DensePanel) -> dict[str, np.ndarray]:
    """Compute all 31 strictly causal daily ACC features on `DensePanel` (float32, NaN if invalid).

    Matches `A0ACC_PREREG.md` §3 verbatim:
    - Strictly causal (`<= t`), no interpolation, native NaN when invalid.
    - Uses backward-adjusted `adj_close` and split-invariant RMB turnover `amount`.
    - Scale-free via dividing by `adj_close` and/or trailing 20d/60d return or dlog-amount volatility.
    - Requires `>= ceil(0.80 * W)` valid days and zero `suspect_action` days in every lookback window.
    """
    s_cnt, t_cnt = panel.n_symbols, panel.n_days
    close = panel.adj_close.astype(np.float64, copy=False)
    amount = panel.amount.astype(np.float64, copy=False)
    valid = panel.valid & np.isfinite(amount) & (amount > 0.0) & np.isfinite(close) & (close > 0.0)
    suspect = panel.suspect

    log_amt = np.full((s_cnt, t_cnt), np.nan, dtype=np.float64)
    log_amt[valid] = np.log(amount[valid])

    cs_val = np.cumsum(valid.astype(np.int32), axis=1)
    cs_sus = np.cumsum(suspect.astype(np.int32), axis=1)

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

    ret_arr = np.zeros((s_cnt, t_cnt), dtype=np.float64)
    ret_arr[ret_valid] = close[ret_valid] / prev_close[ret_valid] - 1.0
    da_arr = np.zeros((s_cnt, t_cnt), dtype=np.float64)
    da_arr[ret_valid] = np.log(amount[ret_valid]) - np.log(prev_amt[ret_valid])
    del last_valid_idx, prev_valid_idx, safe_prev, prev_close, prev_amt

    # Trailing 20d and 60d sample volatility (ddof=1) for returns and dlog_amount
    cs_rval = np.cumsum(ret_valid.astype(np.int32), axis=1)
    cs_r = np.cumsum(ret_arr, axis=1)
    cs_r2 = np.cumsum(ret_arr * ret_arr, axis=1)
    cs_da = np.cumsum(da_arr, axis=1)
    cs_da2 = np.cumsum(da_arr * da_arr, axis=1)
    del ret_arr, da_arr

    sigma_p: dict[int, np.ndarray] = {}
    sigma_p_ok: dict[int, np.ndarray] = {}
    sigma_a: dict[int, np.ndarray] = {}
    sigma_a_ok: dict[int, np.ndarray] = {}

    for v in (20, 60):
        min_v = int(math.ceil(MIN_VALID_FRAC * v - 1e-12))
        rcnt = _window_sum(cs_rval, v)
        vsus = _window_sum(cs_sus, v)
        ok_v = valid & (rcnt >= min_v) & (rcnt >= 2) & (vsus == 0)

        sp = np.full((s_cnt, t_cnt), np.nan, dtype=np.float64)
        sa = np.full((s_cnt, t_cnt), np.nan, dtype=np.float64)
        if np.any(ok_v):
            n_ok = rcnt[ok_v].astype(np.float64)
            sr = _window_sum(cs_r, v)[ok_v]
            sr2 = _window_sum(cs_r2, v)[ok_v]
            var_p = (sr2 - (sr * sr) / n_ok) / (n_ok - 1.0)
            std_p = np.sqrt(np.maximum(var_p, 0.0))
            sp_vals = np.where(std_p > 1e-5, std_p, np.nan)
            sp[ok_v] = sp_vals

            sda = _window_sum(cs_da, v)[ok_v]
            sda2 = _window_sum(cs_da2, v)[ok_v]
            var_a = (sda2 - (sda * sda) / n_ok) / (n_ok - 1.0)
            std_a = np.sqrt(np.maximum(var_a, 0.0))
            sa_vals = np.where(std_a > 1e-5, std_a, np.nan)
            sa[ok_v] = sa_vals

        sigma_p[v] = sp
        sigma_p_ok[v] = np.isfinite(sp) & (sp > 1e-5)
        sigma_a[v] = sa
        sigma_a_ok[v] = np.isfinite(sa) & (sa > 1e-5)

    del cs_rval, cs_r, cs_r2, cs_da, cs_da2

    feats: dict[str, np.ndarray] = {}

    # 1. Price & Log-Amount MACD features at standard (12, 26, 9) and slow (60, 130, 45)
    for label, fast, slow, sig, vol_v, age_cap in MACD_SPECS:
        w_macd = slow + sig
        min_m = int(math.ceil(MIN_VALID_FRAC * w_macd - 1e-12))
        m_cnt = _window_sum(cs_val, w_macd)
        m_sus = _window_sum(cs_sus, w_macd)
        macd_ok = valid & (m_cnt >= min_m) & (m_sus == 0)

        sus_lag1 = _window_sum(cs_sus, w_macd + 1)
        sus_lag2 = _window_sum(cs_sus, w_macd + 2)
        sus_lag3 = _window_sum(cs_sus, w_macd + 3)

        # --- Price MACD ---
        dif_p, dea_p, hist_p = _compute_causal_macd(close, valid, fast, slow, sig)

        dif_rel = np.full((s_cnt, t_cnt), np.nan, dtype=np.float64)
        dea_rel = np.full((s_cnt, t_cnt), np.nan, dtype=np.float64)
        hist_rel = np.full((s_cnt, t_cnt), np.nan, dtype=np.float64)
        if np.any(macd_ok):
            dif_rel[macd_ok] = dif_p[macd_ok] / close[macd_ok]
            dea_rel[macd_ok] = dea_p[macd_ok] / close[macd_ok]
            hist_rel[macd_ok] = hist_p[macd_ok] / close[macd_ok]

        feats[f"acc_p_macd_dif_{label}"] = dif_rel.astype(np.float32)
        feats[f"acc_p_macd_dea_{label}"] = dea_rel.astype(np.float32)
        feats[f"acc_p_macd_hist_{label}"] = hist_rel.astype(np.float32)

        # Price ΔHIST over 1 and 3 days (normalized by sigma_p[vol_v])
        for lag, sus_lag in ((1, sus_lag1), (3, sus_lag3)):
            dh = np.full((s_cnt, t_cnt), np.nan, dtype=np.float32)
            if lag < t_cnt:
                ok_dh = (
                    macd_ok[:, lag:]
                    & macd_ok[:, :-lag]
                    & sigma_p_ok[vol_v][:, lag:]
                    & (sus_lag[:, lag:] == 0)
                )
                if np.any(ok_dh):
                    s_i, t_i = np.nonzero(ok_dh)
                    t_cur = t_i + lag
                    dh[s_i, t_cur] = (
                        (hist_rel[s_i, t_cur] - hist_rel[s_i, t_i]) / sigma_p[vol_v][s_i, t_cur]
                    ).astype(np.float32)
            feats[f"acc_p_macd_dhist{lag}_{label}"] = dh

        # Price HIST sign-change age (using full valid hist_p / close so sign history is tracked causally)
        hist_p_norm = np.full((s_cnt, t_cnt), np.nan, dtype=np.float64)
        hist_p_norm[valid] = hist_p[valid] / close[valid]
        feats[f"acc_p_macd_hist_age_{label}"] = _compute_hist_sign_age(hist_p_norm, valid, macd_ok, cap=age_cap)
        del hist_p_norm

        # Price DIF slope sign-change flag (+1 upward inflection, -1 downward inflection, 0 continuation)
        dif_turn = np.full((s_cnt, t_cnt), np.nan, dtype=np.float32)
        if t_cnt >= 3:
            ok_turn = (
                macd_ok[:, 2:]
                & macd_ok[:, 1:-1]
                & macd_ok[:, :-2]
                & (sus_lag2[:, 2:] == 0)
            )
            if np.any(ok_turn):
                s_i, t_i = np.nonzero(ok_turn)
                t_cur = t_i + 2
                t_m1 = t_i + 1
                t_m2 = t_i
                ds_cur = (dif_p[s_i, t_cur] - dif_p[s_i, t_m1]) / close[s_i, t_cur]
                ds_prev = (dif_p[s_i, t_m1] - dif_p[s_i, t_m2]) / close[s_i, t_m1]
                bull = (ds_cur > 1e-12) & (ds_prev <= 1e-12)
                bear = (ds_cur < -1e-12) & (ds_prev >= -1e-12)
                dif_turn[s_i, t_cur] = np.where(bull, 1.0, np.where(bear, -1.0, 0.0)).astype(np.float32)
        feats[f"acc_p_macd_dif_turn_{label}"] = dif_turn
        del dif_p, dea_p, hist_p, dif_rel, dea_rel, hist_rel

        # --- Log-Amount MACD HIST ---
        _, _, hist_a = _compute_causal_macd(log_amt, valid, fast, slow, sig)
        hist_a_masked = np.full((s_cnt, t_cnt), np.nan, dtype=np.float64)
        if np.any(macd_ok):
            hist_a_masked[macd_ok] = hist_a[macd_ok]
        feats[f"acc_a_macd_hist_{label}"] = hist_a_masked.astype(np.float32)

        for lag, sus_lag in ((1, sus_lag1), (3, sus_lag3)):
            dha = np.full((s_cnt, t_cnt), np.nan, dtype=np.float32)
            if lag < t_cnt:
                ok_dha = (
                    macd_ok[:, lag:]
                    & macd_ok[:, :-lag]
                    & sigma_a_ok[vol_v][:, lag:]
                    & (sus_lag[:, lag:] == 0)
                )
                if np.any(ok_dha):
                    s_i, t_i = np.nonzero(ok_dha)
                    t_cur = t_i + lag
                    dha[s_i, t_cur] = (
                        (hist_a_masked[s_i, t_cur] - hist_a_masked[s_i, t_i]) / sigma_a[vol_v][s_i, t_cur]
                    ).astype(np.float32)
            feats[f"acc_a_macd_dhist{lag}_{label}"] = dha

        feats[f"acc_a_macd_hist_age_{label}"] = _compute_hist_sign_age(hist_a, valid, macd_ok, cap=age_cap)
        del hist_a, hist_a_masked

    # 2. MA5 / MA20 / MA60 slope (price) and slope-change (price & log-amount)
    cs_close = np.cumsum(np.where(valid, close, 0.0), axis=1)
    cs_lamt = np.cumsum(np.where(valid, log_amt, 0.0), axis=1)

    for w, h, vol_v, _ in MA_SPECS:
        min_w = int(math.ceil(MIN_VALID_FRAC * w - 1e-12))
        w_cnt = _window_sum(cs_val, w)
        w_sus = _window_sum(cs_sus, w)
        ma_ok = valid & (w_cnt >= min_w) & (w_sus == 0)

        ma_p = np.full((s_cnt, t_cnt), np.nan, dtype=np.float64)
        ma_a = np.full((s_cnt, t_cnt), np.nan, dtype=np.float64)
        if np.any(ma_ok):
            denom = w_cnt[ma_ok].astype(np.float64)
            ma_p[ma_ok] = _window_sum(cs_close, w)[ma_ok] / denom
            ma_a[ma_ok] = _window_sum(cs_lamt, w)[ma_ok] / denom

        # Price MA slope (1st derivative, normalized)
        p_slope = np.full((s_cnt, t_cnt), np.nan, dtype=np.float32)
        if h < t_cnt:
            sus_wh = _window_sum(cs_sus, w + h)
            ok_sl = (
                ma_ok[:, h:]
                & ma_ok[:, :-h]
                & sigma_p_ok[vol_v][:, h:]
                & (sus_wh[:, h:] == 0)
            )
            if np.any(ok_sl):
                s_i, t_i = np.nonzero(ok_sl)
                t_cur = t_i + h
                m_prev = ma_p[s_i, t_i]
                good = m_prev > 0.0
                if np.any(good):
                    si_g, tc_g, ti_g = s_i[good], t_cur[good], t_i[good]
                    raw_s = (ma_p[si_g, tc_g] / ma_p[si_g, ti_g] - 1.0) / float(h)
                    p_slope[si_g, tc_g] = (raw_s / sigma_p[vol_v][si_g, tc_g]).astype(np.float32)
        feats[f"acc_p_ma_slope_{w}"] = p_slope

        # Price & log-amount MA slope-change (2nd derivative, normalized)
        p_acc = np.full((s_cnt, t_cnt), np.nan, dtype=np.float32)
        a_acc = np.full((s_cnt, t_cnt), np.nan, dtype=np.float32)
        if 2 * h < t_cnt:
            sus_w2h = _window_sum(cs_sus, w + 2 * h)
            base_2h = ma_ok[:, 2 * h :] & ma_ok[:, h:-h] & ma_ok[:, : -2 * h] & (sus_w2h[:, 2 * h :] == 0)

            ok_pa = base_2h & sigma_p_ok[vol_v][:, 2 * h :]
            if np.any(ok_pa):
                s_i, t_i = np.nonzero(ok_pa)
                t_cur = t_i + 2 * h
                t_m1 = t_i + h
                t_m2 = t_i
                good = (ma_p[s_i, t_m1] > 0.0) & (ma_p[s_i, t_m2] > 0.0)
                if np.any(good):
                    si_g, tc_g, t1_g, t2_g = s_i[good], t_cur[good], t_m1[good], t_m2[good]
                    r1 = ma_p[si_g, tc_g] / ma_p[si_g, t1_g] - 1.0
                    r0 = ma_p[si_g, t1_g] / ma_p[si_g, t2_g] - 1.0
                    p_acc[si_g, tc_g] = (((r1 - r0) / float(h)) / sigma_p[vol_v][si_g, tc_g]).astype(np.float32)

            ok_aa = base_2h & sigma_a_ok[vol_v][:, 2 * h :]
            if np.any(ok_aa):
                s_i, t_i = np.nonzero(ok_aa)
                t_cur = t_i + 2 * h
                t_m1 = t_i + h
                t_m2 = t_i
                d2 = (ma_a[s_i, t_cur] - 2.0 * ma_a[s_i, t_m1] + ma_a[s_i, t_m2]) / float(h)
                a_acc[s_i, t_cur] = (d2 / sigma_a[vol_v][s_i, t_cur]).astype(np.float32)

        feats[f"acc_p_ma_acc_{w}"] = p_acc
        feats[f"acc_a_ma_acc_{w}"] = a_acc

    # Enforce canonical ordering and clean non-finite values
    ordered: dict[str, np.ndarray] = {}
    for k in ACC_ALL_NAMES:
        arr = feats[k]
        bad = ~np.isfinite(arr)
        if np.any(bad):
            arr = arr.copy()
            arr[bad] = np.nan
        ordered[k] = arr
    assert tuple(ordered.keys()) == ACC_ALL_NAMES
    return ordered


def log_a0_acc_attempt(row: dict[str, Any]) -> None:
    record = {
        "trial_family": "l6_a0_acc",
        "scope": "l6_a0_acc",
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        "test_access": False,
        "holdout_access": False,
        "rss_gib": round(tree_rss_gib(), 3),
        **row,
    }
    with ATTEMPTS_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=str, allow_nan=True, ensure_ascii=False) + "\n")


def fit_a0_acc_lgbm(
    group: str,
    fold_year: int,
    xtr_base: np.ndarray,
    xv_base: np.ndarray,
    base_names: list[str],
    xtr_pos: np.ndarray,
    xv_pos: np.ndarray,
    pos_names: list[str],
    xtr_acc: np.ndarray,
    xv_acc: np.ndarray,
    acc_names: list[str],
    y_train: np.ndarray,
    y_valid: np.ndarray,
    raw_valid: np.ndarray,
    day_valid: np.ndarray,
    ex_mask_valid: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run C0's exact 4-point LightGBM grid on `[base (median-imputed), POS (native NaN), ACC (native NaN)]`."""
    disk_check()
    xtr_b = xtr_base.copy()
    xv_b = xv_base.copy()
    impute(xtr_b, xv_b, np.empty((0, xtr_b.shape[1]), dtype=np.float32))

    xtr = np.hstack([xtr_b, xtr_pos.astype(np.float32, copy=False), xtr_acc.astype(np.float32, copy=False)])
    xv = np.hstack([xv_b, xv_pos.astype(np.float32, copy=False), xv_acc.astype(np.float32, copy=False)])
    del xtr_b, xv_b
    gc.collect()

    n_base = len(base_names)
    n_pos = len(pos_names)
    n_acc = len(acc_names)
    pos_end = n_base + n_pos
    feat_names = list(base_names) + list(pos_names) + list(acc_names)

    start_all = time.perf_counter()
    best: tuple[float, np.ndarray, dict[str, Any], int, dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]] | None = None
    trial_logs: list[dict[str, Any]] = []

    for params in GRID:
        t0 = time.perf_counter()
        base_log = dict(
            stage="l6_a0_acc",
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
        log_a0_acc_attempt({**base_log, "status": "started"})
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
            acc_gain_share = float(gains[pos_end:].sum() / total_gain)
            extra_gain_share = float(gains[n_base:].sum() / total_gain)

            pos_imp = [
                dict(
                    feature=pos_names[j],
                    gain=float(gains[n_base + j]),
                    gain_share=float(gains[n_base + j] / total_gain),
                )
                for j in range(n_pos)
            ]
            acc_imp = [
                dict(
                    feature=acc_names[j],
                    gain=float(gains[pos_end + j]),
                    gain_share=float(gains[pos_end + j] / total_gain),
                )
                for j in range(n_acc)
            ]

            t_rec = dict(
                params=params,
                validation_rankic_all=val_all,
                validation_rankic_ex=val_ex,
                best_iteration=best_iter,
                pos_gain_share=pos_gain_share,
                acc_gain_share=acc_gain_share,
                extra_gain_share=extra_gain_share,
                seconds=secs,
            )
            trial_logs.append(t_rec)
            log_a0_acc_attempt(
                {
                    **base_log,
                    "status": "completed",
                    "validation_rankic": val_all,
                    "validation_rankic_ex": val_ex,
                    "best_iteration": best_iter,
                    "pos_gain_share": pos_gain_share,
                    "acc_gain_share": acc_gain_share,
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
                        acc_gain_share=acc_gain_share,
                        extra_gain_share=extra_gain_share,
                    ),
                    pos_imp,
                    acc_imp,
                )
            del model
            gc.collect()
        except Exception:
            log_a0_acc_attempt(
                {**base_log, "status": "failed", "seconds": time.perf_counter() - t0, "error": traceback.format_exc()}
            )
            raise

    assert best is not None
    _, best_pred, best_params, best_iter, best_ics, best_pos_imp, best_acc_imp = best
    total_secs = time.perf_counter() - start_all
    meta = dict(
        stage="l6_a0_acc",
        fold=fold_year,
        validation_year=fold_year - 1,
        group=group,
        n_features=len(feat_names),
        n_base_features=n_base,
        n_pos_features=n_pos,
        n_acc_features=n_acc,
        selected_params=best_params,
        best_iteration=best_iter,
        validation_rankic_all=best_ics["val_all"],
        validation_rankic_ex=best_ics["val_ex"],
        pos_gain_share=best_ics["pos_gain_share"],
        acc_gain_share=best_ics["acc_gain_share"],
        extra_gain_share=best_ics["extra_gain_share"],
        pos_importance=best_pos_imp,
        acc_importance=best_acc_imp,
        train_rows=int(len(xtr)),
        valid_rows=int(len(xv)),
        seconds=total_secs,
        trials=trial_logs,
    )
    log_a0_acc_attempt({**meta, "status": "selected"})
    print(
        f"[A0-ACC {group:<17s}] fold={fold_year} (val={fold_year-1}) P={len(feat_names):3d} "
        f"IC_all={best_ics['val_all']:.5f} IC_ex={best_ics['val_ex']:.5f} "
        f"pos_g={best_ics['pos_gain_share']*100:5.2f}% acc_g={best_ics['acc_gain_share']*100:5.2f}% "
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


def run_a0_acc() -> dict[str, Any]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    assert MAX_ALLOWED_DATE == dt.date(2024, 12, 31), f"Unexpected MAX_ALLOWED_DATE={MAX_ALLOWED_DATE}"
    panel = load_dense_panel(MAX_ALLOWED_DATE)
    assert panel.max_date <= dt.date(2024, 12, 31), f"Panel max_date violation: {panel.max_date}"

    pos_dense = compute_pos_features_dense(panel)
    acc_dense = compute_acc_features_dense(panel)
    peak_rss = tree_rss_gib()
    print(
        f"[A0-ACC] Loaded panel ({panel.n_symbols} syms x {panel.n_days} days, max_date={panel.max_date}), "
        f"15 POS + 31 ACC features in {time.perf_counter()-t_start:.1f}s, RSS={peak_rss:.2f} GiB",
        flush=True,
    )

    pos_all_names = pos_feature_names()
    arm_specs: list[tuple[str, bool, list[str]]] = [
        # (group_name, use_full_l3_74, acc_feature_names)
        ("C1_POS_ACC", True, list(ACC_ALL_NAMES)),
        ("C1_POS_ACC_STD", True, list(ACC_STD_NAMES)),
        ("C1_POS_ACC_SLOW", True, list(ACC_SLOW_NAMES)),
        ("C1_POS_ACC_PRICE", True, list(ACC_PRICE_NAMES)),
        ("C1_POS_ACC_AMT", True, list(ACC_AMT_NAMES)),
        ("D1_ACC", False, list(ACC_ALL_NAMES)),
    ]

    fold_metas: dict[str, list[dict[str, Any]]] = {name: [] for name, _, _ in arm_specs}
    acc_nan_rates: dict[str, dict[str, float]] = {}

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
            print(f"[A0-ACC] Reusing all existing predictions for fold {fold_year}", flush=True)
            continue

        split = build_fold_split(fold_year, panel)
        xtr_l3_74, xv_l3_74 = _extract_c0_l3_matrices(fold_year, split.tr_row_pos, split.va_row_pos, split.n_total_rows)
        xtr_l3_47 = xtr_l3_74[:, DAILY_L3_INDICES].copy()
        xv_l3_47 = xv_l3_74[:, DAILY_L3_INDICES].copy()

        xtr_pos = _gather_dense(pos_dense, pos_all_names, split.tr_sym_idx, split.tr_day_id)
        xv_pos = _gather_dense(pos_dense, pos_all_names, split.va_sym_idx, split.va_day_id)

        # Record ACC NaN rates once per fold
        acc_tr = _gather_dense(acc_dense, ACC_ALL_NAMES, split.tr_sym_idx, split.tr_day_id)
        acc_va = _gather_dense(acc_dense, ACC_ALL_NAMES, split.va_sym_idx, split.va_day_id)
        acc_nan_rates[str(fold_year)] = {
            **{f"tr_{k}": float(np.isnan(acc_tr[:, j]).mean()) for j, k in enumerate(ACC_ALL_NAMES)},
            **{f"va_{k}": float(np.isnan(acc_va[:, j]).mean()) for j, k in enumerate(ACC_ALL_NAMES)},
        }
        del acc_tr, acc_va

        for name, use_full_l3, acc_names in arm_specs:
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

            xtr_acc = _gather_dense(acc_dense, acc_names, split.tr_sym_idx, split.tr_day_id)
            xv_acc = _gather_dense(acc_dense, acc_names, split.va_sym_idx, split.va_day_id)

            preds, meta = fit_a0_acc_lgbm(
                group=name,
                fold_year=fold_year,
                xtr_base=xtr_b,
                xv_base=xv_b,
                base_names=b_names,
                xtr_pos=xtr_pos,
                xv_pos=xv_pos,
                pos_names=pos_all_names,
                xtr_acc=xtr_acc,
                xv_acc=xv_acc,
                acc_names=acc_names,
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
            del xtr_acc, xv_acc, preds
            gc.collect()

        del split, xtr_l3_74, xv_l3_74, xtr_l3_47, xv_l3_47, xtr_pos, xv_pos
        gc.collect()

    # Evaluate all 10 groups (4 reused references + 6 new ACC arms) across 672 pooled days
    group_sources: list[tuple[str, Path, str]] = [
        ("C0", E0_PRED_DIR, "C0"),
        ("C1_POS", IMG_PRED_DIR, "POS"),
        ("C1_POS_ACC", PRED_DIR, "C1_POS_ACC"),
        ("C1_POS_ACC_STD", PRED_DIR, "C1_POS_ACC_STD"),
        ("C1_POS_ACC_SLOW", PRED_DIR, "C1_POS_ACC_SLOW"),
        ("C1_POS_ACC_PRICE", PRED_DIR, "C1_POS_ACC_PRICE"),
        ("C1_POS_ACC_AMT", PRED_DIR, "C1_POS_ACC_AMT"),
        ("D0_DAILY_L3", A0_PRED_DIR, "D0_DAILY_L3"),
        ("D1", A0_PRED_DIR, "D1"),
        ("D1_ACC", PRED_DIR, "D1_ACC"),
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

    # 1. Primary confirmatory Holm family (m = 2): (C1_POS + ACC) - C1_POS on ex_open_limit & all
    primary_comparisons: list[dict[str, Any]] = [
        _compare("C1_POS_ACC", "C1_POS", "(C1_POS + ACC) - C1_POS", m) for m in MEASURES
    ]
    holm_ps = holm_adjust([r["p_two_sided"] for r in primary_comparisons])
    for r, hp in zip(primary_comparisons, holm_ps):
        r["holm_p"] = hp
        r["tost_conclusion"] = tost_conclusion(r["delta"], hp, r["tost_p"], alpha=0.05, eq_bound=DEFAULT_EQ_BOUND)

    # 2. Descriptive comparisons (unadjusted p_two_sided, outside primary Holm family)
    descriptive_pairs: list[tuple[str, str, str]] = [
        ("C1_POS_ACC_STD", "C1_POS", "(C1_POS + ACC_STD) - C1_POS"),
        ("C1_POS_ACC_SLOW", "C1_POS", "(C1_POS + ACC_SLOW) - C1_POS"),
        ("C1_POS_ACC_SLOW", "C1_POS_ACC_STD", "(C1_POS + ACC_SLOW) - (C1_POS + ACC_STD)"),
        ("C1_POS_ACC_PRICE", "C1_POS", "(C1_POS + ACC_PRICE) - C1_POS"),
        ("C1_POS_ACC_AMT", "C1_POS", "(C1_POS + ACC_AMT) - C1_POS"),
        ("C1_POS_ACC_PRICE", "C1_POS_ACC_AMT", "(C1_POS + ACC_PRICE) - (C1_POS + ACC_AMT)"),
        ("C1_POS_ACC", "C0", "(C1_POS + ACC) - C0"),
        ("D1_ACC", "D1", "(D1 + ACC) - D1"),
        ("D1_ACC", "D0_DAILY_L3", "(D1 + ACC) - D0_DAILY_L3"),
        ("D1_ACC", "C0", "(D1 + ACC) - C0"),
        ("D1_ACC", "C1_POS", "(D1 + ACC) - C1_POS"),
        ("D1_ACC", "C1_POS_ACC", "(D1 + ACC) - (C1_POS + ACC) (minute gap)"),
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
        stage="L6 Step 2c — A0-ACC (Second-Derivative / Acceleration ACC Ablation)",
        prereg="l6/a0_acc/A0ACC_PREREG.md",
        folds=list(FOLDS),
        validation_years=[f - 1 for f in FOLDS],
        holm_family_size=len(primary_comparisons),
        eq_bound=DEFAULT_EQ_BOUND,
        hac_lags=DEFAULT_LAGS,
        acc_features=list(ACC_ALL_NAMES),
        acc_std_features=list(ACC_STD_NAMES),
        acc_slow_features=list(ACC_SLOW_NAMES),
        acc_price_features=list(ACC_PRICE_NAMES),
        acc_amt_features=list(ACC_AMT_NAMES),
        acc_nan_rates=acc_nan_rates,
        group_stats=group_stats,
        primary_comparisons=primary_comparisons,
        descriptive_comparisons=descriptive_comparisons,
        fold_metas=fold_metas,
        elapsed_seconds=time.perf_counter() - t_start,
        peak_rss_gib=max(peak_rss, tree_rss_gib()),
    )
    (RESULTS_DIR / "a0_acc_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    s = run_a0_acc()
    print("\n=== A0-ACC PRIMARY HOLM FAMILY (m = 2) ===")
    for r in s["primary_comparisons"]:
        print(
            f"{r['measure']:<14s}: delta={r['delta']:+.5f} se={r['se']:.5f} "
            f"t={r['hac_t']:+.3f} p={r['p_two_sided']:.4f} holm_p={r['holm_p']:.4f} "
            f"tost_p={r['tost_p']:.4f} CI90=[{r['ci90_lo']:+.5f},{r['ci90_hi']:+.5f}] -> {r['tost_conclusion']}"
        )
    print("\n=== A0-ACC GROUP SUMMARY (ex_open_limit) ===")
    for grp, gdata in s["group_stats"].items():
        st = gdata["ex_open_limit"]
        print(f"{grp:<20s}: mean={st['mean']:.5f} se={st['se']:.5f} t={st['t']:+.2f}")
