"""Build continuous 2011–2024 Block D (18 decomposition features) & mkt_state (6 scalars) for L7 NOISE (E059 / I071).

Spec: D:\\quant\\research_reframe\\l7_design\\L7_NOISE_SYNTHESIS_v0.2.md §1 & PREREG_NOISE.md.
STRICT GUARANTEES:
- ZERO label columns ever read (`hold_resid*`, `y_rank*` never projected).
- Hard date cap <= 2024-12-31 enforced on every read and output.
- Explicit 2011..2024 minute file allow-list (NEVER globs).
- Single process with threads (<= 12 threads, <= 12 GB RAM); month-by-month streaming for minute data.
- Aligned row-for-row with `[meta_2011_2021 ; meta_2020_2024[date >= 2022-01-01]]` (11,923,160 rows).
"""
from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "12")
os.environ.setdefault("OMP_NUM_THREADS", "12")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")

import argparse
import calendar
import datetime as dt
import gc
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from research_reframe.common.resources import tree_rss_gib
from research_reframe.l7.noise.step0_audit import (
    ALLOWED_YEARS,
    CB_DAYS,
    MAX_DATE,
    explicit_minute_files,
    resolve_noise_paths,
)

BLOCK_D_NAMES: tuple[str, ...] = (
    # D1: Residual momentum (3)
    "d_res_mom_5",
    "d_res_mom_20",
    "d_res_mom_60",
    # D2: Relative moves (6)
    "d_beta_mkt_5",
    "d_beta_mkt_20",
    "d_ind_rel_mkt_5",
    "d_ind_rel_mkt_20",
    "d_stk_rel_ind_5",
    "d_stk_rel_ind_20",
    # D3: Idiosyncratic vol & betas (5)
    "d_idio_vol_20",
    "d_idio_vol_60",
    "d_idio_vol_ratio_20",
    "d_beta_m",
    "d_beta_i",
    # D4: Own-move share & sign agreement (2)
    "d_own_share_5",
    "d_sign_agree_5",
    # D5: Intraday 5-min residuals (2)
    "d_intra_res_rv",
    "d_intra_res_tail_1430_1455",
)

DAILY_D_NAMES: tuple[str, ...] = BLOCK_D_NAMES[:16]
INTRA_D_NAMES: tuple[str, ...] = BLOCK_D_NAMES[16:]

MKT_STATE_NAMES: tuple[str, ...] = (
    "mkt_ew_vol20",
    "mkt_cs_disp",
    "mkt_breadth",
    "mkt_amt_z",
    "mkt_ew_ret5",
    "mkt_ew_ret20",
)

SUBBLOCK_INDICES: dict[str, tuple[int, ...]] = {
    "D1_ResMom": (0, 1, 2),
    "D2_RelMoves": (3, 4, 5, 6, 7, 8),
    "D3_IdioVolBeta": (9, 10, 11, 12, 13),
    "D4_OwnShareSign": (14, 15),
    "D5_Intraday": (16, 17),
}

BETA_WIN_FAR: int = 250
BETA_WIN_NEAR: int = 21
BETA_MIN_OBS: int = 120
RIDGE_PRIOR_K: float = 5.0
MIN_IND_PEERS: int = 3
BETA_CLIP: tuple[float, float] = (-1.0, 3.0)
EPS: float = 1e-6


def _rolling_sum_valid(arr: np.ndarray, valid: np.ndarray, window: int, min_obs: int) -> np.ndarray:
    """Causal trailing rolling sum along axis 0 ignoring invalid entries; NaN if count < min_obs."""
    T, N = arr.shape
    a0 = np.where(valid, arr, 0.0).astype(np.float64, copy=False)
    v0 = valid.astype(np.int32, copy=False)
    cs_a = np.vstack([np.zeros((1, N), dtype=np.float64), np.cumsum(a0, axis=0)])
    cs_v = np.vstack([np.zeros((1, N), dtype=np.int32), np.cumsum(v0, axis=0)])
    idx_hi = np.arange(1, T + 1)
    idx_lo = np.maximum(0, idx_hi - window)
    s = cs_a[idx_hi] - cs_a[idx_lo]
    c = cs_v[idx_hi] - cs_v[idx_lo]
    out = np.full((T, N), np.nan, dtype=np.float64)
    ok = c >= min_obs
    out[ok] = s[ok]
    return out


def _rolling_std_valid(arr: np.ndarray, valid: np.ndarray, window: int, min_obs: int) -> np.ndarray:
    """Causal trailing rolling sample std (ddof=1) along axis 0 ignoring invalid entries."""
    T, N = arr.shape
    a0 = np.where(valid, arr, 0.0).astype(np.float64, copy=False)
    a2 = a0 * a0
    v0 = valid.astype(np.int32, copy=False)
    cs_a = np.vstack([np.zeros((1, N), dtype=np.float64), np.cumsum(a0, axis=0)])
    cs_a2 = np.vstack([np.zeros((1, N), dtype=np.float64), np.cumsum(a2, axis=0)])
    cs_v = np.vstack([np.zeros((1, N), dtype=np.int32), np.cumsum(v0, axis=0)])
    idx_hi = np.arange(1, T + 1)
    idx_lo = np.maximum(0, idx_hi - window)
    s = cs_a[idx_hi] - cs_a[idx_lo]
    s2 = cs_a2[idx_hi] - cs_a2[idx_lo]
    c = cs_v[idx_hi] - cs_v[idx_lo]
    out = np.full((T, N), np.nan, dtype=np.float64)
    ok = c >= max(min_obs, 2)
    cf = c[ok].astype(np.float64)
    var = np.maximum((s2[ok] - (s[ok] * s[ok]) / cf) / (cf - 1.0), 0.0)
    out[ok] = np.sqrt(var)
    return out


def compute_daily_block_d_arrays(
    ret: np.ndarray,
    valid: np.ndarray,
    ind_id: np.ndarray,
    amount: np.ndarray | None = None,
    *,
    win_far: int = BETA_WIN_FAR,
    win_near: int = BETA_WIN_NEAR,
    min_obs: int = BETA_MIN_OBS,
    ridge_k: float = RIDGE_PRIOR_K,
    min_peers: int = MIN_IND_PEERS,
) -> dict[str, np.ndarray]:
    """Core vectorized causal daily factor decomposition & 16 daily Block D features.

    Parameters
    ----------
    ret : (T, N) float64
        Contiguous 1-day split-adjusted returns (`NaN` or ignored where `~valid`).
    valid : (T, N) bool
        True iff stock j is eligible, non-suspect, and has contiguous tradable `ret[t, j]`.
    ind_id : (T, N) int32
        PIT industry code ID at day t (`-1` for NULL industry -> market-only fallback; NEVER pooled).
    amount : (T, N) float64 | None
        Daily turnover amount (for `mkt_amt_z` in `mkt_state`; optional in unit tests).

    Returns
    -------
    dict with:
      - `daily_d`: (T, N, 16) float32 matching `DAILY_D_NAMES`
      - `beta_m`: (T, N) float32 lagged daily market beta (also used by intraday Block D5)
      - `beta_i`: (T, N) float32 lagged daily industry beta
      - `resid`: (T, N) float32 strictly out-of-sample daily residual `e_s`
      - `mkt_ret`: (T,) float64 daily EW market return `m_s`
      - `mkt_state`: (T, 6) float32 matching `MKT_STATE_NAMES`
    """
    T, N = ret.shape
    v_bool = valid.astype(bool, copy=False) & np.isfinite(ret)
    r_clean = np.where(v_bool, ret, 0.0).astype(np.float64)
    v_f = v_bool.astype(np.float64)

    # Daily EW market return m_s (strictly over valid rows)
    v_cnt_day = v_f.sum(axis=1)
    mkt_ret = np.where(v_cnt_day > 0, r_clean.sum(axis=1) / np.maximum(v_cnt_day, 1.0), np.nan)
    m_clean = np.where(np.isfinite(mkt_ret), mkt_ret, 0.0)

    # Outputs computed day-by-day using day-s PIT membership applied over [s-win_far, s]
    beta_m = np.full((T, N), np.nan, dtype=np.float64)
    beta_i = np.full((T, N), np.nan, dtype=np.float64)
    ind_loo_day = np.full((T, N), np.nan, dtype=np.float64)  # contemporaneous LOO peer return on day s
    ind_exc_day = np.full((T, N), np.nan, dtype=np.float64)  # ind_{-j,s} - m_s (0 when NULL/fallback)
    resid = np.full((T, N), np.nan, dtype=np.float64)

    # Also track contemporaneous sign agreement inputs per day
    sign_agree_day = np.full((T, N), np.nan, dtype=np.float64)

    # Pre-check max possible industry ID
    max_ind_all = int(ind_id.max()) if ind_id.size else -1

    for s in range(T):
        g_s = ind_id[s]  # (N,) int32, -1 = NULL
        # Active industries on day s (strictly >= 0; NULLs NEVER pooled)
        valid_g_mask = g_s >= 0
        if valid_g_mask.any():
            uniq_g = np.unique(g_s[valid_g_mask])
            K_s = len(uniq_g)
            # Map raw industry ID -> local 0..K_s-1
            lut = np.full(max_ind_all + 1, -1, dtype=np.int32)
            lut[uniq_g] = np.arange(K_s, dtype=np.int32)
            g_loc = np.where(valid_g_mask, lut[np.maximum(g_s, 0)], -1)
        else:
            K_s = 0
            g_loc = np.full(N, -1, dtype=np.int32)

        # Day-s contemporaneous LOO industry return (for all valid stocks on day s)
        r_s = r_clean[s]
        v_s = v_f[s]
        m_s = mkt_ret[s]
        if K_s > 0:
            # Fast bincount for day s
            pos_g = g_loc >= 0
            g_pos = g_loc[pos_g]
            sum_g_s = np.bincount(g_pos, weights=r_s[pos_g], minlength=K_s)
            cnt_g_s = np.bincount(g_pos, weights=v_s[pos_g], minlength=K_s)
            c_loo_s = np.where(pos_g, cnt_g_s[np.maximum(g_loc, 0)] - v_s, 0.0)
            s_loo_s = np.where(pos_g, sum_g_s[np.maximum(g_loc, 0)] - r_s, 0.0)
            has_peers_s = pos_g & (c_loo_s >= float(min_peers))
            ind_loo_s = np.where(has_peers_s, s_loo_s / np.maximum(c_loo_s, 1.0), m_s)
            ind_exc_s = np.where(has_peers_s, ind_loo_s - m_s, 0.0)
        else:
            has_peers_s = np.zeros(N, dtype=bool)
            ind_loo_s = np.full(N, m_s, dtype=np.float64)
            ind_exc_s = np.zeros(N, dtype=np.float64)

        ind_loo_day[s] = np.where(v_bool[s], ind_loo_s, np.nan)
        ind_exc_day[s] = np.where(v_bool[s], ind_exc_s, np.nan)

        # Daily sign agreement for valid stocks on day s
        if np.isfinite(m_s):
            sr = np.sign(r_s)
            sm = np.sign(m_s)
            si = np.sign(ind_loo_s)
            ag_m = (sr == sm).astype(np.float64)
            ag_i = (sr == si).astype(np.float64)
            ag = np.where(has_peers_s, 0.5 * (ag_m + ag_i), ag_m)
            sign_agree_day[s] = np.where(v_bool[s], ag, np.nan)

        if s > 0 and s % 800 == 0:
            print(f"    [daily Block D] day {s}/{T} (RSS={tree_rss_gib():.2f} GiB)", flush=True)
        # Lagged ridge beta estimation on [s - win_far, s - win_near]
        if s < win_near + min_obs - 1:
            continue
        w_lo = max(0, s - win_far)
        w_hi = s - win_near + 1  # exclusive end so last included day is s - win_near
        W = w_hi - w_lo
        if W < min_obs:
            continue

        R_w = r_clean[w_lo:w_hi]  # (W, N) float64
        V_w = v_f[w_lo:w_hi]      # (W, N) float64
        n_obs = V_w.sum(axis=0)   # (N,)
        active_j = np.flatnonzero(n_obs >= float(min_obs))
        if len(active_j) == 0:
            continue

        m_w = m_clean[w_lo:w_hi].astype(np.float32)  # (W,)
        m_var = float(np.var(m_w))
        lam_m = ridge_k * max(m_var, 1e-6)

        # Compute S_ind (W, K_s) and C_ind (W, K_s) in float32 via BLAS matmul (exact up to 1e-7, 4x faster)
        if K_s > 0:
            M_s = np.zeros((N, K_s), dtype=np.float32)
            nz_idx = np.flatnonzero(g_loc >= 0)
            M_s[nz_idx, g_loc[nz_idx]] = 1.0
            S_ind = R_w.astype(np.float32, copy=False) @ M_s  # (W, K_s)
            C_ind = V_w.astype(np.float32, copy=False) @ M_s  # (W, K_s)
        else:
            S_ind = np.zeros((W, 0), dtype=np.float32)
            C_ind = np.zeros((W, 0), dtype=np.float32)

        # Extract active stocks in float32 for fast vectorized reductions (3x3 solve in float64)
        R_a = R_w[:, active_j].astype(np.float32)
        V_a = V_w[:, active_j].astype(np.float32)
        g_a = g_loc[active_j]
        n_a = n_obs[active_j]

        m_col = m_w[:, None]
        sum_y = R_a.sum(axis=0, dtype=np.float64)
        sum_m = (m_w @ V_a).astype(np.float64)
        sum_mm = ((m_w * m_w) @ V_a).astype(np.float64)
        sum_my = (m_w @ R_a).astype(np.float64)

        has_g = g_a >= 0
        bm_a = np.full(len(active_j), np.nan, dtype=np.float64)
        bi_a = np.zeros(len(active_j), dtype=np.float64)

        if has_g.any() and K_s > 0:
            idx_2f = np.flatnonzero(has_g)
            g_2f = g_a[idx_2f]
            V_2f = V_a[:, idx_2f]
            R_2f = R_a[:, idx_2f]
            c_loo_w = C_ind[:, g_2f] - V_2f
            s_loo_w = S_ind[:, g_2f] - R_2f
            ok_peer_w = (c_loo_w >= float(min_peers)) & (V_2f > 0.5)
            n_peer_obs = ok_peer_w.sum(axis=0)

            use_2f = n_peer_obs >= min_obs
            if use_2f.any():
                sub = idx_2f[use_2f]
                if use_2f.all():
                    R_u, ok_p, c_u, s_u = R_2f, ok_peer_w, c_loo_w, s_loo_w
                else:
                    R_u = R_2f[:, use_2f]
                    ok_p = ok_peer_w[:, use_2f]
                    c_u = c_loo_w[:, use_2f]
                    s_u = s_loo_w[:, use_2f]
                x_ind = np.where(ok_p, s_u / np.maximum(c_u, np.float32(1.0)) - m_col, np.float32(0.0))
                xi_var = float(np.mean(x_ind[ok_p].astype(np.float64) ** 2)) if ok_p.any() else 1e-4
                lam_i = ridge_k * max(xi_var, 1e-6)

                sum_x = x_ind.sum(axis=0, dtype=np.float64)
                sum_xx = (x_ind * x_ind).sum(axis=0, dtype=np.float64)
                sum_mx = (m_w @ x_ind).astype(np.float64)
                sum_xy = (R_u * x_ind).sum(axis=0, dtype=np.float64)

                nu = n_a[sub]
                sm_u = sum_m[sub]
                smm_u = sum_mm[sub]
                sy_u = sum_y[sub]
                smy_u = sum_my[sub]

                A_mat = np.empty((len(sub), 3, 3), dtype=np.float64)
                A_mat[:, 0, 0] = nu
                A_mat[:, 0, 1] = sm_u
                A_mat[:, 0, 2] = sum_x
                A_mat[:, 1, 0] = sm_u
                A_mat[:, 1, 1] = smm_u + lam_m
                A_mat[:, 1, 2] = sum_mx
                A_mat[:, 2, 0] = sum_x
                A_mat[:, 2, 1] = sum_mx
                A_mat[:, 2, 2] = sum_xx + lam_i

                b_vec = np.empty((len(sub), 3), dtype=np.float64)
                b_vec[:, 0] = sy_u
                b_vec[:, 1] = smy_u + lam_m * 1.0
                b_vec[:, 2] = sum_xy + lam_i * 1.0

                sol = np.linalg.solve(A_mat, b_vec[..., None])[..., 0]
                bm_a[sub] = np.clip(sol[:, 1], BETA_CLIP[0], BETA_CLIP[1])
                bi_a[sub] = np.clip(sol[:, 2], BETA_CLIP[0], BETA_CLIP[1])

        # 1-factor market-only fallback for NULL industry or insufficient peers
        need_1f = np.isnan(bm_a)
        if need_1f.any():
            sub1 = np.flatnonzero(need_1f)
            nu = n_a[sub1]
            sm_u = sum_m[sub1]
            smm_u = sum_mm[sub1]
            sy_u = sum_y[sub1]
            smy_u = sum_my[sub1]
            # 2x2 closed-form solve: [nu, sm; sm, smm + lam_m] [a; b] = [sy; smy + lam_m]
            det = nu * (smm_u + lam_m) - sm_u * sm_u
            b1 = (nu * (smy_u + lam_m) - sm_u * sy_u) / np.maximum(det, 1e-12)
            bm_a[sub1] = np.clip(b1, BETA_CLIP[0], BETA_CLIP[1])
            bi_a[sub1] = 0.0

        beta_m[s, active_j] = bm_a
        beta_i[s, active_j] = bi_a

        # Out-of-sample daily residual e_s = r_s - beta_m * m_s - beta_i * (ind_{-j,s} - m_s)
        # Intercept is NOT subtracted!
        if np.isfinite(m_s):
            ok_e = v_bool[s] & np.isfinite(beta_m[s])
            resid[s, ok_e] = (
                r_s[ok_e]
                - beta_m[s, ok_e] * m_s
                - beta_i[s, ok_e] * ind_exc_s[ok_e]
            )

    # --- Assemble 16 Daily Block D Features ---
    e_valid = np.isfinite(resid)
    e_sum_5 = _rolling_sum_valid(resid, e_valid, 5, min_obs=3)
    e_sum_20 = _rolling_sum_valid(resid, e_valid, 20, min_obs=10)
    e_sum_60 = _rolling_sum_valid(resid, e_valid, 60, min_obs=30)

    idio_vol_20 = _rolling_std_valid(resid, e_valid, 20, min_obs=10)
    idio_vol_60 = _rolling_std_valid(resid, e_valid, 60, min_obs=30)
    tot_vol_20 = _rolling_std_valid(ret, v_bool, 20, min_obs=10)

    d_res_mom_5 = e_sum_5 / (idio_vol_20 * math.sqrt(5.0) + EPS)
    d_res_mom_20 = e_sum_20 / (idio_vol_20 * math.sqrt(20.0) + EPS)
    d_res_mom_60 = e_sum_60 / (idio_vol_60 * math.sqrt(60.0) + EPS)
    d_idio_vol_ratio_20 = idio_vol_20 / (tot_vol_20 + EPS)

    # Market cumulative moves m_5, m_20 (1D -> broadcast)
    m_v1 = np.isfinite(mkt_ret)[:, None]
    m_5 = _rolling_sum_valid(mkt_ret[:, None], m_v1, 5, min_obs=3)[:, 0]
    m_20 = _rolling_sum_valid(mkt_ret[:, None], m_v1, 20, min_obs=10)[:, 0]

    d_beta_mkt_5 = (beta_m - 1.0) * m_5[:, None]
    d_beta_mkt_20 = (beta_m - 1.0) * m_20[:, None]

    ind_exc_valid = np.isfinite(ind_exc_day)
    d_ind_rel_mkt_5 = _rolling_sum_valid(ind_exc_day, ind_exc_valid, 5, min_obs=3)
    d_ind_rel_mkt_20 = _rolling_sum_valid(ind_exc_day, ind_exc_valid, 20, min_obs=10)

    stk_rel_ind_day = np.where(v_bool & np.isfinite(ind_loo_day), ret - ind_loo_day, np.nan)
    sri_valid = np.isfinite(stk_rel_ind_day)
    d_stk_rel_ind_5 = _rolling_sum_valid(stk_rel_ind_day, sri_valid, 5, min_obs=3)
    d_stk_rel_ind_20 = _rolling_sum_valid(stk_rel_ind_day, sri_valid, 20, min_obs=10)

    # Bounded own-move share in [0, 1]
    denom_own = (
        np.abs(e_sum_5)
        + np.abs(beta_m * m_5[:, None])
        + np.abs(beta_i * d_ind_rel_mkt_5)
        + EPS
    )
    d_own_share_5 = np.abs(e_sum_5) / denom_own

    # 5-day average sign agreement in [0, 1]
    ag_valid = np.isfinite(sign_agree_day)
    ag_sum_5 = _rolling_sum_valid(sign_agree_day, ag_valid, 5, min_obs=3)
    ag_cnt_5 = _rolling_sum_valid(np.ones((T, N), dtype=np.float64), ag_valid, 5, min_obs=3)
    d_sign_agree_5 = ag_sum_5 / np.maximum(ag_cnt_5, 1.0)

    daily_d = np.stack(
        [
            d_res_mom_5,
            d_res_mom_20,
            d_res_mom_60,
            d_beta_mkt_5,
            d_beta_mkt_20,
            d_ind_rel_mkt_5,
            d_ind_rel_mkt_20,
            d_stk_rel_ind_5,
            d_stk_rel_ind_20,
            idio_vol_20,
            idio_vol_60,
            d_idio_vol_ratio_20,
            beta_m,
            beta_i,
            d_own_share_5,
            d_sign_agree_5,
        ],
        axis=-1,
    ).astype(np.float32)

    # --- Causal 6-scalar mkt_state (for secondary Context-only arm) ---
    mkt_ew_vol20 = _rolling_std_valid(mkt_ret[:, None], m_v1, 20, min_obs=10)[:, 0]
    mkt_cs_disp = np.full(T, np.nan, dtype=np.float64)
    mkt_breadth = np.full(T, np.nan, dtype=np.float64)
    mkt_tot_amt = np.full(T, np.nan, dtype=np.float64)
    for s in range(T):
        ok_s = v_bool[s]
        if ok_s.sum() >= 20:
            rv = ret[s, ok_s]
            mkt_cs_disp[s] = float(np.std(rv, ddof=1))
            mkt_breadth[s] = float(np.mean(rv > 0.0))
            if amount is not None:
                av = amount[s, ok_s]
                mkt_tot_amt[s] = float(np.nansum(av))
    log_amt = np.where(np.isfinite(mkt_tot_amt) & (mkt_tot_amt > 0), np.log(mkt_tot_amt), np.nan)
    la_v = np.isfinite(log_amt)[:, None]
    la_sum = _rolling_sum_valid(log_amt[:, None], la_v, 60, min_obs=20)[:, 0]
    la_cnt = _rolling_sum_valid(np.ones((T, 1)), la_v, 60, min_obs=20)[:, 0]
    la_mu = la_sum / np.maximum(la_cnt, 1.0)
    la_sd = _rolling_std_valid(log_amt[:, None], la_v, 60, min_obs=20)[:, 0]
    mkt_amt_z = (log_amt - la_mu) / (la_sd + EPS)

    mkt_state = np.column_stack(
        [mkt_ew_vol20, mkt_cs_disp, mkt_breadth, mkt_amt_z, m_5, m_20]
    ).astype(np.float32)

    return {
        "daily_d": daily_d,
        "beta_m": beta_m.astype(np.float32),
        "beta_i": beta_i.astype(np.float32),
        "resid": resid.astype(np.float32),
        "mkt_ret": mkt_ret,
        "mkt_state": mkt_state,
    }


def _month_utc_ms_bounds(year: int, month: int) -> tuple[int, int]:
    """Return UTC epoch-ms `[lo, hi)` covering `[year-month-01 00:00 CST, next_month-01 00:00 CST)`."""
    tz_cst = dt.timezone(dt.timedelta(hours=8))
    d0 = dt.datetime(year, month, 1, 0, 0, 0, tzinfo=tz_cst)
    last_day = calendar.monthrange(year, month)[1]
    d1 = dt.datetime(year, month, last_day, 23, 59, 59, tzinfo=tz_cst) + dt.timedelta(seconds=1)
    return int(d0.timestamp() * 1000), int(d1.timestamp() * 1000)


def compute_intraday_year(
    year: int,
    minute_path: Path,
    beta_m_df: pl.DataFrame,
    *,
    min_bars_rv: int = 20,
    min_mkt_stocks: int = 100,
) -> pl.DataFrame:
    """Stream ONE year of 1-minute data month-by-month -> 5-min bars (09:35..14:55) -> 2 intraday Block D features.

    Strictly drops 09:30 (mod==570) and 14:56..15:00 (mod>895), filters volume > 0, and sets
    `d_intra_res_tail_1430_1455 = NaN` on circuit-breaker days (2016-01-04, 2016-01-07).
    """
    month_frames: list[pl.DataFrame] = []
    cb_list = list(CB_DAYS)

    for m in range(1, 13):
        ts_lo, ts_hi = _month_utc_ms_bounds(year, m)
        # Stream only needed columns for this month
        b5 = (
            pl.scan_parquet(minute_path)
            .filter((pl.col("ts") >= ts_lo) & (pl.col("ts") < ts_hi) & (pl.col("volume") > 0))
            .select(["ts", "symbol", "close", "volume"])
            .with_columns(
                pl.from_epoch(pl.col("ts").cast(pl.Int64) + pl.lit(28_800_000), time_unit="ms").alias("_dt")
            )
            .with_columns(
                pl.col("_dt").dt.date().alias("date"),
                (pl.col("_dt").dt.hour().cast(pl.Int32) * 60 + pl.col("_dt").dt.minute().cast(pl.Int32)).alias("mod"),
            )
            .filter(
                (pl.col("date") <= pl.lit(MAX_DATE))
                & (pl.col("mod").is_between(571, 690) | pl.col("mod").is_between(781, 895))
            )
            .with_columns(
                # Map 09:31..11:30 -> bins 0..23 (ending 09:35..11:30), 13:01..14:55 -> bins 24..46 (ending 13:05..14:55)
                pl.when(pl.col("mod") <= 690)
                .then((pl.col("mod") - 571) // 5)
                .otherwise(24 + (pl.col("mod") - 781) // 5)
                .cast(pl.Int16)
                .alias("bar5")
            )
            .sort(["symbol", "date", "mod"])
            .group_by(["symbol", "date", "bar5"])
            .agg(pl.col("close").last().alias("c5"))
            .collect(engine="streaming")
        )
        if b5.height == 0:
            continue

        assert b5["date"].max() <= MAX_DATE, f"Intraday date cap exceeded in {year}-{m:02d}"

        # 5-min close-to-close return across consecutive active bars within stock-day
        b5 = b5.sort(["symbol", "date", "bar5"]).with_columns(
            pl.col("c5").shift(1).over(["symbol", "date"]).alias("c5_prev"),
            pl.col("bar5").shift(1).over(["symbol", "date"]).alias("bar5_prev"),
        )
        b5 = b5.with_columns(
            pl.when(
                (pl.col("bar5") == pl.col("bar5_prev") + 1)
                & (pl.col("c5_prev") > 0)
                & (pl.col("c5") > 0)
            )
            .then((pl.col("c5") / pl.col("c5_prev") - 1.0).clip(-0.20, 0.20))
            .otherwise(None)
            .alias("r5m")
        )

        # Contemporaneous EW market 5-min return (only bars with >= min_mkt_stocks active stocks)
        mkt5 = (
            b5.filter(pl.col("r5m").is_not_null())
            .group_by(["date", "bar5"])
            .agg(
                pl.col("r5m").mean().alias("m5m"),
                pl.len().alias("n_mkt"),
            )
            .filter(pl.col("n_mkt") >= min_mkt_stocks)
            .select(["date", "bar5", "m5m"])
        )

        bm_yr_m = beta_m_df.filter(
            (pl.col("date").dt.year() == year) & (pl.col("date").dt.month() == m)
        )

        # Join m5m and lagged daily beta_m -> residual RV
        b5_rv = (
            b5.join(mkt5, on=["date", "bar5"], how="inner")
            .join(bm_yr_m, on=["symbol", "date"], how="inner")
            .filter(pl.col("r5m").is_not_null() & pl.col("d_beta_m").is_finite())
            .with_columns((pl.col("r5m") - pl.col("d_beta_m") * pl.col("m5m")).pow(2).alias("e5m_sq"))
            .group_by(["symbol", "date"])
            .agg(
                pl.col("e5m_sq").sum().sqrt().alias("d_intra_res_rv"),
                pl.len().alias("n_rv_bars"),
            )
            .with_columns(
                pl.when(pl.col("n_rv_bars") >= min_bars_rv)
                .then(pl.col("d_intra_res_rv"))
                .otherwise(None)
                .cast(pl.Float32)
                .alias("d_intra_res_rv")
            )
            .select(["symbol", "date", "d_intra_res_rv"])
        )

        # Residual 14:30..14:55 tail move: bar5=41 is 14:26..14:30 (close at 14:30), bar5=46 is 14:51..14:55 (close at 14:55)
        tail_bars = (
            b5.filter(pl.col("bar5").is_in([41, 46]) & (~pl.col("date").is_in(cb_list)))
            .group_by(["symbol", "date"])
            .agg(
                pl.col("c5").filter(pl.col("bar5") == 41).first().alias("c_1430"),
                pl.col("c5").filter(pl.col("bar5") == 46).first().alias("c_1455"),
            )
            .filter(pl.col("c_1430").is_not_null() & pl.col("c_1455").is_not_null() & (pl.col("c_1430") > 0))
            .with_columns((pl.col("c_1455") / pl.col("c_1430") - 1.0).clip(-0.20, 0.20).alias("r_tail"))
        )
        mkt_tail = (
            tail_bars.group_by("date")
            .agg(pl.col("r_tail").mean().alias("m_tail"), pl.len().alias("n_tail_mkt"))
            .filter(pl.col("n_tail_mkt") >= min_mkt_stocks)
            .select(["date", "m_tail"])
        )
        b5_tail = (
            tail_bars.join(mkt_tail, on="date", how="inner")
            .join(bm_yr_m, on=["symbol", "date"], how="inner")
            .filter(pl.col("d_beta_m").is_finite())
            .with_columns(
                (pl.col("r_tail") - pl.col("d_beta_m") * pl.col("m_tail"))
                .cast(pl.Float32)
                .alias("d_intra_res_tail_1430_1455")
            )
            .select(["symbol", "date", "d_intra_res_tail_1430_1455"])
        )

        m_out = b5_rv.join(b5_tail, on=["symbol", "date"], how="full", coalesce=True)
        month_frames.append(m_out)
        del b5, mkt5, b5_rv, tail_bars, mkt_tail, b5_tail
        gc.collect()

    if not month_frames:
        return pl.DataFrame(
            schema={"symbol": pl.Utf8, "date": pl.Date, "d_intra_res_rv": pl.Float32, "d_intra_res_tail_1430_1455": pl.Float32}
        )
    return pl.concat(month_frames, how="vertical")


def load_combined_daily_inputs(paths: dict[str, Path]) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Load combined 2011–2024 daily panel & aligned meta index (ZERO labels read!).

    Returns
    -------
    aligned_keys : (11,923,160, 4) DataFrame `(row_idx, symbol, date, eligible)` matching
        `[meta_2011_2021 ; meta_2020_2024[date >= 2022-01-01]]` row-for-row.
    panel_all : DataFrame `(symbol, date, close, factor, amount, suspect_action, eligible, sw_l1)`
        strictly `<= 2024-12-31`.
    """
    m11 = (
        pl.scan_parquet(paths["meta_11_21"])
        .select(["symbol", "date", "eligible", "sw_l1"])
        .filter(pl.col("date") <= dt.date(2021, 12, 31))
        .collect()
    )
    m22 = (
        pl.scan_parquet(paths["meta_20_24"])
        .select(["symbol", "date", "eligible", "sw_l1"])
        .filter((pl.col("date") >= dt.date(2022, 1, 1)) & (pl.col("date") <= MAX_DATE))
        .collect()
    )
    meta_all = pl.concat([m11, m22], how="vertical").with_row_index("_row_idx")
    assert meta_all["date"].max() <= MAX_DATE

    p11 = (
        pl.scan_parquet(paths["panel_11_21"])
        .select([
            "symbol",
            "date",
            pl.col("close").cast(pl.Float64),
            pl.col("factor").cast(pl.Float64),
            pl.col("amount").cast(pl.Float64),
            pl.col("suspect_action").fill_null(False).cast(pl.Boolean),
        ])
        .filter(pl.col("date") <= dt.date(2021, 12, 31))
        .collect()
    )
    p22 = (
        pl.scan_parquet(paths["panel_20_24"])
        .select([
            "symbol",
            "date",
            pl.col("close").cast(pl.Float64),
            pl.col("factor").cast(pl.Float64),
            pl.col("amount").cast(pl.Float64),
            pl.col("suspect_action").fill_null(False).cast(pl.Boolean),
        ])
        .filter((pl.col("date") >= dt.date(2022, 1, 1)) & (pl.col("date") <= MAX_DATE))
        .collect()
    )
    panel_all = pl.concat([p11, p22], how="vertical")
    assert panel_all["date"].max() <= MAX_DATE

    joined = meta_all.join(panel_all, on=["symbol", "date"], how="left")
    assert joined.height == meta_all.height, "Row count mismatch on meta-panel join!"
    return meta_all.select(["_row_idx", "symbol", "date", "eligible"]), joined


def build_daily_panel_matrices(joined: pl.DataFrame) -> dict[str, Any]:
    """Pivot `joined` into dense `(T, N)` matrices and compute contiguous tradable `ret`."""
    dates = sorted(joined["date"].unique().to_list())
    syms = sorted(joined["symbol"].unique().to_list())
    T, N = len(dates), len(syms)
    did = {d: i for i, d in enumerate(dates)}
    sid = {s: j for j, s in enumerate(syms)}

    sw_vals = sorted([v for v in joined["sw_l1"].unique().to_list() if v is not None])
    gid = {v: k for k, v in enumerate(sw_vals)}

    t_idx = joined["date"].replace_strict(did, return_dtype=pl.Int32).to_numpy()
    s_idx = joined["symbol"].replace_strict(sid, return_dtype=pl.Int32).to_numpy()
    g_idx = (
        joined["sw_l1"]
        .replace_strict(gid, default=-1, return_dtype=pl.Int32)
        .fill_null(-1)
        .to_numpy()
    )

    adj_c = np.full((T, N), np.nan, dtype=np.float64)
    amt = np.zeros((T, N), dtype=np.float64)
    elig = np.zeros((T, N), dtype=bool)
    susp = np.zeros((T, N), dtype=bool)
    ind_id = np.full((T, N), -1, dtype=np.int32)

    c_arr = joined["close"].to_numpy()
    f_arr = joined["factor"].to_numpy()
    adj_c[t_idx, s_idx] = c_arr * f_arr
    amt[t_idx, s_idx] = np.nan_to_num(joined["amount"].to_numpy(), nan=0.0)
    elig[t_idx, s_idx] = joined["eligible"].fill_null(False).to_numpy()
    susp[t_idx, s_idx] = joined["suspect_action"].fill_null(False).to_numpy()
    ind_id[t_idx, s_idx] = g_idx

    # Contiguous tradable 1-day return: requires amount>0 on both t-1 and t (halts/resumptions excluded!)
    ret = np.full((T, N), np.nan, dtype=np.float64)
    prev_ok = (amt[:-1] > 0.0) & np.isfinite(adj_c[:-1]) & (adj_c[:-1] > 0.0)
    cur_ok = (amt[1:] > 0.0) & np.isfinite(adj_c[1:]) & (adj_c[1:] > 0.0)
    both_ok = prev_ok & cur_ok
    r_raw = np.full((T - 1, N), np.nan, dtype=np.float64)
    r_raw[both_ok] = adj_c[1:][both_ok] / adj_c[:-1][both_ok] - 1.0
    # Guard extreme unflagged corporate-action jumps (> +-35% daily)
    valid = np.zeros((T, N), dtype=bool)
    ret[1:] = r_raw
    valid[1:] = both_ok & elig[1:] & (~susp[1:]) & np.isfinite(r_raw) & (np.abs(r_raw) <= 0.35)

    return {
        "dates": dates,
        "syms": syms,
        "t_idx": t_idx,
        "s_idx": s_idx,
        "ret": ret,
        "valid": valid,
        "ind_id": ind_id,
        "amount": amt,
        "elig": elig,
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Build 2011–2024 Block D (18 features) & mkt_state for L7 NOISE.")
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--profile-year", type=int, default=None, help="Profile daily + ONE minute year only (e.g. 2016) and exit.")
    ap.add_argument("--skip-existing-intra", action="store_true", help="Reuse existing per-year intraday parquet checkpoints.")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    paths = resolve_noise_paths(args.data_root)
    cache_dir = paths["root"] / "research_reframe" / "l7" / "noise" / "cache"
    intra_dir = cache_dir / "intra_by_year"
    intra_dir.mkdir(parents=True, exist_ok=True)

    print("[NOISE Build] Loading combined 2011–2024 daily panel (ZERO labels)...", flush=True)
    aligned_keys, joined = load_combined_daily_inputs(paths)
    mats = build_daily_panel_matrices(joined)
    del joined
    gc.collect()
    print(f"  loaded T={len(mats['dates'])} days x N={len(mats['syms'])} syms ({time.perf_counter()-t0:.1f}s, RSS={tree_rss_gib():.2f} GiB)", flush=True)

    t_d0 = time.perf_counter()
    daily_res = compute_daily_block_d_arrays(
        mats["ret"], mats["valid"], mats["ind_id"], mats["amount"]
    )
    t_daily = time.perf_counter() - t_d0
    print(f"[NOISE Build] Daily Block D (16 feats) + mkt_state (6 feats) done in {t_daily:.1f}s (RSS={tree_rss_gib():.2f} GiB)", flush=True)

    # Save mkt_state_2011_2024.parquet
    mkt_df = pl.DataFrame(
        {"date": mats["dates"], **{nm: daily_res["mkt_state"][:, k] for k, nm in enumerate(MKT_STATE_NAMES)}}
    )
    assert mkt_df["date"].max() <= MAX_DATE

    # Build slim beta_m DataFrame for intraday join
    t_idx = mats["t_idx"]
    s_idx = mats["s_idx"]
    beta_m_col = daily_res["beta_m"][t_idx, s_idx]
    beta_m_df = aligned_keys.select(["symbol", "date"]).with_columns(
        pl.Series("d_beta_m", beta_m_col, dtype=pl.Float32)
    ).filter(pl.col("d_beta_m").is_finite())

    fmap = explicit_minute_files(paths["root"])

    if args.profile_year is not None:
        yr = int(args.profile_year)
        t_y0 = time.perf_counter()
        df_y = compute_intraday_year(yr, fmap[yr], beta_m_df)
        dt_y = time.perf_counter() - t_y0
        cb_chk = {}
        if yr == 2016:
            for cbd in CB_DAYS:
                sub = df_y.filter(pl.col("date") == cbd)
                cb_chk[str(cbd)] = {
                    "rows": sub.height,
                    "nonnull_rv": int(sub["d_intra_res_rv"].is_not_null().sum()),
                    "nonnull_tail": int(sub["d_intra_res_tail_1430_1455"].is_not_null().sum()),
                }
        print(
            f"[PROFILE year={yr}] intraday={dt_y:.1f}s, daily_all14y={t_daily:.1f}s, "
            f"rows={df_y.height:,}, nonnull_rv={int(df_y['d_intra_res_rv'].is_not_null().sum()):,}, "
            f"nonnull_tail={int(df_y['d_intra_res_tail_1430_1455'].is_not_null().sum()):,}, "
            f"cb={cb_chk}, RSS={tree_rss_gib():.2f} GiB",
            flush=True,
        )
        return

    # Save mkt_state & daily Block D into final float32 array (11,923,160 x 18)
    mkt_path = cache_dir / "mkt_state_2011_2024.parquet"
    mkt_df.write_parquet(mkt_path, compression="zstd")

    N_rows = aligned_keys.height
    X_d = np.full((N_rows, len(BLOCK_D_NAMES)), np.nan, dtype=np.float32)
    X_d[:, :16] = daily_res["daily_d"][t_idx, s_idx, :]
    del daily_res
    gc.collect()

    # Stream intraday year-by-year with disk checkpointing
    intra_parts: list[pl.DataFrame] = []
    for yr in ALLOWED_YEARS:
        ckpt_p = intra_dir / f"intra_{yr}.parquet"
        if args.skip_existing_intra and ckpt_p.exists():
            df_y = pl.read_parquet(ckpt_p)
            print(f"  [Intra {yr}] loaded ckpt ({df_y.height:,} rows)", flush=True)
        else:
            t_y0 = time.perf_counter()
            df_y = compute_intraday_year(yr, fmap[yr], beta_m_df)
            assert df_y["date"].max() <= MAX_DATE if df_y.height else True
            df_y.write_parquet(ckpt_p, compression="zstd")
            print(
                f"  [Intra {yr}] {df_y.height:,} rows in {time.perf_counter()-t_y0:.1f}s "
                f"(RSS={tree_rss_gib():.2f} GiB)",
                flush=True,
            )
        intra_parts.append(df_y)

    intra_all = pl.concat(intra_parts, how="vertical")
    del intra_parts, beta_m_df
    gc.collect()

    # Align intraday 2 columns onto aligned_keys exact row order
    joined_intra = aligned_keys.select(["_row_idx", "symbol", "date"]).join(
        intra_all, on=["symbol", "date"], how="left"
    ).sort("_row_idx")
    assert joined_intra.height == N_rows
    X_d[:, 16] = joined_intra["d_intra_res_rv"].to_numpy().astype(np.float32)
    X_d[:, 17] = joined_intra["d_intra_res_tail_1430_1455"].to_numpy().astype(np.float32)

    x_path = cache_dir / "x_block_d_2011_2024.npy"
    np.save(x_path, X_d)

    # Zero-label coverage & regime-continuity diagnostics (Opus B5: SH/SZ around 2018-08 + CB days)
    el_mask = aligned_keys["eligible"].to_numpy().astype(bool)
    yrs_arr = aligned_keys["date"].dt.year().to_numpy()
    dates_arr = aligned_keys["date"].to_numpy()
    is_sh = aligned_keys["symbol"].str.ends_with(".XSHG").to_numpy()

    cov_by_year: dict[str, dict[str, float]] = {}
    for yr in ALLOWED_YEARS:
        ym = el_mask & (yrs_arr == yr)
        if ym.any():
            cov_by_year[str(yr)] = {
                nm: round(float(np.isfinite(X_d[ym, k]).mean() * 100.0), 2)
                for k, nm in enumerate(BLOCK_D_NAMES)
            }

    sh_sz_check: dict[str, Any] = {}
    for yr in (2017, 2018, 2019, 2020):
        sh_sz_check[str(yr)] = {}
        for ex_lbl, ex_m in (("SH", is_sh), ("SZ", ~is_sh)):
            m_ex = el_mask & (yrs_arr == yr) & ex_m
            rv_v = X_d[m_ex, 16]
            tl_v = X_d[m_ex, 17]
            rv_v = rv_v[np.isfinite(rv_v)]
            tl_v = tl_v[np.isfinite(tl_v)]
            sh_sz_check[str(yr)][ex_lbl] = {
                "rv_mean": round(float(np.mean(rv_v)), 5) if len(rv_v) else None,
                "rv_sd": round(float(np.std(rv_v)), 5) if len(rv_v) else None,
                "tail_mean": round(float(np.mean(tl_v)), 5) if len(tl_v) else None,
                "tail_sd": round(float(np.std(tl_v)), 5) if len(tl_v) else None,
            }

    cb_verify = {}
    for cbd in CB_DAYS:
        cm = (dates_arr == np.datetime64(cbd)) & el_mask
        cb_verify[str(cbd)] = {
            "n_elig": int(cm.sum()),
            "rv_nonnull": int(np.isfinite(X_d[cm, 16]).sum()),
            "tail_nonnull": int(np.isfinite(X_d[cm, 17]).sum()),
        }

    # SHA-256 of x_block_d_2011_2024.npy
    h = hashlib.sha256()
    with x_path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)

    manifest = {
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "zero_labels": True,
        "hard_date_cap": str(MAX_DATE),
        "n_rows": int(N_rows),
        "n_features": len(BLOCK_D_NAMES),
        "feature_names": list(BLOCK_D_NAMES),
        "mkt_state_names": list(MKT_STATE_NAMES),
        "x_block_d_path": x_path.relative_to(paths["root"]).as_posix(),
        "x_block_d_sha256": h.hexdigest(),
        "x_block_d_mb": round(x_path.stat().st_size / (1024 * 1024), 2),
        "mkt_state_path": mkt_path.relative_to(paths["root"]).as_posix(),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "peak_rss_gib": round(tree_rss_gib(), 3),
        "circuit_breaker_verify": cb_verify,
        "sh_sz_intraday_2017_2020": sh_sz_check,
        "eligible_nonnull_pct_by_year": cov_by_year,
    }
    (cache_dir / "block_d_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"[NOISE Build] DONE in {manifest['elapsed_sec']}s -> {x_path} ({manifest['x_block_d_mb']} MB, "
        f"sha256={manifest['x_block_d_sha256'][:12]}, RSS={manifest['peak_rss_gib']} GiB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
