"""Fair LightGBM comparators on synthetic worlds W0–W11 (§4):
1. `LGBM_89D`: classic rolling price/volume/volatility/rank features + Block D decomposition features
   (market/industry/stock relative moves, residual momentum, idio vol/betas, intraday 5m residuals)
   computed strictly causally on the synthetic panel.
2. `LGBM_plus`: `LGBM_89D` + hand-built rolling features of the extra G1 series (`g1_etf` raw, 5d/20d means,
   and cross-terms with stock size_rank, ret5, ret20), so W4–W6 & W10 compare like with like per Gemini's fairness point.
"""
from __future__ import annotations

import math
from typing import Any

import lightgbm as lgb
import numpy as np


def build_synthetic_lgbm_features(panel: dict[str, Any], *, include_g1_plus: bool = False) -> np.ndarray:
    """Compute strictly causal tabular features (T, N, F) from a synthetic world panel (`adapt_worlds.py`).
    Uses ONLY `<= t` data and `g2_context_mask` (never `loss_mask` or future labels!)."""
    T, N = panel["T"], panel["N"]
    g2 = panel["g2_daily"]          # (T, N, 8): ret_cc, ret_co, ret_oc, hl, close_loc, rr250, amt_z20, cs_size_rank
    ctx = panel["g2_context_mask"]  # (T, N)
    sw = panel["g2_sw_id"]          # (T, N)
    g3 = panel["g3_session"]        # (T, N, 4, 6): p_ret, p_hl, p_vwap_dev, p_vol_sh, p_rv, p_act
    g1_m = panel["g1_macro"]        # (T, 12)
    g1_ind = panel["g1_ind"]        # (T, V_sw, 2)
    g1_etf = panel["g1_etf"]        # (T, E, 3)

    r_cc = np.where(ctx, g2[:, :, 0], 0.0).astype(np.float64)
    r_co = np.where(ctx, g2[:, :, 1], 0.0).astype(np.float64)
    r_oc = np.where(ctx, g2[:, :, 2], 0.0).astype(np.float64)
    hl = np.where(ctx, g2[:, :, 3], 0.0).astype(np.float64)
    cloc = np.where(ctx, g2[:, :, 4], 0.5).astype(np.float64)
    rr250 = np.where(ctx, g2[:, :, 5], 0.5).astype(np.float64)
    amtz = np.where(ctx, g2[:, :, 6], 0.0).astype(np.float64)
    szr = np.where(ctx, g2[:, :, 7], 0.5).astype(np.float64)

    def _roll_sum(x: np.ndarray, w: int) -> np.ndarray:
        cs = np.vstack([np.zeros((1, N), dtype=np.float64), np.cumsum(x, axis=0)])
        hi = np.arange(1, T + 1)
        lo = np.maximum(0, hi - w)
        return cs[hi] - cs[lo]

    def _roll_std(x: np.ndarray, w: int) -> np.ndarray:
        cs1 = np.vstack([np.zeros((1, N), dtype=np.float64), np.cumsum(x, axis=0)])
        cs2 = np.vstack([np.zeros((1, N), dtype=np.float64), np.cumsum(x * x, axis=0)])
        hi = np.arange(1, T + 1)
        lo = np.maximum(0, hi - w)
        cnt = np.maximum(hi - lo, 1)[:, None]
        mu = (cs1[hi] - cs1[lo]) / cnt
        var = np.maximum(0.0, (cs2[hi] - cs2[lo]) / cnt - mu * mu)
        return np.sqrt(var)

    # Classic base features (multi-horizon returns, vol, overnight/intraday, range, liquidity, ranks)
    ret5 = _roll_sum(r_cc, 5)
    ret10 = _roll_sum(r_cc, 10)
    ret20 = _roll_sum(r_cc, 20)
    ret60 = _roll_sum(r_cc, 60)
    vol5 = _roll_std(r_cc, 5)
    vol20 = _roll_std(r_cc, 20)
    vol60 = _roll_std(r_cc, 60)
    ov5 = _roll_sum(r_co, 5)
    oc5 = _roll_sum(r_oc, 5)
    hl5 = _roll_sum(hl, 5) / 5.0
    hl20 = _roll_sum(hl, 20) / 20.0
    amtz5 = _roll_sum(amtz, 5) / 5.0

    # Block D decomposition features: market, industry relative, stock residual, idio vol, intraday 5m residuals
    mkt_r = g1_m[:, 0:1]  # (T, 1)
    ind_r = np.zeros((T, N), dtype=np.float64)
    for t in range(T):
        cids = np.clip(sw[t], 0, g1_ind.shape[1] - 1)
        ind_r[t] = g1_ind[t, cids, 0]
    stk_rel_ind_1 = r_cc - ind_r
    ind_rel_mkt_1 = ind_r - mkt_r

    d_res_mom_5 = _roll_sum(stk_rel_ind_1, 5)
    d_res_mom_20 = _roll_sum(stk_rel_ind_1, 20)
    d_res_mom_60 = _roll_sum(stk_rel_ind_1, 60)
    d_ind_rel_5 = _roll_sum(ind_rel_mkt_1, 5)
    d_ind_rel_20 = _roll_sum(ind_rel_mkt_1, 20)
    d_idio_vol_20 = _roll_std(stk_rel_ind_1, 20)
    d_idio_ratio = d_idio_vol_20 / np.maximum(vol20, 1e-4)
    d_own_share_5 = np.abs(d_res_mom_5) / np.maximum(np.abs(ret5) + 1e-4, 1e-4)

    # Intraday summary features from G3 (matching 89+D's 2 intraday stats: RV + close-session tail)
    d_intra_rv = np.sqrt(np.sum(g3[:, :, :, 4] ** 2, axis=-1))
    d_intra_tail = g3[:, :, 3, 0] - np.mean(g3[:, :, 3, 0], axis=1, keepdims=True)
    # Also include open-session return & close_vwap_dev - open_vwap_dev ONLY in raw intraday summary?
    # Note: classic 89+D has open30 (patch 0 ret), close30 (patch 3 ret), rv, open/close vol share!
    open30 = g3[:, :, 0, 0]
    close30 = g3[:, :, 3, 0]
    open_vsh = g3[:, :, 0, 3]
    close_vsh = g3[:, :, 3, 3]

    feats = [
        r_cc, r_co, r_oc, hl, cloc, rr250, amtz, szr,
        ret5, ret10, ret20, ret60, vol5, vol20, vol60,
        ov5, oc5, hl5, hl20, amtz5,
        d_res_mom_5, d_res_mom_20, d_res_mom_60,
        d_ind_rel_5, d_ind_rel_20, d_idio_vol_20, d_idio_ratio, d_own_share_5,
        d_intra_rv, d_intra_tail, open30, close30, open_vsh, close_vsh,
    ]

    if include_g1_plus:
        # Hand-built rolling features of extra G1 series + stock cross-interactions (fair comparator for W4–W6, W10!)
        E = g1_etf.shape[1]
        for e_i in range(E):
            s0 = g1_etf[:, e_i, 0:1]          # (T, 1)
            s_z = g1_etf[:, e_i, 1:2]         # (T, 1) rolling 20d z-score
            s_5 = np.vstack([np.zeros((1, 1)), np.cumsum(s0, axis=0)])
            hi = np.arange(1, T + 1)
            lo5 = np.maximum(0, hi - 5)
            s_m5 = (s_5[hi] - s_5[lo5]) / np.maximum(hi - lo5, 1)[:, None]
            # Broadcast to (T, N) plus explicit interactions with stock size_rank, ret5, ret20
            b0 = np.broadcast_to(s0, (T, N))
            bz = np.broadcast_to(s_z, (T, N))
            bm5 = np.broadcast_to(s_m5, (T, N))
            feats.extend([b0, bz, bm5, b0 * (szr - 0.5), b0 * ret5, b0 * ret20])

    return np.stack(feats, axis=-1).astype(np.float32)


def run_lgbm_synthetic_walkforward(
    panel: dict[str, Any],
    *,
    include_g1_plus: bool = False,
    monthly_refit: bool = True,
    refit_step: int = 20,
    seed: int = 42,
    n_jobs: int = 8,
    mask_extra_g1_slot0: bool = False,
) -> np.ndarray:
    """Train & predict LightGBM comparator on synthetic panel with exact 6-day label purge (`label_end < t_k`)."""
    panel_use = panel
    if mask_extra_g1_slot0 and include_g1_plus:
        # Zero out slot 0 of g1_etf for W4 ablation check
        panel_use = dict(panel)
        g1e = panel["g1_etf"].copy()
        g1e[:, 0, :] = 0.0
        panel_use["g1_etf"] = g1e

    X_all = build_synthetic_lgbm_features(panel_use, include_g1_plus=include_g1_plus)
    T, N, F = X_all.shape
    y_all = panel["y_hold_resid5"]
    loss_m = panel["loss_mask"]
    ctx_m = panel["g2_context_mask"]
    w_start = panel["warmup_days"]
    t_split = panel["t_split"]

    preds = np.full((T, N), np.nan, dtype=np.float32)
    step = refit_step if monthly_refit else (T - t_split)
    refit_starts = list(range(t_split, T, step))

    for t_k in refit_starts:
        t_next = min(T, t_k + step)
        # Strict 6-day label purge: only training days s with label_end(s) = s + 6 < t_k => s <= t_k - 7!
        tr_end = max(w_start, t_k - 6)
        m_tr = loss_m[w_start:tr_end] & np.isfinite(y_all[w_start:tr_end])
        if m_tr.sum() < 100:
            continue
        X_tr = X_all[w_start:tr_end][m_tr]
        y_tr = y_all[w_start:tr_end][m_tr]

        # Rank-normalize target per training day (matches real L1 y_rank5 convention)
        y_rank = np.zeros_like(y_tr, dtype=np.float32)
        pos = 0
        for d in range(w_start, tr_end):
            md = loss_m[d] & np.isfinite(y_all[d])
            cnt = int(md.sum())
            if cnt > 1:
                yv = y_all[d, md]
                ord_ = np.argsort(yv, kind="mergesort")
                rk = np.empty(cnt, dtype=np.float32)
                rk[ord_] = np.linspace(-1.0, 1.0, cnt, dtype=np.float32)
                y_rank[pos : pos + cnt] = rk
            pos += cnt

        model = lgb.LGBMRegressor(
            n_estimators=120,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=40,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=5.0,
            random_state=seed,
            n_jobs=n_jobs,
            verbose=-1,
        )
        model.fit(X_tr, y_rank)

        m_pr = ctx_m[t_k:t_next]
        if m_pr.any():
            p_flat = model.predict(X_all[t_k:t_next][m_pr]).astype(np.float32)
            p_slice = np.full((t_next - t_k, N), np.nan, dtype=np.float32)
            p_slice[m_pr] = p_flat
            preds[t_k:t_next] = p_slice

    return preds
