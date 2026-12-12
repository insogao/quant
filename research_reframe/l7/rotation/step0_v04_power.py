"""L7 ROTATION v0.4 Zero-Return Step 0 Re-check (§4 step 3).

Spec: `research_reframe/l7_design/L7_ROTATION_SYNTHESIS_v0.4.md`.
- Strictly ZERO returns on Discovery (2014-03-03..2021-12-10) or Replication (2022-2024)!
- Estimates residual/raw noise scale sigma ONLY from 2011-01..2014-02 warm-up (variance ONLY, no mean/effect).
- Reports event counts, super-episode counts, and MDE80 for:
    1. H1-relay (beta_link per 1-SD of link_{s,m}, with super-episode FE + v0.4 controls)
    2. H1-state (beta_A, with v0.4 controls + Year FE, symmetric super-ep / 10d-block clustering)
    3. Frequency-matched Placebo-A joint difference (beta_A - beta_placebo)
  on BOTH Discovery (2014-03-03..2021-12-10, SW2014) and Replication (2022..2024, SW2021).
"""
from __future__ import annotations

import datetime as dt
import json
import math
from typing import Any

import numpy as np
import polars as pl

from research_reframe.common.daily_source import daily_year_path, load_adj_factors
from research_reframe.common.paths import quant_root
from research_reframe.common.reference import load_share_capital, load_sw_members
from research_reframe.l7.rotation.events import (
    DISCOVERY_START_DATE,
    RotationParams,
    apply_v04_exclusions,
    build_frequency_matched_placebo_a,
    build_v04_cluster_ids,
    compute_flow_linkage,
    detect_rotation_events,
)
from research_reframe.l7.rotation.sectors import build_sector_indices_streaming

OUT_DIR = quant_root() / "research_reframe" / "l7" / "rotation" / "results" / "step0"
CLUSTER_ICC: float = 0.25
MDE80_ONE_SIDED: float = 2.4865  # z_0.95 + z_0.80 (primary one-sided alpha=0.05)
MDE80_TWO_SIDED: float = 2.8016  # z_0.975 + z_0.80 (two-sided reference)


def build_v04_controls(sec_df: pl.DataFrame, dates: list[dt.date], sectors: list[str]) -> dict[str, np.ndarray]:
    """Build all v0.4 §2 causal controls strictly from <= t data (ZERO forward returns)."""
    T, S = len(dates), len(sectors)
    d2i = {d: i for i, d in enumerate(dates)}
    s2i = {s: i for i, s in enumerate(sectors)}

    ret = np.full((T, S), np.nan, dtype=np.float64)
    exc_ret = np.full((T, S), np.nan, dtype=np.float64)
    exc_idx = np.full((T, S), np.nan, dtype=np.float64)
    close_idx = np.full((T, S), np.nan, dtype=np.float64)
    open_idx = np.full((T, S), np.nan, dtype=np.float64)
    beta_hat = np.full((T, S), np.nan, dtype=np.float64)
    n_const = np.zeros((T, S), dtype=np.int32)
    mkt_ret = np.full(T, np.nan, dtype=np.float64)
    mkt_amt = np.full(T, np.nan, dtype=np.float64)
    ew_open_idx = np.full(T, np.nan, dtype=np.float64)

    cols = [
        "date", "sector", "ret", "excess_ret", "excess_idx", "close_idx", "open_idx",
        "beta_hat", "n_constituents", "mkt_ret", "mkt_amount", "ew_sec_open_idx",
    ]
    for r in sec_df.select(cols).iter_rows(named=True):
        ti = d2i.get(r["date"])
        si = s2i.get(r["sector"])
        if ti is None or si is None:
            continue
        if r["ret"] is not None:
            ret[ti, si] = float(r["ret"])
        if r["excess_ret"] is not None:
            exc_ret[ti, si] = float(r["excess_ret"])
        if r["excess_idx"] is not None:
            exc_idx[ti, si] = float(r["excess_idx"])
        if r["close_idx"] is not None:
            close_idx[ti, si] = float(r["close_idx"])
        if r["open_idx"] is not None:
            open_idx[ti, si] = float(r["open_idx"])
        if r["beta_hat"] is not None:
            beta_hat[ti, si] = float(r["beta_hat"])
        if r["n_constituents"] is not None:
            n_const[ti, si] = int(r["n_constituents"])
        if np.isnan(mkt_ret[ti]) and r["mkt_ret"] is not None:
            mkt_ret[ti] = float(r["mkt_ret"])
        if np.isnan(mkt_amt[ti]) and r["mkt_amount"] is not None:
            mkt_amt[ti] = float(r["mkt_amount"])
        if np.isnan(ew_open_idx[ti]) and r["ew_sec_open_idx"] is not None:
            ew_open_idx[ti] = float(r["ew_sec_open_idx"])

    # Market cumulative index
    mkt_idx = np.ones(T, dtype=np.float64)
    for t in range(T):
        mr = mkt_ret[t] if np.isfinite(mkt_ret[t]) else 0.0
        mkt_idx[t] = (mkt_idx[t - 1] if t > 0 else 1.0) * (1.0 + mr)

    mkt_ret5 = np.full(T, np.nan, dtype=np.float64)
    mkt_ret20 = np.full(T, np.nan, dtype=np.float64)
    mkt_vol20 = np.full(T, np.nan, dtype=np.float64)
    mkt_dd20 = np.full(T, np.nan, dtype=np.float64)
    mkt_amt_ratio60 = np.full(T, np.nan, dtype=np.float64)

    for t in range(T):
        if t >= 5:
            mkt_ret5[t] = mkt_idx[t] / mkt_idx[t - 5] - 1.0
        if t >= 20:
            mkt_ret20[t] = mkt_idx[t] / mkt_idx[t - 20] - 1.0
            w = mkt_ret[t - 19 : t + 1]
            if np.all(np.isfinite(w)):
                mkt_vol20[t] = float(np.std(w, ddof=1))
            pk20 = float(np.max(mkt_idx[t - 19 : t + 1]))
            if pk20 > 0.0:
                mkt_dd20[t] = 1.0 - mkt_idx[t] / pk20
        lo60 = max(0, t - 59)
        am_w = mkt_amt[lo60 : t + 1]
        am_f = am_w[np.isfinite(am_w) & (am_w > 0.0)]
        if len(am_f) >= 20 and np.isfinite(mkt_amt[t]) and mkt_amt[t] > 0.0:
            mkt_amt_ratio60[t] = math.log(mkt_amt[t] / float(np.median(am_f)))

    # Momentum crash state (v0.4 §2): past-250d winner minus loser sectors' 20-day return (strictly <= t)
    # Ranks sectors by return over [t-270, t-21] (250d formation ending at t-21), then takes top-20% minus bottom-20%
    # cumulative return over [t-20, t].
    mom_wml20 = np.full(T, np.nan, dtype=np.float64)
    for t in range(250, T):
        t_form0 = max(0, t - 270)
        t_form1 = t - 20
        c_f0 = close_idx[t_form0]
        c_f1 = close_idx[t_form1]
        c_now = close_idx[t]
        ok = (n_const[t] >= 10) & np.isfinite(c_f0) & np.isfinite(c_f1) & np.isfinite(c_now) & (c_f0 > 0.0) & (c_f1 > 0.0)
        if int(ok.sum()) >= 10:
            idx_ok = np.flatnonzero(ok)
            r_form = c_f1[idx_ok] / c_f0[idx_ok] - 1.0
            r_20 = c_now[idx_ok] / c_f1[idx_ok] - 1.0
            q_n = max(2, len(idx_ok) // 5)
            ord_f = np.argsort(r_form)
            mom_wml20[t] = float(np.mean(r_20[ord_f[-q_n:]]) - np.mean(r_20[ord_f[:q_n]]))

    # Dispersion (v0.4 §2): 20d mean cross-sectional std of eligible sector daily returns up to t
    disp_daily = np.full(T, np.nan, dtype=np.float64)
    for t in range(T):
        ok = (n_const[t] >= 10) & np.isfinite(ret[t])
        if int(ok.sum()) >= 5:
            disp_daily[t] = float(np.std(ret[t, ok], ddof=1))
    dispersion = np.full(T, np.nan, dtype=np.float64)
    for t in range(19, T):
        dw = disp_daily[t - 19 : t + 1]
        df_ = dw[np.isfinite(dw)]
        if len(df_) >= 10:
            dispersion[t] = float(np.mean(df_))

    # Sector's own 20-day excess return strictly BEFORE day t (t-21..t-1, per Opus/Gemini must-fix)
    sec_exc_ret20 = np.full((T, S), np.nan, dtype=np.float64)
    for t in range(21, T):
        e0 = exc_idx[t - 21]
        e1 = exc_idx[t - 1]
        ok = np.isfinite(e0) & np.isfinite(e1) & (e0 > 0.0)
        sec_exc_ret20[t, ok] = e1[ok] / e0[ok] - 1.0

    return {
        "mkt_ret5": np.broadcast_to(mkt_ret5[:, None], (T, S)).copy(),
        "mkt_ret20": np.broadcast_to(mkt_ret20[:, None], (T, S)).copy(),
        "mkt_vol20": np.broadcast_to(mkt_vol20[:, None], (T, S)).copy(),
        "mkt_dd20": np.broadcast_to(mkt_dd20[:, None], (T, S)).copy(),
        "mkt_amt_ratio60": np.broadcast_to(mkt_amt_ratio60[:, None], (T, S)).copy(),
        "mom_wml20": np.broadcast_to(mom_wml20[:, None], (T, S)).copy(),
        "dispersion": np.broadcast_to(dispersion[:, None], (T, S)).copy(),
        "sec_exc_ret20": sec_exc_ret20,
        "beta_hat": beta_hat,
        "open_idx": open_idx,
        "ew_open_idx": ew_open_idx,
    }


def _estimate_warmup_sigma_only(
    ev: dict[str, Any],
    ctrl: dict[str, np.ndarray],
    *,
    warmup_end: dt.date = dt.date(2014, 2, 28),
) -> dict[str, Any]:
    """v0.4 §3: Estimate ONLY residual/raw variance sigma from 2011-01..2014-02 warm-up (NO mean/effect!)."""
    dates: list[dt.date] = ev["dates"]
    elig_w, _ = apply_v04_exclusions(
        ev["L_mask"], ev["A_active"], dates,
        start_date=dt.date(2011, 1, 1),
        end_date=warmup_end,
        repeat_cooldown_days=5,
        right_boundary_days=6,
    )
    ts, ss = np.nonzero(elig_w)
    open_idx = ctrl["open_idx"]
    ew_open = ctrl["ew_open_idx"]
    beta_hat = ctrl["beta_hat"]

    ys: list[float] = []
    for t, s in zip(ts, ss):
        # Strictly within warm-up: t+6 <= 2014-02-28 guaranteed by apply_v04_exclusions
        assert dates[t + 6] <= warmup_end
        o1, o6 = open_idx[t + 1, s], open_idx[t + 6, s]
        b1, b6 = ew_open[t + 1], ew_open[t + 6]
        bh = beta_hat[t, s]
        if np.isfinite(o1) and np.isfinite(o6) and o1 > 0.0 and np.isfinite(b1) and np.isfinite(b6) and b1 > 0.0 and np.isfinite(bh):
            r_sec = o6 / o1 - 1.0
            r_ben = b6 / b1 - 1.0
            ys.append(float(r_sec - bh * r_ben))

    arr = np.asarray(ys, dtype=np.float64)
    # STRICTLY variance/SD ONLY — never return mean or any effect!
    sd_raw = float(np.std(arr, ddof=1)) if len(arr) >= 5 else 0.035
    return {
        "warmup_window": f"2011-01-01..{warmup_end}",
        "n_warmup_L_events_with_beta": int(len(arr)),
        "sigma_5d_beta_adj_sd": round(sd_raw, 5),
        "sigma_5d_beta_adj_pct": round(sd_raw * 100.0, 3),
    }


def _cluster_ols_contrast_se(
    X: np.ndarray,
    cluster_ids: np.ndarray,
    contrast: np.ndarray,
    *,
    sigma: float,
    icc: float = CLUSTER_ICC,
) -> tuple[float, int]:
    """Exact cluster-robust SE of contrast c'beta under exchangeable Omega_g = sigma^2[(1-icc)I + icc 11']."""
    xtx_inv = np.linalg.pinv(X.T @ X)
    meat = np.zeros((X.shape[1], X.shape[1]), dtype=np.float64)
    uniq = np.unique(cluster_ids)
    for cid in uniq:
        Xg = X[cluster_ids == cid]
        sg = Xg.sum(axis=0, keepdims=True)
        meat += (1.0 - icc) * (Xg.T @ Xg) + icc * (sg.T @ sg)
    cov = (sigma * sigma) * (xtx_inv @ meat @ xtx_inv)
    var_c = float(contrast @ cov @ contrast)
    return math.sqrt(max(0.0, var_c)), int(len(uniq))


def _std_col(v: np.ndarray) -> np.ndarray:
    sd = float(np.std(v))
    return (v - float(np.mean(v))) / sd if sd > 1e-12 else np.zeros_like(v)


def _evaluate_window_power(
    sec_df: pl.DataFrame,
    *,
    window_name: str,
    start_date: dt.date,
    end_date: dt.date,
    sigma_est: float,
    a_dd: float = 0.08,
    min_link_periods: int = 60,
) -> dict[str, Any]:
    """Zero-return Step 0 counts & MDE80 for H1-relay, H1-state, and Placebo difference on `[start_date, end_date]`."""
    params = RotationParams(a_dd=a_dd, v_mult=2.0, min_constituents=10, signal_start_date=start_date)
    ev = detect_rotation_events(sec_df, params)
    ctrl = build_v04_controls(sec_df, ev["dates"], ev["sectors"])
    dates = ev["dates"]

    elig_mask, excl_stats = apply_v04_exclusions(
        ev["L_mask"], ev["A_active"], dates,
        start_date=start_date, end_date=end_date,
        repeat_cooldown_days=5, right_boundary_days=6,
    )

    # Require finite controls & beta_hat (so y_beta_adj would be defined — ZERO y computed!)
    ctrl_names = ["mkt_ret5", "mkt_ret20", "mkt_vol20", "mkt_dd20", "mkt_amt_ratio60", "mom_wml20", "dispersion", "sec_exc_ret20"]
    valid_mask = elig_mask & np.isfinite(ctrl["beta_hat"])
    for cn in ctrl_names:
        valid_mask = valid_mask & np.isfinite(ctrl[cn])

    ts, ss = np.nonzero(valid_mask)
    n_events = int(len(ts))
    if n_events < 20:
        return {"window": f"{start_date}..{end_date}", "excl_stats": excl_stats, "n_events_valid": n_events, "error": "too_few_events"}

    # A indicator: active A-episode from some OTHER sector m != s (since self-rebound already excluded, equivalent to super_ep_id >= 0!)
    super_ep = ev["super_ep_id"]
    A_ind = (super_ep[ts] >= 0).astype(np.float64)
    n_a1 = int(A_ind.sum())
    n_a0 = n_events - n_a1

    # Symmetric cluster IDs: super-episode for A=1, 10-trading-day blocks for A=0
    cl_sym = build_v04_cluster_ids(ts, super_ep, a0_block_days=10)
    uniq_a1_eps = sorted({int(super_ep[t]) for t in ts if super_ep[t] >= 0})
    n_super_eps_total = int(len({int(x) for t, x in enumerate(super_ep) if x >= 0 and start_date <= dates[t] <= end_date}))
    n_super_eps_with_ev = len(uniq_a1_eps)

    # Build control matrix (all 8 v0.4 continuous controls + Year FE)
    ctrl_cols = [_std_col(ctrl[cn][ts, ss]) for cn in ctrl_names]
    yrs = np.array([dates[t].year for t in ts], dtype=np.int32)
    uniq_yrs = sorted(set(yrs.tolist()))
    yr_fe = [(yrs == y).astype(np.float64) for y in uniq_yrs[1:]]

    # --- 1. H1-state (beta_A) ---
    X_state = np.column_stack([np.ones(n_events), A_ind] + ctrl_cols + yr_fe)
    c_state = np.zeros(X_state.shape[1], dtype=np.float64)
    c_state[1] = 1.0
    se_state, g_state = _cluster_ols_contrast_se(X_state, cl_sym, c_state, sigma=sigma_est)

    # --- 2. Frequency-matched Placebo-A in joint regression (beta_A - beta_placebo) ---
    pla_act, a_pl, n_pla1 = build_frequency_matched_placebo_a(
        ev["Placebo_M_mask"], ev["excess_idx"], ev["amt_share"], valid_mask, target_n_a1=n_a1
    )
    pla_cnt_t = pla_act.sum(axis=1)
    PlA_ind = ((pla_cnt_t[ts] - pla_act[ts, ss].astype(np.int32)) > 0).astype(np.float64)
    corr_a_pla = float(np.corrcoef(A_ind, PlA_ind)[0, 1]) if (np.std(A_ind) > 0 and np.std(PlA_ind) > 0) else float("nan")
    X_joint = np.column_stack([np.ones(n_events), A_ind, PlA_ind] + ctrl_cols + yr_fe)
    c_diff = np.zeros(X_joint.shape[1], dtype=np.float64)
    c_diff[1] = 1.0
    c_diff[2] = -1.0
    se_diff, g_joint = _cluster_ols_contrast_se(X_joint, cl_sym, c_diff, sigma=sigma_est)

    # --- 3. H1-relay (beta_link per 1-SD of link_{s,m}, with super-episode FE + controls) ---
    link_mat, _pm = compute_flow_linkage(ev["amt_share"], ev["A_active"], event_mask=valid_mask, window=250, min_periods=min_link_periods)
    relay_mask = valid_mask & (super_ep[:, None] >= 0) & np.isfinite(link_mat)
    ts_r, ss_r = np.nonzero(relay_mask)
    n_relay_all = int(len(ts_r))
    ep_r = super_ep[ts_r]
    # Keep only super-episodes with >= 2 events (within-episode FE requires >= 2 events to identify beta_link!)
    ep_counts: dict[int, int] = {}
    for e in ep_r.tolist():
        ep_counts[e] = ep_counts.get(e, 0) + 1
    ge2_eps = sorted([e for e, cnt in ep_counts.items() if cnt >= 2])
    keep_r = np.array([ep_counts[e] >= 2 for e in ep_r.tolist()], dtype=bool)

    relay_res: dict[str, Any] = {
        "n_relay_events_with_link": n_relay_all,
        "n_super_eps_with_link": len(ep_counts),
        "n_super_eps_ge2_events": len(ge2_eps),
        "n_relay_events_in_ge2_eps": int(keep_r.sum()),
    }
    if int(keep_r.sum()) >= 20 and len(ge2_eps) >= 5:
        ts_r2, ss_r2, ep_r2 = ts_r[keep_r], ss_r[keep_r], ep_r[keep_r]
        lk_raw = link_mat[ts_r2, ss_r2]
        lk_std = _std_col(lk_raw)  # standardized 1-SD effect per v0.4 §3!
        # Demean link & controls within each super-episode (exact Frisch-Waugh-Lovell for super-episode FE!)
        # Note: market-level controls that vary across days within a multi-day super-episode still have within-episode variation
        c_r_cols = [_std_col(ctrl[cn][ts_r2, ss_r2]) for cn in ctrl_names]
        # Build explicit super-episode FE dummies (so DOF & sandwich are exact)
        fe_cols = [(ep_r2 == e).astype(np.float64) for e in ge2_eps]
        X_rel = np.column_stack([lk_std] + c_r_cols + fe_cols)
        c_rel = np.zeros(X_rel.shape[1], dtype=np.float64)
        c_rel[0] = 1.0
        se_rel, g_rel = _cluster_ols_contrast_se(X_rel, ep_r2, c_rel, sigma=sigma_est)
        relay_res.update({
            "link_raw_mean": round(float(np.mean(lk_raw)), 4),
            "link_raw_sd": round(float(np.std(lk_raw, ddof=1)), 4),
            "se_beta_link_1sd_pct": round(se_rel * 100.0, 3),
            "mde80_1sided_pct": round(MDE80_ONE_SIDED * se_rel * 100.0, 3),
            "mde80_2sided_pct": round(MDE80_TWO_SIDED * se_rel * 100.0, 3),
            "n_clusters": g_rel,
        })
    else:
        relay_res["error"] = "insufficient_ge2_super_episodes"

    return {
        "window_name": window_name,
        "window": f"{start_date}..{end_date}",
        "a_dd": a_dd,
        "sigma_used_pct": round(sigma_est * 100.0, 3),
        "excl_stats": excl_stats,
        "n_events_valid": n_events,
        "n_A1": n_a1,
        "n_A0": n_a0,
        "share_A1_pct": round(100.0 * n_a1 / n_events, 2),
        "n_super_episodes_total": n_super_eps_total,
        "n_super_episodes_with_events": n_super_eps_with_ev,
        "n_clusters_symmetric": g_state,
        "H1_relay": relay_res,
        "H1_state": {
            "se_beta_A_pct": round(se_state * 100.0, 3),
            "mde80_1sided_pct": round(MDE80_ONE_SIDED * se_state * 100.0, 3),
            "mde80_2sided_pct": round(MDE80_TWO_SIDED * se_state * 100.0, 3),
        },
        "Placebo_A_joint": {
            "matched_a_pl": a_pl,
            "n_PlA1": n_pla1,
            "share_PlA1_pct": round(100.0 * n_pla1 / n_events, 2),
            "corr_A_PlA": round(corr_a_pla, 4) if math.isfinite(corr_a_pla) else None,
            "se_diff_pct": round(se_diff * 100.0, 3),
            "mde80_diff_1sided_pct": round(MDE80_ONE_SIDED * se_diff * 100.0, 3),
            "mde80_diff_2sided_pct": round(MDE80_TWO_SIDED * se_diff * 100.0, 3),
        },
    }


def main() -> None:
    # 1. SW2014 (2011..2021): warm-up 2011-01..2014-02 (variance only) + Discovery 2014-03-03..2021-12-10 (zero returns)
    print("[v0.4 Step 0] Loading SW2014 (2011..2021)...", flush=True)
    m2014 = load_sw_members("SW2014", max_date=dt.date(2021, 12, 31))
    cap_disc = load_share_capital(max_date=dt.date(2022, 1, 1))
    yr_disc = [p for p in (daily_year_path(yr) for yr in range(2011, 2022)) if p.exists()]
    sec_disc = build_sector_indices_streaming(
        yr_disc, m2014, cap_disc, version="SW2014", sector_col="l2_code", max_date=dt.date(2021, 12, 31),
        adj_df=load_adj_factors(max_date=dt.date(2021, 12, 31)),
    )

    ev_w = detect_rotation_events(sec_disc, RotationParams(a_dd=0.08, v_mult=2.0, min_constituents=10))
    ctrl_w = build_v04_controls(sec_disc, ev_w["dates"], ev_w["sectors"])
    warmup_sigma = _estimate_warmup_sigma_only(ev_w, ctrl_w, warmup_end=dt.date(2014, 2, 28))
    sigma_est = float(warmup_sigma["sigma_5d_beta_adj_sd"])
    print(f"[v0.4 Step 0] Warm-up sigma (variance ONLY): {warmup_sigma}", flush=True)

    disc_a08 = _evaluate_window_power(
        sec_disc, window_name="Discovery_SW2014_a08", start_date=DISCOVERY_START_DATE,
        end_date=dt.date(2021, 12, 10), sigma_est=sigma_est, a_dd=0.08,
    )
    disc_a06 = _evaluate_window_power(
        sec_disc, window_name="Discovery_SW2014_a06", start_date=DISCOVERY_START_DATE,
        end_date=dt.date(2021, 12, 10), sigma_est=sigma_est, a_dd=0.06,
    )

    # 2. SW2021 (2021-12-13..2024-12-31): Replication 2022..2024 (zero returns, NO cross-version splicing!)
    print("[v0.4 Step 0] Loading SW2021 (2021-12-13..2024-12-31)...", flush=True)
    m2021 = load_sw_members("SW2021", max_date=dt.date(2024, 12, 31))
    cap_rep = load_share_capital(max_date=dt.date(2025, 1, 1))
    yr_rep = [p for p in (daily_year_path(yr) for yr in range(2021, 2025)) if p.exists()]
    sec_rep = build_sector_indices_streaming(
        yr_rep, m2021, cap_rep, version="SW2021", sector_col="l2_code", max_date=dt.date(2024, 12, 31),
        adj_df=load_adj_factors(max_date=dt.date(2024, 12, 31)),
    )
    # Note: SW2021 starts 2021-12-13 -> 250d mom_wml20 needs ~1 yr warm-up; also report without mom_wml20 if 2022 is truncated
    rep_a08 = _evaluate_window_power(
        sec_rep, window_name="Replication_SW2021_a08", start_date=dt.date(2022, 1, 4),
        end_date=dt.date(2024, 12, 31), sigma_est=sigma_est, a_dd=0.08,
    )

    out = {
        "spec": "L7_ROTATION_SYNTHESIS_v0.4",
        "zero_discovery_or_rep_returns_computed": True,
        "warmup_sigma": warmup_sigma,
        "cluster_icc": CLUSTER_ICC,
        "discovery_a08": disc_a08,
        "discovery_a06": disc_a06,
        "replication_2022_2024_a08": rep_a08,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = OUT_DIR / "step0_v04_power.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
