"""E070 Amendment B4 (User Pre-Registered State Hypothesis): Position x Volume x Trend x First Red Brick.

Spec: `research_reframe/l7_design/L7_PATTERN_EVENTS_SYNTHESIS_v0.2.md` §5 (frozen before viewing any B4 result).
- State definitions (stock-level adaptation of ROTATION v0.2 §2, strictly <= t-1 except Top volume on day t):
    * P (Low Position): cl_adj[t-1] in <= 40% of past 250d range [t-250 .. t-1] (min 60 valid days).
    * Acc (Low-Position Sideways Accumulation): P holds AND strictly in [t-10 .. t-1]:
        - max(hi_adj) / min(lo_adj) - 1 <= 8%;
        - 5d mean amount >= 1.3 * 60d median amount (as of t-1);
        - >= 3 days in [t-10 .. t-1] with amount > 60d median amount (as of t-1).
    * Non-Downtrend: MA60[t-1] >= MA60[t-21].
    * State S_B4 = Acc & Non-Downtrend.
    * Top (High-Position High-Volume, B4c): pos250[t] >= 80% AND amount[t] >= 2.0 * med20_amt[t-1].
- Tests:
    * B4a (Primary): First Red Brick & S_B4 vs Non-Red-Brick days in S_B4
        - Control 1 (SameStock): same stock, same state S_B4, non-red-brick day (~is_red)
        - Control 2 (SameDay): same date, other stocks in same state S_B4, non-red-brick day (~is_red)
    * B4b (Secondary): State S_B4 (any brick) vs random eligible days (SameDay universe & SameStock random)
    * B4c (Directional descriptive): First Red Brick & Top (expected negative)
    * Incremental (descriptive): B4a within frozen L1_orig Top 10% (D10) (NEVER L_V1).
- Outcomes (both reported; Holm-Bonferroni across both for B4a; primary criterion is Outcome 2):
    * Outcome 1: 5-day excess return (t+1 open -> t+6 open, cross-sectional excess over eligible universe)
    * Outcome 2: B3 swing basis (14:55 entry -> first green brick 14:55 exit, T+1, 60d cap, user fees)
- Strictly <= 2024-12-31, single process, <= 12 threads, <= 12 GB RAM.
- Logs as B-family 3rd (and final) look in `research_reframe/research_log/attempts.jsonl`.
"""
from __future__ import annotations

import datetime as dt
import gc
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("POLARS_MAX_THREADS", "12")
os.environ.setdefault("OMP_NUM_THREADS", "12")

import numpy as np
import pandas as pd
import polars as pl
from scipy import stats as sp_stats

from research_reframe.common.config import MAX_ALLOWED_DATE
from research_reframe.common.exec_v2 import statutory_limit_price
from research_reframe.common.paths import quant_root
from research_reframe.common.stats import newey_west_mean
from research_reframe.l7.histx.data_histx import resolve_histx_paths
from research_reframe.l7.patterns.first_red import classify_three_state, holm_adjust
from research_reframe.l7.patterns.run_patterns import _load_daily_matrices
from research_reframe.l7.patterns.study_b3_swing import (
    ATTEMPTS_PATH,
    DISC_END,
    DISC_START,
    OUT_DIR,
    REP_END,
    REP_START,
    _summarize_swings,
    compute_1455_brick_and_states,
    load_or_build_1455_table,
    simulate_swing_trades,
)

ROOT = quant_root()
SESOI_BP: float = 20.0  # E070 Study B SESOI (+20 bp)


# ---------------------------------------------------------------------------
# 1. Strictly Causal Stock-Level State Computation (ROTATION v0.2 §2 -> B4 §5)
# ---------------------------------------------------------------------------

def compute_b4_states_2d(
    hi_adj: np.ndarray,
    lo_adj: np.ndarray,
    cl_adj: np.ndarray,
    amount: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute stock-level P, Acc, Non-Downtrend, State (Acc & Non-Downtrend), and Top.

    Causality guarantees:
      - P, Acc, Non-Downtrend, and State at row `t` depend ONLY on bars `0 .. t-1` (zero day-t info).
      - Top at row `t` uses `pos250[t]` (strictly `<= t-1`) and `amount[t] >= 2.0 * med20_amt[t-1]`.
    """
    T, S = cl_adj.shape
    df_cl = pd.DataFrame(cl_adj)
    df_hi = pd.DataFrame(hi_adj)
    df_lo = pd.DataFrame(lo_adj)
    df_am = pd.DataFrame(amount)

    # P: t-1 close in past 250d range [t-250 .. t-1], min 60 valid closes
    cl_prev = df_cl.shift(1).to_numpy(dtype=np.float64)
    min250_prev = df_cl.rolling(250, min_periods=60).min().shift(1).to_numpy(dtype=np.float64)
    max250_prev = df_cl.rolling(250, min_periods=60).max().shift(1).to_numpy(dtype=np.float64)
    rng250 = max250_prev - min250_prev
    ok250 = np.isfinite(cl_prev) & np.isfinite(rng250) & (rng250 > 1e-12)
    pos250 = np.full((T, S), np.nan, dtype=np.float64)
    pos250[ok250] = (cl_prev[ok250] - min250_prev[ok250]) / rng250[ok250]

    p_low = ok250 & (pos250 <= 0.40)
    p_high = ok250 & (pos250 >= 0.80)

    # Acc: P holds AND in [t-10 .. t-1]:
    #   max(hi)/min(lo) - 1 <= 8%, avg5_amt >= 1.3 * med60_amt[t-1], >=3 days > med60_amt[t-1]
    hi10_prev = df_hi.rolling(10, min_periods=10).max().shift(1).to_numpy(dtype=np.float64)
    lo10_prev = df_lo.rolling(10, min_periods=10).min().shift(1).to_numpy(dtype=np.float64)
    ok_rng10 = np.isfinite(hi10_prev) & np.isfinite(lo10_prev) & (lo10_prev > 0.0)
    range10_prev = np.full((T, S), np.nan, dtype=np.float64)
    range10_prev[ok_rng10] = hi10_prev[ok_rng10] / lo10_prev[ok_rng10] - 1.0

    med60_amt_prev = df_am.rolling(60, min_periods=30).median().shift(1).to_numpy(dtype=np.float64)
    avg5_amt_prev = df_am.rolling(5, min_periods=5).mean().shift(1).to_numpy(dtype=np.float64)
    amt10_valid = df_am.rolling(10, min_periods=10).count().shift(1).to_numpy(dtype=np.float64) >= 10.0

    days_gt_med60 = np.zeros((T, S), dtype=np.int16)
    for t in range(10, T):
        m60 = med60_amt_prev[t]
        ok_m = np.isfinite(m60) & (m60 > 0.0)
        if not np.any(ok_m):
            continue
        a10 = amount[t - 10 : t, ok_m]
        days_gt_med60[t, ok_m] = np.sum(a10 > m60[ok_m][None, :], axis=0).astype(np.int16)

    acc = (
        p_low
        & ok_rng10
        & (range10_prev <= 0.08)
        & amt10_valid
        & np.isfinite(med60_amt_prev)
        & (med60_amt_prev > 0.0)
        & np.isfinite(avg5_amt_prev)
        & (avg5_amt_prev >= 1.3 * med60_amt_prev)
        & (days_gt_med60 >= 3)
    )

    # Non-Downtrend: MA60[t-1] >= MA60[t-21]
    ma60 = df_cl.rolling(60, min_periods=60).mean().to_numpy(dtype=np.float64)
    non_downtrend = np.zeros((T, S), dtype=bool)
    if T > 21:
        m_prev1 = ma60[20 : T - 1]
        m_prev21 = ma60[0 : T - 21]
        non_downtrend[21:] = np.isfinite(m_prev1) & np.isfinite(m_prev21) & (m_prev1 >= m_prev21)

    state_b4 = acc & non_downtrend

    # Top (B4c): pos250[t] >= 80% AND amount[t] >= 2.0 * med20_amt[t-1]
    med20_amt_prev = df_am.rolling(20, min_periods=10).median().shift(1).to_numpy(dtype=np.float64)
    top_high_vol = (
        p_high
        & np.isfinite(amount)
        & np.isfinite(med20_amt_prev)
        & (med20_amt_prev > 0.0)
        & (amount >= 2.0 * med20_amt_prev)
    )

    return {
        "pos250": pos250,
        "P_low": p_low,
        "Acc": acc,
        "non_downtrend": non_downtrend,
        "state_b4": state_b4,
        "top_high_vol": top_high_vol,
    }


# ---------------------------------------------------------------------------
# 2. Entry-Date Clustered Difference Inference (Pooled + Daily Paired HAC)
# ---------------------------------------------------------------------------

def clustered_diff_two_sample(
    y_ev: np.ndarray,
    t_ev: np.ndarray,
    y_ct: np.ndarray,
    t_ct: np.ndarray,
    *,
    dates: list[dt.date],
    hac_lag: int = 10,
) -> dict[str, Any]:
    """Compare Event vs Control with:
      1) Exact entry-date clustered SE of pooled difference of means (mu_ev - mu_ct),
         accounting for within-date cross-sectional correlation & shared dates.
      2) Equal-day paired difference on overlapping entry dates (NW-HAC SE).
      3) Per-year breakdown & positive-year count (pooled diff by year).
    """
    ok_e = np.isfinite(y_ev)
    ok_c = np.isfinite(y_ct)
    ye, te = y_ev[ok_e], t_ev[ok_e].astype(np.int64)
    yc, tc = y_ct[ok_c], t_ct[ok_c].astype(np.int64)
    n_e, n_c = len(ye), len(yc)
    if n_e < 10 or n_c < 10:
        return {"n_ev": int(n_e), "n_ct": int(n_c), "error": "too_few_obs"}

    mu_e = float(np.mean(ye))
    mu_c = float(np.mean(yc))
    diff = mu_e - mu_c

    # Exact Liang-Zeger entry-date clustered SE for OLS y ~ 1 + I(ev)
    all_t = np.union1d(np.unique(te), np.unique(tc))
    G = len(all_t)
    t_to_g = {int(t): i for i, t in enumerate(all_t)}
    psi = np.zeros(G, dtype=np.float64)
    if n_e > 0:
        ge = np.fromiter((t_to_g[int(x)] for x in te), dtype=np.int64, count=n_e)
        np.add.at(psi, ge, (ye - mu_e) / float(n_e))
    if n_c > 0:
        gc_ = np.fromiter((t_to_g[int(x)] for x in tc), dtype=np.int64, count=n_c)
        np.add.at(psi, gc_, -(yc - mu_c) / float(n_c))

    dof = max(G - 1, 1)
    var_cl = (G / float(dof)) * float(np.sum(psi * psi)) if G > 1 else float("nan")
    se_cl = float(np.sqrt(max(var_cl, 0.0))) if np.isfinite(var_cl) else float("nan")
    t_cl = diff / se_cl if (np.isfinite(se_cl) and se_cl > 1e-12) else 0.0
    p_pos_cl = float(sp_stats.t.sf(t_cl, df=dof))
    ci90_upper = diff + float(sp_stats.t.ppf(0.95, df=dof)) * se_cl if np.isfinite(se_cl) else float("nan")

    # Equal-day paired difference on overlapping entry dates (NW-HAC)
    s_e = pd.Series(ye).groupby(te).mean()
    s_c = pd.Series(yc).groupby(tc).mean()
    j = pd.concat([s_e.rename("e"), s_c.rename("c")], axis=1, join="inner").sort_index()
    paired_res: dict[str, Any] = {"n_days": int(len(j))}
    if len(j) >= 10:
        d_day = (j["e"] - j["c"]).to_numpy(dtype=np.float64)
        nw = newey_west_mean(d_day, lag=hac_lag)
        p_hac = float(sp_stats.t.sf(float(nw["t"]), df=max(len(d_day) - 1, 1)))
        paired_res = {
            "n_days": int(len(j)),
            "diff_bp": round(float(nw["mean"]) * 10000.0, 2),
            "se_hac_bp": round(float(nw["se"]) * 10000.0, 2),
            "t_hac": round(float(nw["t"]), 3),
            "p_pos_hac": round(p_hac, 6),
        }

    # Per-year breakdown (pooled diff in each calendar year)
    yrs_e = np.array([dates[int(x)].year for x in te], dtype=np.int32)
    yrs_c = np.array([dates[int(x)].year for x in tc], dtype=np.int32)
    by_yr: dict[str, dict[str, Any]] = {}
    pos_yrs = 0
    tot_yrs = 0
    for yr in sorted(set(yrs_e.tolist())):
        me = yrs_e == yr
        mc = yrs_c == yr
        ne_y, nc_y = int(me.sum()), int(mc.sum())
        if ne_y >= 1 and nc_y >= 1:
            d_y = float(np.mean(ye[me]) - np.mean(yc[mc]))
            by_yr[str(yr)] = {
                "n_ev": ne_y,
                "n_ct": nc_y,
                "ev_mean_bp": round(float(np.mean(ye[me])) * 10000.0, 2),
                "ct_mean_bp": round(float(np.mean(yc[mc])) * 10000.0, 2),
                "diff_bp": round(d_y * 10000.0, 2),
            }
            tot_yrs += 1
            if d_y > 0.0:
                pos_yrs += 1

    return {
        "n_ev": int(n_e),
        "n_ct": int(n_c),
        "n_clusters": int(G),
        "ev_mean_bp": round(mu_e * 10000.0, 2),
        "ct_mean_bp": round(mu_c * 10000.0, 2),
        "diff_bp": round(diff * 10000.0, 2),
        "se_cl_bp": round(se_cl * 10000.0, 2),
        "t_cl": round(t_cl, 3),
        "p_pos_cl": round(p_pos_cl, 6),
        "ci90_upper_bp": round(ci90_upper * 10000.0, 2),
        "pos_years": pos_yrs,
        "total_years": tot_yrs,
        "by_year": by_yr,
        "paired_day_hac": paired_res,
    }


def _extract_pairs(mask: np.ndarray, t0: int, t1: int) -> tuple[np.ndarray, np.ndarray]:
    sub = mask[t0 : t1 + 1]
    rt, rs = np.nonzero(sub)
    return (rt + t0).astype(np.int32), rs.astype(np.int32)


def _sample_random_control(
    elig_mask: np.ndarray,
    ev_ts: np.ndarray,
    ev_ss: np.ndarray,
    t0: int,
    t1: int,
    *,
    mode: str,
    seed: int = 20261211,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample matched-size random control days (`same_stock` or `same_day`) from `elig_mask`."""
    rng = np.random.default_rng(seed)
    ct_t: list[int] = []
    ct_s: list[int] = []
    if mode == "same_stock":
        # For each stock s appearing in events, sample up to 1x random eligible day in [t0..t1]
        for s in np.unique(ev_ss):
            cnt = int(np.sum(ev_ss == s))
            days_ok = np.flatnonzero(elig_mask[t0 : t1 + 1, s]) + t0
            if len(days_ok) == 0:
                continue
            pick = rng.choice(days_ok, size=min(cnt, len(days_ok)), replace=False)
            ct_t.extend(pick.tolist())
            ct_s.extend([int(s)] * len(pick))
    elif mode == "same_day":
        for t in np.unique(ev_ts):
            cnt = int(np.sum(ev_ts == t))
            syms_ok = np.flatnonzero(elig_mask[t])
            if len(syms_ok) == 0:
                continue
            pick = rng.choice(syms_ok, size=min(cnt, len(syms_ok)), replace=False)
            ct_t.extend([int(t)] * len(pick))
            ct_s.extend(pick.tolist())
    else:
        raise ValueError(f"Unknown mode: {mode}")
    return np.array(ct_t, dtype=np.int32), np.array(ct_s, dtype=np.int32)


# ---------------------------------------------------------------------------
# 3. Main B4 Pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    D = _load_daily_matrices()
    df1455 = load_or_build_1455_table()

    dates: list[dt.date] = D["dates"]
    symbols: list[str] = D["symbols"]
    d2i, s2i = D["d2i"], D["s2i"]
    T, S = D["close"].shape

    # Map cached 14:55 OHLC onto (T, S)
    hi1455 = np.full((T, S), np.nan, dtype=np.float64)
    lo1455 = np.full((T, S), np.nan, dtype=np.float64)
    px1455 = np.full((T, S), np.nan, dtype=np.float64)
    df1455_f = df1455.filter(pl.col("date").is_in(dates) & pl.col("symbol").is_in(symbols))
    di = df1455_f["date"].replace_strict(d2i).to_numpy().astype(np.int32)
    si = df1455_f["symbol"].replace_strict(s2i).to_numpy().astype(np.int32)
    hi1455[di, si] = df1455_f["high_1455"].to_numpy()
    lo1455[di, si] = df1455_f["low_1455"].to_numpy()
    px1455[di, si] = df1455_f["px_1455"].to_numpy()
    del df1455, df1455_f, di, si
    gc.collect()

    fac = D["factor"]
    hi1455_adj = hi1455 * fac
    lo1455_adj = lo1455 * fac
    px1455_adj = px1455 * fac

    # Causal 14:55 limit-up / limit-down flags
    lim_up_1455 = np.zeros((T, S), dtype=bool)
    lim_dn_1455 = np.zeros((T, S), dtype=bool)
    for t in range(1, T):
        d = dates[t]
        ref_t = D["prev_close_on_t"][t]
        p_t = px1455[t]
        ratio = np.where(np.isfinite(ref_t) & (ref_t > 0.0) & np.isfinite(p_t), p_t / ref_t - 1.0, 0.0)
        for s in np.flatnonzero(ratio >= 0.045):
            lim = statutory_limit_price(symbols[s], d, float(ref_t[s]), up=True, is_st=bool(D["is_st"][t, s]))
            if lim is not None and abs(float(p_t[s]) - lim) < 0.0051:
                lim_up_1455[t, s] = True
        for s in np.flatnonzero(ratio <= -0.045):
            lim = statutory_limit_price(symbols[s], d, float(ref_t[s]), up=False, is_st=bool(D["is_st"][t, s]))
            if lim is not None and abs(float(p_t[s]) - lim) < 0.0051:
                lim_dn_1455[t, s] = True

    print("[B4] Computing causal 14:55 & EOD bricks...", flush=True)
    bs = compute_1455_brick_and_states(D["hi_adj"], D["lo_adj"], D["cl_adj"], hi1455_adj, lo1455_adj, px1455_adj)

    print("[B4] Computing strictly causal stock-level P / Acc / Non-Downtrend / Top states...", flush=True)
    st = compute_b4_states_2d(D["hi_adj"], D["lo_adj"], D["cl_adj"], D["amount"])

    # Frozen L1_orig Top 10% (D10) mask (NEVER L_V1!)
    hpaths = resolve_histx_paths(ROOT)
    l1_top10 = np.zeros((T, S), dtype=bool)
    for pk in ("preds_13_21", "preds_22_24"):
        pdf = (
            pl.read_parquet(hpaths[pk], columns=["symbol", "date", "prediction"])
            .with_columns(pl.col("date").cast(pl.Date))
            .filter(pl.col("date") <= pl.lit(REP_END))
        )
        for (dd,), g in pdf.group_by(["date"], maintain_order=False):
            ti = d2i.get(dd)
            if ti is None:
                continue
            pv = g["prediction"].to_numpy()
            sv = g["symbol"].to_list()
            ok = np.isfinite(pv)
            if ok.sum() < 50:
                continue
            thr = float(np.quantile(pv[ok], 0.90))
            for sym_s, val in zip(sv, pv):
                if np.isfinite(val) and val >= thr:
                    si_ = s2i.get(sym_s)
                    if si_ is not None:
                        l1_top10[ti, si_] = True

    # Eligibility masks
    # Outcome 2 (B3 14:55 swing): elig_base, valid 14:55 price, not limit-up at 14:55
    elig_1455 = D["elig_base"] & np.isfinite(px1455_adj) & (px1455_adj > 0.0) & (~lim_up_1455)
    # Outcome 1 (5d excess t+1 open -> t+6 open): elig_base, valid fwd5_o2o_exc, not next-day open limit-up
    elig_5d = D["elig_base"] & np.isfinite(D["fwd5_o2o_exc"]) & (~D["next_open_lim_up"])

    # Non-red-brick masks
    eod_is_red = np.zeros((T, S), dtype=bool)
    # Derive eod_is_red cleanly from brick_eod (same as detect_brick_states_2d)
    from research_reframe.l7.patterns.first_red import detect_brick_states_2d
    eod_full = detect_brick_states_2d(bs["brick_eod"])
    eod_is_red = eod_full["is_red"]

    # Date span indices
    disc_idx = [i for i, d in enumerate(dates) if DISC_START <= d <= DISC_END]
    rep_idx = [i for i, d in enumerate(dates) if REP_START <= d <= REP_END]
    spans = {
        "discovery": (disc_idx[0], disc_idx[-1]),
        "replication": (rep_idx[0], rep_idx[-1]),
    }

    def _sim1455(ts_: np.ndarray, ss_: np.ndarray) -> dict[str, np.ndarray]:
        return simulate_swing_trades(
            ts_, ss_,
            dates=dates,
            entry_px_adj=px1455_adj,
            exit_px_adj=px1455_adj,
            hi_adj=D["hi_adj"],
            lo_adj=D["lo_adj"],
            is_green_exit=bs["is_green_1455"],
            tradable=D["tradable"],
            exit_blocked_dn=lim_dn_1455,
        )

    def _eval_swing_pair(
        ev_t: np.ndarray, ev_s: np.ndarray,
        ct_t: np.ndarray, ct_s: np.ndarray,
        *,
        sw_ev_pre: dict[str, np.ndarray] | None = None,
        sw_ct_pre: dict[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        sw_ev = sw_ev_pre if sw_ev_pre is not None else _sim1455(ev_t, ev_s)
        sw_ct = sw_ct_pre if sw_ct_pre is not None else _sim1455(ct_t, ct_s)
        dr_ev = sw_ev["r_net"] / np.where(sw_ev["hold_days"] > 0.0, sw_ev["hold_days"], np.nan)
        dr_ct = sw_ct["r_net"] / np.where(sw_ct["hold_days"] > 0.0, sw_ct["hold_days"], np.nan)
        return {
            "ev_summary": _summarize_swings(sw_ev, ev_t),
            "ct_summary": _summarize_swings(sw_ct, ct_t),
            "diff_expectancy": clustered_diff_two_sample(sw_ev["r_net"], ev_t, sw_ct["r_net"], ct_t, dates=dates),
            "diff_daily_ret": clustered_diff_two_sample(dr_ev, ev_t, dr_ct, ct_t, dates=dates),
        }

    def _eval_5d_pair(ev_t: np.ndarray, ev_s: np.ndarray, ct_t: np.ndarray, ct_s: np.ndarray) -> dict[str, Any]:
        ye = D["fwd5_o2o_exc"][ev_t, ev_s]
        yc = D["fwd5_o2o_exc"][ct_t, ct_s]
        return clustered_diff_two_sample(ye, ev_t, yc, ct_t, dates=dates, hac_lag=5)

    results: dict[str, Any] = {
        "meta": {
            "spec": "L7_PATTERN_EVENTS_SYNTHESIS_v0.2.md §5 (Amendment B4)",
            "disc_span": f"{DISC_START}..{DISC_END}",
            "rep_span": f"{REP_START}..{REP_END}",
            "sesoi_bp": SESOI_BP,
            "min_disc_events_for_formal_test": 300,
        },
        "state_counts": {},
        "B4a": {},
        "B4a_L1_top10": {},
        "B4b": {},
        "B4c": {},
    }

    for sk, (t0, t1) in spans.items():
        print(f"[B4] Running {sk} ({dates[t0]}..{dates[t1]})...", flush=True)
        # Basic state counts
        n_elig14 = int(elig_1455[t0 : t1 + 1].sum())
        n_p = int((elig_1455 & st["P_low"])[t0 : t1 + 1].sum())
        n_acc = int((elig_1455 & st["Acc"])[t0 : t1 + 1].sum())
        n_state = int((elig_1455 & st["state_b4"])[t0 : t1 + 1].sum())
        n_ev14 = int((elig_1455 & st["state_b4"] & bs["first_red_1455"])[t0 : t1 + 1].sum())
        n_ev5d = int((elig_5d & st["state_b4"] & bs["eod_first_red"])[t0 : t1 + 1].sum())
        n_top14 = int((elig_1455 & st["top_high_vol"] & bs["first_red_1455"])[t0 : t1 + 1].sum())
        n_top5d = int((elig_5d & st["top_high_vol"] & bs["eod_first_red"])[t0 : t1 + 1].sum())
        results["state_counts"][sk] = {
            "elig_1455_stock_days": n_elig14,
            "P_low_stock_days": n_p,
            "Acc_stock_days": n_acc,
            "State_B4_stock_days": n_state,
            "B4a_events_1455": n_ev14,
            "B4a_events_5d_eod": n_ev5d,
            "B4c_top_events_1455": n_top14,
            "B4c_top_events_5d_eod": n_top5d,
        }
        print(
            f"  [{sk}] State_B4={n_state:,} | B4a_1455={n_ev14:,} | B4a_5d={n_ev5d:,} | B4c_1455={n_top14:,}",
            flush=True,
        )

        # ---- B4a (Primary): First Red Brick & State vs Non-Red-Brick in Same State ----
        # Outcome 2 (14:55 swing)
        m_ev14 = elig_1455 & st["state_b4"] & bs["first_red_1455"]
        m_ct14_all = elig_1455 & st["state_b4"] & (~bs["is_red_1455"])
        ev14_t, ev14_s = _extract_pairs(m_ev14, t0, t1)
        ct14_all_t, ct14_all_s = _extract_pairs(m_ct14_all, t0, t1)

        # Control 1: SameStock (all non-red-brick state days of stocks that had >=1 B4a event)
        ev_syms14 = set(ev14_s.tolist())
        mask_ss14 = np.isin(ct14_all_s, list(ev_syms14))
        ct14_ss_t, ct14_ss_s = ct14_all_t[mask_ss14], ct14_all_s[mask_ss14]

        # Control 2: SameDay (all non-red-brick state stocks on exact days that had >=1 B4a event)
        ev_days14 = set(ev14_t.tolist())
        mask_sd14 = np.isin(ct14_all_t, list(ev_days14))
        ct14_sd_t, ct14_sd_s = ct14_all_t[mask_sd14], ct14_all_s[mask_sd14]

        sw_ev14 = _sim1455(ev14_t, ev14_s)
        sw_ct14_all = _sim1455(ct14_all_t, ct14_all_s)
        sw_ct14_ss = {k: v[mask_ss14] for k, v in sw_ct14_all.items()}
        sw_ct14_sd = {k: v[mask_sd14] for k, v in sw_ct14_all.items()}

        # Outcome 1 (5d excess t+1 open -> t+6 open, EOD first_red)
        m_ev5 = elig_5d & st["state_b4"] & bs["eod_first_red"]
        m_ct5_all = elig_5d & st["state_b4"] & (~eod_is_red)
        ev5_t, ev5_s = _extract_pairs(m_ev5, t0, t1)
        ct5_all_t, ct5_all_s = _extract_pairs(m_ct5_all, t0, t1)
        mask_ss5 = np.isin(ct5_all_s, list(set(ev5_s.tolist())))
        mask_sd5 = np.isin(ct5_all_t, list(set(ev5_t.tolist())))

        results["B4a"][sk] = {
            "swing_1455": {
                "vs_same_day": _eval_swing_pair(ev14_t, ev14_s, ct14_sd_t, ct14_sd_s, sw_ev_pre=sw_ev14, sw_ct_pre=sw_ct14_sd),
                "vs_same_stock": _eval_swing_pair(ev14_t, ev14_s, ct14_ss_t, ct14_ss_s, sw_ev_pre=sw_ev14, sw_ct_pre=sw_ct14_ss),
                "vs_all_state_nonred": _eval_swing_pair(ev14_t, ev14_s, ct14_all_t, ct14_all_s, sw_ev_pre=sw_ev14, sw_ct_pre=sw_ct14_all),
            },
            "fwd5_excess": {
                "vs_same_day": _eval_5d_pair(ev5_t, ev5_s, ct5_all_t[mask_sd5], ct5_all_s[mask_sd5]),
                "vs_same_stock": _eval_5d_pair(ev5_t, ev5_s, ct5_all_t[mask_ss5], ct5_all_s[mask_ss5]),
                "vs_all_state_nonred": _eval_5d_pair(ev5_t, ev5_s, ct5_all_t, ct5_all_s),
            },
        }

        # ---- B4a within frozen L1_orig Top 10% (D10) ----
        l1_ev14 = l1_top10[ev14_t, ev14_s]
        l1_ct14 = l1_top10[ct14_all_t, ct14_all_s]
        l1_ev5 = l1_top10[ev5_t, ev5_s]
        l1_ct5 = l1_top10[ct5_all_t, ct5_all_s]
        sw_ev14_l1 = {k: v[l1_ev14] for k, v in sw_ev14.items()}
        sw_ct14_l1 = {k: v[l1_ct14] for k, v in sw_ct14_all.items()}
        results["B4a_L1_top10"][sk] = {
            "swing_1455_vs_state_nonred_in_D10": _eval_swing_pair(
                ev14_t[l1_ev14], ev14_s[l1_ev14],
                ct14_all_t[l1_ct14], ct14_all_s[l1_ct14],
                sw_ev_pre=sw_ev14_l1, sw_ct_pre=sw_ct14_l1,
            ),
            "fwd5_vs_state_nonred_in_D10": _eval_5d_pair(
                ev5_t[l1_ev5], ev5_s[l1_ev5],
                ct5_all_t[l1_ct5], ct5_all_s[l1_ct5],
            ),
        }

        # ---- B4b (Secondary): State S_B4 (any brick) vs Random Eligible Days ----
        st14_t, st14_s = _extract_pairs(elig_1455 & st["state_b4"], t0, t1)
        st5_t, st5_s = _extract_pairs(elig_5d & st["state_b4"], t0, t1)
        rnd14_sd_t, rnd14_sd_s = _sample_random_control(elig_1455 & (~st["state_b4"]), st14_t, st14_s, t0, t1, mode="same_day", seed=20261211)
        rnd14_ss_t, rnd14_ss_s = _sample_random_control(elig_1455 & (~st["state_b4"]), st14_t, st14_s, t0, t1, mode="same_stock", seed=20261212)
        rnd5_sd_t, rnd5_sd_s = _sample_random_control(elig_5d & (~st["state_b4"]), st5_t, st5_s, t0, t1, mode="same_day", seed=20261213)
        rnd5_ss_t, rnd5_ss_s = _sample_random_control(elig_5d & (~st["state_b4"]), st5_t, st5_s, t0, t1, mode="same_stock", seed=20261214)

        sw_st14 = _sim1455(st14_t, st14_s)
        results["B4b"][sk] = {
            "swing_1455": {
                "vs_same_day_random": _eval_swing_pair(st14_t, st14_s, rnd14_sd_t, rnd14_sd_s, sw_ev_pre=sw_st14),
                "vs_same_stock_random": _eval_swing_pair(st14_t, st14_s, rnd14_ss_t, rnd14_ss_s, sw_ev_pre=sw_st14),
            },
            "fwd5_excess": {
                "vs_same_day_random": _eval_5d_pair(st5_t, st5_s, rnd5_sd_t, rnd5_sd_s),
                "vs_same_stock_random": _eval_5d_pair(st5_t, st5_s, rnd5_ss_t, rnd5_ss_s),
            },
        }

        # ---- B4c (Directional Descriptive): First Red Brick & Top (High-Pos High-Vol) ----
        top14_t, top14_s = _extract_pairs(elig_1455 & st["top_high_vol"] & bs["first_red_1455"], t0, t1)
        top5_t, top5_s = _extract_pairs(elig_5d & st["top_high_vol"] & bs["eod_first_red"], t0, t1)
        # Compare against same-day random eligible non-red-brick stocks
        top_rnd14_t, top_rnd14_s = _sample_random_control(elig_1455 & (~bs["is_red_1455"]), top14_t, top14_s, t0, t1, mode="same_day", seed=20261215)
        top_rnd5_t, top_rnd5_s = _sample_random_control(elig_5d & (~eod_is_red), top5_t, top5_s, t0, t1, mode="same_day", seed=20261216)

        results["B4c"][sk] = {
            "swing_1455_vs_same_day_nonred": _eval_swing_pair(top14_t, top14_s, top_rnd14_t, top_rnd14_s),
            "fwd5_vs_same_day_nonred": _eval_5d_pair(top5_t, top5_s, top_rnd5_t, top_rnd5_s),
        }

    # ---- Holm-Bonferroni & Three-State Verdicts for B4a (Primary: SameDay & SameStock) ----
    # Primary Holm family (m=2): Outcome 2 (B3 swing expectancy, vs SameDay) & Outcome 1 (5d excess, vs SameDay)
    # Also compute Holm for SameStock control so both controls are fully auditable!
    verdicts: dict[str, Any] = {}
    for ctrl_key in ("vs_same_day", "vs_same_stock"):
        d_sw = results["B4a"]["discovery"]["swing_1455"][ctrl_key]["diff_expectancy"]
        d_dr = results["B4a"]["discovery"]["swing_1455"][ctrl_key]["diff_daily_ret"]
        d_5d = results["B4a"]["discovery"]["fwd5_excess"][ctrl_key]
        r_sw = results["B4a"]["replication"]["swing_1455"][ctrl_key]["diff_expectancy"]
        r_5d = results["B4a"]["replication"]["fwd5_excess"][ctrl_key]

        n_ev_sw = int(d_sw.get("n_ev", 0))
        n_ev_5d = int(d_5d.get("n_ev", 0))
        underpowered_sw = n_ev_sw < 300
        underpowered_5d = n_ev_5d < 300

        p_raw = {
            "swing_1455_exp": float(d_sw.get("p_pos_cl", 1.0)),
            "fwd5_excess": float(d_5d.get("p_pos_cl", 1.0)),
        }
        p_holm = holm_adjust(p_raw)

        def _verdict_one(d_obj: dict[str, Any], r_obj: dict[str, Any], ph: float, underp: bool) -> str:
            if "error" in d_obj or underp:
                return "INCONCLUSIVE (DESCRIPTIVE_ONLY: n<300)"
            # §5 rule: p_holm < 0.05, >= 6/9 disc years positive, and 2022-24 same sign (+)
            v = classify_three_state(
                effect_bp=float(d_obj["diff_bp"]),
                p_holm=ph,
                ci90_upper_bp=float(d_obj["ci90_upper_bp"]),
                pos_years=int(d_obj["pos_years"]),
                total_years=int(d_obj["total_years"]),
                sesoi_bp=SESOI_BP,
                min_pos_years=6,
            )
            if v == "PASS":
                # Also require 2022-24 replication same sign (> 0)
                if "error" in r_obj or float(r_obj.get("diff_bp", -1.0)) <= 0.0:
                    return "INCONCLUSIVE (REP_SIGN_FAIL)"
            return v

        verdicts[ctrl_key] = {
            "p_raw": p_raw,
            "p_holm": p_holm,
            "swing_1455_verdict": _verdict_one(d_sw, r_sw, p_holm["swing_1455_exp"], underpowered_sw),
            "fwd5_excess_verdict": _verdict_one(d_5d, r_5d, p_holm["fwd5_excess"], underpowered_5d),
            "disc_n_ev_1455": n_ev_sw,
            "disc_n_ev_5d": n_ev_5d,
            "disc_swing_daily_ret_bp": d_dr.get("diff_bp", float("nan")),
            "disc_swing_daily_ret_p_cl": d_dr.get("p_pos_cl", float("nan")),
        }

    results["verdicts"] = verdicts

    # Save JSON summary
    out_json = OUT_DIR / "b4_state_summary.json"
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[B4] Saved {out_json}", flush=True)

    # Log B-family 3rd (and final) look in attempts.jsonl (idempotent check)
    log_entry = {
        "ts": dt.datetime.now().isoformat(timespec="seconds"),
        "experiment_id": "E070_B4",
        "family": "E070_PATTERN_EVENTS_B",
        "look_number": 3,
        "look_type": "pre_registered_user_hypothesis_third_B_look",
        "window": f"{DISC_START}..{DISC_END} (+ {REP_START}..{REP_END} sign check)",
        "verdict_sameday_swing": verdicts["vs_same_day"]["swing_1455_verdict"],
        "verdict_sameday_5d": verdicts["vs_same_day"]["fwd5_excess_verdict"],
        "verdict_samestock_swing": verdicts["vs_same_stock"]["swing_1455_verdict"],
        "verdict_samestock_5d": verdicts["vs_same_stock"]["fwd5_excess_verdict"],
        "disc_n_ev_1455": verdicts["vs_same_day"]["disc_n_ev_1455"],
        "note": "E070 Amendment B4 (§5): First Red Brick & Acc & Non-Downtrend vs Non-Red-Brick in Same State. Third look for B-family.",
    }
    # Honest append (no dedup, L8 2026-12-11): set env QUANT_ATTEMPT_KIND=replay for identical engineering re-runs.
    from research_reframe.common.logging import append_attempt_record

    rec_logged = append_attempt_record(log_entry, path=ATTEMPTS_PATH)
    print(f"({rec_logged['kind']}) [B4] Logged B-family look #3 to {ATTEMPTS_PATH}", flush=True)

    # Write REPORT_B4_STATE.md
    _write_report(results)


def _fmt_diff(d: dict[str, Any]) -> str:
    if not d or "error" in d:
        return f"`n={d.get('n_ev', 0)}/{d.get('n_ct', 0)}` (too few)"
    return (
        f"`{d['diff_bp']:+.1f}` bp (SE `{d['se_cl_bp']:.1f}`, `t={d['t_cl']:.2f}`, "
        f"`p={d['p_pos_cl']:.4f}`, 90%U `{d['ci90_upper_bp']:+.1f}`)"
    )


def _write_report(R: dict[str, Any]) -> None:
    lines: list[str] = []
    a = lines.append

    a("# E070 Amendment B4: Position × Volume × Trend × First Red Brick (`REPORT_B4_STATE.md`)")
    a("")
    a("- **Spec:** `research_reframe/l7_design/L7_PATTERN_EVENTS_SYNTHESIS_v0.2.md` §5 (frozen before seeing any B4 result)")
    a("- **Data Window:** Discovery `2013-04-01..2021-12-31` + Sign Check `2022-01-04..2024-12-31` (strictly `<= 2024-12-31`; zero `>= 2025` access)")
    a("- **Look Ledger:** B-family **3rd look** (`E070_B4` logged in `research_reframe/research_log/attempts.jsonl`)")
    a("- **State `S_B4` (strictly `<= t-1`):** `P_low` (`cl_adj[t-1]` in `<= 40%` of 250d range) ∧ `Acc` (`t-10..t-1` range `<= 8%`, `avg5_amt >= 1.3 * med60_amt`, `>= 3` days `> med60_amt`) ∧ `Non-Downtrend` (`MA60[t-1] >= MA60[t-21]`).")
    a("- **Primary Rule (§5):** Holm-Bonferroni (`m=2`) across Outcome ② (B3 `14:55` swing expectancy, primary) and Outcome ① (`t+1 open -> t+6 open` 5d excess); entry-date clustered SE; requires `n_disc >= 300`, `p_holm < 0.05`, `>= 6/9` Discovery years positive, and `2022–24` positive to enter V1.1 candidate pool; otherwise close. SESOI = `+20 bp` for `EQUIVALENCE_NEGATION`.")
    a("")
    a("---")
    a("")
    a("## 0. Three-State Verdict Table (B4a: First Red Brick ∧ `S_B4` vs Non-Red-Brick in `S_B4`)")
    a("")
    a("| Control | Outcome | Disc `n_ev` / `n_ct` | Disc `Δ` (bp) | `SE_cl` (bp) | `t_cl` | `p_raw` | `p_Holm` | 90% Upper (bp) | Disc Pos Yrs | Rep `22–24` `Δ` (bp) | **Verdict** |")
    a("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")

    for ck, clbl in (("vs_same_day", "Same-Day Same-State"), ("vs_same_stock", "Same-Stock Same-State")):
        v = R["verdicts"][ck]
        for ok, olbl, pkey, vkey in (
            ("swing_1455", "**② B3 Swing Exp (Primary)**", "swing_1455_exp", "swing_1455_verdict"),
            ("fwd5_excess", "① 5d Excess (`t+1→t+6`)", "fwd5_excess", "fwd5_excess_verdict"),
        ):
            d = R["B4a"]["discovery"][ok][ck] if ok == "fwd5_excess" else R["B4a"]["discovery"][ok][ck]["diff_expectancy"]
            r = R["B4a"]["replication"][ok][ck] if ok == "fwd5_excess" else R["B4a"]["replication"][ok][ck]["diff_expectancy"]
            if "error" in d:
                a(f"| {clbl} | {olbl} | `{d.get('n_ev', 0)} / {d.get('n_ct', 0)}` | — | — | — | — | — | — | — | — | **{v[vkey]}** |")
            else:
                r_str = f"`{r['diff_bp']:+.1f}`" if "error" not in r else f"too few (`n={r.get('n_ev',0)}`)"
                a(
                    f"| {clbl} | {olbl} | `{d['n_ev']:,} / {d['n_ct']:,}` | `{d['diff_bp']:+.2f}` | `{d['se_cl_bp']:.2f}` | "
                    f"`{d['t_cl']:.2f}` | `{v['p_raw'][pkey]:.4f}` | `{v['p_holm'][pkey]:.4f}` | "
                    f"`{d['ci90_upper_bp']:+.1f}` | `{d['pos_years']}/{d['total_years']}` | {r_str} | **{v[vkey]}** |"
                )

    a("")
    # Add daily avg return companion row for B3 swing
    a("**B3 Swing Daily Average Return (`bp/day`, companion to ②):**")
    for ck, clbl in (("vs_same_day", "Same-Day Same-State"), ("vs_same_stock", "Same-Stock Same-State")):
        dd = R["B4a"]["discovery"]["swing_1455"][ck]["diff_daily_ret"]
        rd = R["B4a"]["replication"]["swing_1455"][ck]["diff_daily_ret"]
        a(f"- **{clbl}:** Discovery {_fmt_diff(dd)}; Replication `2022–24` {_fmt_diff(rd)}.")
    a("")
    a("---")
    a("")
    a("## 1. State Funnel & Sample Sizes")
    a("")
    a("| Span | Eligible `14:55` Stock-Days | `P_low` (`<=40%`) | `Acc` (Low+Tight+Vol) | `S_B4` (`Acc ∧ Non-Down`) | **B4a `14:55` Events** | B4a `5d` EOD Events | B4c `Top` `14:55` Events |")
    a("|---|---:|---:|---:|---:|---:|---:|---:|")
    for sk, slbl in (("discovery", "Discovery (2013-04..2021-12)"), ("replication", "Replication (2022–24)")):
        c = R["state_counts"][sk]
        a(
            f"| {slbl} | {c['elig_1455_stock_days']:,} | {c['P_low_stock_days']:,} | {c['Acc_stock_days']:,} | "
            f"{c['State_B4_stock_days']:,} | **{c['B4a_events_1455']:,}** | {c['B4a_events_5d_eod']:,} | {c['B4c_top_events_1455']:,} |"
        )
    a("")
    a("### 1.1 B4a Swing Trade Profile (`14:55` Entry → First Green Brick `14:55` Exit, T+1, 60d Cap, User Fees)")
    a("")
    a("| Span | Group | `n` | Win Rate | P/L Ratio | `MFE/|MAE|` | Expectancy (bp) | Daily Ret (bp/d) | Avg Hold (d) |")
    a("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for sk, slbl in (("discovery", "Disc"), ("replication", "Rep 22–24")):
        sw_sd = R["B4a"][sk]["swing_1455"]["vs_same_day"]
        sw_ss = R["B4a"][sk]["swing_1455"]["vs_same_stock"]
        for glbl, g in (
            ("**B4a Event (`FirstRed ∧ S_B4`)**", sw_sd["ev_summary"]),
            ("Ctrl Same-Day (`~Red ∧ S_B4`)", sw_sd["ct_summary"]),
            ("Ctrl Same-Stock (`~Red ∧ S_B4`)", sw_ss["ct_summary"]),
        ):
            if "error" in g:
                a(f"| {slbl} | {glbl} | {g.get('n',0)} | — | — | — | — | — | — |")
            else:
                a(
                    f"| {slbl} | {glbl} | {g['n']:,} | `{g['win_rate_pct']:.2f}%` | `{g['pl_ratio']:.3f}` | "
                    f"`{g['mfe_mae_ratio']:.3f}` | `{g['expectancy_bp']:+.2f}` | `{g['daily_ret_bp']:+.2f}` | `{g['avg_hold_days']:.2f}` |"
                )

    a("")
    a("---")
    a("")
    a("## 2. Secondary Test B4b (Does the State `S_B4` Itself Beat Random Eligible Days?)")
    a("")
    a("| Span | Control | ② B3 Swing Exp `Δ` (bp) | ② B3 Swing Daily `Δ` (bp/d) | ① 5d Excess `Δ` (bp) |")
    a("|---|---|---|---|---|")
    for sk, slbl in (("discovery", "Discovery"), ("replication", "Rep 22–24")):
        for ck, clbl in (("vs_same_day_random", "vs Same-Day Random"), ("vs_same_stock_random", "vs Same-Stock Random")):
            b_sw = R["B4b"][sk]["swing_1455"][ck]["diff_expectancy"]
            b_dr = R["B4b"][sk]["swing_1455"][ck]["diff_daily_ret"]
            b_5d = R["B4b"][sk]["fwd5_excess"][ck]
            a(f"| {slbl} | {clbl} | {_fmt_diff(b_sw)} | {_fmt_diff(b_dr)} | {_fmt_diff(b_5d)} |")

    a("")
    a("---")
    a("")
    a("## 3. Directional Check B4c (`First Red Brick ∧ Top`, High-Position High-Volume; Expected Negative)")
    a("")
    a("| Span | `n_1455` | Event Swing Exp (bp) | ② B3 Swing `Δ` vs Same-Day Non-Red (bp) | ① 5d Excess `Δ` vs Same-Day Non-Red (bp) |")
    a("|---|---:|---:|---|---|")
    for sk, slbl in (("discovery", "Discovery"), ("replication", "Rep 22–24")):
        c_sw = R["B4c"][sk]["swing_1455_vs_same_day_nonred"]
        c_5d = R["B4c"][sk]["fwd5_vs_same_day_nonred"]
        ev_s = c_sw["ev_summary"]
        ev_exp = f"`{ev_s['expectancy_bp']:+.1f}`" if "error" not in ev_s else "—"
        a(
            f"| {slbl} | {ev_s.get('n', 0):,} | {ev_exp} | "
            f"{_fmt_diff(c_sw['diff_expectancy'])} | {_fmt_diff(c_5d)} |"
        )

    a("")
    a("---")
    a("")
    a("## 4. Incremental Check Within Frozen `L1_orig` Top 10% (D10, Descriptive Only)")
    a("")
    a("| Span | `n_ev / n_ct` (`14:55`) | ② B3 Swing Exp `Δ` in D10 (bp) | ② B3 Swing Daily `Δ` in D10 (bp/d) | ① 5d Excess `Δ` in D10 (bp) |")
    a("|---|---:|---|---|---|")
    for sk, slbl in (("discovery", "Discovery"), ("replication", "Rep 22–24")):
        l_sw = R["B4a_L1_top10"][sk]["swing_1455_vs_state_nonred_in_D10"]
        l_5d = R["B4a_L1_top10"][sk]["fwd5_vs_state_nonred_in_D10"]
        de = l_sw["diff_expectancy"]
        a(
            f"| {slbl} | `{de.get('n_ev', 0):,} / {de.get('n_ct', 0):,}` | "
            f"{_fmt_diff(de)} | {_fmt_diff(l_sw['diff_daily_ret'])} | {_fmt_diff(l_5d)} |"
        )

    a("")
    a("---")
    a("")
    a("## 5. Per-Year Breakdown of B4a (`2013..2024`, vs Same-Day Same-State Non-Red-Brick)")
    a("")
    a("| Year | `14:55` `n_ev / n_ct` | Event Swing Exp (bp) | Ctrl Swing Exp (bp) | ② Swing `Δ` (bp) | `5d` `n_ev / n_ct` | ① 5d Excess `Δ` (bp) |")
    a("|---|---:|---:|---:|---:|---:|---:|")
    for sk in ("discovery", "replication"):
        by_sw = R["B4a"][sk]["swing_1455"]["vs_same_day"]["diff_expectancy"].get("by_year", {})
        by_5d = R["B4a"][sk]["fwd5_excess"]["vs_same_day"].get("by_year", {})
        all_yrs = sorted(set(by_sw.keys()) | set(by_5d.keys()))
        for yr in all_yrs:
            ys = by_sw.get(yr)
            y5 = by_5d.get(yr)
            s_n = f"`{ys['n_ev']} / {ys['n_ct']}`" if ys else "—"
            s_e = f"`{ys['ev_mean_bp']:+.1f}`" if ys else "—"
            s_c = f"`{ys['ct_mean_bp']:+.1f}`" if ys else "—"
            s_d = f"`{ys['diff_bp']:+.1f}`" if ys else "—"
            f_n = f"`{y5['n_ev']} / {y5['n_ct']}`" if y5 else "—"
            f_d = f"`{y5['diff_bp']:+.1f}`" if y5 else "—"
            a(f"| {yr} | {s_n} | {s_e} | {s_c} | {s_d} | {f_n} | {f_d} |")

    out_md = OUT_DIR / "REPORT_B4_STATE.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[B4] Saved {out_md}", flush=True)


if __name__ == "__main__":
    main()
