"""Strictly causal event definitions for L7 ROTATION (I084 / E067).

Spec: `research_reframe/l7_design/L7_ROTATION_SYNTHESIS_v0.2.md` §2, §3, §4, §6.

All definitions are computed strictly causally at day `t` close (2011-2012 warmup produces no signals):
- M   : Top-3 sectors by past 40-day excess return AND `amount_share > 60d median(amount_share)`.
- A   : M sector draws down >= a ({6%, 8%, 10%}) from 20d high AND `amount_share < 0.75 * 20d peak(amount_share)`.
        Active for 10 trading days; re-triggers within 20 trading days after end merge into the same `A-episode`.
- Placebo-A : Same weakening rule applied to mid-ranked sectors (40%..60% quantile of 40d excess return).
- L   : `excess_ret >= 2.5%` (absolute, not rank), `amount >= v * 20d median(amount)` (v in {1.5, 2.0, 2.5}),
        AND `up_frac >= 70%`.
- P   : `t-1` close in <= 40% quantile of its own past 250-day range (strictly lagged t-1).
- C   : Beta-Binomial posterior mean of prior L-event 5d excess return > 0; STRICTLY PURGED (`event_idx + 5 < t`),
        prior (alpha0, beta0) estimated ONLY from all-sector purged events with `outcome_end_idx < t`.
        Sectors with < 3 purged prior L events get the prior mean.
- Acc : P holds AND (1) t-10..t-1 high/low - 1 <= 8%; (2) within t-10..t-1, 5d avg amount >= 1.3 * 60d median
        AND >= 3 days with amount > 60d median (all strictly <= t-1).
- T   : `close_idx < ma250` AND `ma250(t) - ma250(t-60) < 0` -> excluded.
"""
from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl


DISCOVERY_START_DATE: dt.date = dt.date(2014, 3, 3)  # §12/v0.4: SW2014 launched 2014-02-21; 2011-01..2014-02 warm-up only


@dataclass(frozen=True)
class RotationParams:
    a_dd: float = 0.08          # Main param 1: {0.06, 0.08, 0.10}
    v_mult: float = 2.0         # Main param 2: {1.5, 2.0, 2.5}
    h_days: int = 5             # Main param 3: v0.4 primary holding window = 5d (sensitivity: {1, 10, 20})
    l_excess_thr: float = 0.025
    l_up_frac_thr: float = 0.70
    a_active_days: int = 10
    a_merge_gap_days: int = 20
    c_horizon: int = 5
    c_min_events: int = 3
    min_constituents: int = 10  # §12 Step 0 Amendment: sector qualifies for M/L only if >= 10 valid t-1 mcap members
    repeat_cooldown_days: int = 5  # v0.4 §1.3: suppress same-sector repeat launches within 5 trading days
    signal_start_date: dt.date = DISCOVERY_START_DATE


def _rolling_median_1d(x: np.ndarray, win: int) -> np.ndarray:
    T = len(x)
    out = np.full(T, np.nan, dtype=np.float64)
    for t in range(T):
        lo = max(0, t - win + 1)
        v = x[lo : t + 1]
        v = v[np.isfinite(v)]
        if len(v) >= max(5, win // 3):
            out[t] = float(np.median(v))
    return out


def _rolling_max_1d(x: np.ndarray, win: int) -> np.ndarray:
    T = len(x)
    out = np.full(T, np.nan, dtype=np.float64)
    for t in range(T):
        lo = max(0, t - win + 1)
        v = x[lo : t + 1]
        v = v[np.isfinite(v)]
        if len(v) > 0:
            out[t] = float(np.max(v))
    return out


def _rolling_min_1d(x: np.ndarray, win: int) -> np.ndarray:
    T = len(x)
    out = np.full(T, np.nan, dtype=np.float64)
    for t in range(T):
        lo = max(0, t - win + 1)
        v = x[lo : t + 1]
        v = v[np.isfinite(v)]
        if len(v) > 0:
            out[t] = float(np.min(v))
    return out


def _rolling_mean_1d(x: np.ndarray, win: int, min_periods: int | None = None) -> np.ndarray:
    T = len(x)
    mp = win if min_periods is None else min_periods
    out = np.full(T, np.nan, dtype=np.float64)
    for t in range(T):
        lo = max(0, t - win + 1)
        v = x[lo : t + 1]
        v = v[np.isfinite(v)]
        if len(v) >= mp:
            out[t] = float(np.mean(v))
    return out


def _estimate_beta_binomial_prior(successes: np.ndarray, trials: np.ndarray) -> tuple[float, float]:
    """Method-of-moments Beta-Binomial prior (alpha0, beta0) estimated strictly from purged <= t events."""
    ok = trials >= 1
    if ok.sum() < 2 or float(trials[ok].sum()) < 5:
        return 2.0, 2.0
    tot_n = float(trials[ok].sum())
    tot_k = float(successes[ok].sum())
    p_bar = np.clip(tot_k / tot_n, 0.05, 0.95)
    # Empirical variance across sectors weighted by trials
    rates = successes[ok] / trials[ok]
    var_emp = float(np.average((rates - p_bar) ** 2, weights=trials[ok]))
    n_bar = float(np.mean(trials[ok]))
    # Subtract binomial sampling variance p(1-p)/n_bar
    var_prior = max(var_emp - (p_bar * (1.0 - p_bar) / max(n_bar, 1.0)), 1e-4)
    strength = np.clip((p_bar * (1.0 - p_bar) / var_prior) - 1.0, 2.0, 50.0)
    return float(p_bar * strength), float((1.0 - p_bar) * strength)


def _compute_a_episodes(
    candidate_mask: np.ndarray,   # (T, S) bool — M sectors (for real A) or mid-ranked sectors (for Placebo-A)
    close_idx: np.ndarray,        # (T, S) float64
    amt_share: np.ndarray,        # (T, S) float64
    *,
    a_dd: float,
    active_days: int = 10,
    merge_gap_days: int = 20,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute weakening triggers, 10-day active mask, and merged A-episode IDs (-1 = inactive)."""
    T, S = close_idx.shape
    a_trig = np.zeros((T, S), dtype=bool)
    a_active = np.zeros((T, S), dtype=bool)
    a_ep_id = np.full((T, S), -1, dtype=np.int32)

    for s in range(S):
        hi20 = _rolling_max_1d(close_idx[:, s], 20)
        sh_hi20 = _rolling_max_1d(amt_share[:, s], 20)
        dd20 = np.where(np.isfinite(hi20) & (hi20 > 0.0), 1.0 - close_idx[:, s] / hi20, 0.0)
        weak = candidate_mask[:, s] & (dd20 >= a_dd) & np.isfinite(sh_hi20) & (amt_share[:, s] < 0.75 * sh_hi20)
        a_trig[:, s] = weak

        local_ep = 0
        cur_ep = -1
        rem_active = 0
        last_end_t = -10**9
        for t in range(T):
            if weak[t]:
                if cur_ep != -1 and (rem_active > 0 or (t - last_end_t) <= merge_gap_days):
                    # Extend / merge into same A-episode
                    rem_active = active_days
                else:
                    cur_ep = s * 10000 + local_ep
                    local_ep += 1
                    rem_active = active_days
            if rem_active > 0:
                a_active[t, s] = True
                a_ep_id[t, s] = cur_ep
                rem_active -= 1
                if rem_active == 0:
                    last_end_t = t

    return a_trig, a_active, a_ep_id


def detect_rotation_events(
    sector_df: pl.DataFrame,
    params: RotationParams = RotationParams(),
) -> dict[str, Any]:
    """Compute all §2/§3/§4 indicators and event tables strictly causally from `sector_df`.

    Required columns in `sector_df`: `date`, `sector`, `close_idx`, `high_idx`, `low_idx`,
    `ret`, `excess_ret`, `amount`, `amount_share`, `up_frac`.
    """
    df = sector_df.with_columns(pl.col("date").cast(pl.Date)).sort(["date", "sector"])
    dates = df["date"].unique().sort().to_list()
    sectors = df["sector"].unique().sort().to_list()
    T, S = len(dates), len(sectors)
    d_idx = {d: i for i, d in enumerate(dates)}
    s_idx = {s: i for i, s in enumerate(sectors)}

    def _pivot_arr(col: str) -> np.ndarray:
        arr = np.full((T, S), np.nan, dtype=np.float64)
        ds = df["date"].to_list()
        ss = df["sector"].to_list()
        vs = df[col].cast(pl.Float64).to_numpy()
        for d, s, v in zip(ds, ss, vs):
            arr[d_idx[d], s_idx[s]] = v
        return arr

    close_idx = _pivot_arr("close_idx")
    high_idx = _pivot_arr("high_idx")
    low_idx = _pivot_arr("low_idx")
    excess_ret = _pivot_arr("excess_ret")
    amount = _pivot_arr("amount")
    amt_share = _pivot_arr("amount_share")
    up_frac = _pivot_arr("up_frac")
    if "n_constituents" in df.columns:
        n_const = _pivot_arr("n_constituents")
        const_ok = np.isfinite(n_const) & (n_const >= float(params.min_constituents))
    else:
        if params.min_constituents > 1:
            raise KeyError("sector_df missing required 'n_constituents' column for min_constituents eligibility rule (§12).")
        const_ok = np.ones((T, S), dtype=bool)

    # 1. Per-sector strictly causal rolling statistics
    exc40 = np.full((T, S), np.nan, dtype=np.float64)
    sh_med60 = np.full((T, S), np.nan, dtype=np.float64)
    amt_med20 = np.full((T, S), np.nan, dtype=np.float64)
    amt_med60 = np.full((T, S), np.nan, dtype=np.float64)
    ma250 = np.full((T, S), np.nan, dtype=np.float64)
    P_mask = np.zeros((T, S), dtype=bool)
    Acc_mask = np.zeros((T, S), dtype=bool)
    T_excl = np.zeros((T, S), dtype=bool)

    for s in range(S):
        c = close_idx[:, s]
        hi = high_idx[:, s]
        lo = low_idx[:, s]
        er = excess_ret[:, s]
        am = amount[:, s]
        sh = amt_share[:, s]

        # 40-day cumulative excess return
        for t in range(T):
            l40 = max(0, t - 39)
            v = er[l40 : t + 1]
            if np.all(np.isfinite(v)) and len(v) >= 20:
                exc40[t, s] = float(np.sum(v))

        sh_med60[:, s] = _rolling_median_1d(sh, 60)
        amt_med20[:, s] = _rolling_median_1d(am, 20)
        amt_med60[:, s] = _rolling_median_1d(am, 60)
        ma250[:, s] = _rolling_mean_1d(c, 250, min_periods=120)

        # P: STRICTLY uses t-1 close vs past 250d range ending at t-1!
        for t in range(1, T):
            c_prev = c[t - 1]
            if not np.isfinite(c_prev):
                continue
            l250 = max(0, t - 250)
            win_c = c[l250:t]  # strictly <= t-1
            win_c = win_c[np.isfinite(win_c)]
            if len(win_c) >= 60:
                mn, mx = float(np.min(win_c)), float(np.max(win_c))
                if mx > mn + 1e-12:
                    pos = (c_prev - mn) / (mx - mn)
                    if pos <= 0.40:
                        P_mask[t, s] = True

        # Acc (H4): P holds AND strictly <= t-1 10-day consolidation + volume expansion
        for t in range(11, T):
            if not P_mask[t, s]:
                continue
            h10 = hi[t - 10 : t]
            l10 = lo[t - 10 : t]
            a10 = am[t - 10 : t]
            m60 = amt_med60[t - 1, s]
            if not (np.all(np.isfinite(h10)) and np.all(np.isfinite(l10)) and np.all(np.isfinite(a10)) and np.isfinite(m60) and m60 > 0.0):
                continue
            lo_min = float(np.min(l10))
            if lo_min <= 0.0:
                continue
            range_10 = float(np.max(h10)) / lo_min - 1.0
            avg5 = float(np.mean(a10[-5:]))
            days_gt = int(np.sum(a10 > m60))
            if range_10 <= 0.08 and avg5 >= 1.3 * m60 and days_gt >= 3:
                Acc_mask[t, s] = True

        # T (downtrend exclusion): close < ma250 AND 60-day slope of ma250 < 0
        for t in range(60, T):
            if np.isfinite(c[t]) and np.isfinite(ma250[t, s]) and np.isfinite(ma250[t - 60, s]):
                if c[t] < ma250[t, s] and (ma250[t, s] - ma250[t - 60, s]) < 0.0:
                    T_excl[t, s] = True

    # 2. M (Mainline): top-3 by exc40 AND amount_share > 60d median
    #    Placebo-M: mid-ranked (40%..60% quantile of exc40) AND amount_share > 60d median
    M_mask = np.zeros((T, S), dtype=bool)
    Placebo_M_mask = np.zeros((T, S), dtype=bool)
    for t in range(T):
        v = exc40[t]
        ok = const_ok[t] & np.isfinite(v) & np.isfinite(sh_med60[t]) & (amt_share[t] > sh_med60[t])
        n_ok = int(ok.sum())
        if n_ok >= 3:
            idx_ok = np.flatnonzero(ok)
            ord_ok = idx_ok[np.argsort(-v[idx_ok])]
            M_mask[t, ord_ok[:3]] = True
            # Mid-ranked 40%..60% for Placebo-A, strictly disjoint from top-3 M
            lo_q = max(3, int(math.floor(0.40 * n_ok)))
            hi_q = max(lo_q, int(math.ceil(0.60 * n_ok)))
            mid_cands = ord_ok[lo_q:hi_q]
            if len(mid_cands) > 0:
                mid_center = len(mid_cands) // 2
                mid_pick = mid_cands[max(0, mid_center - 1) : min(len(mid_cands), mid_center + 2)]
                Placebo_M_mask[t, mid_pick] = True

    # 3. v0.4 §1.1: Relative-drawdown A-episodes on cumulative excess_idx (relative to unified EW-sector benchmark)
    excess_idx = np.ones((T, S), dtype=np.float64)
    for s in range(S):
        cur = 1.0
        for t in range(T):
            er = excess_ret[t, s]
            if np.isfinite(er):
                cur *= (1.0 + er)
            excess_idx[t, s] = cur

    A_trig, A_active, A_ep_id = _compute_a_episodes(
        M_mask, excess_idx, amt_share,
        a_dd=params.a_dd, active_days=params.a_active_days, merge_gap_days=params.a_merge_gap_days,
    )
    PlA_trig, PlA_active, PlA_ep_id = _compute_a_episodes(
        Placebo_M_mask, excess_idx, amt_share,
        a_dd=params.a_dd, active_days=params.a_active_days, merge_gap_days=params.a_merge_gap_days,
    )

    # v0.4 §3: Merge overlapping sector-level A-episodes into market-level super-episodes
    super_ep_id = merge_super_episodes(A_active)

    # 4. L (Ignition): excess_ret >= 2.5%, amount >= v * amt_med20, up_frac >= 0.70, n_constituents >= min_constituents
    L_mask = (
        const_ok
        & np.isfinite(excess_ret)
        & (excess_ret >= params.l_excess_thr)
        & np.isfinite(amt_med20)
        & (amt_med20 > 0.0)
        & (amount >= params.v_mult * amt_med20)
        & np.isfinite(up_frac)
        & (up_frac >= params.l_up_frac_thr)
    )

    # 5. C (Quality / 成色): strictly purged Beta-Binomial posterior mean
    #    For day t, ONLY L events at tau with tau + c_horizon < t (outcome fully realized before t!)
    #    are visible to BOTH the sector count AND the all-sector Beta-Binomial prior!
    H_c = int(params.c_horizon)
    l_outcome_pos = np.full((T, S), np.nan, dtype=np.float64)
    for tau in range(T - H_c):
        for s in range(S):
            if L_mask[tau, s]:
                fwd = excess_ret[tau + 1 : tau + 1 + H_c, s]
                if np.all(np.isfinite(fwd)):
                    l_outcome_pos[tau, s] = 1.0 if float(np.sum(fwd)) > 0.0 else 0.0

    C_val = np.full((T, S), np.nan, dtype=np.float64)
    C_prior_mean = np.full(T, np.nan, dtype=np.float64)
    C_avail = np.zeros((T, S), dtype=bool)
    cum_trials = np.zeros(S, dtype=np.float64)
    cum_succ = np.zeros(S, dtype=np.float64)

    for t in range(T):
        # Strictly purge: release events at tau = t - H_c - 1 whose outcome ended at t - 1 < t
        tau_ready = t - H_c - 1
        if tau_ready >= 0:
            for s in range(S):
                v = l_outcome_pos[tau_ready, s]
                if np.isfinite(v):
                    cum_trials[s] += 1.0
                    cum_succ[s] += v

        alpha0, beta0 = _estimate_beta_binomial_prior(cum_succ, cum_trials)
        p_prior = alpha0 / (alpha0 + beta0)
        C_prior_mean[t] = p_prior
        for s in range(S):
            if cum_trials[s] >= params.c_min_events:
                C_val[t, s] = (cum_succ[s] + alpha0) / (cum_trials[s] + alpha0 + beta0)
                C_avail[t, s] = True
            else:
                C_val[t, s] = p_prior
                C_avail[t, s] = False

    # 6. Primary Signal: active A-episode (from some other sector m != s) AND L ∧ P ∧ ¬T ∧ (C >= median C)
    #    Warmup (< signal_start_date) produces NO signals!
    primary_sig = np.zeros((T, S), dtype=bool)
    placebo_sig = np.zeros((T, S), dtype=bool)
    primary_ep_id = np.full((T, S), -1, dtype=np.int32)
    placebo_ep_id = np.full((T, S), -1, dtype=np.int32)

    for t in range(T):
        if dates[t] < params.signal_start_date:
            continue
        c_med = float(np.nanmedian(C_val[t])) if np.any(np.isfinite(C_val[t])) else 0.5
        active_a_secs = np.flatnonzero(A_active[t])
        active_pla_secs = np.flatnonzero(PlA_active[t])
        for s in range(S):
            if not (L_mask[t, s] and P_mask[t, s] and (not T_excl[t, s]) and (C_val[t, s] >= c_med)):
                continue
            # Real A: must be an active A-episode from a DIFFERENT sector (s != m)
            other_a = [m for m in active_a_secs if m != s]
            if other_a:
                primary_sig[t, s] = True
                primary_ep_id[t, s] = int(A_ep_id[t, other_a[0]])
            # Placebo A: active Placebo-A from a DIFFERENT sector
            other_pla = [m for m in active_pla_secs if m != s]
            if other_pla:
                placebo_sig[t, s] = True
                placebo_ep_id[t, s] = int(PlA_ep_id[t, other_pla[0]])

    return {
        "dates": dates,
        "sectors": sectors,
        "M_mask": M_mask,
        "Placebo_M_mask": Placebo_M_mask,
        "A_trig": A_trig,
        "A_active": A_active,
        "A_ep_id": A_ep_id,
        "super_ep_id": super_ep_id,
        "PlA_trig": PlA_trig,
        "PlA_active": PlA_active,
        "PlA_ep_id": PlA_ep_id,
        "L_mask": L_mask,
        "P_mask": P_mask,
        "Acc_mask": Acc_mask,
        "T_excl": T_excl,
        "C_val": C_val,
        "C_prior_mean": C_prior_mean,
        "C_avail": C_avail,
        "primary_sig": primary_sig,
        "primary_ep_id": primary_ep_id,
        "placebo_sig": placebo_sig,
        "placebo_ep_id": placebo_ep_id,
        "excess_ret": excess_ret,
        "excess_idx": excess_idx,
        "amt_share": amt_share,
        "const_ok": const_ok,
    }


def merge_super_episodes(A_active: np.ndarray) -> np.ndarray:
    """v0.4 §3: Merge overlapping/contiguous sector-level A-episodes into market-level super-episodes.

    Returns 1D int32 array of shape `(T,)` where contiguous stretches of `A_active.any(axis=1)`
    share a single non-negative super-episode ID (`0, 1, 2, ...`), and `-1` on inactive days.
    """
    T = A_active.shape[0]
    any_a = np.any(A_active, axis=1)
    super_ep = np.full(T, -1, dtype=np.int32)
    ep_counter = 0
    in_ep = False
    for t in range(T):
        if any_a[t]:
            if not in_ep:
                in_ep = True
                cur_id = ep_counter
                ep_counter += 1
            super_ep[t] = cur_id
        else:
            in_ep = False
    return super_ep


def build_v04_cluster_ids(
    event_t_indices: np.ndarray,
    super_ep_id: np.ndarray,
    *,
    a0_block_days: int = 10,
) -> np.ndarray:
    """v0.4 §3 symmetric clustering:
      - A=1 days (`super_ep_id[t] >= 0`): cluster by merged super-episode ID (`>= 0`).
      - A=0 days (`super_ep_id[t] == -1`): cluster by non-overlapping `a0_block_days` (10-trading-day)
        contiguous blocks that reset at every super-episode boundary (negative IDs `-1, -2, ...`).
    """
    T = len(super_ep_id)
    day_cluster = np.empty(T, dtype=np.int64)
    neg_block = -1
    a0_run = 0
    for t in range(T):
        if super_ep_id[t] >= 0:
            day_cluster[t] = int(super_ep_id[t])
            if a0_run > 0:
                neg_block -= 1
                a0_run = 0
        else:
            if a0_run >= a0_block_days:
                neg_block -= 1
                a0_run = 0
            day_cluster[t] = neg_block
            a0_run += 1
    return day_cluster[np.asarray(event_t_indices, dtype=np.int64)]


def apply_v04_exclusions(
    L_mask: np.ndarray,
    A_active: np.ndarray,
    dates: list[dt.date],
    *,
    start_date: dt.date = DISCOVERY_START_DATE,
    end_date: dt.date = dt.date(2021, 12, 10),
    repeat_cooldown_days: int = 5,
    right_boundary_days: int = 6,
) -> tuple[np.ndarray, dict[str, int]]:
    """v0.4 §1.3 exclusions on candidate L events:
      1. Date window `[start_date, end_date]` AND right-boundary guard `t + right_boundary_days` exists and `<= end_date`;
      2. Self-rebound exclusion: drop `(t, s)` when `s` is the ONLY active retreating mainline on day `t`;
      3. 5-trading-day repeat-launch exclusion: per sector `s`, keep only the first launch within `repeat_cooldown_days`.
    """
    T, S = L_mask.shape
    a_cnt = A_active.sum(axis=1)  # (T,)
    elig = np.zeros((T, S), dtype=bool)
    stats = {
        "raw_L_in_window": 0,
        "excl_right_boundary": 0,
        "excl_self_rebound": 0,
        "excl_repeat_5d": 0,
        "kept_events": 0,
    }

    last_kept_t = np.full(S, -10**9, dtype=np.int64)
    for t in range(T):
        d = dates[t]
        if d < start_date or d > end_date:
            continue
        rb_ok = (t + right_boundary_days < T) and (dates[t + right_boundary_days] <= end_date)
        for s in range(S):
            if not L_mask[t, s]:
                continue
            stats["raw_L_in_window"] += 1
            if not rb_ok:
                stats["excl_right_boundary"] += 1
                continue
            if bool(A_active[t, s]) and int(a_cnt[t]) == 1:
                stats["excl_self_rebound"] += 1
                continue
            if (t - int(last_kept_t[s])) <= repeat_cooldown_days:
                stats["excl_repeat_5d"] += 1
                continue
            elig[t, s] = True
            last_kept_t[s] = t
            stats["kept_events"] += 1
    return elig, stats


def compute_flow_linkage(
    amt_share: np.ndarray,
    A_active: np.ndarray,
    *,
    event_mask: np.ndarray | None = None,
    window: int = 250,
    min_periods: int = 60,
) -> tuple[np.ndarray, np.ndarray]:
    """v0.4 §2 H1-relay causal flow-linkage `link_{s,m}` strictly from `t-window..t-1` (NEVER day t!).

    For each `(t, s)` where some other mainline `m != s` is active in `A_active[t]`:
      - Pick the active `m != s` with the largest `amt_share[t, m]`.
      - Compute `link_{s,m}(t) = -corr(delta_share_m, delta_share_s)` over `tau in [t-window, t-1]`.
    Returns `(link_mat, primary_m_mat)` of shapes `(T, S)`.
    """
    T, S = amt_share.shape
    dshare = np.full((T, S), np.nan, dtype=np.float64)
    dshare[1:] = amt_share[1:] - amt_share[:-1]

    link_mat = np.full((T, S), np.nan, dtype=np.float64)
    primary_m = np.full((T, S), -1, dtype=np.int32)

    for t in range(1, T):
        act_m = np.flatnonzero(A_active[t])
        if len(act_m) == 0:
            continue
        if event_mask is not None:
            s_iter = np.flatnonzero(event_mask[t])
        else:
            s_iter = range(S)
        lo = max(1, t - window)  # dshare[tau] uses amt_share[tau] - amt_share[tau-1], so tau <= t-1 uses strictly <= t-1
        hi = t                   # exclusive -> last index is t-1!
        for s in s_iter:
            other_m = act_m[act_m != s]
            if len(other_m) == 0:
                continue
            # Pick active mainline with largest amt_share on day t (v0.4 §2)
            sh_vals = np.where(np.isfinite(amt_share[t, other_m]), amt_share[t, other_m], -1.0)
            m_best = int(other_m[int(np.argmax(sh_vals))])
            primary_m[t, s] = m_best

            dm = dshare[lo:hi, m_best]
            ds = dshare[lo:hi, s]
            ok = np.isfinite(dm) & np.isfinite(ds)
            if int(ok.sum()) >= min_periods:
                xm = dm[ok] - float(np.mean(dm[ok]))
                xs = ds[ok] - float(np.mean(ds[ok]))
                denom = math.sqrt(float(np.sum(xm * xm)) * float(np.sum(xs * xs)))
                if denom > 1e-12:
                    link_mat[t, s] = -float(np.sum(xm * xs)) / denom
    return link_mat, primary_m


def build_frequency_matched_placebo_a(
    Placebo_M_mask: np.ndarray,
    excess_idx: np.ndarray,
    amt_share: np.ndarray,
    event_mask: np.ndarray,
    *,
    target_n_a1: int,
    active_days: int = 10,
    merge_gap_days: int = 20,
) -> tuple[np.ndarray, float, int]:
    """v0.4 §2 frequency-matched Placebo-A on mid-ranked (40-60%) sectors using the same relative-drawdown rule.

    Calibrates the placebo drawdown threshold `a_pl` on a deterministic grid purely by event count
    (ZERO returns touched!) so `n_PlA1` on `event_mask` matches `target_n_a1` as closely as possible.
    Returns `(PlA_active_matched, best_a_pl, best_n_pla1)`.
    """
    ts, ss = np.nonzero(event_mask)
    if len(ts) == 0 or target_n_a1 <= 0:
        return np.zeros_like(Placebo_M_mask, dtype=bool), 0.08, 0

    grid = [round(0.005 * k, 4) for k in range(1, 41)]  # 0.5% .. 20.0% in 0.5% steps
    best_diff = 10**9
    best_a = 0.08
    best_act: np.ndarray | None = None
    best_n = 0

    for a_pl in grid:
        _, pla_act, _ = _compute_a_episodes(
            Placebo_M_mask, excess_idx, amt_share,
            a_dd=a_pl, active_days=active_days, merge_gap_days=merge_gap_days,
        )
        # Count events where some OTHER sector m != s is in Placebo-A
        pla_cnt_t = pla_act.sum(axis=1)
        is_pla = (pla_cnt_t[ts] - pla_act[ts, ss].astype(np.int32)) > 0
        n_pla = int(is_pla.sum())
        diff = abs(n_pla - target_n_a1)
        if diff < best_diff:
            best_diff = diff
            best_a = a_pl
            best_act = pla_act
            best_n = n_pla
            if diff == 0:
                break

    assert best_act is not None
    return best_act, best_a, best_n


def summarize_step0_counts_only(
    ev: dict[str, Any],
    *,
    start_date: dt.date = DISCOVERY_START_DATE,
    end_date: dt.date = dt.date(2021, 12, 31),
    assumed_5d_excess_sd: float = 0.035,
) -> dict[str, Any]:
    """§6 Step 0: Event counts and MDE80 ONLY (ZERO returns or outcome metrics!)."""
    dates: list[dt.date] = ev["dates"]
    sectors: list[str] = ev["sectors"]
    m_d = np.array([start_date <= d <= end_date for d in dates], dtype=bool)
    idx_d = np.flatnonzero(m_d)

    A_ep = ev["A_ep_id"][idx_d]
    L_m = ev["L_mask"][idx_d]
    P_m = ev["P_mask"][idx_d]
    Sig = ev["primary_sig"][idx_d]
    Sig_ep = ev["primary_ep_id"][idx_d]
    C_av = ev["C_avail"][idx_d]

    uniq_a_eps = sorted({int(x) for x in A_ep[A_ep >= 0].tolist()})
    n_a_eps = len(uniq_a_eps)
    n_l = int(L_m.sum())
    n_lp = int((L_m & P_m).sum())
    n_sig_events = int(Sig.sum())
    n_sig_days = int(np.sum(np.any(Sig, axis=1)))
    c_avail_rate = float(C_av[L_m & P_m].mean()) if n_lp > 0 else 0.0

    # Estimate clustered MDE80 for 5-day excess return using ONLY event-cluster structure
    # (zero outcome returns read!): SE_cluster ≈ sd_5d * sqrt(sum_g n_g^2) / N_total * sqrt(1 + (m_bar - 1)*icc)
    ep_counts = []
    if n_sig_events > 0:
        for ep in sorted({int(x) for x in Sig_ep[Sig].tolist() if x >= 0}):
            ep_counts.append(int(np.sum(Sig & (Sig_ep == ep))))
    g_sig = len(ep_counts)
    if g_sig >= 2:
        n_tot = float(sum(ep_counts))
        # Conservative cluster-level effective N with ICC=0.25 within same A-episode
        icc = 0.25
        eff_var = sum(c * (1.0 + (c - 1.0) * icc) for c in ep_counts) / (n_tot * n_tot)
        se_est = assumed_5d_excess_sd * math.sqrt(eff_var)
        mde80_est = 2.8016 * se_est
    else:
        se_est = float("nan")
        mde80_est = float("nan")

    # Per-year breakdown (counts only, zero returns)
    per_year: dict[str, dict[str, Any]] = {}
    for yr in sorted({dates[t].year for t in idx_d}):
        my = np.array([dates[t].year == yr for t in idx_d], dtype=bool)
        a_y = A_ep[my]
        l_y = L_m[my]
        p_y = P_m[my]
        s_y = Sig[my]
        per_year[str(yr)] = {
            "a_episodes": len({int(x) for x in a_y[a_y >= 0].tolist()}),
            "L_events": int(l_y.sum()),
            "LP_events": int((l_y & p_y).sum()),
            "primary_sig_days": int(np.sum(np.any(s_y, axis=1))),
            "primary_sig_events": int(s_y.sum()),
            "c_avail_frac_in_LP": round(float(C_av[my][l_y & p_y].mean()), 4) if (l_y & p_y).any() else 0.0,
        }

    # §6 Handover recognition check (records ONLY which sectors were recognized, ZERO returns!)
    handover_windows = {
        "2013_TMT_ChiNext": (dt.date(2013, 1, 1), dt.date(2013, 12, 31)),
        "2019_Semiconductors": (dt.date(2019, 1, 1), dt.date(2019, 12, 31)),
        "2020_2021_Baijiu_NewEnergy": (dt.date(2020, 1, 1), dt.date(2021, 12, 31)),
    }
    handover_rec: dict[str, dict[str, Any]] = {}
    for label, (w_st, w_en) in handover_windows.items():
        mw = np.array([w_st <= d <= w_en for d in dates], dtype=bool)
        tw = np.flatnonzero(mw)
        m_counts = {sectors[s]: int(ev["M_mask"][tw, s].sum()) for s in range(len(sectors)) if ev["M_mask"][tw, s].any()}
        sig_counts = {sectors[s]: int(ev["primary_sig"][tw, s].sum()) for s in range(len(sectors)) if ev["primary_sig"][tw, s].any()}
        top_m = sorted(m_counts.items(), key=lambda x: -x[1])[:8]
        top_sig = sorted(sig_counts.items(), key=lambda x: -x[1])[:8]
        handover_rec[label] = {
            "top_M_sectors_days": top_m,
            "top_primary_sig_sectors": top_sig,
        }

    meets_gate = bool(n_a_eps >= 25 and n_sig_events >= 80 and math.isfinite(mde80_est) and mde80_est <= 0.015)
    return {
        "window": f"{start_date}..{end_date}",
        "independent_A_episodes": n_a_eps,
        "L_events": n_l,
        "LP_events": n_lp,
        "primary_sig_days": n_sig_days,
        "primary_sig_events": n_sig_events,
        "primary_sig_clusters": g_sig,
        "c_avail_rate_in_LP": round(c_avail_rate, 4),
        "mde80_5d_excess_est_pct": round(mde80_est * 100.0, 3) if math.isfinite(mde80_est) else None,
        "underpowered_gt_1_5pct": bool(math.isfinite(mde80_est) and mde80_est > 0.015),
        "meets_step0_gate": meets_gate,
        "per_year": per_year,
        "handover_recognition": handover_rec,
    }
