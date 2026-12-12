"""E070 Study B (I088-1): First Red Brick — TDX recursive SMA brick indicator & event study.

Spec: `research_reframe/l7_design/L7_PATTERN_EVENTS_SYNTHESIS_v0.2.md` §2.
- Exact TDX recursive SMA(X, N, 1): Y_t = (X_t + (N-1)*Y_{t-1}) / N, initialized at first valid X.
- K in [0, 100]; when 4d HHV == LLV, K takes previous value.
- Brick = max(SMA(K, 4, 1) + SMA(SMA(K, 6, 1), 6, 1) - 14, 0).
- Zero-brick days (brick == 0) do NOT count as red/green transitions.
- Event: first red brick after >= 2 consecutive green bricks (computed at day t close).
- B1: daily paired diff vs Control 2b (same >=2 green bg, stayed green) AND Control 2c (matched stock).
- B2: daily cross-sectional regression on FROZEN L1_orig rank (NEVER L_V1!).
- Historical stock follow-through rate strictly purged (`s + 6 <= t`) with causal Empirical Bayes prior.
"""
from __future__ import annotations

import datetime as dt
import math
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from research_reframe.common.stats import newey_west_mean, paired_stationary_bootstrap_mean_diff


# ---------------------------------------------------------------------------
# 1. Exact TDX Recursive SMA & Brick Indicator (original + simplified)
# ---------------------------------------------------------------------------

def tdx_sma_1d(x: np.ndarray, n: int) -> np.ndarray:
    """TDX recursive SMA(X, N, 1): Y_t = (X_t + (N-1)*Y_{t-1}) / N, initialized at first finite X."""
    xv = np.asarray(x, dtype=np.float64)
    out = np.full(len(xv), np.nan, dtype=np.float64)
    alpha = 1.0 / float(n)
    one_m = (float(n) - 1.0) / float(n)
    prev = float("nan")
    for t in range(len(xv)):
        v = xv[t]
        if np.isfinite(v):
            if not np.isfinite(prev):
                prev = v
            else:
                prev = alpha * v + one_m * prev
            out[t] = prev
        else:
            out[t] = float("nan")
    return out


def tdx_sma_2d(X: np.ndarray, n: int) -> np.ndarray:
    """Vectorized across columns `(T, S)` TDX recursive SMA(X, N, 1)."""
    Xm = np.asarray(X, dtype=np.float64)
    T, S = Xm.shape
    out = np.full((T, S), np.nan, dtype=np.float64)
    alpha = 1.0 / float(n)
    one_m = (float(n) - 1.0) / float(n)
    prev = np.full(S, np.nan, dtype=np.float64)
    for t in range(T):
        v = Xm[t]
        fin = np.isfinite(v)
        first = fin & (~np.isfinite(prev))
        cont = fin & np.isfinite(prev)
        prev[first] = v[first]
        prev[cont] = alpha * v[cont] + one_m * prev[cont]
        out[t, fin] = prev[fin]
    return out


def compute_stoch_k4_1d(high: np.ndarray, low: np.ndarray, close: np.ndarray) -> np.ndarray:
    """4-day stochastic K in [0, 100]; when HHV(4) == LLV(4), K takes previous value."""
    h = np.asarray(high, dtype=np.float64)
    l = np.asarray(low, dtype=np.float64)
    c = np.asarray(close, dtype=np.float64)
    T = len(c)
    k = np.full(T, np.nan, dtype=np.float64)
    prev_k = 50.0
    for t in range(T):
        if t < 3:
            continue
        hw = h[t - 3 : t + 1]
        lw = l[t - 3 : t + 1]
        if not (np.all(np.isfinite(hw)) and np.all(np.isfinite(lw)) and np.isfinite(c[t])):
            continue
        hhv = float(np.max(hw))
        llv = float(np.min(lw))
        rng = hhv - llv
        if rng <= 1e-12:
            val = prev_k
        else:
            val = float(np.clip(100.0 * (c[t] - llv) / rng, 0.0, 100.0))
        k[t] = val
        prev_k = val
    return k


def compute_stoch_k4_2d(high: np.ndarray, low: np.ndarray, close: np.ndarray) -> np.ndarray:
    """Vectorized `(T, S)` 4-day stochastic K in [0, 100]; carries previous K when HHV == LLV."""
    T, S = close.shape
    k = np.full((T, S), np.nan, dtype=np.float64)
    prev_k = np.full(S, 50.0, dtype=np.float64)
    for t in range(3, T):
        hw = high[t - 3 : t + 1]
        lw = low[t - 3 : t + 1]
        ok = np.all(np.isfinite(hw), axis=0) & np.all(np.isfinite(lw), axis=0) & np.isfinite(close[t])
        if not np.any(ok):
            continue
        hhv = np.max(hw[:, ok], axis=0)
        llv = np.min(lw[:, ok], axis=0)
        rng = hhv - llv
        flat = rng <= 1e-12
        val = np.where(flat, prev_k[ok], np.clip(100.0 * (close[t, ok] - llv) / np.where(flat, 1.0, rng), 0.0, 100.0))
        k[t, ok] = val
        prev_k[ok] = val
    return k


def compute_tdx_brick_original_1d(high: np.ndarray, low: np.ndarray, close: np.ndarray) -> np.ndarray:
    """Step-by-step original TDX formula (禽1A..禽6A) for unit-test exact equivalence check (< 1e-9)."""
    k = compute_stoch_k4_1d(high, low, close)
    q1a = 10.0 - k
    q2a = 100.0 + tdx_sma_1d(q1a, 4)          # == 110 - SMA(K, 4, 1)
    q4a = tdx_sma_1d(k, 6)
    q5a = tdx_sma_1d(q4a, 6) + 100.0
    q6a = q5a - q2a                            # == SMA(K,4) + SMA(SMA(K,6),6) - 10
    return np.where(np.isfinite(q6a), np.maximum(q6a - 4.0, 0.0), np.nan)


def compute_tdx_brick_simplified_2d(high: np.ndarray, low: np.ndarray, close: np.ndarray) -> np.ndarray:
    """Simplified vectorized `(T, S)` TDX brick: `max(SMA(K,4,1) + SMA(SMA(K,6,1),6,1) - 14, 0)`."""
    k = compute_stoch_k4_2d(high, low, close)
    s4 = tdx_sma_2d(k, 4)
    s66 = tdx_sma_2d(tdx_sma_2d(k, 6), 6)
    raw = s4 + s66 - 14.0
    return np.where(np.isfinite(raw), np.maximum(raw, 0.0), np.nan)


def detect_brick_states_2d(brick: np.ndarray) -> dict[str, np.ndarray]:
    """Classify red/green bricks & first-red-after->=2-green events strictly causally.

    Zero-brick rule (v0.2 §2): days with `brick == 0` do NOT participate in red/green transitions.
    Returns `(T, S)` arrays:
      - `is_red`, `is_green`: bool
      - `green_streak`: int16 current consecutive green-brick length (0 if not green)
      - `prior_green_streak`: int16 green streak immediately before a red brick
      - `first_red_event`: bool (`is_red` AND `prior_green_streak >= 2`)
      - `bg_ge2_green_stay`: bool (`is_green` AND `prev_green_streak >= 2`, for Control 2b!)
      - `brick_height`: float64 (`|brick[t] - prev_nonzero_brick|`)
      - `engulf_ratio`: float64 (`sqrt(red_height / prev_green_height)` on `first_red_event`)
    """
    T, S = brick.shape
    is_red = np.zeros((T, S), dtype=bool)
    is_green = np.zeros((T, S), dtype=bool)
    green_streak = np.zeros((T, S), dtype=np.int16)
    prior_green_streak = np.zeros((T, S), dtype=np.int16)
    first_red_event = np.zeros((T, S), dtype=bool)
    bg_ge2_green_stay = np.zeros((T, S), dtype=bool)
    brick_height = np.full((T, S), np.nan, dtype=np.float64)
    engulf_ratio = np.full((T, S), np.nan, dtype=np.float64)

    prev_nz = np.full(S, np.nan, dtype=np.float64)
    cur_g_len = np.zeros(S, dtype=np.int16)
    last_g_height = np.full(S, np.nan, dtype=np.float64)

    for t in range(T):
        b = brick[t]
        pos = np.isfinite(b) & (b > 0.0)
        has_prev = pos & np.isfinite(prev_nz)

        red_t = has_prev & (b > prev_nz)
        grn_t = has_prev & (b < prev_nz)

        is_red[t] = red_t
        is_green[t] = grn_t

        # Control 2b: already had >= 2 green bricks before today AND stayed green today
        bg_ge2_green_stay[t] = grn_t & (cur_g_len >= 2)

        # First red brick after >= 2 consecutive green bricks
        fr_t = red_t & (cur_g_len >= 2)
        first_red_event[t] = fr_t
        prior_green_streak[t, red_t] = cur_g_len[red_t]

        # Heights & engulfing ratio
        h_red = b[red_t] - prev_nz[red_t]
        h_grn = prev_nz[grn_t] - b[grn_t]
        brick_height[t, red_t] = h_red
        brick_height[t, grn_t] = h_grn

        if np.any(fr_t):
            lg = last_g_height[fr_t]
            rh = b[fr_t] - prev_nz[fr_t]
            ok_e = np.isfinite(lg) & (lg > 1e-12) & (rh > 0.0)
            er = np.full(int(fr_t.sum()), np.nan, dtype=np.float64)
            er[ok_e] = np.sqrt(rh[ok_e] / lg[ok_e])
            engulf_ratio[t, fr_t] = er

        # Update running state (ONLY on non-zero brick transitions!)
        cur_g_len[grn_t] = np.minimum(cur_g_len[grn_t] + 1, 30000)
        last_g_height[grn_t] = h_grn
        cur_g_len[red_t] = 0
        green_streak[t, grn_t] = cur_g_len[grn_t]

        # Update prev_nz ONLY where brick > 0 (brick == 0 skipped per v0.2 §2!)
        prev_nz[pos] = b[pos]

    return {
        "is_red": is_red,
        "is_green": is_green,
        "green_streak": green_streak,
        "prior_green_streak": prior_green_streak,
        "first_red_event": first_red_event,
        "bg_ge2_green_stay": bg_ge2_green_stay,
        "brick_height": brick_height,
        "engulf_ratio": engulf_ratio,
    }


def compute_purged_follow_through_rate(
    first_red_event: np.ndarray,
    fwd_5d_excess: np.ndarray,
    *,
    purge_lag: int = 6,
    eb_strength: float = 5.0,
) -> np.ndarray:
    """v0.2 §2 causal stock historical follow-through rate strictly purged (`s + 6 <= t`) with EB shrinkage.

    Only past events `s <= t - purge_lag` (whose `s+1 open -> s+6 open` outcome realized at `s+6 <= t`)
    contribute to BOTH the stock's own count AND the market-wide expanding prior!
    """
    T, S = first_red_event.shape
    out = np.full((T, S), np.nan, dtype=np.float64)
    stock_n = np.zeros(S, dtype=np.float64)
    stock_k = np.zeros(S, dtype=np.float64)
    tot_n = 0.0
    tot_k = 0.0

    for t in range(T):
        s_rel = t - purge_lag
        if s_rel >= 0:
            ev_s = first_red_event[s_rel] & np.isfinite(fwd_5d_excess[s_rel])
            if np.any(ev_s):
                succ = (fwd_5d_excess[s_rel, ev_s] > 0.0).astype(np.float64)
                stock_n[ev_s] += 1.0
                stock_k[ev_s] += succ
                tot_n += float(len(succ))
                tot_k += float(np.sum(succ))
        p_prior = (tot_k / tot_n) if tot_n >= 20.0 else 0.50
        ev_now = first_red_event[t]
        if np.any(ev_now):
            out[t, ev_now] = (stock_k[ev_now] + eb_strength * p_prior) / (stock_n[ev_now] + eb_strength)
    return out


# ---------------------------------------------------------------------------
# 2. Daily Paired Inference Helper (Newey-West HAC + Stationary Block Bootstrap)
# ---------------------------------------------------------------------------

def summarize_daily_series(
    dates: list[dt.date],
    vals: np.ndarray,
    *,
    hac_lag: int = 5,
    boot_block: int = 20,
    n_boot: int = 2000,
    seed: int = 20261211,
) -> dict[str, Any]:
    """Compute mean (bp), NW-HAC SE/t/one-sided p, 90% CI upper, block-boot p, and per-year signs."""
    arr = np.asarray(vals, dtype=np.float64)
    ok = np.isfinite(arr)
    v = arr[ok]
    d_ok = [dates[i] for i in range(len(dates)) if ok[i]]
    if len(v) < 10:
        return {"n_days": int(len(v)), "error": "too_few_days"}

    nw = newey_west_mean(v, lag=hac_lag)
    mean_v = float(nw["mean"])
    se_v = float(nw["se"])
    t_v = float(nw["t"])
    from scipy import stats as sp_stats
    p_pos_hac = float(sp_stats.t.sf(t_v, df=max(len(v) - 1, 1)))
    # 90% two-sided CI upper bound (one-sided 95% upper bound for SESOI equivalence negation)
    ci90_upper = mean_v + float(sp_stats.t.ppf(0.95, df=max(len(v) - 1, 1))) * se_v

    # Paired stationary block bootstrap vs zero
    bs = paired_stationary_bootstrap_mean_diff(v, np.zeros_like(v), mean_block=boot_block, n_boot=n_boot, seed=seed)
    p_pos_boot = float(bs["p_one_sided_pos"]) if "p_one_sided_pos" in bs else float(bs.get("p_two_sided", 1.0) / 2.0 if mean_v > 0 else 1.0)

    # Per-year breakdown
    by_yr: dict[str, dict[str, Any]] = {}
    pos_yrs = 0
    tot_yrs = 0
    for yr in sorted({d.year for d in d_ok}):
        yv = np.array([v[i] for i, d in enumerate(d_ok) if d.year == yr], dtype=np.float64)
        if len(yv) >= 5:
            m_y = float(np.mean(yv))
            by_yr[str(yr)] = {"n_days": int(len(yv)), "mean_bp": round(m_y * 10000.0, 2)}
            tot_yrs += 1
            if m_y > 0.0:
                pos_yrs += 1

    return {
        "n_days": int(len(v)),
        "mean_bp": round(mean_v * 10000.0, 2),
        "se_hac_bp": round(se_v * 10000.0, 2),
        "t_hac": round(t_v, 3),
        "p_pos_hac": round(p_pos_hac, 6),
        "p_pos_boot": round(p_pos_boot, 6),
        "ci90_upper_bp": round(ci90_upper * 10000.0, 2),
        "pos_years": pos_yrs,
        "total_years": tot_yrs,
        "by_year": by_yr,
    }


def holm_adjust(p_vals: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni step-down adjusted p-values for m hypotheses."""
    items = sorted(p_vals.items(), key=lambda x: x[1])
    m = len(items)
    adj: dict[str, float] = {}
    running_max = 0.0
    for rank, (k, p) in enumerate(items):
        val = min(1.0, float(p) * (m - rank))
        running_max = max(running_max, val)
        adj[k] = round(running_max, 6)
    return adj


def classify_three_state(
    *,
    effect_bp: float,
    p_holm: float,
    ci90_upper_bp: float,
    pos_years: int,
    total_years: int,
    sesoi_bp: float,
    min_pos_years: int = 7,
) -> str:
    """v0.2 §0 three-state verdict: PASS | EQUIVALENCE_NEGATION | INCONCLUSIVE."""
    if p_holm < 0.05 and effect_bp >= sesoi_bp and pos_years >= min_pos_years:
        return "PASS"
    if ci90_upper_bp < sesoi_bp:
        return "EQUIVALENCE_NEGATION"
    return "INCONCLUSIVE"
