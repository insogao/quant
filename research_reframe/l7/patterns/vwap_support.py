"""E070 Study A (I087-A): Yesterday VWAP Support — Distance-Grid & Transplanted Placebo.

Spec: `research_reframe/l7_design/L7_PATTERN_EVENTS_SYNTHESIS_v0.2.md` §1.
- Ex-div adjustment: `vwap_{t-1,adj} = vwap_{t-1} * (factor_{t-1} / factor_t)` (same for ATR20 & close_{t-1}).
- Distance grid: `d in {-1.0, -0.75, -0.5, -0.25, 0.0, +0.25, +0.5, +0.75, +1.0}`,
  `level(d) = vwap_{t-1,adj} + d * ATR20_{t-1,adj}`, keeping ONLY levels strictly below `open_t`.
- First touch from above: first 1m bar `m >= 1` (`09:31..14:55`) with `low[m] <= level(d)`.
- Outcome starts strictly at bar `m + 1`:
    - Primary: `(open_{t+1} * factor_{t+1}/factor_t) / open_{m+1} - 1` (T+1 realizable).
    - Secondary: `t+1 open -> t+6 open` + 30-min ternary score `{-1, 0, +1}` from `m+1..m+30`.
- Confounder isolation: exclude `|close_{t-1,adj} - vwap_{t-1,adj}| < 0.25*ATR20` OR
  distance to 0.50/1.00 round number `< 0.10*ATR20` (also report excluded slice descriptively).
- Transplanted placebo: transplant another random day's `(vwap_{t-1,adj}/open_t - 1) < 0` ratio of the
  same stock onto today's `open_t`.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

DIST_GRID: tuple[float, ...] = (-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0)
IDX_D0: int = 4
IDX_DM25: int = 3
IDX_DP25: int = 5


def ex_div_adjust_prev_to_today(prev_val: float, factor_prev: float, factor_today: float) -> float:
    """Adjust a t-1 raw price/level (VWAP, close, ATR20) to day t's raw price basis: `v * (f_{t-1} / f_t)`."""
    if not (np.isfinite(prev_val) and np.isfinite(factor_prev) and np.isfinite(factor_today) and factor_today > 0.0):
        return float("nan")
    return float(prev_val * (factor_prev / factor_today))


def min_dist_to_round_level(px: float) -> float:
    """Distance from `px` to nearest 0.50 or 1.00 CNY round-number level (note 0.50 grid includes all 1.00 levels)."""
    if not np.isfinite(px):
        return float("nan")
    nearest_half = round(px * 2.0) / 2.0
    return abs(px - nearest_half)


def build_distance_grid_below_open(
    vwap_adj: float,
    atr20_adj: float,
    open_today: float,
    grid: tuple[float, ...] = DIST_GRID,
) -> np.ndarray:
    """Return array of `len(grid)` levels; any level `>= open_today` is set to `NaN` (strictly `< open_today` only)."""
    out = np.full(len(grid), np.nan, dtype=np.float64)
    if not (np.isfinite(vwap_adj) and np.isfinite(atr20_adj) and atr20_adj > 0.0 and np.isfinite(open_today) and open_today > 0.0):
        return out
    for idx, d in enumerate(grid):
        lvl = vwap_adj + d * atr20_adj
        if lvl > 0.0 and lvl < open_today:
            out[idx] = lvl
    return out


def is_confounder_isolated(
    vwap_adj: float,
    close_prev_adj: float,
    atr20_adj: float,
) -> bool:
    """v0.2 §1 confounder isolation: True iff |close_{t-1}-vwap_{t-1}| >= 0.25*ATR20 AND dist_to_round >= 0.10*ATR20."""
    if not (np.isfinite(vwap_adj) and np.isfinite(close_prev_adj) and np.isfinite(atr20_adj) and atr20_adj > 0.0):
        return False
    if abs(close_prev_adj - vwap_adj) < 0.25 * atr20_adj:
        return False
    if min_dist_to_round_level(vwap_adj) < 0.10 * atr20_adj:
        return False
    return True


def evaluate_touch_on_1m_bars(
    bar_open: np.ndarray,
    bar_high: np.ndarray,
    bar_low: np.ndarray,
    levels: np.ndarray,
    *,
    next_day_open_adj_to_t: float,
    atr_intra: float,
    max_touch_bar_idx: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized first-touch evaluation for a single stock-day across `K = len(levels)` candidate levels.

    Rules (v0.2 §0 & §1):
    - Touch search starts at `m = 1` (strictly after opening bar 0) up to `max_touch_bar_idx` (default `n_bars - 2`,
      so `m + 1` exists!).
    - Outcome starts STRICTLY at bar `m + 1` (never bar `m`, because high/low order inside bar `m` is unknown):
        * Primary return: `next_day_open_adj_to_t / bar_open[m + 1] - 1.0`
        * 30-min ternary score `{-1, 0, +1}` over `bar[m+1 .. min(n_bars, m+31)]`:
          `+1` if `high >= entry + 0.5*atr_intra` before `low <= entry - 0.5*atr_intra`; `-1` if opposite; `0` otherwise.
    Returns `(primary_ret[K], ternary_30m[K])` with `NaN` where level is `NaN` or never touched.
    """
    K = len(levels)
    n_bars = len(bar_open)
    prim_ret = np.full(K, np.nan, dtype=np.float64)
    tern_30 = np.full(K, np.nan, dtype=np.float64)
    if n_bars < 3 or not (np.isfinite(next_day_open_adj_to_t) and next_day_open_adj_to_t > 0.0):
        return prim_ret, tern_30

    hi_search = min(n_bars - 2, max_touch_bar_idx) if max_touch_bar_idx is not None else (n_bars - 2)
    if hi_search < 1:
        return prim_ret, tern_30

    lows_search = bar_low[1 : hi_search + 1]  # indices 1..hi_search
    band = 0.5 * atr_intra if (np.isfinite(atr_intra) and atr_intra > 0.0) else float("nan")

    for k in range(K):
        lvl = levels[k]
        if not np.isfinite(lvl):
            continue
        hits = np.flatnonzero(lows_search <= lvl)
        if len(hits) == 0:
            continue
        m = int(hits[0]) + 1  # actual bar index
        entry_px = float(bar_open[m + 1])
        if not (np.isfinite(entry_px) and entry_px > 0.0):
            continue
        prim_ret[k] = next_day_open_adj_to_t / entry_px - 1.0

        if np.isfinite(band):
            w_hi = bar_high[m + 1 : min(n_bars, m + 31)]
            w_lo = bar_low[m + 1 : min(n_bars, m + 31)]
            up_hits = np.flatnonzero(w_hi >= entry_px + band)
            dn_hits = np.flatnonzero(w_lo <= entry_px - band)
            t_up = int(up_hits[0]) if len(up_hits) > 0 else 10**9
            t_dn = int(dn_hits[0]) if len(dn_hits) > 0 else 10**9
            if t_up < t_dn:
                tern_30[k] = 1.0
            elif t_dn < t_up:
                tern_30[k] = -1.0
            else:
                tern_30[k] = 0.0
    return prim_ret, tern_30
