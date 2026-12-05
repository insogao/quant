"""Statistical estimators for L7 Module P Step 1: pooled rank correlation & HAC t-stats.

Implements:
1. Exact pooled Spearman rank correlation with calendar-indexed Newey-West (1987) /
   Driscoll-Kraay (1998) HAC standard errors.
   - For market-level series (1 obs/day), reduces identically to OLS-on-standardized-ranks
     Newey-West HAC t-statistic.
   - For industry x day panels, aggregates daily scores across industries before computing
     Bartlett-kernel autocovariances across calendar `day_id` lags (Driscoll-Kraay),
     accounting for BOTH arbitrary within-day cross-sectional correlation across industries
     AND multi-day overlap autocorrelation up to lag `L`.
2. Daily cross-sectional Spearman rank IC averaged over days, with calendar-indexed Newey-West
   HAC t-statistic (standard for cross-sectional industry momentum & industry-level pattern checks).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import polars as pl
from scipy.stats import norm, rankdata

PRIMARY_HAC_LAG: int = 25  # Covers full 20-day trailing window + 5-day forward payoff overlap
FWD_HAC_LAG: int = 6       # Covers 5-day forward payoff overlap (standard H5 lag in repo)
SENS_HAC_LAG: int = 30     # Conservative sensitivity lag


def _bartlett_lrv_on_calendar(
    day_ids: np.ndarray,
    daily_scores: np.ndarray,
    lags: int,
) -> float:
    """Compute Bartlett-kernel long-run sum S_L on exact calendar `day_id` grid.

    Returns S_L = sum_d g[d]^2 + 2 * sum_{k=1}^L (1 - k/(L+1)) * sum_d g[d] * g[d-k].
    """
    if len(day_ids) == 0:
        return math.nan
    d_min = int(day_ids.min())
    d_max = int(day_ids.max())
    span = d_max - d_min + 1
    grid = np.zeros(span, dtype=np.float64)
    np.add.at(grid, day_ids - d_min, daily_scores)

    s_val = float(np.dot(grid, grid))
    max_k = min(int(lags), span - 1)
    for k in range(1, max_k + 1):
        w = 1.0 - k / (lags + 1.0)
        s_val += 2.0 * w * float(np.dot(grid[k:], grid[:-k]))
    return max(s_val, 1e-20)


def pooled_rank_corr_hac(
    day_ids: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    lags: int = PRIMARY_HAC_LAG,
) -> dict[str, Any]:
    """Compute pooled Spearman rank correlation and Driscoll-Kraay / Newey-West HAC t-stat.

    Handles both single-series market data (1 obs per day_id -> Newey-West) and panel
    industry x day data (multiple obs per day_id -> Driscoll-Kraay clustered by day_id).
    """
    d_arr = np.asarray(day_ids, dtype=np.int64)
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)

    mask = np.isfinite(x_arr) & np.isfinite(y_arr)
    d_arr = d_arr[mask]
    x_arr = x_arr[mask]
    y_arr = y_arr[mask]
    n_obs = len(x_arr)
    n_days = int(np.unique(d_arr).size) if n_obs > 0 else 0

    if n_obs < 10 or n_days < 5:
        return {
            "n_obs": int(n_obs),
            "n_days": int(n_days),
            "rho": math.nan,
            "se_hac": math.nan,
            "t_hac": math.nan,
            "p_two_sided": math.nan,
            "p_one_sided_pos": math.nan,
            "lags": int(lags),
        }

    rx = rankdata(x_arr, method="average")
    ry = rankdata(y_arr, method="average")
    sx = float(np.std(rx, ddof=0))
    sy = float(np.std(ry, ddof=0))
    if sx <= 0.0 or sy <= 0.0:
        return {
            "n_obs": int(n_obs),
            "n_days": int(n_days),
            "rho": math.nan,
            "se_hac": math.nan,
            "t_hac": math.nan,
            "p_two_sided": math.nan,
            "p_one_sided_pos": math.nan,
            "lags": int(lags),
        }

    u = (rx - rx.mean()) / sx
    v = (ry - ry.mean()) / sy
    rho = float(np.mean(u * v))

    # OLS-on-standardized-ranks moment score: s_i = u_i * (v_i - rho * u_i); sum(u_i^2) = n_obs
    eps = v - rho * u
    scores = u * eps

    # Driscoll-Kraay / Newey-West LRV over exact calendar day_id lags
    s_lrv = _bartlett_lrv_on_calendar(d_arr, scores, lags=lags)
    se = math.sqrt(s_lrv) / n_obs
    t_stat = rho / se if se > 0.0 else math.nan
    p_two = float(2.0 * norm.sf(abs(t_stat))) if math.isfinite(t_stat) else math.nan
    p_pos = float(norm.sf(t_stat)) if math.isfinite(t_stat) else math.nan

    return {
        "n_obs": int(n_obs),
        "n_days": int(n_days),
        "rho": float(rho),
        "se_hac": float(se),
        "t_hac": float(t_stat),
        "p_two_sided": p_two,
        "p_one_sided_pos": p_pos,
        "lags": int(lags),
    }


def daily_cross_sectional_ic_hac(
    df: pl.DataFrame,
    *,
    x_col: str = "tp",
    y_col: str = "payoff",
    day_col: str = "day_id",
    min_per_day: int = 5,
    lags: int = PRIMARY_HAC_LAG,
) -> dict[str, Any]:
    """Compute daily cross-sectional Spearman rank IC across industries, averaged over days, with HAC t."""
    valid = df.filter(
        pl.col(x_col).is_not_null()
        & pl.col(x_col).is_finite()
        & pl.col(y_col).is_not_null()
        & pl.col(y_col).is_finite()
    ).sort(day_col)

    if valid.height == 0:
        return {
            "n_days": 0,
            "mean_n_ind": math.nan,
            "mean_ic": math.nan,
            "se_hac": math.nan,
            "t_hac": math.nan,
            "p_two_sided": math.nan,
            "lags": int(lags),
        }

    d_list: list[int] = []
    ic_list: list[float] = []
    cnt_list: list[int] = []

    for (day_val,), grp in valid.group_by([day_col], maintain_order=True):
        n_g = grp.height
        if n_g < min_per_day:
            continue
        xv = grp[x_col].to_numpy()
        yv = grp[y_col].to_numpy()
        rx = rankdata(xv, method="average")
        ry = rankdata(yv, method="average")
        sx = float(np.std(rx, ddof=0))
        sy = float(np.std(ry, ddof=0))
        if sx <= 0.0 or sy <= 0.0:
            continue
        ic = float(np.mean(((rx - rx.mean()) / sx) * ((ry - ry.mean()) / sy)))
        d_list.append(int(day_val))
        ic_list.append(ic)
        cnt_list.append(int(n_g))

    n_days = len(ic_list)
    if n_days < 5:
        return {
            "n_days": int(n_days),
            "mean_n_ind": float(np.mean(cnt_list)) if cnt_list else math.nan,
            "mean_ic": math.nan,
            "se_hac": math.nan,
            "t_hac": math.nan,
            "p_two_sided": math.nan,
            "lags": int(lags),
        }

    d_arr = np.asarray(d_list, dtype=np.int64)
    ic_arr = np.asarray(ic_list, dtype=np.float64)
    mean_ic = float(ic_arr.mean())
    centered = ic_arr - mean_ic
    s_lrv = _bartlett_lrv_on_calendar(d_arr, centered, lags=lags)
    se = math.sqrt(s_lrv) / n_days
    t_stat = mean_ic / se if se > 0.0 else math.nan
    p_two = float(2.0 * norm.sf(abs(t_stat))) if math.isfinite(t_stat) else math.nan

    return {
        "n_days": int(n_days),
        "mean_n_ind": float(np.mean(cnt_list)),
        "mean_ic": mean_ic,
        "se_hac": float(se),
        "t_hac": float(t_stat),
        "p_two_sided": p_two,
        "lags": int(lags),
    }


def evaluate_stop_rule(
    market_results: dict[str, dict[str, Any]],
    industry_results: dict[str, dict[str, Any]],
    patterns: tuple[str, ...],
) -> dict[str, Any]:
    """Evaluate pre-registered Ruling 5 stop rule.

    CONTINUE (GO) to Step 2 ONLY if at least 2 patterns show pooled rank correlation > 0
    with HAC t > 2. Evaluated cleanly at Market level, SW-L1 Industry level, and combined
    (any pattern passing at either market or industry level) so there is zero ambiguity.
    """
    mkt_pass = [
        p for p in patterns
        if math.isfinite(market_results[p]["rho"])
        and market_results[p]["rho"] > 0.0
        and market_results[p]["t_hac"] > 2.0
    ]
    ind_pass = [
        p for p in patterns
        if math.isfinite(industry_results[p]["rho"])
        and industry_results[p]["rho"] > 0.0
        and industry_results[p]["t_hac"] > 2.0
    ]
    either_pass = sorted(set(mkt_pass) | set(ind_pass))

    verdict_market = "GO" if len(mkt_pass) >= 2 else "STOP"
    verdict_industry = "GO" if len(ind_pass) >= 2 else "STOP"
    verdict_combined = "GO" if len(either_pass) >= 2 else "STOP"

    return {
        "market_passing_patterns": mkt_pass,
        "market_pass_count": len(mkt_pass),
        "market_verdict": verdict_market,
        "industry_passing_patterns": ind_pass,
        "industry_pass_count": len(ind_pass),
        "industry_verdict": verdict_industry,
        "either_passing_patterns": either_pass,
        "either_pass_count": len(either_pass),
        "combined_verdict": verdict_combined,
    }
