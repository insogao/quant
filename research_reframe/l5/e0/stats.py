"""Statistical inference, time-decay weighting, and negative control helpers for L5 Stage E0'.

Reuses `benchmark.hac` conventions (Newey-West Bartlett kernel, lags=6).
Implements:
- Daily paired HAC6 (mean, se, t, two-sided p)
- Step-down Holm-Bonferroni adjustment
- TOST equivalence test with pre-registered bound delta_eq = 0.004
- Exponential time-decay sample weights (half-life = 1 year = 365.25 days)
- Deterministic within-day label shuffling for negative control
"""
from __future__ import annotations

import datetime as dt
import math
from typing import Sequence

import numpy as np
import polars as pl
from scipy.stats import norm

from ...benchmark import hac as _benchmark_hac

DEFAULT_LAGS = 6
DEFAULT_EQ_BOUND = 0.004


def hac_stats(x: np.ndarray | Sequence[float], lags: int = DEFAULT_LAGS) -> dict[str, float | int]:
    """Compute Newey-West HAC mean, SE, t-stat (matching benchmark.hac), and two-sided p."""
    arr = np.asarray(x, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 3:
        return dict(mean=float("nan"), se=float("nan"), t=float("nan"), p_two_sided=float("nan"), days=n)
    mean = float(arr.mean())
    u = arr - mean
    v = float(u @ u) / n
    for k in range(1, min(lags, n - 1) + 1):
        v += 2.0 * (1.0 - k / (lags + 1.0)) * (float(u[k:] @ u[:-k]) / n)
    se = math.sqrt(max(v, 1e-20) / n)
    t_val = _benchmark_hac(arr, lags=lags)
    p_two = float(2.0 * norm.sf(abs(t_val))) if np.isfinite(t_val) else float("nan")
    return dict(mean=mean, se=se, t=t_val, p_two_sided=p_two, days=n)


def tost_stats(
    mean: float,
    se: float,
    eq_bound: float = DEFAULT_EQ_BOUND,
) -> dict[str, float]:
    """Two One-Sided Tests (TOST) for equivalence within (-eq_bound, +eq_bound).

    Rejects non-equivalence at alpha=0.05 iff p_tost < 0.05 (equivalently 90% CI lies
    strictly inside (-eq_bound, +eq_bound)).
    """
    if not (np.isfinite(mean) and np.isfinite(se) and se > 0):
        return dict(
            tost_p=float("nan"),
            tost_p_lower=float("nan"),
            tost_p_upper=float("nan"),
            ci90_lo=float("nan"),
            ci90_hi=float("nan"),
        )
    # H0_lower: mu <= -eq_bound  -> reject when mean is significantly > -eq_bound
    t_lower = (mean + eq_bound) / se
    p_lower = float(norm.sf(t_lower))
    # H0_upper: mu >= +eq_bound  -> reject when mean is significantly < +eq_bound
    t_upper = (mean - eq_bound) / se
    p_upper = float(norm.cdf(t_upper))
    z90 = float(norm.ppf(0.95))
    return dict(
        tost_p=max(p_lower, p_upper),
        tost_p_lower=p_lower,
        tost_p_upper=p_upper,
        ci90_lo=mean - z90 * se,
        ci90_hi=mean + z90 * se,
    )


def paired_comparison(
    daily_a: pl.DataFrame,
    daily_b: pl.DataFrame,
    key_col: str = "day",
    lags: int = DEFAULT_LAGS,
    eq_bound: float = DEFAULT_EQ_BOUND,
) -> dict[str, float | int]:
    """Daily paired HAC6 + TOST comparison of `ic(A) - ic(B)`."""
    z = (
        daily_a.select(key_col, pl.col("ic").alias("ic_a"))
        .join(daily_b.select(key_col, pl.col("ic").alias("ic_b")), on=key_col, how="inner")
        .sort(key_col)
    )
    diff = (z["ic_a"] - z["ic_b"]).to_numpy()
    st = hac_stats(diff, lags=lags)
    ts = tost_stats(st["mean"], st["se"], eq_bound=eq_bound)
    return {
        "delta": st["mean"],
        "se": st["se"],
        "hac_t": st["t"],
        "p_two_sided": st["p_two_sided"],
        "days": st["days"],
        **ts,
    }


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Step-down Holm-Bonferroni adjustment for a family of p-values."""
    p = np.asarray(p_values, dtype=np.float64)
    m = len(p)
    if m == 0:
        return []
    order = np.argsort(np.where(np.isfinite(p), p, 1.0), kind="mergesort")
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = float(p[idx]) if np.isfinite(p[idx]) else 1.0
        running_max = max(running_max, (m - rank) * val)
        adj[idx] = min(1.0, running_max)
    return adj.tolist()


def tost_conclusion(
    delta: float,
    p_holm: float,
    tost_p: float,
    alpha: float = 0.05,
    eq_bound: float = DEFAULT_EQ_BOUND,
) -> str:
    """Interpret combined Holm two-sided test and TOST equivalence test."""
    sig_diff = np.isfinite(p_holm) and (p_holm < alpha)
    equiv = np.isfinite(tost_p) and (tost_p < alpha)
    if sig_diff and not equiv:
        return "Significant gain" if delta > 0 else "Significant loss"
    if sig_diff and equiv:
        return f"Significant but trivial (|Δ|<{eq_bound:.3f})"
    if not sig_diff and equiv:
        return f"Equivalent / no gain (|Δ|<{eq_bound:.3f})"
    return "Inconclusive"


def time_decay_weights(
    dates: np.ndarray | Sequence[dt.date],
    half_life_days: float = 365.25,
    normalize_mean: bool = True,
) -> np.ndarray:
    """Exponential time-decay weights w_i = 0.5 ** ((max_date - d_i) / half_life_days).

    When `normalize_mean=True` (default), rescales so mean(w) == 1.0, preserving
    the exact LightGBM `reg_lambda` effective Hessian scale relative to unweighted C1.
    """
    if len(dates) == 0:
        return np.array([], dtype=np.float32)
    # Convert to integer days since epoch cleanly for both datetime.date and numpy datetime64
    arr = np.asarray(dates)
    if np.issubdtype(arr.dtype, np.datetime64):
        day_ints = arr.astype("datetime64[D]").astype(np.int64)
    else:
        day_ints = np.fromiter((d.toordinal() for d in arr), dtype=np.int64, count=len(arr))
    max_day = int(day_ints.max())
    age_days = (max_day - day_ints).astype(np.float64)
    if np.any(age_days < 0):
        raise ValueError("Negative age_days encountered")
    w = np.power(0.5, age_days / float(half_life_days))
    if normalize_mean:
        w = w / float(w.mean())
    return w.astype(np.float32)


def shuffle_labels_within_day(
    days: np.ndarray,
    y: np.ndarray,
    seed: int,
) -> np.ndarray:
    """Deterministically shuffle labels strictly within each trading day.

    Preserves the exact day-by-day label multiset and count while destroying
    cross-sectional feature-to-label association within every day.
    """
    days_arr = np.asarray(days)
    y_arr = np.asarray(y).copy()
    rng = np.random.default_rng(seed)
    for d in np.unique(days_arr):
        idx = np.flatnonzero(days_arr == d)
        if len(idx) > 1:
            y_arr[idx] = y_arr[rng.permutation(idx)]
    return y_arr
