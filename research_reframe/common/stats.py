"""Shared statistical inference toolkit extracted from `l7/diag`, `l7/t`, and `l5/e0`.

Includes:
- Newey-West HAC mean/SE/t/p/n_eff/MDE with standard lag rule `max(horizon, 6)` (`newey_west_mean`, `hac_stats`)
- Paired Politis-Romano (1994) stationary bootstrap for Sharpe differences (`stationary_bootstrap_sharpe_diff`
  with Ledoit-Wolf HAC cross-check) and K-channel loss rankings (`stationary_bootstrap_channel_ranking`)
- Step-down Holm-Bonferroni FWER adjustment (`holm_adjust`)
- Two One-Sided Tests (TOST) equivalence testing (`tost_stats`, `tost_conclusion`, `paired_ic_comparison`)
- Family-wise max-statistic permutation null p-values (`fwer_max_stat_pvalues`)
- Exact N-toggle Shapley attribution (`shapley_matrix_weights`, `shapley_values`)
- Arithmetic-to-CAGR volatility-drag bridge (`compounding_bridge`) and 80%-power MDE (`mde_80`)
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import polars as pl
from scipy import stats as scipy_stats

# Direct re-exports of verified implementations (zero duplication)
from ..l5.e0.stats import (
    DEFAULT_EQ_BOUND,
    DEFAULT_LAGS,
    hac_stats,
    paired_comparison as paired_ic_comparison,
    shuffle_labels_within_day,
    time_decay_weights,
    tost_conclusion,
    tost_stats,
)
from ..l7.diag.stats import (
    compounding_bridge,
    holm_adjust,
    newey_west_mean as _diag_nw_mean,
    shapley_matrix_weights,
    shapley_values_5,
    stationary_bootstrap_channel_ranking,
)
from ..l7.t.stats_eval import (
    _ledoit_wolf_hac_sharpe_diff as ledoit_wolf_hac_sharpe_diff,
    stationary_bootstrap_sharpe_diff,
)

__all__ = [
    "DEFAULT_EQ_BOUND",
    "DEFAULT_LAGS",
    "hac_lag_for_horizon",
    "newey_west_mean",
    "hac_stats",
    "mde_80",
    "cdar_95",
    "ulcer_index",
    "stationary_bootstrap_sharpe_diff",
    "paired_stationary_bootstrap_mean_diff",
    "romano_wolf_studentized_sharpe_diff",
    "stationary_bootstrap_channel_ranking",
    "ledoit_wolf_hac_sharpe_diff",
    "holm_adjust",
    "tost_stats",
    "tost_conclusion",
    "paired_ic_comparison",
    "fwer_max_stat_pvalues",
    "shapley_matrix_weights",
    "shapley_values",
    "shapley_values_5",
    "compounding_bridge",
    "time_decay_weights",
    "shuffle_labels_within_day",
]

Z_MDE_80: float = 1.959963984540054 + 0.8416212335729143  # z_{0.975} + z_{0.80} = 2.801585...


def hac_lag_for_horizon(horizon: int = 5, min_lag: int = DEFAULT_LAGS) -> int:
    """Standard Newey-West lag rule (L7 R7): `lag = max(horizon, 6)`."""
    return max(int(horizon), int(min_lag))


def newey_west_mean(
    x: np.ndarray | Sequence[float],
    *,
    lag: int | None = None,
    horizon: int | None = None,
) -> dict[str, float]:
    """Newey-West HAC mean, SE, t-stat, two-sided p, effective N, and 80%-power MDE.

    If `lag` is None, uses `max(horizon, 6)` when `horizon` is given, else `6`.
    """
    eff_lag = int(lag) if lag is not None else hac_lag_for_horizon(horizon or DEFAULT_LAGS)
    return _diag_nw_mean(np.asarray(x, dtype=np.float64), lag=eff_lag)


def mde_80(se: float) -> float:
    """80%-power, two-sided alpha=0.05 minimum detectable difference: `(z_0.975 + z_0.80) * se`."""
    return float(Z_MDE_80 * se) if np.isfinite(se) else float("nan")


def fwer_max_stat_pvalues(
    obs_abs_stats: np.ndarray | Sequence[float],
    null_max_abs_stats: np.ndarray | Sequence[float],
) -> np.ndarray:
    """Family-wise error rate (FWER) p-values via Westfall-Young / max-statistic permutation null.

    For each observed cell statistic `|t_j|`, returns `(1 + #{max_b >= |t_j|}) / (B + 1)`.
    """
    obs = np.abs(np.asarray(obs_abs_stats, dtype=np.float64))
    null_max = np.asarray(null_max_abs_stats, dtype=np.float64)
    null_max = null_max[np.isfinite(null_max)]
    b = len(null_max)
    if b == 0:
        return np.full_like(obs, np.nan, dtype=np.float64)
    return np.array(
        [
            float((1 + np.sum(null_max >= v)) / (b + 1)) if np.isfinite(v) else float("nan")
            for v in obs
        ],
        dtype=np.float64,
    )


def shapley_values(payoffs: dict[tuple[int, ...], float] | np.ndarray, n_players: int | None = None) -> np.ndarray:
    """Exact N-player Shapley attribution of LOSS from state `(0,...,0)` -> `(1,...,1)`.

    Accepts either a `dict` keyed by bit-tuples `(b_0, ..., b_{K-1})` or a 1D array of length `2^K`
    indexed by integer bitmask `m` (where bit `j` is toggle `j`).
    """
    if isinstance(payoffs, dict):
        first_key = next(iter(payoffs))
        k = len(first_key) if n_players is None else n_players
        vec = np.empty(1 << k, dtype=np.float64)
        for bitmask in range(1 << k):
            tup = tuple((bitmask >> j) & 1 for j in range(k))
            vec[bitmask] = float(payoffs[tup])
    else:
        vec = np.asarray(payoffs, dtype=np.float64)
        k = int(round(math.log2(len(vec)))) if n_players is None else n_players
        assert len(vec) == (1 << k), f"Expected length 2^{k}={1 << k}, got {len(vec)}"
    W = shapley_matrix_weights(k)
    return W @ vec


def _drawdown_depths(r: np.ndarray | Sequence[float]) -> np.ndarray:
    arr = np.asarray(r, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return np.array([], dtype=np.float64)
    nav = np.cumprod(1.0 + arr)
    peak = np.maximum.accumulate(np.r_[1.0, nav])[1:]
    return np.maximum(0.0, -(nav / peak - 1.0))


def cdar_95(r: np.ndarray | Sequence[float], alpha: float = 0.95) -> float:
    """Conditional Drawdown at Risk at level `alpha` (default 95%): mean of worst `(1-alpha)` daily
    drawdown depths (positive decimal, e.g. 0.30 = 30% mean tail drawdown)."""
    dd = _drawdown_depths(r)
    n = len(dd)
    if n == 0:
        return float("nan")
    k = max(1, int(math.ceil((1.0 - alpha) * n)))
    return float(np.mean(np.sort(dd)[-k:]))


def ulcer_index(r: np.ndarray | Sequence[float]) -> float:
    """Ulcer Index (Peter Martin 1987): RMS of daily drawdown depths (positive decimal)."""
    dd = _drawdown_depths(r)
    if len(dd) == 0:
        return float("nan")
    return float(np.sqrt(np.mean(dd**2)))


def _draw_stationary_bootstrap_chunk(
    rng: np.random.Generator,
    m: int,
    n: int,
    p_restart: float,
) -> np.ndarray:
    """Generate `(m, n)` Politis-Romano (1994) stationary bootstrap index matrix."""
    idx = np.empty((m, n), dtype=np.int32)
    idx[:, 0] = rng.integers(0, n, size=m, dtype=np.int32)
    restarts = rng.random((m, n - 1)) < p_restart
    fresh = rng.integers(0, n, size=(m, n - 1), dtype=np.int32)
    for t in range(1, n):
        cont = (idx[:, t - 1] + 1) % n
        idx[:, t] = np.where(restarts[:, t - 1], fresh[:, t - 1], cont)
    return idx


def paired_stationary_bootstrap_mean_diff(
    x_a: np.ndarray | Sequence[float],
    x_b: np.ndarray | Sequence[float],
    *,
    mean_block: float = 20.0,
    n_boot: int = 10_000,
    seed: int = 20261204,
) -> dict[str, Any]:
    """Paired stationary bootstrap (Politis & Romano 1994) for mean difference `mean(x_a - x_b)`."""
    a = np.asarray(x_a, dtype=np.float64)
    b = np.asarray(x_b, dtype=np.float64)
    assert len(a) == len(b), f"Length mismatch: {len(a)} vs {len(b)}"
    ok = np.isfinite(a) & np.isfinite(b)
    d = a[ok] - b[ok]
    n = len(d)
    assert n >= 20, f"Need >= 20 valid paired observations, got {n}"

    obs = float(np.mean(d))
    rng = np.random.default_rng(seed)
    p_restart = 1.0 / float(mean_block)
    chunk = 500
    boot_means = np.empty(n_boot, dtype=np.float64)
    for start in range(0, n_boot, chunk):
        m = min(chunk, n_boot - start)
        idx = _draw_stationary_bootstrap_chunk(rng, m, n, p_restart)
        boot_means[start : start + m] = d[idx].mean(axis=1)

    se_boot = float(np.std(boot_means, ddof=1))
    ci_lo, ci_hi = float(np.quantile(boot_means, 0.025)), float(np.quantile(boot_means, 0.975))
    centered = boot_means - obs
    p_two = float((1 + np.sum(np.abs(centered) >= abs(obs))) / (n_boot + 1))
    p_one_gt = float((1 + np.sum(centered >= obs)) / (n_boot + 1))

    nw = newey_west_mean(d, lag=int(round(mean_block)))
    return {
        "n_days": int(n),
        "mean_block": float(mean_block),
        "n_boot": int(n_boot),
        "seed": int(seed),
        "mean_a": float(np.mean(a[ok])),
        "mean_b": float(np.mean(b[ok])),
        "mean_diff": obs,
        "boot_se": se_boot,
        "boot_ci95_lo": ci_lo,
        "boot_ci95_hi": ci_hi,
        "p_two_sided": p_two,
        "p_one_sided_gt": p_one_gt,
        "mde_80_boot": mde_80(se_boot),
        "nw_se": float(nw["se"]),
        "nw_t": float(nw["t"]),
        "nw_p_two_sided": float(nw["p"]),
        "mde_80_nw": float(nw["mde_80"]),
    }


def romano_wolf_studentized_sharpe_diff(
    r_rules: np.ndarray,
    r_bench: np.ndarray,
    *,
    mean_block: float = 20.0,
    n_boot: int = 10_000,
    seed: int = 20261204,
    one_sided: bool = True,
    hac_lag: int | None = None,
) -> dict[str, Any]:
    """Studentized Romano-Wolf (2005) stepdown multiple-testing adjustment for `K` Sharpe differences.

    Uses Ledoit-Wolf (2008) HAC Sharpe-difference SEs (`se_k`) to studentize every cell onto a
    common z-score scale (`t_k = delta_k / se_k`) and shares Politis-Romano (1994) stationary
    bootstrap indices across all `K` cells to preserve exact cross-cell dependence.

    Parameters
    ----------
    r_rules : np.ndarray, shape `(K, T)`
        Daily net returns of `K` candidate rules on identical `T` trading days.
    r_bench : np.ndarray, shape `(K, T)`
        Daily returns of each rule's matched constant-exposure benchmark `Const(e_bar_k)`.
    mean_block : float
        Mean geometric block length for stationary bootstrap (20.0 primary, 40.0 sensitivity).
    n_boot : int
        Number of bootstrap replicates (10,000 default).
    seed : int
        RNG seed.
    one_sided : bool
        If True (default), tests `H1: delta_k > 0` via `t_k = delta_k / se_k`.
        If False, tests two-sided `|t_k| = |delta_k| / se_k`.
    hac_lag : int or None
        Bartlett lag for Ledoit-Wolf HAC SEs. Defaults to `int(round(mean_block))`.
    """
    A = np.asarray(r_rules, dtype=np.float64)
    B_arr = np.asarray(r_bench, dtype=np.float64)
    assert A.ndim == 2 and B_arr.ndim == 2 and A.shape == B_arr.shape, (
        f"Expected matching 2D arrays (K, T), got {A.shape} and {B_arr.shape}"
    )
    k_cells, n_days = A.shape
    assert k_cells >= 1 and n_days >= 20
    eff_lag = int(round(mean_block)) if hac_lag is None else int(hac_lag)
    sqrt_252 = math.sqrt(252.0)

    # 1. Observed Sharpe differences and Ledoit-Wolf HAC SEs
    mu_a = A.mean(axis=1)
    sd_a = A.std(axis=1, ddof=1)
    mu_b = B_arr.mean(axis=1)
    sd_b = B_arr.std(axis=1, ddof=1)
    sr_a = np.where(sd_a > 0.0, mu_a / sd_a * sqrt_252, np.nan)
    sr_b = np.where(sd_b > 0.0, mu_b / sd_b * sqrt_252, np.nan)
    obs_delta = sr_a - sr_b

    lw_se = np.empty(k_cells, dtype=np.float64)
    for k in range(k_cells):
        se_k, _, _ = ledoit_wolf_hac_sharpe_diff(A[k], B_arr[k], max_lag=eff_lag)
        lw_se[k] = se_k if (np.isfinite(se_k) and se_k > 1e-12) else np.nan

    raw_t_signed = obs_delta / lw_se
    t_obs = raw_t_signed if one_sided else np.abs(raw_t_signed)

    # Order cells descending by observed test statistic (NaNs placed last)
    order = np.argsort(np.where(np.isfinite(t_obs), -t_obs, np.inf), kind="mergesort")
    t_obs_sorted = t_obs[order]
    obs_delta_sorted = obs_delta[order]
    lw_se_sorted = lw_se[order]

    A_ord = np.ascontiguousarray(A[order])
    B_ord = np.ascontiguousarray(B_arr[order])

    # 2. Shared stationary bootstrap across all K cells (memory-bounded chunked loop)
    rng = np.random.default_rng(seed)
    p_restart = 1.0 / float(mean_block)

    # Counts for raw bootstrap p-value and stepdown max-statistic p-value
    raw_exceed = np.zeros(k_cells, dtype=np.int64)
    rw_exceed = np.zeros(k_cells, dtype=np.int64)
    boot_delta_sum = np.zeros(k_cells, dtype=np.float64)
    boot_delta_sq = np.zeros(k_cells, dtype=np.float64)

    # Process one chunk of bootstrap indices at a time so peak RAM stays < 40 MB
    chunk = 100
    for start in range(0, n_boot, chunk):
        m = min(chunk, n_boot - start)
        idx = _draw_stationary_bootstrap_chunk(rng, m, n_days, p_restart)  # (m, T)

        # Compute (m, K) studentized centered stats without materializing (m, K, T)
        t_boot_mat = np.empty((m, k_cells), dtype=np.float64)
        for j in range(k_cells):
            sa = A_ord[j][idx]  # (m, T)
            sb = B_ord[j][idx]  # (m, T)
            ma = sa.mean(axis=1)
            va = sa.std(axis=1, ddof=1)
            mb = sb.mean(axis=1)
            vb = sb.std(axis=1, ddof=1)
            d_star = np.where((va > 0.0) & (vb > 0.0), (ma / va - mb / vb) * sqrt_252, np.nan)
            boot_delta_sum[j] += np.nansum(d_star)
            boot_delta_sq[j] += np.nansum(d_star * d_star)
            centered = (d_star - obs_delta_sorted[j]) / lw_se_sorted[j]
            t_boot_mat[:, j] = centered if one_sided else np.abs(centered)

        # Raw cell-wise exceedances
        raw_exceed += np.sum(t_boot_mat >= t_obs_sorted[None, :], axis=0)

        # Stepdown max-stat over S_j = {j, j+1, ..., K-1} via reverse cumulative max
        t_clean = np.where(np.isfinite(t_boot_mat), t_boot_mat, -np.inf)
        rev_max = np.maximum.accumulate(t_clean[:, ::-1], axis=1)[:, ::-1]
        rw_exceed += np.sum(rev_max >= t_obs_sorted[None, :], axis=0)

    raw_p_sorted = (1.0 + raw_exceed) / (n_boot + 1.0)
    rw_step_p = (1.0 + rw_exceed) / (n_boot + 1.0)
    rw_p_sorted = np.minimum(1.0, np.maximum.accumulate(rw_step_p))

    boot_mean = boot_delta_sum / n_boot
    boot_var = np.maximum(0.0, (boot_delta_sq - n_boot * boot_mean**2) / max(n_boot - 1, 1))
    boot_se_sorted = np.sqrt(boot_var)

    # Scatter back to original cell ordering
    raw_p = np.empty(k_cells, dtype=np.float64)
    rw_p = np.empty(k_cells, dtype=np.float64)
    boot_se = np.empty(k_cells, dtype=np.float64)
    raw_p[order] = raw_p_sorted
    rw_p[order] = rw_p_sorted
    boot_se[order] = boot_se_sorted

    return {
        "n_cells": int(k_cells),
        "n_days": int(n_days),
        "mean_block": float(mean_block),
        "hac_lag": int(eff_lag),
        "n_boot": int(n_boot),
        "seed": int(seed),
        "one_sided": bool(one_sided),
        "sharpe_rule": sr_a,
        "sharpe_bench": sr_b,
        "delta_sharpe": obs_delta,
        "lw_hac_se": lw_se,
        "boot_se": boot_se,
        "t_stat": t_obs,
        "raw_p_boot": raw_p,
        "rw_p": rw_p,
    }


def romano_wolf_studentized_mean_diff(
    d_mat: np.ndarray,
    *,
    mean_block: float = 20.0,
    n_boot: int = 10_000,
    seed: int = 20261204,
    one_sided: bool = True,
    hac_lag: int | None = None,
) -> dict[str, Any]:
    """Studentized Romano-Wolf (2005) stepdown multiple-testing adjustment for `K` paired mean differences.

    Uses Newey-West HAC SEs (`se_k`) to studentize every cell onto a common z-score scale
    (`t_k = mean(d_k) / se_k`) and shares Politis-Romano (1994) stationary bootstrap indices
    across all `K` cells to preserve exact cross-cell dependence.

    Parameters
    ----------
    d_mat : np.ndarray, shape `(K, T)`
        Daily paired differences `x_rule_k(t) - x_bench_k(t)` (e.g. arithmetic or daily log returns).
    """
    D = np.asarray(d_mat, dtype=np.float64)
    assert D.ndim == 2, f"Expected 2D array (K, T), got {D.shape}"
    k_cells, n_days = D.shape
    assert k_cells >= 1 and n_days >= 20
    eff_lag = int(round(mean_block)) if hac_lag is None else int(hac_lag)

    obs_mean = D.mean(axis=1)
    nw_se = np.empty(k_cells, dtype=np.float64)
    for k in range(k_cells):
        se_k = float(newey_west_mean(D[k], lag=eff_lag)["se"])
        nw_se[k] = se_k if (np.isfinite(se_k) and se_k > 1e-12) else np.nan

    raw_t_signed = obs_mean / nw_se
    t_obs = raw_t_signed if one_sided else np.abs(raw_t_signed)

    order = np.argsort(np.where(np.isfinite(t_obs), -t_obs, np.inf), kind="mergesort")
    t_obs_sorted = t_obs[order]
    obs_mean_sorted = obs_mean[order]
    nw_se_sorted = nw_se[order]
    D_ord = np.ascontiguousarray(D[order])

    rng = np.random.default_rng(seed)
    p_restart = 1.0 / float(mean_block)
    raw_exceed = np.zeros(k_cells, dtype=np.int64)
    rw_exceed = np.zeros(k_cells, dtype=np.int64)
    boot_sum = np.zeros(k_cells, dtype=np.float64)
    boot_sq = np.zeros(k_cells, dtype=np.float64)

    chunk = 200
    for start in range(0, n_boot, chunk):
        m = min(chunk, n_boot - start)
        idx = _draw_stationary_bootstrap_chunk(rng, m, n_days, p_restart)  # (m, T)
        t_boot_mat = np.empty((m, k_cells), dtype=np.float64)
        for j in range(k_cells):
            m_star = D_ord[j][idx].mean(axis=1)
            boot_sum[j] += float(np.sum(m_star))
            boot_sq[j] += float(np.sum(m_star * m_star))
            centered = (m_star - obs_mean_sorted[j]) / nw_se_sorted[j]
            t_boot_mat[:, j] = centered if one_sided else np.abs(centered)

        raw_exceed += np.sum(t_boot_mat >= t_obs_sorted[None, :], axis=0)
        t_clean = np.where(np.isfinite(t_boot_mat), t_boot_mat, -np.inf)
        rev_max = np.maximum.accumulate(t_clean[:, ::-1], axis=1)[:, ::-1]
        rw_exceed += np.sum(rev_max >= t_obs_sorted[None, :], axis=0)

    raw_p_sorted = (1.0 + raw_exceed) / (n_boot + 1.0)
    rw_step_p = (1.0 + rw_exceed) / (n_boot + 1.0)
    rw_p_sorted = np.minimum(1.0, np.maximum.accumulate(rw_step_p))

    b_mean = boot_sum / n_boot
    b_var = np.maximum(0.0, (boot_sq - n_boot * b_mean**2) / max(n_boot - 1, 1))
    boot_se_sorted = np.sqrt(b_var)

    raw_p = np.empty(k_cells, dtype=np.float64)
    rw_p = np.empty(k_cells, dtype=np.float64)
    boot_se = np.empty(k_cells, dtype=np.float64)
    raw_p[order] = raw_p_sorted
    rw_p[order] = rw_p_sorted
    boot_se[order] = boot_se_sorted

    return {
        "n_cells": int(k_cells),
        "n_days": int(n_days),
        "mean_block": float(mean_block),
        "hac_lag": int(eff_lag),
        "n_boot": int(n_boot),
        "seed": int(seed),
        "one_sided": bool(one_sided),
        "mean_diff": obs_mean,
        "nw_hac_se": nw_se,
        "boot_se": boot_se,
        "t_stat": t_obs,
        "raw_p_boot": raw_p,
        "rw_p": rw_p,
    }
