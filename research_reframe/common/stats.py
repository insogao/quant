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
    "top_decile_ic",
    "topM_book_excess",
    "stationary_bootstrap_sharpe_diff",
    "paired_stationary_bootstrap_mean_diff",
    "romano_wolf_studentized_sharpe_diff",
    "clustered_se_mean",
    "clustered_ols",
    "romano_wolf_cluster_stepdown",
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


def top_decile_ic(
    scores: np.ndarray | Sequence[float],
    labels: np.ndarray | Sequence[float],
    dates: np.ndarray | Sequence[Any] | None = None,
    *,
    quantile: float = 0.90,
    min_n: int = 10,
    lag: int = DEFAULT_LAGS,
) -> dict[str, Any]:
    """Daily top-decile Spearman RankIC and top-decile-vs-universe equal-weight label spread.

    For each trading date `t`, selects eligible finite `(score, label)` rows with
    `score >= quantile(score_t, quantile)` (default top 10% of cross-section).
    Computes:
    - `within_top_ic`: daily Spearman correlation inside the top decile (Newey-West HAC summary);
    - `top_minus_univ`: daily equal-weight mean label of top decile minus full cross-section mean
      (avoids range-restriction attenuation of conditional correlation).
    If `dates is None`, treats inputs as a single cross-section.
    """
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    if s.shape != y.shape or s.ndim != 1:
        raise ValueError(f"scores and labels must be 1D with matching shape, got {s.shape} vs {y.shape}")
    if dates is None:
        d = np.zeros(len(s), dtype=np.int64)
    else:
        d = np.asarray(dates)
        if d.shape != s.shape:
            raise ValueError(f"dates shape {d.shape} != scores shape {s.shape}")

    valid = np.isfinite(s) & np.isfinite(y)
    s, y, d = s[valid], y[valid], d[valid]
    if len(s) == 0:
        return {
            "n_days": 0,
            "quantile": float(quantile),
            "within_top_ic_mean": float("nan"),
            "within_top_ic_hac": {},
            "top_minus_univ_mean": float("nan"),
            "top_minus_univ_hac": {},
            "daily_ic": np.array([], dtype=np.float64),
            "daily_spread": np.array([], dtype=np.float64),
        }

    order = np.argsort(d, kind="mergesort")
    d_s, s_s, y_s = d[order], s[order], y[order]
    _, starts, counts = np.unique(d_s, return_index=True, return_counts=True)

    daily_ic: list[float] = []
    daily_spread: list[float] = []
    for st, cnt in zip(starts, counts):
        sc = s_s[st : st + cnt]
        lb = y_s[st : st + cnt]
        if len(sc) < min_n:
            continue
        thr = float(np.quantile(sc, quantile))
        mask = sc >= thr
        if int(mask.sum()) < max(3, min_n // 2):
            continue
        sc_top = sc[mask]
        lb_top = lb[mask]
        if np.std(sc_top) > 1e-12 and np.std(lb_top) > 1e-12:
            r_s = scipy_stats.rankdata(sc_top)
            r_y = scipy_stats.rankdata(lb_top)
            ic_val = float(np.corrcoef(r_s, r_y)[0, 1])
            if np.isfinite(ic_val):
                daily_ic.append(ic_val)
        daily_spread.append(float(np.mean(lb_top) - np.mean(lb)))

    ic_arr = np.asarray(daily_ic, dtype=np.float64)
    sp_arr = np.asarray(daily_spread, dtype=np.float64)
    ic_hac = newey_west_mean(ic_arr, lag=lag) if len(ic_arr) >= 3 else {
        "mean": float(np.mean(ic_arr)) if len(ic_arr) else float("nan"),
        "se": float("nan"),
        "t": float("nan"),
        "p": float("nan"),
    }
    sp_hac = newey_west_mean(sp_arr, lag=lag) if len(sp_arr) >= 3 else {
        "mean": float(np.mean(sp_arr)) if len(sp_arr) else float("nan"),
        "se": float("nan"),
        "t": float("nan"),
        "p": float("nan"),
    }
    return {
        "n_days": int(len(sp_arr)),
        "n_ic_days": int(len(ic_arr)),
        "quantile": float(quantile),
        "within_top_ic_mean": float(ic_hac["mean"]),
        "within_top_ic_hac": ic_hac,
        "top_minus_univ_mean": float(sp_hac["mean"]),
        "top_minus_univ_hac": sp_hac,
        "daily_ic": ic_arr,
        "daily_spread": sp_arr,
    }


def topM_book_excess(
    book_returns: np.ndarray | Sequence[float],
    bench_returns: np.ndarray | Sequence[float],
    *,
    lag: int = 10,
    trading_days: float = 242.0,
) -> dict[str, Any]:
    """Paired daily book-vs-benchmark excess statistics (annualized ΔLogG, HAC t/p/MDE80, Ulcer, CDaR95)."""
    rb = np.asarray(book_returns, dtype=np.float64)
    rm = np.asarray(bench_returns, dtype=np.float64)
    if rb.shape != rm.shape or rb.ndim != 1:
        raise ValueError(f"book_returns and bench_returns must be 1D with matching shape, got {rb.shape} vs {rm.shape}")
    valid = np.isfinite(rb) & np.isfinite(rm)
    rb, rm = rb[valid], rm[valid]
    n = len(rb)
    if n < 3:
        return {
            "n_days": int(n),
            "ann_logg_book": float("nan"),
            "ann_logg_bench": float("nan"),
            "ann_delta_logg": float("nan"),
            "hac_se_ann": float("nan"),
            "hac_t": float("nan"),
            "hac_p": float("nan"),
            "mde80_ann": float("nan"),
            "ir_ann": float("nan"),
            "ulcer_book": float("nan"),
            "ulcer_bench": float("nan"),
            "cdar95_book": float("nan"),
            "cdar95_bench": float("nan"),
        }
    lrb = np.log1p(np.clip(rb, -0.999999, None))
    lrm = np.log1p(np.clip(rm, -0.999999, None))
    diff_lr = lrb - lrm
    diff_ar = rb - rm
    nw = newey_west_mean(diff_lr, lag=lag)
    se_ann = float(nw["se"] * trading_days) if np.isfinite(nw["se"]) else float("nan")
    sd_ar = float(np.std(diff_ar, ddof=1))
    ir_ann = float((np.mean(diff_ar) / sd_ar) * math.sqrt(trading_days)) if sd_ar > 1e-12 else float("nan")
    return {
        "n_days": int(n),
        "ann_logg_book": float(np.mean(lrb) * trading_days),
        "ann_logg_bench": float(np.mean(lrm) * trading_days),
        "ann_delta_logg": float(nw["mean"] * trading_days),
        "hac_se_ann": se_ann,
        "hac_t": float(nw["t"]),
        "hac_p": float(nw["p"]),
        "mde80_ann": mde_80(se_ann),
        "ir_ann": ir_ann,
        "ulcer_book": ulcer_index(rb),
        "ulcer_bench": ulcer_index(rm),
        "cdar95_book": cdar_95(rb),
        "cdar95_bench": cdar_95(rm),
    }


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


def clustered_se_mean(
    values: np.ndarray | Sequence[float],
    clusters: np.ndarray | Sequence[Any],
    *,
    one_sided_positive: bool = False,
) -> dict[str, float]:
    """One-way cluster-robust mean, SE, t-stat, p-value, and MDE80 (Liang-Zeger with G/(G-1) correction)."""
    y = np.asarray(values, dtype=np.float64)
    c = np.asarray(clusters)
    ok = np.isfinite(y)
    y, c = y[ok], c[ok]
    n = len(y)
    if n < 2:
        return {"n": n, "n_clusters": 0, "mean": float("nan"), "se": float("nan"), "t": float("nan"), "p": float("nan"), "mde_80": float("nan")}
    uniq, inv = np.unique(c, return_inverse=True)
    G = len(uniq)
    mu = float(np.mean(y))
    if G < 2:
        return {"n": n, "n_clusters": int(G), "mean": mu, "se": float("nan"), "t": float("nan"), "p": float("nan"), "mde_80": float("nan")}
    resid = y - mu
    cluster_sums = np.bincount(inv, weights=resid, minlength=G)
    # Small-sample cluster variance: (G / (G - 1)) * sum_g (sum_{i in g} e_i)^2 / n^2
    var_mu = (G / float(G - 1)) * float(np.sum(cluster_sums**2)) / float(n * n)
    se = math.sqrt(max(var_mu, 0.0))
    t_stat = mu / se if se > 1e-12 else 0.0
    df = max(G - 1, 1)
    if one_sided_positive:
        p_val = float(scipy_stats.t.sf(t_stat, df=df))
    else:
        p_val = float(2.0 * scipy_stats.t.sf(abs(t_stat), df=df))
    mde80 = float(Z_MDE_80 * se)
    return {
        "n": int(n),
        "n_clusters": int(G),
        "mean": mu,
        "se": se,
        "t": t_stat,
        "p": p_val,
        "mde_80": mde80,
    }


def clustered_ols(
    y: np.ndarray | Sequence[float],
    X: np.ndarray,
    clusters: np.ndarray | Sequence[Any],
    *,
    add_intercept: bool = True,
) -> dict[str, Any]:
    """OLS with one-way Cameron-Miller cluster-robust covariance matrix."""
    yv = np.asarray(y, dtype=np.float64)
    Xm = np.asarray(X, dtype=np.float64)
    if Xm.ndim == 1:
        Xm = Xm[:, None]
    cv = np.asarray(clusters)
    ok = np.isfinite(yv) & np.all(np.isfinite(Xm), axis=1)
    yv, Xm, cv = yv[ok], Xm[ok], cv[ok]
    if add_intercept:
        Xm = np.column_stack([np.ones(len(yv), dtype=np.float64), Xm])
    n, k = Xm.shape
    uniq, inv = np.unique(cv, return_inverse=True)
    G = len(uniq)
    if n <= k or G < 2:
        raise ValueError(f"Insufficient observations/clusters for clustered_ols: n={n}, k={k}, G={G}")

    xtx_inv = np.linalg.pinv(Xm.T @ Xm)
    beta = xtx_inv @ (Xm.T @ yv)
    resid = yv - Xm @ beta

    # Meat matrix: sum_g (X_g^T e_g)(X_g^T e_g)^T
    meat = np.zeros((k, k), dtype=np.float64)
    for g in range(G):
        mg = inv == g
        sg = Xm[mg].T @ resid[mg]
        meat += np.outer(sg, sg)

    # Cameron-Miller small-sample adjustment
    scale = (G / float(G - 1)) * ((n - 1) / float(max(n - k, 1)))
    cov = scale * (xtx_inv @ meat @ xtx_inv)
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    t_stat = np.where(se > 1e-12, beta / se, 0.0)
    p_two = 2.0 * scipy_stats.t.sf(np.abs(t_stat), df=max(G - 1, 1))
    p_pos = scipy_stats.t.sf(t_stat, df=max(G - 1, 1))
    return {
        "n": int(n),
        "n_clusters": int(G),
        "coef": beta,
        "se": se,
        "t": t_stat,
        "p_two_sided": p_two,
        "p_one_sided_pos": p_pos,
    }


def romano_wolf_cluster_stepdown(
    values_mat: np.ndarray,
    clusters: np.ndarray | Sequence[Any],
    *,
    n_boot: int = 2000,
    seed: int = 20261211,
    one_sided: bool = True,
) -> dict[str, Any]:
    """Romano-Wolf (2005) step-down FWER p-values via cluster bootstrap over K grid cells.

    Parameters
    ----------
    values_mat : np.ndarray, shape `(K, N)`
        Per-observation outcomes (e.g. excess returns) for `K` hypotheses (e.g. 27 grid cells).
    clusters : array-like, shape `(N,)`
        Cluster ID (e.g. `A-episode` ID) for each observation.
    """
    M = np.asarray(values_mat, dtype=np.float64)
    assert M.ndim == 2, f"Expected 2D (K, N), got {M.shape}"
    K, N = M.shape
    cv = np.asarray(clusters)
    assert len(cv) == N
    uniq, inv = np.unique(cv, return_inverse=True)
    G = len(uniq)
    if G < 2:
        raise ValueError(f"Need >= 2 clusters for Romano-Wolf cluster bootstrap, got G={G}")

    # Pre-aggregate per-cluster sums & counts for fast cluster bootstrap
    obs_mean = np.empty(K, dtype=np.float64)
    obs_se = np.empty(K, dtype=np.float64)
    c_sums = np.zeros((K, G), dtype=np.float64)
    c_cnts = np.zeros((K, G), dtype=np.float64)
    for k in range(K):
        st = clustered_se_mean(M[k], cv, one_sided_positive=one_sided)
        obs_mean[k] = st["mean"]
        obs_se[k] = st["se"]
        ok = np.isfinite(M[k])
        c_sums[k] = np.bincount(inv[ok], weights=M[k, ok], minlength=G)
        c_cnts[k] = np.bincount(inv[ok], minlength=G)

    raw_t = np.where(obs_se > 1e-12, obs_mean / obs_se, 0.0)
    t_obs = raw_t if one_sided else np.abs(raw_t)
    order = np.argsort(-t_obs, kind="mergesort")
    t_ord = t_obs[order]
    m_ord = obs_mean[order]
    se_ord = obs_se[order]
    cs_ord = c_sums[order]
    cc_ord = c_cnts[order]

    rng = np.random.default_rng(seed)
    raw_exc = np.zeros(K, dtype=np.int64)
    rw_exc = np.zeros(K, dtype=np.int64)

    for _ in range(n_boot):
        g_idx = rng.integers(0, G, size=G)
        tot_s = cs_ord[:, g_idx].sum(axis=1)
        tot_n = np.maximum(cc_ord[:, g_idx].sum(axis=1), 1.0)
        b_mean = tot_s / tot_n
        t_b = np.where(se_ord > 1e-12, (b_mean - m_ord) / se_ord, 0.0)
        if not one_sided:
            t_b = np.abs(t_b)
        raw_exc += (t_b >= t_ord).astype(np.int64)
        rev_max = np.maximum.accumulate(t_b[::-1])[::-1]
        rw_exc += (rev_max >= t_ord).astype(np.int64)

    raw_p_ord = (1.0 + raw_exc) / (n_boot + 1.0)
    rw_p_ord = np.minimum(1.0, np.maximum.accumulate((1.0 + rw_exc) / (n_boot + 1.0)))

    raw_p = np.empty(K, dtype=np.float64)
    rw_p = np.empty(K, dtype=np.float64)
    raw_p[order] = raw_p_ord
    rw_p[order] = rw_p_ord

    return {
        "n_hypotheses": int(K),
        "n_clusters": int(G),
        "n_boot": int(n_boot),
        "mean": obs_mean,
        "se": obs_se,
        "t_stat": t_obs,
        "raw_p": raw_p,
        "rw_p": rw_p,
    }


def wild_cluster_bootstrap_ols(
    y: np.ndarray | Sequence[float],
    X: np.ndarray,
    clusters: np.ndarray | Sequence[Any],
    *,
    param_idx: int = 1,
    contrast: np.ndarray | Sequence[float] | None = None,
    n_boot: int = 9999,
    seed: int = 20261211,
    add_intercept: bool = False,
    alternative: str = "greater",
) -> dict[str, Any]:
    """Restricted Wild Cluster Bootstrap (WCR, Rademacher +/-1 weights) for OLS or linear contrast c'beta = 0.

    Implements Cameron-Gelbach-Miller (2008) / MacKinnon-Webb (2017) studentized WCR bootstrap:
      1. Estimate unrestricted OLS beta_hat and CR1 cluster-robust SE of theta = c'beta_hat, t_obs = theta / SE.
      2. Estimate restricted OLS beta_r subject to c'beta_r = 0 and compute restricted residuals e_r = y - X beta_r.
      3. For b = 1..B, draw Rademacher weights w_g in {-1, +1} per cluster g = 1..G, form y*_b = X beta_r + w_{g(i)} e_r,
         re-estimate theta*_b = c'beta*_b and its CR1 SE*_b, and form t*_b = theta*_b / SE*_b.
      4. Compute bootstrap p-value and 90%/95% percentile-t confidence bounds.
    """
    yv = np.asarray(y, dtype=np.float64)
    Xm = np.asarray(X, dtype=np.float64)
    if Xm.ndim == 1:
        Xm = Xm[:, None]
    cv = np.asarray(clusters)
    ok = np.isfinite(yv) & np.all(np.isfinite(Xm), axis=1)
    yv, Xm, cv = yv[ok], Xm[ok], cv[ok]
    if add_intercept:
        Xm = np.column_stack([np.ones(len(yv), dtype=np.float64), Xm])
    n, k = Xm.shape
    uniq, inv = np.unique(cv, return_inverse=True)
    G = len(uniq)
    if n <= k or G < 2:
        raise ValueError(f"Insufficient observations/clusters for wild_cluster_bootstrap_ols: n={n}, k={k}, G={G}")

    if contrast is not None:
        c = np.asarray(contrast, dtype=np.float64).reshape(-1)
        if len(c) != k:
            raise ValueError(f"contrast length {len(c)} != X cols {k}")
    else:
        c = np.zeros(k, dtype=np.float64)
        c[param_idx] = 1.0

    # Unrestricted OLS
    xtx = Xm.T @ Xm
    xtx_inv = np.linalg.pinv(xtx)
    beta = xtx_inv @ (Xm.T @ yv)
    resid = yv - Xm @ beta

    # Projection vector a = (X'X)^-1 c, so theta_hat = a' X' y and score_g = a' X_g' e_g = s_g' e_g where s_i = (X a)_i
    a = xtx_inv @ c
    theta_hat = float(c @ beta)
    s_vec = Xm @ a  # (n,)

    # CR1 scaling factor for scalar contrast theta = c'beta
    cr1_scale = (G / float(G - 1)) * ((n - 1) / float(max(n - k, 1)))

    # Unrestricted CR1 SE for theta_hat
    g_scores_obs = np.bincount(inv, weights=s_vec * resid, minlength=G)
    se_obs = math.sqrt(max(0.0, cr1_scale * float(np.sum(g_scores_obs ** 2))))
    t_obs = theta_hat / se_obs if se_obs > 1e-12 else 0.0

    # Restricted OLS under c'beta = 0:
    # beta_r = beta - (xtx_inv c) * (c'beta) / (c' xtx_inv c)
    denom_r = float(c @ a)
    if denom_r <= 1e-15:
        raise ValueError("Singular contrast c' (X'X)^-1 c == 0")
    beta_r = beta - a * (theta_hat / denom_r)
    e_r = yv - Xm @ beta_r

    # Precompute cluster-level objects for O(G * k * B) vectorized WCR bootstrap!
    # Notice: for y*_b = X beta_r + sum_g w_{g,b} e_{r,g},
    #   beta*_b - beta_r = (X'X)^-1 sum_g w_{g,b} (X_g' e_{r,g})
    #   theta*_b = c' beta*_b = sum_g w_{g,b} (a' X_g' e_{r,g}) = sum_g w_{g,b} u_g
    #   resid*_b on cluster h: e*_{h,b} = w_{h,b} e_{r,h} - X_h (beta*_b - beta_r)
    #   score*_{h,b} = s_h' e*_{h,b} = w_{h,b} u_h - (s_h' X_h) (beta*_b - beta_r)
    #                = w_{h,b} u_h - sum_g w_{g,b} M_{h,g}
    # where M_{h,g} = (s_h' X_h) (X'X)^-1 (X_g' e_{r,g}) is a (G, G) matrix!
    # Wait: (G, G) with G <= 600 is tiny (< 3 MB), making 9,999 WCR reps run in ~0.15s!
    Xe_g = np.zeros((G, k), dtype=np.float64)
    sX_g = np.zeros((G, k), dtype=np.float64)
    for g in range(G):
        mg = inv == g
        Xg = Xm[mg]
        Xe_g[g] = Xg.T @ e_r[mg]
        sX_g[g] = s_vec[mg] @ Xg

    u_g = Xe_g @ a  # (G,) = a' X_g' e_{r,g}
    # M[h, g] = sX_g[h] @ xtx_inv @ Xe_g[g]
    M = (sX_g @ xtx_inv) @ Xe_g.T  # (G, G)

    rng = np.random.default_rng(seed)
    t_boot = np.empty(n_boot, dtype=np.float64)
    # Process in chunks of 1000 for low peak RAM
    chunk = 1000
    for b0 in range(0, n_boot, chunk):
        b1 = min(n_boot, b0 + chunk)
        B_c = b1 - b0
        W = rng.choice(np.array([-1.0, 1.0]), size=(G, B_c))  # (G, B_c)
        theta_b = u_g @ W  # (B_c,)
        scores_b = (u_g[:, None] * W) - (M @ W)  # (G, B_c)
        se_b = np.sqrt(np.maximum(cr1_scale * np.sum(scores_b ** 2, axis=0), 1e-30))
        t_boot[b0:b1] = theta_b / se_b

    if alternative == "greater":
        p_boot = float((1.0 + np.sum(t_boot >= t_obs)) / (n_boot + 1.0))
    elif alternative == "less":
        p_boot = float((1.0 + np.sum(t_boot <= t_obs)) / (n_boot + 1.0))
    else:
        p_boot = float((1.0 + np.sum(np.abs(t_boot) >= abs(t_obs))) / (n_boot + 1.0))

    # Percentile-t confidence bounds using bootstrap t quantiles
    q05, q10, q90, q95, q025, q975 = np.quantile(t_boot, [0.05, 0.10, 0.90, 0.95, 0.025, 0.975])
    # 90% two-sided CI upper bound (used for SESOI equivalence negation: upper < 0.4%)
    ci90_low = theta_hat - float(q95) * se_obs
    ci90_high = theta_hat - float(q05) * se_obs
    ci95_low = theta_hat - float(q975) * se_obs
    ci95_high = theta_hat - float(q025) * se_obs

    return {
        "n": int(n),
        "n_clusters": int(G),
        "n_boot": int(n_boot),
        "estimate": float(theta_hat),
        "se_cr1": float(se_obs),
        "t_obs": float(t_obs),
        "p_boot": float(p_boot),
        "alternative": alternative,
        "ci90": (float(ci90_low), float(ci90_high)),
        "ci95": (float(ci95_low), float(ci95_high)),
    }
