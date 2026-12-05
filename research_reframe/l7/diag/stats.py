"""Statistical inference, Newey-West HAC, MDE, stationary bootstrap, Holm, and exact Shapley.

Matches Rulings R4, R7, R9, R10 in `L7_DIAG_SYNTHESIS_v0.2.md`.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import stats as scipy_stats


def newey_west_mean(
    x: np.ndarray,
    lag: int = 6,
) -> dict[str, float]:
    """Mean, Newey-West HAC SE (Bartlett kernel), t-stat, two-sided p, and effective N."""
    arr = np.asarray(x, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 2:
        return {
            "n": float(n),
            "n_eff": float(n),
            "mean": float(arr[0]) if n == 1 else np.nan,
            "sd": np.nan,
            "se": np.nan,
            "t": np.nan,
            "p": np.nan,
            "mde_80": np.nan,
            "lag": float(lag),
        }
    mu = float(np.mean(arr))
    xc = arr - mu
    gamma0 = float(np.dot(xc, xc) / n)
    if gamma0 <= 0.0:
        return {
            "n": float(n),
            "n_eff": float(n),
            "mean": mu,
            "sd": 0.0,
            "se": 0.0,
            "t": 0.0 if abs(mu) < 1e-15 else float(np.sign(mu) * np.inf),
            "p": 1.0 if abs(mu) < 1e-15 else 0.0,
            "mde_80": 0.0,
            "lag": float(lag),
        }
    L = min(max(int(lag), 0), n - 1)
    lrv = gamma0
    acf_sum = 0.0
    for j in range(1, L + 1):
        w = 1.0 - j / (L + 1.0)
        gj = float(np.dot(xc[j:], xc[:-j]) / n)
        lrv += 2.0 * w * gj
        acf_sum += 2.0 * w * (gj / gamma0)
    # Guard negative LRV in tiny samples
    lrv = max(lrv, gamma0 * 1e-6)
    # Finite-sample adjustment n / (n - 1)
    var_mean = (lrv / n) * (n / (n - 1.0))
    se = float(math.sqrt(var_mean))
    t_stat = float(mu / se) if se > 0.0 else np.nan
    p_val = float(2.0 * scipy_stats.norm.sf(abs(t_stat))) if np.isfinite(t_stat) else np.nan
    # Effective sample size based on Bartlett autocorrelation factor
    n_eff = float(n / max(1.0 + acf_sum, 1.0))
    # 80% power, alpha=0.05 two-sided MDE: (z_{0.975} + z_{0.80}) * SE
    mde_80 = float((1.959963984540054 + 0.8416212335729143) * se)
    return {
        "n": float(n),
        "n_eff": n_eff,
        "mean": mu,
        "sd": float(np.std(arr, ddof=1)),
        "se": se,
        "t": t_stat,
        "p": p_val,
        "mde_80": mde_80,
        "lag": float(L),
    }


def holm_adjust(p_values: list[float] | np.ndarray) -> np.ndarray:
    """Holm-Bonferroni step-down adjusted p-values (handles NaNs gracefully)."""
    p = np.asarray(p_values, dtype=np.float64)
    m = len(p)
    out = np.full(m, np.nan, dtype=np.float64)
    valid_idx = np.where(np.isfinite(p))[0]
    k = len(valid_idx)
    if k == 0:
        return out
    pv = p[valid_idx]
    order = np.argsort(pv)
    adj_sorted = np.empty(k, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pv[idx] * (k - rank))
        running_max = max(running_max, val)
        adj_sorted[idx] = running_max
    out[valid_idx] = adj_sorted
    return out


def shapley_values_5(payoffs: dict[tuple[int, int, int, int, int], float]) -> np.ndarray:
    """Exact 5-player Shapley attribution of LOSS from toggle state (0,0,0,0,0) -> (1,1,1,1,1).

    `payoffs[mask]` is the mean return (e.g., excess bp/day) when toggles with bit=1 are ON.
    Loss of enabling toggle k in coalition S is `payoffs[S] - payoffs[S U {k}]` so positive
    Shapley value means toggle k CAUSED A LOSS (reduced return).
    Sum of all 5 Shapley values equals `payoffs[(0,0,0,0,0)] - payoffs[(1,1,1,1,1)]` exactly.
    """
    n_players = 5
    facts = [math.factorial(k) for k in range(n_players + 1)]
    denom = float(facts[n_players])
    phi = np.zeros(n_players, dtype=np.float64)
    for k in range(n_players):
        for bitmask in range(1 << n_players):
            if (bitmask >> k) & 1:
                continue
            s_tuple = tuple((bitmask >> j) & 1 for j in range(n_players))
            su_mask = bitmask | (1 << k)
            su_tuple = tuple((su_mask >> j) & 1 for j in range(n_players))
            s_size = sum(s_tuple)
            weight = facts[s_size] * facts[n_players - s_size - 1] / denom
            phi[k] += weight * (payoffs[s_tuple] - payoffs[su_tuple])
    return phi


def shapley_matrix_weights(n_players: int = 5) -> np.ndarray:
    """Precompute linear `(n_players, 2^n_players)` matrix `W` such that `phi = W @ v`
    where `v[bitmask]` is the payoff of state `bitmask` (bit j = player j).

    Because Shapley is strictly linear in `v`, daily Shapley loss contributions
    `L_day = W @ R_day` (shape `(n_players, T)`) satisfy `mean(L_day, axis=1) == shapley(mean(R_day))`!
    This makes paired stationary bootstrap over all 32 toggle runs instantaneous and exact.
    """
    n_states = 1 << n_players
    facts = [math.factorial(k) for k in range(n_players + 1)]
    denom = float(facts[n_players])
    W = np.zeros((n_players, n_states), dtype=np.float64)
    for k in range(n_players):
        for bitmask in range(n_states):
            if (bitmask >> k) & 1:
                continue
            s_size = bitmask.bit_count()
            weight = facts[s_size] * facts[n_players - s_size - 1] / denom
            W[k, bitmask] += weight
            W[k, bitmask | (1 << k)] -= weight
    return W


def stationary_bootstrap_channel_ranking(
    daily_losses: np.ndarray,
    channel_names: list[str],
    *,
    mean_block: float = 20.0,
    n_boot: int = 2500,
    seed: int = 20261204,
) -> dict[str, Any]:
    """Paired Politis-Romano (1994) stationary bootstrap across K loss channels.

    Parameters
    ----------
    daily_losses : ndarray of shape `(K, T)`
        Daily loss series (in bp/day or return units; positive = loss) for each channel.
    channel_names : list[str]
        Names of the K channels.

    Returns
    -------
    Dict containing point means, bootstrap SEs, 95% CIs, two-sided centered raw p-values,
    Holm-adjusted p-values across the K channels, and `P(channel k is largest)`.
    """
    L = np.asarray(daily_losses, dtype=np.float64)
    K, T = L.shape
    assert K == len(channel_names) and T >= 20
    # Drop any day with non-finite values across channels
    valid_days = np.all(np.isfinite(L), axis=0)
    L = L[:, valid_days]
    T = L.shape[1]

    obs_means = L.mean(axis=1)  # (K,)
    rng = np.random.default_rng(seed)
    p_restart = 1.0 / float(mean_block)

    boot_means = np.empty((n_boot, K), dtype=np.float64)
    chunk = 250
    for start in range(0, n_boot, chunk):
        m = min(chunk, n_boot - start)
        idx = np.empty((m, T), dtype=np.int32)
        idx[:, 0] = rng.integers(0, T, size=m, dtype=np.int32)
        restarts = rng.random((m, T - 1)) < p_restart
        fresh = rng.integers(0, T, size=(m, T - 1), dtype=np.int32)
        for t in range(1, T):
            idx[:, t] = np.where(restarts[:, t - 1], fresh[:, t - 1], (idx[:, t - 1] + 1) % T)
        # L[:, idx] has shape (K, m, T) -> mean over T -> transpose to (m, K)
        # To keep peak memory small, iterate over K
        for k in range(K):
            boot_means[start : start + m, k] = L[k][idx].mean(axis=1)

    se_boot = boot_means.std(axis=0, ddof=1)
    ci_lo = np.quantile(boot_means, 0.025, axis=0)
    ci_hi = np.quantile(boot_means, 0.975, axis=0)

    # Centered two-sided p-value for H0: mean_k = 0
    centered = boot_means - obs_means[None, :]
    p_two = (1.0 + np.sum(np.abs(centered) >= np.abs(obs_means[None, :]), axis=0)) / (n_boot + 1.0)
    p_gt0 = (1.0 + np.sum(centered >= obs_means[None, :], axis=0)) / (n_boot + 1.0)
    p_holm = holm_adjust(p_two)

    # P(channel k is largest positive loss)
    argmax_k = np.argmax(boot_means, axis=1)
    p_largest = np.array([float(np.mean(argmax_k == k)) for k in range(K)], dtype=np.float64)

    rows: list[dict[str, Any]] = []
    for k, name in enumerate(channel_names):
        rows.append(
            {
                "channel": name,
                "mean": float(obs_means[k]),
                "se_boot": float(se_boot[k]),
                "ci_lo": float(ci_lo[k]),
                "ci_hi": float(ci_hi[k]),
                "p_raw": float(p_two[k]),
                "p_gt0": float(p_gt0[k]),
                "p_holm": float(p_holm[k]),
                "p_largest": float(p_largest[k]),
            }
        )
    return {
        "n_days": int(T),
        "n_boot": int(n_boot),
        "mean_block": float(mean_block),
        "seed": int(seed),
        "channels": rows,
        "boot_means": boot_means,
    }


def compounding_bridge(daily_ret: np.ndarray) -> dict[str, float]:
    """Exact bridge from arithmetic daily mean to geometric annualized CAGR.

    Exact identity:
        log(1 + CAGR) = 252 * mean(log(1 + r_t))
                      = 252 * mean(r_t) - 252 * (0.5 * mean(r_t^2)) + 252 * higher_order_rem
        CAGR = exp(252 * mean(log(1 + r_t))) - 1
    """
    r = np.asarray(daily_ret, dtype=np.float64)
    r = r[np.isfinite(r)]
    n = len(r)
    if n == 0:
        return {
            "days": 0.0,
            "arith_daily_bp": np.nan,
            "arith_ann": np.nan,
            "ann_vol": np.nan,
            "vol_drag_half_var_ann": np.nan,
            "higher_order_log_ann": np.nan,
            "log_cagr_ann": np.nan,
            "exp_convexity_ann": np.nan,
            "cagr": np.nan,
            "sharpe": np.nan,
            "mdd": np.nan,
        }
    mu = float(np.mean(r))
    sd = float(np.std(r, ddof=1)) if n > 1 else 0.0
    ann_vol = sd * math.sqrt(252.0)
    arith_ann = mu * 252.0
    # Second-order variance drag: 0.5 * E[r^2] * 252 (note E[r^2] = var + mu^2)
    vol_drag = 0.5 * float(np.mean(r * r)) * 252.0
    log_r = np.log1p(np.maximum(r, -0.999999999))
    log_ann = float(np.mean(log_r)) * 252.0
    higher_order = log_ann - (arith_ann - vol_drag)
    cagr = math.expm1(log_ann)
    exp_convexity = cagr - log_ann  # exp(g) - 1 - g >= 0
    nav = np.cumprod(1.0 + r)
    peak = np.maximum.accumulate(np.r_[1.0, nav])[1:]
    mdd = float(np.min(nav / peak - 1.0))
    sharpe = float(mu / sd * math.sqrt(252.0)) if sd > 0.0 else np.nan
    return {
        "days": float(n),
        "arith_daily_bp": mu * 1e4,
        "arith_ann": arith_ann,
        "ann_vol": ann_vol,
        "vol_drag_half_var_ann": vol_drag,
        "higher_order_log_ann": higher_order,
        "log_cagr_ann": log_ann,
        "exp_convexity_ann": exp_convexity,
        "cagr": cagr,
        "sharpe": sharpe,
        "mdd": mdd,
    }
