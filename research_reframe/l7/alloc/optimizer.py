"""Exact convex portfolio optimizer (ADMM) and causal Sigma / mu estimators for L7 Allocation v0.2.

Solves on the long-only risky simplex {w >= 0, sum(w) = 1}:
    min_w  0.5 * gamma * w^T Sigma_H w - mu_H^T w
           + sum_i [ c_buy[i] * max(w[i] - w0[i], 0) + c_sell[i] * max(w0[i] - w[i], 0) ]

All three terms are in identical holding-period return units (H = 21 monthly, H = 5 weekly).
Supports both single-solve (M = 1) and vectorized multi-column solves (M = 500 for the
shuffled-mu permutation null) sharing the exact same Cholesky factorization of (Q + rho I).
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from sklearn.covariance import LedoitWolf

from .config import MOM_LOOKBACK, MOM_SKIP, PRIOR_IC_MONTHLY, REV_LOOKBACK, Z_CLIP


def estimate_covariance(
    ret_window: np.ndarray,
    cov_mode: str,
) -> tuple[np.ndarray, float]:
    """Estimate daily covariance matrix strictly from `ret_window` of shape `(W, N)`.

    Returns `(sigma_daily, lw_shrinkage)`.
    - `cov_mode == 'full'`: Ledoit-Wolf shrinkage covariance (`assume_centered=False`).
    - `cov_mode == 'diag'`: Diagonal sample variance (`ddof=1`).
    - `cov_mode == 'none'`: Isotropic variance `mean(var_i) * I` (at mu=0 yields 1/N).
    """
    r = np.asarray(ret_window, dtype=np.float64)
    assert r.ndim == 2 and r.shape[0] >= 20 and r.shape[1] >= 1
    assert np.all(np.isfinite(r)), "Non-finite values in covariance estimation window"
    n = r.shape[1]

    if n == 1:
        v = max(float(np.var(r[:, 0], ddof=1)), 1e-10)
        return np.array([[v]], dtype=np.float64), 0.0

    if cov_mode == "full":
        lw = LedoitWolf(assume_centered=False).fit(r)
        cov = np.asarray(lw.covariance_, dtype=np.float64)
        cov = 0.5 * (cov + cov.T)
        # Ensure strict positive definiteness for Cholesky
        min_eig = float(np.linalg.eigvalsh(cov)[0])
        if min_eig < 1e-12:
            cov = cov + (1e-12 - min_eig) * np.eye(n)
        return cov, float(lw.shrinkage_)
    if cov_mode == "diag":
        v = np.maximum(np.var(r, axis=0, ddof=1), 1e-10)
        return np.diag(v), 1.0
    if cov_mode == "none":
        v = np.maximum(np.var(r, axis=0, ddof=1), 1e-10)
        return float(np.mean(v)) * np.eye(n), 1.0
    raise ValueError(f"Unknown cov_mode={cov_mode!r}")


def estimate_mu_holding(
    ret_hist: np.ndarray,
    daily_vol: np.ndarray,
    mu_mode: str,
    holding_days: int,
    *,
    prior_ic_monthly: float = PRIOR_IC_MONTHLY,
    z_clip: float = Z_CLIP,
) -> np.ndarray:
    """Estimate cross-sectionally demeaned holding-period expected return vector `mu_H`.

    Parameters
    ----------
    ret_hist : ndarray of shape `(T_so_far, N)`
        Strictly causal historical daily returns ending at `t_reb` (no future rows!).
        May contain NaNs earlier in history for newer assets (last `W` rows are finite).
    daily_vol : ndarray of shape `(N,)`
        Trailing daily volatility of each active asset (over `[t_reb - W + 1, t_reb]`).
    mu_mode : {'none', 'mom', 'rev'}
        - 'none': zero vector
        - 'mom': Moskowitz-Grinblatt 12-1 momentum (`[t-251, t-21]`, skipping 21d)
        - 'rev': Short-term 1-month reversal (`-[t-20, t]`)
    holding_days : int
        Holding horizon `H` (`21` monthly, `5` weekly).
    """
    n = ret_hist.shape[1]
    if mu_mode == "none" or n <= 1:
        return np.zeros(n, dtype=np.float64)

    t_len = ret_hist.shape[0]
    raw = np.full(n, np.nan, dtype=np.float64)

    if mu_mode == "mom":
        if t_len >= MOM_LOOKBACK:
            # Window [-252 : -21] => 231 trading days skipping most recent 21 trading days
            sub = ret_hist[t_len - MOM_LOOKBACK : t_len - MOM_SKIP, :]
            # Also require all 252 trailing days finite so skip-month exists cleanly
            full_252 = ret_hist[t_len - MOM_LOOKBACK :, :]
            valid = np.all(np.isfinite(full_252), axis=0)
            if np.any(valid):
                raw[valid] = np.prod(1.0 + sub[:, valid], axis=0) - 1.0
    elif mu_mode == "rev":
        if t_len >= REV_LOOKBACK:
            sub = ret_hist[t_len - REV_LOOKBACK :, :]
            valid = np.all(np.isfinite(sub), axis=0)
            if np.any(valid):
                raw[valid] = -(np.prod(1.0 + sub[:, valid], axis=0) - 1.0)
    else:
        raise ValueError(f"Unknown mu_mode={mu_mode!r}")

    valid_mask = np.isfinite(raw)
    if int(np.sum(valid_mask)) < 2:
        return np.zeros(n, dtype=np.float64)

    vals = raw[valid_mask]
    sd = float(np.std(vals, ddof=1))
    if sd <= 1e-12:
        return np.zeros(n, dtype=np.float64)

    z = np.zeros(n, dtype=np.float64)
    z_v = (vals - float(np.mean(vals))) / sd
    z_v = np.clip(z_v, -z_clip, z_clip)
    z_v = z_v - float(np.mean(z_v))
    z[valid_mask] = z_v

    # Fixed Grinold-Kahn shrinkage toward zero: frequency-invariant annualized expected alpha
    mu_daily = (prior_ic_monthly / np.sqrt(21.0)) * np.asarray(daily_vol, dtype=np.float64) * z
    mu_h = float(holding_days) * mu_daily
    # Re-demean across active set so sum(mu_H) == 0 (pure relative rotation, zero timing leakage)
    mu_h = mu_h - float(np.mean(mu_h))
    return mu_h


def _prox_simplex_asymmetric_l1(
    V: np.ndarray,
    W0: np.ndarray,
    c_buy: np.ndarray,
    c_sell: np.ndarray,
    rho: float,
    n_bisect: int = 34,
) -> np.ndarray:
    """Exact vectorized proximal operator for asymmetric L1 turnover cost on the probability simplex.

    Solves column-wise for each column `m` in `0..M-1`:
        min_{z >= 0, sum(z) = 1}  0.5 * rho * ||z - v||_2^2
                                  + sum_i [ c_buy[i] * (z_i - w0_i)_+ + c_sell[i] * (w0_i - z_i)_+ ]
    """
    cb_r = (c_buy / rho)[:, None]
    cs_r = (c_sell / rho)[:, None]
    inv_rho = 1.0 / rho

    # Tight brackets for Lagrange multiplier nu so sum(z(nu_lo)) >= 1 >= sum(z(nu_hi))
    nu_hi = rho * np.max(V, axis=0) + float(np.max(c_sell)) + 1.0
    nu_lo = rho * (np.min(V, axis=0) - 1.0) - float(np.max(c_buy)) - 1.0

    for _ in range(n_bisect):
        nu_mid = 0.5 * (nu_lo + nu_hi)
        shift = (nu_mid * inv_rho)[None, :]
        a = V - shift - cb_r
        b = V - shift + cs_r
        Z = np.maximum(0.0, np.clip(W0, a, b))
        s = np.sum(Z, axis=0)
        too_high = s > 1.0
        nu_lo = np.where(too_high, nu_mid, nu_lo)
        nu_hi = np.where(too_high, nu_hi, nu_mid)

    nu = 0.5 * (nu_lo + nu_hi)
    shift = (nu * inv_rho)[None, :]
    Z = np.maximum(0.0, np.clip(W0, V - shift - cb_r, V - shift + cs_r))
    # Tiny numerical renormalization to ensure sum == 1 to machine precision
    col_sum = np.sum(Z, axis=0, keepdims=True)
    Z = np.where(col_sum > 0.0, Z / col_sum, 1.0 / V.shape[0])
    return Z


def solve_qp_simplex_l1_batch(
    Q: np.ndarray,
    q_mat: np.ndarray,
    W0: np.ndarray,
    c_buy: np.ndarray,
    c_sell: np.ndarray,
    *,
    tol: float = 1e-8,
    max_iter: int = 500,
) -> np.ndarray:
    """Solve `M` convex QPs in parallel via exact ADMM sharing the same Hessian `Q`.

    Parameters
    ----------
    Q : ndarray `(N, N)` symmetric positive definite (`gamma * Sigma_H`).
    q_mat : ndarray `(N, M)` linear return terms (`mu_H`).
    W0 : ndarray `(N, M)` pre-rebalance drifted weights (non-negative; may sum <= 1 if an asset retired).
    c_buy, c_sell : ndarray `(N,)` non-negative buy/sell cost rates.

    Returns
    -------
    Z : ndarray `(N, M)` optimal simplex weights (`Z >= 0`, `sum(Z, axis=0) == 1`).
    """
    n, m = q_mat.shape
    if n == 1:
        return np.ones((1, m), dtype=np.float64)

    diag_med = float(np.median(np.diag(Q)))
    rho = max(2.0 * diag_med, 1e-3)
    c_fac = cho_factor(Q + rho * np.eye(n), lower=True, check_finite=False)

    # Warm-start from normalized W0 (or 1/N if W0 sums to 0)
    w0_sum = np.sum(W0, axis=0, keepdims=True)
    Z = np.where(w0_sum > 1e-12, W0 / np.maximum(w0_sum, 1e-12), 1.0 / n)
    U = np.zeros((n, m), dtype=np.float64)

    for it in range(max_iter):
        rhs = q_mat + rho * (Z - U)
        W = cho_solve(c_fac, rhs, check_finite=False)
        Z_new = _prox_simplex_asymmetric_l1(W + U, W0, c_buy, c_sell, rho)
        U = U + (W - Z_new)

        if (it + 1) % 5 == 0 or it == max_iter - 1:
            r_prim = float(np.max(np.abs(W - Z_new)))
            r_dual = float(rho * np.max(np.abs(Z_new - Z)))
            Z = Z_new
            if r_prim <= tol and r_dual <= tol:
                break
        else:
            Z = Z_new

    return Z


def solve_qp_simplex_l1(
    Q: np.ndarray,
    q: np.ndarray,
    w0: np.ndarray,
    c_buy: np.ndarray,
    c_sell: np.ndarray,
    *,
    tol: float = 1e-8,
    max_iter: int = 500,
) -> np.ndarray:
    """Single-vector wrapper around `solve_qp_simplex_l1_batch`."""
    Z = solve_qp_simplex_l1_batch(
        Q,
        np.asarray(q, dtype=np.float64)[:, None],
        np.asarray(w0, dtype=np.float64)[:, None],
        np.asarray(c_buy, dtype=np.float64),
        np.asarray(c_sell, dtype=np.float64),
        tol=tol,
        max_iter=max_iter,
    )
    return Z[:, 0]


def closed_form_inverse_vol(daily_vol: np.ndarray) -> np.ndarray:
    """Closed-form inverse-volatility weights `w_i proportional to 1 / sigma_i`."""
    inv_v = 1.0 / np.maximum(np.asarray(daily_vol, dtype=np.float64), 1e-8)
    return inv_v / float(np.sum(inv_v))
