"""Strictly causal Avellaneda & Lee (2010) correlation-matrix PCA residuals & OU s-score.

Specification (L5_ROUND1_SYNTHESIS.md §3, C2):
- Correlation-matrix PCA estimated on trailing 252 trading days (`[t-251, t]`, expanding
  from `min_pca_days=60` during the initial year so early training days are usable while
  all days from `t >= 251` use the exact 252-day window).
- Idiosyncratic residuals accumulated over trailing 60 trading days (`[t-59, t]`).
- Outputs per pre-registered `k in (5, 15)`:
  - `pca_k{k}_s_score`: OU equilibrium z-score (-m_eq / sigma_eq), valid iff 0 < b < exp(-1/30)
  - `pca_k{k}_ou_b`: AR(1) persistence parameter b
  - `pca_k{k}_res_rev1`: 1-day idiosyncratic residual eps_t
  - `pca_k{k}_res_rev5`: 5-day cumulative idiosyncratic residual
  - `pca_k{k}_res_rev20`: 20-day cumulative idiosyncratic residual
  - `pca_k{k}_res_mom60`: 60-day standardized residual momentum (alpha * sqrt(m) / sigma_eps)

Hard causality invariant:
- For every trading day `t`, features depend ONLY on returns at dates <= `t`.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import polars as pl

OU_B_MAX = math.exp(-1.0 / 30.0)  # kappa > 252/30 = 8.4 (Avellaneda & Lee 2010)


def pca_feature_names(ks: Sequence[int] = (5, 15)) -> list[str]:
    names: list[str] = []
    for k in ks:
        names.extend(
            [
                f"pca_k{k}_s_score",
                f"pca_k{k}_ou_b",
                f"pca_k{k}_res_rev1",
                f"pca_k{k}_res_rev5",
                f"pca_k{k}_res_rev20",
                f"pca_k{k}_res_mom60",
            ]
        )
    return names


def _ou_stats_matrix(E: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized AR(1) / OU fit on cumulative residuals `X = cumsum(E, axis=0)`.

    E has shape (m, n_stocks) with no NaNs (m >= 40).
    Returns (s_score, ou_b) each of shape (n_stocks,) float32.
    """
    m, n = E.shape
    X = np.cumsum(E, axis=0, dtype=np.float64)
    # AR(1): X[1:] = a + b * X[:-1] + zeta
    x0 = X[:-1, :]  # (m-1, n)
    x1 = X[1:, :]   # (m-1, n)
    L = m - 1
    mx0 = x0.mean(axis=0)
    mx1 = x1.mean(axis=0)
    dx0 = x0 - mx0
    dx1 = x1 - mx1
    denom = np.sum(dx0 * dx0, axis=0)
    b = np.where(denom > 1e-20, np.sum(dx0 * dx1, axis=0) / np.where(denom > 1e-20, denom, 1.0), np.nan)
    a = mx1 - b * mx0
    zeta = x1 - (a + b * x0)
    # Sample std of innovation (ddof=1)
    var_zeta = np.sum(zeta * zeta, axis=0) / max(L - 1, 1)

    valid_ou = np.isfinite(b) & (b > 0.0) & (b < OU_B_MAX) & (var_zeta > 1e-20)
    safe_b = np.where(valid_ou, b, 0.5)
    m_eq = a / (1.0 - safe_b)
    sigma_eq = np.sqrt(np.where(valid_ou, var_zeta, 1.0) / (1.0 - safe_b * safe_b))
    # Since OLS with intercept makes X[-1] == 0 up to numerical precision,
    # (X[-1] - m_eq) / sigma_eq = -m_eq / sigma_eq (Avellaneda & Lee 2010 Eq. 15).
    raw_s = (X[-1, :] - m_eq) / np.where(sigma_eq > 1e-12, sigma_eq, np.nan)
    s_score = np.where(valid_ou & np.isfinite(raw_s), np.clip(raw_s, -10.0, 10.0), np.nan)
    ou_b = np.where(np.isfinite(b), np.clip(b, -2.0, 2.0), np.nan)
    return s_score.astype(np.float32), ou_b.astype(np.float32)


def _ou_stats_1d(eps: np.ndarray) -> tuple[float, float]:
    """Single-stock AR(1) / OU fit on 1-D residual array of length m >= 40."""
    m = len(eps)
    X = np.cumsum(eps, dtype=np.float64)
    x0 = X[:-1]
    x1 = X[1:]
    mx0 = x0.mean()
    mx1 = x1.mean()
    dx0 = x0 - mx0
    denom = float(dx0 @ dx0)
    if denom <= 1e-20:
        return (np.nan, np.nan)
    b = float(dx0 @ (x1 - mx1)) / denom
    a = mx1 - b * mx0
    zeta = x1 - (a + b * x0)
    var_zeta = float(zeta @ zeta) / max(m - 2, 1)
    ou_b = float(np.clip(b, -2.0, 2.0)) if np.isfinite(b) else np.nan
    if not (np.isfinite(b) and 0.0 < b < OU_B_MAX and var_zeta > 1e-20):
        return (np.nan, ou_b)
    m_eq = a / (1.0 - b)
    sigma_eq = math.sqrt(var_zeta / (1.0 - b * b))
    if sigma_eq <= 1e-12:
        return (np.nan, ou_b)
    s = float(np.clip((X[-1] - m_eq) / sigma_eq, -10.0, 10.0))
    return (s, ou_b)


def compute_pca_ou_from_matrix(
    R: np.ndarray,
    ks: Sequence[int] = (5, 15),
    pca_window: int = 252,
    resid_window: int = 60,
    min_pca_days: int = 60,
    min_resid_days: int = 40,
) -> dict[str, np.ndarray]:
    """Compute strictly causal PCA residual & OU s-score matrices from (T, N) return matrix `R`.

    `R[t, i]` is the daily return (`ret1`) of stock `i` on trading day `t` (NaN if absent/missing).
    Returns dict mapping feature name -> float32 array of shape (T, N).
    """
    R = np.asarray(R, dtype=np.float32)
    T, N = R.shape
    ks = tuple(sorted(set(int(k) for k in ks)))
    max_k = max(ks)
    if min_pca_days < resid_window:
        min_pca_days = resid_window

    out: dict[str, np.ndarray] = {
        name: np.full((T, N), np.nan, dtype=np.float32) for name in pca_feature_names(ks)
    }

    finite_mask = np.isfinite(R)

    for t in range(min_pca_days - 1, T):
        # Strictly causal window [t0, t] inclusive
        t0 = max(0, t - pca_window + 1)
        W = R[t0 : t + 1, :]             # (L, N)
        M_fin = finite_mask[t0 : t + 1, :]
        L = W.shape[0]
        if L < resid_window or L <= max_k + 2:
            continue

        # Core stocks for correlation-matrix PCA: >= 80% valid days in [t0, t]
        min_core = max(min_resid_days, int(math.ceil(0.8 * L)))
        valid_counts = M_fin.sum(axis=0)
        core_idx = np.flatnonzero(valid_counts >= min_core)
        if len(core_idx) <= max_k + 5:
            continue

        Wc = W[:, core_idx].astype(np.float64, copy=True)
        Mc = M_fin[:, core_idx]
        cnt_c = valid_counts[core_idx].astype(np.float64)

        # Standardize each core stock over its own valid observations -> correlation matrix PCA
        sums = np.where(Mc, Wc, 0.0).sum(axis=0)
        means = sums / cnt_c
        centered = np.where(Mc, Wc - means, 0.0)
        var = (centered * centered).sum(axis=0) / np.maximum(cnt_c - 1.0, 1.0)
        good_var = var > 1e-12
        if good_var.sum() <= max_k + 5:
            continue

        std = np.sqrt(var[good_var])
        Z = (centered[:, good_var] / std).astype(np.float32, copy=False)
        # Dual Gram matrix G = Z Z^T / (L - 1) of size (L, L) <= (252, 252)
        G = (Z @ Z.T).astype(np.float64) / max(L - 1, 1)
        eigvals, eigvecs = np.linalg.eigh(G)
        # Take top max_k eigenvectors in descending eigenvalue order
        order = np.argsort(eigvals)[::-1]
        pos_mask = eigvals[order] > 1e-10
        order = order[pos_mask]
        if len(order) < max_k:
            continue
        F_full = eigvecs[:, order[:max_k]]  # (L, max_k), orthonormal columns

        # 60-day residual window [t - resid_window + 1, t]
        r0 = t - resid_window + 1
        R60 = R[r0 : t + 1, :]             # (60, N)
        M60 = finite_mask[r0 : t + 1, :]   # (60, N)
        # Only compute for stocks that actually have a finite return on day t and >= min_resid_days
        cnt60 = M60.sum(axis=0)
        active_t = M60[-1, :] & (cnt60 >= min_resid_days)
        complete_idx = np.flatnonzero(active_t & (cnt60 == resid_window))
        partial_idx = np.flatnonzero(active_t & (cnt60 < resid_window))

        F60_all = F_full[-resid_window:, :]  # (60, max_k)
        ones60 = np.ones((resid_window, 1), dtype=np.float64)

        for k in ks:
            X_des = np.hstack([ones60, F60_all[:, :k]])  # (60, k+1)

            # Fast vectorized path for stocks with complete 60-day returns
            if len(complete_idx) > 0:
                Rc = R60[:, complete_idx].astype(np.float64, copy=False)  # (60, Nc)
                # Solve (X^T X) B = X^T Rc via pinv/lstsq (60 x (k+1))
                # Since X_des is well-conditioned, lstsq/pinv is exact and fast.
                pinv_X = np.linalg.pinv(X_des)  # (k+1, 60)
                B = pinv_X @ Rc                 # (k+1, Nc)
                alpha = B[0, :]                 # (Nc,)
                E = Rc - X_des @ B              # (60, Nc), column sums == 0

                s_score, ou_b = _ou_stats_matrix(E)
                sig_e = np.sqrt(np.sum(E * E, axis=0) / max(resid_window - (k + 1), 1))
                mom60 = np.where(
                    sig_e > 1e-10,
                    np.clip(alpha * math.sqrt(resid_window) / np.where(sig_e > 1e-10, sig_e, 1.0), -10.0, 10.0),
                    np.nan,
                ).astype(np.float32)

                out[f"pca_k{k}_s_score"][t, complete_idx] = s_score
                out[f"pca_k{k}_ou_b"][t, complete_idx] = ou_b
                out[f"pca_k{k}_res_rev1"][t, complete_idx] = E[-1, :].astype(np.float32)
                out[f"pca_k{k}_res_rev5"][t, complete_idx] = E[-5:, :].sum(axis=0).astype(np.float32)
                out[f"pca_k{k}_res_rev20"][t, complete_idx] = E[-20:, :].sum(axis=0).astype(np.float32)
                out[f"pca_k{k}_res_mom60"][t, complete_idx] = mom60

            # Exact masked OLS path for stocks with partial (40..59) valid returns in 60d window
            if len(partial_idx) > 0:
                for idx in partial_idx:
                    m_i = M60[:, idx]
                    y_i = R60[m_i, idx].astype(np.float64)
                    Xi = X_des[m_i, :]
                    mi = len(y_i)
                    if mi <= k + 2:
                        continue
                    coef, *_ = np.linalg.lstsq(Xi, y_i, rcond=None)
                    eps_i = y_i - Xi @ coef
                    s_val, b_val = _ou_stats_1d(eps_i)
                    sig_i = math.sqrt(float(eps_i @ eps_i) / max(mi - (k + 1), 1))
                    mom_val = (
                        float(np.clip(coef[0] * math.sqrt(mi) / sig_i, -10.0, 10.0))
                        if sig_i > 1e-10
                        else np.nan
                    )
                    # Calendar-aligned last 5 and last 20 days within the 60d window
                    eps_full = np.zeros(resid_window, dtype=np.float64)
                    eps_full[m_i] = eps_i
                    out[f"pca_k{k}_s_score"][t, idx] = s_val
                    out[f"pca_k{k}_ou_b"][t, idx] = b_val
                    out[f"pca_k{k}_res_rev1"][t, idx] = float(eps_i[-1])
                    out[f"pca_k{k}_res_rev5"][t, idx] = float(eps_full[-5:].sum())
                    out[f"pca_k{k}_res_rev20"][t, idx] = float(eps_full[-20:].sum())
                    out[f"pca_k{k}_res_mom60"][t, idx] = mom_val

    return out


def compute_pca_ou_panel(
    panel_ret: pl.DataFrame,
    ks: Sequence[int] = (5, 15),
    pca_window: int = 252,
    resid_window: int = 60,
    min_pca_days: int = 60,
    min_resid_days: int = 40,
) -> pl.DataFrame:
    """Compute strictly causal PCA/OU features aligned to `(symbol, date)` rows of `panel_ret`.

    `panel_ret` must have columns `['symbol', 'date', 'ret1']` (and optionally `quality`/filtered).
    Returns DataFrame with `['symbol', 'date', *pca_feature_names(ks)]` in the exact same row order.
    """
    dates = panel_ret["date"].unique().sort().to_list()
    syms = panel_ret["symbol"].unique().sort().to_list()
    date_to_i = {d: i for i, d in enumerate(dates)}
    sym_to_j = {s: j for j, s in enumerate(syms)}

    row_d = np.fromiter((date_to_i[d] for d in panel_ret["date"].to_list()), dtype=np.int32, count=len(panel_ret))
    row_s = np.fromiter((sym_to_j[s] for s in panel_ret["symbol"].to_list()), dtype=np.int32, count=len(panel_ret))

    R = np.full((len(dates), len(syms)), np.nan, dtype=np.float32)
    ret_vals = panel_ret["ret1"].to_numpy().astype(np.float32, copy=False)
    R[row_d, row_s] = ret_vals

    mats = compute_pca_ou_from_matrix(
        R,
        ks=ks,
        pca_window=pca_window,
        resid_window=resid_window,
        min_pca_days=min_pca_days,
        min_resid_days=min_resid_days,
    )

    cols = [
        panel_ret["symbol"],
        panel_ret["date"],
        *[pl.Series(name, mats[name][row_d, row_s], dtype=pl.Float32) for name in pca_feature_names(ks)],
    ]
    return pl.DataFrame(cols)
