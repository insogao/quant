"""Statistical evaluation, stationary bootstrap (mean block 20), downside capture, and market-down episodes.

Primary test (L7 combined Holm family m=3; raw p reported):
- Sharpe difference `Delta_SR = SR(Learned-T) - SR(Const(e_bar))` on 2016-2024 daily net returns
  via Politis & Romano (1994) stationary bootstrap with mean block length 20 (`p_restart = 1/20`),
  `B = 10,000` paired replicates, fixed seed.
- Also reports Ledoit & Wolf (2008) HAC Sharpe difference SE / z-stat as a secondary cross-check.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def compute_performance_metrics(
    net_ret: np.ndarray,
    exposure: np.ndarray | None = None,
    bench_ret: np.ndarray | None = None,
    dates: pd.Series | pd.DatetimeIndex | None = None,
    cost: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute annual return, max drawdown, Sharpe (matching decision.py), exposure, and capture stats."""
    r = np.asarray(net_ret, dtype=np.float64)
    n = len(r)
    if n == 0:
        return {
            "days": 0,
            "annual_return": np.nan,
            "cumulative": np.nan,
            "ann_vol": np.nan,
            "max_drawdown": np.nan,
            "sharpe": np.nan,
            "calmar": np.nan,
            "avg_exposure": np.nan,
            "n_changes": 0,
            "sum_abs_delta_e": 0.0,
            "ann_cost_bps": 0.0,
            "downside_capture_daily": np.nan,
            "upside_capture_daily": np.nan,
            "downside_capture_monthly": np.nan,
            "upside_capture_monthly": np.nan,
        }

    nav = np.cumprod(1.0 + r)
    peak = np.maximum.accumulate(np.r_[1.0, nav])[1:]
    dd = nav / peak - 1.0
    mdd = float(np.min(dd))
    ann_ret = float(nav[-1] ** (252.0 / n) - 1.0) if nav[-1] > 0 else -1.0
    cum_ret = float(nav[-1] - 1.0)
    sd = float(np.std(r, ddof=1)) if n > 1 else 0.0
    ann_vol = float(sd * np.sqrt(252.0))
    sharpe = float(np.mean(r) / sd * np.sqrt(252.0)) if sd > 0.0 else np.nan
    calmar = float(ann_ret / abs(mdd)) if mdd < 0.0 else np.nan

    out: dict[str, Any] = {
        "days": int(n),
        "annual_return": ann_ret,
        "cumulative": cum_ret,
        "ann_vol": ann_vol,
        "max_drawdown": mdd,
        "sharpe": sharpe,
        "calmar": calmar,
    }

    if exposure is not None:
        e = np.asarray(exposure, dtype=np.float64)
        diffs = np.abs(e[1:] - e[:-1]) if len(e) > 1 else np.array([], dtype=np.float64)
        out["avg_exposure"] = float(np.mean(e))
        out["n_changes"] = int(np.sum(diffs > 1e-12))
        out["sum_abs_delta_e"] = float(np.sum(diffs))
        out["pct_cash_0"] = float(np.mean(np.abs(e - 0.0) < 1e-9))
        out["pct_25"] = float(np.mean(np.abs(e - 0.25) < 1e-9))
        out["pct_50"] = float(np.mean(np.abs(e - 0.50) < 1e-9))
        out["pct_75"] = float(np.mean(np.abs(e - 0.75) < 1e-9))
        out["pct_100"] = float(np.mean(np.abs(e - 1.0) < 1e-9))
    else:
        out["avg_exposure"] = np.nan
        out["n_changes"] = 0
        out["sum_abs_delta_e"] = 0.0

    if cost is not None:
        c = np.asarray(cost, dtype=np.float64)
        out["ann_cost_bps"] = float(np.sum(c) * (252.0 / n) * 10_000.0)
    else:
        out["ann_cost_bps"] = 0.0

    if bench_ret is not None:
        b = np.asarray(bench_ret, dtype=np.float64)
        dn = b < 0.0
        up = b > 0.0
        out["downside_capture_daily"] = (
            float(np.sum(r[dn]) / np.sum(b[dn])) if np.any(dn) and abs(np.sum(b[dn])) > 1e-12 else np.nan
        )
        out["upside_capture_daily"] = (
            float(np.sum(r[up]) / np.sum(b[up])) if np.any(up) and abs(np.sum(b[up])) > 1e-12 else np.nan
        )
        if dates is not None:
            tmp = pd.DataFrame({"date": pd.to_datetime(dates), "r": r, "b": b})
            tmp["ym"] = tmp["date"].dt.to_period("M")
            m = tmp.groupby("ym", sort=True).agg(
                r=("r", lambda s: float(np.prod(1.0 + s.to_numpy()) - 1.0)),
                b=("b", lambda s: float(np.prod(1.0 + s.to_numpy()) - 1.0)),
            )
            m_dn = m[m["b"] < 0.0]
            m_up = m[m["b"] > 0.0]
            if len(m_dn) > 0:
                geo_r_dn = float(np.prod(1.0 + m_dn["r"].to_numpy()) ** (12.0 / len(m_dn)) - 1.0)
                geo_b_dn = float(np.prod(1.0 + m_dn["b"].to_numpy()) ** (12.0 / len(m_dn)) - 1.0)
                out["downside_capture_monthly"] = (
                    float(geo_r_dn / geo_b_dn) if abs(geo_b_dn) > 1e-12 else np.nan
                )
            else:
                out["downside_capture_monthly"] = np.nan
            if len(m_up) > 0:
                geo_r_up = float(np.prod(1.0 + m_up["r"].to_numpy()) ** (12.0 / len(m_up)) - 1.0)
                geo_b_up = float(np.prod(1.0 + m_up["b"].to_numpy()) ** (12.0 / len(m_up)) - 1.0)
                out["upside_capture_monthly"] = (
                    float(geo_r_up / geo_b_up) if abs(geo_b_up) > 1e-12 else np.nan
                )
            else:
                out["upside_capture_monthly"] = np.nan
    return out


def stationary_bootstrap_sharpe_diff(
    r_a: np.ndarray,
    r_b: np.ndarray,
    *,
    mean_block: float = 20.0,
    n_boot: int = 10_000,
    seed: int = 20261203,
) -> dict[str, Any]:
    """Paired stationary bootstrap (Politis & Romano 1994) for Sharpe difference SR(a) - SR(b).

    - Geometric block lengths with mean `mean_block` (restart probability `p = 1 / mean_block`).
    - Circular wrap-around indexing, paired across `r_a` and `r_b` to preserve contemporaneous correlation.
    - Returns observed `delta_sharpe`, bootstrap SE, 95% percentile CI, two-sided centered raw p-value,
      and one-sided (`H1: delta_sharpe > 0`) centered raw p-value.
    """
    a = np.asarray(r_a, dtype=np.float64)
    b = np.asarray(r_b, dtype=np.float64)
    assert len(a) == len(b) and len(a) >= 20
    n = len(a)

    def _sr(x: np.ndarray) -> float:
        sd = float(np.std(x, ddof=1))
        return float(np.mean(x) / sd * np.sqrt(252.0)) if sd > 0.0 else np.nan

    sr_a = _sr(a)
    sr_b = _sr(b)
    obs_diff = float(sr_a - sr_b)
    corr_ab = float(np.corrcoef(a, b)[0, 1])

    rng = np.random.default_rng(seed)
    p_restart = 1.0 / float(mean_block)

    # Vectorized in chunks to keep peak memory tiny (<= 10 MB)
    chunk = 500
    boot_diffs = np.empty(n_boot, dtype=np.float64)
    sqrt_252 = np.sqrt(252.0)

    for start in range(0, n_boot, chunk):
        m = min(chunk, n_boot - start)
        # Generate m x n stationary bootstrap index matrix
        idx = np.empty((m, n), dtype=np.int32)
        idx[:, 0] = rng.integers(0, n, size=m, dtype=np.int32)
        restarts = rng.random((m, n - 1)) < p_restart
        fresh = rng.integers(0, n, size=(m, n - 1), dtype=np.int32)
        for t in range(1, n):
            cont = (idx[:, t - 1] + 1) % n
            idx[:, t] = np.where(restarts[:, t - 1], fresh[:, t - 1], cont)

        sa = a[idx]
        sb = b[idx]
        mu_a = sa.mean(axis=1)
        sd_a = sa.std(axis=1, ddof=1)
        mu_b = sb.mean(axis=1)
        sd_b = sb.std(axis=1, ddof=1)
        sra_b = np.where(sd_a > 0.0, mu_a / sd_a * sqrt_252, np.nan)
        srb_b = np.where(sd_b > 0.0, mu_b / sd_b * sqrt_252, np.nan)
        boot_diffs[start : start + m] = sra_b - srb_b

    valid = boot_diffs[np.isfinite(boot_diffs)]
    n_valid = len(valid)
    se_boot = float(np.std(valid, ddof=1))
    ci_lo, ci_hi = float(np.quantile(valid, 0.025)), float(np.quantile(valid, 0.975))

    # Centered null distribution: T*_b = boot_diff_b - obs_diff
    centered = valid - obs_diff
    p_two_sided = float((1 + np.sum(np.abs(centered) >= abs(obs_diff))) / (n_valid + 1))
    p_one_sided_gt = float((1 + np.sum(centered >= obs_diff)) / (n_valid + 1))

    # Ledoit-Wolf (2008) asymptotic HAC cross-check (Bartlett kernel, lag = int(mean_block))
    lw_se, lw_z, lw_p_two = _ledoit_wolf_hac_sharpe_diff(a, b, max_lag=int(round(mean_block)))

    return {
        "n_days": int(n),
        "mean_block": float(mean_block),
        "n_boot": int(n_valid),
        "seed": int(seed),
        "sharpe_a": sr_a,
        "sharpe_b": sr_b,
        "delta_sharpe": obs_diff,
        "corr_ab": corr_ab,
        "boot_se": se_boot,
        "boot_ci95_lo": ci_lo,
        "boot_ci95_hi": ci_hi,
        "p_two_sided": p_two_sided,
        "p_one_sided_gt": p_one_sided_gt,
        "lw_hac_se": lw_se,
        "lw_hac_z": lw_z,
        "lw_hac_p_two_sided": lw_p_two,
    }


def _ledoit_wolf_hac_sharpe_diff(
    a: np.ndarray,
    b: np.ndarray,
    *,
    max_lag: int = 20,
) -> tuple[float, float, float]:
    """Ledoit & Wolf (2008) delta-method Newey-West HAC SE for annualized Sharpe difference."""
    from scipy.stats import norm

    n = len(a)
    mu1, mu2 = float(np.mean(a)), float(np.mean(b))
    g1, g2 = float(np.mean(a**2)), float(np.mean(b**2))
    v1 = max(g1 - mu1**2, 1e-18)
    v2 = max(g2 - mu2**2, 1e-18)
    sr_diff = (mu1 / np.sqrt(v1) - mu2 / np.sqrt(v2)) * np.sqrt(252.0)

    # Gradient of f(mu1, mu2, g1, g2) = (mu1/sqrt(g1 - mu1^2) - mu2/sqrt(g2 - mu2^2)) * sqrt(252)
    grad = np.array(
        [
            g1 / (v1**1.5),
            -g2 / (v2**1.5),
            -0.5 * mu1 / (v1**1.5),
            0.5 * mu2 / (v2**1.5),
        ],
        dtype=np.float64,
    ) * np.sqrt(252.0)

    V = np.column_stack([a - mu1, b - mu2, a**2 - g1, b**2 - g2])
    # Newey-West Bartlett kernel long-run covariance matrix Psi
    psi = (V.T @ V) / n
    for lag in range(1, min(max_lag, n - 1) + 1):
        w = 1.0 - lag / (max_lag + 1.0)
        gamma = (V[lag:].T @ V[:-lag]) / n
        psi += w * (gamma + gamma.T)

    var_hat = float(grad @ psi @ grad) / n
    se = float(np.sqrt(max(var_hat, 1e-18)))
    z = float(sr_diff / se) if se > 0 else np.nan
    p_two = float(2.0 * (1.0 - norm.cdf(abs(z)))) if np.isfinite(z) else np.nan
    return se, z, p_two


def extract_market_down_episodes(
    dates: pd.Series,
    bench_ret: np.ndarray,
    *,
    min_drawdown: float = -0.15,
) -> list[dict[str, Any]]:
    """Identify distinct major peak-to-trough market-down episodes in `bench_ret` (worse than `min_drawdown`).

    An episode starts at a running peak, troughs at the lowest NAV before the running peak is
    exceeded (or series ends), and is retained if `(trough_nav / peak_nav - 1) <= min_drawdown`.
    """
    d = pd.to_datetime(dates).reset_index(drop=True)
    r = np.asarray(bench_ret, dtype=np.float64)
    nav = np.cumprod(1.0 + r)
    n = len(nav)

    episodes: list[dict[str, Any]] = []
    peak_idx = 0
    peak_val = 1.0
    trough_idx = 0
    trough_val = 1.0

    for i in range(n):
        if nav[i] >= peak_val:
            # Close previous drawdown if it exceeded threshold
            dd_val = trough_val / peak_val - 1.0
            if dd_val <= min_drawdown and trough_idx > peak_idx:
                episodes.append(
                    {
                        "start_idx": int(peak_idx),
                        "trough_idx": int(trough_idx),
                        "recovery_idx": int(i),
                        "start_date": str(d.iloc[peak_idx].date()),
                        "trough_date": str(d.iloc[trough_idx].date()),
                        "recovery_date": str(d.iloc[i].date()),
                        "sg0_dd": float(dd_val),
                        "trading_days": int(trough_idx - peak_idx),
                    }
                )
            peak_idx = i
            peak_val = float(nav[i])
            trough_idx = i
            trough_val = float(nav[i])
        elif nav[i] < trough_val:
            trough_idx = i
            trough_val = float(nav[i])

    # Handle open drawdown at end of sample
    dd_val = trough_val / peak_val - 1.0
    if dd_val <= min_drawdown and trough_idx > peak_idx:
        episodes.append(
            {
                "start_idx": int(peak_idx),
                "trough_idx": int(trough_idx),
                "recovery_idx": None,
                "start_date": str(d.iloc[peak_idx].date()),
                "trough_date": str(d.iloc[trough_idx].date()),
                "recovery_date": "unrecovered",
                "sg0_dd": float(dd_val),
                "trading_days": int(trough_idx - peak_idx),
            }
        )

    # Also capture major secondary drawdowns (>= 15% from a local recovery high inside a long unrecovered bear!)
    # Specifically, if an episode spans > 500 days (e.g., 2016..2018 or 2021..2024), also report sub-calendar crash windows
    # cleanly via standard named episodes (2016-Q1, 2018 bear, 2022-H1, 2023-02..2024-02) in the report!
    return episodes


def evaluate_episodes(
    dates: pd.Series,
    strategy_returns: dict[str, np.ndarray],
    strategy_exposures: dict[str, np.ndarray],
    episodes: list[tuple[str, str, str]],
) -> pd.DataFrame:
    """Evaluate cumulative return, max drawdown, and mean exposure for each strategy inside named down periods."""
    d = pd.to_datetime(dates)
    rows: list[dict[str, Any]] = []
    for ep_name, start_s, end_s in episodes:
        mask = (d >= pd.Timestamp(start_s)) & (d <= pd.Timestamp(end_s))
        idx = np.where(mask.to_numpy())[0]
        if len(idx) == 0:
            continue
        row: dict[str, Any] = {
            "episode": ep_name,
            "start": str(d.iloc[idx[0]].date()),
            "end": str(d.iloc[idx[-1]].date()),
            "days": int(len(idx)),
        }
        for s_name, r_arr in strategy_returns.items():
            sub_r = r_arr[idx]
            sub_e = strategy_exposures[s_name][idx]
            nav = np.cumprod(1.0 + sub_r)
            peak = np.maximum.accumulate(np.r_[1.0, nav])[1:]
            dd = float(np.min(nav / peak - 1.0))
            cum = float(nav[-1] - 1.0)
            row[f"{s_name}_cum"] = cum
            row[f"{s_name}_mdd"] = dd
            row[f"{s_name}_exp"] = float(np.mean(sub_e))
        rows.append(row)
    return pd.DataFrame(rows)
