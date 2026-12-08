"""Statistical inference utilities for L7 REARVIEW: HAC t-stats, stationary block bootstrap,
Romano–Wolf step-down, Deflated Sharpe Ratio, MDE80, & three-lens / ex-2015 return summaries.
"""
from __future__ import annotations

import datetime as dt
import math
from typing import Any

import numpy as np
from scipy import stats as sp_stats

from research_reframe.common.report import TRADING_DAYS_PER_YEAR_CN
from research_reframe.common.stats import newey_west_mean


def hac_mean_t(x: np.ndarray, lag: int = 10) -> dict[str, float]:
    """Newey–West HAC mean, SE, t-stat, and two-sided normal p-value."""
    arr = np.asarray(x, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 20:
        return {"n": float(n), "mean": float("nan"), "se": float("nan"), "t": float("nan"), "p": float("nan")}
    eff_lag = min(lag, max(1, n // 5))
    nw = newey_west_mean(arr, lag=eff_lag)
    mu = float(nw["mean"])
    se = float(nw["se"])
    t_stat = float(nw["t"])
    p_val = float(nw["p"]) if "p" in nw else (float(2.0 * sp_stats.norm.sf(abs(t_stat))) if np.isfinite(t_stat) else float("nan"))
    return {"n": float(n), "mean": mu, "se": se, "t": t_stat, "p": p_val}


def stationary_block_bootstrap_p(
    x: np.ndarray,
    *,
    B: int = 5000,
    mean_block: float = 20.0,
    seed: int = 2026120753,
    one_sided_positive: bool = True,
) -> float:
    """Politis & Romano (1994) stationary block bootstrap p-value for H0: E[x] <= 0 (or == 0)."""
    arr = np.asarray(x, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 20:
        return float("nan")
    obs_mean = float(np.mean(arr))
    centered = arr - obs_mean
    std_obs = float(np.std(arr, ddof=1))
    if std_obs <= 1e-12:
        return 1.0 if obs_mean <= 0 else 0.0
    obs_t = obs_mean / (std_obs / math.sqrt(n))

    rng = np.random.default_rng(seed)
    p_restart = 1.0 / max(float(mean_block), 1.0)

    # Generate stationary bootstrap indices in vectorized batches
    boot_t = np.empty(B, dtype=np.float64)
    batch = 500
    for b0 in range(0, B, batch):
        bs = min(batch, B - b0)
        idx = np.empty((bs, n), dtype=np.int32)
        idx[:, 0] = rng.integers(0, n, size=bs)
        restarts = rng.random((bs, n - 1)) < p_restart
        jumps = rng.integers(0, n, size=(bs, n - 1))
        for j in range(1, n):
            idx[:, j] = np.where(restarts[:, j - 1], jumps[:, j - 1], (idx[:, j - 1] + 1) % n)
        samples = centered[idx]
        m_b = samples.mean(axis=1)
        s_b = samples.std(axis=1, ddof=1)
        boot_t[b0 : b0 + bs] = np.where(s_b > 1e-12, m_b / (s_b / math.sqrt(n)), 0.0)

    if one_sided_positive:
        return float((1 + np.sum(boot_t >= obs_t)) / (B + 1))
    return float((1 + np.sum(np.abs(boot_t) >= abs(obs_t))) / (B + 1))


def romano_wolf_stepdown_stationary(
    X: np.ndarray,
    *,
    B: int = 5000,
    mean_block: float = 20.0,
    seed: int = 2026120753,
    one_sided_positive: bool = True,
) -> np.ndarray:
    """Studentized Romano–Wolf (2005) step-down FWER-adjusted p-values across `K` daily excess series.

    Parameters
    ----------
    X : (T, K) float64
        Matrix of daily excess return series across `K` evaluated specifications.
    """
    X = np.asarray(X, dtype=np.float64)
    T, K = X.shape
    if T < 20 or K == 0:
        return np.full(K, np.nan)
    X_clean = np.where(np.isfinite(X), X, 0.0)
    means = X_clean.mean(axis=0)
    stds = X_clean.std(axis=0, ddof=1)
    obs_t = np.where(stds > 1e-12, means / (stds / math.sqrt(T)), 0.0)
    centered = X_clean - means[None, :]

    rng = np.random.default_rng(seed)
    p_restart = 1.0 / max(float(mean_block), 1.0)
    boot_t = np.empty((B, K), dtype=np.float64)

    for b in range(B):
        idx = np.empty(T, dtype=np.int32)
        idx[0] = rng.integers(0, T)
        r_flags = rng.random(T - 1) < p_restart
        jumps = rng.integers(0, T, size=T - 1)
        for j in range(1, T):
            idx[j] = jumps[j - 1] if r_flags[j - 1] else (idx[j - 1] + 1) % T
        samp = centered[idx]
        mb = samp.mean(axis=0)
        sb = samp.std(axis=0, ddof=1)
        boot_t[b] = np.where(sb > 1e-12, mb / (sb / math.sqrt(T)), 0.0)

    if one_sided_positive:
        stat_obs = obs_t
        stat_boot = boot_t
    else:
        stat_obs = np.abs(obs_t)
        stat_boot = np.abs(boot_t)

    order = np.argsort(-stat_obs)
    p_adj = np.ones(K, dtype=np.float64)
    prev_p = 0.0
    for pos in range(K):
        rem = order[pos:]
        max_b = stat_boot[:, rem].max(axis=1)
        raw_p = float((1 + np.sum(max_b >= stat_obs[order[pos]])) / (B + 1))
        prev_p = max(prev_p, raw_p)
        p_adj[order[pos]] = min(1.0, prev_p)
    return p_adj


def deflated_sharpe_ratio(
    x: np.ndarray,
    n_trials: int,
    *,
    ann_factor: float = TRADING_DAYS_PER_YEAR_CN,
) -> dict[str, float]:
    """Bailey & López de Prado (2014) Deflated Sharpe Ratio (DSR) & excess SR* threshold.

    Uses daily excess returns `x`, sample skewness `gamma3`, excess kurtosis `gamma4`,
    and effective trial count `n_trials`. Returns both `sr_ann`, `sr0_ann` (expected max null SR),
    `dsr_z` (test statistic, > 0 iff `sr_ann > sr0_ann`), and `dsr_prob` (`Phi(dsr_z)`).
    """
    arr = np.asarray(x, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 30:
        return {"sr_ann": float("nan"), "sr0_ann": float("nan"), "dsr_z": float("nan"), "dsr_prob": float("nan")}
    sd = float(np.std(arr, ddof=1))
    if sd <= 1e-12:
        return {"sr_ann": 0.0, "sr0_ann": float("nan"), "dsr_z": -99.0, "dsr_prob": 0.0}
    sr_daily = float(np.mean(arr)) / sd
    sr_ann = sr_daily * math.sqrt(ann_factor)

    skew = float(sp_stats.skew(arr, bias=False))
    kurt_raw = float(sp_stats.kurtosis(arr, fisher=False, bias=False))  # Pearson kurtosis (Normal = 3)

    # Expected maximum daily SR across `M = n_trials` independent standard-normal trials
    # Under H0: SR_daily ~ N(0, 1/(n-1)) approximately
    M = max(int(n_trials), 1)
    euler_gamma = 0.5772156649015329
    if M == 1:
        z_max = 0.0
    else:
        z1 = float(sp_stats.norm.ppf(1.0 - 1.0 / M))
        z2 = float(sp_stats.norm.ppf(1.0 - 1.0 / (M * math.e)))
        z_max = (1.0 - euler_gamma) * z1 + euler_gamma * z2
    sr0_daily = z_max / math.sqrt(max(n - 1, 1))
    sr0_ann = sr0_daily * math.sqrt(ann_factor)

    # Standard error of SR_daily accounting for non-normality (Lo 2002 / Bailey-LdP 2014)
    denom_var = 1.0 - skew * sr_daily + ((kurt_raw - 1.0) / 4.0) * (sr_daily ** 2)
    denom_var = max(denom_var, 1e-6)
    dsr_z = ((sr_daily - sr0_daily) * math.sqrt(max(n - 1, 1))) / math.sqrt(denom_var)
    dsr_prob = float(sp_stats.norm.cdf(dsr_z))
    return {
        "n_trials": int(M),
        "sr_ann": float(sr_ann),
        "sr0_ann": float(sr0_ann),
        "dsr_z": float(dsr_z),
        "dsr_prob": float(dsr_prob),
        "skew": float(skew),
        "kurtosis_pearson": float(kurt_raw),
    }


def compute_mde80_from_null_series(x_null: np.ndarray, *, lag: int = 10, alpha: float = 0.05, power: float = 0.80) -> dict[str, float]:
    """Compute pre-declared MDE80 (daily bp, annualized %, and minimum detectable IR) from null excess series."""
    arr = np.asarray(x_null, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 30:
        return {"n": float(n), "mde80_daily_bp": float("nan"), "mde80_ann_pct": float("nan"), "mde80_ir": float("nan")}
    nw = newey_west_mean(arr, lag=min(lag, max(1, n // 5)))
    se_hac = float(nw["se"])
    sd_daily = float(np.std(arr, ddof=1))
    z_a = float(sp_stats.norm.ppf(1.0 - alpha / 2.0))
    z_b = float(sp_stats.norm.ppf(power))
    mde_daily = (z_a + z_b) * se_hac
    mde_ann = mde_daily * TRADING_DAYS_PER_YEAR_CN
    # Minimum detectable annualized IR = MDE_daily / sd_daily * sqrt(242)
    mde_ir = (mde_daily / max(sd_daily, 1e-12)) * math.sqrt(TRADING_DAYS_PER_YEAR_CN)
    lrv_ratio = (se_hac * math.sqrt(n) / max(sd_daily, 1e-12)) ** 2
    return {
        "n_days": int(n),
        "n_years": round(n / TRADING_DAYS_PER_YEAR_CN, 3),
        "sd_daily_bp": round(sd_daily * 1e4, 2),
        "se_hac_daily_bp": round(se_hac * 1e4, 2),
        "hac_lrv_inflation": round(float(lrv_ratio), 3),
        "mde80_daily_bp": round(mde_daily * 1e4, 2),
        "mde80_ann_pct": round(mde_ann * 100.0, 2),
        "mde80_ir": round(float(mde_ir), 3),
    }


def summarize_return_curve(
    dates: list[dt.date],
    daily_ret: np.ndarray,
    bench_ret: np.ndarray | None = None,
    *,
    lag: int = 10,
) -> dict[str, Any]:
    """Compute geometric log-growth, MDD, Calmar, Sharpe, and (if bench_ret given) excess metrics."""
    r = np.asarray(daily_ret, dtype=np.float64)
    n = len(r)
    if n == 0:
        return {"n_days": 0}
    log_r = np.log1p(np.clip(r, -0.999999, None))
    log_g = float(np.mean(log_r) * TRADING_DAYS_PER_YEAR_CN)
    cum = np.exp(np.cumsum(log_r))
    peak = np.maximum.accumulate(np.concatenate([[1.0], cum]))[1:]
    dd = cum / peak - 1.0
    mdd = float(np.min(dd))
    calmar = float((math.exp(log_g) - 1.0) / abs(mdd)) if mdd < -1e-9 else float("nan")
    sd = float(np.std(r, ddof=1)) if n > 1 else 0.0
    sharpe = float(np.mean(r) / sd * math.sqrt(TRADING_DAYS_PER_YEAR_CN)) if sd > 1e-12 else 0.0
    out: dict[str, Any] = {
        "n_days": int(n),
        "log_growth_pct": round(log_g * 100.0, 2),
        "arith_ann_pct": round(float(np.mean(r) * TRADING_DAYS_PER_YEAR_CN * 100.0), 2),
        "mdd_pct": round(mdd * 100.0, 2),
        "calmar": round(calmar, 3) if np.isfinite(calmar) else None,
        "sharpe": round(sharpe, 3),
    }
    if bench_ret is not None:
        b = np.asarray(bench_ret, dtype=np.float64)
        ex = r - b
        ex_log = np.log1p(np.clip(r, -0.999999, None)) - np.log1p(np.clip(b, -0.999999, None))
        h = hac_mean_t(ex, lag=lag)
        ex_sd = float(np.std(ex, ddof=1)) if n > 1 else 0.0
        ir = float(np.mean(ex) / ex_sd * math.sqrt(TRADING_DAYS_PER_YEAR_CN)) if ex_sd > 1e-12 else 0.0
        out.update({
            "excess_arith_bp_d": round(float(np.mean(ex) * 1e4), 2),
            "excess_arith_ann_pct": round(float(np.mean(ex) * TRADING_DAYS_PER_YEAR_CN * 100.0), 2),
            "excess_log_ann_pct": round(float(np.mean(ex_log) * TRADING_DAYS_PER_YEAR_CN * 100.0), 2),
            "excess_ir": round(ir, 3),
            "excess_hac_t": round(float(h["t"]), 3) if np.isfinite(h["t"]) else None,
            "excess_hac_p": round(float(h["p"]), 4) if np.isfinite(h["p"]) else None,
        })
    return out


def summarize_by_lenses(
    dates: list[dt.date],
    daily_ret: np.ndarray,
    bench_ret: np.ndarray | None = None,
    *,
    span: str = "discovery",
    lag: int = 10,
) -> dict[str, Any]:
    """Summarize daily returns over Full, ex-2015 (discovery) / ex-2024-09..11 (replication), and per-year."""
    d_arr = np.array(dates)
    out: dict[str, Any] = {}
    out["full"] = summarize_return_curve(dates, daily_ret, bench_ret, lag=lag)

    if span == "discovery":
        m_ex15 = np.array([d.year != 2015 for d in dates], dtype=bool)
        out["ex_2015"] = summarize_return_curve(
            d_arr[m_ex15].tolist(), daily_ret[m_ex15],
            bench_ret[m_ex15] if bench_ret is not None else None, lag=lag,
        )
    else:
        m_exep = np.array([not (d.year == 2024 and d.month in (9, 10, 11)) for d in dates], dtype=bool)
        out["ex_2024_09_11"] = summarize_return_curve(
            d_arr[m_exep].tolist(), daily_ret[m_exep],
            bench_ret[m_exep] if bench_ret is not None else None, lag=lag,
        )

    per_yr: dict[str, Any] = {}
    years = sorted({d.year for d in dates})
    for yr in years:
        m = np.array([d.year == yr for d in dates], dtype=bool)
        if m.sum() >= 10:
            per_yr[str(yr)] = summarize_return_curve(
                d_arr[m].tolist(), daily_ret[m],
                bench_ret[m] if bench_ret is not None else None, lag=min(lag, 6),
            )
    out["per_year"] = per_yr
    return out
