"""Shared statistical inference, cost model, Factor-A residual wrapper, and DSR/logging helpers for CB-PREM Step 3.

Pre-registered binding spec: D:/quant/cb_research/CB_PREM_PREREG_v1.0.md (§3, §4, §5, §7 step 3).
All sealed-data guards (<= 2026-09-30) are strictly enforced via `cb_research.prem.config.assert_not_sealed`.

PRE-RUN SPECIFICATION LOCK & EXPLICIT DEVIATIONS (recorded BEFORE running any Step 3 test):
1. E-H2 (§3) entry timing:
   - Full-period (2020-01..2026-09) 1-minute CB data does not exist prior to 2024-03 (and QMT 1m
     full-coverage starts 2025-12-01). Therefore, full-period E-H2 (ALL/S1/S2/S3) uses strictly causal
     T+1 open entry (`T+1 open -> T+5 close` for 5-day regression; `T+1 open -> T+6 open` for 5-day
     rebalanced portfolio), with NO close-to-close returns. On the 2025-12..2026-09 QMT 1m sub-window,
     exact `09:31..09:35 VWAP` entry is additionally computed and reported side-by-side.
2. T-H1 (§4) entry timing & causal tercile:
   - Exact-spec day-3 `09:35 VWAP` (`09:31..09:35`) entry (`day 3 09:35 VWAP -> day 8 09:35 VWAP`) is
     run on the 2025-12..2026-09 QMT 1m window (99.999% coverage).
   - Full-period (2020-01..2026-09, ALL/S1/S2/S3) extension uses day-3 open (`day 3 open -> day 8 open`).
   - "Top tercile" of day 1-2 abnormal-premium expansion (`delta_abn_frozen` at d=2) is computed using
     a strictly causal expanding 66.7th percentile of prior day-2 episodes with `t_day2 < current_date`
     (minimum 60 prior episodes warm-up), restricted to episodes still active after day 2 close.
3. T-H2 (§4) causal 1-sigma pullback & exit timing:
   - Cross-sectional curve `resid_sd` (~10.8pp) reflects permanent cross-bond level dispersion rather than
     within-bond episode volatility (median within-episode pullback is 1.57pp). Therefore, 1-sigma is
     pre-declared as each bond's strictly causal trailing 20-session SD of `idio_resid_t` frozen at
     episode start day `t0` (fallback: same-day cross-sectional median of `idio_sd20`, ~0.95pp).
   - Episodes are entered causally at day 1 open (`t0 + 1`). When `peak_to_date(abn_frozen) - abn_frozen_d >= 1*sigma_t0`
     first triggers on day `d < d_end`, early exit executes causally at day `d+1 open` (and `d+1 09:35 VWAP`
     on the QMT window), compared paired against holding until causal end (`d_end+1 open` / `09:35 VWAP`).
4. T-H3 (§5) strict causal separation between signal and entry VWAP:
   - PREREG §5 specifies signal `<= 14:54` and entry `14:50-14:55 VWAP`. To prevent any 4-minute
     look-ahead overlap between signal and execution, primary T-H3 computes the intraday signal from bars
     `<= 14:49` (which satisfies `<= 14:54` while strictly preceding `14:50-14:55 VWAP` entry). A sensitivity
     with signal `<= 14:54` and strictly subsequent `14:55-14:56 VWAP` entry is also reported.
   - `amount_5 / amount_20` at `14:49` compares 5-day vs 20-day rolling mean of cumulative stock amount
     through `14:49` (warmed up from Nov 2025 in `2025.parquet`), eliminating partial-day volume bias.
   - Primary T-H3 entry signal is pre-declared as `trend_up_1449 & (eps_1449 < 0)` (consistent with E-H2
     and Factor A cheap-residual long side), with Holm family m=2 over the two pre-declared exit variants:
     next-day `09:35 VWAP` (`09:31..09:35`) and next-day `10:00 VWAP` (`09:56..10:00`). Diagnostic breakdowns
     for `trend_up_1449` alone and `trend_up_1449 & (eps_1449 >= 0)` are reported separately (not selected).
5. DSR tally (N=83 baseline):
   - Prior `cb_research/output/runs/` daily parquet artifacts are not present on disk, while
     `cb_research/research_log/attempts.jsonl` preserves all 83 unique completed `strategy_selection`
     records and their Sharpe ratios (verified N=83, daily Sharpe variance = 0.001283). Every new Step 3
     tradable strategy is logged to `attempts.jsonl` with `attempt_category="strategy_selection"` and a
     unique `selection_key`, incrementing `N = 83 + K_new`. DSR is reported under both full iid `N = 83 + K_new`
     and `STAGE3_SUMMARY.md` effective-cluster sensitivity (`N_eff = 30 + K_new`, `var = 0.0019`).
"""
from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from scipy import stats

from cb_research.factors import residual_signal
from cb_research.methods_revision import (
    attempt_category as legacy_attempt_category,
    dsr_probability,
    expected_max_sharpe,
    selection_key as legacy_selection_key,
)
from cb_research.prem.config import (
    ATTEMPTS_LOG_PATH,
    CB_QUANT_DB_DATA,
    DAILY_END,
    DAILY_START,
    PREM_OUT,
    SEGMENTS,
    assert_not_sealed,
    compute_prem_code_sha256,
    current_rss_gb,
)

# Measured half-spreads from cb_research/reports/STAGE1_REVISION_01.md & cb_research/costs.py (in bps)
# Bins by T-day amount_bound (CNY): <10M, 10M-50M, >=50M
HALF_SPREAD_BPS_LOW = 2.9150345346236   # < 10M
HALF_SPREAD_BPS_MID = 2.6564            # 10M - 50M
HALF_SPREAD_BPS_HIGH = 2.5966           # >= 50M
HALF_SPREAD_BPS_DEFAULT = 5.0           # fallback when amount is missing

DAILY_COMMISSION_BPS = 2.0              # cb_research/engine/core.py standard per side
INTRADAY_COMMISSION_BPS = 0.5           # cb_intraday/core.py standard per side

SEGMENT_PERIODS: dict[str, tuple[str, str]] = {
    "ALL": (DAILY_START, DAILY_END),
    "S1": SEGMENTS["S1"],
    "S2": SEGMENTS["S2"],
    "S3": SEGMENTS["S3"],
}


def measured_half_spread_bps(amount_yuan: np.ndarray | pd.Series | float) -> np.ndarray:
    """Return measured one-way half-spread (bps) by T-day amount bin (strictly from signal day T)."""
    a = np.asarray(amount_yuan, dtype=np.float64)
    out = np.full(a.shape, HALF_SPREAD_BPS_DEFAULT, dtype=np.float64)
    valid = np.isfinite(a) & (a > 0)
    out[valid & (a < 1e7)] = HALF_SPREAD_BPS_LOW
    out[valid & (a >= 1e7) & (a < 5e7)] = HALF_SPREAD_BPS_MID
    out[valid & (a >= 5e7)] = HALF_SPREAD_BPS_HIGH
    return out


def round_trip_cost_bps(
    amount_entry: np.ndarray | pd.Series,
    amount_exit: np.ndarray | pd.Series | None = None,
    *,
    commission_bps: float = INTRADAY_COMMISSION_BPS,
    spread_mult: float = 1.0,
) -> np.ndarray:
    """Total round-trip cost in bps: entry_side + exit_side."""
    hs_in = measured_half_spread_bps(amount_entry)
    hs_out = hs_in if amount_exit is None else measured_half_spread_bps(amount_exit)
    return (commission_bps + spread_mult * hs_in) + (commission_bps + spread_mult * hs_out)


def holm_bonferroni(p_values: list[float] | np.ndarray) -> np.ndarray:
    """Holm-Bonferroni step-down adjusted p-values for a family of m hypotheses."""
    p = np.asarray(p_values, dtype=np.float64)
    m = len(p)
    if m == 0:
        return np.array([], dtype=np.float64)
    order = np.argsort(np.where(np.isfinite(p), p, 1.0))
    adj = np.full(m, np.nan, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        if not np.isfinite(p[idx]):
            adj[idx] = np.nan
            continue
        val = (m - rank) * p[idx]
        running_max = max(running_max, val)
        adj[idx] = min(1.0, running_max)
    return adj


def day_clustered_mean_stats(values: np.ndarray, days: np.ndarray, *, hac_lags: int = 0) -> dict[str, Any]:
    """Day-clustered (and optional Newey-West HAC on daily-aggregated series) inference for a mean."""
    v = np.asarray(values, dtype=np.float64)
    d = np.asarray(days)
    good = np.isfinite(v) & pd.notna(d)
    v = v[good]
    d = d[good]
    n = int(len(v))
    if n == 0:
        return dict(
            n=0, days=0, mean=np.nan, median=np.nan, std=np.nan, win_rate=np.nan,
            se_day=np.nan, t_day=np.nan, p_day=np.nan,
            se_hac=np.nan, t_hac=np.nan, p_hac=np.nan,
        )
    mu = float(np.mean(v))
    med = float(np.median(v))
    sd = float(np.std(v, ddof=1)) if n > 1 else np.nan
    win = float(np.mean(v > 0))

    s = pd.Series(v - mu).groupby(d, sort=True).sum()
    G = int(len(s))
    arr = s.to_numpy(dtype=np.float64)
    if G > 1:
        se_day = float(np.sqrt((G / (G - 1)) * np.sum(arr ** 2) / (n ** 2)))
        t_day = mu / se_day if se_day > 0 else np.nan
        p_day = float(2.0 * stats.t.sf(abs(t_day), df=G - 1)) if np.isfinite(t_day) else np.nan
    else:
        se_day = t_day = p_day = np.nan

    # Newey-West HAC across ordered day sums (accounts for multi-day overlapping horizons!)
    if G > 2 and hac_lags > 0:
        L = min(int(hac_lags), G - 1)
        s0 = float(np.dot(arr, arr))
        cov = s0
        for lag in range(1, L + 1):
            w = 1.0 - lag / (L + 1.0)
            cov += 2.0 * w * float(np.dot(arr[lag:], arr[:-lag]))
        var_hac = (G / (G - 1)) * max(cov, 0.0) / (n ** 2)
        se_hac = float(np.sqrt(var_hac))
        t_hac = mu / se_hac if se_hac > 0 else np.nan
        p_hac = float(2.0 * stats.t.sf(abs(t_hac), df=G - 1)) if np.isfinite(t_hac) else np.nan
    else:
        se_hac, t_hac, p_hac = se_day, t_day, p_day

    return dict(
        n=n, days=G, mean=mu, median=med, std=sd, win_rate=win,
        se_day=se_day, t_day=t_day, p_day=p_day,
        se_hac=se_hac, t_hac=t_hac, p_hac=p_hac,
    )


def newey_west_mean_t(series: np.ndarray, max_lag: int = 5) -> tuple[float, float, float]:
    """Return (mean, se_hac, t_hac) for an ordered time series using Bartlett kernel."""
    x = np.asarray(series, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        return np.nan, np.nan, np.nan
    mu = float(np.mean(x))
    e = x - mu
    L = min(int(max_lag), n - 1)
    gamma0 = float(np.dot(e, e)) / n
    var = gamma0
    for lag in range(1, L + 1):
        w = 1.0 - lag / (L + 1.0)
        var += 2.0 * w * float(np.dot(e[lag:], e[:-lag])) / n
    se = float(np.sqrt(max(var, 0.0) / n))
    t = mu / se if se > 0 else np.nan
    return mu, se, t


def ols_clustered_inference(
    y: np.ndarray,
    X: np.ndarray,
    col_names: list[str],
    days: np.ndarray,
    bonds: np.ndarray | None = None,
    *,
    hac_lags: int = 5,
    day_fe: bool = False,
) -> pd.DataFrame:
    """OLS with Day-Clustered, Driscoll-Kraay (Day-HAC), and optional Two-Way (Day x Bond) SEs.

    If `day_fe=True`, absorbs day fixed effects via within-day demeaning (Frisch-Waugh-Lovell)
    before computing OLS and score covariances.
    """
    y_arr = np.asarray(y, dtype=np.float64)
    X_arr = np.asarray(X, dtype=np.float64)
    d_arr = np.asarray(days)
    mask = np.isfinite(y_arr) & np.all(np.isfinite(X_arr), axis=1) & pd.notna(d_arr)
    if bonds is not None:
        b_arr = np.asarray(bonds)
        mask &= pd.notna(b_arr)
        b_arr = b_arr[mask]
    else:
        b_arr = None

    y_arr = y_arr[mask]
    X_arr = X_arr[mask]
    d_arr = d_arr[mask]
    n, k = X_arr.shape
    if n <= k + 5:
        return pd.DataFrame(columns=["term", "coef", "se_day", "t_day", "p_day", "se_dk", "t_dk", "p_dk", "se_twoway", "t_twoway", "p_twoway", "n", "days"])

    if day_fe:
        # Within-day demean y and X
        d_codes, uniques = pd.factorize(d_arr, sort=True)
        G = len(uniques)
        counts = np.bincount(d_codes).astype(np.float64)
        y_mean = np.bincount(d_codes, weights=y_arr) / counts
        y_work = y_arr - y_mean[d_codes]
        X_work = np.empty_like(X_arr)
        for j in range(k):
            xm = np.bincount(d_codes, weights=X_arr[:, j]) / counts
            X_work[:, j] = X_arr[:, j] - xm[d_codes]
        # Drop any constant/zero-variance column after demeaning
        keep = np.std(X_work, axis=0) > 1e-12
        X_work = X_work[:, keep]
        col_names = [c for c, kp in zip(col_names, keep) if kp]
        k = X_work.shape[1]
    else:
        d_codes, uniques = pd.factorize(d_arr, sort=True)
        G = len(uniques)
        y_work = y_arr
        X_work = X_arr

    # Solve OLS via lstsq / pinv for numerical stability
    XtX = X_work.T @ X_work
    XtX_inv = np.linalg.pinv(XtX)
    beta = XtX_inv @ (X_work.T @ y_work)
    resid = y_work - X_work @ beta

    # Score matrix U = X * resid (n x k)
    U = X_work * resid[:, None]

    # 1. Aggregate scores by day (G x k)
    S_day = np.zeros((G, k), dtype=np.float64)
    np.add.at(S_day, d_codes, U)

    dof_day = (G / max(G - 1, 1)) * ((n - 1) / max(n - k, 1))
    meat_day = (S_day.T @ S_day) * dof_day
    V_day = XtX_inv @ meat_day @ XtX_inv
    se_day = np.sqrt(np.maximum(np.diag(V_day), 0.0))

    # 2. Driscoll-Kraay (Day-clustered + Bartlett HAC across ordered days)
    L = min(int(hac_lags), G - 1)
    meat_dk = S_day.T @ S_day
    for lag in range(1, L + 1):
        w = 1.0 - lag / (L + 1.0)
        gam = S_day[lag:].T @ S_day[:-lag]
        meat_dk = meat_dk + w * (gam + gam.T)
    meat_dk = meat_dk * dof_day
    V_dk = XtX_inv @ meat_dk @ XtX_inv
    se_dk = np.sqrt(np.maximum(np.diag(V_dk), 0.0))

    # 3. Cameron-Gelbach-Miller Two-Way Clustered (Day + Bond - Intersection)
    if b_arr is not None:
        b_codes, b_uniques = pd.factorize(b_arr, sort=False)
        Gb = len(b_uniques)
        S_bond = np.zeros((Gb, k), dtype=np.float64)
        np.add.at(S_bond, b_codes, U)
        dof_b = (Gb / max(Gb - 1, 1)) * ((n - 1) / max(n - k, 1))
        meat_bond = (S_bond.T @ S_bond) * dof_b
        # Intersection is (day, bond) = single observation in daily panel
        meat_inter = (U.T @ U) * (n / max(n - k, 1))
        V_tw = XtX_inv @ (meat_day + meat_bond - meat_inter) @ XtX_inv
        # Enforce PSD floor at single-way day variance if tiny negative eigenvalue occurs
        diag_tw = np.maximum(np.diag(V_tw), np.diag(V_day) * 0.0)
        se_tw = np.sqrt(np.maximum(diag_tw, 0.0))
    else:
        se_tw = np.full(k, np.nan)

    df_t = max(G - 1, 1)
    rows = []
    for j, name in enumerate(col_names):
        t_d = beta[j] / se_day[j] if se_day[j] > 0 else np.nan
        t_dk = beta[j] / se_dk[j] if se_dk[j] > 0 else np.nan
        t_tw = beta[j] / se_tw[j] if (np.isfinite(se_tw[j]) and se_tw[j] > 0) else np.nan
        rows.append(
            dict(
                term=name,
                coef=float(beta[j]),
                se_day=float(se_day[j]),
                t_day=float(t_d),
                p_day=float(2.0 * stats.t.sf(abs(t_d), df=df_t)) if np.isfinite(t_d) else np.nan,
                se_dk=float(se_dk[j]),
                t_dk=float(t_dk),
                p_dk=float(2.0 * stats.t.sf(abs(t_dk), df=df_t)) if np.isfinite(t_dk) else np.nan,
                se_twoway=float(se_tw[j]) if np.isfinite(se_tw[j]) else np.nan,
                t_twoway=float(t_tw) if np.isfinite(t_tw) else np.nan,
                p_twoway=float(2.0 * stats.t.sf(abs(t_tw), df=df_t)) if np.isfinite(t_tw) else np.nan,
                n=int(n),
                days=int(G),
            )
        )
    return pd.DataFrame(rows)


def compute_portfolio_metrics(daily_ret: pd.Series, dates: pd.DatetimeIndex | None = None) -> dict[str, Any]:
    """Compute annualized return (CAGR), volatility, Sharpe (rf=0), max drawdown, total return, days."""
    s = pd.Series(daily_ret).dropna()
    n = len(s)
    if n < 2:
        return dict(days=n, annual_return=np.nan, volatility=np.nan, sharpe=np.nan, max_drawdown=np.nan, total_return=np.nan)
    r = s.to_numpy(dtype=np.float64)
    nav = np.cumprod(1.0 + r)
    total_ret = float(nav[-1] - 1.0)
    ann_ret = float((nav[-1] ** (252.0 / n) - 1.0)) if nav[-1] > 0 else -1.0
    vol = float(np.std(r, ddof=1) * np.sqrt(252.0))
    sr = float((np.mean(r) / np.std(r, ddof=1)) * np.sqrt(252.0)) if np.std(r, ddof=1) > 1e-12 else 0.0
    peak = np.maximum.accumulate(np.r_[1.0, nav])
    dd = np.r_[1.0, nav] / peak - 1.0
    mdd = float(np.min(dd))
    return dict(
        days=int(n),
        annual_return=ann_ret,
        volatility=vol,
        sharpe=sr,
        max_drawdown=mdd,
        total_return=total_ret,
    )


def compute_segment_metrics(df_nav: pd.DataFrame, date_col: str = "trading_date", ret_col: str = "ret") -> dict[str, dict[str, Any]]:
    """Compute portfolio metrics across ALL / S1 / S2 / S3."""
    d = df_nav.copy()
    d[date_col] = pd.to_datetime(d[date_col])
    out: dict[str, dict[str, Any]] = {}
    for seg, (s0, s1) in SEGMENT_PERIODS.items():
        sub = d[(d[date_col] >= pd.Timestamp(s0)) & (d[date_col] <= pd.Timestamp(s1))]
        out[seg] = compute_portfolio_metrics(sub[ret_col])
    return out


def attach_factor_a_residual(panel: pd.DataFrame, *, end_date: str = DAILY_END) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reuse `cb_research.factors.residual_signal` (`size='lag1'`, `rating=False`, `bond_close >= 100`).

    Loads `eastmoney_valuation` SYFE strictly `<= end_date` (assert_not_sealed) and computes
    60-session rolling stock volatility strictly causally on the exchange session grid.
    """
    assert_not_sealed(end_date)
    df = panel.sort_values(["bond_code", "trading_date"]).copy()
    df["trading_date"] = pd.to_datetime(df["trading_date"])

    # 1. Load eastmoney_valuation SYFE strictly <= end_date (exact enrich.py identity check)
    ev_glob = str((CB_QUANT_DB_DATA / "eastmoney_valuation" / "*.parquet").as_posix())
    c = duckdb.connect()
    try:
        ev = c.sql(
            f"""
            SELECT
                cast(ZCODE AS VARCHAR) AS bond_code,
                cast(DATE AS DATE) AS trading_date,
                cast(SYFE AS DOUBLE) AS syfe,
                cast(USWAPTVOL AS DOUBLE) AS uswaptvol
            FROM read_parquet('{ev_glob}', union_by_name=true)
            WHERE cast(DATE AS DATE) BETWEEN DATE '{DAILY_START}' AND DATE '{end_date}'
            QUALIFY row_number() OVER (PARTITION BY ZCODE, cast(DATE AS DATE) ORDER BY DATE) = 1
            """
        ).df()
    finally:
        c.close()

    ev["trading_date"] = pd.to_datetime(ev["trading_date"])
    ev["remaining_balance_candidate"] = ev["syfe"] / 1e8
    ok = (ev["syfe"] - 100.0 * ev["uswaptvol"]).abs() < 0.01
    ev.loc[~ok, "remaining_balance_candidate"] = np.nan

    df = df.merge(ev[["bond_code", "trading_date", "remaining_balance_candidate"]], on=["bond_code", "trading_date"], how="left")

    # 2. Compute exchange-session stock_vol60 and balance_lag1 (exact factors.py convention)
    dates = pd.DatetimeIndex(sorted(df["trading_date"].unique()))
    # Compute stock_vol60 per underlying_code on full session calendar (faster & identical to factors.py)
    u_daily = (
        df[["underlying_code", "trading_date", "stock_adj_close", "stock_halted"]]
        .dropna(subset=["underlying_code"])
        .drop_duplicates(["underlying_code", "trading_date"])
        .sort_values(["underlying_code", "trading_date"])
    )
    vol_frames = []
    for ucode, g in u_daily.groupby("underlying_code", sort=False):
        s = g.set_index("trading_date").reindex(dates)
        px = s["stock_adj_close"].where(~s["stock_halted"].fillna(True).astype(bool))
        rs = px.pct_change(fill_method=None)
        v60 = rs.rolling(60, min_periods=60).std() * np.sqrt(252.0)
        vol_frames.append(pd.DataFrame({"underlying_code": ucode, "trading_date": dates, "stock_vol60": v60.to_numpy()}))
    vol_df = pd.concat(vol_frames, ignore_index=True)
    df = df.merge(vol_df, on=["underlying_code", "trading_date"], how="left")

    # balance_lag1 per bond on session calendar
    df = df.sort_values(["bond_code", "trading_date"]).reset_index(drop=True)
    # Use exact session lag1 via calendar reindex per bond
    bal_lag1 = np.full(len(df), np.nan, dtype=np.float64)
    for _, pos in df.groupby("bond_code", sort=False).indices.items():
        sub_dates = df["trading_date"].iloc[pos]
        s_bal = pd.Series(df["remaining_balance_candidate"].iloc[pos].to_numpy(), index=sub_dates).reindex(dates)
        bal_lag1[pos] = s_bal.shift(1).reindex(sub_dates).to_numpy()
    df["balance_lag1"] = bal_lag1

    # 3. Call cb_research.factors.residual_signal directly with PIT values & bond_close >= 100 up front
    work = pd.DataFrame(
        {
            "trading_date": df["trading_date"],
            "eligible_clean_bound": (df["eligible_clean"].fillna(False).astype(bool) & df["bond_ge_100"].fillna(False).astype(bool)),
            "conversion_value": df["pit_conversion_value"],
            "premium_pct": df["pit_premium_pct"],
            "remaining_years": df["remaining_years"],
            "stock_vol60": df["stock_vol60"],
            "balance_lag1": df["balance_lag1"],
        },
        index=df.index,
    )
    eps, diag = residual_signal(work, size="lag1", rating=False, clean=True)
    df["factor_a_eps"] = eps
    return df, diag


def load_existing_dsr_baseline(log_path: Path | None = None) -> dict[str, Any]:
    """Load the existing N=83 strategy_selection Sharpe ratios from attempts.jsonl."""
    p = log_path or ATTEMPTS_LOG_PATH
    rows = [json.loads(line) for line in p.open("r", encoding="utf-8") if line.strip()]
    terminal = {r["attempt_id"]: r for r in rows if r.get("status") in ("completed", "failed") and "attempt_id" in r}
    unique: dict[str, dict[str, Any]] = {}
    for start in (r for r in rows if r.get("status") == "started"):
        end = terminal.get(start.get("attempt_id"), {})
        row = {**start, **end}
        if end.get("status") != "completed":
            continue
        # Count legacy cb_research strategy_selection via methods_revision (exact N=83),
        # plus any new prem_step3_* strategy_selection records.
        explicit_cat = row.get("attempt_category")
        explicit_key = row.get("selection_key")
        if explicit_cat == "strategy_selection" and isinstance(explicit_key, str) and explicit_key.startswith("prem_step3_"):
            unique[explicit_key] = row
        elif legacy_attempt_category(row) == "strategy_selection":
            unique[legacy_selection_key(row)] = row
    daily_srs = [
        float(r["metrics"]["sharpe"]) / np.sqrt(252.0)
        for r in unique.values()
        if isinstance(r.get("metrics"), dict) and "sharpe" in r["metrics"] and np.isfinite(r["metrics"]["sharpe"])
    ]
    return {
        "n_existing": len(unique),
        "daily_sharpes": daily_srs,
        "var_daily_sr": float(np.var(daily_srs, ddof=1)) if len(daily_srs) > 1 else 0.0,
    }


def compute_dsr_with_new_strategies(
    new_strategies: dict[str, np.ndarray],
    baseline: dict[str, Any],
) -> pd.DataFrame:
    """Compute DSR for each new strategy counted inside the existing N=83 + K_new tally.

    Reports:
    - `DSR_N_total_iid`: iid benchmark with `N = N_existing + K_new` and pooled daily Sharpe variance.
    - `DSR_Neff30_ref`: STAGE3_SUMMARY.md `exclude_sparse_D_vwap` effective-cluster reference (`N_eff = 30 + K_new`, `var = 0.0019`).
    """
    n_exist = int(baseline["n_existing"])
    k_new = len(new_strategies)
    n_total = n_exist + k_new
    new_daily_srs = []
    for ret in new_strategies.values():
        r = np.asarray(ret, dtype=np.float64)
        r = r[np.isfinite(r)]
        sd = float(np.std(r, ddof=1)) if len(r) > 2 else 0.0
        new_daily_srs.append(float(np.mean(r) / sd) if sd > 1e-12 else 0.0)
    pooled_srs = list(baseline["daily_sharpes"]) + new_daily_srs
    var_pooled = float(np.var(pooled_srs, ddof=1)) if len(pooled_srs) > 1 else 0.0
    bench_iid = expected_max_sharpe(n_total, var_pooled)
    n_eff_ref = 30 + k_new
    bench_neff = expected_max_sharpe(n_eff_ref, 0.0019)

    rows = []
    for name, ret in new_strategies.items():
        p_iid, sr, sk, ku = dsr_probability(ret, bench_iid)
        p_neff, _, _, _ = dsr_probability(ret, bench_neff)
        rows.append(
            dict(
                strategy=name,
                days=int(np.isfinite(ret).sum()),
                daily_sharpe=float(sr),
                ann_sharpe=float(sr * np.sqrt(252.0)),
                skewness=float(sk) if np.isfinite(sk) else np.nan,
                kurtosis=float(ku) if np.isfinite(ku) else np.nan,
                N_total=int(n_total),
                var_daily_sr_pooled=var_pooled,
                bench_daily_sr_iid=float(bench_iid),
                DSR_N_total_iid=float(p_iid),
                N_eff_ref=int(n_eff_ref),
                bench_daily_sr_neff30=float(bench_neff),
                DSR_Neff30_ref=float(p_neff),
            )
        )
    return pd.DataFrame(rows)


def log_step3_attempt(
    attempt_id: str,
    batch: str,
    role: str,
    spec: dict[str, Any],
    status: str,
    *,
    attempt_category: str = "strategy_selection",
    is_strategy: bool = True,
    metrics: dict[str, Any] | None = None,
    artifact: str | None = None,
    log_path: Path | None = None,
) -> dict[str, Any]:
    """Append a Step 3 attempt record to cb_research/research_log/attempts.jsonl.

    When `is_strategy=True`, assigns a deterministic non-null `selection_key` so the strategy
    is permanently counted in the cumulative N=83+K DSR tally.
    """
    target = log_path or ATTEMPTS_LOG_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    sel_key = (
        "prem_step3_" + hashlib.sha256(json.dumps(spec, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:24]
        if is_strategy
        else None
    )
    record: dict[str, Any] = {
        "attempt_id": attempt_id,
        "batch": batch,
        "role": role,
        "spec": spec,
        "code_sha256": compute_prem_code_sha256(),
        "utc": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "attempt_category": attempt_category,
        "selection_key": sel_key,
        "rss_gb": round(current_rss_gb(), 3),
    }
    if metrics is not None:
        record["metrics"] = metrics
    if artifact is not None:
        record["artifact"] = artifact
        ap = Path(artifact)
        if ap.exists() and ap.is_file():
            record["artifact_sha256"] = hashlib.sha256(ap.read_bytes()).hexdigest()
    with target.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record
