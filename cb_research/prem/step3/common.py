"""Shared statistical inference, cost model, Factor-A residual wrapper, sealed guards, and logging for CB-PREM Step 3.

Binding spec: D:/quant/cb_research/CB_PREM_PREREG_v1.0.md (§3, §4, §5).
Reuses:
- `cb_research.factors.residual_signal` & `spline_basis`
- `cb_research.prem.config` (`assert_not_sealed`, `list_safe_qmt_minute_files`, `ALLOWED_STOCK_1M_MONTHS`)
- `cb_intraday.core.net_bps` & `cluster_stats`
- `cb_research.methods_revision` (`dsr_probability`, `expected_max_sharpe`, `attempt_category`, `selection_key`)

Logging target (strictly append-only):
- `D:/quant/research_reframe/research_log/attempts.jsonl` with `trial_family="cb_prem_step3"`.
"""
from __future__ import annotations

import gc
import hashlib
import json
import sys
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
    ATTEMPTS_LOG_PATH as CB_RESEARCH_ATTEMPTS_LOG,
    CB_QUANT_DB_DATA,
    DAILY_END,
    DAILY_START,
    MINUTE_END,
    MINUTE_START,
    PREM_OUT,
    QUANT_ROOT,
    SEALED_CUTOFF_ISO,
    SEGMENTS,
    assert_not_sealed,
    current_rss_gb,
    list_safe_qmt_minute_files,
)

# Reuse cb_intraday.core directly without duplicating its cost/cluster primitives
_CB_INTRADAY_DIR = str(QUANT_ROOT / "cb_intraday")
if _CB_INTRADAY_DIR not in sys.path:
    sys.path.insert(0, _CB_INTRADAY_DIR)
import core as cb_intraday_core  # noqa: E402

STEP3_ROOT = Path(__file__).resolve().parent
STEP3_OUT = STEP3_ROOT / "output"
STEP3_REPORT_PATH = QUANT_ROOT / "cb_research" / "prem" / "reports" / "STEP3_REPORT.md"
REFRAME_ATTEMPTS_LOG = QUANT_ROOT / "research_reframe" / "research_log" / "attempts.jsonl"
TRIAL_FAMILY = "cb_prem_step3"

# Measured half-spreads from cb_research/reports/STAGE1_REVISION_01.md & cb_research/costs.py (bps)
# Bins by prior-known T-day amount_bound (CNY): <10M, 10M-50M, >=50M
HALF_SPREAD_BPS_LOW = 2.9150345346236   # < 10M (matches cb_intraday.core default)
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


def assert_max_date_not_sealed(dates: pd.Series | pd.DatetimeIndex | np.ndarray, label: str = "dataset") -> str:
    """Assert that every non-null date in `dates` is strictly <= 2026-09-30."""
    s = pd.to_datetime(pd.Series(dates).dropna())
    if s.empty:
        return ""
    max_dt = s.max()
    iso = max_dt.strftime("%Y-%m-%d")
    assert_not_sealed(iso)
    if max_dt > pd.Timestamp(SEALED_CUTOFF_ISO):
        raise RuntimeError(f"SEALED DATA VIOLATION in {label}: max date {iso} > {SEALED_CUTOFF_ISO}")
    return iso


def compute_step3_code_sha256() -> str:
    """Deterministic SHA-256 across all Python files under cb_research/prem/step3/."""
    h = hashlib.sha256()
    for p in sorted(STEP3_ROOT.rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        rel = p.relative_to(STEP3_ROOT).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def log_step3_record(
    attempt_id: str,
    hypothesis: str,
    spec: dict[str, Any],
    *,
    status: str = "completed",
    max_date_read: str = DAILY_END,
    is_strategy: bool = False,
    metrics: dict[str, Any] | None = None,
    artifact: str | None = None,
    log_path: Path | None = None,
) -> dict[str, Any]:
    """Append one JSONL record to D:/quant/research_reframe/research_log/attempts.jsonl.

    Always sets `trial_family="cb_prem_step3"`, `sealed_access=False`, and asserts `max_date_read <= 2026-09-30`.
    """
    assert_not_sealed(max_date_read)
    target = log_path or REFRAME_ATTEMPTS_LOG
    target.parent.mkdir(parents=True, exist_ok=True)
    sel_key = (
        "cb_prem_step3_" + hashlib.sha256(json.dumps(spec, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:24]
        if is_strategy
        else None
    )
    record: dict[str, Any] = {
        "trial_family": TRIAL_FAMILY,
        "scope": "cb_prem_step3",
        "experiment": hypothesis,
        "attempt_id": attempt_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "sealed_access": False,
        "test_access": False,
        "holdout_access": False,
        "max_date_read": max_date_read,
        "spec": spec,
        "selection_key": sel_key,
        "code_sha256": compute_step3_code_sha256(),
        "rss_gib": round(current_rss_gb(), 3),
    }
    if metrics is not None:
        record["metrics"] = _sanitize_json(metrics)
    if artifact is not None:
        record["artifact"] = artifact
        ap = Path(artifact)
        if ap.exists() and ap.is_file():
            record["artifact_sha256"] = hashlib.sha256(ap.read_bytes()).hexdigest()
    with target.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def _sanitize_json(obj: Any) -> Any:
    """Convert numpy types and NaN/Inf to JSON-safe Python scalars."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if (not np.isfinite(v)) else v
    return obj


def measured_half_spread_bps(amount_yuan: np.ndarray | pd.Series | float) -> np.ndarray:
    """Measured one-way half-spread (bps) by prior-known T-day amount bin."""
    a = np.asarray(amount_yuan, dtype=np.float64)
    scalar = a.ndim == 0
    a1 = np.atleast_1d(a)
    out = np.full(a1.shape, HALF_SPREAD_BPS_DEFAULT, dtype=np.float64)
    valid = np.isfinite(a1) & (a1 > 0)
    out[valid & (a1 < 1e7)] = HALF_SPREAD_BPS_LOW
    out[valid & (a1 >= 1e7) & (a1 < 5e7)] = HALF_SPREAD_BPS_MID
    out[valid & (a1 >= 5e7)] = HALF_SPREAD_BPS_HIGH
    return out[0] if scalar else out


def trade_net_bps(
    entry_px: np.ndarray | pd.Series,
    exit_px: np.ndarray | pd.Series,
    amount_entry: np.ndarray | pd.Series,
    amount_exit: np.ndarray | pd.Series | None = None,
    *,
    commission_bps: float = INTRADAY_COMMISSION_BPS,
    spread_mult: float = 1.0,
) -> np.ndarray:
    """Round-trip net return in bps reusing `cb_intraday.core.net_bps`."""
    hs_in = measured_half_spread_bps(amount_entry)
    hs_out = hs_in if amount_exit is None else measured_half_spread_bps(amount_exit)
    avg_hs = 0.5 * (hs_in + hs_out)
    return cb_intraday_core.net_bps(
        entry_px,
        exit_px,
        direction=1,
        commission=commission_bps,
        half_spread=avg_hs,
        spread_multiplier=spread_mult,
    )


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


def day_clustered_mean_stats(
    values: np.ndarray | pd.Series,
    days: np.ndarray | pd.Series,
    *,
    hac_lags: int = 0,
) -> dict[str, Any]:
    """Day-clustered (reusing `cb_intraday.core.cluster_stats`) + optional Bartlett HAC inference."""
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
    cs = cb_intraday_core.cluster_stats(v, d)
    mu = float(cs["mean_bp"])
    G = int(cs["days"])
    se_day = float(cs["se_day"])
    t_day = float(cs["t_day"])
    p_day = float(2.0 * stats.t.sf(abs(t_day), df=G - 1)) if (G > 1 and np.isfinite(t_day)) else np.nan
    sd = float(np.std(v, ddof=1)) if n > 1 else np.nan

    if G > 2 and hac_lags > 0:
        s = pd.Series(v - mu).groupby(d, sort=True).sum().to_numpy(dtype=np.float64)
        L = min(int(hac_lags), G - 1)
        cov = float(np.dot(s, s))
        for lag in range(1, L + 1):
            w = 1.0 - lag / (L + 1.0)
            cov += 2.0 * w * float(np.dot(s[lag:], s[:-lag]))
        var_hac = (G / (G - 1)) * max(cov, 0.0) / (n ** 2)
        se_hac = float(np.sqrt(var_hac))
        t_hac = mu / se_hac if se_hac > 0 else np.nan
        p_hac = float(2.0 * stats.t.sf(abs(t_hac), df=G - 1)) if np.isfinite(t_hac) else np.nan
    else:
        se_hac, t_hac, p_hac = se_day, t_day, p_day

    return dict(
        n=n,
        days=G,
        mean=mu,
        median=float(cs["median_bp"]),
        std=sd,
        win_rate=float(cs["win_rate"]),
        se_day=se_day,
        t_day=t_day,
        p_day=p_day,
        se_hac=se_hac,
        t_hac=t_hac,
        p_hac=p_hac,
    )


def newey_west_mean_t(series: np.ndarray | pd.Series, max_lag: int = 5) -> tuple[float, float, float, float]:
    """Return (mean, se_hac, t_hac, p_hac) for an ordered time series using Bartlett kernel."""
    x = np.asarray(series, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        return np.nan, np.nan, np.nan, np.nan
    mu = float(np.mean(x))
    e = x - mu
    L = min(int(max_lag), n - 1)
    var = float(np.dot(e, e)) / n
    for lag in range(1, L + 1):
        w = 1.0 - lag / (L + 1.0)
        var += 2.0 * w * float(np.dot(e[lag:], e[:-lag])) / n
    se = float(np.sqrt(max(var, 0.0) / n))
    t = mu / se if se > 0 else np.nan
    p = float(2.0 * stats.t.sf(abs(t), df=n - 1)) if np.isfinite(t) else np.nan
    return mu, se, t, p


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
    """OLS with Day-Clustered, Driscoll-Kraay (Day-HAC), and optional Two-Way (Day x Bond) SEs."""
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
        return pd.DataFrame(
            columns=[
                "term", "coef", "se_day", "t_day", "p_day",
                "se_dk", "t_dk", "p_dk", "se_twoway", "t_twoway", "p_twoway", "n", "days",
            ]
        )

    d_codes, uniques = pd.factorize(d_arr, sort=True)
    G = len(uniques)
    if day_fe:
        counts = np.bincount(d_codes).astype(np.float64)
        y_mean = np.bincount(d_codes, weights=y_arr) / counts
        y_work = y_arr - y_mean[d_codes]
        X_work = np.empty_like(X_arr)
        for j in range(k):
            xm = np.bincount(d_codes, weights=X_arr[:, j]) / counts
            X_work[:, j] = X_arr[:, j] - xm[d_codes]
        keep = np.std(X_work, axis=0) > 1e-12
        X_work = X_work[:, keep]
        col_names = [c for c, kp in zip(col_names, keep) if kp]
        k = X_work.shape[1]
    else:
        y_work = y_arr
        X_work = X_arr

    XtX = X_work.T @ X_work
    XtX_inv = np.linalg.pinv(XtX)
    beta = XtX_inv @ (X_work.T @ y_work)
    resid = y_work - X_work @ beta

    U = X_work * resid[:, None]
    S_day = np.zeros((G, k), dtype=np.float64)
    np.add.at(S_day, d_codes, U)

    dof_day = (G / max(G - 1, 1)) * ((n - 1) / max(n - k, 1))
    V_day = XtX_inv @ ((S_day.T @ S_day) * dof_day) @ XtX_inv
    se_day = np.sqrt(np.maximum(np.diag(V_day), 0.0))

    L = min(int(hac_lags), G - 1)
    meat_dk = S_day.T @ S_day
    for lag in range(1, L + 1):
        w = 1.0 - lag / (L + 1.0)
        gam = S_day[lag:].T @ S_day[:-lag]
        meat_dk = meat_dk + w * (gam + gam.T)
    V_dk = XtX_inv @ (meat_dk * dof_day) @ XtX_inv
    se_dk = np.sqrt(np.maximum(np.diag(V_dk), 0.0))

    if b_arr is not None:
        b_codes, b_uniques = pd.factorize(b_arr, sort=False)
        Gb = len(b_uniques)
        S_bond = np.zeros((Gb, k), dtype=np.float64)
        np.add.at(S_bond, b_codes, U)
        dof_b = (Gb / max(Gb - 1, 1)) * ((n - 1) / max(n - k, 1))
        meat_bond = (S_bond.T @ S_bond) * dof_b
        meat_inter = (U.T @ U) * (n / max(n - k, 1))
        V_tw = XtX_inv @ (((S_day.T @ S_day) * dof_day) + meat_bond - meat_inter) @ XtX_inv
        se_tw = np.sqrt(np.maximum(np.diag(V_tw), 0.0))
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


def compute_portfolio_metrics(daily_ret: pd.Series | np.ndarray) -> dict[str, Any]:
    """Compute annualized return (CAGR), volatility, Sharpe (rf=0), max drawdown, total return, days."""
    s = pd.Series(daily_ret).dropna()
    n = len(s)
    if n < 2:
        return dict(days=n, annual_return=np.nan, volatility=np.nan, sharpe=np.nan, max_drawdown=np.nan, total_return=np.nan)
    r = s.to_numpy(dtype=np.float64)
    nav = np.cumprod(1.0 + r)
    total_ret = float(nav[-1] - 1.0)
    ann_ret = float((nav[-1] ** (252.0 / n) - 1.0)) if nav[-1] > 0 else -1.0
    sd = float(np.std(r, ddof=1))
    vol = sd * np.sqrt(252.0)
    sr = float((np.mean(r) / sd) * np.sqrt(252.0)) if sd > 1e-12 else 0.0
    peak = np.maximum.accumulate(np.r_[1.0, nav])
    mdd = float(np.min(np.r_[1.0, nav] / peak - 1.0))
    return dict(
        days=int(n),
        annual_return=ann_ret,
        volatility=vol,
        sharpe=sr,
        max_drawdown=mdd,
        total_return=total_ret,
    )


def compute_segment_metrics(
    df_nav: pd.DataFrame,
    *,
    date_col: str = "trading_date",
    ret_col: str = "ret",
    periods: dict[str, tuple[str, str]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Compute portfolio metrics across ALL / S1 / S2 / S3 (or custom periods)."""
    d = df_nav.copy()
    d[date_col] = pd.to_datetime(d[date_col])
    use_periods = periods or SEGMENT_PERIODS
    out: dict[str, dict[str, Any]] = {}
    for seg, (s0, s1) in use_periods.items():
        sub = d[(d[date_col] >= pd.Timestamp(s0)) & (d[date_col] <= pd.Timestamp(s1))]
        out[seg] = compute_portfolio_metrics(sub[ret_col])
    return out


def load_daily_panel_safe() -> pd.DataFrame:
    """Load Step 1 daily_panel.parquet strictly filtered and asserted <= 2026-09-30."""
    path = PREM_OUT / "daily_panel.parquet"
    df = pd.read_parquet(path)
    df["trading_date"] = pd.to_datetime(df["trading_date"])
    df = df[df["trading_date"] <= pd.Timestamp(DAILY_END)].copy()
    assert_max_date_not_sealed(df["trading_date"], "daily_panel.parquet")
    return df


def attach_factor_a_residual(panel: pd.DataFrame, *, end_date: str = DAILY_END) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reuse `cb_research.factors.residual_signal` (`size='lag1'`, `rating=False`, `bond_close >= 100`).

    Strictly filters `eastmoney_valuation` SYFE at load time `<= end_date` and asserts max date.
    Computes 60-session stock volatility and lagged balance on the exchange session grid.
    """
    assert_not_sealed(end_date)
    df = panel.sort_values(["bond_code", "trading_date"]).copy()
    df["trading_date"] = pd.to_datetime(df["trading_date"])
    assert_max_date_not_sealed(df["trading_date"], "attach_factor_a_residual input")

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
    assert_max_date_not_sealed(ev["trading_date"], "eastmoney_valuation")
    ev["remaining_balance_candidate"] = ev["syfe"] / 1e8
    ok = (ev["syfe"] - 100.0 * ev["uswaptvol"]).abs() < 0.01
    ev.loc[~ok, "remaining_balance_candidate"] = np.nan

    df = df.merge(
        ev[["bond_code", "trading_date", "remaining_balance_candidate"]],
        on=["bond_code", "trading_date"],
        how="left",
    )

    dates = pd.DatetimeIndex(sorted(df["trading_date"].unique()))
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
        vol_frames.append(
            pd.DataFrame({"underlying_code": ucode, "trading_date": dates, "stock_vol60": v60.to_numpy()})
        )
    vol_df = pd.concat(vol_frames, ignore_index=True)
    df = df.merge(vol_df, on=["underlying_code", "trading_date"], how="left")

    df = df.sort_values(["bond_code", "trading_date"]).reset_index(drop=True)
    bal_lag1 = np.full(len(df), np.nan, dtype=np.float64)
    for _, pos in df.groupby("bond_code", sort=False).indices.items():
        sub_dates = df["trading_date"].iloc[pos]
        s_bal = pd.Series(df["remaining_balance_candidate"].iloc[pos].to_numpy(), index=sub_dates).reindex(dates)
        bal_lag1[pos] = s_bal.shift(1).reindex(sub_dates).to_numpy()
    df["balance_lag1"] = bal_lag1

    work = pd.DataFrame(
        {
            "trading_date": df["trading_date"],
            "eligible_clean_bound": (
                df["eligible_clean"].fillna(False).astype(bool)
                & df["bond_ge_100"].fillna(False).astype(bool)
            ),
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


def extract_qmt_vwap_windows() -> pd.DataFrame:
    """Extract 09:31..09:35 VWAP and 09:56..10:00 VWAP from safe QMT 1m files strictly <= 2026-09-30."""
    cache_path = STEP3_OUT / "qmt_vwap_morning.parquet"
    if cache_path.exists():
        out = pd.read_parquet(cache_path)
        out["trading_date"] = pd.to_datetime(out["trading_date"])
        assert_max_date_not_sealed(out["trading_date"], "qmt_vwap_morning cache")
        return out

    months = [
        "2025-12", "2026-01", "2026-02", "2026-03", "2026-04",
        "2026-05", "2026-06", "2026-07", "2026-08", "2026-09",
    ]
    frames = []
    for m in months:
        assert_not_sealed(m + "-01")
        files = list_safe_qmt_minute_files(m)
        if not files:
            continue
        paths = [p.as_posix() for _, _, p in files]
        for qp in paths:
            assert_not_sealed(qp)
        c = duckdb.connect()
        try:
            c.execute("SET threads=4")
            c.execute("SET memory_limit='2GB'")
            df_m = c.sql(
                f"""
                WITH raw AS (
                    SELECT
                        split_part(code, '.', 1) AS bond_code,
                        CAST((CAST(time // 60000 AS BIGINT) + 480) // 1440 AS INTEGER) AS date_id,
                        CAST(((CAST(time // 60000 AS BIGINT) + 480) % 1440) AS INTEGER) AS mod_min,
                        CAST(amount AS DOUBLE) AS amount,
                        CAST(volume AS DOUBLE) AS volume,
                        CAST(close AS DOUBLE) AS close
                    FROM read_parquet({paths!r})
                    WHERE close > 0 AND volume > 0
                )
                SELECT
                    bond_code,
                    DATE '1970-01-01' + CAST(date_id AS INTEGER) AS trading_date,
                    SUM(CASE WHEN mod_min BETWEEN 571 AND 575 THEN amount ELSE 0 END)
                        / NULLIF(SUM(CASE WHEN mod_min BETWEEN 571 AND 575 THEN volume ELSE 0 END) * 10.0, 0) AS vwap_0935,
                    SUM(CASE WHEN mod_min BETWEEN 571 AND 575 THEN amount ELSE 0 END) AS amt_0935,
                    SUM(CASE WHEN mod_min BETWEEN 596 AND 600 THEN amount ELSE 0 END)
                        / NULLIF(SUM(CASE WHEN mod_min BETWEEN 596 AND 600 THEN volume ELSE 0 END) * 10.0, 0) AS vwap_1000,
                    SUM(CASE WHEN mod_min BETWEEN 596 AND 600 THEN amount ELSE 0 END) AS amt_1000
                FROM raw
                WHERE (mod_min BETWEEN 571 AND 575) OR (mod_min BETWEEN 596 AND 600)
                GROUP BY 1, 2
                """
            ).df()
        finally:
            c.close()
        frames.append(df_m)
        gc.collect()

    out = pd.concat(frames, ignore_index=True)
    out["trading_date"] = pd.to_datetime(out["trading_date"])
    out = out[out["trading_date"].between(pd.Timestamp(MINUTE_START), pd.Timestamp(MINUTE_END))].copy()
    assert_max_date_not_sealed(out["trading_date"], "qmt_vwap_morning")
    STEP3_OUT.mkdir(parents=True, exist_ok=True)
    out.to_parquet(cache_path, index=False)
    return out


def load_stage3_dsr_baseline() -> dict[str, Any]:
    """Load the pre-registered N=83 Stage 3 strategy_selection baseline from cb_research/research_log/attempts.jsonl.

    Excludes any non-Stage-3 records so the baseline is cleanly the pre-registered N=83 tally.
    """
    rows = [json.loads(line) for line in CB_RESEARCH_ATTEMPTS_LOG.open("r", encoding="utf-8") if line.strip()]
    terminal = {r["attempt_id"]: r for r in rows if r.get("status") in ("completed", "failed") and "attempt_id" in r}
    unique: dict[str, dict[str, Any]] = {}
    for start in (r for r in rows if r.get("status") == "started"):
        end = terminal.get(start.get("attempt_id"), {})
        row = {**start, **end}
        if end.get("status") != "completed":
            continue
        explicit_key = row.get("selection_key")
        if isinstance(explicit_key, str) and explicit_key.startswith("prem_step3_"):
            continue
        if legacy_attempt_category(row) == "strategy_selection":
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


def compute_dsr_table(new_strategies: dict[str, np.ndarray], baseline: dict[str, Any]) -> pd.DataFrame:
    """Compute DSR for new Step 3 tradable strategies counted inside the N=83 + K_new tally."""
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
        r = np.asarray(ret, dtype=np.float64)
        r = r[np.isfinite(r)]
        p_iid, sr, sk, ku = dsr_probability(r, bench_iid)
        p_neff, _, _, _ = dsr_probability(r, bench_neff)
        rows.append(
            dict(
                strategy=name,
                days=int(len(r)),
                ann_sharpe=float(sr * np.sqrt(252.0)),
                N_total=int(n_total),
                DSR_N_total_iid=float(p_iid),
                N_eff_ref=int(n_eff_ref),
                DSR_Neff30_ref=float(p_neff),
            )
        )
    return pd.DataFrame(rows)
