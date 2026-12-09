"""L7 IND1 Part D (`I050` / `E051`): CB→Stock Lead Study (`2020–2024`) under `EXEC_v2`.

Strictly follows `D:\\quant\\research_reframe\\l7\\ind1\\PREREG_D.md`:
- Hard date cap `<= 2024-12-31` (`assert_le_2024`, `enforce_cb_date_cap`, never touches `D:\\quant\\qmt`).
- CPU-only (`POLARS_MAX_THREADS=10`).
- Reuses `l7/ind1/cb_pricer.py` (PIT conversion price, mechanical call counter, prospectus bond floor,
  BS return-elasticity `Delta_{t-1}`) and `research_reframe/common/exec_v2.py` (`EXEC_v2` + mandatory
  `VWAP5` and `NearLimit50` lenses).
- Cameron–Gelbach–Miller (2011) two-way clustered SEs (by `date` and `symbol`) with exact within-`(date, sw_l1)`
  industry-day fixed effects and Romano–Wolf stepdown p-values across the 7 declared specs.
- Writes `D:\\quant\\research_reframe\\l7\\ind1\\REPORT_D.md` and `results/study_d_summary.json`.
"""
from __future__ import annotations

from research_reframe.common.config import apply_cpu_env_defaults

apply_cpu_env_defaults(polars_threads=10)

import datetime as dt
import gc
import json
import math
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
from scipy import stats as sp_stats

from research_reframe.common.config import (
    EX_EPISODE_END,
    EX_EPISODE_START,
    REFRAME_ROOT,
)
from research_reframe.common.data import is_b_share_expr, is_bse_expr, load_truncated_panel, trim_panel_to_work_window
from research_reframe.common.exec_v2 import (
    EXEC_V2_DEFAULT,
    EXEC_V2_NEARLIMIT50,
    EXEC_V2_VWAP5,
    at_limit_exec_v2,
    build_exec_v2_aux_arrays,
    run_exec_v2_ledger,
)
from research_reframe.common.ledger import LoserExitPolicy, prepare_market
from research_reframe.common.report import (
    TRADING_DAYS_PER_YEAR_CN,
    geometric_summary,
    summarize_three_lens_returns,
)
from research_reframe.common.resources import tree_rss_gib
from research_reframe.common.stats import newey_west_mean
from research_reframe.l7.dr.DR11.run_dr11 import build_causal_sg_map
from research_reframe.l7.dr.dr_utils import precompute_signals_map
from research_reframe.l7.ind1.audit_a import AUCTION_CACHE_PATH, PROTOCOL_SENTENCE, RESULTS_DIR
from research_reframe.l7.ind1.cb_pricer import (
    RF_OPTION_RATE,
    bs_call_delta,
    build_pit_cb_priced_panel,
)
from research_reframe.l7.ind1.date_guard import (
    IND1_MAX_DATE,
    IND1_MAX_DATE_STR,
    assert_le_2024,
    enforce_cb_date_cap,
    list_minute_parquets_le_2024,
)
from research_reframe.l7.nnopt.l1_surface_and_report_w import PREDS_DIR, TEST_END, TEST_START
from research_reframe.ranking_v2 import daily_ic

IND1_DIR: Path = REFRAME_ROOT / "l7" / "ind1"
CB_PRICED_CACHE: Path = RESULTS_DIR / "pit_cb_panel_2020_2024.parquet"
M5_VWAP_20_21_CACHE: Path = RESULTS_DIR / "m5_vwap_2020_2021.parquet"
STUDY_D_JSON: Path = RESULTS_DIR / "study_d_summary.json"
REPORT_D_MD: Path = IND1_DIR / "REPORT_D.md"

CST_OFFSET_MS: int = 8 * 3600 * 1000
SEED_D: int = 2026120750


# ---------------------------------------------------------------------------
# Exact Within-(date, sw_l1) FE + Two-Way Clustered OLS (CGM 2011)
# ---------------------------------------------------------------------------

def twoway_fe_ols(
    df: pd.DataFrame,
    y_col: str,
    x_cols: list[str],
    *,
    fe_cols: tuple[str, ...] = ("date", "sw_l1"),
    day_col: str = "date",
    firm_col: str = "stock_symbol",
    return_day_scores: bool = False,
) -> dict[str, Any]:
    """Exact within-group FE OLS with Cameron–Gelbach–Miller (2011) two-way clustered SEs.

    Drops singleton FE cells (where `n_group < 2`, which carry zero within-group variation).
    Returns coefficient, SE, t-stat, two-sided p-value for `x_cols[0]` (plus full vector),
    and optionally per-day score contributions for Romano–Wolf day-cluster multiplier bootstrap.
    """
    need = list(dict.fromkeys([y_col, day_col, firm_col, *fe_cols, *x_cols]))
    sub = df[need].dropna().copy()
    if len(sub) < 50:
        return {"n": int(len(sub)), "beta": float("nan"), "se": float("nan"), "t": float("nan"), "p": float("nan")}

    # Drop singleton FE cells
    g_sizes = sub.groupby(list(fe_cols), sort=False)[y_col].transform("size")
    sub = sub[g_sizes >= 2].reset_index(drop=True)
    n = len(sub)
    if n < 50:
        return {"n": int(n), "beta": float("nan"), "se": float("nan"), "t": float("nan"), "p": float("nan")}

    # Exact within-FE demeaning
    k = len(x_cols)
    fe_grp = sub.groupby(list(fe_cols), sort=False)
    y_dm = (sub[y_col] - fe_grp[y_col].transform("mean")).to_numpy(dtype=np.float64)
    X_dm = np.column_stack(
        [(sub[c] - fe_grp[c].transform("mean")).to_numpy(dtype=np.float64) for c in x_cols]
    )

    XtX = X_dm.T @ X_dm
    if np.linalg.cond(XtX) > 1e12:
        XtX_inv = np.linalg.pinv(XtX)
    else:
        XtX_inv = np.linalg.inv(XtX)
    beta = XtX_inv @ (X_dm.T @ y_dm)
    resid = y_dm - X_dm @ beta

    # Score matrix U (n x k): row i = X_dm[i] * resid[i]
    U = X_dm * resid[:, None]

    # Cluster 1: day
    day_codes, day_uniques = pd.factorize(sub[day_col], sort=True)
    n_days = len(day_uniques)
    U_day = np.zeros((n_days, k), dtype=np.float64)
    np.add.at(U_day, day_codes, U)
    S_day = U_day.T @ U_day

    # Cluster 2: firm
    firm_codes, firm_uniques = pd.factorize(sub[firm_col], sort=False)
    n_firms = len(firm_uniques)
    U_firm = np.zeros((n_firms, k), dtype=np.float64)
    np.add.at(U_firm, firm_codes, U)
    S_firm = U_firm.T @ U_firm

    # Intersection: (day, firm) = observation-level HC0 (since 1 obs per stock-day)
    S_hc0 = U.T @ U

    # Finite-sample cluster adjustments (Cameron-Gelbach-Miller / reghdfe convention)
    adj_d = n_days / max(n_days - 1, 1)
    adj_f = n_firms / max(n_firms - 1, 1)
    adj_0 = n / max(n - k, 1)
    V_2way = XtX_inv @ (adj_d * S_day + adj_f * S_firm - adj_0 * S_hc0) @ XtX_inv
    V_day = XtX_inv @ (adj_d * S_day) @ XtX_inv
    V_firm = XtX_inv @ (adj_f * S_firm) @ XtX_inv

    # Ensure PSD diagonal (standard CGM fallback if negative variance on rare tiny samples)
    var0 = float(V_2way[0, 0])
    if var0 <= 0.0:
        var0 = float(max(V_day[0, 0], V_firm[0, 0], 1e-18))
    se0 = math.sqrt(var0)
    b0 = float(beta[0])
    t0 = b0 / se0 if se0 > 0 else float("nan")
    p0 = float(2.0 * sp_stats.norm.sf(abs(t0))) if np.isfinite(t0) else float("nan")

    # Within-R^2
    ss_tot = float(np.sum(y_dm * y_dm))
    ss_res = float(np.sum(resid * resid))
    r2_within = 1.0 - ss_res / ss_tot if ss_tot > 1e-18 else float("nan")

    out: dict[str, Any] = {
        "n": int(n),
        "n_days": int(n_days),
        "n_firms": int(n_firms),
        "n_fe_groups": int(fe_grp.ngroups),
        "beta": b0,
        "se": se0,
        "se_day": float(math.sqrt(max(V_day[0, 0], 0.0))),
        "se_firm": float(math.sqrt(max(V_firm[0, 0], 0.0))),
        "t": t0,
        "p": p0,
        "r2_within": r2_within,
        "all_betas": {c: float(beta[idx]) for idx, c in enumerate(x_cols)},
    }
    if return_day_scores:
        # Per-day influence of beta[0]: (XtX_inv @ U_day.T)[0, :]
        infl_day = (XtX_inv[0, :] @ U_day.T)
        out["day_index"] = pd.DatetimeIndex(day_uniques)
        out["day_infl"] = infl_day
    return out


def romano_wolf_stepdown_from_day_infl(
    spec_names: list[str],
    t_obs: dict[str, float],
    day_infl_map: dict[str, tuple[pd.DatetimeIndex, np.ndarray]],
    *,
    n_boot: int = 1000,
    seed: int = SEED_D,
) -> dict[str, float]:
    """Romano–Wolf (2005) stepdown adjusted two-sided p-values using Rademacher day-cluster multiplier bootstrap."""
    all_days = sorted({d for idx, _ in day_infl_map.values() for d in idx})
    day_to_pos = {d: i for i, d in enumerate(all_days)}
    T = len(all_days)
    M = len(spec_names)
    Z = np.zeros((M, T), dtype=np.float64)
    se_day = np.zeros(M, dtype=np.float64)
    for m_i, name in enumerate(spec_names):
        idx, infl = day_infl_map[name]
        for d, val in zip(idx, infl):
            Z[m_i, day_to_pos[d]] = val
        se_day[m_i] = math.sqrt(max(float(np.sum(Z[m_i] ** 2)), 1e-18))

    rng = np.random.default_rng(seed)
    # Rademacher day multipliers (+1 / -1) preserve cross-spec and cross-stock correlation on each day
    W = rng.choice(np.array([-1.0, 1.0]), size=(n_boot, T))
    # Bootstrapped studentized t-stats (M x n_boot)
    T_boot = np.abs((Z @ W.T) / se_day[:, None])

    # Romano-Wolf stepdown ordering by descending |t_obs|
    abs_obs = np.array([abs(t_obs[name]) for name in spec_names], dtype=np.float64)
    order = np.argsort(-abs_obs)
    adj_p = np.zeros(M, dtype=np.float64)
    prev_p = 0.0
    for step in range(M):
        rem = order[step:]
        max_boot = np.max(T_boot[rem, :], axis=0)
        p_raw = float((1.0 + np.sum(max_boot >= abs_obs[order[step]])) / (n_boot + 1.0))
        p_mon = max(prev_p, p_raw)
        adj_p[order[step]] = min(1.0, p_mon)
        prev_p = p_mon
    return {spec_names[i]: float(adj_p[i]) for i in range(M)}


# ---------------------------------------------------------------------------
# Data Builder (2020-2024 CB + Stock + 09:31..09:35 VWAP, strictly <= 2024-12-31)
# ---------------------------------------------------------------------------

def build_or_load_m5_vwap_2020_2021() -> pl.DataFrame:
    """Stream 2020 & 2021 1-minute parquets for 09:31..09:35 VWAP (matching 2022-2024 cache)."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if M5_VWAP_20_21_CACHE.exists():
        df = pl.read_parquet(M5_VWAP_20_21_CACHE)
        assert_le_2024(df, "m5_vwap_2020_2021_cache", "date")
        return df

    parts: list[pl.DataFrame] = []
    for yr, path in list_minute_parquets_le_2024(2020, 2021):
        ty = time.perf_counter()
        morn = (
            pl.scan_parquet(path)
            .select("symbol", "ts", "volume", "amount")
            .filter(~is_b_share_expr("symbol"))
            .with_columns(
                (((pl.col("ts") + CST_OFFSET_MS) // 60000) % 1440).cast(pl.Int16).alias("cst_min"),
                ((pl.col("ts") + CST_OFFSET_MS) // 86400000).cast(pl.Date).alias("date"),
            )
            .filter((pl.col("date") <= pl.lit(IND1_MAX_DATE)) & (pl.col("cst_min") >= 571) & (pl.col("cst_min") <= 575))
            .group_by(["symbol", "date"])
            .agg(
                pl.col("amount").sum().cast(pl.Float64).alias("m5_amt"),
                pl.col("volume").sum().cast(pl.Float64).alias("m5_vol"),
            )
            .with_columns(
                pl.when((pl.col("m5_vol") > 0.0) & (pl.col("m5_amt") > 0.0))
                .then((pl.col("m5_amt") / pl.col("m5_vol")).cast(pl.Float32))
                .otherwise(pl.lit(None, dtype=pl.Float32))
                .alias("m5_vwap")
            )
            .collect(engine="streaming")
        )
        assert_le_2024(morn, f"m5_vwap_{yr}", "date")
        parts.append(morn)
        print(f"  [m5_vwap {yr}] {len(morn):,} stock-days in {time.perf_counter()-ty:.1f}s", flush=True)
    out = pl.concat(parts, how="vertical").sort(["date", "symbol"])
    out.write_parquet(M5_VWAP_20_21_CACHE, compression="zstd")
    return out


def build_or_load_pit_cb_panel() -> pd.DataFrame:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if CB_PRICED_CACHE.exists():
        df = pd.read_parquet(CB_PRICED_CACHE)
        assert_le_2024(df, "pit_cb_panel_cache", "date")
        return df
    t0 = time.perf_counter()
    print("[IND1-D] Building PIT CB priced panel (2020-01..2024-12) via cb_pricer.py...", flush=True)
    df = build_pit_cb_priced_panel(start_date="2020-01-01", end_date=IND1_MAX_DATE_STR)
    assert_le_2024(df, "pit_cb_panel_built", "date")
    df.to_parquet(CB_PRICED_CACHE, index=False)
    print(f"  Cached {len(df):,} CB-days ({df['bond_code'].nunique()} bonds) in {time.perf_counter()-t0:.1f}s", flush=True)
    return df


def build_study_d_panel() -> tuple[pd.DataFrame, pl.DataFrame]:
    """Assemble strictly causal 2020-2024 CB-issuer daily panel aligned with stock outcomes & controls."""
    enforce_cb_date_cap()
    cb_df = build_or_load_pit_cb_panel()

    # Load truncated stock panel (2020-01..2024-12, zero pre-launch BSE rows)
    stk_cols = [
        "symbol", "date", "day_id", "open", "high", "low", "close", "volume", "amount",
        "prev_close", "reference_close", "factor", "ret1", "ret5", "vol20", "size_proxy",
        "size_group", "suspect_action", "hold_resid5", "board", "is_bse", "st_proxy",
        "ipo_age_days", "ipo_pre_2020", "sw_l1",
    ]
    stk_pl = load_truncated_panel(use_cache=True, columns=stk_cols).filter(~is_b_share_expr("symbol"))
    assert_le_2024(stk_pl, "study_d_stock_panel", "date")

    # Compute strictly causal RV60 (annualized 60d realized vol <= t) and t+1 outcomes on stock panel
    stk_pl = (
        stk_pl.sort(["symbol", "date"])
        .with_columns(
            (pl.col("ret1").cast(pl.Float64).rolling_std(60, min_samples=20).over("symbol") * math.sqrt(TRADING_DAYS_PER_YEAR_CN)).alias("rv60"),
            (pl.col("close").cast(pl.Float64) / pl.col("open").cast(pl.Float64) - 1.0).alias("ret_oc_today"),
            (pl.col("open").cast(pl.Float64) / pl.col("reference_close").cast(pl.Float64) - 1.0).alias("overnight_today"),
        )
        .with_columns(
            pl.col("day_id").shift(-1).over("symbol").alias("_next_day_id"),
            pl.col("date").shift(-1).over("symbol").alias("next_date"),
            pl.col("open").shift(-1).over("symbol").cast(pl.Float64).alias("next_open"),
            pl.col("high").shift(-1).over("symbol").cast(pl.Float64).alias("next_high"),
            pl.col("low").shift(-1).over("symbol").cast(pl.Float64).alias("next_low"),
            pl.col("close").shift(-1).over("symbol").cast(pl.Float64).alias("next_close"),
            pl.col("amount").shift(-1).over("symbol").cast(pl.Float64).alias("next_amount"),
            pl.col("reference_close").shift(-1).over("symbol").cast(pl.Float64).alias("next_ref_close"),
            pl.col("suspect_action").shift(-1).over("symbol").alias("next_suspect"),
            pl.col("st_proxy").shift(-1).over("symbol").alias("next_st"),
            pl.col("ipo_age_days").shift(-1).over("symbol").alias("next_ipo_age"),
            pl.col("ret_oc_today").shift(-1).over("symbol").alias("y_oc_next"),
            pl.col("overnight_today").shift(-1).over("symbol").alias("next_overnight_gap"),
            pl.col("ret1").shift(-1).over("symbol").cast(pl.Float64).alias("y_c2c_next"),
        )
        .with_columns(
            ((pl.col("_next_day_id") - pl.col("day_id")) == 1).fill_null(False).alias("next_is_contig")
        )
    )

    # Keep only stocks that ever appear as a CB underlying (fast slim pandas merge!)
    cb_syms = sorted(cb_df["stock_symbol"].dropna().unique().tolist())
    stk_cb = stk_pl.filter(pl.col("symbol").is_in(cb_syms)).to_pandas()
    stk_cb["date"] = pd.to_datetime(stk_cb["date"])

    # Merge CB panel with underlying stock features on (stock_symbol, date)
    m = cb_df.merge(
        stk_cb.rename(columns={"symbol": "stock_symbol"}),
        on=["stock_symbol", "date"],
        how="inner",
    )
    m = m.sort_values(["bond_code", "date"]).reset_index(drop=True)

    # Compute fallback BS return-delta using causal RV60 (when sigma_imp didn't solve on day t)
    rv60_clip = np.clip(m["rv60"].fillna(m["vol20"] * math.sqrt(TRADING_DAYS_PER_YEAR_CN)).fillna(0.40).to_numpy(dtype=np.float64), 0.10, 2.00)
    bs_d_raw = m["bs_delta_ret"].to_numpy(dtype=np.float64)
    bs_d_full = bs_d_raw.copy()
    par_a = m["parity"].to_numpy(dtype=np.float64)
    cb_c = m["cb_close"].to_numpy(dtype=np.float64)
    mred_a = m["maturity_redemption"].to_numpy(dtype=np.float64)
    t_a = m["t_years"].to_numpy(dtype=np.float64)
    for idx in range(len(m)):
        if not np.isfinite(bs_d_full[idx]) and np.isfinite(par_a[idx]) and np.isfinite(cb_c[idx]) and cb_c[idx] > 0 and np.isfinite(t_a[idx]) and t_a[idx] > 0:
            dc = bs_call_delta(par_a[idx], mred_a[idx], t_a[idx], RF_OPTION_RATE, rv60_clip[idx])
            bs_d_full[idx] = float(np.clip((par_a[idx] / cb_c[idx]) * dc, 0.0, 1.5))
    m["bs_delta_ret_full"] = bs_d_full
    m["bs_solved"] = np.isfinite(m["sigma_imp"])

    # Compute lagged t-1 BS hedge ratios (strictly causal!)
    grp = m.groupby("bond_code", sort=False)
    m["delta_bs_lag1"] = grp["bs_delta_ret_full"].shift(1)
    m["bs_solved_lag1"] = grp["bs_solved"].shift(1).fillna(False).astype(bool)
    m["parity_lag1"] = grp["parity"].shift(1)
    m["call_prog_lag1"] = grp["call_progress"].shift(1)
    m["t_years_lag1"] = grp["t_years"].shift(1)
    m["cb_close_lag1"] = grp["cb_close"].shift(1)

    # Alternative hedge ratio: 60-day rolling OLS beta of cb_ret on stock ret1 ending strictly at t-1 (min_obs=30)
    def _roll_beta60_lag1(g: pd.DataFrame) -> pd.Series:
        x = g["ret1"].to_numpy(dtype=np.float64)
        y = g["cb_ret"].to_numpy(dtype=np.float64)
        ok = np.isfinite(x) & np.isfinite(y)
        n_g = len(g)
        out = np.full(n_g, np.nan, dtype=np.float64)
        for i in range(30, n_g):
            lo = max(0, i - 60)
            sl_ok = ok[lo:i]
            if sl_ok.sum() >= 30:
                xs = x[lo:i][sl_ok]
                ys = y[lo:i][sl_ok]
                vx = np.var(xs)
                if vx > 1e-10:
                    out[i] = float(np.clip(np.cov(xs, ys, ddof=0)[0, 1] / vx, 0.0, 1.5))
        return pd.Series(out, index=g.index)

    m["delta_roll60_lag1"] = grp.apply(_roll_beta60_lag1, include_groups=False).reset_index(level=0, drop=True)

    # Trailing 20d CB dollar volume for multi-CB issuer tie-breaking (strictly <= t)
    m["cb_amt20"] = grp["cb_amount"].transform(lambda s: s.rolling(20, min_periods=1).mean())

    # Compute CB->stock residual signals on day t
    m["r_res_bs"] = m["cb_ret"] - m["delta_bs_lag1"] * m["ret1"]
    m["r_res_roll60"] = m["cb_ret"] - m["delta_roll60_lag1"] * m["ret1"]

    # Collapse to 1 row per (stock_symbol, date): choose most liquid CB by causal cb_amt20 (tie-break bond_code)
    m = m.sort_values(["date", "stock_symbol", "cb_amt20", "bond_code"], ascending=[True, True, False, True])
    m = m.drop_duplicates(subset=["date", "stock_symbol"], keep="first").reset_index(drop=True)

    # Filter tradable CB & stock on day t and contiguous valid stock on day t+1
    # Exclude EXEC_v2 blocked open buys/sells on day t+1 (strictly cannot trade one-price or limit-up/down open)
    next_blk_buy = np.zeros(len(m), dtype=bool)
    next_blk_sell = np.zeros(len(m), dtype=bool)
    syms_a = m["stock_symbol"].to_numpy()
    ndts_a = m["next_date"].to_numpy()
    nop_a = m["next_open"].to_numpy(dtype=np.float64)
    nref_a = m["next_ref_close"].to_numpy(dtype=np.float64)
    nst_a = m["next_st"].fillna(False).to_numpy(dtype=bool)
    nage_a = m["next_ipo_age"].fillna(999.0).to_numpy(dtype=np.float64)
    npre_a = m["ipo_pre_2020"].fillna(True).to_numpy(dtype=bool)
    for idx in range(len(m)):
        if pd.isna(ndts_a[idx]) or not np.isfinite(nop_a[idx]) or not np.isfinite(nref_a[idx]):
            continue
        next_blk_buy[idx] = at_limit_exec_v2(
            str(syms_a[idx]), ndts_a[idx], nop_a[idx], nref_a[idx], up=True,
            is_st=bool(nst_a[idx]), ipo_age_days=float(nage_a[idx]), ipo_pre_2020=bool(npre_a[idx]),
        )
        next_blk_sell[idx] = at_limit_exec_v2(
            str(syms_a[idx]), ndts_a[idx], nop_a[idx], nref_a[idx], up=False,
            is_st=bool(nst_a[idx]), ipo_age_days=float(nage_a[idx]), ipo_pre_2020=bool(npre_a[idx]),
        )
    m["next_at_limit_buy"] = next_blk_buy
    m["next_at_limit_sell"] = next_blk_sell

    # Valid sample mask: active CB & stock quotes on day t, contiguous non-suspect day t+1, not at open limit
    valid = (
        (m["cb_volume"].fillna(0) > 0)
        & (m["amount"].fillna(0) > 0)
        & (~m["suspect_action"].fillna(True))
        & m["next_is_contig"]
        & (m["next_amount"].fillna(0) > 0)
        & (~m["next_suspect"].fillna(True))
        & (~m["next_at_limit_buy"])
        & (~m["next_at_limit_sell"])
        & m["y_oc_next"].notna()
        & m["r_res_bs"].notna()
        & m["ret1"].notna()
        & m["ret5"].notna()
        & m["next_overnight_gap"].notna()
        & m["sw_l1"].notna()
    )
    df = m[valid].copy().reset_index(drop=True)

    # Cross-sectional daily [1%, 99%] winsorization & rank normalization
    def _winsor(s: pd.Series) -> pd.Series:
        if len(s) < 10:
            return s
        lo, hi = s.quantile(0.01), s.quantile(0.99)
        return s.clip(lo, hi)

    df["r_res_bs_w"] = df.groupby("date", sort=False)["r_res_bs"].transform(_winsor)
    df["r_res_roll60_w"] = df.groupby("date", sort=False)["r_res_roll60"].transform(_winsor)
    df["r_res_bs_rank"] = df.groupby("date", sort=False)["r_res_bs"].transform(
        lambda s: (s.rank(method="average") - 1.0) / max(len(s) - 1, 1) - 0.5
    )

    # Eligible BS-solved subset matching B1 eligibility at t-1
    df["bs_eligible_lag1"] = (
        df["bs_solved_lag1"]
        & (df["parity_lag1"] >= 85.0)
        & (df["parity_lag1"] <= 125.0)
        & (df["call_prog_lag1"] < 0.5)
        & (df["t_years_lag1"] >= 0.5)
        & (df["cb_close_lag1"] <= 200.0)
    )

    # Attach 09:31..09:35 VWAP on day t+1 for mandatory VWAP5 lens (all 5 years 2020-2024!)
    m5_2021 = build_or_load_m5_vwap_2020_2021().select("symbol", "date", "m5_vwap")
    m5_2224 = pl.read_parquet(AUCTION_CACHE_PATH).select("symbol", "date", "m5_vwap")
    m5_all = pl.concat([m5_2021, m5_2224], how="vertical").unique(subset=["symbol", "date"], keep="last")
    assert_le_2024(m5_all, "study_d_m5_vwap_all", "date")
    m5_pd = m5_all.filter(pl.col("symbol").is_in(cb_syms)).to_pandas()
    m5_pd["date"] = pd.to_datetime(m5_pd["date"])
    m5_pd = m5_pd.rename(columns={"symbol": "stock_symbol", "date": "next_date", "m5_vwap": "next_m5_vwap"})
    df["next_date"] = pd.to_datetime(df["next_date"])
    df = df.merge(m5_pd, on=["stock_symbol", "next_date"], how="left")
    df["y_vwap5_to_close_next"] = np.where(
        np.isfinite(df["next_m5_vwap"]) & (df["next_m5_vwap"] > 0.0),
        df["next_close"] / df["next_m5_vwap"] - 1.0,
        df["y_oc_next"],
    )
    df["year"] = df["date"].dt.year
    assert_le_2024(df, "study_d_final_panel", "date")
    del stk_pl, stk_cb, m, cb_df
    gc.collect()
    return df


# ---------------------------------------------------------------------------
# Economic Translation under EXEC_v2 (+ VWAP5 & NearLimit50) & Standing Benchmarks
# ---------------------------------------------------------------------------

def run_economic_evaluation(
    df: pd.DataFrame,
    signal_sign: float,
) -> dict[str, Any]:
    """Evaluate BOTH:
    (1) 1-day open-to-close theoretical factor quintiles (gross & net of 15bp/side round-trip)
        showing exact intraday alpha magnitude & VWAP5 decay (noting A-share T+1 forbids same-day sell);
    (2) T+1-legal EXEC_v2 CB-issuer equity Module B sleeves (`M=20, h=5` and `h=1`, 2022–2024)
        under `EXEC_v2`, `EXEC_v2 + VWAP5`, and `EXEC_v2 + NearLimit50`, plus excess vs all 5
        standing benchmarks (`CSI300, CSI500, CSI1000, EW_Universe_Net, EW_MicroCap_Q1_Net`).
    """
    # Orientation: follow observed signal sign (if positive, long Q5; if negative, long Q1 — clearly labelled!)
    orient = 1.0 if signal_sign >= 0.0 else -1.0
    work = df.copy()
    work["oriented_sig"] = orient * work["r_res_bs_w"]

    # (1) Daily Q5-Q1 open-to-close and VWAP5-to-close factor returns (2020-2024)
    q_rows = []
    for dt_val, g in work.groupby("date", sort=True):
        if len(g) < 25:
            continue
        rk = g["oriented_sig"].rank(pct=True)
        top = g[rk >= 0.80]
        bot = g[rk <= 0.20]
        q_rows.append(
            {
                "date": dt_val,
                "n": len(g),
                "q5_oc": float(top["y_oc_next"].mean()),
                "q1_oc": float(bot["y_oc_next"].mean()),
                "ew_oc": float(g["y_oc_next"].mean()),
                "ls_oc": float(top["y_oc_next"].mean() - bot["y_oc_next"].mean()),
                "q5_vwap5": float(top["y_vwap5_to_close_next"].mean()),
                "q1_vwap5": float(bot["y_vwap5_to_close_next"].mean()),
                "ls_vwap5": float(top["y_vwap5_to_close_next"].mean() - bot["y_vwap5_to_close_next"].mean()),
            }
        )
    qdf = pd.DataFrame(q_rows)
    q_summary = {}
    for col in ("q5_oc", "q1_oc", "ew_oc", "ls_oc", "q5_vwap5", "ls_vwap5"):
        nw = newey_west_mean(qdf[col].to_numpy(dtype=np.float64), lag=6)
        q_summary[col] = {
            "mean_bp_day": float(nw["mean"] * 1e4),
            "ann_pct": float(nw["mean"] * TRADING_DAYS_PER_YEAR_CN * 100.0),
            "hac6_t": float(nw["t"]),
            "n_days": int(nw["n"]),
        }

    # (2) T+1-legal EXEC_v2 CB-issuer Module B sleeve (`2022-2024`, M=20, h=5 and h=1)
    # Compare CB_Lead_D alone, L1_on_CB_issuers, and 50/50 blend (L1 + CB_Lead_D) on CB issuers!
    mkt_cols = [
        "symbol", "date", "day_id", "open", "high", "low", "close", "amount",
        "prev_close", "factor", "vol20", "size_proxy", "size_group", "suspect_action",
        "is_bse", "st_proxy", "ipo_age_days", "ipo_pre_2020",
    ]
    panel_w = trim_panel_to_work_window(
        load_truncated_panel(use_cache=True, columns=mkt_cols),
        dt.date(2021, 11, 1),
    )
    gc.collect()
    prepared = prepare_market(panel_w)
    dates, sid, _ = prepared
    sg_full = build_causal_sg_map(panel_w, sid, ex_bse=False)
    sg_ex = build_causal_sg_map(panel_w, sid, ex_bse=True)
    auc_df = pl.read_parquet(AUCTION_CACHE_PATH, columns=["symbol", "date", "m5_vwap"])
    aux = build_exec_v2_aux_arrays(panel_w, dates, sid, auc_df=auc_df)
    del panel_w, auc_df
    gc.collect()

    # Build 2022-2024 prediction DataFrames on CB issuers
    d22 = pl.from_pandas(
        work[(work["date"] >= pd.Timestamp(TEST_START)) & (work["date"] <= pd.Timestamp(TEST_END))][
            ["date", "stock_symbol", "oriented_sig"]
        ].rename(columns={"stock_symbol": "symbol", "oriented_sig": "prediction"})
    ).with_columns(pl.col("date").cast(pl.Date), pl.col("prediction").cast(pl.Float64))
    assert_le_2024(d22, "study_d_pred22", "date")

    l1_pred = (
        pl.read_parquet(PREDS_DIR / "L1_expanding_M.parquet")
        .filter((pl.col("date") >= pl.lit(TEST_START)) & (pl.col("date") <= pl.lit(TEST_END)))
        .select("date", "symbol", pl.col("prediction").cast(pl.Float64).alias("l1_pred"))
    )
    # Restrict L1 to exact same CB-issuer-days for fair comparison + 50/50 rank blend
    cb_l1 = (
        d22.join(l1_pred, on=["date", "symbol"], how="inner")
        .with_columns(
            ((pl.col("prediction").rank().over("date") - 1.0) / (pl.col("prediction").count().over("date").clip(lower_bound=2) - 1.0) - 0.5).alias("_rd"),
            ((pl.col("l1_pred").rank().over("date") - 1.0) / (pl.col("l1_pred").count().over("date").clip(lower_bound=2) - 1.0) - 0.5).alias("_rl1"),
        )
        .with_columns((0.5 * pl.col("_rd") + 0.5 * pl.col("_rl1")).alias("blend_pred"))
    )

    sleeves = [
        ("D_Lead_H1_M20", d22, LoserExitPolicy(m=20, h=1, exit_mode="percentile", exit_q=0.50, capital=1e6)),
        ("D_Lead_H5_M20", d22, LoserExitPolicy(m=20, h=5, exit_mode="percentile", exit_q=0.30, capital=1e6)),
        ("L1_CB_H5_M20", cb_l1.select("date", "symbol", pl.col("l1_pred").alias("prediction")), LoserExitPolicy(m=20, h=5, exit_mode="percentile", exit_q=0.30, capital=1e6)),
        ("L1_plus_D_H5_M20", cb_l1.select("date", "symbol", pl.col("blend_pred").alias("prediction")), LoserExitPolicy(m=20, h=5, exit_mode="percentile", exit_q=0.30, capital=1e6)),
    ]
    exec_modes = [
        ("EXEC_v2", EXEC_V2_DEFAULT),
        ("EXEC_v2_VWAP5", EXEC_V2_VWAP5),
        ("EXEC_v2_NearLimit50", EXEC_V2_NEARLIMIT50),
    ]

    # Load standing benchmarks from E048 (CSI300/500/1000, EW_Universe_Net, EW_MicroCap_Q1_Net)
    bench_json_path = REFRAME_ROOT / "l7" / "nnopt" / "results" / "bench_decay.json"
    bench_meta = json.loads(bench_json_path.read_text(encoding="utf-8")) if bench_json_path.exists() else {}

    ledger_rows: dict[str, Any] = {}
    for s_name, s_pdf, pol in sleeves:
        sig_f = precompute_signals_map(s_pdf, sid)
        sig_e = precompute_signals_map(s_pdf.filter(~is_bse_expr("symbol")), sid)
        for m_name, base_cfg in exec_modes:
            df_f, st_f = run_exec_v2_ledger(prepared, sig_f, sg_full, pol, cfg=base_cfg, aux=aux)
            df_e, st_e = run_exec_v2_ledger(prepared, sig_e, sg_ex, pol, cfg=base_cfg, aux=aux)
            df_f = df_f[(df_f["date"] >= pd.Timestamp(TEST_START)) & (df_f["date"] <= pd.Timestamp(TEST_END))].reset_index(drop=True)
            df_e = df_e[(df_e["date"] >= pd.Timestamp(TEST_START)) & (df_e["date"] <= pd.Timestamp(TEST_END))].reset_index(drop=True)
            lenses = {r["lens"]: r for r in summarize_three_lens_returns(df_f, df_e, variant=f"{s_name}_{m_name}")}
            ledger_rows[f"{s_name}__{m_name}"] = {
                "lenses": lenses,
                "ann_turnover": float(st_f["annual_turnover"]),
                "total_fee": float(st_f["total_fee"]),
                "stale_positions": int(st_f["stale_positions"]),
                "blocked_buy": int(st_f["blocked_buy"]),
                "blocked_sell": int(st_f["blocked_sell"]),
            }

    # Orthogonality vs L1_expanding_M on 2022-2024 (daily orthogonal RankIC on y_oc_next & hold_resid5)
    orth_df = (
        pl.from_pandas(
            work[(work["date"] >= pd.Timestamp(TEST_START)) & (work["date"] <= pd.Timestamp(TEST_END))][
                ["date", "stock_symbol", "r_res_bs_w", "y_oc_next", "hold_resid5"]
            ].rename(columns={"stock_symbol": "symbol"})
        )
        .with_columns(pl.col("date").cast(pl.Date))
        .join(l1_pred, on=["date", "symbol"], how="inner")
    )
    orth_stats: dict[str, Any] = {}
    for target in ("y_oc_next", "hold_resid5"):
        sub = orth_df.filter(
            pl.col("r_res_bs_w").is_finite() & pl.col("l1_pred").is_finite() & pl.col(target).is_finite()
        )
        raw_ic = daily_ic(sub["date"].to_list(), sub["r_res_bs_w"].to_numpy(), sub[target].to_numpy())["ic"].to_numpy()
        l1_ic = daily_ic(sub["date"].to_list(), sub["l1_pred"].to_numpy(), sub[target].to_numpy())["ic"].to_numpy()
        # Orthogonalize r_res_bs_w rank on l1_pred rank per day
        sub_pd = sub.to_pandas()
        o_ics = []
        corrs = []
        for _, g in sub_pd.groupby("date", sort=True):
            if len(g) < 20:
                continue
            rd = g["r_res_bs_w"].rank().to_numpy(dtype=np.float64)
            rl = g["l1_pred"].rank().to_numpy(dtype=np.float64)
            ry = g[target].rank().to_numpy(dtype=np.float64)
            rd = rd - rd.mean()
            rl = rl - rl.mean()
            corrs.append(float(np.corrcoef(rd, rl)[0, 1]))
            b_ol = float(np.dot(rd, rl) / max(np.dot(rl, rl), 1e-12))
            resid_d = rd - b_ol * rl
            if np.std(resid_d) > 1e-12 and np.std(ry) > 1e-12:
                o_ics.append(float(np.corrcoef(resid_d, ry)[0, 1]))
        nw_raw = newey_west_mean(raw_ic, lag=6)
        nw_l1 = newey_west_mean(l1_ic, lag=6)
        nw_orth = newey_west_mean(np.asarray(o_ics, dtype=np.float64), lag=6)
        orth_stats[target] = {
            "raw_d_ic": float(nw_raw["mean"]),
            "raw_d_t": float(nw_raw["t"]),
            "l1_ic": float(nw_l1["mean"]),
            "l1_t": float(nw_l1["t"]),
            "orth_d_given_l1_ic": float(nw_orth["mean"]),
            "orth_d_given_l1_t": float(nw_orth["t"]),
            "mean_rank_corr_d_l1": float(np.mean(corrs)) if corrs else float("nan"),
        }

    return {
        "signal_orientation": "+1 (long high CB residual)" if orient > 0 else "-1 (long low CB residual / contrarian)",
        "intraday_quintiles_2020_2024": q_summary,
        "exec_v2_ledgers_2022_2024": ledger_rows,
        "orthogonality_vs_l1_2022_2024": orth_stats,
        "standing_benchmarks_2022_2024": bench_meta.get("benchmark_standalone", {}),
    }


# ---------------------------------------------------------------------------
# Report Writer (`REPORT_D.md`)
# ---------------------------------------------------------------------------

def _pct(x: float | None, digits: int = 2, signed: bool = False) -> str:
    if x is None or not np.isfinite(x):
        return "NA"
    return f"{x * 100.0:{'+' if signed else ''}.{digits}f}%"


def _num(x: float | None, digits: int = 2, signed: bool = False) -> str:
    if x is None or not np.isfinite(x):
        return "NA"
    return f"{x:{'+' if signed else ''}.{digits}f}"


def write_report_d(summary: dict[str, Any]) -> None:
    lines: list[str] = []
    verdict = summary["verdict"]
    lines.append("# L7 IND1 Part D (`I050` / `E051`) — CB→Stock Lead Study (`2020–2024`)")
    lines.append("")
    lines.append(f"> **Protocol (verbatim):** {PROTOCOL_SENTENCE}")
    lines.append("")
    lines.append(f"- **Verdict:** **`{verdict['status']}`** — {verdict['reason']}")
    lines.append(f"- **Pre-registration:** [`PREREG_D.md`](file:///D:/quant/research_reframe/l7/ind1/PREREG_D.md) (frozen before run; primary 1 of `m = 4` IND1 Holm primaries; Romano–Wolf stepdown across all 7 declared specs).")
    lines.append(f"- **Hard date cap:** `<= 2024-12-31` verified on ALL stock daily, minute (`2020–2024`), and CB loads (`cb_research.config.END = '2024-12-31'`). `D:\\quant\\qmt` untouched.")
    lines.append(f"- **Execution baseline:** Canonical **`EXEC_v2`** ([`common/exec_v2.py`](file:///D:/quant/research_reframe/common/exec_v2.py)) + mandatory `VWAP5` (`09:31–09:35`) and `NearLimit50` lenses.")
    lines.append(f"- **Sample (`2020–2024`):** `{summary['sample']['n_obs']:,}` stock-days across `{summary['sample']['n_days']:,}` trading days, `{summary['sample']['n_firms']}` CB-issuer stocks (`{summary['sample']['avg_daily_issuers']:.1f}`/day); BS implied vol solved cleanly at `t-1` on `{summary['sample']['bs_solved_rate']*100:.1f}%` of obs (fallback causal `RV60(t-1)` on remaining `{100-summary['sample']['bs_solved_rate']*100:.1f}%`).")
    lines.append(f"- **Compute / Resources:** CPU-only (`POLARS_MAX_THREADS=10`), elapsed `{summary['meta']['elapsed_sec']:.1f}s`, peak RSS `{summary['meta']['peak_rss_gib']:.2f} GiB`.")
    lines.append("")

    # 1. Open with Economic Returns Table (per reporting standard: open reports with three-lens + per-year returns table!)
    econ = summary["economic"]
    lines.append("## 1. Economic Translation under `EXEC_v2` (+ Mandatory `VWAP5` & `NearLimit50` Lenses, `2022–2024`)")
    lines.append("")
    lines.append("> **A-Share T+1 Settlement Note:** Because China A-shares prohibit same-day (`T+0`) selling of stocks bought at `t+1 open`, a 1-day open-to-close signal can only be traded directly via T+1-legal holding periods (`h >= 1` open-to-next-open, e.g., `D_Lead_H1_M20` / `D_Lead_H5_M20`), or as an intraday timing overlay on existing inventory. Both the theoretical 1-day open-to-close quintiles (`2020–2024`) and T+1-legal `EXEC_v2` ledgers (`2022–2024`, 1M RMB, 242d annualisation) are reported below.")
    lines.append("")
    lines.append(f"- **Signal orientation used in economic sleeves:** `{econ['signal_orientation']}`.")
    lines.append("")
    lines.append("### 1.1 T+1-Legal `EXEC_v2` CB-Issuer Equity Sleeves (`2022–2024`, `M=20`, 1M RMB)")
    lines.append("")
    lines.append("| Sleeve | Exec Spec / Lens | Full LogG / MDD / Cal | ex-BSE LogG / MDD / Cal | ex-ep LogG / MDD / Cal | 2022 | 2023 | 2024 | Ann.TO |")
    lines.append("|---|---|---|---|---|---:|---:|---:|---:|")
    led = econ["exec_v2_ledgers_2022_2024"]
    for s_name in ("D_Lead_H1_M20", "D_Lead_H5_M20", "L1_CB_H5_M20", "L1_plus_D_H5_M20"):
        for m_name in ("EXEC_v2", "EXEC_v2_VWAP5", "EXEC_v2_NearLimit50"):
            rec = led[f"{s_name}__{m_name}"]
            lf, le, lx = rec["lenses"]["Full"], rec["lenses"]["ex-BSE"], rec["lenses"]["ex-2024-09..11"]
            lines.append(
                f"| `{s_name}` | `{m_name}` "
                f"| {_pct(lf['log_growth'], signed=True)} / {_pct(lf['max_drawdown'])} / {_num(lf['calmar'], signed=True)} "
                f"| {_pct(le['log_growth'], signed=True)} / {_pct(le['max_drawdown'])} / {_num(le['calmar'], signed=True)} "
                f"| {_pct(lx['log_growth'], signed=True)} / {_pct(lx['max_drawdown'])} / {_num(lx['calmar'], signed=True)} "
                f"| {_pct(rec['lenses']['2022']['log_growth'], signed=True)} "
                f"| {_pct(rec['lenses']['2023']['log_growth'], signed=True)} "
                f"| {_pct(rec['lenses']['2024']['log_growth'], signed=True)} "
                f"| {rec['ann_turnover']:.1f}x |"
            )
    lines.append("")
    lines.append("**Standing Benchmarks (`2022–2024`, 726d, from E048 `REPORT.md §8`):** `CSI300` Full `-7.58%` (`ex-ep -14.21%`, MDD `-36.1%`), `CSI500` Full `-8.37%` (`ex-ep -17.51%`, MDD `-39.5%`), `CSI1000` Full `-9.87%` (`ex-ep -21.25%`, MDD `-46.4%`), `EW_Universe_Net` Full `-0.39%` (`ex-ep -12.37%`, MDD `-32.7%`), `EW_MicroCap_Q1_Net` Full `+14.97%` (`ex-ep +1.26%`, MDD `-33.3%`).")
    lines.append("")

    lines.append("### 1.2 Theoretical 1-Day Open-to-Close & `VWAP5`-to-Close Quintiles (`2020–2024`, Gross Before T+1/Costs)")
    lines.append("")
    lines.append("| Portfolio (`2020–2024`) | Mean (bp/day) | Ann. Return (×242) | HAC6 t-stat | Days |")
    lines.append("|---|---:|---:|---:|---:|")
    qs = econ["intraday_quintiles_2020_2024"]
    for k, lbl in [
        ("q5_oc", "Top Quintile (Q5) `open -> close`"),
        ("q1_oc", "Bottom Quintile (Q1) `open -> close`"),
        ("ew_oc", "CB-Issuer Equal-Weight `open -> close`"),
        ("ls_oc", "Long-Short (Q5 − Q1) `open -> close`"),
        ("q5_vwap5", "Top Quintile (Q5) `VWAP5 (09:31–35) -> close`"),
        ("ls_vwap5", "Long-Short (Q5 − Q1) `VWAP5 -> close`"),
    ]:
        r = qs[k]
        lines.append(f"| {lbl} | {r['mean_bp_day']:+.2f} bp | {r['ann_pct']:+.2f}% | {r['hac6_t']:+.2f} | {r['n_days']:,} |")
    lines.append("")

    # 2. Primary Regression & Pass-Rule Checklist
    lines.append("## 2. Primary Test & Pass-Rule Audit (`D_Primary`: T+1 Open-to-Close, Two-Way Clustered SEs)")
    lines.append("")
    p_res = summary["primary"]
    lines.append("| Check | Estimate (`β_D`) | Two-Way SE | Two-Way `t` | Day SE / Firm SE | `p` (2-sided) | `N` (Days / Firms) | Pass Criterion |")
    lines.append("|---|---:|---:|---:|---|---:|---|---|")
    for lbl, r, crit in [
        ("**Primary (`2020–2024` Full)**", p_res["full"], "Requires `|t| > 3.0`"),
        ("Lens: `ex-BSE`", p_res["ex_bse"], "Same sign, `|t| > 2.0`"),
        ("Lens: `ex-2024-09..11`", p_res["ex_ep"], "Same sign, `|t| > 2.0`"),
        ("Exclusion: `ex-2021..2022` (`2020+23+24`)", p_res["ex_21_22"], "Same sign, `|t| > 2.0`"),
        ("Null Control: within-day shuffled `r_res(t)`", summary["diagnostics"]["null_shuffled"], "Must be null (`|t| < 2.0`)"),
    ]:
        lines.append(
            f"| {lbl} | {r['beta']:+.5f} | {r['se']:.5f} | **{r['t']:+.2f}** "
            f"| {r['se_day']:.5f} / {r['se_firm']:.5f} | {r['p']:.4g} "
            f"| {r['n']:,} ({r['n_days']} / {r['n_firms']}) | {crit} |"
        )
    lines.append("")

    lines.append("**Per-Year Consistency (`2020–2024`, Requires Same Sign in `>= 4/5` Years):**")
    lines.append("")
    lines.append("| Year | `β_D` (Primary) | Two-Way SE | Two-Way `t` | `p` | `N` (Days / Firms) | Control: `ret(t)` | Control: `overnight_gap(t+1)` |")
    lines.append("|---:|---:|---:|---:|---:|---|---:|---:|")
    for yr in ("2020", "2021", "2022", "2023", "2024"):
        r = p_res["by_year"][yr]
        lines.append(
            f"| {yr} | {r['beta']:+.5f} | {r['se']:.5f} | {r['t']:+.2f} | {r['p']:.4g} "
            f"| {r['n']:,} ({r['n_days']} / {r['n_firms']}) "
            f"| {r['all_betas'].get('ret1', float('nan')):+.4f} | {r['all_betas'].get('next_overnight_gap', float('nan')):+.4f} |"
        )
    lines.append("")

    # 3. Full Romano-Wolf Family (7 Declared Specs) + Overnight Decomposition
    lines.append("## 3. Full Romano–Wolf Stepdown Family (Total Declared Specs = `7`) & Microstructure Decomposition")
    lines.append("")
    lines.append("| # | Spec | Description | `β_D` | Two-Way SE | Two-Way `t` | Raw `p` | **RW Adj `p`** | `N` |")
    lines.append("|---:|---|---|---:|---:|---:|---:|---:|---:|")
    rw = summary["romano_wolf_p"]
    spec_desc = [
        ("D_Primary", "Primary: lagged BS `Δ_{t-1}`, T+1 open-to-close, winsorized"),
        ("D_Alt_RollBeta60", "Alt hedge: 60d rolling OLS `Δ_{t-1}`, T+1 open-to-close"),
        ("D_Alt_BS_SolvedOnly", "Restricted to clean BS-solved eligible CBs (`parity [85,125]`, `call<0.5`)"),
        ("D_Alt_RawUnwinsorized", "Unwinsorized raw `r_res(t)`, T+1 open-to-close"),
        ("D_Alt_RankSignal", "Cross-sectional rank `r_res(t) ∈ [-0.5, +0.5]`, T+1 open-to-close"),
        ("D_Alt_Hold5", "5-day horizon: outcome = `hold_resid5(t)` (`t+1 open -> t+6 open`)"),
        ("D_Secondary_CloseToClose", "**CONTAMINATED (close-noise lead):** outcome = T+1 `close -> close`"),
    ]
    for i, (sk, desc) in enumerate(spec_desc, 1):
        r = summary["family_specs"][sk]
        lines.append(
            f"| {i} | `{sk}` | {desc} | {r['beta']:+.5f} | {r['se']:.5f} | {r['t']:+.2f} | {r['p']:.4g} | **{rw[sk]:.4f}** | {r['n']:,} |"
        )
    lines.append("")

    # Overnight vs Open-to-Close decomposition (Gemini/Opus close-noise check!)
    ov = summary["diagnostics"]["overnight_gap_outcome"]
    c2c = summary["family_specs"]["D_Secondary_CloseToClose"]
    oc = summary["family_specs"]["D_Primary"]
    lines.append("### 3.1 Close-to-Close Contamination Audit (`Close→Close = Overnight Gap + Open→Close`)")
    lines.append("")
    lines.append(
        f"- **Close-to-Close (`D_Secondary_CloseToClose`, contaminated):** `β = {c2c['beta']:+.5f}`, two-way `t = {c2c['t']:+.2f}`"
    )
    lines.append(
        f"- **Overnight Gap (`t close -> t+1 open`, untradeable after `t` close without closing auction):** `β = {ov['beta']:+.5f}`, two-way `t = {ov['t']:+.2f}`"
    )
    lines.append(
        f"- **Open-to-Close (`D_Primary`, tradeable from `t+1 open`):** `β = {oc['beta']:+.5f}`, two-way `t = {oc['t']:+.2f}`"
    )
    lines.append("")

    # 4. Orthogonality vs L1_expanding_M (2022-2024)
    lines.append("## 4. Orthogonality vs `L1_expanding_M` (`2022–2024` CB-Issuer Subset)")
    lines.append("")
    lines.append("| Target (`2022–2024`) | Raw `r_res` RankIC (`t`) | `L1` RankIC (`t`) | **Orthogonal `r_res ⊥ L1` RankIC (`t`)** | Mean `corr(r_res, L1)` |")
    lines.append("|---|---:|---:|---:|---:|")
    for tgt, lbl in [("y_oc_next", "T+1 `open -> close`"), ("hold_resid5", "`hold_resid5` (`5d`)")]:
        o = econ["orthogonality_vs_l1_2022_2024"][tgt]
        lines.append(
            f"| {lbl} | {o['raw_d_ic']:+.4f} ({o['raw_d_t']:+.2f}) | {o['l1_ic']:+.4f} ({o['l1_t']:+.2f}) "
            f"| **{o['orth_d_given_l1_ic']:+.4f} ({o['orth_d_given_l1_t']:+.2f})** | {o['mean_rank_corr_d_l1']:+.3f} |"
        )
    lines.append("")
    lines.append("---")
    lines.append(f"*Generated by [`study_d.py`](file:///D:/quant/research_reframe/l7/ind1/study_d.py); machine-readable summary at [`study_d_summary.json`](file:///D:/quant/research_reframe/l7/ind1/results/study_d_summary.json).*")

    REPORT_D_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    enforce_cb_date_cap()

    df = build_study_d_panel()
    print(f"[IND1-D] Built CB-issuer panel: {len(df):,} obs, {df['date'].nunique()} days, {df['stock_symbol'].nunique()} stocks.", flush=True)

    controls_oc = ["ret1", "ret5", "next_overnight_gap"]
    controls_c2c = ["ret1", "ret5"]

    # Primary & lens/year checks
    print("[IND1-D] Running two-way clustered FE regressions + Romano-Wolf family...", flush=True)
    p_full = twoway_fe_ols(df, "y_oc_next", ["r_res_bs_w", *controls_oc], return_day_scores=True)
    p_exbse = twoway_fe_ols(df[~df["is_bse"]], "y_oc_next", ["r_res_bs_w", *controls_oc])
    p_exep = twoway_fe_ols(
        df[~((df["date"] >= pd.Timestamp(EX_EPISODE_START)) & (df["date"] <= pd.Timestamp(EX_EPISODE_END)))],
        "y_oc_next",
        ["r_res_bs_w", *controls_oc],
    )
    p_ex2122 = twoway_fe_ols(df[~df["year"].isin([2021, 2022])], "y_oc_next", ["r_res_bs_w", *controls_oc])
    p_by_year = {
        str(yr): twoway_fe_ols(df[df["year"] == yr], "y_oc_next", ["r_res_bs_w", *controls_oc])
        for yr in (2020, 2021, 2022, 2023, 2024)
    }

    # All 7 declared specs for Romano-Wolf stepdown
    spec_runs = {
        "D_Primary": p_full,
        "D_Alt_RollBeta60": twoway_fe_ols(df, "y_oc_next", ["r_res_roll60_w", *controls_oc], return_day_scores=True),
        "D_Alt_BS_SolvedOnly": twoway_fe_ols(df[df["bs_eligible_lag1"]], "y_oc_next", ["r_res_bs_w", *controls_oc], return_day_scores=True),
        "D_Alt_RawUnwinsorized": twoway_fe_ols(df, "y_oc_next", ["r_res_bs", *controls_oc], return_day_scores=True),
        "D_Alt_RankSignal": twoway_fe_ols(df, "y_oc_next", ["r_res_bs_rank", *controls_oc], return_day_scores=True),
        "D_Alt_Hold5": twoway_fe_ols(df, "hold_resid5", ["r_res_bs_w", *controls_oc], return_day_scores=True),
        "D_Secondary_CloseToClose": twoway_fe_ols(df, "y_c2c_next", ["r_res_bs_w", *controls_c2c], return_day_scores=True),
    }

    spec_names = list(spec_runs.keys())
    rw_p = romano_wolf_stepdown_from_day_infl(
        spec_names,
        {k: v["t"] for k, v in spec_runs.items()},
        {k: (v["day_index"], v["day_infl"]) for k, v in spec_runs.items()},
        n_boot=1000,
        seed=SEED_D,
    )

    # Diagnostics: overnight gap outcome + within-day shuffled null control
    ov_res = twoway_fe_ols(df, "next_overnight_gap", ["r_res_bs_w", "ret1", "ret5"])
    rng_shuf = np.random.default_rng(SEED_D + 1)
    df_shuf = df.copy()
    df_shuf["r_res_shuf"] = df_shuf.groupby("date", sort=False)["r_res_bs_w"].transform(
        lambda s: rng_shuf.permutation(s.to_numpy())
    )
    shuf_res = twoway_fe_ols(df_shuf, "y_oc_next", ["r_res_shuf", *controls_oc])
    del df_shuf
    # Keep only slim columns needed for economic evaluation and free memory before ledgers
    econ_df = df[["date", "stock_symbol", "r_res_bs_w", "y_oc_next", "y_vwap5_to_close_next", "hold_resid5"]].copy()
    sample_info = {
        "n_obs": int(len(df)),
        "n_days": int(df["date"].nunique()),
        "n_firms": int(df["stock_symbol"].nunique()),
        "avg_daily_issuers": float(len(df) / max(df["date"].nunique(), 1)),
        "bs_solved_rate": float(df["bs_solved_lag1"].mean()),
        "bs_eligible_rate": float(df["bs_eligible_lag1"].mean()),
    }
    del df
    gc.collect()

    # Evaluate exact Pass Rule
    primary_sign = 1 if p_full["beta"] >= 0 else -1
    same_sign_years = sum(1 for y in ("2020", "2021", "2022", "2023", "2024") if (p_by_year[y]["beta"] * primary_sign > 0))
    c_t3 = abs(p_full["t"]) > 3.0
    c_yr4 = same_sign_years >= 4
    c_ex2122 = (p_ex2122["beta"] * primary_sign > 0) and (abs(p_ex2122["t"]) > 2.0)
    c_exbse = (p_exbse["beta"] * primary_sign > 0) and (abs(p_exbse["t"]) > 2.0)
    c_exep = (p_exep["beta"] * primary_sign > 0) and (abs(p_exep["t"]) > 2.0)
    passed = bool(c_t3 and c_yr4 and c_ex2122 and c_exbse and c_exep)

    verdict = {
        "status": "PASS_CANDIDATE" if passed else "FAIL",
        "primary_t_gt_3": c_t3,
        "same_sign_years": same_sign_years,
        "ge_4_of_5_years": c_yr4,
        "survives_ex_2021_2022": c_ex2122,
        "holds_ex_bse": c_exbse,
        "holds_ex_ep": c_exep,
        "reason": (
            f"Primary two-way t={p_full['t']:+.2f} ({'PASS' if c_t3 else 'FAIL'} >3), "
            f"{same_sign_years}/5 years same sign ({'PASS' if c_yr4 else 'FAIL'}), "
            f"ex-2021..22 t={p_ex2122['t']:+.2f} ({'PASS' if c_ex2122 else 'FAIL'}), "
            f"ex-BSE t={p_exbse['t']:+.2f} ({'PASS' if c_exbse else 'FAIL'}), "
            f"ex-ep t={p_exep['t']:+.2f} ({'PASS' if c_exep else 'FAIL'})."
        ),
    }

    # Economic translation under EXEC_v2 (+ mandatory VWAP5 & NearLimit50)
    print("[IND1-D] Running EXEC_v2 economic evaluation & L1 orthogonality...", flush=True)
    econ = run_economic_evaluation(econ_df, signal_sign=p_full["beta"])
    del econ_df
    gc.collect()

    def _strip_infl(d: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in d.items() if k not in ("day_index", "day_infl")}

    summary = {
        "meta": {
            "timestamp": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "max_date_read": IND1_MAX_DATE_STR,
            "elapsed_sec": float(time.perf_counter() - t0),
            "peak_rss_gib": float(tree_rss_gib()),
        },
        "sample": sample_info,
        "verdict": verdict,
        "primary": {
            "full": _strip_infl(p_full),
            "ex_bse": _strip_infl(p_exbse),
            "ex_ep": _strip_infl(p_exep),
            "ex_21_22": _strip_infl(p_ex2122),
            "by_year": {k: _strip_infl(v) for k, v in p_by_year.items()},
        },
        "family_specs": {k: _strip_infl(v) for k, v in spec_runs.items()},
        "romano_wolf_p": rw_p,
        "diagnostics": {
            "overnight_gap_outcome": _strip_infl(ov_res),
            "null_shuffled": _strip_infl(shuf_res),
        },
        "economic": econ,
    }

    STUDY_D_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    write_report_d(summary)
    print(f"[IND1-D] DONE in {time.perf_counter()-t0:.1f}s -> {REPORT_D_MD}", flush=True)
    print(f"[IND1-D] Verdict: {verdict['status']} | {verdict['reason']}", flush=True)


if __name__ == "__main__":
    main()
