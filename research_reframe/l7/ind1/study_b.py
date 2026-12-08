"""Portable CPU-only runner for L7 IND1 Part B (I048): CB-Implied Volatility (B1 -> B2 -> B3).

Authoritative spec: `research_reframe/l7_design/L7_IND1_SYNTHESIS_v0.2.md` §0 and §B
Pre-registration: `research_reframe/l7/ind1/PREREG_B.md`
Execution baseline: Canonical `EXEC_v2` (`research_reframe/common/exec_v2.py`) + mandatory
`VWAP5` (`09:31-09:35`) and `NearLimit50` lenses.

Portability guarantees:
- ZERO hardcoded `D:\\` paths; every input resolves through `research_reframe.common.paths.quant_root()`
  (`QUANT_DATA_ROOT` env var with local fallback).
- All thread caps read from env vars (default `6`).
- Every stage (B1, B2, B3) checkpoints cleanly to `--output-dir`.
- Hard date cap `<= 2024-12-31` asserted on every loaded frame.
"""
from __future__ import annotations

import argparse
import datetime as dt
import gc
import hashlib
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

# Configure CPU thread caps strictly from env vars (default 6) BEFORE numeric imports
_DEFAULT_THREADS = os.environ.get("IND1B_THREADS", "6")
os.environ.setdefault("POLARS_MAX_THREADS", _DEFAULT_THREADS)
os.environ.setdefault("OMP_NUM_THREADS", _DEFAULT_THREADS)
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_MAX_THREADS", "1")

import numpy as np
import pandas as pd
import polars as pl
from scipy import stats as sp_stats

from research_reframe.common.config import EX_EPISODE_END, EX_EPISODE_START, MAX_ALLOWED_DATE, assert_max_date_le_2024
from research_reframe.common.data import is_b_share_expr, is_bse_expr
from research_reframe.common.exec_v2 import (
    BSE_LAUNCH_DATE,
    CHINEXT_20PCT_DATE,
    MAIN_REG_IPO_DATE,
    is_bse_sym,
)
from research_reframe.common.paths import quant_root
from research_reframe.common.report import TRADING_DAYS_PER_YEAR_CN
from research_reframe.common.stats import holm_adjust, newey_west_mean
from research_reframe.l7.ind1.cb_pricer import (
    DEFAULT_COUPONS,
    DEFAULT_MATURITY_REDEMPTION,
    PRIMARY_FLOOR_RATE,
    RF_OPTION_RATE,
    compute_bond_floor,
    parse_coupon_schedule,
    parse_maturity_redemption,
    solve_bs_implied_vol,
)
from research_reframe.l7.ind1.date_guard import IND1_MAX_DATE, IND1_MAX_DATE_STR, assert_le_2024
from research_reframe.l7.rearview.exits import (
    LENS_EXEC_V2,
    LENS_NEARLIMIT50,
    LENS_VWAP5,
    ExecLens,
    ExitSpec,
    MarketMatrices,
    simulate_portfolio,
)
from research_reframe.l7.rearview.stats_utils import (
    hac_mean_t,
    romano_wolf_stepdown_stationary,
    summarize_by_lenses,
    summarize_return_curve,
)

PROTOCOL_SENTENCE: str = (
    "2022–2024 is used as a development set, but 44 prior results on this period were visible "
    "to the architect, so it is not a blind validation of those earlier conclusions."
)
SEED_B: int = 2026120848
MIN_ELIG_CBS_PER_DAY: int = 15
EMBARGO_SESSIONS: int = 10  # h (5) + 5

# Prior IND1 primary results for final m=4 Holm-Bonferroni across {B-a, B-c, C, D}:
# - C (E052, FAIL_CLOSED): discovery t = +2.08 (two-sided p = 0.0376), replication t = +1.49 (p = 0.1362)
# - D (E051, PASS_CANDIDATE): primary t = +4.03 (two-sided p = 5.66e-5)
PRIOR_IND1_PRIMARIES: dict[str, dict[str, Any]] = {
    "C_E052_ThemeContagion": {"t": 2.08, "p": 0.0376, "status": "FAIL_CLOSED"},
    "D_E051_CBStockLead": {"t": 4.03, "p": 5.66e-5, "status": "PASS_CANDIDATE_FEATURE_ONLY"},
}


# ---------------------------------------------------------------------------
# Portable Path Resolver (ZERO hardcoded D:\ paths!)
# ---------------------------------------------------------------------------

def resolve_ind1_b_paths(data_root: Path | None = None) -> dict[str, Path]:
    """Resolve every IND1-B input path relative to `QUANT_DATA_ROOT` (via `common.paths.quant_root`)."""
    root = Path(data_root) if data_root is not None else quant_root()
    reframe = root / "research_reframe"
    cache_dir = reframe / "data" / "cache"

    # Pick newest `common_trunc_panel_v2_no_prebse` cached stock panel parquet if present
    stock_panel_path: Path | None = None
    if cache_dir.exists():
        cands: list[tuple[float, Path]] = []
        for meta_p in sorted(cache_dir.glob("panel_trunc_2024-12-31_*.meta.json")):
            try:
                meta = json.loads(meta_p.read_text(encoding="utf-8"))
                if meta.get("schema_version") == "common_trunc_panel_v2_no_prebse":
                    pq = meta_p.with_name(meta_p.name.replace(".meta.json", ".parquet"))
                    if pq.exists():
                        cands.append((pq.stat().st_mtime, pq))
            except Exception:
                continue
        if cands:
            cands.sort(key=lambda x: -x[0])
            stock_panel_path = cands[0][1]
    if stock_panel_path is None:
        stock_panel_path = cache_dir / "panel_trunc_2024-12-31_2f47f427f8ef.parquet"

    return {
        "root": root,
        "prereg_b": Path(__file__).resolve().parent / "PREREG_B.md",
        "pit_cb_panel": reframe / "l7" / "ind1" / "results" / "pit_cb_panel_2020_2024.parquet",
        "stock_panel": stock_panel_path,
        "l1_preds": reframe / "l7" / "nnopt" / "results" / "preds" / "L1_expanding_M.parquet",
        "open_auction_22_24": reframe / "l7" / "ind1" / "results" / "open_auction_2022_2024.parquet",
        "m5_vwap_20_21": reframe / "l7" / "ind1" / "results" / "m5_vwap_2020_2021.parquet",
        "bond_terms_dir": root / "cb_quant_db" / "data" / "parquet" / "bond_terms",
        "eastmoney_val_dir": root / "cb_quant_db" / "data" / "eastmoney_valuation",
        "index_daily_dir": root / "cb_quant_db" / "data" / "parquet" / "index_daily" / "source=pytdxdata",
    }


def _assert_date_range(start_date: dt.date, end_date: dt.date) -> None:
    if end_date > MAX_ALLOWED_DATE:
        raise AssertionError(f"Forbidden end_date > {MAX_ALLOWED_DATE}: {end_date}")
    if start_date > end_date:
        raise ValueError(f"start_date {start_date} > end_date {end_date}")


# ---------------------------------------------------------------------------
# Pure Statistical & Signal Computation Helpers (shared with unit tests)
# ---------------------------------------------------------------------------

def cross_sectional_ols_residual(y: np.ndarray, X: np.ndarray, min_n: int = MIN_ELIG_CBS_PER_DAY) -> np.ndarray:
    """Strictly within-day OLS residual of `y` on `[1, X]` (NaN-safe, zero cross-day leakage)."""
    y_a = np.asarray(y, dtype=np.float64)
    X_a = np.asarray(X, dtype=np.float64)
    if X_a.ndim == 1:
        X_a = X_a[:, None]
    out = np.full(len(y_a), np.nan, dtype=np.float64)
    ok = np.isfinite(y_a) & np.all(np.isfinite(X_a), axis=1)
    n_ok = int(ok.sum())
    if n_ok < max(min_n, X_a.shape[1] + 3):
        return out
    yv = y_a[ok]
    A = np.column_stack([np.ones(n_ok, dtype=np.float64), X_a[ok]])
    coef, _, _, _ = np.linalg.lstsq(A, yv, rcond=None)
    out[ok] = yv - A @ coef
    return out


def compute_daily_b2_signals(
    df_cb: pd.DataFrame,
    *,
    sigma_col: str = "sigma_imp",
    min_n: int = MIN_ELIG_CBS_PER_DAY,
) -> pd.DataFrame:
    """Compute strictly within-day causal B2 signals (`sigma_imp_neut`, `abn_prem`, `neg_RV20`).

    Operates independently on each trading day `date` so future days `> t` can NEVER affect day `t`.
    Input `df_cb` must already be filtered to eligible CB-issuer rows (or will filter on `eligible_cb`).
    """
    sub = df_cb.copy()
    if "eligible_cb" in sub.columns:
        sub = sub[sub["eligible_cb"].astype(bool)].copy()
    sub = sub.sort_values(["date", "stock_symbol"]).reset_index(drop=True)

    # Aggregate multiple eligible CBs per issuer-day causally (equal-weight mean across bonds)
    agg_cols = [c for c in ("parity", "t_years", "issue_scale", "cb_close", "vol20", sigma_col) if c in sub.columns]
    extra_keep = [c for c in ("hold_resid5", "is_bse", "l1_pred", "sigma_imp_r4", "sigma_imp_r6", "sigma_imp_em") if c in sub.columns]

    # Precompute bond-level log/premium quantities BEFORE issuer aggregation
    sub["log_parity"] = np.where(sub["parity"] > 0.0, np.log(sub["parity"]), np.nan)
    sub["log_issue_scale"] = np.where(sub["issue_scale"] > 0.0, np.log(sub["issue_scale"]), np.nan)
    sub["cb_prem"] = np.where(sub["parity"] > 0.0, sub["cb_close"] / sub["parity"] - 1.0, np.nan)
    for sc in [sigma_col, "sigma_imp_r4", "sigma_imp_r6", "sigma_imp_em"]:
        if sc in sub.columns:
            sub[f"log_{sc}"] = np.where(sub[sc] > 0.0, np.log(sub[sc]), np.nan)

    mean_cols = [
        c for c in (
            "parity", "log_parity", "t_years", "issue_scale", "log_issue_scale", "cb_close", "cb_prem",
            "vol20", sigma_col, f"log_{sigma_col}",
            "log_sigma_imp_r4", "log_sigma_imp_r6", "log_sigma_imp_em",
            "hold_resid5", "l1_pred",
        )
        if c in sub.columns
    ]
    g_dict: dict[str, Any] = {c: "mean" for c in mean_cols}
    if "is_bse" in sub.columns:
        g_dict["is_bse"] = "max"
    g_dict["bond_code"] = "count"

    iss = sub.groupby(["date", "stock_symbol"], sort=True, as_index=False).agg(g_dict)
    iss = iss.rename(columns={"bond_code": "n_elig_bonds"})
    iss["neg_RV20"] = -iss["vol20"].astype(np.float64)

    # Strictly within-day cross-sectional regressions
    n = len(iss)
    sig_neut = np.full(n, np.nan, dtype=np.float64)
    sig_neut_r4 = np.full(n, np.nan, dtype=np.float64)
    sig_neut_r6 = np.full(n, np.nan, dtype=np.float64)
    sig_neut_em = np.full(n, np.nan, dtype=np.float64)
    abn_prem = np.full(n, np.nan, dtype=np.float64)

    for _, g_idx in iss.groupby("date", sort=False).groups.items():
        idx = np.asarray(g_idx, dtype=np.int64)
        X_iv = iss.loc[idx, ["log_parity", "t_years", "log_issue_scale", "vol20"]].to_numpy(dtype=np.float64)
        X_pr = iss.loc[idx, ["log_parity", "t_years"]].to_numpy(dtype=np.float64)

        sig_neut[idx] = cross_sectional_ols_residual(iss.loc[idx, f"log_{sigma_col}"].to_numpy(), X_iv, min_n=min_n)
        abn_prem[idx] = cross_sectional_ols_residual(iss.loc[idx, "cb_prem"].to_numpy(), X_pr, min_n=min_n)
        if "log_sigma_imp_r4" in iss.columns:
            sig_neut_r4[idx] = cross_sectional_ols_residual(iss.loc[idx, "log_sigma_imp_r4"].to_numpy(), X_iv, min_n=min_n)
        if "log_sigma_imp_r6" in iss.columns:
            sig_neut_r6[idx] = cross_sectional_ols_residual(iss.loc[idx, "log_sigma_imp_r6"].to_numpy(), X_iv, min_n=min_n)
        if "log_sigma_imp_em" in iss.columns:
            sig_neut_em[idx] = cross_sectional_ols_residual(iss.loc[idx, "log_sigma_imp_em"].to_numpy(), X_iv, min_n=min_n)

    iss["sigma_imp_neut"] = sig_neut
    iss["sigma_imp_neut_r4"] = sig_neut_r4
    iss["sigma_imp_neut_r6"] = sig_neut_r6
    iss["sigma_imp_neut_em"] = sig_neut_em
    iss["abn_prem"] = abn_prem

    # 5-day change in sigma_imp_neut (strictly causal per issuer)
    iss = iss.sort_values(["stock_symbol", "date"]).reset_index(drop=True)
    iss["delta5d_sigma_imp_neut"] = iss["sigma_imp_neut"] - iss.groupby("stock_symbol", sort=False)["sigma_imp_neut"].shift(5)
    iss = iss.sort_values(["date", "stock_symbol"]).reset_index(drop=True)
    return iss


def compute_daily_orthogonal_rank_ic(
    df: pd.DataFrame,
    signal_col: str,
    target_col: str,
    control_cols: list[str],
    *,
    min_n: int = MIN_ELIG_CBS_PER_DAY,
) -> pd.DataFrame:
    """Compute strictly within-day orthogonal RankIC of `signal_col` vs `target_col` net of `control_cols`.

    Returns DataFrame with columns `['date', 'ic', 'n']`.
    """
    need = list(dict.fromkeys(["date", signal_col, target_col, *control_cols]))
    sub = df[need].dropna().copy()
    rows: list[tuple[Any, float, int]] = []
    for d, g in sub.groupby("date", sort=True):
        m = len(g)
        if m < max(min_n, len(control_cols) + 5):
            continue
        r_sig = sp_stats.rankdata(g[signal_col].to_numpy(dtype=np.float64))
        r_tgt = sp_stats.rankdata(g[target_col].to_numpy(dtype=np.float64))
        r_sig = (r_sig - r_sig.mean()) / max(r_sig.std(), 1e-12)
        r_tgt = (r_tgt - r_tgt.mean()) / max(r_tgt.std(), 1e-12)
        if control_cols:
            C_list = []
            for cc in control_cols:
                rc = sp_stats.rankdata(g[cc].to_numpy(dtype=np.float64))
                rc = (rc - rc.mean()) / max(rc.std(), 1e-12)
                C_list.append(rc)
            A = np.column_stack([np.ones(m, dtype=np.float64), *C_list])
            coef, _, _, _ = np.linalg.lstsq(A, r_sig, rcond=None)
            resid = r_sig - A @ coef
            sd_r = float(resid.std())
            if sd_r <= 1e-9:
                continue
            r_use = resid / sd_r
        else:
            r_use = r_sig
        ic = float(np.mean(r_use * r_tgt))
        rows.append((d, ic, m))
    return pd.DataFrame(rows, columns=["date", "ic", "n"])


def summarize_ic_series(ic_df: pd.DataFrame, *, n_blocks: int = 5, embargo: int = EMBARGO_SESSIONS, lag: int = 6) -> dict[str, Any]:
    """Summarize daily IC series with HAC t-stat, purged 5-block sign consistency, ex-ep, & per-year."""
    if len(ic_df) == 0:
        return {"n_days": 0, "mean_ic": float("nan"), "hac_t": float("nan"), "hac_p": float("nan")}
    df = ic_df.sort_values("date").reset_index(drop=True)
    dates = pd.to_datetime(df["date"]).dt.date.tolist()
    vals = df["ic"].to_numpy(dtype=np.float64)
    full_h = hac_mean_t(vals, lag=lag)

    # Purged 5-block partition (dropping `embargo` sessions at internal block boundaries)
    n = len(vals)
    blocks: list[dict[str, Any]] = []
    if n >= n_blocks * 10:
        edges = np.linspace(0, n, n_blocks + 1, dtype=int)
        for b in range(n_blocks):
            i0 = int(edges[b]) + (embargo // 2 if b > 0 else 0)
            i1 = int(edges[b + 1]) - (embargo - embargo // 2 if b < n_blocks - 1 else 0)
            if i1 > i0 + 5:
                bh = hac_mean_t(vals[i0:i1], lag=min(lag, 4))
                blocks.append({
                    "block": b + 1,
                    "start": str(dates[i0]),
                    "end": str(dates[i1 - 1]),
                    "n_days": i1 - i0,
                    "mean_ic": round(float(bh["mean"]), 5),
                    "hac_t": round(float(bh["t"]), 3) if np.isfinite(bh["t"]) else None,
                })
    sign_full = 1 if full_h["mean"] >= 0 else -1
    same_sign_blocks = sum(1 for bk in blocks if (1 if bk["mean_ic"] >= 0 else -1) == sign_full)

    # ex-2024-09..11 lens
    m_exep = np.array([not (EX_EPISODE_START <= d <= EX_EPISODE_END) for d in dates], dtype=bool)
    exep_h = hac_mean_t(vals[m_exep], lag=lag) if m_exep.sum() >= 15 else {"mean": float("nan"), "t": float("nan"), "p": float("nan")}

    # Per-year
    per_yr: dict[str, Any] = {}
    for yr in sorted({d.year for d in dates}):
        m_y = np.array([d.year == yr for d in dates], dtype=bool)
        if m_y.sum() >= 10:
            yh = hac_mean_t(vals[m_y], lag=min(lag, 4))
            per_yr[str(yr)] = {
                "n_days": int(m_y.sum()),
                "mean_ic": round(float(yh["mean"]), 5),
                "hac_t": round(float(yh["t"]), 3) if np.isfinite(yh["t"]) else None,
            }

    return {
        "n_days": int(n),
        "mean_ic": round(float(full_h["mean"]), 5) if np.isfinite(full_h["mean"]) else None,
        "se_hac": round(float(full_h["se"]), 5) if np.isfinite(full_h["se"]) else None,
        "hac_t": round(float(full_h["t"]), 3) if np.isfinite(full_h["t"]) else None,
        "hac_p": round(float(full_h["p"]), 6) if np.isfinite(full_h["p"]) else None,
        "purged_blocks": blocks,
        "same_sign_blocks": int(same_sign_blocks),
        "n_blocks_eval": len(blocks),
        "ex_2024_09_11": {
            "n_days": int(m_exep.sum()),
            "mean_ic": round(float(exep_h["mean"]), 5) if np.isfinite(exep_h["mean"]) else None,
            "hac_t": round(float(exep_h["t"]), 3) if np.isfinite(exep_h["t"]) else None,
        },
        "per_year": per_yr,
    }


# ---------------------------------------------------------------------------
# Stage 1: B1 PIT Terms, {4%, 5%, 6%, Eastmoney} Solves, & Censoring Audit
# ---------------------------------------------------------------------------

def run_stage_b1(
    paths: dict[str, Path],
    out_dir: Path,
    start_date: dt.date,
    end_date: dt.date,
    *,
    skip_eastmoney_floor: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build or load B1 PIT CB table strictly within `[start_date, end_date]` (<= 2024-12-31)."""
    s1_pq = out_dir / "stage1_b1_cb_panel.parquet"
    s1_js = out_dir / "stage1_b1_audit.json"
    if s1_pq.exists() and s1_js.exists():
        print(f"[Stage B1] Loaded checkpoint {s1_pq}", flush=True)
        df = pd.read_parquet(s1_pq)
        assert_le_2024(df, "stage1_b1_checkpoint", "date")
        return df, json.loads(s1_js.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    print(f"[Stage B1] Loading PIT CB panel ({start_date}..{end_date})...", flush=True)
    assert paths["pit_cb_panel"].exists(), f"Missing PIT CB panel: {paths['pit_cb_panel']}"

    cb_pl = (
        pl.scan_parquet(paths["pit_cb_panel"])
        .with_columns(pl.col("date").cast(pl.Date))
        .filter((pl.col("date") >= pl.lit(start_date)) & (pl.col("date") <= pl.lit(end_date)))
        .collect(engine="streaming")
    )
    assert_le_2024(cb_pl, "b1_pit_cb_panel", "date")
    cb = cb_pl.to_pandas()
    cb["date"] = pd.to_datetime(cb["date"]).dt.date

    # Load prospectus coupon schedules from bond_terms (if present) for exact 4%/6% bond-floor sensitivity
    coupon_map: dict[str, tuple[float, ...]] = {}
    mat_red_map: dict[str, float] = {}
    bt_dir = paths["bond_terms_dir"]
    used_prospectus_coupons = False
    if bt_dir.exists():
        bt_files = sorted(bt_dir.rglob("*.parquet"))
        if bt_files:
            bt_df = (
                pl.scan_parquet(bt_files)
                .select("bond_code", "coupon_rate_desc", "redeem_clause")
                .drop_nulls(subset=["bond_code"])
                .unique(subset=["bond_code"], keep="last")
                .collect()
                .to_pandas()
            )
            for row in bt_df.itertuples(index=False):
                bc = str(row.bond_code)
                cs = parse_coupon_schedule(row.coupon_rate_desc)
                coupon_map[bc] = cs
                mat_red_map[bc] = parse_maturity_redemption(row.redeem_clause, cs)
            used_prospectus_coupons = True

    # Attach optional Eastmoney PUREBONDVALUE (strictly <= end_date <= 2024-12-31)
    em_dir = paths["eastmoney_val_dir"]
    em_available = False
    cb["em_pure_bond_value"] = np.nan
    if (not skip_eastmoney_floor) and em_dir.exists():
        em_files = sorted(em_dir.glob("*.parquet"))
        if em_files:
            # Restrict strictly to bond codes present in `cb` for speed & low RAM
            need_bcs = set(cb["bond_code"].astype(str).unique())
            em_keep_files = [f for f in em_files if f.stem in need_bcs]
            if em_keep_files:
                em_parts = []
                for f in em_keep_files:
                    try:
                        edf = (
                            pl.scan_parquet(f)
                            .select(
                                pl.lit(f.stem).alias("bond_code"),
                                pl.col("DATE").str.slice(0, 10).str.to_date("%Y-%m-%d", strict=False).alias("date"),
                                pl.col("PUREBONDVALUE").cast(pl.Float64).alias("em_pure_bond_value"),
                            )
                            .filter(
                                pl.col("date").is_not_null()
                                & (pl.col("date") >= pl.lit(start_date))
                                & (pl.col("date") <= pl.lit(end_date))
                            )
                            .collect()
                        )
                        if len(edf) > 0:
                            em_parts.append(edf)
                    except Exception:
                        continue
                if em_parts:
                    em_all = pl.concat(em_parts, how="vertical").unique(subset=["bond_code", "date"], keep="last")
                    assert_le_2024(em_all, "b1_eastmoney_purebondvalue", "date")
                    em_pd = em_all.to_pandas()
                    em_pd["date"] = pd.to_datetime(em_pd["date"]).dt.date
                    cb = cb.drop(columns=["em_pure_bond_value"]).merge(em_pd, on=["bond_code", "date"], how="left")
                    em_available = True

    # Eligible CB filter (§B1 exact 5 conditions)
    cb["eligible_cb"] = (
        (cb["parity"] >= 85.0)
        & (cb["parity"] <= 125.0)
        & (cb["call_progress"].fillna(0.0) < 0.5)
        & (cb["cb_close"] <= 200.0)
        & (cb["cb_close"] > 0.0)
        & (cb["t_years"] >= 0.5)
    )

    # Re-solve BS implied vol at r=4%, r=6%, and Eastmoney PUREBONDVALUE strictly on eligible rows
    n = len(cb)
    sig_r4 = np.full(n, np.nan, dtype=np.float64)
    sig_r6 = np.full(n, np.nan, dtype=np.float64)
    sig_em = np.full(n, np.nan, dtype=np.float64)
    bf_r4 = np.full(n, np.nan, dtype=np.float64)
    bf_r6 = np.full(n, np.nan, dtype=np.float64)

    elig_idx = np.flatnonzero(cb["eligible_cb"].to_numpy())
    bcs = cb["bond_code"].astype(str).to_numpy()
    t_arr = cb["t_years"].to_numpy(dtype=np.float64)
    c_arr = cb["cb_close"].to_numpy(dtype=np.float64)
    p_arr = cb["parity"].to_numpy(dtype=np.float64)
    mr_arr = cb["maturity_redemption"].to_numpy(dtype=np.float64)
    em_arr = cb["em_pure_bond_value"].to_numpy(dtype=np.float64)

    for idx in elig_idx:
        bc = bcs[idx]
        ty = t_arr[idx]
        cv = c_arr[idx]
        pv = p_arr[idx]
        cs = coupon_map.get(bc, DEFAULT_COUPONS)
        mr = mat_red_map.get(bc, float(mr_arr[idx]) if np.isfinite(mr_arr[idx]) else DEFAULT_MATURITY_REDEMPTION)
        f4 = compute_bond_floor(ty, cs, mr, discount_rate=0.04)
        f6 = compute_bond_floor(ty, cs, mr, discount_rate=0.06)
        bf_r4[idx] = f4
        bf_r6[idx] = f6
        sig_r4[idx] = solve_bs_implied_vol(cv, pv, f4, mr, ty, r_f=RF_OPTION_RATE)
        sig_r6[idx] = solve_bs_implied_vol(cv, pv, f6, mr, ty, r_f=RF_OPTION_RATE)
        if em_available and np.isfinite(em_arr[idx]) and em_arr[idx] > 0.0:
            sig_em[idx] = solve_bs_implied_vol(cv, pv, em_arr[idx], mr, ty, r_f=RF_OPTION_RATE)

    cb["bond_floor_r4"] = bf_r4
    cb["bond_floor_r6"] = bf_r6
    cb["sigma_imp_r4"] = sig_r4
    cb["sigma_imp_r6"] = sig_r6
    cb["sigma_imp_em"] = sig_em

    # Attach stock vol20, hold_resid5, is_bse from truncated stock panel strictly <= end_date
    stk_cols = ["symbol", "date", "vol20", "hold_resid5", "is_bse", "amount"]
    stk_pl = (
        pl.scan_parquet(paths["stock_panel"])
        .with_columns(pl.col("date").cast(pl.Date))
        .filter((pl.col("date") >= pl.lit(start_date)) & (pl.col("date") <= pl.lit(end_date)) & (~is_b_share_expr("symbol")))
        .select(stk_cols)
        .collect(engine="streaming")
    )
    assert_le_2024(stk_pl, "b1_stock_panel", "date")
    stk_pd = stk_pl.rename({"symbol": "stock_symbol"}).to_pandas()
    stk_pd["date"] = pd.to_datetime(stk_pd["date"]).dt.date
    cb = cb.merge(stk_pd, on=["stock_symbol", "date"], how="left")

    # Censoring / non-solve audit (§B1 mandatory: by year & by subsequent 5d return decile!)
    elig_df = cb[cb["eligible_cb"]].copy()
    elig_df["non_solve"] = ~np.isfinite(elig_df["sigma_imp"].to_numpy(dtype=np.float64))
    elig_df["year"] = [d.year for d in elig_df["date"]]

    by_year: dict[str, Any] = {}
    for yr, g in elig_df.groupby("year", sort=True):
        by_year[str(yr)] = {
            "n_elig_cb_days": int(len(g)),
            "n_non_solve": int(g["non_solve"].sum()),
            "non_solve_rate": round(float(g["non_solve"].mean()), 5),
            "r4_non_solve_rate": round(float((~np.isfinite(g["sigma_imp_r4"])).mean()), 5),
            "r6_non_solve_rate": round(float((~np.isfinite(g["sigma_imp_r6"])).mean()), 5),
        }

    # By subsequent 5-day return (`hold_resid5`) decile
    by_ret_decile: dict[str, Any] = {}
    hr_valid = elig_df[np.isfinite(elig_df["hold_resid5"])].copy()
    if len(hr_valid) >= 100:
        hr_valid["ret_decile"] = pd.qcut(hr_valid["hold_resid5"], q=10, labels=[f"D{i}" for i in range(1, 11)], duplicates="drop")
        for dec, g in hr_valid.groupby("ret_decile", observed=True):
            by_ret_decile[str(dec)] = {
                "n": int(len(g)),
                "mean_hold_resid5_bp": round(float(g["hold_resid5"].mean() * 1e4), 2),
                "non_solve_rate": round(float(g["non_solve"].mean()), 5),
            }

    audit_b1 = {
        "start_date": str(start_date),
        "end_date": str(end_date),
        "n_total_cb_days": int(len(cb)),
        "n_eligible_cb_days": int(len(elig_df)),
        "eligible_share": round(float(len(elig_df) / max(len(cb), 1)), 4),
        "overall_non_solve_rate_r5": round(float(elig_df["non_solve"].mean()), 5) if len(elig_df) else None,
        "used_prospectus_coupons": used_prospectus_coupons,
        "eastmoney_floor_available": em_available,
        "non_solve_by_year": by_year,
        "non_solve_by_hold_resid5_decile": by_ret_decile,
    }

    assert_le_2024(cb, "stage1_b1_out", "date")
    cb.to_parquet(s1_pq, index=False)
    s1_js.write_text(json.dumps(audit_b1, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Stage B1] Done in {time.perf_counter()-t0:.1f}s: elig={len(elig_df):,}/{len(cb):,}, non_solve={audit_b1['overall_non_solve_rate_r5']}", flush=True)
    return cb, audit_b1


# ---------------------------------------------------------------------------
# Stage 2: B2 Cross-Sectional Signals & Baselines
# ---------------------------------------------------------------------------

def run_stage_b2(
    cb_b1: pd.DataFrame,
    paths: dict[str, Path],
    out_dir: Path,
    start_date: dt.date,
    end_date: dt.date,
) -> pd.DataFrame:
    s2_pq = out_dir / "stage2_b2_signals.parquet"
    if s2_pq.exists():
        print(f"[Stage B2] Loaded checkpoint {s2_pq}", flush=True)
        df = pd.read_parquet(s2_pq)
        assert_le_2024(df, "stage2_b2_checkpoint", "date")
        return df

    t0 = time.perf_counter()
    print("[Stage B2] Computing daily cross-sectional sigma_imp_neut & baselines...", flush=True)
    # Attach L1_expanding_M predictions (2022-2024)
    l1_pl = (
        pl.scan_parquet(paths["l1_preds"])
        .with_columns(pl.col("date").cast(pl.Date))
        .filter((pl.col("date") >= pl.lit(start_date)) & (pl.col("date") <= pl.lit(end_date)))
        .select(pl.col("symbol").alias("stock_symbol"), "date", pl.col("prediction").cast(pl.Float64).alias("l1_pred"))
        .collect()
    )
    assert_le_2024(l1_pl, "b2_l1_preds", "date")
    l1_pd = l1_pl.to_pandas()
    l1_pd["date"] = pd.to_datetime(l1_pd["date"]).dt.date

    cb_m = cb_b1.merge(l1_pd, on=["stock_symbol", "date"], how="left")
    iss = compute_daily_b2_signals(cb_m, sigma_col="sigma_imp", min_n=MIN_ELIG_CBS_PER_DAY)
    assert_le_2024(iss, "stage2_b2_out", "date")
    iss.to_parquet(s2_pq, index=False)
    multi_share = float((iss["n_elig_bonds"] > 1).mean()) if len(iss) else 0.0
    print(f"[Stage B2] Done in {time.perf_counter()-t0:.1f}s: {len(iss):,} issuer-days (multi-bond share={multi_share:.3%})", flush=True)
    return iss


# ---------------------------------------------------------------------------
# Stage 3: B3 Tests (B-a Alpha + B-c EXEC_v2 Crash Filter + Controls + Holm m=4)
# ---------------------------------------------------------------------------

def _build_cb_sleeve_market_matrices(
    paths: dict[str, Path],
    symbols_keep: list[str],
    start_date: dt.date,
    end_date: dt.date,
) -> tuple[MarketMatrices, dict[str, int], dict[dt.date, int], np.ndarray]:
    """Build compact `(T, S_cb)` EXEC_v2 `MarketMatrices` strictly for CB-issuer stocks."""
    cols = [
        "symbol", "date", "open", "high", "low", "close", "factor", "reference_close",
        "vol20", "size_proxy", "amount", "st_proxy", "ipo_age_days", "ipo_pre_2020", "board",
    ]
    df = (
        pl.scan_parquet(paths["stock_panel"])
        .with_columns(pl.col("date").cast(pl.Date))
        .filter(
            (pl.col("date") >= pl.lit(start_date))
            & (pl.col("date") <= pl.lit(end_date))
            & pl.col("symbol").is_in(symbols_keep)
            & (pl.col("amount") > 0.0)
            & pl.col("close").is_finite()
        )
        .select([c for c in cols if c != "size_proxy"] + [pl.col("amount").alias("_amt")])
        .sort(["symbol", "date"])
        .with_columns(
            pl.col("_amt").rolling_mean(20, min_samples=1).over("symbol").alias("amount20"),
        )
        .collect(engine="streaming")
    )
    assert_le_2024(df, "b3_cb_sleeve_panel", "date")

    # Attach 09:31-09:35 m5_vwap
    m5_parts = []
    for k in ("m5_vwap_20_21", "open_auction_22_24"):
        p = paths[k]
        if p.exists():
            m5_parts.append(
                pl.scan_parquet(p)
                .with_columns(pl.col("date").cast(pl.Date))
                .filter((pl.col("date") >= pl.lit(start_date)) & (pl.col("date") <= pl.lit(end_date)) & pl.col("symbol").is_in(symbols_keep))
                .select("symbol", "date", pl.col("m5_vwap").cast(pl.Float32))
                .collect()
            )
    if m5_parts:
        m5_all = pl.concat(m5_parts, how="vertical").unique(subset=["symbol", "date"], keep="last")
        assert_le_2024(m5_all, "b3_m5_vwap", "date")
        df = df.join(m5_all, on=["symbol", "date"], how="left")
    else:
        df = df.with_columns(pl.lit(None, dtype=pl.Float32).alias("m5_vwap"))

    # Compute EXEC_v2 statutory limits cleanly
    is_uncapped = (
        (~pl.col("ipo_pre_2020").fill_null(True))
        & (
            ((pl.col("board") == "bse") & (pl.col("ipo_age_days") == 0))
            | ((pl.col("board") == "star") & (pl.col("ipo_age_days") < 5))
            | ((pl.col("board") == "chinext") & (pl.col("date") >= pl.lit(CHINEXT_20PCT_DATE)) & (pl.col("ipo_age_days") < 5))
            | ((pl.col("board") == "chinext") & (pl.col("date") < pl.lit(CHINEXT_20PCT_DATE)) & (pl.col("ipo_age_days") == 0))
            | ((pl.col("board") == "main") & (pl.col("date") >= pl.lit(MAIN_REG_IPO_DATE)) & (pl.col("ipo_age_days") < 5))
            | ((pl.col("board") == "main") & (pl.col("date") < pl.lit(MAIN_REG_IPO_DATE)) & (pl.col("ipo_age_days") == 0))
        )
    ).fill_null(False)
    lim_rate = (
        pl.when(is_uncapped)
        .then(pl.lit(None, dtype=pl.Float64))
        .when(pl.col("board") == "bse")
        .then(pl.when(pl.col("date") >= pl.lit(BSE_LAUNCH_DATE)).then(0.30).otherwise(None))
        .when(pl.col("board") == "star")
        .then(0.20)
        .when(pl.col("board") == "chinext")
        .then(pl.when(pl.col("date") >= pl.lit(CHINEXT_20PCT_DATE)).then(0.20).otherwise(0.10))
        .otherwise(pl.when(pl.col("st_proxy").fill_null(False)).then(0.05).otherwise(0.10))
    )
    df = df.with_columns(
        (pl.col("reference_close") * (1.0 + lim_rate)).round(2).alias("lim_up"),
        (pl.col("reference_close") * (1.0 - lim_rate)).round(2).alias("lim_dn"),
    ).with_columns(
        (pl.col("lim_up").is_not_null() & (pl.col("open") >= pl.col("lim_up") - 0.01 - 1e-6)).fill_null(False).alias("is_lu_open"),
        (pl.col("lim_dn").is_not_null() & (pl.col("open") <= pl.col("lim_dn") + 0.005)).fill_null(False).alias("is_ld_open"),
    )

    dates = sorted(df["date"].unique().to_list())
    symbols = sorted(df["symbol"].unique().to_list())
    T, S = len(dates), len(symbols)
    date_to_idx = {d: i for i, d in enumerate(dates)}
    sym_to_idx = {s: i for i, s in enumerate(symbols)}

    d_i = df["date"].replace_strict(date_to_idx).to_numpy()
    s_i = df["symbol"].replace_strict(sym_to_idx).to_numpy()

    def _f32(c: str) -> np.ndarray:
        a = np.full((T, S), np.nan, dtype=np.float32)
        a[d_i, s_i] = df[c].to_numpy().astype(np.float32, copy=False)
        return a

    def _bl(c: str) -> np.ndarray:
        a = np.zeros((T, S), dtype=bool)
        a[d_i, s_i] = df[c].fill_null(False).to_numpy()
        return a

    open_px = _f32("open")
    lim_up = _f32("lim_up")
    lim_dn = _f32("lim_dn")
    tradable = np.zeros((T, S), dtype=bool)
    tradable[d_i, s_i] = True
    mkt = MarketMatrices(
        dates=dates,
        date_ts=[pd.Timestamp(d) for d in dates],
        symbols=symbols,
        is_bse_sym_arr=np.array([is_bse_sym(s) for s in symbols], dtype=bool),
        open_px=open_px,
        high_px=_f32("high"),
        low_px=_f32("low"),
        close_px=_f32("close"),
        adj_factor=_f32("factor"),
        ref_close=_f32("reference_close"),
        lim_up=lim_up,
        lim_dn=lim_dn,
        vol20=_f32("vol20"),
        amt20=_f32("amount20"),
        m5_vwap=_f32("m5_vwap"),
        tradable=tradable,
        open_buy_blocked=_bl("is_lu_open"),
        open_sell_blocked=_bl("is_ld_open"),
        near_lim_up=np.isfinite(lim_up) & np.isfinite(open_px) & (open_px >= lim_up * 0.99),
        near_lim_dn=np.isfinite(lim_dn) & np.isfinite(open_px) & (open_px <= lim_dn * 1.01),
    )
    return mkt, sym_to_idx, date_to_idx, tradable


def _compute_full_book_cb_share(paths: dict[str, Path], cb_issuers_by_date: dict[dt.date, set[str]], start_date: dt.date, end_date: dt.date) -> dict[str, Any]:
    """Report how many Module B (M=100) L1_expanding_M positions are eligible CB issuers on 2022–2024."""
    l1 = (
        pl.scan_parquet(paths["l1_preds"])
        .with_columns(pl.col("date").cast(pl.Date))
        .filter((pl.col("date") >= pl.lit(start_date)) & (pl.col("date") <= pl.lit(end_date)))
        .sort(["date", "prediction"], descending=[False, True])
        .group_by("date", maintain_order=True)
        .head(100)
        .collect()
        .to_pandas()
    )
    if len(l1) == 0:
        return {"n_days": 0, "mean_cb_count_in_top100": 0.0, "mean_cb_share_in_top100": 0.0}
    l1["date"] = pd.to_datetime(l1["date"]).dt.date
    cnts = []
    for d, g in l1.groupby("date"):
        cset = cb_issuers_by_date.get(d, set())
        cnts.append(sum(1 for sym in g["symbol"] if sym in cset))
    arr = np.array(cnts, dtype=np.float64)
    return {
        "n_days": int(len(arr)),
        "mean_cb_count_in_top100": round(float(arr.mean()), 2),
        "median_cb_count_in_top100": round(float(np.median(arr)), 2),
        "mean_cb_share_in_top100": round(float(arr.mean() / 100.0), 4),
    }


def _eval_perm_chunk(args: tuple[Any, ...]) -> list[tuple[float, float, float, float]]:
    """Worker chunk for B=1000 same-count random exclusion null on CB-issuer sleeve."""
    mkt, day_candidates, day_k_excl, start_day, end_day, M_slots, exit_spec, lens, exclude_bse, seeds = args
    out: list[tuple[float, float, float, float]] = []
    dates_span = mkt.dates[start_day : end_day + 1]
    m_exep = np.array([not (EX_EPISODE_START <= d <= EX_EPISODE_END) for d in dates_span], dtype=bool)
    for seed in seeds:
        rng = np.random.default_rng(seed)
        picks: dict[int, list[int]] = {}
        for d, ranked_syms in day_candidates.items():
            k_ex = day_k_excl.get(d, 0)
            n_c = len(ranked_syms)
            if k_ex > 0 and n_c > k_ex:
                drop_set = set(rng.choice(n_c, size=k_ex, replace=False).tolist())
                rem = [s for idx_s, s in enumerate(ranked_syms) if idx_s not in drop_set]
            else:
                rem = ranked_syms
            picks[d] = rem[:M_slots]
        sim = simulate_portfolio(
            mkt, picks, start_day=start_day, end_day=end_day,
            N_slots=M_slots, exit_spec=exit_spec, lens=lens, exclude_bse=exclude_bse,
        )
        sf = summarize_return_curve(sim["dates"], sim["daily_ret"], lag=5)
        sx = summarize_return_curve(
            [dates_span[i] for i in np.flatnonzero(m_exep)],
            sim["daily_ret"][m_exep],
            lag=5,
        ) if m_exep.sum() >= 15 else {"log_growth_pct": float("nan"), "calmar": float("nan")}
        out.append((
            float(sf.get("log_growth_pct") or float("nan")),
            float(sf.get("calmar") if sf.get("calmar") is not None else float("nan")),
            float(sx.get("log_growth_pct") or float("nan")),
            float(sx.get("calmar") if sx.get("calmar") is not None else float("nan")),
        ))
    return out


def _load_standing_benchmarks_2022_2024(paths: dict[str, Path], dates: list[dt.date]) -> dict[str, Any]:
    """Load standing CSI300/500/1000 price indices strictly from `paths['index_daily_dir']` (`<= 2024-12-31`)."""
    out: dict[str, Any] = {}
    idx_dir = paths["index_daily_dir"]
    if not idx_dir.exists():
        return {"note": f"index_daily_dir absent at {idx_dir}"}
    files = sorted(idx_dir.rglob("*.parquet"))
    if not files:
        return {"note": f"no parquet files in {idx_dir}"}
    # Filter partition directories to year <= 2024 so >= 2025 files are never even opened
    kept_files: list[Path] = []
    for f in files:
        yr_bad = False
        for part in f.parts:
            if part.startswith("year="):
                try:
                    if int(part.split("=", 1)[1]) > 2024:
                        yr_bad = True
                except ValueError:
                    pass
        if not yr_bad:
            kept_files.append(f)
    if not kept_files:
        return {"note": "no <= 2024 index parquet files"}

    sym_map = {"sh000300": "CSI300", "sh000905": "CSI500", "sh000852": "CSI1000"}
    parts: list[pl.DataFrame] = []
    for f in kept_files:
        sc = pl.scan_parquet(f).collect_schema()
        dcol = "trading_date" if "trading_date" in sc else "date"
        q = (
            pl.scan_parquet(f)
            .filter(pl.col("symbol").is_in(list(sym_map.keys())))
            .select(
                pl.col("symbol").cast(pl.Utf8),
                pl.col(dcol).cast(pl.Date).alias("date"),
                pl.col("close").cast(pl.Float64),
            )
            .filter(pl.col("date") <= pl.lit(MAX_ALLOWED_DATE))
        )
        d_p = q.collect(engine="streaming")
        if len(d_p) > 0:
            parts.append(d_p)
    if not parts:
        return out
    all_idx = pl.concat(parts, how="vertical").unique(subset=["symbol", "date"], keep="last").sort(["symbol", "date"])
    assert_le_2024(all_idx, "standing_benchmarks_index_daily", "date")
    for sym, nm in sym_map.items():
        sub = all_idx.filter(pl.col("symbol") == sym).sort("date").with_columns(
            (pl.col("close") / pl.col("close").shift(1) - 1.0).alias("ret_c2c")
        ).to_pandas()
        if len(sub) == 0:
            continue
        sub["date"] = pd.to_datetime(sub["date"]).dt.date
        rmap = dict(zip(sub["date"], sub["ret_c2c"].fillna(0.0)))
        cov = [d for d in dates if d in rmap]
        if len(cov) >= 15:
            out[nm] = summarize_by_lenses(cov, np.array([rmap[d] for d in cov], dtype=np.float64), span="replication", lag=5)
    return out


def run_stage_b3(
    iss: pd.DataFrame,
    audit_b1: dict[str, Any],
    paths: dict[str, Path],
    out_dir: Path,
    start_date: dt.date,
    end_date: dt.date,
    *,
    b_perm: int = 1000,
    workers: int = 6,
) -> dict[str, Any]:
    """Execute B-a alpha tests, B-c EXEC_v2 crash filter + B=1000 random exclusion null, & Holm m=4."""
    t0 = time.perf_counter()
    print(f"[Stage B3] Running B-a alpha tests & B-c crash filter (B_perm={b_perm}, workers={workers})...", flush=True)

    df_sig = iss.copy()
    df_sig["date"] = pd.to_datetime(df_sig["date"]).dt.date
    df_sig["year"] = [d.year for d in df_sig["date"]]
    m_22_24 = df_sig["year"] >= 2022
    m_20_21 = df_sig["year"] <= 2021
    m_exbse = ~df_sig["is_bse"].fillna(False).astype(bool)

    # -----------------------------------------------------------------------
    # B-a: Alpha Tests (2022-2024 with L1 orth; 2020-2021 & 2020-2024 no-L1 orth)
    # -----------------------------------------------------------------------
    def _run_ba_slice(sub: pd.DataFrame, ctrl_cols: list[str], sig_col: str = "sigma_imp_neut") -> tuple[pd.DataFrame, dict[str, Any]]:
        ic_df = compute_daily_orthogonal_rank_ic(sub, sig_col, "hold_resid5", ctrl_cols, min_n=MIN_ELIG_CBS_PER_DAY)
        return ic_df, summarize_ic_series(ic_df, n_blocks=5, embargo=EMBARGO_SESSIONS, lag=6)

    # Primary B-a (2022-2024 net of -RV20, abn_prem, L1_expanding_M) + ex-BSE lens
    ic_ba_22_24, ba_22_24 = _run_ba_slice(df_sig[m_22_24], ["neg_RV20", "abn_prem", "l1_pred"], "sigma_imp_neut")
    _, ba_22_24_exbse = _run_ba_slice(df_sig[m_22_24 & m_exbse], ["neg_RV20", "abn_prem", "l1_pred"], "sigma_imp_neut")
    # 2020-2021 (no-L1 orth, reported separately per §B3) & 2020-2024 pooled no-L1 orth
    ic_ba_20_21, ba_20_21 = _run_ba_slice(df_sig[m_20_21], ["neg_RV20", "abn_prem"], "sigma_imp_neut")
    ic_ba_20_24, ba_20_24 = _run_ba_slice(df_sig, ["neg_RV20", "abn_prem"], "sigma_imp_neut")
    _, ba_20_24_exbse = _run_ba_slice(df_sig[m_exbse], ["neg_RV20", "abn_prem"], "sigma_imp_neut")

    # Baselines on identical CB-issuer subset (-RV20, abn_prem, L1_expanding_M, standalone sigma_imp_neut)
    ic_base_rv, base_rv_22_24 = _run_ba_slice(df_sig[m_22_24], [], "neg_RV20")
    ic_base_pr, base_pr_22_24 = _run_ba_slice(df_sig[m_22_24], [], "abn_prem")
    ic_base_l1, base_l1_22_24 = _run_ba_slice(df_sig[m_22_24], [], "l1_pred")
    ic_raw_iv, raw_iv_22_24 = _run_ba_slice(df_sig[m_22_24], [], "sigma_imp_neut")

    # Paired delta vs baselines (-RV20 and abn_prem) using absolute IC magnitude & signed comparison
    def _paired_diff(df_a: pd.DataFrame, df_b: pd.DataFrame) -> dict[str, Any]:
        mm = df_a.merge(df_b, on="date", suffixes=("_a", "_b"))
        if len(mm) < 15:
            return {"n_days": int(len(mm))}
        diff_signed = mm["ic_a"].to_numpy() - mm["ic_b"].to_numpy()
        diff_abs = np.abs(mm["ic_a"].to_numpy()) - np.abs(mm["ic_b"].to_numpy())
        return {
            "n_days": int(len(mm)),
            "delta_signed": hac_mean_t(diff_signed, lag=6),
            "delta_abs_mag": hac_mean_t(diff_abs, lag=6),
        }

    # 7-Spec Romano-Wolf Family for B-a (aligned on 2022-2024 days where L1 exists; fallback 2020-2024 if smoke <2022)
    rw_sub = df_sig[m_22_24] if m_22_24.sum() >= 200 else df_sig
    rw_ctrl = ["neg_RV20", "abn_prem", "l1_pred"] if m_22_24.sum() >= 200 else ["neg_RV20", "abn_prem"]
    rw_specs = [
        ("B_a_Primary_sigma_imp_neut", "sigma_imp_neut", rw_ctrl),
        ("B_a_Standalone_sigma_imp_neut", "sigma_imp_neut", []),
        ("B_a_Delta5d_sigma_imp_neut", "delta5d_sigma_imp_neut", rw_ctrl),
        ("B_a_AbnPrem_ModelFree", "abn_prem", [c for c in rw_ctrl if c != "abn_prem"]),
        ("B_a_Floor4pct_sigma_imp_neut", "sigma_imp_neut_r4", rw_ctrl),
        ("B_a_Floor6pct_sigma_imp_neut", "sigma_imp_neut_r6", rw_ctrl),
        ("B_a_EastmoneyFloor_sigma_imp_neut", "sigma_imp_neut_em", rw_ctrl),
    ]
    rw_series_map: dict[str, pd.DataFrame] = {}
    rw_summaries: dict[str, Any] = {}
    for nm, sc, ctrls in rw_specs:
        ic_s, summ_s = _run_ba_slice(rw_sub, ctrls, sc)
        rw_summaries[nm] = summ_s
        if len(ic_s) >= 15:
            rw_series_map[nm] = ic_s.rename(columns={"ic": nm})[["date", nm]]

    rw_table_ba: list[dict[str, Any]] = []
    if rw_series_map:
        all_rw_dates = sorted({d for sdf in rw_series_map.values() for d in sdf["date"]})
        mat_df = pd.DataFrame({"date": all_rw_dates})
        kept_names = []
        for nm, sdf in rw_series_map.items():
            mat_df = mat_df.merge(sdf, on="date", how="left")
            kept_names.append(nm)
        X_rw = mat_df[kept_names].fillna(0.0).to_numpy(dtype=np.float64)
        p_rw = romano_wolf_stepdown_stationary(X_rw, B=min(5000, max(500, b_perm * 5)), mean_block=10.0, seed=SEED_B + 11, one_sided_positive=False)
        for i, nm in enumerate(kept_names):
            h_i = hac_mean_t(mat_df[nm].dropna().to_numpy(), lag=6)
            rw_table_ba.append({
                "spec": nm,
                "n_days": int(mat_df[nm].notna().sum()),
                "mean_ic": round(float(h_i["mean"]), 5) if np.isfinite(h_i["mean"]) else None,
                "hac_t": round(float(h_i["t"]), 3) if np.isfinite(h_i["t"]) else None,
                "rw_p_adj": round(float(p_rw[i]), 4),
            })

    # Mandatory Control: Within-day shuffle of sigma_imp_neut across CB issuers
    rng_sh = np.random.default_rng(SEED_B + 99)
    shuf_df = rw_sub.reset_index(drop=True).copy()
    shuf_vals = shuf_df["sigma_imp_neut"].to_numpy().copy()
    for _, g_idx in shuf_df.groupby("date", sort=False).groups.items():
        idx = np.asarray(g_idx, dtype=np.int64)
        shuf_vals[idx] = rng_sh.permutation(shuf_vals[idx])
    shuf_df["sigma_imp_neut_shuf"] = shuf_vals
    _, ba_shuffle_ctrl = _run_ba_slice(shuf_df, rw_ctrl, "sigma_imp_neut_shuf")

    # B-a Pass Verdict
    ba_t = ba_22_24.get("hac_t")
    ba_exbse_t = ba_22_24_exbse.get("hac_t")
    ba_exep_t = ba_22_24.get("ex_2024_09_11", {}).get("hac_t")
    ba_sign = (1 if (ba_t or 0) >= 0 else -1)
    ba_pass_t = ba_t is not None and abs(ba_t) > 3.0
    ba_pass_blocks = ba_22_24.get("same_sign_blocks", 0) >= 4
    ba_pass_exbse = ba_exbse_t is not None and (1 if ba_exbse_t >= 0 else -1) == ba_sign and abs(ba_exbse_t) > 2.0
    ba_pass_exep = ba_exep_t is not None and (1 if ba_exep_t >= 0 else -1) == ba_sign and abs(ba_exep_t) > 2.0
    ba_pass = bool(ba_pass_t and ba_pass_blocks and ba_pass_exbse and ba_pass_exep)

    print(
        f"  [B-a Alpha 22-24] orth_IC={ba_22_24.get('mean_ic')} (t={ba_t}, blocks={ba_22_24.get('same_sign_blocks')}/{ba_22_24.get('n_blocks_eval')}, "
        f"ex-BSE t={ba_exbse_t}, ex-ep t={ba_exep_t}, shuf t={ba_shuffle_ctrl.get('hac_t')}) -> pass={ba_pass}",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # B-c: Crash Filter / Economics on CB-Issuer Sleeve (2022-2024, M=20, h=5, EXEC_v2)
    # -----------------------------------------------------------------------
    bc_sub = df_sig[m_22_24 & np.isfinite(df_sig["l1_pred"]) & np.isfinite(df_sig["sigma_imp_neut"])].copy()
    bc_results: dict[str, Any] = {}
    bc_pass = False
    bc_p_perm = float("nan")

    if len(bc_sub) >= 100:
        bc_start = min(bc_sub["date"])
        bc_end = max(bc_sub["date"])
        cb_issuers_by_date = bc_sub.groupby("date")["stock_symbol"].apply(set).to_dict()
        full_book_cb_share = _compute_full_book_cb_share(paths, cb_issuers_by_date, bc_start, bc_end)
        print(f"  [B-c Full-Book Module B CB share] mean={full_book_cb_share['mean_cb_count_in_top100']}/100 ({full_book_cb_share['mean_cb_share_in_top100']:.1%})", flush=True)

        syms_cb = sorted(bc_sub["stock_symbol"].unique().tolist())
        mkt, sym_to_idx, date_to_idx, _ = _build_cb_sleeve_market_matrices(paths, syms_cb, bc_start, bc_end)
        d0, d1 = 0, len(mkt.dates) - 1
        ex_h5 = ExitSpec(name="Hold5_EXEC_v2", H=5)
        M_slots = 20

        # Build daily L1-ranked candidate lists and top-q% exclusion lists (q in {0.20 primary, 0.10, 0.30})
        def _build_sleeve_picks(df_in: pd.DataFrame, excl_q: float, *, exclude_bse: bool = False, refill: bool = True) -> tuple[dict[int, list[int]], dict[int, list[int]], dict[int, int]]:
            base_p: dict[int, list[int]] = {}
            filt_p: dict[int, list[int]] = {}
            k_excl_map: dict[int, int] = {}
            all_ranked_map: dict[int, list[int]] = {}
            for d, g in df_in.groupby("date", sort=True):
                if d not in date_to_idx:
                    continue
                di = date_to_idx[d]
                g2 = g[~g["is_bse"].fillna(False).astype(bool)] if exclude_bse else g
                g2 = g2[g2["stock_symbol"].isin(sym_to_idx)].sort_values("l1_pred", ascending=False)
                if len(g2) < 5:
                    continue
                ranked_s = [sym_to_idx[s] for s in g2["stock_symbol"]]
                all_ranked_map[di] = ranked_s
                base_p[di] = ranked_s[:M_slots]
                # Exclude top `excl_q` by sigma_imp_neut across eligible CB issuers on day d
                thr = float(np.quantile(g2["sigma_imp_neut"].to_numpy(dtype=np.float64), 1.0 - excl_q))
                keep_mask = g2["sigma_imp_neut"].to_numpy(dtype=np.float64) < thr
                k_ex = int((~keep_mask).sum())
                k_excl_map[di] = k_ex
                if refill:
                    filt_p[di] = [sym_to_idx[s] for s, ok in zip(g2["stock_symbol"], keep_mask) if ok][:M_slots]
                else:
                    # No-refill cash-slot variant: drop excluded names from Top-20 without backfilling
                    top20_ok = [sym_to_idx[s] for s, ok in list(zip(g2["stock_symbol"], keep_mask))[:M_slots] if ok]
                    filt_p[di] = top20_ok
            return base_p, filt_p, k_excl_map

        # Full-universe ranked map for B=1000 random exclusion null
        def _build_ranked_candidates(df_in: pd.DataFrame, *, exclude_bse: bool = False) -> dict[int, list[int]]:
            out_r: dict[int, list[int]] = {}
            for d, g in df_in.groupby("date", sort=True):
                if d not in date_to_idx:
                    continue
                g2 = g[~g["is_bse"].fillna(False).astype(bool)] if exclude_bse else g
                g2 = g2[g2["stock_symbol"].isin(sym_to_idx)].sort_values("l1_pred", ascending=False)
                if len(g2) >= 5:
                    out_r[date_to_idx[d]] = [sym_to_idx[s] for s in g2["stock_symbol"]]
            return out_r

        # Evaluate across EXEC_v2, VWAP5, NearLimit50 (Full + ex-2024-09..11 AND ex-BSE)
        sleeve_lenses: dict[str, Any] = {}
        base_full_v2 = None
        filt_full_v2 = None
        base_exbse_v2 = None
        filt_exbse_v2 = None
        k_excl_full: dict[int, int] = {}
        k_excl_exbse: dict[int, int] = {}

        base_p_full, filt_p_full, k_excl_full = _build_sleeve_picks(bc_sub, 0.20, exclude_bse=False, refill=True)
        base_p_exbse, filt_p_exbse, k_excl_exbse = _build_sleeve_picks(bc_sub, 0.20, exclude_bse=True, refill=True)
        _, filt_p_norefill, _ = _build_sleeve_picks(bc_sub, 0.20, exclude_bse=False, refill=False)

        for lens in (LENS_EXEC_V2, LENS_VWAP5, LENS_NEARLIMIT50):
            sb_f = simulate_portfolio(mkt, base_p_full, start_day=d0, end_day=d1, N_slots=M_slots, exit_spec=ex_h5, lens=lens, exclude_bse=False)
            sf_f = simulate_portfolio(mkt, filt_p_full, start_day=d0, end_day=d1, N_slots=M_slots, exit_spec=ex_h5, lens=lens, exclude_bse=False)
            sb_x = simulate_portfolio(mkt, base_p_exbse, start_day=d0, end_day=d1, N_slots=M_slots, exit_spec=ex_h5, lens=lens, exclude_bse=True)
            sf_x = simulate_portfolio(mkt, filt_p_exbse, start_day=d0, end_day=d1, N_slots=M_slots, exit_spec=ex_h5, lens=lens, exclude_bse=True)
            if lens.name == "EXEC_v2":
                base_full_v2, filt_full_v2 = sb_f, sf_f
                base_exbse_v2, filt_exbse_v2 = sb_x, sf_x
            sleeve_lenses[lens.name] = {
                "full_and_ex_ep": {
                    "base": summarize_by_lenses(sb_f["dates"], sb_f["daily_ret"], span="replication", lag=5),
                    "filtered_excl20": summarize_by_lenses(sf_f["dates"], sf_f["daily_ret"], sb_f["daily_ret"], span="replication", lag=5),
                    "base_avg_exp": round(sb_f["avg_exposure"], 4),
                    "filt_avg_exp": round(sf_f["avg_exposure"], 4),
                },
                "ex_bse": {
                    "base": summarize_by_lenses(sb_x["dates"], sb_x["daily_ret"], span="replication", lag=5),
                    "filtered_excl20": summarize_by_lenses(sf_x["dates"], sf_x["daily_ret"], sb_x["daily_ret"], span="replication", lag=5),
                },
            }

        # Descriptive sensitivities: q in {10%, 30%} and no-refill cash-slot variant (EXEC_v2)
        sens_q: dict[str, Any] = {}
        for q_val in (0.10, 0.30):
            _, fp_q, _ = _build_sleeve_picks(bc_sub, q_val, exclude_bse=False, refill=True)
            sq = simulate_portfolio(mkt, fp_q, start_day=d0, end_day=d1, N_slots=M_slots, exit_spec=ex_h5, lens=LENS_EXEC_V2)
            assert base_full_v2 is not None
            sens_q[f"excl_top_{int(q_val*100)}pct"] = summarize_by_lenses(sq["dates"], sq["daily_ret"], base_full_v2["daily_ret"], span="replication", lag=5)
        sn_nr = simulate_portfolio(mkt, filt_p_norefill, start_day=d0, end_day=d1, N_slots=M_slots, exit_spec=ex_h5, lens=LENS_EXEC_V2)
        assert base_full_v2 is not None
        sens_q["no_refill_cash_slot_20pct"] = {
            "avg_exp": round(sn_nr["avg_exposure"], 4),
            "summary": summarize_by_lenses(sn_nr["dates"], sn_nr["daily_ret"], base_full_v2["daily_ret"], span="replication", lag=5),
        }

        # B = b_perm (1,000) same-count random exclusion null (Full + ex-ep AND ex-BSE)
        def _run_perm_null(cand_map: dict[int, list[int]], k_map: dict[int, int], *, exclude_bse: bool, seed_off: int) -> dict[str, np.ndarray]:
            all_seeds = [SEED_B + seed_off + i for i in range(b_perm)]
            n_w = max(1, min(workers, b_perm))
            if n_w == 1 or b_perm <= 30:
                res = _eval_perm_chunk((mkt, cand_map, k_map, d0, d1, M_slots, ex_h5, LENS_EXEC_V2, exclude_bse, all_seeds))
            else:
                chunks = [all_seeds[i::n_w] for i in range(n_w)]
                tasks = [(mkt, cand_map, k_map, d0, d1, M_slots, ex_h5, LENS_EXEC_V2, exclude_bse, ch) for ch in chunks if ch]
                res = []
                with ProcessPoolExecutor(max_workers=n_w) as ex:
                    for part in ex.map(_eval_perm_chunk, tasks):
                        res.extend(part)
            arr = np.asarray(res, dtype=np.float64)
            return {
                "full_logg": arr[:, 0], "full_calmar": arr[:, 1],
                "exep_logg": arr[:, 2], "exep_calmar": arr[:, 3],
            }

        cand_full = _build_ranked_candidates(bc_sub, exclude_bse=False)
        cand_exbse = _build_ranked_candidates(bc_sub, exclude_bse=True)
        perm_full = _run_perm_null(cand_full, k_excl_full, exclude_bse=False, seed_off=10000)
        perm_exbse = _run_perm_null(cand_exbse, k_excl_exbse, exclude_bse=True, seed_off=20000)

        def _delta_vs_perm(obs_filt: dict[str, Any], obs_base: dict[str, Any], null_logg: np.ndarray, null_cal: np.ndarray) -> dict[str, Any]:
            lg_f = obs_filt.get("log_growth_pct")
            lg_b = obs_base.get("log_growth_pct")
            d_logg = float(lg_f - lg_b) if (lg_f is not None and lg_b is not None) else float("nan")
            obs_cal_f = obs_filt.get("calmar")
            obs_cal_b = obs_base.get("calmar")
            d_cal = float(obs_cal_f - obs_cal_b) if (obs_cal_f is not None and obs_cal_b is not None) else float("nan")
            null_dcal = null_cal - (float(obs_cal_b) if obs_cal_b is not None else 0.0)
            ok = np.isfinite(null_dcal)
            pct = float(100.0 * np.mean(null_dcal[ok] <= d_cal)) if (ok.sum() > 0 and np.isfinite(d_cal)) else float("nan")
            p_one = float((1 + np.sum(null_dcal[ok] >= d_cal)) / (ok.sum() + 1)) if (ok.sum() > 0 and np.isfinite(d_cal)) else float("nan")
            return {
                "delta_log_growth_pp": round(d_logg, 3) if np.isfinite(d_logg) else None,
                "delta_calmar": round(d_cal, 4) if np.isfinite(d_cal) else None,
                "delta_calmar_pct_rank": round(pct, 2) if np.isfinite(pct) else None,
                "p_perm_calmar": round(p_one, 4) if np.isfinite(p_one) else None,
                "null_mean_logg": round(float(np.nanmean(null_logg)), 2) if np.any(np.isfinite(null_logg)) else None,
                "null_mean_calmar": round(float(np.nanmean(null_cal)), 3) if np.any(np.isfinite(null_cal)) else None,
                "pass_rule_calmar_gt95_and_logg_ge_m05": bool(np.isfinite(pct) and pct > 95.0 and np.isfinite(d_logg) and d_logg >= -0.50),
            }

        sl_v2 = sleeve_lenses["EXEC_v2"]
        bc_eval_full = _delta_vs_perm(sl_v2["full_and_ex_ep"]["filtered_excl20"]["full"], sl_v2["full_and_ex_ep"]["base"]["full"], perm_full["full_logg"], perm_full["full_calmar"])
        bc_eval_exep = _delta_vs_perm(sl_v2["full_and_ex_ep"]["filtered_excl20"]["ex_2024_09_11"], sl_v2["full_and_ex_ep"]["base"]["ex_2024_09_11"], perm_full["exep_logg"], perm_full["exep_calmar"])
        bc_eval_exbse = _delta_vs_perm(sl_v2["ex_bse"]["filtered_excl20"]["full"], sl_v2["ex_bse"]["base"]["full"], perm_exbse["full_logg"], perm_exbse["full_calmar"])

        bc_p_perm = float(bc_eval_full["p_perm_calmar"]) if bc_eval_full["p_perm_calmar"] is not None else float("nan")
        bc_pass = bool(
            bc_eval_full["pass_rule_calmar_gt95_and_logg_ge_m05"]
            and bc_eval_exep["pass_rule_calmar_gt95_and_logg_ge_m05"]
            and bc_eval_exbse["pass_rule_calmar_gt95_and_logg_ge_m05"]
        )

        # Within-day shuffle control for B-c
        shuf_bc = bc_sub.reset_index(drop=True).copy()
        sv = shuf_bc["sigma_imp_neut"].to_numpy().copy()
        rng_sbc = np.random.default_rng(SEED_B + 30000)
        for _, g_idx in shuf_bc.groupby("date", sort=False).groups.items():
            idx = np.asarray(g_idx, dtype=np.int64)
            sv[idx] = rng_sbc.permutation(sv[idx])
        shuf_bc["sigma_imp_neut"] = sv
        _, fp_shuf, _ = _build_sleeve_picks(shuf_bc, 0.20, exclude_bse=False, refill=True)
        sim_shuf_bc = simulate_portfolio(mkt, fp_shuf, start_day=d0, end_day=d1, N_slots=M_slots, exit_spec=ex_h5, lens=LENS_EXEC_V2)
        bc_shuf_summ = summarize_return_curve(sim_shuf_bc["dates"], sim_shuf_bc["daily_ret"], base_full_v2["daily_ret"], lag=5)

        standing_bm = _load_standing_benchmarks_2022_2024(paths, mkt.dates)

        bc_results = {
            "span": f"{bc_start}..{bc_end}",
            "n_days": len(mkt.dates),
            "n_cb_issuers": len(syms_cb),
            "b_perm": int(b_perm),
            "full_book_module_b_cb_share": full_book_cb_share,
            "sleeve_lenses": sleeve_lenses,
            "perm_eval_full": bc_eval_full,
            "perm_eval_ex_2024_09_11": bc_eval_exep,
            "perm_eval_ex_bse": bc_eval_exbse,
            "sensitivities": sens_q,
            "shuffle_control_exec_v2": bc_shuf_summ,
            "standing_benchmarks": standing_bm,
            "pass_bc_all_lenses": bc_pass,
        }
        print(
            f"  [B-c Crash Filter] Full dCal={bc_eval_full['delta_calmar']} (pct={bc_eval_full['delta_calmar_pct_rank']}%, dLogG={bc_eval_full['delta_log_growth_pp']}pp) | "
            f"ex-ep pct={bc_eval_exep['delta_calmar_pct_rank']}% | ex-BSE pct={bc_eval_exbse['delta_calmar_pct_rank']}% -> pass={bc_pass}",
            flush=True,
        )

    # Final IND1 m=4 Holm-Bonferroni across {B-a, B-c, C (E052), D (E051)}
    p_ba = float(ba_22_24["hac_p"]) if ba_22_24.get("hac_p") is not None else 1.0
    p_bc = float(bc_p_perm) if np.isfinite(bc_p_perm) else 1.0
    holm_raw = [p_ba, p_bc, PRIOR_IND1_PRIMARIES["C_E052_ThemeContagion"]["p"], PRIOR_IND1_PRIMARIES["D_E051_CBStockLead"]["p"]]
    holm_adj = holm_adjust(holm_raw)
    holm_m4 = [
        {"primary": "B-a (CB-IV Alpha)", "p_raw": round(p_ba, 6), "p_holm_m4": round(float(holm_adj[0]), 6), "pass_study_rules": ba_pass},
        {"primary": "B-c (CB-IV Crash Filter)", "p_raw": round(p_bc, 6), "p_holm_m4": round(float(holm_adj[1]), 6), "pass_study_rules": bc_pass},
        {"primary": "C (E052 Theme Contagion)", "p_raw": 0.0376, "p_holm_m4": round(float(holm_adj[2]), 6), "pass_study_rules": False},
        {"primary": "D (E051 CB->Stock Lead)", "p_raw": 5.66e-5, "p_holm_m4": round(float(holm_adj[3]), 6), "pass_study_rules": True},
    ]

    prereg_sha = hashlib.sha256(paths["prereg_b"].read_bytes()).hexdigest() if paths["prereg_b"].exists() else "N/A"
    summary = {
        "meta": {
            "study": "L7 IND1 Part B (I048): CB-Implied Volatility",
            "prereg_b_sha256": prereg_sha,
            "hard_date_cap": IND1_MAX_DATE_STR,
            "start_date": str(start_date),
            "end_date": str(end_date),
            "elapsed_sec": round(time.perf_counter() - t0, 1),
            "protocol_sentence": PROTOCOL_SENTENCE,
        },
        "b1_audit": audit_b1,
        "b_a_alpha": {
            "primary_2022_2024_orth_L1": ba_22_24,
            "primary_2022_2024_ex_bse": ba_22_24_exbse,
            "separate_2020_2021_no_L1": ba_20_21,
            "pooled_2020_2024_no_L1": ba_20_24,
            "pooled_2020_2024_ex_bse": ba_20_24_exbse,
            "baselines_2022_2024": {
                "neg_RV20": base_rv_22_24,
                "abn_prem": base_pr_22_24,
                "L1_expanding_M": base_l1_22_24,
                "raw_sigma_imp_neut": raw_iv_22_24,
                "paired_rawIV_vs_negRV20": _paired_diff(ic_raw_iv, ic_base_rv),
                "paired_rawIV_vs_abnPrem": _paired_diff(ic_raw_iv, ic_base_pr),
            },
            "romano_wolf_7specs": rw_table_ba,
            "shuffle_control": ba_shuffle_ctrl,
            "pass_ba": ba_pass,
        },
        "b_c_crash_filter": bc_results,
        "ind1_final_holm_m4": holm_m4,
        "verdict": (
            "PASS_CANDIDATE" if (ba_pass or bc_pass) else "FAIL_CLOSED"
        ),
    }

    (out_dir / "stage3_b3_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_report_b_md(summary, out_dir / "REPORT_B.md")
    print(f"[Stage B3] Done in {time.perf_counter()-t0:.1f}s -> {out_dir / 'stage3_b3_summary.json'}", flush=True)
    return summary


def _write_report_b_md(s: dict[str, Any], path: Path) -> None:
    """Auto-render structured `REPORT_B.md` from `stage3_b3_summary.json`."""
    ba = s["b_a_alpha"]
    p22 = ba["primary_2022_2024_orth_L1"]
    px = ba["primary_2022_2024_ex_bse"]
    p20 = ba["separate_2020_2021_no_L1"]
    bc = s.get("b_c_crash_filter", {})
    lines = [
        f"# L7 IND1 Part B (I048): CB-Implied Volatility — Report (`REPORT_B.md`)",
        "",
        f"- **Verdict:** **`{s['verdict']}`** (`B-a pass={ba['pass_ba']}`, `B-c pass={bc.get('pass_bc_all_lenses', False)}`)",
        f"- **Span:** `{s['meta']['start_date']}..{s['meta']['end_date']}` (hard cap `<= 2024-12-31`)",
        f"- **Pre-registration (`PREREG_B.md`) `sha256`:** `{s['meta']['prereg_b_sha256']}`",
        "- **Protocol Notice (verbatim):**",
        f"  > {s['meta']['protocol_sentence']}",
        "",
        "## 1. B1 PIT Terms & Censoring Audit",
        f"- Eligible CB-days: `{s['b1_audit']['n_eligible_cb_days']:,}` / `{s['b1_audit']['n_total_cb_days']:,}` (`{s['b1_audit']['eligible_share']:.1%}`), primary `r=5%` non-solve rate = `{s['b1_audit']['overall_non_solve_rate_r5']}`.",
        f"- Prospectus coupons loaded: `{s['b1_audit']['used_prospectus_coupons']}`; Eastmoney `PUREBONDVALUE` loaded: `{s['b1_audit']['eastmoney_floor_available']}`.",
        "",
        "## 2. B-a Alpha (Orthogonal RankIC of `sigma_imp_neut` vs `hold_resid5`)",
        f"- **`2022–2024` Primary (net of `-RV20`, `abn_prem`, `L1_expanding_M`):** `IC = {p22.get('mean_ic')}`, `HAC t = {p22.get('hac_t')}`, `p = {p22.get('hac_p')}`, blocks = `{p22.get('same_sign_blocks')}/{p22.get('n_blocks_eval')}`, `ex-2024-09..11 t = {p22.get('ex_2024_09_11', {}).get('hac_t')}`, `ex-BSE t = {px.get('hac_t')}`.",
        f"- **`2020–2021` Separate (no-L1 orth):** `IC = {p20.get('mean_ic')}`, `HAC t = {p20.get('hac_t')}`.",
        f"- **Within-Day Shuffle Control:** `IC = {ba['shuffle_control'].get('mean_ic')}`, `HAC t = {ba['shuffle_control'].get('hac_t')}`.",
        "",
        "### B-a 7-Spec Romano–Wolf Family",
        "| Spec | Days | Mean IC | HAC `t` | RW `p_adj` |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in ba.get("romano_wolf_7specs", []):
        lines.append(f"| `{r['spec']}` | {r['n_days']} | {r['mean_ic']} | {r['hac_t']} | {r['rw_p_adj']} |")

    lines.extend(["", "## 3. B-c Crash Filter (`EXEC_v2` CB-Issuer Sleeve `M = 20, h = 5`, `2022–2024`)"])
    if bc:
        fb = bc.get("full_book_module_b_cb_share", {})
        lines.append(f"- Full-book `Module B` (`M=100`) CB-issuer count: mean `{fb.get('mean_cb_count_in_top100')}` / 100 (`{fb.get('mean_cb_share_in_top100', 0):.1%}`).")
        lines.extend([
            "",
            "| Execution Lens | Period Lens | Base LogG | Base Calmar | Filtered LogG | Filtered Calmar | `ΔLogG` (pp) | `ΔCalmar` | Perm Pct (`B=" + str(bc.get("b_perm")) + "`) |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for lname in ("EXEC_v2", "VWAP5", "NearLimit50"):
            lo = bc["sleeve_lenses"][lname]
            for plbl, b_o, f_o, p_eval in (
                ("Full", lo["full_and_ex_ep"]["base"]["full"], lo["full_and_ex_ep"]["filtered_excl20"]["full"], bc["perm_eval_full"] if lname == "EXEC_v2" else None),
                ("ex-2024-09..11", lo["full_and_ex_ep"]["base"]["ex_2024_09_11"], lo["full_and_ex_ep"]["filtered_excl20"]["ex_2024_09_11"], bc["perm_eval_ex_2024_09_11"] if lname == "EXEC_v2" else None),
                ("ex-BSE", lo["ex_bse"]["base"]["full"], lo["ex_bse"]["filtered_excl20"]["full"], bc["perm_eval_ex_bse"] if lname == "EXEC_v2" else None),
            ):
                dl = round(float(f_o["log_growth_pct"] - b_o["log_growth_pct"]), 2) if (f_o.get("log_growth_pct") is not None and b_o.get("log_growth_pct") is not None) else None
                dc = round(float(f_o["calmar"] - b_o["calmar"]), 3) if (f_o.get("calmar") is not None and b_o.get("calmar") is not None) else None
                pct_s = f"{p_eval['delta_calmar_pct_rank']}%" if p_eval is not None else "—"
                lines.append(f"| `{lname}` | `{plbl}` | {b_o.get('log_growth_pct')}% | {b_o.get('calmar')} | {f_o.get('log_growth_pct')}% | {f_o.get('calmar')} | {dl} | {dc} | {pct_s} |")

    lines.extend([
        "",
        "## 4. Final IND1 `m = 4` Holm-Bonferroni Across All Four Primaries",
        "| Primary | Raw `p` | Holm `p_adj` (`m=4`) | Study Pass |",
        "|---|---:|---:|:---:|",
    ])
    for r in s.get("ind1_final_holm_m4", []):
        lines.append(f"| {r['primary']} | {r['p_raw']} | {r['p_holm_m4']} | {r['pass_study_rules']} |")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Portable L7 IND1 Part B (I048) runner (B1 -> B2 -> B3).")
    ap.add_argument("--output-dir", type=Path, required=True, help="Directory for stage checkpoints, JSON, and REPORT_B.md.")
    ap.add_argument("--data-root", type=Path, default=None, help="Override QUANT_DATA_ROOT (default: env var or local fallback).")
    ap.add_argument("--start-date", type=str, default="2020-01-01", help="Start date YYYY-MM-DD (default 2020-01-01).")
    ap.add_argument("--end-date", type=str, default=IND1_MAX_DATE_STR, help="End date YYYY-MM-DD (hard cap <= 2024-12-31).")
    ap.add_argument("--b-perm", type=int, default=1000, help="Random same-count exclusion draws for B-c (default 1000).")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("IND1B_WORKERS", _DEFAULT_THREADS)), help="CPU worker processes (default 6).")
    ap.add_argument("--skip-eastmoney-floor", action="store_true", help="Skip optional Eastmoney PUREBONDVALUE sensitivity.")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    start_d = dt.date.fromisoformat(args.start_date)
    end_d = dt.date.fromisoformat(args.end_date)
    _assert_date_range(start_d, end_d)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    paths = resolve_ind1_b_paths(args.data_root)
    print(f"=== L7 IND1 Part B (I048) | root={paths['root']} | span={start_d}..{end_d} | out={args.output_dir} ===", flush=True)

    cb_b1, audit_b1 = run_stage_b1(
        paths, args.output_dir, start_d, end_d, skip_eastmoney_floor=args.skip_eastmoney_floor,
    )
    iss_b2 = run_stage_b2(cb_b1, paths, args.output_dir, start_d, end_d)
    del cb_b1
    gc.collect()
    run_stage_b3(iss_b2, audit_b1, paths, args.output_dir, start_d, end_d, b_perm=args.b_perm, workers=args.workers)


if __name__ == "__main__":
    main()
