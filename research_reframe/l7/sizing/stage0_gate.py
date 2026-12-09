"""Gate 2 Runner for L7 SIZING v0.2 (I070 / E060):
- Step 1 (§6.1): V0 user-fee trade ledger on Discovery (2013–2021) & Replication (2022–2024).
- Step 2 (§6.2): Quarterly walk-forward 10×3 `p/b` cell calibration (`exit_date < refit_date`).
- Step 3 (§6.3): Pre-unblinding Degeneracy Report + Stage 0 Predictive Gate (`O_t` -> next non-overlapping 5d V0 return)
  + Non-gating Diagnostic Table (`mkt_state`, score dispersion, `N2`).

STRICT NO-PEEKING GUARANTEE:
- Computes ZERO Leg A or Leg B evaluation portfolio returns.
- Hard date cap `<= 2024-12-31` asserted everywhere.
"""
from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "8")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import datetime as dt
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
from scipy import stats as sp_stats

from research_reframe.common.config import assert_max_date_le_2024
from research_reframe.common.paths import quant_root
from research_reframe.l7.sizing.calibration import (
    DISC_EVAL_START,
    DISC_MAX_DATE,
    REP_MAX_DATE,
    REP_START,
    apply_walkforward_pb_to_daily_book,
    build_quarterly_refit_dates,
    build_v0_span_artifacts,
)


def newey_west_mean_tstat(x: np.ndarray, max_lag: int = 4) -> dict[str, float]:
    """Newey–West (1987) Bartlett-kernel HAC SE & one-sided t-stat for mean(x) > 0."""
    arr = np.asarray(x, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 3:
        return {"n": n, "mean": float("nan"), "se": float("nan"), "t": float("nan"), "p_1s": 1.0}
    mu = float(np.mean(arr))
    u = arr - mu
    lag = min(max(0, int(max_lag)), n - 2)
    gamma0 = float(np.dot(u, u) / n)
    var_lr = gamma0
    for l in range(1, lag + 1):
        w = 1.0 - l / (lag + 1.0)
        gl = float(np.dot(u[l:], u[:-l]) / n)
        var_lr += 2.0 * w * gl
    var_lr = max(var_lr, 1e-18)
    se = math.sqrt(var_lr / n)
    t_val = mu / se if se > 1e-18 else 0.0
    p_1s = float(1.0 - sp_stats.norm.cdf(t_val))
    return {"n": n, "mean": mu, "se": se, "t": t_val, "p_1s": p_1s}


def build_nonoverlapping_5d_v0_returns(
    daily_v0_df: pd.DataFrame,
    start_date: dt.date,
    end_date: dt.date,
    *,
    horizon: int = 5,
    phase: int = 0,
) -> pd.DataFrame:
    """Construct exact non-overlapping `horizon`-day forward V0 returns strictly AFTER close of anchor date `t`.

    For anchor index `k`: `target_5d_ret = NAV[k + h] / NAV[k] - 1.0`, `end_date = date[k + h]`.
    """
    df = daily_v0_df.copy()
    df["d"] = pd.to_datetime(df["date"]).dt.date
    df = df.sort_values("d").reset_index(drop=True)
    dts = df["d"].tolist()
    navs = df["nav"].to_numpy(dtype=np.float64)

    # First index >= start_date
    idxs = [i for i, d in enumerate(dts) if start_date <= d <= end_date]
    if len(idxs) <= horizon + phase:
        return pd.DataFrame(columns=["anchor_date", "end_date", "v0_fwd_ret5"])

    rows = []
    pos = idxs[0] + int(phase)
    last_idx = idxs[-1]
    while pos + horizon <= last_idx:
        r5 = float(navs[pos + horizon] / navs[pos] - 1.0)
        rows.append(
            {
                "anchor_date": dts[pos],
                "end_date": dts[pos + horizon],
                "v0_fwd_ret5": r5,
            }
        )
        pos += horizon
    return pd.DataFrame(rows)


def evaluate_stage0_predictor(
    x_series: pd.Series,
    target_df: pd.DataFrame,
    *,
    min_train: int = 20,
    hac_lag: int = 4,
    ex2015_year: int = 2015,
) -> dict[str, Any]:
    """Expanding-origin Campbell–Thompson OOS R² + Clark–West (2007) MSPE-adjusted HAC t-stat.

    `x_series` is indexed by `dt.date` (observed strictly at close of `anchor_date`).
    """
    df = target_df.copy()
    df["x"] = df["anchor_date"].map(x_series)
    df = df[np.isfinite(df["x"]) & np.isfinite(df["v0_fwd_ret5"])].sort_values("anchor_date").reset_index(drop=True)
    n_tot = len(df)
    if n_tot <= min_train + 5:
        return {
            "n_obs_oos": 0,
            "ct_oos_r2": None,
            "cw_hac_t": None,
            "cw_p_1s": 1.0,
            "ex2015_r2": None,
            "ex2015_cw_t": None,
            "pos_years_r2": "0/0",
            "pos_years_cw": "0/0",
            "stage0_pass": False,
        }

    x = df["x"].to_numpy(dtype=np.float64)
    y = df["v0_fwd_ret5"].to_numpy(dtype=np.float64)
    dts = df["anchor_date"].tolist()
    end_dts = df["end_date"].tolist()

    oos_dates: list[dt.date] = []
    y_true_list: list[float] = []
    y_hat0_list: list[float] = []
    y_hat1_list: list[float] = []

    for j in range(min_train, n_tot):
        # Strict causal purge: training periods must have end_date <= anchor_date[j]
        tr_mask = np.array([ed <= dts[j] for ed in end_dts[:j]], dtype=bool)
        if int(tr_mask.sum()) < min_train:
            continue
        x_tr = x[:j][tr_mask]
        y_tr = y[:j][tr_mask]

        y0 = float(np.mean(y_tr))
        xm = float(np.mean(x_tr))
        vx = float(np.dot(x_tr - xm, x_tr - xm))
        if vx > 1e-18:
            beta = float(np.dot(x_tr - xm, y_tr - y0) / vx)
            alpha = y0 - beta * xm
            y1 = alpha + beta * x[j]
        else:
            y1 = y0

        oos_dates.append(dts[j])
        y_true_list.append(float(y[j]))
        y_hat0_list.append(y0)
        y_hat1_list.append(float(y1))

    yt = np.array(y_true_list, dtype=np.float64)
    yh0 = np.array(y_hat0_list, dtype=np.float64)
    yh1 = np.array(y_hat1_list, dtype=np.float64)
    e0 = yt - yh0
    e1 = yt - yh1

    sse0 = float(np.dot(e0, e0))
    sse1 = float(np.dot(e1, e1))
    r2_oos = float(1.0 - sse1 / sse0) if sse0 > 1e-18 else 0.0

    # Clark–West (2007) MSPE-adjusted term: f_j = e0^2 - [e1^2 - (yh0 - yh1)^2]
    cw_f = (e0 * e0) - ((e1 * e1) - (yh0 - yh1) ** 2)
    cw_res = newey_west_mean_tstat(cw_f, max_lag=hac_lag)

    # Full-sample in-sample Pearson & Spearman correlation (purely descriptive context)
    corr_p = float(np.corrcoef(x, y)[0, 1]) if (np.std(x) > 1e-12 and np.std(y) > 1e-12) else 0.0
    corr_s = float(sp_stats.spearmanr(x, y).statistic) if (np.std(x) > 1e-12 and np.std(y) > 1e-12) else 0.0

    # ex-2015 check
    yrs = np.array([d.year for d in oos_dates], dtype=int)
    m_ex15 = yrs != ex2015_year
    sse0_ex = float(np.dot(e0[m_ex15], e0[m_ex15])) if np.any(m_ex15) else 0.0
    sse1_ex = float(np.dot(e1[m_ex15], e1[m_ex15])) if np.any(m_ex15) else 0.0
    r2_ex15 = float(1.0 - sse1_ex / sse0_ex) if sse0_ex > 1e-18 else 0.0
    cw_ex15 = newey_west_mean_tstat(cw_f[m_ex15], max_lag=hac_lag) if np.any(m_ex15) else {"t": 0.0, "mean": 0.0}

    # Per-year breakdown (2014..2021)
    per_year: dict[str, dict[str, Any]] = {}
    pos_r2_yrs = 0
    pos_cw_yrs = 0
    uniq_yrs = sorted(set(yrs.tolist()))
    for yr in uniq_yrs:
        my = yrs == yr
        s0y = float(np.dot(e0[my], e0[my]))
        s1y = float(np.dot(e1[my], e1[my]))
        r2y = float(1.0 - s1y / s0y) if s0y > 1e-18 else 0.0
        cw_mu_y = float(np.mean(cw_f[my]))
        if r2y > 0.0:
            pos_r2_yrs += 1
        if cw_mu_y > 0.0:
            pos_cw_yrs += 1
        per_year[str(yr)] = {
            "n": int(my.sum()),
            "ct_oos_r2": round(r2y, 5),
            "cw_mean_x1e4": round(cw_mu_y * 1e4, 4),
        }

    # §3 Stage 0 Pass Rules (ALL 4 must hold):
    # 1. CT OOS R² >= 0.005
    # 2. Clark–West HAC t >= 1.96
    # 3. Same sign ex-2015 (R²_ex2015 > 0 and CW_ex2015 > 0)
    # 4. >= 5 of 8 years positive (R² > 0)
    c1 = bool(r2_oos >= 0.005)
    c2 = bool(cw_res["t"] >= 1.96)
    c3 = bool(r2_ex15 > 0.0 and cw_ex15["mean"] > 0.0)
    c4 = bool(pos_r2_yrs >= 5)

    return {
        "n_obs_total": int(n_tot),
        "n_obs_oos": int(len(yt)),
        "in_sample_pearson": round(corr_p, 4),
        "in_sample_spearman": round(corr_s, 4),
        "ct_oos_r2": round(r2_oos, 6),
        "cw_hac_t": round(float(cw_res["t"]), 4),
        "cw_p_1s": round(float(cw_res["p_1s"]), 5),
        "ex2015_r2": round(r2_ex15, 6),
        "ex2015_cw_t": round(float(cw_ex15["t"]), 4),
        "pos_years_r2": f"{pos_r2_yrs}/{len(uniq_yrs)}",
        "pos_years_cw": f"{pos_cw_yrs}/{len(uniq_yrs)}",
        "checks": {
            "r2_ge_0005": c1,
            "cw_t_ge_196": c2,
            "ex2015_same_sign": c3,
            "pos_years_ge_5_of_8": c4,
        },
        "stage0_pass": bool(c1 and c2 and c3 and c4),
        "per_year": per_year,
    }


def summarize_degeneracy(daily_ot_df: pd.DataFrame, label: str) -> dict[str, Any]:
    """Pre-unblinding degeneracy report (§2): uses calibration weights ONLY (zero evaluation returns!)."""
    df = daily_ot_df.copy()
    if len(df) == 0:
        return {"label": label, "n_days": 0}

    mean_wt_cap = float(df["frac_wt_at_cap"].mean())
    mean_names_zero = float(df["frac_names_at_zero"].mean())
    mean_names_cap = float(df["frac_names_at_cap"].mean())
    mean_hhi = float(df["hhi"].mean())
    mean_n_act = float(df["n_active"].mean())
    mean_n_tot = float(df["n_total"].mean())
    # Exact check of §2 trigger: "> 50% of the weight sits at the cap or at 0 on average"
    # Note: zero-weight names contribute 0 to invested weight, so we report BOTH:
    # (a) mean share of weight at cap, (b) mean share of base-book names at 0, (c) max/sum of the two!
    trigger_wt_cap = bool(mean_wt_cap > 0.50)
    trigger_names_zero = bool(mean_names_zero > 0.50)
    trigger_combined = bool((mean_wt_cap + mean_names_zero) > 0.50)

    ot = df["O_t"].to_numpy(dtype=np.float64)
    et = df["e_t"].dropna().to_numpy(dtype=np.float64)

    per_year: dict[str, dict[str, Any]] = {}
    df["year"] = [d.year for d in df["date"]]
    for yr, gy in df.groupby("year", sort=True):
        per_year[str(yr)] = {
            "n_days": int(len(gy)),
            "wt_at_cap_pct": round(float(gy["frac_wt_at_cap"].mean() * 100.0), 2),
            "names_at_zero_pct": round(float(gy["frac_names_at_zero"].mean() * 100.0), 2),
            "mean_n_active": round(float(gy["n_active"].mean()), 1),
            "mean_hhi": round(float(gy["hhi"].mean()), 5),
            "O_t_mean": round(float(gy["O_t"].mean()), 5),
            "O_t_std": round(float(gy["O_t"].std()), 5),
            "e_t_mean": round(float(gy["e_t"].mean()), 4) if gy["e_t"].notna().any() else None,
        }

    return {
        "label": label,
        "n_days": int(len(df)),
        "mean_frac_wt_at_cap_pct": round(mean_wt_cap * 100.0, 2),
        "p50_frac_wt_at_cap_pct": round(float(df["frac_wt_at_cap"].median() * 100.0), 2),
        "p90_frac_wt_at_cap_pct": round(float(df["frac_wt_at_cap"].quantile(0.90) * 100.0), 2),
        "mean_frac_names_at_zero_pct": round(mean_names_zero * 100.0, 2),
        "mean_frac_names_at_cap_pct": round(mean_names_cap * 100.0, 2),
        "mean_hhi": round(mean_hhi, 5),
        "mean_eff_n": round(1.0 / max(mean_hhi, 1e-9), 1),
        "mean_n_active": round(mean_n_act, 2),
        "mean_n_total": round(mean_n_tot, 2),
        "days_zero_active": int((df["n_active"] == 0).sum()),
        "mean_f_star_gross": round(float(df["mean_f_star_gross"].mean()), 5),
        "mean_c_applied_bps": round(float(df["mean_c_applied"].mean() * 1e4), 2),
        "trigger_50pct_wt_at_cap": trigger_wt_cap,
        "trigger_50pct_names_at_zero": trigger_names_zero,
        "trigger_50pct_combined": trigger_combined,
        "recommended_weight_rule": (
            "0.5*EW + 0.5*Kelly (degeneracy trigger breached)"
            if (trigger_wt_cap or trigger_names_zero)
            else "Pure Kelly A1 (non-degenerate)"
        ),
        "O_t_stats": {
            "mean": round(float(np.mean(ot)), 5),
            "std": round(float(np.std(ot)), 5),
            "min": round(float(np.min(ot)), 5),
            "p10": round(float(np.quantile(ot, 0.10)), 5),
            "p50": round(float(np.quantile(ot, 0.50)), 5),
            "p90": round(float(np.quantile(ot, 0.90)), 5),
            "max": round(float(np.max(ot)), 5),
        },
        "e_t_stats": {
            "n_days": int(len(et)),
            "mean": round(float(np.mean(et)), 4) if len(et) else None,
            "std": round(float(np.std(et)), 4) if len(et) else None,
            "min": round(float(np.min(et)), 4) if len(et) else None,
            "p10": round(float(np.quantile(et, 0.10)), 4) if len(et) else None,
            "p50": round(float(np.quantile(et, 0.50)), 4) if len(et) else None,
            "pct_days_lt_100": round(float((et < 0.999).mean() * 100.0), 2) if len(et) else None,
            "pct_days_at_floor_30": round(float((et <= 0.301).mean() * 100.0), 2) if len(et) else None,
        },
        "per_year": per_year,
    }


def _load_extra_stage0_diagnostics(root: Path) -> dict[str, pd.Series]:
    """Load strictly causal non-gating Stage 0 diagnostic predictors (`mkt_state`, `N2`)."""
    out: dict[str, pd.Series] = {}

    # 1. mkt_state (6 scalars from NOISE cache or hist_oos cache)
    mkt_candidates = [
        root / "research_reframe" / "l7" / "noise" / "cache" / "mkt_state_2011_2024.parquet",
        root / "research_reframe" / "data" / "hist_oos" / "cache" / "mkt_state_2011_2021.parquet",
    ]
    for mp in mkt_candidates:
        if mp.exists():
            mdf = pl.read_parquet(mp).filter(pl.col("date") <= pl.lit(DISC_MAX_DATE))
            assert_max_date_le_2024(mdf, f"mkt_state:{mp.name}", "date", max_date=DISC_MAX_DATE)
            dts = mdf["date"].to_list()
            for col in mdf.columns:
                if col == "date":
                    continue
                out[f"mkt:{col}"] = pd.Series(mdf[col].to_numpy().astype(np.float64), index=dts)
            break

    # 2. N2 predictions (`N2_expanding_M_hist.parquet`)
    n2_p = root / "research_reframe" / "data" / "hist_oos" / "preds" / "N2_expanding_M_hist.parquet"
    if n2_p.exists():
        n2 = (
            pl.scan_parquet(n2_p)
            .select(pl.col("date").cast(pl.Date), pl.col("prediction").cast(pl.Float64))
            .filter((pl.col("date") <= pl.lit(DISC_MAX_DATE)) & pl.col("prediction").is_finite())
            .collect(engine="streaming")
        )
        assert_max_date_le_2024(n2, "n2_hist_preds", "date", max_date=DISC_MAX_DATE)
        agg = (
            n2.sort(["date", "prediction"], descending=[False, True])
            .group_by("date", maintain_order=True)
            .agg(
                pl.col("prediction").std().alias("n2_cs_std"),
                (pl.col("prediction").quantile(0.90) - pl.col("prediction").quantile(0.10)).alias("n2_d10_minus_d1"),
                pl.col("prediction").head(100).mean().alias("n2_top100_mean"),
            )
            .sort("date")
        )
        dts = agg["date"].to_list()
        for col in ("n2_top100_mean", "n2_cs_std", "n2_d10_minus_d1"):
            out[f"n2:{col}"] = pd.Series(agg[col].to_numpy().astype(np.float64), index=dts)
    return out


def run_gate2(data_root: Path | None = None, out_dir: Path | None = None) -> dict[str, Any]:
    """Execute SIZING §6 Steps 1-3 (V0 ledger, walk-forward p/b cells, Gate 2 Degeneracy + Stage 0)."""
    t0 = time.perf_counter()
    root = Path(data_root) if data_root is not None else quant_root()
    sizing_dir = root / "research_reframe" / "l7" / "sizing"
    cache_dir = sizing_dir / "cache"
    res_dir = Path(out_dir) if out_dir is not None else (sizing_dir / "results")
    cache_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    print("[SIZING Gate 2] Step 1: Building V0 user-fee trade ledger (Discovery 2013–2021)...", flush=True)
    disc_art = build_v0_span_artifacts("discovery", data_root=root)
    print(f"  Discovery V0: {disc_art['score_diag']}", flush=True)

    print("[SIZING Gate 2] Step 1b: Building V0 user-fee trade ledger (Replication 2022–2024)...", flush=True)
    rep_art = build_v0_span_artifacts("replication", data_root=root)
    print(f"  Replication V0: {rep_art['score_diag']}", flush=True)

    # Save V0 trade ledgers & daily V0 curves to cache for later E060 cloud execution
    trades_disc = disc_art["trades_df"]
    trades_rep = rep_art["trades_df"]
    trades_all = pd.concat([trades_disc, trades_rep], ignore_index=True)
    assert max(pd.to_datetime(trades_all["exit_date"]).dt.date) <= REP_MAX_DATE

    pl.from_pandas(trades_disc).write_parquet(cache_dir / "v0_trades_2013_2021_userfee.parquet", compression="zstd")
    pl.from_pandas(trades_rep).write_parquet(cache_dir / "v0_trades_2022_2024_userfee.parquet", compression="zstd")
    pl.from_pandas(disc_art["daily_v0_df"]).write_parquet(cache_dir / "v0_daily_2013_2021_userfee.parquet", compression="zstd")
    pl.from_pandas(rep_art["daily_v0_df"]).write_parquet(cache_dir / "v0_daily_2022_2024_userfee.parquet", compression="zstd")

    # Step 2: Quarterly walk-forward p/b cells on Discovery (2014–2021, calibrated on 2013+ purged trades)
    # and Replication (2022–2024, calibrated on 2013–2021+ purged trades)
    disc_refits = build_quarterly_refit_dates(disc_art["daily_book_df"]["date"].tolist(), DISC_EVAL_START, DISC_MAX_DATE)
    rep_refits = build_quarterly_refit_dates(rep_art["daily_book_df"]["date"].tolist(), REP_START, REP_MAX_DATE)

    print(
        f"[SIZING Gate 2] Step 2: Walk-forward p/b calibration ({len(disc_refits)} disc quarters, {len(rep_refits)} rep quarters)...",
        flush=True,
    )
    degen_results: dict[str, Any] = {}
    daily_ot_by_mode: dict[str, pd.DataFrame] = {}
    refit_meta_by_mode: dict[str, list[dict[str, Any]]] = {}

    for mode in ("exact_net_payoff", "literal_minus_c"):
        ot_disc, r_disc = apply_walkforward_pb_to_daily_book(
            trades_disc, disc_art["daily_book_df"], disc_refits, k_shrink=50.0, cap=0.03, floor=0.0025, cost_mode=mode
        )
        ot_rep, r_rep = apply_walkforward_pb_to_daily_book(
            trades_all, rep_art["daily_book_df"], rep_refits, k_shrink=50.0, cap=0.03, floor=0.0025, cost_mode=mode
        )
        daily_ot_by_mode[mode] = ot_disc
        refit_meta_by_mode[mode] = r_disc
        degen_results[f"discovery_{mode}"] = summarize_degeneracy(ot_disc, f"Discovery 2014-2021 ({mode})")
        degen_results[f"replication_{mode}"] = summarize_degeneracy(ot_rep, f"Replication 2022-2024 ({mode})")

    # Step 3: Stage 0 predictive gate (Discovery 2014–2021 ONLY: O_t -> next non-overlapping 5d V0 return)
    print("[SIZING Gate 2] Step 3: Stage 0 non-overlapping 5d V0 predictive gate (ZERO evaluation returns)...", flush=True)
    target_5d = build_nonoverlapping_5d_v0_returns(disc_art["daily_v0_df"], DISC_EVAL_START, DISC_MAX_DATE, horizon=5, phase=0)

    stage0_primary: dict[str, Any] = {}
    for mode in ("exact_net_payoff", "literal_minus_c"):
        odf = daily_ot_by_mode[mode]
        s_ot = pd.Series(odf["O_t"].to_numpy(dtype=np.float64), index=odf["date"].tolist())
        s_ot_ew = pd.Series(odf["O_t_ew"].to_numpy(dtype=np.float64), index=odf["date"].tolist())
        stage0_primary[f"O_t_{mode}"] = evaluate_stage0_predictor(s_ot, target_5d, min_train=20, hac_lag=4)
        stage0_primary[f"O_t_ew_{mode}"] = evaluate_stage0_predictor(s_ot_ew, target_5d, min_train=20, hac_lag=4)

    # Phase sensitivity (phases 0..4) for primary O_t (exact_net_payoff)
    odf_main = daily_ot_by_mode["exact_net_payoff"]
    s_ot_main = pd.Series(odf_main["O_t"].to_numpy(dtype=np.float64), index=odf_main["date"].tolist())
    phase_check: dict[str, Any] = {}
    for ph in range(5):
        t_ph = build_nonoverlapping_5d_v0_returns(disc_art["daily_v0_df"], DISC_EVAL_START, DISC_MAX_DATE, horizon=5, phase=ph)
        r_ph = evaluate_stage0_predictor(s_ot_main, t_ph, min_train=20, hac_lag=4)
        phase_check[f"phase_{ph}"] = {
            "n_obs_oos": r_ph["n_obs_oos"],
            "ct_oos_r2": r_ph["ct_oos_r2"],
            "cw_hac_t": r_ph["cw_hac_t"],
            "stage0_pass": r_ph["stage0_pass"],
        }

    # Non-gating diagnostic table (§3): L1 dispersion/level, mkt_state, N2
    diag_table: dict[str, Any] = {}
    ddf = disc_art["diag_daily_df"]
    for col in ("l1_top100_mean", "l1_cs_std", "l1_d10_minus_d1"):
        ser = pd.Series(ddf[col].to_numpy(dtype=np.float64), index=ddf["date"].tolist())
        diag_table[f"l1:{col}"] = evaluate_stage0_predictor(ser, target_5d, min_train=20, hac_lag=4)

    extra_preds = _load_extra_stage0_diagnostics(root)
    for k, ser in extra_preds.items():
        diag_table[k] = evaluate_stage0_predictor(ser, target_5d, min_train=20, hac_lag=4)

    summary = {
        "meta": {
            "study": "L7 SIZING v0.2 (I070 / E060) — Gate 2 Pre-Unblinding Degeneracy & Stage 0 Report",
            "hard_date_cap": str(REP_MAX_DATE),
            "zero_evaluation_portfolio_returns": True,
            "elapsed_sec": round(time.perf_counter() - t0, 1),
        },
        "v0_trade_ledger_audit": {
            "discovery_2013_2021": disc_art["score_diag"],
            "replication_2022_2024": rep_art["score_diag"],
        },
        "calibration_refit_summary": {
            "n_disc_quarters": len(disc_refits),
            "n_rep_quarters": len(rep_refits),
            "first_disc_quarter": refit_meta_by_mode["exact_net_payoff"][0],
            "last_disc_quarter": refit_meta_by_mode["exact_net_payoff"][-1],
            "all_disc_quarters": refit_meta_by_mode["exact_net_payoff"],
        },
        "degeneracy_report": degen_results,
        "stage0_primary": stage0_primary,
        "stage0_phase_sensitivity": phase_check,
        "stage0_non_gating_diagnostics": diag_table,
    }

    (res_dir / "gate2_stage0_degeneracy.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    md_path = sizing_dir / "GATE2_STAGE0_DEGENERACY.md"
    _write_gate2_md(summary, md_path)
    print(f"[SIZING Gate 2] DONE in {summary['meta']['elapsed_sec']}s -> {md_path}", flush=True)
    return summary


def _write_gate2_md(s: dict[str, Any], path: Path) -> None:
    v0d = s["v0_trade_ledger_audit"]["discovery_2013_2021"]
    v0r = s["v0_trade_ledger_audit"]["replication_2022_2024"]
    deg_ex = s["degeneracy_report"]["discovery_exact_net_payoff"]
    deg_lit = s["degeneracy_report"]["discovery_literal_minus_c"]
    deg_rep = s["degeneracy_report"]["replication_exact_net_payoff"]
    s0_ex = s["stage0_primary"]["O_t_exact_net_payoff"]
    s0_lit = s["stage0_primary"]["O_t_literal_minus_c"]

    lines = [
        "# L7 SIZING v0.2 (I070 / E060) — Gate 2: Pre-Unblinding Degeneracy & Stage 0 Report",
        "",
        "- **Zero Evaluation Portfolio Returns:** Strictly calibration data, V0 base-book ledger (`EXEC_V2_USER_FEE`), and causal `O_t` ONLY. No Leg A or Leg B portfolio returns were computed.",
        f"- **Hard Date Cap:** `<= {s['meta']['hard_date_cap']}` asserted on every frame.",
        "",
        "## 1. V0 Trade Ledger & Cross-Span Raw Score Scale Continuity (`EXEC_V2_USER_FEE`)",
        "| Span | Closed Trades | Mean Hold (d) | Median Hold (d) | Gross Win Rate | Raw L1 Mean | Raw L1 Std | Raw L1 Q10 / Q50 / Q90 | V0 TO | V0 User Fees (RMB) |",
        "|---|---:|---:|---:|---:|---:|---:|---|---:|---:|",
        f"| Discovery `2013–2021` | {v0d['n_closed_trades']:,} | {v0d['mean_hold_days']} | {v0d['median_hold_days']} | {v0d['gross_win_rate']*100:.2f}% | {v0d['raw_score_mean']:.5f} | {v0d['raw_score_std']:.5f} | `{v0d['raw_score_q10_q50_q90']}` | {v0d['v0_annual_turnover']}x | {v0d['v0_total_fee_user']:,.2f} |",
        f"| Replication `2022–2024` | {v0r['n_closed_trades']:,} | {v0r['mean_hold_days']} | {v0r['median_hold_days']} | {v0r['gross_win_rate']*100:.2f}% | {v0r['raw_score_mean']:.5f} | {v0r['raw_score_std']:.5f} | `{v0r['raw_score_q10_q50_q90']}` | {v0r['v0_annual_turnover']}x | {v0r['v0_total_fee_user']:,.2f} |",
        "",
        "## 2. Unit Consistency Note on Applying Stock Cost `c_i` Outside Calibration",
        "- `f*_cell = p - (1 - p) / b = (p*w - (1-p)*l) / w = E[r_gross] / w` is dimensionless in units of winning-trade magnitude (`w ≈ 6%–10%`).",
        "- **`exact_net_payoff` (unit-consistent):** `b_net = (w - c_i) / (l + c_i)`, `f*_net = p - (1 - p) / b_net`. Crosses zero iff `E[r_gross] == c_i`.",
        "- **`literal_minus_c` (shorthand in §2):** `f*_cell - c_i = (E[r_gross] - w * c_i) / w`, which scales `c_i` down by `w` (`~12–16x`).",
        "- Both are reported below so the architect can lock the exact formula in `PREREG_SIZING.md`.",
        "",
        "## 3. Pre-Unblinding Degeneracy Report (Leg A Calibration Weights Only, `cap=3%`, `floor=0.25%`)",
        "| Metric | Discovery (`exact_net_payoff`) | Discovery (`literal_minus_c`) | Replication (`exact_net_payoff`) |",
        "|---|---:|---:|---:|",
        f"| Days evaluated | {deg_ex['n_days']} | {deg_lit['n_days']} | {deg_rep['n_days']} |",
        f"| Mean weight at 3% cap (%) | **{deg_ex['mean_frac_wt_at_cap_pct']}%** (P50={deg_ex['p50_frac_wt_at_cap_pct']}%, P90={deg_ex['p90_frac_wt_at_cap_pct']}%) | **{deg_lit['mean_frac_wt_at_cap_pct']}%** | {deg_rep['mean_frac_wt_at_cap_pct']}% |",
        f"| Mean names at 0 (`f*_net <= 0`, %) | **{deg_ex['mean_frac_names_at_zero_pct']}%** | **{deg_lit['mean_frac_names_at_zero_pct']}%** | {deg_rep['mean_frac_names_at_zero_pct']}% |",
        f"| Mean active names / base book | {deg_ex['mean_n_active']} / {deg_ex['mean_n_total']} | {deg_lit['mean_n_active']} / {deg_lit['mean_n_total']} | {deg_rep['mean_n_active']} / {deg_rep['mean_n_total']} |",
        f"| Days with 0 active names | {deg_ex['days_zero_active']} | {deg_lit['days_zero_active']} | {deg_rep['days_zero_active']} |",
        f"| Mean weight HHI (Eff. N) | {deg_ex['mean_hhi']} ({deg_ex['mean_eff_n']}) | {deg_lit['mean_hhi']} ({deg_lit['mean_eff_n']}) | {deg_rep['mean_hhi']} ({deg_rep['mean_eff_n']}) |",
        f"| Mean gross `f*_cell` / applied cost | {deg_ex['mean_f_star_gross']} / {deg_ex['mean_c_applied_bps']} bp | {deg_lit['mean_f_star_gross']} / {deg_lit['mean_c_applied_bps']} bp | {deg_rep['mean_f_star_gross']} / {deg_rep['mean_c_applied_bps']} bp |",
        f"| `O_t` mean / std / [P10, P90] | {deg_ex['O_t_stats']['mean']} / {deg_ex['O_t_stats']['std']} / [{deg_ex['O_t_stats']['p10']}, {deg_ex['O_t_stats']['p90']}] | {deg_lit['O_t_stats']['mean']} / {deg_lit['O_t_stats']['std']} / [{deg_lit['O_t_stats']['p10']}, {deg_lit['O_t_stats']['p90']}] | {deg_rep['O_t_stats']['mean']} / {deg_rep['O_t_stats']['std']} / [{deg_rep['O_t_stats']['p10']}, {deg_rep['O_t_stats']['p90']}] |",
        f"| `e_t` mean / std / min / %<1.0 | {deg_ex['e_t_stats']['mean']} / {deg_ex['e_t_stats']['std']} / {deg_ex['e_t_stats']['min']} / {deg_ex['e_t_stats']['pct_days_lt_100']}% | {deg_lit['e_t_stats']['mean']} / {deg_lit['e_t_stats']['std']} / {deg_lit['e_t_stats']['min']} / {deg_lit['e_t_stats']['pct_days_lt_100']}% | {deg_rep['e_t_stats']['mean']} / {deg_rep['e_t_stats']['std']} / {deg_rep['e_t_stats']['min']} / {deg_rep['e_t_stats']['pct_days_lt_100']}% |",
        f"| **Pre-declared >50% Trigger** | `{deg_ex['recommended_weight_rule']}` | `{deg_lit['recommended_weight_rule']}` | `{deg_rep['recommended_weight_rule']}` |",
        "",
        "### 3.1 Per-Year Discovery Degeneracy (`exact_net_payoff`)",
        "| Year | Days | Wt at Cap (%) | Names at 0 (%) | Active N | HHI | Mean `O_t` | Std `O_t` | Mean `e_t` |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for yr, r in deg_ex["per_year"].items():
        lines.append(
            f"| {yr} | {r['n_days']} | {r['wt_at_cap_pct']}% | {r['names_at_zero_pct']}% | {r['mean_n_active']} | "
            f"{r['mean_hhi']} | {r['O_t_mean']} | {r['O_t_std']} | {r['e_t_mean']} |"
        )

    lines.extend([
        "",
        "## 4. Stage 0 Predictive Gate (`2014–2021`, Next Non-Overlapping 5-Day V0 Return)",
        "Required (ALL 4): `CT OOS R² >= 0.005`, `Clark–West HAC t >= 1.96`, `ex-2015` same sign, `>= 5/8` positive years.",
        "",
        "| Predictor | OOS N | IS r | CT OOS `R²` | CW HAC `t` | CW `p_1s` | `ex-2015 R²` (`t`) | Pos Yrs (`R²` / `CW`) | **Stage 0 Gate** |",
        "|---|---:|---:|---:|---:|---:|---|---|:---:|",
    ])
    for nm, r in s["stage0_primary"].items():
        lines.append(
            f"| **`{nm}`** | {r['n_obs_oos']} | {r['in_sample_pearson']:+.4f} | `{r['ct_oos_r2']:+.6f}` | `{r['cw_hac_t']:+.3f}` | {r['cw_p_1s']:.4f} | "
            f"{r['ex2015_r2']:+.5f} ({r['ex2015_cw_t']:+.2f}) | {r['pos_years_r2']} / {r['pos_years_cw']} | **{'PASS' if r['stage0_pass'] else 'FAIL'}** |"
        )

    lines.extend([
        "",
        "### 4.1 Stage 0 Phase Sensitivity (`O_t_exact_net_payoff`, offsets `0..4`)",
        "| Phase | OOS N | CT OOS `R²` | CW HAC `t` | Gate |",
        "|---|---:|---:|---:|:---:|",
    ])
    for ph, r in s["stage0_phase_sensitivity"].items():
        lines.append(f"| `{ph}` | {r['n_obs_oos']} | `{r['ct_oos_r2']:+.6f}` | `{r['cw_hac_t']:+.3f}` | {'PASS' if r['stage0_pass'] else 'FAIL'} |")

    lines.extend([
        "",
        "### 4.2 Per-Year Stage 0 Breakdown (`O_t_exact_net_payoff`)",
        "| Year | N (5d periods) | CT OOS `R²` | CW mean (`×1e-4`) |",
        "|---:|---:|---:|---:|",
    ])
    for yr, r in s0_ex["per_year"].items():
        lines.append(f"| {yr} | {r['n']} | {r['ct_oos_r2']:+.5f} | {r['cw_mean_x1e4']:+.4f} |")

    lines.extend([
        "",
        "## 5. Non-Gating Stage 0 Diagnostic Table (`L1` Dispersion, `mkt_state`, `N2`)",
        "| Predictor | OOS N | IS r | CT OOS `R²` | CW HAC `t` | `ex-2015 R²` (`t`) | Pos Yrs (`R²` / `CW`) |",
        "|---|---:|---:|---:|---:|---|---:|",
    ])
    for nm, r in s["stage0_non_gating_diagnostics"].items():
        if r.get("n_obs_oos", 0) == 0:
            continue
        lines.append(
            f"| `{nm}` | {r['n_obs_oos']} | {r['in_sample_pearson']:+.4f} | {r['ct_oos_r2']:+.6f} | {r['cw_hac_t']:+.3f} | "
            f"{r['ex2015_r2']:+.5f} ({r['ex2015_cw_t']:+.2f}) | {r['pos_years_r2']} / {r['pos_years_cw']} |"
        )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Run SIZING Gate 2 (Degeneracy Report + Stage 0 Table).")
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--output-dir", type=Path, default=None)
    args = ap.parse_args()
    run_gate2(data_root=args.data_root, out_dir=args.output_dir)


if __name__ == "__main__":
    main()
