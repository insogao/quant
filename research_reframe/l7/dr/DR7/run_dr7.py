"""DR7: Score -> Log-Growth Curve (50 percentile bins, H5, O2 P1 Therapeutic Window).

Strictly follows `D:\\quant\\research_reframe\\l7\\dr\\DR7\\PREREG.md`.
Measures realised H5 log-growth and arithmetic return across 50 score percentile bins
(both bin-portfolio and single-stock) plus 20%-wide finite-M windows.
2022-2024 is already spent -> descriptive / candidate-only.
"""
from __future__ import annotations

from research_reframe.common.config import apply_cpu_env_defaults

apply_cpu_env_defaults(polars_threads=6)

import datetime as dt
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from research_reframe.common.config import (
    EXPERIMENTS_CSV_PATH,
    IDEAS_CSV_PATH,
    REFRAME_ROOT,
    assert_max_date_le_2024,
    sha256_file,
)
from research_reframe.common.data import (
    is_bse_expr,
    load_explicit_predictions,
    load_truncated_panel,
)
from research_reframe.common.logging import (
    append_experiment_csv,
    append_idea_csv,
    log_attempt,
)
from research_reframe.common.report import (
    TRADING_DAYS_PER_YEAR_CN,
    format_three_lens_returns_table,
    geometric_summary,
    purge_label_window_dates,
)
from research_reframe.common.resources import check_memory_headroom, tree_rss_gib
from research_reframe.l7.dr.dr_utils import next_free_csv_id

DR7_DIR = REFRAME_ROOT / "l7" / "dr" / "DR7"
RESULTS_DIR = DR7_DIR / "results"
PREREG_PATH = DR7_DIR / "PREREG.md"
REPORT_PATH = DR7_DIR / "REPORT.md"

N_BINS: int = 50
HORIZON: int = 5
N_BOOT: int = 2000
N_PERM: int = 200
MEAN_BLOCK: float = 20.0
SEED_DR7: int = 2026120407


def _cohort_geo_metrics(dates_idx: list[dt.date], h5_rets: np.ndarray) -> dict[str, float]:
    """Compute phase-averaged non-overlapping H5 portfolio metrics (CAGR, log-growth x242, MDD, Calmar, Sharpe)."""
    r = np.asarray(h5_rets, dtype=np.float64)
    n = len(r)
    if n < 10:
        return {
            "days": n,
            "annual_return": np.nan,
            "log_growth": np.nan,
            "arith_bp_d": np.nan,
            "vol_drag_bp_d": np.nan,
            "max_drawdown": np.nan,
            "calmar": np.nan,
            "sharpe": np.nan,
        }
    ann_factor = TRADING_DAYS_PER_YEAR_CN / float(HORIZON)
    cagr_factor = 252.0 / float(HORIZON)
    cagrs, lgs, mdds, calmars, sharpes, arith_bps, vdrag_bps = [], [], [], [], [], [], []
    for phase in range(HORIZON):
        sub = r[phase::HORIZON]
        sub = sub[np.isfinite(sub)]
        if len(sub) < 5:
            continue
        lr = np.log1p(np.maximum(sub, -0.999999))
        nav = np.cumprod(1.0 + sub)
        pk = np.maximum.accumulate(np.r_[1.0, nav])[1:]
        mdd = float(np.min(nav / pk - 1.0))
        cagr = float(nav[-1] ** (cagr_factor / len(sub)) - 1.0) if nav[-1] > 0 else -1.0
        lg = float(np.mean(lr) * ann_factor)
        mu = float(np.mean(sub))
        var = float(np.var(sub, ddof=1)) if len(sub) > 1 else 0.0
        sd = math.sqrt(var)
        sh = float(mu / sd * math.sqrt(cagr_factor)) if sd > 0 else np.nan
        cal = float(cagr / abs(mdd)) if mdd < -1e-12 else np.nan
        cagrs.append(cagr)
        lgs.append(lg)
        mdds.append(mdd)
        calmars.append(cal)
        sharpes.append(sh)
        arith_bps.append(mu / HORIZON * 1e4)
        vdrag_bps.append(0.5 * var / HORIZON * 1e4)
    return {
        "days": int(n),
        "annual_return": float(np.nanmean(cagrs)),
        "log_growth": float(np.nanmean(lgs)),
        "arith_bp_d": float(np.nanmean(arith_bps)),
        "vol_drag_bp_d": float(np.nanmean(vdrag_bps)),
        "max_drawdown": float(np.nanmean(mdds)),
        "calmar": float(np.nanmean(calmars)),
        "sharpe": float(np.nanmean(sharpes)),
    }


def compute_50bin_curves(
    df: pl.DataFrame,
    *,
    rng: np.random.Generator,
    run_bootstrap: bool = True,
) -> dict[str, Any]:
    """Compute 50-bin H5 portfolio & single-stock curves and stationary-bootstrap peak CIs."""
    sub = df.filter(pl.col("prediction").is_finite() & pl.col("hold_exec5").is_finite())
    # Keep days with >= 500 valid stocks
    day_cnt = sub.group_by("date").agg(pl.len().alias("_n")).filter(pl.col("_n") >= 500)
    sub = sub.join(day_cnt.select("date"), on="date", how="inner")

    # Assign 50 equal-count percentile bins (1 = worst 2%, 50 = top 2%)
    binned = (
        sub.with_columns(
            pl.col("prediction").rank(method="ordinal").over("date").alias("_rk"),
            pl.len().over("date").alias("_cnt"),
        )
        .with_columns(
            (((pl.col("_rk") - 1) * N_BINS // pl.col("_cnt")) + 1)
            .clip(1, N_BINS)
            .cast(pl.Int32)
            .alias("bin"),
            (1.0 + pl.col("hold_exec5").clip(-0.999999, None)).log().alias("log_r5"),
            (pl.col("hold_exec5") < -0.15).cast(pl.Float64).alias("left_tail_15"),
        )
    )

    # Daily bin aggregates: portfolio mean return, single-stock mean log return, cross-sectional std
    daily_agg = (
        binned.group_by(["date", "bin"])
        .agg(
            pl.col("hold_exec5").mean().alias("port_r5"),
            pl.col("log_r5").mean().alias("indiv_log_r5"),
            pl.col("hold_exec5").std(ddof=1).alias("indiv_sd5"),
            pl.col("left_tail_15").mean().alias("left_tail_rate"),
            pl.len().alias("n_stocks"),
        )
        .sort(["date", "bin"])
    )

    dates = sorted(daily_agg["date"].unique().to_list())
    n_days = len(dates)
    d_map = {d: i for i, d in enumerate(dates)}

    port_r = np.full((n_days, N_BINS), np.nan, dtype=np.float64)
    indiv_lr = np.full((n_days, N_BINS), np.nan, dtype=np.float64)
    indiv_sd = np.full((n_days, N_BINS), np.nan, dtype=np.float64)
    lt_rate = np.full((n_days, N_BINS), np.nan, dtype=np.float64)

    for d_v, b_v, pr_v, ilr_v, isd_v, lt_v, _ in daily_agg.iter_rows():
        di = d_map[d_v]
        bi = int(b_v) - 1
        port_r[di, bi] = float(pr_v)
        indiv_lr[di, bi] = float(ilr_v)
        indiv_sd[di, bi] = float(isd_v) if isd_v is not None else np.nan
        lt_rate[di, bi] = float(lt_v)

    port_lr = np.log1p(np.maximum(port_r, -0.999999))
    ann_scale = TRADING_DAYS_PER_YEAR_CN / float(HORIZON)

    bin_rows: list[dict[str, Any]] = []
    for b in range(N_BINS):
        cm = _cohort_geo_metrics(dates, port_r[:, b])
        mu_p = float(np.nanmean(port_r[:, b]) * ann_scale)
        g_p = float(np.nanmean(port_lr[:, b]) * ann_scale)
        v_p = float(0.5 * np.nanvar(port_r[:, b], ddof=1) * ann_scale)
        g_i = float(np.nanmean(indiv_lr[:, b]) * ann_scale)
        sd_i = float(np.nanmean(indiv_sd[:, b]))
        v_i = float(0.5 * (sd_i**2) * ann_scale)
        lt_i = float(np.nanmean(lt_rate[:, b]))
        bin_rows.append(
            {
                "bin": b + 1,
                "pct_lo": b * 2,
                "pct_hi": (b + 1) * 2,
                "port_arith_ann": mu_p,
                "port_log_growth_ann": g_p,
                "port_vol_drag_ann": v_p,
                "indiv_arith_ann": mu_p,
                "indiv_log_growth_ann": g_i,
                "indiv_xs_sd5": sd_i,
                "indiv_vol_drag_ann": v_i,
                "left_tail_15_rate": lt_i,
                **cm,
            }
        )

    g_port_vec = np.array([r["port_log_growth_ann"] for r in bin_rows], dtype=np.float64)
    mu_port_vec = np.array([r["port_arith_ann"] for r in bin_rows], dtype=np.float64)
    g_indiv_vec = np.array([r["indiv_log_growth_ann"] for r in bin_rows], dtype=np.float64)

    peak_g_port = int(np.nanargmax(g_port_vec)) + 1
    peak_mu_port = int(np.nanargmax(mu_port_vec)) + 1
    peak_g_indiv = int(np.nanargmax(g_indiv_vec)) + 1

    boot_stats: dict[str, Any] = {}
    if run_bootstrap and n_days >= 30:
        p_restart = 1.0 / MEAN_BLOCK
        b_pg_port = np.empty(N_BOOT, dtype=np.int32)
        b_pmu_port = np.empty(N_BOOT, dtype=np.int32)
        b_pg_indiv = np.empty(N_BOOT, dtype=np.int32)
        b_diff_g_peak_vs_50 = np.empty(N_BOOT, dtype=np.float64)
        b_diff_g_45_49_vs_50 = np.empty(N_BOOT, dtype=np.float64)
        b_diff_indiv_peak_vs_50 = np.empty(N_BOOT, dtype=np.float64)

        obs_g_peak_vs_50 = float(g_port_vec[peak_g_port - 1] - g_port_vec[N_BINS - 1])
        obs_g_45_49_vs_50 = float(np.mean(g_port_vec[44:49]) - g_port_vec[N_BINS - 1])
        obs_indiv_peak_vs_50 = float(g_indiv_vec[peak_g_indiv - 1] - g_indiv_vec[N_BINS - 1])

        for rep in range(N_BOOT):
            idx = np.empty(n_days, dtype=np.int32)
            idx[0] = int(rng.integers(0, n_days))
            rs = rng.random(n_days - 1) < p_restart
            fr = rng.integers(0, n_days, size=n_days - 1)
            for t in range(1, n_days):
                idx[t] = fr[t - 1] if rs[t - 1] else (idx[t - 1] + 1) % n_days
            gp_b = np.nanmean(port_lr[idx], axis=0) * ann_scale
            mup_b = np.nanmean(port_r[idx], axis=0) * ann_scale
            gi_b = np.nanmean(indiv_lr[idx], axis=0) * ann_scale

            b_pg_port[rep] = int(np.nanargmax(gp_b)) + 1
            b_pmu_port[rep] = int(np.nanargmax(mup_b)) + 1
            b_pg_indiv[rep] = int(np.nanargmax(gi_b)) + 1
            b_diff_g_peak_vs_50[rep] = float(gp_b[peak_g_port - 1] - gp_b[N_BINS - 1])
            b_diff_g_45_49_vs_50[rep] = float(np.mean(gp_b[44:49]) - gp_b[N_BINS - 1])
            b_diff_indiv_peak_vs_50[rep] = float(gi_b[peak_g_indiv - 1] - gi_b[N_BINS - 1])

        def _p_two(boot_arr: np.ndarray, obs_v: float) -> float:
            c = boot_arr - obs_v
            return float((1 + np.sum(np.abs(c) >= abs(obs_v))) / (N_BOOT + 1))

        boot_stats = {
            "peak_g_port_ci95": [float(np.quantile(b_pg_port, 0.025)), float(np.quantile(b_pg_port, 0.975))],
            "peak_mu_port_ci95": [float(np.quantile(b_pmu_port, 0.025)), float(np.quantile(b_pmu_port, 0.975))],
            "peak_g_indiv_ci95": [float(np.quantile(b_pg_indiv, 0.025)), float(np.quantile(b_pg_indiv, 0.975))],
            "delta_peak_mu_minus_g_port_ci95": [
                float(np.quantile(b_pmu_port - b_pg_port, 0.025)),
                float(np.quantile(b_pmu_port - b_pg_port, 0.975)),
            ],
            "delta_peak_mu_minus_g_indiv_ci95": [
                float(np.quantile(b_pmu_port - b_pg_indiv, 0.025)),
                float(np.quantile(b_pmu_port - b_pg_indiv, 0.975)),
            ],
            "obs_g_peak_minus_bin50": obs_g_peak_vs_50,
            "p_g_peak_minus_bin50": _p_two(b_diff_g_peak_vs_50, obs_g_peak_vs_50),
            "obs_g_45_49_minus_bin50": obs_g_45_49_vs_50,
            "p_g_45_49_minus_bin50": _p_two(b_diff_g_45_49_vs_50, obs_g_45_49_vs_50),
            "obs_indiv_peak_minus_bin50": obs_indiv_peak_vs_50,
            "p_indiv_peak_minus_bin50": _p_two(b_diff_indiv_peak_vs_50, obs_indiv_peak_vs_50),
            "frac_boot_peak_g_port_lt_50": float(np.mean(b_pg_port < N_BINS)),
            "frac_boot_peak_g_indiv_lt_50": float(np.mean(b_pg_indiv < N_BINS)),
        }

    # Build portfolio returns for key slices (Bin 50, Peak-g Bin, Top-10% D10, Mid Bin 25, Bin 1, EW)
    key_series = {
        "Bin 50 (Top 2%)": port_r[:, 49],
        f"Peak-g Bin ({peak_g_port})": port_r[:, peak_g_port - 1],
        "Top 10% (Bins 46-50)": np.nanmean(port_r[:, 45:50], axis=1),
        "Near-Top (Bins 41-45)": np.nanmean(port_r[:, 40:45], axis=1),
        "Mid (Bin 25)": port_r[:, 24],
        "Bottom 2% (Bin 1)": port_r[:, 0],
        "EW Universe (All 50 Bins)": np.nanmean(port_r, axis=1),
    }

    return {
        "n_days": n_days,
        "dates": dates,
        "peak_g_port": peak_g_port,
        "peak_mu_port": peak_mu_port,
        "peak_g_indiv": peak_g_indiv,
        "bins": bin_rows,
        "boot": boot_stats,
        "key_series": key_series,
    }


def compute_sliding_20pct_windows(df: pl.DataFrame, rng: np.random.Generator, n_draws: int = 100) -> list[dict[str, Any]]:
    """O2 P1 check: 17 sliding 20%-wide windows [p, p+20%], p=0,5..80, finite M=10 and M=100 draws."""
    sub = df.filter(pl.col("prediction").is_finite() & pl.col("hold_exec5").is_finite())
    day_cnt = sub.group_by("date").agg(pl.len().alias("_n")).filter(pl.col("_n") >= 500)
    sub = sub.join(day_cnt.select("date"), on="date", how="inner").with_columns(
        (pl.col("prediction").rank(method="ordinal").over("date") / pl.len().over("date")).alias("pct")
    )

    # Pre-split daily arrays sorted by pct
    day_arrays: list[tuple[np.ndarray, np.ndarray]] = []
    for grp in sub.sort(["date", "pct"]).partition_by("date", as_dict=False):
        day_arrays.append((grp["pct"].to_numpy(), grp["hold_exec5"].to_numpy()))

    ann_scale = TRADING_DAYS_PER_YEAR_CN / float(HORIZON)
    rows: list[dict[str, Any]] = []
    for p_lo in range(0, 85, 5):
        lo, hi = p_lo / 100.0, (p_lo + 20) / 100.0
        n_d = len(day_arrays)
        full_w = np.empty(n_d, dtype=np.float64)
        m100_g = np.zeros(n_draws, dtype=np.float64)
        m10_g = np.zeros(n_draws, dtype=np.float64)
        m100_mu = np.zeros(n_draws, dtype=np.float64)
        m10_mu = np.zeros(n_draws, dtype=np.float64)

        for di, (pcts, rets) in enumerate(day_arrays):
            i0 = int(np.searchsorted(pcts, lo, side="left"))
            i1 = int(np.searchsorted(pcts, hi, side="right"))
            pool = rets[i0:i1]
            if len(pool) < 20:
                full_w[di] = np.nan
                continue
            full_w[di] = float(np.mean(pool))
            # Sample n_draws random M=100 and M=10 portfolios
            idx100 = rng.integers(0, len(pool), size=(n_draws, 100))
            r100 = pool[idx100].mean(axis=1)
            m100_mu += r100
            m100_g += np.log1p(np.maximum(r100, -0.999999))

            idx10 = rng.integers(0, len(pool), size=(n_draws, 10))
            r10 = pool[idx10].mean(axis=1)
            m10_mu += r10
            m10_g += np.log1p(np.maximum(r10, -0.999999))

        valid_d = int(np.sum(np.isfinite(full_w)))
        rows.append(
            {
                "window": f"[{p_lo}%, {p_lo+20}%]",
                "p_lo": p_lo,
                "full_arith_ann": float(np.nanmean(full_w) * ann_scale),
                "full_log_growth_ann": float(np.nanmean(np.log1p(np.maximum(full_w, -0.999999))) * ann_scale),
                "m100_arith_ann": float(np.mean(m100_mu / max(valid_d, 1)) * ann_scale),
                "m100_log_growth_ann": float(np.mean(m100_g / max(valid_d, 1)) * ann_scale),
                "m10_arith_ann": float(np.mean(m10_mu / max(valid_d, 1)) * ann_scale),
                "m10_log_growth_ann": float(np.mean(m10_g / max(valid_d, 1)) * ann_scale),
            }
        )
    return rows


def main() -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    prereg_sha = sha256_file(PREREG_PATH)
    print(f"[DR7] PREREG sha256: {prereg_sha}")

    panel = load_truncated_panel(
        use_cache=True,
        columns=["date", "symbol", "hold_exec5", "hold_resid5", "is_bse", "size_group"],
    )
    assert_max_date_le_2024(panel, "dr7_panel")
    pred = load_explicit_predictions()
    assert_max_date_le_2024(pred, "dr7_pred")

    joined = pred.join(panel, on=["date", "symbol"], how="inner")
    assert_max_date_le_2024(joined, "dr7_joined")

    cal_dates = sorted(panel["date"].unique().to_list())
    purged_dates = purge_label_window_dates(cal_dates, horizon=HORIZON)

    rng = np.random.default_rng(SEED_DR7)

    res_full = compute_50bin_curves(joined, rng=rng, run_bootstrap=True)
    res_exbse = compute_50bin_curves(joined.filter(~pl.col("is_bse")), rng=rng, run_bootstrap=True)
    res_exep = compute_50bin_curves(
        joined.filter(~pl.col("date").is_in(list(purged_dates))), rng=rng, run_bootstrap=True
    )

    res_by_yr: dict[str, Any] = {}
    for yr in (2022, 2023, 2024):
        res_by_yr[str(yr)] = compute_50bin_curves(
            joined.filter(pl.col("date").dt.year() == yr), rng=rng, run_bootstrap=False
        )

    # Permutation null check (within-day score shuffle, B=200)
    perm_spreads = np.empty(N_PERM, dtype=np.float64)
    ann_scale = TRADING_DAYS_PER_YEAR_CN / float(HORIZON)
    sub_v = joined.filter(pl.col("prediction").is_finite() & pl.col("hold_exec5").is_finite())
    day_r_list = [g["hold_exec5"].to_numpy() for g in sub_v.partition_by("date", as_dict=False) if len(g) >= 500]
    for b in range(N_PERM):
        b50 = np.empty(len(day_r_list), dtype=np.float64)
        b1 = np.empty(len(day_r_list), dtype=np.float64)
        for di, arr in enumerate(day_r_list):
            k_sz = max(1, len(arr) // N_BINS)
            idx_s = rng.choice(len(arr), size=2 * k_sz, replace=False)
            b50[di] = float(np.mean(arr[idx_s[:k_sz]]))
            b1[di] = float(np.mean(arr[idx_s[k_sz:]]))
        perm_spreads[b] = float((np.mean(np.log1p(b50)) - np.mean(np.log1p(b1))) * ann_scale)

    win20_full = compute_sliding_20pct_windows(joined, rng=rng, n_draws=100)
    win20_exep = compute_sliding_20pct_windows(
        joined.filter(~pl.col("date").is_in(list(purged_dates))), rng=rng, n_draws=100
    )

    # Verdict evaluation
    full_ci = res_full["boot"]["peak_g_port_ci95"]
    exep_ci = res_exep["boot"]["peak_g_port_ci95"]
    full_interior = full_ci[1] < N_BINS and res_full["boot"]["p_g_peak_minus_bin50"] < 0.05
    exep_interior = exep_ci[1] < N_BINS and res_exep["boot"]["p_g_peak_minus_bin50"] < 0.05
    indiv_interior = (
        res_full["boot"]["peak_g_indiv_ci95"][1] < N_BINS
        and res_full["boot"]["p_indiv_peak_minus_bin50"] < 0.05
    )

    if full_interior or exep_interior:
        verdict = "INTERIOR_PEAK"
    elif indiv_interior:
        verdict = "SINGLE_STOCK_ONLY_INTERIOR"
    else:
        verdict = "TOP_MONOTONIC"

    # Build opening returns table for key score bands across Full / ex-BSE / ex-2024-09..11 / 2022 / 2023 / 2024
    ret_rows: list[dict[str, Any]] = []
    variants_spec = [
        ("Bin 50 (Top 2%, H5)", 49, 50),
        (f"Peak-g Bin {res_full['peak_g_port']} (H5)", res_full["peak_g_port"] - 1, res_full["peak_g_port"]),
        ("Top 10% D10 (Bins 46–50, H5)", 45, 50),
        ("Mid Bin 25 (H5)", 24, 25),
        ("Bottom 2% Bin 1 (H5)", 0, 1),
        ("EW Universe (All 50 Bins, H5)", 0, 50),
    ]

    # Helper to extract cohort-averaged returns row for a bin range [b0, b1)
    def _extract_lens_row(v_name: str, lens_name: str, res_obj: dict[str, Any], b0: int, b1: int) -> dict[str, Any]:
        # Recompute mean return across bins b0..b1-1 from bin_rows or daily
        # Use exact daily port_r for single bin or averaged series
        if b1 - b0 == 1:
            r_row = res_obj["bins"][b0]
            return {
                "variant": v_name,
                "lens": lens_name,
                "days": r_row["days"],
                "annual_return": r_row["annual_return"],
                "log_growth": r_row["log_growth"],
                "arith_bp_d": r_row["arith_bp_d"],
                "vol_drag_bp_d": r_row["vol_drag_bp_d"],
                "max_drawdown": r_row["max_drawdown"],
                "calmar": r_row["calmar"],
                "sharpe": r_row["sharpe"],
                "annual_turnover": float("nan"),
            }
        key = "Top 10% (Bins 46-50)" if (b0 == 45 and b1 == 50) else "EW Universe (All 50 Bins)"
        cm = _cohort_geo_metrics(res_obj["dates"], res_obj["key_series"][key])
        return {
            "variant": v_name,
            "lens": lens_name,
            "days": cm["days"],
            "annual_return": cm["annual_return"],
            "log_growth": cm["log_growth"],
            "arith_bp_d": cm["arith_bp_d"],
            "vol_drag_bp_d": cm["vol_drag_bp_d"],
            "max_drawdown": cm["max_drawdown"],
            "calmar": cm["calmar"],
            "sharpe": cm["sharpe"],
            "annual_turnover": float("nan"),
        }

    for v_name, b0, b1 in variants_spec:
        ret_rows.append(_extract_lens_row(v_name, "Full", res_full, b0, b1))
        ret_rows.append(_extract_lens_row(v_name, "ex-BSE", res_exbse, b0, b1))
        ret_rows.append(_extract_lens_row(v_name, "ex-2024-09..11", res_exep, b0, b1))
        for yr in ("2022", "2023", "2024"):
            ret_rows.append(_extract_lens_row(v_name, yr, res_by_yr[yr], b0, b1))

    elapsed = time.perf_counter() - t0
    check_memory_headroom("dr7_end")
    rss_now = tree_rss_gib()

    pd.DataFrame(res_full["bins"]).to_csv(RESULTS_DIR / "dr7_bins_full.csv", index=False)
    pd.DataFrame(res_exbse["bins"]).to_csv(RESULTS_DIR / "dr7_bins_exbse.csv", index=False)
    pd.DataFrame(res_exep["bins"]).to_csv(RESULTS_DIR / "dr7_bins_ex_2024_09_11.csv", index=False)
    pd.DataFrame(win20_full).to_csv(RESULTS_DIR / "dr7_windows20_full.csv", index=False)
    pd.DataFrame(win20_exep).to_csv(RESULTS_DIR / "dr7_windows20_exep.csv", index=False)

    def _strip(obj: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in obj.items() if k not in ("dates", "key_series")}

    summary = {
        "test_id": "DR7",
        "prereg_sha256": prereg_sha,
        "verdict": verdict,
        "full": _strip(res_full),
        "ex_bse": _strip(res_exbse),
        "ex_2024_09_11": _strip(res_exep),
        "by_year": {y: {"peak_g_port": v["peak_g_port"], "peak_mu_port": v["peak_mu_port"], "peak_g_indiv": v["peak_g_indiv"]} for y, v in res_by_yr.items()},
        "perm_null_b50_minus_b1_sd": float(np.std(perm_spreads, ddof=1)),
        "windows20_full": win20_full,
        "windows20_exep": win20_exep,
        "elapsed_sec": elapsed,
        "rss_gib": rss_now,
    }
    (RESULTS_DIR / "dr7_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Write REPORT.md
    ret_md = format_three_lens_returns_table(ret_rows)

    def _peak_row(label: str, r: dict[str, Any]) -> str:
        b = r.get("boot", {})
        ci_gp = f"[{b['peak_g_port_ci95'][0]:.0f}, {b['peak_g_port_ci95'][1]:.0f}]" if b else "—"
        ci_mp = f"[{b['peak_mu_port_ci95'][0]:.0f}, {b['peak_mu_port_ci95'][1]:.0f}]" if b else "—"
        ci_gi = f"[{b['peak_g_indiv_ci95'][0]:.0f}, {b['peak_g_indiv_ci95'][1]:.0f}]" if b else "—"
        p_gp = f"{b['p_g_peak_minus_bin50']:.4f}" if b else "—"
        p_gi = f"{b['p_indiv_peak_minus_bin50']:.4f}" if b else "—"
        g50 = r["bins"][49]["port_log_growth_ann"]
        gp = r["bins"][r["peak_g_port"] - 1]["port_log_growth_ann"]
        gi50 = r["bins"][49]["indiv_log_growth_ann"]
        gip = r["bins"][r["peak_g_indiv"] - 1]["indiv_log_growth_ann"]
        return (
            f"| {label} | {r['n_days']} | Bin **{r['peak_mu_port']}** {ci_mp} | "
            f"Bin **{r['peak_g_port']}** {ci_gp} | {gp:+.2%} vs {g50:+.2%} (`p={p_gp}`) | "
            f"Bin **{r['peak_g_indiv']}** {ci_gi} | {gip:+.2%} vs {gi50:+.2%} (`p={p_gi}`) |"
        )

    lines = [
        "# DR7 — Score → Log-Growth Curve (50 Percentile Bins, H5)",
        "",
        f"- **Verdict:** **`{verdict}`** (Full: Portfolio `argmax(g)` = Bin **{res_full['peak_g_port']}** vs `argmax(μ)` = Bin **{res_full['peak_mu_port']}**; Single-stock `argmax(g)` = Bin **{res_full['peak_g_indiv']}**; `ex-2024-09..11`: Portfolio `argmax(g)` = Bin **{res_exep['peak_g_port']}**, Single-stock `argmax(g)` = Bin **{res_exep['peak_g_indiv']}**).",
        f"- **Data discipline:** **`2022–2024` is already spent; all results here are descriptive / candidate-only.** Cost-free H5 `hold_exec5` bin portfolios (`turnover = —`); strictly `date <= 2024-12-31` asserted on every load.",
        f"- **Pre-registration:** [`PREREG.md`](file:///D:/quant/research_reframe/l7/dr/DR7/PREREG.md) (`sha256`: `{prereg_sha}`).",
        "",
        "## 1. Opening Returns Table (Key Score Bands, H5 Phase-Averaged, Cost-Free)",
        "",
        ret_md,
        "",
        "## 2. Frozen Primary — Log-Growth Peak vs Arithmetic Peak (50 Bins, H5)",
        "",
        "| Lens / Year | Days | Port `argmax(μ)` [95% CI] | Port `argmax(g)` [95% CI] | Port `g(peak)` vs `g(Bin 50)` | Indiv `argmax(g)` [95% CI] | Indiv `g(peak)` vs `g(Bin 50)` |",
        "|---|---:|---|---|---|---|---|",
        _peak_row("**Full**", res_full),
        _peak_row("**ex-BSE**", res_exbse),
        _peak_row("**ex-2024-09..11**", res_exep),
        _peak_row("2022", res_by_yr["2022"]),
        _peak_row("2023", res_by_yr["2023"]),
        _peak_row("2024", res_by_yr["2024"]),
        "",
        "## 3. Selected Bins Along the 50-Bin Curve (Full vs ex-2024-09..11)",
        "",
        "| Bin | Pct Range | Full Port `μ` (Ann) | Full Port `g` (Ann) | Full Indiv `g` (Ann) | Full XS Vol (H5) | Full Left-Tail `<-15%` | ex-ep Port `μ` | ex-ep Port `g` | ex-ep Indiv `g` |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    show_bins = [1, 2, 5, 10, 15, 20, 25, 30, 35, 40, 42, 44, 45, 46, 47, 48, 49, 50]
    for b_num in show_bins:
        bf = res_full["bins"][b_num - 1]
        be = res_exep["bins"][b_num - 1]
        lines.append(
            f"| {b_num} | [{bf['pct_lo']}%, {bf['pct_hi']}%) | "
            f"{bf['port_arith_ann']:+.2%} | {bf['port_log_growth_ann']:+.2%} | "
            f"{bf['indiv_log_growth_ann']:+.2%} | {bf['indiv_xs_sd5']*100:.2f}% | "
            f"{bf['left_tail_15_rate']*100:.2f}% | {be['port_arith_ann']:+.2%} | "
            f"{be['port_log_growth_ann']:+.2%} | {be['indiv_log_growth_ann']:+.2%} |"
        )

    # 20%-wide finite-M windows summary
    best_w_full_100 = max(win20_full, key=lambda r: r["m100_log_growth_ann"])
    best_w_full_10 = max(win20_full, key=lambda r: r["m10_log_growth_ann"])
    best_w_exep_100 = max(win20_exep, key=lambda r: r["m100_log_growth_ann"])
    best_w_exep_10 = max(win20_exep, key=lambda r: r["m10_log_growth_ann"])

    lines.extend(
        [
            "",
            "## 4. Sliding 20%-Wide Windows (`M=100` & `M=10` Finite Diversification, O2 P1)",
            "",
            f"- **Full:** `M=100` peak at `{best_w_full_100['window']}` (`g={best_w_full_100['m100_log_growth_ann']:+.2%}` vs `[80%, 100%]` `{win20_full[-1]['m100_log_growth_ann']:+.2%}`); `M=10` peak at `{best_w_full_10['window']}` (`g={best_w_full_10['m10_log_growth_ann']:+.2%}` vs `[80%, 100%]` `{win20_full[-1]['m10_log_growth_ann']:+.2%}`).",
            f"- **ex-2024-09..11:** `M=100` peak at `{best_w_exep_100['window']}` (`g={best_w_exep_100['m100_log_growth_ann']:+.2%}` vs `[80%, 100%]` `{win20_exep[-1]['m100_log_growth_ann']:+.2%}`); `M=10` peak at `{best_w_exep_10['window']}` (`g={best_w_exep_10['m10_log_growth_ann']:+.2%}` vs `[80%, 100%]` `{win20_exep[-1]['m10_log_growth_ann']:+.2%}`).",
            f"- **Score-permutation null (`B=200`):** Bin-50 minus Bin-1 log-growth spread SD = `{np.std(perm_spreads, ddof=1):.2%}` (observed Full spread = `{(res_full['bins'][49]['port_log_growth_ann'] - res_full['bins'][0]['port_log_growth_ann']):+.2%}`).",
            "",
            "## 5. Artifacts",
            "",
            f"- [`dr7_summary.json`](file:///D:/quant/research_reframe/l7/dr/DR7/results/dr7_summary.json)",
            f"- [`dr7_bins_full.csv`](file:///D:/quant/research_reframe/l7/dr/DR7/results/dr7_bins_full.csv)",
            f"- [`dr7_bins_ex_2024_09_11.csv`](file:///D:/quant/research_reframe/l7/dr/DR7/results/dr7_bins_ex_2024_09_11.csv)",
            f"- [`dr7_windows20_full.csv`](file:///D:/quant/research_reframe/l7/dr/DR7/results/dr7_windows20_full.csv)",
            f"- Elapsed: `{elapsed:.1f}s`, RSS: `{rss_now:.2f} GiB`.",
        ]
    )
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")

    idea_id = next_free_csv_id(IDEAS_CSV_PATH, "I")
    exp_id = next_free_csv_id(EXPERIMENTS_CSV_PATH, "E")
    today_str = dt.date.today().isoformat()

    log_attempt(
        "l7_dr",
        {
            "test_id": "DR7",
            "status": "completed",
            "verdict": verdict,
            "prereg_sha256": prereg_sha,
            "full_peak_g_port": res_full["peak_g_port"],
            "full_peak_mu_port": res_full["peak_mu_port"],
            "full_peak_g_indiv": res_full["peak_g_indiv"],
            "exep_peak_g_port": res_exep["peak_g_port"],
            "exep_peak_mu_port": res_exep["peak_mu_port"],
            "exep_peak_g_indiv": res_exep["peak_g_indiv"],
            "elapsed_sec": round(elapsed, 2),
        },
        experiment=exp_id,
        idea_id=idea_id,
        fits=0,
    )
    append_idea_csv(
        idea_id,
        date_str=today_str,
        source="Dream v2 (O2 P1)",
        category="目标函数/治疗窗",
        content="DR7 分数→对数增长曲线(50分位箱, H5)：检验对数增长峰值相对算术收益峰值是否内移(治疗窗效应)",
        status="已测-有效" if verdict == "INTERIOR_PEAK" else "已测-描述(部分支持)" if verdict == "SINGLE_STOCK_ONLY_INTERIOR" else "已测-无效",
        related_exps=exp_id,
        summary=(
            f"DR7 {verdict}: Full组合g峰Bin {res_full['peak_g_port']} vs μ峰Bin {res_full['peak_mu_port']}(单股g峰Bin {res_full['peak_g_indiv']}); "
            f"去24-09..11组合g峰Bin {res_exep['peak_g_port']} vs μ峰Bin {res_exep['peak_mu_port']}(单股g峰Bin {res_exep['peak_g_indiv']})"
        ),
        next_step="若组合级无内移则维持高分入场；若单股级内移则解释A模块彩票股失败",
    )
    append_experiment_csv(
        exp_id,
        date_str=today_str,
        name="DR7 分数→对数增长曲线(50箱, H5, 治疗窗检验)",
        ideas=idea_id,
        metric="50箱对数增长峰值位置 argmax(g) vs 算术峰值 argmax(μ) (组合级 & 单股级)",
        result=(
            f"Full: Port g-peak=Bin {res_full['peak_g_port']}, mu-peak=Bin {res_full['peak_mu_port']}, Indiv g-peak=Bin {res_full['peak_g_indiv']}; "
            f"ex-ep: Port g-peak=Bin {res_exep['peak_g_port']}, mu-peak=Bin {res_exep['peak_mu_port']}, Indiv g-peak=Bin {res_exep['peak_g_indiv']}"
        ),
        conclusion=f"{verdict} (2022-2024仅描述性/候选)",
        report_path=str(REPORT_PATH),
    )
    print(f"[DR7] Complete in {elapsed:.1f}s | Verdict={verdict} | Logged {idea_id}/{exp_id}")


if __name__ == "__main__":
    main()
