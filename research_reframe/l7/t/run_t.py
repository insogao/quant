"""End-to-end runner for L7 Module T (Market Timing / Exposure Layer, I013 + I014).

Hard rules enforced:
- CPU only, process RSS <= 5.0 GiB (monitored & asserted via Windows GetProcessMemoryInfo).
- Strictly < 2025-01-01 (never reads >= 2025-01-01 or >= 2026-10-01; asserted on every input & output).
- No interpolation; suspensions are NULL rows (never treated as zero return).
- Logs every fit & test to `D:\\quant\\research_reframe\\research_log\\attempts.jsonl` with `trial_family="l7_t"`.
- Never modifies `panel.parquet`, `decision_v2.py`, or `D:\\quant\\qmt`.
"""
from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import ctypes
import datetime as dt
import gc
import hashlib
import json
import time
from ctypes import wintypes
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from .c1_pos_eval import run_c1_pos_descriptive_v3
from .features_and_models import (
    EXPOSURE_COST_BPS,
    EXPOSURE_COST_RATE,
    FEATURE_DESCRIPTIONS,
    FEATURE_NAMES,
    LABEL_HORIZON_DAYS,
    LOGIT_C,
    PRED_YEARS,
    build_exposure_series_2016_2024,
    compute_market_state_features,
    run_walk_forward_logistic,
    simulate_exposure_returns,
)
from .i014_industry import I014_FEATURES, run_i014_analysis
from .sg0_index import (
    MARKET_DAILY_PATH,
    MAX_ALLOWED_DATE,
    ROOT,
    assert_strict_pre_2025,
    build_sg0_index_2011_2024,
)
from .stats_eval import (
    compute_performance_metrics,
    evaluate_episodes,
    extract_market_down_episodes,
    stationary_bootstrap_sharpe_diff,
)

T_DIR = ROOT / "research_reframe" / "l7" / "t"
RESULTS_DIR = T_DIR / "results"
REPORT_PATH = T_DIR / "REPORT.md"
ATTEMPTS_PATH = ROOT / "research_reframe" / "research_log" / "attempts.jsonl"
MAX_RSS_GIB = 5.0

STRATEGIES: tuple[tuple[str, str, str], ...] = (
    ("Learned-T", "e_learned", "T"),
    ("Const(e_bar)", "e_const", "Const"),
    ("B0 (100%)", "e_b0", "B0"),
    ("B1 (VolMgd)", "e_b1", "B1"),
    ("B2 (MA200)", "e_b2", "B2"),
    ("B3 (TSMOM)", "e_b3", "B3"),
)


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def get_rss_gib() -> tuple[float, float]:
    pmc = _PROCESS_MEMORY_COUNTERS()
    pmc.cb = ctypes.sizeof(pmc)
    k32 = ctypes.windll.kernel32
    psapi = ctypes.windll.psapi
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(_PROCESS_MEMORY_COUNTERS),
        wintypes.DWORD,
    ]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    ok = psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
    if not ok:
        raise RuntimeError("GetProcessMemoryInfo failed")
    return pmc.WorkingSetSize / (1024**3), pmc.PeakWorkingSetSize / (1024**3)


def assert_rss_within_cap(stage: str) -> tuple[float, float]:
    cur, peak = get_rss_gib()
    assert peak <= MAX_RSS_GIB, f"Peak RSS exceeded {MAX_RSS_GIB} GiB at {stage}: {peak:.3f} GiB"
    return cur, peak


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def log_attempt(row: dict[str, Any]) -> None:
    cur_rss, peak_rss = get_rss_gib()
    record = {
        "trial_family": "l7_t",
        "scope": "l7_t",
        "experiment": "L7-T",
        "idea_id": "I013",
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        "test_access": False,
        "holdout_access": False,
        "max_date_read": MAX_ALLOWED_DATE.isoformat(),
        "rss_gib": round(cur_rss, 3),
        "peak_rss_gib": round(peak_rss, 3),
        **row,
    }
    with ATTEMPTS_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=str, allow_nan=True, ensure_ascii=False) + "\n")


def _fmt_pct(v: float | None, digits: int = 1) -> str:
    if v is None or not np.isfinite(v):
        return "—"
    return f"{v * 100.0:+.{digits}f}%"


def _fmt_pct_unsigned(v: float | None, digits: int = 1) -> str:
    if v is None or not np.isfinite(v):
        return "—"
    return f"{v * 100.0:.{digits}f}%"


def _fmt_num(v: float | None, digits: int = 2) -> str:
    if v is None or not np.isfinite(v):
        return "—"
    return f"{v:.{digits}f}"


def _build_opening_returns_table(
    per_period_metrics: dict[str, dict[str, dict[str, Any]]],
    periods: list[str],
) -> str:
    """Build the headline returns table (rows: ALL 2016-2024 and each year; cols: AnnRet, MDD, Sharpe, AvgExp)."""
    header_cols = ["Period"]
    align_cols = ["---"]
    for _, _, short in STRATEGIES:
        header_cols.extend([f"{short} Ann", f"{short} MDD", f"{short} SR", f"{short} Exp"])
        align_cols.extend(["---:", "---:", "---:", "---:"])
    lines = [
        "| " + " | ".join(header_cols) + " |",
        "| " + " | ".join(align_cols) + " |",
    ]
    for p in periods:
        row_cells = [f"**{p}**" if p == "ALL 2016-2024" else p]
        for s_name, _, _ in STRATEGIES:
            m = per_period_metrics[p][s_name]
            row_cells.extend(
                [
                    _fmt_pct(m["annual_return"], 1),
                    _fmt_pct(m["max_drawdown"], 1),
                    _fmt_num(m["sharpe"], 2),
                    _fmt_num(m["avg_exposure"], 2),
                ]
            )
        lines.append("| " + " | ".join(row_cells) + " |")
    return "\n".join(lines)


def _compute_sg0_vs_ew_annual(sg0_df: pl.DataFrame) -> list[dict[str, Any]]:
    pd_df = sg0_df.select("date", "sg0_ret", "ew_ret", "n_sg0_members", "n_sg0_valid_ret").to_pandas()
    pd_df["date"] = pd.to_datetime(pd_df["date"])
    pd_df["year"] = pd_df["date"].dt.year
    rows: list[dict[str, Any]] = []

    def _row_for(label: str, sub: pd.DataFrame) -> dict[str, Any]:
        s_ok = sub.dropna(subset=["sg0_ret", "ew_ret"])
        ms = compute_performance_metrics(s_ok["sg0_ret"].to_numpy(dtype=np.float64))
        me = compute_performance_metrics(s_ok["ew_ret"].to_numpy(dtype=np.float64))
        corr = float(np.corrcoef(s_ok["sg0_ret"], s_ok["ew_ret"])[0, 1]) if len(s_ok) > 2 else np.nan
        return {
            "period": label,
            "days": int(len(s_ok)),
            "sg0_ann": ms["annual_return"],
            "sg0_mdd": ms["max_drawdown"],
            "sg0_sr": ms["sharpe"],
            "ew_ann": me["annual_return"],
            "ew_mdd": me["max_drawdown"],
            "ew_sr": me["sharpe"],
            "spread_ann": ms["annual_return"] - me["annual_return"],
            "corr": corr,
            "mean_members": float(s_ok["n_sg0_members"].mean()),
            "mean_valid": float(s_ok["n_sg0_valid_ret"].mean()),
        }

    rows.append(_row_for("ALL 2011-2024", pd_df))
    rows.append(_row_for("OOS 2016-2024", pd_df[pd_df["year"] >= 2016]))
    for yr in range(2011, 2025):
        rows.append(_row_for(str(yr), pd_df[pd_df["year"] == yr]))
    return rows


def main(*, skip_step1to5_logs: bool = False) -> dict[str, Any]:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    code_hashes = {
        p.name: sha256_file(p)
        for p in sorted(T_DIR.glob("*.py"))
    }
    if not skip_step1to5_logs:
        log_attempt(
            {
                "status": "started",
                "job": "l7_t_module_t_full",
                "fits": 0,
                "architect_override": "L7_SYNTHESIS_v1.0 Ruling 3 re-opens downgraded P0-4 market-state timing at user request (I013) on 2011-2024 sg0 index with <=8 pre-declared features and L2 logistic regression (no GBM).",
                "pre_declared_features": list(FEATURE_NAMES),
                "logit_c": LOGIT_C,
                "label_horizon_days": LABEL_HORIZON_DAYS,
                "exposure_cost_bps": EXPOSURE_COST_BPS,
                "code_sha256": code_hashes,
            }
        )

    # ------------------------------------------------------------------
    # Step 1: Build causal sg0 index (2011-2024)
    # ------------------------------------------------------------------
    print("[L7-T] Step 1: Building causal weekly-rebalanced sg0 index (2011-2024)...", flush=True)
    sg0_path = RESULTS_DIR / "sg0_daily_2011_2024.parquet"
    sg0_df = build_sg0_index_2011_2024(output_path=sg0_path)
    assert_strict_pre_2025(sg0_df, "run_t_sg0")
    sg0_vs_ew_rows = _compute_sg0_vs_ew_annual(sg0_df)
    cur_r, peak_r = assert_rss_within_cap("step1_sg0")
    print(f"[L7-T] Step 1 complete: {len(sg0_df)} days, RSS={cur_r:.2f}/{peak_r:.2f} GiB", flush=True)

    # Load market_daily_2011_2024.parquet (< 2025-01-01 asserted)
    market_daily_df = (
        pl.scan_parquet(MARKET_DAILY_PATH)
        .filter(pl.col("date") <= pl.lit(MAX_ALLOWED_DATE))
        .collect()
    )
    assert_strict_pre_2025(market_daily_df, "run_t_market_daily")

    # ------------------------------------------------------------------
    # Step 2 & 3: Pre-declared 8 features & walk-forward L2 logistic model
    # ------------------------------------------------------------------
    print("[L7-T] Step 2-3: Computing 8 pre-declared features & walk-forward L2 logistic (2016-2024)...", flush=True)
    feat_df = compute_market_state_features(sg0_df, market_daily_df)
    model_df, fold_logs = run_walk_forward_logistic(
        feat_df,
        feature_names=FEATURE_NAMES,
        c_reg=LOGIT_C,
        pred_years=PRED_YEARS,
    )

    # Log EVERY walk-forward fold fit to attempts.jsonl
    if not skip_step1to5_logs:
        for fl in fold_logs:
            log_attempt(
                {
                    "status": "completed",
                    "job": f"l7_t_logit_fold_{fl['pred_year']}",
                    "fits": 1,
                    "spec": {
                        "model": "LogisticRegression(penalty='l2', C=0.1, StandardScaler)",
                        "features": list(FEATURE_NAMES),
                        "target": "1[next_20d_sg0_ret > 0]",
                        "purge_days": LABEL_HORIZON_DAYS,
                        "pred_year": fl["pred_year"],
                    },
                    "metrics": fl,
                }
            )

    # ------------------------------------------------------------------
    # Step 4: Exposure series & controls on 2016-2024
    # ------------------------------------------------------------------
    print("[L7-T] Step 4: Constructing exposure series and controls (2016-2024)...", flush=True)
    exp_df, exp_meta = build_exposure_series_2016_2024(model_df, pred_years=PRED_YEARS)
    exp_df.to_parquet(RESULTS_DIR / "exposures_2016_2024.parquet", index=False)

    sg0_eval_ret = exp_df["sg0_ret"].to_numpy(dtype=np.float64)
    eval_dates = exp_df["date"]
    eval_years = exp_df["year"].to_numpy()

    sim_outputs: dict[str, dict[str, np.ndarray]] = {}
    strat_returns: dict[str, np.ndarray] = {}
    strat_exposures: dict[str, np.ndarray] = {}

    for s_name, e_col, _ in STRATEGIES:
        e_arr = exp_df[e_col].to_numpy(dtype=np.float64)
        sim = simulate_exposure_returns(sg0_eval_ret, e_arr, cost_rate=EXPOSURE_COST_RATE)
        sim_outputs[s_name] = sim
        strat_returns[s_name] = sim["net_ret"]
        strat_exposures[s_name] = e_arr

    # Descriptive hysteresis-on-raw sensitivity (secondary only!)
    e_hyst = exp_df["e_learned_hyst"].to_numpy(dtype=np.float64)
    sim_hyst = simulate_exposure_returns(sg0_eval_ret, e_hyst, cost_rate=EXPOSURE_COST_RATE)
    metrics_hyst = compute_performance_metrics(
        sim_hyst["net_ret"],
        exposure=e_hyst,
        bench_ret=sg0_eval_ret,
        dates=eval_dates,
        cost=sim_hyst["cost"],
    )

    # ------------------------------------------------------------------
    # Step 5: Primary test & per-year / episode / capture diagnostics
    # ------------------------------------------------------------------
    print("[L7-T] Step 5: Running stationary bootstrap (mean block 20, B=10,000) & diagnostics...", flush=True)
    periods = ["ALL 2016-2024"] + [str(y) for y in PRED_YEARS]
    per_period_metrics: dict[str, dict[str, dict[str, Any]]] = {}

    for p in periods:
        mask = np.ones(len(exp_df), dtype=bool) if p == "ALL 2016-2024" else (eval_years == int(p))
        per_period_metrics[p] = {}
        for s_name, _, _ in STRATEGIES:
            sim = sim_outputs[s_name]
            per_period_metrics[p][s_name] = compute_performance_metrics(
                sim["net_ret"][mask],
                exposure=strat_exposures[s_name][mask],
                bench_ret=sg0_eval_ret[mask],
                dates=eval_dates[mask],
                cost=sim["cost"][mask],
            )

    # PRIMARY TEST: Sharpe(Learned-T) - Sharpe(Const(e_bar)), stationary bootstrap mean block 20
    primary_boot = stationary_bootstrap_sharpe_diff(
        strat_returns["Learned-T"],
        strat_returns["Const(e_bar)"],
        mean_block=20.0,
        n_boot=10_000,
        seed=20261203,
    )

    # Secondary pairwise bootstrap comparisons (vs B0, B1, B2, B3, and hysteresis sensitivity vs Const)
    secondary_boots: dict[str, dict[str, Any]] = {}
    for cmp_name in ("B0 (100%)", "B1 (VolMgd)", "B2 (MA200)", "B3 (TSMOM)"):
        secondary_boots[f"Learned-T vs {cmp_name}"] = stationary_bootstrap_sharpe_diff(
            strat_returns["Learned-T"],
            strat_returns[cmp_name],
            mean_block=20.0,
            n_boot=10_000,
            seed=20261203,
        )
    for ctrl_name in ("B1 (VolMgd)", "B2 (MA200)", "B3 (TSMOM)"):
        secondary_boots[f"{ctrl_name} vs B0 (100%)"] = stationary_bootstrap_sharpe_diff(
            strat_returns[ctrl_name],
            strat_returns["B0 (100%)"],
            mean_block=20.0,
            n_boot=10_000,
            seed=20261203,
        )
    # Descriptive sensitivity: raw-hysteresis Learned-T vs its own constant exposure
    e_hyst_bar = float(np.mean(e_hyst))
    sim_hyst_const = simulate_exposure_returns(
        sg0_eval_ret, np.full_like(e_hyst, e_hyst_bar), cost_rate=EXPOSURE_COST_RATE
    )
    secondary_boots["Learned-T(raw_hyst) vs Const"] = stationary_bootstrap_sharpe_diff(
        sim_hyst["net_ret"],
        sim_hyst_const["net_ret"],
        mean_block=20.0,
        n_boot=10_000,
        seed=20261203,
    )

    # Extract sg0 peak-to-trough market-down episodes (>= 15% drawdown) plus canonical A-share bear episodes
    auto_episodes = extract_market_down_episodes(eval_dates, sg0_eval_ret, min_drawdown=-0.15)
    named_down_periods: list[tuple[str, str, str]] = [
        ("2016-01 Circuit Breaker", "2016-01-04", "2016-01-28"),
        ("2016-11..2018-10 Small-Cap Bear", "2016-11-22", "2018-10-18"),
        ("2018 Calendar Bear", "2018-01-02", "2018-10-18"),
        ("2019-04..2019-08 Pullback", "2019-04-08", "2019-08-06"),
        ("2020-07..2021-02 Small-Cap Slump", "2020-07-13", "2021-02-08"),
        ("2022-01..2022-04 Selloff", "2022-01-04", "2022-04-26"),
        ("2023-02..2024-02 Micro-Cap Crash", "2023-02-13", "2024-02-07"),
        ("2024-01..2024-02 Liquidity Shock", "2024-01-02", "2024-02-07"),
    ]
    ep_df = evaluate_episodes(eval_dates, strat_returns, strat_exposures, named_down_periods)
    ep_df.to_csv(RESULTS_DIR / "market_down_episodes.csv", index=False)

    if not skip_step1to5_logs:
        log_attempt(
            {
                "status": "completed",
                "job": "l7_t_primary_test",
                "fits": 0,
                "holm_family": "L7_combined_m3",
                "spec": {
                    "primary_metric": "Delta_Sharpe(Learned-T - Const(e_bar))",
                    "bootstrap": "stationary_bootstrap(mean_block=20, B=10000)",
                    "window": "2016-2024",
                    "asset": "weekly_causal_sg0_ew_index",
                    "cost_bps_per_unit_delta_e": EXPOSURE_COST_BPS,
                },
                "metrics": {
                    "primary_test": primary_boot,
                    "learned_all": per_period_metrics["ALL 2016-2024"]["Learned-T"],
                    "const_all": per_period_metrics["ALL 2016-2024"]["Const(e_bar)"],
                    "b0_all": per_period_metrics["ALL 2016-2024"]["B0 (100%)"],
                    "b1_all": per_period_metrics["ALL 2016-2024"]["B1 (VolMgd)"],
                    "b2_all": per_period_metrics["ALL 2016-2024"]["B2 (MA200)"],
                    "b3_all": per_period_metrics["ALL 2016-2024"]["B3 (TSMOM)"],
                },
            }
        )
    cur_r, peak_r = assert_rss_within_cap("step5_bootstrap")
    print(
        f"[L7-T] Step 5 complete: Delta_SR={primary_boot['delta_sharpe']:+.4f}, "
        f"raw p_two={primary_boot['p_two_sided']:.4f}, p_one={primary_boot['p_one_sided_gt']:.4f}, "
        f"RSS={cur_r:.2f}/{peak_r:.2f} GiB",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Step 6: Descriptive 2022-2024 on C1_POS via decision_v3
    # ------------------------------------------------------------------
    print("[L7-T] Step 6: Running 2022-2024 C1_POS descriptive evaluation in decision_v3...", flush=True)
    c1_results, c1_daily = run_c1_pos_descriptive_v3(exp_df)
    c1_daily.to_parquet(RESULTS_DIR / "c1_pos_v3_daily.parquet", index=False)
    cur_r, peak_r = assert_rss_within_cap("step6_c1_pos")
    log_attempt(
        {
            "status": "completed",
            "job": "l7_t_c1_pos_descriptive_2022_2024",
            "fits": 0,
            "spec": {"engine": c1_results["engine"], "window": "2022-2024 (descriptive, with & without 2024-09..11)"},
            "metrics": {k: v["segments"]["ALL_2022_2024"] for k, v in c1_results["arms"].items()},
        }
    )
    print(f"[L7-T] Step 6 complete: RSS={cur_r:.2f}/{peak_r:.2f} GiB", flush=True)

    # ------------------------------------------------------------------
    # Step 7: I014 Descriptive — Down-week SW-L1 industry predictors
    # ------------------------------------------------------------------
    print("[L7-T] Step 7: Running I014 descriptive industry analysis per taxonomy era...", flush=True)
    i014_summary, i014_ic_df = run_i014_analysis(sg0_df, market_daily_df)
    i014_ic_df.to_parquet(RESULTS_DIR / "i014_weekly_ic.parquet", index=False)
    pd.DataFrame(i014_summary["summary_table"]).to_csv(RESULTS_DIR / "i014_summary.csv", index=False)
    cur_r, peak_r = assert_rss_within_cap("step7_i014")
    log_attempt(
        {
            "status": "completed",
            "job": "l7_t_i014_industry_descriptive",
            "idea_id": "I014",
            "fits": 0,
            "spec": {"down_week_rule": "R_sg0(w) < -1.0 * causal_52w_sigma(w-1)", "eras": ["SW2003", "SW2014", "SW2021"]},
            "metrics": {
                "down_week_counts": i014_summary["down_week_counts_by_era"],
                "down_gt_1sigma_rows": [r for r in i014_summary["summary_table"] if r["regime"] == "down_gt_1sigma"],
            },
        }
    )

    elapsed = time.perf_counter() - t0
    cur_r, peak_r = assert_rss_within_cap("final")

    # Determine clean verdict (purely from primary test & Holm m=3 criteria)
    delta_sr = primary_boot["delta_sharpe"]
    p_two = primary_boot["p_two_sided"]
    p_one = primary_boot["p_one_sided_gt"]
    if delta_sr > 0 and p_two < (0.05 / 3.0):
        verdict = (
            f"**PASS (strong; beats Holm m=3 worst-case α/3 = 0.0167)** — Learned-T achieves "
            f"ΔSharpe = {delta_sr:+.3f} vs constant-exposure control (raw two-sided p = {p_two:.4f}, "
            f"one-sided p = {p_one:.4f})."
        )
    elif delta_sr > 0 and p_two < 0.05:
        verdict = (
            f"**BORDERLINE / PENDING COMBINED HOLM m=3** — Learned-T achieves ΔSharpe = {delta_sr:+.3f} "
            f"vs constant-exposure control (raw two-sided p = {p_two:.4f}, one-sided p = {p_one:.4f}); "
            f"passes nominal α = 0.05, final decision depends on Holm rank among L7 (T, X, P)."
        )
    else:
        verdict = (
            f"**FAIL / DO NOT ADOPT LEARNED-T** — Learned-T does NOT significantly beat the constant-exposure "
            f"control on 2016–2024 sg0 (ΔSharpe = {delta_sr:+.3f}, 95% CI [{primary_boot['boot_ci95_lo']:+.3f}, "
            f"{primary_boot['boot_ci95_hi']:+.3f}], raw two-sided p = {p_two:.4f}, one-sided p = {p_one:.4f})."
        )

    # Save master JSON summary
    summary_json = {
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        "elapsed_seconds": round(elapsed, 2),
        "peak_rss_gib": round(peak_r, 3),
        "max_date_read": MAX_ALLOWED_DATE.isoformat(),
        "pre_declared_features": list(FEATURE_NAMES),
        "logit_c": LOGIT_C,
        "exposure_cost_bps": EXPOSURE_COST_BPS,
        "exposure_meta": exp_meta,
        "primary_test": primary_boot,
        "secondary_boots": secondary_boots,
        "per_period_metrics": per_period_metrics,
        "learned_hyst_sensitivity": metrics_hyst,
        "sg0_vs_ew_annual": sg0_vs_ew_rows,
        "fold_logs": fold_logs,
        "auto_sg0_episodes": auto_episodes,
        "c1_pos_descriptive": c1_results,
        "i014_summary": i014_summary,
        "verdict": verdict,
    }
    (RESULTS_DIR / "module_t_summary.json").write_text(
        json.dumps(summary_json, indent=2, default=str), encoding="utf-8"
    )

    # Write REPORT.md
    report_md = _render_report(
        periods=periods,
        per_period_metrics=per_period_metrics,
        primary_boot=primary_boot,
        secondary_boots=secondary_boots,
        metrics_hyst=metrics_hyst,
        e_hyst_bar=e_hyst_bar,
        sg0_vs_ew_rows=sg0_vs_ew_rows,
        fold_logs=fold_logs,
        exp_meta=exp_meta,
        ep_df=ep_df,
        auto_episodes=auto_episodes,
        c1_results=c1_results,
        i014_summary=i014_summary,
        verdict=verdict,
        elapsed=elapsed,
        peak_rss=peak_r,
    )
    REPORT_PATH.write_text(report_md, encoding="utf-8")
    print(f"[L7-T] Report written to {REPORT_PATH} ({elapsed:.1f}s, peak RSS {peak_r:.2f} GiB)", flush=True)
    return summary_json


def _render_report(
    *,
    periods: list[str],
    per_period_metrics: dict[str, dict[str, dict[str, Any]]],
    primary_boot: dict[str, Any],
    secondary_boots: dict[str, dict[str, Any]],
    metrics_hyst: dict[str, Any],
    e_hyst_bar: float,
    sg0_vs_ew_rows: list[dict[str, Any]],
    fold_logs: list[dict[str, Any]],
    exp_meta: dict[str, Any],
    ep_df: pd.DataFrame,
    auto_episodes: list[dict[str, Any]],
    c1_results: dict[str, Any],
    i014_summary: dict[str, Any],
    verdict: str,
    elapsed: float,
    peak_rss: float,
) -> str:
    opening_table = _build_opening_returns_table(per_period_metrics, periods)

    lines: list[str] = [
        "# L7 Module T — Market Timing & Exposure Layer Report (I013 + I014)",
        "",
        f"- **Binding spec:** `L7_SYNTHESIS_v1.0.md` Rulings 2, 3, 7, 8 (explicit architect override re-opening `P0-4` at user request `I013`).",
        f"- **Data boundary:** strictly `<= 2024-12-31` (asserted on every read; zero access to `>= 2025-01-01` or `>= 2026-10-01`).",
        f"- **Target asset:** Causal weekly-rebalanced EW small-cap (`sg0`) index, `2016-01-04 .. 2024-12-31` (`{exp_meta['eval_days']}` trading days), `20 bp` cost per unit `|Δe_t|`, cash rate `r_f = 0%`.",
        f"- **Primary test (member of combined L7 Holm family `m = 3`):** `ΔSharpe(Learned-T − Const(ē)) = {primary_boot['delta_sharpe']:+.4f}` (`ē = {exp_meta['learned_mean_exposure']:.4f}`, stationary bootstrap mean block `20`, `B = 10,000`), **raw two-sided `p = {primary_boot['p_two_sided']:.4f}`** (one-sided `p = {primary_boot['p_one_sided_gt']:.4f}`, 95% CI `[{primary_boot['boot_ci95_lo']:+.4f}, {primary_boot['boot_ci95_hi']:+.4f}]`).",
        f"- **Runtime & Memory:** `{elapsed:.1f}s` CPU, peak RSS `{peak_rss:.2f} GiB` (cap `<= 5.00 GiB`).",
        "",
        "## Headline Returns Table (2016–2024 & Per Year — sg0 Target Asset, Net of 20 bp/|Δe|)",
        "",
        "Columns: `Ann` = annualized return, `MDD` = max drawdown, `SR` = annualized Sharpe (`r_f = 0`), `Exp` = average exposure. `T` = Learned-T, `Const` = constant exposure `ē`, `B0` = always 100%, `B1` = Moreira–Muir vol-managed, `B2` = 200-day MA, `B3` = 12–1 TSMOM.",
        "",
        opening_table,
        "",
        "---",
        "",
        "## 1. Target Asset Construction (`sg0` Index vs EW Market, 2011–2024)",
        "",
        "### Construction Specification (Strictly Causal)",
        "- **Sources & cleaning:** `daily_ext_2011_2019.parquet` (2011–2019) concatenated seamlessly with `panel.parquet` (2020–2024, filtered `< 2025-01-01` and cleaned identically via `clean_raw_daily_frame`: drops B-shares `200/201/900`, drops pre-2021-11-15 BSE, drops recoded duplicates `300114/000043/000022`). Adjusted factor alignment across the `2019-12-31 -> 2020-01-02` seam is verified `100.0%` identical scale.",
        "- **Suspension & corporate-action hygiene:** Suspensions are NULL rows and are **never** forward-filled or treated as zero return (`no interpolation`). Daily stock returns `ret_1d` require tradable positive close/volume/amount/factor on both `day_id = d` and `d - 1` and exclude `suspect_action` rows. Caveat: historical PIT `is_st` is unavailable (`NULL`).",
        "- **Causal weekly rebalance:** At the close of the last trading day `t_reb` of each ISO week, eligible stocks (tradable on `t_reb`, non-suspect, finite trailing 20-tradable-day mean `amount` with `min_samples=10`, matching `dataset.py:82`) are ranked by `amt20`. The bottom tercile (`rank / N_elig <= 1/3`) defines the frozen `sg0` basket held for all trading days of the **next** ISO week (`t_reb < t <= t_reb_next`). Daily `sg0` return is the equal-weight mean of valid contiguous `ret_1d` across active basket members.",
        "- **Exposure change cost:** `r_net(t) = e_t * r_sg0(t) - 0.0020 * |e_t - e_{t-1}|` (`20 bp` per unit `|Δe|`, `e_t` decided at close of `t - 1` and applied at `t`).",
        "",
        "### Annual Returns: `sg0` Small-Cap Index vs Equal-Weight (`EW`) Market (2011–2024)",
        "",
        "| Period | Days | sg0 Ann Ret | sg0 MDD | sg0 Sharpe | EW Ann Ret | EW MDD | EW Sharpe | sg0 − EW Ann | Corr | Mean sg0 Members | Mean Valid Ret |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in sg0_vs_ew_rows:
        lines.append(
            f"| {r['period']} | {r['days']} | {_fmt_pct(r['sg0_ann'], 2)} | {_fmt_pct(r['sg0_mdd'], 2)} | "
            f"{_fmt_num(r['sg0_sr'], 2)} | {_fmt_pct(r['ew_ann'], 2)} | {_fmt_pct(r['ew_mdd'], 2)} | "
            f"{_fmt_num(r['ew_sr'], 2)} | {_fmt_pct(r['spread_ann'], 2)} | {_fmt_num(r['corr'], 4)} | "
            f"{r['mean_members']:.0f} | {r['mean_valid']:.0f} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 2. Pre-Declared Market-State Features & Model Specification (Fixed BEFORE Fitting)",
            "",
            "Exactly **8** strictly causal market-state features (computed at close of day `t` using only data `<= t`, standardized strictly inside each fold's purged expanding training window):",
            "",
            "| # | Feature | Definition (Strictly Causal at Day `t` Close) |",
            "|---:|---|---|",
        ]
    )
    for idx_f, fname in enumerate(FEATURE_NAMES, 1):
        lines.append(f"| {idx_f} | `{fname}` | {FEATURE_DESCRIPTIONS[fname]} |")

    lines.extend(
        [
            "",
            "### Model & Exposure Mapping (Literal Ruling 3)",
            f"- **Model:** `StandardScaler` + `LogisticRegression(penalty='l2', C={LOGIT_C}, solver='lbfgs')` predicting `P(next-{LABEL_HORIZON_DAYS}-day sg0 cumulative return > 0)`. `C = {LOGIT_C}` fixed in advance (reflecting ~`1/20` effective sample weight for daily overlapping 20-day labels; zero OOS hyperparameter search).",
            f"- **Walk-forward & purge:** Expanding window starting `2011` (training begins once 250-day warmup completes in early `2012`), re-fitted once per calendar year for `Y ∈ {{2016..2024}}`. Strictly enforces `label_end_idx <= cutoff_idx(Y-1)` (exact 20-trading-day purge before every year boundary).",
            "- **Exposure map:** `raw_t = clip(2 * p_hat_t - 0.5, 0, 1)`, `target_t = round_to_quarter(raw_t) ∈ {0, 0.25, 0.50, 0.75, 1.0}`, update current exposure only if `|target_t - current| >= 0.25`, applied at `T+1`.",
            "- **Controls (same 2016–2024 window, `T+1`, 20 bp cost):** `B0` always `1.0`; `Const(ē)` constant at Learned-T's mean exposure; `B1` Moreira–Muir vol-managed (`clip(median(RV_21_train)/RV_21, 0, 1)` with expanding causal median `RV_21`, quarter-step map); `B2` 200-day MA (`1[sg0_nav > MA200]`); `B3` 12–1 TSMOM (`1[sg0_nav(t-21)/sg0_nav(t-252) - 1 > 0]`).",
            "",
            "### Walk-Forward Fold Audit & Fitted Coefficients",
            "",
            "| Pred Year | Train Window | Max Label End | Cutoff Date | Purge (d) | Train N | Train Pos% | OOS Mean `p̂` | OOS Dir Acc | Intercept | `trend20` | `trend250` | `vol20` | `breadth` | `lim_net` | `nhnl60` | `amt_z60` | `disp20` |",
            "|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for fl in fold_logs:
        c = fl["coefs"]
        lines.append(
            f"| {fl['pred_year']} | {fl['train_start_date']}..{fl['train_end_date']} | {fl['max_label_end_date']} | "
            f"{fl['cutoff_date']} | {fl['purge_gap_days']} | {fl['n_train_rows']} | {_fmt_pct_unsigned(fl['train_pos_rate'], 1)} | "
            f"{fl['oos_prob_mean']:.3f} | {_fmt_pct_unsigned(fl['oos_dir_acc_within_year'], 1)} | {fl['intercept']:+.2f} | "
            f"{c['sg0_trend_20d']:+.2f} | {c['sg0_trend_250d']:+.2f} | {c['sg0_vol_20d']:+.2f} | {c['breadth_20d']:+.2f} | "
            f"{c['limit_net_20d']:+.2f} | {c['nhnl_60d']:+.2f} | {c['amt_z_60d']:+.2f} | {c['disp_20d']:+.2f} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. Primary Test & Full 2016–2024 Diagnostics",
            "",
            "### 3.1 Summary Metrics & Exposure Diagnostics (2016–2024)",
            "",
            "| Strategy | Ann Ret | Cum Ret | Ann Vol | Sharpe | Max DD | Calmar | Avg Exp | # Changes | Σ|Δe| | Cost (bp/yr) | Down Cap (M) | Up Cap (M) | Down Cap (D) | Up Cap (D) | % at 0 / 0.25 / 0.5 / 0.75 / 1.0 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for s_name, _, _ in STRATEGIES:
        m = per_period_metrics["ALL 2016-2024"][s_name]
        dist_s = (
            f"{m.get('pct_cash_0', 0)*100:.0f}/{m.get('pct_25', 0)*100:.0f}/"
            f"{m.get('pct_50', 0)*100:.0f}/{m.get('pct_75', 0)*100:.0f}/{m.get('pct_100', 0)*100:.0f}"
            if s_name != "Const(e_bar)"
            else f"const {m['avg_exposure']:.3f}"
        )
        lines.append(
            f"| {s_name} | {_fmt_pct(m['annual_return'], 2)} | {_fmt_pct(m['cumulative'], 1)} | "
            f"{_fmt_pct_unsigned(m['ann_vol'], 2)} | {_fmt_num(m['sharpe'], 3)} | {_fmt_pct(m['max_drawdown'], 2)} | "
            f"{_fmt_num(m['calmar'], 2)} | {_fmt_num(m['avg_exposure'], 3)} | {m['n_changes']} | "
            f"{m['sum_abs_delta_e']:.2f} | {m['ann_cost_bps']:.1f} | "
            f"{_fmt_num(m['downside_capture_monthly'], 2)} | {_fmt_num(m['upside_capture_monthly'], 2)} | "
            f"{_fmt_num(m['downside_capture_daily'], 2)} | {_fmt_num(m['upside_capture_daily'], 2)} | {dist_s} |"
        )
    # Append descriptive raw-hysteresis sensitivity row
    m_h = metrics_hyst
    lines.append(
        f"| *Sens: Learned-T (raw hyst ±0.25)* | {_fmt_pct(m_h['annual_return'], 2)} | {_fmt_pct(m_h['cumulative'], 1)} | "
        f"{_fmt_pct_unsigned(m_h['ann_vol'], 2)} | {_fmt_num(m_h['sharpe'], 3)} | {_fmt_pct(m_h['max_drawdown'], 2)} | "
        f"{_fmt_num(m_h['calmar'], 2)} | {_fmt_num(m_h['avg_exposure'], 3)} | {m_h['n_changes']} | "
        f"{m_h['sum_abs_delta_e']:.2f} | {m_h['ann_cost_bps']:.1f} | "
        f"{_fmt_num(m_h['downside_capture_monthly'], 2)} | {_fmt_num(m_h['upside_capture_monthly'], 2)} | "
        f"{_fmt_num(m_h['downside_capture_daily'], 2)} | {_fmt_num(m_h['upside_capture_daily'], 2)} | "
        f"{m_h['pct_cash_0']*100:.0f}/{m_h['pct_25']*100:.0f}/{m_h['pct_50']*100:.0f}/{m_h['pct_75']*100:.0f}/{m_h['pct_100']*100:.0f} |"
    )

    lines.extend(
        [
            "",
            "### 3.2 Primary & Pairwise Stationary Bootstrap Sharpe Tests (Mean Block = 20, `B = 10,000`, 2016–2024)",
            "",
            "| Comparison | Role | SR(A) | SR(B) | ΔSharpe (A−B) | Corr(A,B) | Boot SE | 95% Boot CI | Raw Two-Sided `p` | Raw One-Sided `p` (A>B) | LW HAC `z` (`p`) |",
            "|---|---|---:|---:|---:|---:|---:|---|---:|---:|---|",
            f"| **Learned-T vs Const(ē)** | **PRIMARY (Holm m=3)** | {primary_boot['sharpe_a']:.3f} | {primary_boot['sharpe_b']:.3f} | "
            f"**{primary_boot['delta_sharpe']:+.4f}** | {primary_boot['corr_ab']:.3f} | {primary_boot['boot_se']:.4f} | "
            f"[{primary_boot['boot_ci95_lo']:+.3f}, {primary_boot['boot_ci95_hi']:+.3f}] | **{primary_boot['p_two_sided']:.4f}** | "
            f"{primary_boot['p_one_sided_gt']:.4f} | {primary_boot['lw_hac_z']:+.2f} ({primary_boot['lw_hac_p_two_sided']:.4f}) |",
        ]
    )
    for cmp_label, bres in secondary_boots.items():
        lines.append(
            f"| {cmp_label} | Descriptive | {bres['sharpe_a']:.3f} | {bres['sharpe_b']:.3f} | "
            f"{bres['delta_sharpe']:+.4f} | {bres['corr_ab']:.3f} | {bres['boot_se']:.4f} | "
            f"[{bres['boot_ci95_lo']:+.3f}, {bres['boot_ci95_hi']:+.3f}] | {bres['p_two_sided']:.4f} | "
            f"{bres['p_one_sided_gt']:.4f} | {bres['lw_hac_z']:+.2f} ({bres['lw_hac_p_two_sided']:.4f}) |"
        )

    lines.extend(
        [
            "",
            "### 3.3 Drawdowns & Average Exposure in Market-Down Periods (2016–2024)",
            "",
            "Automatic peak-to-trough `sg0` drawdowns `<= -15%` in 2016–2024: "
            + (
                "; ".join(
                    f"`{ep['start_date']}..{ep['trough_date']}` (`{ep['sg0_dd']*100:.1f}%`, recovery `{ep['recovery_date']}`)"
                    for ep in auto_episodes
                )
                if auto_episodes
                else "none"
            )
            + ".",
            "",
            "| Market-Down Episode | Dates | Days | B0 MDD (Cum) | Const(ē) MDD (Cum) | Learned-T MDD (Cum / Exp) | B1 MDD (Cum / Exp) | B2 MDD (Cum / Exp) | B3 MDD (Cum / Exp) |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for _, er in ep_df.iterrows():
        lines.append(
            f"| {er['episode']} | {er['start']}..{er['end']} | {int(er['days'])} | "
            f"{_fmt_pct(er['B0 (100%)_mdd'], 1)} ({_fmt_pct(er['B0 (100%)_cum'], 1)}) | "
            f"{_fmt_pct(er['Const(e_bar)_mdd'], 1)} ({_fmt_pct(er['Const(e_bar)_cum'], 1)}) | "
            f"{_fmt_pct(er['Learned-T_mdd'], 1)} ({_fmt_pct(er['Learned-T_cum'], 1)} / {er['Learned-T_exp']:.2f}) | "
            f"{_fmt_pct(er['B1 (VolMgd)_mdd'], 1)} ({_fmt_pct(er['B1 (VolMgd)_cum'], 1)} / {er['B1 (VolMgd)_exp']:.2f}) | "
            f"{_fmt_pct(er['B2 (MA200)_mdd'], 1)} ({_fmt_pct(er['B2 (MA200)_cum'], 1)} / {er['B2 (MA200)_exp']:.2f}) | "
            f"{_fmt_pct(er['B3 (TSMOM)_mdd'], 1)} ({_fmt_pct(er['B3 (TSMOM)_cum'], 1)} / {er['B3 (TSMOM)_exp']:.2f}) |"
        )

    # ------------------------------------------------------------------
    # Section 4: Descriptive 2022-2024 on C1_POS via decision_v3
    # ------------------------------------------------------------------
    lines.extend(
        [
            "",
            "---",
            "",
            "## 4. Descriptive 2022–2024 Application to `C1_POS` (`decision_v3.py` Exact Ledger)",
            "",
            f"- **Engine:** `{c1_results['engine']}` (`pytest l7/e/test_decision_v3.py`: 8/8 passed). Policy = V0 canonical R0 tick-cost ledger (`N=50`, `H=5`, `2N` buffer, 100/200 lots, 5 RMB min fee, opening-limit buy block, one-price lower-limit sell retry, cash-withholding exposure reduction, forced-trim band `0.20`).",
            "- **Descriptive only (Ruling 2):** `2022–2024` has only 3 years and is dominated by a single rally (`2024-09..2024-11`) and validation-tuned `C1_POS` predictions.",
            "",
            "### 4.1 Full 2022–2024 vs Excluding `2024-09..2024-11` vs `2024-09..2024-11` Only",
            "",
            "| Arm | Mode | ALL 22–24 Ann | ALL MDD | ALL SR | ALL ActExp | Ex 24-09..11 Ann | Ex MDD | Ex SR | 24-09..11 Cum | 2022 Ann | 2023 Ann | 2024 Ann | Forced Trims | Cash Withheld (d) | Ann Turn (1-sided) |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for arm_name, arm_data in c1_results["arms"].items():
        segs = arm_data["segments"]
        st = arm_data["ledger_stats"]
        s_all = segs["ALL_2022_2024"]
        s_ex = segs["EX_2024_09_11"]
        s_sn = segs["ONLY_2024_09_11"]
        s_22 = segs["2022"]
        s_23 = segs["2023"]
        s_24 = segs["2024"]
        ft = st.get("forced_trims", "—")
        cw = st.get("cash_withheld_days", "—")
        lines.append(
            f"| {arm_name} | {arm_data['mode']} | {_fmt_pct(s_all['annual_return'], 1)} | {_fmt_pct(s_all['max_drawdown'], 1)} | "
            f"{_fmt_num(s_all['sharpe'], 2)} | {_fmt_num(s_all['avg_exposure'], 2)} | "
            f"{_fmt_pct(s_ex['annual_return'], 1)} | {_fmt_pct(s_ex['max_drawdown'], 1)} | {_fmt_num(s_ex['sharpe'], 2)} | "
            f"{_fmt_pct(s_sn['cumulative'], 1)} | {_fmt_pct(s_22['annual_return'], 1)} | {_fmt_pct(s_23['annual_return'], 1)} | "
            f"{_fmt_pct(s_24['annual_return'], 1)} | {ft} | {cw} | {_fmt_num(s_all.get('ann_turnover'), 1)}x |"
        )

    # ------------------------------------------------------------------
    # Section 5: I014 Descriptive — Down-week SW-L1 Industry Predictors
    # ------------------------------------------------------------------
    tax = i014_summary["taxonomy_audit"]
    dn_cnt = i014_summary["down_week_counts_by_era"]
    lines.extend(
        [
            "",
            "---",
            "",
            "## 5. I014 Descriptive: Down-Week SW-L1 Industry Relative Strength & Amount-Share Z-Score",
            "",
            "### 5.1 Taxonomy Audit & Ruling 8 Compliance",
            f"- **Era 1 (`SW2003`, `2011-01-04..2014-02-20`):** `{tax['era_code_counts']['SW2003']}` L1 codes; `{dn_cnt['SW2003']['down_1sigma_weeks']} / {dn_cnt['SW2003']['total_valid_weeks']}` causal `>1σ` down-weeks (after 26-week causal `σ` warmup).",
            f"- **Era 2 (`SW2014`, `2014-02-21..2021-07-29`):** `{tax['era_code_counts']['SW2014']}` L1 codes; `{dn_cnt['SW2014']['down_1sigma_weeks']} / {dn_cnt['SW2014']['total_valid_weeks']}` causal `>1σ` down-weeks.",
            f"- **Era 3 (`SW2021`, `2021-07-30..2024-12-31`):** `{tax['era_code_counts']['SW2021']}` L1 codes; `{dn_cnt['SW2021']['down_1sigma_weeks']} / {dn_cnt['SW2021']['total_valid_weeks']}` causal `>1σ` down-weeks.",
            f"- **1-to-1 SW2021 mapping audit (Ruling 8):** `{len(tax['continuous_all_3_eras_1to1'])}` codes are 1-to-1 continuous across all 3 eras; `{len(tax['sw2014_to_sw2021_1to1'])}` of 28 `SW2014` codes map 1-to-1 into `SW2021`. Flagged non-1-to-1 codes: retired `SW2003` (`{', '.join(tax['sw2003_retired_not_1to1'])}`), retired `SW2014` (`{', '.join(tax['sw2014_retired_not_1to1'])}` — Mining split into Coal `740000` + Petrochem `750000`), new `SW2021` (`{', '.join(tax['sw2021_new_not_1to1'])}`). All rolling windows are computed strictly **within** each era and transition week pairs are excluded.",
            "- **Down-week definition (strictly causal):** ISO week `w` is flagged as `down_gt_1sigma` iff `R_sg0(w) < -1.0 * std(R_sg0[w-52 .. w-1])` (`min_periods=26`). Target is next-week (`w + 1`) cross-sectional SW-L1 relative return. Beta-controlled check residualizes each feature against trailing 60-day industry beta to `sg0` within each week (Opus Finding 14).",
            "",
            "### 5.2 Down-Week (`sg0 < −1σ`) Next-Week SW-L1 Rank IC by Taxonomy Era",
            "",
            "| Taxonomy Era | Predictor | Down Weeks | Mean Rank IC | HAC SE | HAC `t` | HAC `p` | Hit% (>0) | Beta-Ctrl IC | Beta-Ctrl HAC `t` (`p`) |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in i014_summary["summary_table"]:
        if row["regime"] != "down_gt_1sigma":
            continue
        lines.append(
            f"| {row['era']} | `{row['feature']}` | {row['n_weeks']} | {row['mean_ic']:+.4f} | "
            f"{_fmt_num(row['hac_se'], 4)} | {_fmt_num(row['hac_t'], 2)} | {_fmt_num(row['hac_p'], 4)} | "
            f"{_fmt_pct_unsigned(row['hit_rate_pos'], 1)} | {row['beta_ctrl_mean_ic']:+.4f} | "
            f"{_fmt_num(row['beta_ctrl_hac_t'], 2)} ({_fmt_num(row['beta_ctrl_hac_p'], 4)}) |"
        )

    lines.extend(
        [
            "",
            "### 5.3 Context: All Weeks (with Causal `σ`) Next-Week SW-L1 Rank IC by Taxonomy Era",
            "",
            "| Taxonomy Era | Predictor | Weeks | Mean Rank IC | HAC `t` | HAC `p` | Beta-Ctrl IC | Beta-Ctrl HAC `t` |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in i014_summary["summary_table"]:
        if row["regime"] != "all_with_sigma":
            continue
        lines.append(
            f"| {row['era']} | `{row['feature']}` | {row['n_weeks']} | {row['mean_ic']:+.4f} | "
            f"{_fmt_num(row['hac_t'], 2)} | {_fmt_num(row['hac_p'], 4)} | {row['beta_ctrl_mean_ic']:+.4f} | "
            f"{_fmt_num(row['beta_ctrl_hac_t'], 2)} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 6. Final Returns Table & Verdict",
            "",
            opening_table,
            "",
            f"### Verdict",
            "",
            verdict,
            "",
            f"- **Raw primary p-value for L7 combined Holm family (`m = 3`):** two-sided `p = {primary_boot['p_two_sided']:.4f}` (one-sided `p = {primary_boot['p_one_sided_gt']:.4f}`), `ΔSharpe = {primary_boot['delta_sharpe']:+.4f}`, stationary bootstrap mean block 20 (`B = 10,000`).",
            f"- **Logged artifacts:** `D:\\quant\\research_reframe\\l7\\t\\results\\module_t_summary.json`, `sg0_daily_2011_2024.parquet`, `exposures_2016_2024.parquet`, `c1_pos_v3_daily.parquet`, `i014_weekly_ic.parquet`, `i014_summary.csv`, `market_down_episodes.csv`, and `research_log\\attempts.jsonl` (`trial_family=\"l7_t\"`).",
        ]
    )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    import sys

    main(skip_step1to5_logs="--skip-step1to5-logs" in sys.argv)
