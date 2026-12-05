"""Orchestrator for L7 Module D (IC -> Net P&L Diagnosis, E019 / I022).

Enforces:
- Frozen `PREREG.md` exists BEFORE any computation (records its sha256).
- Strict `<= 2024-12-31` truncation on every source.
- Profiles 1 ledger run before launching parallel loops.
- Saves structured JSON/CSV artifacts under `D:\\quant\\research_reframe\\l7\\diag\\results\\`.
- Generates `D:\\quant\\research_reframe\\l7\\diag\\REPORT.md`.
- Logs to `attempts.jsonl` (`trial_family="l7_diag"`, `fits=0`, `window_2022_2024_spent_for_design_discovery=True`)
  and appends `I022` / `E019` to `D:\\quant\\ideas\\{ideas,experiments}.csv`.
"""
from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import csv
import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ...dataset import disk_check
from ...decision_v3 import run_ledger
from .config import (
    DIAG_DIR,
    EXPERIMENT_ID,
    EXPERIMENTS_CSV_PATH,
    IDEA_ID,
    IDEAS_CSV_PATH,
    MAX_ALLOWED_DATE,
    NULL_A_REPS,
    NULL_B_REPS,
    PREREG_PATH,
    REF_CAGR,
    REPORT_PATH,
    RESULTS_DIR,
    SEED_BOOTSTRAP,
    SEED_NULL_A,
    SEED_NULL_B,
    SEED_SG0L,
    SG0L_DRAWS,
    check_rss,
    log_attempt,
    sha256_file,
)
from .data_loader import (
    build_diag_market_data,
    load_explicit_predictions,
    load_truncated_panel,
    trim_panel_to_work_window,
)
from .report import generate_report
from .segments_decay_conc import (
    compute_mde_table,
    evaluate_r10_decision_map,
    run_d2_segments,
    run_d3_decay,
    run_d4_concentration,
)
from .shapley_nulls import (
    run_dumb_score_books,
    run_ledger_matched_sg0,
    run_null_a,
    run_null_b,
    run_shapley_5_toggles,
)
from .waterfall import make_policy, run_d1b_fill_audit, run_full_waterfall


def _json_clean(obj: Any) -> Any:
    """Recursively strip heavy numpy arrays / DataFrames for compact JSON summary persistence."""
    import datetime as _dt
    if isinstance(obj, dict):
        return {
            str(k): _json_clean(v)
            for k, v in obj.items()
            if not isinstance(v, (np.ndarray, pd.DataFrame, pd.Index))
            and k not in (
                "arrays", "reps_df", "daily_df", "series", "r_net_c2c_matrix",
                "r_net_o2o_matrix", "boot_means", "strata_by_yr", "ledger_dates",
            )
        }
    if isinstance(obj, (list, tuple)):
        return [_json_clean(v) for v in obj]
    if isinstance(obj, (pd.Timestamp, _dt.date, _dt.datetime)):
        return obj.isoformat()
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(float(obj)) else float(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def _update_ideas_and_experiments_csv(r10: dict[str, Any], wf: dict[str, Any]) -> None:
    """Idempotently append I022 to `ideas.csv` and E019 to `experiments.csv` (R11)."""
    pv = r10["primary_verdict"]
    v4_f = wf["tracks"]["V4"]["full"]["step7a_bridge"]["full"]
    v4_e = wf["tracks"]["V4"]["full"]["step7a_bridge"]["ex_2024_09_11"]
    g_v4 = r10["order0_gate"]["V4"]

    # 1. ideas.csv (add I022 if not present)
    if IDEAS_CSV_PATH.exists():
        txt = IDEAS_CSV_PATH.read_text(encoding="utf-8")
        if "\nI022," not in txt and not txt.startswith("I022,"):
            concl = (
                f"E019诊断完成：V4全期{v4_f['cagr']:+.1%}/去24年9-11月{v4_e['cagr']:+.1%}；"
                f"流动组(sg1+sg2,去北交所)可回收净上限{g_v4['ceiling_exep_bp']:+.2f}bp/日(t={g_v4['ceiling_exep_t']:+.2f})；"
                f"按冻结R10规则触发分支{pv['fired_branch']}(D2标签={pv['d2_flag_full'] or pv['d2_flag_exep']})"
            )
            next_step = f"按R10分支{pv['fired_branch']}设计下一代方案（2022-24已用于诊断耗尽，须在2015-21或理论冻结后做2025+一次性检验）"
            with IDEAS_CSV_PATH.open("a", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["I022", "2026-12-04", "架构师", "诊断归因", "IC到净收益缺口（the IC -> net P&L gap）", "已测-诊断完成", "E019", concl, next_step])

    # 2. experiments.csv (add E019 if not present)
    if EXPERIMENTS_CSV_PATH.exists():
        txt = EXPERIMENTS_CSV_PATH.read_text(encoding="utf-8")
        if "\nE019," not in txt and not txt.startswith("E019,"):
            res_str = (
                f"V4净CAGR全期{v4_f['cagr']:+.2%}/去24-09..11 {v4_e['cagr']:+.2%}；"
                f"流动组去北交所可回收净上限{g_v4['ceiling_exep_bp']:+.2f}bp/d(t={g_v4['ceiling_exep_t']:+.2f})；"
                f"R10触发分支{pv['fired_branch']}，D2流动性/北交所标签={pv['d2_flag_full'] or pv['d2_flag_exep']}"
            )
            concl_str = f"触发分支{pv['fired_branch']}；2022-2024诊断窗口已耗尽"
            with EXPERIMENTS_CSV_PATH.open("a", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow([
                    "E019", "2026-12-04", "L7-D IC→净收益全链路诊断(v0.2)", "I022;I012;I016",
                    "瀑布归因/Shapley+P(largest)/NullB/D1b/D2/D3/D4/R10决策图",
                    res_str, concl_str, str(REPORT_PATH),
                ])


def run_module_d(n_workers: int = 6) -> dict[str, Any]:
    t0 = time.perf_counter()
    assert PREREG_PATH.exists(), f"PREREG.md must be frozen before running! Missing: {PREREG_PATH}"
    prereg_sha = sha256_file(PREREG_PATH)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    disk_check()

    code_hashes = {
        p.name: sha256_file(p)
        for p in sorted(DIAG_DIR.glob("*.py"))
    }
    log_attempt(
        {
            "status": "started",
            "job": "l7_diag_v02_full",
            "prereg_sha256": prereg_sha,
            "code_sha256": code_hashes,
            "seeds": {
                "bootstrap": SEED_BOOTSTRAP,
                "null_a": SEED_NULL_A,
                "null_b": SEED_NULL_B,
                "sg0l": SEED_SG0L,
            },
        }
    )

    # 1. Load strictly truncated panel (<= 2024-12-31) and explicit frozen predictions
    print("[D] Loading strictly <= 2024-12-31 panel and explicit C1_POS predictions...", flush=True)
    t_load = time.perf_counter()
    panel_full = trim_panel_to_work_window(load_truncated_panel())
    gc.collect()
    pred = load_explicit_predictions()
    m = build_diag_market_data(panel_full)
    first_idx = m.date_to_idx[pred["date"].min()]
    print(f"[D] Loaded in {time.perf_counter()-t_load:.1f}s | RSS={check_rss('loaded'):.2f} GiB", flush=True)

    # 2. Profile ONE single ledger run BEFORE launching long parallel loops
    t_prof = time.perf_counter()
    pol_prof = make_policy(h=10, structure="single", buffer=True, lots=True, costfree=False)
    d_prof, _, _ = run_ledger(None, pred.select("date", "symbol", "prediction"), pol_prof, prepared=m.prepared, record=False, max_allowed_date=MAX_ALLOWED_DATE)
    prof_sec = time.perf_counter() - t_prof
    print(
        f"[D] Profile 1 V4 ledger run (record=False): {prof_sec:.3f}s | "
        f"Est. Null B (100x4 runs / {n_workers} workers) ~ {prof_sec * 400 / n_workers:.1f}s",
        flush=True,
    )
    del d_prof

    # 3. Ledger-matched sg0 (sg0L, 50 draws, needed by Step 7b and D4!)
    t_sg = time.perf_counter()
    print(f"[D] Running ledger-matched sg0L ({SG0L_DRAWS} draws, {n_workers} workers)...", flush=True)
    sg0L = run_ledger_matched_sg0(panel_full, m, first_idx, n_draws=SG0L_DRAWS, seed=SEED_SG0L, n_workers=n_workers)
    print(f"[D] sg0L done in {time.perf_counter()-t_sg:.1f}s | RSS={check_rss('sg0L'):.2f} GiB", flush=True)

    # 4. Main D1 Waterfall (Steps 0-7b) for V0, V3, V4 across Full / ex-BSE / ex-2024-09..11
    t_wf = time.perf_counter()
    print("[D] Running D1 Waterfall (Steps 0-7b)...", flush=True)
    wf = run_full_waterfall(panel_full, pred, m, sg0L["series"])
    print(f"[D] Waterfall done in {time.perf_counter()-t_wf:.1f}s | RSS={check_rss('wf'):.2f} GiB", flush=True)

    # Hard reconciliation & CAGR bridge asserts (R2)
    for vn in ("V0", "V3", "V4"):
        br_f = wf["tracks"][vn]["full"]["step7a_bridge"]["full"]
        br_e = wf["tracks"][vn]["full"]["step7a_bridge"]["ex_2024_09_11"]
        assert br_f["reconciliation_resid_o2o_vs_c2c_bp"] < 0.5, f"{vn} full o2o/c2c residual >= 0.5 bp/d"
        assert br_e["reconciliation_resid_o2o_vs_c2c_bp"] < 0.5, f"{vn} ex-ep o2o/c2c residual >= 0.5 bp/d"
        assert abs(br_f["cagr"] - REF_CAGR[vn]["full"]) * 100.0 < 0.1, f"{vn} full CAGR bridge mismatch"
        assert abs(br_e["cagr"] - REF_CAGR[vn]["ex_ep"]) * 100.0 < 0.1, f"{vn} ex-ep CAGR bridge mismatch"
    print("[D] Reconciliation (<0.5 bp/d) and CAGR bridge (<0.1 pp) gates PASSED!", flush=True)

    # 5. D1b Parallel Fill-Price Audit (minute parquets <= 2024)
    t_1b = time.perf_counter()
    print("[D] Running D1b parallel fill-price audit (open30, 30m-VWAP, day-VWAP)...", flush=True)
    from .waterfall import build_signals_index
    sig_full = build_signals_index(pred, m, ex_bse=False)
    d1b = run_d1b_fill_audit(m, sig_full, h_list=(5, 10), n=50)
    print(f"[D] D1b done in {time.perf_counter()-t_1b:.1f}s | RSS={check_rss('d1b'):.2f} GiB", flush=True)

    # 6. Exact 5-Toggle Shapley (R4) for V4 & V0 (Full + ex-BSE)
    t_sh = time.perf_counter()
    print(f"[D] Running 5-toggle exact Shapley (4 x 32 = 128 runs, {n_workers} workers)...", flush=True)
    shapley_v4_full = run_shapley_5_toggles(pred, m, h=10, ex_bse=False, n_workers=n_workers)
    shapley_v4_exbse = run_shapley_5_toggles(pred, m, h=10, ex_bse=True, n_workers=n_workers)
    shapley_v0_full = run_shapley_5_toggles(pred, m, h=5, ex_bse=False, n_workers=n_workers)
    shapley_v0_exbse = run_shapley_5_toggles(pred, m, h=5, ex_bse=True, n_workers=n_workers)
    print(f"[D] Shapley done in {time.perf_counter()-t_sh:.1f}s | RSS={check_rss('shapley'):.2f} GiB", flush=True)

    # 7. Null A (B=200), Null B (B=100), and Dumb-Score Books (R5)
    t_na = time.perf_counter()
    print(f"[D] Running Null A (B={NULL_A_REPS}, {n_workers} workers)...", flush=True)
    null_a = run_null_a(pred, m, n_reps=NULL_A_REPS, seed=SEED_NULL_A, n_workers=n_workers)
    print(f"[D] Null A done in {time.perf_counter()-t_na:.1f}s | RSS={check_rss('nullA'):.2f} GiB", flush=True)

    t_nb = time.perf_counter()
    print(f"[D] Running Null B (B={NULL_B_REPS}, {n_workers} workers)...", flush=True)
    obs_v0_st = wf["tracks"]["V0"]["full"]["step6_net"]["extra"]
    obs_v4_st = wf["tracks"]["V4"]["full"]["step6_net"]["extra"]
    null_b = run_null_b(
        pred, panel_full, m, sg0L["series"],
        obs_v0_stats={"annual_turnover": obs_v0_st["annual_turnover"], "weighted_rt_bps": obs_v0_st["weighted_rt_bps"]},
        obs_v4_stats={"annual_turnover": obs_v4_st["annual_turnover"], "weighted_rt_bps": obs_v4_st["weighted_rt_bps"]},
        n_reps=NULL_B_REPS, seed=SEED_NULL_B, n_workers=n_workers,
    )
    print(f"[D] Null B done in {time.perf_counter()-t_nb:.1f}s (TO/RT +-15% PASSED) | RSS={check_rss('nullB'):.2f} GiB", flush=True)

    t_db = time.perf_counter()
    print("[D] Running Dumb-score books...", flush=True)
    dumb_scores = run_dumb_score_books(pred, panel_full, m)
    print(f"[D] Dumb scores done in {time.perf_counter()-t_db:.1f}s | RSS={check_rss('dumb'):.2f} GiB", flush=True)

    # 8. D2 Segments (R6), D3 Decay (R7), D4 Concentration (R8), MDE (R9), R10 Decision Map
    t_d2 = time.perf_counter()
    print("[D] Running D2 segments...", flush=True)
    d2 = run_d2_segments(panel_full, pred, m)
    print(f"[D] D2 done in {time.perf_counter()-t_d2:.1f}s | RSS={check_rss('d2'):.2f} GiB", flush=True)

    t_d3 = time.perf_counter()
    print(f"[D] Running D3 decay surface + Null B FWER ({NULL_B_REPS} reps)...", flush=True)
    d3 = run_d3_decay(pred, m, null_b["strata_by_yr"], n_null_reps=NULL_B_REPS, seed=SEED_NULL_B)
    print(f"[D] D3 done in {time.perf_counter()-t_d3:.1f}s | RSS={check_rss('d3'):.2f} GiB", flush=True)

    t_d4 = time.perf_counter()
    print("[D] Running D4 concentration & MDE & R10 decision map...", flush=True)
    d4 = run_d4_concentration(wf, null_b, sg0L, m)
    mde_rows = compute_mde_table(wf)
    r10 = evaluate_r10_decision_map(pred, m, wf, shapley_v4_full, shapley_v0_full, d2)
    print(
        f"[D] D4/MDE/R10 done in {time.perf_counter()-t_d4:.1f}s | "
        f"R10 FIRED BRANCH = {r10['primary_verdict']['fired_branch']} | "
        f"D2 FLAG = {r10['primary_verdict']['d2_flag_full']} / {r10['primary_verdict']['d2_flag_exep']}",
        flush=True,
    )

    elapsed = time.perf_counter() - t0
    peak_rss = check_rss("final")
    runtime_meta = {
        "elapsed_sec": round(elapsed, 2),
        "peak_rss_gib": round(peak_rss, 3),
        "profile_1_v4_sec": round(prof_sec, 4),
        "n_workers": n_workers,
    }

    # 9. Save structured JSON artifacts & generate REPORT.md
    summary_payload = {
        "prereg_sha256": prereg_sha,
        "code_sha256": code_hashes,
        "runtime": runtime_meta,
        "waterfall": _json_clean(wf),
        "shapley_v4_full": _json_clean(shapley_v4_full),
        "shapley_v4_exbse": _json_clean(shapley_v4_exbse),
        "shapley_v0_full": _json_clean(shapley_v0_full),
        "shapley_v0_exbse": _json_clean(shapley_v0_exbse),
        "null_a": _json_clean(null_a),
        "null_b": _json_clean(null_b),
        "dumb_scores": _json_clean(dumb_scores),
        "sg0L": _json_clean(sg0L),
        "d1b": _json_clean(d1b),
        "d2": _json_clean(d2),
        "d3": _json_clean(d3),
        "d4": _json_clean(d4),
        "mde": mde_rows,
        "r10": _json_clean(r10),
    }
    (RESULTS_DIR / "diag_summary.json").write_text(json.dumps(summary_payload, indent=2, default=str), encoding="utf-8")
    pd.DataFrame(mde_rows).to_csv(RESULTS_DIR / "mde_table.csv", index=False)
    pd.DataFrame(d3["full"]["h_grid"]).to_csv(RESULTS_DIR / "d3_h_grid.csv", index=False)
    pd.DataFrame(d3["full"]["marginal"]).to_csv(RESULTS_DIR / "d3_marginal_alpha.csv", index=False)
    pd.DataFrame(d2["within_ic"]).to_csv(RESULTS_DIR / "d2_within_ic.csv", index=False)
    pd.DataFrame(d1b["summary"]).to_csv(RESULTS_DIR / "d1b_fill_audit.csv", index=False)

    generate_report(
        prereg_sha256=prereg_sha,
        wf=wf,
        shapley_v4_full=shapley_v4_full,
        shapley_v4_exbse=shapley_v4_exbse,
        shapley_v0_full=shapley_v0_full,
        shapley_v0_exbse=shapley_v0_exbse,
        null_a=null_a,
        null_b=null_b,
        dumb_scores=dumb_scores,
        sg0L=sg0L,
        d1b=d1b,
        d2=d2,
        d3=d3,
        d4=d4,
        mde_rows=mde_rows,
        r10=r10,
        runtime_meta=runtime_meta,
        out_path=REPORT_PATH,
    )
    print(f"[D] Wrote {REPORT_PATH}", flush=True)

    # 10. Log completion to attempts.jsonl & append I022 / E019 to CSVs
    log_attempt(
        {
            "status": "completed",
            "job": "l7_diag_v02_full",
            "prereg_sha256": prereg_sha,
            "code_sha256": code_hashes,
            "seconds": round(elapsed, 2),
            "peak_rss_gib": round(peak_rss, 3),
            "r10_fired_branch": r10["primary_verdict"]["fired_branch"],
            "r10_fired_reason": r10["primary_verdict"]["fired_reason"],
            "d2_flag_full": r10["primary_verdict"]["d2_flag_full"],
            "d2_flag_exep": r10["primary_verdict"]["d2_flag_exep"],
            "order0_gate_v4_ceiling_exep_bp": r10["order0_gate"]["V4"]["ceiling_exep_bp"],
            "order0_gate_v4_ceiling_exep_t": r10["order0_gate"]["V4"]["ceiling_exep_t"],
            "v4_full_cagr": wf["tracks"]["V4"]["full"]["step7a_bridge"]["full"]["cagr"],
            "v4_exep_cagr": wf["tracks"]["V4"]["full"]["step7a_bridge"]["ex_2024_09_11"]["cagr"],
            "v0_full_cagr": wf["tracks"]["V0"]["full"]["step7a_bridge"]["full"]["cagr"],
            "v0_exep_cagr": wf["tracks"]["V0"]["full"]["step7a_bridge"]["ex_2024_09_11"]["cagr"],
            "null_b_v0_to_rel_err": null_b["variants"]["V0"]["to_rel_err"],
            "null_b_v4_to_rel_err": null_b["variants"]["V4"]["to_rel_err"],
        }
    )
    _update_ideas_and_experiments_csv(r10, wf)
    disk_check()
    gc.collect()
    print(f"[D DONE] Total elapsed: {elapsed:.1f}s | Peak RSS: {peak_rss:.2f} GiB", flush=True)
    return summary_payload


if __name__ == "__main__":
    run_module_d(n_workers=4)
