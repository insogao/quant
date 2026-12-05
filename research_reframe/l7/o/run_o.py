"""L7 S5 Module O (I027): Opening-window confirmation & R-dip pull-back runner.

Strictly implements `D:\\quant\\research_reframe\\l7_design\\L7_MIN_SYNTHESIS_v0.2.md` + Amendment v0.2a:
1. Step 0 (Ceiling audit): share of t+1 open -> t+6 open Top-50 excess realised by each w in {0,1,3,5,15,30}.
2. Full 36-cell surface (30 signal rules: {own,sec,rel} x {+,-} x {1,3,5,15,30} at lambda=1 + 6 R-dip rules:
   {MA5,MA10,VWAP} x {cash, buy_1030}) + R0(0) economic gate + R0(w) delay controls + lambda in {0.5, 2.0}
   sensitivity + Random(w) B=200 replicates per w.
3. Primary test (theory-weak): R-rel+ and R-rel- at w=30 vs R0(0), Holm m=2, stationary bootstrap (block=20, B=10,000),
   ex-2024-09..11 lens; plus R0(30) delay gate and Random(30) B=200 gate.
4. Family-wise Studentized Romano-Wolf across all 36 cells vs R0(0) and vs matched R0(w).
5. Full & ex-BSE three-lens + per-year opening returns table (with log-growth, MDD, Calmar, vol drag, turnover).
"""
from __future__ import annotations

from research_reframe.common.config import apply_cpu_env_defaults

apply_cpu_env_defaults(polars_threads=10)

import argparse
import gc
import json
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np
import pandas as pd

from research_reframe.common.config import (
    EX_EPISODE_END,
    EX_EPISODE_START,
    sha256_file,
)
from research_reframe.common.report import (
    TRADING_DAYS_PER_YEAR_CN,
    format_three_lens_returns_table,
    geometric_summary,
    summarize_three_lens_returns,
)
from research_reframe.common.resources import check_memory_headroom
from research_reframe.common.stats import (
    holm_adjust,
    mde_80,
    paired_stationary_bootstrap_mean_diff,
    romano_wolf_studentized_mean_diff,
    romano_wolf_studentized_sharpe_diff,
)
from research_reframe.l7.o.data import O_DIR, RESULTS_DIR, WINDOWS, load_o_workspace_data
from research_reframe.l7.o.sim import OMarketEnv, simulate_5sleeve_signal_rule, simulate_rdip_rule

PREREG_PATH = O_DIR / "PREREG.md"
REPORT_PATH = O_DIR / "REPORT.md"

SIGNAL_KINDS: tuple[str, ...] = ("own+", "own-", "sec+", "sec-", "rel+", "rel-")
RDIP_LEVELS: tuple[str, ...] = ("MA5", "MA10", "VWAP")
RDIP_MODES: tuple[str, ...] = ("cash", "buy_1030")
N_RANDOM_REPS = 200
N_BOOT = 10_000
MEAN_BLOCK = 20.0
SEED_RAND = 2026120491
SEED_BOOT = 2026120495
SEED_RW = 2026120499
RAND_CACHE_PATH = RESULTS_DIR / "rand_null_200.npz"


def _rand_window_worker(args: tuple[int, int, OMarketEnv, np.ndarray]) -> tuple[int, np.ndarray, np.ndarray]:
    idx_w, w, env_f, ex_mask = args
    rng_w = np.random.default_rng(SEED_RAND + idx_w * 1009)
    ar_reps = np.empty(N_RANDOM_REPS, dtype=np.float64)
    lg_reps = np.empty(N_RANDOM_REPS, dtype=np.float64)
    for rep in range(N_RANDOM_REPS):
        rr = simulate_5sleeve_signal_rule(env_f, w=w, signal_kind="random", rng=rng_w)
        r_ex = rr["daily_df"]["return_"].to_numpy(dtype=np.float64)[ex_mask]
        ar_reps[rep] = float(np.mean(r_ex) * 1e4)
        lg_reps[rep] = float(np.mean(np.log1p(np.maximum(r_ex, -0.999999))) * TRADING_DAYS_PER_YEAR_CN)
    return w, ar_reps, lg_reps


def run_module_o(*, force_rebuild: bool = False) -> dict[str, Any]:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    assert PREREG_PATH.exists(), f"Missing PREREG.md at {PREREG_PATH}"
    prereg_sha = sha256_file(PREREG_PATH)

    print("[Module O] Loading workspace data & morning minute bars (<= 2024-12-31, ex B-shares)...", flush=True)
    ws = load_o_workspace_data(force_rebuild=force_rebuild)
    env_full = OMarketEnv(ws["calendar"], ws["panel"], ws["snap_df"], ws["rdip_df"], ws["top_full"], ex_bse=False)
    env_exbse = OMarketEnv(ws["calendar"], ws["panel"], ws["snap_df"], ws["rdip_df"], ws["top_exbse"], ex_bse=True)
    del ws
    gc.collect()

    # Build aligned ex-2024-09..11 mask on simulation dates [first .. T-1]
    first = env_full.entry_days[0]
    cal_ex_mask_full_len = np.array(
        [not (EX_EPISODE_START <= d <= EX_EPISODE_END) for d in env_full.dates], dtype=bool
    )
    ex_ep_mask = cal_ex_mask_full_len[first:]
    print(f"[Module O] Env ready: {len(ex_ep_mask)} active days ({int(ex_ep_mask.sum())} ex-2024-09..11).", flush=True)

    # ------------------------------------------------------------------
    # Step 0: Module O Ceiling Audit (Amendment v0.2a #6 — run FIRST!)
    # ------------------------------------------------------------------
    ceiling_rows = env_full.compute_ceiling_audit(cal_ex_mask_full_len)
    print("[Module O] === Step 0: Ceiling Audit (Top-50 excess realised by w) ===", flush=True)
    for cr in ceiling_rows:
        if cr["lens"] == "ex-2024-09..11":
            print(
                f"  w={cr['w']:2d}m: total5d={cr['total_5d_excess_bp']:+.2f}bp, "
                f"realised={cr['realised_by_w_bp']:+.2f}bp ({cr['share_realised']*100:.1f}%), "
                f"remaining={cr['remaining_after_w_bp']:+.2f}bp",
                flush=True,
            )

    # ------------------------------------------------------------------
    # Step 1: R0(0) Economic Gate & R0(w) Delay Controls (Full & ex-BSE)
    # ------------------------------------------------------------------
    r0_full: dict[int, dict[str, Any]] = {}
    r0_exbse: dict[int, dict[str, Any]] = {}
    for w in WINDOWS:
        r0_full[w] = simulate_5sleeve_signal_rule(env_full, w=w, signal_kind="R0")
        r0_exbse[w] = simulate_5sleeve_signal_rule(env_exbse, w=w, signal_kind="R0")

    r_r0_0_ex = r0_full[0]["daily_df"]["return_"].to_numpy(dtype=np.float64)[ex_ep_mask]
    g_r0_0_ex = np.log1p(np.maximum(r_r0_0_ex, -0.999999))

    # ------------------------------------------------------------------
    # Step 2: Random(w) Selection Control (B=200 per w in {1,3,5,15,30})
    # ------------------------------------------------------------------
    rand_null: dict[int, dict[str, np.ndarray]] = {}
    if not force_rebuild and RAND_CACHE_PATH.exists():
        z_r = np.load(RAND_CACHE_PATH)
        for w in (1, 3, 5, 15, 30):
            rand_null[w] = {"ex_arith_bp": z_r[f"ar_{w}"], "ex_logg_ann": z_r[f"lg_{w}"]}
        print("[Module O] Loaded cached Random(w) B=200 replicates.", flush=True)
    else:
        print(f"[Module O] Running Random(w) control ({N_RANDOM_REPS} reps x 5 windows, 5 workers)...", flush=True)
        tasks_r = [(idx_w, w, env_full, ex_ep_mask) for idx_w, w in enumerate((1, 3, 5, 15, 30))]
        save_d: dict[str, np.ndarray] = {}
        with ProcessPoolExecutor(max_workers=5) as ex:
            for w, ar_reps, lg_reps in ex.map(_rand_window_worker, tasks_r):
                rand_null[w] = {"ex_arith_bp": ar_reps, "ex_logg_ann": lg_reps}
                save_d[f"ar_{w}"] = ar_reps
                save_d[f"lg_{w}"] = lg_reps
                print(
                    f"  [Random w={w:2d}] ex_arith_med={np.median(ar_reps):+.2f}bp/d, "
                    f"p95={np.quantile(ar_reps, 0.95):+.2f}bp/d",
                    flush=True,
                )
        np.savez_compressed(RAND_CACHE_PATH, **save_d)

    # ------------------------------------------------------------------
    # Step 3: Full 36-Cell Surface (30 signal + 6 R-dip) + lambda sensitivity
    # ------------------------------------------------------------------
    print("[Module O] Running 36-cell surface (Full & ex-BSE) + lambda sensitivity...", flush=True)
    surface_rows: list[dict[str, Any]] = []
    R_36_ex: list[np.ndarray] = []
    G_36_ex: list[np.ndarray] = []
    R_delay_36_ex: list[np.ndarray] = []
    G_delay_36_ex: list[np.ndarray] = []
    cell_full_dfs: dict[str, pd.DataFrame] = {}
    cell_exbse_dfs: dict[str, pd.DataFrame] = {}
    rdip_decomps: list[dict[str, Any]] = []

    cell_idx = 0
    for w in (1, 3, 5, 15, 30):
        r_r0_w_ex = r0_full[w]["daily_df"]["return_"].to_numpy(dtype=np.float64)[ex_ep_mask]
        g_r0_w_ex = np.log1p(np.maximum(r_r0_w_ex, -0.999999))
        for sk in SIGNAL_KINDS:
            cid = f"R-{sk}_w{w}"
            res_f = simulate_5sleeve_signal_rule(env_full, w=w, signal_kind=sk, lam=1.0)
            res_eb = simulate_5sleeve_signal_rule(env_exbse, w=w, signal_kind=sk, lam=1.0)
            cell_full_dfs[cid] = res_f["daily_df"]
            cell_exbse_dfs[cid] = res_eb["daily_df"]

            r_f = res_f["daily_df"]["return_"].to_numpy(dtype=np.float64)
            r_ex = r_f[ex_ep_mask]
            g_ex = np.log1p(np.maximum(r_ex, -0.999999))
            R_36_ex.append(r_ex)
            G_36_ex.append(g_ex)
            R_delay_36_ex.append(r_r0_w_ex)
            G_delay_36_ex.append(g_r0_w_ex)

            b_ar_0 = paired_stationary_bootstrap_mean_diff(r_ex, r_r0_0_ex, mean_block=MEAN_BLOCK, n_boot=N_BOOT, seed=SEED_BOOT + cell_idx * 13)
            b_lg_0 = paired_stationary_bootstrap_mean_diff(g_ex, g_r0_0_ex, mean_block=MEAN_BLOCK, n_boot=N_BOOT, seed=SEED_BOOT + cell_idx * 13 + 1)
            b_ar_w = paired_stationary_bootstrap_mean_diff(r_ex, r_r0_w_ex, mean_block=MEAN_BLOCK, n_boot=N_BOOT, seed=SEED_BOOT + cell_idx * 13 + 2)
            b_lg_w = paired_stationary_bootstrap_mean_diff(g_ex, g_r0_w_ex, mean_block=MEAN_BLOCK, n_boot=N_BOOT, seed=SEED_BOOT + cell_idx * 13 + 3)

            gs_full = geometric_summary(r_f)
            gs_ex = geometric_summary(r_ex)
            gs_eb = geometric_summary(res_eb["daily_df"]["return_"].to_numpy(dtype=np.float64))
            p_rand_ar = float((1 + np.sum(rand_null[w]["ex_arith_bp"] >= gs_ex["arith_bp_d"])) / (N_RANDOM_REPS + 1))
            p_rand_lg = float((1 + np.sum(rand_null[w]["ex_logg_ann"] >= gs_ex["log_growth"])) / (N_RANDOM_REPS + 1))

            surface_rows.append(
                {
                    "cell_id": cid,
                    "family": "signal",
                    "w": w,
                    "is_primary": cid in ("R-rel+_w30", "R-rel-_w30"),
                    "unfillable_skips": res_f["unfillable_skips"],
                    "mean_cash_frac": res_f["mean_cash_frac"],
                    "ann_turnover": res_f["ann_turnover"],
                    "mean_cohort_exc_5d_bp": res_f["mean_cohort_exc_5d_bp"],
                    "full_cagr": gs_full["cagr"],
                    "full_logg": gs_full["log_growth"],
                    "full_mdd": gs_full["mdd"],
                    "full_calmar": gs_full["calmar"],
                    "full_sharpe": gs_full["sharpe"],
                    "exbse_cagr": gs_eb["cagr"],
                    "exbse_logg": gs_eb["log_growth"],
                    "ex_cagr": gs_ex["cagr"],
                    "ex_logg": gs_ex["log_growth"],
                    "ex_arith_bp": gs_ex["arith_bp_d"],
                    "ex_drag_bp": gs_ex["vol_drag_bp_d"],
                    "ex_mdd": gs_ex["mdd"],
                    "ex_calmar": gs_ex["calmar"],
                    "ex_sharpe": gs_ex["sharpe"],
                    "vs0_arith_bp": float(b_ar_0["mean_diff"] * 1e4),
                    "vs0_arith_se_bp": float(b_ar_0["boot_se"] * 1e4),
                    "vs0_arith_p_two": float(b_ar_0["p_two_sided"]),
                    "vs0_arith_p_one": float(b_ar_0["p_one_sided_gt"]),
                    "vs0_mde80_bp": float(3.0830 * b_ar_0["boot_se"] * 1e4),
                    "vs0_logg_ann": float(b_lg_0["mean_diff"] * TRADING_DAYS_PER_YEAR_CN),
                    "vs0_logg_p_two": float(b_lg_0["p_two_sided"]),
                    "vsw_arith_bp": float(b_ar_w["mean_diff"] * 1e4),
                    "vsw_arith_p_two": float(b_ar_w["p_two_sided"]),
                    "vsw_logg_ann": float(b_lg_w["mean_diff"] * TRADING_DAYS_PER_YEAR_CN),
                    "p_rand_arith": p_rand_ar,
                    "p_rand_logg": p_rand_lg,
                }
            )
            cell_idx += 1

    # 6 R-dip cells (vs R0(0) and vs R0(30) delay control)
    r_r0_30_ex = r0_full[30]["daily_df"]["return_"].to_numpy(dtype=np.float64)[ex_ep_mask]
    g_r0_30_ex = np.log1p(np.maximum(r_r0_30_ex, -0.999999))
    for lvl in RDIP_LEVELS:
        for um in RDIP_MODES:
            cid = f"R-dip_{lvl}_{um}"
            res_f = simulate_rdip_rule(env_full, level_kind=lvl, unfilled_mode=um)
            res_eb = simulate_rdip_rule(env_exbse, level_kind=lvl, unfilled_mode=um)
            cell_full_dfs[cid] = res_f["daily_df"]
            cell_exbse_dfs[cid] = res_eb["daily_df"]
            rdip_decomps.append(res_f["decomposition"])

            r_f = res_f["daily_df"]["return_"].to_numpy(dtype=np.float64)
            r_ex = r_f[ex_ep_mask]
            g_ex = np.log1p(np.maximum(r_ex, -0.999999))
            R_36_ex.append(r_ex)
            G_36_ex.append(g_ex)
            R_delay_36_ex.append(r_r0_30_ex)
            G_delay_36_ex.append(g_r0_30_ex)

            b_ar_0 = paired_stationary_bootstrap_mean_diff(r_ex, r_r0_0_ex, mean_block=MEAN_BLOCK, n_boot=N_BOOT, seed=SEED_BOOT + cell_idx * 13)
            b_lg_0 = paired_stationary_bootstrap_mean_diff(g_ex, g_r0_0_ex, mean_block=MEAN_BLOCK, n_boot=N_BOOT, seed=SEED_BOOT + cell_idx * 13 + 1)
            b_ar_w = paired_stationary_bootstrap_mean_diff(r_ex, r_r0_30_ex, mean_block=MEAN_BLOCK, n_boot=N_BOOT, seed=SEED_BOOT + cell_idx * 13 + 2)
            b_lg_w = paired_stationary_bootstrap_mean_diff(g_ex, g_r0_30_ex, mean_block=MEAN_BLOCK, n_boot=N_BOOT, seed=SEED_BOOT + cell_idx * 13 + 3)

            gs_full = geometric_summary(r_f)
            gs_ex = geometric_summary(r_ex)
            gs_eb = geometric_summary(res_eb["daily_df"]["return_"].to_numpy(dtype=np.float64))
            p_rand_ar = float((1 + np.sum(rand_null[30]["ex_arith_bp"] >= gs_ex["arith_bp_d"])) / (N_RANDOM_REPS + 1))
            p_rand_lg = float((1 + np.sum(rand_null[30]["ex_logg_ann"] >= gs_ex["log_growth"])) / (N_RANDOM_REPS + 1))

            surface_rows.append(
                {
                    "cell_id": cid,
                    "family": "rdip",
                    "w": 60,
                    "is_primary": False,
                    "unfillable_skips": res_f["unfillable_skips"],
                    "mean_cash_frac": res_f["mean_cash_frac"],
                    "ann_turnover": res_f["ann_turnover"],
                    "mean_cohort_exc_5d_bp": np.nan,
                    "full_cagr": gs_full["cagr"],
                    "full_logg": gs_full["log_growth"],
                    "full_mdd": gs_full["mdd"],
                    "full_calmar": gs_full["calmar"],
                    "full_sharpe": gs_full["sharpe"],
                    "exbse_cagr": gs_eb["cagr"],
                    "exbse_logg": gs_eb["log_growth"],
                    "ex_cagr": gs_ex["cagr"],
                    "ex_logg": gs_ex["log_growth"],
                    "ex_arith_bp": gs_ex["arith_bp_d"],
                    "ex_drag_bp": gs_ex["vol_drag_bp_d"],
                    "ex_mdd": gs_ex["mdd"],
                    "ex_calmar": gs_ex["calmar"],
                    "ex_sharpe": gs_ex["sharpe"],
                    "vs0_arith_bp": float(b_ar_0["mean_diff"] * 1e4),
                    "vs0_arith_se_bp": float(b_ar_0["boot_se"] * 1e4),
                    "vs0_arith_p_two": float(b_ar_0["p_two_sided"]),
                    "vs0_arith_p_one": float(b_ar_0["p_one_sided_gt"]),
                    "vs0_mde80_bp": float(3.0830 * b_ar_0["boot_se"] * 1e4),
                    "vs0_logg_ann": float(b_lg_0["mean_diff"] * TRADING_DAYS_PER_YEAR_CN),
                    "vs0_logg_p_two": float(b_lg_0["p_two_sided"]),
                    "vsw_arith_bp": float(b_ar_w["mean_diff"] * 1e4),
                    "vsw_arith_p_two": float(b_ar_w["p_two_sided"]),
                    "vsw_logg_ann": float(b_lg_w["mean_diff"] * TRADING_DAYS_PER_YEAR_CN),
                    "p_rand_arith": p_rand_ar,
                    "p_rand_logg": p_rand_lg,
                }
            )
            cell_idx += 1

    # Descriptive lambda in {0.5, 2.0} sensitivity for primary cells R-rel+ / R-rel- at w=30
    lam_sens: list[dict[str, Any]] = []
    for sk in ("rel+", "rel-"):
        for lam_v in (0.5, 1.0, 2.0):
            rr = simulate_5sleeve_signal_rule(env_full, w=30, signal_kind=sk, lam=lam_v)
            r_ex = rr["daily_df"]["return_"].to_numpy(dtype=np.float64)[ex_ep_mask]
            gs = geometric_summary(r_ex)
            lam_sens.append(
                {
                    "rule": f"R-{sk}_w30",
                    "lambda": lam_v,
                    "ex_cagr": gs["cagr"],
                    "ex_logg": gs["log_growth"],
                    "ex_arith_bp": gs["arith_bp_d"],
                    "vs0_arith_bp": float(np.mean(r_ex - r_r0_0_ex) * 1e4),
                    "vsw_arith_bp": float(np.mean(r_ex - r_r0_30_ex) * 1e4),
                }
            )

    # ------------------------------------------------------------------
    # Step 4: Primary Holm m=2 & 36-Cell Studentized Romano-Wolf
    # ------------------------------------------------------------------
    print("[Module O] Running Primary Holm m=2 & 36-cell Studentized Romano-Wolf (B=10,000)...", flush=True)
    prim_plus = next(r for r in surface_rows if r["cell_id"] == "R-rel+_w30")
    prim_minus = next(r for r in surface_rows if r["cell_id"] == "R-rel-_w30")
    holm_p_ar = holm_adjust([prim_plus["vs0_arith_p_two"], prim_minus["vs0_arith_p_two"]])
    holm_p_lg = holm_adjust([prim_plus["vs0_logg_p_two"], prim_minus["vs0_logg_p_two"]])
    prim_plus["holm_p_vs0_arith"] = float(holm_p_ar[0])
    prim_minus["holm_p_vs0_arith"] = float(holm_p_ar[1])
    prim_plus["holm_p_vs0_logg"] = float(holm_p_lg[0])
    prim_minus["holm_p_vs0_logg"] = float(holm_p_lg[1])

    R_mat = np.vstack(R_36_ex)
    G_mat = np.vstack(G_36_ex)
    Rd_mat = np.vstack(R_delay_36_ex)
    Gd_mat = np.vstack(G_delay_36_ex)

    rw_ar_0 = romano_wolf_studentized_mean_diff(R_mat - r_r0_0_ex[None, :], mean_block=MEAN_BLOCK, n_boot=N_BOOT, seed=SEED_RW, one_sided=True)
    rw_lg_0 = romano_wolf_studentized_mean_diff(G_mat - g_r0_0_ex[None, :], mean_block=MEAN_BLOCK, n_boot=N_BOOT, seed=SEED_RW + 1, one_sided=True)
    rw_ar_w = romano_wolf_studentized_mean_diff(R_mat - Rd_mat, mean_block=MEAN_BLOCK, n_boot=N_BOOT, seed=SEED_RW + 2, one_sided=True)
    rw_sr_0 = romano_wolf_studentized_sharpe_diff(R_mat, np.repeat(r_r0_0_ex[None, :], len(surface_rows), axis=0), mean_block=MEAN_BLOCK, n_boot=N_BOOT, seed=SEED_RW + 3, one_sided=True)

    for i_c, row in enumerate(surface_rows):
        row["rw_p_arith_vs0"] = float(rw_ar_0["rw_p"][i_c])
        row["rw_p_logg_vs0"] = float(rw_lg_0["rw_p"][i_c])
        row["rw_p_arith_vsw"] = float(rw_ar_w["rw_p"][i_c])
        row["rw_p_sharpe_vs0"] = float(rw_sr_0["rw_p"][i_c])
        row["delta_sharpe_vs0"] = float(rw_sr_0["delta_sharpe"][i_c])

    # Gate check: primary cell passes if beats R0(0) at Holm p<0.05 AND beats R0(30) AND beats Random(30) at p<0.05
    def _passes_all(r: dict[str, Any]) -> bool:
        return bool(
            r["vs0_arith_bp"] > 0.0
            and r.get("holm_p_vs0_arith", 1.0) < 0.05
            and r["vsw_arith_bp"] > 0.0
            and r["vsw_arith_p_two"] < 0.05
            and r["p_rand_arith"] < 0.05
        )

    prim_pass = _passes_all(prim_plus) or _passes_all(prim_minus)
    min_rw_0 = float(min(r["rw_p_arith_vs0"] for r in surface_rows))
    min_rw_lg0 = float(min(r["rw_p_logg_vs0"] for r in surface_rows))
    min_rw_w = float(min(r["rw_p_arith_vsw"] for r in surface_rows))
    verdict = "CANDIDATE_PRIMARY" if prim_pass else ("CANDIDATE_SURFACE_ONLY" if min(min_rw_0, min_rw_lg0) < 0.05 else "FAIL_DESCRIPTIVE")

    # Opening three-lens + per-year returns table
    opening_rows: list[dict[str, Any]] = []
    for lbl, df_f, df_eb in (
        ("R0(0) Open Baseline (Econ Gate)", r0_full[0]["daily_df"], r0_exbse[0]["daily_df"]),
        ("R0(30) 10:01 Delay Control", r0_full[30]["daily_df"], r0_exbse[30]["daily_df"]),
        ("Primary: R-rel+ w=30 (λ=1)", cell_full_dfs["R-rel+_w30"], cell_exbse_dfs["R-rel+_w30"]),
        ("Primary: R-rel- w=30 (λ=1)", cell_full_dfs["R-rel-_w30"], cell_exbse_dfs["R-rel-_w30"]),
        ("R-dip VWAP (cash)", cell_full_dfs["R-dip_VWAP_cash"], cell_exbse_dfs["R-dip_VWAP_cash"]),
        ("R-dip VWAP (buy_1030)", cell_full_dfs["R-dip_VWAP_buy_1030"], cell_exbse_dfs["R-dip_VWAP_buy_1030"]),
    ):
        opening_rows.extend(summarize_three_lens_returns(df_f, df_eb, variant=lbl))

    # Delay curve summary (R0(w) for w in WINDOWS)
    r0_summary = []
    for w in WINDOWS:
        gs_f = geometric_summary(r0_full[w]["daily_df"]["return_"].to_numpy(dtype=np.float64))
        gs_ex = geometric_summary(r0_full[w]["daily_df"]["return_"].to_numpy(dtype=np.float64)[ex_ep_mask])
        gs_eb = geometric_summary(r0_exbse[w]["daily_df"]["return_"].to_numpy(dtype=np.float64))
        r0_summary.append(
            {
                "w": w,
                "unfillable_skips": r0_full[w]["unfillable_skips"],
                "mean_cash_frac": r0_full[w]["mean_cash_frac"],
                "ann_turnover": r0_full[w]["ann_turnover"],
                "mean_cohort_exc_5d_bp": r0_full[w]["mean_cohort_exc_5d_bp"],
                "full_cagr": gs_f["cagr"],
                "full_logg": gs_f["log_growth"],
                "full_mdd": gs_f["mdd"],
                "full_calmar": gs_f["calmar"],
                "exbse_cagr": gs_eb["cagr"],
                "ex_cagr": gs_ex["cagr"],
                "ex_logg": gs_ex["log_growth"],
                "ex_arith_bp": gs_ex["arith_bp_d"],
                "ex_mdd": gs_ex["mdd"],
                "ex_calmar": gs_ex["calmar"],
            }
        )

    pd.DataFrame(surface_rows).to_csv(RESULTS_DIR / "o_surface_36.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(rdip_decomps).to_csv(RESULTS_DIR / "o_rdip_decomp.csv", index=False, encoding="utf-8-sig")

    elapsed = time.perf_counter() - t0
    mem = check_memory_headroom("o_finish")
    summary: dict[str, Any] = {
        "queued_experiment": "E027",
        "idea_id": "I027",
        "trial_family": "l7_o",
        "prereg_sha256": prereg_sha,
        "verdict": verdict,
        "ceiling_audit": ceiling_rows,
        "r0_delay_curve": r0_summary,
        "primary_plus": prim_plus,
        "primary_minus": prim_minus,
        "surface_36": surface_rows,
        "rdip_decompositions": rdip_decomps,
        "lambda_sensitivity": lam_sens,
        "rw_summary": {
            "min_rw_p_arith_vs0": min_rw_0,
            "min_rw_p_logg_vs0": min_rw_lg0,
            "min_rw_p_arith_vsw": min_rw_w,
            "min_rw_p_sharpe_vs0": float(min(r["rw_p_sharpe_vs0"] for r in surface_rows)),
        },
        "opening_rows": opening_rows,
        "elapsed_seconds": elapsed,
        "peak_rss_gib": mem["tree_rss_gib"],
    }
    (RESULTS_DIR / "o_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    _write_o_report(summary)
    return summary


def _write_o_report(summary: dict[str, Any]) -> None:
    pp, pm = summary["primary_plus"], summary["primary_minus"]
    rw = summary["rw_summary"]
    ceil_ex30 = next(c for c in summary["ceiling_audit"] if c["lens"] == "ex-2024-09..11" and c["w"] == 30)
    bounded_note = (
        f"YES (`{ceil_ex30['share_realised']*100:.1f}% >= 80%` realised by `w = 30` -> O's maximum possible gain is bounded)"
        if ceil_ex30["bounded_ge_80pct"]
        else f"NO (`{ceil_ex30['share_realised']*100:.1f}% < 80%` realised by `w = 30`)"
    )

    lines: list[str] = [
        "# L7 S5 Module O (I027; queued as E027) — Opening Confirmation & R-Dip Pull-Back (`l7/o`) Report",
        "",
        f"- **Verdict (Descriptive / Candidate-Only; 2022–2024 spent):** **`{summary['verdict']}`**.",
        f"- **Pre-registration:** [`PREREG.md`](file:///D:/quant/research_reframe/l7/o/PREREG.md) (`sha256`: `{summary['prereg_sha256']}`).",
        f"- **Ceiling Audit (Amendment v0.2a #6):** `{bounded_note}` (`ex-2024-09..11` Top-50 5d excess `= {ceil_ex30['total_5d_excess_bp']:+.2f} bp`; realised by `w=30` `= {ceil_ex30['realised_by_w_bp']:+.2f} bp`, remaining `= {ceil_ex30['remaining_after_w_bp']:+.2f} bp`).",
        f"- **Frozen Primary Cells (theory-weak, Holm `m = 2`, `ex-2024-09..11`):**",
        f"  - **`R-rel+ w=30`** vs `R0(0)`: Arith `{pp['vs0_arith_bp']:+.2f} bp/d` (`p_Holm = {pp['holm_p_vs0_arith']:.4f}`, `MDE80 = {pp['vs0_mde80_bp']:.2f} bp/d`, `RW p = {pp['rw_p_arith_vs0']:.4f}`), LogG `{pp['vs0_logg_ann']*100:+.2f}%/yr`; vs `R0(30)`: `{pp['vsw_arith_bp']:+.2f} bp/d` (`p = {pp['vsw_arith_p_two']:.4f}`); vs `Random(30)` (`B=200`): `p_perm = {pp['p_rand_arith']:.4f}`.",
        f"  - **`R-rel- w=30`** vs `R0(0)`: Arith `{pm['vs0_arith_bp']:+.2f} bp/d` (`p_Holm = {pm['holm_p_vs0_arith']:.4f}`, `MDE80 = {pm['vs0_mde80_bp']:.2f} bp/d`, `RW p = {pm['rw_p_arith_vs0']:.4f}`), LogG `{pm['vs0_logg_ann']*100:+.2f}%/yr`; vs `R0(30)`: `{pm['vsw_arith_bp']:+.2f} bp/d` (`p = {pm['vsw_arith_p_two']:.4f}`); vs `Random(30)` (`B=200`): `p_perm = {pm['p_rand_arith']:.4f}`.",
        f"- **36-Cell Studentized Romano–Wolf (`ex-2024-09..11`, `B = 10,000`, `block = 20`):** min `RW p` = `{rw['min_rw_p_arith_vs0']:.4f}` (Arith vs `R0(0)`), `{rw['min_rw_p_logg_vs0']:.4f}` (LogG vs `R0(0)`), `{rw['min_rw_p_arith_vsw']:.4f}` (Arith vs `R0(w)`), `{rw['min_rw_p_sharpe_vs0']:.4f}` (Sharpe vs `R0(0)`).",
        "",
        "## 1. Opening Three-Lens & Per-Year Returns Table (5-Cohort H5 Net Sleeves, P0-1 Tick Costs)",
        "",
        format_three_lens_returns_table(summary["opening_rows"]),
        "",
        "## 2. Step 0 — Module O Ceiling Audit (`Top-50 C1_POS − EW_univ(w)`, Amendment v0.2a #6)",
        "",
        "| Lens | Window `w` (min) | Total `t+1 open → t+6 open` Excess (bp) | Realised by `w` (bp) | Remaining `w → t+6 open` (bp) | Share Realised | `>= 80%` Bounded? |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for cr in summary["ceiling_audit"]:
        lines.append(
            f"| {cr['lens']} | {cr['w']} | {cr['total_5d_excess_bp']:+.2f} | {cr['realised_by_w_bp']:+.2f} | "
            f"{cr['remaining_after_w_bp']:+.2f} | {cr['share_realised']*100:.1f}% | {'YES' if cr['bounded_ge_80pct'] else 'NO'} |"
        )

    lines.extend([
        "",
        "## 3. Delay Curve `R0(w)` (Unconditional Top-50 Entry Delay Cost & Unfillable Counts)",
        "",
        "| `w` (min) | Fill Bar | Unfillable Skips | Mean Cash% | Cohort 5d Excess vs `EW_univ(w)` (bp) | Full CAGR | ex-BSE CAGR | `ex-ep` CAGR | `ex-ep` LogG (×242) | `ex-ep` Arith (bp/d) | `ex-ep` MDD | `ex-ep` Calmar |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    fill_lbl = {0: "09:30 open", 1: "09:32 VWAP", 3: "09:34 VWAP", 5: "09:36 VWAP", 15: "09:46 VWAP", 30: "10:01 VWAP"}
    for r0 in summary["r0_delay_curve"]:
        lines.append(
            f"| {r0['w']} | {fill_lbl[r0['w']]} | {r0['unfillable_skips']:,} | {r0['mean_cash_frac']*100:.1f}% | "
            f"{r0['mean_cohort_exc_5d_bp']:+.2f} | {r0['full_cagr']*100:+.2f}% | {r0['exbse_cagr']*100:+.2f}% | "
            f"{r0['ex_cagr']*100:+.2f}% | {r0['ex_logg']*100:+.2f}% | {r0['ex_arith_bp']:+.2f} | "
            f"{r0['ex_mdd']*100:.1f}% | {r0['ex_calmar']:+.2f} |"
        )

    lines.extend([
        "",
        "## 4. Full 36-Cell Surface (`ex-2024-09..11` Primary Lens + Studentized Romano–Wolf)",
        "",
        "| Cell | Unfill | Cash% | CAGR | LogG (×242) | Arith (bp/d) | σ²/2 Drag | MDD | Calmar | Turn | `Δ` vs `R0(0)` (bp/d, `p2`/`RWp`) | `ΔLG` vs `R0(0)` (`RWp`) | `Δ` vs `R0(w)` (bp/d, `p2`/`RWp`) | `Rand(w)` `p` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|---:|",
    ])
    for r in summary["surface_36"]:
        tag = " ★" if r["is_primary"] else ""
        lines.append(
            f"| **`{r['cell_id']}`**{tag} | {r['unfillable_skips']:,} | {r['mean_cash_frac']*100:.1f}% | "
            f"{r['ex_cagr']*100:+.2f}% | {r['ex_logg']*100:+.2f}% | {r['ex_arith_bp']:+.2f} | {r['ex_drag_bp']:.2f} | "
            f"{r['ex_mdd']*100:.1f}% | {r['ex_calmar']:+.2f} | {r['ann_turnover']:.1f}x | "
            f"{r['vs0_arith_bp']:+.2f} ({r['vs0_arith_p_two']:.3f}/{r['rw_p_arith_vs0']:.3f}) | "
            f"{r['vs0_logg_ann']*100:+.2f}% ({r['rw_p_logg_vs0']:.3f}) | "
            f"{r['vsw_arith_bp']:+.2f} ({r['vsw_arith_p_two']:.3f}/{r['rw_p_arith_vsw']:.3f}) | "
            f"{r['p_rand_arith']:.3f} |"
        )

    lines.extend([
        "",
        "## 5. R-Dip Required 4-Part Decomposition (Trade-Level Gross 5d Returns to `t+6` Open)",
        "",
        "| Level | Unfilled Mode | Gap-Below% (`open<=L`, 5d bp) | Trade-Through% (Price Imp bp) | TT Fill 5d vs Matched Open 5d (bp) | Unfilled% (Missed Open 5d bp) | Matched All Filled vs Open (bp) | Mean Cash% |",
        "|---|---|---|---|---|---|---|---:|",
    ])
    for d in summary["rdip_decompositions"]:
        lines.append(
            f"| **{d['level']}** | `{d['unfilled_mode']}` | "
            f"{d['gap_below_share']*100:.1f}% ({d['gap_below_5d_bp']:+.1f}) | "
            f"{d['trade_through_share']*100:.1f}% ({d['tt_price_imp_bp']:+.1f}) | "
            f"{d['tt_fill_5d_bp']:+.1f} vs {d['tt_matched_open_5d_bp']:+.1f} | "
            f"{d['unfilled_share']*100:.1f}% ({d['unfilled_missed_5d_bp']:+.1f}) | "
            f"{d['matched_all_fill_5d_bp']:+.1f} vs {d['matched_all_open_5d_bp']:+.1f} | "
            f"{d['mean_cash_frac']*100:.1f}% |"
        )

    lines.extend([
        "",
        "## 6. Descriptive `λ ∈ {0.5, 1.0, 2.0}` Sensitivity at `w = 30` (`ex-2024-09..11`)",
        "",
        "| Rule | `λ` | `ex-ep` CAGR | `ex-ep` LogG (×242) | `ex-ep` Arith (bp/d) | `Δ` vs `R0(0)` (bp/d) | `Δ` vs `R0(30)` (bp/d) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for ls in summary["lambda_sensitivity"]:
        lines.append(
            f"| `{ls['rule']}` | {ls['lambda']:.1f} | {ls['ex_cagr']*100:+.2f}% | {ls['ex_logg']*100:+.2f}% | "
            f"{ls['ex_arith_bp']:+.2f} | {ls['vs0_arith_bp']:+.2f} | {ls['vsw_arith_bp']:+.2f} |"
        )

    lines.extend([
        "",
        "## 7. Artifacts",
        "",
        "- [`o_summary.json`](file:///D:/quant/research_reframe/l7/o/results/o_summary.json)",
        "- [`o_surface_36.csv`](file:///D:/quant/research_reframe/l7/o/results/o_surface_36.csv)",
        "- [`o_rdip_decomp.csv`](file:///D:/quant/research_reframe/l7/o/results/o_rdip_decomp.csv)",
        f"- Elapsed: `{summary['elapsed_seconds']:.1f}s`, RSS: `{summary['peak_rss_gib']:.2f} GiB`.",
    ])
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force-rebuild", action="store_true")
    args = ap.parse_args()
    res = run_module_o(force_rebuild=args.force_rebuild)
    pp, pm = res["primary_plus"], res["primary_minus"]
    print(
        f"\n[Module O DONE] verdict={res['verdict']} "
        f"R-rel+30 vs0={pp['vs0_arith_bp']:+.2f}bp/d(pH={pp['holm_p_vs0_arith']:.4f}) "
        f"R-rel-30 vs0={pm['vs0_arith_bp']:+.2f}bp/d(pH={pm['holm_p_vs0_arith']:.4f}) "
        f"minRW0={res['rw_summary']['min_rw_p_arith_vs0']:.4f} elapsed={res['elapsed_seconds']:.1f}s"
    )
