"""Main runner for L7 Portfolio Allocation Experiment (v0.2 — Rulings 1–5).

Executes:
1. Causal monthly-rebalanced Top-10 PIT SW-L1 sector basket ledger (2014–2024, exact decision_v3 costs).
2. Confirmatory Track 1 (2015–2024, book sg0 + disjoint SW-L1 sectors):
   - Full frozen surface W in {60, 120, 250} x {weekly, monthly} across 3x3 factorial arms + benchmarks.
   - Primary cell (W=120, monthly): P1 & P2 stationary bootstrap (block=20, B=10,000), Holm m=2.
   - Factorial decomposition: hedge value, rotation value + B=500 shuffled-mu permutation null.
   - Static average-weight control Static(w_bar), Vol-matched book+cash, gamma sensitivity, era split,
     and post-hoc descriptive BIG6 sensitivity.
3. Descriptive Track 2 (2022–2024, real C1_POS sleeves V4, V0, V4_exBSE, V0_exBSE via decision_v3).
4. Logs structured audit entries to `research_log/attempts.jsonl` (`trial_family='l7_alloc'`).
"""
from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import datetime as dt
import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from ...dataset import disk_check
from .backtest import (
    FACTORIAL_ARMS,
    bootstrap_sharpe_contrast,
    build_cost_lookup,
    compute_metrics,
    holm_bonferroni,
    run_shuffled_mu_permutation_null,
    run_single_arm_backtest,
    run_static_avg_weight_control,
)
from .baskets import build_sector_baskets_2014_2024
from .config import (
    ALLOC_DIR,
    BOOT_MEAN_BLOCK,
    BOOT_N_REPS,
    EVAL_END_DATE,
    EVAL_START_DATE,
    EX_EPISODE_END,
    EX_EPISODE_START,
    FREQS,
    GAMMA_SENSITIVITY,
    HARD_CUTOFF_DATE,
    MAX_ALLOWED_DATE,
    PERM_N_REPS,
    PREREG_PATH,
    PRIMARY_FREQ,
    PRIMARY_GAMMA,
    PRIMARY_WINDOW,
    RANDOM_SEED,
    RESULTS_DIR,
    SG0_PATH,
    SW2021_START_DATE,
    WINDOWS,
    assert_strict_pre_2025,
    check_rss,
    log_attempt,
    sha256_file,
)
from .real_sleeve import (
    compute_proxy_and_hedge_diagnostics,
    load_and_build_c1_sleeves,
    run_descriptive_real_sleeve_track,
)


HEADLINE_ORDER: tuple[tuple[str, str], ...] = (
    ("BOOK_ALONE", "Book alone (sg0)"),
    ("1_N", "1/N"),
    ("INV_VOL", "Inverse-vol"),
    ("MINVAR_LW", "Min-variance LW"),
    ("MOM_MV", "Momentum-MV"),
    ("REV_MV", "Reversal-MV"),
    ("VOL_MATCHED", "Vol-matched book+cash"),
)


def load_sg0_series() -> pd.Series:
    """Load causal sg0 daily returns from Module T strictly < 2025-01-01."""
    df = (
        pl.scan_parquet(SG0_PATH)
        .filter((pl.col("date") < pl.lit(HARD_CUTOFF_DATE)) & pl.col("sg0_ret").is_not_null())
        .select("date", "sg0_ret")
        .sort("date")
        .collect()
    )
    assert_strict_pre_2025(df, "sg0_daily")
    pdf = df.to_pandas()
    pdf["date"] = pd.to_datetime(pdf["date"])
    return pdf.set_index("date")["sg0_ret"].astype(np.float64)


def _slice_masks(eval_dates: pd.DatetimeIndex) -> list[tuple[str, np.ndarray]]:
    masks: list[tuple[str, np.ndarray]] = [
        ("ALL_2015_2024", np.ones(len(eval_dates), dtype=bool)),
        (
            "EX_2024_09_11",
            ~((eval_dates >= pd.Timestamp(EX_EPISODE_START)) & (eval_dates <= pd.Timestamp(EX_EPISODE_END))),
        ),
    ]
    for yr in range(2015, 2025):
        masks.append((str(yr), (eval_dates.year == yr)))
    masks.append(("ERA_SW2014", eval_dates < pd.Timestamp(SW2021_START_DATE)))
    masks.append(("ERA_SW2021", eval_dates >= pd.Timestamp(SW2021_START_DATE)))
    return masks


def run_all() -> dict[str, Any]:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    disk_check()

    assert PREREG_PATH.exists(), f"PREREG.md must exist before computing results: {PREREG_PATH}"
    code_hashes = {
        p.name: sha256_file(p)
        for p in sorted(ALLOC_DIR.glob("*.py"))
    }
    prereg_sha = sha256_file(PREREG_PATH)

    log_attempt(
        {
            "status": "started",
            "job": "l7_alloc_v02_full",
            "prereg_sha256": prereg_sha,
            "code_sha256": code_hashes,
        }
    )

    # 1. Build causal monthly-rebalanced Top-10 SW-L1 sector baskets (2014–2024)
    print("\n=== STEP 1: Building causal monthly-rebalanced Top-10 SW-L1 sector baskets (2014–2024) ===", flush=True)
    sec_ret_wide, alloc_costs_df, basket_audit_df, basket_meta = build_sector_baskets_2014_2024(out_dir=RESULTS_DIR)
    print(
        f"[BASKETS DONE] {basket_meta['min_date']}..{basket_meta['max_date']} "
        f"({basket_meta['n_days']}d, {basket_meta['n_sw_sectors']} SW sectors + BIG6) | "
        f"median RT={basket_meta['median_basket_rt_bps']:.1f}bp | "
        f"alloc buy/sell={basket_meta['median_alloc_buy_bps']:.1f}/{basket_meta['median_alloc_sell_bps']:.1f}bp | "
        f"max_id_err={basket_meta['max_identity_err']:.2e}",
        flush=True,
    )
    check_rss("after_baskets")

    # 2. Load sg0 book and assemble Confirmatory Universe (book sg0 + disjoint SW-L1 sectors; NO BIG6!)
    sg0_series = load_sg0_series()
    sw_cols = sorted(c for c in sec_ret_wide.columns if c != "BIG6_BANKS")

    # Align dates strictly to sector basket calendar (2014-02-24 .. 2024-12-31)
    conf_df = sec_ret_wide[sw_cols].copy()
    conf_df.insert(0, "sg0", sg0_series.reindex(conf_df.index))
    assert conf_df.index.max() <= pd.Timestamp(MAX_ALLOWED_DATE)
    assert conf_df["sg0"].notna().all(), "Missing sg0 returns on sector basket dates"

    dates = conf_df.index
    assets = list(conf_df.columns)
    ret_mat = conf_df.to_numpy(dtype=np.float64)
    cost_map, active_map = build_cost_lookup(alloc_costs_df)

    # 3. Confirmatory Track 1: full surface W in {60, 120, 250} x {weekly, monthly}
    print("\n=== STEP 2: Running Confirmatory Track 1 Surface (2015–2024, book sg0 + SW-L1 sectors) ===", flush=True)
    surface_rows: list[dict[str, Any]] = []
    primary_arm_results: dict[str, dict[str, Any]] = {}
    primary_static_results: dict[str, dict[str, Any]] = {}

    eval_mask_full = dates >= pd.Timestamp(EVAL_START_DATE)
    eval_dates = dates[eval_mask_full]
    ex_mask_eval = ~((eval_dates >= pd.Timestamp(EX_EPISODE_START)) & (eval_dates <= pd.Timestamp(EX_EPISODE_END)))
    book_r_eval = conf_df.loc[eval_dates, "sg0"].to_numpy(dtype=np.float64)
    vol_book_full = float(np.std(book_r_eval, ddof=1) * np.sqrt(252.0))

    for w in WINDOWS:
        for freq in FREQS:
            cell_res: dict[str, dict[str, Any]] = {}
            for arm in FACTORIAL_ARMS:
                res = run_single_arm_backtest(
                    dates,
                    assets,
                    ret_mat,
                    book_name="sg0",
                    arm=arm,
                    window=w,
                    freq=freq,
                    eval_start=EVAL_START_DATE,
                    cost_map=cost_map,
                    active_map=active_map,
                    gamma=PRIMARY_GAMMA,
                )
                cell_res[arm.arm_id] = res

            mv_res = cell_res["MINVAR_LW"]
            vol_mv = float(np.std(mv_res["net_ret"], ddof=1) * np.sqrt(252.0))
            e_star = min(1.0, vol_mv / vol_book_full) if vol_book_full > 0 else 1.0
            vm_r = e_star * book_r_eval

            static_mv = run_static_avg_weight_control(
                dates, assets, ret_mat, mv_res,
                book_name="sg0", window=w, freq=freq, eval_start=EVAL_START_DATE,
                cost_map=cost_map, active_map=active_map,
            )

            # Save primary cell full trajectories
            if w == PRIMARY_WINDOW and freq == PRIMARY_FREQ:
                primary_arm_results = cell_res
                primary_static_results["MINVAR_LW"] = static_mv
                for aid in ("MOM_MV", "REV_MV", "INV_VOL"):
                    primary_static_results[aid] = run_static_avg_weight_control(
                        dates, assets, ret_mat, cell_res[aid],
                        book_name="sg0", window=w, freq=freq, eval_start=EVAL_START_DATE,
                        cost_map=cost_map, active_map=active_map,
                    )

            # Record ALL 2015-2024 and EX_2024_09_11 metrics for every arm + controls in this cell
            entries: list[tuple[str, str, str, str, np.ndarray, np.ndarray, np.ndarray, float]] = [
                ("BOOK_ALONE", "Book alone (sg0)", "book", "book", book_r_eval, np.zeros_like(book_r_eval), np.zeros_like(book_r_eval), 1.0),
                ("VOL_MATCHED", "Vol-matched book+cash", "cash_ctrl", "cash_ctrl", vm_r, np.zeros_like(vm_r), np.zeros_like(vm_r), e_star),
                ("STATIC_MINVAR", "Static(w_bar MinVar)", "static_ctrl", "none", static_mv["net_ret"], static_mv["turnover"], static_mv["cost"], float(np.mean(mv_res["weights"][:, 0]))),
            ]
            for arm in FACTORIAL_ARMS:
                r_obj = cell_res[arm.arm_id]
                entries.append(
                    (
                        arm.arm_id,
                        arm.label,
                        arm.cov_mode,
                        arm.mu_mode,
                        r_obj["net_ret"],
                        r_obj["turnover"],
                        r_obj["cost"],
                        float(np.mean(r_obj["weights"][:, 0])),
                    )
                )

            for aid, lbl, cm, mm, r_arr, to_arr, c_arr, mean_w_book in entries:
                for sl_name, msk in (
                    ("ALL_2015_2024", np.ones(len(eval_dates), dtype=bool)),
                    ("EX_2024_09_11", ex_mask_eval),
                    ("ERA_SW2014", eval_dates < pd.Timestamp(SW2021_START_DATE)),
                    ("ERA_SW2021", eval_dates >= pd.Timestamp(SW2021_START_DATE)),
                ):
                    m = compute_metrics(r_arr[msk], to_arr[msk], c_arr[msk])
                    surface_rows.append(
                        {
                            "window": w,
                            "freq": freq,
                            "is_primary": bool(w == PRIMARY_WINDOW and freq == PRIMARY_FREQ),
                            "slice": sl_name,
                            "arm_id": aid,
                            "label": lbl,
                            "cov_mode": cm,
                            "mu_mode": mm,
                            "mean_book_weight": mean_w_book,
                            "vol_match_e": e_star,
                            **m,
                        }
                    )

            sr_1n = compute_metrics(cell_res["1_N"]["net_ret"])["sharpe"]
            sr_iv = compute_metrics(cell_res["INV_VOL"]["net_ret"])["sharpe"]
            sr_mv = compute_metrics(cell_res["MINVAR_LW"]["net_ret"])["sharpe"]
            sr_mm = compute_metrics(cell_res["MOM_MV"]["net_ret"])["sharpe"]
            sr_rm = compute_metrics(cell_res["REV_MV"]["net_ret"])["sharpe"]
            print(
                f"[SURFACE] W={w:3d} {freq:7s} | SR: 1/N={sr_1n:.3f} IV={sr_iv:.3f} "
                f"MinVar={sr_mv:.3f} MomMV={sr_mm:.3f} RevMV={sr_rm:.3f} | "
                f"P1={sr_mv - sr_1n:+.3f} P2={sr_mm - sr_mv:+.3f}",
                flush=True,
            )

    surface_df = pd.DataFrame(surface_rows)
    surface_df.to_csv(RESULTS_DIR / "surface_results.csv", index=False)

    # 4. Headline Primary Cell Table (ALL 2015-2024, EX_2024_09_11, 2015..2024, SW2014, SW2021)
    mv_prim = primary_arm_results["MINVAR_LW"]
    vol_mv_prim = float(np.std(mv_prim["net_ret"], ddof=1) * np.sqrt(252.0))
    e_star_prim = min(1.0, vol_mv_prim / vol_book_full) if vol_book_full > 0 else 1.0
    vm_prim_r = e_star_prim * book_r_eval

    headline_series: dict[str, tuple[str, np.ndarray, np.ndarray, np.ndarray]] = {
        "BOOK_ALONE": ("Book alone (sg0)", book_r_eval, np.zeros_like(book_r_eval), np.zeros_like(book_r_eval)),
        "1_N": ("1/N", primary_arm_results["1_N"]["net_ret"], primary_arm_results["1_N"]["turnover"], primary_arm_results["1_N"]["cost"]),
        "INV_VOL": ("Inverse-vol", primary_arm_results["INV_VOL"]["net_ret"], primary_arm_results["INV_VOL"]["turnover"], primary_arm_results["INV_VOL"]["cost"]),
        "MINVAR_LW": ("Min-variance LW", mv_prim["net_ret"], mv_prim["turnover"], mv_prim["cost"]),
        "MOM_MV": ("Momentum-MV", primary_arm_results["MOM_MV"]["net_ret"], primary_arm_results["MOM_MV"]["turnover"], primary_arm_results["MOM_MV"]["cost"]),
        "REV_MV": ("Reversal-MV", primary_arm_results["REV_MV"]["net_ret"], primary_arm_results["REV_MV"]["turnover"], primary_arm_results["REV_MV"]["cost"]),
        "VOL_MATCHED": ("Vol-matched book+cash", vm_prim_r, np.zeros_like(vm_prim_r), np.zeros_like(vm_prim_r)),
    }

    headline_rows: list[dict[str, Any]] = []
    for sl_name, msk in _slice_masks(eval_dates):
        for aid, _ in HEADLINE_ORDER:
            lbl, r_arr, to_arr, c_arr = headline_series[aid]
            m = compute_metrics(r_arr[msk], to_arr[msk], c_arr[msk])
            headline_rows.append({"slice": sl_name, "arm_id": aid, "label": lbl, **m})
    headline_df = pd.DataFrame(headline_rows)
    headline_df.to_csv(RESULTS_DIR / "headline_returns_primary.csv", index=False)

    # Save primary daily returns and MinVar weights for plotting
    prim_daily_df = pd.DataFrame({"date": eval_dates})
    for aid, (_, r_arr, _, _) in headline_series.items():
        prim_daily_df[aid] = r_arr
    prim_daily_df["STATIC_MINVAR"] = primary_static_results["MINVAR_LW"]["net_ret"]
    prim_daily_df.to_parquet(RESULTS_DIR / "primary_daily_returns.parquet", index=False, compression="zstd")

    prim_w_df = pd.DataFrame(mv_prim["weights"], index=eval_dates, columns=assets).reset_index().rename(columns={"index": "date"})
    prim_w_df.to_parquet(RESULTS_DIR / "primary_minvar_weights.parquet", index=False, compression="zstd")

    # 5. Primary P1/P2 Stationary Bootstrap (mean block 20, B=10,000) & Holm (m=2) + Factorial Contrasts
    print("\n=== STEP 3: Primary P1/P2 Bootstrap (B=10,000, Holm m=2) & Shuffled-mu Null (B=500) ===", flush=True)
    p1_test = bootstrap_sharpe_contrast(
        mv_prim["net_ret"], primary_arm_results["1_N"]["net_ret"],
        mean_block=BOOT_MEAN_BLOCK, n_boot=BOOT_N_REPS, seed=RANDOM_SEED,
    )
    p2_test = bootstrap_sharpe_contrast(
        primary_arm_results["MOM_MV"]["net_ret"], mv_prim["net_ret"],
        mean_block=BOOT_MEAN_BLOCK, n_boot=BOOT_N_REPS, seed=RANDOM_SEED + 1,
    )
    p_holm = holm_bonferroni([p1_test["p_two_sided"], p2_test["p_two_sided"]])
    p1_test["p_holm_m2"] = p_holm[0]
    p2_test["p_holm_m2"] = p_holm[1]

    # Also compute ex-2024-09..11 bootstrap for P1 and P2
    p1_ex = bootstrap_sharpe_contrast(
        mv_prim["net_ret"][ex_mask_eval], primary_arm_results["1_N"]["net_ret"][ex_mask_eval],
        mean_block=BOOT_MEAN_BLOCK, n_boot=BOOT_N_REPS, seed=RANDOM_SEED + 10,
    )
    p2_ex = bootstrap_sharpe_contrast(
        primary_arm_results["MOM_MV"]["net_ret"][ex_mask_eval], mv_prim["net_ret"][ex_mask_eval],
        mean_block=BOOT_MEAN_BLOCK, n_boot=BOOT_N_REPS, seed=RANDOM_SEED + 11,
    )

    # Secondary factorial & benchmark contrasts (explicitly labeled secondary)
    sec_contrasts = {
        "hedge_vs_ivol": bootstrap_sharpe_contrast(
            mv_prim["net_ret"], primary_arm_results["INV_VOL"]["net_ret"],
            mean_block=BOOT_MEAN_BLOCK, n_boot=BOOT_N_REPS, seed=RANDOM_SEED + 20,
        ),
        "hedge_vs_diag_mv": bootstrap_sharpe_contrast(
            mv_prim["net_ret"], primary_arm_results["DIAG_MV"]["net_ret"],
            mean_block=BOOT_MEAN_BLOCK, n_boot=BOOT_N_REPS, seed=RANDOM_SEED + 21,
        ),
        "minvar_vs_static_wbar": bootstrap_sharpe_contrast(
            mv_prim["net_ret"], primary_static_results["MINVAR_LW"]["net_ret"],
            mean_block=BOOT_MEAN_BLOCK, n_boot=BOOT_N_REPS, seed=RANDOM_SEED + 22,
        ),
        "minvar_vs_vol_matched_book": bootstrap_sharpe_contrast(
            mv_prim["net_ret"], vm_prim_r,
            mean_block=BOOT_MEAN_BLOCK, n_boot=BOOT_N_REPS, seed=RANDOM_SEED + 23,
        ),
        "rev_mv_vs_minvar": bootstrap_sharpe_contrast(
            primary_arm_results["REV_MV"]["net_ret"], mv_prim["net_ret"],
            mean_block=BOOT_MEAN_BLOCK, n_boot=BOOT_N_REPS, seed=RANDOM_SEED + 24,
        ),
        "mom_diag_vs_diag_mv": bootstrap_sharpe_contrast(
            primary_arm_results["MOM_DIAG"]["net_ret"], primary_arm_results["DIAG_MV"]["net_ret"],
            mean_block=BOOT_MEAN_BLOCK, n_boot=BOOT_N_REPS, seed=RANDOM_SEED + 25,
        ),
        "rev_diag_vs_diag_mv": bootstrap_sharpe_contrast(
            primary_arm_results["REV_DIAG"]["net_ret"], primary_arm_results["DIAG_MV"]["net_ret"],
            mean_block=BOOT_MEAN_BLOCK, n_boot=BOOT_N_REPS, seed=RANDOM_SEED + 26,
        ),
        "mom_ew_vs_1n": bootstrap_sharpe_contrast(
            primary_arm_results["MOM_EW"]["net_ret"], primary_arm_results["1_N"]["net_ret"],
            mean_block=BOOT_MEAN_BLOCK, n_boot=BOOT_N_REPS, seed=RANDOM_SEED + 27,
        ),
        "rev_ew_vs_1n": bootstrap_sharpe_contrast(
            primary_arm_results["REV_EW"]["net_ret"], primary_arm_results["1_N"]["net_ret"],
            mean_block=BOOT_MEAN_BLOCK, n_boot=BOOT_N_REPS, seed=RANDOM_SEED + 28,
        ),
    }

    print(
        f"[PRIMARY P1] MinVar-LW - 1/N: dSR={p1_test['delta_sharpe']:+.4f} "
        f"(boot SE={p1_test['boot_se']:.4f}, p_raw={p1_test['p_two_sided']:.4f}, "
        f"p_Holm={p1_test['p_holm_m2']:.4f}, vol_ratio={p1_test['vol_ratio_a_over_b']:.3f})",
        flush=True,
    )
    print(
        f"[PRIMARY P2] Mom-MV - MinVar-LW: dSR={p2_test['delta_sharpe']:+.4f} "
        f"(boot SE={p2_test['boot_se']:.4f}, p_raw={p2_test['p_two_sided']:.4f}, "
        f"p_Holm={p2_test['p_holm_m2']:.4f})",
        flush=True,
    )
    print(
        f"[HEDGE VALUE] MinVar-LW - Inv-Vol: dSR={sec_contrasts['hedge_vs_ivol']['delta_sharpe']:+.4f} "
        f"(p={sec_contrasts['hedge_vs_ivol']['p_two_sided']:.4f}, vol_ratio={sec_contrasts['hedge_vs_ivol']['vol_ratio_a_over_b']:.3f}) | "
        f"vs Static(w_bar): dSR={sec_contrasts['minvar_vs_static_wbar']['delta_sharpe']:+.4f} "
        f"(p={sec_contrasts['minvar_vs_static_wbar']['p_two_sided']:.4f})",
        flush=True,
    )

    # 6. B=500 Shuffled-mu Permutation Null for Momentum-MV and Reversal-MV (primary cell)
    t_perm = time.perf_counter()
    perm_mom = run_shuffled_mu_permutation_null(
        dates, assets, ret_mat,
        book_name="sg0", cov_mode="full", mu_mode="mom",
        window=PRIMARY_WINDOW, freq=PRIMARY_FREQ, eval_start=EVAL_START_DATE,
        cost_map=cost_map, active_map=active_map, gamma=PRIMARY_GAMMA,
        n_perm=PERM_N_REPS, seed=RANDOM_SEED + 100,
    )
    perm_rev = run_shuffled_mu_permutation_null(
        dates, assets, ret_mat,
        book_name="sg0", cov_mode="full", mu_mode="rev",
        window=PRIMARY_WINDOW, freq=PRIMARY_FREQ, eval_start=EVAL_START_DATE,
        cost_map=cost_map, active_map=active_map, gamma=PRIMARY_GAMMA,
        n_perm=PERM_N_REPS, seed=RANDOM_SEED + 200,
    )
    obs_mom_sr = compute_metrics(primary_arm_results["MOM_MV"]["net_ret"])["sharpe"]
    obs_rev_sr = compute_metrics(primary_arm_results["REV_MV"]["net_ret"])["sharpe"]
    obs_mv_sr = compute_metrics(mv_prim["net_ret"])["sharpe"]

    perm_summary = {
        "n_perm": PERM_N_REPS,
        "elapsed_s": round(time.perf_counter() - t_perm, 2),
        "mom_mv": {
            "obs_sharpe": float(obs_mom_sr),
            "obs_delta_vs_minvar": float(obs_mom_sr - obs_mv_sr),
            "null_mean_sharpe": float(np.mean(perm_mom["perm_sharpes"])),
            "null_std_sharpe": float(np.std(perm_mom["perm_sharpes"], ddof=1)),
            "null_p05": float(np.quantile(perm_mom["perm_sharpes"], 0.05)),
            "null_p50": float(np.quantile(perm_mom["perm_sharpes"], 0.50)),
            "null_p95": float(np.quantile(perm_mom["perm_sharpes"], 0.95)),
            "null_mean_ann_to": float(np.mean(perm_mom["perm_ann_to"])),
            "obs_ann_to": float(compute_metrics(primary_arm_results["MOM_MV"]["net_ret"], primary_arm_results["MOM_MV"]["turnover"])["avg_ann_turnover"]),
            "p_perm_one_sided_gt": float((1 + np.sum(perm_mom["perm_sharpes"] >= obs_mom_sr)) / (PERM_N_REPS + 1)),
            "p_perm_two_sided": float((1 + np.sum(np.abs(perm_mom["perm_sharpes"] - np.mean(perm_mom["perm_sharpes"])) >= abs(obs_mom_sr - np.mean(perm_mom["perm_sharpes"])))) / (PERM_N_REPS + 1)),
        },
        "rev_mv": {
            "obs_sharpe": float(obs_rev_sr),
            "obs_delta_vs_minvar": float(obs_rev_sr - obs_mv_sr),
            "null_mean_sharpe": float(np.mean(perm_rev["perm_sharpes"])),
            "null_std_sharpe": float(np.std(perm_rev["perm_sharpes"], ddof=1)),
            "null_p05": float(np.quantile(perm_rev["perm_sharpes"], 0.05)),
            "null_p50": float(np.quantile(perm_rev["perm_sharpes"], 0.50)),
            "null_p95": float(np.quantile(perm_rev["perm_sharpes"], 0.95)),
            "null_mean_ann_to": float(np.mean(perm_rev["perm_ann_to"])),
            "obs_ann_to": float(compute_metrics(primary_arm_results["REV_MV"]["net_ret"], primary_arm_results["REV_MV"]["turnover"])["avg_ann_turnover"]),
            "p_perm_one_sided_gt": float((1 + np.sum(perm_rev["perm_sharpes"] >= obs_rev_sr)) / (PERM_N_REPS + 1)),
            "p_perm_two_sided": float((1 + np.sum(np.abs(perm_rev["perm_sharpes"] - np.mean(perm_rev["perm_sharpes"])) >= abs(obs_rev_sr - np.mean(perm_rev["perm_sharpes"])))) / (PERM_N_REPS + 1)),
        },
    }
    np.savez_compressed(
        RESULTS_DIR / "perm_null.npz",
        mom_sharpes=perm_mom["perm_sharpes"],
        mom_sharpes_ex=perm_mom["perm_sharpes_ex"],
        mom_ann_to=perm_mom["perm_ann_to"],
        rev_sharpes=perm_rev["perm_sharpes"],
        rev_sharpes_ex=perm_rev["perm_sharpes_ex"],
        rev_ann_to=perm_rev["perm_ann_to"],
    )
    print(
        f"[PERM NULL B={PERM_N_REPS} in {perm_summary['elapsed_s']:.1f}s] "
        f"Mom-MV obs={obs_mom_sr:.3f} vs null={perm_summary['mom_mv']['null_mean_sharpe']:.3f} (p_gt={perm_summary['mom_mv']['p_perm_one_sided_gt']:.4f}) | "
        f"Rev-MV obs={obs_rev_sr:.3f} vs null={perm_summary['rev_mv']['null_mean_sharpe']:.3f} (p_gt={perm_summary['rev_mv']['p_perm_one_sided_gt']:.4f})",
        flush=True,
    )

    # 7. Gamma sensitivity (2, 5, 10) & Descriptive post-hoc BIG6 sensitivity on 2015-2024 (W=120, monthly)
    gamma_rows: list[dict[str, Any]] = []
    for g in GAMMA_SENSITIVITY:
        for arm in [a for a in FACTORIAL_ARMS if a.arm_id in ("MINVAR_LW", "MOM_MV", "REV_MV")]:
            r_g = run_single_arm_backtest(
                dates, assets, ret_mat,
                book_name="sg0", arm=arm, window=PRIMARY_WINDOW, freq=PRIMARY_FREQ,
                eval_start=EVAL_START_DATE, cost_map=cost_map, active_map=active_map, gamma=g,
            )
            m_all = compute_metrics(r_g["net_ret"], r_g["turnover"], r_g["cost"])
            m_ex = compute_metrics(r_g["net_ret"][ex_mask_eval], r_g["turnover"][ex_mask_eval], r_g["cost"][ex_mask_eval])
            gamma_rows.append({"gamma": g, "arm_id": arm.arm_id, "label": arm.label, "slice": "ALL_2015_2024", **m_all})
            gamma_rows.append({"gamma": g, "arm_id": arm.arm_id, "label": arm.label, "slice": "EX_2024_09_11", **m_ex})
    gamma_df = pd.DataFrame(gamma_rows)
    gamma_df.to_csv(RESULTS_DIR / "gamma_sensitivity.csv", index=False)

    # Descriptive post-hoc BIG6 sensitivity on 2015-2024 (explicitly excluded from primary verdict)
    big6_conf_df = sec_ret_wide[sw_cols + ["BIG6_BANKS"]].copy()
    big6_conf_df.insert(0, "sg0", sg0_series.reindex(big6_conf_df.index))
    b6_assets = list(big6_conf_df.columns)
    b6_mat = big6_conf_df.to_numpy(dtype=np.float64)
    b6_mv = run_single_arm_backtest(
        big6_conf_df.index, b6_assets, b6_mat,
        book_name="sg0", arm=[a for a in FACTORIAL_ARMS if a.arm_id == "MINVAR_LW"][0],
        window=PRIMARY_WINDOW, freq=PRIMARY_FREQ, eval_start=EVAL_START_DATE,
        cost_map=cost_map, active_map=active_map, gamma=PRIMARY_GAMMA,
    )
    b6_w = b6_mv["weights"][:, -1]
    big6_2015_2024_diag = {
        "note": "DESCRIPTIVE ONLY — BIG6_BANKS is post-hoc selected after observing 2022-2024 (excluded from primary).",
        "all_2015_2024": compute_metrics(b6_mv["net_ret"], b6_mv["turnover"], b6_mv["cost"]),
        "pre_2022": compute_metrics(b6_mv["net_ret"][eval_dates < pd.Timestamp("2022-01-01")]),
        "post_2022": compute_metrics(b6_mv["net_ret"][eval_dates >= pd.Timestamp("2022-01-01")]),
        "mean_big6_weight_all": float(np.mean(b6_w)),
        "mean_big6_weight_pre2022": float(np.mean(b6_w[eval_dates < pd.Timestamp("2022-01-01")])),
        "mean_big6_weight_2022_2024": float(np.mean(b6_w[eval_dates >= pd.Timestamp("2022-01-01")])),
        "max_big6_weight": float(np.max(b6_w)),
    }

    # 8. Surface consistency & Pre-Registered Verdict (PREREG.md §4)
    s_all = surface_df[surface_df["slice"] == "ALL_2015_2024"]
    p1_pos_cells = 0
    p2_pos_cells = 0
    hedge_pos_cells = 0
    rev_pos_cells = 0
    for w in WINDOWS:
        for freq in FREQS:
            sub = s_all[(s_all["window"] == w) & (s_all["freq"] == freq)].set_index("arm_id")
            if sub.loc["MINVAR_LW", "sharpe"] > sub.loc["1_N", "sharpe"]:
                p1_pos_cells += 1
            if sub.loc["MINVAR_LW", "sharpe"] > sub.loc["INV_VOL", "sharpe"]:
                hedge_pos_cells += 1
            if sub.loc["MOM_MV", "sharpe"] > sub.loc["MINVAR_LW", "sharpe"]:
                p2_pos_cells += 1
            if sub.loc["REV_MV", "sharpe"] > sub.loc["MINVAR_LW", "sharpe"]:
                rev_pos_cells += 1

    p1_pass = bool(
        (p1_test["delta_sharpe"] > 0.0)
        and (p1_test["p_holm_m2"] < 0.05)
        and (p1_pos_cells >= 4)
        and (p1_ex["delta_sharpe"] > 0.0)
    )
    p2_pass = bool(
        (p2_test["delta_sharpe"] > 0.0)
        and (p2_test["p_holm_m2"] < 0.05)
        and (perm_summary["mom_mv"]["p_perm_one_sided_gt"] < 0.05)
        and (p2_pos_cells >= 4)
        and (p2_ex["delta_sharpe"] > 0.0)
    )

    verdict = {
        "p1_minvar_vs_1n_pass": p1_pass,
        "p2_mom_mv_vs_minvar_pass": p2_pass,
        "p1_surface_pos_cells": f"{p1_pos_cells}/6",
        "hedge_vs_ivol_surface_pos_cells": f"{hedge_pos_cells}/6",
        "p2_surface_pos_cells": f"{p2_pos_cells}/6",
        "rev_surface_pos_cells": f"{rev_pos_cells}/6",
        "p1_verdict": "PASS" if p1_pass else "FAIL (NULL)",
        "p2_verdict": "PASS" if p2_pass else "FAIL (NULL)",
    }
    print(f"\n[VERDICT] P1={verdict['p1_verdict']} ({verdict['p1_surface_pos_cells']} cells) | P2={verdict['p2_verdict']} ({verdict['p2_surface_pos_cells']} cells)", flush=True)

    # 9. Descriptive 2022–2024 Real-Sleeve Track (`C1_POS`: V4, V0, V4_exBSE, V0_exBSE)
    print("\n=== STEP 4: Running Descriptive 2022–2024 Real-Sleeve Track (V4, V0, ex-BSE) ===", flush=True)
    sleeves_wide, sleeve_meta = load_and_build_c1_sleeves(out_dir=RESULTS_DIR)
    proxy_df, sector_diag_df = compute_proxy_and_hedge_diagnostics(sleeves_wide, sg0_series, sec_ret_wide)
    real_alloc_df, real_big6_df = run_descriptive_real_sleeve_track(sleeves_wide, sec_ret_wide, alloc_costs_df)

    proxy_df.to_csv(RESULTS_DIR / "real_sleeve_proxy.csv", index=False)
    sector_diag_df.to_csv(RESULTS_DIR / "real_sleeve_sectors.csv", index=False)
    real_alloc_df.to_csv(RESULTS_DIR / "real_sleeve_alloc.csv", index=False)
    real_big6_df.to_csv(RESULTS_DIR / "real_sleeve_big6.csv", index=False)

    peak_rss = check_rss("final")
    elapsed = time.perf_counter() - t0

    summary = {
        "prereg_sha256": prereg_sha,
        "code_sha256": code_hashes,
        "max_date_read": MAX_ALLOWED_DATE.isoformat(),
        "eval_window": f"{EVAL_START_DATE.isoformat()}..{EVAL_END_DATE.isoformat()}",
        "eval_days": int(len(eval_dates)),
        "primary_cell": {
            "window": PRIMARY_WINDOW,
            "freq": PRIMARY_FREQ,
            "gamma": PRIMARY_GAMMA,
            "prior_ic_monthly": 0.05,
            "vol_match_e_star": e_star_prim,
            "mean_lw_shrinkage": mv_prim["mean_lw_shrinkage"],
        },
        "basket_meta": basket_meta,
        "primary_tests": {
            "P1_minvar_vs_1n": p1_test,
            "P2_mom_mv_vs_minvar": p2_test,
            "P1_ex_2024_09_11": p1_ex,
            "P2_ex_2024_09_11": p2_ex,
        },
        "secondary_contrasts": sec_contrasts,
        "permutation_null": perm_summary,
        "big6_2015_2024_descriptive": big6_2015_2024_diag,
        "real_sleeve_meta": sleeve_meta,
        "verdict": verdict,
        "elapsed_seconds": round(elapsed, 2),
        "peak_rss_gib": round(peak_rss, 3),
    }
    (RESULTS_DIR / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    log_attempt(
        {
            "status": "completed",
            "job": "l7_alloc_v02_full",
            "prereg_sha256": prereg_sha,
            "code_sha256": code_hashes,
            "seconds": round(elapsed, 2),
            "peak_rss_gib": round(peak_rss, 3),
            "p1_delta_sharpe": p1_test["delta_sharpe"],
            "p1_p_raw": p1_test["p_two_sided"],
            "p1_p_holm": p1_test["p_holm_m2"],
            "p2_delta_sharpe": p2_test["delta_sharpe"],
            "p2_p_raw": p2_test["p_two_sided"],
            "p2_p_holm": p2_test["p_holm_m2"],
            "p2_perm_p_gt": perm_summary["mom_mv"]["p_perm_one_sided_gt"],
            "rev_perm_p_gt": perm_summary["rev_mv"]["p_perm_one_sided_gt"],
            "hedge_vs_ivol_delta_sharpe": sec_contrasts["hedge_vs_ivol"]["delta_sharpe"],
            "verdict": verdict,
        }
    )
    disk_check()
    gc.collect()
    print(f"\n[L7 ALLOC DONE] elapsed={elapsed:.1f}s | peak_rss={peak_rss:.2f} GiB", flush=True)
    return summary


if __name__ == "__main__":
    run_all()
