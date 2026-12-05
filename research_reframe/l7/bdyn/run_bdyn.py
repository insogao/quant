"""L7 S4 (E026 / I030): Module B with dynamic holding count M_t driven by causal market-panic states.

Strictly follows `D:\\quant\\research_reframe\\l7\\bdyn\\PREREG.md`:
- Reuses `common.ledger.run_loser_exit_ledger` with B primary settings (q=30%, h=5, 1M RMB).
- 4 causal panic indicators (I1..I4) x 2 directions (concentrate, diversify) x 2 modes (mode_a, mode_b) = 16 cells.
- Primary cell (frozen; Nagel 2012 RFS): I1 x concentrate x mode_a.
- Tests on ex-2024-09..11:
  1. Paired stationary bootstrap (mean_block=20, B=10,000) vs Const(M=100) and vs Const(M=M_bar),
     reporting both arithmetic bp/d and daily log-growth.
  2. Mode (b) additionally vs matched constant-exposure Const(e_bar) = e_bar * r_{B(M=200)}.
  3. Random-state circular-shift null (shift >= 60 days, B=1,000 draws + exact 601-shift enumeration).
  4. Studentized Romano-Wolf across all 16 cells (arith bp/d, daily log-growth, and Sharpe).
- Descriptive / candidate-only (2022-2024 is exhausted).
"""
from __future__ import annotations

from research_reframe.common.config import apply_cpu_env_defaults

apply_cpu_env_defaults(polars_threads=10)

import argparse
import datetime as dt
import gc
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from research_reframe.common.config import (
    EX_EPISODE_END,
    EX_EPISODE_START,
    MAX_ALLOWED_DATE,
    MKL_NUM_THREADS,
    OPENBLAS_NUM_THREADS,
    POOL_WORKERS,
    REFRAME_ROOT,
    WORKER_POLARS_THREADS,
    assert_max_date_le_2024,
    recommended_pool_workers,
    sha256_file,
)
from research_reframe.common.data import (
    is_bse_expr,
    load_explicit_predictions,
    load_truncated_panel,
    trim_panel_to_work_window,
)
from research_reframe.common.ledger import (
    LoserExitPolicy,
    prepare_market,
    run_loser_exit_ledger,
)
from research_reframe.common.logging import append_experiment_csv, log_attempt
from research_reframe.common.report import (
    TRADING_DAYS_PER_YEAR_CN,
    format_three_lens_returns_table,
    geometric_summary,
    summarize_three_lens_returns,
)
from research_reframe.common.resources import check_memory_headroom, tree_rss_gib
from research_reframe.common.stats import (
    paired_stationary_bootstrap_mean_diff,
    romano_wolf_studentized_mean_diff,
    romano_wolf_studentized_sharpe_diff,
    stationary_bootstrap_sharpe_diff,
)
from research_reframe.l7.B.run_b import precompute_signals_map
from research_reframe.l7.bdyn.indicators import (
    DIRECTIONS,
    INDICATOR_LABELS,
    INDICATORS,
    MODES,
    circular_shift_m_map,
    compute_panic_indicators,
    map_state_to_m,
)

BDYN_DIR = REFRAME_ROOT / "l7" / "bdyn"
RESULTS_DIR = BDYN_DIR / "results"
PREREG_PATH = BDYN_DIR / "PREREG.md"
REPORT_PATH = BDYN_DIR / "REPORT.md"

PRIMARY_CELL_ID = "I1_concentrate_mode_a"
PRIMARY_MODE_B_ID = "I1_concentrate_mode_b"
PRIMARY_Q = 0.30
PRIMARY_H = 5
PRIMARY_CAP = 1e6
CASH_SCALED_DENOM = 200
MIN_CIRC_SHIFT = 60
N_CIRC_MC_REPS = 1_000
N_BOOT = 10_000
MEAN_BLOCK = 20.0
SEED_BOOT = 2026120461
SEED_RW = 2026120471
SEED_CIRC = 2026120481


# ---------------------------------------------------------------------------
# ProcessPool workers (capped at <= 8 workers, 1 thread per worker)
# ---------------------------------------------------------------------------

_W_CTX: dict[str, Any] = {}


def _w_init(payload: dict[str, Any]) -> None:
    os.environ["POLARS_MAX_THREADS"] = str(WORKER_POLARS_THREADS)
    os.environ["OPENBLAS_NUM_THREADS"] = str(OPENBLAS_NUM_THREADS)
    os.environ["MKL_NUM_THREADS"] = str(MKL_NUM_THREADS)
    _W_CTX.clear()
    _W_CTX.update(payload)


def _w_run_ledger_task(task: dict[str, Any]) -> dict[str, Any]:
    sig_key = "signals_exbse" if task.get("ex_bse", False) else "signals_full"
    pol = LoserExitPolicy(
        m=int(task.get("m", 100)),
        h=PRIMARY_H,
        exit_mode="percentile",
        exit_q=PRIMARY_Q,
        capital=PRIMARY_CAP,
        sizing_mode="equal_weight",
        sizing_denom=task.get("sizing_denom", None),
        backfill_past_m=True,
        costfree=False,
    )
    d, _, st = run_loser_exit_ledger(
        None,
        None,
        pol,
        prepared=_W_CTX["prepared"],
        precomputed_signals=_W_CTX[sig_key],
        record=False,
        max_allowed_date=MAX_ALLOWED_DATE,
        m_by_date=task.get("m_by_date", None),
    )
    return {
        "key": task["key"],
        "ex_bse": bool(task.get("ex_bse", False)),
        "dates": d["date"].to_numpy(),
        "return_": d["return_"].to_numpy(dtype=np.float64),
        "nav": d["nav"].to_numpy(dtype=np.float64),
        "turnover_notional": d["turnover_notional"].to_numpy(dtype=np.float64),
        "cash_frac": d["cash_frac"].to_numpy(dtype=np.float64),
        "positions": d["positions"].to_numpy(dtype=np.int32),
        "target_m": d["target_m"].to_numpy(dtype=np.int32),
        "stats": {
            "mean_positions": float(st["mean_positions"]),
            "mean_cash_frac": float(st["mean_cash_frac"]),
            "annual_turnover": float(st["annual_turnover"]),
            "weighted_rt_bps": float(st["weighted_rt_bps"]),
            "max_cash_identity_error": float(st["max_cash_identity_error"]),
            "blocked_buy": int(st["blocked_buy"]),
            "blocked_sell": int(st["blocked_sell"]),
        },
    }


def _w_run_circ_shift(args: tuple[int, dict[pd.Timestamp, int], int | None, np.ndarray]) -> dict[str, Any]:
    shift, m_base, sizing_denom, ex_ep_mask = args
    m_sh = circular_shift_m_map(m_base, shift)
    pol = LoserExitPolicy(
        m=100,
        h=PRIMARY_H,
        exit_mode="percentile",
        exit_q=PRIMARY_Q,
        capital=PRIMARY_CAP,
        sizing_mode="equal_weight",
        sizing_denom=sizing_denom,
        backfill_past_m=True,
        costfree=False,
    )
    d, _, st = run_loser_exit_ledger(
        None,
        None,
        pol,
        prepared=_W_CTX["prepared"],
        precomputed_signals=_W_CTX["signals_full"],
        record=False,
        max_allowed_date=MAX_ALLOWED_DATE,
        m_by_date=m_sh,
    )
    r = d["return_"].to_numpy(dtype=np.float64)
    g = np.log1p(np.maximum(r, -0.999999))
    r_ex = r[ex_ep_mask]
    g_ex = g[ex_ep_mask]
    return {
        "shift": int(shift),
        "ex_arith_bp": float(np.mean(r_ex) * 1e4),
        "ex_logg_bp": float(np.mean(g_ex) * 1e4),
        "ex_logg_ann": float(np.mean(g_ex) * TRADING_DAYS_PER_YEAR_CN),
        "full_arith_bp": float(np.mean(r) * 1e4),
        "full_logg_ann": float(np.mean(g) * TRADING_DAYS_PER_YEAR_CN),
        "mean_exposure": float(1.0 - st["mean_cash_frac"]),
        "annual_turnover": float(st["annual_turnover"]),
    }


def _to_daily_df(res: dict[str, Any]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": pd.to_datetime(res["dates"]),
            "return_": res["return_"],
            "nav": res["nav"],
            "turnover_notional": res["turnover_notional"],
            "cash_frac": res["cash_frac"],
            "positions": res["positions"],
            "target_m": res["target_m"],
        }
    )


def _eval_circular_shift_null(
    ex: ProcessPoolExecutor,
    m_base: dict[pd.Timestamp, int],
    sizing_denom: int | None,
    obs_r: np.ndarray,
    ex_ep_mask: np.ndarray,
    *,
    seed: int,
    label: str,
) -> dict[str, Any]:
    """Run ALL unique circular shifts `s in [MIN_CIRC_SHIFT, T - MIN_CIRC_SHIFT]` and evaluate both
    exact enumeration p-values and B=1,000 random-draw Monte Carlo p-values."""
    n_days = len(m_base)
    shifts = list(range(MIN_CIRC_SHIFT, n_days - MIN_CIRC_SHIFT + 1))
    assert len(shifts) >= 500, f"Expected >= 500 unique shifts, got {len(shifts)}"
    t_s = time.perf_counter()
    tasks = [(s, m_base, sizing_denom, ex_ep_mask) for s in shifts]
    outs = list(ex.map(_w_run_circ_shift, tasks))
    elapsed_s = time.perf_counter() - t_s

    ex_arith_arr = np.array([o["ex_arith_bp"] for o in outs], dtype=np.float64)
    ex_logg_arr = np.array([o["ex_logg_bp"] for o in outs], dtype=np.float64)
    full_arith_arr = np.array([o["full_arith_bp"] for o in outs], dtype=np.float64)
    full_logg_arr = np.array([o["full_logg_ann"] for o in outs], dtype=np.float64)

    obs_g = np.log1p(np.maximum(obs_r, -0.999999))
    obs_ex_arith = float(np.mean(obs_r[ex_ep_mask]) * 1e4)
    obs_ex_logg = float(np.mean(obs_g[ex_ep_mask]) * 1e4)
    obs_full_arith = float(np.mean(obs_r) * 1e4)
    obs_full_logg_ann = float(np.mean(obs_g) * TRADING_DAYS_PER_YEAR_CN)

    # Exact enumeration over all 601 distinct shifts >= 60 days
    n_u = len(shifts)
    p_exact_ex_arith = float((1 + np.sum(ex_arith_arr >= obs_ex_arith)) / (n_u + 1))
    p_exact_ex_logg = float((1 + np.sum(ex_logg_arr >= obs_ex_logg)) / (n_u + 1))
    p_exact_full_arith = float((1 + np.sum(full_arith_arr >= obs_full_arith)) / (n_u + 1))

    # B=1,000 random draws from [60, T-60] (meeting >= 1,000 replicates spec)
    rng = np.random.default_rng(seed)
    draw_idx = rng.integers(0, n_u, size=N_CIRC_MC_REPS)
    mc_ex_arith = ex_arith_arr[draw_idx]
    mc_ex_logg = ex_logg_arr[draw_idx]
    p_mc_ex_arith = float((1 + np.sum(mc_ex_arith >= obs_ex_arith)) / (N_CIRC_MC_REPS + 1))
    p_mc_ex_logg = float((1 + np.sum(mc_ex_logg >= obs_ex_logg)) / (N_CIRC_MC_REPS + 1))

    print(
        f"  [CircNull {label}] {n_u} exact shifts (B_mc={N_CIRC_MC_REPS}) in {elapsed_s:.1f}s: "
        f"ex_arith obs={obs_ex_arith:+.2f} vs null_med={np.median(ex_arith_arr):+.2f} "
        f"(p_exact={p_exact_ex_arith:.4f}, p_mc1000={p_mc_ex_arith:.4f}); "
        f"ex_logg obs={obs_ex_logg:+.2f} vs null_med={np.median(ex_logg_arr):+.2f} "
        f"(p_exact={p_exact_ex_logg:.4f}, p_mc1000={p_mc_ex_logg:.4f})",
        flush=True,
    )
    return {
        "label": label,
        "min_shift_days": MIN_CIRC_SHIFT,
        "n_unique_shifts": n_u,
        "n_mc_reps": N_CIRC_MC_REPS,
        "elapsed_seconds": elapsed_s,
        "obs_ex_arith_bp": obs_ex_arith,
        "null_ex_arith_mean_bp": float(np.mean(ex_arith_arr)),
        "null_ex_arith_median_bp": float(np.median(ex_arith_arr)),
        "null_ex_arith_p95_bp": float(np.quantile(ex_arith_arr, 0.95)),
        "p_exact_ex_arith": p_exact_ex_arith,
        "p_mc1000_ex_arith": p_mc_ex_arith,
        "obs_ex_logg_bp": obs_ex_logg,
        "null_ex_logg_mean_bp": float(np.mean(ex_logg_arr)),
        "null_ex_logg_median_bp": float(np.median(ex_logg_arr)),
        "null_ex_logg_p95_bp": float(np.quantile(ex_logg_arr, 0.95)),
        "p_exact_ex_logg": p_exact_ex_logg,
        "p_mc1000_ex_logg": p_mc_ex_logg,
        "obs_full_arith_bp": obs_full_arith,
        "null_full_arith_median_bp": float(np.median(full_arith_arr)),
        "p_exact_full_arith": p_exact_full_arith,
        "obs_full_logg_ann": obs_full_logg_ann,
        "null_full_logg_ann_median": float(np.median(full_logg_arr)),
    }


def run_s4_bdyn(*, skip_log: bool = False) -> dict[str, Any]:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    assert PREREG_PATH.exists(), f"Missing PREREG.md at {PREREG_PATH}"
    prereg_sha = sha256_file(PREREG_PATH)

    # 1. Compute causal panic indicators I1..I4 strictly <= 2024-12-31 (2020-2024 for 250d warm-up)
    print("[S4 Bdyn] Computing causal panic indicators I1..I4 (2020-2024 <= 2024-12-31)...", flush=True)
    ind_cols = ["date", "symbol", "close", "prev_close", "factor", "amount", "suspect_action", "ret1"]
    panel_full = load_truncated_panel(use_cache=True, columns=ind_cols)
    ind_df = compute_panic_indicators(panel_full, max_date=MAX_ALLOWED_DATE)
    ind_df.write_parquet(RESULTS_DIR / "panic_indicators_2020_2024.parquet", compression="zstd")
    del panel_full
    gc.collect()

    # Build M_t maps for all 4 indicators x 2 directions on 2022-01-01..2024-12-31
    m_maps: dict[tuple[str, str], dict[pd.Timestamp, int]] = {}
    ind_metas: dict[tuple[str, str], dict[str, Any]] = {}
    for ind in INDICATORS:
        for direc in DIRECTIONS:
            mm, meta = map_state_to_m(ind_df, ind, direc, start_date=dt.date(2022, 1, 1), end_date=MAX_ALLOWED_DATE)
            assert meta["n_missing"] == 0, f"Unexpected NaNs in {ind}/{direc}: {meta}"
            m_maps[(ind, direc)] = mm
            ind_metas[(ind, direc)] = meta

    # 2. Load market arrays (trimmed to 2021-11..2024-12) & explicit C1_POS predictions
    print("[S4 Bdyn] Loading market arrays and frozen C1_POS predictions...", flush=True)
    mkt_cols = [
        "date", "symbol", "day_id", "open", "high", "low", "close", "factor",
        "vol20", "size_proxy", "amount", "prev_close", "suspect_action",
    ]
    panel_w = trim_panel_to_work_window(load_truncated_panel(use_cache=True, columns=mkt_cols), dt.date(2021, 11, 1))
    prepared = prepare_market(panel_w)
    del panel_w
    gc.collect()

    dates_idx, sid, _ = prepared
    pred_full = load_explicit_predictions()
    pred_exbse = pred_full.filter(~is_bse_expr("symbol"))
    assert_max_date_le_2024(pred_full, "s4_pred_full")
    signals_full = precompute_signals_map(pred_full, sid)
    signals_exbse = precompute_signals_map(pred_exbse, sid)
    del pred_full, pred_exbse
    gc.collect()

    # Determine all unique constant-M benchmarks needed: {50, 100, 200} U {round(mean_m_daily) per cell}
    const_ms = {50, 100, 200}
    for meta in ind_metas.values():
        const_ms.add(int(round(meta["mean_m_daily"])))
    const_ms_sorted = sorted(const_ms)
    print(f"[S4 Bdyn] Constant-M benchmarks to run (Full & ex-BSE): {const_ms_sorted}", flush=True)

    # Assemble tasks for 16 dynamic cells + constant-M benchmarks (both Full and ex-BSE)
    ledger_tasks: list[dict[str, Any]] = []
    for cm in const_ms_sorted:
        for eb in (False, True):
            ledger_tasks.append({"key": f"CONST_M{cm}", "ex_bse": eb, "m": cm, "sizing_denom": None, "m_by_date": None})

    cell_specs: list[dict[str, Any]] = []
    for ind in INDICATORS:
        for direc in DIRECTIONS:
            for mode in MODES:
                cid = f"{ind}_{direc}_{mode}"
                denom = None if mode == "mode_a" else CASH_SCALED_DENOM
                cell_specs.append(
                    {
                        "cell_id": cid,
                        "indicator": ind,
                        "direction": direc,
                        "mode": mode,
                        "sizing_denom": denom,
                        "m_bar": int(round(ind_metas[(ind, direc)]["mean_m_daily"])),
                    }
                )
                for eb in (False, True):
                    ledger_tasks.append(
                        {
                            "key": cid,
                            "ex_bse": eb,
                            "m": 100,
                            "sizing_denom": denom,
                            "m_by_date": m_maps[(ind, direc)],
                        }
                    )

    mem_pre = check_memory_headroom("s4_before_pool")
    workers = recommended_pool_workers(max_workers=min(POOL_WORKERS, 8))
    print(
        f"[S4 Bdyn] Launching ProcessPool (workers={workers}, RSS={mem_pre['tree_rss_gib']:.2f} GiB) "
        f"for {len(ledger_tasks)} ledger runs + circular-shift nulls...",
        flush=True,
    )
    payload = {
        "prepared": prepared,
        "signals_full": signals_full,
        "signals_exbse": signals_exbse,
    }
    res_map: dict[tuple[str, bool], dict[str, Any]] = {}
    circ_nulls: dict[str, dict[str, Any]] = {}

    with ProcessPoolExecutor(max_workers=workers, initializer=_w_init, initargs=(payload,)) as ex:
        for out in ex.map(_w_run_ledger_task, ledger_tasks):
            res_map[(out["key"], out["ex_bse"])] = out

        # Build aligned ex-2024-09..11 boolean mask from CONST_M100 dates
        d_m100_dates = pd.to_datetime(res_map[("CONST_M100", False)]["dates"]).date
        ex_ep_mask = np.array([not (EX_EPISODE_START <= d <= EX_EPISODE_END) for d in d_m100_dates], dtype=bool)
        assert len(d_m100_dates) == 720 and int(ex_ep_mask.sum()) == 662, (len(d_m100_dates), int(ex_ep_mask.sum()))

        # Circular-shift random-state nulls for Primary Cell (I1 concentrate mode_a) & mode_b counterpart
        print("[S4 Bdyn] Running circular-shift random-state nulls (>= 60d shift, 601 exact + B=1,000 MC)...", flush=True)
        circ_nulls[PRIMARY_CELL_ID] = _eval_circular_shift_null(
            ex,
            m_maps[("I1", "concentrate")],
            None,
            res_map[(PRIMARY_CELL_ID, False)]["return_"],
            ex_ep_mask,
            seed=SEED_CIRC,
            label=PRIMARY_CELL_ID,
        )
        circ_nulls[PRIMARY_MODE_B_ID] = _eval_circular_shift_null(
            ex,
            m_maps[("I1", "concentrate")],
            CASH_SCALED_DENOM,
            res_map[(PRIMARY_MODE_B_ID, False)]["return_"],
            ex_ep_mask,
            seed=SEED_CIRC + 101,
            label=PRIMARY_MODE_B_ID,
        )

    # 3. Statistical evaluation on ex-2024-09..11 across all 16 cells
    r_m100 = res_map[("CONST_M100", False)]["return_"]
    r_m200 = res_map[("CONST_M200", False)]["return_"]
    r_m100_ex = r_m100[ex_ep_mask]
    r_m200_ex = r_m200[ex_ep_mask]
    g_m100_ex = np.log1p(np.maximum(r_m100_ex, -0.999999))

    R_16_ex = np.empty((len(cell_specs), int(ex_ep_mask.sum())), dtype=np.float64)
    G_16_ex = np.empty((len(cell_specs), int(ex_ep_mask.sum())), dtype=np.float64)
    R_mbar_16_ex = np.empty_like(R_16_ex)
    G_mbar_16_ex = np.empty_like(G_16_ex)
    R_matched_16_ex = np.empty_like(R_16_ex)

    surface_rows: list[dict[str, Any]] = []
    all_three_lens_rows: list[dict[str, Any]] = []

    for idx_c, spec in enumerate(cell_specs):
        cid = spec["cell_id"]
        ind, direc, mode = spec["indicator"], spec["direction"], spec["mode"]
        m_bar = spec["m_bar"]

        res_f = res_map[(cid, False)]
        res_eb = res_map[(cid, True)]
        df_f = _to_daily_df(res_f)
        df_eb = _to_daily_df(res_eb)

        r_f = res_f["return_"]
        r_ex = r_f[ex_ep_mask]
        g_ex = np.log1p(np.maximum(r_ex, -0.999999))

        r_mbar_ex = res_map[(f"CONST_M{m_bar}", False)]["return_"][ex_ep_mask]
        g_mbar_ex = np.log1p(np.maximum(r_mbar_ex, -0.999999))

        R_16_ex[idx_c] = r_ex
        G_16_ex[idx_c] = g_ex
        R_mbar_16_ex[idx_c] = r_mbar_ex
        G_mbar_16_ex[idx_c] = g_mbar_ex

        e_bar_full = float(1.0 - np.mean(res_f["cash_frac"]))
        e_bar_ex = float(1.0 - np.mean(res_f["cash_frac"][ex_ep_mask]))

        # Paired stationary bootstrap vs Const(M=100)
        b_ar_100 = paired_stationary_bootstrap_mean_diff(r_ex, r_m100_ex, mean_block=MEAN_BLOCK, n_boot=N_BOOT, seed=SEED_BOOT + idx_c * 17)
        b_lg_100 = paired_stationary_bootstrap_mean_diff(g_ex, g_m100_ex, mean_block=MEAN_BLOCK, n_boot=N_BOOT, seed=SEED_BOOT + idx_c * 17 + 1)

        # Paired stationary bootstrap vs Const(M=M_bar)
        b_ar_mbar = paired_stationary_bootstrap_mean_diff(r_ex, r_mbar_ex, mean_block=MEAN_BLOCK, n_boot=N_BOOT, seed=SEED_BOOT + idx_c * 17 + 2)
        b_lg_mbar = paired_stationary_bootstrap_mean_diff(g_ex, g_mbar_ex, mean_block=MEAN_BLOCK, n_boot=N_BOOT, seed=SEED_BOOT + idx_c * 17 + 3)

        # Mode (b) additional constant-exposure control: e_bar_ex * r_{B(M=200)}
        ce_stats: dict[str, Any] = {}
        if mode == "mode_b":
            r_ce_ex = e_bar_ex * r_m200_ex
            g_ce_ex = np.log1p(np.maximum(r_ce_ex, -0.999999))
            b_ar_ce = paired_stationary_bootstrap_mean_diff(r_ex, r_ce_ex, mean_block=MEAN_BLOCK, n_boot=N_BOOT, seed=SEED_BOOT + idx_c * 17 + 4)
            b_lg_ce = paired_stationary_bootstrap_mean_diff(g_ex, g_ce_ex, mean_block=MEAN_BLOCK, n_boot=N_BOOT, seed=SEED_BOOT + idx_c * 17 + 5)
            b_sr_ce = stationary_bootstrap_sharpe_diff(r_ex, r_ce_ex, mean_block=MEAN_BLOCK, n_boot=N_BOOT, seed=SEED_BOOT + idx_c * 17 + 6)
            R_matched_16_ex[idx_c] = r_ce_ex
            ce_stats = {
                "ce_e_bar_ex": e_bar_ex,
                "ce_arith_diff_bp": float(b_ar_ce["mean_diff"] * 1e4),
                "ce_arith_p_two": float(b_ar_ce["p_two_sided"]),
                "ce_arith_p_one": float(b_ar_ce["p_one_sided_gt"]),
                "ce_logg_diff_bp": float(b_lg_ce["mean_diff"] * 1e4),
                "ce_logg_diff_ann": float(b_lg_ce["mean_diff"] * TRADING_DAYS_PER_YEAR_CN),
                "ce_logg_p_two": float(b_lg_ce["p_two_sided"]),
                "ce_logg_p_one": float(b_lg_ce["p_one_sided_gt"]),
                "ce_delta_sharpe": float(b_sr_ce["delta_sharpe"]),
                "ce_sharpe_lw_se": float(b_sr_ce["lw_hac_se"]),
                "ce_sharpe_p_two": float(b_sr_ce["p_two_sided"]),
                "ce_sharpe_p_one": float(b_sr_ce["p_one_sided_gt"]),
                "ce_const_cagr": float(geometric_summary(r_ce_ex)["cagr"]),
                "ce_const_logg_ann": float(geometric_summary(r_ce_ex)["log_growth"]),
                "ce_const_mdd": float(geometric_summary(r_ce_ex)["mdd"]),
            }
        else:
            R_matched_16_ex[idx_c] = r_mbar_ex

        gs_full = geometric_summary(r_f)
        gs_ex = geometric_summary(r_ex)
        gs_eb = geometric_summary(res_eb["return_"])
        im = ind_metas[(ind, direc)]

        row: dict[str, Any] = {
            "cell_id": cid,
            "is_primary": cid == PRIMARY_CELL_ID,
            "indicator": ind,
            "direction": direc,
            "mode": mode,
            "mean_m_daily": float(im["mean_m_daily"]),
            "m_bar": int(m_bar),
            "mean_positions": float(res_f["stats"]["mean_positions"]),
            "switches_rev5": int(im["n_switches_rev5"]),
            "mean_exposure_full": e_bar_full,
            "mean_exposure_ex": e_bar_ex,
            "ann_turnover": float(res_f["stats"]["annual_turnover"]),
            "full_cagr": float(gs_full["cagr"]),
            "full_logg_ann": float(gs_full["log_growth"]),
            "full_arith_bp": float(gs_full["arith_bp_d"]),
            "full_drag_bp": float(gs_full["vol_drag_bp_d"]),
            "full_mdd": float(gs_full["mdd"]),
            "full_calmar": float(gs_full["calmar"]),
            "full_sharpe": float(gs_full["sharpe"]),
            "exbse_cagr": float(gs_eb["cagr"]),
            "exbse_logg_ann": float(gs_eb["log_growth"]),
            "ex_cagr": float(gs_ex["cagr"]),
            "ex_logg_ann": float(gs_ex["log_growth"]),
            "ex_arith_bp": float(gs_ex["arith_bp_d"]),
            "ex_drag_bp": float(gs_ex["vol_drag_bp_d"]),
            "ex_mdd": float(gs_ex["mdd"]),
            "ex_calmar": float(gs_ex["calmar"]),
            "ex_sharpe": float(gs_ex["sharpe"]),
            "vs100_arith_bp": float(b_ar_100["mean_diff"] * 1e4),
            "vs100_arith_se_bp": float(b_ar_100["boot_se"] * 1e4),
            "vs100_arith_p_two": float(b_ar_100["p_two_sided"]),
            "vs100_arith_p_one": float(b_ar_100["p_one_sided_gt"]),
            "vs100_logg_bp": float(b_lg_100["mean_diff"] * 1e4),
            "vs100_logg_ann": float(b_lg_100["mean_diff"] * TRADING_DAYS_PER_YEAR_CN),
            "vs100_logg_p_two": float(b_lg_100["p_two_sided"]),
            "vs100_logg_p_one": float(b_lg_100["p_one_sided_gt"]),
            "vsmbar_arith_bp": float(b_ar_mbar["mean_diff"] * 1e4),
            "vsmbar_arith_se_bp": float(b_ar_mbar["boot_se"] * 1e4),
            "vsmbar_arith_p_two": float(b_ar_mbar["p_two_sided"]),
            "vsmbar_arith_p_one": float(b_ar_mbar["p_one_sided_gt"]),
            "vsmbar_logg_bp": float(b_lg_mbar["mean_diff"] * 1e4),
            "vsmbar_logg_ann": float(b_lg_mbar["mean_diff"] * TRADING_DAYS_PER_YEAR_CN),
            "vsmbar_logg_p_two": float(b_lg_mbar["p_two_sided"]),
            "vsmbar_logg_p_one": float(b_lg_mbar["p_one_sided_gt"]),
            **ce_stats,
        }
        surface_rows.append(row)
        all_three_lens_rows.extend(summarize_three_lens_returns(df_f, df_eb, variant=cid))

    # 4. Studentized Romano-Wolf across all 16 cells (ex-2024-09..11)
    print("[S4 Bdyn] Running Studentized Romano-Wolf across all 16 cells (B=10,000, block=20)...", flush=True)
    rw_ar_100 = romano_wolf_studentized_mean_diff(
        R_16_ex - r_m100_ex[None, :], mean_block=MEAN_BLOCK, n_boot=N_BOOT, seed=SEED_RW, one_sided=True
    )
    rw_lg_100 = romano_wolf_studentized_mean_diff(
        G_16_ex - g_m100_ex[None, :], mean_block=MEAN_BLOCK, n_boot=N_BOOT, seed=SEED_RW + 1, one_sided=True
    )
    rw_ar_mbar = romano_wolf_studentized_mean_diff(
        R_16_ex - R_mbar_16_ex, mean_block=MEAN_BLOCK, n_boot=N_BOOT, seed=SEED_RW + 2, one_sided=True
    )
    rw_lg_mbar = romano_wolf_studentized_mean_diff(
        G_16_ex - G_mbar_16_ex, mean_block=MEAN_BLOCK, n_boot=N_BOOT, seed=SEED_RW + 3, one_sided=True
    )
    rw_sr_100 = romano_wolf_studentized_sharpe_diff(
        R_16_ex, np.repeat(r_m100_ex[None, :], len(cell_specs), axis=0), mean_block=MEAN_BLOCK, n_boot=N_BOOT, seed=SEED_RW + 4, one_sided=True
    )
    rw_sr_matched = romano_wolf_studentized_sharpe_diff(
        R_16_ex, R_matched_16_ex, mean_block=MEAN_BLOCK, n_boot=N_BOOT, seed=SEED_RW + 5, one_sided=True
    )

    for idx_c, row in enumerate(surface_rows):
        row["rw_p_arith_vs100"] = float(rw_ar_100["rw_p"][idx_c])
        row["rw_t_arith_vs100"] = float(rw_ar_100["t_stat"][idx_c])
        row["rw_p_logg_vs100"] = float(rw_lg_100["rw_p"][idx_c])
        row["rw_t_logg_vs100"] = float(rw_lg_100["t_stat"][idx_c])
        row["rw_p_arith_vsmbar"] = float(rw_ar_mbar["rw_p"][idx_c])
        row["rw_p_logg_vsmbar"] = float(rw_lg_mbar["rw_p"][idx_c])
        row["rw_p_sharpe_vs100"] = float(rw_sr_100["rw_p"][idx_c])
        row["delta_sharpe_vs100"] = float(rw_sr_100["delta_sharpe"][idx_c])
        row["rw_p_sharpe_matched"] = float(rw_sr_matched["rw_p"][idx_c])
        row["delta_sharpe_matched"] = float(rw_sr_matched["delta_sharpe"][idx_c])

    # Opening three-lens + per-year returns table for key headline arms
    prim_m_bar = next(r["m_bar"] for r in surface_rows if r["cell_id"] == PRIMARY_CELL_ID)
    opening_arms = [
        (PRIMARY_CELL_ID, "Primary: I1 Concentrate Mode(a)"),
        (PRIMARY_MODE_B_ID, "I1 Concentrate Mode(b) Cash"),
        ("CONST_M100", "Const M=100 (B Primary)"),
        (f"CONST_M{prim_m_bar}", f"Const M={prim_m_bar} (Primary M_bar)"),
        ("CONST_M50", "Const M=50"),
        ("CONST_M200", "Const M=200"),
    ]
    seen_arm = set()
    opening_rows: list[dict[str, Any]] = []
    for k_arm, lbl in opening_arms:
        if k_arm in seen_arm:
            continue
        seen_arm.add(k_arm)
        opening_rows.extend(
            summarize_three_lens_returns(
                _to_daily_df(res_map[(k_arm, False)]),
                _to_daily_df(res_map[(k_arm, True)]),
                variant=lbl,
            )
        )

    # Save CSV artifacts
    pd.DataFrame(surface_rows).to_csv(RESULTS_DIR / "bdyn_surface_16.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(all_three_lens_rows).to_csv(RESULTS_DIR / "bdyn_three_lens_16.csv", index=False, encoding="utf-8-sig")

    # Determine overall descriptive / candidate verdict
    prim_row = next(r for r in surface_rows if r["cell_id"] == PRIMARY_CELL_ID)
    prim_circ = circ_nulls[PRIMARY_CELL_ID]
    min_rw_ar = float(min(r["rw_p_arith_vs100"] for r in surface_rows))
    min_rw_lg = float(min(r["rw_p_logg_vs100"] for r in surface_rows))
    min_rw_sr = float(min(r["rw_p_sharpe_matched"] for r in surface_rows))
    prim_clear = bool(
        prim_row["vs100_arith_bp"] > 0.0
        and prim_row["vs100_arith_p_two"] < 0.05
        and prim_row["vsmbar_arith_bp"] > 0.0
        and prim_row["vsmbar_arith_p_two"] < 0.05
        and prim_circ["p_mc1000_ex_arith"] < 0.05
    )
    any_rw_clear = bool(min(min_rw_ar, min_rw_lg, min_rw_sr) < 0.05)
    verdict = "CANDIDATE_PRIMARY" if prim_clear else ("CANDIDATE_SURFACE_ONLY" if any_rw_clear else "FAIL_DESCRIPTIVE")

    elapsed = time.perf_counter() - t0
    mem = check_memory_headroom("s4_bdyn_finish")

    summary: dict[str, Any] = {
        "experiment": "E026",
        "idea_id": "I030",
        "trial_family": "l7_bdyn",
        "prereg_sha256": prereg_sha,
        "verdict": verdict,
        "primary_cell_id": PRIMARY_CELL_ID,
        "primary_row": prim_row,
        "primary_circ_null": prim_circ,
        "circ_nulls": circ_nulls,
        "indicator_metas": {f"{k[0]}_{k[1]}": v for k, v in ind_metas.items()},
        "const_benchmarks": {
            f"CONST_M{cm}": {
                "full": geometric_summary(res_map[(f"CONST_M{cm}", False)]["return_"]),
                "ex_ep": geometric_summary(res_map[(f"CONST_M{cm}", False)]["return_"][ex_ep_mask]),
                "ex_bse": geometric_summary(res_map[(f"CONST_M{cm}", True)]["return_"]),
                "ann_turnover": float(res_map[(f"CONST_M{cm}", False)]["stats"]["annual_turnover"]),
                "mean_positions": float(res_map[(f"CONST_M{cm}", False)]["stats"]["mean_positions"]),
            }
            for cm in const_ms_sorted
        },
        "surface_16": surface_rows,
        "rw_summary": {
            "min_rw_p_arith_vs100": min_rw_ar,
            "min_rw_p_logg_vs100": min_rw_lg,
            "min_rw_p_arith_vsmbar": float(min(r["rw_p_arith_vsmbar"] for r in surface_rows)),
            "min_rw_p_logg_vsmbar": float(min(r["rw_p_logg_vsmbar"] for r in surface_rows)),
            "min_rw_p_sharpe_vs100": float(min(r["rw_p_sharpe_vs100"] for r in surface_rows)),
            "min_rw_p_sharpe_matched": min_rw_sr,
        },
        "opening_rows": opening_rows,
        "elapsed_seconds": elapsed,
        "peak_rss_gib": mem["tree_rss_gib"],
    }
    (RESULTS_DIR / "bdyn_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    _write_bdyn_report(summary)
    if not skip_log:
        _log_bdyn(summary)
    return summary


def _write_bdyn_report(summary: dict[str, Any]) -> None:
    p = summary["primary_row"]
    pc = summary["primary_circ_null"]
    pcb = summary["circ_nulls"][PRIMARY_MODE_B_ID]
    rw = summary["rw_summary"]
    rows = summary["surface_16"]

    lines: list[str] = [
        "# L7 S4 (E026 / I030) — Dynamic Holding-Count Module B (`l7/bdyn`) Report",
        "",
        f"- **Verdict (Descriptive / Candidate-Only; 2022–2024 spent):** **`{summary['verdict']}`**.",
        f"- **Pre-registration:** [`PREREG.md`](file:///D:/quant/research_reframe/l7/bdyn/PREREG.md) (`sha256`: `{summary['prereg_sha256']}`).",
        f"- **Frozen Primary Cell (`{PRIMARY_CELL_ID}`, Nagel 2012 RFS):** `ex-2024-09..11` vs `Const(M=100)`: Arith `Δ = {p['vs100_arith_bp']:+.2f} bp/d` (`p_two = {p['vs100_arith_p_two']:.4f}`, `RW p = {p['rw_p_arith_vs100']:.4f}`), Log-Growth `Δ = {p['vs100_logg_ann']*100:+.2f}%/yr` (`{p['vs100_logg_bp']:+.2f} bp/d`, `p_two = {p['vs100_logg_p_two']:.4f}`, `RW p = {p['rw_p_logg_vs100']:.4f}`); vs `Const(M={p['m_bar']})`: Arith `Δ = {p['vsmbar_arith_bp']:+.2f} bp/d` (`p_two = {p['vsmbar_arith_p_two']:.4f}`); Circular-Shift Null (`>=60d`): Arith `p_exact = {pc['p_exact_ex_arith']:.4f}` (`p_mc1000 = {pc['p_mc1000_ex_arith']:.4f}`), Log-Growth `p_exact = {pc['p_exact_ex_logg']:.4f}` (`p_mc1000 = {pc['p_mc1000_ex_logg']:.4f}`).",
        f"- **Family-Wise Studentized Romano–Wolf across all 16 cells (`ex-2024-09..11`, `B = 10,000`, `block = 20`):** min `RW p` = `{rw['min_rw_p_arith_vs100']:.4f}` (Arith vs M100), `{rw['min_rw_p_logg_vs100']:.4f}` (Log-Growth vs M100), `{rw['min_rw_p_arith_vsmbar']:.4f}` (Arith vs `M_bar`), `{rw['min_rw_p_sharpe_vs100']:.4f}` (Sharpe vs M100), `{rw['min_rw_p_sharpe_matched']:.4f}` (Sharpe vs matched `M_bar`/`Const(e_bar)`).",
        "",
        "## 1. Opening Three-Lens & Per-Year Returns Table (Primary Cell & Constant-`M` Benchmarks)",
        "",
        format_three_lens_returns_table(summary["opening_rows"]),
        "",
        "## 2. Causal Market-Panic Indicator Audit (`2022-01-04 .. 2024-12-31`, Trailing-250d Terciles)",
        "",
        "| Indicator | Description | Concentrate `mean(M_t)` | `frac(50 / 100 / 200)` | 5d-Review Switches | Missing Days |",
        "|---|---|---:|---|---:|---:|",
    ]
    for ind in INDICATORS:
        im = summary["indicator_metas"][f"{ind}_concentrate"]
        lines.append(
            f"| **`{ind}`** | {INDICATOR_LABELS[ind]} | {im['mean_m_daily']:.1f} | "
            f"{im['frac_50']*100:.1f}% / {im['frac_100']*100:.1f}% / {im['frac_200']*100:.1f}% | "
            f"{im['n_switches_rev5']} | {im['n_missing']} |"
        )

    lines.extend([
        "",
        "## 3. Primary Cell (`I1_concentrate_mode_a`) & Circular-Shift Random-State Null (`shift >= 60d`)",
        "",
        "### 3.1 Paired Stationary Bootstrap (`ex-2024-09..11`, `mean_block = 20`, `B = 10,000`)",
        "",
        "| Comparison | Arith `Δ` (bp/d) | Boot SE (bp/d) | Two-Sided `p` | One-Sided `p` | Log-Growth `Δ` (bp/d) | Log-Growth `Δ` (×242) | LG Two-Sided `p` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        f"| **Primary vs `Const(M=100)`** | {p['vs100_arith_bp']:+.2f} | {p['vs100_arith_se_bp']:.2f} | {p['vs100_arith_p_two']:.4f} | {p['vs100_arith_p_one']:.4f} | {p['vs100_logg_bp']:+.2f} | {p['vs100_logg_ann']*100:+.2f}% | {p['vs100_logg_p_two']:.4f} |",
        f"| **Primary vs `Const(M={p['m_bar']})`** | {p['vsmbar_arith_bp']:+.2f} | {p['vsmbar_arith_se_bp']:.2f} | {p['vsmbar_arith_p_two']:.4f} | {p['vsmbar_arith_p_one']:.4f} | {p['vsmbar_logg_bp']:+.2f} | {p['vsmbar_logg_ann']*100:+.2f}% | {p['vsmbar_logg_p_two']:.4f} |",
        "",
        f"### 3.2 Circular-Shift Random-State Null (`shift >= {MIN_CIRC_SHIFT}` days: exact `{pc['n_unique_shifts']}` shifts + `B = 1,000` MC draws)",
        "",
        f"| Cell | `ex-ep` Obs Arith (bp/d) | Null Median | Null P95 | Exact `p` ({pc['n_unique_shifts']}) | MC `p` (1,000) | `ex-ep` Obs LG (bp/d) | Null Med LG | Exact `p` LG | MC `p` LG |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for cn in (pc, pcb):
        lines.append(
            f"| **`{cn['label']}`** | {cn['obs_ex_arith_bp']:+.2f} | {cn['null_ex_arith_median_bp']:+.2f} | "
            f"{cn['null_ex_arith_p95_bp']:+.2f} | **{cn['p_exact_ex_arith']:.4f}** | **{cn['p_mc1000_ex_arith']:.4f}** | "
            f"{cn['obs_ex_logg_bp']:+.2f} | {cn['null_ex_logg_median_bp']:+.2f} | "
            f"**{cn['p_exact_ex_logg']:.4f}** | **{cn['p_mc1000_ex_logg']:.4f}** |"
        )

    lines.extend([
        "",
        "## 4. Full 16-Cell Surface (`ex-2024-09..11` Primary Lens + Studentized Romano–Wolf)",
        "",
        "| Cell | `mean(M)` | Exp% | CAGR | LogG (×242) | Arith (bp/d) | σ²/2 Drag | MDD | Calmar | Turnover | `Δ` vs M100 (bp/d, `p2` / `RWp`) | `ΔLG` vs M100 (×242, `RWp`) | `Δ` vs `M_bar` (bp/d, `p2` / `RWp`) | `ΔSR` matched (`RWp`) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|---:|",
    ])
    for r in rows:
        tag = " ★" if r["is_primary"] else ""
        lines.append(
            f"| **`{r['cell_id']}`**{tag} | {r['mean_m_daily']:.0f} ({r['mean_positions']:.0f}) | {r['mean_exposure_ex']*100:.1f}% | "
            f"{r['ex_cagr']*100:+.2f}% | {r['ex_logg_ann']*100:+.2f}% | {r['ex_arith_bp']:+.2f} | {r['ex_drag_bp']:.2f} | "
            f"{r['ex_mdd']*100:.1f}% | {r['ex_calmar']:+.2f} | {r['ann_turnover']:.1f}x | "
            f"{r['vs100_arith_bp']:+.2f} ({r['vs100_arith_p_two']:.3f}/{r['rw_p_arith_vs100']:.3f}) | "
            f"{r['vs100_logg_ann']*100:+.2f}% ({r['rw_p_logg_vs100']:.3f}) | "
            f"{r['vsmbar_arith_bp']:+.2f} ({r['vsmbar_arith_p_two']:.3f}/{r['rw_p_arith_vsmbar']:.3f}) | "
            f"{r['delta_sharpe_matched']:+.3f} ({r['rw_p_sharpe_matched']:.3f}) |"
        )

    lines.extend([
        "",
        "## 5. Mode (b) Cash-Scaled Constant-Exposure Control (`vs Const(e_bar) = e_bar * B(M=200)` on `ex-2024-09..11`)",
        "",
        "| Mode (b) Cell | `e_bar` (ex-ep) | Rule CAGR | `Const(e_bar)` CAGR | Rule MDD | `Const(e_bar)` MDD | Arith `Δ` (bp/d, `p2`) | LogG `Δ` (×242, `p2`) | `ΔSharpe` (LW SE, `p1` / `RWp`) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in rows:
        if r["mode"] != "mode_b":
            continue
        lines.append(
            f"| **`{r['cell_id']}`** | {r['ce_e_bar_ex']*100:.1f}% | {r['ex_cagr']*100:+.2f}% | {r['ce_const_cagr']*100:+.2f}% | "
            f"{r['ex_mdd']*100:.1f}% | {r['ce_const_mdd']*100:.1f}% | "
            f"{r['ce_arith_diff_bp']:+.2f} ({r['ce_arith_p_two']:.4f}) | "
            f"{r['ce_logg_diff_ann']*100:+.2f}% ({r['ce_logg_p_two']:.4f}) | "
            f"{r['ce_delta_sharpe']:+.3f} ({r['ce_sharpe_lw_se']:.3f}, {r['ce_sharpe_p_one']:.3f}/{r['rw_p_sharpe_matched']:.3f}) |"
        )

    lines.extend([
        "",
        "## 6. Full-Period & ex-BSE Snapshot Across All 16 Cells",
        "",
        "| Cell | Full CAGR | Full LogG (×242) | Full MDD | Full Calmar | Full Sharpe | ex-BSE CAGR | ex-BSE LogG (×242) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in rows:
        lines.append(
            f"| **`{r['cell_id']}`** | {r['full_cagr']*100:+.2f}% | {r['full_logg_ann']*100:+.2f}% | "
            f"{r['full_mdd']*100:.1f}% | {r['full_calmar']:+.2f} | {r['full_sharpe']:.3f} | "
            f"{r['exbse_cagr']*100:+.2f}% | {r['exbse_logg_ann']*100:+.2f}% |"
        )

    lines.extend([
        "",
        "## 7. Artifacts",
        "",
        "- [`bdyn_summary.json`](file:///D:/quant/research_reframe/l7/bdyn/results/bdyn_summary.json)",
        "- [`bdyn_surface_16.csv`](file:///D:/quant/research_reframe/l7/bdyn/results/bdyn_surface_16.csv)",
        "- [`bdyn_three_lens_16.csv`](file:///D:/quant/research_reframe/l7/bdyn/results/bdyn_three_lens_16.csv)",
        "- [`panic_indicators_2020_2024.parquet`](file:///D:/quant/research_reframe/l7/bdyn/results/panic_indicators_2020_2024.parquet)",
        f"- Elapsed: `{summary['elapsed_seconds']:.1f}s`, RSS: `{summary['peak_rss_gib']:.2f} GiB`.",
    ])
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _log_bdyn(summary: dict[str, Any]) -> None:
    p = summary["primary_row"]
    pc = summary["primary_circ_null"]
    rw = summary["rw_summary"]
    log_attempt(
        "l7_bdyn",
        {
            "scope": "l7_bdyn",
            "status": "completed",
            "verdict": summary["verdict"],
            "prereg_sha256": summary["prereg_sha256"],
            "primary_cell": PRIMARY_CELL_ID,
            "primary_vs100_arith_bp": p["vs100_arith_bp"],
            "primary_vs100_arith_p_two": p["vs100_arith_p_two"],
            "primary_vs100_logg_ann": p["vs100_logg_ann"],
            "primary_vsmbar_arith_bp": p["vsmbar_arith_bp"],
            "primary_circ_p_exact": pc["p_exact_ex_arith"],
            "primary_circ_p_mc1000": pc["p_mc1000_ex_arith"],
            "min_rw_p_arith_vs100": rw["min_rw_p_arith_vs100"],
            "min_rw_p_logg_vs100": rw["min_rw_p_logg_vs100"],
            "min_rw_p_sharpe_matched": rw["min_rw_p_sharpe_matched"],
        },
        experiment="E026",
        idea_id="I030",
        fits=0,
    )
    append_experiment_csv(
        "E026",
        date_str="2026-12-04",
        name="L7 S4: 市场恐慌状态驱动的动态持仓数B组合(I1..I4 x 2方向 x 2模式=16格)",
        ideas="I030",
        metric="ex-2024-09..11 paired Arith/LogG vs Const(M=100)/Const(M_bar)/Const(e_bar), CircShift(>=60d), Studentized RW(16)",
        result=(
            f"Primary(I1_conc_a) vs M100: Arith {p['vs100_arith_bp']:+.2f}bp/d(p={p['vs100_arith_p_two']:.3f}, RW={p['rw_p_arith_vs100']:.3f}), "
            f"LogG {p['vs100_logg_ann']*100:+.2f}%/yr; CircNull p={pc['p_mc1000_ex_arith']:.3f}; "
            f"16-cell min RW p={min(rw['min_rw_p_arith_vs100'], rw['min_rw_p_logg_vs100'], rw['min_rw_p_sharpe_matched']):.3f}"
        ),
        conclusion=f"{summary['verdict']} (仅描述/候选，2022-24已耗尽)",
        report_path="research_reframe/l7/bdyn/REPORT.md",
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-log", action="store_true")
    args = ap.parse_args()
    res = run_s4_bdyn(skip_log=args.skip_log)
    p = res["primary_row"]
    pc = res["primary_circ_null"]
    print(
        f"\n[S4 Bdyn DONE] verdict={res['verdict']} "
        f"Primary({PRIMARY_CELL_ID}) vs100={p['vs100_arith_bp']:+.2f}bp/d(p2={p['vs100_arith_p_two']:.4f}, RW={p['rw_p_arith_vs100']:.4f}) "
        f"circ_p1000={pc['p_mc1000_ex_arith']:.4f} elapsed={res['elapsed_seconds']:.1f}s"
    )
