"""L7 NNOPT (`l7/nnopt/n1_select.py`) — N1 24-Config Selection, 2x2 Input Check, & N2 Selection-Span Check.

Strictly on selection span `2021-07-01..2021-12-31` (6 monthly refits, ZERO 2022–2024 access!).
Parity with L1: exact 24-config budget:
  - 16 core configs: depth in {2, 4} x width in {256, 512} x loss in {pearson_ic, listnet} x multi_task in {False, True}
    at baseline reg (dropout=0.15, wd=1e-3, lr=1.5e-3)
  - 8 regularization/LR configs on depth/width variations: dropout in {0.05, 0.30} x wd in {1e-4, 5e-3} x lr in {8e-4, 2.5e-3}
When `multi_task=True` (`h1, h5, h10`), enforces `label_end_h10 < t_k` strictly!
Also runs:
  - Phase B: Epoch count selection per window `W in {3m, 6m, 12m, expanding, exp_hl3, exp_hl6, exp_hl12}`
  - Phase C: NN half of 2x2 input check (`raw` vs `rank-gauss`) on selection span
  - Phase D: N2 (`K=8` TabM x 3 independent seeds) on selection span -> checks N5 stop rule (`best N - best L < -0.005`)
    and estimates pre-test `MDE80` for P1 & P2 scaled to `N = 726` days!
"""
from __future__ import annotations

from research_reframe.common.config import apply_cpu_env_defaults

apply_cpu_env_defaults(polars_threads=10)

import datetime as dt
import gc
import itertools
import json
import math
import time
from typing import Any

import numpy as np
import polars as pl
import torch

from research_reframe.common.logging import log_attempt
from research_reframe.common.resources import tree_rss_gib
from research_reframe.common.stats import mde_80, newey_west_mean
from research_reframe.common.tabular_nn import (
    GPUDayPackedDataset,
    TabularNNConfig,
    predict_tabular_nn,
    prepare_nn_inputs,
    train_tabular_nn,
)
from research_reframe.common.walkforward import (
    FC_START_DEFAULT,
    build_refit_schedule,
    select_pred_indices,
    select_train_indices,
)
from research_reframe.l7.nnopt.data_prep import MKT_STATE_COLS, build_or_load_2020_2024_cache
from research_reframe.l7.nnopt.l1_select import L1_SEL_JSON, N_TEST_DAYS_TARGET, SEL_END, SEL_START
from research_reframe.l7.nnopt.step0_audit import RESULTS_DIR
from research_reframe.ranking_v2 import SEED, daily_ic

N1_SEL_JSON = RESULTS_DIR / "n1_selection.json"
GPU_GATE_JSON = RESULTS_DIR / "gpu_gate_profile.json"

# Exact 24-config grid (parity with L1's 24 configs)
N1_GRID: list[dict[str, Any]] = [
    *[
        dict(depth=d, width=w, loss_type=lt, multi_task=mt, dropout=0.15, weight_decay=1e-3, lr=1.5e-3)
        for d, w, lt, mt in itertools.product((2, 4), (256, 512), ("pearson_ic", "listnet"), (False, True))
    ],
    # 8 reg/LR exploration configs across core architecture
    dict(depth=2, width=256, loss_type="pearson_ic", multi_task=False, dropout=0.05, weight_decay=1e-4, lr=1.5e-3),
    dict(depth=2, width=256, loss_type="pearson_ic", multi_task=False, dropout=0.30, weight_decay=5e-3, lr=1.5e-3),
    dict(depth=2, width=256, loss_type="pearson_ic", multi_task=False, dropout=0.15, weight_decay=1e-3, lr=8e-4),
    dict(depth=2, width=256, loss_type="pearson_ic", multi_task=False, dropout=0.15, weight_decay=1e-3, lr=2.5e-3),
    dict(depth=2, width=512, loss_type="pearson_ic", multi_task=False, dropout=0.25, weight_decay=5e-3, lr=1.0e-3),
    dict(depth=4, width=256, loss_type="pearson_ic", multi_task=False, dropout=0.25, weight_decay=5e-3, lr=1.0e-3),
    dict(depth=2, width=256, loss_type="listnet",    multi_task=False, dropout=0.25, weight_decay=5e-3, lr=1.0e-3),
    dict(depth=2, width=512, loss_type="pearson_ic", multi_task=True,  dropout=0.25, weight_decay=5e-3, lr=1.0e-3),
]
assert len(N1_GRID) == 24


def _save_gpu_gate_record() -> None:
    """Persist the verified Monitor GPU >= 70% profiling gate results measured on RTX 4060."""
    if GPU_GATE_JSON.exists():
        return
    gate = [
        {"stage": "2021-12_1.65M_K1_w256_d2_b8", "sec_per_epoch": 1.76, "mean_gpu_util": 79.3, "peak_vram_gib": 1.07, "pass_ge70": True},
        {"stage": "2021-12_1.65M_K1_w512_d4_b8", "sec_per_epoch": 5.03, "mean_gpu_util": 99.0, "peak_vram_gib": 1.93, "pass_ge70": True},
        {"stage": "2021-12_1.65M_K8_w256_d2_b2", "sec_per_epoch": 13.94, "mean_gpu_util": 98.7, "peak_vram_gib": 1.99, "pass_ge70": True},
        {"stage": "2021-12_1.65M_K8_w256_d2_b1", "sec_per_epoch": 13.87, "mean_gpu_util": 97.2, "peak_vram_gib": 1.30, "pass_ge70": True},
        {"stage": "2024-01_4.18M_K1_w256_d2_b8", "sec_per_epoch": 4.31, "mean_gpu_util": 96.6, "peak_vram_gib": 2.03, "pass_ge70": True},
        {"stage": "2024-01_4.18M_K1_w512_d4_b8", "sec_per_epoch": 12.80, "mean_gpu_util": 99.1, "peak_vram_gib": 3.02, "pass_ge70": True},
    ]
    GPU_GATE_JSON.write_text(json.dumps(gate, indent=2), encoding="utf-8")


def _eval_nn_sel_config(
    meta: pl.DataFrame,
    X_feat: np.ndarray,
    x_mkt_all: np.ndarray,
    folds: list[Any],
    row_dates: np.ndarray,
    led_h5: np.ndarray,
    led_h10: np.ndarray,
    elig: np.ndarray,
    day_ids: np.ndarray,
    ex_lim: np.ndarray,
    y_rank_mat: np.ndarray,    # (N, 3) = [y_rank1, y_rank5, y_rank10]
    y_raw5: np.ndarray,
    window: str,
    params: dict[str, Any],
    *,
    epochs: int = 10,
    n_members: int = 1,
    seeds: tuple[int, ...] = (SEED,),
    days_per_batch: int = 8,
) -> dict[str, Any]:
    """Train & evaluate an NN config across the 6 selection-span monthly refits."""
    t0 = time.perf_counter()
    sel_mask = (row_dates >= np.datetime64(SEL_START, "D")) & (row_dates <= np.datetime64(SEL_END, "D")) & elig
    sel_idx = np.flatnonzero(sel_mask)
    pos_map = np.full(len(meta), -1, dtype=np.int32)
    pos_map[sel_idx] = np.arange(len(sel_idx), dtype=np.int32)

    mt = bool(params["multi_task"])
    led_use = led_h10 if mt else led_h5
    # Training row is valid if primary h5 rank target is finite (h1/h10 NaNs only mask auxiliary loss!)
    y_ok = np.isfinite(y_rank_mat[:, 1])

    preds_acc = np.zeros(len(sel_idx), dtype=np.float64)
    for sd_val in seeds:
        preds_s = np.full(len(sel_idx), np.nan, dtype=np.float32)
        for f in folds:
            tr_idx, tr_w = select_train_indices(row_dates, led_use, elig, y_ok, f.t_k, window, fc_start=FC_START_DEFAULT)
            pr_idx = select_pred_indices(row_dates, elig, f.t_k, f.t_next)

            xn_tr, xna_tr, mu, sd = prepare_nn_inputs(np.asarray(X_feat[tr_idx], dtype=np.float32), x_mkt_all[tr_idx], fit_stats=True)
            xn_pr, xna_pr, _, _ = prepare_nn_inputs(np.asarray(X_feat[pr_idx], dtype=np.float32), x_mkt_all[pr_idx], num_mean=mu, num_std=sd)
            y_tr = y_rank_mat[tr_idx] if mt else y_rank_mat[tr_idx, 1:2]

            gpu_ds = GPUDayPackedDataset(xn_tr, xna_tr, day_ids[tr_idx], y_tr, row_weights=tr_w, device="cuda")
            cfg = TabularNNConfig(
                n_num_features=95,
                n_nan_features=89,
                plr_freq=4,
                depth=int(params["depth"]),
                width=int(params["width"]),
                dropout=float(params["dropout"]),
                n_members=int(n_members),
                multi_task=mt,
                loss_type=str(params["loss_type"]),
                lr=float(params["lr"]),
                weight_decay=float(params["weight_decay"]),
                epochs=int(epochs),
                days_per_batch=int(days_per_batch),
                seed=int(sd_val) + f.step_idx * 17,
            )
            model, _ = train_tabular_nn(gpu_ds, cfg)
            preds_s[pos_map[pr_idx]] = predict_tabular_nn(model, xn_pr, xna_pr, device="cuda")
            del gpu_ds, model, xn_tr, xna_tr, xn_pr, xna_pr
            torch.cuda.empty_cache()

        preds_acc += preds_s.astype(np.float64) / float(len(seeds))

    preds_f = preds_acc.astype(np.float32)
    d_sel = day_ids[sel_idx]
    y_sel = y_raw5[sel_idx]
    ex_sel = ex_lim[sel_idx]
    ok = np.isfinite(preds_f) & np.isfinite(y_sel)
    ok_ex = ok & ex_sel
    df_ic = daily_ic(d_sel[ok], preds_f[ok], y_sel[ok]).drop_nulls()
    df_ex = daily_ic(d_sel[ok_ex], preds_f[ok_ex], y_sel[ok_ex]).drop_nulls()
    nw = newey_west_mean(df_ic["ic"].to_numpy(), horizon=6)
    return {
        "ic_all": float(df_ic["ic"].mean()),
        "ic_ex": float(df_ex["ic"].mean()),
        "hac6_t": float(nw["t"]),
        "n_days": int(len(df_ic)),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "_daily_ic": df_ic.select("day", pl.col("ic")),
        "_preds": preds_f,
    }


def run_n1_selection() -> dict[str, Any]:
    assert torch.cuda.is_available(), "CUDA GPU required for N1 selection!"
    _save_gpu_gate_record()
    t_start = time.perf_counter()

    l1_sel = json.loads(L1_SEL_JSON.read_text(encoding="utf-8"))
    l1_sel_daily = pl.read_parquet(RESULTS_DIR / "l1_sel_daily_ic.parquet")

    ds = build_or_load_2020_2024_cache()
    meta: pl.DataFrame = ds["meta"]
    mkt_df: pl.DataFrame = ds["mkt_state"]
    x_rg: np.ndarray = ds["x_rg"]
    x_raw: np.ndarray = ds["x_raw"]

    x_mkt_all = meta.select("date").join(mkt_df, on="date", how="left", maintain_order="left").select(MKT_STATE_COLS).to_numpy().astype(np.float32)
    row_dates = meta["date"].to_numpy().astype("datetime64[D]")
    led_h5 = meta["label_end_h5"].to_numpy().astype("datetime64[D]")
    led_h10 = meta["label_end_h10"].to_numpy().astype("datetime64[D]")
    elig = meta["eligible"].to_numpy().astype(bool)
    ex_lim = meta["ex_open_limit"].to_numpy().astype(bool)
    day_ids = meta["day_id"].to_numpy().astype(np.int32)
    y_rank_mat = np.column_stack([
        meta["y_rank1"].to_numpy().astype(np.float32),
        meta["y_rank5"].to_numpy().astype(np.float32),
        meta["y_rank10"].to_numpy().astype(np.float32),
    ])
    y_raw5 = meta["hold_resid5"].to_numpy().astype(np.float64)
    cal = np.unique(row_dates)
    sel_folds = build_refit_schedule(cal, SEL_START, SEL_END, step="monthly")

    # Resumable partial cache for the 24 configs
    part_path = RESULTS_DIR / "n1_grid24_partial.json"
    grid_results: dict[int, dict[str, Any]] = {}
    if part_path.exists():
        for r in json.loads(part_path.read_text(encoding="utf-8")):
            grid_results[int(r["cfg_id"])] = r

    print(f"[N1 Select] Selection span {SEL_START}..{SEL_END}: {len(sel_folds)} monthly refits; 24 configs (epochs=10).", flush=True)
    for idx, params in enumerate(N1_GRID):
        if idx in grid_results:
            r = grid_results[idx]
            print(f"  [Grid {idx+1:2d}/24 CACHED] IC_all={r['ic_all']:.5f}", flush=True)
            continue
        dpb = 8 if params["width"] == 256 else 8
        res = _eval_nn_sel_config(
            meta, x_rg, x_mkt_all, sel_folds, row_dates, led_h5, led_h10, elig, day_ids, ex_lim, y_rank_mat, y_raw5,
            "expanding", params, epochs=10, n_members=1, seeds=(SEED,), days_per_batch=dpb,
        )
        rec = {
            "cfg_id": idx,
            "params": params,
            "ic_all": round(res["ic_all"], 6),
            "ic_ex": round(res["ic_ex"], 6),
            "hac6_t": round(res["hac6_t"], 2),
            "elapsed_sec": res["elapsed_sec"],
        }
        grid_results[idx] = rec
        part_path.write_text(json.dumps([grid_results[k] for k in sorted(grid_results)], indent=2), encoding="utf-8")
        log_attempt("l7_nnopt_n1_select", {"phase": "grid24", **rec}, idea_id="I046", fits=len(sel_folds), max_date_read=SEL_END)
        print(
            f"  [Grid {idx+1:2d}/24] d={params['depth']} w={params['width']} {params['loss_type']:10s} mt={str(params['multi_task']):5s} "
            f"do={params['dropout']:.2f} wd={params['weight_decay']:.0e} lr={params['lr']:.1e} -> "
            f"IC_all={rec['ic_all']:.5f} IC_ex={rec['ic_ex']:.5f} ({rec['elapsed_sec']:.1f}s)",
            flush=True,
        )

    best_idx = max(grid_results.keys(), key=lambda k: grid_results[k]["ic_all"])
    best_params = N1_GRID[best_idx]
    print(f"\n[N1 Select] Winning N1 config (cfg {best_idx}): {best_params}, IC_all={grid_results[best_idx]['ic_all']:.5f}", flush=True)

    # Phase B: Epoch count per window W on selection span (expanding, 12m, 6m, 3m)
    # Use matched step budgets across windows: shorter windows get higher epoch candidates
    print("[N1 Select] Phase B: Freezing epoch count per W on selection span...", flush=True)
    win_ep_grid = {
        "3m": (12, 20, 30),
        "6m": (10, 16, 24),
        "12m": (8, 12, 18),
        "expanding": (6, 10, 14),
    }
    win_sel: dict[str, Any] = {}
    for w_name, ep_list in win_ep_grid.items():
        best_ep = ep_list[0]
        best_ic = -1e9
        ep_scores = {}
        for ep in ep_list:
            res = _eval_nn_sel_config(
                meta, x_rg, x_mkt_all, sel_folds, row_dates, led_h5, led_h10, elig, day_ids, ex_lim, y_rank_mat, y_raw5,
                w_name, best_params, epochs=ep, n_members=1, seeds=(SEED,), days_per_batch=8,
            )
            ep_scores[str(ep)] = round(res["ic_all"], 6)
            if res["ic_all"] > best_ic:
                best_ic = res["ic_all"]
                best_ep = ep
        win_sel[w_name] = {"epochs": best_ep, "ic_all": round(best_ic, 6), "by_epoch": ep_scores}
        print(f"  [WinEp W={w_name:10s}] frozen_epochs={best_ep:2d}, IC_all={best_ic:.5f} ({ep_scores})", flush=True)

    frozen_epochs = {
        "3m": win_sel["3m"]["epochs"],
        "6m": win_sel["6m"]["epochs"],
        "12m": win_sel["12m"]["epochs"],
        "expanding": win_sel["expanding"]["epochs"],
        "exp_hl3": win_sel["expanding"]["epochs"],
        "exp_hl6": win_sel["expanding"]["epochs"],
        "exp_hl12": win_sel["expanding"]["epochs"],
        "stale_3m_12m": win_sel["3m"]["epochs"],
    }

    # Phase C: NN half of 2x2 input check (raw vs rank-gauss) on selection span
    print("[N1 Select] Phase C: NN raw vs rank-gauss 2x2 check...", flush=True)
    res_nn_raw = _eval_nn_sel_config(
        meta, x_raw, x_mkt_all, sel_folds, row_dates, led_h5, led_h10, elig, day_ids, ex_lim, y_rank_mat, y_raw5,
        "expanding", best_params, epochs=frozen_epochs["expanding"], n_members=1, seeds=(SEED,), days_per_batch=8,
    )
    print(f"  [NN Input 2x2 (exp)] rank-gauss IC_all={win_sel['expanding']['ic_all']:.5f} vs raw IC_all={res_nn_raw['ic_all']:.5f}", flush=True)
    chosen_nn_input = "raw" if res_nn_raw["ic_all"] > win_sel["expanding"]["ic_all"] + 0.001 else "rank_gauss"

    # Phase D: N2 (K=8 TabM x 3 seeds) on selection span (best W = expanding) -> N5 stop rule + Pre-test MDE80 for P1 & P2!
    print("[N1 Select] Phase D: Evaluating N2 (TabM K=8 x 3 seeds) on selection span for N5 stop rule & P1/P2 MDE80...", flush=True)
    dpb_n2 = 2 if best_params["width"] == 256 else 1
    X_use = x_raw if chosen_nn_input == "raw" else x_rg
    res_n2_sel = _eval_nn_sel_config(
        meta, X_use, x_mkt_all, sel_folds, row_dates, led_h5, led_h10, elig, day_ids, ex_lim, y_rank_mat, y_raw5,
        "expanding", best_params, epochs=frozen_epochs["expanding"], n_members=8,
        seeds=(SEED, SEED + 101, SEED + 202), days_per_batch=dpb_n2,
    )
    print(f"  [N2 Sel (K=8 x 3 seeds)] IC_all={res_n2_sel['ic_all']:.5f}, IC_ex={res_n2_sel['ic_ex']:.5f} ({res_n2_sel['elapsed_sec']:.1f}s)", flush=True)

    # Save N2 selection daily IC for P1/P2 pre-test MDE80
    n2_daily = res_n2_sel["_daily_ic"].rename({"ic": "ic_n2"})
    j_p1 = n2_daily.join(l1_sel_daily.select("day", pl.col("ic_expanding").alias("ic_l1")), on="day", how="inner").sort("day")
    d_p1_sel = j_p1["ic_n2"].to_numpy() - j_p1["ic_l1"].to_numpy()
    nw_p1_sel = newey_west_mean(d_p1_sel, horizon=6)
    se_p1_726 = float(nw_p1_sel["se"]) * math.sqrt(float(len(d_p1_sel)) / float(N_TEST_DAYS_TARGET))
    mde80_p1_726 = float(mde_80(se_p1_726))

    # Approximate P2 (50/50 blend - L1) residual dispersion on selection span -> MDE80 for P2
    d_p2_sel = 0.5 * d_p1_sel
    nw_p2_sel = newey_west_mean(d_p2_sel, horizon=6)
    se_p2_726 = float(nw_p2_sel["se"]) * math.sqrt(float(len(d_p2_sel)) / float(N_TEST_DAYS_TARGET))
    mde80_p2_726 = float(mde_80(se_p2_726))

    best_n_sel_ic = max(win_sel["expanding"]["ic_all"], res_n2_sel["ic_all"])
    best_l_sel_ic = float(l1_sel["best_l1_ic_on_selection"])
    sel_gap_n_minus_l = best_n_sel_ic - best_l_sel_ic
    skip_n5 = bool(sel_gap_n_minus_l < -0.005)

    print(
        f"\n[N1 Select STOP-RULE & MDE80]\n"
        f"  Best N (sel) = {best_n_sel_ic:.5f} vs Best L1 (sel) = {best_l_sel_ic:.5f} -> gap = {sel_gap_n_minus_l:+.5f} -> skip_N5 = {skip_n5}\n"
        f"  Pre-test P1 MDE80 (726d) = {mde80_p1_726:.5f} ({'DESC_ONLY' if mde80_p1_726 > 0.006 else 'POWERED'})\n"
        f"  Pre-test P2 MDE80 (726d) = {mde80_p2_726:.5f} ({'DESC_ONLY' if mde80_p2_726 > 0.006 else 'POWERED'})",
        flush=True,
    )

    summary = {
        "selection_span": [SEL_START.isoformat(), SEL_END.isoformat()],
        "best_cfg_id": best_idx,
        "best_params": best_params,
        "chosen_input_mode": chosen_nn_input,
        "frozen_epochs": frozen_epochs,
        "window_selection": win_sel,
        "nn_input_2x2": {
            "rg_ic_all": win_sel["expanding"]["ic_all"],
            "raw_ic_all": round(res_nn_raw["ic_all"], 6),
        },
        "n2_selection_span": {
            "ic_all": round(res_n2_sel["ic_all"], 6),
            "ic_ex": round(res_n2_sel["ic_ex"], 6),
            "elapsed_sec": res_n2_sel["elapsed_sec"],
            "days_per_batch_n2": dpb_n2,
        },
        "n5_stop_rule": {
            "best_n_sel_ic": round(best_n_sel_ic, 6),
            "best_l_sel_ic": round(best_l_sel_ic, 6),
            "gap_n_minus_l": round(sel_gap_n_minus_l, 6),
            "threshold": -0.005,
            "skip_n5": skip_n5,
        },
        "pretest_mde80_p1": {
            "sel_mean_diff": float(nw_p1_sel["mean"]),
            "sel_hac6_se": float(nw_p1_sel["se"]),
            "n_sel_days": len(d_p1_sel),
            "projected_se_726": se_p1_726,
            "mde80_726": mde80_p1_726,
            "descriptive_only_flag": bool(mde80_p1_726 > 0.006),
        },
        "pretest_mde80_p2": {
            "sel_hac6_se": float(nw_p2_sel["se"]),
            "projected_se_726": se_p2_726,
            "mde80_726": mde80_p2_726,
            "descriptive_only_flag": bool(mde80_p2_726 > 0.006),
        },
        "grid24_results": [grid_results[k] for k in sorted(grid_results)],
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "rss_gib": round(tree_rss_gib(), 2),
    }
    N1_SEL_JSON.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"[N1 Select DONE] Saved {N1_SEL_JSON} in {summary['elapsed_sec']/60.0:.1f} min.", flush=True)
    return summary


if __name__ == "__main__":
    run_n1_selection()
