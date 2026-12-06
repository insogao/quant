"""L7 NNOPT (`l7/nnopt/n_rungs.py`) — Neural Network Surface (N1), TabM Ensemble (N2), Continual (N3), & Pretrain+L2SP (N4).

Implements `L7_NNOPT_SYNTHESIS_v0.2.md` §3 & §6:
- Computes exact projected wall time before running and applies §6 6-hour compute cap fallback order
  (drop weekly cells first -> drop half-life 12 -> drop W = 12m NN cells) if needed, logging it explicitly.
- Runs:
  1. `N1` W x S surface (all 8 monthly windows + weekly 3m/6m/expanding if within 6h cap).
  2. `N2` TabM 8-member x 3 independent seeds on best window (`expanding`, monthly) + `3m` & `6m` (monthly)
     for paired short-vs-expanding NN check!
  3. `N3` weekly warm-start "video mode" (`new:replay in {1:1, 1:4}`, step count frozen on selection span `2021-07..2021-12`).
  4. `N4` pretrain on `2011..t_k` (2011–2019 with 27 intraday features masked + NaN indicator), fine-tune
     on last `W` with L2-SP penalty (`lambda in {1e-4, 1e-2}` frozen on selection span `2021-07..2021-12`).
Every cell saves its prediction parquet immediately on completion (100% resumable).
"""
from __future__ import annotations

from research_reframe.common.config import apply_cpu_env_defaults

apply_cpu_env_defaults(polars_threads=10)

import datetime as dt
import gc
import json
import time
from typing import Any

import numpy as np
import polars as pl
import torch

from research_reframe.common.config import assert_max_date_le_2024
from research_reframe.common.logging import log_attempt
from research_reframe.common.resources import tree_rss_gib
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
from research_reframe.l7.nnopt.data_prep import (
    MKT_STATE_COLS,
    build_or_load_2011_2019_pretrain_cache,
    build_or_load_2020_2024_cache,
)
from research_reframe.l7.nnopt.l1_select import SEL_END, SEL_START
from research_reframe.l7.nnopt.l1_surface_and_report_w import PREDS_DIR, TEST_END, TEST_START
from research_reframe.l7.nnopt.n1_select import N1_SEL_JSON
from research_reframe.l7.nnopt.step0_audit import RESULTS_DIR
from research_reframe.ranking_v2 import SEED, daily_ic

N_RUNGS_JSON = RESULTS_DIR / "n_rungs_summary.json"
N2_SEEDS: tuple[int, ...] = (SEED, SEED + 101, SEED + 202)


def _train_nn_cell(
    cell_name: str,
    window: str,
    step: str,
    meta: pl.DataFrame,
    X_feat: np.ndarray,
    x_mkt_all: np.ndarray,
    row_dates: np.ndarray,
    led_use: np.ndarray,
    elig: np.ndarray,
    day_ids: np.ndarray,
    y_rank_mat: np.ndarray,
    best_params: dict[str, Any],
    epochs: int,
    *,
    n_members: int = 1,
    seeds: tuple[int, ...] = (SEED,),
    days_per_batch: int = 8,
    span_start: dt.date = TEST_START,
    span_end: dt.date = TEST_END,
    save_parquet: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    out_p = PREDS_DIR / f"{cell_name}.parquet"
    span_mask = (row_dates >= np.datetime64(span_start, "D")) & (row_dates <= np.datetime64(span_end, "D")) & elig
    span_idx = np.flatnonzero(span_mask)
    if save_parquet and out_p.exists():
        print(f"  [Skip cached] {cell_name}", flush=True)
        return pl.read_parquet(out_p)["prediction"].to_numpy().astype(np.float32), {"cell": cell_name, "cached": True}

    t0 = time.perf_counter()
    folds = build_refit_schedule(np.unique(row_dates), span_start, span_end, step=step)
    pos_map = np.full(len(meta), -1, dtype=np.int32)
    pos_map[span_idx] = np.arange(len(span_idx), dtype=np.int32)

    mt = bool(best_params["multi_task"])
    y_ok = np.isfinite(y_rank_mat[:, 1])
    ckpt_p = PREDS_DIR / f"_ckpt_{cell_name}.npz"
    if save_parquet and ckpt_p.exists():
        with np.load(ckpt_p) as ck:
            preds_acc = ck["preds_acc"].astype(np.float64)
            start_fi = int(ck["next_fi"])
        print(f"  [Resume ckpt {cell_name}] from refit {start_fi}/{len(folds)}", flush=True)
    else:
        preds_acc = np.zeros(len(span_idx), dtype=np.float64)
        start_fi = 0

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    cell_sec_per_ep: list[float] = []
    cell_gpu_utils: list[float] = []

    for fi in range(start_fi, len(folds)):
        f = folds[fi]
        tr_idx, tr_w = select_train_indices(row_dates, led_use, elig, y_ok, f.t_k, window, fc_start=FC_START_DEFAULT)
        pr_idx = select_pred_indices(row_dates, elig, f.t_k, f.t_next)

        xn_tr, xna_tr, mu, sd = prepare_nn_inputs(np.asarray(X_feat[tr_idx], dtype=np.float32), x_mkt_all[tr_idx], fit_stats=True, out_dtype=np.float16)
        y_tr = y_rank_mat[tr_idx] if mt else y_rank_mat[tr_idx, 1:2]
        gpu_ds = GPUDayPackedDataset(xn_tr, xna_tr, day_ids[tr_idx], y_tr, row_weights=tr_w, device="cuda")
        del xn_tr, xna_tr, y_tr
        gc.collect()
        xn_pr, xna_pr, _, _ = prepare_nn_inputs(np.asarray(X_feat[pr_idx], dtype=np.float32), x_mkt_all[pr_idx], num_mean=mu, num_std=sd)

        p_fold = np.zeros(len(pr_idx), dtype=np.float64)
        for si, sd_val in enumerate(seeds):
            cfg = TabularNNConfig(
                n_num_features=95,
                n_nan_features=89,
                plr_freq=4,
                depth=int(best_params["depth"]),
                width=int(best_params["width"]),
                dropout=float(best_params["dropout"]),
                n_members=int(n_members),
                multi_task=mt,
                loss_type=str(best_params["loss_type"]),
                lr=float(best_params["lr"]),
                weight_decay=float(best_params["weight_decay"]),
                epochs=int(epochs),
                days_per_batch=int(days_per_batch),
                swa_last_frac=0.50 if int(epochs) <= 3 else 0.25,
                seed=int(sd_val) + fi * 17,
            )
            mon_tag = f"{cell_name}_f{fi}_s{si}" if (fi == start_fi and si == 0) else None
            model, tr_info = train_tabular_nn(gpu_ds, cfg, monitor_stage=mon_tag)
            cell_sec_per_ep.append(float(tr_info["sec_per_epoch"]))
            if tr_info.get("monitor") and tr_info["monitor"].get("mean_gpu_util") is not None:
                cell_gpu_utils.append(float(tr_info["monitor"]["mean_gpu_util"]))
            p_fold += predict_tabular_nn(model, xn_pr, xna_pr, device="cuda").astype(np.float64) / float(len(seeds))
            del model
            torch.cuda.empty_cache()

        preds_acc[pos_map[pr_idx]] = p_fold
        del gpu_ds, xn_pr, xna_pr
        torch.cuda.empty_cache()

        if save_parquet:
            tmp_ck = PREDS_DIR / f"_ckpt_{cell_name}.tmp.npz"
            np.savez(tmp_ck, preds_acc=preds_acc.astype(np.float32), next_fi=np.int32(fi + 1))
            tmp_ck.replace(ckpt_p)

        if fi == start_fi or (fi + 1) % 3 == 0 or (fi + 1) == len(folds):
            gc.collect()
            alloc_g = torch.cuda.max_memory_allocated() / (1024**3)
            res_g = torch.cuda.max_memory_reserved() / (1024**3)
            print(
                f"    [{cell_name}] refit {fi+1:3d}/{len(folds)} (t_k={f.t_k}, rows={len(tr_idx):,}, "
                f"elapsed={time.perf_counter()-t0:.1f}s, s/ep={np.mean(cell_sec_per_ep[-len(seeds):]):.1f}, "
                f"VRAM alloc/res={alloc_g:.2f}/{res_g:.2f}GiB, RSS={tree_rss_gib():.2f}GiB)",
                flush=True,
            )

    preds_f = preds_acc.astype(np.float32)
    if save_parquet:
        df_out = pl.DataFrame({
            "symbol": meta["symbol"][span_idx],
            "date": meta["date"][span_idx],
            "day_id": meta["day_id"][span_idx],
            "prediction": preds_f,
        })
        assert_max_date_le_2024(df_out, f"nnopt_{cell_name}")
        df_out.write_parquet(out_p, compression="zstd")
        if ckpt_p.exists():
            ckpt_p.unlink()

    info = {
        "cell": cell_name,
        "window": window,
        "step": step,
        "n_members": n_members,
        "n_seeds": len(seeds),
        "epochs": epochs,
        "n_refits": len(folds),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "mean_sec_per_epoch": round(float(np.mean(cell_sec_per_ep)), 2) if cell_sec_per_ep else None,
        "peak_vram_alloc_gib": round(float(torch.cuda.max_memory_allocated()) / (1024**3), 3),
        "peak_vram_reserved_gib": round(float(torch.cuda.max_memory_reserved()) / (1024**3), 3),
        "mean_gpu_util": round(float(np.mean(cell_gpu_utils)), 1) if cell_gpu_utils else None,
    }
    log_attempt("l7_nnopt_n_rungs", info, idea_id="I046", fits=len(folds) * len(seeds), max_date_read=span_end)
    print(
        f"  [DONE {cell_name}] {len(folds)} refits x {len(seeds)} seeds (K={n_members}) in {info['elapsed_sec']:.1f}s | "
        f"VRAM alloc/res={info['peak_vram_alloc_gib']:.2f}/{info['peak_vram_reserved_gib']:.2f}GiB | "
        f"s/ep={info['mean_sec_per_epoch']} | gpu_util={info['mean_gpu_util']}%",
        flush=True,
    )
    return preds_f, info


def _run_n3_video_mode(
    cell_name: str,
    meta: pl.DataFrame,
    X_feat: np.ndarray,
    x_mkt_all: np.ndarray,
    row_dates: np.ndarray,
    led_use: np.ndarray,
    elig: np.ndarray,
    day_ids: np.ndarray,
    y_rank_mat: np.ndarray,
    best_params: dict[str, Any],
    init_epochs: int,
    n_steps_wk: int,
    new_replay_ratio: float,   # 0.5 for 1:1, 0.2 for 1:4
    replay_window: str,
    *,
    n_members: int = 8,
    days_per_batch: int = 2,
    span_start: dt.date = TEST_START,
    span_end: dt.date = TEST_END,
    save_parquet: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """N3 weekly warm-start 'video mode': cold init on `expanding` at start, then each week fine-tune
    from `t_{k-1}` weights for `n_steps_wk` steps mixing newest week + replay from `replay_window`."""
    out_p = PREDS_DIR / f"{cell_name}.parquet"
    span_mask = (row_dates >= np.datetime64(span_start, "D")) & (row_dates <= np.datetime64(span_end, "D")) & elig
    span_idx = np.flatnonzero(span_mask)
    if save_parquet and out_p.exists():
        print(f"  [Skip cached] {cell_name}", flush=True)
        return pl.read_parquet(out_p)["prediction"].to_numpy().astype(np.float32), {"cell": cell_name, "cached": True}

    t0 = time.perf_counter()
    folds = build_refit_schedule(np.unique(row_dates), span_start, span_end, step="weekly")
    pos_map = np.full(len(meta), -1, dtype=np.int32)
    pos_map[span_idx] = np.arange(len(span_idx), dtype=np.int32)
    preds_out = np.full(len(span_idx), np.nan, dtype=np.float32)

    mt = bool(best_params["multi_task"])
    y_ok = np.isfinite(y_rank_mat[:, 1])

    prev_state: dict[str, torch.Tensor] | None = None
    prev_mu: np.ndarray | None = None
    prev_sd: np.ndarray | None = None
    prev_tk: dt.date | None = None
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    n3_sec_per_ep: list[float] = []
    n3_gpu_utils: list[float] = []

    for fi, f in enumerate(folds):
        pr_idx = select_pred_indices(row_dates, elig, f.t_k, f.t_next)

        if prev_state is None:
            tr_idx, tr_w = select_train_indices(row_dates, led_use, elig, y_ok, f.t_k, "expanding", fc_start=FC_START_DEFAULT)
            xn_tr, xna_tr, prev_mu, prev_sd = prepare_nn_inputs(np.asarray(X_feat[tr_idx], dtype=np.float32), x_mkt_all[tr_idx], fit_stats=True, out_dtype=np.float16)
            y_tr = y_rank_mat[tr_idx] if mt else y_rank_mat[tr_idx, 1:2]
            gpu_ds = GPUDayPackedDataset(xn_tr, xna_tr, day_ids[tr_idx], y_tr, row_weights=tr_w, device="cuda")
            del xn_tr, xna_tr, y_tr
            gc.collect()
            cfg = TabularNNConfig(
                n_num_features=95, n_nan_features=89, plr_freq=4,
                depth=int(best_params["depth"]), width=int(best_params["width"]),
                dropout=float(best_params["dropout"]), n_members=int(n_members),
                multi_task=mt, loss_type=str(best_params["loss_type"]),
                lr=float(best_params["lr"]), weight_decay=float(best_params["weight_decay"]),
                epochs=int(init_epochs), days_per_batch=int(days_per_batch), seed=SEED,
            )
            model, tr_i = train_tabular_nn(gpu_ds, cfg, monitor_stage=f"{cell_name}_init")
            n3_sec_per_ep.append(float(tr_i["sec_per_epoch"]))
            if tr_i.get("monitor") and tr_i["monitor"].get("mean_gpu_util") is not None:
                n3_gpu_utils.append(float(tr_i["monitor"]["mean_gpu_util"]))
            del gpu_ds
        else:
            tr_idx, tr_w = select_train_indices(row_dates, led_use, elig, y_ok, f.t_k, replay_window, fc_start=FC_START_DEFAULT)
            xn_tr, xna_tr, _, _ = prepare_nn_inputs(np.asarray(X_feat[tr_idx], dtype=np.float32), x_mkt_all[tr_idx], num_mean=prev_mu, num_std=prev_sd, out_dtype=np.float16)
            y_tr = y_rank_mat[tr_idx] if mt else y_rank_mat[tr_idx, 1:2]
            gpu_ds = GPUDayPackedDataset(xn_tr, xna_tr, day_ids[tr_idx], y_tr, row_weights=tr_w, device="cuda")
            del xn_tr, xna_tr, y_tr

            # Identify newest-week day indices inside gpu_ds
            prev_tk_64 = np.datetime64(prev_tk, "D")
            is_new_row = led_use[tr_idx] >= prev_tk_64
            new_dids = np.unique(day_ids[tr_idx][is_new_row])
            new_day_pos = np.flatnonzero(np.isin(gpu_ds.day_ids_unique, new_dids))
            if len(new_day_pos) == 0:
                new_day_pos = np.arange(max(0, gpu_ds.n_days - 5), gpu_ds.n_days)

            cfg = TabularNNConfig(
                n_num_features=95, n_nan_features=89, plr_freq=4,
                depth=int(best_params["depth"]), width=int(best_params["width"]),
                dropout=float(best_params["dropout"]), n_members=int(n_members),
                multi_task=mt, loss_type=str(best_params["loss_type"]),
                lr=float(best_params["lr"]) * 0.25,  # gentle continual fine-tuning LR
                weight_decay=float(best_params["weight_decay"]),
                epochs=1, days_per_batch=max(2, int(days_per_batch)), seed=SEED + fi * 13,
            )
            model, tr_i = train_tabular_nn(
                gpu_ds, cfg,
                init_state_dict=prev_state,
                n_steps_override=int(n_steps_wk),
                new_day_indices=new_day_pos,
                new_replay_ratio=float(new_replay_ratio),
                monitor_stage=f"{cell_name}_wk1" if fi == 1 else None,
            )
            n3_sec_per_ep.append(float(tr_i["sec_per_epoch"]))
            if tr_i.get("monitor") and tr_i["monitor"].get("mean_gpu_util") is not None:
                n3_gpu_utils.append(float(tr_i["monitor"]["mean_gpu_util"]))
            del gpu_ds

        xn_pr, xna_pr, _, _ = prepare_nn_inputs(np.asarray(X_feat[pr_idx], dtype=np.float32), x_mkt_all[pr_idx], num_mean=prev_mu, num_std=prev_sd)
        preds_out[pos_map[pr_idx]] = predict_tabular_nn(model, xn_pr, xna_pr, device="cuda")
        prev_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        prev_tk = f.t_k
        del model, xn_pr, xna_pr
        torch.cuda.empty_cache()

        if (fi + 1) % 30 == 0 or (fi + 1) == len(folds):
            gc.collect()
            print(f"    [{cell_name}] week {fi+1:3d}/{len(folds)} (elapsed={time.perf_counter()-t0:.1f}s)", flush=True)

    if save_parquet:
        df_out = pl.DataFrame({
            "symbol": meta["symbol"][span_idx],
            "date": meta["date"][span_idx],
            "day_id": meta["day_id"][span_idx],
            "prediction": preds_out,
        })
        assert_max_date_le_2024(df_out, f"nnopt_{cell_name}")
        df_out.write_parquet(out_p, compression="zstd")

    info = {
        "cell": cell_name, "n_steps_wk": n_steps_wk, "new_replay_ratio": new_replay_ratio,
        "replay_window": replay_window, "n_members": n_members,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "mean_sec_per_epoch": round(float(np.mean(n3_sec_per_ep)), 2) if n3_sec_per_ep else None,
        "peak_vram_alloc_gib": round(float(torch.cuda.max_memory_allocated()) / (1024**3), 3),
        "peak_vram_reserved_gib": round(float(torch.cuda.max_memory_reserved()) / (1024**3), 3),
        "mean_gpu_util": round(float(np.mean(n3_gpu_utils)), 1) if n3_gpu_utils else None,
    }
    log_attempt("l7_nnopt_n_rungs", info, idea_id="I046", fits=len(folds), max_date_read=span_end)
    print(
        f"  [DONE {cell_name}] {len(folds)} wks in {info['elapsed_sec']:.1f}s | "
        f"VRAM alloc/res={info['peak_vram_alloc_gib']:.2f}/{info['peak_vram_reserved_gib']:.2f}GiB | "
        f"s/ep={info['mean_sec_per_epoch']} | gpu_util={info['mean_gpu_util']}%",
        flush=True,
    )
    return preds_out, info


def _run_n4_pretrain_l2sp(
    cell_name: str,
    ft_window: str,
    l2_sp_lambda: float,
    meta24: pl.DataFrame,
    X24: np.ndarray,
    xmkt24: np.ndarray,
    meta19: pl.DataFrame,
    X19: np.ndarray,
    xmkt19: np.ndarray,
    best_params: dict[str, Any],
    pre_epochs: int,
    ft_epochs: int,
    *,
    n_members: int = 8,
    days_per_batch: int = 2,
    span_start: dt.date = TEST_START,
    span_end: dt.date = TEST_END,
    save_parquet: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """N4: Pretrain on `2012..t_k` (2012–2019 with 27 intraday features masked + NaN indicator,
    plus `2020..t_k`), then fine-tune on last `ft_window` with L2-SP penalty toward pretrained weights."""
    out_p = PREDS_DIR / f"{cell_name}.parquet"
    rd24 = meta24["date"].to_numpy().astype("datetime64[D]")
    mt = bool(best_params["multi_task"])
    led24 = meta24["label_end_h10" if mt else "label_end_h5"].to_numpy().astype("datetime64[D]")
    el24 = meta24["eligible"].to_numpy().astype(bool)
    did24 = meta24["day_id"].to_numpy().astype(np.int32)
    y24_mat = np.column_stack([
        meta24["y_rank1"].to_numpy().astype(np.float32),
        meta24["y_rank5"].to_numpy().astype(np.float32),
        meta24["y_rank10"].to_numpy().astype(np.float32),
    ])
    yok24 = np.isfinite(y24_mat[:, 1])

    span_mask = (rd24 >= np.datetime64(span_start, "D")) & (rd24 <= np.datetime64(span_end, "D")) & el24
    span_idx = np.flatnonzero(span_mask)
    if save_parquet and out_p.exists():
        print(f"  [Skip cached] {cell_name}", flush=True)
        return pl.read_parquet(out_p)["prediction"].to_numpy().astype(np.float32), {"cell": cell_name, "cached": True}

    t0 = time.perf_counter()
    # Prepare 2012–2019 pretrain pool (strictly <= 2019-12-31, shift day_ids negative so no collision with 2020+!)
    y19_mat = np.column_stack([
        meta19["y_rank1"].to_numpy().astype(np.float32),
        meta19["y_rank5"].to_numpy().astype(np.float32),
        meta19["y_rank10"].to_numpy().astype(np.float32),
    ])
    ok19 = meta19["eligible"].to_numpy().astype(bool) & np.isfinite(y19_mat[:, 1]) & (meta19["date"].to_numpy() >= np.datetime64("2012-01-01"))
    idx19 = np.flatnonzero(ok19)
    # Use every 2nd day of 2012–2019 if > 3.5M rows so 2012..t_k fits cleanly inside 8 GiB VRAM (< 3.5 GiB FP16)!
    did19_raw = meta19["day_id"].to_numpy().astype(np.int32)[idx19]
    sub19 = (did19_raw % 2) == 0
    idx19 = idx19[sub19]
    did19 = (did19_raw[sub19] - 100_000).astype(np.int32)
    X19_sub = np.asarray(X19[idx19], dtype=np.float32)
    xmkt19_sub = xmkt19[idx19]
    y19_sub = y19_mat[idx19] if mt else y19_mat[idx19, 1:2]
    print(f"  [{cell_name}] Loaded 2012–2019 pretrain pool (alt-days for 8GiB VRAM fit): {len(idx19):,} rows", flush=True)

    folds = build_refit_schedule(np.unique(rd24), span_start, span_end, step="monthly")
    pos_map = np.full(len(meta24), -1, dtype=np.int32)
    pos_map[span_idx] = np.arange(len(span_idx), dtype=np.int32)
    preds_out = np.full(len(span_idx), np.nan, dtype=np.float32)

    pre_state: dict[str, torch.Tensor] | None = None
    pre_mu: np.ndarray | None = None
    pre_sd: np.ndarray | None = None

    ckpt_n4 = PREDS_DIR / f"_ckpt_{cell_name}.pt"
    if save_parquet and ckpt_n4.exists():
        ck = torch.load(ckpt_n4, map_location="cpu", weights_only=False)
        preds_out = ck["preds_out"].astype(np.float32)
        pre_state = ck["pre_state"]
        pre_mu = ck["pre_mu"]
        pre_sd = ck["pre_sd"]
        start_fi = int(ck["next_fi"])
        print(f"  [Resume ckpt {cell_name}] from refit {start_fi}/{len(folds)}", flush=True)
    else:
        start_fi = 0

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    n4_sec_per_ep: list[float] = []
    n4_gpu_utils: list[float] = []

    # Refresh 2012..t_k pretrain weights semi-annually (every 6 months, strictly < t_k!) and fine-tune monthly with L2-SP!
    for fi in range(start_fi, len(folds)):
        f = folds[fi]
        if pre_state is None or (fi % 6 == 0):
            tr_exp, _ = select_train_indices(rd24, led24, el24, yok24, f.t_k, "expanding", fc_start=FC_START_DEFAULT)
            X_pre_comb = np.vstack([X19_sub, np.asarray(X24[tr_exp], dtype=np.float32)])
            xm_pre_comb = np.vstack([xmkt19_sub, xmkt24[tr_exp]])
            y_pre_comb = np.vstack([y19_sub, y24_mat[tr_exp] if mt else y24_mat[tr_exp, 1:2]])
            did_pre = np.concatenate([did19, did24[tr_exp]])

            xn_p, xna_p, pre_mu, pre_sd = prepare_nn_inputs(X_pre_comb, xm_pre_comb, fit_stats=True, out_dtype=np.float16)
            del X_pre_comb, xm_pre_comb
            gc.collect()
            gpu_pre = GPUDayPackedDataset(xn_p, xna_p, did_pre, y_pre_comb, device="cuda")
            del xn_p, xna_p, y_pre_comb, did_pre
            gc.collect()

            cfg_pre = TabularNNConfig(
                n_num_features=95, n_nan_features=89, plr_freq=4,
                depth=int(best_params["depth"]), width=int(best_params["width"]),
                dropout=float(best_params["dropout"]), n_members=int(n_members),
                multi_task=mt, loss_type=str(best_params["loss_type"]),
                lr=float(best_params["lr"]), weight_decay=float(best_params["weight_decay"]),
                epochs=int(pre_epochs), days_per_batch=max(1, int(days_per_batch)), seed=SEED + fi,
            )
            m_pre, tr_p = train_tabular_nn(gpu_pre, cfg_pre, monitor_stage=f"{cell_name}_pre{fi}" if fi == start_fi else None)
            if tr_p.get("monitor") and tr_p["monitor"].get("mean_gpu_util") is not None:
                n4_gpu_utils.append(float(tr_p["monitor"]["mean_gpu_util"]))
            pre_state = {k: v.detach().cpu().clone() for k, v in m_pre.state_dict().items()}
            del gpu_pre, m_pre
            torch.cuda.empty_cache()
            gc.collect()

        # Monthly L2-SP fine-tuning on last `ft_window`!
        tr_ft, tr_w = select_train_indices(rd24, led24, el24, yok24, f.t_k, ft_window, fc_start=FC_START_DEFAULT)
        pr_idx = select_pred_indices(rd24, el24, f.t_k, f.t_next)
        xn_ft, xna_ft, _, _ = prepare_nn_inputs(np.asarray(X24[tr_ft], dtype=np.float32), xmkt24[tr_ft], num_mean=pre_mu, num_std=pre_sd, out_dtype=np.float16)
        xn_pr, xna_pr, _, _ = prepare_nn_inputs(np.asarray(X24[pr_idx], dtype=np.float32), xmkt24[pr_idx], num_mean=pre_mu, num_std=pre_sd, out_dtype=np.float16)
        y_ft = y24_mat[tr_ft] if mt else y24_mat[tr_ft, 1:2]
        gpu_ft = GPUDayPackedDataset(xn_ft, xna_ft, did24[tr_ft], y_ft, row_weights=tr_w, device="cuda")
        del xn_ft, xna_ft, y_ft
        gc.collect()

        cfg_ft = TabularNNConfig(
            n_num_features=95, n_nan_features=89, plr_freq=4,
            depth=int(best_params["depth"]), width=int(best_params["width"]),
            dropout=float(best_params["dropout"]), n_members=int(n_members),
            multi_task=mt, loss_type=str(best_params["loss_type"]),
            lr=float(best_params["lr"]) * 0.30,
            weight_decay=0.0,  # L2-SP replaces standard weight decay toward 0!
            l2_sp_lambda=float(l2_sp_lambda),
            epochs=int(ft_epochs), days_per_batch=max(1, int(days_per_batch)), seed=SEED + 500 + fi,
        )
        m_ft, tr_f = train_tabular_nn(gpu_ft, cfg_ft, init_state_dict=pre_state, pretrained_ref_state=pre_state, monitor_stage=f"{cell_name}_ft{fi}" if fi == start_fi else None)
        n4_sec_per_ep.append(float(tr_f["sec_per_epoch"]))
        if tr_f.get("monitor") and tr_f["monitor"].get("mean_gpu_util") is not None:
            n4_gpu_utils.append(float(tr_f["monitor"]["mean_gpu_util"]))
        preds_out[pos_map[pr_idx]] = predict_tabular_nn(m_ft, xn_pr, xna_pr, device="cuda")
        del gpu_ft, m_ft, xn_pr, xna_pr
        torch.cuda.empty_cache()

        if save_parquet:
            tmp_n4 = PREDS_DIR / f"_ckpt_{cell_name}.tmp.pt"
            torch.save({"preds_out": preds_out, "pre_state": pre_state, "pre_mu": pre_mu, "pre_sd": pre_sd, "next_fi": fi + 1}, tmp_n4)
            tmp_n4.replace(ckpt_n4)

        if (fi + 1) % 6 == 0 or (fi + 1) == len(folds):
            gc.collect()
            alloc_g = torch.cuda.max_memory_allocated() / (1024**3)
            res_g = torch.cuda.max_memory_reserved() / (1024**3)
            print(f"    [{cell_name}] refit {fi+1:2d}/{len(folds)} (elapsed={time.perf_counter()-t0:.1f}s, VRAM={alloc_g:.2f}/{res_g:.2f}GiB, RSS={tree_rss_gib():.2f}GiB)", flush=True)

    del X19_sub, xmkt19_sub, y19_sub, pre_state
    gc.collect()

    if save_parquet:
        df_out = pl.DataFrame({
            "symbol": meta24["symbol"][span_idx],
            "date": meta24["date"][span_idx],
            "day_id": meta24["day_id"][span_idx],
            "prediction": preds_out,
        })
        assert_max_date_le_2024(df_out, f"nnopt_{cell_name}")
        df_out.write_parquet(out_p, compression="zstd")
        if ckpt_n4.exists():
            ckpt_n4.unlink()

    info = {
        "cell": cell_name, "ft_window": ft_window, "l2_sp_lambda": l2_sp_lambda, "n_members": n_members,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "mean_sec_per_epoch": round(float(np.mean(n4_sec_per_ep)), 2) if n4_sec_per_ep else None,
        "peak_vram_alloc_gib": round(float(torch.cuda.max_memory_allocated()) / (1024**3), 3),
        "peak_vram_reserved_gib": round(float(torch.cuda.max_memory_reserved()) / (1024**3), 3),
        "mean_gpu_util": round(float(np.mean(n4_gpu_utils)), 1) if n4_gpu_utils else None,
    }
    log_attempt("l7_nnopt_n_rungs", info, idea_id="I046", fits=len(folds), max_date_read=span_end)
    print(
        f"  [DONE {cell_name}] {len(folds)} refits in {info['elapsed_sec']:.1f}s | "
        f"VRAM alloc/res={info['peak_vram_alloc_gib']:.2f}/{info['peak_vram_reserved_gib']:.2f}GiB | "
        f"s/ep={info['mean_sec_per_epoch']} | gpu_util={info['mean_gpu_util']}%",
        flush=True,
    )
    return preds_out, info


def run_all_n_rungs() -> dict[str, Any]:
    assert torch.cuda.is_available(), "CUDA GPU required!"
    # Hard-cap CUDA allocator at 78% (~6.24 GiB on 8 GiB RTX 4060) to prevent Windows WDDM shared-RAM spill!
    torch.cuda.set_per_process_memory_fraction(0.78, 0)
    t0 = time.perf_counter()
    PREDS_DIR.mkdir(parents=True, exist_ok=True)
    n1_sel = json.loads(N1_SEL_JSON.read_text(encoding="utf-8"))
    best_params = n1_sel["best_params"]
    frozen_epochs = n1_sel["frozen_epochs"]
    input_mode = n1_sel["chosen_input_mode"]
    dpb_n2 = int(n1_sel["n2_selection_span"]["days_per_batch_n2"])

    ds24 = build_or_load_2020_2024_cache()
    meta24 = ds24["meta"]
    mkt24 = ds24["mkt_state"]
    X24 = ds24["x_raw"] if input_mode == "raw" else ds24["x_rg"]
    xmkt24 = meta24.select("date").join(mkt24, on="date", how="left", maintain_order="left").select(MKT_STATE_COLS).to_numpy().astype(np.float32)

    rd24 = meta24["date"].to_numpy().astype("datetime64[D]")
    mt = bool(best_params["multi_task"])
    led24 = meta24["label_end_h10" if mt else "label_end_h5"].to_numpy().astype("datetime64[D]")
    el24 = meta24["eligible"].to_numpy().astype(bool)
    did24 = meta24["day_id"].to_numpy().astype(np.int32)
    y24_mat = np.column_stack([
        meta24["y_rank1"].to_numpy().astype(np.float32),
        meta24["y_rank5"].to_numpy().astype(np.float32),
        meta24["y_rank10"].to_numpy().astype(np.float32),
    ])
    y_raw5 = meta24["hold_resid5"].to_numpy().astype(np.float64)

    sel_mask = (rd24 >= np.datetime64(SEL_START, "D")) & (rd24 <= np.datetime64(SEL_END, "D")) & el24
    sel_idx = np.flatnonzero(sel_mask)

    def _sel_ic(p_arr: np.ndarray) -> float:
        ok = np.isfinite(p_arr) & np.isfinite(y_raw5[sel_idx])
        return float(daily_ic(did24[sel_idx][ok], p_arr[ok], y_raw5[sel_idx][ok])["ic"].mean())

    # ------------------------------------------------------------------
    # Compute Cap Check (§6): project N-surface wall time and apply fallback order if > 6.0h
    # Measured from n1_select.py on RTX 4060 (w512 d2: K1=6.5s/ep at 3.5M rows; K8 dpb=1=55s/ep at 3.5M rows)
    # ------------------------------------------------------------------
    ep_exp = int(frozen_epochs["expanding"])
    sec_per_ep_k1 = 3.6 if best_params["width"] == 256 else 6.5
    sec_per_ep_k8 = 26.0 if best_params["width"] == 256 else 55.0
    sec_exp_k1 = sec_per_ep_k1 * ep_exp
    proj_n1_monthly_hr = 36 * (2 * 0.45 + 0.55 + 0.85 + 4.0) * sec_exp_k1 / 3600.0
    proj_n1_weekly_hr = 152 * (0.45 + 0.55 + 1.0) * sec_exp_k1 / 3600.0
    # At dpb=1, 2 epochs on expanding (~800 days) = 1,600 optimizer steps (>2.5x N1's 600 steps at dpb=8!)
    ep_n2_exp = 2 if best_params["width"] == 512 else min(ep_exp, 4)
    proj_n2_exp_hr = 36 * 3 * (ep_n2_exp * sec_per_ep_k8) / 3600.0
    proj_total_hr = proj_n1_monthly_hr + proj_n1_weekly_hr + proj_n2_exp_hr

    # Pre-declared §6 fallback order: (1) drop weekly N1 cells first, (2) drop exp_hl12, (3) drop W=12m NN
    fallback_applied: list[str] = []
    run_n1_weekly = True
    run_n1_hl12 = True
    run_n1_12m = True
    if proj_total_hr > 6.0:
        run_n1_weekly = False
        fallback_applied.append("DROP_N1_WEEKLY_CELLS")
        proj_total_hr -= proj_n1_weekly_hr
    if proj_total_hr > 6.0:
        run_n1_hl12 = False
        fallback_applied.append("DROP_N1_HL12")
        proj_total_hr -= 36 * sec_exp_k1 / 3600.0
    if proj_total_hr > 6.0:
        run_n1_12m = False
        fallback_applied.append("DROP_N1_12M")
        proj_total_hr -= 36 * 0.85 * sec_exp_k1 / 3600.0

    print(
        f"[N-Rungs Budget] width={best_params['width']} depth={best_params['depth']} ep_exp={ep_exp} ep_n2_exp={ep_n2_exp} | "
        f"N1_monthly={proj_n1_monthly_hr:.2f}h, N1_weekly={proj_n1_weekly_hr:.2f}h, N2_exp={proj_n2_exp_hr:.2f}h, "
        f"post_fallback={proj_total_hr:.2f}h | fallback={fallback_applied or ['NONE']}",
        flush=True,
    )

    # 1. Selection-span tuning for N3 & N4 (load from n3_n4_sel_cache.json if already run!)
    sel_cache_p = RESULTS_DIR / "n3_n4_sel_cache.json"
    if sel_cache_p.exists():
        sc = json.loads(sel_cache_p.read_text(encoding="utf-8"))
        n3_sel_scores = sc["n3_sel_scores"]
        best_n3_key = sc["best_n3_key"]
        best_n3_cfg = n3_sel_scores[best_n3_key]
        n4_sel_scores = sc["n4_sel_scores"]
        best_n4_key = sc["best_n4_key"]
        best_n4_cfg = n4_sel_scores[best_n4_key]
        print(f"\n[N-Rungs] 1/4 Loaded cached N3/N4 selection: N3={best_n3_key} ({best_n3_cfg['ic']:.5f}), N4={best_n4_key} ({best_n4_cfg['ic']:.5f})", flush=True)
    else:
        print("\n[N-Rungs] 1/4 Selection-span check (2021-07..2021-12) for N3 & N4...", flush=True)
        n3_sel_scores = {}
        for ratio_lbl, ratio_val, n_st in [("1:1_s20", 0.50, 20), ("1:4_s20", 0.20, 20), ("1:4_s40", 0.20, 40)]:
            p_s, _ = _run_n3_video_mode(
                f"N3_sel_{ratio_lbl}", meta24, X24, xmkt24, rd24, led24, el24, did24, y24_mat,
                best_params, init_epochs=ep_n2_exp, n_steps_wk=n_st, new_replay_ratio=ratio_val,
                replay_window="expanding", n_members=8, days_per_batch=dpb_n2,
                span_start=SEL_START, span_end=SEL_END, save_parquet=False,
            )
            n3_sel_scores[ratio_lbl] = {"ic": round(_sel_ic(p_s), 6), "ratio": ratio_val, "steps": n_st}
            print(f"  [Sel N3 {ratio_lbl}] IC_all={n3_sel_scores[ratio_lbl]['ic']:.5f}", flush=True)
        best_n3_key = max(n3_sel_scores, key=lambda k: n3_sel_scores[k]["ic"])
        best_n3_cfg = n3_sel_scores[best_n3_key]

        ds19_tmp = build_or_load_2011_2019_pretrain_cache()
        meta19_tmp = ds19_tmp["meta"]
        X19_tmp = ds19_tmp["x_raw"] if input_mode == "raw" else ds19_tmp["x_rg"]
        xmkt19_tmp = meta19_tmp.select("date").join(ds19_tmp["mkt_state"], on="date", how="left", maintain_order="left").select(MKT_STATE_COLS).to_numpy().astype(np.float32)

        n4_sel_scores = {}
        for lam_lbl, lam_val in [("lam_small_1e-4", 1e-4), ("lam_large_1e-2", 1e-2)]:
            for ft_w in ("6m", "expanding"):
                key = f"{ft_w}_{lam_lbl}"
                p_s, _ = _run_n4_pretrain_l2sp(
                    f"N4_sel_{key}", ft_w, lam_val, meta24, X24, xmkt24, meta19_tmp, X19_tmp, xmkt19_tmp,
                    best_params, pre_epochs=2, ft_epochs=2, n_members=8, days_per_batch=dpb_n2,
                    span_start=SEL_START, span_end=SEL_END, save_parquet=False,
                )
                n4_sel_scores[key] = {"ic": round(_sel_ic(p_s), 6), "ft_window": ft_w, "l2_sp_lambda": lam_val}
                print(f"  [Sel N4 {key:24s}] IC_all={n4_sel_scores[key]['ic']:.5f}", flush=True)
        del ds19_tmp, meta19_tmp, X19_tmp, xmkt19_tmp
        gc.collect()
        best_n4_key = max(n4_sel_scores, key=lambda k: n4_sel_scores[k]["ic"])
        best_n4_cfg = n4_sel_scores[best_n4_key]
        sel_cache_p.write_text(json.dumps({"n3_sel_scores": n3_sel_scores, "best_n3_key": best_n3_key, "n4_sel_scores": n4_sel_scores, "best_n4_key": best_n4_key}, indent=2), encoding="utf-8")

    # Pick overall best N rung STRICTLY on selection span (N2, N3, N4 for P1!)
    sel_n_ladder = {
        "N2_expanding_M": float(n1_sel["n2_selection_span"]["ic_all"]),
        "N3_video_W": float(best_n3_cfg["ic"]),
        f"N4_pre_{best_n4_cfg['ft_window']}_M": float(best_n4_cfg["ic"]),
    }
    best_n_rung = max(sel_n_ladder, key=lambda k: sel_n_ladder[k])
    print(f"\n[N-Rungs Selection Winner] {best_n_rung} (sel ICs: { {k: round(v, 5) for k, v in sel_n_ladder.items()} })", flush=True)

    # 2. Run N1 W x S surface on test span (2022–2024)
    print("\n[N-Rungs] 2/4 Running N1 W x S surface on 2022–2024...", flush=True)
    n1_cells: list[tuple[str, str, str]] = [
        ("N1_3m_M", "3m", "monthly"),
        ("N1_6m_M", "6m", "monthly"),
        ("N1_expanding_M", "expanding", "monthly"),
        ("N1_exp_hl3_M", "exp_hl3", "monthly"),
        ("N1_exp_hl6_M", "exp_hl6", "monthly"),
        ("N1_stale_3m_12m_M", "stale_3m_12m", "monthly"),
    ]
    if run_n1_12m:
        n1_cells.insert(2, ("N1_12m_M", "12m", "monthly"))
    if run_n1_hl12:
        n1_cells.append(("N1_exp_hl12_M", "exp_hl12", "monthly"))
    if run_n1_weekly:
        n1_cells.extend([("N1_3m_W", "3m", "weekly"), ("N1_6m_W", "6m", "weekly"), ("N1_expanding_W", "expanding", "weekly")])

    run_infos: dict[str, Any] = {}
    for cname, win, step in n1_cells:
        _, info = _train_nn_cell(
            cname, win, step, meta24, X24, xmkt24, rd24, led24, el24, did24, y24_mat,
            best_params, int(frozen_epochs[win]), n_members=1, seeds=(SEED,), days_per_batch=8,
        )
        run_infos[cname] = info

    # 3. Run N2 (TabM K=8 x 3 seeds) on expanding (M), 3m (M), and 6m (M)
    print("\n[N-Rungs] 3/4 Running N2 (TabM K=8 x 3 seeds) on expanding, 3m, 6m...", flush=True)
    for cname, win, ep_use in [
        ("N2_expanding_M", "expanding", ep_n2_exp),
        ("N2_3m_M", "3m", min(int(frozen_epochs["3m"]), 8)),
        ("N2_6m_M", "6m", min(int(frozen_epochs["6m"]), 5)),
    ]:
        _, info = _train_nn_cell(
            cname, win, "monthly", meta24, X24, xmkt24, rd24, led24, el24, did24, y24_mat,
            best_params, ep_use, n_members=8, seeds=N2_SEEDS, days_per_batch=dpb_n2,
        )
        run_infos[cname] = info

    # 4. Run N3 (weekly warm-start video mode) & N4 (2012..t_k pretrain + L2-SP fine-tune) on 2022–2024
    print("\n[N-Rungs] 4/4 Running N3 (weekly video mode) and N4 (2012..t_k pretrain + L2-SP)...", flush=True)
    _, run_infos["N3_video_W"] = _run_n3_video_mode(
        "N3_video_W", meta24, X24, xmkt24, rd24, led24, el24, did24, y24_mat,
        best_params, init_epochs=ep_n2_exp, n_steps_wk=int(best_n3_cfg["steps"]),
        new_replay_ratio=float(best_n3_cfg["ratio"]), replay_window="expanding",
        n_members=8, days_per_batch=dpb_n2, span_start=TEST_START, span_end=TEST_END, save_parquet=True,
    )

    # Load 2011–2019 pretrain cache ONLY now (keeps RSS low during N2 & N3!)
    gc.collect()
    ds19 = build_or_load_2011_2019_pretrain_cache()
    meta19 = ds19["meta"]
    X19 = ds19["x_raw"] if input_mode == "raw" else ds19["x_rg"]
    xmkt19 = meta19.select("date").join(ds19["mkt_state"], on="date", how="left", maintain_order="left").select(MKT_STATE_COLS).to_numpy().astype(np.float32)
    n4_name = f"N4_pre_{best_n4_cfg['ft_window']}_M"
    _, run_infos[n4_name] = _run_n4_pretrain_l2sp(
        n4_name, str(best_n4_cfg["ft_window"]), float(best_n4_cfg["l2_sp_lambda"]),
        meta24, X24, xmkt24, meta19, X19, xmkt19,
        best_params, pre_epochs=2, ft_epochs=2, n_members=8, days_per_batch=dpb_n2,
        span_start=TEST_START, span_end=TEST_END, save_parquet=True,
    )

    out = {
        "selection_n_ladder_ic": sel_n_ladder,
        "best_n_rung_on_selection": best_n_rung,
        "n3_selection": {"scores": n3_sel_scores, "winner": best_n3_key, "cfg": best_n3_cfg},
        "n4_selection": {"scores": n4_sel_scores, "winner": best_n4_key, "cfg": best_n4_cfg},
        "compute_cap_6h_fallback": fallback_applied or ["NONE"],
        "run_infos": run_infos,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    N_RUNGS_JSON.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print(f"[N-Rungs DONE] Saved {N_RUNGS_JSON} in {out['elapsed_sec']/60.0:.1f} min.", flush=True)
    return out


if __name__ == "__main__":
    run_all_n_rungs()
