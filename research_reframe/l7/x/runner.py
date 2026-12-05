"""End-to-end CLI orchestrator for L7 Module X.

Stages (`--stage`):
- `profile`:  10-step GPU profile for G0, G1, G1b, G2 on Fold 2025 + runtime estimation & budget rule.
- `controls`: Fold 2025 synthetic Positive Controls (a) & (b) + Negative Control (G2 shuffled).
              Gates real runs: refuses to proceed if pipeline_valid == False.
- `train`:    3-fold (2023/2024/2025) x 4 models (G0/G1/G1b/G2) x N seeds training & inference.
- `stack`:    4-block temporal cross-fitting for G2 + LightGBM stack(G2, C1_POS) + full evaluation & REPORT.md.
- `eval`:     Re-run evaluation and regenerate REPORT.md from saved predictions.
- `all`:      Run profile -> controls -> (verify gate) -> train -> stack -> eval.
"""
from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import gc
import json
import time
from typing import Any

import numpy as np
import polars as pl
import torch

from ...l5.img.data import load_dense_panel
from ...l5.img.stage_a_pos import compute_pos_features_dense
from ...ranking_v2 import daily_ic
from .config import (
    CKPT_DIR,
    CROSSFIT_BLOCKS,
    DAYS_PER_BATCH,
    FOLDS,
    MAX_ALLOWED_DATE,
    MAX_EPOCHS,
    MAX_RUNTIME_HOURS,
    MODELS,
    PATIENCE,
    PC_MAX_EPOCHS,
    PC_PATIENCE,
    PC_SEEDS,
    PRED_DIR,
    RESULTS_DIR,
    SEEDS,
)
from .data import build_fold_dataset, compute_internal_es_split
from .eval_stack import evaluate_all_results, run_crossfit_stack_fold
from .positive_controls import run_positive_and_negative_controls
from .reporting import write_report
from .train_engine import (
    GPUFoldCache,
    configure_torch,
    daily_rank_ensemble,
    extract_valid_ref_predictions,
    fit_model_seed,
    log_x_attempt,
    predict_days_flat,
    profile_model_10steps,
)


def log_governance_override_once() -> None:
    marker = RESULTS_DIR / ".override_logged"
    if marker.exists():
        return
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    log_x_attempt(
        dict(
            stage="governance_override",
            status="registered",
            override_of="L6_SYNTHESIS_v1.0.md Ruling 10 (R3 after R2)",
            amendment_of="L5_ROUND1_SYNTHESIS.md §7",
            reason="User-requested I012 execution per L7_SYNTHESIS_v1.0.md Ruling 4 & 7; adds G1b, PC-(b) pair lead-lag, internal purged 10% ES, per-day rank-Gaussian + frozen market CS means/stds, exact C1_POS row matching.",
        )
    )
    marker.write_text("logged\n", encoding="utf-8")


def run_profile_gate() -> dict[str, Any]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    log_governance_override_once()
    device = configure_torch()
    t0 = time.perf_counter()

    panel = load_dense_panel(MAX_ALLOWED_DATE)
    pos_dense = compute_pos_features_dense(panel)
    ds_2025 = build_fold_dataset(2025, dense_panel=panel, pos_dense=pos_dense)
    del panel, pos_dense
    gc.collect()

    fit_idx, es_idx, es_info = compute_internal_es_split(ds_2025)
    val_idx = np.flatnonzero(ds_2025.day_is_valid)
    gpu_cache = GPUFoldCache(ds_2025, device=device) if device.type == "cuda" else None

    profiles = []
    for m_name in MODELS:
        p = profile_model_10steps(
            m_name, ds_2025, fit_idx, es_idx, val_idx, device=device, n_steps=10, days_per_batch=DAYS_PER_BATCH,
            gpu_cache=gpu_cache,
        )
        profiles.append(p)
        print(
            f"[PROFILE {m_name:<3s}] params={p['n_params']:,} | "
            f"s/ep={p['est_total_sec_per_epoch']:.2f}s (tr={p['est_train_sec_per_epoch']:.2f}s es={p['est_es_sec_per_epoch']:.2f}s) | "
            f"val_inf={p['est_val_infer_sec']:.2f}s | "
            f"gpu_tr={p['train_gpu_util_mean_pct']:.1f}% gpu_inf={p['infer_gpu_util_mean_pct']:.1f}% | "
            f"VRAM={p['peak_vram_reserved_gib']:.2f}G RSS={p['peak_rss_gib']:.2f}G",
            flush=True,
        )

    # Estimate total runtime conservatively (assuming 22 epochs average before ES triggers, fold scale factor 2.25x Fold 2025 across 3 folds: 0.50 + 0.75 + 1.00 = 2.25)
    avg_ep_assumed = min(22.0, float(MAX_EPOCHS))
    fold_scale_sum = 0.50 + 0.75 + 1.00  # Folds 2023, 2024, 2025 relative to Fold 2025
    by_model = {p["model"]: p for p in profiles}

    # Controls: 2 PCs x 4 models x len(PC_SEEDS) x ~20 epochs + 1 NegCtrl x G2 x len(PC_SEEDS) x ~12 epochs
    ctrl_sec = sum(
        2 * len(PC_SEEDS) * (20.0 * by_model[m]["est_total_sec_per_epoch"] + by_model[m]["est_val_infer_sec"])
        for m in MODELS
    ) + len(PC_SEEDS) * (12.0 * by_model["G2"]["est_total_sec_per_epoch"] + by_model["G2"]["est_val_infer_sec"])

    # Main 3-fold x 4 models x 5 seeds
    main_sec_full = sum(
        fold_scale_sum * len(SEEDS) * (avg_ep_assumed * by_model[m]["est_total_sec_per_epoch"] + by_model[m]["est_val_infer_sec"])
        for m in MODELS
    )

    # 4-block cross-fitting for G2: 4 blocks x 0.75 training days x 3 folds x 5 seeds + ~2 min LightGBM
    cf_sec_full = (
        CROSSFIT_BLOCKS
        * 0.75
        * fold_scale_sum
        * len(SEEDS)
        * (avg_ep_assumed * by_model["G2"]["est_total_sec_per_epoch"] + by_model["G2"]["est_val_infer_sec"])
        + 180.0
    )

    est_total_hours = (ctrl_sec + main_sec_full + cf_sec_full) / 3600.0

    # Pre-declared runtime reduction rule if estimated total > 12h
    selected_seeds = list(SEEDS)
    selected_max_epochs = MAX_EPOCHS
    selected_patience = PATIENCE
    if est_total_hours <= MAX_RUNTIME_HOURS:
        decision = "KEEP_FULL_BUDGET (5 seeds, 40 max epochs, patience 7)"
    else:
        selected_max_epochs = 25
        selected_patience = 5
        scaled_hours = (ctrl_sec + (main_sec_full + cf_sec_full) * (15.0 / avg_ep_assumed)) / 3600.0
        if scaled_hours <= MAX_RUNTIME_HOURS:
            decision = f"REDUCE_EPOCHS (max_epochs=25, patience=5, 5 seeds; est={scaled_hours:.2f}h)"
        else:
            selected_seeds = list(SEEDS[:3])
            scaled_hours_3s = (ctrl_sec + (main_sec_full + cf_sec_full) * (15.0 / avg_ep_assumed) * (3.0 / 5.0)) / 3600.0
            decision = f"REDUCE_EPOCHS_AND_SEEDS (max_epochs=25, patience=5, 3 seeds; est={scaled_hours_3s:.2f}h)"

    out = dict(
        gpu_name=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        fold_profiled=2025,
        days_per_batch=DAYS_PER_BATCH,
        max_runtime_hours=MAX_RUNTIME_HOURS,
        profiles=profiles,
        es_split_info=es_info,
        est_controls_min=ctrl_sec / 60.0,
        est_main_min=main_sec_full / 60.0,
        est_crossfit_min=cf_sec_full / 60.0,
        est_total_hours=est_total_hours,
        schedule_decision=decision,
        selected_seeds=selected_seeds,
        selected_max_epochs=selected_max_epochs,
        selected_patience=selected_patience,
        elapsed_seconds=time.perf_counter() - t0,
    )
    (RESULTS_DIR / "profile_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    write_report()
    print(
        f"\n[PROFILE GATE] Estimated total runtime = {est_total_hours:.2f}h "
        f"(controls={ctrl_sec/60:.1f}m, main={main_sec_full/60:.1f}m, cf={cf_sec_full/60:.1f}m) -> {decision}",
        flush=True,
    )
    return out


def _load_schedule() -> tuple[tuple[int, ...], int, int]:
    prof_path = RESULTS_DIR / "profile_summary.json"
    if prof_path.exists():
        p = json.loads(prof_path.read_text(encoding="utf-8"))
        return tuple(p["selected_seeds"]), int(p["selected_max_epochs"]), int(p["selected_patience"])
    return SEEDS, MAX_EPOCHS, PATIENCE


def run_controls_stage() -> dict[str, Any]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    log_governance_override_once()
    device = configure_torch()
    panel = load_dense_panel(MAX_ALLOWED_DATE)
    pos_dense = compute_pos_features_dense(panel)
    ds_2025 = build_fold_dataset(2025, dense_panel=panel, pos_dense=pos_dense)
    del panel, pos_dense
    gc.collect()

    res = run_positive_and_negative_controls(
        ds_2025, device=device, seeds=PC_SEEDS, max_epochs=PC_MAX_EPOCHS, patience=PC_PATIENCE
    )
    write_report()
    vg = res["validity_gate"]
    print(
        f"\n[CONTROLS GATE] pipeline_valid={vg['pipeline_valid']} "
        f"(pc_a={vg['pc_a_pass']}, pc_b={vg['pc_b_pass']}, negctrl={vg['negctrl_pass']})",
        flush=True,
    )
    return res


def run_train_and_stack(run_stack: bool = True) -> dict[str, Any]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    log_governance_override_once()

    # Enforce controls validity gate BEFORE real folds
    ctrl_path = RESULTS_DIR / "controls_summary.json"
    if not ctrl_path.exists():
        raise RuntimeError("Positive controls must be run and verified before training real folds!")
    ctrl = json.loads(ctrl_path.read_text(encoding="utf-8"))
    if not ctrl["validity_gate"]["pipeline_valid"]:
        raise RuntimeError(
            f"Pipeline validity gate FAILED ({ctrl['validity_gate']}); halting before real folds!"
        )

    seeds_used, max_epochs, patience = _load_schedule()
    device = configure_torch()

    panel = load_dense_panel(MAX_ALLOWED_DATE)
    pos_dense = compute_pos_features_dense(panel)

    dmeta_path = RESULTS_DIR / "dataset_meta.json"
    dmeta: dict[str, Any] = json.loads(dmeta_path.read_text(encoding="utf-8")) if dmeta_path.exists() else {}

    for fold_year in FOLDS:
        need_main = any(
            not ((PRED_DIR / f"fold{fold_year}_{m}_val.parquet").exists() and (PRED_DIR / f"fold{fold_year}_{m}_val.json").exists())
            for m in MODELS
        )
        need_stack = run_stack and not (
            (PRED_DIR / f"fold{fold_year}_STACK_G2_C1POS.parquet").exists()
            and (PRED_DIR / f"fold{fold_year}_STACK_G2_C1POS.json").exists()
        )
        if not need_main and not need_stack and str(fold_year) in dmeta:
            print(f"[FOLD {fold_year}] All predictions already exist; skipping.", flush=True)
            continue

        print(f"\n================ FOLD {fold_year} (val={fold_year-1}) ================", flush=True)
        ds = build_fold_dataset(fold_year, dense_panel=panel, pos_dense=pos_dense)
        fit_idx, es_idx, es_info = compute_internal_es_split(ds)
        val_idx = np.flatnonzero(ds.day_is_valid)
        va_days = ds.va_keys["day_id"].to_numpy()
        gpu_cache = GPUFoldCache(ds, device=device) if device.type == "cuda" else None

        dmeta[str(fold_year)] = dict(
            fold_year=fold_year,
            val_year=fold_year - 1,
            n_days=ds.n_days,
            n_rows=ds.n_rows,
            n_sw_embeddings=ds.n_sw_embeddings,
            es_split_info=es_info,
            sw_era_stats=ds.sw_era_stats,
            scaler_stats=ds.scaler_stats,
        )
        dmeta_path.write_text(json.dumps(dmeta, indent=2), encoding="utf-8")

        for m_name in MODELS:
            pred_path = PRED_DIR / f"fold{fold_year}_{m_name}_val.parquet"
            meta_path = PRED_DIR / f"fold{fold_year}_{m_name}_val.json"
            if pred_path.exists() and meta_path.exists():
                print(f"[SKIP] {pred_path.name}", flush=True)
                continue

            seed_preds = np.empty((len(seeds_used), ds.n_va_ref_rows), dtype=np.float32)
            seed_metas: list[dict[str, Any]] = []
            for s_i, seed in enumerate(seeds_used):
                ckpt_dir = CKPT_DIR / m_name / f"fold{fold_year}" / f"seed_{s_i}"
                s_cache = ckpt_dir / "va_pred.npy"
                done_json = ckpt_dir / "done.json"
                if s_cache.exists() and done_json.exists():
                    seed_preds[s_i] = np.load(s_cache)
                    seed_metas.append(json.loads(done_json.read_text(encoding="utf-8")))
                    continue
                model, s_meta = fit_model_seed(
                    model_name=m_name,
                    ds=ds,
                    fit_day_indices=fit_idx,
                    es_day_indices=es_idx,
                    seed=seed,
                    device=device,
                    ckpt_dir=ckpt_dir,
                    extra_log=dict(stage="main_train", group=m_name, seed_index=s_i),
                    max_epochs=max_epochs,
                    patience=patience,
                    keep_best_weights=False,
                    gpu_cache=gpu_cache,
                )
                p_full, inf_sec = predict_days_flat(model, ds, val_idx, device=device, gpu_cache=gpu_cache)
                p_va = extract_valid_ref_predictions(ds, p_full)
                np.save(s_cache, p_va)
                seed_preds[s_i] = p_va

                s_ic_ex = float(daily_ic(va_days[ds.va_ex_mask], p_va[ds.va_ex_mask], ds.va_truth[ds.va_ex_mask])["ic"].mean())
                s_meta["val_infer_sec"] = inf_sec
                s_meta["seed_val_ic_ex"] = s_ic_ex
                seed_metas.append(s_meta)
                print(
                    f"[{m_name:<3s}] fold={fold_year} seed={s_i} best_ep={s_meta['best_epoch']:2d}/{s_meta['epochs_run']:2d} "
                    f"es_mse={s_meta['best_es_mse']:.5f} es_ic={s_meta['best_es_ic']:+.4f} "
                    f"val_IC_ex={s_ic_ex:+.5f} ({s_meta['total_seconds']:.1f}s)",
                    flush=True,
                )
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                gc.collect()

            ens_pred = daily_rank_ensemble(seed_preds, va_days)
            cols = [pl.Series(f"seed_{i}", seed_preds[i], dtype=pl.Float32) for i in range(len(seeds_used))]
            cols.append(pl.Series("prediction", ens_pred, dtype=pl.Float32))
            ds.va_keys.with_columns(cols).write_parquet(pred_path, compression="zstd")

            ens_ic_ex = float(daily_ic(va_days[ds.va_ex_mask], ens_pred[ds.va_ex_mask], ds.va_truth[ds.va_ex_mask])["ic"].mean())
            ens_ic_all = float(daily_ic(va_days, ens_pred, ds.va_truth)["ic"].mean())
            m_meta = dict(
                model=m_name,
                fold=fold_year,
                validation_year=fold_year - 1,
                seeds=list(seeds_used),
                ensemble_val_ic_ex=ens_ic_ex,
                ensemble_val_ic_all=ens_ic_all,
                es_split_info=es_info,
                seeds_meta=[
                    {k: sm[k] for k in ("seed", "best_epoch", "epochs_run", "best_es_mse", "best_es_ic", "total_seconds")}
                    for sm in seed_metas
                ],
            )
            meta_path.write_text(json.dumps(m_meta, indent=2), encoding="utf-8")
            log_x_attempt(
                dict(
                    stage="main_ensemble",
                    status="selected",
                    model=m_name,
                    group=m_name,
                    fold=fold_year,
                    validation_year=fold_year - 1,
                    validation_rankic_ex=ens_ic_ex,
                    validation_rankic=ens_ic_all,
                    n_seeds=len(seeds_used),
                )
            )
            print(
                f"==> [{m_name:<3s}] fold={fold_year} ENSEMBLE ({len(seeds_used)} seeds): "
                f"IC_ex={ens_ic_ex:+.5f} IC_all={ens_ic_all:+.5f}",
                flush=True,
            )

        if need_stack:
            run_crossfit_stack_fold(
                fold_year=fold_year,
                ds=ds,
                dense_panel=panel,
                pos_dense=pos_dense,
                device=device,
                seeds=seeds_used,
                max_epochs=max_epochs,
                patience=patience,
                gpu_cache=gpu_cache,
            )

        del ds, gpu_cache
        if device.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

    del panel, pos_dense
    gc.collect()

    summary = evaluate_all_results(seeds_used=seeds_used, include_stack=run_stack)
    write_report()
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="L7 Module X Runner")
    ap.add_argument("--stage", choices=["profile", "controls", "train", "stack", "eval", "all"], required=True)
    args = ap.parse_args()

    if args.stage == "profile":
        run_profile_gate()
    elif args.stage == "controls":
        run_controls_stage()
    elif args.stage == "train":
        run_train_and_stack(run_stack=False)
    elif args.stage == "stack":
        run_train_and_stack(run_stack=True)
    elif args.stage == "eval":
        seeds_used, _, _ = _load_schedule()
        evaluate_all_results(seeds_used=seeds_used, include_stack=True)
        write_report()
    elif args.stage == "all":
        run_profile_gate()
        ctrl = run_controls_stage()
        if not ctrl["validity_gate"]["pipeline_valid"]:
            raise SystemExit("Controls validity gate failed; see REPORT.md")
        run_train_and_stack(run_stack=True)


if __name__ == "__main__":
    main()
