"""GPU profiling for L5-IMG (I5, I20, I20-1D, I60) on Fold 2025.

Measures:
- Training GPU utilization (mean/median/max %), peak VRAM, peak process-tree RSS, seconds/epoch
- Inference GPU utilization, peak VRAM, seconds/full-validation-year (~1.2M rows)
- Estimated wall time per fold (5 seeds x ~8 epochs) and full 3-fold + cross-fitting schedule
"""
from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "3")

import gc
import json
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from .config import BATCH_SIZE, LR, MAX_ALLOWED_DATE, RESULTS_DIR, SEEDS, WINDOW_SPECS
from .data import build_fold_split, load_dense_panel, split_cnn_train_es
from .model import count_parameters
from .renderer import GPUPanelRenderer
from .train_engine import GPUMonitor, _to_device_model, build_model, evaluate_loss, predict_probs, set_seed, train_one_epoch


def profile_one(
    panel,
    split,
    w_name: str,
    mode: str = "2d",
    n_train_epochs: int = 2,
    use_bf16: bool = True,
) -> dict[str, Any]:
    spec = WINDOW_SPECS[w_name]
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    torch.cuda.empty_cache()
    gc.collect()

    renderer = GPUPanelRenderer(panel, spec, device=device)

    tr_wval = panel.valid_window_mask(split.tr_sym_idx, split.tr_day_id, spec.window, spec.min_valid_days)
    tr_all_wval = panel.valid_window_mask(split.tr_all_sym_idx, split.tr_all_day_id, spec.window, spec.min_valid_days)
    va_wval = panel.valid_window_mask(split.va_sym_idx, split.va_day_id, spec.window, spec.min_valid_days)

    fit_idx, es_idx, es_info = split_cnn_train_es(
        split.tr_day_id,
        split.tr_label_end,
        tr_wval,
        split.tr_all_day_id,
        tr_all_wval,
    )

    set_seed(SEEDS[0])
    model = _to_device_model(build_model(spec, mode=mode), device, mode)
    n_params = count_parameters(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, fused=True)
    criterion = nn.CrossEntropyLoss()

    fit_s = torch.from_numpy(split.tr_sym_idx[fit_idx].astype(np.int64)).to(device)
    fit_d = torch.from_numpy(split.tr_day_id[fit_idx].astype(np.int64)).to(device)
    fit_y = torch.from_numpy(split.tr_bin_y[fit_idx].astype(np.int64)).to(device)
    es_s = torch.from_numpy(split.tr_all_sym_idx[es_idx].astype(np.int64)).to(device)
    es_d = torch.from_numpy(split.tr_all_day_id[es_idx].astype(np.int64)).to(device)
    es_y = torch.from_numpy(split.tr_all_bin_y[es_idx].astype(np.int64)).to(device)

    # Warmup 1 short pass (cudnn autotuner)
    _ = train_one_epoch(
        model, optimizer, criterion, renderer,
        fit_s[:4096], fit_d[:4096], fit_y[:4096],
        epoch_seed=1, mode=mode, use_bf16=use_bf16,
    )

    # Profile training
    ep_secs = []
    es_secs = []
    with GPUMonitor(interval_sec=0.2) as mon_tr:
        for ep in range(n_train_epochs):
            loss, sec = train_one_epoch(
                model, optimizer, criterion, renderer,
                fit_s, fit_d, fit_y,
                epoch_seed=100 + ep, mode=mode, use_bf16=use_bf16,
            )
            ep_secs.append(sec)
            es_loss, es_sec = evaluate_loss(
                model, criterion, renderer, es_s, es_d, es_y, mode=mode, use_bf16=use_bf16,
            )
            es_secs.append(es_sec)
    tr_mon = mon_tr.summary()

    # Profile inference on full validation year (~1.2M stock-days)
    with GPUMonitor(interval_sec=0.2) as mon_inf:
        probs, inf_sec = predict_probs(
            model, renderer, split.va_sym_idx, split.va_day_id, va_wval, mode=mode, use_bf16=use_bf16,
        )
    inf_mon = mon_inf.summary()

    mean_ep = float(np.mean(ep_secs))
    mean_es = float(np.mean(es_secs))
    # Estimated 1-seed time (assuming ~8 epochs) and 5-seed fold time
    est_seed_8ep = 8.0 * (mean_ep + mean_es) + inf_sec
    est_fold_5seed = 5.0 * est_seed_8ep

    tag = f"{w_name}_{mode}"
    res = dict(
        tag=tag,
        window=w_name,
        mode=mode,
        bf16=use_bf16,
        n_params=n_params,
        fold=split.fold_year,
        fit_rows=int(len(fit_idx)),
        es_rows=int(len(es_idx)),
        val_rows=int(len(split.va_sym_idx)),
        val_valid_frac=float(va_wval.mean()),
        train_sec_per_epoch=mean_ep,
        es_sec_per_epoch=mean_es,
        infer_sec_full_val=inf_sec,
        est_fold2025_5seed_8ep_min=est_fold_5seed / 60.0,
        train_monitor=tr_mon,
        infer_monitor=inf_mon,
        es_split_info=es_info,
    )
    print(
        f"[PROFILE {tag:<6s}] params={n_params:,} | train={mean_ep:.2f}s/ep es={mean_es:.2f}s "
        f"gpu_tr={tr_mon['mean_gpu_util_pct']:.1f}% (p50={tr_mon['p50_gpu_util_pct']:.1f}%) | "
        f"infer={inf_sec:.2f}s gpu_inf={inf_mon['mean_gpu_util_pct']:.1f}% | "
        f"VRAM={max(tr_mon['peak_torch_reserved_gib'], inf_mon['peak_torch_reserved_gib']):.2f}G "
        f"RSS={max(tr_mon['peak_rss_gib'], inf_mon['peak_rss_gib']):.2f}G | "
        f"est_5seed_8ep={est_fold_5seed/60.0:.2f}m",
        flush=True,
    )

    del model, optimizer, renderer, fit_s, fit_d, fit_y, es_s, es_d, es_y, probs
    torch.cuda.empty_cache()
    gc.collect()
    return res


def run_profiling() -> dict[str, Any]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    panel = load_dense_panel(MAX_ALLOWED_DATE)
    split_2025 = build_fold_split(2025, panel)
    profiles = []
    for w_name, mode, n_ep in (("I5", "2d", 3), ("I20", "2d", 2), ("I20", "1d", 3), ("I60", "2d", 1)):
        profiles.append(profile_one(panel, split_2025, w_name, mode=mode, n_train_epochs=n_ep, use_bf16=True))
    out = dict(
        gpu_name=torch.cuda.get_device_name(0),
        fold_profiled=2025,
        profiles=profiles,
        elapsed_seconds=time.perf_counter() - t0,
    )
    (RESULTS_DIR / "profile_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_profiling()
