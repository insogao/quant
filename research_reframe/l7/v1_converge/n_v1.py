"""Causal N_V1 (`N2_expanding_M`) trainer & late-2024 VRAM/GPU-utilisation profiler.

Spec: `research_reframe/l7_design/L7_V1_CONVERGE_SYNTHESIS_v0.2.md` §3:
- Causal expanding train pool `2011-03..t_k` with strict `label_end_date < t_k` purge.
- 107 stock features (89 base + 18 Block D from E059), ZERO MKT_STATE scalars.
- `TabularResMLP` (TabM-mini `K=8`, `depth=2`, `width=512`, `dropout=0.25`, `wd=0.005`, `lr=0.001`,
  `epochs=20`, `days_per_batch=8`, `swa_last_frac=0.25`), frozen `bf16` autocast, `pearson_ic` primary
  (`z_mse` descriptive arm).
- Automatic pinned-CPU streaming (`max_gpu_dataset_gib=2.5`) when dataset exceeds VRAM budget so
  late-2024 (~11M rows, 107 features) stays <= 5 GB VRAM and <= 12 GB RAM.
- Hard date cap <= 2024-12-31 for research/profiling runs; never reads >= 2025-01-01.
"""
from __future__ import annotations

import datetime as dt
import gc
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import polars as pl
import torch

from research_reframe.common.resources import Monitor, enforce_tree_limit, tree_rss_gib
from research_reframe.common.tabular_nn import (
    GPUDayPackedDataset,
    TabularNNConfig,
    predict_tabular_nn,
    prepare_nn_inputs,
    train_tabular_nn,
)
from research_reframe.common.walkforward import (
    RefitFold,
    build_refit_schedule,
    compute_label_end_dates,
    make_window_spec,
    select_pred_indices,
    select_train_indices,
)
from research_reframe.l7.noise.study_noise import (
    FC_START,
    REP_CAP,
    assert_date_le,
    resolve_study_paths,
)

N_V1_SEEDS: tuple[int, ...] = (20261205, 20261206, 20261207)
N_V1_FEATURES: int = 107  # 89 base + 18 Block D, 0 MKT_STATE
N_V1_LABEL_NAME: str = "y_rank5"  # Amendment A4: daily cross-sectional rank in [-0.5, +0.5]
RANK_TARGET_ABS_BOUND: float = 0.5001
DEFAULT_MAX_GPU_DATASET_GIB: float = 2.5


def v1_code_fingerprint() -> str:
    """Single deterministic SHA-256 fingerprint across core V1 code files (F10/F27)."""
    import hashlib

    root = Path(__file__).resolve().parents[2]
    rels = (
        "common/tabular_nn.py",
        "common/walkforward.py",
        "l7/v1_converge/n_v1.py",
        "l7/v1_converge/run_preds.py",
        "l7/v1_converge/blend.py",
    )
    h = hashlib.sha256()
    for rel in rels:
        p = root / rel
        if p.exists():
            h.update(rel.encode("utf-8"))
            h.update(p.read_bytes())
    return h.hexdigest()[:16]


def assert_rank_target(
    y: np.ndarray,
    context: str = "",
    *,
    row_dates: np.ndarray | None = None,
) -> None:
    """Loud guard: V1 training labels MUST be daily cross-sectional rank `y_rank5` in [-0.5, +0.5].

    Fails loudly if raw returns (e.g. `hold_resid5`, which has |y| up to 3.27) are ever passed.
    When `row_dates` is supplied (F21), also spot-checks per-day uniformity (min <= -0.45,
    max >= +0.45, |mean| <= 0.05) on sampled large days (n >= 200).
    """
    arr = np.asarray(y, dtype=np.float64)
    fin_mask = np.isfinite(arr)
    fin = arr[fin_mask]
    if fin.size == 0:
        raise ValueError(f"[{context}] Training target has no finite values.")
    mx = float(np.max(np.abs(fin)))
    if mx > RANK_TARGET_ABS_BOUND:
        raise ValueError(
            f"[{context}] Training target violates y_rank5 bound [-0.5, +0.5]: "
            f"max|y|={mx:.6f} > {RANK_TARGET_ABS_BOUND}. "
            "Refusing to train on raw-return label (Amendment A4)."
        )
    if row_dates is not None and len(row_dates) == len(arr):
        d_fin = row_dates[fin_mask]
        uniq = np.unique(d_fin)
        if len(uniq) > 0:
            picks = uniq[np.linspace(0, len(uniq) - 1, min(5, len(uniq)), dtype=int)]
            for d_val in picks:
                yv = fin[d_fin == d_val]
                if len(yv) >= 200:
                    lo_d, hi_d, mu_d = float(yv.min()), float(yv.max()), float(yv.mean())
                    if lo_d > -0.45 or hi_d < 0.45 or abs(mu_d) > 0.05:
                        raise ValueError(
                            f"[{context}] Training target fails per-day uniformity on {d_val} "
                            f"(min={lo_d:.3f}, max={hi_d:.3f}, mean={mu_d:.4f}); expected y_rank5 in [-0.5, +0.5] (F21)."
                        )


def make_n_v1_config(
    *,
    n_features: int = N_V1_FEATURES,
    loss_type: str = "pearson_ic",
    epochs: int = 20,
    seed: int = 20261205,
    days_per_batch: int = 8,
    micro_days: int | None = 2,
    width: int = 512,
    depth: int = 2,
    dropout: float = 0.25,
    weight_decay: float = 0.005,
    lr: float = 0.001,
    n_members: int = 8,
    amp_dtype: str = "bf16",
) -> TabularNNConfig:
    """Frozen V1 TabM-mini config (no MKT_STATE scalars: `n_num_features == n_nan_features == n_features`)."""
    return TabularNNConfig(
        n_num_features=int(n_features),
        n_nan_features=int(n_features),
        plr_freq=4,
        plr_sigma=0.25,
        depth=int(depth),
        width=int(width),
        dropout=float(dropout),
        n_members=int(n_members),
        multi_task=False,
        loss_type=str(loss_type),
        lr=float(lr),
        weight_decay=float(weight_decay),
        epochs=int(epochs),
        days_per_batch=int(days_per_batch),
        micro_days=micro_days,
        swa_last_frac=0.25,
        l2_sp_lambda=0.0,
        grad_clip=1.0,
        seed=int(seed),
        amp_dtype=str(amp_dtype),
    )


def fit_and_predict_n_v1_fold(
    x_feat: np.ndarray,
    y_h5: np.ndarray,
    row_dates: np.ndarray,
    label_end_dates: np.ndarray,
    eligible: np.ndarray,
    fold: RefitFold,
    cfg: TabularNNConfig,
    *,
    fc_start: dt.date = FC_START,
    device: str | torch.device = "cuda",
    max_gpu_dataset_gib: float | None = DEFAULT_MAX_GPU_DATASET_GIB,
    monitor_train_val: bool = False,
    pred_batch_rows: int = 16384,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Causal single-fold fit & predict for `N_V1` (`N2_expanding_M`, `label_end < fold.refit_date`).

    Returns `(pred_idx, preds_f32, info_dict)`.
    """
    wspec = make_window_spec("expanding", fc_start=fc_start)
    tr_idx, tr_w = select_train_indices(
        row_dates,
        label_end_dates,
        eligible,
        np.isfinite(y_h5),
        fold.t_k,
        wspec,
        fc_start=fc_start,
    )
    pr_idx = select_pred_indices(
        row_dates,
        eligible,
        fold.t_k,
        fold.t_next,
    )
    if len(tr_idx) == 0 or len(pr_idx) == 0:
        raise ValueError(f"Empty train ({len(tr_idx)}) or pred ({len(pr_idx)}) indices on fold {fold}")
    assert_rank_target(y_h5[tr_idx], f"fit_and_predict_n_v1_fold({fold.t_k})")

    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    t_prep0 = time.perf_counter()
    # Chunked stats & scaling strictly on tr_idx (zero leakage from pred/future rows)
    x_tr_view = x_feat[tr_idx]
    out_dt = np.float16 if dev.type == "cuda" else np.float32
    xn_tr, xna_tr, mu, sd = prepare_nn_inputs(
        x_tr_view,
        x_mkt=None,
        fit_stats=True,
        out_dtype=out_dt,
        nan_dtype=np.uint8,
    )
    del x_tr_view

    # Map train dates to compact int32 day_ids
    tr_dates = row_dates[tr_idx]
    _, tr_day_ids = np.unique(tr_dates, return_inverse=True)
    tr_day_ids = tr_day_ids.astype(np.int32)

    ds_train = GPUDayPackedDataset(
        xn_tr,
        xna_tr,
        tr_day_ids,
        y_h5[tr_idx].astype(np.float32, copy=False),
        row_weights=tr_w,
        device=dev,
        max_gpu_dataset_gib=max_gpu_dataset_gib,
    )
    del xn_tr, xna_tr
    gc.collect()
    prep_sec = round(time.perf_counter() - t_prep0, 3)

    model, train_info = train_tabular_nn(
        ds_train,
        cfg,
        monitor_stage="train" if monitor_train_val else None,
    )
    storage_mode = ds_train.storage_mode
    dataset_gib = ds_train.dataset_gib
    n_train_days = ds_train.n_days
    del ds_train
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # Predict on fold validation/OOS slice with train-fitted (mu, sd)
    x_pr_view = x_feat[pr_idx]
    xn_pr, xna_pr, _, _ = prepare_nn_inputs(
        x_pr_view,
        x_mkt=None,
        num_mean=mu,
        num_std=sd,
        fit_stats=False,
        out_dtype=out_dt,
        nan_dtype=np.uint8,
    )
    del x_pr_view

    val_mon = Monitor() if monitor_train_val else None
    t_val0 = time.perf_counter()
    if val_mon is not None:
        val_mon.__enter__()
    try:
        preds = predict_tabular_nn(model, xn_pr, xna_pr, batch_rows=pred_batch_rows, device=dev)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
    finally:
        if val_mon is not None:
            val_mon.__exit__(None, None, None)
    val_sec = round(time.perf_counter() - t_val0, 3)
    val_mon_stats = val_mon.result() if val_mon is not None else None

    peak_vram_alloc = round(float(torch.cuda.max_memory_allocated(dev)) / (1024**3), 3) if dev.type == "cuda" else 0.0
    peak_vram_res = round(float(torch.cuda.max_memory_reserved(dev)) / (1024**3), 3) if dev.type == "cuda" else 0.0
    del model, xn_pr, xna_pr
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    enforce_tree_limit()

    info = {
        "refit_date": str(fold.t_k),
        "pred_start": str(fold.t_k),
        "pred_end_excl": str(fold.t_next),
        "n_train_rows": int(len(tr_idx)),
        "n_train_days": int(n_train_days),
        "n_pred_rows": int(len(pr_idx)),
        "n_features": int(x_feat.shape[1]),
        "storage_mode": storage_mode,
        "dataset_gib": dataset_gib,
        "prep_sec": prep_sec,
        "train_sec": train_info["elapsed_sec"],
        "sec_per_epoch": train_info["sec_per_epoch"],
        "val_sec": val_sec,
        "mean_loss": train_info["mean_loss"],
        "peak_vram_alloc_gib": peak_vram_alloc,
        "peak_vram_reserved_gib": peak_vram_res,
        "rss_gib": round(tree_rss_gib(), 2),
        "train_monitor": train_info.get("monitor"),
        "val_monitor": val_mon_stats,
    }
    return pr_idx, preds, info


def load_2011_2024_107_matrix(
    data_root: Path | None = None,
    *,
    exclude_pre_bse: bool = False,  # N005: default False until the in-flight N_V1 batch finishes (architect to flip)
) -> tuple[pl.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load combined 2011..2024 meta + 107-feature float16 matrix (89 base + 18 Block D, <= 2024-12-31).

    Returns `(meta, x_all, y_rank5, row_dates, label_end_dates, elig)`.
    Amendment A4: training target is `y_rank5` (daily cross-sectional percentile rank of
    `hold_resid5` minus 0.5, strictly bounded in [-0.5, +0.5]), matching all prior L1/N1/N2/N4 runs.
    Memory-efficient (~2.6 GB float16 for ~11.8M x 107) so peak RSS stays well below 12 GB.
    """
    paths = resolve_study_paths(data_root)
    cols_common = ["symbol", "date", "eligible", "hold_resid5", "y_rank5", "label_end_h5"]
    m1 = pl.read_parquet(paths["meta_11_21"], columns=cols_common)
    m2 = pl.read_parquet(paths["meta_20_24"], columns=cols_common).with_row_index("_m20_idx")
    assert_date_le(m1["date"], "meta_11_21", dt.date(2021, 12, 31))
    assert_date_le(m2["date"], "meta_20_24", REP_CAP)

    # Exact NOISE seam at 2022-01-01: all of m1 (2011..2021) + m2 >= 2022-01-01
    m22 = m2.filter(pl.col("date") >= dt.date(2022, 1, 1))
    m22_idx = m22["_m20_idx"].to_numpy()
    m22 = m22.drop("_m20_idx")
    meta = pl.concat([m1, m22], how="vertical")
    assert_date_le(meta["date"], "combined_meta_11_24", REP_CAP)

    x1_mm = np.load(paths["x_raw_11_21"], mmap_mode="r")
    x2_mm = np.load(paths["x_raw_20_24"], mmap_mode="r")
    xd_mm = np.load(paths["x_block_d"], mmap_mode="r")
    n1 = len(m1)
    n2 = len(m22)
    n_tot = n1 + n2
    assert len(meta) == n_tot
    assert xd_mm.shape == (n_tot, 18), f"Block D shape {xd_mm.shape} != ({n_tot}, 18)"
    assert x1_mm.shape[1] == 89 and x2_mm.shape[1] == 89

    # Allocate float16 combined matrix (~2.4 GiB for 11.9M x 107)
    x_all = np.empty((n_tot, 107), dtype=np.float16)
    for st in range(0, n1, 262144):
        en = min(n1, st + 262144)
        x_all[st:en, :89] = np.asarray(x1_mm[st:en], dtype=np.float16)
        x_all[st:en, 89:] = np.asarray(xd_mm[st:en], dtype=np.float16)
    for st in range(0, n2, 262144):
        en = min(n2, st + 262144)
        x_all[n1 + st : n1 + en, :89] = np.asarray(x2_mm[m22_idx[st:en]], dtype=np.float16)
        x_all[n1 + st : n1 + en, 89:] = np.asarray(xd_mm[n1 + st : n1 + en], dtype=np.float16)

    del x1_mm, x2_mm, xd_mm
    gc.collect()

    row_dates = meta["date"].to_numpy().astype("datetime64[D]")
    label_end_dates = meta["label_end_h5"].to_numpy().astype("datetime64[D]")
    y_raw5 = meta["hold_resid5"].to_numpy().astype(np.float32)
    y_rank5 = meta["y_rank5"].to_numpy().astype(np.float32)
    # Match study_noise.py:454: only finite where both y_rank5 and hold_resid5 are finite
    y_rank5 = np.where(np.isfinite(y_rank5) & np.isfinite(y_raw5), y_rank5, np.nan).astype(np.float32)
    elig = meta["eligible"].to_numpy().astype(bool)
    if exclude_pre_bse:
        # N005: rows are kept (x_raw alignment); NEEQ-era BSE rows (date < securities_master cutoff) become ineligible
        from research_reframe.common.reference import pre_bse_flag

        elig &= ~pre_bse_flag(meta).to_numpy()
    assert_rank_target(y_rank5[elig], "load_2011_2024_107_matrix", row_dates=row_dates[elig])
    return meta, x_all, y_rank5, row_dates, label_end_dates, elig


def profile_late_2024_fold(
    *,
    epochs: int = 20,
    max_gpu_dataset_gib: float = DEFAULT_MAX_GPU_DATASET_GIB,
    micro_days: int | None = 2,
    loss_type: str = "pearson_ic",
    seed: int = 20261205,
    data_root: Path | None = None,
) -> dict[str, Any]:
    """Run the §3 VRAM/GPU-utilisation profile gate on the late-2024 fold (refit ~2024-12-02, <= 2024-12-31)."""
    t0 = time.perf_counter()
    meta, x_all, y_h5, row_dates, label_end_dates, elig = load_2011_2024_107_matrix(data_root)
    load_sec = round(time.perf_counter() - t0, 2)
    cal = [dt.date.fromisoformat(str(d)) for d in np.unique(row_dates)]
    folds = build_refit_schedule(cal, start_date=dt.date(2024, 1, 1), end_date=REP_CAP, step="monthly")
    late_fold = folds[-1]  # Dec 2024 fold (~11M+ expanding train rows)

    cfg = make_n_v1_config(
        n_features=107,
        loss_type=loss_type,
        epochs=epochs,
        seed=seed,
        micro_days=micro_days,
    )
    pr_idx, preds, info = fit_and_predict_n_v1_fold(
        x_all,
        y_h5,
        row_dates,
        label_end_dates,
        elig,
        late_fold,
        cfg,
        fc_start=FC_START,
        device="cuda" if torch.cuda.is_available() else "cpu",
        max_gpu_dataset_gib=max_gpu_dataset_gib,
        monitor_train_val=True,
    )
    info["load_sec"] = load_sec
    info["config"] = asdict(cfg)
    info["finite_preds"] = int(np.isfinite(preds).sum())
    tm = info.get("train_monitor") or {}
    train_peak_res_gib = round(float(tm.get("peak_reserved", 0.0)) / (1024**3), 3) if tm else info["peak_vram_reserved_gib"]
    train_peak_alloc_gib = round(float(tm.get("peak_allocated", 0.0)) / (1024**3), 3) if tm else info["peak_vram_alloc_gib"]
    info["train_peak_vram_alloc_gib"] = train_peak_alloc_gib
    info["train_peak_vram_reserved_gib"] = train_peak_res_gib
    info["vram_pass_le_5gb"] = bool(train_peak_res_gib <= 5.0)
    info["vram_pass_le_20gb"] = bool(train_peak_res_gib <= 20.0)
    info["train_gpu_util_pct"] = round(float(tm.get("mean_gpu_utilization", 0.0)), 2) if tm else None
    vm = info.get("val_monitor") or {}
    info["val_gpu_util_pct"] = round(float(vm.get("mean_gpu_utilization", 0.0)), 2) if vm else None
    info["ram_pass_le_12gb"] = bool(info["rss_gib"] <= 12.0)
    return info


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Profile N_V1 on the late-2024 fold (<= 2024-12-31).")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--max-gpu-dataset-gib", type=float, default=DEFAULT_MAX_GPU_DATASET_GIB)
    ap.add_argument("--micro-days", type=int, default=2, help="0 -> full days_per_batch=8 (no grad accum)")
    ap.add_argument("--loss-type", type=str, default="pearson_ic")
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    md = None if args.micro_days <= 0 else int(args.micro_days)
    res = profile_late_2024_fold(
        epochs=args.epochs,
        max_gpu_dataset_gib=args.max_gpu_dataset_gib,
        micro_days=md,
        loss_type=args.loss_type,
    )
    # Strip verbose per-second sample lists from stdout summary while keeping full JSON in --out
    res_print = {k: v for k, v in res.items() if k not in ("train_monitor", "val_monitor")}
    print(json.dumps(res_print, indent=2, default=str))
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
