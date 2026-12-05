"""GPU training, inference, checkpointing, logging, and profiling engine for L7 Module X.

Guarantees:
- Per-day rank-normalised label MSE computed strictly on supervised rows (`loss_mask`).
- Strict day independence across batch dimension B (`DAYS_PER_BATCH=4`).
- Early stopping strictly on internal purged 10% ES split (never validation year).
- Every fit logged to `research_log/attempts.jsonl` with `trial_family="l7_x"`,
  `test_access=False`, `holdout_access=False`.
- Resource guards: process-tree RSS <= 5.0 GiB, peak VRAM reserved <= 7.0 GiB.
"""
from __future__ import annotations

import datetime as dt
import gc
import json
import math
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import rankdata

from ...l5.img.train_engine import GPUMonitor, set_seed
from ...l5.probe.data import tree_rss_gib
from .config import (
    ATTEMPTS_PATH,
    DAYS_PER_BATCH,
    DROPOUT,
    GRAD_ACCUM_STEPS,
    GRAD_CLIP,
    LR,
    MAX_EPOCHS,
    MAX_RSS_GIB,
    MAX_VRAM_GIB,
    PATIENCE,
    TORCH_CPU_THREADS,
    TRIAL_FAMILY,
    USE_BF16,
    WARMUP_EPOCHS,
    WEIGHT_DECAY,
)
from .data import DayCrossSectionDataset
from .models import CrossSectionModel, ModelName, build_model, count_parameters


def configure_torch() -> torch.device:
    torch.set_num_threads(TORCH_CPU_THREADS)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        return torch.device("cuda")
    return torch.device("cpu")


def check_resources(stage: str) -> dict[str, float]:
    rss = tree_rss_gib()
    vram_alloc = torch.cuda.max_memory_allocated() / (2**30) if torch.cuda.is_available() else 0.0
    vram_res = torch.cuda.max_memory_reserved() / (2**30) if torch.cuda.is_available() else 0.0
    if rss > MAX_RSS_GIB:
        raise MemoryError(f"[{stage}] Process-tree RSS {rss:.2f} GiB exceeded {MAX_RSS_GIB:.1f} GiB")
    if vram_res > MAX_VRAM_GIB:
        raise MemoryError(f"[{stage}] Peak VRAM reserved {vram_res:.2f} GiB exceeded {MAX_VRAM_GIB:.1f} GiB")
    return dict(rss_gib=rss, peak_vram_alloc_gib=vram_alloc, peak_vram_reserved_gib=vram_res)


def log_x_attempt(row: dict[str, Any]) -> None:
    record = {
        "trial_family": TRIAL_FAMILY,
        "scope": "l7_x",
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        "test_access": False,
        "holdout_access": False,
        "rss_gib": round(tree_rss_gib(), 3),
        **row,
    }
    ATTEMPTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with ATTEMPTS_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=str, allow_nan=True, ensure_ascii=False) + "\n")


class GPUFoldCache:
    """Optional GPU-resident compact storage of a fold's arrays (~1.5 GiB VRAM for Fold 2025).

    Eliminates per-batch CPU collation & PCIe transfers (zero CPU contention with shared jobs,
    high GPU utilization, exact mathematical equivalence to CPU collation).
    """

    def __init__(
        self,
        ds: DayCrossSectionDataset,
        device: torch.device,
        override_y_rank: np.ndarray | None = None,
    ) -> None:
        self.device = device
        self.day_ptr = ds.day_ptr
        self.n_feat = ds.x_std.shape[1]
        self.x_std = torch.from_numpy(ds.x_std).to(device)
        self.x_miss = torch.from_numpy(ds.x_miss).to(device)
        self.mkt_stats = torch.from_numpy(ds.day_mkt_stats.astype(np.float32, copy=False)).to(device)
        self.sw_id = torch.from_numpy(ds.sw_id.astype(np.int64)).to(device)
        self.size_id = torch.from_numpy(ds.size_id.astype(np.int64)).to(device)
        self.c1_loss = torch.from_numpy(ds.c1_pos_loss_mask).to(device)
        self.eligible = torch.from_numpy(ds.eligible).to(device)
        self.set_y_rank(ds.y_rank if override_y_rank is None else override_y_rank)

    def set_y_rank(self, y_arr: np.ndarray) -> None:
        y_fin = np.isfinite(y_arr)
        self.y_fin = torch.from_numpy(y_fin).to(self.device)
        self.y_rank = torch.from_numpy(np.where(y_fin, y_arr, 0.0).astype(np.float32)).to(self.device)

    def collate(self, day_indices: np.ndarray, use_c1_loss_mask: bool) -> dict[str, torch.Tensor]:
        bsz = len(day_indices)
        slices = [(int(self.day_ptr[k]), int(self.day_ptr[k + 1])) for k in day_indices]
        n_max = max(s1 - s0 for s0, s1 in slices)

        x_std = torch.zeros((bsz, n_max, self.n_feat), device=self.device, dtype=torch.float32)
        x_miss = torch.zeros((bsz, n_max, self.n_feat), device=self.device, dtype=torch.float32)
        sw_id = torch.zeros((bsz, n_max), device=self.device, dtype=torch.long)
        size_id = torch.zeros((bsz, n_max), device=self.device, dtype=torch.long)
        valid_mask = torch.zeros((bsz, n_max), device=self.device, dtype=torch.bool)
        loss_mask = torch.zeros((bsz, n_max), device=self.device, dtype=torch.bool)
        y_rank = torch.zeros((bsz, n_max), device=self.device, dtype=torch.float32)

        mask_src = self.c1_loss if use_c1_loss_mask else self.eligible
        for b, (s0, s1) in enumerate(slices):
            n_k = s1 - s0
            x_std[b, :n_k] = self.x_std[s0:s1].float()
            x_miss[b, :n_k] = self.x_miss[s0:s1].float()
            sw_id[b, :n_k] = self.sw_id[s0:s1]
            size_id[b, :n_k] = self.size_id[s0:s1]
            valid_mask[b, :n_k] = True
            loss_mask[b, :n_k] = mask_src[s0:s1] & self.y_fin[s0:s1]
            y_rank[b, :n_k] = self.y_rank[s0:s1]

        day_idx_t = torch.as_tensor(day_indices, device=self.device, dtype=torch.long)
        return {
            "x_std": x_std,
            "x_miss": x_miss,
            "mkt_stats": self.mkt_stats[day_idx_t],
            "sw_id": sw_id,
            "size_id": size_id,
            "valid_mask": valid_mask,
            "loss_mask": loss_mask,
            "y_rank": y_rank,
        }


def collate_day_batch(
    ds: DayCrossSectionDataset,
    day_indices: np.ndarray,
    device: torch.device,
    use_c1_loss_mask: bool,
    override_y_rank: np.ndarray | None = None,
    gpu_cache: GPUFoldCache | None = None,
) -> dict[str, torch.Tensor]:
    """Pack a batch of trading days `[B, N_max, ...]` with exact boolean padding masks."""
    if gpu_cache is not None:
        return gpu_cache.collate(day_indices, use_c1_loss_mask=use_c1_loss_mask)
    bsz = len(day_indices)
    lengths = [int(ds.day_ptr[k + 1] - ds.day_ptr[k]) for k in day_indices]
    n_max = max(lengths)
    n_feat = ds.x_std.shape[1]

    x_std_np = np.zeros((bsz, n_max, n_feat), dtype=np.float16)
    x_miss_np = np.zeros((bsz, n_max, n_feat), dtype=np.uint8)
    sw_np = np.zeros((bsz, n_max), dtype=np.int64)
    sz_np = np.zeros((bsz, n_max), dtype=np.int64)
    valid_np = np.zeros((bsz, n_max), dtype=bool)
    loss_np = np.zeros((bsz, n_max), dtype=bool)
    y_np = np.zeros((bsz, n_max), dtype=np.float32)

    y_src = ds.y_rank if override_y_rank is None else override_y_rank
    mask_src = ds.c1_pos_loss_mask if use_c1_loss_mask else ds.eligible

    for b, k in enumerate(day_indices):
        s0, s1 = int(ds.day_ptr[k]), int(ds.day_ptr[k + 1])
        n_k = s1 - s0
        x_std_np[b, :n_k] = ds.x_std[s0:s1]
        x_miss_np[b, :n_k] = ds.x_miss[s0:s1]
        sw_np[b, :n_k] = ds.sw_id[s0:s1]
        sz_np[b, :n_k] = ds.size_id[s0:s1]
        valid_np[b, :n_k] = True
        m_k = mask_src[s0:s1]
        y_k = y_src[s0:s1]
        # Defensive guard: only supervise finite labels
        fin_y = np.isfinite(y_k)
        loss_np[b, :n_k] = m_k & fin_y
        y_np[b, :n_k] = np.where(fin_y, y_k, 0.0)

    mkt_np = ds.day_mkt_stats[day_indices].astype(np.float32, copy=False)

    non_block = device.type == "cuda"
    return {
        "x_std": torch.from_numpy(x_std_np).to(device, non_blocking=non_block).float(),
        "x_miss": torch.from_numpy(x_miss_np).to(device, non_blocking=non_block).float(),
        "mkt_stats": torch.from_numpy(mkt_np).to(device, non_blocking=non_block),
        "sw_id": torch.from_numpy(sw_np).to(device, non_blocking=non_block),
        "size_id": torch.from_numpy(sz_np).to(device, non_blocking=non_block),
        "valid_mask": torch.from_numpy(valid_np).to(device, non_blocking=non_block),
        "loss_mask": torch.from_numpy(loss_np).to(device, non_blocking=non_block),
        "y_rank": torch.from_numpy(y_np).to(device, non_blocking=non_block),
    }


def per_day_rank_mse_loss(
    preds: torch.Tensor,      # [B, N]
    y_rank: torch.Tensor,     # [B, N]
    loss_mask: torch.Tensor,  # [B, N] bool
) -> torch.Tensor:
    """Mean of per-day MSE over supervised stocks (strictly float32, equal weight per day)."""
    p = preds.float()
    y = y_rank.float()
    m = loss_mask.float()
    sq = ((p - y) ** 2) * m
    cnt = m.sum(dim=1)  # [B]
    valid_days = cnt > 0
    if not torch.any(valid_days):
        return (p.sum() * 0.0)
    day_mse = sq.sum(dim=1) / cnt.clamp(min=1.0)
    return day_mse[valid_days].mean()


def train_one_epoch(
    model: CrossSectionModel,
    optimizer: torch.optim.Optimizer,
    ds: DayCrossSectionDataset,
    fit_day_indices: np.ndarray,
    device: torch.device,
    epoch_seed: int,
    days_per_batch: int = DAYS_PER_BATCH,
    grad_accum_steps: int = GRAD_ACCUM_STEPS,
    use_bf16: bool = USE_BF16,
    override_y_rank: np.ndarray | None = None,
    max_steps: int | None = None,
    gpu_cache: GPUFoldCache | None = None,
) -> tuple[float, float, int]:
    """Run one training epoch over shuffled `fit_day_indices` (zero per-batch CPU-GPU sync)."""
    model.train()
    rng = np.random.default_rng(epoch_seed)
    order = rng.permutation(fit_day_indices)

    use_amp = use_bf16 and (device.type == "cuda")
    t0 = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)

    loss_acc = torch.zeros((), device=device, dtype=torch.float32)
    n_batches = 0
    accum_counter = 0

    batches = [order[i : i + days_per_batch] for i in range(0, len(order), days_per_batch)]
    if max_steps is not None:
        batches = batches[:max_steps]

    for b_i, day_batch in enumerate(batches):
        batch = collate_day_batch(
            ds, day_batch, device=device, use_c1_loss_mask=True, override_y_rank=override_y_rank, gpu_cache=gpu_cache
        )
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            preds = model(
                batch["x_std"],
                batch["x_miss"],
                batch["mkt_stats"],
                batch["sw_id"],
                batch["size_id"],
                batch["valid_mask"],
            )
            loss = per_day_rank_mse_loss(preds, batch["y_rank"], batch["loss_mask"])

        scaled_loss = loss / float(grad_accum_steps)
        scaled_loss.backward()
        loss_acc = loss_acc + loss.detach()
        n_batches += 1
        accum_counter += 1

        is_last = b_i == len(batches) - 1
        if accum_counter == grad_accum_steps or is_last:
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            accum_counter = 0

    if device.type == "cuda":
        torch.cuda.synchronize()
    secs = time.perf_counter() - t0
    return float(loss_acc.item()) / max(n_batches, 1), secs, n_batches


@torch.no_grad()
def evaluate_days(
    model: CrossSectionModel,
    ds: DayCrossSectionDataset,
    day_indices: np.ndarray,
    device: torch.device,
    days_per_batch: int = DAYS_PER_BATCH,
    use_bf16: bool = USE_BF16,
    override_y_rank: np.ndarray | None = None,
    max_steps: int | None = None,
    gpu_cache: GPUFoldCache | None = None,
    compute_ic: bool = True,
) -> tuple[float, float, float]:
    """Evaluate mean per-day rank MSE and optional mean per-day Spearman IC on `day_indices`."""
    model.eval()
    use_amp = use_bf16 and (device.type == "cuda")
    t0 = time.perf_counter()

    loss_acc = torch.zeros((), device=device, dtype=torch.float32)
    n_days_eval = 0
    ic_list: list[float] = []

    batches = [day_indices[i : i + days_per_batch] for i in range(0, len(day_indices), days_per_batch)]
    if max_steps is not None:
        batches = batches[:max_steps]

    for day_batch in batches:
        batch = collate_day_batch(
            ds, day_batch, device=device, use_c1_loss_mask=False, override_y_rank=override_y_rank, gpu_cache=gpu_cache
        )
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            preds = model(
                batch["x_std"],
                batch["x_miss"],
                batch["mkt_stats"],
                batch["sw_id"],
                batch["size_id"],
                batch["valid_mask"],
            )
        p_f = preds.float()
        y_f = batch["y_rank"].float()
        m_f = batch["loss_mask"].float()
        cnt = m_f.sum(dim=1)
        ok_d = cnt > 1
        if torch.any(ok_d):
            day_mse = (((p_f - y_f) ** 2) * m_f).sum(dim=1) / cnt.clamp(min=1.0)
            loss_acc = loss_acc + day_mse[ok_d].sum()
            n_days_eval += int(ok_d.sum().item())

        if compute_ic:
            p_np = p_f.cpu().numpy()
            y_np = y_f.cpu().numpy()
            m_np = batch["loss_mask"].cpu().numpy()
            for b in range(len(day_batch)):
                mb = m_np[b]
                n_ok = int(mb.sum())
                if n_ok > 20:
                    rx = rankdata(p_np[b, mb])
                    ry = rankdata(y_np[b, mb])
                    xm = rx - rx.mean()
                    ym = ry - ry.mean()
                    den = float(np.sqrt((xm @ xm) * (ym @ ym)))
                    if den > 0.0:
                        ic_list.append(float((xm @ ym) / den))

    if device.type == "cuda":
        torch.cuda.synchronize()
    secs = time.perf_counter() - t0
    mean_mse = float(loss_acc.item()) / max(n_days_eval, 1)
    mean_ic = float(np.mean(ic_list)) if ic_list else float("nan")
    return mean_mse, mean_ic, secs


@torch.no_grad()
def predict_days_flat(
    model: CrossSectionModel,
    ds: DayCrossSectionDataset,
    day_indices: np.ndarray,
    device: torch.device,
    days_per_batch: int = DAYS_PER_BATCH,
    use_bf16: bool = USE_BF16,
    gpu_cache: GPUFoldCache | None = None,
) -> tuple[np.ndarray, float]:
    """Run inference over `day_indices` and return flat float32 predictions aligned to `ds` rows."""
    model.eval()
    use_amp = use_bf16 and (device.type == "cuda")
    t0 = time.perf_counter()
    preds_full = np.full(ds.n_rows, np.nan, dtype=np.float32)

    for i in range(0, len(day_indices), days_per_batch):
        day_batch = day_indices[i : i + days_per_batch]
        batch = collate_day_batch(ds, day_batch, device=device, use_c1_loss_mask=False, gpu_cache=gpu_cache)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            preds = model(
                batch["x_std"],
                batch["x_miss"],
                batch["mkt_stats"],
                batch["sw_id"],
                batch["size_id"],
                batch["valid_mask"],
            )
        p_np = preds.float().cpu().numpy()
        for b, k in enumerate(day_batch):
            s0, s1 = int(ds.day_ptr[k]), int(ds.day_ptr[k + 1])
            preds_full[s0:s1] = p_np[b, : s1 - s0]

    if device.type == "cuda":
        torch.cuda.synchronize()
    return preds_full, time.perf_counter() - t0


def extract_valid_ref_predictions(ds: DayCrossSectionDataset, preds_full: np.ndarray) -> np.ndarray:
    """Map flat `preds_full` onto exact `fold{f}_valid_ref.parquet` row ordering."""
    out = np.full(ds.n_va_ref_rows, np.nan, dtype=np.float32)
    mask = ds.va_ref_pos >= 0
    out[ds.va_ref_pos[mask]] = preds_full[mask]
    if not np.all(np.isfinite(out)):
        n_bad = int((~np.isfinite(out)).sum())
        raise RuntimeError(f"Non-finite validation predictions detected: {n_bad} / {len(out)}")
    return out


def daily_rank_ensemble(seed_preds: np.ndarray, day_ids: np.ndarray) -> np.ndarray:
    """Ensemble per-seed predictions `[S, N]` by within-day average percentile rank (L5 §7)."""
    n_seeds, n_rows = seed_preds.shape
    ranked = np.zeros((n_seeds, n_rows), dtype=np.float64)
    for d in np.unique(day_ids):
        idx = np.flatnonzero(day_ids == d)
        n_d = len(idx)
        for s in range(n_seeds):
            v = seed_preds[s, idx]
            ok = np.isfinite(v)
            n_ok = int(ok.sum())
            if n_ok > 1:
                ranked[s, idx[ok]] = (rankdata(v[ok], method="average") - 0.5) / float(n_ok) - 0.5
            elif n_ok == 1:
                ranked[s, idx[ok]] = 0.0
    return ranked.mean(axis=0).astype(np.float32)


def fit_model_seed(
    model_name: ModelName,
    ds: DayCrossSectionDataset,
    fit_day_indices: np.ndarray,
    es_day_indices: np.ndarray,
    seed: int,
    device: torch.device,
    ckpt_dir: Path,
    extra_log: dict[str, Any],
    max_epochs: int = MAX_EPOCHS,
    patience: int = PATIENCE,
    lr: float = LR,
    weight_decay: float = WEIGHT_DECAY,
    dropout: float = DROPOUT,
    days_per_batch: int = DAYS_PER_BATCH,
    grad_accum_steps: int = GRAD_ACCUM_STEPS,
    override_y_rank: np.ndarray | None = None,
    keep_best_weights: bool = False,
    gpu_cache: GPUFoldCache | None = None,
) -> tuple[CrossSectionModel, dict[str, Any]]:
    """Train one `(model_name, seed)` with internal purged ES, logging every fit to attempts.jsonl."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_pt = ckpt_dir / "best.pt"
    done_json = ckpt_dir / "done.json"

    set_seed(seed)
    model = build_model(model_name, n_sw_embeddings=ds.n_sw_embeddings, dropout=dropout).to(device)
    n_params = count_parameters(model)

    if done_json.exists() and best_pt.exists():
        meta = json.loads(done_json.read_text(encoding="utf-8"))
        model.load_state_dict(torch.load(best_pt, map_location=device, weights_only=True))
        return model, meta

    base_log = dict(
        model=model_name,
        n_params=n_params,
        fold=ds.fold_year,
        validation_year=ds.val_year,
        seed=seed,
        n_fit_days=int(len(fit_day_indices)),
        n_es_days=int(len(es_day_indices)),
        max_epochs=max_epochs,
        patience=patience,
        lr=lr,
        weight_decay=weight_decay,
        dropout=dropout,
        days_per_batch=days_per_batch,
        grad_accum_steps=grad_accum_steps,
        **extra_log,
    )
    log_x_attempt({**base_log, "status": "started"})

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, fused=(device.type == "cuda"))

    def lr_lambda(ep: int) -> float:
        if ep < WARMUP_EPOCHS:
            return float(ep + 1) / float(max(WARMUP_EPOCHS, 1))
        progress = float(ep - WARMUP_EPOCHS) / float(max(max_epochs - WARMUP_EPOCHS, 1))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    t_all = time.perf_counter()
    best_es_mse = float("inf")
    best_es_ic = float("nan")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    no_improve = 0
    history: list[dict[str, Any]] = []

    try:
        for ep in range(1, max_epochs + 1):
            tr_mse, tr_sec, n_b = train_one_epoch(
                model,
                optimizer,
                ds,
                fit_day_indices,
                device=device,
                epoch_seed=seed * 1000 + ep,
                days_per_batch=days_per_batch,
                grad_accum_steps=grad_accum_steps,
                override_y_rank=override_y_rank,
                gpu_cache=gpu_cache,
            )
            scheduler.step()
            es_mse, es_ic, es_sec = evaluate_days(
                model,
                ds,
                es_day_indices,
                device=device,
                days_per_batch=days_per_batch,
                override_y_rank=override_y_rank,
                gpu_cache=gpu_cache,
                compute_ic=False,
            )
            res_stat = check_resources(f"{model_name}_f{ds.fold_year}_s{seed}_ep{ep}")
            history.append(
                dict(
                    epoch=ep,
                    train_mse=tr_mse,
                    es_mse=es_mse,
                    es_ic=es_ic,
                    train_sec=tr_sec,
                    es_sec=es_sec,
                    lr=float(optimizer.param_groups[0]["lr"]),
                )
            )
            if es_mse < best_es_mse - 1e-6:
                best_es_mse = es_mse
                best_epoch = ep
                no_improve = 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                no_improve += 1
                if no_improve >= patience:
                    break

        assert best_state is not None
        model.load_state_dict(best_state)
        # Compute ES IC once on the selected best checkpoint
        _, best_es_ic, _ = evaluate_days(
            model,
            ds,
            es_day_indices,
            device=device,
            days_per_batch=days_per_batch,
            override_y_rank=override_y_rank,
            gpu_cache=gpu_cache,
            compute_ic=True,
        )
        if keep_best_weights:
            torch.save(best_state, best_pt)

        total_sec = time.perf_counter() - t_all
        mean_ep_sec = float(np.mean([h["train_sec"] + h["es_sec"] for h in history]))
        meta = dict(
            **base_log,
            best_epoch=best_epoch,
            epochs_run=len(history),
            best_es_mse=best_es_mse,
            best_es_ic=best_es_ic,
            mean_epoch_sec=mean_ep_sec,
            total_seconds=total_sec,
            peak_rss_gib=tree_rss_gib(),
            peak_vram_reserved_gib=(
                torch.cuda.max_memory_reserved() / (2**30) if torch.cuda.is_available() else 0.0
            ),
            history=history,
        )
        done_json.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        log_x_attempt(
            {
                **base_log,
                "status": "completed",
                "best_epoch": best_epoch,
                "epochs_run": len(history),
                "best_es_mse": best_es_mse,
                "best_es_ic": best_es_ic,
                "seconds": total_sec,
            }
        )
        return model, meta
    except Exception:
        log_x_attempt(
            {
                **base_log,
                "status": "failed",
                "seconds": time.perf_counter() - t_all,
                "error": traceback.format_exc(),
            }
        )
        raise


def profile_model_10steps(
    model_name: ModelName,
    ds: DayCrossSectionDataset,
    fit_day_indices: np.ndarray,
    es_day_indices: np.ndarray,
    val_day_indices: np.ndarray,
    device: torch.device,
    n_steps: int = 10,
    days_per_batch: int = DAYS_PER_BATCH,
    gpu_cache: GPUFoldCache | None = None,
) -> dict[str, Any]:
    """Run a 10-step GPU profile (train + inference) for one model on Fold 2025."""
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    gc.collect()

    set_seed(20261128)
    model = build_model(model_name, n_sw_embeddings=ds.n_sw_embeddings, dropout=DROPOUT).to(device)
    n_params = count_parameters(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY, fused=(device.type == "cuda"))

    # 2 warmup steps (CUDA kernels & allocator stabilization)
    _ = train_one_epoch(
        model, optimizer, ds, fit_day_indices, device=device, epoch_seed=1,
        days_per_batch=days_per_batch, max_steps=2, gpu_cache=gpu_cache,
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    # Exact 10-step timing + sustained >=2.0s window for accurate nvidia-smi GPU util sampling
    tr_10_sec = 0.0
    steps_tr = 0
    with GPUMonitor(interval_sec=0.15) as mon_tr:
        t_win = time.perf_counter()
        rep = 0
        while rep == 0 or (time.perf_counter() - t_win < 2.2):
            _, s_sec, s_cnt = train_one_epoch(
                model, optimizer, ds, fit_day_indices, device=device, epoch_seed=2 + rep,
                days_per_batch=days_per_batch, max_steps=n_steps, gpu_cache=gpu_cache,
            )
            if rep == 0:
                tr_10_sec = s_sec
                steps_tr = s_cnt
            rep += 1
    tr_mon = mon_tr.summary()

    # Exact 10-step inference timing + sustained >=2.0s window for accurate nvidia-smi GPU util sampling
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    inf_10_sec = 0.0
    with GPUMonitor(interval_sec=0.15) as mon_inf:
        t_win = time.perf_counter()
        rep = 0
        while rep == 0 or (time.perf_counter() - t_win < 2.2):
            _, _, i_sec = evaluate_days(
                model, ds, val_day_indices, device=device,
                days_per_batch=days_per_batch, max_steps=n_steps, gpu_cache=gpu_cache, compute_ic=False,
            )
            if rep == 0:
                inf_10_sec = i_sec
            rep += 1
    inf_mon = mon_inf.summary()

    # Extrapolate seconds per full epoch on Fold 2025
    n_fit_batches = math.ceil(len(fit_day_indices) / days_per_batch)
    n_es_batches = math.ceil(len(es_day_indices) / days_per_batch)
    n_val_batches = math.ceil(len(val_day_indices) / days_per_batch)

    sec_per_tr_step = tr_10_sec / max(steps_tr, 1)
    sec_per_inf_step = inf_10_sec / max(min(n_steps, n_val_batches), 1)
    est_train_ep_sec = sec_per_tr_step * n_fit_batches
    est_es_ep_sec = sec_per_inf_step * n_es_batches
    est_ep_total_sec = est_train_ep_sec + est_es_ep_sec
    est_val_inf_sec = sec_per_inf_step * n_val_batches

    # Peak VRAM & RSS check
    peak_vram = max(tr_mon["peak_torch_reserved_gib"], inf_mon["peak_torch_reserved_gib"])
    peak_rss = max(tr_mon["peak_rss_gib"], inf_mon["peak_rss_gib"])

    res = dict(
        model=model_name,
        n_params=n_params,
        fold_profiled=ds.fold_year,
        n_steps=n_steps,
        days_per_batch=days_per_batch,
        n_fit_batches=n_fit_batches,
        n_es_batches=n_es_batches,
        n_val_batches=n_val_batches,
        train_10step_sec=tr_10_sec,
        infer_10step_sec=inf_10_sec,
        est_train_sec_per_epoch=est_train_ep_sec,
        est_es_sec_per_epoch=est_es_ep_sec,
        est_total_sec_per_epoch=est_ep_total_sec,
        est_val_infer_sec=est_val_inf_sec,
        train_gpu_util_mean_pct=tr_mon["mean_gpu_util_pct"],
        train_gpu_util_p50_pct=tr_mon["p50_gpu_util_pct"],
        train_gpu_util_max_pct=tr_mon["max_gpu_util_pct"],
        infer_gpu_util_mean_pct=inf_mon["mean_gpu_util_pct"],
        infer_gpu_util_p50_pct=inf_mon["p50_gpu_util_pct"],
        infer_gpu_util_max_pct=inf_mon["max_gpu_util_pct"],
        peak_vram_alloc_gib=max(tr_mon["peak_torch_alloc_gib"], inf_mon["peak_torch_alloc_gib"]),
        peak_vram_reserved_gib=peak_vram,
        peak_smi_vram_gib=max(tr_mon["peak_smi_vram_gib"], inf_mon["peak_smi_vram_gib"]),
        peak_rss_gib=peak_rss,
        vram_ok=bool(peak_vram <= MAX_VRAM_GIB),
        rss_ok=bool(peak_rss <= MAX_RSS_GIB),
    )

    del model, optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
    return res
