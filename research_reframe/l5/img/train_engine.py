"""High-throughput GPU training & inference engine for L5-IMG (v1.1).

Engineering optimizations (zero mathematical change to JKX protocol):
- Daily OHLC+amount+MA panel resides on GPU (~170 MiB VRAM); zero disk image I/O.
- Pre-renders super-batches (e.g. 16-32 mini-batches) in one vectorized GPU call, then steps
  strictly at `BATCH_SIZE = 128` with `Adam(lr=1e-5, fused=True)` and `BF16` autocast.
- Zero per-batch CPU-GPU syncs (loss accumulated on GPU, read once per epoch).
- Checkpoint-level resumability (`last.pt` / `best.pt` / `done.json`) + 1 retry on failure.
- Every fit recorded in `research_log/attempts.jsonl`.
"""
from __future__ import annotations

import datetime as dt
import gc
import json
import math
import shutil
import subprocess
import threading
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from ..probe.data import tree_rss_gib
from .config import (
    ATTEMPTS_PATH,
    BATCH_SIZE,
    LR,
    MAX_EPOCHS,
    MAX_RSS_GIB,
    MAX_VRAM_GIB,
    PATIENCE,
    WindowSpec,
)
from .model import JKX1DCNN, JKXCNN, count_parameters
from .renderer import GPUPanelRenderer


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def check_resources(stage: str) -> dict[str, float]:
    rss = tree_rss_gib()
    vram_alloc = torch.cuda.max_memory_allocated() / (2**30) if torch.cuda.is_available() else 0.0
    vram_res = torch.cuda.max_memory_reserved() / (2**30) if torch.cuda.is_available() else 0.0
    if rss > MAX_RSS_GIB:
        raise MemoryError(f"[{stage}] Process-tree RSS {rss:.2f} GiB exceeded {MAX_RSS_GIB:.1f} GiB")
    if vram_res > MAX_VRAM_GIB:
        raise MemoryError(f"[{stage}] Peak VRAM reserved {vram_res:.2f} GiB exceeded {MAX_VRAM_GIB:.1f} GiB")
    return dict(rss_gib=rss, peak_vram_alloc_gib=vram_alloc, peak_vram_reserved_gib=vram_res)


class GPUMonitor:
    """Background nvidia-smi & process-tree RSS sampler (matching l4/engineering_v2/resources.py)."""

    def __init__(self, interval_sec: float = 0.25):
        self.interval_sec = interval_sec
        self._stop = threading.Event()
        self.samples: list[dict[str, Any]] = []
        self._thread: threading.Thread | None = None

    def __enter__(self) -> "GPUMonitor":
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        cmd = shutil.which("nvidia-smi")

        def _loop() -> None:
            while not self._stop.is_set():
                rec: dict[str, Any] = dict(rss_gib=tree_rss_gib())
                if cmd:
                    out = subprocess.run(
                        [
                            cmd,
                            "--query-gpu=utilization.gpu,utilization.memory,memory.used,power.draw",
                            "--format=csv,noheader,nounits",
                        ],
                        capture_output=True,
                        text=True,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    )
                    try:
                        parts = [p.strip() for p in out.stdout.strip().splitlines()[0].split(",")]
                        rec["gpu_util"] = float(parts[0])
                        rec["mem_util"] = float(parts[1])
                        rec["vram_used_mib"] = float(parts[2])
                        rec["power_w"] = float(parts[3]) if parts[3] not in ("N/A", "[N/A]") else None
                    except Exception:
                        pass
                self.samples.append(rec)
                self._stop.wait(self.interval_sec)

        self._thread = threading.Thread(target=_loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def summary(self) -> dict[str, Any]:
        utils = [s["gpu_util"] for s in self.samples if "gpu_util" in s]
        rsss = [s["rss_gib"] for s in self.samples] or [tree_rss_gib()]
        vram_mib = [s["vram_used_mib"] for s in self.samples if "vram_used_mib" in s]
        return dict(
            n_samples=len(self.samples),
            mean_gpu_util_pct=float(np.mean(utils)) if utils else float("nan"),
            p50_gpu_util_pct=float(np.median(utils)) if utils else float("nan"),
            max_gpu_util_pct=float(np.max(utils)) if utils else float("nan"),
            peak_rss_gib=float(max(rsss)),
            peak_smi_vram_gib=float(max(vram_mib) / 1024.0) if vram_mib else float("nan"),
            peak_torch_alloc_gib=float(torch.cuda.max_memory_allocated() / (2**30)) if torch.cuda.is_available() else 0.0,
            peak_torch_reserved_gib=float(torch.cuda.max_memory_reserved() / (2**30)) if torch.cuda.is_available() else 0.0,
        )


def log_attempt(row: dict[str, Any]) -> None:
    record = {
        "trial_family": "l5_img_v1_1",
        "scope": "l5_img",
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        "test_access": False,
        "holdout_access": False,
        "rss_gib": round(tree_rss_gib(), 3),
        **row,
    }
    with ATTEMPTS_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=str, allow_nan=True, ensure_ascii=False) + "\n")


def _super_batch_size(spec: WindowSpec, mode: str) -> int:
    """Super-batch size (multiple of BATCH_SIZE=128) for amortized vectorized GPU rendering."""
    if mode == "1d":
        return 4096
    if spec.name == "I5":
        return 2048   # 2048 * 32 * 15 * 4B = 3.8 MiB
    if spec.name == "I20":
        return 1024   # 1024 * 64 * 60 * 4B = 15 MiB
    return 512        # I60: 512 * 96 * 180 * 4B = 34 MiB


def _infer_batch_size(spec: WindowSpec, mode: str) -> int:
    if mode == "1d":
        return 2048
    if spec.name == "I5":
        return 1024
    if spec.name == "I20":
        return 512
    return 256


def build_model(spec: WindowSpec, mode: str = "2d") -> nn.Module:
    if mode == "2d":
        return JKXCNN(spec)
    if mode == "1d":
        return JKX1DCNN(window=spec.window)
    raise ValueError(f"Unknown model mode: {mode}")


def _to_device_model(model: nn.Module, device: torch.device, mode: str) -> nn.Module:
    if mode == "2d" and device.type == "cuda":
        return model.to(device=device, memory_format=torch.channels_last)
    return model.to(device=device)


def _render_inputs(
    renderer: GPUPanelRenderer,
    s_t: torch.Tensor,
    d_t: torch.Tensor,
    mode: str,
) -> torch.Tensor:
    if mode == "2d":
        x, _, _ = renderer.render_batch(s_t, d_t, nan_invalid=False)
        if x.device.type == "cuda":
            x = x.to(memory_format=torch.channels_last)
        return x
    if mode == "1d":
        x, _ = renderer.render_1d_batch(s_t, d_t, nan_invalid=False)
        return x
    raise ValueError(f"Unknown mode: {mode}")


def train_one_epoch(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    renderer: GPUPanelRenderer,
    sym_gpu: torch.Tensor,
    day_gpu: torch.Tensor,
    y_gpu: torch.Tensor,
    epoch_seed: int,
    mode: str = "2d",
    use_bf16: bool = True,
) -> tuple[float, float]:
    """Run one full training epoch strictly at `BATCH_SIZE = 128` on GPU."""
    model.train()
    n = int(sym_gpu.shape[0])
    gen = torch.Generator(device=sym_gpu.device)
    gen.manual_seed(int(epoch_seed))
    perm = torch.randperm(n, generator=gen, device=sym_gpu.device, dtype=torch.long)

    s_shuf = sym_gpu.index_select(0, perm)
    d_shuf = day_gpu.index_select(0, perm)
    y_shuf = y_gpu.index_select(0, perm)

    sb = _super_batch_size(renderer.spec, mode)
    loss_sum = torch.zeros((), device=sym_gpu.device, dtype=torch.float64)
    cuda = sym_gpu.device.type == "cuda"

    t0 = time.perf_counter()
    for s0 in range(0, n, sb):
        s1 = min(s0 + sb, n)
        x_chunk = _render_inputs(renderer, s_shuf[s0:s1], d_shuf[s0:s1], mode)
        y_chunk = y_shuf[s0:s1]
        chunk_len = s1 - s0

        for b0 in range(0, chunk_len, BATCH_SIZE):
            b1 = min(b0 + BATCH_SIZE, chunk_len)
            xb = x_chunk[b0:b1]
            yb = y_chunk[b0:b1]

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda and use_bf16):
                logits = model(xb)
                loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            loss_sum += loss.detach().to(torch.float64) * float(b1 - b0)

    if cuda:
        torch.cuda.synchronize()
    secs = time.perf_counter() - t0
    mean_loss = float((loss_sum / max(n, 1)).item())
    if not math.isfinite(mean_loss):
        raise RuntimeError(f"Non-finite training loss: {mean_loss}")
    return mean_loss, secs


@torch.inference_mode()
def evaluate_loss(
    model: nn.Module,
    criterion: nn.Module,
    renderer: GPUPanelRenderer,
    sym_gpu: torch.Tensor,
    day_gpu: torch.Tensor,
    y_gpu: torch.Tensor,
    mode: str = "2d",
    use_bf16: bool = True,
) -> tuple[float, float]:
    """Compute exact cross-entropy loss on early-stopping validation set."""
    model.eval()
    n = int(sym_gpu.shape[0])
    ib = _infer_batch_size(renderer.spec, mode)
    loss_sum = torch.zeros((), device=sym_gpu.device, dtype=torch.float64)
    cuda = sym_gpu.device.type == "cuda"

    t0 = time.perf_counter()
    for b0 in range(0, n, ib):
        b1 = min(b0 + ib, n)
        xb = _render_inputs(renderer, sym_gpu[b0:b1], day_gpu[b0:b1], mode)
        yb = y_gpu[b0:b1]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda and use_bf16):
            logits = model(xb)
            loss = criterion(logits, yb)
        loss_sum += loss.to(torch.float64) * float(b1 - b0)

    if cuda:
        torch.cuda.synchronize()
    secs = time.perf_counter() - t0
    mean_loss = float((loss_sum / max(n, 1)).item())
    if not math.isfinite(mean_loss):
        raise RuntimeError(f"Non-finite validation loss: {mean_loss}")
    return mean_loss, secs


@torch.inference_mode()
def predict_probs(
    model: nn.Module,
    renderer: GPUPanelRenderer,
    sym_idx: np.ndarray,
    day_idx: np.ndarray,
    valid_mask: np.ndarray,
    mode: str = "2d",
    use_bf16: bool = True,
) -> tuple[np.ndarray, float]:
    """Predict P(hold_resid5 > 0) for every row; invalid windows (`~valid_mask`) receive NaN."""
    model.eval()
    n = len(sym_idx)
    probs = np.full(n, np.nan, dtype=np.float32)
    valid_pos = np.flatnonzero(valid_mask)
    if len(valid_pos) == 0:
        return probs, 0.0

    dev = renderer.device
    cuda = dev.type == "cuda"
    s_gpu = torch.from_numpy(sym_idx[valid_pos].astype(np.int64)).to(dev)
    d_gpu = torch.from_numpy(day_idx[valid_pos].astype(np.int64)).to(dev)
    out_gpu = torch.empty(len(valid_pos), device=dev, dtype=torch.float32)
    ib = _infer_batch_size(renderer.spec, mode)

    t0 = time.perf_counter()
    for b0 in range(0, len(valid_pos), ib):
        b1 = min(b0 + ib, len(valid_pos))
        xb = _render_inputs(renderer, s_gpu[b0:b1], d_gpu[b0:b1], mode)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda and use_bf16):
            logits = model(xb)
        p1 = torch.softmax(logits.float(), dim=1)[:, 1]
        out_gpu[b0:b1] = p1

    if cuda:
        torch.cuda.synchronize()
    secs = time.perf_counter() - t0
    probs[valid_pos] = out_gpu.cpu().numpy()
    return probs, secs


def fit_cnn_resumable(
    run_id: str,
    spec: WindowSpec,
    renderer: GPUPanelRenderer,
    fit_sym: np.ndarray,
    fit_day: np.ndarray,
    fit_y: np.ndarray,
    es_sym: np.ndarray,
    es_day: np.ndarray,
    es_y: np.ndarray,
    seed: int,
    ckpt_dir: Path,
    mode: str = "2d",
    max_epochs: int = MAX_EPOCHS,
    patience: int = PATIENCE,
    use_bf16: bool = True,
    extra_log: dict[str, Any] | None = None,
    keep_best_weights: bool = True,
) -> tuple[nn.Module, dict[str, Any]]:
    """Train one JKX CNN (or 1D-CNN) seed with checkpoint-level resume and 1 automatic retry."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    last_pt = ckpt_dir / "last.pt"
    best_pt = ckpt_dir / "best.pt"
    done_json = ckpt_dir / "done.json"

    device = renderer.device
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")

    if done_json.exists() and best_pt.exists():
        meta = json.loads(done_json.read_text(encoding="utf-8"))
        model = _to_device_model(build_model(spec, mode=mode), device, mode)
        state = torch.load(best_pt, map_location=device, weights_only=True)
        model.load_state_dict(state["model"])
        model.eval()
        return model, meta

    last_err: Exception | None = None
    for attempt in range(2):  # 1 retry per task
        try:
            set_seed(seed)
            model = _to_device_model(build_model(spec, mode=mode), device, mode)
            n_params = count_parameters(model)
            cuda = device.type == "cuda"
            optimizer = torch.optim.Adam(model.parameters(), lr=LR, fused=cuda)
            criterion = nn.CrossEntropyLoss()

            start_epoch = 0
            best_loss = float("inf")
            best_epoch = -1
            bad_epochs = 0
            history: list[dict[str, Any]] = []

            if last_pt.exists():
                saved = torch.load(last_pt, map_location=device, weights_only=False)
                model.load_state_dict(saved["model"])
                optimizer.load_state_dict(saved["optimizer"])
                start_epoch = int(saved["epoch"]) + 1
                best_loss = float(saved["best_loss"])
                best_epoch = int(saved["best_epoch"])
                bad_epochs = int(saved["bad_epochs"])
                history = list(saved["history"])

            base_log = dict(
                run_id=run_id,
                window=spec.name,
                mode=mode,
                seed=seed,
                attempt=attempt + 1,
                n_params=n_params,
                fit_rows=int(len(fit_sym)),
                es_rows=int(len(es_sym)),
                lr=LR,
                batch_size=BATCH_SIZE,
                patience=patience,
                bf16=use_bf16,
                **(extra_log or {}),
            )
            log_attempt({**base_log, "status": "started", "resume_from_epoch": start_epoch})

            fit_s_gpu = torch.from_numpy(fit_sym.astype(np.int64)).to(device)
            fit_d_gpu = torch.from_numpy(fit_day.astype(np.int64)).to(device)
            fit_y_gpu = torch.from_numpy(fit_y.astype(np.int64)).to(device)
            es_s_gpu = torch.from_numpy(es_sym.astype(np.int64)).to(device)
            es_d_gpu = torch.from_numpy(es_day.astype(np.int64)).to(device)
            es_y_gpu = torch.from_numpy(es_y.astype(np.int64)).to(device)

            t_all = time.perf_counter()
            stop_reason = "max_epochs"
            for epoch in range(start_epoch, max_epochs):
                tr_loss, tr_sec = train_one_epoch(
                    model,
                    optimizer,
                    criterion,
                    renderer,
                    fit_s_gpu,
                    fit_d_gpu,
                    fit_y_gpu,
                    epoch_seed=seed * 1000 + epoch,
                    mode=mode,
                    use_bf16=use_bf16,
                )
                es_loss, es_sec = evaluate_loss(
                    model,
                    criterion,
                    renderer,
                    es_s_gpu,
                    es_d_gpu,
                    es_y_gpu,
                    mode=mode,
                    use_bf16=use_bf16,
                )
                improved = es_loss < best_loss - 1e-7
                if improved:
                    best_loss = es_loss
                    best_epoch = epoch
                    bad_epochs = 0
                    tmp_best = ckpt_dir / "best.pt.tmp"
                    torch.save({"model": model.state_dict(), "epoch": epoch, "es_loss": es_loss}, tmp_best)
                    tmp_best.replace(best_pt)
                else:
                    bad_epochs += 1

                rec = dict(
                    epoch=epoch,
                    train_loss=tr_loss,
                    es_loss=es_loss,
                    train_sec=tr_sec,
                    es_sec=es_sec,
                    improved=improved,
                    bad_epochs=bad_epochs,
                )
                history.append(rec)

                tmp_last = ckpt_dir / "last.pt.tmp"
                torch.save(
                    {
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "epoch": epoch,
                        "best_loss": best_loss,
                        "best_epoch": best_epoch,
                        "bad_epochs": bad_epochs,
                        "history": history,
                    },
                    tmp_last,
                )
                tmp_last.replace(last_pt)
                check_resources(f"{run_id}:ep{epoch}")

                if bad_epochs >= patience:
                    stop_reason = "early_stopping"
                    break

            total_secs = time.perf_counter() - t_all
            res_stats = check_resources(f"{run_id}:done")
            # Remove optimizer checkpoint after completion to stay well within 3 GiB disk budget
            if last_pt.exists():
                last_pt.unlink()

            best_state = torch.load(best_pt, map_location=device, weights_only=True)
            model.load_state_dict(best_state["model"])
            model.eval()
            if not keep_best_weights and best_pt.exists():
                best_pt.unlink()

            meta = dict(
                **base_log,
                status="completed",
                best_epoch=best_epoch,
                best_es_loss=best_loss,
                epochs_run=len(history),
                stop_reason=stop_reason,
                total_seconds=total_secs,
                history=history,
                **res_stats,
            )
            done_json.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            log_attempt({k: v for k, v in meta.items() if k != "history"})
            del fit_s_gpu, fit_d_gpu, fit_y_gpu, es_s_gpu, es_d_gpu, es_y_gpu, optimizer
            gc.collect()
            if cuda:
                torch.cuda.empty_cache()
            return model, meta
        except Exception as exc:
            last_err = exc
            log_attempt(
                dict(
                    run_id=run_id,
                    window=spec.name,
                    mode=mode,
                    seed=seed,
                    attempt=attempt + 1,
                    status="failed",
                    error=traceback.format_exc(),
                    **(extra_log or {}),
                )
            )
            if torch.cuda.is_available():
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
            gc.collect()
            if attempt == 0:
                print(f"[RETRY] {run_id} attempt 1 failed ({exc}); retrying once...", flush=True)
                continue
            raise last_err
    raise RuntimeError(f"Unreachable retry failure for {run_id}")
