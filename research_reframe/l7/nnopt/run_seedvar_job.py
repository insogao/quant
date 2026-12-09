"""Path-agnostic GPU runner for batch `nnopt_seedvar_b1` (E049 descriptive seed-variance study).

Supports both Google Colab (`colab_l4`, 24GB L4, native BF16) and Kaggle (`kaggle_t4`, 2x T4,
read-only `/kaggle/input/...`, `AMP_DTYPE=fp16` with GradScaler, `--device-index` pinning).

Reuses `research_reframe.common.tabular_nn` and `research_reframe.common.walkforward` verbatim
with the frozen v0.2 selection-span configurations for `N2_expanding_M` (j1..j3) and
`N4_pre_expanding_M` (j4..j6), using new independent seed sets (101, 202, 303).

Operator guarantees:
1. Shared local SSD data copy per VM (`--local-dir`), guarded by an exclusive lock file
   (`.stage.lock`) with SHA256 skip-if-valid verification. Never writes to `--drive-batch-dir`
   (works with read-only `/kaggle/input/...`). All jobs open `.npy` feature arrays with
   `np.load(..., mmap_mode='r')` to share the OS page cache.
2. Sets `PYTORCH_CUDA_ALLOC_CONF` before importing PyTorch, pins GPU via `--device-index`, and
   caps per-process VRAM fraction (default 0.22 for 4-way Colab L4 packing; e.g. 0.85 for 1-per-T4).
3. Supports optional env var `AMP_DTYPE` (`bf16` default — exact unmodified `tabular_nn.py` path
   with unchanged numerics; `fp16` — `torch.float16` autocast + `GradScaler` for T4).
4. Fixes all Python/NumPy/PyTorch/CUDA seeds deterministically per job and refit.
5. Atomically checkpoints after every refit (tmp -> fsync -> rename) to `<output-dir>/ckpt/`
   and resumes cleanly from the last completed refit on restart.
6. Writes predictions parquet matching local `N4_pre_expanding_M.parquet` schema
   (`symbol: String, date: Date, day_id: Int64, prediction: Float32`, zstd), plus `log.txt`,
   `telemetry.json` (amp_dtype, gpu_name, torch_version, sec/refit, peak VRAM, GPU util),
   and an atomic `<output-dir>/DONE` JSON marker on successful full completion.
7. Enforces `--max-hours` wall-time guard and hard `date <= 2024-12-31` boundary check.
"""
from __future__ import annotations

import os
import sys

# MUST set allocator & thread env vars BEFORE importing torch / polars / numpy
if sys.platform != "win32":
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True,max_split_size_mb:64")
    os.environ.setdefault("POLARS_MAX_THREADS", "2")
else:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:64")
    os.environ.setdefault("POLARS_MAX_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import contextlib
import datetime as dt
import gc
import hashlib
import json
import math
import random
import shutil
import tarfile
import time
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Frozen v0.2 selection-span constants (from n1_selection.json, n3_n4_sel_cache.json, n_rungs.py)
# ---------------------------------------------------------------------------
ORIG_SEED: int = 20261128
SEED_SET_STRIDE: int = 10_000  # 101->+1,010,000, 202->+2,020,000, 303->+3,030,000 (strictly disjoint from orig)

BEST_PARAMS: dict[str, Any] = {
    "depth": 2,
    "width": 512,
    "loss_type": "pearson_ic",
    "multi_task": False,
    "dropout": 0.25,
    "weight_decay": 0.005,
    "lr": 0.001,
}
INPUT_MODE: str = "raw"
N_MEMBERS: int = 8
DPB_N2: int = 1
N2_EPOCHS: int = 2
N2_SWA_LAST_FRAC: float = 0.50
N4_FT_WINDOW: str = "expanding"
N4_L2_SP_LAMBDA: float = 0.01
N4_PRE_EPOCHS: int = 2
N4_FT_EPOCHS: int = 2
N4_SWA_LAST_FRAC: float = 0.25

TEST_START: dt.date = dt.date(2022, 1, 1)
TEST_END: dt.date = dt.date(2024, 12, 31)

# Walk-forward overrides for N2 jobs (defaults == the frozen 2022–2024 monthly NNOPT schedule).
# hist_oos_k3 (E054): span 2013-01-01..2021-12-31, quarterly, fc_start 2011-03-01, data tag 2011_2021, cap 2021-12-31.
WF: dict[str, Any] = {"start": TEST_START, "end": TEST_END, "step": "monthly", "fc_start": None, "tag": "2020_2024",
                      "cap": None, "fold_subset": None}


def _wf_assert_cap(df: Any, name: str) -> None:
    if WF["cap"] is not None:
        mx = df["date"].max()
        assert mx is not None and mx <= WF["cap"], f"{name}: max(date)={mx} > cap {WF['cap']}"


def _wf_fold_selected(fi: int) -> bool:
    fs = WF["fold_subset"]
    return fs is None or (fi % 2 == 0 if fs == "even" else fi % 2 == 1)

MKT_STATE_COLS: tuple[str, ...] = (
    "mkt_ew_vol20",
    "mkt_cs_disp",
    "mkt_breadth",
    "mkt_amt_z",
    "mkt_ew_ret5",
    "mkt_ew_ret20",
)

JOBS: dict[str, dict[str, Any]] = {
    "j1": {"model": "N2_expanding_M", "seed_set": 101, "needs_2011_2019": False, "pool": "kaggle_t4"},
    "j2": {"model": "N2_expanding_M", "seed_set": 202, "needs_2011_2019": False, "pool": "kaggle_t4"},
    "j3": {"model": "N2_expanding_M", "seed_set": 303, "needs_2011_2019": False, "pool": "kaggle_t4"},
    "j4": {"model": "N4_pre_expanding_M", "seed_set": 101, "needs_2011_2019": True, "pool": "colab_l4"},
    "j5": {"model": "N4_pre_expanding_M", "seed_set": 202, "needs_2011_2019": True, "pool": "colab_l4"},
    "j6": {"model": "N4_pre_expanding_M", "seed_set": 303, "needs_2011_2019": True, "pool": "colab_l4"},
    # Batch nnopt_daeseed_k1 (E050): plain N2 vs DAE N2, paired by seed, all fp16 on Kaggle T4.
    "k1": {"model": "N2_expanding_M", "seed_set": 101, "needs_2011_2019": False, "pool": "kaggle_t4"},
    "k2": {"model": "N2_expanding_M", "seed_set": 202, "needs_2011_2019": False, "pool": "kaggle_t4"},
    "k3": {"model": "N2_expanding_M", "seed_set": 303, "needs_2011_2019": False, "pool": "kaggle_t4"},
    "k4": {"model": "N2_dae_expanding_M", "seed_set": 101, "needs_2011_2019": False, "pool": "kaggle_t4"},
    "k5": {"model": "N2_dae_expanding_M", "seed_set": 202, "needs_2011_2019": False, "pool": "kaggle_t4"},
    "k6": {"model": "N2_dae_expanding_M", "seed_set": 303, "needs_2011_2019": False, "pool": "kaggle_t4"},
    # hist_oos_k3 (E054): historical OOS N2 predictions 2013–2021 (quarterly, fp16 T4), seed set 101.
    "h1": {"model": "N2_expanding_M", "seed_set": 101, "needs_2011_2019": False, "pool": "kaggle_t4"},
}

# Feature matrix per model: plain N2/N4 use the frozen `raw` input mode; the frozen DAE winner
# `N1b_1_dae_sig01` was selected and run on rank-gauss inputs (`x_rg`, see v02b_dae_n2_n4.py).
X_FILE_2020_2024: dict[str, str] = {
    "N2_expanding_M": "x_raw_2020_2024.npy",
    "N4_pre_expanding_M": "x_raw_2020_2024.npy",
    "N2_dae_expanding_M": "x_rg_2020_2024.npy",
}

DATA_FILES_2020_2024: tuple[str, ...] = (
    "meta_2020_2024.parquet",
    "x_raw_2020_2024.npy",
    "mkt_state_2020_2024.parquet",
)
DATA_FILES_2011_2019: tuple[str, ...] = (
    "meta_2011_2019.parquet",
    "x_raw_2011_2019.npy",
    "mkt_state_2011_2019.parquet",
)


def resolve_amp_dtype() -> str:
    raw = os.environ.get("AMP_DTYPE", "bf16").strip().lower()
    if raw not in ("bf16", "fp16"):
        raise ValueError(f"Unsupported AMP_DTYPE={raw!r}; expected 'bf16' or 'fp16'")
    return raw


class JobLogger:
    """Writes timestamped log lines to both stdout and `<output_dir>/log.txt`."""

    def __init__(self, log_path: Path) -> None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_path = log_path

    def log(self, msg: str) -> None:
        ts = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        line = f"[{ts}] {msg}"
        print(line, flush=True)
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
            f.flush()


@contextlib.contextmanager
def _stage_lock(lock_path: Path):
    """Cross-process exclusive lock on POSIX (safe no-op on Windows)."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    if sys.platform == "win32":
        yield
        return
    import fcntl

    with lock_path.open("a+", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_expected_sha256(src_data_dir: Path) -> dict[str, str]:
    manifest_p = src_data_dir / "data_manifest.json"
    if manifest_p.exists():
        dm = json.loads(manifest_p.read_text(encoding="utf-8"))
        return {str(e["filename"]): str(e["sha256"]).lower() for e in dm.get("files", [])}
    sums_p = src_data_dir / "SHA256SUMS.txt"
    if sums_p.exists():
        out: dict[str, str] = {}
        for line in sums_p.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) >= 2:
                out[parts[1]] = parts[0].lower()
        return out
    return {}


def _copy_file_atomic(src: Path, dst: Path) -> str:
    """Atomically copy `src -> dst` (tmp -> fsync -> rename) while computing SHA256."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
    h = hashlib.sha256()
    with src.open("rb") as fin, tmp.open("wb") as fout:
        while True:
            buf = fin.read(8 << 20)
            if not buf:
                break
            h.update(buf)
            fout.write(buf)
        fout.flush()
        os.fsync(fout.fileno())
    os.replace(tmp, dst)
    return h.hexdigest()


def _find_input_file(batch_dir: Path, subdir: str, filename: str) -> Path:
    """Locate `<batch_dir>/<subdir>/<filename>`, falling back to flat `<batch_dir>/<filename>` (Kaggle datasets)."""
    p1 = batch_dir / subdir / filename
    if p1.exists():
        return p1
    p2 = batch_dir / filename
    if p2.exists():
        return p2
    return p1


def stage_code_and_data(
    *,
    drive_batch_dir: Path,
    local_dir: Path,
    needs_2011_2019: bool,
    code_dir_override: Path | None,
    local_data_dir_override: Path | None,
    logger: JobLogger,
    x_file_2020_2024: str = "x_raw_2020_2024.npy",
) -> tuple[Path, Path]:
    """Ensure `research_reframe` code and required data files are on fast local SSD.

    Strictly read-only with respect to `drive_batch_dir` (compatible with `/kaggle/input/...`).
    Guarded by an exclusive lock file in `local_dir` so the first job copies once and concurrent
    jobs wait on the lock, verify SHA256, and reuse the shared local copy via `mmap_mode='r'`.
    """
    local_dir.mkdir(parents=True, exist_ok=True)
    lock_path = local_dir / ".stage.lock"

    # 1. Code staging
    if code_dir_override is not None:
        src_root = code_dir_override
        logger.log(f"[Stage] Using code_dir override: {src_root}")
    else:
        tar_path = _find_input_file(drive_batch_dir, "code", "code.tar.gz")
        src_root = local_dir / "src"
        marker = src_root / ".code_staged.json"
        with _stage_lock(lock_path):
            assert tar_path.exists(), f"Missing code tarball under {drive_batch_dir}: {tar_path}"
            tar_sha = _sha256_file(tar_path)
            already = False
            if marker.exists():
                try:
                    already = json.loads(marker.read_text(encoding="utf-8")).get("sha256") == tar_sha
                except Exception:
                    already = False
            if not already:
                t0 = time.perf_counter()
                src_root.mkdir(parents=True, exist_ok=True)
                with tarfile.open(tar_path, "r:gz") as tf:
                    if sys.version_info >= (3, 12):
                        tf.extractall(src_root, filter="data")
                    else:
                        tf.extractall(src_root)
                _atomic_write_json(marker, {"sha256": tar_sha, "size": tar_path.stat().st_size})
                logger.log(f"[Stage] Extracted {tar_path.name} (sha256={tar_sha[:12]}...) -> {src_root} in {time.perf_counter()-t0:.1f}s")
            else:
                logger.log(f"[Stage] Code already staged and SHA256-matched at {src_root}")

    # 2. Data staging (skip if file exists AND SHA256 matches; otherwise atomic copy + SHA256 verify)
    if local_data_dir_override is not None:
        data_root = local_data_dir_override
        logger.log(f"[Stage] Using local_data_dir override (no copy): {data_root}")
    else:
        src_data_dir = (drive_batch_dir / "data") if (drive_batch_dir / "data").is_dir() else drive_batch_dir
        data_root = local_dir / "data"
        files_2020 = [x_file_2020_2024 if fn.startswith("x_raw_") else fn for fn in DATA_FILES_2020_2024]
        req_files = files_2020 + (list(DATA_FILES_2011_2019) if needs_2011_2019 else [])
        expected_sha = _load_expected_sha256(src_data_dir)

        with _stage_lock(lock_path):
            data_root.mkdir(parents=True, exist_ok=True)
            t0 = time.perf_counter()
            copied = 0
            for fn in req_files:
                sp = src_data_dir / fn
                dp = data_root / fn
                assert sp.exists(), f"Missing data file: {sp}"
                exp_hash = expected_sha.get(fn)
                if exp_hash is None:
                    exp_hash = _sha256_file(sp)

                if dp.exists() and dp.stat().st_size == sp.stat().st_size:
                    got_hash = _sha256_file(dp)
                    if got_hash == exp_hash:
                        logger.log(f"[Stage] Reusing shared {fn} (SHA256 verified: {got_hash[:12]}...)")
                        continue
                    logger.log(f"[Stage] SHA256 mismatch on existing {fn}; re-copying...")

                tf0 = time.perf_counter()
                copied_hash = _copy_file_atomic(sp, dp)
                assert copied_hash == exp_hash, f"SHA256 mismatch after copying {fn}: {copied_hash} != {exp_hash}"
                copied += 1
                logger.log(
                    f"[Stage] Copied & SHA256-verified {fn} ({dp.stat().st_size/2**20:.1f} MiB, "
                    f"sha256={copied_hash[:12]}...) in {time.perf_counter()-tf0:.1f}s"
                )
            logger.log(
                f"[Stage] Data ready at {data_root} ({copied} copied, {len(req_files)-copied} reused) in {time.perf_counter()-t0:.1f}s"
            )

    return src_root, data_root


def _atomic_write_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as f:
        f.write(json.dumps(obj, indent=2, default=str) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _atomic_write_done(
    *,
    done_path: Path,
    job_id: str,
    model_name: str,
    seed_set: str | int,
    refits_completed: int,
    out_parquet: Path,
    output_rows: int,
) -> dict[str, Any]:
    payload = {
        "job_id": job_id,
        "model": model_name,
        "seed_set": seed_set,
        "finished_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "refits_completed": int(refits_completed),
        "output_path": str(out_parquet),
        "output_rows": int(output_rows),
        "output_sha256": _sha256_file(out_parquet),
    }
    _atomic_write_json(done_path, payload)
    return payload


def _atomic_save_ckpt_npz(ckpt_path: Path, local_tmp_dir: Path, **arrays: Any) -> None:
    import numpy as np

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    local_tmp_dir.mkdir(parents=True, exist_ok=True)
    local_tmp = local_tmp_dir / f"{ckpt_path.stem}.{os.getpid()}.npz"
    np.savez(local_tmp, **arrays)
    drive_tmp = ckpt_path.with_name(f".{ckpt_path.name}.tmp.{os.getpid()}")
    with local_tmp.open("rb") as fin, drive_tmp.open("wb") as fout:
        shutil.copyfileobj(fin, fout, length=8 << 20)
        fout.flush()
        os.fsync(fout.fileno())
    os.replace(drive_tmp, ckpt_path)
    try:
        local_tmp.unlink()
    except OSError:
        pass


def _atomic_save_ckpt_pt(ckpt_path: Path, local_tmp_dir: Path, payload: dict[str, Any]) -> None:
    import torch

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    local_tmp_dir.mkdir(parents=True, exist_ok=True)
    local_tmp = local_tmp_dir / f"{ckpt_path.stem}.{os.getpid()}.pt"
    torch.save(payload, local_tmp)
    drive_tmp = ckpt_path.with_name(f".{ckpt_path.name}.tmp.{os.getpid()}")
    with local_tmp.open("rb") as fin, drive_tmp.open("wb") as fout:
        shutil.copyfileobj(fin, fout, length=8 << 20)
        fout.flush()
        os.fsync(fout.fileno())
    os.replace(drive_tmp, ckpt_path)
    try:
        local_tmp.unlink()
    except OSError:
        pass


def fix_all_seeds(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def _train_model(
    ds_train: Any,
    cfg: Any,
    *,
    amp_dtype: str,
    init_state_dict: dict[str, Any] | None = None,
    pretrained_ref_state: dict[str, Any] | None = None,
    monitor_stage: str | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Train via unmodified `tabular_nn.train_tabular_nn` for `bf16` (default, unchanged numerics),
    or `torch.float16` + `GradScaler` for `fp16` (Kaggle T4 without native BF16)."""
    from research_reframe.common.tabular_nn import (
        TabularResMLP,
        _gather_day_batch,
        compute_day_cross_sectional_loss,
        train_tabular_nn,
    )

    if amp_dtype == "bf16":
        return train_tabular_nn(
            ds_train,
            cfg,
            init_state_dict=init_state_dict,
            pretrained_ref_state=pretrained_ref_state,
            monitor_stage=monitor_stage,
        )

    # FP16 + GradScaler path (reuses exact TabularResMLP, loss, optimizer, cosine LR, SWA)
    import numpy as np
    import torch
    import torch.nn as nn
    from research_reframe.common.resources import Monitor, enforce_tree_limit, tree_rss_gib

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    device = ds_train.device
    model = TabularResMLP(cfg).to(device)
    if init_state_dict is not None:
        model.load_state_dict(init_state_dict, strict=True)

    ref_params: list[tuple[nn.Parameter, torch.Tensor]] = []
    if pretrained_ref_state is not None and cfg.l2_sp_lambda > 0.0:
        for name, p in model.named_parameters():
            if name in pretrained_ref_state and p.requires_grad:
                ref_params.append((p, pretrained_ref_state[name].to(device=device, dtype=torch.float32).detach()))

    use_cuda = device.type == "cuda"
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, fused=use_cuda)

    b_days = max(1, min(cfg.days_per_batch, ds_train.n_days))
    steps_per_epoch = max(1, math.ceil(ds_train.n_days / b_days))
    total_steps = cfg.epochs * steps_per_epoch

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(total_steps, 1), eta_min=0.05 * cfg.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)
    swa_state: dict[str, torch.Tensor] | None = None
    swa_count = 0

    rng = np.random.default_rng(cfg.seed)
    mon = Monitor() if monitor_stage is not None else None
    if mon is not None:
        mon.__enter__()
    t0 = time.perf_counter()

    model.train()
    loss_acc = torch.zeros((), device=device, dtype=torch.float32)
    step = 0

    try:
        for ep in range(cfg.epochs):
            perm = rng.permutation(ds_train.n_days)
            for s0 in range(0, ds_train.n_days, b_days):
                batch_d = perm[s0 : s0 + b_days]
                xn, xna, yb, yv, sl, dw = _gather_day_batch(ds_train, batch_d)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_cuda):
                    preds = model(xn, xna)
                    loss = compute_day_cross_sectional_loss(
                        preds,
                        yb,
                        yv,
                        sl,
                        dw,
                        loss_type=cfg.loss_type,
                        multi_task=cfg.multi_task,
                        tau_y=cfg.listnet_tau_y,
                        tau_p=cfg.listnet_tau_p,
                    )
                    if ref_params:
                        l2sp = torch.zeros((), device=device, dtype=torch.float32)
                        for p, p_ref in ref_params:
                            l2sp = l2sp + (p.float() - p_ref).square().sum()
                        loss = loss + (0.5 * cfg.l2_sp_lambda) * l2sp
                scaler.scale(loss).backward()
                if cfg.grad_clip > 0.0:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                scaler.step(opt)
                scaler.update()
                scheduler.step()
                loss_acc = loss_acc + loss.detach()
                step += 1

            if ep >= int(math.floor((1.0 - cfg.swa_last_frac) * cfg.epochs)):
                with torch.no_grad():
                    if swa_state is None:
                        swa_state = {k: v.detach().float().clone() for k, v in model.state_dict().items()}
                        swa_count = 1
                    else:
                        swa_count += 1
                        inv_c = 1.0 / float(swa_count)
                        for k, v in model.state_dict().items():
                            swa_state[k].mul_(1.0 - inv_c).add_(v.detach().float(), alpha=inv_c)

        if swa_state is not None:
            model.load_state_dict(swa_state, strict=True)
        if use_cuda:
            torch.cuda.synchronize(device)
    finally:
        if mon is not None:
            mon.__exit__(None, None, None)

    elapsed = time.perf_counter() - t0
    mon_stats = mon.result() if mon is not None else None
    peak_alloc = round(float(torch.cuda.max_memory_allocated(device)) / (1024**3), 3) if use_cuda else 0.0
    peak_res = round(float(torch.cuda.max_memory_reserved(device)) / (1024**3), 3) if use_cuda else 0.0
    del opt, scheduler, scaler, swa_state, ref_params
    enforce_tree_limit()

    info: dict[str, Any] = {
        "steps": int(step),
        "swa_count": int(swa_count),
        "mean_loss": float(loss_acc.item() / max(step, 1)),
        "elapsed_sec": round(elapsed, 3),
        "sec_per_epoch": round(elapsed / max(cfg.epochs, 1), 3),
        "peak_vram_alloc_gib": peak_alloc,
        "peak_vram_reserved_gib": peak_res,
        "rss_gib": round(tree_rss_gib(), 2),
        "monitor": mon_stats,
    }
    return model, info


def _predict_model(model: Any, x_num: Any, x_nan: Any, *, device: str, amp_dtype: str, batch_rows: int = 8192) -> Any:
    """Predict via unmodified `tabular_nn.predict_tabular_nn` for `bf16`, or `float16` autocast for `fp16`."""
    from research_reframe.common.tabular_nn import predict_tabular_nn

    if amp_dtype == "bf16":
        return predict_tabular_nn(model, x_num, x_nan, batch_rows=batch_rows, device=device)

    import numpy as np
    import torch

    model.eval()
    dev = torch.device(device)
    use_amp = dev.type == "cuda"
    N = len(x_num)
    out = np.empty(N, dtype=np.float32)
    h5_idx = 1 if model.cfg.multi_task else 0
    feat_dtype = np.float16 if use_amp else np.float32
    with torch.no_grad():
        for st in range(0, N, batch_rows):
            en = min(N, st + batch_rows)
            xn = torch.from_numpy(np.ascontiguousarray(x_num[st:en], dtype=feat_dtype)).to(dev, non_blocking=True)
            xna = torch.from_numpy(np.ascontiguousarray(x_nan[st:en], dtype=feat_dtype)).to(dev, non_blocking=True)
            with torch.amp.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
                p = model(xn, xna)[:, :, h5_idx].mean(dim=1)
            out[st:en] = p.float().cpu().numpy()
    return out


# ---------------------------------------------------------------------------
# DAE variant — ported verbatim from `l7/nnopt/v02b_dae_n2_n4.py` (E047, frozen `N1b_1_dae_sig01`):
# `TabMDAENet`, `train_tabm_dae`, `predict_tabm_dae`. Only change: autocast dtype follows
# AMP_DTYPE (`bf16` = original numerics; `fp16` = float16 autocast + GradScaler for T4).
# ---------------------------------------------------------------------------
DAE_SIGMA: float = 0.1
DAE_LOSS_W: float = 0.5


def _make_dae_net(cfg: Any, dae_sigma: float = DAE_SIGMA) -> Any:
    import torch
    import torch.nn as nn
    from research_reframe.common.tabular_nn import TabularResMLP

    class TabMDAENet(nn.Module):
        def __init__(self, cfg: Any, dae_sigma: float) -> None:
            super().__init__()
            self.cfg = cfg
            self.dae_sigma = float(dae_sigma)
            self.trunk = TabularResMLP(cfg)
            self.decoder = nn.Sequential(
                nn.Linear(cfg.width, cfg.width // 2),
                nn.SiLU(),
                nn.Linear(cfg.width // 2, cfg.n_num_features),
            )

        def forward(self, x_num: torch.Tensor, x_nan: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            x_in = x_num
            if self.training and self.dae_sigma > 0.0:
                x_in = x_num + torch.randn_like(x_num) * self.dae_sigma
            h = self.trunk.forward_trunk(x_in, x_nan)  # (N, K, W)
            preds = self.trunk.head(h)                 # (N, K, 3)
            recon = self.decoder(h.mean(dim=1))        # (N, n_num_features)
            return preds, recon

    return TabMDAENet(cfg, dae_sigma)


def _train_dae(
    ds_train: Any,
    cfg: Any,
    *,
    amp_dtype: str,
    dae_sigma: float = DAE_SIGMA,
    dae_loss_w: float = DAE_LOSS_W,
) -> tuple[Any, dict[str, Any]]:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from research_reframe.common.resources import enforce_tree_limit
    from research_reframe.common.tabular_nn import _gather_day_batch, compute_day_cross_sectional_loss

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = ds_train.device
    if device.type == "cuda":
        torch.cuda.manual_seed_all(cfg.seed)

    model = _make_dae_net(cfg, dae_sigma).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, fused=(device.type == "cuda"))
    b_days = max(1, min(cfg.days_per_batch, ds_train.n_days))
    total_steps = cfg.epochs * max(1, math.ceil(ds_train.n_days / b_days))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(total_steps, 1), eta_min=0.05 * cfg.lr)

    rng = np.random.default_rng(cfg.seed)
    use_amp = device.type == "cuda"
    ac_dtype = torch.bfloat16 if amp_dtype == "bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == "fp16"))
    swa_state: dict[str, Any] | None = None
    swa_count = 0
    t0 = time.perf_counter()

    model.train()
    for ep in range(cfg.epochs):
        perm = rng.permutation(ds_train.n_days)
        for s0 in range(0, ds_train.n_days, b_days):
            batch_d = perm[s0 : s0 + b_days]
            xn, xna, yb, yv, sl, dw = _gather_day_batch(ds_train, batch_d)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=ac_dtype, enabled=use_amp):
                preds, recon = model(xn, xna)
                loss_ic = compute_day_cross_sectional_loss(
                    preds, yb, yv, sl, dw, loss_type=cfg.loss_type, multi_task=True,
                )
                loss = loss_ic + float(dae_loss_w) * F.mse_loss(recon.float(), xn.float())
            scaler.scale(loss).backward()
            if cfg.grad_clip > 0.0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(opt)
            scaler.update()
            sched.step()

        if ep >= int(math.floor((1.0 - cfg.swa_last_frac) * cfg.epochs)):
            with torch.no_grad():
                if swa_state is None:
                    swa_state = {k: v.detach().float().clone() for k, v in model.state_dict().items()}
                    swa_count = 1
                else:
                    swa_count += 1
                    inv_c = 1.0 / float(swa_count)
                    for k, v in model.state_dict().items():
                        swa_state[k].mul_(1.0 - inv_c).add_(v.detach().float(), alpha=inv_c)

        if device.type == "cuda":
            torch.cuda.empty_cache()

    if swa_state is not None:
        model.load_state_dict(swa_state, strict=True)
    if device.type == "cuda":
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - t0
    del opt, sched, swa_state, scaler
    enforce_tree_limit()
    return model, {"elapsed_sec": round(elapsed, 2), "sec_per_epoch": round(elapsed / max(cfg.epochs, 1), 2)}


def _predict_dae(model: Any, x_num: Any, x_nan: Any, *, device: str, amp_dtype: str, batch_rows: int = 8192) -> Any:
    """Eval-mode (zero noise) prediction using ONLY the `hold_resid5` head (index 1), mean over K members."""
    import numpy as np
    import torch

    model.eval()
    dev = torch.device(device)
    use_amp = dev.type == "cuda"
    ac_dtype = torch.bfloat16 if amp_dtype == "bf16" else torch.float16
    fd = np.float16 if use_amp else np.float32
    n = len(x_num)
    out = np.empty(n, dtype=np.float32)
    with torch.no_grad():
        for st in range(0, n, batch_rows):
            en = min(n, st + batch_rows)
            xn = torch.from_numpy(np.ascontiguousarray(x_num[st:en], dtype=fd)).to(dev, non_blocking=True)
            xna = torch.from_numpy(np.ascontiguousarray(x_nan[st:en], dtype=fd)).to(dev, non_blocking=True)
            with torch.amp.autocast(device_type=dev.type, dtype=ac_dtype, enabled=use_amp):
                preds, _ = model(xn, xna)
                p = preds[:, :, 1].mean(dim=1)
            out[st:en] = p.float().cpu().numpy()
    return out


def _extract_gpu_util(tr_info: dict[str, Any]) -> float | None:
    mon = tr_info.get("monitor")
    if not isinstance(mon, dict):
        return None
    val = mon.get("mean_gpu_utilization")
    if val is None:
        val = mon.get("mean_gpu_util")
    return float(val) if val is not None else None


def _build_telemetry(
    *,
    job_id: str,
    model_name: str,
    pool: str,
    seed_set: str | int,
    base_seed: int,
    seeds: list[int],
    status: str,
    refit_records: list[dict[str, Any]],
    refits_total: int,
    t_job_start: float,
    vram_fraction: float,
    device: str,
    device_index: int,
    amp_dtype: str,
) -> dict[str, Any]:
    import numpy as np
    import torch

    dev = torch.device(device)
    is_cuda = dev.type == "cuda" and torch.cuda.is_available()
    sec_refit = [r["refit_total_sec"] for r in refit_records if r.get("refit_total_sec") is not None]
    sec_ep = [r["sec_per_epoch"] for r in refit_records if r.get("sec_per_epoch") is not None]
    gpu_utils = [r["mean_gpu_util"] for r in refit_records if r.get("mean_gpu_util") is not None]
    peak_alloc = round(float(torch.cuda.max_memory_allocated(dev)) / (1024**3), 3) if is_cuda else 0.0
    peak_res = round(float(torch.cuda.max_memory_reserved(dev)) / (1024**3), 3) if is_cuda else 0.0
    gpu_name = torch.cuda.get_device_name(device_index) if is_cuda else "cpu"
    return {
        "batch": "nnopt_seedvar_b1",
        "experiment_id": "E049",
        "job_id": job_id,
        "pool": pool,
        "model": model_name,
        "input_mode": INPUT_MODE,
        "amp_dtype": amp_dtype,
        "seed_set": seed_set,
        "base_seed": base_seed,
        "seeds": seeds,
        "status": status,
        "device": device,
        "device_index": device_index if is_cuda else None,
        "gpu_name": gpu_name,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "vram_fraction": vram_fraction,
        "alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
        "refits_completed": len(refit_records),
        "refits_total": refits_total,
        "session_elapsed_sec": round(time.perf_counter() - t_job_start, 2),
        "cum_refit_elapsed_sec": round(float(sum(sec_refit)), 2) if sec_refit else 0.0,
        "mean_sec_per_refit": round(float(np.mean(sec_refit)), 2) if sec_refit else None,
        "mean_sec_per_epoch": round(float(np.mean(sec_ep)), 2) if sec_ep else None,
        "peak_vram_alloc_gib": max([peak_alloc] + [float(r.get("peak_vram_alloc_gib", 0.0)) for r in refit_records]),
        "peak_vram_reserved_gib": max([peak_res] + [float(r.get("peak_vram_reserved_gib", 0.0)) for r in refit_records]),
        "mean_gpu_util": round(float(np.mean(gpu_utils)), 1) if gpu_utils else None,
        "refits": refit_records,
    }


def _check_max_hours(t_job_start: float, max_hours: float, last_refit_sec: float | None, logger: JobLogger) -> bool:
    if max_hours <= 0.0:
        return False
    elapsed_hr = (time.perf_counter() - t_job_start) / 3600.0
    est_next_hr = (last_refit_sec / 3600.0) if last_refit_sec is not None else 0.0
    if elapsed_hr >= max_hours or (last_refit_sec is not None and (elapsed_hr + est_next_hr) > max_hours):
        logger.log(
            f"[MAX-HOURS GUARD] elapsed={elapsed_hr:.3f}h, est_next={est_next_hr:.3f}h, limit={max_hours:.3f}h -> stopping cleanly."
        )
        return True
    return False


def run_n2_job(
    *,
    job_id: str,
    pool: str,
    seed_set_label: str | int,
    base_seed: int,
    data_root: Path,
    output_dir: Path,
    local_tmp_dir: Path,
    out_parquet: Path,
    done_path: Path,
    max_hours: float,
    max_refits: int,
    vram_fraction: float,
    device: str,
    device_index: int,
    amp_dtype: str,
    logger: JobLogger,
    model_name: str = "N2_expanding_M",
) -> None:
    import numpy as np
    import polars as pl
    import torch

    from research_reframe.common.config import assert_max_date_le_2024
    from research_reframe.common.resources import tree_rss_gib
    from research_reframe.common.tabular_nn import GPUDayPackedDataset, TabularNNConfig, prepare_nn_inputs
    from research_reframe.common.walkforward import (
        FC_START_DEFAULT,
        build_refit_schedule,
        select_pred_indices,
        select_train_indices,
    )

    dev = torch.device(device)
    is_cuda = dev.type == "cuda"
    t_job_start = time.perf_counter()
    seeds = (base_seed, base_seed + 101, base_seed + 202)
    fix_all_seeds(base_seed)

    tag = WF["tag"]
    meta24 = pl.read_parquet(data_root / f"meta_{tag}.parquet")
    assert_max_date_le_2024(meta24, f"seedvar_meta_{tag}")
    _wf_assert_cap(meta24, "meta")
    mkt24 = pl.read_parquet(data_root / f"mkt_state_{tag}.parquet")
    assert_max_date_le_2024(mkt24, f"seedvar_mkt_{tag}")
    _wf_assert_cap(mkt24, "mkt_state")
    is_dae = model_name == "N2_dae_expanding_M"
    X24 = np.load(data_root / X_FILE_2020_2024[model_name].replace("2020_2024", tag), mmap_mode="r")
    assert X24.shape[0] == meta24.height, (X24.shape, meta24.height)
    xmkt24 = (
        meta24.select("date")
        .join(mkt24, on="date", how="left", maintain_order="left")
        .select(MKT_STATE_COLS)
        .to_numpy()
        .astype(np.float32)
    )

    rd24 = meta24["date"].to_numpy().astype("datetime64[D]")
    mt = True if is_dae else bool(BEST_PARAMS["multi_task"])  # DAE: multi-task h1/h5/h10 + h10 purge
    led24 = meta24["label_end_h10" if mt else "label_end_h5"].to_numpy().astype("datetime64[D]")
    el24 = meta24["eligible"].to_numpy().astype(bool)
    did24 = meta24["day_id"].to_numpy().astype(np.int32)
    y24_mat = np.column_stack([
        meta24["y_rank1"].to_numpy().astype(np.float32),
        meta24["y_rank5"].to_numpy().astype(np.float32),
        meta24["y_rank10"].to_numpy().astype(np.float32),
    ])
    yok24 = np.isfinite(y24_mat[:, 1])

    span_mask = (rd24 >= np.datetime64(WF["start"], "D")) & (rd24 <= np.datetime64(WF["end"], "D")) & el24
    span_idx = np.flatnonzero(span_mask)
    pos_map = np.full(len(meta24), -1, dtype=np.int32)
    pos_map[span_idx] = np.arange(len(span_idx), dtype=np.int32)

    folds = build_refit_schedule(np.unique(rd24), WF["start"], WF["end"], step=WF["step"])
    target_folds = min(len(folds), max_refits) if max_refits > 0 else len(folds)
    partial = max_refits > 0 or WF["fold_subset"] is not None  # NaN-init + finite-filter output

    if out_parquet.exists() and not partial:
        df_chk = pl.read_parquet(out_parquet)
        assert_max_date_le_2024(df_chk, f"seedvar_{job_id}_existing")
        if len(df_chk) == len(span_idx):
            done_info = _atomic_write_done(
                done_path=done_path,
                job_id=job_id,
                model_name=model_name,
                seed_set=seed_set_label,
                refits_completed=target_folds,
                out_parquet=out_parquet,
                output_rows=len(df_chk),
            )
            logger.log(f"[{job_id} N2] Existing output verified ({len(df_chk):,} rows); wrote DONE ({done_info['output_sha256'][:12]}...).")
            return

    ckpt_dir = output_dir / "ckpt"
    ckpt_p = ckpt_dir / "ckpt_latest.npz"
    telemetry_p = output_dir / "telemetry.json"

    refit_records: list[dict[str, Any]] = []
    if ckpt_p.exists() and max_refits <= 0:
        with np.load(ckpt_p, allow_pickle=False) as ck:
            preds_acc = ck["preds_acc"].astype(np.float64)
            start_fi = int(ck["next_fi"])
            if "refit_records_json" in ck:
                refit_records = json.loads(str(ck["refit_records_json"].item()))
        logger.log(f"[{job_id} N2] Resuming from checkpoint at refit {start_fi}/{target_folds}")
    else:
        preds_acc = np.full(len(span_idx), np.nan, dtype=np.float64) if partial else np.zeros(len(span_idx), dtype=np.float64)
        start_fi = 0

    if is_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)

    last_refit_sec: float | None = None
    stopped_early = False

    for fi in range(start_fi, target_folds):
        if not _wf_fold_selected(fi):
            continue
        if _check_max_hours(t_job_start, max_hours, last_refit_sec, logger):
            stopped_early = True
            break

        t_refit = time.perf_counter()
        f = folds[fi]
        tr_idx, tr_w = select_train_indices(rd24, led24, el24, yok24, f.t_k, "expanding", fc_start=WF["fc_start"] or FC_START_DEFAULT)
        pr_idx = select_pred_indices(rd24, el24, f.t_k, f.t_next)

        xn_tr, xna_tr, mu, sd = prepare_nn_inputs(
            np.asarray(X24[tr_idx], dtype=np.float32), xmkt24[tr_idx], fit_stats=True, out_dtype=np.float16
        )
        y_tr = y24_mat[tr_idx] if mt else y24_mat[tr_idx, 1:2]
        gpu_ds = GPUDayPackedDataset(xn_tr, xna_tr, did24[tr_idx], y_tr, row_weights=tr_w, device=device)
        del xn_tr, xna_tr, y_tr
        gc.collect()
        xn_pr, xna_pr, _, _ = prepare_nn_inputs(
            np.asarray(X24[pr_idx], dtype=np.float32), xmkt24[pr_idx], num_mean=mu, num_std=sd,
            **({"out_dtype": np.float16} if is_dae else {}),
        )

        p_fold = np.zeros(len(pr_idx), dtype=np.float64)
        seed_sec_ep: list[float] = []
        seed_train_sec = 0.0
        seed_pred_sec = 0.0
        seed_gpu_utils: list[float] = []

        for si, sd_val in enumerate(seeds):
            cfg = TabularNNConfig(
                n_num_features=95,
                n_nan_features=89,
                plr_freq=4,
                depth=int(BEST_PARAMS["depth"]),
                width=int(BEST_PARAMS["width"]),
                dropout=float(BEST_PARAMS["dropout"]),
                n_members=N_MEMBERS,
                multi_task=mt,
                loss_type=str(BEST_PARAMS["loss_type"]),
                lr=float(BEST_PARAMS["lr"]),
                weight_decay=float(BEST_PARAMS["weight_decay"]),
                epochs=N2_EPOCHS,
                days_per_batch=DPB_N2,
                swa_last_frac=N2_SWA_LAST_FRAC,
                seed=int(sd_val) + fi * 17,
            )
            mon_tag = f"{job_id}_f{fi}_s{si}" if (si == 0 and (fi == start_fi or fi % 6 == 0)) else None
            if is_dae:
                model, tr_info = _train_dae(gpu_ds, cfg, amp_dtype=amp_dtype)
            else:
                model, tr_info = _train_model(gpu_ds, cfg, amp_dtype=amp_dtype, monitor_stage=mon_tag)
            seed_train_sec += float(tr_info["elapsed_sec"])
            seed_sec_ep.append(float(tr_info["sec_per_epoch"]))
            gu = _extract_gpu_util(tr_info)
            if gu is not None:
                seed_gpu_utils.append(gu)

            tp0 = time.perf_counter()
            pred_fn = _predict_dae if is_dae else _predict_model
            p_fold += pred_fn(model, xn_pr, xna_pr, device=device, amp_dtype=amp_dtype).astype(np.float64) / float(len(seeds))
            seed_pred_sec += time.perf_counter() - tp0
            del model
            if is_cuda:
                torch.cuda.empty_cache()

        preds_acc[pos_map[pr_idx]] = p_fold
        del gpu_ds, xn_pr, xna_pr
        if is_cuda:
            torch.cuda.empty_cache()
        gc.collect()

        refit_sec = time.perf_counter() - t_refit
        last_refit_sec = refit_sec
        alloc_g = round(float(torch.cuda.max_memory_allocated(dev)) / (1024**3), 3) if is_cuda else 0.0
        res_g = round(float(torch.cuda.max_memory_reserved(dev)) / (1024**3), 3) if is_cuda else 0.0
        rec = {
            "fi": fi,
            "t_k": f.t_k.isoformat(),
            "n_train": int(len(tr_idx)),
            "n_pred": int(len(pr_idx)),
            "train_sec": round(seed_train_sec, 2),
            "pred_sec": round(seed_pred_sec, 2),
            "refit_total_sec": round(refit_sec, 2),
            "sec_per_epoch": round(float(np.mean(seed_sec_ep)), 2) if seed_sec_ep else None,
            "peak_vram_alloc_gib": alloc_g,
            "peak_vram_reserved_gib": res_g,
            "mean_gpu_util": round(float(np.mean(seed_gpu_utils)), 1) if seed_gpu_utils else None,
            "rss_gib": round(tree_rss_gib(), 2),
        }
        refit_records.append(rec)

        if max_refits <= 0:
            _atomic_save_ckpt_npz(
                ckpt_p,
                local_tmp_dir,
                preds_acc=preds_acc,
                next_fi=np.int32(fi + 1),
                refit_records_json=np.array(json.dumps(refit_records)),
            )

        tel = _build_telemetry(
            job_id=job_id,
            model_name=model_name,
            pool=pool,
            seed_set=seed_set_label,
            base_seed=base_seed,
            seeds=list(seeds),
            status="running",
            refit_records=refit_records,
            refits_total=target_folds,
            t_job_start=t_job_start,
            vram_fraction=vram_fraction,
            device=device,
            device_index=device_index,
            amp_dtype=amp_dtype,
        )
        _atomic_write_json(telemetry_p, tel)
        logger.log(
            f"[{job_id} N2] refit {fi+1:2d}/{target_folds} (t_k={f.t_k}, rows={len(tr_idx):,}) "
            f"refit={refit_sec:.1f}s s/ep={rec['sec_per_epoch']} VRAM={alloc_g:.2f}/{res_g:.2f}GiB "
            f"util={rec['mean_gpu_util']}% RSS={rec['rss_gib']:.2f}GiB"
        )

    if stopped_early:
        tel = _build_telemetry(
            job_id=job_id,
            model_name=model_name,
            pool=pool,
            seed_set=seed_set_label,
            base_seed=base_seed,
            seeds=list(seeds),
            status="stopped_max_hours",
            refit_records=refit_records,
            refits_total=target_folds,
            t_job_start=t_job_start,
            vram_fraction=vram_fraction,
            device=device,
            device_index=device_index,
            amp_dtype=amp_dtype,
        )
        _atomic_write_json(telemetry_p, tel)
        return

    df_out = pl.DataFrame({
        "symbol": meta24["symbol"][span_idx].cast(pl.String),
        "date": meta24["date"][span_idx].cast(pl.Date),
        "day_id": meta24["day_id"][span_idx].cast(pl.Int64),
        "prediction": pl.Series("prediction", preds_acc.astype(np.float32), dtype=pl.Float32),
    })
    assert_max_date_le_2024(df_out, f"seedvar_{job_id}")
    _wf_assert_cap(df_out, "preds")
    if partial:
        df_out = df_out.filter(pl.col("prediction").is_finite())
    tmp_pq = out_parquet.with_name(f".{out_parquet.name}.tmp.{os.getpid()}")
    df_out.write_parquet(tmp_pq, compression="zstd")
    os.replace(tmp_pq, out_parquet)

    tel = _build_telemetry(
        job_id=job_id,
        model_name=model_name,
        pool=pool,
        seed_set=seed_set_label,
        base_seed=base_seed,
        seeds=list(seeds),
        status="completed",
        refit_records=refit_records,
        refits_total=target_folds,
        t_job_start=t_job_start,
        vram_fraction=vram_fraction,
        device=device,
        device_index=device_index,
        amp_dtype=amp_dtype,
    )
    _atomic_write_json(telemetry_p, tel)

    if max_refits <= 0:
        done_info = _atomic_write_done(
            done_path=done_path,
            job_id=job_id,
            model_name=model_name,
            seed_set=seed_set_label,
            refits_completed=len(refit_records),
            out_parquet=out_parquet,
            output_rows=len(df_out),
        )
        logger.log(
            f"[{job_id} N2] COMPLETED -> {out_parquet} ({len(df_out):,} rows, sha256={done_info['output_sha256'][:12]}..., "
            f"DONE={done_path}, elapsed={tel['session_elapsed_sec']:.1f}s)"
        )
    else:
        logger.log(f"[{job_id} N2] SMOKE COMPLETED ({target_folds} refits) -> {out_parquet} ({len(df_out):,} rows)")


def run_n4_job(
    *,
    job_id: str,
    pool: str,
    seed_set_label: str | int,
    base_seed: int,
    data_root: Path,
    output_dir: Path,
    local_tmp_dir: Path,
    out_parquet: Path,
    done_path: Path,
    max_hours: float,
    max_refits: int,
    vram_fraction: float,
    device: str,
    device_index: int,
    amp_dtype: str,
    logger: JobLogger,
) -> None:
    import numpy as np
    import polars as pl
    import torch

    from research_reframe.common.config import assert_max_date_le_2024
    from research_reframe.common.resources import tree_rss_gib
    from research_reframe.common.tabular_nn import GPUDayPackedDataset, TabularNNConfig, prepare_nn_inputs
    from research_reframe.common.walkforward import (
        FC_START_DEFAULT,
        build_refit_schedule,
        select_pred_indices,
        select_train_indices,
    )

    dev = torch.device(device)
    is_cuda = dev.type == "cuda"
    t_job_start = time.perf_counter()
    fix_all_seeds(base_seed)

    meta24 = pl.read_parquet(data_root / "meta_2020_2024.parquet")
    assert_max_date_le_2024(meta24, "seedvar_meta_2020_2024")
    mkt24 = pl.read_parquet(data_root / "mkt_state_2020_2024.parquet")
    assert_max_date_le_2024(mkt24, "seedvar_mkt_2020_2024")
    X24 = np.load(data_root / "x_raw_2020_2024.npy", mmap_mode="r")
    xmkt24 = (
        meta24.select("date")
        .join(mkt24, on="date", how="left", maintain_order="left")
        .select(MKT_STATE_COLS)
        .to_numpy()
        .astype(np.float32)
    )

    rd24 = meta24["date"].to_numpy().astype("datetime64[D]")
    mt = bool(BEST_PARAMS["multi_task"])
    led24 = meta24["label_end_h10" if mt else "label_end_h5"].to_numpy().astype("datetime64[D]")
    el24 = meta24["eligible"].to_numpy().astype(bool)
    did24 = meta24["day_id"].to_numpy().astype(np.int32)
    y24_mat = np.column_stack([
        meta24["y_rank1"].to_numpy().astype(np.float32),
        meta24["y_rank5"].to_numpy().astype(np.float32),
        meta24["y_rank10"].to_numpy().astype(np.float32),
    ])
    yok24 = np.isfinite(y24_mat[:, 1])

    span_mask = (rd24 >= np.datetime64(TEST_START, "D")) & (rd24 <= np.datetime64(TEST_END, "D")) & el24
    span_idx = np.flatnonzero(span_mask)
    pos_map = np.full(len(meta24), -1, dtype=np.int32)
    pos_map[span_idx] = np.arange(len(span_idx), dtype=np.int32)

    folds = build_refit_schedule(np.unique(rd24), TEST_START, TEST_END, step="monthly")
    target_folds = min(len(folds), max_refits) if max_refits > 0 else len(folds)

    if out_parquet.exists() and max_refits <= 0:
        df_chk = pl.read_parquet(out_parquet)
        assert_max_date_le_2024(df_chk, f"seedvar_{job_id}_existing")
        if len(df_chk) == len(span_idx):
            done_info = _atomic_write_done(
                done_path=done_path,
                job_id=job_id,
                model_name="N4_pre_expanding_M",
                seed_set=seed_set_label,
                refits_completed=target_folds,
                out_parquet=out_parquet,
                output_rows=len(df_chk),
            )
            logger.log(f"[{job_id} N4] Existing output verified ({len(df_chk):,} rows); wrote DONE ({done_info['output_sha256'][:12]}...).")
            return

    meta19 = pl.read_parquet(data_root / "meta_2011_2019.parquet")
    assert_max_date_le_2024(meta19, "seedvar_meta_2011_2019")
    mkt19 = pl.read_parquet(data_root / "mkt_state_2011_2019.parquet")
    assert_max_date_le_2024(mkt19, "seedvar_mkt_2011_2019")
    X19_mmap = np.load(data_root / "x_raw_2011_2019.npy", mmap_mode="r")
    xmkt19 = (
        meta19.select("date")
        .join(mkt19, on="date", how="left", maintain_order="left")
        .select(MKT_STATE_COLS)
        .to_numpy()
        .astype(np.float32)
    )
    y19_mat = np.column_stack([
        meta19["y_rank1"].to_numpy().astype(np.float32),
        meta19["y_rank5"].to_numpy().astype(np.float32),
        meta19["y_rank10"].to_numpy().astype(np.float32),
    ])
    ok19 = (
        meta19["eligible"].to_numpy().astype(bool)
        & np.isfinite(y19_mat[:, 1])
        & (meta19["date"].to_numpy() >= np.datetime64("2012-01-01"))
    )
    idx19 = np.flatnonzero(ok19)
    did19_raw = meta19["day_id"].to_numpy().astype(np.int32)[idx19]
    sub19 = (did19_raw % 2) == 0
    idx19 = idx19[sub19]
    did19 = (did19_raw[sub19] - 100_000).astype(np.int32)
    xmkt19_sub = xmkt19[idx19]
    y19_sub = y19_mat[idx19] if mt else y19_mat[idx19, 1:2]
    del meta19, mkt19, xmkt19, y19_mat, ok19, did19_raw, sub19
    gc.collect()
    logger.log(f"[{job_id} N4] Prepared 2012-2019 mmap pretrain index: {len(did19):,} rows (RSS={tree_rss_gib():.2f}GiB)")

    ckpt_dir = output_dir / "ckpt"
    ckpt_p = ckpt_dir / "ckpt_latest.pt"
    telemetry_p = output_dir / "telemetry.json"

    refit_records: list[dict[str, Any]] = []
    if ckpt_p.exists() and max_refits <= 0:
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        preds_out = ck["preds_out"].astype(np.float32)
        pre_state = ck["pre_state"]
        pre_mu = ck["pre_mu"]
        pre_sd = ck["pre_sd"]
        start_fi = int(ck["next_fi"])
        refit_records = list(ck.get("refit_records", []))
        logger.log(f"[{job_id} N4] Resuming from checkpoint at refit {start_fi}/{target_folds}")
    else:
        preds_out = np.full(len(span_idx), np.nan, dtype=np.float32)
        pre_state = None
        pre_mu = None
        pre_sd = None
        start_fi = 0

    if is_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)

    last_refit_sec: float | None = None
    stopped_early = False

    for fi in range(start_fi, target_folds):
        if _check_max_hours(t_job_start, max_hours, last_refit_sec, logger):
            stopped_early = True
            break

        t_refit = time.perf_counter()
        f = folds[fi]
        pretrain_sec = 0.0
        refit_gpu_utils: list[float] = []

        if pre_state is None or (fi % 6 == 0):
            tp_pre = time.perf_counter()
            tr_exp, _ = select_train_indices(rd24, led24, el24, yok24, f.t_k, "expanding", fc_start=FC_START_DEFAULT)
            X_pre_comb = np.vstack([np.asarray(X19_mmap[idx19], dtype=np.float32), np.asarray(X24[tr_exp], dtype=np.float32)])
            xm_pre_comb = np.vstack([xmkt19_sub, xmkt24[tr_exp]])
            y_pre_comb = np.vstack([y19_sub, y24_mat[tr_exp] if mt else y24_mat[tr_exp, 1:2]])
            did_pre = np.concatenate([did19, did24[tr_exp]])

            xn_p, xna_p, pre_mu, pre_sd = prepare_nn_inputs(X_pre_comb, xm_pre_comb, fit_stats=True, out_dtype=np.float16)
            del X_pre_comb, xm_pre_comb
            gc.collect()
            gpu_pre = GPUDayPackedDataset(xn_p, xna_p, did_pre, y_pre_comb, device=device)
            del xn_p, xna_p, y_pre_comb, did_pre
            gc.collect()

            cfg_pre = TabularNNConfig(
                n_num_features=95,
                n_nan_features=89,
                plr_freq=4,
                depth=int(BEST_PARAMS["depth"]),
                width=int(BEST_PARAMS["width"]),
                dropout=float(BEST_PARAMS["dropout"]),
                n_members=N_MEMBERS,
                multi_task=mt,
                loss_type=str(BEST_PARAMS["loss_type"]),
                lr=float(BEST_PARAMS["lr"]),
                weight_decay=float(BEST_PARAMS["weight_decay"]),
                epochs=N4_PRE_EPOCHS,
                days_per_batch=max(1, DPB_N2),
                swa_last_frac=N4_SWA_LAST_FRAC,
                seed=base_seed + fi,
            )
            mon_pre = f"{job_id}_pre{fi}" if (fi == start_fi or fi % 12 == 0) else None
            m_pre, tr_p = _train_model(gpu_pre, cfg_pre, amp_dtype=amp_dtype, monitor_stage=mon_pre)
            gu_p = _extract_gpu_util(tr_p)
            if gu_p is not None:
                refit_gpu_utils.append(gu_p)
            pre_state = {k: v.detach().cpu().clone() for k, v in m_pre.state_dict().items()}
            del gpu_pre, m_pre
            if is_cuda:
                torch.cuda.empty_cache()
            gc.collect()
            pretrain_sec = time.perf_counter() - tp_pre
            logger.log(
                f"[{job_id} N4]   pretrain fi={fi} done in {pretrain_sec:.1f}s "
                f"(s/ep={tr_p['sec_per_epoch']}, util={gu_p}%, RSS={tree_rss_gib():.2f}GiB)"
            )

        tr_ft, tr_w = select_train_indices(rd24, led24, el24, yok24, f.t_k, N4_FT_WINDOW, fc_start=FC_START_DEFAULT)
        pr_idx = select_pred_indices(rd24, el24, f.t_k, f.t_next)
        xn_ft, xna_ft, _, _ = prepare_nn_inputs(
            np.asarray(X24[tr_ft], dtype=np.float32), xmkt24[tr_ft], num_mean=pre_mu, num_std=pre_sd, out_dtype=np.float16
        )
        xn_pr, xna_pr, _, _ = prepare_nn_inputs(
            np.asarray(X24[pr_idx], dtype=np.float32), xmkt24[pr_idx], num_mean=pre_mu, num_std=pre_sd, out_dtype=np.float16
        )
        y_ft = y24_mat[tr_ft] if mt else y24_mat[tr_ft, 1:2]
        gpu_ft = GPUDayPackedDataset(xn_ft, xna_ft, did24[tr_ft], y_ft, row_weights=tr_w, device=device)
        del xn_ft, xna_ft, y_ft
        gc.collect()

        cfg_ft = TabularNNConfig(
            n_num_features=95,
            n_nan_features=89,
            plr_freq=4,
            depth=int(BEST_PARAMS["depth"]),
            width=int(BEST_PARAMS["width"]),
            dropout=float(BEST_PARAMS["dropout"]),
            n_members=N_MEMBERS,
            multi_task=mt,
            loss_type=str(BEST_PARAMS["loss_type"]),
            lr=float(BEST_PARAMS["lr"]) * 0.30,
            weight_decay=0.0,
            l2_sp_lambda=N4_L2_SP_LAMBDA,
            epochs=N4_FT_EPOCHS,
            days_per_batch=max(1, DPB_N2),
            swa_last_frac=N4_SWA_LAST_FRAC,
            seed=base_seed + 500 + fi,
        )
        mon_ft = f"{job_id}_ft{fi}" if (fi == start_fi or fi % 6 == 0) else None
        m_ft, tr_f = _train_model(
            gpu_ft,
            cfg_ft,
            amp_dtype=amp_dtype,
            init_state_dict=pre_state,
            pretrained_ref_state=pre_state,
            monitor_stage=mon_ft,
        )
        gu_f = _extract_gpu_util(tr_f)
        if gu_f is not None:
            refit_gpu_utils.append(gu_f)

        tp0 = time.perf_counter()
        preds_out[pos_map[pr_idx]] = _predict_model(m_ft, xn_pr, xna_pr, device=device, amp_dtype=amp_dtype)
        pred_sec = time.perf_counter() - tp0
        del gpu_ft, m_ft, xn_pr, xna_pr
        if is_cuda:
            torch.cuda.empty_cache()
        gc.collect()

        refit_sec = time.perf_counter() - t_refit
        last_refit_sec = refit_sec
        alloc_g = round(float(torch.cuda.max_memory_allocated(dev)) / (1024**3), 3) if is_cuda else 0.0
        res_g = round(float(torch.cuda.max_memory_reserved(dev)) / (1024**3), 3) if is_cuda else 0.0
        rec = {
            "fi": fi,
            "t_k": f.t_k.isoformat(),
            "n_train_ft": int(len(tr_ft)),
            "n_pred": int(len(pr_idx)),
            "pretrain_sec": round(pretrain_sec, 2),
            "finetune_sec": round(float(tr_f["elapsed_sec"]), 2),
            "pred_sec": round(pred_sec, 2),
            "refit_total_sec": round(refit_sec, 2),
            "sec_per_epoch": round(float(tr_f["sec_per_epoch"]), 2),
            "peak_vram_alloc_gib": alloc_g,
            "peak_vram_reserved_gib": res_g,
            "mean_gpu_util": round(float(np.mean(refit_gpu_utils)), 1) if refit_gpu_utils else None,
            "rss_gib": round(tree_rss_gib(), 2),
        }
        refit_records.append(rec)

        if max_refits <= 0:
            _atomic_save_ckpt_pt(
                ckpt_p,
                local_tmp_dir,
                {
                    "preds_out": preds_out,
                    "pre_state": pre_state,
                    "pre_mu": pre_mu,
                    "pre_sd": pre_sd,
                    "next_fi": fi + 1,
                    "refit_records": refit_records,
                },
            )

        tel = _build_telemetry(
            job_id=job_id,
            model_name="N4_pre_expanding_M",
            pool=pool,
            seed_set=seed_set_label,
            base_seed=base_seed,
            seeds=[base_seed],
            status="running",
            refit_records=refit_records,
            refits_total=target_folds,
            t_job_start=t_job_start,
            vram_fraction=vram_fraction,
            device=device,
            device_index=device_index,
            amp_dtype=amp_dtype,
        )
        _atomic_write_json(telemetry_p, tel)
        logger.log(
            f"[{job_id} N4] refit {fi+1:2d}/{target_folds} (t_k={f.t_k}, ft_rows={len(tr_ft):,}) "
            f"pre={pretrain_sec:.1f}s ft={tr_f['elapsed_sec']:.1f}s total={refit_sec:.1f}s "
            f"s/ep={rec['sec_per_epoch']} VRAM={alloc_g:.2f}/{res_g:.2f}GiB "
            f"util={rec['mean_gpu_util']}% RSS={rec['rss_gib']:.2f}GiB"
        )

    del X19_mmap, xmkt19_sub, y19_sub, pre_state
    gc.collect()

    if stopped_early:
        tel = _build_telemetry(
            job_id=job_id,
            model_name="N4_pre_expanding_M",
            pool=pool,
            seed_set=seed_set_label,
            base_seed=base_seed,
            seeds=[base_seed],
            status="stopped_max_hours",
            refit_records=refit_records,
            refits_total=target_folds,
            t_job_start=t_job_start,
            vram_fraction=vram_fraction,
            device=device,
            device_index=device_index,
            amp_dtype=amp_dtype,
        )
        _atomic_write_json(telemetry_p, tel)
        return

    df_out = pl.DataFrame({
        "symbol": meta24["symbol"][span_idx].cast(pl.String),
        "date": meta24["date"][span_idx].cast(pl.Date),
        "day_id": meta24["day_id"][span_idx].cast(pl.Int64),
        "prediction": pl.Series("prediction", preds_out.astype(np.float32), dtype=pl.Float32),
    })
    assert_max_date_le_2024(df_out, f"seedvar_{job_id}")
    if max_refits > 0:
        df_out = df_out.filter(pl.col("prediction").is_finite())
    tmp_pq = out_parquet.with_name(f".{out_parquet.name}.tmp.{os.getpid()}")
    df_out.write_parquet(tmp_pq, compression="zstd")
    os.replace(tmp_pq, out_parquet)

    tel = _build_telemetry(
        job_id=job_id,
        model_name="N4_pre_expanding_M",
        pool=pool,
        seed_set=seed_set_label,
        base_seed=base_seed,
        seeds=[base_seed],
        status="completed",
        refit_records=refit_records,
        refits_total=target_folds,
        t_job_start=t_job_start,
        vram_fraction=vram_fraction,
        device=device,
        device_index=device_index,
        amp_dtype=amp_dtype,
    )
    _atomic_write_json(telemetry_p, tel)

    if max_refits <= 0:
        done_info = _atomic_write_done(
            done_path=done_path,
            job_id=job_id,
            model_name="N4_pre_expanding_M",
            seed_set=seed_set_label,
            refits_completed=len(refit_records),
            out_parquet=out_parquet,
            output_rows=len(df_out),
        )
        logger.log(
            f"[{job_id} N4] COMPLETED -> {out_parquet} ({len(df_out):,} rows, sha256={done_info['output_sha256'][:12]}..., "
            f"DONE={done_path}, elapsed={tel['session_elapsed_sec']:.1f}s)"
        )
    else:
        logger.log(f"[{job_id} N4] SMOKE COMPLETED ({target_folds} refits) -> {out_parquet} ({len(df_out):,} rows)")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Path-agnostic Colab/Kaggle runner for nnopt_seedvar_b1 (E049)")
    p.add_argument("--job", required=True, choices=sorted(JOBS.keys()), help="Job ID (j1..j6)")
    p.add_argument(
        "--drive-batch-dir",
        type=Path,
        default=Path("/content/drive/MyDrive/quant_colab/nnopt_seedvar_b1"),
        help="Read-only batch input root (Colab Drive dir or /kaggle/input/<dataset>)",
    )
    p.add_argument("--local-dir", type=Path, default=Path("/content/local"), help="Writable fast local SSD staging dir")
    p.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Writable output dir for ckpt/preds/log/telemetry/DONE (default: <drive-batch-dir>/results/<job>)",
    )
    p.add_argument("--vram-fraction", type=float, default=0.22, help="Per-process CUDA memory fraction (0.22 -> 4 jobs on 24GB L4)")
    p.add_argument("--max-hours", type=float, default=10.5, help="Wall-clock guard in hours (<=0 disables)")
    p.add_argument("--use-orig-seed", action="store_true", help="Use original v0.2 seed (20261128) for reproduction check")
    p.add_argument("--max-refits", type=int, default=0, help="Run only first N refits (0 = all 36)")
    p.add_argument("--local-data-dir", type=Path, default=None, help="Read data directly from this local dir (skip staging copy)")
    p.add_argument("--code-dir", type=Path, default=None, help="Override research_reframe parent dir (skip tar extract)")
    p.add_argument("--device", type=str, default="cuda", choices=("cuda", "cpu"))
    p.add_argument("--device-index", type=int, default=0, help="CUDA GPU index (e.g. 0 or 1 on Kaggle 2x T4)")
    p.add_argument("--wf-start", type=dt.date.fromisoformat, default=None, help="N2 walk-forward span start (default 2022-01-01)")
    p.add_argument("--wf-end", type=dt.date.fromisoformat, default=None, help="N2 walk-forward span end (default 2024-12-31)")
    p.add_argument("--wf-step", type=str, default=None, help="refit step (default monthly)")
    p.add_argument("--fc-start", type=dt.date.fromisoformat, default=None, help="training window start (default FC_START_DEFAULT)")
    p.add_argument("--data-tag", type=str, default=None, help="data file tag (default 2020_2024)")
    p.add_argument("--date-cap", type=dt.date.fromisoformat, default=None, help="assert every input/output date <= cap")
    p.add_argument("--fold-subset", choices=("even", "odd"), default=None, help="run only even/odd fold indices")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    amp_dtype = resolve_amp_dtype()
    for k, v in (("start", args.wf_start), ("end", args.wf_end), ("step", args.wf_step), ("fc_start", args.fc_start),
                 ("tag", args.data_tag), ("cap", args.date_cap), ("fold_subset", args.fold_subset)):
        if v is not None:
            WF[k] = v
    spec = JOBS[args.job]
    model_name = str(spec["model"])
    pool = str(spec["pool"])
    seed_set = int(spec["seed_set"])

    if args.use_orig_seed:
        base_seed = ORIG_SEED
        seed_label: str | int = "orig"
        out_name = f"{model_name}_orig_f{args.max_refits}.parquet" if args.max_refits > 0 else f"{model_name}_orig.parquet"
    else:
        base_seed = ORIG_SEED + seed_set * SEED_SET_STRIDE
        seed_label = seed_set
        out_name = f"{model_name}_s{seed_set}.parquet" if args.max_refits <= 0 else f"{model_name}_s{seed_set}_f{args.max_refits}.parquet"
    if args.fold_subset is not None:
        out_name = out_name.replace(".parquet", f"_{args.fold_subset}.parquet")

    output_dir = args.output_dir if args.output_dir is not None else (args.drive_batch_dir / "results" / args.job)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_parquet = output_dir / out_name
    done_path = output_dir / "DONE"
    logger = JobLogger(output_dir / "log.txt")

    if done_path.exists() and out_parquet.exists() and args.max_refits <= 0:
        logger.log(f"[{args.job}] DONE marker and output already exist ({done_path}); nothing to do.")
        return

    device_str = f"cuda:{args.device_index}" if args.device == "cuda" else "cpu"
    logger.log(
        f"=== Starting {args.job} ({model_name}, pool={pool}, seed_set={seed_label}, base_seed={base_seed}, "
        f"device={device_str}, amp_dtype={amp_dtype}, vram_frac={args.vram_fraction}, max_hours={args.max_hours}, "
        f"max_refits={args.max_refits}, alloc_conf={os.environ.get('PYTORCH_CUDA_ALLOC_CONF')}) ==="
    )

    src_root, data_root = stage_code_and_data(
        drive_batch_dir=args.drive_batch_dir,
        local_dir=args.local_dir,
        needs_2011_2019=bool(spec["needs_2011_2019"]),
        x_file_2020_2024=X_FILE_2020_2024[model_name],
        code_dir_override=args.code_dir,
        local_data_dir_override=args.local_data_dir,
        logger=logger,
    )
    if str(src_root) not in sys.path:
        sys.path.insert(0, str(src_root))

    import torch

    if args.device == "cuda":
        assert torch.cuda.is_available(), "CUDA GPU required when --device=cuda"
        n_gpus = torch.cuda.device_count()
        assert 0 <= args.device_index < n_gpus, f"--device-index={args.device_index} out of range (device_count={n_gpus})"
        torch.cuda.set_device(args.device_index)
        if 0.0 < args.vram_fraction < 1.0:
            torch.cuda.set_per_process_memory_fraction(float(args.vram_fraction), args.device_index)
        logger.log(
            f"[{args.job}] Pinned GPU {args.device_index}/{n_gpus}: {torch.cuda.get_device_name(args.device_index)} "
            f"(torch={torch.__version__}, cuda={torch.version.cuda}, amp_dtype={amp_dtype}, vram_frac={args.vram_fraction:.2f})"
        )

    local_tmp_dir = args.local_dir / f"tmp_{args.job}"
    if model_name in ("N2_expanding_M", "N2_dae_expanding_M"):
        run_n2_job(
            model_name=model_name,
            job_id=args.job,
            pool=pool,
            seed_set_label=seed_label,
            base_seed=base_seed,
            data_root=data_root,
            output_dir=output_dir,
            local_tmp_dir=local_tmp_dir,
            out_parquet=out_parquet,
            done_path=done_path,
            max_hours=args.max_hours,
            max_refits=args.max_refits,
            vram_fraction=args.vram_fraction,
            device=device_str,
            device_index=args.device_index,
            amp_dtype=amp_dtype,
            logger=logger,
        )
    else:
        run_n4_job(
            job_id=args.job,
            pool=pool,
            seed_set_label=seed_label,
            base_seed=base_seed,
            data_root=data_root,
            output_dir=output_dir,
            local_tmp_dir=local_tmp_dir,
            out_parquet=out_parquet,
            done_path=done_path,
            max_hours=args.max_hours,
            max_refits=args.max_refits,
            vram_fraction=args.vram_fraction,
            device=device_str,
            device_index=args.device_index,
            amp_dtype=amp_dtype,
            logger=logger,
        )


if __name__ == "__main__":
    main()
