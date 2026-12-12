"""Run N_V1 or N_V1_zMSE (y_rank5, micro_days=4, fp16 + GradScaler) split across 2xT4 GPUs in one session.

Exact 50/50 train-row split across the 47 quarterly expanding folds (2013-04..2024-12):
- GPU 0: folds [0, split_fold)  (default [0, 33), ~130M cumulative train rows)
- GPU 1: folds [split_fold, 47) (default [33, 47), ~131M cumulative train rows)

Features:
- Supports `--leg n_v1` (pearson_ic) and `--leg n_v1_zmse` (z_mse).
- One process per GPU with `PYTHONUNBUFFERED=1`, live `[GPU0]`/`[GPU1]` prefixed streaming,
  and per-GPU log files (`gpu0.log`, `gpu1.log`).
- Cross-session 12h resume on Kaggle: copies any verified `y_rank5` `.npz` checkpoints from
  `--resume-dir` (or auto-discovered under `/kaggle/input/*/out/_ckpt_<LEG>`) into
  `out_dir/_ckpt_<LEG>/` before launching workers.
- Fold `.npz` naming and schema (`pr_idx`, `preds`, `label`, `amp_dtype`, `micro_days`, `vm_tag`)
  are 100% identical to Colab `run_preds.py` so manifests merge seamlessly.
- After both workers finish, assembles `<LEG>_s<seed>.parquet` (ZERO outcome metrics).
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import torch


def _stream_pipe(proc: subprocess.Popen[str], tag: str, log_path: Path) -> None:
    assert proc.stdout is not None
    with log_path.open("w", encoding="utf-8") as fh:
        for line in proc.stdout:
            out = f"[{tag}] {line}"
            sys.stdout.write(out)
            sys.stdout.flush()
            fh.write(out)
            fh.flush()


def _seed_resume_ckpts(out_dir: Path, leg_name: str, resume_dir: str | None) -> int:
    """Copy verified `label=='y_rank5'` fold `.npz` files from prior Kaggle session(s) for 12h resume."""
    dst_dir = out_dir / f"_ckpt_{leg_name}"
    dst_dir.mkdir(parents=True, exist_ok=True)
    search_dirs: list[Path] = []
    if resume_dir:
        search_dirs.append(Path(resume_dir))
    kaggle_in = Path("/kaggle/input")
    if kaggle_in.exists():
        for cand in sorted(kaggle_in.glob(f"*/*/_ckpt_{leg_name}")):
            search_dirs.append(cand)
        for cand in sorted(kaggle_in.glob(f"*/_ckpt_{leg_name}")):
            search_dirs.append(cand)
    copied = 0
    for sd in search_dirs:
        if not sd.is_dir():
            continue
        for fp in sorted(sd.glob("*.npz")):
            target = dst_dir / fp.name
            if target.exists():
                continue
            try:
                z = np.load(fp)
                lbl = str(z["label"].item()) if ("label" in z.files and z["label"].ndim == 0) else ""
                if lbl != "y_rank5":
                    print(f"[2gpu_resume] SKIP non-y_rank5 ckpt {fp} (label={lbl!r})", flush=True)
                    continue
            except Exception as exc:
                print(f"[2gpu_resume] SKIP unreadable ckpt {fp}: {exc}", flush=True)
                continue
            shutil.copy2(fp, target)
            copied += 1
    if copied:
        print(f"[2gpu_resume] seeded {copied} verified y_rank5 ckpt(s) into {dst_dir}", flush=True)
    return copied


def main() -> None:
    ap = argparse.ArgumentParser(description="2xT4 fp16 launcher for N_V1 or N_V1_zMSE (y_rank5).")
    ap.add_argument("--leg", choices=["n_v1", "n_v1_zmse"], default="n_v1_zmse")
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument("--micro-days", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--split-fold", type=int, default=33)
    ap.add_argument("--max-gpu-dataset-gib", type=float, default=12.0)
    ap.add_argument("--resume-dir", type=str, default="", help="Optional dir with prior y_rank5 .npz checkpoints")
    args = ap.parse_args()

    leg_name = "N_V1" if args.leg == "n_v1" else "N_V1_zMSE"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _seed_resume_ckpts(out_dir, leg_name, args.resume_dir or None)

    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    print(f"[2gpu] leg={args.leg} ({leg_name}) seed={args.seed} detected {n_gpus} CUDA device(s); out_dir={out_dir}", flush=True)
    for i in range(n_gpus):
        print(f"  GPU {i}: {torch.cuda.get_device_name(i)}", flush=True)

    base = [
        sys.executable, "-u", "-m", "research_reframe.l7.v1_converge.run_preds",
        "--leg", args.leg,
        "--seeds", str(args.seed),
        "--out-dir", str(out_dir),
        "--max-gpu-dataset-gib", str(args.max_gpu_dataset_gib),
        "--micro-days", str(args.micro_days),
        "--epochs", str(args.epochs),
        "--amp-dtype", "fp16",
    ]

    if n_gpus >= 2:
        env0 = dict(os.environ, CUDA_VISIBLE_DEVICES="0", PYTHONUNBUFFERED="1")
        env1 = dict(os.environ, CUDA_VISIBLE_DEVICES="1", PYTHONUNBUFFERED="1")
        cmd0 = [*base, "--fold-start", "0", "--fold-end", str(args.split_fold), "--vm-tag", "kaggle_2t4_gpu0_fp16"]
        cmd1 = [*base, "--fold-start", str(args.split_fold), "--fold-end", "47", "--vm-tag", "kaggle_2t4_gpu1_fp16"]
        p0 = subprocess.Popen(
            cmd0, env=env0, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
        )
        p1 = subprocess.Popen(
            cmd1, env=env1, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
        )
        t0 = threading.Thread(target=_stream_pipe, args=(p0, "GPU0", out_dir / "gpu0.log"), daemon=True)
        t1 = threading.Thread(target=_stream_pipe, args=(p1, "GPU1", out_dir / "gpu1.log"), daemon=True)
        t0.start()
        t1.start()
        rc0, rc1 = p0.wait(), p1.wait()
        t0.join()
        t1.join()
        if rc0 != 0 or rc1 != 0:
            raise RuntimeError(f"2xT4 worker failed: gpu0 rc={rc0}, gpu1 rc={rc1}")
        rc_asm = subprocess.call([*base, "--vm-tag", "kaggle_2t4_assemble"])
        if rc_asm != 0:
            raise RuntimeError(f"Assemble failed rc={rc_asm}")
    else:
        rc = subprocess.call([*base, "--vm-tag", "kaggle_1gpu_fp16"])
        if rc != 0:
            raise RuntimeError(f"1-GPU run failed rc={rc}")


if __name__ == "__main__":
    main()
