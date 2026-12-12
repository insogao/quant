"""One-fold sanity check: fp16 + GradScaler vs bf16 on late-2024 fold (<= 2024-12-31).

Runs on Kaggle 2xT4 (GPU 0 = fp16, GPU 1 = bf16 in parallel when 2 GPUs are available)
or sequentially on 1 GPU. Reports:
- per-day pred corr (gate >= 0.99)
- |Delta RankIC| (gate < 0.002)
- fp16 & bf16 train wall time, peak VRAM allocated & reserved, GPU util
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.stats import spearmanr

from research_reframe.common.walkforward import build_refit_schedule
from research_reframe.l7.noise.study_noise import FC_START, REP_CAP
from research_reframe.l7.v1_converge.n_v1 import (
    fit_and_predict_n_v1_fold,
    load_2011_2024_107_matrix,
    make_n_v1_config,
)


def _mean_daily_spearman(dates: np.ndarray, preds: np.ndarray, y: np.ndarray) -> float:
    ics = []
    for d in np.unique(dates):
        m = (dates == d) & np.isfinite(preds) & np.isfinite(y)
        if int(m.sum()) >= 30:
            r, _ = spearmanr(preds[m], y[m])
            if np.isfinite(r):
                ics.append(float(r))
    return float(np.mean(ics)) if ics else float("nan")


def _per_day_pred_corr(dates: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> dict[str, float]:
    corrs = []
    for d in np.unique(dates):
        m = (dates == d) & np.isfinite(p1) & np.isfinite(p2)
        if int(m.sum()) >= 30:
            r = float(np.corrcoef(p1[m].astype(np.float64), p2[m].astype(np.float64))[0, 1])
            if np.isfinite(r):
                corrs.append(r)
    return {
        "mean": round(float(np.mean(corrs)), 6) if corrs else float("nan"),
        "median": round(float(np.median(corrs)), 6) if corrs else float("nan"),
        "min": round(float(np.min(corrs)), 6) if corrs else float("nan"),
        "n_days": len(corrs),
    }


def _run_one(amp_dtype: str, micro_days: int, loss_type: str, epochs: int, seed: int, max_gpu_gib: float, out_npz: Path) -> None:
    meta, x_all, y_h5, row_dates, label_end_dates, elig = load_2011_2024_107_matrix()
    cal = [dt.date.fromisoformat(str(d)) for d in np.unique(row_dates)]
    folds = build_refit_schedule(cal, start_date=dt.date(2024, 1, 1), end_date=REP_CAP, step="monthly")
    late_fold = folds[-1]
    cfg = make_n_v1_config(
        n_features=107,
        loss_type=loss_type,
        epochs=epochs,
        seed=seed,
        micro_days=micro_days,
        amp_dtype=amp_dtype,
    )
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    pr_idx, preds, info = fit_and_predict_n_v1_fold(
        x_all, y_h5, row_dates, label_end_dates, elig, late_fold, cfg,
        fc_start=FC_START, device=dev, max_gpu_dataset_gib=max_gpu_gib, monitor_train_val=True,
    )
    tm = info.get("train_monitor") or {}
    summary = {
        "fold": str(late_fold.t_k),
        "amp_dtype": amp_dtype,
        "micro_days": micro_days,
        "loss_type": loss_type,
        "seed": seed,
        "epochs": epochs,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "train_sec": info["train_sec"],
        "sec_per_epoch": info["sec_per_epoch"],
        "val_sec": info["val_sec"],
        "peak_vram_alloc_gib": round(float(tm.get("peak_allocated", 0.0)) / (1024**3), 3) if tm else info["peak_vram_alloc_gib"],
        "peak_vram_reserved_gib": round(float(tm.get("peak_reserved", 0.0)) / (1024**3), 3) if tm else info["peak_vram_reserved_gib"],
        "train_gpu_util_pct": round(float(tm.get("mean_gpu_utilization", 0.0)), 2) if tm else None,
        "rss_gib": info["rss_gib"],
    }
    np.savez_compressed(
        out_npz,
        pr_idx=pr_idx.astype(np.int64),
        preds=preds.astype(np.float32),
        dates=row_dates[pr_idx].astype("datetime64[D]"),
        y=y_h5[pr_idx].astype(np.float32),
        summary_json=np.array(json.dumps(summary)),
    )
    print(f"[sanity {amp_dtype}] {json.dumps(summary)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="fp16 vs bf16 one-fold sanity check on late-2024 fold.")
    ap.add_argument("--worker-dtype", choices=["", "fp16", "bf16"], default="")
    ap.add_argument("--micro-days", type=int, default=4)
    ap.add_argument("--loss-type", type=str, default="z_mse")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument("--max-gpu-dataset-gib", type=float, default=12.0)
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    if args.worker_dtype:
        _run_one(
            args.worker_dtype, args.micro_days, args.loss_type, args.epochs, args.seed,
            args.max_gpu_dataset_gib, out_p,
        )
        return

    fp16_npz = out_p.parent / "_sanity_fp16.npz"
    bf16_npz = out_p.parent / "_sanity_bf16.npz"
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if n_gpus >= 2:
        print(f"[sanity] Running fp16 (GPU 0) and bf16 (GPU 1) in parallel across {n_gpus} GPUs", flush=True)
        base_cmd = [
            sys.executable, "-u", "-m", "research_reframe.l7.v1_converge.check_fp16_sanity",
            "--micro-days", str(args.micro_days), "--loss-type", args.loss_type,
            "--epochs", str(args.epochs), "--seed", str(args.seed),
            "--max-gpu-dataset-gib", str(args.max_gpu_dataset_gib),
        ]
        env0 = dict(os.environ, CUDA_VISIBLE_DEVICES="0")
        env1 = dict(os.environ, CUDA_VISIBLE_DEVICES="1")
        p0 = subprocess.Popen([*base_cmd, "--worker-dtype", "fp16", "--out", str(fp16_npz)], env=env0)
        p1 = subprocess.Popen([*base_cmd, "--worker-dtype", "bf16", "--out", str(bf16_npz)], env=env1)
        rc0, rc1 = p0.wait(), p1.wait()
        if rc0 != 0 or rc1 != 0:
            raise RuntimeError(f"Worker failed: fp16 rc={rc0}, bf16 rc={rc1}")
    else:
        _run_one("fp16", args.micro_days, args.loss_type, args.epochs, args.seed, args.max_gpu_dataset_gib, fp16_npz)
        _run_one("bf16", args.micro_days, args.loss_type, args.epochs, args.seed, args.max_gpu_dataset_gib, bf16_npz)

    zf = np.load(fp16_npz, allow_pickle=False)
    zb = np.load(bf16_npz, allow_pickle=False)
    assert np.array_equal(zf["pr_idx"], zb["pr_idx"]), "Index mismatch"
    pf, pb = zf["preds"], zb["preds"]
    dates, y = zf["dates"], zf["y"]
    diff = np.abs(pf.astype(np.float64) - pb.astype(np.float64))
    per_day = _per_day_pred_corr(dates, pf, pb)
    ic_f = _mean_daily_spearman(dates, pf, y)
    ic_b = _mean_daily_spearman(dates, pb, y)
    delta_ic = ic_f - ic_b

    res: dict[str, Any] = {
        "fp16": json.loads(str(zf["summary_json"])),
        "bf16": json.loads(str(zb["summary_json"])),
        "corr_preds_pooled": round(float(np.corrcoef(pf.astype(np.float64), pb.astype(np.float64))[0, 1]), 6),
        "corr_preds_per_day": per_day,
        "max_abs_pred_diff": round(float(diff.max()), 6),
        "mean_abs_pred_diff": round(float(diff.mean()), 6),
        "rank_ic_fp16": round(ic_f, 6),
        "rank_ic_bf16": round(ic_b, 6),
        "delta_rank_ic": round(delta_ic, 6),
        "gate_per_day_corr_ge_099": bool(per_day["mean"] >= 0.99 and per_day["min"] >= 0.99),
        "gate_abs_delta_ic_lt_0002": bool(abs(delta_ic) < 0.002),
        "sanity_pass": bool(per_day["mean"] >= 0.99 and per_day["min"] >= 0.99 and abs(delta_ic) < 0.002),
    }
    print(json.dumps(res, indent=2), flush=True)
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
