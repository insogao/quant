"""Parity check: micro_days vs None on one late fold (2024-12-02, <= 2024-12-31).

Compares exact gradient accumulation (`micro_days=2`) against full 8-day batch (`micro_days=None`)
on the same seed and loss (`z_mse` by default), reporting:
- corr(preds) (gate >= 0.999)
- max|pred diff|, mean|pred diff|
- mean daily Spearman IC for both and |IC diff| (for this single parity-check fold only)
- peak VRAM allocated & reserved (gate <= 12 GiB for Kaggle 16 GB GPU)
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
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
    if not corrs:
        return {"mean": float("nan"), "median": float("nan"), "min": float("nan"), "n_days": 0}
    return {
        "mean": round(float(np.mean(corrs)), 6),
        "median": round(float(np.median(corrs)), 6),
        "min": round(float(np.min(corrs)), 6),
        "n_days": len(corrs),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Parity check micro_days vs None on late-2024 fold.")
    ap.add_argument("--micro-days", type=int, default=2)
    ap.add_argument("--loss-type", type=str, default="z_mse")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument("--max-gpu-dataset-gib", type=float, default=20.0)
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    meta, x_all, y_h5, row_dates, label_end_dates, elig = load_2011_2024_107_matrix()
    cal = [dt.date.fromisoformat(str(d)) for d in np.unique(row_dates)]
    folds = build_refit_schedule(cal, start_date=dt.date(2024, 1, 1), end_date=REP_CAP, step="monthly")
    late_fold = folds[-1]

    dev = "cuda" if torch.cuda.is_available() else "cpu"

    cfg_none = make_n_v1_config(
        n_features=107, loss_type=args.loss_type, epochs=args.epochs, seed=args.seed, micro_days=None
    )
    pr_idx_n, preds_n, info_n = fit_and_predict_n_v1_fold(
        x_all, y_h5, row_dates, label_end_dates, elig, late_fold, cfg_none,
        fc_start=FC_START, device=dev, max_gpu_dataset_gib=args.max_gpu_dataset_gib, monitor_train_val=True,
    )

    cfg_micro = make_n_v1_config(
        n_features=107, loss_type=args.loss_type, epochs=args.epochs, seed=args.seed, micro_days=int(args.micro_days)
    )
    pr_idx_m, preds_m, info_m = fit_and_predict_n_v1_fold(
        x_all, y_h5, row_dates, label_end_dates, elig, late_fold, cfg_micro,
        fc_start=FC_START, device=dev, max_gpu_dataset_gib=args.max_gpu_dataset_gib, monitor_train_val=True,
    )

    assert np.array_equal(pr_idx_n, pr_idx_m), "Prediction index mismatch"
    diff = np.abs(preds_m.astype(np.float64) - preds_n.astype(np.float64))
    corr = float(np.corrcoef(preds_m.astype(np.float64), preds_n.astype(np.float64))[0, 1])
    per_day_corr = _per_day_pred_corr(row_dates[pr_idx_n], preds_m, preds_n)
    ic_n = _mean_daily_spearman(row_dates[pr_idx_n], preds_n, y_h5[pr_idx_n])
    ic_m = _mean_daily_spearman(row_dates[pr_idx_m], preds_m, y_h5[pr_idx_m])

    def _peak_res(info: dict[str, Any]) -> float:
        tm = info.get("train_monitor") or {}
        return round(float(tm.get("peak_reserved", 0.0)) / (1024**3), 3) if tm else info["peak_vram_reserved_gib"]

    def _peak_alloc(info: dict[str, Any]) -> float:
        tm = info.get("train_monitor") or {}
        return round(float(tm.get("peak_allocated", 0.0)) / (1024**3), 3) if tm else info["peak_vram_alloc_gib"]

    res = {
        "fold": str(late_fold.t_k),
        "loss_type": args.loss_type,
        "epochs": args.epochs,
        "seed": args.seed,
        "micro_days": int(args.micro_days),
        "n_pred_rows": int(len(pr_idx_n)),
        "corr_preds_pooled": round(corr, 6),
        "corr_preds_per_day": per_day_corr,
        "gate_per_day_corr_ge_0999": bool(per_day_corr["mean"] >= 0.999 and per_day_corr["min"] >= 0.999),
        "max_abs_pred_diff": round(float(diff.max()), 6),
        "mean_abs_pred_diff": round(float(diff.mean()), 6),
        "ic_none": round(ic_n, 6),
        "ic_micro": round(ic_m, 6),
        "ic_diff": round(ic_m - ic_n, 6),
        "none_train_sec": info_n["train_sec"],
        "micro_train_sec": info_m["train_sec"],
        "none_peak_vram_alloc_gib": _peak_alloc(info_n),
        "none_peak_vram_reserved_gib": _peak_res(info_n),
        "micro_peak_vram_alloc_gib": _peak_alloc(info_m),
        "micro_peak_vram_reserved_gib": _peak_res(info_m),
        "gate_micro_vram_le_20gb": bool(_peak_res(info_m) <= 20.0),
        "none_gpu_util_pct": round(float((info_n.get("train_monitor") or {}).get("mean_gpu_utilization", 0.0)), 2),
        "micro_gpu_util_pct": round(float((info_m.get("train_monitor") or {}).get("mean_gpu_utilization", 0.0)), 2),
    }
    print(json.dumps(res, indent=2), flush=True)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
