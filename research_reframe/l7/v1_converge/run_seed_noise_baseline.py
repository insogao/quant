"""Seed-noise baseline & replacement parity gate for micro_days=4 vs None on late-2024 fold (2024-12-02).

Modes:
  --run      : Fit late-2024 fold (pearson_ic, epochs=20) with given --seed and --micro-days, saving preds .npz + JSON.
  --evaluate : Given None_s05.npz, None_s06.npz, and micro4_s05.npz (or parity JSON), evaluate the replacement gate:
                 per-day rank corr(micro4 s05, None s05) >= per-day rank corr(None s05, None s06) - 0.02
                 AND |DeltaIC(micro4 vs None)| <= max(|DeltaIC(None s05 vs None s06)|, 0.002)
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


def _per_day_corr(dates: np.ndarray, p1: np.ndarray, p2: np.ndarray, *, rank: bool = True) -> dict[str, float]:
    cs = []
    for d in np.unique(dates):
        m = (dates == d) & np.isfinite(p1) & np.isfinite(p2)
        if int(m.sum()) >= 30:
            if rank:
                r, _ = spearmanr(p1[m], p2[m])
            else:
                r = float(np.corrcoef(p1[m].astype(np.float64), p2[m].astype(np.float64))[0, 1])
            if np.isfinite(r):
                cs.append(float(r))
    return {
        "mean": round(float(np.mean(cs)), 6) if cs else float("nan"),
        "median": round(float(np.median(cs)), 6) if cs else float("nan"),
        "min": round(float(np.min(cs)), 6) if cs else float("nan"),
        "n_days": len(cs),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Seed-noise baseline & replacement parity gate for micro_days=4.")
    ap.add_argument("--mode", choices=["run", "evaluate"], required=True)
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument("--micro-days", type=int, default=0, help="0 -> None")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--loss-type", type=str, default="pearson_ic")
    ap.add_argument("--max-gpu-dataset-gib", type=float, default=20.0)
    ap.add_argument("--out-npz", type=str, default="")
    ap.add_argument("--out-json", type=str, default="")
    # Evaluate mode inputs
    ap.add_argument("--none-s05", type=str, default="")
    ap.add_argument("--none-s06", type=str, default="")
    ap.add_argument("--micro4-s05", type=str, default="")
    ap.add_argument("--parity-json", type=str, default="")
    args = ap.parse_args()

    if args.mode == "run":
        meta, x_all, y_h5, row_dates, label_end_dates, elig = load_2011_2024_107_matrix()
        cal = [dt.date.fromisoformat(str(d)) for d in np.unique(row_dates)]
        folds = build_refit_schedule(cal, start_date=dt.date(2024, 1, 1), end_date=REP_CAP, step="monthly")
        late_fold = folds[-1]
        md = None if args.micro_days <= 0 else int(args.micro_days)
        cfg = make_n_v1_config(
            n_features=107, loss_type=args.loss_type, epochs=args.epochs, seed=args.seed, micro_days=md
        )
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        pr_idx, preds, info = fit_and_predict_n_v1_fold(
            x_all, y_h5, row_dates, label_end_dates, elig, late_fold, cfg,
            fc_start=FC_START, device=dev, max_gpu_dataset_gib=args.max_gpu_dataset_gib, monitor_train_val=True,
        )
        ic = _mean_daily_spearman(row_dates[pr_idx], preds, y_h5[pr_idx])
        tm = info.get("train_monitor") or {}
        summary = {
            "fold": str(late_fold.t_k),
            "seed": args.seed,
            "micro_days": md,
            "loss_type": args.loss_type,
            "epochs": args.epochs,
            "ic": round(ic, 6),
            "train_sec": info["train_sec"],
            "peak_vram_reserved_gib": round(float(tm.get("peak_reserved", 0.0)) / (1024**3), 3) if tm else info["peak_vram_reserved_gib"],
            "train_gpu_util_pct": round(float(tm.get("mean_gpu_utilization", 0.0)), 2) if tm else None,
        }
        if args.out_npz:
            p_npz = Path(args.out_npz)
            p_npz.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                p_npz,
                pr_idx=pr_idx.astype(np.int64),
                preds=preds.astype(np.float32),
                dates=row_dates[pr_idx].astype("datetime64[D]"),
                y=y_h5[pr_idx].astype(np.float32),
                summary_json=np.array(json.dumps(summary)),
            )
        if args.out_json:
            p_js = Path(args.out_json)
            p_js.parent.mkdir(parents=True, exist_ok=True)
            p_js.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2), flush=True)
        return

    # Evaluate replacement gate
    z05 = np.load(args.none_s05, allow_pickle=False)
    z06 = np.load(args.none_s06, allow_pickle=False)
    assert np.array_equal(z05["pr_idx"], z06["pr_idx"])
    dates, y = z05["dates"], z05["y"]
    p05, p06 = z05["preds"], z06["preds"]
    ic05 = _mean_daily_spearman(dates, p05, y)
    ic06 = _mean_daily_spearman(dates, p06, y)
    seed_rank_corr = _per_day_corr(dates, p05, p06, rank=True)
    seed_pear_corr = _per_day_corr(dates, p05, p06, rank=False)
    seed_delta_ic = ic06 - ic05

    res: dict[str, Any] = {
        "fold": str(json.loads(str(z05["summary_json"]))["fold"]),
        "ic_none_s05": round(ic05, 6),
        "ic_none_s06": round(ic06, 6),
        "delta_ic_between_seeds": round(seed_delta_ic, 6),
        "seed_baseline_per_day_rank_corr": seed_rank_corr,
        "seed_baseline_per_day_pearson_corr": seed_pear_corr,
    }
    if args.micro4_s05:
        zm4 = np.load(args.micro4_s05, allow_pickle=False)
        assert np.array_equal(z05["pr_idx"], zm4["pr_idx"])
        pm4 = zm4["preds"]
        ic_m4 = _mean_daily_spearman(dates, pm4, y)
        m4_rank_corr = _per_day_corr(dates, pm4, p05, rank=True)
        m4_pear_corr = _per_day_corr(dates, pm4, p05, rank=False)
        m4_delta_ic = ic_m4 - ic05
        corr_pass = bool(m4_rank_corr["mean"] >= seed_rank_corr["mean"] - 0.02)
    else:
        pj = json.loads(Path(args.parity_json).read_text(encoding="utf-8"))
        ic_m4 = float(pj["ic_micro"])
        m4_rank_corr = None
        m4_pear_corr = pj["corr_preds_per_day"]
        m4_delta_ic = float(pj["ic_diff"])
        corr_pass = bool(m4_pear_corr["mean"] >= seed_pear_corr["mean"] - 0.02)

    ic_thresh = max(abs(seed_delta_ic), 0.002)
    ic_pass = bool(abs(m4_delta_ic) <= ic_thresh)
    res.update({
        "ic_micro4_s05": round(ic_m4, 6),
        "delta_ic_micro4_vs_none": round(m4_delta_ic, 6),
        "micro4_per_day_rank_corr": m4_rank_corr,
        "micro4_per_day_pearson_corr": m4_pear_corr,
        "gate_corr_pass": corr_pass,
        "gate_ic_pass": ic_pass,
        "ic_threshold": round(ic_thresh, 6),
        "replacement_gate_pass": bool(corr_pass and ic_pass),
    })
    print(json.dumps(res, indent=2), flush=True)
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
