"""Walk-forward OOS prediction generator for L7 V1-CONVERGE (v0.2 + Amendment A1).

STRICT ZERO-OUTCOME RULE (§9 A1 item 3):
- This script generates OOS predictions (`2013-04-01..2024-12-31`) and writes a SHA-256
  manifest with ONLY row counts, date coverage, and NaN rates.
- It NEVER computes IC, RankIC, portfolio returns, or any outcome metric.
- Hard date cap <= 2024-12-31 asserted on every input and output; never reads >= 2025-01-01.

Legs:
- `l_v1`: 5-seed LGBM (`L1_expanding_M` + Block D = 107 features), monthly refit, single process
  with `n_jobs <= 20`, daily cross-sectional rank-averaged across seeds.
- `n_v1`: 3-seed causal `N2_expanding_M` (`107` features, 0 MKT_STATE, `pearson_ic`, `bf16`,
  GPU-resident on Colab L4, no subsample), quarterly refit, daily rank-averaged across seeds.
- `n_v1_zmse`: 1-seed descriptive `z_mse` arm (quarterly refit, Colab L4).
"""
from __future__ import annotations

import argparse
import datetime as dt
import gc
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import polars as pl
from scipy.stats import rankdata

from research_reframe.common.paths import quant_root
from research_reframe.common.resources import tree_rss_gib
from research_reframe.common.walkforward import (
    build_refit_schedule,
    select_pred_indices,
    select_train_indices,
)
from research_reframe.l7.noise.study_noise import (
    FC_START,
    L1_N_EST,
    L1_PARAMS,
    REP_CAP,
    assert_date_le,
)
from research_reframe.l7.v1_converge.n_v1 import (
    N_V1_LABEL_NAME,
    N_V1_SEEDS,
    assert_rank_target,
    fit_and_predict_n_v1_fold,
    load_2011_2024_107_matrix,
    make_n_v1_config,
    v1_code_fingerprint,
)
from research_reframe.ledger.core import canonical, file_sha256

PRED_START: dt.date = dt.date(2013, 4, 1)
PRED_END: dt.date = dt.date(2024, 12, 31)
L_V1_SEEDS: tuple[int, ...] = (20261128, 20261129, 20261130, 20261131, 20261132)
Z_MSE_SEEDS: tuple[int, ...] = (20261205,)


def _daily_rank_average(
    dates: np.ndarray,
    seed_preds: list[np.ndarray],
) -> np.ndarray:
    """Average per-seed predictions by daily cross-sectional percentile rank in [0, 1]."""
    n = len(dates)
    if len(seed_preds) == 1:
        return seed_preds[0].astype(np.float32, copy=False)
    order = np.argsort(dates, kind="mergesort")
    d_ord = dates[order]
    splits = np.flatnonzero(d_ord[1:] != d_ord[:-1]) + 1
    starts = np.r_[0, splits]
    ends = np.r_[splits, n]

    out = np.full(n, np.nan, dtype=np.float32)
    k = len(seed_preds)
    for st, en in zip(starts, ends):
        idx = order[st:en]
        acc = np.zeros(len(idx), dtype=np.float64)
        cnt = np.zeros(len(idx), dtype=np.int32)
        for sp in seed_preds:
            vals = sp[idx]
            fin = np.isfinite(vals)
            m = int(fin.sum())
            if m >= 2:
                r = (rankdata(vals[fin]) - 1.0) / float(m - 1)
                acc[fin] += r
                cnt[fin] += 1
            elif m == 1:
                acc[fin] += 0.5
                cnt[fin] += 1
        ok = cnt == k
        out[idx[ok]] = (acc[ok] / float(k)).astype(np.float32)
    return out


def _save_seed_parquet(
    out_path: Path,
    meta: pl.DataFrame,
    row_dates: np.ndarray,
    preds_full: np.ndarray,
) -> dict[str, Any]:
    """Write strictly `[PRED_START, PRED_END]` predictions with ZERO outcome metrics."""
    mask = (row_dates >= np.datetime64(PRED_START, "D")) & (row_dates <= np.datetime64(PRED_END, "D"))
    idx = np.flatnonzero(mask & np.isfinite(preds_full))
    df = pl.DataFrame({
        "symbol": meta["symbol"].gather(idx.tolist()),
        "date": meta["date"].gather(idx.tolist()),
        "prediction": preds_full[idx].astype(np.float32),
    })
    assert_date_le(df["date"], out_path.name, PRED_END)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out_path)
    n_elig_span = int(np.sum(mask & meta["eligible"].to_numpy().astype(bool)))
    return {
        "file": out_path.name,
        "sha256": file_sha256(out_path),
        "n_rows": int(df.height),
        "n_elig_span": n_elig_span,
        "coverage_ratio": round(float(df.height) / max(n_elig_span, 1), 6),
        "n_dates": int(df["date"].n_unique()),
        "date_min": str(df["date"].min()),
        "date_max": str(df["date"].max()),
        "nan_rate": round(float(df["prediction"].null_count() + df["prediction"].is_nan().sum()) / max(df.height, 1), 6),
    }


def _load_verified_ckpt(f_ckpt: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load a fold checkpoint `.npz` and REFUSE loudly if recorded `label != 'y_rank5'` (Amendment A4)."""
    z = np.load(f_ckpt)
    if "label" not in z.files:
        raise ValueError(f"Refusing legacy checkpoint without 'label' tag: {f_ckpt}")
    lbl = str(z["label"].item()) if z["label"].ndim == 0 else str(z["label"])
    if lbl != N_V1_LABEL_NAME:
        raise ValueError(
            f"Refusing checkpoint with label={lbl!r} != {N_V1_LABEL_NAME!r}: {f_ckpt}"
        )
    return z["pr_idx"], z["preds"]


def run_l_v1(
    *,
    seeds: Sequence[int],
    out_dir: Path,
    n_jobs: int = 16,
    data_root: Path | None = None,
) -> dict[str, Any]:
    """Generate monthly expanding L_V1 (107 features) OOS predictions, 2013-04..2024-12. Zero outcomes."""
    from lightgbm import LGBMRegressor

    t0 = time.perf_counter()
    meta, x_all, y_rank5, row_dates, label_end_dates, elig = load_2011_2024_107_matrix(data_root)
    assert_rank_target(y_rank5[elig], "run_l_v1")
    cal = [dt.date.fromisoformat(str(d)) for d in np.unique(row_dates)]
    folds = build_refit_schedule(cal, start_date=PRED_START, end_date=PRED_END, step="monthly")
    n_tot = len(row_dates)
    print(f"[L_V1] loaded {n_tot:,} x {x_all.shape[1]}, label={N_V1_LABEL_NAME}, {len(folds)} monthly folds, seeds={list(seeds)}, rss={tree_rss_gib():.2f}GiB", flush=True)

    seed_infos: dict[str, Any] = {}
    ckpt_dir = out_dir / "_ckpt_L_V1"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    for sd in seeds:
        sd_file = out_dir / f"L_V1_s{sd}.parquet"
        if sd_file.exists():
            print(f"[L_V1] seed {sd} already exists -> skipping", flush=True)
            continue
        t_s = time.perf_counter()
        preds_full = np.full(n_tot, np.nan, dtype=np.float32)
        for fi, fold in enumerate(folds):
            f_ckpt = ckpt_dir / f"s{sd}_f{fi:03d}_{fold.t_k}.npz"
            if f_ckpt.exists():
                pr_idx_c, preds_c = _load_verified_ckpt(f_ckpt)
                preds_full[pr_idx_c] = preds_c
                continue
            tr_idx, tr_w = select_train_indices(
                row_dates, label_end_dates, elig, np.isfinite(y_rank5), fold.t_k, "expanding", fc_start=FC_START
            )
            pr_idx = select_pred_indices(row_dates, elig, fold.t_k, fold.t_next)
            if len(tr_idx) == 0 or len(pr_idx) == 0:
                continue
            assert_rank_target(y_rank5[tr_idx], f"run_l_v1(s{sd},f{fi:03d})")
            mcs = max(200, int(round(L1_PARAMS["min_child_frac"] * len(tr_idx))))
            mdl = LGBMRegressor(
                n_estimators=L1_N_EST,
                num_leaves=L1_PARAMS["num_leaves"],
                min_child_samples=mcs,
                learning_rate=0.05,
                colsample_bytree=L1_PARAMS["colsample_bytree"],
                subsample=0.8,
                subsample_freq=1,
                reg_lambda=L1_PARAMS["reg_lambda"],
                n_jobs=int(n_jobs),
                random_state=int(sd),
                feature_fraction_seed=int(sd),
                bagging_seed=int(sd),
                data_random_seed=int(sd),
                deterministic=True,
                force_col_wise=True,
                verbosity=-1,
            )
            # Chunk-free float32 copy of training slice only (~3-4 GiB max at late 2024 -> <=10 GiB RSS)
            x_tr = np.asarray(x_all[tr_idx], dtype=np.float32)
            mdl.fit(x_tr, y_rank5[tr_idx], sample_weight=tr_w)
            del x_tr
            x_pr = np.asarray(x_all[pr_idx], dtype=np.float32)
            pr_vals = mdl.predict(x_pr).astype(np.float32)
            preds_full[pr_idx] = pr_vals
            np.savez_compressed(
                f_ckpt,
                pr_idx=pr_idx.astype(np.int64),
                preds=pr_vals,
                label=np.array(N_V1_LABEL_NAME),
            )
            del x_pr, mdl
            if (fi + 1) % 20 == 0 or fi == len(folds) - 1:
                gc.collect()
                print(
                    f"[L_V1 s{sd}] fold {fi+1}/{len(folds)} ({fold.t_k}) elapsed={time.perf_counter()-t_s:.1f}s rss={tree_rss_gib():.2f}GiB",
                    flush=True,
                )
        info = _save_seed_parquet(sd_file, meta, row_dates, preds_full)
        info["elapsed_sec"] = round(time.perf_counter() - t_s, 1)
        seed_infos[str(sd)] = info
        del preds_full
        gc.collect()

    return {"leg": "l_v1", "elapsed_sec": round(time.perf_counter() - t0, 1), "seeds": seed_infos}


def run_n_v1(
    *,
    leg_name: str,
    loss_type: str,
    seeds: Sequence[int],
    out_dir: Path,
    max_gpu_dataset_gib: float = 20.0,
    micro_days: int | None = None,
    epochs: int = 20,
    data_root: Path | None = None,
    sync_drive: str | None = None,
    fold_start: int = 0,
    fold_end: int | None = None,
    amp_dtype: str = "bf16",
    vm_tag: str = "",
) -> dict[str, Any]:
    """Generate quarterly expanding N_V1 (107 features, 0 MKT_STATE) OOS predictions, 2013-04..2024-12. Zero outcomes."""
    import subprocess
    import torch

    t0 = time.perf_counter()
    meta, x_all, y_rank5, row_dates, label_end_dates, elig = load_2011_2024_107_matrix(data_root)
    assert_rank_target(y_rank5[elig], f"run_n_v1:{leg_name}")
    cal = [dt.date.fromisoformat(str(d)) for d in np.unique(row_dates)]
    folds = build_refit_schedule(cal, start_date=PRED_START, end_date=PRED_END, step="quarterly")
    n_tot = len(row_dates)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    f_lo = max(0, int(fold_start))
    f_hi = len(folds) if fold_end is None else min(len(folds), int(fold_end))
    partial = (f_lo > 0) or (f_hi < len(folds))
    print(
        f"[{leg_name}] loaded {n_tot:,} x {x_all.shape[1]}, label={N_V1_LABEL_NAME}, folds[{f_lo}:{f_hi}]/{len(folds)}, "
        f"seeds={list(seeds)}, dev={dev}, micro_days={micro_days}, amp_dtype={amp_dtype}, vm_tag={vm_tag}",
        flush=True,
    )

    ckpt_dir = out_dir / f"_ckpt_{leg_name}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    seed_infos: dict[str, Any] = {}

    for sd in seeds:
        sd_file = out_dir / f"{leg_name}_s{sd}.parquet"
        if sd_file.exists() and not partial:
            print(f"[{leg_name}] seed {sd} already complete -> skipping", flush=True)
            continue
        t_s = time.perf_counter()
        preds_full = np.full(n_tot, np.nan, dtype=np.float32)
        for fi in range(f_lo, f_hi):
            fold = folds[fi]
            f_ckpt = ckpt_dir / f"s{sd}_f{fi:03d}_{fold.t_k}.npz"
            if f_ckpt.exists():
                pr_idx_c, preds_c = _load_verified_ckpt(f_ckpt)
                preds_full[pr_idx_c] = preds_c
                continue
            cfg = make_n_v1_config(
                n_features=107,
                loss_type=loss_type,
                epochs=epochs,
                seed=int(sd) + fi * 1009,
                micro_days=micro_days,
                amp_dtype=amp_dtype,
            )
            print(
                f"[{leg_name} s{sd}] START fold {fi+1}/{len(folds)} ({fold.t_k}) "
                f"label={N_V1_LABEL_NAME} amp={amp_dtype} micro_days={micro_days} vm={vm_tag}",
                flush=True,
            )
            pr_idx, pr_vals, finfo = fit_and_predict_n_v1_fold(
                x_all,
                y_rank5,
                row_dates,
                label_end_dates,
                elig,
                fold,
                cfg,
                fc_start=FC_START,
                device=dev,
                max_gpu_dataset_gib=max_gpu_dataset_gib,
                monitor_train_val=False,
            )
            preds_full[pr_idx] = pr_vals.astype(np.float32)
            np.savez_compressed(
                f_ckpt,
                pr_idx=pr_idx.astype(np.int64),
                preds=pr_vals.astype(np.float32),
                label=np.array(N_V1_LABEL_NAME),
                amp_dtype=np.array(str(amp_dtype)),
                micro_days=np.array(-1 if micro_days is None else int(micro_days), dtype=np.int32),
                epochs=np.array(int(epochs), dtype=np.int32),
                n_features=np.array(107, dtype=np.int32),
                code_fingerprint=np.array(v1_code_fingerprint()),
                vm_tag=np.array(str(vm_tag)),
            )
            print(
                f"[{leg_name} s{sd}] fold {fi+1}/{len(folds)} ({fold.t_k}) "
                f"n_tr={finfo['n_train_rows']:,} n_pr={finfo['n_pred_rows']:,} "
                f"mode={finfo['storage_mode']} train={finfo['train_sec']:.1f}s "
                f"vram_res={finfo['peak_vram_reserved_gib']:.2f}GiB",
                flush=True,
            )
            if sync_drive:
                subprocess.run(
                    ["rclone", "copy", str(f_ckpt), f"{sync_drive}/_ckpt_{leg_name}", "--checksum"],
                    check=False,
                )
        if not partial:
            # Ensure any earlier folds already on disk are included before saving full parquet
            for fi, fold in enumerate(folds):
                f_ckpt = ckpt_dir / f"s{sd}_f{fi:03d}_{fold.t_k}.npz"
                if f_ckpt.exists():
                    pr_idx_c, preds_c = _load_verified_ckpt(f_ckpt)
                    preds_full[pr_idx_c] = preds_c
            info = _save_seed_parquet(sd_file, meta, row_dates, preds_full)
            info["elapsed_sec"] = round(time.perf_counter() - t_s, 1)
            seed_infos[str(sd)] = info
            if sync_drive:
                subprocess.run(["rclone", "copy", str(sd_file), sync_drive, "--checksum"], check=False)
        else:
            seed_infos[str(sd)] = {
                "folds": f"{f_lo}:{f_hi}",
                "elapsed_sec": round(time.perf_counter() - t_s, 1),
            }
        del preds_full
        gc.collect()

    return {"leg": leg_name, "elapsed_sec": round(time.perf_counter() - t0, 1), "seeds": seed_infos}


def aggregate_and_build_manifest(out_dir: Path) -> dict[str, Any]:
    """Build daily rank-averaged ensembles (`L_V1.parquet`, `N_V1.parquet`, `N_V1_zMSE.parquet`)
    and write `PRED_MANIFEST.json` with SHA-256, row counts, coverage, and NaN rates ONLY.
    Computes ZERO IC, book, or any outcome metric!
    """
    out_dir = Path(out_dir)
    specs = [
        ("L_V1", [out_dir / f"L_V1_s{s}.parquet" for s in L_V1_SEEDS]),
        ("N_V1", [out_dir / f"N_V1_s{s}.parquet" for s in N_V1_SEEDS]),
        ("N_V1_zMSE", [out_dir / f"N_V1_zMSE_s{s}.parquet" for s in Z_MSE_SEEDS]),
    ]
    files_meta: dict[str, Any] = {}
    for arm_name, seed_files in specs:
        present = [p for p in seed_files if p.exists()]
        if not present:
            continue
        dfs = [pl.read_parquet(p) for p in present]
        for p, df in zip(present, dfs):
            assert_date_le(df["date"], p.name, PRED_END)
            files_meta[p.name] = {
                "sha256": file_sha256(p),
                "size_bytes": int(p.stat().st_size),
                "n_rows": int(df.height),
                "n_dates": int(df["date"].n_unique()),
                "date_min": str(df["date"].min()),
                "date_max": str(df["date"].max()),
                "nan_rate": round(float(df["prediction"].null_count() + df["prediction"].is_nan().sum()) / max(df.height, 1), 6),
            }
        if len(present) == len(seed_files):
            base = dfs[0].select(["symbol", "date"])
            dates_np = base["date"].to_numpy().astype("datetime64[D]")
            seed_arrs = [dfs[0]["prediction"].to_numpy().astype(np.float32)]
            for df_k in dfs[1:]:
                joined = base.join(df_k, on=["symbol", "date"], how="left")
                seed_arrs.append(joined["prediction"].to_numpy().astype(np.float32))
            ens = _daily_rank_average(dates_np, seed_arrs)
            ens_df = base.with_columns(pl.Series("prediction", ens)).filter(pl.col("prediction").is_finite())
            assert_date_le(ens_df["date"], f"{arm_name}.parquet", PRED_END)
            ens_path = out_dir / f"{arm_name}.parquet"
            ens_df.write_parquet(ens_path)
            files_meta[ens_path.name] = {
                "sha256": file_sha256(ens_path),
                "size_bytes": int(ens_path.stat().st_size),
                "n_rows": int(ens_df.height),
                "n_dates": int(ens_df["date"].n_unique()),
                "date_min": str(ens_df["date"].min()),
                "date_max": str(ens_df["date"].max()),
                "nan_rate": round(float(ens_df["prediction"].null_count() + ens_df["prediction"].is_nan().sum()) / max(ens_df.height, 1), 6),
                "n_seeds_bagged": len(present),
            }

    # Build frozen B_V1 50/50 daily rank blend (F03) when both L_V1.parquet and N_V1.parquet exist
    l_path, n_path = out_dir / "L_V1.parquet", out_dir / "N_V1.parquet"
    if l_path.exists() and n_path.exists():
        from research_reframe.l7.v1_converge.blend import blend_b_v1

        b_df, b_info = blend_b_v1(pl.read_parquet(l_path), pl.read_parquet(n_path), max_date=PRED_END)
        b_path = out_dir / "B_V1.parquet"
        b_df.write_parquet(b_path)
        files_meta[b_path.name] = {
            "sha256": file_sha256(b_path),
            "size_bytes": int(b_path.stat().st_size),
            "n_rows": int(b_df.height),
            "n_dates": int(b_df["date"].n_unique()),
            "date_min": str(b_df["date"].min()),
            "date_max": str(b_df["date"].max()),
            "nan_rate": round(float(b_df["prediction"].null_count() + b_df["prediction"].is_nan().sum()) / max(b_df.height, 1), 6),
            "blend_info": b_info,
        }

    manifest = {
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "span": f"{PRED_START}..{PRED_END}",
        "max_date_cap": str(PRED_END),
        "label": N_V1_LABEL_NAME,
        "code_fingerprint": v1_code_fingerprint(),
        "amendment": "A4 (label=y_rank5 in [-0.5, +0.5], matching all prior L1/N1/N2/N4 models; micro_days=4 frozen)",
        "outcome_metrics_computed": False,
        "files": files_meta,
    }
    manifest_sha = hashlib.sha256(canonical(manifest)).hexdigest()
    manifest["manifest_sha256"] = manifest_sha
    man_path = out_dir / "PRED_MANIFEST.json"
    man_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Generate V1-CONVERGE OOS predictions (2013-04..2024-12; ZERO outcomes).")
    ap.add_argument("--leg", choices=["l_v1", "n_v1", "n_v1_zmse", "manifest"], required=True)
    ap.add_argument("--seeds", type=str, default="", help="Comma-separated seed list override")
    ap.add_argument("--out-dir", type=str, default=str(quant_root() / "research_reframe/l7/v1_converge/results/preds"))
    ap.add_argument("--n-jobs", type=int, default=16)
    ap.add_argument("--max-gpu-dataset-gib", type=float, default=20.0)
    ap.add_argument("--micro-days", type=int, default=0, help="0 -> full days_per_batch=8")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--sync-drive", type=str, default="")
    ap.add_argument("--fold-start", type=int, default=0)
    ap.add_argument("--fold-end", type=int, default=-1, help="-1 -> all folds")
    ap.add_argument("--amp-dtype", choices=["bf16", "fp16"], default="bf16")
    ap.add_argument("--vm-tag", type=str, default="")
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    f_end = None if args.fold_end < 0 else int(args.fold_end)

    if args.leg == "manifest":
        man = aggregate_and_build_manifest(out_dir)
        print(json.dumps(man, indent=2))
        return

    if args.leg == "l_v1":
        sds = [int(x) for x in args.seeds.split(",") if x.strip()] if args.seeds else list(L_V1_SEEDS)
        res = run_l_v1(seeds=sds, out_dir=out_dir, n_jobs=args.n_jobs)
    elif args.leg == "n_v1":
        sds = [int(x) for x in args.seeds.split(",") if x.strip()] if args.seeds else list(N_V1_SEEDS)
        md = None if args.micro_days <= 0 else int(args.micro_days)
        res = run_n_v1(
            leg_name="N_V1",
            loss_type="pearson_ic",
            seeds=sds,
            out_dir=out_dir,
            max_gpu_dataset_gib=args.max_gpu_dataset_gib,
            micro_days=md,
            epochs=args.epochs,
            sync_drive=args.sync_drive or None,
            fold_start=args.fold_start,
            fold_end=f_end,
            amp_dtype=args.amp_dtype,
            vm_tag=args.vm_tag,
        )
    else:
        sds = [int(x) for x in args.seeds.split(",") if x.strip()] if args.seeds else list(Z_MSE_SEEDS)
        md = None if args.micro_days <= 0 else int(args.micro_days)
        res = run_n_v1(
            leg_name="N_V1_zMSE",
            loss_type="z_mse",
            seeds=sds,
            out_dir=out_dir,
            max_gpu_dataset_gib=args.max_gpu_dataset_gib,
            micro_days=md,
            epochs=args.epochs,
            sync_drive=args.sync_drive or None,
            fold_start=args.fold_start,
            fold_end=f_end,
            amp_dtype=args.amp_dtype,
            vm_tag=args.vm_tag,
        )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
