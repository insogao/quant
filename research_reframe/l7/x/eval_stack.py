"""4-block cross-fitted stacking (G2 + C1_POS) and full statistical evaluation for L7 Module X.

Computes:
- 4-block temporal cross-fitted OOF G2 predictions (12-day embargo + internal purged 10% ES)
  stacked with C1_POS (exact 89-feature C1_POS LightGBM 4-point grid + g2_oof_rank).
- Fixed-weight rank blends (w=0.25, w=0.50) of G2 and C1_POS (descriptive).
- Primary test (1 test in combined L7 Holm m=3 family): G2 - G1 on ex_open_limit (HAC6, TOST 0.004).
- Secondary tests:
  - G2 - G1 on all
  - G2 - G1b on ex_open_limit & all
  - G1 - G0 on ex_open_limit & all
  - G2 - G0 and G1b - G1 on ex_open_limit & all (diagnostic)
  - Cross-fitted stack(G2, C1_POS) - C1_POS on ex_open_limit & all
- Descriptive delta IC on market-down days (day-t EW return < causal trailing mean - 1*sigma,
  using strictly causal trailing 60-day [t-60, t-1] window; plus 252-day sensitivity).
- Running count of prior validation-panel uses in attempts.jsonl (Opus F13).
"""
from __future__ import annotations

import datetime as dt
import gc
import json
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
from lightgbm import LGBMRegressor, early_stopping, log_evaluation
from scipy.stats import rankdata

from ...dataset import disk_check
from ...l4.access import public_scan
from ...l5.e0.features import BASE_74
from ...l5.e0.runner import GRID, MAX_TREES, PATIENCE as LGBM_PATIENCE
from ...l5.e0.stats import (
    DEFAULT_EQ_BOUND,
    DEFAULT_LAGS,
    hac_stats,
    holm_adjust,
    paired_comparison,
    tost_conclusion,
)
from ...l5.img.data import DensePanel, build_fold_split
from ...l5.img.stage_a_pos import _extract_c0_l3_matrices, pos_feature_names
from ...l5.probe.data import tree_rss_gib
from ...ranking_v2 import SEED, daily_ic, impute
from .config import (
    ATTEMPTS_PATH,
    CKPT_DIR,
    CROSSFIT_BLOCKS,
    CROSSFIT_EMBARGO_DAYS,
    E0_PRED_DIR,
    FOLDS,
    IMG_PRED_DIR,
    L7_COMBINED_HOLM_M,
    LGBM_THREADS,
    MAX_ALLOWED_DATE,
    MAX_EPOCHS,
    MAX_RSS_GIB,
    MEASURES,
    MODELS,
    PANEL_PATH,
    PATIENCE,
    PRED_DIR,
    RESULTS_DIR,
    SEEDS,
)
from .data import (
    DayCrossSectionDataset,
    assert_date_boundary,
    build_temporal_crossfit_day_blocks,
    compute_internal_es_split,
)
from .train_engine import (
    GPUFoldCache,
    daily_rank_ensemble,
    fit_model_seed,
    log_x_attempt,
    predict_days_flat,
)


def daily_centered_rank(values: np.ndarray, days: np.ndarray) -> np.ndarray:
    """Within-day centered percentile rank in (-0.5, +0.5); NaNs stay NaN."""
    out = np.full(len(values), np.nan, dtype=np.float32)
    vals = np.asarray(values, dtype=np.float64)
    for d in np.unique(days):
        idx = np.flatnonzero(days == d)
        v = vals[idx]
        ok = np.isfinite(v)
        n_ok = int(ok.sum())
        if n_ok > 1:
            out[idx[ok]] = ((rankdata(v[ok], method="average") - 0.5) / float(n_ok) - 0.5).astype(np.float32)
        elif n_ok == 1:
            out[idx[ok]] = 0.0
    return out


def compute_rank_blend(base_pred: np.ndarray, nn_pred: np.ndarray, days: np.ndarray, w_nn: float) -> np.ndarray:
    r_base = daily_centered_rank(base_pred, days)
    r_nn = daily_centered_rank(nn_pred, days)
    r_nn_f = np.where(np.isfinite(r_nn), r_nn, r_base)
    return ((1.0 - w_nn) * r_base + w_nn * r_nn_f).astype(np.float32)


def compute_g2_oof_for_fold(
    ds: DayCrossSectionDataset,
    device: torch.device,
    seeds: tuple[int, ...] = SEEDS,
    max_epochs: int = MAX_EPOCHS,
    patience: int = PATIENCE,
    gpu_cache: GPUFoldCache | None = None,
) -> pl.DataFrame:
    """Compute strictly leak-free 4-block cross-fitted OOF G2 scores on C1_POS training rows.

    Returns DataFrame with columns `['sym_idx', 'day_id', 'g2_oof_rank']` covering every
    `c1_pos_loss_mask` row in `ds`.
    """
    oof_path = PRED_DIR / f"fold{ds.fold_year}_G2_oof_tr.parquet"
    if oof_path.exists():
        print(f"[CF G2] Reusing {oof_path.name}", flush=True)
        return pl.read_parquet(oof_path)

    blocks = build_temporal_crossfit_day_blocks(ds, n_blocks=CROSSFIT_BLOCKS, embargo_days=CROSSFIT_EMBARGO_DAYS)
    oof_raw = np.full(ds.n_rows, np.nan, dtype=np.float32)

    for blk in blocks:
        b_id = blk["block_id"]
        pred_days = blk["pred_day_indices"]
        if len(pred_days) == 0:
            continue

        blk_dir = CKPT_DIR / "G2_cf" / f"fold{ds.fold_year}" / f"block_{b_id}"
        blk_dir.mkdir(parents=True, exist_ok=True)
        blk_cache = blk_dir / "block_ens.npy"

        # Indices of all rows belonging to `pred_days`
        row_slices = [np.arange(int(ds.day_ptr[k]), int(ds.day_ptr[k + 1]), dtype=np.int64) for k in pred_days]
        pred_row_idx = np.concatenate(row_slices)
        pred_row_days = np.repeat(ds.day_ids[pred_days], [len(s) for s in row_slices])

        if blk_cache.exists():
            arr = np.load(blk_cache)
            if len(arr) == len(pred_row_idx):
                oof_raw[pred_row_idx] = arr
                print(f"[CF G2] Reusing fold={ds.fold_year} block={b_id}", flush=True)
                continue

        fit_idx, es_idx, es_info = compute_internal_es_split(ds, allowed_day_mask=blk["allowed_day_mask"])
        seed_preds = np.empty((len(seeds), len(pred_row_idx)), dtype=np.float32)

        for s_i, seed in enumerate(seeds):
            s_dir = blk_dir / f"seed_{s_i}"
            s_cache = s_dir / "pred.npy"
            if s_cache.exists():
                p = np.load(s_cache)
                if len(p) == len(pred_row_idx):
                    seed_preds[s_i] = p
                    continue
            model, _ = fit_model_seed(
                model_name="G2",
                ds=ds,
                fit_day_indices=fit_idx,
                es_day_indices=es_idx,
                seed=seed + (b_id + 1) * 100,
                device=device,
                ckpt_dir=s_dir,
                extra_log=dict(stage="crossfit_g2", group="G2_cf", block_id=b_id, seed_index=s_i),
                max_epochs=max_epochs,
                patience=patience,
                keep_best_weights=False,
                gpu_cache=gpu_cache,
            )
            p_full, _ = predict_days_flat(model, ds, pred_days, device=device, gpu_cache=gpu_cache)
            p_blk = p_full[pred_row_idx].astype(np.float32)
            np.save(s_cache, p_blk)
            seed_preds[s_i] = p_blk
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
            gc.collect()

        blk_ens = daily_rank_ensemble(seed_preds, pred_row_days)
        np.save(blk_cache, blk_ens)
        oof_raw[pred_row_idx] = blk_ens
        print(
            f"[CF G2] fold={ds.fold_year} block={b_id}/{CROSSFIT_BLOCKS} pred_days={len(pred_days)} "
            f"fit_days={len(fit_idx)} es_days={len(es_idx)}",
            flush=True,
        )

    # Extract strictly C1_POS training rows (`c1_pos_loss_mask`) and rank-normalize per day
    sup_idx = np.flatnonzero(ds.c1_pos_loss_mask)
    day_vec = np.repeat(ds.day_ids, np.diff(ds.day_ptr))
    sup_days = day_vec[sup_idx]
    sup_syms = ds.sym_idx[sup_idx]
    sup_pred = oof_raw[sup_idx]
    assert np.all(np.isfinite(sup_pred)), f"Missing OOF G2 predictions on {(~np.isfinite(sup_pred)).sum()} rows!"
    sup_rank = daily_centered_rank(sup_pred, sup_days)

    oof_df = pl.DataFrame(
        {
            "sym_idx": sup_syms.astype(np.int32),
            "day_id": sup_days.astype(np.int32),
            "g2_oof_rank": sup_rank.astype(np.float32),
        }
    )
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    oof_df.write_parquet(oof_path, compression="zstd")
    return oof_df


def fit_stack_lgbm(
    fold_year: int,
    xtr_l3: np.ndarray,
    xv_l3: np.ndarray,
    xtr_extra: np.ndarray,
    xv_extra: np.ndarray,
    extra_names: list[str],
    y_train: np.ndarray,
    y_valid: np.ndarray,
    raw_valid: np.ndarray,
    day_valid: np.ndarray,
    ex_mask_valid: np.ndarray,
    group: str = "STACK_G2_C1POS",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fit C1_POS's exact 4-point LightGBM grid on `[74 L3 (imputed), 15 POS (native), g2_score]`."""
    disk_check()
    xtr_b = xtr_l3.copy()
    xv_b = xv_l3.copy()
    impute(xtr_b, xv_b, np.empty((0, xtr_b.shape[1]), dtype=np.float32))

    xtr = np.hstack([xtr_b, xtr_extra.astype(np.float32, copy=False)])
    xv = np.hstack([xv_b, xv_extra.astype(np.float32, copy=False)])
    del xtr_b, xv_b
    gc.collect()

    feat_names = list(BASE_74) + list(extra_names)
    start_all = time.perf_counter()
    best: tuple[float, np.ndarray, dict[str, Any], int, dict[str, Any], float] | None = None
    trial_logs: list[dict[str, Any]] = []

    for params in GRID:
        t0 = time.perf_counter()
        base_log = dict(
            stage="crossfit_stack_lgbm",
            fold=fold_year,
            validation_year=fold_year - 1,
            group=group,
            target="hold_resid5",
            objective="regression",
            target_transform="rank",
            params=params,
            n_features=len(feat_names),
            train_rows=int(len(xtr)),
            valid_rows=int(len(xv)),
        )
        log_x_attempt({**base_log, "status": "started"})
        try:
            common = dict(
                **params,
                n_estimators=MAX_TREES,
                learning_rate=0.05,
                colsample_bytree=0.7,
                reg_lambda=10.0,
                verbosity=-1,
                n_jobs=LGBM_THREADS,
                random_state=SEED,
                device_type="cpu",
                deterministic=True,
                force_col_wise=True,
                objective="regression",
            )
            model = LGBMRegressor(**common)
            model.fit(
                xtr,
                y_train,
                eval_set=[(xv, y_valid)],
                eval_metric="l2",
                callbacks=[early_stopping(LGBM_PATIENCE, first_metric_only=True, verbose=False), log_evaluation(0)],
            )
            pv = model.predict(xv).astype(np.float32)
            best_iter = int(model.best_iteration_)

            d_all = daily_ic(day_valid, pv, raw_valid)
            d_ex = daily_ic(day_valid[ex_mask_valid], pv[ex_mask_valid], raw_valid[ex_mask_valid])
            val_all = float(d_all["ic"].mean()) if len(d_all) else float("nan")
            val_ex = float(d_ex["ic"].mean()) if len(d_ex) else float("nan")
            score = val_all if np.isfinite(val_all) else -1.0
            secs = time.perf_counter() - t0

            gains = model.booster_.feature_importance(importance_type="gain", iteration=best_iter).astype(np.float64)
            total_gain = float(gains.sum())
            g2_gain_share = float(gains[-1] / max(total_gain, 1e-12))

            trial_logs.append(
                dict(
                    params=params,
                    validation_rankic_all=val_all,
                    validation_rankic_ex=val_ex,
                    best_iteration=best_iter,
                    g2_gain_share=g2_gain_share,
                    seconds=secs,
                )
            )
            log_x_attempt(
                {
                    **base_log,
                    "status": "completed",
                    "validation_rankic": val_all,
                    "validation_rankic_ex": val_ex,
                    "best_iteration": best_iter,
                    "g2_gain_share": g2_gain_share,
                    "seconds": secs,
                }
            )
            if best is None or score > best[0]:
                best = (score, pv, params, best_iter, dict(val_all=val_all, val_ex=val_ex), g2_gain_share)
            del model
            gc.collect()
        except Exception:
            log_x_attempt({**base_log, "status": "failed", "seconds": time.perf_counter() - t0, "error": traceback.format_exc()})
            raise

    assert best is not None
    _, best_pred, best_params, best_iter, best_ics, best_g2_gain = best
    meta = dict(
        stage="crossfit_stack_lgbm",
        fold=fold_year,
        validation_year=fold_year - 1,
        group=group,
        n_features=len(feat_names),
        selected_params=best_params,
        best_iteration=best_iter,
        validation_rankic_all=best_ics["val_all"],
        validation_rankic_ex=best_ics["val_ex"],
        g2_gain_share=best_g2_gain,
        train_rows=int(len(xtr)),
        valid_rows=int(len(xv)),
        seconds=time.perf_counter() - start_all,
        trials=trial_logs,
    )
    log_x_attempt({**meta, "status": "selected"})
    print(
        f"[STACK G2+C1_POS] fold={fold_year} IC_all={best_ics['val_all']:.5f} IC_ex={best_ics['val_ex']:.5f} "
        f"g2_gain={best_g2_gain*100:.2f}% trees={best_iter} RSS={tree_rss_gib():.2f}G",
        flush=True,
    )
    del xtr, xv
    gc.collect()
    return best_pred, meta


def run_crossfit_stack_fold(
    fold_year: int,
    ds: DayCrossSectionDataset,
    dense_panel: DensePanel,
    pos_dense: dict[str, np.ndarray],
    device: torch.device,
    seeds: tuple[int, ...] = SEEDS,
    max_epochs: int = MAX_EPOCHS,
    patience: int = PATIENCE,
    gpu_cache: GPUFoldCache | None = None,
) -> dict[str, Any]:
    """Run 4-block cross-fitted stack(G2, C1_POS) for one fold and save predictions."""
    pred_file = PRED_DIR / f"fold{fold_year}_STACK_G2_C1POS.parquet"
    meta_file = PRED_DIR / f"fold{fold_year}_STACK_G2_C1POS.json"
    if pred_file.exists() and meta_file.exists():
        print(f"[STACK] Reusing {pred_file.name}", flush=True)
        return json.loads(meta_file.read_text(encoding="utf-8"))

    if tree_rss_gib() > MAX_RSS_GIB:
        raise MemoryError(f"RSS {tree_rss_gib():.2f} GiB exceeded {MAX_RSS_GIB} GiB")

    oof_df = compute_g2_oof_for_fold(
        ds, device=device, seeds=seeds, max_epochs=max_epochs, patience=patience, gpu_cache=gpu_cache
    )
    g2_va_df = pl.read_parquet(PRED_DIR / f"fold{fold_year}_G2_val.parquet")

    # Build exact C1_POS split & align OOF G2 strictly by (sym_idx, day_id)
    split = build_fold_split(fold_year, dense_panel)
    assert g2_va_df["symbol"].equals(split.va_keys["symbol"]) and g2_va_df["date"].equals(split.va_keys["date"])

    tr_keys_df = pl.DataFrame(
        {
            "sym_idx": split.tr_sym_idx.astype(np.int32),
            "day_id": split.tr_day_id.astype(np.int32),
        }
    )
    joined = tr_keys_df.join(oof_df, on=["sym_idx", "day_id"], how="left")
    g2_tr_rank = joined["g2_oof_rank"].to_numpy().astype(np.float32)
    if not np.all(np.isfinite(g2_tr_rank)):
        n_miss = int((~np.isfinite(g2_tr_rank)).sum())
        raise RuntimeError(f"Key mismatch joining G2 OOF to C1_POS train rows: {n_miss} missing!")

    g2_va_rank = daily_centered_rank(g2_va_df["prediction"].to_numpy(), split.va_day_id)

    xtr_l3, xv_l3 = _extract_c0_l3_matrices(fold_year, split.tr_row_pos, split.va_row_pos, split.n_total_rows)
    pos_names = pos_feature_names()
    xtr_pos = np.column_stack([pos_dense[k][split.tr_sym_idx, split.tr_day_id] for k in pos_names]).astype(np.float32)
    xv_pos = np.column_stack([pos_dense[k][split.va_sym_idx, split.va_day_id] for k in pos_names]).astype(np.float32)

    xtr_extra = np.column_stack([xtr_pos, g2_tr_rank]).astype(np.float32)
    xv_extra = np.column_stack([xv_pos, g2_va_rank]).astype(np.float32)
    extra_names = pos_names + ["g2_oof_rank"]

    preds, meta = fit_stack_lgbm(
        fold_year=fold_year,
        xtr_l3=xtr_l3,
        xv_l3=xv_l3,
        xtr_extra=xtr_extra,
        xv_extra=xv_extra,
        extra_names=extra_names,
        y_train=split.tr_rank_y,
        y_valid=split.va_rank_y,
        raw_valid=split.va_raw_y.astype(np.float64),
        day_valid=split.va_day_id,
        ex_mask_valid=split.va_ex_mask,
    )
    split.va_keys.with_columns(pl.Series("prediction", preds, dtype=pl.Float32)).write_parquet(
        pred_file, compression="zstd"
    )
    meta_file.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    del split, xtr_l3, xv_l3, xtr_pos, xv_pos, xtr_extra, xv_extra, preds
    gc.collect()
    return meta


def compute_causal_market_down_days(
    window: int = 60,
    min_periods: int = 30,
    z_thresh: float = -1.0,
) -> pl.DataFrame:
    """Identify market-down days strictly causally on data <= 2024-12-31.

    On day t, EW market return `ew_ret_t = mean(ret1)` over contemporaneous quality stocks
    (`bars >= 200 & amount > 0`). Trailing mean and std are computed strictly on `[t - window, t - 1]`
    (excluding day t!). `is_down_day(t)` iff `ew_ret_t < trailing_mean - 1.0 * trailing_std`.
    """
    df = (
        public_scan(PANEL_PATH)
        .filter(pl.col("date") <= pl.lit(MAX_ALLOWED_DATE))
        .filter((pl.col("bars") >= 200) & (pl.col("amount") > 0) & pl.col("ret1").is_finite())
        .group_by(["day_id", "date"])
        .agg(pl.col("ret1").mean().alias("ew_ret"), pl.len().alias("n_stocks"))
        .sort("day_id")
        .collect(engine="streaming")
    )
    assert_date_boundary(df["date"].max(), MAX_ALLOWED_DATE)

    ew = df["ew_ret"].to_numpy().astype(np.float64)
    n = len(ew)
    trail_mu = np.full(n, np.nan, dtype=np.float64)
    trail_sd = np.full(n, np.nan, dtype=np.float64)
    for t in range(min_periods, n):
        s0 = max(0, t - window)
        hist = ew[s0:t]  # Strictly < t!
        trail_mu[t] = float(hist.mean())
        trail_sd[t] = float(hist.std(ddof=1))

    z_ew = (ew - trail_mu) / np.where(trail_sd > 1e-12, trail_sd, np.nan)
    is_down = np.isfinite(z_ew) & (z_ew < z_thresh)
    return df.with_columns(
        pl.Series("trail_mu", trail_mu, dtype=pl.Float64),
        pl.Series("trail_sd", trail_sd, dtype=pl.Float64),
        pl.Series("ew_z", z_ew, dtype=pl.Float64),
        pl.Series("is_down_day", is_down, dtype=pl.Boolean),
    )


def count_validation_panel_uses() -> dict[str, Any]:
    """Audit cumulative prior validation-panel fits in attempts.jsonl (Opus F13)."""
    if not ATTEMPTS_PATH.exists():
        return dict(total_records=0, pre_test_completed_or_selected=0, by_trial_family={})
    total = 0
    val_fits = 0
    by_fam: dict[str, int] = {}
    for line in ATTEMPTS_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        total += 1
        try:
            d = json.loads(line)
        except Exception:
            continue
        if d.get("test_access") is False and d.get("status") in ("completed", "selected"):
            val_fits += 1
            fam = str(d.get("trial_family", "unknown"))
            by_fam[fam] = by_fam.get(fam, 0) + 1
    return dict(total_records=total, pre_test_completed_or_selected=val_fits, by_trial_family=by_fam)


def evaluate_all_results(
    seeds_used: tuple[int, ...] = SEEDS,
    include_stack: bool = True,
) -> dict[str, Any]:
    """Evaluate pooled 3-fold (672-day) results for G0, G1, G1b, G2, C1_POS, STACK_G2_C1POS, blends."""
    daily_ics: dict[tuple[str, str], pl.DataFrame] = {}
    by_fold_ic: dict[tuple[str, str, int], dict[str, Any]] = {}
    seed_dispersion: dict[tuple[str, str], dict[str, Any]] = {}

    # 1. Load neural models G0, G1, G1b, G2
    for m_name in MODELS:
        for measure in MEASURES:
            parts: list[pl.DataFrame] = []
            seed_parts: list[list[pl.DataFrame]] = [[] for _ in range(len(seeds_used))]
            for f in FOLDS:
                ref = pl.read_parquet(E0_PRED_DIR / f"fold{f}_valid_ref.parquet")
                pred = pl.read_parquet(PRED_DIR / f"fold{f}_{m_name}_val.parquet")
                assert ref["symbol"].equals(pred["symbol"]) and ref["date"].equals(pred["date"])
                seed_cols = [f"seed_{i}" for i in range(len(seeds_used))]
                z = ref.with_columns(pred.select(seed_cols + ["prediction"]))
                if measure == "ex_open_limit":
                    z = z.filter(pl.col("ex_open_limit"))
                days = z["day_id"].to_numpy()
                truth = z["truth"].to_numpy()
                di = daily_ic(days, z["prediction"].to_numpy(), truth)
                dmap = z.select("day_id", "date").unique()
                di = di.join(dmap, left_on="day", right_on="day_id", how="left").with_columns(
                    pl.lit(f).alias("fold"), pl.lit(f - 1).alias("val_year")
                ).sort("day")
                parts.append(di)
                by_fold_ic[(m_name, measure, f)] = hac_stats(di["ic"].to_numpy(), lags=DEFAULT_LAGS)
                for s_i in range(len(seeds_used)):
                    sdi = daily_ic(days, z[f"seed_{s_i}"].to_numpy(), truth)
                    seed_parts[s_i].append(sdi)

            pooled = pl.concat(parts, how="vertical").sort("day")
            assert pooled["day"].n_unique() == len(pooled) == 672
            daily_ics[(m_name, measure)] = pooled
            s_means = [float(pl.concat(sp, how="vertical")["ic"].mean()) for sp in seed_parts]
            seed_dispersion[(m_name, measure)] = dict(
                seed_means=s_means,
                min=float(np.min(s_means)),
                median=float(np.median(s_means)),
                max=float(np.max(s_means)),
                std=float(np.std(s_means, ddof=1)) if len(s_means) > 1 else 0.0,
            )

    # 2. Load C1_POS baseline & optional STACK_G2_C1POS + descriptive rank blends
    extra_models: list[tuple[str, Path, str]] = [
        ("C1_POS", IMG_PRED_DIR, "POS"),
        ("C0", E0_PRED_DIR, "C0"),
    ]
    if include_stack and all((PRED_DIR / f"fold{f}_STACK_G2_C1POS.parquet").exists() for f in FOLDS):
        extra_models.append(("STACK_G2_C1POS", PRED_DIR, "STACK_G2_C1POS"))

    for grp, src_dir, suffix in extra_models:
        for measure in MEASURES:
            parts = []
            for f in FOLDS:
                ref = pl.read_parquet(E0_PRED_DIR / f"fold{f}_valid_ref.parquet")
                pred = pl.read_parquet(src_dir / f"fold{f}_{suffix}.parquet")
                assert ref["symbol"].equals(pred["symbol"]) and ref["date"].equals(pred["date"])
                z = ref.with_columns(pred["prediction"])
                if measure == "ex_open_limit":
                    z = z.filter(pl.col("ex_open_limit"))
                di = daily_ic(z["day_id"].to_numpy(), z["prediction"].to_numpy(), z["truth"].to_numpy())
                dmap = z.select("day_id", "date").unique()
                di = di.join(dmap, left_on="day", right_on="day_id", how="left").with_columns(
                    pl.lit(f).alias("fold"), pl.lit(f - 1).alias("val_year")
                ).sort("day")
                parts.append(di)
                by_fold_ic[(grp, measure, f)] = hac_stats(di["ic"].to_numpy(), lags=DEFAULT_LAGS)
            pooled = pl.concat(parts, how="vertical").sort("day")
            assert pooled["day"].n_unique() == len(pooled) == 672
            daily_ics[(grp, measure)] = pooled

    # Descriptive fixed-weight rank blends (w=0.25, w=0.50) of G2 + C1_POS
    for w_nn, bname in ((0.25, "BLEND25_G2_C1POS"), (0.50, "BLEND50_G2_C1POS")):
        for measure in MEASURES:
            parts = []
            for f in FOLDS:
                ref = pl.read_parquet(E0_PRED_DIR / f"fold{f}_valid_ref.parquet")
                c1p = pl.read_parquet(IMG_PRED_DIR / f"fold{f}_POS.parquet")
                g2p = pl.read_parquet(PRED_DIR / f"fold{f}_G2_val.parquet")
                z = ref.with_columns(
                    c1p["prediction"].alias("c1_pred"),
                    g2p["prediction"].alias("g2_pred"),
                )
                if measure == "ex_open_limit":
                    z = z.filter(pl.col("ex_open_limit"))
                days = z["day_id"].to_numpy()
                bpred = compute_rank_blend(z["c1_pred"].to_numpy(), z["g2_pred"].to_numpy(), days, w_nn=w_nn)
                di = daily_ic(days, bpred, z["truth"].to_numpy())
                dmap = z.select("day_id", "date").unique()
                di = di.join(dmap, left_on="day", right_on="day_id", how="left").with_columns(
                    pl.lit(f).alias("fold"), pl.lit(f - 1).alias("val_year")
                ).sort("day")
                parts.append(di)
                by_fold_ic[(bname, measure, f)] = hac_stats(di["ic"].to_numpy(), lags=DEFAULT_LAGS)
            pooled = pl.concat(parts, how="vertical").sort("day")
            assert pooled["day"].n_unique() == len(pooled) == 672
            daily_ics[(bname, measure)] = pooled

    # 3. Group summary table
    all_groups = list(MODELS) + [g for g, _, _ in extra_models] + ["BLEND25_G2_C1POS", "BLEND50_G2_C1POS"]
    group_stats: dict[str, Any] = {}
    for grp in all_groups:
        group_stats[grp] = {}
        for measure in MEASURES:
            st = hac_stats(daily_ics[(grp, measure)]["ic"].to_numpy(), lags=DEFAULT_LAGS)
            entry: dict[str, Any] = {
                **st,
                "by_fold": {str(f): by_fold_ic[(grp, measure, f)] for f in FOLDS},
            }
            if (grp, measure) in seed_dispersion:
                entry["seed_dispersion"] = seed_dispersion[(grp, measure)]
            group_stats[grp][measure] = entry

    def _compare(a: str, b: str, label: str, measure: str) -> dict[str, Any]:
        cmp = paired_comparison(
            daily_ics[(a, measure)],
            daily_ics[(b, measure)],
            key_col="day",
            lags=DEFAULT_LAGS,
            eq_bound=DEFAULT_EQ_BOUND,
        )
        bf = {}
        for f in FOLDS:
            da = daily_ics[(a, measure)].filter(pl.col("fold") == f)
            db = daily_ics[(b, measure)].filter(pl.col("fold") == f)
            bf[str(f)] = paired_comparison(da, db, key_col="day", lags=DEFAULT_LAGS, eq_bound=DEFAULT_EQ_BOUND)
        return dict(comparison=label, a=a, b=b, measure=measure, **cmp, by_fold=bf)

    # 4. Primary test (1 test inside combined L7 Holm family m=3): G2 - G1 on ex_open_limit
    primary = _compare("G2", "G1", "G2 - G1", "ex_open_limit")
    p_raw = primary["p_two_sided"]
    p_bonf_m3 = min(1.0, L7_COMBINED_HOLM_M * p_raw) if np.isfinite(p_raw) else float("nan")
    primary["combined_l7_m"] = L7_COMBINED_HOLM_M
    primary["conservative_holm_m3_p"] = p_bonf_m3
    primary["tost_conclusion_raw"] = tost_conclusion(
        primary["delta"], p_raw, primary["tost_p"], alpha=0.05, eq_bound=DEFAULT_EQ_BOUND
    )
    primary["tost_conclusion_m3"] = tost_conclusion(
        primary["delta"], p_bonf_m3, primary["tost_p"], alpha=0.05, eq_bound=DEFAULT_EQ_BOUND
    )

    # 5. Secondary comparisons
    sec_specs: list[tuple[str, str, str, tuple[str, ...]]] = [
        ("G2", "G1", "G2 - G1", ("all",)),
        ("G2", "G1b", "G2 - G1b", MEASURES),
        ("G1", "G0", "G1 - G0", MEASURES),
        ("G1b", "G1", "G1b - G1", MEASURES),
        ("G2", "G0", "G2 - G0", MEASURES),
        ("G2", "C1_POS", "G2 - C1_POS", MEASURES),
    ]
    if ("STACK_G2_C1POS", "ex_open_limit") in daily_ics:
        sec_specs.append(("STACK_G2_C1POS", "C1_POS", "stack(G2, C1_POS) - C1_POS", MEASURES))
    sec_specs.append(("BLEND25_G2_C1POS", "C1_POS", "rank_blend25(G2, C1_POS) - C1_POS", MEASURES))
    sec_specs.append(("BLEND50_G2_C1POS", "C1_POS", "rank_blend50(G2, C1_POS) - C1_POS", MEASURES))

    secondary_comparisons: list[dict[str, Any]] = []
    for a, b, label, ms in sec_specs:
        for m in ms:
            r = _compare(a, b, label, m)
            r["tost_conclusion_unadj"] = tost_conclusion(
                r["delta"], r["p_two_sided"], r["tost_p"], alpha=0.05, eq_bound=DEFAULT_EQ_BOUND
            )
            secondary_comparisons.append(r)

    # 6. Descriptive market-down day delta IC (day-t EW return < causal trailing mean - 1*sigma)
    mkt_down_60 = compute_causal_market_down_days(window=60, min_periods=30, z_thresh=-1.0)
    mkt_down_252 = compute_causal_market_down_days(window=252, min_periods=60, z_thresh=-1.0)
    market_down_diag: dict[str, Any] = {}
    down_pairs = [("G2", "G1"), ("G2", "G1b"), ("G1", "G0")]
    if ("STACK_G2_C1POS", "ex_open_limit") in daily_ics:
        down_pairs.append(("STACK_G2_C1POS", "C1_POS"))

    for win_tag, mdf in (("trail60", mkt_down_60), ("trail252", mkt_down_252)):
        down_days_set = set(mdf.filter(pl.col("is_down_day"))["day_id"].to_list())
        win_res: dict[str, Any] = {}
        for measure in MEASURES:
            ref_days = daily_ics[("G2", measure)]["day"].to_list()
            n_down_val = sum(1 for d in ref_days if d in down_days_set)
            n_non_val = len(ref_days) - n_down_val
            pair_res: dict[str, Any] = {}
            for a, b in down_pairs:
                da = daily_ics[(a, measure)]
                db = daily_ics[(b, measure)]
                da_dn = da.filter(pl.col("day").is_in(list(down_days_set)))
                db_dn = db.filter(pl.col("day").is_in(list(down_days_set)))
                da_up = da.filter(~pl.col("day").is_in(list(down_days_set)))
                db_up = db.filter(~pl.col("day").is_in(list(down_days_set)))
                pair_res[f"{a} - {b}"] = dict(
                    down_days=paired_comparison(da_dn, db_dn, key_col="day", lags=DEFAULT_LAGS, eq_bound=DEFAULT_EQ_BOUND),
                    other_days=paired_comparison(da_up, db_up, key_col="day", lags=DEFAULT_LAGS, eq_bound=DEFAULT_EQ_BOUND),
                )
            sa_dn = {}
            for grp in [g for g in ("G0", "G1", "G1b", "G2", "C1_POS", "STACK_G2_C1POS") if (grp, measure) in daily_ics]:
                d_dn = daily_ics[(grp, measure)].filter(pl.col("day").is_in(list(down_days_set)))
                sa_dn[grp] = hac_stats(d_dn["ic"].to_numpy(), lags=DEFAULT_LAGS)
            win_res[measure] = dict(
                n_down_days=n_down_val,
                n_other_days=n_non_val,
                standalone_down=sa_dn,
                comparisons=pair_res,
            )
        market_down_diag[win_tag] = win_res

    # Save pooled daily IC parquet for auditability
    ic_frames = [
        df_ic.with_columns(pl.lit(g).alias("group"), pl.lit(m).alias("measure"))
        for (g, m), df_ic in daily_ics.items()
    ]
    pl.concat(ic_frames, how="vertical").write_parquet(RESULTS_DIR / "pooled_daily_ic.parquet", compression="zstd")

    summary = dict(
        stage="L7 Module X (G0 / G1 / G1b / G2 + Cross-Fitted Stack)",
        folds=list(FOLDS),
        validation_years=[f - 1 for f in FOLDS],
        seeds_used=list(seeds_used),
        hac_lags=DEFAULT_LAGS,
        eq_bound=DEFAULT_EQ_BOUND,
        combined_l7_holm_m=L7_COMBINED_HOLM_M,
        group_stats=group_stats,
        primary=primary,
        secondary_comparisons=secondary_comparisons,
        market_down_diagnostics=market_down_diag,
        validation_panel_audit=count_validation_panel_uses(),
    )
    (RESULTS_DIR / "module_x_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
