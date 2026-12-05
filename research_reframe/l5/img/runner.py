"""Stage B & evaluation runner for L5-IMG (Pre-Registration v1.1).

Subcommands (`--stage`):
- `negctrl`:     I20 within-day shuffled labels on Fold 2025 (5 seeds -> blend vs C0, |Δ|<2SE)
- `primary`:     Formal I5, I20, and I20-1D (5 seeds x 3 folds) + Positive control + Family B1 + I60 gate
- `crossfit`:    4-block temporal cross-fitting (12d embargo) + LightGBM stacking for I5 & I20 (Family B2)
- `i60`:         Conditional I60 (5 seeds x 3 folds + rank blend + 4-block crossfit) if I60 gate passes
- `descriptive`: Standalone IC, per-seed dispersion, corr(C0, POS, ret5, ret20), I20-1D diff, stratified IC
"""
from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import datetime as dt
import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
from scipy.stats import rankdata

from ...l4.access import public_scan
from ...ranking_v2 import SEED, daily_ic
from ..e0.stats import (
    DEFAULT_EQ_BOUND,
    DEFAULT_LAGS,
    hac_stats,
    holm_adjust,
    paired_comparison,
    shuffle_labels_within_day,
    tost_conclusion,
)
from .config import (
    CKPT_DIR,
    FOLDS,
    MAX_ALLOWED_DATE,
    MEASURES,
    PANEL_PATH,
    PRED_DIR,
    RESULTS_DIR,
    SEEDS,
    WINDOW_SPECS,
)
from .data import (
    DensePanel,
    E0_PRED_DIR,
    FoldSplit,
    build_crossfit_blocks,
    build_fold_split,
    load_dense_panel,
    split_cnn_train_es,
)
from .renderer import GPUPanelRenderer
from .reporting import write_report
from .stage_a_pos import _extract_c0_l3_matrices, fit_c0_plus_extra_lgbm
from .train_engine import fit_cnn_resumable, predict_probs

BLEND_W_CNN = 0.25
BLEND_W_C0 = 0.75
CROSSFIT_BLOCKS = 4
CROSSFIT_EMBARGO = 12


def daily_percentile_rank(values: np.ndarray, days: np.ndarray) -> np.ndarray:
    """Compute cross-sectional percentile rank in (0, 1) within each trading day; NaNs stay NaN."""
    out = np.full(len(values), np.nan, dtype=np.float64)
    vals = np.asarray(values, dtype=np.float64)
    for d in np.unique(days):
        idx = np.flatnonzero(days == d)
        v = vals[idx]
        ok = np.isfinite(v)
        n_ok = int(ok.sum())
        if n_ok > 1:
            out[idx[ok]] = (rankdata(v[ok], method="average") - 0.5) / float(n_ok)
        elif n_ok == 1:
            out[idx[ok]] = 0.5
    return out


def compute_rank_blend(c0_pred: np.ndarray, cnn_pred: np.ndarray, days: np.ndarray, w_cnn: float = BLEND_W_CNN) -> np.ndarray:
    """Fixed-weight daily rank blend `(1 - w)*rank(C0) + w*rank(CNN)`, falling back to `rank(C0)` on CNN NaNs."""
    r_c0 = daily_percentile_rank(c0_pred, days)
    r_cnn = daily_percentile_rank(cnn_pred, days)
    r_cnn_filled = np.where(np.isfinite(r_cnn), r_cnn, r_c0)
    return ((1.0 - w_cnn) * r_c0 + w_cnn * r_cnn_filled).astype(np.float32)


def _daily_spearman(days: np.ndarray, a: np.ndarray, b: np.ndarray) -> pl.DataFrame:
    """Daily cross-sectional Spearman correlation between `a` and `b` over jointly finite rows."""
    rows = []
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    for d in np.unique(days):
        idx = np.flatnonzero(days == d)
        ok = np.isfinite(a64[idx]) & np.isfinite(b64[idx])
        if int(ok.sum()) <= 20:
            continue
        x = rankdata(a64[idx[ok]])
        y = rankdata(b64[idx[ok]])
        xm = x - x.mean()
        ym = y - y.mean()
        den = float(np.sqrt((xm @ xm) * (ym @ ym)))
        if den > 0.0:
            rows.append(dict(day=int(d), n=int(ok.sum()), rho=float((xm @ ym) / den)))
    return pl.DataFrame(rows).sort("day") if rows else pl.DataFrame(schema={"day": pl.Int64, "n": pl.Int64, "rho": pl.Float64})


def _load_c0_pooled_daily_ic(folds: tuple[int, ...] = FOLDS) -> dict[str, pl.DataFrame]:
    out: dict[str, pl.DataFrame] = {}
    for measure in MEASURES:
        parts = []
        for f in folds:
            ref = pl.read_parquet(E0_PRED_DIR / f"fold{f}_valid_ref.parquet")
            c0 = pl.read_parquet(E0_PRED_DIR / f"fold{f}_C0.parquet")
            assert ref["symbol"].equals(c0["symbol"]) and ref["date"].equals(c0["date"])
            z = ref.with_columns(c0["prediction"])
            if measure == "ex_open_limit":
                z = z.filter(pl.col("ex_open_limit"))
            di = daily_ic(z["day_id"].to_numpy(), z["prediction"].to_numpy(), z["truth"].to_numpy())
            di = di.with_columns(pl.lit(f).alias("fold")).sort("day")
            parts.append(di)
        out[measure] = pl.concat(parts, how="vertical").sort("day")
    return out


def train_and_predict_model_fold(
    panel: DensePanel,
    split: FoldSplit,
    w_name: str,
    mode: str = "2d",
    tag: str | None = None,
    shuffle_train_labels: bool = False,
    seeds: tuple[int, ...] = SEEDS,
    keep_best_weights: bool = False,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Train 5 seeds for `(w_name, mode)` on one fold and return validation predictions."""
    model_tag = tag or (f"{w_name}" if mode == "2d" else f"{w_name}_1D")
    pred_path = PRED_DIR / f"fold{split.fold_year}_{model_tag}_val.parquet"
    meta_path = PRED_DIR / f"fold{split.fold_year}_{model_tag}_val.json"
    if pred_path.exists() and meta_path.exists():
        print(f"[SKIP] {pred_path.name} already complete", flush=True)
        return pl.read_parquet(pred_path), json.loads(meta_path.read_text(encoding="utf-8"))

    spec = WINDOW_SPECS[w_name]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    renderer = GPUPanelRenderer(panel, spec, device=device)

    tr_wval = panel.valid_window_mask(split.tr_sym_idx, split.tr_day_id, spec.window, spec.min_valid_days)
    tr_all_wval = panel.valid_window_mask(split.tr_all_sym_idx, split.tr_all_day_id, spec.window, spec.min_valid_days)
    va_wval = panel.valid_window_mask(split.va_sym_idx, split.va_day_id, spec.window, spec.min_valid_days)

    fit_idx, es_idx, es_info = split_cnn_train_es(
        split.tr_day_id,
        split.tr_label_end,
        tr_wval,
        split.tr_all_day_id,
        tr_all_wval,
    )

    fit_sym = split.tr_sym_idx[fit_idx]
    fit_day = split.tr_day_id[fit_idx]
    fit_y = split.tr_bin_y[fit_idx].copy()
    es_sym = split.tr_all_sym_idx[es_idx]
    es_day = split.tr_all_day_id[es_idx]
    es_y = split.tr_all_bin_y[es_idx].copy()

    if shuffle_train_labels:
        # Shuffle labels strictly within each trading day (both fit and ES so ES cannot leak real labels!)
        shuf_seed = SEED + split.fold_year * 100 + 777
        fit_y = shuffle_labels_within_day(fit_day, fit_y, seed=shuf_seed)
        es_y = shuffle_labels_within_day(es_day, es_y, seed=shuf_seed + 1)

    seed_preds = np.empty((len(seeds), len(split.va_sym_idx)), dtype=np.float32)
    seed_metas: list[dict[str, Any]] = []

    for s_i, seed in enumerate(seeds):
        run_id = f"{model_tag}_fold{split.fold_year}_s{s_i}"
        ckpt_dir = CKPT_DIR / model_tag / f"fold{split.fold_year}" / f"seed_{s_i}"
        model, s_meta = fit_cnn_resumable(
            run_id=run_id,
            spec=spec,
            renderer=renderer,
            fit_sym=fit_sym,
            fit_day=fit_day,
            fit_y=fit_y,
            es_sym=es_sym,
            es_day=es_day,
            es_y=es_y,
            seed=seed,
            ckpt_dir=ckpt_dir,
            mode=mode,
            extra_log=dict(
                stage="negctrl" if shuffle_train_labels else "stage_b_primary",
                model_tag=model_tag,
                fold=split.fold_year,
                validation_year=split.val_year,
                seed_index=s_i,
                shuffled=shuffle_train_labels,
            ),
            keep_best_weights=keep_best_weights,
        )
        probs, inf_sec = predict_probs(model, renderer, split.va_sym_idx, split.va_day_id, va_wval, mode=mode)
        seed_preds[s_i] = probs

        # Quick diagnostic IC for this seed
        ok = np.isfinite(probs)
        d_ic = daily_ic(split.va_day_id[ok], probs[ok], split.va_raw_y[ok])
        s_ic = float(d_ic["ic"].mean()) if len(d_ic) else float("nan")
        s_meta["val_infer_sec"] = inf_sec
        s_meta["seed_val_ic_all"] = s_ic
        seed_metas.append(s_meta)
        print(
            f"[{model_tag}] fold={split.fold_year} seed={s_i} best_ep={s_meta['best_epoch']} "
            f"ep_run={s_meta['epochs_run']} es_loss={s_meta['best_es_loss']:.5f} "
            f"val_IC_all={s_ic:+.5f} ({s_meta['total_seconds']:.1f}s + inf {inf_sec:.1f}s)",
            flush=True,
        )
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    ens_pred = np.nanmean(seed_preds, axis=0).astype(np.float32)
    # Where all seeds are NaN (invalid window), ensure NaN
    ens_pred[~va_wval] = np.nan

    cols = [pl.Series(f"seed_{i}", seed_preds[i], dtype=pl.Float32) for i in range(len(seeds))]
    cols.append(pl.Series("prediction", ens_pred, dtype=pl.Float32))
    out_df = split.va_keys.with_columns(cols)
    out_df.write_parquet(pred_path, compression="zstd")

    ok = np.isfinite(ens_pred)
    ens_ic_all = float(daily_ic(split.va_day_id[ok], ens_pred[ok], split.va_raw_y[ok])["ic"].mean())
    ok_ex = ok & split.va_ex_mask
    ens_ic_ex = float(daily_ic(split.va_day_id[ok_ex], ens_pred[ok_ex], split.va_raw_y[ok_ex])["ic"].mean())
    meta = dict(
        model_tag=model_tag,
        window=w_name,
        mode=mode,
        fold=split.fold_year,
        validation_year=split.val_year,
        shuffled=shuffle_train_labels,
        val_valid_frac=float(va_wval.mean()),
        ensemble_val_ic_all=ens_ic_all,
        ensemble_val_ic_ex=ens_ic_ex,
        es_split_info=es_info,
        seeds=seed_metas,
    )
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"==> [{model_tag}] fold={split.fold_year} ENSEMBLE (5 seeds): "
        f"val_IC_all={ens_ic_all:+.5f} val_IC_ex={ens_ic_ex:+.5f} valid={va_wval.mean()*100:.2f}%",
        flush=True,
    )
    del renderer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    return out_df, meta


def evaluate_rank_blend_pooled(
    model_tag: str,
    folds: tuple[int, ...] = FOLDS,
    w_cnn: float = BLEND_W_CNN,
) -> tuple[dict[str, dict[str, Any]], dict[str, pl.DataFrame]]:
    """Evaluate `0.75*rank(C0) + 0.25*rank(model)` vs C0 across `folds` on both measures."""
    c0_ics = _load_c0_pooled_daily_ic(folds)
    res: dict[str, dict[str, Any]] = {}
    blend_ics: dict[str, pl.DataFrame] = {}

    for measure in MEASURES:
        parts = []
        for f in folds:
            ref = pl.read_parquet(E0_PRED_DIR / f"fold{f}_valid_ref.parquet")
            c0 = pl.read_parquet(E0_PRED_DIR / f"fold{f}_C0.parquet")
            cnn = pl.read_parquet(PRED_DIR / f"fold{f}_{model_tag}_val.parquet")
            assert ref["symbol"].equals(cnn["symbol"]) and ref["date"].equals(cnn["date"])
            z = ref.with_columns(
                c0["prediction"].alias("c0_pred"),
                cnn["prediction"].alias("cnn_pred"),
            )
            if measure == "ex_open_limit":
                z = z.filter(pl.col("ex_open_limit"))
            days = z["day_id"].to_numpy()
            blend = compute_rank_blend(z["c0_pred"].to_numpy(), z["cnn_pred"].to_numpy(), days, w_cnn=w_cnn)
            di = daily_ic(days, blend, z["truth"].to_numpy()).with_columns(pl.lit(f).alias("fold")).sort("day")
            parts.append(di)
        pooled_b = pl.concat(parts, how="vertical").sort("day")
        blend_ics[measure] = pooled_b

        cmp = paired_comparison(pooled_b, c0_ics[measure], key_col="day", lags=DEFAULT_LAGS, eq_bound=DEFAULT_EQ_BOUND)
        c0_st = hac_stats(c0_ics[measure]["ic"].to_numpy(), lags=DEFAULT_LAGS)
        b_st = hac_stats(pooled_b["ic"].to_numpy(), lags=DEFAULT_LAGS)
        by_fold = {}
        for f in folds:
            by_fold[str(f)] = paired_comparison(
                pooled_b.filter(pl.col("fold") == f),
                c0_ics[measure].filter(pl.col("fold") == f),
                key_col="day",
                lags=DEFAULT_LAGS,
                eq_bound=DEFAULT_EQ_BOUND,
            )
        res[measure] = dict(
            model=model_tag,
            measure=measure,
            c0_ic=c0_st["mean"],
            blend_ic=b_st["mean"],
            **cmp,
            by_fold=by_fold,
        )
    return res, blend_ics


def evaluate_standalone_pooled(
    model_tag: str,
    folds: tuple[int, ...] = FOLDS,
) -> dict[str, dict[str, Any]]:
    """Compute standalone pooled daily IC & per-seed dispersion for `model_tag`."""
    out: dict[str, dict[str, Any]] = {}
    for measure in MEASURES:
        parts = []
        seed_parts: list[list[pl.DataFrame]] = [[] for _ in range(len(SEEDS))]
        valid_counts = 0
        total_counts = 0
        for f in folds:
            ref = pl.read_parquet(E0_PRED_DIR / f"fold{f}_valid_ref.parquet")
            cnn = pl.read_parquet(PRED_DIR / f"fold{f}_{model_tag}_val.parquet")
            z = ref.with_columns(cnn.select([f"seed_{i}" for i in range(len(SEEDS))] + ["prediction"]))
            if measure == "ex_open_limit":
                z = z.filter(pl.col("ex_open_limit"))
            total_counts += len(z)
            pred = z["prediction"].to_numpy()
            ok = np.isfinite(pred)
            valid_counts += int(ok.sum())
            days = z["day_id"].to_numpy()
            truth = z["truth"].to_numpy()
            di = daily_ic(days[ok], pred[ok], truth[ok]).with_columns(pl.lit(f).alias("fold")).sort("day")
            parts.append(di)
            for i in range(len(SEEDS)):
                sp = z[f"seed_{i}"].to_numpy()
                sok = np.isfinite(sp)
                sdi = daily_ic(days[sok], sp[sok], truth[sok])
                seed_parts[i].append(sdi)

        pooled = pl.concat(parts, how="vertical").sort("day")
        st = hac_stats(pooled["ic"].to_numpy(), lags=DEFAULT_LAGS)
        seed_means = [
            float(pl.concat(sp, how="vertical")["ic"].mean()) for sp in seed_parts
        ]
        out[measure] = dict(
            model=model_tag,
            measure=measure,
            **st,
            coverage=float(valid_counts / max(total_counts, 1)),
            seed_means=seed_means,
            seed_dispersion=dict(
                min=float(np.min(seed_means)),
                median=float(np.median(seed_means)),
                max=float(np.max(seed_means)),
                std=float(np.std(seed_means, ddof=1)) if len(seed_means) > 1 else 0.0,
            ),
            daily_ic_df=pooled,
        )
    return out


def run_negctrl() -> dict[str, Any]:
    """Run I20 negative control (within-day shuffled labels) on Fold 2025."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    panel = load_dense_panel(MAX_ALLOWED_DATE)
    split_2025 = build_fold_split(2025, panel)

    _, meta = train_and_predict_model_fold(
        panel=panel,
        split=split_2025,
        w_name="I20",
        mode="2d",
        tag="I20_NegCtrl",
        shuffle_train_labels=True,
    )
    blend_res, _ = evaluate_rank_blend_pooled("I20_NegCtrl", folds=(2025,))
    standalone_res = evaluate_standalone_pooled("I20_NegCtrl", folds=(2025,))

    summary = dict(
        stage="Negative Control (I20 within-day shuffled labels, Fold 2025)",
        fold=2025,
        blend_delta={},
        standalone={},
        meta=meta,
    )
    for m in MEASURES:
        b = blend_res[m]
        summary["blend_delta"][m] = dict(
            c0_ic=b["c0_ic"],
            blend_ic=b["blend_ic"],
            delta=b["delta"],
            se=b["se"],
            hac_t=b["hac_t"],
            p_two_sided=b["p_two_sided"],
            days=b["days"],
            pass_lt_2se=bool(np.isfinite(b["delta"]) and b["se"] > 0 and abs(b["delta"]) < 2.0 * b["se"]),
        )
        s = standalone_res[m]
        summary["standalone"][m] = dict(
            mean=s["mean"],
            se=s["se"],
            t=s["t"],
            p_two_sided=s["p_two_sided"],
            days=s["days"],
            pass_lt_2se=bool(np.isfinite(s["mean"]) and s["se"] > 0 and abs(s["mean"]) < 2.0 * s["se"]),
        )
    (RESULTS_DIR / "negctrl_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_report()
    print("\n=== NEGATIVE CONTROL SUMMARY ===")
    for m in MEASURES:
        b = summary["blend_delta"][m]
        s = summary["standalone"][m]
        print(
            f"[{m:<13s}] blend Δ={b['delta']:+.5f} (SE={b['se']:.5f}, t={b['hac_t']:+.3f}, pass={b['pass_lt_2se']}) | "
            f"standalone IC={s['mean']:+.5f} (SE={s['se']:.5f}, t={s['t']:+.3f}, pass={s['pass_lt_2se']})"
        )
    return summary


def run_primary() -> dict[str, Any]:
    """Run formal I5, I20, and I20-1D (5 seeds x 3 folds) + Positive Control + Family B1 + I60 Gate."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    panel = load_dense_panel(MAX_ALLOWED_DATE)
    splits = {f: build_fold_split(f, panel) for f in FOLDS}

    # Execution order: I5 -> I20 -> I20_1D
    for w_name, mode, tag in (("I5", "2d", "I5"), ("I20", "2d", "I20"), ("I20", "1d", "I20_1D")):
        for f in FOLDS:
            train_and_predict_model_fold(panel, splits[f], w_name=w_name, mode=mode, tag=tag)
        # Print & persist intermediate pooled summary as each model finishes all 3 folds
        sa = evaluate_standalone_pooled(tag, folds=FOLDS)
        br, _ = evaluate_rank_blend_pooled(tag, folds=FOLDS)
        print(
            f"\n*** [COMPLETED {tag} 3-FOLD POOLED] "
            f"standalone_ex={sa['ex_open_limit']['mean']:+.5f} (t={sa['ex_open_limit']['t']:+.2f}) | "
            f"blend_delta_ex={br['ex_open_limit']['delta']:+.5f} (t={br['ex_open_limit']['hac_t']:+.2f}) | "
            f"blend_delta_all={br['all']['delta']:+.5f} (t={br['all']['hac_t']:+.2f}) ***\n",
            flush=True,
        )

    # Evaluate Positive Control Gate on I20 standalone pooled IC (HAC6 t > 2)
    i20_sa = evaluate_standalone_pooled("I20", folds=FOLDS)
    pos_ctrl = {
        m: dict(
            mean=i20_sa[m]["mean"],
            se=i20_sa[m]["se"],
            t=i20_sa[m]["t"],
            p_two_sided=i20_sa[m]["p_two_sided"],
            days=i20_sa[m]["days"],
            pass_gate=bool(np.isfinite(i20_sa[m]["t"]) and i20_sa[m]["t"] > 2.0),
            **{"pass": bool(np.isfinite(i20_sa[m]["t"]) and i20_sa[m]["t"] > 2.0)},
        )
        for m in MEASURES
    }

    # Family B1: I5 and I20 fixed-weight rank blends (2 windows x 2 measures = 4 tests)
    b1_rows: list[dict[str, Any]] = []
    for tag in ("I5", "I20"):
        bres, _ = evaluate_rank_blend_pooled(tag, folds=FOLDS)
        for m in MEASURES:
            b1_rows.append(bres[m])

    holm_ps = holm_adjust([r["p_two_sided"] for r in b1_rows])
    for r, hp in zip(b1_rows, holm_ps):
        r["holm_p"] = hp
        r["tost_conclusion"] = tost_conclusion(r["delta"], hp, r["tost_p"], alpha=0.05, eq_bound=DEFAULT_EQ_BOUND)

    # Diagnostic 1D-CNN blend (excluded from Holm Family B1)
    d1_res, _ = evaluate_rank_blend_pooled("I20_1D", folds=FOLDS)
    i20_1d_rows = [d1_res[m] for m in MEASURES]

    # I60 Gate (§4): run I60 iff I20 primary raw p < 0.10 OR I20 standalone HAC6 t > 3
    i20_b1 = [r for r in b1_rows if r["model"] == "I20"]
    min_primary_p = float(min(r["p_two_sided"] for r in i20_b1))
    max_sa_t = float(max(pos_ctrl[m]["t"] for m in MEASURES))
    i60_gate = dict(
        i20_min_primary_p=min_primary_p,
        i20_max_standalone_t=max_sa_t,
        p_lt_010=bool(np.isfinite(min_primary_p) and min_primary_p < 0.10),
        t_gt_3=bool(np.isfinite(max_sa_t) and max_sa_t > 3.0),
        run_i60=bool((np.isfinite(min_primary_p) and min_primary_p < 0.10) or (np.isfinite(max_sa_t) and max_sa_t > 3.0)),
    )

    summary = dict(
        stage="Stage B Primary (I5, I20, I20-1D)",
        protocol="L5_IMG_PREREG_v1.1.md §3-§4",
        blend_weight_cnn=BLEND_W_CNN,
        holm_family_b1_size=len(b1_rows),
        positive_control=pos_ctrl,
        family_b1=b1_rows,
        i20_1d_blend=i20_1d_rows,
        i60_gate=i60_gate,
    )
    (RESULTS_DIR / "stage_b_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_report()

    print("\n=== STAGE B PRIMARY SUMMARY ===")
    for m in MEASURES:
        pc = pos_ctrl[m]
        print(f"[POS CTRL I20 {m:<13s}] IC={pc['mean']:+.5f} t={pc['t']:+.3f} pass={pc['pass']}")
    for r in b1_rows:
        print(
            f"[B1 {r['model']:<3s} {r['measure']:<13s}] C0={r['c0_ic']:.5f} Blend={r['blend_ic']:.5f} "
            f"Δ={r['delta']:+.5f} t={r['hac_t']:+.3f} holm_p={r['holm_p']:.4f} tost_p={r['tost_p']:.4f} -> {r['tost_conclusion']}"
        )
    print(f"[I60 GATE] run_i60={i60_gate['run_i60']} (min_p={min_primary_p:.4f}, max_sa_t={max_sa_t:+.3f})")
    return summary


def _compute_oof_cnn_scores_for_fold(
    panel: DensePanel,
    split: FoldSplit,
    w_name: str,
    seeds: tuple[int, ...] = SEEDS,
) -> np.ndarray:
    """Compute strictly out-of-fold 4-block cross-fitted CNN probabilities on C0 training rows."""
    oof_path = PRED_DIR / f"fold{split.fold_year}_{w_name}_oof_tr.npy"
    if oof_path.exists():
        arr = np.load(oof_path)
        if len(arr) == len(split.tr_sym_idx):
            print(f"[SKIP] Reusing {oof_path.name}", flush=True)
            return arr

    spec = WINDOW_SPECS[w_name]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    renderer = GPUPanelRenderer(panel, spec, device=device)

    tr_wval = panel.valid_window_mask(split.tr_sym_idx, split.tr_day_id, spec.window, spec.min_valid_days)
    tr_all_wval = panel.valid_window_mask(split.tr_all_sym_idx, split.tr_all_day_id, spec.window, spec.min_valid_days)

    blocks = build_crossfit_blocks(
        split.tr_day_id,
        split.tr_all_day_id,
        n_blocks=CROSSFIT_BLOCKS,
        embargo_days=CROSSFIT_EMBARGO,
    )
    oof = np.full(len(split.tr_sym_idx), np.nan, dtype=np.float32)

    for blk in blocks:
        b_id = blk["block_id"]
        pred_mask = blk["pred_tr_mask"]
        pred_pos = np.flatnonzero(pred_mask)
        if len(pred_pos) == 0:
            continue

        blk_cache = CKPT_DIR / f"{w_name}_cf" / f"fold{split.fold_year}" / f"block_{b_id}_oof.npy"
        if blk_cache.exists():
            blk_ens = np.load(blk_cache)
            if len(blk_ens) == len(pred_pos):
                oof[pred_pos] = blk_ens
                print(f"[SKIP] Reusing {blk_cache.name} (fold={split.fold_year})", flush=True)
                continue

        fit_idx, es_idx, es_info = split_cnn_train_es(
            split.tr_day_id,
            split.tr_label_end,
            tr_wval,
            split.tr_all_day_id,
            tr_all_wval,
            allowed_tr_mask=blk["allowed_tr_mask"],
            allowed_all_mask=blk["allowed_all_mask"],
        )
        block_preds = np.empty((len(seeds), len(pred_pos)), dtype=np.float32)
        pred_wval = tr_wval[pred_pos]

        for s_i, seed in enumerate(seeds):
            run_id = f"{w_name}_cf_fold{split.fold_year}_b{b_id}_s{s_i}"
            ckpt_dir = CKPT_DIR / f"{w_name}_cf" / f"fold{split.fold_year}" / f"b{b_id}_s{s_i}"
            seed_pred_cache = ckpt_dir / "pred_oof.npy"
            if seed_pred_cache.exists():
                p_blk = np.load(seed_pred_cache)
                if len(p_blk) == len(pred_pos):
                    block_preds[s_i] = p_blk
                    continue
            model, _ = fit_cnn_resumable(
                run_id=run_id,
                spec=spec,
                renderer=renderer,
                fit_sym=split.tr_sym_idx[fit_idx],
                fit_day=split.tr_day_id[fit_idx],
                fit_y=split.tr_bin_y[fit_idx],
                es_sym=split.tr_all_sym_idx[es_idx],
                es_day=split.tr_all_day_id[es_idx],
                es_y=split.tr_all_bin_y[es_idx],
                seed=seed + (b_id + 1) * 100,
                ckpt_dir=ckpt_dir,
                mode="2d",
                extra_log=dict(
                    stage="stage_b_crossfit",
                    model_tag=f"{w_name}_cf",
                    fold=split.fold_year,
                    block_id=b_id,
                    seed_index=s_i,
                ),
                keep_best_weights=False,
            )
            p_blk, _ = predict_probs(
                model,
                renderer,
                split.tr_sym_idx[pred_pos],
                split.tr_day_id[pred_pos],
                pred_wval,
                mode="2d",
            )
            np.save(seed_pred_cache, p_blk)
            block_preds[s_i] = p_blk
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        blk_ens = np.nanmean(block_preds, axis=0).astype(np.float32)
        blk_ens[~pred_wval] = np.nan
        blk_cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(blk_cache, blk_ens)
        oof[pred_pos] = blk_ens
        print(
            f"[CF {w_name}] fold={split.fold_year} block={b_id}/4 pred_rows={len(pred_pos):,} "
            f"fit_rows={len(fit_idx):,} es_rows={len(es_idx):,} valid_oof={np.isfinite(blk_ens).mean()*100:.1f}%",
            flush=True,
        )

    np.save(oof_path, oof)
    del renderer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    return oof


def _run_crossfit_for_windows(windows: tuple[str, ...]) -> list[dict[str, Any]]:
    panel = load_dense_panel(MAX_ALLOWED_DATE)
    splits = {f: build_fold_split(f, panel) for f in FOLDS}
    c0_ics = _load_c0_pooled_daily_ic(FOLDS)
    rows: list[dict[str, Any]] = []

    for w_name in windows:
        lgbm_tag = f"C0_{w_name}_CF"
        for f in FOLDS:
            split = splits[f]
            pred_file = PRED_DIR / f"fold{f}_{lgbm_tag}.parquet"
            meta_file = PRED_DIR / f"fold{f}_{lgbm_tag}.json"
            if pred_file.exists() and meta_file.exists():
                print(f"[SKIP] {pred_file.name} already exists", flush=True)
                continue

            oof_tr = _compute_oof_cnn_scores_for_fold(panel, split, w_name=w_name)
            va_df = pl.read_parquet(PRED_DIR / f"fold{f}_{w_name}_val.parquet")
            assert va_df["symbol"].equals(split.va_keys["symbol"]) and va_df["date"].equals(split.va_keys["date"])
            cnn_va = va_df["prediction"].to_numpy().astype(np.float32)

            xtr_l3, xv_l3 = _extract_c0_l3_matrices(f, split.tr_row_pos, split.va_row_pos, split.n_total_rows)
            preds, meta = fit_c0_plus_extra_lgbm(
                group=lgbm_tag,
                fold_year=f,
                xtr_l3=xtr_l3,
                xv_l3=xv_l3,
                xtr_extra=oof_tr[:, None],
                xv_extra=cnn_va[:, None],
                y_train=split.tr_rank_y,
                y_valid=split.va_rank_y,
                raw_valid=split.va_raw_y.astype(np.float64),
                day_valid=split.va_day_id,
                ex_mask_valid=split.va_ex_mask,
                extra_names=[f"cnn_score_{w_name}"],
                stage_label="stage_b_crossfit_lgbm",
            )
            split.va_keys.with_columns(pl.Series("prediction", preds, dtype=pl.Float32)).write_parquet(
                pred_file, compression="zstd"
            )
            meta_file.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            del xtr_l3, xv_l3, preds
            gc.collect()

        # Evaluate pooled stacked LightGBM vs C0
        for measure in MEASURES:
            parts = []
            for f in FOLDS:
                ref = pl.read_parquet(E0_PRED_DIR / f"fold{f}_valid_ref.parquet")
                st_p = pl.read_parquet(PRED_DIR / f"fold{f}_{lgbm_tag}.parquet")
                z = ref.with_columns(st_p["prediction"])
                if measure == "ex_open_limit":
                    z = z.filter(pl.col("ex_open_limit"))
                di = daily_ic(z["day_id"].to_numpy(), z["prediction"].to_numpy(), z["truth"].to_numpy())
                di = di.with_columns(pl.lit(f).alias("fold")).sort("day")
                parts.append(di)
            pooled = pl.concat(parts, how="vertical").sort("day")
            cmp = paired_comparison(pooled, c0_ics[measure], key_col="day", lags=DEFAULT_LAGS, eq_bound=DEFAULT_EQ_BOUND)
            c0_st = hac_stats(c0_ics[measure]["ic"].to_numpy(), lags=DEFAULT_LAGS)
            st_st = hac_stats(pooled["ic"].to_numpy(), lags=DEFAULT_LAGS)
            rows.append(
                dict(
                    model=f"C0 + {w_name} (CF)",
                    window=w_name,
                    measure=measure,
                    c0_ic=c0_st["mean"],
                    stack_ic=st_st["mean"],
                    **cmp,
                )
            )
    return rows


def run_crossfit() -> dict[str, Any]:
    """Run Family B2: 4-block cross-fitting LightGBM stacking for I5 and I20."""
    rows = _run_crossfit_for_windows(("I5", "I20"))
    holm_ps = holm_adjust([r["p_two_sided"] for r in rows])
    for r, hp in zip(rows, holm_ps):
        r["holm_p"] = hp
        r["tost_conclusion"] = tost_conclusion(r["delta"], hp, r["tost_p"], alpha=0.05, eq_bound=DEFAULT_EQ_BOUND)

    summary = dict(
        stage="Stage B Secondary Family B2 (4-block Cross-Fit LightGBM)",
        n_blocks=CROSSFIT_BLOCKS,
        embargo_days=CROSSFIT_EMBARGO,
        holm_family_b2_size=len(rows),
        family_b2=rows,
    )
    (RESULTS_DIR / "crossfit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_report()
    print("\n=== FAMILY B2 (CROSS-FIT LIGHTGBM) SUMMARY ===")
    for r in rows:
        print(
            f"[B2 {r['model']:<15s} {r['measure']:<13s}] C0={r['c0_ic']:.5f} Stack={r['stack_ic']:.5f} "
            f"Δ={r['delta']:+.5f} t={r['hac_t']:+.3f} holm_p={r['holm_p']:.4f} tost_p={r['tost_p']:.4f} -> {r['tost_conclusion']}"
        )
    return summary


def run_i60_conditional() -> dict[str, Any]:
    """Run I60 ONLY if Stage B primary I60 gate is satisfied."""
    sb_path = RESULTS_DIR / "stage_b_summary.json"
    if not sb_path.exists():
        raise FileNotFoundError("Run `--stage primary` before `--stage i60`.")
    sb = json.loads(sb_path.read_text(encoding="utf-8"))
    if not sb["i60_gate"]["run_i60"]:
        print("[I60] Gate NOT met — skipping I60 per L5_IMG_PREREG_v1.1.md §4.", flush=True)
        return dict(skipped=True, gate=sb["i60_gate"])

    panel = load_dense_panel(MAX_ALLOWED_DATE)
    splits = {f: build_fold_split(f, panel) for f in FOLDS}
    for f in FOLDS:
        train_and_predict_model_fold(panel, splits[f], w_name="I60", mode="2d", tag="I60")

    bres, _ = evaluate_rank_blend_pooled("I60", folds=FOLDS)
    cf_rows = _run_crossfit_for_windows(("I60",))

    # Own Holm family for I60 (rank blend 2 measures; cross-fit 2 measures)
    b_rows = [
        dict(label="I60 Rank Blend (0.75/0.25)", alt_ic=bres[m]["blend_ic"], **bres[m])
        for m in MEASURES
    ]
    b_holm = holm_adjust([r["p_two_sided"] for r in b_rows])
    for r, hp in zip(b_rows, b_holm):
        r["holm_p"] = hp
        r["tost_conclusion"] = tost_conclusion(r["delta"], hp, r["tost_p"], alpha=0.05, eq_bound=DEFAULT_EQ_BOUND)

    c_rows = [dict(label="I60 Cross-Fit LGBM", alt_ic=r["stack_ic"], **r) for r in cf_rows]
    c_holm = holm_adjust([r["p_two_sided"] for r in c_rows])
    for r, hp in zip(c_rows, c_holm):
        r["holm_p"] = hp
        r["tost_conclusion"] = tost_conclusion(r["delta"], hp, r["tost_p"], alpha=0.05, eq_bound=DEFAULT_EQ_BOUND)

    summary = dict(
        stage="Conditional I60 (Own Holm Family)",
        gate=sb["i60_gate"],
        comparisons=b_rows + c_rows,
    )
    (RESULTS_DIR / "i60_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_report()
    return summary


def run_descriptive() -> dict[str, Any]:
    """Compute all §4 descriptive statistics (standalone IC, seed dispersion, corrs, I20-1D, strata)."""
    panel = load_dense_panel(MAX_ALLOWED_DATE)

    # Determine which models have predictions
    models = ["I5", "I20", "I20_1D"]
    if all((PRED_DIR / f"fold{f}_I60_val.parquet").exists() for f in FOLDS):
        models.append("I60")

    # 1. Standalone IC + per-seed dispersion
    standalone_rows = []
    sa_cache: dict[str, dict[str, Any]] = {}
    for m_tag in models:
        sa = evaluate_standalone_pooled(m_tag, folds=FOLDS)
        sa_cache[m_tag] = sa
        for measure in MEASURES:
            r = {k: v for k, v in sa[measure].items() if k != "daily_ic_df"}
            standalone_rows.append(r)

    # 2. Load ret5, ret20, board, new-stock age, and yizi flags for pooled validation rows (<= 2024-12-31)
    # Compute cumulative valid trading-day age per symbol strictly <= 2024-12-31
    age_mat = np.cumsum(panel.valid.astype(np.int32), axis=1)
    ret_df = (
        public_scan(PANEL_PATH)
        .filter(pl.col("date") <= pl.lit(MAX_ALLOWED_DATE))
        .select("symbol", "date", "ret5", "ret20")
        .collect(engine="streaming")
    )

    pooled_frames = []
    for f in FOLDS:
        ref = pl.read_parquet(E0_PRED_DIR / f"fold{f}_valid_ref.parquet")
        c0 = pl.read_parquet(E0_PRED_DIR / f"fold{f}_C0.parquet").rename({"prediction": "c0_pred"})
        pos = pl.read_parquet(PRED_DIR / f"fold{f}_POS.parquet").rename({"prediction": "pos_pred"})
        z = ref.with_columns(c0["c0_pred"], pos["pos_pred"])
        for m_tag in models:
            mp = pl.read_parquet(PRED_DIR / f"fold{f}_{m_tag}_val.parquet")
            z = z.with_columns(mp["prediction"].alias(f"pred_{m_tag}"))
        z = z.join(ret_df, on=["symbol", "date"], how="left")
        # Map to DensePanel indices for yizi & trading-age strata
        s_arr = np.array([panel.symbol_to_idx[s] for s in z["symbol"].to_list()], dtype=np.int32)
        d_arr = z["day_id"].to_numpy()
        t_yizi = panel.is_yizi[s_arr, d_arr]
        age = age_mat[s_arr, d_arr]
        z = z.with_columns(
            pl.Series("t_is_yizi", t_yizi, dtype=pl.Boolean),
            pl.Series("is_new_stock", age <= 60, dtype=pl.Boolean),
        )
        pooled_frames.append(z)
    full = pl.concat(pooled_frames, how="vertical").sort("day_id")

    # Classify A-share board
    board_expr = (
        pl.when(pl.col("symbol").str.contains("XBSE"))
        .then(pl.lit("BSE"))
        .when(pl.col("symbol").str.starts_with("688"))
        .then(pl.lit("STAR"))
        .when(pl.col("symbol").str.starts_with("300") | pl.col("symbol").str.starts_with("301"))
        .then(pl.lit("ChiNext"))
        .otherwise(pl.lit("Main"))
    )
    full = full.with_columns(board_expr.alias("board"))

    # 3. Daily Spearman correlations with C0, POS, ret5, ret20
    days_all = full["day_id"].to_numpy()
    c0_all = full["c0_pred"].to_numpy()
    pos_all = full["pos_pred"].to_numpy()
    r5_all = full["ret5"].to_numpy()
    r20_all = full["ret20"].to_numpy()

    corr_rows = []
    for m_tag in models:
        p_arr = full[f"pred_{m_tag}"].to_numpy()
        corr_rows.append(
            dict(
                model=m_tag,
                corr_c0=float(_daily_spearman(days_all, p_arr, c0_all)["rho"].mean()),
                corr_pos=float(_daily_spearman(days_all, p_arr, pos_all)["rho"].mean()),
                corr_ret5=float(_daily_spearman(days_all, p_arr, r5_all)["rho"].mean()),
                corr_ret20=float(_daily_spearman(days_all, p_arr, r20_all)["rho"].mean()),
            )
        )

    # 4. I20 minus I20_1D paired daily IC difference
    i20_vs_1d = []
    for measure in MEASURES:
        d20 = sa_cache["I20"][measure]["daily_ic_df"]
        d1d = sa_cache["I20_1D"][measure]["daily_ic_df"]
        cmp = paired_comparison(d20, d1d, key_col="day", lags=DEFAULT_LAGS, eq_bound=DEFAULT_EQ_BOUND)
        i20_vs_1d.append(
            dict(
                measure=measure,
                i20_ic=sa_cache["I20"][measure]["mean"],
                i20_1d_ic=sa_cache["I20_1D"][measure]["mean"],
                delta=cmp["delta"],
                se=cmp["se"],
                hac_t=cmp["hac_t"],
                p_two_sided=cmp["p_two_sided"],
            )
        )

    # 5. Stratified IC (一字板, Board, New Stock) on `all` universe
    strata_defs = [
        ("一字板: t_is_yizi=True", pl.col("t_is_yizi")),
        ("一字板: t_is_yizi=False", ~pl.col("t_is_yizi")),
        ("Board: Main", pl.col("board") == "Main"),
        ("Board: ChiNext", pl.col("board") == "ChiNext"),
        ("Board: STAR", pl.col("board") == "STAR"),
        ("Board: BSE", pl.col("board") == "BSE"),
        ("New stock (age<=60d)", pl.col("is_new_stock")),
        ("Established (age>60d)", ~pl.col("is_new_stock")),
    ]
    strat_rows = []
    for m_tag in models:
        for s_label, s_expr in strata_defs:
            sub = full.filter(s_expr & pl.col(f"pred_{m_tag}").is_finite())
            if len(sub) == 0:
                continue
            di = daily_ic(sub["day_id"].to_numpy(), sub[f"pred_{m_tag}"].to_numpy(), sub["truth"].to_numpy())
            st = hac_stats(di["ic"].to_numpy(), lags=DEFAULT_LAGS)
            strat_rows.append(
                dict(
                    model=m_tag,
                    stratum=s_label,
                    days=int(st["days"]),
                    mean_rows_per_day=float(len(sub) / max(int(sub["day_id"].n_unique()), 1)),
                    mean=st["mean"],
                    se=st["se"],
                    t=st["t"],
                )
            )

    summary = dict(
        standalone=standalone_rows,
        correlations=corr_rows,
        i20_vs_1d=i20_vs_1d,
        stratified=strat_rows,
    )
    (RESULTS_DIR / "descriptive_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_report()
    print("[DESCRIPTIVE] Saved descriptive_summary.json and updated REPORT.md", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="L5-IMG v1.1 Runner")
    parser.add_argument("--stage", required=True, choices=["negctrl", "primary", "crossfit", "i60", "descriptive"])
    args = parser.parse_args()
    if args.stage == "negctrl":
        run_negctrl()
    elif args.stage == "primary":
        run_primary()
    elif args.stage == "crossfit":
        run_crossfit()
    elif args.stage == "i60":
        run_i60_conditional()
    elif args.stage == "descriptive":
        run_descriptive()


if __name__ == "__main__":
    main()
