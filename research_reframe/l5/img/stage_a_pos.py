"""Stage A (POS): CPU-only multi-window relative-position baseline (L5_IMG_PREREG_v1.1.md §2).

Features (15 total), for w in {5, 20, 60, 120, 250}:
  - pos_range_{w} = (close - min_low_w) / (max_high_w - min_low_w)
  - pos_high_{w}  = close / max_high_w - 1   (w=250: George & Hwang 2004 52-week high)
  - pos_ma_{w}    = close / MA_w - 1

Strict rules:
- Strictly causal (<= t) using as-of backward-adjusted prices (`raw * hfq_factor`).
- Missing adjustment factor or `suspect_action` in window or < 80% valid days -> NaN.
- POS NaNs are left native for LightGBM (never median-imputed); only C0's 74 L3 features
  receive C0's exact training median imputation.
- Exact C0 LightGBM hyperparameters, splits, even-day 1024/day subsample, 4-point grid.
- Pooled 3-fold (2023/2024/2025 -> val 2022/2023/2024, 672 days) daily paired HAC6,
  Holm family (2 tests: `ex_open_limit`, `all`), TOST bound 0.004.
"""
from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import datetime as dt
import gc
import json
import math
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from lightgbm import LGBMRegressor, early_stopping, log_evaluation

from ...dataset import CLASSIC, FILTERS, OUT, add_filters, disk_check
from ...l4.access import public_scan
from ...ranking_v2 import SEED, daily_ic, impute
from ..e0.features import BASE_74
from ..e0.runner import GRID, MAX_TREES, PATIENCE
from ..e0.stats import DEFAULT_EQ_BOUND, DEFAULT_LAGS, hac_stats, holm_adjust, paired_comparison, tost_conclusion
from ..probe.data import tree_rss_gib
from .config import (
    ATTEMPTS_PATH,
    FOLDS,
    LGBM_THREADS,
    MAX_ALLOWED_DATE,
    MAX_RSS_GIB,
    MEASURES,
    MIN_VALID_FRAC,
    PANEL_PATH,
    PRED_DIR,
    RESULTS_DIR,
)
from .data import DensePanel, E0_PRED_DIR, build_fold_split, compute_causal_ma, load_dense_panel

POS_WINDOWS: tuple[int, ...] = (5, 20, 60, 120, 250)


def pos_feature_names() -> list[str]:
    names: list[str] = []
    for w in POS_WINDOWS:
        names.extend([f"pos_range_{w}", f"pos_high_{w}", f"pos_ma_{w}"])
    return names


def compute_pos_features_dense(panel: DensePanel) -> dict[str, np.ndarray]:
    """Compute all 15 causal POS features on the dense `[S, T]` panel (float32, NaN if invalid)."""
    s_cnt, t_cnt = panel.n_symbols, panel.n_days
    valid = panel.valid
    suspect = panel.suspect

    cs_val = np.cumsum(valid.astype(np.int32), axis=1)
    cs_sus = np.cumsum(suspect.astype(np.int32), axis=1)

    # Prepare masked high and negated low for fast exact left-padded causal max_pool1d on CPU
    hi_arr = np.where(valid, panel.adj_high, -np.inf).astype(np.float32)
    neg_lo_arr = np.where(valid, -panel.adj_low, -np.inf).astype(np.float32)
    hi_t = torch.from_numpy(hi_arr).unsqueeze(1)          # [S, 1, T]
    neg_lo_t = torch.from_numpy(neg_lo_arr).unsqueeze(1)  # [S, 1, T]
    close = panel.adj_close

    feats: dict[str, np.ndarray] = {}
    for w in POS_WINDOWS:
        min_days = int(math.ceil(MIN_VALID_FRAC * w - 1e-12))
        win_cnt = cs_val.copy()
        win_sus = cs_sus.copy()
        if w < t_cnt:
            win_cnt[:, w:] = cs_val[:, w:] - cs_val[:, :-w]
            win_sus[:, w:] = cs_sus[:, w:] - cs_sus[:, :-w]

        win_ok = valid & (win_cnt >= min_days) & (win_sus == 0)

        hi_pad = F.pad(hi_t, (w - 1, 0), value=-float("inf"))
        max_h = F.max_pool1d(hi_pad, kernel_size=w, stride=1).squeeze(1).numpy()

        lo_pad = F.pad(neg_lo_t, (w - 1, 0), value=-float("inf"))
        min_l = (-F.max_pool1d(lo_pad, kernel_size=w, stride=1).squeeze(1)).numpy()

        ma_w = compute_causal_ma(panel.adj_close, valid, w)

        span = max_h - min_l
        pos_range = np.full((s_cnt, t_cnt), np.nan, dtype=np.float32)
        ok_rng = win_ok & np.isfinite(span) & (span > 1e-12)
        pos_range[ok_rng] = ((close[ok_rng] - min_l[ok_rng]) / span[ok_rng]).astype(np.float32)

        pos_high = np.full((s_cnt, t_cnt), np.nan, dtype=np.float32)
        ok_hi = win_ok & np.isfinite(max_h) & (max_h > 0.0)
        pos_high[ok_hi] = (close[ok_hi] / max_h[ok_hi] - 1.0).astype(np.float32)

        pos_ma = np.full((s_cnt, t_cnt), np.nan, dtype=np.float32)
        ok_ma = win_ok & np.isfinite(ma_w) & (ma_w > 0.0)
        pos_ma[ok_ma] = (close[ok_ma] / ma_w[ok_ma] - 1.0).astype(np.float32)

        feats[f"pos_range_{w}"] = pos_range
        feats[f"pos_high_{w}"] = pos_high
        feats[f"pos_ma_{w}"] = pos_ma

    return feats


def _extract_c0_l3_matrices(
    fold_year: int,
    it: np.ndarray,
    iv: np.ndarray,
    n_total: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract C0's exact 74 L3 features strictly <= (fold_year - 1)-12-31 with bounded RAM.

    Computes `add_filters` (54 causal per-symbol EMA/diff/z filters) in 4 symbol-partitioned
    chunks directly from `panel.parquet` so peak RSS stays well below 5 GiB and zero extra
    multi-GB disk cache is written.
    """
    n_base = len(BASE_74)
    xtr = np.empty((len(it), n_base), dtype=np.float32)
    xv = np.empty((len(iv), n_base), dtype=np.float32)

    tr_pos = np.full(n_total, -1, dtype=np.int32)
    tr_pos[it] = np.arange(len(it), dtype=np.int32)
    va_pos = np.full(n_total, -1, dtype=np.int32)
    va_pos[iv] = np.arange(len(iv), dtype=np.int32)

    max_fold_date = dt.date(fold_year - 1, 12, 31)
    needed_src = list(dict.fromkeys(["symbol", "date", "ret1", "log_amount", "rv", *CLASSIC]))

    src = (
        public_scan(PANEL_PATH)
        .filter(pl.col("date") <= pl.lit(max_fold_date))
        .select(needed_src)
        .collect(engine="streaming")
        .sort(["symbol", "date"])
    )
    assert len(src) == n_total, f"Row count mismatch: {len(src)} != {n_total}"

    # Partition by symbol into 4 chunks (add_filters is strictly per-symbol)
    uniq_syms = src["symbol"].unique(maintain_order=True).to_list()
    n_chunks = 4
    chunk_size = (len(uniq_syms) + n_chunks - 1) // n_chunks
    row_offsets = np.arange(n_total, dtype=np.int64)
    src = src.with_columns(pl.Series("_row_id", row_offsets))

    for ci in range(n_chunks):
        sym_slice = uniq_syms[ci * chunk_size : (ci + 1) * chunk_size]
        if not sym_slice:
            continue
        sub = src.filter(pl.col("symbol").is_in(sym_slice))
        rids = sub["_row_id"].to_numpy()
        tp = tr_pos[rids]
        vp = va_pos[rids]
        has_tr = bool(np.any(tp >= 0))
        has_va = bool(np.any(vp >= 0))
        if not has_tr and not has_va:
            del sub
            continue

        filt = add_filters(sub.select("symbol", "date", "ret1", "log_amount", "rv"))
        assert sub["symbol"].equals(filt["symbol"]) and sub["date"].equals(filt["date"])

        mat = np.empty((len(sub), n_base), dtype=np.float32)
        c_classic = list(CLASSIC)
        c_filters = list(FILTERS)
        assert list(BASE_74) == c_classic + c_filters
        mat[:, : len(c_classic)] = sub.select(c_classic).to_numpy().astype(np.float32, copy=False)
        mat[:, len(c_classic) :] = filt.select(c_filters).to_numpy().astype(np.float32, copy=False)
        mat[~np.isfinite(mat)] = np.nan

        if has_tr:
            loc = np.flatnonzero(tp >= 0)
            xtr[tp[loc]] = mat[loc]
        if has_va:
            loc = np.flatnonzero(vp >= 0)
            xv[vp[loc]] = mat[loc]

        del sub, filt, mat
        gc.collect()

    del src, tr_pos, va_pos
    gc.collect()
    return xtr, xv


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


def fit_c0_plus_extra_lgbm(
    group: str,
    fold_year: int,
    xtr_l3: np.ndarray,
    xv_l3: np.ndarray,
    xtr_extra: np.ndarray,
    xv_extra: np.ndarray,
    y_train: np.ndarray,
    y_valid: np.ndarray,
    raw_valid: np.ndarray,
    day_valid: np.ndarray,
    ex_mask_valid: np.ndarray,
    extra_names: list[str],
    stage_label: str = "stage_a_pos",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run C0's exact 4-point LightGBM grid on `[L3_74 (median-imputed), extra (native NaN)]`."""
    disk_check()
    # Impute ONLY the 74 L3 features using C0's exact training median rule; leave extra NaNs native
    xtr_l3_imp = xtr_l3.copy()
    xv_l3_imp = xv_l3.copy()
    impute(xtr_l3_imp, xv_l3_imp, np.empty((0, xtr_l3_imp.shape[1]), dtype=np.float32))

    xtr = np.hstack([xtr_l3_imp, xtr_extra.astype(np.float32, copy=False)])
    xv = np.hstack([xv_l3_imp, xv_extra.astype(np.float32, copy=False)])
    del xtr_l3_imp, xv_l3_imp
    gc.collect()

    feat_names = list(BASE_74) + list(extra_names)
    start_all = time.perf_counter()
    best: tuple[float, np.ndarray, dict[str, Any], int, dict[str, Any], list[dict[str, Any]]] | None = None
    trial_logs: list[dict[str, Any]] = []

    for params in GRID:
        t0 = time.perf_counter()
        base_log = dict(
            stage=stage_label,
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
        log_attempt({**base_log, "status": "started"})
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
                callbacks=[early_stopping(PATIENCE, first_metric_only=True, verbose=False), log_evaluation(0)],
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
            extra_gain_share = float(gains[len(BASE_74) :].sum() / max(total_gain, 1e-12))
            extra_imp = [
                dict(
                    feature=extra_names[j],
                    gain=float(gains[len(BASE_74) + j]),
                    gain_share=float(gains[len(BASE_74) + j] / max(total_gain, 1e-12)),
                )
                for j in range(len(extra_names))
            ]

            t_rec = dict(
                params=params,
                validation_rankic_all=val_all,
                validation_rankic_ex=val_ex,
                best_iteration=best_iter,
                extra_gain_share=extra_gain_share,
                seconds=secs,
            )
            trial_logs.append(t_rec)
            log_attempt(
                {
                    **base_log,
                    "status": "completed",
                    "validation_rankic": val_all,
                    "validation_rankic_ex": val_ex,
                    "best_iteration": best_iter,
                    "extra_gain_share": extra_gain_share,
                    "seconds": secs,
                }
            )
            if best is None or score > best[0]:
                best = (score, pv, params, best_iter, dict(val_all=val_all, val_ex=val_ex, extra_gain_share=extra_gain_share), extra_imp)
            del model
            gc.collect()
        except Exception:
            log_attempt({**base_log, "status": "failed", "seconds": time.perf_counter() - t0, "error": traceback.format_exc()})
            raise

    assert best is not None
    _, best_pred, best_params, best_iter, best_ics, best_extra_imp = best
    total_secs = time.perf_counter() - start_all
    meta = dict(
        stage=stage_label,
        fold=fold_year,
        validation_year=fold_year - 1,
        group=group,
        n_features=len(feat_names),
        selected_params=best_params,
        best_iteration=best_iter,
        validation_rankic_all=best_ics["val_all"],
        validation_rankic_ex=best_ics["val_ex"],
        extra_gain_share=best_ics["extra_gain_share"],
        extra_importance=best_extra_imp,
        train_rows=int(len(xtr)),
        valid_rows=int(len(xv)),
        seconds=total_secs,
        trials=trial_logs,
    )
    log_attempt({**meta, "status": "selected"})
    print(
        f"[{group}] fold={fold_year} (val={fold_year-1}) P={len(feat_names)} "
        f"IC_all={best_ics['val_all']:.5f} IC_ex={best_ics['val_ex']:.5f} "
        f"extra_gain={best_ics['extra_gain_share']*100:.2f}% trees={best_iter:3d} "
        f"{total_secs:.1f}s RSS={tree_rss_gib():.2f}G",
        flush=True,
    )
    del xtr, xv
    gc.collect()
    return best_pred, meta


def run_stage_a() -> dict[str, Any]:
    """Execute Stage A (C0 + POS vs C0 across folds 2023/2024/2025) and save summary JSON."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    panel = load_dense_panel(MAX_ALLOWED_DATE)
    pos_names = pos_feature_names()
    pos_dense = compute_pos_features_dense(panel)
    print(
        f"[Stage A] Loaded panel ({panel.n_symbols} syms x {panel.n_days} days) & 15 POS features "
        f"in {time.perf_counter()-t_start:.1f}s, RSS={tree_rss_gib():.2f} GiB",
        flush=True,
    )

    fold_metas: list[dict[str, Any]] = []
    pos_nan_rates: dict[str, dict[str, float]] = {}

    for fold_year in FOLDS:
        rss = tree_rss_gib()
        if rss > MAX_RSS_GIB:
            raise MemoryError(f"RSS {rss:.2f} GiB exceeded {MAX_RSS_GIB} GiB")

        pred_file = PRED_DIR / f"fold{fold_year}_POS.parquet"
        meta_file = PRED_DIR / f"fold{fold_year}_POS.json"
        if pred_file.exists() and meta_file.exists():
            print(f"[Stage A] Reusing existing {pred_file.name}", flush=True)
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            fold_metas.append(meta)
            pos_nan_rates[str(fold_year)] = meta.get("pos_nan_rates", {})
            continue

        split = build_fold_split(fold_year, panel)
        xtr_l3, xv_l3 = _extract_c0_l3_matrices(fold_year, split.tr_row_pos, split.va_row_pos, split.n_total_rows)

        xtr_pos = np.column_stack([pos_dense[k][split.tr_sym_idx, split.tr_day_id] for k in pos_names]).astype(np.float32)
        xv_pos = np.column_stack([pos_dense[k][split.va_sym_idx, split.va_day_id] for k in pos_names]).astype(np.float32)

        nan_info = {
            f"tr_{k}": float(np.isnan(xtr_pos[:, j]).mean())
            for j, k in enumerate(pos_names)
        }
        nan_info.update({f"va_{k}": float(np.isnan(xv_pos[:, j]).mean()) for j, k in enumerate(pos_names)})
        pos_nan_rates[str(fold_year)] = nan_info

        preds, meta = fit_c0_plus_extra_lgbm(
            group="C0_POS",
            fold_year=fold_year,
            xtr_l3=xtr_l3,
            xv_l3=xv_l3,
            xtr_extra=xtr_pos,
            xv_extra=xv_pos,
            y_train=split.tr_rank_y,
            y_valid=split.va_rank_y,
            raw_valid=split.va_raw_y.astype(np.float64),
            day_valid=split.va_day_id,
            ex_mask_valid=split.va_ex_mask,
            extra_names=pos_names,
            stage_label="stage_a_pos",
        )
        meta["pos_nan_rates"] = nan_info
        split.va_keys.with_columns(pl.Series("prediction", preds, dtype=pl.Float32)).write_parquet(
            pred_file, compression="zstd"
        )
        meta_file.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        fold_metas.append(meta)
        del split, xtr_l3, xv_l3, xtr_pos, xv_pos, preds
        gc.collect()

    # Evaluate pooled (C0 + POS) - C0 across 2 measures (Holm family of size 2)
    daily_ics: dict[tuple[str, str], pl.DataFrame] = {}
    by_fold: dict[tuple[str, str, int], dict[str, Any]] = {}

    for grp, src_dir, suffix in (("C0", E0_PRED_DIR, "C0"), ("C0_POS", PRED_DIR, "POS")):
        for measure in MEASURES:
            parts: list[pl.DataFrame] = []
            for fold_year in FOLDS:
                ref = pl.read_parquet(E0_PRED_DIR / f"fold{fold_year}_valid_ref.parquet")
                pred = pl.read_parquet(src_dir / f"fold{fold_year}_{suffix}.parquet")
                assert ref["symbol"].equals(pred["symbol"]) and ref["date"].equals(pred["date"])
                z = ref.with_columns(pred["prediction"])
                if measure == "ex_open_limit":
                    z = z.filter(pl.col("ex_open_limit"))
                di = daily_ic(z["day_id"].to_numpy(), z["prediction"].to_numpy(), z["truth"].to_numpy())
                dmap = z.select("day_id", "date").unique()
                di = di.join(dmap, left_on="day", right_on="day_id", how="left").with_columns(
                    pl.lit(fold_year).alias("fold"), pl.lit(fold_year - 1).alias("val_year")
                ).sort("day")
                parts.append(di)
                by_fold[(grp, measure, fold_year)] = hac_stats(di["ic"].to_numpy(), lags=DEFAULT_LAGS)
            pooled = pl.concat(parts, how="vertical").sort("day")
            assert pooled["day"].n_unique() == len(pooled)
            daily_ics[(grp, measure)] = pooled

    group_stats: dict[str, Any] = {}
    for grp in ("C0", "C0_POS"):
        group_stats[grp] = {}
        for measure in MEASURES:
            st = hac_stats(daily_ics[(grp, measure)]["ic"].to_numpy(), lags=DEFAULT_LAGS)
            group_stats[grp][measure] = {
                **st,
                "by_fold": {str(f): by_fold[(grp, measure, f)] for f in FOLDS},
            }

    comparisons: list[dict[str, Any]] = []
    for measure in MEASURES:
        cmp = paired_comparison(
            daily_ics[("C0_POS", measure)],
            daily_ics[("C0", measure)],
            key_col="day",
            lags=DEFAULT_LAGS,
            eq_bound=DEFAULT_EQ_BOUND,
        )
        bf_delta = {}
        for fold_year in FOLDS:
            da = daily_ics[("C0_POS", measure)].filter(pl.col("fold") == fold_year)
            db = daily_ics[("C0", measure)].filter(pl.col("fold") == fold_year)
            bf_delta[str(fold_year)] = paired_comparison(da, db, key_col="day", lags=DEFAULT_LAGS, eq_bound=DEFAULT_EQ_BOUND)
        comparisons.append(
            dict(
                comparison="(C0 + POS) - C0",
                measure=measure,
                **cmp,
                by_fold=bf_delta,
            )
        )

    holm_ps = holm_adjust([r["p_two_sided"] for r in comparisons])
    for r, hp in zip(comparisons, holm_ps):
        r["holm_p"] = hp
        r["tost_conclusion"] = tost_conclusion(r["delta"], hp, r["tost_p"], alpha=0.05, eq_bound=DEFAULT_EQ_BOUND)

    summary = dict(
        stage="Stage A (POS, CPU-only)",
        protocol="L5_IMG_PREREG_v1.1.md §2",
        windows=list(POS_WINDOWS),
        feature_names=pos_names,
        folds=list(FOLDS),
        validation_years=[f - 1 for f in FOLDS],
        holm_family_size=len(comparisons),
        eq_bound=DEFAULT_EQ_BOUND,
        hac_lags=DEFAULT_LAGS,
        panel_audit=panel.audit_stats,
        group_stats=group_stats,
        comparisons=comparisons,
        fold_metas=fold_metas,
        elapsed_seconds=time.perf_counter() - t_start,
        peak_rss_gib=tree_rss_gib(),
    )
    (RESULTS_DIR / "stage_a_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    s = run_stage_a()
    print("\n=== STAGE A SUMMARY ===")
    for r in s["comparisons"]:
        print(
            f"{r['measure']:<14s}: C0={s['group_stats']['C0'][r['measure']]['mean']:.5f} "
            f"C0+POS={s['group_stats']['C0_POS'][r['measure']]['mean']:.5f} "
            f"delta={r['delta']:+.5f} t={r['hac_t']:+.3f} holm_p={r['holm_p']:.4f} "
            f"tost_p={r['tost_p']:.4f} -> {r['tost_conclusion']}"
        )
