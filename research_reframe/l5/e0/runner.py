"""L5 Stage E0' CPU-only experiment runner (C0-C4 + negative control + report).

Follows L5_ROUND1_SYNTHESIS.md §3 verbatim:
- Folds: 2023, 2024, 2025 (validating on 2022, 2023, 2024; ~670 pooled days).
- Strict data boundary: NEVER reads any row with date >= 2025-01-01 or >= 2026-10-01.
- L3 pipeline reused from ranking_v2.py (even-day training subsample, up to 1024 stocks/day,
  training-period frozen medians, early stopping patience=30, 4-point frozen L3 grid).
- Groups:
  - C0: L3 as-is (74 features)
  - C1 (L3_CS): C0 + daily CS ranks (74) + market/size_group/SW-L1 PIT means & residuals (22x6=132) -> 280 features
  - C2: C1 + causal correlation-matrix PCA (252d) & 60d OU s-score / resid mom & rev for k in {5, 15} -> 292 features
  - C3: C1 + causal CB daily edge (2020-2024: cb_exists, cb_premium_pct, cb_excess_ret1, cb_excess_ret5) -> 284 features
  - C4: C1 + exponential time-decay training weights (half-life = 1 year = 365.25 days)
  - NegCtrl: C1 with training labels shuffled within each day (requires |IC| < 2*SE)
- Inference:
  - Both `ex_open_limit` and `all` measures
  - Daily paired HAC6 (lags=6)
  - Holm-Bonferroni adjustment over 4 comparisons (C1-C0, C2-C1, C3-C1, C4-C1) x 2 measures = 8 tests
  - TOST equivalence test with bound 0.004
- Logging: every training run (started/completed/selected/failed) logged to research_log/attempts.jsonl.
"""
from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import datetime as dt
import gc
import hashlib
import itertools
import json
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import psutil
from lightgbm import LGBMRegressor, early_stopping, log_evaluation

from ...benchmark import split_masks as _benchmark_split_masks
from ...dataset import CLASSIC, FILTERS, OUT, add_filters, disk_check
from ...l4.access import HOLDOUT_START, public_scan
from ...l4.grid_metrics import execution_mask
from ...ranking_v2 import CAP, SEED, cross_rank, daily_ic, impute, matrix, sample_rows
from .audit_e0a import run_e0a_audit
from .cb_edge import CB_FEATURE_NAMES, attach_cb_edge_features, load_cb_stock_table
from .features import BASE_74, CORE_22, extract_c1_matrices
from .pca_ou import compute_pca_ou_panel, pca_feature_names
from .stats import (
    DEFAULT_EQ_BOUND,
    DEFAULT_LAGS,
    hac_stats,
    holm_adjust,
    paired_comparison,
    shuffle_labels_within_day,
    time_decay_weights,
    tost_conclusion,
)
from .sw_pit import DEFAULT_PARQUET as SW_PIT_PARQUET, attach_sw_l1_pit, build_sw_pit_parquet

E0_DIR = OUT / "l5" / "e0"
CACHE_DIR = E0_DIR / "cache"
RESULTS_DIR = E0_DIR / "results"
PRED_DIR = RESULTS_DIR / "predictions"
ATTEMPTS_PATH = OUT / "research_log" / "attempts.jsonl"

FOLDS = (2023, 2024, 2025)
MAX_ALLOWED_DATE = dt.date(2024, 12, 31)  # Strictly < 2025-01-01 (no test years!)
GRID = [dict(num_leaves=n, min_child_samples=k) for n, k in itertools.product([15, 63], [200, 2000])]
MAX_TREES = 300
PATIENCE = 30
LGBM_THREADS = 6
PCA_KS = (5, 15)
HALF_LIFE_DAYS = 365.25
GROUPS = ("C0", "C1", "C2", "C3", "C4", "NegCtrl")
PRIMARY_COMPARISONS = (("C1", "C0"), ("C2", "C1"), ("C3", "C1"), ("C4", "C1"))
MEASURES = ("ex_open_limit", "all")

_PROC = psutil.Process()


def rss_gib() -> float:
    return _PROC.memory_info().rss / (2**30)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def log_attempt(row: dict[str, Any]) -> None:
    """Append a structured JSONL record to research_log/attempts.jsonl."""
    record = {
        "trial_family": "l5_e0_prime",
        "scope": "l5_e0",
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        "test_access": False,
        "holdout_access": False,
        "training_sample": "alternate dates (day_id % 2 == 0), fixed hash up to 1024 stocks/date",
        "validation_scope": "full validation year (purged + 6d embargo)",
        "rss_gib": round(rss_gib(), 3),
        **row,
    }
    with ATTEMPTS_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=str, allow_nan=True, ensure_ascii=False) + "\n")


def split_masks_train_valid(
    df: pl.DataFrame,
    fold_year: int,
    embargo: int = 6,
) -> tuple[np.ndarray, np.ndarray]:
    """Reuse benchmark.split_masks without ever reading rows from `fold_year` or later.

    Because `day_id` is a contiguous trading-day index, the first `day_id` of `fold_year`
    is `max(day_id[year == fold_year - 1]) + 1`. Appending a single synthetic boundary row
    allows calling `benchmark.split_masks` verbatim while maintaining zero test-year access.
    """
    max_dt = df["date"].max()
    if max_dt is not None and max_dt >= dt.date(fold_year, 1, 1):
        raise ValueError(f"Data for fold {fold_year} contains date >= {fold_year}-01-01: {max_dt}")
    if max_dt is not None and max_dt >= HOLDOUT_START:
        raise ValueError(f"Data violates holdout boundary: {max_dt}")

    va_days = df.filter(pl.col("date").dt.year() == (fold_year - 1))["day_id"].to_numpy()
    if len(va_days) == 0:
        raise ValueError(f"No validation rows for year {fold_year - 1}")
    next_day_id = int(va_days.max()) + 1

    boundary = pl.DataFrame(
        {
            "date": [dt.date(fold_year, 1, 2)],
            "day_id": [next_day_id],
            "label_end": [next_day_id + 6],
        },
        schema={
            "date": df.schema["date"],
            "day_id": df.schema["day_id"],
            "label_end": df.schema["label_end"],
        },
    )
    keys = pl.concat([df.select("date", "day_id", "label_end"), boundary], how="vertical")
    tr, va, _ = _benchmark_split_masks(keys, fold_year, embargo=embargo)
    n = len(df)
    return tr[:n], va[:n]


def prepare_caches() -> dict[str, Path]:
    """Build and cache strictly pre-2025 base features, Shenwan PIT, PCA/OU, and CB edge."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    disk_check()

    # 1. Shenwan PIT industry parquet under research_reframe/data/
    if not SW_PIT_PARQUET.exists():
        build_sw_pit_parquet()

    base_cache = CACHE_DIR / "base_panel_2020_2024.parquet"
    pca_cache = CACHE_DIR / "pca_ou_2020_2024.parquet"
    cb_cache = CACHE_DIR / "cb_edge_2020_2024.parquet"

    if not base_cache.exists():
        t0 = time.perf_counter()
        cols = list(
            dict.fromkeys(
                [
                    "symbol",
                    "date",
                    "day_id",
                    "label_end",
                    "bars",
                    "amount",
                    "open",
                    "close",
                    "factor",
                    "size_group",
                    "log_amount",
                    "rv",
                    "hold_resid5",
                    *CLASSIC,
                ]
            )
        )
        src = (
            public_scan(OUT / "data" / "panel.parquet")
            .filter(pl.col("date") <= pl.lit(MAX_ALLOWED_DATE))
            .select(cols)
            .collect(engine="streaming")
        )
        assert src["date"].max() <= MAX_ALLOWED_DATE
        # Compute 54 causal L3 filters (purely backward rolling/EMA within each symbol)
        filt = add_filters(src.select("symbol", "date", "ret1", "log_amount", "rv"))
        # Preserve exact sort order of add_filters (KEY=['symbol','date']) and align src
        src = src.sort(["symbol", "date"])
        assert src["symbol"].equals(filt["symbol"]) and src["date"].equals(filt["date"])
        sw = attach_sw_l1_pit(src.select("symbol", "date"), parquet_path=SW_PIT_PARQUET)
        full = pl.concat([src, filt.select(FILTERS), sw.select("sw_l1")], how="horizontal")
        full.write_parquet(base_cache, compression="zstd")
        print(
            f"[CACHE] base_panel_2020_2024.parquet: {len(full):,} rows, {len(full.columns)} cols, "
            f"{time.perf_counter()-t0:.1f}s, RSS={rss_gib():.2f} GiB",
            flush=True,
        )
        del src, filt, sw, full
        gc.collect()

    if not pca_cache.exists():
        t0 = time.perf_counter()
        ret_df = (
            pl.scan_parquet(base_cache)
            .filter(pl.col("date") <= pl.lit(MAX_ALLOWED_DATE))
            .select("symbol", "date", "ret1", "bars", "amount")
            .collect(engine="streaming")
        )
        # Only feed finite returns on contemporaneous quality rows into PCA
        ret_df = ret_df.with_columns(
            pl.when((pl.col("bars") >= 200) & (pl.col("amount") > 0) & pl.col("ret1").is_finite())
            .then(pl.col("ret1"))
            .otherwise(None)
            .alias("ret1")
        ).select("symbol", "date", "ret1")
        pca_df = compute_pca_ou_panel(ret_df, ks=PCA_KS, pca_window=252, resid_window=60)
        pca_df.write_parquet(pca_cache, compression="zstd")
        print(
            f"[CACHE] pca_ou_2020_2024.parquet: {len(pca_df):,} rows, {len(pca_df.columns)} cols, "
            f"{time.perf_counter()-t0:.1f}s, RSS={rss_gib():.2f} GiB",
            flush=True,
        )
        del ret_df, pca_df
        gc.collect()

    if not cb_cache.exists():
        t0 = time.perf_counter()
        cb_stock = load_cb_stock_table(max_date=MAX_ALLOWED_DATE)
        panel_ret = (
            pl.scan_parquet(base_cache)
            .filter(pl.col("date") <= pl.lit(MAX_ALLOWED_DATE))
            .select("symbol", "date", "ret1", "ret5")
            .collect(engine="streaming")
        )
        cb_df = attach_cb_edge_features(panel_ret, cb_stock)
        cb_df.write_parquet(cb_cache, compression="zstd")
        exists_cnt = int((cb_df["cb_exists"] > 0.5).sum())
        print(
            f"[CACHE] cb_edge_2020_2024.parquet: {len(cb_df):,} rows, cb_exists={exists_cnt:,} "
            f"({exists_cnt/len(cb_df)*100:.2f}%), {time.perf_counter()-t0:.1f}s, RSS={rss_gib():.2f} GiB",
            flush=True,
        )
        del cb_stock, panel_ret, cb_df
        gc.collect()

    disk_check()
    return dict(base=base_cache, pca=pca_cache, cb=cb_cache)


def _fit_one_group_fold(
    group: str,
    fold_year: int,
    xtr: np.ndarray,
    xv: np.ndarray,
    y_train: np.ndarray,
    y_valid: np.ndarray,
    raw_valid: np.ndarray,
    day_valid: np.ndarray,
    ex_mask_valid: np.ndarray,
    feature_names: list[str],
    sample_weight: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run the exact frozen 4-point L3Rank LightGBM grid on (xtr, xv) and log every run."""
    disk_check()
    # Training-period frozen median imputation (matches ranking_v2.impute)
    med = impute(xtr, xv, np.empty((0, xtr.shape[1]), dtype=np.float32))
    del med

    start_all = time.perf_counter()
    best: tuple[float, np.ndarray, dict[str, Any], int, dict[str, Any]] | None = None
    trial_logs: list[dict[str, Any]] = []

    for params in GRID:
        t0 = time.perf_counter()
        base_log = dict(
            fold=fold_year,
            validation_year=fold_year - 1,
            group=group,
            target="hold_resid5",
            objective="regression",
            target_transform="rank",
            params=params,
            n_features=len(feature_names),
            train_rows=int(len(xtr)),
            valid_rows=int(len(xv)),
            weighted=sample_weight is not None,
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
            fit_kwargs: dict[str, Any] = dict(
                eval_set=[(xv, y_valid)],
                eval_metric="l2",
                callbacks=[early_stopping(PATIENCE, first_metric_only=True, verbose=False), log_evaluation(0)],
            )
            if sample_weight is not None:
                fit_kwargs["sample_weight"] = sample_weight
            model.fit(xtr, y_train, **fit_kwargs)
            pv = model.predict(xv).astype(np.float32)
            best_iter = int(model.best_iteration_)

            d_all = daily_ic(day_valid, pv, raw_valid)
            d_ex = daily_ic(day_valid[ex_mask_valid], pv[ex_mask_valid], raw_valid[ex_mask_valid])
            val_all = float(d_all["ic"].mean()) if len(d_all) else float("nan")
            val_ex = float(d_ex["ic"].mean()) if len(d_ex) else float("nan")
            score = val_all if np.isfinite(val_all) else -1.0
            secs = time.perf_counter() - t0

            t_rec = dict(
                params=params,
                validation_rankic_all=val_all,
                validation_rankic_ex=val_ex,
                best_iteration=best_iter,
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
                    "seconds": secs,
                    "full_params": model.get_params(),
                }
            )
            if best is None or score > best[0]:
                best = (score, pv, params, best_iter, dict(val_all=val_all, val_ex=val_ex))
            del model
            gc.collect()
        except Exception:
            log_attempt({**base_log, "status": "failed", "seconds": time.perf_counter() - t0, "error": traceback.format_exc()})
            raise

    assert best is not None
    score, best_pred, best_params, best_iter, best_ics = best
    total_secs = time.perf_counter() - start_all
    meta = dict(
        fold=fold_year,
        validation_year=fold_year - 1,
        group=group,
        n_features=len(feature_names),
        selected_params=best_params,
        best_iteration=best_iter,
        validation_rankic_all=best_ics["val_all"],
        validation_rankic_ex=best_ics["val_ex"],
        train_rows=int(len(xtr)),
        valid_rows=int(len(xv)),
        seconds=total_secs,
        trials=trial_logs,
    )
    log_attempt({**meta, "status": "selected"})
    print(
        f"[E0'] fold={fold_year} (val={fold_year-1}) group={group:<7s} P={len(feature_names):3d} "
        f"IC_all={best_ics['val_all']:.5f} IC_ex={best_ics['val_ex']:.5f} "
        f"params={best_params} trees={best_iter:3d} {total_secs:.1f}s RSS={rss_gib():.2f}G",
        flush=True,
    )
    return best_pred, meta


def _extract_fold_matrices_streaming(
    caches: dict[str, Path],
    fold_year: int,
    group: str,
    it: np.ndarray,
    iv: np.ndarray,
    n_total: int,
    pca_cols: list[str],
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Stream year-by-year from caches directly into pre-allocated (xtr, xv) float32 arrays.

    Never holds the full multi-year panel alongside (xtr, xv), keeping peak RSS < 2.8 GiB.
    """
    from .features import c1_feature_names, compute_cs_features_chunk

    if group == "C0":
        feat_names = list(BASE_74)
        extra_cols: list[str] = []
        extra_cache: Path | None = None
    elif group in ("C1", "C4", "NegCtrl"):
        feat_names = c1_feature_names(BASE_74, CORE_22)
        extra_cols = []
        extra_cache = None
    elif group == "C2":
        feat_names = c1_feature_names(BASE_74, CORE_22) + list(pca_cols)
        extra_cols = list(pca_cols)
        extra_cache = caches["pca"]
    elif group == "C3":
        feat_names = c1_feature_names(BASE_74, CORE_22) + list(CB_FEATURE_NAMES)
        extra_cols = list(CB_FEATURE_NAMES)
        extra_cache = caches["cb"]
    else:
        raise ValueError(f"Unknown group: {group}")

    n_feat = len(feat_names)
    n_base = len(BASE_74)
    n_extra = len(extra_cols)
    n_cs = n_feat - n_base - n_extra

    xtr = np.empty((len(it), n_feat), dtype=np.float32)
    xv = np.empty((len(iv), n_feat), dtype=np.float32)

    tr_pos = np.full(n_total, -1, dtype=np.int32)
    tr_pos[it] = np.arange(len(it), dtype=np.int32)
    va_pos = np.full(n_total, -1, dtype=np.int32)
    va_pos[iv] = np.arange(len(iv), dtype=np.int32)

    max_fold_date = dt.date(fold_year - 1, 12, 31)
    # Row-index mapping aligns strictly with the row order of base cache filtered <= max_fold_date
    base_years = (
        pl.scan_parquet(caches["base"])
        .filter(pl.col("date") <= pl.lit(max_fold_date))
        .select(pl.col("date").dt.year().alias("yr"))
        .collect(engine="streaming")["yr"]
        .to_numpy()
    )
    assert len(base_years) == n_total

    base_needed = list(
        dict.fromkeys(
            ["date", "bars", "amount", "sw_l1", "size_group", *BASE_74, *CORE_22]
            if group != "C0"
            else ["date", *BASE_74]
        )
    )

    for yr in range(2020, fold_year):
        yr_idx = np.flatnonzero(base_years == yr)
        if len(yr_idx) == 0:
            continue
        tp = tr_pos[yr_idx]
        vp = va_pos[yr_idx]
        has_tr = bool(np.any(tp >= 0))
        has_va = bool(np.any(vp >= 0))
        if not has_tr and not has_va:
            continue

        chunk = (
            pl.scan_parquet(caches["base"])
            .filter(pl.col("date").dt.year() == yr)
            .select(base_needed)
            .collect(engine="streaming")
        )
        assert len(chunk) == len(yr_idx)

        extra_chunk: pl.DataFrame | None = None
        if extra_cache is not None:
            extra_chunk = (
                pl.scan_parquet(extra_cache)
                .filter(pl.col("date").dt.year() == yr)
                .select(extra_cols)
                .collect(engine="streaming")
            )
            assert len(extra_chunk) == len(yr_idx)

        cs_chunk = (
            compute_cs_features_chunk(chunk, base_cols=BASE_74, group_cols=CORE_22)
            if group != "C0"
            else None
        )

        for has_sel, pos_arr, target_mat in ((has_tr, tp, xtr), (has_va, vp, xv)):
            if not has_sel:
                continue
            loc = np.flatnonzero(pos_arr >= 0)
            dst = pos_arr[loc]
            target_mat[dst, :n_base] = chunk.select(BASE_74)[loc].to_numpy().astype(np.float32, copy=False)
            if cs_chunk is not None:
                target_mat[dst, n_base : n_base + n_cs] = cs_chunk[loc].to_numpy().astype(np.float32, copy=False)
            if extra_chunk is not None:
                target_mat[dst, n_base + n_cs :] = extra_chunk[loc].to_numpy().astype(np.float32, copy=False)

        del chunk, cs_chunk, extra_chunk
        gc.collect()

    del base_years, tr_pos, va_pos
    gc.collect()
    return xtr, xv, feat_names


def run_all_experiments() -> dict[str, Any]:
    """Run all groups (C0-C4 + NegCtrl) across folds 2023/2024/2025, plus E0'-A audit."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)

    caches = prepare_caches()

    # Run E0'-A exploratory audit (reuse if already written)
    e0a_path = RESULTS_DIR / "e0a_audit.json"
    if e0a_path.exists():
        print("[E0'-A] Reusing existing e0a_audit.json", flush=True)
        e0a_result = json.loads(e0a_path.read_text(encoding="utf-8"))
    else:
        print("[E0'-A] Running exploratory audit on fold 2025...", flush=True)
        e0a_result = run_e0a_audit(e0a_path)

    fold_metas: list[dict[str, Any]] = []
    pca_cols = pca_feature_names(PCA_KS)

    for fold_year in FOLDS:
        max_fold_date = dt.date(fold_year - 1, 12, 31)
        print(f"\n=== Fold {fold_year} (train <= {fold_year-2}, valid = {fold_year-1}) ===", flush=True)

        # Load ONLY lightweight key/label/execution columns (~180 MB) to build masks & targets
        meta_df = (
            pl.scan_parquet(caches["base"])
            .filter(pl.col("date") <= pl.lit(max_fold_date))
            .select("symbol", "date", "day_id", "label_end", "bars", "amount", "open", "close", "factor", "hold_resid5")
            .collect(engine="streaming")
        )
        assert meta_df["date"].max() <= max_fold_date
        n_total = len(meta_df)

        # Exact split masks & sampling matching ranking_v2.py
        tr_raw, va = split_masks_train_valid(meta_df, fold_year, embargo=6)
        days = meta_df["day_id"].to_numpy()
        tr = tr_raw & (days % 2 == 0)
        quality = (meta_df["bars"].to_numpy() >= 200) & (meta_df["amount"].to_numpy() > 0)
        hashes = meta_df.select(pl.struct("date", "symbol").hash(seed=SEED)).to_series().to_numpy()

        raw = meta_df["hold_resid5"].to_numpy()
        rank = cross_rank(days, raw, quality)
        eligible = quality & np.isfinite(raw)

        it = sample_rows(days, hashes, tr & eligible, cap=CAP)
        iv = np.flatnonzero(va & eligible)
        iv = iv[np.argsort(days[iv], kind="stable")]

        # Execution eligibility mask (ex_open_limit) for validation rows (uses only <= max_fold_date)
        va_keys = meta_df.select("symbol", "date", "day_id")[iv]
        ex_mask_valid = execution_mask(
            va_keys,
            meta_df.select("symbol", "date", "day_id", "open", "close", "factor"),
        )
        raw_valid = raw[iv].astype(np.float64)
        y_train_base = rank[it].astype(np.float32)
        y_valid = rank[iv].astype(np.float32)
        day_valid = days[iv]
        day_train = days[it]
        dates_train = meta_df["date"].to_numpy()[it]

        del meta_df, tr_raw, va, days, tr, quality, hashes, raw, rank, eligible
        gc.collect()

        print(
            f"[FOLD {fold_year}] train_rows={len(it):,}, valid_rows={len(iv):,}, "
            f"valid_ex_rows={int(ex_mask_valid.sum()):,} ({ex_mask_valid.mean()*100:.2f}%), "
            f"valid_days={len(np.unique(day_valid))}, RSS={rss_gib():.2f} GiB",
            flush=True,
        )

        # Save validation reference frame (keys, truth, ex_open_limit) once per fold
        val_ref_path = PRED_DIR / f"fold{fold_year}_valid_ref.parquet"
        va_keys.with_columns(
            pl.Series("truth", raw_valid, dtype=pl.Float32),
            pl.Series("ex_open_limit", ex_mask_valid, dtype=pl.Boolean),
        ).write_parquet(val_ref_path, compression="zstd")

        for group in GROUPS:
            pred_file = PRED_DIR / f"fold{fold_year}_{group}.parquet"
            meta_file = PRED_DIR / f"fold{fold_year}_{group}.json"
            if pred_file.exists() and meta_file.exists():
                print(f"[SKIP] fold={fold_year} group={group} already exists", flush=True)
                fold_metas.append(json.loads(meta_file.read_text(encoding="utf-8")))
                continue

            xtr, xv, feat_names = _extract_fold_matrices_streaming(
                caches=caches,
                fold_year=fold_year,
                group=group,
                it=it,
                iv=iv,
                n_total=n_total,
                pca_cols=pca_cols,
            )

            sw_vec: np.ndarray | None = None
            y_tr = y_train_base
            if group == "C4":
                sw_vec = time_decay_weights(dates_train, half_life_days=HALF_LIFE_DAYS, normalize_mean=True)
            elif group == "NegCtrl":
                y_tr = shuffle_labels_within_day(day_train, y_train_base, seed=SEED + fold_year * 100 + 99)

            preds, meta = _fit_one_group_fold(
                group=group,
                fold_year=fold_year,
                xtr=xtr,
                xv=xv,
                y_train=y_tr,
                y_valid=y_valid,
                raw_valid=raw_valid,
                day_valid=day_valid,
                ex_mask_valid=ex_mask_valid,
                feature_names=feat_names,
                sample_weight=sw_vec,
            )
            va_keys.with_columns(pl.Series("prediction", preds, dtype=pl.Float32)).write_parquet(
                pred_file, compression="zstd"
            )
            meta_file.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            fold_metas.append(meta)

            del xtr, xv, preds, sw_vec
            gc.collect()

    summary = evaluate_pooled_results(fold_metas, e0a_result)
    write_report(summary)
    return summary


def evaluate_pooled_results(
    fold_metas: list[dict[str, Any]],
    e0a_result: dict[str, Any],
) -> dict[str, Any]:
    """Compute pooled 3-fold daily ICs, paired HAC6, Holm (4x2), TOST, and NegCtrl check."""
    # Load daily IC series for every group & measure pooled over folds 2023/2024/2025
    daily_ics: dict[tuple[str, str], pl.DataFrame] = {}
    by_fold_ics: dict[tuple[str, str, int], dict[str, Any]] = {}

    for group in GROUPS:
        for measure in MEASURES:
            parts: list[pl.DataFrame] = []
            for fold_year in FOLDS:
                ref = pl.read_parquet(PRED_DIR / f"fold{fold_year}_valid_ref.parquet")
                pred = pl.read_parquet(PRED_DIR / f"fold{fold_year}_{group}.parquet")
                assert ref["symbol"].equals(pred["symbol"]) and ref["date"].equals(pred["date"])
                z = ref.with_columns(pred["prediction"])
                if measure == "ex_open_limit":
                    z = z.filter(pl.col("ex_open_limit"))
                di = daily_ic(z["day_id"].to_numpy(), z["prediction"].to_numpy(), z["truth"].to_numpy())
                # Attach calendar date and fold
                dmap = z.select("day_id", "date").unique()
                di = di.join(dmap, left_on="day", right_on="day_id", how="left").with_columns(
                    pl.lit(fold_year).alias("fold"), pl.lit(fold_year - 1).alias("val_year")
                ).sort("day")
                parts.append(di)
                by_fold_ics[(group, measure, fold_year)] = hac_stats(di["ic"].to_numpy(), lags=DEFAULT_LAGS)
            pooled = pl.concat(parts, how="vertical").sort("day")
            # Sanity: no duplicate validation trading days across folds 2023/2024/2025
            assert pooled["day"].n_unique() == len(pooled), f"Overlapping validation days for {group}/{measure}"
            daily_ics[(group, measure)] = pooled

    # Group marginal stats
    group_stats: dict[str, dict[str, Any]] = {}
    for group in GROUPS:
        group_stats[group] = {}
        for measure in MEASURES:
            st = hac_stats(daily_ics[(group, measure)]["ic"].to_numpy(), lags=DEFAULT_LAGS)
            group_stats[group][measure] = {
                **st,
                "by_fold": {
                    str(f): by_fold_ics[(group, measure, f)] for f in FOLDS
                },
            }

    # Pre-registered 4 comparisons x 2 measures = 8 tests for Holm
    comp_rows: list[dict[str, Any]] = []
    for high, low in PRIMARY_COMPARISONS:
        for measure in MEASURES:
            cmp = paired_comparison(
                daily_ics[(high, measure)],
                daily_ics[(low, measure)],
                key_col="day",
                lags=DEFAULT_LAGS,
                eq_bound=DEFAULT_EQ_BOUND,
            )
            by_fold_delta = {}
            for fold_year in FOLDS:
                da = daily_ics[(high, measure)].filter(pl.col("fold") == fold_year)
                db = daily_ics[(low, measure)].filter(pl.col("fold") == fold_year)
                by_fold_delta[str(fold_year)] = paired_comparison(
                    da, db, key_col="day", lags=DEFAULT_LAGS, eq_bound=DEFAULT_EQ_BOUND
                )
            comp_rows.append(
                dict(
                    group=high,
                    baseline=low,
                    comparison=f"{high} - {low}",
                    measure=measure,
                    **cmp,
                    by_fold=by_fold_delta,
                )
            )

    # Apply Holm across all 8 tests (4 comparisons x 2 measures)
    holm_ps = holm_adjust([r["p_two_sided"] for r in comp_rows])
    for r, hp in zip(comp_rows, holm_ps):
        r["holm_p"] = hp
        r["tost_conclusion"] = tost_conclusion(
            r["delta"], hp, r["tost_p"], alpha=0.05, eq_bound=DEFAULT_EQ_BOUND
        )

    # Negative control check: |IC| < 2 * SE on both measures
    neg_check = {}
    for measure in MEASURES:
        st = group_stats["NegCtrl"][measure]
        passed = bool(np.isfinite(st["mean"]) and np.isfinite(st["se"]) and abs(st["mean"]) < 2.0 * st["se"])
        neg_check[measure] = {
            **st,
            "abs_ic_lt_2se": passed,
            "ratio_ic_to_se": float(abs(st["mean"]) / st["se"]) if st["se"] > 0 else float("nan"),
        }

    # Baseline transition check: does C1 significantly beat C0?
    c1_vs_c0 = {r["measure"]: r for r in comp_rows if r["comparison"] == "C1 - C0"}
    c1_replaces_c0 = bool(
        c1_vs_c0["ex_open_limit"]["delta"] > 0
        and c1_vs_c0["ex_open_limit"]["holm_p"] < 0.05
        and c1_vs_c0["all"]["delta"] > 0
        and c1_vs_c0["all"]["holm_p"] < 0.05
    )

    summary = dict(
        protocol="L5_ROUND1_SYNTHESIS.md §3 (Stage E0', CPU-only)",
        folds=list(FOLDS),
        validation_years=[f - 1 for f in FOLDS],
        test_access=False,
        holdout_access=False,
        eq_bound=DEFAULT_EQ_BOUND,
        hac_lags=DEFAULT_LAGS,
        holm_family_size=len(comp_rows),
        group_stats=group_stats,
        comparisons=comp_rows,
        negative_control=neg_check,
        c1_replaces_c0=c1_replaces_c0,
        fold_training_meta=fold_metas,
        e0a_exploratory_audit=e0a_result,
    )

    # Save pooled daily IC table for downstream inspection
    ic_frames = []
    for (g, m), df_ic in daily_ics.items():
        ic_frames.append(df_ic.with_columns(pl.lit(g).alias("group"), pl.lit(m).alias("measure")))
    pl.concat(ic_frames, how="vertical").write_parquet(RESULTS_DIR / "pooled_daily_ic.parquet", compression="zstd")
    (RESULTS_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def write_report(summary: dict[str, Any], path: Path | str | None = None) -> Path:
    """Write D:\\quant\\research_reframe\\l5\\e0\\REPORT.md following deliverable structure."""
    out = Path(path or (E0_DIR / "REPORT.md"))
    gs = summary["group_stats"]
    cmp_map = {(r["group"], r["measure"]): r for r in summary["comparisons"]}

    lines: list[str] = [
        "# L5 Stage E0′ Report (CPU-Only Strong Baselines & Cheap Hypotheses)",
        "",
        f"- **Protocol:** `L5_ROUND1_SYNTHESIS.md` §3 (frozen pre-registration; CPU-only).",
        f"- **Folds & Validation:** folds `{summary['folds']}` validating on years `{summary['validation_years']}` "
        f"(**{gs['C0']['all']['days']}** pooled trading days; **zero** test-year or `>= 2026-10-01` holdout access).",
        f"- **Inference:** Daily paired Newey-West HAC (lags={summary['hac_lags']}), two-sided Holm-Bonferroni across "
        f"**4 comparisons × 2 measures = {summary['holm_family_size']} tests**, TOST equivalence bound **|Δ| < {summary['eq_bound']:.3f}**.",
        "",
        "## 1. Main Results Table (Pooled 2022–2024 Validation)",
        "",
        "| Group | Measure | Mean Daily IC | SE (HAC6) | Comparison | Δ IC | Paired HAC6 t | Holm p | TOST p (|Δ|<0.004) | 90% CI | TOST Conclusion |",
        "|---|---|---:|---:|---|---:|---:|---:|---:|---|---|",
    ]

    for group in ("C0", "C1", "C2", "C3", "C4"):
        for measure in MEASURES:
            st = gs[group][measure]
            if group == "C0":
                lines.append(
                    f"| **{group}** | `{measure}` | {st['mean']:.5f} | {st['se']:.5f} | — (baseline) | — | — | — | — | — | Baseline |"
                )
            else:
                r = cmp_map[(group, measure)]
                lines.append(
                    f"| **{group}** | `{measure}` | {st['mean']:.5f} | {st['se']:.5f} | `{r['comparison']}` | "
                    f"{r['delta']:+.5f} | {r['hac_t']:+.3f} | {r['holm_p']:.4f} | {r['tost_p']:.4f} | "
                    f"[{r['ci90_lo']:+.5f}, {r['ci90_hi']:+.5f}] | {r['tost_conclusion']} |"
                )

    lines += [
        "",
        "### Per-Fold Breakdown (Mean Daily IC & Paired Δ)",
        "",
        "| Group | Measure | Val 2022 (Fold 2023) | Val 2023 (Fold 2024) | Val 2024 (Fold 2025) | Pooled |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for group in ("C0", "C1", "C2", "C3", "C4", "NegCtrl"):
        for measure in MEASURES:
            bf = gs[group][measure]["by_fold"]
            lines.append(
                f"| {group} | `{measure}` | {bf['2023']['mean']:.5f} | {bf['2024']['mean']:.5f} | "
                f"{bf['2025']['mean']:.5f} | {gs[group][measure]['mean']:.5f} |"
            )

    verdict_c1 = (
        "**C1 (`L3_CS`) significantly outperforms C0 on both measures (Holm p < 0.05) and replaces C0 as the new L3 baseline.**"
        if summary["c1_replaces_c0"]
        else "**C1 (`L3_CS`) does NOT significantly outperform C0 on both measures after Holm adjustment; C0 remains the baseline unless architect overrides.**"
    )
    lines += [
        "",
        f"**Baseline decision (`C1 vs C0`):** {verdict_c1}",
        "",
        "---",
        "",
        "## 2. E0′-A Audit (Exploratory / Post-Hoc — Fold 2025 / 2024 Validation Only)",
        "",
        "> **EXPLORATORY (POST-HOC):** This audit is strictly post-hoc and excluded from hypothesis testing. "
        "Only fold 2025 (2024 validation, 224 days) has archived 1M L4 predictions available. "
        "Purpose: explain why 1M L4 has orthogonal IC ≈ 0.052 yet 0.5/0.5 blend gain is only +0.0012 (t = 0.14).",
        "",
    ]

    e0a = summary["e0a_exploratory_audit"]
    for measure in MEASURES:
        r = e0a[measure]
        rd = r["rho_distribution"]
        rv = r["res_var_share_distribution"]
        opt = r["posthoc_optimal_blend"]
        b50 = next(x for x in r["blend_sweep"] if abs(x["w"] - 0.5) < 1e-9)
        lines += [
            f"### Measure: `{measure}` (days={r['days']}, rows={r['rows']:,})",
            "",
            f"- **Single models:** L3 IC = `{r['l3_ic']['mean']:.5f}` (HAC6 t={r['l3_ic']['t']:.2f}), "
            f"1M L4 ensemble IC = `{r['l4_ic']['mean']:.5f}` (HAC6 t={r['l4_ic']['t']:.2f}).",
            f"- **Orthogonal IC (`L4 | L3`):** `{r['orth_ic']['mean']:.5f}` (HAC6 t={r['orth_ic']['t']:.2f}); "
            f"residual-std-weighted orthogonal IC `E[sqrt(1 - rho_t^2) * orth_IC_t]` = `{r['weighted_orth_ic_mean']:.5f}`.",
            f"- **Daily correlation `rho_t = corr(rank(L4), rank(L3))`:** mean=`{rd['mean']:.4f}`, std=`{rd['std']:.4f}`, "
            f"min=`{rd['quantiles']['q00']:.4f}`, q10=`{rd['quantiles']['q10']:.4f}`, q25=`{rd['quantiles']['q25']:.4f}`, "
            f"median=`{rd['quantiles']['q50']:.4f}`, q75=`{rd['quantiles']['q75']:.4f}`, q90=`{rd['quantiles']['q90']:.4f}`, max=`{rd['quantiles']['q100']:.4f}`.",
            f"- **Residual variance share `1 - rho_t^2`:** mean=`{rv['mean']:.4f}`, median=`{rv['quantiles']['q50']:.4f}`, "
            f"q10=`{rv['quantiles']['q10']:.4f}`, q90=`{rv['quantiles']['q90']:.4f}`.",
            f"- **Daily corr(`rho_t`, `orth_IC_t`):** `{r['corr_rho_vs_orth_ic']:+.4f}`.",
            f"- **Pre-registered 50/50 blend (`w=0.50`):** blend IC = `{b50['blend_ic']:.5f}`, Δ vs L3 = `{b50['delta_vs_l3']:+.5f}` (HAC6 t=`{b50['hac6_t']:+.3f}`).",
            f"- **Post-hoc optimal blend upper bound (`w*={opt['w']:.2f}`):** blend IC = `{opt['blend_ic']:.5f}`, "
            f"Δ vs L3 = `{opt['delta_vs_l3']:+.5f}` (HAC6 t=`{opt['hac6_t']:+.3f}`, p=`{opt['p_two_sided']:.4f}`).",
            "",
            "| `rho_t` Quartile | `rho_t` Range | Days | Mean `rho_t` | Mean `1-rho_t^2` | L3 IC | L4 IC | Orth IC | Orth HAC6 t | `sqrt(1-rho^2)*Orth` | 50/50 Blend Δ |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for s in r["strata_by_rho_quartile"]:
            lines.append(
                f"| {s['quartile']} | [{s['rho_lo']:.3f}, {s['rho_hi']:.3f}] | {s['days']} | {s['mean_rho']:.3f} | "
                f"{s['mean_res_var_share']:.3f} | {s['mean_ic_l3']:.5f} | {s['mean_ic_l4']:.5f} | "
                f"{s['mean_orth_ic']:.5f} | {s['orth_hac6_t']:+.2f} | {s['mean_weighted_orth_ic']:.5f} | {s['mean_blend50_delta']:+.5f} |"
            )

        lines += [
            "",
            "Blend weight sweep (exploratory, post-hoc):",
            "",
            "| `w` (L4 weight) | Blend IC | Δ vs L3 | HAC6 t |",
            "|---:|---:|---:|---:|",
        ]
        for row in r["blend_sweep"]:
            if int(round(row["w"] * 100)) in (0, 10, 20, 25, 30, 40, 50, 70, 100):
                lines.append(
                    f"| {row['w']:.2f} | {row['blend_ic']:.5f} | {row['delta_vs_l3']:+.5f} | {row['hac6_t']:+.2f} |"
                )
        lines.append("")

    # Negative control section
    nc = summary["negative_control"]
    lines += [
        "---",
        "",
        "## 3. Negative Control (Within-Day Shuffled Training Labels on C1)",
        "",
        "Requirement (`L5_ROUND1_SYNTHESIS.md` §3): `|IC| < 2 * SE`.",
        "",
        "| Measure | Mean Daily IC | SE (HAC6) | `|IC| / SE` | HAC6 t | Two-Sided p | Pass (`|IC| < 2SE`) |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for measure in MEASURES:
        s = nc[measure]
        lines.append(
            f"| `{measure}` | {s['mean']:+.5f} | {s['se']:.5f} | {s['ratio_ic_to_se']:.3f} | "
            f"{s['t']:+.3f} | {s['p_two_sided']:.4f} | {'PASS' if s['abs_ic_lt_2se'] else 'FAIL'} |"
        )

    # Deviations & implementation notes
    lines += [
        "",
        "---",
        "",
        "## 4. Deviations & Implementation Notes",
        "",
        "1. **C1 (`L3_CS`) group-mean/residual feature subset (memory & redundancy control):** "
        "C1 computes daily cross-sectional ranks for **all 74** L3 features (`74` raw + `74` cs_rank), and computes "
        "market mean/residual, size-group mean/residual, and Shenwan L1 PIT industry mean/residual for the **22 base daily channels** "
        "(`20 CLASSIC + log_amount + rv`, adding `22 × 6 = 132` features, total **280 features**). "
        "Expanding group means & residuals to all 54 derived EMA/diff/z-score filters (`592` features) would have exceeded "
        "the 5 GB process-tree RAM limit (~4.1 GB free RAM on host).",
        "2. **C2 (`k ∈ {5, 15}`) combined into one group:** Both pre-registered values `k=5` and `k=15` (6 features each = 12 features) "
        "are included simultaneously in C2 (`292` features). This avoids post-hoc selection between `k=5` and `k=15` and matches "
        "the pre-registered Holm family of **4 comparisons × 2 measures = 8 tests** literally.",
        "3. **C2 early-2020 PCA warm-up window:** On trading days `t < 251` (2020, used only in fold training), PCA uses an expanding "
        "strictly causal window `[0, t]` once `t + 1 >= 60`; from `t >= 251` onward (all of 2021–2024, including 100% of validation days "
        "in 2022–2024), PCA uses the exact trailing 252-day correlation matrix.",
        "4. **Pure-Python BIFF8 `.xls` parser:** `xlrd` is not installed in `D:\\quant\\.venv`. A stdlib-only OLE2/BIFF8 parser in "
        "`sw_pit.py` parsed `StockClassifyUse_stock.xls` with 0/74 mismatches against `sw_industry30.csv` and exact row/code counts "
        "(12,940 intervals, 5,942 codes). Note from `DATA_GAP_RESOLUTION.md`: `SwClass2021` mapped pre-2021 intervals to 2021 codes; "
        "11,063 stock-days (0.192%) with no interval `start_date <= date` are kept as NULL (never backfilled).",
        "5. **C3 convertible-bond edge aggregation & premium source:** Where an underlying stock has >1 active CB on day `t`, "
        "`cb_premium_pct`, `cb_ret1`, and `cb_ret5` are equal-weighted means across active trading CBs (`close > 0` and `volume > 0`). "
        "Conversion premium comes from `cb_quant_db/data/valuation_audit.parquet` (filtered strictly `<= 2024-12-31`).",
        "6. **C4 time-decay normalization:** Training weights `0.5 ** ((max_train_date - date) / 365.25)` are mean-normalized to `1.0` "
        "so that LightGBM's `reg_lambda=10.0` effective Hessian scale remains identical to unweighted C1.",
        "7. **Test-year boundary isolation:** `split_masks_train_valid` wraps `benchmark.split_masks` with a synthetic 1-row next-year "
        "boundary key (`max_valid_day_id + 1`) so zero rows from any test year (`>= fold_year` or `>= 2025-01-01`) are ever read from disk.",
        "",
    ]

    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    run_all_experiments()
