"""L5 Stage E0'' CPU-only experiment runner (C0 baseline + D1/D2/D3 + negative control + report).

Follows L5_ROUND1_SYNTHESIS.md §6 verbatim:
- Folds: 2023, 2024, 2025 (validating on 2022, 2023, 2024; 672 pooled days).
- Strict data boundary: NEVER reads any row with date >= 2025-01-01 or >= 2026-10-01.
- Baseline C0: reused verbatim from E0' (`l5/e0/results/predictions/fold{2023,2024,2025}_C0.*`)
  after verifying exact alignment of validation keys, truth, execution mask, and row counts.
- New groups (all compared against C0):
  - D1 = C0 + convertible-bond daily edges (same 4 causal features as C3 -> 78 features).
  - D2 = C0 + exponential time-decay weights (1-year half-life = 365.25d, mean-normalized -> 74 features).
  - D3 = C0 + quarterly rolling retrain within each validation year (expanding window up to
         `label_end < q_start_day - 6`, even-day subsample + 1024 stocks/day cap, C0 fold
         hyperparameters, boosting rounds fixed to C0's fold `best_iteration` with NO
         early stopping on validation-quarter data).
  - NegCtrl = C0 with training labels deterministically shuffled within each trading day
              (requires |IC| < 2 * SE on both measures).
- Pre-registered inference:
  - 3 comparisons (D1-C0, D2-C0, D3-C0) x 2 measures (`ex_open_limit`, `all`) = 6 tests
  - Daily paired Newey-West HAC (lags=6), two-sided Holm-Bonferroni adjustment
  - TOST equivalence test with bound 0.004
- Logging: every training fit logged to `research_log/attempts.jsonl`.
"""
from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import datetime as dt
import gc
import json
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import psutil
from lightgbm import LGBMRegressor, early_stopping, log_evaluation

from ...dataset import CLASSIC, FILTERS, KEY, OUT, SCALES, disk_check
from ...l4.access import HOLDOUT_START, public_scan
from ...l4.grid_metrics import execution_mask
from ...ranking_v2 import CAP, SEED, cross_rank, daily_ic, impute, sample_rows
from ..e0.cb_edge import CB_FEATURE_NAMES, attach_cb_edge_features, load_cb_stock_table
from ..e0.features import BASE_74
from ..e0.runner import (
    FOLDS,
    GRID,
    HALF_LIFE_DAYS,
    LGBM_THREADS,
    MAX_ALLOWED_DATE,
    MAX_TREES,
    MEASURES,
    PATIENCE,
    split_masks_train_valid,
)
from ..e0.stats import (
    DEFAULT_EQ_BOUND,
    DEFAULT_LAGS,
    hac_stats,
    holm_adjust,
    paired_comparison,
    shuffle_labels_within_day,
    time_decay_weights,
    tost_conclusion,
)
from .rolling import DEFAULT_EMBARGO, build_quarter_retrain_plan, fit_predict_rolling_d3

E0_DIR = OUT / "l5" / "e0"
E0_CACHE_DIR = E0_DIR / "cache"
E0_PRED_DIR = E0_DIR / "results" / "predictions"

E0B_DIR = OUT / "l5" / "e0b"
RESULTS_DIR = E0B_DIR / "results"
PRED_DIR = RESULTS_DIR / "predictions"
ATTEMPTS_PATH = OUT / "research_log" / "attempts.jsonl"

EVAL_GROUPS = ("C0", "D1", "D2", "D3", "NegCtrl")
NEW_GROUPS = ("D1", "D2", "D3", "NegCtrl")
PRIMARY_COMPARISONS = (("D1", "C0"), ("D2", "C0"), ("D3", "C0"))

_PROC = psutil.Process()
_PEAK_RSS_GIB = 0.0


def rss_gib() -> float:
    global _PEAK_RSS_GIB
    val = _PROC.memory_info().rss / (2**30)
    if val > _PEAK_RSS_GIB:
        _PEAK_RSS_GIB = val
    return val


def log_attempt(row: dict[str, Any]) -> None:
    """Append a structured JSONL record to research_log/attempts.jsonl."""
    record = {
        "trial_family": "l5_e0_double_prime",
        "scope": "l5_e0b",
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


def compute_single_channel_filters(df: pl.DataFrame, channel: str) -> pl.DataFrame:
    """Compute the 18 causal filters for one channel (`ret1`, `log_amount`, or `rv`).

    Produces bit-for-bit identical Float32 outputs to `dataset.add_filters` while holding
    only 1/3 of the filter columns in memory at once. Input `df` must already be sorted
    by `KEY = ['symbol', 'date']`.
    """
    out = df.select("symbol", "date", channel)
    cols: list[str] = []
    for n in SCALES:
        mean = pl.col(channel).rolling_mean(n, min_samples=n).over("symbol")
        std = pl.col(channel).rolling_std(n, min_samples=n).over("symbol")
        ema = pl.col(channel).ewm_mean(
            span=n, adjust=False, min_samples=n, ignore_nulls=False
        ).over("symbol")
        fast = pl.col(channel).ewm_mean(
            span=max(1, n // 2), adjust=False, min_samples=n, ignore_nulls=False
        ).over("symbol")
        c_ema = f"{channel}_ema{n}"
        c_diff = f"{channel}_diff{n}"
        c_z = f"{channel}_z{n}"
        out = out.with_columns(
            ema.alias(c_ema),
            (fast - ema).alias(c_diff),
            ((pl.col(channel) - mean) / (std + 1e-8)).alias(c_z),
        )
        cols.extend([c_ema, c_diff, c_z])
    return out.select([pl.col(c).cast(pl.Float32) for c in cols])


def _extract_compact_base_and_cb(
    max_fold_date: dt.date,
    needed_idx: np.ndarray,
    expected_symbols: pl.Series,
    expected_dates: pl.Series,
) -> tuple[np.ndarray, np.ndarray]:
    """Build compact `(len(needed_idx), 74)` BASE_74 and `(len(needed_idx), 4)` CB matrices.

    Reads strictly `date <= max_fold_date` (never reads test years or holdout), computes
    L3 filters one channel at a time, and slices directly into compact float32 buffers to
    keep process-tree RSS well under 3 GiB with zero large disk caches.
    """
    if max_fold_date > MAX_ALLOWED_DATE or max_fold_date >= HOLDOUT_START:
        raise ValueError(f"max_fold_date {max_fold_date} violates strict pre-2025 boundary")

    panel_path = OUT / "data" / "panel.parquet"
    n_needed = len(needed_idx)
    x_base = np.empty((n_needed, len(BASE_74)), dtype=np.float32)

    col_to_pos = {name: j for j, name in enumerate(BASE_74)}
    n_expected = len(expected_symbols)

    # 1. Load 20 CLASSIC features
    classic_df = (
        public_scan(panel_path)
        .filter(pl.col("date") <= pl.lit(max_fold_date))
        .select(["symbol", "date", *CLASSIC])
        .sort(KEY)
        .collect(engine="streaming")
    )
    assert len(classic_df) == n_expected
    assert classic_df["symbol"].equals(expected_symbols) and classic_df["date"].equals(expected_dates)
    classic_sub = classic_df.select(CLASSIC)[needed_idx].to_numpy().astype(np.float32, copy=False)
    for j, col in enumerate(CLASSIC):
        x_base[:, col_to_pos[col]] = classic_sub[:, j]
    del classic_df, classic_sub
    gc.collect()

    # 2. Compute 54 L3 filters one channel at a time (18 cols each)
    for channel in ("ret1", "log_amount", "rv"):
        ch_df = (
            public_scan(panel_path)
            .filter(pl.col("date") <= pl.lit(max_fold_date))
            .select(["symbol", "date", channel])
            .sort(KEY)
            .collect(engine="streaming")
        )
        assert len(ch_df) == n_expected
        flt = compute_single_channel_filters(ch_df, channel)
        del ch_df
        flt_sub = flt[needed_idx]
        arr = flt_sub.to_numpy().astype(np.float32, copy=False)
        for j, col in enumerate(flt.columns):
            x_base[:, col_to_pos[col]] = arr[:, j]
        del flt, flt_sub, arr
        gc.collect()

    # 3. Load causal CB daily edge features (reuse E0' cache if present, else compute causally)
    cb_cache = E0_CACHE_DIR / "cb_edge_2020_2024.parquet"
    if cb_cache.exists():
        cb_df = (
            pl.scan_parquet(cb_cache)
            .filter(pl.col("date") <= pl.lit(max_fold_date))
            .select(["symbol", "date", *CB_FEATURE_NAMES])
            .sort(KEY)
            .collect(engine="streaming")
        )
        assert len(cb_df) == n_expected
        assert cb_df["symbol"].equals(expected_symbols) and cb_df["date"].equals(expected_dates)
    else:
        cb_stock = load_cb_stock_table(max_date=MAX_ALLOWED_DATE)
        ret_df = (
            public_scan(panel_path)
            .filter(pl.col("date") <= pl.lit(max_fold_date))
            .select(["symbol", "date", "ret1", "ret5"])
            .sort(KEY)
            .collect(engine="streaming")
        )
        cb_df = attach_cb_edge_features(ret_df, cb_stock)
        del cb_stock, ret_df
        assert cb_df["symbol"].equals(expected_symbols) and cb_df["date"].equals(expected_dates)

    x_cb = cb_df.select(CB_FEATURE_NAMES)[needed_idx].to_numpy().astype(np.float32, copy=False).copy()
    del cb_df
    gc.collect()

    return x_base, x_cb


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
            log_attempt(
                {**base_log, "status": "failed", "seconds": time.perf_counter() - t0, "error": traceback.format_exc()}
            )
            raise

    assert best is not None
    _, best_pred, best_params, best_iter, best_ics = best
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
        f"[E0''] fold={fold_year} (val={fold_year-1}) group={group:<7s} P={len(feature_names):3d} "
        f"IC_all={best_ics['val_all']:.5f} IC_ex={best_ics['val_ex']:.5f} "
        f"params={best_params} trees={best_iter:3d} {total_secs:.1f}s RSS={rss_gib():.2f}G",
        flush=True,
    )
    return best_pred, meta


def _load_and_verify_e0_c0(
    fold_year: int,
    va_keys: pl.DataFrame,
    raw_valid: np.ndarray,
    ex_mask_valid: np.ndarray,
    expected_train_rows: int,
    expected_valid_rows: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Load frozen E0' C0 predictions & metadata and assert exact alignment with current fold."""
    ref_path = E0_PRED_DIR / f"fold{fold_year}_valid_ref.parquet"
    c0_pred_path = E0_PRED_DIR / f"fold{fold_year}_C0.parquet"
    c0_meta_path = E0_PRED_DIR / f"fold{fold_year}_C0.json"
    for p in (ref_path, c0_pred_path, c0_meta_path):
        if not p.exists():
            raise FileNotFoundError(f"Required E0' C0 artifact missing: {p}")

    e0_ref = pl.read_parquet(ref_path)
    if not (
        e0_ref["symbol"].equals(va_keys["symbol"])
        and e0_ref["date"].equals(va_keys["date"])
        and e0_ref["day_id"].equals(va_keys["day_id"])
    ):
        raise ValueError(f"Validation key mismatch between E0' and E0'' on fold {fold_year}")
    if not np.allclose(e0_ref["truth"].to_numpy(), raw_valid.astype(np.float32), rtol=0.0, atol=1e-7, equal_nan=True):
        raise ValueError(f"Validation truth mismatch between E0' and E0'' on fold {fold_year}")
    if not np.array_equal(e0_ref["ex_open_limit"].to_numpy(), ex_mask_valid):
        raise ValueError(f"Validation ex_open_limit mask mismatch between E0' and E0'' on fold {fold_year}")

    c0_meta = json.loads(c0_meta_path.read_text(encoding="utf-8"))
    if int(c0_meta["train_rows"]) != expected_train_rows or int(c0_meta["valid_rows"]) != expected_valid_rows:
        raise ValueError(
            f"C0 row count mismatch on fold {fold_year}: "
            f"e0=({c0_meta['train_rows']}, {c0_meta['valid_rows']}) vs e0b=({expected_train_rows}, {expected_valid_rows})"
        )

    c0_pred_df = pl.read_parquet(c0_pred_path)
    assert c0_pred_df["symbol"].equals(va_keys["symbol"]) and c0_pred_df["date"].equals(va_keys["date"])
    return c0_pred_df["prediction"].to_numpy().astype(np.float32, copy=True), c0_meta


def run_all_experiments() -> dict[str, Any]:
    """Run E0'' groups (D1, D2, D3, NegCtrl) against reused E0' C0 across folds 2023/2024/2025."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    disk_check()

    fold_metas: list[dict[str, Any]] = []
    d3_q1_checks: dict[str, dict[str, Any]] = {}

    for fold_year in FOLDS:
        val_year = fold_year - 1
        max_fold_date = dt.date(val_year, 12, 31)
        assert max_fold_date <= MAX_ALLOWED_DATE < HOLDOUT_START
        print(f"\n=== E0'' Fold {fold_year} (train <= {fold_year - 2}, valid = {val_year}) ===", flush=True)

        meta_df = (
            public_scan(OUT / "data" / "panel.parquet")
            .filter(pl.col("date") <= pl.lit(max_fold_date))
            .select(
                "symbol",
                "date",
                "day_id",
                "label_end",
                "bars",
                "amount",
                "open",
                "close",
                "factor",
                "hold_resid5",
            )
            .sort(KEY)
            .collect(engine="streaming")
        )
        assert meta_df["date"].max() <= max_fold_date
        n_total = len(meta_df)

        tr_raw, va = split_masks_train_valid(meta_df, fold_year, embargo=DEFAULT_EMBARGO)
        days = meta_df["day_id"].to_numpy()
        label_end = meta_df["label_end"].to_numpy()
        dates = meta_df["date"].to_numpy()
        tr = tr_raw & (days % 2 == 0)
        quality = (meta_df["bars"].to_numpy() >= 200) & (meta_df["amount"].to_numpy() > 0)
        hashes = meta_df.select(pl.struct("date", "symbol").hash(seed=SEED)).to_series().to_numpy()

        raw = meta_df["hold_resid5"].to_numpy()
        rank = cross_rank(days, raw, quality)
        eligible = quality & np.isfinite(raw)

        it = sample_rows(days, hashes, tr & eligible, cap=CAP)
        iv = np.flatnonzero(va & eligible)
        iv = iv[np.argsort(days[iv], kind="stable")]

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
        dates_train = dates[it]

        # Build D3 quarterly retrain plan and assert Q1 training set == C0 training set
        d3_plan = build_quarter_retrain_plan(
            dates=dates,
            days=days,
            label_end=label_end,
            hashes=hashes,
            eligible=eligible,
            iv=iv,
            val_year=val_year,
            embargo=DEFAULT_EMBARGO,
            cap=CAP,
        )
        if not np.array_equal(d3_plan[0].it, it):
            raise AssertionError(
                f"Fold {fold_year}: D3 Q1 training indices differ from C0 training indices "
                f"(len Q1={len(d3_plan[0].it)} vs C0={len(it)})"
            )

        # Load & verify frozen E0' C0 baseline
        c0_preds, c0_meta = _load_and_verify_e0_c0(
            fold_year=fold_year,
            va_keys=va_keys,
            raw_valid=raw_valid,
            ex_mask_valid=ex_mask_valid,
            expected_train_rows=len(it),
            expected_valid_rows=len(iv),
        )
        fold_metas.append(c0_meta)

        # Save validation reference frame under e0b/results/predictions
        val_ref_path = PRED_DIR / f"fold{fold_year}_valid_ref.parquet"
        va_keys.with_columns(
            pl.Series("truth", raw_valid, dtype=pl.Float32),
            pl.Series("ex_open_limit", ex_mask_valid, dtype=pl.Boolean),
        ).write_parquet(val_ref_path, compression="zstd")

        # Save verified C0 prediction copy under e0b/results/predictions for self-contained evaluation
        c0_copy_pred = PRED_DIR / f"fold{fold_year}_C0.parquet"
        c0_copy_meta = PRED_DIR / f"fold{fold_year}_C0.json"
        if not c0_copy_pred.exists():
            va_keys.with_columns(pl.Series("prediction", c0_preds, dtype=pl.Float32)).write_parquet(
                c0_copy_pred, compression="zstd"
            )
        if not c0_copy_meta.exists():
            c0_copy_meta.write_text(json.dumps(c0_meta, indent=2), encoding="utf-8")

        pending = [
            g
            for g in NEW_GROUPS
            if not (
                (PRED_DIR / f"fold{fold_year}_{g}.parquet").exists()
                and (PRED_DIR / f"fold{fold_year}_{g}.json").exists()
            )
        ]

        expected_symbols = meta_df["symbol"]
        expected_dates = meta_df["date"]
        del meta_df, tr_raw, va, days, label_end, dates, tr, quality, hashes, raw, eligible
        gc.collect()

        print(
            f"[FOLD {fold_year}] train_rows={len(it):,}, valid_rows={len(iv):,}, "
            f"D3_train_rows_Q1..Q4={[len(s.it) for s in d3_plan]}, "
            f"C0_params={c0_meta['selected_params']}, C0_trees={c0_meta['best_iteration']}, "
            f"RSS={rss_gib():.2f} GiB",
            flush=True,
        )

        if not pending:
            print(f"[SKIP] fold={fold_year} all E0'' groups already exist", flush=True)
            for g in NEW_GROUPS:
                fold_metas.append(json.loads((PRED_DIR / f"fold{fold_year}_{g}.json").read_text(encoding="utf-8")))
            d3_preds = pl.read_parquet(PRED_DIR / f"fold{fold_year}_D3.parquet")["prediction"].to_numpy()
            q1_pos = d3_plan[0].iv_pos
            d3_q1_checks[str(fold_year)] = dict(
                q1_rows=int(len(q1_pos)),
                max_abs_diff_vs_c0=float(np.max(np.abs(d3_preds[q1_pos] - c0_preds[q1_pos]))),
                train_rows_match_c0=True,
            )
            del expected_symbols, expected_dates, rank, c0_preds
            gc.collect()
            continue

        # Extract compact feature matrices covering union of iv and all D3 quarter train sets
        needed_idx = np.unique(np.concatenate([iv, it, *(sl.it for sl in d3_plan)]))
        row_to_local = np.full(n_total, -1, dtype=np.int32)
        row_to_local[needed_idx] = np.arange(len(needed_idx), dtype=np.int32)

        t_feat = time.perf_counter()
        x_base, x_cb = _extract_compact_base_and_cb(
            max_fold_date=max_fold_date,
            needed_idx=needed_idx,
            expected_symbols=expected_symbols,
            expected_dates=expected_dates,
        )
        del expected_symbols, expected_dates
        gc.collect()
        print(
            f"[FEAT {fold_year}] compact rows={len(needed_idx):,}, x_base={x_base.shape}, "
            f"x_cb={x_cb.shape}, {time.perf_counter() - t_feat:.1f}s, RSS={rss_gib():.2f} GiB",
            flush=True,
        )

        loc_it = row_to_local[it]
        loc_iv = row_to_local[iv]

        for group in NEW_GROUPS:
            pred_file = PRED_DIR / f"fold{fold_year}_{group}.parquet"
            meta_file = PRED_DIR / f"fold{fold_year}_{group}.json"
            if pred_file.exists() and meta_file.exists():
                print(f"[SKIP] fold={fold_year} group={group} already exists", flush=True)
                fold_metas.append(json.loads(meta_file.read_text(encoding="utf-8")))
                if group == "D3":
                    d3_preds = pl.read_parquet(pred_file)["prediction"].to_numpy()
                    q1_pos = d3_plan[0].iv_pos
                    d3_q1_checks[str(fold_year)] = dict(
                        q1_rows=int(len(q1_pos)),
                        max_abs_diff_vs_c0=float(np.max(np.abs(d3_preds[q1_pos] - c0_preds[q1_pos]))),
                        train_rows_match_c0=True,
                    )
                continue

            if group == "D1":
                feat_names = list(BASE_74) + list(CB_FEATURE_NAMES)
                xtr = np.concatenate([x_base[loc_it], x_cb[loc_it]], axis=1).astype(np.float32, copy=False)
                xv = np.concatenate([x_base[loc_iv], x_cb[loc_iv]], axis=1).astype(np.float32, copy=False)
                preds, meta = _fit_one_group_fold(
                    group="D1",
                    fold_year=fold_year,
                    xtr=xtr,
                    xv=xv,
                    y_train=y_train_base,
                    y_valid=y_valid,
                    raw_valid=raw_valid,
                    day_valid=day_valid,
                    ex_mask_valid=ex_mask_valid,
                    feature_names=feat_names,
                    sample_weight=None,
                )
                del xtr, xv
            elif group == "D2":
                feat_names = list(BASE_74)
                xtr = x_base[loc_it].copy()
                xv = x_base[loc_iv].copy()
                sw_vec = time_decay_weights(dates_train, half_life_days=HALF_LIFE_DAYS, normalize_mean=True)
                preds, meta = _fit_one_group_fold(
                    group="D2",
                    fold_year=fold_year,
                    xtr=xtr,
                    xv=xv,
                    y_train=y_train_base,
                    y_valid=y_valid,
                    raw_valid=raw_valid,
                    day_valid=day_valid,
                    ex_mask_valid=ex_mask_valid,
                    feature_names=feat_names,
                    sample_weight=sw_vec,
                )
                del xtr, xv, sw_vec
            elif group == "D3":
                preds, meta = fit_predict_rolling_d3(
                    fold_year=fold_year,
                    plan=d3_plan,
                    feature_matrix=x_base,
                    row_to_local=row_to_local,
                    y_rank_all=rank,
                    raw_valid=raw_valid,
                    day_valid=day_valid,
                    ex_mask_valid=ex_mask_valid,
                    feature_names=list(BASE_74),
                    c0_params=c0_meta["selected_params"],
                    c0_best_iteration=int(c0_meta["best_iteration"]),
                    lgbm_threads=LGBM_THREADS,
                    log_fn=log_attempt,
                    disk_check_fn=disk_check,
                )
                q1_pos = d3_plan[0].iv_pos
                q1_diff = float(np.max(np.abs(preds[q1_pos] - c0_preds[q1_pos])))
                meta["q1_max_abs_diff_vs_c0"] = q1_diff
                d3_q1_checks[str(fold_year)] = dict(
                    q1_rows=int(len(q1_pos)),
                    max_abs_diff_vs_c0=q1_diff,
                    train_rows_match_c0=True,
                )
                print(
                    f"[E0''] fold={fold_year} (val={val_year}) group=D3      P= 74 "
                    f"IC_all={meta['validation_rankic_all']:.5f} IC_ex={meta['validation_rankic_ex']:.5f} "
                    f"params={meta['selected_params']} trees={meta['best_iteration']:3d} "
                    f"Q1_max_diff_vs_C0={q1_diff:.2e} {meta['seconds']:.1f}s RSS={rss_gib():.2f}G",
                    flush=True,
                )
            elif group == "NegCtrl":
                feat_names = list(BASE_74)
                xtr = x_base[loc_it].copy()
                xv = x_base[loc_iv].copy()
                y_shuf = shuffle_labels_within_day(day_train, y_train_base, seed=SEED + fold_year * 100 + 99)
                preds, meta = _fit_one_group_fold(
                    group="NegCtrl",
                    fold_year=fold_year,
                    xtr=xtr,
                    xv=xv,
                    y_train=y_shuf,
                    y_valid=y_valid,
                    raw_valid=raw_valid,
                    day_valid=day_valid,
                    ex_mask_valid=ex_mask_valid,
                    feature_names=feat_names,
                    sample_weight=None,
                )
                del xtr, xv, y_shuf
            else:
                raise ValueError(f"Unknown group: {group}")

            va_keys.with_columns(pl.Series("prediction", preds, dtype=pl.Float32)).write_parquet(
                pred_file, compression="zstd"
            )
            meta_file.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            fold_metas.append(meta)
            del preds
            gc.collect()

        del x_base, x_cb, row_to_local, needed_idx, rank, c0_preds
        gc.collect()

    summary = evaluate_pooled_results(fold_metas, d3_q1_checks)
    write_report(summary)
    return summary


def evaluate_pooled_results(
    fold_metas: list[dict[str, Any]],
    d3_q1_checks: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compute pooled 3-fold daily ICs, paired HAC6, Holm (3x2 = 6), TOST, and NegCtrl check."""
    daily_ics: dict[tuple[str, str], pl.DataFrame] = {}
    by_fold_ics: dict[tuple[str, str, int], dict[str, Any]] = {}

    for group in EVAL_GROUPS:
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
                dmap = z.select("day_id", "date").unique()
                di = (
                    di.join(dmap, left_on="day", right_on="day_id", how="left")
                    .with_columns(
                        pl.lit(fold_year).alias("fold"),
                        pl.lit(fold_year - 1).alias("val_year"),
                        pl.col("date").dt.quarter().alias("quarter"),
                    )
                    .sort("day")
                )
                parts.append(di)
                by_fold_ics[(group, measure, fold_year)] = hac_stats(di["ic"].to_numpy(), lags=DEFAULT_LAGS)
            pooled = pl.concat(parts, how="vertical").sort("day")
            assert pooled["day"].n_unique() == len(pooled), f"Overlapping validation days for {group}/{measure}"
            daily_ics[(group, measure)] = pooled

    group_stats: dict[str, dict[str, Any]] = {}
    for group in EVAL_GROUPS:
        group_stats[group] = {}
        for measure in MEASURES:
            st = hac_stats(daily_ics[(group, measure)]["ic"].to_numpy(), lags=DEFAULT_LAGS)
            group_stats[group][measure] = {
                **st,
                "by_fold": {str(f): by_fold_ics[(group, measure, f)] for f in FOLDS},
            }

    # Pre-registered 3 comparisons x 2 measures = 6 tests for Holm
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

    holm_ps = holm_adjust([r["p_two_sided"] for r in comp_rows])
    for r, hp in zip(comp_rows, holm_ps):
        r["holm_p"] = hp
        r["tost_conclusion"] = tost_conclusion(
            r["delta"], hp, r["tost_p"], alpha=0.05, eq_bound=DEFAULT_EQ_BOUND
        )

    # Diagnostic per-quarter breakdown of D3 - C0 across pooled validation years
    d3_by_quarter: dict[str, dict[str, Any]] = {}
    for measure in MEASURES:
        q_map: dict[str, Any] = {}
        for q in (1, 2, 3, 4):
            da = daily_ics[("D3", measure)].filter(pl.col("quarter") == q)
            db = daily_ics[("C0", measure)].filter(pl.col("quarter") == q)
            q_map[f"Q{q}"] = paired_comparison(da, db, key_col="day", lags=DEFAULT_LAGS, eq_bound=DEFAULT_EQ_BOUND)
        d3_by_quarter[measure] = q_map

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

    summary = dict(
        protocol="L5_ROUND1_SYNTHESIS.md §6 (Stage E0'', CPU-only)",
        folds=list(FOLDS),
        validation_years=[f - 1 for f in FOLDS],
        test_access=False,
        holdout_access=False,
        eq_bound=DEFAULT_EQ_BOUND,
        hac_lags=DEFAULT_LAGS,
        holm_family_size=len(comp_rows),
        peak_rss_gib=round(max(_PEAK_RSS_GIB, rss_gib()), 3),
        group_stats=group_stats,
        comparisons=comp_rows,
        d3_by_quarter_diagnostic=d3_by_quarter,
        d3_q1_alignment_checks=d3_q1_checks,
        negative_control=neg_check,
        fold_training_meta=fold_metas,
    )

    ic_frames = []
    for (g, m), df_ic in daily_ics.items():
        ic_frames.append(df_ic.with_columns(pl.lit(g).alias("group"), pl.lit(m).alias("measure")))
    pl.concat(ic_frames, how="vertical").write_parquet(RESULTS_DIR / "pooled_daily_ic.parquet", compression="zstd")
    (RESULTS_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def write_report(summary: dict[str, Any], path: Path | str | None = None) -> Path:
    """Write D:\\quant\\research_reframe\\l5\\e0b\\REPORT.md following deliverable structure."""
    out = Path(path or (E0B_DIR / "REPORT.md"))
    gs = summary["group_stats"]
    cmp_map = {(r["group"], r["measure"]): r for r in summary["comparisons"]}

    lines: list[str] = [
        "# L5 Stage E0″ Report (CPU-Only Follow-Up Against C0 Baseline)",
        "",
        "- **Protocol:** `L5_ROUND1_SYNTHESIS.md` §6 (frozen pre-registration; CPU-only).",
        f"- **Folds & Validation:** folds `{summary['folds']}` validating on years `{summary['validation_years']}` "
        f"(**{gs['C0']['all']['days']}** pooled trading days; **zero** test-year or `>= 2026-10-01` holdout access).",
        f"- **Inference:** Daily paired Newey-West HAC (lags={summary['hac_lags']}), two-sided Holm-Bonferroni across "
        f"**3 comparisons × 2 measures = {summary['holm_family_size']} tests**, TOST equivalence bound **|Δ| < {summary['eq_bound']:.3f}**.",
        "",
        "## 1. Main Results Table (Pooled 2022–2024 Validation vs C0)",
        "",
        "| Group | Measure | Mean Daily IC | SE (HAC6) | Comparison | Δ vs C0 | Paired HAC6 t | Holm p | TOST p (|Δ|<0.004) | 90% CI | TOST Conclusion |",
        "|---|---|---:|---:|---|---:|---:|---:|---:|---|---|",
    ]

    for group in ("C0", "D1", "D2", "D3"):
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
        "### Per-Fold Breakdown (Mean Daily IC)",
        "",
        "| Group | Measure | Val 2022 (Fold 2023) | Val 2023 (Fold 2024) | Val 2024 (Fold 2025) | Pooled |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for group in EVAL_GROUPS:
        for measure in MEASURES:
            bf = gs[group][measure]["by_fold"]
            lines.append(
                f"| {group} | `{measure}` | {bf['2023']['mean']:.5f} | {bf['2024']['mean']:.5f} | "
                f"{bf['2025']['mean']:.5f} | {gs[group][measure]['mean']:.5f} |"
            )

    lines += [
        "",
        "### D3 Quarterly Diagnostic Breakdown (`D3 - C0`, Pooled Across 2022–2024)",
        "",
        "| Measure | Quarter | Days | Δ IC (`D3 - C0`) | Paired HAC6 t |",
        "|---|---|---:|---:|---:|",
    ]
    for measure in MEASURES:
        for q in ("Q1", "Q2", "Q3", "Q4"):
            qr = summary["d3_by_quarter_diagnostic"][measure][q]
            lines.append(
                f"| `{measure}` | {q} | {qr['days']} | {qr['delta']:+.5f} | {qr['hac_t']:+.3f} |"
            )

    # Negative control section
    nc = summary["negative_control"]
    lines += [
        "",
        "---",
        "",
        "## 2. Negative Control (Within-Day Shuffled Training Labels on C0)",
        "",
        "Requirement (`L5_ROUND1_SYNTHESIS.md` §3 & §6): `|IC| < 2 * SE` on both measures.",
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
    q1_diffs = ", ".join(
        f"fold {f}: `{v['max_abs_diff_vs_c0']:.2e}`"
        for f, v in sorted(summary["d3_q1_alignment_checks"].items())
    )
    c0_meta_by_fold = {
        m["fold"]: m for m in summary["fold_training_meta"] if m.get("group") == "C0"
    }
    c0_trees_str = ", ".join(
        f"fold {f}: `{c0_meta_by_fold[f]['selected_params']}`, `n_estimators={c0_meta_by_fold[f]['best_iteration']}`"
        for f in FOLDS
    )

    lines += [
        "",
        "---",
        "",
        "## 3. Deviations & Implementation Notes",
        "",
        "1. **D3 early-stopping method (preferred protocol):** Per the E0″ specification, D3 quarterly fits use "
        "**no** `eval_set` and **no** early stopping on the validation quarter or any later data. Instead, both the tree "
        "hyperparameters and the boosting round count (`n_estimators`) are fixed to the values selected by C0 on the same fold "
        f"({c0_trees_str}). Note that C0's fold-level hyperparameter & tree-count choice itself comes from the standard fold "
        "validation selection (matching C0, D1, and D2), while D3 adds zero per-quarter tuning or per-quarter early stopping.",
        "2. **D3 quarter boundary & embargo convention:** Validation rows within each validation year (`2022`, `2023`, `2024`) "
        "are partitioned by calendar quarter (`Q1`–`Q4`). Quarter `q`'s retrain cutoff uses `q_start_day = min(day_id)` across "
        "all trading days of calendar quarter `q` in that validation year, requiring strictly `label_end < q_start_day - 6` "
        "(6-day embargo, matching `benchmark.split_masks`). Because Q1's `q_start_day` equals the first trading day of the "
        "validation year (before the 6-day start-of-year validation embargo), Q1's training sample is bitwise identical to C0's "
        f"(max |D3 − C0| prediction difference in Q1: {q1_diffs}). In Q2–Q4, all earlier validation-year days whose `label_end` "
        "resolves strictly before `q_start_day - 6` (including the first 6 trading days of Q1 that were excluded from Q1's "
        "validation set by the fold-start embargo) enter the even-day, 1024-stocks/day training pool; training medians are "
        "recomputed strictly on each quarter's own training rows.",
        "3. **Negative control base feature set:** In E0′, the negative control shuffled training labels on `C1` (280 features, "
        "the E0′ reference group). Because E0″ takes `C0` (74 features) as the baseline for `D1`–`D3`, the E0″ negative control "
        "shuffles training labels strictly within each trading day on `C0` (`seed = SEED + fold_year * 100 + 99`).",
        "4. **C0 baseline reuse & alignment verification:** `C0` predictions and fold metadata are reused verbatim from E0′ "
        "(`l5/e0/results/predictions/fold{2023,2024,2025}_C0.*`) after asserting exact row-by-row equality of validation keys "
        "(`symbol`, `date`, `day_id`), truth (`hold_resid5`), `ex_open_limit` mask, and training/validation row counts.",
        "5. **D1 CB daily edge & D2 time-decay normalization:** `D1` reuses the exact 4 strictly causal CB daily edge features "
        "from E0′ `C3` (`cb_exists`, `cb_premium_pct`, `cb_excess_ret1`, `cb_excess_ret5`, strictly `<= 2024-12-31`). `D2` uses "
        "the exact mean-normalized exponential time-decay weighting from E0′ `C4` (`half_life_days=365.25`, `mean(w)=1.0`).",
        f"6. **Resource & boundary compliance:** Peak process RSS was `{summary['peak_rss_gib']:.3f} GiB` (limit ≤ 5 GiB); "
        "`POLARS_MAX_THREADS=3`, LightGBM `n_jobs=6`; zero rows dated `>= 2025-01-01` or `>= 2026-10-01` were read.",
        "",
    ]

    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    run_all_experiments()
