"""L7 Module P Step 2 — Descriptive PATMOM_mkt Window Parameter Surface.

Computes market-level PATMOM (`patmom_{P1,P2,P3,P5,P6}_mkt`) across 5 trailing windows:
- W10 : [t-15..t-6] (10 trading days)
- W20 : [t-25..t-6] (20 trading days, registered)
- W40 : [t-45..t-6] (40 trading days)
- W60 : [t-65..t-6] (60 trading days)
- W120: [t-125..t-6] (120 trading days)

Arms evaluated (identical LGBM protocol to `run_step2.py`):
1. `C1_POS + PATMOM_mkt(W)` vs `C1_POS` (all 5 windows)
2. `C1_POS + MKT6 + PATMOM_mkt(W)` vs `C1_POS + MKT6` (all 5 windows; W20 reuses frozen
   `step2_predictions/fold{f}_C1_POS_MKT6_PATMOM_MKT.parquet` after asserting bit-for-bit
   feature equality with `patmom_2020_2024.parquet`).

Hard constraints:
- CPU ONLY (`CUDA_VISIBLE_DEVICES=""`); process RSS <= 5.0 GiB.
- Never read data >= 2025-01-01 or >= 2026-10-01.
- No interpolation.
- Logs every fit to `attempts.jsonl` with `trial_family="l7_p2"`.
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("POLARS_MAX_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import datetime as dt
import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from ...l5.e0.features import BASE_74
from ...l5.e0.stats import DEFAULT_EQ_BOUND, DEFAULT_LAGS, hac_stats, paired_comparison, tost_conclusion
from ...l5.img.config import FOLDS, MAX_ALLOWED_DATE, MEASURES
from ...l5.img.data import E0_PRED_DIR, build_fold_split, load_dense_panel
from ...l5.img.stage_a_pos import _extract_c0_l3_matrices, compute_pos_features_dense, pos_feature_names
from ...l5.probe.data import tree_rss_gib
from ...ranking_v2 import daily_ic
from .data import FORBIDDEN_HOLDOUT_START, FORBIDDEN_TEST_START
from .patterns import MIN_MKT_CELL_TRIGGERS, PATTERN_NAMES, TRAILING_LAG_END, build_market_pattern_series
from .run_step2 import (
    P_DIR,
    PATMOM_CACHE_PATH,
    PRED_DIR,
    RESULTS_DIR,
    _check_rss,
    _gather_dense,
    _sha256_files,
    fit_step2_lgbm,
)
from .step2_features import (
    MAX_STEP2_DATE,
    MKT6_NAMES,
    PANEL_START_DATE,
    PATMOM_MKT_NAMES,
    assert_step2_dates,
    load_mkt6_daily,
    load_unified_warmup_2018_2024,
)

SURFACE_PRED_DIR: Path = RESULTS_DIR / "step2_surface_predictions"
SURFACE_SUMMARY_PATH: Path = RESULTS_DIR / "step2_surface_summary.json"
SURFACE_TRIG_CACHE: Path = RESULTS_DIR / "patmom_triggers_2020_2024.parquet"
SURFACE_TP_CACHE: Path = RESULTS_DIR / "patmom_mkt_tp_surface_2020_2024.parquet"

# (window_id, label, lag_start, lag_end)
WINDOWS: tuple[tuple[str, str, int, int], ...] = (
    ("W10", "[t-15..t-6]", 15, TRAILING_LAG_END),
    ("W20", "[t-25..t-6]", 25, TRAILING_LAG_END),
    ("W40", "[t-45..t-6]", 45, TRAILING_LAG_END),
    ("W60", "[t-65..t-6]", 65, TRAILING_LAG_END),
    ("W120", "[t-125..t-6]", 125, TRAILING_LAG_END),
)


def build_surface_caches(force: bool = False) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Build (or load cached) 2020-2024 pattern trigger flags & daily market TP series for all 5 windows.

    Runs strictly BEFORE DensePanel is loaded so peak RSS stays well under 5 GiB.
    """
    if SURFACE_TRIG_CACHE.exists() and SURFACE_TP_CACHE.exists() and not force:
        trig_df = pl.read_parquet(SURFACE_TRIG_CACHE)
        tp_df = pl.read_parquet(SURFACE_TP_CACHE)
        assert_step2_dates(trig_df, "surface_trig_cache")
        assert_step2_dates(tp_df, "surface_tp_cache")
        return trig_df, tp_df

    t0 = time.perf_counter()
    with_pats, _ = load_unified_warmup_2018_2024()
    assert_step2_dates(with_pats, "surface_warmup_2018_2024")

    tp_cols: dict[str, pl.Series] = {}
    dates_20_24: pl.Series | None = None
    for wid, wlabel, lag_start, lag_end in WINDOWS:
        for k in PATTERN_NAMES:
            ms = build_market_pattern_series(
                with_pats,
                k,
                universe="ex_open_limit",
                lag_start=lag_start,
                lag_end=lag_end,
                min_trailing_triggers=MIN_MKT_CELL_TRIGGERS,
            ).filter(pl.col("date") >= pl.lit(PANEL_START_DATE)).sort("date")
            assert_step2_dates(ms, f"surface_tp_{wid}_{k}")
            if dates_20_24 is None:
                dates_20_24 = ms["date"]
            else:
                assert ms["date"].equals(dates_20_24)
            tp_vals = ms["tp"].to_numpy().astype(np.float32, copy=False)
            n_nan = int(np.isnan(tp_vals).sum())
            assert n_nan == 0, f"Unexpected NaN in market TP for {wid} {k} ({wlabel}): {n_nan}"
            tp_cols[f"tp_{wid}_{k}"] = pl.Series(tp_vals, dtype=pl.Float32)

    assert dates_20_24 is not None
    tp_df = pl.DataFrame({"date": dates_20_24, **tp_cols})

    trig_df = (
        with_pats.filter(pl.col("date") >= pl.lit(PANEL_START_DATE))
        .select("symbol", "date", *PATTERN_NAMES)
    )
    assert_step2_dates(trig_df, "surface_triggers_2020_2024")

    del with_pats
    gc.collect()

    SURFACE_TRIG_CACHE.parent.mkdir(parents=True, exist_ok=True)
    trig_df.write_parquet(SURFACE_TRIG_CACHE, compression="zstd")
    tp_df.write_parquet(SURFACE_TP_CACHE, compression="zstd")
    print(
        f"[P2 SURFACE] Built triggers ({len(trig_df)} rows) + 5-window market TP ({len(tp_df)} days) "
        f"in {time.perf_counter() - t0:.1f}s RSS={tree_rss_gib():.2f}G",
        flush=True,
    )
    return trig_df, tp_df


def _verify_w20_matches_registered_cache(trig_df: pl.DataFrame, tp_df: pl.DataFrame) -> None:
    """Assert bit-for-bit equality between W20 surface features and saved patmom_2020_2024.parquet."""
    saved = pl.read_parquet(PATMOM_CACHE_PATH).select("symbol", "date", *PATMOM_MKT_NAMES)
    joined = trig_df.join(tp_df.select("date", *[f"tp_W20_{k}" for k in PATTERN_NAMES]), on="date", how="left")
    exprs = [
        pl.when(pl.col(k)).then(pl.col(f"tp_W20_{k}")).otherwise(0.0).cast(pl.Float32).alias(f"patmom_{k}_mkt")
        for k in PATTERN_NAMES
    ]
    rebuilt = joined.with_columns(exprs).select("symbol", "date", *PATMOM_MKT_NAMES)
    comp = saved.sort(["symbol", "date"]).join(
        rebuilt.sort(["symbol", "date"]), on=["symbol", "date"], how="inner", suffix="_rebuilt"
    )
    assert len(comp) == len(saved) == len(rebuilt), "Row count mismatch vs saved patmom_2020_2024.parquet"
    for col in PATMOM_MKT_NAMES:
        a = comp[col].to_numpy(allow_copy=True)
        b = comp[f"{col}_rebuilt"].to_numpy(allow_copy=True)
        assert np.array_equal(np.isnan(a), np.isnan(b)), f"NaN mask mismatch on {col}"
        fin = ~np.isnan(a)
        max_diff = float(np.max(np.abs(a[fin] - b[fin]))) if np.any(fin) else 0.0
        assert max_diff == 0.0, f"W20 feature mismatch on {col}: max_diff={max_diff}"
    print("[P2 SURFACE] Verified W20 [t-25..t-6] matches registered patmom_2020_2024.parquet bit-for-bit (0.0 diff).", flush=True)


def run_surface() -> dict[str, Any]:
    SURFACE_PRED_DIR.mkdir(parents=True, exist_ok=True)
    code_sha = _sha256_files(
        [
            P_DIR / "data.py",
            P_DIR / "patterns.py",
            P_DIR / "step2_features.py",
            P_DIR / "run_step2.py",
            P_DIR / "run_step2_surface.py",
        ]
    )[:12]

    t_start = time.perf_counter()
    peak_rss = _check_rss("surface_start")

    # Phase 1: Build/load compact triggers + 5-window market TP before loading DensePanel
    trig_df, tp_df = build_surface_caches()
    _verify_w20_matches_registered_cache(trig_df, tp_df)
    peak_rss = max(peak_rss, _check_rss("after_surface_caches"))

    # Phase 2: Load DensePanel + POS (15) + MKT6 (6) + compact boolean trigger arrays (5 x bool [S, T])
    panel = load_dense_panel(MAX_ALLOWED_DATE)
    assert panel.max_date < FORBIDDEN_TEST_START and panel.max_date < FORBIDDEN_HOLDOUT_START
    pos_all_names = pos_feature_names()
    pos_dense = compute_pos_features_dense(panel)

    s_cnt, t_cnt = panel.n_symbols, panel.n_days
    date_df = pl.DataFrame({"date": panel.dates, "day_idx": np.arange(t_cnt, dtype=np.int32)})
    sym_map = pl.DataFrame({"symbol": panel.symbols, "sym_idx": np.arange(s_cnt, dtype=np.int32)})

    # MKT6 dense broadcast arrays
    mkt6_df = load_mkt6_daily()
    mkt6_aligned = date_df.join(mkt6_df, on="date", how="left").sort("day_idx")
    assert len(mkt6_aligned) == t_cnt
    mkt6_dense: dict[str, np.ndarray] = {}
    for col in MKT6_NAMES:
        vec = mkt6_aligned[col].to_numpy().astype(np.float32, copy=False)
        assert not np.any(np.isnan(vec))
        mkt6_dense[col] = np.broadcast_to(vec[None, :], (s_cnt, t_cnt))

    # Align 5-window market TP vectors [T]
    tp_aligned = date_df.join(tp_df, on="date", how="left").sort("day_idx")
    assert len(tp_aligned) == t_cnt
    tp_vecs: dict[str, dict[str, np.ndarray]] = {}
    for wid, _, _, _ in WINDOWS:
        tp_vecs[wid] = {}
        for k in PATTERN_NAMES:
            v = tp_aligned[f"tp_{wid}_{k}"].to_numpy().astype(np.float32, copy=False)
            assert not np.any(np.isnan(v)), f"NaN after aligning {wid} {k} to DensePanel dates"
            tp_vecs[wid][k] = v

    # Map boolean triggers onto [S, T] (~34 MB total)
    mapped_trig = trig_df.join(sym_map, on="symbol", how="inner").join(date_df, on="date", how="inner")
    assert len(mapped_trig) == len(trig_df)
    si = mapped_trig["sym_idx"].to_numpy()
    di = mapped_trig["day_idx"].to_numpy()
    trig_dense: dict[str, np.ndarray] = {}
    for k in PATTERN_NAMES:
        arr = np.zeros((s_cnt, t_cnt), dtype=bool)
        arr[si, di] = mapped_trig[k].to_numpy()
        trig_dense[k] = arr
    del trig_df, tp_df, mapped_trig, mkt6_df, mkt6_aligned, tp_aligned
    gc.collect()

    base_extra_dense: dict[str, np.ndarray] = {**pos_dense, **mkt6_dense}
    peak_rss = max(peak_rss, _check_rss("after_surface_dense"))
    print(f"[P2 SURFACE] Dense inputs ready RSS={tree_rss_gib():.2f}G (peak={peak_rss:.2f}G)", flush=True)

    def _gather_patmom_mkt(wid: str, sym_idx: np.ndarray, day_id: np.ndarray) -> np.ndarray:
        cols = [
            np.where(trig_dense[k][sym_idx, day_id], tp_vecs[wid][k][day_id], np.float32(0.0)).astype(np.float32, copy=False)
            for k in PATTERN_NAMES
        ]
        return np.column_stack(cols).astype(np.float32, copy=False)

    # Define the 10 surface arms: (key, label, family, wid, use_mkt6, reuse_step2_key)
    surface_specs: list[tuple[str, str, str, str, bool, str | None]] = []
    for wid, wlabel, _, _ in WINDOWS:
        surface_specs.append(
            (f"C1_POS_PATMOM_MKT_{wid}", f"C1_POS+PATMOM_mkt({wlabel})", "vs_C1_POS", wid, False, None)
        )
    for wid, wlabel, _, _ in WINDOWS:
        reuse_key = "C1_POS_MKT6_PATMOM_MKT" if wid == "W20" else None
        surface_specs.append(
            (f"C1_POS_MKT6_PATMOM_MKT_{wid}", f"C1_POS+MKT6+PATMOM_mkt({wlabel})", "vs_C1_POS_MKT6", wid, True, reuse_key)
        )

    fold_metas: dict[str, list[dict[str, Any]]] = {label: [] for _, label, _, _, _, _ in surface_specs}

    # Phase 3: Walk-forward 3 folds (2023/2024/2025 -> val 2022/2023/2024)
    for fold_year in FOLDS:
        peak_rss = max(peak_rss, _check_rss(f"surface_fold_{fold_year}_start"))
        pending = [
            sp
            for sp in surface_specs
            if sp[5] is None
            and not (
                (SURFACE_PRED_DIR / f"fold{fold_year}_{sp[0]}.parquet").exists()
                and (SURFACE_PRED_DIR / f"fold{fold_year}_{sp[0]}.json").exists()
            )
        ]
        if not pending:
            for key, label, _, _, _, reuse_key in surface_specs:
                mpath = (PRED_DIR / f"fold{fold_year}_{reuse_key}.json") if reuse_key else (SURFACE_PRED_DIR / f"fold{fold_year}_{key}.json")
                fold_metas[label].append(json.loads(mpath.read_text(encoding="utf-8")))
            print(f"[P2 SURFACE] Reusing all existing surface predictions for fold {fold_year}", flush=True)
            continue

        split = build_fold_split(fold_year, panel)
        xtr_l3, xv_l3 = _extract_c0_l3_matrices(fold_year, split.tr_row_pos, split.va_row_pos, split.n_total_rows)
        # Pre-gather POS and POS+MKT6 once per fold
        xtr_pos = _gather_dense(base_extra_dense, pos_all_names, split.tr_sym_idx, split.tr_day_id)
        xv_pos = _gather_dense(base_extra_dense, pos_all_names, split.va_sym_idx, split.va_day_id)
        xtr_mkt6 = _gather_dense(base_extra_dense, list(MKT6_NAMES), split.tr_sym_idx, split.tr_day_id)
        xv_mkt6 = _gather_dense(base_extra_dense, list(MKT6_NAMES), split.va_sym_idx, split.va_day_id)
        peak_rss = max(peak_rss, _check_rss(f"surface_fold_{fold_year}_after_gather"))

        for key, label, family, wid, use_mkt6, reuse_key in surface_specs:
            if reuse_key is not None:
                mpath = PRED_DIR / f"fold{fold_year}_{reuse_key}.json"
                fold_metas[label].append(json.loads(mpath.read_text(encoding="utf-8")))
                continue

            pred_file = SURFACE_PRED_DIR / f"fold{fold_year}_{key}.parquet"
            meta_file = SURFACE_PRED_DIR / f"fold{fold_year}_{key}.json"
            if pred_file.exists() and meta_file.exists():
                fold_metas[label].append(json.loads(meta_file.read_text(encoding="utf-8")))
                continue

            peak_rss = max(peak_rss, _check_rss(f"surface_fold_{fold_year}_{key}"))
            xtr_pat = _gather_patmom_mkt(wid, split.tr_sym_idx, split.tr_day_id)
            xv_pat = _gather_patmom_mkt(wid, split.va_sym_idx, split.va_day_id)
            if use_mkt6:
                xtr_ex = np.hstack([xtr_pos, xtr_mkt6, xtr_pat])
                xv_ex = np.hstack([xv_pos, xv_mkt6, xv_pat])
                extra_names = pos_all_names + list(MKT6_NAMES) + list(PATMOM_MKT_NAMES)
            else:
                xtr_ex = np.hstack([xtr_pos, xtr_pat])
                xv_ex = np.hstack([xv_pos, xv_pat])
                extra_names = pos_all_names + list(PATMOM_MKT_NAMES)

            preds, meta = fit_step2_lgbm(
                group=label,
                fold_year=fold_year,
                xtr_base=xtr_l3,
                xv_base=xv_l3,
                base_names=list(BASE_74),
                xtr_extra=xtr_ex,
                xv_extra=xv_ex,
                extra_names=extra_names,
                y_train=split.tr_rank_y,
                y_valid=split.va_rank_y,
                raw_valid=split.va_raw_y.astype(np.float64),
                day_valid=split.va_day_id,
                ex_mask_valid=split.va_ex_mask,
                code_sha=code_sha,
            )
            split.va_keys.with_columns(pl.Series("prediction", preds, dtype=pl.Float32)).write_parquet(
                pred_file, compression="zstd"
            )
            meta_file.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            fold_metas[label].append(meta)
            del xtr_pat, xv_pat, xtr_ex, xv_ex, preds
            gc.collect()

        del split, xtr_l3, xv_l3, xtr_pos, xv_pos, xtr_mkt6, xv_mkt6
        gc.collect()

    del panel, pos_dense, mkt6_dense, base_extra_dense, trig_dense
    gc.collect()

    # Phase 4: Evaluate all baselines + 10 surface arms on 672 pooled days & per fold
    def _eval_daily_ics(pred_path_fn) -> dict[str, pl.DataFrame]:
        out: dict[str, pl.DataFrame] = {}
        for measure in MEASURES:
            parts: list[pl.DataFrame] = []
            for fold_year in FOLDS:
                ref = pl.read_parquet(E0_PRED_DIR / f"fold{fold_year}_valid_ref.parquet")
                pred = pl.read_parquet(pred_path_fn(fold_year))
                assert ref["symbol"].equals(pred["symbol"]) and ref["date"].equals(pred["date"])
                z = ref.with_columns(pred["prediction"])
                if measure == "ex_open_limit":
                    z = z.filter(pl.col("ex_open_limit"))
                di = daily_ic(z["day_id"].to_numpy(), z["prediction"].to_numpy(), z["truth"].to_numpy())
                dmap = z.select("day_id", "date").unique()
                di = (
                    di.join(dmap, left_on="day", right_on="day_id", how="left")
                    .with_columns(pl.lit(fold_year).alias("fold"), pl.lit(fold_year - 1).alias("val_year"))
                    .sort("day")
                )
                parts.append(di)
            pooled = pl.concat(parts, how="vertical").sort("day")
            assert pooled["day"].n_unique() == len(pooled) == 672
            out[measure] = pooled
        return out

    base_ics = {
        "C1_POS": _eval_daily_ics(lambda f: PRED_DIR / f"fold{f}_C1_POS.parquet"),
        "C1_POS+MKT6": _eval_daily_ics(lambda f: PRED_DIR / f"fold{f}_C1_POS_MKT6.parquet"),
    }

    surface_rows: list[dict[str, Any]] = []
    for key, label, family, wid, use_mkt6, reuse_key in surface_specs:
        base_name = "C1_POS+MKT6" if use_mkt6 else "C1_POS"
        if reuse_key is not None:
            arm_ics = _eval_daily_ics(lambda f, rk=reuse_key: PRED_DIR / f"fold{f}_{rk}.parquet")
        else:
            arm_ics = _eval_daily_ics(lambda f, k=key: SURFACE_PRED_DIR / f"fold{f}_{k}.parquet")

        wlabel = dict((w[0], w[1]) for w in WINDOWS)[wid]
        metas = fold_metas[label]
        mean_pat_gain = float(np.mean([m["block_gain_shares"]["PATMOM_MKT_5"] for m in metas]))
        mean_mkt_gain = float(np.mean([m["block_gain_shares"]["MKT6_6"] for m in metas]))

        for measure in MEASURES:
            arm_st = hac_stats(arm_ics[measure]["ic"].to_numpy(), lags=DEFAULT_LAGS)
            cmp = paired_comparison(
                arm_ics[measure],
                base_ics[base_name][measure],
                key_col="day",
                lags=DEFAULT_LAGS,
                eq_bound=DEFAULT_EQ_BOUND,
            )
            by_fold: dict[str, Any] = {}
            for f in FOLDS:
                da = arm_ics[measure].filter(pl.col("fold") == f)
                db = base_ics[base_name][measure].filter(pl.col("fold") == f)
                by_fold[str(f)] = paired_comparison(
                    da, db, key_col="day", lags=DEFAULT_LAGS, eq_bound=DEFAULT_EQ_BOUND
                )
            surface_rows.append(
                dict(
                    family=family,
                    baseline=base_name,
                    window_id=wid,
                    window_label=wlabel,
                    arm=label,
                    measure=measure,
                    arm_ic_mean=arm_st["mean"],
                    arm_ic_se=arm_st["se"],
                    arm_ic_t=arm_st["t"],
                    **cmp,
                    tost_conclusion_unadj=tost_conclusion(
                        cmp["delta"], cmp["p_two_sided"], cmp["tost_p"], alpha=0.05, eq_bound=DEFAULT_EQ_BOUND
                    ),
                    by_fold=by_fold,
                    mean_patmom_mkt_gain_share=mean_pat_gain,
                    mean_mkt6_gain_share=mean_mkt_gain,
                    selected_params_by_fold={str(m["fold"]): m["selected_params"] for m in metas},
                    best_iter_by_fold={str(m["fold"]): int(m["best_iteration"]) for m in metas},
                )
            )

    summary = dict(
        stage="L7 Module P Step 2 — PATMOM_mkt Window Parameter Surface (Descriptive)",
        code_sha256=code_sha,
        windows=[{"id": w[0], "label": w[1], "lag_start": w[2], "lag_end": w[3]} for w in WINDOWS],
        folds=list(FOLDS),
        validation_years=[f - 1 for f in FOLDS],
        surface_results=surface_rows,
        elapsed_seconds=time.perf_counter() - t_start,
        peak_rss_gib=peak_rss,
    )
    SURFACE_SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    s = run_surface()
    print("\n=== PATMOM_mkt WINDOW PARAMETER SURFACE (ex_open_limit) ===")
    for fam in ("vs_C1_POS", "vs_C1_POS_MKT6"):
        print(f"\n--- Family: {fam} ---")
        print(
            f"  {'Window':<14s} {'Arm_IC':>8s} {'Delta':>9s} {'SE':>8s} {'HAC_t':>7s} {'p_2s':>7s} "
            f"{'F23(22)':>15s} {'F24(23)':>15s} {'F25(24)':>15s} {'PAT%':>6s}"
        )
        for r in s["surface_results"]:
            if r["family"] != fam or r["measure"] != "ex_open_limit":
                continue
            f23 = r["by_fold"]["2023"]
            f24 = r["by_fold"]["2024"]
            f25 = r["by_fold"]["2025"]
            print(
                f"  {r['window_label']:<14s} {r['arm_ic_mean']:8.5f} {r['delta']:+9.5f} {r['se']:8.5f} "
                f"{r['hac_t']:+7.2f} {r['p_two_sided']:7.4f} "
                f"{f23['delta']:+7.4f}({f23['hac_t']:+5.2f}) "
                f"{f24['delta']:+7.4f}({f24['hac_t']:+5.2f}) "
                f"{f25['delta']:+7.4f}({f25['hac_t']:+5.2f}) "
                f"{r['mean_patmom_mkt_gain_share']*100:5.2f}%"
            )
