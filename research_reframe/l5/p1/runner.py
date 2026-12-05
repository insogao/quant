"""L5-P1 experiment runner: LightGBM reading frozen L4 representations on fold 2025.

Follows D:\\quant\\research_reframe\\l5_design\\L5_P1_PREREG.md strictly:
- Scope: fold 2025 only (train <= 2023 even days, cap 1024/day; validation = 2024, ~224 days).
- Strict data boundary: NEVER reads test years (>= 2025-01-01) or sealed holdout (>= 2026-10-01).
- Groups:
  - P1-A: C0 (74 L3 features) — directly reused from E0' fold 2025 predictions.
  - P1-B: 74 L3 features + 128-dim frozen pre_100 representation (202 features, primary).
  - P1-C: 128-dim frozen pre_100 representation only (128 features, diagnostic).
  - P1-D: 74 L3 features + 128-dim frozen random_frozen representation (202 features, control).
- Hyperparameters: exact match to C0 (4-point grid, MAX_TREES=300, lr=0.05, colsample=0.7,
  reg_lambda=10.0, patience=30, LGBM_THREADS=6, deterministic=True, force_col_wise=True).
- Missing representations: left as NaN for LightGBM native handling (never dropped, never
  interpolated, never median-imputed). Only the 74 L3 features receive C0's training median imputation.
- Inference: daily paired HAC6 (lags=6), two-sided Holm-Bonferroni across 2 comparisons
  (P1-B - P1-A primary; P1-B - P1-D secondary) x 2 measures (`ex_open_limit`, `all`) = 4 tests,
  TOST equivalence bound 0.004.
- Resource limits: process tree RSS <= 5 GiB, LGBM <= 6 threads, POLARS_MAX_THREADS=3, outputs <= 1 GiB.
- Logging: every fit recorded in research_reframe/research_log/attempts.jsonl.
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
from lightgbm import LGBMRegressor, early_stopping, log_evaluation

from ...dataset import OUT, disk_check
from ...ranking_v2 import SEED, daily_ic
from ..e0.runner import GRID, LGBM_THREADS, MAX_TREES, MEASURES, PATIENCE
from ..e0.stats import (
    DEFAULT_EQ_BOUND,
    DEFAULT_LAGS,
    hac_stats,
    holm_adjust,
    paired_comparison,
)
from ..probe.data import tree_rss_gib
from ..probe.families import BASE_74, classify_feature
from .data import (
    E0_FOLD2025_C0_META,
    E0_FOLD2025_C0_PRED,
    E0_FOLD2025_REF,
    L4_DIM,
    extract_representations_aligned,
    impute_l3_only,
    l4_feature_names,
    load_fold2025_meta,
    populate_l3_features,
)

P1_DIR = OUT / "l5" / "p1"
RESULTS_DIR = P1_DIR / "results"
PRED_DIR = RESULTS_DIR / "predictions"
MODEL_DIR = RESULTS_DIR / "models"
ATTEMPTS_PATH = OUT / "research_log" / "attempts.jsonl"

FOLD_YEAR = 2025
VAL_YEAR = 2024
MAX_RSS_GIB = 5.0
MAX_OUTPUT_GIB = 1.0

GROUPS = ("P1-A", "P1-B", "P1-C", "P1-D")
HOLM_COMPARISONS = (("P1-B", "P1-A", "primary"), ("P1-B", "P1-D", "secondary"))
DIAG_COMPARISONS = (("P1-C", "P1-A", "diagnostic"), ("P1-D", "P1-A", "control_check"))


def check_resource_bounds(stage: str) -> float:
    rss = tree_rss_gib()
    if rss > MAX_RSS_GIB:
        raise MemoryError(f"Process tree RSS {rss:.2f} GiB exceeded {MAX_RSS_GIB:.1f} GiB limit at {stage}")
    return rss


def dir_size_gib(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return total / (2**30)


def log_attempt(row: dict[str, Any]) -> None:
    """Append a structured JSONL record to research_reframe/research_log/attempts.jsonl."""
    record = {
        "trial_family": "l5_p1",
        "scope": "l5_p1",
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        "test_access": False,
        "holdout_access": False,
        "fold": FOLD_YEAR,
        "validation_year": VAL_YEAR,
        "training_sample": "alternate dates (day_id % 2 == 0), fixed hash up to 1024 stocks/date",
        "validation_scope": "full validation year 2024 (purged + 6d embargo)",
        "rss_gib": round(tree_rss_gib(), 3),
        **row,
    }
    with ATTEMPTS_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=str, allow_nan=True, ensure_ascii=False) + "\n")


def p1_tost_conclusion(
    delta: float,
    p_value: float,
    tost_p: float,
    alpha: float = 0.05,
    eq_bound: float = DEFAULT_EQ_BOUND,
) -> str:
    """Interpret combined two-sided test and TOST equivalence test per L5_P1_PREREG.md."""
    sig_diff = np.isfinite(p_value) and (p_value < alpha)
    equiv = np.isfinite(tost_p) and (tost_p < alpha)
    if sig_diff and not equiv:
        return "Significant gain" if delta > 0 else "Significant loss"
    if sig_diff and equiv:
        return f"Significant but trivial (|Δ|<{eq_bound:.3f})"
    if not sig_diff and equiv:
        return f"Equivalent / no gain (|Δ|<{eq_bound:.3f})"
    return "Inconclusive (un-detected at MDE≈0.025; cannot conclude no gain)"


def _extract_feature_importance(
    model: LGBMRegressor,
    feature_names: list[str],
    best_iter: int,
) -> list[dict[str, Any]]:
    """Extract split-gain and split-count importance at best_iteration for every feature."""
    booster = model.booster_
    gains = booster.feature_importance(importance_type="gain", iteration=best_iter).astype(np.float64)
    splits = booster.feature_importance(importance_type="split", iteration=best_iter).astype(np.int64)
    if len(gains) != len(feature_names):
        raise ValueError(f"Feature importance length {len(gains)} != {len(feature_names)}")

    total_gain = float(gains.sum())
    total_splits = int(splits.sum())
    order = np.argsort(-gains, kind="stable")

    rows: list[dict[str, Any]] = []
    for rank_idx, f_idx in enumerate(order, start=1):
        name = feature_names[int(f_idx)]
        is_l4 = name.startswith(("pre_100_d", "random_frozen_d"))
        source = "L4_rep" if is_l4 else "L3"
        family = "L4_pre_100" if name.startswith("pre_100_d") else (
            "L4_random_frozen" if name.startswith("random_frozen_d") else classify_feature(name)
        )
        rows.append(
            dict(
                rank=rank_idx,
                index=int(f_idx),
                feature=name,
                source=source,
                family=family,
                gain=float(gains[f_idx]),
                gain_share=float(gains[f_idx] / total_gain) if total_gain > 0 else 0.0,
                splits=int(splits[f_idx]),
                split_share=float(splits[f_idx] / total_splits) if total_splits > 0 else 0.0,
            )
        )
    return rows


def fit_group_lgbm(
    group: str,
    xtr: np.ndarray,
    xv: np.ndarray,
    y_train: np.ndarray,
    y_valid: np.ndarray,
    raw_valid: np.ndarray,
    day_valid: np.ndarray,
    ex_mask_valid: np.ndarray,
    feature_names: list[str],
    extra_meta: dict[str, Any] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run exact C0 4-point LightGBM grid on (xtr, xv) without modifying xtr/xv NaNs."""
    disk_check()
    check_resource_bounds(f"before_fit_{group}")

    start_all = time.perf_counter()
    best: tuple[float, np.ndarray, dict[str, Any], int, dict[str, float], list[dict[str, Any]], str] | None = None
    trial_logs: list[dict[str, Any]] = []
    peak_rss_group = tree_rss_gib()

    for params in GRID:
        t0 = time.perf_counter()
        base_log = dict(
            group=group,
            target="hold_resid5",
            objective="regression",
            target_transform="rank",
            params=params,
            n_features=len(feature_names),
            train_rows=int(len(xtr)),
            valid_rows=int(len(xv)),
            **(extra_meta or {}),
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
            peak_rss_group = max(peak_rss_group, check_resource_bounds(f"after_fit_{group}_{params}"))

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
                rss_gib=round(tree_rss_gib(), 3),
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
                imp = _extract_feature_importance(model, feature_names, best_iter)
                model_str = model.booster_.model_to_string(num_iteration=best_iter)
                best = (
                    score,
                    pv,
                    params,
                    best_iter,
                    dict(val_all=val_all, val_ex=val_ex),
                    imp,
                    model_str,
                )
            del model
            gc.collect()
        except Exception:
            log_attempt(
                {
                    **base_log,
                    "status": "failed",
                    "seconds": time.perf_counter() - t0,
                    "error": traceback.format_exc(),
                }
            )
            raise

    assert best is not None
    score, best_pred, best_params, best_iter, best_ics, best_imp, best_model_str = best
    total_secs = time.perf_counter() - start_all

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_DIR / f"fold{FOLD_YEAR}_{group}.txt"
    model_path.write_text(best_model_str, encoding="utf-8")

    l4_total_gain_share = sum(r["gain_share"] for r in best_imp if r["source"] == "L4_rep")
    l4_total_split_share = sum(r["split_share"] for r in best_imp if r["source"] == "L4_rep")
    top20 = best_imp[:20]
    top20_l4_count = sum(1 for r in top20 if r["source"] == "L4_rep")

    meta = dict(
        fold=FOLD_YEAR,
        validation_year=VAL_YEAR,
        group=group,
        n_features=len(feature_names),
        selected_params=best_params,
        best_iteration=best_iter,
        validation_rankic_all=best_ics["val_all"],
        validation_rankic_ex=best_ics["val_ex"],
        train_rows=int(len(xtr)),
        valid_rows=int(len(xv)),
        seconds=total_secs,
        peak_rss_gib=round(peak_rss_group, 3),
        model_path=str(model_path),
        l4_total_gain_share=l4_total_gain_share,
        l4_total_split_share=l4_total_split_share,
        top20_l4_count=top20_l4_count,
        trials=trial_logs,
        feature_importance=best_imp,
        **(extra_meta or {}),
    )
    log_attempt(
        {
            k: v
            for k, v in meta.items()
            if k != "feature_importance"
        }
        | {"status": "selected"}
    )
    print(
        f"[P1] group={group:<4s} P={len(feature_names):3d} "
        f"IC_all={best_ics['val_all']:.5f} IC_ex={best_ics['val_ex']:.5f} "
        f"params={best_params} trees={best_iter:3d} L4_gain={l4_total_gain_share*100:.1f}% "
        f"top20_L4={top20_l4_count}/20 {total_secs:.1f}s peak_RSS={peak_rss_group:.2f}G",
        flush=True,
    )
    return best_pred, meta


def evaluate_p1_results(
    group_metas: dict[str, dict[str, Any]],
    extraction_info: dict[str, Any],
    peak_rss_overall: float,
    total_seconds: float,
) -> dict[str, Any]:
    """Evaluate P1-A (reused C0), P1-B, P1-C, P1-D with paired HAC6, Holm (2x2=4), and TOST."""
    ref = pl.read_parquet(E0_FOLD2025_REF)
    daily_ics: dict[tuple[str, str], pl.DataFrame] = {}
    group_stats: dict[str, dict[str, Any]] = {}

    pred_paths = {
        "P1-A": E0_FOLD2025_C0_PRED,
        "P1-B": PRED_DIR / f"fold{FOLD_YEAR}_P1-B.parquet",
        "P1-C": PRED_DIR / f"fold{FOLD_YEAR}_P1-C.parquet",
        "P1-D": PRED_DIR / f"fold{FOLD_YEAR}_P1-D.parquet",
    }

    for group in GROUPS:
        pred = pl.read_parquet(pred_paths[group])
        if not (ref["symbol"].equals(pred["symbol"]) and ref["date"].equals(pred["date"])):
            raise ValueError(f"Validation prediction alignment mismatch for {group}")
        z_all = ref.with_columns(pred["prediction"])
        group_stats[group] = {}
        for measure in MEASURES:
            z = z_all.filter(pl.col("ex_open_limit")) if measure == "ex_open_limit" else z_all
            di = daily_ic(z["day_id"].to_numpy(), z["prediction"].to_numpy(), z["truth"].to_numpy())
            dmap = z.select("day_id", "date").unique()
            di = di.join(dmap, left_on="day", right_on="day_id", how="left").sort("day")
            daily_ics[(group, measure)] = di
            group_stats[group][measure] = hac_stats(di["ic"].to_numpy(), lags=DEFAULT_LAGS)

    # Pre-registered Holm family: 2 comparisons (P1-B - P1-A, P1-B - P1-D) x 2 measures = 4 tests
    holm_rows: list[dict[str, Any]] = []
    for high, low, role in HOLM_COMPARISONS:
        for measure in MEASURES:
            cmp = paired_comparison(
                daily_ics[(high, measure)],
                daily_ics[(low, measure)],
                key_col="day",
                lags=DEFAULT_LAGS,
                eq_bound=DEFAULT_EQ_BOUND,
            )
            holm_rows.append(
                dict(
                    group=high,
                    baseline=low,
                    comparison=f"{high} - {low}",
                    role=role,
                    in_holm_family=True,
                    measure=measure,
                    **cmp,
                )
            )

    holm_ps = holm_adjust([r["p_two_sided"] for r in holm_rows])
    for r, hp in zip(holm_rows, holm_ps):
        r["holm_p"] = hp
        r["tost_conclusion"] = p1_tost_conclusion(
            r["delta"], hp, r["tost_p"], alpha=0.05, eq_bound=DEFAULT_EQ_BOUND
        )

    # Diagnostic / control comparisons (strictly outside the 4-test Holm family)
    diag_rows: list[dict[str, Any]] = []
    for high, low, role in DIAG_COMPARISONS:
        for measure in MEASURES:
            cmp = paired_comparison(
                daily_ics[(high, measure)],
                daily_ics[(low, measure)],
                key_col="day",
                lags=DEFAULT_LAGS,
                eq_bound=DEFAULT_EQ_BOUND,
            )
            diag_rows.append(
                dict(
                    group=high,
                    baseline=low,
                    comparison=f"{high} - {low}",
                    role=role,
                    in_holm_family=False,
                    measure=measure,
                    holm_p=None,
                    **cmp,
                    tost_conclusion=p1_tost_conclusion(
                        cmp["delta"], cmp["p_two_sided"], cmp["tost_p"], alpha=0.05, eq_bound=DEFAULT_EQ_BOUND
                    ),
                )
            )

    # Save daily IC table
    ic_frames = [
        df_ic.with_columns(pl.lit(g).alias("group"), pl.lit(m).alias("measure"))
        for (g, m), df_ic in daily_ics.items()
    ]
    pl.concat(ic_frames, how="vertical").write_parquet(RESULTS_DIR / "daily_ic.parquet", compression="zstd")

    output_gib = dir_size_gib(P1_DIR)
    if output_gib > MAX_OUTPUT_GIB:
        raise RuntimeError(f"Output directory size {output_gib:.3f} GiB exceeded {MAX_OUTPUT_GIB:.1f} GiB limit")

    summary = dict(
        protocol="L5_P1_PREREG.md (frozen pre-registration)",
        fold=FOLD_YEAR,
        validation_year=VAL_YEAR,
        test_access=False,
        holdout_access=False,
        eq_bound=DEFAULT_EQ_BOUND,
        hac_lags=DEFAULT_LAGS,
        holm_family_size=len(holm_rows),
        group_stats=group_stats,
        holm_comparisons=holm_rows,
        diagnostic_comparisons=diag_rows,
        extraction_info=extraction_info,
        group_metas={
            g: {k: v for k, v in m.items() if k != "feature_importance"}
            for g, m in group_metas.items()
        },
        p1b_top20_features=group_metas["P1-B"]["feature_importance"][:20],
        p1b_l4_total_gain_share=group_metas["P1-B"]["l4_total_gain_share"],
        p1b_l4_total_split_share=group_metas["P1-B"]["l4_total_split_share"],
        p1b_top20_l4_count=group_metas["P1-B"]["top20_l4_count"],
        p1d_top20_features=group_metas["P1-D"]["feature_importance"][:20],
        p1d_l4_total_gain_share=group_metas["P1-D"]["l4_total_gain_share"],
        p1d_top20_l4_count=group_metas["P1-D"]["top20_l4_count"],
        peak_rss_gib=round(peak_rss_overall, 3),
        output_gib=round(output_gib, 4),
        total_seconds=round(total_seconds, 2),
    )
    (RESULTS_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def write_report(summary: dict[str, Any], path: Path | str | None = None) -> Path:
    """Write D:\\quant\\research_reframe\\l5\\p1\\REPORT.md following deliverable requirements."""
    out = Path(path or (P1_DIR / "REPORT.md"))
    gs = summary["group_stats"]
    holm_map = {(r["comparison"], r["measure"]): r for r in summary["holm_comparisons"]}
    diag_map = {(r["comparison"], r["measure"]): r for r in summary["diagnostic_comparisons"]}

    lines: list[str] = [
        "# L5-P1 Report: Strong Nonlinear Learner (LightGBM) Reading Frozen L4 Representations",
        "",
        f"- **Specification:** `D:\\quant\\research_reframe\\l5_design\\L5_P1_PREREG.md` (frozen pre-registration).",
        f"- **Scope & Boundary:** Fold `{summary['fold']}` validating on `{summary['validation_year']}` "
        f"(**{gs['P1-A']['all']['days']}** trading days; **zero** test-year `>= 2025-01-01` or holdout `>= 2026-10-01` access).",
        f"- **Inference:** Daily paired Newey-West HAC (lags={summary['hac_lags']}), two-sided Holm-Bonferroni over the "
        f"pre-registered **2 comparisons (`P1-B - P1-A`, `P1-B - P1-D`) × 2 measures = {summary['holm_family_size']} tests**, "
        f"TOST equivalence bound **|Δ| < {summary['eq_bound']:.3f}**.",
        "- **Power note (pre-registered):** Single validation year (~224 days, MDE ≈ 0.025). Non-significant comparisons where TOST does not pass are strictly *Inconclusive* (un-detected at this precision; cannot conclude no gain).",
        "",
        "## 1. Results Table (All Groups, Both Measures)",
        "",
        "| Group | Description | Measure | Mean Daily IC | SE (HAC6) | Comparison | Δ IC | Paired HAC6 t | Holm p (m=4) | TOST p (|Δ|<0.004) | 90% CI | TOST Conclusion |",
        "|---|---|---|---:|---:|---|---:|---:|---:|---:|---|---|",
    ]

    # P1-A (baseline)
    for m in MEASURES:
        st = gs["P1-A"][m]
        lines.append(
            f"| **P1-A** | C0: 74 L3 (reused E0′) | `{m}` | {st['mean']:.5f} | {st['se']:.5f} | — (baseline) | — | — | — | — | — | Baseline |"
        )

    # P1-B primary comparison (P1-B - P1-A, in Holm family)
    for m in MEASURES:
        st = gs["P1-B"][m]
        r = holm_map[("P1-B - P1-A", m)]
        lines.append(
            f"| **P1-B** | 74 L3 + 128 `pre_100` (primary) | `{m}` | {st['mean']:.5f} | {st['se']:.5f} | `P1-B - P1-A` *(primary)* | "
            f"{r['delta']:+.5f} | {r['hac_t']:+.3f} | **{r['holm_p']:.4f}** | {r['tost_p']:.4f} | "
            f"[{r['ci90_lo']:+.5f}, {r['ci90_hi']:+.5f}] | {r['tost_conclusion']} |"
        )

    # P1-B secondary comparison (P1-B - P1-D, in Holm family)
    for m in MEASURES:
        st = gs["P1-B"][m]
        r = holm_map[("P1-B - P1-D", m)]
        lines.append(
            f"| **P1-B** | 74 L3 + 128 `pre_100` (vs ctrl) | `{m}` | {st['mean']:.5f} | {st['se']:.5f} | `P1-B - P1-D` *(secondary)* | "
            f"{r['delta']:+.5f} | {r['hac_t']:+.3f} | **{r['holm_p']:.4f}** | {r['tost_p']:.4f} | "
            f"[{r['ci90_lo']:+.5f}, {r['ci90_hi']:+.5f}] | {r['tost_conclusion']} |"
        )

    # P1-C diagnostic (P1-C - P1-A, outside Holm family)
    for m in MEASURES:
        st = gs["P1-C"][m]
        r = diag_map[("P1-C - P1-A", m)]
        lines.append(
            f"| **P1-C** | 128 `pre_100` only (diagnostic) | `{m}` | {st['mean']:.5f} | {st['se']:.5f} | `P1-C - P1-A` *(diag)* | "
            f"{r['delta']:+.5f} | {r['hac_t']:+.3f} | — *(raw p={r['p_two_sided']:.4f})* | {r['tost_p']:.4f} | "
            f"[{r['ci90_lo']:+.5f}, {r['ci90_hi']:+.5f}] | {r['tost_conclusion']} |"
        )

    # P1-D control (P1-D - P1-A, outside Holm family; P1-B - P1-D is in Holm above)
    for m in MEASURES:
        st = gs["P1-D"][m]
        r = diag_map[("P1-D - P1-A", m)]
        lines.append(
            f"| **P1-D** | 74 L3 + 128 `random_frozen` (ctrl) | `{m}` | {st['mean']:.5f} | {st['se']:.5f} | `P1-D - P1-A` *(ctrl)* | "
            f"{r['delta']:+.5f} | {r['hac_t']:+.3f} | — *(raw p={r['p_two_sided']:.4f})* | {r['tost_p']:.4f} | "
            f"[{r['ci90_lo']:+.5f}, {r['ci90_hi']:+.5f}] | {r['tost_conclusion']} |"
        )

    # Section 2: Top 20 features by importance in P1-B
    top20 = summary["p1b_top20_features"]
    top20_l4 = summary["p1b_top20_l4_count"]
    l4_gain_pct = summary["p1b_l4_total_gain_share"] * 100.0
    l4_split_pct = summary["p1b_l4_total_split_share"] * 100.0

    lines += [
        "",
        "## 2. Top 20 Features by Importance in P1-B (Split-Gain at Selected Iteration)",
        "",
        f"- **L4 (`pre_100`) features in Top 20:** **{top20_l4} / 20**.",
        f"- **Total L4 (`pre_100`) importance across all 128 dims:** **{l4_gain_pct:.2f}%** of total split gain "
        f"(**{l4_split_pct:.2f}%** of total splits); remaining **{100.0 - l4_gain_pct:.2f}%** from the 74 L3 features.",
        f"- *(Reference control P1-D `random_frozen`)*: **{summary['p1d_top20_l4_count']} / 20** in top 20, "
        f"**{summary['p1d_l4_total_gain_share'] * 100.0:.2f}%** total split gain across all 128 random dims.",
        "",
        "| Rank | Feature | Source | Family | Split Gain | Gain Share | Splits | Split Share |",
        "|---:|---|---|---|---:|---:|---:|---:|",
    ]

    for row in top20:
        src_label = "L4 (`pre_100`)" if row["source"] == "L4_rep" else "L3"
        lines.append(
            f"| {row['rank']} | `{row['feature']}` | {src_label} | {row['family']} | "
            f"{row['gain']:.2f} | {row['gain_share']*100:.2f}% | {row['splits']} | {row['split_share']*100:.2f}% |"
        )

    # Section 3: Deviations from specification
    pre_ext = summary["extraction_info"]["pre_100"]
    rnd_ext = summary["extraction_info"]["random_frozen"]
    lines += [
        "",
        "## 3. Deviations from Specification",
        "",
        "**None.** All pre-registered specifications in `L5_P1_PREREG.md` and task constraints were followed strictly:",
        "",
        f"- **Exact C0 reuse (P1-A):** Directly reused fold 2025 C0 predictions (`fold2025_C0.parquet`) and validation reference (`fold2025_valid_ref.parquet`) from `l5/e0/results/predictions/` after verifying bit-identical `(symbol, date)` alignment against `2025_H5_valid.parquet`.",
        "- **Exact C0 hyperparameters:** Identical 4-point grid (`num_leaves ∈ {15, 63}`, `min_child_samples ∈ {200, 2000}`), `n_estimators=300`, `learning_rate=0.05`, `colsample_bytree=0.7`, `reg_lambda=10.0`, `patience=30`, `n_jobs=6`, `deterministic=True`, `force_col_wise=True`, `random_state=20261128`, even-day training subsample capped at 1024 stocks/day. No post-hoc tuning.",
        f"- **Missing representation policy:** Alignment preserves every `(symbol, date)` row and leaves any missing representation as `NaN` for LightGBM (C0 median imputation applied strictly to the 74 L3 columns, never to the 128 L4 columns). On fold 2025, actual missing representation rows were **{pre_ext['missing_train_rows']}** (train) / **{pre_ext['missing_valid_rows']}** (valid) for `pre_100` and **{rnd_ext['missing_train_rows']}** (train) / **{rnd_ext['missing_valid_rows']}** (valid) for `random_frozen`.",
        f"- **Resource & data boundaries:** Zero test-year (`>= 2025-01-01`) or sealed holdout (`>= 2026-10-01`) reads; `POLARS_MAX_THREADS=3`; LightGBM threads = 6; peak process-tree RSS = **{summary['peak_rss_gib']:.2f} GiB** (≤ 5 GiB); `l5/p1` total output size = **{summary['output_gib']*1024:.1f} MiB** (≤ 1 GiB).",
        "",
        "## 4. Selected Hyperparameters & Training Summary (Fold 2025, Val 2024)",
        "",
        "| Group | Features | Selected Params | Best Iter | Val IC (`ex_open_limit`) | Val IC (`all`) | Fit Time (s) |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]

    for g in GROUPS:
        gm = summary["group_metas"][g]
        p = gm["selected_params"]
        p_str = f"leaves={p['num_leaves']}, min_child={p['min_child_samples']}"
        lines.append(
            f"| **{g}** | {gm['n_features']} | `{p_str}` | {gm['best_iteration']} | "
            f"{gm['validation_rankic_ex']:.5f} | {gm['validation_rankic_all']:.5f} | {gm['seconds']:.1f} |"
        )

    lines.append("")
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def run_p1() -> dict[str, Any]:
    """Execute L5-P1 end-to-end within <= 5 GiB process-tree RSS and <= 1 GiB disk output."""
    t_start = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    disk_check()

    meta = load_fold2025_meta()
    peak_rss = check_resource_bounds("after_meta")

    n_tr = len(meta["train_keys"])
    n_va = len(meta["valid_keys"])
    n_l3 = len(BASE_74)
    n_tot = n_l3 + L4_DIM

    group_metas: dict[str, dict[str, Any]] = {
        "P1-A": json.loads(E0_FOLD2025_C0_META.read_text(encoding="utf-8")),
    }
    extraction_info: dict[str, Any] = {}

    # 1. Extract pre_100 representations once (~0.86 GB) and run P1-C (128 features only)
    h_tr_pre, h_va_pre, pre_info = extract_representations_aligned("pre_100", meta)
    extraction_info["pre_100"] = pre_info
    peak_rss = max(peak_rss, check_resource_bounds("after_extract_pre100"))

    p1c_names = l4_feature_names("pre_100", L4_DIM)
    pred_c, meta_c = fit_group_lgbm(
        group="P1-C",
        xtr=h_tr_pre,
        xv=h_va_pre,
        y_train=meta["y_train"],
        y_valid=meta["y_valid"],
        raw_valid=meta["raw_valid"],
        day_valid=meta["day_valid"],
        ex_mask_valid=meta["ex_mask_valid"],
        feature_names=p1c_names,
        extra_meta=dict(
            encoder="pre_100",
            missing_rep_train_rows=pre_info["missing_train_rows"],
            missing_rep_valid_rows=pre_info["missing_valid_rows"],
        ),
    )
    meta["valid_keys"].with_columns(pl.Series("prediction", pred_c, dtype=pl.Float32)).write_parquet(
        PRED_DIR / f"fold{FOLD_YEAR}_P1-C.parquet", compression="zstd"
    )
    (PRED_DIR / f"fold{FOLD_YEAR}_P1-C.json").write_text(json.dumps(meta_c, indent=2), encoding="utf-8")
    group_metas["P1-C"] = meta_c
    peak_rss = max(peak_rss, float(meta_c["peak_rss_gib"]))
    del pred_c
    gc.collect()

    # 2. Move pre_100 into 202-col buffers one split at a time to minimize transient RAM,
    #    then populate L3 74 features and impute ONLY the 74 L3 columns (leaving L4 untouched).
    xtr_202 = np.empty((n_tr, n_tot), dtype=np.float32)
    xtr_202[:, n_l3:] = h_tr_pre
    del h_tr_pre
    gc.collect()

    xv_202 = np.empty((n_va, n_tot), dtype=np.float32)
    xv_202[:, n_l3:] = h_va_pre
    del h_va_pre
    gc.collect()

    populate_l3_features(
        meta["train_keys"],
        meta["valid_keys"],
        dest_tr=xtr_202[:, :n_l3],
        dest_va=xv_202[:, :n_l3],
        n_symbol_buckets=8,
    )
    impute_l3_only(xtr_202[:, :n_l3], xv_202[:, :n_l3])
    peak_rss = max(peak_rss, check_resource_bounds("after_assemble_p1b"))

    # 3. Run P1-B (74 L3 + 128 pre_100 = 202 features)
    p1b_names = list(BASE_74) + l4_feature_names("pre_100", L4_DIM)
    pred_b, meta_b = fit_group_lgbm(
        group="P1-B",
        xtr=xtr_202,
        xv=xv_202,
        y_train=meta["y_train"],
        y_valid=meta["y_valid"],
        raw_valid=meta["raw_valid"],
        day_valid=meta["day_valid"],
        ex_mask_valid=meta["ex_mask_valid"],
        feature_names=p1b_names,
        extra_meta=dict(
            encoder="pre_100",
            missing_rep_train_rows=pre_info["missing_train_rows"],
            missing_rep_valid_rows=pre_info["missing_valid_rows"],
        ),
    )
    meta["valid_keys"].with_columns(pl.Series("prediction", pred_b, dtype=pl.Float32)).write_parquet(
        PRED_DIR / f"fold{FOLD_YEAR}_P1-B.parquet", compression="zstd"
    )
    (PRED_DIR / f"fold{FOLD_YEAR}_P1-B.json").write_text(json.dumps(meta_b, indent=2), encoding="utf-8")
    group_metas["P1-B"] = meta_b
    peak_rss = max(peak_rss, float(meta_b["peak_rss_gib"]))
    del pred_b
    gc.collect()

    # 4. Overwrite the L4 slice in-place with random_frozen (reusing the exact imputed L3 74 slice!)
    #    and run P1-D (74 L3 + 128 random_frozen = 202 features)
    _, _, rnd_info = extract_representations_aligned(
        "random_frozen",
        meta,
        dest_tr=xtr_202[:, n_l3:],
        dest_va=xv_202[:, n_l3:],
    )
    extraction_info["random_frozen"] = rnd_info
    peak_rss = max(peak_rss, check_resource_bounds("after_extract_random_frozen"))

    p1d_names = list(BASE_74) + l4_feature_names("random_frozen", L4_DIM)
    pred_d, meta_d = fit_group_lgbm(
        group="P1-D",
        xtr=xtr_202,
        xv=xv_202,
        y_train=meta["y_train"],
        y_valid=meta["y_valid"],
        raw_valid=meta["raw_valid"],
        day_valid=meta["day_valid"],
        ex_mask_valid=meta["ex_mask_valid"],
        feature_names=p1d_names,
        extra_meta=dict(
            encoder="random_frozen",
            missing_rep_train_rows=rnd_info["missing_train_rows"],
            missing_rep_valid_rows=rnd_info["missing_valid_rows"],
        ),
    )
    meta["valid_keys"].with_columns(pl.Series("prediction", pred_d, dtype=pl.Float32)).write_parquet(
        PRED_DIR / f"fold{FOLD_YEAR}_P1-D.parquet", compression="zstd"
    )
    (PRED_DIR / f"fold{FOLD_YEAR}_P1-D.json").write_text(json.dumps(meta_d, indent=2), encoding="utf-8")
    group_metas["P1-D"] = meta_d
    peak_rss = max(peak_rss, float(meta_d["peak_rss_gib"]))

    del xtr_202, xv_202, pred_d
    gc.collect()

    total_seconds = time.perf_counter() - t_start
    summary = evaluate_p1_results(
        group_metas=group_metas,
        extraction_info=extraction_info,
        peak_rss_overall=peak_rss,
        total_seconds=total_seconds,
    )
    report_path = write_report(summary)

    log_attempt(
        {
            "status": "summary_completed",
            "total_fits": len(GRID) * 3,
            "total_seconds": round(total_seconds, 2),
            "peak_rss_gib": round(peak_rss, 3),
            "output_gib": summary["output_gib"],
            "holm_comparisons": [
                {
                    "comparison": r["comparison"],
                    "measure": r["measure"],
                    "delta": r["delta"],
                    "hac_t": r["hac_t"],
                    "holm_p": r["holm_p"],
                    "tost_p": r["tost_p"],
                    "tost_conclusion": r["tost_conclusion"],
                }
                for r in summary["holm_comparisons"]
            ],
            "p1b_top20_l4_count": summary["p1b_top20_l4_count"],
            "p1b_l4_total_gain_share": summary["p1b_l4_total_gain_share"],
            "report_path": str(report_path),
        }
    )
    print(f"[DONE] L5-P1 complete in {total_seconds:.1f}s. Report: {report_path}", flush=True)
    return summary


if __name__ == "__main__":
    run_p1()
