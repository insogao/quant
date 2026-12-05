"""L7 Module P Step 2 runner: MKT6 + PATMOM LightGBM evaluation and V0/V4 net backtests.

Binding spec:
- D:\\quant\\research_reframe\\l7_design\\L7_SYNTHESIS_v1.0.md Rulings 6 & 7
- Pre-step-2 architect amendment: primary comparison is NESTED:
    (C1_POS + MKT6 + PATMOM) - (C1_POS + MKT6) on `ex_open_limit`
  (one member of the combined L7 Holm m=3 family with Modules T and X).
- Protocol: identical to `D:\\quant\\research_reframe\\l6\\a0\\run_a0.py` (C1_POS features,
  4-point LightGBM grid, folds 2023/2024/2025 validating 2022/2023/2024, even-day
  subsampling CAP=1024, ES rule, `ex_open_limit` and `all` measures, paired HAC6,
  TOST 0.004, `l5/e0/stats.py`).
- Backtest: R0-style net/gross backtest via `D:\\quant\\research_reframe\\decision_v3.py`
  variants V0 (`H=5, 2N`) and V4 (`H=10, 2N`, Module E validation-selected).

Hard constraints:
- CPU ONLY (`CUDA_VISIBLE_DEVICES=""`); process RSS <= 5.0 GiB.
- Never read data >= 2025-01-01 or >= 2026-10-01 (asserted).
- No interpolation.
- Log every fit to `D:\\quant\\research_reframe\\research_log\\attempts.jsonl` (`trial_family="l7_p2"`).
- Never touch `D:\\quant\\qmt`.
"""
from __future__ import annotations

import os

# Hard CPU-only & bounded-thread discipline (other jobs share the machine, incl. a GPU job)
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("POLARS_MAX_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import datetime as dt
import gc
import hashlib
import json
import time
import traceback
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import polars as pl
from lightgbm import LGBMRegressor, early_stopping, log_evaluation

from ...dataset import OUT, disk_check
from ...decision import performance
from ...decision_v2 import COMPONENTS, prepare_market, segment_summary
from ...decision_v3 import PolicyV3, run_ledger
from ...l5.e0.features import BASE_74
from ...l5.e0.runner import GRID, MAX_TREES, PATIENCE
from ...l5.e0.stats import (
    DEFAULT_EQ_BOUND,
    DEFAULT_LAGS,
    hac_stats,
    paired_comparison,
    tost_conclusion,
)
from ...l5.img.config import (
    ATTEMPTS_PATH,
    FOLDS,
    LGBM_THREADS,
    MAX_ALLOWED_DATE,
    MAX_RSS_GIB,
    MEASURES,
    PRED_DIR as IMG_PRED_DIR,
)
from ...l5.img.data import E0_PRED_DIR, build_fold_split, load_dense_panel
from ...l5.img.stage_a_pos import (
    _extract_c0_l3_matrices,
    compute_pos_features_dense,
    pos_feature_names,
)
from ...l5.probe.data import tree_rss_gib
from ...ranking_v2 import SEED, daily_ic, impute
from .data import FORBIDDEN_HOLDOUT_START, FORBIDDEN_TEST_START, PANEL_PATH
from .step2_features import (
    MAX_STEP2_DATE,
    MKT6_DESCRIPTIONS,
    MKT6_NAMES,
    PATMOM_IND_NAMES,
    PATMOM_MKT_NAMES,
    PATMOM_NAMES,
    assert_step2_dates,
    build_patmom_cache,
    build_step2_dense_features,
)

P_DIR: Path = OUT / "l7" / "p"
RESULTS_DIR: Path = P_DIR / "results"
PRED_DIR: Path = RESULTS_DIR / "step2_predictions"
PATMOM_CACHE_PATH: Path = RESULTS_DIR / "patmom_2020_2024.parquet"
SUMMARY_PATH: Path = RESULTS_DIR / "step2_summary.json"
BT_RETURNS_PATH: Path = RESULTS_DIR / "step2_backtest_returns.csv"
BT_COSTS_PATH: Path = RESULTS_DIR / "step2_backtest_costs.csv"

C1_POS_REF_EX_IC: float = 0.11178702927377399

MARKET_COLS: list[str] = [
    "date",
    "symbol",
    "day_id",
    "open",
    "high",
    "low",
    "close",
    "factor",
    "vol20",
    "size_proxy",
    "amount",
    "prev_close",
    "suspect_action",
]


def _sha256_files(paths: list[Path]) -> str:
    h = hashlib.sha256()
    for p in sorted(paths):
        h.update(p.name.encode("utf-8"))
        h.update(p.read_bytes())
    return h.hexdigest()


def _check_rss(stage: str) -> float:
    rss = tree_rss_gib()
    if rss > MAX_RSS_GIB:
        raise MemoryError(f"RSS {rss:.3f} GiB exceeded cap {MAX_RSS_GIB} GiB at {stage}")
    return rss


def log_p2_attempt(row: dict[str, Any], code_sha: str) -> None:
    record = {
        "trial_family": "l7_p2",
        "scope": "l7_p2",
        "experiment": "L7-P-Step2",
        "idea_id": "I019",
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        "test_access": False,
        "holdout_access": False,
        "max_date_read": MAX_STEP2_DATE.isoformat(),
        "code_sha256": code_sha,
        "rss_gib": round(tree_rss_gib(), 3),
        **row,
    }
    with ATTEMPTS_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=str, allow_nan=True, ensure_ascii=False) + "\n")


def _gather_dense(
    feat_dict: dict[str, np.ndarray],
    names: Sequence[str],
    sym_idx: np.ndarray,
    day_id: np.ndarray,
) -> np.ndarray:
    if not names:
        return np.empty((len(sym_idx), 0), dtype=np.float32)
    return np.column_stack([feat_dict[k][sym_idx, day_id] for k in names]).astype(np.float32)


def _block_gain_breakdown(
    feat_names: list[str],
    gains: np.ndarray,
    pos_set: set[str],
    mkt6_set: set[str],
    pat_mkt_set: set[str],
    pat_ind_set: set[str],
) -> dict[str, float]:
    tot = max(float(gains.sum()), 1e-12)
    b_l3 = b_pos = b_mkt = b_pmkt = b_pind = 0.0
    for name, g in zip(feat_names, gains):
        gv = float(g)
        if name in pos_set:
            b_pos += gv
        elif name in mkt6_set:
            b_mkt += gv
        elif name in pat_mkt_set:
            b_pmkt += gv
        elif name in pat_ind_set:
            b_pind += gv
        else:
            b_l3 += gv
    return {
        "L3_74": b_l3 / tot,
        "POS_15": b_pos / tot,
        "MKT6_6": b_mkt / tot,
        "PATMOM_MKT_5": b_pmkt / tot,
        "PATMOM_IND_5": b_pind / tot,
        "PATMOM_ALL": (b_pmkt + b_pind) / tot,
    }


def fit_step2_lgbm(
    group: str,
    fold_year: int,
    xtr_base: np.ndarray,
    xv_base: np.ndarray,
    base_names: list[str],
    xtr_extra: np.ndarray,
    xv_extra: np.ndarray,
    extra_names: list[str],
    y_train: np.ndarray,
    y_valid: np.ndarray,
    raw_valid: np.ndarray,
    day_valid: np.ndarray,
    ex_mask_valid: np.ndarray,
    code_sha: str,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run exact A0 / C0 4-point LightGBM grid on `[L3_74 (median-imputed), extra (native NaN)]`."""
    disk_check()
    xtr_b = xtr_base.copy()
    xv_b = xv_base.copy()
    impute(xtr_b, xv_b, np.empty((0, xtr_b.shape[1]), dtype=np.float32))

    xtr = np.hstack([xtr_b, xtr_extra.astype(np.float32, copy=False)])
    xv = np.hstack([xv_b, xv_extra.astype(np.float32, copy=False)])
    del xtr_b, xv_b
    gc.collect()

    n_base = len(base_names)
    feat_names = list(base_names) + list(extra_names)
    pos_set = set(pos_feature_names())
    mkt6_set = set(MKT6_NAMES)
    pat_mkt_set = set(PATMOM_MKT_NAMES)
    pat_ind_set = set(PATMOM_IND_NAMES)

    start_all = time.perf_counter()
    best: tuple[float, np.ndarray, dict[str, Any], int, dict[str, Any], list[dict[str, Any]], dict[str, float]] | None = None
    trial_logs: list[dict[str, Any]] = []

    for params in GRID:
        t0 = time.perf_counter()
        base_log = dict(
            stage="l7_p2",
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
        log_p2_attempt({**base_log, "status": "started"}, code_sha)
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
            extra_gain_share = float(gains[n_base:].sum() / max(total_gain, 1e-12)) if extra_names else 0.0
            block_shares = _block_gain_breakdown(
                feat_names, gains, pos_set, mkt6_set, pat_mkt_set, pat_ind_set
            )
            extra_imp = [
                dict(
                    feature=extra_names[j],
                    gain=float(gains[n_base + j]),
                    gain_share=float(gains[n_base + j] / max(total_gain, 1e-12)),
                )
                for j in range(len(extra_names))
            ]

            t_rec = dict(
                params=params,
                validation_rankic_all=val_all,
                validation_rankic_ex=val_ex,
                best_iteration=best_iter,
                extra_gain_share=extra_gain_share,
                block_gain_shares=block_shares,
                seconds=secs,
            )
            trial_logs.append(t_rec)
            log_p2_attempt(
                {
                    **base_log,
                    "status": "completed",
                    "validation_rankic": val_all,
                    "validation_rankic_ex": val_ex,
                    "best_iteration": best_iter,
                    "extra_gain_share": extra_gain_share,
                    "block_gain_shares": block_shares,
                    "seconds": secs,
                },
                code_sha,
            )
            if best is None or score > best[0]:
                best = (
                    score,
                    pv,
                    params,
                    best_iter,
                    dict(val_all=val_all, val_ex=val_ex, extra_gain_share=extra_gain_share),
                    extra_imp,
                    block_shares,
                )
            del model
            gc.collect()
        except Exception:
            log_p2_attempt(
                {**base_log, "status": "failed", "seconds": time.perf_counter() - t0, "error": traceback.format_exc()},
                code_sha,
            )
            raise

    assert best is not None
    _, best_pred, best_params, best_iter, best_ics, best_extra_imp, best_blocks = best
    total_secs = time.perf_counter() - start_all
    meta = dict(
        stage="l7_p2",
        fold=fold_year,
        validation_year=fold_year - 1,
        group=group,
        n_features=len(feat_names),
        n_base_features=n_base,
        n_extra_features=len(extra_names),
        selected_params=best_params,
        best_iteration=best_iter,
        validation_rankic_all=best_ics["val_all"],
        validation_rankic_ex=best_ics["val_ex"],
        extra_gain_share=best_ics["extra_gain_share"],
        block_gain_shares=best_blocks,
        extra_importance=best_extra_imp,
        train_rows=int(len(xtr)),
        valid_rows=int(len(xv)),
        seconds=total_secs,
        trials=trial_logs,
    )
    log_p2_attempt({**meta, "status": "selected"}, code_sha)
    print(
        f"[P2 {group:<24s}] fold={fold_year} (val={fold_year-1}) P={len(feat_names):3d} "
        f"IC_all={best_ics['val_all']:.5f} IC_ex={best_ics['val_ex']:.5f} "
        f"MKT6={best_blocks['MKT6_6']*100:4.1f}% PAT={best_blocks['PATMOM_ALL']*100:4.1f}% "
        f"trees={best_iter:3d} {total_secs:.1f}s RSS={tree_rss_gib():.2f}G",
        flush=True,
    )
    del xtr, xv
    gc.collect()
    return best_pred, meta


def _load_arm_predictions(arm_key: str) -> pl.DataFrame:
    parts: list[pl.DataFrame] = []
    for f in FOLDS:
        df = pl.read_parquet(PRED_DIR / f"fold{f}_{arm_key}.parquet")
        assert_step2_dates(df, f"pred_{arm_key}_fold{f}")
        assert df["date"].dt.year().unique().to_list() == [f - 1]
        parts.append(df.select("date", "symbol", "prediction"))
    out = pl.concat(parts, how="vertical")
    assert_step2_dates(out, f"pred_{arm_key}_pooled")
    return out


def _summarize_backtest_daily(
    d: pd.DataFrame,
    arm: str,
    variant: str,
    basis: str,
    capital: float,
) -> list[dict[str, Any]]:
    d = d.copy()
    d["prev_nav"] = d["nav"].shift(1, fill_value=float(capital))
    d["one_way_daily_turnover"] = 0.5 * d["turnover_notional"] / d["prev_nav"].replace(0.0, np.nan)
    ref_segs = {r["segment"]: r for r in segment_summary(d, f"{arm}_{variant}_{basis}")}
    slices: list[tuple[str, pd.DataFrame]] = [
        ("ALL", d),
        ("S2", d[(d["date"] >= pd.Timestamp("2022-01-01")) & (d["date"] < pd.Timestamp("2024-01-01"))]),
        ("2022", d[d["date"].dt.year == 2022]),
        ("2023", d[d["date"].dt.year == 2023]),
        ("2024", d[d["date"].dt.year == 2024]),
    ]
    rows: list[dict[str, Any]] = []
    for seg, z in slices:
        perf = performance(z["return_"])
        if seg in ref_segs:
            for k in ("days", "annual_return", "max_drawdown", "sharpe", "cumulative"):
                v1, v2 = perf[k], ref_segs[seg][k]
                if pd.isna(v1) and pd.isna(v2):
                    continue
                assert abs(float(v1) - float(v2)) < 1e-12
        daily_to = float(z["one_way_daily_turnover"].mean()) if len(z) else np.nan
        ann_to = float(daily_to * 252.0) if np.isfinite(daily_to) else np.nan
        fee_drag_ann = float((z["cost"] / z["prev_nav"]).mean() * 252.0) if len(z) else np.nan
        rows.append(
            dict(
                arm=arm,
                variant=variant,
                basis=basis,
                segment=seg,
                **perf,
                annual_turnover=ann_to,
                fee_drag_ann=fee_drag_ann,
                orders=int(z["buys"].sum() + z["sells"].sum()) if len(z) else 0,
                total_cost=float(z["cost"].sum()) if len(z) else 0.0,
            )
        )
    return rows


def run_v0_v4_backtests(
    arms: Sequence[tuple[str, str]],
    code_sha: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run R0-style net and gross backtests via decision_v3.py variants V0 and V4."""
    t0 = time.perf_counter()
    mkt = (
        pl.scan_parquet(PANEL_PATH)
        .filter((pl.col("date") >= pl.lit(dt.date(2020, 1, 2))) & (pl.col("date") <= pl.lit(MAX_STEP2_DATE)))
        .select(MARKET_COLS)
        .collect(engine="streaming")
    )
    assert_step2_dates(mkt, "backtest_market_panel")
    prepared = prepare_market(mkt)
    del mkt
    gc.collect()
    _check_rss("after_prepare_market")

    base_kw = dict(
        n=50,
        structure="single",
        buffer=True,
        costfree=False,
        buy_blocks=True,
        sell_blocks=True,
        stale_days=None,
        lots=True,
        capital=1e6,
        adjust_limit_reference=True,
        limit_mode="price_band",
        sort_sell_cashflows=True,
        last_known_cost_fallback=True,
        block_opening_limit=True,
        spread_mode="tick",
        exposure_band=0.20,
    )
    policies: dict[str, PolicyV3] = {
        "V0": PolicyV3(**base_kw, h=5, execution_mode="buffer", buffer_mult=2.0),
        "V4": PolicyV3(**base_kw, h=10, execution_mode="buffer", buffer_mult=2.0),
    }

    ret_rows: list[dict[str, Any]] = []
    cost_rows: list[dict[str, Any]] = []

    for arm_key, arm_label in arms:
        pred_df = _load_arm_predictions(arm_key)
        for vname, pol in policies.items():
            for basis, costfree in (("net", False), ("gross", True)):
                pol_run = replace(pol, costfree=costfree)
                d, t, st = run_ledger(
                    None,
                    pred_df,
                    pol_run,
                    prepared=prepared,
                    record=True,
                    exposure=None,
                    max_allowed_date=MAX_STEP2_DATE,
                )
                assert d["cash"].min() >= -1e-7 and d["nav"].min() > 0.0
                assert st["max_cash_identity_error"] < 1e-4
                assert abs(st["final_asset_pnl_identity_error"]) < 1e-4

                seg_rows = _summarize_backtest_daily(d, arm_label, vname, basis, pol_run.capital)
                ret_rows.extend(seg_rows)

                if basis == "net":
                    orders = t[t["event"].isin(["buy", "sell"])] if len(t) else pd.DataFrame()
                    comps = {k: float(orders[k].sum()) if len(orders) else 0.0 for k in COMPONENTS}
                    total_fee = float(orders["fee"].sum()) if len(orders) else 0.0
                    total_notional = float(orders["notional"].sum()) if len(orders) else 0.0
                    prev_nav = d["nav"].shift(1, fill_value=1e6)
                    ann_to = float((0.5 * d["turnover_notional"] / prev_nav).mean() * 252.0)
                    fee_drag_ann = float((d["cost"] / prev_nav).mean() * 252.0)
                    cost_rows.append(
                        {
                            "arm": arm_label,
                            "variant": vname,
                            **comps,
                            "total_fee": total_fee,
                            "weighted_roundtrip_bps": float(2.0 * total_fee / total_notional * 1e4) if total_notional > 0 else np.nan,
                            "annual_turnover": ann_to,
                            "fee_drag_ann": fee_drag_ann,
                            "trades": int(st["trades"]),
                            "buffer_retentions": int(st.get("buffer_retentions", 0)),
                            "blocked_buy": int(st.get("blocked_buy", 0)),
                            "blocked_sell": int(st.get("blocked_sell", 0)),
                            "terminal_nav": float(st["terminal_nav"]),
                            "max_cash_identity_error": float(st["max_cash_identity_error"]),
                            "final_asset_pnl_identity_error": float(st["final_asset_pnl_identity_error"]),
                        }
                    )
                    all_row = [r for r in seg_rows if r["segment"] == "ALL"][0]
                    print(
                        f"[P2 BT {arm_label:<28s} {vname} net] "
                        f"Ann={all_row['annual_return']:+.2%} MDD={all_row['max_drawdown']:.2%} "
                        f"Sharpe={all_row['sharpe']:.3f} TO={all_row['annual_turnover']:.2f}x "
                        f"RSS={tree_rss_gib():.2f}G",
                        flush=True,
                    )
        del pred_df
        gc.collect()

    log_p2_attempt(
        {
            "stage": "l7_p2_backtest",
            "status": "completed",
            "fits": 0,
            "variants": ["V0", "V4"],
            "arms": [lbl for _, lbl in arms],
            "seconds": time.perf_counter() - t0,
        },
        code_sha,
    )
    return ret_rows, cost_rows


def run_step2() -> dict[str, Any]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)

    code_sha = _sha256_files(
        [
            P_DIR / "data.py",
            P_DIR / "patterns.py",
            P_DIR / "step2_features.py",
            P_DIR / "run_step2.py",
        ]
    )[:12]

    t_start = time.perf_counter()
    peak_rss = _check_rss("start")

    # Phase 1: Build PATMOM cache BEFORE loading DensePanel to keep peak RSS well under 5 GiB
    t_pat = time.perf_counter()
    pat_cache_meta = build_patmom_cache(PATMOM_CACHE_PATH)
    peak_rss = max(peak_rss, _check_rss("after_patmom_cache"))
    print(
        f"[P2] PATMOM cache ready in {time.perf_counter() - t_pat:.1f}s "
        f"(RSS={tree_rss_gib():.2f} GiB, peak={peak_rss:.2f} GiB)",
        flush=True,
    )

    # Phase 2: Load DensePanel (<= 2024-12-31), POS (15), MKT6 (6), PATMOM (10)
    t_load = time.perf_counter()
    panel = load_dense_panel(MAX_ALLOWED_DATE)
    assert panel.max_date < FORBIDDEN_TEST_START and panel.max_date < FORBIDDEN_HOLDOUT_START
    pos_all_names = pos_feature_names()
    pos_dense = compute_pos_features_dense(panel)
    step2_dense, feat_audit = build_step2_dense_features(panel, cache_path=PATMOM_CACHE_PATH)
    all_extra_dense: dict[str, np.ndarray] = {**pos_dense, **step2_dense}
    peak_rss = max(peak_rss, _check_rss("after_dense_features"))
    print(
        f"[P2] DensePanel ({panel.n_symbols} syms x {panel.n_days} days) + 15 POS + 6 MKT6 + 10 PATMOM "
        f"loaded in {time.perf_counter() - t_load:.1f}s (RSS={tree_rss_gib():.2f} GiB, peak={peak_rss:.2f} GiB)",
        flush=True,
    )

    # Frozen 5 arms
    arm_specs: list[tuple[str, str, list[str]]] = [
        ("C1_POS", "C1_POS", pos_all_names),
        ("C1_POS_MKT6", "C1_POS+MKT6", pos_all_names + list(MKT6_NAMES)),
        ("C1_POS_MKT6_PATMOM", "C1_POS+MKT6+PATMOM", pos_all_names + list(MKT6_NAMES) + list(PATMOM_NAMES)),
        ("C1_POS_PATMOM", "C1_POS+PATMOM", pos_all_names + list(PATMOM_NAMES)),
        (
            "C1_POS_MKT6_PATMOM_MKT",
            "C1_POS+MKT6+PATMOM_market_only",
            pos_all_names + list(MKT6_NAMES) + list(PATMOM_MKT_NAMES),
        ),
    ]

    fold_metas: dict[str, list[dict[str, Any]]] = {label: [] for _, label, _ in arm_specs}
    feature_nan_rates: dict[str, dict[str, float]] = {}

    # Phase 3: Run 3 walk-forward validation folds (2023/2024/2025 -> val 2022/2023/2024)
    for fold_year in FOLDS:
        peak_rss = max(peak_rss, _check_rss(f"fold_{fold_year}_start"))
        pending = [
            spec
            for spec in arm_specs
            if not ((PRED_DIR / f"fold{fold_year}_{spec[0]}.parquet").exists() and (PRED_DIR / f"fold{fold_year}_{spec[0]}.json").exists())
        ]
        if not pending:
            for key, label, _ in arm_specs:
                fold_metas[label].append(json.loads((PRED_DIR / f"fold{fold_year}_{key}.json").read_text(encoding="utf-8")))
            print(f"[P2] Reusing all existing predictions for fold {fold_year}", flush=True)
            continue

        split = build_fold_split(fold_year, panel)
        xtr_l3, xv_l3 = _extract_c0_l3_matrices(fold_year, split.tr_row_pos, split.va_row_pos, split.n_total_rows)
        peak_rss = max(peak_rss, _check_rss(f"fold_{fold_year}_after_l3"))

        # Record MKT6 & PATMOM NaN / non-zero rates on this fold
        new_cols = list(MKT6_NAMES) + list(PATMOM_NAMES)
        new_tr = _gather_dense(step2_dense, new_cols, split.tr_sym_idx, split.tr_day_id)
        new_va = _gather_dense(step2_dense, new_cols, split.va_sym_idx, split.va_day_id)
        feature_nan_rates[str(fold_year)] = {
            **{f"tr_nan_{k}": float(np.isnan(new_tr[:, j]).mean()) for j, k in enumerate(new_cols)},
            **{f"va_nan_{k}": float(np.isnan(new_va[:, j]).mean()) for j, k in enumerate(new_cols)},
            **{
                f"va_nz_{k}": float((np.isfinite(new_va[:, j]) & (new_va[:, j] != 0.0)).mean())
                for j, k in enumerate(new_cols)
            },
        }
        del new_tr, new_va

        for key, label, extra_names in arm_specs:
            pred_file = PRED_DIR / f"fold{fold_year}_{key}.parquet"
            meta_file = PRED_DIR / f"fold{fold_year}_{key}.json"
            if pred_file.exists() and meta_file.exists():
                fold_metas[label].append(json.loads(meta_file.read_text(encoding="utf-8")))
                continue

            peak_rss = max(peak_rss, _check_rss(f"fold_{fold_year}_{key}"))
            xtr_ex = _gather_dense(all_extra_dense, extra_names, split.tr_sym_idx, split.tr_day_id)
            xv_ex = _gather_dense(all_extra_dense, extra_names, split.va_sym_idx, split.va_day_id)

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
            del xtr_ex, xv_ex, preds
            gc.collect()

        del split, xtr_l3, xv_l3
        gc.collect()

    # Release dense feature arrays before backtest phase
    del panel, pos_dense, step2_dense, all_extra_dense
    gc.collect()
    peak_rss = max(peak_rss, _check_rss("after_lgbm_cleanup"))

    # Phase 4: Pooled 672-day IC evaluation & C1_POS reproduction gate
    daily_ics: dict[tuple[str, str], pl.DataFrame] = {}
    by_fold: dict[tuple[str, str, int], dict[str, Any]] = {}
    c1_gate_checks: dict[str, float] = {}

    for key, label, _ in arm_specs:
        for measure in MEASURES:
            parts: list[pl.DataFrame] = []
            for fold_year in FOLDS:
                ref = pl.read_parquet(E0_PRED_DIR / f"fold{fold_year}_valid_ref.parquet")
                pred = pl.read_parquet(PRED_DIR / f"fold{fold_year}_{key}.parquet")
                assert ref["symbol"].equals(pred["symbol"]) and ref["date"].equals(pred["date"])

                if key == "C1_POS" and measure == "ex_open_limit":
                    frozen_pos = pl.read_parquet(IMG_PRED_DIR / f"fold{fold_year}_POS.parquet")
                    max_diff = float(np.max(np.abs(pred["prediction"].to_numpy() - frozen_pos["prediction"].to_numpy())))
                    c1_gate_checks[f"fold{fold_year}_max_pred_diff"] = max_diff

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
                by_fold[(label, measure, fold_year)] = hac_stats(di["ic"].to_numpy(), lags=DEFAULT_LAGS)
            pooled = pl.concat(parts, how="vertical").sort("day")
            assert pooled["day"].n_unique() == len(pooled) == 672
            daily_ics[(label, measure)] = pooled

    group_stats: dict[str, Any] = {}
    for _, label, _ in arm_specs:
        group_stats[label] = {}
        for measure in MEASURES:
            st = hac_stats(daily_ics[(label, measure)]["ic"].to_numpy(), lags=DEFAULT_LAGS)
            group_stats[label][measure] = {
                **st,
                "by_fold": {str(f): by_fold[(label, measure, f)] for f in FOLDS},
            }

    # Gate assertion: reproduced C1_POS MUST match 0.11179 ex_open_limit
    c1_repro_ex = float(group_stats["C1_POS"]["ex_open_limit"]["mean"])
    c1_diff = abs(c1_repro_ex - C1_POS_REF_EX_IC)
    c1_gate_checks["reproduced_ex_ic"] = c1_repro_ex
    c1_gate_checks["reference_ex_ic"] = C1_POS_REF_EX_IC
    c1_gate_checks["abs_ic_diff"] = c1_diff
    c1_gate_checks["passed"] = bool(c1_diff < 1e-5)
    print(
        f"[P2 GATE] C1_POS reproduced ex_open_limit IC = {c1_repro_ex:.6f} "
        f"(ref = {C1_POS_REF_EX_IC:.6f}, |diff| = {c1_diff:.2e}) -> "
        f"{'PASSED' if c1_gate_checks['passed'] else 'FAILED'}",
        flush=True,
    )
    assert c1_gate_checks["passed"], f"C1_POS reproduction gate failed: {c1_gate_checks}"

    def _compare(a: str, b: str, comp_label: str, measure: str) -> dict[str, Any]:
        cmp = paired_comparison(
            daily_ics[(a, measure)],
            daily_ics[(b, measure)],
            key_col="day",
            lags=DEFAULT_LAGS,
            eq_bound=DEFAULT_EQ_BOUND,
        )
        bf_delta: dict[str, Any] = {}
        for fold_year in FOLDS:
            da = daily_ics[(a, measure)].filter(pl.col("fold") == fold_year)
            db = daily_ics[(b, measure)].filter(pl.col("fold") == fold_year)
            bf_delta[str(fold_year)] = paired_comparison(
                da, db, key_col="day", lags=DEFAULT_LAGS, eq_bound=DEFAULT_EQ_BOUND
            )
        return dict(comparison=comp_label, a=a, b=b, measure=measure, **cmp, by_fold=bf_delta)

    # Primary comparison: NESTED (C1_POS + MKT6 + PATMOM) - (C1_POS + MKT6) on ex_open_limit
    # Member of combined L7 Holm family m = 3 with Modules T and X (Ruling 7).
    primary_ex = _compare(
        "C1_POS+MKT6+PATMOM",
        "C1_POS+MKT6",
        "(C1_POS + MKT6 + PATMOM) - (C1_POS + MKT6)",
        "ex_open_limit",
    )
    primary_ex["holm_family_note"] = "1 of 3 members of combined L7 Holm family {T, X, P} on ex_open_limit (m=3)"
    primary_ex["bonferroni_m3_p_bound"] = min(1.0, 3.0 * float(primary_ex["p_two_sided"]))
    primary_ex["tost_conclusion_unadj"] = tost_conclusion(
        primary_ex["delta"], primary_ex["p_two_sided"], primary_ex["tost_p"], alpha=0.05, eq_bound=DEFAULT_EQ_BOUND
    )
    primary_ex["tost_conclusion_m3_worstcase"] = tost_conclusion(
        primary_ex["delta"], primary_ex["bonferroni_m3_p_bound"], primary_ex["tost_p"], alpha=0.05, eq_bound=DEFAULT_EQ_BOUND
    )

    primary_all = _compare(
        "C1_POS+MKT6+PATMOM",
        "C1_POS+MKT6",
        "(C1_POS + MKT6 + PATMOM) - (C1_POS + MKT6)",
        "all",
    )
    primary_all["tost_conclusion_unadj"] = tost_conclusion(
        primary_all["delta"], primary_all["p_two_sided"], primary_all["tost_p"], alpha=0.05, eq_bound=DEFAULT_EQ_BOUND
    )

    descriptive_pairs: list[tuple[str, str, str]] = [
        ("C1_POS+MKT6", "C1_POS", "(C1_POS + MKT6) - C1_POS"),
        ("C1_POS+PATMOM", "C1_POS", "(C1_POS + PATMOM) - C1_POS"),
        ("C1_POS+PATMOM", "C1_POS+MKT6", "(C1_POS + PATMOM) - (C1_POS + MKT6) [Ruling 6 un-nested]"),
        (
            "C1_POS+MKT6+PATMOM_market_only",
            "C1_POS+MKT6",
            "(C1_POS + MKT6 + PATMOM_mkt) - (C1_POS + MKT6)",
        ),
        (
            "C1_POS+MKT6+PATMOM",
            "C1_POS+MKT6+PATMOM_market_only",
            "(C1_POS + MKT6 + PATMOM) - (C1_POS + MKT6 + PATMOM_mkt) [industry increment]",
        ),
        ("C1_POS+MKT6+PATMOM", "C1_POS", "(C1_POS + MKT6 + PATMOM) - C1_POS"),
    ]
    descriptive_comparisons: list[dict[str, Any]] = []
    for a, b, clabel in descriptive_pairs:
        for m in MEASURES:
            r = _compare(a, b, clabel, m)
            r["tost_conclusion_unadj"] = tost_conclusion(
                r["delta"], r["p_two_sided"], r["tost_p"], alpha=0.05, eq_bound=DEFAULT_EQ_BOUND
            )
            descriptive_comparisons.append(r)

    # Phase 5: R0-style V0 and V4 net/gross backtests via decision_v3.py
    bt_arms: list[tuple[str, str]] = [
        ("C1_POS", "C1_POS"),
        ("C1_POS_MKT6", "C1_POS+MKT6"),
        ("C1_POS_MKT6_PATMOM", "C1_POS+MKT6+PATMOM"),
        ("C1_POS_PATMOM", "C1_POS+PATMOM"),
        ("C1_POS_MKT6_PATMOM_MKT", "C1_POS+MKT6+PATMOM_market_only"),
    ]
    bt_returns, bt_costs = run_v0_v4_backtests(bt_arms, code_sha)
    peak_rss = max(peak_rss, _check_rss("after_backtests"))

    pd.DataFrame(bt_returns).to_csv(BT_RETURNS_PATH, index=False)
    pd.DataFrame(bt_costs).to_csv(BT_COSTS_PATH, index=False)

    # Aggregate 3-fold mean feature gain shares for each arm
    gain_summary: dict[str, Any] = {}
    for _, label, _ in arm_specs:
        metas = fold_metas[label]
        blk_keys = list(metas[0]["block_gain_shares"].keys())
        mean_blocks = {
            bk: float(np.mean([m["block_gain_shares"][bk] for m in metas])) for bk in blk_keys
        }
        # Per-extra-feature mean gain share across 3 folds
        feat_map: dict[str, list[float]] = {}
        for m in metas:
            for item in m["extra_importance"]:
                feat_map.setdefault(item["feature"], []).append(float(item["gain_share"]))
        per_feat = sorted(
            [
                {
                    "feature": fn,
                    "mean_gain_share": float(np.mean(vals)),
                    "by_fold": vals,
                }
                for fn, vals in feat_map.items()
            ],
            key=lambda x: x["mean_gain_share"],
            reverse=True,
        )
        gain_summary[label] = {
            "mean_block_gain_shares": mean_blocks,
            "mean_best_iteration": float(np.mean([m["best_iteration"] for m in metas])),
            "top_extra_features": per_feat,
        }

    summary = dict(
        stage="L7 Module P — Step 2 (MKT6 + PATMOM)",
        spec="L7_SYNTHESIS_v1.0.md Rulings 6 & 7 + pre-step-2 nested primary amendment",
        code_sha256=code_sha,
        folds=list(FOLDS),
        validation_years=[f - 1 for f in FOLDS],
        holm_family="Combined L7 family m=3 {T, X, P} on ex_open_limit",
        eq_bound=DEFAULT_EQ_BOUND,
        hac_lags=DEFAULT_LAGS,
        mkt6_features=list(MKT6_NAMES),
        mkt6_descriptions=MKT6_DESCRIPTIONS,
        patmom_features=list(PATMOM_NAMES),
        patmom_mkt_features=list(PATMOM_MKT_NAMES),
        patmom_ind_features=list(PATMOM_IND_NAMES),
        c1_pos_gate=c1_gate_checks,
        feature_audit=feat_audit,
        patmom_cache_audit=pat_cache_meta,
        fold_feature_nan_rates=feature_nan_rates,
        group_stats=group_stats,
        primary_comparison_ex_open_limit=primary_ex,
        primary_comparison_all=primary_all,
        descriptive_comparisons=descriptive_comparisons,
        gain_summary=gain_summary,
        fold_metas=fold_metas,
        backtest_returns=bt_returns,
        backtest_costs=bt_costs,
        elapsed_seconds=time.perf_counter() - t_start,
        peak_rss_gib=peak_rss,
    )
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    s = run_step2()
    p = s["primary_comparison_ex_open_limit"]
    print("\n=== L7 MODULE P STEP 2 — PRIMARY NESTED COMPARISON (ex_open_limit) ===")
    print(
        f"{p['comparison']}: delta={p['delta']:+.5f} se={p['se']:.5f} "
        f"HAC6_t={p['hac_t']:+.3f} raw_p={p['p_two_sided']:.4f} "
        f"m3_bound={p['bonferroni_m3_p_bound']:.4f} tost_p={p['tost_p']:.4f} "
        f"CI90=[{p['ci90_lo']:+.5f}, {p['ci90_hi']:+.5f}] -> {p['tost_conclusion_unadj']}"
    )
    print("\n=== ALL ARMS (ex_open_limit) ===")
    for grp, gdata in s["group_stats"].items():
        st = gdata["ex_open_limit"]
        print(f"{grp:<32s}: mean={st['mean']:.5f} se={st['se']:.5f} t={st['t']:+.2f}")
