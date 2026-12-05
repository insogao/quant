"""L7 Module X v1.2 Stage 1 runner: Dynamic Co-Movement Graph LightGBM + V0/V4 Net Backtests.

Protocol identical to `D:\\quant\\research_reframe\\l6\\a0\\run_a0.py`:
- C1_POS base = 74 L3 features (training-median imputed) + 15 POS features (native NaN)
- 4-point LightGBM grid, folds 2023/2024/2025 validating 2022/2023/2024, even-day subsampling
  (CAP = 1024), early stopping on validation L2, selection by validation `all` daily IC
- Measures: `ex_open_limit` and `all`, paired HAC6, TOST bound 0.004
- Hard gate: reproduce `C1_POS` pooled `ex_open_limit` IC = `0.11179` (`0.1117870`) exactly
- Robustness lenses: `full`, `ex_bse`, `ex_2024_09_11`
- Net backtests via `decision_v3.py` (V0 and V4) for `C1_POS`, Primary arm, and Placebo
- CPU only (`CUDA_VISIBLE_DEVICES=""`), RSS <= 5.0 GiB, strict `date <= 2024-12-31`
- Every fit logged to `attempts.jsonl` with `trial_family="l7_x_v12_stage1"`, note `"third attempt at I012"`.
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
import traceback
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import polars as pl
from lightgbm import LGBMRegressor, early_stopping, log_evaluation

from ....dataset import disk_check
from ....decision import performance
from ....decision_v2 import COMPONENTS, prepare_market
from ....decision_v3 import PolicyV3, run_ledger
from ....l5.e0.features import BASE_74
from ....l5.e0.runner import GRID, MAX_TREES, PATIENCE
from ....l5.e0.stats import (
    DEFAULT_EQ_BOUND,
    DEFAULT_LAGS,
    hac_stats,
    holm_adjust,
    paired_comparison,
    tost_conclusion,
)
from ....l5.img.data import E0_PRED_DIR, build_fold_split, load_dense_panel
from ....l5.img.stage_a_pos import (
    _extract_c0_l3_matrices,
    compute_pos_features_dense,
    pos_feature_names,
)
from ....ranking_v2 import SEED, daily_ic, impute
from .config import (
    ATTEMPTS_PATH,
    BT_COSTS_PATH,
    BT_RETURNS_PATH,
    C1_POS_REF_EX_IC,
    DESIGN_DOC_PATH,
    DIAG_CACHE_PATH,
    EX_WINDOW_END,
    EX_WINDOW_START,
    FEAT_CACHE_PATH,
    FOLDS,
    IMG_PRED_DIR,
    K_GRID,
    L7_HOLM_M,
    L7_MODULE_P_RAW_P,
    L7_MODULE_T_RAW_P,
    LGBM_THREADS,
    MAX_ALLOWED_DATE,
    MEASURES,
    PANEL_PATH,
    PANEL_START_DATE,
    PRED_DIR,
    PRIMARY_K,
    RESULTS_DIR,
    SPEEDS,
    SUMMARY_PATH,
    TRIAL_FAMILY,
    V12_DIR,
    assert_safe_dates,
    check_rss,
    graph_feature_names,
    ind_feature_names,
    is_bse_expr,
    is_bse_symbol,
    log_v12_attempt,
    placebo_feature_names,
    sha256_file,
)
from .graph_features import build_all_stage1_features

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

LENSES: tuple[str, ...] = ("full", "ex_bse", "ex_2024_09_11")


def _register_governance_amendment(code_sha: str) -> None:
    """Idempotently register v1.2 Stage 1 governance amendment in `attempts.jsonl`."""
    marker = RESULTS_DIR / ".v12_governance_logged"
    if marker.exists():
        return
    doc_sha = sha256_file(DESIGN_DOC_PATH) if DESIGN_DOC_PATH.exists() else ""
    log_v12_attempt(
        {
            "stage": "governance_amendment",
            "status": "registered",
            "amendment_of": "L7_SYNTHESIS_v1.0 Ruling 4 / L7_X_AMENDMENT_v1.1",
            "design_doc": str(DESIGN_DOC_PATH),
            "doc_sha256": doc_sha,
            "code_sha": code_sha,
            "frozen_primary": "(C1_POS + GRAPH_CS(k=20, all speeds)) - C1_POS on ex_open_limit",
            "holm_family_m": L7_HOLM_M,
            "other_family_raw_p": [L7_MODULE_T_RAW_P, L7_MODULE_P_RAW_P],
            "grid": {"k": list(K_GRID), "W": list(SPEEDS)},
        }
    )
    marker.write_text(doc_sha + "\n", encoding="utf-8")


def _gather_dense(
    feat_dict: dict[str, np.ndarray],
    names: Sequence[str],
    sym_idx: np.ndarray,
    day_id: np.ndarray,
) -> np.ndarray:
    if not names:
        return np.empty((len(sym_idx), 0), dtype=np.float32)
    return np.column_stack([feat_dict[k][sym_idx, day_id] for k in names]).astype(np.float32)


def _gather_fold_from_npz(
    cache_path: Path,
    names: Sequence[str],
    tr_sym: np.ndarray,
    tr_day: np.ndarray,
    va_sym: np.ndarray,
    va_day: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Stream one `[S, T]` array at a time from `stage1_features.npz` into compact `(tr, va)` vectors."""
    tr_out: dict[str, np.ndarray] = {}
    va_out: dict[str, np.ndarray] = {}
    with np.load(cache_path) as npz:
        for k in names:
            arr = npz[k]
            tr_out[k] = arr[tr_sym, tr_day].astype(np.float32, copy=True)
            va_out[k] = arr[va_sym, va_day].astype(np.float32, copy=True)
            del arr
    return tr_out, va_out


def fit_v12_lgbm(
    group: str,
    fold_year: int,
    xtr_l3: np.ndarray,
    xv_l3: np.ndarray,
    xtr_pos: np.ndarray,
    xv_pos: np.ndarray,
    pos_names: list[str],
    xtr_new: np.ndarray | None,
    xv_new: np.ndarray | None,
    new_names: list[str],
    y_train: np.ndarray,
    y_valid: np.ndarray,
    raw_valid: np.ndarray,
    day_valid: np.ndarray,
    ex_mask_valid: np.ndarray,
    code_sha: str,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run exact A0 4-point LightGBM grid on `[L3_74 (median-imputed), POS_15 (native NaN), new (native NaN)]`."""
    disk_check()
    xtr_b = xtr_l3.copy()
    xv_b = xv_l3.copy()
    impute(xtr_b, xv_b, np.empty((0, xtr_b.shape[1]), dtype=np.float32))

    parts_tr = [xtr_b, xtr_pos.astype(np.float32, copy=False)]
    parts_va = [xv_b, xv_pos.astype(np.float32, copy=False)]
    if xtr_new is not None and xtr_new.shape[1] > 0:
        assert xv_new is not None
        parts_tr.append(xtr_new.astype(np.float32, copy=False))
        parts_va.append(xv_new.astype(np.float32, copy=False))

    xtr = np.hstack(parts_tr)
    xv = np.hstack(parts_va)
    del xtr_b, xv_b, parts_tr, parts_va
    gc.collect()

    n_base = len(BASE_74)
    n_c1 = n_base + len(pos_names)
    feat_names = list(BASE_74) + list(pos_names) + list(new_names)
    start_all = time.perf_counter()
    best: tuple[float, np.ndarray, dict[str, Any], int, dict[str, Any], list[dict[str, Any]]] | None = None
    trial_logs: list[dict[str, Any]] = []

    for params in GRID:
        t0 = time.perf_counter()
        base_log = dict(
            stage="l7_x_v12_stage1",
            fold=fold_year,
            validation_year=fold_year - 1,
            group=group,
            target="hold_resid5",
            objective="regression",
            target_transform="rank",
            params=params,
            n_features=len(feat_names),
            n_new_features=len(new_names),
            train_rows=int(len(xtr)),
            valid_rows=int(len(xv)),
            code_sha=code_sha,
        )
        log_v12_attempt({**base_log, "status": "started"})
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
            new_gain_share = float(gains[n_c1:].sum() / max(total_gain, 1e-12)) if new_names else 0.0
            new_imp = [
                dict(
                    feature=new_names[j],
                    gain=float(gains[n_c1 + j]),
                    gain_share=float(gains[n_c1 + j] / max(total_gain, 1e-12)),
                )
                for j in range(len(new_names))
            ]

            t_rec = dict(
                params=params,
                validation_rankic_all=val_all,
                validation_rankic_ex=val_ex,
                best_iteration=best_iter,
                new_gain_share=new_gain_share,
                seconds=secs,
            )
            trial_logs.append(t_rec)
            log_v12_attempt(
                {
                    **base_log,
                    "status": "completed",
                    "validation_rankic": val_all,
                    "validation_rankic_ex": val_ex,
                    "best_iteration": best_iter,
                    "new_gain_share": new_gain_share,
                    "seconds": secs,
                }
            )
            if best is None or score > best[0]:
                best = (
                    score,
                    pv,
                    params,
                    best_iter,
                    dict(val_all=val_all, val_ex=val_ex, new_gain_share=new_gain_share),
                    new_imp,
                )
            del model
            gc.collect()
        except Exception:
            log_v12_attempt(
                {
                    **base_log,
                    "status": "failed",
                    "seconds": time.perf_counter() - t0,
                    "error": traceback.format_exc(),
                }
            )
            raise

    assert best is not None
    _, best_pred, best_params, best_iter, best_ics, best_new_imp = best
    total_secs = time.perf_counter() - start_all
    meta = dict(
        stage="l7_x_v12_stage1",
        fold=fold_year,
        validation_year=fold_year - 1,
        group=group,
        n_features=len(feat_names),
        n_base_features=n_base,
        n_pos_features=len(pos_names),
        n_new_features=len(new_names),
        selected_params=best_params,
        best_iteration=best_iter,
        validation_rankic_all=best_ics["val_all"],
        validation_rankic_ex=best_ics["val_ex"],
        new_gain_share=best_ics["new_gain_share"],
        new_importance=best_new_imp,
        train_rows=int(len(xtr)),
        valid_rows=int(len(xv)),
        seconds=total_secs,
        trials=trial_logs,
        code_sha=code_sha,
    )
    log_v12_attempt({**meta, "status": "selected"})
    print(
        f"[V12 {group:<24s}] fold={fold_year} (val={fold_year-1}) P={len(feat_names):3d} "
        f"IC_all={best_ics['val_all']:.5f} IC_ex={best_ics['val_ex']:.5f} "
        f"new_gain={best_ics['new_gain_share']*100:5.2f}% trees={best_iter:3d} "
        f"{total_secs:.1f}s RSS={check_rss(group):.2f}G",
        flush=True,
    )
    del xtr, xv
    gc.collect()
    return best_pred, meta


def _build_arm_specs() -> list[tuple[str, str, list[str]]]:
    """Return `(key, label, new_feature_names)` for all Stage 1 arms (core + full k x W surface)."""
    specs: list[tuple[str, str, list[str]]] = [
        ("C1_POS", "C1_POS", []),
        ("C1_POS_IND_CS", "C1_POS + IND_CS", ind_feature_names()),
        ("C1_POS_GRAPH_K10", "C1_POS + GRAPH_CS(k=10)", graph_feature_names(10, SPEEDS)),
        ("C1_POS_GRAPH_K20", "C1_POS + GRAPH_CS(k=20)", graph_feature_names(20, SPEEDS)),
        ("C1_POS_GRAPH_K40", "C1_POS + GRAPH_CS(k=40)", graph_feature_names(40, SPEEDS)),
        (
            "C1_POS_IND_GRAPH_K20",
            "C1_POS + IND_CS + GRAPH_CS(k=20)",
            ind_feature_names() + graph_feature_names(20, SPEEDS),
        ),
        ("C1_POS_PLACEBO_K20", "C1_POS + PLACEBO(k=20)", placebo_feature_names(PRIMARY_K, SPEEDS)),
    ]
    # Per-speed arms across the full k in {10, 20, 40} x W in {5, 20, 60} surface
    for k in K_GRID:
        for w in SPEEDS:
            specs.append(
                (
                    f"C1_POS_GRAPH_K{k}_W{w}",
                    f"C1_POS + GRAPH_CS(k={k}, W={w})",
                    graph_feature_names(k, (w,)),
                )
            )
    return specs


def _load_pooled_predictions(key: str) -> pl.DataFrame:
    parts: list[pl.DataFrame] = []
    for f in FOLDS:
        df = pl.read_parquet(PRED_DIR / f"fold{f}_{key}.parquet")
        assert_safe_dates(df["date"].max(), MAX_ALLOWED_DATE, f"pred_{key}_fold{f}")
        assert df["date"].dt.year().unique().to_list() == [f - 1]
        parts.append(df.select("date", "symbol", "prediction"))
    return pl.concat(parts, how="vertical")


def _build_v0_v4_policies() -> dict[str, PolicyV3]:
    base = dict(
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
        execution_mode="buffer",
        buffer_mult=2.0,
        exposure_band=0.20,
    )
    return {
        "V0": PolicyV3(**base, h=5),
        "V4": PolicyV3(**base, h=10),
    }


def _summarize_backtest_trajectory(
    d: pd.DataFrame,
    model_label: str,
    variant: str,
    lens: str,
    capital: float,
) -> list[dict[str, Any]]:
    """Compute net returns table rows (`ALL 2022-2024`, `2022`, `2023`, `2024`) for a trajectory & lens."""
    z_all = d.copy()
    z_all["prev_nav"] = z_all["nav"].shift(1, fill_value=float(capital))
    z_all["one_way_daily_turnover"] = 0.5 * z_all["turnover_notional"] / z_all["prev_nav"].replace(0.0, np.nan)

    if lens == "ex_2024_09_11":
        ex_mask = (z_all["date"] >= pd.Timestamp(EX_WINDOW_START)) & (z_all["date"] <= pd.Timestamp(EX_WINDOW_END))
        z_all = z_all[~ex_mask].copy()

    slices: list[tuple[str, pd.DataFrame]] = [
        ("ALL 2022-2024", z_all),
        ("2022", z_all[z_all["date"].dt.year == 2022]),
        ("2023", z_all[z_all["date"].dt.year == 2023]),
        ("2024", z_all[z_all["date"].dt.year == 2024]),
    ]
    rows: list[dict[str, Any]] = []
    for seg, z in slices:
        perf = performance(z["return_"])
        daily_to = float(z["one_way_daily_turnover"].mean()) if len(z) else np.nan
        ann_to = float(daily_to * 252.0) if np.isfinite(daily_to) else np.nan
        fee_drag_ann = float((z["cost"] / z["prev_nav"]).mean() * 252.0) if len(z) else np.nan
        rows.append(
            dict(
                model=model_label,
                variant=variant,
                lens=lens,
                period=seg,
                days=int(perf["days"]),
                net_ann=float(perf["annual_return"]),
                mdd=float(perf["max_drawdown"]),
                sharpe=float(perf["sharpe"]),
                cumulative=float(perf["cumulative"]),
                annual_turnover=ann_to,
                fee_drag_ann=fee_drag_ann,
                orders=int(z["buys"].sum() + z["sells"].sum()) if len(z) else 0,
            )
        )
    return rows


def run_backtests(bt_arms: list[tuple[str, str]]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Run decision_v3 V0 and V4 net backtests for `(C1_POS, Primary, Placebo)` under full, ex-BSE, ex-2024-09..11."""
    t0 = time.perf_counter()
    mkt = (
        pl.scan_parquet(PANEL_PATH)
        .filter((pl.col("date") >= pl.lit(PANEL_START_DATE)) & (pl.col("date") <= pl.lit(MAX_ALLOWED_DATE)))
        .select(MARKET_COLS)
        .collect(engine="streaming")
    )
    assert_safe_dates(mkt["date"].max(), MAX_ALLOWED_DATE, "bt_market_panel")
    prepared_full = prepare_market(mkt)
    del mkt
    gc.collect()
    check_rss("after_bt_prepare_market")

    policies = _build_v0_v4_policies()
    ret_rows: list[dict[str, Any]] = []
    cost_rows: list[dict[str, Any]] = []
    audit: dict[str, Any] = {}

    for key, label in bt_arms:
        pred_full = _load_pooled_predictions(key)
        pred_ex_bse = pred_full.filter(~is_bse_expr("symbol"))
        n_bse_removed = int(len(pred_full) - len(pred_ex_bse))

        for vname, pol in policies.items():
            # 1. Full universe run -> produces both `full` and `ex_2024_09_11` return slices
            d_full, t_full, st_full = run_ledger(
                None,
                pred_full,
                pol,
                prepared=prepared_full,
                record=True,
                exposure=None,
                max_allowed_date=MAX_ALLOWED_DATE,
            )
            assert d_full["cash"].min() >= -1e-7 and d_full["nav"].min() > 0.0
            assert st_full["max_cash_identity_error"] < 1e-4
            assert abs(st_full["final_asset_pnl_identity_error"]) < 1e-4

            ret_rows.extend(_summarize_backtest_trajectory(d_full, label, vname, "full", pol.capital))
            ret_rows.extend(_summarize_backtest_trajectory(d_full, label, vname, "ex_2024_09_11", pol.capital))

            orders_full = t_full[t_full["event"].isin(["buy", "sell"])]
            bse_trade_cnt_full = int(orders_full["symbol"].map(is_bse_symbol).sum()) if len(orders_full) else 0
            cost_rows.append(
                dict(
                    model=label,
                    variant=vname,
                    universe="full",
                    trades=int(st_full["trades"]),
                    bse_orders=bse_trade_cnt_full,
                    total_fee=float(orders_full["fee"].sum()) if len(orders_full) else 0.0,
                    weighted_rt_bps=(
                        float(2.0 * orders_full["fee"].sum() / orders_full["notional"].sum() * 1e4)
                        if len(orders_full) and orders_full["notional"].sum() > 0
                        else float("nan")
                    ),
                    terminal_nav=float(st_full["terminal_nav"]),
                    max_cash_identity_error=float(st_full["max_cash_identity_error"]),
                )
            )
            del d_full, t_full
            gc.collect()

            # 2. ex-BSE universe run (BSE codes completely excluded from portfolio universe)
            d_exb, t_exb, st_exb = run_ledger(
                None,
                pred_ex_bse,
                pol,
                prepared=prepared_full,
                record=True,
                exposure=None,
                max_allowed_date=MAX_ALLOWED_DATE,
            )
            assert d_exb["cash"].min() >= -1e-7 and d_exb["nav"].min() > 0.0
            assert st_exb["max_cash_identity_error"] < 1e-4
            assert abs(st_exb["final_asset_pnl_identity_error"]) < 1e-4

            orders_exb = t_exb[t_exb["event"].isin(["buy", "sell"])]
            bse_trade_cnt_exb = int(orders_exb["symbol"].map(is_bse_symbol).sum()) if len(orders_exb) else 0
            assert bse_trade_cnt_exb == 0, f"BSE order leaked into ex-BSE run: {bse_trade_cnt_exb}"

            ret_rows.extend(_summarize_backtest_trajectory(d_exb, label, vname, "ex_bse", pol.capital))
            cost_rows.append(
                dict(
                    model=label,
                    variant=vname,
                    universe="ex_bse",
                    trades=int(st_exb["trades"]),
                    bse_orders=0,
                    total_fee=float(orders_exb["fee"].sum()) if len(orders_exb) else 0.0,
                    weighted_rt_bps=(
                        float(2.0 * orders_exb["fee"].sum() / orders_exb["notional"].sum() * 1e4)
                        if len(orders_exb) and orders_exb["notional"].sum() > 0
                        else float("nan")
                    ),
                    terminal_nav=float(st_exb["terminal_nav"]),
                    max_cash_identity_error=float(st_exb["max_cash_identity_error"]),
                )
            )
            print(
                f"[V12-BT] {label:<24s} {vname}: full_bse_orders={bse_trade_cnt_full:3d}, "
                f"ex_bse_orders=0, RSS={check_rss(f'bt_{key}_{vname}'):.2f}G",
                flush=True,
            )
            del d_exb, t_exb
            gc.collect()

        audit[label] = dict(bse_pred_rows_excluded=n_bse_removed)

    del prepared_full
    gc.collect()

    ret_df = pd.DataFrame(ret_rows)
    cost_df = pd.DataFrame(cost_rows)
    audit["backtest_seconds"] = round(time.perf_counter() - t0, 2)
    return ret_df, cost_df, audit


def run_stage1() -> dict[str, Any]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    disk_check()

    code_files = [
        V12_DIR / "config.py",
        V12_DIR / "graph_features.py",
        V12_DIR / "run_stage1.py",
    ]
    h = "".join(sha256_file(p)[:8] for p in code_files if p.exists())
    code_sha = h[:16]
    _register_governance_amendment(code_sha)

    t_start = time.perf_counter()
    peak_rss = check_rss("start")

    # Phase 1: Ensure Stage 1 graph/ind/placebo feature cache exists on disk, then keep RAM minimal
    panel = load_dense_panel(MAX_ALLOWED_DATE)
    assert_safe_dates(panel.max_date, MAX_ALLOWED_DATE, "DensePanel")
    if not (FEAT_CACHE_PATH.exists() and DIAG_CACHE_PATH.exists()):
        v12_dense_tmp, graph_diag = build_all_stage1_features(panel)
        del v12_dense_tmp
        gc.collect()
    else:
        graph_diag = json.loads(DIAG_CACHE_PATH.read_text(encoding="utf-8"))
        print(
            f"[V12] Reusing cached {FEAT_CACHE_PATH.name} and {DIAG_CACHE_PATH.name} "
            f"(RSS={check_rss('after_diag_load'):.2f} GiB)",
            flush=True,
        )

    pos_names = pos_feature_names()
    pos_dense = compute_pos_features_dense(panel)
    peak_rss = max(peak_rss, check_rss("after_pos_features"))

    arm_specs = _build_arm_specs()
    all_v12_names = sorted({c for _, _, cols in arm_specs for c in cols})
    fold_metas: dict[str, list[dict[str, Any]]] = {label: [] for _, label, _ in arm_specs}
    nan_rates: dict[str, dict[str, float]] = {}

    # Phase 2: Fit all arms across folds 2023/2024/2025 (val 2022/2023/2024)
    for fold_year in FOLDS:
        peak_rss = max(peak_rss, check_rss(f"fold_{fold_year}_start"))
        pending = [
            spec
            for spec in arm_specs
            if not (
                (PRED_DIR / f"fold{fold_year}_{spec[0]}.parquet").exists()
                and (PRED_DIR / f"fold{fold_year}_{spec[0]}.json").exists()
            )
        ]
        if not pending:
            for key, label, _ in arm_specs:
                fold_metas[label].append(
                    json.loads((PRED_DIR / f"fold{fold_year}_{key}.json").read_text(encoding="utf-8"))
                )
            print(f"[V12] Reusing all existing predictions for fold {fold_year}", flush=True)
            continue

        split = build_fold_split(fold_year, panel)
        xtr_l3, xv_l3 = _extract_c0_l3_matrices(fold_year, split.tr_row_pos, split.va_row_pos, split.n_total_rows)
        xtr_pos = _gather_dense(pos_dense, pos_names, split.tr_sym_idx, split.tr_day_id)
        xv_pos = _gather_dense(pos_dense, pos_names, split.va_sym_idx, split.va_day_id)
        v12_tr_map, v12_va_map = _gather_fold_from_npz(
            FEAT_CACHE_PATH,
            all_v12_names,
            split.tr_sym_idx,
            split.tr_day_id,
            split.va_sym_idx,
            split.va_day_id,
        )
        peak_rss = max(peak_rss, check_rss(f"fold_{fold_year}_after_l3_pos"))

        # Record NaN rates for primary k=20 GRAPH_CS, IND_CS, PLACEBO
        track_cols = graph_feature_names(PRIMARY_K, SPEEDS) + ind_feature_names() + placebo_feature_names(PRIMARY_K, SPEEDS)
        nan_rates[str(fold_year)] = {
            **{f"tr_{c}": float(np.isnan(v12_tr_map[c]).mean()) for c in track_cols},
            **{f"va_{c}": float(np.isnan(v12_va_map[c]).mean()) for c in track_cols},
        }

        for key, label, new_names in arm_specs:
            pred_file = PRED_DIR / f"fold{fold_year}_{key}.parquet"
            meta_file = PRED_DIR / f"fold{fold_year}_{key}.json"
            if pred_file.exists() and meta_file.exists():
                fold_metas[label].append(json.loads(meta_file.read_text(encoding="utf-8")))
                continue

            peak_rss = max(peak_rss, check_rss(f"fold_{fold_year}_{key}"))
            xtr_new = np.column_stack([v12_tr_map[c] for c in new_names]).astype(np.float32) if new_names else None
            xv_new = np.column_stack([v12_va_map[c] for c in new_names]).astype(np.float32) if new_names else None

            preds, meta = fit_v12_lgbm(
                group=label,
                fold_year=fold_year,
                xtr_l3=xtr_l3,
                xv_l3=xv_l3,
                xtr_pos=xtr_pos,
                xv_pos=xv_pos,
                pos_names=pos_names,
                xtr_new=xtr_new,
                xv_new=xv_new,
                new_names=new_names,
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
            del xtr_new, xv_new, preds
            gc.collect()

        del split, xtr_l3, xv_l3, xtr_pos, xv_pos, v12_tr_map, v12_va_map
        gc.collect()

    # Release large dense arrays before IC & backtest phases
    del panel, pos_dense
    gc.collect()
    peak_rss = max(peak_rss, check_rss("after_lgbm_cleanup"))

    # Phase 3: Pooled IC evaluation across all 3 robustness lenses (`full`, `ex_bse`, `ex_2024_09_11`) and both measures
    refs: dict[int, pl.DataFrame] = {}
    for f in FOLDS:
        r = pl.read_parquet(E0_PRED_DIR / f"fold{f}_valid_ref.parquet")
        assert_safe_dates(r["date"].max(), MAX_ALLOWED_DATE, f"valid_ref_fold{f}")
        refs[f] = r

    daily_ics: dict[tuple[str, str, str], pl.DataFrame] = {}  # (label, measure, lens) -> DataFrame
    group_stats: dict[str, dict[str, dict[str, Any]]] = {}
    c1_gate: dict[str, Any] = {}

    for key, label, _ in arm_specs:
        group_stats[label] = {}
        preds_by_fold: dict[int, pl.DataFrame] = {}
        for f in FOLDS:
            pr = pl.read_parquet(PRED_DIR / f"fold{f}_{key}.parquet")
            assert refs[f]["symbol"].equals(pr["symbol"]) and refs[f]["date"].equals(pr["date"])
            preds_by_fold[f] = pr
            if key == "C1_POS":
                frozen = pl.read_parquet(IMG_PRED_DIR / f"fold{f}_POS.parquet")
                max_diff = float(np.max(np.abs(pr["prediction"].to_numpy() - frozen["prediction"].to_numpy())))
                c1_gate[f"fold{f}_max_pred_diff"] = max_diff

        for measure in MEASURES:
            group_stats[label][measure] = {}
            for lens in LENSES:
                parts: list[pl.DataFrame] = []
                by_fold_stats: dict[str, Any] = {}
                for f in FOLDS:
                    z = refs[f].with_columns(preds_by_fold[f]["prediction"])
                    if measure == "ex_open_limit":
                        z = z.filter(pl.col("ex_open_limit"))
                    if lens == "ex_bse":
                        z = z.filter(~is_bse_expr("symbol"))
                    elif lens == "ex_2024_09_11":
                        z = z.filter(
                            ~((pl.col("date") >= pl.lit(EX_WINDOW_START)) & (pl.col("date") <= pl.lit(EX_WINDOW_END)))
                        )
                    di = daily_ic(z["day_id"].to_numpy(), z["prediction"].to_numpy(), z["truth"].to_numpy())
                    dmap = z.select("day_id", "date").unique()
                    di = (
                        di.join(dmap, left_on="day", right_on="day_id", how="left")
                        .with_columns(pl.lit(f).alias("fold"), pl.lit(f - 1).alias("val_year"))
                        .sort("day")
                    )
                    parts.append(di)
                    by_fold_stats[str(f - 1)] = hac_stats(di["ic"].to_numpy(), lags=DEFAULT_LAGS)
                pooled = pl.concat(parts, how="vertical").sort("day")
                if lens in ("full", "ex_bse"):
                    assert len(pooled) == 672
                daily_ics[(label, measure, lens)] = pooled
                st = hac_stats(pooled["ic"].to_numpy(), lags=DEFAULT_LAGS)
                group_stats[label][measure][lens] = {**st, "by_year": by_fold_stats}

    # HARD GATE: C1_POS reproduction check
    c1_repro_ex = float(group_stats["C1_POS"]["ex_open_limit"]["full"]["mean"])
    c1_diff = abs(c1_repro_ex - C1_POS_REF_EX_IC)
    c1_gate.update(
        reproduced_ex_ic=c1_repro_ex,
        reference_ex_ic=C1_POS_REF_EX_IC,
        abs_ic_diff=c1_diff,
        passed=bool(c1_diff < 1e-6),
    )
    print(
        f"[V12 GATE] C1_POS ex_open_limit IC = {c1_repro_ex:.7f} (ref={C1_POS_REF_EX_IC:.7f}, "
        f"|diff|={c1_diff:.2e}) -> {'PASSED' if c1_gate['passed'] else 'FAILED'}",
        flush=True,
    )
    assert c1_gate["passed"], f"C1_POS reproduction gate FAILED: {c1_gate}"

    def _compare(a: str, b: str, comp_label: str, measure: str, lens: str) -> dict[str, Any]:
        da = daily_ics[(a, measure, lens)]
        db = daily_ics[(b, measure, lens)]
        cmp = paired_comparison(da, db, key_col="day", lags=DEFAULT_LAGS, eq_bound=DEFAULT_EQ_BOUND)
        by_year: dict[str, Any] = {}
        for yr in (2022, 2023, 2024):
            by_year[str(yr)] = paired_comparison(
                da.filter(pl.col("val_year") == yr),
                db.filter(pl.col("val_year") == yr),
                key_col="day",
                lags=DEFAULT_LAGS,
                eq_bound=DEFAULT_EQ_BOUND,
            )
        return dict(
            comparison=comp_label,
            a=a,
            b=b,
            measure=measure,
            lens=lens,
            **cmp,
            by_year=by_year,
        )

    # Frozen Primary test + L7 combined Holm m=3 adjustment
    primary_results: dict[str, dict[str, Any]] = {}
    for measure in MEASURES:
        primary_results[measure] = {}
        for lens in LENSES:
            r = _compare(
                "C1_POS + GRAPH_CS(k=20)",
                "C1_POS",
                "(C1_POS + GRAPH_CS(k=20, all speeds)) - C1_POS",
                measure,
                lens,
            )
            # L7 combined Holm family (m = 3): [p_raw_X, p_T=0.9863, p_P=0.6041]
            holm_m3 = holm_adjust([r["p_two_sided"], L7_MODULE_T_RAW_P, L7_MODULE_P_RAW_P])[0]
            r["l7_holm_m3_p"] = float(holm_m3)
            r["tost_conclusion_holm_m3"] = tost_conclusion(
                r["delta"], holm_m3, r["tost_p"], alpha=0.05, eq_bound=DEFAULT_EQ_BOUND
            )
            r["tost_conclusion_unadj"] = tost_conclusion(
                r["delta"], r["p_two_sided"], r["tost_p"], alpha=0.05, eq_bound=DEFAULT_EQ_BOUND
            )
            primary_results[measure][lens] = r

    # Secondary / surface / placebo / IND_CS comparisons
    comp_pairs: list[tuple[str, str, str]] = [
        ("C1_POS + GRAPH_CS(k=10)", "C1_POS", "(C1_POS + GRAPH_CS(k=10)) - C1_POS"),
        ("C1_POS + GRAPH_CS(k=20)", "C1_POS", "(C1_POS + GRAPH_CS(k=20)) - C1_POS"),
        ("C1_POS + GRAPH_CS(k=40)", "C1_POS", "(C1_POS + GRAPH_CS(k=40)) - C1_POS"),
        ("C1_POS + IND_CS", "C1_POS", "(C1_POS + IND_CS) - C1_POS"),
        ("C1_POS + PLACEBO(k=20)", "C1_POS", "(C1_POS + PLACEBO(k=20)) - C1_POS"),
        ("C1_POS + GRAPH_CS(k=20)", "C1_POS + PLACEBO(k=20)", "(C1_POS + GRAPH_CS(k=20)) - (C1_POS + PLACEBO(k=20))"),
        ("C1_POS + GRAPH_CS(k=20)", "C1_POS + IND_CS", "(C1_POS + GRAPH_CS(k=20)) - (C1_POS + IND_CS)"),
        ("C1_POS + IND_CS + GRAPH_CS(k=20)", "C1_POS + IND_CS", "(C1_POS + IND_CS + GRAPH_CS(k=20)) - (C1_POS + IND_CS)"),
        ("C1_POS + IND_CS + GRAPH_CS(k=20)", "C1_POS", "(C1_POS + IND_CS + GRAPH_CS(k=20)) - C1_POS"),
    ]
    for k in K_GRID:
        for w in SPEEDS:
            lbl = f"C1_POS + GRAPH_CS(k={k}, W={w})"
            comp_pairs.append((lbl, "C1_POS", f"({lbl}) - C1_POS"))

    all_comparisons: dict[str, dict[str, dict[str, Any]]] = {}
    for a, b, clabel in comp_pairs:
        all_comparisons[clabel] = {}
        for measure in MEASURES:
            all_comparisons[clabel][measure] = {}
            for lens in LENSES:
                r = _compare(a, b, clabel, measure, lens)
                r["tost_conclusion_unadj"] = tost_conclusion(
                    r["delta"], r["p_two_sided"], r["tost_p"], alpha=0.05, eq_bound=DEFAULT_EQ_BOUND
                )
                all_comparisons[clabel][measure][lens] = r

    # Phase 4: Net backtests (decision_v3 V0 and V4) for C1_POS, Primary arm, and Placebo
    bt_arms = [
        ("C1_POS", "C1_POS"),
        ("C1_POS_GRAPH_K20", "C1_POS + GRAPH_CS(k=20)"),
        ("C1_POS_PLACEBO_K20", "C1_POS + PLACEBO(k=20)"),
    ]
    bt_ret_df, bt_cost_df, bt_audit = run_backtests(bt_arms)
    bt_ret_df.to_csv(BT_RETURNS_PATH, index=False)
    bt_cost_df.to_csv(BT_COSTS_PATH, index=False)
    peak_rss = max(peak_rss, check_rss("after_backtests"))

    # Verify C1_POS full V0 and V4 match Module E report benchmarks (+25.00% and +27.70% net ann)
    v0_c1 = bt_ret_df[
        (bt_ret_df["model"] == "C1_POS")
        & (bt_ret_df["variant"] == "V0")
        & (bt_ret_df["lens"] == "full")
        & (bt_ret_df["period"] == "ALL 2022-2024")
    ].iloc[0]
    v4_c1 = bt_ret_df[
        (bt_ret_df["model"] == "C1_POS")
        & (bt_ret_df["variant"] == "V4")
        & (bt_ret_df["lens"] == "full")
        & (bt_ret_df["period"] == "ALL 2022-2024")
    ].iloc[0]
    bt_audit["c1_pos_v0_full_all"] = dict(
        net_ann=float(v0_c1["net_ann"]),
        mdd=float(v0_c1["mdd"]),
        sharpe=float(v0_c1["sharpe"]),
    )
    bt_audit["c1_pos_v4_full_all"] = dict(
        net_ann=float(v4_c1["net_ann"]),
        mdd=float(v4_c1["mdd"]),
        sharpe=float(v4_c1["sharpe"]),
    )

    elapsed = time.perf_counter() - t_start
    summary = dict(
        stage="L7 Module X v1.2 Stage 1",
        design_doc=str(DESIGN_DOC_PATH),
        trial_family=TRIAL_FAMILY,
        note="third attempt at I012",
        code_sha=code_sha,
        folds=list(FOLDS),
        validation_years=[f - 1 for f in FOLDS],
        speeds=list(SPEEDS),
        k_grid=list(K_GRID),
        primary_k=PRIMARY_K,
        l7_holm_m=L7_HOLM_M,
        l7_other_pvalues={"module_t": L7_MODULE_T_RAW_P, "module_p": L7_MODULE_P_RAW_P},
        eq_bound=DEFAULT_EQ_BOUND,
        hac_lags=DEFAULT_LAGS,
        c1_pos_gate=c1_gate,
        graph_diagnostics=graph_diag,
        feature_nan_rates=nan_rates,
        group_stats=group_stats,
        primary_results=primary_results,
        comparisons=all_comparisons,
        fold_metas=fold_metas,
        backtest_audit=bt_audit,
        backtest_returns=bt_ret_df.to_dict(orient="records"),
        backtest_costs=bt_cost_df.to_dict(orient="records"),
        elapsed_seconds=round(elapsed, 2),
        peak_rss_gib=round(peak_rss, 3),
    )
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Log overall completion record
    prim_ex_full = primary_results["ex_open_limit"]["full"]
    log_v12_attempt(
        {
            "stage": "l7_x_v12_stage1_summary",
            "status": "completed",
            "code_sha": code_sha,
            "c1_pos_gate_passed": c1_gate["passed"],
            "primary_delta_ex_full": prim_ex_full["delta"],
            "primary_hac_t_ex_full": prim_ex_full["hac_t"],
            "primary_raw_p_ex_full": prim_ex_full["p_two_sided"],
            "primary_holm_m3_p_ex_full": prim_ex_full["l7_holm_m3_p"],
            "primary_tost_p_ex_full": prim_ex_full["tost_p"],
            "primary_conclusion_ex_full": prim_ex_full["tost_conclusion_holm_m3"],
            "elapsed_seconds": round(elapsed, 2),
            "peak_rss_gib": round(peak_rss, 3),
        }
    )
    print(
        f"\n[V12 DONE] Primary (ex_open_limit, full): delta={prim_ex_full['delta']:+.5f}, "
        f"se={prim_ex_full['se']:.5f}, t={prim_ex_full['hac_t']:+.3f}, "
        f"raw_p={prim_ex_full['p_two_sided']:.4f}, holm_m3_p={prim_ex_full['l7_holm_m3_p']:.4f}, "
        f"tost_p={prim_ex_full['tost_p']:.4f} -> {prim_ex_full['tost_conclusion_holm_m3']} "
        f"(elapsed={elapsed:.1f}s, peak_RSS={peak_rss:.2f} GiB)",
        flush=True,
    )
    return summary


if __name__ == "__main__":
    run_stage1()
