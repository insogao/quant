"""L7 NNOPT (`l7/nnopt/l1_select.py`) — L1 Hyperparameter & Iteration Selection on 2021-07..2021-12.

Strictly zero access to 2022–2024 test span!
- Phase A: 24-config grid (`num_leaves in {31,63,127} x c in {0.001,0.004} x colsample in {0.5,0.7} x reg_lambda in {5,20}`)
  on monthly `W = expanding` over `2021-07-01..2021-12-31` (6 refits), scoring checkpoints `n_est in {50,100,150,200,250,300}`.
- Phase B: With winning hyperparams, select frozen `n_estimators(W)` for each `W in {3m,6m,12m,expanding,exp_hl3,exp_hl6,exp_hl12}`.
- Phase C: LGBM 2x2 input check (`raw` vs `rank-gauss`), `1024/day` subsample check, and pre-test `MDE80` for P3
  (scaled from selection span residual dispersion to `N = 726` test-span days) BEFORE touching 2022–2024!
"""
from __future__ import annotations

from research_reframe.common.config import apply_cpu_env_defaults

apply_cpu_env_defaults(polars_threads=10)

import datetime as dt
import gc
import itertools
import json
import math
import time
from typing import Any

import numpy as np
import polars as pl
from lightgbm import LGBMRegressor

from research_reframe.common.logging import log_attempt
from research_reframe.common.resources import tree_rss_gib
from research_reframe.common.stats import mde_80, newey_west_mean
from research_reframe.common.walkforward import (
    FC_START_DEFAULT,
    build_refit_schedule,
    select_pred_indices,
    select_train_indices,
)
from research_reframe.l7.nnopt.data_prep import build_or_load_2020_2024_cache
from research_reframe.l7.nnopt.step0_audit import RESULTS_DIR
from research_reframe.ranking_v2 import SEED, daily_ic

LGBM_N_JOBS = 10
SEL_START = dt.date(2021, 7, 1)
SEL_END = dt.date(2021, 12, 31)
N_TEST_DAYS_TARGET = 726

ITER_GRID: tuple[int, ...] = (50, 100, 150, 200, 250, 300)
MAX_ITER: int = max(ITER_GRID)

L1_GRID: list[dict[str, Any]] = [
    dict(num_leaves=nl, min_child_frac=mc, colsample_bytree=cs, reg_lambda=rl)
    for nl, mc, cs, rl in itertools.product(
        (31, 63, 127),
        (0.001, 0.004),
        (0.5, 0.7),
        (5.0, 20.0),
    )
]
assert len(L1_GRID) == 24

L1_SEL_JSON = RESULTS_DIR / "l1_selection.json"


def _eval_sel_ic_by_iter(
    meta: pl.DataFrame,
    X_mat: np.ndarray,
    folds: list[Any],
    row_dates: np.ndarray,
    led_h5: np.ndarray,
    elig: np.ndarray,
    y_ok: np.ndarray,
    y_rank5: np.ndarray,
    y_raw5: np.ndarray,
    day_ids: np.ndarray,
    ex_lim: np.ndarray,
    window: str,
    params: dict[str, Any],
    *,
    subsample_per_day: int | None = None,
    row_hashes: np.ndarray | None = None,
) -> dict[str, Any]:
    """Fit one config across the 6 monthly selection folds up to `MAX_ITER` and score all `ITER_GRID` checkpoints."""
    # Pre-collect prediction indices for selection span
    sel_mask = (row_dates >= np.datetime64(SEL_START, "D")) & (row_dates <= np.datetime64(SEL_END, "D")) & elig
    sel_idx = np.flatnonzero(sel_mask)
    pos_map = np.full(len(meta), -1, dtype=np.int32)
    pos_map[sel_idx] = np.arange(len(sel_idx), dtype=np.int32)

    preds_by_it = {k: np.full(len(sel_idx), np.nan, dtype=np.float32) for k in ITER_GRID}
    t0 = time.perf_counter()

    for f in folds:
        tr_idx, tr_w = select_train_indices(
            row_dates, led_h5, elig, y_ok, f.t_k, window,
            fc_start=FC_START_DEFAULT,
            subsample_per_day=subsample_per_day,
            row_hashes=row_hashes,
        )
        pr_idx = select_pred_indices(row_dates, elig, f.t_k, f.t_next)
        X_tr = np.asarray(X_mat[tr_idx], dtype=np.float32)
        y_tr = y_rank5[tr_idx]
        X_pr = np.asarray(X_mat[pr_idx], dtype=np.float32)

        mcs = max(200, int(round(float(params["min_child_frac"]) * len(tr_idx))))
        model = LGBMRegressor(
            n_estimators=MAX_ITER,
            num_leaves=int(params["num_leaves"]),
            min_child_samples=mcs,
            learning_rate=0.05,
            colsample_bytree=float(params["colsample_bytree"]),
            reg_lambda=float(params["reg_lambda"]),
            n_jobs=LGBM_N_JOBS,
            random_state=SEED,
            deterministic=True,
            force_col_wise=True,
            verbosity=-1,
        )
        model.fit(X_tr, y_tr, sample_weight=tr_w)
        loc = pos_map[pr_idx]
        for k in ITER_GRID:
            preds_by_it[k][loc] = model.predict(X_pr, num_iteration=k).astype(np.float32)
        del X_tr, X_pr, model

    gc.collect()
    elapsed = time.perf_counter() - t0

    d_sel = day_ids[sel_idx]
    y_sel = y_raw5[sel_idx]
    ex_sel = ex_lim[sel_idx]

    by_iter: dict[int, dict[str, Any]] = {}
    daily_series_by_iter: dict[int, pl.DataFrame] = {}
    best_k = ITER_GRID[0]
    best_ic = -1e9
    for k in ITER_GRID:
        p = preds_by_it[k]
        ok = np.isfinite(p) & np.isfinite(y_sel)
        ok_ex = ok & ex_sel
        df_ic = daily_ic(d_sel[ok], p[ok], y_sel[ok]).drop_nulls()
        df_ic_ex = daily_ic(d_sel[ok_ex], p[ok_ex], y_sel[ok_ex]).drop_nulls()
        ic_all = float(df_ic["ic"].mean())
        ic_ex = float(df_ic_ex["ic"].mean())
        nw = newey_west_mean(df_ic["ic"].to_numpy(), horizon=6)
        by_iter[k] = {"ic_all": ic_all, "ic_ex": ic_ex, "hac6_t": float(nw["t"]), "n_days": int(len(df_ic))}
        daily_series_by_iter[k] = df_ic
        if ic_all > best_ic:
            best_ic = ic_all
            best_k = k

    return {
        "best_n_estimators": int(best_k),
        "best_ic_all": float(best_ic),
        "best_ic_ex": float(by_iter[best_k]["ic_ex"]),
        "by_iter": {str(k): v for k, v in by_iter.items()},
        "elapsed_sec": round(elapsed, 2),
        "_best_daily_ic": daily_series_by_iter[best_k],
    }


def run_l1_selection() -> dict[str, Any]:
    t_start = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ds = build_or_load_2020_2024_cache()
    meta: pl.DataFrame = ds["meta"]
    x_raw: np.ndarray = ds["x_raw"]
    x_rg: np.ndarray = ds["x_rg"]

    row_dates = meta["date"].to_numpy().astype("datetime64[D]")
    led_h5 = meta["label_end_h5"].to_numpy().astype("datetime64[D]")
    elig = meta["eligible"].to_numpy().astype(bool)
    ex_lim = meta["ex_open_limit"].to_numpy().astype(bool)
    day_ids = meta["day_id"].to_numpy().astype(np.int32)
    row_hashes = meta["row_hash"].to_numpy()
    y_rank5 = meta["y_rank5"].to_numpy().astype(np.float32)
    y_raw5 = meta["hold_resid5"].to_numpy().astype(np.float64)
    y_ok = np.isfinite(y_rank5) & np.isfinite(y_raw5)
    cal = np.unique(row_dates)

    sel_folds = build_refit_schedule(cal, SEL_START, SEL_END, step="monthly")
    print(f"[L1 Select] Selection span {SEL_START}..{SEL_END}: {len(sel_folds)} monthly refits; 24 configs.", flush=True)

    # Phase A: 24-config grid on W = expanding (raw inputs)
    grid_results: list[dict[str, Any]] = []
    best_cfg_idx = 0
    best_cfg_ic = -1e9

    for idx, params in enumerate(L1_GRID):
        res = _eval_sel_ic_by_iter(
            meta, x_raw, sel_folds, row_dates, led_h5, elig, y_ok, y_rank5, y_raw5, day_ids, ex_lim,
            "expanding", params,
        )
        rec = {
            "cfg_id": idx,
            "params": params,
            "best_n_estimators": res["best_n_estimators"],
            "best_ic_all": round(res["best_ic_all"], 6),
            "best_ic_ex": round(res["best_ic_ex"], 6),
            "elapsed_sec": res["elapsed_sec"],
            "by_iter": res["by_iter"],
        }
        grid_results.append(rec)
        log_attempt(
            "l7_nnopt_l1_select",
            {"phase": "grid24", **rec},
            idea_id="I046",
            fits=len(sel_folds),
            max_date_read=SEL_END,
        )
        print(
            f"  [Grid {idx+1:2d}/24] leaves={params['num_leaves']:3d} c={params['min_child_frac']:.3f} "
            f"cs={params['colsample_bytree']:.1f} l2={params['reg_lambda']:4.1f} -> "
            f"best_k={rec['best_n_estimators']:3d} IC_all={rec['best_ic_all']:.5f} IC_ex={rec['best_ic_ex']:.5f} ({rec['elapsed_sec']:.1f}s)",
            flush=True,
        )
        if res["best_ic_all"] > best_cfg_ic:
            best_cfg_ic = res["best_ic_all"]
            best_cfg_idx = idx

    best_params = L1_GRID[best_cfg_idx]
    print(f"\n[L1 Select] Winning L1 params (cfg {best_cfg_idx}): {best_params}, IC_all={best_cfg_ic:.5f}", flush=True)

    # Phase B: Freeze iteration count `n_estimators(W)` per window on selection span
    print("[L1 Select] Phase B: Selecting frozen n_estimators(W) across all 7 non-stale windows...", flush=True)
    win_sel: dict[str, Any] = {}
    win_daily_ic: dict[str, pl.DataFrame] = {}
    for w_name in ("3m", "6m", "12m", "expanding", "exp_hl3", "exp_hl6", "exp_hl12"):
        res = _eval_sel_ic_by_iter(
            meta, x_raw, sel_folds, row_dates, led_h5, elig, y_ok, y_rank5, y_raw5, day_ids, ex_lim,
            w_name, best_params,
        )
        win_daily_ic[w_name] = res["_best_daily_ic"]
        win_sel[w_name] = {
            "n_estimators": res["best_n_estimators"],
            "ic_all": round(res["best_ic_all"], 6),
            "ic_ex": round(res["best_ic_ex"], 6),
            "elapsed_sec": res["elapsed_sec"],
            "by_iter": res["by_iter"],
        }
        log_attempt(
            "l7_nnopt_l1_select",
            {"phase": "window_iter", "window": w_name, "n_estimators": res["best_n_estimators"], "ic_all": win_sel[w_name]["ic_all"]},
            idea_id="I046",
            fits=len(sel_folds),
            max_date_read=SEL_END,
        )
        print(f"  [WinIter W={w_name:10s}] frozen_n_est={res['best_n_estimators']:3d}, IC_all={res['best_ic_all']:.5f}, IC_ex={res['best_ic_ex']:.5f} ({res['elapsed_sec']:.1f}s)", flush=True)

    # Stale control inherits exact frozen n_estimators of 3m
    frozen_n_est = {w: v["n_estimators"] for w, v in win_sel.items()}
    frozen_n_est["stale_3m_12m"] = frozen_n_est["3m"]

    # Phase C: Input 2x2 (raw vs rank-gauss for LGBM) & 1024/day subsample lever on selection span
    print("[L1 Select] Phase C: LGBM raw vs rank-gauss 2x2 & 1024/day subsample check...", flush=True)
    res_rg = _eval_sel_ic_by_iter(
        meta, x_rg, sel_folds, row_dates, led_h5, elig, y_ok, y_rank5, y_raw5, day_ids, ex_lim,
        "expanding", best_params,
    )
    res_sub = _eval_sel_ic_by_iter(
        meta, x_raw, sel_folds, row_dates, led_h5, elig, y_ok, y_rank5, y_raw5, day_ids, ex_lim,
        "expanding", best_params, subsample_per_day=1024, row_hashes=row_hashes,
    )
    print(
        f"  [LGBM Input 2x2 (exp)] raw IC_all={win_sel['expanding']['ic_all']:.5f} vs rank-gauss IC_all={res_rg['best_ic_all']:.5f} "
        f"(Δ={res_rg['best_ic_all'] - win_sel['expanding']['ic_all']:+.5f}); sub1024 IC_all={res_sub['best_ic_all']:.5f}",
        flush=True,
    )
    chosen_input_mode = "rank_gauss" if res_rg["best_ic_all"] > win_sel["expanding"]["ic_all"] + 0.0005 else "raw"

    # Pre-test MDE80 for P3: mean(IC_3m, IC_6m) - IC_expanding on selection span, scaled to N=726 days!
    j3 = win_daily_ic["3m"].select("day", pl.col("ic").alias("ic_3m")).join(
        win_daily_ic["6m"].select("day", pl.col("ic").alias("ic_6m")), on="day", how="inner"
    ).join(
        win_daily_ic["expanding"].select("day", pl.col("ic").alias("ic_exp")), on="day", how="inner"
    ).sort("day")
    d_p3_sel = 0.5 * (j3["ic_3m"].to_numpy() + j3["ic_6m"].to_numpy()) - j3["ic_exp"].to_numpy()
    nw_p3_sel = newey_west_mean(d_p3_sel, horizon=6)
    n_sel_days = len(d_p3_sel)
    se_p3_726 = float(nw_p3_sel["se"]) * math.sqrt(float(n_sel_days) / float(N_TEST_DAYS_TARGET))
    mde80_p3_726 = float(mde_80(se_p3_726))
    print(
        f"[L1 Select] Pre-test P3 MDE80 (scaled from {n_sel_days}d sel span -> {N_TEST_DAYS_TARGET}d): "
        f"sel_diff={nw_p3_sel['mean']:+.5f}, sel_SE={nw_p3_sel['se']:.5f} -> SE_726={se_p3_726:.5f}, MDE80={mde80_p3_726:.5f} "
        f"({'DESCRIPTIVE_ONLY' if mde80_p3_726 > 0.006 else 'POWERED <= 0.006'})",
        flush=True,
    )

    # Best L1 window on selection span (for P1/P2 candidate tracking!)
    best_sel_w = max(win_sel.keys(), key=lambda w: win_sel[w]["ic_all"])

    summary = {
        "selection_span": [SEL_START.isoformat(), SEL_END.isoformat()],
        "n_sel_folds": len(sel_folds),
        "n_sel_days": n_sel_days,
        "best_cfg_id": best_cfg_idx,
        "best_params": best_params,
        "chosen_input_mode": chosen_input_mode,
        "frozen_n_estimators": frozen_n_est,
        "best_l1_window_on_selection": best_sel_w,
        "best_l1_ic_on_selection": win_sel[best_sel_w]["ic_all"],
        "window_selection": win_sel,
        "lgbm_input_2x2": {
            "raw_ic_all": win_sel["expanding"]["ic_all"],
            "raw_ic_ex": win_sel["expanding"]["ic_ex"],
            "rg_ic_all": round(res_rg["best_ic_all"], 6),
            "rg_ic_ex": round(res_rg["best_ic_ex"], 6),
            "rg_best_n_est": res_rg["best_n_estimators"],
            "sub1024_ic_all": round(res_sub["best_ic_all"], 6),
            "sub1024_ic_ex": round(res_sub["best_ic_ex"], 6),
            "sub1024_best_n_est": res_sub["best_n_estimators"],
        },
        "pretest_mde80_p3": {
            "sel_mean_diff": float(nw_p3_sel["mean"]),
            "sel_hac6_se": float(nw_p3_sel["se"]),
            "n_sel_days": n_sel_days,
            "n_target_days": N_TEST_DAYS_TARGET,
            "projected_se_726": se_p3_726,
            "mde80_726": mde80_p3_726,
            "descriptive_only_flag": bool(mde80_p3_726 > 0.006),
        },
        "grid24_results": grid_results,
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "rss_gib": round(tree_rss_gib(), 2),
    }
    L1_SEL_JSON.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"[L1 Select DONE] Saved {L1_SEL_JSON} in {summary['elapsed_sec']:.1f}s (RSS={summary['rss_gib']:.2f} GiB).", flush=True)
    return summary


if __name__ == "__main__":
    run_l1_selection()
