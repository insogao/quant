"""L7 NNOPT Checkpoint 3 (`l7/nnopt/l1_surface_and_report_w.py`):

- `--train-surface`: Runs the full L1 `W x S` surface on `2022-01..2024-12` using frozen params &
  `n_estimators(W)` from `l1_selection.json` (resumable per cell, zero `p0_1_tick_cost` import!),
  plus the model-age decay curve (`k = 0..26` weeks) from the monthly `expanding` models.
- `--eval-report`: Evaluates daily RankIC, signal turnover, P3 + mechanism companion, all 5 mechanism
  readouts, and parallel `POOL 8` B-ledger (`Module B` + `V4`) across three lenses + per year, and
  writes `D:\\quant\\research_reframe\\l7\\nnopt\\REPORT_W.md`.
"""
from __future__ import annotations

from research_reframe.common.config import apply_cpu_env_defaults

apply_cpu_env_defaults(polars_threads=10)

import argparse
import datetime as dt
import gc
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
from lightgbm import LGBMRegressor
from scipy import stats as sp_stats

from research_reframe.common.config import (
    EX_EPISODE_END,
    EX_EPISODE_START,
    MAX_ALLOWED_DATE,
    REFRAME_ROOT,
    assert_max_date_le_2024,
    sha256_file,
)
from research_reframe.common.logging import log_attempt
from research_reframe.common.resources import tree_rss_gib
from research_reframe.common.stats import (
    newey_west_mean,
    paired_stationary_bootstrap_mean_diff,
    tost_conclusion,
    tost_stats,
)
from research_reframe.common.walkforward import (
    FC_START_DEFAULT,
    build_refit_schedule,
    daily_signal_turnover,
    select_pred_indices,
    select_train_indices,
)
from research_reframe.l7.nnopt.data_prep import MKT_STATE_COLS, build_or_load_2020_2024_cache
from research_reframe.l7.nnopt.l1_select import L1_SEL_JSON
from research_reframe.l7.nnopt.step0_audit import RESULTS_DIR
from research_reframe.ranking_v2 import SEED, daily_ic

NNOPT_DIR = REFRAME_ROOT / "l7" / "nnopt"
PREDS_DIR = RESULTS_DIR / "preds"
AGE_DECAY_PATH = RESULTS_DIR / "l1_age_decay_curve.parquet"
SURFACE_META_JSON = RESULTS_DIR / "l1_surface_train_meta.json"
REPORT_W_PATH = NNOPT_DIR / "REPORT_W.md"
REPORT_W_JSON = RESULTS_DIR / "report_w_summary.json"
PREREG_PATH = NNOPT_DIR / "PREREG.md"

LGBM_N_JOBS = 10
POOL_WORKERS_LEDGER = 8
TEST_START = dt.date(2022, 1, 1)
TEST_END = dt.date(2024, 12, 31)
TOST_BOUND_IC = 0.003

# All L1 surface cells: (cell_name, window, step, subsample_per_day)
L1_SURFACE_CELLS: tuple[tuple[str, str, str, int | None], ...] = (
    ("L1_3m_M", "3m", "monthly", None),
    ("L1_6m_M", "6m", "monthly", None),
    ("L1_12m_M", "12m", "monthly", None),
    ("L1_expanding_M", "expanding", "monthly", None),
    ("L1_exp_hl3_M", "exp_hl3", "monthly", None),
    ("L1_exp_hl6_M", "exp_hl6", "monthly", None),
    ("L1_exp_hl12_M", "exp_hl12", "monthly", None),
    ("L1_stale_3m_12m_M", "stale_3m_12m", "monthly", None),
    ("L1_expanding_sub1024_M", "expanding", "monthly", 1024),
    ("L1_3m_sub1024_M", "3m", "monthly", 1024),
    ("L1_3m_W", "3m", "weekly", None),
    ("L1_6m_W", "6m", "weekly", None),
    ("L1_expanding_W", "expanding", "weekly", None),
)


def _train_single_cell(
    cell_name: str,
    window: str,
    step: str,
    subsample_per_day: int | None,
    meta: pl.DataFrame,
    X_mat: np.ndarray,
    row_dates: np.ndarray,
    led_h5: np.ndarray,
    elig: np.ndarray,
    y_ok: np.ndarray,
    y_rank5: np.ndarray,
    y_raw5: np.ndarray,
    day_ids: np.ndarray,
    row_hashes: np.ndarray,
    cal: np.ndarray,
    best_params: dict[str, Any],
    n_est: int,
    *,
    record_age_decay: bool = False,
) -> dict[str, Any]:
    out_p = PREDS_DIR / f"{cell_name}.parquet"
    if out_p.exists() and (not record_age_decay or AGE_DECAY_PATH.exists()):
        print(f"  [Skip cached] {cell_name} ({out_p.name})", flush=True)
        return {"cell": cell_name, "cached": True}

    t0 = time.perf_counter()
    folds = build_refit_schedule(cal, TEST_START, TEST_END, step=step)

    test_mask = (row_dates >= np.datetime64(TEST_START, "D")) & (row_dates <= np.datetime64(TEST_END, "D")) & elig
    test_idx = np.flatnonzero(test_mask)
    pos_map = np.full(len(meta), -1, dtype=np.int32)
    pos_map[test_idx] = np.arange(len(test_idx), dtype=np.int32)
    preds_out = np.full(len(test_idx), np.nan, dtype=np.float32)

    age_rows: list[dict[str, Any]] = []
    train_row_counts: list[int] = []

    for fi, f in enumerate(folds):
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

        mcs = max(200, int(round(float(best_params["min_child_frac"]) * len(tr_idx))))
        model = LGBMRegressor(
            n_estimators=int(n_est),
            num_leaves=int(best_params["num_leaves"]),
            min_child_samples=mcs,
            learning_rate=0.05,
            colsample_bytree=float(best_params["colsample_bytree"]),
            reg_lambda=float(best_params["reg_lambda"]),
            n_jobs=LGBM_N_JOBS,
            random_state=SEED,
            deterministic=True,
            force_col_wise=True,
            verbosity=-1,
        )
        model.fit(X_tr, y_tr, sample_weight=tr_w)
        preds_out[pos_map[pr_idx]] = model.predict(X_pr).astype(np.float32)
        train_row_counts.append(int(len(tr_idx)))

        # Mechanism readout: model-age decay curve k = 0..26 weeks from monthly expanding models!
        if record_age_decay:
            horizon_end = min(TEST_END, f.t_k + dt.timedelta(days=27 * 7 - 1))
            fut_idx = select_pred_indices(row_dates, elig, f.t_k, horizon_end + dt.timedelta(days=1))
            if len(fut_idx) > 0:
                p_fut = model.predict(np.asarray(X_mat[fut_idx], dtype=np.float32)).astype(np.float64)
                y_fut = y_raw5[fut_idx]
                d_fut = row_dates[fut_idx]
                did_fut = day_ids[fut_idx]
                ok_f = np.isfinite(p_fut) & np.isfinite(y_fut)
                if np.any(ok_f):
                    df_ic = daily_ic(did_fut[ok_f], p_fut[ok_f], y_fut[ok_f]).drop_nulls()
                    # Map day_id -> date -> week_age k in 0..26
                    u_did, first_p = np.unique(did_fut[ok_f], return_index=True)
                    did_to_dt = dict(zip(u_did.tolist(), d_fut[ok_f][first_p].tolist()))
                    tk_64 = np.datetime64(f.t_k, "D")
                    for did_v, ic_v in zip(df_ic["day"].to_list(), df_ic["ic"].to_list()):
                        dt_v = did_to_dt[int(did_v)]
                        wk_k = int((np.datetime64(dt_v, "D") - tk_64).astype(int) // 7)
                        if 0 <= wk_k <= 26:
                            age_rows.append({"refit_date": f.t_k, "score_date": dt_v, "week_age": wk_k, "ic": float(ic_v)})

        del X_tr, X_pr, model
        if (fi + 1) % 25 == 0 or (fi + 1) == len(folds):
            gc.collect()
            print(
                f"    [{cell_name}] refit {fi+1:3d}/{len(folds)} (t_k={f.t_k}, rows={len(tr_idx):,}, elapsed={time.perf_counter()-t0:.1f}s, RSS={tree_rss_gib():.2f}GiB)",
                flush=True,
            )

    df_out = pl.DataFrame(
        {
            "symbol": meta["symbol"][test_idx],
            "date": meta["date"][test_idx],
            "day_id": meta["day_id"][test_idx],
            "prediction": preds_out,
        }
    )
    assert_max_date_le_2024(df_out, f"nnopt_pred_{cell_name}")
    df_out.write_parquet(out_p, compression="zstd")

    if record_age_decay and age_rows:
        pl.DataFrame(age_rows).write_parquet(AGE_DECAY_PATH, compression="zstd")

    elapsed = time.perf_counter() - t0
    info = {
        "cell": cell_name,
        "window": window,
        "step": step,
        "subsample_per_day": subsample_per_day,
        "n_refits": len(folds),
        "n_estimators": int(n_est),
        "mean_train_rows": int(round(float(np.mean(train_row_counts)))),
        "elapsed_sec": round(elapsed, 2),
        "rss_gib": round(tree_rss_gib(), 2),
    }
    log_attempt("l7_nnopt_l1_surface", info, idea_id="I046", fits=len(folds), max_date_read=TEST_END)
    print(f"  [DONE {cell_name}] {len(folds)} refits in {elapsed:.1f}s (mean_rows={info['mean_train_rows']:,}, RSS={info['rss_gib']:.2f}GiB)", flush=True)
    return info


def run_train_surface() -> None:
    PREDS_DIR.mkdir(parents=True, exist_ok=True)
    assert L1_SEL_JSON.exists(), f"Run l1_select.py first ({L1_SEL_JSON} missing)"
    sel = json.loads(L1_SEL_JSON.read_text(encoding="utf-8"))
    best_params = sel["best_params"]
    frozen_n_est = sel["frozen_n_estimators"]
    input_mode = sel["chosen_input_mode"]

    ds = build_or_load_2020_2024_cache()
    meta: pl.DataFrame = ds["meta"]
    X_mat: np.ndarray = ds["x_rg"] if input_mode == "rank_gauss" else ds["x_raw"]

    row_dates = meta["date"].to_numpy().astype("datetime64[D]")
    led_h5 = meta["label_end_h5"].to_numpy().astype("datetime64[D]")
    elig = meta["eligible"].to_numpy().astype(bool)
    day_ids = meta["day_id"].to_numpy().astype(np.int32)
    row_hashes = meta["row_hash"].to_numpy()
    y_rank5 = meta["y_rank5"].to_numpy().astype(np.float32)
    y_raw5 = meta["hold_resid5"].to_numpy().astype(np.float64)
    y_ok = np.isfinite(y_rank5) & np.isfinite(y_raw5)
    cal = np.unique(row_dates)

    print(
        f"[L1 Surface Train] Frozen params={best_params}, input_mode={input_mode}, n_est={frozen_n_est}",
        flush=True,
    )
    t_all = time.perf_counter()
    cell_infos: list[dict[str, Any]] = []
    for cell_name, win, step, sub in L1_SURFACE_CELLS:
        n_est = int(frozen_n_est[win])
        info = _train_single_cell(
            cell_name, win, step, sub,
            meta, X_mat, row_dates, led_h5, elig, y_ok, y_rank5, y_raw5, day_ids, row_hashes, cal,
            best_params, n_est,
            record_age_decay=(cell_name == "L1_expanding_M"),
        )
        cell_infos.append(info)

    SURFACE_META_JSON.write_text(
        json.dumps(
            {
                "input_mode": input_mode,
                "best_params": best_params,
                "frozen_n_estimators": frozen_n_est,
                "cells": cell_infos,
                "total_elapsed_sec": round(time.perf_counter() - t_all, 2),
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    print(f"[L1 Surface Train COMPLETE] Total wall time = {(time.perf_counter()-t_all)/60.0:.1f} min.", flush=True)


# ---------------------------------------------------------------------------
# Parallel B-Ledger Worker (POOL 8) — imported ONLY in `--eval-report` process!
# ---------------------------------------------------------------------------
_LEDGER_CTX: dict[str, Any] = {}


def _ledger_worker_init(payload: dict[str, Any]) -> None:
    import os
    os.environ["POLARS_MAX_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    _LEDGER_CTX.clear()
    _LEDGER_CTX.update(payload)


def _ledger_worker_run(args: tuple[str, str]) -> dict[str, Any]:
    cell_name, pred_path_str = args
    from research_reframe.common.data import is_bse_expr, load_explicit_predictions
    from research_reframe.common.ledger import LoserExitPolicy, run_loser_exit_ledger, run_preset
    from research_reframe.common.report import geometric_summary, summarize_three_lens_returns

    prepared = _LEDGER_CTX["prepared"]
    ex_ep_start = _LEDGER_CTX["ex_ep_start"]
    ex_ep_end = _LEDGER_CTX["ex_ep_end"]

    if pred_path_str == "__L0_C1_POS__":
        pred_f = load_explicit_predictions().select("date", "symbol", "prediction")
    else:
        pred_f = pl.read_parquet(pred_path_str).select("date", "symbol", "prediction")
    pred_e = pred_f.filter(~is_bse_expr("symbol"))

    # 1. Module B primary (M=100, q=30%, h=5d, 1M RMB)
    pol_b = LoserExitPolicy(m=100, h=5, exit_mode="percentile", exit_q=0.30, capital=1e6, costfree=False)
    db_f, _, _ = run_loser_exit_ledger(None, pred_f, pol_b, prepared=prepared, record=False)
    db_e, _, _ = run_loser_exit_ledger(None, pred_e, pol_b, prepared=prepared, record=False)

    # 2. V4 preset (N=50, H=10, 2N buffer, 1M RMB)
    dv4_f, _, _ = run_preset("V4", pred_f, prepared=prepared, costfree=False)
    dv4_e, _, _ = run_preset("V4", pred_e, prepared=prepared, costfree=False)

    def _pack(df_f: pd.DataFrame, df_e: pd.DataFrame, tag: str) -> dict[str, Any]:
        dates_s = pd.to_datetime(df_f["date"]).dt.date
        ex_m = ~((dates_s >= ex_ep_start) & (dates_s <= ex_ep_end))
        rf = df_f["return_"].to_numpy(dtype=np.float64)
        re = df_e["return_"].to_numpy(dtype=np.float64)
        rx = rf[ex_m.to_numpy()]
        gs_f = geometric_summary(rf)
        gs_e = geometric_summary(re)
        gs_x = geometric_summary(rx)
        prev_nav = df_f["nav"].shift(1, fill_value=1e6).to_numpy(dtype=np.float64)
        cost_drag_ann = float((df_f["cost"].to_numpy(dtype=np.float64) / np.maximum(prev_nav, 1.0)).mean() * 242.0) if "cost" in df_f.columns else float("nan")
        ann_to = float((0.5 * df_f["turnover_notional"].to_numpy(dtype=np.float64) / np.maximum(prev_nav, 1.0)).mean() * 242.0)
        return {
            "full": gs_f,
            "ex_bse": gs_e,
            "ex_ep": gs_x,
            "cost_drag_ann": cost_drag_ann,
            "ann_turnover": ann_to,
            "three_lens_rows": summarize_three_lens_returns(df_f, df_e, variant=f"{cell_name} [{tag}]"),
        }

    return {
        "cell": cell_name,
        "mod_b": _pack(db_f, db_e, "ModB"),
        "v4": _pack(dv4_f, dv4_e, "V4"),
    }


def _build_window_ensemble_pred(meta: pl.DataFrame) -> Path:
    """Build cross-window equal-rank ensemble of monthly {3m, 6m, 12m, expanding}."""
    out_p = PREDS_DIR / "L1_WinEns_M.parquet"
    parts = ["L1_3m_M", "L1_6m_M", "L1_12m_M", "L1_expanding_M"]
    base = pl.read_parquet(PREDS_DIR / f"{parts[0]}.parquet").select("symbol", "date", "day_id")
    rk_cols = []
    for k in parts:
        df_k = pl.read_parquet(PREDS_DIR / f"{k}.parquet").with_columns(
            (pl.col("prediction").rank(method="average").over("date") / pl.col("prediction").count().over("date")).alias(f"rk_{k}")
        ).select("symbol", "date", f"rk_{k}")
        base = base.join(df_k, on=["symbol", "date"], how="left")
        rk_cols.append(f"rk_{k}")
    ens = base.with_columns(pl.mean_horizontal(rk_cols).cast(pl.Float32).alias("prediction")).select("symbol", "date", "day_id", "prediction")
    ens.write_parquet(out_p, compression="zstd")
    return out_p


def run_eval_and_report_w() -> dict[str, Any]:
    from research_reframe.common.data import load_explicit_predictions, load_truncated_panel, trim_panel_to_work_window
    from research_reframe.common.ledger import prepare_market
    from research_reframe.common.report import format_three_lens_returns_table

    t0 = time.perf_counter()
    sel = json.loads(L1_SEL_JSON.read_text(encoding="utf-8"))
    prereg_sha = sha256_file(PREREG_PATH) if PREREG_PATH.exists() else "N/A"

    ds = build_or_load_2020_2024_cache()
    meta: pl.DataFrame = ds["meta"].filter(
        (pl.col("date") >= pl.lit(TEST_START)) & (pl.col("date") <= pl.lit(TEST_END)) & pl.col("eligible")
    )
    mkt_df: pl.DataFrame = ds["mkt_state"]

    # Create cross-window ensemble parquet
    ens_path = _build_window_ensemble_pred(meta)

    # List of all cells to evaluate (including L0 legacy ref & Window Ensemble)
    eval_items: list[tuple[str, str]] = [("L0_C1_POS_legacy", "__L0_C1_POS__")]
    for cell_name, _, _, _ in L1_SURFACE_CELLS:
        p = PREDS_DIR / f"{cell_name}.parquet"
        assert p.exists(), f"Missing prediction parquet: {p}"
        eval_items.append((cell_name, str(p)))
    eval_items.append(("L1_WinEns_M", str(ens_path)))

    # 1. Daily RankIC (all, ex_open_limit, per-year) & signal turnover
    print(f"[Report W] Computing daily RankIC & signal turnover for {len(eval_items)} cells...", flush=True)
    meta_keys = meta.select("symbol", "date", "day_id", "hold_resid5", "ex_open_limit", "is_bse")
    ic_tables: dict[str, pl.DataFrame] = {}  # day_id -> date, ic_all, ic_ex
    cell_ic_stats: dict[str, dict[str, Any]] = {}
    pred_arrays: dict[str, np.ndarray] = {}

    did_to_date = dict(zip(meta_keys.select("day_id", "date").unique()["day_id"].to_list(), meta_keys.select("day_id", "date").unique()["date"].to_list()))

    for cname, pstr in eval_items:
        if pstr == "__L0_C1_POS__":
            pdf = load_explicit_predictions().select("symbol", "date", "prediction")
        else:
            pdf = pl.read_parquet(pstr).select("symbol", "date", "prediction")
        j = meta_keys.join(pdf, on=["symbol", "date"], how="left", maintain_order="left")
        p_arr = j["prediction"].to_numpy().astype(np.float64)
        if cname in ("L1_3m_M", "L1_expanding_M", "L1_6m_M", "L1_stale_3m_12m_M"):
            pred_arrays[cname] = p_arr
        y_arr = j["hold_resid5"].to_numpy().astype(np.float64)
        d_arr = j["day_id"].to_numpy().astype(np.int32)
        ex_arr = j["ex_open_limit"].to_numpy().astype(bool)

        ok = np.isfinite(p_arr) & np.isfinite(y_arr)
        ok_ex = ok & ex_arr
        df_all = daily_ic(d_arr[ok], p_arr[ok], y_arr[ok]).drop_nulls().select(pl.col("day").alias("day_id"), pl.col("ic").alias("ic_all"))
        df_ex = daily_ic(d_arr[ok_ex], p_arr[ok_ex], y_arr[ok_ex]).drop_nulls().select(pl.col("day").alias("day_id"), pl.col("ic").alias("ic_ex"))
        df_m = df_all.join(df_ex, on="day_id", how="inner").with_columns(
            pl.col("day_id").replace_strict(did_to_date).alias("date")
        ).sort("day_id")
        ic_tables[cname] = df_m

        nw_all = newey_west_mean(df_m["ic_all"].to_numpy(), horizon=6)
        nw_ex = newey_west_mean(df_m["ic_ex"].to_numpy(), horizon=6)
        by_yr = {}
        for yr in (2022, 2023, 2024):
            sub_y = df_m.filter(pl.col("date").dt.year() == yr)["ic_all"].to_numpy()
            by_yr[str(yr)] = float(np.mean(sub_y)) if len(sub_y) else float("nan")
        to_info = daily_signal_turnover(j["date"].to_numpy(), j["symbol"].to_numpy(), p_arr)

        cell_ic_stats[cname] = {
            "ic_all": float(nw_all["mean"]),
            "se_all": float(nw_all["se"]),
            "t_all": float(nw_all["t"]),
            "ic_ex": float(nw_ex["mean"]),
            "t_ex": float(nw_ex["t"]),
            "n_days": int(len(df_m)),
            "by_year": by_yr,
            "rank_autocorr": float(to_info["rank_autocorr"]),
            "rank_turnover": float(to_info["rank_turnover"]),
        }
        print(
            f"  {cname:24s}: IC_all={nw_all['mean']:.5f} (t={nw_all['t']:5.2f}) | IC_ex={nw_ex['mean']:.5f} | "
            f"22/23/24={by_yr['2022']:.4f}/{by_yr['2023']:.4f}/{by_yr['2024']:.4f} | rank_to={to_info['rank_turnover']:.3f}",
            flush=True,
        )

    # 2. P3 Fixed Contrast & Mechanism Contrasts (daily paired HAC6 + stationary boot + TOST +-0.003)
    def _paired_contrast(series_a: pl.DataFrame, series_b: pl.DataFrame, col: str = "ic_all", seed: int = 20261205) -> dict[str, Any]:
        j = series_a.select("day_id", "date", pl.col(col).alias("a")).join(
            series_b.select("day_id", pl.col(col).alias("b")), on="day_id", how="inner"
        ).sort("day_id")
        a = j["a"].to_numpy().astype(np.float64)
        b = j["b"].to_numpy().astype(np.float64)
        diff = a - b
        nw = newey_west_mean(diff, horizon=6)
        bt = paired_stationary_bootstrap_mean_diff(a, b, mean_block=20.0, n_boot=10_000, seed=seed)
        tt = tost_stats(nw["mean"], nw["se"], eq_bound=TOST_BOUND_IC)
        conc = tost_conclusion(nw["mean"], nw["p"], tt["tost_p"], alpha=0.05, eq_bound=TOST_BOUND_IC)
        return {
            "n_days": int(len(diff)),
            "mean_a": float(np.mean(a)),
            "mean_b": float(np.mean(b)),
            "delta": float(nw["mean"]),
            "hac6_se": float(nw["se"]),
            "hac6_t": float(nw["t"]),
            "hac6_p_two": float(nw["p"]),
            "boot_se": float(bt["boot_se"]),
            "boot_p_two": float(bt["p_two_sided"]),
            "tost_p": float(tt["tost_p"]),
            "tost_conclusion": conc,
            "daily_df": j.with_columns((pl.col("a") - pl.col("b")).alias("diff")),
        }

    # P3: mean(IC of L1 at W=3m and 6m) - L1 expanding, monthly S
    df_p3_short = (
        ic_tables["L1_3m_M"].select("day_id", "date", pl.col("ic_all").alias("i3"), pl.col("ic_ex").alias("e3"))
        .join(ic_tables["L1_6m_M"].select("day_id", pl.col("ic_all").alias("i6"), pl.col("ic_ex").alias("e6")), on="day_id", how="inner")
        .with_columns(
            (0.5 * (pl.col("i3") + pl.col("i6"))).alias("ic_all"),
            (0.5 * (pl.col("e3") + pl.col("e6"))).alias("ic_ex"),
        )
    )
    p3_all = _paired_contrast(df_p3_short, ic_tables["L1_expanding_M"], "ic_all", seed=202612051)
    p3_ex = _paired_contrast(df_p3_short, ic_tables["L1_expanding_M"], "ic_ex", seed=202612052)
    mech_stale = _paired_contrast(ic_tables["L1_3m_M"], ic_tables["L1_stale_3m_12m_M"], "ic_all", seed=202612053)
    mech_stale_vs_exp = _paired_contrast(ic_tables["L1_stale_3m_12m_M"], ic_tables["L1_expanding_M"], "ic_all", seed=202612054)
    mech_hl3 = _paired_contrast(ic_tables["L1_exp_hl3_M"], ic_tables["L1_expanding_M"], "ic_all", seed=202612055)
    mech_hl6 = _paired_contrast(ic_tables["L1_exp_hl6_M"], ic_tables["L1_expanding_M"], "ic_all", seed=202612056)
    mech_hl12 = _paired_contrast(ic_tables["L1_exp_hl12_M"], ic_tables["L1_expanding_M"], "ic_all", seed=202612057)
    mech_ens = _paired_contrast(ic_tables["L1_WinEns_M"], ic_tables["L1_expanding_M"], "ic_all", seed=202612058)
    mech_wk_3m = _paired_contrast(ic_tables["L1_3m_W"], ic_tables["L1_3m_M"], "ic_all", seed=202612059)
    mech_wk_exp = _paired_contrast(ic_tables["L1_expanding_W"], ic_tables["L1_expanding_M"], "ic_all", seed=202612060)

    # 3. Mechanism Readout: Model-Age Decay Curve (k = 0..26 weeks)
    age_curve_rows: list[dict[str, Any]] = []
    if AGE_DECAY_PATH.exists():
        age_df = pl.read_parquet(AGE_DECAY_PATH)
        for k in range(27):
            vals = age_df.filter(pl.col("week_age") == k)["ic"].to_numpy()
            if len(vals) > 0:
                age_curve_rows.append({"week_age": k, "mean_ic": float(np.mean(vals)), "n_obs": int(len(vals))})
    age_slope = float("nan")
    if len(age_curve_rows) >= 5:
        xs = np.array([r["week_age"] for r in age_curve_rows], dtype=np.float64)
        ys = np.array([r["mean_ic"] for r in age_curve_rows], dtype=np.float64)
        age_slope = float(np.polyfit(xs, ys, 1)[0])

    # 4. Mechanism Readout: Monthly Rank Correlation (3m vs expanding) & C2 Market-State Predictability
    d_col = meta_keys["date"].to_numpy()
    p3_arr = pred_arrays["L1_3m_M"]
    pe_arr = pred_arrays["L1_expanding_M"]
    ok_c = np.isfinite(p3_arr) & np.isfinite(pe_arr)
    monthly_corrs: dict[str, float] = {}
    ym_strs = pd.to_datetime(d_col).strftime("%Y-%m").to_numpy()
    for ym in sorted(np.unique(ym_strs)):
        m = ok_c & (ym_strs == ym)
        if int(m.sum()) >= 500:
            monthly_corrs[str(ym)] = float(sp_stats.spearmanr(p3_arr[m], pe_arr[m]).statistic)
    mean_3m_exp_corr = float(np.mean(list(monthly_corrs.values()))) if monthly_corrs else float("nan")

    # C2 market-state predictability of daily short-window win (P3 daily diff vs 6 causal market-state scalars)
    p3_mkt = p3_all["daily_df"].join(mkt_df, on="date", how="inner").sort("date")
    c2_pred_rows: list[dict[str, Any]] = []
    y_diff = p3_mkt["diff"].to_numpy().astype(np.float64)
    for col in MKT_STATE_COLS:
        x_v = p3_mkt[col].to_numpy().astype(np.float64)
        ok_m = np.isfinite(x_v) & np.isfinite(y_diff)
        xv, yv = x_v[ok_m], y_diff[ok_m]
        xz = (xv - np.mean(xv)) / max(float(np.std(xv)), 1e-12)
        # Slope of diff on standardized state feature, with HAC6 SE on xz * (yv - mean(yv))
        r_pear = float(sp_stats.pearsonr(xz, yv).statistic)
        beta = float(np.mean(xz * (yv - np.mean(yv))))
        nw_b = newey_west_mean(xz * (yv - np.mean(yv)), horizon=6)
        q_lo = float(np.quantile(xv, 0.20))
        q_hi = float(np.quantile(xv, 0.80))
        c2_pred_rows.append(
            {
                "state_feature": col,
                "corr_with_p3_diff": round(r_pear, 4),
                "slope_per_1sd": round(beta, 5),
                "hac6_t": round(float(nw_b["t"]), 2),
                "mean_diff_q1_low": round(float(np.mean(yv[xv <= q_lo])), 5),
                "mean_diff_q5_high": round(float(np.mean(yv[xv >= q_hi])), 5),
                "q5_minus_q1": round(float(np.mean(yv[xv >= q_hi]) - np.mean(yv[xv <= q_lo])), 5),
            }
        )

    # 5. Parallel B-Ledger Evaluation (POOL 8) — Module B + V4 across all 15 cells!
    print(f"[Report W] Running parallel B-ledger (ModB + V4, POOL={POOL_WORKERS_LEDGER}) for {len(eval_items)} cells...", flush=True)
    mkt_cols = [
        "date", "symbol", "day_id", "open", "high", "low", "close", "factor",
        "vol20", "size_proxy", "amount", "prev_close", "suspect_action",
    ]
    panel_w = trim_panel_to_work_window(load_truncated_panel(use_cache=True, columns=mkt_cols), dt.date(2021, 11, 1))
    prepared = prepare_market(panel_w)
    del panel_w
    gc.collect()

    payload = {"prepared": prepared, "ex_ep_start": EX_EPISODE_START, "ex_ep_end": EX_EPISODE_END}
    with ProcessPoolExecutor(max_workers=POOL_WORKERS_LEDGER, initializer=_ledger_worker_init, initargs=(payload,)) as ex:
        ledger_list = list(ex.map(_ledger_worker_run, eval_items))
    ledger_by_cell = {r["cell"]: r for r in ledger_list}

    # Build Opening Three-Lens + Per-Year Returns Table (Module B primary for flagship arms + V4 for P3 arms)
    opening_rows_b: list[dict[str, Any]] = []
    opening_rows_v4: list[dict[str, Any]] = []
    for k in ("L0_C1_POS_legacy", "L1_expanding_M", "L1_3m_M", "L1_6m_M", "L1_12m_M", "L1_exp_hl6_M", "L1_stale_3m_12m_M", "L1_expanding_W", "L1_WinEns_M"):
        opening_rows_b.extend(ledger_by_cell[k]["mod_b"]["three_lens_rows"])
    for k in ("L0_C1_POS_legacy", "L1_expanding_M", "L1_3m_M", "L1_6m_M", "L1_WinEns_M"):
        opening_rows_v4.extend(ledger_by_cell[k]["v4"]["three_lens_rows"])

    # Clean non-DataFrame copies for JSON
    def _strip_df(d: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in d.items() if k != "daily_df"}

    mde_p3 = sel["pretest_mde80_p3"]
    p3_flag = "DESCRIPTIVE_ONLY (MDE80 > 0.006)" if mde_p3["descriptive_only_flag"] else "POWERED (MDE80 <= 0.006)"

    # Assemble REPORT_W.md
    lines = [
        "# L7 NNOPT — Interim Report: Track W (`W × S` Window Surface & Short-Window Hypothesis)",
        "",
        f"- **Date:** 2026-12-05 | **Idea:** `I046` | **Scope:** Candidate / descriptive only (`2022–2024` spent; strictly `<= 2024-12-31`).",
        f"- **Pre-registration:** [`PREREG.md`](file:///D:/quant/research_reframe/l7/nnopt/PREREG.md) (`sha256: {prereg_sha}`) | **Step 0 Audit:** [`STEP0.md`](file:///D:/quant/research_reframe/l7/nnopt/STEP0.md).",
        f"- **Frozen L1 Config (selected strictly on `2021-07..2021-12`, 24-config grid):** `{sel['best_params']}`, input=`{sel['chosen_input_mode']}`, `n_estimators(W)={sel['frozen_n_estimators']}`.",
        f"- **Pre-Test MDE80 for P3 (estimated BEFORE viewing 2022–2024, scaled from `{mde_p3['n_sel_days']}d` selection span → `726d`):** `SE_726 = {mde_p3['projected_se_726']:.5f}`, **`MDE80 = {mde_p3['mde80_726']:.5f}`** → **{p3_flag}**.",
        f"- **P3 Primary Fixed Contrast (`mean(L1_3m, L1_6m) − L1_expanding`, monthly `S`, `2022–2024`, `726d`):**",
        f"  - `IC (all)`: `{p3_all['mean_a']:.5f}` vs `{p3_all['mean_b']:.5f}` → **`Δ = {p3_all['delta']:+.5f}`** (`HAC6 SE = {p3_all['hac6_se']:.5f}`, `t = {p3_all['hac6_t']:+.2f}`, `p_two = {p3_all['hac6_p_two']:.4f}`, `boot p_two = {p3_all['boot_p_two']:.4f}`, `TOST ±0.003 p = {p3_all['tost_p']:.4f}` → *{p3_all['tost_conclusion']}*).",
        f"  - `IC (ex_open_limit)`: `{p3_ex['mean_a']:.5f}` vs `{p3_ex['mean_b']:.5f}` → **`Δ = {p3_ex['delta']:+.5f}`** (`t = {p3_ex['hac6_t']:+.2f}`, `p_two = {p3_ex['hac6_p_two']:.4f}`).",
        f"  - **Mechanism Companion (`L1_3m − stale_3m_12m`, exact equal rows):** `{mech_stale['mean_a']:.5f}` vs `{mech_stale['mean_b']:.5f}` → **`Δ = {mech_stale['delta']:+.5f}`** (`t = {mech_stale['hac6_t']:+.2f}`, `p_two = {mech_stale['hac6_p_two']:.4f}`).",
        "",
        "## 1. Opening Returns Table (Three Lenses + Per Year, 242-Day Annualisation)",
        "",
        "### 1A. Module B Primary (`M=100, q=30%, h=5d, 1M RMB`)",
        "",
        format_three_lens_returns_table(opening_rows_b),
        "",
        "### 1B. V4 Preset (`N=50, H=10, 2N buffer, 1M RMB`)",
        "",
        format_three_lens_returns_table(opening_rows_v4),
        "",
        "## 2. Full L1 `W × S` Surface (`2022–2024`, All 15 Evaluated Arms)",
        "",
        "| Cell | `IC (all)` | `HAC6 t` | `IC (ex_lim)` | `2022 / 2023 / 2024 IC` | Rank TO | ModB `ex-ep` LogG / MDD / Cal | ModB Full LogG / Cost | V4 `ex-ep` LogG / MDD / Cal |",
        "|---|---:|---:|---:|---|---:|---|---|---|",
    ]
    for cname, _ in eval_items:
        cs = cell_ic_stats[cname]
        lb = ledger_by_cell[cname]["mod_b"]
        lv = ledger_by_cell[cname]["v4"]
        by = cs["by_year"]
        lines.append(
            f"| **{cname}** | `{cs['ic_all']:.5f}` | `{cs['t_all']:.2f}` | `{cs['ic_ex']:.5f}` | "
            f"`{by['2022']:.4f} / {by['2023']:.4f} / {by['2024']:.4f}` | `{cs['rank_turnover']:.3f}` | "
            f"`{lb['ex_ep']['log_growth']*100:+.2f}%` / `{lb['ex_ep']['mdd']*100:.1f}%` / `{lb['ex_ep']['calmar']:+.2f}` | "
            f"`{lb['full']['log_growth']*100:+.2f}%` / `{lb['cost_drag_ann']*100:.2f}%` | "
            f"`{lv['ex_ep']['log_growth']*100:+.2f}%` / `{lv['ex_ep']['mdd']*100:.1f}%` / `{lv['ex_ep']['calmar']:+.2f}` |"
        )

    lines.extend(
        [
            "",
            "## 3. P3 & Mechanism Contrasts Summary (`2022–2024`, Daily Paired HAC6 + Stationary Bootstrap + TOST `±0.003`)",
            "",
            "| Contrast | `IC_A` | `IC_B` | `ΔIC` | `HAC6 SE` | `HAC6 t` | `HAC6 p_two` | `Boot p_two` | `TOST p` | Interpretation |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for lbl, c in [
        ("**P3 (Primary): `mean(3m,6m) − expanding` (M)**", p3_all),
        ("P3 (`ex_open_limit`)", p3_ex),
        ("**Mechanism: `3m − stale_3m_12m` (equal rows)**", mech_stale),
        ("Sample-size: `stale_3m_12m − expanding` (M)", mech_stale_vs_exp),
        ("Recency: `exp_hl3 − expanding` (M)", mech_hl3),
        ("Recency: `exp_hl6 − expanding` (M)", mech_hl6),
        ("Recency: `exp_hl12 − expanding` (M)", mech_hl12),
        ("Window Ensemble: `WinEns − expanding` (M)", mech_ens),
        ("Step Cadence: `3m_W − 3m_M`", mech_wk_3m),
        ("Step Cadence: `expanding_W − expanding_M`", mech_wk_exp),
    ]:
        lines.append(
            f"| {lbl} | `{c['mean_a']:.5f}` | `{c['mean_b']:.5f}` | `{c['delta']:+.5f}` | `{c['hac6_se']:.5f}` | "
            f"`{c['hac6_t']:+.2f}` | `{c['hac6_p_two']:.4f}` | `{c['boot_p_two']:.4f}` | `{c['tost_p']:.4f}` | {c['tost_conclusion']} |"
        )

    lines.extend(
        [
            "",
            "## 4. Mechanism Readouts (User's Short-Window Hypothesis, Descriptive)",
            "",
            f"### 4.1 Model-Age Decay Curve (`L1_expanding` Frozen `k = 0..26` Weeks Earlier; OLS Slope = `{age_slope:+.6f}` IC/week)",
            "",
            "| Week Age `k` | `0` | `1` | `2` | `4` | `8` | `12` | `16` | `20` | `26` |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    age_map = {r["week_age"]: r["mean_ic"] for r in age_curve_rows}
    age_vals = " | ".join(f"`{age_map[k]:.5f}`" if k in age_map else "—" for k in (0, 1, 2, 4, 8, 12, 16, 20, 26))
    lines.append(f"| **Mean Daily RankIC** | {age_vals} |")

    lines.extend(
        [
            "",
            f"### 4.2 Prediction Rank Correlation (`L1_3m_M` vs `L1_expanding_M`) & C2 Market-State Predictability of Short-Window Wins",
            "",
            f"- Mean monthly Spearman rank correlation between `L1_3m_M` and `L1_expanding_M` (`2022–2024`, 36 months): **`{mean_3m_exp_corr:.4f}`** (min `{min(monthly_corrs.values()):.4f}`, max `{max(monthly_corrs.values()):.4f}`).",
            "- Daily `ΔIC_P3(t) = mean(IC_3m, IC_6m) − IC_expanding` regressed on each standardized causal C2 market-state scalar (`<= t`):",
            "",
            "| Causal Market-State Feature | Corr with `ΔIC_P3` | Slope per 1-SD | `HAC6 t` | Mean `ΔIC` Q1 (Low) | Mean `ΔIC` Q5 (High) | `Q5 − Q1` |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in c2_pred_rows:
        lines.append(
            f"| `{r['state_feature']}` | `{r['corr_with_p3_diff']:+.4f}` | `{r['slope_per_1sd']:+.5f}` | `{r['hac6_t']:+.2f}` | "
            f"`{r['mean_diff_q1_low']:+.5f}` | `{r['mean_diff_q5_high']:+.5f}` | `{r['q5_minus_q1']:+.5f}` |"
        )

    lines.extend(
        [
            "",
            "### 4.3 Selection-Span LGBM 2×2 Input & Subsample Diagnostic (`2021-07..2021-12`)",
            f"- `raw` IC_all = `{sel['lgbm_input_2x2']['raw_ic_all']:.5f}` vs `rank-gauss` IC_all = `{sel['lgbm_input_2x2']['rg_ic_all']:.5f}` (`1024/day` subsample = `{sel['lgbm_input_2x2']['sub1024_ic_all']:.5f}`).",
            f"- Note: until 2023, `expanding` ≈ 24 months, so `W = 24m` was dropped per spec.",
            f"- Eval & B-ledger elapsed: `{time.perf_counter()-t0:.1f}s`, RSS: `{tree_rss_gib():.2f} GiB`.",
        ]
    )

    REPORT_W_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")

    out_summary = {
        "prereg_sha256": prereg_sha,
        "selection_summary": sel,
        "cell_ic_stats": cell_ic_stats,
        "p3_all": _strip_df(p3_all),
        "p3_ex": _strip_df(p3_ex),
        "mech_stale": _strip_df(mech_stale),
        "mech_stale_vs_exp": _strip_df(mech_stale_vs_exp),
        "mech_hl3": _strip_df(mech_hl3),
        "mech_hl6": _strip_df(mech_hl6),
        "mech_hl12": _strip_df(mech_hl12),
        "mech_ens": _strip_df(mech_ens),
        "mech_wk_3m": _strip_df(mech_wk_3m),
        "mech_wk_exp": _strip_df(mech_wk_exp),
        "age_decay_curve": age_curve_rows,
        "age_decay_slope_per_week": age_slope,
        "mean_monthly_3m_exp_corr": mean_3m_exp_corr,
        "monthly_3m_exp_corrs": monthly_corrs,
        "c2_state_predictability": c2_pred_rows,
        "ledger_summary": {
            k: {
                "mod_b_full_logg": v["mod_b"]["full"]["log_growth"],
                "mod_b_exep_logg": v["mod_b"]["ex_ep"]["log_growth"],
                "mod_b_exbse_logg": v["mod_b"]["ex_bse"]["log_growth"],
                "mod_b_exep_mdd": v["mod_b"]["ex_ep"]["mdd"],
                "mod_b_exep_calmar": v["mod_b"]["ex_ep"]["calmar"],
                "mod_b_cost_drag_ann": v["mod_b"]["cost_drag_ann"],
                "v4_full_logg": v["v4"]["full"]["log_growth"],
                "v4_exep_logg": v["v4"]["ex_ep"]["log_growth"],
                "v4_exep_mdd": v["v4"]["ex_ep"]["mdd"],
                "v4_exep_calmar": v["v4"]["ex_ep"]["calmar"],
            }
            for k, v in ledger_by_cell.items()
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    REPORT_W_JSON.write_text(json.dumps(out_summary, indent=2, default=str), encoding="utf-8")
    print(f"\n[Report W DONE] Wrote {REPORT_W_PATH} & {REPORT_W_JSON} in {out_summary['elapsed_sec']:.1f}s.", flush=True)
    return out_summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-surface", action="store_true")
    ap.add_argument("--eval-report", action="store_true")
    args = ap.parse_args()
    if args.train_surface:
        run_train_surface()
    if args.eval_report:
        run_eval_and_report_w()
