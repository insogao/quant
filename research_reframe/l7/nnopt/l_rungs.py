"""L7 NNOPT (`l7/nnopt/l_rungs.py`) — Tree Reference Rungs L2, L3-warm, and L4-pre.

Implements `L7_NNOPT_SYNTHESIS_v0.2.md` §2:
- `L2`: 5-seed bag of L1 (`feature_fraction_seed` / `bagging_seed` / `random_state` varied + subsample=0.8)
  on monthly `expanding` (selected best W) + `3m` & `6m` for parity.
- `L3-warm`: Weekly continual mode (`init_model` from previous weekly refit, adding `k` trees on
  newest week + window replay; `k` and replay ratio frozen on selection span `2021-07..2021-12`).
- `L4-pre`: Long-history pretrain on `2011..t_k` using strictly the 62 daily-only features (27 intraday
  columns masked to NaN in phase 1), then `init_model` boosting on the last `W` with all 89 features
  (`n_pre`, `n_ft`, and `W` frozen on selection span `2021-07..2021-12`).
"""
from __future__ import annotations

from research_reframe.common.config import apply_cpu_env_defaults

apply_cpu_env_defaults(polars_threads=10)

import datetime as dt
import gc
import json
import time
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl
from lightgbm import LGBMRegressor

from research_reframe.common.config import assert_max_date_le_2024
from research_reframe.common.logging import log_attempt
from research_reframe.common.resources import tree_rss_gib
from research_reframe.common.walkforward import (
    FC_START_DEFAULT,
    build_refit_schedule,
    select_pred_indices,
    select_train_indices,
)
from research_reframe.l7.nnopt.data_prep import (
    build_or_load_2011_2019_pretrain_cache,
    build_or_load_2020_2024_cache,
)
from research_reframe.l7.nnopt.l1_select import L1_SEL_JSON, SEL_END, SEL_START
from research_reframe.l7.nnopt.l1_surface_and_report_w import PREDS_DIR, TEST_END, TEST_START
from research_reframe.l7.nnopt.step0_audit import C1_POS_89, DAILY_62, RESULTS_DIR
from research_reframe.ranking_v2 import SEED, daily_ic

LGBM_N_JOBS = 10
L_RUNGS_JSON = RESULTS_DIR / "l_rungs_summary.json"
L2_SEEDS: tuple[int, ...] = (SEED, SEED + 101, SEED + 202, SEED + 303, SEED + 404)
INTRADAY_COL_INDICES: tuple[int, ...] = tuple(i for i, c in enumerate(C1_POS_89) if c not in set(DAILY_62))
assert len(INTRADAY_COL_INDICES) == 27


def _run_l2_bag(
    cell_name: str,
    window: str,
    meta: pl.DataFrame,
    X_mat: np.ndarray,
    row_dates: np.ndarray,
    led_h5: np.ndarray,
    elig: np.ndarray,
    y_ok: np.ndarray,
    y_rank5: np.ndarray,
    cal: np.ndarray,
    best_params: dict[str, Any],
    n_est: int,
    span_start: dt.date,
    span_end: dt.date,
    save_parquet: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    out_p = PREDS_DIR / f"{cell_name}.parquet"
    span_mask = (row_dates >= np.datetime64(span_start, "D")) & (row_dates <= np.datetime64(span_end, "D")) & elig
    span_idx = np.flatnonzero(span_mask)
    if save_parquet and out_p.exists():
        print(f"  [Skip cached] {cell_name}", flush=True)
        df_c = pl.read_parquet(out_p)
        return df_c["prediction"].to_numpy().astype(np.float32), {"cell": cell_name, "cached": True}

    t0 = time.perf_counter()
    folds = build_refit_schedule(cal, span_start, span_end, step="monthly")
    pos_map = np.full(len(meta), -1, dtype=np.int32)
    pos_map[span_idx] = np.arange(len(span_idx), dtype=np.int32)
    preds_acc = np.zeros(len(span_idx), dtype=np.float64)

    for fi, f in enumerate(folds):
        tr_idx, tr_w = select_train_indices(row_dates, led_h5, elig, y_ok, f.t_k, window, fc_start=FC_START_DEFAULT)
        pr_idx = select_pred_indices(row_dates, elig, f.t_k, f.t_next)
        X_tr = np.asarray(X_mat[tr_idx], dtype=np.float32)
        y_tr = y_rank5[tr_idx]
        X_pr = np.asarray(X_mat[pr_idx], dtype=np.float32)
        mcs = max(200, int(round(float(best_params["min_child_frac"]) * len(tr_idx))))

        p_fold = np.zeros(len(pr_idx), dtype=np.float64)
        for sd in L2_SEEDS:
            model = LGBMRegressor(
                n_estimators=int(n_est),
                num_leaves=int(best_params["num_leaves"]),
                min_child_samples=mcs,
                learning_rate=0.05,
                colsample_bytree=float(best_params["colsample_bytree"]),
                subsample=0.80,
                subsample_freq=1,
                reg_lambda=float(best_params["reg_lambda"]),
                n_jobs=LGBM_N_JOBS,
                random_state=int(sd),
                feature_fraction_seed=int(sd) + 11,
                bagging_seed=int(sd) + 23,
                deterministic=True,
                force_col_wise=True,
                verbosity=-1,
            )
            model.fit(X_tr, y_tr, sample_weight=tr_w)
            p_fold += model.predict(X_pr).astype(np.float64) / float(len(L2_SEEDS))
            del model

        preds_acc[pos_map[pr_idx]] = p_fold
        del X_tr, X_pr
        if (fi + 1) % 12 == 0 or (fi + 1) == len(folds):
            gc.collect()
            print(f"    [{cell_name}] refit {fi+1:2d}/{len(folds)} (elapsed={time.perf_counter()-t0:.1f}s, RSS={tree_rss_gib():.2f}GiB)", flush=True)

    preds_f = preds_acc.astype(np.float32)
    if save_parquet:
        df_out = pl.DataFrame({
            "symbol": meta["symbol"][span_idx],
            "date": meta["date"][span_idx],
            "day_id": meta["day_id"][span_idx],
            "prediction": preds_f,
        })
        assert_max_date_le_2024(df_out, f"nnopt_{cell_name}")
        df_out.write_parquet(out_p, compression="zstd")

    info = {"cell": cell_name, "window": window, "n_refits": len(folds), "n_seeds": len(L2_SEEDS), "elapsed_sec": round(time.perf_counter() - t0, 2)}
    log_attempt("l7_nnopt_l_rungs", info, idea_id="I046", fits=len(folds) * len(L2_SEEDS), max_date_read=span_end)
    return preds_f, info


def _run_l3_warm_continual(
    cell_name: str,
    meta: pl.DataFrame,
    X_mat: np.ndarray,
    row_dates: np.ndarray,
    led_h5: np.ndarray,
    elig: np.ndarray,
    y_ok: np.ndarray,
    y_rank5: np.ndarray,
    cal: np.ndarray,
    best_params: dict[str, Any],
    n_init: int,
    k_add: int,
    replay_window: str,
    span_start: dt.date,
    span_end: dt.date,
    save_parquet: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Weekly continual boosting: cold init on `expanding` at start, then each week adds `k_add` trees
    via `init_model` on newest label-complete week + replay sample from `replay_window`."""
    out_p = PREDS_DIR / f"{cell_name}.parquet"
    span_mask = (row_dates >= np.datetime64(span_start, "D")) & (row_dates <= np.datetime64(span_end, "D")) & elig
    span_idx = np.flatnonzero(span_mask)
    if save_parquet and out_p.exists():
        print(f"  [Skip cached] {cell_name}", flush=True)
        return pl.read_parquet(out_p)["prediction"].to_numpy().astype(np.float32), {"cell": cell_name, "cached": True}

    t0 = time.perf_counter()
    folds = build_refit_schedule(cal, span_start, span_end, step="weekly")
    pos_map = np.full(len(meta), -1, dtype=np.int32)
    pos_map[span_idx] = np.arange(len(span_idx), dtype=np.int32)
    preds_out = np.full(len(span_idx), np.nan, dtype=np.float32)

    rng = np.random.default_rng(SEED + 777)
    prev_booster: lgb.Booster | None = None
    prev_tk: dt.date | None = None

    for fi, f in enumerate(folds):
        pr_idx = select_pred_indices(row_dates, elig, f.t_k, f.t_next)
        X_pr = np.asarray(X_mat[pr_idx], dtype=np.float32)

        if prev_booster is None:
            tr_idx, tr_w = select_train_indices(row_dates, led_h5, elig, y_ok, f.t_k, "expanding", fc_start=FC_START_DEFAULT)
            X_tr = np.asarray(X_mat[tr_idx], dtype=np.float32)
            y_tr = y_rank5[tr_idx]
            mcs = max(200, int(round(float(best_params["min_child_frac"]) * len(tr_idx))))
            model = LGBMRegressor(
                n_estimators=int(n_init),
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
            prev_booster = model.booster_
            del X_tr, model
        else:
            # Newest label-complete rows since prev_tk + 4:1 replay from replay_window
            tr_all, _ = select_train_indices(row_dates, led_h5, elig, y_ok, f.t_k, replay_window, fc_start=FC_START_DEFAULT)
            prev_tk_64 = np.datetime64(prev_tk, "D")
            is_new = led_h5[tr_all] >= prev_tk_64
            new_idx = tr_all[is_new]
            old_idx = tr_all[~is_new]
            if len(new_idx) > 0:
                n_rep = min(len(old_idx), 4 * len(new_idx))
                rep_idx = rng.choice(old_idx, size=n_rep, replace=False) if n_rep > 0 else np.empty(0, dtype=np.int64)
                use_idx = np.sort(np.concatenate([new_idx, rep_idx]))
                X_tr = np.asarray(X_mat[use_idx], dtype=np.float32)
                y_tr = y_rank5[use_idx]
                mcs = max(200, int(round(float(best_params["min_child_frac"]) * len(use_idx))))
                model = LGBMRegressor(
                    n_estimators=int(k_add),
                    num_leaves=int(best_params["num_leaves"]),
                    min_child_samples=mcs,
                    learning_rate=0.02,  # gentle continual update lr
                    colsample_bytree=float(best_params["colsample_bytree"]),
                    reg_lambda=float(best_params["reg_lambda"]),
                    n_jobs=LGBM_N_JOBS,
                    random_state=SEED + fi,
                    deterministic=True,
                    force_col_wise=True,
                    verbosity=-1,
                )
                model.fit(X_tr, y_tr, init_model=prev_booster)
                prev_booster = model.booster_
                del X_tr, model

        preds_out[pos_map[pr_idx]] = prev_booster.predict(X_pr).astype(np.float32)
        prev_tk = f.t_k
        del X_pr
        if (fi + 1) % 30 == 0 or (fi + 1) == len(folds):
            gc.collect()
            print(f"    [{cell_name}] week {fi+1:3d}/{len(folds)} (trees={prev_booster.num_trees()}, elapsed={time.perf_counter()-t0:.1f}s)", flush=True)

    if save_parquet:
        df_out = pl.DataFrame({
            "symbol": meta["symbol"][span_idx],
            "date": meta["date"][span_idx],
            "day_id": meta["day_id"][span_idx],
            "prediction": preds_out,
        })
        assert_max_date_le_2024(df_out, f"nnopt_{cell_name}")
        df_out.write_parquet(out_p, compression="zstd")

    info = {"cell": cell_name, "k_add": k_add, "replay_window": replay_window, "n_refits": len(folds), "final_trees": prev_booster.num_trees() if prev_booster else 0, "elapsed_sec": round(time.perf_counter() - t0, 2)}
    log_attempt("l7_nnopt_l_rungs", info, idea_id="I046", fits=len(folds), max_date_read=span_end)
    return preds_out, info


def _run_l4_pre(
    cell_name: str,
    ft_window: str,
    n_pre: int,
    n_ft: int,
    meta24: pl.DataFrame,
    x24: np.ndarray,
    meta19: pl.DataFrame,
    x19: np.ndarray,
    best_params: dict[str, Any],
    span_start: dt.date,
    span_end: dt.date,
    save_parquet: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """L4-pre: Pretrain `n_pre` trees on `2011..t_k` using daily-only 62 features (27 intraday masked NaN),
    then `init_model` boost `n_ft` trees on last `ft_window` with all 89 features."""
    out_p = PREDS_DIR / f"{cell_name}.parquet"
    rd24 = meta24["date"].to_numpy().astype("datetime64[D]")
    led24 = meta24["label_end_h5"].to_numpy().astype("datetime64[D]")
    el24 = meta24["eligible"].to_numpy().astype(bool)
    y24 = meta24["y_rank5"].to_numpy().astype(np.float32)
    yok24 = np.isfinite(y24)
    cal24 = np.unique(rd24)

    span_mask = (rd24 >= np.datetime64(span_start, "D")) & (rd24 <= np.datetime64(span_end, "D")) & el24
    span_idx = np.flatnonzero(span_mask)
    if save_parquet and out_p.exists():
        print(f"  [Skip cached] {cell_name}", flush=True)
        return pl.read_parquet(out_p)["prediction"].to_numpy().astype(np.float32), {"cell": cell_name, "cached": True}

    t0 = time.perf_counter()
    # Pre-select valid 2011–2019 daily-only rows once (label_end strictly <= 2019-12-31 << 2021-07!)
    y19 = meta19["y_rank5"].to_numpy().astype(np.float32)
    ok19 = meta19["eligible"].to_numpy().astype(bool) & np.isfinite(y19) & (meta19["date"].to_numpy() >= np.datetime64("2012-01-01"))
    idx19 = np.flatnonzero(ok19)
    # 2011–2019 already has the 27 intraday columns set to NaN!
    X19_mem = np.asarray(x19[idx19], dtype=np.float32)
    y19_mem = y19[idx19]
    print(f"  [{cell_name}] Loaded 2012–2019 pretrain pool: {len(idx19):,} rows (RSS={tree_rss_gib():.2f}GiB)", flush=True)

    folds = build_refit_schedule(cal24, span_start, span_end, step="monthly")
    pos_map = np.full(len(meta24), -1, dtype=np.int32)
    pos_map[span_idx] = np.arange(len(span_idx), dtype=np.int32)
    preds_out = np.full(len(span_idx), np.nan, dtype=np.float32)

    # Pretrain phase 1 once per calendar year (2012..year-1) + include 2020..t_k daily-only?
    # Better & exact: at every refit t_k (or quarterly pretrain refresh to stay fast while strictly <= t_k!),
    # actually: fitting 80 trees on ~6M-9M rows takes ~35s; doing it quarterly (every 3 months, strictly < t_k)
    # = 12 pretrain fits (~7 min) while fine-tuning `init_model` monthly (36 fits on last W, ~3 min)!
    # Strictly causal: pretrain uses ONLY `2012..t_k_pre` where `label_end_date < t_k`!
    pre_booster: lgb.Booster | None = None
    for fi, f in enumerate(folds):
        if pre_booster is None or (fi % 3 == 0):
            # Gather 2020..t_k rows (masking 27 intraday columns to NaN for strict daily-only pretrain)
            tr_exp, _ = select_train_indices(rd24, led24, el24, yok24, f.t_k, "expanding", fc_start=FC_START_DEFAULT)
            X20_daily = np.asarray(x24[tr_exp], dtype=np.float32)
            X20_daily[:, INTRADAY_COL_INDICES] = np.nan
            X_pre = np.vstack([X19_mem, X20_daily])
            y_pre = np.concatenate([y19_mem, y24[tr_exp]])
            del X20_daily

            mcs_pre = max(200, int(round(float(best_params["min_child_frac"]) * len(y_pre))))
            m_pre = LGBMRegressor(
                n_estimators=int(n_pre),
                num_leaves=int(best_params["num_leaves"]),
                min_child_samples=mcs_pre,
                learning_rate=0.05,
                colsample_bytree=float(best_params["colsample_bytree"]),
                reg_lambda=float(best_params["reg_lambda"]),
                n_jobs=LGBM_N_JOBS,
                random_state=SEED,
                deterministic=True,
                force_col_wise=True,
                verbosity=-1,
            )
            m_pre.fit(X_pre, y_pre)
            pre_booster = m_pre.booster_
            del X_pre, y_pre, m_pre
            gc.collect()

        # Phase 2: init_model boosting on last `ft_window` with ALL 89 features!
        tr_ft, tr_w = select_train_indices(rd24, led24, el24, yok24, f.t_k, ft_window, fc_start=FC_START_DEFAULT)
        pr_idx = select_pred_indices(rd24, el24, f.t_k, f.t_next)
        X_ft = np.asarray(x24[tr_ft], dtype=np.float32)
        y_ft = y24[tr_ft]
        X_pr = np.asarray(x24[pr_idx], dtype=np.float32)
        mcs_ft = max(200, int(round(float(best_params["min_child_frac"]) * len(tr_ft))))

        m_ft = LGBMRegressor(
            n_estimators=int(n_ft),
            num_leaves=int(best_params["num_leaves"]),
            min_child_samples=mcs_ft,
            learning_rate=0.05,
            colsample_bytree=float(best_params["colsample_bytree"]),
            reg_lambda=float(best_params["reg_lambda"]),
            n_jobs=LGBM_N_JOBS,
            random_state=SEED + 31,
            deterministic=True,
            force_col_wise=True,
            verbosity=-1,
        )
        m_ft.fit(X_ft, y_ft, sample_weight=tr_w, init_model=pre_booster)
        preds_out[pos_map[pr_idx]] = m_ft.predict(X_pr).astype(np.float32)
        del X_ft, X_pr, m_ft
        if (fi + 1) % 6 == 0 or (fi + 1) == len(folds):
            gc.collect()
            print(f"    [{cell_name}] refit {fi+1:2d}/{len(folds)} (elapsed={time.perf_counter()-t0:.1f}s, RSS={tree_rss_gib():.2f}GiB)", flush=True)

    del X19_mem, y19_mem, pre_booster
    gc.collect()

    if save_parquet:
        df_out = pl.DataFrame({
            "symbol": meta24["symbol"][span_idx],
            "date": meta24["date"][span_idx],
            "day_id": meta24["day_id"][span_idx],
            "prediction": preds_out,
        })
        assert_max_date_le_2024(df_out, f"nnopt_{cell_name}")
        df_out.write_parquet(out_p, compression="zstd")

    info = {"cell": cell_name, "ft_window": ft_window, "n_pre": n_pre, "n_ft": n_ft, "n_refits": len(folds), "elapsed_sec": round(time.perf_counter() - t0, 2)}
    log_attempt("l7_nnopt_l_rungs", info, idea_id="I046", fits=len(folds), max_date_read=span_end)
    return preds_out, info


def run_all_l_rungs() -> dict[str, Any]:
    t0 = time.perf_counter()
    PREDS_DIR.mkdir(parents=True, exist_ok=True)
    sel = json.loads(L1_SEL_JSON.read_text(encoding="utf-8"))
    best_params = sel["best_params"]
    n_est_exp = int(sel["frozen_n_estimators"]["expanding"])
    n_est_3m = int(sel["frozen_n_estimators"]["3m"])

    ds24 = build_or_load_2020_2024_cache()
    meta24 = ds24["meta"]
    x24 = ds24["x_raw"]
    rd24 = meta24["date"].to_numpy().astype("datetime64[D]")
    led24 = meta24["label_end_h5"].to_numpy().astype("datetime64[D]")
    el24 = meta24["eligible"].to_numpy().astype(bool)
    did24 = meta24["day_id"].to_numpy().astype(np.int32)
    y_rank5 = meta24["y_rank5"].to_numpy().astype(np.float32)
    y_raw5 = meta24["hold_resid5"].to_numpy().astype(np.float64)
    yok24 = np.isfinite(y_rank5) & np.isfinite(y_raw5)
    cal24 = np.unique(rd24)

    sel_mask = (rd24 >= np.datetime64(SEL_START, "D")) & (rd24 <= np.datetime64(SEL_END, "D")) & el24
    sel_idx = np.flatnonzero(sel_mask)

    def _sel_ic(p_arr: np.ndarray) -> float:
        ok = np.isfinite(p_arr) & np.isfinite(y_raw5[sel_idx])
        return float(daily_ic(did24[sel_idx][ok], p_arr[ok], y_raw5[sel_idx][ok])["ic"].mean())

    # 1. Selection-span check for L2, L3-warm (k_add in {5, 15}), and L4-pre (ft_window in {6m, 12m, expanding})
    print("[L-Rungs] 1/4 Selection-span check (2021-07..2021-12) for L2, L3-warm, L4-pre...", flush=True)
    p_l2_sel, _ = _run_l2_bag("L2_sel", "expanding", meta24, x24, rd24, led24, el24, yok24, y_rank5, cal24, best_params, n_est_exp, SEL_START, SEL_END, save_parquet=False)
    ic_l2_sel = _sel_ic(p_l2_sel)
    print(f"  [Sel L2 expanding (5-seed)] IC_all={ic_l2_sel:.5f}", flush=True)

    l3_sel_scores = {}
    for k_add in (5, 15):
        p_s, _ = _run_l3_warm_continual(f"L3_sel_k{k_add}", meta24, x24, rd24, led24, el24, yok24, y_rank5, cal24, best_params, n_est_exp, k_add, "expanding", SEL_START, SEL_END, save_parquet=False)
        l3_sel_scores[k_add] = _sel_ic(p_s)
        print(f"  [Sel L3-warm k={k_add}] IC_all={l3_sel_scores[k_add]:.5f}", flush=True)
    best_k_l3 = max(l3_sel_scores, key=lambda k: l3_sel_scores[k])

    # Build/load 2011–2019 daily-only cache for L4-pre (and later N4!)
    ds19 = build_or_load_2011_2019_pretrain_cache()
    meta19, x19 = ds19["meta"], ds19["x_raw"]

    l4_sel_scores = {}
    for ft_w in ("6m", "12m", "expanding"):
        p_s, _ = _run_l4_pre(f"L4_sel_{ft_w}", ft_w, 80, 80, meta24, x24, meta19, x19, best_params, SEL_START, SEL_END, save_parquet=False)
        l4_sel_scores[ft_w] = _sel_ic(p_s)
        print(f"  [Sel L4-pre ft_w={ft_w:9s}] IC_all={l4_sel_scores[ft_w]:.5f}", flush=True)
    best_w_l4 = max(l4_sel_scores, key=lambda w: l4_sel_scores[w])

    # Determine overall best L rung STRICTLY on selection span (for P1/P2!)
    sel_l_ladder = {
        "L1_expanding_M": float(sel["best_l1_ic_on_selection"]),
        "L2_expanding_M": ic_l2_sel,
        "L3_warm_W": l3_sel_scores[best_k_l3],
        f"L4_pre_{best_w_l4}_M": l4_sel_scores[best_w_l4],
    }
    best_l_rung = max(sel_l_ladder, key=lambda k: sel_l_ladder[k])
    print(f"\n[L-Rungs Selection Winner] {best_l_rung} (sel ICs: { {k: round(v, 5) for k, v in sel_l_ladder.items()} })", flush=True)

    # 2. Run test-span (2022–2024) L2, L3-warm, and L4-pre
    print("\n[L-Rungs] 2/4 Running L2 (5-seed bag) on expanding (M) and 3m (M)...", flush=True)
    _, info_l2_exp = _run_l2_bag("L2_expanding_M", "expanding", meta24, x24, rd24, led24, el24, yok24, y_rank5, cal24, best_params, n_est_exp, TEST_START, TEST_END, save_parquet=True)
    _, info_l2_3m = _run_l2_bag("L2_3m_M", "3m", meta24, x24, rd24, led24, el24, yok24, y_rank5, cal24, best_params, n_est_3m, TEST_START, TEST_END, save_parquet=True)

    print(f"\n[L-Rungs] 3/4 Running L3-warm (weekly continual, frozen k={best_k_l3})...", flush=True)
    _, info_l3 = _run_l3_warm_continual("L3_warm_W", meta24, x24, rd24, led24, el24, yok24, y_rank5, cal24, best_params, n_est_exp, best_k_l3, "expanding", TEST_START, TEST_END, save_parquet=True)

    print(f"\n[L-Rungs] 4/4 Running L4-pre (2012..t_k daily-only pretrain + init_model on {best_w_l4})...", flush=True)
    _, info_l4 = _run_l4_pre(f"L4_pre_{best_w_l4}_M", best_w_l4, 80, 80, meta24, x24, meta19, x19, best_params, TEST_START, TEST_END, save_parquet=True)
    # Also run L4-pre on expanding if best_w_l4 != expanding so we always have expanding comparison
    info_l4_exp = None
    if best_w_l4 != "expanding":
        _, info_l4_exp = _run_l4_pre("L4_pre_expanding_M", "expanding", 80, 80, meta24, x24, meta19, x19, best_params, TEST_START, TEST_END, save_parquet=True)

    out = {
        "selection_l_ladder_ic": sel_l_ladder,
        "best_l_rung_on_selection": best_l_rung,
        "l3_warm_selection": {"scores": l3_sel_scores, "frozen_k_add": best_k_l3},
        "l4_pre_selection": {"scores": l4_sel_scores, "frozen_ft_window": best_w_l4},
        "test_runs": {"L2_expanding_M": info_l2_exp, "L2_3m_M": info_l2_3m, "L3_warm_W": info_l3, "L4_pre": info_l4, "L4_pre_expanding": info_l4_exp},
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    L_RUNGS_JSON.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print(f"[L-Rungs DONE] Saved {L_RUNGS_JSON} in {out['elapsed_sec']/60.0:.1f} min.", flush=True)
    return out


if __name__ == "__main__":
    run_all_l_rungs()
