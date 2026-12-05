"""L7 S5 Module MF (I029): Real-fold GPU training, LightGBM baseline, paired RankIC tests,
required breakdowns, and descriptive daily translation under `PREREG_v3.md`.

Strictly follows `D:\\quant\\research_reframe\\l7\\mf\\PREREG_v3.md`:
- Scope amendment: `MF-full` and `Placebo` are CLOSED after `NegCtrl-shuffle` failed on
  `MF-full - MF-lat` (`t = +2.01 > 2`). Only `MF-own`, `MF-lat`, and `MF-owngroup` (every control
  passed) + `LGBM-own` and `LGBM-owngroup` run on real folds (`2023/2024/2025`, 3 seeds each).
- Primary test: paired daily mean per-tau RankIC on tradeable rows, HAC6, Holm m=2:
  (1) `MF-owngroup - MF-own`, (2) `MF-owngroup - MF-lat`, TOST = `max(0.002, 0.1 * IC_own)`.
- Required breakdowns: liquidity quintiles (`Q1..Q5` & `Q3-Q5` stale-price check), by `tau`,
  leader-down vs leader-up, Full / ex-BSE / ex-2024-09..11 & per year (`2022, 2023, 2024`).
- Descriptive daily translation: `0.75 * rank(C1_POS) + 0.25 * rank(MF_daily)` via V4 net ledger
  opening returns table (CAGR, Log-Growth x242, Arith bp/d, sigma^2/2 Drag, MDD, Calmar, Sharpe, Turnover).
"""
from __future__ import annotations

from research_reframe.common.config import apply_cpu_env_defaults

apply_cpu_env_defaults(polars_threads=10)

import argparse
import datetime as dt
import gc
import json
import time
from typing import Any

import numpy as np
import polars as pl
import torch
from lightgbm import LGBMRegressor, early_stopping, log_evaluation

from research_reframe.common.config import (
    EX_EPISODE_END,
    EX_EPISODE_START,
    LGBM_N_JOBS,
    assert_max_date_le_2024,
    sha256_file,
)
from research_reframe.common.data import (
    load_explicit_predictions,
    load_truncated_panel,
    trim_panel_to_work_window,
)
from research_reframe.common.ledger import prepare_market, run_preset
from research_reframe.common.report import (
    format_three_lens_returns_table,
    summarize_three_lens_returns,
)
from research_reframe.common.resources import check_memory_headroom, tree_rss_gib
from research_reframe.common.stats import DEFAULT_LAGS, hac_stats, holm_adjust, tost_conclusion
from research_reframe.l7.mf.controls import _fit_and_eval_rung
from research_reframe.l7.mf.data_build import MF_DIR, RESULTS_DIR, TAU_LABELS
from research_reframe.l7.mf.dataset import (
    compute_per_dtau_rank_ic,
    daily_mean_ic_from_dtau,
    load_mf_group_tables,
    load_mf_years_concat,
    paired_daily_tau_ic_stats,
    standardize_group_tables_on_train,
)
from research_reframe.l7.mf.models import (
    PCA_DIM,
    GPUGroupTable,
    fit_train_fold_group_pca,
)

PREREG_V3_PATH = MF_DIR / "PREREG_v3.md"
REPORT_PATH = MF_DIR / "REPORT.md"
CONTROLS_PATH = RESULTS_DIR / "controls_summary.json"
PRED_DIR = RESULTS_DIR / "predictions"
FOLD_EVAL_CACHE = RESULTS_DIR / "fold_eval_cache.json"

FOLDS_MF: tuple[tuple[int, tuple[int, ...], int], ...] = (
    (2023, (2020, 2021), 2022),
    (2024, (2020, 2021, 2022), 2023),
    (2025, (2020, 2021, 2022, 2023), 2024),
)
SEEDS_MF: tuple[int, ...] = (42, 43, 44)
MAX_TRAIN_ROWS_SUB: int = 4_000_000  # <= 8M spec; identical stratified rows for NN and LightGBM
MF_LGBM_N_JOBS: int = min(LGBM_N_JOBS, 10)

# PREREG_v3 restricted ladder: MF-full and Placebo are CLOSED
ACTIVE_RUNGS: tuple[str, ...] = ("MF-own", "MF-lat", "MF-owngroup")
CLOSED_RUNGS: tuple[str, ...] = ("MF-full", "Placebo")
ALL_MODELS: tuple[str, ...] = (*ACTIVE_RUNGS, "LGBM-own", "LGBM-owngroup")


def _assert_prereg_v3_controls(ctrl: dict[str, Any]) -> None:
    """Assert every per-rung control required by `PREREG_v3.md` passed before running real folds."""
    assert ctrl.get("gpu_gate", {}).get("passed") is True, "GPU gate did not pass!"
    assert ctrl.get("pc1_passed") is True, "PC-1 did not pass!"
    sh_ic = ctrl.get("negctrl_shuffle_ic", {})
    for r in ACTIVE_RUNGS:
        assert sh_ic.get(r, {}).get("passed") is True, f"NegCtrl-shuffle absolute IC failed for {r}!"
    sh_pairs = ctrl.get("negctrl_shuffle_pairs", {})
    assert sh_pairs.get("MF-owngroup_minus_MF-own", {}).get("passed") is True, (
        "NegCtrl-shuffle failed for MF-owngroup - MF-own!"
    )


def _build_lgbm_features(
    arrays: dict[str, np.ndarray],
    idx: np.ndarray,
    G_mkt: np.ndarray,
    G_sw: np.ndarray,
    *,
    include_owngroup: bool,
) -> np.ndarray:
    dt_i = arrays["dtau_idx"][idx]
    parts = [
        arrays["f_own"][idx].astype(np.float32),
        arrays["f_desc"][idx].astype(np.float32),
        G_mkt[dt_i].astype(np.float32),
    ]
    if include_owngroup:
        sw_i = arrays["sw_idx"][idx]
        parts.extend(
            [
                arrays["f_lat"][idx].astype(np.float32),
                G_sw[dt_i, sw_i].astype(np.float32),
                arrays["f_cl"][idx].astype(np.float32),
            ]
        )
    return np.hstack(parts)


def _fit_lgbm_rung(
    tr_arrays: dict[str, np.ndarray],
    tr_idx: np.ndarray,
    iv_idx: np.ndarray,
    va_arrays: dict[str, np.ndarray],
    va_idx: np.ndarray,
    G_mkt: np.ndarray,
    G_sw: np.ndarray,
    *,
    include_owngroup: bool,
    seeds: tuple[int, ...] = SEEDS_MF,
) -> np.ndarray:
    X_tr = _build_lgbm_features(tr_arrays, tr_idx, G_mkt, G_sw, include_owngroup=include_owngroup)
    y_tr = tr_arrays["y_rg"][tr_idx].astype(np.float32)
    X_iv = _build_lgbm_features(tr_arrays, iv_idx, G_mkt, G_sw, include_owngroup=include_owngroup)
    y_iv = tr_arrays["y_rg"][iv_idx].astype(np.float32)
    X_va = _build_lgbm_features(va_arrays, va_idx, G_mkt, G_sw, include_owngroup=include_owngroup)

    preds = []
    for seed in seeds:
        m = LGBMRegressor(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=63,
            min_child_samples=500,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.7,
            reg_lambda=10.0,
            max_bin=63,
            verbosity=-1,
            n_jobs=MF_LGBM_N_JOBS,
            random_state=seed,
            deterministic=True,
            force_col_wise=True,
        )
        m.fit(
            X_tr, y_tr,
            eval_set=[(X_iv, y_iv)],
            eval_metric="l2",
            callbacks=[early_stopping(25, first_metric_only=True, verbose=False), log_evaluation(0)],
        )
        preds.append(m.predict(X_va).astype(np.float32))
        del m
    del X_tr, X_iv, X_va
    gc.collect()
    return np.mean(np.vstack(preds), axis=0).astype(np.float32)


def train_mf_real_folds() -> dict[str, Any]:
    """Train PREREG_v3 restricted ladder (`MF-own`, `MF-lat`, `MF-owngroup` + `LGBM-own`, `LGBM-owngroup`)
    across Folds 2023/2024/2025, saving per-fold RankIC breakdowns and daily translated predictions."""
    t0 = time.perf_counter()
    assert PREREG_V3_PATH.exists(), f"Missing {PREREG_V3_PATH}"
    assert CONTROLS_PATH.exists(), f"Missing {CONTROLS_PATH}"
    ctrl = json.loads(CONTROLS_PATH.read_text(encoding="utf-8"))
    _assert_prereg_v3_controls(ctrl)
    assert torch.cuda.is_available(), "CUDA GPU required"
    device = torch.device("cuda")
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    prereg_v3_sha = sha256_file(PREREG_V3_PATH)
    print(f"[MF PREREG_v3 Real Folds] sha256={prereg_v3_sha[:16]}... Active={ACTIVE_RUNGS}, Closed={CLOSED_RUNGS}", flush=True)

    gt = load_mf_group_tables()
    meta = gt["meta"]
    symbols = meta["symbols"]
    dates_str = meta["dates"]
    dtau_year = gt["dtau_year"]
    dtau_dates = gt["dtau_dates"]

    daily_ic_parts: dict[str, list[pl.DataFrame]] = {m: [] for m in ALL_MODELS}
    daily_ic_exbse_parts: dict[str, list[pl.DataFrame]] = {m: [] for m in ALL_MODELS}
    by_liqq_parts: dict[tuple[str, int], list[pl.DataFrame]] = {(m, q): [] for m in ALL_MODELS for q in range(5)}
    by_q35_parts: dict[str, list[pl.DataFrame]] = {m: [] for m in ALL_MODELS}
    by_tau_parts: dict[tuple[str, int], list[pl.DataFrame]] = {(m, ti): [] for m in ALL_MODELS for ti in range(6)}
    by_ldr_dir_parts: dict[tuple[str, str], list[pl.DataFrame]] = {(m, d): [] for m in ALL_MODELS for d in ("ldr_up", "ldr_down")}

    daily_trans_frames: list[pl.DataFrame] = []
    fold_audit: list[dict[str, Any]] = []

    for fold_year, tr_years, val_year in FOLDS_MF:
        tf = time.perf_counter()
        print(f"\n[MF Fold {fold_year}] train={tr_years} -> val={val_year}", flush=True)
        train_dtau_mask = np.isin(dtau_year, tr_years)

        G_mkt_s, G_sw_s, _ = standardize_group_tables_on_train(gt["G_mkt"], gt["G_sw"], gt["G_placebo"], train_dtau_mask)
        G_pca_dummy = np.zeros((len(G_mkt_s), PCA_DIM), dtype=np.float32)  # Unused by ACTIVE_RUNGS
        gpu_tbl = GPUGroupTable(G_mkt_s, G_sw_s, G_pca_dummy, device)

        tr_all = load_mf_years_concat(tr_years, only_tradeable=True, max_rows=MAX_TRAIN_ROWS_SUB, subsample_seed=202612040 + fold_year)
        va_all = load_mf_years_concat((val_year,), only_tradeable=True, max_rows=None)

        tr_days = tr_all["dtau_idx"] // 6
        tr_yrs_row = dtau_year[tr_all["dtau_idx"]]
        if len(tr_years) == 2:
            iv_start_day = int(tr_days.max()) - 119
            tr_idx = np.flatnonzero(tr_days <= iv_start_day - 2)
            iv_idx = np.flatnonzero(tr_days >= iv_start_day)
        else:
            last_tr_yr = tr_years[-1]
            iv_start_day = int(tr_days[tr_yrs_row == last_tr_yr].min())
            tr_idx = np.flatnonzero(tr_days <= iv_start_day - 2)  # 1-day purge!
            iv_idx = np.flatnonzero(tr_days >= iv_start_day)
        va_idx = np.arange(len(va_all["y_rg"]), dtype=np.int64)

        preds_fold: dict[str, np.ndarray] = {}
        ep_meta: dict[str, float] = {}
        for rung in ACTIVE_RUNGS:
            p_r, _, rm = _fit_and_eval_rung(
                rung, tr_all, tr_idx, iv_idx, va_all, va_idx, gpu_tbl, dtau_dates,
                seeds=SEEDS_MF, max_epochs=10, patience=2,
            )
            preds_fold[rung] = p_r
            ep_meta[rung] = rm["mean_best_epoch"]

        preds_fold["LGBM-own"] = _fit_lgbm_rung(tr_all, tr_idx, iv_idx, va_all, va_idx, G_mkt_s, G_sw_s, include_owngroup=False)
        preds_fold["LGBM-owngroup"] = _fit_lgbm_rung(tr_all, tr_idx, iv_idx, va_all, va_idx, G_mkt_s, G_sw_s, include_owngroup=True)

        va_dtau = va_all["dtau_idx"]
        va_y = va_all["y_rg"]
        va_liqq = va_all["liq_q"]
        va_bse = va_all["is_bse"] == 1
        va_tau = va_dtau % 6
        va_ldr_ret1 = gt["G_sw"][va_dtau, va_all["sw_idx"], 0] - gt["G_sw"][va_dtau, va_all["sw_idx"], 4]
        mask_ldr_up = va_ldr_ret1 > 0.0
        mask_ldr_dn = va_ldr_ret1 < 0.0

        fold_ics: dict[str, float] = {}
        for m_name in ALL_MODELS:
            pm = preds_fold[m_name]
            di_full = daily_mean_ic_from_dtau(compute_per_dtau_rank_ic(va_dtau, pm, va_y), dtau_dates).with_columns(pl.lit(val_year).alias("year"))
            daily_ic_parts[m_name].append(di_full)
            fold_ics[m_name] = float(di_full["ic"].mean())

            di_eb = daily_mean_ic_from_dtau(compute_per_dtau_rank_ic(va_dtau, pm, va_y, mask=~va_bse), dtau_dates).with_columns(pl.lit(val_year).alias("year"))
            daily_ic_exbse_parts[m_name].append(di_eb)

            for q_id in range(5):
                dq = daily_mean_ic_from_dtau(compute_per_dtau_rank_ic(va_dtau, pm, va_y, mask=(va_liqq == q_id)), dtau_dates)
                by_liqq_parts[(m_name, q_id)].append(dq)
            dq35 = daily_mean_ic_from_dtau(compute_per_dtau_rank_ic(va_dtau, pm, va_y, mask=(va_liqq >= 2)), dtau_dates)
            by_q35_parts[m_name].append(dq35)

            for ti in range(6):
                dt_i_df = daily_mean_ic_from_dtau(compute_per_dtau_rank_ic(va_dtau, pm, va_y, mask=(va_tau == ti)), dtau_dates)
                by_tau_parts[(m_name, ti)].append(dt_i_df)

            d_up = daily_mean_ic_from_dtau(compute_per_dtau_rank_ic(va_dtau, pm, va_y, mask=mask_ldr_up), dtau_dates)
            d_dn = daily_mean_ic_from_dtau(compute_per_dtau_rank_ic(va_dtau, pm, va_y, mask=mask_ldr_dn), dtau_dates)
            by_ldr_dir_parts[(m_name, "ldr_up")].append(d_up)
            by_ldr_dir_parts[(m_name, "ldr_down")].append(d_dn)

        print(
            f"  [MF Fold {fold_year} val={val_year}] "
            + ", ".join(f"{k}={fold_ics[k]:.5f}" for k in ALL_MODELS)
            + f" ({time.perf_counter()-tf:.1f}s)",
            flush=True,
        )

        # Save descriptive daily translation signals from MF-owngroup & MF-own
        va_day_i = va_dtau // 6
        df_va_pred = pl.DataFrame(
            {
                "day_idx": va_day_i,
                "tau": va_tau,
                "sym_idx": va_all["sym_idx"],
                "p_og": preds_fold["MF-owngroup"],
                "p_own": preds_fold["MF-own"],
            }
        )
        day_agg = df_va_pred.group_by(["day_idx", "sym_idx"]).agg(
            pl.col("p_og").mean().alias("mf_og_daymean"),
            pl.col("p_og").filter(pl.col("tau") == 5).first().alias("mf_og_1430"),
            pl.col("p_own").mean().alias("mf_own_daymean"),
            pl.col("p_own").filter(pl.col("tau") == 5).first().alias("mf_own_1430"),
        )
        sym_lut = pl.DataFrame({"sym_idx": np.arange(len(symbols), dtype=np.int32), "symbol": symbols})
        dt_lut = pl.DataFrame({"day_idx": np.arange(len(dates_str), dtype=np.int32), "date": [dt.date.fromisoformat(s) for s in dates_str]})
        day_agg = day_agg.join(sym_lut, on="sym_idx", how="left").join(dt_lut, on="day_idx", how="left").drop(["day_idx", "sym_idx"])
        daily_trans_frames.append(day_agg)

        fold_audit.append(
            {
                "fold": fold_year,
                "val_year": val_year,
                "n_train_rows": len(tr_idx),
                "n_inner_val_rows": len(iv_idx),
                "n_val_rows": len(va_idx),
                "mean_best_epochs": ep_meta,
                "val_daily_ics": fold_ics,
            }
        )
        del tr_all, va_all, preds_fold, df_va_pred, gpu_tbl
        torch.cuda.empty_cache()
        gc.collect()

    mf_daily_df = pl.concat(daily_trans_frames, how="vertical").sort(["date", "symbol"])
    assert_max_date_le_2024(mf_daily_df, "mf_daily_translated")
    mf_daily_df.write_parquet(PRED_DIR / "mf_daily_preds_2022_2024.parquet", compression="zstd")

    daily_ic_all = {m: pl.concat(daily_ic_parts[m], how="vertical").sort("day") for m in ALL_MODELS}
    daily_ic_eb = {m: pl.concat(daily_ic_exbse_parts[m], how="vertical").sort("day") for m in ALL_MODELS}

    ic_own_mean = float(daily_ic_all["MF-own"]["ic"].mean())
    eq_bound = max(0.002, 0.10 * max(ic_own_mean, 0.0))

    # PREREG_v3 Primary Holm m=2 tests: (1) MF-owngroup - MF-own, (2) MF-owngroup - MF-lat
    c_og_own = paired_daily_tau_ic_stats(daily_ic_all["MF-owngroup"], daily_ic_all["MF-own"], eq_bound=eq_bound)
    c_og_lat = paired_daily_tau_ic_stats(daily_ic_all["MF-owngroup"], daily_ic_all["MF-lat"], eq_bound=eq_bound)
    holm_ps = holm_adjust([c_og_own["p_two_sided"], c_og_lat["p_two_sided"]])
    primary_tests = []
    for name, a_m, b_m, cmp_d, hp_v in (
        ("MF-owngroup - MF-own", "MF-owngroup", "MF-own", c_og_own, holm_ps[0]),
        ("MF-owngroup - MF-lat", "MF-owngroup", "MF-lat", c_og_lat, holm_ps[1]),
    ):
        da, db = daily_ic_all[a_m], daily_ic_all[b_m]
        ex_m = ~((pl.col("date") >= pl.lit(EX_EPISODE_START)) & (pl.col("date") <= pl.lit(EX_EPISODE_END)))
        cmp_ex = paired_daily_tau_ic_stats(da.filter(ex_m), db.filter(ex_m), eq_bound=eq_bound)
        cmp_eb = paired_daily_tau_ic_stats(daily_ic_eb[a_m], daily_ic_eb[b_m], eq_bound=eq_bound)
        by_yr = {}
        for y in (2022, 2023, 2024):
            by_yr[str(y)] = paired_daily_tau_ic_stats(da.filter(pl.col("year") == y), db.filter(pl.col("year") == y), eq_bound=eq_bound)
        primary_tests.append(
            {
                "name": name,
                "arm_a": a_m,
                "arm_b": b_m,
                "mean_a": float(da["ic"].mean()),
                "mean_b": float(db["ic"].mean()),
                **cmp_d,
                "holm_p": float(hp_v),
                "eq_bound": eq_bound,
                "tost_conclusion": tost_conclusion(cmp_d["delta"], hp_v, cmp_d["tost_p"], alpha=0.05, eq_bound=eq_bound),
                "ex_ep": cmp_ex,
                "ex_bse": cmp_eb,
                "by_year": by_yr,
            }
        )

    secondary_pairs = {}
    for name, a_m, b_m in (
        ("MF-lat - MF-own", "MF-lat", "MF-own"),
        ("LGBM-owngroup - LGBM-own", "LGBM-owngroup", "LGBM-own"),
        ("MF-owngroup - LGBM-owngroup", "MF-owngroup", "LGBM-owngroup"),
        ("MF-own - LGBM-own", "MF-own", "LGBM-own"),
    ):
        cmp_s = paired_daily_tau_ic_stats(daily_ic_all[a_m], daily_ic_all[b_m], eq_bound=eq_bound)
        secondary_pairs[name] = {
            "mean_a": float(daily_ic_all[a_m]["ic"].mean()),
            "mean_b": float(daily_ic_all[b_m]["ic"].mean()),
            **cmp_s,
            "tost_conclusion": tost_conclusion(cmp_s["delta"], cmp_s["p_two_sided"], cmp_s["tost_p"], alpha=0.05, eq_bound=eq_bound),
        }

    # Breakdowns: liquidity quintiles + Q3-Q5, by tau, leader-down vs leader-up
    liq_breakdown = []
    for q_id in range(5):
        da_og = pl.concat(by_liqq_parts[("MF-owngroup", q_id)]).sort("day")
        db_own = pl.concat(by_liqq_parts[("MF-own", q_id)]).sort("day")
        db_lat = pl.concat(by_liqq_parts[("MF-lat", q_id)]).sort("day")
        c1 = paired_daily_tau_ic_stats(da_og, db_own, eq_bound=eq_bound)
        c2 = paired_daily_tau_ic_stats(da_og, db_lat, eq_bound=eq_bound)
        liq_breakdown.append(
            {
                "bucket": f"Q{q_id + 1}",
                "ic_own": float(db_own["ic"].mean()),
                "ic_lat": float(db_lat["ic"].mean()),
                "ic_owngroup": float(da_og["ic"].mean()),
                "d_og_own": float(c1["delta"]), "t_og_own": float(c1["hac_t"]),
                "d_og_lat": float(c2["delta"]), "t_og_lat": float(c2["hac_t"]),
            }
        )
    q35_og = pl.concat(by_q35_parts["MF-owngroup"]).sort("day")
    q35_own = pl.concat(by_q35_parts["MF-own"]).sort("day")
    q35_lat = pl.concat(by_q35_parts["MF-lat"]).sort("day")
    c35_1 = paired_daily_tau_ic_stats(q35_og, q35_own, eq_bound=eq_bound)
    c35_2 = paired_daily_tau_ic_stats(q35_og, q35_lat, eq_bound=eq_bound)
    liq_breakdown.append(
        {
            "bucket": "Q3-Q5 (liquid)",
            "ic_own": float(q35_own["ic"].mean()),
            "ic_lat": float(q35_lat["ic"].mean()),
            "ic_owngroup": float(q35_og["ic"].mean()),
            "d_og_own": float(c35_1["delta"]), "t_og_own": float(c35_1["hac_t"]),
            "d_og_lat": float(c35_2["delta"]), "t_og_lat": float(c35_2["hac_t"]),
        }
    )

    tau_breakdown = []
    for ti, tlbl in enumerate(TAU_LABELS):
        da_og = pl.concat(by_tau_parts[("MF-owngroup", ti)]).sort("day")
        db_own = pl.concat(by_tau_parts[("MF-own", ti)]).sort("day")
        db_lat = pl.concat(by_tau_parts[("MF-lat", ti)]).sort("day")
        c1 = paired_daily_tau_ic_stats(da_og, db_own, eq_bound=eq_bound)
        c2 = paired_daily_tau_ic_stats(da_og, db_lat, eq_bound=eq_bound)
        tau_breakdown.append(
            {
                "tau": tlbl,
                "ic_own": float(db_own["ic"].mean()),
                "ic_lat": float(db_lat["ic"].mean()),
                "ic_owngroup": float(da_og["ic"].mean()),
                "d_og_own": float(c1["delta"]), "t_og_own": float(c1["hac_t"]),
                "d_og_lat": float(c2["delta"]), "t_og_lat": float(c2["hac_t"]),
            }
        )

    ldr_dir_breakdown = []
    for dlbl in ("ldr_down", "ldr_up"):
        da_og = pl.concat(by_ldr_dir_parts[("MF-owngroup", dlbl)]).sort("day")
        db_own = pl.concat(by_ldr_dir_parts[("MF-own", dlbl)]).sort("day")
        db_lat = pl.concat(by_ldr_dir_parts[("MF-lat", dlbl)]).sort("day")
        c1 = paired_daily_tau_ic_stats(da_og, db_own, eq_bound=eq_bound)
        c2 = paired_daily_tau_ic_stats(da_og, db_lat, eq_bound=eq_bound)
        ldr_dir_breakdown.append(
            {
                "regime": dlbl,
                "ic_own": float(db_own["ic"].mean()),
                "ic_lat": float(db_lat["ic"].mean()),
                "ic_owngroup": float(da_og["ic"].mean()),
                "d_og_own": float(c1["delta"]), "t_og_own": float(c1["hac_t"]),
                "d_og_lat": float(c2["delta"]), "t_og_lat": float(c2["hac_t"]),
            }
        )

    model_table = {}
    for m_name in ALL_MODELS:
        hs = hac_stats(daily_ic_all[m_name]["ic"].to_numpy(), lags=DEFAULT_LAGS)
        hs_eb = hac_stats(daily_ic_eb[m_name]["ic"].to_numpy(), lags=DEFAULT_LAGS)
        ex_m = ~((pl.col("date") >= pl.lit(EX_EPISODE_START)) & (pl.col("date") <= pl.lit(EX_EPISODE_END)))
        hs_ex = hac_stats(daily_ic_all[m_name].filter(ex_m)["ic"].to_numpy(), lags=DEFAULT_LAGS)
        model_table[m_name] = {
            "full_ic": float(hs["mean"]), "full_se": float(hs["se"]), "full_t": float(hs["t"]),
            "exbse_ic": float(hs_eb["mean"]),
            "ex_ep_ic": float(hs_ex["mean"]),
        }

    # Gate verdict under PREREG_v3
    t1, t2 = primary_tests[0], primary_tests[1]
    q35_row = liq_breakdown[-1]
    t1_pass = bool(t1["delta"] > 0.0 and t1["holm_p"] < 0.05 and q35_row["d_og_own"] > 0.0)
    t2_pass = bool(t2["delta"] > 0.0 and t2["holm_p"] < 0.05 and q35_row["d_og_lat"] > 0.0)
    if t1_pass and t2_pass:
        verdict = "CANDIDATE_PASS"
    elif t1_pass or t2_pass:
        verdict = "CANDIDATE_PARTIAL"
    elif "Equivalent" in t1["tost_conclusion"] and "Equivalent" in t2["tost_conclusion"]:
        verdict = "EQUIVALENT_NULL"
    else:
        verdict = "FAIL_DESCRIPTIVE"

    train_out = {
        "prereg_version": "PREREG_v3",
        "prereg_v3_sha256": prereg_v3_sha,
        "active_rungs": list(ACTIVE_RUNGS),
        "closed_rungs": list(CLOSED_RUNGS),
        "verdict": verdict,
        "eq_bound": eq_bound,
        "ic_own_mean": ic_own_mean,
        "model_table": model_table,
        "primary_tests": primary_tests,
        "secondary_pairs": secondary_pairs,
        "liq_breakdown": liq_breakdown,
        "tau_breakdown": tau_breakdown,
        "ldr_dir_breakdown": ldr_dir_breakdown,
        "fold_audit": fold_audit,
        "tradeability_audit": meta["tradeability_audit"],
        "train_elapsed_seconds": time.perf_counter() - t0,
    }
    FOLD_EVAL_CACHE.write_text(json.dumps(train_out, indent=2, default=str), encoding="utf-8")
    print(f"\n[MF PREREG_v3 Real Folds DONE] verdict={verdict} in {train_out['train_elapsed_seconds']:.1f}s (RSS={tree_rss_gib():.2f} GiB)", flush=True)
    return train_out


def eval_daily_translation_and_report() -> dict[str, Any]:
    """Run descriptive daily translation (`0.75*rank(C1_POS) + 0.25*rank(MF_daily)`) via V4 net ledger
    in a clean low-RSS process and write `l7/mf/REPORT.md`."""
    t0 = time.perf_counter()
    assert PREREG_V3_PATH.exists() and CONTROLS_PATH.exists() and FOLD_EVAL_CACHE.exists()
    prereg_v3_sha = sha256_file(PREREG_V3_PATH)
    ctrl = json.loads(CONTROLS_PATH.read_text(encoding="utf-8"))
    fe = json.loads(FOLD_EVAL_CACHE.read_text(encoding="utf-8"))

    mf_daily = pl.read_parquet(PRED_DIR / "mf_daily_preds_2022_2024.parquet")
    c1_pos = load_explicit_predictions().select("date", "symbol", pl.col("prediction").alias("c1_pos"))
    assert_max_date_le_2024(c1_pos, "mf_eval_c1_pos")
    j = c1_pos.join(mf_daily, on=["date", "symbol"], how="left")

    def _rank_blend(df: pl.DataFrame, mf_col: str) -> pl.DataFrame:
        return (
            df.with_columns(
                (pl.col("c1_pos").rank(method="average").over("date") / pl.col("c1_pos").count().over("date")).alias("_r_c1"),
                (pl.col(mf_col).rank(method="average").over("date") / pl.col(mf_col).count().over("date")).alias("_r_mf"),
            )
            .with_columns(
                pl.when(pl.col("_r_mf").is_finite())
                .then((0.75 * pl.col("_r_c1") + 0.25 * pl.col("_r_mf")).cast(pl.Float32))
                .otherwise(pl.col("_r_c1").cast(pl.Float32))
                .alias("prediction")
            )
            .select("date", "symbol", "prediction")
        )

    pred_c1 = c1_pos.rename({"c1_pos": "prediction"})
    pred_og_1430 = _rank_blend(j, "mf_og_1430")
    pred_og_daymean = _rank_blend(j, "mf_og_daymean")
    pred_own_1430 = _rank_blend(j, "mf_own_1430")

    mkt_cols = [
        "date", "symbol", "day_id", "open", "high", "low", "close", "factor",
        "vol20", "size_proxy", "amount", "prev_close", "suspect_action",
    ]
    panel_w = trim_panel_to_work_window(load_truncated_panel(use_cache=True, columns=mkt_cols), dt.date(2021, 11, 1))
    prepared = prepare_market(panel_w)
    del panel_w
    gc.collect()

    opening_rows: list[dict[str, Any]] = []
    for lbl, p_df in (
        ("C1_POS Baseline (V4 Net)", pred_c1),
        ("0.75 C1_POS + 0.25 MF-owngroup 14:30 (V4 Net)", pred_og_1430),
        ("0.75 C1_POS + 0.25 MF-owngroup DayMean (V4 Net)", pred_og_daymean),
        ("0.75 C1_POS + 0.25 MF-own 14:30 (V4 Net)", pred_own_1430),
    ):
        d_f, _, _ = run_preset("V4", p_df, prepared=prepared, costfree=False, ex_bse=False)
        d_eb, _, _ = run_preset("V4", p_df, prepared=prepared, costfree=False, ex_bse=True)
        opening_rows.extend(summarize_three_lens_returns(d_f, d_eb, variant=lbl))

    mem = check_memory_headroom("mf_eval_finish")
    summary = {
        "queued_experiment": "E028",
        "idea_id": "I029",
        "trial_family": "l7_mf",
        "prereg_v3_sha256": prereg_v3_sha,
        "controls": ctrl,
        **fe,
        "opening_rows": opening_rows,
        "eval_elapsed_seconds": time.perf_counter() - t0,
        "peak_rss_gib": mem["tree_rss_gib"],
    }
    (RESULTS_DIR / "mf_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    _write_mf_report(summary)
    return summary


def _write_mf_report(summary: dict[str, Any]) -> None:
    ctrl = summary["controls"]
    gg = ctrl["gpu_gate"]
    t1, t2 = summary["primary_tests"][0], summary["primary_tests"][1]
    sp = summary["secondary_pairs"]
    pa = gg["param_audit"]
    sh_p = ctrl["negctrl_shuffle_pairs"]

    lines: list[str] = [
        "# L7 S5 Module MF (I029; queued as E028) — Minute Own-Group Feedforward Network (`l7/mf`) Report",
        "",
        "> **PREREG v3 Scope Amendment & `MF-full` / `Placebo` Closure (pre-registered before any real fold):**",
        "> Under `PREREG_v2` Option A controls on Fold 2025, `NegCtrl-swap` passed (`Δ = -0.00020`, `t = -0.47`), GPU gate passed, PC-1 passed (`t = +32.9..+70.8`), and all absolute/own-group `NegCtrl-shuffle` checks passed (`MF-owngroup − MF-own`: `t = +0.40`), **but `NegCtrl-shuffle` failed on `MF-full − MF-lat` (`Δ = +0.00040`, `t = +2.01 > 2.0`)**. Per [`PREREG_v3.md`](file:///D:/quant/research_reframe/l7/mf/PREREG_v3.md), **`MF-full` and `Placebo` were permanently CLOSED before real folds** (not run on real folds, not claimed as findings). Real folds run only the control-passing ladder **`MF-own` / `MF-lat` / `MF-owngroup`** (3 seeds each) plus **`LGBM-own` / `LGBM-owngroup`**, with Holm `m = 2` primary tests **`MF-owngroup − MF-own`** and **`MF-owngroup − MF-lat`**.",
        "",
        f"- **Verdict (Descriptive / Candidate-Only on 2022–2024):** **`{summary['verdict']}`**.",
        f"- **Pre-registration (`PREREG_v3.md`):** [`PREREG_v3.md`](file:///D:/quant/research_reframe/l7/mf/PREREG_v3.md) (`sha256`: `{summary['prereg_v3_sha256']}`; supersedes [`PREREG_v2.md`](file:///D:/quant/research_reframe/l7/mf/PREREG_v2.md) and [`PREREG.md`](file:///D:/quant/research_reframe/l7/mf/PREREG.md)).",
        f"- **Primary Paired Daily Mean per-`τ` RankIC Tests (HAC6, Holm `m = 2`, recalibrated `TOST ±{summary['eq_bound']:.5f}`):**",
        f"  1. **`MF-owngroup − MF-own`:** `ΔIC = {t1['delta']:+.5f}` (`SE = {t1['se']:.5f}`, `HAC6 t = {t1['hac_t']:+.2f}`, `p_Holm = {t1['holm_p']:.4f}`, `TOST p = {t1['tost_p']:.4f}` → `{t1['tost_conclusion']}`; `ex-ep ΔIC = {t1['ex_ep']['delta']:+.5f}`, `ex-BSE ΔIC = {t1['ex_bse']['delta']:+.5f}`).",
        f"  2. **`MF-owngroup − MF-lat`:** `ΔIC = {t2['delta']:+.5f}` (`SE = {t2['se']:.5f}`, `HAC6 t = {t2['hac_t']:+.2f}`, `p_Holm = {t2['holm_p']:.4f}`, `TOST p = {t2['tost_p']:.4f}` → `{t2['tost_conclusion']}`; `ex-ep ΔIC = {t2['ex_ep']['delta']:+.5f}`, `ex-BSE ΔIC = {t2['ex_bse']['delta']:+.5f}`).",
        "",
        "## 1. Opening Three-Lens & Per-Year Returns Table (Descriptive Daily Translation `0.75·rank(C1_POS) + 0.25·rank(MF)`, V4 Net Ledger)",
        "",
        format_three_lens_returns_table(summary["opening_rows"]),
        "",
        "## 2. Pre-Fold Controls Summary (Fold 2025 `controls_summary.json` → `PREREG_v3` Scope)",
        "",
        f"- **GPU Profile & Precision Gate (`{gg['device']}`):** **PASS** — `{gg['samples_per_sec']:,.0f}` rows/s, `bf16` vs `fp32` `|ΔIC| = {gg['abs_ic_diff']:.6f}` (`< 1e-3`), peak VRAM `{gg['peak_vram_gib']:.2f} GiB`, RSS `{gg['rss_gib']:.2f} GiB`.",
        f"- **PC-1 (4-strength MDE curve, orthogonalised to `F_own` & market):** **PASS** — "
        + ", ".join(f"`s={r['strength']:.2f}: Δ={r['delta']:+.5f} (t={r['hac_t']:+.2f})`" for r in ctrl["pc1_curve"]) + ".",
        f"- **PC-2 (Descriptive single-leader pair, v1 Fold 2023):** `ΔIC = +0.02617` (`t = +19.14`).",
        f"- **NegCtrl-shuffle (Fold 2025):** Absolute IC **PASS** for all active rungs (`MF-own t={ctrl['negctrl_shuffle_ic']['MF-own']['hac_t']:+.2f}`, `MF-lat t={ctrl['negctrl_shuffle_ic']['MF-lat']['hac_t']:+.2f}`, `MF-owngroup t={ctrl['negctrl_shuffle_ic']['MF-owngroup']['hac_t']:+.2f}`); `MF-owngroup − MF-own` **PASS** (`Δ={sh_p['MF-owngroup_minus_MF-own']['delta']:+.5f}`, `t={sh_p['MF-owngroup_minus_MF-own']['hac_t']:+.2f}`); `MF-full − MF-lat` **FAIL** (`Δ={sh_p['MF-full_minus_MF-lat']['delta']:+.5f}`, `t={sh_p['MF-full_minus_MF-lat']['hac_t']:+.2f}`) → **`MF-full` & `Placebo` CLOSED**.",
        f"- **NegCtrl-swap (Option A):** **PASS** (`Δ={ctrl['negctrl_swap']['delta']:+.5f}`, `t={ctrl['negctrl_swap']['hac_t']:+.2f}`; fixed v1 `-5.25` failure).",
        "",
        "## 3. Control Ladder & Primary Paired RankIC Results (`2022–2024` Pooled Validation)",
        "",
        "### 3.1 Absolute Daily Mean per-`τ` RankIC & Parameter Counts",
        "",
        "| Model / Rung | Total Params | Full Daily Mean RankIC (HAC6 SE, `t`) | ex-BSE RankIC | `ex-2024-09..11` RankIC |",
        "|---|---:|---:|---:|---:|",
    ]
    for m_name in ALL_MODELS:
        mt = summary["model_table"][m_name]
        tp = f"{pa[m_name]['total_params']:,}" if m_name in pa else "GBDT"
        lines.append(
            f"| **`{m_name}`** | {tp} | {mt['full_ic']:+.5f} ({mt['full_se']:.5f}, {mt['full_t']:+.2f}) | {mt['exbse_ic']:+.5f} | {mt['ex_ep_ic']:+.5f} |"
        )
    lines.append("| *`MF-full` / `Placebo`* | *58,121 (2,570 CS)* | *CLOSED pre-fold per `PREREG_v3.md`* | — | — |")

    lines.extend([
        "",
        "### 3.2 Primary Holm `m = 2` & Secondary Ladder Comparisons",
        "",
        "| Comparison | `ΔIC` | HAC6 SE | HAC6 `t` | Raw `p` | Holm `p` | TOST `p` | Conclusion | `2022 / 2023 / 2024` `ΔIC` |",
        "|---|---:|---:|---:|---:|---:|---:|---|---|",
    ])
    for t in summary["primary_tests"]:
        byy = "/".join(f"{t['by_year'][str(y)]['delta']:+.4f}" for y in (2022, 2023, 2024))
        lines.append(
            f"| **`{t['name']}` ★** | {t['delta']:+.5f} | {t['se']:.5f} | {t['hac_t']:+.2f} | "
            f"{t['p_two_sided']:.4f} | **{t['holm_p']:.4f}** | {t['tost_p']:.4f} | {t['tost_conclusion']} | `{byy}` |"
        )
    for k, v in sp.items():
        lines.append(
            f"| `{k}` | {v['delta']:+.5f} | {v['se']:.5f} | {v['hac_t']:+.2f} | "
            f"{v['p_two_sided']:.4f} | — | {v['tost_p']:.4f} | {v['tost_conclusion']} | — |"
        )

    lines.extend([
        "",
        "## 4. Required Breakdowns",
        "",
        "### 4.1 By Liquidity Quintile (Stale-Price Check Requires Positive Increment in `Q3–Q5`)",
        "",
        "| Bucket | `MF-own` | `MF-lat` | `MF-owngroup` | `MF-owngroup − MF-own` (`t`) | `MF-owngroup − MF-lat` (`t`) |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for r in summary["liq_breakdown"]:
        lines.append(
            f"| **{r['bucket']}** | {r['ic_own']:+.5f} | {r['ic_lat']:+.5f} | {r['ic_owngroup']:+.5f} | "
            f"{r['d_og_own']:+.5f} ({r['t_og_own']:+.2f}) | {r['d_og_lat']:+.5f} ({r['t_og_lat']:+.2f}) |"
        )

    lines.extend([
        "",
        "### 4.2 By Decision Time `τ`",
        "",
        "| `τ` | `MF-own` | `MF-lat` | `MF-owngroup` | `MF-owngroup − MF-own` (`t`) | `MF-owngroup − MF-lat` (`t`) |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for r in summary["tau_breakdown"]:
        lines.append(
            f"| **{r['tau']}** | {r['ic_own']:+.5f} | {r['ic_lat']:+.5f} | {r['ic_owngroup']:+.5f} | "
            f"{r['d_og_own']:+.5f} ({r['t_og_own']:+.2f}) | {r['d_og_lat']:+.5f} ({r['t_og_lat']:+.2f}) |"
        )

    lines.extend([
        "",
        "### 4.3 By Leader Direction (Leader-Down vs Leader-Up)",
        "",
        "| Regime | `MF-own` | `MF-lat` | `MF-owngroup` | `MF-owngroup − MF-own` (`t`) | `MF-owngroup − MF-lat` (`t`) |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for r in summary["ldr_dir_breakdown"]:
        lines.append(
            f"| **{r['regime']}** | {r['ic_own']:+.5f} | {r['ic_lat']:+.5f} | {r['ic_owngroup']:+.5f} | "
            f"{r['d_og_own']:+.5f} ({r['t_og_own']:+.2f}) | {r['d_og_lat']:+.5f} ({r['t_og_lat']:+.2f}) |"
        )

    lines.extend([
        "",
        "## 5. Tradeability Mask Audit (Entry Bar `τ+1` Zero-Vol / Limit-Locked Excluded & Counted)",
        "",
        "| Year | Total Rows | Tradeable Rows | Masked Untradeable | Masked Share |",
        "|---|---:|---:|---:|---:|",
    ])
    for yr, ta in summary["tradeability_audit"].items():
        lines.append(
            f"| {yr} | {ta['total']:,} | {ta['tradeable']:,} | {ta['masked_untradeable']:,} | {ta['masked_untradeable']/max(ta['total'],1)*100:.2f}% |"
        )

    lines.extend([
        "",
        "## 6. Artifacts",
        "",
        "- [`mf_summary.json`](file:///D:/quant/research_reframe/l7/mf/results/mf_summary.json)",
        "- [`gpu_gate.json`](file:///D:/quant/research_reframe/l7/mf/results/gpu_gate.json)",
        "- [`controls_summary.json`](file:///D:/quant/research_reframe/l7/mf/results/controls_summary.json)",
        "- [`mf_daily_preds_2022_2024.parquet`](file:///D:/quant/research_reframe/l7/mf/results/predictions/mf_daily_preds_2022_2024.parquet)",
        f"- Train elapsed: `{summary['train_elapsed_seconds']:.1f}s`, Eval elapsed: `{summary['eval_elapsed_seconds']:.1f}s`, RSS: `{summary['peak_rss_gib']:.2f} GiB`.",
    ])
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-only", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()
    if args.train_only:
        train_mf_real_folds()
    elif args.eval_only:
        eval_daily_translation_and_report()
    else:
        train_mf_real_folds()
        eval_daily_translation_and_report()
