"""L7 S3 (E025 / I028): Daily cross-stock lead-lag features on top of C1_POS.

Strictly follows `D:\\quant\\research_reframe\\l7\\lead\\PREREG.md`:
1. Positive control FIRST: plant synthetic leader -> follower lag on fold 2023 labels and
   assert `C1_POS + LEAD` recovers it (`Delta IC > +0.05`, `t > 5.0`) with dominant LEAD gain.
2. Train 5-seed `C1_POS + LEAD` (109 features = 74 L3 median-imputed + 15 POS native + 20 LEAD native)
   reusing Module A's exact reproduced `A0` pipeline & frozen per-fold HPs across folds 2023/2024/2025.
3. Primary test (`l6/a0_vol` protocol): paired daily RankIC `(C1_POS + LEAD) - C1_POS (A0)`,
   HAC6, Holm m=2 (`ex_open_limit`, `all`), TOST ±0.004.
4. Descriptive outputs: V4 net ledger three-lens + per-year returns table (with `geometric_summary`),
   `D10 - EW` / `EW - D1` split, and LEAD feature gain importances.
"""
from __future__ import annotations

from research_reframe.common.config import apply_cpu_env_defaults

apply_cpu_env_defaults(polars_threads=10)

import argparse
import datetime as dt
import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
from lightgbm import LGBMRegressor, early_stopping, log_evaluation

from research_reframe.common.config import (
    EX_EPISODE_END,
    EX_EPISODE_START,
    LGBM_N_JOBS,
    MAX_ALLOWED_DATE,
    PANEL_PATH,
    REFRAME_ROOT,
    assert_max_date_le_2024,
    sha256_file,
)
from research_reframe.common.data import (
    load_truncated_panel,
    trim_panel_to_work_window,
)
from research_reframe.common.ledger import prepare_market, run_preset
from research_reframe.common.logging import append_experiment_csv, log_attempt
from research_reframe.common.report import (
    format_three_lens_returns_table,
    summarize_three_lens_returns,
)
from research_reframe.common.resources import check_memory_headroom, tree_rss_gib
from research_reframe.common.stats import (
    DEFAULT_EQ_BOUND,
    DEFAULT_LAGS,
    hac_stats,
    holm_adjust,
    paired_ic_comparison,
    shuffle_labels_within_day,
    tost_conclusion,
)
from research_reframe.dataset import OUT
from research_reframe.l4.access import public_scan
from research_reframe.l5.e0.runner import MAX_TREES, PATIENCE, split_masks_train_valid
from research_reframe.l5.img.data import load_dense_panel
from research_reframe.l7.A.run_a import (
    EMBARGO_5D,
    FOLDS,
    FROZEN_A0_HP,
    SEEDS,
    _extract_l3_subset,
    compute_decile_asymmetry,
    compute_pos_features_numpy,
    pos_feature_names,
)
from research_reframe.l7.lead.features import (
    LEAD_DIR,
    LEAD_FEATURE_NAMES,
    RESULTS_DIR,
    build_or_load_lead_features,
)
from research_reframe.ranking_v2 import CAP, SEED, cross_rank, daily_ic, impute, sample_rows

PREREG_PATH = LEAD_DIR / "PREREG.md"
REPORT_PATH = LEAD_DIR / "REPORT.md"
PRED_DIR = RESULTS_DIR / "predictions"
TRAIN_META_PATH = RESULTS_DIR / "train_meta.json"
A0_PRED_DIR = REFRAME_ROOT / "l7" / "A" / "results" / "predictions"
E0_PRED_DIR = OUT / "l5" / "e0" / "results" / "predictions"
S3_LGBM_N_JOBS = min(LGBM_N_JOBS, 10)


def _fit_5seed_l2(
    xtr: np.ndarray,
    y_tr: np.ndarray,
    xva: np.ndarray,
    y_va: np.ndarray,
    hp: dict[str, int],
    n_base_pos: int,
    extra_names: tuple[str, ...],
) -> tuple[np.ndarray, dict[str, Any]]:
    seed_preds: list[np.ndarray] = []
    gain_accum = np.zeros(xtr.shape[1], dtype=np.float64)
    iters: list[int] = []

    for seed in SEEDS:
        model = LGBMRegressor(
            **hp,
            n_estimators=MAX_TREES,
            learning_rate=0.05,
            colsample_bytree=0.7,
            reg_lambda=10.0,
            verbosity=-1,
            n_jobs=S3_LGBM_N_JOBS,
            random_state=seed,
            device_type="cpu",
            deterministic=True,
            force_col_wise=True,
            objective="regression",
        )
        model.fit(
            xtr,
            y_tr,
            eval_set=[(xva, y_va)],
            eval_metric="l2",
            callbacks=[early_stopping(PATIENCE, first_metric_only=True, verbose=False), log_evaluation(0)],
        )
        pv = model.predict(xva).astype(np.float32)
        bi = int(model.best_iteration_)
        iters.append(bi)
        gain_accum += model.booster_.feature_importance(importance_type="gain", iteration=bi).astype(np.float64)
        del model
        seed_preds.append(pv)

    avg_pred = np.mean(np.vstack(seed_preds), axis=0).astype(np.float32)
    tot_gain = float(gain_accum.sum())
    lead_gain_share = float(gain_accum[n_base_pos:].sum() / max(tot_gain, 1e-12))
    feat_imp = [
        {"feature": extra_names[j], "gain_share": float(gain_accum[n_base_pos + j] / max(tot_gain, 1e-12))}
        for j in range(len(extra_names))
    ]
    return avg_pred, {
        "mean_best_iter": float(np.mean(iters)),
        "lead_gain_share": lead_gain_share,
        "lead_feature_imp": feat_imp,
    }


def _run_positive_control(
    xtr_base: np.ndarray,
    xva_base: np.ndarray,
    xtr_lead: np.ndarray,
    xva_lead: np.ndarray,
    tr_days: np.ndarray,
    va_days: np.ndarray,
    tr_raw: np.ndarray,
    va_raw: np.ndarray,
    hp: dict[str, int],
) -> dict[str, Any]:
    """Plant a synthetic leader -> follower catch-up lag in fold 2023 labels and confirm LEAD recovers it."""
    gap1_idx = LEAD_FEATURE_NAMES.index("lead_sw_gap1")
    tr_shuf = shuffle_labels_within_day(tr_days, tr_raw, seed=20261204)
    va_shuf = shuffle_labels_within_day(va_days, va_raw, seed=20261205)

    # Planted signal: followers whose SW leaders rallied while own stock lagged (`-lead_sw_gap1`) outperform!
    tr_sig = np.nan_to_num(-xtr_lead[:, gap1_idx], nan=0.0).astype(np.float64)
    va_sig = np.nan_to_num(-xva_lead[:, gap1_idx], nan=0.0).astype(np.float64)
    y_tr_syn = tr_shuf + 0.50 * tr_sig
    y_va_syn = va_shuf + 0.50 * va_sig

    y_tr_rk = cross_rank(tr_days, y_tr_syn, np.ones(len(y_tr_syn), dtype=bool))
    y_va_rk = cross_rank(va_days, y_va_syn, np.ones(len(y_va_syn), dtype=bool))

    kw = dict(
        **hp,
        n_estimators=150,
        learning_rate=0.05,
        colsample_bytree=0.7,
        reg_lambda=10.0,
        verbosity=-1,
        n_jobs=S3_LGBM_N_JOBS,
        random_state=SEED,
        device_type="cpu",
        deterministic=True,
        force_col_wise=True,
        objective="regression",
    )
    m_base = LGBMRegressor(**kw)
    m_base.fit(
        xtr_base, y_tr_rk, eval_set=[(xva_base, y_va_rk)], eval_metric="l2",
        callbacks=[early_stopping(PATIENCE, first_metric_only=True, verbose=False), log_evaluation(0)],
    )
    p_base = m_base.predict(xva_base)

    xtr_full = np.hstack([xtr_base, xtr_lead])
    xva_full = np.hstack([xva_base, xva_lead])
    m_lead = LGBMRegressor(**kw)
    m_lead.fit(
        xtr_full, y_tr_rk, eval_set=[(xva_full, y_va_rk)], eval_metric="l2",
        callbacks=[early_stopping(PATIENCE, first_metric_only=True, verbose=False), log_evaluation(0)],
    )
    p_lead = m_lead.predict(xva_full)
    bi = int(m_lead.best_iteration_)
    gains = m_lead.booster_.feature_importance(importance_type="gain", iteration=bi).astype(np.float64)
    lead_gain_sh = float(gains[xtr_base.shape[1] :].sum() / max(float(gains.sum()), 1e-12))

    di_b = daily_ic(va_days, p_base, y_va_syn)
    di_l = daily_ic(va_days, p_lead, y_va_syn)
    cmp = paired_ic_comparison(di_l, di_b, key_col="day", lags=DEFAULT_LAGS, eq_bound=DEFAULT_EQ_BOUND)
    passed = bool(cmp["delta"] > 0.05 and cmp["hac_t"] > 5.0 and lead_gain_sh > 0.30)
    print(
        f"[S3 Positive Control] Base IC={di_b['ic'].mean():.5f} -> +LEAD IC={di_l['ic'].mean():.5f} "
        f"(Delta={cmp['delta']:+.5f}, HAC6 t={cmp['hac_t']:+.2f}, LEAD gain={lead_gain_sh*100:.1f}%) -> "
        f"{'PASS' if passed else 'FAIL'}",
        flush=True,
    )
    assert passed, f"Positive control FAILED: {cmp}, lead_gain={lead_gain_sh}"
    return {
        "base_ic": float(di_b["ic"].mean()),
        "lead_ic": float(di_l["ic"].mean()),
        "delta_ic": float(cmp["delta"]),
        "hac_t": float(cmp["hac_t"]),
        "lead_gain_share": lead_gain_sh,
        "passed": passed,
    }


def run_s3_lead(*, reuse_preds: bool = False, train_only: bool = False, eval_only: bool = False, skip_log: bool = False) -> dict[str, Any]:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    assert PREREG_PATH.exists(), f"Missing PREREG.md at {PREREG_PATH}"
    prereg_sha = sha256_file(PREREG_PATH)

    if eval_only:
        assert TRAIN_META_PATH.exists(), f"Missing {TRAIN_META_PATH}; run training first."
        tm = json.loads(TRAIN_META_PATH.read_text(encoding="utf-8"))
        pos_ctrl_res = tm["positive_control"]
        fold_metas = tm["fold_metas"]
        lead_nan_rates = tm["lead_nan_rates"]
        train_elapsed = float(tm.get("train_elapsed_seconds", 0.0))
    else:
        # 1. Build/load 20 causal lead-lag features (strictly <= 2024-12-31)
        lead_df = build_or_load_lead_features(force_rebuild=False)
        assert_max_date_le_2024(lead_df, "s3_lead_features")

        # 2. Train 5-seed C1_POS+LEAD across folds 2023/2024/2025 (with positive control FIRST on fold 2023)
        dense = load_dense_panel(MAX_ALLOWED_DATE)
        pos_names = pos_feature_names()
        pos_dense = compute_pos_features_numpy(dense)
        sym_map_df = pl.DataFrame({"symbol": dense.symbols, "sym_idx": np.arange(dense.n_symbols, dtype=np.int32)})

        e0_base = OUT / "l5" / "e0" / "cache" / "base_panel_2020_2024.parquet"
        src_meta_path = e0_base if e0_base.exists() else PANEL_PATH

        pos_ctrl_res = {}
        fold_metas = []
        lead_nan_rates = {}

        for fold_year in FOLDS:
            max_fold_date = dt.date(fold_year - 1, 12, 31)
            hp = FROZEN_A0_HP[fold_year]
            print(f"\n[S3 Lead] === Fold {fold_year} (val={fold_year - 1}, HP={hp}) ===", flush=True)

            meta_df = (
                public_scan(src_meta_path)
                .filter(pl.col("date") <= pl.lit(max_fold_date))
                .select("symbol", "date", "day_id", "label_end", "bars", "amount", "open", "close", "factor", "hold_resid5")
                .collect(engine="streaming")
            )
            if src_meta_path == PANEL_PATH:
                meta_df = meta_df.sort(["symbol", "date"])
            assert_max_date_le_2024(meta_df, f"s3_meta_f{fold_year}", max_date=max_fold_date)
            n_total = len(meta_df)

            tr_raw, va = split_masks_train_valid(meta_df, fold_year, embargo=EMBARGO_5D)
            days = meta_df["day_id"].to_numpy()
            quality = (meta_df["bars"].to_numpy() >= 200) & (meta_df["amount"].to_numpy() > 0)
            hashes = meta_df.select(pl.struct("date", "symbol").hash(seed=SEED)).to_series().to_numpy()
            raw5 = meta_df["hold_resid5"].to_numpy()
            rank5 = cross_rank(days, raw5, quality)
            elig5 = quality & np.isfinite(raw5)

            it = sample_rows(days, hashes, tr_raw & (days % 2 == 0) & elig5, cap=CAP)
            iv = np.flatnonzero(va & elig5)
            iv = iv[np.argsort(days[iv], kind="mergesort")]

            union_rows = np.unique(np.concatenate([it, iv]))
            l3_u = _extract_l3_subset(fold_year, union_rows, n_total)
            all_sym_idx = meta_df.select("symbol").join(sym_map_df, on="symbol", how="left")["sym_idx"].to_numpy()
            pos_u = np.column_stack([pos_dense[k][all_sym_idx[union_rows], days[union_rows]] for k in pos_names]).astype(np.float32)

            # Align the 20 LEAD features onto `union_rows` strictly by (symbol, date)
            u_keys = meta_df.select("symbol", "date")[union_rows]
            u_lead_df = u_keys.join(
                lead_df.filter(pl.col("date") <= pl.lit(max_fold_date)).select(["symbol", "date", *LEAD_FEATURE_NAMES]),
                on=["symbol", "date"],
                how="left",
            )
            lead_u = u_lead_df.select(list(LEAD_FEATURE_NAMES)).to_numpy().astype(np.float32)

            tr_u = np.searchsorted(union_rows, it)
            va_u = np.searchsorted(union_rows, iv)

            # Median-impute ONLY BASE_74 on training set; leave POS & LEAD NaNs native
            xtr_l3 = l3_u[tr_u].copy()
            xva_l3 = l3_u[va_u].copy()
            impute(xtr_l3, xva_l3, np.empty((0, xtr_l3.shape[1]), dtype=np.float32))
            xtr_base = np.hstack([xtr_l3, pos_u[tr_u]])
            xva_base = np.hstack([xva_l3, pos_u[va_u]])
            xtr_lead = lead_u[tr_u]
            xva_lead = lead_u[va_u]
            del xtr_l3, xva_l3, l3_u, pos_u, lead_u

            # Positive control FIRST on fold 2023!
            if fold_year == 2023:
                pos_ctrl_res = _run_positive_control(
                    xtr_base, xva_base, xtr_lead, xva_lead,
                    days[it], days[iv], raw5[it].astype(np.float64), raw5[iv].astype(np.float64), hp,
                )
                for j, fname in enumerate(LEAD_FEATURE_NAMES):
                    lead_nan_rates[fname] = float(np.isnan(xva_lead[:, j]).mean())

            # Train 5-seed C1_POS + LEAD (109 features)
            xtr_109 = np.hstack([xtr_base, xtr_lead])
            xva_109 = np.hstack([xva_base, xva_lead])
            pred_file = PRED_DIR / f"fold{fold_year}_LEAD.parquet"
            va_keys = meta_df.select("symbol", "date", "day_id")[iv]

            if reuse_preds and pred_file.exists():
                pred_lead = pl.read_parquet(pred_file)["prediction"].to_numpy()
                f_meta = {"mean_best_iter": np.nan, "lead_gain_share": np.nan, "lead_feature_imp": []}
            else:
                pred_lead, f_meta = _fit_5seed_l2(
                    xtr_109, rank5[it], xva_109, rank5[iv], hp,
                    n_base_pos=xtr_base.shape[1], extra_names=LEAD_FEATURE_NAMES,
                )
                va_keys.with_columns(pl.Series("prediction", pred_lead, dtype=pl.Float32)).write_parquet(
                    pred_file, compression="zstd"
                )

            ic_lead = float(daily_ic(days[iv], pred_lead, raw5[iv].astype(np.float64))["ic"].mean())
            print(
                f"  [C1_POS+LEAD fold={fold_year}] IC_all={ic_lead:.5f}, "
                f"LEAD_gain={f_meta['lead_gain_share']*100:.2f}%, mean_iter={f_meta['mean_best_iter']:.1f}",
                flush=True,
            )
            fold_metas.append({"fold": fold_year, "val_year": fold_year - 1, "ic_all": ic_lead, **f_meta})
            del meta_df, xtr_base, xva_base, xtr_lead, xva_lead, xtr_109, xva_109, u_lead_df
            gc.collect()

        del dense, pos_dense, lead_df
        gc.collect()
        train_elapsed = time.perf_counter() - t0
        TRAIN_META_PATH.write_text(
            json.dumps(
                {
                    "positive_control": pos_ctrl_res,
                    "fold_metas": fold_metas,
                    "lead_nan_rates": lead_nan_rates,
                    "train_elapsed_seconds": train_elapsed,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        if train_only:
            print(f"[S3 Lead] Training complete in {train_elapsed:.1f}s (RSS={tree_rss_gib():.2f} GiB).", flush=True)
            return {"status": "trained", "train_elapsed_seconds": train_elapsed}

    # 3. Primary Paired Daily RankIC Test (C1_POS+LEAD vs 5-seed C1_POS A0), HAC6, Holm m=2, TOST ±0.004
    daily_ics: dict[tuple[str, str], pl.DataFrame] = {}
    by_fold_stats: dict[tuple[str, str, int], dict[str, Any]] = {}
    measures = ("ex_open_limit", "all")

    for arm_lbl, p_dir, suf in (("C1_POS", A0_PRED_DIR, "A0"), ("C1_POS_LEAD", PRED_DIR, "LEAD")):
        for meas in measures:
            parts = []
            for fy in FOLDS:
                ref = pl.read_parquet(E0_PRED_DIR / f"fold{fy}_valid_ref.parquet")
                pf = pl.read_parquet(p_dir / f"fold{fy}_{suf}.parquet")
                assert ref["symbol"].equals(pf["symbol"]) and ref["date"].equals(pf["date"])
                z = ref.with_columns(pf["prediction"])
                if meas == "ex_open_limit":
                    z = z.filter(pl.col("ex_open_limit"))
                di = daily_ic(z["day_id"].to_numpy(), z["prediction"].to_numpy(), z["truth"].to_numpy())
                dmap = z.select("day_id", "date").unique()
                di = di.join(dmap, left_on="day", right_on="day_id", how="left").with_columns(
                    pl.lit(fy).alias("fold")
                ).sort("day")
                parts.append(di)
                by_fold_stats[(arm_lbl, meas, fy)] = hac_stats(di["ic"].to_numpy(), lags=DEFAULT_LAGS)
            daily_ics[(arm_lbl, meas)] = pl.concat(parts, how="vertical").sort("day")

    comparisons: list[dict[str, Any]] = []
    for meas in measures:
        da = daily_ics[("C1_POS_LEAD", meas)]
        db = daily_ics[("C1_POS", meas)]
        cmp_full = paired_ic_comparison(da, db, key_col="day", lags=DEFAULT_LAGS, eq_bound=DEFAULT_EQ_BOUND)
        # Also ex-2024-09..11 lens
        da_ex = da.filter(~((pl.col("date") >= pl.lit(EX_EPISODE_START)) & (pl.col("date") <= pl.lit(EX_EPISODE_END))))
        db_ex = db.filter(~((pl.col("date") >= pl.lit(EX_EPISODE_START)) & (pl.col("date") <= pl.lit(EX_EPISODE_END))))
        cmp_ex = paired_ic_comparison(da_ex, db_ex, key_col="day", lags=DEFAULT_LAGS, eq_bound=DEFAULT_EQ_BOUND)
        bf = {}
        for fy in FOLDS:
            bf[str(fy)] = paired_ic_comparison(
                da.filter(pl.col("fold") == fy),
                db.filter(pl.col("fold") == fy),
                key_col="day",
                lags=DEFAULT_LAGS,
                eq_bound=DEFAULT_EQ_BOUND,
            )
        comparisons.append(
            {
                "measure": meas,
                "mean_base": float(db["ic"].mean()),
                "mean_lead": float(da["ic"].mean()),
                **cmp_full,
                "ex_ep": cmp_ex,
                "by_fold": bf,
            }
        )

    holm_ps = holm_adjust([c["p_two_sided"] for c in comparisons])
    for c, hp_v in zip(comparisons, holm_ps):
        c["holm_p"] = float(hp_v)
        c["tost_conclusion"] = tost_conclusion(c["delta"], hp_v, c["tost_p"], alpha=0.05, eq_bound=DEFAULT_EQ_BOUND)

    # Gate verdict
    ex_cmp = comparisons[0]
    all_cmp = comparisons[1]
    passed_primary = bool(
        (ex_cmp["delta"] > 0.0 and ex_cmp["holm_p"] < 0.05)
        or (all_cmp["delta"] > 0.0 and all_cmp["holm_p"] < 0.05)
    )
    verdict = "PASS_CANDIDATE" if passed_primary else ("EQUIVALENT_NULL" if "Equivalent" in ex_cmp["tost_conclusion"] else "FAIL")

    # 4. Descriptive V4 Net Ledger & Decile Asymmetry (C1_POS+LEAD vs C1_POS A0)
    print(f"[S3 Lead] Running descriptive V4 net ledger & decile split (RSS={tree_rss_gib():.2f} GiB)...", flush=True)
    mkt_cols = [
        "date", "symbol", "day_id", "open", "high", "low", "close", "factor",
        "vol20", "size_proxy", "amount", "prev_close", "suspect_action",
    ]
    panel_w = trim_panel_to_work_window(
        load_truncated_panel(use_cache=True, columns=mkt_cols + ["hold_resid5"]),
        dt.date(2021, 11, 1),
    )
    prepared = prepare_market(panel_w.select(mkt_cols))
    truth_sub = panel_w.filter(pl.col("date") >= dt.date(2022, 1, 1)).select("date", "symbol", "hold_resid5")
    ex_ep_dates = {
        d for d in truth_sub["date"].unique().to_list()
        if not (EX_EPISODE_START <= d <= EX_EPISODE_END)
    }
    del panel_w
    gc.collect()

    pred_a0 = pl.concat([pl.read_parquet(A0_PRED_DIR / f"fold{fy}_A0.parquet") for fy in FOLDS]).sort(["date", "symbol"])
    pred_ld = pl.concat([pl.read_parquet(PRED_DIR / f"fold{fy}_LEAD.parquet") for fy in FOLDS]).sort(["date", "symbol"])

    d_v4_a0, _, _ = run_preset("V4", pred_a0, prepared=prepared, costfree=False)
    d_v4_a0_eb, _, _ = run_preset("V4", pred_a0, prepared=prepared, costfree=False, ex_bse=True)
    d_v4_ld, _, _ = run_preset("V4", pred_ld, prepared=prepared, costfree=False)
    d_v4_ld_eb, _, _ = run_preset("V4", pred_ld, prepared=prepared, costfree=False, ex_bse=True)

    opening_rows = (
        summarize_three_lens_returns(d_v4_ld, d_v4_ld_eb, variant="C1_POS + LEAD (V4 Net)")
        + summarize_three_lens_returns(d_v4_a0, d_v4_a0_eb, variant="C1_POS A0 (V4 Net)")
    )
    dec_a0 = compute_decile_asymmetry(pred_a0, truth_sub, ex_ep_dates)
    dec_ld = compute_decile_asymmetry(pred_ld, truth_sub, ex_ep_dates)

    # Aggregate mean feature importance across folds
    agg_imp: dict[str, list[float]] = {fn: [] for fn in LEAD_FEATURE_NAMES}
    for fm in fold_metas:
        for item in fm.get("lead_feature_imp", []):
            agg_imp[item["feature"]].append(item["gain_share"])
    top_lead_imp = sorted(
        [{"feature": fn, "mean_gain_share": float(np.mean(v)) if v else 0.0, "val22_nan_rate": lead_nan_rates.get(fn, np.nan)} for fn, v in agg_imp.items()],
        key=lambda x: -x["mean_gain_share"],
    )

    elapsed = (train_elapsed if eval_only else 0.0) + (time.perf_counter() - t0)
    mem = check_memory_headroom("s3_lead_finish")

    summary: dict[str, Any] = {
        "experiment": "E025",
        "idea_id": "I028",
        "trial_family": "l7_lead",
        "prereg_sha256": prereg_sha,
        "verdict": verdict,
        "positive_control": pos_ctrl_res,
        "comparisons": comparisons,
        "fold_metas": fold_metas,
        "top_lead_importance": top_lead_imp,
        "opening_rows": opening_rows,
        "decile_asymmetry": {"C1_POS_A0": dec_a0, "C1_POS_LEAD": dec_ld},
        "elapsed_seconds": elapsed,
        "peak_rss_gib": mem["tree_rss_gib"],
    }
    (RESULTS_DIR / "lead_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    _write_lead_report(summary)
    if not skip_log:
        _log_lead(summary)
    return summary


def _write_lead_report(summary: dict[str, Any]) -> None:
    pc = summary["positive_control"]
    c_ex, c_all = summary["comparisons"][0], summary["comparisons"][1]
    da0, dld = summary["decile_asymmetry"]["C1_POS_A0"], summary["decile_asymmetry"]["C1_POS_LEAD"]

    lines: list[str] = [
        "# L7 S3 (E025 / I028) — Daily Cross-Stock Lead–Lag Features (`l7/lead`) Report",
        "",
        f"- **Verdict:** **`{summary['verdict']}`** (`ex_open_limit`: `ΔIC = {c_ex['delta']:+.5f}`, `HAC6 t = {c_ex['hac_t']:+.2f}`, `p_Holm = {c_ex['holm_p']:.4f}`, `TOST(±0.004) p = {c_ex['tost_p']:.4f}` -> `{c_ex['tost_conclusion']}`).",
        f"- **Pre-registration:** [`PREREG.md`](file:///D:/quant/research_reframe/l7/lead/PREREG.md) (`sha256`: `{summary['prereg_sha256']}`).",
        "- **Groups (100% causal `<= t`):** (a) monthly trailing-250-day return-correlation clusters (`k ∈ {30, 60}`), and (b) PIT Shenwan Level-1 (`sw_l1` from `common.data.load_truncated_panel`, replacing static `cb_quant_db.industry_membership`).",
        "- **Model:** Module A's reproduced `A0` (`C1_POS`) LightGBM pipeline, frozen per-fold HPs, 5 deterministic seeds (`42..46`), 20 causal `LEAD` features added (native NaNs, total 109 features).",
        "",
        "## 1. Opening Three-Lens & Per-Year Returns Table (V4 Net Ledger via Unmodified `decision_v3`)",
        "",
        format_three_lens_returns_table(summary["opening_rows"]),
        "",
        "## 2. Positive Control (Planted Synthetic Leader→Follower Lag on Fold 2023)",
        "",
        f"- **Result:** **`{'PASS' if pc['passed'] else 'FAIL'}`** — Base `C1_POS` IC = `{pc['base_ic']:+.5f}` -> `C1_POS + LEAD` IC = `{pc['lead_ic']:+.5f}` (`ΔIC = {pc['delta_ic']:+.5f}`, `HAC6 t = {pc['hac_t']:+.2f}`, LEAD gain share = `{pc['lead_gain_share']*100:.1f}%`). Confirms the pipeline and features cleanly recover a true cross-stock lead–lag signal when present.",
        "",
        "## 3. Primary Paired Daily RankIC Test (`C1_POS + LEAD` vs 5-Seed `C1_POS A0`, HAC6, Holm `m = 2`, TOST `±0.004`)",
        "",
        "| Measure | `C1_POS (A0)` IC | `C1_POS + LEAD` IC | `ΔIC` | HAC6 SE | HAC6 `t` | Raw `p` | Holm `p` | TOST `p` | Conclusion | `ex-2024-09..11` `ΔIC` (`t`) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for c in summary["comparisons"]:
        lines.append(
            f"| **`{c['measure']}`** | {c['mean_base']:.5f} | {c['mean_lead']:.5f} | {c['delta']:+.5f} | "
            f"{c['se']:.5f} | {c['hac_t']:+.2f} | {c['p_two_sided']:.4f} | **{c['holm_p']:.4f}** | "
            f"{c['tost_p']:.4f} | {c['tost_conclusion']} | {c['ex_ep']['delta']:+.5f} ({c['ex_ep']['hac_t']:+.2f}) |"
        )

    lines.extend([
        "",
        "### 3.1 Per-Fold Paired `ΔIC` Breakdown (`ex_open_limit` / `all`)",
        "",
        "| Fold (Val Year) | `ex_open_limit` `ΔIC` (`t`) | `all` `ΔIC` (`t`) | LEAD Total Gain Share |",
        "|---|---:|---:|---:|",
    ])
    for fm in summary["fold_metas"]:
        fk = str(fm["fold"])
        b_ex = c_ex["by_fold"][fk]
        b_all = c_all["by_fold"][fk]
        lines.append(
            f"| {fm['fold']} ({fm['val_year']}) | {b_ex['delta']:+.5f} ({b_ex['hac_t']:+.2f}) | "
            f"{b_all['delta']:+.5f} ({b_all['hac_t']:+.2f}) | {fm['lead_gain_share']*100:.2f}% |"
        )

    lines.extend([
        "",
        "## 4. Descriptive Decile Asymmetry (`D10 − EW` vs `EW − D1` on `hold_resid5`, bp/d)",
        "",
        "| Arm | Full `D10−EW` | Full `EW−D1` | Full Top Share | `ex-2024-09..11` `D10−EW` | `ex-2024-09..11` `EW−D1` | `ex-ep` Top Share |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| **C1_POS (A0)** | {da0['full_d10_minus_ew_bp']:+.2f} | {da0['full_ew_minus_d1_bp']:+.2f} | {da0['full_top_share']*100:.1f}% | {da0['ex_d10_minus_ew_bp']:+.2f} | {da0['ex_ew_minus_d1_bp']:+.2f} | {da0['ex_top_share']*100:.1f}% |",
        f"| **C1_POS + LEAD** | {dld['full_d10_minus_ew_bp']:+.2f} | {dld['full_ew_minus_d1_bp']:+.2f} | {dld['full_top_share']*100:.1f}% | {dld['ex_d10_minus_ew_bp']:+.2f} | {dld['ex_ew_minus_d1_bp']:+.2f} | {dld['ex_top_share']*100:.1f}% |",
        "",
        "## 5. Top 20 `LEAD` Feature Gain Shares (Mean Across 3 Folds × 5 Seeds)",
        "",
        "| Rank | Feature | Mean Gain Share | Fold-2023 Val NaN% |",
        "|---:|---|---:|---:|",
    ])
    for idx_f, item in enumerate(summary["top_lead_importance"], 1):
        lines.append(
            f"| {idx_f} | `{item['feature']}` | {item['mean_gain_share']*100:.3f}% | {item['val22_nan_rate']*100:.2f}% |"
        )

    lines.extend([
        "",
        "## 6. Artifacts",
        "",
        f"- [`lead_summary.json`](file:///D:/quant/research_reframe/l7/lead/results/lead_summary.json)",
        f"- [`lead_features_2020_2024.parquet`](file:///D:/quant/research_reframe/l7/lead/results/lead_features_2020_2024.parquet)",
        f"- Elapsed: `{summary['elapsed_seconds']:.1f}s`, RSS: `{summary['peak_rss_gib']:.2f} GiB`.",
    ])
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _log_lead(summary: dict[str, Any]) -> None:
    c_ex = summary["comparisons"][0]
    c_all = summary["comparisons"][1]
    log_attempt(
        "l7_lead",
        {
            "scope": "l7_lead",
            "status": "completed",
            "verdict": summary["verdict"],
            "prereg_sha256": summary["prereg_sha256"],
            "positive_control_passed": summary["positive_control"]["passed"],
            "delta_ic_ex": c_ex["delta"],
            "holm_p_ex": c_ex["holm_p"],
            "tost_p_ex": c_ex["tost_p"],
            "tost_conclusion_ex": c_ex["tost_conclusion"],
            "delta_ic_all": c_all["delta"],
            "holm_p_all": c_all["holm_p"],
        },
        experiment="E025",
        idea_id="I028",
        fits=15,  # 5 seeds x 3 folds
    )
    append_experiment_csv(
        "E025",
        date_str="2026-12-04",
        name="L7 S3: 日频跨股领先-滞后特征(PIT SW-L1 + 月度因果相关性聚类 + 5m滞后Beta)",
        ideas="I028",
        metric="Paired daily RankIC (C1_POS+LEAD - C1_POS A0), HAC6, Holm m=2, TOST ±0.004",
        result=f"ex_open_limit ΔIC={c_ex['delta']:+.5f}(t={c_ex['hac_t']:+.2f}, p_H={c_ex['holm_p']:.4f}, TOST p={c_ex['tost_p']:.4f}); all ΔIC={c_all['delta']:+.5f}; PosCtrl PASS(+{summary['positive_control']['delta_ic']:.4f})",
        conclusion=f"{summary['verdict']} ({c_ex['tost_conclusion']})",
        report_path="research_reframe/l7/lead/REPORT.md",
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-only", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--skip-log", action="store_true")
    ap.add_argument("--reuse-preds", action="store_true")
    args = ap.parse_args()
    res = run_s3_lead(
        reuse_preds=args.reuse_preds,
        train_only=args.train_only,
        eval_only=args.eval_only,
        skip_log=args.skip_log,
    )
    if not args.train_only:
        c_ex = res["comparisons"][0]
        print(
            f"\n[S3 Lead DONE] verdict={res['verdict']} ex_dIC={c_ex['delta']:+.5f} "
            f"(t={c_ex['hac_t']:+.2f}, p_H={c_ex['holm_p']:.4f}, TOST={c_ex['tost_conclusion']}) "
            f"elapsed={res['elapsed_seconds']:.1f}s"
        )
