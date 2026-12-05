"""L7 NNOPT Checkpoints 1 & 2 (`l7/nnopt/repro_and_profile.py`):

1. Reproduction check: L1 on annual folds (2023/2024/2025 -> val 2022/2023/2024) vs frozen C1_POS (`L0`).
2. All-names LightGBM fit-time profiling across W in {3m, 6m, 12m, expanding} at worst-case t_k=2024-12-02,
   projecting stage wall times against the §6 6-hour compute cap and recording any fallback.
"""
from __future__ import annotations

from research_reframe.common.config import apply_cpu_env_defaults

apply_cpu_env_defaults(polars_threads=10)

import datetime as dt
import gc
import json
import time
from typing import Any

import numpy as np
import polars as pl
from lightgbm import LGBMRegressor
from scipy import stats as sp_stats

from research_reframe.common.config import MAX_ALLOWED_DATE, assert_max_date_le_2024
from research_reframe.common.data import load_explicit_predictions
from research_reframe.common.resources import tree_rss_gib
from research_reframe.common.stats import newey_west_mean
from research_reframe.common.walkforward import (
    FC_START_DEFAULT,
    build_refit_schedule,
    select_pred_indices,
    select_train_indices,
)
from research_reframe.l7.nnopt.data_prep import build_or_load_2020_2024_cache
from research_reframe.l7.nnopt.step0_audit import RESULTS_DIR, STEP0_MD
from research_reframe.ranking_v2 import SEED, daily_ic

LGBM_N_JOBS = 10
REPRO_JSON = RESULTS_DIR / "repro_profile.json"


def _eval_preds_ic(
    day_ids: np.ndarray,
    preds: np.ndarray,
    truth: np.ndarray,
    ex_mask: np.ndarray,
) -> dict[str, Any]:
    ok_all = np.isfinite(preds) & np.isfinite(truth)
    ok_ex = ok_all & ex_mask
    d_all = daily_ic(day_ids[ok_all], preds[ok_all], truth[ok_all])["ic"].drop_nulls().to_numpy()
    d_ex = daily_ic(day_ids[ok_ex], preds[ok_ex], truth[ok_ex])["ic"].drop_nulls().to_numpy()
    nw_all = newey_west_mean(d_all, horizon=6)
    nw_ex = newey_west_mean(d_ex, horizon=6)
    return {
        "ic_all": float(nw_all["mean"]),
        "t_all": float(nw_all["t"]),
        "ic_ex": float(nw_ex["mean"]),
        "t_ex": float(nw_ex["t"]),
        "n_days": int(len(d_all)),
    }


def run_repro_and_profile() -> dict[str, Any]:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ds = build_or_load_2020_2024_cache()
    meta: pl.DataFrame = ds["meta"]
    x_raw: np.ndarray = ds["x_raw"]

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

    # ------------------------------------------------------------------
    # 1. Load frozen L0 (C1_POS) predictions aligned onto meta
    # ------------------------------------------------------------------
    c1_df = load_explicit_predictions().select("symbol", "date", pl.col("prediction").alias("c1_pred"))
    assert_max_date_le_2024(c1_df, "repro_c1_pos")
    joined = meta.select("symbol", "date").join(c1_df, on=["symbol", "date"], how="left", maintain_order="left")
    c1_pred = joined["c1_pred"].to_numpy().astype(np.float64)
    mask_22_24 = (row_dates >= np.datetime64("2022-01-01")) & (row_dates <= np.datetime64("2024-12-31")) & elig
    l0_res = _eval_preds_ic(day_ids[mask_22_24], c1_pred[mask_22_24], y_raw5[mask_22_24], ex_lim[mask_22_24])
    print(f"[Repro] Frozen L0 (C1_POS, 2022-2024): ic_all={l0_res['ic_all']:.5f} (t={l0_res['t_all']:.2f}), ic_ex={l0_res['ic_ex']:.5f} (t={l0_res['t_ex']:.2f})", flush=True)

    # ------------------------------------------------------------------
    # 2. L1 Annual Folds Reproduction Check (2022, 2023, 2024)
    #    (a) C1_POS-matched protocol: even days + 1024/day, num_leaves=63, min_child=2000, n_est=120
    #    (b) L1 all-names protocol: all days/all names, num_leaves=63, min_child=max(200, 0.002*rows), n_est=150
    # ------------------------------------------------------------------
    ann_folds = build_refit_schedule(cal, dt.date(2022, 1, 1), dt.date(2024, 12, 31), step="annual")
    repro_runs: dict[str, Any] = {"L0_frozen_C1_POS": l0_res}

    for mode_name, use_sub in [("L1_annual_c1pos_sub1024", True), ("L1_annual_all_names", False)]:
        preds_full = np.full(len(meta), np.nan, dtype=np.float32)
        fold_secs: list[float] = []
        fold_rows: list[int] = []
        for f in ann_folds:
            tf = time.perf_counter()
            if use_sub:
                tr_idx, tr_w = select_train_indices(
                    row_dates, led_h5, elig, y_ok, f.t_k, "expanding",
                    fc_start=dt.date(2020, 1, 2),
                    subsample_per_day=1024,
                    row_hashes=row_hashes,
                    even_day_ids=day_ids,
                )
                mcs = 2000
                n_est = 120
            else:
                tr_idx, tr_w = select_train_indices(
                    row_dates, led_h5, elig, y_ok, f.t_k, "expanding",
                    fc_start=FC_START_DEFAULT,
                )
                mcs = max(200, int(round(0.002 * len(tr_idx))))
                n_est = 150
            pr_idx = select_pred_indices(row_dates, elig, f.t_k, f.t_next)

            # Copy training slice into contiguous float32 (memmap slice -> RAM)
            X_tr = np.asarray(x_raw[tr_idx], dtype=np.float32)
            y_tr = y_rank5[tr_idx]
            X_pr = np.asarray(x_raw[pr_idx], dtype=np.float32)

            model = LGBMRegressor(
                n_estimators=n_est,
                num_leaves=63,
                min_child_samples=mcs,
                learning_rate=0.05,
                colsample_bytree=0.7,
                reg_lambda=10.0,
                n_jobs=LGBM_N_JOBS,
                random_state=SEED,
                deterministic=True,
                force_col_wise=True,
                verbosity=-1,
            )
            model.fit(X_tr, y_tr, sample_weight=tr_w)
            preds_full[pr_idx] = model.predict(X_pr).astype(np.float32)
            fold_secs.append(time.perf_counter() - tf)
            fold_rows.append(int(len(tr_idx)))
            del X_tr, X_pr, model
            gc.collect()

        res = _eval_preds_ic(day_ids[mask_22_24], preds_full[mask_22_24], y_raw5[mask_22_24], ex_lim[mask_22_24])
        # Daily mean rank correlation with frozen C1_POS
        ok_both = mask_22_24 & np.isfinite(preds_full) & np.isfinite(c1_pred)
        corrs = []
        for d_id in np.unique(day_ids[ok_both]):
            m_d = ok_both & (day_ids == d_id)
            if int(m_d.sum()) >= 50:
                r = float(sp_stats.spearmanr(preds_full[m_d], c1_pred[m_d]).statistic)
                if np.isfinite(r):
                    corrs.append(r)
        res["rank_corr_vs_L0"] = float(np.mean(corrs))
        res["delta_ic_all_vs_L0"] = float(res["ic_all"] - l0_res["ic_all"])
        res["delta_ic_ex_vs_L0"] = float(res["ic_ex"] - l0_res["ic_ex"])
        res["fold_train_rows"] = fold_rows
        res["fold_secs"] = [round(s, 2) for s in fold_secs]
        repro_runs[mode_name] = res
        print(
            f"[Repro] {mode_name}: ic_all={res['ic_all']:.5f} (Δ={res['delta_ic_all_vs_L0']:+.5f}), "
            f"ic_ex={res['ic_ex']:.5f} (Δ={res['delta_ic_ex_vs_L0']:+.5f}), "
            f"rank_corr_L0={res['rank_corr_vs_L0']:.4f}, fold_secs={res['fold_secs']}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # 3. Profile LGBM Fit Time on All-Names Windows (worst-case t_k = 2024-12-02)
    # ------------------------------------------------------------------
    print("\n[Profile] Measuring all-names LGBM fit time at worst-case t_k=2024-12-02 (n_jobs=10, 200 trees, leaves=63)...", flush=True)
    tk_prof = dt.date(2024, 12, 2)
    profile_rows: list[dict[str, Any]] = []
    for w_name in ("3m", "6m", "12m", "expanding"):
        tr_idx, tr_w = select_train_indices(row_dates, led_h5, elig, y_ok, tk_prof, w_name, fc_start=FC_START_DEFAULT)
        t_load = time.perf_counter()
        X_tr = np.asarray(x_raw[tr_idx], dtype=np.float32)
        y_tr = y_rank5[tr_idx]
        load_s = time.perf_counter() - t_load

        mcs = max(200, int(round(0.002 * len(tr_idx))))
        t_fit = time.perf_counter()
        model = LGBMRegressor(
            n_estimators=200,
            num_leaves=63,
            min_child_samples=mcs,
            learning_rate=0.05,
            colsample_bytree=0.7,
            reg_lambda=10.0,
            n_jobs=LGBM_N_JOBS,
            random_state=SEED,
            deterministic=True,
            force_col_wise=True,
            verbosity=-1,
        )
        model.fit(X_tr, y_tr, sample_weight=tr_w)
        fit_s = time.perf_counter() - t_fit
        rss = tree_rss_gib()
        row = {
            "window": w_name,
            "train_rows": int(len(tr_idx)),
            "load_sec": round(load_s, 2),
            "fit_sec_200trees": round(fit_s, 2),
            "total_sec": round(load_s + fit_s, 2),
            "rss_gib": round(rss, 2),
        }
        profile_rows.append(row)
        print(f"  W={w_name:10s}: rows={row['train_rows']:9,d}, load={row['load_sec']:5.2f}s, fit={row['fit_sec_200trees']:6.2f}s, total={row['total_sec']:6.2f}s, RSS={row['rss_gib']:.2f}GiB", flush=True)
        del X_tr, model
        gc.collect()

    # Compute projected wall times for L1 selection + L1 W x S surface!
    t_map = {r["window"]: r["total_sec"] for r in profile_rows}
    # Note: expanding grows linearly from ~1.5M (2022-01) to ~4.8M (2024-12), so average expanding cost ≈ 0.65 * worst-case!
    avg_exp_s = 0.65 * t_map["expanding"]
    # L1 selection (2021-07..2021-12 = 6 monthly refits, <= 24 configs on expanding ~1.4M rows ≈ 0.35 * worst-case)
    proj_l1_sel_min = (24 * 6 * 0.35 * t_map["expanding"]) / 60.0
    # L1 Monthly surface (36 refits each): 3m, 6m, 12m, expanding, exp_hl3, exp_hl6, exp_hl12, stale_3m_12m
    proj_l1_monthly_min = 36 * (2 * t_map["3m"] + t_map["6m"] + t_map["12m"] + 4 * avg_exp_s) / 60.0
    # L1 Weekly surface (~150 refits each): 3m, 6m, expanding
    proj_l1_weekly_min = 150 * (t_map["3m"] + t_map["6m"] + avg_exp_s) / 60.0
    proj_l1_total_hr = (proj_l1_sel_min + proj_l1_monthly_min + proj_l1_weekly_min) / 60.0

    # Check §6 6-hour cap
    cap_triggered = proj_l1_total_hr > 6.0
    fallback_applied = "NONE (well within 6.0h cap)" if not cap_triggered else "DROP_WEEKLY_FIRST"

    summary = {
        "reproduction": repro_runs,
        "profile_all_names_2024_12": profile_rows,
        "projections": {
            "l1_selection_min": round(proj_l1_sel_min, 1),
            "l1_monthly_8w_min": round(proj_l1_monthly_min, 1),
            "l1_weekly_3w_min": round(proj_l1_weekly_min, 1),
            "l1_total_hours": round(proj_l1_total_hr, 2),
            "cap_6h_triggered": cap_triggered,
            "fallback_applied": fallback_applied,
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "rss_gib": round(tree_rss_gib(), 2),
    }
    REPRO_JSON.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    # Append Checkpoint 1 & 2 sections to STEP0.md cleanly (idempotent replace if re-run)
    marker = "\n## Step 1 & 2 Verification: L1 Annual Reproduction & All-Names LGBM Profile\n"
    old_txt = STEP0_MD.read_text(encoding="utf-8")
    if marker in old_txt:
        old_txt = old_txt[: old_txt.index(marker)]

    add_lines = [
        marker.lstrip("\n"),
        "### 1. L1 Annual-Fold Reproduction Check vs Frozen `L0 (C1_POS)` (`2022–2024`)",
        "",
        "| Model | `IC (all)` | `HAC6 t` | `IC (ex_open_limit)` | `HAC6 t (ex)` | `ΔIC_all vs L0` | Rank Corr vs `L0` | Fold Secs |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
        f"| **`L0`: Frozen `C1_POS` (legacy ref)** | `{l0_res['ic_all']:.5f}` | `{l0_res['t_all']:.2f}` | `{l0_res['ic_ex']:.5f}` | `{l0_res['t_ex']:.2f}` | `+0.00000` | `1.0000` | — |",
    ]
    for k in ("L1_annual_c1pos_sub1024", "L1_annual_all_names"):
        r = repro_runs[k]
        add_lines.append(
            f"| **`{k}`** | `{r['ic_all']:.5f}` | `{r['t_all']:.2f}` | `{r['ic_ex']:.5f}` | `{r['t_ex']:.2f}` | `{r['delta_ic_all_vs_L0']:+.5f}` | `{r['rank_corr_vs_L0']:.4f}` | `{r['fold_secs']}` |"
        )

    add_lines.extend(
        [
            "",
            "### 2. All-Names LightGBM Fit-Time Profile (`t_k = 2024-12-02`, worst-case size, `n_jobs = 10`, `200` trees, `leaves = 63`)",
            "",
            "| Window `W` | Train Rows | Slice Load (s) | Fit 200 Trees (s) | Total (s) | RSS (GiB) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for r in profile_rows:
        add_lines.append(
            f"| `{r['window']}` | {r['train_rows']:,} | {r['load_sec']:.2f} | {r['fit_sec_200trees']:.2f} | **{r['total_sec']:.2f}** | {r['rss_gib']:.2f} |"
        )
    add_lines.extend(
        [
            "",
            f"- **Projected L1 Stage Wall Time:** Selection (`24 × 6` refits) ≈ `{proj_l1_sel_min:.1f} min`, Monthly 8-window surface (`8 × 36`) ≈ `{proj_l1_monthly_min:.1f} min`, Weekly 3-window surface (`3 × 150`) ≈ `{proj_l1_weekly_min:.1f} min` → **Total ≈ `{proj_l1_total_hr:.2f} hours`**.",
            f"- **§6 6-Hour Compute Cap Status:** `{fallback_applied}`.",
        ]
    )
    STEP0_MD.write_text(old_txt + "\n" + "\n".join(add_lines) + "\n", encoding="utf-8")
    print(f"\n[Repro & Profile DONE] Total projected L1 = {proj_l1_total_hr:.2f}h ({fallback_applied}). Updated {STEP0_MD}.", flush=True)
    return summary


if __name__ == "__main__":
    run_repro_and_profile()
