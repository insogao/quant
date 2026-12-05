"""L7 CONF — C1 Uncertainty Head Step 0 (Zero Quantile Training Until Gate Passes).

Strictly follows `D:\\quant\\research_reframe\\l7_design\\L7_CONF_SYNTHESIS_v0.2.md` and
`D:\\quant\\research_reframe\\l7\\conf\\PREREG.md`.

- CPU only, max 6 threads / 6 workers (`POLARS_MAX_THREADS=6`, `LGBM_N_JOBS=6`).
- Strictly <= 2024-12-31 (`assert_max_date_le_2024`), zero interpolation.
- Three step-0 uncertainty measures (order: (a), (c), (b)):
  (a) Vintage disagreement (frozen primary): |rank(fold2024) - rank(fold2025)| on 2024.
  (c) Single |residual| head: LGBM predicting log(|hold_resid5 - y_hat_ret_oof| + 1e-4) on C1_POS features.
  (b) Seed disagreement: cross-seed std of 5 A0 seeds on 2022-2024.
- Full daily cross-sectional residualisation (rank & rank^2 of score, vol20, vol5, IVOL, MAX5_21,
  price, amount20 [size_proxy, never duplicated], ipo_age + board/limit-band & st_proxy dummies;
  ex-BSE fitted separately).
- Pre-test MDE80 from B=200 random tercile placebo splits inside D10 x 5 score quintiles.
- T1: 5x3 double sort inside D10 (cost-free H5 overlapping sleeve excess & log-growth).
- Main economic control: 9 risk-penalty books z = rank(score) - lambda * rank(R),
  lambda in {0.5, 1, 2}, R in {vol20, IVOL, MAX5_21} on exact Primary B rules.
- Gate: quantile models train ONLY if some step-0 measure passes T1 narrow-wide > 0 (p < 0.10)
  AND its width book beats the best of the 9 risk-penalty books.
"""
from __future__ import annotations

from research_reframe.common.config import apply_cpu_env_defaults

apply_cpu_env_defaults(polars_threads=6)

import datetime as dt
import gc
import json
import math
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
    IMG_PRED_DIR,
    MAX_ALLOWED_DATE,
    PANEL_PATH,
    REFRAME_ROOT,
    assert_max_date_le_2024,
    sha256_file,
)
from research_reframe.common.data import (
    is_bse_expr,
    load_explicit_predictions,
    load_truncated_panel,
    trim_panel_to_work_window,
)
from research_reframe.common.ledger import (
    LoserExitPolicy,
    prepare_market,
    run_loser_exit_ledger,
)
from research_reframe.common.report import (
    TRADING_DAYS_PER_YEAR_CN,
    geometric_summary,
    get_lens_masks,
    summarize_three_lens_returns,
)
from research_reframe.common.resources import check_memory_headroom, tree_rss_gib
from research_reframe.common.stats import newey_west_mean, paired_stationary_bootstrap_mean_diff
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
    _internal_purged_es_split,
    _prepare_train_valid_features,
    compute_pos_features_numpy,
    pos_feature_names,
)
from research_reframe.ranking_v2 import CAP, SEED, cross_rank, daily_ic, impute, sample_rows

CONF_DIR = REFRAME_ROOT / "l7" / "conf"
RESULTS_DIR = CONF_DIR / "results"
PREREG_PATH = CONF_DIR / "PREREG.md"
STEP0_PREDS_PATH = RESULTS_DIR / "c1_step0_preds.parquet"
STEP0_JSON_PATH = RESULTS_DIR / "c1_step0_summary.json"

N_JOBS_CPU: int = 6
SEED_CONF_C1: int = 2026120442
N_MDE_PLACEBO: int = 200
N_BOOT: int = 5000
MEAN_BLOCK: float = 20.0
PENALTY_LAMBDAS: tuple[float, ...] = (0.5, 1.0, 2.0)
RISK_CONTROL_COLS: tuple[str, ...] = ("vol20", "ivol20", "max5_21")
EPS_ABSRES: float = 1e-4


# ---------------------------------------------------------------------------
# 1. Causal Risk & Residualisation Feature Builder (Strictly <= t Close)
# ---------------------------------------------------------------------------

def compute_causal_risk_controls(panel_df: pl.DataFrame) -> pl.DataFrame:
    """Compute strictly causal risk features needed for C1 residualisation & mechanism checks:
    `vol5`, `vol20`, `ivol20` (20d residual vol vs EW market), `max5_21` (mean top-5 ret1 in 21d),
    `price` (`close`), `amount20` (`size_proxy`), `ipo_age` (`ipo_age_days`), board/limit dummies,
    plus forward 5d mechanism targets (`fut_ivol5`, `fut_crash9`) — never used as regressors.
    """
    assert_max_date_le_2024(panel_df, "conf_c1_risk_panel")
    # Daily EW market return (strictly on valid tradable rows)
    ew = (
        panel_df.filter(
            pl.col("ret1").is_finite()
            & (pl.col("amount") > 0.0)
            & (~pl.col("suspect_action").fill_null(False))
        )
        .group_by("date")
        .agg(pl.col("ret1").mean().alias("_ew_ret1"))
    )
    df = panel_df.join(ew, on="date", how="left").sort(["symbol", "date"])

    # Compute exact rolling 20d OLS residual vol (IVOL) & vol5 via Polars rolling sums
    # Also compute MAX5_21 and forward 5d mechanism targets per symbol in NumPy
    syms = df["symbol"].to_numpy()
    ret1 = df["ret1"].to_numpy().astype(np.float64)
    ew_r = df["_ew_ret1"].to_numpy().astype(np.float64)
    amt = df["amount"].to_numpy().astype(np.float64)
    susp = df["suspect_action"].fill_null(False).to_numpy()
    day_id = df["day_id"].to_numpy().astype(np.int32)
    valid_r = np.isfinite(ret1) & np.isfinite(ew_r) & (amt > 0.0) & (~susp)

    n = len(syms)
    vol5 = np.full(n, np.nan, dtype=np.float32)
    vol20_fb = np.full(n, np.nan, dtype=np.float32)
    ivol20 = np.full(n, np.nan, dtype=np.float32)
    max5_21 = np.full(n, np.nan, dtype=np.float32)
    fut_ivol5 = np.full(n, np.nan, dtype=np.float32)
    fut_crash9 = np.full(n, np.nan, dtype=np.float32)

    # Symbol block boundaries
    cuts = np.flatnonzero(np.r_[True, syms[1:] != syms[:-1], True])
    for j in range(len(cuts) - 1):
        lo, hi = int(cuts[j]), int(cuts[j + 1])
        m = hi - lo
        if m < 5:
            continue
        r = ret1[lo:hi]
        x = ew_r[lo:hi]
        ok = valid_r[lo:hi]
        did = day_id[lo:hi]

        # Prefix sums for exact O(m) rolling 5d/20d moments
        ok_f = ok.astype(np.float64)
        r0 = np.where(ok, r, 0.0)
        x0 = np.where(ok, x, 0.0)
        p_c = np.concatenate(([0.0], np.cumsum(ok_f)))
        p_r = np.concatenate(([0.0], np.cumsum(r0)))
        p_rr = np.concatenate(([0.0], np.cumsum(r0 * r0)))
        p_x = np.concatenate(([0.0], np.cumsum(x0)))
        p_xx = np.concatenate(([0.0], np.cumsum(x0 * x0)))
        p_rx = np.concatenate(([0.0], np.cumsum(r0 * x0)))

        # vol5 (trailing 5 obs ending at t, min 4)
        idx = np.arange(m)
        s5 = np.maximum(0, idx - 4)
        c5 = p_c[idx + 1] - p_c[s5]
        sr5 = p_r[idx + 1] - p_r[s5]
        srr5 = p_rr[idx + 1] - p_rr[s5]
        ok5 = c5 >= 4.0
        var5 = np.where(ok5, np.maximum(0.0, (srr5 - sr5 * sr5 / np.maximum(c5, 1.0)) / np.maximum(c5 - 1.0, 1.0)), np.nan)
        vol5[lo:hi] = np.sqrt(var5).astype(np.float32)

        # vol20 fallback & IVOL20 (trailing 20 obs ending at t, min 10)
        s20 = np.maximum(0, idx - 19)
        c20 = p_c[idx + 1] - p_c[s20]
        sr20 = p_r[idx + 1] - p_r[s20]
        srr20 = p_rr[idx + 1] - p_rr[s20]
        sx20 = p_x[idx + 1] - p_x[s20]
        sxx20 = p_xx[idx + 1] - p_xx[s20]
        srx20 = p_rx[idx + 1] - p_rx[s20]
        ok20 = c20 >= 10.0
        ss_r = np.maximum(0.0, srr20 - sr20 * sr20 / np.maximum(c20, 1.0))
        ss_x = np.maximum(0.0, sxx20 - sx20 * sx20 / np.maximum(c20, 1.0))
        ss_rx = srx20 - sr20 * sx20 / np.maximum(c20, 1.0)
        vol20_fb[lo:hi] = np.where(ok20, np.sqrt(ss_r / np.maximum(c20 - 1.0, 1.0)), np.nan).astype(np.float32)
        sse_iv = np.where(ss_x > 1e-14, np.maximum(0.0, ss_r - (ss_rx * ss_rx) / np.maximum(ss_x, 1e-14)), ss_r)
        ivol20[lo:hi] = np.where(ok20, np.sqrt(sse_iv / np.maximum(c20 - 2.0, 1.0)), np.nan).astype(np.float32)

        # MAX5_21 (mean of 5 largest ret1 in trailing 21 rows, min 10 valid)
        for t in range(9, m):
            w_lo = max(0, t - 20)
            sub_ok = ok[w_lo : t + 1]
            if int(sub_ok.sum()) >= 10:
                vals = r[w_lo : t + 1][sub_ok]
                top5 = np.partition(vals, len(vals) - 5)[-5:]
                max5_21[lo + t] = float(np.mean(top5))

        # Forward 5d mechanism targets (t+1 .. t+5 strictly inside panel <= 2024-12-31)
        ex_r = np.where(ok, r - x, np.nan)
        for t in range(m - 5):
            if did[t + 5] - did[t] <= 10:
                f_ex = ex_r[t + 1 : t + 6]
                f_r = r[t + 1 : t + 6]
                f_ok = ok[t + 1 : t + 6]
                if int(f_ok.sum()) >= 4:
                    fut_ivol5[lo + t] = float(np.std(f_ex[f_ok], ddof=1))
                    fut_crash9[lo + t] = 1.0 if float(np.min(f_r[f_ok])) <= -0.09 else 0.0

    out = df.with_columns(
        pl.Series("vol5", vol5),
        pl.when(pl.col("vol20").is_finite() & (pl.col("vol20") > 0.0))
        .then(pl.col("vol20").cast(pl.Float32))
        .otherwise(pl.Series("_v20_fb", vol20_fb))
        .alias("vol20"),
        pl.Series("ivol20", ivol20),
        pl.Series("max5_21", max5_21),
        pl.col("close").cast(pl.Float32).alias("price"),
        pl.col("size_proxy").cast(pl.Float32).alias("amount20"),
        pl.col("ipo_age_days").cast(pl.Float32).alias("ipo_age"),
        pl.col("symbol").str.starts_with("300").or_(pl.col("symbol").str.starts_with("301")).cast(pl.Int8).alias("is_chinext_20"),
        pl.col("symbol").str.starts_with("688").or_(pl.col("symbol").str.starts_with("689")).cast(pl.Int8).alias("is_star_20"),
        pl.col("is_bse").fill_null(False).cast(pl.Int8).alias("is_bse_30"),
        pl.col("st_proxy").fill_null(False).cast(pl.Int8).alias("st_proxy_i"),
        pl.Series("fut_ivol5", fut_ivol5),
        pl.Series("fut_crash9", fut_crash9),
    ).select(
        "date", "symbol", "day_id", "vol5", "vol20", "ivol20", "max5_21",
        "price", "amount20", "ipo_age", "is_chinext_20", "is_star_20",
        "is_bse_30", "st_proxy_i", "fut_ivol5", "fut_crash9",
    )
    return out


# ---------------------------------------------------------------------------
# 2. Daily Cross-Sectional OLS Residualisation (Exact B1 + B2 Fix)
# ---------------------------------------------------------------------------

RESID_CONT_COLS: tuple[str, ...] = (
    "score", "vol20", "vol5", "ivol20", "max5_21", "price", "amount20", "ipo_age"
)


def _pct_rank_centered(x: np.ndarray) -> np.ndarray:
    """Within-day percentile rank centered at 0 in [-0.5, +0.5], NaNs filled with 0.0."""
    out = np.zeros(len(x), dtype=np.float64)
    ok = np.isfinite(x)
    m = int(ok.sum())
    if m <= 1:
        return out
    vals = x[ok]
    order = np.argsort(vals, kind="mergesort")
    rk = np.empty(m, dtype=np.float64)
    # Average ranks for ties
    s_vals = vals[order]
    i = 0
    while i < m:
        j = i + 1
        while j < m and s_vals[j] == s_vals[i]:
            j += 1
        avg_r = 0.5 * (i + j - 1)
        rk[order[i:j]] = avg_r / float(m - 1) - 0.5
        i = j
    out[ok] = rk
    return out


def residualise_uncertainty_cross_section(
    df_day: pd.DataFrame,
    raw_u_col: str,
    *,
    include_bse_dummy: bool = True,
) -> tuple[np.ndarray, float]:
    """Residualise `rank(raw_u_col)` cross-sectionally on rank & rank^2 of all 8 continuous controls
    plus board/limit-band & st_proxy dummies. Returns `(w_hat, r2)` with exact orthogonality."""
    u = df_day[raw_u_col].to_numpy(dtype=np.float64)
    ok = np.isfinite(u) & np.isfinite(df_day["score"].to_numpy(dtype=np.float64))
    w_hat = np.full(len(u), np.nan, dtype=np.float64)
    n_ok = int(ok.sum())
    if n_ok < 50:
        return w_hat, float("nan")

    sub = df_day.loc[ok]
    y = _pct_rank_centered(sub[raw_u_col].to_numpy(dtype=np.float64))
    cols = [np.ones(n_ok, dtype=np.float64)]
    for c in RESID_CONT_COLS:
        rk = _pct_rank_centered(sub[c].to_numpy(dtype=np.float64))
        cols.append(rk)
        cols.append(rk * rk)
    dummy_cols = ["is_chinext_20", "is_star_20", "st_proxy_i"]
    if include_bse_dummy:
        dummy_cols.append("is_bse_30")
    for dc in dummy_cols:
        dv = sub[dc].to_numpy(dtype=np.float64)
        if np.std(dv) > 1e-12:
            cols.append(dv)

    X = np.column_stack(cols)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    sst = float(np.sum((y - np.mean(y)) ** 2))
    r2 = float(max(0.0, 1.0 - float(np.sum(resid * resid)) / sst)) if sst > 1e-16 else float("nan")
    w_hat[ok] = resid
    return w_hat, r2


def add_residual_widths(
    df_all: pd.DataFrame,
    raw_cols: tuple[str, ...],
    *,
    ex_bse: bool = False,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Apply daily cross-sectional residualisation to each column in `raw_cols`."""
    work = df_all[~(df_all["is_bse_30"] == 1)].copy() if ex_bse else df_all.copy()
    work = work.sort_values(["date", "symbol"]).reset_index(drop=True)
    r2_acc: dict[str, list[float]] = {c: [] for c in raw_cols}
    out_arrs: dict[str, np.ndarray] = {c: np.full(len(work), np.nan, dtype=np.float64) for c in raw_cols}

    for _, grp in work.groupby("date", sort=False):
        idx = grp.index.to_numpy()
        for c in raw_cols:
            if grp[c].notna().sum() >= 50:
                wh, r2 = residualise_uncertainty_cross_section(grp, c, include_bse_dummy=(not ex_bse))
                out_arrs[c][idx] = wh
                if np.isfinite(r2):
                    r2_acc[c].append(r2)

    for c in raw_cols:
        work[f"w_{c}"] = out_arrs[c]
    mean_r2 = {c: float(np.mean(v)) if v else float("nan") for c, v in r2_acc.items()}
    return work, mean_r2


# ---------------------------------------------------------------------------
# 3. Step-0 Model Training: 5-Seed A0 + Vintage (fold2024->2024) + Single |res| Head
# ---------------------------------------------------------------------------

def _fit_purged_oof_a0_for_absres(
    xtr: np.ndarray,
    tr_days: np.ndarray,
    y_rank: np.ndarray,
    hp: dict[str, int],
) -> np.ndarray:
    """3-block chronological purged OOF predictions (gap >= 6d) on `it_a0` so |residual| head
    never trains on artificially shrunk in-sample tree residuals."""
    uniq = np.unique(tr_days)
    n_u = len(uniq)
    b1 = int(uniq[n_u // 3])
    b2 = int(uniq[(2 * n_u) // 3])
    blocks = [
        (tr_days < b1, tr_days >= b1 + EMBARGO_5D + 1),
        ((tr_days >= b1) & (tr_days < b2), (tr_days <= b1 - EMBARGO_5D - 1) | (tr_days >= b2 + EMBARGO_5D + 1)),
        (tr_days >= b2, tr_days <= b2 - EMBARGO_5D - 1),
    ]
    oof = np.full(len(y_rank), np.nan, dtype=np.float64)
    for val_m, tr_m in blocks:
        if not np.any(val_m) or not np.any(tr_m):
            continue
        model = LGBMRegressor(
            **hp,
            n_estimators=200,
            learning_rate=0.05,
            colsample_bytree=0.7,
            reg_lambda=10.0,
            verbosity=-1,
            n_jobs=N_JOBS_CPU,
            random_state=SEEDS[0],
            device_type="cpu",
            deterministic=True,
            force_col_wise=True,
            objective="regression",
        )
        model.fit(xtr[tr_m], y_rank[tr_m])
        oof[val_m] = model.predict(xtr[val_m]).astype(np.float64)
        del model
    return oof


def _fit_absres_head_5seed(
    xtr: np.ndarray,
    tr_days: np.ndarray,
    y_absres: np.ndarray,
    xva: np.ndarray,
    hp: dict[str, int],
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Train 5-seed LGBM predicting `log(|hold_resid5 - y_hat_ret_oof| + eps)` with internal
    purged early stopping strictly inside `it_a0`, then refit on all `it_a0` at `best_iter`."""
    fit_m, es_m = _internal_purged_es_split(tr_days, es_frac=0.10, purge_days=EMBARGO_5D)
    seed_preds: list[np.ndarray] = []
    logs: list[dict[str, Any]] = []
    for seed in SEEDS:
        t_s = time.perf_counter()
        es_mod = LGBMRegressor(
            **hp,
            n_estimators=MAX_TREES,
            learning_rate=0.05,
            colsample_bytree=0.7,
            reg_lambda=10.0,
            verbosity=-1,
            n_jobs=N_JOBS_CPU,
            random_state=seed,
            device_type="cpu",
            deterministic=True,
            force_col_wise=True,
            objective="regression",
        )
        es_mod.fit(
            xtr[fit_m], y_absres[fit_m],
            eval_set=[(xtr[es_m], y_absres[es_m])],
            eval_metric="l2",
            callbacks=[early_stopping(PATIENCE, first_metric_only=True, verbose=False), log_evaluation(0)],
        )
        best_iter = max(10, int(es_mod.best_iteration_))
        del es_mod
        full_mod = LGBMRegressor(
            **hp,
            n_estimators=best_iter,
            learning_rate=0.05,
            colsample_bytree=0.7,
            reg_lambda=10.0,
            verbosity=-1,
            n_jobs=N_JOBS_CPU,
            random_state=seed,
            device_type="cpu",
            deterministic=True,
            force_col_wise=True,
            objective="regression",
        )
        full_mod.fit(xtr, y_absres)
        seed_preds.append(full_mod.predict(xva).astype(np.float32))
        del full_mod
        logs.append({"seed": seed, "best_iter": best_iter, "seconds": round(time.perf_counter() - t_s, 2)})
    return np.mean(np.vstack(seed_preds), axis=0).astype(np.float32), logs


def generate_step0_predictions(*, reuse_cache: bool = True) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Generate (or reload cached) Step-0 predictions for measures (a), (c), (b) across 2022-2024."""
    if reuse_cache and STEP0_PREDS_PATH.exists():
        print(f"[CONF-C1] Reusing cached Step-0 predictions from {STEP0_PREDS_PATH}", flush=True)
        df_c = pl.read_parquet(STEP0_PREDS_PATH)
        assert_max_date_le_2024(df_c, "conf_c1_cached_preds")
        return df_c, {"reused_cache": True}

    t_start = time.perf_counter()
    dense = load_dense_panel(MAX_ALLOWED_DATE)
    pos_names = pos_feature_names()
    pos_dense = compute_pos_features_numpy(dense)
    sym_map_df = pl.DataFrame({"symbol": dense.symbols, "sym_idx": np.arange(dense.n_symbols, dtype=np.int32)})
    del dense
    gc.collect()

    e0_base = OUT / "l5" / "e0" / "cache" / "base_panel_2020_2024.parquet"
    src_meta_path = e0_base if e0_base.exists() else PANEL_PATH

    # Keep trained 5-seed A0 models + imputer medians from fold_{Y-1} to score val year `Y-1` out-of-sample!
    prev_fold_models: list[Any] | None = None
    prev_fold_med: np.ndarray | None = None
    prev_fold_year: int | None = None

    fold_frames: list[pl.DataFrame] = []
    repro_gate: list[dict[str, Any]] = []

    for fold_year in FOLDS:
        max_fold_date = dt.date(fold_year - 1, 12, 31)
        hp = FROZEN_A0_HP[fold_year]
        print(f"[CONF-C1] === Fold {fold_year} (val={fold_year-1}, HP={hp}, CPU n_jobs={N_JOBS_CPU}) ===", flush=True)

        meta_df = (
            public_scan(src_meta_path)
            .filter(pl.col("date") <= pl.lit(max_fold_date))
            .select("symbol", "date", "day_id", "label_end", "bars", "amount", "hold_resid5")
            .collect(engine="streaming")
        )
        if src_meta_path == PANEL_PATH:
            meta_df = meta_df.sort(["symbol", "date"])
        assert_max_date_le_2024(meta_df, f"conf_c1_meta_f{fold_year}", max_date=max_fold_date)
        n_total = len(meta_df)

        tr_raw, va = split_masks_train_valid(meta_df, fold_year, embargo=EMBARGO_5D)
        days = meta_df["day_id"].to_numpy()
        quality = (meta_df["bars"].to_numpy() >= 200) & (meta_df["amount"].to_numpy() > 0)
        hashes = meta_df.select(pl.struct("date", "symbol").hash(seed=SEED)).to_series().to_numpy()

        raw5 = meta_df["hold_resid5"].to_numpy().astype(np.float64)
        rank5 = cross_rank(days, raw5, quality)
        elig5 = quality & np.isfinite(raw5)

        it_a0 = sample_rows(days, hashes, tr_raw & (days % 2 == 0) & elig5, cap=CAP)
        iv = np.flatnonzero(va & elig5)
        iv = iv[np.argsort(days[iv], kind="mergesort")]

        union_rows = np.unique(np.concatenate([it_a0, iv]))
        l3_union = _extract_l3_subset(fold_year, union_rows, n_total)
        all_sym_idx = meta_df.select("symbol").join(sym_map_df, on="symbol", how="left")["sym_idx"].to_numpy()
        u_sym = all_sym_idx[union_rows]
        u_day = days[union_rows]
        pos_union = np.column_stack([pos_dense[k][u_sym, u_day] for k in pos_names]).astype(np.float32)

        tr_u = np.searchsorted(union_rows, it_a0)
        va_u = np.searchsorted(union_rows, iv)
        va_keys = meta_df.select("symbol", "date", "day_id")[iv]
        va_days = days[iv]
        va_raw5 = raw5[iv]

        # Score `iv` with PREVIOUS fold's frozen 5-seed A0 models (strictly out-of-sample!) for Vintage Disagreement
        pred_prev_vintage = np.full(len(iv), np.nan, dtype=np.float32)
        if prev_fold_models is not None and prev_fold_med is not None:
            xva_prev_l3 = l3_union[va_u].copy()
            for j_col in range(xva_prev_l3.shape[1]):
                bad = ~np.isfinite(xva_prev_l3[:, j_col])
                xva_prev_l3[bad, j_col] = prev_fold_med[j_col]
            xva_prev = np.hstack([xva_prev_l3, pos_union[va_u]])
            pv_list = [m.predict(xva_prev).astype(np.float32) for m in prev_fold_models]
            pred_prev_vintage = np.mean(np.vstack(pv_list), axis=0).astype(np.float32)
            ic_prev_v = float(daily_ic(va_days, pred_prev_vintage, va_raw5)["ic"].mean())
            print(f"  [Vintage] fold{prev_fold_year} scored on {fold_year-1} OOS: IC={ic_prev_v:.5f}", flush=True)
            del xva_prev_l3, xva_prev

        # Fit training median & prepare current fold matrices
        xtr_l3 = l3_union[tr_u].copy()
        xva_l3 = l3_union[va_u].copy()
        cur_med = impute(xtr_l3, xva_l3, np.empty((0, xtr_l3.shape[1]), dtype=np.float32))
        xtr = np.hstack([xtr_l3, pos_union[tr_u]])
        xva = np.hstack([xva_l3, pos_union[va_u]])
        del xtr_l3, xva_l3, l3_union, pos_union
        gc.collect()

        # Train 5-seed A0 (exact Module A recipe, CPU n_jobs=6) -> gives A0 pred + Measure (b) seed_std + vintage models!
        cur_models: list[Any] = []
        seed_preds: list[np.ndarray] = []
        for seed in SEEDS:
            mod = LGBMRegressor(
                **hp,
                n_estimators=MAX_TREES,
                learning_rate=0.05,
                colsample_bytree=0.7,
                reg_lambda=10.0,
                verbosity=-1,
                n_jobs=N_JOBS_CPU,
                random_state=seed,
                device_type="cpu",
                deterministic=True,
                force_col_wise=True,
                objective="regression",
            )
            mod.fit(
                xtr, rank5[it_a0],
                eval_set=[(xva, rank5[iv])],
                eval_metric="l2",
                callbacks=[early_stopping(PATIENCE, first_metric_only=True, verbose=False), log_evaluation(0)],
            )
            seed_preds.append(mod.predict(xva).astype(np.float32))
            cur_models.append(mod)

        seed_mat = np.vstack(seed_preds)
        pred_a0 = np.mean(seed_mat, axis=0).astype(np.float32)
        seed_std = np.std(seed_mat, axis=0, ddof=1).astype(np.float32)

        # Verify A0 reproduction gate against frozen C1_POS
        froz = pl.read_parquet(IMG_PRED_DIR / f"fold{fold_year}_POS.parquet")
        assert froz["symbol"].equals(va_keys["symbol"]) and froz["date"].equals(va_keys["date"])
        ic_froz = float(daily_ic(va_days, froz["prediction"].to_numpy(), va_raw5)["ic"].mean())
        ic_a0 = float(daily_ic(va_days, pred_a0, va_raw5)["ic"].mean())
        diff_ic = abs(ic_a0 - ic_froz)
        assert diff_ic <= 0.005, f"A0 repro gate failed on fold {fold_year}: {ic_a0:.5f} vs {ic_froz:.5f}"
        repro_gate.append({"fold": fold_year, "val_year": fold_year - 1, "ic_frozen": ic_froz, "ic_a0": ic_a0, "abs_diff": diff_ic})
        print(f"  [A0 Repro fold={fold_year}] frozen={ic_froz:.5f}, A0={ic_a0:.5f} (|Δ|={diff_ic:.5f}) PASS | seed_std mean={float(np.mean(seed_std)):.5f}", flush=True)

        # Measure (c): Single |residual| head predicting log(|hold_resid5 - y_hat_ret_oof| + 1e-4)
        oof_a0 = _fit_purged_oof_a0_for_absres(xtr, days[it_a0], rank5[it_a0], hp)
        ok_oof = np.isfinite(oof_a0) & np.isfinite(raw5[it_a0])
        # Linear calibration of rank-scale OOF prediction onto raw hold_resid5 scale strictly inside training fold
        cov_ab = float(np.cov(raw5[it_a0][ok_oof], oof_a0[ok_oof], ddof=1)[0, 1])
        var_o = float(np.var(oof_a0[ok_oof], ddof=1))
        b_cal = cov_ab / var_o if var_o > 1e-12 else 0.0
        a_cal = float(np.mean(raw5[it_a0][ok_oof]) - b_cal * np.mean(oof_a0[ok_oof]))
        y_hat_ret = np.where(ok_oof, a_cal + b_cal * oof_a0, float(np.mean(raw5[it_a0][ok_oof])))
        y_absres = np.log(np.abs(raw5[it_a0] - y_hat_ret) + EPS_ABSRES).astype(np.float32)

        pred_absres, logs_abs = _fit_absres_head_5seed(xtr, days[it_a0], y_absres, xva, hp)
        print(f"  [|Res| Head fold={fold_year}] cal slope={b_cal:.3f}, best_iters={[l['best_iter'] for l in logs_abs]}", flush=True)

        # Compute within-day |rank(fold_{Y-1}) - rank(fold_Y)| for vintage disagreement
        u_vintage = np.full(len(iv), np.nan, dtype=np.float32)
        if np.any(np.isfinite(pred_prev_vintage)):
            rk_cur = cross_rank(va_days, pred_a0, np.ones(len(iv), dtype=bool))
            rk_prv = cross_rank(va_days, pred_prev_vintage, np.isfinite(pred_prev_vintage))
            u_vintage = np.abs(rk_prv - rk_cur).astype(np.float32)

        fold_frames.append(
            va_keys.with_columns(
                pl.Series("score", froz["prediction"].to_numpy().astype(np.float32)),
                pl.Series("pred_a0", pred_a0),
                pl.Series("pred_prev_vintage", pred_prev_vintage),
                pl.Series("u_vintage_all", u_vintage),
                pl.Series("u_vintage_2024", u_vintage if fold_year == 2025 else np.full(len(iv), np.nan, dtype=np.float32)),
                pl.Series("u_absres", pred_absres),
                pl.Series("u_seedstd", seed_std),
            )
        )

        prev_fold_models = cur_models
        prev_fold_med = cur_med
        prev_fold_year = fold_year
        del xtr, xva, meta_df
        gc.collect()
        check_memory_headroom(f"conf_c1_fold_{fold_year}")

    del pos_dense, prev_fold_models
    gc.collect()

    out_df = pl.concat(fold_frames, how="vertical").sort(["date", "symbol"])
    assert_max_date_le_2024(out_df, "conf_c1_step0_preds_out")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_df.write_parquet(STEP0_PREDS_PATH)
    print(f"[CONF-C1] Saved {len(out_df)} Step-0 prediction rows in {time.perf_counter()-t_start:.1f}s.", flush=True)
    return out_df, {"reused_cache": False, "repro_gate": repro_gate, "train_seconds": round(time.perf_counter() - t_start, 2)}


# ---------------------------------------------------------------------------
# 4. T1 5x3 Double Sort Inside D10 (Cost-Free H=5 Overlapping Sleeves) & Pre-Test MDE80
# ---------------------------------------------------------------------------

def build_daily_o2o_return_matrix(
    prepared: tuple[pd.DatetimeIndex, dict[str, int], dict[str, np.ndarray]],
) -> tuple[pd.DatetimeIndex, dict[str, int], np.ndarray]:
    """Exact daily 1-day open-to-open return matrix `r_o2o[d, s] = adj_open[d+1, s] / adj_open[d, s] - 1`
    requiring valid non-suspect positive open & amount on both days (zero interpolation)."""
    dates, sid, a = prepared
    op = a["open"].astype(np.float64)
    fac = a["factor"].astype(np.float64)
    amt = a["amount"].astype(np.float64)
    susp = a["suspect_action"] == 1
    adj_op = op * fac
    ok = np.isfinite(adj_op) & (adj_op > 0.0) & np.isfinite(amt) & (amt > 0.0) & (~susp)

    T, S = adj_op.shape
    r_o2o = np.full((T, S), np.nan, dtype=np.float64)
    both = ok[:-1] & ok[1:]
    with np.errstate(divide="ignore", invalid="ignore"):
        r_o2o[:-1] = np.where(both, adj_op[1:] / adj_op[:-1] - 1.0, np.nan)
    return dates, sid, r_o2o


def evaluate_t1_double_sort_h5(
    df_scored: pd.DataFrame,
    dates_mkt: pd.DatetimeIndex,
    sid: dict[str, int],
    r_o2o: np.ndarray,
    width_col: str | None,
    *,
    random_rng: np.random.Generator | None = None,
    h_hold: int = 5,
) -> pd.DataFrame:
    """5x3 double sort inside D10 (top 10% by `score`): 5 score quintiles x 3 width terciles
    (`Narrow`, `Mid`, `Wide`), evaluated via exact cost-free H=5 overlapping open-to-open sleeves.

    If `width_col is None`, splits each score quintile into 3 random terciles (for pre-test MDE80).
    Returns daily DataFrame `[date, r_narrow, r_wide, r_ew, diff_bp, log_diff]`.
    """
    date_to_i = {d.normalize(): idx for idx, d in enumerate(dates_mkt)}
    # For each signal day s_idx, store list of 5 (narrow_cols, wide_cols) + universe cols
    day_baskets: dict[int, tuple[list[tuple[np.ndarray, np.ndarray]], np.ndarray]] = {}

    for d_val, grp in df_scored.groupby("date", sort=True):
        d_ts = pd.Timestamp(d_val).normalize()
        if d_ts not in date_to_i:
            continue
        s_idx = date_to_i[d_ts]
        scores = grp["score"].to_numpy(dtype=np.float64)
        syms = grp["symbol"].to_numpy()
        w_vals = grp[width_col].to_numpy(dtype=np.float64) if width_col is not None else np.zeros(len(scores))

        ok = np.isfinite(scores) & (np.isfinite(w_vals) if width_col is not None else True)
        if int(ok.sum()) < 150:
            continue
        sc_ok = scores[ok]
        sy_ok = syms[ok]
        w_ok = w_vals[ok]
        cols_ok = np.array([sid.get(s, -1) for s in sy_ok], dtype=np.int32)
        in_mkt = cols_ok >= 0
        sc_ok, w_ok, cols_ok = sc_ok[in_mkt], w_ok[in_mkt], cols_ok[in_mkt]
        if len(cols_ok) < 150:
            continue

        # Top decile (D10) sorted ascending by score so 5 score quintiles are contiguous slices
        n_all = len(cols_ok)
        n_d10 = max(30, int(round(0.10 * n_all)))
        top_ord = np.argsort(sc_ok, kind="mergesort")[-n_d10:]
        d10_cols = cols_ok[top_ord]
        d10_w = w_ok[top_ord]

        bins_5 = np.array_split(np.arange(n_d10), 5)
        sub_pairs: list[tuple[np.ndarray, np.ndarray]] = []
        for b_idx in bins_5:
            if len(b_idx) < 3:
                continue
            b_cols = d10_cols[b_idx]
            if width_col is None:
                assert random_rng is not None
                perm = random_rng.permutation(len(b_idx))
                tercs = np.array_split(perm, 3)
            else:
                ord_w = np.argsort(d10_w[b_idx], kind="mergesort")
                tercs = np.array_split(ord_w, 3)
            sub_pairs.append((b_cols[tercs[0]], b_cols[tercs[2]]))  # (Narrow, Wide)
        if len(sub_pairs) == 5:
            day_baskets[s_idx] = (sub_pairs, cols_ok)

    if not day_baskets:
        return pd.DataFrame()

    min_s = min(day_baskets)
    max_s = max(day_baskets)
    T = len(dates_mkt)
    rows: list[dict[str, Any]] = []

    # Trading day `d` earns `r_o2o[d]` (open[d] -> open[d+1]) for cohorts entered on signal days s = d-1 .. d-h_hold
    for d in range(min_s + 1, min(max_s + h_hold + 1, T - 1)):
        r_d = r_o2o[d]
        coh_nar: list[float] = []
        coh_wid: list[float] = []
        coh_ew: list[float] = []
        for k in range(1, h_hold + 1):
            s_i = d - k
            if s_i not in day_baskets:
                continue
            sub_pairs, univ_cols = day_baskets[s_i]
            bin_n = []
            bin_w = []
            for cn, cw in sub_pairs:
                rn = r_d[cn]
                rw = r_d[cw]
                vn = rn[np.isfinite(rn)]
                vw = rw[np.isfinite(rw)]
                if len(vn) > 0 and len(vw) > 0:
                    bin_n.append(float(np.mean(vn)))
                    bin_w.append(float(np.mean(vw)))
            if len(bin_n) == 5:
                coh_nar.append(float(np.mean(bin_n)))
                coh_wid.append(float(np.mean(bin_w)))
                ru = r_d[univ_cols]
                vu = ru[np.isfinite(ru)]
                if len(vu) > 0:
                    coh_ew.append(float(np.mean(vu)))
        if coh_nar:
            rn_day = float(np.mean(coh_nar))
            rw_day = float(np.mean(coh_wid))
            rew_day = float(np.mean(coh_ew)) if coh_ew else float("nan")
            rows.append(
                {
                    "date": dates_mkt[d],
                    "r_narrow": rn_day,
                    "r_wide": rw_day,
                    "r_ew": rew_day,
                    "narrow_ex_bp": (rn_day - rew_day) * 1e4 if np.isfinite(rew_day) else np.nan,
                    "wide_ex_bp": (rw_day - rew_day) * 1e4 if np.isfinite(rew_day) else np.nan,
                    "diff_bp": (rn_day - rw_day) * 1e4,
                    "log_diff": math.log1p(rn_day) - math.log1p(rw_day),
                }
            )
    return pd.DataFrame(rows)


def estimate_pretest_mde80(
    df_scored: pd.DataFrame,
    dates_mkt: pd.DatetimeIndex,
    sid: dict[str, int],
    r_o2o: np.ndarray,
    *,
    n_reps: int = N_MDE_PLACEBO,
    seed: int = SEED_CONF_C1,
    h_hold: int = 5,
) -> dict[str, Any]:
    """Fast pre-test power calculation: B=200 random tercile placebo splits inside D10 x 5 score quintiles.
    Pre-extracts each day's 5 D10 score quintiles once for 200x faster identical sampling."""
    rng = np.random.default_rng(seed)
    date_to_i = {d.normalize(): idx for idx, d in enumerate(dates_mkt)}
    # Pre-extract per signal day: list of 5 numpy int32 arrays (one per D10 score quintile)
    d10_bins_by_s: dict[int, list[np.ndarray]] = {}
    for d_val, grp in df_scored.groupby("date", sort=True):
        d_ts = pd.Timestamp(d_val).normalize()
        if d_ts not in date_to_i:
            continue
        sc = grp["score"].to_numpy(dtype=np.float64)
        sy = grp["symbol"].to_numpy()
        ok = np.isfinite(sc)
        if int(ok.sum()) < 150:
            continue
        cols = np.array([sid.get(s, -1) for s in sy[ok]], dtype=np.int32)
        in_m = cols >= 0
        sc_ok, cols_ok = sc[ok][in_m], cols[in_m]
        if len(cols_ok) < 150:
            continue
        n_d10 = max(30, int(round(0.10 * len(cols_ok))))
        top_ord = np.argsort(sc_ok, kind="mergesort")[-n_d10:]
        d10_cols = cols_ok[top_ord]
        bins = [d10_cols[b_idx] for b_idx in np.array_split(np.arange(n_d10), 5)]
        if len(bins) == 5 and all(len(b) >= 3 for b in bins):
            d10_bins_by_s[date_to_i[d_ts]] = bins

    if not d10_bins_by_s:
        empty = {"median_se_bp": float("nan"), "mde80_bp": float("nan"), "descriptive_only": True}
        return {"n_reps": n_reps, "full_2022_2024": empty, "ex_ep_2022_2024": empty, "full_2024": empty, "ex_ep_2024": empty}

    min_s, max_s = min(d10_bins_by_s), max(d10_bins_by_s)
    T = len(dates_mkt)
    eval_days = [d for d in range(min_s + 1, min(max_s + h_hold + 1, T - 1)) if any((d - k) in d10_bins_by_s for k in range(1, h_hold + 1))]
    eval_dts = pd.DatetimeIndex([dates_mkt[d] for d in eval_days])
    masks = get_lens_masks(eval_dts)
    m_ex = masks["ex_2024_09_11"]
    m_24 = masks["2024"]
    m_24_ex = m_24 & m_ex

    ses_full: list[float] = []
    ses_exep: list[float] = []
    ses_2024: list[float] = []
    ses_2024_exep: list[float] = []

    for _ in range(n_reps):
        day_pairs: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}
        for s_i, bins in d10_bins_by_s.items():
            pairs = []
            for b_cols in bins:
                perm = rng.permutation(len(b_cols))
                tercs = np.array_split(perm, 3)
                pairs.append((b_cols[tercs[0]], b_cols[tercs[2]]))
            day_pairs[s_i] = pairs

        diffs = np.full(len(eval_days), np.nan, dtype=np.float64)
        for idx_d, d in enumerate(eval_days):
            r_d = r_o2o[d]
            c_diffs = []
            for k in range(1, h_hold + 1):
                pairs = day_pairs.get(d - k)
                if pairs is None:
                    continue
                bn, bw = [], []
                for cn, cw in pairs:
                    rn = r_d[cn]
                    rw = r_d[cw]
                    vn = rn[np.isfinite(rn)]
                    vw = rw[np.isfinite(rw)]
                    if len(vn) and len(vw):
                        bn.append(float(vn.mean()))
                        bw.append(float(vw.mean()))
                if len(bn) == 5:
                    c_diffs.append((float(np.mean(bn)) - float(np.mean(bw))) * 1e4)
            if c_diffs:
                diffs[idx_d] = float(np.mean(c_diffs))

        ok_d = np.isfinite(diffs)
        if ok_d.sum() >= 30:
            ses_full.append(float(newey_west_mean(diffs[ok_d], horizon=5)["se"]))
        ok_ex = ok_d & m_ex
        if ok_ex.sum() >= 30:
            ses_exep.append(float(newey_west_mean(diffs[ok_ex], horizon=5)["se"]))
        ok_24 = ok_d & m_24
        if ok_24.sum() >= 30:
            ses_2024.append(float(newey_west_mean(diffs[ok_24], horizon=5)["se"]))
        ok_24e = ok_d & m_24_ex
        if ok_24e.sum() >= 30:
            ses_2024_exep.append(float(newey_west_mean(diffs[ok_24e], horizon=5)["se"]))

    def _pack(se_list: list[float]) -> dict[str, float]:
        if not se_list:
            return {"median_se_bp": float("nan"), "mde80_bp": float("nan"), "descriptive_only": True}
        med_se = float(np.median(se_list))
        mde80 = 2.802 * med_se
        return {"median_se_bp": med_se, "mde80_bp": mde80, "descriptive_only": bool(mde80 > 4.0)}

    return {
        "n_reps": n_reps,
        "full_2022_2024": _pack(ses_full),
        "ex_ep_2022_2024": _pack(ses_exep),
        "full_2024": _pack(ses_2024),
        "ex_ep_2024": _pack(ses_2024_exep),
    }


def summarize_t1_df(df_t1: pd.DataFrame, *, seed: int = SEED_CONF_C1) -> dict[str, Any]:
    """Summarize daily T1 narrow - wide series across Full, ex-2024-09..11, and per year."""
    if len(df_t1) == 0:
        return {}
    masks = get_lens_masks(pd.DatetimeIndex(df_t1["date"]))
    out: dict[str, Any] = {}
    for lbl, m in [
        ("Full", masks["full"]),
        ("ex-2024-09..11", masks["ex_2024_09_11"]),
        ("2022", masks["2022"]),
        ("2023", masks["2023"]),
        ("2024", masks["2024"]),
    ]:
        if int(m.sum()) < 20:
            continue
        sub = df_t1[m]
        diff = sub["diff_bp"].to_numpy(dtype=np.float64)
        nw = newey_west_mean(diff, horizon=5)
        bt = paired_stationary_bootstrap_mean_diff(
            sub["r_narrow"].to_numpy(dtype=np.float64) * 1e4,
            sub["r_wide"].to_numpy(dtype=np.float64) * 1e4,
            mean_block=MEAN_BLOCK, n_boot=N_BOOT, seed=seed,
        )
        gn = geometric_summary(sub["r_narrow"].to_numpy(dtype=np.float64), dates=sub["date"])
        gw = geometric_summary(sub["r_wide"].to_numpy(dtype=np.float64), dates=sub["date"])
        bt_g = paired_stationary_bootstrap_mean_diff(
            np.log1p(sub["r_narrow"].to_numpy(dtype=np.float64)) * TRADING_DAYS_PER_YEAR_CN,
            np.log1p(sub["r_wide"].to_numpy(dtype=np.float64)) * TRADING_DAYS_PER_YEAR_CN,
            mean_block=MEAN_BLOCK, n_boot=N_BOOT, seed=seed + 1,
        )
        out[lbl] = {
            "days": int(len(sub)),
            "narrow_ex_bp": float(sub["narrow_ex_bp"].mean()),
            "wide_ex_bp": float(sub["wide_ex_bp"].mean()),
            "diff_bp": float(nw["mean"]),
            "hac6_se_bp": float(nw["se"]),
            "hac6_t": float(nw["t"]),
            "hac6_p": float(nw["p"]),
            "boot_p": float(bt["p_two_sided"]),
            "narrow_logg": float(gn["log_growth"]),
            "wide_logg": float(gw["log_growth"]),
            "diff_logg": float(gn["log_growth"] - gw["log_growth"]),
            "diff_logg_boot_p": float(bt_g["p_two_sided"]),
            "narrow_mdd": float(gn["mdd"]),
            "wide_mdd": float(gw["mdd"]),
        }
    return out


# ---------------------------------------------------------------------------
# 5. Mechanism Check: Incremental Prediction of Future IVOL5 & -9% Crash After HAR Controls
# ---------------------------------------------------------------------------

def run_mechanism_incremental_fm(df_scored: pd.DataFrame, w_col: str) -> dict[str, Any]:
    """Daily Fama-MacBeth OLS of `fut_ivol5` (and `fut_crash9`) on `w_hat` controlling for HAR-type
    vol (`vol5, vol20, ivol20, max5_21`) + board/ST dummies."""
    beta_iv: list[float] = []
    beta_cr: list[float] = []
    ctrl_cols = ["vol5", "vol20", "ivol20", "max5_21", "is_chinext_20", "is_star_20", "is_bse_30", "st_proxy_i"]

    for _, grp in df_scored.groupby("date", sort=True):
        w = grp[w_col].to_numpy(dtype=np.float64)
        y_iv = grp["fut_ivol5"].to_numpy(dtype=np.float64)
        y_cr = grp["fut_crash9"].to_numpy(dtype=np.float64)
        X_c = grp[ctrl_cols].to_numpy(dtype=np.float64)
        ok = np.isfinite(w) & np.isfinite(y_iv) & np.isfinite(y_cr) & np.all(np.isfinite(X_c), axis=1)
        if int(ok.sum()) < 100:
            continue
        w_s = (w[ok] - np.mean(w[ok])) / max(float(np.std(w[ok])), 1e-12)
        X_sub = X_c[ok]
        # Keep non-constant control columns
        keep = np.std(X_sub, axis=0) > 1e-12
        X = np.column_stack([np.ones(int(ok.sum())), w_s, X_sub[:, keep]])
        b_iv, *_ = np.linalg.lstsq(X, y_iv[ok] * 1e4, rcond=None)
        b_cr, *_ = np.linalg.lstsq(X, y_cr[ok] * 100.0, rcond=None)
        beta_iv.append(float(b_iv[1]))
        beta_cr.append(float(b_cr[1]))

    nw_iv = newey_west_mean(np.array(beta_iv), horizon=5) if len(beta_iv) >= 20 else {"mean": np.nan, "t": np.nan, "p": np.nan}
    nw_cr = newey_west_mean(np.array(beta_cr), horizon=5) if len(beta_cr) >= 20 else {"mean": np.nan, "t": np.nan, "p": np.nan}
    return {
        "n_days": len(beta_iv),
        "fut_ivol5_bp_per_sd": float(nw_iv["mean"]),
        "fut_ivol5_t": float(nw_iv["t"]),
        "fut_ivol5_p": float(nw_iv["p"]),
        "fut_crash9_pp_per_sd": float(nw_cr["mean"]),
        "fut_crash9_t": float(nw_cr["t"]),
        "fut_crash9_p": float(nw_cr["p"]),
    }


# ---------------------------------------------------------------------------
# 6. Penalised Books & Width Books on Exact Primary B Rules
# ---------------------------------------------------------------------------

def build_penalised_signals(
    df_scored: pd.DataFrame,
    sid: dict[str, int],
    penalty_col: str,
    lam: float,
    *,
    year_filter: int | None = None,
) -> dict[pd.Timestamp, list[int]]:
    """Build daily ranking signals `z = rank(score) - lam * rank(penalty_col)` for `run_loser_exit_ledger`."""
    sub = df_scored if year_filter is None else df_scored[pd.to_datetime(df_scored["date"]).dt.year == year_filter]
    sigs: dict[pd.Timestamp, list[int]] = {}
    for d_val, grp in sub.groupby("date", sort=True):
        sc = grp["score"].to_numpy(dtype=np.float64)
        pn = grp[penalty_col].to_numpy(dtype=np.float64)
        syms = grp["symbol"].to_numpy()
        ok = np.isfinite(sc)
        if int(ok.sum()) < 50:
            continue
        rk_s = _pct_rank_centered(sc[ok])
        rk_p = _pct_rank_centered(pn[ok])
        z = rk_s - float(lam) * rk_p
        # Sort descending by z, tie-break symbol ascending
        sy_ok = syms[ok]
        order = sorted(range(len(z)), key=lambda k: (-float(z[k]), str(sy_ok[k])))
        ts = pd.Timestamp(d_val)
        sigs[ts] = [sid[str(sy_ok[k])] for k in order if str(sy_ok[k]) in sid]
    return sigs


def _book_metrics_window(df_daily: pd.DataFrame) -> dict[str, Any]:
    """Summarize ledger daily output across Full, ex-2024-09..11, and per year with fixed 242-day helper."""
    df = df_daily.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    masks = get_lens_masks(pd.DatetimeIndex(df["date"]))
    out: dict[str, Any] = {}
    for lbl, m in [
        ("Full", masks["full"]),
        ("ex-2024-09..11", masks["ex_2024_09_11"]),
        ("2022", masks["2022"]),
        ("2023", masks["2023"]),
        ("2024", masks["2024"]),
    ]:
        if int(m.sum()) < 20:
            continue
        sub = df[m]
        g = geometric_summary(sub["return_"].to_numpy(dtype=np.float64), dates=sub["date"])
        prev_n = sub["nav"].shift(1, fill_value=float(sub["nav"].iloc[0] / (1.0 + sub["return_"].iloc[0]))).replace(0.0, np.nan)
        to_242 = float((0.5 * sub["turnover_notional"] / prev_n).mean() * TRADING_DAYS_PER_YEAR_CN)
        out[lbl] = {
            "days": int(g["days"]),
            "cagr": float(g["cumulative"] if lbl in ("2022", "2023", "2024") else g["cagr"]),
            "cagr_cal": float(g["cagr_cal"]),
            "log_growth": float(g["log_growth"]),
            "mdd": float(g["mdd"]),
            "calmar": float(g["calmar"]),
            "sharpe": float(g["sharpe"]),
            "ann_to_242": to_242,
        }
    return out


# ---------------------------------------------------------------------------
# 7. Main C1 Step-0 Entry Point
# ---------------------------------------------------------------------------

def run_c1_step0(*, reuse_preds: bool = True) -> dict[str, Any]:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    prereg_sha = sha256_file(PREREG_PATH)
    print(f"[CONF-C1] PREREG sha256: {prereg_sha}", flush=True)

    # 1. Generate/load Step-0 uncertainty predictions for measures (a), (c), (b)
    preds_pl, train_meta = generate_step0_predictions(reuse_cache=reuse_preds)

    # 2. Load panel strictly <= 2024-12-31 for causal risk controls & B market ledger
    panel_cols = [
        "date", "symbol", "day_id", "open", "high", "low", "close", "factor",
        "ret1", "vol20", "size_proxy", "amount", "prev_close", "suspect_action",
        "is_bse", "st_proxy", "ipo_age_days",
    ]
    panel_full = load_truncated_panel(use_cache=True, columns=panel_cols)
    assert_max_date_le_2024(panel_full, "conf_c1_panel")
    work_risk = trim_panel_to_work_window(panel_full, dt.date(2021, 10, 1))
    risk_pl = compute_causal_risk_controls(work_risk)
    work_mkt = trim_panel_to_work_window(panel_full, dt.date(2021, 11, 1))
    prepared = prepare_market(work_mkt)
    dates_mkt, sid, _ = prepared
    _, _, r_o2o = build_daily_o2o_return_matrix(prepared)
    del panel_full, work_risk, work_mkt
    gc.collect()

    # Join Step-0 predictions with causal risk controls
    joined_pl = preds_pl.join(risk_pl, on=["date", "symbol", "day_id"], how="inner")
    assert_max_date_le_2024(joined_pl, "conf_c1_joined")
    df_joined = joined_pl.to_pandas()
    df_joined["date"] = pd.to_datetime(df_joined["date"])
    del preds_pl, risk_pl, joined_pl
    gc.collect()

    raw_u_cols = ("u_vintage_2024", "u_vintage_all", "u_absres", "u_seedstd")
    print("[CONF-C1] Running daily cross-sectional residualisation (Full & ex-BSE separately)...", flush=True)
    df_full, r2_resid_full = add_residual_widths(df_joined, raw_u_cols, ex_bse=False)
    df_exbse, r2_resid_exbse = add_residual_widths(df_joined, raw_u_cols, ex_bse=True)
    del df_joined
    gc.collect()
    print(f"[CONF-C1] Mean daily residualisation R^2 (Full): { {k: round(v, 3) for k, v in r2_resid_full.items()} }", flush=True)

    # 3. Pre-test Power (MDE80) from B=200 random tercile splits inside D10 x 5
    print(f"[CONF-C1] Estimating pre-test MDE80 (B={N_MDE_PLACEBO} random tercile splits inside D10x5)...", flush=True)
    mde80_full = estimate_pretest_mde80(df_full, dates_mkt, sid, r_o2o, n_reps=N_MDE_PLACEBO, seed=SEED_CONF_C1)
    mde80_exbse = estimate_pretest_mde80(df_exbse, dates_mkt, sid, r_o2o, n_reps=N_MDE_PLACEBO, seed=SEED_CONF_C1 + 100)
    print(
        f"[CONF-C1] Pre-test MDE80 (Full): 22-24 ex-ep={mde80_full['ex_ep_2022_2024']['mde80_bp']:.2f} bp/d, "
        f"2024 ex-ep={mde80_full['ex_ep_2024']['mde80_bp']:.2f} bp/d",
        flush=True,
    )

    # 4. T1 5x3 Double Sort & Mechanism Check in Synthesis Order: (a) vintage, (c) |res|, (b) seed std
    measure_specs = [
        ("a_vintage_2024", "w_u_vintage_2024", "Vintage Disagreement (2024, Frozen Primary)", 2024),
        ("a_vintage_23_24", "w_u_vintage_all", "Vintage Disagreement (2023–2024 Bonus)", None),
        ("c_absres", "w_u_absres", "Single |Residual| Head (2022–2024)", None),
        ("b_seedstd", "w_u_seedstd", "5-Seed A0 Disagreement (2022–2024)", None),
    ]
    t1_results: dict[str, Any] = {}
    mech_results: dict[str, Any] = {}
    for m_key, w_col, m_label, _ in measure_specs:
        t1_f = evaluate_t1_double_sort_h5(df_full, dates_mkt, sid, r_o2o, width_col=w_col)
        t1_b = evaluate_t1_double_sort_h5(df_exbse, dates_mkt, sid, r_o2o, width_col=w_col)
        t1_results[m_key] = {
            "label": m_label,
            "full": summarize_t1_df(t1_f, seed=SEED_CONF_C1 + 10),
            "ex_bse": summarize_t1_df(t1_b, seed=SEED_CONF_C1 + 20),
        }
        mech_results[m_key] = run_mechanism_incremental_fm(df_full, w_col)
        s_main = t1_results[m_key]["full"].get("ex-2024-09..11", {})
        print(
            f"[CONF-C1] T1 {m_key} (ex-ep): Δ={s_main.get('diff_bp', np.nan):+.2f} bp/d "
            f"(HAC6 t={s_main.get('hac6_t', np.nan):+.2f}, boot p={s_main.get('boot_p', np.nan):.4f}), "
            f"ΔLogG={s_main.get('diff_logg', np.nan)*100:+.2f}% | Mech fut_ivol5 t={mech_results[m_key]['fut_ivol5_t']:+.2f}",
            flush=True,
        )

    # Free O2O matrix and shrink DataFrames to lean float32/int32 columns before running B ledgers
    del r_o2o
    keep_b_cols = ["date", "symbol", "score", "vol20", "ivol20", "max5_21", "w_u_vintage_2024", "w_u_absres", "w_u_seedstd"]
    df_full = df_full[keep_b_cols].copy()
    df_exbse = df_exbse[keep_b_cols].copy()
    for c_f32 in keep_b_cols[2:]:
        df_full[c_f32] = df_full[c_f32].astype(np.float32)
        df_exbse[c_f32] = df_exbse[c_f32].astype(np.float32)
    gc.collect()
    print(f"[CONF-C1] Post-T1 cleanup RSS={tree_rss_gib():.2f} GiB", flush=True)

    # 5. Primary B + 9 Risk-Penalty Books + Width Books (on exact Primary B rules!)
    print("[CONF-C1] Running Primary B, 9 risk-penalty books, and step-0 width books on B rules...", flush=True)
    pol_b = LoserExitPolicy(m=100, h=5, exit_mode="percentile", exit_q=0.30, capital=1e6)

    def _run_pair(col_p: str, lam: float, yr_f: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
        sf = build_penalised_signals(df_full, sid, col_p, lam, year_filter=yr_f)
        df_f, _, _ = run_loser_exit_ledger(None, None, pol_b, prepared=prepared, precomputed_signals=sf)
        del sf
        sb = build_penalised_signals(df_exbse, sid, col_p, lam, year_filter=yr_f)
        df_b, _, _ = run_loser_exit_ledger(None, None, pol_b, prepared=prepared, precomputed_signals=sb)
        del sb
        gc.collect()
        return df_f, df_b

    # Primary B (Full 2022-2024, ex-BSE 2022-2024, and 2024-only start for fair Vintage 2024 comparison!)
    d_b_full, d_b_exbse = _run_pair("vol20", 0.0, None)
    d_b_2024, d_b_2024_exbse = _run_pair("vol20", 0.0, 2024)

    books_22_24: dict[str, dict[str, Any]] = {
        "Primary_B": {"full": _book_metrics_window(d_b_full), "ex_bse": _book_metrics_window(d_b_exbse)}
    }
    books_2024: dict[str, dict[str, Any]] = {
        "Primary_B_2024": {"full": _book_metrics_window(d_b_2024), "ex_bse": _book_metrics_window(d_b_2024_exbse)}
    }

    # Save daily returns of Primary B and best controls for report opening table
    daily_returns_store: dict[str, pd.DataFrame] = {
        "Primary_B_full": d_b_full[["date", "nav", "return_", "turnover_notional"]].copy(),
        "Primary_B_exbse": d_b_exbse[["date", "nav", "return_", "turnover_notional"]].copy(),
    }

    # 9 Risk-Penalty Books (both 2022-2024 and 2024-start!)
    for r_col in RISK_CONTROL_COLS:
        for lam in PENALTY_LAMBDAS:
            k_name = f"RiskPen_{r_col}_lam{lam:g}"
            df_f, df_b = _run_pair(r_col, lam, None)
            books_22_24[k_name] = {"full": _book_metrics_window(df_f), "ex_bse": _book_metrics_window(df_b)}
            daily_returns_store[f"{k_name}_full"] = df_f[["date", "nav", "return_", "turnover_notional"]].copy()
            daily_returns_store[f"{k_name}_exbse"] = df_b[["date", "nav", "return_", "turnover_notional"]].copy()

            df_f24, df_b24 = _run_pair(r_col, lam, 2024)
            books_2024[f"{k_name}_2024"] = {"full": _book_metrics_window(df_f24), "ex_bse": _book_metrics_window(df_b24)}

    # Width Books on exact Primary B rules for (a) vintage 2024, (c) |res| 2022-2024, (b) seed_std 2022-2024
    for lam in PENALTY_LAMBDAS:
        ka = f"Width_a_vintage_lam{lam:g}_2024"
        dfa, dba = _run_pair("w_u_vintage_2024", lam, 2024)
        books_2024[ka] = {"full": _book_metrics_window(dfa), "ex_bse": _book_metrics_window(dba)}
        if lam == 1.0:
            daily_returns_store["Width_a_vintage_lam1_2024_full"] = dfa[["date", "nav", "return_", "turnover_notional"]].copy()
            daily_returns_store["Width_a_vintage_lam1_2024_exbse"] = dba[["date", "nav", "return_", "turnover_notional"]].copy()

        for m_short, w_col in [("c_absres", "w_u_absres"), ("b_seedstd", "w_u_seedstd")]:
            km = f"Width_{m_short}_lam{lam:g}"
            dfm, dbm = _run_pair(w_col, lam, None)
            books_22_24[km] = {"full": _book_metrics_window(dfm), "ex_bse": _book_metrics_window(dbm)}
            if lam == 1.0:
                daily_returns_store[f"{km}_full"] = dfm[["date", "nav", "return_", "turnover_notional"]].copy()
                daily_returns_store[f"{km}_exbse"] = dbm[["date", "nav", "return_", "turnover_notional"]].copy()

    # Identify BEST risk-penalty book on 2022-2024 (ex-ep log-growth & Full Calmar) and on 2024
    rp_keys_22 = [k for k in books_22_24 if k.startswith("RiskPen_")]
    best_rp_22_exep = max(rp_keys_22, key=lambda k: books_22_24[k]["full"]["ex-2024-09..11"]["log_growth"])
    best_rp_22_full = max(rp_keys_22, key=lambda k: books_22_24[k]["full"]["Full"]["log_growth"])

    rp_keys_24 = [k for k in books_2024 if k.startswith("RiskPen_")]
    best_rp_24_exep = max(rp_keys_24, key=lambda k: books_2024[k]["full"]["ex-2024-09..11"]["log_growth"])
    best_rp_24_full = max(rp_keys_24, key=lambda k: books_2024[k]["full"]["Full"]["log_growth"])

    # Evaluate Step-0 Quantile Gate:
    # Some measure in (a)-(c) must show T1 narrow-wide > 0 with p < 0.10 AND beat best risk-penalty book!
    gate_checks: dict[str, dict[str, Any]] = {}
    any_pass = False
    for m_key, b_dict, b_name_lam1, best_rp_ex, best_rp_f in [
        ("a_vintage_2024", books_2024, "Width_a_vintage_lam1_2024", best_rp_24_exep, best_rp_24_full),
        ("c_absres", books_22_24, "Width_c_absres_lam1", best_rp_22_exep, best_rp_22_full),
        ("b_seedstd", books_22_24, "Width_b_seedstd_lam1", best_rp_22_exep, best_rp_22_full),
    ]:
        t1_ex = t1_results[m_key]["full"].get("ex-2024-09..11", {})
        t1_f = t1_results[m_key]["full"].get("Full", {})
        t1_pos_p10 = bool(
            (t1_ex.get("diff_bp", -1.0) > 0.0 and min(t1_ex.get("boot_p", 1.0), t1_ex.get("hac6_p", 1.0)) < 0.10)
            or (t1_f.get("diff_bp", -1.0) > 0.0 and min(t1_f.get("boot_p", 1.0), t1_f.get("hac6_p", 1.0)) < 0.10)
        )
        # Check whether frozen lam=1 (or any lam in {0.5, 1, 2}) beats the best risk-penalty book on ex-ep log-growth & Calmar
        w_ex_g = b_dict[b_name_lam1]["full"]["ex-2024-09..11"]["log_growth"]
        w_f_g = b_dict[b_name_lam1]["full"]["Full"]["log_growth"]
        rp_ex_g = b_dict[best_rp_ex]["full"]["ex-2024-09..11"]["log_growth"]
        rp_f_g = b_dict[best_rp_f]["full"]["Full"]["log_growth"]
        beats_rp = bool((w_ex_g > rp_ex_g) and (w_f_g > rp_f_g))
        passed = bool(t1_pos_p10 and beats_rp)
        if passed:
            any_pass = True
        gate_checks[m_key] = {
            "t1_ex_diff_bp": t1_ex.get("diff_bp", float("nan")),
            "t1_ex_boot_p": t1_ex.get("boot_p", float("nan")),
            "t1_full_diff_bp": t1_f.get("diff_bp", float("nan")),
            "t1_full_boot_p": t1_f.get("boot_p", float("nan")),
            "t1_pos_p_lt_010": t1_pos_p10,
            "width_lam1_ex_logg": w_ex_g,
            "best_rp_ex_name": best_rp_ex,
            "best_rp_ex_logg": rp_ex_g,
            "width_lam1_full_logg": w_f_g,
            "best_rp_full_name": best_rp_f,
            "best_rp_full_logg": rp_f_g,
            "beats_best_risk_penalty": beats_rp,
            "pass_step0_gate": passed,
        }

    # Save selected daily return series for final REPORT opening table
    daily_save_dir = RESULTS_DIR / "c1_daily"
    daily_save_dir.mkdir(parents=True, exist_ok=True)
    for k_sav in [
        "Primary_B_full", "Primary_B_exbse",
        f"{best_rp_22_exep}_full", f"{best_rp_22_exep}_exbse",
        "Width_a_vintage_lam1_2024_full", "Width_a_vintage_lam1_2024_exbse",
        "Width_c_absres_lam1_full", "Width_c_absres_lam1_exbse",
        "Width_b_seedstd_lam1_full", "Width_b_seedstd_lam1_exbse",
    ]:
        if k_sav in daily_returns_store:
            daily_returns_store[k_sav].to_parquet(daily_save_dir / f"{k_sav}.parquet", index=False)

    elapsed = time.perf_counter() - t0
    check_memory_headroom("conf_c1_end")
    rss_now = tree_rss_gib()

    verdict_c1 = "STEP0_PASS_PROCEED_QUANTILE" if any_pass else "STEP0_FAIL_STOP_NO_QUANTILE"
    payload = {
        "prereg_sha256": prereg_sha,
        "verdict_c1_step0": verdict_c1,
        "train_meta": train_meta,
        "residualisation_mean_r2_full": r2_resid_full,
        "residualisation_mean_r2_exbse": r2_resid_exbse,
        "mde80_full": mde80_full,
        "mde80_exbse": mde80_exbse,
        "t1_results": t1_results,
        "mechanism_results": mech_results,
        "books_22_24": books_22_24,
        "books_2024": books_2024,
        "best_rp_22_exep": best_rp_22_exep,
        "best_rp_22_full": best_rp_22_full,
        "best_rp_24_exep": best_rp_24_exep,
        "best_rp_24_full": best_rp_24_full,
        "gate_checks": gate_checks,
        "elapsed_sec": round(elapsed, 2),
        "rss_gib": round(rss_now, 3),
    }
    STEP0_JSON_PATH.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    print(f"[CONF-C1] Complete in {elapsed:.1f}s | Verdict={verdict_c1} | RSS={rss_now:.2f} GiB", flush=True)
    return payload


if __name__ == "__main__":
    run_c1_step0(reuse_preds=True)
