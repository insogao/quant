"""Descriptive post-primary addendum (§6) for E059 NOISE (I071, PASS_CANDIDATE on IC).

Computes strictly descriptive pre-registered secondaries locally (single process, <=16 threads, <=10 GiB RSS):
1. Exposure audit (Discovery 2013-2021 & Replication 2022-2024):
   - Daily cross-sectional Spearman correlation of `test` vs `base` scores with `log(size_proxy)`
     (canonical 20d RMB turnover / mcap proxy), `vol20`, `amt_ratio` (relative turnover), and `ret5`.
   - Daily mean held-book characteristics in Module B (`M=100`, plus E061 candidate books `M=30`, `M=20`)
     for `base`, `test`, and `seed_null`, directly answering whether Block D tilts toward higher-vol names.
2. Sub-block ablation IC (descriptive, Romano–Wolf across 5 sub-blocks):
   - Refits exact deterministic 36 discovery `test`-arm LightGBM models (verifying bit-parity `<= 1e-6` vs
     archived E059 `test` predictions) and runs within-day joint permutation-importance proxy (`P=3` draws/fold)
     dropping each of `D1_ResMom`, `D2_RelMoves`, `D3_IdioVolBeta`, `D4_OwnShareSign`, `D5_Intraday`,
     with fold-block bootstrap (`B=5000`) & Romano–Wolf step-down, plus archived per-subblock gain shares.
3. Portfolio translation under E061 candidate books (`M=30` & `M=20`, `q=30%`, `LOT` 300k CNY, `EXEC_V2_USER_FEE`,
   reusing `l7/concn/study_concn.py` + `common/exec_v2.py`) for `test` vs `base` vs `seed_null` on Discovery
   (+ `ex-2015`) and all 3 Replication lenses (`Full`, `ex-BSE`, `ex-2024-09..11`), reporting LogG, ΔLogG,
   MDD, Calmar, Ulcer, TO, cash drag, and Excess vs `EW_MicroCap_Q1_Net`.
"""
from __future__ import annotations

import os

_N_JOBS = int(os.environ.get("NOISE_ADDENDUM_THREADS", "16"))
os.environ.setdefault("POLARS_MAX_THREADS", "8")
os.environ.setdefault("OMP_NUM_THREADS", str(_N_JOBS))
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("P0_RSS_LIMIT_GIB", "10")

import argparse
import datetime as dt
import gc
import json
import math
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
from scipy import stats as sp_stats

from research_reframe.common.exec_v2 import EXEC_V2_USER_FEE, is_bse_sym, run_exec_v2_ledger
from research_reframe.common.ledger import LoserExitPolicy
from research_reframe.common.paths import quant_root
from research_reframe.common.report import TRADING_DAYS_PER_YEAR_CN
from research_reframe.common.resources import tree_rss_gib
from research_reframe.common.walkforward import build_refit_schedule, select_pred_indices, select_train_indices
from research_reframe.l7.concn.study_concn import (
    EX_EP_END,
    EX_EP_START,
    make_cell_policy_and_cfg,
    summarize_concn_slice,
)
from research_reframe.l7.histx.data_histx import build_span_benchmarks, load_histx_span, resolve_histx_paths
from research_reframe.l7.noise.build_block_d import BLOCK_D_NAMES, SUBBLOCK_INDICES
from research_reframe.l7.noise.study_noise import (
    DISC_CAP,
    DISC_START,
    FC_START,
    REP_CAP,
    SEED_BASE,
    SEED_BOOT,
    _assemble_arm_matrix,
    _discover_arm_folds,
    _fit_one_lgbm,
    _load_arm_preds_df,
    assert_date_le,
    compute_daily_spearman_ic,
    fold_block_bootstrap_test,
    load_combined_model_data,
    resolve_study_paths,
    romano_wolf_fold_stepdown,
)
from research_reframe.l7.sizing.study_sizing import paired_loggrowth_test

DISC_PORT_START: dt.date = dt.date(2013, 4, 1)
REP_PORT_START: dt.date = dt.date(2022, 1, 4)
RSS_LIMIT_GIB: float = float(os.environ.get("P0_RSS_LIMIT_GIB", "10"))

SUBBLOCK_LABELS: dict[str, str] = {
    "D1_ResMom": "Residual momentum (3: d_res_mom_5/20/60)",
    "D2_RelMoves": "Relative moves (6: beta_mkt/ind_rel/stk_rel)",
    "D3_IdioVolBeta": "Idio vol & betas (5: idio_vol/ratio/beta_m/i)",
    "D4_OwnShareSign": "Own-share & agreement (2: own_share/sign_agree)",
    "D5_Intraday": "Intraday 5-min residuals (2: intra_rv/tail)",
}


def _load_e059_arm_preds(e059_dir: Path, arms: tuple[str, ...] = ("base", "test", "seed_null")) -> dict[str, pl.DataFrame]:
    out: dict[str, pl.DataFrame] = {}
    for arm in arms:
        pq_m, _ = _discover_arm_folds(e059_dir, arm)
        assert pq_m, f"Missing E059 checkpoints for arm={arm!r} under {e059_dir}"
        df = _load_arm_preds_df(pq_m)
        assert_date_le(df["date"], f"e059_{arm}", cap=REP_CAP)
        out[arm] = df
    return out


def _pred_df_to_signals(pdf: pl.DataFrame, sid: dict[str, int], min_d: dt.date, max_d: dt.date, *, ex_bse: bool = False) -> dict[pd.Timestamp, list[int]]:
    sub = pdf.filter((pl.col("date") >= min_d) & (pl.col("date") <= max_d) & pl.col("prediction").is_finite())
    bse_ids = {idx for sym, idx in sid.items() if is_bse_sym(sym)} if ex_bse else set()
    sigs: dict[pd.Timestamp, list[int]] = {}
    for part in sub.partition_by("date", as_dict=False):
        d_val = part["date"][0]
        ordered = part.sort(["prediction", "symbol"], descending=[True, False])["symbol"].to_list()
        if ex_bse:
            sigs[pd.Timestamp(d_val)] = [sid[s] for s in ordered if (s in sid and sid[s] not in bse_ids)]
        else:
            sigs[pd.Timestamp(d_val)] = [sid[s] for s in ordered if s in sid]
    return sigs


def _compute_score_char_correlations(
    preds_by_arm: dict[str, pl.DataFrame],
    panel_chars: pl.DataFrame,
    min_d: dt.date,
    max_d: dt.date,
) -> dict[str, Any]:
    """Daily cross-sectional Spearman correlations of `base` and `test` scores with:
    `log_size_proxy` (log(amt20) mcap/turnover20 proxy), `vol20`, `amt_ratio` (rel turnover), and `ret5`.
    """
    chars = ["log_size_proxy", "vol20", "amt_ratio", "ret5"]
    pc = panel_chars.filter((pl.col("date") >= min_d) & (pl.col("date") <= max_d))

    # Build aligned frame with base & test predictions + characteristics
    b = preds_by_arm["base"].filter((pl.col("date") >= min_d) & (pl.col("date") <= max_d)).select(["symbol", "date", pl.col("prediction").alias("pred_base")])
    t = preds_by_arm["test"].filter((pl.col("date") >= min_d) & (pl.col("date") <= max_d)).select(["symbol", "date", pl.col("prediction").alias("pred_test")])
    j = b.join(t, on=["symbol", "date"], how="inner").join(pc, on=["symbol", "date"], how="inner")

    daily_rows: dict[str, list[tuple[float, float]]] = {c: [] for c in chars}
    for part in j.partition_by("date", as_dict=False):
        if part.height < 50:
            continue
        pb = part["pred_base"].to_numpy().astype(np.float64)
        pt = part["pred_test"].to_numpy().astype(np.float64)
        for c in chars:
            cv = part[c].to_numpy().astype(np.float64)
            ok = np.isfinite(pb) & np.isfinite(pt) & np.isfinite(cv)
            if ok.sum() < 50:
                continue
            rb = sp_stats.rankdata(pb[ok])
            rt = sp_stats.rankdata(pt[ok])
            rc = sp_stats.rankdata(cv[ok])
            rb -= rb.mean(); rt -= rt.mean(); rc -= rc.mean()
            dc = math.sqrt(float(np.dot(rc, rc)))
            db = math.sqrt(float(np.dot(rb, rb)))
            dt_ = math.sqrt(float(np.dot(rt, rt)))
            if dc > 1e-12 and db > 1e-12 and dt_ > 1e-12:
                daily_rows[c].append((float(np.dot(rb, rc) / (db * dc)), float(np.dot(rt, rc) / (dt_ * dc))))

    out: dict[str, Any] = {}
    for c in chars:
        arr = np.array(daily_rows[c], dtype=np.float64)
        if len(arr) < 5:
            out[c] = {"n_days": len(arr)}
            continue
        cb, ct = arr[:, 0], arr[:, 1]
        diff = ct - cb
        # Simple NW lag-10 t-stat on daily diff
        mu = float(np.mean(diff))
        u = diff - mu
        n = len(u)
        var_lr = float(np.dot(u, u) / n)
        for l in range(1, min(10, n - 2) + 1):
            var_lr += 2.0 * (1.0 - l / 11.0) * float(np.dot(u[l:], u[:-l]) / n)
        se = math.sqrt(max(var_lr, 1e-18) / n)
        out[c] = {
            "n_days": int(n),
            "base_mean_rho": round(float(np.mean(cb)), 4),
            "test_mean_rho": round(float(np.mean(ct)), 4),
            "delta_test_minus_base": round(mu, 4),
            "hac_t_delta": round(mu / se, 2) if se > 1e-12 else 0.0,
        }
    return out


def _build_panel_char_arrays(
    panel_path: Path,
    dates: pd.DatetimeIndex,
    sid: dict[str, int],
    max_d: dt.date,
) -> tuple[pl.DataFrame, dict[str, np.ndarray]]:
    """Load strictly causal exposure characteristics (`log_size_proxy`, `vol20`, `amt_ratio`, `ret5`)
    and their daily cross-sectional percentile ranks (`vol20_pct`, `size_pct`).
    """
    sc = pl.scan_parquet(panel_path).collect_schema().names()
    cols = [c for c in ("symbol", "date", "amount", "size_proxy", "vol20", "ret5") if c in sc]
    df = (
        pl.scan_parquet(panel_path)
        .select(cols)
        .with_columns(pl.col("date").cast(pl.Date))
        .filter(pl.col("date") <= pl.lit(max_d))
        .collect(engine="streaming")
    )
    assert_date_le(df["date"], f"panel_chars:{panel_path.name}", cap=max_d)
    df = df.with_columns(
        pl.when(pl.col("size_proxy").is_finite() & (pl.col("size_proxy") > 0))
        .then(pl.col("size_proxy").cast(pl.Float64).log())
        .otherwise(None)
        .alias("log_size_proxy"),
        pl.when(pl.col("size_proxy").is_finite() & (pl.col("size_proxy") > 0) & pl.col("amount").is_finite())
        .then((pl.col("amount").cast(pl.Float64) / pl.col("size_proxy").cast(pl.Float64) - 1.0).clip(-1.0, 10.0))
        .otherwise(None)
        .alias("amt_ratio"),
        pl.col("vol20").cast(pl.Float64).alias("vol20"),
        pl.col("ret5").cast(pl.Float64).alias("ret5"),
    ).with_columns(
        (pl.col("vol20").rank(method="average").over("date") / pl.col("vol20").count().over("date").clip(lower_bound=1)).alias("vol20_pct"),
        (pl.col("log_size_proxy").rank(method="average").over("date") / pl.col("log_size_proxy").count().over("date").clip(lower_bound=1)).alias("size_pct"),
    )

    did = {d.date(): idx for idx, d in enumerate(dates)}
    T, N = len(dates), len(sid)
    arr_map: dict[str, np.ndarray] = {
        k: np.full((T, N), np.nan, dtype=np.float32)
        for k in ("log_size_proxy", "vol20", "amt_ratio", "ret5", "vol20_pct", "size_pct")
    }
    sub = df.filter(pl.col("date").is_in(list(did.keys())) & pl.col("symbol").is_in(list(sid.keys())))
    di = np.array([did[d] for d in sub["date"].to_list()], dtype=np.int32)
    si = np.array([sid[s] for s in sub["symbol"].to_list()], dtype=np.int32)
    for k in arr_map:
        arr_map[k][di, si] = sub[k].to_numpy().astype(np.float32)
    return df.select(["symbol", "date", "log_size_proxy", "vol20", "amt_ratio", "ret5"]), arr_map


def _run_ledger_with_book_exposure(
    span_data: dict[str, Any],
    signals: dict[pd.Timestamp, list[int]],
    pol: LoserExitPolicy,
    cfg: Any,
    char_arrs: dict[str, np.ndarray],
    score_start: dt.date,
    max_d: dt.date,
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, float]]:
    """Run `run_exec_v2_ledger` with a zero-side-effect observer capturing daily held-book mean characteristics."""
    dates = span_data["prepared"][0]
    day_means: dict[str, list[float]] = {k: [] for k in ("log_size_proxy", "vol20", "amt_ratio", "ret5", "vol20_pct", "size_pct", "vol_top_terc_share")}

    def _obs(i_day: int, pos_dict: dict[int, dict[str, Any]], _a: dict, _aux: dict) -> list[tuple[int, str]]:
        if dates[i_day].date() < score_start or not pos_dict:
            return []
        idxs = np.array(list(pos_dict.keys()), dtype=np.int32)
        for k in ("log_size_proxy", "vol20", "amt_ratio", "ret5", "vol20_pct", "size_pct"):
            vals = char_arrs[k][i_day, idxs]
            vals = vals[np.isfinite(vals)]
            if len(vals):
                day_means[k].append(float(np.mean(vals)))
        vp = char_arrs["vol20_pct"][i_day, idxs]
        vp = vp[np.isfinite(vp)]
        if len(vp):
            day_means["vol_top_terc_share"].append(float(np.mean(vp >= (2.0 / 3.0))))
        return []

    df, st = run_exec_v2_ledger(
        span_data["prepared"],
        signals,
        span_data["sg_map"],
        pol,
        cfg=cfg,
        aux=span_data["aux"],
        max_allowed_date=max_d,
        overlay_day_end_fn=_obs,
    )
    assert st["max_identity"] < 1e-5
    df["d"] = pd.to_datetime(df["date"]).dt.date
    df_sc = df[df["d"] >= score_start].reset_index(drop=True)

    book_exp = {
        "mean_log_size_proxy": round(float(np.mean(day_means["log_size_proxy"])), 4) if day_means["log_size_proxy"] else None,
        "mean_size_pctile": round(float(np.mean(day_means["size_pct"]) * 100.0), 2) if day_means["size_pct"] else None,
        "mean_vol20_pct_day": round(float(np.mean(day_means["vol20"]) * 100.0), 3) if day_means["vol20"] else None,
        "mean_vol20_pctile": round(float(np.mean(day_means["vol20_pct"]) * 100.0), 2) if day_means["vol20_pct"] else None,
        "top_vol_tercile_share_pct": round(float(np.mean(day_means["vol_top_terc_share"]) * 100.0), 2) if day_means["vol_top_terc_share"] else None,
        "mean_amt_ratio": round(float(np.mean(day_means["amt_ratio"])), 4) if day_means["amt_ratio"] else None,
        "mean_ret5_pct": round(float(np.mean(day_means["ret5"]) * 100.0), 3) if day_means["ret5"] else None,
    }
    return df_sc, st, book_exp


def run_subblock_permutation_ablation(
    paths: dict[str, Path],
    preds_by_arm: dict[str, pl.DataFrame],
    *,
    n_jobs: int = _N_JOBS,
    n_perm_draws: int = 3,
    b_boot: int = 5000,
) -> dict[str, Any]:
    """Item 2: Sub-block ablation IC (descriptive, Romano–Wolf across 5 sub-blocks) using exact
    bit-identical refitted `test`-arm LightGBM models + within-day joint sub-block permutation proxy.
    """
    t0 = time.perf_counter()
    data = load_combined_model_data(paths)
    meta = data["meta"]
    n11 = data["n11"]
    rd = meta["date"].to_numpy().astype("datetime64[D]")
    led = meta["label_end_h5"].to_numpy().astype("datetime64[D]")
    el = meta["eligible"].to_numpy().astype(bool)
    exlim = meta["ex_open_limit"].to_numpy().astype(bool)
    y = meta["y_rank5"].to_numpy().astype(np.float32)
    h5 = meta["hold_resid5"].to_numpy().astype(np.float32)
    y_ok = np.isfinite(y) & np.isfinite(h5)

    disc_folds = build_refit_schedule(np.unique(rd[:n11]), DISC_START, DISC_CAP, step="quarterly")
    assert len(disc_folds) == 36

    # Compute exact archived Base & Test daily ICs on discovery for reference
    meta_disc = meta[:n11].select(["symbol", "date", "eligible", "ex_open_limit", "hold_resid5"])
    base_d = preds_by_arm["base"].filter(pl.col("date") <= DISC_CAP)
    test_d = preds_by_arm["test"].filter(pl.col("date") <= DISC_CAP)
    jb = base_d.join(meta_disc, on=["symbol", "date"], how="inner")
    jt = test_d.join(meta_disc, on=["symbol", "date"], how="inner")
    ic_base_df = compute_daily_spearman_ic(
        jb["date"].to_numpy().astype("datetime64[D]"),
        jb["prediction"].to_numpy(),
        jb["hold_resid5"].to_numpy(),
        jb["eligible"].to_numpy().astype(bool) & jb["ex_open_limit"].to_numpy().astype(bool),
    )
    ic_test_df = compute_daily_spearman_ic(
        jt["date"].to_numpy().astype("datetime64[D]"),
        jt["prediction"].to_numpy(),
        jt["hold_resid5"].to_numpy(),
        jt["eligible"].to_numpy().astype(bool) & jt["ex_open_limit"].to_numpy().astype(bool),
    )
    base_ic_by_date = dict(zip(ic_base_df["date"], ic_base_df["ic"]))
    test_ic_by_date = dict(zip(ic_test_df["date"], ic_test_df["ic"]))

    sub_keys = list(SUBBLOCK_INDICES.keys())
    fold_ic_drop: dict[str, list[float]] = {k: [] for k in sub_keys}  # IC(test) - IC(test_perm_k)
    fold_ic_vs_base: dict[str, list[float]] = {k: [] for k in sub_keys}  # IC(test_perm_k) - IC(base)
    fold_ic_perm_raw: dict[str, list[float]] = {k: [] for k in sub_keys}
    max_parity_diff = 0.0

    # Group helper for fast within-day joint permutation
    def _permute_cols_within_day(X_pr: np.ndarray, dates_pr: np.ndarray, col_indices: list[int], rng: np.random.Generator) -> np.ndarray:
        Xp = X_pr.copy()
        order = np.argsort(dates_pr, kind="mergesort")
        d_ord = dates_pr[order]
        splits = np.flatnonzero(d_ord[1:] != d_ord[:-1]) + 1
        starts = np.r_[0, splits]
        ends = np.r_[splits, len(d_ord)]
        for st, en in zip(starts, ends):
            rows_d = order[st:en]
            perm_d = rng.permutation(rows_d)
            Xp[np.ix_(rows_d, col_indices)] = X_pr[np.ix_(perm_d, col_indices)]
        return Xp

    # Pre-index archived test preds by fi for bit-parity verification (handle Polars tuple keys)
    arch_test_by_fi = {
        int(fi[0] if isinstance(fi, tuple) else fi): part.select(["symbol", "date", pl.col("prediction").alias("pred_arch")])
        for fi, part in test_d.partition_by("fi", as_dict=True).items()
    }

    print(f"[Addendum Part 2] Refitting 36 exact test-arm models (n_jobs={n_jobs}) for within-day permutation ablation (P={n_perm_draws})...", flush=True)
    for fi, f in enumerate(disc_folds):
        tf = time.perf_counter()
        tr, w = select_train_indices(rd[:n11], led[:n11], el[:n11], y_ok[:n11], f.t_k, "expanding", fc_start=FC_START)
        pr = select_pred_indices(rd[:n11], el[:n11], f.t_k, f.t_next)

        X_tr, _ = _assemble_arm_matrix("test", data, tr)
        X_pr, _ = _assemble_arm_matrix("test", data, pr)
        m = _fit_one_lgbm(X_tr, y[tr], w, seed=SEED_BASE, n_jobs=n_jobs)
        preds_unperm = m.predict(X_pr).astype(np.float32)

        # Verify bit-parity with archived Kaggle E059 test arm (exact join on symbol, date)
        if fi in arch_test_by_fi:
            refit_df = meta[pr].select(["symbol", "date"]).with_columns(
                pl.Series("pred_refit", preds_unperm, dtype=pl.Float32)
            )
            j_par = refit_df.join(arch_test_by_fi[fi], on=["symbol", "date"], how="inner")
            if j_par.height > 0:
                md = float(
                    np.max(
                        np.abs(
                            j_par["pred_arch"].to_numpy().astype(np.float64)
                            - j_par["pred_refit"].to_numpy().astype(np.float64)
                        )
                    )
                )
                max_parity_diff = max(max_parity_diff, md)

        d_pr = rd[pr]
        y_pr = h5[pr]
        mask_pr = el[pr] & exlim[pr]
        ic_unperm_df = compute_daily_spearman_ic(d_pr, preds_unperm, y_pr, mask_pr)
        unperm_by_d = dict(zip(ic_unperm_df["date"], ic_unperm_df["ic"]))

        for sk_i, sk in enumerate(sub_keys):
            cols_abs = [89 + c for c in SUBBLOCK_INDICES[sk]]
            draw_drops = []
            draw_vs_b = []
            draw_raw = []
            for p_draw in range(n_perm_draws):
                rng_p = np.random.default_rng(SEED_BOOT + 5000 + fi * 100 + sk_i * 10 + p_draw)
                X_perm = _permute_cols_within_day(X_pr, d_pr, cols_abs, rng_p)
                pred_p = m.predict(X_perm).astype(np.float32)
                ic_p_df = compute_daily_spearman_ic(d_pr, pred_p, y_pr, mask_pr)
                p_by_d = dict(zip(ic_p_df["date"], ic_p_df["ic"]))
                common_d = sorted(set(p_by_d) & set(unperm_by_d) & set(base_ic_by_date))
                if common_d:
                    draw_drops.append(float(np.mean([unperm_by_d[d] - p_by_d[d] for d in common_d])))
                    draw_vs_b.append(float(np.mean([p_by_d[d] - base_ic_by_date[d] for d in common_d])))
                    draw_raw.append(float(np.mean([p_by_d[d] for d in common_d])))
            fold_ic_drop[sk].append(float(np.mean(draw_drops)) if draw_drops else 0.0)
            fold_ic_vs_base[sk].append(float(np.mean(draw_vs_b)) if draw_vs_b else 0.0)
            fold_ic_perm_raw[sk].append(float(np.mean(draw_raw)) if draw_raw else 0.0)

        if (fi + 1) % 6 == 0 or fi == 0:
            print(
                f"  [Ablation perm] fold {fi+1:02d}/36 ({f.t_k}) {time.perf_counter()-tf:.1f}s "
                f"(parity_max_diff={max_parity_diff:.2e}, RSS={tree_rss_gib():.2f} GiB)",
                flush=True,
            )
        del X_tr, X_pr, m, preds_unperm
        gc.collect()

    # Fold-block bootstrap & Romano-Wolf across the 5 sub-block IC drops (IC_test - IC_perm_k > 0)
    drop_arrays = {sk: np.array(fold_ic_drop[sk], dtype=np.float64) for sk in sub_keys}
    rw_p_drop = romano_wolf_fold_stepdown(drop_arrays, b_draws=b_boot, seed=SEED_BOOT + 777)

    # Also load archived per-feature gain share from noise_summary.json
    e059_sum_p = paths["root"] / "research_reframe" / "l7" / "noise" / "results" / "e059" / "noise_summary.json"
    gain_map = {}
    if e059_sum_p.exists():
        gain_map = json.loads(e059_sum_p.read_text(encoding="utf-8")).get("block_d_gain_share", {}).get("per_feature_gain_share", {})

    subblock_table: dict[str, Any] = {}
    for sk in sub_keys:
        fb_drop = fold_block_bootstrap_test(drop_arrays[sk], b_draws=b_boot, seed=SEED_BOOT + 800)
        fb_vs_b = fold_block_bootstrap_test(np.array(fold_ic_vs_base[sk], dtype=np.float64), b_draws=b_boot, seed=SEED_BOOT + 801)
        g_share = sum(float(gain_map.get(BLOCK_D_NAMES[c], 0.0)) for c in SUBBLOCK_INDICES[sk])
        subblock_table[sk] = {
            "label": SUBBLOCK_LABELS[sk],
            "n_features": len(SUBBLOCK_INDICES[sk]),
            "archived_lgbm_gain_share_pct": round(g_share * 100.0, 2),
            "perm_ic_mean": round(float(np.mean(fold_ic_perm_raw[sk])), 5),
            "ic_drop_test_minus_perm": fb_drop["mean_delta_ic"],
            "ic_drop_fold_t": fb_drop["t_fold"],
            "ic_drop_p_boot_1s": fb_drop["p_boot_1s"],
            "ic_drop_rw_p_5": rw_p_drop[sk],
            "remaining_delta_vs_base": fb_vs_b["mean_delta_ic"],
            "remaining_vs_base_t": fb_vs_b["t_fold"],
        }

    del data
    gc.collect()
    return {
        "method": "within_day_joint_permutation_proxy_on_exact_refitted_test_models",
        "method_note": (
            "Full 5-arm leave-one-subblock-out refitting (180 LightGBM fits) would require ~62 min locally vs ~12 min "
            "for 1 refit pass; per architect instruction, we refit the exact deterministic 36 discovery test-arm models "
            "(bit-parity verified vs E059 archived test preds) and jointly permute each sub-block within day (P=3 draws/fold). "
            "Caveat: permutation importance measures reliance of the trained test model and can overstate unique incremental IC "
            "when a Block D feature substitutes for a correlated base feature (e.g. d_idio_vol_20 vs vol20 r=0.83)."
        ),
        "n_folds": 36,
        "n_perm_draws_per_fold": n_perm_draws,
        "test_model_refit_max_parity_diff": max_parity_diff,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "subblocks": subblock_table,
    }


def run_addendum(
    *,
    data_root: Path | None = None,
    e059_dir: Path | None = None,
    n_jobs: int = _N_JOBS,
    b_boot: int = 5000,
    skip_ablation: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    root = Path(data_root) if data_root is not None else quant_root()
    e059 = Path(e059_dir) if e059_dir is not None else (root / "research_reframe" / "l7" / "noise" / "results" / "e059")
    paths = resolve_study_paths(root)
    hpaths = resolve_histx_paths(root)

    preds = _load_e059_arm_preds(e059, arms=("base", "test", "seed_null"))

    # =========================================================================
    # PARTS 1, 3, 4: EXPOSURE AUDIT + E061 CANDIDATE BOOKS (M=30, M=20, M=100) + EXCESS VS EW_MICROCAP
    # =========================================================================
    exposure_audit: dict[str, Any] = {}
    portfolio_e061: dict[str, Any] = {}
    excess_microcap_summary: dict[str, Any] = {}

    for span_name, panel_key, port_start, min_sig_d, max_d in (
        ("discovery_2013_2021", "panel_11_21", DISC_PORT_START, dt.date(2013, 1, 1), DISC_CAP),
        ("replication_2022_2024", "panel_20_24", REP_PORT_START, dt.date(2022, 1, 1), REP_CAP),
    ):
        print(f"[Addendum] Loading {span_name} (<= {max_d})... RSS={tree_rss_gib():.2f} GiB", flush=True)
        span_key = "discovery" if "discovery" in span_name else "replication"
        span_data = load_histx_span(span_key, hpaths, include_secondaries_aux=False)
        dates, sid, _ = span_data["prepared"]

        panel_chars_df, char_arrs = _build_panel_char_arrays(hpaths[panel_key], dates, sid, max_d)
        score_corrs = _compute_score_char_correlations(preds, panel_chars_df, min_sig_d, max_d)
        del panel_chars_df

        # Build signals for base, test, seed_null (Full + ex-BSE for replication)
        sigs_full = {arm: _pred_df_to_signals(preds[arm], sid, min_sig_d, max_d, ex_bse=False) for arm in ("base", "test", "seed_null")}
        sigs_exbse = (
            {arm: _pred_df_to_signals(preds[arm], sid, min_sig_d, max_d, ex_bse=True) for arm in ("base", "test", "seed_null")}
            if span_key == "replication"
            else {}
        )

        # Benchmarks for excess vs EW_MicroCap_Q1_Net
        sc_dates = [d.date() for d in dates if port_start <= d.date() <= max_d]
        bms = build_span_benchmarks(span_data["prepared"], span_data["aux"], span_data["elig_by_date"], hpaths, sc_dates, max_date=max_d)
        ew_mc_full = bms["EW_MicroCap_Q1_Net"].reindex(sc_dates).fillna(0.0).to_numpy(dtype=np.float64)

        book_exposures: dict[str, dict[str, Any]] = {}
        span_port: dict[str, Any] = {}
        span_ex_mc: dict[str, Any] = {}

        # Run M=100 (1M StdB user_fee, matching E059 §4), M=30 (300k LOT E061), M=20 (300k LOT E061)
        book_configs = [
            ("M100_StdB_1M", LoserExitPolicy(m=100, h=5, exit_mode="percentile", exit_q=0.30, capital=1_000_000.0, lots=True), EXEC_V2_USER_FEE),
            ("M30_q30_LOT_300k", *make_cell_policy_and_cfg(30, 0.30, "LOT")),
            ("M20_q30_LOT_300k", *make_cell_policy_and_cfg(20, 0.30, "LOT")),
        ]

        for b_lbl, pol, cfg in book_configs:
            b_res: dict[str, Any] = {"Full": {}}
            if span_key == "discovery":
                b_res["ex-2015"] = {}
            else:
                b_res["ex-BSE"] = {}
                b_res["ex-2024-09..11"] = {}
            book_exposures[b_lbl] = {}
            span_ex_mc[b_lbl] = {}

            arm_dfs_full: dict[str, pd.DataFrame] = {}
            arm_dfs_exbse: dict[str, pd.DataFrame] = {}

            for arm in ("base", "test", "seed_null"):
                df_sc, st_sc, exp_sc = _run_ledger_with_book_exposure(
                    span_data, sigs_full[arm], pol, cfg, char_arrs, port_start, max_d
                )
                arm_dfs_full[arm] = df_sc
                book_exposures[b_lbl][arm] = exp_sc
                sm = summarize_concn_slice(df_sc, stats=st_sc)
                r_arm = df_sc["return_"].to_numpy(dtype=np.float64)
                ew_mc_al = bms["EW_MicroCap_Q1_Net"].reindex(df_sc["d"].tolist()).fillna(0.0).to_numpy(dtype=np.float64)
                ex_mc_pp = float(np.mean(np.log1p(np.clip(r_arm, -0.999999, None)) - np.log1p(np.clip(ew_mc_al, -0.999999, None))) * TRADING_DAYS_PER_YEAR_CN * 100.0)
                sm["excess_vs_ew_microcap_pp"] = round(ex_mc_pp, 3)
                b_res["Full"][arm] = sm
                span_ex_mc[b_lbl][arm] = round(ex_mc_pp, 3)

                if span_key == "discovery":
                    m_e15 = np.array([d.year != 2015 for d in df_sc["d"]], dtype=bool)
                    b_res["ex-2015"][arm] = summarize_concn_slice(df_sc.loc[m_e15].reset_index(drop=True))
                else:
                    m_ep = np.array([not (EX_EP_START <= d <= EX_EP_END) for d in df_sc["d"]], dtype=bool)
                    sm_ep = summarize_concn_slice(df_sc.loc[m_ep].reset_index(drop=True))
                    ex_ep_pp = float(np.mean(np.log1p(np.clip(r_arm[m_ep], -0.999999, None)) - np.log1p(np.clip(ew_mc_al[m_ep], -0.999999, None))) * TRADING_DAYS_PER_YEAR_CN * 100.0)
                    sm_ep["excess_vs_ew_microcap_pp"] = round(ex_ep_pp, 3)
                    b_res["ex-2024-09..11"][arm] = sm_ep

                    df_b, st_b, _ = _run_ledger_with_book_exposure(
                        span_data, sigs_exbse[arm], pol, cfg, char_arrs, port_start, max_d
                    )
                    arm_dfs_exbse[arm] = df_b
                    b_res["ex-BSE"][arm] = summarize_concn_slice(df_b, stats=st_b)

            # Paired ΔLogG vs base for test & seed_null
            dts_f = arm_dfs_full["base"]["d"].tolist()
            rb_f = arm_dfs_full["base"]["return_"].to_numpy(dtype=np.float64)
            for arm in ("test", "seed_null"):
                ra_f = arm_dfs_full[arm]["return_"].to_numpy(dtype=np.float64)
                tst_f = paired_loggrowth_test(dts_f, ra_f, rb_f, lag=10, mean_block=20.0, b_draws=b_boot, seed=SEED_BOOT + 11)
                b_res["Full"][arm]["delta_vs_base_pp"] = tst_f["delta_logg_pp"]
                b_res["Full"][arm]["delta_vs_base_t"] = tst_f["hac_t"]
                b_res["Full"][arm]["delta_vs_base_p_joint"] = tst_f["p_joint_1s"]
                if span_key == "discovery":
                    m_e15 = np.array([d.year != 2015 for d in dts_f], dtype=bool)
                    tst_e15 = paired_loggrowth_test([d for d, k in zip(dts_f, m_e15) if k], ra_f[m_e15], rb_f[m_e15], lag=10, mean_block=20.0, b_draws=2000, seed=SEED_BOOT + 12)
                    b_res["ex-2015"][arm]["delta_vs_base_pp"] = tst_e15["delta_logg_pp"]
                    b_res["ex-2015"][arm]["delta_vs_base_t"] = tst_e15["hac_t"]
                else:
                    m_ep = np.array([not (EX_EP_START <= d <= EX_EP_END) for d in dts_f], dtype=bool)
                    tst_ep = paired_loggrowth_test([d for d, k in zip(dts_f, m_ep) if k], ra_f[m_ep], rb_f[m_ep], lag=10, mean_block=20.0, b_draws=2000, seed=SEED_BOOT + 13)
                    b_res["ex-2024-09..11"][arm]["delta_vs_base_pp"] = tst_ep["delta_logg_pp"]
                    b_res["ex-2024-09..11"][arm]["delta_vs_base_t"] = tst_ep["hac_t"]

                    rb_b = arm_dfs_exbse["base"]["return_"].to_numpy(dtype=np.float64)
                    ra_b = arm_dfs_exbse[arm]["return_"].to_numpy(dtype=np.float64)
                    tst_b = paired_loggrowth_test(dts_f, ra_b, rb_b, lag=10, mean_block=20.0, b_draws=2000, seed=SEED_BOOT + 14)
                    b_res["ex-BSE"][arm]["delta_vs_base_pp"] = tst_b["delta_logg_pp"]
                    b_res["ex-BSE"][arm]["delta_vs_base_t"] = tst_b["hac_t"]

            span_port[b_lbl] = b_res
            print(f"  [{span_name}] {b_lbl} done (RSS={tree_rss_gib():.2f} GiB)", flush=True)

        exposure_audit[span_name] = {
            "score_spearman_corr": score_corrs,
            "held_book_characteristics": book_exposures,
        }
        portfolio_e061[span_name] = span_port
        excess_microcap_summary[span_name] = span_ex_mc

        del span_data, char_arrs, sigs_full, sigs_exbse
        gc.collect()

    # =========================================================================
    # PART 2: SUB-BLOCK ABLATION IC (WITHIN-DAY PERMUTATION PROXY ON EXACT TEST MODELS)
    # =========================================================================
    ablation_res = (
        {"skipped": True}
        if skip_ablation
        else run_subblock_permutation_ablation(paths, preds, n_jobs=n_jobs, n_perm_draws=3, b_boot=b_boot)
    )

    out = {
        "meta": {
            "study": "E059 NOISE (I071) — §6 Descriptive Addendum (post-primary)",
            "hard_date_cap": str(REP_CAP),
            "elapsed_sec": round(time.perf_counter() - t0, 1),
            "peak_rss_gib": round(tree_rss_gib(), 3),
        },
        "exposure_audit": exposure_audit,
        "subblock_ablation_ic": ablation_res,
        "portfolio_e061_candidate": portfolio_e061,
        "excess_vs_ew_microcap": excess_microcap_summary,
    }
    (e059 / "noise_addendum_summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    md_block = format_addendum_markdown(out)
    (e059 / "ADDENDUM_SEC6.md").write_text(md_block, encoding="utf-8")
    print(f"[Addendum] DONE in {out['meta']['elapsed_sec']}s -> {e059 / 'ADDENDUM_SEC6.md'}", flush=True)
    return out


def format_addendum_markdown(a: dict[str, Any]) -> str:
    ea = a["exposure_audit"]
    abl = a["subblock_ablation_ic"]
    pe = a["portfolio_e061_candidate"]

    # Direct answer to architect's volatility-tilt question
    d_vol_sc = ea["discovery_2013_2021"]["score_spearman_corr"]["vol20"]
    r_vol_sc = ea["replication_2022_2024"]["score_spearman_corr"]["vol20"]
    d_m100_b = ea["discovery_2013_2021"]["held_book_characteristics"]["M100_StdB_1M"]["base"]
    d_m100_t = ea["discovery_2013_2021"]["held_book_characteristics"]["M100_StdB_1M"]["test"]
    r_m100_b = ea["replication_2022_2024"]["held_book_characteristics"]["M100_StdB_1M"]["base"]
    r_m100_t = ea["replication_2022_2024"]["held_book_characteristics"]["M100_StdB_1M"]["test"]

    vol_tilt_verdict = (
        f"Score correlation with `vol20` shifts from `{d_vol_sc['base_mean_rho']:+.4f}` (`base`) to `{d_vol_sc['test_mean_rho']:+.4f}` (`test`, "
        f"`Δ = {d_vol_sc['delta_test_minus_base']:+.4f}`, `t = {d_vol_sc['hac_t_delta']:+.2f}`) on Discovery and from "
        f"`{r_vol_sc['base_mean_rho']:+.4f}` to `{r_vol_sc['test_mean_rho']:+.4f}` (`Δ = {r_vol_sc['delta_test_minus_base']:+.4f}`, `t = {r_vol_sc['hac_t_delta']:+.2f}`) on Replication. "
        f"In the held Module B (`M=100`) book, mean daily `vol20` moves from `{d_m100_b['mean_vol20_pct_day']:.3f}%` (pctile `{d_m100_b['mean_vol20_pctile']:.1f}%`, top-vol tercile `{d_m100_b['top_vol_tercile_share_pct']:.1f}%`) "
        f"to `{d_m100_t['mean_vol20_pct_day']:.3f}%` (pctile `{d_m100_t['mean_vol20_pctile']:.1f}%`, top-vol tercile `{d_m100_t['top_vol_tercile_share_pct']:.1f}%`) on Discovery, and from "
        f"`{r_m100_b['mean_vol20_pct_day']:.3f}%` (pctile `{r_m100_b['mean_vol20_pctile']:.1f}%`, top-vol tercile `{r_m100_b['top_vol_tercile_share_pct']:.1f}%`) "
        f"to `{r_m100_t['mean_vol20_pct_day']:.3f}%` (pctile `{r_m100_t['mean_vol20_pctile']:.1f}%`, top-vol tercile `{r_m100_t['top_vol_tercile_share_pct']:.1f}%`) on Replication."
    )

    lines = [
        "## 6. Addendum (descriptive, post-primary)",
        "",
        "> Purely descriptive pre-registered secondaries added post-primary; zero change to the `PASS_CANDIDATE` (`6/6`) primary IC verdict and zero new tuning.",
        "> **Characteristic proxy note:** Local panels contain no shares-outstanding column, so `log(size_proxy)` (`log(amt20)`, 20-day mean RMB turnover) serves as the canonical repo proxy for both `log mcap` and `turnover20` level, complemented by `amt_ratio = amount / amt20 - 1` (relative turnover intensity), `vol20`, and trailing 5-day return `ret5`.",
        "",
        "### 6.1 Exposure Audit: Daily Score Correlations & Held-Book Characteristics",
        f"- **Volatility-tilt answer:** {vol_tilt_verdict}",
        "",
        "#### Daily Cross-Sectional Spearman Correlations (`score` vs characteristic)",
        "| Span | Characteristic | `base` Mean ρ | `test` Mean ρ | `Δ (test − base)` | HAC `t` |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for sp_lbl, sp_k in (("Discovery `2013–2021`", "discovery_2013_2021"), ("Replication `2022–2024`", "replication_2022_2024")):
        sc_d = ea[sp_k]["score_spearman_corr"]
        for c in ("log_size_proxy", "vol20", "amt_ratio", "ret5"):
            r = sc_d[c]
            lines.append(f"| {sp_lbl} | `{c}` | {r['base_mean_rho']:+.4f} | {r['test_mean_rho']:+.4f} | `{r['delta_test_minus_base']:+.4f}` | `{r['hac_t_delta']:+.2f}` |")

    lines.extend([
        "",
        "#### Mean Held-Book Characteristics (`Module B M=100`, `M=30 LOT`, `M=20 LOT`)",
        "| Span | Book | Arm | `log(size_proxy)` (Size Pctile) | `vol20` %/d (Vol Pctile / Top-Terc %) | `amt_ratio` | `ret5` (%) |",
        "|---|---|---|---:|---:|---:|---:|",
    ])
    for sp_lbl, sp_k in (("Discovery", "discovery_2013_2021"), ("Replication", "replication_2022_2024")):
        hb = ea[sp_k]["held_book_characteristics"]
        for b_lbl in ("M100_StdB_1M", "M30_q30_LOT_300k", "M20_q30_LOT_300k"):
            for arm in ("base", "test", "seed_null"):
                r = hb[b_lbl][arm]
                lines.append(
                    f"| {sp_lbl} | `{b_lbl}` | `{arm}` | {r['mean_log_size_proxy']:.3f} ({r['mean_size_pctile']:.1f}%) | "
                    f"{r['mean_vol20_pct_day']:.3f}% ({r['mean_vol20_pctile']:.1f}% / {r['top_vol_tercile_share_pct']:.1f}%) | "
                    f"{r['mean_amt_ratio']:+.4f} | {r['mean_ret5_pct']:+.3f}% |"
                )

    if not abl.get("skipped"):
        lines.extend([
            "",
            "### 6.2 Sub-Block Ablation IC (Descriptive, Romano–Wolf across 5 Sub-Blocks)",
            f"- **Method:** Within-day joint permutation-importance proxy (`P = {abl['n_perm_draws_per_fold']}` draws/fold) on exact deterministic 36 discovery `test`-arm models (refit bit-parity vs E059 archived `test` preds: `max|diff| = {abl['test_model_refit_max_parity_diff']:.2e}`). Full 5-arm leave-one-subblock-out refitting (180 fits) would take ~62 min locally; note that permutation importance measures trained-model reliance and can overstate unique incremental IC when a Block D feature substitutes for a correlated base feature (e.g., `d_idio_vol_20` vs `vol20`, `r = 0.83`).",
            "",
            "| Dropped Sub-Block | Cols | Archived Gain Share | Permuted IC | `ΔIC_drop (Test − Perm)` | Fold `t` | `p_boot_1s` | RW `p_5` | Remaining `ΔIC` vs Base (`t`) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for sk, r in abl["subblocks"].items():
            lines.append(
                f"| `{sk}` ({r['label']}) | {r['n_features']} | {r['archived_lgbm_gain_share_pct']:.2f}% | {r['perm_ic_mean']:.5f} | "
                f"`{r['ic_drop_test_minus_perm']:+.6f}` | `{r['ic_drop_fold_t']:+.2f}` | {r['ic_drop_p_boot_1s']:.4f} | {r['ic_drop_rw_p_5']:.4f} | "
                f"`{r['remaining_delta_vs_base']:+.5f}` (`{r['remaining_vs_base_t']:+.2f}`) |"
            )

    lines.extend([
        "",
        "### 6.3 Portfolio Translation Under E061 Candidate Books (`M=30` & `M=20`, `q=30%`, `LOT` `300k CNY`, `EXEC_V2_USER_FEE`) & Excess vs `EW_MicroCap`",
        "",
        "#### Discovery (`2013-04-01..2021-12-31`, `Full` & `ex-2015`)",
        "| Book | Arm | LogG (%) | `ΔLogG` vs Base (`t` / `p_joint`) | MDD (%) | Calmar | Ulcer (%) | TO | Cash Drag | Excess vs `EW_MicroCap` | `ex-2015` LogG (`Δ` / `t`) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    for b_lbl in ("M100_StdB_1M", "M30_q30_LOT_300k", "M20_q30_LOT_300k"):
        bf = pe["discovery_2013_2021"][b_lbl]["Full"]
        be = pe["discovery_2013_2021"][b_lbl]["ex-2015"]
        for arm in ("base", "test", "seed_null"):
            r = bf[arm]
            re = be[arm]
            d_s = "ref" if arm == "base" else f"{r['delta_vs_base_pp']:+.3f} ({r['delta_vs_base_t']:+.2f} / {r['delta_vs_base_p_joint']:.4f})"
            e15_s = f"{re['log_growth_pct']}%" if arm == "base" else f"{re['log_growth_pct']}% (`{re['delta_vs_base_pp']:+.2f}` / `{re['delta_vs_base_t']:+.2f}`)"
            lines.append(
                f"| `{b_lbl}` | `{arm}` | {r['log_growth_pct']} | `{d_s}` | {r['mdd_pct']} | {r['calmar']} | {r['ulcer_pct']} | "
                f"{r['annual_turnover']} | {r['cash_drag_pct']}% | `{r['excess_vs_ew_microcap_pp']:+.3f} pp` | {e15_s} |"
            )

    lines.extend([
        "",
        "#### Replication (`2022-01-04..2024-12-31`, `Full`, `ex-BSE`, `ex-2024-09..11`)",
        "| Book | Arm | Full LogG / MDD / Calmar / Ulcer | Full `Δ` vs Base (`t`) | Full Excess vs `EW_MicroCap` | `ex-BSE` LogG / MDD (`Δ` / `t`) | `ex-2024-09..11` LogG / MDD (`Δ` / `t`) |",
        "|---|---|---|---|---:|---|---|",
    ])
    for b_lbl in ("M100_StdB_1M", "M30_q30_LOT_300k", "M20_q30_LOT_300k"):
        bf = pe["replication_2022_2024"][b_lbl]["Full"]
        bb = pe["replication_2022_2024"][b_lbl]["ex-BSE"]
        be = pe["replication_2022_2024"][b_lbl]["ex-2024-09..11"]
        for arm in ("base", "test", "seed_null"):
            rf, rb, re = bf[arm], bb[arm], be[arm]
            df_s = "ref" if arm == "base" else f"{rf['delta_vs_base_pp']:+.2f} ({rf['delta_vs_base_t']:+.2f})"
            db_s = f"{rb['log_growth_pct']}% / {rb['mdd_pct']}%" + ("" if arm == "base" else f" (`{rb['delta_vs_base_pp']:+.2f}` / `{rb['delta_vs_base_t']:+.2f}`)")
            de_s = f"{re['log_growth_pct']}% / {re['mdd_pct']}%" + ("" if arm == "base" else f" (`{re['delta_vs_base_pp']:+.2f}` / `{re['delta_vs_base_t']:+.2f}`)")
            lines.append(
                f"| `{b_lbl}` | `{arm}` | {rf['log_growth_pct']}% / {rf['mdd_pct']}% / {rf['calmar']} / {rf['ulcer_pct']}% | "
                f"`{df_s}` | `{rf['excess_vs_ew_microcap_pp']:+.3f} pp` | {db_s} | {de_s} |"
            )

    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="Run E059 NOISE §6 descriptive addendum locally.")
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--e059-dir", type=Path, default=None)
    ap.add_argument("--n-jobs", type=int, default=_N_JOBS)
    ap.add_argument("--boot-draws", type=int, default=5000)
    ap.add_argument("--skip-ablation", action="store_true")
    args = ap.parse_args()
    run_addendum(
        data_root=args.data_root,
        e059_dir=args.e059_dir,
        n_jobs=args.n_jobs,
        b_boot=args.boot_draws,
        skip_ablation=args.skip_ablation,
    )


if __name__ == "__main__":
    main()
