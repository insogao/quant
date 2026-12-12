"""Portable Cloud/Local CPU runner for L7 NOISE (I071 / E059): Decomposition Features (Block D).

Spec: D:\\quant\\research_reframe\\l7_design\\L7_NOISE_SYNTHESIS_v0.2.md & PREREG_NOISE.md.
Features:
- Portable via `common/paths.py` (`QUANT_DATA_ROOT`); zero hardcoded Windows paths.
- Hard date cap <= 2024-12-31 asserted on every input, fold, prediction, and evaluation slice.
- Sharded by arm: `--arms base`, `--arms test`, `--arms seed_null`, `--arms shuffle`,
  `--arms context`, `--arms ablations` (or comma-separated list), plus `--aggregate-only`.
- Exact bit-parity with archived `L1_expanding_M_hist.parquet` on discovery folds 0..35.
- Primary m=1 inference: fold-block bootstrap (B=5000 over 36 quarterly folds) + all 6 conjunctive rules.
- Secondary (descriptive): Module B under EXEC_v2 with user fee schedule (0.85‱ no-min + transfer +
  historical stamp + decision_v3 spread/impact), canonical EXEC_v2 lens, excess vs EW_MicroCap_Q1_Net,
  context arm, sub-block ablations, exposure & correlation audit, Romano-Wolf step-down.
"""
from __future__ import annotations

import os

_DEF_THREADS = int(os.environ.get("NOISE_THREADS", os.environ.get("POLARS_MAX_THREADS", "4")))
os.environ.setdefault("POLARS_MAX_THREADS", str(_DEF_THREADS))
os.environ.setdefault("OMP_NUM_THREADS", str(_DEF_THREADS))
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import datetime as dt
import gc
import hashlib
import json
import math
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import polars as pl
from scipy import stats as sp_stats

from research_reframe.common.exec_v2 import (
    EXEC_V2_DEFAULT,
    EXEC_V2_USER_FEE,
    run_exec_v2_ledger,
)
from research_reframe.common.ledger import LoserExitPolicy
from research_reframe.common.paths import quant_root
from research_reframe.common.report import TRADING_DAYS_PER_YEAR_CN
from research_reframe.common.walkforward import (
    build_refit_schedule,
    select_pred_indices,
    select_train_indices,
)
from research_reframe.l7.noise.build_block_d import (
    BLOCK_D_NAMES,
    MKT_STATE_NAMES,
    SUBBLOCK_INDICES,
)

# Frozen L1 hyperparameters (exact match to hist_l1.py for Base bit-parity!)
L1_PARAMS: dict[str, Any] = {
    "num_leaves": 63,
    "min_child_frac": 0.001,
    "colsample_bytree": 0.7,
    "reg_lambda": 20.0,
}
L1_N_EST: int = 100
SEED_BASE: int = 20261128
SEED_NULL: int = 20261129
SEED_SHUF: int = 20261209
SEED_BOOT: int = 20261208
SHUF_CIRC_SHIFT_DAYS: int = 90  # >= 60 trading days per §2

FC_START: dt.date = dt.date(2011, 3, 1)
DISC_START: dt.date = dt.date(2013, 1, 1)
DISC_CAP: dt.date = dt.date(2021, 12, 31)
REP_CAP: dt.date = dt.date(2024, 12, 31)
EX_EP_START: dt.date = dt.date(2024, 9, 1)
EX_EP_END: dt.date = dt.date(2024, 11, 30)

PROTOCOL_SENTENCE: str = (
    "2022–2024 is used as a development set, but 44 prior results on this period were visible to the "
    "architect, so it is not a blind validation of those earlier conclusions."
)

CORE_ARMS: tuple[str, ...] = ("base", "test", "seed_null", "shuffle", "context")
REP_ARMS: tuple[str, ...] = ("base", "test", "seed_null")
ABLATION_ARMS: tuple[str, ...] = (
    "abl_D1_ResMom",
    "abl_D2_RelMoves",
    "abl_D3_IdioVolBeta",
    "abl_D4_OwnShareSign",
    "abl_D5_Intraday",
    "abl_D_plus_mkt",
)
ALL_ARMS: tuple[str, ...] = CORE_ARMS + ABLATION_ARMS


def resolve_study_paths(data_root: Path | None = None) -> dict[str, Path]:
    root = Path(data_root) if data_root is not None else quant_root()
    rf = root / "research_reframe"
    cache_dir = rf / "data" / "cache"
    panel_20_24 = cache_dir / "panel_trunc_2024-12-31_2f47f427f8ef.parquet"
    if not panel_20_24.exists() and cache_dir.exists():
        # F09 fail-closed: never fall back to arbitrary sorted(glob)[-1] (which picks stale v1 schema);
        # only accept a cached panel whose .meta.json explicitly declares schema_version v2_no_prebse.
        matched: list[Path] = []
        for cand in sorted(cache_dir.glob("panel_trunc_2024-12-31_*.parquet")):
            mp = cand.with_suffix(".meta.json")
            if mp.exists():
                try:
                    if json.loads(mp.read_text(encoding="utf-8")).get("schema_version") == "common_trunc_panel_v2_no_prebse":
                        matched.append(cand)
                except Exception:
                    pass
        if len(matched) == 1:
            panel_20_24 = matched[0]
    return {
        "root": root,
        "prereg": rf / "l7" / "noise" / "PREREG_NOISE.md",
        "meta_11_21": rf / "data" / "hist_oos" / "cache" / "meta_2011_2021.parquet",
        "x_raw_11_21": rf / "data" / "hist_oos" / "cache" / "x_raw_2011_2021.npy",
        "hist_preds": rf / "data" / "hist_oos" / "preds" / "L1_expanding_M_hist.parquet",
        "meta_20_24": rf / "l7" / "nnopt" / "cache" / "meta_2020_2024.parquet",
        "x_raw_20_24": rf / "l7" / "nnopt" / "cache" / "x_raw_2020_2024.npy",
        "x_block_d": rf / "l7" / "noise" / "cache" / "x_block_d_2011_2024.npy",
        "mkt_state": rf / "l7" / "noise" / "cache" / "mkt_state_2011_2024.parquet",
        "panel_11_21": rf / "data" / "hist_oos" / "panel_2011_2021.parquet",
        "panel_20_24": panel_20_24,
        "index_daily_dir": root / "cb_quant_db" / "data" / "parquet" / "index_daily" / "source=pytdxdata",
    }


def assert_date_le(dates: Sequence[dt.date] | np.ndarray | pl.Series, name: str, cap: dt.date = REP_CAP) -> None:
    if isinstance(dates, pl.Series):
        mx = dates.max()
    elif isinstance(dates, np.ndarray):
        if dates.size == 0:
            return
        mx_np = np.max(dates)
        mx = pd.Timestamp(mx_np).date()
    else:
        if not dates:
            return
        mx = max(dates)
    if mx is not None and mx > cap:
        raise AssertionError(f"Hard date cap violation in {name}: max={mx} > {cap}")


def make_shuffled_block_d(
    X_d: np.ndarray,
    dates: np.ndarray,
    *,
    shift_days: int = SHUF_CIRC_SHIFT_DAYS,
    seed: int = SEED_SHUF,
) -> np.ndarray:
    """Negative control (§2): permute Block D rows jointly within each day + circular date shift >= 60d.

    Every day `d_i` receives a jointly permuted sample of all 18 Block D columns drawn from day
    `(i + shift_days) % n_days`, destroying BOTH stock-level alignment and day-level regime alignment.
    """
    N, P = X_d.shape
    out = np.full((N, P), np.nan, dtype=np.float32)
    uniq_days = np.unique(dates)
    n_days = len(uniq_days)
    if n_days == 0:
        return out
    eff_shift = int(shift_days) % n_days
    if n_days > 1 and eff_shift == 0:
        eff_shift = max(1, n_days // 3)

    # Group row indices by unique day
    order = np.argsort(dates, kind="mergesort")
    d_ord = dates[order]
    splits = np.flatnonzero(d_ord[1:] != d_ord[:-1]) + 1
    starts = np.r_[0, splits]
    ends = np.r_[splits, N]
    day_rows = [order[st:en] for st, en in zip(starts, ends)]
    assert len(day_rows) == n_days

    rng = np.random.default_rng(seed)
    for i in range(n_days):
        dst = day_rows[i]
        src = day_rows[(i + eff_shift) % n_days]
        n_dst = len(dst)
        n_src = len(src)
        if n_src >= n_dst:
            pick = rng.choice(src, size=n_dst, replace=False)
        else:
            # Jointly sample with replacement when source day has slightly fewer stocks
            pick = rng.choice(src, size=n_dst, replace=True)
        out[dst] = X_d[pick]
    return out


def compute_daily_spearman_ic(
    dates: np.ndarray,
    preds: np.ndarray,
    y_true: np.ndarray,
    mask: np.ndarray,
    min_n: int = 20,
) -> pd.DataFrame:
    """Compute per-day cross-sectional Spearman RankIC on rows where `mask & finite(preds) & finite(y_true)`."""
    ok = mask & np.isfinite(preds) & np.isfinite(y_true)
    d_ok = dates[ok]
    p_ok = preds[ok].astype(np.float64, copy=False)
    y_ok = y_true[ok].astype(np.float64, copy=False)
    if len(d_ok) == 0:
        return pd.DataFrame(columns=["date", "ic", "n"])

    order = np.argsort(d_ok, kind="mergesort")
    d_ord = d_ok[order]
    p_ord = p_ok[order]
    y_ord = y_ok[order]
    splits = np.flatnonzero(d_ord[1:] != d_ord[:-1]) + 1
    starts = np.r_[0, splits]
    ends = np.r_[splits, len(d_ord)]

    rows = []
    for st, en in zip(starts, ends):
        n = int(en - st)
        if n < min_n:
            continue
        rp = sp_stats.rankdata(p_ord[st:en])
        ry = sp_stats.rankdata(y_ord[st:en])
        rp -= rp.mean()
        ry -= ry.mean()
        denom = math.sqrt(float(np.dot(rp, rp) * np.dot(ry, ry)))
        if denom <= 1e-18:
            continue
        rows.append((pd.Timestamp(d_ord[st]).date(), float(np.dot(rp, ry) / denom), n))
    return pd.DataFrame(rows, columns=["date", "ic", "n"])


def fold_block_bootstrap_test(
    fold_deltas: np.ndarray,
    *,
    b_draws: int = 5000,
    seed: int = SEED_BOOT,
) -> dict[str, Any]:
    """Primary inference (§3): resample whole quarterly folds with replacement (`B = 5000`).

    Returns mean ΔIC, fold-clustered SE & t-stat, one-sided centered bootstrap p-value, and 95% CI.
    """
    fd = np.asarray(fold_deltas, dtype=np.float64)
    fd = fd[np.isfinite(fd)]
    F = len(fd)
    if F < 2:
        return {"n_folds": F, "mean_delta_ic": None, "se_fold": None, "t_fold": None, "p_boot_1s": 1.0, "ci95": [None, None]}

    mu = float(np.mean(fd))
    sd = float(np.std(fd, ddof=1))
    se = sd / math.sqrt(F)
    t_fold = (mu / se) if se > 1e-18 else 0.0

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, F, size=(b_draws, F))
    # Centered bootstrap under H0: E[ΔIC] = 0
    centered = fd - mu
    boot_null = centered[idx].mean(axis=1)
    p_boot_1s = float((1 + np.sum(boot_null >= mu)) / (b_draws + 1))

    boot_est = fd[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_est, [2.5, 97.5])
    return {
        "n_folds": int(F),
        "mean_delta_ic": round(mu, 6),
        "sd_fold": round(sd, 6),
        "se_fold": round(se, 6),
        "t_fold": round(t_fold, 4),
        "p_boot_1s": round(p_boot_1s, 6),
        "ci95": [round(float(ci_lo), 6), round(float(ci_hi), 6)],
    }


def romano_wolf_fold_stepdown(
    fold_delta_matrix: dict[str, np.ndarray],
    *,
    b_draws: int = 5000,
    seed: int = SEED_BOOT + 101,
) -> dict[str, float]:
    """One-sided Romano–Wolf step-down adjusted p-values across secondary IC arms using fold-block bootstrap."""
    names = list(fold_delta_matrix.keys())
    if not names:
        return {}
    M = len(names)
    mat = np.column_stack([np.asarray(fold_delta_matrix[k], dtype=np.float64) for k in names])  # (F, M)
    F = mat.shape[0]
    if F < 2:
        return {k: 1.0 for k in names}

    mu = mat.mean(axis=0)
    sd = np.maximum(mat.std(axis=0, ddof=1), 1e-12)
    t_obs = mu / (sd / math.sqrt(F))

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, F, size=(b_draws, F))
    centered = mat - mu[None, :]
    # Studentized bootstrap t-stats for each draw and arm
    boot_samples = centered[idx]  # (B, F, M)
    b_mu = boot_samples.mean(axis=1)
    b_sd = np.maximum(boot_samples.std(axis=1, ddof=1), 1e-12)
    t_boot = b_mu / (b_sd / math.sqrt(F))  # (B, M)

    order = np.argsort(-t_obs)  # descending t_obs
    adj: dict[str, float] = {}
    running_max = 0.0
    remaining = list(order)
    for k in order:
        max_t_boot = np.max(t_boot[:, remaining], axis=1)
        p_raw = float((1 + np.sum(max_t_boot >= t_obs[k])) / (b_draws + 1))
        running_max = max(running_max, p_raw)
        adj[names[k]] = round(min(1.0, running_max), 6)
        remaining.remove(k)
    return adj


def _fit_one_lgbm(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    *,
    seed: int,
    n_jobs: int,
) -> Any:
    from lightgbm import LGBMRegressor

    mcs = max(200, int(round(L1_PARAMS["min_child_frac"] * len(y_tr))))
    kw: dict[str, Any] = dict(
        n_estimators=L1_N_EST,
        num_leaves=L1_PARAMS["num_leaves"],
        min_child_samples=mcs,
        learning_rate=0.05,
        colsample_bytree=L1_PARAMS["colsample_bytree"],
        reg_lambda=L1_PARAMS["reg_lambda"],
        n_jobs=n_jobs,
        random_state=seed,
        deterministic=True,
        force_col_wise=True,
        verbosity=-1,
    )
    if seed != SEED_BASE:
        # Explicit seed override for Seed-null arm (§2)
        kw["feature_fraction_seed"] = seed
        kw["bagging_seed"] = seed
        kw["data_random_seed"] = seed
    m = LGBMRegressor(**kw)
    m.fit(X_tr, y_tr, sample_weight=w_tr)
    return m


def load_combined_model_data(paths: dict[str, Path]) -> dict[str, Any]:
    """Load combined 2011–2024 meta, memmapped x_raw (89), memmapped x_block_d (18), and mkt_state (6)."""
    cols = ["symbol", "date", "day_id", "eligible", "ex_open_limit", "is_bse", "hold_resid5", "y_rank5", "label_end_h5"]
    m11 = pl.read_parquet(paths["meta_11_21"], columns=cols)
    assert_date_le(m11["date"], "meta_11_21", cap=DISC_CAP)
    n11 = m11.height

    m20 = pl.read_parquet(paths["meta_20_24"], columns=cols).with_row_index("_m20_idx")
    assert_date_le(m20["date"], "meta_20_24", cap=REP_CAP)
    m22 = m20.filter(pl.col("date") >= dt.date(2022, 1, 1))
    m22_idx = m22["_m20_idx"].to_numpy()
    m22 = m22.drop("_m20_idx")

    meta_all = pl.concat([m11, m22], how="vertical")
    assert_date_le(meta_all["date"], "meta_all", cap=REP_CAP)

    x11 = np.load(paths["x_raw_11_21"], mmap_mode="r")
    x20 = np.load(paths["x_raw_20_24"], mmap_mode="r")
    assert x11.shape == (n11, 89)
    assert x20.shape[1] == 89

    x_d = np.load(paths["x_block_d"], mmap_mode="r")
    assert x_d.shape == (meta_all.height, len(BLOCK_D_NAMES)), f"x_block_d shape {x_d.shape} != ({meta_all.height}, {len(BLOCK_D_NAMES)})"

    mkt_df = pl.read_parquet(paths["mkt_state"])
    assert_date_le(mkt_df["date"], "mkt_state", cap=REP_CAP)
    mkt_aligned = meta_all.select("date").join(mkt_df, on="date", how="left")
    X_mkt = np.column_stack([mkt_aligned[c].to_numpy().astype(np.float32) for c in MKT_STATE_NAMES])

    return {
        "meta": meta_all,
        "n11": n11,
        "m22_idx": m22_idx,
        "x11": x11,
        "x20": x20,
        "x_d": x_d,
        "x_mkt": X_mkt,
    }


def _slice_x_raw(data: dict[str, Any], idx: np.ndarray) -> np.ndarray:
    """Slice 89 base features across `[x11 ; x20[m22_idx]]` without copying the full 4.2 GB matrix."""
    n11 = data["n11"]
    if len(idx) == 0:
        return np.empty((0, 89), dtype=np.float32)
    if int(idx.max()) < n11:
        return np.asarray(data["x11"][idx], dtype=np.float32)
    out = np.empty((len(idx), 89), dtype=np.float32)
    m_lo = idx < n11
    if m_lo.any():
        out[m_lo] = np.asarray(data["x11"][idx[m_lo]], dtype=np.float32)
    if (~m_lo).any():
        hi_pos = data["m22_idx"][idx[~m_lo] - n11]
        out[~m_lo] = np.asarray(data["x20"][hi_pos], dtype=np.float32)
    return out


def _assemble_arm_matrix(
    arm: str,
    data: dict[str, Any],
    idx: np.ndarray,
    *,
    x_d_shuf: np.ndarray | None = None,
) -> tuple[np.ndarray, int]:
    """Return `(X_slice, n_extra_cols)` for `arm` on row indices `idx`."""
    X_base = _slice_x_raw(data, idx)
    if arm in ("base", "seed_null"):
        return X_base, 0
    if arm == "test":
        extra = np.asarray(data["x_d"][idx], dtype=np.float32)
        return np.hstack([X_base, extra]), extra.shape[1]
    if arm == "shuffle":
        assert x_d_shuf is not None
        extra = np.asarray(x_d_shuf[idx], dtype=np.float32)
        return np.hstack([X_base, extra]), extra.shape[1]
    if arm == "context":
        extra = np.asarray(data["x_mkt"][idx], dtype=np.float32)
        return np.hstack([X_base, extra]), extra.shape[1]
    if arm.startswith("abl_"):
        sub_key = arm[4:]
        if sub_key == "D_plus_mkt":
            # Block D (18) + day-constant m_5, m_20 (last 2 cols of mkt_state)
            extra = np.hstack([
                np.asarray(data["x_d"][idx], dtype=np.float32),
                np.asarray(data["x_mkt"][idx, 4:6], dtype=np.float32),
            ])
            return np.hstack([X_base, extra]), extra.shape[1]
        col_idx = list(SUBBLOCK_INDICES[sub_key])
        extra = np.asarray(data["x_d"][idx][:, col_idx], dtype=np.float32)
        return np.hstack([X_base, extra]), extra.shape[1]
    raise ValueError(f"Unknown arm: {arm!r}")


def run_arm_fits(
    arm: str,
    paths: dict[str, Path],
    out_dir: Path,
    *,
    n_jobs: int = _DEF_THREADS,
    max_refits: int = 0,
    data_cache: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run all quarterly folds for `arm` with per-fold parquet + meta checkpointing."""
    t0 = time.perf_counter()
    data = data_cache if data_cache is not None else load_combined_model_data(paths)
    meta = data["meta"]
    n11 = data["n11"]

    rd = meta["date"].to_numpy().astype("datetime64[D]")
    led = meta["label_end_h5"].to_numpy().astype("datetime64[D]")
    el = meta["eligible"].to_numpy().astype(bool)
    y = meta["y_rank5"].to_numpy().astype(np.float32)
    y_ok = np.isfinite(y) & np.isfinite(meta["hold_resid5"].to_numpy())

    # Discovery folds (0..35) always; Replication folds (36..47) for base/test/seed_null
    disc_folds = build_refit_schedule(np.unique(rd[:n11]), DISC_START, DISC_CAP, step="quarterly")
    if arm in REP_ARMS:
        rep_folds = build_refit_schedule(np.unique(rd[n11:]), dt.date(2022, 1, 1), REP_CAP, step="quarterly")
        folds = list(disc_folds) + list(rep_folds)
    else:
        folds = list(disc_folds)

    if max_refits > 0:
        folds = folds[:max_refits]

    x_d_shuf: np.ndarray | None = None
    if arm == "shuffle":
        # Shuffle strictly within <= 2021-12-31 discovery span
        x_d_shuf = make_shuffled_block_d(
            np.asarray(data["x_d"][:n11], dtype=np.float32),
            rd[:n11],
            shift_days=SHUF_CIRC_SHIFT_DAYS,
            seed=SEED_SHUF,
        )

    seed = SEED_NULL if arm == "seed_null" else SEED_BASE
    arm_dir = out_dir / "ckpts" / arm
    arm_dir.mkdir(parents=True, exist_ok=True)

    done_meta = []
    for fi, f in enumerate(folds):
        pq_p = arm_dir / f"fold_{fi:02d}.parquet"
        mt_p = arm_dir / f"fold_{fi:02d}_meta.json"
        if pq_p.exists() and mt_p.exists():
            done_meta.append(json.loads(mt_p.read_text(encoding="utf-8")))
            continue

        tf = time.perf_counter()
        # Use discovery slice only for fi < 36 so Base arm matches hist_l1.py bit-for-bit!
        if fi < len(disc_folds):
            tr, w = select_train_indices(rd[:n11], led[:n11], el[:n11], y_ok[:n11], f.t_k, "expanding", fc_start=FC_START)
            pr = select_pred_indices(rd[:n11], el[:n11], f.t_k, f.t_next)
        else:
            tr, w = select_train_indices(rd, led, el, y_ok, f.t_k, "expanding", fc_start=FC_START)
            pr = select_pred_indices(rd, el, f.t_k, f.t_next)

        X_tr, n_extra = _assemble_arm_matrix(arm, data, tr, x_d_shuf=x_d_shuf)
        X_pr, _ = _assemble_arm_matrix(arm, data, pr, x_d_shuf=x_d_shuf)

        m = _fit_one_lgbm(X_tr, y[tr], w, seed=seed, n_jobs=n_jobs)
        preds = m.predict(X_pr).astype(np.float32)

        # LightGBM gain importance share of extra features (Block D / context)
        gains = m.booster_.feature_importance(importance_type="gain").astype(np.float64)
        tot_gain = float(gains.sum())
        extra_gain_share = float(gains[89:].sum() / tot_gain) if (n_extra > 0 and tot_gain > 0) else 0.0
        extra_gains = (gains[89:] / max(tot_gain, 1e-12)).tolist() if n_extra > 0 else []

        sub_meta = meta[pr].select(["symbol", "date", "day_id"]).with_columns(
            pl.Series("prediction", preds, dtype=pl.Float32)
        )
        assert_date_le(sub_meta["date"], f"{arm}_fold_{fi}", cap=DISC_CAP if fi < len(disc_folds) else REP_CAP)
        sub_meta.write_parquet(pq_p, compression="zstd")

        f_info = {
            "arm": arm,
            "fi": fi,
            "span": "discovery" if fi < len(disc_folds) else "replication",
            "t_k": f.t_k.isoformat(),
            "t_next": f.t_next.isoformat(),
            "n_train": int(len(tr)),
            "n_pred": int(len(pr)),
            "n_features": int(X_tr.shape[1]),
            "seed": int(seed),
            "sec": round(time.perf_counter() - tf, 2),
            "extra_gain_share": round(extra_gain_share, 6),
            "extra_gains": [round(g, 6) for g in extra_gains],
        }
        mt_p.write_text(json.dumps(f_info, indent=1), encoding="utf-8")
        done_meta.append(f_info)
        print(
            f"[{arm}] fold {fi+1:02d}/{len(folds)} ({f.t_k}..{f.t_next}) "
            f"n_tr={len(tr):,} n_pr={len(pr):,} gain_extra={extra_gain_share*100:.2f}% {f_info['sec']:.1f}s",
            flush=True,
        )
        del X_tr, X_pr, m, preds
        gc.collect()

    return {"arm": arm, "n_folds_done": len(done_meta), "elapsed_sec": round(time.perf_counter() - t0, 1)}


def _discover_arm_folds(out_dir: Path, arm: str, shard_dirs: Sequence[Path] = ()) -> tuple[dict[int, Path], dict[int, dict[str, Any]]]:
    """Discover per-fold parquet + meta checkpoints across `out_dir`, `_kaggle/**`, `local_*/**`, and `shard_dirs`."""
    roots = [out_dir, *[Path(d) for d in shard_dirs]]
    pq_map: dict[int, Path] = {}
    mt_map: dict[int, dict[str, Any]] = {}
    for r in roots:
        if not r.exists():
            continue
        for ad in sorted(r.rglob(f"ckpts/{arm}")):
            if not ad.is_dir():
                continue
            for fp in sorted(ad.glob("fold_*.parquet")):
                stem = fp.stem  # fold_00
                try:
                    fi = int(stem.split("_")[1])
                except (IndexError, ValueError):
                    continue
                pq_map[fi] = fp
                mp = ad / f"fold_{fi:02d}_meta.json"
                if mp.exists():
                    mt_map[fi] = json.loads(mp.read_text(encoding="utf-8"))
    return pq_map, mt_map


def _load_arm_preds_df(pq_map: dict[int, Path], max_fi_exclusive: int | None = None) -> pl.DataFrame:
    parts = []
    for fi in sorted(pq_map):
        if max_fi_exclusive is not None and fi >= max_fi_exclusive:
            continue
        df = pl.read_parquet(pq_map[fi]).with_columns(pl.lit(fi, dtype=pl.Int16).alias("fi"))
        parts.append(df)
    if not parts:
        return pl.DataFrame(schema={"symbol": pl.Utf8, "date": pl.Date, "day_id": pl.Int32, "prediction": pl.Float32, "fi": pl.Int16})
    return pl.concat(parts, how="vertical")


def verify_base_bit_parity(
    base_df: pl.DataFrame,
    hist_preds_path: Path,
    tol: float = 1e-6,
) -> dict[str, Any]:
    """Verify exact bit-parity of Base arm discovery predictions vs archived `L1_expanding_M_hist.parquet`."""
    hist = pl.read_parquet(hist_preds_path, columns=["symbol", "date", "prediction"]).rename({"prediction": "pred_hist"})
    assert_date_le(hist["date"], "hist_preds", cap=DISC_CAP)
    b_disc = base_df.filter(pl.col("date") <= DISC_CAP).select(["symbol", "date", "prediction"])
    j = b_disc.join(hist, on=["symbol", "date"], how="inner")
    if j.height == 0:
        return {"passed": False, "n_matched": 0, "max_abs_diff": None}
    diff = (j["prediction"].cast(pl.Float64) - j["pred_hist"].cast(pl.Float64)).abs()
    max_diff = float(diff.max())
    bit_eq = float((diff == 0.0).mean())
    return {
        "passed": bool(max_diff <= tol),
        "n_matched": int(j.height),
        "n_base_disc": int(b_disc.height),
        "max_abs_diff": max_diff,
        "bit_equal_frac": round(bit_eq, 6),
        "tol": tol,
    }


def _compute_arm_ic_series(
    arm_df: pl.DataFrame,
    meta_sub: pl.DataFrame,
    *,
    ex_open_limit_only: bool = True,
    ex_bse: bool = False,
) -> pd.DataFrame:
    j = arm_df.join(meta_sub, on=["symbol", "date"], how="inner")
    if ex_bse:
        j = j.filter(~pl.col("is_bse"))
    mask = j["eligible"].to_numpy().astype(bool)
    if ex_open_limit_only:
        mask = mask & j["ex_open_limit"].to_numpy().astype(bool)
    ic_df = compute_daily_spearman_ic(
        j["date"].to_numpy().astype("datetime64[D]"),
        j["prediction"].to_numpy(),
        j["hold_resid5"].to_numpy(),
        mask,
    )
    if len(ic_df) > 0:
        # Attach fold index per date
        fi_map = dict(zip(j["date"].to_list(), j["fi"].to_list()))
        ic_df["fi"] = ic_df["date"].map(fi_map).astype(int)
    return ic_df


def _run_module_b_secondary(
    paths: dict[str, Path],
    preds_by_arm: dict[str, pl.DataFrame],
) -> dict[str, Any]:
    """Secondary (§3): Module B portfolio translation under EXEC_v2 with USER fee schedule + canonical lens,
    excess vs EW_MicroCap_Q1_Net, and size/vol exposure audit.
    """
    from research_reframe.l7.histx.data_histx import build_span_benchmarks, load_histx_span, resolve_histx_paths
    from research_reframe.l7.histx.overlays import (
        compute_size_vol_adjusted_alpha,
        paired_daily_logret_test,
        summarize_nav_curve,
    )

    hpaths = resolve_histx_paths(paths["root"])
    if not hpaths["panel_11_21"].exists() or not hpaths["panel_20_24"].exists():
        return {"skipped": "panel parquets unavailable"}

    pol = LoserExitPolicy(m=100, h=5, exit_mode="percentile", exit_q=0.30, capital=1_000_000.0)
    out: dict[str, Any] = {}

    for span_name, score_start, max_d in (
        ("discovery_2013_2021", dt.date(2013, 4, 1), DISC_CAP),
        ("replication_2022_2024", dt.date(2022, 1, 4), REP_CAP),
    ):
        span_data = load_histx_span("discovery" if "discovery" in span_name else "replication", hpaths, include_secondaries_aux=False)
        prepared = span_data["prepared"]
        dates_idx, sid, arrays = prepared
        aux = span_data["aux"]
        sg_map = span_data["sg_map"]

        def _pred_to_signals(pdf: pl.DataFrame) -> dict[pd.Timestamp, list[int]]:
            sub = pdf.filter((pl.col("date") <= max_d) & (pl.col("date") >= (dt.date(2013, 1, 1) if "discovery" in span_name else dt.date(2022, 1, 1))))
            sub = sub.filter(pl.col("prediction").is_finite())
            sigs: dict[pd.Timestamp, list[int]] = {}
            for part in sub.partition_by("date", as_dict=False):
                d_val = part["date"][0]
                ordered = part.sort(["prediction", "symbol"], descending=[True, False])["symbol"].to_list()
                sigs[pd.Timestamp(d_val)] = [sid[s] for s in ordered if s in sid]
            return sigs

        span_res: dict[str, Any] = {}
        base_rets_user: np.ndarray | None = None
        dts_sc: list[dt.date] = []
        bm_series: dict[str, pd.Series] = {}

        arms_here = [a for a in ("base", "test", "seed_null", "context") if a in preds_by_arm]
        for arm in arms_here:
            sigs = _pred_to_signals(preds_by_arm[arm])
            if not sigs:
                continue
            for fee_lbl, cfg in (("user_fee", EXEC_V2_USER_FEE), ("canonical_exec_v2", EXEC_V2_DEFAULT)):
                df_b, st_b = run_exec_v2_ledger(prepared, sigs, sg_map, pol, cfg=cfg, aux=aux, max_allowed_date=max_d)
                dts_all = pd.to_datetime(df_b["date"]).dt.date.tolist()
                rets_all = df_b["return_"].to_numpy(dtype=np.float64)
                m_sc = np.array([d >= score_start for d in dts_all], dtype=bool)
                dts_s = [d for d, k in zip(dts_all, m_sc) if k]
                r_s = rets_all[m_sc]
                sm = summarize_nav_curve(dts_s, r_s)
                sm["annual_turnover"] = round(float(st_b["annual_turnover"]), 3)
                sm["total_fee"] = round(float(st_b["total_fee"]), 2)

                if fee_lbl == "user_fee" and arm == "base":
                    base_rets_user = r_s
                    dts_sc = dts_s
                    bm_series = build_span_benchmarks(prepared, aux, span_data["elig_by_date"], hpaths, dts_sc, max_date=max_d)
                    ew_mc = bm_series["EW_MicroCap_Q1_Net"].fillna(0.0).to_numpy(dtype=np.float64)
                    sm["excess_vs_ew_microcap_pp"] = round(float(np.mean(np.log1p(r_s) - np.log1p(ew_mc)) * TRADING_DAYS_PER_YEAR_CN * 100.0), 3)
                elif fee_lbl == "user_fee" and base_rets_user is not None and len(r_s) == len(base_rets_user):
                    tst = paired_daily_logret_test(dts_sc, r_s, base_rets_user, lag=10, mean_block=20.0, B=2000, seed=SEED_BOOT + 300)
                    sm["delta_vs_base_pp"] = tst["delta_logg_pp"]
                    sm["delta_vs_base_hac_t"] = tst["hac_t"]
                    ew_mc = bm_series["EW_MicroCap_Q1_Net"].fillna(0.0).to_numpy(dtype=np.float64)
                    sm["excess_vs_ew_microcap_pp"] = round(float(np.mean(np.log1p(r_s) - np.log1p(ew_mc)) * TRADING_DAYS_PER_YEAR_CN * 100.0), 3)
                    sm["exposure_alpha"] = compute_size_vol_adjusted_alpha(
                        dts_sc,
                        np.log1p(np.clip(r_s, -0.999999, None)) - np.log1p(np.clip(base_rets_user, -0.999999, None)),
                        bm_series["MicroCap_Minus_Univ"],
                        bm_series["Vol_Low_Minus_High"],
                        lag=10,
                    )
                span_res.setdefault(arm, {})[fee_lbl] = sm
        out[span_name] = span_res
        del span_data
        gc.collect()
    return out


def _compute_feature_redundancy_audit(paths: dict[str, Path]) -> dict[str, Any]:
    """Compute max |corr| of each Block D feature with the 89 existing base features (sampled on discovery eligible rows)."""
    if not paths["x_raw_11_21"].exists() or not paths["x_block_d"].exists():
        return {}
    meta = pl.read_parquet(paths["meta_11_21"], columns=["date", "eligible"])
    el = meta["eligible"].to_numpy().astype(bool) & (meta["date"].to_numpy() >= np.datetime64("2013-01-01"))
    idx_all = np.flatnonzero(el)
    if len(idx_all) == 0:
        return {}
    rng = np.random.default_rng(SEED_BOOT)
    idx = np.sort(rng.choice(idx_all, size=min(200_000, len(idx_all)), replace=False))
    X_b = np.asarray(np.load(paths["x_raw_11_21"], mmap_mode="r")[idx], dtype=np.float64)
    X_d = np.asarray(np.load(paths["x_block_d"], mmap_mode="r")[idx], dtype=np.float64)

    # Column-wise Pearson correlation handling NaNs cleanly
    out: dict[str, Any] = {}
    for k, nm in enumerate(BLOCK_D_NAMES):
        dk = X_d[:, k]
        ok_d = np.isfinite(dk)
        best_r = 0.0
        best_j = -1
        if ok_d.sum() >= 1000:
            for j in range(X_b.shape[1]):
                bj = X_b[:, j]
                ok = ok_d & np.isfinite(bj)
                if ok.sum() < 1000:
                    continue
                a = dk[ok] - dk[ok].mean()
                b = bj[ok] - bj[ok].mean()
                den = math.sqrt(float(np.dot(a, a) * np.dot(b, b)))
                if den > 1e-12:
                    r = float(np.dot(a, b) / den)
                    if abs(r) > abs(best_r):
                        best_r = r
                        best_j = j
        out[nm] = {"max_corr": round(best_r, 4), "max_abs_corr": round(abs(best_r), 4), "matched_base_col_idx": best_j}
    return out


def aggregate_noise_from_checkpoints(
    paths: dict[str, Path],
    out_dir: Path,
    *,
    b_boot: int = 5000,
    shard_dirs: Sequence[Path] = (),
    run_portfolio: bool = True,
) -> dict[str, Any]:
    """Merge all arm checkpoints, verify Base parity, run primary m=1 + secondary RW, write summary & REPORT_NOISE.md."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    prereg_sha = hashlib.sha256(paths["prereg"].read_bytes()).hexdigest() if paths["prereg"].exists() else "N/A"

    # Discover all arms
    arm_pqs: dict[str, dict[int, Path]] = {}
    arm_metas: dict[str, dict[int, dict[str, Any]]] = {}
    for arm in ALL_ARMS:
        pq_m, mt_m = _discover_arm_folds(out_dir, arm, shard_dirs=shard_dirs)
        if pq_m:
            arm_pqs[arm] = pq_m
            arm_metas[arm] = mt_m

    for req in ("base", "test", "seed_null", "shuffle"):
        assert req in arm_pqs, f"Missing required arm checkpoints for {req!r} under {out_dir}"

    # Load meta (labels + masks) strictly <= 2024-12-31
    cols = ["symbol", "date", "eligible", "ex_open_limit", "is_bse", "hold_resid5"]
    m11 = pl.read_parquet(paths["meta_11_21"], columns=cols)
    assert_date_le(m11["date"], "meta_11_21", cap=DISC_CAP)
    if paths.get("meta_20_24") is not None and paths["meta_20_24"].exists():
        m22 = pl.read_parquet(paths["meta_20_24"], columns=cols).filter(
            (pl.col("date") >= dt.date(2022, 1, 1)) & (pl.col("date") <= REP_CAP)
        )
        meta_all = pl.concat([m11, m22], how="vertical")
    else:
        meta_all = m11
    assert_date_le(meta_all["date"], "meta_all", cap=REP_CAP)

    preds_by_arm: dict[str, pl.DataFrame] = {arm: _load_arm_preds_df(pqs) for arm, pqs in arm_pqs.items()}

    # 1. Base bit-parity check vs archived L1_expanding_M_hist.parquet
    parity = (
        verify_base_bit_parity(preds_by_arm["base"], paths["hist_preds"])
        if paths.get("hist_preds") is not None and paths["hist_preds"].exists()
        else {"skipped": True}
    )

    # 2. Daily IC tables on discovery (2013-2021, fi < 36)
    meta_disc = meta_all.filter(pl.col("date") <= DISC_CAP)
    ic_disc_exlim: dict[str, pd.DataFrame] = {}
    ic_disc_all: dict[str, pd.DataFrame] = {}
    for arm, pdf in preds_by_arm.items():
        pdf_d = pdf.filter(pl.col("date") <= DISC_CAP)
        ic_disc_exlim[arm] = _compute_arm_ic_series(pdf_d, meta_disc, ex_open_limit_only=True)
        ic_disc_all[arm] = _compute_arm_ic_series(pdf_d, meta_disc, ex_open_limit_only=False)

    def _pair_fold_deltas(arm_ic: pd.DataFrame, base_ic: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
        m = arm_ic.merge(base_ic[["date", "ic"]], on="date", suffixes=("_arm", "_base"))
        m["delta"] = m["ic_arm"] - m["ic_base"]
        fd = m.groupby("fi", sort=True)["delta"].mean().to_numpy(dtype=np.float64)
        return m, fd

    # 3. Blinded MDE80 from Base vs Seed-null dispersion
    m_sn, fd_sn = _pair_fold_deltas(ic_disc_exlim["seed_null"], ic_disc_exlim["base"])
    sn_boot = fold_block_bootstrap_test(fd_sn, b_draws=b_boot, seed=SEED_BOOT + 1)
    sn_p95_fold = float(np.percentile(fd_sn, 95)) if len(fd_sn) else 0.0
    mde80_ic = float((sp_stats.norm.ppf(0.95) + sp_stats.norm.ppf(0.80)) * (sn_boot["se_fold"] or 0.0))

    # 4. Primary Test arm (m = 1) + Shuffle control
    m_test, fd_test = _pair_fold_deltas(ic_disc_exlim["test"], ic_disc_exlim["base"])
    test_boot = fold_block_bootstrap_test(fd_test, b_draws=b_boot, seed=SEED_BOOT)
    m_test_all, fd_test_all = _pair_fold_deltas(ic_disc_all["test"], ic_disc_all["base"])
    test_boot_all = fold_block_bootstrap_test(fd_test_all, b_draws=b_boot, seed=SEED_BOOT + 2)

    m_shuf, fd_shuf = _pair_fold_deltas(ic_disc_exlim["shuffle"], ic_disc_exlim["base"])
    shuf_boot = fold_block_bootstrap_test(fd_shuf, b_draws=b_boot, seed=SEED_BOOT + 3)

    # ex-2015 & per-year breakdown for Test - Base
    m_test["year"] = [d.year for d in m_test["date"]]
    ex2015_df = m_test[m_test["year"] != 2015]
    ex2015_fd = ex2015_df.groupby("fi", sort=True)["delta"].mean().to_numpy(dtype=np.float64)
    ex2015_boot = fold_block_bootstrap_test(ex2015_fd, b_draws=b_boot, seed=SEED_BOOT + 4)

    per_year_ic: dict[str, dict[str, Any]] = {}
    pos_years = 0
    for yr in sorted(m_test["year"].unique()):
        sub_y = m_test[m_test["year"] == yr]
        d_mu = float(sub_y["delta"].mean())
        if d_mu > 0.0:
            pos_years += 1
        per_year_ic[str(yr)] = {
            "n_days": int(len(sub_y)),
            "ic_base": round(float(sub_y["ic_base"].mean()), 5),
            "ic_test": round(float(sub_y["ic_arm"].mean()), 5),
            "delta_ic": round(d_mu, 6),
        }

    # 5. Replication 2022-2024 (Full, ex-BSE, ex-2024-09..11)
    rep_eval: dict[str, Any] = {}
    meta_rep = meta_all.filter(pl.col("date") >= dt.date(2022, 1, 1))
    if meta_rep.height > 0 and preds_by_arm["base"].filter(pl.col("date") >= dt.date(2022, 1, 1)).height > 0:
        b_rep = preds_by_arm["base"].filter(pl.col("date") >= dt.date(2022, 1, 1))
        t_rep = preds_by_arm["test"].filter(pl.col("date") >= dt.date(2022, 1, 1))
        for lens_nm, ex_bse_f, drop_ep in (
            ("Full", False, False),
            ("ex-BSE", True, False),
            ("ex-2024-09..11", False, True),
        ):
            ic_b_r = _compute_arm_ic_series(b_rep, meta_rep, ex_open_limit_only=True, ex_bse=ex_bse_f)
            ic_t_r = _compute_arm_ic_series(t_rep, meta_rep, ex_open_limit_only=True, ex_bse=ex_bse_f)
            mr, fdr = _pair_fold_deltas(ic_t_r, ic_b_r)
            if drop_ep:
                mr = mr[~mr["date"].between(EX_EP_START, EX_EP_END)]
                fdr = mr.groupby("fi", sort=True)["delta"].mean().to_numpy(dtype=np.float64)
            rb = fold_block_bootstrap_test(fdr, b_draws=b_boot, seed=SEED_BOOT + 10)
            rep_eval[lens_nm] = {
                "n_days": int(len(mr)),
                "ic_base": round(float(mr["ic_base"].mean()), 5) if len(mr) else None,
                "ic_test": round(float(mr["ic_arm"].mean()), 5) if len(mr) else None,
                **rb,
                "pass_no_reversal": bool(
                    rb["mean_delta_ic"] is not None
                    and rb["mean_delta_ic"] >= 0.0
                    and rb["t_fold"] is not None
                    and rb["t_fold"] > -1.0
                ),
            }

    # 6. Evaluate ALL 6 Conjunctive Pass Rules (§3)
    r1 = bool(test_boot["p_boot_1s"] < 0.05)
    r2 = bool(test_boot["mean_delta_ic"] is not None and test_boot["mean_delta_ic"] > sn_p95_fold)
    r3 = bool(
        shuf_boot["mean_delta_ic"] is not None
        and shuf_boot["mean_delta_ic"] < 0.001
        and shuf_boot["t_fold"] is not None
        and shuf_boot["t_fold"] < 1.5
    )
    r4 = bool(ex2015_boot["mean_delta_ic"] is not None and ex2015_boot["mean_delta_ic"] > 0.0)
    r5 = bool(pos_years >= 6)
    r6 = bool(rep_eval and all(v["pass_no_reversal"] for v in rep_eval.values()))
    n_pass = sum([r1, r2, r3, r4, r5, r6])
    scorecard = {
        "rule1_fold_boot_p_lt_005": r1,
        "rule2_gt_seed_null_p95": r2,
        "rule3_shuffle_fails": r3,
        "rule4_ex2015_pos": r4,
        "rule5_ge_6_of_9_years": r5,
        "rule6_rep_no_reversal_all3": r6,
        "pos_years_count": f"{pos_years}/{len(per_year_ic)}",
        "pass_count": f"{n_pass}/6",
        "verdict": "PASS_CANDIDATE" if n_pass == 6 else "FAIL_CLOSED",
    }

    # 7. Secondary IC arms (Context + any completed Ablations) + Romano-Wolf
    sec_fd_map: dict[str, np.ndarray] = {}
    sec_ic_summary: dict[str, Any] = {}
    for arm in ("context", *ABLATION_ARMS):
        if arm not in ic_disc_exlim:
            continue
        ma, fda = _pair_fold_deltas(ic_disc_exlim[arm], ic_disc_exlim["base"])
        ab = fold_block_bootstrap_test(fda, b_draws=b_boot, seed=SEED_BOOT + 50)
        sec_fd_map[arm] = fda
        sec_ic_summary[arm] = {
            "n_days": int(len(ma)),
            "ic_arm": round(float(ma["ic_arm"].mean()), 5) if len(ma) else None,
            **ab,
        }
    rw_p = romano_wolf_fold_stepdown(sec_fd_map, b_draws=b_boot, seed=SEED_BOOT + 101)
    for arm, rp in rw_p.items():
        sec_ic_summary[arm]["rw_p_adj"] = rp

    # Block D gain share across discovery folds
    test_gain_shares = [m.get("extra_gain_share", 0.0) for fi, m in sorted(arm_metas.get("test", {}).items()) if fi < 36]
    per_feat_gain = np.mean(
        [m["extra_gains"] for fi, m in sorted(arm_metas.get("test", {}).items()) if fi < 36 and m.get("extra_gains")],
        axis=0,
    ).tolist() if any(m.get("extra_gains") for m in arm_metas.get("test", {}).values()) else []

    # 8. Secondary Module B portfolio + feature redundancy
    port_sec = _run_module_b_secondary(paths, preds_by_arm) if run_portfolio else {"skipped": True}
    redundancy = _compute_feature_redundancy_audit(paths) if run_portfolio else {}

    summary = {
        "meta": {
            "study": "L7 NOISE v0.2 (I071 / E059 — Decomposition Features)",
            "prereg_sha256": prereg_sha,
            "hard_date_cap": str(REP_CAP),
            "discovery_span": "2013-01-04..2021-12-31",
            "replication_span": "2022-01-04..2024-12-31",
            "b_boot_folds": int(b_boot),
            "arms_merged": sorted(arm_pqs.keys()),
            "elapsed_sec": round(time.perf_counter() - t0, 1),
            "protocol_sentence": PROTOCOL_SENTENCE,
        },
        "base_bit_parity": parity,
        "blinded_mde80": {
            "seed_null_vs_base": sn_boot,
            "seed_null_fold_p95": round(sn_p95_fold, 6),
            "mde80_delta_ic": round(mde80_ic, 6),
        },
        "primary_m1": {
            "ic_base_ex_open_limit": round(float(m_test["ic_base"].mean()), 5),
            "ic_test_ex_open_limit": round(float(m_test["ic_arm"].mean()), 5),
            "test_vs_base_ex_open_limit": test_boot,
            "test_vs_base_all_eligible": test_boot_all,
            "shuffle_vs_base": shuf_boot,
            "ex2015_test_vs_base": ex2015_boot,
            "per_year": per_year_ic,
        },
        "replication_2022_2024": rep_eval,
        "scorecard": scorecard,
        "block_d_gain_share": {
            "mean_total_gain_share": round(float(np.mean(test_gain_shares)), 5) if test_gain_shares else None,
            "per_feature_gain_share": {nm: round(g, 6) for nm, g in zip(BLOCK_D_NAMES, per_feat_gain)},
        },
        "secondary_ic_rw": sec_ic_summary,
        "secondary_portfolio_module_b": port_sec,
        "feature_redundancy_vs_89": redundancy,
    }
    (out_dir / "noise_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_report_noise_md(summary, out_dir / "REPORT_NOISE.md")
    print(f"[NOISE aggregate-only] DONE in {summary['meta']['elapsed_sec']}s -> {out_dir / 'REPORT_NOISE.md'}", flush=True)
    return summary


def _write_report_noise_md(s: dict[str, Any], path: Path) -> None:
    sc = s["scorecard"]
    p1 = s["primary_m1"]
    mde = s["blinded_mde80"]
    bp = s["base_bit_parity"]

    lines = [
        "# L7 NOISE (I071 / E059): Decomposition Features — Report (`REPORT_NOISE.md`)",
        "",
        f"- **Pre-registration (`PREREG_NOISE.md`) `sha256`:** `{s['meta']['prereg_sha256']}`",
        f"- **Discovery:** `{s['meta']['discovery_span']}`; **Replication:** `{s['meta']['replication_span']}` (hard cap `<= {s['meta']['hard_date_cap']}`).",
        f"- **Verdict (`m = 1`, All 6 Rules Required):** **`{sc['verdict']}`** (`{sc['pass_count']}` rules passed).",
        "- **Protocol Notice (verbatim):**",
        f"  > {s['meta']['protocol_sentence']}",
        "",
        "## 1. Base Arm Bit-Parity & Blinded MDE80",
        f"- **Base vs archived `L1_expanding_M_hist.parquet`:** `passed={bp.get('passed')}`, `n_matched={bp.get('n_matched')}`, `max|diff|={bp.get('max_abs_diff')}`, `bit_equal_frac={bp.get('bit_equal_frac')}`.",
        f"- **Blinded MDE80 (from `seed_null - base` fold dispersion):** `SE_fold = {mde['seed_null_vs_base'].get('se_fold')}`, **`MDE80 = {mde['mde80_delta_ic']}`**, `Seed-null 95th pct across folds = {mde['seed_null_fold_p95']}`.",
        "",
        "## 2. Primary `m = 1` Scorecard (`Test − Base`, Fold-Block Bootstrap `B = 5000`)",
        "| Check | Value | Threshold | Pass |",
        "|---|---:|---:|:---:|",
        f"| `ΔRankIC` (`ex_open_limit`) / `p_boot_fold` | `{p1['test_vs_base_ex_open_limit']['mean_delta_ic']:+.6f}` (`p={p1['test_vs_base_ex_open_limit']['p_boot_1s']}`, `t={p1['test_vs_base_ex_open_limit']['t_fold']}`) | `p < 0.05` | {sc['rule1_fold_boot_p_lt_005']} |",
        f"| Beat `Seed-null` 95th pct | `{p1['test_vs_base_ex_open_limit']['mean_delta_ic']:+.6f}` vs `{mde['seed_null_fold_p95']:+.6f}` | `ΔIC > P95` | {sc['rule2_gt_seed_null_p95']} |",
        f"| `Shuffle` control fails | `{p1['shuffle_vs_base']['mean_delta_ic']:+.6f}` (`t={p1['shuffle_vs_base']['t_fold']}`) | `< +0.001 & t < 1.5` | {sc['rule3_shuffle_fails']} |",
        f"| `ex-2015` same sign | `{p1['ex2015_test_vs_base']['mean_delta_ic']:+.6f}` (`t={p1['ex2015_test_vs_base']['t_fold']}`) | `> 0` | {sc['rule4_ex2015_pos']} |",
        f"| Positive calendar years | `{sc['pos_years_count']}` | `>= 6/9` | {sc['rule5_ge_6_of_9_years']} |",
        f"| `2022–2024` no-reversal (all 3 lenses) | `{all(v['pass_no_reversal'] for v in s['replication_2022_2024'].values()) if s['replication_2022_2024'] else False}` | `ΔIC >= 0 & t > -1` | {sc['rule6_rep_no_reversal_all3']} |",
        "",
        "### 2.1 Per-Year Discovery `ΔRankIC` (`2013–2021`)",
        "| Year | Days | Base IC | Test IC | `ΔRankIC` |",
        "|---:|---:|---:|---:|---:|",
    ]
    for yr, r in p1["per_year"].items():
        lines.append(f"| {yr} | {r['n_days']} | {r['ic_base']:.5f} | {r['ic_test']:.5f} | {r['delta_ic']:+.6f} |")

    if s["replication_2022_2024"]:
        lines.extend(["", "### 2.2 Replication `2022–2024` Lenses", "| Lens | Days | Base IC | Test IC | `ΔRankIC` | Fold `t` | Pass |", "|---|---:|---:|---:|---:|---:|:---:|"])
        for ln, r in s["replication_2022_2024"].items():
            lines.append(f"| `{ln}` | {r['n_days']} | {r['ic_base']} | {r['ic_test']} | {r['mean_delta_ic']} | {r['t_fold']} | {r['pass_no_reversal']} |")

    if s["secondary_ic_rw"]:
        lines.extend(["", "## 3. Secondary IC Arms (Context & Ablations, Descriptive Romano–Wolf)", "| Arm | Mean IC | `ΔRankIC` vs Base | Fold `t` | `p_boot_1s` | RW `p_adj` |", "|---|---:|---:|---:|---:|---:|"])
        for arm, r in s["secondary_ic_rw"].items():
            lines.append(f"| `{arm}` | {r.get('ic_arm')} | {r.get('mean_delta_ic')} | {r.get('t_fold')} | {r.get('p_boot_1s')} | {r.get('rw_p_adj')} |")

    port = s.get("secondary_portfolio_module_b") or {}
    if not port.get("skipped"):
        lines.extend(["", "## 4. Secondary Module B Portfolio Translation (`EXEC_v2` User Fee & Canonical Lens)"])
        for sp_nm, sp_d in port.items():
            lines.extend(["", f"### {sp_nm}", "| Arm | Fee Lens | LogG (%) | MDD (%) | Calmar | TO | `ΔLogG` vs Base (pp) | `t` | Excess vs `EW_MicroCap` (pp) |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"])
            for arm, fdict in sp_d.items():
                for fl, r in fdict.items():
                    lines.append(
                        f"| `{arm}` | `{fl}` | {r.get('log_growth_pct')} | {r.get('mdd_pct')} | {r.get('calmar')} | {r.get('annual_turnover')} | "
                        f"{r.get('delta_vs_base_pp')} | {r.get('delta_vs_base_hac_t')} | {r.get('excess_vs_ew_microcap_pp')} |"
                    )

    gs = s.get("block_d_gain_share") or {}
    lines.extend([
        "",
        "## 5. Block D Gain Share & Redundancy Audit",
        f"- Mean LightGBM total gain share of Block D (`18` cols) across discovery folds: **`{gs.get('mean_total_gain_share')}`**.",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Portable Cloud/Local CPU runner for L7 NOISE (I071 / E059).")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--arms", type=str, default="base,test,seed_null,shuffle,context", help="Comma-separated arms or 'ablations'.")
    ap.add_argument("--n-jobs", type=int, default=_DEF_THREADS)
    ap.add_argument("--max-refits", type=int, default=0, help="Limit folds per arm (smoke test only).")
    ap.add_argument("--boot-draws", type=int, default=5000)
    ap.add_argument("--aggregate-only", action="store_true")
    ap.add_argument("--skip-portfolio", action="store_true", help="Skip Module B portfolio in --aggregate-only.")
    ap.add_argument("--shard-dirs", type=Path, nargs="*", default=())
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    paths = resolve_study_paths(args.data_root)
    if args.aggregate_only:
        aggregate_noise_from_checkpoints(
            paths,
            args.output_dir,
            b_boot=args.boot_draws,
            shard_dirs=args.shard_dirs,
            run_portfolio=not args.skip_portfolio,
        )
        return

    raw_arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    arms: list[str] = []
    for a in raw_arms:
        if a == "ablations":
            arms.extend(ABLATION_ARMS)
        else:
            arms.append(a)

    data_cache = load_combined_model_data(paths)
    for arm in arms:
        run_arm_fits(arm, paths, args.output_dir, n_jobs=args.n_jobs, max_refits=args.max_refits, data_cache=data_cache)


if __name__ == "__main__":
    main()
