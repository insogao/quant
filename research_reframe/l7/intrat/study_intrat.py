"""L7 INTRAT (I069 / E058): Intraday T on Held Module B Positions — Portable Cloud CPU Runner.

Implements `L7_INTRAT_SYNTHESIS_v0.2.md` (supersedes v0.1):
- Spans      : Discovery 2013–2021 (2011–2012 training-only for M); Replication 2022–2024.
               Hard date cap <= 2024-12-31 (and <= 2021-12-31 on Discovery) asserted everywhere.
- Cost basis : User's actual account terms (0.85‱ commission per side, NO 5-RMB minimum,
               0.1%->0.05% stamp on sell, 0.001% transfer fee per side, decision_v3 tick spread & impact).
               Secondary lenses: 5-RMB min at 2.5‱, constant 0.05% stamp, arrival price, NearLimit50.
- Base book  : Canonical Module B StdB under `common.exec_v2` (0.00 pp drift; read-only position capture).
- Primaries  : `R-fade` and `M` (Holm over m = 2). Control: `R-mom` & `Always-T`.
- Test unit  : Daily coupled book log-return increment Δg_d (N ≈ 2,188 discovery days; no stock-day stacking).
               One-sided p_joint = max(HAC(10), stationary block bootstrap block=20 B=5,000).
- Placebo    : 500 draws matched per day on attempted count x vol20(d-1) tercile x board; pre-unblinding MDE80.
- Secondaries: K = 22 enumerated arms with joint Romano–Wolf stepdown (descriptive) + diagnostics.
- Portability: All paths resolved via `research_reframe.common.paths.quant_root()` (`QUANT_DATA_ROOT`).
               Checkpointed per stage under `--output-dir/ckpts/`.
"""
from __future__ import annotations

import os


def _configure_thread_env(n_threads: int | None = None) -> int:
    raw = os.environ.get("INTRAT_THREADS") or os.environ.get("POLARS_MAX_THREADS") or "4"
    val = int(n_threads) if n_threads is not None else max(1, int(raw))
    os.environ.setdefault("POLARS_MAX_THREADS", str(val))
    os.environ.setdefault("OMP_NUM_THREADS", str(val))
    os.environ.setdefault("OPENBLAS_NUM_THREADS", str(val))
    os.environ.setdefault("MKL_NUM_THREADS", str(val))
    os.environ.setdefault("NUMEXPR_NUM_THREADS", str(val))
    return val


_DEFAULT_THREADS = _configure_thread_env()

import argparse
import datetime as dt
import gc
import json
import math
import subprocess
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import polars as pl
from scipy import stats as sp_stats

from research_reframe.common.exec_v2 import (
    EXEC_V2_DEFAULT,
    classify_board_sym,
    run_exec_v2_ledger,
)
from research_reframe.common.ledger import LoserExitPolicy
from research_reframe.common.paths import quant_root
from research_reframe.l7.histx.data_histx import load_histx_span, resolve_histx_paths
from research_reframe.l7.intrat.build_cache import RV_FILTER_COLS
from research_reframe.l7.intrat.rules import (
    COST_MIN5_2P5BP,
    COST_PRIMARY,
    COST_STAMP_5BP,
    DISCOVERY_MAX_DATE,
    ID_TO_BOARD,
    MAX_INTRAT_DATE,
    SH_CLOSE_AUCTION_DATE,
    CostSpec,
    assert_date_le,
    check_fan_t_buy_fillable,
    check_fan_t_restore_sell_fillable,
    check_strict_limit_buyback_fill,
    check_zheng_t_restore_fillable,
    check_zheng_t_sell_fillable,
    compute_leg_fees,
    estimate_roundtrip_cost_rate,
    lot_round_t_shares,
    resolve_carry_buyback_sequence,
    resolve_fan_t_carry_sell_sequence,
)

# Frozen L1 LightGBM hyperparameters for Model M (L7_INTRAT_SYNTHESIS_v0.2 §2)
M_L1_PARAMS: dict[str, Any] = {
    "num_leaves": 63,
    "min_child_frac": 0.001,
    "colsample_bytree": 0.7,
    "reg_lambda": 20.0,
}
M_N_EST: int = 100
M_LR: float = 0.05
M_SEED: int = 20261128
M_COST_MARGIN: float = 0.0005  # +5 bp margin above exact stock-day round-trip cost

TRADING_DAYS_YR: float = 242.0
HAC_LAGS: int = 10
BOOT_BLOCK: float = 20.0
BOOT_DRAWS_PRIMARY: int = 5000
BOOT_DRAWS_RW: int = 2000
PLACEBO_DRAWS: int = 500
SEED_BOOT: int = 20261208
SEED_PLACEBO: int = 20261209

# Episode exclusion window for Replication ex-ep lens (2024-09..11)
EP_2024_START: dt.date = dt.date(2024, 9, 1)
EP_2024_END: dt.date = dt.date(2024, 11, 30)

# Exact K = 22 pre-declared secondary arms (Romano-Wolf stepdown family)
SECONDARY_RW_NAMES: tuple[str, ...] = (
    "R_fan_t",
    "M_fan_t",
    "R_t0945",
    "M_t0945",
    "R_t1030",
    "M_t1030",
    "R_f05",
    "M_f05",
    "R_lim_0p5",
    "M_lim_0p5",
    "R_lim_1p0",
    "M_lim_1p0",
    "R_cost_min5_2p5bp",
    "M_cost_min5_2p5bp",
    "R_cost_stamp_5bp",
    "M_cost_stamp_5bp",
    "R_arrival_px",
    "M_arrival_px",
    "R_nearlimit50",
    "M_nearlimit50",
    "R_mom",
    "M_rank10",
)


@dataclass(frozen=True)
class IntratPaths:
    root: Path
    cache_11_21: Path
    cache_22_24: Path
    histx_paths: dict[str, Path]


def resolve_intrat_paths(data_root: Path | None = None) -> IntratPaths:
    root = Path(data_root) if data_root is not None else quant_root()
    cdir = root / "research_reframe" / "l7" / "intrat" / "cache"
    return IntratPaths(
        root=root,
        cache_11_21=cdir / "intrat_2011_2021.parquet",
        cache_22_24=cdir / "intrat_2022_2024.parquet",
        histx_paths=resolve_histx_paths(root),
    )


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


# =============================================================================
# 1. Feature Engineering & Model M Yearly Expanding Training (+ Poison Check)
# =============================================================================

def feature_columns_for_decision(decision_time: str) -> list[str]:
    """Return strictly causal feature column list for `decision_time in {'1000', '0945', '1030'}`."""
    common_tail = [
        "open_gap",
        *RV_FILTER_COLS,
        "l1_rank_prev",
        "vol20_prev",
        "log_size_proxy_prev",
        "log_close_prev",
        "board_id",
        "st_proxy_prev_f",
    ]
    if decision_time == "1000":
        return (
            [f"mr_{j:02d}" for j in range(1, 31)]
            + [f"vs_{j:02d}" for j in range(1, 31)]
            + ["ret_30m", "range_30m", "vwap_dev_30m", "rel_amt_30m", "mkt_ret_30m_ew", "mkt_breadth_30m"]
            + common_tail
        )
    if decision_time == "0945":
        return (
            [f"mr_{j:02d}" for j in range(1, 16)]
            + [f"vs15_{j:02d}" for j in range(1, 16)]
            + ["ret_15m", "range_15m", "vwap_dev_15m", "rel_amt_15m", "mkt_ret_15m_ew", "mkt_breadth_15m"]
            + common_tail
        )
    if decision_time == "1030":
        return (
            [f"mr_{j:02d}" for j in range(1, 31)]
            + [f"vs_{j:02d}" for j in range(1, 31)]
            + [f"mr_5m_{j}" for j in range(1, 7)]
            + [f"vs_5m_{j}" for j in range(1, 7)]
            + ["ret_60m", "range_60m", "vwap_dev_60m", "rel_amt_60m", "mkt_ret_60m_ew", "mkt_breadth_60m"]
            + common_tail
        )
    raise ValueError(f"Unsupported decision_time={decision_time!r}")


def add_derived_intraday_features(df: pl.DataFrame) -> pl.DataFrame:
    """Add strictly causal intraday aggregates, market 30m/15m/60m EW state, and R percentile signals.

    All market aggregates use ONLY stocks with `eligible_prev == True` and positive window volume
    (zero look-ahead on same-day full-day `eligible`!).
    """
    df = df.with_columns(
        # Official opening gap (split/dividend adjusted via reference_close)
        pl.when((pl.col("official_open") > 0.0) & (pl.col("reference_close") > 0.0))
        .then((pl.col("official_open").cast(pl.Float64) / pl.col("reference_close").cast(pl.Float64)).log())
        .otherwise(None)
        .cast(pl.Float32)
        .alias("open_gap"),
        pl.col("size_proxy_prev").clip(lower_bound=0.0).log1p().cast(pl.Float32).alias("log_size_proxy_prev"),
        pl.when(pl.col("close_prev") > 0.0).then(pl.col("close_prev").log()).otherwise(None).cast(pl.Float32).alias("log_close_prev"),
        pl.col("st_proxy_prev").fill_null(False).cast(pl.Float32).alias("st_proxy_prev_f"),
        # 10:00 (30m) stock features
        (pl.col("close_1000") / pl.col("official_open") - 1.0).cast(pl.Float32).alias("ret_30m"),
        ((pl.col("high_0931_1000") - pl.col("low_0931_1000")) / pl.col("official_open")).cast(pl.Float32).alias("range_30m"),
        (pl.col("close_1000") / pl.col("vwap_0931_1000") - 1.0).cast(pl.Float32).alias("vwap_dev_30m"),
        (pl.col("amt_0931_1000").clip(lower_bound=0.0).log1p() - pl.col("size_proxy_prev").clip(lower_bound=0.0).log1p())
        .cast(pl.Float32)
        .alias("rel_amt_30m"),
        # 09:45 (15m) stock features
        (pl.col("close_0945") / pl.col("official_open") - 1.0).cast(pl.Float32).alias("ret_15m"),
        ((pl.col("high_0931_0945") - pl.col("low_0931_0945")) / pl.col("official_open")).cast(pl.Float32).alias("range_15m"),
        (pl.col("close_0945") / pl.col("vwap_0931_0945") - 1.0).cast(pl.Float32).alias("vwap_dev_15m"),
        (pl.col("amt_0931_0945").clip(lower_bound=0.0).log1p() - pl.col("size_proxy_prev").clip(lower_bound=0.0).log1p())
        .cast(pl.Float32)
        .alias("rel_amt_15m"),
        # 10:30 (60m) stock features
        (pl.col("close_1030") / pl.col("official_open") - 1.0).cast(pl.Float32).alias("ret_60m"),
        ((pl.col("high_0931_1030") - pl.col("low_0931_1030")) / pl.col("official_open")).cast(pl.Float32).alias("range_60m"),
        (pl.col("close_1030") / pl.col("vwap_0931_1030") - 1.0).cast(pl.Float32).alias("vwap_dev_60m"),
        (pl.col("amt_0931_1030").clip(lower_bound=0.0).log1p() - pl.col("size_proxy_prev").clip(lower_bound=0.0).log1p())
        .cast(pl.Float32)
        .alias("rel_amt_60m"),
        # Targets y for each decision time (strictly post-decision sell -> 14:51-14:55 restore)
        pl.when((pl.col("vwap_1451_1455") > 0.0) & (pl.col("vwap_1002_1006") > 0.0))
        .then((pl.col("vwap_1451_1455").cast(pl.Float64) / pl.col("vwap_1002_1006").cast(pl.Float64)).log())
        .otherwise(None)
        .cast(pl.Float32)
        .alias("y_1000"),
        pl.when((pl.col("vwap_1451_1455") > 0.0) & (pl.col("vwap_0947_0951") > 0.0))
        .then((pl.col("vwap_1451_1455").cast(pl.Float64) / pl.col("vwap_0947_0951").cast(pl.Float64)).log())
        .otherwise(None)
        .cast(pl.Float32)
        .alias("y_0945"),
        pl.when((pl.col("vwap_1451_1455") > 0.0) & (pl.col("vwap_1032_1036") > 0.0))
        .then((pl.col("vwap_1451_1455").cast(pl.Float64) / pl.col("vwap_1032_1036").cast(pl.Float64)).log())
        .otherwise(None)
        .cast(pl.Float32)
        .alias("y_1030"),
    )

    # Rescaled 09:31..09:45 volume shares (strictly causal <= 09:45!)
    vs15_sum = pl.sum_horizontal([pl.col(f"vs_{j:02d}").fill_null(0.0) for j in range(1, 16)])
    df = df.with_columns(
        [
            pl.when(vs15_sum > 0.0)
            .then(pl.col(f"vs_{j:02d}") / vs15_sum)
            .otherwise(None)
            .cast(pl.Float32)
            .alias(f"vs15_{j:02d}")
            for j in range(1, 16)
        ]
    )

    # Strictly causal market EW return & breadth + Rule R scaled-return cross-sectional percentiles
    # Denominator universe on day d: `eligible_prev == True` & positive window volume
    for tag, r_col, v_col in [
        ("30m", "ret_30m", "vol_0931_1000"),
        ("15m", "ret_15m", "amt_0931_0945"),
        ("60m", "ret_60m", "amt_0931_1030"),
    ]:
        ok_m = pl.col("eligible_prev").fill_null(False) & (pl.col(v_col) > 0.0) & pl.col(r_col).is_finite()
        ok_r = ok_m & pl.col("vol20_prev").is_finite() & (pl.col("vol20_prev") > 0.0)
        sc_expr = pl.when(ok_r).then(pl.col(r_col) / pl.col("vol20_prev")).otherwise(None)
        df = df.with_columns(
            pl.when(ok_m).then(pl.col(r_col)).otherwise(None).mean().over("date").cast(pl.Float32).alias(f"mkt_ret_{tag}_ew"),
            pl.when(ok_m).then((pl.col(r_col) > 0.0).cast(pl.Float32)).otherwise(None).mean().over("date").cast(pl.Float32).alias(f"mkt_breadth_{tag}"),
            sc_expr.cast(pl.Float32).alias(f"_scaled_{tag}"),
        ).with_columns(
            (
                pl.col(f"_scaled_{tag}").rank(method="average").over("date")
                / pl.col(f"_scaled_{tag}").is_not_null().sum().over("date")
            )
            .cast(pl.Float32)
            .alias(f"r_pct_{tag}"),
        ).drop(f"_scaled_{tag}")

    # Causal vol20(d-1) tercile (0, 1, 2) over eligible_prev stocks on day d (for placebo matching)
    df = df.with_columns(
        pl.when(pl.col("eligible_prev").fill_null(False) & pl.col("vol20_prev").is_finite() & (pl.col("vol20_prev") > 0.0))
        .then(pl.col("vol20_prev"))
        .otherwise(None)
        .alias("_v_elig")
    ).with_columns(
        (
            (
                (pl.col("_v_elig").rank(method="average").over("date") - 1.0)
                / pl.col("_v_elig").is_not_null().sum().over("date").clip(lower_bound=1)
                * 3.0
            )
            .floor()
            .clip(0, 2)
            .fill_null(-1)
            .cast(pl.Int8)
            .alias("vol20_terc_prev")
        ),
        (
            (pl.col("r_pct_30m") * 3.0).floor().clip(0, 2).fill_null(-1).cast(pl.Int8).alias("ret30_terc")
        ),
    ).drop("_v_elig")

    return df


def compute_intrat_label_end_dates(dates: np.ndarray) -> np.ndarray:
    """For intraday target on day `d`, assign `label_end = next_trading_day(d)` so the final trading
    day before a yearly refit `t_k` is strictly purged (handles any potential carry across year end)."""
    cal = np.unique(dates.astype("datetime64[D]"))
    rd = dates.astype("datetime64[D]")
    pos = np.searchsorted(cal, rd)
    out = np.full(len(rd), np.datetime64("9999-12-31", "D"), dtype="datetime64[D]")
    ok = (pos + 1) < len(cal)
    out[ok] = cal[pos[ok] + 1]
    return out


def fit_model_m(X_tr: np.ndarray, y_tr: np.ndarray, n_jobs: int) -> Any:
    """Fit frozen L1 LightGBM regressor for INTRAT Model M."""
    from lightgbm import LGBMRegressor

    mcs = max(200, int(round(M_L1_PARAMS["min_child_frac"] * len(y_tr))))
    model = LGBMRegressor(
        n_estimators=M_N_EST,
        num_leaves=M_L1_PARAMS["num_leaves"],
        min_child_samples=mcs,
        learning_rate=M_LR,
        colsample_bytree=M_L1_PARAMS["colsample_bytree"],
        reg_lambda=M_L1_PARAMS["reg_lambda"],
        n_jobs=n_jobs,
        random_state=M_SEED,
        deterministic=True,
        force_col_wise=True,
        verbosity=-1,
    )
    model.fit(X_tr, y_tr)
    return model


def verify_model_m_poisoned_future(
    dates: np.ndarray,
    label_ends: np.ndarray,
    train_mask: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    refit_date: dt.date,
    next_refit_date: dt.date,
    n_jobs: int = 2,
) -> dict[str, Any]:
    """Poisoned-future invariance check for Model M: corrupting all future/embargo rows
    (`label_end >= t_k` or `date >= t_k`) MUST leave OOS predictions on `[t_k, t_next)` bit-identical."""
    rd = dates.astype("datetime64[D]")
    led = label_ends.astype("datetime64[D]")
    tk = np.datetime64(refit_date, "D")
    tn = np.datetime64(next_refit_date, "D")

    tr_idx = np.flatnonzero(train_mask & (led < tk))
    pr_idx = np.flatnonzero((rd >= tk) & (rd < tn))
    assert len(tr_idx) > 0 and len(pr_idx) > 0
    assert np.all(led[tr_idx] < tk), "CAUSALITY VIOLATION in Model M training!"

    m_clean = fit_model_m(X[tr_idx], y[tr_idx], n_jobs=n_jobs)
    p_clean = m_clean.predict(X[pr_idx]).astype(np.float32)

    rng = np.random.default_rng(20261208)
    X_bad = X.copy()
    y_bad = y.copy()
    poison_y = led >= tk
    poison_x = ((led >= tk) & (rd < tk)) | (rd >= tn)
    y_bad[poison_y] = rng.normal(0.0, 1e4, size=int(np.sum(poison_y))).astype(np.float32)
    if np.any(poison_x):
        X_bad[poison_x] = rng.normal(0.0, 1e4, size=(int(np.sum(poison_x)), X.shape[1])).astype(np.float32)

    tr_bad = np.flatnonzero(train_mask & np.isfinite(y_bad) & (led < tk))
    assert np.array_equal(tr_idx, tr_bad), "Poisoning future rows changed Model M training indices!"
    m_bad = fit_model_m(X_bad[tr_bad], y_bad[tr_bad], n_jobs=n_jobs)
    p_bad = m_bad.predict(X_bad[pr_idx]).astype(np.float32)

    max_diff = float(np.max(np.abs(p_clean.astype(np.float64) - p_bad.astype(np.float64))))
    if max_diff > 0.0:
        raise AssertionError(f"POISONED-FUTURE LEAK IN MODEL M at {refit_date}: max_diff={max_diff:.3e}")
    return {
        "refit_date": refit_date.isoformat(),
        "n_train": int(len(tr_idx)),
        "n_pred": int(len(pr_idx)),
        "max_abs_diff": max_diff,
        "bit_identical": bool(np.array_equal(p_clean, p_bad)),
    }


def train_and_predict_model_m(
    df: pl.DataFrame,
    decision_time: str,
    eval_years: list[int],
    ckpt_path: Path,
    n_jobs: int,
    *,
    run_poison_check: bool = True,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Train yearly expanding LightGBM Model M from 2011 and predict OOS on `eval_years`."""
    meta_path = ckpt_path.with_suffix(".meta.json")
    if ckpt_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("eval_years") == eval_years and meta.get("decision_time") == decision_time:
            print(f"[Model M {decision_time}] Loaded checkpoint {ckpt_path.name}", flush=True)
            return pl.read_parquet(ckpt_path), meta

    t0 = time.perf_counter()
    fcols = feature_columns_for_decision(decision_time)
    ycol = f"y_{decision_time}"

    rd = df["date"].to_numpy().astype("datetime64[D]")
    led = compute_intrat_label_end_dates(rd)
    y = df[ycol].to_numpy().astype(np.float32)
    elig_prev = df["eligible_prev"].fill_null(False).to_numpy().astype(bool)
    is_trad = df["is_tradable"].fill_null(False).to_numpy().astype(bool)
    train_ok = elig_prev & is_trad & np.isfinite(y)

    yhat = np.full(len(df), np.nan, dtype=np.float32)

    fold_logs: list[dict[str, Any]] = []
    poison_res: dict[str, Any] | None = None

    for yr in eval_years:
        tf = time.perf_counter()
        t_k = dt.date(yr, 1, 1)
        t_next = dt.date(yr + 1, 1, 1)
        tk_64 = np.datetime64(t_k, "D")
        tn_64 = np.datetime64(t_next, "D")

        tr_idx = np.flatnonzero(train_ok & (led < tk_64))
        pr_idx = np.flatnonzero((rd >= tk_64) & (rd < tn_64))
        if len(tr_idx) == 0 or len(pr_idx) == 0:
            continue
        assert np.all(led[tr_idx] < tk_64), f"Purge violation in M({decision_time}) year {yr}"

        X_tr = df[tr_idx].select(fcols).to_numpy().astype(np.float32, copy=False)
        model = fit_model_m(X_tr, y[tr_idx], n_jobs=n_jobs)
        del X_tr
        gc.collect()
        X_pr = df[pr_idx].select(fcols).to_numpy().astype(np.float32, copy=False)
        yhat[pr_idx] = model.predict(X_pr).astype(np.float32)
        del X_pr
        fold_logs.append(
            {
                "year": yr,
                "n_train": int(len(tr_idx)),
                "n_pred": int(len(pr_idx)),
                "max_train_date": rd[tr_idx].max().item().isoformat(),
                "max_train_label_end": led[tr_idx].max().item().isoformat(),
                "sec": round(time.perf_counter() - tf, 1),
            }
        )
        print(
            f"[Model M {decision_time}] year={yr} n_train={len(tr_idx):,} n_pred={len(pr_idx):,} "
            f"{time.perf_counter() - tf:.1f}s",
            flush=True,
        )
        del model
        gc.collect()

    if run_poison_check and eval_years:
        yr0 = eval_years[0]
        tk0, tn0 = dt.date(yr0, 1, 1), dt.date(yr0 + 1, 1, 1)
        sub_mask = (rd >= np.datetime64(dt.date(max(2011, yr0 - 2), 1, 1), "D")) & (
            rd <= np.datetime64(dt.date(yr0, 2, 15), "D")
        )
        sub_idx = np.flatnonzero(sub_mask)
        if len(sub_idx) > 0:
            X_sub = df[sub_idx].select(fcols).to_numpy().astype(np.float32, copy=False)
            poison_res = verify_model_m_poisoned_future(
                rd[sub_idx],
                led[sub_idx],
                train_ok[sub_idx],
                X_sub,
                y[sub_idx],
                tk0,
                min(tn0, dt.date(yr0, 2, 1)),
                n_jobs=min(n_jobs, 4),
            )
            del X_sub
            print(f"[Model M {decision_time}] Poisoned-future check: {poison_res}", flush=True)

    gc.collect()

    pred_df = (
        df.select("date", "symbol")
        .with_columns(pl.Series(f"yhat_{decision_time}", yhat, dtype=pl.Float32))
        .filter(pl.col(f"yhat_{decision_time}").is_finite())
    )
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = ckpt_path.with_suffix(".tmp.parquet")
    pred_df.write_parquet(tmp_p, compression="zstd")
    os.replace(tmp_p, ckpt_path)

    meta = {
        "decision_time": decision_time,
        "eval_years": eval_years,
        "n_features": len(fcols),
        "feature_cols": fcols,
        "folds": fold_logs,
        "poisoned_future_check": poison_res,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    _write_json_atomic(meta_path, meta)
    return pred_df, meta


# =============================================================================
# 2. Base Module B Book Extraction (100% & 80% Cash-Sleeve for 反T)
# =============================================================================

def extract_base_book_isolated(
    span: str,
    data_root: Path | None,
    ckpt_dir: Path,
    *,
    exposure: float = 1.0,
) -> dict[str, Any]:
    """Run `extract_base_book` in an isolated subprocess so `p0_1_tick_cost`'s 3.9 GiB daemon
    watchdog exits cleanly once the base Module B checkpoints are written."""
    tag = "base100" if exposure >= 0.999 else f"base{int(round(exposure * 100))}"
    nav_p = ckpt_dir / f"{span}_{tag}_nav.parquet"
    held_p = ckpt_dir / f"{span}_{tag}_held.parquet"
    exits_p = ckpt_dir / f"{span}_{tag}_exits.parquet"
    if not (nav_p.exists() and held_p.exists() and exits_p.exists()):
        cmd = [
            sys.executable,
            "-m",
            "research_reframe.l7.intrat.study_intrat",
            "--output-dir",
            str(ckpt_dir.parent),
            "--extract-base-only",
            f"{span}:{exposure}",
        ]
        if data_root is not None:
            cmd.extend(["--data-root", str(data_root)])
        subprocess.run(cmd, check=True)
    return {
        "nav_df": pl.read_parquet(nav_p),
        "held_df": pl.read_parquet(held_p),
        "exits_df": pl.read_parquet(exits_p),
    }


def extract_base_book(
    span: str,
    histx_paths: dict[str, Path],
    ckpt_dir: Path,
    *,
    exposure: float = 1.0,
) -> dict[str, Any]:
    """Run canonical EXEC_v2 Module B StdB (read-only hook) to capture daily NAV & held-at-10:00 shares."""
    tag = "base100" if exposure >= 0.999 else f"base{int(round(exposure * 100))}"
    nav_p = ckpt_dir / f"{span}_{tag}_nav.parquet"
    held_p = ckpt_dir / f"{span}_{tag}_held.parquet"
    exits_p = ckpt_dir / f"{span}_{tag}_exits.parquet"
    if nav_p.exists() and held_p.exists() and exits_p.exists():
        print(f"[base_book] Loaded cached {span} {tag}", flush=True)
        return {
            "nav_df": pl.read_parquet(nav_p),
            "held_df": pl.read_parquet(held_p),
            "exits_df": pl.read_parquet(exits_p),
        }

    t0 = time.perf_counter()
    bundle = load_histx_span(span, histx_paths, include_secondaries_aux=False)
    dates, sid, a = bundle["prepared"]
    inv_sid = {v: k for k, v in sid.items()}
    eval_start = dt.date(2013, 1, 4) if span == "discovery" else dt.date(2022, 1, 4)
    max_date = DISCOVERY_MAX_DATE if span == "discovery" else MAX_INTRAT_DATE

    held_rows: list[dict[str, Any]] = []

    def _capture_held_day_end(i: int, pos_dict: dict[int, dict[str, Any]], arrs: dict[str, np.ndarray], aux_: dict[str, np.ndarray]) -> list[tuple[int, str]]:
        d_cur = dates[i].date()
        if d_cur < eval_start or d_cur > max_date:
            return []
        for s_idx, pos in pos_dict.items():
            # Strictly T+1 compliant: bought strictly before day i, survived open(i) exits!
            entry_i = int(pos["entry_i"])
            if entry_i >= i:
                continue
            fac = float(arrs["factor"][i, s_idx])
            if not (np.isfinite(fac) and fac > 0.0):
                continue
            raw_qty = int(round(float(pos["qty"]) * fac))
            if raw_qty <= 0:
                continue
            held_rows.append(
                {
                    "date": d_cur,
                    "symbol": inv_sid[s_idx],
                    "qty_base": raw_qty,
                    "hold_age": int(i - entry_i),
                }
            )
        return []

    total_cap = 1_000_000.0
    invest_cap = total_cap * float(exposure)
    cash_sleeve = total_cap - invest_cap
    policy = LoserExitPolicy(m=100, h=5, exit_mode="percentile", exit_q=0.30, capital=invest_cap)
    cfg = replace(EXEC_V2_DEFAULT, record_trades=True, record_positions=False, record_attribution=False)

    df_nav, stats = run_exec_v2_ledger(
        bundle["prepared"],
        bundle["signals"],
        bundle["sg_map"],
        policy=policy,
        cfg=cfg,
        aux=bundle["aux"],
        max_allowed_date=max_date,
        overlay_day_end_fn=_capture_held_day_end,
    )

    nav_pl = (
        pl.from_pandas(df_nav[["date", "nav", "cash", "positions"]])
        .with_columns(
            pl.col("date").cast(pl.Date),
            (pl.col("nav").cast(pl.Float64) + cash_sleeve).alias("nav"),
            (pl.col("cash").cast(pl.Float64) + cash_sleeve).alias("cash"),
        )
    )
    assert_date_le(nav_pl["date"], f"base_nav_{span}", cap=max_date)

    held_pl = (
        pl.DataFrame(held_rows, schema={"date": pl.Date, "symbol": pl.Utf8, "qty_base": pl.Int64, "hold_age": pl.Int32})
        if held_rows
        else pl.DataFrame(schema={"date": pl.Date, "symbol": pl.Utf8, "qty_base": pl.Int64, "hold_age": pl.Int32})
    )
    trades_pd = stats.get("trades_df")
    if trades_pd is not None and len(trades_pd) > 0:
        exits_pl = (
            pl.from_pandas(trades_pd[trades_pd["side"] == "sell"][["date", "symbol"]])
            .with_columns(pl.col("date").cast(pl.Date))
            .unique()
        )
    else:
        exits_pl = pl.DataFrame(schema={"date": pl.Date, "symbol": pl.Utf8})

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    nav_pl.write_parquet(nav_p, compression="zstd")
    held_pl.write_parquet(held_p, compression="zstd")
    exits_pl.write_parquet(exits_p, compression="zstd")
    print(
        f"[base_book] {span} {tag}: {len(nav_pl)} days, {len(held_pl):,} held stock-days "
        f"({time.perf_counter() - t0:.1f}s)",
        flush=True,
    )
    del bundle
    gc.collect()
    return {"nav_df": nav_pl, "held_df": held_pl, "exits_df": exits_pl}


# =============================================================================
# 3. Coupled Daily NAV T-Ledger Simulation (正T & 反T)
# =============================================================================

@dataclass
class _OpenCarry:
    symbol: str
    qty: int
    sell_date: dt.date
    sell_px: float
    sell_factor: float
    sell_fee: float
    days_blocked: int = 0
    is_fan_t: bool = False  # False=正T (short obligation), True=反T (long obligation)


def _prepare_market_lookup(
    cache_df: pl.DataFrame,
    base_exits_df: pl.DataFrame,
) -> tuple[list[dt.date], dict[dt.date, dict[str, dict[str, Any]]], dict[str, list[tuple[dt.date, dict[str, Any]]]], set[tuple[dt.date, str]]]:
    """Build compact per-day dict lookup over held/active symbols for ultra-fast simulation."""
    exits_set = set(zip(base_exits_df["date"].to_list(), base_exits_df["symbol"].to_list()))
    u_dates = sorted(cache_df["date"].unique().to_list())
    by_day: dict[dt.date, dict[str, dict[str, Any]]] = {}
    by_sym: dict[str, list[tuple[dt.date, dict[str, Any]]]] = {}

    cols = [c for c in [
        "date", "symbol", "official_open", "close_daily", "amount_daily", "factor", "reference_close",
        "is_tradable", "vol20_prev", "size_proxy_prev", "st_proxy_prev", "ipo_age_days", "ipo_pre_2020",
        "board_id", "limit_up_px", "limit_down_px", "l1_rank_prev", "vol20_terc_prev", "ret30_terc",
        "close_1000", "vwap_0931_1000", "vwap_1002_1006", "amt_1002_1006", "vol_1002_1006", "open_1002",
        "min_close_1002_1006", "max_close_1002_1006",
        "close_0945", "vwap_0931_0945", "vwap_0947_0951", "amt_0947_0951", "vol_0947_0951",
        "min_close_0947_0951", "max_close_0947_0951",
        "close_1030", "vwap_0931_1030", "vwap_1032_1036", "amt_1032_1036", "vol_1032_1036",
        "min_close_1032_1036", "max_close_1032_1036",
        "vwap_1451_1455", "amt_1451_1455", "vol_1451_1455", "open_1451",
        "min_close_1451_1455", "max_close_1451_1455",
        "min_low_ex_lu_1007_1450", "max_high_ex_ld_1007_1450",
        "min_low_ex_lu_0952_1450", "min_low_ex_lu_1037_1450",
        "r_pct_30m", "r_pct_15m", "r_pct_60m",
        "yhat_1000", "yhat_0945", "yhat_1030",
    ] if c in cache_df.columns]

    sub = cache_df.select(cols).sort(["date", "symbol"])
    for row in sub.iter_rows(named=True):
        d = row["date"]
        s = row["symbol"]
        by_day.setdefault(d, {})[s] = row
        by_sym.setdefault(s, []).append((d, row))
    return u_dates, by_day, by_sym, exits_set


def simulate_intrat_book(
    *,
    eval_dates: list[dt.date],
    base_nav_map: dict[dt.date, float],
    base_cash_map: dict[dt.date, float],
    held_by_day: dict[dt.date, list[tuple[str, int, int]]],  # sym -> (sym, qty_base, hold_age)
    mkt_by_day: dict[dt.date, dict[str, dict[str, Any]]],
    base_exits_set: set[tuple[dt.date, str]],
    signal_selector: Any,  # callable(d, held_list, day_mkt) -> list[tuple[str, int, int]]
    frac: float = 1.0,
    decision_time: str = "1000",
    cost_spec: CostSpec = COST_PRIMARY,
    limit_buyback_theta: float | None = None,
    arrival_px: bool = False,
    near_limit50: bool = False,
    is_fan_t: bool = False,
    ref_base100_nav_map: dict[dt.date, float] | None = None,
    exchange_filter: str | None = None,  # None | 'SZ' | 'SH'
    ex_bse: bool = False,
) -> dict[str, Any]:
    """Run coupled daily NAV ledger for one INTRAT specification, returning daily Δg_d & trade stats."""
    nav_ref_map = ref_base100_nav_map if ref_base100_nav_map is not None else base_nav_map

    # Window column keys by decision_time
    if decision_time == "1000":
        c_dec, c_vw_m, c_amt_m, c_vol_m, c_min_m, c_max_m, c_arr_m, c_low_aft = (
            "close_1000", "vwap_1002_1006", "amt_1002_1006", "vol_1002_1006",
            "min_close_1002_1006", "max_close_1002_1006", "open_1002", "min_low_ex_lu_1007_1450",
        )
    elif decision_time == "0945":
        c_dec, c_vw_m, c_amt_m, c_vol_m, c_min_m, c_max_m, c_arr_m, c_low_aft = (
            "close_0945", "vwap_0947_0951", "amt_0947_0951", "vol_0947_0951",
            "min_close_0947_0951", "max_close_0947_0951", "vwap_0947_0951", "min_low_ex_lu_0952_1450",
        )
    elif decision_time == "1030":
        c_dec, c_vw_m, c_amt_m, c_vol_m, c_min_m, c_max_m, c_arr_m, c_low_aft = (
            "close_1030", "vwap_1032_1036", "amt_1032_1036", "vol_1032_1036",
            "min_close_1032_1036", "max_close_1032_1036", "vwap_1032_1036", "min_low_ex_lu_1037_1450",
        )
    else:
        raise ValueError(decision_time)

    cum_t_cash: float = 0.0
    open_carries: dict[str, _OpenCarry] = {}
    last_known_adj_close: dict[str, float] = {}

    daily_dg: list[float] = []
    daily_g_base: list[float] = []
    daily_g_treat: list[float] = []
    daily_dates: list[dt.date] = []
    daily_nav_treat: list[float] = []
    daily_nav_base: list[float] = []

    # Counters & per-trade diagnostics
    n_signaled = 0
    n_lot_skipped = 0
    n_sell_blocked = 0
    n_trades_executed = 0
    n_restore_failed = 0
    n_limit_buyback_filled = 0
    total_gross_rmb = 0.0
    total_fee_rmb = 0.0
    total_notional_rmb = 0.0
    total_restore_fail_net_rmb = 0.0
    trade_gross_bps: list[float] = []
    trade_net_bps: list[float] = []
    hits = 0

    prev_nav_t: float | None = None
    prev_nav_b: float | None = None

    for d in eval_dates:
        nav_b_own = base_nav_map.get(d)
        nav_b_ref = nav_ref_map.get(d)
        if nav_b_own is None or nav_b_ref is None:
            continue
        day_mkt = mkt_by_day.get(d, {})

        # Update last known adjusted close for any active carries
        for s_c, car in open_carries.items():
            row_c = day_mkt.get(s_c)
            if row_c is not None and row_c["close_daily"] is not None and row_c["factor"] is not None:
                c_v = float(row_c["close_daily"])
                f_v = float(row_c["factor"])
                if np.isfinite(c_v) and np.isfinite(f_v) and c_v > 0.0 and f_v > 0.0:
                    last_known_adj_close[s_c] = c_v * f_v

        # 1. Resolve open carries at open(d) (supports consecutive limit-up 连板 & limit-down carry!)
        for s_c in list(open_carries.keys()):
            car = open_carries[s_c]
            row_c = day_mkt.get(s_c)
            if row_c is None:
                car.days_blocked += 1
                continue
            day_rec = {
                "date": d,
                "open": row_c["official_open"] if row_c["official_open"] is not None else np.nan,
                "close": row_c["close_daily"] if row_c["close_daily"] is not None else np.nan,
                "amount": row_c["amount_daily"] if row_c["amount_daily"] is not None else 0.0,
                "factor": row_c["factor"] if row_c["factor"] is not None else np.nan,
                "reference_close": row_c["reference_close"] if row_c["reference_close"] is not None else np.nan,
                "is_st": bool(row_c["st_proxy_prev"]) if row_c["st_proxy_prev"] is not None else False,
                "ipo_age_days": float(row_c["ipo_age_days"]) if row_c["ipo_age_days"] is not None else 999.0,
                "ipo_pre_2020": bool(row_c["ipo_pre_2020"]) if row_c["ipo_pre_2020"] is not None else True,
                "base_exited_at_open": (d, s_c) in base_exits_set,
            }
            if not car.is_fan_t:
                res_c = resolve_carry_buyback_sequence(
                    symbol=s_c, sell_date=car.sell_date, sell_factor=car.sell_factor, subsequent_days=[day_rec]
                )
                if res_c["filled"]:
                    p_buy_adj = float(res_c["fill_px_adj_to_sell_day"])
                    notional_b = car.qty * p_buy_adj
                    if res_c["settled_by_base_exit"]:
                        fee_b = 0.0
                    else:
                        sig = float(row_c["vol20_prev"]) if row_c["vol20_prev"] is not None else 0.02
                        amt = float(row_c["size_proxy_prev"]) if row_c["size_proxy_prev"] is not None else 1e7
                        fee_b = compute_leg_fees(notional_b, float(res_c["fill_px_raw"]), sig, amt, False, d, cost_spec)["total"]
                    cum_t_cash -= notional_b + fee_b
                    gross_pnl = car.qty * (car.sell_px - p_buy_adj)
                    net_pnl = gross_pnl - car.sell_fee - fee_b
                    not_s = car.qty * car.sell_px
                    total_gross_rmb += gross_pnl
                    total_fee_rmb += car.sell_fee + fee_b
                    total_notional_rmb += not_s
                    total_restore_fail_net_rmb += net_pnl
                    trade_gross_bps.append(gross_pnl / not_s * 1e4)
                    trade_net_bps.append(net_pnl / not_s * 1e4)
                    if net_pnl > 0.0:
                        hits += 1
                    del open_carries[s_c]
                else:
                    car.days_blocked += 1
            else:
                res_c = resolve_fan_t_carry_sell_sequence(
                    symbol=s_c, buy_date=car.sell_date, buy_factor=car.sell_factor, subsequent_days=[day_rec]
                )
                if res_c["filled"]:
                    p_sell_adj = float(res_c["fill_px_adj_to_buy_day"])
                    notional_s = car.qty * p_sell_adj
                    sig = float(row_c["vol20_prev"]) if row_c["vol20_prev"] is not None else 0.02
                    amt = float(row_c["size_proxy_prev"]) if row_c["size_proxy_prev"] is not None else 1e7
                    fee_s = compute_leg_fees(notional_s, float(res_c["fill_px_raw"]), sig, amt, True, d, cost_spec)["total"]
                    cum_t_cash += notional_s - fee_s
                    gross_pnl = car.qty * (p_sell_adj - car.sell_px)
                    net_pnl = gross_pnl - car.sell_fee - fee_s
                    not_b = car.qty * car.sell_px
                    total_gross_rmb += gross_pnl
                    total_fee_rmb += car.sell_fee + fee_s
                    total_notional_rmb += not_b
                    total_restore_fail_net_rmb += net_pnl
                    trade_gross_bps.append(gross_pnl / not_b * 1e4)
                    trade_net_bps.append(net_pnl / not_b * 1e4)
                    if net_pnl > 0.0:
                        hits += 1
                    del open_carries[s_c]
                else:
                    car.days_blocked += 1

        # 2. Filter eligible held names for today's T decisions
        held_today_raw = held_by_day.get(d, [])
        held_elig: list[tuple[str, int, int]] = []
        for s_h, q_h, age_h in held_today_raw:
            if s_h in open_carries:
                continue
            if ex_bse and classify_board_sym(s_h) == "bse":
                continue
            if exchange_filter == "SZ" and not s_h.endswith(".XSHE"):
                continue
            if exchange_filter == "SH" and not s_h.endswith(".XSHG"):
                continue
            row_h = day_mkt.get(s_h)
            if row_h is None or not bool(row_h.get("is_tradable", False)):
                continue
            held_elig.append((s_h, q_h, age_h))

        # Select signaled trades
        picks = signal_selector(d, held_elig, day_mkt)
        avail_fan_cash = float(base_cash_map.get(d, 0.0)) + cum_t_cash if is_fan_t else float("inf")

        for s_p, q_base, _age in picks:
            n_signaled += 1
            q_t = lot_round_t_shares(q_base, frac, s_p)
            if q_t <= 0:
                n_lot_skipped += 1
                continue
            row = day_mkt[s_p]
            fac_d = float(row["factor"]) if row["factor"] is not None else 1.0
            sig = float(row["vol20_prev"]) if row["vol20_prev"] is not None else 0.02
            amt_d = float(row["size_proxy_prev"]) if row["size_proxy_prev"] is not None else 1e7
            lim_u = float(row["limit_up_px"]) if row["limit_up_px"] is not None else float("nan")
            lim_d = float(row["limit_down_px"]) if row["limit_down_px"] is not None else float("nan")
            ref_c = float(row["reference_close"]) if row["reference_close"] is not None else float("nan")
            is_st = bool(row["st_proxy_prev"]) if row["st_proxy_prev"] is not None else False
            ipo_age = float(row["ipo_age_days"]) if row["ipo_age_days"] is not None else 999.0
            ipo_pre = bool(row["ipo_pre_2020"]) if row["ipo_pre_2020"] is not None else True

            px_dec = float(row[c_dec]) if row.get(c_dec) is not None else float("nan")
            px_m_raw = row.get(c_arr_m if arrival_px else c_vw_m)
            px_m = float(px_m_raw) if px_m_raw is not None else float("nan")
            vol_m = float(row[c_vol_m]) if row.get(c_vol_m) is not None else 0.0
            amt_m = float(row[c_amt_m]) if row.get(c_amt_m) is not None else 0.0
            min_m = float(row[c_min_m]) if row.get(c_min_m) is not None else float("nan")
            max_m = float(row[c_max_m]) if row.get(c_max_m) is not None else float("nan")

            px_r_raw = row.get("open_1451" if arrival_px else "vwap_1451_1455")
            px_r = float(px_r_raw) if px_r_raw is not None else float("nan")
            vol_r = float(row["vol_1451_1455"]) if row.get("vol_1451_1455") is not None else 0.0
            amt_r = float(row["amt_1451_1455"]) if row.get("amt_1451_1455") is not None else 0.0
            min_r = float(row["min_close_1451_1455"]) if row.get("min_close_1451_1455") is not None else float("nan")
            max_r = float(row["max_close_1451_1455"]) if row.get("max_close_1451_1455") is not None else float("nan")

            est_notional = q_t * px_m if np.isfinite(px_m) else q_t * (px_dec if np.isfinite(px_dec) else 0.0)

            if not is_fan_t:
                ok_s, _why_s = check_zheng_t_sell_fillable(
                    close_decision=px_dec,
                    window_vwap=px_m,
                    window_vol=vol_m,
                    window_amt=amt_m,
                    window_min_close=min_m,
                    limit_up_px=lim_u,
                    limit_down_px=lim_d,
                    notional=est_notional,
                    symbol=s_p,
                    trade_date=d,
                    near_limit50=near_limit50,
                    reference_close=ref_c,
                    is_st=is_st,
                    ipo_age_days=ipo_age,
                    ipo_pre_2020=ipo_pre,
                )
                if not ok_s:
                    n_sell_blocked += 1
                    continue

                n_trades_executed += 1
                not_s = q_t * px_m
                fee_s = compute_leg_fees(not_s, px_m, sig, amt_d, True, d, cost_spec)["total"]
                cum_t_cash += not_s - fee_s

                # Check optional strict-through limit buyback first
                lim_filled = False
                p_buy = float("nan")
                if limit_buyback_theta is not None:
                    ml_aft = float(row[c_low_aft]) if row.get(c_low_aft) is not None else float("nan")
                    lim_filled, p_buy = check_strict_limit_buyback_fill(px_m, limit_buyback_theta, ml_aft)
                    if lim_filled:
                        n_limit_buyback_filled += 1

                if lim_filled:
                    not_b = q_t * p_buy
                    fee_b = compute_leg_fees(not_b, p_buy, sig, amt_d, False, d, cost_spec)["total"]
                    cum_t_cash -= not_b + fee_b
                    gross_pnl = q_t * (px_m - p_buy)
                    net_pnl = gross_pnl - fee_s - fee_b
                    total_gross_rmb += gross_pnl
                    total_fee_rmb += fee_s + fee_b
                    total_notional_rmb += not_s
                    trade_gross_bps.append(gross_pnl / not_s * 1e4)
                    trade_net_bps.append(net_pnl / not_s * 1e4)
                    if net_pnl > 0.0:
                        hits += 1
                else:
                    ok_r, _why_r = check_zheng_t_restore_fillable(
                        window_vwap=px_r,
                        window_vol=vol_r,
                        window_amt=amt_r,
                        window_max_close=max_r,
                        limit_up_px=lim_u,
                        notional=not_s,
                        symbol=s_p,
                        trade_date=d,
                        near_limit50=near_limit50,
                        reference_close=ref_c,
                        is_st=is_st,
                        ipo_age_days=ipo_age,
                        ipo_pre_2020=ipo_pre,
                    )
                    if ok_r:
                        not_b = q_t * px_r
                        fee_b = compute_leg_fees(not_b, px_r, sig, amt_d, False, d, cost_spec)["total"]
                        cum_t_cash -= not_b + fee_b
                        gross_pnl = q_t * (px_m - px_r)
                        net_pnl = gross_pnl - fee_s - fee_b
                        total_gross_rmb += gross_pnl
                        total_fee_rmb += fee_s + fee_b
                        total_notional_rmb += not_s
                        trade_gross_bps.append(gross_pnl / not_s * 1e4)
                        trade_net_bps.append(net_pnl / not_s * 1e4)
                        if net_pnl > 0.0:
                            hits += 1
                    else:
                        n_restore_failed += 1
                        open_carries[s_p] = _OpenCarry(
                            symbol=s_p, qty=q_t, sell_date=d, sell_px=px_m, sell_factor=fac_d, sell_fee=fee_s, is_fan_t=False
                        )
                        if row["close_daily"] is not None:
                            last_known_adj_close[s_p] = float(row["close_daily"]) * fac_d
            else:
                # 反T: buy first at 10:02-10:06 using 20% cash sleeve, sell old shares at 14:51-14:55
                ok_b, _why_b = check_fan_t_buy_fillable(
                    close_decision=px_dec,
                    window_vwap=px_m,
                    window_vol=vol_m,
                    window_amt=amt_m,
                    window_max_close=max_m,
                    limit_up_px=lim_u,
                    limit_down_px=lim_d,
                    notional=est_notional,
                )
                if not ok_b:
                    n_sell_blocked += 1
                    continue
                not_b = q_t * px_m
                fee_b = compute_leg_fees(not_b, px_m, sig, amt_d, False, d, cost_spec)["total"]
                if not_b + fee_b > avail_fan_cash:
                    n_sell_blocked += 1
                    continue
                avail_fan_cash -= not_b + fee_b
                cum_t_cash -= not_b + fee_b
                n_trades_executed += 1

                ok_rs, _why_rs = check_fan_t_restore_sell_fillable(
                    window_vwap=px_r,
                    window_vol=vol_r,
                    window_min_close=min_r,
                    limit_down_px=lim_d,
                )
                if ok_rs:
                    not_s = q_t * px_r
                    fee_s = compute_leg_fees(not_s, px_r, sig, amt_d, True, d, cost_spec)["total"]
                    cum_t_cash += not_s - fee_s
                    gross_pnl = q_t * (px_r - px_m)
                    net_pnl = gross_pnl - fee_b - fee_s
                    total_gross_rmb += gross_pnl
                    total_fee_rmb += fee_b + fee_s
                    total_notional_rmb += not_b
                    trade_gross_bps.append(gross_pnl / not_b * 1e4)
                    trade_net_bps.append(net_pnl / not_b * 1e4)
                    if net_pnl > 0.0:
                        hits += 1
                else:
                    n_restore_failed += 1
                    open_carries[s_p] = _OpenCarry(
                        symbol=s_p, qty=q_t, sell_date=d, sell_px=px_m, sell_factor=fac_d, sell_fee=fee_b, is_fan_t=True
                    )
                    if row["close_daily"] is not None:
                        last_known_adj_close[s_p] = float(row["close_daily"]) * fac_d

        # 3. End-of-day mark-to-market NAV (exact coupled ledger!)
        carry_mtm = 0.0
        for s_c, car in open_carries.items():
            adj_c = last_known_adj_close.get(s_c, car.sell_px * car.sell_factor)
            px_in_sell_units = adj_c / car.sell_factor
            if not car.is_fan_t:
                carry_mtm -= car.qty * px_in_sell_units  # liability to buy back
            else:
                carry_mtm += car.qty * px_in_sell_units  # extra long inventory to sell

        nav_t_d = max(1.0, float(nav_b_own) + cum_t_cash + carry_mtm)
        if prev_nav_t is not None and prev_nav_b is not None:
            g_b = math.log(float(nav_b_ref) / prev_nav_b)
            g_t = math.log(nav_t_d / prev_nav_t)
            daily_dates.append(d)
            daily_g_base.append(g_b)
            daily_g_treat.append(g_t)
            daily_dg.append(g_t - g_b)
            daily_nav_base.append(float(nav_b_ref))
            daily_nav_treat.append(nav_t_d)
        prev_nav_t = nav_t_d
        prev_nav_b = float(nav_b_ref)

    n_days = max(1, len(daily_dates))
    arr_dg = np.asarray(daily_dg, dtype=np.float64)
    arr_nb = np.asarray(daily_nav_base, dtype=np.float64)
    arr_nt = np.asarray(daily_nav_treat, dtype=np.float64)

    def _mdd(nav_arr: np.ndarray) -> float:
        if nav_arr.size == 0:
            return 0.0
        peak = np.maximum.accumulate(nav_arr)
        return float(np.min(nav_arr / peak - 1.0))

    mdd_base = _mdd(arr_nb)
    mdd_treat = _mdd(arr_nt)
    delta_mdd = abs(mdd_treat) - abs(mdd_base)  # positive = worse MDD

    return {
        "dates": daily_dates,
        "dg": arr_dg,
        "g_base": np.asarray(daily_g_base, dtype=np.float64),
        "g_treat": np.asarray(daily_g_treat, dtype=np.float64),
        "nav_base": arr_nb,
        "nav_treat": arr_nt,
        "mdd_base": mdd_base,
        "mdd_treat": mdd_treat,
        "delta_mdd": delta_mdd,
        "stats": {
            "n_days": len(daily_dates),
            "n_signaled": n_signaled,
            "n_lot_skipped": n_lot_skipped,
            "lot_skip_rate": n_lot_skipped / max(n_signaled, 1),
            "n_sell_blocked": n_sell_blocked,
            "n_trades": n_trades_executed,
            "trades_per_day": n_trades_executed / float(n_days),
            "n_restore_failed": n_restore_failed,
            "restore_fail_rate": n_restore_failed / max(n_trades_executed, 1),
            "restore_fail_net_rmb": total_restore_fail_net_rmb,
            "n_limit_buyback_filled": n_limit_buyback_filled,
            "hit_rate": hits / max(len(trade_net_bps), 1),
            "mean_gross_bp": float(np.mean(trade_gross_bps)) if trade_gross_bps else 0.0,
            "mean_net_bp": float(np.mean(trade_net_bps)) if trade_net_bps else 0.0,
            "total_gross_rmb": total_gross_rmb,
            "total_fee_rmb": total_fee_rmb,
            "cost_share_of_gross": total_fee_rmb / max(abs(total_gross_rmb), 1e-9),
            "mean_cost_bp_rt": (total_fee_rmb / max(total_notional_rmb, 1e-9)) * 1e4,
        },
    }


# =============================================================================
# 4. Statistical Inference: HAC(10), Stationary Block Bootstrap, Holm, RW, MDE80
# =============================================================================

def newey_west_t(x: np.ndarray, lags: int = HAC_LAGS, seam_indices: Sequence[int] = ()) -> tuple[float, float, float]:
    """Newey-West HAC mean, SE, and t-stat; resets autocovariances across any `seam_indices` (e.g. ex-2015)."""
    v = np.asarray(x, dtype=np.float64)
    v = v[np.isfinite(v)]
    n = len(v)
    if n < 5:
        return float("nan"), float("nan"), float("nan")
    mu = float(np.mean(v))
    e = v - mu
    # Split into contiguous blocks at seam_indices
    cuts = [0] + sorted(c for c in seam_indices if 0 < c < n) + [n]
    var_sum = 0.0
    for c0, c1 in zip(cuts[:-1], cuts[1:]):
        eb = e[c0:c1]
        nb = len(eb)
        if nb == 0:
            continue
        var_sum += float(np.dot(eb, eb))
        L = min(lags, nb - 1)
        for lag in range(1, L + 1):
            w = 1.0 - lag / (lags + 1.0)
            var_sum += 2.0 * w * float(np.dot(eb[lag:], eb[:-lag]))
    var_mu = max(var_sum / (n * n), 1e-24)
    se = math.sqrt(var_mu)
    return mu, se, mu / se


def stationary_bootstrap_indices(n: int, b_draws: int, mean_block: float, seed: int, seam_indices: Sequence[int] = ()) -> np.ndarray:
    """Politis-Romano stationary block bootstrap index matrix `(b_draws, n)`, respecting calendar seams."""
    rng = np.random.default_rng(seed)
    p_new = 1.0 / max(mean_block, 1.0)
    cuts = [0] + sorted(c for c in seam_indices if 0 < c < n) + [n]
    out = np.empty((b_draws, n), dtype=np.int32)
    for b in range(b_draws):
        pos = 0
        for c0, c1 in zip(cuts[:-1], cuts[1:]):
            seg_n = c1 - c0
            if seg_n <= 0:
                continue
            idx = np.empty(seg_n, dtype=np.int32)
            cur = int(rng.integers(0, seg_n))
            for t in range(seg_n):
                if t > 0 and rng.random() < p_new:
                    cur = int(rng.integers(0, seg_n))
                elif t > 0:
                    cur = (cur + 1) % seg_n
                idx[t] = c0 + cur
            out[b, pos : pos + seg_n] = idx
            pos += seg_n
    return out


def evaluate_daily_series(
    dates: list[dt.date],
    dg: np.ndarray,
    *,
    boot_draws: int = BOOT_DRAWS_PRIMARY,
    seed: int = SEED_BOOT,
    seam_indices: Sequence[int] = (),
) -> dict[str, Any]:
    """Compute annual Δlog-growth (pp/yr), HAC(10) one-sided p, stationary bootstrap one-sided p, p_joint."""
    n = len(dg)
    if n < 10:
        return {"n_days": n, "ann_dg_pp": None, "hac_t": None, "p_hac": None, "p_boot": None, "p_joint": None}
    mu, se, t_hac = newey_west_t(dg, lags=HAC_LAGS, seam_indices=seam_indices)
    p_hac = float(1.0 - sp_stats.norm.cdf(t_hac)) if np.isfinite(t_hac) else 1.0

    # One-sided stationary bootstrap test under H0: mean(dg) = 0 (centered)
    b_idx = stationary_bootstrap_indices(n, boot_draws, BOOT_BLOCK, seed, seam_indices=seam_indices)
    centered = dg - mu
    boot_means = centered[b_idx].mean(axis=1)
    p_boot = float((1 + np.sum(boot_means >= mu)) / (boot_draws + 1))
    p_joint = max(p_hac, p_boot)
    return {
        "n_days": n,
        "ann_dg_pp": round(mu * TRADING_DAYS_YR * 100.0, 4),
        "hac_se_ann_pp": round(se * TRADING_DAYS_YR * 100.0, 4),
        "hac_t": round(t_hac, 4),
        "p_hac": round(p_hac, 6),
        "p_boot": round(p_boot, 6),
        "p_joint": round(p_joint, 6),
    }


def holm_adjust(pvals: dict[str, float]) -> dict[str, float]:
    """Exact Holm-Bonferroni step-down adjusted p-values."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: dict[str, float] = {}
    running_max = 0.0
    for rank, (k, p) in enumerate(items):
        val = min(1.0, (m - rank) * p)
        running_max = max(running_max, val)
        adj[k] = round(running_max, 6)
    return adj


def romano_wolf_stepdown(
    dg_matrix: dict[str, np.ndarray],
    *,
    boot_draws: int = BOOT_DRAWS_RW,
    seed: int = SEED_BOOT + 31,
) -> dict[str, float]:
    """One-sided Romano-Wolf stepdown p-values across K secondary arms sharing common day index."""
    names = list(dg_matrix.keys())
    K = len(names)
    if K == 0:
        return {}
    n = len(next(iter(dg_matrix.values())))
    M = np.column_stack([dg_matrix[nm] for nm in names])  # (n, K)
    obs_t = np.array([newey_west_t(M[:, j])[2] for j in range(K)], dtype=np.float64)
    obs_t = np.where(np.isfinite(obs_t), obs_t, -1e9)
    means = np.nanmean(M, axis=0)
    C = M - means[None, :]  # centered under H0

    b_idx = stationary_bootstrap_indices(n, boot_draws, BOOT_BLOCK, seed)
    boot_t = np.empty((boot_draws, K), dtype=np.float64)
    for b in range(boot_draws):
        Cb = C[b_idx[b]]
        mb = Cb.mean(axis=0)
        sb = Cb.std(axis=0, ddof=1) / math.sqrt(n)
        boot_t[b] = np.where(sb > 1e-15, mb / sb, 0.0)

    order = np.argsort(-obs_t)
    rw_p = np.ones(K, dtype=np.float64)
    prev_p = 0.0
    for r in range(K):
        rem = order[r:]
        max_b = np.max(boot_t[:, rem], axis=1)
        p_raw = float((1 + np.sum(max_b >= obs_t[order[r]])) / (boot_draws + 1))
        prev_p = max(prev_p, p_raw)
        rw_p[order[r]] = prev_p
    return {names[j]: round(float(rw_p[j]), 6) for j in range(K)}


def parse_placebo_block(spec: str) -> tuple[int, int]:
    """Parse 0-based `i/N` shard specification (`0 <= i < N`, `N >= 1`)."""
    parts = spec.strip().split("/")
    if len(parts) != 2:
        raise ValueError(f"Invalid --placebo-block {spec!r}; expected 'i/N' (0-based, e.g. '0/4')")
    idx, total = int(parts[0]), int(parts[1])
    if total < 1 or idx < 0 or idx >= total:
        raise ValueError(f"Invalid --placebo-block {spec!r}; require 0 <= i < N and N >= 1")
    return idx, total


def placebo_block_draw_indices(n_draws: int, block_idx: int, n_blocks: int) -> list[int]:
    """Contiguous disjoint partition of `0..n_draws-1` into `n_blocks` blocks."""
    lo = (block_idx * n_draws) // n_blocks
    hi = ((block_idx + 1) * n_draws) // n_blocks
    return list(range(lo, hi))


def placebo_draw_rng(seed_base: int, draw_idx: int) -> np.random.Generator:
    """Deterministic per-draw-index RNG so sharded placebo blocks merge bit-identically to unsharded."""
    return np.random.default_rng(np.random.SeedSequence([int(seed_base), int(draw_idx)]))


def summarize_placebo_draws(match_mode: str, draw_map: dict[int, float]) -> dict[str, Any]:
    """Summarize ordered per-draw-index placebo annualized Δg (pp/yr) values and treatment-blind MDE80."""
    ordered_keys = sorted(draw_map.keys())
    ann_dgs = np.array([float(draw_map[k]) for k in ordered_keys], dtype=np.float64)
    n_draws = len(ann_dgs)
    sd_pp = float(np.std(ann_dgs, ddof=1)) if n_draws > 1 else 0.0
    # Treatment-blind MDE80 (one-sided alpha=0.05, power=0.80 -> z_0.95 + z_0.80 = 2.4865)
    mde80_pp = (1.64485 + 0.84162) * sd_pp
    return {
        "match_mode": match_mode,
        "n_draws": n_draws,
        "mean_ann_dg_pp": round(float(np.mean(ann_dgs)), 4) if n_draws else 0.0,
        "sd_ann_dg_pp": round(sd_pp, 4),
        "mde80_pp": round(mde80_pp, 4),
        "descriptive_only_by_mde": bool(mde80_pp > 2.0),
        "q90_pp": round(float(np.percentile(ann_dgs, 90)), 4) if n_draws else 0.0,
        "q95_pp": round(float(np.percentile(ann_dgs, 95)), 4) if n_draws else 0.0,
        "draws": ann_dgs.tolist(),
        "draw_indices": ordered_keys,
    }


def merge_intrat_placebo_blocks(
    output_dir: Path,
    family_name: str,
    match_mode: str,
    n_draws: int,
    shard_dirs: Sequence[Path] = (),
) -> dict[str, Any]:
    """Merge all block or unsharded placebo checkpoints for `family_name` across `output_dir`
    (including `_kaggle/**/ckpts/placebo_blocks/`) and `shard_dirs`, asserting complete `0..n_draws-1` coverage."""
    roots = [output_dir, *[Path(d) for d in shard_dirs]]
    cands: list[Path] = []
    seen: set[Path] = set()
    for r in roots:
        if not r.exists():
            continue
        for pat in (f"placebo_{family_name}_b*of*.json", f"placebo_{family_name}.json"):
            for p in sorted(r.rglob(pat)):
                rp = p.resolve()
                if rp not in seen:
                    seen.add(rp)
                    cands.append(p)

    draw_map: dict[int, float] = {}
    for fp in cands:
        saved = json.loads(fp.read_text(encoding="utf-8"))
        for rec in saved.get("draws_indexed", []):
            draw_map[int(rec["draw_idx"])] = float(rec["ann_dg_pp"])

    missing = [k for k in range(n_draws) if k not in draw_map]
    if missing:
        raise FileNotFoundError(
            f"[INTRAT merge {family_name}] Missing {len(missing)}/{n_draws} placebo draws "
            f"(first 10 indices: {missing[:10]}) under {output_dir}"
        )
    return summarize_placebo_draws(match_mode, {k: draw_map[k] for k in range(n_draws)})


def run_matched_placebo(
    *,
    eval_dates: list[dt.date],
    base_nav_map: dict[dt.date, float],
    base_cash_map: dict[dt.date, float],
    held_by_day: dict[dt.date, list[tuple[str, int, int]]],
    mkt_by_day: dict[dt.date, dict[str, dict[str, Any]]],
    base_exits_set: set[tuple[dt.date, str]],
    target_counts_by_day: dict[dt.date, dict[tuple[int, int], int]],
    match_mode: str = "vol_board",  # 'vol_board' (primary) or 'ret30' (M diagnostic)
    n_draws: int = PLACEBO_DRAWS,
    seed: int = SEED_PLACEBO,
    cost_spec: CostSpec = COST_PRIMARY,
    draw_indices: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Run matched random-T placebo draws seeded strictly per draw index through the exact coupled NAV ledger."""
    indices = list(range(n_draws)) if draw_indices is None else [int(k) for k in draw_indices]
    draw_map: dict[int, float] = {}

    for draw_idx in indices:
        rng = placebo_draw_rng(seed, draw_idx)

        def _sel(d: dt.date, held_elig: list[tuple[str, int, int]], day_mkt: dict[str, dict[str, Any]]) -> list[tuple[str, int, int]]:
            req = target_counts_by_day.get(d)
            if not req or not held_elig:
                return []
            # Bucket held_elig by match cell
            buckets: dict[tuple[int, int], list[tuple[str, int, int]]] = {}
            for item in held_elig:
                row = day_mkt[item[0]]
                if match_mode == "vol_board":
                    key = (int(row.get("vol20_terc_prev", -1)), int(row.get("board_id", 0)))
                else:
                    key = (int(row.get("ret30_terc", -1)), 0)
                buckets.setdefault(key, []).append(item)

            chosen: list[tuple[str, int, int]] = []
            used: set[str] = set()
            for cell, k in req.items():
                pool = [it for it in buckets.get(cell, []) if it[0] not in used]
                if len(pool) < k:
                    # Fallback to remaining unused held names
                    extra = [it for it in held_elig if it[0] not in used and it not in pool]
                    pool = pool + extra
                take = min(k, len(pool))
                if take > 0:
                    idx = rng.choice(len(pool), size=take, replace=False)
                    for ix in idx:
                        chosen.append(pool[int(ix)])
                        used.add(pool[int(ix)][0])
            return chosen

        sim = simulate_intrat_book(
            eval_dates=eval_dates,
            base_nav_map=base_nav_map,
            base_cash_map=base_cash_map,
            held_by_day=held_by_day,
            mkt_by_day=mkt_by_day,
            base_exits_set=base_exits_set,
            signal_selector=_sel,
            frac=1.0,
            decision_time="1000",
            cost_spec=cost_spec,
        )
        draw_map[draw_idx] = float(np.mean(sim["dg"]) * TRADING_DAYS_YR * 100.0) if len(sim["dg"]) else 0.0

    return summarize_placebo_draws(match_mode, draw_map)


# =============================================================================
# 5. Signal Selectors, Diagnostics, & Lens Slice Evaluators
# =============================================================================

def make_r_selector(decision_time: str = "1000", direction: str = "fade") -> Any:
    r_col = {"1000": "r_pct_30m", "0945": "r_pct_15m", "1030": "r_pct_60m"}[decision_time]
    c_col = {"1000": "close_1000", "0945": "close_0945", "1030": "close_1030"}[decision_time]
    v_col = {"1000": "vwap_0931_1000", "0945": "vwap_0931_0945", "1030": "vwap_0931_1030"}[decision_time]

    def _sel(d: dt.date, held_elig: list[tuple[str, int, int]], day_mkt: dict[str, dict[str, Any]]) -> list[tuple[str, int, int]]:
        out = []
        for it in held_elig:
            row = day_mkt[it[0]]
            pct = row.get(r_col)
            px = row.get(c_col)
            vw = row.get(v_col)
            if pct is None or px is None or vw is None:
                continue
            if direction == "fade":
                if float(pct) >= 0.90 and float(px) > float(vw):
                    out.append(it)
            elif direction == "mom":
                if float(pct) <= 0.10:
                    out.append(it)
            elif direction == "fan_fade":
                # 反T (buy first on morning dip overshoot, sell at close): bottom decile & below VWAP
                if float(pct) <= 0.10 and float(px) < float(vw):
                    out.append(it)
        return out

    return _sel


def make_m_selector(
    decision_time: str = "1000",
    cost_spec: CostSpec = COST_PRIMARY,
    frac: float = 1.0,
    mode: str = "cost_thresh",  # 'cost_thresh' (primary) | 'rank10' | 'fan_cost_thresh'
) -> Any:
    ycol = f"yhat_{decision_time}"
    c_col = {"1000": "close_1000", "0945": "close_0945", "1030": "close_1030"}[decision_time]

    def _sel(d: dt.date, held_elig: list[tuple[str, int, int]], day_mkt: dict[str, dict[str, Any]]) -> list[tuple[str, int, int]]:
        scored = []
        for it in held_elig:
            s_p, q_base, _age = it
            row = day_mkt[s_p]
            yh = row.get(ycol)
            px = row.get(c_col)
            if yh is None or px is None or not (np.isfinite(yh) and np.isfinite(px) and px > 0.0):
                continue
            q_t = lot_round_t_shares(q_base, frac, s_p)
            notional = max(q_t, 100) * float(px)
            sig = float(row["vol20_prev"]) if row.get("vol20_prev") is not None else 0.02
            amt = float(row["size_proxy_prev"]) if row.get("size_proxy_prev") is not None else 1e7
            c_rt = estimate_roundtrip_cost_rate(notional, float(px), sig, amt, d, cost_spec)
            scored.append((it, float(yh), c_rt))

        if mode == "cost_thresh":
            return [it for it, yh, c_rt in scored if yh < -(c_rt + M_COST_MARGIN)]
        if mode == "fan_cost_thresh":
            return [it for it, yh, c_rt in scored if yh > (c_rt + M_COST_MARGIN)]
        if mode == "rank10":
            neg = [(it, yh) for it, yh, _ in scored if yh < 0.0]
            if not neg:
                return []
            neg.sort(key=lambda z: z[1])
            k_take = max(1, int(math.floor(0.10 * len(scored))))
            return [it for it, _ in neg[:k_take]]
        raise ValueError(mode)

    return _sel


def collect_target_counts(
    eval_dates: list[dt.date],
    held_by_day: dict[dt.date, list[tuple[str, int, int]]],
    mkt_by_day: dict[dt.date, dict[str, dict[str, Any]]],
    selector: Any,
    match_mode: str = "vol_board",
) -> dict[dt.date, dict[tuple[int, int], int]]:
    out: dict[dt.date, dict[tuple[int, int], int]] = {}
    for d in eval_dates:
        day_mkt = mkt_by_day.get(d, {})
        held_elig = [it for it in held_by_day.get(d, []) if it[0] in day_mkt and bool(day_mkt[it[0]].get("is_tradable", False))]
        picks = selector(d, held_elig, day_mkt)
        if not picks:
            continue
        cnts: dict[tuple[int, int], int] = {}
        for it in picks:
            row = day_mkt[it[0]]
            key = (
                (int(row.get("vol20_terc_prev", -1)), int(row.get("board_id", 0)))
                if match_mode == "vol_board"
                else (int(row.get("ret30_terc", -1)), 0)
            )
            cnts[key] = cnts.get(key, 0) + 1
        out[d] = cnts
    return out


def compute_lens_breakdown(
    sim: dict[str, Any],
    span: str,
    boot_draws: int,
) -> dict[str, Any]:
    """Evaluate Full, ex-2015, 2019-2021 (Discovery) / ex-ep (Replication), and per-year lenses."""
    dates = sim["dates"]
    dg = sim["dg"]
    res: dict[str, Any] = {
        "full": evaluate_daily_series(dates, dg, boot_draws=boot_draws, seed=SEED_BOOT),
        "mdd_base": round(sim["mdd_base"], 5),
        "mdd_treat": round(sim["mdd_treat"], 5),
        "delta_mdd_pp": round(sim["delta_mdd"] * 100.0, 4),
        "stats": sim["stats"],
    }

    if span == "discovery":
        # ex-2015 with explicit seam index between 2014-12 and 2016-01
        idx_ex15 = [k for k, d in enumerate(dates) if d.year != 2015]
        seam_pos = [
            j for j in range(1, len(idx_ex15))
            if dates[idx_ex15[j]].year >= 2016 and dates[idx_ex15[j - 1]].year <= 2014
        ]
        res["ex_2015"] = evaluate_daily_series(
            [dates[k] for k in idx_ex15], dg[idx_ex15], boot_draws=boot_draws, seed=SEED_BOOT + 1, seam_indices=seam_pos
        )
        idx_19_21 = [k for k, d in enumerate(dates) if 2019 <= d.year <= 2021]
        res["2019_2021"] = evaluate_daily_series(
            [dates[k] for k in idx_19_21], dg[idx_19_21], boot_draws=boot_draws, seed=SEED_BOOT + 2
        )
    else:
        idx_exep = [k for k, d in enumerate(dates) if not (EP_2024_START <= d <= EP_2024_END)]
        seam_ep = [
            j for j in range(1, len(idx_exep))
            if dates[idx_exep[j]] > EP_2024_END and dates[idx_exep[j - 1]] < EP_2024_START
        ]
        res["ex_ep"] = evaluate_daily_series(
            [dates[k] for k in idx_exep], dg[idx_exep], boot_draws=boot_draws, seed=SEED_BOOT + 3, seam_indices=seam_ep
        )

    # Per-year breakdown
    by_year: dict[str, Any] = {}
    for yr in sorted({d.year for d in dates}):
        iy = [k for k, d in enumerate(dates) if d.year == yr]
        mu, se, t_h = newey_west_t(dg[iy], lags=HAC_LAGS)
        by_year[str(yr)] = {
            "n_days": len(iy),
            "ann_dg_pp": round(mu * TRADING_DAYS_YR * 100.0, 4) if np.isfinite(mu) else None,
            "hac_t": round(t_h, 3) if np.isfinite(t_h) else None,
        }
    res["per_year"] = by_year
    return res


def compute_predictability_diagnostics(
    df_span: pl.DataFrame,
    held_df: pl.DataFrame,
) -> dict[str, Any]:
    """Compute §4 diagnostics: IC & calibration of ŷ vs y, and AUC of high-before-low after 10:00."""
    from sklearn.metrics import roc_auc_score

    held_keys = held_df.select("date", "symbol").unique().with_columns(pl.lit(True).alias("_is_held"))
    j = df_span.select("date", "symbol", "eligible_prev", "is_tradable", "y_1000", "yhat_1000", "r_pct_30m", "high_before_low_after_1000").join(
        held_keys, on=["date", "symbol"], how="left"
    ).with_columns(pl.col("_is_held").fill_null(False))

    out: dict[str, Any] = {}
    for slice_name, sub in [
        ("all_eligible", j.filter(pl.col("eligible_prev").fill_null(False) & pl.col("is_tradable").fill_null(False))),
        ("held_only", j.filter(pl.col("_is_held") & pl.col("is_tradable").fill_null(False))),
    ]:
        # Daily RankIC & calibration error of yhat_1000 vs y_1000
        sub_ic = sub.filter(pl.col("yhat_1000").is_finite() & pl.col("y_1000").is_finite())
        daily_ics: list[float] = []
        for g in sub_ic.partition_by("date", maintain_order=True):
            if len(g) < 20:
                continue
            r = float(sp_stats.spearmanr(g["yhat_1000"].to_numpy(), g["y_1000"].to_numpy()).statistic)
            if np.isfinite(r):
                daily_ics.append(r)
        ic_arr = np.asarray(daily_ics, dtype=np.float64)
        ic_mu, _, ic_t = newey_west_t(ic_arr, lags=HAC_LAGS) if len(ic_arr) >= 10 else (float("nan"), float("nan"), float("nan"))

        # High-before-low AUC after 10:00 (high before low -> stock falls after peak -> negative ŷ / high r_pct_30m)
        sub_hbl = sub.filter(pl.col("high_before_low_after_1000").is_not_null())
        y_hbl = sub_hbl["high_before_low_after_1000"].to_numpy().astype(int)
        auc_m = float("nan")
        auc_r = float("nan")
        if len(y_hbl) > 50 and len(np.unique(y_hbl)) == 2:
            ok_m = sub_hbl["yhat_1000"].is_finite().fill_null(False).to_numpy()
            if ok_m.sum() > 50 and len(np.unique(y_hbl[ok_m])) == 2:
                auc_m = float(roc_auc_score(y_hbl[ok_m], -sub_hbl["yhat_1000"].to_numpy()[ok_m]))
            ok_r = sub_hbl["r_pct_30m"].is_finite().fill_null(False).to_numpy()
            if ok_r.sum() > 50 and len(np.unique(y_hbl[ok_r])) == 2:
                auc_r = float(roc_auc_score(y_hbl[ok_r], sub_hbl["r_pct_30m"].to_numpy()[ok_r]))

        out[slice_name] = {
            "n_rows": int(len(sub_ic)),
            "unconditional_y_bp": round(float(sub_ic["y_1000"].mean()) * 1e4, 3) if len(sub_ic) else None,
            "mean_yhat_bp": round(float(sub_ic["yhat_1000"].mean()) * 1e4, 3) if len(sub_ic) else None,
            "calib_err_y_minus_yhat_bp": round(float((sub_ic["y_1000"] - sub_ic["yhat_1000"]).mean()) * 1e4, 3) if len(sub_ic) else None,
            "daily_rank_ic": round(ic_mu, 5) if np.isfinite(ic_mu) else None,
            "daily_rank_ic_hac_t": round(ic_t, 3) if np.isfinite(ic_t) else None,
            "hbl_base_rate": round(float(np.mean(y_hbl)), 4) if len(y_hbl) else None,
            "hbl_auc_neg_yhat": round(auc_m, 4) if np.isfinite(auc_m) else None,
            "hbl_auc_r_pct30m": round(auc_r, 4) if np.isfinite(auc_r) else None,
        }
    return out


# =============================================================================
# 6. Full Orchestration & Markdown Report
# =============================================================================

def render_intrat_report(summary: dict[str, Any]) -> str:
    """Render `REPORT_INTRAT.md` following L7_INTRAT_SYNTHESIS_v0.2 §5."""
    m = summary["meta"]
    lines = [
        "# L7 INTRAT (I069 / E058): Intraday T on Held Module B Positions — Report"
        + (" [SMOKE RUN]" if m["is_smoke"] else ""),
        "",
        f"- **Generated:** `{m['generated_at']}`",
        f"- **Spec:** `L7_INTRAT_SYNTHESIS_v0.2.md` (primary cost basis: `0.85‱` per side, no minimum fee `免五`, `0.1%→0.05%` stamp, `0.001%` transfer, `decision_v3` tick spread & impact).",
        f"- **Spans:** Discovery `2013–2021` (`<= 2021-12-31`), Replication `2022–2024` (`<= 2024-12-31`, IND1 §0 contamination applies).",
        f"- **Primary test unit:** Daily coupled book log-return increment `Δg_d`; `p_joint = max(HAC(10), StationaryBoot(block=20, B={m['boot_draws']}))`; Holm `m = 2`.",
        "",
    ]

    # Diagnostics first (Opus B6: IC of ŷ before trading results)
    lines.append("## 1. Model M Predictability Diagnostics (All Eligible vs Held-Only)")
    lines.append("")
    lines.append("| Span | Slice | Daily RankIC | HAC t | Uncond E[y] bp | Calib E[y-ŷ] bp | High-Before-Low AUC (-ŷ) | HBL AUC (R) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for sp in ("discovery", "replication"):
        diag = summary.get(sp, {}).get("diagnostics", {})
        for sl in ("all_eligible", "held_only"):
            if sl not in diag:
                continue
            d = diag[sl]
            lines.append(
                f"| `{sp}` | `{sl}` | {d['daily_rank_ic']} | {d['daily_rank_ic_hac_t']} | "
                f"{d['unconditional_y_bp']} | {d['calib_err_y_minus_yhat_bp']} | "
                f"{d['hbl_auc_neg_yhat']} | {d['hbl_auc_r_pct30m']} |"
            )
    lines.append("")

    # Primary headline table (§5: lead with yearly increment to Module B log-growth)
    lines.append("## 2. Primary Results: Yearly Δlog-growth Increment to Module B (pp/yr)")
    lines.append("")
    lines.append("| Signal | Disc Full (pp/yr) | HAC t | Holm p_joint | ex-2015 | 2019–2021 | ΔMDD (pp) | Placebo p | MDE80 (pp/yr) | Rep Full | Rep ex-BSE | Rep ex-ep | Verdict |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    verdicts = summary.get("verdicts", {})
    disc_prim = summary.get("discovery", {}).get("primaries", {})
    rep_prim = summary.get("replication", {}).get("primaries", {})
    for sig in ("R_fade", "M_primary", "Always_T"):
        if sig not in disc_prim:
            continue
        dp = disc_prim[sig]
        rp = rep_prim.get(sig, {})
        vd = verdicts.get(sig, {})
        pl_info = summary.get("discovery", {}).get("placebos", {}).get(sig, {})
        lines.append(
            f"| `{sig}` | {dp['full']['ann_dg_pp']} | {dp['full']['hac_t']} | {vd.get('holm_p_joint', 'n/a')} | "
            f"{dp.get('ex_2015', {}).get('ann_dg_pp', 'n/a')} (t={dp.get('ex_2015', {}).get('hac_t', 'n/a')}) | "
            f"{dp.get('2019_2021', {}).get('ann_dg_pp', 'n/a')} (t={dp.get('2019_2021', {}).get('hac_t', 'n/a')}) | "
            f"{dp['delta_mdd_pp']} | {vd.get('placebo_p', 'n/a')} | {pl_info.get('mde80_pp', 'n/a')} | "
            f"{rp.get('full', {}).get('ann_dg_pp', 'n/a')} | {rp.get('ex_bse', {}).get('full', {}).get('ann_dg_pp', 'n/a')} | "
            f"{rp.get('ex_ep', {}).get('ann_dg_pp', 'n/a')} | **{vd.get('verdict', 'BASELINE')}** |"
        )
    lines.append("")

    # Execution & Trade Stats (§5)
    lines.append("## 3. Trade Activity, Costs, Restore Failures, & Lot Skips (Discovery)")
    lines.append("")
    lines.append("| Signal | Trades/day | Hit Rate | Mean Gross (bp) | Mean Net (bp) | RT Cost (bp) | Cost Share | Restore Fails | Fail Net (RMB) | Lot Skip Rate |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for sig in ("R_fade", "M_primary", "Always_T"):
        if sig not in disc_prim:
            continue
        st = disc_prim[sig]["stats"]
        lines.append(
            f"| `{sig}` | {st['trades_per_day']:.2f} | {st['hit_rate']*100:.1f}% | "
            f"{st['mean_gross_bp']:+.2f} | {st['mean_net_bp']:+.2f} | {st['mean_cost_bp_rt']:.2f} | "
            f"{st['cost_share_of_gross']*100:.1f}% | {st['n_restore_failed']} ({st['restore_fail_rate']*100:.2f}%) | "
            f"{st['restore_fail_net_rmb']:+,.0f} | {st['lot_skip_rate']*100:.2f}% |"
        )
    lines.append("")

    # Era & Exchange Reporting (§3)
    lines.append("## 4. Era & Exchange Breakdown (SZ-only, SH pre/post 2018-08-20)")
    lines.append("")
    lines.append("| Signal | SZ-only (pp/yr) | SH pre-2018-08-20 (pp/yr) | SH post-2018-08-20 (pp/yr) |")
    lines.append("|---|---:|---:|---:|")
    era_d = summary.get("discovery", {}).get("era_exchange", {})
    for sig, er in era_d.items():
        lines.append(
            f"| `{sig}` | {er['sz_only']['ann_dg_pp']} (t={er['sz_only']['hac_t']}) | "
            f"{er['sh_pre_2018']['ann_dg_pp']} (t={er['sh_pre_2018']['hac_t']}) | "
            f"{er['sh_post_2018']['ann_dg_pp']} (t={er['sh_post_2018']['hac_t']}) |"
        )
    lines.append("")

    # Secondary Romano-Wolf table (§4)
    sec_d = summary.get("discovery", {}).get("secondaries", {})
    rw_p = summary.get("discovery", {}).get("secondary_rw_p", {})
    if sec_d:
        lines.append(f"## 5. Secondary Arms (Romano–Wolf Stepdown, K = {len(sec_d)}, Descriptive)")
        lines.append("")
        lines.append("| Secondary Arm | Disc Full (pp/yr) | HAC t | RW p-value | Trades/day | Mean Net (bp) | ΔMDD (pp) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for nm, sr in sec_d.items():
            lines.append(
                f"| `{nm}` | {sr['full']['ann_dg_pp']} | {sr['full']['hac_t']} | {rw_p.get(nm, 'n/a')} | "
                f"{sr['stats']['trades_per_day']:.2f} | {sr['stats']['mean_net_bp']:+.2f} | {sr['delta_mdd_pp']} |"
            )
        lines.append("")

    return "\n".join(lines)


def _save_placebo_block_ckpt(
    path: Path,
    family_name: str,
    match_mode: str,
    seed_base: int,
    n_draws_total: int,
    res_pl: dict[str, Any],
    block_meta: tuple[int, int] | None = None,
) -> None:
    draws_indexed = [
        {"draw_idx": int(k), "ann_dg_pp": float(v)}
        for k, v in zip(res_pl["draw_indices"], res_pl["draws"])
    ]
    payload: dict[str, Any] = {
        "family": family_name,
        "match_mode": match_mode,
        "seed_base": int(seed_base),
        "n_draws_total": int(n_draws_total),
        "n_done": len(draws_indexed),
        "draws_indexed": draws_indexed,
    }
    if block_meta is not None:
        payload["block"] = [int(block_meta[0]), int(block_meta[1])]
    _write_json_atomic(path, payload)


def _find_intrat_json(output_dir: Path, filename: str, shard_dirs: Sequence[Path] = ()) -> Path | None:
    roots = [output_dir, *[Path(d) for d in shard_dirs]]
    for r in roots:
        for cand_p in (r / "ckpts" / filename, r / filename):
            if cand_p.exists():
                return cand_p
        for cand in sorted(r.rglob(filename)):
            if cand.is_file():
                return cand
    return None


def build_intrat_verdicts_and_summary(
    *,
    disc_res: dict[str, Any],
    rep_res: dict[str, Any],
    output_dir: Path,
    boot_draws: int,
    placebo_draws: int,
    elapsed_sec: float,
) -> dict[str, Any]:
    """Compute Holm m=2 + 5-rule verdicts and write `intrat_summary.json` & `REPORT_INTRAT.md`."""
    raw_p = {
        "R_fade": float(disc_res["primaries"]["R_fade"]["full"]["p_joint"]),
        "M_primary": float(disc_res["primaries"]["M_primary"]["full"]["p_joint"]),
    }
    holm_p = holm_adjust(raw_p)

    verdicts: dict[str, Any] = {}
    for nm in ("R_fade", "M_primary"):
        dp = disc_res["primaries"][nm]
        rp = rep_res["primaries"][nm]
        pl_d = disc_res["placebos"][nm]
        obs_ann = float(dp["full"]["ann_dg_pp"])
        pl_draws = np.asarray(pl_d["draws"], dtype=np.float64)
        p_placebo = float((1 + np.sum(pl_draws >= obs_ann)) / (len(pl_draws) + 1))

        r1 = holm_p[nm] < 0.05
        r2 = (
            (dp["ex_2015"]["ann_dg_pp"] or -1.0) > 0.0
            and (dp["ex_2015"]["hac_t"] or -9.0) > 1.5
            and (dp["2019_2021"]["ann_dg_pp"] or -1.0) > 0.0
            and (dp["2019_2021"]["hac_t"] or -9.0) > 1.5
        )
        r3 = obs_ann > 0.0 and float(dp["delta_mdd_pp"]) <= 1.0
        r4 = p_placebo < 0.10
        r5 = all(
            (lens.get("ann_dg_pp") is not None and lens["ann_dg_pp"] >= 0.0 and (lens.get("hac_t") or -9.0) > -1.0)
            for lens in [rp["full"], rp["ex_bse"]["full"], rp["ex_ep"]]
        )
        mde_flag = bool(pl_d["descriptive_only_by_mde"])
        passed_all = r1 and r2 and r3 and r4 and r5
        verdict = "DESCRIPTIVE_ONLY_UNDERPOWERED" if mde_flag else ("PASS_CANDIDATE" if passed_all else "FAIL_CLOSED")
        verdicts[nm] = {
            "holm_p_joint": holm_p[nm],
            "placebo_p": round(p_placebo, 4),
            "mde80_pp": pl_d["mde80_pp"],
            "descriptive_only_by_mde": mde_flag,
            "rules": {"R1_holm": r1, "R2_ex15_1921": r2, "R3_pos_mdd": r3, "R4_placebo": r4, "R5_rep_norev": r5},
            "verdict": verdict,
        }

    disc_clean = {k: v for k, v in disc_res.items()}
    disc_clean["placebos"] = {
        k: {pk: pv for pk, pv in pl_obj.items() if pk not in ("draws", "draw_indices")}
        for k, pl_obj in disc_res.get("placebos", {}).items()
    }

    summary = {
        "meta": {
            "experiment_id": "E058",
            "idea_id": "I069",
            "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
            "is_smoke": False,
            "cost_basis": COST_PRIMARY.name,
            "secondary_rw_k": len(SECONDARY_RW_NAMES),
            "boot_draws": boot_draws,
            "placebo_draws": placebo_draws,
            "elapsed_sec": round(elapsed_sec, 1),
        },
        "discovery": disc_clean,
        "replication": rep_res,
        "verdicts": verdicts,
    }
    _write_json_atomic(output_dir / "intrat_summary.json", summary)
    (output_dir / "REPORT_INTRAT.md").write_text(render_intrat_report(summary), encoding="utf-8")
    return summary


def run_intrat_placebo_block(
    *,
    output_dir: Path,
    block_spec: str,
    data_root: Path | None = None,
    n_jobs: int = _DEFAULT_THREADS,
    placebo_draws: int = PLACEBO_DRAWS,
) -> dict[str, Any]:
    """Run ONLY placebo block `i/N` (0-based) for R_fade, M_primary, and M_ret30_diag and checkpoint."""
    t0 = time.perf_counter()
    b_idx, n_blocks = parse_placebo_block(block_spec)
    draw_indices = placebo_block_draw_indices(placebo_draws, b_idx, n_blocks)
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = output_dir / "ckpts"
    pl_dir = ckpt_dir / "placebo_blocks"
    pl_dir.mkdir(parents=True, exist_ok=True)
    paths = resolve_intrat_paths(data_root)
    assert paths.cache_11_21.exists(), f"Missing local minute cache: {paths.cache_11_21}"

    df_11_21 = pl.read_parquet(paths.cache_11_21)
    assert_date_le(df_11_21["date"], "cache_11_21", cap=DISCOVERY_MAX_DATE)
    df_11_21 = add_derived_intraday_features(df_11_21)

    mp_disc, _ = train_and_predict_model_m(
        df_11_21,
        "1000",
        list(range(2013, 2022)),
        ckpt_dir / "model_m_1000_discovery.parquet",
        n_jobs=n_jobs,
        run_poison_check=False,
    )
    df_11_21 = df_11_21.join(mp_disc, on=["date", "symbol"], how="left")
    drop_heavy = [
        c for c in df_11_21.columns
        if c.startswith(("mr_", "vs_", "vs15_", "rv_ema", "rv_diff", "rv_z"))
    ]
    df_eval = df_11_21.drop(drop_heavy)
    del df_11_21
    gc.collect()

    base100 = extract_base_book_isolated("discovery", data_root, ckpt_dir, exposure=1.0)
    held_df, nav_df, exits_df = base100["held_df"], base100["nav_df"], base100["exits_df"]
    eval_dates = sorted(held_df["date"].unique().to_list())
    all_nav_dates = sorted(nav_df["date"].to_list())
    idx0 = all_nav_dates.index(eval_dates[0])
    sim_dates = ([all_nav_dates[idx0 - 1]] if idx0 > 0 else []) + eval_dates
    base_nav_map = dict(zip(nav_df["date"].to_list(), nav_df["nav"].to_list()))
    base_cash_map = dict(zip(nav_df["date"].to_list(), nav_df["cash"].to_list()))
    held_by_day: dict[dt.date, list[tuple[str, int, int]]] = {}
    for d_h, s_h, q_h, a_h in held_df.iter_rows():
        held_by_day.setdefault(d_h, []).append((s_h, int(q_h), int(a_h)))
    held_syms = set(held_df["symbol"].unique().to_list())
    _, mkt_by_day, _, exits_set = _prepare_market_lookup(df_eval.filter(pl.col("symbol").is_in(list(held_syms))), exits_df)
    del df_eval
    gc.collect()

    sel_r = make_r_selector("1000", "fade")
    sel_m = make_m_selector("1000", COST_PRIMARY, 1.0, "cost_thresh")

    out_meta: dict[str, Any] = {"block": [b_idx, n_blocks], "n_draws_total": placebo_draws, "families": {}}
    print(
        f"[INTRAT placebo-block {b_idx}/{n_blocks}] Running draws {draw_indices[0]}..{draw_indices[-1]} "
        f"({len(draw_indices)}/{placebo_draws}) x 3 families...",
        flush=True,
    )
    for nm, sel, mmode, s_off in (
        ("R_fade", sel_r, "vol_board", 0),
        ("M_primary", sel_m, "vol_board", 1),
        ("M_ret30_diag", sel_m, "ret30", 2),
    ):
        cnts = collect_target_counts(sim_dates, held_by_day, mkt_by_day, sel, match_mode=mmode)
        res_pl = run_matched_placebo(
            eval_dates=sim_dates,
            base_nav_map=base_nav_map,
            base_cash_map=base_cash_map,
            held_by_day=held_by_day,
            mkt_by_day=mkt_by_day,
            base_exits_set=exits_set,
            target_counts_by_day=cnts,
            match_mode=mmode,
            n_draws=placebo_draws,
            seed=SEED_PLACEBO + s_off,
            cost_spec=COST_PRIMARY,
            draw_indices=draw_indices,
        )
        ckpt_p = pl_dir / f"placebo_{nm}_b{b_idx}of{n_blocks}.json"
        _save_placebo_block_ckpt(
            ckpt_p, nm, mmode, SEED_PLACEBO + s_off, placebo_draws, res_pl, block_meta=(b_idx, n_blocks)
        )
        out_meta["families"][nm] = {"n_done": len(draw_indices), "ckpt": ckpt_p.name}

    out_meta["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    print(f"[INTRAT placebo-block {b_idx}/{n_blocks}] DONE in {out_meta['elapsed_sec']}s", flush=True)
    return out_meta


def aggregate_intrat_from_checkpoints(
    *,
    output_dir: Path,
    boot_draws: int = BOOT_DRAWS_PRIMARY,
    placebo_draws: int = PLACEBO_DRAWS,
    shard_dirs: Sequence[Path] = (),
) -> dict[str, Any]:
    """Merge primaries, secondaries, replication, and all placebo blocks -> write summary & report."""
    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    disc_p = _find_intrat_json(output_dir, "eval_discovery_core.json", shard_dirs) or _find_intrat_json(
        output_dir, "eval_discovery.json", shard_dirs
    )
    rep_p = _find_intrat_json(output_dir, "eval_replication.json", shard_dirs)
    if disc_p is None:
        raise FileNotFoundError(f"Missing eval_discovery_core.json / eval_discovery.json under {output_dir}")
    if rep_p is None:
        raise FileNotFoundError(f"Missing eval_replication.json under {output_dir}")

    disc_res = json.loads(disc_p.read_text(encoding="utf-8"))
    rep_res = json.loads(rep_p.read_text(encoding="utf-8"))

    merged_placebos: dict[str, Any] = {}
    for nm, mmode in (("R_fade", "vol_board"), ("M_primary", "vol_board"), ("M_ret30_diag", "ret30")):
        merged_placebos[nm] = merge_intrat_placebo_blocks(
            output_dir, nm, mmode, placebo_draws, shard_dirs=shard_dirs
        )
    disc_res["placebos"] = merged_placebos

    summary = build_intrat_verdicts_and_summary(
        disc_res=disc_res,
        rep_res=rep_res,
        output_dir=output_dir,
        boot_draws=boot_draws,
        placebo_draws=placebo_draws,
        elapsed_sec=time.perf_counter() - t0,
    )
    print(f"[INTRAT aggregate-only] DONE in {summary['meta']['elapsed_sec']}s -> {output_dir / 'REPORT_INTRAT.md'}", flush=True)
    return summary


def run_intrat_study(
    *,
    output_dir: Path,
    data_root: Path | None = None,
    n_jobs: int = _DEFAULT_THREADS,
    boot_draws: int = BOOT_DRAWS_PRIMARY,
    rw_boot_draws: int = BOOT_DRAWS_RW,
    placebo_draws: int = PLACEBO_DRAWS,
    smoke_month: str | None = None,  # e.g. '2015-06' for 1-month structural smoke test (no stats printed!)
    skip_placebos: bool = False,
) -> dict[str, Any]:
    """Run L7 INTRAT end-to-end (Discovery 2013-2021 + Replication 2022-2024)."""
    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = output_dir / "ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    paths = resolve_intrat_paths(data_root)
    is_smoke = smoke_month is not None

    assert paths.cache_11_21.exists(), f"Missing local minute cache: {paths.cache_11_21}"
    if not is_smoke:
        assert paths.cache_22_24.exists(), f"Missing local minute cache: {paths.cache_22_24}"

    # Load Discovery cache (2011-2021, hard cap <= 2021-12-31; trim to smoke_month in smoke mode)
    if is_smoke:
        import calendar as _cal
        sm_yr, sm_mo = map(int, smoke_month.split("-"))
        sm_end = dt.date(sm_yr, sm_mo, _cal.monthrange(sm_yr, sm_mo)[1])
        df_11_21 = (
            pl.scan_parquet(paths.cache_11_21)
            .filter(pl.col("date") <= pl.lit(sm_end))
            .collect(engine="streaming")
        )
        assert_date_le(df_11_21["date"], "cache_11_21_smoke", cap=DISCOVERY_MAX_DATE)
        eval_years_disc = [sm_yr]
    else:
        df_11_21 = pl.read_parquet(paths.cache_11_21)
        assert_date_le(df_11_21["date"], "cache_11_21", cap=DISCOVERY_MAX_DATE)
        eval_years_disc = list(range(2013, 2022))

    df_11_21 = add_derived_intraday_features(df_11_21)

    # Train Model M on Discovery (10:00 primary; plus 09:45 & 10:30 secondaries unless smoke)
    d_times = ("1000",) if is_smoke else ("1000", "0945", "1030")
    for dt_tag in d_times:
        mp_disc, _ = train_and_predict_model_m(
            df_11_21,
            dt_tag,
            eval_years_disc,
            ckpt_dir / f"model_m_{dt_tag}_discovery.parquet",
            n_jobs=n_jobs,
            run_poison_check=(dt_tag == "1000"),
        )
        df_11_21 = df_11_21.join(mp_disc, on=["date", "symbol"], how="left")

    # Free heavy minute feature columns not needed during Discovery evaluation (reloaded lazily for Rep M)
    drop_heavy = [
        c for c in df_11_21.columns
        if c.startswith(("mr_", "vs_", "vs15_", "rv_ema", "rv_diff", "rv_z"))
    ]
    df_11_21_eval = df_11_21.drop(drop_heavy)
    del df_11_21
    gc.collect()

    # Extract Base Module B books for Discovery in isolated subprocess (100% + 80% for 反T)
    base_d100 = extract_base_book_isolated("discovery", data_root, ckpt_dir, exposure=1.0)
    base_d80 = None if is_smoke else extract_base_book_isolated("discovery", data_root, ckpt_dir, exposure=0.80)

    def _run_span_eval(
        span: str,
        df_span: pl.DataFrame,
        base100: dict[str, Any],
        base80: dict[str, Any] | None,
        date_filter: tuple[dt.date, dt.date] | None = None,
    ) -> dict[str, Any]:
        held_df = base100["held_df"]
        nav_df = base100["nav_df"]
        exits_df = base100["exits_df"]

        if date_filter is not None:
            d_lo, d_hi = date_filter
            df_span = df_span.filter((pl.col("date") >= pl.lit(d_lo)) & (pl.col("date") <= pl.lit(d_hi)))
            held_df = held_df.filter((pl.col("date") >= pl.lit(d_lo)) & (pl.col("date") <= pl.lit(d_hi)))

        eval_dates = sorted(held_df["date"].unique().to_list())
        # Include one prior trading day so first eval_date has valid prev_nav
        all_nav_dates = sorted(nav_df["date"].to_list())
        if eval_dates:
            idx0 = all_nav_dates.index(eval_dates[0])
            sim_dates = ([all_nav_dates[idx0 - 1]] if idx0 > 0 else []) + eval_dates
        else:
            sim_dates = []

        base_nav_map = dict(zip(nav_df["date"].to_list(), nav_df["nav"].to_list()))
        base_cash_map = dict(zip(nav_df["date"].to_list(), nav_df["cash"].to_list()))
        held_by_day: dict[dt.date, list[tuple[str, int, int]]] = {}
        for d_h, s_h, q_h, a_h in held_df.iter_rows():
            held_by_day.setdefault(d_h, []).append((s_h, int(q_h), int(a_h)))

        # Restrict market lookup strictly to symbols ever held in this span (keeps RAM tiny & speed 20x faster!)
        held_syms = set(held_df["symbol"].unique().to_list())
        df_held_mkt = df_span.filter(pl.col("symbol").is_in(list(held_syms)))
        _, mkt_by_day, _, exits_set = _prepare_market_lookup(df_held_mkt, exits_df)

        sel_r = make_r_selector("1000", "fade")
        sel_m = make_m_selector("1000", COST_PRIMARY, 1.0, "cost_thresh")
        sel_all = lambda d, he, dm: he

        primaries_out: dict[str, Any] = {}
        prim_sims: dict[str, Any] = {}
        for nm, sel in [("R_fade", sel_r), ("M_primary", sel_m), ("Always_T", sel_all)]:
            sim = simulate_intrat_book(
                eval_dates=sim_dates,
                base_nav_map=base_nav_map,
                base_cash_map=base_cash_map,
                held_by_day=held_by_day,
                mkt_by_day=mkt_by_day,
                base_exits_set=exits_set,
                signal_selector=sel,
                frac=1.0,
                decision_time="1000",
                cost_spec=COST_PRIMARY,
            )
            prim_sims[nm] = sim
            primaries_out[nm] = compute_lens_breakdown(sim, span, boot_draws=boot_draws)
            if span == "replication" and nm in ("R_fade", "M_primary"):
                sim_exb = simulate_intrat_book(
                    eval_dates=sim_dates,
                    base_nav_map=base_nav_map,
                    base_cash_map=base_cash_map,
                    held_by_day=held_by_day,
                    mkt_by_day=mkt_by_day,
                    base_exits_set=exits_set,
                    signal_selector=sel,
                    frac=1.0,
                    decision_time="1000",
                    cost_spec=COST_PRIMARY,
                    ex_bse=True,
                )
                primaries_out[nm]["ex_bse"] = compute_lens_breakdown(sim_exb, span, boot_draws=boot_draws)

        diagnostics = {} if is_smoke else compute_predictability_diagnostics(df_span, held_df)

        out: dict[str, Any] = {
            "primaries": primaries_out,
            "diagnostics": diagnostics,
            "n_eval_days": len(eval_dates),
            "n_held_stock_days": int(len(held_df)),
        }

        if span == "discovery" and not is_smoke:
            if not skip_placebos:
                # Placebos (500 draws, per-draw-index seeded) + MDE80 + checkpointed blocks
                pl_dir = ckpt_dir / "placebo_blocks"
                pl_dir.mkdir(parents=True, exist_ok=True)
                placebos: dict[str, Any] = {}
                for nm, sel, mmode, s_off in (
                    ("R_fade", sel_r, "vol_board", 0),
                    ("M_primary", sel_m, "vol_board", 1),
                    ("M_ret30_diag", sel_m, "ret30", 2),
                ):
                    cnts = collect_target_counts(sim_dates, held_by_day, mkt_by_day, sel, match_mode=mmode)
                    res_pl = run_matched_placebo(
                        eval_dates=sim_dates,
                        base_nav_map=base_nav_map,
                        base_cash_map=base_cash_map,
                        held_by_day=held_by_day,
                        mkt_by_day=mkt_by_day,
                        base_exits_set=exits_set,
                        target_counts_by_day=cnts,
                        match_mode=mmode,
                        n_draws=placebo_draws,
                        seed=SEED_PLACEBO + s_off,
                        cost_spec=COST_PRIMARY,
                    )
                    placebos[nm] = res_pl
                    _save_placebo_block_ckpt(
                        pl_dir / f"placebo_{nm}.json", nm, mmode, SEED_PLACEBO + s_off, placebo_draws, res_pl
                    )
                out["placebos"] = placebos
            else:
                out["placebos"] = {}

            # Era & exchange reporting (SZ-only, SH pre/post 2018-08-20)
            era_ex: dict[str, Any] = {}
            for nm, sel in [("R_fade", sel_r), ("M_primary", sel_m)]:
                sim_sz = simulate_intrat_book(
                    eval_dates=sim_dates, base_nav_map=base_nav_map, base_cash_map=base_cash_map,
                    held_by_day=held_by_day, mkt_by_day=mkt_by_day, base_exits_set=exits_set,
                    signal_selector=sel, exchange_filter="SZ",
                )
                sim_sh = simulate_intrat_book(
                    eval_dates=sim_dates, base_nav_map=base_nav_map, base_cash_map=base_cash_map,
                    held_by_day=held_by_day, mkt_by_day=mkt_by_day, base_exits_set=exits_set,
                    signal_selector=sel, exchange_filter="SH",
                )
                sh_pre = [k for k, d in enumerate(sim_sh["dates"]) if d < SH_CLOSE_AUCTION_DATE]
                sh_post = [k for k, d in enumerate(sim_sh["dates"]) if d >= SH_CLOSE_AUCTION_DATE]
                era_ex[nm] = {
                    "sz_only": evaluate_daily_series(sim_sz["dates"], sim_sz["dg"], boot_draws=boot_draws),
                    "sh_pre_2018": evaluate_daily_series([sim_sh["dates"][k] for k in sh_pre], sim_sh["dg"][sh_pre], boot_draws=boot_draws),
                    "sh_post_2018": evaluate_daily_series([sim_sh["dates"][k] for k in sh_post], sim_sh["dg"][sh_post], boot_draws=boot_draws),
                }
            out["era_exchange"] = era_ex

            # K = 22 Secondary Arms + Joint Romano-Wolf Stepdown
            assert base80 is not None
            b80_nav = dict(zip(base80["nav_df"]["date"].to_list(), base80["nav_df"]["nav"].to_list()))
            b80_cash = dict(zip(base80["nav_df"]["date"].to_list(), base80["nav_df"]["cash"].to_list()))
            b80_held: dict[dt.date, list[tuple[str, int, int]]] = {}
            for d_h, s_h, q_h, a_h in base80["held_df"].iter_rows():
                b80_held.setdefault(d_h, []).append((s_h, int(q_h), int(a_h)))
            b80_exits = set(zip(base80["exits_df"]["date"].to_list(), base80["exits_df"]["symbol"].to_list()))

            sec_specs: list[tuple[str, dict[str, Any]]] = [
                ("R_fan_t", dict(signal_selector=make_r_selector("1000", "fan_fade"), is_fan_t=True, base_nav_map=b80_nav, base_cash_map=b80_cash, held_by_day=b80_held, base_exits_set=b80_exits, ref_base100_nav_map=base_nav_map)),
                ("M_fan_t", dict(signal_selector=make_m_selector("1000", COST_PRIMARY, 1.0, "fan_cost_thresh"), is_fan_t=True, base_nav_map=b80_nav, base_cash_map=b80_cash, held_by_day=b80_held, base_exits_set=b80_exits, ref_base100_nav_map=base_nav_map)),
                ("R_t0945", dict(signal_selector=make_r_selector("0945", "fade"), decision_time="0945")),
                ("M_t0945", dict(signal_selector=make_m_selector("0945", COST_PRIMARY, 1.0, "cost_thresh"), decision_time="0945")),
                ("R_t1030", dict(signal_selector=make_r_selector("1030", "fade"), decision_time="1030")),
                ("M_t1030", dict(signal_selector=make_m_selector("1030", COST_PRIMARY, 1.0, "cost_thresh"), decision_time="1030")),
                ("R_f05", dict(signal_selector=sel_r, frac=0.5)),
                ("M_f05", dict(signal_selector=make_m_selector("1000", COST_PRIMARY, 0.5, "cost_thresh"), frac=0.5)),
                ("R_lim_0p5", dict(signal_selector=sel_r, limit_buyback_theta=0.005)),
                ("M_lim_0p5", dict(signal_selector=sel_m, limit_buyback_theta=0.005)),
                ("R_lim_1p0", dict(signal_selector=sel_r, limit_buyback_theta=0.010)),
                ("M_lim_1p0", dict(signal_selector=sel_m, limit_buyback_theta=0.010)),
                ("R_cost_min5_2p5bp", dict(signal_selector=sel_r, cost_spec=COST_MIN5_2P5BP)),
                ("M_cost_min5_2p5bp", dict(signal_selector=make_m_selector("1000", COST_MIN5_2P5BP, 1.0, "cost_thresh"), cost_spec=COST_MIN5_2P5BP)),
                ("R_cost_stamp_5bp", dict(signal_selector=sel_r, cost_spec=COST_STAMP_5BP)),
                ("M_cost_stamp_5bp", dict(signal_selector=make_m_selector("1000", COST_STAMP_5BP, 1.0, "cost_thresh"), cost_spec=COST_STAMP_5BP)),
                ("R_arrival_px", dict(signal_selector=sel_r, arrival_px=True)),
                ("M_arrival_px", dict(signal_selector=sel_m, arrival_px=True)),
                ("R_nearlimit50", dict(signal_selector=sel_r, near_limit50=True)),
                ("M_nearlimit50", dict(signal_selector=sel_m, near_limit50=True)),
                ("R_mom", dict(signal_selector=make_r_selector("1000", "mom"))),
                ("M_rank10", dict(signal_selector=make_m_selector("1000", COST_PRIMARY, 1.0, "rank10"))),
            ]
            assert tuple(nm for nm, _ in sec_specs) == SECONDARY_RW_NAMES

            sec_out: dict[str, Any] = {}
            sec_dg: dict[str, np.ndarray] = {}
            for nm, kw in sec_specs:
                sim_kw = dict(
                    eval_dates=sim_dates,
                    base_nav_map=base_nav_map,
                    base_cash_map=base_cash_map,
                    held_by_day=held_by_day,
                    mkt_by_day=mkt_by_day,
                    base_exits_set=exits_set,
                    frac=1.0,
                    decision_time="1000",
                    cost_spec=COST_PRIMARY,
                )
                sim_kw.update(kw)
                s_sim = simulate_intrat_book(**sim_kw)
                sec_dg[nm] = s_sim["dg"]
                sec_out[nm] = compute_lens_breakdown(s_sim, span, boot_draws=min(boot_draws, 2000))
            out["secondaries"] = sec_out
            out["secondary_rw_p"] = romano_wolf_stepdown(sec_dg, boot_draws=rw_boot_draws, seed=SEED_BOOT + 31)

        return out

    if is_smoke:
        sm_yr, sm_mo = map(int, smoke_month.split("-"))
        import calendar as _cal
        d_lo = dt.date(sm_yr, sm_mo, 1)
        d_hi = dt.date(sm_yr, sm_mo, _cal.monthrange(sm_yr, sm_mo)[1])
        disc_res = _run_span_eval("discovery", df_11_21_eval, base_d100, None, date_filter=(d_lo, d_hi))
        # Structural smoke summary ONLY — no performance metrics printed!
        smoke_out = {
            "meta": {"is_smoke": True, "smoke_month": smoke_month, "elapsed_sec": round(time.perf_counter() - t0, 1)},
            "structural_checks": {
                "n_eval_days": disc_res["n_eval_days"],
                "n_held_stock_days": disc_res["n_held_stock_days"],
                "primaries_keys": list(disc_res["primaries"].keys()),
                "r_n_signaled": disc_res["primaries"]["R_fade"]["stats"]["n_signaled"],
                "r_n_trades": disc_res["primaries"]["R_fade"]["stats"]["n_trades"],
                "m_n_signaled": disc_res["primaries"]["M_primary"]["stats"]["n_signaled"],
                "m_n_trades": disc_res["primaries"]["M_primary"]["stats"]["n_trades"],
                "always_t_n_trades": disc_res["primaries"]["Always_T"]["stats"]["n_trades"],
            },
        }
        _write_json_atomic(output_dir / "smoke_check.json", smoke_out)
        print(f"[INTRAT SMOKE] Structural checks passed in {smoke_out['meta']['elapsed_sec']}s: {smoke_out['structural_checks']}", flush=True)
        return smoke_out

    # Full Discovery evaluation
    disc_res = _run_span_eval("discovery", df_11_21_eval, base_d100, base_d80)
    del df_11_21_eval
    gc.collect()
    _write_json_atomic(ckpt_dir / "eval_discovery_core.json", {k: v for k, v in disc_res.items() if k != "placebos"})
    _write_json_atomic(ckpt_dir / "eval_discovery.json", disc_res)

    # Replication (2022-2024): load cache_22_24, stitch minimal columns with 2011-2021 ONLY for yearly expanding M training
    df_22_24 = pl.read_parquet(paths.cache_22_24)
    assert_date_le(df_22_24["date"], "cache_22_24", cap=MAX_INTRAT_DATE)
    df_22_24 = add_derived_intraday_features(df_22_24)

    keep_m_cols = sorted(set(["date", "symbol", "eligible_prev", "is_tradable", "y_1000"] + feature_columns_for_decision("1000")))
    df_11_21_m = add_derived_intraday_features(pl.read_parquet(paths.cache_11_21)).select(keep_m_cols)
    df_all_m = pl.concat([df_11_21_m, df_22_24.select(keep_m_cols)], how="vertical")
    del df_11_21_m
    gc.collect()

    mp_rep, _ = train_and_predict_model_m(
        df_all_m,
        "1000",
        [2022, 2023, 2024],
        ckpt_dir / "model_m_1000_replication.parquet",
        n_jobs=n_jobs,
        run_poison_check=False,
    )
    del df_all_m
    gc.collect()
    df_22_24 = df_22_24.join(mp_rep, on=["date", "symbol"], how="left")

    base_r100 = extract_base_book_isolated("replication", data_root, ckpt_dir, exposure=1.0)
    rep_res = _run_span_eval("replication", df_22_24, base_r100, None)
    _write_json_atomic(ckpt_dir / "eval_replication.json", rep_res)

    if skip_placebos:
        print(f"[INTRAT primaries-only] Checkpointed discovery core + replication in {time.perf_counter() - t0:.1f}s -> {ckpt_dir}", flush=True)
        return {"discovery": disc_res, "replication": rep_res}

    summary = build_intrat_verdicts_and_summary(
        disc_res=disc_res,
        rep_res=rep_res,
        output_dir=output_dir,
        boot_draws=boot_draws,
        placebo_draws=placebo_draws,
        elapsed_sec=time.perf_counter() - t0,
    )
    print(f"[INTRAT] DONE in {summary['meta']['elapsed_sec']}s -> {output_dir / 'REPORT_INTRAT.md'}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="L7 INTRAT (I069 / E058): Intraday T on Held Module B Positions")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--n-jobs", type=int, default=_DEFAULT_THREADS)
    ap.add_argument("--boot-draws", type=int, default=BOOT_DRAWS_PRIMARY)
    ap.add_argument("--rw-boot-draws", type=int, default=BOOT_DRAWS_RW)
    ap.add_argument("--placebo-draws", type=int, default=PLACEBO_DRAWS)
    ap.add_argument("--smoke-month", type=str, default=None, help="YYYY-MM for local structural smoke test only")
    ap.add_argument("--extract-base-only", type=str, default=None, help="Internal helper: 'discovery:1.0' etc.")
    ap.add_argument("--placebo-block", type=str, default=None, help="0-based 'i/N': run only placebo block i of N and checkpoint.")
    ap.add_argument("--primaries-only", action="store_true", help="Run primaries, secondaries & replication without placebos.")
    ap.add_argument("--aggregate-only", action="store_true", help="Merge primaries, placebo blocks & bootstrap -> write summary & report.")
    ap.add_argument("--shard-dirs", type=Path, nargs="*", default=(), help="Optional extra shard dirs for --aggregate-only.")
    args = ap.parse_args()

    _configure_thread_env(args.n_jobs)
    if args.extract_base_only:
        sp, exp_s = args.extract_base_only.split(":", 1)
        paths = resolve_intrat_paths(args.data_root)
        extract_base_book(sp, paths.histx_paths, args.output_dir / "ckpts", exposure=float(exp_s))
        return
    if args.placebo_block:
        run_intrat_placebo_block(
            output_dir=args.output_dir,
            block_spec=args.placebo_block,
            data_root=args.data_root,
            n_jobs=args.n_jobs,
            placebo_draws=args.placebo_draws,
        )
        return
    if args.aggregate_only:
        aggregate_intrat_from_checkpoints(
            output_dir=args.output_dir,
            boot_draws=args.boot_draws,
            placebo_draws=args.placebo_draws,
            shard_dirs=args.shard_dirs,
        )
        return

    run_intrat_study(
        output_dir=args.output_dir,
        data_root=args.data_root,
        n_jobs=args.n_jobs,
        boot_draws=args.boot_draws,
        rw_boot_draws=args.rw_boot_draws,
        placebo_draws=args.placebo_draws,
        smoke_month=args.smoke_month,
        skip_placebos=args.primaries_only,
    )


if __name__ == "__main__":
    main()
