"""L7 CONF — C2 IC Predictability (Stage 1 2014-2021 OOS, Stage 2 2022-2024 Frozen, Economics).

Strictly follows `D:\\quant\\research_reframe\\l7_design\\L7_CONF_SYNTHESIS_v0.2.md` and
`D:\\quant\\research_reframe\\l7\\conf\\PREREG.md`.

- CPU only, max 6 threads / 6 workers (`POLARS_MAX_THREADS=6`).
- Strictly <= 2024-12-31 (`assert_max_date_le_2024`); Stage-1 labels strictly `label_end <= 2021-12-31`.
- Selection Channel #7 declared: market-state features were previously inspected in `l7/t` and `l7/bdyn`.
- Stage 1 (2011-2021 construction, 2014-2021 OOS):
  * Proxy universe: bottom `amount20` tercile (`sg0`, weekly-frozen as in `l7/t` / `common/data.py`).
  * Proxy signal: `-rank(ret5)` vs `hold_exec5` (`adj_open[t+6]/adj_open[t+1] - 1`).
  * Expanding-window monthly Ridge with 5-fold purged time-series CV (`gap >= 6d`) and in-fold scaling.
  * Primary test: Campbell-Thompson OOS R^2 & Clark-West test vs own-lagged-IC-only baseline,
    HAC(>=20 lags), stationary block bootstrap (block=20), and exhaustive circular-shift null (>=60d).
- Stage 2 (2022-2024, descriptive):
  * Frozen Stage-1 model (fitted strictly on `label_end <= 2021-12-31`, ZERO refit) applied to C1_POS.
  * Correlation with `bdyn I1` reported (flagged if > 0.5).
- Economics (2022-2024, descriptive; CB lens dropped; `t-1` close -> `t` open execution):
  * (i) Active-part timing diagnostic: `r = r_EW + e_t * (r_B - r_EW)`, `e_t in {0.6, 1.0}`,
        separating alpha-timing from beta-timing, vs Const(e_bar) & exhaustive circular-shift null (>=60d).
  * (ii) Long-only implementable: pause Primary B's scheduled exits & entries when predicted IC is in
         the bottom tercile, vs Primary B, exhaustive circular-shift null (>=60d), and matched random pause.
"""
from __future__ import annotations

from research_reframe.common.config import apply_cpu_env_defaults

apply_cpu_env_defaults(polars_threads=6)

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
from scipy import stats as sp_stats
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from research_reframe.common.config import (
    EX_EPISODE_END,
    EX_EPISODE_START,
    MAX_ALLOWED_DATE,
    REFRAME_ROOT,
    assert_max_date_le_2024,
    sha256_file,
)
from research_reframe.common.data import (
    _load_clean_tradable_year_with_open,
    is_bse_expr,
    load_explicit_predictions,
    load_open_based_sg0_and_ew,
    load_truncated_panel,
    trim_panel_to_work_window,
)
from research_reframe.common.ledger import (
    COMPONENTS,
    LoserExitPolicy,
    prepare_market,
    run_loser_exit_ledger,
)
from research_reframe.common.report import (
    TRADING_DAYS_PER_YEAR_CN,
    geometric_summary,
    get_lens_masks,
)
from research_reframe.common.resources import check_memory_headroom, tree_rss_gib
from research_reframe.common.stats import newey_west_mean, paired_stationary_bootstrap_mean_diff
from research_reframe.dataset import disk_check
from research_reframe.decision_v2 import at_limit
from research_reframe.decision_v3 import _lot_round_buy, compute_buy_value, compute_fees
from research_reframe.l7.dr.dr_utils import precompute_signals_map
from research_reframe.l7.t.sg0_index import MARKET_DAILY_PATH
from research_reframe.ranking_v2 import daily_ic

CONF_DIR = REFRAME_ROOT / "l7" / "conf"
RESULTS_DIR = CONF_DIR / "results"
PREREG_PATH = CONF_DIR / "PREREG.md"
C2_STAGE1_CACHE = RESULTS_DIR / "c2_stage1_daily.parquet"
C2_JSON_PATH = RESULTS_DIR / "c2_summary.json"

STAGE1_END_DATE: dt.date = dt.date(2021, 12, 31)
PURGE_GAP_DAYS: int = 6
MIN_TRAIN_DAYS: int = 500
ALPHA_GRID: tuple[float, ...] = (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)
HAC_LAGS_C2: int = 20
MEAN_BLOCK_C2: float = 20.0
N_BOOT_C2: int = 5000
MIN_CIRC_SHIFT: int = 60
N_RAND_PAUSE: int = 200
MAX_WORKERS_C2: int = 6
SEED_CONF_C2: int = 2026120443

C2_FEATURE_COLS: tuple[str, ...] = (
    "ew_vol20",
    "breadth_5d",
    "disp_20d",
    "amt_z_20_250",
    "limit_down_5d",
    "ew_ret_5d",
    "ew_ret_20d",
    "sml_20d",
    "lagged_ic_z",
)


# ---------------------------------------------------------------------------
# 1. Purged Time-Series CV Ridge & Clark-West / Circular-Shift Statistics
# ---------------------------------------------------------------------------

def purged_ts_cv_select_alpha(
    X: np.ndarray,
    y: np.ndarray,
    *,
    alphas: tuple[float, ...] = ALPHA_GRID,
    n_folds: int = 5,
    gap: int = PURGE_GAP_DAYS,
) -> float:
    """Select Ridge `alpha` via `n_folds`-fold purged expanding time-series CV (`gap >= 6` days)
    with `StandardScaler` fitted strictly INSIDE each training fold."""
    n = len(y)
    if n < 60:
        return float(alphas[-1])
    # Split into (n_folds + 1) chronological chunks; validate on chunks 1..n_folds
    edges = np.linspace(0, n, n_folds + 2, dtype=np.int64)
    best_alpha = float(alphas[0])
    best_mse = float("inf")

    for alpha in alphas:
        se_sum = 0.0
        n_val_tot = 0
        for k in range(1, n_folds + 1):
            v_lo = int(edges[k])
            v_hi = int(edges[k + 1])
            tr_end = v_lo - gap
            if tr_end < 30 or v_hi <= v_lo:
                continue
            X_tr, y_tr = X[:tr_end], y[:tr_end]
            X_va, y_va = X[v_lo:v_hi], y[v_lo:v_hi]
            scaler = StandardScaler()
            X_tr_s = scaler.fit_transform(X_tr)
            X_va_s = scaler.transform(X_va)
            mod = Ridge(alpha=float(alpha))
            mod.fit(X_tr_s, y_tr)
            err = y_va - mod.predict(X_va_s)
            se_sum += float(np.sum(err * err))
            n_val_tot += len(err)
        mse = se_sum / float(n_val_tot) if n_val_tot > 0 else float("inf")
        if mse < best_mse:
            best_mse = mse
            best_alpha = float(alpha)
    return best_alpha


def clark_west_test(
    y_true: np.ndarray,
    y_base: np.ndarray,
    y_full: np.ndarray,
    *,
    hac_lags: int = HAC_LAGS_C2,
    mean_block: float = MEAN_BLOCK_C2,
    n_boot: int = N_BOOT_C2,
    seed: int = SEED_CONF_C2,
) -> dict[str, float]:
    """Campbell-Thompson OOS R^2 and Clark-West (2007) MSPE-adjusted test vs nested baseline.

    `f_t = (y - y_base)^2 - [(y - y_full)^2 - (y_base - y_full)^2]`.
    Positive mean `f_t` indicates full model outperforms nested baseline (one-sided test).
    """
    ok = np.isfinite(y_true) & np.isfinite(y_base) & np.isfinite(y_full)
    y, yb, yf = y_true[ok], y_base[ok], y_full[ok]
    n = len(y)
    if n < 30:
        return {"n": n, "r2_oos": float("nan"), "cw_mean": float("nan"), "cw_hac_t": float("nan"), "cw_hac_p_one": float("nan"), "cw_boot_p_one": float("nan")}

    e_b = y - yb
    e_f = y - yf
    sse_b = float(np.sum(e_b * e_b))
    sse_f = float(np.sum(e_f * e_f))
    r2_oos = float(1.0 - sse_f / sse_b) if sse_b > 1e-16 else float("nan")
    f_t = e_b * e_b - (e_f * e_f - (yb - yf) ** 2)

    nw20 = newey_west_mean(f_t, horizon=hac_lags)
    nw25 = newey_west_mean(f_t, horizon=max(hac_lags + 5, 25))
    t20 = float(nw20["t"])
    p_one_hac20 = float(sp_stats.norm.sf(t20)) if np.isfinite(t20) else float("nan")
    p_two_hac20 = float(2.0 * sp_stats.norm.sf(abs(t20))) if np.isfinite(t20) else float("nan")

    # Stationary block bootstrap one-sided p-value on centered f_t
    rng = np.random.default_rng(seed)
    p_restart = 1.0 / float(mean_block)
    f_cent = f_t - float(np.mean(f_t))
    obs_m = float(np.mean(f_t))
    boot_ge = 0
    for _ in range(n_boot):
        idx = np.empty(n, dtype=np.int32)
        idx[0] = int(rng.integers(0, n))
        rs = rng.random(n - 1) < p_restart
        fr = rng.integers(0, n, size=n - 1)
        for k in range(1, n):
            idx[k] = fr[k - 1] if rs[k - 1] else (idx[k - 1] + 1) % n
        if float(np.mean(f_cent[idx])) >= obs_m:
            boot_ge += 1
    p_one_boot = float((1 + boot_ge) / (n_boot + 1))

    # Spearman correlation + HAC20 SE via rank-product linearisation / block bootstrap
    rho = float(sp_stats.spearmanr(yf, y).statistic)
    rho_boot = np.empty(1000, dtype=np.float64)
    for b in range(1000):
        idx = np.empty(n, dtype=np.int32)
        idx[0] = int(rng.integers(0, n))
        rs = rng.random(n - 1) < p_restart
        fr = rng.integers(0, n, size=n - 1)
        for k in range(1, n):
            idx[k] = fr[k - 1] if rs[k - 1] else (idx[k - 1] + 1) % n
        rho_boot[b] = float(sp_stats.spearmanr(yf[idx], y[idx]).statistic)
    rho_se_boot = float(np.std(rho_boot, ddof=1))
    rho_t_boot = rho / rho_se_boot if rho_se_boot > 1e-12 else float("nan")

    # Exhaustive circular-shift null (>= 60 days) on Spearman correlation & R^2_OOS
    shifts = range(MIN_CIRC_SHIFT, n - MIN_CIRC_SHIFT + 1)
    sh_rhos = []
    for sh in shifts:
        yf_s = np.roll(yf, sh)
        sh_rhos.append(float(sp_stats.spearmanr(yf_s, y).statistic))
    sh_arr = np.array(sh_rhos, dtype=np.float64)
    p_circ_rho_one = float((1 + np.sum(sh_arr >= rho)) / (len(sh_arr) + 1)) if len(sh_arr) else float("nan")
    p_circ_rho_two = float((1 + np.sum(np.abs(sh_arr) >= abs(rho))) / (len(sh_arr) + 1)) if len(sh_arr) else float("nan")

    return {
        "n": int(n),
        "r2_oos": r2_oos,
        "rmse_base": float(math.sqrt(sse_b / n)),
        "rmse_full": float(math.sqrt(sse_f / n)),
        "cw_mean": float(nw20["mean"]),
        "cw_hac20_t": t20,
        "cw_hac20_p_one": p_one_hac20,
        "cw_hac20_p_two": p_two_hac20,
        "cw_hac25_t": float(nw25["t"]),
        "cw_boot_p_one": p_one_boot,
        "spearman_rho": rho,
        "spearman_boot_se": rho_se_boot,
        "spearman_boot_t": rho_t_boot,
        "circ_n_shifts": int(len(sh_arr)),
        "circ_p_rho_one": p_circ_rho_one,
        "circ_p_rho_two": p_circ_rho_two,
    }


def walkforward_expanding_ridge(
    dates: pd.DatetimeIndex,
    X_full: np.ndarray,
    y_ic: np.ndarray,
    *,
    label_end_dates: pd.DatetimeIndex,
    min_train_days: int = MIN_TRAIN_DAYS,
    purge_gap: int = PURGE_GAP_DAYS,
    feature_indices: list[int] | None = None,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Monthly expanding-window Ridge with purged CV (`gap >= 6d`) & strictly in-fold scaling.

    For month-start `t`, uses ONLY training rows `s` with `s <= t - purge_gap` AND
    `label_end_dates[s] <= dates[t - 1]` (strictly known before month-start `t`).
    """
    n = len(dates)
    X_use = X_full if feature_indices is None else X_full[:, feature_indices]
    preds = np.full(n, np.nan, dtype=np.float64)
    ym = [(int(d.year), int(d.month)) for d in dates]

    valid_row = np.all(np.isfinite(X_use), axis=1) & np.isfinite(y_ic)
    rebal_log: list[dict[str, Any]] = []
    cur_scaler: StandardScaler | None = None
    cur_mod: Ridge | None = None

    for t in range(n):
        is_month_start = (t == 0) or (ym[t] != ym[t - 1])
        if is_month_start and t >= min_train_days:
            prev_d = dates[t - 1]
            tr_mask = valid_row.copy()
            tr_mask[max(0, t - purge_gap + 1) :] = False
            tr_mask &= (label_end_dates <= prev_d)
            tr_idx = np.flatnonzero(tr_mask)
            if len(tr_idx) >= min_train_days:
                X_tr = X_use[tr_idx]
                y_tr = y_ic[tr_idx]
                alpha_star = purged_ts_cv_select_alpha(X_tr, y_tr, gap=purge_gap)
                cur_scaler = StandardScaler()
                X_tr_s = cur_scaler.fit_transform(X_tr)
                cur_mod = Ridge(alpha=alpha_star)
                cur_mod.fit(X_tr_s, y_tr)
                rebal_log.append(
                    {
                        "date": str(dates[t].date()),
                        "n_train": int(len(tr_idx)),
                        "alpha": float(alpha_star),
                    }
                )
        if cur_mod is not None and cur_scaler is not None and np.all(np.isfinite(X_use[t])):
            preds[t] = float(cur_mod.predict(cur_scaler.transform(X_use[t : t + 1]))[0])

    return preds, rebal_log


# ---------------------------------------------------------------------------
# 2. Build 2011-2024 Daily Features & Stage-1 Proxy IC (2011-2021, sg0, -rank(ret5))
# ---------------------------------------------------------------------------

def build_2011_2024_features_and_stage1_ic(*, reuse_cache: bool = True) -> pd.DataFrame:
    """Build daily panel (2011-2024) containing:
    - Stage-1 proxy daily IC (`proxy_ic`, `proxy_label_end` strictly <= 2021-12-31 for Stage 1)
      for `-rank(ret5)` inside the weekly-frozen bottom `amount20` tercile (`sg0`),
    - Exact cross-sectional 20d return dispersion (`disp_20d`) & `sml_20d` (`sg0 - sg2` 20d ret),
    - All market_daily features (`ew_vol20`, `breadth_5d`, `amt_z_20_250`, `limit_down_5d`,
      `ew_ret_5d`, `ew_ret_20d`).
    """
    if reuse_cache and C2_STAGE1_CACHE.exists():
        df_c = pd.read_parquet(C2_STAGE1_CACHE)
        assert pd.to_datetime(df_c["date"]).max() <= pd.Timestamp(MAX_ALLOWED_DATE)
        return df_c

    print("[CONF-C2] Building 2011-2024 causal features & Stage-1 sg0 -rank(ret5) IC...", flush=True)
    mkt_pl = (
        pl.read_parquet(MARKET_DAILY_PATH)
        .filter((pl.col("scope") == "market") & (pl.col("date") <= pl.lit(MAX_ALLOWED_DATE)))
        .select("date", "day_id", "ew_ret", "pct_up", "pct_down", "n_tradable", "n_limit_down", "total_amount", "ret_dispersion")
        .sort("date")
    )
    assert_max_date_le_2024(mkt_pl, "conf_c2_market_daily")
    cal_map = mkt_pl.select(pl.col("date").cast(pl.Date), pl.col("day_id").cast(pl.Int32)).sort("date")
    cal_dates = cal_map["date"].to_list()
    cal_days = cal_map["day_id"].to_list()
    day_to_date = dict(zip(cal_days, cal_dates))

    # Weekly rebalance calendar (last trading day of each ISO week)
    cal_wk = cal_map.with_columns(
        pl.col("date").dt.iso_year().alias("iso_year"),
        pl.col("date").dt.week().alias("iso_week"),
    )
    reb_days = set(cal_wk.group_by(["iso_year", "iso_week"]).agg(pl.col("day_id").max())["day_id"].to_list())
    active_reb_for_day: dict[int, int | None] = {}
    last_r: int | None = None
    for d_id in cal_days:
        active_reb_for_day[int(d_id)] = last_r
        if int(d_id) in reb_days:
            last_r = int(d_id)

    # Stream 2011..2024 year-by-year with 30-day carry buffer to compute exact ret5, ret20,
    # hold_exec5, weekly sg0/sg2 baskets, disp_20d, sg0_ret/sg2_ret, and Stage-1 proxy IC!
    carry_df: pl.DataFrame | None = None
    sg0_baskets: dict[int, set[str]] = {}
    sg2_baskets: dict[int, set[str]] = {}
    daily_stats: dict[int, dict[str, Any]] = {}

    for yr in range(2011, 2025):
        yr_df = _load_clean_tradable_year_with_open(yr, cal_map)
        # Need 6 future trading days from yr+1 ONLY for hold_exec5 of late-December days (still <= 2021-12-31 for Stage 1!)
        # For clean year boundaries without any leak past 2021-12-31 in Stage 1: load next year's first 10 days ONLY when yr < 2021!
        fwd_df = None
        if yr < 2021:
            nxt_full = _load_clean_tradable_year_with_open(yr + 1, cal_map)
            nxt_days = sorted(nxt_full["day_id"].unique().to_list())[:10]
            fwd_df = nxt_full.filter(pl.col("day_id").is_in(nxt_days))
            del nxt_full

        parts = [p for p in (carry_df, yr_df, fwd_df) if p is not None and len(p) > 0]
        comb = pl.concat(parts, how="vertical").unique(subset=["symbol", "day_id"], keep="last").sort(["symbol", "day_id"])

        yr_day_min = int(yr_df["day_id"].min())
        yr_day_max = int(yr_df["day_id"].max())

        work = comb.with_columns(
            pl.col("day_id").shift(1).over("symbol").alias("_d_m1"),
            pl.col("day_id").shift(5).over("symbol").alias("_d_m5"),
            pl.col("day_id").shift(20).over("symbol").alias("_d_m20"),
            pl.col("adj_close").shift(1).over("symbol").alias("_c_m1"),
            pl.col("adj_close").shift(5).over("symbol").alias("_c_m5"),
            pl.col("adj_close").shift(20).over("symbol").alias("_c_m20"),
            pl.col("suspect").shift(1).over("symbol").fill_null(False).alias("_s_m1"),
            pl.col("suspect").shift(5).over("symbol").fill_null(False).alias("_s_m5"),
            pl.col("suspect").shift(20).over("symbol").fill_null(False).alias("_s_m20"),
            pl.col("amount").rolling_mean(window_size=20, min_samples=10).over("symbol").alias("amt20"),
            # Forward hold_exec5 = adj_open[t+6] / adj_open[t+1] - 1 (computed ONLY for yr <= 2021!)
            pl.col("day_id").shift(-1).over("symbol").alias("_d_p1"),
            pl.col("day_id").shift(-6).over("symbol").alias("_d_p6"),
            pl.col("adj_open").shift(-1).over("symbol").alias("_o_p1"),
            pl.col("adj_open").shift(-6).over("symbol").alias("_o_p6"),
            pl.col("suspect").shift(-1).over("symbol").fill_null(False).alias("_s_p1"),
            pl.col("suspect").shift(-6).over("symbol").fill_null(False).alias("_s_p6"),
        ).with_columns(
            pl.when((pl.col("day_id") - pl.col("_d_m1") == 1) & (~pl.col("suspect")) & (~pl.col("_s_m1")) & (pl.col("_c_m1") > 0))
            .then(pl.col("adj_close") / pl.col("_c_m1") - 1.0)
            .otherwise(None)
            .alias("ret1"),
            pl.when((pl.col("day_id") - pl.col("_d_m5") == 5) & (~pl.col("suspect")) & (~pl.col("_s_m5")) & (pl.col("_c_m5") > 0))
            .then(pl.col("adj_close") / pl.col("_c_m5") - 1.0)
            .otherwise(None)
            .alias("ret5"),
            pl.when((pl.col("day_id") - pl.col("_d_m20") == 20) & (~pl.col("suspect")) & (~pl.col("_s_m20")) & (pl.col("_c_m20") > 0))
            .then(pl.col("adj_close") / pl.col("_c_m20") - 1.0)
            .otherwise(None)
            .alias("ret20"),
            pl.when(
                (pl.col("_d_p1") == pl.col("day_id") + 1)
                & (pl.col("_d_p6") == pl.col("day_id") + 6)
                & (~pl.col("_s_p1"))
                & (~pl.col("_s_p6"))
                & (pl.col("_o_p1") > 0)
                & (pl.col("_o_p6") > 0)
            )
            .then(pl.col("_o_p6") / pl.col("_o_p1") - 1.0)
            .otherwise(None)
            .alias("hold_exec5"),
        )

        # Restrict evaluation strictly to days in `yr`
        in_yr = work.filter(pl.col("day_id").is_between(yr_day_min, yr_day_max))

        # Update weekly sg0 (bottom 1/3) & sg2 (top 1/3) baskets on rebalance days in `yr`
        reb_rows = in_yr.filter(
            pl.col("day_id").is_in(list(reb_days))
            & (~pl.col("suspect"))
            & pl.col("amt20").is_finite()
            & (pl.col("amt20") > 0.0)
        )
        if len(reb_rows) > 0:
            rk = reb_rows.with_columns(
                (pl.col("amt20").rank(method="average").over("day_id") / pl.len().over("day_id")).alias("_pct")
            )
            for grp in rk.partition_by("day_id"):
                dk = int(grp["day_id"][0])
                syms_g = grp["symbol"].to_list()
                pcts_g = grp["_pct"].to_numpy()
                sg0_baskets[dk] = {s for s, p in zip(syms_g, pcts_g) if p <= 1.0 / 3.0}
                sg2_baskets[dk] = {s for s, p in zip(syms_g, pcts_g) if p > 2.0 / 3.0}

        # Per-day stats: disp_20d, sg0_ret1, sg2_ret1, and Stage-1 proxy IC (strictly label_end <= 2021-12-31)
        for grp in in_yr.partition_by("day_id"):
            dk = int(grp["day_id"][0])
            cur_d = day_to_date[dk]
            r20_v = grp["ret20"].drop_nulls().to_numpy()
            r20_v = r20_v[np.isfinite(r20_v)]
            disp20 = float(np.std(r20_v, ddof=1)) if len(r20_v) >= 50 else float("nan")

            reb_id = active_reb_for_day.get(dk)
            b0 = sg0_baskets.get(reb_id) if reb_id is not None else None
            b2 = sg2_baskets.get(reb_id) if reb_id is not None else None

            sg0_r1 = sg2_r1 = proxy_ic = float("nan")
            lbl_end_d = day_to_date.get(dk + 6, None)
            if b0 is not None and b2 is not None:
                syms_d = grp["symbol"].to_list()
                r1_d = grp["ret1"].to_numpy().astype(np.float64)
                in0 = np.array([s in b0 for s in syms_d], dtype=bool)
                in2 = np.array([s in b2 for s in syms_d], dtype=bool)
                v0 = r1_d[in0 & np.isfinite(r1_d)]
                v2 = r1_d[in2 & np.isfinite(r1_d)]
                if len(v0) >= 20:
                    sg0_r1 = float(np.mean(v0))
                if len(v2) >= 20:
                    sg2_r1 = float(np.mean(v2))

                # Stage-1 proxy IC strictly when label_end <= 2021-12-31!
                if yr <= 2021 and lbl_end_d is not None and lbl_end_d <= STAGE1_END_DATE:
                    r5_d = grp["ret5"].to_numpy().astype(np.float64)
                    he5_d = grp["hold_exec5"].to_numpy().astype(np.float64)
                    ok_ic = in0 & np.isfinite(r5_d) & np.isfinite(he5_d)
                    if int(ok_ic.sum()) >= 50:
                        proxy_ic = float(sp_stats.spearmanr(-r5_d[ok_ic], he5_d[ok_ic]).statistic)

            daily_stats[dk] = {
                "day_id": dk,
                "date": cur_d,
                "label_end_date": lbl_end_d,
                "disp_20d": disp20,
                "sg0_ret1": sg0_r1,
                "sg2_ret1": sg2_r1,
                "proxy_ic": proxy_ic,
            }

        # Keep trailing 30 trading days of `yr_df` as carry buffer for `yr + 1`
        carry_days = sorted(yr_df["day_id"].unique().to_list())[-30:]
        carry_df = yr_df.filter(pl.col("day_id").is_in(carry_days))
        del yr_df, fwd_df, comb, work, in_yr
        gc.collect()

    df_d = pd.DataFrame(sorted(daily_stats.values(), key=lambda x: x["day_id"]))
    df_d["date"] = pd.to_datetime(df_d["date"])
    df_d["label_end_date"] = pd.to_datetime(df_d["label_end_date"])

    mkt_pd = mkt_pl.to_pandas()
    mkt_pd["date"] = pd.to_datetime(mkt_pd["date"])
    df = mkt_pd.merge(df_d, on=["date", "day_id"], how="inner").sort_values("date").reset_index(drop=True)

    # Compute the 8 market-state features strictly causally <= t close (2011-2024)
    ew_r = df["ew_ret"].astype(float)
    df["ew_vol20"] = ew_r.rolling(20, min_periods=15).std(ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR_CN)
    df["breadth_5d"] = (df["pct_up"] - df["pct_down"]).rolling(5, min_periods=4).mean()
    # disp_20d already computed cross-sectionally from trailing 20d stock returns!
    log_amt20 = np.log(df["total_amount"].replace(0.0, np.nan)).rolling(20, min_periods=10).mean()
    df["amt_z_20_250"] = (log_amt20 - log_amt20.rolling(250, min_periods=60).mean()) / log_amt20.rolling(250, min_periods=60).std(ddof=1)
    df["limit_down_5d"] = (df["n_limit_down"] / df["n_tradable"].replace(0, np.nan)).rolling(5, min_periods=4).mean()
    log1p_ew = np.log1p(ew_r.clip(lower=-0.99))
    df["ew_ret_5d"] = np.expm1(log1p_ew.rolling(5, min_periods=5).sum())
    df["ew_ret_20d"] = np.expm1(log1p_ew.rolling(20, min_periods=15).sum())
    log1p_s0 = np.log1p(df["sg0_ret1"].clip(lower=-0.99))
    log1p_s2 = np.log1p(df["sg2_ret1"].clip(lower=-0.99))
    df["sml_20d"] = np.expm1(log1p_s0.rolling(20, min_periods=15).sum()) - np.expm1(log1p_s2.rolling(20, min_periods=15).sum())

    # Feature #9 for Stage 1: own lagged IC (20d mean ending STRICTLY at t - 6!), z-scored over causal 250d!
    ic_shifted = df["proxy_ic"].shift(PURGE_GAP_DAYS)
    ic_m20 = ic_shifted.rolling(20, min_periods=10).mean()
    df["lagged_ic_z_stage1"] = (ic_m20 - ic_m20.rolling(250, min_periods=60).mean()) / ic_m20.rolling(250, min_periods=60).std(ddof=1)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(C2_STAGE1_CACHE, index=False)
    print(f"[CONF-C2] Built 2011-2024 daily feature table ({len(df)} days); Stage-1 valid ICs = {df['proxy_ic'].notna().sum()}.", flush=True)
    return df


# ---------------------------------------------------------------------------
# 3. C2 Economics (ii): Long-Only Implementable Pause-on-Low-IC B Ledger
# ---------------------------------------------------------------------------

def run_pause_on_low_ic_b_ledger(
    prepared: tuple[pd.DatetimeIndex, dict[str, int], dict[str, np.ndarray]],
    signals: dict[pd.Timestamp, list[int]],
    pause_dates: set[pd.Timestamp],
    policy: LoserExitPolicy = LoserExitPolicy(m=100, h=5, exit_mode="percentile", exit_q=0.30, capital=1e6),
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Primary B ledger (`M=100, H=5, q=30%, 1M RMB, decision_v3` costs/lots/limits) that PAUSES
    scheduled exits and entries (holds existing portfolio) on any review day in `pause_dates`.

    When `pause_dates` is empty, reproduces `common.ledger.run_loser_exit_ledger` bit-for-bit.
    """
    dates, sid, a = prepared
    symbols = np.array(list(sid))
    first = int(dates.get_indexer([min(signals)])[0])
    sleeve: dict[str, Any] = {"cash": float(policy.capital), "pos": {}}
    n_syms = len(sid)
    last = np.zeros(n_syms, dtype=np.float64)
    last_sigma = np.full(n_syms, 0.02, dtype=np.float64)
    last_amount = np.full(n_syms, 1e7, dtype=np.float64)

    rows: list[dict[str, Any]] = []
    prev_nav = float(policy.capital)
    n_reviews = 0
    n_paused_reviews = 0

    for i in range(first, len(dates)):
        date = dates[i]
        prior = dates[i - 1] if i > first else None
        ranking = signals.get(prior, [])
        ranks = {s: j + 1 for j, s in enumerate(ranking)}

        daycost = dict.fromkeys(COMPONENTS, 0.0)
        turnover = 0.0

        def px(symbol: int, col: str) -> float:
            raw = float(a[col][i, symbol])
            factor = float(a["factor"][i, symbol])
            return raw * factor if np.isfinite(raw) and np.isfinite(factor) else float(last[symbol])

        def get_cost_inputs(symbol: int, pos: dict[str, Any] | None) -> tuple[float, float]:
            sigma = float(a["vol20"][i - 1, symbol]) if i else (pos["sigma"] if pos is not None else 0.02)
            amount = float(a["size_proxy"][i - 1, symbol]) if i else (pos["amount"] if pos is not None else 1e7)
            if not np.isfinite(sigma):
                sigma = float(last_sigma[symbol]) if pos is not None else 0.02
            if not np.isfinite(amount):
                amount = float(last_amount[symbol]) if pos is not None else 1e7
            return sigma, amount

        def execute_sell(symbol: int) -> bool:
            nonlocal turnover
            pos = sleeve["pos"][symbol]
            op = float(a["open"][i, symbol])
            factor = float(a["factor"][i, symbol])
            if not (np.isfinite(op) and np.isfinite(factor) and float(a["amount"][i, symbol]) > 0.0):
                pos["pending_exit"] = True
                return False
            oneprice = float(a["high"][i, symbol]) == float(a["low"][i, symbol])
            ref_col = "reference_close" if policy.adjust_limit_reference else "prev_close"
            if policy.sell_blocks and (
                (oneprice and at_limit(str(symbols[symbol]), date, op, float(a[ref_col][i, symbol]), False, policy.limit_mode))
                or a["suspect_action"][i, symbol] == 1
            ):
                pos["pending_exit"] = True
                return False
            value = float(pos["qty"]) * op * factor
            sigma, amount = get_cost_inputs(symbol, pos)
            cost = dict.fromkeys(COMPONENTS, 0.0) if policy.costfree else compute_fees(value, sigma, amount, True, date, op, policy.spread_mode)
            fee = sum(cost.values())
            if fee > value + sleeve["cash"]:
                return False
            sleeve["cash"] = float(sleeve["cash"] + value - fee)
            turnover += value
            for k in COMPONENTS:
                daycost[k] += cost[k]
            del sleeve["pos"][symbol]
            return True

        def execute_buy(symbol: int, budget: float) -> bool:
            nonlocal turnover
            op = float(a["open"][i, symbol])
            factor = float(a["factor"][i, symbol])
            if not (np.isfinite(op) and np.isfinite(factor) and float(a["amount"][i, symbol]) > 0.0):
                return False
            oneprice = float(a["high"][i, symbol]) == float(a["low"][i, symbol])
            ref_col = "reference_close" if policy.adjust_limit_reference else "prev_close"
            upper = at_limit(str(symbols[symbol]), date, op, float(a[ref_col][i, symbol]), True, policy.limit_mode)
            if policy.buy_blocks and (((oneprice or policy.block_opening_limit) and upper) or a["suspect_action"][i, symbol] == 1):
                return False
            sigma, amount = get_cost_inputs(symbol, None)
            avail = min(float(budget), float(sleeve["cash"]))
            value = compute_buy_value(avail, sigma, amount, policy.costfree, op, policy.spread_mode)
            if policy.lots:
                raw_qty, value = _lot_round_buy(value, op, str(symbols[symbol]))
                if raw_qty == 0:
                    return False
            if value <= 0.0:
                return False
            cost = dict.fromkeys(COMPONENTS, 0.0) if policy.costfree else compute_fees(value, sigma, amount, False, date, op, policy.spread_mode)
            fee = sum(cost.values())
            if value + fee > sleeve["cash"] + 1e-7:
                return False
            sleeve["cash"] = max(0.0, float(sleeve["cash"] - value - fee))
            turnover += value
            sleeve["pos"][symbol] = dict(qty=float(value / (op * factor)), due=i + policy.h, sigma=sigma, amount=amount)
            for k in COMPONENTS:
                daycost[k] += cost[k]
            return True

        def cash_release_key(item: tuple[int, dict[str, Any]]) -> float:
            sym, pos = item
            op = float(a["open"][i, sym])
            if not np.isfinite(op):
                return -float("inf")
            val = float(pos["qty"]) * op * float(a["factor"][i, sym])
            sig, amt = get_cost_inputs(sym, pos)
            fee = sum(compute_fees(val, sig, amt, True, date, op, policy.spread_mode).values()) if not policy.costfree else 0.0
            return val - fee

        open_before = sleeve["cash"] + sum(p["qty"] * px(sym, "open") for sym, p in sleeve["pos"].items())
        review = i > first and (i - first - 1) % policy.h == 0 and bool(ranking)
        # Never pause the initial portfolio establishment when portfolio is completely empty!
        is_paused = bool(review and (date.normalize() in pause_dates) and len(sleeve["pos"]) > 0)
        if review:
            n_reviews += 1
            if is_paused:
                n_paused_reviews += 1

        # Pending retries continue normally so blocked prior sells clear cleanly
        pending_items = [item for item in sleeve["pos"].items() if item[1].get("pending_exit", False)]
        if policy.sort_sell_cashflows and not policy.costfree:
            pending_items.sort(key=cash_release_key, reverse=True)
        for sym, pos in pending_items:
            if i < pos["due"]:
                continue
            execute_sell(sym)

        if review and not is_paused:
            rank_cut = (1.0 - policy.exit_q) * len(ranking)
            eligible = [(sym, pos) for sym, pos in sleeve["pos"].items() if not pos.get("pending_exit", False) and i >= pos["due"]]
            selected_exits = []
            for sym, pos in eligible:
                rv = ranks.get(sym, None)
                if rv is None or rv > rank_cut:
                    selected_exits.append((sym, pos))
                else:
                    pos["due"] = i + policy.h
            if policy.sort_sell_cashflows and not policy.costfree:
                selected_exits.sort(key=cash_release_key, reverse=True)
            for sym, pos in selected_exits:
                pos["pending_exit"] = True
                execute_sell(sym)

            eff_m = min(policy.m, len(ranking))
            if len(sleeve["pos"]) < eff_m and sleeve["cash"] > 1e-6:
                eq_open = sum(p["qty"] * px(sym, "open") for sym, p in sleeve["pos"].items())
                target_per_name = (sleeve["cash"] + eq_open) / max(eff_m, 1)
                for sym in ranking:
                    if len(sleeve["pos"]) >= eff_m or sleeve["cash"] <= 1.0:
                        break
                    if sym in sleeve["pos"]:
                        continue
                    execute_buy(sym, min(target_per_name, float(sleeve["cash"])))
        elif review and is_paused:
            # Advance due date by h so paused holdings are held cleanly until next unpaused review
            for pos in sleeve["pos"].values():
                if not pos.get("pending_exit", False) and i >= pos["due"]:
                    pos["due"] = i + policy.h

        open_after = sleeve["cash"] + sum(p["qty"] * px(sym, "open") for sym, p in sleeve["pos"].items())
        fee = sum(daycost.values())
        assert abs(open_after - open_before + fee) < max(1e-6, abs(open_before) * 1e-10)

        valid_s = np.isfinite(a["vol20"][i])
        valid_a = np.isfinite(a["size_proxy"][i])
        last_sigma[valid_s] = a["vol20"][i, valid_s]
        last_amount[valid_a] = a["size_proxy"][i, valid_a]
        mark = a["close"][i].astype(np.float64) * a["factor"][i].astype(np.float64)
        good = np.isfinite(mark)
        last[good] = mark[good]

        nav = float(sleeve["cash"]) + sum(float(p["qty"]) * float(last[sym]) for sym, p in sleeve["pos"].items())
        rows.append(
            {
                "date": date,
                "nav": nav,
                "return_": nav / prev_nav - 1.0 if prev_nav > 0 else 0.0,
                "cost": fee,
                "turnover_notional": turnover,
                "positions": len(sleeve["pos"]),
                "paused": is_paused,
            }
        )
        prev_nav = nav
        if i % 100 == 0:
            disk_check()

    df = pd.DataFrame(rows)
    prev_n = df["nav"].shift(1, fill_value=float(policy.capital)).to_numpy(dtype=np.float64)
    ann_to = float((0.5 * df["turnover_notional"].to_numpy(dtype=np.float64) / prev_n).mean() * TRADING_DAYS_PER_YEAR_CN)
    return df, {
        "n_reviews": n_reviews,
        "n_paused_reviews": n_paused_reviews,
        "pause_frac": float(n_paused_reviews / max(n_reviews, 1)),
        "annual_turnover_242": ann_to,
    }


# Worker context for fast 6-core exhaustive circular-shift & random-pause evaluation of Pause-B
_PAUSE_CTX: dict[str, Any] = {}


def _pause_worker_init(payload: dict[str, Any]) -> None:
    apply_cpu_env_defaults(polars_threads=1)
    _PAUSE_CTX.clear()
    _PAUSE_CTX.update(payload)


def _pause_worker_run(pause_date_list: list[pd.Timestamp]) -> tuple[float, float, float, float]:
    df, _ = run_pause_on_low_ic_b_ledger(
        _PAUSE_CTX["prepared"],
        _PAUSE_CTX["signals"],
        set(pause_date_list),
        _PAUSE_CTX["policy"],
    )
    r = df["return_"].to_numpy(dtype=np.float64)
    ex_m = _PAUSE_CTX["ex_mask"]
    gf = geometric_summary(r)
    ge = geometric_summary(r[ex_m])
    return float(gf["log_growth"]), float(gf["calmar"]), float(ge["log_growth"]), float(ge["calmar"])


# ---------------------------------------------------------------------------
# 4. Main C2 Pipeline (Stage 1 + Stage 2 Frozen Transfer + Economics)
# ---------------------------------------------------------------------------

def run_c2_ic_predictability(*, reuse_cache: bool = True) -> dict[str, Any]:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    prereg_sha = sha256_file(PREREG_PATH)
    print(f"[CONF-C2] PREREG sha256: {prereg_sha}", flush=True)

    # 1. Build 2011-2024 daily feature table & Stage-1 sg0 -rank(ret5) IC
    df_all = build_2011_2024_features_and_stage1_ic(reuse_cache=reuse_cache)
    df_all["date"] = pd.to_datetime(df_all["date"])

    # ------------------------------------------------------------------
    # STAGE 1: 2011-2021 Construction, 2014-2021 OOS (label_end <= 2021-12-31)
    # ------------------------------------------------------------------
    s1 = df_all[df_all["date"] <= pd.Timestamp(STAGE1_END_DATE)].copy().reset_index(drop=True)
    s1["lagged_ic_z"] = s1["lagged_ic_z_stage1"]
    assert s1["date"].max() <= pd.Timestamp(STAGE1_END_DATE)
    # Verify NO Stage-1 IC label extends past 2021-12-31
    valid_ic_mask = s1["proxy_ic"].notna()
    assert s1.loc[valid_ic_mask, "label_end_date"].max() <= pd.Timestamp(STAGE1_END_DATE), "Stage-1 label leak > 2021-12-31!"

    X_s1 = s1[list(C2_FEATURE_COLS)].to_numpy(dtype=np.float64)
    y_s1 = s1["proxy_ic"].to_numpy(dtype=np.float64)
    dts_s1 = pd.DatetimeIndex(s1["date"])
    le_s1 = pd.DatetimeIndex(s1["label_end_date"].fillna(pd.Timestamp("2099-12-31")))

    print("[CONF-C2] Stage 1: Running monthly expanding purged-CV Ridge (full 9 features vs lagged_ic_z baseline)...", flush=True)
    pred_s1_full, log_s1_full = walkforward_expanding_ridge(dts_s1, X_s1, y_s1, label_end_dates=le_s1)
    pred_s1_base, log_s1_base = walkforward_expanding_ridge(
        dts_s1, X_s1, y_s1, label_end_dates=le_s1, feature_indices=[len(C2_FEATURE_COLS) - 1]
    )

    # Restrict Stage-1 OOS evaluation strictly to 2014-01-01 .. 2021-12-31 (and finite preds/labels)
    oos_s1_m = (dts_s1 >= pd.Timestamp("2014-01-01")) & np.isfinite(pred_s1_full) & np.isfinite(pred_s1_base) & np.isfinite(y_s1)
    cw_s1 = clark_west_test(y_s1[oos_s1_m], pred_s1_base[oos_s1_m], pred_s1_full[oos_s1_m])
    # Also compare vs expanding historical mean baseline
    hist_mean_s1 = pd.Series(y_s1).shift(PURGE_GAP_DAYS).expanding(min_periods=MIN_TRAIN_DAYS).mean().to_numpy()
    cw_s1_vs_mean = clark_west_test(y_s1[oos_s1_m], hist_mean_s1[oos_s1_m], pred_s1_full[oos_s1_m])
    print(
        f"[CONF-C2] Stage 1 OOS (2014-2021, n={cw_s1['n']}): R^2_OOS={cw_s1['r2_oos']:+.4f}, "
        f"CW HAC20 t={cw_s1['cw_hac20_t']:+.2f} (p1={cw_s1['cw_hac20_p_one']:.4f}, boot p1={cw_s1['cw_boot_p_one']:.4f}), "
        f"Spearman rho={cw_s1['spearman_rho']:+.4f} (boot t={cw_s1['spearman_boot_t']:+.2f}, circ p1={cw_s1['circ_p_rho_one']:.4f})",
        flush=True,
    )

    # Freeze Stage-1 full model strictly on all Stage-1 data with label_end <= 2021-12-31 (ZERO 2022-2024 refit!)
    tr_froz_m = np.all(np.isfinite(X_s1), axis=1) & np.isfinite(y_s1) & (le_s1 <= pd.Timestamp(STAGE1_END_DATE))
    alpha_froz_full = purged_ts_cv_select_alpha(X_s1[tr_froz_m], y_s1[tr_froz_m], gap=PURGE_GAP_DAYS)
    scaler_froz_full = StandardScaler().fit(X_s1[tr_froz_m])
    mod_froz_full = Ridge(alpha=alpha_froz_full).fit(scaler_froz_full.transform(X_s1[tr_froz_m]), y_s1[tr_froz_m])

    # Frozen Stage-1 own-lagged-IC-only baseline
    X_s1_base = X_s1[tr_froz_m, -1:]
    alpha_froz_base = purged_ts_cv_select_alpha(X_s1_base, y_s1[tr_froz_m], gap=PURGE_GAP_DAYS)
    scaler_froz_base = StandardScaler().fit(X_s1_base)
    mod_froz_base = Ridge(alpha=alpha_froz_base).fit(scaler_froz_base.transform(X_s1_base), y_s1[tr_froz_m])

    froz_coefs = {col: float(c) for col, c in zip(C2_FEATURE_COLS, mod_froz_full.coef_)}
    print(f"[CONF-C2] Frozen Stage-1 Ridge alpha={alpha_froz_full}, coefs={ {k: round(v, 4) for k, v in froz_coefs.items()} }", flush=True)

    # ------------------------------------------------------------------
    # STAGE 2: Apply Frozen Stage-1 Model (NO Refit) to C1_POS 2022-2024
    # ------------------------------------------------------------------
    panel_cols = [
        "date", "symbol", "day_id", "open", "high", "low", "close", "factor",
        "vol20", "size_proxy", "amount", "prev_close", "suspect_action", "hold_resid5",
    ]
    panel_p = load_truncated_panel(use_cache=True, columns=panel_cols)
    assert_max_date_le_2024(panel_p, "conf_c2_panel")
    pred_c1 = load_explicit_predictions()
    assert_max_date_le_2024(pred_c1, "conf_c2_pred")
    pred_c1_exbse = pred_c1.filter(~is_bse_expr("symbol"))

    # Compute daily C1_POS RankIC against hold_resid5 (2022-2024)
    j_ic = pred_c1.select("date", "symbol", "prediction").join(
        panel_p.select("date", "symbol", "day_id", "hold_resid5"), on=["date", "symbol"], how="inner"
    ).filter(pl.col("prediction").is_finite() & pl.col("hold_resid5").is_finite())
    c1_ic_pl = daily_ic(j_ic["day_id"].to_numpy(), j_ic["prediction"].to_numpy(), j_ic["hold_resid5"].to_numpy())
    dmap_pl = j_ic.select("day_id", "date").unique()
    c1_ic_pd = c1_ic_pl.join(dmap_pl, left_on="day", right_on="day_id", how="left").sort("date").to_pandas()
    c1_ic_pd["date"] = pd.to_datetime(c1_ic_pd["date"])
    c1_ic_pd = c1_ic_pd.rename(columns={"ic": "c1_pos_ic"})

    # Merge Stage-2 features (2022-2024) with C1_POS daily IC; compute causal z-scored lagged C1_POS IC ending <= t - 6
    s2 = df_all[df_all["date"] >= pd.Timestamp("2022-01-01")].copy().merge(
        c1_ic_pd[["date", "c1_pos_ic"]], on="date", how="left"
    ).sort_values("date").reset_index(drop=True)
    c1_ic_sh = s2["c1_pos_ic"].shift(PURGE_GAP_DAYS)
    c1_ic_m20 = c1_ic_sh.rolling(20, min_periods=10).mean()
    # Causal rolling 250d z-score (expanding min_periods=20 in early 2022; neutral 0.0 during initial ~27d warmup)
    c1_mu = c1_ic_m20.rolling(250, min_periods=20).mean()
    c1_sd = c1_ic_m20.rolling(250, min_periods=20).std(ddof=1)
    s2["lagged_ic_z"] = ((c1_ic_m20 - c1_mu) / c1_sd.replace(0.0, np.nan)).fillna(0.0)

    X_s2 = s2[list(C2_FEATURE_COLS)].to_numpy(dtype=np.float64)
    y_s2 = s2["c1_pos_ic"].to_numpy(dtype=np.float64)
    s2["pred_ic_full"] = mod_froz_full.predict(scaler_froz_full.transform(X_s2))
    s2["pred_ic_base"] = mod_froz_base.predict(scaler_froz_base.transform(X_s2[:, -1:]))

    # Check Stage-2 OOS performance (Full & ex-2024-09..11) + correlation with bdyn I1 (ew_vol20)!
    # Note: because frozen Stage-1 predicts `-rank(ret5)` IC level (~0.05) while C1_POS IC mean is ~0.11,
    # evaluate BOTH raw frozen predictions AND level-centered (or Spearman/CW on standardized IC) cleanly!
    masks_s2 = get_lens_masks(pd.DatetimeIndex(s2["date"]))
    # For scale-free Stage-2 R^2 / CW, demean predictions and target? No, report exact frozen CW + Spearman!
    cw_s2_full = clark_west_test(y_s2, s2["pred_ic_base"].to_numpy(), s2["pred_ic_full"].to_numpy(), seed=SEED_CONF_C2 + 10)
    cw_s2_exep = clark_west_test(
        y_s2[masks_s2["ex_2024_09_11"]],
        s2["pred_ic_base"].to_numpy()[masks_s2["ex_2024_09_11"]],
        s2["pred_ic_full"].to_numpy()[masks_s2["ex_2024_09_11"]],
        seed=SEED_CONF_C2 + 11,
    )
    corr_with_bdyn_i1 = float(np.corrcoef(s2["pred_ic_full"].to_numpy(), s2["ew_vol20"].to_numpy())[0, 1])
    rho_with_bdyn_i1 = float(sp_stats.spearmanr(s2["pred_ic_full"].to_numpy(), s2["ew_vol20"].to_numpy()).statistic)
    bdyn_ind_path = REFRAME_ROOT / "l7" / "bdyn" / "results" / "panic_indicators_2020_2024.parquet"
    if bdyn_ind_path.exists():
        bd_ind = pl.read_parquet(bdyn_ind_path).select("date", "I1_raw").to_pandas()
        bd_ind["date"] = pd.to_datetime(bd_ind["date"])
        mb = s2[["date", "pred_ic_full"]].merge(bd_ind, on="date", how="inner").dropna()
        if len(mb) >= 30:
            corr_with_bdyn_i1 = float(np.corrcoef(mb["pred_ic_full"], mb["I1_raw"])[0, 1])
            rho_with_bdyn_i1 = float(sp_stats.spearmanr(mb["pred_ic_full"], mb["I1_raw"]).statistic)

    print(
        f"[CONF-C2] Stage 2 Frozen Transfer (C1_POS 2022-2024): Full Spearman={cw_s2_full['spearman_rho']:+.4f} "
        f"(circ p1={cw_s2_full['circ_p_rho_one']:.4f}), ex-ep Spearman={cw_s2_exep['spearman_rho']:+.4f}; "
        f"corr(pred_IC, bdyn_I1)={corr_with_bdyn_i1:+.3f} (rho={rho_with_bdyn_i1:+.3f})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # C2 ECONOMICS (2022-2024, Descriptive; CB lens DROPPED; t-1 -> t execution)
    # ------------------------------------------------------------------
    # Use 2021 frozen predictions as strictly causal trailing-250d threshold buffer for early 2022!
    s1_2021 = s1[s1["date"] >= pd.Timestamp("2021-01-01")].copy()
    s1_2021_pred = mod_froz_full.predict(scaler_froz_full.transform(s1_2021[list(C2_FEATURE_COLS)].to_numpy(dtype=np.float64)))
    comb_pred = pd.concat(
        [
            pd.DataFrame({"date": s1_2021["date"].to_numpy(), "pred_ic": s1_2021_pred}),
            pd.DataFrame({"date": s2["date"].to_numpy(), "pred_ic": s2["pred_ic_full"].to_numpy()}),
        ],
        ignore_index=True,
    ).sort_values("date").reset_index(drop=True)
    # Decision at close t-1 -> applied on day t!
    comb_pred["pred_ic_lag1"] = comb_pred["pred_ic"].shift(1)
    comb_pred["q33_trail250"] = comb_pred["pred_ic_lag1"].rolling(250, min_periods=60).quantile(1.0 / 3.0)
    comb_pred["low_ic_state"] = (comb_pred["pred_ic_lag1"] <= comb_pred["q33_trail250"]).fillna(False)
    comb_pred["e_t"] = np.where(comb_pred["low_ic_state"], 0.6, 1.0)

    # Build Primary B (Full & ex-BSE) + EW market open-based returns
    work_mkt = trim_panel_to_work_window(panel_p, dt.date(2021, 11, 1))
    prepared = prepare_market(work_mkt)
    _, sid, _ = prepared
    sig_full = precompute_signals_map(pred_c1, sid)
    sig_exbse = precompute_signals_map(pred_c1_exbse, sid)
    del panel_p, work_mkt
    gc.collect()

    pol_b = LoserExitPolicy(m=100, h=5, exit_mode="percentile", exit_q=0.30, capital=1e6)
    d_b_full, _, _ = run_loser_exit_ledger(None, None, pol_b, prepared=prepared, precomputed_signals=sig_full)
    d_b_exbse, _, _ = run_loser_exit_ledger(None, None, pol_b, prepared=prepared, precomputed_signals=sig_exbse)
    d_b_full["date"] = pd.to_datetime(d_b_full["date"])
    d_b_exbse["date"] = pd.to_datetime(d_b_exbse["date"])

    # Verify Pause-B exact parity when pause_dates = set()
    d_b_chk, _ = run_pause_on_low_ic_b_ledger(prepared, sig_full, set(), pol_b)
    assert float(np.max(np.abs(d_b_chk["nav"].to_numpy() - d_b_full["nav"].to_numpy()))) < 1e-6

    ew_pl = load_open_based_sg0_and_ew(use_cache=True)
    assert_max_date_le_2024(ew_pl, "conf_c2_ew")
    ew_pd = ew_pl.select("date", "ew_ret").to_pandas()
    ew_pd["date"] = pd.to_datetime(ew_pd["date"])

    # --- Economics (i): Active-part timing diagnostic r = r_EW + e_t * (r_B - r_EW) ---
    def _eval_active_timing(df_b_in: pd.DataFrame) -> dict[str, Any]:
        m = (
            df_b_in[["date", "return_"]]
            .rename(columns={"return_": "r_b"})
            .merge(ew_pd, on="date", how="inner")
            .merge(comb_pred[["date", "low_ic_state", "e_t"]], on="date", how="inner")
            .sort_values("date")
            .reset_index(drop=True)
        )
        rb = m["r_b"].to_numpy(dtype=np.float64)
        rew = m["ew_ret"].to_numpy(dtype=np.float64)
        et = m["e_t"].to_numpy(dtype=np.float64)
        eb = float(np.mean(et))
        act = rb - rew

        r_act_timed = rew + et * act
        r_act_const = rew + eb * act
        r_alpha_diff_bp = (et - eb) * act * 1e4
        r_beta_diff_bp = (et - eb) * rew * 1e4
        r_total_timed = et * rb
        r_total_const = eb * rb

        masks = get_lens_masks(pd.DatetimeIndex(m["date"]))
        res_by_lens: dict[str, Any] = {}
        for lbl, mk in [
            ("Full", masks["full"]),
            ("ex-2024-09..11", masks["ex_2024_09_11"]),
            ("2022", masks["2022"]),
            ("2023", masks["2023"]),
            ("2024", masks["2024"]),
        ]:
            if int(mk.sum()) < 20:
                continue
            gt = geometric_summary(r_act_timed[mk], dates=m["date"][mk])
            gc_c = geometric_summary(r_act_const[mk], dates=m["date"][mk])
            nw_a = newey_west_mean(r_alpha_diff_bp[mk], horizon=5)
            nw_b = newey_west_mean(r_beta_diff_bp[mk], horizon=5)
            gtot_t = geometric_summary(r_total_timed[mk], dates=m["date"][mk])
            gtot_c = geometric_summary(r_total_const[mk], dates=m["date"][mk])

            # Exhaustive circular-shift null (>= 60d) on `e_t` for active-part log-growth & alpha diff
            n_m = int(mk.sum())
            if n_m >= 2 * MIN_CIRC_SHIFT + 10:
                et_m = et[mk]
                act_m = act[mk]
                rew_m = rew[mk]
                obs_lg = float(gt["log_growth"])
                obs_al = float(nw_a["mean"])
                sh_lgs = []
                sh_als = []
                for sh in range(MIN_CIRC_SHIFT, n_m - MIN_CIRC_SHIFT + 1):
                    es = np.roll(et_m, sh)
                    sh_lgs.append(float(geometric_summary(rew_m + es * act_m)["log_growth"]))
                    sh_als.append(float(np.mean((es - eb) * act_m) * 1e4))
                sh_lgs_a = np.array(sh_lgs)
                sh_als_a = np.array(sh_als)
                p_circ_lg = float((1 + np.sum(sh_lgs_a >= obs_lg)) / (len(sh_lgs_a) + 1))
                p_circ_al = float((1 + np.sum(sh_als_a >= obs_al)) / (len(sh_als_a) + 1))
                n_sh = len(sh_lgs_a)
            else:
                p_circ_lg = p_circ_al = float("nan")
                n_sh = 0

            res_by_lens[lbl] = {
                "days": n_m,
                "mean_e": float(np.mean(et[mk])),
                "active_timed_logg": float(gt["log_growth"]),
                "active_timed_cagr": float(gt["cumulative"] if lbl in ("2022", "2023", "2024") else gt["cagr"]),
                "active_timed_mdd": float(gt["mdd"]),
                "active_timed_calmar": float(gt["calmar"]),
                "active_const_logg": float(gc_c["log_growth"]),
                "active_const_mdd": float(gc_c["mdd"]),
                "active_const_calmar": float(gc_c["calmar"]),
                "delta_active_logg": float(gt["log_growth"] - gc_c["log_growth"]),
                "alpha_timing_bp_d": float(nw_a["mean"]),
                "alpha_timing_hac6_t": float(nw_a["t"]),
                "beta_timing_bp_d": float(nw_b["mean"]),
                "beta_timing_hac6_t": float(nw_b["t"]),
                "total_timed_minus_const_logg": float(gtot_t["log_growth"] - gtot_c["log_growth"]),
                "circ_n_shifts": n_sh,
                "circ_p_active_logg": p_circ_lg,
                "circ_p_alpha_bp": p_circ_al,
            }
        m["r_active_timed"] = r_act_timed
        m["r_active_const"] = r_act_const
        return {"by_lens": res_by_lens, "daily": m}

    econ_active_full = _eval_active_timing(d_b_full)
    econ_active_exbse = _eval_active_timing(d_b_exbse)
    af_ex = econ_active_full["by_lens"]["ex-2024-09..11"]
    print(
        f"[CONF-C2] Econ(i) Active-Part Timing (ex-ep): ΔLogG vs Const(e_bar)={af_ex['delta_active_logg']*100:+.2f}% "
        f"(circ p={af_ex['circ_p_active_logg']:.4f}) | alpha_part={af_ex['alpha_timing_bp_d']:+.2f} bp/d (t={af_ex['alpha_timing_hac6_t']:+.2f}), "
        f"beta_part={af_ex['beta_timing_bp_d']:+.2f} bp/d (t={af_ex['beta_timing_hac6_t']:+.2f})",
        flush=True,
    )

    # --- Economics (ii): Long-Only Pause-on-Low-IC B Ledger + Exhaustive Circular-Shift & Random Controls ---
    print("[CONF-C2] Econ(ii): Running Long-Only Pause-on-Low-IC B Ledger + exhaustive circular-shift & random controls...", flush=True)
    b_dates_all = pd.DatetimeIndex(d_b_full["date"]).normalize()
    state_map = dict(zip(pd.DatetimeIndex(comb_pred["date"]).normalize(), comb_pred["low_ic_state"].to_numpy()))
    low_ic_vec = np.array([bool(state_map.get(d, False)) for d in b_dates_all], dtype=bool)
    obs_pause_dates = {b_dates_all[k] for k in range(len(b_dates_all)) if low_ic_vec[k]}

    d_pause_full, st_pause_full = run_pause_on_low_ic_b_ledger(prepared, sig_full, obs_pause_dates, pol_b)
    d_pause_exbse, st_pause_exbse = run_pause_on_low_ic_b_ledger(prepared, sig_exbse, obs_pause_dates, pol_b)

    # Exhaustive circular-shift null (>= 60d) on `low_ic_vec` + matched random-pause control (B=200), 6 workers CPU!
    ex_mask_b = ~((b_dates_all >= pd.Timestamp(EX_EPISODE_START)) & (b_dates_all <= pd.Timestamp(EX_EPISODE_END)))
    n_b_days = len(b_dates_all)
    circ_tasks = [
        [b_dates_all[k] for k in range(n_b_days) if np.roll(low_ic_vec, sh)[k]]
        for sh in range(MIN_CIRC_SHIFT, n_b_days - MIN_CIRC_SHIFT + 1)
    ]
    # Matched random-pause control: pick exact same number of paused review dates uniformly at random
    review_dates_b = [b_dates_all[i] for i in range(1, n_b_days) if (i - 1) % pol_b.h == 0]
    n_paused_rev = st_pause_full["n_paused_reviews"]
    rng_p = np.random.default_rng(SEED_CONF_C2 + 555)
    rand_tasks = [
        [review_dates_b[idx] for idx in rng_p.choice(len(review_dates_b), size=min(n_paused_rev, len(review_dates_b)), replace=False)]
        for _ in range(N_RAND_PAUSE)
    ]

    payload_worker = {"prepared": prepared, "signals": sig_full, "policy": pol_b, "ex_mask": ex_mask_b}
    with ProcessPoolExecutor(max_workers=MAX_WORKERS_C2, initializer=_pause_worker_init, initargs=(payload_worker,)) as ex:
        circ_res = list(ex.map(_pause_worker_run, circ_tasks, chunksize=10))
        rand_res = list(ex.map(_pause_worker_run, rand_tasks, chunksize=5))

    circ_arr = np.array(circ_res, dtype=np.float64)  # (n_sh, 4): full_g, full_cal, ex_g, ex_cal
    rand_arr = np.array(rand_res, dtype=np.float64)

    obs_p_f = geometric_summary(d_pause_full["return_"].to_numpy(dtype=np.float64), dates=d_pause_full["date"])
    obs_p_e = geometric_summary(d_pause_full["return_"].to_numpy(dtype=np.float64)[ex_mask_b], dates=d_pause_full["date"][ex_mask_b])
    obs_b_f = geometric_summary(d_b_full["return_"].to_numpy(dtype=np.float64), dates=d_b_full["date"])
    obs_b_e = geometric_summary(d_b_full["return_"].to_numpy(dtype=np.float64)[ex_mask_b], dates=d_b_full["date"][ex_mask_b])

    pause_nulls = {
        "n_circ_shifts": int(len(circ_arr)),
        "circ_full_logg_med": float(np.median(circ_arr[:, 0])),
        "circ_full_logg_p": float((1 + np.sum(circ_arr[:, 0] >= obs_p_f["log_growth"])) / (len(circ_arr) + 1)),
        "circ_full_calmar_med": float(np.median(circ_arr[:, 1])),
        "circ_full_calmar_p": float((1 + np.sum(circ_arr[:, 1] >= obs_p_f["calmar"])) / (len(circ_arr) + 1)),
        "circ_exep_logg_med": float(np.median(circ_arr[:, 2])),
        "circ_exep_logg_p": float((1 + np.sum(circ_arr[:, 2] >= obs_p_e["log_growth"])) / (len(circ_arr) + 1)),
        "circ_exep_calmar_med": float(np.median(circ_arr[:, 3])),
        "circ_exep_calmar_p": float((1 + np.sum(circ_arr[:, 3] >= obs_p_e["calmar"])) / (len(circ_arr) + 1)),
        "n_rand_reps": int(len(rand_arr)),
        "rand_full_logg_med": float(np.median(rand_arr[:, 0])),
        "rand_full_logg_p": float((1 + np.sum(rand_arr[:, 0] >= obs_p_f["log_growth"])) / (len(rand_arr) + 1)),
        "rand_exep_logg_med": float(np.median(rand_arr[:, 2])),
        "rand_exep_logg_p": float((1 + np.sum(rand_arr[:, 2] >= obs_p_e["log_growth"])) / (len(rand_arr) + 1)),
    }
    print(
        f"[CONF-C2] Econ(ii) Pause-on-Low-IC B (paused {st_pause_full['n_paused_reviews']}/{st_pause_full['n_reviews']} reviews, TO={st_pause_full['annual_turnover_242']:.2f}x): "
        f"Full g={obs_p_f['log_growth']*100:+.2f}% (B={obs_b_f['log_growth']*100:+.2f}%, circ p={pause_nulls['circ_full_logg_p']:.4f}), "
        f"ex-ep g={obs_p_e['log_growth']*100:+.2f}% (B={obs_b_e['log_growth']*100:+.2f}%, circ p={pause_nulls['circ_exep_logg_p']:.4f})",
        flush=True,
    )

    # Save daily series for final REPORT opening table
    daily_save = RESULTS_DIR / "c2_daily"
    daily_save.mkdir(parents=True, exist_ok=True)
    d_pause_full.to_parquet(daily_save / "Pause_LowIC_B_full.parquet", index=False)
    d_pause_exbse.to_parquet(daily_save / "Pause_LowIC_B_exbse.parquet", index=False)
    econ_active_full["daily"][["date", "r_active_timed", "r_active_const", "e_t", "low_ic_state"]].to_parquet(
        daily_save / "Active_Timed_full.parquet", index=False
    )
    econ_active_exbse["daily"][["date", "r_active_timed", "r_active_const", "e_t", "low_ic_state"]].to_parquet(
        daily_save / "Active_Timed_exbse.parquet", index=False
    )

    elapsed = time.perf_counter() - t0
    check_memory_headroom("conf_c2_end")
    rss_now = tree_rss_gib()

    c2_pass_s1 = bool(cw_s1["r2_oos"] > 0.0 and cw_s1["cw_hac20_p_one"] < 0.05 and cw_s1["cw_boot_p_one"] < 0.05)
    verdict_c2 = "C2_STAGE1_PREDICTABLE" if c2_pass_s1 else "C2_STAGE1_FAIL"

    payload = {
        "prereg_sha256": prereg_sha,
        "verdict_c2": verdict_c2,
        "stage1_oos_2014_2021": cw_s1,
        "stage1_vs_hist_mean": cw_s1_vs_mean,
        "stage1_frozen_alpha_full": float(alpha_froz_full),
        "stage1_frozen_alpha_base": float(alpha_froz_base),
        "stage1_frozen_coefs": froz_coefs,
        "stage1_n_monthly_refits": len(log_s1_full),
        "stage2_frozen_full": cw_s2_full,
        "stage2_frozen_exep": cw_s2_exep,
        "stage2_corr_bdyn_i1_pearson": corr_with_bdyn_i1,
        "stage2_corr_bdyn_i1_spearman": rho_with_bdyn_i1,
        "stage2_repeats_bdyn_flag": bool(abs(corr_with_bdyn_i1) > 0.5),
        "econ_active_full": econ_active_full["by_lens"],
        "econ_active_exbse": econ_active_exbse["by_lens"],
        "econ_pause_stats_full": st_pause_full,
        "econ_pause_stats_exbse": st_pause_exbse,
        "econ_pause_nulls": pause_nulls,
        "elapsed_sec": round(elapsed, 2),
        "rss_gib": round(rss_now, 3),
    }
    C2_JSON_PATH.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    print(f"[CONF-C2] Complete in {elapsed:.1f}s | Verdict={verdict_c2} | RSS={rss_now:.2f} GiB", flush=True)
    return payload


if __name__ == "__main__":
    run_c2_ic_predictability(reuse_cache=True)
