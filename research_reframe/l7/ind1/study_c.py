"""L7 IND1 Part C (`I049` / `E052`): Theme Contagion Epidemic Model (`2011–2019` Discovery, `2020–2024` Replication).

Strictly follows `D:\\quant\\research_reframe\\l7\\ind1\\PREREG_C.md` and `L7_IND1_SYNTHESIS_v0.2.md` §C:
- Primary discovery: `2011–2019` (`daily_ext_2011_2019.parquet`), with sub-periods `2011–2015` & `2016–2019`.
- Replication (descriptive): `2020–2024` (`load_truncated_panel`, strictly `<= 2024-12-31`, zero pre-launch BSE).
- Hard date cap `<= 2024-12-31` (`assert_le_2024`), never touches `D:\\quant\\qmt`, CPU-only (`POLARS_MAX_THREADS=10`).
- Themes (`>= 8` active members):
  1. Primary: strictly PIT `sw_l2` (`sw_industry_pit.parquet`, unified with `SW_RECODE_MAP`, `start_date <= date`).
  2. Secondary: monthly re-estimated 60-day daily market-residualized return correlation clusters (`<= month_start - 1`).
- Infection on day `d`: statutory limit-up close OR `(r_mkt_res > 2 * sigma60(d-1)) & (amount > 2 * med_amt20(d-1))`.
- `R_t`: primary Cori et al. (2013) Bayesian renewal estimator (Gamma(1,1) prior, 7d window, geometric SI mean=2);
  secondary Hawkes self-exciting ratio.
- Primary contrast (incremental only): uninfected members' next-3-day market-residualized open-to-open return
  (`t+1 open -> t+4 open`, excluding `EXEC_v2` limit-up open blocks), regressed on `R_t` controlling for
  `theme_ret3`, `inf_count`, `inf_share`, `own_ret5`, causal size & liquidity tercile dummies, and `date` FE.
  Two-way clustered SEs by `(date, theme)` + Romano–Wolf stepdown across all 7 declared specs.
- Economic evaluation: `0.2%` RT-cost event P&L (`2011–2019` & `2020–2024`) + full `EXEC_v2` (+ mandatory `VWAP5`
  and `NearLimit50` lenses) Module B ledgers & `L1` orthogonality on `2022–2024`.
"""
from __future__ import annotations

from research_reframe.common.config import apply_cpu_env_defaults

apply_cpu_env_defaults(polars_threads=10)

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
from sklearn.cluster import MiniBatchKMeans

from research_reframe.common.config import (
    EX_EPISODE_END,
    EX_EPISODE_START,
    REFRAME_ROOT,
    SW_PIT_PATH,
)
from research_reframe.common.data import (
    DAILY_EXT_PATH,
    is_b_share_expr,
    is_bse_expr,
    load_truncated_panel,
    trim_panel_to_work_window,
)
from research_reframe.common.exec_v2 import (
    BSE_LAUNCH_DATE,
    CHINEXT_20PCT_DATE,
    EXEC_V2_DEFAULT,
    EXEC_V2_NEARLIMIT50,
    EXEC_V2_VWAP5,
    MAIN_REG_IPO_DATE,
    build_exec_v2_aux_arrays,
    run_exec_v2_ledger,
)
from research_reframe.common.ledger import LoserExitPolicy, prepare_market
from research_reframe.common.report import (
    TRADING_DAYS_PER_YEAR_CN,
    geometric_summary,
    summarize_three_lens_returns,
)
from research_reframe.common.resources import tree_rss_gib
from research_reframe.common.stats import newey_west_mean
from research_reframe.data.ext_build.cleaning import SW_RECODE_MAP, board_price_limit_expr, classify_board_expr
from research_reframe.l7.dr.DR11.run_dr11 import build_causal_sg_map
from research_reframe.l7.dr.dr_utils import precompute_signals_map
from research_reframe.l7.ind1.audit_a import AUCTION_CACHE_PATH, PROTOCOL_SENTENCE, RESULTS_DIR
from research_reframe.l7.ind1.date_guard import IND1_MAX_DATE, IND1_MAX_DATE_STR, assert_le_2024
from research_reframe.l7.ind1.study_d import (
    romano_wolf_stepdown_from_day_infl,
    twoway_fe_ols,
)
from research_reframe.l7.nnopt.l1_surface_and_report_w import PREDS_DIR, TEST_END, TEST_START
from research_reframe.ranking_v2 import daily_ic

IND1_DIR: Path = REFRAME_ROOT / "l7" / "ind1"
STUDY_C_JSON: Path = RESULTS_DIR / "study_c_summary.json"
REPORT_C_MD: Path = IND1_DIR / "REPORT_C.md"

MIN_THEME_MEMBERS: int = 8
EVENT_RT_COST: float = 0.0020  # 0.2% round-trip cost per §C
SEED_C: int = 2026120749


# ---------------------------------------------------------------------------
# Cori et al. (2013) Bayesian Renewal R_t & Hawkes Ratio (Strictly Causal)
# ---------------------------------------------------------------------------

def geometric_serial_interval(mean_days: float = 2.0, max_lag: int = 14) -> np.ndarray:
    """Truncated geometric serial interval weights `w_1..w_{max_lag}` with mean `mean_days`."""
    p = 1.0 / float(mean_days)
    lags = np.arange(1, max_lag + 1, dtype=np.float64)
    w = ((1.0 - p) ** (lags - 1.0)) * p
    return w / w.sum()


def compute_cori_and_hawkes_rt(
    incidence: np.ndarray,
    *,
    window: int = 7,
    prior_a: float = 1.0,
    prior_b: float = 1.0,
    si_mean: float = 2.0,
    si_max_lag: int = 14,
    hawkes_decay: float = 0.5,
    hawkes_max_lag: int = 20,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute strictly causal Cori Bayesian renewal `R_t`, Hawkes ratio `R_hawkes`, and 7d incidence sum.

    Every value at index `t` uses ONLY `incidence[0..t]` (Lambda_t uses `incidence[t-max_lag..t-1]`).
    """
    inc = np.asarray(incidence, dtype=np.float64)
    n = len(inc)
    w_si = geometric_serial_interval(mean_days=si_mean, max_lag=si_max_lag)
    # Lambda[t] = sum_{s=1..si_max_lag} w_si[s-1] * inc[t - s]
    lam = np.zeros(n, dtype=np.float64)
    for s in range(1, si_max_lag + 1):
        if s < n:
            lam[s:] += w_si[s - 1] * inc[:-s]

    # Hawkes exponentially decaying intensity h[t] = sum_{s=1..20} exp(-hawkes_decay * s) * inc[t - s]
    w_hk = np.exp(-hawkes_decay * np.arange(1, hawkes_max_lag + 1, dtype=np.float64))
    w_hk = w_hk / w_hk.sum()
    hk = np.zeros(n, dtype=np.float64)
    for s in range(1, hawkes_max_lag + 1):
        if s < n:
            hk[s:] += w_hk[s - 1] * inc[:-s]

    # Rolling 7-day sums via cumsum (strictly causal [t - window + 1 .. t])
    cs_i = np.cumsum(inc)
    cs_l = np.cumsum(lam)
    cs_h = np.cumsum(hk)
    sum_i = cs_i.copy()
    sum_l = cs_l.copy()
    sum_h = cs_h.copy()
    if n > window:
        sum_i[window:] = cs_i[window:] - cs_i[:-window]
        sum_l[window:] = cs_l[window:] - cs_l[:-window]
        sum_h[window:] = cs_h[window:] - cs_h[:-window]

    r_cori = (prior_a + sum_i) / (prior_b + sum_l)
    r_hawkes = (prior_a + sum_i) / (prior_b + sum_h)
    return r_cori, r_hawkes, sum_i


# ---------------------------------------------------------------------------
# PIT SW-L2 Attachment & Monthly 60d Correlation Clusters (Strictly Causal)
# ---------------------------------------------------------------------------

def attach_sw_l2_pit(df: pl.DataFrame) -> pl.DataFrame:
    """Attach strictly Point-in-Time `sw_l2` (`start_date <= date`, `< 2025-01-01`, rename-unified)."""
    sw = (
        pl.read_parquet(SW_PIT_PATH)
        .filter(pl.col("start_date") < pl.lit(dt.date(2025, 1, 1)))
        .select(
            pl.col("symbol").cast(pl.Utf8),
            pl.col("start_date").cast(pl.Date),
            pl.col("sw_l2").cast(pl.Utf8),
        )
    )
    assert_le_2024(sw, "sw_l2_pit_raw", "start_date")
    # Unify known code renames (preserving original start_date!)
    remap_parts = [sw]
    for old_s, new_s in SW_RECODE_MAP.items():
        old_rows = sw.filter(pl.col("symbol") == old_s).with_columns(pl.lit(new_s).alias("symbol"))
        if len(old_rows) > 0:
            remap_parts.append(old_rows)
    sw_u = (
        pl.concat(remap_parts, how="vertical")
        .sort(["symbol", "start_date"])
        .unique(subset=["symbol", "start_date"], keep="last", maintain_order=True)
        .sort(["symbol", "start_date"])
    )
    out = (
        df.sort(["symbol", "date"])
        .join_asof(sw_u, left_on="date", right_on="start_date", by="symbol", strategy="backward", check_sortedness=False)
        .drop("start_date")
    )
    return out


def build_monthly_corr_clusters(
    df: pl.DataFrame,
    *,
    lookback_days: int = 60,
    min_obs: int = 40,
    n_clusters: int = 80,
    seed: int = SEED_C,
) -> pl.DataFrame:
    """Build strictly causal monthly 60-day daily market-residualized return correlation clusters.

    For each calendar month `m`, uses ONLY trading days strictly prior to the first trading day of `m`.
    Row-standardizes each stock's trailing 60-day `r_mkt_res` to unit L2 norm so Euclidean distance
    equals exact correlation distance `sqrt(2 * (1 - rho))`, then clusters via deterministic K-Means.
    Returns DataFrame `(symbol, ym, corr_cluster)` joined onto `df` by `(symbol, ym)`.
    """
    sub = (
        df.select("symbol", "date", "r_mkt_res")
        .filter(pl.col("r_mkt_res").is_finite())
        .with_columns((pl.col("date").dt.year() * 100 + pl.col("date").dt.month()).alias("ym"))
    )
    all_dates = sorted(sub["date"].unique().to_list())
    date_to_idx = {d: i for i, d in enumerate(all_dates)}
    months = sorted(sub["ym"].unique().to_list())

    # Convert to numpy arrays grouped by date index for fast slicing
    syms = sorted(sub["symbol"].unique().to_list())
    sym_to_idx = {s: i for i, s in enumerate(syms)}
    T = len(all_dates)
    S = len(syms)
    mat = np.full((T, S), np.nan, dtype=np.float32)
    di = np.array([date_to_idx[d] for d in sub["date"].to_list()], dtype=np.int32)
    si = np.array([sym_to_idx[s] for s in sub["symbol"].to_list()], dtype=np.int32)
    mat[di, si] = sub["r_mkt_res"].to_numpy().astype(np.float32)

    # First date index of each calendar month
    first_idx_by_ym: dict[int, int] = {}
    for idx, d in enumerate(all_dates):
        ym = d.year * 100 + d.month
        if ym not in first_idx_by_ym:
            first_idx_by_ym[ym] = idx

    rows_sym: list[str] = []
    rows_ym: list[int] = []
    rows_cid: list[str] = []

    for ym in months:
        m_start = first_idx_by_ym[ym]
        if m_start < min_obs:
            continue
        win = mat[max(0, m_start - lookback_days) : m_start, :]  # (W, S) strictly < m_start!
        valid_cnt = np.isfinite(win).sum(axis=0)
        keep_idx = np.flatnonzero(valid_cnt >= min_obs)
        if len(keep_idx) < n_clusters * 2:
            continue
        X = win[:, keep_idx].T.astype(np.float64)  # (N_keep, W)
        # Demean each stock across valid days, fill missing with 0 (neutral after demeaning), L2-normalize
        row_means = np.nanmean(X, axis=1, keepdims=True)
        X = np.where(np.isfinite(X), X - row_means, 0.0)
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        ok_n = (norms[:, 0] > 1e-8)
        keep_idx = keep_idx[ok_n]
        X = X[ok_n] / norms[ok_n]

        k_eff = min(n_clusters, max(10, len(keep_idx) // 25))
        km = MiniBatchKMeans(
            n_clusters=k_eff,
            random_state=seed + (ym % 10000),
            batch_size=1024,
            n_init=3,
            max_iter=50,
        )
        labels = km.fit_predict(X)
        for s_i, lbl in zip(keep_idx, labels):
            rows_sym.append(syms[s_i])
            rows_ym.append(ym)
            rows_cid.append(f"C{ym}_{int(lbl):02d}")

    cl_df = pl.DataFrame({"symbol": rows_sym, "ym": rows_ym, "corr_cluster": rows_cid})
    return (
        df.with_columns((pl.col("date").dt.year() * 100 + pl.col("date").dt.month()).alias("_ym"))
        .join(cl_df, left_on=["symbol", "_ym"], right_on=["symbol", "ym"], how="left")
        .drop("_ym")
    )


# ---------------------------------------------------------------------------
# Unified Clean Daily Loader for Discovery (2011-2019) & Replication (2020-2024)
# ---------------------------------------------------------------------------

def load_span_panel(span: str) -> pl.DataFrame:
    """Load and standardize daily panel for `span` in {'discovery_2011_2019', 'replication_2020_2024'}."""
    if span == "discovery_2011_2019":
        raw = (
            pl.scan_parquet(DAILY_EXT_PATH)
            .filter(
                (pl.col("date") >= pl.lit(dt.date(2011, 1, 1)))
                & (pl.col("date") <= pl.lit(dt.date(2019, 12, 31)))
                & pl.col("is_tradable").fill_null(False)
                & (~is_b_share_expr("symbol"))
            )
            .select(
                "symbol",
                "date",
                "day_id",
                pl.col("open").cast(pl.Float64),
                pl.col("high").cast(pl.Float64),
                pl.col("low").cast(pl.Float64),
                pl.col("close").cast(pl.Float64),
                pl.col("amount").cast(pl.Float64),
                pl.col("adj_factor").cast(pl.Float64).alias("factor"),
                pl.col("adj_close").cast(pl.Float64),
                pl.col("ret_1d").cast(pl.Float64).alias("ret1"),
                pl.col("is_st").fill_null(False).alias("is_st"),
                pl.col("is_uncapped_ipo_day").fill_null(False).alias("is_uncapped_ipo"),
                pl.col("is_limit_up").fill_null(False).alias("is_limit_up"),
                pl.col("suspect_action_v2").fill_null(False).alias("suspect_action"),
                pl.col("board").cast(pl.Utf8),
            )
            .collect(engine="streaming")
        )
        assert_le_2024(raw, "study_c_discovery", "date")
        df = (
            raw.sort(["symbol", "date"])
            .with_columns(
                (pl.col("open") * pl.col("factor")).alias("adj_open"),
                (pl.col("close").shift(1).over("symbol") * pl.col("factor").shift(1).over("symbol") / pl.col("factor")).alias("reference_close"),
                is_bse_expr("symbol").alias("is_bse"),
            )
        )
    else:
        # Replication 2020-2024 (include late 2019 from daily_ext ONLY? No, clean 2020-2024 panel starts 2020-01-02;
        # first 60 days warm up sigma60/corr_cluster cleanly inside 2020)
        cols = [
            "symbol", "date", "day_id", "open", "high", "low", "close", "amount",
            "factor", "adj_open", "adj_close", "reference_close", "ret1",
            "suspect_action", "board", "is_bse", "st_proxy", "ipo_age_days", "ipo_pre_2020",
        ]
        raw = (
            load_truncated_panel(use_cache=True, columns=cols)
            .filter((~is_b_share_expr("symbol")) & (pl.col("amount") > 0.0) & pl.col("close").is_finite())
        )
        assert_le_2024(raw, "study_c_replication", "date")
        # Compute statutory is_uncapped_ipo & is_limit_up matching EXEC_v2 rules!
        is_uncapped = (
            (~pl.col("ipo_pre_2020").fill_null(True))
            & (
                ((pl.col("board") == "bse") & (pl.col("ipo_age_days") == 0))
                | ((pl.col("board") == "star") & (pl.col("ipo_age_days") < 5))
                | ((pl.col("board") == "chinext") & (pl.col("date") >= pl.lit(CHINEXT_20PCT_DATE)) & (pl.col("ipo_age_days") < 5))
                | ((pl.col("board") == "chinext") & (pl.col("date") < pl.lit(CHINEXT_20PCT_DATE)) & (pl.col("ipo_age_days") == 0))
                | ((pl.col("board") == "main") & (pl.col("date") >= pl.lit(MAIN_REG_IPO_DATE)) & (pl.col("ipo_age_days") < 5))
                | ((pl.col("board") == "main") & (pl.col("date") < pl.lit(MAIN_REG_IPO_DATE)) & (pl.col("ipo_age_days") == 0))
            )
        ).fill_null(False)
        lim_r = board_price_limit_expr("symbol", "date", is_st_col="is_st")
        df = (
            raw.rename({"st_proxy": "is_st"})
            .with_columns(
                pl.col("open").cast(pl.Float64),
                pl.col("high").cast(pl.Float64),
                pl.col("low").cast(pl.Float64),
                pl.col("close").cast(pl.Float64),
                pl.col("amount").cast(pl.Float64),
                pl.col("factor").cast(pl.Float64),
                pl.col("adj_open").cast(pl.Float64),
                pl.col("adj_close").cast(pl.Float64),
                pl.col("reference_close").cast(pl.Float64),
                pl.col("ret1").cast(pl.Float64),
                pl.col("is_st").fill_null(False),
                pl.col("suspect_action").fill_null(False),
                is_uncapped.alias("is_uncapped_ipo"),
            )
            .with_columns(
                (
                    (~pl.col("is_uncapped_ipo"))
                    & pl.col("reference_close").is_finite()
                    & (pl.col("reference_close") > 0.0)
                    & (
                        (
                            pl.col("close")
                            - ((pl.col("reference_close") * (1.0 + lim_r) * 100.0 + 0.500000001).floor() / 100.0)
                        ).abs()
                        < 0.0051
                    )
                )
                .fill_null(False)
                .alias("is_limit_up")
            )
            .drop(["ipo_age_days", "ipo_pre_2020"])
        )

    # Attach strictly PIT sw_l2
    df = attach_sw_l2_pit(df)

    # Compute EXEC_v2 open limit-up flag (used to exclude unbuyable t+1 opens!)
    lim_r = board_price_limit_expr("symbol", "date", is_st_col="is_st")
    df = df.sort(["symbol", "date"]).with_columns(
        (
            (~pl.col("is_uncapped_ipo"))
            & pl.col("reference_close").is_finite()
            & (pl.col("reference_close") > 0.0)
            & (
                (
                    pl.col("open")
                    - ((pl.col("reference_close") * (1.0 + lim_r) * 100.0 + 0.500000001).floor() / 100.0)
                ).abs()
                < 0.0051
            )
        )
        .fill_null(False)
        .alias("open_at_limit_up")
    )

    # Market EW return & market-residualized return (NEVER residualize on theme!)
    df = df.with_columns(
        pl.col("ret1").filter(pl.col("ret1").is_finite() & (~pl.col("suspect_action"))).mean().over("date").alias("mkt_ew_ret")
    ).with_columns(
        (pl.col("ret1") - pl.col("mkt_ew_ret")).alias("r_mkt_res")
    )

    # Strictly causal trailing stats ending at t-1: sigma_60, med_amt_20, own_ret5, size/liq proxies
    df = (
        df.sort(["symbol", "date"])
        .with_columns(
            pl.col("r_mkt_res").rolling_std(60, min_samples=20).shift(1).over("symbol").alias("sigma60_lag1"),
            pl.col("amount").rolling_median(20, min_samples=10).shift(1).over("symbol").alias("med_amt20_lag1"),
            (pl.col("adj_close") / pl.col("adj_close").shift(5).over("symbol") - 1.0).alias("own_ret5"),
            pl.col("amount").rolling_mean(20, min_samples=10).over("symbol").alias("amt20"),
            ((pl.col("ret1").abs() / (pl.col("amount").clip(lower_bound=1.0))) * 1e8)
            .rolling_mean(20, min_samples=10)
            .over("symbol")
            .alias("amihud20"),
        )
        .with_columns(
            (
                pl.col("is_limit_up")
                | (
                    pl.col("r_mkt_res").is_finite()
                    & pl.col("sigma60_lag1").is_finite()
                    & (pl.col("sigma60_lag1") > 1e-6)
                    & pl.col("med_amt20_lag1").is_finite()
                    & (pl.col("med_amt20_lag1") > 0.0)
                    & (pl.col("r_mkt_res") > 2.0 * pl.col("sigma60_lag1"))
                    & (pl.col("amount") > 2.0 * pl.col("med_amt20_lag1"))
                )
            )
            .fill_null(False)
            .alias("infected")
        )
    )

    # Next-3-day open-to-open return: t+1 open -> t+4 open (strictly contiguous & non-suspect!)
    valid3 = (
        ((pl.col("day_id").shift(-1).over("symbol") - pl.col("day_id")) == 1)
        & ((pl.col("day_id").shift(-4).over("symbol") - pl.col("day_id")) == 4)
        & (~pl.col("suspect_action"))
        & (~pl.col("suspect_action").shift(-1).over("symbol").fill_null(True))
        & (~pl.col("suspect_action").shift(-2).over("symbol").fill_null(True))
        & (~pl.col("suspect_action").shift(-3).over("symbol").fill_null(True))
        & (~pl.col("suspect_action").shift(-4).over("symbol").fill_null(True))
        & (~pl.col("open_at_limit_up").shift(-1).over("symbol").fill_null(True))
    )
    df = (
        df.with_columns(
            pl.when(valid3)
            .then(pl.col("adj_open").shift(-4).over("symbol") / pl.col("adj_open").shift(-1).over("symbol") - 1.0)
            .otherwise(None)
            .alias("y_3d_raw"),
            # Also 1-day open-to-open (t+1 open -> t+2 open) for daily event-exit simulation!
            pl.when(
                ((pl.col("day_id").shift(-1).over("symbol") - pl.col("day_id")) == 1)
                & ((pl.col("day_id").shift(-2).over("symbol") - pl.col("day_id")) == 2)
                & (~pl.col("suspect_action").shift(-1).over("symbol").fill_null(True))
                & (~pl.col("suspect_action").shift(-2).over("symbol").fill_null(True))
                & (~pl.col("open_at_limit_up").shift(-1).over("symbol").fill_null(True))
            )
            .then(pl.col("adj_open").shift(-2).over("symbol") / pl.col("adj_open").shift(-1).over("symbol") - 1.0)
            .otherwise(None)
            .alias("y_1d_raw"),
            pl.col("open_at_limit_up").shift(-1).over("symbol").fill_null(True).alias("next_open_limit_up"),
        )
        .with_columns(
            (pl.col("y_3d_raw") - pl.col("y_3d_raw").mean().over("date")).alias("y_3d_res"),
            # Causal size tercile (amt20 rank) & liquidity/impact tercile (-amihud20 rank) per day
            (
                (
                    (pl.col("amt20").rank(method="average").over("date") - 1.0)
                    / pl.col("amt20").count().over("date").clip(lower_bound=1)
                    * 3.0
                )
                .floor()
                .clip(0, 2)
                .cast(pl.Int8)
            ).alias("size_terc"),
            (
                (
                    ((-pl.col("amihud20")).rank(method="average").over("date") - 1.0)
                    / pl.col("amihud20").count().over("date").clip(lower_bound=1)
                    * 3.0
                )
                .floor()
                .clip(0, 2)
                .cast(pl.Int8)
            ).alias("liq_terc"),
        )
    )

    # Monthly 60d correlation clusters (strictly causal <= month_start - 1)
    df = build_monthly_corr_clusters(df)
    assert_le_2024(df, f"study_c_{span}_ready", "date")
    return df


# ---------------------------------------------------------------------------
# Theme-Level R_t Builder & Incremental Regression Engine
# ---------------------------------------------------------------------------

def compute_theme_series(df: pl.DataFrame, theme_col: str) -> pl.DataFrame:
    """Aggregate theme incidence, `theme_ret3`, `R_cori`, `R_hawkes`, `delta_rt3`, `rt_rising`."""
    # Calendar grid of all trading dates in span
    cal = df.select("date").unique().sort("date")
    cal_list = cal["date"].to_list()
    d2i = {d: i for i, d in enumerate(cal_list)}
    T = len(cal_list)

    agg = (
        df.filter(pl.col(theme_col).is_not_null())
        .group_by([theme_col, "date"])
        .agg(
            pl.len().alias("n_members"),
            pl.col("infected").sum().cast(pl.Int32).alias("inf_count"),
            pl.col("ret1").filter(pl.col("ret1").is_finite() & (~pl.col("suspect_action"))).mean().alias("theme_ret1"),
        )
        .sort([theme_col, "date"])
    )

    # Build per-theme daily arrays on contiguous trading calendar to ensure exact lag arithmetic!
    out_rows: list[dict[str, Any]] = []
    for part in agg.partition_by(theme_col, maintain_order=True):
        th = part[theme_col][0]
        dts = part["date"].to_list()
        n_m = part["n_members"].to_numpy()
        inf_c = part["inf_count"].to_numpy().astype(np.float64)
        ret_1 = part["theme_ret1"].fill_null(0.0).to_numpy().astype(np.float64)

        idx = np.array([d2i[d] for d in dts], dtype=np.int32)
        i_min, i_max = int(idx[0]), int(idx[-1])
        span_len = i_max - i_min + 1
        inc_full = np.zeros(span_len, dtype=np.float64)
        ret_full = np.zeros(span_len, dtype=np.float64)
        inc_full[idx - i_min] = inf_c
        ret_full[idx - i_min] = ret_1

        r_cori, r_hawkes, sum_i7 = compute_cori_and_hawkes_rt(inc_full)
        # Theme trailing 3-day compound return ending at t
        ret3_full = np.zeros(span_len, dtype=np.float64)
        for k in range(span_len):
            lo = max(0, k - 2)
            ret3_full[k] = float(np.prod(1.0 + ret_full[lo : k + 1]) - 1.0)
        drt3 = np.zeros(span_len, dtype=np.float64)
        if span_len > 3:
            drt3[3:] = r_cori[3:] - r_cori[:-3]
        rt_rising = np.zeros(span_len, dtype=np.int8)
        if span_len > 1:
            rt_rising[1:] = ((r_cori[1:] > 1.0) & (r_cori[1:] > r_cori[:-1])).astype(np.int8)

        rel = idx - i_min
        out_rows.append(
            pl.DataFrame(
                {
                    theme_col: [th] * len(dts),
                    "date": dts,
                    "n_members": n_m.astype(np.int32),
                    "inf_count": inf_c.astype(np.float64),
                    "inf_share": (inf_c / np.maximum(n_m, 1)).astype(np.float64),
                    "theme_ret3": ret3_full[rel],
                    "r_cori": r_cori[rel],
                    "r_hawkes": r_hawkes[rel],
                    "sum_i7": sum_i7[rel],
                    "delta_rt3": drt3[rel],
                    "rt_rising": rt_rising[rel].astype(np.float64),
                }
            )
        )
    return pl.concat(out_rows, how="vertical")


def prepare_uninfected_regression_df(
    df: pl.DataFrame,
    theme_df: pl.DataFrame,
    theme_col: str,
) -> pd.DataFrame:
    """Join uninfected members with theme `R_t` & controls (`n_members >= 8`, non-blocked `t+1 open`)."""
    joined = (
        df.filter((~pl.col("infected")) & pl.col(theme_col).is_not_null() & pl.col("y_3d_res").is_finite())
        .join(theme_df, on=[theme_col, "date"], how="inner")
        .filter(pl.col("n_members") >= MIN_THEME_MEMBERS)
        .select(
            "symbol",
            "date",
            pl.col(theme_col).alias("theme_id"),
            "y_3d_res",
            "y_3d_raw",
            "y_1d_raw",
            "r_cori",
            "r_hawkes",
            "delta_rt3",
            "rt_rising",
            "sum_i7",
            "theme_ret3",
            "inf_count",
            "inf_share",
            "own_ret5",
            (pl.col("size_terc") == 1).cast(pl.Float64).alias("sz_t1"),
            (pl.col("size_terc") == 2).cast(pl.Float64).alias("sz_t2"),
            (pl.col("liq_terc") == 1).cast(pl.Float64).alias("lq_t1"),
            (pl.col("liq_terc") == 2).cast(pl.Float64).alias("lq_t2"),
            "is_bse",
        )
    )
    pdf = joined.to_pandas()
    pdf["date"] = pd.to_datetime(pdf["date"])
    pdf["year"] = pdf["date"].dt.year
    return pdf


def run_event_pnl(reg_df: pd.DataFrame, *, rt_cost: float = EVENT_RT_COST) -> dict[str, Any]:
    """Event P&L on uninfected members when `R_t > 1 & R_t > R_{t-1} & sum_i7 >= 2` (`0.2%` RT cost).

    Evaluates 3-day overlapping equal-weight sleeves (each cohort enters at `t+1 open`, exits `t+4 open`,
    paying `rt_cost = 0.2%` round-trip) vs equal-weight market of all uninfected stocks.
    """
    # Daily cross-sectional means on eligible uninfected stocks
    all_by_d = reg_df.groupby("date", sort=True)["y_3d_raw"].mean()
    evt_mask = (reg_df["rt_rising"] > 0.5) & (reg_df["sum_i7"] >= 2.0)
    evt_sub = reg_df[evt_mask]
    evt_by_d = evt_sub.groupby("date", sort=True).agg(
        n_evt=("y_3d_raw", "size"),
        n_themes=("theme_id", "nunique"),
        gross_3d=("y_3d_raw", "mean"),
        res_3d=("y_3d_res", "mean"),
    )

    # Align to full calendar of dates; when no event fires on day t, cohort holds cash (0 return)
    dates = all_by_d.index
    n_days = len(dates)
    net_3d = np.zeros(n_days, dtype=np.float64)
    gross_3d = np.zeros(n_days, dtype=np.float64)
    mkt_3d = all_by_d.to_numpy(dtype=np.float64)
    active = np.zeros(n_days, dtype=bool)
    n_evt_arr = np.zeros(n_days, dtype=np.int32)

    for idx, d in enumerate(dates):
        if d in evt_by_d.index:
            g = float(evt_by_d.loc[d, "gross_3d"])
            gross_3d[idx] = g
            net_3d[idx] = g - rt_cost
            active[idx] = True
            n_evt_arr[idx] = int(evt_by_d.loc[d, "n_evt"])

    # Convert 3-day cohort return into daily 3-sleeve overlapping return proxy (`ret_3d / 3` across 3 sleeves)
    # Plus exact per-event 3-day statistics (HAC lag=6 for 3-day overlap!)
    daily_net = net_3d / 3.0
    daily_gross = gross_3d / 3.0
    daily_mkt = mkt_3d / 3.0
    daily_ex = daily_net - np.where(active, daily_mkt, 0.0)

    ev_res_arr = evt_by_d["res_3d"].to_numpy(dtype=np.float64) - rt_cost
    nw_ev = newey_west_mean(ev_res_arr, lag=6)
    gs_net = geometric_summary(daily_net)
    gs_gross = geometric_summary(daily_gross)
    gs_mkt = geometric_summary(daily_mkt)
    return {
        "n_calendar_days": int(n_days),
        "n_active_event_days": int(active.sum()),
        "active_day_share": float(active.mean()),
        "avg_uninfected_names_on_active_day": float(n_evt_arr[active].mean()) if active.any() else 0.0,
        "mean_3d_res_net_bp": float(nw_ev["mean"] * 1e4),
        "mean_3d_res_net_hac6_t": float(nw_ev["t"]),
        "gross_sleeve": gs_gross,
        "net_020_sleeve": gs_net,
        "mkt_ew_sleeve": gs_mkt,
        "ann_excess_vs_mkt_when_active": float(np.mean(daily_ex) * TRADING_DAYS_PER_YEAR_CN),
    }


def run_exec_v2_replication_2022_2024(rep_sw: pd.DataFrame) -> dict[str, Any]:
    """Run `EXEC_v2` (+ mandatory `VWAP5` & `NearLimit50` lenses) Module B ledgers & `L1` orthogonality on `2022–2024`."""
    mkt_cols = [
        "symbol", "date", "day_id", "open", "high", "low", "close", "amount",
        "prev_close", "factor", "vol20", "size_proxy", "size_group", "suspect_action",
        "is_bse", "st_proxy", "ipo_age_days", "ipo_pre_2020",
    ]
    panel_w = trim_panel_to_work_window(
        load_truncated_panel(use_cache=True, columns=mkt_cols),
        dt.date(2021, 11, 1),
    )
    prepared = prepare_market(panel_w)
    dates, sid, _ = prepared
    sg_full = build_causal_sg_map(panel_w, sid, ex_bse=False)
    sg_ex = build_causal_sg_map(panel_w, sid, ex_bse=True)
    auc_df = pl.read_parquet(AUCTION_CACHE_PATH, columns=["symbol", "date", "m5_vwap"])
    aux = build_exec_v2_aux_arrays(panel_w, dates, sid, auc_df=auc_df)
    del panel_w, auc_df
    gc.collect()

    r22 = pl.from_pandas(
        rep_sw[(rep_sw["date"] >= pd.Timestamp(TEST_START)) & (rep_sw["date"] <= pd.Timestamp(TEST_END))][
            ["date", "symbol", "r_cori", "y_3d_res"]
        ]
    ).with_columns(pl.col("date").cast(pl.Date), pl.col("r_cori").cast(pl.Float64))
    assert_le_2024(r22, "study_c_r22", "date")

    l1_pred = (
        pl.read_parquet(PREDS_DIR / "L1_expanding_M.parquet")
        .filter((pl.col("date") >= pl.lit(TEST_START)) & (pl.col("date") <= pl.lit(TEST_END)))
        .select("date", "symbol", pl.col("prediction").cast(pl.Float64).alias("l1_pred"))
    )

    # Orthogonality of R_t vs L1_expanding_M on 2022-2024 uninfected members (y_3d_res)
    orth_j = r22.join(l1_pred, on=["date", "symbol"], how="inner").filter(
        pl.col("r_cori").is_finite() & pl.col("l1_pred").is_finite() & pl.col("y_3d_res").is_finite()
    )
    raw_ic = daily_ic(orth_j["date"].to_list(), orth_j["r_cori"].to_numpy(), orth_j["y_3d_res"].to_numpy())["ic"].to_numpy()
    l1_ic = daily_ic(orth_j["date"].to_list(), orth_j["l1_pred"].to_numpy(), orth_j["y_3d_res"].to_numpy())["ic"].to_numpy()
    orth_pd = orth_j.to_pandas()
    o_ics, corrs = [], []
    for _, g in orth_pd.groupby("date", sort=True):
        if len(g) < 30:
            continue
        rc = g["r_cori"].rank().to_numpy(dtype=np.float64)
        rl = g["l1_pred"].rank().to_numpy(dtype=np.float64)
        ry = g["y_3d_res"].rank().to_numpy(dtype=np.float64)
        rc = rc - rc.mean()
        rl = rl - rl.mean()
        corrs.append(float(np.corrcoef(rc, rl)[0, 1]))
        b = float(np.dot(rc, rl) / max(np.dot(rl, rl), 1e-12))
        resid_c = rc - b * rl
        if np.std(resid_c) > 1e-12 and np.std(ry) > 1e-12:
            o_ics.append(float(np.corrcoef(resid_c, ry)[0, 1]))
    nw_raw = newey_west_mean(raw_ic, lag=6)
    nw_l1 = newey_west_mean(l1_ic, lag=6)
    nw_orth = newey_west_mean(np.asarray(o_ics, dtype=np.float64), lag=6)

    # Standalone EXEC_v2 Module B book ranked by R_t (uninfected members, M=100, h=3 & h=5)
    sig_pdf = r22.select("date", "symbol", pl.col("r_cori").alias("prediction"))
    sig_f = precompute_signals_map(sig_pdf, sid)
    sig_e = precompute_signals_map(sig_pdf.filter(~is_bse_expr("symbol")), sid)

    led_out: dict[str, Any] = {}
    for s_name, pol in [
        ("C_Rt_H3_M100", LoserExitPolicy(m=100, h=3, exit_mode="percentile", exit_q=0.50, capital=1e6)),
        ("C_Rt_H5_M100", LoserExitPolicy(m=100, h=5, exit_mode="percentile", exit_q=0.30, capital=1e6)),
    ]:
        for m_name, cfg in [
            ("EXEC_v2", EXEC_V2_DEFAULT),
            ("EXEC_v2_VWAP5", EXEC_V2_VWAP5),
            ("EXEC_v2_NearLimit50", EXEC_V2_NEARLIMIT50),
        ]:
            df_f, st_f = run_exec_v2_ledger(prepared, sig_f, sg_full, pol, cfg=cfg, aux=aux)
            df_e, st_e = run_exec_v2_ledger(prepared, sig_e, sg_ex, pol, cfg=cfg, aux=aux)
            df_f = df_f[(df_f["date"] >= pd.Timestamp(TEST_START)) & (df_f["date"] <= pd.Timestamp(TEST_END))].reset_index(drop=True)
            df_e = df_e[(df_e["date"] >= pd.Timestamp(TEST_START)) & (df_e["date"] <= pd.Timestamp(TEST_END))].reset_index(drop=True)
            lenses = {r["lens"]: r for r in summarize_three_lens_returns(df_f, df_e, variant=f"{s_name}_{m_name}")}
            led_out[f"{s_name}__{m_name}"] = {
                "lenses": lenses,
                "ann_turnover": float(st_f["annual_turnover"]),
                "stale_positions": int(st_f["stale_positions"]),
            }

    return {
        "orthogonality_vs_l1_3d": {
            "raw_rt_ic": float(nw_raw["mean"]),
            "raw_rt_t": float(nw_raw["t"]),
            "l1_ic": float(nw_l1["mean"]),
            "l1_t": float(nw_l1["t"]),
            "orth_rt_given_l1_ic": float(nw_orth["mean"]),
            "orth_rt_given_l1_t": float(nw_orth["t"]),
            "mean_rank_corr_rt_l1": float(np.mean(corrs)) if corrs else float("nan"),
        },
        "exec_v2_ledgers_2022_2024": led_out,
    }


# ---------------------------------------------------------------------------
# Report Writer (`REPORT_C.md`)
# ---------------------------------------------------------------------------

def _pct(x: float | None, digits: int = 2, signed: bool = False) -> str:
    if x is None or not np.isfinite(x):
        return "NA"
    return f"{x * 100.0:{'+' if signed else ''}.{digits}f}%"


def _num(x: float | None, digits: int = 2, signed: bool = False) -> str:
    if x is None or not np.isfinite(x):
        return "NA"
    return f"{x:{'+' if signed else ''}.{digits}f}"


def write_report_c(summary: dict[str, Any]) -> None:
    lines: list[str] = []
    v = summary["verdict"]
    lines.append("# L7 IND1 Part C (`I049` / `E052`) — Theme Contagion Epidemic Model (`2011–2019` Discovery, `2020–2024` Replication)")
    lines.append("")
    lines.append(f"> **Protocol (verbatim):** {PROTOCOL_SENTENCE}")
    lines.append("")
    lines.append(f"- **Verdict:** **`{v['status']}`** — {v['reason']}")
    lines.append(f"- **Extension budget:** None (per `L7_IND1_SYNTHESIS_v0.2.md` §C: *\"There is no extension budget if it fails.\"*).")
    lines.append(f"- **Pre-registration:** [`PREREG_C.md`](file:///D:/quant/research_reframe/l7/ind1/PREREG_C.md) (frozen before run; primary 1 of `m = 4` IND1 Holm primaries; Romano–Wolf stepdown across all 7 declared specs).")
    lines.append(f"- **Hard date cap:** `<= 2024-12-31` verified on all loads (`assert_le_2024`). `D:\\quant\\qmt` untouched.")
    lines.append(f"- **Execution baseline:** Canonical **`EXEC_v2`** ([`common/exec_v2.py`](file:///D:/quant/research_reframe/common/exec_v2.py)) + mandatory `VWAP5` (`09:31–09:35`) and `NearLimit50` lenses.")
    lines.append(f"- **Samples:** Discovery `2011–2019` (`{summary['sample']['disc_n']:,}` uninfected stock-days, `{summary['sample']['disc_days']:,}` days, `{summary['sample']['disc_themes']}` PIT `sw_l2` themes); Replication `2020–2024` (`{summary['sample']['rep_n']:,}` uninfected stock-days, `{summary['sample']['rep_days']:,}` days, `{summary['sample']['rep_themes']}` PIT `sw_l2` themes).")
    lines.append(f"- **Compute / Resources:** CPU-only (`POLARS_MAX_THREADS=10`), elapsed `{summary['meta']['elapsed_sec']:.1f}s`, peak RSS `{summary['meta']['peak_rss_gib']:.2f} GiB`.")
    lines.append("")

    # 1. Open with Economic Returns Tables (Event P&L + EXEC_v2 Module B)
    lines.append("## 1. Economic Translation: Event P&L (`0.2%` RT Cost) & `EXEC_v2` Replication Sleeves")
    lines.append("")
    lines.append("### 1.1 Event P&L (`R_t > 1` & Rising, Uninfected Members, 3-Day Hold, `0.2%` Round-Trip Cost)")
    lines.append("")
    lines.append("| Span | Active Days (%) | Avg Names/Day | Mean 3d Res Net (bp, HAC6 t) | Net 0.2% LogG / MDD / Cal | Gross LogG | Market EW LogG |")
    lines.append("|---|---:|---:|---:|---|---:|---:|")
    for lbl, ev in [
        ("Discovery (`2011–2019`)", summary["event_pnl"]["discovery_2011_2019"]),
        ("Sub-period (`2011–2015`)", summary["event_pnl"]["disc_2011_2015"]),
        ("Sub-period (`2016–2019`)", summary["event_pnl"]["disc_2016_2019"]),
        ("Replication (`2020–2024`)", summary["event_pnl"]["replication_2020_2024"]),
    ]:
        gn = ev["net_020_sleeve"]
        gg = ev["gross_sleeve"]
        gm = ev["mkt_ew_sleeve"]
        lines.append(
            f"| {lbl} | {ev['n_active_event_days']:,} ({ev['active_day_share']*100:.1f}%) | {ev['avg_uninfected_names_on_active_day']:.0f} "
            f"| {ev['mean_3d_res_net_bp']:+.1f} bp ({ev['mean_3d_res_net_hac6_t']:+.2f}) "
            f"| {_pct(gn['log_growth'], signed=True)} / {_pct(gn['mdd'])} / {_num(gn['calmar'], signed=True)} "
            f"| {_pct(gg['log_growth'], signed=True)} | {_pct(gm['log_growth'], signed=True)} |"
        )
    lines.append("")

    lines.append("### 1.2 Standalone `EXEC_v2` (+ Mandatory `VWAP5` & `NearLimit50` Lenses) Module B Books (`2022–2024`, `M=100`, 1M RMB)")
    lines.append("")
    lines.append("| Sleeve | Exec Spec / Lens | Full LogG / MDD / Cal | ex-BSE LogG / MDD / Cal | ex-ep LogG / MDD / Cal | 2022 | 2023 | 2024 | Ann.TO |")
    lines.append("|---|---|---|---|---|---:|---:|---:|---:|")
    led = summary["exec_v2_2022_2024"]["exec_v2_ledgers_2022_2024"]
    for s_name in ("C_Rt_H3_M100", "C_Rt_H5_M100"):
        for m_name in ("EXEC_v2", "EXEC_v2_VWAP5", "EXEC_v2_NearLimit50"):
            rec = led[f"{s_name}__{m_name}"]
            lf, le, lx = rec["lenses"]["Full"], rec["lenses"]["ex-BSE"], rec["lenses"]["ex-2024-09..11"]
            lines.append(
                f"| `{s_name}` | `{m_name}` "
                f"| {_pct(lf['log_growth'], signed=True)} / {_pct(lf['max_drawdown'])} / {_num(lf['calmar'], signed=True)} "
                f"| {_pct(le['log_growth'], signed=True)} / {_pct(le['max_drawdown'])} / {_num(le['calmar'], signed=True)} "
                f"| {_pct(lx['log_growth'], signed=True)} / {_pct(lx['max_drawdown'])} / {_num(lx['calmar'], signed=True)} "
                f"| {_pct(rec['lenses']['2022']['log_growth'], signed=True)} "
                f"| {_pct(rec['lenses']['2023']['log_growth'], signed=True)} "
                f"| {_pct(rec['lenses']['2024']['log_growth'], signed=True)} "
                f"| {rec['ann_turnover']:.1f}x |"
            )
    lines.append("")
    lines.append("**Standing Benchmarks (`2022–2024`, 726d, from E048 `REPORT.md §8`):** `CSI300` `-7.58%` (`ex-ep -14.21%`), `CSI500` `-8.37%` (`ex-ep -17.51%`), `CSI1000` `-9.87%` (`ex-ep -21.25%`), `EW_Universe_Net` `-0.39%` (`ex-ep -12.37%`), `EW_MicroCap_Q1_Net` `+14.97%` (`ex-ep +1.26%`).")
    lines.append("")

    # 2. Primary Incremental Regression & Pass-Rule Audit
    lines.append("## 2. Primary Incremental Test & Pass-Rule Audit (`C_Primary`: Cori `R_t` on `sw_l2`, Two-Way Clustered Day × Theme)")
    lines.append("")
    pr = summary["primary"]
    lines.append("| Span / Check | `β_C` (`R_t` Incremental) | Two-Way SE | Two-Way `t` | Day SE / Theme SE | `p` (2-sided) | `N` (Days / Themes) | Control: `theme_ret3` | Control: `inf_share` | Pass Rule |")
    lines.append("|---|---:|---:|---:|---|---:|---|---:|---:|---|")
    for lbl, r, crit in [
        ("**Discovery (`2011–2019` Primary)**", pr["disc_full"], "Requires `|t| > 3.0`"),
        ("Discovery Sub-period: `2011–2015`", pr["disc_2011_2015"], "Same sign as discovery"),
        ("Discovery Sub-period: `2016–2019`", pr["disc_2016_2019"], "Same sign as discovery"),
        ("**Replication (`2020–2024` Full)**", pr["rep_full"], "Same sign, `|t| > 2.0`"),
        ("Replication Lens: `ex-BSE`", pr["rep_ex_bse"], "Same sign, `|t| > 2.0`"),
        ("Replication Lens: `ex-2024-09..11`", pr["rep_ex_ep"], "Same sign, `|t| > 2.0`"),
        ("Null Control: within-day shuffled `R_t` (`2011–2019`)", summary["diagnostics"]["null_shuffled_disc"], "Must be null (`|t| < 2.0`)"),
    ]:
        lines.append(
            f"| {lbl} | {r['beta']:+.5f} | {r['se']:.5f} | **{r['t']:+.2f}** "
            f"| {r['se_day']:.5f} / {r['se_firm']:.5f} | {r['p']:.4g} "
            f"| {r['n']:,} ({r['n_days']} / {r['n_firms']}) "
            f"| {r['all_betas'].get('theme_ret3', float('nan')):+.4f} | {r['all_betas'].get('inf_share', float('nan')):+.4f} | {crit} |"
        )
    lines.append("")

    # 3. Romano-Wolf 7-Spec Family (Discovery 2011-2019 & Replication 2020-2024)
    lines.append("## 3. Full Romano–Wolf Stepdown Family (Total Declared Specs = `7`)")
    lines.append("")
    lines.append("| # | Spec | Description | Disc `2011–2019` `β` (`t`) | **Disc RW `p`** | Rep `2020–2024` `β` (`t`) | **Rep RW `p`** |")
    lines.append("|---:|---|---|---:|---:|---:|---:|")
    spec_desc = [
        ("C_Primary", "`sw_l2` PIT themes, Cori `R_t`, all uninfected (`n >= 8`)"),
        ("C_ActiveEpidemic", "`sw_l2` PIT themes, Cori `R_t`, active epidemic (`sum_I_7d >= 2`)"),
        ("C_DeltaRt", "`sw_l2` PIT themes, rising `ΔR_t = R_t − R_{t-3}`"),
        ("C_RtRisingFlag", "`sw_l2` PIT themes, indicator `I(R_t > 1 & R_t > R_{t-1})`"),
        ("C_Hawkes", "`sw_l2` PIT themes, Hawkes self-exciting ratio `R_hawkes`"),
        ("C_CorrCluster_Cori", "Monthly 60d corr clusters (`>= 8`), Cori `R_t`"),
        ("C_CorrCluster_Hawkes", "Monthly 60d corr clusters (`>= 8`), Hawkes `R_hawkes`"),
    ]
    for i, (sk, desc) in enumerate(spec_desc, 1):
        rd = summary["family_disc"][sk]
        rr = summary["family_rep"][sk]
        rwd = summary["rw_disc_p"][sk]
        rwr = summary["rw_rep_p"][sk]
        lines.append(
            f"| {i} | `{sk}` | {desc} "
            f"| {rd['beta']:+.5f} ({rd['t']:+.2f}) | **{rwd:.4f}** "
            f"| {rr['beta']:+.5f} ({rr['t']:+.2f}) | **{rwr:.4f}** |"
        )
    lines.append("")

    # 4. Orthogonality vs L1_expanding_M (2022-2024)
    o = summary["exec_v2_2022_2024"]["orthogonality_vs_l1_3d"]
    lines.append("## 4. Orthogonality vs `L1_expanding_M` (`2022–2024` Uninfected Members, 3-Day Target)")
    lines.append("")
    lines.append("| Target (`2022–2024`) | Raw `R_t` RankIC (`t`) | `L1` RankIC (`t`) | **Orthogonal `R_t ⊥ L1` RankIC (`t`)** | Mean `corr(R_t, L1)` |")
    lines.append("|---|---:|---:|---:|---:|")
    lines.append(
        f"| `y_3d_res` (`t+1 open -> t+4 open`) | {o['raw_rt_ic']:+.4f} ({o['raw_rt_t']:+.2f}) | {o['l1_ic']:+.4f} ({o['l1_t']:+.2f}) "
        f"| **{o['orth_rt_given_l1_ic']:+.4f} ({o['orth_rt_given_l1_t']:+.2f})** | {o['mean_rank_corr_rt_l1']:+.3f} |"
    )
    lines.append("")
    lines.append("---")
    lines.append(f"*Generated by [`study_c.py`](file:///D:/quant/research_reframe/l7/ind1/study_c.py); machine-readable summary at [`study_c_summary.json`](file:///D:/quant/research_reframe/l7/ind1/results/study_c_summary.json).*")

    REPORT_C_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _run_family_for_span(
    sw_reg: pd.DataFrame,
    cc_reg: pd.DataFrame,
    seed: int,
) -> tuple[dict[str, Any], dict[str, float]]:
    controls = ["theme_ret3", "inf_count", "inf_share", "own_ret5", "sz_t1", "sz_t2", "lq_t1", "lq_t2"]
    specs = {
        "C_Primary": twoway_fe_ols(sw_reg, "y_3d_res", ["r_cori", *controls], fe_cols=("date",), day_col="date", firm_col="theme_id", return_day_scores=True),
        "C_ActiveEpidemic": twoway_fe_ols(sw_reg[sw_reg["sum_i7"] >= 2.0], "y_3d_res", ["r_cori", *controls], fe_cols=("date",), day_col="date", firm_col="theme_id", return_day_scores=True),
        "C_DeltaRt": twoway_fe_ols(sw_reg, "y_3d_res", ["delta_rt3", *controls], fe_cols=("date",), day_col="date", firm_col="theme_id", return_day_scores=True),
        "C_RtRisingFlag": twoway_fe_ols(sw_reg, "y_3d_res", ["rt_rising", *controls], fe_cols=("date",), day_col="date", firm_col="theme_id", return_day_scores=True),
        "C_Hawkes": twoway_fe_ols(sw_reg, "y_3d_res", ["r_hawkes", *controls], fe_cols=("date",), day_col="date", firm_col="theme_id", return_day_scores=True),
        "C_CorrCluster_Cori": twoway_fe_ols(cc_reg, "y_3d_res", ["r_cori", *controls], fe_cols=("date",), day_col="date", firm_col="theme_id", return_day_scores=True),
        "C_CorrCluster_Hawkes": twoway_fe_ols(cc_reg, "y_3d_res", ["r_hawkes", *controls], fe_cols=("date",), day_col="date", firm_col="theme_id", return_day_scores=True),
    }
    names = list(specs.keys())
    rw = romano_wolf_stepdown_from_day_infl(
        names,
        {k: v["t"] for k, v in specs.items()},
        {k: (v["day_index"], v["day_infl"]) for k, v in specs.items()},
        n_boot=1000,
        seed=seed,
    )
    return specs, rw


def main() -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    controls = ["theme_ret3", "inf_count", "inf_share", "own_ret5", "sz_t1", "sz_t2", "lq_t1", "lq_t2"]

    # 1. Discovery Span (2011-2019)
    print("[IND1-C] Loading & building Discovery 2011-2019 panel + PIT sw_l2 + monthly 60d corr clusters...", flush=True)
    df_disc = load_span_panel("discovery_2011_2019")
    th_disc_sw = compute_theme_series(df_disc, "sw_l2")
    th_disc_cc = compute_theme_series(df_disc, "corr_cluster")
    disc_sw = prepare_uninfected_regression_df(df_disc, th_disc_sw, "sw_l2")
    disc_cc = prepare_uninfected_regression_df(df_disc, th_disc_cc, "corr_cluster")
    del df_disc, th_disc_sw, th_disc_cc
    gc.collect()
    print(f"  Discovery sw_l2 uninfected: {len(disc_sw):,} rows, corr_cluster: {len(disc_cc):,} rows", flush=True)

    print("[IND1-C] Running Discovery 2011-2019 two-way (Day x Theme) FE regressions + Romano-Wolf...", flush=True)
    fam_disc, rw_disc = _run_family_for_span(disc_sw, disc_cc, seed=SEED_C)
    p_disc_full = fam_disc["C_Primary"]
    p_disc_1115 = twoway_fe_ols(disc_sw[disc_sw["year"] <= 2015], "y_3d_res", ["r_cori", *controls], fe_cols=("date",), day_col="date", firm_col="theme_id")
    p_disc_1619 = twoway_fe_ols(disc_sw[disc_sw["year"] >= 2016], "y_3d_res", ["r_cori", *controls], fe_cols=("date",), day_col="date", firm_col="theme_id")

    # Within-day theme-level shuffled null control on discovery
    rng_s = np.random.default_rng(SEED_C + 7)
    th_day = disc_sw[["date", "theme_id", "r_cori"]].drop_duplicates().copy()
    th_day["r_cori_shuf"] = th_day.groupby("date", sort=False)["r_cori"].transform(lambda s: rng_s.permutation(s.to_numpy()))
    disc_shuf = disc_sw.merge(th_day[["date", "theme_id", "r_cori_shuf"]], on=["date", "theme_id"], how="left")
    null_shuf_disc = twoway_fe_ols(disc_shuf, "y_3d_res", ["r_cori_shuf", *controls], fe_cols=("date",), day_col="date", firm_col="theme_id")
    del disc_shuf, th_day

    ev_disc_all = run_event_pnl(disc_sw)
    ev_disc_1115 = run_event_pnl(disc_sw[disc_sw["year"] <= 2015])
    ev_disc_1619 = run_event_pnl(disc_sw[disc_sw["year"] >= 2016])
    sample_disc = {
        "disc_n": int(len(disc_sw)),
        "disc_days": int(disc_sw["date"].nunique()),
        "disc_themes": int(disc_sw["theme_id"].nunique()),
    }
    del disc_sw, disc_cc
    gc.collect()

    # 2. Replication Span (2020-2024, strictly <= 2024-12-31)
    print("[IND1-C] Loading & building Replication 2020-2024 panel + PIT sw_l2 + monthly 60d corr clusters...", flush=True)
    df_rep = load_span_panel("replication_2020_2024")
    th_rep_sw = compute_theme_series(df_rep, "sw_l2")
    th_rep_cc = compute_theme_series(df_rep, "corr_cluster")
    rep_sw = prepare_uninfected_regression_df(df_rep, th_rep_sw, "sw_l2")
    rep_cc = prepare_uninfected_regression_df(df_rep, th_rep_cc, "corr_cluster")
    del df_rep, th_rep_sw, th_rep_cc
    gc.collect()
    print(f"  Replication sw_l2 uninfected: {len(rep_sw):,} rows, corr_cluster: {len(rep_cc):,} rows", flush=True)

    print("[IND1-C] Running Replication 2020-2024 two-way (Day x Theme) FE regressions + Romano-Wolf...", flush=True)
    fam_rep, rw_rep = _run_family_for_span(rep_sw, rep_cc, seed=SEED_C + 100)
    p_rep_full = fam_rep["C_Primary"]
    p_rep_exbse = twoway_fe_ols(rep_sw[~rep_sw["is_bse"]], "y_3d_res", ["r_cori", *controls], fe_cols=("date",), day_col="date", firm_col="theme_id")
    p_rep_exep = twoway_fe_ols(
        rep_sw[~((rep_sw["date"] >= pd.Timestamp(EX_EPISODE_START)) & (rep_sw["date"] <= pd.Timestamp(EX_EPISODE_END)))],
        "y_3d_res",
        ["r_cori", *controls],
        fe_cols=("date",),
        day_col="date",
        firm_col="theme_id",
    )
    ev_rep_all = run_event_pnl(rep_sw)
    sample_rep = {
        "rep_n": int(len(rep_sw)),
        "rep_days": int(rep_sw["date"].nunique()),
        "rep_themes": int(rep_sw["theme_id"].nunique()),
    }
    del rep_cc
    gc.collect()

    # 3. EXEC_v2 replication sleeves + L1 orthogonality (2022-2024)
    print("[IND1-C] Running EXEC_v2 (+ VWAP5 & NearLimit50) Module B books & L1 orthogonality (2022-2024)...", flush=True)
    rep_sw_slim = rep_sw[["date", "symbol", "r_cori", "y_3d_res"]].copy()
    del rep_sw
    gc.collect()
    exec_v2_res = run_exec_v2_replication_2022_2024(rep_sw_slim)
    del rep_sw_slim
    gc.collect()

    # 4. Evaluate Exact Pass Rule
    disc_sign = 1 if p_disc_full["beta"] >= 0 else -1
    c_disc_t3 = abs(p_disc_full["t"]) > 3.0
    c_sub_both = (p_disc_1115["beta"] * disc_sign > 0) and (p_disc_1619["beta"] * disc_sign > 0)
    c_rep_t2 = (p_rep_full["beta"] * disc_sign > 0) and (abs(p_rep_full["t"]) > 2.0)
    c_rep_exbse = (p_rep_exbse["beta"] * disc_sign > 0) and (abs(p_rep_exbse["t"]) > 2.0)
    c_rep_exep = (p_rep_exep["beta"] * disc_sign > 0) and (abs(p_rep_exep["t"]) > 2.0)
    passed = bool(c_disc_t3 and c_sub_both and c_rep_t2 and c_rep_exbse and c_rep_exep)

    verdict = {
        "status": "PASS_CANDIDATE" if passed else "FAIL_CLOSED",
        "disc_t_gt_3": c_disc_t3,
        "sub_periods_same_sign": c_sub_both,
        "rep_same_sign_t_gt_2": c_rep_t2,
        "rep_ex_bse_ok": c_rep_exbse,
        "rep_ex_ep_ok": c_rep_exep,
        "reason": (
            f"Discovery 2011–2019 β={p_disc_full['beta']:+.5f}, two-way t={p_disc_full['t']:+.2f} ({'PASS' if c_disc_t3 else 'FAIL'} >3); "
            f"2011–15 t={p_disc_1115['t']:+.2f} & 2016–19 t={p_disc_1619['t']:+.2f} ({'PASS' if c_sub_both else 'FAIL'} same sign); "
            f"Replication 2020–24 β={p_rep_full['beta']:+.5f}, t={p_rep_full['t']:+.2f} ({'PASS' if c_rep_t2 else 'FAIL'}), "
            f"ex-BSE t={p_rep_exbse['t']:+.2f} ({'PASS' if c_rep_exbse else 'FAIL'}), "
            f"ex-ep t={p_rep_exep['t']:+.2f} ({'PASS' if c_rep_exep else 'FAIL'})."
        ),
    }

    def _strip(d: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in d.items() if k not in ("day_index", "day_infl")}

    summary = {
        "meta": {
            "timestamp": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "max_date_read": IND1_MAX_DATE_STR,
            "elapsed_sec": float(time.perf_counter() - t0),
            "peak_rss_gib": float(tree_rss_gib()),
        },
        "sample": {**sample_disc, **sample_rep},
        "verdict": verdict,
        "primary": {
            "disc_full": _strip(p_disc_full),
            "disc_2011_2015": _strip(p_disc_1115),
            "disc_2016_2019": _strip(p_disc_1619),
            "rep_full": _strip(p_rep_full),
            "rep_ex_bse": _strip(p_rep_exbse),
            "rep_ex_ep": _strip(p_rep_exep),
        },
        "family_disc": {k: _strip(v) for k, v in fam_disc.items()},
        "rw_disc_p": rw_disc,
        "family_rep": {k: _strip(v) for k, v in fam_rep.items()},
        "rw_rep_p": rw_rep,
        "diagnostics": {"null_shuffled_disc": _strip(null_shuf_disc)},
        "event_pnl": {
            "discovery_2011_2019": ev_disc_all,
            "disc_2011_2015": ev_disc_1115,
            "disc_2016_2019": ev_disc_1619,
            "replication_2020_2024": ev_rep_all,
        },
        "exec_v2_2022_2024": exec_v2_res,
    }

    STUDY_C_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    write_report_c(summary)
    print(f"[IND1-C] DONE in {time.perf_counter()-t0:.1f}s -> {REPORT_C_MD}", flush=True)
    print(f"[IND1-C] Verdict: {verdict['status']} | {verdict['reason']}", flush=True)


if __name__ == "__main__":
    main()
