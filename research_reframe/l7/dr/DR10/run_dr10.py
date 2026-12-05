"""DR10: Hot-Leader Census (人气高位票 Sector Lead-Lag Test).

Strictly follows `D:\\quant\\research_reframe\\l7\\dr\\DR10\\PREREG.md`.
- Reuses DR8 5-min bar cleaning (`aggregate_1m_to_5m_returns`), auction/lunch/B-share exclusions,
  strictly <= 2024-12-31 on every load, zero interpolation.
- Discovery: 2020-2021; Replication: 2022-2024 (2022-2024 is spent -> descriptive / candidate-only).
- Leader definitions per PIT sw_l1 per day (strictly <= t-1 close):
  (a) HOT-3: top 3 by composite rank of 20d return + amount surge (5d / 60d mean amount)
  (b) LIMIT-3: top 3 by consecutive limit-up streak (causal `decision_v2.at_limit`), tie-broken by amount
  (c) LIQ: top 10% (min 3) by 20d amount (`size_proxy`)
  (d) EW: whole-group EW
  (e) Placebo: 3 random sector members matched on liquidity (`size_proxy`)
  + Market-wide Space Board (空间板): single stock with longest limit-up streak (same-sector & market-wide)
- Frozen Primary: HOT-3 vs LIQ, paired over days, on Replication (2022-2024).
- Required splits: leader-down vs leader-up, follower liquidity quintiles Q1..Q5, first 30m vs rest of day.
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

from research_reframe.common.config import (
    EX_EPISODE_END,
    EX_EPISODE_START,
    EXPERIMENTS_CSV_PATH,
    IDEAS_CSV_PATH,
    MAX_ALLOWED_DATE,
    MAX_TREE_RSS_GIB,
    MIN_FREE_RAM_GIB,
    REFRAME_ROOT,
    assert_max_date_le_2024,
    filter_minute_files_le_2024,
    sha256_file,
)
from research_reframe.common.data import is_b_share_expr, load_truncated_panel
from research_reframe.common.logging import (
    append_experiment_csv,
    append_idea_csv,
    log_attempt,
)
from research_reframe.common.report import (
    format_three_lens_returns_table,
    geometric_summary,
)
from research_reframe.common.resources import available_ram_gib, check_memory_headroom, tree_rss_gib
from research_reframe.common.stats import (
    newey_west_mean,
    paired_stationary_bootstrap_mean_diff,
)
from research_reframe.decision_v2 import at_limit
from research_reframe.l7.dr.DR8.run_dr8 import (
    N_AFTERNOON_BARS,
    N_BARS_PER_DAY,
    N_MORNING_BARS,
    _session_shift,
    aggregate_1m_to_5m_returns,
)
from research_reframe.l7.dr.dr_utils import next_free_csv_id

DR10_DIR = REFRAME_ROOT / "l7" / "dr" / "DR10"
RESULTS_DIR = DR10_DIR / "results"
PREREG_PATH = DR10_DIR / "PREREG.md"
REPORT_PATH = DR10_DIR / "REPORT.md"

LEADER_KEYS: tuple[str, ...] = ("HOT3", "LIMIT3", "LIQ", "EW", "PLACEBO")
MIN_SECTOR_SIZE: int = 10
N_SHIFT_NULL: int = 100
RIDGE_LAMBDA: float = 1e-4
SEED_DR10: int = 2026120410


def compute_causal_limit_up_flag(
    symbols: np.ndarray,
    dates: list[dt.date],
    close: np.ndarray,
    ref_close: np.ndarray,
    amount: np.ndarray,
    suspect: np.ndarray,
) -> np.ndarray:
    """Exact vectorised equivalent of `decision_v2.at_limit(..., up=True, mode='price_band')`
    with `amount > 0` and `not suspect`. Verified against `decision_v2.at_limit` in `test_dr10.py`."""
    n = len(symbols)
    out = np.zeros(n, dtype=bool)
    cutoff_300 = dt.date(2020, 8, 24)
    for i in range(n):
        c = float(close[i])
        r = float(ref_close[i])
        if not (np.isfinite(c) and c > 0.0 and np.isfinite(r) and r > 0.0):
            continue
        if not (np.isfinite(amount[i]) and amount[i] > 0.0) or bool(suspect[i]):
            continue
        # Fast pre-filter: minimum limit rate is 5%, so close must be >= 1.045 * ref
        if c < r * 1.045:
            continue
        sym = str(symbols[i])
        d = dates[i]
        if "XBSE" in sym:
            rates = (0.30,)
        elif sym.startswith(("688", "689")) or (sym.startswith(("300", "301")) and d >= cutoff_300):
            rates = (0.20,)
        else:
            rates = (0.05, 0.10)
        for rate in rates:
            lim = math.floor(r * (1.0 + rate) * 100.0 + 0.500000001) / 100.0
            if abs(c - lim) < 0.0051:
                out[i] = True
                break
    return out


def build_causal_daily_leader_table(panel_nob: pl.DataFrame) -> dict[dt.date, dict[str, Any]]:
    """Build strictly causal (`<= t-1` close) daily leader sets per PIT `sw_l1`, follower
    liquidity quintiles, and market-wide Space Board stock for every trading day `t`."""
    df = (
        panel_nob.sort(["symbol", "day_id"])
        .with_columns(
            (pl.col("adj_close") / pl.col("adj_close").shift(20).over("symbol") - 1.0).alias("ret20_c"),
            pl.col("amount").rolling_mean(window_size=5, min_samples=3).over("symbol").alias("amt5"),
            pl.col("amount").rolling_mean(window_size=60, min_samples=20).over("symbol").alias("amt60"),
        )
        .with_columns(
            pl.when(pl.col("amt5").is_finite() & pl.col("amt60").is_finite() & (pl.col("amt60") > 0.0))
            .then(pl.col("amt5") / pl.col("amt60"))
            .otherwise(None)
            .alias("amt_surge")
        )
    )

    # Exact causal limit-up flag using scaffold rule
    is_lu = compute_causal_limit_up_flag(
        df["symbol"].to_numpy(),
        df["date"].to_list(),
        df["close"].to_numpy(),
        df["reference_close"].to_numpy(),
        df["amount"].to_numpy(),
        df["suspect_action"].fill_null(False).to_numpy(),
    )

    # Compute consecutive limit-up streak per symbol (resets on non-limit-up or non-contiguous day_id)
    syms_arr = df["symbol"].to_list()
    dids_arr = df["day_id"].to_numpy()
    streaks = np.zeros(len(syms_arr), dtype=np.int32)
    prev_sym = ""
    prev_did = -999999
    cur_st = 0
    for i in range(len(syms_arr)):
        s = syms_arr[i]
        did = int(dids_arr[i])
        if s != prev_sym:
            cur_st = 1 if is_lu[i] else 0
        else:
            if is_lu[i]:
                cur_st = (cur_st + 1) if (did == prev_did + 1) else 1
            else:
                cur_st = 0
        streaks[i] = cur_st
        prev_sym = s
        prev_did = did

    df = df.with_columns(pl.Series("lim_streak", streaks))

    # Map snapshot date s -> NEXT trading day t (so day t uses ONLY information <= t-1 close!)
    cal_dates = sorted(df["date"].unique().to_list())
    next_date_map = {cal_dates[i]: cal_dates[i + 1] for i in range(len(cal_dates) - 1)}

    rng = np.random.default_rng(SEED_DR10)
    daily_spec: dict[dt.date, dict[str, Any]] = {}

    cols_need = ["date", "symbol", "sw_l1", "size_proxy", "amount", "ret20_c", "amt_surge", "lim_streak", "is_bse"]
    for grp in df.select(cols_need).partition_by("date", as_dict=False):
        snap_d = grp["date"][0]
        target_d = next_date_map.get(snap_d)
        if target_d is None:
            continue

        valid = grp.filter(
            pl.col("size_proxy").is_finite()
            & (pl.col("size_proxy") > 0.0)
            & pl.col("amount").is_finite()
            & (pl.col("amount") > 0.0)
        )
        if len(valid) < 200:
            continue

        syms = valid["symbol"].to_list()
        sws = valid["sw_l1"].to_list()
        sps = valid["size_proxy"].to_numpy().astype(np.float64)
        amts = valid["amount"].to_numpy().astype(np.float64)
        r20s = valid["ret20_c"].to_numpy().astype(np.float64)
        surges = valid["amt_surge"].to_numpy().astype(np.float64)
        strs = valid["lim_streak"].to_numpy().astype(np.int32)
        bses = valid["is_bse"].to_numpy().astype(bool)

        # Follower liquidity quintiles Q1..Q5 (0 = least liquid .. 4 = most liquid) strictly from t-1 size_proxy
        ord_sp = np.argsort(sps, kind="mergesort")
        q_arr = np.empty(len(syms), dtype=np.int8)
        n_v = len(syms)
        for rk_i, idx_s in enumerate(ord_sp):
            q_arr[idx_s] = min(4, int(rk_i * 5 // n_v))
        liq_quintile = {syms[i]: int(q_arr[i]) for i in range(n_v)}
        bse_map = {syms[i]: bool(bses[i]) for i in range(n_v)}

        # Market-wide Space Board (single stock with longest streak >= 1, tie-break by amount)
        lu_idxs = np.where(strs >= 1)[0]
        space_board: dict[str, Any] | None = None
        if len(lu_idxs) > 0:
            best_sb = max(lu_idxs, key=lambda idx: (int(strs[idx]), float(amts[idx])))
            space_board = {
                "symbol": syms[best_sb],
                "sw_l1": sws[best_sb],
                "streak": int(strs[best_sb]),
                "amount": float(amts[best_sb]),
            }

        # Group by PIT sw_l1
        by_sw: dict[str, list[int]] = {}
        for i in range(n_v):
            g = sws[i]
            if g is not None and g != "":
                by_sw.setdefault(str(g), []).append(i)

        sectors: dict[str, dict[str, Any]] = {}
        for g, idxs in by_sw.items():
            if len(idxs) < MIN_SECTOR_SIZE:
                continue
            arr_i = np.array(idxs, dtype=np.int32)
            g_sp = sps[arr_i]
            g_amt = amts[arr_i]
            g_r20 = r20s[arr_i]
            g_srg = surges[arr_i]
            g_str = strs[arr_i]

            # (a) HOT-3: composite rank of ret20 and amt_surge
            ok_hot = np.isfinite(g_r20) & np.isfinite(g_srg)
            if int(ok_hot.sum()) < 6:
                continue
            hot_pool = np.where(ok_hot)[0]
            # Percentile ranks within valid pool (higher = hotter)
            rk_r20 = np.argsort(np.argsort(g_r20[hot_pool], kind="mergesort"), kind="mergesort").astype(np.float64)
            rk_srg = np.argsort(np.argsort(g_srg[hot_pool], kind="mergesort"), kind="mergesort").astype(np.float64)
            comp = rk_r20 + rk_srg
            # Sort descending by (comp, amount)
            hot_order = sorted(
                range(len(hot_pool)),
                key=lambda k: (float(comp[k]), float(g_amt[hot_pool[k]])),
                reverse=True,
            )
            hot3_local = [int(hot_pool[k]) for k in hot_order[:3]]
            hot3_syms = [syms[int(arr_i[loc])] for loc in hot3_local]

            # (b) LIMIT-3: top 3 with streak >= 1, tie-broken by amount
            lim_pool = np.where(g_str >= 1)[0]
            if len(lim_pool) > 0:
                lim_order = sorted(
                    lim_pool.tolist(),
                    key=lambda loc: (int(g_str[loc]), float(g_amt[loc])),
                    reverse=True,
                )
                lim3_local = lim_order[:3]
                lim3_syms = [syms[int(arr_i[loc])] for loc in lim3_local]
            else:
                lim3_local = []
                lim3_syms = []

            # (c) LIQ: top 10% (min 3) by 20d amount (`size_proxy`)
            n_liq = max(3, int(round(0.10 * len(arr_i))))
            liq_order = np.argsort(-g_sp, kind="mergesort")
            liq_local = liq_order[:n_liq].tolist()
            liq_syms = [syms[int(arr_i[loc])] for loc in liq_local]

            # (e) Placebo: 3 random non-HOT3 members matched on size_proxy
            hot3_set_loc = set(hot3_local)
            used_plac: set[int] = set()
            plac_local: list[int] = []
            for h_loc in hot3_local:
                target_sp = g_sp[h_loc]
                cands = [loc for loc in range(len(arr_i)) if loc not in hot3_set_loc and loc not in used_plac]
                cands.sort(key=lambda loc: abs(float(g_sp[loc]) - float(target_sp)))
                near = cands[: min(6, len(cands))]
                if near:
                    pick = int(near[int(rng.integers(0, len(near)))])
                    used_plac.add(pick)
                    plac_local.append(pick)
            plac_syms = [syms[int(arr_i[loc])] for loc in plac_local]

            # Common non-leader follower set F_{g,t}
            all_leader_loc = set(hot3_local) | set(lim3_local) | set(liq_local) | set(plac_local)
            follower_syms = [syms[int(arr_i[loc])] for loc in range(len(arr_i)) if loc not in all_leader_loc]
            if len(follower_syms) < 3:
                continue

            sectors[g] = {
                "all_syms": [syms[int(i)] for i in arr_i],
                "HOT3": hot3_syms,
                "LIMIT3": lim3_syms,
                "LIQ": liq_syms,
                "PLACEBO": plac_syms,
                "followers": follower_syms,
            }

        if sectors:
            daily_spec[target_d] = {
                "sectors": sectors,
                "liq_quintile": liq_quintile,
                "bse_map": bse_map,
                "space_board": space_board,
            }
    return daily_spec


def own_lag_residualize_month(
    R: np.ndarray,
    n_days: int,
    *,
    ridge_lambda: float = RIDGE_LAMBDA,
) -> tuple[np.ndarray, np.ndarray]:
    """Remove contemporaneous market m(b), lagged market m(b-1..3), and own AR(1..3) per stock-month.

    Strictly within half-day sessions (never crosses lunch or overnight).
    Returns `(E_resid, mkt)` where `E_resid` has shape `(T, N)` with NaN preserved.
    """
    T, N = R.shape
    assert T == n_days * N_BARS_PER_DAY
    valid = np.isfinite(R)
    cnt_m = valid.sum(axis=1)
    sum_m = np.where(valid, R, 0.0).sum(axis=1)
    mkt = np.where(cnt_m >= 20, sum_m / np.maximum(cnt_m, 1), np.nan)

    m_lags = np.column_stack([_session_shift(mkt, l, n_days) for l in range(4)])  # (T, 4)
    E = np.full((T, N), np.nan, dtype=np.float64)
    eye_reg = np.eye(8, dtype=np.float64) * ridge_lambda
    eye_reg[0, 0] = 0.0

    # Precompute all shifted R lags once (vectorised across all N stocks!)
    R_l1 = _session_shift(R, 1, n_days)
    R_l2 = _session_shift(R, 2, n_days)
    R_l3 = _session_shift(R, 3, n_days)
    m_ok = np.all(np.isfinite(m_lags), axis=1)

    for j in range(N):
        y = R[:, j]
        y1 = R_l1[:, j]
        y2 = R_l2[:, j]
        y3 = R_l3[:, j]
        ok = m_ok & np.isfinite(y) & np.isfinite(y1) & np.isfinite(y2) & np.isfinite(y3)
        n_ok = int(ok.sum())
        if n_ok < 60:
            continue
        Xo = np.column_stack([np.ones(n_ok, dtype=np.float64), m_lags[ok], y1[ok], y2[ok], y3[ok]])
        yo = y[ok]
        x_sd = Xo[:, 1:].std(axis=0)
        x_sd = np.where(x_sd > 1e-12, x_sd, 1.0)
        Xs = Xo.copy()
        Xs[:, 1:] = Xo[:, 1:] / x_sd[None, :]
        beta = np.linalg.solve(Xs.T @ Xs + eye_reg * n_ok, Xs.T @ yo)
        E[ok, j] = yo - Xs @ beta

    return E, mkt


def sufficient_stats_ols(
    L_lags: np.ndarray,
    n_obs: np.ndarray,
    sum_y: np.ndarray,
    sum_yy: np.ndarray,
) -> dict[str, float]:
    """Exact pooled follower-bar OLS `y ~ [1, L1, L2, L3]` and lag-1 corr/slope from sector-bar
    sufficient statistics `(n_obs, sum_y, sum_yy)` — mathematically identical to row-level OLS."""
    ok = (n_obs > 0) & np.all(np.isfinite(L_lags), axis=1) & np.isfinite(sum_y) & np.isfinite(sum_yy)
    if int(ok.sum()) < 10:
        return {"n_obs": 0, "corr1": np.nan, "beta1": np.nan, "r2_adj_bps": np.nan}

    X = L_lags[ok]  # (M, P)
    w = n_obs[ok].astype(np.float64)
    sy = sum_y[ok]
    syy = sum_yy[ok]

    N = float(np.sum(w))
    P = X.shape[1]
    if N <= P + 5:
        return {"n_obs": int(N), "corr1": np.nan, "beta1": np.nan, "r2_adj_bps": np.nan}

    tot_y = float(np.sum(sy))
    tot_yy = float(np.sum(syy))
    sst = tot_yy - (tot_y * tot_y) / N
    if sst <= 1e-16:
        return {"n_obs": int(N), "corr1": np.nan, "beta1": np.nan, "r2_adj_bps": np.nan}

    # Design matrix with intercept: Z = [1, X]
    Z = np.column_stack([np.ones(len(w), dtype=np.float64), X])
    ZtZ = (Z * w[:, None]).T @ Z
    Zty = Z.T @ sy
    try:
        beta = np.linalg.solve(ZtZ, Zty)
    except np.linalg.LinAlgError:
        beta, *_ = np.linalg.lstsq(ZtZ, Zty, rcond=1e-14)

    # Exact RSS = sum(y^2) - 2 * beta^T (Z^T y) + beta^T (Z^T Z) beta
    sse = max(0.0, tot_yy - 2.0 * float(beta @ Zty) + float(beta @ (ZtZ @ beta)))
    r2 = max(0.0, 1.0 - sse / sst)
    r2_adj = 1.0 - (1.0 - r2) * (N - 1.0) / max(N - P - 1.0, 1.0)

    # Exact lag-1 Pearson correlation & univariate slope on X[:, 0]
    x1 = X[:, 0]
    sx1 = float(np.sum(w * x1))
    sxx1 = float(np.sum(w * x1 * x1))
    sxy1 = float(np.sum(x1 * sy))
    v_x1 = sxx1 - (sx1 * sx1) / N
    cov_1 = sxy1 - (sx1 * tot_y) / N
    if v_x1 > 1e-16:
        corr1 = float(cov_1 / math.sqrt(v_x1 * sst))
        beta1 = float(cov_1 / v_x1)
    else:
        corr1, beta1 = np.nan, np.nan

    return {
        "n_obs": int(N),
        "corr1": corr1,
        "beta1": beta1,
        "r2_adj_bps": float(r2_adj * 1e4),
    }


def _extract_bar_lags_for_day(series_47: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return `(L_lags_3, bar_ids)` for all valid within-session 3-lag bars on a 47-bar day:
    morning bars `3..23` (21 bars) and afternoon bars `27..46` (20 bars) -> 41 rows x 3 lags."""
    b_ids = np.r_[np.arange(3, N_MORNING_BARS), np.arange(N_MORNING_BARS + 3, N_BARS_PER_DAY)]
    L = np.column_stack([series_47[b_ids - 1], series_47[b_ids - 2], series_47[b_ids - 3]])
    return L, b_ids


def _extract_lag1_bars_for_day(series_47: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return `(L1, bar_ids)` for all valid within-session lag-1 bars (morning `1..23`, afternoon `25..46`)."""
    b_ids = np.r_[np.arange(1, N_MORNING_BARS), np.arange(N_MORNING_BARS + 1, N_BARS_PER_DAY)]
    return series_47[b_ids - 1], b_ids


def _build_opening_returns_table(panel_nob: pl.DataFrame) -> list[dict[str, Any]]:
    """Opening standardized returns table (242-day CAGR, Cal CAGR, actual per-year, log-growth)
    for the DR10 sample universe (All Non-B A-Shares EW, Full & ex-BSE, 2020-2024)."""
    df = (
        panel_nob.filter(
            pl.col("ret1").is_finite()
            & (pl.col("amount") > 0.0)
            & (~pl.col("suspect_action").fill_null(False))
        )
        .select("date", "ret1", "is_bse")
    )
    ew_f = df.group_by("date").agg(pl.col("ret1").mean().alias("return_")).sort("date").to_pandas()
    ew_b = df.filter(~pl.col("is_bse")).group_by("date").agg(pl.col("ret1").mean().alias("return_")).sort("date").to_pandas()
    ew_f["date"] = pd.to_datetime(ew_f["date"])
    ew_b["date"] = pd.to_datetime(ew_b["date"])

    d = ew_f["date"]
    ep = (d >= pd.Timestamp(EX_EPISODE_START)) & (d <= pd.Timestamp(EX_EPISODE_END))
    slices = [
        ("Full (2020–2024)", ew_f, False),
        ("ex-BSE (2020–2024)", ew_b, False),
        ("ex-2024-09..11", ew_f[~ep], False),
        ("2020 (Discovery)", ew_f[d.dt.year == 2020], True),
        ("2021 (Discovery)", ew_f[d.dt.year == 2021], True),
        ("2022 (Replication)", ew_f[d.dt.year == 2022], True),
        ("2023 (Replication)", ew_f[d.dt.year == 2023], True),
        ("2024 (Replication)", ew_f[d.dt.year == 2024], True),
    ]
    rows: list[dict[str, Any]] = []
    for lens, sub, is_yr in slices:
        g = geometric_summary(sub["return_"].to_numpy(dtype=np.float64), dates=sub["date"])
        head = g["cumulative"] if is_yr else g["cagr"]
        cal = float(head / abs(g["mdd"])) if g["mdd"] < -1e-12 else float("nan")
        rows.append(
            {
                "variant": "DR10 Sample Universe EW",
                "lens": lens,
                "is_calendar_year": is_yr,
                "days": g["days"],
                "annual_return": head,
                "cagr_cal": g["cagr_cal"],
                "log_growth": g["log_growth"],
                "arith_bp_d": g["arith_bp_d"],
                "vol_drag_bp_d": g["vol_drag_bp_d"],
                "max_drawdown": g["mdd"],
                "calmar": cal,
                "sharpe": g["sharpe"],
                "annual_turnover": float("nan"),
            }
        )
    return rows


def _wait_for_ram_headroom(
    label: str,
    *,
    min_free_ram_gib: float = MIN_FREE_RAM_GIB,
    max_tree_rss_gib: float = MAX_TREE_RSS_GIB,
    max_wait_s: float = 1200.0,
) -> dict[str, Any]:
    """Wait politely if another process temporarily dips system RAM below `min_free_ram_gib`,
    while always strictly enforcing our own `max_tree_rss_gib` cap."""
    gc.collect()
    waited = 0.0
    announced = False
    while True:
        rss = tree_rss_gib()
        if rss > max_tree_rss_gib:
            raise MemoryError(
                f"Process-tree RSS limit exceeded ({label}): {rss:.2f} GiB > {max_tree_rss_gib:.1f} GiB"
            )
        avail = available_ram_gib()
        if avail >= min_free_ram_gib:
            return check_memory_headroom(label, max_tree_rss_gib=max_tree_rss_gib, min_free_ram_gib=min_free_ram_gib)
        if waited >= max_wait_s:
            return check_memory_headroom(label, max_tree_rss_gib=max_tree_rss_gib, min_free_ram_gib=min_free_ram_gib)
        if not announced:
            print(
                f"[DR10] Waiting for system RAM headroom ({label}): free={avail:.2f} GiB < {min_free_ram_gib:.1f} GiB (own RSS={rss:.2f} GiB)...",
                flush=True,
            )
            announced = True
        time.sleep(15.0)
        waited += 15.0
        gc.collect()


def main() -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    cache_dir = RESULTS_DIR / "_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    prereg_sha = sha256_file(PREREG_PATH)
    print(f"[DR10] PREREG sha256: {prereg_sha}", flush=True)

    _wait_for_ram_headroom("dr10_start")

    # 1. Load panel strictly <= 2024-12-31, exclude B-shares
    panel = load_truncated_panel(
        use_cache=True,
        columns=[
            "date", "day_id", "symbol", "close", "adj_close", "reference_close",
            "amount", "size_proxy", "ret1", "is_bse", "sw_l1", "suspect_action",
        ],
    )
    assert_max_date_le_2024(panel, "dr10_panel")
    panel_nob = panel.filter(~is_b_share_expr("symbol"))
    del panel
    gc.collect()

    opening_ret_rows = _build_opening_returns_table(panel_nob)
    print("[DR10] Building strictly causal daily leader sets (<= t-1 close)...", flush=True)
    daily_spec = build_causal_daily_leader_table(panel_nob)
    del panel_nob
    gc.collect()
    _wait_for_ram_headroom("dr10_after_leaders")
    print(f"[DR10] Built causal leader specs for {len(daily_spec)} trading days.", flush=True)

    years = (2020, 2021, 2022, 2023, 2024)
    minute_files = filter_minute_files_le_2024(years=years)
    year_to_file = dict(zip(years, minute_files))
    months = [(y, m) for y in years for m in range(1, 13)]

    daily_records: list[dict[str, Any]] = []
    # Monthly circular-shift null accumulators per era ("discovery", "replication")
    null_records: list[dict[str, Any]] = []

    b_ids_3 = np.r_[np.arange(3, N_MORNING_BARS), np.arange(N_MORNING_BARS + 3, N_BARS_PER_DAY)]
    n_b3 = len(b_ids_3)  # 41
    is_first30_b3 = b_ids_3 <= 5  # bars 3, 4, 5 (within 09:31-10:00)

    b_ids_1 = np.r_[np.arange(1, N_MORNING_BARS), np.arange(N_MORNING_BARS + 1, N_BARS_PER_DAY)]
    is_first30_b1 = b_ids_1 <= 5  # bars 1..5 (09:36-10:00)

    for yr, mo in months:
        cache_path = cache_dir / f"m_{yr}_{mo:02d}.json"
        if cache_path.exists():
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            daily_records.extend(cached["daily_records"])
            if cached["null_row"] is not None:
                null_records.append(cached["null_row"])
            continue

        _wait_for_ram_headroom(f"dr10_pre_{yr}_{mo:02d}")
        t_m0 = time.perf_counter()
        rng_null = np.random.default_rng(SEED_DR10 + 999 + yr * 100 + mo)
        month_daily_start = len(daily_records)
        month_null_row: dict[str, Any] | None = None
        p_file = year_to_file[yr]
        a_ts = np.datetime64(f"{yr}-{mo:02d}-01T00:00") - np.timedelta64(8, "h")
        ny, nm = (yr + 1, 1) if mo == 12 else (yr, mo + 1)
        b_ts = np.datetime64(f"{ny}-{nm:02d}-01T00:00") - np.timedelta64(8, "h")
        lo_ms = int(a_ts.astype("datetime64[ms]").astype("int64"))
        hi_ms = int(b_ts.astype("datetime64[ms]").astype("int64"))

        raw_1m = (
            pl.scan_parquet(p_file)
            .filter(
                pl.col("ts").is_between(lo_ms, hi_ms, closed="left")
                & (~is_b_share_expr("symbol"))
                & (pl.col("open") > 0.0)
                & (pl.col("close") > 0.0)
                & (pl.col("volume") > 0.0)
                & (pl.col("amount") > 0.0)
            )
            .select("ts", "symbol", "open", "close", "volume", "amount")
            .with_columns(
                pl.from_epoch("ts", time_unit="ms")
                .dt.replace_time_zone("UTC")
                .dt.convert_time_zone("Asia/Shanghai")
                .alias("_dt")
            )
            .with_columns(
                pl.col("_dt").dt.date().alias("date"),
                (pl.col("_dt").dt.hour().cast(pl.Int32) * 60 + pl.col("_dt").dt.minute().cast(pl.Int32)).alias("minute"),
            )
            .filter(
                (pl.col("date") <= pl.lit(MAX_ALLOWED_DATE))
                & (pl.col("minute").is_between(571, 690) | pl.col("minute").is_between(781, 895))
            )
            .select("symbol", "date", "minute", "open", "close", "volume", "amount")
            .collect(engine="streaming")
        )
        assert_max_date_le_2024(raw_1m, f"dr10_min_{yr}_{mo:02d}", "date")
        bars_5m = aggregate_1m_to_5m_returns(raw_1m).filter(pl.col("ret_5m").is_finite())
        del raw_1m
        gc.collect()

        month_dates = sorted(bars_5m["date"].unique().to_list())
        n_days = len(month_dates)
        if n_days < 5:
            continue
        date_to_didx = {d: idx for idx, d in enumerate(month_dates)}
        T_bars = n_days * N_BARS_PER_DAY

        # All symbols present in this month
        month_syms = sorted(bars_5m["symbol"].unique().to_list())
        sym_to_col = {s: idx for idx, s in enumerate(month_syms)}
        R = np.full((T_bars, len(month_syms)), np.nan, dtype=np.float64)

        d_arr = bars_5m["date"].to_list()
        b_arr = bars_5m["bar_id"].to_numpy().astype(np.int32)
        s_arr = bars_5m["symbol"].to_list()
        r_arr = bars_5m["ret_5m"].to_numpy()
        row_idx = np.fromiter((date_to_didx[d_v] for d_v in d_arr), dtype=np.int32, count=len(d_arr)) * N_BARS_PER_DAY + b_arr
        col_idx = np.fromiter((sym_to_col[s_v] for s_v in s_arr), dtype=np.int32, count=len(s_arr))
        R[row_idx, col_idx] = r_arr
        del bars_5m, d_arr, b_arr, s_arr, r_arr, row_idx, col_idx

        E_res, mkt = own_lag_residualize_month(R, n_days, ridge_lambda=RIDGE_LAMBDA)
        R_ex = R - mkt[:, None]
        del R
        gc.collect()

        # Monthly buffers for circular-shift null per leader key
        # Map sector -> list of (L_lags_41x3, n_obs_41, sy_41, syy_41) concatenated across month days
        mo_sec_L: dict[str, dict[str, list[np.ndarray]]] = {k: {} for k in LEADER_KEYS}
        mo_sec_stat: dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}

        for d_idx, cur_d in enumerate(month_dates):
            spec = daily_spec.get(cur_d)
            if spec is None:
                continue
            r0 = d_idx * N_BARS_PER_DAY
            r1 = r0 + N_BARS_PER_DAY
            E_day = E_res[r0:r1]    # (47, N)
            Rex_day = R_ex[r0:r1]   # (47, N)
            liq_q = spec["liq_quintile"]
            bse_m = spec["bse_map"]

            # Accumulate daily sufficient statistics across all active sectors on day `cur_d`
            day_L: dict[str, list[np.ndarray]] = {k: [] for k in LEADER_KEYS}
            day_L_exbse: dict[str, list[np.ndarray]] = {k: [] for k in LEADER_KEYS}
            day_ew_for_inc: dict[str, list[np.ndarray]] = {k: [] for k in ("HOT3", "LIMIT3", "LIQ", "PLACEBO")}
            day_n: list[np.ndarray] = []
            day_sy: list[np.ndarray] = []
            day_syy: list[np.ndarray] = []
            day_n_exbse: list[np.ndarray] = []
            day_sy_exbse: list[np.ndarray] = []
            day_syy_exbse: list[np.ndarray] = []

            # Split accumulators (lag-1 down vs up, quintiles Q1..Q5, first 30m vs rest)
            split_q_n: list[list[np.ndarray]] = [[] for _ in range(5)]
            split_q_sy: list[list[np.ndarray]] = [[] for _ in range(5)]
            split_q_syy: list[list[np.ndarray]] = [[] for _ in range(5)]
            day_L1_all: dict[str, list[np.ndarray]] = {k: [] for k in LEADER_KEYS}
            day_n1: list[np.ndarray] = []
            day_sy1: list[np.ndarray] = []
            day_syy1: list[np.ndarray] = []

            n_sec_active = 0
            n_sec_lim_active = 0

            for g, ginfo in spec["sectors"].items():
                f_cols = [sym_to_col[s] for s in ginfo["followers"] if s in sym_to_col]
                if len(f_cols) < 3:
                    continue
                f_arr = np.array(f_cols, dtype=np.int32)
                E_f = E_day[:, f_arr]  # (47, n_f)
                vf = np.isfinite(E_f)
                n_f_bar = vf.sum(axis=1)
                sy_f_bar = np.where(vf, E_f, 0.0).sum(axis=1)
                syy_f_bar = np.where(vf, E_f * E_f, 0.0).sum(axis=1)

                # ex-BSE follower subset
                f_exb_cols = [sym_to_col[s] for s in ginfo["followers"] if s in sym_to_col and not bse_m.get(s, False)]
                if f_exb_cols:
                    Ef_b = E_day[:, np.array(f_exb_cols, dtype=np.int32)]
                    vfb = np.isfinite(Ef_b)
                    n_fb_bar = vfb.sum(axis=1)
                    sy_fb_bar = np.where(vfb, Ef_b, 0.0).sum(axis=1)
                    syy_fb_bar = np.where(vfb, Ef_b * Ef_b, 0.0).sum(axis=1)
                else:
                    n_fb_bar = np.zeros(N_BARS_PER_DAY, dtype=np.int32)
                    sy_fb_bar = np.zeros(N_BARS_PER_DAY, dtype=np.float64)
                    syy_fb_bar = np.zeros(N_BARS_PER_DAY, dtype=np.float64)

                # Follower quintile sufficient stats (on b_ids_3)
                q_n_g = []
                q_sy_g = []
                q_syy_g = []
                f_q_codes = np.array([liq_q.get(s, -1) for s in ginfo["followers"] if s in sym_to_col], dtype=np.int8)
                for qk in range(5):
                    qm = f_q_codes == qk
                    if np.any(qm):
                        Eq = E_f[:, qm]
                        vq = np.isfinite(Eq)
                        q_n_g.append(vq.sum(axis=1)[b_ids_3])
                        q_sy_g.append(np.where(vq, Eq, 0.0).sum(axis=1)[b_ids_3])
                        q_syy_g.append(np.where(vq, Eq * Eq, 0.0).sum(axis=1)[b_ids_3])
                    else:
                        q_n_g.append(np.zeros(n_b3, dtype=np.int32))
                        q_sy_g.append(np.zeros(n_b3, dtype=np.float64))
                        q_syy_g.append(np.zeros(n_b3, dtype=np.float64))

                def _mean_rex(sym_list: list[str]) -> np.ndarray:
                    cols = [sym_to_col[s] for s in sym_list if s in sym_to_col]
                    if not cols:
                        return np.full(N_BARS_PER_DAY, np.nan, dtype=np.float64)
                    sub_r = Rex_day[:, np.array(cols, dtype=np.int32)]
                    v = np.isfinite(sub_r)
                    c = v.sum(axis=1)
                    s_r = np.where(v, sub_r, 0.0).sum(axis=1)
                    return np.where(c >= 1, s_r / np.maximum(c, 1), np.nan)

                L_ser = {
                    "HOT3": _mean_rex(ginfo["HOT3"]),
                    "LIMIT3": _mean_rex(ginfo["LIMIT3"]),
                    "LIQ": _mean_rex(ginfo["LIQ"]),
                    "EW": _mean_rex(ginfo["all_syms"]),
                    "PLACEBO": _mean_rex(ginfo["PLACEBO"]),
                }
                if ginfo["LIMIT3"]:
                    n_sec_lim_active += 1
                n_sec_active += 1

                day_n.append(n_f_bar[b_ids_3])
                day_sy.append(sy_f_bar[b_ids_3])
                day_syy.append(syy_f_bar[b_ids_3])
                day_n_exbse.append(n_fb_bar[b_ids_3])
                day_sy_exbse.append(sy_fb_bar[b_ids_3])
                day_syy_exbse.append(syy_fb_bar[b_ids_3])
                day_n1.append(n_f_bar[b_ids_1])
                day_sy1.append(sy_f_bar[b_ids_1])
                day_syy1.append(syy_f_bar[b_ids_1])

                for qk in range(5):
                    split_q_n[qk].append(q_n_g[qk])
                    split_q_sy[qk].append(q_sy_g[qk])
                    split_q_syy[qk].append(q_syy_g[qk])

                L_ew_3, _ = _extract_bar_lags_for_day(L_ser["EW"])
                for k in LEADER_KEYS:
                    Lk3, _ = _extract_bar_lags_for_day(L_ser[k])
                    Lk1, _ = _extract_lag1_bars_for_day(L_ser[k])
                    day_L[k].append(Lk3)
                    day_L_exbse[k].append(Lk3)
                    day_L1_all[k].append(Lk1)
                    if k != "EW":
                        day_ew_for_inc[k].append(L_ew_3)
                    mo_sec_L[k].setdefault(g, []).append(Lk3)
                mo_sec_stat.setdefault(g, []).append((n_f_bar[b_ids_3], sy_f_bar[b_ids_3], syy_f_bar[b_ids_3]))

            if n_sec_active == 0:
                continue

            N_vec = np.concatenate(day_n)
            SY_vec = np.concatenate(day_sy)
            SYY_vec = np.concatenate(day_syy)
            Nb_vec = np.concatenate(day_n_exbse)
            SYb_vec = np.concatenate(day_sy_exbse)
            SYYb_vec = np.concatenate(day_syy_exbse)
            N1_vec = np.concatenate(day_n1)
            SY1_vec = np.concatenate(day_sy1)
            SYY1_vec = np.concatenate(day_syy1)

            f30_mask_3 = np.tile(is_first30_b3, n_sec_active)
            f30_mask_1 = np.tile(is_first30_b1, n_sec_active)

            rec: dict[str, Any] = {
                "date": cur_d.isoformat(),
                "year": yr,
                "era": "discovery" if yr <= 2021 else "replication",
                "in_ep_2024_09_11": bool(EX_EPISODE_START <= cur_d <= EX_EPISODE_END),
                "n_sectors": n_sec_active,
                "n_sec_limit_active": n_sec_lim_active,
            }

            # Evaluate EW first for incremental R^2
            L_ew_cat = np.vstack(day_L["EW"])
            ew_res = sufficient_stats_ols(L_ew_cat, N_vec, SY_vec, SYY_vec)

            for k in LEADER_KEYS:
                Lk = np.vstack(day_L[k])
                Lk1 = np.concatenate(day_L1_all[k])
                res_k = sufficient_stats_ols(Lk, N_vec, SY_vec, SYY_vec)
                res_kb = sufficient_stats_ols(Lk, Nb_vec, SYb_vec, SYYb_vec)

                rec[f"{k}_r2_bps"] = res_k["r2_adj_bps"]
                rec[f"{k}_corr1"] = res_k["corr1"]
                rec[f"{k}_beta1"] = res_k["beta1"]
                rec[f"{k}_n_obs"] = res_k["n_obs"]
                rec[f"{k}_exbse_r2_bps"] = res_kb["r2_adj_bps"]
                rec[f"{k}_exbse_corr1"] = res_kb["corr1"]

                # Incremental R^2 on top of EW (same valid rows where both EW and k are finite!)
                if k != "EW":
                    Lew_k = np.vstack(day_ew_for_inc[k])
                    both_ok = np.all(np.isfinite(Lk), axis=1) & np.all(np.isfinite(Lew_k), axis=1)
                    if int(both_ok.sum()) >= 20:
                        r_joint = sufficient_stats_ols(np.hstack([Lew_k[both_ok], Lk[both_ok]]), N_vec[both_ok], SY_vec[both_ok], SYY_vec[both_ok])
                        r_base = sufficient_stats_ols(Lew_k[both_ok], N_vec[both_ok], SY_vec[both_ok], SYY_vec[both_ok])
                        rec[f"{k}_inc_r2_over_ew_bps"] = r_joint["r2_adj_bps"] - r_base["r2_adj_bps"]
                    else:
                        rec[f"{k}_inc_r2_over_ew_bps"] = np.nan

                # Split 1: Leader-down vs Leader-up (crash asymmetry, lag-1)
                dn_m = np.isfinite(Lk1) & (Lk1 < 0.0)
                up_m = np.isfinite(Lk1) & (Lk1 > 0.0)
                res_dn = sufficient_stats_ols(Lk1[dn_m, None], N1_vec[dn_m], SY1_vec[dn_m], SYY1_vec[dn_m]) if int(dn_m.sum()) >= 10 else {"corr1": np.nan, "beta1": np.nan}
                res_up = sufficient_stats_ols(Lk1[up_m, None], N1_vec[up_m], SY1_vec[up_m], SYY1_vec[up_m]) if int(up_m.sum()) >= 10 else {"corr1": np.nan, "beta1": np.nan}
                rec[f"{k}_down_corr1"] = res_dn["corr1"]
                rec[f"{k}_down_beta1"] = res_dn["beta1"]
                rec[f"{k}_up_corr1"] = res_up["corr1"]
                rec[f"{k}_up_beta1"] = res_up["beta1"]

                # Split 2: Follower liquidity quintiles Q1..Q5 (lags 1-3 R^2 & lag-1 corr)
                for qk in range(5):
                    nq = np.concatenate(split_q_n[qk])
                    syq = np.concatenate(split_q_sy[qk])
                    syyq = np.concatenate(split_q_syy[qk])
                    rq = sufficient_stats_ols(Lk, nq, syq, syyq)
                    rec[f"{k}_Q{qk+1}_r2_bps"] = rq["r2_adj_bps"]
                    rec[f"{k}_Q{qk+1}_corr1"] = rq["corr1"]

                # Split 3: First 30 min (bars 1..5 for lag-1, bars 3..5 for 3-lag) vs rest of day
                r_f30_1 = sufficient_stats_ols(Lk1[f30_mask_1, None], N1_vec[f30_mask_1], SY1_vec[f30_mask_1], SYY1_vec[f30_mask_1])
                r_rst_1 = sufficient_stats_ols(Lk1[~f30_mask_1, None], N1_vec[~f30_mask_1], SY1_vec[~f30_mask_1], SYY1_vec[~f30_mask_1])
                r_f30_3 = sufficient_stats_ols(Lk[f30_mask_3], N_vec[f30_mask_3], SY_vec[f30_mask_3], SYY_vec[f30_mask_3])
                r_rst_3 = sufficient_stats_ols(Lk[~f30_mask_3], N_vec[~f30_mask_3], SY_vec[~f30_mask_3], SYY_vec[~f30_mask_3])
                rec[f"{k}_first30_corr1"] = r_f30_1["corr1"]
                rec[f"{k}_rest_corr1"] = r_rst_1["corr1"]
                rec[f"{k}_first30_r2_bps"] = r_f30_3["r2_adj_bps"]
                rec[f"{k}_rest_r2_bps"] = r_rst_3["r2_adj_bps"]

            # Market-wide Space Board (空间板) effect on its sector & on the whole market
            sb = spec["space_board"]
            rec["sb_streak"] = sb["streak"] if sb is not None else 0
            rec["sb_sec_r2_bps"] = np.nan
            rec["sb_sec_corr1"] = np.nan
            rec["sb_mkt_r2_bps"] = np.nan
            rec["sb_mkt_corr1"] = np.nan
            rec["sb_sec_down_beta1"] = np.nan
            rec["sb_sec_up_beta1"] = np.nan
            if sb is not None and sb["symbol"] in sym_to_col:
                sb_col = sym_to_col[sb["symbol"]]
                sb_ser = Rex_day[:, sb_col]
                Lsb3, _ = _extract_bar_lags_for_day(sb_ser)
                Lsb1, _ = _extract_lag1_bars_for_day(sb_ser)
                # (1) Same-sector non-sb followers
                sb_sw = sb["sw_l1"]
                if sb_sw and sb_sw in spec["sectors"]:
                    sec_cols = [sym_to_col[s] for s in spec["sectors"][sb_sw]["all_syms"] if s in sym_to_col and s != sb["symbol"]]
                    if len(sec_cols) >= 3:
                        Es = E_day[:, np.array(sec_cols, dtype=np.int32)]
                        vs = np.isfinite(Es)
                        ns = vs.sum(axis=1)
                        sys_s = np.where(vs, Es, 0.0).sum(axis=1)
                        syys_s = np.where(vs, Es * Es, 0.0).sum(axis=1)
                        rsb_sec = sufficient_stats_ols(Lsb3, ns[b_ids_3], sys_s[b_ids_3], syys_s[b_ids_3])
                        rec["sb_sec_r2_bps"] = rsb_sec["r2_adj_bps"]
                        rec["sb_sec_corr1"] = rsb_sec["corr1"]
                        dn_s = np.isfinite(Lsb1) & (Lsb1 < 0.0)
                        up_s = np.isfinite(Lsb1) & (Lsb1 > 0.0)
                        if int(dn_s.sum()) >= 5:
                            rec["sb_sec_down_beta1"] = sufficient_stats_ols(Lsb1[dn_s, None], ns[b_ids_1][dn_s], sys_s[b_ids_1][dn_s], syys_s[b_ids_1][dn_s])["beta1"]
                        if int(up_s.sum()) >= 5:
                            rec["sb_sec_up_beta1"] = sufficient_stats_ols(Lsb1[up_s, None], ns[b_ids_1][up_s], sys_s[b_ids_1][up_s], syys_s[b_ids_1][up_s])["beta1"]
                # (2) Market-wide non-sb followers
                vm = np.isfinite(E_day)
                vm[:, sb_col] = False
                nm = vm.sum(axis=1)
                sym_m = np.where(vm, E_day, 0.0).sum(axis=1)
                syym_m = np.where(vm, E_day * E_day, 0.0).sum(axis=1)
                rsb_mkt = sufficient_stats_ols(Lsb3, nm[b_ids_3], sym_m[b_ids_3], syym_m[b_ids_3])
                rec["sb_mkt_r2_bps"] = rsb_mkt["r2_adj_bps"]
                rec["sb_mkt_corr1"] = rsb_mkt["corr1"]

            daily_records.append(rec)

        # Monthly circular-time-shift null (`B = 100` shifts per month, independently per sector!)
        if mo_sec_stat:
            era_m = "discovery" if yr <= 2021 else "replication"
            secs_m = sorted(mo_sec_stat.keys())
            cat_n = {g: np.concatenate([x[0] for x in mo_sec_stat[g]]) for g in secs_m}
            cat_sy = {g: np.concatenate([x[1] for x in mo_sec_stat[g]]) for g in secs_m}
            cat_syy = {g: np.concatenate([x[2] for x in mo_sec_stat[g]]) for g in secs_m}
            N_all_m = np.concatenate([cat_n[g] for g in secs_m])
            SY_all_m = np.concatenate([cat_sy[g] for g in secs_m])
            SYY_all_m = np.concatenate([cat_syy[g] for g in secs_m])

            null_row: dict[str, Any] = {"ym": f"{yr}-{mo:02d}", "year": yr, "era": era_m}
            for k in LEADER_KEYS:
                cat_Lk = {g: np.vstack(mo_sec_L[k][g]) for g in secs_m}
                obs_m = sufficient_stats_ols(np.vstack([cat_Lk[g] for g in secs_m]), N_all_m, SY_all_m, SYY_all_m)
                null_r2 = np.empty(N_SHIFT_NULL, dtype=np.float64)
                null_c1 = np.empty(N_SHIFT_NULL, dtype=np.float64)
                for b in range(N_SHIFT_NULL):
                    L_sh_parts = []
                    for g in secs_m:
                        Lg = cat_Lk[g]
                        T_g = len(Lg)
                        sh = int(rng_null.integers(10, max(11, T_g - 10)))
                        L_sh_parts.append(np.roll(Lg, sh, axis=0))
                    rn = sufficient_stats_ols(np.vstack(L_sh_parts), N_all_m, SY_all_m, SYY_all_m)
                    null_r2[b] = rn["r2_adj_bps"]
                    null_c1[b] = rn["corr1"]
                null_row[f"{k}_obs_r2_bps"] = obs_m["r2_adj_bps"]
                null_row[f"{k}_null_r2_bps_vec"] = null_r2.tolist()
                null_row[f"{k}_obs_corr1"] = obs_m["corr1"]
                null_row[f"{k}_null_corr1_vec"] = null_c1.tolist()
            null_records.append(null_row)
            month_null_row = null_row

        cache_path.write_text(
            json.dumps(
                {
                    "ym": f"{yr}-{mo:02d}",
                    "daily_records": daily_records[month_daily_start:],
                    "null_row": month_null_row,
                }
            ),
            encoding="utf-8",
        )
        del E_res, R_ex, mo_sec_L, mo_sec_stat
        gc.collect()
        if mo in (6, 12):
            mem = _wait_for_ram_headroom(f"dr10_{yr}_{mo:02d}")
            print(
                f"[DR10] Done {yr}-{mo:02d} ({time.perf_counter()-t_m0:.1f}s) | RSS={mem['tree_rss_gib']:.2f} GiB, Free={mem['available_ram_gib']:.2f} GiB",
                flush=True,
            )

    # 2. Aggregate results across Discovery (2020-2021), Replication (2022-2024), ex-BSE, ex-2024-09..11, and per year
    df_day = pd.DataFrame(daily_records).sort_values("date").reset_index(drop=True)
    df_day.to_csv(RESULTS_DIR / "dr10_daily_metrics.csv", index=False)

    def _hac_stat(arr: np.ndarray) -> dict[str, float]:
        x = arr[np.isfinite(arr)]
        if len(x) < 10:
            return {"n": len(x), "mean": np.nan, "se": np.nan, "t": np.nan, "p": np.nan}
        nw = newey_west_mean(x, horizon=5)
        return {"n": len(x), "mean": float(nw["mean"]), "se": float(nw["se"]), "t": float(nw["t"]), "p": float(nw["p"])}

    def _pool_null_p(era_filter: str | None, k: str, metric: str) -> dict[str, float]:
        sub = [r for r in null_records if (era_filter is None or r["era"] == era_filter)]
        if not sub:
            return {"obs": np.nan, "null_mean": np.nan, "null_sd": np.nan, "p_perm": np.nan}
        obs_vals = np.array([r[f"{k}_obs_{metric}"] for r in sub], dtype=np.float64)
        null_mat = np.vstack([np.array(r[f"{k}_null_{metric}_vec"], dtype=np.float64) for r in sub])
        obs_m = float(np.nanmean(obs_vals))
        null_m_vec = np.nanmean(null_mat, axis=0)
        p_perm = float((1 + np.sum(null_m_vec >= obs_m)) / (len(null_m_vec) + 1))
        return {
            "obs": obs_m,
            "null_mean": float(np.nanmean(null_m_vec)),
            "null_sd": float(np.nanstd(null_m_vec, ddof=1)),
            "p_perm": p_perm,
        }

    disc_df = df_day[df_day["era"] == "discovery"]
    repl_df = df_day[df_day["era"] == "replication"]
    repl_exep_df = repl_df[~repl_df["in_ep_2024_09_11"]]

    # Frozen Primary: HOT-3 vs LIQ paired over days on Replication (2022-2024)
    def _paired_hot_vs_liq(sub: pd.DataFrame, suffix: str = "") -> dict[str, Any]:
        h_r2 = sub[f"HOT3{suffix}_r2_bps"].to_numpy(dtype=np.float64)
        l_r2 = sub[f"LIQ{suffix}_r2_bps"].to_numpy(dtype=np.float64)
        h_c1 = sub[f"HOT3{suffix}_corr1"].to_numpy(dtype=np.float64)
        l_c1 = sub[f"LIQ{suffix}_corr1"].to_numpy(dtype=np.float64)
        ok_r2 = np.isfinite(h_r2) & np.isfinite(l_r2)
        ok_c1 = np.isfinite(h_c1) & np.isfinite(l_c1)
        hac_r2 = _hac_stat(h_r2[ok_r2] - l_r2[ok_r2])
        hac_c1 = _hac_stat(h_c1[ok_c1] - l_c1[ok_c1])
        boot_r2 = paired_stationary_bootstrap_mean_diff(h_r2[ok_r2], l_r2[ok_r2], mean_block=20.0, n_boot=5000, seed=SEED_DR10) if int(ok_r2.sum()) >= 20 else {}
        boot_c1 = paired_stationary_bootstrap_mean_diff(h_c1[ok_c1], l_c1[ok_c1], mean_block=20.0, n_boot=5000, seed=SEED_DR10 + 1) if int(ok_c1.sum()) >= 20 else {}
        return {
            "n_days": int(ok_r2.sum()),
            "hot3_r2_bps": float(np.mean(h_r2[ok_r2])),
            "liq_r2_bps": float(np.mean(l_r2[ok_r2])),
            "delta_r2_bps": hac_r2["mean"],
            "delta_r2_hac_t": hac_r2["t"],
            "delta_r2_hac_p": hac_r2["p"],
            "delta_r2_boot_p": float(boot_r2.get("p_two_sided", np.nan)),
            "hot3_corr1": float(np.mean(h_c1[ok_c1])),
            "liq_corr1": float(np.mean(l_c1[ok_c1])),
            "delta_corr1": hac_c1["mean"],
            "delta_corr1_hac_t": hac_c1["t"],
            "delta_corr1_hac_p": hac_c1["p"],
            "delta_corr1_boot_p": float(boot_c1.get("p_two_sided", np.nan)),
        }

    prim_repl = _paired_hot_vs_liq(repl_df)
    prim_repl_exbse = _paired_hot_vs_liq(repl_df, suffix="_exbse")
    prim_repl_exep = _paired_hot_vs_liq(repl_exep_df)
    prim_disc = _paired_hot_vs_liq(disc_df)
    prim_by_yr = {str(y): _paired_hot_vs_liq(df_day[df_day["year"] == y]) for y in years}

    # Verdict evaluation (frozen rule)
    if (
        prim_repl["delta_r2_bps"] > 0
        and prim_repl["delta_r2_hac_p"] < 0.05
        and prim_repl["delta_corr1"] > 0
        and prim_repl["delta_corr1_hac_p"] < 0.05
    ):
        verdict = "HOT3_BEATS_LIQ"
    elif prim_repl["delta_r2_bps"] < 0 and prim_repl["delta_r2_hac_p"] < 0.05:
        verdict = "LIQ_BEATS_HOT3"
    else:
        verdict = "NO_DIFFERENCE_OR_MIXED"

    # Summaries for all 5 leader definitions + Space Board
    leader_table: dict[str, dict[str, Any]] = {}
    for era_lbl, sub_df, era_key in [
        ("discovery", disc_df, "discovery"),
        ("replication", repl_df, "replication"),
        ("repl_ex_2024_09_11", repl_exep_df, "replication"),
    ]:
        leader_table[era_lbl] = {}
        for k in LEADER_KEYS:
            r2_h = _hac_stat(sub_df[f"{k}_r2_bps"].to_numpy())
            c1_h = _hac_stat(sub_df[f"{k}_corr1"].to_numpy())
            inc_h = _hac_stat(sub_df[f"{k}_inc_r2_over_ew_bps"].to_numpy()) if k != "EW" else {"mean": 0.0, "t": 0.0, "p": 1.0}
            np_r2 = _pool_null_p(era_key, k, "r2_bps")
            np_c1 = _pool_null_p(era_key, k, "corr1")
            leader_table[era_lbl][k] = {
                "r2_bps": r2_h["mean"],
                "r2_t": r2_h["t"],
                "corr1": c1_h["mean"],
                "corr1_t": c1_h["t"],
                "inc_r2_over_ew_bps": inc_h["mean"],
                "inc_r2_t": inc_h["t"],
                "null_r2_bps": np_r2["null_mean"],
                "p_perm_r2": np_r2["p_perm"],
                "null_corr1": np_c1["null_mean"],
                "p_perm_corr1": np_c1["p_perm"],
                "n_days": r2_h["n"],
            }
        # Space Board summary
        sb_sec_r2 = _hac_stat(sub_df["sb_sec_r2_bps"].to_numpy())
        sb_sec_c1 = _hac_stat(sub_df["sb_sec_corr1"].to_numpy())
        sb_mkt_r2 = _hac_stat(sub_df["sb_mkt_r2_bps"].to_numpy())
        sb_mkt_c1 = _hac_stat(sub_df["sb_mkt_corr1"].to_numpy())
        sb_dn = _hac_stat(sub_df["sb_sec_down_beta1"].to_numpy())
        sb_up = _hac_stat(sub_df["sb_sec_up_beta1"].to_numpy())
        leader_table[era_lbl]["SPACE_BOARD"] = {
            "mean_streak": float(sub_df["sb_streak"].mean()),
            "sec_r2_bps": sb_sec_r2["mean"],
            "sec_r2_t": sb_sec_r2["t"],
            "sec_corr1": sb_sec_c1["mean"],
            "sec_corr1_t": sb_sec_c1["t"],
            "mkt_r2_bps": sb_mkt_r2["mean"],
            "mkt_r2_t": sb_mkt_r2["t"],
            "mkt_corr1": sb_mkt_c1["mean"],
            "mkt_corr1_t": sb_mkt_c1["t"],
            "sec_down_beta1": sb_dn["mean"],
            "sec_up_beta1": sb_up["mean"],
        }

    # Required splits summary (Discovery & Replication)
    splits: dict[str, Any] = {}
    for era_lbl, sub_df in [("discovery", disc_df), ("replication", repl_df)]:
        # 1. Crash asymmetry (down vs up)
        asym = {}
        for k in LEADER_KEYS:
            bd = sub_df[f"{k}_down_beta1"].to_numpy()
            bu = sub_df[f"{k}_up_beta1"].to_numpy()
            cd = sub_df[f"{k}_down_corr1"].to_numpy()
            cu = sub_df[f"{k}_up_corr1"].to_numpy()
            ok_b = np.isfinite(bd) & np.isfinite(bu)
            ok_c = np.isfinite(cd) & np.isfinite(cu)
            diff_b = _hac_stat(bd[ok_b] - bu[ok_b])
            diff_c = _hac_stat(cd[ok_c] - cu[ok_c])
            asym[k] = {
                "beta_down": float(np.nanmean(bd)),
                "beta_up": float(np.nanmean(bu)),
                "delta_beta_down_minus_up": diff_b["mean"],
                "delta_beta_t": diff_b["t"],
                "corr_down": float(np.nanmean(cd)),
                "corr_up": float(np.nanmean(cu)),
                "delta_corr_down_minus_up": diff_c["mean"],
                "delta_corr_t": diff_c["t"],
            }
        # 2. Follower liquidity quintiles Q1..Q5
        quints = {}
        for k in LEADER_KEYS:
            quints[k] = {
                f"Q{q}": {
                    "r2_bps": _hac_stat(sub_df[f"{k}_Q{q}_r2_bps"].to_numpy())["mean"],
                    "corr1": _hac_stat(sub_df[f"{k}_Q{q}_corr1"].to_numpy())["mean"],
                    "corr1_t": _hac_stat(sub_df[f"{k}_Q{q}_corr1"].to_numpy())["t"],
                }
                for q in range(1, 6)
            }
        # 3. First 30m vs rest of day
        tod = {}
        for k in LEADER_KEYS:
            c_f = sub_df[f"{k}_first30_corr1"].to_numpy()
            c_r = sub_df[f"{k}_rest_corr1"].to_numpy()
            r2_f = sub_df[f"{k}_first30_r2_bps"].to_numpy()
            r2_r = sub_df[f"{k}_rest_r2_bps"].to_numpy()
            ok_t = np.isfinite(c_f) & np.isfinite(c_r)
            tod[k] = {
                "first30_corr1": float(np.nanmean(c_f)),
                "rest_corr1": float(np.nanmean(c_r)),
                "delta_corr1_t": _hac_stat(c_f[ok_t] - c_r[ok_t])["t"],
                "first30_r2_bps": float(np.nanmean(r2_f)),
                "rest_r2_bps": float(np.nanmean(r2_r)),
            }
        splits[era_lbl] = {"down_vs_up": asym, "liquidity_quintiles": quints, "first30_vs_rest": tod}

    elapsed = time.perf_counter() - t0
    check_memory_headroom("dr10_end")
    rss_now = tree_rss_gib()

    summary = {
        "test_id": "DR10",
        "prereg_sha256": prereg_sha,
        "verdict": verdict,
        "primary_hot3_vs_liq": {
            "replication": prim_repl,
            "replication_exbse": prim_repl_exbse,
            "replication_ex_2024_09_11": prim_repl_exep,
            "discovery": prim_disc,
            "by_year": prim_by_yr,
        },
        "leaders": leader_table,
        "splits": splits,
        "elapsed_sec": elapsed,
        "rss_gib": rss_now,
    }
    (RESULTS_DIR / "dr10_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # 3. Write REPORT.md (opens with standardized 242-day returns table!)
    ret_md = format_three_lens_returns_table(opening_ret_rows)

    def _p_row(label: str, d: dict[str, Any]) -> str:
        return (
            f"| {label} | {d['n_days']} | {d['hot3_r2_bps']:+.2f} | {d['liq_r2_bps']:+.2f} | "
            f"**{d['delta_r2_bps']:+.2f}** (`t={d['delta_r2_hac_t']:+.2f}`, `p={d['delta_r2_hac_p']:.4f}`, boot `p={d['delta_r2_boot_p']:.4f}`) | "
            f"{d['hot3_corr1']:+.4f} | {d['liq_corr1']:+.4f} | "
            f"**{d['delta_corr1']:+.4f}** (`t={d['delta_corr1_hac_t']:+.2f}`, `p={d['delta_corr1_hac_p']:.4f}`) |"
        )

    lines = [
        "# DR10 — Hot-Leader Census Report (人气高位票 Sector Lead-Lag Test)",
        "",
        f"- **Verdict:** **`{verdict}`** (Frozen primary `HOT-3 − LIQ` paired daily on Replication `2022–2024`: `ΔR² = {prim_repl['delta_r2_bps']:+.2f} bps` [`HAC6 t={prim_repl['delta_r2_hac_t']:+.2f}, p={prim_repl['delta_r2_hac_p']:.4f}`, boot `p={prim_repl['delta_r2_boot_p']:.4f}`], `Δcorr1 = {prim_repl['delta_corr1']:+.4f}` [`HAC6 t={prim_repl['delta_corr1_hac_t']:+.2f}, p={prim_repl['delta_corr1_hac_p']:.4f}`]; Discovery `2020–2021`: `ΔR² = {prim_disc['delta_r2_bps']:+.2f} bps`, `Δcorr1 = {prim_disc['delta_corr1']:+.4f}`).",
        f"- **Data discipline:** `2020–2021` is fresh discovery; **`2022–2024` is already spent, so all 2022–2024 replication results are descriptive / candidate-only**. Strictly `date <= 2024-12-31` asserted on every load; B-shares, 09:30 & 14:56–15:00 auction bars, and lunch/overnight transitions excluded; zero interpolation; all leader sets formed strictly `<= t-1` close.",
        f"- **Pre-registration:** [`PREREG.md`](file:///D:/quant/research_reframe/l7/dr/DR10/PREREG.md) (`sha256`: `{prereg_sha}`).",
        "",
        "## 1. Opening Returns Context Table (DR10 Sample Universe, Fixed 242-Day / Actual-Yr)",
        "",
        "DR10 is a minute-bar sector lead-lag census (`turnover = —`). Standardized universe context across lenses and calendar years:",
        "",
        ret_md,
        "",
        "## 2. Frozen Primary Test — `HOT-3` vs `LIQ` (Paired Daily, Lags 1–3 `R²` & Lag-1 Corr)",
        "",
        "| Lens / Year | Days | `HOT-3` `R²` (bps) | `LIQ` `R²` (bps) | **`ΔR² (HOT3−LIQ)` (`t`, `p`)** | `HOT-3` `corr1` | `LIQ` `corr1` | **`Δcorr1` (`t`, `p`)** |",
        "|---|---:|---:|---:|---|---:|---:|---|",
        _p_row("**Replication (2022–2024) — Primary**", prim_repl),
        _p_row("**Repl. ex-BSE**", prim_repl_exbse),
        _p_row("**Repl. ex-2024-09..11**", prim_repl_exep),
        _p_row("Discovery (2020–2021)", prim_disc),
    ]
    for y in years:
        lines.append(_p_row(str(y), prim_by_yr[str(y)]))

    lines.extend(
        [
            "",
            "## 3. All Five Sector Leader Definitions + Market-Wide Space Board (`SPACE-BOARD`)",
            "",
            "All five sector leaders evaluated on the exact same non-leader follower pool `F_{g,t}` after removing contemporaneous market, 3 market lags, and 3 own AR lags (`p_perm` from `B=100` monthly circular-time-shift nulls).",
            "",
            "| Era | Leader Set | 3-Lag `R²` (bps, `HAC6 t`) | Null `R²` (`p_perm`) | Lag-1 `corr` (`HAC6 t`) | Null `corr` (`p_perm`) | Inc `ΔR²` Over EW (bps, `t`) |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for era_lbl, era_title in [("discovery", "Discovery 2020–21"), ("replication", "Replication 2022–24"), ("repl_ex_2024_09_11", "Repl. ex-24-09..11")]:
        for k in LEADER_KEYS:
            d = leader_table[era_lbl][k]
            inc_s = "ref" if k == "EW" else f"{d['inc_r2_over_ew_bps']:+.2f} (`t={d['inc_r2_t']:+.1f}`)"
            lines.append(
                f"| {era_title} | **{k}** | {d['r2_bps']:+.2f} (`t={d['r2_t']:+.1f}`) | "
                f"{d['null_r2_bps']:+.2f} (`{d['p_perm_r2']:.4f}`) | "
                f"{d['corr1']:+.4f} (`t={d['corr1_t']:+.1f}`) | "
                f"{d['null_corr1']:+.4f} (`{d['p_perm_corr1']:.4f}`) | {inc_s} |"
            )

    sb_d = leader_table["discovery"]["SPACE_BOARD"]
    sb_r = leader_table["replication"]["SPACE_BOARD"]
    lines.extend(
        [
            "",
            "### Market-Wide Space Board (空间板 — Single Stock with Longest Limit-Up Streak)",
            "",
            "| Era | Mean Max Streak | Same-Sector `R²` (bps, `t`) | Same-Sector `corr1` (`t`) | Same-Sector `β_down` / `β_up` | Market-Wide `R²` (bps, `t`) | Market-Wide `corr1` (`t`) |",
            "|---|---:|---:|---:|---:|---:|---:|",
            f"| Discovery (2020–2021) | {sb_d['mean_streak']:.2f} | {sb_d['sec_r2_bps']:+.2f} (`t={sb_d['sec_r2_t']:+.1f}`) | {sb_d['sec_corr1']:+.4f} (`t={sb_d['sec_corr1_t']:+.1f}`) | {sb_d['sec_down_beta1']:+.4f} / {sb_d['sec_up_beta1']:+.4f} | {sb_d['mkt_r2_bps']:+.2f} (`t={sb_d['mkt_r2_t']:+.1f}`) | {sb_d['mkt_corr1']:+.4f} (`t={sb_d['mkt_corr1_t']:+.1f}`) |",
            f"| Replication (2022–2024) | {sb_r['mean_streak']:.2f} | {sb_r['sec_r2_bps']:+.2f} (`t={sb_r['sec_r2_t']:+.1f}`) | {sb_r['sec_corr1']:+.4f} (`t={sb_r['sec_corr1_t']:+.1f}`) | {sb_r['sec_down_beta1']:+.4f} / {sb_r['sec_up_beta1']:+.4f} | {sb_r['mkt_r2_bps']:+.2f} (`t={sb_r['mkt_r2_t']:+.1f}`) | {sb_r['mkt_corr1']:+.4f} (`t={sb_r['mkt_corr1_t']:+.1f}`) |",
            "",
            "## 4. Required Splits (Discovery & Replication)",
            "",
            "### 4.1 Leader-Down vs Leader-Up Bars (Crash Asymmetry, Lag-1)",
            "",
            "| Era | Leader | `β_down` | `β_up` | `Δβ (Down−Up)` (`t`) | `corr_down` | `corr_up` | `Δcorr (Down−Up)` (`t`) |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for era_lbl, era_title in [("discovery", "Discovery"), ("replication", "Replication")]:
        for k in LEADER_KEYS:
            a = splits[era_lbl]["down_vs_up"][k]
            lines.append(
                f"| {era_title} | **{k}** | {a['beta_down']:+.4f} | {a['beta_up']:+.4f} | "
                f"{a['delta_beta_down_minus_up']:+.4f} (`t={a['delta_beta_t']:+.1f}`) | "
                f"{a['corr_down']:+.4f} | {a['corr_up']:+.4f} | "
                f"{a['delta_corr_down_minus_up']:+.4f} (`t={a['delta_corr_t']:+.1f}`) |"
            )

    lines.extend(
        [
            "",
            "### 4.2 By Follower Liquidity Quintile (`Q1` Least Liquid .. `Q5` Most Liquid, Lag-1 `corr` & 3-Lag `R²` bps)",
            "",
            "| Era | Leader | `Q1` (Least Liq) | `Q2` | `Q3` | `Q4` | `Q5` (Most Liq) |",
            "|---|---|---|---|---|---|---|",
        ]
    )
    for era_lbl, era_title in [("discovery", "Discovery"), ("replication", "Replication")]:
        for k in LEADER_KEYS:
            qs = splits[era_lbl]["liquidity_quintiles"][k]
            cells = [f"{qs[f'Q{q}']['corr1']:+.4f} ({qs[f'Q{q}']['r2_bps']:+.1f}bp)" for q in range(1, 6)]
            lines.append(f"| {era_title} | **{k}** | " + " | ".join(cells) + " |")

    lines.extend(
        [
            "",
            "### 4.3 Intraday Session Split — First 30 Minutes (`09:31–10:00`) vs Rest of Day (`10:01–14:55`)",
            "",
            "| Era | Leader | First-30m `corr1` | Rest-of-Day `corr1` | `Δcorr1 t` | First-30m `R²` (bps) | Rest-of-Day `R²` (bps) |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for era_lbl, era_title in [("discovery", "Discovery"), ("replication", "Replication")]:
        for k in LEADER_KEYS:
            td = splits[era_lbl]["first30_vs_rest"][k]
            lines.append(
                f"| {era_title} | **{k}** | {td['first30_corr1']:+.4f} | {td['rest_corr1']:+.4f} | "
                f"`t={td['delta_corr1_t']:+.1f}` | {td['first30_r2_bps']:+.2f} | {td['rest_r2_bps']:+.2f} |"
            )

    lines.extend(
        [
            "",
            "## 5. Artifacts",
            "",
            f"- [`dr10_summary.json`](file:///D:/quant/research_reframe/l7/dr/DR10/results/dr10_summary.json)",
            f"- [`dr10_daily_metrics.csv`](file:///D:/quant/research_reframe/l7/dr/DR10/results/dr10_daily_metrics.csv)",
            f"- Elapsed: `{elapsed:.1f}s`, RSS: `{rss_now:.2f} GiB`.",
        ]
    )
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 4. Log to attempts.jsonl, ideas.csv, experiments.csv (dynamically pick next free IDs!)
    idea_id = next_free_csv_id(IDEAS_CSV_PATH, "I")
    exp_id = next_free_csv_id(EXPERIMENTS_CSV_PATH, "E")
    today_str = dt.date.today().isoformat()

    log_attempt(
        "l7_dr",
        {
            "test_id": "DR10",
            "status": "completed",
            "verdict": verdict,
            "prereg_sha256": prereg_sha,
            "repl_hot3_r2_bps": prim_repl["hot3_r2_bps"],
            "repl_liq_r2_bps": prim_repl["liq_r2_bps"],
            "repl_delta_r2_bps": prim_repl["delta_r2_bps"],
            "repl_delta_r2_hac_t": prim_repl["delta_r2_hac_t"],
            "repl_delta_r2_hac_p": prim_repl["delta_r2_hac_p"],
            "repl_delta_corr1": prim_repl["delta_corr1"],
            "repl_delta_corr1_hac_t": prim_repl["delta_corr1_hac_t"],
            "repl_delta_corr1_hac_p": prim_repl["delta_corr1_hac_p"],
            "disc_delta_r2_bps": prim_disc["delta_r2_bps"],
            "disc_delta_corr1": prim_disc["delta_corr1"],
            "repl_ew_r2_bps": leader_table["replication"]["EW"]["r2_bps"],
            "repl_limit3_r2_bps": leader_table["replication"]["LIMIT3"]["r2_bps"],
            "repl_placebo_r2_bps": leader_table["replication"]["PLACEBO"]["r2_bps"],
            "elapsed_sec": round(elapsed, 2),
        },
        experiment=exp_id,
        idea_id=idea_id,
        fits=0,
    )
    append_idea_csv(
        idea_id,
        date_str=today_str,
        source="用户假设 (DR10 人气高位票龙头)",
        category="跨股联动/分钟龙头普查",
        content="DR10 人气高位票龙头普查：检验板块是否由2-3只高关注度人气高位票(HOT-3/LIMIT-3/空间板)而非整组(EW)或大成交额股(LIQ)领涨领跌，含涨跌不对称/流动性五分位/开盘30分钟拆分",
        status="已测-有效" if verdict == "HOT3_BEATS_LIQ" else "已测-无效",
        related_exps=exp_id,
        summary=(
            f"DR10 {verdict}: 复现期(22-24) HOT-3 vs LIQ ΔR²={prim_repl['delta_r2_bps']:+.2f}bps(t={prim_repl['delta_r2_hac_t']:+.2f},p={prim_repl['delta_r2_hac_p']:.4f}), "
            f"Δcorr1={prim_repl['delta_corr1']:+.4f}(t={prim_repl['delta_corr1_hac_t']:+.2f}); "
            f"各龙头R²(bps): EW={leader_table['replication']['EW']['r2_bps']:+.1f}, LIQ={prim_repl['liq_r2_bps']:+.1f}, "
            f"HOT3={prim_repl['hot3_r2_bps']:+.1f}, LIMIT3={leader_table['replication']['LIMIT3']['r2_bps']:+.1f}, "
            f"Placebo={leader_table['replication']['PLACEBO']['r2_bps']:+.1f}"
        ),
        next_step="指导MF输入向量采用整组EW/流动性龙头还是人气高位票龙头",
    )
    append_experiment_csv(
        exp_id,
        date_str=today_str,
        name="DR10 板块人气高位票龙头普查(HOT-3/LIMIT-3/LIQ/EW/Placebo/空间板, 5m)",
        ideas=idea_id,
        metric="复现期(2022-2024)配对日度 HOT-3 vs LIQ 3滞后R²(bps)与滞后1相关(HAC6)",
        result=(
            f"Repl HOT3-LIQ ΔR²={prim_repl['delta_r2_bps']:+.2f}bps(t={prim_repl['delta_r2_hac_t']:+.2f},p={prim_repl['delta_r2_hac_p']:.4f}), "
            f"Δcorr1={prim_repl['delta_corr1']:+.4f}(t={prim_repl['delta_corr1_hac_t']:+.2f}); "
            f"Disc ΔR²={prim_disc['delta_r2_bps']:+.2f}bps"
        ),
        conclusion=f"{verdict} (2022-2024仅描述性/候选)",
        report_path=str(REPORT_PATH),
    )
    print(f"[DR10] Complete in {elapsed:.1f}s | Verdict={verdict} | Logged {idea_id}/{exp_id}")


if __name__ == "__main__":
    main()
