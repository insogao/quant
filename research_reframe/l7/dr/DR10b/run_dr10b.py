"""DR10b: 1-Minute Leader Event Study (E1 Seal / E2 Break / E3 Sharp Move ±3%/5m).

Strictly follows `D:\\quant\\research_reframe\\l7\\dr\\DR10b\\PREREG.md`.
- Discovery: 2020-2021; Replication: 2022-2024 (2022-2024 spent -> descriptive / candidate-only).
- Strictly <= 2024-12-31 (`assert_max_date_le_2024`, `filter_minute_files_le_2024`), zero interpolation.
- Excludes B-shares, 09:30 open auction, 14:56-15:00 closing auction/tail, lunch/overnight crossings.
- Events on causal HOT-3, LIMIT-3, SPACE-BOARD leaders and 1-to-1 liquidity-matched random peers:
  * E1 (seal): leader reaches limit-up price and 1m bar closes at limit
  * E2 (break): sealed leader trades below limit again
  * E3 (sharp move): +/-3% cumulative log-return within 5 minutes (`E3_UP`, `E3_DN`)
- Follower sector residual CAR at +1, +3, +5, +15, +30 minutes after own-lag removal.
- Three controls: Matched-random-member events, Time-of-day non-event days, Circular-shift null (B=200).
- Splits: Follower liquidity quintiles Q1..Q5, First-30m vs Rest-of-Day, Space-Board sector vs market-wide.
- Frozen Primary: E2 (break) of HOT-3 & LIMIT-3 leaders at +5m vs Matched-Random E2 on Replication (2022-2024).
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
from scipy import stats as sp_stats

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
from research_reframe.common.stats import newey_west_mean, paired_stationary_bootstrap_mean_diff
from research_reframe.l7.dr.DR10.run_dr10 import (
    MIN_SECTOR_SIZE,
    compute_causal_limit_up_flag,
)
from research_reframe.l7.dr.dr_utils import next_free_csv_id

DR10B_DIR = REFRAME_ROOT / "l7" / "dr" / "DR10b"
RESULTS_DIR = DR10B_DIR / "results"
PREREG_PATH = DR10B_DIR / "PREREG.md"
REPORT_PATH = DR10B_DIR / "REPORT.md"

SEED_DR10B: int = 2026120410
N_MORNING_1M: int = 120     # 09:31..11:30 -> m = 0..119
N_AFTERNOON_1M: int = 115   # 13:01..14:55 -> m = 120..234
N_BARS_1M_DAY: int = N_MORNING_1M + N_AFTERNOON_1M  # 235
HORIZONS: tuple[int, ...] = (1, 3, 5, 15, 30)
AR_LAGS: int = 5
RIDGE_LAMBDA: float = 1e-4
COOLDOWN_BARS: int = 5
LIMIT_EPS: float = 0.0051
E3_UP_THRESH: float = math.log(1.03)
E3_DN_THRESH: float = math.log(0.97)
N_CIRC_NULL: int = 200
EVENT_TYPES: tuple[str, ...] = ("E1", "E2", "E3_UP", "E3_DN")
LEADER_GROUPS: tuple[str, ...] = (
    "HOT3_OR_LIMIT3",
    "HOT3",
    "LIMIT3",
    "MATCHED_RAND",
    "MATCHED_RAND_HOT3",
    "MATCHED_RAND_LIMIT3",
    "SPACE_BOARD_SEC",
    "SPACE_BOARD_MKT",
)


# ---------------------------------------------------------------------------
# 1. Exact Board Limit-Up Price & 1-Minute Event Detection (Strictly Causal)
# ---------------------------------------------------------------------------

def compute_limit_up_price(
    symbol: str,
    date_val: dt.date,
    ref_close: float,
    causal_st_proxy: bool,
) -> float:
    """Exact board-aware limit-up price using `decision_v2.at_limit` rounding.

    - BSE (`XBSE`): +30%
    - STAR (`688/689`) or ChiNext (`300/301`, `date >= 2020-08-24`): +20%
    - Main Board / pre-2020-08-24 ChiNext: +5% if causal prior-day `st_proxy` else +10%
    """
    if not np.isfinite(ref_close) or ref_close <= 0.0:
        return float("nan")
    if "XBSE" in symbol:
        r = 0.30
    elif symbol.startswith(("688", "689")) or (
        symbol.startswith(("300", "301")) and date_val >= dt.date(2020, 8, 24)
    ):
        r = 0.20
    else:
        r = 0.05 if causal_st_proxy else 0.10
    return float(math.floor(ref_close * (1.0 + r) * 100.0 + 0.500000001) / 100.0)


def detect_1m_events_single_stock(
    o: np.ndarray,
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    v_ok: np.ndarray,
    p_lim: float,
    *,
    cooldown: int = COOLDOWN_BARS,
) -> list[tuple[str, int]]:
    """Detect strictly causal 1-minute events (`E1`, `E2`, `E3_UP`, `E3_DN`) on one stock-day (235 bars).

    Returns list of `(event_type, m_idx)` tuples.
    - `E1` (seal): transitions from unsealed to bar closing at `p_lim` (`|c - p_lim| < 0.0051` and
      `h <= p_lim + 0.0051`) with `v_ok[m] == True`. Opening already locked (`一字板`: `o >= p_lim - eps`
      and `c >= p_lim - eps` at first valid bar `m == 0`) sets `sealed = True` WITHOUT firing a spurious E1.
    - `E2` (break): while `sealed == True`, bar trades below limit (`l < p_lim - eps` or `c < p_lim - eps`)
      with `v_ok[m] == True`. Sets `sealed = False` if `c < p_lim - eps`.
    - `E3_UP` / `E3_DN`: within the same half-day session (`m >= 5` morning, `m >= 125` afternoon),
      `log(c[m] / c[m-5]) >= log(1.03)` or `<= log(0.97)` with both bars valid.
    - Independent `cooldown` per event type prevents consecutive-minute double-counting.
    """
    n = len(c)
    assert n == N_BARS_1M_DAY
    events: list[tuple[str, int]] = []
    has_lim = np.isfinite(p_lim) and p_lim > 0.0
    sealed = False
    last_fire: dict[str, int] = {"E1": -999, "E2": -999, "E3_UP": -999, "E3_DN": -999}

    for m in range(n):
        if not v_ok[m]:
            continue
        cm = float(c[m])
        hm = float(h[m])
        lm = float(l[m])
        om = float(o[m])
        if not (np.isfinite(cm) and cm > 0.0 and np.isfinite(hm) and np.isfinite(lm) and np.isfinite(om)):
            continue

        # Limit-up seal (E1) / break (E2)
        if has_lim:
            at_lim_close = (abs(cm - p_lim) < LIMIT_EPS) and (hm <= p_lim + LIMIT_EPS)
            below_lim = (lm < p_lim - LIMIT_EPS) or (cm < p_lim - LIMIT_EPS)

            if m == 0:
                if (om >= p_lim - LIMIT_EPS) and at_lim_close:
                    # Opened already locked at limit-up (一字板): set sealed state without spurious E1
                    sealed = True
                elif at_lim_close and (om < p_lim - LIMIT_EPS):
                    sealed = True
                    events.append(("E1", m))
                    last_fire["E1"] = m
            else:
                if not sealed:
                    if at_lim_close:
                        sealed = True
                        if m - last_fire["E1"] >= cooldown:
                            events.append(("E1", m))
                            last_fire["E1"] = m
                else:
                    if below_lim:
                        if m - last_fire["E2"] >= cooldown:
                            events.append(("E2", m))
                            last_fire["E2"] = m
                        if cm < p_lim - LIMIT_EPS:
                            sealed = False

        # Sharp 5-minute move (E3_UP / E3_DN), strictly within half-day session
        in_am_e3 = 5 <= m < N_MORNING_1M
        in_pm_e3 = (N_MORNING_1M + 5) <= m < N_BARS_1M_DAY
        if (in_am_e3 or in_pm_e3) and v_ok[m - 5]:
            c_prev = float(c[m - 5])
            if np.isfinite(c_prev) and c_prev > 0.0:
                r5 = math.log(cm / c_prev)
                if r5 >= E3_UP_THRESH and (m - last_fire["E3_UP"] >= cooldown):
                    events.append(("E3_UP", m))
                    last_fire["E3_UP"] = m
                elif r5 <= E3_DN_THRESH and (m - last_fire["E3_DN"] >= cooldown):
                    events.append(("E3_DN", m))
                    last_fire["E3_DN"] = m

    return events


# ---------------------------------------------------------------------------
# 2. Within-Session 1-Minute Own-Lag Residualization & Prefix-Sum CAR
# ---------------------------------------------------------------------------

def _session_shift_1m(arr: np.ndarray, lag: int, n_days: int) -> np.ndarray:
    """Shift a 1D `(n_days * 235,)` array by `lag` 1-min bars strictly within half-day sessions."""
    if lag == 0:
        return arr.copy()
    x = arr.reshape(n_days, N_BARS_1M_DAY)
    out = np.full_like(x, np.nan, dtype=np.float64)
    out[:, lag:N_MORNING_1M] = x[:, 0 : N_MORNING_1M - lag]
    out[:, N_MORNING_1M + lag : N_BARS_1M_DAY] = x[:, N_MORNING_1M : N_BARS_1M_DAY - lag]
    return out.reshape(-1)


def residualize_1m_sector_series(
    r_sec: np.ndarray,
    r_mkt: np.ndarray,
    n_days: int,
    *,
    ar_lags: int = AR_LAGS,
    ridge_lambda: float = RIDGE_LAMBDA,
) -> np.ndarray:
    """Remove contemporaneous market `m(t)`, market lags `m(t-1..L)`, and own sector lags `r(t-1..L)`
    strictly within half-day sessions. Never interpolates NaN."""
    T = len(r_sec)
    assert T == n_days * N_BARS_1M_DAY
    cols = [r_mkt] + [_session_shift_1m(r_mkt, l, n_days) for l in range(1, ar_lags + 1)]
    cols += [_session_shift_1m(r_sec, l, n_days) for l in range(1, ar_lags + 1)]
    X_raw = np.column_stack(cols)
    ok = np.isfinite(r_sec) & np.all(np.isfinite(X_raw), axis=1)
    e = np.full(T, np.nan, dtype=np.float64)
    n_ok = int(ok.sum())
    if n_ok < 100:
        return e
    Xo = np.column_stack([np.ones(n_ok, dtype=np.float64), X_raw[ok]])
    yo = r_sec[ok]
    sd = Xo[:, 1:].std(axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    Xs = Xo.copy()
    Xs[:, 1:] = Xo[:, 1:] / sd[None, :]
    reg = np.eye(Xs.shape[1], dtype=np.float64) * (ridge_lambda * n_ok)
    reg[0, 0] = 0.0
    beta = np.linalg.solve(Xs.T @ Xs + reg, Xs.T @ yo)
    e[ok] = yo - Xs @ beta
    return e


def residualize_1m_market_ar(
    r_mkt: np.ndarray,
    n_days: int,
    *,
    ar_lags: int = AR_LAGS,
    ridge_lambda: float = RIDGE_LAMBDA,
) -> np.ndarray:
    """Remove market own AR(1..L) lags strictly within half-day sessions (for market-wide space-board)."""
    T = len(r_mkt)
    assert T == n_days * N_BARS_1M_DAY
    X_raw = np.column_stack([_session_shift_1m(r_mkt, l, n_days) for l in range(1, ar_lags + 1)])
    ok = np.isfinite(r_mkt) & np.all(np.isfinite(X_raw), axis=1)
    e = np.full(T, np.nan, dtype=np.float64)
    n_ok = int(ok.sum())
    if n_ok < 100:
        return e
    Xo = np.column_stack([np.ones(n_ok, dtype=np.float64), X_raw[ok]])
    yo = r_mkt[ok]
    sd = Xo[:, 1:].std(axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    Xs = Xo.copy()
    Xs[:, 1:] = Xo[:, 1:] / sd[None, :]
    reg = np.eye(Xs.shape[1], dtype=np.float64) * (ridge_lambda * n_ok)
    reg[0, 0] = 0.0
    beta = np.linalg.solve(Xs.T @ Xs + reg, Xs.T @ yo)
    e[ok] = yo - Xs @ beta
    return e


def precompute_car_matrix(e_1d: np.ndarray, n_days: int) -> dict[str, np.ndarray]:
    """Compute exact within-session cumulative residual returns (bps) for all `(day, minute)` at
    horizons `+1, +3, +5, +15, +30` and pre-event `pre5` (`[-5..0]`). Never crosses lunch or close."""
    E = e_1d.reshape(n_days, N_BARS_1M_DAY)
    valid = np.isfinite(E).astype(np.int32)
    E0 = np.where(np.isfinite(E), E, 0.0)
    # Prefix sums along minute axis (length 236)
    p_sum = np.zeros((n_days, N_BARS_1M_DAY + 1), dtype=np.float64)
    p_cnt = np.zeros((n_days, N_BARS_1M_DAY + 1), dtype=np.int32)
    p_sum[:, 1:] = np.cumsum(E0, axis=1)
    p_cnt[:, 1:] = np.cumsum(valid, axis=1)

    out: dict[str, np.ndarray] = {}
    for h in HORIZONS:
        mat = np.full((n_days, N_BARS_1M_DAY), np.nan, dtype=np.float64)
        # Morning: m in 0 .. (119 - h) -> sum E[m+1 .. m+h] = p_sum[m+h+1] - p_sum[m+1]
        am_end = N_MORNING_1M - h
        if am_end > 0:
            s_am = p_sum[:, h + 1 : am_end + h + 1] - p_sum[:, 1 : am_end + 1]
            c_am = p_cnt[:, h + 1 : am_end + h + 1] - p_cnt[:, 1 : am_end + 1]
            mat[:, :am_end] = np.where(c_am == h, s_am * 1e4, np.nan)
        # Afternoon: m in 120 .. (234 - h)
        pm_end = N_BARS_1M_DAY - h
        if pm_end > N_MORNING_1M:
            s_pm = p_sum[:, N_MORNING_1M + h + 1 : pm_end + h + 1] - p_sum[:, N_MORNING_1M + 1 : pm_end + 1]
            c_pm = p_cnt[:, N_MORNING_1M + h + 1 : pm_end + h + 1] - p_cnt[:, N_MORNING_1M + 1 : pm_end + 1]
            mat[:, N_MORNING_1M:pm_end] = np.where(c_pm == h, s_pm * 1e4, np.nan)
        out[f"h{h}"] = mat

    # Pre-event diagnostic [-5..-1] (5 bars strictly before event minute m)
    pre5 = np.full((n_days, N_BARS_1M_DAY), np.nan, dtype=np.float64)
    # Morning: m in 5..119 -> sum E[m-5 .. m-1] = p_sum[m] - p_sum[m-5]
    s_am_p = p_sum[:, 5:N_MORNING_1M] - p_sum[:, 0 : N_MORNING_1M - 5]
    c_am_p = p_cnt[:, 5:N_MORNING_1M] - p_cnt[:, 0 : N_MORNING_1M - 5]
    pre5[:, 5:N_MORNING_1M] = np.where(c_am_p == 5, s_am_p * 1e4, np.nan)
    s_pm_p = p_sum[:, N_MORNING_1M + 5 : N_BARS_1M_DAY] - p_sum[:, N_MORNING_1M : N_BARS_1M_DAY - 5]
    c_pm_p = p_cnt[:, N_MORNING_1M + 5 : N_BARS_1M_DAY] - p_cnt[:, N_MORNING_1M : N_BARS_1M_DAY - 5]
    pre5[:, N_MORNING_1M + 5 : N_BARS_1M_DAY] = np.where(c_pm_p == 5, s_pm_p * 1e4, np.nan)
    out["pre5"] = pre5
    return out


# ---------------------------------------------------------------------------
# 3. Day-Clustered Inference Helpers (Exact Influence-Function SEs)
# ---------------------------------------------------------------------------

def day_clustered_mean(day_ids: np.ndarray, vals: np.ndarray) -> dict[str, float]:
    """Event-weighted mean and exact day-clustered SE / t-stat / p-value."""
    ok = np.isfinite(vals)
    d = day_ids[ok]
    v = vals[ok]
    n_ev = len(v)
    if n_ev < 5:
        return {"n_events": n_ev, "n_days": 0, "mean": float("nan"), "se": float("nan"), "t": float("nan"), "p": float("nan")}
    mu = float(np.mean(v))
    uniq, inv = np.unique(d, return_inverse=True)
    G = len(uniq)
    if G < 5:
        return {"n_events": n_ev, "n_days": G, "mean": mu, "se": float("nan"), "t": float("nan"), "p": float("nan")}
    sums = np.bincount(inv, weights=v, minlength=G)
    cnts = np.bincount(inv, minlength=G).astype(np.float64)
    u = sums - mu * cnts
    se = math.sqrt((G / (G - 1.0)) * float(np.sum(u * u))) / float(n_ev)
    t_val = mu / se if se > 1e-12 else float("nan")
    p_val = float(2.0 * sp_stats.norm.sf(abs(t_val))) if np.isfinite(t_val) else float("nan")
    return {"n_events": int(n_ev), "n_days": int(G), "mean": mu, "se": se, "t": t_val, "p": p_val}


def day_clustered_diff(
    day_a: np.ndarray,
    val_a: np.ndarray,
    day_b: np.ndarray,
    val_b: np.ndarray,
) -> dict[str, float]:
    """Difference `mean(A) - mean(B)` with exact day-clustered SE accounting for same-day covariance."""
    ok_a = np.isfinite(val_a)
    ok_b = np.isfinite(val_b)
    da, va = day_a[ok_a], val_a[ok_a]
    db, vb = day_b[ok_b], val_b[ok_b]
    na, nb = len(va), len(vb)
    if na < 5 or nb < 5:
        return {
            "n_a": na, "n_b": nb, "n_days": 0,
            "mean_a": float(np.mean(va)) if na else float("nan"),
            "mean_b": float(np.mean(vb)) if nb else float("nan"),
            "diff": float("nan"), "se": float("nan"), "t": float("nan"), "p": float("nan"),
        }
    mu_a = float(np.mean(va))
    mu_b = float(np.mean(vb))
    diff = mu_a - mu_b
    all_days = np.union1d(da, db)
    G = len(all_days)
    if G < 5:
        return {"n_a": na, "n_b": nb, "n_days": G, "mean_a": mu_a, "mean_b": mu_b, "diff": diff, "se": float("nan"), "t": float("nan"), "p": float("nan")}
    ia = np.searchsorted(all_days, da)
    ib = np.searchsorted(all_days, db)
    sa = np.bincount(ia, weights=va, minlength=G)
    ca = np.bincount(ia, minlength=G).astype(np.float64)
    sb = np.bincount(ib, weights=vb, minlength=G)
    cb = np.bincount(ib, minlength=G).astype(np.float64)
    ua = (sa - mu_a * ca) / float(na)
    ub = (sb - mu_b * cb) / float(nb)
    ud = ua - ub
    se = math.sqrt((G / (G - 1.0)) * float(np.sum(ud * ud)))
    t_val = diff / se if se > 1e-12 else float("nan")
    p_val = float(2.0 * sp_stats.norm.sf(abs(t_val))) if np.isfinite(t_val) else float("nan")
    return {
        "n_a": int(na), "n_b": int(nb), "n_days": int(G),
        "mean_a": mu_a, "mean_b": mu_b, "diff": diff, "se": se, "t": t_val, "p": p_val,
    }


# ---------------------------------------------------------------------------
# 4. Causal Daily Leader + Matched-Random + Limit-Up Price Table (<= t-1)
# ---------------------------------------------------------------------------

def build_causal_event_study_spec(panel_nob: pl.DataFrame) -> dict[dt.date, dict[str, Any]]:
    """Build strictly causal (`<= t-1` close) daily leader sets, 1-to-1 liquidity-matched random peers,
    common non-leader follower pool `F_{g,t}`, liquidity quintiles, and day-`t` limit-up prices."""
    assert_max_date_le_2024(panel_nob, "dr10b_panel_nob")
    df = panel_nob.sort(["symbol", "date"]).with_columns(
        (pl.col("adj_close") / pl.col("adj_close").shift(20).over("symbol") - 1.0).alias("ret20_c"),
        (
            pl.col("amount").rolling_mean(window_size=5, min_samples=3).over("symbol")
            / pl.col("amount").rolling_mean(window_size=60, min_samples=20).over("symbol")
        ).alias("amt_surge_c"),
        pl.col("st_proxy").fill_null(False).alias("_st"),
    )
    # Compute exact causal limit-up streak matching DR10 / decision_v2.at_limit
    sym_arr = df["symbol"].to_list()
    date_arr = df["date"].to_list()
    cl_arr = df["close"].to_numpy().astype(np.float64)
    ref_arr = df["reference_close"].to_numpy().astype(np.float64)
    amt_arr = df["amount"].to_numpy().astype(np.float64)
    susp_arr = df["suspect_action"].fill_null(False).to_numpy()
    lim_flag = compute_causal_limit_up_flag(np.array(sym_arr, dtype=object), date_arr, cl_arr, ref_arr, amt_arr, susp_arr)

    n_rows = len(sym_arr)
    streak = np.zeros(n_rows, dtype=np.int16)
    cur_sym = ""
    cur_s = 0
    for i in range(n_rows):
        s_i = sym_arr[i]
        if s_i != cur_sym:
            cur_sym = s_i
            cur_s = 0
        if lim_flag[i]:
            cur_s += 1
        else:
            cur_s = 0
        streak[i] = cur_s

    df = df.with_columns(pl.Series("lim_streak", streak))

    # Build day-`t` reference_close lookup (strictly causal: prev_close adjusted for today's ex-div factor)
    ref_by_day: dict[dt.date, dict[str, float]] = {}
    for grp in df.select("date", "symbol", "reference_close").filter(
        pl.col("reference_close").is_finite() & (pl.col("reference_close") > 0.0)
    ).partition_by("date"):
        d_t = grp["date"][0]
        ref_by_day[d_t] = dict(zip(grp["symbol"].to_list(), grp["reference_close"].to_list()))

    cal_dates = sorted(df["date"].unique().to_list())
    next_day_map = {cal_dates[i]: cal_dates[i + 1] for i in range(len(cal_dates) - 1)}

    rng = np.random.default_rng(SEED_DR10B)
    daily_spec: dict[dt.date, dict[str, Any]] = {}

    for grp in df.partition_by("date"):
        snap_d = grp["date"][0]
        if snap_d not in next_day_map:
            continue
        target_d = next_day_map[snap_d]
        if target_d > MAX_ALLOWED_DATE:
            continue

        valid = grp.filter(
            pl.col("sw_l1").is_not_null()
            & pl.col("size_proxy").is_finite()
            & (pl.col("size_proxy") > 0.0)
            & pl.col("amount").is_finite()
            & (pl.col("amount") > 0.0)
        )
        if len(valid) < 100:
            continue

        syms = valid["symbol"].to_list()
        sws = valid["sw_l1"].to_list()
        sps = valid["size_proxy"].to_numpy().astype(np.float64)
        amts = valid["amount"].to_numpy().astype(np.float64)
        r20s = valid["ret20_c"].to_numpy().astype(np.float64)
        surges = valid["amt_surge_c"].to_numpy().astype(np.float64)
        strs = valid["lim_streak"].to_numpy().astype(np.int32)
        bses = valid["is_bse"].fill_null(False).to_numpy()
        sts = valid["_st"].to_numpy()

        # Market-wide causal liquidity quintile Q1..Q5 (0..4)
        n_v = len(syms)
        order_sp = np.argsort(sps, kind="mergesort")
        q_arr = np.empty(n_v, dtype=np.int8)
        q_arr[order_sp] = np.minimum(4, (np.arange(n_v) * 5) // n_v)
        liq_quintile = {syms[i]: int(q_arr[i]) for i in range(n_v)}
        bse_map = {syms[i]: bool(bses[i]) for i in range(n_v)}
        st_map = {syms[i]: bool(sts[i]) for i in range(n_v)}

        # Market-wide Space Board (longest streak >= 2, tie-broken by amount)
        sb_cands = np.where(strs >= 2)[0]
        space_board: dict[str, Any] | None = None
        if len(sb_cands) > 0:
            best_sb = max(sb_cands.tolist(), key=lambda idx: (int(strs[idx]), float(amts[idx])))
            space_board = {
                "symbol": syms[best_sb],
                "sw_l1": str(sws[best_sb]),
                "streak": int(strs[best_sb]),
            }

        by_sw: dict[str, list[int]] = {}
        for i, g in enumerate(sws):
            if g is not None and g != "":
                by_sw.setdefault(str(g), []).append(i)

        ref_t = ref_by_day.get(target_d, {})
        lim_px_t: dict[str, float] = {}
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

            ok_hot = np.isfinite(g_r20) & np.isfinite(g_srg)
            if int(ok_hot.sum()) < 6:
                continue
            hot_pool = np.where(ok_hot)[0]
            rk_r20 = np.argsort(np.argsort(g_r20[hot_pool], kind="mergesort"), kind="mergesort").astype(np.float64)
            rk_srg = np.argsort(np.argsort(g_srg[hot_pool], kind="mergesort"), kind="mergesort").astype(np.float64)
            comp = rk_r20 + rk_srg
            hot_order = sorted(
                range(len(hot_pool)),
                key=lambda k: (float(comp[k]), float(g_amt[hot_pool[k]])),
                reverse=True,
            )
            hot3_loc = [int(hot_pool[k]) for k in hot_order[:3]]
            hot3_syms = [syms[int(arr_i[loc])] for loc in hot3_loc]

            lim_pool = np.where(g_str >= 1)[0]
            if len(lim_pool) > 0:
                lim_order = sorted(lim_pool.tolist(), key=lambda loc: (int(g_str[loc]), float(g_amt[loc])), reverse=True)
                lim3_loc = lim_order[:3]
                lim3_syms = [syms[int(arr_i[loc])] for loc in lim3_loc]
            else:
                lim3_loc = []
                lim3_syms = []

            leader_union_loc = sorted(set(hot3_loc) | set(lim3_loc))
            sb_sym_g = space_board["symbol"] if (space_board is not None and space_board["sw_l1"] == g) else None
            excl_for_match = set(leader_union_loc)
            if sb_sym_g is not None:
                for loc in range(len(arr_i)):
                    if syms[int(arr_i[loc])] == sb_sym_g:
                        excl_for_match.add(loc)

            # 1-to-1 liquidity-matched random peer for each unique leader in HOT3 U LIMIT3
            used_m: set[int] = set()
            matched_all_loc: list[int] = []
            matched_hot_loc: list[int] = []
            matched_lim_loc: list[int] = []
            hot_set = set(hot3_loc)
            lim_set = set(lim3_loc)

            for l_loc in leader_union_loc:
                tgt_sp = g_sp[l_loc]
                cands = [loc for loc in range(len(arr_i)) if loc not in excl_for_match and loc not in used_m]
                cands.sort(key=lambda loc: abs(float(g_sp[loc]) - float(tgt_sp)))
                near = cands[: min(6, len(cands))]
                if near:
                    pick = int(near[int(rng.integers(0, len(near)))])
                    used_m.add(pick)
                    matched_all_loc.append(pick)
                    if l_loc in hot_set:
                        matched_hot_loc.append(pick)
                    if l_loc in lim_set:
                        matched_lim_loc.append(pick)

            all_excl = excl_for_match | used_m
            follower_syms = [syms[int(arr_i[loc])] for loc in range(len(arr_i)) if loc not in all_excl]
            if len(follower_syms) < 3:
                continue

            matched_all_syms = [syms[int(arr_i[loc])] for loc in matched_all_loc]
            matched_hot_syms = [syms[int(arr_i[loc])] for loc in matched_hot_loc]
            matched_lim_syms = [syms[int(arr_i[loc])] for loc in matched_lim_loc]
            hl_syms = [syms[int(arr_i[loc])] for loc in leader_union_loc]

            # Precompute exact day-`target_d` limit-up prices for all event-candidate symbols
            cand_ev_syms = set(hl_syms) | set(matched_all_syms)
            if sb_sym_g is not None:
                cand_ev_syms.add(sb_sym_g)
            for s_ev in cand_ev_syms:
                if s_ev not in lim_px_t and s_ev in ref_t:
                    lim_px_t[s_ev] = compute_limit_up_price(s_ev, target_d, float(ref_t[s_ev]), st_map.get(s_ev, False))

            sectors[g] = {
                "HOT3": hot3_syms,
                "LIMIT3": lim3_syms,
                "HOT3_OR_LIMIT3": hl_syms,
                "MATCHED_RAND": matched_all_syms,
                "MATCHED_RAND_HOT3": matched_hot_syms,
                "MATCHED_RAND_LIMIT3": matched_lim_syms,
                "followers": follower_syms,
            }

        if space_board is not None:
            s_sb = space_board["symbol"]
            if s_sb not in lim_px_t and s_sb in ref_t:
                lim_px_t[s_sb] = compute_limit_up_price(s_sb, target_d, float(ref_t[s_sb]), st_map.get(s_sb, False))

        if sectors:
            daily_spec[target_d] = {
                "sectors": sectors,
                "liq_quintile": liq_quintile,
                "bse_map": bse_map,
                "space_board": space_board,
                "lim_px": lim_px_t,
            }
    return daily_spec


def _wait_for_ram_headroom(
    label: str,
    *,
    min_free_ram_gib: float = MIN_FREE_RAM_GIB,
    max_tree_rss_gib: float = MAX_TREE_RSS_GIB,
    max_wait_s: float = 1200.0,
) -> dict[str, Any]:
    gc.collect()
    waited = 0.0
    announced = False
    while True:
        rss = tree_rss_gib()
        if rss > max_tree_rss_gib:
            raise MemoryError(f"RSS cap exceeded ({label}): {rss:.2f} > {max_tree_rss_gib:.1f} GiB")
        avail = available_ram_gib()
        if avail >= min_free_ram_gib or waited >= max_wait_s:
            return check_memory_headroom(label, max_tree_rss_gib=max_tree_rss_gib, min_free_ram_gib=min_free_ram_gib)
        if not announced:
            print(f"[DR10b] Waiting for RAM headroom ({label}): free={avail:.2f} < {min_free_ram_gib:.1f} GiB (own RSS={rss:.2f} GiB)...", flush=True)
            announced = True
        time.sleep(15.0)
        waited += 15.0
        gc.collect()


def _build_opening_returns_table(panel_nob: pl.DataFrame) -> list[dict[str, Any]]:
    df = (
        panel_nob.filter(
            pl.col("ret1").is_finite() & (pl.col("amount") > 0.0) & (~pl.col("suspect_action").fill_null(False))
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
                "variant": "DR10b Sample Universe EW",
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


# ---------------------------------------------------------------------------
# 5. Main Runner (60-Month 1m Streaming + Event Study + All 3 Controls + Splits)
# ---------------------------------------------------------------------------

def main() -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    cache_dir = RESULTS_DIR / "_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    prereg_sha = sha256_file(PREREG_PATH)
    print(f"[DR10b] PREREG sha256: {prereg_sha}", flush=True)

    _wait_for_ram_headroom("dr10b_start")

    panel = load_truncated_panel(
        use_cache=True,
        columns=[
            "date", "day_id", "symbol", "close", "adj_close", "reference_close",
            "amount", "size_proxy", "ret1", "is_bse", "sw_l1", "st_proxy", "suspect_action",
        ],
    )
    assert_max_date_le_2024(panel, "dr10b_panel")
    panel_nob = panel.filter(~is_b_share_expr("symbol"))
    del panel
    gc.collect()

    opening_ret_rows = _build_opening_returns_table(panel_nob)
    print("[DR10b] Building strictly causal daily leader, matched-random & limit-price specs...", flush=True)
    daily_spec = build_causal_event_study_spec(panel_nob)
    del panel_nob
    gc.collect()
    _wait_for_ram_headroom("dr10b_after_spec")
    print(f"[DR10b] Built causal event specs for {len(daily_spec)} trading days.", flush=True)

    years = (2020, 2021, 2022, 2023, 2024)
    minute_files = filter_minute_files_le_2024(years=years)
    year_to_file = dict(zip(years, minute_files))
    months = [(y, m) for y in years for m in range(1, 13)]

    all_events: list[dict[str, Any]] = []
    # Monthly circular-shift null accumulators: list of {ym, era, groups: {grp: {ev: {h5_sum_vec, h5_cnt_vec, ...}}}}
    null_months: list[dict[str, Any]] = []

    for yr, mo in months:
        cache_path = cache_dir / f"m_{yr}_{mo:02d}.json"
        if cache_path.exists():
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            all_events.extend(cached["events"])
            if cached["null_month"] is not None:
                null_months.append(cached["null_month"])
            continue

        _wait_for_ram_headroom(f"dr10b_pre_{yr}_{mo:02d}")
        t_m0 = time.perf_counter()
        rng_null = np.random.default_rng(SEED_DR10B + 7777 + yr * 100 + mo)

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
                & (pl.col("high") > 0.0)
                & (pl.col("low") > 0.0)
                & (pl.col("close") > 0.0)
                & (pl.col("volume") > 0.0)
                & (pl.col("amount") > 0.0)
            )
            .select("ts", "symbol", "open", "high", "low", "close")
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
            .with_columns(
                pl.when(pl.col("minute") <= 690)
                .then((pl.col("minute") - 571).cast(pl.Int32))
                .otherwise((N_MORNING_1M + (pl.col("minute") - 781)).cast(pl.Int32))
                .alias("m_idx")
            )
            .select("symbol", "date", "m_idx", "open", "high", "low", "close")
            .collect(engine="streaming")
        )
        assert_max_date_le_2024(raw_1m, f"dr10b_1m_{yr}_{mo:02d}", "date")
        if len(raw_1m) == 0:
            cache_path.write_text(json.dumps({"events": [], "null_month": None}), encoding="utf-8")
            continue

        month_dates = sorted(raw_1m["date"].unique().to_list())
        n_days = len(month_dates)
        if n_days < 5:
            cache_path.write_text(json.dumps({"events": [], "null_month": None}), encoding="utf-8")
            continue
        date_to_didx = {d: idx for idx, d in enumerate(month_dates)}
        T_m = n_days * N_BARS_1M_DAY

        month_syms = sorted(raw_1m["symbol"].unique().to_list())
        sym_to_col = {s: idx for idx, s in enumerate(month_syms)}
        N_m = len(month_syms)

        # Compact float32 OHLC + bool valid mask (~350 MB peak per month)
        O = np.full((T_m, N_m), np.nan, dtype=np.float32)
        H = np.full((T_m, N_m), np.nan, dtype=np.float32)
        L = np.full((T_m, N_m), np.nan, dtype=np.float32)
        C = np.full((T_m, N_m), np.nan, dtype=np.float32)
        V_ok = np.zeros((T_m, N_m), dtype=bool)

        d_arr = raw_1m["date"].to_list()
        m_arr = raw_1m["m_idx"].to_numpy().astype(np.int32)
        s_arr = raw_1m["symbol"].to_list()
        row_idx = np.fromiter((date_to_didx[dv] for dv in d_arr), dtype=np.int32, count=len(d_arr)) * N_BARS_1M_DAY + m_arr
        col_idx = np.fromiter((sym_to_col[sv] for sv in s_arr), dtype=np.int32, count=len(s_arr))

        O[row_idx, col_idx] = raw_1m["open"].to_numpy().astype(np.float32)
        H[row_idx, col_idx] = raw_1m["high"].to_numpy().astype(np.float32)
        L[row_idx, col_idx] = raw_1m["low"].to_numpy().astype(np.float32)
        C[row_idx, col_idx] = raw_1m["close"].to_numpy().astype(np.float32)
        V_ok[row_idx, col_idx] = True
        del raw_1m, d_arr, m_arr, s_arr, row_idx, col_idx

        # Vectorised 1-minute within-session log returns (float32, zero interpolation)
        R3 = np.full((n_days, N_BARS_1M_DAY, N_m), np.nan, dtype=np.float32)
        O3 = O.reshape(n_days, N_BARS_1M_DAY, N_m)
        C3 = C.reshape(n_days, N_BARS_1M_DAY, N_m)
        V3 = V_ok.reshape(n_days, N_BARS_1M_DAY, N_m)
        with np.errstate(divide="ignore", invalid="ignore"):
            R3[:, 0, :] = np.where(V3[:, 0, :], np.log(C3[:, 0, :] / O3[:, 0, :]), np.nan)
            R3[:, N_MORNING_1M, :] = np.where(
                V3[:, N_MORNING_1M, :], np.log(C3[:, N_MORNING_1M, :] / O3[:, N_MORNING_1M, :]), np.nan
            )
            ok_am = V3[:, 1:N_MORNING_1M, :] & V3[:, 0 : N_MORNING_1M - 1, :]
            R3[:, 1:N_MORNING_1M, :] = np.where(ok_am, np.log(C3[:, 1:N_MORNING_1M, :] / C3[:, 0 : N_MORNING_1M - 1, :]), np.nan)
            ok_pm = V3[:, N_MORNING_1M + 1 :, :] & V3[:, N_MORNING_1M:-1, :]
            R3[:, N_MORNING_1M + 1 :, :] = np.where(ok_pm, np.log(C3[:, N_MORNING_1M + 1 :, :] / C3[:, N_MORNING_1M:-1, :]), np.nan)
        R_1m = R3.reshape(T_m, N_m)
        del ok_am, ok_pm

        # Equal-weighted market 1m return (float64)
        v_r = np.isfinite(R_1m)
        cnt_m = v_r.sum(axis=1)
        sum_m = np.where(v_r, R_1m, 0.0).sum(axis=1, dtype=np.float64)
        mkt_1m = np.where(cnt_m >= 50, sum_m / np.maximum(cnt_m, 1), np.nan)
        del v_r, cnt_m, sum_m

        # Collect all sectors active in this month
        month_secs: set[str] = set()
        for cur_d in month_dates:
            if cur_d in daily_spec:
                month_secs.update(daily_spec[cur_d]["sectors"].keys())

        # Build sector-follower 1m return series (full, exBSE, Q1..Q5)
        sec_r_full: dict[str, np.ndarray] = {g: np.full(T_m, np.nan, dtype=np.float64) for g in month_secs}
        sec_r_exbse: dict[str, np.ndarray] = {g: np.full(T_m, np.nan, dtype=np.float64) for g in month_secs}
        sec_r_q: dict[str, list[np.ndarray]] = {g: [np.full(T_m, np.nan, dtype=np.float64) for _ in range(5)] for g in month_secs}

        for d_idx, cur_d in enumerate(month_dates):
            spec = daily_spec.get(cur_d)
            if spec is None:
                continue
            t_s = d_idx * N_BARS_1M_DAY
            t_e = t_s + N_BARS_1M_DAY
            R_day = R_1m[t_s:t_e]  # (235, N_m)
            liq_q = spec["liq_quintile"]
            bse_m = spec["bse_map"]

            for g, ginfo in spec["sectors"].items():
                f_syms = [s for s in ginfo["followers"] if s in sym_to_col]
                if len(f_syms) < 3:
                    continue
                f_cols = np.array([sym_to_col[s] for s in f_syms], dtype=np.int32)
                Rf = R_day[:, f_cols]  # (235, nf)
                vf = np.isfinite(Rf)
                cf = vf.sum(axis=1)
                sf = np.where(vf, Rf, 0.0).sum(axis=1, dtype=np.float64)
                sec_r_full[g][t_s:t_e] = np.where(cf >= 2, sf / np.maximum(cf, 1), np.nan)

                exb_mask = np.array([not bse_m.get(s, False) for s in f_syms], dtype=bool)
                if int(exb_mask.sum()) >= 2:
                    Rfb = Rf[:, exb_mask]
                    vfb = np.isfinite(Rfb)
                    cfb = vfb.sum(axis=1)
                    sfb = np.where(vfb, Rfb, 0.0).sum(axis=1, dtype=np.float64)
                    sec_r_exbse[g][t_s:t_e] = np.where(cfb >= 2, sfb / np.maximum(cfb, 1), np.nan)

                q_codes = np.array([liq_q.get(s, -1) for s in f_syms], dtype=np.int8)
                for qk in range(5):
                    qm = q_codes == qk
                    if int(qm.sum()) >= 1:
                        Rq = Rf[:, qm]
                        vq = np.isfinite(Rq)
                        cq = vq.sum(axis=1)
                        sq = np.where(vq, Rq, 0.0).sum(axis=1, dtype=np.float64)
                        sec_r_q[g][qk][t_s:t_e] = np.where(cq >= 1, sq / np.maximum(cq, 1), np.nan)

        del R_1m, R3
        gc.collect()

        # Own-lag residualization per sector (and Q1..Q5, exBSE) + Market AR(1..5)
        e_mkt = residualize_1m_market_ar(mkt_1m, n_days)
        car_mkt = precompute_car_matrix(e_mkt, n_days)

        e_sec_full: dict[str, np.ndarray] = {}
        car_sec_full: dict[str, dict[str, np.ndarray]] = {}
        car_sec_exbse: dict[str, dict[str, np.ndarray]] = {}
        car_sec_q: dict[str, list[dict[str, np.ndarray]]] = {}

        for g in month_secs:
            ef = residualize_1m_sector_series(sec_r_full[g], mkt_1m, n_days)
            e_sec_full[g] = ef
            car_sec_full[g] = precompute_car_matrix(ef, n_days)
            eb = residualize_1m_sector_series(sec_r_exbse[g], mkt_1m, n_days)
            car_sec_exbse[g] = precompute_car_matrix(eb, n_days)
            car_sec_q[g] = [
                precompute_car_matrix(residualize_1m_sector_series(sec_r_q[g][qk], mkt_1m, n_days), n_days)
                for qk in range(5)
            ]

        # Detect events for all candidate leader & matched-random stocks across days in this month
        # Track leader event timestamps per (g, ev_type) to build exact non-event-day TOD control!
        leader_ev_days_by_sec: dict[tuple[str, str], np.ndarray] = {}
        raw_month_ev: list[tuple[str, str, int, int, str, str]] = []  # (group, ev_type, d_idx, m_idx, sector, sym)
        sb_mkt_ev_days: dict[str, np.ndarray] = {et: np.zeros((n_days, N_BARS_1M_DAY), dtype=bool) for et in EVENT_TYPES}

        for d_idx, cur_d in enumerate(month_dates):
            spec = daily_spec.get(cur_d)
            if spec is None:
                continue
            t_s = d_idx * N_BARS_1M_DAY
            t_e = t_s + N_BARS_1M_DAY
            lim_px = spec["lim_px"]

            # Cache per-symbol event detection on day cur_d so shared HOT3/LIMIT3 members run once
            sym_ev_cache: dict[str, list[tuple[str, int]]] = {}

            def _get_evs(sym: str) -> list[tuple[str, int]]:
                if sym in sym_ev_cache:
                    return sym_ev_cache[sym]
                c_idx = sym_to_col.get(sym, None)
                if c_idx is None:
                    sym_ev_cache[sym] = []
                    return []
                evs = detect_1m_events_single_stock(
                    O[t_s:t_e, c_idx],
                    H[t_s:t_e, c_idx],
                    L[t_s:t_e, c_idx],
                    C[t_s:t_e, c_idx],
                    V_ok[t_s:t_e, c_idx],
                    float(lim_px.get(sym, np.nan)),
                )
                sym_ev_cache[sym] = evs
                return evs

            for g, ginfo in spec["sectors"].items():
                # Leaders & Matched-Random groups
                for grp_name in ("HOT3_OR_LIMIT3", "HOT3", "LIMIT3", "MATCHED_RAND", "MATCHED_RAND_HOT3", "MATCHED_RAND_LIMIT3"):
                    for sym in ginfo[grp_name]:
                        for et, m_i in _get_evs(sym):
                            raw_month_ev.append((grp_name, et, d_idx, m_i, g, sym))
                            if grp_name == "HOT3_OR_LIMIT3":
                                key = (g, et)
                                if key not in leader_ev_days_by_sec:
                                    leader_ev_days_by_sec[key] = np.zeros((n_days, N_BARS_1M_DAY), dtype=bool)
                                lo_w = max(0, m_i - 30)
                                hi_w = min(N_BARS_1M_DAY, m_i + 31)
                                leader_ev_days_by_sec[key][d_idx, lo_w:hi_w] = True

            # Space-Board events (both same-sector & market-wide!)
            sb = spec["space_board"]
            if sb is not None:
                sb_sym = sb["symbol"]
                sb_g = sb["sw_l1"]
                for et, m_i in _get_evs(sb_sym):
                    if sb_g in car_sec_full:
                        raw_month_ev.append(("SPACE_BOARD_SEC", et, d_idx, m_i, sb_g, sb_sym))
                    raw_month_ev.append(("SPACE_BOARD_MKT", et, d_idx, m_i, "__MKT__", sb_sym))
                    lo_w = max(0, m_i - 30)
                    hi_w = min(N_BARS_1M_DAY, m_i + 31)
                    sb_mkt_ev_days[et][d_idx, lo_w:hi_w] = True

        del O, H, L, C, V_ok, O3, C3, V3
        gc.collect()

        # Build event records with exact CAR(+1,+3,+5,+15,+30), pre5, TOD control, Q1..Q5, exBSE
        month_events: list[dict[str, Any]] = []
        era_m = "discovery" if yr <= 2021 else "replication"
        # Group event indices for fast circular-shift null evaluation
        null_ev_buckets: dict[tuple[str, str], list[tuple[str, int, int]]] = {}

        for grp_name, et, d_idx, m_i, g, sym in raw_month_ev:
            cur_d = month_dates[d_idx]
            is_mkt_grp = grp_name == "SPACE_BOARD_MKT"
            car_src = car_mkt if is_mkt_grp else car_sec_full[g]

            rec: dict[str, Any] = {
                "date": cur_d.isoformat(),
                "year": yr,
                "era": era_m,
                "in_ep_2024_09_11": bool(EX_EPISODE_START <= cur_d <= EX_EPISODE_END),
                "group": grp_name,
                "event": et,
                "sector": g,
                "m_idx": int(m_i),
                "first30": bool(m_i < 30),
                "pre5": float(car_src["pre5"][d_idx, m_i]),
            }

            # Non-event days mask for exact time-of-day matching control (`TOD_CTRL`)
            if is_mkt_grp:
                non_ev_mask = ~sb_mkt_ev_days[et][:, m_i]
            else:
                ev_mask_g = leader_ev_days_by_sec.get((g, et))
                non_ev_mask = (~ev_mask_g[:, m_i]) if ev_mask_g is not None else np.ones(n_days, dtype=bool)
            non_ev_mask = non_ev_mask.copy()
            non_ev_mask[d_idx] = False

            for h in HORIZONS:
                hk = f"h{h}"
                val = float(car_src[hk][d_idx, m_i])
                rec[hk] = val
                tod_vals = car_src[hk][non_ev_mask, m_i]
                tod_ok = tod_vals[np.isfinite(tod_vals)]
                rec[f"tod_{hk}"] = float(np.mean(tod_ok)) if len(tod_ok) >= 3 else float("nan")

            if not is_mkt_grp:
                rec["exbse_h5"] = float(car_sec_exbse[g]["h5"][d_idx, m_i])
                for qk in range(5):
                    rec[f"q{qk+1}_h5"] = float(car_sec_q[g][qk]["h5"][d_idx, m_i])
            else:
                rec["exbse_h5"] = rec["h5"]
                for qk in range(5):
                    rec[f"q{qk+1}_h5"] = float("nan")

            month_events.append(rec)
            null_ev_buckets.setdefault((grp_name, et), []).append((g, d_idx, m_i))

        # Circular-shift null (B = 200 replicates per month, preserving intraday structure)
        # Shift each sector's monthly residual series `e_sec_full[g]` (and `e_mkt`) by >= 1 full day (235 bars)
        null_month_obj: dict[str, Any] | None = None
        if n_days >= 5 and null_ev_buckets:
            # Pre-allocate sums & counts per (group, ev_type, h) across B replicates
            null_sums: dict[str, dict[str, dict[str, np.ndarray]]] = {}
            null_cnts: dict[str, dict[str, dict[str, np.ndarray]]] = {}
            for (gn, et) in null_ev_buckets:
                null_sums.setdefault(gn, {})[et] = {f"h{h}": np.zeros(N_CIRC_NULL, dtype=np.float64) for h in HORIZONS}
                null_cnts.setdefault(gn, {})[et] = {f"h{h}": np.zeros(N_CIRC_NULL, dtype=np.int32) for h in HORIZONS}

            # Pre-group event coordinates by sector as NumPy int32 arrays for vectorized C-speed lookup
            ev_by_sec_bucket: dict[str, list[tuple[str, str, np.ndarray, np.ndarray]]] = {}
            for (gn, et), ev_list in null_ev_buckets.items():
                tmp_g: dict[str, tuple[list[int], list[int]]] = {}
                for (g, d_idx, m_i) in ev_list:
                    ds_l, ms_l = tmp_g.setdefault(g, ([], []))
                    ds_l.append(d_idx)
                    ms_l.append(m_i)
                for g, (ds_l, ms_l) in tmp_g.items():
                    ev_by_sec_bucket.setdefault(g, []).append(
                        (gn, et, np.array(ds_l, dtype=np.int32), np.array(ms_l, dtype=np.int32))
                    )

            for g, bkt_list in ev_by_sec_bucket.items():
                e_vec = e_mkt if g == "__MKT__" else e_sec_full[g]
                for b in range(N_CIRC_NULL):
                    sh = int(rng_null.integers(N_BARS_1M_DAY, max(N_BARS_1M_DAY + 1, T_m - N_BARS_1M_DAY)))
                    car_sh_g = precompute_car_matrix(np.roll(e_vec, sh), n_days)
                    for gn, et, d_a, m_a in bkt_list:
                        for h in HORIZONS:
                            hk = f"h{h}"
                            vals = car_sh_g[hk][d_a, m_a]
                            ok_v = np.isfinite(vals)
                            if np.any(ok_v):
                                null_sums[gn][et][hk][b] += float(vals[ok_v].sum())
                                null_cnts[gn][et][hk][b] += int(ok_v.sum())

            null_month_obj = {
                "ym": f"{yr}-{mo:02d}",
                "year": yr,
                "era": era_m,
                "sums": {gn: {et: {hk: arr.tolist() for hk, arr in hd.items()} for et, hd in ed.items()} for gn, ed in null_sums.items()},
                "cnts": {gn: {et: {hk: arr.tolist() for hk, arr in hd.items()} for et, hd in ed.items()} for gn, ed in null_cnts.items()},
            }

        cache_path.write_text(
            json.dumps({"events": month_events, "null_month": null_month_obj}),
            encoding="utf-8",
        )
        all_events.extend(month_events)
        if null_month_obj is not None:
            null_months.append(null_month_obj)

        del sec_r_full, sec_r_exbse, sec_r_q, e_sec_full, car_sec_full, car_sec_exbse, car_sec_q, e_mkt, car_mkt
        gc.collect()
        if mo in (6, 12):
            mem = _wait_for_ram_headroom(f"dr10b_{yr}_{mo:02d}")
            print(
                f"[DR10b] Done {yr}-{mo:02d} ({time.perf_counter()-t_m0:.1f}s) | events_cum={len(all_events)} | RSS={mem['tree_rss_gib']:.2f} GiB, Free={mem['available_ram_gib']:.2f} GiB",
                flush=True,
            )

    # ------------------------------------------------------------------
    # 6. Aggregate & Analyze Event Study Across Discovery & Replication
    # ------------------------------------------------------------------
    df_ev = pd.DataFrame(all_events)
    df_ev.to_parquet(RESULTS_DIR / "dr10b_events.parquet", index=False)
    print(f"[DR10b] Total events collected across 2020-2024: {len(df_ev)}", flush=True)

    # Helper to pool circular-shift null across an era for (group, event, horizon)
    def _circ_null_stats(era_filter: str, grp_name: str, et: str, hk: str, obs_mean: float) -> dict[str, float]:
        s_vec = np.zeros(N_CIRC_NULL, dtype=np.float64)
        c_vec = np.zeros(N_CIRC_NULL, dtype=np.int64)
        for nm_obj in null_months:
            if nm_obj["era"] != era_filter:
                continue
            gd = nm_obj["sums"].get(grp_name, {}).get(et, None)
            if gd is None:
                continue
            s_vec += np.array(gd[hk], dtype=np.float64)
            c_vec += np.array(nm_obj["cnts"][grp_name][et][hk], dtype=np.int64)
        if np.all(c_vec == 0) or not np.isfinite(obs_mean):
            return {"null_mean": float("nan"), "null_sd": float("nan"), "p_two": float("nan"), "p_dir": float("nan")}
        means = np.where(c_vec > 0, s_vec / np.maximum(c_vec, 1), np.nan)
        p_two = float((1 + np.sum(np.abs(means) >= abs(obs_mean))) / (N_CIRC_NULL + 1))
        # Directional: negative for E2 & E3_DN; positive for E1 & E3_UP
        if et in ("E2", "E3_DN"):
            p_dir = float((1 + np.sum(means <= obs_mean)) / (N_CIRC_NULL + 1))
        else:
            p_dir = float((1 + np.sum(means >= obs_mean)) / (N_CIRC_NULL + 1))
        return {
            "null_mean": float(np.nanmean(means)),
            "null_sd": float(np.nanstd(means, ddof=1)),
            "p_two": p_two,
            "p_dir": p_dir,
        }

    # Map dates to integer IDs for fast day-clustered SEs
    uniq_dates = sorted(df_ev["date"].unique().tolist())
    d_to_int = {d: i for i, d in enumerate(uniq_dates)}
    df_ev["d_int"] = df_ev["date"].map(d_to_int).astype(np.int32)

    def _eval_group_event(sub_df: pd.DataFrame, era_lbl: str, grp_name: str, et: str) -> dict[str, Any]:
        s = sub_df[(sub_df["group"] == grp_name) & (sub_df["event"] == et)]
        d_i = s["d_int"].to_numpy()
        out: dict[str, Any] = {
            "n_raw": int(len(s)),
            "pre5": day_clustered_mean(d_i, s["pre5"].to_numpy(dtype=np.float64)) if len(s) else {"mean": np.nan, "t": np.nan},
        }
        for h in HORIZONS:
            hk = f"h{h}"
            vals = s[hk].to_numpy(dtype=np.float64) if len(s) else np.array([])
            tod_ex = (s[hk] - s[f"tod_{hk}"]).to_numpy(dtype=np.float64) if len(s) else np.array([])
            st_raw = day_clustered_mean(d_i, vals)
            st_tod = day_clustered_mean(d_i, tod_ex)
            c_null = _circ_null_stats(era_lbl, grp_name, et, hk, st_raw["mean"]) if era_lbl in ("discovery", "replication") else {}
            out[hk] = {**st_raw, "tod_excess": st_tod["mean"], "tod_t": st_tod["t"], "tod_p": st_tod["p"], **c_null}
        # ex-BSE at +5m
        out["exbse_h5"] = day_clustered_mean(d_i, s["exbse_h5"].to_numpy(dtype=np.float64)) if len(s) else {"mean": np.nan, "t": np.nan}
        return out

    # Primary comparison: E2 (break) at +5m (Leader vs Matched-Random) across eras, lenses, and years
    def _compare_e2_h5(sub_df: pd.DataFrame, lead_grp: str, ctrl_grp: str, col: str = "h5") -> dict[str, Any]:
        sa = sub_df[(sub_df["group"] == lead_grp) & (sub_df["event"] == "E2")]
        sb = sub_df[(sub_df["group"] == ctrl_grp) & (sub_df["event"] == "E2")]
        cl = day_clustered_diff(
            sa["d_int"].to_numpy(), sa[col].to_numpy(dtype=np.float64),
            sb["d_int"].to_numpy(), sb[col].to_numpy(dtype=np.float64),
        )
        # Also TOD-excess difference
        if col == "h5":
            cl_tod = day_clustered_diff(
                sa["d_int"].to_numpy(), (sa["h5"] - sa["tod_h5"]).to_numpy(dtype=np.float64),
                sb["d_int"].to_numpy(), (sb["h5"] - sb["tod_h5"]).to_numpy(dtype=np.float64),
            )
            cl["tod_diff"] = cl_tod["diff"]
            cl["tod_diff_t"] = cl_tod["t"]
            cl["tod_diff_p"] = cl_tod["p"]
        # Paired daily mean difference (on common days where both have finite E2 +5m)
        da_m = sa.dropna(subset=[col]).groupby("date")[col].mean()
        db_m = sb.dropna(subset=[col]).groupby("date")[col].mean()
        common_d = da_m.index.intersection(db_m.index)
        if len(common_d) >= 15:
            xa = da_m.loc[common_d].to_numpy(dtype=np.float64)
            xb = db_m.loc[common_d].to_numpy(dtype=np.float64)
            nw = newey_west_mean(xa - xb, horizon=5)
            bt = paired_stationary_bootstrap_mean_diff(xa, xb, mean_block=10.0, n_boot=5000, seed=SEED_DR10B)
            cl["paired_days"] = int(len(common_d))
            cl["paired_diff"] = float(nw["mean"])
            cl["paired_hac_t"] = float(nw["t"])
            cl["paired_boot_p"] = float(bt["p_two_sided"])
        else:
            cl["paired_days"] = int(len(common_d))
            cl["paired_diff"] = cl["paired_hac_t"] = cl["paired_boot_p"] = float("nan")
        return cl

    disc_df = df_ev[df_ev["era"] == "discovery"]
    repl_df = df_ev[df_ev["era"] == "replication"]
    repl_exep_df = repl_df[~repl_df["in_ep_2024_09_11"]]

    primary_table: dict[str, dict[str, Any]] = {}
    for key_lbl, sub_d, col_use in [
        ("Replication (2022–2024) — Primary", repl_df, "h5"),
        ("Repl. ex-BSE", repl_df, "exbse_h5"),
        ("Repl. ex-2024-09..11", repl_exep_df, "h5"),
        ("Discovery (2020–2021)", disc_df, "h5"),
        ("2020", df_ev[df_ev["year"] == 2020], "h5"),
        ("2021", df_ev[df_ev["year"] == 2021], "h5"),
        ("2022", df_ev[df_ev["year"] == 2022], "h5"),
        ("2023", df_ev[df_ev["year"] == 2023], "h5"),
        ("2024", df_ev[df_ev["year"] == 2024], "h5"),
    ]:
        primary_table[key_lbl] = {
            "HOT3_OR_LIMIT3": _compare_e2_h5(sub_d, "HOT3_OR_LIMIT3", "MATCHED_RAND", col_use),
            "HOT3": _compare_e2_h5(sub_d, "HOT3", "MATCHED_RAND_HOT3", col_use),
            "LIMIT3": _compare_e2_h5(sub_d, "LIMIT3", "MATCHED_RAND_LIMIT3", col_use),
        }

    # Full event × horizon matrix across Discovery & Replication
    full_matrix: dict[str, dict[str, dict[str, Any]]] = {"discovery": {}, "replication": {}}
    for era_lbl, sub_d in [("discovery", disc_df), ("replication", repl_df)]:
        for gn in LEADER_GROUPS:
            full_matrix[era_lbl][gn] = {}
            for et in EVENT_TYPES:
                full_matrix[era_lbl][gn][et] = _eval_group_event(sub_d, era_lbl, gn, et)

    # Required Splits (on +5m horizon for E1, E2, E3_UP, E3_DN across Discovery & Replication)
    splits: dict[str, Any] = {"discovery": {}, "replication": {}}
    for era_lbl, sub_d in [("discovery", disc_df), ("replication", repl_df)]:
        # Split 1: Follower Liquidity Quintile Q1..Q5 (at +5m)
        q_split: dict[str, dict[str, Any]] = {}
        for gn in ("HOT3_OR_LIMIT3", "HOT3", "LIMIT3", "MATCHED_RAND", "SPACE_BOARD_SEC"):
            q_split[gn] = {}
            for et in EVENT_TYPES:
                s = sub_d[(sub_d["group"] == gn) & (sub_d["event"] == et)]
                d_i = s["d_int"].to_numpy()
                q_split[gn][et] = {
                    f"Q{q}": day_clustered_mean(d_i, s[f"q{q}_h5"].to_numpy(dtype=np.float64)) if len(s) else {"mean": np.nan, "t": np.nan}
                    for q in range(1, 6)
                }
        # Split 2: First 30m (09:31-10:00) vs Rest of Day (10:01-14:55) at +5m
        f30_split: dict[str, dict[str, Any]] = {}
        for gn in ("HOT3_OR_LIMIT3", "HOT3", "LIMIT3", "MATCHED_RAND", "SPACE_BOARD_SEC", "SPACE_BOARD_MKT"):
            f30_split[gn] = {}
            for et in EVENT_TYPES:
                s = sub_d[(sub_d["group"] == gn) & (sub_d["event"] == et)]
                s1 = s[s["first30"]]
                s2 = s[~s["first30"]]
                st1 = day_clustered_mean(s1["d_int"].to_numpy(), s1["h5"].to_numpy(dtype=np.float64)) if len(s1) else {"n_events": 0, "mean": np.nan, "t": np.nan}
                st2 = day_clustered_mean(s2["d_int"].to_numpy(), s2["h5"].to_numpy(dtype=np.float64)) if len(s2) else {"n_events": 0, "mean": np.nan, "t": np.nan}
                df12 = day_clustered_diff(
                    s1["d_int"].to_numpy(), s1["h5"].to_numpy(dtype=np.float64),
                    s2["d_int"].to_numpy(), s2["h5"].to_numpy(dtype=np.float64),
                )
                f30_split[gn][et] = {"first30": st1, "rest": st2, "diff_t": df12["t"]}
        splits[era_lbl] = {"liq_quintiles": q_split, "first30_vs_rest": f30_split}

    # Frozen Primary Verdict Classification (E2 break of HOT3_OR_LIMIT3 at +5m vs MATCHED_RAND on Replication)
    prim_r = primary_table["Replication (2022–2024) — Primary"]["HOT3_OR_LIMIT3"]
    prim_d = primary_table["Discovery (2020–2021)"]["HOT3_OR_LIMIT3"]
    e2_hl_r = full_matrix["replication"]["HOT3_OR_LIMIT3"]["E2"]["h5"]
    e2_hl_d = full_matrix["discovery"]["HOT3_OR_LIMIT3"]["E2"]["h5"]

    if (
        np.isfinite(prim_r["diff"])
        and prim_r["diff"] < 0.0
        and abs(prim_r["t"]) >= 2.0
        and e2_hl_r["tod_excess"] < 0.0
        and abs(e2_hl_r["tod_t"]) >= 2.0
        and e2_hl_r.get("p_dir", 1.0) < 0.05
        and np.isfinite(prim_d["diff"])
        and prim_d["diff"] < 0.0
    ):
        verdict = "LEADER_E2_BREAK_EFFECT"
    elif np.isfinite(prim_r["t"]) and abs(prim_r["t"]) >= 2.0:
        verdict = "REVERSE_OR_UNREPLICATED"
    else:
        verdict = "NULL_OR_INDISTINGUISHABLE"

    elapsed = time.perf_counter() - t0
    check_memory_headroom("dr10b_end")
    rss_now = tree_rss_gib()

    # Save summary JSON
    summary_payload = {
        "test_id": "DR10b",
        "prereg_sha256": prereg_sha,
        "verdict": verdict,
        "n_events_total": int(len(df_ev)),
        "primary_e2_h5": primary_table,
        "full_matrix": full_matrix,
        "splits": splits,
        "elapsed_sec": round(elapsed, 2),
        "rss_gib": round(rss_now, 3),
    }
    (RESULTS_DIR / "dr10b_summary.json").write_text(json.dumps(summary_payload, indent=2, default=str), encoding="utf-8")

    # ------------------------------------------------------------------
    # 7. Write REPORT.md
    # ------------------------------------------------------------------
    def _fm(x: float, d: int = 2) -> str:
        return f"{x:+.{d}f}" if np.isfinite(x) else "—"

    lines = [
        "# DR10b — 1-Minute Leader Event Study Report (E1 Seal / E2 Break / E3 Sharp Move)",
        "",
        f"- **Verdict:** **`{verdict}`** (Frozen primary: Replication `2022–2024` `E2` break `+5m` CAR of `HOT-3 ∪ LIMIT-3` vs `MATCHED_RAND`: **`{_fm(prim_r['mean_a'])} bp`** vs **`{_fm(prim_r['mean_b'])} bp`**, **`Δ = {_fm(prim_r['diff'])} bp`** [`day-clustered t = {_fm(prim_r['t'])}, p = {prim_r['p']:.4f}`; paired-day `Δ = {_fm(prim_r['paired_diff'])} bp, HAC6 t = {_fm(prim_r['paired_hac_t'])}, boot p = {prim_r['paired_boot_p']:.4f}`]; `TOD_CTRL` excess = `{_fm(e2_hl_r['tod_excess'])} bp` [`t = {_fm(e2_hl_r['tod_t'])}`], `CIRC_NULL` `p_dir = {e2_hl_r.get('p_dir', np.nan):.4f}`; Discovery `2020–2021` `Δ = {_fm(prim_d['diff'])} bp` [`t = {_fm(prim_d['t'])}`]).",
        "- **Data discipline:** `2020–2021` is fresh discovery; **`2022–2024` is already spent, so all 2022–2024 replication results are strictly descriptive / candidate-only.** Strictly `date <= 2024-12-31` asserted on every load; B-shares, `09:30` & `14:56–15:00` auction bars, and lunch/overnight transitions excluded; zero interpolation; all leader sets & limit-up prices strictly causal (`<= t-1`).",
        f"- **Pre-registration:** [`PREREG.md`](file:///D:/quant/research_reframe/l7/dr/DR10b/PREREG.md) (`sha256`: `{prereg_sha}`).",
        "",
        "## 1. Opening Returns Context Table (DR10b Sample Universe, Fixed 242-Day / Actual-Yr)",
        "",
        "DR10b is a 1-minute event study (`turnover = —`). Standardized universe context across lenses and calendar years:",
        "",
        format_three_lens_returns_table(opening_ret_rows),
        "",
        "## 2. Frozen Primary Test — `E2` (Limit-Up Break) Response at `+5m` (`HOT-3 ∪ LIMIT-3`, `HOT-3`, `LIMIT-3` vs Matched-Random)",
        "",
        "Values are sector-follower cumulative residual returns `CAR_+5m` in **bps** (`×10⁴`), with exact day-clustered SEs (`t_cl`) and paired-day HAC6/bootstrap checks.",
        "",
        "| Lens / Year | Leader Group | Leader `E2` `+5m` (`N`) | Matched-Rand `E2` `+5m` (`N`) | **`Δ (Leader − Rand)` (`t_cl`, `p_cl`)** | `TOD`-Excess `Δ` (`t_cl`) | Paired-Day `Δ` (`N_d`, `HAC6 t`, `boot p`) |",
        "|---|---|---:|---:|---|---:|---|",
    ]
    for lbl in (
        "Replication (2022–2024) — Primary",
        "Repl. ex-BSE",
        "Repl. ex-2024-09..11",
        "Discovery (2020–2021)",
        "2020", "2021", "2022", "2023", "2024",
    ):
        for lg in ("HOT3_OR_LIMIT3", "HOT3", "LIMIT3"):
            if lbl in ("2020", "2021", "2022", "2023", "2024") and lg != "HOT3_OR_LIMIT3":
                continue
            r = primary_table[lbl][lg]
            tod_s = f"{_fm(r['tod_diff'])} (`t={_fm(r['tod_diff_t'])}`)" if "tod_diff" in r and np.isfinite(r["tod_diff"]) else "—"
            p_str = f"{r['p']:.4f}" if np.isfinite(r["p"]) else "—"
            bp_str = f"{r['paired_boot_p']:.4f}" if np.isfinite(r["paired_boot_p"]) else "—"
            lines.append(
                f"| **{lbl}** | `{lg}` | {_fm(r['mean_a'])} (`{r['n_a']}`) | {_fm(r['mean_b'])} (`{r['n_b']}`) | "
                f"**{_fm(r['diff'])}** (`t={_fm(r['t'])}`, `p={p_str}`) | {tod_s} | "
                f"{_fm(r['paired_diff'])} (`{r['paired_days']}d`, `t={_fm(r['paired_hac_t'])}`, `p={bp_str}`) |"
            )

    lines.extend(
        [
            "",
            "## 3. Event-Response Curves Across All Event Types (`E1`, `E2`, `E3_UP`, `E3_DN`) & Horizons (`+1, +3, +5, +15, +30` Min)",
            "",
            "All values in **bps** (`CAR` of sector followers after market + own-lag removal; `TOD` = excess over same clock-minute non-event days; `p_dir` = directional `B=200` circular-shift null `p`-value).",
            "",
        ]
    )
    for era_lbl, era_title in [("replication", "Replication (2022–2024 — Descriptive / Candidate-Only)"), ("discovery", "Discovery (2020–2021 — Fresh)")]:
        lines.extend(
            [
                f"### 3.{'1' if era_lbl=='replication' else '2'} {era_title}",
                "",
                "| Event | Group | `N` | Pre-5m | `+1m` (`t`) | `+3m` (`t`) | **`+5m` (`t`, `TOD`, `p_dir`)** | `+15m` (`t`) | `+30m` (`t`) |",
                "|---|---|---:|---:|---:|---:|---|---:|---:|",
            ]
        )
        for et in EVENT_TYPES:
            for gn in ("HOT3_OR_LIMIT3", "HOT3", "LIMIT3", "MATCHED_RAND", "SPACE_BOARD_SEC", "SPACE_BOARD_MKT"):
                d = full_matrix[era_lbl][gn][et]
                h1, h3, h5, h15, h30 = d["h1"], d["h3"], d["h5"], d["h15"], d["h30"]
                pdir_s = f"{h5['p_dir']:.4f}" if np.isfinite(h5.get("p_dir", np.nan)) else "—"
                lines.append(
                    f"| **{et}** | `{gn}` | {d['n_raw']} | {_fm(d['pre5']['mean'])} | "
                    f"{_fm(h1['mean'])} (`{_fm(h1['t'],1)}`) | {_fm(h3['mean'])} (`{_fm(h3['t'],1)}`) | "
                    f"**{_fm(h5['mean'])}** (`t={_fm(h5['t'],1)}`, TOD `{_fm(h5['tod_excess'])}`, `p={pdir_s}`) | "
                    f"{_fm(h15['mean'])} (`{_fm(h15['t'],1)}`) | {_fm(h30['mean'])} (`{_fm(h30['t'],1)}`) |"
                )
        lines.append("")

    lines.extend(
        [
            "## 4. Required Splits (`+5m` CAR in bps, Discovery & Replication)",
            "",
            "### 4.1 By Follower Liquidity Quintile (`Q1` Least Liquid .. `Q5` Most Liquid, `+5m` CAR bps)",
            "",
            "| Era | Event | Group | `Q1` (Least Liq) | `Q2` | `Q3` | `Q4` | `Q5` (Most Liq) |",
            "|---|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for era_lbl, era_t in [("replication", "Repl 22–24"), ("discovery", "Disc 20–21")]:
        for et in ("E1", "E2", "E3_UP", "E3_DN"):
            for gn in ("HOT3_OR_LIMIT3", "MATCHED_RAND", "SPACE_BOARD_SEC"):
                qs = splits[era_lbl]["liq_quintiles"][gn][et]
                cells = [f"{_fm(qs[f'Q{q}']['mean'])} (`{_fm(qs[f'Q{q}']['t'],1)}`)" for q in range(1, 6)]
                lines.append(f"| {era_t} | **{et}** | `{gn}` | " + " | ".join(cells) + " |")

    lines.extend(
        [
            "",
            "### 4.2 Intraday Session Split — First 30 Minutes (`09:31–10:00`) vs Rest of Day (`10:01–14:55`, `+5m` CAR bps)",
            "",
            "| Era | Event | Group | First-30m `+5m` (`N`, `t`) | Rest-of-Day `+5m` (`N`, `t`) | `Δ (First30 − Rest)` `t_cl` |",
            "|---|---|---|---:|---:|---:|",
        ]
    )
    for era_lbl, era_t in [("replication", "Repl 22–24"), ("discovery", "Disc 20–21")]:
        for et in ("E1", "E2", "E3_UP", "E3_DN"):
            for gn in ("HOT3_OR_LIMIT3", "MATCHED_RAND", "SPACE_BOARD_SEC", "SPACE_BOARD_MKT"):
                td = splits[era_lbl]["first30_vs_rest"][gn][et]
                f1, f2 = td["first30"], td["rest"]
                lines.append(
                    f"| {era_t} | **{et}** | `{gn}` | {_fm(f1['mean'])} (`{f1['n_events']}`, `t={_fm(f1['t'],1)}`) | "
                    f"{_fm(f2['mean'])} (`{f2['n_events']}`, `t={_fm(f2['t'],1)}`) | `{_fm(td['diff_t'],1)}` |"
                )

    lines.extend(
        [
            "",
            "## 5. Artifacts",
            "",
            "- [`dr10b_summary.json`](file:///D:/quant/research_reframe/l7/dr/DR10b/results/dr10b_summary.json)",
            "- [`dr10b_events.parquet`](file:///D:/quant/research_reframe/l7/dr/DR10b/results/dr10b_events.parquet)",
            f"- Elapsed: `{elapsed:.1f}s`, RSS: `{rss_now:.2f} GiB`.",
        ]
    )
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 8. Log to attempts.jsonl, ideas.csv, experiments.csv (dynamically pick next free IDs!)
    idea_id = next_free_csv_id(IDEAS_CSV_PATH, "I")
    exp_id = next_free_csv_id(EXPERIMENTS_CSV_PATH, "E")
    today_str = dt.date.today().isoformat()

    log_attempt(
        "l7_dr",
        {
            "test_id": "DR10b",
            "status": "completed",
            "verdict": verdict,
            "prereg_sha256": prereg_sha,
            "n_events_total": int(len(df_ev)),
            "repl_e2_hl_h5_bps": prim_r["mean_a"],
            "repl_e2_rand_h5_bps": prim_r["mean_b"],
            "repl_e2_diff_h5_bps": prim_r["diff"],
            "repl_e2_diff_t": prim_r["t"],
            "repl_e2_diff_p": prim_r["p"],
            "repl_e2_hl_tod_bps": e2_hl_r["tod_excess"],
            "repl_e2_hl_tod_t": e2_hl_r["tod_t"],
            "repl_e2_hl_circ_p_dir": e2_hl_r.get("p_dir", np.nan),
            "disc_e2_diff_h5_bps": prim_d["diff"],
            "disc_e2_diff_t": prim_d["t"],
            "repl_e1_hl_h5_bps": full_matrix["replication"]["HOT3_OR_LIMIT3"]["E1"]["h5"]["mean"],
            "repl_e1_rand_h5_bps": full_matrix["replication"]["MATCHED_RAND"]["E1"]["h5"]["mean"],
            "repl_sb_e2_sec_h5_bps": full_matrix["replication"]["SPACE_BOARD_SEC"]["E2"]["h5"]["mean"],
            "repl_sb_e2_mkt_h5_bps": full_matrix["replication"]["SPACE_BOARD_MKT"]["E2"]["h5"]["mean"],
            "elapsed_sec": round(elapsed, 2),
        },
        experiment=exp_id,
        idea_id=idea_id,
        fits=0,
    )
    append_idea_csv(
        idea_id,
        date_str=today_str,
        source="架构师 (DR10b 1分钟龙头事件研究)",
        category="跨股联动/分钟龙头事件研究",
        content="DR10b 1分钟离散事件研究：重检HOT-3/LIMIT-3/空间板龙头在E1(封板)、E2(炸板)、E3(5分钟±3%异动)后板块余股+1/+3/+5/+15/+30分钟残差累积收益，含流动性匹配随机股、同分钟非事件日、循环平移零分布三重对照",
        status="已测-有效" if verdict == "LEADER_E2_BREAK_EFFECT" else "已测-无效",
        related_exps=exp_id,
        summary=(
            f"DR10b {verdict}: 复现期(22-24) E2炸板+5m HOT3∪LIMIT3={_fm(prim_r['mean_a'])}bp vs 随机匹配={_fm(prim_r['mean_b'])}bp, "
            f"Δ={_fm(prim_r['diff'])}bp(日聚类t={_fm(prim_r['t'])},p={prim_r['p']:.4f}); "
            f"TOD超额={_fm(e2_hl_r['tod_excess'])}bp(t={_fm(e2_hl_r['tod_t'])}), 循环零分布p={e2_hl_r.get('p_dir', np.nan):.4f}; "
            f"发现期Δ={_fm(prim_d['diff'])}bp(t={_fm(prim_d['t'])}); E1封板+5m={_fm(full_matrix['replication']['HOT3_OR_LIMIT3']['E1']['h5']['mean'])}bp vs 随机={_fm(full_matrix['replication']['MATCHED_RAND']['E1']['h5']['mean'])}bp"
        ),
        next_step="判定龙头封板/炸板离散事件是否相对普通股具额外板块传导效应",
    )
    append_experiment_csv(
        exp_id,
        date_str=today_str,
        name="DR10b 1分钟人气龙头离散事件研究(E1封板/E2炸板/E3±3%异动, 2020-2024)",
        ideas=idea_id,
        metric="复现期(2022-2024) HOT-3∪LIMIT-3 vs 流动性匹配随机股 E2炸板+5m板块残差CAR(bps, 日聚类SE)",
        result=(
            f"Repl E2+5m HL={_fm(prim_r['mean_a'])}bp vs Rand={_fm(prim_r['mean_b'])}bp, Δ={_fm(prim_r['diff'])}bp(t={_fm(prim_r['t'])},p={prim_r['p']:.4f}); "
            f"Disc Δ={_fm(prim_d['diff'])}bp(t={_fm(prim_d['t'])})"
        ),
        conclusion=f"{verdict} (2022-2024仅描述性/候选)",
        report_path=str(REPORT_PATH),
    )
    print(f"[DR10b] Complete in {elapsed:.1f}s | Verdict={verdict} | Logged {idea_id}/{exp_id}", flush=True)


if __name__ == "__main__":
    main()
