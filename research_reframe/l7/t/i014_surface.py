"""I014 Descriptive Robustness Study: Full Pre-Declared Daily Parameter Surface.

Replaces the single-parameter weekly I014 check (`i014_industry.py`) with a full
pre-declared daily parameter surface across:
- Predictors:
  - `amt_share_z`: SW-L1 industry amount-share rolling z-score over lookback `L`
  - `rs`: SW-L1 industry relative strength over lookback `L`
- Lookbacks: `L in {5, 10, 20, 60, 120}` trading days (strictly within taxonomy era)
- Forward horizons: `N in {1, 2, 3, 5, 10, 20}` trading days (close-to-close from event day
  close `t` to `t + N`; industry forward return minus cross-sectional mean industry return;
  strictly within taxonomy era, excluding any window straddling a break)
- Down-event regimes: `sg0` cumulative return over past `D in {1, 3, 5, 10}` days below
  `-k * causal sigma_D` for `k in {1.0, 1.5, 2.0}`, de-clustered so a new event is used
  only if `>= N` trading days after the previous used event (strictly non-overlapping forward
  windows)
- Unconditional baseline: same `(predictor, L, N)` grid on all valid days, stepped
  non-overlapping by `N` (`>= N` spacing within each era)
- Eras: `SW2003` (`2011-01-04..2014-02-20`), `SW2014` (`2014-02-21..2021-07-29`),
  `SW2021` (`2021-07-30..2024-12-31`), and `ALL_POOLED`
- Multiplicity: count of `|t| > 2` vs theoretical and empirical null expectations, plus
  family-wise `max |t|` null from `B = 2,000` within-era 20-day block permutations of event
  dates (both zero-signal era-demeaned IC null and raw-IC conditioning null)

Hard rules enforced:
- CPU only, RSS <= 5.0 GiB (monitored & asserted via Windows GetProcessMemoryInfo)
- Strictly < 2025-01-01 (asserted on every read)
- No interpolation
- Never touches `D:\\quant\\qmt`
- Logs to `D:\\quant\\research_reframe\\research_log\\attempts.jsonl` with
  `trial_family="l7_i014_surface"`
"""
from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import ctypes
import datetime as dt
import hashlib
import json
import time
from ctypes import wintypes
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
from scipy.stats import norm, rankdata

from .i014_industry import ERA_BOUNDS, SW2014_START, SW2021_START, classify_era
from .sg0_index import (
    FORBIDDEN_TEST_START,
    MARKET_DAILY_PATH,
    MAX_ALLOWED_DATE,
    ROOT,
    assert_strict_pre_2025,
)

T_DIR = ROOT / "research_reframe" / "l7" / "t"
RESULTS_DIR = T_DIR / "results"
SG0_DAILY_PATH = RESULTS_DIR / "sg0_daily_2011_2024.parquet"
SURFACE_DIR = RESULTS_DIR / "i014_surface"
ATTEMPTS_PATH = ROOT / "research_reframe" / "research_log" / "attempts.jsonl"

MAX_RSS_GIB = 5.0
TRIAL_FAMILY = "l7_i014_surface"

# Pre-declared grid (ALL cells reported; ZERO best-cell selection)
PREDICTORS: tuple[str, ...] = ("amt_share_z", "rs")
D_GRID: tuple[int, ...] = (1, 3, 5, 10)
K_GRID: tuple[float, ...] = (1.0, 1.5, 2.0)
L_GRID: tuple[int, ...] = (5, 10, 20, 60, 120)
N_GRID: tuple[int, ...] = (1, 2, 3, 5, 10, 20)
ERAS: tuple[str, ...] = ("SW2003", "SW2014", "SW2021")
ALL_VIEWS: tuple[str, ...] = ("SW2003", "SW2014", "SW2021", "ALL_POOLED")

SIGMA_WINDOW_DAYS = 250
SIGMA_MIN_PERIODS = 125
MIN_INDUSTRIES_XSEC = 10
MIN_EVENTS_HAC = 5
PERM_N_REPS = 2000
PERM_BLOCK_LEN = 20
PERM_SEED = 20261203


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def get_rss_gib() -> tuple[float, float]:
    pmc = _PROCESS_MEMORY_COUNTERS()
    pmc.cb = ctypes.sizeof(pmc)
    k32 = ctypes.windll.kernel32
    psapi = ctypes.windll.psapi
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(_PROCESS_MEMORY_COUNTERS),
        wintypes.DWORD,
    ]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    ok = psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
    if not ok:
        raise RuntimeError("GetProcessMemoryInfo failed")
    return pmc.WorkingSetSize / (1024**3), pmc.PeakWorkingSetSize / (1024**3)


def assert_rss_within_cap(stage: str) -> tuple[float, float]:
    cur, peak = get_rss_gib()
    assert peak <= MAX_RSS_GIB, f"Peak RSS exceeded {MAX_RSS_GIB} GiB at {stage}: {peak:.3f} GiB"
    return cur, peak


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def log_attempt(row: dict[str, Any]) -> None:
    cur_rss, peak_rss = get_rss_gib()
    record = {
        "trial_family": TRIAL_FAMILY,
        "scope": TRIAL_FAMILY,
        "experiment": "L7-I014-Surface",
        "idea_id": "I014",
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        "test_access": False,
        "holdout_access": False,
        "max_date_read": MAX_ALLOWED_DATE.isoformat(),
        "code_sha256": sha256_file(Path(__file__)),
        "rss_gib": round(cur_rss, 3),
        "peak_rss_gib": round(peak_rss, 3),
        **row,
    }
    with ATTEMPTS_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=str, allow_nan=True, ensure_ascii=False) + "\n")


def _hac_lags(n: int) -> int:
    """Exact Newey-West lag rule matching i014_industry._hac_mean_test."""
    return min(max(1, int(np.floor(4.0 * ((n / 100.0) ** (2.0 / 9.0))))), n - 2)


def hac_mean_stats_1d(x: np.ndarray) -> dict[str, Any]:
    """Exact Newey-West HAC mean, SE, t, two-sided p (matches statsmodels OLS HAC to 1e-15)."""
    vals = x[np.isfinite(x)]
    n = int(len(vals))
    if n < MIN_EVENTS_HAC:
        return {
            "n_events": n,
            "mean_ic": float(np.mean(vals)) if n > 0 else np.nan,
            "std_ic": float(np.std(vals, ddof=1)) if n > 1 else np.nan,
            "hac_se": np.nan,
            "hac_t": np.nan,
            "hac_p": np.nan,
            "maxlags": 0,
            "hit_rate_pos": float(np.mean(vals > 0.0)) if n > 0 else np.nan,
        }
    mu = float(np.mean(vals))
    u = vals - mu
    lags = _hac_lags(n)
    s = float(np.dot(u, u))
    for lag in range(1, lags + 1):
        w = 1.0 - lag / (lags + 1.0)
        s += 2.0 * w * float(np.dot(u[lag:], u[:-lag]))
    if s <= 1e-30:
        se = np.nan
        t_val = np.nan
        p_val = np.nan
    else:
        se = float(np.sqrt(s) / n)
        t_val = float(mu / se)
        p_val = float(2.0 * norm.sf(abs(t_val)))
    return {
        "n_events": n,
        "mean_ic": mu,
        "std_ic": float(np.std(vals, ddof=1)),
        "hac_se": se,
        "hac_t": t_val,
        "hac_p": p_val,
        "maxlags": int(lags),
        "hit_rate_pos": float(np.mean(vals > 0.0)),
    }


def _hac_t_batch(X: np.ndarray) -> np.ndarray:
    """Fast exact Newey-West HAC t-stat for each column of a finite (n, C) array."""
    n, C = X.shape
    if n < MIN_EVENTS_HAC:
        return np.full(C, np.nan, dtype=np.float64)
    mu = X.mean(axis=0)
    U = X - mu
    lags = min(max(1, int(4.0 * ((n / 100.0) ** (2.0 / 9.0)))), n - 2)
    s = np.einsum("ij,ij->j", U, U)
    inv_lp1 = 1.0 / (lags + 1.0)
    for lag in range(1, lags + 1):
        w2 = 2.0 * (1.0 - lag * inv_lp1)
        s += w2 * np.einsum("ij,ij->j", U[lag:], U[:-lag])
    out = np.full(C, np.nan, dtype=np.float64)
    good = s > 1e-30
    out[good] = mu[good] * (n / np.sqrt(s[good]))
    return out


def _hac_t_2col_fast(X: np.ndarray) -> tuple[float, float]:
    """Fast exact Newey-West HAC t-stat for a (n, 2) finite array (both predictors share valid dates)."""
    res = _hac_t_batch(X)
    return float(res[0]), float(res[1])


def decluster_indices(candidate_idx: np.ndarray, min_gap: int) -> np.ndarray:
    """Greedy chronological de-clustering: keep a new event only if >= min_gap trading days after previous used."""
    m = len(candidate_idx)
    if m == 0:
        return candidate_idx
    if min_gap <= 1:
        return candidate_idx
    kept = np.empty(m, dtype=np.int64)
    count = 0
    last = -10**12
    for i in range(m):
        idx = int(candidate_idx[i])
        if idx - last >= min_gap:
            kept[count] = idx
            count += 1
            last = idx
    return kept[:count]


def load_inputs_strict_pre_2025() -> tuple[pl.DataFrame, pl.DataFrame]:
    """Load sg0_daily and market_daily with strict < 2025-01-01 assertions."""
    sg0_df = (
        pl.scan_parquet(SG0_DAILY_PATH)
        .filter(pl.col("date") < pl.lit(FORBIDDEN_TEST_START))
        .select("date", "day_id", "sg0_ret")
        .sort("date")
        .collect()
    )
    assert_strict_pre_2025(sg0_df, "i014_surface_sg0")

    mkt_df = (
        pl.scan_parquet(MARKET_DAILY_PATH)
        .filter(pl.col("date") < pl.lit(FORBIDDEN_TEST_START))
        .select("date", "day_id", "scope", "sw_l1", "ew_ret", "total_amount", "n_valid_ret")
        .sort(["scope", "sw_l1", "date"])
        .collect()
    )
    assert_strict_pre_2025(mkt_df, "i014_surface_market_daily")
    return sg0_df, mkt_df


def _pearson_corr_rows(R_x: np.ndarray, R_y: np.ndarray) -> float:
    """Pearson correlation of two 1D finite vectors (used on rank-transformed vectors for Spearman)."""
    dx = R_x - R_x.mean()
    dy = R_y - R_y.mean()
    denom = np.sqrt(np.dot(dx, dx) * np.dot(dy, dy))
    if denom <= 1e-30:
        return np.nan
    return float(np.dot(dx, dy) / denom)


def build_daily_ic_and_events(
    sg0_df: pl.DataFrame,
    mkt_df: pl.DataFrame,
) -> dict[str, Any]:
    """Build daily cross-sectional Spearman IC tensor and causal sg0 down-event flags.

    Strictly enforces:
    - All industry rolling predictors (`amt_share_z`, `rs`) computed strictly within each `(era, sw_l1)`.
    - All forward `N`-day relative returns computed strictly within each `(era, sw_l1)` from close `t`
      to close `t + N`; any window straddling `2014-02-21` or `2021-07-30` is excluded (`NaN`).
    - Zero interpolation; any missing daily return invalidates the rolling/forward window containing it.
    """
    assert_strict_pre_2025(sg0_df, "build_sg0")
    assert_strict_pre_2025(mkt_df, "build_mkt")

    # 1. Master trading calendar & causal sg0 down-event indicators
    sg0_pd = sg0_df.sort("date").to_pandas()
    sg0_pd["date"] = pd.to_datetime(sg0_pd["date"]).dt.date
    dates = sg0_pd["date"].to_numpy()
    T = len(dates)
    eras_arr = np.array([classify_era(d) for d in dates], dtype=object)

    r_sg0 = sg0_pd["sg0_ret"].to_numpy(dtype=np.float64)
    with np.errstate(invalid="ignore"):
        log_sg0 = np.where(np.isfinite(r_sg0) & (r_sg0 > -1.0), np.log1p(r_sg0), np.nan)
    s_log_sg0 = pd.Series(log_sg0)

    n_D = len(D_GRID)
    n_k = len(K_GRID)
    n_P = len(PREDICTORS)
    n_L = len(L_GRID)
    n_N = len(N_GRID)

    # Shape: (T, n_D, n_k)
    down_event_mask = np.zeros((T, n_D, n_k), dtype=bool)
    has_sigma_mask = np.zeros((T, n_D), dtype=bool)
    sg0_cum_mat = np.full((T, n_D), np.nan, dtype=np.float64)
    sg0_sig_mat = np.full((T, n_D), np.nan, dtype=np.float64)

    for di, D in enumerate(D_GRID):
        cum_d = np.expm1(s_log_sg0.rolling(D, min_periods=D).sum())
        # Strictly pre-event-window causal sigma_D: trailing 250d std of R_{sg0, D} lagged by D days
        sig_d = cum_d.shift(D).rolling(SIGMA_WINDOW_DAYS, min_periods=SIGMA_MIN_PERIODS).std(ddof=1)
        cum_arr = cum_d.to_numpy(dtype=np.float64)
        sig_arr = sig_d.to_numpy(dtype=np.float64)
        sg0_cum_mat[:, di] = cum_arr
        sg0_sig_mat[:, di] = sig_arr
        valid_sig = np.isfinite(cum_arr) & np.isfinite(sig_arr) & (sig_arr > 0.0)
        has_sigma_mask[:, di] = valid_sig
        for ki, k in enumerate(K_GRID):
            down_event_mask[:, di, ki] = valid_sig & (cum_arr < -k * sig_arr)

    # 2. Build within-era daily SW-L1 predictors and forward returns
    mkt_only = (
        mkt_df.filter(pl.col("scope") == "market")
        .select(
            "date",
            pl.col("ew_ret").alias("mkt_ew_ret"),
            pl.col("total_amount").alias("mkt_total_amount"),
        )
        .sort("date")
    )
    sw_pd = (
        mkt_df.filter(pl.col("scope") == "sw_l1")
        .select("date", "sw_l1", "ew_ret", "total_amount", "n_valid_ret")
        .join(mkt_only, on="date", how="inner")
        .sort(["date", "sw_l1"])
        .to_pandas()
    )
    sw_pd["date"] = pd.to_datetime(sw_pd["date"]).dt.date
    sw_pd["era"] = [classify_era(d) for d in sw_pd["date"]]
    sw_pd["amt_share"] = np.where(
        sw_pd["mkt_total_amount"] > 0.0,
        sw_pd["total_amount"] / sw_pd["mkt_total_amount"],
        np.nan,
    )

    date_to_pos = {d: i for i, d in enumerate(dates)}

    # Daily cross-sectional Spearman IC tensor: (T, n_P, n_L, n_N)
    ic_tensor = np.full((T, n_P, n_L, n_N), np.nan, dtype=np.float64)
    n_ind_tensor = np.zeros((T, n_P, n_L, n_N), dtype=np.int16)

    era_slices: dict[str, tuple[int, int]] = {}
    era_code_counts: dict[str, int] = {}

    for era_name, lo, hi in ERA_BOUNDS:
        era_dates = [d for d in dates if lo <= d <= hi]
        start_pos = date_to_pos[era_dates[0]]
        end_pos = date_to_pos[era_dates[-1]] + 1
        assert end_pos - start_pos == len(era_dates), f"Non-contiguous era dates in {era_name}"
        era_slices[era_name] = (start_pos, end_pos)

        sub = sw_pd[sw_pd["era"] == era_name]
        codes = sorted(sub["sw_l1"].unique().tolist())
        era_code_counts[era_name] = len(codes)
        M = len(codes)
        Te = len(era_dates)

        # Pivot strictly within era -> (Te, M) dense matrices (no interpolation)
        ew_mat = (
            sub.pivot(index="date", columns="sw_l1", values="ew_ret")
            .reindex(index=era_dates, columns=codes)
            .to_numpy(dtype=np.float64)
        )
        sh_mat = (
            sub.pivot(index="date", columns="sw_l1", values="amt_share")
            .reindex(index=era_dates, columns=codes)
            .to_numpy(dtype=np.float64)
        )
        mkt_ret_e = (
            sub.groupby("date", sort=True)["mkt_ew_ret"]
            .first()
            .reindex(era_dates)
            .to_numpy(dtype=np.float64)
        )

        with np.errstate(invalid="ignore"):
            log_ew = np.where(np.isfinite(ew_mat) & (ew_mat > -1.0), np.log1p(ew_mat), np.nan)
            log_mkt = np.where(np.isfinite(mkt_ret_e) & (mkt_ret_e > -1.0), np.log1p(mkt_ret_e), np.nan)

        # Compute predictors strictly within era (Te, n_P, n_L, M)
        # Index 0 = amt_share_z, Index 1 = rs
        pred_mat = np.full((Te, n_P, n_L, M), np.nan, dtype=np.float64)
        df_sh = pd.DataFrame(sh_mat)
        df_log_ew = pd.DataFrame(log_ew)
        s_log_mkt = pd.Series(log_mkt)

        for li, L in enumerate(L_GRID):
            # amt_share_z over [t - L + 1 .. t]
            mu = df_sh.rolling(L, min_periods=L).mean().to_numpy(dtype=np.float64)
            sd = df_sh.rolling(L, min_periods=L).std(ddof=1).to_numpy(dtype=np.float64)
            with np.errstate(invalid="ignore", divide="ignore"):
                z = np.where(sd > 0.0, (sh_mat - mu) / sd, np.nan)
            pred_mat[:, 0, li, :] = z

            # rs over [t - L + 1 .. t]: industry compounded L-day return minus market compounded L-day return
            cum_ind_L = np.expm1(df_log_ew.rolling(L, min_periods=L).sum().to_numpy(dtype=np.float64))
            cum_mkt_L = np.expm1(s_log_mkt.rolling(L, min_periods=L).sum().to_numpy(dtype=np.float64))
            pred_mat[:, 1, li, :] = cum_ind_L - cum_mkt_L[:, None]

        # Compute forward N-day relative returns strictly within era (Te, n_N, M)
        # Close-to-close from event day t close to t + N close: prod_{j=1..N}(1 + r_{t+j}) - 1
        # Benchmark: cross-sectional equal-weight mean of SW-L1 N-day forward returns
        fwd_rel = np.full((Te, n_N, M), np.nan, dtype=np.float64)
        for ni, N in enumerate(N_GRID):
            if N >= Te:
                continue
            # Rolling sum of log returns over N days, shifted back by N so row t holds sum(t+1 .. t+N)
            roll_fwd = df_log_ew.rolling(N, min_periods=N).sum().shift(-N).to_numpy(dtype=np.float64)
            fwd_raw = np.expm1(roll_fwd)
            # Subtract cross-sectional mean industry return (ignoring NaN industries if any)
            valid_cnt = np.sum(np.isfinite(fwd_raw), axis=1)
            cs_mean = np.full(Te, np.nan, dtype=np.float64)
            has_val = valid_cnt > 0
            if np.any(has_val):
                cs_mean[has_val] = np.nanmean(fwd_raw[has_val], axis=1)
            fwd_rel[:, ni, :] = fwd_raw - cs_mean[:, None]

        # Compute daily cross-sectional Spearman rank IC within era
        for t_loc in range(Te):
            t_glob = start_pos + t_loc
            for ni in range(n_N):
                y_row = fwd_rel[t_loc, ni, :]
                y_fin = np.isfinite(y_row)
                if int(y_fin.sum()) < MIN_INDUSTRIES_XSEC:
                    continue
                for pi in range(n_P):
                    for li in range(n_L):
                        x_row = pred_mat[t_loc, pi, li, :]
                        both = y_fin & np.isfinite(x_row)
                        cnt = int(both.sum())
                        if cnt < MIN_INDUSTRIES_XSEC:
                            continue
                        rx = rankdata(x_row[both], method="average")
                        ry = rankdata(y_row[both], method="average")
                        ic_tensor[t_glob, pi, li, ni] = _pearson_corr_rows(rx, ry)
                        n_ind_tensor[t_glob, pi, li, ni] = cnt

    # Verify predictor validity symmetry (amt_share_z and rs share finite dates except rare zero-sd cases)
    return {
        "dates": dates,
        "eras_arr": eras_arr,
        "era_slices": era_slices,
        "era_code_counts": era_code_counts,
        "down_event_mask": down_event_mask,
        "has_sigma_mask": has_sigma_mask,
        "sg0_cum_mat": sg0_cum_mat,
        "sg0_sig_mat": sg0_sig_mat,
        "ic_tensor": ic_tensor,
        "n_ind_tensor": n_ind_tensor,
    }


def evaluate_surface(data: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Evaluate all 2,880 down-event cells and 240 unconditional baseline cells."""
    ic_tensor: np.ndarray = data["ic_tensor"]
    down_event_mask: np.ndarray = data["down_event_mask"]
    era_slices: dict[str, tuple[int, int]] = data["era_slices"]

    # Pre-build per-era boolean valid masks for each (p, L, N)
    # 1. Down-event cells
    down_rows: list[dict[str, Any]] = []
    # Also verify pooled chronological de-clustering == concatenation of per-era de-clustered indices
    max_boundary_mismatch = 0

    for pi, pred in enumerate(PREDICTORS):
        for di, D in enumerate(D_GRID):
            for ki, k in enumerate(K_GRID):
                ev_all = down_event_mask[:, di, ki]
                for li, L in enumerate(L_GRID):
                    for ni, N in enumerate(N_GRID):
                        ic_col = ic_tensor[:, pi, li, ni]
                        fin_col = np.isfinite(ic_col)

                        era_kept_list: list[np.ndarray] = []
                        for era_name in ERAS:
                            s0, s1 = era_slices[era_name]
                            cand_loc = np.where(ev_all[s0:s1] & fin_col[s0:s1])[0] + s0
                            kept = decluster_indices(cand_loc, N)
                            era_kept_list.append(kept)

                            st = hac_mean_stats_1d(ic_col[kept])
                            down_rows.append(
                                {
                                    "era": era_name,
                                    "predictor": pred,
                                    "D": int(D),
                                    "k": float(k),
                                    "L": int(L),
                                    "N": int(N),
                                    "n_raw_events": int(len(cand_loc)),
                                    **st,
                                }
                            )

                        # Pooled: verify concatenation matches global chronological de-clustering
                        cand_pool = np.where(ev_all & fin_col)[0]
                        kept_pool_global = decluster_indices(cand_pool, N)
                        kept_pool_concat = np.concatenate(era_kept_list)
                        if not np.array_equal(kept_pool_global, kept_pool_concat):
                            max_boundary_mismatch += 1
                        st_pool = hac_mean_stats_1d(ic_col[kept_pool_global])
                        down_rows.append(
                            {
                                "era": "ALL_POOLED",
                                "predictor": pred,
                                "D": int(D),
                                "k": float(k),
                                "L": int(L),
                                "N": int(N),
                                "n_raw_events": int(len(cand_pool)),
                                **st_pool,
                            }
                        )

    assert max_boundary_mismatch == 0, f"Found {max_boundary_mismatch} cross-era de-clustering mismatches!"

    # 2. Unconditional baseline cells (all valid days, non-overlapping by N within each era)
    uncond_rows: list[dict[str, Any]] = []
    for pi, pred in enumerate(PREDICTORS):
        for li, L in enumerate(L_GRID):
            for ni, N in enumerate(N_GRID):
                ic_col = ic_tensor[:, pi, li, ni]
                fin_col = np.isfinite(ic_col)
                era_kept_list = []
                for era_name in ERAS:
                    s0, s1 = era_slices[era_name]
                    cand_loc = np.where(fin_col[s0:s1])[0] + s0
                    kept = decluster_indices(cand_loc, N)
                    era_kept_list.append(kept)
                    st = hac_mean_stats_1d(ic_col[kept])
                    uncond_rows.append(
                        {
                            "era": era_name,
                            "predictor": pred,
                            "L": int(L),
                            "N": int(N),
                            "n_valid_days": int(len(cand_loc)),
                            **st,
                        }
                    )
                kept_pool = np.concatenate(era_kept_list)
                st_pool = hac_mean_stats_1d(ic_col[kept_pool])
                uncond_rows.append(
                    {
                        "era": "ALL_POOLED",
                        "predictor": pred,
                        "L": int(L),
                        "N": int(N),
                        "n_valid_days": int(fin_col.sum()),
                        **st_pool,
                    }
                )

    down_df = pd.DataFrame(down_rows)
    uncond_df = pd.DataFrame(uncond_rows)

    # Also build raw-event counts summary by (era, D, k)
    ev_summary: dict[str, dict[str, int]] = {}
    for era_name in ERAS:
        s0, s1 = era_slices[era_name]
        ev_summary[era_name] = {}
        for di, D in enumerate(D_GRID):
            ev_summary[era_name][f"D{D}_valid_sigma_days"] = int(data["has_sigma_mask"][s0:s1, di].sum())
            for ki, k in enumerate(K_GRID):
                ev_summary[era_name][f"D{D}_k{k:.1f}_raw"] = int(down_event_mask[s0:s1, di, ki].sum())

    return down_df, uncond_df, {"event_counts_by_era": ev_summary}


def _block_permute_indices(length: int, block_len: int, rng: np.random.Generator) -> np.ndarray:
    """Return a circular-shifted contiguous-block permutation of 0..length-1."""
    shift = int(rng.integers(0, length))
    shifted = (np.arange(length, dtype=np.int64) + shift) % length
    blocks = [shifted[i : i + block_len] for i in range(0, length, block_len)]
    order = rng.permutation(len(blocks))
    return np.concatenate([blocks[i] for i in order])


def run_block_permutation_null(
    data: dict[str, Any],
    *,
    n_perms: int = PERM_N_REPS,
    block_len: int = PERM_BLOCK_LEN,
    seed: int = PERM_SEED,
    demean_ic: bool = True,
) -> dict[str, Any]:
    """Run within-era block-permutation of event dates across the entire 2,880-cell surface.

    Preserves:
    - Exact joint cross-cell correlation across all 60 `(predictor, L, N)` IC series
    - Exact joint co-occurrence of all 12 `(D, k)` down-event definitions
    - Exact within-era event clustering inside `block_len`-day contiguous blocks
    - Exact within-era boundaries and event counts

    When `demean_ic=True` (primary zero-signal null), each `(era, p, L, N)` daily IC series is
    centered by its within-era mean so `H0: E[IC] = 0` holds exactly in every cell.
    When `demean_ic=False` (raw-IC conditioning null), raw ICs are kept un-centered to test
    whether down-event conditioning exceeds selecting random clustered dates from the same era.
    """
    ic_raw: np.ndarray = data["ic_tensor"]
    down_event_mask: np.ndarray = data["down_event_mask"]
    has_sigma_mask: np.ndarray = data["has_sigma_mask"]
    era_slices: dict[str, tuple[int, int]] = data["era_slices"]

    T = ic_raw.shape[0]
    n_D = len(D_GRID)
    n_k = len(K_GRID)
    n_L = len(L_GRID)
    n_N = len(N_GRID)
    n_DK = n_D * n_k

    # Flatten (D, k) -> 12 columns: (T, 12)
    ev_flat = down_event_mask.reshape(T, n_DK)

    # Prepare IC tensor (either era-demeaned or raw)
    ic_work = ic_raw.copy()
    if demean_ic:
        for era_name in ERAS:
            s0, s1 = era_slices[era_name]
            sub = ic_work[s0:s1]  # (Te, 2, 5, 6)
            with np.errstate(invalid="ignore"):
                means = np.nanmean(sub, axis=0, keepdims=True)
            ic_work[s0:s1] = sub - means

    # Determine per-era permute range:
    # In SW2003, permute strictly within days where at least D=1 sigma is defined (day_id >= 139),
    # so permuted events stay in the sigma-eligible region (where all L<=120 are valid) and preserve
    # SW2003 event counts. In SW2014 & SW2021, sigma is defined on day 0 of the era.
    era_perm_ranges: list[tuple[str, int, int, int, int]] = []
    for era_name in ERAS:
        s0, s1 = era_slices[era_name]
        sig_any = np.any(has_sigma_mask[s0:s1], axis=1)
        first_sig = int(np.argmax(sig_any)) if np.any(sig_any) else 0
        era_perm_ranges.append((era_name, s0, s1, s0 + first_sig, s1))

    # Precompute valid-date masks per (L, N) of shape (T, n_L, n_N)
    fin_both = np.isfinite(ic_work[:, 0, :, :]) & np.isfinite(ic_work[:, 1, :, :])
    # Check predictor finite-mask asymmetry strictly inside the permutation ranges [p0, p1)
    one_only = np.isfinite(ic_work[:, 0, :, :]) ^ np.isfinite(ic_work[:, 1, :, :])
    has_asymmetric = any(bool(np.any(one_only[p0:p1])) for _, _, _, p0, p1 in era_perm_ranges)

    # Pre-transpose ic_work to (n_N, T, n_L * 2) for fast batched slicing across all L and both predictors!
    # Column order for fixed ni: (li=0,p=0), (li=0,p=1), (li=1,p=0), (li=1,p=1), ..., (li=4,p=1)
    ic_n_t_l2 = np.ascontiguousarray(
        np.transpose(ic_work, (3, 0, 2, 1)).reshape(n_N, T, n_L * 2)
    )
    fin_n_t_l = np.ascontiguousarray(np.transpose(fin_both, (2, 0, 1)))  # (n_N, T, n_L)

    # Track per-permutation stats across key family scopes:
    # Scopes:
    # - SW2003, SW2014, SW2021, ALL_POOLED (each 720 cells)
    # - ALL_3_ERAS (2,160 cells), ALL_4_VIEWS (2,880 cells)
    # - POOLED_D5 (180 cells), POOLED_AMT (360 cells), POOLED_RS (360 cells)
    # - Also well-powered subset (n >= 10): POOLED_N10, ALL_3_ERAS_N10
    scope_names = (
        "SW2003",
        "SW2014",
        "SW2021",
        "ALL_POOLED",
        "ALL_3_ERAS",
        "ALL_4_VIEWS",
        "POOLED_D5",
        "POOLED_AMT",
        "POOLED_RS",
        "SW2021_D5",
        "ALL_POOLED_N10",
        "ALL_3_ERAS_N10",
    )
    max_abs_t = {s: np.zeros(n_perms, dtype=np.float64) for s in scope_names}
    cnt_gt2 = {s: np.zeros(n_perms, dtype=np.int32) for s in scope_names}
    cnt_valid = {s: np.zeros(n_perms, dtype=np.int32) for s in scope_names}

    d5_dk_indices = {2 * n_k + ki for ki in range(n_k)}  # D_GRID[2] == 5

    rng = np.random.default_rng(seed)

    # Pre-allocate permuted event buffer
    ev_perm = np.zeros((T, n_DK), dtype=bool)
    era_bounds_idx = [(ei, era_name, era_slices[era_name][0], era_slices[era_name][1]) for ei, era_name in enumerate(ERAS)]

    for b in range(n_perms):
        ev_perm[:] = False
        for _, s0, s1, p0, p1 in era_perm_ranges:
            perm_idx = _block_permute_indices(p1 - p0, block_len, rng)
            ev_perm[p0:p1, :] = ev_flat[p0 + perm_idx, :]

        # Track maxima and counts for this permutation
        cur_max = {s: 0.0 for s in scope_names}
        cur_gt2 = {s: 0 for s in scope_names}
        cur_val = {s: 0 for s in scope_names}

        for dki in range(n_DK):
            ev_col = ev_perm[:, dki]
            is_d5 = dki in d5_dk_indices
            # Extract per-era raw event positions ONCE per (b, dki)
            era_raw_ev = [
                np.flatnonzero(ev_col[s0:s1]) + s0 for _, _, s0, s1 in era_bounds_idx
            ]

            for ni, N in enumerate(N_GRID):
                fin_tl = fin_n_t_l[ni]  # (T, n_L)
                ic_tl2 = ic_n_t_l2[ni]  # (T, n_L * 2)

                # Per-era de-clustering across all L, grouping L's that share identical kept indices
                era_kept_all: list[list[np.ndarray]] = [[None] * n_L for _ in range(3)]  # type: ignore[list-item]

                for ei, era_name, s0, s1 in era_bounds_idx:
                    raw_ev = era_raw_ev[ei]
                    if len(raw_ev) == 0:
                        empty_arr = np.empty(0, dtype=np.int64)
                        for li in range(n_L):
                            era_kept_all[ei][li] = empty_arr
                        continue

                    # Group L indices by identical candidate boolean mask on raw_ev
                    fin_sub = fin_tl[raw_ev, :]  # (m_raw, n_L)
                    groups: list[tuple[np.ndarray, list[int]]] = []
                    prev_mask: np.ndarray | None = None
                    prev_kept: np.ndarray | None = None
                    for li in range(n_L):
                        m_li = fin_sub[:, li]
                        if prev_mask is not None and np.array_equal(m_li, prev_mask):
                            kept = prev_kept  # type: ignore[assignment]
                            groups[-1][1].append(li)
                        else:
                            cand = raw_ev[m_li]
                            kept = decluster_indices(cand, N)
                            prev_mask = m_li
                            prev_kept = kept
                            groups.append((kept, [li]))
                        era_kept_all[ei][li] = kept

                    for kept, li_list in groups:
                        n_ev = len(kept)
                        if n_ev < MIN_EVENTS_HAC:
                            continue
                        if not has_asymmetric:
                            if len(li_list) == n_L:
                                t_vec = _hac_t_batch(ic_tl2[kept, :])
                            else:
                                cols = [c for li in li_list for c in (2 * li, 2 * li + 1)]
                                t_vec = _hac_t_batch(ic_tl2[kept][:, cols])
                        else:
                            t_list = []
                            for li in li_list:
                                t_list.append(hac_mean_stats_1d(ic_tl2[kept, 2 * li])["hac_t"])
                                t_list.append(hac_mean_stats_1d(ic_tl2[kept, 2 * li + 1])["hac_t"])
                            t_vec = np.asarray(t_list, dtype=np.float64)

                        fin_t = np.isfinite(t_vec)
                        if not np.any(fin_t):
                            continue
                        at_arr = np.abs(t_vec[fin_t])
                        n_fin = int(at_arr.size)
                        mx = float(at_arr.max())
                        gt2 = int(np.sum(at_arr > 2.0))

                        cur_val[era_name] += n_fin
                        cur_val["ALL_3_ERAS"] += n_fin
                        cur_val["ALL_4_VIEWS"] += n_fin
                        if mx > cur_max[era_name]:
                            cur_max[era_name] = mx
                        if mx > cur_max["ALL_3_ERAS"]:
                            cur_max["ALL_3_ERAS"] = mx
                        if mx > cur_max["ALL_4_VIEWS"]:
                            cur_max["ALL_4_VIEWS"] = mx
                        cur_gt2[era_name] += gt2
                        cur_gt2["ALL_3_ERAS"] += gt2
                        cur_gt2["ALL_4_VIEWS"] += gt2
                        if era_name == "SW2021" and is_d5:
                            cur_val["SW2021_D5"] += n_fin
                            if mx > cur_max["SW2021_D5"]:
                                cur_max["SW2021_D5"] = mx
                            cur_gt2["SW2021_D5"] += gt2
                        if n_ev >= 10:
                            cur_val["ALL_3_ERAS_N10"] += n_fin
                            if mx > cur_max["ALL_3_ERAS_N10"]:
                                cur_max["ALL_3_ERAS_N10"] = mx
                            cur_gt2["ALL_3_ERAS_N10"] += gt2

                # Pooled: group L's that share identical kept arrays across all 3 eras
                pool_groups: list[tuple[np.ndarray, list[int]]] = []
                for li in range(n_L):
                    if (
                        li > 0
                        and era_kept_all[0][li] is era_kept_all[0][li - 1]
                        and era_kept_all[1][li] is era_kept_all[1][li - 1]
                        and era_kept_all[2][li] is era_kept_all[2][li - 1]
                    ):
                        pool_groups[-1][1].append(li)
                    else:
                        kept_pool = np.concatenate((era_kept_all[0][li], era_kept_all[1][li], era_kept_all[2][li]))
                        pool_groups.append((kept_pool, [li]))

                for kept_pool, li_list in pool_groups:
                    n_pool = len(kept_pool)
                    if n_pool < MIN_EVENTS_HAC:
                        continue
                    if not has_asymmetric:
                        if len(li_list) == n_L:
                            t_vec = _hac_t_batch(ic_tl2[kept_pool, :])
                        else:
                            cols = [c for li in li_list for c in (2 * li, 2 * li + 1)]
                            t_vec = _hac_t_batch(ic_tl2[kept_pool][:, cols])
                    else:
                        t_list = []
                        for li in li_list:
                            t_list.append(hac_mean_stats_1d(ic_tl2[kept_pool, 2 * li])["hac_t"])
                            t_list.append(hac_mean_stats_1d(ic_tl2[kept_pool, 2 * li + 1])["hac_t"])
                        t_vec = np.asarray(t_list, dtype=np.float64)

                    # Even indices -> predictor 0 (amt_share_z), odd indices -> predictor 1 (rs)
                    for pi_idx, p_scope in ((0, "POOLED_AMT"), (1, "POOLED_RS")):
                        t_p = t_vec[pi_idx::2]
                        fin_p = np.isfinite(t_p)
                        if not np.any(fin_p):
                            continue
                        at_p = np.abs(t_p[fin_p])
                        n_fin = int(at_p.size)
                        mx = float(at_p.max())
                        gt2 = int(np.sum(at_p > 2.0))

                        cur_val["ALL_POOLED"] += n_fin
                        cur_val["ALL_4_VIEWS"] += n_fin
                        cur_val[p_scope] += n_fin
                        if mx > cur_max["ALL_POOLED"]:
                            cur_max["ALL_POOLED"] = mx
                        if mx > cur_max["ALL_4_VIEWS"]:
                            cur_max["ALL_4_VIEWS"] = mx
                        if mx > cur_max[p_scope]:
                            cur_max[p_scope] = mx
                        cur_gt2["ALL_POOLED"] += gt2
                        cur_gt2["ALL_4_VIEWS"] += gt2
                        cur_gt2[p_scope] += gt2
                        if is_d5:
                            cur_val["POOLED_D5"] += n_fin
                            if mx > cur_max["POOLED_D5"]:
                                cur_max["POOLED_D5"] = mx
                            cur_gt2["POOLED_D5"] += gt2
                        if n_pool >= 10:
                            cur_val["ALL_POOLED_N10"] += n_fin
                            if mx > cur_max["ALL_POOLED_N10"]:
                                cur_max["ALL_POOLED_N10"] = mx
                            cur_gt2["ALL_POOLED_N10"] += gt2

        for s in scope_names:
            max_abs_t[s][b] = cur_max[s]
            cnt_gt2[s][b] = cur_gt2[s]
            cnt_valid[s][b] = cur_val[s]

    return {
        "n_perms": int(n_perms),
        "block_len": int(block_len),
        "demean_ic": bool(demean_ic),
        "scope_names": scope_names,
        "max_abs_t": max_abs_t,
        "cnt_gt2": cnt_gt2,
        "cnt_valid": cnt_valid,
    }


def summarize_multiplicity(
    down_df: pd.DataFrame,
    uncond_df: pd.DataFrame,
    null_zero: dict[str, Any],
    null_raw: dict[str, Any],
) -> list[dict[str, Any]]:
    """Build comprehensive multiplicity summary table across all family scopes."""
    p_norm_gt2 = float(2.0 * norm.sf(2.0))  # 0.04550026389635839

    def _scope_df(scope: str) -> pd.DataFrame:
        if scope in ("SW2003", "SW2014", "SW2021", "ALL_POOLED"):
            return down_df[down_df["era"] == scope]
        if scope == "ALL_3_ERAS":
            return down_df[down_df["era"].isin(ERAS)]
        if scope == "ALL_4_VIEWS":
            return down_df
        if scope == "POOLED_D5":
            return down_df[(down_df["era"] == "ALL_POOLED") & (down_df["D"] == 5)]
        if scope == "POOLED_AMT":
            return down_df[(down_df["era"] == "ALL_POOLED") & (down_df["predictor"] == "amt_share_z")]
        if scope == "POOLED_RS":
            return down_df[(down_df["era"] == "ALL_POOLED") & (down_df["predictor"] == "rs")]
        if scope == "SW2021_D5":
            return down_df[(down_df["era"] == "SW2021") & (down_df["D"] == 5)]
        if scope == "ALL_POOLED_N10":
            return down_df[(down_df["era"] == "ALL_POOLED") & (down_df["n_events"] >= 10)]
        if scope == "ALL_3_ERAS_N10":
            return down_df[(down_df["era"].isin(ERAS)) & (down_df["n_events"] >= 10)]
        raise ValueError(f"Unknown scope {scope}")

    rows: list[dict[str, Any]] = []
    for scope in null_zero["scope_names"]:
        sub = _scope_df(scope)
        valid = sub[sub["hac_t"].notna()]
        n_total = int(len(sub))
        n_valid = int(len(valid))
        abs_t = valid["hac_t"].abs().to_numpy(dtype=np.float64)
        obs_gt2 = int(np.sum(abs_t > 2.0))
        obs_gt3 = int(np.sum(abs_t > 3.0))
        obs_max = float(np.max(abs_t)) if n_valid > 0 else np.nan
        best_row = valid.loc[valid["hac_t"].abs().idxmax()] if n_valid > 0 else None
        best_desc = (
            f"{best_row['era']}/{best_row['predictor']}/D={int(best_row['D'])}/k={best_row['k']:.1f}/L={int(best_row['L'])}/N={int(best_row['N'])} (n={int(best_row['n_events'])}, IC={best_row['mean_ic']:+.3f}, t={best_row['hac_t']:+.2f})"
            if best_row is not None
            else "—"
        )

        # Zero-signal null stats
        z_max = null_zero["max_abs_t"][scope]
        z_gt2 = null_zero["cnt_gt2"][scope]
        fwer_p_zero = float((np.sum(z_max >= obs_max) + 1) / (len(z_max) + 1)) if np.isfinite(obs_max) else np.nan
        gt2_p_zero = float((np.sum(z_gt2 >= obs_gt2) + 1) / (len(z_gt2) + 1))

        # Raw-IC conditioning null stats
        r_max = null_raw["max_abs_t"][scope]
        r_gt2 = null_raw["cnt_gt2"][scope]
        fwer_p_raw = float((np.sum(r_max >= obs_max) + 1) / (len(r_max) + 1)) if np.isfinite(obs_max) else np.nan

        rows.append(
            {
                "scope": scope,
                "n_cells_total": n_total,
                "n_cells_valid": n_valid,
                "obs_gt2": obs_gt2,
                "obs_gt2_pct": round(100.0 * obs_gt2 / n_valid, 2) if n_valid > 0 else np.nan,
                "obs_gt3": obs_gt3,
                "exp_gt2_normal": round(p_norm_gt2 * n_valid, 2),
                "exp_gt2_perm_zero_mean": round(float(np.mean(z_gt2)), 2),
                "exp_gt2_perm_zero_p95": round(float(np.quantile(z_gt2, 0.95)), 2),
                "perm_zero_gt2_p": round(gt2_p_zero, 4),
                "obs_max_abs_t": round(obs_max, 3) if np.isfinite(obs_max) else np.nan,
                "null_zero_max_med": round(float(np.median(z_max)), 3),
                "null_zero_max_p90": round(float(np.quantile(z_max, 0.90)), 3),
                "null_zero_max_p95": round(float(np.quantile(z_max, 0.95)), 3),
                "null_zero_max_p99": round(float(np.quantile(z_max, 0.99)), 3),
                "fwer_p_zero": round(fwer_p_zero, 4) if np.isfinite(fwer_p_zero) else np.nan,
                "null_raw_max_med": round(float(np.median(r_max)), 3),
                "null_raw_max_p95": round(float(np.quantile(r_max, 0.95)), 3),
                "fwer_p_raw": round(fwer_p_raw, 4) if np.isfinite(fwer_p_raw) else np.nan,
                "exp_gt2_perm_raw_mean": round(float(np.mean(r_gt2)), 2),
                "max_cell_desc": best_desc,
            }
        )

    # Also summarize unconditional baseline counts for context
    for u_scope in ("SW2003", "SW2014", "SW2021", "ALL_POOLED", "ALL_3_ERAS"):
        sub = uncond_df[uncond_df["era"].isin(ERAS)] if u_scope == "ALL_3_ERAS" else uncond_df[uncond_df["era"] == u_scope]
        valid = sub[sub["hac_t"].notna()]
        n_v = int(len(valid))
        abs_t = valid["hac_t"].abs().to_numpy(dtype=np.float64)
        obs_gt2 = int(np.sum(abs_t > 2.0))
        obs_max = float(np.max(abs_t)) if n_v > 0 else np.nan
        best_row = valid.loc[valid["hac_t"].abs().idxmax()] if n_v > 0 else None
        best_desc = (
            f"{best_row['era']}/{best_row['predictor']}/L={int(best_row['L'])}/N={int(best_row['N'])} (n={int(best_row['n_events'])}, IC={best_row['mean_ic']:+.3f}, t={best_row['hac_t']:+.2f})"
            if best_row is not None
            else "—"
        )
        rows.append(
            {
                "scope": f"UNCOND_{u_scope}",
                "n_cells_total": int(len(sub)),
                "n_cells_valid": n_v,
                "obs_gt2": obs_gt2,
                "obs_gt2_pct": round(100.0 * obs_gt2 / n_v, 2) if n_v > 0 else np.nan,
                "obs_gt3": int(np.sum(abs_t > 3.0)),
                "exp_gt2_normal": round(p_norm_gt2 * n_v, 2),
                "exp_gt2_perm_zero_mean": np.nan,
                "exp_gt2_perm_zero_p95": np.nan,
                "perm_zero_gt2_p": np.nan,
                "obs_max_abs_t": round(obs_max, 3) if np.isfinite(obs_max) else np.nan,
                "null_zero_max_med": np.nan,
                "null_zero_max_p90": np.nan,
                "null_zero_max_p95": np.nan,
                "null_zero_max_p99": np.nan,
                "fwer_p_zero": np.nan,
                "null_raw_max_med": np.nan,
                "null_raw_max_p95": np.nan,
                "fwer_p_raw": np.nan,
                "exp_gt2_perm_raw_mean": np.nan,
                "max_cell_desc": best_desc,
            }
        )

    return rows


def evaluate_interpretation_rule(
    down_df: pd.DataFrame,
    uncond_df: pd.DataFrame,
) -> dict[str, Any]:
    """Programmatically evaluate the pre-declared fixed interpretation rule.

    Fixed rule:
    A finding counts ONLY if:
      1. Sign is consistent across neighbouring cells (adjacent L and adjacent N), AND
      2. Sign is consistent (and supported) in at least 2 of 3 eras (`SW2003`, `SW2014`, `SW2021`).
    Isolated cells are noise.

    We audit multiple transparent tiers so the reader sees both strict and generous readings:
    - Tier A (Strict): cell has `|t| > 2` in `>= 2 of 3` eras with the SAME sign, AND in each of
      those eras all valid 4-connected `(L, N)` neighbours share that same sign.
    - Tier B (Pooled-significant + Cross-Era + Neighbour): cell has `|t| > 2` in `ALL_POOLED`,
      all 4-connected `(L, N)` neighbours in `ALL_POOLED` share the same sign, AND `>= 2 of 3`
      eras have the same sign with `|t| >= 1.5` (and zero eras have significant opposite sign `|t| > 2`).
    - Tier C (Sign-only lenient): cell has `|t| > 2` in `ALL_POOLED`, all 4-connected `(L, N)`
      neighbours in `ALL_POOLED` share the same sign, AND `>= 2 of 3` eras have the same sign
      (regardless of individual-era `|t|`, with zero eras having significant opposite sign `|t| > 2`),
      PLUS check whether the effect is down-event-specific or already present unconditionally.
    """
    L_idx = {L: i for i, L in enumerate(L_GRID)}
    N_idx = {N: j for j, N in enumerate(N_GRID)}

    # Build lookup: (era, pred, D, k, L, N) -> row dict
    lookup: dict[tuple, dict[str, Any]] = {}
    for rec in down_df.to_dict(orient="records"):
        key = (rec["era"], rec["predictor"], int(rec["D"]), float(rec["k"]), int(rec["L"]), int(rec["N"]))
        lookup[key] = rec

    uncond_lookup: dict[tuple, dict[str, Any]] = {}
    for rec in uncond_df.to_dict(orient="records"):
        key = (rec["era"], rec["predictor"], int(rec["L"]), int(rec["N"]))
        uncond_lookup[key] = rec

    def _neighbors_same_sign(era: str, pred: str, D: int, k: float, L: int, N: int, target_sign: int) -> tuple[bool, int, int]:
        i, j = L_idx[L], N_idx[N]
        nbrs = []
        if i > 0:
            nbrs.append((L_GRID[i - 1], N))
        if i < len(L_GRID) - 1:
            nbrs.append((L_GRID[i + 1], N))
        if j > 0:
            nbrs.append((L, N_GRID[j - 1]))
        if j < len(N_GRID) - 1:
            nbrs.append((L, N_GRID[j + 1]))
        valid_n = 0
        same_n = 0
        for nL, nN in nbrs:
            r = lookup[(era, pred, D, k, nL, nN)]
            if np.isfinite(r["mean_ic"]):
                valid_n += 1
                if (1 if r["mean_ic"] > 0 else -1) == target_sign:
                    same_n += 1
        return (valid_n > 0 and same_n == valid_n), same_n, valid_n

    tier_a: list[dict[str, Any]] = []
    tier_b: list[dict[str, Any]] = []
    tier_c: list[dict[str, Any]] = []
    pooled_gt2_all: list[dict[str, Any]] = []

    for pred in PREDICTORS:
        for D in D_GRID:
            for k in K_GRID:
                for L in L_GRID:
                    for N in N_GRID:
                        p_row = lookup[("ALL_POOLED", pred, D, k, L, N)]
                        e_rows = {e: lookup[(e, pred, D, k, L, N)] for e in ERAS}
                        u_pool = uncond_lookup[("ALL_POOLED", pred, L, N)]

                        # Tier A check: >=2 of 3 eras with |t|>2, same sign, all 4-nbrs same sign in those eras
                        for sgn in (-1, 1):
                            good_eras = []
                            for e in ERAS:
                                r = e_rows[e]
                                if np.isfinite(r["hac_t"]) and (r["hac_t"] * sgn > 2.0):
                                    ok_nbr, _, _ = _neighbors_same_sign(e, pred, D, k, L, N, sgn)
                                    if ok_nbr:
                                        good_eras.append(e)
                            if len(good_eras) >= 2:
                                tier_a.append(
                                    {
                                        "predictor": pred,
                                        "D": D,
                                        "k": k,
                                        "L": L,
                                        "N": N,
                                        "sign": "+" if sgn > 0 else "-",
                                        "supporting_eras": good_eras,
                                        "pooled_ic": p_row["mean_ic"],
                                        "pooled_t": p_row["hac_t"],
                                        "pooled_n": p_row["n_events"],
                                        "uncond_pooled_ic": u_pool["mean_ic"],
                                        "uncond_pooled_t": u_pool["hac_t"],
                                        "era_t": {e: e_rows[e]["hac_t"] for e in ERAS},
                                        "era_ic": {e: e_rows[e]["mean_ic"] for e in ERAS},
                                        "era_n": {e: e_rows[e]["n_events"] for e in ERAS},
                                    }
                                )

                        # Pooled |t| > 2 audit
                        if np.isfinite(p_row["hac_t"]) and abs(p_row["hac_t"]) > 2.0:
                            sgn = 1 if p_row["mean_ic"] > 0 else -1
                            ok_nbr_pool, same_nbr, tot_nbr = _neighbors_same_sign("ALL_POOLED", pred, D, k, L, N, sgn)
                            same_sign_eras = [
                                e for e in ERAS if np.isfinite(e_rows[e]["mean_ic"]) and (1 if e_rows[e]["mean_ic"] > 0 else -1) == sgn
                            ]
                            t15_eras = [
                                e for e in ERAS if np.isfinite(e_rows[e]["hac_t"]) and (e_rows[e]["hac_t"] * sgn >= 1.5)
                            ]
                            opp_sig_eras = [
                                e for e in ERAS if np.isfinite(e_rows[e]["hac_t"]) and (e_rows[e]["hac_t"] * (-sgn) > 2.0)
                            ]
                            rec_info = {
                                "predictor": pred,
                                "D": D,
                                "k": k,
                                "L": L,
                                "N": N,
                                "sign": "+" if sgn > 0 else "-",
                                "pooled_ic": p_row["mean_ic"],
                                "pooled_t": p_row["hac_t"],
                                "pooled_n": p_row["n_events"],
                                "uncond_pooled_ic": u_pool["mean_ic"],
                                "uncond_pooled_t": u_pool["hac_t"],
                                "nbr_same": f"{same_nbr}/{tot_nbr}",
                                "ok_nbr_pool": ok_nbr_pool,
                                "same_sign_eras": same_sign_eras,
                                "t15_eras": t15_eras,
                                "opp_sig_eras": opp_sig_eras,
                                "era_ic": {e: round(e_rows[e]["mean_ic"], 4) if np.isfinite(e_rows[e]["mean_ic"]) else None for e in ERAS},
                                "era_t": {e: round(e_rows[e]["hac_t"], 2) if np.isfinite(e_rows[e]["hac_t"]) else None for e in ERAS},
                                "era_n": {e: int(e_rows[e]["n_events"]) for e in ERAS},
                            }
                            pooled_gt2_all.append(rec_info)
                            if ok_nbr_pool and len(t15_eras) >= 2 and len(opp_sig_eras) == 0:
                                tier_b.append(rec_info)
                            if ok_nbr_pool and len(same_sign_eras) >= 2 and len(opp_sig_eras) == 0:
                                tier_c.append(rec_info)

    # Also check how many eras agree in sign across all 720 cells by predictor
    sign_agreement = {}
    for pred in PREDICTORS:
        sub_p = down_df[(down_df["predictor"] == pred) & (down_df["era"].isin(ERAS))]
        piv = sub_p.pivot(index=["D", "k", "L", "N"], columns="era", values="mean_ic")
        all3_pos = int(((piv["SW2003"] > 0) & (piv["SW2014"] > 0) & (piv["SW2021"] > 0)).sum())
        all3_neg = int(((piv["SW2003"] < 0) & (piv["SW2014"] < 0) & (piv["SW2021"] < 0)).sum())
        sign_agreement[pred] = {
            "total_cells": int(len(piv)),
            "all_3_eras_positive": all3_pos,
            "all_3_eras_negative": all3_neg,
            "all_3_eras_same_sign": all3_pos + all3_neg,
            "expected_all_3_same_by_chance_pct": 25.0,
            "observed_all_3_same_pct": round(100.0 * (all3_pos + all3_neg) / len(piv), 2),
        }

    # Unconditional baseline same audit (Tier A/B/C)
    uncond_tier_a = []
    for pred in PREDICTORS:
        for L in L_GRID:
            for N in N_GRID:
                u_eras = {e: uncond_lookup[(e, pred, L, N)] for e in ERAS}
                for sgn in (-1, 1):
                    good = [e for e in ERAS if np.isfinite(u_eras[e]["hac_t"]) and u_eras[e]["hac_t"] * sgn > 2.0]
                    if len(good) >= 2:
                        uncond_tier_a.append(
                            {
                                "predictor": pred,
                                "L": L,
                                "N": N,
                                "sign": "+" if sgn > 0 else "-",
                                "supporting_eras": good,
                                "pooled_ic": uncond_lookup[("ALL_POOLED", pred, L, N)]["mean_ic"],
                                "pooled_t": uncond_lookup[("ALL_POOLED", pred, L, N)]["hac_t"],
                                "era_t": {e: round(u_eras[e]["hac_t"], 2) for e in ERAS},
                            }
                        )

    return {
        "tier_a_strict_2of3_eras_t2_and_nbrs": tier_a,
        "tier_b_pooled_t2_nbrs_2of3_t15": tier_b,
        "tier_c_pooled_t2_nbrs_2of3_samesign": tier_c,
        "pooled_gt2_all": pooled_gt2_all,
        "sign_agreement_across_3_eras": sign_agreement,
        "uncond_2of3_eras_t2": uncond_tier_a,
    }


def main() -> dict[str, Any]:
    t0 = time.perf_counter()
    SURFACE_DIR.mkdir(parents=True, exist_ok=True)
    assert_rss_within_cap("start")

    log_attempt({"stage": "start", "status": "started", "n_perms": PERM_N_REPS, "block_len": PERM_BLOCK_LEN})

    sg0_df, mkt_df = load_inputs_strict_pre_2025()
    assert_rss_within_cap("after_load")

    data = build_daily_ic_and_events(sg0_df, mkt_df)
    t_ic = time.perf_counter() - t0
    assert_rss_within_cap("after_ic_tensor")
    print(f"[i014_surface] Built daily IC tensor & events in {t_ic:.2f}s")

    down_df, uncond_df, meta = evaluate_surface(data)
    t_surf = time.perf_counter() - t0
    assert_rss_within_cap("after_surface")
    print(f"[i014_surface] Evaluated {len(down_df)} down-event cells + {len(uncond_df)} unconditional cells in {t_surf:.2f}s")

    t_p0 = time.perf_counter()
    null_zero = run_block_permutation_null(
        data, n_perms=PERM_N_REPS, block_len=PERM_BLOCK_LEN, seed=PERM_SEED, demean_ic=True
    )
    t_p1 = time.perf_counter()
    print(f"[i014_surface] Zero-signal block permutation ({PERM_N_REPS} reps, block={PERM_BLOCK_LEN}) in {t_p1 - t_p0:.2f}s")
    assert_rss_within_cap("after_perm_zero")

    null_raw = run_block_permutation_null(
        data, n_perms=PERM_N_REPS, block_len=PERM_BLOCK_LEN, seed=PERM_SEED + 1, demean_ic=False
    )
    t_p2 = time.perf_counter()
    print(f"[i014_surface] Raw-IC conditioning block permutation ({PERM_N_REPS} reps, block={PERM_BLOCK_LEN}) in {t_p2 - t_p1:.2f}s")
    assert_rss_within_cap("after_perm_raw")

    mult_rows = summarize_multiplicity(down_df, uncond_df, null_zero, null_raw)
    rule_eval = evaluate_interpretation_rule(down_df, uncond_df)

    # Save machine-readable outputs
    down_path = SURFACE_DIR / "surface_down_events.csv"
    uncond_path = SURFACE_DIR / "surface_unconditional.csv"
    mult_csv_path = SURFACE_DIR / "multiplicity_table.csv"
    summary_json_path = SURFACE_DIR / "multiplicity_summary.json"
    npz_path = SURFACE_DIR / "perm_null_distributions.npz"

    down_df.to_csv(down_path, index=False)
    uncond_df.to_csv(uncond_path, index=False)
    pd.DataFrame(mult_rows).to_csv(mult_csv_path, index=False)

    npz_payload: dict[str, np.ndarray] = {}
    for s in null_zero["scope_names"]:
        npz_payload[f"zero_max_{s}"] = null_zero["max_abs_t"][s]
        npz_payload[f"zero_gt2_{s}"] = null_zero["cnt_gt2"][s]
        npz_payload[f"raw_max_{s}"] = null_raw["max_abs_t"][s]
        npz_payload[f"raw_gt2_{s}"] = null_raw["cnt_gt2"][s]
    np.savez_compressed(npz_path, **npz_payload)

    cur_rss, peak_rss = assert_rss_within_cap("end")
    elapsed = time.perf_counter() - t0

    summary = {
        "grid": {
            "predictors": list(PREDICTORS),
            "D": list(D_GRID),
            "k": list(K_GRID),
            "L": list(L_GRID),
            "N": list(N_GRID),
            "eras": list(ERAS),
            "sigma_window_days": SIGMA_WINDOW_DAYS,
            "sigma_min_periods": SIGMA_MIN_PERIODS,
            "min_events_hac": MIN_EVENTS_HAC,
            "n_down_cells_total": int(len(down_df)),
            "n_uncond_cells_total": int(len(uncond_df)),
        },
        "era_code_counts": data["era_code_counts"],
        "event_counts_by_era": meta["event_counts_by_era"],
        "permutation_config": {
            "n_perms": PERM_N_REPS,
            "block_len": PERM_BLOCK_LEN,
            "seed_zero": PERM_SEED,
            "seed_raw": PERM_SEED + 1,
        },
        "multiplicity_table": mult_rows,
        "interpretation_rule": rule_eval,
        "runtime_seconds": round(elapsed, 2),
        "rss_gib": round(cur_rss, 3),
        "peak_rss_gib": round(peak_rss, 3),
    }
    summary_json_path.write_text(json.dumps(summary, indent=2, default=str, ensure_ascii=False), encoding="utf-8")

    # Extract key multiplicity metrics for attempt log
    by_scope = {r["scope"]: r for r in mult_rows}
    log_attempt(
        {
            "stage": "complete",
            "status": "completed",
            "runtime_seconds": round(elapsed, 2),
            "n_down_cells": int(len(down_df)),
            "n_uncond_cells": int(len(uncond_df)),
            "n_perms": PERM_N_REPS,
            "block_len": PERM_BLOCK_LEN,
            "pooled_gt2": by_scope["ALL_POOLED"]["obs_gt2"],
            "pooled_valid": by_scope["ALL_POOLED"]["n_cells_valid"],
            "pooled_exp_gt2_normal": by_scope["ALL_POOLED"]["exp_gt2_normal"],
            "pooled_exp_gt2_perm": by_scope["ALL_POOLED"]["exp_gt2_perm_zero_mean"],
            "pooled_max_abs_t": by_scope["ALL_POOLED"]["obs_max_abs_t"],
            "pooled_null_max_p95": by_scope["ALL_POOLED"]["null_zero_max_p95"],
            "pooled_fwer_p_zero": by_scope["ALL_POOLED"]["fwer_p_zero"],
            "pooled_fwer_p_raw": by_scope["ALL_POOLED"]["fwer_p_raw"],
            "eras3_gt2": by_scope["ALL_3_ERAS"]["obs_gt2"],
            "eras3_valid": by_scope["ALL_3_ERAS"]["n_cells_valid"],
            "eras3_max_abs_t": by_scope["ALL_3_ERAS"]["obs_max_abs_t"],
            "eras3_fwer_p_zero": by_scope["ALL_3_ERAS"]["fwer_p_zero"],
            "tier_a_count": len(rule_eval["tier_a_strict_2of3_eras_t2_and_nbrs"]),
            "tier_b_count": len(rule_eval["tier_b_pooled_t2_nbrs_2of3_t15"]),
            "tier_c_count": len(rule_eval["tier_c_pooled_t2_nbrs_2of3_samesign"]),
            "output_dir": str(SURFACE_DIR),
        }
    )

    print(f"[i014_surface] DONE in {elapsed:.2f}s | peak RSS = {peak_rss:.3f} GiB")
    return summary


if __name__ == "__main__":
    main()
