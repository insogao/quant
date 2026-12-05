"""DR8: Minute Lead-Lag Census (Prerequisite for MF).

Strictly follows `D:\\quant\\research_reframe\\l7\\dr\\DR8\\PREREG.md`.
- 2020-2021 Discovery, 2022-2024 Replication (2022-2024 is spent -> descriptive / candidate-only).
- 5-min bars from D:\\quant\\2020.parquet .. 2024.parquet (241 right-labelled bars/day).
- Excludes 09:30 and 14:56-15:00 auction/partial bars, strictly isolates morning/afternoon across lunch.
- Excludes B-shares (2xxxxx.XSHE, 9xxxxx.XSHG).
- Uses PIT sw_l1 and size_proxy from common.data.load_truncated_panel (noting 2021-07-30 SW code change).
- Removes each stock's own lag on market, PIT sw_l1 group, and own AR(2) (C3 residualization).
- Tests month-to-month persistence of Top-1% pairs vs circular-time-shift null (B=100),
  plus group->stock persistence and collective lead-lag along the size/liquidity axis (T2).
"""
from __future__ import annotations

from research_reframe.common.config import apply_cpu_env_defaults

apply_cpu_env_defaults(polars_threads=6)

import csv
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
    REFRAME_ROOT,
    assert_max_date_le_2024,
    filter_minute_files_le_2024,
    sha256_file,
)
from research_reframe.common.data import (
    is_b_share_expr,
    is_bse_expr,
    load_truncated_panel,
)
from research_reframe.common.logging import (
    append_experiment_csv,
    append_idea_csv,
    log_attempt,
)
from research_reframe.common.report import (
    format_three_lens_returns_table,
    geometric_summary,
)
from research_reframe.common.resources import check_memory_headroom, tree_rss_gib

DR8_DIR = REFRAME_ROOT / "l7" / "dr" / "DR8"
RESULTS_DIR = DR8_DIR / "results"
PREREG_PATH = DR8_DIR / "PREREG.md"
REPORT_PATH = DR8_DIR / "REPORT.md"

TOP_N_UNIVERSE: int = 800
N_DECILES: int = 10
MIN_PAIR_OBS: int = 150
TOP_PCT: float = 0.01
N_SHIFT_NULL: int = 100
N_ADVECTION_NULL: int = 200
RIDGE_LAMBDA: float = 1e-4
SEED_DR8: int = 2026120488

N_MORNING_BARS: int = 24  # 09:31..11:30 -> bars 0..23
N_AFTERNOON_BARS: int = 23  # 13:01..14:55 -> bars 24..46
N_BARS_PER_DAY: int = N_MORNING_BARS + N_AFTERNOON_BARS  # 47


def aggregate_1m_to_5m_returns(raw_1m: pl.DataFrame) -> pl.DataFrame:
    """Aggregate right-labelled 1-min bars (Asia/Shanghai `date` and `minute`) into 47 5-min bars/day.

    Rules:
    - Excludes 09:30 (`minute == 570`) and 14:56-15:00 (`minute >= 896`).
    - Morning session (`session = 0`): minutes 571..690 -> `bar_id = 0..23`.
    - Afternoon session (`session = 1`): minutes 781..895 -> `bar_id = 24..46`.
    - Only rows with `volume > 0`, `amount > 0`, `open > 0`, `close > 0` are used; never interpolates.
    - Session-start bars (`bar_id in (0, 24)`): `log(close_5m / open_5m)` (no overnight or lunch gap).
    - Interior bars: `log(close_5m[b] / close_5m[b-1])` ONLY if bar `b-1` is immediately preceding
      in the same `(symbol, date, session)` with valid trades; else `null`.
    """
    valid = raw_1m.filter(
        pl.col("open").is_finite()
        & (pl.col("open") > 0.0)
        & pl.col("close").is_finite()
        & (pl.col("close") > 0.0)
        & pl.col("volume").is_finite()
        & (pl.col("volume") > 0.0)
        & pl.col("amount").is_finite()
        & (pl.col("amount") > 0.0)
        & (
            pl.col("minute").is_between(571, 690)
            | pl.col("minute").is_between(781, 895)
        )
    )
    if len(valid) == 0:
        return pl.DataFrame(
            schema={
                "symbol": pl.Utf8,
                "date": pl.Date,
                "bar_id": pl.Int32,
                "session": pl.Int8,
                "ret_5m": pl.Float64,
            }
        )

    bars = (
        valid.with_columns(
            pl.when(pl.col("minute") <= 690)
            .then(((pl.col("minute") - 571) // 5).cast(pl.Int32))
            .otherwise((24 + (pl.col("minute") - 781) // 5).cast(pl.Int32))
            .alias("bar_id"),
            pl.when(pl.col("minute") <= 690)
            .then(pl.lit(0, dtype=pl.Int8))
            .otherwise(pl.lit(1, dtype=pl.Int8))
            .alias("session"),
        )
        .sort(["symbol", "date", "bar_id", "minute"])
        .group_by(["symbol", "date", "session", "bar_id"], maintain_order=True)
        .agg(
            pl.col("open").first().alias("open_5m"),
            pl.col("close").last().alias("close_5m"),
        )
        .sort(["symbol", "date", "session", "bar_id"])
        .with_columns(
            pl.col("bar_id").shift(1).over(["symbol", "date", "session"]).alias("_prev_bar"),
            pl.col("close_5m").shift(1).over(["symbol", "date", "session"]).alias("_prev_close"),
        )
        .with_columns(
            pl.when(pl.col("bar_id").is_in([0, 24]))
            .then((pl.col("close_5m") / pl.col("open_5m")).log())
            .when(pl.col("_prev_bar") == (pl.col("bar_id") - 1))
            .then((pl.col("close_5m") / pl.col("_prev_close")).log())
            .otherwise(pl.lit(None, dtype=pl.Float64))
            .alias("ret_5m")
        )
        .select("symbol", "date", "bar_id", "session", "ret_5m")
    )
    return bars


def build_within_session_lag_indices(n_days: int, max_lag: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Return aligned `(idx_t, idx_tp_lag)` row indices for a `(n_days * 47, ...)` bar matrix.

    Strictly never crosses the lunch break (bar 23 -> 24) or overnight (bar 46 -> next day 0).
    """
    t_list: list[np.ndarray] = []
    tp_list: list[np.ndarray] = []
    for d in range(n_days):
        base = d * N_BARS_PER_DAY
        if N_MORNING_BARS > max_lag:
            m_idx = np.arange(base, base + N_MORNING_BARS - max_lag, dtype=np.int32)
            t_list.append(m_idx)
            tp_list.append(m_idx + max_lag)
        if N_AFTERNOON_BARS > max_lag:
            a_base = base + N_MORNING_BARS
            a_idx = np.arange(a_base, a_base + N_AFTERNOON_BARS - max_lag, dtype=np.int32)
            t_list.append(a_idx)
            tp_list.append(a_idx + max_lag)
    if not t_list:
        return np.array([], dtype=np.int32), np.array([], dtype=np.int32)
    return np.concatenate(t_list), np.concatenate(tp_list)


def _session_shift(arr: np.ndarray, lag: int, n_days: int) -> np.ndarray:
    """Shift a `(n_days * 47, ...)` array forward by `lag` bars strictly within each half-day session."""
    out = np.full_like(arr, np.nan, dtype=np.float64)
    if lag == 0:
        return arr.astype(np.float64, copy=True)
    for d in range(n_days):
        b0 = d * N_BARS_PER_DAY
        # Morning: b0 .. b0+23
        if lag < N_MORNING_BARS:
            out[b0 + lag : b0 + N_MORNING_BARS] = arr[b0 : b0 + N_MORNING_BARS - lag]
        # Afternoon: b0+24 .. b0+46
        a0 = b0 + N_MORNING_BARS
        if lag < N_AFTERNOON_BARS:
            out[a0 + lag : a0 + N_AFTERNOON_BARS] = arr[a0 : a0 + N_AFTERNOON_BARS - lag]
    return out


def c3_residualize_month(
    R: np.ndarray,
    sw_codes: list[str | None],
    n_days: int,
    *,
    ridge_lambda: float = RIDGE_LAMBDA,
) -> dict[str, Any]:
    """Remove each stock's own lag on market (0..3), leave-one-out PIT sw_l1 group (0..3), and own AR(1..2).

    Parameters
    ----------
    R : (T, N) float64 array with NaN for missing/halted bars (`T = n_days * 47`).
    sw_codes : length-N list of PIT Shenwan L1 codes (may contain None).
    n_days : number of trading days in this month.

    Returns dict with `E_raw`, `E_c3`, `G_mat`, `group_names`, `delay_centroids`, `r2_mean`.
    """
    T, N = R.shape
    assert T == n_days * N_BARS_PER_DAY

    valid = np.isfinite(R)
    cnt_m = valid.sum(axis=1)
    sum_m = np.where(valid, R, 0.0).sum(axis=1)
    mkt = np.where(cnt_m >= 10, sum_m / np.maximum(cnt_m, 1), np.nan)

    E_raw = R - mkt[:, None]

    # Build PIT sw_l1 group sums and counts
    grp_members: dict[str, list[int]] = {}
    for j, code in enumerate(sw_codes):
        if code is not None and code != "":
            grp_members.setdefault(str(code), []).append(j)
    valid_groups = sorted(g for g, idxs in grp_members.items() if len(idxs) >= 3)
    grp_to_col = {g: k for k, g in enumerate(valid_groups)}
    K = len(valid_groups)
    G_sum = np.zeros((T, K), dtype=np.float64)
    G_cnt = np.zeros((T, K), dtype=np.int32)
    G_mat = np.full((T, K), np.nan, dtype=np.float64)
    for k, g in enumerate(valid_groups):
        idxs = grp_members[g]
        sub = R[:, idxs]
        v = np.isfinite(sub)
        G_sum[:, k] = np.where(v, sub, 0.0).sum(axis=1)
        G_cnt[:, k] = v.sum(axis=1)
        G_mat[:, k] = np.where(G_cnt[:, k] >= 2, G_sum[:, k] / np.maximum(G_cnt[:, k], 1), np.nan)

    # Precompute market lags 0..3
    m_lags = np.column_stack([_session_shift(mkt, l, n_days) for l in range(4)])  # (T, 4)

    E_c3 = np.full((T, N), np.nan, dtype=np.float64)
    delay_centroids = np.full(N, np.nan, dtype=np.float64)
    r2_list: list[float] = []

    # Design matrix has 1 (intercept) + 4 (mkt lags 0..3) + 4 (grp lags 0..3) + 2 (own AR 1..2) = 11 cols
    eye_reg = np.eye(11, dtype=np.float64) * ridge_lambda
    eye_reg[0, 0] = 0.0  # do not penalize intercept

    for j in range(N):
        y = R[:, j]
        code = sw_codes[j]
        if code is not None and code in grp_to_col:
            k = grp_to_col[code]
            vj = np.isfinite(y)
            loo_sum = G_sum[:, k] - np.where(vj, y, 0.0)
            loo_cnt = G_cnt[:, k] - vj.astype(np.int32)
            g_loo = np.where(loo_cnt >= 2, loo_sum / np.maximum(loo_cnt, 1), mkt)
        else:
            g_loo = mkt

        g_lags = np.column_stack([_session_shift(g_loo, l, n_days) for l in range(4)])
        y_l1 = _session_shift(y, 1, n_days)
        y_l2 = _session_shift(y, 2, n_days)

        X = np.column_stack([np.ones(T, dtype=np.float64), m_lags, g_lags, y_l1, y_l2])
        ok = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
        n_ok = int(ok.sum())
        if n_ok < 80:
            continue

        Xo = X[ok]
        yo = y[ok]
        # Standardize non-intercept columns for scale-invariant ridge
        x_sd = Xo[:, 1:].std(axis=0)
        x_sd = np.where(x_sd > 1e-12, x_sd, 1.0)
        Xs = Xo.copy()
        Xs[:, 1:] = Xo[:, 1:] / x_sd[None, :]

        beta_s = np.linalg.solve(Xs.T @ Xs + eye_reg * n_ok, Xs.T @ yo)
        resid = yo - Xs @ beta_s
        E_c3[ok, j] = resid

        var_y = float(np.var(yo))
        if var_y > 1e-16:
            r2_list.append(max(0.0, 1.0 - float(np.var(resid)) / var_y))

        # Delay centroid on market + group lags (standardized weights)
        a_abs = np.abs(beta_s[1:5]) + np.abs(beta_s[5:9])
        s_a = float(a_abs.sum())
        if s_a > 1e-12:
            delay_centroids[j] = float(np.dot(np.arange(4, dtype=np.float64), a_abs) / s_a)

    # Also market-demean group returns for group->stock tests
    G_excess = G_mat - mkt[:, None]
    return {
        "E_raw": E_raw,
        "E_c3": E_c3,
        "mkt": mkt,
        "G_mat": G_mat,
        "G_excess": G_excess,
        "group_names": valid_groups,
        "delay_centroids": delay_centroids,
        "r2_mean": float(np.mean(r2_list)) if r2_list else float("nan"),
    }


def exact_pairwise_lag_corr(
    A: np.ndarray,
    B: np.ndarray,
    *,
    min_obs: int = MIN_PAIR_OBS,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact pairwise Pearson correlation matrix `(N_A, N_B)` with pairwise NaN deletion.

    Uses 5 BLAS matrix multiplications; zero imputation, zero bias.
    """
    MA = np.isfinite(A).astype(np.float64)
    MB = np.isfinite(B).astype(np.float64)
    A0 = np.where(MA > 0.5, A, 0.0)
    B0 = np.where(MB > 0.5, B, 0.0)

    cnt = MA.T @ MB
    sum_a = A0.T @ MB
    sum_b = MA.T @ B0
    sum_aa = (A0 * A0).T @ MB
    sum_bb = MA.T @ (B0 * B0)
    sum_ab = A0.T @ B0

    valid = cnt >= float(min_obs)
    safe_cnt = np.where(valid, cnt, 1.0)
    num = sum_ab - (sum_a * sum_b) / safe_cnt
    va = np.maximum(0.0, sum_aa - (sum_a * sum_a) / safe_cnt)
    vb = np.maximum(0.0, sum_bb - (sum_b * sum_b) / safe_cnt)
    den = np.sqrt(va * vb)
    ok = valid & (den > 1e-12)
    corr = np.full(cnt.shape, np.nan, dtype=np.float64)
    corr[ok] = np.clip(num[ok] / den[ok], -0.999999, 0.999999)
    return corr, cnt


def fast_standardized_lag_corr(
    A_std: np.ndarray,
    MA: np.ndarray,
    B_std: np.ndarray,
    MB: np.ndarray,
    *,
    min_obs: int = MIN_PAIR_OBS,
) -> np.ndarray:
    """Fast 2-matmul correlation for circular-shift null replicates (columns already zero-mean, unit-std)."""
    cnt = MA.T @ MB
    num = A_std.T @ B_std
    ok = cnt >= float(min_obs)
    out = np.full(cnt.shape, np.nan, dtype=np.float64)
    out[ok] = np.clip(num[ok] / cnt[ok], -0.999999, 0.999999)
    return out


def _standardize_cols(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    M = np.isfinite(X).astype(np.float64)
    cnt = M.sum(axis=0)
    X0 = np.where(M > 0.5, X, 0.0)
    mu = np.where(cnt > 1, X0.sum(axis=0) / np.maximum(cnt, 1.0), 0.0)
    Xc = np.where(M > 0.5, X - mu[None, :], 0.0)
    var = np.where(cnt > 1, (Xc * Xc).sum(axis=0) / np.maximum(cnt, 1.0), 1.0)
    sd = np.sqrt(np.maximum(var, 1e-16))
    Xs = np.where(M > 0.5, Xc / sd[None, :], 0.0)
    return Xs, M


def _roll_columns_independent(X: np.ndarray, shifts: np.ndarray) -> np.ndarray:
    """Circularly roll each column `j` of `(P, N)` matrix `X` by `shifts[j]` along axis 0."""
    P, N = X.shape
    row_idx = (np.arange(P, dtype=np.int32)[:, None] - shifts[None, :]) % P
    return X[row_idx, np.arange(N, dtype=np.int32)[None, :]]


def evaluate_month_transition(
    corr_m: np.ndarray,
    syms_m: list[str],
    meta_m: dict[str, dict[str, Any]],
    E_next: np.ndarray,
    idx_t_next: np.ndarray,
    idx_tp1_next: np.ndarray,
    syms_next: list[str],
    *,
    top_pct: float = TOP_PCT,
    n_null: int = N_SHIFT_NULL,
    min_obs: int = MIN_PAIR_OBS,
    rng: np.random.Generator,
    exclude_self_diag: bool = True,
    row_names_m: list[str] | None = None,
    row_names_next: list[str] | None = None,
    E_row_next: np.ndarray | None = None,
    ex_bse_only: bool = False,
) -> dict[str, Any] | None:
    """Evaluate month m -> m+1 persistence of top-1% directed pairs vs circular-time-shift null."""
    if row_names_m is None:
        row_names_m = syms_m
        row_names_next = syms_next
        E_row_next = E_next

    assert row_names_next is not None and E_row_next is not None

    col_idx_m_map = {s: i for i, s in enumerate(syms_m)}
    col_idx_n_map = {s: i for i, s in enumerate(syms_next)}
    common_cols = [s for s in syms_m if s in col_idx_n_map and (not ex_bse_only or not meta_m.get(s, {}).get("is_bse", False))]
    if len(common_cols) < 50:
        return None

    row_idx_m_map = {s: i for i, s in enumerate(row_names_m)}
    row_idx_n_map = {s: i for i, s in enumerate(row_names_next)}
    common_rows = [
        s
        for s in row_names_m
        if s in row_idx_n_map and (not ex_bse_only or not meta_m.get(s, {}).get("is_bse", False))
    ]
    if len(common_rows) < (50 if exclude_self_diag else 5):
        return None

    rm = np.array([row_idx_m_map[s] for s in common_rows], dtype=np.int32)
    cm = np.array([col_idx_m_map[s] for s in common_cols], dtype=np.int32)
    rn = np.array([row_idx_n_map[s] for s in common_rows], dtype=np.int32)
    cn = np.array([col_idx_n_map[s] for s in common_cols], dtype=np.int32)

    C1 = corr_m[np.ix_(rm, cm)].copy()
    A_next = E_row_next[idx_t_next][:, rn]
    B_next = E_next[idx_tp1_next][:, cn]
    C2, cnt2 = exact_pairwise_lag_corr(A_next, B_next, min_obs=min_obs)

    if exclude_self_diag:
        # Exclude diagonal (i == j)
        n_c = len(common_cols)
        np.fill_diagonal(C1, np.nan)
        np.fill_diagonal(C2, np.nan)
    else:
        # For group -> stock, exclude stock's own sw_l1 group
        for gi, gname in enumerate(common_rows):
            for sj, sym in enumerate(common_cols):
                if meta_m.get(sym, {}).get("sw_l1") == gname:
                    C1[gi, sj] = np.nan
                    C2[gi, sj] = np.nan

    valid_both = np.isfinite(C1) & np.isfinite(C2)
    n_valid = int(valid_both.sum())
    if n_valid < 500:
        return None

    c1_v = C1[valid_both]
    c2_v = C2[valid_both]
    cnt2_v = cnt2[valid_both]

    k_top = max(10, int(round(top_pct * n_valid)))
    abs_c1 = np.abs(c1_v)
    thresh1 = float(np.partition(abs_c1, n_valid - k_top)[n_valid - k_top])
    sel1 = abs_c1 >= thresh1
    # Break exact ties deterministically to exact k_top
    if int(sel1.sum()) > k_top:
        order1 = np.argsort(-abs_c1, kind="mergesort")
        sel1 = np.zeros(n_valid, dtype=bool)
        sel1[order1[:k_top]] = True

    abs_c2 = np.abs(c2_v)
    thresh2 = float(np.partition(abs_c2, n_valid - k_top)[n_valid - k_top])
    sel2 = abs_c2 >= thresh2
    if int(sel2.sum()) > k_top:
        order2 = np.argsort(-abs_c2, kind="mergesort")
        sel2 = np.zeros(n_valid, dtype=bool)
        sel2[order2[:k_top]] = True

    signs1 = np.sign(c1_v[sel1])
    c2_on_sel1 = c2_v[sel1]
    sel2_on_sel1 = sel2[sel1]

    obs_same_sign_overlap = float(np.mean(sel2_on_sel1 & (np.sign(c2_on_sel1) == signs1)))
    obs_any_sign_overlap = float(np.mean(sel2_on_sel1))
    obs_signed_corr_next = float(np.mean(signs1 * c2_on_sel1))
    obs_sign_agree = float(np.mean(np.sign(c2_on_sel1) == signs1))

    # Storey pi_1 on next-month p-values of selected month-m top-1% pairs
    z2_sel = np.arctanh(np.clip(c2_on_sel1, -0.9999, 0.9999)) * np.sqrt(np.maximum(cnt2_v[sel1] - 3.0, 1.0))
    p2_sel = 2.0 * sp_stats.norm.sf(np.abs(z2_sel))
    pi0_hat = min(1.0, float(np.mean(p2_sel > 0.5) / 0.5))
    obs_pi1 = max(0.0, 1.0 - pi0_hat)

    # Top 0.1% overlap diagnostic
    k_top01 = max(5, int(round(0.001 * n_valid)))
    o1_full = np.argsort(-abs_c1, kind="mergesort")
    o2_full = np.argsort(-abs_c2, kind="mergesort")
    s1_01 = np.zeros(n_valid, dtype=bool)
    s2_01 = np.zeros(n_valid, dtype=bool)
    s1_01[o1_full[:k_top01]] = True
    s2_01[o2_full[:k_top01]] = True
    obs_overlap_01 = float(np.mean(s2_01[s1_01] & (np.sign(c2_v[s1_01]) == np.sign(c1_v[s1_01]))))

    # Diagnostics of selected pairs (same sw_l1, higher-liquidity leader)
    rr_idx, cc_idx = np.where(valid_both)
    sel_rr = rr_idx[sel1]
    sel_cc = cc_idx[sel1]
    same_sw_share = float("nan")
    hi_liq_lead_share = float("nan")
    if exclude_self_diag:
        same_sw = 0
        valid_sw = 0
        hi_liq = 0
        valid_liq = 0
        for ri_k, ci_k in zip(sel_rr, sel_cc):
            m_lead = meta_m.get(common_rows[ri_k], {})
            m_lag = meta_m.get(common_cols[ci_k], {})
            sw1, sw2 = m_lead.get("sw_l1"), m_lag.get("sw_l1")
            if sw1 and sw2:
                valid_sw += 1
                if sw1 == sw2:
                    same_sw += 1
            l1, l2 = m_lead.get("size_proxy"), m_lag.get("size_proxy")
            if l1 is not None and l2 is not None and np.isfinite(l1) and np.isfinite(l2):
                valid_liq += 1
                if l1 > l2:
                    hi_liq += 1
        same_sw_share = same_sw / valid_sw if valid_sw > 0 else float("nan")
        hi_liq_lead_share = hi_liq / valid_liq if valid_liq > 0 else float("nan")

    # Circular-time-shift null on month m+1 (independent random shift per target column j)
    A_std, MA = _standardize_cols(A_next)
    B_std, MB = _standardize_cols(B_next)
    P_next, N_col = B_std.shape

    null_overlaps = np.empty(n_null, dtype=np.float64)
    null_signed_corrs = np.empty(n_null, dtype=np.float64)
    null_pi1s = np.empty(n_null, dtype=np.float64)

    for b in range(n_null):
        shifts = rng.integers(10, max(11, P_next - 10), size=N_col, dtype=np.int32)
        Bs = _roll_columns_independent(B_std, shifts)
        MBs = _roll_columns_independent(MB, shifts)
        C2_null = fast_standardized_lag_corr(A_std, MA, Bs, MBs, min_obs=min_obs)
        if exclude_self_diag:
            np.fill_diagonal(C2_null, np.nan)
        c2n_v = C2_null[valid_both]
        # Replace any rare NaN from shifted overlap < min_obs with 0 for threshold ranking
        c2n_clean = np.where(np.isfinite(c2n_v), c2n_v, 0.0)
        abs_c2n = np.abs(c2n_clean)
        th_n = float(np.partition(abs_c2n, n_valid - k_top)[n_valid - k_top])
        s2n = abs_c2n >= th_n
        c2n_sel = c2n_clean[sel1]
        null_overlaps[b] = float(np.mean(s2n[sel1] & (np.sign(c2n_sel) == signs1)))
        null_signed_corrs[b] = float(np.mean(signs1 * c2n_sel))
        z2n = np.arctanh(np.clip(c2n_sel, -0.9999, 0.9999)) * np.sqrt(np.maximum(cnt2_v[sel1] - 3.0, 1.0))
        p2n = 2.0 * sp_stats.norm.sf(np.abs(z2n))
        null_pi1s[b] = max(0.0, 1.0 - min(1.0, float(np.mean(p2n > 0.5) / 0.5)))

    return {
        "n_common_rows": len(common_rows),
        "n_common_cols": len(common_cols),
        "n_valid_pairs": n_valid,
        "k_top": k_top,
        "obs_same_sign_overlap": obs_same_sign_overlap,
        "obs_any_sign_overlap": obs_any_sign_overlap,
        "obs_overlap_01": obs_overlap_01,
        "obs_signed_corr_next": obs_signed_corr_next,
        "obs_sign_agree": obs_sign_agree,
        "obs_pi1": obs_pi1,
        "same_sw_share": same_sw_share,
        "hi_liq_lead_share": hi_liq_lead_share,
        "null_overlaps": null_overlaps,
        "null_signed_corrs": null_signed_corrs,
        "null_pi1s": null_pi1s,
    }


def compute_decile_advection(
    D_mat: np.ndarray,
    n_days: int,
    *,
    lags: tuple[int, ...] = (-3, -2, -1, 0, 1, 2, 3),
    n_null: int = N_ADVECTION_NULL,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Compute collective lead-lag `C(k_lead, k_lag; dt)` along the 10 PIT size/liquidity deciles.

    D_mat has shape `(n_days * 47, 10)` where col 0 = smallest/least-liquid (D1) and col 9 = largest/most-liquid (D10).
    Positive lag `dt > 0` means `corr(D_lead[t], D_lag[t + dt])`.
    """
    K = D_mat.shape[1]
    out: dict[str, Any] = {}

    for dt_lag in lags:
        abs_lag = abs(dt_lag)
        if abs_lag == 0:
            A = D_mat
            B = D_mat
        else:
            idx_t, idx_tp = build_within_session_lag_indices(n_days, max_lag=abs_lag)
            if dt_lag > 0:
                A = D_mat[idx_t]
                B = D_mat[idx_tp]
            else:
                A = D_mat[idx_tp]
                B = D_mat[idx_t]

        C, cnt = exact_pairwise_lag_corr(A, B, min_obs=100)
        # D10 leading D1 minus D1 leading D10
        asym_10_1 = float(C[K - 1, 0] - C[0, K - 1])
        # All upper-triangle (higher liquidity leading lower liquidity) minus lower-triangle
        diffs = []
        for k1 in range(K):
            for k2 in range(k1):
                if np.isfinite(C[k1, k2]) and np.isfinite(C[k2, k1]):
                    diffs.append(C[k1, k2] - C[k2, k1])
        adv_mean = float(np.mean(diffs)) if diffs else float("nan")

        # Circular-time-shift null and coordinate-permutation null for positive lags
        null_shift_adv = np.full(n_null, np.nan, dtype=np.float64)
        null_perm_adv = np.full(n_null, np.nan, dtype=np.float64)
        if dt_lag > 0:
            P_len = A.shape[0]
            A_std, MA = _standardize_cols(A)
            B_std, MB = _standardize_cols(B)
            for b in range(n_null):
                sh = rng.integers(10, max(11, P_len - 10), size=K, dtype=np.int32)
                Bs = _roll_columns_independent(B_std, sh)
                MBs = _roll_columns_independent(MB, sh)
                Cn = fast_standardized_lag_corr(A_std, MA, Bs, MBs, min_obs=100)
                dn = [Cn[k1, k2] - Cn[k2, k1] for k1 in range(K) for k2 in range(k1) if np.isfinite(Cn[k1, k2]) and np.isfinite(Cn[k2, k1])]
                null_shift_adv[b] = float(np.mean(dn)) if dn else np.nan

                perm = rng.permutation(K)
                Cp = C[np.ix_(perm, perm)]
                dp = [Cp[k1, k2] - Cp[k2, k1] for k1 in range(K) for k2 in range(k1) if np.isfinite(Cp[k1, k2]) and np.isfinite(Cp[k2, k1])]
                null_perm_adv[b] = float(np.mean(dp)) if dp else np.nan

        p_shift = (
            float((1 + np.sum(null_shift_adv >= adv_mean)) / (n_null + 1))
            if dt_lag > 0 and np.isfinite(adv_mean)
            else float("nan")
        )
        p_perm = (
            float((1 + np.sum(null_perm_adv >= adv_mean)) / (n_null + 1))
            if dt_lag > 0 and np.isfinite(adv_mean)
            else float("nan")
        )

        out[str(dt_lag)] = {
            "lag": dt_lag,
            "c_d10_to_d1": float(C[K - 1, 0]),
            "c_d1_to_d10": float(C[0, K - 1]),
            "asym_d10_minus_d1": asym_10_1,
            "adv_mean_hi_minus_lo": adv_mean,
            "null_shift_mean": float(np.nanmean(null_shift_adv)) if dt_lag > 0 else float("nan"),
            "null_shift_sd": float(np.nanstd(null_shift_adv)) if dt_lag > 0 else float("nan"),
            "p_shift": p_shift,
            "null_perm_sd": float(np.nanstd(null_perm_adv)) if dt_lag > 0 else float("nan"),
            "p_perm": p_perm,
            "matrix": C.tolist(),
        }
    return out


def _residualize_decile_series(D_mat: np.ndarray, n_days: int) -> np.ndarray:
    """Remove each decile's own lag on market (0..3) and own AR(1..2) within half-day sessions."""
    T, K = D_mat.shape
    mkt = np.nanmean(D_mat, axis=1)
    m_lags = np.column_stack([_session_shift(mkt, l, n_days) for l in range(4)])
    out = np.full_like(D_mat, np.nan, dtype=np.float64)
    eye_reg = np.eye(7, dtype=np.float64) * 1e-4
    eye_reg[0, 0] = 0.0
    for k in range(K):
        y = D_mat[:, k]
        y1 = _session_shift(y, 1, n_days)
        y2 = _session_shift(y, 2, n_days)
        X = np.column_stack([np.ones(T, dtype=np.float64), m_lags, y1, y2])
        ok = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
        if int(ok.sum()) < 80:
            continue
        Xo, yo = X[ok], y[ok]
        beta = np.linalg.solve(Xo.T @ Xo + eye_reg * len(yo), Xo.T @ yo)
        out[ok, k] = yo - Xo @ beta
    return out


def _next_free_csv_id(path: Path, prefix: str) -> str:
    """Inspect existing CSV rows and return the next free ID (`I030`, `E026`, etc.)."""
    max_num = 0
    if path.exists():
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.reader(f)
            next(reader, None)
            for row in reader:
                if row and row[0].startswith(prefix):
                    tail = row[0][len(prefix) :]
                    if tail.isdigit():
                        max_num = max(max_num, int(tail))
    return f"{prefix}{max_num + 1:03d}"


def _summarize_transition_group(recs: list[dict[str, Any]]) -> dict[str, Any]:
    """Pool month-to-month persistence stats across a list of transition records."""
    if not recs:
        return {"n_transitions": 0}
    n_t = len(recs)
    obs_ov = np.array([r["obs_same_sign_overlap"] for r in recs], dtype=np.float64)
    obs_ov01 = np.array([r["obs_overlap_01"] for r in recs], dtype=np.float64)
    obs_sc = np.array([r["obs_signed_corr_next"] for r in recs], dtype=np.float64)
    obs_sa = np.array([r["obs_sign_agree"] for r in recs], dtype=np.float64)
    obs_pi1 = np.array([r["obs_pi1"] for r in recs], dtype=np.float64)

    # Pool null replicate vectors across transitions (each null index b averaged over transitions)
    null_ov_mat = np.vstack([r["null_overlaps"] for r in recs])  # (n_t, B)
    null_sc_mat = np.vstack([r["null_signed_corrs"] for r in recs])
    null_pi1_mat = np.vstack([r["null_pi1s"] for r in recs])

    null_ov_mean_rep = null_ov_mat.mean(axis=0)
    null_sc_mean_rep = null_sc_mat.mean(axis=0)
    null_pi1_mean_rep = null_pi1_mat.mean(axis=0)

    mean_ov = float(obs_ov.mean())
    mean_sc = float(obs_sc.mean())
    mean_pi1 = float(obs_pi1.mean())
    B = len(null_ov_mean_rep)

    p_ov = float((1 + np.sum(null_ov_mean_rep >= mean_ov)) / (B + 1))
    p_sc = float((1 + np.sum(null_sc_mean_rep >= mean_sc)) / (B + 1))
    p_pi1 = float((1 + np.sum(null_pi1_mean_rep >= mean_pi1)) / (B + 1))

    null_ov_mu = float(null_ov_mean_rep.mean())
    null_ov_sd = float(null_ov_mean_rep.std(ddof=1))
    null_sc_mu = float(null_sc_mean_rep.mean())
    null_sc_sd = float(null_sc_mean_rep.std(ddof=1))

    sw_vals = [r["same_sw_share"] for r in recs if np.isfinite(r["same_sw_share"])]
    hl_vals = [r["hi_liq_lead_share"] for r in recs if np.isfinite(r["hi_liq_lead_share"])]

    return {
        "n_transitions": n_t,
        "obs_same_sign_overlap": mean_ov,
        "null_overlap_mean": null_ov_mu,
        "null_overlap_sd": null_ov_sd,
        "excess_overlap_pp": (mean_ov - null_ov_mu) * 100.0,
        "overlap_ratio": mean_ov / max(null_ov_mu, 1e-12),
        "p_perm_overlap": p_ov,
        "obs_overlap_01": float(obs_ov01.mean()),
        "obs_signed_corr_next": mean_sc,
        "null_signed_corr_mean": null_sc_mu,
        "null_signed_corr_sd": null_sc_sd,
        "p_perm_signed_corr": p_sc,
        "obs_sign_agree": float(obs_sa.mean()),
        "obs_pi1": mean_pi1,
        "null_pi1_mean": float(null_pi1_mean_rep.mean()),
        "p_perm_pi1": p_pi1,
        "same_sw_share": float(np.mean(sw_vals)) if sw_vals else float("nan"),
        "hi_liq_lead_share": float(np.mean(hl_vals)) if hl_vals else float("nan"),
    }


def _compute_benchmark_returns_rows(
    panel_nob: pl.DataFrame,
    monthly_top800: dict[tuple[int, int], set[str]],
) -> list[dict[str, Any]]:
    """Compute standardized Full / ex-BSE / ex-2024-09..11 + per-year (2020-2024) returns table
    for the DR8 PIT Top-800 liquid universe (EW daily close-to-close) and full A-share EW reference."""
    df = (
        panel_nob.filter(
            pl.col("ret1").is_finite()
            & (pl.col("amount") > 0.0)
            & (~pl.col("suspect_action").fill_null(False))
        )
        .select("date", "symbol", "ret1", "is_bse")
        .with_columns(
            pl.col("date").dt.year().alias("yr"),
            pl.col("date").dt.month().alias("mo"),
        )
    )
    # Build membership table for PIT Top-800
    mem_rows = [(yr, mo, s) for (yr, mo), sset in monthly_top800.items() for s in sset]
    mem_df = pl.DataFrame(mem_rows, schema={"yr": pl.Int32, "mo": pl.Int8, "symbol": pl.Utf8}, orient="row")

    top_df = df.join(mem_df, on=["yr", "mo", "symbol"], how="inner")

    def _agg_ew(sub: pl.DataFrame) -> pd.DataFrame:
        g = sub.group_by("date").agg(pl.col("ret1").mean().alias("return_")).sort("date").to_pandas()
        g["date"] = pd.to_datetime(g["date"])
        return g

    ew_top_full = _agg_ew(top_df)
    ew_top_exbse = _agg_ew(top_df.filter(~pl.col("is_bse")))
    ew_all_full = _agg_ew(df)
    ew_all_exbse = _agg_ew(df.filter(~pl.col("is_bse")))

    def _rows_for(variant: str, df_full: pd.DataFrame, df_exbse: pd.DataFrame) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        d = df_full["date"]
        ep = (d >= pd.Timestamp(EX_EPISODE_START)) & (d <= pd.Timestamp(EX_EPISODE_END))
        slices: list[tuple[str, pd.DataFrame]] = [
            ("Full (2020–2024)", df_full),
            ("ex-BSE (2020–2024)", df_exbse),
            ("ex-2024-09..11", df_full[~ep]),
            ("2020 (Discovery)", df_full[d.dt.year == 2020]),
            ("2021 (Discovery)", df_full[d.dt.year == 2021]),
            ("2022 (Replication)", df_full[d.dt.year == 2022]),
            ("2023 (Replication)", df_full[d.dt.year == 2023]),
            ("2024 (Replication)", df_full[d.dt.year == 2024]),
        ]
        for lens, sub in slices:
            g = geometric_summary(sub["return_"].to_numpy(dtype=np.float64))
            out.append(
                {
                    "variant": variant,
                    "lens": lens,
                    "days": g["days"],
                    "annual_return": g["cagr"],
                    "log_growth": g["log_growth"],
                    "arith_bp_d": g["arith_bp_d"],
                    "vol_drag_bp_d": g["vol_drag_bp_d"],
                    "max_drawdown": g["mdd"],
                    "calmar": g["calmar"],
                    "sharpe": g["sharpe"],
                    "annual_turnover": float("nan"),
                }
            )
        return out

    return _rows_for("DR8 Top-800 Liquid EW", ew_top_full, ew_top_exbse) + _rows_for(
        "All A-Share Non-B EW", ew_all_full, ew_all_exbse
    )


def main() -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    prereg_sha = sha256_file(PREREG_PATH)
    print(f"[DR8] PREREG sha256: {prereg_sha}")

    # 1. Load truncated panel strictly <= 2024-12-31, exclude B-shares
    panel = load_truncated_panel(
        use_cache=True,
        columns=["date", "symbol", "amount", "size_proxy", "size_group", "ret1", "is_bse", "sw_l1", "suspect_action"],
    )
    assert_max_date_le_2024(panel, "dr8_panel")
    panel_nob = panel.filter(~is_b_share_expr("symbol"))
    del panel
    gc.collect()
    check_memory_headroom("dr8_after_panel_load")

    # Verify minute files strictly <= 2024 BEFORE opening any
    years = (2020, 2021, 2022, 2023, 2024)
    minute_files = filter_minute_files_le_2024(years=years)
    year_to_file = dict(zip(years, minute_files))

    # Build PIT monthly snapshots (last trading day strictly before month m; for 2020-01 use 2020-01-02)
    all_dates = sorted(panel_nob["date"].unique().to_list())
    months: list[tuple[int, int]] = [(y, m) for y in years for m in range(1, 13)]

    monthly_top800: dict[tuple[int, int], set[str]] = {}
    pit_meta_by_month: dict[tuple[int, int], dict[str, dict[str, Any]]] = {}
    pit_decile_by_month: dict[tuple[int, int], dict[str, int]] = {}
    pit_bse_by_month: dict[tuple[int, int], dict[str, bool]] = {}

    for yr, mo in months:
        m_start = dt.date(yr, mo, 1)
        prior_dates = [d for d in all_dates if d < m_start]
        pit_date = prior_dates[-1] if prior_dates else all_dates[0]
        liq_col = "size_proxy" if prior_dates else "amount"
        snap = (
            panel_nob.filter(
                (pl.col("date") == pl.lit(pit_date))
                & pl.col(liq_col).is_finite()
                & (pl.col(liq_col) > 0.0)
            )
            .sort([liq_col, "symbol"], descending=[True, False])
            .select("symbol", pl.col(liq_col).alias("size_proxy"), "sw_l1", "is_bse")
        )
        syms_all = snap["symbol"].to_list()
        sp_all = snap["size_proxy"].to_numpy()
        sw_all = snap["sw_l1"].to_list()
        bse_all = snap["is_bse"].to_list()
        n_all = len(syms_all)

        # Deciles: 9 = highest size_proxy (D10), 0 = lowest size_proxy (D1)
        # Since snap is sorted descending, rank 0 is largest -> decile 9
        dec_map: dict[str, int] = {}
        bse_map: dict[str, bool] = {}
        for idx_s, s in enumerate(syms_all):
            d_bin = min(N_DECILES - 1, max(0, N_DECILES - 1 - int(idx_s * N_DECILES // max(n_all, 1))))
            dec_map[s] = d_bin
            bse_map[s] = bool(bse_all[idx_s])
        pit_decile_by_month[(yr, mo)] = dec_map
        pit_bse_by_month[(yr, mo)] = bse_map

        top_n = min(TOP_N_UNIVERSE, n_all)
        top_syms = syms_all[:top_n]
        monthly_top800[(yr, mo)] = set(top_syms)
        pit_meta_by_month[(yr, mo)] = {
            syms_all[k]: {
                "size_proxy": float(sp_all[k]),
                "sw_l1": str(sw_all[k]) if sw_all[k] is not None else None,
                "is_bse": bool(bse_all[k]),
            }
            for k in range(top_n)
        }

    # Compute opening returns table rows now and release panel_nob
    returns_table_rows = _compute_benchmark_returns_rows(panel_nob, monthly_top800)
    del panel_nob
    gc.collect()

    rng = np.random.default_rng(SEED_DR8)

    # Accumulators across months
    prev_state: dict[str, Any] | None = None
    trans_c3: list[dict[str, Any]] = []
    trans_raw: list[dict[str, Any]] = []
    trans_c3_exbse: list[dict[str, Any]] = []
    trans_grp_to_stk: list[dict[str, Any]] = []
    monthly_diag_rows: list[dict[str, Any]] = []

    # Collect decile 5-min bar matrices by era (discovery 2020-21, replication 2022-24, ex-BSE, ex-2024-09..11, per year)
    dec_full_blocks: list[tuple[int, int, int, np.ndarray]] = []  # (yr, mo, n_days, (n_days*47, 10))
    dec_exbse_blocks: list[tuple[int, int, int, np.ndarray]] = []

    for yr, mo in months:
        t_m0 = time.perf_counter()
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
        assert_max_date_le_2024(raw_1m, f"minute_{yr}_{mo:02d}", "date")

        bars_5m = aggregate_1m_to_5m_returns(raw_1m)
        del raw_1m
        gc.collect()

        month_dates = sorted(bars_5m["date"].unique().to_list())
        n_days = len(month_dates)
        if n_days < 5:
            continue
        date_to_didx = {d: idx for idx, d in enumerate(month_dates)}
        T_bars = n_days * N_BARS_PER_DAY

        # (A) Full-universe PIT 10-decile 5-min return matrix (Full & ex-BSE)
        dec_map = pit_decile_by_month[(yr, mo)]
        bse_map = pit_bse_by_month[(yr, mo)]
        dec_df = pl.DataFrame(
            {
                "symbol": list(dec_map.keys()),
                "decile": list(dec_map.values()),
                "is_bse": [bse_map[s] for s in dec_map.keys()],
            }
        )
        bars_dec = bars_5m.filter(pl.col("ret_5m").is_finite()).join(dec_df, on="symbol", how="inner")

        def _build_dec_mat(sub_df: pl.DataFrame) -> np.ndarray:
            g = sub_df.group_by(["date", "bar_id", "decile"]).agg(pl.col("ret_5m").mean().alias("r"))
            mat = np.full((T_bars, N_DECILES), np.nan, dtype=np.float64)
            for d_val, b_val, dec_val, r_val in g.iter_rows():
                r_idx = date_to_didx[d_val] * N_BARS_PER_DAY + int(b_val)
                mat[r_idx, int(dec_val)] = float(r_val)
            return mat

        dec_full_blocks.append((yr, mo, n_days, _build_dec_mat(bars_dec)))
        dec_exbse_blocks.append((yr, mo, n_days, _build_dec_mat(bars_dec.filter(~pl.col("is_bse")))))
        del bars_dec, dec_df

        # (B) Top-800 matrix R (T_bars, N)
        meta_m = pit_meta_by_month[(yr, mo)]
        top_syms = sorted(meta_m.keys())
        sym_to_col = {s: idx for idx, s in enumerate(top_syms)}
        top_bars = bars_5m.filter(pl.col("symbol").is_in(top_syms) & pl.col("ret_5m").is_finite())

        R = np.full((T_bars, len(top_syms)), np.nan, dtype=np.float64)
        d_arr = top_bars["date"].to_list()
        b_arr = top_bars["bar_id"].to_numpy()
        s_arr = top_bars["symbol"].to_list()
        r_arr = top_bars["ret_5m"].to_numpy()
        row_indices = np.fromiter((date_to_didx[d_v] for d_v in d_arr), dtype=np.int32, count=len(d_arr)) * N_BARS_PER_DAY + b_arr.astype(np.int32)
        col_indices = np.fromiter((sym_to_col[s_v] for s_v in s_arr), dtype=np.int32, count=len(s_arr))
        R[row_indices, col_indices] = r_arr
        del bars_5m, top_bars

        sw_codes = [meta_m[s]["sw_l1"] for s in top_syms]
        c3 = c3_residualize_month(R, sw_codes, n_days, ridge_lambda=RIDGE_LAMBDA)
        idx_t, idx_tp1 = build_within_session_lag_indices(n_days, max_lag=1)

        corr_c3, _ = exact_pairwise_lag_corr(c3["E_c3"][idx_t], c3["E_c3"][idx_tp1], min_obs=MIN_PAIR_OBS)
        corr_raw, _ = exact_pairwise_lag_corr(c3["E_raw"][idx_t], c3["E_raw"][idx_tp1], min_obs=MIN_PAIR_OBS)
        corr_g2s, _ = exact_pairwise_lag_corr(c3["G_excess"][idx_t], c3["E_c3"][idx_tp1], min_obs=MIN_PAIR_OBS)

        # Evaluate transition from previous month -> current month
        if prev_state is not None:
            p_yr, p_mo = prev_state["yr"], prev_state["mo"]
            label_trans = f"{p_yr}-{p_mo:02d}->{yr}-{mo:02d}"
            era = (
                "discovery"
                if (p_yr <= 2021 and yr <= 2021)
                else ("replication" if (p_yr >= 2022 and yr >= 2022) else "boundary")
            )
            in_ep = (
                (p_yr == 2024 and p_mo in (9, 10, 11))
                or (yr == 2024 and mo in (9, 10, 11))
            )

            res_c3 = evaluate_month_transition(
                prev_state["corr_c3"],
                prev_state["syms"],
                prev_state["meta"],
                c3["E_c3"],
                idx_t,
                idx_tp1,
                top_syms,
                rng=rng,
                exclude_self_diag=True,
                ex_bse_only=False,
            )
            res_raw = evaluate_month_transition(
                prev_state["corr_raw"],
                prev_state["syms"],
                prev_state["meta"],
                c3["E_raw"],
                idx_t,
                idx_tp1,
                top_syms,
                rng=rng,
                exclude_self_diag=True,
                ex_bse_only=False,
            )
            res_c3_exbse = evaluate_month_transition(
                prev_state["corr_c3"],
                prev_state["syms"],
                prev_state["meta"],
                c3["E_c3"],
                idx_t,
                idx_tp1,
                top_syms,
                rng=rng,
                exclude_self_diag=True,
                ex_bse_only=True,
            )
            # Skip 2021-07 -> 2021-08 for group->stock because sw_l1 codes changed on 2021-07-30
            skip_sw_change = (p_yr == 2021 and p_mo == 7 and yr == 2021 and mo == 8)
            res_g2s = (
                None
                if skip_sw_change
                else evaluate_month_transition(
                    prev_state["corr_g2s"],
                    prev_state["syms"],
                    prev_state["meta"],
                    c3["E_c3"],
                    idx_t,
                    idx_tp1,
                    top_syms,
                    rng=rng,
                    exclude_self_diag=False,
                    row_names_m=prev_state["group_names"],
                    row_names_next=c3["group_names"],
                    E_row_next=c3["G_excess"],
                    ex_bse_only=False,
                )
            )

            base_meta = {"transition": label_trans, "prev_yr": p_yr, "yr": yr, "mo": mo, "era": era, "in_ep_2024_09_11": in_ep}
            if res_c3 is not None:
                trans_c3.append({**base_meta, **res_c3})
            if res_raw is not None:
                trans_raw.append({**base_meta, **res_raw})
            if res_c3_exbse is not None:
                trans_c3_exbse.append({**base_meta, **res_c3_exbse})
            if res_g2s is not None:
                trans_grp_to_stk.append({**base_meta, **res_g2s})

            monthly_diag_rows.append(
                {
                    "transition": label_trans,
                    "era": era,
                    "in_ep_2024_09_11": in_ep,
                    "c3_r2_mean": c3["r2_mean"],
                    "delay_centroid_mean": float(np.nanmean(c3["delay_centroids"])),
                    "c3_overlap": res_c3["obs_same_sign_overlap"] if res_c3 else np.nan,
                    "c3_null_overlap": float(res_c3["null_overlaps"].mean()) if res_c3 else np.nan,
                    "c3_signed_corr_next": res_c3["obs_signed_corr_next"] if res_c3 else np.nan,
                    "c3_pi1": res_c3["obs_pi1"] if res_c3 else np.nan,
                    "c3_same_sw_share": res_c3["same_sw_share"] if res_c3 else np.nan,
                    "c3_hi_liq_lead_share": res_c3["hi_liq_lead_share"] if res_c3 else np.nan,
                    "raw_overlap": res_raw["obs_same_sign_overlap"] if res_raw else np.nan,
                    "raw_signed_corr_next": res_raw["obs_signed_corr_next"] if res_raw else np.nan,
                    "raw_pi1": res_raw["obs_pi1"] if res_raw else np.nan,
                    "raw_hi_liq_lead_share": res_raw["hi_liq_lead_share"] if res_raw else np.nan,
                    "g2s_overlap": res_g2s["obs_same_sign_overlap"] if res_g2s else np.nan,
                    "g2s_signed_corr_next": res_g2s["obs_signed_corr_next"] if res_g2s else np.nan,
                }
            )

        prev_state = {
            "yr": yr,
            "mo": mo,
            "syms": top_syms,
            "meta": meta_m,
            "corr_c3": corr_c3,
            "corr_raw": corr_raw,
            "corr_g2s": corr_g2s,
            "group_names": c3["group_names"],
        }
        del R, c3
        gc.collect()
        if mo in (6, 12):
            mem = check_memory_headroom(f"dr8_{yr}_{mo:02d}")
            print(
                f"[DR8] Done {yr}-{mo:02d} ({time.perf_counter() - t_m0:.1f}s) | "
                f"RSS={mem['tree_rss_gib']:.2f} GiB, Free={mem['available_ram_gib']:.2f} GiB"
            )

    # 2. Aggregate pairwise & group->stock persistence summaries
    def _slice_summary(recs: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "discovery_2020_2021": _summarize_transition_group([r for r in recs if r["era"] == "discovery"]),
            "replication_2022_2024": _summarize_transition_group([r for r in recs if r["era"] == "replication"]),
            "replication_ex_2024_09_11": _summarize_transition_group(
                [r for r in recs if r["era"] == "replication" and not r["in_ep_2024_09_11"]]
            ),
            "all_2020_2024": _summarize_transition_group(recs),
            "by_year": {
                str(y): _summarize_transition_group([r for r in recs if r["yr"] == y and r["prev_yr"] == y])
                for y in years
            },
        }

    sum_c3 = _slice_summary(trans_c3)
    sum_raw = _slice_summary(trans_raw)
    sum_c3_exbse = _slice_summary(trans_c3_exbse)
    sum_g2s = _slice_summary(trans_grp_to_stk)

    # 3. Collective lead-lag along size / liquidity axis (O1 T2)
    def _eval_advection_slice(blocks: list[tuple[int, int, int, np.ndarray]]) -> dict[str, Any]:
        D_raw = np.vstack([b[3] for b in blocks])
        n_d = sum(b[2] for b in blocks)
        mkt = np.nanmean(D_raw, axis=1)
        D_dem = D_raw - mkt[:, None]
        D_res = _residualize_decile_series(D_raw, n_d)
        return {
            "n_days": n_d,
            "raw": compute_decile_advection(D_raw, n_d, rng=rng),
            "mkt_demeaned": compute_decile_advection(D_dem, n_d, rng=rng),
            "c3_residualized": compute_decile_advection(D_res, n_d, rng=rng),
        }

    adv_results = {
        "discovery_2020_2021_full": _eval_advection_slice([b for b in dec_full_blocks if b[0] <= 2021]),
        "replication_2022_2024_full": _eval_advection_slice([b for b in dec_full_blocks if b[0] >= 2022]),
        "replication_2022_2024_ex_bse": _eval_advection_slice([b for b in dec_exbse_blocks if b[0] >= 2022]),
        "replication_ex_2024_09_11": _eval_advection_slice(
            [b for b in dec_full_blocks if b[0] >= 2022 and not (b[0] == 2024 and b[1] in (9, 10, 11))]
        ),
        "by_year_full": {
            str(y): _eval_advection_slice([b for b in dec_full_blocks if b[0] == y]) for y in years
        },
    }

    # 4. Frozen Primary Gate Evaluation
    disc = sum_c3["discovery_2020_2021"]
    repl = sum_c3["replication_2022_2024"]
    disc_pass = (
        disc["p_perm_overlap"] < 0.05
        and disc["excess_overlap_pp"] >= 0.20
        and disc["obs_signed_corr_next"] > 0.0
        and disc["p_perm_signed_corr"] < 0.05
    )
    repl_pass = (
        repl["p_perm_overlap"] < 0.05
        and repl["excess_overlap_pp"] >= 0.20
        and repl["obs_signed_corr_next"] > 0.0
        and repl["p_perm_signed_corr"] < 0.05
    )
    verdict = "PASS_PAIRWISE_GATE" if (disc_pass and repl_pass) else "FAIL_PAIRWISE_GATE"

    # Also check collective advection gate (T2)
    adv_d_raw = adv_results["discovery_2020_2021_full"]["raw"]["1"]
    adv_r_raw = adv_results["replication_2022_2024_full"]["raw"]["1"]
    adv_d_c3 = adv_results["discovery_2020_2021_full"]["c3_residualized"]["1"]
    adv_r_c3 = adv_results["replication_2022_2024_full"]["c3_residualized"]["1"]
    collective_raw_persists = (
        adv_d_raw["adv_mean_hi_minus_lo"] > 0
        and adv_r_raw["adv_mean_hi_minus_lo"] > 0
        and adv_d_raw["p_shift"] < 0.05
        and adv_r_raw["p_shift"] < 0.05
    )

    elapsed = time.perf_counter() - t0
    rss_now = tree_rss_gib()

    # Save CSVs & JSON
    pd.DataFrame(monthly_diag_rows).to_csv(RESULTS_DIR / "dr8_monthly_transitions.csv", index=False)

    adv_csv_rows = []
    for sl_name, sl_obj in [
        ("discovery_2020_2021_full", adv_results["discovery_2020_2021_full"]),
        ("replication_2022_2024_full", adv_results["replication_2022_2024_full"]),
        ("replication_2022_2024_ex_bse", adv_results["replication_2022_2024_ex_bse"]),
        ("replication_ex_2024_09_11", adv_results["replication_ex_2024_09_11"]),
    ] + [(f"year_{y}", adv_results["by_year_full"][str(y)]) for y in years]:
        for mode in ("raw", "mkt_demeaned", "c3_residualized"):
            for lag_k in ("1", "2", "3"):
                d_row = sl_obj[mode][lag_k]
                adv_csv_rows.append(
                    {
                        "slice": sl_name,
                        "mode": mode,
                        "lag_5m": int(lag_k),
                        "c_d10_to_d1": d_row["c_d10_to_d1"],
                        "c_d1_to_d10": d_row["c_d1_to_d10"],
                        "asym_d10_minus_d1": d_row["asym_d10_minus_d1"],
                        "adv_mean_hi_minus_lo": d_row["adv_mean_hi_minus_lo"],
                        "p_shift": d_row["p_shift"],
                        "p_perm": d_row["p_perm"],
                    }
                )
    pd.DataFrame(adv_csv_rows).to_csv(RESULTS_DIR / "dr8_advection.csv", index=False)

    summary = {
        "test_id": "DR8",
        "prereg_sha256": prereg_sha,
        "verdict": verdict,
        "disc_pass": disc_pass,
        "repl_pass": repl_pass,
        "collective_raw_persists": collective_raw_persists,
        "pairwise_c3": sum_c3,
        "pairwise_raw": sum_raw,
        "pairwise_c3_exbse": sum_c3_exbse,
        "group_to_stock_c3": sum_g2s,
        "advection": {
            k: {
                m: {lk: {kk: vv for kk, vv in lv.items() if kk != "matrix"} for lk, lv in mv.items()}
                for m, mv in v.items()
                if m != "n_days"
            }
            for k, v in adv_results.items()
            if k != "by_year_full"
        },
        "elapsed_sec": elapsed,
        "rss_gib": rss_now,
    }
    (RESULTS_DIR / "dr8_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # 5. Write REPORT.md (opens with returns table!)
    def _fmt_p(p: float) -> str:
        return f"{p:.4f}" if np.isfinite(p) else "—"

    def _fmt_pct(v: float) -> str:
        return f"{v*100:.3f}%" if np.isfinite(v) else "—"

    ret_table_md = format_three_lens_returns_table(returns_table_rows)

    def _persist_row(label: str, s: dict[str, Any]) -> str:
        if s.get("n_transitions", 0) == 0:
            return f"| {label} | 0 | — | — | — | — | — | — | — | — |"
        return (
            f"| {label} | {s['n_transitions']} | {_fmt_pct(s['obs_same_sign_overlap'])} | "
            f"{_fmt_pct(s['null_overlap_mean'])} | {s['excess_overlap_pp']:+.3f} pp ({s['overlap_ratio']:.2f}×) | "
            f"{_fmt_p(s['p_perm_overlap'])} | {s['obs_signed_corr_next']:+.5f} ({_fmt_p(s['p_perm_signed_corr'])}) | "
            f"{s['obs_pi1']:.3f} ({_fmt_p(s['p_perm_pi1'])}) | "
            f"{_fmt_pct(s['same_sw_share'])} | {_fmt_pct(s['hi_liq_lead_share'])} |"
        )

    lines = [
        "# DR8 — Minute Lead-Lag Census Report (Prerequisite for MF)",
        "",
        f"- **Verdict:** **`{verdict}`** (`Discovery 2020–2021`: `{'PASS' if disc_pass else 'FAIL'}`, `Replication 2022–2024`: `{'PASS' if repl_pass else 'FAIL'}`; Collective raw size/liquidity advection: `{'PERSISTS' if collective_raw_persists else 'ABSENT'}`).",
        f"- **Data discipline:** `2020–2021` is the fresh discovery window for minute lead-lag; **`2022–2024` is already spent, so all 2022–2024 replication results are descriptive / candidate-only**. Strictly `date <= 2024-12-31` asserted on every load; B-shares (`2xxxxx.XSHE`, `9xxxxx.XSHG`), 09:30 auction, 14:56–15:00 closing auction, and lunch-break/overnight transitions excluded; zero interpolation.",
        f"- **Pre-registration:** [`PREREG.md`](file:///D:/quant/research_reframe/l7/dr/DR8/PREREG.md) (`sha256`: `{prereg_sha}`).",
        "",
        "## 1. Opening Returns Context Table (DR8 Sample Universe Benchmarks)",
        "",
        "DR8 is a minute-bar cross-stock lead-lag census (no trading ledger in the frozen primary; turnover is `—`). For standardized return context across lenses and calendar years:",
        "",
        ret_table_md,
        "",
        "## 2. Frozen Primary — Month-to-Month Persistence of Top-1% Directed Pairs (5-Min Lag-1)",
        "",
        "Primary specification: **C3 delay-residualized** 5-min returns (removing each stock's own lags `0..3` on market EW, leave-one-out PIT `sw_l1` industry group, and own `AR(2)`), Top-800 PIT liquid non-B-shares, `B = 100` circular-time-shift nulls per transition.",
        "",
        "| Spec / Lens | Trans. | Top-1% Same-Sign Overlap | Null Overlap | Excess (Ratio) | `p_perm` (Ov) | Next-Mo Signed Corr (`p`) | Storey `π₁` (`p`) | Same `sw_l1` | Hi-Liq Leads |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        _persist_row("**C3 Resid — Discovery (2020–2021)**", sum_c3["discovery_2020_2021"]),
        _persist_row("**C3 Resid — Replication (2022–2024)**", sum_c3["replication_2022_2024"]),
        _persist_row("C3 Resid — Repl. ex-BSE", sum_c3_exbse["replication_2022_2024"]),
        _persist_row("C3 Resid — Repl. ex-2024-09..11", sum_c3["replication_ex_2024_09_11"]),
        _persist_row("Raw Mkt-Dem — Discovery (2020–2021)", sum_raw["discovery_2020_2021"]),
        _persist_row("Raw Mkt-Dem — Replication (2022–2024)", sum_raw["replication_2022_2024"]),
        _persist_row("Raw Mkt-Dem — Repl. ex-2024-09..11", sum_raw["replication_ex_2024_09_11"]),
        "",
        "### Per Calendar Year (C3 Delay-Residualized Top-1% Persistence)",
        "",
        "| Year | Trans. | Top-1% Same-Sign Overlap | Null Overlap | Excess (Ratio) | `p_perm` (Ov) | Next-Mo Signed Corr (`p`) | Storey `π₁` (`p`) | Same `sw_l1` | Hi-Liq Leads |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for y in years:
        lines.append(_persist_row(str(y), sum_c3["by_year"][str(y)]))

    lines.extend(
        [
            "",
            "## 3. Group → Stock Lagged Correlation Persistence (PIT `sw_l1`, Excluding Own Group)",
            "",
            "Notes: `2021-07 -> 2021-08` transition excluded from `sw_l1` group-ID matching because Shenwan L1 codes changed on `2021-07-30`.",
            "",
            "| Lens | Trans. | Top-1% Same-Sign Overlap | Null Overlap | Excess (Ratio) | `p_perm` (Ov) | Next-Mo Signed Corr (`p`) | Storey `π₁` (`p`) | Same `sw_l1` | Hi-Liq Leads |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            _persist_row("Group→Stock C3 — Discovery (2020–2021)", sum_g2s["discovery_2020_2021"]),
            _persist_row("Group→Stock C3 — Replication (2022–2024)", sum_g2s["replication_2022_2024"]),
            _persist_row("Group→Stock C3 — Repl. ex-2024-09..11", sum_g2s["replication_ex_2024_09_11"]),
            "",
            "## 4. Collective Lead-Lag Along Size / Liquidity Axis (O1 T2, 10 PIT Deciles)",
            "",
            "`Adv(Δt) = mean_{k1 > k2}[corr(D_{k1}(t), D_{k2}(t+Δt)) - corr(D_{k2}(t), D_{k1}(t+Δt))]`, where `D10` = highest liquidity decile and `D1` = lowest liquidity decile (full non-B-share universe, 5-min bars strictly within half-day sessions).",
            "",
            "| Slice | Series | Lag (5m) | `corr(D10→D1)` | `corr(D1→D10)` | `D10→D1 − D1→D10` | Mean Advection (`hi>lo`) | `p_shift` | `p_perm` |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for sl_label, sl_key in [
        ("Discovery (2020–2021)", "discovery_2020_2021_full"),
        ("Replication (2022–2024)", "replication_2022_2024_full"),
        ("Repl. ex-BSE", "replication_2022_2024_ex_bse"),
        ("Repl. ex-2024-09..11", "replication_ex_2024_09_11"),
    ]:
        sl_obj = adv_results[sl_key]
        for mode_label, mode_key in [("Raw 5m", "raw"), ("Mkt-Demeaned", "mkt_demeaned"), ("C3 Resid", "c3_residualized")]:
            d1 = sl_obj[mode_key]["1"]
            lines.append(
                f"| {sl_label} | {mode_label} | +1 (5m) | {d1['c_d10_to_d1']:+.4f} | "
                f"{d1['c_d1_to_d10']:+.4f} | {d1['asym_d10_minus_d1']:+.4f} | "
                f"{d1['adv_mean_hi_minus_lo']:+.5f} | {_fmt_p(d1['p_shift'])} | {_fmt_p(d1['p_perm'])} |"
            )

    lines.extend(
        [
            "",
            "## 5. Interpretation & Implication for MF",
            "",
            f"- **Before vs After C3 own-lag removal:** Raw market-demeaned Top-1% overlap is `{_fmt_pct(sum_raw['discovery_2020_2021']['obs_same_sign_overlap'])}` (Discovery) / `{_fmt_pct(sum_raw['replication_2022_2024']['obs_same_sign_overlap'])}` (Replication) with higher-liquidity leader share `{_fmt_pct(sum_raw['discovery_2020_2021']['hi_liq_lead_share'])}` / `{_fmt_pct(sum_raw['replication_2022_2024']['hi_liq_lead_share'])}`. After removing each stock's own lag on market, PIT `sw_l1`, and own AR(2), Top-1% same-sign overlap is `{_fmt_pct(disc['obs_same_sign_overlap'])}` (null `{_fmt_pct(disc['null_overlap_mean'])}`, `p={_fmt_p(disc['p_perm_overlap'])}`) in Discovery and `{_fmt_pct(repl['obs_same_sign_overlap'])}` (null `{_fmt_pct(repl['null_overlap_mean'])}`, `p={_fmt_p(repl['p_perm_overlap'])}`) in Replication.",
            f"- **Collective advection (T2):** Raw 5-min high-to-low liquidity advection `Adv(+1)` is `{adv_d_raw['adv_mean_hi_minus_lo']:+.5f}` (`p_shift={_fmt_p(adv_d_raw['p_shift'])}`) in Discovery and `{adv_r_raw['adv_mean_hi_minus_lo']:+.5f}` (`p_shift={_fmt_p(adv_r_raw['p_shift'])}`) in Replication; after removing each decile's own lag on market & AR(2), `Adv(+1)` drops to `{adv_d_c3['adv_mean_hi_minus_lo']:+.5f}` (Discovery) and `{adv_r_c3['adv_mean_hi_minus_lo']:+.5f}` (Replication).",
            f"- **MF Gate Verdict:** `{verdict}`. Pairwise minute lead-lag {'persists above the circular-shift null after C3 delay removal' if verdict == 'PASS_PAIRWISE_GATE' else 'does NOT clear the persistence gate after C3 own-lag removal; any cross-stock lead-lag is primarily collective / common-factor price delay rather than persistent stock-pair coupling'}.",
            "",
            "## 6. Artifacts",
            "",
            f"- [`dr8_summary.json`](file:///D:/quant/research_reframe/l7/dr/DR8/results/dr8_summary.json)",
            f"- [`dr8_monthly_transitions.csv`](file:///D:/quant/research_reframe/l7/dr/DR8/results/dr8_monthly_transitions.csv)",
            f"- [`dr8_advection.csv`](file:///D:/quant/research_reframe/l7/dr/DR8/results/dr8_advection.csv)",
            f"- Elapsed: `{elapsed:.1f}s`, RSS: `{rss_now:.2f} GiB`.",
        ]
    )
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 6. Log to attempts.jsonl and ideas.csv / experiments.csv (check next free IDs right before writing!)
    idea_id = _next_free_csv_id(IDEAS_CSV_PATH, "I")
    exp_id = _next_free_csv_id(EXPERIMENTS_CSV_PATH, "E")
    today_str = dt.date.today().isoformat()

    log_attempt(
        "l7_dr",
        {
            "test_id": "DR8",
            "status": "completed",
            "verdict": verdict,
            "prereg_sha256": prereg_sha,
            "disc_c3_overlap": disc["obs_same_sign_overlap"],
            "disc_null_overlap": disc["null_overlap_mean"],
            "disc_p_perm_overlap": disc["p_perm_overlap"],
            "repl_c3_overlap": repl["obs_same_sign_overlap"],
            "repl_null_overlap": repl["null_overlap_mean"],
            "repl_p_perm_overlap": repl["p_perm_overlap"],
            "disc_raw_adv1": adv_d_raw["adv_mean_hi_minus_lo"],
            "repl_raw_adv1": adv_r_raw["adv_mean_hi_minus_lo"],
            "elapsed_sec": round(elapsed, 2),
        },
        experiment=exp_id,
        idea_id=idea_id,
        fits=0,
    )
    append_idea_csv(
        idea_id,
        date_str=today_str,
        source="Dream v2 (O4 C1/C3 + O1 T2)",
        category="跨股联动/分钟普查",
        content="DR8 分钟级领先滞后普查：2020-2021发现、2022-2024复现，5分钟bar扣除市场与PIT行业自身滞后(C3)后检验前1%股票对月度持续性及规模/流动性轴平流(T2)",
        status="已测-有效" if verdict == "PASS_PAIRWISE_GATE" else "已测-无效",
        related_exps=exp_id,
        summary=(
            f"DR8 {verdict}: C3残差Top1%同向月度重合 发现{disc['obs_same_sign_overlap']*100:.2f}% vs 零{disc['null_overlap_mean']*100:.2f}%(p={disc['p_perm_overlap']:.4f}), "
            f"复现{repl['obs_same_sign_overlap']*100:.2f}% vs 零{repl['null_overlap_mean']*100:.2f}%(p={repl['p_perm_overlap']:.4f}); "
            f"流动性轴raw平流Adv(+1) 发现{adv_d_raw['adv_mean_hi_minus_lo']:+.4f}/复现{adv_r_raw['adv_mean_hi_minus_lo']:+.4f}"
        ),
        next_step="决定MF是否值得投入GPU及是否需改用组/延迟基线",
    )
    append_experiment_csv(
        exp_id,
        date_str=today_str,
        name="DR8 分钟级领先滞后普查(2020-2021发现/2022-2024复现,5m)",
        ideas=idea_id,
        metric="C3残差Top1%配对月度同向重合率 vs 循环平移零分布 + 流动性轴平流",
        result=(
            f"Disc Ov={disc['obs_same_sign_overlap']*100:.2f}% vs {disc['null_overlap_mean']*100:.2f}%(p={disc['p_perm_overlap']:.4f}), "
            f"Repl Ov={repl['obs_same_sign_overlap']*100:.2f}% vs {repl['null_overlap_mean']*100:.2f}%(p={repl['p_perm_overlap']:.4f}), "
            f"Adv1 raw={adv_d_raw['adv_mean_hi_minus_lo']:+.4f}/{adv_r_raw['adv_mean_hi_minus_lo']:+.4f}"
        ),
        conclusion=f"{verdict} (2022-2024仅描述性/候选)",
        report_path=str(REPORT_PATH),
    )

    print(f"[DR8] Complete in {elapsed:.1f}s | Verdict={verdict} | Logged {idea_id}/{exp_id}")


if __name__ == "__main__":
    main()
