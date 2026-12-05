"""Rolling role metrics, Big-6 sanity check, distinctive-role detection, and HAC persistence tests.

All computations are strictly causal and never interpolate across missing values.
"""
from __future__ import annotations

import datetime as dt
import math
from typing import Any

import numpy as np
import polars as pl
from scipy import stats

from .config import (
    FWD_END_OFFSET,
    METRICS,
    SEVERE_DOWN_THRESH,
    STUDY_START_DATE,
    WINDOWS,
)

# Minimum severe down-days (< -1%) required per window to emit down_day_up_share & down_day_excess_ret
MIN_DN1_BY_WINDOW: dict[int, int] = {
    20: 1,
    21: 1,
    60: 3,
    120: 5,
}
MIN_REG_OBS: int = 5
VAR_EPS: float = 1e-10
DC_DENOM_EPS: float = -1e-6


def _ols_slope_masked(
    x: np.ndarray,
    Y: np.ndarray,
    mask: np.ndarray,
    min_obs: int = MIN_REG_OBS,
) -> np.ndarray:
    """Vectorized OLS slope (with intercept) of each column of Y (W, G) on x (W,) over boolean mask (W, G)."""
    w_f = mask.astype(np.float64)
    n = w_f.sum(axis=0)  # (G,)
    safe_n = np.where(n > 0, n, 1.0)

    x_2d = x[:, None]
    y_zero = np.where(mask, Y, 0.0)
    x_zero = np.where(mask, x_2d, 0.0)

    mx = x_zero.sum(axis=0) / safe_n
    my = y_zero.sum(axis=0) / safe_n

    dx = np.where(mask, x_2d - mx[None, :], 0.0)
    dy = np.where(mask, Y - my[None, :], 0.0)

    sxx = (dx * dx).sum(axis=0)
    sxy = (dx * dy).sum(axis=0)

    ok = (n >= min_obs) & (sxx > VAR_EPS)
    out = np.full(Y.shape[1], np.nan, dtype=np.float64)
    out[ok] = sxy[ok] / sxx[ok]
    return out


def _window_role_metrics(
    mw: np.ndarray,
    rw: np.ndarray,
    active_end: np.ndarray,
    W: int,
    min_dn1: int,
) -> dict[str, np.ndarray]:
    """Compute all 5 role metrics for a single window (W, G) against index vector mw (W,)."""
    G = rw.shape[1]
    valid_g = np.isfinite(rw) & np.isfinite(mw)[:, None]
    valid_cnt = valid_g.sum(axis=0)
    min_cov = math.ceil(0.8 * W)
    cov_ok = active_end & (valid_cnt >= min_cov)

    # 1. Up-beta (index > 0)
    up_mask = valid_g & (mw[:, None] > 0.0)
    up_beta = _ols_slope_masked(mw, rw, up_mask, min_obs=MIN_REG_OBS)
    up_beta = np.where(cov_ok, up_beta, np.nan)

    # 2. Down-beta (index < 0)
    dn_mask = valid_g & (mw[:, None] < 0.0)
    down_beta = _ols_slope_masked(mw, rw, dn_mask, min_obs=MIN_REG_OBS)
    down_beta = np.where(cov_ok, down_beta, np.nan)

    # 3. Downside capture (compounded return ratio on index < 0 days)
    n_dn = dn_mask.sum(axis=0)
    # Safe log1p sum for exact compounded product over masked days
    g_log = np.where(dn_mask, np.log1p(np.clip(np.where(dn_mask, rw, 0.0), -0.999999, None)), 0.0)
    m_log = np.where(dn_mask, np.log1p(np.clip(np.where(dn_mask, mw[:, None], 0.0), -0.999999, None)), 0.0)
    g_cum = np.expm1(g_log.sum(axis=0))
    m_cum = np.expm1(m_log.sum(axis=0))
    dc_ok = cov_ok & (n_dn >= MIN_REG_OBS) & (m_cum < DC_DENOM_EPS)
    downside_capture = np.full(G, np.nan, dtype=np.float64)
    downside_capture[dc_ok] = g_cum[dc_ok] / m_cum[dc_ok]

    # 4 & 5. Severe down-day (< -1%) up-share and excess return
    dn1_mask = valid_g & (mw[:, None] < SEVERE_DOWN_THRESH)
    n_dn1 = dn1_mask.sum(axis=0)
    dn1_ok = cov_ok & (n_dn1 >= min_dn1)
    safe_dn1 = np.where(n_dn1 > 0, n_dn1, 1.0)

    up_on_dn1 = (dn1_mask & (rw > 0.0)).sum(axis=0) / safe_dn1
    excess_sum = np.where(dn1_mask, rw - mw[:, None], 0.0).sum(axis=0)
    excess_mean = excess_sum / safe_dn1

    down_day_up_share = np.where(dn1_ok, up_on_dn1, np.nan)
    down_day_excess_ret = np.where(dn1_ok, excess_mean, np.nan)

    return {
        "up_beta": up_beta,
        "down_beta": down_beta,
        "downside_capture": downside_capture,
        "down_day_up_share": down_day_up_share,
        "down_day_excess_ret": down_day_excess_ret,
    }


def compute_rolling_roles(
    R: np.ndarray,
    idx_r: np.ndarray,
    W: int,
) -> dict[str, np.ndarray]:
    """Compute strictly causal trailing W-day rolling role metrics for every date t in 0..T-1.

    At index t, uses window [t - W + 1, t] (inclusive, length W).
    Requires group to be active (finite return) on day t and have >= ceil(0.8*W) valid days in window.
    """
    T, G = R.shape
    out: dict[str, np.ndarray] = {m: np.full((T, G), np.nan, dtype=np.float64) for m in METRICS}
    min_dn1 = MIN_DN1_BY_WINDOW.get(W, max(1, W // 20))

    for t in range(W - 1, T):
        s = t - W + 1
        res = _window_role_metrics(
            mw=idx_r[s : t + 1],
            rw=R[s : t + 1, :],
            active_end=np.isfinite(R[t, :]),
            W=W,
            min_dn1=min_dn1,
        )
        for m in METRICS:
            out[m][t, :] = res[m]
    return out


def compute_forward_roles(
    R: np.ndarray,
    idx_r: np.ndarray,
    fwd_end_offset: int = FWD_END_OFFSET,
) -> dict[str, np.ndarray]:
    """Compute forward role metrics over [t, t + fwd_end_offset] (21 trading days inclusive).

    Stored at index t. Used strictly as persistence-test target paired with causal [t - W, t - 1] at t - 1.
    """
    T, G = R.shape
    fwd_len = fwd_end_offset + 1  # 21 trading days: t, t+1, ..., t+20
    out: dict[str, np.ndarray] = {m: np.full((T, G), np.nan, dtype=np.float64) for m in METRICS}
    min_dn1 = MIN_DN1_BY_WINDOW.get(fwd_len, 1)

    for t in range(0, T - fwd_end_offset):
        e = t + fwd_len
        # Active at start of forward window t
        res = _window_role_metrics(
            mw=idx_r[t:e],
            rw=R[t:e, :],
            active_end=np.isfinite(R[t, :]),
            W=fwd_len,
            min_dn1=min_dn1,
        )
        for m in METRICS:
            out[m][t, :] = res[m]
    return out


def newey_west_mean_test(
    values: np.ndarray,
    maxlags: int,
    time_indices: np.ndarray | None = None,
) -> dict[str, float]:
    """Mean, Newey-West HAC SE, t-stat, and two-sided p-value (Bartlett kernel).

    If `time_indices` is provided, lag `l` matches exact separation `t_i - t_j == l`,
    avoiding false adjacency across skipped NaN dates.
    """
    v = np.asarray(values, dtype=np.float64)
    if time_indices is None:
        mask = np.isfinite(v)
        v = v[mask]
        t_idx = np.arange(len(v), dtype=np.int64)
    else:
        t_arr = np.asarray(time_indices, dtype=np.int64)
        mask = np.isfinite(v)
        v = v[mask]
        t_idx = t_arr[mask]

    n = len(v)
    if n < 5:
        return {
            "n": int(n),
            "mean": float("nan"),
            "se_hac": float("nan"),
            "t_hac": float("nan"),
            "p_hac": float("nan"),
        }

    mean_val = float(np.mean(v))
    e = v - mean_val
    gamma0 = float(np.dot(e, e) / n)

    if maxlags <= 0:
        lrv = gamma0
    else:
        # Map time_index -> position in e for O(n * maxlags) exact lag matching
        pos_map = {int(t): i for i, t in enumerate(t_idx)}
        lrv = gamma0
        eff_lags = min(int(maxlags), n - 1)
        for lag in range(1, eff_lags + 1):
            w = 1.0 - lag / (eff_lags + 1.0)
            s = 0.0
            for i, t in enumerate(t_idx):
                j = pos_map.get(int(t) - lag)
                if j is not None:
                    s += e[i] * e[j]
            gamma_l = s / n
            lrv += 2.0 * w * gamma_l

    lrv = max(lrv, 1e-18)
    se = math.sqrt(lrv / n)
    t_stat = mean_val / se if se > 0 else float("nan")
    p_val = float(2.0 * (1.0 - stats.norm.cdf(abs(t_stat)))) if math.isfinite(t_stat) else float("nan")
    return {
        "n": int(n),
        "mean": mean_val,
        "se_hac": se,
        "t_hac": t_stat,
        "p_hac": p_val,
    }


def run_persistence_tests(
    dates: list[dt.date],
    group_ids: list[str],
    group_types: dict[str, str],
    rolling_by_w: dict[int, dict[str, np.ndarray]],
    fwd_roles: dict[str, np.ndarray],
    index_symbol: str,
    study_start: dt.date = STUDY_START_DATE,
) -> list[dict[str, Any]]:
    """Test whether role in [t - W, t - 1] predicts role in [t, t + 20] via cross-sectional Spearman rank corr."""
    T = len(dates)
    t_start = next((i for i, d in enumerate(dates) if d >= study_start), 0)
    t_end = T - FWD_END_OFFSET  # exclusive: t + 20 <= T - 1

    # Universes for cross-sectional rank correlation
    universes: dict[str, np.ndarray] = {
        "sw_all": np.array([i for i, g in enumerate(group_ids) if group_types[g] == "sw_all"], dtype=np.int32),
        "sw_core": np.array([i for i, g in enumerate(group_ids) if group_types[g] == "sw_core"], dtype=np.int32),
        "sw_rest": np.array([i for i, g in enumerate(group_ids) if group_types[g] == "sw_rest"], dtype=np.int32),
        "core_and_rest": np.array(
            [i for i, g in enumerate(group_ids) if group_types[g] in ("sw_core", "sw_rest")],
            dtype=np.int32,
        ),
    }

    rows: list[dict[str, Any]] = []
    min_cs_groups = 15

    for univ_name, col_idx in universes.items():
        for W in WINDOWS:
            past_dict = rolling_by_w[W]
            for metric in METRICS:
                X_mat = past_dict[metric]
                Y_mat = fwd_roles[metric]

                rhos = np.full(t_end - t_start, np.nan, dtype=np.float64)
                t_indices = np.arange(t_start, t_end, dtype=np.int64)
                n_grp_list: list[int] = []
                years = np.array([dates[t].year for t in range(t_start, t_end)], dtype=np.int32)

                for k, t in enumerate(range(t_start, t_end)):
                    if t - W < 0:
                        continue
                    x = X_mat[t - 1, col_idx]  # Strictly [t - W, t - 1]
                    y = Y_mat[t, col_idx]      # Strictly [t, t + 20]
                    ok = np.isfinite(x) & np.isfinite(y)
                    n_ok = int(ok.sum())
                    if n_ok < min_cs_groups:
                        continue
                    xv = x[ok]
                    yv = y[ok]
                    if np.std(xv) == 0.0 or np.std(yv) == 0.0:
                        continue
                    rho_val = float(stats.spearmanr(xv, yv).statistic)
                    if math.isfinite(rho_val):
                        rhos[k] = rho_val
                        n_grp_list.append(n_ok)

                valid_mask = np.isfinite(rhos)
                nw_20 = newey_west_mean_test(rhos, maxlags=20, time_indices=t_indices)
                nw_w = newey_west_mean_test(rhos, maxlags=max(20, W), time_indices=t_indices)

                # Non-overlapping 21-trading-day block subsample robustness check
                step = FWD_END_OFFSET + 1
                no_rhos = rhos[::step]
                no_valid = no_rhos[np.isfinite(no_rhos)]
                if len(no_valid) >= 5:
                    no_mean = float(np.mean(no_valid))
                    no_se = float(np.std(no_valid, ddof=1) / math.sqrt(len(no_valid)))
                    no_t = no_mean / no_se if no_se > 0 else float("nan")
                else:
                    no_mean, no_t = float("nan"), float("nan")

                # Subperiod means: 2019-2021 vs 2022-2024
                m_1921 = valid_mask & (years <= 2021)
                m_2224 = valid_mask & (years >= 2022)
                mean_1921 = float(np.mean(rhos[m_1921])) if m_1921.sum() > 0 else float("nan")
                mean_2224 = float(np.mean(rhos[m_2224])) if m_2224.sum() > 0 else float("nan")

                rows.append(
                    {
                        "index": index_symbol,
                        "universe": univ_name,
                        "W": int(W),
                        "metric": metric,
                        "n_total_days": int(t_end - t_start),
                        "n_valid_days": int(valid_mask.sum()),
                        "avg_n_groups": float(np.mean(n_grp_list)) if n_grp_list else 0.0,
                        "mean_rho": nw_20["mean"],
                        "median_rho": float(np.median(rhos[valid_mask])) if valid_mask.sum() > 0 else float("nan"),
                        "pct_pos": float((rhos[valid_mask] > 0.0).mean()) if valid_mask.sum() > 0 else float("nan"),
                        "se_hac_20": nw_20["se_hac"],
                        "t_hac_20": nw_20["t_hac"],
                        "p_hac_20": nw_20["p_hac"],
                        "se_hac_W": nw_w["se_hac"],
                        "t_hac_W": nw_w["t_hac"],
                        "p_hac_W": nw_w["p_hac"],
                        "nonoverlap_n": int(len(no_valid)),
                        "nonoverlap_mean": no_mean,
                        "nonoverlap_t": no_t,
                        "mean_rho_2019_2021": mean_1921,
                        "mean_rho_2022_2024": mean_2224,
                    }
                )
    return rows


def detect_distinctive_roles(
    dates: list[dt.date],
    group_ids: list[str],
    group_types: dict[str, str],
    rolling_by_w: dict[int, dict[str, np.ndarray]],
    index_symbol: str,
    study_start: dt.date = STUDY_START_DATE,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Identify persistent spells where down_beta < 0.5, down_beta < 0, or down_day_up_share > 0.50.

    Returns `(spell_rows, group_summary_rows)`.
    """
    t_start = next((i for i, d in enumerate(dates) if d >= study_start), 0)
    T = len(dates)

    # Minimum contiguous valid trading days for a spell to be called persistent
    min_spell_map: dict[tuple[int, str], int] = {
        (120, "down_beta_lt_0_5"): 40,
        (120, "down_beta_neg"): 20,
        (120, "up_share_gt_50"): 40,
        (60, "down_beta_lt_0_5"): 30,
        (60, "down_beta_neg"): 15,
        (60, "up_share_gt_50"): 30,
        (20, "down_beta_lt_0_5"): 20,
        (20, "down_beta_neg"): 10,
        (20, "up_share_gt_50"): 20,
    }

    criteria = [
        ("down_beta_lt_0_5", "down_beta", lambda a: a < 0.5, "min"),
        ("down_beta_neg", "down_beta", lambda a: a < 0.0, "min"),
        ("up_share_gt_50", "down_day_up_share", lambda a: a > 0.50, "max"),
    ]

    spell_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    for W in WINDOWS:
        rm = rolling_by_w[W]
        for g_idx, gid in enumerate(group_ids):
            gtype = group_types[gid]
            if gtype == "special_sensitivity":
                continue
            for crit_name, metric_name, pred_fn, ext_mode in criteria:
                arr = rm[metric_name][t_start:T, g_idx]
                valid = np.isfinite(arr)
                n_valid = int(valid.sum())
                if n_valid == 0:
                    continue
                hit = valid & pred_fn(arr)
                n_hit = int(hit.sum())
                pct_hit = n_hit / n_valid
                min_len = min_spell_map[(W, crit_name)]

                # Extract exact contiguous runs (strictly broken by False or NaN)
                runs: list[tuple[int, int]] = []
                in_run = False
                r0 = 0
                for k in range(len(hit)):
                    if hit[k] and not in_run:
                        in_run = True
                        r0 = k
                    elif not hit[k] and in_run:
                        in_run = False
                        runs.append((r0, k - 1))
                if in_run:
                    runs.append((r0, len(hit) - 1))

                longest_len = 0
                longest_span = ("", "")
                for a, b in runs:
                    length = b - a + 1
                    if length > longest_len:
                        longest_len = length
                        longest_span = (str(dates[t_start + a]), str(dates[t_start + b]))
                    if length >= min_len:
                        seg = arr[a : b + 1]
                        start_idx = t_start + a
                        end_idx = t_start + b
                        onset_idx = max(0, start_idx - W + 1)
                        spell_rows.append(
                            {
                                "index": index_symbol,
                                "W": int(W),
                                "criterion": crit_name,
                                "metric": metric_name,
                                "group_id": gid,
                                "group_type": gtype,
                                "spell_start": str(dates[start_idx]),
                                "spell_end": str(dates[end_idx]),
                                "window_onset": str(dates[onset_idx]),
                                "n_days": int(length),
                                "mean_val": float(np.mean(seg)),
                                "extreme_val": float(np.min(seg) if ext_mode == "min" else np.max(seg)),
                            }
                        )

                summary_rows.append(
                    {
                        "index": index_symbol,
                        "W": int(W),
                        "criterion": crit_name,
                        "group_id": gid,
                        "group_type": gtype,
                        "n_valid_days": n_valid,
                        "n_days_met": n_hit,
                        "pct_days_met": float(pct_hit),
                        "n_persistent_spells": int(sum(1 for a, b in runs if (b - a + 1) >= min_len)),
                        "longest_spell_days": int(longest_len),
                        "longest_spell_start": longest_span[0],
                        "longest_spell_end": longest_span[1],
                        "mean_all_days": float(np.nanmean(arr)),
                    }
                )
    return spell_rows, summary_rows


def compute_big6_sanity_check(
    dates: list[dt.date],
    group_ids: list[str],
    R: np.ndarray,
    idx_ret_by_sym: dict[str, np.ndarray],
    stock_df: pl.DataFrame,
    big6_symbols: tuple[str, ...],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Compute annual & pooled 2020-2024 sanity-check tables for Big-6 State Banks vs SSE & CSI 300."""
    date_arr = np.array(dates)
    years = np.array([d.year for d in dates], dtype=np.int32)
    gid_to_col = {g: i for i, g in enumerate(group_ids)}

    summary_rows: list[dict[str, Any]] = []
    for idx_sym, idx_r in idx_ret_by_sym.items():
        for variant in ("BIG6_BANKS", "BIG6_BANKS_TAW"):
            if variant not in gid_to_col:
                continue
            gr = R[:, gid_to_col[variant]]
            periods: list[tuple[str, np.ndarray]] = [
                (str(yr), years == yr) for yr in range(2019, 2025)
            ] + [("2020-2024", (years >= 2020) & (years <= 2024)), ("2019-2024", years >= 2019)]

            for pname, pmask in periods:
                ok = pmask & np.isfinite(gr) & np.isfinite(idx_r)
                r_g = gr[ok]
                r_m = idx_r[ok]
                n_all = len(r_g)
                if n_all < 10:
                    continue

                # Up/down betas & downside capture over the full period
                up_m = r_m > 0.0
                dn_m = r_m < 0.0
                up_b = (
                    float(np.cov(r_m[up_m], r_g[up_m], ddof=0)[0, 1] / np.var(r_m[up_m]))
                    if up_m.sum() >= 5 and np.var(r_m[up_m]) > VAR_EPS
                    else float("nan")
                )
                dn_b = (
                    float(np.cov(r_m[dn_m], r_g[dn_m], ddof=0)[0, 1] / np.var(r_m[dn_m]))
                    if dn_m.sum() >= 5 and np.var(r_m[dn_m]) > VAR_EPS
                    else float("nan")
                )
                dc_num = float(np.expm1(np.sum(np.log1p(r_g[dn_m]))))
                dc_den = float(np.expm1(np.sum(np.log1p(r_m[dn_m]))))
                dc = dc_num / dc_den if dc_den < DC_DENOM_EPS else float("nan")

                # Severe down days (< -1%)
                dn1 = r_m < SEVERE_DOWN_THRESH
                n_dn1 = int(dn1.sum())
                if n_dn1 > 0:
                    idx_dn1_mean = float(np.mean(r_m[dn1]) * 100.0)
                    grp_dn1_mean = float(np.mean(r_g[dn1]) * 100.0)
                    exc = (r_g[dn1] - r_m[dn1]) * 100.0
                    exc_mean = float(np.mean(exc))
                    exc_med = float(np.median(exc))
                    up_sh = float(np.mean(r_g[dn1] > 0.0) * 100.0)
                else:
                    idx_dn1_mean = grp_dn1_mean = exc_mean = exc_med = up_sh = float("nan")

                summary_rows.append(
                    {
                        "index": idx_sym,
                        "variant": variant,
                        "period": pname,
                        "n_days": n_all,
                        "n_dn1": n_dn1,
                        "idx_dn1_mean_pct": idx_dn1_mean,
                        "grp_dn1_mean_pct": grp_dn1_mean,
                        "excess_dn1_mean_pp": exc_mean,
                        "excess_dn1_med_pp": exc_med,
                        "up_share_dn1_pct": up_sh,
                        "up_beta": up_b,
                        "down_beta": dn_b,
                        "downside_capture": dc,
                    }
                )

    # Individual Big-6 bank breakdown on SSE < -1% days (2020-2024)
    sse_df = pl.DataFrame({"date": dates, "sse_ret": idx_ret_by_sym["sh000001"]})
    b6_stock = (
        stock_df.filter(
            pl.col("symbol").is_in(list(big6_symbols))
            & pl.col("ret_1d").is_not_null()
            & (pl.col("date") >= pl.lit(dt.date(2020, 1, 1)))
        )
        .join(sse_df, on="date", how="inner")
    )
    indiv_rows: list[dict[str, Any]] = []
    for sym in big6_symbols:
        sub = b6_stock.filter(pl.col("symbol") == sym)
        rg = sub["ret_1d"].to_numpy()
        rm = sub["sse_ret"].to_numpy()
        dn1 = rm < SEVERE_DOWN_THRESH
        dn = rm < 0.0
        dn_b = (
            float(np.cov(rm[dn], rg[dn], ddof=0)[0, 1] / np.var(rm[dn]))
            if dn.sum() >= 5
            else float("nan")
        )
        indiv_rows.append(
            {
                "symbol": sym,
                "n_days_2020_2024": int(len(rg)),
                "n_sse_dn1": int(dn1.sum()),
                "excess_dn1_mean_pp": float(np.mean((rg[dn1] - rm[dn1]) * 100.0)),
                "up_share_dn1_pct": float(np.mean(rg[dn1] > 0.0) * 100.0),
                "down_beta_2020_2024": dn_b,
            }
        )

    return summary_rows, indiv_rows
