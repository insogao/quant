"""Causal trend-cycle episode detector and frozen-curve abnormal premium decomposition (PREREG v1.0 §4).

Exact specification from CB_PREM_PREREG_v1.0.md §4:
- Cross-sectional premium curve `f_t(m)` fitted daily via OLS on the fixed-knot
  restricted cubic spline of `m = log(conversion_value / 100)` (reusing `cb_research.factors.spline_basis`).
- Abnormal premium inside an episode starting on day `t0`:
    `abn_frozen_t = log(1 + prem_t) - f_{t0}(m_t)`
  Decomposed identically as:
    `abn_frozen_t = [f_t(m_t) - f_{t0}(m_t)] + [log(1 + prem_t) - f_t(m_t)]`
                  = `curve_shift_t` + `idio_resid_t`
- Causal episode rules:
    * Start day `t0`: not currently in an episode, >= 10 trading days cooldown completed
      after previous episode's end day (`session_idx - last_end_idx > 10`),
      `MA5_slope > 0`, `amount_5 / amount_20 > 1.2`, and bond is eligible (`close >= 100`).
    * End day `t_end`: first day after `t0` where `MA5_slope <= 0` for 2 consecutive trading days
      (or bond ceases to have a valid quote).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from cb_research.factors import spline_basis

BENCHMARK_PARITIES = (80.0, 100.0, 120.0, 140.0)


def fit_daily_premium_curves(
    panel_df: pd.DataFrame,
    *,
    min_bonds: int = 30,
    min_bond_price: float = 100.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit daily cross-sectional spline `log(1 + prem) ~ spline_basis(log(parity / 100))`.

    Strictly cross-sectional on day `t` (zero future information).
    Returns:
      - `curve_coefs`: DataFrame indexed by `trading_date` with columns `b0..b{k-1}`, `n_bonds`, `resid_sd`,
        plus evaluated curve levels at benchmark parities `curve_p80`, `curve_p100`, `curve_p120`, `curve_p140`
        (in percentage points: `expm1(f_t(log(P/100))) * 100`).
      - `panel_fitted`: copy of `panel_df` with `log_parity`, `log_prem`, `curve_fit_t`, `idio_resid_t`.
    """
    df = panel_df.copy()
    valid_m = df["pit_conversion_value"].gt(0) & np.isfinite(df["pit_conversion_value"])
    valid_y = df["pit_premium_pct"].gt(-100.0) & np.isfinite(df["pit_premium_pct"])

    df["log_parity"] = np.where(valid_m, np.log(df["pit_conversion_value"] / 100.0), np.nan)
    df["log_prem"] = np.where(valid_y, np.log1p(df["pit_premium_pct"] / 100.0), np.nan)

    fit_mask = (
        df["eligible_clean"].fillna(False).astype(bool)
        & df["bond_close"].ge(min_bond_price)
        & valid_m
        & valid_y
    )

    bench_X = spline_basis(np.log(np.array(BENCHMARK_PARITIES) / 100.0))
    coef_rows = []
    curve_fit = np.full(len(df), np.nan, dtype=np.float64)

    for dt, idx in df.groupby("trading_date", sort=True).indices.items():
        sub_fit = idx[fit_mask.to_numpy()[idx]]
        if len(sub_fit) < min_bonds:
            continue
        x_fit = spline_basis(df["log_parity"].to_numpy()[sub_fit])
        y_fit = df["log_prem"].to_numpy()[sub_fit]
        beta, _, _, _ = np.linalg.lstsq(x_fit, y_fit, rcond=1e-10)
        resid_fit = y_fit - x_fit @ beta

        # Evaluate on all rows of day dt with finite log_parity
        sub_valid = idx[valid_m.to_numpy()[idx]]
        if len(sub_valid) > 0:
            x_all = spline_basis(df["log_parity"].to_numpy()[sub_valid])
            curve_fit[sub_valid] = x_all @ beta

        bench_vals = np.expm1(bench_X @ beta) * 100.0
        row = {
            "trading_date": dt,
            "n_bonds": int(len(sub_fit)),
            "resid_sd": float(np.std(resid_fit)),
        }
        for j, bj in enumerate(beta):
            row[f"b{j}"] = float(bj)
        for p_val, cv in zip(BENCHMARK_PARITIES, bench_vals):
            row[f"curve_p{int(p_val)}"] = float(cv)
        coef_rows.append(row)

    coef_df = pd.DataFrame(coef_rows)
    if not coef_df.empty:
        coef_df = coef_df.sort_values("trading_date").reset_index(drop=True)

    df["curve_fit_t"] = curve_fit
    df["idio_resid_t"] = df["log_prem"] - df["curve_fit_t"]
    return coef_df, df


def detect_causal_episodes_for_bond(
    ma5_slope: np.ndarray,
    amount_ratio: np.ndarray,
    eligible_start: np.ndarray,
    has_quote: np.ndarray,
    *,
    amount_ratio_threshold: float = 1.2,
    cooldown_days: int = 10,
    end_neg_days: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal episode detector for a single bond's ordered trading sessions.

    Rules (PREREG v1.0 §4):
      - Start at index `i`: not in episode, `i - last_end_idx > cooldown_days`,
        `eligible_start[i]`, `ma5_slope[i] > 0`, `amount_ratio[i] > amount_ratio_threshold`.
      - End at index `i` (with `i > start_idx`): either `~has_quote[i]` OR
        `consec_nonpos >= end_neg_days` where `ma5_slope[i] <= 0`.

    Returns:
      - `episode_id`: int array (-1 when outside any episode, 0, 1, 2, ... inside episodes)
      - `day_since_start`: int array (-1 outside, 0 on start day `t0`, 1, 2, ...)
    """
    n = len(ma5_slope)
    ep_id = np.full(n, -1, dtype=np.int32)
    day_num = np.full(n, -1, dtype=np.int32)

    in_ep = False
    cur_ep = -1
    start_idx = -1
    last_end_idx = -10**9
    consec_nonpos = 0

    for i in range(n):
        s = ma5_slope[i]
        ar = amount_ratio[i]
        elig = bool(eligible_start[i])
        hq = bool(has_quote[i])

        if not in_ep:
            if (
                (i - last_end_idx) > cooldown_days
                and elig
                and hq
                and np.isfinite(s)
                and np.isfinite(ar)
                and (s > 0.0)
                and (ar > amount_ratio_threshold)
            ):
                cur_ep += 1
                in_ep = True
                start_idx = i
                consec_nonpos = 0
                ep_id[i] = cur_ep
                day_num[i] = 0
        else:
            if not hq:
                # Bond lost quote / exited: close episode at previous day, set cooldown from i
                in_ep = False
                last_end_idx = i - 1
                consec_nonpos = 0
                continue

            ep_id[i] = cur_ep
            day_num[i] = i - start_idx

            if np.isfinite(s) and s <= 0.0:
                consec_nonpos += 1
            elif np.isfinite(s) and s > 0.0:
                consec_nonpos = 0

            if consec_nonpos >= end_neg_days:
                in_ep = False
                last_end_idx = i
                consec_nonpos = 0

    return ep_id, day_num


def build_trend_episodes(
    panel_fitted: pd.DataFrame,
    curve_coefs: pd.DataFrame,
    *,
    amount_ratio_threshold: float = 1.2,
    cooldown_days: int = 10,
    end_neg_days: int = 2,
    min_bond_price: float = 100.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run causal episode detection across all bonds and compute frozen-curve abnormal premiums.

    Returns:
      - `ep_obs`: one row per (episode, trading_date) with `abn_frozen`, `delta_abn_frozen`,
        `curve_shift`, `idio_resid`, `delta_idio`, `raw_prem`, `delta_raw_prem`, `start_prem_tier`.
      - `ep_summary`: one row per episode with start/end dates, duration, starting tier,
        cum stock/bond returns, max call counter, etc.
    """
    df = panel_fitted.sort_values(["bond_code", "trading_date"]).reset_index(drop=True)
    beta_cols = [c for c in curve_coefs.columns if c.startswith("b") and c[1:].isdigit()]
    coef_map = curve_coefs.set_index("trading_date")[beta_cols]

    eligible_start_all = (
        df["eligible_clean"].fillna(False).astype(bool)
        & df["bond_close"].ge(min_bond_price)
        & df["log_parity"].notna()
        & df["log_prem"].notna()
        & df["trading_date"].isin(coef_map.index)
    ).to_numpy()
    has_quote_all = (df["has_quote"].fillna(False).astype(bool) & df["log_parity"].notna() & df["log_prem"].notna()).to_numpy()
    ma5_all = df["stock_ma5_slope"].to_numpy(dtype=np.float64)
    ar_all = df["stock_amount_ratio"].to_numpy(dtype=np.float64)

    global_ep_id = np.full(len(df), -1, dtype=np.int32)
    day_since = np.full(len(df), -1, dtype=np.int32)
    next_ep_offset = 0

    for _, pos in df.groupby("bond_code", sort=False).indices.items():
        local_ep, local_day = detect_causal_episodes_for_bond(
            ma5_all[pos],
            ar_all[pos],
            eligible_start_all[pos],
            has_quote_all[pos],
            amount_ratio_threshold=amount_ratio_threshold,
            cooldown_days=cooldown_days,
            end_neg_days=end_neg_days,
        )
        valid = local_ep >= 0
        if valid.any():
            global_ep_id[pos[valid]] = local_ep[valid] + next_ep_offset
            day_since[pos[valid]] = local_day[valid]
            next_ep_offset += int(local_ep[valid].max()) + 1

    mask = global_ep_id >= 0
    obs = df.loc[
        mask,
        [
            "bond_code",
            "underlying_code",
            "trading_date",
            "segment",
            "bond_close",
            "stock_adj_close",
            "pit_conversion_value",
            "pit_premium_pct",
            "log_parity",
            "log_prem",
            "curve_fit_t",
            "idio_resid_t",
            "call_count_window",
            "call_trigger_days",
            "call_triggered_mech",
            "stock_ma5_slope",
            "stock_amount_ratio",
        ],
    ].copy()
    obs["episode_id"] = global_ep_id[mask]
    obs["day_since_start"] = day_since[mask]

    if obs.empty:
        return obs, pd.DataFrame()

    # Attach episode start-day (t0) metadata
    starts = obs[obs["day_since_start"] == 0][
        [
            "episode_id",
            "trading_date",
            "pit_premium_pct",
            "pit_conversion_value",
            "bond_close",
            "stock_adj_close",
            "idio_resid_t",
            "call_count_window",
        ]
    ].rename(
        columns={
            "trading_date": "t0_date",
            "pit_premium_pct": "t0_premium_pct",
            "pit_conversion_value": "t0_parity",
            "bond_close": "t0_bond_close",
            "stock_adj_close": "t0_stock_adj_close",
            "idio_resid_t": "t0_idio_resid",
            "call_count_window": "t0_call_count",
        }
    )
    obs = obs.merge(starts, on="episode_id", how="left")

    # Compute frozen-curve fit f_{t0}(m_t) vectorized
    beta_t0 = coef_map.reindex(obs["t0_date"]).to_numpy(dtype=np.float64)
    X_mt = spline_basis(obs["log_parity"].to_numpy(dtype=np.float64))
    obs["curve_fit_frozen_t0"] = np.sum(X_mt * beta_t0, axis=1)

    # Exact decomposition: abn_frozen_t = curve_shift_t + idio_resid_t
    obs["abn_frozen"] = obs["log_prem"] - obs["curve_fit_frozen_t0"]
    obs["curve_shift"] = obs["curve_fit_t"] - obs["curve_fit_frozen_t0"]
    obs["delta_abn_frozen"] = obs["abn_frozen"] - obs["t0_idio_resid"]
    obs["delta_idio"] = obs["idio_resid_t"] - obs["t0_idio_resid"]
    obs["delta_raw_prem_pp"] = obs["pit_premium_pct"] - obs["t0_premium_pct"]

    # Also express abnormal premium & components in approximate percentage points (expm1 * 100)
    obs["abn_frozen_pp"] = np.expm1(obs["abn_frozen"]) * 100.0
    obs["delta_abn_frozen_pp"] = np.expm1(obs["delta_abn_frozen"]) * 100.0
    obs["curve_shift_pp"] = np.expm1(obs["curve_shift"]) * 100.0
    obs["delta_idio_pp"] = np.expm1(obs["delta_idio"]) * 100.0

    # Cumulative returns since t0
    obs["cum_bond_ret"] = obs["bond_close"] / obs["t0_bond_close"] - 1.0
    obs["cum_stock_ret"] = obs["stock_adj_close"] / obs["t0_stock_adj_close"] - 1.0

    # Starting premium tiers (PREREG §4: 0-20 / 20-40 / 40%+ plus <0)
    obs["start_tier_prereg"] = pd.cut(
        obs["t0_premium_pct"],
        bins=[-np.inf, 0.0, 20.0, 40.0, np.inf],
        labels=["<0%", "0-20%", "20-40%", "40%+"],
        right=False,
    ).astype(str)
    obs["start_tier_fine"] = pd.cut(
        obs["t0_premium_pct"],
        bins=[-np.inf, 0.0, 10.0, 20.0, 30.0, 50.0, np.inf],
        labels=["<0%", "0-10%", "10-20%", "20-30%", "30-50%", "50%+"],
        right=False,
    ).astype(str)

    # Episode summary
    ep_summary = (
        obs.groupby("episode_id", sort=True)
        .agg(
            bond_code=("bond_code", "first"),
            underlying_code=("underlying_code", "first"),
            segment=("segment", "first"),
            t0_date=("t0_date", "first"),
            end_date=("trading_date", "last"),
            duration_days=("day_since_start", "max"),
            n_obs=("day_since_start", "size"),
            t0_premium_pct=("t0_premium_pct", "first"),
            t0_parity=("t0_parity", "first"),
            start_tier_prereg=("start_tier_prereg", "first"),
            start_tier_fine=("start_tier_fine", "first"),
            end_cum_bond_ret=("cum_bond_ret", "last"),
            end_cum_stock_ret=("cum_stock_ret", "last"),
            max_delta_abn_frozen=("delta_abn_frozen", "max"),
            end_delta_abn_frozen=("delta_abn_frozen", "last"),
            max_call_count=("call_count_window", "max"),
            any_call_triggered=("call_triggered_mech", "any"),
        )
        .reset_index()
    )
    return obs.reset_index(drop=True), ep_summary
