"""Step 2 daily descriptive analytics:
  (a) Daily "bond % move per 1% stock move" by lagged premium tier & moneyness
  (b) Causal trend-cycle premium paths (raw, frozen-t0 abnormal, idiosyncratic, market curve shift)
  (c) Negative-premium conversion arbitrage frequency, stratification, and unhedged T+1 PnL

Strictly development window 2020-01-01..2026-09-30. No hypothesis tests (E-H2, T-H1/2/3).
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cb_research.prem.config import (
    DAILY_END,
    DAILY_START,
    PREM_OUT,
    current_rss_gb,
    log_attempt,
)
from cb_research.prem.episodes import build_trend_episodes, fit_daily_premium_curves
from cb_research.prem.panel_loader import build_daily_panel

PREM_BINS = [-np.inf, 0.0, 10.0, 20.0, 30.0, 50.0, np.inf]
PREM_LABELS = ["<0%", "0-10%", "10-20%", "20-30%", "30-50%", "50%+"]

MONEYNESS_BINS = [-np.inf, 80.0, 100.0, 120.0, 140.0, np.inf]
MONEYNESS_LABELS = ["<80", "80-100", "100-120", "120-140", "140%+"]


def _ratio_stats(sub: pd.DataFrame, ratio_col: str = "elast_ratio") -> dict[str, Any]:
    """Compute distribution quantiles of bond% / stock% ratio plus OLS beta on sub."""
    r = sub[ratio_col].dropna().to_numpy(dtype=np.float64)
    n = len(r)
    if n == 0:
        return dict(n=0, p10=np.nan, p25=np.nan, median=np.nan, p75=np.nan, p90=np.nan, iqr=np.nan, mean_clip=np.nan)
    q10, q25, q50, q75, q90 = np.quantile(r, [0.10, 0.25, 0.50, 0.75, 0.90])
    return dict(
        n=int(n),
        p10=float(q10),
        p25=float(q25),
        median=float(q50),
        p75=float(q75),
        p90=float(q90),
        iqr=float(q75 - q25),
        mean_clip=float(np.mean(np.clip(r, -5.0, 5.0))),
    )


def _ols_slope(x: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 10:
        return np.nan
    xm = x[mask] - x[mask].mean()
    ym = y[mask] - y[mask].mean()
    denom = float(np.dot(xm, xm))
    return float(np.dot(xm, ym) / denom) if denom > 1e-12 else np.nan


def compute_daily_elasticity(panel: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Step 2(a) daily elasticity distribution by lagged (t-1) premium tier and moneyness."""
    df = panel.sort_values(["bond_code", "trading_date"]).copy()
    g = df.groupby("bond_code", sort=False)
    df["lag_prem"] = g["pit_premium_pct"].shift(1)
    df["lag_parity"] = g["pit_conversion_value"].shift(1)
    df["lag_close"] = g["bond_close"].shift(1)
    df["lag_eligible"] = g["eligible_clean"].shift(1).fillna(False).astype(bool)
    df["lag_stock_halted"] = g["stock_halted"].shift(1).fillna(False).astype(bool)

    base_valid = (
        df["eligible_clean"]
        & df["lag_eligible"]
        & (~df["lag_stock_halted"])
        & df["bond_ret"].notna()
        & df["stock_ret"].notna()
        & np.isfinite(df["bond_ret"])
        & np.isfinite(df["stock_ret"])
        & df["lag_prem"].notna()
        & df["lag_parity"].notna()
    )

    # Report sub-par (<100) share separately before restricting main sample to close_{t-1} >= 100
    subpar_stats = pd.DataFrame(
        [
            {
                "sample": "all_eligible",
                "n_rows": int(base_valid.sum()),
                "share_pct": 100.0,
            },
            {
                "sample": "lag_close_ge_100 (main)",
                "n_rows": int((base_valid & df["lag_close"].ge(100.0)).sum()),
                "share_pct": float((base_valid & df["lag_close"].ge(100.0)).sum() / max(1, base_valid.sum()) * 100.0),
            },
            {
                "sample": "lag_close_lt_100 (excluded)",
                "n_rows": int((base_valid & df["lag_close"].lt(100.0)).sum()),
                "share_pct": float((base_valid & df["lag_close"].lt(100.0)).sum() / max(1, base_valid.sum()) * 100.0),
            },
        ]
    )

    m = df[base_valid & df["lag_close"].ge(100.0)].copy()
    m["prem_tier"] = pd.cut(m["lag_prem"], bins=PREM_BINS, labels=PREM_LABELS, right=False)
    m["moneyness_tier"] = pd.cut(m["lag_parity"], bins=MONEYNESS_BINS, labels=MONEYNESS_LABELS, right=False)
    m["elast_ratio"] = np.where(m["stock_ret"].abs() >= 0.01, m["bond_ret"] / m["stock_ret"], np.nan)

    # 1. By premium tier (|r_s| >= 1%, plus up/down split and >= 3% big-move asymmetry, plus full-sample OLS beta)
    rows_prem = []
    for tier in PREM_LABELS:
        g_all = m[m["prem_tier"] == tier]
        g_1 = g_all[g_all["stock_ret"].abs() >= 0.01]
        g_up1 = g_all[g_all["stock_ret"] >= 0.01]
        g_dn1 = g_all[g_all["stock_ret"] <= -0.01]
        g_up3 = g_all[g_all["stock_ret"] >= 0.03]
        g_dn3 = g_all[g_all["stock_ret"] <= -0.03]
        st = _ratio_stats(g_1)
        st_up1 = _ratio_stats(g_up1)
        st_dn1 = _ratio_stats(g_dn1)
        st_up3 = _ratio_stats(g_up3)
        st_dn3 = _ratio_stats(g_dn3)
        rows_prem.append(
            {
                "prem_tier": tier,
                "n_all": int(len(g_all)),
                "ols_beta": _ols_slope(g_all["stock_ret"].to_numpy(), g_all["bond_ret"].to_numpy()),
                "n_move_ge1pct": st["n"],
                "p10": st["p10"],
                "p25": st["p25"],
                "median": st["median"],
                "p75": st["p75"],
                "p90": st["p90"],
                "iqr": st["iqr"],
                "mean_clip": st["mean_clip"],
                "median_up_ge1": st_up1["median"],
                "median_dn_le1": st_dn1["median"],
                "n_up_ge3": st_up3["n"],
                "median_up_ge3": st_up3["median"],
                "n_dn_le3": st_dn3["n"],
                "median_dn_le3": st_dn3["median"],
            }
        )
    by_prem = pd.DataFrame(rows_prem)

    # 2. By moneyness tier
    rows_mon = []
    for tier in MONEYNESS_LABELS:
        g_all = m[m["moneyness_tier"] == tier]
        g_1 = g_all[g_all["stock_ret"].abs() >= 0.01]
        g_up1 = g_all[g_all["stock_ret"] >= 0.01]
        g_dn1 = g_all[g_all["stock_ret"] <= -0.01]
        st = _ratio_stats(g_1)
        rows_mon.append(
            {
                "moneyness_tier": tier,
                "n_all": int(len(g_all)),
                "ols_beta": _ols_slope(g_all["stock_ret"].to_numpy(), g_all["bond_ret"].to_numpy()),
                "n_move_ge1pct": st["n"],
                "p10": st["p10"],
                "p25": st["p25"],
                "median": st["median"],
                "p75": st["p75"],
                "p90": st["p90"],
                "iqr": st["iqr"],
                "median_up_ge1": _ratio_stats(g_up1)["median"],
                "median_dn_le1": _ratio_stats(g_dn1)["median"],
            }
        )
    by_moneyness = pd.DataFrame(rows_mon)

    # 3. 2D cross-tab (premium tier x moneyness)
    rows_2d = []
    for pt in PREM_LABELS:
        for mt in MONEYNESS_LABELS:
            g_all = m[(m["prem_tier"] == pt) & (m["moneyness_tier"] == mt)]
            g_1 = g_all[g_all["stock_ret"].abs() >= 0.01]
            st = _ratio_stats(g_1)
            rows_2d.append(
                {
                    "prem_tier": pt,
                    "moneyness_tier": mt,
                    "n_all": int(len(g_all)),
                    "n_move_ge1pct": st["n"],
                    "median": st["median"],
                    "p25": st["p25"],
                    "p75": st["p75"],
                    "ols_beta": _ols_slope(g_all["stock_ret"].to_numpy(), g_all["bond_ret"].to_numpy()),
                }
            )
    cross_2d = pd.DataFrame(rows_2d)

    # 4. Segment split (S1 / S2 / S3) by premium tier
    rows_seg = []
    for seg in ["S1", "S2", "S3"]:
        for pt in PREM_LABELS:
            g_all = m[(m["segment"] == seg) & (m["prem_tier"] == pt)]
            g_1 = g_all[g_all["stock_ret"].abs() >= 0.01]
            st = _ratio_stats(g_1)
            rows_seg.append(
                {
                    "segment": seg,
                    "prem_tier": pt,
                    "n_move_ge1pct": st["n"],
                    "median": st["median"],
                    "iqr": st["iqr"],
                    "ols_beta": _ols_slope(g_all["stock_ret"].to_numpy(), g_all["bond_ret"].to_numpy()),
                }
            )
    by_segment = pd.DataFrame(rows_seg)

    return {
        "subpar_stats": subpar_stats,
        "by_prem": by_prem,
        "by_moneyness": by_moneyness,
        "cross_2d": cross_2d,
        "by_segment": by_segment,
    }


def compute_trend_cycle_paths(panel: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Step 2(b) causal trend-cycle episodes and median premium paths per PREREG v1.0 §4."""
    curve_coefs, fitted = fit_daily_premium_curves(panel, min_bonds=30, min_bond_price=100.0)
    obs, summary = build_trend_episodes(
        fitted,
        curve_coefs,
        amount_ratio_threshold=1.2,
        cooldown_days=10,
        end_neg_days=2,
        min_bond_price=100.0,
    )

    def _agg_paths(df_in: pd.DataFrame, group_col: str, max_day: int = 20) -> pd.DataFrame:
        sub = df_in[df_in["day_since_start"] <= max_day]
        out = (
            sub.groupby([group_col, "day_since_start"], sort=True)
            .agg(
                n=("episode_id", "size"),
                raw_prem_med=("pit_premium_pct", "median"),
                raw_prem_p25=("pit_premium_pct", lambda s: float(np.nanquantile(s, 0.25))),
                raw_prem_p75=("pit_premium_pct", lambda s: float(np.nanquantile(s, 0.75))),
                delta_raw_prem_med=("delta_raw_prem_pp", "median"),
                abn_frozen_med=("abn_frozen_pp", "median"),
                abn_frozen_p25=("abn_frozen_pp", lambda s: float(np.nanquantile(s, 0.25))),
                abn_frozen_p75=("abn_frozen_pp", lambda s: float(np.nanquantile(s, 0.75))),
                delta_abn_frozen_med=("delta_abn_frozen_pp", "median"),
                delta_abn_frozen_p25=("delta_abn_frozen_pp", lambda s: float(np.nanquantile(s, 0.25))),
                delta_abn_frozen_p75=("delta_abn_frozen_pp", lambda s: float(np.nanquantile(s, 0.75))),
                curve_shift_med=("curve_shift_pp", "median"),
                curve_shift_p25=("curve_shift_pp", lambda s: float(np.nanquantile(s, 0.25))),
                curve_shift_p75=("curve_shift_pp", lambda s: float(np.nanquantile(s, 0.75))),
                delta_idio_med=("delta_idio_pp", "median"),
                delta_idio_p25=("delta_idio_pp", lambda s: float(np.nanquantile(s, 0.25))),
                delta_idio_p75=("delta_idio_pp", lambda s: float(np.nanquantile(s, 0.75))),
                cum_stock_ret_med=("cum_stock_ret", "median"),
                cum_bond_ret_med=("cum_bond_ret", "median"),
                call_count_med=("call_count_window", "median"),
                call_triggered_rate=("call_triggered_mech", "mean"),
            )
            .reset_index()
        )
        return out

    paths_prereg = _agg_paths(obs, "start_tier_prereg", max_day=20)
    paths_fine = _agg_paths(obs, "start_tier_fine", max_day=20)

    # Uncensored fixed-cohort robustness: episodes lasting >= 10 trading days (day 0..10)
    long_ids = set(summary.loc[summary["duration_days"] >= 10, "episode_id"])
    obs_long = obs[obs["episode_id"].isin(long_ids)]
    paths_uncensored_10d = _agg_paths(obs_long, "start_tier_prereg", max_day=10)

    # Stratify by whether episode hits mechanical forced-call warning zone (max_call_count >= 10)
    call_ep_ids = set(summary.loc[summary["max_call_count"] >= 10, "episode_id"])
    obs_call = obs.copy()
    obs_call["call_zone_group"] = np.where(
        obs_call["episode_id"].isin(call_ep_ids), "call_zone_ge10", "non_call_lt10"
    )
    paths_by_call_zone = _agg_paths(obs_call, "call_zone_group", max_day=20)

    # Episode summary by PREREG tier
    tier_summary = (
        summary.groupby("start_tier_prereg", sort=True)
        .agg(
            n_episodes=("episode_id", "size"),
            n_bonds=("bond_code", "nunique"),
            dur_med=("duration_days", "median"),
            dur_p25=("duration_days", lambda s: float(np.nanquantile(s, 0.25))),
            dur_p75=("duration_days", lambda s: float(np.nanquantile(s, 0.75))),
            dur_p90=("duration_days", lambda s: float(np.nanquantile(s, 0.90))),
            t0_prem_med=("t0_premium_pct", "median"),
            t0_parity_med=("t0_parity", "median"),
            end_stock_ret_med=("end_cum_stock_ret", "median"),
            end_bond_ret_med=("end_cum_bond_ret", "median"),
            max_delta_abn_med=("max_delta_abn_frozen", lambda s: float(np.expm1(np.nanmedian(s)) * 100.0)),
            end_delta_abn_med=("end_delta_abn_frozen", lambda s: float(np.expm1(np.nanmedian(s)) * 100.0)),
            hit_call_10_rate=("max_call_count", lambda s: float((s >= 10).mean())),
            hit_call_trig_rate=("any_call_triggered", "mean"),
        )
        .reset_index()
    )

    # Yearly & segment summary of market-wide curve levels
    cc = curve_coefs.copy()
    cc["year"] = cc["trading_date"].dt.year
    curve_by_year = (
        cc.groupby("year", sort=True)
        .agg(
            n_days=("trading_date", "size"),
            n_bonds_med=("n_bonds", "median"),
            curve_p80_med=("curve_p80", "median"),
            curve_p100_med=("curve_p100", "median"),
            curve_p120_med=("curve_p120", "median"),
            curve_p140_med=("curve_p140", "median"),
            resid_sd_med=("resid_sd", "median"),
        )
        .reset_index()
    )

    return {
        "curve_coefs": curve_coefs,
        "curve_by_year": curve_by_year,
        "episode_summary": summary,
        "tier_summary": tier_summary,
        "paths_prereg": paths_prereg,
        "paths_fine": paths_fine,
        "paths_uncensored_10d": paths_uncensored_10d,
        "paths_by_call_zone": paths_by_call_zone,
    }


def compute_negative_premium_arbitrage(panel: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Step 2(c) negative-premium conversion arbitrage frequency, size, and unhedged T+1 PnL."""
    df = panel.copy()
    valid = (
        df["has_quote"]
        & df["pit_conversion_value"].gt(0)
        & df["pit_premium_pct"].notna()
        & np.isfinite(df["pit_premium_pct"])
        & (~df["valuation_inconsistent"])
    )
    # Count pre-conversion negative premium separately (non-convertible!)
    pre_conv_neg = valid & (~df["in_conversion_period"]) & (df["pit_premium_pct"] < 0.0)
    in_conv = valid & df["in_conversion_period"]
    conv_df = df[in_conv].copy()
    conv_df["year"] = conv_df["trading_date"].dt.year

    # Mutually exclusive economic strata
    is_ld = conv_df["is_stock_limit_down"].fillna(False).astype(bool)
    is_near_exit = (~is_ld) & (
        (conv_df["sessions_to_exit"].notna() & (conv_df["sessions_to_exit"] <= 15))
        | conv_df["call_triggered_mech"].fillna(False).astype(bool)
    )
    is_liquid = conv_df["amount_bound"].ge(1_000_000.0) & conv_df["stock_amount"].ge(10_000_000.0) & (~conv_df["stock_halted"])
    is_regular = (~is_ld) & (~is_near_exit) & is_liquid

    conv_df["arb_stratum"] = np.where(
        is_ld,
        "stock_limit_down",
        np.where(is_near_exit, "near_exit_or_call_trig", np.where(is_regular, "regular_tradable", "illiquid_or_halted")),
    )

    # Unhedged conversion-arbitrage PnL: buy bond at T close -> convert -> sell stock at T+1 open (or T+1 close)
    # Adjust T+1 stock price by hfq_factor ratio to properly credit overnight ex-dividend to converted shareholder
    valid_t1_open = (
        conv_df["next_stock_adj_open"].gt(0)
        & conv_df["hfq_factor"].gt(0)
        & conv_df["pit_conversion_price"].gt(0)
        & conv_df["bond_close"].gt(0)
    )
    eff_t1_open = np.where(valid_t1_open, conv_df["next_stock_adj_open"] / conv_df["hfq_factor"], np.nan)
    eff_t1_close = np.where(
        conv_df["next_stock_adj_close"].gt(0) & conv_df["hfq_factor"].gt(0),
        conv_df["next_stock_adj_close"] / conv_df["hfq_factor"],
        np.nan,
    )
    conv_df["gross_arb_open"] = (eff_t1_open / conv_df["pit_conversion_price"]) * (100.0 / conv_df["bond_close"]) - 1.0
    conv_df["gross_arb_close"] = (eff_t1_close / conv_df["pit_conversion_price"]) * (100.0 / conv_df["bond_close"]) - 1.0

    # Explicit friction: stamp duty (10bp before 2023-08-28, 5bp from 2023-08-28) + 3.0bp stock + 3.5bp CB
    stamp_bps = np.where(conv_df["trading_date"] < pd.Timestamp("2023-08-28"), 10.0, 5.0)
    cost_frac = (stamp_bps + 3.0 + 3.5) / 10_000.0
    conv_df["cost_bps"] = stamp_bps + 6.5
    conv_df["net_arb_open"] = conv_df["gross_arb_open"] - cost_frac
    conv_df["net_arb_close"] = conv_df["gross_arb_close"] - cost_frac

    total_conv_days = int(len(conv_df))

    # 1. Frequency & PnL by depth threshold
    thresholds = [0.0, -0.5, -1.0, -2.0, -5.0]
    rows_thr = []
    for thr in thresholds:
        sub = conv_df[conv_df["pit_premium_pct"] < thr]
        net_o = sub["net_arb_open"].dropna().to_numpy()
        gross_o = sub["gross_arb_open"].dropna().to_numpy()
        net_c = sub["net_arb_close"].dropna().to_numpy()
        rows_thr.append(
            {
                "threshold": f"<{thr:.1f}%",
                "n_obs": int(len(sub)),
                "freq_pct": float(len(sub) / max(1, total_conv_days) * 100.0),
                "n_bonds": int(sub["bond_code"].nunique()),
                "prem_med_pct": float(sub["pit_premium_pct"].median()) if len(sub) else np.nan,
                "prem_p10_pct": float(sub["pit_premium_pct"].quantile(0.10)) if len(sub) else np.nan,
                "n_t1_valid": int(len(net_o)),
                "gross_open_med_bp": float(np.median(gross_o) * 1e4) if len(gross_o) else np.nan,
                "net_open_med_bp": float(np.median(net_o) * 1e4) if len(net_o) else np.nan,
                "net_open_mean_bp": float(np.mean(net_o) * 1e4) if len(net_o) else np.nan,
                "net_open_win_rate": float((net_o > 0).mean()) if len(net_o) else np.nan,
                "net_open_p05_bp": float(np.quantile(net_o, 0.05) * 1e4) if len(net_o) else np.nan,
                "net_open_p90_bp": float(np.quantile(net_o, 0.90) * 1e4) if len(net_o) else np.nan,
                "net_close_med_bp": float(np.median(net_c) * 1e4) if len(net_c) else np.nan,
                "regular_share_pct": float((sub["arb_stratum"] == "regular_tradable").mean() * 100.0) if len(sub) else np.nan,
                "limit_down_share_pct": float((sub["arb_stratum"] == "stock_limit_down").mean() * 100.0) if len(sub) else np.nan,
                "near_exit_share_pct": float((sub["arb_stratum"] == "near_exit_or_call_trig").mean() * 100.0) if len(sub) else np.nan,
            }
        )
    by_threshold = pd.DataFrame(rows_thr)

    # 2. Stratified breakdown for prem < 0% and prem < -1.0%
    rows_strat = []
    for thr_label, thr in [("<0.0%", 0.0), ("<-0.5%", -0.5), ("<-1.0%", -1.0), ("<-2.0%", -2.0)]:
        sub_t = conv_df[conv_df["pit_premium_pct"] < thr]
        for st_name in ["regular_tradable", "near_exit_or_call_trig", "stock_limit_down", "illiquid_or_halted"]:
            s = sub_t[sub_t["arb_stratum"] == st_name]
            net_o = s["net_arb_open"].dropna().to_numpy()
            gross_o = s["gross_arb_open"].dropna().to_numpy()
            rows_strat.append(
                {
                    "threshold": thr_label,
                    "stratum": st_name,
                    "n_obs": int(len(s)),
                    "share_within_thr_pct": float(len(s) / max(1, len(sub_t)) * 100.0),
                    "prem_med_pct": float(s["pit_premium_pct"].median()) if len(s) else np.nan,
                    "gross_open_med_bp": float(np.median(gross_o) * 1e4) if len(gross_o) else np.nan,
                    "net_open_med_bp": float(np.median(net_o) * 1e4) if len(net_o) else np.nan,
                    "net_open_mean_bp": float(np.mean(net_o) * 1e4) if len(net_o) else np.nan,
                    "net_open_win_rate": float((net_o > 0).mean()) if len(net_o) else np.nan,
                    "net_open_p05_bp": float(np.quantile(net_o, 0.05) * 1e4) if len(net_o) else np.nan,
                }
            )
    by_stratum = pd.DataFrame(rows_strat)

    # 3. Yearly frequency breakdown
    rows_yr = []
    for yr, g in conv_df.groupby("year", sort=True):
        n_yr = len(g)
        neg0 = g[g["pit_premium_pct"] < 0.0]
        neg1 = g[g["pit_premium_pct"] < -1.0]
        reg0 = neg0[neg0["arb_stratum"] == "regular_tradable"]
        ld0 = neg0[neg0["arb_stratum"] == "stock_limit_down"]
        ex0 = neg0[neg0["arb_stratum"] == "near_exit_or_call_trig"]
        rows_yr.append(
            {
                "year": int(yr),
                "total_conv_bond_days": int(n_yr),
                "n_lt_0": int(len(neg0)),
                "freq_lt_0_pct": float(len(neg0) / max(1, n_yr) * 100.0),
                "n_lt_neg1": int(len(neg1)),
                "freq_lt_neg1_pct": float(len(neg1) / max(1, n_yr) * 100.0),
                "n_regular_lt_0": int(len(reg0)),
                "n_limit_down_lt_0": int(len(ld0)),
                "n_near_exit_lt_0": int(len(ex0)),
                "prem_med_lt_0": float(neg0["pit_premium_pct"].median()) if len(neg0) else np.nan,
                "net_open_med_bp_reg": float(reg0["net_arb_open"].median() * 1e4) if reg0["net_arb_open"].notna().any() else np.nan,
            }
        )
    by_year = pd.DataFrame(rows_yr)

    meta = pd.DataFrame(
        [
            {
                "total_in_conversion_bond_days": total_conv_days,
                "pre_conversion_neg_prem_bond_days": int(pre_conv_neg.sum()),
                "in_conversion_neg_prem_bond_days": int((conv_df["pit_premium_pct"] < 0.0).sum()),
            }
        ]
    )

    return {
        "meta": meta,
        "by_threshold": by_threshold,
        "by_stratum": by_stratum,
        "by_year": by_year,
        "neg_obs_sample": conv_df[conv_df["pit_premium_pct"] < 0.0][
            [
                "bond_code",
                "trading_date",
                "year",
                "pit_premium_pct",
                "arb_stratum",
                "gross_arb_open",
                "net_arb_open",
                "net_arb_close",
                "cost_bps",
            ]
        ].reset_index(drop=True),
    }


def run_step1_and_daily_descriptive() -> dict[str, Any]:
    """Execute Step 1 data layer + Step 2 daily descriptive pack and persist all outputs."""
    batch = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_prem_s1_s2d"
    spec_s1 = {"step": "step1_pit_data_layer", "start": DAILY_START, "end": DAILY_END}
    log_attempt(f"{batch}_step1", batch, "cb_prem_step1_data_layer", spec_s1, "started", attempt_category="data_layer")

    panel, pit_res, clauses_df = build_daily_panel(start_date=DAILY_START, end_date=DAILY_END, save_outputs=True)

    # Save Step 1 validation summary
    clause_summary = {
        "total_bonds": int(len(clauses_df)),
        "parsed_m_of_n": int((clauses_df["call_clause_source"] == "parsed_m_of_n").sum()),
        "parsed_all_n": int((clauses_df["call_clause_source"] == "parsed_all_n").sum()),
        "default_fallback": int((clauses_df["call_clause_source"] == "default").sum()),
        "top_specs": {
            f"{w}/{d}/{p:.0f}%": int(cnt)
            for (w, d, p), cnt in clauses_df.groupby(["call_window", "call_trigger_days", "call_threshold_pct"])
            .size()
            .sort_values(ascending=False)
            .head(10)
            .items()
        },
        "panel_rows": int(len(panel)),
        "panel_bonds": int(panel["bond_code"].nunique()),
        "panel_call_triggered_rows": int(panel["call_triggered_mech"].sum()),
        "panel_call_triggered_bonds": int(panel.loc[panel["call_triggered_mech"], "bond_code"].nunique()),
    }
    step1_summary = {
        "pit_conversion_validation": pit_res.validation,
        "redeem_clause_summary": clause_summary,
        "rss_gb": round(current_rss_gb(), 3),
    }
    PREM_OUT.mkdir(parents=True, exist_ok=True)
    s1_json = PREM_OUT / "step1_validation.json"
    s1_json.write_text(json.dumps(step1_summary, indent=2, ensure_ascii=False), encoding="utf-8")

    log_attempt(
        f"{batch}_step1",
        batch,
        "cb_prem_step1_data_layer",
        spec_s1,
        "completed",
        attempt_category="data_layer",
        metrics={
            "panel_rows": len(panel),
            "jsl_match_rate_obs": pit_res.validation["lag0_match_non_div_down_rate_observable"],
            "jsl_match_3pct_obs": pit_res.validation["lag0_match_down_rev_3pct_rate_observable"],
            "spurious_upward_dropped": pit_res.validation["spurious_upward_dropped"],
            "clauses_parsed_rate": float((clauses_df["call_clause_source"] != "default").mean()),
        },
        artifact=str(s1_json),
    )

    # Step 2 daily descriptive pack
    spec_s2d = {"step": "step2_daily_descriptive", "start": DAILY_START, "end": DAILY_END}
    log_attempt(f"{batch}_step2d", batch, "cb_prem_step2_daily_descriptive", spec_s2d, "started", attempt_category="descriptive")

    elast = compute_daily_elasticity(panel)
    for k, df_out in elast.items():
        df_out.to_parquet(PREM_OUT / f"daily_elast_{k}.parquet", index=False)

    trend = compute_trend_cycle_paths(panel)
    for k, df_out in trend.items():
        df_out.to_parquet(PREM_OUT / f"trend_{k}.parquet", index=False)

    arb = compute_negative_premium_arbitrage(panel)
    for k, df_out in arb.items():
        df_out.to_parquet(PREM_OUT / f"neg_arb_{k}.parquet", index=False)

    log_attempt(
        f"{batch}_step2d",
        batch,
        "cb_prem_step2_daily_descriptive",
        spec_s2d,
        "completed",
        attempt_category="descriptive",
        metrics={
            "daily_elast_rows": int(elast["by_prem"]["n_all"].sum()),
            "trend_episodes": int(len(trend["episode_summary"])),
            "neg_prem_conv_days": int(arb["meta"]["in_conversion_neg_prem_bond_days"].iloc[0]),
            "rss_gb": round(current_rss_gb(), 3),
        },
        artifact=str(PREM_OUT / "trend_paths_prereg.parquet"),
    )

    return {
        "step1_summary": step1_summary,
        "elast": elast,
        "trend": trend,
        "arb": arb,
    }


if __name__ == "__main__":
    res = run_step1_and_daily_descriptive()
    print("=== STEP 1 VALIDATION ===")
    print(json.dumps(res["step1_summary"], indent=2, ensure_ascii=False))
    print("\n=== DAILY ELASTICITY BY PREMIUM TIER ===")
    print(res["elast"]["by_prem"].to_string(index=False))
    print("\n=== TREND EPISODES SUMMARY ===")
    print(res["trend"]["tier_summary"].to_string(index=False))
    print("\n=== NEGATIVE PREMIUM ARBITRAGE BY THRESHOLD ===")
    print(res["arb"]["by_threshold"].to_string(index=False))
    print("\nPeak RSS (GB):", round(current_rss_gb(), 3))
