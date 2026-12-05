"""Step 3 Part 2 — Part T (PREREG v1.0 §4): T-H1 (Entry) & T-H2 (Exit) with Frozen-t0 Abnormal Premium.

Exact pre-registered specification:
- Reuses `cb_research.prem.episodes` (`fit_daily_premium_curves`, `build_trend_episodes`):
  * Cross-sectional spline curve `f_t(m)` fitted daily on `eligible_clean & bond_close >= 100`.
  * Abnormal premium vs curve frozen at episode start day `t0`:
      `abn_frozen_t = log(1 + prem_t) - f_{t0}(m_t) = curve_shift_t + idio_resid_t`.
  * Market-wide `curve_shift_t` reported separately.
  * Causal episodes: start = `MA5_slope > 0` & `amount_5/amount_20 > 1.2` with 10-trading-day cooldown;
    end = `MA5_slope <= 0` for 2 consecutive days (or loss of quote).
- T-H1 (entry):
  * Strictly causal day-2 active check: `consec_nonpos_ma[d=2] < 2` (never peeks at day 3 quote!).
  * Top-tercile `delta_abn_frozen` over days 1-2 via strictly causal expanding 66.7th percentile
    of strictly prior day-2 episodes (`t_d2 < current_date`, min 60 prior warm-up).
  * Entry on day 3 at 09:35 VWAP (QMT 2025-12..2026-09) and day 3 open (full 2020-01..2026-09).
  * 5-day bond return compared against other causal starts.
- T-H2 (exit):
  * Entered at day 1 open (or day 1 09:35 VWAP on QMT window).
  * Strictly causal `sigma_t0`: per-bond trailing 20-session SD of `idio_resid_t` through `t0`
    (min 10 obs; fallback = same-day cross-sectional median), frozen at `t0`.
  * Early exit triggers on first day `d >= 1` (while `consec_nonpos_ma[d] < 2`) where
    `max_{0..d}(abn_frozen) - abn_frozen[d] >= 1.0 * sigma_t0`; executes causally at `d+1`.
  * Paired against holding until causal end (`d_end+1`).
  * Controls: mechanical call counter (`call_count_window`, `call_triggered_mech`, stratified and
    controlled regression) + market-wide `curve_shift`.
- Holm family m = 2: (T-H1, T-H2), logged to `D:/quant/research_reframe/research_log/attempts.jsonl`.
"""
from __future__ import annotations

import gc
from typing import Any

import numpy as np
import pandas as pd

from cb_research.prem.config import DAILY_END, MINUTE_END, MINUTE_START, current_rss_gb
from cb_research.prem.episodes import build_trend_episodes, fit_daily_premium_curves
from cb_research.prem.step3.common import (
    DAILY_COMMISSION_BPS,
    INTRADAY_COMMISSION_BPS,
    STEP3_OUT,
    assert_max_date_not_sealed,
    compute_portfolio_metrics,
    compute_segment_metrics,
    day_clustered_mean_stats,
    extract_qmt_vwap_windows,
    holm_bonferroni,
    load_daily_panel_safe,
    log_step3_record,
    measured_half_spread_bps,
    newey_west_mean_t,
    ols_clustered_inference,
    trade_net_bps,
)


def compute_causal_episode_states(obs: pd.DataFrame) -> pd.DataFrame:
    """Attach strictly causal episode-to-date fields using ONLY days `0..d` within each episode.

    Adds:
    - `consec_nonpos_ma`: consecutive days with `stock_ma5_slope <= 0` up to and including day `d`
    - `ended_by_ma_at_d`: True iff `consec_nonpos_ma >= 2` on day `d` (causal MA end known at day `d` close)
    - `abn_peak_to_date`: running max of `abn_frozen` over `0..d`
    - `pullback_from_peak`: `abn_peak_to_date - abn_frozen`
    - `pullback_in_sigma`: `pullback_from_peak / sigma_t0`
    - `th2_trigger_day`: True on the FIRST day `d >= 1` with `not ended_by_ma_at_d` and `pullback_in_sigma >= 1.0`

    Pure function (separated for direct causality unit testing).
    """
    df = obs.sort_values(["episode_id", "day_since_start"]).copy()
    n = len(df)
    ep_ids = df["episode_id"].to_numpy()
    days_s = df["day_since_start"].to_numpy()
    ma5 = df["stock_ma5_slope"].to_numpy(dtype=np.float64)
    abn = df["abn_frozen"].to_numpy(dtype=np.float64)
    sig = df["sigma_t0"].to_numpy(dtype=np.float64)

    consec = np.zeros(n, dtype=np.int32)
    ended_ma = np.zeros(n, dtype=bool)
    peak_arr = np.full(n, np.nan, dtype=np.float64)
    pb_arr = np.full(n, np.nan, dtype=np.float64)
    pb_sig = np.full(n, np.nan, dtype=np.float64)
    trig_arr = np.zeros(n, dtype=bool)

    prev_ep = -999
    c_neg = 0
    cur_peak = -np.inf
    already_trig = False

    for i in range(n):
        ep = ep_ids[i]
        if ep != prev_ep:
            prev_ep = ep
            c_neg = 0
            cur_peak = abn[i] if np.isfinite(abn[i]) else -np.inf
            already_trig = False
            consec[i] = 0
            ended_ma[i] = False
            peak_arr[i] = cur_peak
            pb_arr[i] = 0.0 if np.isfinite(abn[i]) else np.nan
            pb_sig[i] = 0.0 if (np.isfinite(abn[i]) and np.isfinite(sig[i]) and sig[i] > 0) else np.nan
            continue

        s = ma5[i]
        if np.isfinite(s) and s <= 0.0:
            c_neg += 1
        elif np.isfinite(s) and s > 0.0:
            c_neg = 0
        consec[i] = c_neg
        is_end_ma = c_neg >= 2
        ended_ma[i] = is_end_ma

        if np.isfinite(abn[i]):
            if abn[i] > cur_peak:
                cur_peak = abn[i]
            peak_arr[i] = cur_peak
            pb = cur_peak - abn[i]
            pb_arr[i] = pb
            ps = pb / sig[i] if (np.isfinite(sig[i]) and sig[i] > 0) else np.nan
            pb_sig[i] = ps
            if (not already_trig) and (days_s[i] >= 1) and (not is_end_ma) and np.isfinite(ps) and (ps >= 1.0):
                trig_arr[i] = True
                already_trig = True

    df["consec_nonpos_ma"] = consec
    df["ended_by_ma_at_d"] = ended_ma
    df["abn_peak_to_date"] = peak_arr
    df["pullback_from_peak"] = pb_arr
    df["pullback_in_sigma"] = pb_sig
    df["th2_trigger_day"] = trig_arr
    return df


def compute_causal_top_tercile_flags(
    dates_col: np.ndarray,
    values_col: np.ndarray,
    *,
    min_prior: int = 60,
    quantile: float = 2.0 / 3.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal expanding top-tercile threshold using ONLY strictly prior dates (`t_prev < t`).

    Returns `(threshold_arr, is_top_tercile_arr)` where warm-up rows have `threshold = NaN` and `is_top = NaN`.
    """
    n = len(dates_col)
    thr = np.full(n, np.nan, dtype=np.float64)
    is_top = np.full(n, np.nan, dtype=np.float64)

    order = np.argsort(dates_col, kind="mergesort")
    past_vals: list[float] = []
    i = 0
    while i < n:
        dt = dates_col[order[i]]
        j = i
        while j < n and dates_col[order[j]] == dt:
            j += 1
        idx_block = order[i:j]
        if len(past_vals) >= min_prior:
            q_val = float(np.quantile(past_vals, quantile))
            thr[idx_block] = q_val
            vals_blk = values_col[idx_block]
            valid = np.isfinite(vals_blk)
            is_top[idx_block[valid]] = (vals_blk[valid] >= q_val).astype(np.float64)
        # Update history AFTER scoring all episodes on date `dt`
        for k in idx_block:
            if np.isfinite(values_col[k]):
                past_vals.append(float(values_col[k]))
        i = j
    return thr, is_top


def build_part_t_dataset(panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DatetimeIndex]:
    """Fit daily premium curves, compute strictly causal per-bond `sigma_t0`, and build causal episodes."""
    assert_max_date_not_sealed(panel["trading_date"], "part_t input panel")
    curve_coefs, fitted = fit_daily_premium_curves(panel, min_bonds=30, min_bond_price=100.0)
    fitted = fitted.sort_values(["bond_code", "trading_date"]).reset_index(drop=True)

    # Strictly causal per-bond trailing 20-session SD of idio_resid_t (using <= t only)
    fitted["idio_sd20"] = fitted.groupby("bond_code", sort=False)["idio_resid_t"].transform(
        lambda s: s.rolling(20, min_periods=10).std()
    )
    elig = fitted["eligible_clean"].fillna(False).astype(bool) & fitted["bond_ge_100"].fillna(False).astype(bool)
    day_med_sd = fitted.loc[elig].groupby("trading_date")["idio_sd20"].median()
    fitted["idio_sd20_causal"] = fitted["idio_sd20"].fillna(fitted["trading_date"].map(day_med_sd))
    # Causal warm-up fallback for very first ~10 trading days of 2020-01
    fitted["idio_sd20_causal"] = fitted["idio_sd20_causal"].fillna(0.01)

    obs, summ = build_trend_episodes(
        fitted,
        curve_coefs,
        amount_ratio_threshold=1.2,
        cooldown_days=10,
        end_neg_days=2,
        min_bond_price=100.0,
    )

    sd_map = fitted[["bond_code", "trading_date", "idio_sd20_causal", "amount_bound"]].rename(
        columns={"trading_date": "t0_date", "idio_sd20_causal": "sigma_t0", "amount_bound": "t0_amount"}
    )
    summ = summ.merge(sd_map, on=["bond_code", "t0_date"], how="left")
    obs = obs.merge(summ[["episode_id", "sigma_t0", "end_date", "duration_days"]], on="episode_id", how="left")
    obs = obs.merge(
        fitted[["bond_code", "trading_date", "amount_bound", "bond_open"]],
        on=["bond_code", "trading_date"],
        how="left",
    )
    obs = compute_causal_episode_states(obs)
    dates = pd.DatetimeIndex(sorted(fitted["trading_date"].unique()))
    return fitted, obs, summ, dates


def evaluate_th1(
    fitted: pd.DataFrame,
    obs: pd.DataFrame,
    dates: pd.DatetimeIndex,
    qmt_vwap: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame]]:
    """Evaluate T-H1: top-tercile d1-2 abnormal-premium expansion -> 5-day return from day 3."""
    codes = np.array(sorted(fitted["bond_code"].unique()))
    date_pos = {d: i for i, d in enumerate(dates)}
    code_pos = {c: j for j, c in enumerate(codes)}
    nd = len(dates)

    op_w = fitted.pivot(index="trading_date", columns="bond_code", values="bond_open").reindex(index=dates, columns=codes).to_numpy(dtype=np.float64)
    cl_raw_w = fitted.pivot(index="trading_date", columns="bond_code", values="bond_close").reindex(index=dates, columns=codes).to_numpy(dtype=np.float64)
    cl_mark_w = pd.DataFrame(cl_raw_w).ffill().to_numpy(dtype=np.float64)
    amt_w = fitted.pivot(index="trading_date", columns="bond_code", values="amount_bound").reindex(index=dates, columns=codes).to_numpy(dtype=np.float64)
    vw_w = qmt_vwap.pivot(index="trading_date", columns="bond_code", values="vwap_0935").reindex(index=dates, columns=codes).to_numpy(dtype=np.float64)

    # Strictly causal day-2 active episodes: day_since_start == 2 AND NOT ended_by_ma_at_d
    d2 = obs[(obs["day_since_start"] == 2) & (~obs["ended_by_ma_at_d"])].copy()
    d2 = d2.sort_values(["trading_date", "bond_code"]).reset_index(drop=True)

    # Strictly causal expanding top-tercile threshold on delta_abn_frozen (and diagnostic delta_idio)
    thr_abn, top_abn = compute_causal_top_tercile_flags(
        d2["trading_date"].to_numpy(), d2["delta_abn_frozen"].to_numpy(dtype=np.float64), min_prior=60
    )
    thr_idio, top_idio = compute_causal_top_tercile_flags(
        d2["trading_date"].to_numpy(), d2["delta_idio"].to_numpy(dtype=np.float64), min_prior=60
    )
    d2["thr_abn_causal"] = thr_abn
    d2["is_top_abn"] = top_abn
    d2["thr_idio_causal"] = thr_idio
    d2["is_top_idio"] = top_idio

    # Compute day 3 -> day 8 returns (open-to-open full period; 09:35 VWAP-to-09:35 VWAP on QMT window)
    n = len(d2)
    ret_open_gross = np.full(n, np.nan)
    ret_open_net1x = np.full(n, np.nan)
    ret_open_net2x = np.full(n, np.nan)
    ret_vwap_gross = np.full(n, np.nan)
    ret_vwap_net1x = np.full(n, np.nan)
    ret_vwap_net2x = np.full(n, np.nan)
    entry_open_avail = np.zeros(n, dtype=bool)
    exit_open_obs = np.zeros(n, dtype=bool)
    entry_vwap_avail = np.zeros(n, dtype=bool)
    exit_vwap_obs = np.zeros(n, dtype=bool)
    entry_dates = np.full(n, np.datetime64("NaT"), dtype="datetime64[ns]")
    exit_dates = np.full(n, np.datetime64("NaT"), dtype="datetime64[ns]")

    for idx_r, row in enumerate(d2.itertuples(index=False)):
        i_d2 = date_pos[row.trading_date]
        j_c = code_pos[row.bond_code]
        i_in = i_d2 + 1   # day 3
        i_out = i_d2 + 6  # day 8 (5 trading days held: day 3 open -> day 8 open)
        if i_out >= nd:
            continue
        entry_dates[idx_r] = dates[i_in]
        exit_dates[idx_r] = dates[i_out]
        amt_sig = amt_w[i_d2, j_c]       # known at day 2 close (before day 3 entry)
        amt_pre_exit = amt_w[i_out - 1, j_c]  # known at day 7 close (before day 8 exit)

        px_in_op = op_w[i_in, j_c]
        if np.isfinite(px_in_op) and px_in_op > 0:
            entry_open_avail[idx_r] = True
            px_out_op = op_w[i_out, j_c]
            if np.isfinite(px_out_op) and px_out_op > 0:
                exit_open_obs[idx_r] = True
            else:
                px_out_op = cl_mark_w[i_out, j_c]
            if np.isfinite(px_out_op) and px_out_op > 0:
                ret_open_gross[idx_r] = (px_out_op / px_in_op - 1.0) * 1e4
                ret_open_net1x[idx_r] = float(trade_net_bps(px_in_op, px_out_op, amt_sig, amt_pre_exit, commission_bps=DAILY_COMMISSION_BPS, spread_mult=1.0))
                ret_open_net2x[idx_r] = float(trade_net_bps(px_in_op, px_out_op, amt_sig, amt_pre_exit, commission_bps=DAILY_COMMISSION_BPS, spread_mult=2.0))

        # QMT 09:35 VWAP window
        if dates[i_in] >= pd.Timestamp(MINUTE_START) and dates[i_out] <= pd.Timestamp(MINUTE_END):
            px_in_vw = vw_w[i_in, j_c]
            if np.isfinite(px_in_vw) and px_in_vw > 0:
                entry_vwap_avail[idx_r] = True
                px_out_vw = vw_w[i_out, j_c]
                if np.isfinite(px_out_vw) and px_out_vw > 0:
                    exit_vwap_obs[idx_r] = True
                else:
                    px_out_vw = cl_mark_w[i_out, j_c]
                if np.isfinite(px_out_vw) and px_out_vw > 0:
                    ret_vwap_gross[idx_r] = (px_out_vw / px_in_vw - 1.0) * 1e4
                    ret_vwap_net1x[idx_r] = float(trade_net_bps(px_in_vw, px_out_vw, amt_sig, amt_pre_exit, commission_bps=INTRADAY_COMMISSION_BPS, spread_mult=1.0))
                    ret_vwap_net2x[idx_r] = float(trade_net_bps(px_in_vw, px_out_vw, amt_sig, amt_pre_exit, commission_bps=INTRADAY_COMMISSION_BPS, spread_mult=2.0))

    d2["entry_date"] = entry_dates
    d2["exit_date"] = exit_dates
    d2["entry_open_avail"] = entry_open_avail
    d2["exit_open_obs"] = exit_open_obs
    d2["entry_vwap_avail"] = entry_vwap_avail
    d2["exit_vwap_obs"] = exit_vwap_obs
    d2["ret_open_gross_bp"] = ret_open_gross
    d2["ret_open_net1x_bp"] = ret_open_net1x
    d2["ret_open_net2x_bp"] = ret_open_net2x
    d2["ret_vwap_gross_bp"] = ret_vwap_gross
    d2["ret_vwap_net1x_bp"] = ret_vwap_net1x
    d2["ret_vwap_net2x_bp"] = ret_vwap_net2x

    # Run statistical tests across full period (ALL/S1/S2/S3) and QMT 09:35 VWAP
    test_rows = []
    for mode, rcol_g, rcol_1x, rcol_2x, segs in [
        ("day3_open_full", "ret_open_gross_bp", "ret_open_net1x_bp", "ret_open_net2x_bp", ["ALL", "S1", "S2", "S3"]),
        ("day3_0935_vwap_qmt", "ret_vwap_gross_bp", "ret_vwap_net1x_bp", "ret_vwap_net2x_bp", ["QMT_202512_202609"]),
    ]:
        for seg in segs:
            if seg == "ALL":
                g = d2[d2["is_top_abn"].notna() & d2[rcol_1x].notna()].copy()
            elif seg in ("S1", "S2", "S3"):
                g = d2[(d2["segment"] == seg) & d2["is_top_abn"].notna() & d2[rcol_1x].notna()].copy()
            else:
                g = d2[d2["entry_date"].between(pd.Timestamp(MINUTE_START), pd.Timestamp(MINUTE_END)) & d2["is_top_abn"].notna() & d2[rcol_1x].notna()].copy()
            if len(g) < 30:
                continue

            top = g[g["is_top_abn"] == 1.0]
            oth = g[g["is_top_abn"] == 0.0]

            # Uncontrolled OLS of return on [1, is_top_abn] with Day-clustered + Driscoll-Kraay HAC(5) SE
            X_un = np.column_stack([np.ones(len(g)), g["is_top_abn"].to_numpy()])
            tbl_g = ols_clustered_inference(g[rcol_g].to_numpy(), X_un, ["const", "is_top_abn"], g["entry_date"].to_numpy(), g["bond_code"].to_numpy(), hac_lags=5, day_fe=False)
            tbl_1x = ols_clustered_inference(g[rcol_1x].to_numpy(), X_un, ["const", "is_top_abn"], g["entry_date"].to_numpy(), g["bond_code"].to_numpy(), hac_lags=5, day_fe=False)
            tbl_2x = ols_clustered_inference(g[rcol_2x].to_numpy(), X_un, ["const", "is_top_abn"], g["entry_date"].to_numpy(), g["bond_code"].to_numpy(), hac_lags=5, day_fe=False)

            # Controlled OLS adding curve_shift_d2, call_count_window/30, t0_premium_pct
            X_ctl = np.column_stack([
                np.ones(len(g)),
                g["is_top_abn"].to_numpy(),
                g["curve_shift"].fillna(0.0).to_numpy(),
                g["call_count_window"].fillna(0.0).to_numpy() / 30.0,
                g["t0_premium_pct"].fillna(0.0).to_numpy() / 100.0,
            ])
            tbl_ctl = ols_clustered_inference(
                g[rcol_1x].to_numpy(),
                X_ctl,
                ["const", "is_top_abn", "curve_shift", "call_frac", "t0_prem"],
                g["entry_date"].to_numpy(),
                g["bond_code"].to_numpy(),
                hac_lags=5,
                day_fe=False,
            )

            # Also diagnostic idio-only top tercile (without market curve shift)
            X_id = np.column_stack([np.ones(len(g)), g["is_top_idio"].fillna(0.0).to_numpy()])
            tbl_id = ols_clustered_inference(g[rcol_1x].to_numpy(), X_id, ["const", "is_top_idio"], g["entry_date"].to_numpy(), g["bond_code"].to_numpy(), hac_lags=5, day_fe=False)

            r_g = tbl_g[tbl_g["term"] == "is_top_abn"].iloc[0]
            r_1x = tbl_1x[tbl_1x["term"] == "is_top_abn"].iloc[0]
            r_2x = tbl_2x[tbl_2x["term"] == "is_top_abn"].iloc[0]
            r_ctl = tbl_ctl[tbl_ctl["term"] == "is_top_abn"].iloc[0]
            r_id = tbl_id[tbl_id["term"] == "is_top_idio"].iloc[0]

            s_top_1x = day_clustered_mean_stats(top[rcol_1x].to_numpy(), top["entry_date"].to_numpy(), hac_lags=5)
            s_oth_1x = day_clustered_mean_stats(oth[rcol_1x].to_numpy(), oth["entry_date"].to_numpy(), hac_lags=5)

            test_rows.append(
                dict(
                    entry_mode=mode,
                    segment=seg,
                    n_total=int(len(g)),
                    n_top=int(len(top)),
                    n_other=int(len(oth)),
                    days=int(r_1x["days"]),
                    top_mean_net1x_bp=s_top_1x["mean"],
                    other_mean_net1x_bp=s_oth_1x["mean"],
                    diff_gross_bp=float(r_g["coef"]),
                    se_day_gross=float(r_g["se_day"]),
                    se_hac_gross=float(r_g["se_dk"]),
                    t_hac_gross=float(r_g["t_dk"]),
                    diff_net1x_bp=float(r_1x["coef"]),
                    se_day_net1x=float(r_1x["se_day"]),
                    t_day_net1x=float(r_1x["t_day"]),
                    se_hac_net1x=float(r_1x["se_dk"]),
                    t_hac_net1x=float(r_1x["t_dk"]),
                    p_hac_net1x=float(r_1x["p_dk"]),
                    diff_net2x_bp=float(r_2x["coef"]),
                    t_hac_net2x=float(r_2x["t_dk"]),
                    diff_ctl_net1x_bp=float(r_ctl["coef"]),
                    t_hac_ctl_net1x=float(r_ctl["t_dk"]),
                    p_hac_ctl_net1x=float(r_ctl["p_dk"]),
                    idio_only_diff_net1x_bp=float(r_id["coef"]),
                    idio_only_t_hac=float(r_id["t_dk"]),
                    mean_curve_shift_top_pp=float(top["curve_shift_pp"].mean()),
                    mean_curve_shift_other_pp=float(oth["curve_shift_pp"].mean()),
                )
            )

    th1_tests = pd.DataFrame(test_rows)

    # Tradable overlapping 5-day sleeve daily-NAV portfolio for T-H1 (top-tercile vs other starts)
    nav_dfs: dict[str, pd.DataFrame] = {}
    port_rows = []
    for grp_name, flag_val, is_strat in [("th1_top_tercile_5d", 1.0, True), ("th1_other_starts_5d", 0.0, False)]:
        for sm in (1.0, 2.0):
            tag = grp_name if sm == 1.0 else f"{grp_name}_2x"
            nav_df = _simulate_th1_sleeve_nav(d2[d2["is_top_abn"] == flag_val], fitted, dates, codes, spread_mult=sm)
            if sm == 1.0:
                nav_dfs[grp_name] = nav_df
            segs = compute_segment_metrics(nav_df, date_col="trading_date", ret_col="ret")
            port_rows.append(
                dict(
                    strategy=tag,
                    base_name=grp_name,
                    spread_mult=sm,
                    is_new_strategy=(is_strat and sm == 1.0),
                    ALL_ann=segs["ALL"]["annual_return"],
                    S1_ann=segs["S1"]["annual_return"],
                    S2_ann=segs["S2"]["annual_return"],
                    S3_ann=segs["S3"]["annual_return"],
                    ALL_mdd=segs["ALL"]["max_drawdown"],
                    ALL_sharpe=segs["ALL"]["sharpe"],
                    S1_sharpe=segs["S1"]["sharpe"],
                    S2_sharpe=segs["S2"]["sharpe"],
                    S3_sharpe=segs["S3"]["sharpe"],
                    days=segs["ALL"]["days"],
                    mean_invested_w=float(nav_df["invested_w"].mean()),
                    mean_n_held=float(nav_df["n_held"].mean()),
                )
            )
    th1_ports = pd.DataFrame(port_rows)
    return d2, th1_tests, th1_ports, nav_dfs


def _simulate_th1_sleeve_nav(
    entries_df: pd.DataFrame,
    fitted: pd.DataFrame,
    dates: pd.DatetimeIndex,
    codes: np.ndarray,
    *,
    max_single_w: float = 0.05,
    commission_bps: float = DAILY_COMMISSION_BPS,
    spread_mult: float = 1.0,
) -> pd.DataFrame:
    """5 overlapping daily sleeves (each sleeve holds 1/5 capital from day 3 open to day 8 open)."""
    nd, nc = len(dates), len(codes)
    code_pos = {c: j for j, c in enumerate(codes)}
    date_pos = {d: i for i, d in enumerate(dates)}

    op_w = fitted.pivot(index="trading_date", columns="bond_code", values="bond_open").reindex(index=dates, columns=codes).to_numpy(dtype=np.float64)
    cl_w = fitted.pivot(index="trading_date", columns="bond_code", values="bond_close").reindex(index=dates, columns=codes).ffill().to_numpy(dtype=np.float64)
    amt_w = fitted.pivot(index="trading_date", columns="bond_code", values="amount_bound").reindex(index=dates, columns=codes).to_numpy(dtype=np.float64)

    # Group signal entries by entry_date index
    by_entry: dict[int, list[tuple[int, float]]] = {}
    for row in entries_df.itertuples(index=False):
        if pd.isna(row.entry_date) or (not row.entry_open_avail):
            continue
        i_in = date_pos.get(row.entry_date)
        j_c = code_pos.get(row.bond_code)
        if i_in is None or j_c is None or i_in <= 0:
            continue
        by_entry.setdefault(i_in, []).append((j_c, float(amt_w[i_in - 1, j_c])))

    # Track 5 independent sleeves of initial NAV = 0.2 each
    sleeve_cash = np.full(5, 0.2, dtype=np.float64)
    sleeve_shares = np.zeros((5, nc), dtype=np.float64)
    sleeve_exit_day = np.full(5, -1, dtype=np.int32)

    valid_entry_days = sorted(by_entry.keys())
    start_i = valid_entry_days[0] if valid_entry_days else 0
    nav_prev = 1.0
    rows = []
    for i in range(start_i, nd):
        px_op = op_w[i]
        # 1. Close any sleeves maturing at today's open
        for s_idx in range(5):
            if sleeve_exit_day[s_idx] == i:
                held = np.flatnonzero(sleeve_shares[s_idx] > 1e-12)
                for j_c in held:
                    px_out = px_op[j_c] if (np.isfinite(px_op[j_c]) and px_op[j_c] > 0) else cl_w[i, j_c]
                    if np.isfinite(px_out) and px_out > 0:
                        hs = float(measured_half_spread_bps(amt_w[i - 1, j_c]))
                        rate = (commission_bps + spread_mult * hs) / 1e4
                        sleeve_cash[s_idx] += sleeve_shares[s_idx, j_c] * px_out * (1.0 - rate)
                sleeve_shares[s_idx, :] = 0.0
                sleeve_exit_day[s_idx] = -1

        # 2. Open new sleeve `i % 5` if entries scheduled for today
        s_open = i % 5
        if i in by_entry and sleeve_exit_day[s_open] == -1:
            items = by_entry[i]
            k_n = len(items)
            if k_n > 0:
                per_w = min(1.0 / k_n, max_single_w * 5.0)  # <=5% of total portfolio = <=25% of sleeve
                alloc_total = sleeve_cash[s_open]
                for j_c, amt_sig in items:
                    px_in = px_op[j_c]
                    if not (np.isfinite(px_in) and px_in > 0):
                        continue
                    hs = float(measured_half_spread_bps(amt_sig))
                    rate = (commission_bps + spread_mult * hs) / 1e4
                    budget = alloc_total * per_w
                    sh = budget / (px_in * (1.0 + rate))
                    sleeve_shares[s_open, j_c] += sh
                    sleeve_cash[s_open] -= budget
                sleeve_exit_day[s_open] = i + 5

        tot_shares = sleeve_shares.sum(axis=0)
        mark = np.where(np.isfinite(cl_w[i]), cl_w[i], 0.0)
        bond_val = float(np.dot(tot_shares, mark))
        nav = float(sleeve_cash.sum()) + bond_val
        ret = nav / nav_prev - 1.0 if i > start_i else 0.0
        rows.append(
            dict(
                trading_date=dates[i],
                nav=nav,
                ret=ret,
                invested_w=bond_val / nav if nav > 0 else 0.0,
                n_held=int(np.sum(tot_shares > 1e-12)),
            )
        )
        nav_prev = nav
    return pd.DataFrame(rows).iloc[1:].reset_index(drop=True) if len(rows) > 1 else pd.DataFrame(rows)


def evaluate_th2(
    fitted: pd.DataFrame,
    obs: pd.DataFrame,
    summ: pd.DataFrame,
    dates: pd.DatetimeIndex,
    qmt_vwap: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame]]:
    """Evaluate T-H2: >=1*sigma_t0 pullback exit vs hold to causal end, controlling for call counter."""
    codes = np.array(sorted(fitted["bond_code"].unique()))
    date_pos = {d: i for i, d in enumerate(dates)}
    code_pos = {c: j for j, c in enumerate(codes)}
    nd = len(dates)

    op_w = fitted.pivot(index="trading_date", columns="bond_code", values="bond_open").reindex(index=dates, columns=codes).to_numpy(dtype=np.float64)
    cl_raw_w = fitted.pivot(index="trading_date", columns="bond_code", values="bond_close").reindex(index=dates, columns=codes).to_numpy(dtype=np.float64)
    cl_mark_w = pd.DataFrame(cl_raw_w).ffill().to_numpy(dtype=np.float64)
    amt_w = fitted.pivot(index="trading_date", columns="bond_code", values="amount_bound").reindex(index=dates, columns=codes).to_numpy(dtype=np.float64)
    vw_w = qmt_vwap.pivot(index="trading_date", columns="bond_code", values="vwap_0935").reindex(index=dates, columns=codes).to_numpy(dtype=np.float64)

    # First trigger row per episode (already strictly causal from compute_causal_episode_states)
    trigs = obs[obs["th2_trigger_day"]].drop_duplicates("episode_id", keep="first")[
        [
            "episode_id", "trading_date", "day_since_start",
            "abn_frozen", "abn_peak_to_date", "pullback_from_peak", "pullback_in_sigma",
            "curve_shift", "call_count_window", "call_triggered_mech", "pit_premium_pct",
        ]
    ].rename(
        columns={
            "trading_date": "trig_date",
            "day_since_start": "trig_day",
            "abn_frozen": "trig_abn",
            "abn_peak_to_date": "trig_peak",
            "pullback_from_peak": "trig_pullback",
            "pullback_in_sigma": "trig_pb_sigma",
            "curve_shift": "trig_curve_shift",
            "call_count_window": "trig_call_count",
            "call_triggered_mech": "trig_call_triggered",
            "pit_premium_pct": "trig_prem_pct",
        }
    )

    ep = summ.merge(trigs, on="episode_id", how="left")
    ep["triggered"] = ep["trig_date"].notna()

    # Compute paired early-exit vs hold-to-causal-end returns for every episode
    n = len(ep)
    entry_idx_arr = np.full(n, -1, dtype=np.int32)
    early_exit_idx = np.full(n, -1, dtype=np.int32)
    hold_exit_idx = np.full(n, -1, dtype=np.int32)

    ret_early_g = np.full(n, np.nan)
    ret_hold_g = np.full(n, np.nan)
    ret_early_1x = np.full(n, np.nan)
    ret_hold_1x = np.full(n, np.nan)
    ret_early_2x = np.full(n, np.nan)
    ret_hold_2x = np.full(n, np.nan)

    ret_early_vw1x = np.full(n, np.nan)
    ret_hold_vw1x = np.full(n, np.nan)
    ret_early_vw2x = np.full(n, np.nan)
    ret_hold_vw2x = np.full(n, np.nan)
    open_entry_ok = np.zeros(n, dtype=bool)
    open_exit_both_obs = np.zeros(n, dtype=bool)
    vwap_pair_ok = np.zeros(n, dtype=bool)

    for idx_r, row in enumerate(ep.itertuples(index=False)):
        i_t0 = date_pos[row.t0_date]
        i_end = date_pos[row.end_date]
        j_c = code_pos[row.bond_code]
        i_in = i_t0 + 1
        i_hold_out = i_end + 1
        if i_in >= nd or i_hold_out >= nd:
            continue
        i_early_out = (date_pos[row.trig_date] + 1) if row.triggered else i_hold_out
        if i_early_out >= nd:
            continue

        entry_idx_arr[idx_r] = i_in
        early_exit_idx[idx_r] = i_early_out
        hold_exit_idx[idx_r] = i_hold_out

        amt_in = amt_w[i_t0, j_c]
        amt_e_out = amt_w[i_early_out - 1, j_c]
        amt_h_out = amt_w[i_hold_out - 1, j_c]

        px_in = op_w[i_in, j_c]
        if np.isfinite(px_in) and px_in > 0:
            open_entry_ok[idx_r] = True
            px_e = op_w[i_early_out, j_c]
            px_h = op_w[i_hold_out, j_c]
            obs_e = np.isfinite(px_e) and px_e > 0
            obs_h = np.isfinite(px_h) and px_h > 0
            open_exit_both_obs[idx_r] = obs_e and obs_h
            if not obs_e:
                px_e = cl_mark_w[i_early_out, j_c]
            if not obs_h:
                px_h = cl_mark_w[i_hold_out, j_c]
            if np.isfinite(px_e) and px_e > 0 and np.isfinite(px_h) and px_h > 0:
                ret_early_g[idx_r] = (px_e / px_in - 1.0) * 1e4
                ret_hold_g[idx_r] = (px_h / px_in - 1.0) * 1e4
                ret_early_1x[idx_r] = float(trade_net_bps(px_in, px_e, amt_in, amt_e_out, commission_bps=DAILY_COMMISSION_BPS, spread_mult=1.0))
                ret_hold_1x[idx_r] = float(trade_net_bps(px_in, px_h, amt_in, amt_h_out, commission_bps=DAILY_COMMISSION_BPS, spread_mult=1.0))
                ret_early_2x[idx_r] = float(trade_net_bps(px_in, px_e, amt_in, amt_e_out, commission_bps=DAILY_COMMISSION_BPS, spread_mult=2.0))
                ret_hold_2x[idx_r] = float(trade_net_bps(px_in, px_h, amt_in, amt_h_out, commission_bps=DAILY_COMMISSION_BPS, spread_mult=2.0))

        # QMT 09:35 VWAP window
        if dates[i_in] >= pd.Timestamp(MINUTE_START) and dates[i_hold_out] <= pd.Timestamp(MINUTE_END):
            vw_in = vw_w[i_in, j_c]
            if np.isfinite(vw_in) and vw_in > 0:
                vw_e = vw_w[i_early_out, j_c]
                vw_h = vw_w[i_hold_out, j_c]
                if not (np.isfinite(vw_e) and vw_e > 0):
                    vw_e = cl_mark_w[i_early_out, j_c]
                if not (np.isfinite(vw_h) and vw_h > 0):
                    vw_h = cl_mark_w[i_hold_out, j_c]
                if np.isfinite(vw_e) and vw_e > 0 and np.isfinite(vw_h) and vw_h > 0:
                    vwap_pair_ok[idx_r] = True
                    ret_early_vw1x[idx_r] = float(trade_net_bps(vw_in, vw_e, amt_in, amt_e_out, commission_bps=INTRADAY_COMMISSION_BPS, spread_mult=1.0))
                    ret_hold_vw1x[idx_r] = float(trade_net_bps(vw_in, vw_h, amt_in, amt_h_out, commission_bps=INTRADAY_COMMISSION_BPS, spread_mult=1.0))
                    ret_early_vw2x[idx_r] = float(trade_net_bps(vw_in, vw_e, amt_in, amt_e_out, commission_bps=INTRADAY_COMMISSION_BPS, spread_mult=2.0))
                    ret_hold_vw2x[idx_r] = float(trade_net_bps(vw_in, vw_h, amt_in, amt_h_out, commission_bps=INTRADAY_COMMISSION_BPS, spread_mult=2.0))

    ep["entry_idx"] = entry_idx_arr
    ep["early_exit_idx"] = early_exit_idx
    ep["hold_exit_idx"] = hold_exit_idx
    ep["open_entry_ok"] = open_entry_ok
    ep["open_exit_both_obs"] = open_exit_both_obs
    ep["vwap_pair_ok"] = vwap_pair_ok
    ep["diff_gross_bp"] = ret_early_g - ret_hold_g
    ep["diff_net1x_bp"] = ret_early_1x - ret_hold_1x
    ep["diff_net2x_bp"] = ret_early_2x - ret_hold_2x
    ep["ret_early_1x_bp"] = ret_early_1x
    ep["ret_hold_1x_bp"] = ret_hold_1x
    ep["diff_vwap1x_bp"] = ret_early_vw1x - ret_hold_vw1x
    ep["diff_vwap2x_bp"] = ret_early_vw2x - ret_hold_vw2x

    # Statistical tests on triggered episodes (overall, by segment, by call-counter stratum, and controlled OLS)
    test_rows = []
    for mode, dcol_1x, dcol_2x, segs in [
        ("day_open_full", "diff_net1x_bp", "diff_net2x_bp", ["ALL", "S1", "S2", "S3"]),
        ("0935_vwap_qmt", "diff_vwap1x_bp", "diff_vwap2x_bp", ["QMT_202512_202609"]),
    ]:
        for seg in segs:
            if seg == "ALL":
                g = ep[ep["triggered"] & ep[dcol_1x].notna()].copy()
            elif seg in ("S1", "S2", "S3"):
                g = ep[ep["triggered"] & (ep["segment"] == seg) & ep[dcol_1x].notna()].copy()
            else:
                g = ep[ep["triggered"] & ep["vwap_pair_ok"] & ep[dcol_1x].notna()].copy()
            if len(g) < 20:
                continue

            st1 = day_clustered_mean_stats(g[dcol_1x].to_numpy(), g["trig_date"].to_numpy(), hac_lags=5)
            st2 = day_clustered_mean_stats(g[dcol_2x].to_numpy(), g["trig_date"].to_numpy(), hac_lags=5)

            # Controlled OLS: diff ~ 1 + call_frac + call_triggered + curve_shift
            # Intercept = expected early-exit gain when call_count=0 & curve_shift=0!
            X_ctl = np.column_stack([
                np.ones(len(g)),
                g["trig_call_count"].fillna(0.0).to_numpy() / 30.0,
                g["trig_call_triggered"].fillna(False).astype(np.float64).to_numpy(),
                g["trig_curve_shift"].fillna(0.0).to_numpy(),
            ])
            ctl_tbl = ols_clustered_inference(
                g[dcol_1x].to_numpy(),
                X_ctl,
                ["intercept_call0", "call_frac", "call_triggered", "curve_shift"],
                g["trig_date"].to_numpy(),
                g["bond_code"].to_numpy(),
                hac_lags=5,
                day_fe=False,
            )
            r_int = ctl_tbl[ctl_tbl["term"] == "intercept_call0"].iloc[0]
            r_cf = ctl_tbl[ctl_tbl["term"] == "call_frac"].iloc[0]

            test_rows.append(
                dict(
                    entry_mode=mode,
                    segment=seg,
                    stratum="ALL_TRIGGERED",
                    n_triggered=st1["n"],
                    days=st1["days"],
                    diff_net1x_bp=st1["mean"],
                    median_diff_bp=st1["median"],
                    win_rate=st1["win_rate"],
                    se_day=st1["se_day"],
                    t_day=st1["t_day"],
                    se_hac=st1["se_hac"],
                    t_hac=st1["t_hac"],
                    p_hac=st1["p_hac"],
                    diff_net2x_bp=st2["mean"],
                    t_hac_2x=st2["t_hac"],
                    ctl_intercept_call0_bp=float(r_int["coef"]),
                    ctl_intercept_t_hac=float(r_int["t_dk"]),
                    ctl_intercept_p_hac=float(r_int["p_dk"]),
                    ctl_call_frac_coef_bp=float(r_cf["coef"]),
                    ctl_call_frac_t_hac=float(r_cf["t_dk"]),
                )
            )

            # Call-counter stratification (ALL and QMT)
            if seg in ("ALL", "QMT_202512_202609"):
                for slabel, smask in [
                    ("call_count == 0", g["trig_call_count"].fillna(0) == 0),
                    ("call_count 1-9", (g["trig_call_count"].fillna(0) >= 1) & (g["trig_call_count"].fillna(0) < 10)),
                    ("call_count >= 10 (forced-call zone)", g["trig_call_count"].fillna(0) >= 10),
                ]:
                    gs = g[smask]
                    if len(gs) < 10:
                        continue
                    sts = day_clustered_mean_stats(gs[dcol_1x].to_numpy(), gs["trig_date"].to_numpy(), hac_lags=5)
                    test_rows.append(
                        dict(
                            entry_mode=mode,
                            segment=seg,
                            stratum=slabel,
                            n_triggered=sts["n"],
                            days=sts["days"],
                            diff_net1x_bp=sts["mean"],
                            median_diff_bp=sts["median"],
                            win_rate=sts["win_rate"],
                            se_day=sts["se_day"],
                            t_day=sts["t_day"],
                            se_hac=sts["se_hac"],
                            t_hac=sts["t_hac"],
                            p_hac=sts["p_hac"],
                            diff_net2x_bp=np.nan,
                            t_hac_2x=np.nan,
                            ctl_intercept_call0_bp=np.nan,
                            ctl_intercept_t_hac=np.nan,
                            ctl_intercept_p_hac=np.nan,
                            ctl_call_frac_coef_bp=np.nan,
                            ctl_call_frac_t_hac=np.nan,
                        )
                    )

    th2_tests = pd.DataFrame(test_rows)

    # Tradable daily-NAV portfolios comparing Early-Exit vs Hold-to-Causal-End across all causal episodes
    nav_dfs: dict[str, pd.DataFrame] = {}
    port_rows = []
    for pname, exit_col, is_strat in [
        ("th2_early_exit_ep", "early_exit_idx", True),
        ("th2_hold_end_ep", "hold_exit_idx", False),
    ]:
        for sm in (1.0, 2.0):
            tag = pname if sm == 1.0 else f"{pname}_2x"
            nav_df = _simulate_episode_portfolio_nav(ep, exit_col, fitted, dates, codes, spread_mult=sm)
            if sm == 1.0:
                nav_dfs[pname] = nav_df
            segs = compute_segment_metrics(nav_df, date_col="trading_date", ret_col="ret")
            port_rows.append(
                dict(
                    strategy=tag,
                    base_name=pname,
                    spread_mult=sm,
                    is_new_strategy=(is_strat and sm == 1.0),
                    ALL_ann=segs["ALL"]["annual_return"],
                    S1_ann=segs["S1"]["annual_return"],
                    S2_ann=segs["S2"]["annual_return"],
                    S3_ann=segs["S3"]["annual_return"],
                    ALL_mdd=segs["ALL"]["max_drawdown"],
                    ALL_sharpe=segs["ALL"]["sharpe"],
                    S1_sharpe=segs["S1"]["sharpe"],
                    S2_sharpe=segs["S2"]["sharpe"],
                    S3_sharpe=segs["S3"]["sharpe"],
                    days=segs["ALL"]["days"],
                    mean_invested_w=float(nav_df["invested_w"].mean()),
                    mean_n_held=float(nav_df["n_held"].mean()),
                )
            )
    th2_ports = pd.DataFrame(port_rows)

    # Paired daily NAV difference: th2_early_exit_ep - th2_hold_end_ep
    m_pair = nav_dfs["th2_early_exit_ep"][["trading_date", "ret"]].merge(
        nav_dfs["th2_hold_end_ep"][["trading_date", "ret"]], on="trading_date", suffixes=("_e", "_h")
    )
    m_pair["diff_bp"] = (m_pair["ret_e"] - m_pair["ret_h"]) * 1e4
    paired_rows = []
    for seg, (s0, s1) in [("ALL", ("2020-01-01", DAILY_END)), ("S1", ("2020-01-01", "2022-07-31")),
                          ("S2", ("2022-08-01", "2023-12-31")), ("S3", ("2024-01-01", DAILY_END))]:
        z = m_pair[m_pair["trading_date"].between(pd.Timestamp(s0), pd.Timestamp(s1))]
        mu, se, t, pval = newey_west_mean_t(z["diff_bp"].to_numpy(), max_lag=5)
        paired_rows.append(dict(segment=seg, days=len(z), mean_diff_bp_day=mu, ann_diff_pct=mu * 252 / 100, se_hac5=se, t_hac5=t, p_hac5=pval))
    th2_paired_nav = pd.DataFrame(paired_rows)

    return ep, th2_tests, th2_ports, th2_paired_nav, nav_dfs


def _simulate_episode_portfolio_nav(
    ep: pd.DataFrame,
    exit_col: str,
    fitted: pd.DataFrame,
    dates: pd.DatetimeIndex,
    codes: np.ndarray,
    *,
    max_single_w: float = 0.05,
    commission_bps: float = DAILY_COMMISSION_BPS,
    spread_mult: float = 1.0,
) -> pd.DataFrame:
    """Daily-NAV portfolio holding active causal episodes (equal-weight, 5% max single-bond cap)."""
    nd, nc = len(dates), len(codes)
    code_pos = {c: j for j, c in enumerate(codes)}

    op_w = fitted.pivot(index="trading_date", columns="bond_code", values="bond_open").reindex(index=dates, columns=codes).to_numpy(dtype=np.float64)
    cl_w = fitted.pivot(index="trading_date", columns="bond_code", values="bond_close").reindex(index=dates, columns=codes).ffill().to_numpy(dtype=np.float64)
    amt_w = fitted.pivot(index="trading_date", columns="bond_code", values="amount_bound").reindex(index=dates, columns=codes).to_numpy(dtype=np.float64)

    entries_by_day: dict[int, list[int]] = {}
    exits_by_day: dict[int, list[int]] = {}
    for row in ep.itertuples(index=False):
        i_in = int(row.entry_idx)
        i_out = int(getattr(row, exit_col))
        if i_in < 1 or i_out <= i_in or (not row.open_entry_ok):
            continue
        j_c = code_pos[row.bond_code]
        entries_by_day.setdefault(i_in, []).append(j_c)
        exits_by_day.setdefault(i_out, []).append(j_c)

    start_i = min(entries_by_day.keys()) if entries_by_day else 1
    shares = np.zeros(nc, dtype=np.float64)
    cash = 1.0
    nav_prev = 1.0
    rows = []

    for i in range(start_i, nd):
        px_op = op_w[i]
        # 1. Process scheduled exits at today's open
        for j_c in exits_by_day.get(i, []):
            if shares[j_c] > 1e-12:
                px_out = px_op[j_c] if (np.isfinite(px_op[j_c]) and px_op[j_c] > 0) else cl_w[i, j_c]
                if np.isfinite(px_out) and px_out > 0:
                    hs = float(measured_half_spread_bps(amt_w[i - 1, j_c]))
                    rate = (commission_bps + spread_mult * hs) / 1e4
                    cash += shares[j_c] * px_out * (1.0 - rate)
                shares[j_c] = 0.0

        # 2. Process scheduled entries at today's open (capped at 5% of current NAV per bond)
        new_js = [j for j in entries_by_day.get(i, []) if shares[j] <= 1e-12 and np.isfinite(px_op[j]) and px_op[j] > 0]
        if new_js and cash > 1e-9:
            mark_open = np.where(np.isfinite(px_op) & (px_op > 0), px_op, cl_w[i - 1])
            mark_open = np.where(np.isfinite(mark_open), mark_open, 0.0)
            nav_open = cash + float(np.dot(shares, mark_open))
            per_budget = min(nav_open * max_single_w, cash / len(new_js))
            for j_c in new_js:
                hs = float(measured_half_spread_bps(amt_w[i - 1, j_c]))
                rate = (commission_bps + spread_mult * hs) / 1e4
                sh = per_budget / (px_op[j_c] * (1.0 + rate))
                shares[j_c] += sh
                cash -= per_budget

        mark = np.where(np.isfinite(cl_w[i]), cl_w[i], 0.0)
        bond_val = float(np.dot(shares, mark))
        nav = cash + bond_val
        ret = nav / nav_prev - 1.0 if i > start_i else 0.0
        rows.append(
            dict(
                trading_date=dates[i],
                nav=nav,
                ret=ret,
                invested_w=bond_val / nav if nav > 0 else 0.0,
                n_held=int(np.sum(shares > 1e-12)),
            )
        )
        nav_prev = nav
    return pd.DataFrame(rows).iloc[1:].reset_index(drop=True) if len(rows) > 1 else pd.DataFrame(rows)


def run_part_t_all() -> dict[str, Any]:
    """Execute full Part T (T-H1 & T-H2) pipeline with Holm m=2 and attempt logging."""
    STEP3_OUT.mkdir(parents=True, exist_ok=True)
    panel = load_daily_panel_safe()
    qmt_vwap = extract_qmt_vwap_windows()
    fitted, obs, summ, dates = build_part_t_dataset(panel)
    del panel
    gc.collect()

    d2, th1_tests, th1_ports, th1_navs = evaluate_th1(fitted, obs, dates, qmt_vwap)
    ep, th2_tests, th2_ports, th2_paired_nav, th2_navs = evaluate_th2(fitted, obs, summ, dates, qmt_vwap)

    # Apply Holm family m=2 across (T-H1, T-H2) for BOTH full-period (open) and QMT (09:35 VWAP)
    holm_rows = []
    for label, m1, seg1, m2, seg2 in [
        ("FULL_2020_2026_open", "day3_open_full", "ALL", "day_open_full", "ALL"),
        ("QMT_202512_202609_0935_vwap", "day3_0935_vwap_qmt", "QMT_202512_202609", "0935_vwap_qmt", "QMT_202512_202609"),
    ]:
        r1 = th1_tests[(th1_tests["entry_mode"] == m1) & (th1_tests["segment"] == seg1)].iloc[0]
        r2 = th2_tests[(th2_tests["entry_mode"] == m2) & (th2_tests["segment"] == seg2) & (th2_tests["stratum"] == "ALL_TRIGGERED")].iloc[0]
        p_raw = np.array([float(r1["p_hac_net1x"]), float(r2["p_hac"])], dtype=np.float64)
        p_holm = holm_bonferroni(p_raw)
        holm_rows.append(
            dict(
                sample=label, hypothesis="T-H1",
                estimate_bp=float(r1["diff_net1x_bp"]), se_day=float(r1["se_day_net1x"]),
                se_hac=float(r1["se_hac_net1x"]), t_hac=float(r1["t_hac_net1x"]),
                p_raw=float(p_raw[0]), holm_p=float(p_holm[0]),
                n=int(r1["n_total"]), days=int(r1["days"]),
            )
        )
        holm_rows.append(
            dict(
                sample=label, hypothesis="T-H2",
                estimate_bp=float(r2["diff_net1x_bp"]), se_day=float(r2["se_day"]),
                se_hac=float(r2["se_hac"]), t_hac=float(r2["t_hac"]),
                p_raw=float(p_raw[1]), holm_p=float(p_holm[1]),
                n=int(r2["n_triggered"]), days=int(r2["days"]),
            )
        )
    holm_df = pd.DataFrame(holm_rows)

    # Coverage summary (missing entry/exit prices reported honestly)
    qmt_d2 = d2[d2["entry_date"].between(pd.Timestamp(MINUTE_START), pd.Timestamp(MINUTE_END))]
    qmt_ep = ep[ep["t0_date"].between(pd.Timestamp(MINUTE_START), pd.Timestamp(MINUTE_END))]
    cov_df = pd.DataFrame(
        [
            dict(
                part="T-H1_full_open",
                eligible_events=int(len(d2)),
                warmup_dropped=int(d2["is_top_abn"].isna().sum()),
                entry_missing=int((d2["is_top_abn"].notna() & (~d2["entry_open_avail"])).sum()),
                exit_missing_ffilled=int((d2["ret_open_net1x_bp"].notna() & (~d2["exit_open_obs"])).sum()),
                valid_tested=int((d2["is_top_abn"].notna() & d2["ret_open_net1x_bp"].notna()).sum()),
            ),
            dict(
                part="T-H1_qmt_0935_vwap",
                eligible_events=int(len(qmt_d2)),
                warmup_dropped=int(qmt_d2["is_top_abn"].isna().sum()),
                entry_missing=int((qmt_d2["is_top_abn"].notna() & (~qmt_d2["entry_vwap_avail"])).sum()),
                exit_missing_ffilled=int((qmt_d2["ret_vwap_net1x_bp"].notna() & (~qmt_d2["exit_vwap_obs"])).sum()),
                valid_tested=int((qmt_d2["is_top_abn"].notna() & qmt_d2["ret_vwap_net1x_bp"].notna()).sum()),
            ),
            dict(
                part="T-H2_full_open",
                eligible_events=int(len(ep)),
                warmup_dropped=int((~ep["triggered"]).sum()),
                entry_missing=int((ep["triggered"] & (~ep["open_entry_ok"])).sum()),
                exit_missing_ffilled=int((ep["triggered"] & ep["diff_net1x_bp"].notna() & (~ep["open_exit_both_obs"])).sum()),
                valid_tested=int((ep["triggered"] & ep["diff_net1x_bp"].notna()).sum()),
            ),
            dict(
                part="T-H2_qmt_0935_vwap",
                eligible_events=int(len(qmt_ep)),
                warmup_dropped=int((~qmt_ep["triggered"]).sum()),
                entry_missing=int((qmt_ep["triggered"] & (~qmt_ep["vwap_pair_ok"])).sum()),
                exit_missing_ffilled=0,
                valid_tested=int((qmt_ep["triggered"] & qmt_ep["diff_vwap1x_bp"].notna()).sum()),
            ),
        ]
    )

    # Save outputs
    th1_tests.to_parquet(STEP3_OUT / "th1_tests.parquet", index=False)
    th1_ports.to_parquet(STEP3_OUT / "th1_portfolios.parquet", index=False)
    th2_tests.to_parquet(STEP3_OUT / "th2_tests.parquet", index=False)
    th2_ports.to_parquet(STEP3_OUT / "th2_portfolios.parquet", index=False)
    th2_paired_nav.to_parquet(STEP3_OUT / "th2_paired_nav.parquet", index=False)
    holm_df.to_parquet(STEP3_OUT / "part_t_holm.parquet", index=False)
    cov_df.to_parquet(STEP3_OUT / "part_t_coverage.parquet", index=False)

    for k, df_n in {**th1_navs, **th2_navs}.items():
        df_n.to_parquet(STEP3_OUT / f"nav_{k}.parquet", index=False)

    # Log to D:/quant/research_reframe/research_log/attempts.jsonl
    for _, r in holm_df.iterrows():
        log_step3_record(
            attempt_id=f"part_t_{r['hypothesis']}_{r['sample']}",
            hypothesis=str(r["hypothesis"]),
            spec=dict(test_type="part_t_event_test", sample=r["sample"], holm_m=2, cooldown_days=10),
            max_date_read=DAILY_END,
            is_strategy=False,
            metrics=r.to_dict(),
            artifact=str(STEP3_OUT / "part_t_holm.parquet"),
        )
    for df_p, hyp in [(th1_ports, "T-H1"), (th2_ports, "T-H2")]:
        for _, r in df_p.iterrows():
            log_step3_record(
                attempt_id=f"part_t_port_{r['strategy']}",
                hypothesis=hyp,
                spec=dict(test_type="tradable_portfolio", name=r["strategy"], spread_mult=float(r["spread_mult"])),
                max_date_read=DAILY_END,
                is_strategy=bool(r["is_new_strategy"]),
                metrics=r.to_dict(),
                artifact=str(STEP3_OUT / f"nav_{r['base_name']}.parquet"),
            )

    rss = current_rss_gb()
    return dict(
        th1_tests=th1_tests,
        th1_ports=th1_ports,
        th2_tests=th2_tests,
        th2_ports=th2_ports,
        th2_paired_nav=th2_paired_nav,
        holm=holm_df,
        coverage=cov_df,
        nav_map={**th1_navs, **th2_navs},
        rss_gb=rss,
    )


if __name__ == "__main__":
    res = run_part_t_all()
    print(f"[Part T] Done. RSS={res['rss_gb']:.2f} GB")
    print("\n--- Part T Holm m=2 Summary ---")
    print(res["holm"].to_string(index=False))
    print("\n--- T-H1 by Segment ---")
    print(res["th1_tests"][["entry_mode", "segment", "n_top", "n_other", "diff_net1x_bp", "se_hac_net1x", "t_hac_net1x", "p_hac_net1x", "diff_ctl_net1x_bp", "t_hac_ctl_net1x", "idio_only_diff_net1x_bp", "idio_only_t_hac"]].to_string(index=False))
    print("\n--- T-H2 by Segment & Call Stratum ---")
    print(res["th2_tests"][["entry_mode", "segment", "stratum", "n_triggered", "diff_net1x_bp", "se_hac", "t_hac", "p_hac", "ctl_intercept_call0_bp", "ctl_intercept_t_hac"]].to_string(index=False))
    print("\n--- Part T Portfolios ---")
    print(pd.concat([res["th1_ports"], res["th2_ports"]], ignore_index=True)[["strategy", "ALL_ann", "S1_ann", "S2_ann", "S3_ann", "ALL_mdd", "ALL_sharpe"]].to_string(index=False))
