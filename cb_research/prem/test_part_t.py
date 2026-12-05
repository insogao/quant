"""Step 3 — Part T (PREREG v1.0 §4): T-H1 (Abnormal-Premium Expansion Entry) & T-H2 (1-sigma Pullback Exit).

Exact pre-registered specification:
- Reuse `episodes.py` (`fit_daily_premium_curves`, `build_trend_episodes`):
  * Frozen-t0 cross-sectional spline curve `f_{t0}(m_t)` -> `abn_frozen = log(1+prem) - f_{t0}(m_t)`.
  * Decomposition `abn_frozen = curve_shift + idio_resid` reported separately.
  * Causal start: MA5_slope > 0 & amount_5/amount_20 > 1.2, 10-trading-day cooldown, bond_close >= 100.
  * Causal end: MA5_slope <= 0 for 2 consecutive trading days (or loss of quote).
- T-H1 (entry):
  * Among episodes still active after day 2 close, top-tercile `delta_abn_frozen` over days 1-2
    (strictly causal expanding 66.7th percentile of prior day-2 episodes) -> higher 5-day bond return
    than other starts.
  * Exact-spec 09:35 VWAP (`day 3 09:35 VWAP -> day 8 09:35 VWAP`) on QMT 2025-12..2026-09;
    full-period extension (`day 3 open -> day 8 open`) across ALL/S1/S2/S3 (2020-01..2026-09).
- T-H2 (exit):
  * Within episodes entered at day 1 open (or day 1 09:35 VWAP on QMT window), first day `d < d_end`
    where `peak_to_date(abn_frozen) - abn_frozen_d >= 1 * sigma_t0` (causal per-bond trailing 20d SD
    of `idio_resid_t` frozen at `t0`, fallback cross-sectional median) -> causal exit at `d+1 open`
    beats holding until causal end (`d_end+1 open`), paired net of measured half-spread + 2x stress.
  * Controls: mechanical call counter (`call_count_window`, `call_triggered_mech`, stratified <10 vs >=10
    and controlled regression).
- Holm family m = 2 (T-H1, T-H2) on both full-period and QMT 09:35 VWAP samples.
- Tradable daily-NAV strategies counted in N=83 DSR tally and logged to attempts.jsonl.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from cb_research.prem.config import (
    DAILY_END,
    MINUTE_END,
    MINUTE_START,
    PREM_OUT,
    assert_not_sealed,
    current_rss_gb,
)
from cb_research.prem.episodes import build_trend_episodes, fit_daily_premium_curves
from cb_research.prem.step3_common import (
    INTRADAY_COMMISSION_BPS,
    SEGMENT_PERIODS,
    compute_segment_metrics,
    day_clustered_mean_stats,
    holm_bonferroni,
    log_step3_attempt,
    measured_half_spread_bps,
    newey_west_mean_t,
    ols_clustered_inference,
    round_trip_cost_bps,
)


def _build_episode_dataset(panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DatetimeIndex]:
    """Fit daily premium curves, compute causal per-bond idio_sd20, and build all causal episodes."""
    curve_coefs, fitted = fit_daily_premium_curves(panel, min_bonds=30, min_bond_price=100.0)
    fitted = fitted.sort_values(["bond_code", "trading_date"]).reset_index(drop=True)

    # Strictly causal per-bond trailing 20-session SD of idio_resid_t (using only <= t)
    fitted["idio_sd20"] = fitted.groupby("bond_code", sort=False)["idio_resid_t"].transform(
        lambda s: s.rolling(20, min_periods=10).std()
    )
    # Cross-sectional median of idio_sd20 on each day as causal fallback for newly listed bonds
    elig = fitted["eligible_clean"].fillna(False).astype(bool) & fitted["bond_ge_100"].fillna(False).astype(bool)
    day_med_sd = fitted.loc[elig].groupby("trading_date")["idio_sd20"].median()
    fitted["idio_sd20_causal"] = fitted["idio_sd20"].fillna(fitted["trading_date"].map(day_med_sd))
    # Final fallback if very early days in 2020-01 have <10 sessions
    fitted["idio_sd20_causal"] = fitted["idio_sd20_causal"].fillna(0.01)

    obs, summ = build_trend_episodes(
        fitted,
        curve_coefs,
        amount_ratio_threshold=1.2,
        cooldown_days=10,
        end_neg_days=2,
        min_bond_price=100.0,
    )
    # Attach causal sigma_t0 frozen at t0_date to obs & summ
    sd_map = fitted[["bond_code", "trading_date", "idio_sd20_causal", "amount_bound", "bond_open"]].rename(
        columns={"trading_date": "t0_date", "idio_sd20_causal": "sigma_t0", "amount_bound": "t0_amount", "bond_open": "t0_open"}
    )
    summ = summ.merge(sd_map[["bond_code", "t0_date", "sigma_t0", "t0_amount"]], on=["bond_code", "t0_date"], how="left")
    obs = obs.merge(summ[["episode_id", "sigma_t0", "end_date", "duration_days"]], on="episode_id", how="left")
    obs = obs.merge(
        fitted[["bond_code", "trading_date", "amount_bound", "bond_open"]],
        on=["bond_code", "trading_date"],
        how="left",
    )

    dates = pd.DatetimeIndex(sorted(fitted["trading_date"].unique()))
    return fitted, obs, summ, dates


def _evaluate_th1(
    fitted: pd.DataFrame,
    obs: pd.DataFrame,
    dates: pd.DatetimeIndex,
    qmt_vwap: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run T-H1: top-tercile day 1-2 abnormal-premium expansion -> 5-day return from day 3."""
    codes = np.array(sorted(fitted["bond_code"].unique()))
    op_w = fitted.pivot(index="trading_date", columns="bond_code", values="bond_open").reindex(index=dates, columns=codes)
    cl_w = fitted.pivot(index="trading_date", columns="bond_code", values="bond_close").reindex(index=dates, columns=codes).ffill()
    amt_w = fitted.pivot(index="trading_date", columns="bond_code", values="amount_bound").reindex(index=dates, columns=codes)

    # Also build wide QMT 09:35 VWAP table
    vwap_w = qmt_vwap.pivot(index="trading_date", columns="bond_code", values="vwap_0935").reindex(index=dates, columns=codes)

    # Day-2 observations of episodes that are STILL active after day 2 close (duration_days > 2, causal!)
    d2 = obs[(obs["day_since_start"] == 2) & (obs["duration_days"] > 2)].copy()
    d2 = d2.sort_values(["trading_date", "bond_code"]).reset_index(drop=True)

    # Strictly causal expanding 66.7th percentile of delta_abn_frozen (and delta_idio) using strictly prior dates
    date_groups = d2.groupby("trading_date", sort=True).indices
    past_abn: list[float] = []
    past_idio: list[float] = []
    thr_abn = np.full(len(d2), np.nan, dtype=np.float64)
    thr_idio = np.full(len(d2), np.nan, dtype=np.float64)
    for dt, idx in date_groups.items():
        if len(past_abn) >= 60:
            thr_abn[idx] = float(np.quantile(past_abn, 2.0 / 3.0))
            thr_idio[idx] = float(np.quantile(past_idio, 2.0 / 3.0))
        vals_a = d2["delta_abn_frozen"].to_numpy()[idx]
        vals_i = d2["delta_idio"].to_numpy()[idx]
        past_abn.extend(vals_a[np.isfinite(vals_a)].tolist())
        past_idio.extend(vals_i[np.isfinite(vals_i)].tolist())

    d2["causal_q67_abn"] = thr_abn
    d2["causal_q67_idio"] = thr_idio
    d2["top_tercile_abn"] = (d2["delta_abn_frozen"] >= d2["causal_q67_abn"]).where(d2["causal_q67_abn"].notna())
    d2["top_tercile_idio"] = (d2["delta_idio"] >= d2["causal_q67_idio"]).where(d2["causal_q67_idio"].notna())

    # Lookup day 3 (+1 session from day 2) and day 8 (+6 sessions from day 2 -> 5 full trading days held)
    date_to_i = {d: i for i, d in enumerate(dates)}
    code_to_j = {c: j for j, c in enumerate(codes)}
    op_np = op_w.to_numpy(dtype=np.float64)
    cl_np = cl_w.to_numpy(dtype=np.float64)
    amt_np = amt_w.to_numpy(dtype=np.float64)
    vw_np = vwap_w.to_numpy(dtype=np.float64)
    n_days = len(dates)

    i_d2 = d2["trading_date"].map(date_to_i).to_numpy(dtype=np.int64)
    j_b = d2["bond_code"].map(code_to_j).to_numpy(dtype=np.int64)

    entry_open = np.full(len(d2), np.nan)
    exit_open = np.full(len(d2), np.nan)
    entry_vwap = np.full(len(d2), np.nan)
    exit_vwap = np.full(len(d2), np.nan)
    amt_in = np.full(len(d2), np.nan)
    amt_out = np.full(len(d2), np.nan)
    entry_date = np.full(len(d2), pd.NaT, dtype="datetime64[ns]")
    exit_date = np.full(len(d2), pd.NaT, dtype="datetime64[ns]")

    for k in range(len(d2)):
        i2 = i_d2[k]
        j = j_b[k]
        i_in = i2 + 1
        i_out = i2 + 6
        if i_in >= n_days or i_out >= n_days:
            continue
        entry_date[k] = dates[i_in]
        exit_date[k] = dates[i_out]
        amt_in[k] = amt_np[i2, j]
        amt_out[k] = amt_np[i_out - 1, j]

        p_in = op_np[i_in, j]
        p_out = op_np[i_out, j]
        if not (np.isfinite(p_out) and p_out > 0):
            p_out = cl_np[i_out, j]
        if np.isfinite(p_in) and p_in > 0 and np.isfinite(p_out) and p_out > 0:
            entry_open[k] = p_in
            exit_open[k] = p_out

        v_in = vw_np[i_in, j]
        v_out = vw_np[i_out, j]
        if not (np.isfinite(v_out) and v_out > 0):
            v_out = p_out
        if np.isfinite(v_in) and v_in > 0 and np.isfinite(v_out) and v_out > 0:
            entry_vwap[k] = v_in
            exit_vwap[k] = v_out

    d2["entry_date"] = entry_date
    d2["exit_date"] = exit_date
    d2["ret_open_gross_bp"] = (exit_open / entry_open - 1.0) * 1e4
    d2["ret_vwap_gross_bp"] = (exit_vwap / entry_vwap - 1.0) * 1e4

    rt_1x = round_trip_cost_bps(amt_in, amt_out, commission_bps=INTRADAY_COMMISSION_BPS, spread_mult=1.0)
    rt_2x = round_trip_cost_bps(amt_in, amt_out, commission_bps=INTRADAY_COMMISSION_BPS, spread_mult=2.0)
    d2["rt_cost_1x_bp"] = rt_1x
    d2["rt_cost_2x_bp"] = rt_2x
    d2["ret_open_net1x_bp"] = d2["ret_open_gross_bp"] - rt_1x
    d2["ret_open_net2x_bp"] = d2["ret_open_gross_bp"] - rt_2x
    d2["ret_vwap_net1x_bp"] = d2["ret_vwap_gross_bp"] - rt_1x
    d2["ret_vwap_net2x_bp"] = d2["ret_vwap_gross_bp"] - rt_2x

    # Run statistical tests across ALL/S1/S2/S3 (open) and QMT 09:35 VWAP
    rows = []
    test_specs = [
        ("daily_open", "abn_frozen", "top_tercile_abn", "ret_open_net1x_bp", "1x_spread", ["ALL", "S1", "S2", "S3"]),
        ("daily_open", "abn_frozen", "top_tercile_abn", "ret_open_net2x_bp", "2x_stress", ["ALL", "S1", "S2", "S3"]),
        ("daily_open", "abn_frozen", "top_tercile_abn", "ret_open_gross_bp", "gross", ["ALL"]),
        ("daily_open", "idio_resid", "top_tercile_idio", "ret_open_net1x_bp", "1x_spread", ["ALL", "S1", "S2", "S3"]),
        ("qmt_vwap0935", "abn_frozen", "top_tercile_abn", "ret_vwap_net1x_bp", "1x_spread", ["QMT_202512_202609"]),
        ("qmt_vwap0935", "abn_frozen", "top_tercile_abn", "ret_vwap_net2x_bp", "2x_stress", ["QMT_202512_202609"]),
        ("qmt_vwap0935", "idio_resid", "top_tercile_idio", "ret_vwap_net1x_bp", "1x_spread", ["QMT_202512_202609"]),
    ]

    for mode, sig_kind, flag_col, ret_col, cost_case, segs in test_specs:
        for seg in segs:
            if seg == "ALL":
                sub = d2
            elif seg in ("S1", "S2", "S3"):
                sub = d2[d2["segment"] == seg]
            else:
                sub = d2[(d2["trading_date"] >= pd.Timestamp(MINUTE_START)) & (d2["trading_date"] <= pd.Timestamp(MINUTE_END))]
            sub = sub[sub[flag_col].notna() & sub[ret_col].notna()].copy()
            if len(sub) < 30:
                continue
            top_m = sub[flag_col].eq(True)
            s_top = day_clustered_mean_stats(sub.loc[top_m, ret_col].to_numpy(), sub.loc[top_m, "trading_date"].to_numpy(), hac_lags=5)
            s_oth = day_clustered_mean_stats(sub.loc[~top_m, ret_col].to_numpy(), sub.loc[~top_m, "trading_date"].to_numpy(), hac_lags=5)

            # OLS: y ~ 1 + top_tercile (uncontrolled diff) & controlled for t0_parity, t0_premium_pct, call_count
            y = sub[ret_col].to_numpy(dtype=np.float64)
            x_flag = top_m.astype(np.float64).to_numpy()
            days_arr = sub["trading_date"].to_numpy()
            bonds_arr = sub["bond_code"].to_numpy()

            reg_un = ols_clustered_inference(
                y, np.column_stack([np.ones(len(sub)), x_flag]), ["intercept", "top_minus_other"],
                days_arr, bonds_arr, hac_lags=5, day_fe=False,
            )
            r_un = reg_un[reg_un["term"] == "top_minus_other"].iloc[0]

            # Controlled OLS (with call counter + t0_premium + log_t0_parity)
            X_ctrl = np.column_stack([
                np.ones(len(sub)),
                x_flag,
                np.log(sub["t0_parity"].clip(lower=1.0).to_numpy()),
                sub["t0_premium_pct"].to_numpy() / 100.0,
                sub["call_count_window"].fillna(0.0).to_numpy() / 30.0,
            ])
            reg_ct = ols_clustered_inference(
                y, X_ctrl, ["intercept", "top_minus_other", "log_t0_parity", "t0_prem", "call_frac"],
                days_arr, bonds_arr, hac_lags=5, day_fe=False,
            )
            r_ct = reg_ct[reg_ct["term"] == "top_minus_other"].iloc[0]

            rows.append(
                dict(
                    entry_mode=mode,
                    signal_kind=sig_kind,
                    cost_case=cost_case,
                    segment=seg,
                    n_total=int(len(sub)),
                    days=int(r_un["days"]),
                    n_top=int(s_top["n"]),
                    mean_top_bp=float(s_top["mean"]),
                    t_top_hac=float(s_top["t_hac"]),
                    n_other=int(s_oth["n"]),
                    mean_other_bp=float(s_oth["mean"]),
                    t_other_hac=float(s_oth["t_hac"]),
                    diff_bp=float(r_un["coef"]),
                    se_day=float(r_un["se_day"]),
                    t_day=float(r_un["t_day"]),
                    p_day=float(r_un["p_day"]),
                    se_dk=float(r_un["se_dk"]),
                    t_dk=float(r_un["t_dk"]),
                    p_dk=float(r_un["p_dk"]),
                    t_twoway=float(r_un["t_twoway"]),
                    ctrl_diff_bp=float(r_ct["coef"]),
                    ctrl_t_dk=float(r_ct["t_dk"]),
                    ctrl_p_dk=float(r_ct["p_dk"]),
                )
            )
    return d2, pd.DataFrame(rows)


def _evaluate_th2(
    fitted: pd.DataFrame,
    obs: pd.DataFrame,
    dates: pd.DatetimeIndex,
    qmt_vwap: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run T-H2: 1-sigma abnormal-premium pullback exit vs holding until causal trend end."""
    codes = np.array(sorted(fitted["bond_code"].unique()))
    op_w = fitted.pivot(index="trading_date", columns="bond_code", values="bond_open").reindex(index=dates, columns=codes)
    cl_w = fitted.pivot(index="trading_date", columns="bond_code", values="bond_close").reindex(index=dates, columns=codes).ffill()
    amt_w = fitted.pivot(index="trading_date", columns="bond_code", values="amount_bound").reindex(index=dates, columns=codes)
    vwap_w = qmt_vwap.pivot(index="trading_date", columns="bond_code", values="vwap_0935").reindex(index=dates, columns=codes)

    date_to_i = {d: i for i, d in enumerate(dates)}
    code_to_j = {c: j for j, c in enumerate(codes)}
    op_np = op_w.to_numpy(dtype=np.float64)
    cl_np = cl_w.to_numpy(dtype=np.float64)
    amt_np = amt_w.to_numpy(dtype=np.float64)
    vw_np = vwap_w.to_numpy(dtype=np.float64)
    n_days = len(dates)

    # Sort obs within each episode and find first day d >= 1 with d < duration_days where pullback >= 1 * sigma_t0
    o = obs.sort_values(["episode_id", "day_since_start"]).copy()
    o["abn_peak"] = o.groupby("episode_id", sort=False)["abn_frozen"].cummax()
    o["abn_pullback"] = o["abn_peak"] - o["abn_frozen"]
    o["idio_peak"] = o.groupby("episode_id", sort=False)["idio_resid_t"].cummax()
    o["idio_pullback"] = o["idio_peak"] - o["idio_resid_t"]

    o["trig_abn"] = (o["day_since_start"] >= 1) & (o["day_since_start"] < o["duration_days"]) & (o["abn_pullback"] >= o["sigma_t0"])
    o["trig_idio"] = (o["day_since_start"] >= 1) & (o["day_since_start"] < o["duration_days"]) & (o["idio_pullback"] >= o["sigma_t0"])

    # Episode-level base (all episodes with duration_days >= 1, entered at t0 + 1)
    ep_base = o[o["day_since_start"] == 0][
        ["episode_id", "bond_code", "segment", "t0_date", "end_date", "duration_days", "sigma_t0", "t0_premium_pct", "t0_parity", "start_tier_prereg"]
    ].copy()

    # First trigger per episode for abn_frozen and idio_resid
    first_abn = (
        o[o["trig_abn"]]
        .groupby("episode_id", sort=False)
        .first()
        .reset_index()[["episode_id", "trading_date", "day_since_start", "abn_pullback", "call_count_window", "call_triggered_mech"]]
        .rename(
            columns={
                "trading_date": "trig_date_abn",
                "day_since_start": "trig_day_abn",
                "abn_pullback": "trig_pullback_abn",
                "call_count_window": "trig_call_count",
                "call_triggered_mech": "trig_call_mech",
            }
        )
    )
    first_idio = (
        o[o["trig_idio"]]
        .groupby("episode_id", sort=False)
        .first()
        .reset_index()[["episode_id", "trading_date", "day_since_start", "call_count_window", "call_triggered_mech"]]
        .rename(
            columns={
                "trading_date": "trig_date_idio",
                "day_since_start": "trig_day_idio",
                "call_count_window": "trig_call_count_idio",
                "call_triggered_mech": "trig_call_mech_idio",
            }
        )
    )

    ep = ep_base.merge(first_abn, on="episode_id", how="left").merge(first_idio, on="episode_id", how="left")
    ep["triggered_abn"] = ep["trig_date_abn"].notna()
    ep["triggered_idio"] = ep["trig_date_idio"].notna()

    # Compute exact causal entry (t0+1 open/vwap), hold-to-end exit (end_date+1 open/vwap),
    # and early exit (trig_date+1 open/vwap) for every episode
    def _lookup_px(date_s: pd.Series, bond_s: pd.Series, offset: int, use_vwap: bool) -> tuple[np.ndarray, np.ndarray]:
        px = np.full(len(date_s), np.nan)
        amt = np.full(len(date_s), np.nan)
        for k, (dt, bc) in enumerate(zip(date_s, bond_s)):
            if pd.isna(dt):
                continue
            i0 = date_to_i.get(dt)
            j = code_to_j.get(bc)
            if i0 is None or j is None:
                continue
            i_exec = i0 + offset
            if i_exec >= n_days:
                continue
            amt[k] = amt_np[i0, j]  # strictly signal-day amount for half-spread!
            if use_vwap:
                v = vw_np[i_exec, j]
                px[k] = v if (np.isfinite(v) and v > 0) else np.nan
            else:
                p = op_np[i_exec, j]
                if not (np.isfinite(p) and p > 0):
                    p = cl_np[i_exec, j]
                px[k] = p if (np.isfinite(p) and p > 0) else np.nan
        return px, amt

    in_op, amt_in = _lookup_px(ep["t0_date"], ep["bond_code"], 1, False)
    end_op, amt_end = _lookup_px(ep["end_date"], ep["bond_code"], 1, False)
    ex_abn_op, amt_abn = _lookup_px(ep["trig_date_abn"], ep["bond_code"], 1, False)
    ex_id_op, amt_id = _lookup_px(ep["trig_date_idio"], ep["bond_code"], 1, False)

    in_vw, _ = _lookup_px(ep["t0_date"], ep["bond_code"], 1, True)
    end_vw, _ = _lookup_px(ep["end_date"], ep["bond_code"], 1, True)
    ex_abn_vw, _ = _lookup_px(ep["trig_date_abn"], ep["bond_code"], 1, True)

    ep["entry_open"] = in_op
    ep["end_exit_open"] = end_op
    ep["early_exit_abn_open"] = ex_abn_op
    ep["early_exit_idio_open"] = ex_id_op

    for spread_mult, sfx in [(1.0, "1x"), (2.0, "2x")]:
        c_hold = round_trip_cost_bps(amt_in, amt_end, commission_bps=INTRADAY_COMMISSION_BPS, spread_mult=spread_mult)
        c_abn = round_trip_cost_bps(amt_in, amt_abn, commission_bps=INTRADAY_COMMISSION_BPS, spread_mult=spread_mult)
        c_id = round_trip_cost_bps(amt_in, amt_id, commission_bps=INTRADAY_COMMISSION_BPS, spread_mult=spread_mult)

        ep[f"hold_open_net{sfx}_bp"] = (end_op / in_op - 1.0) * 1e4 - c_hold
        ep[f"early_abn_open_net{sfx}_bp"] = (ex_abn_op / in_op - 1.0) * 1e4 - c_abn
        ep[f"diff_abn_open_net{sfx}_bp"] = ep[f"early_abn_open_net{sfx}_bp"] - ep[f"hold_open_net{sfx}_bp"]

        ep[f"early_idio_open_net{sfx}_bp"] = (ex_id_op / in_op - 1.0) * 1e4 - c_id
        ep[f"diff_idio_open_net{sfx}_bp"] = ep[f"early_idio_open_net{sfx}_bp"] - ep[f"hold_open_net{sfx}_bp"]

        ep[f"hold_vwap_net{sfx}_bp"] = (end_vw / in_vw - 1.0) * 1e4 - c_hold
        ep[f"early_abn_vwap_net{sfx}_bp"] = (ex_abn_vw / in_vw - 1.0) * 1e4 - c_abn
        ep[f"diff_abn_vwap_net{sfx}_bp"] = ep[f"early_abn_vwap_net{sfx}_bp"] - ep[f"hold_vwap_net{sfx}_bp"]

    ep["diff_abn_open_gross_bp"] = (ex_abn_op / in_op - end_op / in_op) * 1e4

    # Summarize paired differences (overall triggered, stratified by call counter <10 vs >=10, and controlled regression)
    summary_rows = []
    ctrl_rows = []

    specs = [
        ("daily_open", "abn_frozen", "1x_spread", "diff_abn_open_net1x_bp", "early_abn_open_net1x_bp", "hold_open_net1x_bp",
         "trig_date_abn", "trig_call_count", "trig_call_mech", ["ALL", "S1", "S2", "S3"]),
        ("daily_open", "abn_frozen", "2x_stress", "diff_abn_open_net2x_bp", "early_abn_open_net2x_bp", "hold_open_net2x_bp",
         "trig_date_abn", "trig_call_count", "trig_call_mech", ["ALL", "S1", "S2", "S3"]),
        ("daily_open", "abn_frozen", "gross", "diff_abn_open_gross_bp", "early_abn_open_net1x_bp", "hold_open_net1x_bp",
         "trig_date_abn", "trig_call_count", "trig_call_mech", ["ALL"]),
        ("daily_open", "idio_resid", "1x_spread", "diff_idio_open_net1x_bp", "early_idio_open_net1x_bp", "hold_open_net1x_bp",
         "trig_date_idio", "trig_call_count_idio", "trig_call_mech_idio", ["ALL", "S1", "S2", "S3"]),
        ("qmt_vwap0935", "abn_frozen", "1x_spread", "diff_abn_vwap_net1x_bp", "early_abn_vwap_net1x_bp", "hold_vwap_net1x_bp",
         "trig_date_abn", "trig_call_count", "trig_call_mech", ["QMT_202512_202609"]),
        ("qmt_vwap0935", "abn_frozen", "2x_stress", "diff_abn_vwap_net2x_bp", "early_abn_vwap_net2x_bp", "hold_vwap_net2x_bp",
         "trig_date_abn", "trig_call_count", "trig_call_mech", ["QMT_202512_202609"]),
    ]

    for mode, sig_kind, cost_case, dcol, ecol, hcol, tdate_col, ccnt_col, cmech_col, segs in specs:
        for seg in segs:
            if seg == "ALL":
                sub_all = ep
            elif seg in ("S1", "S2", "S3"):
                sub_all = ep[ep["segment"] == seg]
            else:
                sub_all = ep[(ep["t0_date"] >= pd.Timestamp(MINUTE_START)) & (ep["t0_date"] <= pd.Timestamp(MINUTE_END))]

            trig = sub_all[sub_all[dcol].notna() & sub_all[tdate_col].notna()].copy()
            if len(trig) < 20:
                continue
            trig_rate = float(len(trig) / max(1, len(sub_all)))

            for stratum_name, mask_s in [
                ("all_triggered", pd.Series(True, index=trig.index)),
                ("call_lt_10 (safe)", trig[ccnt_col].fillna(0) < 10),
                ("call_ge_10 (warning)", trig[ccnt_col].fillna(0) >= 10),
            ]:
                g = trig[mask_s]
                if len(g) < 10:
                    continue
                st = day_clustered_mean_stats(g[dcol].to_numpy(), g[tdate_col].to_numpy(), hac_lags=5)
                # Also get two-way clustered t via intercept-only OLS
                reg0 = ols_clustered_inference(
                    g[dcol].to_numpy(), np.ones((len(g), 1)), ["intercept"],
                    g[tdate_col].to_numpy(), g["bond_code"].to_numpy(), hac_lags=5, day_fe=False,
                ).iloc[0]
                summary_rows.append(
                    dict(
                        entry_mode=mode,
                        signal_kind=sig_kind,
                        cost_case=cost_case,
                        segment=seg,
                        stratum=stratum_name,
                        n_episodes_seg=int(len(sub_all)),
                        trigger_rate=trig_rate,
                        n_triggered=int(st["n"]),
                        days=int(st["days"]),
                        mean_early_bp=float(g[ecol].mean()),
                        mean_hold_bp=float(g[hcol].mean()),
                        diff_bp=float(st["mean"]),
                        median_diff_bp=float(st["median"]),
                        win_rate=float(st["win_rate"]),
                        se_day=float(reg0["se_day"]),
                        t_day=float(reg0["t_day"]),
                        p_day=float(reg0["p_day"]),
                        se_dk=float(reg0["se_dk"]),
                        t_dk=float(reg0["t_dk"]),
                        p_dk=float(reg0["p_dk"]),
                        t_twoway=float(reg0["t_twoway"]),
                    )
                )

            # Controlled OLS: diff_bp ~ 1 + call_ge_10 + call_frac + call_mech_trig
            if cost_case == "1x_spread" and sig_kind == "abn_frozen":
                cc = trig[ccnt_col].fillna(0.0).to_numpy(dtype=np.float64)
                cm = trig[cmech_col].fillna(False).astype(np.float64).to_numpy()
                X_c = np.column_stack([np.ones(len(trig)), (cc >= 10).astype(np.float64), cc / 30.0, cm])
                rc = ols_clustered_inference(
                    trig[dcol].to_numpy(), X_c, ["intercept_call0", "call_ge10", "call_frac", "call_trig_mech"],
                    trig[tdate_col].to_numpy(), trig["bond_code"].to_numpy(), hac_lags=5, day_fe=False,
                )
                rc["entry_mode"] = mode
                rc["segment"] = seg
                ctrl_rows.append(rc)

    return ep, pd.DataFrame(summary_rows), (pd.concat(ctrl_rows, ignore_index=True) if ctrl_rows else pd.DataFrame())


def _simulate_event_interval_portfolio(
    fitted: pd.DataFrame,
    dates: pd.DatetimeIndex,
    trades_df: pd.DataFrame,
    *,
    entry_col: str,
    exit_col: str,
    commission_bps: float = INTRADAY_COMMISSION_BPS,
    spread_mult: float = 1.0,
    max_single_weight: float = 0.05,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Daily mark-to-market NAV simulator for concurrent episode/event trades (entry open -> exit open).

    - On each day `i`, active positions are those with `entry_i <= i < exit_i` (after open execution).
    - Target weight per active bond = `min(max_single_weight, 1.0 / n_active_bonds)` (idle capacity in cash).
    - Exact open-to-close on entry day, close-to-close on intermediate days, close-to-open on exit day,
      deducting measured half-spread + commission on entry and exit turnover!
    """
    codes = np.array(sorted(fitted["bond_code"].unique()))
    code_to_j = {c: j for j, c in enumerate(codes)}
    date_to_i = {d: i for i, d in enumerate(dates)}
    n_days = len(dates)
    n_bonds = len(codes)

    op = fitted.pivot(index="trading_date", columns="bond_code", values="bond_open").reindex(index=dates, columns=codes).to_numpy(dtype=np.float64)
    cl = fitted.pivot(index="trading_date", columns="bond_code", values="bond_close").reindex(index=dates, columns=codes).to_numpy(dtype=np.float64)
    amt = fitted.pivot(index="trading_date", columns="bond_code", values="amount_bound").reindex(index=dates, columns=codes).to_numpy(dtype=np.float64)
    mark = pd.DataFrame(cl).ffill().to_numpy(dtype=np.float64)

    # Build day-by-day active target mask from strictly causal trade intervals
    active_mask = np.zeros((n_days, n_bonds), dtype=bool)
    for _, row in trades_df.iterrows():
        dt_in = row[entry_col]
        dt_out = row[exit_col]
        bc = row["bond_code"]
        if pd.isna(dt_in) or pd.isna(dt_out):
            continue
        i_in = date_to_i.get(pd.Timestamp(dt_in))
        i_out = date_to_i.get(pd.Timestamp(dt_out))
        j = code_to_j.get(bc)
        if i_in is None or i_out is None or j is None or i_out <= i_in:
            continue
        active_mask[i_in:i_out, j] = True

    w = np.zeros(n_bonds, dtype=np.float64)
    cash_w = 1.0
    nav = 1.0
    rows = []
    total_turnover = 0.0
    total_cost = 0.0

    for i in range(n_days):
        prev_mark = mark[i - 1] if i > 0 else np.full(n_bonds, np.nan)
        cur_open = op[i]
        cur_close = cl[i]
        cur_mark = mark[i]
        sig_amt = amt[i - 1] if i > 0 else amt[i]  # T-1 amount known before day i open!

        # Desired weights at day i open
        act = active_mask[i]
        n_act = int(np.sum(act))
        tgt = np.zeros(n_bonds, dtype=np.float64)
        if n_act > 0:
            tgt[act] = min(max_single_weight, 1.0 / n_act)

        held = w > 0.0
        # Overnight mark to open (or cur_mark if open missing)
        px_exec = np.where(np.isfinite(cur_open) & (cur_open > 0), cur_open, cur_mark)
        ret_on = np.where(held & np.isfinite(prev_mark) & (prev_mark > 0) & np.isfinite(px_exec),
                          px_exec / prev_mark - 1.0, 0.0)
        gross_open = cash_w + float(np.sum(w * (1.0 + ret_on)))
        w_pre = (w * (1.0 + ret_on)) / gross_open if gross_open > 0 else np.zeros(n_bonds)

        # Only rebalance bonds whose membership changed (entered or exited) — avoids daily drift-churn!
        changed = (act != (w_pre > 1e-8))
        tradable = np.isfinite(cur_open) & (cur_open > 0)
        w_new = w_pre.copy()
        # Process exits first
        exiting = (~act) & (w_pre > 1e-8) & tradable
        w_new[exiting] = 0.0
        # Process new entries using available cash/slot budget
        entering = act & (w_pre <= 1e-8) & tradable
        if np.any(entering):
            free_cap = max(0.0, 1.0 - float(np.sum(w_new)))
            n_ent = int(np.sum(entering))
            per_w = min(max_single_weight, free_cap / n_ent)
            w_new[entering] = per_w

        delta_w = np.abs(w_new - w_pre)
        hs_bps = measured_half_spread_bps(sig_amt)
        one_way = (commission_bps + spread_mult * hs_bps) / 1e4
        cost_frac = float(np.sum(delta_w * one_way))
        day_to = float(np.sum(delta_w))
        total_turnover += day_to
        total_cost += cost_frac

        cash_post = max(0.0, 1.0 - float(np.sum(w_new)) - cost_frac)
        ret_intra = np.where((w_new > 0) & np.isfinite(cur_close) & (cur_close > 0) & np.isfinite(px_exec) & (px_exec > 0),
                             cur_close / px_exec - 1.0, 0.0)
        intra_factor = cash_post + float(np.sum(w_new * (1.0 + ret_intra)))
        day_ret = gross_open * intra_factor - 1.0
        if intra_factor > 0:
            w = (w_new * (1.0 + ret_intra)) / intra_factor
            cash_w = cash_post / intra_factor
        else:
            w = np.zeros(n_bonds)
            cash_w = 1.0
        nav *= (1.0 + day_ret)
        rows.append(
            dict(
                trading_date=dates[i],
                ret=float(day_ret),
                nav=float(nav),
                invested_weight=float(np.sum(w)),
                n_held=int(np.sum(w > 1e-8)),
                turnover=float(day_to),
                cost_drag=float(cost_frac),
            )
        )

    nav_df = pd.DataFrame(rows)
    years = len(nav_df) / 252.0 if len(nav_df) > 0 else np.nan
    meta = dict(
        active_days=int(len(nav_df)),
        ann_turnover=float(total_turnover / years) if years and years > 0 else np.nan,
        ann_cost_drag=float(total_cost / years) if years and years > 0 else np.nan,
        mean_n_held=float(nav_df["n_held"].mean()),
        mean_invested_w=float(nav_df["invested_weight"].mean()),
    )
    return nav_df, meta


def run_part_t_suite() -> dict[str, Any]:
    """Run T-H1, T-H2, Holm family (m=2), and tradable Part-T strategies."""
    assert_not_sealed(DAILY_END)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    batch = f"{ts}_prem_part_t"

    print(f"[Part T] Loading daily panel & QMT morning VWAP (RSS={current_rss_gb():.2f} GB)...")
    panel = pd.read_parquet(PREM_OUT / "daily_panel.parquet")
    qmt_vwap = pd.read_parquet(PREM_OUT / "step3_qmt_vwap_morning.parquet")
    assert pd.to_datetime(panel["trading_date"]).max() <= pd.Timestamp(DAILY_END)
    assert pd.to_datetime(qmt_vwap["trading_date"]).max() <= pd.Timestamp(MINUTE_END)

    fitted, obs, summ, dates = _build_episode_dataset(panel)
    print(f"[Part T] Episodes built: {len(summ):,} episodes, {len(obs):,} obs (RSS={current_rss_gb():.2f} GB)")

    # 1. T-H1
    print("[Part T] Running T-H1 (day 1-2 abnormal-premium expansion -> day 3 entry 5d return)...")
    d2_df, th1_res = _evaluate_th1(fitted, obs, dates, qmt_vwap)
    d2_df.to_parquet(PREM_OUT / "part_t_h1_events.parquet", index=False)
    th1_res.to_parquet(PREM_OUT / "part_t_h1_results.parquet", index=False)

    # 2. T-H2
    print("[Part T] Running T-H2 (1-sigma abnormal-premium pullback exit vs hold to causal end)...")
    ep_df, th2_res, th2_ctrl = _evaluate_th2(fitted, obs, dates, qmt_vwap)
    ep_df.to_parquet(PREM_OUT / "part_t_h2_episodes.parquet", index=False)
    th2_res.to_parquet(PREM_OUT / "part_t_h2_results.parquet", index=False)
    th2_ctrl.to_parquet(PREM_OUT / "part_t_h2_call_controls.parquet", index=False)

    # 3. Holm family m = 2 (T-H1, T-H2) on both Full Sample (daily_open, ALL) and QMT 09:35 VWAP
    holm_rows = []
    for mode, seg in [("daily_open", "ALL"), ("qmt_vwap0935", "QMT_202512_202609")]:
        r1 = th1_res[(th1_res["entry_mode"] == mode) & (th1_res["signal_kind"] == "abn_frozen") & (th1_res["cost_case"] == "1x_spread") & (th1_res["segment"] == seg)]
        r2 = th2_res[(th2_res["entry_mode"] == mode) & (th2_res["signal_kind"] == "abn_frozen") & (th2_res["cost_case"] == "1x_spread") & (th2_res["segment"] == seg) & (th2_res["stratum"] == "all_triggered")]
        if len(r1) == 1 and len(r2) == 1:
            p_dk = [float(r1["p_dk"].iloc[0]), float(r2["p_dk"].iloc[0])]
            p_day = [float(r1["p_day"].iloc[0]), float(r2["p_day"].iloc[0])]
            adj_dk = holm_bonferroni(p_dk)
            adj_day = holm_bonferroni(p_day)
            holm_rows.append(dict(
                sample=f"{mode}_{seg}", hypothesis="T-H1", effect_bp=float(r1["diff_bp"].iloc[0]),
                t_dk=float(r1["t_dk"].iloc[0]), p_dk=p_dk[0], p_holm_dk=float(adj_dk[0]),
                t_day=float(r1["t_day"].iloc[0]), p_day=p_day[0], p_holm_day=float(adj_day[0]),
                n=int(r1["n_total"].iloc[0]), days=int(r1["days"].iloc[0]),
            ))
            holm_rows.append(dict(
                sample=f"{mode}_{seg}", hypothesis="T-H2", effect_bp=float(r2["diff_bp"].iloc[0]),
                t_dk=float(r2["t_dk"].iloc[0]), p_dk=p_dk[1], p_holm_dk=float(adj_dk[1]),
                t_day=float(r2["t_day"].iloc[0]), p_day=p_day[1], p_holm_day=float(adj_day[1]),
                n=int(r2["n_triggered"].iloc[0]), days=int(r2["days"].iloc[0]),
            ))
    holm_df = pd.DataFrame(holm_rows)
    holm_df.to_parquet(PREM_OUT / "part_t_holm.parquet", index=False)

    log_step3_attempt(
        f"{batch}_tests", batch, "cb_prem_part_t_tests",
        {"hypothesis": "T-H1_T-H2", "holm_m": 2, "sigma_def": "bond_trailing_20d_idio_sd"},
        "completed", attempt_category="hypothesis_test", is_strategy=False,
        metrics=holm_df.to_dict(orient="records"),
        artifact=str(PREM_OUT / "part_t_holm.parquet"),
    )

    # 4. Tradable daily-NAV Part-T strategies (counted in N=83 DSR tally)
    print(f"[Part T] Simulating daily-NAV Part-T strategies (RSS={current_rss_gb():.2f} GB)...")
    next_map = dict(zip(dates[:-1], dates[1:]))

    # Strategy 1: T-H1 top-tercile entry (day 3 open -> day 8 open)
    t1_trades = d2_df[d2_df["top_tercile_abn"].eq(True) & d2_df["entry_date"].notna() & d2_df["exit_date"].notna()][
        ["bond_code", "entry_date", "exit_date"]
    ].copy()

    # Strategy 2: T-H2 early exit overlay (day 1 open -> min(trig+1, end+1) open)
    ep_trad = ep_df.copy()
    ep_trad["entry_date"] = ep_trad["t0_date"].map(next_map)
    ep_trad["hold_exit_date"] = ep_trad["end_date"].map(next_map)
    ep_trad["early_exit_date"] = ep_trad["trig_date_abn"].map(next_map).fillna(ep_trad["hold_exit_date"])
    t2_early_trades = ep_trad[ep_trad["entry_date"].notna() & ep_trad["early_exit_date"].notna()][
        ["bond_code", "entry_date", "early_exit_date"]
    ].rename(columns={"early_exit_date": "exit_date"})
    t2_hold_trades = ep_trad[ep_trad["entry_date"].notna() & ep_trad["hold_exit_date"].notna()][
        ["bond_code", "entry_date", "hold_exit_date"]
    ].rename(columns={"hold_exit_date": "exit_date"})

    strat_defs = [
        ("part_t_h1_top33_5d", t1_trades, True),
        ("part_t_h2_early_exit", t2_early_trades, True),
        ("part_t_base_hold_end", t2_hold_trades, False),
    ]

    port_rows = []
    nav_store: dict[str, pd.DataFrame] = {}
    for name, tr_df, is_strat in strat_defs:
        for spread_mult, cost_lbl in [(1.0, "1x_spread"), (2.0, "2x_stress")]:
            run_name = name if spread_mult == 1.0 else f"{name}_spread2x"
            count_in_dsr = is_strat and (spread_mult == 1.0)
            spec = {
                "name": run_name,
                "family": "Part_T",
                "commission_bps": INTRADAY_COMMISSION_BPS,
                "spread_mult": spread_mult,
                "max_single_weight": 0.05,
                "min_bond_price": 100.0,
            }
            if count_in_dsr:
                log_step3_attempt(
                    f"{batch}_{run_name}", batch, "cb_prem_part_t_strategy", spec, "started",
                    attempt_category="strategy_selection", is_strategy=True,
                )
            nav_df, meta = _simulate_event_interval_portfolio(
                fitted, dates, tr_df, entry_col="entry_date", exit_col="exit_date",
                commission_bps=INTRADAY_COMMISSION_BPS, spread_mult=spread_mult, max_single_weight=0.05,
            )
            seg_m = compute_segment_metrics(nav_df)
            nav_path = PREM_OUT / f"nav_{run_name}.parquet"
            nav_df.to_parquet(nav_path, index=False)
            nav_store[run_name] = nav_df
            if count_in_dsr:
                log_step3_attempt(
                    f"{batch}_{run_name}", batch, "cb_prem_part_t_strategy", spec, "completed",
                    attempt_category="strategy_selection", is_strategy=True,
                    metrics={**seg_m["ALL"], **meta}, artifact=str(nav_path),
                )
            elif is_strat:
                log_step3_attempt(
                    f"{batch}_{run_name}", batch, "cb_prem_part_t_stress", spec, "completed",
                    attempt_category="nuisance_sensitivity", is_strategy=False,
                    metrics={**seg_m["ALL"], **meta}, artifact=str(nav_path),
                )
            for seg in ["ALL", "S1", "S2", "S3"]:
                port_rows.append(
                    dict(strategy=name, cost_case=cost_lbl, is_new_strategy=is_strat, segment=seg, **seg_m[seg], **meta)
                )

    port_df = pd.DataFrame(port_rows)
    port_df.to_parquet(PREM_OUT / "part_t_portfolios.parquet", index=False)

    # Paired daily NAV difference: part_t_h2_early_exit - part_t_base_hold_end
    m_df = nav_store["part_t_h2_early_exit"][["trading_date", "ret"]].merge(
        nav_store["part_t_base_hold_end"][["trading_date", "ret"]], on="trading_date", suffixes=("_e", "_h")
    )
    m_df["diff"] = m_df["ret_e"] - m_df["ret_h"]
    paired_t2 = []
    for seg, (s0, s1) in SEGMENT_PERIODS.items():
        sub = m_df[(m_df["trading_date"] >= pd.Timestamp(s0)) & (m_df["trading_date"] <= pd.Timestamp(s1))]
        mu, se, tv = newey_west_mean_t(sub["diff"].to_numpy(), max_lag=5)
        paired_t2.append(dict(segment=seg, days=int(len(sub)), mean_diff_bp=float(mu * 1e4), ann_diff_pct=float(mu * 252 * 100), t_hac5=float(tv)))
    paired_t2_df = pd.DataFrame(paired_t2)
    paired_t2_df.to_parquet(PREM_OUT / "part_t_h2_nav_paired.parquet", index=False)

    print("\n=== PART T HOLM FAMILY (m = 2) ===")
    print(holm_df.to_string(index=False))
    print("\n=== T-H1 RESULTS (abn_frozen, 1x spread) ===")
    print(th1_res[(th1_res["signal_kind"] == "abn_frozen") & (th1_res["cost_case"] == "1x_spread")][
        ["entry_mode", "segment", "n_top", "mean_top_bp", "n_other", "mean_other_bp", "diff_bp", "t_day", "t_dk", "p_dk", "ctrl_diff_bp", "ctrl_t_dk"]
    ].to_string(index=False))
    print("\n=== T-H2 RESULTS (abn_frozen, 1x spread, by call stratum) ===")
    print(th2_res[(th2_res["signal_kind"] == "abn_frozen") & (th2_res["cost_case"] == "1x_spread") & (th2_res["segment"].isin(["ALL", "QMT_202512_202609"]))][
        ["entry_mode", "segment", "stratum", "n_triggered", "mean_early_bp", "mean_hold_bp", "diff_bp", "t_day", "t_dk", "p_dk"]
    ].to_string(index=False))
    print("\n=== PART T PORTFOLIO SUMMARY (1x spread) ===")
    p1 = port_df[port_df["cost_case"] == "1x_spread"].pivot(index="strategy", columns="segment", values="annual_return")
    all_m = port_df[(port_df["cost_case"] == "1x_spread") & (port_df["segment"] == "ALL")].set_index("strategy")[["max_drawdown", "sharpe", "ann_turnover", "mean_invested_w"]]
    print(p1.join(all_m).to_string())
    print(f"[Part T] Complete. RSS = {current_rss_gb():.2f} GB")
    return {"holm": holm_df, "th1": th1_res, "th2": th2_res, "port": port_df}


if __name__ == "__main__":
    run_part_t_suite()
