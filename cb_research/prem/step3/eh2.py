"""Step 3 Part 1 — E-H2 (PREREG v1.0 §3): Factor-A Premium Residual x Stock Trend-Up Interaction.

Exact pre-registered specification:
- Development window: 2020-01-01..2026-09-30, split at 2022-08 (S1/S2) and 2024-01 (S2/S3).
- Residual `eps` from Factor A's existing model (`cb_research.factors.residual_signal`, size='lag1', rating=False).
- Exclude bonds priced < 100 up front (`bond_close >= 100`).
- `trend_up` components reported separately (`MA5_slope > 0`; `amount_5/amount_20 > 1.2`) and jointly.
- Entry at T+1 open (full 2020-01..2026-09) and T+1 09:35 VWAP (QMT 2025-12..2026-09). No close-to-close.
- Horizon: 5 trading days only.
- Controls: moneyness bucket dummies, bond's own 5-day reversal, mechanical call counter.
- Test: interaction coefficient on 5-day relative return; day-clustered & Driscoll-Kraay HAC(5) SE;
  Holm family m = 2 (joint trend_up; MA-only).
- Tradable 5-day rebalanced portfolio strategies with measured half-spread + 2x stress, logged to
  `D:/quant/research_reframe/research_log/attempts.jsonl` (`trial_family="cb_prem_step3"`).
"""
from __future__ import annotations

import gc
from typing import Any

import numpy as np
import pandas as pd

from cb_research.prem.config import DAILY_END, MINUTE_END, MINUTE_START, current_rss_gb
from cb_research.prem.step3.common import (
    DAILY_COMMISSION_BPS,
    STEP3_OUT,
    assert_max_date_not_sealed,
    attach_factor_a_residual,
    compute_portfolio_metrics,
    compute_segment_metrics,
    extract_qmt_vwap_windows,
    holm_bonferroni,
    load_daily_panel_safe,
    log_step3_record,
    measured_half_spread_bps,
    newey_west_mean_t,
    ols_clustered_inference,
)


def compute_eh2_features_and_forward_returns(df: pd.DataFrame) -> pd.DataFrame:
    """Strictly causal T-day E-H2 features/controls + T+1 open -> T+5 close forward returns.

    Separated as a pure function so unit tests can directly verify zero look-ahead.
    """
    p = df.sort_values(["bond_code", "trading_date"]).copy()
    p["trading_date"] = pd.to_datetime(p["trading_date"])
    assert_max_date_not_sealed(p["trading_date"], "eh2 input panel")

    dates = pd.DatetimeIndex(sorted(p["trading_date"].unique()))
    codes = np.array(sorted(p["bond_code"].unique()))

    def wide(col: str) -> pd.DataFrame:
        return p.pivot(index="trading_date", columns="bond_code", values=col).reindex(index=dates, columns=codes)

    op = wide("bond_open")
    cl = wide("bond_close")

    # Strictly causal bond's own 5-session return through T close
    cl_lag5 = cl.shift(5)
    bond_rev5 = (cl / cl_lag5 - 1.0).where(cl.gt(0) & cl_lag5.gt(0))

    # Forward 5-day return: T+1 open -> T+5 close (ffill terminal mark only if bond exits mid-window,
    # never dropping selected bonds for missing terminal close, matching cb_research/factor_statistics.py;
    # missing T+1 open stays NaN and is reported in missing coverage).
    op_t1 = op.shift(-1)
    cl_t5_obs = cl.shift(-5)
    cl_t5_mark = cl.ffill().shift(-5)
    fwd_5d = (cl_t5_mark / op_t1 - 1.0).where(op_t1.gt(0) & cl_t5_mark.gt(0))
    fwd_5d.iloc[-5:] = np.nan

    mi = pd.MultiIndex.from_frame(p[["trading_date", "bond_code"]])
    p["bond_rev5"] = bond_rev5.stack(future_stack=True).reindex(mi).to_numpy(dtype=np.float64)
    p["fwd_ret_5d_open"] = fwd_5d.stack(future_stack=True).reindex(mi).to_numpy(dtype=np.float64)
    p["t1_open_avail"] = op_t1.gt(0).stack(future_stack=True).reindex(mi).fillna(False).to_numpy(dtype=bool)
    p["t5_close_obs"] = cl_t5_obs.gt(0).stack(future_stack=True).reindex(mi).fillna(False).to_numpy(dtype=bool)

    # Strictly T-day known trend indicators (missing stays NaN, never treated as False)
    p["trend_ma"] = (p["stock_ma5_slope"] > 0.0).where(p["stock_ma5_slope"].notna())
    p["trend_vol"] = (p["stock_amount_ratio"] > 1.2).where(p["stock_amount_ratio"].notna())
    p["trend_joint"] = (p["trend_ma"].eq(True) & p["trend_vol"].eq(True)).where(
        p["stock_ma5_slope"].notna() & p["stock_amount_ratio"].notna()
    )

    # Moneyness bucket dummies (reference: 80-100)
    par = p["pit_conversion_value"]
    p["mon_lt80"] = (par < 80.0).astype(np.float64)
    p["mon_100_120"] = ((par >= 100.0) & (par < 120.0)).astype(np.float64)
    p["mon_120_140"] = ((par >= 120.0) & (par < 140.0)).astype(np.float64)
    p["mon_ge140"] = (par >= 140.0).astype(np.float64)

    # Cheapness = -eps (positive = cheap relative to Factor A fair curve)
    p["cheap_raw"] = -p["factor_a_eps"]
    p["call_frac"] = p["call_count_window"].fillna(0.0) / 30.0
    p["call_trig_ind"] = p["call_triggered_mech"].fillna(False).astype(np.float64)
    p["double_low"] = p["bond_close"] + p["pit_premium_pct"]
    return p


def attach_qmt_vwap0935_5d_returns(p: pd.DataFrame, qmt_vwap: pd.DataFrame) -> pd.DataFrame:
    """Attach T+1 09:35 VWAP -> T+5 close 5-day return for the 2025-12..2026-09 QMT window."""
    sub = p[p["trading_date"].between(pd.Timestamp(MINUTE_START), pd.Timestamp(MINUTE_END))].copy()
    dates = pd.DatetimeIndex(sorted(sub["trading_date"].unique()))
    codes = np.array(sorted(sub["bond_code"].unique()))

    vw = qmt_vwap.pivot(index="trading_date", columns="bond_code", values="vwap_0935").reindex(index=dates, columns=codes)
    cl = sub.pivot(index="trading_date", columns="bond_code", values="bond_close").reindex(index=dates, columns=codes)

    vw_t1 = vw.shift(-1)
    cl_t5_mark = cl.ffill().shift(-5)
    fwd_vwap = (cl_t5_mark / vw_t1 - 1.0).where(vw_t1.gt(0) & cl_t5_mark.gt(0))
    fwd_vwap.iloc[-5:] = np.nan

    mi = pd.MultiIndex.from_frame(sub[["trading_date", "bond_code"]])
    sub["t1_vwap0935_avail"] = vw_t1.gt(0).stack(future_stack=True).reindex(mi).fillna(False).to_numpy(dtype=bool)
    sub["fwd_ret_5d_vwap0935"] = fwd_vwap.stack(future_stack=True).reindex(mi).to_numpy(dtype=np.float64)
    return sub


def run_eh2_regression_suite(df: pd.DataFrame, ret_col: str, entry_mode: str) -> pd.DataFrame:
    """Run exact pre-registered E-H2 interaction regressions (Holm m=2: joint, MA-only; plus vol-only)."""
    mask = (
        df["eligible_clean"].fillna(False).astype(bool)
        & df["bond_ge_100"].fillna(False).astype(bool)
        & df["cheap_raw"].notna()
        & df[ret_col].notna()
        & df["bond_rev5"].notna()
        & df["trend_ma"].notna()
        & df["trend_vol"].notna()
        & df["pit_conversion_value"].gt(0)
    )
    sub = df.loc[mask].copy()
    # Cross-sectional 5-day relative return (in bps)
    sub["y_rel_bp"] = (sub[ret_col] - sub.groupby("trading_date")[ret_col].transform("mean")) * 1e4

    controls = ["mon_lt80", "mon_100_120", "mon_120_140", "mon_ge140", "bond_rev5", "call_frac", "call_trig_ind"]
    segments = ["ALL", "S1", "S2", "S3"] if entry_mode == "T+1_open" else ["QMT_202512_202609"]

    all_rows = []
    for seg in segments:
        g = sub if seg in ("ALL", "QMT_202512_202609") else sub[sub["segment"] == seg]
        if len(g) < 200:
            continue

        y = g["y_rel_bp"].to_numpy(dtype=np.float64)
        days = g["trading_date"].to_numpy()
        bonds = g["bond_code"].to_numpy()
        cheap = g["cheap_raw"].to_numpy(dtype=np.float64)
        cheap_sd = float(np.std(cheap, ddof=1))
        t_ma = g["trend_ma"].astype(np.float64).to_numpy()
        t_vol = g["trend_vol"].astype(np.float64).to_numpy()
        t_jnt = g["trend_joint"].astype(np.float64).to_numpy()
        C = g[controls].to_numpy(dtype=np.float64)

        specs = [
            ("joint", ["cheap", "trend_joint", "cheap_x_trend_joint"] + controls,
             np.column_stack([cheap, t_jnt, cheap * t_jnt, C]), "cheap_x_trend_joint", True),
            ("ma_only", ["cheap", "trend_ma", "cheap_x_trend_ma"] + controls,
             np.column_stack([cheap, t_ma, cheap * t_ma, C]), "cheap_x_trend_ma", True),
            ("vol_only", ["cheap", "trend_vol", "cheap_x_trend_vol"] + controls,
             np.column_stack([cheap, t_vol, cheap * t_vol, C]), "cheap_x_trend_vol", False),
            ("decomp_both", ["cheap", "trend_ma", "trend_vol", "cheap_x_ma", "cheap_x_vol"] + controls,
             np.column_stack([cheap, t_ma, t_vol, cheap * t_ma, cheap * t_vol, C]), "cheap_x_ma", False),
        ]

        seg_rows = []
        for mname, cnames, X, key_term, in_holm in specs:
            tbl = ols_clustered_inference(y, X, cnames, days, bonds, hac_lags=5, day_fe=True)
            for _, r in tbl.iterrows():
                if r["term"] in (
                    "cheap", "trend_joint", "trend_ma", "trend_vol",
                    "cheap_x_trend_joint", "cheap_x_trend_ma", "cheap_x_trend_vol",
                    "cheap_x_ma", "cheap_x_vol",
                ):
                    is_int = r["term"].startswith("cheap_x_")
                    seg_rows.append(
                        dict(
                            entry_mode=entry_mode,
                            segment=seg,
                            model=mname,
                            term=r["term"],
                            is_key_term=(r["term"] == key_term),
                            in_holm_m2=(in_holm and r["term"] == key_term),
                            coef_bp_per_unit=float(r["coef"]),
                            effect_bp_per_1sd=float(r["coef"] * cheap_sd) if is_int or r["term"] == "cheap" else float(r["coef"]),
                            cheap_sd=cheap_sd,
                            se_day=float(r["se_day"]),
                            t_day=float(r["t_day"]),
                            p_day=float(r["p_day"]),
                            se_hac=float(r["se_dk"]),
                            t_hac=float(r["t_dk"]),
                            p_hac=float(r["p_dk"]),
                            se_twoway=float(r["se_twoway"]),
                            t_twoway=float(r["t_twoway"]),
                            p_twoway=float(r["p_twoway"]),
                            n=int(r["n"]),
                            days=int(r["days"]),
                            holm_p_hac=np.nan,
                            holm_p_day=np.nan,
                        )
                    )
        seg_df = pd.DataFrame(seg_rows)
        hm = seg_df["in_holm_m2"].to_numpy(dtype=bool)
        if hm.sum() == 2:
            seg_df.loc[hm, "holm_p_hac"] = holm_bonferroni(seg_df.loc[hm, "p_hac"].to_numpy())
            seg_df.loc[hm, "holm_p_day"] = holm_bonferroni(seg_df.loc[hm, "p_day"].to_numpy())
        all_rows.append(seg_df)

    return pd.concat(all_rows, ignore_index=True) if all_rows else pd.DataFrame()


def simulate_5d_portfolio(
    p: pd.DataFrame,
    strategy_name: str,
    selector: str,
    *,
    max_n: int = 50,
    max_single_weight: float = 0.05,
    commission_bps: float = DAILY_COMMISSION_BPS,
    spread_mult: float = 1.0,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Strictly causal 5-trading-day rebalanced portfolio (signal at T close -> execute at T+1 open).

    - Excludes bonds priced < 100 up front (`bond_ge_100`).
    - Daily mark-to-market using `bond_close` (forward-filled if temporarily unquoted).
    - Execution on rebalance day `i+1` at `bond_open[i+1]`, with measured half-spread by T-day
      `amount_bound` bin (`spread_mult=1.0` or `2.0`) + `commission_bps` per side.
    - Uninvested weight stays in 0% cash (no forced leverage when fewer than `1/max_single_weight` bonds qualify).
    """
    dates = pd.DatetimeIndex(sorted(p["trading_date"].unique()))
    codes = np.array(sorted(p["bond_code"].unique()))
    nd, nc = len(dates), len(codes)

    def wide_f(col: str) -> np.ndarray:
        return p.pivot(index="trading_date", columns="bond_code", values=col).reindex(index=dates, columns=codes).to_numpy(dtype=np.float64)

    def wide_b(col: str) -> np.ndarray:
        return p.pivot(index="trading_date", columns="bond_code", values=col).reindex(index=dates, columns=codes).fillna(False).to_numpy(dtype=bool)

    op = wide_f("bond_open")
    cl = wide_f("bond_close")
    mark = pd.DataFrame(cl).ffill().to_numpy(dtype=np.float64)
    amt = wide_f("amount_bound")
    cheap = wide_f("cheap_raw")
    dl = wide_f("double_low")
    elig = wide_b("eligible_clean") & wide_b("bond_ge_100")
    t_joint = wide_b("trend_joint")
    t_ma = wide_b("trend_ma")

    # Lifecycle exit map matching cb_research/engine/core.py (exit_policy='last_close')
    eff_exit_s = p.groupby("bond_code")["effective_exit"].first().reindex(codes)
    exits_by_day: dict[int, list[int]] = {}
    for j_c, ex_dt in enumerate(eff_exit_s):
        if pd.isna(ex_dt) or ex_dt < dates[0] or ex_dt > dates[-1]:
            continue
        i_ex = int(dates.searchsorted(pd.Timestamp(ex_dt), side="left"))
        if i_ex < nd:
            exits_by_day.setdefault(i_ex, []).append(j_c)

    # First valid Factor-A date
    valid_days = np.flatnonzero(np.any(elig & np.isfinite(cheap), axis=1))
    start_i = int(valid_days[0])
    rebal_signal_days = set(range(start_i, nd - 1, 5))

    shares = np.zeros(nc, dtype=np.float64)
    closed = np.zeros(nc, dtype=bool)
    cash = 1.0
    nav_prev = 1.0
    pending_weights: np.ndarray | None = None
    pending_hs: np.ndarray | None = None

    daily_rows = []
    tot_turnover = 0.0
    tot_cost = 0.0
    n_held_list = []
    inv_w_list = []

    for i in range(start_i, nd):
        dt = dates[i]
        turn_i = 0.0
        cost_i = 0.0

        # Execute pending rebalance at today's open (strictly T+1 open)
        if pending_weights is not None:
            px_exec = op[i]
            can_trade = (~closed) & np.isfinite(px_exec) & (px_exec > 0)
            # Mark-to-open NAV for target sizing (frozen positions keep prior shares)
            open_mark = np.where(can_trade, px_exec, mark[i - 1] if i > 0 else np.nan)
            open_mark = np.where(np.isfinite(open_mark), open_mark, 0.0)
            nav_open = cash + float(np.dot(shares, open_mark))

            frozen = (shares > 0) & (~can_trade)
            frozen_val = float(np.dot(shares[frozen], open_mark[frozen]))
            tradable_nav = max(nav_open - frozen_val, 0.0)

            target_w = np.where(can_trade, pending_weights, 0.0)
            w_sum = float(target_w.sum())
            if w_sum > 1.0:
                target_w = target_w / w_sum

            target_shares = shares.copy()
            target_shares[can_trade] = (tradable_nav * target_w[can_trade]) / px_exec[can_trade]

            delta_sh = target_shares - shares
            hs_arr = pending_hs
            rate = (commission_bps + spread_mult * hs_arr) / 1e4

            # Sells first, then buys
            sells = can_trade & (delta_sh < -1e-12)
            if np.any(sells):
                gross_s = (-delta_sh[sells]) * px_exec[sells]
                c_s = gross_s * rate[sells]
                cash += float(np.sum(gross_s - c_s))
                shares[sells] = target_shares[sells]
                turn_i += float(np.sum(gross_s))
                cost_i += float(np.sum(c_s))

            buys = can_trade & (delta_sh > 1e-12)
            if np.any(buys):
                gross_b = delta_sh[buys] * px_exec[buys]
                c_b = gross_b * rate[buys]
                need = float(np.sum(gross_b + c_b))
                scale = 1.0 if need <= max(cash, 0.0) else (max(cash, 0.0) / need if need > 0 else 0.0)
                if scale > 0:
                    shares[buys] += delta_sh[buys] * scale
                    cash -= need * scale
                    turn_i += float(np.sum(gross_b)) * scale
                    cost_i += float(np.sum(c_b)) * scale

            pending_weights = None
            pending_hs = None

        # Settle bonds reaching their explicit legal/verified exit endpoint (matching engine/core.py)
        for j_ex in exits_by_day.get(i, []):
            closed[j_ex] = True
            if shares[j_ex] > 1e-12:
                last_px = mark[i, j_ex] if np.isfinite(mark[i, j_ex]) else 0.0
                gross_ex = shares[j_ex] * last_px
                c_ex = gross_ex * (commission_bps / 1e4)
                cash += gross_ex - c_ex
                turn_i += gross_ex
                cost_i += c_ex
                shares[j_ex] = 0.0

        cur_mark = np.where(np.isfinite(mark[i]), mark[i], 0.0)
        nav = cash + float(np.dot(shares, cur_mark))
        ret = nav / nav_prev - 1.0 if i > start_i else 0.0
        n_held = int(np.sum(shares > 1e-12))
        inv_w = float(np.dot(shares, cur_mark) / nav) if nav > 0 else 0.0
        n_held_list.append(n_held)
        inv_w_list.append(inv_w)
        tot_turnover += turn_i / nav_prev if nav_prev > 0 else 0.0
        tot_cost += cost_i / nav_prev if nav_prev > 0 else 0.0

        daily_rows.append(
            dict(
                trading_date=dt,
                nav=nav,
                ret=ret,
                turnover=turn_i / nav_prev if nav_prev > 0 else 0.0,
                cost_drag=cost_i / nav_prev if nav_prev > 0 else 0.0,
                n_held=n_held,
                invested_w=inv_w,
            )
        )

        # Generate signal strictly from T close for T+1 open execution
        if i in rebal_signal_days and i < nd - 1:
            base_ok = (~closed) & elig[i] & np.isfinite(cheap[i])
            if selector == "eh2_joint":
                cand = np.flatnonzero(base_ok & t_joint[i] & (cheap[i] > 0))
                order = np.argsort(-cheap[i, cand], kind="stable")[:max_n]
                chosen = cand[order]
            elif selector == "eh2_ma":
                cand = np.flatnonzero(base_ok & t_ma[i] & (cheap[i] > 0))
                order = np.argsort(-cheap[i, cand], kind="stable")[:max_n]
                chosen = cand[order]
            elif selector == "factor_a":
                cand = np.flatnonzero(base_ok)
                order = np.argsort(-cheap[i, cand], kind="stable")[:max_n]
                chosen = cand[order]
            elif selector == "dl50":
                cand = np.flatnonzero((~closed) & elig[i] & np.isfinite(dl[i]))
                order = np.argsort(dl[i, cand], kind="stable")[:max_n]
                chosen = cand[order]
            elif selector == "equal":
                chosen = np.flatnonzero((~closed) & elig[i])
            else:
                raise ValueError(f"Unknown selector: {selector}")

            w = np.zeros(nc, dtype=np.float64)
            if len(chosen) > 0:
                per_w = min(1.0 / len(chosen), max_single_weight) if selector != "equal" else (1.0 / len(chosen))
                w[chosen] = per_w
            pending_weights = w
            pending_hs = measured_half_spread_bps(amt[i])

        nav_prev = nav

    nav_df = pd.DataFrame(daily_rows)
    # Exclude the initial day (ret=0 before first T+1 execution)
    nav_active = nav_df.iloc[1:].reset_index(drop=True)
    m_all = compute_portfolio_metrics(nav_active["ret"])
    ny = max(len(nav_active) / 252.0, 1e-6)
    m_all.update(
        strategy=strategy_name,
        spread_mult=spread_mult,
        ann_turnover=tot_turnover / ny,
        ann_cost_drag=tot_cost / ny,
        mean_n_held=float(np.mean(n_held_list[1:])) if len(n_held_list) > 1 else 0.0,
        mean_invested_w=float(np.mean(inv_w_list[1:])) if len(inv_w_list) > 1 else 0.0,
    )
    return nav_active, m_all


def run_eh2_all() -> dict[str, Any]:
    """Execute full E-H2 pipeline (regressions, coverage, portfolios, paired tests, logging)."""
    STEP3_OUT.mkdir(parents=True, exist_ok=True)
    panel = load_daily_panel_safe()
    enriched, fa_diag = attach_factor_a_residual(panel, end_date=DAILY_END)
    enriched = compute_eh2_features_and_forward_returns(enriched)
    assert_max_date_not_sealed(enriched["trading_date"], "eh2 enriched panel")

    # Missing coverage audit
    elig_ge100 = enriched["eligible_clean"].fillna(False).astype(bool) & enriched["bond_ge_100"].fillna(False).astype(bool)
    cov_rows = []
    for seg in ["ALL", "S1", "S2", "S3"]:
        g = enriched if seg == "ALL" else enriched[enriched["segment"] == seg]
        eg = g[elig_ge100.loc[g.index]]
        n_eg = len(eg)
        cov_rows.append(
            dict(
                segment=seg,
                total_rows=int(len(g)),
                excluded_lt100=int((g["eligible_clean"].fillna(False) & (~g["bond_ge_100"].fillna(False))).sum()),
                eligible_ge100=int(n_eg),
                factor_a_valid=int(eg["cheap_raw"].notna().sum()),
                factor_a_cov_pct=float(eg["cheap_raw"].notna().mean() * 100.0) if n_eg else np.nan,
                trend_valid=int((eg["trend_ma"].notna() & eg["trend_vol"].notna()).sum()),
                trend_cov_pct=float((eg["trend_ma"].notna() & eg["trend_vol"].notna()).mean() * 100.0) if n_eg else np.nan,
                t1_open_missing=int((~eg["t1_open_avail"]).sum()),
                t1_open_cov_pct=float(eg["t1_open_avail"].mean() * 100.0) if n_eg else np.nan,
                fwd_5d_valid=int(eg["fwd_ret_5d_open"].notna().sum()),
                t5_close_missing_ffilled=int((eg["fwd_ret_5d_open"].notna() & (~eg["t5_close_obs"])).sum()),
            )
        )

    # 1. Full-period T+1 open regressions
    reg_open = run_eh2_regression_suite(enriched, "fwd_ret_5d_open", "T+1_open")

    # 2. QMT 2025-12..2026-09 exact T+1 09:35 VWAP verification
    qmt_vwap = extract_qmt_vwap_windows()
    sub_qmt = attach_qmt_vwap0935_5d_returns(enriched, qmt_vwap)
    eg_qmt = sub_qmt[sub_qmt["eligible_clean"].fillna(False) & sub_qmt["bond_ge_100"].fillna(False)]
    cov_rows.append(
        dict(
            segment="QMT_0935_VWAP",
            total_rows=int(len(sub_qmt)),
            excluded_lt100=int((sub_qmt["eligible_clean"].fillna(False) & (~sub_qmt["bond_ge_100"].fillna(False))).sum()),
            eligible_ge100=int(len(eg_qmt)),
            factor_a_valid=int(eg_qmt["cheap_raw"].notna().sum()),
            factor_a_cov_pct=float(eg_qmt["cheap_raw"].notna().mean() * 100.0) if len(eg_qmt) else np.nan,
            trend_valid=int((eg_qmt["trend_ma"].notna() & eg_qmt["trend_vol"].notna()).sum()),
            trend_cov_pct=float((eg_qmt["trend_ma"].notna() & eg_qmt["trend_vol"].notna()).mean() * 100.0) if len(eg_qmt) else np.nan,
            t1_open_missing=int((~eg_qmt["t1_vwap0935_avail"]).sum()),
            t1_open_cov_pct=float(eg_qmt["t1_vwap0935_avail"].mean() * 100.0) if len(eg_qmt) else np.nan,
            fwd_5d_valid=int(eg_qmt["fwd_ret_5d_vwap0935"].notna().sum()),
            t5_close_missing_ffilled=int((eg_qmt["fwd_ret_5d_vwap0935"].notna() & (~eg_qmt["t5_close_obs"])).sum()),
        )
    )
    reg_vwap = run_eh2_regression_suite(sub_qmt, "fwd_ret_5d_vwap0935", "T+1_0935_VWAP")
    reg_all = pd.concat([reg_open, reg_vwap], ignore_index=True)
    cov_df = pd.DataFrame(cov_rows)

    reg_all.to_parquet(STEP3_OUT / "eh2_regressions.parquet", index=False)
    cov_df.to_parquet(STEP3_OUT / "eh2_coverage.parquet", index=False)

    # Log E-H2 regression tests to research_reframe/research_log/attempts.jsonl
    for _, r in reg_all[reg_all["is_key_term"] & reg_all["segment"].isin(["ALL", "QMT_202512_202609"])].iterrows():
        log_step3_record(
            attempt_id=f"eh2_reg_{r['entry_mode']}_{r['segment']}_{r['model']}",
            hypothesis="E-H2",
            spec=dict(
                test_type="panel_ols_day_fe",
                entry_mode=r["entry_mode"],
                segment=r["segment"],
                model=r["model"],
                term=r["term"],
                horizon_days=5,
                in_holm_m2=bool(r["in_holm_m2"]),
            ),
            max_date_read=DAILY_END,
            is_strategy=False,
            metrics=dict(
                coef_bp=r["coef_bp_per_unit"],
                effect_bp_1sd=r["effect_bp_per_1sd"],
                se_day=r["se_day"],
                t_day=r["t_day"],
                se_hac=r["se_hac"],
                t_hac=r["t_hac"],
                p_hac=r["p_hac"],
                holm_p_hac=r["holm_p_hac"],
                n=int(r["n"]),
                days=int(r["days"]),
            ),
            artifact=str(STEP3_OUT / "eh2_regressions.parquet"),
        )

    # 3. Tradable 5-day rebalanced portfolios (1x and 2x spread stress)
    port_defs = [
        ("eh2_joint_top50_5d", "eh2_joint", True),
        ("eh2_ma_top50_5d", "eh2_ma", True),
        ("base_factor_a_top50_5d", "factor_a", False),
        ("base_dl50_5d", "dl50", False),
        ("base_eq_5d", "equal", False),
    ]
    nav_map: dict[str, pd.DataFrame] = {}
    port_rows = []
    for pname, sel, is_strat in port_defs:
        for sm in (1.0, 2.0):
            tag = pname if sm == 1.0 else f"{pname}_2x"
            nav_df, m_all = simulate_5d_portfolio(enriched, tag, sel, spread_mult=sm)
            nav_path = STEP3_OUT / f"nav_{tag}.parquet"
            nav_df.to_parquet(nav_path, index=False)
            if sm == 1.0:
                nav_map[pname] = nav_df
            segs = compute_segment_metrics(nav_df, date_col="trading_date", ret_col="ret")
            row = dict(
                strategy=tag,
                base_name=pname,
                spread_mult=sm,
                is_new_strategy=(is_strat and sm == 1.0),
                ALL_ann=segs["ALL"]["annual_return"],
                S1_ann=segs["S1"]["annual_return"],
                S2_ann=segs["S2"]["annual_return"],
                S3_ann=segs["S3"]["annual_return"],
                ALL_mdd=segs["ALL"]["max_drawdown"],
                S1_mdd=segs["S1"]["max_drawdown"],
                S2_mdd=segs["S2"]["max_drawdown"],
                S3_mdd=segs["S3"]["max_drawdown"],
                ALL_sharpe=segs["ALL"]["sharpe"],
                S1_sharpe=segs["S1"]["sharpe"],
                S2_sharpe=segs["S2"]["sharpe"],
                S3_sharpe=segs["S3"]["sharpe"],
                days=m_all["days"],
                ann_turnover=m_all["ann_turnover"],
                ann_cost_drag=m_all["ann_cost_drag"],
                mean_n_held=m_all["mean_n_held"],
                mean_invested_w=m_all["mean_invested_w"],
            )
            port_rows.append(row)
            log_step3_record(
                attempt_id=f"eh2_port_{tag}",
                hypothesis="E-H2",
                spec=dict(
                    test_type="tradable_portfolio",
                    name=tag,
                    selector=sel,
                    rebalance_days=5,
                    entry="T+1_open",
                    min_bond_price=100.0,
                    commission_bps=DAILY_COMMISSION_BPS,
                    spread_mult=sm,
                ),
                max_date_read=DAILY_END,
                is_strategy=(is_strat and sm == 1.0),
                metrics=row,
                artifact=str(nav_path),
            )

    port_df = pd.DataFrame(port_rows)
    port_df.to_parquet(STEP3_OUT / "eh2_portfolios.parquet", index=False)

    # 4. Paired daily net return difference of E-H2 vs Factor A and vs DL50
    paired_rows = []
    for strat in ("eh2_joint_top50_5d", "eh2_ma_top50_5d"):
        for bench in ("base_factor_a_top50_5d", "base_dl50_5d"):
            m = nav_map[strat][["trading_date", "ret"]].merge(
                nav_map[bench][["trading_date", "ret"]], on="trading_date", suffixes=("_s", "_b")
            )
            m["diff_bp"] = (m["ret_s"] - m["ret_b"]) * 1e4
            for seg, (s0, s1) in [("ALL", ("2020-01-01", DAILY_END)), ("S1", ("2020-01-01", "2022-07-31")),
                                  ("S2", ("2022-08-01", "2023-12-31")), ("S3", ("2024-01-01", DAILY_END))]:
                z = m[m["trading_date"].between(pd.Timestamp(s0), pd.Timestamp(s1))]
                mu, se, t, pval = newey_west_mean_t(z["diff_bp"].to_numpy(), max_lag=5)
                paired_rows.append(
                    dict(
                        strategy=strat,
                        benchmark=bench,
                        segment=seg,
                        days=len(z),
                        mean_diff_bp_day=mu,
                        ann_diff_pct=mu * 252.0 / 100.0 if np.isfinite(mu) else np.nan,
                        se_hac5_bp=se,
                        t_hac5=t,
                        p_hac5=pval,
                    )
                )
    paired_df = pd.DataFrame(paired_rows)
    paired_df.to_parquet(STEP3_OUT / "eh2_paired.parquet", index=False)

    # Save slim daily enriched cache for Part T / T-H3 reuse (strictly <= 2026-09-30)
    enriched.to_parquet(STEP3_OUT / "eh2_enriched_panel.parquet", index=False)
    rss = current_rss_gb()
    del panel
    gc.collect()
    return dict(
        regressions=reg_all,
        coverage=cov_df,
        portfolios=port_df,
        paired=paired_df,
        nav_map=nav_map,
        rss_gb=rss,
    )


if __name__ == "__main__":
    res = run_eh2_all()
    print(f"[E-H2] Done. RSS={res['rss_gb']:.2f} GB")
    print("\n--- E-H2 Key Interactions (ALL & QMT) ---")
    r = res["regressions"]
    print(r[r["is_key_term"]][["entry_mode", "segment", "model", "term", "coef_bp_per_unit", "effect_bp_per_1sd", "se_hac", "t_hac", "p_hac", "holm_p_hac", "n", "days"]].to_string(index=False))
    print("\n--- E-H2 Portfolios ---")
    print(res["portfolios"][["strategy", "ALL_ann", "S1_ann", "S2_ann", "S3_ann", "ALL_mdd", "ALL_sharpe", "mean_n_held", "mean_invested_w"]].to_string(index=False))
    print("\n--- E-H2 Paired vs Baselines (ALL) ---")
    p = res["paired"]
    print(p[p["segment"] == "ALL"].to_string(index=False))
