"""Step 3 — E-H2 (PREREG v1.0 §3): Factor-A Premium Residual x Stock Trend-Up Interaction.

Exact pre-registered specification:
- Development window: 2020-01-01..2026-09-30, split into ALL / S1 (<=2022-07) / S2 (2022-08..2023-12) / S3 (>=2024-01).
- Residual `eps` from Factor A's existing model (`cb_research.factors.residual_signal`, size='lag1', rating=False).
- Exclude bonds priced < 100 up front.
- `trend_up` components reported separately (`MA5_slope > 0`; `amount_5/amount_20 > 1.2`) and jointly.
- Entry at T+1 open (full 2020-01..2026-09) + exact 09:35 VWAP verification on QMT 2025-12..2026-09. No close-to-close.
- Horizon: 5 trading days only.
- Controls: moneyness bucket dummies, bond's own 5-day reversal, mechanical call counter.
- Inference: day-clustered, Driscoll-Kraay (day-HAC lag 5), and two-way (day x bond) clustered SEs.
- Holm family (m = 2): joint trend_up interaction; MA-only interaction.
- Tradable 5-day rebalanced portfolio strategies counted in the N=83 DSR tally and logged to attempts.jsonl.
"""
from __future__ import annotations

import gc
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from cb_research.prem.config import (
    DAILY_END,
    DAILY_START,
    MINUTE_END,
    MINUTE_START,
    PREM_OUT,
    SEGMENTS,
    assert_not_sealed,
    current_rss_gb,
    list_safe_qmt_minute_files,
)
from cb_research.prem.step3_common import (
    DAILY_COMMISSION_BPS,
    INTRADAY_COMMISSION_BPS,
    SEGMENT_PERIODS,
    attach_factor_a_residual,
    compute_portfolio_metrics,
    compute_segment_metrics,
    holm_bonferroni,
    log_step3_attempt,
    measured_half_spread_bps,
    newey_west_mean_t,
    ols_clustered_inference,
)


def _compute_5d_forward_and_controls(df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly causal T-day controls and T+1 open -> T+5 close 5-day forward returns."""
    p = df.sort_values(["bond_code", "trading_date"]).copy()
    dates = pd.DatetimeIndex(sorted(p["trading_date"].unique()))
    codes = np.array(sorted(p["bond_code"].unique()))

    def wide(col: str) -> pd.DataFrame:
        return p.pivot(index="trading_date", columns="bond_code", values=col).reindex(index=dates, columns=codes)

    op = wide("bond_open")
    cl = wide("bond_close")

    # Bond's own 5-day reversal up to T close (strictly causal on exchange session grid)
    cl_lag5 = cl.shift(5)
    bond_rev5 = (cl / cl_lag5 - 1.0).where(cl.gt(0) & cl_lag5.gt(0))

    # Forward 5-day return: T+1 open -> T+5 close (last observed mark via ffill if delisted mid-window,
    # matching cb_research/factor_statistics.py; unexecuted if T+1 open missing -> NaN for regression)
    op_t1 = op.shift(-1)
    cl_t5 = cl.ffill().shift(-5)
    fwd_5d = (cl_t5 / op_t1 - 1.0).where(op_t1.gt(0) & cl_t5.gt(0))
    fwd_5d.iloc[-5:] = np.nan

    # Also T+1 open -> T+6 open (for clean open-to-open 5-day comparison)
    op_t6 = op.ffill().shift(-6)
    fwd_5d_oo = (op_t6 / op_t1 - 1.0).where(op_t1.gt(0) & op_t6.gt(0))
    fwd_5d_oo.iloc[-6:] = np.nan

    # Map back to long panel
    mi = pd.MultiIndex.from_frame(p[["trading_date", "bond_code"]])
    p["bond_rev5"] = bond_rev5.stack(future_stack=True).reindex(mi).to_numpy(dtype=np.float64)
    p["fwd_ret_5d"] = fwd_5d.stack(future_stack=True).reindex(mi).to_numpy(dtype=np.float64)
    p["fwd_ret_5d_oo"] = fwd_5d_oo.stack(future_stack=True).reindex(mi).to_numpy(dtype=np.float64)
    p["t1_open"] = op_t1.stack(future_stack=True).reindex(mi).to_numpy(dtype=np.float64)
    p["t5_close"] = cl_t5.stack(future_stack=True).reindex(mi).to_numpy(dtype=np.float64)

    # Trend indicators (strictly T-day known)
    p["trend_ma"] = (p["stock_ma5_slope"] > 0.0).where(p["stock_ma5_slope"].notna())
    p["trend_vol"] = (p["stock_amount_ratio"] > 1.2).where(p["stock_amount_ratio"].notna())
    p["trend_joint"] = (p["trend_ma"].eq(True) & p["trend_vol"].eq(True)).where(
        p["stock_ma5_slope"].notna() & p["stock_amount_ratio"].notna()
    )

    # Moneyness buckets (<80, 80-100 [ref], 100-120, 120-140, 140+)
    par = p["pit_conversion_value"]
    p["mon_lt80"] = (par < 80.0).astype(np.float64)
    p["mon_100_120"] = ((par >= 100.0) & (par < 120.0)).astype(np.float64)
    p["mon_120_140"] = ((par >= 120.0) & (par < 140.0)).astype(np.float64)
    p["mon_ge140"] = (par >= 140.0).astype(np.float64)

    # Cheapness = -factor_a_eps (positive = cheap)
    p["cheap_raw"] = -p["factor_a_eps"]
    # Daily cross-sectional z-score of cheap_raw (among eligible >=100) for economic interpretability
    elig_mask = p["eligible_clean"].fillna(False).astype(bool) & p["bond_ge_100"].fillna(False).astype(bool) & p["cheap_raw"].notna()
    p["cheap_z"] = np.nan
    for dt, idx in p.loc[elig_mask].groupby("trading_date", sort=False).indices.items():
        pos = p.index[elig_mask][idx]
        vals = p.loc[pos, "cheap_raw"].to_numpy(dtype=np.float64)
        sd = np.std(vals)
        if sd > 1e-12:
            p.loc[pos, "cheap_z"] = np.clip((vals - np.mean(vals)) / sd, -5.0, 5.0)

    # Call counter controls
    p["call_frac"] = p["call_count_window"].fillna(0.0) / 30.0
    p["call_trig_ind"] = p["call_triggered_mech"].fillna(False).astype(np.float64)
    return p


def _extract_qmt_vwap0935() -> pd.DataFrame:
    """Extract 09:31..09:35 VWAP (and 09:56..10:00 VWAP) from safe QMT 1m files <= 2026-09-30."""
    months = [
        "2025-12", "2026-01", "2026-02", "2026-03", "2026-04",
        "2026-05", "2026-06", "2026-07", "2026-08", "2026-09",
    ]
    frames = []
    for m in months:
        assert_not_sealed(m + "-01")
        files = list_safe_qmt_minute_files(m)
        if not files:
            continue
        paths = [p.as_posix() for _, _, p in files]
        for qp in paths:
            assert_not_sealed(qp)
        c = duckdb.connect()
        try:
            c.execute("SET threads=4")
            c.execute("SET memory_limit='2GB'")
            df_m = c.sql(
                f"""
                WITH raw AS (
                    SELECT
                        split_part(code, '.', 1) AS bond_code,
                        CAST((CAST(time / 60000 AS BIGINT) + 480) / 1440 AS INTEGER) AS date_id,
                        CAST(((CAST(time / 60000 AS BIGINT) + 480) % 1440) AS INTEGER) AS mod_min,
                        CAST(amount AS DOUBLE) AS amount,
                        CAST(volume AS DOUBLE) AS volume,
                        CAST(close AS DOUBLE) AS close
                    FROM read_parquet({paths!r})
                    WHERE close > 0 AND volume > 0
                )
                SELECT
                    bond_code,
                    DATE '1970-01-01' + CAST(date_id AS INTEGER) AS trading_date,
                    SUM(CASE WHEN mod_min BETWEEN 571 AND 575 THEN amount ELSE 0 END)
                        / NULLIF(SUM(CASE WHEN mod_min BETWEEN 571 AND 575 THEN volume ELSE 0 END) * 10.0, 0) AS vwap_0935,
                    SUM(CASE WHEN mod_min BETWEEN 571 AND 575 THEN amount ELSE 0 END) AS amt_0935,
                    SUM(CASE WHEN mod_min BETWEEN 596 AND 600 THEN amount ELSE 0 END)
                        / NULLIF(SUM(CASE WHEN mod_min BETWEEN 596 AND 600 THEN volume ELSE 0 END) * 10.0, 0) AS vwap_1000
                FROM raw
                WHERE (mod_min BETWEEN 571 AND 575) OR (mod_min BETWEEN 596 AND 600)
                GROUP BY 1, 2
                """
            ).df()
        finally:
            c.close()
        frames.append(df_m)
        gc.collect()
    out = pd.concat(frames, ignore_index=True)
    out["trading_date"] = pd.to_datetime(out["trading_date"])
    return out


def _run_eh2_regressions(df: pd.DataFrame, ret_col: str, label_prefix: str) -> pd.DataFrame:
    """Run all pre-registered E-H2 interaction regressions across ALL/S1/S2/S3 (or subset)."""
    base_mask = (
        df["eligible_clean"].fillna(False).astype(bool)
        & df["bond_ge_100"].fillna(False).astype(bool)
        & df["cheap_raw"].notna()
        & df["cheap_z"].notna()
        & df[ret_col].notna()
        & df["bond_rev5"].notna()
        & df["trend_ma"].notna()
        & df["trend_vol"].notna()
    )
    sub_all = df.loc[base_mask].copy()
    # Compute cross-sectional relative 5-day return (in bps for easy reading)
    sub_all["y_rel_bp"] = (
        sub_all[ret_col] - sub_all.groupby("trading_date")[ret_col].transform("mean")
    ) * 1e4

    control_cols = ["mon_lt80", "mon_100_120", "mon_120_140", "mon_ge140", "bond_rev5", "call_frac", "call_trig_ind"]

    results = []
    segments_to_run = ["ALL", "S1", "S2", "S3"] if label_prefix == "daily_open" else ["QMT_202512_202609"]

    for seg in segments_to_run:
        if seg == "ALL":
            g = sub_all
        elif seg in ("S1", "S2", "S3"):
            g = sub_all[sub_all["segment"] == seg]
        else:
            g = sub_all
        if len(g) < 200:
            continue

        y = g["y_rel_bp"].to_numpy(dtype=np.float64)
        days = g["trading_date"].to_numpy()
        bonds = g["bond_code"].to_numpy()
        c_raw = g["cheap_raw"].to_numpy(dtype=np.float64)
        c_z = g["cheap_z"].to_numpy(dtype=np.float64)
        t_ma = g["trend_ma"].astype(np.float64).to_numpy()
        t_vol = g["trend_vol"].astype(np.float64).to_numpy()
        t_jnt = g["trend_joint"].astype(np.float64).to_numpy()
        C = g[control_cols].to_numpy(dtype=np.float64)

        specs = [
            ("joint_raw", ["cheap_raw", "trend_joint", "cheap_x_trend_joint"] + control_cols,
             np.column_stack([c_raw, t_jnt, c_raw * t_jnt, C]), "cheap_x_trend_joint", True),
            ("ma_only_raw", ["cheap_raw", "trend_ma", "cheap_x_trend_ma"] + control_cols,
             np.column_stack([c_raw, t_ma, c_raw * t_ma, C]), "cheap_x_trend_ma", True),
            ("vol_only_raw", ["cheap_raw", "trend_vol", "cheap_x_trend_vol"] + control_cols,
             np.column_stack([c_raw, t_vol, c_raw * t_vol, C]), "cheap_x_trend_vol", False),
            ("joint_z", ["cheap_z", "trend_joint", "cheap_z_x_trend_joint"] + control_cols,
             np.column_stack([c_z, t_jnt, c_z * t_jnt, C]), "cheap_z_x_trend_joint", False),
            ("ma_only_z", ["cheap_z", "trend_ma", "cheap_z_x_trend_ma"] + control_cols,
             np.column_stack([c_z, t_ma, c_z * t_ma, C]), "cheap_z_x_trend_ma", False),
            ("vol_only_z", ["cheap_z", "trend_vol", "cheap_z_x_trend_vol"] + control_cols,
             np.column_stack([c_z, t_vol, c_z * t_vol, C]), "cheap_z_x_trend_vol", False),
            ("full_decomp_z", ["cheap_z", "trend_ma", "trend_vol", "trend_joint",
                               "cheap_z_x_ma", "cheap_z_x_vol", "cheap_z_x_joint"] + control_cols,
             np.column_stack([c_z, t_ma, t_vol, t_jnt, c_z * t_ma, c_z * t_vol, c_z * t_jnt, C]),
             "cheap_z_x_joint", False),
        ]

        seg_rows = []
        for model_name, col_names, X, key_term, in_holm in specs:
            tbl = ols_clustered_inference(y, X, col_names, days, bonds, hac_lags=5, day_fe=True)
            for _, r in tbl.iterrows():
                if r["term"] in (key_term, "cheap_raw", "cheap_z", "trend_joint", "trend_ma", "trend_vol",
                                 "cheap_z_x_ma", "cheap_z_x_vol", "cheap_z_x_joint"):
                    seg_rows.append(
                        dict(
                            entry_mode=label_prefix,
                            segment=seg,
                            model=model_name,
                            term=r["term"],
                            is_key_interaction=(r["term"] == key_term),
                            in_holm_family=(in_holm and r["term"] == key_term),
                            coef=r["coef"],
                            se_day=r["se_day"],
                            t_day=r["t_day"],
                            p_day=r["p_day"],
                            se_dk=r["se_dk"],
                            t_dk=r["t_dk"],
                            p_dk=r["p_dk"],
                            se_twoway=r["se_twoway"],
                            t_twoway=r["t_twoway"],
                            p_twoway=r["p_twoway"],
                            n=r["n"],
                            days=r["days"],
                        )
                    )
        seg_df = pd.DataFrame(seg_rows)
        # Apply Holm-Bonferroni (m = 2) within segment for primary family (joint_raw, ma_only_raw)
        holm_mask = seg_df["in_holm_family"].to_numpy()
        seg_df["p_holm_dk"] = np.nan
        seg_df["p_holm_day"] = np.nan
        if holm_mask.sum() == 2:
            seg_df.loc[holm_mask, "p_holm_dk"] = holm_bonferroni(seg_df.loc[holm_mask, "p_dk"].to_numpy())
            seg_df.loc[holm_mask, "p_holm_day"] = holm_bonferroni(seg_df.loc[holm_mask, "p_day"].to_numpy())
        results.append(seg_df)
    return pd.concat(results, ignore_index=True)


def _simulate_5d_portfolio(
    df: pd.DataFrame,
    select_fn,
    *,
    rebalance_step: int = 5,
    commission_bps: float = DAILY_COMMISSION_BPS,
    spread_mult: float = 1.0,
    max_single_weight: float = 0.05,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Simulate a strictly causal 5-day rebalanced CB portfolio entering/exiting at T+1 open.

    - Decision at day `i` close -> execution at day `i+1` open.
    - Exact daily mark-to-market NAV with weight drift, cash retention if < 1/max_single_weight bonds,
      and measured half-spread + commission costs on every turnover dollar.
    """
    dates = pd.DatetimeIndex(sorted(df["trading_date"].unique()))
    codes = np.array(sorted(df["bond_code"].unique()))
    code_to_j = {c: j for j, c in enumerate(codes)}
    n_days = len(dates)
    n_bonds = len(codes)

    def wide_np(col: str, fill: float = np.nan) -> np.ndarray:
        a = df.pivot(index="trading_date", columns="bond_code", values=col).reindex(index=dates, columns=codes)
        if not np.isnan(fill):
            a = a.fillna(fill)
        return a.to_numpy(dtype=np.float64)

    op = wide_np("bond_open")
    cl = wide_np("bond_close")
    amt = wide_np("amount_bound")
    exit_ep = wide_np("exit_endpoint", fill=0.0) > 0.5
    # Forward-filled mark for temporarily unquoted held bonds (matches cb_research engine)
    mark = pd.DataFrame(cl).ffill().to_numpy(dtype=np.float64)

    # Pre-group panel rows by date index for fast signal selection
    date_to_i = {d: i for i, d in enumerate(dates)}
    by_day = {date_to_i[d]: g for d, g in df.groupby("trading_date", sort=False)}

    # Start rebalancing once Factor A has warm-up (first day with valid factor_a_eps)
    first_valid_date = df.loc[df["factor_a_eps"].notna(), "trading_date"].min()
    start_sig_i = int(date_to_i[first_valid_date])
    rebal_sig_days = set(range(start_sig_i, n_days - 1, rebalance_step))

    w = np.zeros(n_bonds, dtype=np.float64)  # start-of-day weights (at previous close)
    cash_w = 1.0
    nav = 1.0
    daily_rows = []
    pending_target: np.ndarray | None = None
    pending_hs_bps: np.ndarray | None = None
    total_turnover = 0.0
    total_cost_drag = 0.0
    n_rebal = 0

    for i in range(n_days):
        dt = dates[i]
        prev_mark = mark[i - 1] if i > 0 else np.full(n_bonds, np.nan)
        cur_open = op[i]
        cur_close = cl[i]
        cur_mark = mark[i]

        # 1. Overnight move from previous close to today's open (for execution) or close (if no rebalance)
        held = w > 0.0
        if pending_target is not None:
            # Execute rebalance at today's open!
            # First mark existing holdings from prev_close -> today's open (or cur_mark if open missing)
            px_exec = np.where(np.isfinite(cur_open) & (cur_open > 0), cur_open, cur_mark)
            ret_on = np.where(held & np.isfinite(prev_mark) & (prev_mark > 0) & np.isfinite(px_exec),
                              px_exec / prev_mark - 1.0, 0.0)
            gross_open_factor = cash_w + float(np.sum(w * (1.0 + ret_on)))
            w_pre = (w * (1.0 + ret_on)) / gross_open_factor if gross_open_factor > 0 else np.zeros(n_bonds)
            cash_pre = cash_w / gross_open_factor if gross_open_factor > 0 else 1.0

            # Tradable mask at today's open: can only change positions with valid open quote
            tradable_today = np.isfinite(cur_open) & (cur_open > 0)
            w_new = w_pre.copy()
            # Keep untradable held positions frozen; liquidate exit_endpoint if quoted
            tgt = pending_target.copy()
            tgt[~tradable_today] = 0.0
            frozen_w = float(np.sum(w_pre[~tradable_today]))
            avail_cap = max(0.0, 1.0 - frozen_w)
            tgt_sum = float(np.sum(tgt))
            if tgt_sum > avail_cap and tgt_sum > 0:
                tgt = tgt * (avail_cap / tgt_sum)
            w_new[tradable_today] = tgt[tradable_today]

            # Turnover & cost at open
            delta_w = np.abs(w_new - w_pre)
            hs_bps = pending_hs_bps
            one_way_cost = (commission_bps + spread_mult * hs_bps) / 1e4
            cost_frac = float(np.sum(delta_w * one_way_cost))
            day_turnover = float(np.sum(delta_w))
            total_turnover += day_turnover
            total_cost_drag += cost_frac
            n_rebal += 1

            cash_post = max(0.0, 1.0 - float(np.sum(w_new)) - cost_frac)
            # Intraday move from open -> close
            ret_intra = np.where((w_new > 0) & np.isfinite(cur_close) & (cur_close > 0) & np.isfinite(px_exec) & (px_exec > 0),
                                 cur_close / px_exec - 1.0, 0.0)
            intra_factor = cash_post + float(np.sum(w_new * (1.0 + ret_intra)))
            day_ret = gross_open_factor * intra_factor - 1.0
            if intra_factor > 0:
                w = (w_new * (1.0 + ret_intra)) / intra_factor
                cash_w = cash_post / intra_factor
            else:
                w = np.zeros(n_bonds)
                cash_w = 1.0
            pending_target = None
            pending_hs_bps = None
        else:
            # Pure close-to-close mark-to-market
            ret_cc = np.where(held & np.isfinite(prev_mark) & (prev_mark > 0) & np.isfinite(cur_mark) & (cur_mark > 0),
                              cur_mark / prev_mark - 1.0, 0.0)
            factor = cash_w + float(np.sum(w * (1.0 + ret_cc)))
            day_ret = factor - 1.0
            if factor > 0:
                w = (w * (1.0 + ret_cc)) / factor
                cash_w = cash_w / factor
            else:
                w = np.zeros(n_bonds)
                cash_w = 1.0
            day_turnover = 0.0
            cost_frac = 0.0

        # Liquidate any bond hitting exit_endpoint at close (zero extra cost beyond mark, matches last_close)
        if np.any((w > 0) & exit_ep[i]):
            ex_mask = (w > 0) & exit_ep[i]
            cash_w += float(np.sum(w[ex_mask]))
            w[ex_mask] = 0.0

        nav *= (1.0 + day_ret)
        daily_rows.append(
            dict(
                trading_date=dt,
                ret=float(day_ret),
                nav=float(nav),
                invested_weight=float(np.sum(w)),
                n_held=int(np.sum(w > 1e-8)),
                turnover=float(day_turnover),
                cost_drag=float(cost_frac),
            )
        )

        # Generate next-day target at day i close if i is a rebalance signal day
        if i in rebal_sig_days and i in by_day:
            sel_codes = select_fn(by_day[i])
            tgt = np.zeros(n_bonds, dtype=np.float64)
            if len(sel_codes) > 0:
                per_w = min(1.0 / len(sel_codes), max_single_weight)
                for c_code in sel_codes:
                    j = code_to_j.get(c_code)
                    if j is not None:
                        tgt[j] = per_w
            pending_target = tgt
            # Strictly T-day amount bin for half-spread!
            pending_hs_bps = measured_half_spread_bps(amt[i])

    nav_df = pd.DataFrame(daily_rows)
    # Trim warm-up days prior to first execution (start_sig_i + 1)
    nav_active = nav_df.iloc[start_sig_i + 1 :].reset_index(drop=True)
    years = len(nav_active) / 252.0 if len(nav_active) > 0 else np.nan
    meta = dict(
        active_days=int(len(nav_active)),
        n_rebal=int(n_rebal),
        ann_turnover=float(total_turnover / years) if years and years > 0 else np.nan,
        ann_cost_drag=float(total_cost_drag / years) if years and years > 0 else np.nan,
        mean_n_held=float(nav_active["n_held"].mean()),
        mean_invested_w=float(nav_active["invested_weight"].mean()),
    )
    return nav_active, meta


def run_eh2_suite() -> dict[str, Any]:
    """Run full E-H2 regressions, QMT 09:35 VWAP check, and 5-day portfolio backtests."""
    assert_not_sealed(DAILY_END)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    batch = f"{ts}_prem_eh2"

    print(f"[E-H2] Loading daily panel & attaching Factor-A residual (RSS={current_rss_gb():.2f} GB)...")
    panel = pd.read_parquet(PREM_OUT / "daily_panel.parquet")
    assert pd.to_datetime(panel["trading_date"]).max() <= pd.Timestamp(DAILY_END)

    df, fa_diag = attach_factor_a_residual(panel, end_date=DAILY_END)
    df = _compute_5d_forward_and_controls(df)
    print(f"[E-H2] Factor-A residual attached: {df['factor_a_eps'].notna().sum():,} obs across {len(fa_diag)} days (RSS={current_rss_gb():.2f} GB)")

    # Save enriched panel subset for reuse by T-H3 (no recomputation needed)
    keep_cols = [
        "bond_code", "underlying_code", "trading_date", "segment",
        "bond_open", "bond_close", "amount_bound", "eligible_clean", "bond_ge_100", "exit_endpoint",
        "pit_conversion_price", "pit_conversion_value", "pit_premium_pct",
        "remaining_years", "stock_close", "stock_adj_close", "hfq_factor", "stock_halted",
        "stock_vol60", "balance_lag1", "stock_ma5_slope", "stock_amount_ratio",
        "call_count_window", "call_triggered_mech", "factor_a_eps",
        "bond_rev5", "trend_ma", "trend_vol", "trend_joint",
    ]
    df[keep_cols].to_parquet(PREM_OUT / "step3_daily_enriched.parquet", index=False)

    # 1. Full-sample E-H2 interaction regressions (T+1 open -> T+5 close)
    print("[E-H2] Running interaction regressions (T+1 open -> T+5 close, ALL/S1/S2/S3)...")
    reg_open = _run_eh2_regressions(df, "fwd_ret_5d", "daily_open")

    # 2. QMT 1m 09:35 VWAP execution verification on 2025-12..2026-09
    print(f"[E-H2] Extracting QMT 09:35/10:00 VWAP (2025-12..2026-09, RSS={current_rss_gb():.2f} GB)...")
    qmt_vwap = _extract_qmt_vwap0935()
    qmt_vwap.to_parquet(PREM_OUT / "step3_qmt_vwap_morning.parquet", index=False)

    # Attach T+1 09:35 VWAP to QMT window rows
    dates = pd.DatetimeIndex(sorted(df["trading_date"].unique()))
    next_day_map = dict(zip(dates[:-1], dates[1:]))
    qmt_sub = df[(df["trading_date"] >= pd.Timestamp(MINUTE_START)) & (df["trading_date"] <= pd.Timestamp(MINUTE_END))].copy()
    qmt_sub["t1_date"] = qmt_sub["trading_date"].map(next_day_map)
    qmt_sub = qmt_sub.merge(
        qmt_vwap[["bond_code", "trading_date", "vwap_0935"]].rename(columns={"trading_date": "t1_date", "vwap_0935": "t1_vwap_0935"}),
        on=["bond_code", "t1_date"],
        how="left",
    )
    qmt_sub["fwd_ret_5d_vwap0935"] = np.where(
        qmt_sub["t1_vwap_0935"].gt(0) & qmt_sub["t5_close"].gt(0),
        qmt_sub["t5_close"] / qmt_sub["t1_vwap_0935"] - 1.0,
        np.nan,
    )
    reg_vwap = _run_eh2_regressions(qmt_sub, "fwd_ret_5d_vwap0935", "qmt_vwap0935")
    reg_qmt_open = _run_eh2_regressions(qmt_sub, "fwd_ret_5d", "qmt_open_same_window")
    reg_all = pd.concat([reg_open, reg_vwap, reg_qmt_open], ignore_index=True)
    reg_all.to_parquet(PREM_OUT / "eh2_regressions.parquet", index=False)

    # Log E-H2 regression diagnostic (non-strategy)
    key_all = reg_open[(reg_open["segment"] == "ALL") & (reg_open["in_holm_family"])]
    log_step3_attempt(
        f"{batch}_regression",
        batch,
        "cb_prem_eh2_regression",
        {"hypothesis": "E-H2", "horizon": 5, "entry": "T+1_open_and_qmt_0935vwap", "holm_m": 2},
        "completed",
        attempt_category="hypothesis_test",
        is_strategy=False,
        metrics={
            row["model"]: {
                "coef": round(float(row["coef"]), 4),
                "t_dk": round(float(row["t_dk"]), 4),
                "p_dk": round(float(row["p_dk"]), 6),
                "p_holm_dk": round(float(row["p_holm_dk"]), 6),
                "n": int(row["n"]),
            }
            for _, row in key_all.iterrows()
        },
        artifact=str(PREM_OUT / "eh2_regressions.parquet"),
    )

    # 3. Tradable 5-day rebalanced portfolio strategies (Base 1x spread + 2x stress)
    print(f"[E-H2] Running tradable 5-day portfolio strategies (RSS={current_rss_gb():.2f} GB)...")

    def _sel_eh2_joint(g: pd.DataFrame) -> list[str]:
        m = g["eligible_clean"].fillna(False) & g["bond_ge_100"].fillna(False) & g["factor_a_eps"].notna() & g["trend_joint"].eq(True)
        return g.loc[m].nsmallest(30, "factor_a_eps")["bond_code"].tolist()

    def _sel_eh2_ma(g: pd.DataFrame) -> list[str]:
        m = g["eligible_clean"].fillna(False) & g["bond_ge_100"].fillna(False) & g["factor_a_eps"].notna() & g["trend_ma"].eq(True)
        return g.loc[m].nsmallest(30, "factor_a_eps")["bond_code"].tolist()

    def _sel_factor_a(g: pd.DataFrame) -> list[str]:
        m = g["eligible_clean"].fillna(False) & g["bond_ge_100"].fillna(False) & g["factor_a_eps"].notna()
        return g.loc[m].nsmallest(30, "factor_a_eps")["bond_code"].tolist()

    def _sel_dl50(g: pd.DataFrame) -> list[str]:
        m = g["eligible_clean"].fillna(False) & g["bond_ge_100"].fillna(False) & g["pit_premium_pct"].notna()
        sub = g.loc[m].copy()
        sub["dl"] = sub["bond_close"] + sub["pit_premium_pct"]
        return sub.nsmallest(50, "dl")["bond_code"].tolist()

    def _sel_eq(g: pd.DataFrame) -> list[str]:
        m = g["eligible_clean"].fillna(False) & g["bond_ge_100"].fillna(False)
        return g.loc[m, "bond_code"].tolist()

    strategy_defs = [
        ("eh2_joint_top30_5d", _sel_eh2_joint, True, 0.05),
        ("eh2_ma_top30_5d", _sel_eh2_ma, True, 0.05),
        ("eh2_base_factor_a_top30_5d", _sel_factor_a, False, 0.05),
        ("eh2_base_dl50_5d", _sel_dl50, False, 0.05),
        ("eh2_base_eq_5d", _sel_eq, False, 1.0),
    ]

    port_rows = []
    nav_store: dict[str, pd.DataFrame] = {}

    for name, fn, is_strat, wcap in strategy_defs:
        for spread_mult, cost_lbl in [(1.0, "1x_spread"), (2.0, "2x_stress")]:
            run_name = name if spread_mult == 1.0 else f"{name}_spread2x"
            count_in_dsr = is_strat and (spread_mult == 1.0)
            spec = {
                "name": run_name,
                "family": "E-H2",
                "rebalance_days": 5,
                "entry": "T+1_open",
                "min_bond_price": 100.0,
                "commission_bps": DAILY_COMMISSION_BPS,
                "spread_mult": spread_mult,
                "max_single_weight": wcap,
            }
            if count_in_dsr:
                log_step3_attempt(
                    f"{batch}_{run_name}", batch, "cb_prem_eh2_strategy", spec, "started",
                    attempt_category="strategy_selection", is_strategy=True,
                )
            nav_df, meta = _simulate_5d_portfolio(
                df, fn, rebalance_step=5, commission_bps=DAILY_COMMISSION_BPS,
                spread_mult=spread_mult, max_single_weight=wcap,
            )
            seg_m = compute_segment_metrics(nav_df)
            nav_path = PREM_OUT / f"nav_{run_name}.parquet"
            nav_df.to_parquet(nav_path, index=False)
            nav_store[run_name] = nav_df

            if count_in_dsr:
                log_step3_attempt(
                    f"{batch}_{run_name}", batch, "cb_prem_eh2_strategy", spec, "completed",
                    attempt_category="strategy_selection", is_strategy=True,
                    metrics={**seg_m["ALL"], **meta},
                    artifact=str(nav_path),
                )
            elif is_strat:
                # 2x stress sensitivity does not inflate selection N (matches cb_research convention)
                log_step3_attempt(
                    f"{batch}_{run_name}", batch, "cb_prem_eh2_stress", spec, "completed",
                    attempt_category="nuisance_sensitivity", is_strategy=False,
                    metrics={**seg_m["ALL"], **meta},
                    artifact=str(nav_path),
                )

            for seg in ["ALL", "S1", "S2", "S3"]:
                port_rows.append(
                    dict(
                        strategy=name,
                        cost_case=cost_lbl,
                        is_new_strategy=is_strat,
                        segment=seg,
                        **seg_m[seg],
                        **meta,
                    )
                )

    port_df = pd.DataFrame(port_rows)

    # Paired HAC(5) daily excess return tests vs Factor-A baseline and vs DL50 baseline
    paired_rows = []
    for strat in ["eh2_joint_top30_5d", "eh2_ma_top30_5d"]:
        for ref in ["eh2_base_factor_a_top30_5d", "eh2_base_dl50_5d"]:
            m_df = nav_store[strat][["trading_date", "ret"]].merge(
                nav_store[ref][["trading_date", "ret"]], on="trading_date", suffixes=("_s", "_r")
            )
            m_df["diff"] = m_df["ret_s"] - m_df["ret_r"]
            for seg, (s0, s1) in SEGMENT_PERIODS.items():
                sub = m_df[(m_df["trading_date"] >= pd.Timestamp(s0)) & (m_df["trading_date"] <= pd.Timestamp(s1))]
                mu, se, t_val = newey_west_mean_t(sub["diff"].to_numpy(), max_lag=5)
                paired_rows.append(
                    dict(
                        strategy=strat,
                        reference=ref,
                        segment=seg,
                        days=int(len(sub)),
                        mean_diff_bp=float(mu * 1e4),
                        ann_diff_pct=float(mu * 252.0 * 100.0),
                        se_hac5_bp=float(se * 1e4),
                        t_hac5=float(t_val),
                    )
                )
    paired_df = pd.DataFrame(paired_rows)

    port_df.to_parquet(PREM_OUT / "eh2_portfolios.parquet", index=False)
    paired_df.to_parquet(PREM_OUT / "eh2_paired_vs_base.parquet", index=False)

    print("\n=== E-H2 KEY INTERACTION REGRESSIONS (ALL, T+1 open -> T+5 close, bps) ===")
    show = reg_open[(reg_open["segment"] == "ALL") & (reg_open["is_key_interaction"])][
        ["model", "term", "coef", "t_day", "t_dk", "t_twoway", "p_dk", "p_holm_dk", "n", "days"]
    ]
    print(show.to_string(index=False))

    print("\n=== E-H2 PORTFOLIO SUMMARY (1x measured half-spread + 2bp comm) ===")
    p1 = port_df[port_df["cost_case"] == "1x_spread"].pivot(index="strategy", columns="segment", values="annual_return")
    all_m = port_df[(port_df["cost_case"] == "1x_spread") & (port_df["segment"] == "ALL")].set_index("strategy")[["max_drawdown", "sharpe", "ann_turnover", "mean_invested_w"]]
    print(p1.join(all_m).to_string())

    print("\n=== E-H2 PAIRED DIFFERENCE (HAC5) ===")
    print(paired_df[paired_df["segment"] == "ALL"].to_string(index=False))
    print(f"[E-H2] Complete. Peak/current RSS = {current_rss_gb():.2f} GB")
    return {"reg": reg_all, "port": port_df, "paired": paired_df}


if __name__ == "__main__":
    run_eh2_suite()
