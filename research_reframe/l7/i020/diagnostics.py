"""Performance summaries, trade-level diagnostics, and pre-registered verdict logic for L7 I020."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from ...decision import performance
from ...decision_v2 import at_limit
from ...decision_v3 import PolicyV3
from .tp_ledger import PreparedTPContext

K_GRID: tuple[float, ...] = (0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
PERIODS: tuple[str, ...] = ("ALL", "2022", "2023", "2024")


def summarize_ledger_periods(
    daily_df: pd.DataFrame,
    capital: float = 1e6,
) -> dict[str, dict[str, Any]]:
    """Compute Net Ann, Net MDD, Net Sharpe, Annual Turnover, etc. for ALL, 2022, 2023, 2024."""
    d = daily_df.copy()
    d["prev_nav"] = d["nav"].shift(1, fill_value=float(capital))
    d["one_way_daily_to"] = 0.5 * d["turnover_notional"] / d["prev_nav"].replace(0.0, np.nan)

    slices: list[tuple[str, pd.DataFrame]] = [
        ("ALL", d),
        ("2022", d[d["date"].dt.year == 2022]),
        ("2023", d[d["date"].dt.year == 2023]),
        ("2024", d[d["date"].dt.year == 2024]),
    ]
    out: dict[str, dict[str, Any]] = {}
    for seg, z in slices:
        perf = performance(z["return_"])
        daily_to = float(z["one_way_daily_to"].mean()) if len(z) else np.nan
        ann_to = float(daily_to * 252.0) if math.isfinite(daily_to) else np.nan
        fee_drag_ann = float((z["cost"] / z["prev_nav"]).mean() * 252.0) if len(z) else np.nan
        out[seg] = {
            "days": int(perf["days"]),
            "annual_return": float(perf["annual_return"]),
            "max_drawdown": float(perf["max_drawdown"]),
            "sharpe": float(perf["sharpe"]),
            "cumulative": float(perf["cumulative"]),
            "annual_turnover": ann_to,
            "fee_drag_ann": fee_drag_ann,
            "mean_cash_weight": float((z["cash"] / z["nav"].replace(0.0, np.nan)).mean()) if len(z) else np.nan,
            "orders": int(z["buys"].sum() + z["sells"].sum()) if len(z) else 0,
            "tp_sells": int(z["tp_sells"].sum()) if ("tp_sells" in z.columns and len(z)) else 0,
            "total_cost": float(z["cost"].sum()) if len(z) else 0.0,
        }
    return out


def _first_tradable_open_adj(
    ctx: PreparedTPContext,
    policy: PolicyV3,
    sym: int,
    start_idx: int,
) -> tuple[int, float]:
    """Return `(exit_idx, exit_adj_price)` for first tradable, non-sell-blocked open >= start_idx.

    Falls back to last valid close mark through end of validation if never tradable before end.
    """
    a = ctx.a
    n_dates = len(ctx.dates)
    open_arr = a["open"]
    high_arr = a["high"]
    low_arr = a["low"]
    close_arr = a["close"]
    factor_arr = a["factor"]
    amount_arr = a["amount"]
    ref_arr = a["reference_close" if policy.adjust_limit_reference else "prev_close"]
    suspect_arr = a["suspect_action"]
    sym_str = str(ctx.symbols[sym])

    for j in range(max(0, start_idx), n_dates):
        op = float(open_arr[j, sym])
        fac = float(factor_arr[j, sym])
        if not (math.isfinite(op) and math.isfinite(fac) and float(amount_arr[j, sym]) > 0.0):
            continue
        oneprice = float(high_arr[j, sym]) == float(low_arr[j, sym])
        if policy.sell_blocks and (
            (oneprice and at_limit(sym_str, ctx.dates[j], op, float(ref_arr[j, sym]), False, policy.limit_mode))
            or suspect_arr[j, sym] == 1
        ):
            continue
        return j, op * fac

    # Terminal fallback: last valid adjusted close on or before n_dates - 1
    for j in range(n_dates - 1, -1, -1):
        cl = float(close_arr[j, sym])
        fac = float(factor_arr[j, sym])
        if math.isfinite(cl) and math.isfinite(fac):
            return j, cl * fac
    return n_dates - 1, np.nan


def counterfactual_scheduled_exit(
    ctx: PreparedTPContext,
    policy: PolicyV3,
    sym: int,
    due_start: int,
    tp_exit_idx: int,
    planned_exit: int,
) -> tuple[float, int, float]:
    """Deterministic counterfactual scheduled exit price under V0/V4 buffer-retention rule.

    Returns `(p_sched_adj, sched_exit_idx, p_horizon_adj)`:
    - `p_sched_adj`: counterfactual adjusted open exit price following V0/V4 2N buffer retentions
      from `due_start` (the position's `due` at the time of TP fill) onwards.
    - `sched_exit_idx`: counterfactual exit day index.
    - `p_horizon_adj`: initial-horizon (`max(planned_exit, tp_exit_idx + 1)`) open adjusted price
      (without subsequent buffer retentions).
    """
    a = ctx.a
    n_dates = len(ctx.dates)
    first = ctx.first
    buf_limit = int(round(policy.buffer_mult * policy.n))

    open_arr = a["open"]
    high_arr = a["high"]
    low_arr = a["low"]
    factor_arr = a["factor"]
    amount_arr = a["amount"]
    ref_arr = a["reference_close" if policy.adjust_limit_reference else "prev_close"]
    suspect_arr = a["suspect_action"]
    sym_str = str(ctx.symbols[sym])

    due = max(due_start, tp_exit_idx + 1)
    pending = False
    p_sched_adj = np.nan
    sched_idx = n_dates - 1

    for j in range(due, n_dates):
        if j < due:
            continue
        ranking = ctx.ranking_by_day[j]
        review = j > first and ((j - first - 1) % policy.h == 0) and bool(ranking)
        if not pending and not review:
            continue
        if policy.buffer and review and not pending and ctx.ranks_by_day[j].get(sym, 10**9) <= buf_limit:
            due = j + policy.h
            continue
        pending = True

        op = float(open_arr[j, sym])
        fac = float(factor_arr[j, sym])
        if not (math.isfinite(op) and math.isfinite(fac) and float(amount_arr[j, sym]) > 0.0):
            continue
        oneprice = float(high_arr[j, sym]) == float(low_arr[j, sym])
        if policy.sell_blocks and (
            (oneprice and at_limit(sym_str, ctx.dates[j], op, float(ref_arr[j, sym]), False, policy.limit_mode))
            or suspect_arr[j, sym] == 1
        ):
            continue
        p_sched_adj = op * fac
        sched_idx = j
        break

    if not math.isfinite(p_sched_adj):
        sched_idx, p_sched_adj = _first_tradable_open_adj(ctx, policy, sym, n_dates)

    _, p_h_adj = _first_tradable_open_adj(ctx, policy, sym, max(planned_exit, tp_exit_idx + 1))
    return p_sched_adj, sched_idx, p_h_adj


def compute_tp_trade_diagnostics(
    ctx: PreparedTPContext,
    policy: PolicyV3,
    trades_df: pd.DataFrame,
) -> dict[str, dict[str, Any]]:
    """Compute trade-level TP diagnostics by exit year (ALL, 2022, 2023, 2024)."""
    if trades_df.empty:
        return {seg: {} for seg in PERIODS}

    closed = trades_df[trades_df["event"].isin(["sell", "writeoff"])].copy()
    closed["exit_year"] = closed["date"].dt.year

    tp_rows = closed[closed["reason"] == "take_profit"].copy()
    if len(tp_rows):
        p_sched = np.empty(len(tp_rows), dtype=np.float64)
        p_horiz = np.empty(len(tp_rows), dtype=np.float64)
        for pos_i, row in enumerate(tp_rows.itertuples(index=False)):
            ps, _, ph = counterfactual_scheduled_exit(
                ctx=ctx,
                policy=policy,
                sym=int(row.sym_id),
                due_start=int(row.due_at_exit),
                tp_exit_idx=int(row.exit_idx),
                planned_exit=int(row.planned_exit),
            )
            p_sched[pos_i] = ps
            p_horiz[pos_i] = ph

        p0 = tp_rows["entry_adj_price"].to_numpy(dtype=np.float64)
        ptp = tp_rows["exit_adj_price"].to_numpy(dtype=np.float64)
        tp_rows["p_sched_adj"] = p_sched
        tp_rows["p_horiz_adj"] = p_horiz
        tp_rows["capture_vs_sched"] = (ptp - p_sched) / p0
        tp_rows["rel_capture_vs_sched"] = ptp / p_sched - 1.0
        tp_rows["capture_vs_H"] = (ptp - p_horiz) / p0
        tp_rows["higher_at_sched"] = p_sched > ptp + 1e-12
        tp_rows["higher_at_H"] = p_horiz > ptp + 1e-12
        tp_rows["missed_gain_if_higher"] = np.where(
            p_sched > ptp + 1e-12, (p_sched - ptp) / p0, np.nan
        )
        tp_rows["tp_hold_days"] = tp_rows["exit_idx"] - tp_rows["entry_idx"]

    out: dict[str, dict[str, Any]] = {}
    for seg in PERIODS:
        c_sub = closed if seg == "ALL" else closed[closed["exit_year"] == int(seg)]
        t_sub = tp_rows if seg == "ALL" else tp_rows[tp_rows["exit_year"] == int(seg)]
        n_closed = int(len(c_sub))
        n_tp = int(len(t_sub))
        fill_rate = float(n_tp / n_closed) if n_closed > 0 else np.nan

        if n_tp > 0:
            higher_mask = t_sub["higher_at_sched"].to_numpy(dtype=bool)
            missed_vals = t_sub["missed_gain_if_higher"].dropna().to_numpy(dtype=np.float64)
            out[seg] = {
                "closed_trades": n_closed,
                "tp_fills": n_tp,
                "fill_rate": fill_rate,
                "mean_capture_vs_sched": float(t_sub["capture_vs_sched"].mean()),
                "mean_rel_capture_vs_sched": float(t_sub["rel_capture_vs_sched"].mean()),
                "mean_capture_vs_H": float(t_sub["capture_vs_H"].mean()),
                "opp_cost_rate": float(higher_mask.mean()),
                "opp_cost_rate_H": float(t_sub["higher_at_H"].mean()),
                "mean_cond_missed_gain": float(missed_vals.mean()) if len(missed_vals) else 0.0,
                "mean_tp_gross_ret": float(t_sub["gross_return"].mean()),
                "mean_tp_hold_days": float(t_sub["tp_hold_days"].mean()),
            }
        else:
            out[seg] = {
                "closed_trades": n_closed,
                "tp_fills": 0,
                "fill_rate": fill_rate,
                "mean_capture_vs_sched": np.nan,
                "mean_rel_capture_vs_sched": np.nan,
                "mean_capture_vs_H": np.nan,
                "opp_cost_rate": np.nan,
                "opp_cost_rate_H": np.nan,
                "mean_cond_missed_gain": np.nan,
                "mean_tp_gross_ret": np.nan,
                "mean_tp_hold_days": np.nan,
            }
    return out


def _max_contiguous_true_run(flags: list[bool]) -> tuple[int, list[int]]:
    """Return `(max_len, best_indices)` for longest contiguous True run in `flags`."""
    best_len = 0
    best_span: list[int] = []
    cur: list[int] = []
    for idx, flag in enumerate(flags):
        if flag:
            cur.append(idx)
            if len(cur) > best_len:
                best_len = len(cur)
                best_span = list(cur)
        else:
            cur = []
    return best_len, best_span


def evaluate_prereg_verdict(grid_df: pd.DataFrame) -> dict[str, Any]:
    """Evaluate fixed pre-registered Primary verdict (PREREG §5).

    Primary: V0, parkinson_20, sqrt, 5m.
    POSITIVE iff:
      1. There exists a contiguous run of >= 3 adjacent k values where delta_net_ann > 0
         in ALL THREE years (2022, 2023, 2024) simultaneously under `conservative` fill; AND
      2. That SAME contiguous >= 3 adjacent k run survives under `stress` fill
         (delta_net_ann > 0 in all three years 2022, 2023, 2024).
    """
    prim = grid_df[
        (grid_df["variant"] == "V0")
        & (grid_df["estimator"] == "parkinson")
        & (grid_df["window"] == 20)
        & (grid_df["scaling"] == "sqrt")
        & (grid_df["bar_res"] == "5m")
    ].copy()

    k_list = list(K_GRID)
    cons_flags: dict[str, list[bool]] = {}
    stress_flags: dict[str, list[bool]] = {}
    for yr in ("2022", "2023", "2024", "ALL"):
        col = f"delta_net_ann_{yr}"
        c_sub = prim[prim["fill_rule"] == "conservative"].set_index("k")
        s_sub = prim[prim["fill_rule"] == "stress"].set_index("k")
        cons_flags[yr] = [bool(c_sub.loc[k, col] > 0.0) for k in k_list]
        stress_flags[yr] = [bool(s_sub.loc[k, col] > 0.0) for k in k_list]

    # Joint all-3-years flag per k
    joint_cons = [
        cons_flags["2022"][j] and cons_flags["2023"][j] and cons_flags["2024"][j]
        for j in range(len(k_list))
    ]
    joint_stress = [
        stress_flags["2022"][j] and stress_flags["2023"][j] and stress_flags["2024"][j]
        for j in range(len(k_list))
    ]
    joint_both = [joint_cons[j] and joint_stress[j] for j in range(len(k_list))]

    max_run_cons, span_cons = _max_contiguous_true_run(joint_cons)
    max_run_stress, span_stress = _max_contiguous_true_run(joint_stress)
    max_run_both, span_both = _max_contiguous_true_run(joint_both)

    per_year_runs_cons = {yr: _max_contiguous_true_run(cons_flags[yr])[0] for yr in ("2022", "2023", "2024")}
    per_year_runs_stress = {yr: _max_contiguous_true_run(stress_flags[yr])[0] for yr in ("2022", "2023", "2024")}

    passed_cons = max_run_cons >= 3
    passed_stress_same_span = max_run_both >= 3
    verdict = "POSITIVE" if (passed_cons and passed_stress_same_span) else "NEGATIVE"

    return {
        "verdict": verdict,
        "primary_spec": "V0 / parkinson_20 / sqrt / 5m",
        "k_grid": k_list,
        "conservative_positive_by_year": cons_flags,
        "stress_positive_by_year": stress_flags,
        "per_year_max_adj_run_conservative": per_year_runs_cons,
        "per_year_max_adj_run_stress": per_year_runs_stress,
        "joint_3yr_conservative_flags": joint_cons,
        "joint_3yr_stress_flags": joint_stress,
        "joint_3yr_both_flags": joint_both,
        "max_adj_run_joint_conservative": max_run_cons,
        "k_span_joint_conservative": [k_list[j] for j in span_cons],
        "max_adj_run_joint_stress": max_run_stress,
        "k_span_joint_stress": [k_list[j] for j in span_stress],
        "max_adj_run_joint_both": max_run_both,
        "k_span_joint_both": [k_list[j] for j in span_both],
        "passed_conservative_3adj_all3yr": passed_cons,
        "passed_stress_survival_same_span": passed_stress_same_span,
    }
