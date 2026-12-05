"""Unit tests for L7 S6 (`l7/mft`) MF-guided intraday execution for Module B."""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import polars as pl

from research_reframe.common.ledger import LoserExitPolicy, prepare_market, run_loser_exit_ledger
from research_reframe.l7.bdyn.test_bdyn import _make_synth_panel
from research_reframe.l7.mft.sim import (
    extract_r0_order_schedule,
    replay_b_orders_intraday,
    resolve_random_tau_with_fallback,
    select_tau_for_order,
)


def test_select_tau_rules_and_unfillable_fallback() -> None:
    ok_all = np.array([True, True, True, True, True, True])
    # Buy triggers >= 0.70 at tau=2 (11:00)
    pct_b = np.array([0.40, 0.65, 0.72, 0.90, 0.80, 0.50])
    assert select_tau_for_order("buy", pct_b, ok_all, rule="R-MF") == 2
    # If tau=2 is unfillable, must fall forward to next fillable tau=3!
    ok_skip2 = np.array([True, True, False, True, True, True])
    assert select_tau_for_order("buy", pct_b, ok_skip2, rule="R-MF") == 3
    # If tau=2..5 are ALL unfillable, must fall back to t+1 open (-1)!
    ok_none_after1 = np.array([True, True, False, False, False, False])
    assert select_tau_for_order("buy", pct_b, ok_none_after1, rule="R-MF") == -1

    # Buy never reaches 0.70 -> falls back to 14:30 (tau=5)
    pct_low = np.array([0.20, 0.30, 0.50, 0.69, 0.60, 0.40])
    assert select_tau_for_order("buy", pct_low, ok_all, rule="R-MF") == 5

    # Sell triggers <= 0.30 at tau=1 (10:30)
    pct_s = np.array([0.55, 0.28, 0.10, 0.40, 0.50, 0.60])
    assert select_tau_for_order("sell", pct_s, ok_all, rule="R-MF") == 1
    # Sell never <= 0.30 -> 14:30 (tau=5)
    pct_hi = np.array([0.55, 0.40, 0.70, 0.80, 0.35, 0.50])
    assert select_tau_for_order("sell", pct_hi, ok_all, rule="R-MF") == 5

    # R-fix(tau) & random fallback
    assert select_tau_for_order("buy", pct_b, ok_skip2, rule="R-fix", fixed_tau=2) == 3
    assert resolve_random_tau_with_fallback(2, ok_skip2) == 3
    assert resolve_random_tau_with_fallback(2, ok_none_after1) == -1


def test_replay_r0_exact_equivalence_to_run_loser_exit_ledger_and_pi_sign() -> None:
    panel, pred = _make_synth_panel(n_days=80, n_syms=30, seed=19)
    rng = np.random.default_rng(77)
    # Randomize daily predictions so Module B executes both buys and loser-exit sells
    pred = pred.with_columns(pl.Series("prediction", rng.normal(0.0, 1.0, size=pred.height)))
    prepared = prepare_market(
        panel.select(
            "date", "symbol", "day_id", "open", "high", "low", "close",
            "factor", "vol20", "size_proxy", "amount", "prev_close", "suspect_action",
        )
    )
    dates_idx, sid, arrays = prepared
    pol = LoserExitPolicy(m=15, h=5, exit_mode="percentile", exit_q=0.30, capital=1e6, costfree=False)
    d_ref, t_ref, _ = run_loser_exit_ledger(None, pred, pol, prepared=prepared, record=True)
    first_idx = int(dates_idx.get_indexer([pd.Timestamp(d_ref["date"].iloc[0])])[0])
    sched = extract_r0_order_schedule(t_ref, dates_idx, sid)

    # 1. With empty order_fill_map (defaults to open[d]), replay MUST match run_loser_exit_ledger bit-for-bit!
    rep_r0 = replay_b_orders_intraday(dates_idx, sid, arrays, first_idx, sched, {}, capital=1e6, m_target=15)
    max_nav_diff = float(np.max(np.abs(rep_r0["daily_df"]["nav"].to_numpy() - d_ref["nav"].to_numpy())))
    assert max_nav_diff < 1e-6, f"R0 replay diverged from run_loser_exit_ledger: max_nav_diff={max_nav_diff}"

    # 2. Verify PI sign convention: buying 1% cheaper than open => +101 bp buy PI; selling 1% higher => +100 bp sell PI!
    better_fills: dict[tuple[int, int, str], tuple[int, float]] = {}
    for di, bucket in sched.items():
        for s in bucket["buy"]:
            better_fills[(di, s, "buy")] = (0, float(arrays["open"][di, s]) * 0.99)
        for s in bucket["sell"]:
            better_fills[(di, s, "sell")] = (0, float(arrays["open"][di, s]) * 1.01)
    rep_imp = replay_b_orders_intraday(dates_idx, sid, arrays, first_idx, sched, better_fills, capital=1e6, m_target=15)
    assert rep_imp["buy_pi_full_bp"] > 99.0 and rep_imp["sell_pi_full_bp"] > 99.0
    assert float(rep_imp["daily_df"]["nav"].iloc[-1]) > float(rep_r0["daily_df"]["nav"].iloc[-1])

    # 3. Verify S6b causal buy-before-sell bridge: exact match to R0 when fills == open, and exact sell-only PI!
    rep_br0 = replay_b_orders_intraday(
        dates_idx, sid, arrays, first_idx, sched, {}, capital=1e6, m_target=15, buy_before_sell_bridge=True
    )
    max_br_diff = float(np.max(np.abs(rep_br0["daily_df"]["nav"].to_numpy() - d_ref["nav"].to_numpy())))
    assert max_br_diff < 1e-6, f"Bridge R0 replay diverged: {max_br_diff}"

    sell_only_imp = {k: v for k, v in better_fills.items() if k[2] == "sell"}
    rep_h = replay_b_orders_intraday(
        dates_idx, sid, arrays, first_idx, sched, sell_only_imp, capital=1e6, m_target=15, buy_before_sell_bridge=True
    )
    assert abs(rep_h["buy_pi_full_bp"]) < 1e-9 and rep_h["sell_pi_full_bp"] > 99.0
    assert float(rep_h["daily_df"]["nav"].iloc[-1]) > float(rep_r0["daily_df"]["nav"].iloc[-1])
    assert rep_h["max_bridge_frac"] > 0.0
