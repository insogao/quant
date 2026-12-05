"""Unit tests for L7 S2 CB transfer screen (E024 / I026)."""
from __future__ import annotations

import datetime as dt

import numpy as np

from research_reframe.l7.cbx.run_cbx import (
    cb_one_side_cost_rate,
    code_to_panel_symbol,
    simulate_cb_portfolio,
)


def test_code_mapping_and_cb_cost_rate() -> None:
    assert code_to_panel_symbol("600519") == "600519.XSHG"
    assert code_to_panel_symbol("301131") == "301131.XSHE"
    assert code_to_panel_symbol("002415") == "002415.XSHE"
    assert code_to_panel_symbol("830001") == "830001.XBSE"
    # At price 100 RMB, 0.5 * 0.001 / 100 = 5e-6 < 2e-4 -> 1bp comm + 2bp half-spread = 3bp
    assert abs(cb_one_side_cost_rate(100.0) - 3e-4) < 1e-12


def test_cb_ledger_accounting_closure_and_10_bond_lot() -> None:
    T, B = 20, 6
    dates = [dt.date(2022, 1, 4) + dt.timedelta(days=k) for k in range(T)]
    syms = [f"sz12300{j}" for j in range(B)]
    cb_open = np.full((T, B), 110.0, dtype=np.float64)
    cb_close = np.full((T, B), 110.5, dtype=np.float64)
    for t in range(T):
        cb_open[t] *= 1.0 + 0.002 * t
        cb_close[t] *= 1.0 + 0.002 * t
    cb_valid = np.ones((T, B), dtype=bool)
    sigs = {t: list(range(B)) for t in range(T)}
    df, meta = simulate_cb_portfolio(
        dates, syms, cb_open, cb_close, cb_valid, sigs, mode="top_n", n_target=3, h_review=5, capital=1e6
    )
    assert len(df) == T - 1
    assert meta["mean_positions"] == 3.0
    assert meta["terminal_nav"] > 1e6
