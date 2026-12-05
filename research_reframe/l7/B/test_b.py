"""Unit tests for L7 Module B (I023 / E021): percentile loser-exit, backfill, no-exit, V0 equivalence."""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import polars as pl

from research_reframe.common.ledger import LoserExitPolicy, prepare_market, run_loser_exit_ledger


def _make_synthetic_market(n_days: int = 20, n_syms: int = 10) -> tuple[pl.DataFrame, pl.DataFrame]:
    dates = [dt.date(2022, 1, 4) + dt.timedelta(days=k) for k in range(n_days)]
    syms = [f"0000{j:02d}.XSHE" for j in range(n_syms)]
    rows = []
    pred_rows = []
    for s_i, sym in enumerate(syms):
        px = 10.0 + s_i
        for d_i, d in enumerate(dates):
            # +2% daily gain (avoids Main 5% ST limit-block in at_limit())
            prev_c = px
            op = px * 1.005
            cl = px * 1.02
            rows.append(
                {
                    "date": d,
                    "symbol": sym,
                    "day_id": d_i,
                    "open": op,
                    "high": cl * 1.01,
                    "low": op * 0.99,
                    "close": cl,
                    "factor": 1.0,
                    "vol20": 0.02,
                    "size_proxy": 5e7,
                    "amount": 5e7,
                    "prev_close": prev_c,
                    "suspect_action": False,
                }
            )
            # Flip score ordering on day 6 so symbol 0 falls to the very bottom!
            if d_i < 6:
                score = float(n_syms - s_i)
            else:
                score = -100.0 if s_i == 0 else float(n_syms - s_i)
            pred_rows.append({"date": d, "symbol": sym, "prediction": score})
            px = cl
    return pl.DataFrame(rows), pl.DataFrame(pred_rows)


def test_percentile_loser_exit_and_backfill_mechanics() -> None:
    panel, pred = _make_synthetic_market(n_days=16, n_syms=10)
    prepared = prepare_market(panel)
    # M=3, q=0.20 -> bottom 20% = rank > 8 out of 10 (i.e. ranks 9, 10 exit)
    pol = LoserExitPolicy(
        m=3, h=5, exit_mode="percentile", exit_q=0.20, capital=1e6, costfree=False, lots=True
    )
    d, trades, st = run_loser_exit_ledger(
        None, pred, pol, prepared=prepared, record=True, collect_review_log=True
    )
    assert len(d) == 16
    assert abs(st["max_cash_identity_error"]) < 1e-6
    assert abs(st["final_asset_pnl_identity_error"]) < 1e-5
    # On day 1 open (first review), buys top 3: 000000, 000001, 000002.
    # On day 6 open (review 2), prior signal day 5 still has 000000 at rank 1 -> retained.
    # On day 11 open (review 3), prior signal day 10 has 000000 at rank 10 (> 8) -> MUST exit!
    sells = trades[trades["event"] == "sell"]
    assert "000000.XSHE" in set(sells["symbol"].tolist())
    assert "000001.XSHE" not in set(sells["symbol"].tolist())
    assert "000002.XSHE" not in set(sells["symbol"].tolist())
    # And 000003.XSHE is backfilled past rank 3!
    buys = trades[trades["event"] == "buy"]
    assert "000003.XSHE" in set(buys["symbol"].tolist())


def test_no_exit_mode_holds_without_turnover() -> None:
    panel, pred = _make_synthetic_market(n_days=16, n_syms=10)
    prepared = prepare_market(panel)
    pol = LoserExitPolicy(m=3, h=5, exit_mode="no_exit", no_exit_halt_days=60, capital=1e6)
    d, trades, st = run_loser_exit_ledger(None, pred, pol, prepared=prepared, record=True)
    assert len(trades[trades["event"] == "sell"]) == 0
    assert len(trades[trades["event"] == "buy"]) == 3
    assert st["halted_60d_exits"] == 0
