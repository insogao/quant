"""Unit tests for L7 S5 Module O (`l7/o`) opening-window confirmation & R-dip."""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import polars as pl

from research_reframe.decision_v3 import compute_buy_value, compute_fees
from research_reframe.l7.o.data import FILL_MIN, SIGNAL_MIN, compute_pit_rdip_levels, is_b_share_expr
from research_reframe.l7.o.sim import p0_buy_value, p0_tick_fee


def test_p0_tick_fee_and_buy_value_exact_equivalence() -> None:
    for d_str in ("2022-03-15", "2023-08-27", "2023-08-28", "2024-11-10"):
        d = dt.date.fromisoformat(d_str)
        ts = pd.Timestamp(d_str)
        for sell in (False, True):
            for val, px in ((1000.0, 5.20), (15000.0, 12.34), (40000.0, 2.15)):
                ref = sum(compute_fees(val, 0.028, 3e7, sell, ts, px, "tick").values())
                got = p0_tick_fee(val, 0.028, 3e7, sell, d, px)
                assert abs(got - ref) < 1e-11, (d_str, sell, val, px, got, ref)
        for bud, px in ((5000.0, 8.5), (25000.0, 15.0)):
            ref_b = compute_buy_value(bud, 0.025, 2e7, False, px, "tick")
            got_b = p0_buy_value(bud, 0.025, 2e7, px)
            assert abs(got_b - ref_b) < 1e-10, (got_b, ref_b)


def test_b_share_filter_and_minute_causality() -> None:
    df = pl.DataFrame({"symbol": ["200002.XSHE", "900901.XSHG", "000001.XSHE", "600519.XSHG", "830799.XBSE"]})
    kept = df.filter(~is_b_share_expr("symbol"))["symbol"].to_list()
    assert kept == ["000001.XSHE", "600519.XSHG", "830799.XBSE"]

    # Signal minute must strictly precede fill minute; 09:30 (570) must NEVER be a fill/target bar
    for w in (1, 3, 5, 15, 30):
        assert SIGNAL_MIN[w] == 570 + w
        assert FILL_MIN[w] == SIGNAL_MIN[w] + 1
        assert FILL_MIN[w] > 570


def test_pit_rdip_levels_split_adjustment() -> None:
    # 12 trading days; on day 10 (index 10), 2-for-1 stock split: raw price halves 20 -> 10, factor doubles 1.0 -> 2.0
    dates = [dt.date(2022, 1, 4) + dt.timedelta(days=i) for i in range(12)]
    rows = []
    for i, d in enumerate(dates):
        fac = 2.0 if i >= 10 else 1.0
        px = 10.0 if i >= 10 else 20.0
        prev_c = 20.0 if i <= 10 else 10.0
        rows.append(
            {
                "symbol": "000001.XSHE",
                "date": d,
                "close": px,
                "prev_close": prev_c,
                "volume": 1000.0,
                "amount": px * 1000.0,
                "factor": fac,
            }
        )
    out = compute_pit_rdip_levels(pl.DataFrame(rows)).sort("date")
    # On split morning (day 10): yesterday's MA5/MA10/VWAP in adjusted units was 20.0; divided by factor=2.0 -> 10.0!
    assert abs(float(out["L_ma5"][10]) - 10.0) < 1e-5
    assert abs(float(out["L_ma10"][10]) - 10.0) < 1e-5
    assert abs(float(out["L_vwap"][10]) - 10.0) < 1e-5
    # ref_close on split morning also adjusts 20.0 * 1.0 / 2.0 -> 10.0!
    assert abs(float(out["ref_close"][10]) - 10.0) < 1e-5
