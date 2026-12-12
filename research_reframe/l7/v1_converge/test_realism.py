"""Unit tests for Action 6 (auction limit rules in exec_v2) and Action 7 (CH-4 transparent rule causality)."""
from __future__ import annotations

import datetime as dt
from dataclasses import replace

import numpy as np
import pandas as pd

from research_reframe.common.exec_v2 import EXEC_V2_USER_CANONICAL, run_exec_v2_ledger
from research_reframe.common.ledger import LoserExitPolicy
from research_reframe.l7.v1_converge.study_realism import build_ch4_transparent_signals


def _make_tiny_prepared(n_days: int = 12, n_syms: int = 5):
    dates = pd.date_range("2024-01-02", periods=n_days, freq="B")
    sid = {f"00000{k}.XSHE": k for k in range(n_syms)}
    op = np.full((n_days, n_syms), 10.0, dtype=np.float64)
    cl = np.full((n_days, n_syms), 10.0, dtype=np.float64)
    hi = np.full((n_days, n_syms), 10.2, dtype=np.float64)
    lo = np.full((n_days, n_syms), 9.8, dtype=np.float64)
    am = np.full((n_days, n_syms), 1e8, dtype=np.float64)
    fac = np.ones((n_days, n_syms), dtype=np.float64)
    vol = np.full((n_days, n_syms), 0.02, dtype=np.float64)
    sp = np.full((n_days, n_syms), 1e8, dtype=np.float64)
    susp = np.zeros((n_days, n_syms), dtype=np.int8)
    ref_cl = np.full((n_days, n_syms), 10.0, dtype=np.float64)
    a = dict(open=op, close=cl, reference_close=ref_cl, high=hi, low=lo, amount=am, factor=fac, vol20=vol, size_proxy=sp, suspect_action=susp)
    return (dates, sid, a)


def test_action6_buy_limit_unfilled_stays_cash_and_no_cascade() -> None:
    """If rank-1 opens +4% above prev_close with buy_limit=+2%, it is missed, does NOT cascade to rank-3, and stays cash."""
    prep = _make_tiny_prepared(n_days=10, n_syms=5)
    dates, _sid, a = prep
    # On day 1 (first rebalance), stock 0 opens at 10.40 (+4% above prev_close=10.0), stock 1 opens at 10.10 (+1%)
    a["open"][1, 0] = 10.40
    a["high"][1, 0] = 10.50
    a["open"][1, 1] = 10.10

    signals = {ts: [0, 1, 2, 3, 4] for ts in dates}
    pol = LoserExitPolicy(m=2, h=5, exit_mode="percentile", exit_q=0.30, capital=100_000.0, lots=True)
    cfg = replace(EXEC_V2_USER_CANONICAL, st_source="legacy_st_proxy", buy_limit_above_prev_close=0.02)
    df, st = run_exec_v2_ledger(prep, signals, {}, pol, cfg=cfg, max_allowed_date=dt.date(2024, 12, 31))
    assert st["max_identity"] < 1e-5
    # On day 1, 2 slots submitted: stock 0 missed (+4% > +2%), stock 1 filled (+1% <= +2%), NO cascade to stock 2!
    assert df.loc[1, "positions"] == 1
    assert df.loc[1, "cash_frac"] > 0.45
    assert st["auction_limit_buy_misses"] >= 1
    assert any((ti == 1 and si == 0 and (not filled) and missed) for ti, si, filled, missed in st["auction_buy_events"])


def test_action6_sell_limit_unfilled_retries_next_day() -> None:
    """If a due exit opens -4% below prev_close with sell_limit=-3%, sell is unfilled and retries next day."""
    prep = _make_tiny_prepared(n_days=10, n_syms=4)
    dates, _sid, a = prep
    # Hold stock 0 from day 1; on day 6 (due=1+5=6), drop stock 0 out of ranking and open -4% below prev_close
    a["open"][6, 0] = 9.60
    a["low"][6, 0] = 9.55
    a["close"][6, 0] = 9.80
    # On day 7, opens flat at 9.80 -> sell limit 9.80*(1-0.03)=9.506 -> fills!
    a["open"][7, 0] = 9.80

    signals = {}
    for ti, ts in enumerate(dates):
        signals[ts] = [0, 1, 2, 3] if ti < 5 else [2, 3, 1, 0]  # stock 0 falls to bottom on day 5 signal -> exit on day 6
    pol = LoserExitPolicy(m=1, h=5, exit_mode="percentile", exit_q=0.50, capital=100_000.0, lots=True)
    cfg = replace(EXEC_V2_USER_CANONICAL, st_source="legacy_st_proxy", sell_limit_below_prev_close=0.03)
    df, st = run_exec_v2_ledger(prep, signals, {}, pol, cfg=cfg, max_allowed_date=dt.date(2024, 12, 31))
    assert st["max_identity"] < 1e-5
    assert st["auction_limit_sell_misses"] >= 1
    assert st["auction_limit_sell_filled"] >= 1
    # Day 6 sell missed -> still holding stock 0; Day 7 sell filled -> position sold
    assert df.loc[6, "sells"] == 0
    assert df.loc[7, "sells"] == 1


def test_action7_ch4_transparent_signals_append_invariant() -> None:
    """Appending/poisoning future days must not change CH-4 transparent signals on earlier dates."""
    rng = np.random.default_rng(7)
    n_days, n_syms = 40, 40
    dates = pd.date_range("2024-01-02", periods=n_days, freq="B")
    sid = {f"{k:06d}.XSHE": k for k in range(n_syms)}
    cl = 10.0 * np.exp(np.cumsum(rng.normal(0.0, 0.02, size=(n_days, n_syms)), axis=0))
    a = dict(
        open=cl, close=cl, high=cl * 1.01, low=cl * 0.99,
        amount=rng.lognormal(17.0, 1.0, size=(n_days, n_syms)),
        factor=np.ones((n_days, n_syms), dtype=np.float64),
        vol20=np.full((n_days, n_syms), 0.02, dtype=np.float64),
        size_proxy=np.full((n_days, n_syms), 1e8, dtype=np.float64),
        suspect_action=np.zeros((n_days, n_syms), dtype=np.int8),
    )
    pit_mcap = rng.lognormal(21.0, 1.0, size=(n_days, n_syms))
    elig = {ts.date(): set(range(n_syms)) for ts in dates}

    s_full = build_ch4_transparent_signals((dates, sid, a), elig, pit_mcap)
    # Poison the last 10 days
    a_p = {k: v.copy() for k, v in a.items()}
    a_p["close"][30:] *= 100.0
    a_p["amount"][30:] *= 1000.0
    pit_p = pit_mcap.copy()
    pit_p[30:] *= 50.0
    s_pois = build_ch4_transparent_signals((dates, sid, a_p), elig, pit_p)

    for ts in dates[:30]:
        assert s_full.get(ts) == s_pois.get(ts)
    assert len(s_full[dates[25]]) == n_syms
