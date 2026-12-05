"""Unit tests for DR8 minute lead-lag census mechanics."""
from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl

from research_reframe.l7.dr.DR8.run_dr8 import (
    N_BARS_PER_DAY,
    aggregate_1m_to_5m_returns,
    build_within_session_lag_indices,
    c3_residualize_month,
    evaluate_month_transition,
    exact_pairwise_lag_corr,
)


def test_aggregate_1m_to_5m_excludes_auction_and_lunch() -> None:
    d = dt.date(2020, 1, 2)
    rows = []
    # Include auction 570, morning 571..690, lunch gap, afternoon 781..895, closing 896..900
    for m in [570] + list(range(571, 691)) + list(range(781, 901)):
        # Huge jump on auction 570 and across lunch 690->781 that must NOT enter returns
        if m == 570:
            op, cl = 10.0, 20.0
        elif m <= 690:
            op = 100.0 + (m - 571) * 0.01
            cl = op + 0.01
        elif m <= 895:
            # 50% jump across lunch break!
            op = 150.0 + (m - 781) * 0.01
            cl = op + 0.01
        else:
            op, cl = 300.0, 400.0
        rows.append(
            {
                "symbol": "000001.XSHE",
                "date": d,
                "minute": m,
                "open": op,
                "close": cl,
                "volume": 1000.0,
                "amount": 100000.0,
            }
        )
    df = pl.DataFrame(rows)
    bars = aggregate_1m_to_5m_returns(df)
    assert len(bars) == N_BARS_PER_DAY  # 24 morning + 23 afternoon = 47
    assert bars["bar_id"].min() == 0
    assert bars["bar_id"].max() == 46
    # All returns must be small positive (~0.0005), NEVER reflecting the 2x auction or 50% lunch jump
    rets = bars["ret_5m"].to_numpy()
    assert np.all(np.isfinite(rets))
    assert float(np.max(np.abs(rets))) < 0.01


def test_aggregate_1m_does_not_interpolate_missing_bar() -> None:
    d = dt.date(2020, 1, 2)
    rows = []
    # Drop minutes 576..580 (bar_id=1 missing)
    for m in range(571, 591):
        if 576 <= m <= 580:
            continue
        rows.append(
            {
                "symbol": "000001.XSHE",
                "date": d,
                "minute": m,
                "open": 10.0,
                "close": 10.1,
                "volume": 100.0,
                "amount": 1000.0,
            }
        )
    bars = aggregate_1m_to_5m_returns(pl.DataFrame(rows)).sort("bar_id")
    # bar_id=0 valid, bar_id=1 absent, bar_id=2 MUST have null return because bar_id=1 is missing!
    b2 = bars.filter(pl.col("bar_id") == 2)["ret_5m"][0]
    assert b2 is None


def test_within_session_lag_indices_never_cross_lunch_or_overnight() -> None:
    idx_t, idx_tp1 = build_within_session_lag_indices(n_days=3, max_lag=1)
    assert len(idx_t) == 3 * (23 + 22)
    for a, b in zip(idx_t, idx_tp1):
        assert b == a + 1
        assert (a // N_BARS_PER_DAY) == (b // N_BARS_PER_DAY)
        ba = a % N_BARS_PER_DAY
        bb = b % N_BARS_PER_DAY
        assert not (ba == 23 and bb == 24)


def test_c3_and_persistence_null_calibration() -> None:
    rng = np.random.default_rng(42)
    n_days = 15
    T = n_days * N_BARS_PER_DAY
    N = 60
    R1 = rng.normal(0.0, 0.005, size=(T, N))
    R2 = rng.normal(0.0, 0.005, size=(T, N))
    syms = [f"000{i:03d}.XSHE" for i in range(N)]
    sw = [f"SW{i % 5}" for i in range(N)]
    meta = {s: {"size_proxy": float(1e7 + i * 1e5), "sw_l1": sw[i], "is_bse": False} for i, s in enumerate(syms)}

    c3_1 = c3_residualize_month(R1, sw, n_days)
    c3_2 = c3_residualize_month(R2, sw, n_days)
    idx_t, idx_tp1 = build_within_session_lag_indices(n_days, max_lag=1)
    corr1, _ = exact_pairwise_lag_corr(c3_1["E_c3"][idx_t], c3_1["E_c3"][idx_tp1], min_obs=100)

    res = evaluate_month_transition(
        corr1, syms, meta, c3_2["E_c3"], idx_t, idx_tp1, syms,
        top_pct=0.05, n_null=30, min_obs=100, rng=rng,
    )
    assert res is not None
    # Under i.i.d. noise, top-5% same-sign overlap should be near 2.5% (within generous finite-sample band)
    assert abs(float(res["null_overlaps"].mean()) - 0.025) < 0.02
    assert abs(res["obs_signed_corr_next"]) < 0.05
