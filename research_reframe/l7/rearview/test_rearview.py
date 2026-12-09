"""Unit tests for L7 REARVIEW (`l7/rearview`): T+1, gap-through SL, limit-down lock,
suspension/stale haircut, same-day tau ordering, trailing stop causality, no-backfill cash slots,
Amendment v0.2a (I060) exact formulas, and hard date-cap <= 2024-12-31.
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import polars as pl
import pytest

from research_reframe.common.config import assert_max_date_le_2024
from research_reframe.l7.rearview.data_prep import attach_i060_booleans, attach_i060b_booleans
from research_reframe.l7.rearview.exits import (
    LENS_EXEC_V2,
    ExecLens,
    ExitSpec,
    MarketMatrices,
    deduplicate_onsets,
    label_first_passage_for_stock,
    simulate_portfolio,
    simulate_single_trade,
)


def _make_synthetic_dates(n: int, start: dt.date = dt.date(2023, 9, 1)) -> list[dt.date]:
    out: list[dt.date] = []
    cur = start
    while len(out) < n:
        if cur.weekday() < 5:
            out.append(cur)
        cur += dt.timedelta(days=1)
    return out


def test_t1_no_day1_exit() -> None:
    """Entry on t+1 MUST NOT exit on t+1 even if intraday price crashes -9% past a -6% stop-loss."""
    dates = _make_synthetic_dates(15)
    T = len(dates)
    o = np.full(T, 10.0)
    h = np.full(T, 10.1)
    l = np.full(T, 9.9)
    c = np.full(T, 10.0)
    # Signal day = 0, Entry day = 1 (t+1): crash intraday to 9.10 (-9%), close 9.80
    o[1], h[1], l[1], c[1] = 10.0, 10.0, 9.10, 9.80
    # Day 2 (t+2) recovers to 10.20 (no stop touch on day 2..10)
    o[2:], h[2:], l[2:], c[2:] = 10.20, 10.30, 10.10, 10.25
    ref = np.roll(c, 1)
    ref[0] = 10.0

    res = simulate_single_trade(
        symbol="000001.XSHE",
        dates=dates,
        open_px=o, high_px=h, low_px=l, close_px=c,
        adj_factor=np.ones(T),
        ref_close=ref,
        vol20=np.full(T, 0.02),
        amt20=np.full(T, 5e7),
        tradable=np.ones(T, dtype=bool),
        is_st=np.zeros(T, dtype=bool),
        ipo_age=np.full(T, 500.0),
        ipo_pre_2020=True,
        signal_day=0,
        exit_spec=ExitSpec(name="SL-6", H=5, sl_pct=-0.06),
        lens=ExecLens(name="no_fee", apply_fees=False),
    )
    assert res.entered
    assert res.entry_day == 1
    assert res.exit_day == 5  # t+H = day 5 close (NOT day 1!)
    assert res.exit_reason == "time_stop"
    assert abs(res.gross_ret - 0.025) < 1e-9


def test_gap_through_stop_loss_fills_at_open() -> None:
    """When day t+2 gaps open below the -6% stop, fill MUST be min(stop, open) = open, not stop."""
    dates = _make_synthetic_dates(12)
    T = len(dates)
    o = np.full(T, 10.0)
    h = np.full(T, 10.1)
    l = np.full(T, 9.9)
    c = np.full(T, 10.0)
    # Entry on day 1 at 10.00 (SL = 9.40). Day 2 gaps open at 9.20 (above 9.00 limit-down!)
    o[2], h[2], l[2], c[2] = 9.20, 9.50, 9.15, 9.45
    ref = np.roll(c, 1)
    ref[0] = 10.0

    res = simulate_single_trade(
        symbol="000001.XSHE",
        dates=dates,
        open_px=o, high_px=h, low_px=l, close_px=c,
        adj_factor=np.ones(T),
        ref_close=ref,
        vol20=np.full(T, 0.02),
        amt20=np.full(T, 5e7),
        tradable=np.ones(T, dtype=bool),
        is_st=np.zeros(T, dtype=bool),
        ipo_age=np.full(T, 500.0),
        ipo_pre_2020=True,
        signal_day=0,
        exit_spec=ExitSpec(name="SL-6", H=10, sl_pct=-0.06),
        lens=ExecLens(name="no_fee", apply_fees=False),
    )
    assert res.entered
    assert res.exit_day == 2
    assert res.exit_reason == "sl_gap"
    assert abs(res.exit_adj_px - 9.20) < 1e-9
    assert abs(res.gross_ret - (-0.08)) < 1e-9


def test_limit_down_lock_carries_to_next_sellable_day() -> None:
    """If SL / time-stop hits at limit-down lock on day 2 and day 3, sell MUST carry to day 4 open."""
    dates = _make_synthetic_dates(12)
    T = len(dates)
    o = np.full(T, 10.0)
    h = np.full(T, 10.0)
    l = np.full(T, 10.0)
    c = np.full(T, 10.0)
    # Day 1 entry at 10.00, close 10.00.
    # Day 2 opens locked at limit-down 9.00 (-10%) -> blocked!
    o[2], h[2], l[2], c[2] = 9.00, 9.00, 9.00, 9.00
    # Day 3 opens locked at limit-down 8.10 (-10% of 9.00) -> blocked again!
    o[3], h[3], l[3], c[3] = 8.10, 8.20, 8.10, 8.10
    # Day 4 opens unlocked at 7.80 (limit-down would be 7.29) -> fills at 7.80!
    o[4], h[4], l[4], c[4] = 7.80, 8.00, 7.70, 7.90
    ref = np.roll(c, 1)
    ref[0] = 10.0

    res = simulate_single_trade(
        symbol="000001.XSHE",
        dates=dates,
        open_px=o, high_px=h, low_px=l, close_px=c,
        adj_factor=np.ones(T),
        ref_close=ref,
        vol20=np.full(T, 0.02),
        amt20=np.full(T, 5e7),
        tradable=np.ones(T, dtype=bool),
        is_st=np.zeros(T, dtype=bool),
        ipo_age=np.full(T, 500.0),
        ipo_pre_2020=True,
        signal_day=0,
        exit_spec=ExitSpec(name="SL-6", H=10, sl_pct=-0.06),
        lens=ExecLens(name="no_fee", apply_fees=False),
    )
    assert res.entered
    assert res.exit_day == 4
    assert res.exit_reason == "sl_gap_carried"
    assert abs(res.exit_adj_px - 7.80) < 1e-9


def test_suspension_hold_and_stale_60d_haircut() -> None:
    """A suspended stock is held without interpolation and written down -50% at stale_days=60."""
    dates = _make_synthetic_dates(70)
    T = len(dates)
    o = np.full(T, 10.0)
    h = np.full(T, 10.0)
    l = np.full(T, 10.0)
    c = np.full(T, 10.0)
    trad = np.ones(T, dtype=bool)
    # Halt from day 2 onward for 65 sessions
    trad[2:] = False
    ref = np.full(T, 10.0)

    res = simulate_single_trade(
        symbol="000001.XSHE",
        dates=dates,
        open_px=o, high_px=h, low_px=l, close_px=c,
        adj_factor=np.ones(T),
        ref_close=ref,
        vol20=np.full(T, 0.02),
        amt20=np.full(T, 5e7),
        tradable=trad,
        is_st=np.zeros(T, dtype=bool),
        ipo_age=np.full(T, 500.0),
        ipo_pre_2020=True,
        signal_day=0,
        exit_spec=ExitSpec(name="TimeStop", H=10),
        lens=ExecLens(name="stale60_no_fee", stale_days=60, stale_haircut=0.50, apply_fees=False),
    )
    assert res.entered
    assert res.exit_reason == "stale_haircut"
    assert res.exit_day == 61  # 60 consecutive halted days: days 2..61
    assert res.halt_days_total == 60
    assert abs(res.gross_ret - (-0.50)) < 1e-9


def test_same_day_tau_ordering_and_deduplication() -> None:
    """Same-day tau_U == tau_D MUST be strictly a non-event (0), while tau_U < tau_D is 1."""
    T = 25
    ao = np.full(T, 10.0)
    ah = np.full(T, 10.2)
    al = np.full(T, 9.8)
    trad = np.ones(T, dtype=bool)
    elig = np.zeros(T, dtype=bool)

    # Case 1 (t=0, entry t+1=1 at 10.0): day 2 hits BOTH +15% (11.5) and -5% (9.5) -> tie -> y_up=0, tie_up=1
    elig[0] = True
    ah[2] = 11.6
    al[2] = 9.4

    # Case 2 (t=5, entry t+1=6 at 10.0): day 7 hits +15% (11.6) while low stays 9.9; day 8 drops to 9.4 -> tau_U=7 < tau_D=8 -> y_up=1
    elig[5] = True
    ah[7] = 11.6
    al[7] = 9.9
    al[8] = 9.4

    # Case 3 (t=12, entry t+1=13 at 10.0): day 14 drops to 8.4 (-16%) while high stays 10.2 -> mirror down y_dn=1!
    elig[12] = True
    al[14] = 8.4
    ah[14] = 10.2

    y_up, y_dn, tie_up, _ = label_first_passage_for_stock(ao, ah, al, trad, elig, H=5, U=0.15, D=0.05)
    assert y_up[0] == 0 and tie_up[0] == 1
    assert y_up[5] == 1 and tie_up[5] == 0
    assert y_dn[12] == 1 and y_up[12] == 0

    # Onset deduplication: H=5 suppresses days [t+1..t+4]
    raw_y = np.array([0, 1, 1, 1, 0, 1, 1, 0, 0, 0, 0, 1], dtype=np.int8)
    onsets = deduplicate_onsets(raw_y, H=5)
    assert onsets.tolist() == [0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]


def test_trailing_stop_uses_strictly_prior_highs() -> None:
    """Trailing 6% stop on day d MUST use max high of [t+1..d-1], NOT day d's intraday spike."""
    dates = _make_synthetic_dates(10)
    T = len(dates)
    o = np.full(T, 10.0)
    h = np.full(T, 10.0)
    l = np.full(T, 10.0)
    c = np.full(T, 10.0)
    # Day 1 entry at 10.0, high = 10.0 -> trail on day 2 is 10.0 * 0.94 = 9.40.
    # Day 2 spikes to 11.00 intraday and pulls back to 10.10 (> 9.40, but < 11.00*0.94=10.34!).
    # Strictly causal trailing stop MUST NOT fire on day 2!
    o[2], h[2], l[2], c[2] = 10.20, 11.00, 10.10, 10.50
    # Day 3 now has prior max high = 11.00 -> trail = 10.34. Day 3 dips to 10.30 -> fires on day 3 at 10.34!
    o[3], h[3], l[3], c[3] = 10.50, 10.60, 10.30, 10.40
    ref = np.roll(c, 1)
    ref[0] = 10.0

    res = simulate_single_trade(
        symbol="000001.XSHE",
        dates=dates,
        open_px=o, high_px=h, low_px=l, close_px=c,
        adj_factor=np.ones(T),
        ref_close=ref,
        vol20=np.full(T, 0.02),
        amt20=np.full(T, 5e7),
        tradable=np.ones(T, dtype=bool),
        is_st=np.zeros(T, dtype=bool),
        ipo_age=np.full(T, 500.0),
        ipo_pre_2020=True,
        signal_day=0,
        exit_spec=ExitSpec(name="Trail-6", H=8, trail_pct=0.06),
        lens=ExecLens(name="no_fee", apply_fees=False),
    )
    assert res.entered
    assert res.exit_day == 3
    assert res.exit_reason == "trail"
    assert abs(res.exit_adj_px - (11.00 * 0.94)) < 1e-9


def test_no_backfill_ineligible_slot_stays_cash() -> None:
    """When 1 of N=2 picks is blocked at limit-up open, its 1/2 slot stays in cash (no backfill)."""
    dates = _make_synthetic_dates(10)
    T, S = len(dates), 3
    o = np.full((T, S), 10.0, dtype=np.float32)
    h = np.full((T, S), 10.0, dtype=np.float32)
    l = np.full((T, S), 10.0, dtype=np.float32)
    c = np.full((T, S), 10.0, dtype=np.float32)
    # Stock 0 is limit-up blocked at open on day 1; Stock 1 trades normally; Stock 2 is NOT picked (no backfill)
    buy_blk = np.zeros((T, S), dtype=bool)
    buy_blk[1, 0] = True
    c[1:, 1] = 10.0
    mkt = MarketMatrices(
        dates=dates,
        date_ts=[pd.Timestamp(d) for d in dates],
        symbols=["000001.XSHE", "000002.XSHE", "000003.XSHE"],
        is_bse_sym_arr=np.zeros(S, dtype=bool),
        open_px=o, high_px=h, low_px=l, close_px=c,
        adj_factor=np.ones((T, S), dtype=np.float32),
        ref_close=np.full((T, S), 10.0, dtype=np.float32),
        lim_up=np.full((T, S), 11.0, dtype=np.float32),
        lim_dn=np.full((T, S), 9.0, dtype=np.float32),
        vol20=np.full((T, S), 0.02, dtype=np.float32),
        amt20=np.full((T, S), 5e7, dtype=np.float32),
        m5_vwap=np.full((T, S), np.nan, dtype=np.float32),
        tradable=np.ones((T, S), dtype=bool),
        open_buy_blocked=buy_blk,
        open_sell_blocked=np.zeros((T, S), dtype=bool),
        near_lim_up=np.zeros((T, S), dtype=bool),
        near_lim_dn=np.zeros((T, S), dtype=bool),
    )
    # Pick [0, 1] on signal day 0 for N=2, H=2 (cohort budget = 50% of book -> 25% per slot!)
    sim = simulate_portfolio(
        mkt,
        daily_picks={0: [0, 1]},
        start_day=1,
        end_day=3,
        N_slots=2,
        exit_spec=ExitSpec(name="TS", H=2),
        lens=ExecLens(name="no_fee", apply_fees=False),
    )
    assert sim["n_attempted"] == 2
    assert sim["n_blocked_lu"] == 1
    assert sim["n_entered"] == 1
    # Exposure on day 1 must be exactly 0.25 (1 slot out of H*N = 4 slots; blocked slot stays cash!)
    assert abs(sim["exposure"][0] - 0.25) < 1e-6


def test_i060_conjunction_exact_formulas() -> None:
    """Verify Amendment v0.2a (I060) white_line, yellow_line, A, B, C exact formulas."""
    n = 140
    dates = _make_synthetic_dates(n)
    # Rising close series -> white_line > yellow_line
    close = np.linspace(10.0, 20.0, n)
    open_ = close.copy()
    low = close - 0.05
    vol = np.full(n, 1000.0)
    # Volume burst on day n-10: 3x median (>= 2x)
    vol[n - 10] = 3000.0
    # Final day n-1: quiet pullback -> vol < prev_vol, |C-O|/O < 2%, low <= white_line, close >= yellow_line
    vol[n - 1] = 800.0
    # Compute exact recursive double EMA(10) and yellow line for reference
    alpha = 2.0 / 11.0
    e1 = np.empty(n)
    e2 = np.empty(n)
    e1[0] = close[0]
    e2[0] = close[0]
    for i in range(1, n):
        e1[i] = alpha * close[i] + (1.0 - alpha) * e1[i - 1]
        e2[i] = alpha * e1[i] + (1.0 - alpha) * e2[i - 1]
    yl_last = 0.25 * (close[-14:].mean() + close[-28:].mean() + close[-57:].mean() + close[-114:].mean())
    # Pull low down to touch white_line while close stays above yellow_line and |C-O|/O < 2%
    low[n - 1] = e2[n - 1] - 0.05
    assert close[n - 1] >= yl_last

    df = pl.DataFrame({
        "symbol": ["000001.XSHE"] * n,
        "date": dates,
        "adj_open": open_,
        "adj_low": low,
        "adj_close": close,
        "adj_vol": vol,
    })
    out = attach_i060_booleans(df)
    last = out.tail(1)
    assert abs(float(last["white_line"][0]) - e2[n - 1]) < 1e-10
    assert abs(float(last["yellow_line"][0]) - yl_last) < 1e-10
    assert bool(last["i060_A"][0]) is True
    assert bool(last["i060_B"][0]) is True
    assert bool(last["i060_C"][0]) is True


def test_date_cap_assertion_rejects_2025() -> None:
    """Hard date-cap assertion MUST fail on any date > 2024-12-31."""
    bad_df = pl.DataFrame({"date": [dt.date(2024, 12, 31), dt.date(2025, 1, 2)]})
    with pytest.raises(AssertionError):
        assert_max_date_le_2024(bad_df, "test_2025_leak", "date")


def test_i060b_amendment_v02b_exact_formulas() -> None:
    """Verify Amendment v0.2b (I060b): yellow slope>=0, up-day 倍量, 天量/down-day exclusion,
    J<13, vol<=0.5*burst_vol, and signal-day exclusions (gap-up, long upper shadow, >=75% rise)."""
    n = 150
    dates = _make_synthetic_dates(n)
    # Gentle steady uptrend (+35% over 150d -> < 75% from 120d low, yellow slope > 0, white > yellow)
    close = np.linspace(10.0, 13.5, n)
    open_ = close.copy()
    high = close + 0.05
    low = close - 0.05
    vol = np.full(n, 1000.0)

    # Valid up-day 倍量 on day n-10: vol=2500 (>=2x prev 1000, <4x med60 1000), close > prev_close
    vol[n - 10] = 2500.0
    close[n - 10] = close[n - 11] + 0.30
    high[n - 10] = close[n - 10] + 0.05

    # Pullback over last 5 days so KDJ J drops < 13 while white > yellow, close >= yellow, & yellow slope >= 0
    for j in range(5, 0, -1):
        idx = n - j
        close[idx] = close[n - 6] - 0.08 * (6 - j)
        open_[idx] = close[idx] + 0.02
        high[idx] = open_[idx] + 0.02
        low[idx] = close[idx] - 0.05
        vol[idx] = 1000.0
    # Final signal day n-1: small body, low <= white, close >= yellow, vol <= 0.5*2500 = 1250
    vol[n - 1] = 1100.0
    # Ensure no gap-up & no long upper shadow
    open_[n - 1] = close[n - 1] + 0.01
    high[n - 1] = open_[n - 1] + 0.05

    df = pl.DataFrame({
        "symbol": ["000001.XSHE"] * n,
        "date": dates,
        "adj_open": open_,
        "adj_high": high,
        "adj_low": low,
        "adj_close": close,
        "adj_vol": vol,
    })
    out = attach_i060b_booleans(df).tail(1)
    assert float(out["kdj_j9"][0]) < 13.0
    assert bool(out["i060b_excl_pass"][0]) is True
    assert bool(out["i060b_A"][0]) is True
    assert bool(out["i060b_B"][0]) is True
    assert bool(out["i060b_C"][0]) is True

    # Test 1: Adding a 天量 day (>= 4x med60 = 4000) in t-20..t-1 MUST disqualify B_b!
    vol_tl = vol.copy()
    vol_tl[n - 8] = 4500.0
    out_tl = attach_i060b_booleans(df.with_columns(pl.Series("adj_vol", vol_tl))).tail(1)
    assert bool(out_tl["i060b_B"][0]) is False

    # Test 2: Adding a high-volume down day (vol >= 2x prev, close < prev_close) MUST disqualify B_b!
    vol_dn = vol.copy()
    close_dn = close.copy()
    vol_dn[n - 7] = 2200.0
    close_dn[n - 7] = close_dn[n - 8] - 0.20
    out_dn = attach_i060b_booleans(
        df.with_columns(pl.Series("adj_vol", vol_dn), pl.Series("adj_close", close_dn))
    ).tail(1)
    assert bool(out_dn["i060b_B"][0]) is False

    # Test 3: Gap-up on signal day MUST fail i060b_excl_pass!
    open_gap = open_.copy()
    open_gap[n - 1] = high[n - 2] + 0.10
    out_gap = attach_i060b_booleans(df.with_columns(pl.Series("adj_open", open_gap))).tail(1)
    assert bool(out_gap["i060b_excl_pass"][0]) is False

    # Test 4: Long upper shadow (>= 3%) on signal day MUST fail i060b_excl_pass!
    high_sh = high.copy()
    high_sh[n - 1] = open_[n - 1] + 0.04 * close[n - 1]
    out_sh = attach_i060b_booleans(df.with_columns(pl.Series("adj_high", high_sh))).tail(1)
    assert bool(out_sh["i060b_excl_pass"][0]) is False
