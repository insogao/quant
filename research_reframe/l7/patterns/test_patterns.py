"""Unit tests for E070 PATTERN-EVENTS (§3 requirements)."""
from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl
import pytest

from research_reframe.common.paths import quant_root
from research_reframe.l7.patterns.first_red import (
    compute_purged_follow_through_rate,
    compute_tdx_brick_original_1d,
    compute_tdx_brick_simplified_2d,
    detect_brick_states_2d,
    holm_adjust,
)
from research_reframe.l7.patterns.vwap_support import (
    DIST_GRID,
    build_distance_grid_below_open,
    evaluate_touch_on_1m_bars,
    ex_div_adjust_prev_to_today,
    is_confounder_isolated,
)


def test_tdx_brick_original_equals_simplified_lt_1e9_and_real_stock_3dates() -> None:
    """§2 & §3: Step-by-step TDX (禽1A..禽6A) matches simplified formula to < 1e-9 on synthetic & real stock."""
    rng = np.random.default_rng(42)
    T = 200
    c = 10.0 * np.exp(np.cumsum(rng.normal(0.0, 0.025, size=T)))
    h = c * (1.0 + rng.uniform(0.0, 0.03, size=T))
    l = c * (1.0 - rng.uniform(0.0, 0.03, size=T))
    # Force a flat-range day (HHV == LLV) to verify K carries previous value
    h[40:44] = 12.0
    l[40:44] = 12.0
    c[40:44] = 12.0

    b_orig = compute_tdx_brick_original_1d(h, l, c)
    b_simp = compute_tdx_brick_simplified_2d(h[:, None], l[:, None], c[:, None])[:, 0]
    ok = np.isfinite(b_orig) & np.isfinite(b_simp)
    assert ok.sum() > 180
    assert float(np.max(np.abs(b_orig[ok] - b_simp[ok]))) < 1e-9

    # Real stock spot-check (000001.XSHE on 2015.parquet, 3 dates)
    p1d = quant_root() / "datahub" / "stock" / "1d" / "2015.parquet"
    if p1d.exists():
        df = (
            pl.scan_parquet(p1d)
            .filter(pl.col("symbol") == "000001.XSHE")
            .sort("ts")
            .collect()
        )
        hr = df["high"].to_numpy()
        lr = df["low"].to_numpy()
        cr = df["close"].to_numpy()
        bo = compute_tdx_brick_original_1d(hr, lr, cr)
        bs = compute_tdx_brick_simplified_2d(hr[:, None], lr[:, None], cr[:, None])[:, 0]
        ok_r = np.isfinite(bo) & np.isfinite(bs)
        assert ok_r.sum() > 200
        assert float(np.max(np.abs(bo[ok_r] - bs[ok_r]))) < 1e-9
        # Check 3 specific dates are finite and >= 0
        for idx in (30, 100, 200):
            assert np.isfinite(bs[idx]) and bs[idx] >= 0.0


def test_brick_append_invariance_and_zero_brick_skip() -> None:
    """§2 & §3: Brick & first-red events are append-invariant, and brick==0 days do not break green streaks."""
    rng = np.random.default_rng(7)
    T, S = 120, 5
    c = 10.0 * np.exp(np.cumsum(rng.normal(0.0, 0.02, size=(T, S)), axis=0))
    h = c * 1.02
    l = c * 0.98
    b_short = compute_tdx_brick_simplified_2d(h[:80], l[:80], c[:80])
    b_long = compute_tdx_brick_simplified_2d(h, l, c)
    ok = np.isfinite(b_short)
    assert np.allclose(b_short[ok], b_long[:80][ok], atol=0.0)

    st_s = detect_brick_states_2d(b_short)
    st_l = detect_brick_states_2d(b_long)
    assert np.array_equal(st_s["first_red_event"], st_l["first_red_event"][:80])

    # Explicit zero-brick test: 10 -> 8 (G1) -> 6 (G2) -> 0 (skipped!) -> 9 (Red after 2 greens -> first_red!)
    b_seq = np.array([[10.0], [8.0], [6.0], [0.0], [9.0]], dtype=np.float64)
    st = detect_brick_states_2d(b_seq)
    assert not st["is_red"][3, 0] and not st["is_green"][3, 0]
    assert st["first_red_event"][4, 0]
    assert st["prior_green_streak"][4, 0] == 2


def test_purged_follow_through_rate_strictly_s_plus_6_le_t() -> None:
    """§2 & §3: Poisoning outcomes of events with s + 6 > t must NOT alter follow-through rate at day t."""
    T, S = 30, 3
    ev = np.zeros((T, S), dtype=bool)
    ev[2, 0] = True   # realizes at 2+6 = 8 <= 10 (visible at t=10)
    ev[5, 0] = True   # realizes at 5+6 = 11 > 10 (MUST NOT be visible at t=10!)
    ev[10, 0] = True  # query day t=10

    y_clean = np.zeros((T, S), dtype=np.float64)
    y_clean[2, 0] = 0.05
    y_clean[5, 0] = 0.05

    y_pois = y_clean.copy()
    y_pois[5, 0] = -0.50  # flip sign of s=5 (realizes at t=11 > 10)

    r_clean = compute_purged_follow_through_rate(ev, y_clean, purge_lag=6)
    r_pois = compute_purged_follow_through_rate(ev, y_pois, purge_lag=6)
    assert r_clean[10, 0] == r_pois[10, 0], "Follow-through rate leaked event with s+6 > t!"


def test_vwap_distance_grid_below_open_ex_div_and_m_plus_1_start() -> None:
    """§1 & §3: Distance grid only keeps levels < open; ex-div adjusts by f_{t-1}/f_t; outcome starts at m+1."""
    # Ex-div: yesterday VWAP = 20.0, 2-for-1 split today (f_{t-1}=1.0, f_t=2.0) -> today's basis = 10.0
    v_adj = ex_div_adjust_prev_to_today(20.0, 1.0, 2.0)
    assert abs(v_adj - 10.0) < 1e-12

    # Distance grid with vwap=10.0, atr=0.40, open=10.15 -> d=+0.5 (10.20) >= 10.15 MUST be NaN!
    lvls = build_distance_grid_below_open(10.0, 0.40, open_today=10.15)
    assert len(lvls) == len(DIST_GRID)
    for d, lv in zip(DIST_GRID, lvls):
        if 10.0 + d * 0.40 < 10.15:
            assert np.isfinite(lv) and lv < 10.15
        else:
            assert np.isnan(lv)

    # Confounder isolation
    assert not is_confounder_isolated(10.00, 10.50, 0.40)  # 10.00 is exact round number (dist 0 < 0.04)
    assert not is_confounder_isolated(10.12, 10.15, 0.40)  # |close-vwap| = 0.03 < 0.10
    assert is_confounder_isolated(10.12, 10.30, 0.40)      # dist to 10.0 is 0.12 >= 0.04, |c-v|=0.18 >= 0.10

    # Outcome starts strictly at m+1: bar m=2 touches level=9.90 AND has huge high=12.0 inside bar m=2;
    # bar m+1=3 opens at 9.95 and drops to 9.50 -> ternary MUST be -1 (not fooled by bar m=2's high=12.0!).
    op = np.array([10.10, 10.05, 10.00, 9.95, 9.80, 9.60, 9.50])
    hi = np.array([10.15, 10.10, 12.00, 9.96, 9.82, 9.62, 9.55])
    lo = np.array([10.02, 10.00,  9.88, 9.75, 9.60, 9.40, 9.45])
    pr, t30 = evaluate_touch_on_1m_bars(op, hi, lo, np.array([9.90]), next_day_open_adj_to_t=10.00, atr_intra=0.20)
    assert abs(pr[0] - (10.00 / 9.95 - 1.0)) < 1e-12
    assert t30[0] == -1.0

    # Holm m=3 check
    ha = holm_adjust({"A": 0.01, "B1": 0.04, "B2": 0.20})
    assert ha["A"] == 0.03 and ha["B1"] == 0.08 and ha["B2"] == 0.20


def test_b3_1455_brick_causality_and_t1_swing_exit_cap60() -> None:
    """Amendment B3: 14:55 brick uses strictly EOD 0..t-1 + 14:55 day t (no 14:56-15:00 leak);
    swing exit respects T+1 (x >= t+1), 60-day forced cap, and user fee deduction."""
    from research_reframe.l7.patterns.study_b3_swing import compute_1455_brick_and_states, simulate_swing_trades

    rng = np.random.default_rng(19)
    T, S = 80, 2
    cl = 10.0 * np.exp(np.cumsum(rng.normal(0.0, 0.02, size=(T, S)), axis=0))
    hi, lo = cl * 1.02, cl * 0.98
    hi1455, lo1455, px1455 = hi.copy(), lo.copy(), cl.copy()

    bs1 = compute_1455_brick_and_states(hi, lo, cl, hi1455, lo1455, px1455)
    # Poison day 40 EOD close/high/low (14:56-15:00) -> day 40's 14:55 brick MUST be bit-identical!
    cl_p, hi_p, lo_p = cl.copy(), hi.copy(), lo.copy()
    cl_p[40:] *= 3.0
    hi_p[40:] *= 3.0
    lo_p[40:] *= 3.0
    bs2 = compute_1455_brick_and_states(hi_p, lo_p, cl_p, hi1455, lo1455, px1455)
    assert np.allclose(bs1["brick_1455"][40], bs2["brick_1455"][40], atol=0.0)

    # Swing simulator: T+1 enforced even if day t is green; forced exit at day t+60 when no green brick occurs
    dates = [dt.date(2024, 1, 2) + dt.timedelta(days=i) for i in range(75)]
    px = np.full((75, 2), 10.0)
    px[65, 1] = 12.0  # stock 1 rises to 12.0 at forced exit day 5+60=65
    is_grn = np.zeros((75, 2), dtype=bool)
    is_grn[5, 0] = True   # day t itself is green -> T+1 must NOT exit on day 5!
    is_grn[8, 0] = True   # first green x >= t+1 is day 8 -> hold_days = 3
    # stock 1 never turns green -> forced exit at day 65 (hold_days = 60)
    sw = simulate_swing_trades(
        np.array([5, 5]), np.array([0, 1]),
        dates=dates, entry_px_adj=px, exit_px_adj=px, hi_adj=px * 1.05, lo_adj=px * 0.95,
        is_green_exit=is_grn, tradable=np.ones((75, 2), dtype=bool), exit_blocked_dn=np.zeros((75, 2), dtype=bool),
    )
    assert sw["hold_days"][0] == 3.0 and (not sw["forced60"][0]) and sw["r_net"][0] < 0.0  # flat price minus user fees < 0
    assert sw["hold_days"][1] == 60.0 and sw["forced60"][1] and sw["r_net"][1] > 0.19


def test_b4_state_strict_t_minus_1_causality_and_append_invariance() -> None:
    """Amendment B4: P_low, Acc, Non-Downtrend, and state_b4 at row t depend strictly on <= t-1."""
    from research_reframe.l7.patterns.study_b4_state import compute_b4_states_2d

    rng = np.random.default_rng(20261211)
    T, S = 320, 4
    cl = 10.0 * np.exp(np.cumsum(rng.normal(0.0, 0.015, size=(T, S)), axis=0))
    hi = cl * 1.015
    lo = cl * 0.985
    am = rng.uniform(1e7, 5e7, size=(T, S))

    # Construct a clean Acc & Non-Downtrend state on stock 0 at day t=280:
    # Earlier high at 20.0 (day 100), then drift up gently around 10.0..10.4 with tight 10d range <= 8% and high volume
    cl[:, 0] = 10.0
    cl[80:110, 0] = 20.0
    cl[180:280, 0] = np.linspace(9.8, 10.2, 100)  # MA60 rising -> Non-Downtrend
    hi[:, 0] = cl[:, 0] * 1.01
    lo[:, 0] = cl[:, 0] * 0.99
    am[:, 0] = 1e7
    am[270:280, 0] = 2.0e7  # 5d avg = 2x med60, >= 3 days > med60

    st1 = compute_b4_states_2d(hi, lo, cl, am)
    assert st1["P_low"][280, 0]
    assert st1["Acc"][280, 0]
    assert st1["non_downtrend"][280, 0]
    assert st1["state_b4"][280, 0]

    # Poison day 280 and all future bars -> row 280 of P_low, Acc, non_downtrend, state_b4 MUST be identical!
    cl_p, hi_p, lo_p, am_p = cl.copy(), hi.copy(), lo.copy(), am.copy()
    cl_p[280:] *= 5.0
    hi_p[280:] *= 5.0
    lo_p[280:] *= 0.2
    am_p[280:] *= 0.01
    st2 = compute_b4_states_2d(hi_p, lo_p, cl_p, am_p)
    for key in ("P_low", "Acc", "non_downtrend", "state_b4"):
        assert np.array_equal(st1[key][:281], st2[key][:281]), f"{key} leaked day t or future!"

    # Append-invariance on prefix [:290]
    st_short = compute_b4_states_2d(hi[:290], lo[:290], cl[:290], am[:290])
    for key in ("P_low", "Acc", "non_downtrend", "state_b4", "top_high_vol"):
        assert np.array_equal(st_short[key], st1[key][:290]), f"{key} failed append-invariance!"


def test_b5_personality_strict_exit_le_t_minus_1_and_shrinkage() -> None:
    """Amendment B5: Only swings with exit_t <= t-1 enter L5/R5/W5 & market prior; exact n/(n+5) shrinkage."""
    from research_reframe.l7.patterns.study_b5_personality import compute_b5_personality_features

    # Stock 0:
    #   swing 0: entry t=2, hold=4 -> exit_t = 6 (completed before t=10!)
    #   swing 1: entry t=7, hold=3 -> exit_t = 10 (NOT <= 9, MUST NOT enter day t=10!)
    #   swing 2: entry t=10 (query day!)
    # Stock 1:
    #   swing 3: entry t=1, hold=2 -> exit_t = 3 (completed before t=10 -> enters market prior!)
    ts_ev = np.array([2, 7, 10, 1], dtype=np.int32)
    ss_ev = np.array([0, 0, 0, 1], dtype=np.int32)
    hd = np.array([4.0, 3.0, 2.0, 2.0], dtype=np.float64)
    rn = np.array([0.10, -0.50, 0.01, 0.02], dtype=np.float64)

    f1 = compute_b5_personality_features(ts_ev, ss_ev, hd, rn, T=20, S=2)
    # At t=10 (idx=2): only swing 0 (stock 0, hd=4, rn=0.10, ge3=1) and swing 3 (stock 1, hd=2, rn=0.02, ge3=0) exited <= 9!
    assert f1["n_hist"][0] == 0 and np.isnan(f1["L5"][0])
    assert f1["n_hist"][2] == 1
    mu_l = (4.0 + 2.0) / 2.0  # 3.0
    mu_r = (0.10 + 0.02) / 2.0  # 0.06
    mu_w = (1.0 + 0.0) / 2.0  # 0.5
    w = 1.0 / (1.0 + 5.0)
    assert abs(f1["L5"][2] - (w * 4.0 + (1.0 - w) * mu_l)) < 1e-12
    assert abs(f1["R5"][2] - (w * 0.10 + (1.0 - w) * mu_r)) < 1e-12
    assert abs(f1["W5"][2] - (w * 1.0 + (1.0 - w) * mu_w)) < 1e-12

    # Poison swing 1 (exit_t=10, NOT <= 9) -> day t=10 (idx=2) MUST be completely unaffected!
    rn_p = rn.copy()
    rn_p[1] = 999.0
    f2 = compute_b5_personality_features(ts_ev, ss_ev, hd, rn_p, T=20, S=2)
    assert f1["R5"][2] == f2["R5"][2], "B5 leaked swing with exit_t == t!"


def test_b6_level_strict_causality_and_fixed_buckets() -> None:
    """Amendment B6: V0/V0_pct use strictly <= t-1 EOD brick; V1/V1_pct use 14:55 brick; fixed V0 buckets exact."""
    from research_reframe.l7.patterns.study_b6_level import assign_v0_fixed_buckets, compute_b6_level_matrices

    rng = np.random.default_rng(77)
    T, S = 30, 25
    b_eod = rng.uniform(5.0, 120.0, size=(T, S))
    b_eod[10, 0] = 0.0  # zero brick skipped!
    b_1455 = b_eod + rng.uniform(-5.0, 10.0, size=(T, S))
    elig = np.ones((T, S), dtype=bool)

    m1 = compute_b6_level_matrices(b_eod, b_1455, elig)
    # Day 11 stock 0 had brick==0 on day 10 -> V0[11, 0] MUST equal b_eod[9, 0] (last non-zero)!
    assert m1["V0"][11, 0] == b_eod[9, 0]
    assert abs(m1["height_1455"][11, 0] - (b_1455[11, 0] - b_eod[9, 0])) < 1e-12

    # Poison EOD day 11 onward -> V0[11] & V0_pct[11] MUST be bit-identical!
    b_eod_p = b_eod.copy()
    b_eod_p[11:] = 999.0
    m2 = compute_b6_level_matrices(b_eod_p, b_1455, elig)
    assert np.array_equal(m1["V0"][:12], m2["V0"][:12], equal_nan=True)
    assert np.array_equal(m1["V0_pct"][:12], m2["V0_pct"][:12], equal_nan=True)

    # Fixed V0 bucket boundaries: [0,20), [20,50), [50,100), >=100
    bk = assign_v0_fixed_buckets(np.array([0.0, 19.99, 20.0, 49.99, 50.0, 99.99, 100.0, 150.0, np.nan]))
    assert bk.tolist() == [0, 0, 1, 1, 2, 2, 3, 3, -1]


def test_a2_vwap_sr_touch_confirmation_and_causality() -> None:
    """Amendment A2: First-touch Support/Resistance, strict m+1..m+N Hold/Break/Undecided, and conf-close returns."""
    from research_reframe.l7.patterns.study_a2_vwap_sr import evaluate_a2_batch

    # 3 synthetic stock-days, 20 bars each, ref = 10.0, test d=0.0 only
    G, B = 3, 20
    close = np.full((G, B), 10.5)
    high = np.full((G, B), 10.6)
    low = np.full((G, B), 10.4)

    # Stock-day 0 (Support Hold): bar 5 touches low=9.95 <= 10.0 (bar 4 close=10.5 > 10.0); bars 6..10 close at 10.2 > 10.0
    low[0, 5] = 9.95
    close[0, 6:11] = 10.2
    # Stock-day 1 (Support Break): bar 5 touches low=9.95; bars 6..10 stay below 10.0 (close=9.8, high=9.9)
    low[1, 5] = 9.95
    close[1, 6:] = 9.8
    high[1, 6:] = 9.9
    low[1, 6:] = 9.7
    # Stock-day 2 (Resistance Hold): starts below at 9.5, bar 5 touches high=10.05 >= 10.0; bars 6..10 close at 9.6 < 10.0
    close[2, :] = 9.5
    high[2, :] = 9.6
    low[2, :] = 9.4
    high[2, 5] = 10.05
    close[2, 6:11] = 9.6

    cl_prev = np.hstack([np.full((G, 1), np.nan), close[:, :-1]])
    ref = np.full((G, 1), 10.0)
    valid = np.ones((G, B), dtype=bool)
    valid[:, 0] = False
    n_bars = np.full(G, B, dtype=np.int32)
    eod = np.array([10.71, 9.31, 9.12])
    nxt = np.array([10.812, 9.212, 9.024])
    ti = np.array([0, 0, 0], dtype=np.int32)

    res = evaluate_a2_batch(
        high, low, close, cl_prev, ref, valid, n_bars, eod, nxt, ti,
        T=1, d_grid=(0.0,), n_list=(5, 15),
    )
    # Support N=5: 2 events (sd 0 Hold, sd 1 Break); N=15 excluded since 5 + 15 = 20 >= n_bars=20!
    assert res["cnt"][0, 0, 0, 0] == 2
    assert res["hold_cnt"][0, 0, 0, 0] == 1
    assert res["brk_cnt"][0, 0, 0, 0] == 1
    assert res["cnt"][0, 1, 0, 0] == 0  # m+15 == 20 not < 20!
    # Check exact post-conf EOD return for sd 0 Hold: eod / close[0, 10] - 1 = 10.71 / 10.2 - 1 = +0.05
    assert abs(res["hold_reod_sum"][0, 0, 0, 0] - (10.71 / 10.2 - 1.0)) < 1e-12
    # Resistance N=5: 1 event (sd 2 Hold), EOD return = 9.12 / 9.6 - 1 = -0.05
    assert res["cnt"][1, 0, 0, 0] == 1 and res["hold_cnt"][1, 0, 0, 0] == 1
    assert abs(res["hold_reod_sum"][1, 0, 0, 0] - (9.12 / 9.6 - 1.0)) < 1e-12
