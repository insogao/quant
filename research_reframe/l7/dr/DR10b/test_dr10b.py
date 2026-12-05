"""Unit tests for DR10b: limit prices, 1m E1/E2/E3 event detector, within-session CAR, day-clustered SE."""
from __future__ import annotations

import datetime as dt
import math
import numpy as np

from research_reframe.decision_v2 import at_limit
from research_reframe.l7.dr.DR10b.run_dr10b import (
    N_BARS_1M_DAY,
    N_MORNING_1M,
    compute_limit_up_price,
    day_clustered_diff,
    day_clustered_mean,
    detect_1m_events_single_stock,
    precompute_car_matrix,
)


def test_compute_limit_up_price_matches_decision_v2_at_limit() -> None:
    cases = [
        ("600519.XSHG", dt.date(2023, 5, 10), 100.00, False, 110.00),
        ("600519.XSHG", dt.date(2023, 5, 10), 100.00, True, 105.00),
        ("300001.XSHE", dt.date(2020, 8, 21), 10.00, False, 11.00),
        ("300001.XSHE", dt.date(2020, 8, 24), 10.00, False, 12.00),
        ("688001.XSHG", dt.date(2021, 3, 1), 25.00, False, 30.00),
        ("830799.XBSE", dt.date(2023, 6, 1), 10.00, False, 13.00),
    ]
    for sym, d, ref, st_flag, exp in cases:
        p = compute_limit_up_price(sym, d, ref, st_flag)
        assert abs(p - exp) < 1e-9
        assert at_limit(sym, d, p, ref, True, "price_band")


def test_detect_1m_events_e1_e2_e3_and_yiziban() -> None:
    p_lim = 11.00
    # Case 1: Normal open (10.20), rallies +3.5% in 5m at m=10 (E3_UP), seals at m=20 (E1),
    # stays locked m=21..29, breaks at m=30 (E2), drops -3.5% by m=35 (E3_DN).
    o = np.full(N_BARS_1M_DAY, 10.20, dtype=np.float32)
    h = np.full(N_BARS_1M_DAY, 10.22, dtype=np.float32)
    l = np.full(N_BARS_1M_DAY, 10.18, dtype=np.float32)
    c = np.full(N_BARS_1M_DAY, 10.20, dtype=np.float32)
    v = np.ones(N_BARS_1M_DAY, dtype=bool)

    # Smooth ramp from 10.20 at m=5 to 10.60 at m=10 (+3.85% in 5m -> E3_UP at m=10)
    for k, m in enumerate(range(6, 11)):
        px = 10.20 + 0.08 * (k + 1)
        o[m] = px - 0.01
        h[m] = px + 0.01
        l[m] = px - 0.02
        c[m] = px
    c[11:20] = 10.70
    o[11:20] = 10.70
    h[11:20] = 10.72
    l[11:20] = 10.68

    # Seal at m=20, locked through m=29
    o[20:30] = 11.00
    h[20:30] = 11.00
    l[20:30] = 11.00
    c[20:30] = 11.00
    o[20] = 10.90  # approached limit during bar 20

    # Break at m=30 (trades down to 10.85) and drops to 10.50 at m=35 (-4.6% from m=30)
    o[30] = 11.00
    h[30] = 11.00
    l[30] = 10.85
    c[30] = 10.88
    c[31:35] = 10.75
    o[31:35] = 10.75
    h[31:35] = 10.78
    l[31:35] = 10.72
    c[35:] = 10.50
    o[35:] = 10.50
    h[35:] = 10.52
    l[35:] = 10.48

    evs = detect_1m_events_single_stock(o, h, l, c, v, p_lim)
    ev_set = set(evs)
    # Crosses +3.0% at m=9 (10.52 / 10.20 = +3.14%), and 5-min cooldown suppresses m=10
    assert ("E3_UP", 9) in ev_set
    assert ("E3_UP", 10) not in ev_set
    assert ("E1", 20) in ev_set
    assert ("E2", 30) in ev_set
    assert ("E3_DN", 35) in ev_set
    # Must NOT fire E1 again during locked bars 21..29
    assert all(not (et == "E1" and 21 <= m <= 29) for et, m in evs)

    # Case 2: Yiziban (一字板) open at m=0 -> NO E1 at m=0, fires E2 when breaking at m=15
    o2 = np.full(N_BARS_1M_DAY, 11.00, dtype=np.float32)
    h2 = np.full(N_BARS_1M_DAY, 11.00, dtype=np.float32)
    l2 = np.full(N_BARS_1M_DAY, 11.00, dtype=np.float32)
    c2 = np.full(N_BARS_1M_DAY, 11.00, dtype=np.float32)
    l2[15] = 10.90
    c2[15:] = 10.80
    o2[16:] = 10.80
    h2[16:] = 10.82
    l2[16:] = 10.78
    evs2 = detect_1m_events_single_stock(o2, h2, l2, c2, v, p_lim)
    assert all(et != "E1" for et, _ in evs2)
    assert ("E2", 15) in evs2

    # Case 3: Lunch jump must NOT fire E3 at afternoon bars 120..124
    o3 = np.full(N_BARS_1M_DAY, 10.00, dtype=np.float32)
    h3 = np.full(N_BARS_1M_DAY, 10.02, dtype=np.float32)
    l3 = np.full(N_BARS_1M_DAY, 9.98, dtype=np.float32)
    c3 = np.full(N_BARS_1M_DAY, 10.00, dtype=np.float32)
    c3[N_MORNING_1M:] = 10.50
    o3[N_MORNING_1M:] = 10.50
    h3[N_MORNING_1M:] = 10.52
    l3[N_MORNING_1M:] = 10.48
    evs3 = detect_1m_events_single_stock(o3, h3, l3, c3, v, p_lim)
    assert len(evs3) == 0


def test_precompute_car_matrix_within_session_and_nan_strict() -> None:
    rng = np.random.default_rng(7)
    n_days = 3
    e = rng.normal(0.0, 0.001, size=n_days * N_BARS_1M_DAY)
    # Inject a NaN at day 0, minute 52
    e[52] = np.nan
    car = precompute_car_matrix(e, n_days)

    # Exact match at day 0, m=10, h=5: sum of e[11..15] * 1e4
    assert abs(car["h5"][0, 10] - float(np.sum(e[11:16]) * 1e4)) < 1e-11
    # Missing bar at m=52 invalidates m=50 h=5 (covers 51..55), NOT m=50 h=1 (covers 51)
    assert np.isnan(car["h5"][0, 50])
    assert abs(car["h1"][0, 50] - float(e[51] * 1e4)) < 1e-11
    # Never crosses lunch: m=117 h=5 requires 118..122 -> NaN; m=114 h=5 covers 115..119 -> finite
    assert np.isnan(car["h5"][0, 117])
    assert abs(car["h5"][0, 114] - float(np.sum(e[115:120]) * 1e4)) < 1e-11
    # Pre-5m at m=10 covers e[5..9]
    assert abs(car["pre5"][0, 10] - float(np.sum(e[5:10]) * 1e4)) < 1e-11
    # Pre-5m at m=122 (afternoon open + 2) must NOT cross lunch -> NaN
    assert np.isnan(car["pre5"][0, 122])


def test_day_clustered_se_exact_influence_function() -> None:
    # 10 days, 2 events per day for A and 1 event per day for B, perfectly correlated within day
    days_a = np.repeat(np.arange(10), 2)
    days_b = np.arange(10)
    day_shock = np.array([-3.0, -1.0, 2.0, 0.5, -2.5, 1.5, 4.0, -0.5, 1.0, -2.0])
    val_a = np.repeat(day_shock + 1.0, 2)
    val_b = day_shock

    m_a = day_clustered_mean(days_a, val_a)
    # Because val_a is constant within each day, event-weighted mean equals day mean and clustered SE == sample SE of day means!
    expected_se_a = float(np.std(day_shock + 1.0, ddof=1) / math.sqrt(10))
    assert abs(m_a["mean"] - float(np.mean(day_shock + 1.0))) < 1e-12
    assert abs(m_a["se"] - expected_se_a) < 1e-12

    # Because val_a - val_b == 1.0 on EVERY day identically, same-day covariance cancels completely -> SE == 0!
    d_ab = day_clustered_diff(days_a, val_a, days_b, val_b)
    assert abs(d_ab["diff"] - 1.0) < 1e-12
    assert d_ab["se"] < 1e-12
