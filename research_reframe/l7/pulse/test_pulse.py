"""E073 INTRADAY-PULSE unit tests (synthetic stock-days; no market data needed except where marked)."""
from __future__ import annotations

import datetime as dt
import json

import numpy as np
import polars as pl
import pytest

from research_reframe.common.exec_v2 import compute_user_fees
from research_reframe.l7.pulse import costs as C
from research_reframe.l7.pulse.analysis import max_t_bootstrap
from research_reframe.l7.pulse.daydata import HIST_SLOTS, History, build_day, history_values
from research_reframe.l7.pulse.execution import fillable, first_fill_from, portfolio_select, random_control_entries, simulate_trades
from research_reframe.l7.pulse.grid import build_grid, load_grid, write_grid
from research_reframe.l7.pulse.signals import bvc, lee_mykland, pulse, vwap_deviation
from research_reframe.l7.pulse.ut import map_action


# ------------------------------------------------------------------------------------------------ synthetic data
def make_raw(seed: int, G: int = 40, date=dt.date(2020, 3, 2), halt_after: int | None = None, p0: float = 10.0, big_vol: float = 2e4,
             jumps: bool = False):
    rng = np.random.default_rng(seed)
    r = rng.normal(0, 0.0015, (G, 240))
    if jumps:  # inject 1-minute jumps (+-2.5%) on rows 0..7 before 10:00 (minute 20..27)
        for j in range(8):
            r[j, 20 + j] += 0.025 if j % 2 == 0 else -0.025
    c = p0 * np.exp(np.cumsum(r, axis=1))
    o = np.concatenate([np.full((G, 1), p0), c[:, :-1]], axis=1)
    h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.0005, (G, 240))))
    lo = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.0005, (G, 240))))
    v = rng.uniform(0.5, 1.5, (G, 240)) * big_vol
    if jumps:
        for j in range(8):
            v[j, 20 + j : 25 + j] *= 12
    if halt_after is not None:
        v[:, halt_after:] = 0.0
    a = v * (o + c) / 2
    mins = {k: np.concatenate([np.full((G, 1), p0 if k != "volume" and k != "amount" else 100.0), x], axis=1)
            for k, x in (("open", o), ("high", h), ("low", lo), ("close", c), ("volume", v), ("amount", a))}
    syms = [f"{600000 + j:06d}.XSHG" for j in range(G)]
    idx = pl.DataFrame({
        "symbol": syms, "date": [date] * G, "official_open": [p0] * G, "ref_prev_close": [p0] * G, "meta_eligible": [True] * G,
        "is_st": [False] * G, "pre_bse": [False] * G, "limit_up_px": [round(p0 * 1.1, 2)] * G, "limit_down_px": [round(p0 * 0.9, 2)] * G,
        "official_close": list(c[:, -1]), "post_close_auction": [True] * G, "amount": list(a.sum(axis=1) * 50), "in_meta": [True] * G,
        "anomaly_any": [False] * G, "n_vpos": [240] * G,
    })
    cff_end = c[:, 4::5]
    blocks = np.zeros((G, 48, 5), dtype=np.float32)
    blocks[:, :, 0] = np.log(cff_end / p0)
    blocks[:, :, 4] = np.diff(np.concatenate([np.zeros((G, 1)), blocks[:, :, 0]], axis=1), axis=1)
    return idx, blocks, mins


def warm_history(G: int = 40, days: int = 20) -> History:
    hist = History(HIST_SLOTS, cap=200)
    for k in range(days):
        idx, b, m = make_raw(1000 + k, G=G, date=dt.date(2020, 1, 2) + dt.timedelta(days=k))
        d = build_day(idx, b, m, hist)
        vals, daily = history_values(d)
        hist.push(d.sid, vals, daily, np.ones(G, dtype=bool))
    return hist


# ------------------------------------------------------------------------------------------------ costs
def test_vectorised_user_fees_equal_scalar_compute_user_fees() -> None:
    rng = np.random.default_rng(0)
    for _ in range(50):
        v, sig, amt, px = rng.uniform(1e3, 5e4), rng.uniform(0.005, 0.06), rng.uniform(1e6, 5e8), rng.uniform(1.5, 120)
        d = dt.date(2023, 8, 25) if rng.random() < 0.5 else dt.date(2023, 8, 28)
        for sell in (False, True):
            ref = compute_user_fees(v, sig, amt, sell, d, px, "tick")
            got = C.leg_cost(np.array([v]), np.array([px]), sell, d, np.array([sig]), np.array([amt]))
            for k in ("commission", "stamp", "spread", "impact"):
                assert np.isclose(got[k][0], ref[k], rtol=1e-12, atol=1e-9), (k, got[k][0], ref[k])


def test_commission_lens_minimum_and_cs() -> None:
    c = C.leg_cost(np.array([10_000.0, 100_000.0]), np.array([10.0, 10.0]), False, dt.date(2020, 1, 2), np.zeros(2), np.full(2, 1e9), comm="c25min5")
    assert np.isclose(c["commission"][0], 5.0 + 10_000 * 1e-5) and np.isclose(c["commission"][1], 25.0 + 1.0)
    h = np.array([[10.0, 10.0, 10.0]])
    assert np.allclose(np.nan_to_num(C.corwin_schultz(h, h)[0, 1:]), 0.0)  # no range -> zero spread
    assert C.half_spread_rate(np.array([1.0]))[0] == pytest.approx(0.005)  # half tick at 1 CNY > 5bp
    assert C.half_spread_rate(np.array([100.0]), np.array([0.004]))[0] == pytest.approx(0.002)  # CS/2 dominates


# ------------------------------------------------------------------------------------------------ execution
def _day(seed=1, **kw):
    idx, b, m = make_raw(seed, **kw)
    return build_day(idx, b, m, warm_history(G=idx.height))


def test_fill_rules_participation_limit_latency() -> None:
    d = _day()
    g = np.array([0, 1, 2])
    e = np.array([10, 10, 10])
    px = d.vwap_bar[g, e]
    ok, why = fillable(d, g, e, np.array([True, True, True]), px, ticket=np.array([1e4, 1e7, 1e4]))
    assert ok[0] and why[1] == 2  # ticket too large for the bar -> too_thin
    d.lu[2] = px[2]  # bar price at the limit -> buy blocked
    ok, why = fillable(d, g, e, np.array([True, True, True]), px, ticket=1e4)
    assert why[2] == 3 and ok[0]
    tr1 = simulate_trades(d, np.array([0]), np.array([20]), np.array([1]), np.array([0.001]), {"kind": "hold", "h": 5, "m": 0}, ticket=1e4, latency=1)
    tr3 = simulate_trades(d, np.array([0]), np.array([20]), np.array([1]), np.array([0.001]), {"kind": "hold", "h": 5, "m": 0}, ticket=1e4, latency=3)
    assert tr1["entry_bar"][0] == 21 and tr3["entry_bar"][0] == 23 and tr1["exit_bar"][0] == 26
    assert tr1["p_in"][0] == pytest.approx(d.vwap_bar[0, 21])


def test_stop_wins_when_both_trigger_in_same_bar_and_close_exit() -> None:
    d = _day(seed=3)
    g, m = np.array([0]), np.array([30])
    p_in = d.vwap_bar[0, 31]
    d.h[0, 33] = p_in * 1.5
    d.lo[0, 33] = p_in * 0.5  # both stop and take inside bar 33
    tr = simulate_trades(d, g, m, np.array([1]), np.array([0.001]), {"kind": "hold", "h": 15, "m": 1}, ticket=1e4)
    assert tr["stop"][0] and not tr["take"][0] and tr["exit_bar"][0] == 34
    trc = simulate_trades(d, g, m, np.array([-1]), np.array([0.001]), {"kind": "close"}, ticket=1e4)
    assert trc["exit_close"][0] and trc["p_out"][0] == pytest.approx(d.close_off[0])
    assert trc["gross_ret"][0] == pytest.approx(-(d.close_off[0] / trc["p_in"][0] - 1))


def test_first_fill_rolls_forward_past_thin_bars() -> None:
    d = _day(seed=4)
    d.a[0, 50:60] = 1.0  # thin
    bar, px = first_fill_from(d, np.array([0]), np.array([50]), np.array([False]), 1e4, "next_vwap")
    assert bar[0] == 60 and px[0] == pytest.approx(d.vwap_bar[0, 60])


# ------------------------------------------------------------------------------------------------ signals: causality / look-ahead
def _all_signals(d, hist):
    return {"pulse5": pulse(d, hist, 5, 3.0, 1.5), "pulse3": pulse(d, hist, 3, 3.0, 1.5), "lm": lee_mykland(d),
            "vwap": vwap_deviation(d, hist, 2.0), "bvc": bvc(d, hist, 3, 0.5)}


def test_signals_causal_future_bars_do_not_change_past_events() -> None:
    hist = warm_history()
    idx, b, m = make_raw(7, big_vol=6e4, jumps=True)
    d = build_day(idx, b, m, hist)
    s0 = _all_signals(d, hist)
    for name, (u, dn_, _) in s0.items():
        assert (u[:, :116] | dn_[:, :116]).sum() > 0, f"{name}: no events before the cut -> test would be vacuous"
    cut = 120
    m2 = {k: v.copy() for k, v in m.items()}
    for k in ("open", "high", "low", "close"):
        m2[k][:, cut + 2:] *= 1.3  # bars after minute index `cut` (column cut+1) poisoned
    m2["volume"][:, cut + 2:] *= 50
    m2["amount"][:, cut + 2:] *= 65
    b2 = b.copy()
    b2[:, (cut + 1) // 5 + 1:, 0] += 0.25
    d2 = build_day(idx, b2, m2, hist)
    s1 = _all_signals(d2, hist)
    for name in s0:
        for j in (0, 1):
            assert np.array_equal(s0[name][j][:, : cut - 4], s1[name][j][:, : cut - 4]), name


def test_midday_halt_does_not_filter_morning_events() -> None:
    """Opus M6: a day that stops trading at 14:00 must not remove a 10:00 event (no same-day full-day filters)."""
    hist = warm_history()
    idx, b, m = make_raw(9, big_vol=6e4, jumps=True)
    d = build_day(idx, b, m, hist)
    up, dn, _ = pulse(d, hist, 5, 3.0, 1.5)
    assert (up[:, :60] | dn[:, :60]).sum() >= 4
    idx_h = idx.with_columns(pl.lit(True).alias("anomaly_any"), pl.lit(120).alias("n_vpos"))  # flags known only after the close
    _, _, mh = make_raw(9, big_vol=6e4, halt_after=180, jumps=True)
    dh = build_day(idx_h, b, mh, hist)
    uph, dnh, _ = pulse(dh, hist, 5, 3.0, 1.5)
    assert np.array_equal(up[:, :60], uph[:, :60]) and np.array_equal(dn[:, :60], dnh[:, :60])
    assert np.array_equal(d.universe, dh.universe)


def test_day_t_scale_uses_history_only() -> None:
    hist = warm_history()
    idx, b, m = make_raw(11)
    d = build_day(idx, b, m, hist)
    sd_before = hist.stat("r5", d.sid, "std").copy()
    vals, daily = history_values(d)
    assert not np.allclose(sd_before, np.nanstd(np.concatenate([hist.rings["r5"][d.sid], vals["r5"][:, None, :]], axis=1), axis=1, ddof=1))
    d2 = build_day(idx, b * 3, m, hist)  # changing day t's own data does not change day t's scale
    assert np.allclose(hist.stat("r5", d2.sid, "std"), sd_before, equal_nan=True)


# ------------------------------------------------------------------------------------------------ portfolio / control / mapping
def test_map_action_first_event_and_fade() -> None:
    up = np.zeros((2, 240), dtype=bool)
    dn = np.zeros_like(up)
    up[0, 50], dn[0, 20], up[1, 10] = True, True, True
    m, s = map_action(up, dn, "follow")
    assert list(m) == [20, 10] and list(s) == [-1, 1]
    _, s2 = map_action(up, dn, "fade")
    assert list(s2) == [1, -1]


def test_portfolio_slots_and_per_minute_cap() -> None:
    day = np.zeros(6, dtype=int)
    entry = np.array([10, 10, 10, 11, 12, 40])
    exit_ = np.array([30, 30, 30, 30, 30, 50])
    acc = portfolio_select(day, entry, exit_, np.arange(6), slots=3, max_per_minute=2)
    assert list(acc) == [True, True, False, True, False, True]


def test_random_control_same_bucket_outside_window() -> None:
    d = _day(seed=5)
    rng = np.random.default_rng(0)
    g = np.zeros(200, dtype=int)
    m = np.full(200, 100)
    mc = random_control_entries(d, g, m, np.full(200, 90), np.full(200, 130), rng)
    ok = mc >= 0
    assert ok.mean() > 0.9 and np.all((mc[ok] >= 30) & (mc[ok] <= 209)) and np.all((mc[ok] < 90) | (mc[ok] > 130))


# ------------------------------------------------------------------------------------------------ grid / inference
def test_grid_frozen_sha(tmp_path) -> None:
    p = tmp_path / "grid.json"
    sha = write_grid(p)
    g = load_grid(p, expect_sha=sha)
    assert g["n_ut_cells"] == len(g["ut_cells"]) == build_grid()["n_ut_cells"]
    with pytest.raises(RuntimeError):
        load_grid(p, expect_sha="0" * 64)
    assert all(c["exit"]["kind"] in ("hold", "close", "at") for c in g["ut_cells"])
    assert json.loads(p.read_text())["version"] == "E073_grid_v1.1"


def test_max_t_family_inference() -> None:
    rng = np.random.default_rng(1)
    M = rng.normal(0, 1e-3, (500, 30))
    M[:, 0] += 4e-4  # one genuinely positive cell
    r = max_t_bootstrap(M, n_boot=400)
    assert r["p_maxT"][0] < 0.05
    assert np.mean(r["p_maxT"][1:] < 0.05) <= 0.1


def test_e_policy_waits_for_favourable_side() -> None:
    from research_reframe.l7.pulse.e_mode import price_policies

    d = _day(seed=13)
    up = np.zeros((d.v.shape[0], 240), dtype=bool)
    dn = np.zeros_like(up)
    up[0, 30] = True   # "expect up" at 30 (unfavourable for a sell)
    dn[0, 80] = True   # "expect down" at 80 (favourable for a sell)
    pol = [{"policy": "x|follow|dl235", "kind": "signal", "sid": "x", "action": "follow", "deadline": 235}]
    pr = price_policies(d, {"x": (up, dn, None)}, pol, np.array([0]), False, 1e4)
    assert pr[("x|follow|dl235", 1)][0] == pytest.approx(d.vwap_bar[0, 81])
    assert pr[("x|follow|dl235", 3)][0] == pytest.approx(d.vwap_bar[0, 83])
    pr_b = price_policies(d, {"x": (up, dn, None)}, pol, np.array([0]), True, 1e4)
    assert pr_b[("x|follow|dl235", 1)][0] == pytest.approx(d.vwap_bar[0, 31])


def test_fixed_exit_never_before_entry_and_per_trade_hold() -> None:
    d = _day(seed=21)
    tr = simulate_trades(d, np.array([0, 1]), np.array([236, 100]), np.array([1, 1]), np.full(2, np.nan), {"kind": "at", "m_exit": 235}, ticket=1e4)
    filled = tr["filled"]
    assert np.all(tr["exit_bar"][filled] > tr["entry_bar"][filled])
    trh = simulate_trades(d, np.array([0, 1]), np.array([10, 10]), np.array([1, 1]), np.full(2, np.nan), {"kind": "hold", "h": np.array([5, 40]), "m": 0}, ticket=1e4)
    assert list(trh["exit_bar"]) == [16, 51]


def test_worked_order_lens() -> None:
    from research_reframe.l7.pulse.e_mode import worked_fill

    d = _day(seed=17)
    d.a[0, :] = 2e4
    d.v[0, :] = 2e3  # 10 CNY per share, 20k per bar
    px = worked_fill(d, np.array([0]), np.array([100]), np.array([False]), 1e4)  # needs 100k = 5 bars
    assert px[0] == pytest.approx(10.0)
    d.a[0, 100:] = 0.0
    d.tr[0, 100:] = False
    assert np.isnan(worked_fill(d, np.array([0]), np.array([100]), np.array([False]), 1e4)[0])
