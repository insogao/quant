"""Unit tests for `research_reframe/common/exits.py` (EXITLABEL spec v0.2 §2) on synthetic paths."""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import polars as pl
import pytest

from research_reframe.common import exits as ex
from research_reframe.common.exec_v2 import compute_stale_exit_cashflow, statutory_limit_price, statutory_limit_rate
from research_reframe.common.walkforward import verify_poisoned_future_invariance
from research_reframe.decision_v3 import compute_buy_value, compute_fees

BASE = 10.0


def make_panel(symbol: str = "600001.XSHG", start: str = "2021-03-01", n: int = 45, edits: dict | None = None,
               st: bool = False, ipo_age0: float = 999.0, ipo_pre: bool = True, drop_days: tuple = ()) -> pl.DataFrame:
    """Flat 10.00 path (high 10.10 / low 9.90 -> ATR20% = 2%); `edits[i] = dict(open=.., high=.., ...)`."""
    dates = pd.bdate_range(start, periods=n)
    rows = []
    for i, d in enumerate(dates):
        r = dict(open=BASE, high=BASE + 0.1, low=BASE - 0.1, close=BASE, amount=1e8)
        r.update((edits or {}).get(i, {}))
        rows.append(dict(symbol=symbol, date=d.date(), **r))
    df = pl.DataFrame(rows)
    df = df.with_columns(
        pl.col("close").shift(1).fill_null(BASE).alias("reference_close"),
        pl.lit(1.0).alias("factor"), pl.lit(False).alias("suspect_action"), pl.lit(0.02).alias("vol20"),
        pl.lit(1e8).alias("size_proxy"), pl.lit(st).alias("st_proxy"),
        (pl.int_range(pl.len()) + ipo_age0).cast(pl.Float64).alias("ipo_age_days"), pl.lit(ipo_pre).alias("ipo_pre_2020"),
    )
    if drop_days:
        df = df.with_row_index("_i").filter(~pl.col("_i").is_in(list(drop_days))).drop("_i")
    return df


def run(panel: pl.DataFrame, spec: ex.ExitSpec = ex.E_STAR):
    d = ex.build_dense(panel)
    return d, ex.simulate_exits(d, spec)


def manual_net(entry: float, exit_: float, sell_date: dt.date, haircut: bool = False) -> float:
    v = compute_buy_value(ex.TICKET, 0.02, 1e8, False, entry, "tick")
    fb = sum(compute_fees(v, 0.02, 1e8, False, sell_date, entry, "tick").values())
    vs = v * exit_ / entry
    fs = 0.0 if haircut else sum(compute_fees(vs, 0.02, 1e8, True, sell_date, exit_, "tick").values())
    return float(np.log((vs - fs) / (v + fb)))


T0 = 25  # signal day index (after ATR warm-up)


def test_t1_entry_time_exit_matches_manual_fees():
    p = make_panel(edits={T0 + 6: dict(open=10.5, high=10.6, low=10.4, close=10.5)})
    d, r = run(p)
    assert r["entered"][T0, 0] and r["reason"][T0, 0] == ex.REASON["time"] and r["exit_j"][T0, 0] == 6
    assert np.isclose(r["atr_pct"][T0, 0], 0.02)
    exp = manual_net(10.0, 10.5, d["dates"][T0 + 6].astype(dt.date))
    assert r["y_real"][T0, 0] == pytest.approx(exp, abs=1e-12)
    # stop is checked only from t+2: a dip on t+1 must not stop out
    p2 = make_panel(edits={T0 + 1: dict(low=9.0)})
    _, r2 = run(p2)
    assert r2["reason"][T0, 0] == ex.REASON["time"]


def test_gap_through_stop_fills_at_open_minus_tick():
    p = make_panel(edits={T0 + 3: dict(open=9.3, high=9.4, low=9.2, close=9.3)})
    d, r = run(p)
    assert r["reason"][T0, 0] == ex.REASON["stop_gap"] and r["exit_j"][T0, 0] == 3
    assert r["gross_ret"][T0, 0] == pytest.approx(9.29 / 10.0 - 1)
    assert r["y_real"][T0, 0] == pytest.approx(manual_net(10.0, 9.29, d["dates"][T0 + 3].astype(dt.date)), abs=1e-12)


def test_intraday_stop_fills_at_sl_minus_tick():
    p = make_panel(edits={T0 + 2: dict(low=9.5, close=9.7)})
    _, r = run(p)
    assert r["reason"][T0, 0] == ex.REASON["stop_intraday"] and r["exit_j"][T0, 0] == 2
    assert r["gross_ret"][T0, 0] == pytest.approx((10.0 * 0.96 - 0.01) / 10.0 - 1)
    assert r["y_mae_R"][T0, 0] <= -1.0


def test_no_stop_spec_ignores_stop():
    p = make_panel(edits={T0 + 2: dict(low=9.5, close=9.7)})
    _, r = run(p, ex.NO_STOP)
    assert r["reason"][T0, 0] == ex.REASON["time"]


def test_limit_down_lock_carries_then_sells():
    # t+3 opens at limit-down (9.00 = 10*0.9) and stays locked through t+5; t+6 open fill-able
    ed = {T0 + k: dict(open=9.0, high=9.0, low=9.0, close=9.0) for k in (3, 4, 5)}
    ed[T0 + 3]["open"] = 9.0
    for k in (4, 5):  # each day's limit relative to prior close 9.00 -> 8.10
        ed[T0 + k] = dict(open=8.1, high=8.1, low=8.1, close=8.1) if k == 4 else dict(open=7.29, high=7.29, low=7.29, close=7.29)
    ed[T0 + 6] = dict(open=7.5, high=7.6, low=7.4, close=7.5)
    _, r = run(make_panel(edits=ed))
    assert r["reason"][T0, 0] == ex.REASON["carry"] and r["exit_j"][T0, 0] == 6
    assert r["gross_ret"][T0, 0] == pytest.approx(7.5 / 10.0 - 1)


def test_limit_down_lock_hits_carry_cap_with_haircut():
    ed, px = {}, 10.0
    for k in range(3, 20):
        px = np.floor(px * 0.9 * 100 + 0.500000001) / 100
        ed[T0 + k] = dict(open=px, high=px, low=px, close=px)
    d, r = run(make_panel(edits=ed))
    assert r["reason"][T0, 0] == ex.REASON["cap_haircut"] and r["exit_j"][T0, 0] == ex.H_CAP
    last_close = ed[T0 + ex.H_CAP]["close"]
    cash, loss = compute_stale_exit_cashflow(last_close)
    assert r["gross_ret"][T0, 0] == pytest.approx(cash / 10.0 - 1)
    assert r["y_real"][T0, 0] == pytest.approx(manual_net(10.0, cash, d["dates"][T0 + 16].astype(dt.date), haircut=True), abs=1e-12)


def test_suspension_at_t1_skips_with_zero_label():
    p = make_panel(edits={T0 + 1: dict(amount=0.0)})
    _, r = run(p)
    assert r["skipped"][T0, 0] and r["y_real"][T0, 0] == 0.0 and r["y_mfe_R"][T0, 0] == 0.0


def test_suspension_mid_hold_on_time_exit_day_carries():
    p = make_panel(drop_days=(T0 + 6,), edits={T0 + 7: dict(open=10.3, high=10.4, low=10.2, close=10.3)})
    d, r = run(pl.concat([p, make_panel("600002.XSHG")]))  # 2nd symbol keeps the calendar day
    s = d["symbols"].index("600001.XSHG")
    assert r["reason"][T0, s] == ex.REASON["carry"] and r["exit_j"][T0, s] == 7
    assert r["gross_ret"][T0, s] == pytest.approx(10.3 / 10.0 - 1)


def test_st_5pct_limit_up_entry_skip():
    ed = {T0 + 1: dict(open=10.5, high=10.5, low=10.5, close=10.5)}
    _, r_st = run(make_panel(edits=ed, st=True))
    _, r_n = run(make_panel(edits=ed, st=False))
    assert r_st["skipped"][T0, 0] and not r_n["skipped"][T0, 0]


def test_chinext_20pct_switch_date():
    ed_before = {T0 + 1: dict(open=11.0, high=11.0, low=11.0, close=11.0)}
    # 2020-07 (10% regime): +10% open is limit-up -> skip
    _, r1 = run(make_panel("300001.XSHE", start="2020-06-15", edits=ed_before))
    assert r1["skipped"][T0, 0]
    # 2020-09+ (20% regime): +10% open is tradable
    _, r2 = run(make_panel("300001.XSHE", start="2020-09-01", edits=ed_before))
    assert not r2["skipped"][T0, 0]
    assert statutory_limit_rate("300001.XSHE", "2020-08-21") == 0.10
    assert statutory_limit_rate("300001.XSHE", "2020-08-24") == 0.20


def test_uncapped_ipo_day_entry_not_skipped():
    # STAR stock whose t+1 is IPO day 2 (uncapped first 5 days): +50% open is buyable
    ed = {T0 + 1: dict(open=15.0, high=16.0, low=14.0, close=15.0)}
    _, r = run(make_panel("688999.XSHG", edits=ed, ipo_age0=-(T0 + 1) + 2, ipo_pre=False))
    assert not r["skipped"][T0, 0]


def test_delisting_during_hold_haircut():
    p = make_panel(n=T0 + 4)  # last row at t+3
    two = pl.concat([p, make_panel("600002.XSHG")])
    d, r = run(two)
    s = d["symbols"].index("600001.XSHG")
    assert r["reason"][T0, s] == ex.REASON["delist_haircut"]
    assert r["gross_ret"][T0, s] == pytest.approx(0.5 * 10.0 / 10.0 - 1)


def test_purge_label_end_is_fixed_hcap_calendar():
    d, r = run(make_panel())
    assert r["label_end_hcap"][T0, 0] == d["dates"][T0 + ex.H_CAP]
    assert r["label_end_hcap"][d["T"] - 3, 0] == np.datetime64("2099-12-31")
    assert np.isnan(r["y_real"][d["T"] - 3, 0])  # incomplete path near the data end


def test_purge_poisoned_future_invariance():
    rng = np.random.default_rng(0)
    syms = [f"60{i:04d}.XSHG" for i in range(30)]
    parts = []
    for s in syms:
        p = make_panel(s, start="2021-01-04", n=160)
        noise = rng.normal(0, 0.15, len(p))
        p = p.with_columns((pl.col("open") + noise).round(2).alias("open")).with_columns(
            pl.max_horizontal("open", "high").alias("high"), pl.min_horizontal("open", "low").alias("low"))
        parts.append(p)
    d = ex.build_dense(pl.concat(parts))
    res = ex.simulate_exits(d)
    fr = ex.to_frame(d, res)
    rd = fr["date"].to_numpy().astype("datetime64[D]")
    led = fr["label_end_hcap"].to_numpy().astype("datetime64[D]")
    y = fr["y_real"].to_numpy()
    X = np.column_stack([rng.normal(size=len(fr)), fr["atr_pct"].fill_nan(0).fill_null(0).to_numpy()])

    def fit_predict(tr, w, pr, X_, y_):
        A = np.column_stack([X_[tr], np.ones(len(tr))])
        coef = np.linalg.lstsq(A * w[:, None], y_[tr] * w, rcond=None)[0]
        return np.column_stack([X_[pr], np.ones(len(pr))]) @ coef

    t_k, t_next = dt.date(2021, 6, 1), dt.date(2021, 7, 1)
    elig = np.isfinite(y)
    out = verify_poisoned_future_invariance(rd, led, elig, X, np.where(np.isfinite(y), y, np.nan), t_k, t_next,
                                            "expanding", fit_predict, fc_start=dt.date(2021, 2, 1))
    assert out["bit_identical"] and out["n_train"] > 1000 and out["n_pred"] > 0 and out["n_poisoned_y"] > 0


def test_fees_and_buy_value_match_decision_v3():
    rng = np.random.default_rng(1)
    n = 400
    value = rng.uniform(50, 50000, n); sigma = rng.uniform(0, 0.12, n); amount = rng.uniform(1e5, 1e9, n)
    price = rng.uniform(1.0, 80.0, n).round(2)
    dates = np.array(["2023-08-25", "2023-08-28", "2021-05-06", "2024-11-01"] * 100, dtype="datetime64[D]")
    for sell in (False, True):
        vec = ex.fees_vec(value, sigma, amount, sell, dates, price)
        ref = [sum(compute_fees(v, s, a, sell, dd.astype(dt.date), p, "tick").values())
               for v, s, a, dd, p in zip(value, sigma, amount, dates, price)]
        assert np.allclose(vec, ref, rtol=0, atol=1e-9)
    bv = ex.buy_value_vec(ex.TICKET, sigma, amount, price)
    ref_bv = [compute_buy_value(ex.TICKET, s, a, False, p, "tick") for s, a, p in zip(sigma, amount, price)]
    assert np.allclose(bv, ref_bv, rtol=0, atol=1e-9)


def test_limit_rates_and_rounding_match_exec_v2():
    rng = np.random.default_rng(2)
    syms = ["600001.XSHG", "000001.XSHE", "300750.XSHE", "302132.XSHE", "688111.XSHG", "830799.XBSE"]
    parts = [make_panel(s, start="2020-08-03", n=60, st=(i == 1), ipo_age0=(-3.0 if i == 4 else 999.0), ipo_pre=(i != 4))
             for i, s in enumerate(syms)]
    panel = pl.concat(parts).with_columns((pl.col("reference_close") * pl.lit(rng.uniform(0.5, 3.0))).round(2))
    d = ex.build_dense(panel)
    rates = ex.limit_rates(d)
    for t in range(0, d["T"], 7):
        for s, sym in enumerate(d["symbols"]):
            if not d["present"][t, s]:
                continue
            kw = dict(is_st=bool(d["st"][t, s]), ipo_age_days=float(d["ipo_age"][t, s]), ipo_pre_2020=bool(d["ipo_pre"][s]))
            r = statutory_limit_rate(sym, d["dates"][t].astype(dt.date), **kw)
            assert (np.isnan(rates[t, s]) and r is None) or rates[t, s] == r
            for up, arr in ((True, d["lim_up"]), (False, d["lim_dn"])):
                lp = statutory_limit_price(sym, d["dates"][t].astype(dt.date), float(d["reference_close"][t, s]), up=up, **kw)
                assert (lp is None and np.isnan(arr[t, s])) or arr[t, s] == lp


def test_atr_warmup_rows_are_unlabelled_not_skipped():
    _, r = run(make_panel())
    assert not r["skipped"][5, 0] and np.isnan(r["y_real"][5, 0]) and r["reason"][5, 0] == ex.REASON["incomplete"]
