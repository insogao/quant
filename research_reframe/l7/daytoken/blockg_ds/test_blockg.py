"""Unit tests for Block G (`blockg.py`).

Covers: causality (future rows cannot change past features), append / truncation invariance of the
rolling helpers, hand-computed small examples for the path / shape / limit features, the 2025 read
refusal, and 2-3 real limit-up rows from 2018-08 checked against an independent scalar re-implementation.

Run:  $env:PYTHONPATH="D:/quant"; .venv/Scripts/python.exe -m pytest research_reframe/l7/daytoken/blockg_ds/test_blockg.py -q
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl
import pytest

from research_reframe.l7.daytoken import cache_api
from research_reframe.l7.daytoken.blockg_ds import blockg

MONTH = (2018, 8)
TOL = 1e-12


# ------------------------------------------------------------------ fixtures
@pytest.fixture(scope="module")
def month():
    return cache_api.load_month(*MONTH)


@pytest.fixture(scope="module")
def slice_ctx(month):
    """First 10 trading days of the month (keeps the 1m read inside the 4 GiB local budget)."""
    sub = next(blockg.month_slices(month, slice_days=10))
    md = blockg.load_month_minutes(sub)
    return sub, md


@pytest.fixture(scope="module")
def feats(slice_ctx):
    sub, md = slice_ctx
    return blockg.daily_from_arrays(sub.index, sub.blocks, md)


# ------------------------------------------------------------------ synthetic builders
def make_index(n: int, **over) -> pl.DataFrame:
    base = dict(
        symbol="000001.XSHE",
        date=dt.date(2018, 8, 1),
        official_open=10.0,
        official_close=10.0,
        official_high=10.2,
        official_low=9.8,
        ref_prev_close=10.0,
        limit_up_px=11.0,
        limit_down_px=9.0,
        volume=1.0e6,
        amount=1.0e7,
        v930_share=0.01,
        r_close_auction=0.0,
        post_close_auction=True,
        one_price=False,
        anomaly_any=False,
        in_meta=True,
        meta_eligible=True,
    )
    base.update(over)
    return pl.DataFrame({k: pl.Series(k, v if isinstance(v, list) else [v] * n) for k, v in base.items()})


def make_blocks(R: np.ndarray, rv: np.ndarray | None = None, vs: np.ndarray | None = None,
                resid: np.ndarray | None = None) -> np.ndarray:
    G = R.shape[0]
    b = np.zeros((G, 48, 5), dtype=np.float32)
    b[:, :, 0] = R
    b[:, :, 1] = 0.0 if rv is None else rv
    b[:, :, 2] = 0.0 if vs is None else vs
    b[:, :, 4] = 0.0 if resid is None else resid
    return b


def make_minutes(n: int = 1, price: float = 10.0, vol: float = 1000.0, amt: float = 10000.0) -> dict:
    G = (n, 241)
    return {
        "open": np.full(G, price, dtype=np.float32),
        "high": np.full(G, price, dtype=np.float32),
        "low": np.full(G, price, dtype=np.float32),
        "close": np.full(G, price, dtype=np.float32),
        "volume": np.full(G, vol),
        "amount": np.full(G, amt),
    }


# ------------------------------------------------------------------ hand-computed features
def test_hand_computed_path_features():
    # blocks 0..9: R = .01..-.10 ; 10..19: back down to 0 ; 20..47: +0.02 per block up to 0.56
    R = np.concatenate([0.01 * np.arange(1, 11), 0.01 * np.arange(9, -1, -1), 0.02 * np.arange(1, 29)])
    R = R[None, :].astype(np.float32)
    idx = make_index(1)
    md = make_minutes(1)
    df = blockg.daily_from_arrays(idx, make_blocks(R), md)

    def val(name):
        return float(df[name][0])

    assert val(blockg.COL["G01"]) == pytest.approx(R[0, 5], abs=TOL)
    assert val(blockg.COL["G02"]) == pytest.approx(R[0, 23], abs=TOL)
    assert val(blockg.COL["G03"]) == pytest.approx(R[0, 47] - R[0, 23], abs=TOL)
    assert val(blockg.COL["G04"]) == pytest.approx(R[0, 47] - R[0, 41], abs=TOL)
    # |R47| / sum|rb| = 0.56 / (0.10 + 0.10 + 0.56)
    assert val(blockg.COL["G10"]) == pytest.approx(0.56 / 0.76, abs=1e-6)
    # max drawdown: peak 0.10 at block 9 -> trough 0.00 at block 19
    assert val(blockg.COL["G11"]) == pytest.approx(-0.10, abs=1e-6)
    # max run-up: from path minimum 0 up to 0.56
    assert val(blockg.COL["G12"]) == pytest.approx(0.56, abs=1e-6)
    assert val(blockg.COL["G34"]) == pytest.approx(0.0, abs=TOL)
    assert np.isnan(val(blockg.COL["G35"]))  # dump_depth == 0 -> not < -0.005


def test_hand_computed_recover_ratio():
    R = np.full((1, 48), -0.02, dtype=np.float32)
    R[0, 0] = -0.04
    R[0, 12] = -0.05
    R[0, 47] = -0.02
    df = blockg.daily_from_arrays(make_index(1), make_blocks(R), make_minutes(1))
    assert float(df[blockg.COL["G34"]][0]) == pytest.approx(-0.05, abs=1e-6)
    # (R47 - dd) / (-dd) = (-0.02 + 0.05) / 0.05
    assert float(df[blockg.COL["G35"]][0]) == pytest.approx(0.6, abs=1e-6)

    R2 = np.zeros((1, 48), dtype=np.float32)
    R2[0, 0] = -0.01
    R2[0, 47] = 0.10
    df2 = blockg.daily_from_arrays(make_index(1), make_blocks(R2), make_minutes(1))
    assert float(df2[blockg.COL["G35"]][0]) == pytest.approx(3.0, abs=1e-12)  # clipped


def test_hand_computed_time_of_high_low_and_ushape():
    md = make_minutes(1)
    high = np.full((1, 241), 10.0, dtype=np.float32)
    low = np.full((1, 241), 10.0, dtype=np.float32)
    high[0, 6] = 10.4            # minute column 6 == bar 936 (index 5 among 931..1500)
    high[0, 50] = 10.4           # same max later, must not win
    low[0, 200] = 9.7
    md["high"], md["low"] = high, low
    vs = np.zeros((1, 48), dtype=np.float32)
    vs[0, 0], vs[0, 5], vs[0, 42], vs[0, 47] = 0.10, 0.05, 0.10, 0.02
    df = blockg.daily_from_arrays(make_index(1), make_blocks(np.zeros((1, 48), np.float32), vs=vs), md)
    assert float(df[blockg.COL["G07"]][0]) == pytest.approx(5 / 239, abs=1e-6)    # first x=10.4 is column 6
    assert float(df[blockg.COL["G08"]][0]) == pytest.approx(199 / 239, abs=1e-6)  # column 200 -> index 199
    assert float(df[blockg.COL["G09"]][0]) == pytest.approx((5 - 199) / 239, abs=1e-6)
    assert float(df[blockg.COL["G18"]][0]) == pytest.approx(0.10 + 0.05 + 0.10 + 0.02, abs=1e-6)
    assert float(df[blockg.COL["G24"]][0]) == pytest.approx(0.02, abs=1e-6)


def test_hand_computed_midday_gap_and_close_pos():
    md = make_minutes(1)
    c1130 = blockg.col_of(1130)
    c1301 = blockg.col_of(1301)
    md["close"][0, : c1130 + 1] = 9.8
    md["open"][0, c1301] = 10.0
    dr = np.log(10.0 / 9.8)
    idx = make_index(1, official_high=11.0, official_low=9.0, official_close=10.0)
    df = blockg.daily_from_arrays(idx, make_blocks(np.zeros((1, 48), np.float32)), md)
    assert float(df[blockg.COL["G33"]][0]) == pytest.approx(dr, abs=1e-6)
    assert float(df[blockg.COL["G06"]][0]) == pytest.approx(0.5, abs=1e-6)

    # 1301 未成交 -> NaN
    md2 = {k: v.copy() for k, v in md.items()}
    md2["volume"][0, c1301] = 0.0
    df2 = blockg.daily_from_arrays(idx, make_blocks(np.zeros((1, 48), np.float32)), md2)
    assert np.isnan(float(df2[blockg.COL["G33"]][0]))

    # 一字：high == low -> close_pos NaN
    df3 = blockg.daily_from_arrays(
        make_index(1, official_high=10.0, official_low=10.0, official_close=10.0, one_price=True),
        make_blocks(np.zeros((1, 48), np.float32)), make_minutes(1),
    )
    assert np.isnan(float(df3[blockg.COL["G06"]][0]))
    assert float(df3[blockg.COL["G44"]][0]) == 0.0  # close == ref_prev_close


def test_hand_computed_limit_features():
    md = make_minutes(1)
    lu = 11.0
    c_first = blockg.col_of(1000)   # index 29 among 931..1500
    md["high"][0, c_first] = 11.0
    md["close"][0, c_first:] = 11.0                 # sealed from that minute on
    md["close"][0, c_first + 3:c_first + 5] = 10.5  # two open-board minutes, then sealed again
    idx = make_index(1, official_close=11.0, official_high=11.0, ref_prev_close=10.0)
    df = blockg.daily_from_arrays(idx, make_blocks(np.zeros((1, 48), np.float32)), md)
    assert float(df[blockg.COL["G25"]][0]) == 1.0
    assert float(df[blockg.COL["G26"]][0]) == pytest.approx(29 / 239, abs=1e-6)
    assert float(df[blockg.COL["G27"]][0]) == 1.0          # one 1->0 transition
    n_tail = 240 - 29
    expect_frac = (n_tail - 2) / n_tail
    assert float(df[blockg.COL["G28"]][0]) == pytest.approx(expect_frac, abs=1e-6)
    assert float(df[blockg.COL["G29"]][0]) == 1.0
    assert float(df[blockg.COL["G43"]][0]) == 0.0


def test_hand_computed_corr_and_rank_helpers():
    x = np.array([[1.0, 2.0, 3.0, 4.0]])
    y = np.array([[2.0, 4.0, 6.0, 8.0]])
    assert float(blockg._corr(x, y)[0]) == pytest.approx(1.0, abs=1e-12)
    assert np.isnan(blockg._corr(x, np.ones_like(x))[0])

    df = pl.DataFrame(
        {
            "symbol": ["a", "b", "c", "d"],
            "date": [dt.date(2020, 1, 2)] * 4,
            "meta_eligible": [True, True, True, False],
            "post_close_auction": [True] * 4,
            blockg.ALL_FEATURES[0]: [1.0, 2.0, 3.0, 4.0],
        }
    )
    rk = blockg.rank_all(df)
    col = rk[blockg.ALL_FEATURES[0]].to_numpy()
    # 在 3 只 eligible 行内排名：1 -> (1-0.5)/3-0.5, 3 -> (3-0.5)/3-0.5
    assert col[0] == pytest.approx((1 - 0.5) / 3 - 0.5, abs=1e-12)
    assert col[2] == pytest.approx((3 - 0.5) / 3 - 0.5, abs=1e-12)
    assert np.isnan(col[3])  # 不在 meta_eligible 内
    assert col[0] >= -0.5 and col[2] <= 0.5


# ------------------------------------------------------------------ causality / invariance
def test_causality_future_rows_do_not_change_past(slice_ctx, feats):
    sub, minutes = slice_ctx
    dates = sub.index["date"].to_numpy()
    cutoff = np.unique(dates)[5]
    future = dates >= cutoff
    assert future.sum() > 100

    blk = np.array(sub.blocks, copy=True)
    blk[future] = np.float32(50.0)                      # extreme block returns
    md = {k: v.copy() for k, v in minutes.items()}
    for k in ("close", "open", "high", "low"):
        md[k][future] = np.float32(1e6)
    md["volume"][future] = 1e9
    md["amount"][future] = 1e12

    df2 = blockg.daily_from_arrays(sub.index, blk, md)
    past = ~future
    for c in blockg.MONTH_FEATURES:
        a = feats[c].to_numpy()[past]
        b = df2[c].to_numpy()[past]
        assert np.array_equal(np.isnan(a), np.isnan(b)), c
        assert np.allclose(a[~np.isnan(a)], b[~np.isnan(b)], atol=0.0, rtol=0.0), c
    for c in ("_r47", "_sx", "_sy", "_var_ratio"):
        a = feats[c].to_numpy()[past]
        b = df2[c].to_numpy()[past]
        assert np.array_equal(np.isnan(a), np.isnan(b)), c
        assert np.allclose(a[~np.isnan(a)], b[~np.isnan(b)], atol=0.0, rtol=0.0), c


def test_truncation_invariance_of_daily_features(slice_ctx, feats):
    sub, minutes = slice_ctx
    dates = sub.index["date"].to_numpy()
    keep = dates <= np.unique(dates)[2]
    k = int(keep.sum())
    sub_idx = sub.index.head(k)
    sub_blk = np.asarray(sub.blocks)[:k]
    sub_md = {kk: vv[:k] for kk, vv in minutes.items()}
    sub2 = blockg.daily_from_arrays(sub_idx, sub_blk, sub_md)
    for c in blockg.MONTH_FEATURES + ["_r47", "_sx", "_sxx"]:
        a = feats[c].to_numpy()[:k]
        b = sub2[c].to_numpy()
        assert np.array_equal(np.isnan(a), np.isnan(b)), c
        assert np.allclose(a[~np.isnan(a)], b[~np.isnan(b)], atol=0.0, rtol=0.0), c


def test_rolling_helpers_append_invariance():
    rng = np.random.default_rng(7)
    x = rng.normal(size=40)
    x[::7] = np.nan
    y = rng.normal(size=40)
    y[::11] = np.nan
    for f in (blockg.roll_mean_valid, blockg.roll_std_valid):
        full = f(x)
        part = f(x[:30])
        assert np.array_equal(np.isnan(full[:30]), np.isnan(part))
        assert np.allclose(full[:30][~np.isnan(full[:30])], part[~np.isnan(part)], atol=0.0, rtol=0.0)
    full = blockg.roll_corr_valid(x, y)
    part = blockg.roll_corr_valid(x[:30], y[:30])
    assert np.allclose(full[:30][~np.isnan(full[:30])], part[~np.isnan(part)], atol=0.0, rtol=0.0)

    sx, sy = rng.normal(size=40), rng.normal(size=40)
    sxy, sxx = rng.normal(size=40), np.abs(rng.normal(size=40)) + 1.0
    full = blockg.roll_slope_48(sx, sy, sxy, sxx)
    part = blockg.roll_slope_48(sx[:30], sy[:30], sxy[:30], sxx[:30])
    assert np.allclose(full[:30][~np.isnan(full[:30])], part[~np.isnan(part)], atol=0.0, rtol=0.0)

    v = rng.normal(size=40)
    v[:4] = np.nan
    full = blockg.roll_prev_median(v, 5, 3)
    part = blockg.roll_prev_median(v[:30], 5, 3)
    assert np.allclose(full[:30][~np.isnan(full[:30])], part[~np.isnan(part)], atol=0.0, rtol=0.0)


def test_rolling_hand_values_and_min_samples():
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    out = blockg.roll_mean_valid(x, w=3, min_c=3)
    assert np.isnan(out[0]) and np.isnan(out[1])
    assert out[2] == pytest.approx(2.0) and out[4] == pytest.approx(4.0)
    out = blockg.roll_mean_valid(np.arange(1.0, 21.0), w=20, min_c=10)
    assert np.isnan(out[8]) and out[9] == pytest.approx(5.5)
    # 20 个有效值之后是滚动 20 日窗口
    full = np.ones(30)
    assert blockg.roll_mean_valid(full, 20, 10)[29] == pytest.approx(1.0)
    s = blockg.roll_std_valid(np.array([1.0, 2.0, 3.0, 4.0]), w=4, min_c=1)
    assert s[3] == pytest.approx(np.std([1.0, 2.0, 3.0, 4.0], ddof=1))
    # 前 5 日中位数，至少 3 个
    v = np.array([1.0, np.nan, 3.0, 5.0, 7.0, 9.0, 11.0])
    pm = blockg.roll_prev_median(v, 5, 3)
    assert np.isnan(pm[0]) and np.isnan(pm[2])
    assert pm[5] == pytest.approx(np.median([1.0, 3.0, 5.0, 7.0]))


# ------------------------------------------------------------------ data wall
def test_refuses_2025():
    with pytest.raises(Exception):
        cache_api.load_month(2025, 1)
    from research_reframe.l7.daytoken.blockg_ds import build_blockg

    with pytest.raises(ValueError):
        build_blockg.month_keys("2024-01", "2025-01")
    assert blockg.HARD_END == dt.date(2024, 12, 31)


# ------------------------------------------------------------------ real limit-up rows
def test_real_limit_up_rows_against_scalar_reimplementation(slice_ctx, feats):
    sub, minutes = slice_ctx
    idx = sub.index
    lu = idx["limit_up_px"].to_numpy().astype(np.float64)
    sel = feats[blockg.COL["G29"]].to_numpy() == 1.0
    assert sel.sum() >= 3, "no sealed limit-up rows in the test month"
    rows = [int(x) for x in np.flatnonzero(sel)[:3]]

    high = minutes["high"][:, 1:]
    close = minutes["close"][:, 1:]
    vol = minutes["volume"][:, 1:]
    for r in rows:
        thr = lu[r] - 0.005
        assert np.isfinite(thr)
        touch = high[r] >= thr
        assert bool(touch.any())
        first = int(np.argmax(touch))
        assert float(feats[blockg.COL["G25"]][r]) == 1.0
        assert float(feats[blockg.COL["G26"]][r]) == pytest.approx(first / 239, abs=1e-6)
        sealed = close[r] >= thr
        frac = float(sealed[first:].mean())
        assert float(feats[blockg.COL["G28"]][r]) == pytest.approx(frac, abs=1e-6)
        n_open = int(sum(1 for i in range(first + 1, 240) if sealed[i - 1] and not sealed[i]))
        assert float(feats[blockg.COL["G27"]][r]) == pytest.approx(n_open, abs=1e-12)
        assert float(feats[blockg.COL["G29"]][r]) == 1.0
        assert float(idx["official_close"][r]) >= thr - 1e-6
    # sanity: touch_up is at least as frequent as close_sealed
    tu = feats[blockg.COL["G25"]].to_numpy()
    cs = feats[blockg.COL["G29"]].to_numpy()
    assert np.all((cs == 1.0) <= (tu == 1.0))
