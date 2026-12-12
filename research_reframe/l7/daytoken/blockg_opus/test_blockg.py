"""Block G (L8 / Opus) tests: hand-computed examples, causality / append-invariance of pass 2, no >= 2025 reads,
real limit-up samples."""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from research_reframe.l7.daytoken.blockg_opus.features import (
    DAILY_IDS,
    col,
    daily_features,
    month_frame,
)
from research_reframe.l7.daytoken.blockg_opus.run import BETA_COLS, cross_sectional_rank, panel_pass2, pass2_streaming

from research_reframe.l7.daytoken.cache_api import CACHE_DIR  # noqa: E402  (follows QUANT_DATA_ROOT)

CACHE_OK = (CACHE_DIR / "2018-08.index.parquet").exists()


def _idx(**kw) -> pl.DataFrame:
    base = dict(official_open=[10.0], official_close=[10.5], official_high=[11.0], official_low=[9.8], ref_prev_close=[9.9],
                limit_up_px=[10.89], limit_down_px=[8.91], volume=[24000.0], amount=[250000.0], v930_share=[0.01],
                post_close_auction=[True], r_close_auction=[0.002], one_price=[False])
    base.update(kw)
    return pl.DataFrame(base)


def _flat_day(p0: float = 10.0, price: np.ndarray | None = None, vol: float = 100.0):
    """1 row; minute closes `price` (240,) for cols 1..240; col 0 = auction print."""
    price = np.full(240, p0) if price is None else price
    c = np.concatenate([[p0], price]).astype(np.float32)[None, :]
    v = np.full((1, 241), vol)
    return {"open": c.copy(), "high": c.copy(), "low": c.copy(), "close": c, "volume": v, "amount": v * c}


def _blocks_from(price: np.ndarray, p0: float, vol_share: np.ndarray | None = None) -> np.ndarray:
    R = np.log(price.reshape(48, 5)[:, -1] / p0)
    b = np.zeros((1, 48, 5), dtype=np.float32)
    b[0, :, 0] = R
    b[0, :, 2] = vol_share if vol_share is not None else 1.0 / 48
    b[0, :, 4] = np.diff(np.r_[0.0, R])  # resid = rb for the hand example
    return b


def test_hand_rhythm_path_and_gap() -> None:
    p0 = 10.0
    # path: up to 10.5 by block 5, down to 9.8 at block 23, close 10.5 at block 47 (linear pieces, per minute)
    knots_t, knots_p = [0, 29, 119, 239], [10.0, 10.5, 9.8, 10.5]
    price = np.interp(np.arange(240), knots_t, knots_p)
    mins = _flat_day(p0, price)
    f = daily_features(_blocks_from(price, p0), _idx(), mins)
    R = np.log(price.reshape(48, 5)[:, -1] / p0)
    assert np.isclose(f["G01"][0], np.log(10.5 / 10.0), atol=1e-6)  # R[5] = close of minute 29
    assert np.isclose(f["G02"][0], R[23], atol=1e-6) and np.isclose(f["G03"][0], R[47] - R[23], atol=1e-6)
    assert np.isclose(f["G05"][0], np.log(10.0 / 9.9))
    assert np.isclose(f["G06"][0], (10.5 - 9.8) / (11.0 - 9.8))
    rb = np.diff(np.r_[0.0, R])
    assert np.isclose(f["G10"][0], abs(R[47]) / np.abs(rb).sum(), atol=1e-5)
    path = np.r_[0.0, R]
    assert np.isclose(f["G11"][0], np.log(9.8 / 10.5), atol=1e-4)  # peak 10.5 -> trough 9.8
    assert np.isclose(f["G12"][0], (path - np.minimum.accumulate(path)).max(), atol=1e-6)
    assert np.isclose(f["G34"][0], min(0.0, R.min()), atol=1e-6)
    assert np.isclose(f["G36"][0], f["G10"][0], atol=1e-5)  # resid == rb here
    assert np.isclose(f["G07"][0], 29 / 239) and np.isclose(f["G08"][0], 119 / 239)


def test_hand_semivar_signed_volume_bigflow() -> None:
    p0 = 10.0
    price = np.full(240, 10.0)
    price[10] = 10.1  # +1% then back
    mins = _flat_day(p0, price, vol=100.0)
    mins["volume"][0, 11] = 1000.0  # the up-move minute (col 11 = minute index 10) has big volume
    mins["amount"] = mins["volume"] * mins["close"]
    f = daily_features(_blocks_from(price, p0), _idx(), mins)
    up, dn = np.log(1.01) ** 2, np.log(1.01) ** 2
    assert np.isclose(f["G14"][0], np.log((up + 1e-12) / (dn + 1e-12)), atol=1e-6)  # symmetric -> 0
    # signed volume: +1000 (up minute) -100 (down minute) over total
    tot = 239 * 100.0 + 1000.0
    assert np.isclose(f["G20"][0], (1000.0 - 100.0) / tot)
    # bigflow: top-24 minutes by amount include the +1000 minute; signs: +1 (big), -1 (down), 0 others
    a = mins["amount"][0, 1:]
    top = np.argsort(-a, kind="stable")[:24]
    rm = np.diff(np.log(np.r_[p0, price]))
    exp = (np.sign(rm[top]) * a[top]).sum() / a[top].sum()
    assert np.isclose(f["G23"][0], exp)


def test_hand_limit_up_board_features() -> None:
    p0, lu = 10.0, 10.89
    price = np.full(240, 10.5)
    price[50:60] = lu   # first touch at minute 50, sealed 10 minutes
    price[60:70] = 10.7  # opened
    price[70:] = lu      # resealed to the close
    mins = _flat_day(p0, price)
    f = daily_features(_blocks_from(price, p0), _idx(official_close=[lu], limit_up_px=[lu]), mins)
    assert f["G25"][0] == 1.0 and np.isclose(f["G26"][0], 50 / 239)
    assert f["G27"][0] == 1.0  # one sealed -> open transition after first touch
    assert np.isclose(f["G28"][0], (240 - 50 - 10) / (240 - 50))
    assert f["G29"][0] == 1.0 and f["G43"][0] == 0.0


def test_hand_smart_money_tail_midday_onepr() -> None:
    p0 = 10.0
    price = np.full(240, 10.0)
    price[100] = 10.2          # one big-return, low-volume minute
    mins = _flat_day(p0, price, vol=100.0)
    mins["volume"][0, 101] = 30.0
    mins["volume"][0, 102] = 30.0  # the reversal minute is also low volume
    mins["amount"] = mins["volume"] * mins["close"]
    f = daily_features(_blocks_from(price, p0), _idx(), mins)
    v, a = mins["volume"][0, 1:], mins["amount"][0, 1:]
    rm = np.diff(np.log(np.r_[p0, price]))
    S = np.where(v > 0, np.abs(rm) / np.sqrt(v), -np.inf)
    o = np.argsort(-S, kind="stable")
    take = (np.cumsum(v[o]) - v[o]) < 0.2 * v.sum()
    exp = np.log((a[o][take].sum() / v[o][take].sum()) / (a.sum() / v.sum()))
    assert np.isclose(f["G37"][0], exp)
    assert np.isclose(f["G31"][0], 0.0) and np.isclose(f["G33"][0], 0.0)
    f2 = daily_features(_blocks_from(price, p0), _idx(one_price=[True], official_close=[9.5], ref_prev_close=[9.9]), mins)
    assert f2["G44"][0] == -1.0


def _pass1_panel(n_days: int = 40, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for s in ("A", "B", "C"):
        for i in range(n_days):
            r = {"symbol": s, "date": dt.date(2020, 1, 1) + dt.timedelta(days=i), "in_meta": True, "meta_eligible": True,
                 "anomaly_any": bool(i % 13 == 7), "post_close_auction": bool(i % 2)}
            for g in DAILY_IDS:
                if g != "G30":  # like real pass-1 output: G30 is produced in pass 2
                    r[col(g)] = float(rng.normal())
            r.update(v930=float(rng.uniform(1e4, 1e5)), R47=float(rng.normal()), vr_daily=float(rng.uniform(0.5, 2)),
                     b_n=48.0, b_sx=float(rng.normal()), b_sy=float(rng.normal()), b_sxx=float(rng.uniform(1, 2)), b_sxy=float(rng.normal()))
            rows.append(r)
    return pl.DataFrame(rows)


def test_pass2_causal_and_append_invariant() -> None:
    p = _pass1_panel()
    full = panel_pass2(p).sort(["symbol", "date"])
    cut = dt.date(2020, 1, 1) + dt.timedelta(days=30)
    feat = [c for c in full.columns if c.startswith("G")]
    poisoned = p.with_columns([pl.when(pl.col("date") >= cut).then(pl.col(c) * 1e6 + 7).otherwise(pl.col(c)).alias(c)
                               for c in [col(g) for g in DAILY_IDS if g != "G30"] + ["v930", "R47", "vr_daily"] + BETA_COLS])
    a = full.filter(pl.col("date") < cut).select(feat)
    b = panel_pass2(poisoned).sort(["symbol", "date"]).filter(pl.col("date") < cut).select(feat)
    t = panel_pass2(p.filter(pl.col("date") < cut)).sort(["symbol", "date"]).select(feat)
    for x in (b, t):
        for c in feat:
            assert np.allclose(a[c].to_numpy().astype(float), x[c].to_numpy().astype(float), equal_nan=True), c


def test_pass2_anomaly_masking_and_g30() -> None:
    p = _pass1_panel()
    out = panel_pass2(p).sort(["symbol", "date"])
    an = out["anomaly_any"].to_numpy()
    assert out.filter(pl.col("anomaly_any"))[col("G01")].null_count() == int(an.sum())
    assert out.filter(pl.col("anomaly_any"))[col("G25")].null_count() == 0  # exempt
    a = out.filter(pl.col("symbol") == "A")
    v = p.filter(pl.col("symbol") == "A")["v930"].to_numpy()
    i = 10
    if not a["anomaly_any"][i]:
        assert np.isclose(a[col("G30")][i], np.log(v[i] / np.median(v[i - 5 : i])))
    assert a[col("G30")][:3].null_count() == 3  # fewer than 3 past samples


def test_rank_range_and_groups() -> None:
    out = panel_pass2(_pass1_panel())
    feats = [c for c in out.columns if c.startswith("G")]
    r = cross_sectional_rank(out, feats)
    vals = r.select(feats).to_numpy().astype(float)
    assert np.nanmin(vals) >= -0.5 - 1e-12 and np.nanmax(vals) <= 0.5 + 1e-12


def test_refuses_2025(tmp_path) -> None:
    from research_reframe.l7.daytoken.blockg_opus import run

    with pytest.raises(Exception):
        run.main(["--start", "2024-12-01", "--end", "2025-01-31", "--out-dir", str(tmp_path / "out")])


@pytest.mark.skipif(not CACHE_OK, reason="cache month 2018-08 not built")
def test_real_limit_up_samples_2018_08_01() -> None:
    from research_reframe.l7.daytoken.cache_api import load_month

    fr = month_frame(load_month(2018, 8)).filter(pl.col("date") == dt.date(2018, 8, 1))
    exp = {  # independently checked on the dense minute bars (first touch idx, #openings, sealed frac, close sealed)
        "000409.XSHE": (12, 2, 0.9518, 1.0),
        "000498.XSHE": (95, 4, 0.9448, 1.0),
        "000422.XSHE": (15, 4, 0.1067, 0.0),
    }
    for sym, (ft, n_open, sf, cs) in exp.items():
        r = fr.filter(pl.col("symbol") == sym).row(0, named=True)
        assert r[col("G25")] == 1.0, sym
        assert np.isclose(r[col("G26")], ft / 239), sym
        assert r[col("G27")] == n_open, sym
        assert np.isclose(r[col("G28")], sf, atol=1e-3), sym
        assert r[col("G29")] == cs, sym


def test_streaming_by_year_equals_whole_panel() -> None:
    rows = []
    rng = np.random.default_rng(9)
    for s in ("A", "B"):
        for i in range(70):  # spans 2019-12 .. 2020-02 so the year boundary is crossed
            if s == "B" and 20 <= i < 45:
                continue  # B absent across the boundary (carry must keep its old rows)
            r = {"symbol": s, "date": dt.date(2019, 12, 1) + dt.timedelta(days=i), "in_meta": True, "meta_eligible": True,
                 "anomaly_any": bool(i % 11 == 3), "post_close_auction": True}
            for g in DAILY_IDS:
                if g != "G30":
                    r[col(g)] = float(rng.normal())
            r.update(v930=float(rng.uniform(1e4, 1e5)), R47=float(rng.normal()), vr_daily=float(rng.uniform(0.5, 2)),
                     b_n=48.0, b_sx=float(rng.normal()), b_sy=float(rng.normal()), b_sxx=float(rng.uniform(1, 2)), b_sxy=float(rng.normal()))
            rows.append(r)
    p = pl.DataFrame(rows)
    whole = panel_pass2(p).sort(["symbol", "date"])
    years = [(y, p.filter(pl.col("date").dt.year() == y)) for y in (2019, 2020)]
    streamed = pl.concat([o for _, o in pass2_streaming(years)]).sort(["symbol", "date"])
    feat = [c for c in whole.columns if c.startswith("G")]
    assert streamed.height == whole.height
    for c in feat:
        assert np.allclose(whole[c].to_numpy().astype(float), streamed[c].to_numpy().astype(float), equal_nan=True), c


def test_g30_zero_auction_volume_counts_as_sample() -> None:
    rows = []
    vals = [0.0, 0.0, 100.0, 0.0, 200.0, 50.0, 0.0, 300.0]
    for i, v in enumerate(vals):
        r = {"symbol": "A", "date": dt.date(2020, 1, 1) + dt.timedelta(days=i), "in_meta": True, "meta_eligible": True,
             "anomaly_any": False, "post_close_auction": True}
        for g in DAILY_IDS:
            if g != "G30":
                r[col(g)] = 0.1
        r.update(v930=v, R47=0.0, vr_daily=1.0, b_n=48.0, b_sx=0.0, b_sy=0.0, b_sxx=1.0, b_sxy=0.0)
        rows.append(r)
    out = panel_pass2(pl.DataFrame(rows)).sort("date")
    g = out[col("G30")].to_list()
    # t=5: past vals[0:5] = [0,0,100,0,200] -> median 0 -> NaN;  t=7: past vals[2:7] = [100,0,200,50,0] -> median 50
    assert g[5] is None
    assert np.isclose(g[7], np.log(300.0 / 50.0))
    assert g[6] is None  # v930_t = 0 -> log undefined
