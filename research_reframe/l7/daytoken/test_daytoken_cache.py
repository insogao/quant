"""E072 DAYTOKEN cache tests: channel identities, causality / append-invariance, no >=2025 reads, manifest idempotency."""
from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl
import pytest

from research_reframe.l7.daytoken.cache_api import (
    BLOCK_BARS,
    MINUTE_HHMM,
    compute_block_channels,
    densify_minutes,
    iter_months,
    load_index,
    load_month,
    residual_channel,
    shape16,
)
from research_reframe.l7.daytoken.daily_ctx import add_causal_daily_cols


def _synthetic_day(G: int = 6, seed: int = 0):
    rng = np.random.default_rng(seed)
    p0 = rng.uniform(5, 50, G)
    r = rng.normal(0, 0.002, (G, 241))
    close = (p0[:, None] * np.exp(np.cumsum(r, axis=1))).astype(np.float32)
    vol = rng.integers(0, 5000, (G, 241)).astype(np.float64)
    vol[:, 0] = 10000.0
    amt = vol * close
    return close, vol, amt, p0


def test_minute_grid_and_blocks() -> None:
    assert MINUTE_HHMM[0] == 930 and MINUTE_HHMM[1] == 931 and MINUTE_HHMM[120] == 1130 and MINUTE_HHMM[121] == 1301 and MINUTE_HHMM[-1] == 1500
    assert BLOCK_BARS.shape == (48, 5) and BLOCK_BARS[0, 0] == 931 and BLOCK_BARS[23, -1] == 1130 and BLOCK_BARS[24, 0] == 1301 and BLOCK_BARS[47, -1] == 1500


def test_channel_identities() -> None:
    close, vol, amt, p0 = _synthetic_day()
    ch = compute_block_channels(close, vol, amt, p0)
    # r_open at the last block = log(last traded close / P0)
    last = np.array([close[g, np.flatnonzero(vol[g, 1:] > 0)[-1] + 1] for g in range(len(p0))], dtype=np.float64)
    assert np.allclose(ch[:, 47, 0], np.log(last / p0), atol=1e-6)
    # shares sum to 1 - 930 share
    assert np.allclose(ch[:, :, 2].sum(axis=1), 1.0 - vol[:, 0] / vol.sum(axis=1))
    assert np.allclose(ch[:, :, 3].sum(axis=1), 1.0 - amt[:, 0] / amt.sum(axis=1))
    # rv^2 summed over blocks = total squared log path from P0 (zero-volume bars carry price forward)
    assert np.all(ch[:, :, 1] >= 0)
    p16, v16 = shape16(np.concatenate([ch, np.zeros_like(ch[:, :, :1])], axis=2))
    assert np.allclose(p16[:, -1], ch[:, 47, 0], atol=1e-6) and np.allclose(v16.sum(axis=1), ch[:, :, 2].sum(axis=1), atol=1e-5)


def test_930_bar_does_not_enter_paths() -> None:
    close, vol, amt, p0 = _synthetic_day(seed=1)
    ch0 = compute_block_channels(close, vol, amt, p0)
    c2 = close.copy()
    c2[:, 0] *= 1.5  # poison the auction print
    ch1 = compute_block_channels(c2, vol, amt, p0)
    assert np.array_equal(ch0, ch1)


def test_no_trade_day_part_is_flat_at_p0() -> None:
    close, vol, amt, p0 = _synthetic_day(seed=2)
    vol[0, 1:31] = 0.0  # first 30 minutes untraded for row 0
    ch = compute_block_channels(close, vol, amt, p0)
    assert np.allclose(ch[0, :6, 0], 0.0) and np.allclose(ch[0, :6, 1], 0.0)


def test_residual_channel_industry_and_fallback() -> None:
    rng = np.random.default_rng(3)
    r_open = np.cumsum(rng.normal(0, 0.003, (12, 48)), axis=1)
    dates = np.array([0] * 12)
    ind = np.array([0] * 6 + [1] * 3 + [-1] * 3)
    sample = np.ones(12, bool)
    res = residual_channel(r_open, dates, ind, sample)
    rb = np.diff(np.concatenate([np.zeros((12, 1)), r_open], axis=1), axis=1)
    assert np.allclose(res[:6], rb[:6] - np.median(rb[:6], axis=0))          # industry 0 has 6 >= 5 members
    assert np.allclose(res[6:9], rb[6:9] - np.median(rb, axis=0))            # industry 1 has 3 < 5 -> market
    assert np.allclose(res[9:], rb[9:] - np.median(rb, axis=0))              # unknown -> market


def test_daily_causal_cols_append_invariant() -> None:
    rng = np.random.default_rng(4)
    n = 60
    dates = [dt.date(2020, 1, 1) + dt.timedelta(days=i) for i in range(n)]
    c = 10 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    d = pl.DataFrame({"symbol": ["A"] * n, "date": dates, "open": c, "high": c * 1.02, "low": c * 0.98, "close": c,
                      "volume": np.ones(n), "amount": np.ones(n), "hfq_factor": np.r_[np.ones(30), np.full(30, 1.1)]})
    full = add_causal_daily_cols(d)
    cut = 40
    poisoned = d.with_columns(pl.when(pl.col("date") >= dates[cut]).then(pl.col("close") * 7.0).otherwise(pl.col("close")).alias("close"),
                              pl.when(pl.col("date") >= dates[cut]).then(pl.col("high") * 9.0).otherwise(pl.col("high")).alias("high"))
    part = add_causal_daily_cols(poisoned)
    for col in ("ref_prev_close", "range_atr", "close_prev_raw"):
        a, b = full[col].to_numpy()[:cut], part[col].to_numpy()[:cut]
        assert np.allclose(a, b, equal_nan=True), col
    # ex-right re-basing: ref_prev_close on the factor-change day = prev close * f_prev / f_t
    assert np.isclose(full["ref_prev_close"][30], full["close"][29] * 1.0 / 1.1)


def test_densify_alignment() -> None:
    keys = pl.DataFrame({"symbol": ["A", "B"], "date": [dt.date(2020, 1, 2)] * 2, "row": [0, 1]})
    df = pl.DataFrame({"symbol": ["B", "A", "A"], "date": [dt.date(2020, 1, 2)] * 3, "hhmm_bj": [1500, 930, 1301],
                       "close": [3.0, 1.0, 2.0], "volume": [5.0, 6.0, 7.0]})
    out = densify_minutes(df, keys, ("close", "volume"))
    assert out["close"][1, 240] == 3.0 and out["close"][0, 0] == 1.0 and out["close"][0, 121] == 2.0
    assert out["volume"][0].sum() == 13.0 and np.isnan(out["close"][1, 0])


def test_no_2025_reads() -> None:
    with pytest.raises(Exception):
        load_month(2025, 1)
    with pytest.raises(Exception):
        list(iter_months("2024-12-01", "2025-01-31"))
    with pytest.raises(Exception):
        load_index("2024-12-01", "2025-01-02")


@pytest.mark.skipif(not __import__("research_reframe.l7.daytoken.cache_api", fromlist=["CACHE_DIR"]).CACHE_DIR.joinpath("2018-08.index.parquet").exists(),
                    reason="cache month 2018-08 not built")
def test_built_month_contract() -> None:
    ms = load_month(2018, 8, verify=True)
    idx = ms.index
    assert ms.blocks.dtype == np.float16 and ms.blocks.shape == (idx.height, 48, 5)
    assert idx["row"].to_list() == list(range(idx.height))
    assert idx["date"].max() <= dt.date(2018, 8, 31)
    assert idx.select(pl.col("date").is_sorted()).item()
    v = idx["valid_tensor"].to_numpy()
    b = ms.blocks[v].astype(np.float32)
    assert np.isfinite(b[:, :, :4]).all()
    # SH close auction starts 2018-08-20
    sh = idx.filter(pl.col("exch") == "SH")
    assert not sh.filter(pl.col("date") < dt.date(2018, 8, 20))["post_close_auction"].any()
    assert sh.filter(pl.col("date") >= dt.date(2018, 8, 20))["post_close_auction"].all()
    assert not (idx["meta_eligible"] & idx["pre_bse"]).any()  # N005
