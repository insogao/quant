"""Unit tests for V1.1 §3.1 (`export_b6_features.py`).

Cheap synthetic tests always run. The two real-data checks are skipped by default: this box only has ~5 GB of
commit left (known memory leak), so the heavy `_load_daily_matrices()` runs happen after the VM reboot.
Enable them with `QUANT_RUN_HEAVY_TESTS=1` (see the L9 hand-off note).
"""
from __future__ import annotations

import datetime as dt
import gc
import os

import numpy as np
import polars as pl
import pytest

from research_reframe.l7.patterns.export_b6_features import (
    build_table,
    combine_b6,
    compute_b6_features,
    map_1455_onto_grid,
)


def heavy_enabled() -> bool:
    return os.environ.get("QUANT_RUN_HEAVY_TESTS", "").strip() in ("1", "true", "yes")


def _synthetic_D(T: int = 40, S: int = 3, seed: int = 7) -> dict:
    """Rising daily bars so the TDX brick is non-zero after a short warm-up; all cells eligible."""
    rng = np.random.default_rng(seed)
    closes = 10.0 * np.exp(np.cumsum(np.full((T, S), 0.012) + rng.normal(0.0, 0.004, size=(T, S)), axis=0))
    hi = closes * 1.01
    lo = closes * 0.99
    dates = [dt.date(2013, 1, 1) + dt.timedelta(days=i) for i in range(T)]
    symbols = [f"00000{i}.XSHE" for i in range(S)]
    return {
        "dates": dates,
        "symbols": symbols,
        "factor": np.ones((T, S)),
        "hi_adj": hi,
        "lo_adj": lo,
        "cl_adj": closes,
        "amount": rng.uniform(1e7, 5e7, size=(T, S)),
        "elig_base": np.ones((T, S), dtype=bool),
    }


def _zeros(T: int, S: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    z = np.zeros((T, S), dtype=np.float64)
    return z, z.copy(), z.copy()


def test_v0_uses_t_minus_1_only_and_shifts_by_one_day():
    """§3.1 时点检验: changing day t's bars leaves V0[t] untouched but changes V0[t+1]."""
    D = _synthetic_D()
    T, S = D["cl_adj"].shape
    t = 25
    base = compute_b6_features(D, *_zeros(T, S))
    assert np.isfinite(base["brick_eod"][t]).all(), "synthetic series must produce a finite brick at t"

    D2 = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in D.items()}
    D2["cl_adj"][t] = D["cl_adj"][t] * 1.10
    D2["hi_adj"][t] = D["hi_adj"][t] * 1.12
    D2["lo_adj"][t] = D["lo_adj"][t] * 1.09
    moved = compute_b6_features(D2, *_zeros(T, S))

    assert not np.array_equal(moved["brick_eod"][t], base["brick_eod"][t]), "perturbation did not move the brick"
    # V0[t] only sees EOD bricks <= t-1 -> identical
    assert np.array_equal(moved["V0"][t], base["V0"][t])
    # V0[t+1] = last non-zero brick as of t -> must pick up the changed brick at t
    assert not np.array_equal(moved["V0"][t + 1], base["V0"][t + 1])
    assert np.allclose(moved["V0"][t + 1], moved["brick_eod"][t])


def test_topred_is_the_elementwise_and():
    """§3.1: TOPRED == eod_first_red AND top_high_vol, elementwise (not OR / not either)."""
    rng = np.random.default_rng(3)
    a = rng.random((9, 4)) > 0.5
    b = rng.random((9, 4)) > 0.5
    out = combine_b6(a, b)
    assert out.dtype == bool
    assert np.array_equal(out, a & b)
    assert out.sum() <= min(a.sum(), b.sum())
    with pytest.raises(ValueError):
        combine_b6(a, b[:-1])


def test_build_table_filters_elig_sorts_and_uses_requested_dtypes():
    """Only `elig_base` rows are exported; columns/dtypes/order and the date cap are the contract."""
    T, S = 6, 2
    dates = [dt.date(2014, 1, 1) + dt.timedelta(days=i) for i in range(T)]
    D = {"dates": dates, "symbols": ["000001.XSHE", "600000.XSHG"], "elig_base": np.zeros((T, S), dtype=bool)}
    D["elig_base"][1:4, 0] = True
    D["elig_base"][2:5, 1] = True
    feats = {
        "V0": np.arange(T * S, dtype=np.float64).reshape(T, S) + 0.5,
        "TOPRED": np.zeros((T, S), dtype=bool),
    }
    feats["TOPRED"][2, 0] = True
    cut = pl.DataFrame({
        "symbol": pl.Series([], dtype=pl.String),
        "pre_bse_cutoff": pl.Series([], dtype=pl.Date),
    })
    out = build_table(D, feats, cutoffs=cut)

    assert out.columns == ["symbol", "date", "V0", "TOPRED", "pre_bse"]
    assert out.height == int(D["elig_base"].sum())
    assert out.schema["V0"] == pl.Float32
    assert out.schema["TOPRED"] == pl.Int8
    assert out.schema["pre_bse"] == pl.Boolean
    assert out["date"].max() <= dt.date(2024, 12, 31)
    assert out["pre_bse"].to_list() == [False] * out.height
    assert out["TOPRED"].sum() == 1
    # sorted by (symbol, date)
    assert out.select(["symbol", "date"]).equals(out.select(["symbol", "date"]).sort(["symbol", "date"]))
    # V0 values follow the (t, s) grid, float32
    row = out.filter((pl.col("symbol") == "000001.XSHE") & (pl.col("date") == dates[2])).row(0)
    assert row[2] == np.float32(feats["V0"][2, 0])


def test_build_table_rejects_dates_after_2024_12_31():
    D = {
        "dates": [dt.date(2024, 12, 30), dt.date(2025, 1, 2)],
        "symbols": ["000001.XSHE"],
        "elig_base": np.ones((2, 1), dtype=bool),
    }
    feats = {"V0": np.zeros((2, 1)), "TOPRED": np.zeros((2, 1), dtype=bool)}
    cut = pl.DataFrame({"symbol": pl.Series([], dtype=pl.String),
                        "pre_bse_cutoff": pl.Series([], dtype=pl.Date)})
    with pytest.raises(AssertionError):
        build_table(D, feats, cutoffs=cut)


@pytest.mark.skipif(not heavy_enabled(), reason="heavy real-data check; set QUANT_RUN_HEAVY_TESTS=1 after reboot")
def test_real_month_v0_equals_the_b6_study_level_matrix():
    """§3.1: on a real sampled month, exported V0 == B6's `lvl["V0"]` cell by cell (float32)."""
    from research_reframe.l7.patterns.run_patterns import _load_daily_matrices
    from research_reframe.l7.patterns.study_b3_swing import compute_1455_brick_and_states, load_or_build_1455_table
    from research_reframe.l7.patterns.study_b4_state import compute_b4_states_2d
    from research_reframe.l7.patterns.study_b6_level import compute_b6_level_matrices

    D = _load_daily_matrices()
    df1455 = load_or_build_1455_table()
    hi, lo, px = map_1455_onto_grid(df1455, D["dates"], D["symbols"], D["d2i"], D["s2i"])
    del df1455
    fac = D["factor"]
    # Reference path: exactly what `study_b6_level.main` does (B6's own `lvl`).
    bs = compute_1455_brick_and_states(D["hi_adj"], D["lo_adj"], D["cl_adj"], hi * fac, lo * fac, px * fac)
    st_b4 = compute_b4_states_2d(D["hi_adj"], D["lo_adj"], D["cl_adj"], D["amount"])
    lvl = compute_b6_level_matrices(bs["brick_eod"], bs["brick_1455"], D["elig_base"])
    top_expected = combine_b6(bs["eod_first_red"], st_b4["top_high_vol"])
    v0_expected = lvl["V0"].astype(np.float32)
    del bs, st_b4, lvl
    gc.collect()

    feats = compute_b6_features(D, hi, lo, px)
    assert np.array_equal(feats["TOPRED"], top_expected)

    month = np.array([d.year == 2015 and d.month == 6 for d in D["dates"]], dtype=bool)
    cell = month[:, None] & D["elig_base"] & np.isfinite(v0_expected)
    assert cell.sum() > 1000
    assert np.array_equal(feats["V0"][cell].astype(np.float32), v0_expected[cell])
