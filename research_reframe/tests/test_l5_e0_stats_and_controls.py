"""Unit tests for time-decay weights, within-day negative control, HAC/Holm/TOST, and split wrapper."""
from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl
import pytest

from research_reframe.benchmark import hac, split_masks
from research_reframe.l5.e0.runner import split_masks_train_valid
from research_reframe.l5.e0.stats import (
    hac_stats,
    holm_adjust,
    shuffle_labels_within_day,
    time_decay_weights,
    tost_conclusion,
    tost_stats,
)


def test_time_decay_weights_exact_half_life():
    """Weights decay by exactly 0.5 per 365.25 days and normalize to mean 1.0."""
    d_max = dt.date(2023, 12, 29)
    # 0, 1, 2, 3 years back (using exact integer days closest to 365.25 multiples -> 1461 days = 4*365.25 exact!)
    d_4y = d_max - dt.timedelta(days=1461)
    d_2y = d_max - dt.timedelta(days=730)
    dates = [d_4y, d_2y, d_max]
    w = time_decay_weights(dates, half_life_days=365.25, normalize_mean=True)

    assert w.dtype == np.float32
    assert float(w.mean()) == pytest.approx(1.0, rel=1e-6)
    # 1461 / 365.25 == 4.0 exactly -> w[max] / w[4y] == 16.0
    assert float(w[2] / w[0]) == pytest.approx(16.0, rel=1e-5)
    # 730 / 365.25 -> 2 ** (730 / 365.25)
    assert float(w[2] / w[1]) == pytest.approx(2.0 ** (730.0 / 365.25), rel=1e-5)
    assert w[0] < w[1] < w[2]

    # Exact 1-year half-life check with half_life_days=365.0
    w365 = time_decay_weights([dt.date(2022, 1, 1), dt.date(2023, 1, 1)], half_life_days=365.0, normalize_mean=False)
    assert float(w365[1]) == pytest.approx(1.0)
    assert float(w365[0]) == pytest.approx(0.5)


def test_negative_control_shuffles_strictly_within_day():
    """Negative control must permute labels strictly within each day, preserving per-day multisets."""
    n_days, per_day = 20, 200
    days = np.repeat(np.arange(n_days), per_day)
    # Make each day have a distinct value offset so any cross-day leakage is immediately caught
    y = days.astype(np.float64) * 10.0 + np.tile(np.linspace(-0.5, 0.5, per_day), n_days)

    y_shuf = shuffle_labels_within_day(days, y, seed=20261128)
    y_shuf_same = shuffle_labels_within_day(days, y, seed=20261128)
    y_shuf_diff = shuffle_labels_within_day(days, y, seed=20261129)

    np.testing.assert_array_equal(y_shuf, y_shuf_same)
    assert not np.array_equal(y_shuf, y_shuf_diff)

    corrs = []
    for d in range(n_days):
        idx = np.flatnonzero(days == d)
        # Exact multiset preserved within day d (zero cross-day mixing)
        np.testing.assert_array_equal(np.sort(y[idx]), np.sort(y_shuf[idx]))
        # Must not remain identical to original order
        assert not np.array_equal(y[idx], y_shuf[idx])
        corrs.append(np.corrcoef(y[idx], y_shuf[idx])[0, 1])
    assert abs(float(np.mean(corrs))) < 0.08


def test_hac_holm_and_tost_math():
    """Verify HAC6 matches benchmark.hac, Holm is monotone step-down, and TOST matches 90% CI."""
    rng = np.random.default_rng(42)
    x = rng.normal(0.002, 0.02, size=500)
    st = hac_stats(x, lags=6)
    assert st["t"] == pytest.approx(hac(x, lags=6), rel=1e-12)
    assert st["days"] == 500
    assert st["mean"] / st["se"] == pytest.approx(st["t"], rel=1e-12)

    # Holm step-down check: p = [0.005, 0.02, 0.015, 0.50]
    # Sorted: 0.005*4=0.02, 0.015*3=0.045, 0.02*2=0.04 -> cummax -> 0.045, 0.50*1=0.50
    hp = holm_adjust([0.005, 0.02, 0.015, 0.50])
    assert hp == pytest.approx([0.02, 0.045, 0.045, 0.50], rel=1e-12)

    # TOST check: mean=0.0005, se=0.001 -> 90% CI = [-0.00114, +0.00214] strictly inside (-0.004, +0.004)
    ts_eq = tost_stats(0.0005, 0.001, eq_bound=0.004)
    assert ts_eq["tost_p"] < 0.05
    assert ts_eq["ci90_lo"] > -0.004 and ts_eq["ci90_hi"] < 0.004
    assert "Equivalent" in tost_conclusion(0.0005, 0.80, ts_eq["tost_p"])

    # TOST non-equivalent: mean=0.0035, se=0.001 -> 90% CI crosses +0.004
    ts_hi = tost_stats(0.0035, 0.001, eq_bound=0.004)
    assert ts_hi["tost_p"] > 0.05
    assert tost_conclusion(0.0035, 0.001, ts_hi["tost_p"]) == "Significant gain"


def test_split_masks_train_valid_matches_benchmark_without_test_rows():
    """split_masks_train_valid must match benchmark.split_masks identically and reject test-year rows."""
    # Build synthetic 4-year daily calendar (2021-2024), 40 days per year
    rows = []
    day_id = 0
    for yr in (2021, 2022, 2023, 2024):
        base = dt.date(yr, 1, 5)
        for k in range(40):
            rows.append((base + dt.timedelta(days=k * 5), day_id, day_id + 6))
            day_id += 1
    full = pl.DataFrame(rows, schema={"date": pl.Date, "day_id": pl.Int64, "label_end": pl.Int64}, orient="row")

    # Fold 2024: train <= 2022, valid = 2023, test = 2024
    tr_ref, va_ref, _ = split_masks(full, 2024, embargo=6)
    pre_test = full.filter(pl.col("date") < dt.date(2024, 1, 1))
    tr_new, va_new = split_masks_train_valid(pre_test, 2024, embargo=6)

    n = len(pre_test)
    np.testing.assert_array_equal(tr_new, tr_ref[:n])
    np.testing.assert_array_equal(va_new, va_ref[:n])

    # Must refuse any frame containing test-year rows
    with pytest.raises(ValueError, match="2024-01-01"):
        split_masks_train_valid(full, 2024, embargo=6)
