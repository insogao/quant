"""Unit tests for L7 Module A (I025 / E020): causal rolling max, 5-grade percentiles, whole-day sampling, 11d purge."""
from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl

from research_reframe.l7.A.run_a import (
    assign_tail_grades_by_day,
    causal_rolling_max_2d,
    compute_hold_resid10_truncated,
    compute_ndcg_at_k_by_day,
    group_counts_from_sorted_days,
    select_whole_days_matching_size,
)


def test_causal_rolling_max_matches_naive_exact() -> None:
    rng = np.random.default_rng(123)
    x = rng.normal(10.0, 2.0, size=(7, 85)).astype(np.float32)
    x[rng.random(x.shape) < 0.15] = -np.inf
    for w in (1, 5, 20, 60, 120):
        got = causal_rolling_max_2d(x, w)
        exp = np.empty_like(x)
        for s in range(x.shape[0]):
            for t in range(x.shape[1]):
                lo = max(0, t - w + 1)
                exp[s, t] = np.max(x[s, lo : t + 1])
        assert np.array_equal(got, exp), f"Mismatch for window={w}"


def test_five_tail_refined_grades_distribution() -> None:
    # 1,000 stocks on 2 days -> exact counts: 500 (g0), 300 (g1), 150 (g2), 40 (g3), 10 (g4)
    d = np.r_[np.zeros(1000, dtype=np.int32), np.ones(1000, dtype=np.int32)]
    y = np.r_[np.arange(1000, dtype=np.float64), np.arange(1000, dtype=np.float64)[::-1]]
    g = assign_tail_grades_by_day(d, y)
    for day_v in (0, 1):
        sub = g[d == day_v]
        assert np.sum(sub == 0) == 500
        assert np.sum(sub == 1) == 300
        assert np.sum(sub == 2) == 150
        assert np.sum(sub == 3) == 40
        assert np.sum(sub == 4) == 10

    # Perfect ranking must give NDCG@50 == 1.0
    nd = compute_ndcg_at_k_by_day(d, y, y, k=50)
    assert np.allclose(nd["ndcg"].to_numpy(), 1.0, atol=1e-12)


def test_whole_day_subsampling_keeps_queries_intact() -> None:
    # 200 days x 100 stocks = 20,000 rows; target 5,000 rows -> ~50 intact whole days
    days_all = np.repeat(np.arange(200, dtype=np.int32), 100)
    all_idx = np.arange(len(days_all), dtype=np.int64)
    sel, chosen_days = select_whole_days_matching_size(all_idx, days_all, target_rows=5000)
    assert len(chosen_days) == 50
    assert len(sel) == 5000
    counts = group_counts_from_sorted_days(days_all[sel])
    assert np.all(counts == 100), "Every sampled day must keep 100% of stocks (intact query!)"


def test_hold_resid10_truncated_zero_boundary_leakage() -> None:
    # 25 days x 3 symbols; days >= 14 (day_id + 11 > 24) MUST be NaN
    dates = [dt.date(2022, 1, 4) + dt.timedelta(days=k) for k in range(25)]
    rows = []
    for sym, mult in (("A", 1.01), ("B", 1.02), ("C", 1.03)):
        px = 10.0
        for d_i, d in enumerate(dates):
            rows.append(
                {
                    "symbol": sym,
                    "date": d,
                    "day_id": d_i,
                    "open": px,
                    "factor": 1.0,
                    "amount": 1e7,
                    "suspect_action": False,
                }
            )
            px *= mult
    df = pl.DataFrame(rows)
    r10 = compute_hold_resid10_truncated(df)
    day_arr = df["day_id"].to_numpy()
    assert np.all(np.isnan(r10[day_arr + 11 > 24]))
    assert np.all(np.isfinite(r10[day_arr + 11 <= 24]))
    # Cross-sectional mean of hold_resid10 on valid day 0 must be 0
    assert abs(np.mean(r10[day_arr == 0])) < 1e-6
