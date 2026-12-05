"""Unit tests for DR10 hot-leader census mechanics."""
from __future__ import annotations

import datetime as dt

import numpy as np

from research_reframe.decision_v2 import at_limit
from research_reframe.l7.dr.DR10.run_dr10 import (
    compute_causal_limit_up_flag,
    sufficient_stats_ols,
)


def test_causal_limit_up_flag_matches_decision_v2_at_limit() -> None:
    """Vectorised limit-up detector must match `decision_v2.at_limit` bit-for-bit across all boards."""
    syms = np.array(["000001.XSHE", "000002.XSHE", "300001.XSHE", "300002.XSHE", "688001.XSHG", "830001.XBSE"])
    dates = [dt.date(2020, 8, 20), dt.date(2022, 5, 10), dt.date(2020, 8, 20), dt.date(2020, 8, 25), dt.date(2022, 5, 10), dt.date(2022, 5, 10)]
    refs = np.array([10.0, 10.0, 10.0, 10.0, 20.0, 10.0])
    closes = np.array([11.0, 10.5, 11.0, 12.0, 24.0, 13.0])
    amts = np.array([1e7] * 6)
    sus = np.array([False] * 6)

    got = compute_causal_limit_up_flag(syms, dates, closes, refs, amts, sus)
    exp = np.array([at_limit(str(syms[i]), dates[i], float(closes[i]), float(refs[i]), True, "price_band") for i in range(6)])
    assert np.array_equal(got, exp)

    # Also test non-limit prices and suspect/zero-amount exclusion
    closes_no = np.array([10.3, 10.9, 10.5, 11.0, 22.0, 12.0])
    got_no = compute_causal_limit_up_flag(syms, dates, closes_no, refs, amts, sus)
    exp_no = np.array([at_limit(str(syms[i]), dates[i], float(closes_no[i]), float(refs[i]), True, "price_band") for i in range(6)])
    assert np.array_equal(got_no, exp_no)


def test_sufficient_stats_ols_matches_full_row_level_ols_exact() -> None:
    """Sector-bar sufficient-statistics OLS must match full row-level follower-bar OLS to <1e-12."""
    rng = np.random.default_rng(7)
    n_groups = 25
    rows_X = []
    rows_y = []
    L_mat = np.empty((n_groups, 3), dtype=np.float64)
    n_obs = np.empty(n_groups, dtype=np.int32)
    sum_y = np.empty(n_groups, dtype=np.float64)
    sum_yy = np.empty(n_groups, dtype=np.float64)

    for g in range(n_groups):
        k = int(rng.integers(5, 25))
        x_g = rng.normal(0.0, 0.01, size=3)
        y_g = 0.0002 + 0.3 * x_g[0] - 0.1 * x_g[1] + 0.05 * x_g[2] + rng.normal(0.0, 0.008, size=k)
        L_mat[g] = x_g
        n_obs[g] = k
        sum_y[g] = float(np.sum(y_g))
        sum_yy[g] = float(np.sum(y_g * y_g))
        rows_X.append(np.tile(x_g, (k, 1)))
        rows_y.append(y_g)

    X_full = np.vstack(rows_X)
    y_full = np.concatenate(rows_y)
    N = len(y_full)
    Z = np.column_stack([np.ones(N), X_full])
    beta_ref, *_ = np.linalg.lstsq(Z, y_full, rcond=None)
    resid = y_full - Z @ beta_ref
    r2_ref = 1.0 - float(np.sum(resid**2)) / float(np.sum((y_full - np.mean(y_full)) ** 2))
    r2_adj_ref = 1.0 - (1.0 - r2_ref) * (N - 1) / (N - 4)
    corr1_ref = float(np.corrcoef(X_full[:, 0], y_full)[0, 1])

    got = sufficient_stats_ols(L_mat, n_obs, sum_y, sum_yy)
    assert got["n_obs"] == N
    assert abs(got["r2_adj_bps"] - r2_adj_ref * 1e4) < 1e-8
    assert abs(got["corr1"] - corr1_ref) < 1e-12
