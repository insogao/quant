"""Unit tests for `research_reframe.common.walkforward` (Step 0c/0d + poisoned-future test)."""
from __future__ import annotations

import datetime as dt

import numpy as np
import pytest
from lightgbm import LGBMRegressor

from research_reframe.common.walkforward import (
    add_calendar_months,
    build_refit_schedule,
    compute_label_end_dates,
    daily_signal_turnover,
    select_pred_indices,
    select_train_indices,
    verify_poisoned_future_invariance,
)


def _synth_calendar(start: dt.date, n_days: int) -> np.ndarray:
    out: list[dt.date] = []
    d = start
    while len(out) < n_days:
        if d.weekday() < 5:
            out.append(d)
        d += dt.timedelta(days=1)
    return np.array(out, dtype="datetime64[D]")


def _make_synth_panel(n_days: int = 550, n_syms: int = 25, seed: int = 42):
    rng = np.random.default_rng(seed)
    cal = _synth_calendar(dt.date(2020, 1, 2), n_days)
    row_dates = np.repeat(cal, n_syms)
    symbols = np.tile(np.array([f"000{i:03d}.XSHE" for i in range(n_syms)]), n_days)
    X = rng.normal(0.0, 1.0, size=(len(row_dates), 12)).astype(np.float32)
    y = (0.3 * X[:, 0] - 0.2 * X[:, 1] + rng.normal(0.0, 0.5, size=len(row_dates))).astype(np.float32)
    # Inject NaN labels on ~5% of eligible rows (Step 0d check!)
    nan_mask = rng.random(len(row_dates)) < 0.05
    y[nan_mask] = np.nan
    eligible = rng.random(len(row_dates)) > 0.03
    led_h5 = compute_label_end_dates(row_dates, cal, horizon_trading_days=6)
    led_h10 = compute_label_end_dates(row_dates, cal, horizon_trading_days=11)
    return cal, row_dates, symbols, X, y, eligible, led_h5, led_h10


def test_label_end_strict_cutoff_h5_and_h10() -> None:
    cal, row_dates, _, _, y, eligible, led_h5, led_h10 = _make_synth_panel()
    t_k = dt.date(2022, 1, 4)
    fc = dt.date(2020, 4, 10)
    y_ok = np.isfinite(y)

    tr5, _ = select_train_indices(row_dates, led_h5, eligible, y_ok, t_k, "expanding", fc_start=fc)
    tr10, _ = select_train_indices(row_dates, led_h10, eligible, y_ok, t_k, "expanding", fc_start=fc)
    assert len(tr5) > 0 and len(tr10) > 0
    assert np.all(led_h5[tr5] < np.datetime64(t_k, "D"))
    assert np.all(led_h10[tr10] < np.datetime64(t_k, "D"))
    # h10 cutoff must be strictly earlier than h5 cutoff by 5 trading days
    assert row_dates[tr10].max() < row_dates[tr5].max()


def test_stale_equal_rows_and_exp_weights() -> None:
    cal, row_dates, _, _, y, eligible, led_h5, _ = _make_synth_panel(n_days=600)
    t_k = dt.date(2022, 1, 4)
    fc = dt.date(2020, 4, 10)
    y_ok = np.isfinite(y)

    tr_3m, w_3m = select_train_indices(row_dates, led_h5, eligible, y_ok, t_k, "3m", fc_start=fc)
    tr_stale, w_stale = select_train_indices(row_dates, led_h5, eligible, y_ok, t_k, "stale_3m_12m", fc_start=fc)
    assert len(tr_stale) == len(tr_3m)
    assert np.all(led_h5[tr_stale] < np.datetime64(add_calendar_months(t_k, -12), "D"))
    assert np.allclose(w_3m, 1.0) and np.allclose(w_stale, 1.0)

    tr_exp, w_hl3 = select_train_indices(row_dates, led_h5, eligible, y_ok, t_k, "exp_hl3", fc_start=fc)
    assert abs(float(np.mean(w_hl3)) - 1.0) < 1e-4
    # Most recent date must have strictly higher weight than oldest date
    assert w_hl3[np.argmax(row_dates[tr_exp])] > w_hl3[np.argmin(row_dates[tr_exp])] * 4.0


def test_prediction_universe_independent_of_label_finiteness() -> None:
    cal, row_dates, _, _, y, eligible, _, _ = _make_synth_panel()
    t_k = dt.date(2021, 10, 1)
    t_next = dt.date(2021, 11, 1)
    pred_idx = select_pred_indices(row_dates, eligible, t_k, t_next)
    # Must include eligible rows whose future label y is NaN!
    assert np.any(~np.isfinite(y[pred_idx]))


def test_poisoned_future_invariance_lgbm_bit_identical() -> None:
    cal, row_dates, _, X, y, eligible, led_h5, _ = _make_synth_panel(n_days=500, n_syms=30, seed=99)
    t_k = dt.date(2021, 9, 1)
    t_next = dt.date(2021, 10, 1)
    fc = dt.date(2020, 4, 10)

    def _fit_pred_lgbm(tr_idx, tr_w, pr_idx, X_mat, y_vec):
        m = LGBMRegressor(
            n_estimators=25,
            num_leaves=15,
            min_child_samples=50,
            learning_rate=0.05,
            random_state=42,
            n_jobs=4,
            deterministic=True,
            force_col_wise=True,
            verbosity=-1,
        )
        m.fit(X_mat[tr_idx], y_vec[tr_idx], sample_weight=tr_w)
        return m.predict(X_mat[pr_idx])

    for win in ("3m", "expanding", "exp_hl6", "stale_3m_12m"):
        res = verify_poisoned_future_invariance(
            row_dates, led_h5, eligible, X, y, t_k, t_next, win, _fit_pred_lgbm, fc_start=fc, atol=0.0
        )
        assert res["bit_identical"] is True
        assert res["max_abs_diff"] == 0.0
        assert res["n_poisoned_y"] > 0 and res["n_poisoned_x"] > 0


def test_schedule_and_max_date_guard() -> None:
    cal = _synth_calendar(dt.date(2021, 1, 4), 300)
    folds_m = build_refit_schedule(cal, dt.date(2021, 7, 1), dt.date(2021, 12, 31), step="monthly")
    folds_w = build_refit_schedule(cal, dt.date(2021, 7, 1), dt.date(2021, 12, 31), step="weekly")
    assert len(folds_m) == 6
    assert 24 <= len(folds_w) <= 27
    with pytest.raises(ValueError, match="MAX_ALLOWED_DATE"):
        build_refit_schedule(cal, dt.date(2024, 1, 1), dt.date(2025, 1, 15), step="monthly")

    # Quick sanity on daily_signal_turnover
    rng = np.random.default_rng(7)
    d_arr = np.repeat(cal[:10], 50)
    s_arr = np.tile(np.array([f"S{i:03d}" for i in range(50)]), 10)
    p_const = np.tile(np.linspace(0, 1, 50), 10)
    ac = daily_signal_turnover(d_arr, s_arr, p_const)
    assert ac["rank_autocorr"] > 0.999
