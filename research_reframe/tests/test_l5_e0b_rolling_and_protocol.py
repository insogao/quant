"""Unit tests for L5 Stage E0'' quarterly rolling retrain (D3) embargo, causality, and protocol."""
from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl
import pytest

from research_reframe.dataset import FILTERS, KEY, add_filters
from research_reframe.l4.access import HOLDOUT_START
from research_reframe.l5.e0.runner import MAX_ALLOWED_DATE, MEASURES, split_masks_train_valid
from research_reframe.l5.e0.stats import holm_adjust
from research_reframe.l5.e0b.rolling import (
    DEFAULT_EMBARGO,
    assert_quarter_embargo,
    build_quarter_retrain_plan,
    fit_predict_rolling_d3,
)
from research_reframe.l5.e0b.runner import (
    PRIMARY_COMPARISONS,
    compute_single_channel_filters,
)
from research_reframe.ranking_v2 import SEED, cross_rank, sample_rows


def _build_synthetic_panel(
    years: tuple[int, ...] = (2020, 2021, 2022),
    n_stocks: int = 12,
    days_per_quarter: int = 24,
) -> pl.DataFrame:
    """Build a realistic multi-year trading calendar panel with 4 quarters per year."""
    quarter_starts = [(1, 4), (4, 1), (7, 1), (10, 8)]
    cal_dates: list[dt.date] = []
    for yr in years:
        for m, d in quarter_starts:
            cur = dt.date(yr, m, d)
            for _ in range(days_per_quarter):
                cal_dates.append(cur)
                cur += dt.timedelta(days=2)

    symbols = [f"{i:06d}.XSHE" for i in range(1, n_stocks + 1)]
    rng = np.random.default_rng(20261202)
    rows = []
    for day_id, cal_dt in enumerate(cal_dates):
        for sym in symbols:
            rows.append(
                (
                    sym,
                    cal_dt,
                    day_id,
                    day_id + 6,
                    240,
                    float(rng.uniform(1e6, 1e7)),
                    float(rng.normal(0.0, 0.03)),
                )
            )
    return pl.DataFrame(
        rows,
        schema={
            "symbol": pl.Utf8,
            "date": pl.Date,
            "day_id": pl.Int64,
            "label_end": pl.Int64,
            "bars": pl.Int32,
            "amount": pl.Float64,
            "hold_resid5": pl.Float64,
        },
        orient="row",
    ).sort(KEY)


def test_d3_quarter_retrain_strict_embargo_and_no_leakage():
    """No sample used in any quarter's retrain may have label_end >= q_start_day - embargo."""
    df = _build_synthetic_panel(years=(2020, 2021, 2022), n_stocks=10, days_per_quarter=24)
    fold_year = 2023
    val_year = 2022
    embargo = DEFAULT_EMBARGO
    cap = 6

    tr_raw, va = split_masks_train_valid(df, fold_year, embargo=embargo)
    days = df["day_id"].to_numpy()
    label_end = df["label_end"].to_numpy()
    dates = df["date"].to_numpy()
    quality = (df["bars"].to_numpy() >= 200) & (df["amount"].to_numpy() > 0)
    raw = df["hold_resid5"].to_numpy()
    eligible = quality & np.isfinite(raw)
    hashes = df.select(pl.struct("date", "symbol").hash(seed=SEED)).to_series().to_numpy()

    it_c0 = sample_rows(days, hashes, tr_raw & (days % 2 == 0) & eligible, cap=cap)
    iv = np.flatnonzero(va & eligible)
    iv = iv[np.argsort(days[iv], kind="stable")]

    plan = build_quarter_retrain_plan(
        dates=dates,
        days=days,
        label_end=label_end,
        hashes=hashes,
        eligible=eligible,
        iv=iv,
        val_year=val_year,
        embargo=embargo,
        cap=cap,
    )
    assert [sl.quarter for sl in plan] == [1, 2, 3, 4]

    # Q1 training set must be bitwise identical to C0 training set
    np.testing.assert_array_equal(plan[0].it, it_c0)

    # Disjoint & exhaustive partition of iv
    all_iv_pos = np.concatenate([sl.iv_pos for sl in plan])
    assert len(all_iv_pos) == len(iv)
    np.testing.assert_array_equal(np.sort(all_iv_pos), np.arange(len(iv)))

    # Strict embargo, even-day, and cap checks per quarter
    prev_n = 0
    for sl in plan:
        cutoff = sl.q_start_day - embargo
        assert sl.cutoff_label_end_exclusive == cutoff
        assert sl.q_start_day <= sl.min_valid_day_id

        # Core leakage check: EVERY training row has label_end strictly < q_start_day - embargo
        tr_label_ends = label_end[sl.it]
        assert np.all(tr_label_ends < cutoff), (
            f"Q{sl.quarter}: found label_end >= {cutoff}: max={tr_label_ends.max()}"
        )
        assert np.all(tr_label_ends < sl.min_valid_day_id - embargo)

        # Boundary sharpness: highest even day with label_end < cutoff IS included,
        # and no row with label_end >= cutoff is included.
        expected_max_day = max(
            d for d in np.unique(days) if (d % 2 == 0) and (d + 6 < cutoff)
        )
        assert sl.max_train_day_id == expected_max_day
        assert sl.max_train_label_end == expected_max_day + 6 < cutoff

        # Even-day subsample & per-day cap
        tr_days = days[sl.it]
        assert np.all(tr_days % 2 == 0)
        _, counts = np.unique(tr_days, return_counts=True)
        assert int(counts.max()) <= cap

        # Training window strictly expands across quarters
        assert len(sl.it) > prev_n
        prev_n = len(sl.it)


def test_d3_assert_quarter_embargo_rejects_boundary_violation():
    """Runtime embargo guard must reject label_end == q_start_day - embargo and odd days."""
    days = np.array([100, 102, 104, 106, 110, 112], dtype=np.int64)
    label_end = days + 6  # [106, 108, 110, 112, 116, 118]
    q_start_day = 120
    embargo = 6  # cutoff = 114 -> day 106 (label_end=112 < 114) OK; day 108 (label_end=114) BAD
    valid_days_q = np.array([120, 121, 122], dtype=np.int64)

    # Valid slice passes
    assert_quarter_embargo(label_end, days, np.array([0, 1, 2, 3]), q_start_day, valid_days_q, embargo=embargo)

    # Exact boundary violation: label_end == q_start_day - embargo (114 == 120 - 6)
    days_bad = np.array([106, 108], dtype=np.int64)
    le_bad = days_bad + 6  # [112, 114]
    with pytest.raises(ValueError, match="Embargo violation"):
        assert_quarter_embargo(le_bad, days_bad, np.array([0, 1]), q_start_day, valid_days_q, embargo=embargo)

    # Odd day violation
    days_odd = np.array([105], dtype=np.int64)
    le_odd = days_odd + 6  # 111 < 114, but odd day_id
    with pytest.raises(ValueError, match="Even-day"):
        assert_quarter_embargo(le_odd, days_odd, np.array([0]), q_start_day, valid_days_q, embargo=embargo)


def test_d3_fit_predict_strictly_causal_under_future_label_perturbation():
    """Corrupting labels at label_end >= Q2_start - 6 must leave D3 Q1 & Q2 predictions bitwise identical."""
    df = _build_synthetic_panel(years=(2020, 2021, 2022), n_stocks=30, days_per_quarter=24)
    fold_year = 2023
    val_year = 2022
    embargo = DEFAULT_EMBARGO

    _, va = split_masks_train_valid(df, fold_year, embargo=embargo)
    days = df["day_id"].to_numpy()
    label_end = df["label_end"].to_numpy()
    dates = df["date"].to_numpy()
    quality = (df["bars"].to_numpy() >= 200) & (df["amount"].to_numpy() > 0)
    raw = df["hold_resid5"].to_numpy()
    eligible = quality & np.isfinite(raw)
    hashes = df.select(pl.struct("date", "symbol").hash(seed=SEED)).to_series().to_numpy()

    iv = np.flatnonzero(va & eligible)
    iv = iv[np.argsort(days[iv], kind="stable")]

    plan = build_quarter_retrain_plan(
        dates=dates,
        days=days,
        label_end=label_end,
        hashes=hashes,
        eligible=eligible,
        iv=iv,
        val_year=val_year,
        embargo=embargo,
        cap=20,
    )

    rng = np.random.default_rng(77)
    n_total = len(df)
    n_feat = 6
    x_mat = rng.normal(0.0, 1.0, size=(n_total, n_feat)).astype(np.float32)
    row_to_local = np.arange(n_total, dtype=np.int32)
    y_rank_base = cross_rank(days, raw, quality)

    # Perturb all labels whose label_end >= Q2 cutoff (cannot enter Q1 or Q2 training!)
    q2_cutoff = plan[1].cutoff_label_end_exclusive
    raw_pert = raw.copy()
    future_mask = label_end >= q2_cutoff
    raw_pert[future_mask] = -raw_pert[future_mask] * 5.0 + rng.normal(0.0, 0.2, size=int(future_mask.sum()))
    y_rank_pert = cross_rank(days, raw_pert, quality)

    # Sanity: labels used for Q1 and Q2 training are unchanged; Q3 training labels ARE changed
    np.testing.assert_array_equal(y_rank_base[plan[0].it], y_rank_pert[plan[0].it])
    np.testing.assert_array_equal(y_rank_base[plan[1].it], y_rank_pert[plan[1].it])
    assert not np.array_equal(y_rank_base[plan[2].it], y_rank_pert[plan[2].it])

    ex_mask = np.ones(len(iv), dtype=bool)
    feat_names = [f"f{j}" for j in range(n_feat)]
    params = dict(num_leaves=7, min_child_samples=20)

    preds_base, meta_base = fit_predict_rolling_d3(
        fold_year=fold_year,
        plan=plan,
        feature_matrix=x_mat,
        row_to_local=row_to_local,
        y_rank_all=y_rank_base,
        raw_valid=raw[iv],
        day_valid=days[iv],
        ex_mask_valid=ex_mask,
        feature_names=feat_names,
        c0_params=params,
        c0_best_iteration=12,
        lgbm_threads=2,
    )
    preds_pert, _ = fit_predict_rolling_d3(
        fold_year=fold_year,
        plan=plan,
        feature_matrix=x_mat,
        row_to_local=row_to_local,
        y_rank_all=y_rank_pert,
        raw_valid=raw[iv],
        day_valid=days[iv],
        ex_mask_valid=ex_mask,
        feature_names=feat_names,
        c0_params=params,
        c0_best_iteration=12,
        lgbm_threads=2,
    )

    assert meta_base["early_stopping_method"] == "fixed_to_c0_fold_best_iteration"
    # Q1 and Q2 predictions must be bitwise identical under future label perturbation
    np.testing.assert_array_equal(preds_base[plan[0].iv_pos], preds_pert[plan[0].iv_pos])
    np.testing.assert_array_equal(preds_base[plan[1].iv_pos], preds_pert[plan[1].iv_pos])
    # Q3 and Q4 predictions MUST differ because Q3/Q4 retrained on earlier validation-year labels
    assert not np.array_equal(preds_base[plan[2].iv_pos], preds_pert[plan[2].iv_pos])
    assert not np.array_equal(preds_base[plan[3].iv_pos], preds_pert[plan[3].iv_pos])


def test_single_channel_filters_matches_dataset_add_filters_bitwise():
    """Memory-saving single-channel filter computation must match dataset.add_filters exactly."""
    rng = np.random.default_rng(123)
    dates = [dt.date(2022, 1, 3) + dt.timedelta(days=i) for i in range(90)]
    rows = []
    for sym in ("000001.XSHE", "000002.XSHE", "600000.XSHG"):
        for d in dates:
            rows.append(
                (
                    sym,
                    d,
                    float(rng.normal(0.0, 0.02)),
                    float(rng.uniform(12.0, 18.0)),
                    float(rng.uniform(0.005, 0.04)),
                )
            )
    df = pl.DataFrame(
        rows,
        schema={"symbol": pl.Utf8, "date": pl.Date, "ret1": pl.Float32, "log_amount": pl.Float32, "rv": pl.Float32},
        orient="row",
    ).sort(KEY)

    ref = add_filters(df).select(FILTERS)
    parts = [compute_single_channel_filters(df, ch) for ch in ("ret1", "log_amount", "rv")]
    got = pl.concat(parts, how="horizontal").select(FILTERS)

    assert got.columns == ref.columns
    for col in FILTERS:
        a = ref[col].to_numpy()
        b = got[col].to_numpy()
        np.testing.assert_array_equal(np.isnan(a), np.isnan(b))
        fin = np.isfinite(a)
        np.testing.assert_array_equal(a[fin], b[fin])


def test_e0b_protocol_constants_and_holm_family_six():
    """Verify pre-registered E0'' comparisons (3 x 2 = 6 tests) and strict pre-holdout boundary."""
    assert PRIMARY_COMPARISONS == (("D1", "C0"), ("D2", "C0"), ("D3", "C0"))
    assert MEASURES == ("ex_open_limit", "all")
    assert len(PRIMARY_COMPARISONS) * len(MEASURES) == 6
    assert MAX_ALLOWED_DATE == dt.date(2024, 12, 31)
    assert MAX_ALLOWED_DATE < HOLDOUT_START

    # Holm step-down across 6 tests
    p_raw = [0.004, 0.012, 0.015, 0.20, 0.50, 0.90]
    hp = holm_adjust(p_raw)
    assert hp == pytest.approx([0.024, 0.060, 0.060, 0.60, 1.0, 1.0], rel=1e-12)
