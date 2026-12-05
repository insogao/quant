"""Unit tests for L5-P1 alignment, missing-representation NaN handling, date boundaries, and stats."""
from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl
import pytest
from lightgbm import LGBMRegressor

from research_reframe.l5.e0.stats import holm_adjust
from research_reframe.l5.p1.data import (
    E0_FOLD2025_C0_PRED,
    E0_FOLD2025_REF,
    align_representations_to_keys,
    assert_strict_fold2025_dates,
    impute_l3_only,
    load_fold2025_meta,
    map_keys_to_store_rows,
)
from research_reframe.l5.p1.runner import p1_tost_conclusion


def test_exact_symbol_date_alignment_scrambled_and_missing_nan():
    """Representations align strictly on (symbol, date); missing rows become NaN without dropping or interpolating."""
    l3_keys = pl.DataFrame(
        {
            "symbol": ["000001.SZ", "000002.SZ", "000001.SZ", "600000.SH", "000002.SZ"],
            "date": [
                dt.date(2024, 1, 10),
                dt.date(2024, 1, 10),
                dt.date(2024, 1, 11),
                dt.date(2024, 1, 11),  # missing from rep_keys!
                dt.date(2024, 1, 12),
            ],
        }
    )
    # Deliberately scrambled order + extra unused row + one missing key (600000.SH, 2024-01-11)
    rep_keys = pl.DataFrame(
        {
            "symbol": ["000002.SZ", "000001.SZ", "999999.SH", "000001.SZ", "000002.SZ"],
            "date": [
                dt.date(2024, 1, 12),
                dt.date(2024, 1, 11),
                dt.date(2024, 1, 10),
                dt.date(2024, 1, 10),
                dt.date(2024, 1, 10),
            ],
        }
    )
    reps = np.array(
        [
            [50.0, 51.0, 52.0],  # 000002.SZ, 2024-01-12 -> dst row 4
            [30.0, 31.0, 32.0],  # 000001.SZ, 2024-01-11 -> dst row 2
            [99.0, 99.0, 99.0],  # unused
            [10.0, 11.0, 12.0],  # 000001.SZ, 2024-01-10 -> dst row 0
            [20.0, 21.0, 22.0],  # 000002.SZ, 2024-01-10 -> dst row 1
        ],
        dtype=np.float32,
    )

    aligned, missing = align_representations_to_keys(l3_keys, rep_keys, reps)
    assert aligned.shape == (5, 3)
    assert missing == 1
    np.testing.assert_allclose(aligned[0], [10.0, 11.0, 12.0])
    np.testing.assert_allclose(aligned[1], [20.0, 21.0, 22.0])
    np.testing.assert_allclose(aligned[2], [30.0, 31.0, 32.0])
    assert np.all(np.isnan(aligned[3]))  # missing row preserved as all-NaN, NOT dropped or interpolated
    np.testing.assert_allclose(aligned[4], [50.0, 51.0, 52.0])


def test_duplicate_representation_keys_rejected():
    keys = pl.DataFrame({"symbol": ["000001.SZ"], "date": [dt.date(2024, 1, 10)]})
    dup_rep_keys = pl.DataFrame(
        {
            "symbol": ["000001.SZ", "000001.SZ"],
            "date": [dt.date(2024, 1, 10), dt.date(2024, 1, 10)],
        }
    )
    reps = np.ones((2, 4), dtype=np.float32)
    with pytest.raises(ValueError, match="Duplicate"):
        align_representations_to_keys(keys, dup_rep_keys, reps)


def test_impute_l3_only_preserves_missing_l4_nans_and_lgbm_handles_them():
    """C0 median imputation applies strictly to L3 columns; L4 NaNs survive intact into LightGBM."""
    rng = np.random.default_rng(2026)
    n_tr, n_va, n_l3, n_l4 = 200, 80, 4, 6
    xtr = np.empty((n_tr, n_l3 + n_l4), dtype=np.float32)
    xv = np.empty((n_va, n_l3 + n_l4), dtype=np.float32)

    xtr[:, :n_l3] = rng.normal(size=(n_tr, n_l3)).astype(np.float32)
    xv[:, :n_l3] = rng.normal(size=(n_va, n_l3)).astype(np.float32)
    xtr[:, n_l3:] = rng.normal(size=(n_tr, n_l4)).astype(np.float32)
    xv[:, n_l3:] = rng.normal(size=(n_va, n_l4)).astype(np.float32)

    # Inject NaNs into both L3 and L4 slices
    xtr[0:5, 1] = np.nan
    xv[0:3, 2] = np.nan
    missing_tr_rows = [10, 25, 40]
    missing_va_rows = [5, 15]
    xtr[missing_tr_rows, n_l3:] = np.nan
    xv[missing_va_rows, n_l3:] = np.nan

    impute_l3_only(xtr[:, :n_l3], xv[:, :n_l3])

    # L3 slice must be completely finite after C0 median imputation
    assert np.isfinite(xtr[:, :n_l3]).all()
    assert np.isfinite(xv[:, :n_l3]).all()
    # L4 missing rows must remain strictly NaN (not imputed, not dropped)
    assert np.all(np.isnan(xtr[missing_tr_rows, n_l3:]))
    assert np.all(np.isnan(xv[missing_va_rows, n_l3:]))
    assert np.isfinite(np.delete(xtr[:, n_l3:], missing_tr_rows, axis=0)).all()
    assert np.isfinite(np.delete(xv[:, n_l3:], missing_va_rows, axis=0)).all()

    # LightGBM fits and predicts cleanly on NaN L4 rows
    y_tr = (0.5 * xtr[:, 0] + rng.normal(scale=0.1, size=n_tr)).astype(np.float32)
    model = LGBMRegressor(
        n_estimators=10,
        num_leaves=7,
        min_child_samples=10,
        n_jobs=2,
        random_state=42,
        verbosity=-1,
        deterministic=True,
    )
    model.fit(xtr, y_tr)
    pred = model.predict(xv)
    assert pred.shape == (n_va,)
    assert np.isfinite(pred).all()


def test_map_keys_to_store_rows_preserves_missing_as_minus_one():
    keys = pl.DataFrame(
        {
            "symbol": ["000001.SZ", "000002.SZ", "600000.SH"],
            "date": [dt.date(2024, 1, 10), dt.date(2024, 1, 10), dt.date(2024, 1, 10)],
        }
    )
    store_idx = pl.DataFrame(
        {
            "symbol": ["600000.SH", "000001.SZ"],
            "date": [dt.date(2024, 1, 10), dt.date(2024, 1, 10)],
            "row": [900, 123],
        }
    )
    rows = map_keys_to_store_rows(keys, store_idx)
    assert rows.tolist() == [123, -1, 900]


def test_date_boundary_blocks_test_and_holdout():
    ok = pl.DataFrame({"symbol": ["000001.SZ"], "date": [dt.date(2024, 12, 31)]})
    assert_strict_fold2025_dates(ok)

    test_year = pl.DataFrame({"symbol": ["000001.SZ"], "date": [dt.date(2025, 1, 2)]})
    with pytest.raises(ValueError):
        assert_strict_fold2025_dates(test_year)

    holdout = pl.DataFrame({"symbol": ["000001.SZ"], "date": [dt.date(2026, 10, 1)]})
    with pytest.raises(ValueError):
        assert_strict_fold2025_dates(holdout)


def test_real_fold2025_alignment_matches_protocol_store_and_e0_c0():
    """End-to-end verification on real fold-2025 metadata (strictly <= 2024-12-31)."""
    meta = load_fold2025_meta()
    assert len(meta["train_keys"]) == 490496
    assert len(meta["valid_keys"]) == 1196923
    assert meta["train_keys"]["date"].max() <= dt.date(2023, 12, 31)
    assert meta["valid_keys"]["date"].min() >= dt.date(2024, 1, 1)
    assert meta["valid_keys"]["date"].max() <= dt.date(2024, 12, 31)

    # Exact (symbol, date) alignment with reused P1-A (E0' fold 2025 C0)
    c0_pred = pl.read_parquet(E0_FOLD2025_C0_PRED)
    e0_ref = pl.read_parquet(E0_FOLD2025_REF)
    assert meta["valid_keys"]["symbol"].equals(c0_pred["symbol"])
    assert meta["valid_keys"]["date"].equals(c0_pred["date"])
    assert meta["valid_keys"]["symbol"].equals(e0_ref["symbol"])
    assert meta["valid_keys"]["date"].equals(e0_ref["date"])


def test_holm_and_tost_conclusion():
    adj = holm_adjust([0.01, 0.04, 0.20, 0.50])
    np.testing.assert_allclose(adj, [0.04, 0.12, 0.40, 0.50])
    assert p1_tost_conclusion(0.010, 0.01, 0.90) == "Significant gain"
    assert p1_tost_conclusion(-0.010, 0.01, 0.90) == "Significant loss"
    assert p1_tost_conclusion(0.001, 0.50, 0.01) == "Equivalent / no gain (|Δ|<0.004)"
    assert "Inconclusive" in p1_tost_conclusion(0.002, 0.50, 0.30)
