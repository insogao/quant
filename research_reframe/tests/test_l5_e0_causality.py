"""Causality and point-in-time unit tests for L5 Stage E0'."""
from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl
import pytest

from research_reframe.l5.e0.cb_edge import (
    CB_FEATURE_NAMES,
    attach_cb_edge_features,
    compute_cb_stock_table,
)
from research_reframe.l5.e0.features import compute_cs_features_chunk
from research_reframe.l5.e0.pca_ou import compute_pca_ou_from_matrix, pca_feature_names
from research_reframe.l5.e0.sw_pit import DEFAULT_PARQUET, attach_sw_l1_pit


def test_pca_ou_strictly_causal_under_future_perturbation():
    """Perturbing returns at t > t_cut must leave all PCA/OU outputs at t <= t_cut bitwise identical."""
    rng = np.random.default_rng(12345)
    T, N = 140, 40
    # Factor + idiosyncratic structure
    factors = rng.normal(0.0, 0.015, size=(T, 5))
    loadings = rng.normal(0.0, 1.0, size=(5, N))
    idio = rng.normal(0.0, 0.01, size=(T, N))
    R = (factors @ loadings + idio).astype(np.float32)
    # Introduce a few missing returns (halts)
    R[10:15, 3] = np.nan
    R[70:78, 7] = np.nan

    t_cut = 105
    R_pert = R.copy()
    # Massively corrupt all future returns after t_cut
    R_pert[t_cut + 1 :, :] = rng.normal(5.0, 10.0, size=(T - t_cut - 1, N)).astype(np.float32)
    R_pert[t_cut + 1 :, :5] = np.nan

    out_base = compute_pca_ou_from_matrix(
        R, ks=(5, 15), pca_window=100, resid_window=60, min_pca_days=60, min_resid_days=40
    )
    out_pert = compute_pca_ou_from_matrix(
        R_pert, ks=(5, 15), pca_window=100, resid_window=60, min_pca_days=60, min_resid_days=40
    )

    for name in pca_feature_names((5, 15)):
        a = out_base[name][: t_cut + 1]
        b = out_pert[name][: t_cut + 1]
        np.testing.assert_array_equal(np.isnan(a), np.isnan(b), err_msg=f"NaN mismatch in {name}")
        fin = np.isfinite(a)
        assert fin.any(), f"Expected finite values in {name}"
        np.testing.assert_array_equal(a[fin], b[fin], err_msg=f"Look-ahead leak in {name}")

        # Sanity: after t_cut, outputs MUST change
        a_fut = out_base[name][t_cut + 1 :]
        b_fut = out_pert[name][t_cut + 1 :]
        assert not np.array_equal(np.nan_to_num(a_fut, nan=-999.0), np.nan_to_num(b_fut, nan=-999.0))


def test_pca_ou_planted_mean_reverting_s_score_sign():
    """Verify Avellaneda-Lee s-score sign and OU mean-reversion validity gate."""
    from research_reframe.l5.e0.pca_ou import _ou_stats_matrix

    # Direct OU test: construct two 60-day zero-sum residual paths:
    # Col 0: cumulative X stays negative (mean-reverting around -0.05) then jumps to 0 at end -> overbought -> s > 0
    # Col 1: cumulative X stays positive (mean-reverting around +0.05) then drops to 0 at end -> oversold -> s < 0
    rng = np.random.default_rng(7)
    m = 60
    X0 = np.zeros(m)
    X1 = np.zeros(m)
    for u in range(1, m - 1):
        X0[u] = -0.05 + 0.5 * (X0[u - 1] + 0.05) + rng.normal(0.0, 0.005)
        X1[u] = +0.05 + 0.5 * (X1[u - 1] - 0.05) + rng.normal(0.0, 0.005)
    X0[-1] = 0.0
    X1[-1] = 0.0
    E = np.column_stack([np.diff(np.r_[0.0, X0]), np.diff(np.r_[0.0, X1])])
    s_score, ou_b = _ou_stats_matrix(E)
    assert np.isfinite(s_score[0]) and s_score[0] > 2.0
    assert np.isfinite(s_score[1]) and s_score[1] < -2.0
    assert 0.0 < ou_b[0] < 0.95 and 0.0 < ou_b[1] < 0.95

    # End-to-end PCA test with 5 strong market factors + 1 idiosyncratic spike on stock 0
    T, N = 100, 60
    factors = rng.normal(0.0, 0.02, size=(T, 5))
    loadings = rng.normal(0.0, 1.0, size=(5, N))
    R = (factors @ loadings + rng.normal(0.0, 0.005, size=(T, N))).astype(np.float32)
    R[99, 0] += 0.10
    R[99, 1] -= 0.10
    out = compute_pca_ou_from_matrix(
        R, ks=(5,), pca_window=100, resid_window=60, min_pca_days=60, min_resid_days=40
    )
    assert out["pca_k5_res_rev1"][99, 0] > 0.06
    assert out["pca_k5_res_rev1"][99, 1] < -0.06


def test_sw_pit_no_lookahead_and_no_backfill():
    """PIT Shenwan L1 must never leak future industry changes or backfill pre-start dates."""
    intervals = pl.DataFrame(
        {
            "symbol": ["000001.XSHE", "000001.XSHE", "000002.XSHE"],
            "start_date": [dt.date(2021, 1, 1), dt.date(2022, 6, 1), dt.date(2022, 3, 1)],
            "sw_l1": ["480000", "490000", "430000"],
        }
    )
    panel = pl.DataFrame(
        {
            "symbol": [
                "000001.XSHE",  # before first interval -> MUST be NULL (no backfill!)
                "000001.XSHE",  # on start_date 1 -> 480000
                "000001.XSHE",  # day before change -> STILL 480000 (no look-ahead!)
                "000001.XSHE",  # on change date -> 490000
                "000001.XSHE",  # after change -> 490000
                "000002.XSHE",  # before first interval -> NULL
                "000002.XSHE",  # after first interval -> 430000
                "999999.XSHE",  # never classified -> NULL
            ],
            "date": [
                dt.date(2020, 12, 31),
                dt.date(2021, 1, 1),
                dt.date(2022, 5, 31),
                dt.date(2022, 6, 1),
                dt.date(2023, 1, 1),
                dt.date(2022, 2, 28),
                dt.date(2022, 3, 2),
                dt.date(2023, 1, 1),
            ],
        }
    )
    res = attach_sw_l1_pit(panel, sw_intervals=intervals)
    assert res["sw_l1"].to_list() == [
        None,
        "480000",
        "480000",
        "490000",
        "490000",
        None,
        "430000",
        None,
    ]


def test_sw_pit_real_parquet_industry_change():
    """Verify real sw_industry_pit.parquet tracks historical industry changes without look-ahead."""
    assert DEFAULT_PARQUET.exists(), "sw_industry_pit.parquet must be built first"
    # 300059.XSHE (EastMoney) changed from 720000 (2014-02-21) to 490000 (2020-07-23) per sw_industry30.csv
    # 000004.XSHE changed from 370000 (2019-07-24) to 710000 (2021-06-11)
    # 301269.XSHE first classified on 2022-07-15 -> before that MUST be NULL
    probe = pl.DataFrame(
        {
            "symbol": [
                "300059.XSHE",
                "300059.XSHE",
                "000004.XSHE",
                "000004.XSHE",
                "301269.XSHE",
                "301269.XSHE",
            ],
            "date": [
                dt.date(2020, 7, 22),
                dt.date(2020, 7, 23),
                dt.date(2021, 6, 10),
                dt.date(2021, 6, 11),
                dt.date(2022, 7, 14),
                dt.date(2022, 7, 15),
            ],
        }
    )
    res = attach_sw_l1_pit(probe, parquet_path=DEFAULT_PARQUET)
    assert res["sw_l1"].to_list() == [
        "720000",
        "490000",
        "370000",
        "710000",
        None,
        "710000",
    ]


def test_cs_features_missing_sw_l1_not_grouped_and_day_isolated():
    """Missing sw_l1 must stay NULL for sw_mean/sw_resid, and day t cannot depend on day t+1."""
    d1, d2 = dt.date(2022, 1, 4), dt.date(2022, 1, 5)
    df = pl.DataFrame(
        {
            "date": [d1, d1, d1, d1, d2, d2, d2, d2],
            "bars": [240] * 8,
            "amount": [1e7] * 8,
            "size_group": [0, 0, 1, 1, 0, 0, 1, 1],
            "sw_l1": ["480000", "480000", None, None, "480000", "480000", "490000", "490000"],
            "ret1": [0.01, 0.03, 0.05, 0.07, -0.02, 0.04, 0.06, 0.08],
        }
    )
    out1 = compute_cs_features_chunk(df, base_cols=["ret1"], group_cols=["ret1"])
    # Rows 2 and 3 have sw_l1=None -> sw_mean and sw_resid MUST be None (not averaged together!)
    assert out1["ret1_sw_mean"].to_list()[:4] == [pytest.approx(0.02), pytest.approx(0.02), None, None]
    assert out1["ret1_sw_resid"].to_list()[:4] == [pytest.approx(-0.01), pytest.approx(0.01), None, None]

    # Perturbing day 2 must not change day 1 at all
    df2 = df.with_columns(
        pl.when(pl.col("date") == d2).then(pl.col("ret1") * 100.0 + 9.0).otherwise(pl.col("ret1")).alias("ret1")
    )
    out2 = compute_cs_features_chunk(df2, base_cols=["ret1"], group_cols=["ret1"])
    for col in out1.columns:
        assert out1[col].to_list()[:4] == out2[col].to_list()[:4]


def test_cb_edge_strictly_causal_and_holdout_guarded():
    """CB edge features must use only data <= t and reject holdout max_date."""
    dates = [dt.date(2022, 1, 3) + dt.timedelta(days=i) for i in range(10)]
    bond_daily = pl.DataFrame(
        {
            "symbol": ["sz128001"] * 10,
            "date": dates,
            "close": [100.0 + i for i in range(10)],
            "volume": [1000.0] * 10,
        }
    )
    master = pl.DataFrame({"symbol": ["sz128001"], "underlying_code": ["000001"]})
    val = pl.DataFrame(
        {
            "bond_code": ["128001"] * 10,
            "date": dates,
            "premium_pct": [20.0 + 0.5 * i for i in range(10)],
        }
    )
    panel = pl.DataFrame(
        {
            "symbol": ["000001.XSHE"] * 10 + ["000002.XSHE"] * 10,
            "date": dates * 2,
            "ret1": [0.005] * 20,
            "ret5": [0.02] * 20,
        }
    )

    t_cut_idx = 6
    t_cut = dates[t_cut_idx]

    cb_base = compute_cb_stock_table(bond_daily, master, val, max_date=dt.date(2024, 12, 31))
    feat_base = attach_cb_edge_features(panel, cb_base)

    # Perturb bond prices, volumes, and premiums strictly AFTER t_cut
    bond_pert = bond_daily.with_columns(
        pl.when(pl.col("date") > t_cut).then(pl.col("close") * 5.0).otherwise(pl.col("close")).alias("close")
    )
    val_pert = val.with_columns(
        pl.when(pl.col("date") > t_cut).then(999.0).otherwise(pl.col("premium_pct")).alias("premium_pct")
    )
    cb_pert = compute_cb_stock_table(bond_pert, master, val_pert, max_date=dt.date(2024, 12, 31))
    feat_pert = attach_cb_edge_features(panel, cb_pert)

    # All rows with date <= t_cut must be bitwise identical
    pre_base = feat_base.filter(pl.col("date") <= t_cut)
    pre_pert = feat_pert.filter(pl.col("date") <= t_cut)
    for col in CB_FEATURE_NAMES:
        a = pre_base[col].to_numpy()
        b = pre_pert[col].to_numpy()
        np.testing.assert_array_equal(np.isnan(a), np.isnan(b))
        fin = np.isfinite(a)
        np.testing.assert_array_equal(a[fin], b[fin])

    # Stock without CB (000002.XSHE) must have cb_exists == 0 and NaN/null for other 3 features
    no_cb = feat_base.filter(pl.col("symbol") == "000002.XSHE")
    assert (no_cb["cb_exists"] == 0.0).all()
    assert no_cb["cb_premium_pct"].is_null().all()
    assert no_cb["cb_excess_ret1"].is_null().all()
    assert no_cb["cb_excess_ret5"].is_null().all()

    # Exact manual check at index 5: close=105, prev1=104, prev5=100
    row5 = feat_base.filter((pl.col("symbol") == "000001.XSHE") & (pl.col("date") == dates[5]))
    assert row5["cb_exists"][0] == pytest.approx(1.0)
    assert row5["cb_premium_pct"][0] == pytest.approx(22.5)
    assert row5["cb_excess_ret1"][0] == pytest.approx(105.0 / 104.0 - 1.0 - 0.005, rel=1e-5)
    assert row5["cb_excess_ret5"][0] == pytest.approx(105.0 / 100.0 - 1.0 - 0.02, rel=1e-5)

    # Holdout date guard
    with pytest.raises(ValueError, match="holdout"):
        compute_cb_stock_table(bond_daily, master, val, max_date=dt.date(2026, 10, 1))
