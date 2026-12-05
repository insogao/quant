"""Unit tests for L7 S3 lead-lag features: causality of monthly clusters & exact 20d OLS beta."""
from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl

from research_reframe.l7.lead.features import (
    LEAD_FEATURE_NAMES,
    build_monthly_causal_corr_clusters,
    compute_exact_rolling_ols_beta,
)


def test_exact_20_feature_count() -> None:
    assert len(LEAD_FEATURE_NAMES) == 20
    assert len(set(LEAD_FEATURE_NAMES)) == 20


def test_monthly_corr_clusters_zero_future_leakage() -> None:
    rng = np.random.default_rng(7)
    # 9 months of synthetic trading days (20 days/month = 180 days), 12 stocks
    dates = []
    d = dt.date(2021, 1, 4)
    for _ in range(180):
        while d.weekday() >= 5:
            d += dt.timedelta(days=1)
        dates.append(d)
        d += dt.timedelta(days=1)

    rows = []
    for s_i in range(12):
        sym = f"0000{s_i:02d}.XSHE"
        base = rng.normal(0.0, 0.015, size=len(dates))
        for di, dt_v in enumerate(dates):
            rows.append({"symbol": sym, "date": dt_v, "day_id": di, "ret1": float(base[di])})
    df1 = pl.DataFrame(rows)

    # Corrupt returns STRICTLY in the last month -> earlier months' clusters MUST be 100% identical!
    cutoff = dates[150]
    df2 = df1.with_columns(
        pl.when(pl.col("date") > pl.lit(cutoff)).then(pl.col("ret1") * -50.0 + 0.5).otherwise(pl.col("ret1")).alias("ret1")
    )
    c1 = build_monthly_causal_corr_clusters(df1, ks=(3,), window_days=140, min_valid_days=100, seed=42)
    c2 = build_monthly_causal_corr_clusters(df2, ks=(3,), window_days=140, min_valid_days=100, seed=42)
    s1 = c1.filter(pl.col("date") <= pl.lit(cutoff))["clust3"].to_list()
    s2 = c2.filter(pl.col("date") <= pl.lit(cutoff))["clust3"].to_list()
    assert s1 == s2, "Monthly correlation clusters leaked future data!"


def test_exact_rolling_ols_beta_matches_numpy() -> None:
    rng = np.random.default_rng(11)
    # 25 days, 10 bars/day -> exact beta = 0.75 + noise
    rows = []
    xs_all, ys_all = [], []
    for d_i in range(25):
        x = rng.normal(0.0, 0.01, size=10)
        y = 0.75 * x + rng.normal(0.0, 0.001, size=10)
        xs_all.append(x)
        ys_all.append(y)
        rows.append(
            {
                "symbol": "A",
                "day_id": d_i,
                "t_cnt": len(x),
                "t_sx": float(x.sum()),
                "t_sy": float(y.sum()),
                "t_sxx": float((x * x).sum()),
                "t_sxy": float((x * y).sum()),
            }
        )
    df = pl.DataFrame(rows)
    got = compute_exact_rolling_ols_beta(df, "t", window_days=20, min_bars=100).to_numpy()
    assert np.all(np.isnan(got[:9]))  # < 100 bars
    # Day 24 uses days 5..24 (200 bars)
    x20 = np.concatenate(xs_all[5:25])
    y20 = np.concatenate(ys_all[5:25])
    exp_beta = float(np.cov(x20, y20, ddof=0)[0, 1] / np.var(x20, ddof=0))
    assert abs(got[24] - exp_beta) < 1e-5
