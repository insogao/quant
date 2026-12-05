"""Unit and integration verification tests for L7 Roles descriptive study."""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import statsmodels.api as sm

from research_reframe.l7.roles.config import (
    ATTEMPTS_LOG_PATH,
    FIGURES_DIR,
    HARD_CUTOFF_DATE,
    INDEX_SYMBOLS,
    METRICS,
    REPORT_PATH,
    RESULTS_DIR,
    TRIAL_FAMILY,
)
from research_reframe.l7.roles.data_loader import (
    compute_causal_trailing_amount,
    load_index_daily,
)
from research_reframe.l7.roles.metrics import (
    compute_forward_roles,
    compute_rolling_roles,
    newey_west_mean_test,
)


def test_index_loader_strict_date_cutoff() -> None:
    idx_df, audit = load_index_daily(cutoff=HARD_CUTOFF_DATE)
    assert len(idx_df) > 0
    assert idx_df["date"].max() <= dt.date(2024, 12, 31)
    assert idx_df.filter(pl.col("date") >= dt.date(2025, 1, 1)).height == 0
    assert set(audit["symbols"]) == set(INDEX_SYMBOLS)
    # Deduplicated: unique (symbol, date)
    assert idx_df.height == idx_df.unique(subset=["symbol", "date"]).height


def test_causal_trailing_amount_no_same_day_leak_and_calendar_window() -> None:
    # Build 2 stocks over 10 calendar days (day_id 0..9), with stock B suspended on days 4..6
    rows = []
    for d in range(10):
        rows.append({"symbol": "A", "day_id": d, "amount": float(d + 1)})
        if d not in (4, 5, 6):
            rows.append({"symbol": "B", "day_id": d, "amount": 10.0})
    df = pl.DataFrame(rows)
    out = compute_causal_trailing_amount(df, window=4)

    # Stock A on day 5: sum over [1, 2, 3, 4] = 2 + 3 + 4 + 5 = 14 (day 5 amount=6 excluded!)
    a5 = out.filter((pl.col("symbol") == "A") & (pl.col("day_id") == 5))["trail_amt_60d"][0]
    assert a5 == pytest.approx(14.0)

    # Perturbing day 5's amount to 1e12 MUST NOT change day 5's trail_amt_60d
    df_pert = df.with_columns(
        pl.when((pl.col("symbol") == "A") & (pl.col("day_id") == 5))
        .then(1e12)
        .otherwise(pl.col("amount"))
        .alias("amount")
    )
    out_pert = compute_causal_trailing_amount(df_pert, window=4)
    a5_pert = out_pert.filter((pl.col("symbol") == "A") & (pl.col("day_id") == 5))["trail_amt_60d"][0]
    assert a5_pert == pytest.approx(14.0)
    # Day 6 MUST see day 5's perturbation
    a6_pert = out_pert.filter((pl.col("symbol") == "A") & (pl.col("day_id") == 6))["trail_amt_60d"][0]
    assert a6_pert > 1e11

    # Stock B on day 7: calendar window [3, 4, 5, 6] has only day 3 traded (10.0); days 4..6 suspended = 0
    b7 = out.filter((pl.col("symbol") == "B") & (pl.col("day_id") == 7))["trail_amt_60d"][0]
    assert b7 == pytest.approx(10.0)


def test_rolling_metrics_exact_formulas_and_no_interpolation() -> None:
    # Construct 20 days: 10 up-days and 10 down-days (6 of which < -1%)
    idx_r = np.array(
        [
            0.005, 0.010, 0.015, 0.020, 0.025, 0.004, 0.008, 0.012, 0.016, 0.022,
            -0.004, -0.006, -0.008, -0.009, -0.012, -0.015, -0.018, -0.020, -0.025, -0.030,
        ],
        dtype=np.float64,
    )
    # Group 0: exact up_beta = 1.5, exact down_beta = -0.5 + 0.002 intercept (so rises on all < -1% days!)
    g0 = np.where(idx_r > 0, 0.001 + 1.5 * idx_r, 0.002 - 0.5 * idx_r)
    # Group 1: missing (NaN) on last day -> must stay NaN (no interpolation / no stale carry)
    g1 = g0.copy()
    g1[-1] = np.nan
    R = np.column_stack([g0, g1])

    res = compute_rolling_roles(R=R, idx_r=idx_r, W=20)
    assert res["up_beta"][19, 0] == pytest.approx(1.5, abs=1e-10)
    assert res["down_beta"][19, 0] == pytest.approx(-0.5, abs=1e-10)
    assert res["down_day_up_share"][19, 0] == pytest.approx(1.0, abs=1e-10)

    dn1 = idx_r < -0.01
    expected_exc = float(np.mean(g0[dn1] - idx_r[dn1]))
    assert res["down_day_excess_ret"][19, 0] == pytest.approx(expected_exc, abs=1e-10)

    dn = idx_r < 0.0
    expected_dc = float(np.expm1(np.sum(np.log1p(g0[dn]))) / np.expm1(np.sum(np.log1p(idx_r[dn]))))
    assert res["downside_capture"][19, 0] == pytest.approx(expected_dc, abs=1e-10)

    # Group 1 inactive on day 19 -> all metrics strictly NaN
    for m in METRICS:
        assert np.isnan(res[m][19, 1])

    # Causality check: forward window [0, 20] vs rolling window
    fwd = compute_forward_roles(R=np.vstack([R, R[:5]]), idx_r=np.concatenate([idx_r, idx_r[:5]]), fwd_end_offset=19)
    assert fwd["down_beta"][0, 0] == pytest.approx(-0.5, abs=1e-10)


def test_newey_west_matches_statsmodels() -> None:
    rng = np.random.default_rng(42)
    # Strongly autocorrelated series (MA(15))
    eps = rng.normal(0.0, 1.0, size=300)
    y = 0.25 + np.convolve(eps, np.ones(15) / 15.0, mode="valid")
    for maxlags in (0, 5, 20):
        ours = newey_west_mean_test(y, maxlags=maxlags)
        sm_fit = sm.OLS(y, np.ones((len(y), 1))).fit(
            cov_type="HAC", cov_kwds={"maxlags": maxlags, "use_correction": False}
        )
        assert ours["mean"] == pytest.approx(float(sm_fit.params[0]), abs=1e-10)
        assert ours["se_hac"] == pytest.approx(float(sm_fit.bse[0]), abs=1e-10)
        assert ours["t_hac"] == pytest.approx(float(sm_fit.tvalues[0]), abs=1e-9)


def test_pipeline_outputs_sanity_and_logging() -> None:
    summary_path = RESULTS_DIR / "roles_summary.json"
    assert summary_path.exists(), "Run research_reframe.l7.roles.run_roles first"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    assert summary["max_date_read"] == "2024-12-31"
    assert summary["test_access"] is False
    assert summary["holdout_access"] is False
    assert summary["peak_rss_gib"] <= 5.0

    # Group coverage & date range verification (2018-08-27..2024-12-31, all 98 groups)
    gdf = pl.read_parquet(RESULTS_DIR / "group_daily_returns.parquet")
    assert gdf["date"].max() == dt.date(2024, 12, 31)
    assert gdf["group_id"].n_unique() == 98
    assert gdf.filter(pl.col("date") == dt.date(2024, 12, 31))["group_id"].n_unique() >= 95

    # Big-6 sanity check reproduced
    sv = summary["big6_sanity_verdict"]
    assert sv["status"] == "PASS"
    assert 0.9 <= sv["sse_2020_2024_excess_pp"] <= 1.8
    assert sv["sse_2020_up_share"] < 12.0
    assert sv["sse_2024_up_share"] > 38.0

    # Report & PNG figures exist
    assert REPORT_PATH.exists() and REPORT_PATH.stat().st_size > 5000
    pngs = list(FIGURES_DIR.glob("*.png"))
    assert len(pngs) >= 20
    for p in pngs:
        assert p.stat().st_size > 10_000

    # attempts.jsonl has completed l7_roles record with test_access=False
    lines = ATTEMPTS_LOG_PATH.read_text(encoding="utf-8").strip().splitlines()
    l7_recs = [json.loads(ln) for ln in lines if '"l7_roles"' in ln]
    comp = [r for r in l7_recs if r.get("trial_family") == TRIAL_FAMILY and r.get("status") == "completed"]
    assert len(comp) >= 1
    last = comp[-1]
    assert last["test_access"] is False
    assert last["holdout_access"] is False
    assert last["max_date_read"] == "2024-12-31"
