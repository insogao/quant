"""Pytest causality, hygiene, exposure-map, and boundary tests for L7 Module T.

Verifies:
1. Causal sg0 index construction: perturbing future prices/amounts never changes past sg0 basket
   or past sg0 returns; suspensions (NULL rows) are never treated as 0% return; B-shares are excluded.
2. Market-state features causality: perturbing market/sg0 data strictly after day `t` produces
   bit-for-bit identical values for all 8 features and B1/B2/B3 indicators at all days `<= t`.
3. Walk-forward 20-day label purge & zero leakage: modifying labels/prices after `cutoff_idx`
   leaves training rows, fitted logistic coefficients, and cutoff-day signal bit-for-bit identical;
   asserts `max(label_end_idx) <= cutoff_idx` in every fold.
4. Exposure map, quarter-step threshold, T+1 lag, and 20 bp cost accounting.
5. Hard date boundary guard: rejects any data dated >= 2025-01-01 or >= 2026-10-01.
6. I014 causality & taxonomy era boundary hygiene: perturbing future weeks never changes down-week
   flags or features at week `w`; no rolling window crosses 2014-02-21 or 2021-07-30.
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import polars as pl
import pytest

from research_reframe.data.ext_build.cleaning import clean_raw_daily_frame
from research_reframe.l7.t.features_and_models import (
    FEATURE_NAMES,
    LABEL_HORIZON_DAYS,
    apply_exposure_threshold,
    build_exposure_series_2016_2024,
    compute_market_state_features,
    prob_to_exposure_target,
    round_to_quarter,
    run_walk_forward_logistic,
    simulate_exposure_returns,
)
from research_reframe.l7.t.i014_industry import (
    I014_FEATURES,
    SW2014_START,
    SW2021_START,
    build_i014_weekly_panel,
)
from research_reframe.l7.t.sg0_index import (
    assert_strict_pre_2025,
    compute_sg0_index_from_tradable_frame,
)


def _synthetic_market_and_sg0(
    start: str = "2011-01-04",
    n_days: int = 1800,
    seed: int = 123,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = [d.date() for d in pd.bdate_range(start, periods=n_days)]
    day_ids = list(range(n_days))

    r_sg0 = rng.normal(0.0003, 0.018, size=n_days)
    r_ew = 0.8 * r_sg0 + rng.normal(0.0, 0.006, size=n_days)
    nav_sg0 = np.cumprod(1.0 + r_sg0)

    sg0_df = pl.DataFrame(
        {
            "date": dates,
            "day_id": np.array(day_ids, dtype=np.int32),
            "sg0_ret": r_sg0,
            "sg0_nav": nav_sg0,
            "n_sg0_members": np.full(n_days, 800, dtype=np.int32),
            "n_sg0_valid_ret": np.full(n_days, 790, dtype=np.int32),
        }
    )

    pct_up = np.clip(0.5 + 10.0 * r_ew + rng.normal(0.0, 0.05, size=n_days), 0.05, 0.95)
    pct_down = np.clip(1.0 - pct_up - 0.02, 0.02, 0.95)
    n_trad = np.full(n_days, 3000, dtype=np.int32)
    n_lu = rng.integers(5, 80, size=n_days).astype(np.int32)
    n_ld = rng.integers(2, 60, size=n_days).astype(np.int32)
    n_h60 = rng.integers(20, 300, size=n_days).astype(np.int32)
    n_l60 = rng.integers(20, 300, size=n_days).astype(np.int32)
    n_e60 = np.full(n_days, 2800, dtype=np.int32)
    tot_amt = np.exp(rng.normal(26.5, 0.4, size=n_days))
    disp = np.abs(rng.normal(0.025, 0.005, size=n_days))

    mkt_df = pl.DataFrame(
        {
            "date": dates,
            "day_id": np.array(day_ids, dtype=np.int32),
            "scope": ["market"] * n_days,
            "sw_l1": ["ALL"] * n_days,
            "ew_ret": r_ew,
            "pct_up": pct_up,
            "pct_down": pct_down,
            "n_tradable": n_trad,
            "n_limit_up": n_lu,
            "n_limit_down": n_ld,
            "n_high_60d": n_h60,
            "n_low_60d": n_l60,
            "n_eligible_60d": n_e60,
            "total_amount": tot_amt,
            "ret_dispersion": disp,
        }
    )
    return sg0_df, mkt_df


def test_exposure_map_quarter_step_and_cost():
    # Exact boundary checks for e = round_to_quarter(clip(2*p - 0.5, 0, 1))
    assert prob_to_exposure_target(0.0) == 0.0
    assert prob_to_exposure_target(0.25) == 0.0
    assert prob_to_exposure_target(0.375) == 0.25
    assert prob_to_exposure_target(0.50) == 0.50
    assert prob_to_exposure_target(0.625) == 0.75
    assert prob_to_exposure_target(0.75) == 1.0
    assert prob_to_exposure_target(0.95) == 1.0

    # Rounding helper
    assert round_to_quarter(-0.3) == 0.0
    assert round_to_quarter(1.4) == 1.0
    assert round_to_quarter(0.37) == 0.25
    assert round_to_quarter(0.38) == 0.50

    # Threshold rule (literal quarter targets)
    targets = np.array([0.50, 0.50, 0.75, 0.75, 0.25, 0.0])
    e = apply_exposure_threshold(targets, min_step=0.25, raw_mode=False)
    assert np.allclose(e, targets)

    # Raw hysteresis mode: small moves < 0.25 around current do NOT trigger change
    raw = np.array([0.50, 0.63, 0.65, 0.74, 0.76, 0.60, 0.49])
    e_h = apply_exposure_threshold(raw, min_step=0.25, raw_mode=True)
    # starts at 0.50; 0.63/0.65/0.74 all < 0.25 away -> stay 0.50; 0.76 >= 0.25 -> snap 0.75; 0.60 stays 0.75; 0.49 -> 0.50
    assert np.allclose(e_h, [0.50, 0.50, 0.50, 0.50, 0.75, 0.75, 0.50])

    # 20 bp cost per unit |Delta e|
    rets = np.array([0.01, 0.02, -0.01, 0.00])
    exp = np.array([0.50, 0.50, 1.00, 0.00])
    sim = simulate_exposure_returns(rets, exp, cost_rate=0.0020)
    # delta_e = [0, 0, 0.5, 1.0] -> cost = [0, 0, 0.001, 0.002]
    assert np.allclose(sim["cost"], [0.0, 0.0, 0.001, 0.002])
    assert np.allclose(sim["net_ret"], [0.005, 0.010, -0.011, -0.002])


def test_sg0_causality_and_suspension_hygiene():
    """Verify sg0 basket & returns are strictly causal and suspended rows are NEVER treated as 0 return."""
    dates = [d.date() for d in pd.bdate_range("2015-01-05", periods=30)]
    cal = pl.DataFrame({"date": dates, "day_id": np.arange(30, dtype=np.int32)})

    # 6 stocks: s0, s1 small amount (bottom tercile = 2/6); s2..s5 larger amount
    rows = []
    for s_idx in range(6):
        sym = f"{s_idx + 1:06d}.XSHE"
        px = 10.0
        for d_idx, d in enumerate(dates):
            # Suspend s0 on day 18 and 19 (absent from tradable frame -> must NOT count as 0 return!)
            if s_idx == 0 and d_idx in (18, 19):
                continue
            ret = 0.02 if s_idx == 1 else 0.005
            if d_idx > 0:
                px = px * (1.0 + ret)
            amt = (1e6 + 1e5 * s_idx) if s_idx < 2 else (1e8 + 1e7 * s_idx)
            rows.append(
                {
                    "symbol": sym,
                    "date": d,
                    "day_id": np.int32(d_idx),
                    "adj_close": float(px),
                    "amount": float(amt),
                    "suspect": False,
                }
            )
    trad_base = pl.DataFrame(rows)
    res_base = compute_sg0_index_from_tradable_frame(trad_base, cal, amt_window=10, amt_min_samples=5)

    # Check day 18 (s0 suspended): only s1 is tradable in sg0 -> sg0_ret MUST equal s1's 0.02, NOT (0.0 + 0.02)/2 = 0.01!
    row18 = res_base.filter(pl.col("day_id") == 18)
    assert int(row18["n_sg0_members"][0]) == 2
    assert int(row18["n_sg0_valid_ret"][0]) == 1
    assert abs(float(row18["sg0_ret"][0]) - 0.02) < 1e-10

    # Check day 20 (s0 resumes after 2-day halt -> non-contiguous -> ret_1d is NULL, NOT included!)
    row20 = res_base.filter(pl.col("day_id") == 20)
    assert int(row20["n_sg0_valid_ret"][0]) == 1
    assert abs(float(row20["sg0_ret"][0]) - 0.02) < 1e-10

    # Causality check: drastically corrupt prices & amounts strictly AFTER day 17
    trad_fut = trad_base.with_columns(
        pl.when(pl.col("day_id") > 17).then(pl.col("adj_close") * 5.0).otherwise(pl.col("adj_close")).alias("adj_close"),
        pl.when(pl.col("day_id") > 17).then(1e12 / pl.col("amount")).otherwise(pl.col("amount")).alias("amount"),
    )
    res_fut = compute_sg0_index_from_tradable_frame(trad_fut, cal, amt_window=10, amt_min_samples=5)

    # Every day <= 17 must be bit-for-bit identical!
    b_pre = res_base.filter(pl.col("day_id") <= 17)
    f_pre = res_fut.filter(pl.col("day_id") <= 17)
    assert b_pre["n_sg0_members"].to_list() == f_pre["n_sg0_members"].to_list()
    assert np.allclose(
        b_pre["sg0_ret"].fill_null(0.0).to_numpy(),
        f_pre["sg0_ret"].fill_null(0.0).to_numpy(),
        atol=0.0,
        rtol=0.0,
    )


def test_b_share_exclusion_and_date_guard():
    df_raw = pl.DataFrame(
        {
            "symbol": ["000001.XSHE", "200002.XSHE", "201872.XSHE", "900901.XSHG"],
            "date": [dt.date(2022, 5, 5)] * 4,
            "open": [10.0] * 4,
            "high": [10.5] * 4,
            "low": [9.8] * 4,
            "close": [10.2] * 4,
            "volume": [1e6] * 4,
            "amount": [1e7] * 4,
        }
    )
    cleaned, counts = clean_raw_daily_frame(df_raw)
    assert cleaned["symbol"].to_list() == ["000001.XSHE"]
    assert counts["n_b_share_dropped"] == 3

    # Hard date boundary guard must reject >= 2025-01-01 and >= 2026-10-01
    bad_2025 = pl.DataFrame({"date": [dt.date(2024, 12, 31), dt.date(2025, 1, 2)]})
    with pytest.raises(AssertionError, match="2025-01-01"):
        assert_strict_pre_2025(bad_2025, "test_2025")

    bad_2026 = pl.DataFrame({"date": [dt.date(2026, 10, 1)]})
    with pytest.raises(AssertionError):
        assert_strict_pre_2025(bad_2026, "test_2026")


def test_features_walkforward_purge_and_t_plus_1_causality():
    """Perturbing all data strictly after cutoff T must NOT change features <= T, fold model, or T+1 exposure."""
    assert len(FEATURE_NAMES) <= 8

    sg0_base, mkt_base = _synthetic_market_and_sg0(start="2011-01-04", n_days=1850, seed=7)
    feat_base = compute_market_state_features(sg0_base, mkt_base)

    # Pick exact cutoff = last trading day of 2015
    years = feat_base["date"].dt.year.to_numpy()
    idx_2016_0 = int(np.where(years == 2016)[0][0])
    cutoff_idx = idx_2016_0 - 1

    # Perturb EVERY market and sg0 series strictly AFTER cutoff_idx (i.e. all of 2016+)
    sg0_pert = sg0_base.with_columns(
        pl.when(pl.col("day_id") > cutoff_idx).then(-0.08).otherwise(pl.col("sg0_ret")).alias("sg0_ret"),
        pl.when(pl.col("day_id") > cutoff_idx).then(pl.col("sg0_nav") * 0.1).otherwise(pl.col("sg0_nav")).alias("sg0_nav"),
    )
    mkt_pert = mkt_base.with_columns(
        pl.when(pl.col("day_id") > cutoff_idx).then(0.01).otherwise(pl.col("pct_up")).alias("pct_up"),
        pl.when(pl.col("day_id") > cutoff_idx).then(0.99).otherwise(pl.col("pct_down")).alias("pct_down"),
        pl.when(pl.col("day_id") > cutoff_idx).then(pl.lit(1500, dtype=pl.Int32)).otherwise(pl.col("n_limit_down")).alias("n_limit_down"),
        pl.when(pl.col("day_id") > cutoff_idx).then(1e15).otherwise(pl.col("total_amount")).alias("total_amount"),
        pl.when(pl.col("day_id") > cutoff_idx).then(0.50).otherwise(pl.col("ret_dispersion")).alias("ret_dispersion"),
    )
    feat_pert = compute_market_state_features(sg0_pert, mkt_pert)

    # 1. All 8 features + B1/B2/B3 inputs at every row <= cutoff_idx MUST be bit-for-bit identical!
    check_cols = list(FEATURE_NAMES) + ["sg0_rv_21d", "sg0_ma_200d", "sg0_tsmom_12_1"]
    for col in check_cols:
        a = feat_base.loc[:cutoff_idx, col].to_numpy(dtype=np.float64)
        b = feat_pert.loc[:cutoff_idx, col].to_numpy(dtype=np.float64)
        assert np.array_equal(np.isnan(a), np.isnan(b)), f"NaN mismatch in {col}"
        ok = np.isfinite(a)
        assert np.allclose(a[ok], b[ok], atol=0.0, rtol=0.0), f"Lookahead detected in feature {col}"

    # 2. Verify forward label DOES change in the 20-day purge zone [cutoff_idx - 19 .. cutoff_idx]
    #    (proving the perturbation actually affects unpurged labels near the cutoff!)
    purge_zone_base = feat_base.loc[cutoff_idx - LABEL_HORIZON_DAYS + 1 : cutoff_idx, "fwd_sg0_ret_20d"].to_numpy()
    purge_zone_pert = feat_pert.loc[cutoff_idx - LABEL_HORIZON_DAYS + 1 : cutoff_idx, "fwd_sg0_ret_20d"].to_numpy()
    assert not np.allclose(purge_zone_base, purge_zone_pert), "Expected purge-zone labels to change"

    # 3. Walk-forward 2016 fold trained on base vs perturbed MUST produce bit-for-bit identical
    #    coefficients AND identical p_hat_signal[cutoff_idx] (which drives day 0 of 2016 at T+1)!
    mod_base, logs_base = run_walk_forward_logistic(feat_base, pred_years=(2016,))
    mod_pert, logs_pert = run_walk_forward_logistic(feat_pert, pred_years=(2016,))

    assert logs_base[0]["purge_gap_days"] >= LABEL_HORIZON_DAYS
    assert logs_base[0]["max_label_end_date"] <= logs_base[0]["cutoff_date"]
    assert logs_base[0]["intercept"] == pytest.approx(logs_pert[0]["intercept"], abs=0.0, rel=0.0)
    for fn in FEATURE_NAMES:
        assert logs_base[0]["coefs"][fn] == pytest.approx(logs_pert[0]["coefs"][fn], abs=0.0, rel=0.0)

    # 4. Verify T+1 application: exposure applied on first day of 2016 uses cutoff_idx signal,
    #    NOT first day of 2016 signal, so it MUST be identical despite 2016 data being corrupted!
    exp_base, _ = build_exposure_series_2016_2024(mod_base, pred_years=(2016,))
    exp_pert, _ = build_exposure_series_2016_2024(mod_pert, pred_years=(2016,))
    for col in ("p_hat", "e_learned", "e_b1", "e_b2", "e_b3"):
        assert exp_base.loc[0, col] == pytest.approx(exp_pert.loc[0, col], abs=0.0, rel=0.0), (
            f"T+1 causality violated on day 0 for {col}"
        )


def test_i014_causality_and_era_boundary_isolation():
    """Verify I014 down-week flags & SW-L1 features are strictly causal and never roll across taxonomy breaks."""
    # Span across the 2014-02-21 SW2003 -> SW2014 break (e.g., 2013-01-04 .. 2014-09-30)
    dates = [d.date() for d in pd.bdate_range("2013-01-04", "2014-09-30")]
    n = len(dates)
    rng = np.random.default_rng(99)
    r_sg0 = rng.normal(0.0, 0.015, size=n)
    r_mkt = rng.normal(0.0, 0.012, size=n)

    sg0_df = pl.DataFrame(
        {
            "date": dates,
            "day_id": np.arange(n, dtype=np.int32),
            "sg0_ret": r_sg0,
        }
    )

    mkt_rows = []
    sw_rows = []
    codes = ["110000", "220000", "230000", "240000"]
    for i, d in enumerate(dates):
        mkt_rows.append(
            {
                "date": d,
                "scope": "market",
                "sw_l1": "ALL",
                "ew_ret": float(r_mkt[i]),
                "total_amount": 1e11,
                "n_valid_ret": 2000,
            }
        )
        for c in codes:
            sw_rows.append(
                {
                    "date": d,
                    "scope": "sw_l1",
                    "sw_l1": c,
                    "ew_ret": float(r_mkt[i] + rng.normal(0.0, 0.008)),
                    "total_amount": float(1e10 * (1.0 + rng.normal(0.0, 0.1))),
                    "n_valid_ret": 80,
                }
            )
    md_base = pl.DataFrame(mkt_rows + sw_rows)

    wk_sg0_base, wk_sw_base = build_i014_weekly_panel(sg0_df, md_base, vol_lookback_weeks=20, vol_min_weeks=10)

    # 1. Era boundary check: immediately after 2014-02-21, 20-day RS & amt_share_z_20d MUST be NaN
    #    for the first ~19 trading days of SW2014 (proving zero rolling across the break!).
    early_sw2014 = wk_sw_base[(wk_sw_base["era"] == "SW2014") & (wk_sw_base["week_end"] < pd.Timestamp("2014-03-18"))]
    assert len(early_sw2014) > 0
    assert early_sw2014["rs_20d"].isna().all(), "rs_20d rolled across 2014-02-21 taxonomy break!"
    assert early_sw2014["amt_share_z_20d"].isna().all(), "amt_share_z_20d rolled across 2014-02-21 break!"

    # 2. Causality check: corrupt sg0 and industry data strictly AFTER 2013-10-31
    cut_d = dt.date(2013, 10, 31)
    sg0_fut = sg0_df.with_columns(
        pl.when(pl.col("date") > pl.lit(cut_d)).then(-0.09).otherwise(pl.col("sg0_ret")).alias("sg0_ret")
    )
    md_fut = md_base.with_columns(
        pl.when(pl.col("date") > pl.lit(cut_d)).then(-0.09).otherwise(pl.col("ew_ret")).alias("ew_ret"),
        pl.when(pl.col("date") > pl.lit(cut_d)).then(5e11).otherwise(pl.col("total_amount")).alias("total_amount"),
    )
    wk_sg0_fut, wk_sw_fut = build_i014_weekly_panel(sg0_fut, md_fut, vol_lookback_weeks=20, vol_min_weeks=10)

    # Every week ending strictly <= 2013-10-25 (before cut_d) must have identical down_1sigma flag & features!
    safe_cut = pd.Timestamp("2013-10-25")
    g_b = wk_sg0_base[wk_sg0_base["week_end"] <= safe_cut]
    g_f = wk_sg0_fut[wk_sg0_fut["week_end"] <= safe_cut]
    assert (g_b["is_down_1sigma"].to_numpy() == g_f["is_down_1sigma"].to_numpy()).all()

    s_b = wk_sw_base[wk_sw_base["week_end"] <= safe_cut].sort_values(["week_idx", "sw_l1"])
    s_f = wk_sw_fut[wk_sw_fut["week_end"] <= safe_cut].sort_values(["week_idx", "sw_l1"])
    for feat in I014_FEATURES:
        va = s_b[feat].to_numpy(dtype=np.float64)
        vb = s_f[feat].to_numpy(dtype=np.float64)
        assert np.array_equal(np.isnan(va), np.isnan(vb))
        ok = np.isfinite(va)
        assert np.allclose(va[ok], vb[ok], atol=0.0, rtol=0.0), f"Lookahead in I014 feature {feat}"


def test_stationary_bootstrap_sharpe_diff_properties():
    """Verify stationary bootstrap detects identical series (p=1, diff=0) and clear Sharpe edge (p<0.01)."""
    from research_reframe.l7.t.stats_eval import stationary_bootstrap_sharpe_diff

    rng = np.random.default_rng(77)
    r_b = rng.normal(0.0, 0.01, size=1000)
    same = stationary_bootstrap_sharpe_diff(r_b, r_b, mean_block=20.0, n_boot=500, seed=1)
    assert abs(same["delta_sharpe"]) < 1e-12
    assert same["p_two_sided"] > 0.99

    r_a = r_b + 0.0025  # +63% annualized alpha over r_b
    edge = stationary_bootstrap_sharpe_diff(r_a, r_b, mean_block=20.0, n_boot=500, seed=1)
    assert edge["delta_sharpe"] > 2.0
    assert edge["p_two_sided"] < 0.01
    assert edge["p_one_sided_gt"] < 0.01

