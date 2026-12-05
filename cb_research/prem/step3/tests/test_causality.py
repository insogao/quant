"""Unit tests for strict causality and sealed-data compliance of CB-PREM Step 3 signals (E-H2, T-H1, T-H2, T-H3)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cb_research.prem.step3.common import (
    assert_max_date_not_sealed,
    holm_bonferroni,
    log_step3_record,
)
from cb_research.prem.step3.eh2 import compute_eh2_features_and_forward_returns
from cb_research.prem.step3.part_t import (
    compute_causal_episode_states,
    compute_causal_top_tercile_flags,
)
from cb_research.prem.step3.th3 import compute_intraday_th3_signals


def _make_synthetic_daily_panel(n_days: int = 30, n_bonds: int = 40, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-12-01", periods=n_days)
    rows = []
    for b in range(n_bonds):
        bcode = f"11{b:04d}"
        ucode = f"60{b:04d}"
        px_b = 115.0 + np.cumsum(rng.normal(0, 0.6, n_days))
        px_s = 10.0 + np.cumsum(rng.normal(0, 0.15, n_days))
        cp = 9.0
        for i, dt in enumerate(dates):
            bo = float(px_b[i] * (1.0 + rng.normal(0, 0.002)))
            bc = float(px_b[i])
            sc = float(max(px_s[i], 1.0))
            cv = 100.0 * sc / cp
            prem = (bc / cv - 1.0) * 100.0
            rows.append(
                dict(
                    bond_code=bcode,
                    underlying_code=ucode,
                    trading_date=dt,
                    bond_open=bo,
                    bond_close=bc,
                    pit_conversion_price=cp,
                    pit_conversion_value=cv,
                    pit_premium_pct=prem,
                    hfq_factor=1.5,
                    stock_adj_close=sc * 1.5,
                    stock_halted=False,
                    stock_ma5_slope=float(rng.normal(0.01, 0.05)),
                    stock_amount_ratio=float(rng.uniform(0.7, 1.8)),
                    factor_a_eps=float(rng.normal(0.0, 0.08)),
                    call_count_window=int(i % 15),
                    call_triggered_mech=bool((i % 15) >= 12),
                    amount_bound=float(rng.uniform(5e6, 8e7)),
                    stock_vol60=float(rng.uniform(0.2, 0.5)),
                    balance_lag1=float(rng.uniform(3.0, 20.0)),
                    remaining_years=3.5 - i / 252.0,
                    first_5_days=False,
                    exit_endpoint=False,
                    eligible_clean=True,
                    bond_ge_100=bc >= 100.0,
                    segment="S3",
                )
            )
    return pd.DataFrame(rows)


def test_sealed_date_guards(tmp_path):
    assert assert_max_date_not_sealed(pd.to_datetime(["2020-01-02", "2026-09-30"])) == "2026-09-30"
    with pytest.raises(RuntimeError, match="SEALED DATA VIOLATION"):
        assert_max_date_not_sealed(pd.to_datetime(["2026-09-30", "2026-10-01"]))
    with pytest.raises(RuntimeError, match="SEALED DATA VIOLATION"):
        log_step3_record(
            "bad_test", "E-H2", {"x": 1}, max_date_read="2026-10-01", log_path=tmp_path / "a.jsonl"
        )
    rec = log_step3_record(
        "good_test", "E-H2", {"x": 1}, max_date_read="2026-09-30", log_path=tmp_path / "a.jsonl"
    )
    assert rec["trial_family"] == "cb_prem_step3"
    assert rec["sealed_access"] is False


def test_holm_bonferroni_exact():
    adj1 = holm_bonferroni([0.01, 0.04])
    np.testing.assert_allclose(adj1, [0.02, 0.04])
    adj2 = holm_bonferroni([0.04, 0.03])
    np.testing.assert_allclose(adj2, [0.06, 0.06])
    adj3 = holm_bonferroni([0.6, 0.8])
    np.testing.assert_allclose(adj3, [1.0, 1.0])


def test_eh2_signals_strictly_causal_and_no_close_to_close():
    df_base = _make_synthetic_daily_panel(n_days=25, n_bonds=10, seed=1)
    cutoff = pd.Timestamp(sorted(df_base["trading_date"].unique())[12])

    out_base = compute_eh2_features_and_forward_returns(df_base)

    # Perturb everything strictly AFTER cutoff
    df_pert = df_base.copy()
    fut = df_pert["trading_date"] > cutoff
    df_pert.loc[fut, "bond_open"] *= 1.5
    df_pert.loc[fut, "bond_close"] *= 0.7
    df_pert.loc[fut, "stock_ma5_slope"] = -99.0
    df_pert.loc[fut, "stock_amount_ratio"] = 0.01
    df_pert.loc[fut, "factor_a_eps"] = 9.9
    df_pert.loc[fut, "pit_conversion_value"] = 50.0
    df_pert.loc[fut, "call_count_window"] = 30
    out_pert = compute_eh2_features_and_forward_returns(df_pert)

    past = out_base["trading_date"] <= cutoff
    sig_cols = [
        "cheap_raw", "trend_ma", "trend_vol", "trend_joint",
        "bond_rev5", "mon_lt80", "mon_100_120", "mon_120_140", "mon_ge140",
        "call_frac", "call_trig_ind", "double_low",
    ]
    for c in sig_cols:
        s1 = out_base.loc[past, c].reset_index(drop=True)
        s2 = out_pert.loc[past, c].reset_index(drop=True)
        pd.testing.assert_series_equal(s1, s2, check_exact=True)

    # Verify fwd_ret_5d_open at cutoff uses T+1 open (NOT T close!)
    df_chg_tclose = df_base.copy()
    df_chg_tclose.loc[df_chg_tclose["trading_date"] == cutoff, "bond_close"] *= 1.25
    out_tclose = compute_eh2_features_and_forward_returns(df_chg_tclose)
    at_cut = out_base["trading_date"] == cutoff
    pd.testing.assert_series_equal(
        out_base.loc[at_cut, "fwd_ret_5d_open"].reset_index(drop=True),
        out_tclose.loc[at_cut, "fwd_ret_5d_open"].reset_index(drop=True),
        check_exact=True,
    )
    # Changing T+1 open MUST change fwd_ret_5d_open at cutoff
    next_dt = pd.Timestamp(sorted(df_base["trading_date"].unique())[13])
    df_chg_t1open = df_base.copy()
    df_chg_t1open.loc[df_chg_t1open["trading_date"] == next_dt, "bond_open"] *= 1.10
    out_t1open = compute_eh2_features_and_forward_returns(df_chg_t1open)
    assert not np.allclose(
        out_base.loc[at_cut, "fwd_ret_5d_open"].to_numpy(),
        out_t1open.loc[at_cut, "fwd_ret_5d_open"].to_numpy(),
    )


def test_th1_causal_top_tercile_no_future_or_sameday_leak():
    rng = np.random.default_rng(7)
    dates = np.repeat(pd.bdate_range("2020-01-02", periods=30).to_numpy(), 5)
    vals = rng.normal(0.0, 0.02, len(dates))

    thr_base, top_base = compute_causal_top_tercile_flags(dates, vals, min_prior=40)

    # Perturb values on day 20 AND all days > day 20
    cut_dt = pd.bdate_range("2020-01-02", periods=30)[20]
    vals_pert = vals.copy()
    vals_pert[dates >= cut_dt] += 5.0
    thr_pert, top_pert = compute_causal_top_tercile_flags(dates, vals_pert, min_prior=40)

    # Threshold on cut_dt (and all earlier dates) MUST NOT change (strictly prior dates only!)
    le_mask = dates <= cut_dt
    np.testing.assert_allclose(thr_base[le_mask], thr_pert[le_mask], equal_nan=True)
    # Flags strictly before cut_dt MUST NOT change
    lt_mask = dates < cut_dt
    np.testing.assert_allclose(top_base[lt_mask], top_pert[lt_mask], equal_nan=True)


def test_th2_causal_episode_states_and_pullback_trigger():
    # Build two episodes:
    # Ep 0: peaks on d=2 (abn=0.05), pulls back by >= 1*sigma (0.02) on d=3 while MA5 > 0 -> triggers on d=3
    # Ep 1: pulls back >= 1*sigma ONLY on d=2 when MA5<=0 for 2nd consecutive day (ended_by_ma_at_d=True) -> MUST NOT trigger
    ep_df = pd.DataFrame(
        [
            # Episode 0
            dict(episode_id=0, day_since_start=0, stock_ma5_slope=0.05, abn_frozen=0.00, sigma_t0=0.02),
            dict(episode_id=0, day_since_start=1, stock_ma5_slope=0.04, abn_frozen=0.03, sigma_t0=0.02),
            dict(episode_id=0, day_since_start=2, stock_ma5_slope=0.02, abn_frozen=0.05, sigma_t0=0.02),
            dict(episode_id=0, day_since_start=3, stock_ma5_slope=0.01, abn_frozen=0.025, sigma_t0=0.02),
            dict(episode_id=0, day_since_start=4, stock_ma5_slope=-0.01, abn_frozen=0.01, sigma_t0=0.02),
            dict(episode_id=0, day_since_start=5, stock_ma5_slope=-0.02, abn_frozen=0.00, sigma_t0=0.02),
            # Episode 1 (ends causally on d=2 because d=1 and d=2 both <= 0)
            dict(episode_id=1, day_since_start=0, stock_ma5_slope=0.05, abn_frozen=0.02, sigma_t0=0.01),
            dict(episode_id=1, day_since_start=1, stock_ma5_slope=-0.01, abn_frozen=0.02, sigma_t0=0.01),
            dict(episode_id=1, day_since_start=2, stock_ma5_slope=-0.02, abn_frozen=-0.05, sigma_t0=0.01),
        ]
    )
    out = compute_causal_episode_states(ep_df)
    ep0 = out[out["episode_id"] == 0].reset_index(drop=True)
    ep1 = out[out["episode_id"] == 1].reset_index(drop=True)

    assert ep0["th2_trigger_day"].tolist() == [False, False, False, True, False, False]
    assert ep0["ended_by_ma_at_d"].tolist() == [False, False, False, False, False, True]
    assert ep1["ended_by_ma_at_d"].tolist() == [False, False, True]
    assert ep1["th2_trigger_day"].tolist() == [False, False, False]

    # Causality perturbation test: mutate d > 2 in episode 0 -> d <= 2 states MUST be identical
    ep_pert = ep_df.copy()
    ep_pert.loc[(ep_pert["episode_id"] == 0) & (ep_pert["day_since_start"] > 2), "abn_frozen"] = 9.9
    ep_pert.loc[(ep_pert["episode_id"] == 0) & (ep_pert["day_since_start"] > 2), "stock_ma5_slope"] = -9.9
    out_pert = compute_causal_episode_states(ep_pert)
    m = out["day_since_start"] <= 2
    for col in ["consec_nonpos_ma", "ended_by_ma_at_d", "abn_peak_to_date", "pullback_from_peak", "th2_trigger_day"]:
        pd.testing.assert_series_equal(out.loc[m, col].reset_index(drop=True), out_pert.loc[m, col].reset_index(drop=True), check_exact=True)


def test_th3_intraday_signal_strictly_causal_before_1450_entry():
    daily = _make_synthetic_daily_panel(n_days=20, n_bonds=40, seed=99)
    rng = np.random.default_rng(100)
    dates = sorted(daily["trading_date"].unique())
    cutoff_dt = pd.Timestamp(dates[12])

    qmt = daily[["bond_code", "trading_date"]].copy()
    qmt["cb_px_1449"] = daily["bond_close"] * 0.999
    qmt["cb_px_1454"] = daily["bond_close"] * 1.001
    qmt["cb_vwap_1450_1455"] = daily["bond_close"] * (1.0 + rng.normal(0, 0.003, len(daily)))
    qmt["cb_amt_1450_1455"] = 1e6
    qmt["cb_vwap_1455_1456"] = daily["bond_close"] * (1.0 + rng.normal(0, 0.003, len(daily)))
    qmt["cb_amt_1455_1456"] = 5e5
    qmt["cb_vwap_0935"] = daily["bond_open"]
    qmt["cb_amt_0935"] = 1e6
    qmt["cb_vwap_1000"] = daily["bond_open"] * 1.002
    qmt["cb_amt_1000"] = 1e6

    stk = daily[["underlying_code", "trading_date"]].drop_duplicates().copy()
    stk["stk_px_1449"] = 10.5 + rng.normal(0, 0.3, len(stk))
    stk["stk_amt_1449"] = 5e7
    stk["stk_amt_ratio_1449"] = rng.uniform(0.8, 1.8, len(stk))
    stk["stk_px_1454"] = 10.6 + rng.normal(0, 0.3, len(stk))
    stk["stk_amt_1454"] = 5.2e7
    stk["stk_amt_ratio_1454"] = rng.uniform(0.8, 1.8, len(stk))

    out_base = compute_intraday_th3_signals(daily, qmt, stk, cutoff="1449")

    # Perturb: (a) ALL post-14:49 columns on cutoff_dt, (b) same-day end-of-day closes/volumes on cutoff_dt,
    # and (c) ALL columns on days > cutoff_dt!
    daily_p = daily.copy()
    qmt_p = qmt.copy()
    stk_p = stk.copy()

    on_cut = daily_p["trading_date"] == cutoff_dt
    after_cut = daily_p["trading_date"] > cutoff_dt
    daily_p.loc[on_cut, ["bond_close", "stock_adj_close", "amount_bound", "stock_vol60", "balance_lag1"]] *= 3.0
    daily_p.loc[after_cut, ["bond_open", "bond_close", "stock_adj_close", "amount_bound", "stock_vol60", "balance_lag1"]] *= 5.0

    qmt_p.loc[qmt_p["trading_date"] == cutoff_dt, ["cb_px_1454", "cb_vwap_1450_1455", "cb_vwap_1455_1456", "cb_vwap_0935", "cb_vwap_1000"]] *= 2.5
    qmt_p.loc[qmt_p["trading_date"] > cutoff_dt, ["cb_px_1449", "cb_px_1454", "cb_vwap_1450_1455", "cb_vwap_0935", "cb_vwap_1000"]] *= 2.5

    stk_p.loc[stk_p["trading_date"] == cutoff_dt, ["stk_px_1454", "stk_amt_1454", "stk_amt_ratio_1454"]] *= 4.0
    stk_p.loc[stk_p["trading_date"] > cutoff_dt, ["stk_px_1449", "stk_amt_1449", "stk_amt_ratio_1449"]] *= 4.0

    out_pert = compute_intraday_th3_signals(daily_p, qmt_p, stk_p, cutoff="1449")

    le_mask = out_base["trading_date"] <= cutoff_dt
    for col in ["ma5_slope_cut", "amt_ratio_cut", "parity_cut", "prem_cut", "eps_cut", "trend_up_cut", "signal_th3"]:
        pd.testing.assert_series_equal(
            out_base.loc[le_mask, col].reset_index(drop=True),
            out_pert.loc[le_mask, col].reset_index(drop=True),
            check_exact=False,
            atol=1e-12,
        )


def test_duckdb_floor_division_afternoon_timestamps_stay_same_day():
    import duckdb

    # 2026-01-05 09:31, 14:49, 14:55 CST (+08:00) in epoch ms
    ts_0931 = int(pd.Timestamp("2026-01-05 09:31:00+08:00").value // 10**6)
    ts_1449 = int(pd.Timestamp("2026-01-05 14:49:00+08:00").value // 10**6)
    ts_1455 = int(pd.Timestamp("2026-01-05 14:55:00+08:00").value // 10**6)

    c = duckdb.connect()
    try:
        df = c.sql(
            f"""
            SELECT
                DATE '1970-01-01' + CAST((CAST(ts // 60000 AS BIGINT) + 480) // 1440 AS INTEGER) AS dt,
                CAST(((CAST(ts // 60000 AS BIGINT) + 480) % 1440) AS INTEGER) AS mod_min
            FROM (VALUES ({ts_0931}), ({ts_1449}), ({ts_1455})) AS t(ts)
            """
        ).df()
    finally:
        c.close()

    assert list(pd.to_datetime(df["dt"]).dt.strftime("%Y-%m-%d")) == ["2026-01-05", "2026-01-05", "2026-01-05"]
    assert list(df["mod_min"]) == [571, 889, 895]
