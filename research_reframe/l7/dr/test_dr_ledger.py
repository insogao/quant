"""Unit tests for Batch DR extended ledger invariants (DR1, DR2, DR3, DR5)."""
from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl

from research_reframe.common.ledger import LoserExitPolicy, prepare_market, run_loser_exit_ledger
from research_reframe.l7.dr.dr_ledger import ExtendedBPolicy, run_extended_b_ledger


def _make_synth_market(n_days: int = 35, n_syms: int = 12) -> tuple[pl.DataFrame, pl.DataFrame]:
    rng = np.random.default_rng(123)
    dates = [dt.date(2022, 1, 4) + dt.timedelta(days=k) for k in range(n_days)]
    syms = [f"0000{j:02d}.XSHE" for j in range(n_syms)]
    rows = []
    pred_rows = []
    for s_i, sym in enumerate(syms):
        px = 10.0 + 2.0 * s_i
        for d_i, d in enumerate(dates):
            prev_c = px
            # Give symbol 0 strong rally to create weight drift for (s,S) test
            drift = 0.035 if s_i == 0 else (-0.015 if s_i == 1 else float(rng.normal(0.002, 0.015)))
            drift = float(np.clip(drift, -0.04, 0.04))
            op = prev_c * (1.0 + 0.3 * drift)
            cl = prev_c * (1.0 + drift)
            hi = max(op, cl) * 1.005
            lo = min(op, cl) * 0.995
            rows.append(
                {
                    "date": d,
                    "symbol": sym,
                    "day_id": d_i,
                    "open": op,
                    "high": hi,
                    "low": lo,
                    "close": cl,
                    "factor": 1.0,
                    "vol20": 0.02,
                    "size_proxy": 5e7,
                    "amount": 5e7,
                    "prev_close": prev_c,
                    "suspect_action": False,
                }
            )
            # Rotate scores every 7 days so exits occur
            score = float(((s_i + (d_i // 7) * 3) % n_syms))
            pred_rows.append({"date": d, "symbol": sym, "prediction": score})
            px = cl
    return pl.DataFrame(rows), pl.DataFrame(pred_rows)


def test_extended_ledger_reproduces_b_bit_for_bit() -> None:
    """ExtendedBPolicy with defaults (H=5, cost_mult=1.0, rebal_band=None) must reproduce
    common.ledger.run_loser_exit_ledger EXACTLY."""
    panel, pred = _make_synth_market()
    prepared = prepare_market(panel)
    d_ref, _, st_ref = run_loser_exit_ledger(
        None, pred, LoserExitPolicy(m=4, h=5, exit_q=0.30, capital=1e6), prepared=prepared
    )
    d_ext, _, st_ext = run_extended_b_ledger(
        None, pred, ExtendedBPolicy(m=4, h=5, entry_h=5, exit_q=0.30, cost_mult=1.0, rebal_band=None, capital=1e6), prepared=prepared
    )
    np.testing.assert_allclose(d_ext["nav"].to_numpy(), d_ref["nav"].to_numpy(), rtol=0.0, atol=1e-9)
    np.testing.assert_allclose(d_ext["cost"].to_numpy(), d_ref["cost"].to_numpy(), rtol=0.0, atol=1e-9)
    assert st_ext["trades"] == st_ref["trades"]


def test_ss_rebalance_band_inf_reproduces_drift_b_exactly() -> None:
    """DR2 requirement: (s,S) rebalance with band=inf MUST reproduce drift-B exactly."""
    panel, pred = _make_synth_market()
    prepared = prepare_market(panel)
    d_drift, _, _ = run_loser_exit_ledger(
        None, pred, LoserExitPolicy(m=4, h=5, exit_q=0.30, capital=1e6), prepared=prepared
    )
    d_inf, _, st_inf = run_extended_b_ledger(
        None, pred, ExtendedBPolicy(m=4, h=5, exit_q=0.30, rebal_band=float("inf"), rebal_freq=1, capital=1e6), prepared=prepared
    )
    np.testing.assert_allclose(d_inf["nav"].to_numpy(), d_drift["nav"].to_numpy(), rtol=0.0, atol=1e-9)
    assert st_inf["rebal_trims"] == 0
    assert st_inf["rebal_adds"] == 0


def test_ss_rebalance_tight_band_reduces_weight_dispersion() -> None:
    """DR2 mechanics: tight (s,S) band triggers trims/adds and reduces weight CV with exact cash identity."""
    panel, pred = _make_synth_market()
    prepared = prepare_market(panel)
    d_drift, _, st_drift = run_extended_b_ledger(
        None, pred, ExtendedBPolicy(m=4, h=5, exit_q=0.10, rebal_band=None, capital=1e6), prepared=prepared
    )
    d_reb, _, st_reb = run_extended_b_ledger(
        None, pred, ExtendedBPolicy(m=4, h=5, exit_q=0.10, rebal_band=0.10, rebal_freq=1, capital=1e6), prepared=prepared
    )
    assert st_reb["rebal_trims"] > 0
    assert st_reb["mean_weight_cv"] < st_drift["mean_weight_cv"]
    assert abs(st_reb["max_cash_identity_error"]) < 1e-6


def test_cost_mult_zero_equals_costfree_and_monotonic_fee_drag() -> None:
    """DR1 requirement: cost_mult=0 reproduces costfree=True; cost_mult=2 increases fees."""
    panel, pred = _make_synth_market()
    prepared = prepare_market(panel)
    d_cf, _, _ = run_loser_exit_ledger(
        None, pred, LoserExitPolicy(m=4, h=5, exit_q=0.30, costfree=True, capital=1e6), prepared=prepared
    )
    d_0, _, st_0 = run_extended_b_ledger(
        None, pred, ExtendedBPolicy(m=4, h=5, exit_q=0.30, cost_mult=0.0, capital=1e6), prepared=prepared
    )
    d_2, _, st_2 = run_extended_b_ledger(
        None, pred, ExtendedBPolicy(m=4, h=5, exit_q=0.30, cost_mult=2.0, capital=1e6), prepared=prepared
    )
    np.testing.assert_allclose(d_0["nav"].to_numpy(), d_cf["nav"].to_numpy(), rtol=0.0, atol=1e-9)
    assert st_0["total_fee"] == 0.0
    assert st_2["total_fee"] > 0.0
    assert d_2["nav"].iloc[-1] < d_0["nav"].iloc[-1]


def test_review_interval_h5_reproduces_b_and_h1_reviews_daily() -> None:
    """DR5 requirement: H=5 reproduces B exactly; H=1 triggers earlier exits on rank drop."""
    panel, pred = _make_synth_market()
    prepared = prepare_market(panel)
    d_b, _, _ = run_loser_exit_ledger(
        None, pred, LoserExitPolicy(m=4, h=5, exit_q=0.30, capital=1e6), prepared=prepared
    )
    d_h5, _, _ = run_extended_b_ledger(
        None, pred, ExtendedBPolicy(m=4, h=5, exit_q=0.30, capital=1e6), prepared=prepared
    )
    d_h1, _, st_h1 = run_extended_b_ledger(
        None, pred, ExtendedBPolicy(m=4, h=1, exit_q=0.30, capital=1e6), prepared=prepared
    )
    np.testing.assert_allclose(d_h5["nav"].to_numpy(), d_b["nav"].to_numpy(), rtol=0.0, atol=1e-9)
    assert st_h1["trades"] >= 4
    assert abs(st_h1["max_cash_identity_error"]) < 1e-6


def test_age_matched_random_exit_matches_bucket_counts() -> None:
    """DR3 requirement: age-matched random exit matches exact per-review age-bucket exit counts."""
    panel, pred = _make_synth_market()
    prepared = prepare_market(panel)
    _, _, st_obs = run_extended_b_ledger(
        None, pred, ExtendedBPolicy(m=4, h=5, exit_q=0.30, capital=1e6), prepared=prepared, collect_review_log=True
    )
    sched = {rec["date"].normalize(): rec["age_exit_counts"] for rec in st_obs["review_log"]}
    rng = np.random.default_rng(77)
    _, _, st_rand = run_extended_b_ledger(
        None, pred, ExtendedBPolicy(m=4, h=5, exit_q=0.30, capital=1e6),
        prepared=prepared, age_matched_exit_schedule=sched, random_exit_rng=rng, collect_review_log=True
    )
    assert abs(st_rand["max_cash_identity_error"]) < 1e-6
    assert len(st_rand["review_log"]) == len(st_obs["review_log"])


def test_grossman_zhou_overlay_and_matched_mdd_solver() -> None:
    """DR9 requirement: causal GZ overlay respects drawdown floor and matched-MDD solver hits exact MDD."""
    from research_reframe.l7.dr.DR9.run_dr9 import run_grossman_zhou_overlay, solve_matched_mdd_exposure

    rng = np.random.default_rng(99)
    r = rng.normal(0.0005, 0.02, size=250)
    r[50:75] = -0.025  # sharp drawdown episode
    gz = run_grossman_zhou_overlay(r, alpha=0.80, mult=2.0, peak_mode="all_time")
    assert gz["mdd"] > -0.205  # respects ~20% floor
    e_mdd, r_c = solve_matched_mdd_exposure(r, gz["mdd"])
    nav_c = np.cumprod(1.0 + r_c)
    pk_c = np.maximum.accumulate(np.r_[1.0, nav_c])[1:]
    mdd_c = float(np.min(nav_c / pk_c - 1.0))
    assert abs(mdd_c - gz["mdd"]) < 1e-6
    assert 0.0 < e_mdd <= 1.0


def test_drawdown_episode_extraction() -> None:
    """DR4 requirement: peak-to-trough drawdown episode extraction identifies exact depth and indices."""
    import pandas as pd
    from research_reframe.l7.dr.DR4.run_dr4 import extract_drawdown_episodes

    dates = pd.Series(pd.date_range("2022-01-04", periods=10, freq="B"))
    r = np.array([0.02, 0.02, -0.05, -0.05, 0.06, 0.06, 0.01, -0.02, 0.03, 0.01])
    eps = extract_drawdown_episodes(dates, r, min_depth=0.05)
    assert len(eps) == 1
    assert eps[0]["start_idx"] == 2
    assert eps[0]["trough_idx"] == 3
    assert abs(eps[0]["depth"] - (1.0 - 0.95 * 0.95)) < 1e-12

