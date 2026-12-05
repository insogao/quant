"""Unit tests for causal trend episodes and frozen-curve abnormal premium decomposition."""
from __future__ import annotations

import numpy as np
import pandas as pd

from cb_research.prem.episodes import (
    build_trend_episodes,
    detect_causal_episodes_for_bond,
    fit_daily_premium_curves,
)


def test_episode_state_machine_start_end_and_cooldown():
    # 20 trading days
    # Day 0: slope <= 0 -> no start
    # Day 1: slope > 0, ar=1.1 (<=1.2) -> no start
    # Day 2: slope > 0, ar=1.3 -> START ep 0 (day 0)
    # Day 3: slope <= 0 (1st nonpos) -> stays in ep 0 (day 1)
    # Day 4: slope > 0 -> resets nonpos counter, stays in ep 0 (day 2)
    # Day 5: slope <= 0 (1st nonpos) -> stays in ep 0 (day 3)
    # Day 6: slope <= 0 (2nd consecutive nonpos) -> END ep 0 (day 4), cooldown = days 7..16 (10 days)
    # Day 16: idx - last_end = 16 - 6 = 10 -> still in cooldown! MUST NOT start!
    # Day 17: idx - last_end = 17 - 6 = 11 > 10, slope > 0, ar=1.5 -> START ep 1 (day 0)!
    n = 20
    slope = np.array([-1, 1, 1, -1, 1, -1, -1] + [1] * 13, dtype=float)
    ar = np.array([1.5, 1.1, 1.3, 1.0, 1.0, 1.0, 1.0] + [1.5] * 13, dtype=float)
    elig = np.ones(n, dtype=bool)
    hq = np.ones(n, dtype=bool)

    ep, day = detect_causal_episodes_for_bond(slope, ar, elig, hq, amount_ratio_threshold=1.2, cooldown_days=10, end_neg_days=2)
    assert list(ep[:7]) == [-1, -1, 0, 0, 0, 0, 0]
    assert list(day[:7]) == [-1, -1, 0, 1, 2, 3, 4]
    # Cooldown days 7..16 all -1
    assert all(ep[7:17] == -1)
    # Day 17 starts ep 1
    assert ep[17] == 1 and day[17] == 0
    assert ep[18] == 1 and day[18] == 1

    # Strict causality test: prefix truncation yields identical outputs
    for k in range(1, n + 1):
        ep_k, day_k = detect_causal_episodes_for_bond(
            slope[:k], ar[:k], elig[:k], hq[:k], amount_ratio_threshold=1.2, cooldown_days=10, end_neg_days=2
        )
        assert list(ep_k) == list(ep[:k])
        assert list(day_k) == list(day[:k])


def test_frozen_curve_decomposition_exact_reconciliation():
    """Verify abn_frozen_t == curve_shift_t + idio_resid_t and delta_abn_frozen == curve_shift + delta_idio."""
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2024-01-02", periods=6)
    n_bonds = 40
    rows = []
    # Market curve shifts upward by +0.01 log-premium per day
    for t_idx, dt in enumerate(dates):
        for b in range(n_bonds):
            parity = 70.0 + b * 2.5 + t_idx * 1.5
            m = np.log(parity / 100.0)
            true_curve = 0.25 - 0.35 * m + 0.08 * (m ** 2) + 0.01 * t_idx
            idio = 0.02 * rng.standard_normal() + (0.015 * t_idx if b == 0 else 0.0)
            prem_pct = np.expm1(true_curve + idio) * 100.0
            bond_close = max(101.0, parity * (1.0 + prem_pct / 100.0))
            rows.append(
                {
                    "bond_code": f"11{b:04d}",
                    "underlying_code": f"60{b:04d}",
                    "trading_date": dt,
                    "segment": "S3",
                    "bond_close": bond_close,
                    "stock_adj_close": 10.0 * (1.0 + 0.02 * t_idx),
                    "pit_conversion_value": parity,
                    "pit_premium_pct": prem_pct,
                    "eligible_clean": True,
                    "has_quote": True,
                    "stock_ma5_slope": 0.5 if t_idx < 4 else -0.2,
                    "stock_amount_ratio": 1.5 if t_idx == 1 else 1.0,
                    "call_count_window": 0,
                    "call_trigger_days": 15,
                    "call_triggered_mech": False,
                }
            )
    panel = pd.DataFrame(rows)
    coefs, fitted = fit_daily_premium_curves(panel, min_bonds=30)
    assert len(coefs) == len(dates)

    obs, summary = build_trend_episodes(fitted, coefs)
    assert len(summary) == n_bonds
    # Exact algebraic identity
    np.testing.assert_allclose(
        obs["abn_frozen"].to_numpy(),
        (obs["curve_shift"] + obs["idio_resid_t"]).to_numpy(),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        obs["delta_abn_frozen"].to_numpy(),
        (obs["curve_shift"] + obs["delta_idio"]).to_numpy(),
        atol=1e-12,
    )
    # On day 0 of each episode, curve_shift == 0 and delta_abn_frozen == 0
    d0 = obs[obs["day_since_start"] == 0]
    np.testing.assert_allclose(d0["curve_shift"].to_numpy(), 0.0, atol=1e-12)
    np.testing.assert_allclose(d0["delta_abn_frozen"].to_numpy(), 0.0, atol=1e-12)
    # On day 2 (2 days after t0), market curve shifted +0.02 in log units
    d2 = obs[obs["day_since_start"] == 2]
    assert np.median(d2["curve_shift"]) > 0.015
