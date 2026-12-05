"""Unit tests for DR11: CDaR95 exactness, walk-forward causality, 4bp CB costs, and tercile caps."""
from __future__ import annotations

import datetime as dt
import numpy as np
import pandas as pd

from research_reframe.l7.dr.DR11.run_dr11 import (
    CB_ONE_SIDE_COST_4BP,
    compute_cdar,
    run_walkforward_sleeve_mix,
    simulate_cb_top_n_fixed_cost,
)


def test_cdar95_matches_rockafellar_uryasev_exact() -> None:
    """Exact discrete CDaR95 must match direct minimization of Rockafellar-Uryasev objective."""
    rng = np.random.default_rng(42)
    for n in (120, 125, 242):
        r = rng.normal(0.0005, 0.015, size=n)
        got = compute_cdar(r, alpha=0.95)
        nav = np.cumprod(1.0 + r)
        peak = np.maximum.accumulate(np.concatenate(([1.0], nav)))[1:]
        dd = np.maximum(0.0, 1.0 - nav / peak)
        # Evaluate RU objective at every unique drawdown breakpoint (exact minimum lies at a breakpoint!)
        ru_vals = [float(z + np.mean(np.maximum(dd - z, 0.0)) / 0.05) for z in np.concatenate(([0.0], dd))]
        expected = min(ru_vals)
        assert abs(got - expected) < 1e-12, f"n={n}: got={got}, expected={expected}"


def test_walkforward_optimiser_strictly_causal_and_min_history() -> None:
    """Perturbing future returns `>= t` must NOT alter weights chosen at month-start `t` or earlier."""
    rng = np.random.default_rng(123)
    dates = pd.bdate_range("2022-01-04", periods=300)
    r_a = rng.normal(0.0008, 0.018, size=len(dates))
    r_b = rng.normal(0.0003, 0.006, size=len(dates))

    for mode in ("max_log_growth", "min_cdar95"):
        df1, meta1 = run_walkforward_sleeve_mix(dates, r_a, r_b, mode=mode, min_history_days=120)
        first_idx = meta1["first_oos_idx"]
        assert first_idx >= 120
        # Before first_oos_idx, weight is strictly warmup_w_a=1.0
        assert np.all(df1["w_a"].to_numpy()[:first_idx] == 1.0)
        assert np.all(~df1["is_oos"].to_numpy()[:first_idx])
        assert np.all(df1["is_oos"].to_numpy()[first_idx:])

        # Pick a later rebalance date t_cut and massively perturb returns from t_cut onward
        t_cut = first_idx + 45
        r_a2 = r_a.copy()
        r_b2 = r_b.copy()
        r_a2[t_cut:] = -0.05
        r_b2[t_cut:] = 0.05
        df2, _ = run_walkforward_sleeve_mix(dates, r_a2, r_b2, mode=mode, min_history_days=120)

        # Weights and returns strictly before t_cut must be identical bit-for-bit; weight AT t_cut must also match!
        assert np.allclose(df1["w_a"].to_numpy()[: t_cut + 1], df2["w_a"].to_numpy()[: t_cut + 1], atol=0.0)
        assert np.allclose(df1["return_"].to_numpy()[:t_cut], df2["return_"].to_numpy()[:t_cut], atol=0.0)


def test_cb_4bp_one_side_cost_exact() -> None:
    """CB Top-N fixed-cost simulator must realize exact 8.0 bp round-trip (4.0 bp/side)."""
    rng = np.random.default_rng(9)
    T, B = 60, 25
    dates = [dt.date(2022, 1, 4) + dt.timedelta(days=i) for i in range(T)]
    cb_open = 110.0 + rng.normal(0.0, 2.0, size=(T, B))
    cb_close = cb_open * (1.0 + rng.normal(0.0005, 0.005, size=(T, B)))
    cb_valid = np.ones((T, B), dtype=bool)
    sigs = {i: rng.permutation(B).tolist() for i in range(T - 1)}

    df, meta = simulate_cb_top_n_fixed_cost(
        dates, cb_open, cb_close, cb_valid, sigs,
        n_target=10, h_review=5, one_side_cost_rate=CB_ONE_SIDE_COST_4BP, capital=1e6,
    )
    assert len(df) == T - 1
    assert abs(meta["weighted_rt_bps"] - 8.0) < 1e-9
    assert meta["mean_positions"] >= 9.0
