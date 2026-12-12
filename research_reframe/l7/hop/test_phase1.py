"""Unit tests for L7 HOP Phase 1-lite (H0 / H1, vectorized engine, 9 arms).

Required tests (§9 & §10):
1. Generator determinism;
2. Append-invariance of k and of all inputs (x_raw, x_tab_a6, bhat_grid, bhat_struct);
3. Physical separation of inputs and audit dicts;
4. Trunk parameter count alignment within ±10% across all 5 NN arms;
5. H0 smoke test (zero signal / no leak);
6. H1 world properties & shortcut audit (< 0.35).
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from research_reframe.l7.hop.engine import (
    NNTrainHP,
    evaluate_h0_null,
    fit_predict_lgbm_panel,
    fit_predict_nn_panel,
    run_shortcut_audit,
)
from research_reframe.l7.hop.models import assert_trunk_params_matched, build_all_nn_arms
from research_reframe.nullmarket.adapt_worlds_v2 import compute_daily_rank_ic_matrix
from research_reframe.nullmarket.hop_worlds import (
    HopWorldConfig,
    assert_inputs_audit_separated,
    generate_hop_panel,
)


def test_generator_determinism() -> None:
    cfg = HopWorldConfig(world_id="H1", panel_idx=0, days=320, warmup_days=100, train_days=120, stocks=64)
    in1, au1 = generate_hop_panel(cfg)
    in2, au2 = generate_hop_panel(cfg)
    for key in ("x_raw", "x_tab_a6", "bhat_grid", "bhat_struct", "y_hold_resid5", "elig"):
        assert np.array_equal(in1[key], in2[key], equal_nan=True), f"Non-deterministic inputs[{key}]"
    for key in ("k", "run_len", "is_drop", "is_reset", "oracle_score"):
        assert np.array_equal(au1[key], au2[key]), f"Non-deterministic audit[{key}]"


def test_append_invariance_k_and_inputs() -> None:
    T_short, T_long = 350, 410
    in_s, au_s = generate_hop_panel(
        HopWorldConfig(world_id="H1", panel_idx=1, days=T_short, warmup_days=100, train_days=150, stocks=64)
    )
    in_l, au_l = generate_hop_panel(
        HopWorldConfig(world_id="H1", panel_idx=1, days=T_long, warmup_days=100, train_days=150, stocks=64)
    )
    # Every causal state & input for t < T_short must be bit-identical
    for key in ("k", "run_len", "is_drop", "is_reset"):
        assert np.array_equal(au_s[key], au_l[key][:T_short]), f"Append-invariance failed on audit[{key}]"
    for key in ("x_raw", "x_tab_a6", "bhat_grid", "bhat_struct"):
        assert np.array_equal(in_s[key], in_l[key][:T_short]), f"Append-invariance failed on inputs[{key}]"
    # Forward 5-day label must match for all t < T_short - 5
    assert np.array_equal(in_s["y_hold_resid5"][: T_short - 5], in_l["y_hold_resid5"][: T_short - 5])


def test_inputs_audit_separation() -> None:
    inp, aud = generate_hop_panel(
        HopWorldConfig(world_id="H1", panel_idx=0, days=300, warmup_days=100, train_days=100, stocks=64)
    )
    assert_inputs_audit_separated(inp, aud)
    bad = dict(inp)
    bad["k"] = aud["k"]
    with pytest.raises(AssertionError):
        assert_inputs_audit_separated(bad, aud)


def test_trunk_params_matched_within_10pct() -> None:
    models = build_all_nn_arms(in_dim=7, d_model=64, bhat_dim=9, dropout=0.1)
    counts = assert_trunk_params_matched(models, tol=0.10)
    assert len(counts) == 5
    # Verify forward pass shapes on dummy batch
    xb = torch.randn(8, 40, 7)
    bb = torch.randn(8, 9)
    for name, m in models.items():
        y = m(xb, bb if name == "A1_bhat" else None)
        assert y.shape == (8,)
        assert torch.isfinite(y).all()


def test_h0_smoke_null() -> None:
    inp, aud = generate_hop_panel(
        HopWorldConfig(world_id="H0", panel_idx=0, days=450, warmup_days=100, train_days=200, stocks=64)
    )
    assert aud["oracle_ic_test"] == 0.0
    assert np.all(aud["oracle_score"] == 0.0)
    hp = NNTrainHP(lr=1e-3, epochs=3, batch_days=16)
    p_nn, info = fit_predict_nn_panel(inp, "A1_GRU", seed=101, hp=hp, device="cpu")
    p_lgb, _ = fit_predict_lgbm_panel(inp, "A6", seed=101, n_jobs=4)
    assert np.isfinite(p_nn).all() and np.isfinite(p_lgb).all()
    y_te = inp["y_hold_resid5"][inp["t_split"] : inp["days"] - 5]
    m_te = np.isfinite(y_te)
    ic_nn = compute_daily_rank_ic_matrix(p_nn, y_te, m_te)
    ic_lgb = compute_daily_rank_ic_matrix(p_lgb, y_te, m_te)
    # Smoke check: mean IC near 0 (within 3 SE on 145 days)
    res_nn = evaluate_h0_null(ic_nn[None, :])
    assert abs(res_nn["pooled_mean_ic"]) <= 3.0 * res_nn["pooled_se"]
    assert abs(float(np.nanmean(ic_lgb))) <= 3.0 * float(np.nanstd(ic_lgb)) / np.sqrt(len(ic_lgb))


def test_h1_world_properties_and_shortcut_audit() -> None:
    inp, aud = generate_hop_panel(HopWorldConfig(world_id="H1", panel_idx=0))
    assert 0.12 <= aud["trigger_rate"] <= 0.20, f"trigger_rate={aud['trigger_rate']}"
    assert aud["p_run_le_L"] >= 0.95, f"p_run_le_L={aud['p_run_le_L']}"
    assert 0.08 <= aud["oracle_ic_test"] <= 0.15, f"oracle_ic_test={aud['oracle_ic_test']}"
    assert abs(aud["mean_drift_on_drop"]) < 0.15, f"mean_drift_on_drop={aud['mean_drift_on_drop']}"
    sc = run_shortcut_audit(inp, aud, n_jobs=8)
    assert sc["pass_lt_035"], f"Shortcut audit failed: {sc}"
