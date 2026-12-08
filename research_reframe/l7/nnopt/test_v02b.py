"""Unit tests for L7 NNOPT Amendment v0.2b (`v02b_parity_configs.py` & `track_u_neutralize.py`):
1. Track U neutralization at `phi = 1.0` achieves exact machine-precision orthogonality `||X^T p_neut||_inf < 1e-10`.
2. Supervised Denoising AE (`V02bTabularNet`) adds noise ONLY in `train()` mode and is deterministic in `eval()` mode.
3. Era-robust loss penalizes cross-day IC variance exactly (`L = -mean_d(IC_d) + kappa * std_d(IC_d)`).
"""
from __future__ import annotations

import numpy as np
import torch

from research_reframe.common.tabular_nn import TabularNNConfig
from research_reframe.l7.nnopt.track_u_neutralize import neutralize_day_vector
from research_reframe.l7.nnopt.v02b_dae_n2_n4 import TabMDAENet, predict_tabm_dae
from research_reframe.l7.nnopt.v02b_parity_configs import (
    V02bNNConfig,
    V02bTabularNet,
    compute_v02b_loss,
)


def test_track_u_exact_orthogonality_phi1() -> None:
    rng = np.random.default_rng(2026)
    n = 300
    Xc = rng.standard_normal((n, 5))
    b = rng.integers(0, 4, size=n, dtype=np.int16)
    sw = rng.integers(0, 12, size=n, dtype=np.int16)
    p = 2.0 * Xc[:, 0] - 1.5 * Xc[:, 4] + 0.5 * (b == 3) + rng.standard_normal(n) * 0.2

    proj, r2 = neutralize_day_vector(p, Xc, b, sw, include_sw_l1=True)
    p_neut = p - 1.0 * proj
    assert 0.5 < r2 < 1.0
    # Orthogonality against intercept, all 5 continuous cols, all board dummies, and all sw_l1 dummies
    assert abs(float(p_neut.mean())) < 1e-10
    for c in range(5):
        assert abs(float(np.dot(p_neut, Xc[:, c]))) < 1e-9
    for bv in range(4):
        assert abs(float(np.dot(p_neut, (b == bv).astype(np.float64)))) < 1e-9
    for sv in range(12):
        assert abs(float(np.dot(p_neut, (sw == sv).astype(np.float64)))) < 1e-9


def test_dae_eval_determinism_and_era_robust_loss() -> None:
    torch.manual_seed(42)
    base_cfg = TabularNNConfig(n_num_features=12, n_nan_features=8, plr_freq=2, depth=1, width=32, dropout=0.0, n_members=1)
    vcfg = V02bNNConfig("test_dae", input_mode="rg", dae_sigma=0.3, dae_loss_weight=0.5, target_mode="mt3")
    m = V02bTabularNet(base_cfg, vcfg)

    xn = torch.randn(64, 12)
    xna = torch.zeros(64, 8)

    # Train mode adds Gaussian noise -> two forwards differ
    m.train()
    p1, r1 = m(xn, xna)
    p2, _ = m(xn, xna)
    assert r1 is not None and r1.shape == (64, 12)
    assert p1.shape == (64, 3)
    assert float((p1 - p2).abs().max().item()) > 1e-5

    # Eval mode adds zero noise -> deterministic bit-identical outputs
    m.eval()
    with torch.no_grad():
        pe1, _ = m(xn, xna)
        pe2, _ = m(xn, xna)
    assert float((pe1 - pe2).abs().max().item()) == 0.0

    # Era-robust loss check: 2 days with IC = +1.0 and IC = 0.0 -> mean=0.5, std=0.5 -> L = -0.5 + 1.0 * 0.5 = 0.0
    y = torch.cat([torch.linspace(-1, 1, 20), torch.linspace(-1, 1, 20)]).unsqueeze(-1)
    # Day 0: perfect correlation (+1); Day 1: orthogonal (cos vs linear odd function -> 0)
    p_d0 = torch.linspace(-1, 1, 20)
    p_d1 = (torch.linspace(-1, 1, 20) ** 2)  # symmetric even function -> 0 corr with symmetric odd y
    preds = torch.cat([p_d0, p_d1]).unsqueeze(-1)
    yv = torch.ones_like(y, dtype=torch.bool)
    l_k0 = compute_v02b_loss(preds, None, xn[:40], y, yv, [(0, 20), (20, 40)], head_weights=(1.0,), era_kappa=0.0)
    l_k1 = compute_v02b_loss(preds, None, xn[:40], y, yv, [(0, 20), (20, 40)], head_weights=(1.0,), era_kappa=1.0)
    assert abs(float(l_k0.item()) - (-0.5)) < 1e-3
    assert abs(float(l_k1.item()) - 0.0) < 1e-3


def test_tabm_dae_k8_eval_determinism_and_shapes() -> None:
    torch.manual_seed(7)
    cfg = TabularNNConfig(n_num_features=12, n_nan_features=8, plr_freq=2, depth=1, width=32, dropout=0.0, n_members=8, multi_task=True)
    m = TabMDAENet(cfg, dae_sigma=0.1)
    xn = torch.randn(40, 12)
    xna = torch.zeros(40, 8)
    m.train()
    p1, r1 = m(xn, xna)
    p2, _ = m(xn, xna)
    assert p1.shape == (40, 8, 3) and r1.shape == (40, 12)
    assert float((p1 - p2).abs().max().item()) > 1e-5
    p_ev1 = predict_tabm_dae(m, xn.numpy(), xna.numpy(), batch_rows=16, device="cpu")
    p_ev2 = predict_tabm_dae(m, xn.numpy(), xna.numpy(), batch_rows=16, device="cpu")
    assert p_ev1.shape == (40,) and float(np.max(np.abs(p_ev1 - p_ev2))) == 0.0
