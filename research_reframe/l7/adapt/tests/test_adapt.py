"""Mandatory unit tests for L7 ADAPT (I042 + I073 + I076 / E062).

Covers all §1, §2, §4 test requirements:
1. Causality (poisoning future inputs > t leaves past inputs & predictions bit-identical).
2. Append-invariance (appending future days leaves past normalized inputs bit-identical).
3. Eligibility/label perturbation (perturbing loss_mask, y_hold_resid5, and post-t suspension/limit flags
   leaves m_t and c_t bit-identical).
4. W7 leakage canary wiring (clean context_t gives IC ~ 0; leaking loss_mask triggers high detectable IC).
5. Independent-panel check (5 panels per world have independent realizations & distinct seeds).
6. W11 new-board mask invariance (masking new board restores bit-identical unaffected predictions).
7. Variance head stop-gradient decoupling (variance NLL produces strictly zero gradient on ranking trunk).
"""
from __future__ import annotations

import copy
import math

import numpy as np
import pytest
import torch

from research_reframe.l7.adapt.build_caches import (
    causal_rolling_rank_2d,
    causal_rolling_zscore_1d,
    causal_rolling_zscore_2d,
)
from research_reframe.l7.adapt.model import (
    AdaptModel,
    decoupled_variance_nll,
    make_adapt_config,
)
from research_reframe.l7.adapt.train import _build_day_tensors
from research_reframe.nullmarket.adapt_worlds import (
    WorldConfig,
    compute_daily_rank_ic_matrix,
    generate_world_panel,
)


def test_append_invariance_of_causal_normalizers() -> None:
    """Appending future rows MUST leave past normalized values bit-identical (§1.2)."""
    rng = np.random.default_rng(12345)
    T1, T2, N = 120, 160, 24
    vals = rng.normal(10.0, 2.0, size=(T2, N))
    valid = rng.random(size=(T2, N)) > 0.1

    r1 = causal_rolling_rank_2d(vals[:T1], valid[:T1], window=60)
    r2 = causal_rolling_rank_2d(vals, valid, window=60)
    assert np.array_equal(r1, r2[:T1]), "causal_rolling_rank_2d violated append-invariance!"

    z1 = causal_rolling_zscore_2d(vals[:T1], valid[:T1], window=20, min_obs=5)
    z2 = causal_rolling_zscore_2d(vals, valid, window=20, min_obs=5)
    assert np.array_equal(z1, z2[:T1]), "causal_rolling_zscore_2d violated append-invariance!"

    s1 = causal_rolling_zscore_1d(vals[:T1, 0], window=20, min_obs=5)
    s2 = causal_rolling_zscore_1d(vals[:, 0], window=20, min_obs=5)
    assert np.array_equal(s1, s2[:T1]), "causal_rolling_zscore_1d violated append-invariance!"


def test_causality_poisoned_future_bit_identical() -> None:
    """Corrupting ALL inputs & labels strictly after day t leaves day-t inputs, m_t, c_t, and mu bit-identical."""
    panel = generate_world_panel(WorldConfig(world_id="W2", panel_idx=0, days=300, warmup_days=250, train_days=25, stocks=32))
    panel_poison = copy.deepcopy(panel)
    t_eval = 270
    # Poison everything after t_eval with huge garbage values
    panel_poison["g2_daily"][t_eval + 1 :] = 999.0
    panel_poison["g3_session"][t_eval + 1 :] = -999.0
    panel_poison["g1_macro"][t_eval + 1 :] = 777.0
    panel_poison["g1_ind"][t_eval + 1 :] = -777.0
    panel_poison["g1_etf"][t_eval + 1 :] = 555.0
    panel_poison["y_hold_resid5"][t_eval:] = -123.0  # even poison day t's own future label!
    panel_poison["loss_mask"][t_eval:] = False

    torch.manual_seed(7)
    dev = torch.device("cpu")
    model = AdaptModel(make_adapt_config("S")).to(dev)
    model.eval()
    d_m = model.cfg.k_slots * model.cfg.d_slot
    m_past = torch.zeros((10, d_m), device=dev)

    b1 = _build_day_tensors(panel, t_eval, dev)
    b2 = _build_day_tensors(panel_poison, t_eval, dev)
    with torch.no_grad():
        o1 = model.forward_day(
            b1["x_g2"], b1["v_g2"], b1["x_g3"], b1["v_g3"], b1["sw_id"],
            b1["g1_macro"], b1["g1_ind"], b1["g1_ind_mask"], b1["g1_etf"], b1["g1_etf_mask"], m_past,
        )
        o2 = model.forward_day(
            b2["x_g2"], b2["v_g2"], b2["x_g3"], b2["v_g3"], b2["sw_id"],
            b2["g1_macro"], b2["g1_ind"], b2["g1_ind_mask"], b2["g1_etf"], b2["g1_etf_mask"], m_past,
        )
    assert torch.equal(o1["m_t"], o2["m_t"]), "m_t changed when future data/labels were poisoned!"
    assert torch.equal(o1["c_t"], o2["c_t"]), "c_t changed when future data/labels were poisoned!"
    assert torch.equal(o1["mu"], o2["mu"]), "mu changed when future data/labels were poisoned!"


def test_eligibility_and_label_perturbation_leaves_mt_ct_bit_identical() -> None:
    """Perturbing post-t suspension/limit/delist flags (`loss_mask`) and labels MUST leave `m_t` and `c_t` bit-identical (§1.3)."""
    panel = generate_world_panel(WorldConfig(world_id="W7", panel_idx=0, days=300, warmup_days=250, train_days=25, stocks=32))
    panel_pert = copy.deepcopy(panel)
    t_eval = 275
    rng = np.random.default_rng(999)
    # Randomly flip 50% of loss_mask and scramble labels on t_eval AND scramble post-t_eval context masks
    panel_pert["loss_mask"][t_eval] = rng.random(panel["N"]) > 0.5
    panel_pert["y_hold_resid5"][t_eval] = rng.normal(0.0, 5.0, size=panel["N"]).astype(np.float32)
    panel_pert["g2_context_mask"][t_eval + 1 : t_eval + 7] = ~panel_pert["g2_context_mask"][t_eval + 1 : t_eval + 7]

    torch.manual_seed(11)
    dev = torch.device("cpu")
    model = AdaptModel(make_adapt_config("S")).to(dev)
    model.eval()
    d_m = model.cfg.k_slots * model.cfg.d_slot
    m_past = torch.randn((15, d_m), device=dev)

    b1 = _build_day_tensors(panel, t_eval, dev)
    b2 = _build_day_tensors(panel_pert, t_eval, dev)
    with torch.no_grad():
        o1 = model.forward_day(
            b1["x_g2"], b1["v_g2"], b1["x_g3"], b1["v_g3"], b1["sw_id"],
            b1["g1_macro"], b1["g1_ind"], b1["g1_ind_mask"], b1["g1_etf"], b1["g1_etf_mask"], m_past,
        )
        o2 = model.forward_day(
            b2["x_g2"], b2["v_g2"], b2["x_g3"], b2["v_g3"], b2["sw_id"],
            b2["g1_macro"], b2["g1_ind"], b2["g1_ind_mask"], b2["g1_etf"], b2["g1_etf_mask"], m_past,
        )
    assert torch.equal(o1["m_t"], o2["m_t"]), "m_t leaked label/post-t eligibility flags!"
    assert torch.equal(o1["c_t"], o2["c_t"]), "c_t leaked label/post-t eligibility flags!"


def test_w7_leakage_canary_wiring() -> None:
    """Verify W7 canary: (a) clean context_t has zero alpha; (b) future censoring flag strongly predicts un-censored returns."""
    panel = generate_world_panel(WorldConfig(world_id="W7", panel_idx=0, days=360, warmup_days=250, train_days=50, stocks=64))
    t_sp = panel["t_split"]
    # 1. Clean world has zero planted alpha (oracle == 0)
    assert np.all(panel["oracle_score"] == 0.0)
    # 2. Verify censoring rate in W7 is non-trivial (~25% of tradable rows censored on future return)
    censor_flag = panel["audit"]["w7_censor_flag"][t_sp : panel["T"] - 6]
    ctx = panel["g2_context_mask"][t_sp : panel["T"] - 6]
    censor_rate = float(censor_flag[ctx].mean())
    assert 0.15 < censor_rate < 0.45, f"Unexpected W7 censoring rate: {censor_rate}"
    # 3. Verify that if a buggy pipeline leaks future censor_flag vs raw future return, it gets massive IC > 0.30!
    r_cc = panel["audit"]["r_cc_hist"]
    fwd5 = np.zeros_like(r_cc)
    for t in range(panel["T"] - 6):
        fwd5[t] = r_cc[t + 1 : t + 6].sum(axis=0)
    leak_ic = compute_daily_rank_ic_matrix(-censor_flag, fwd5[t_sp : panel["T"] - 6], ctx)
    assert float(np.nanmean(leak_ic)) > 0.35, f"W7 canary too weak: {np.nanmean(leak_ic)}"


def test_independent_panels() -> None:
    """5 panels per world MUST be independently generated (near-zero cross-panel return correlation)."""
    panels = [
        generate_world_panel(WorldConfig(world_id="W2", panel_idx=p, days=310, warmup_days=250, train_days=30, stocks=32))
        for p in range(5)
    ]
    for i in range(5):
        for j in range(i + 1, 5):
            r_i = panels[i]["g2_daily"][:, :, 0].ravel()
            r_j = panels[j]["g2_daily"][:, :, 0].ravel()
            corr = float(np.corrcoef(r_i, r_j)[0, 1])
            assert abs(corr) < 0.15, f"Panels {i} and {j} are not independent (corr={corr:.4f})!"


def test_w11_new_board_mask_bit_identical() -> None:
    """In W11, masking out the new ±30% board leaves unaffected main-board predictions bit-identical."""
    panel = generate_world_panel(WorldConfig(world_id="W11", panel_idx=0, days=360, warmup_days=250, train_days=50, stocks=32))
    t_after = panel["audit"]["t_board_enter"] + 5
    panel_no_bse = copy.deepcopy(panel)
    # Scramble new-board inputs completely
    n_base = panel["N_base"]
    panel_no_bse["g2_daily"][:, n_base:, :] = 99.0
    panel_no_bse["g3_session"][:, n_base:, :, :] = -99.0

    torch.manual_seed(21)
    dev = torch.device("cpu")
    model = AdaptModel(make_adapt_config("S")).to(dev)
    model.eval()
    d_m = model.cfg.k_slots * model.cfg.d_slot
    m_past = torch.zeros((5, d_m), device=dev)

    b1 = _build_day_tensors(panel, t_after, dev, exclude_bse=True)
    b2 = _build_day_tensors(panel_no_bse, t_after, dev, exclude_bse=True)
    with torch.no_grad():
        o1 = model.forward_day(
            b1["x_g2"], b1["v_g2"], b1["x_g3"], b1["v_g3"], b1["sw_id"],
            b1["g1_macro"], b1["g1_ind"], b1["g1_ind_mask"], b1["g1_etf"], b1["g1_etf_mask"], m_past,
        )
        o2 = model.forward_day(
            b2["x_g2"], b2["v_g2"], b2["x_g3"], b2["v_g3"], b2["sw_id"],
            b2["g1_macro"], b2["g1_ind"], b2["g1_ind_mask"], b2["g1_etf"], b2["g1_etf_mask"], m_past,
        )
    assert torch.equal(o1["mu"], o2["mu"]), "exclude_bse failed to isolate unaffected stocks!"


def test_variance_head_stop_grad_decoupling() -> None:
    """Variance NLL MUST produce strictly zero gradient on G2, G3, G1, and G4 ranking trunk (§2)."""
    panel = generate_world_panel(WorldConfig(world_id="W1", panel_idx=0, days=270, warmup_days=250, train_days=10, stocks=24))
    dev = torch.device("cpu")
    model = AdaptModel(make_adapt_config("S")).to(dev)
    model.train()
    b = _build_day_tensors(panel, 255, dev)
    m_past = torch.zeros((5, model.cfg.k_slots * model.cfg.d_slot), device=dev)
    out = model.forward_day(
        b["x_g2"], b["v_g2"], b["x_g3"], b["v_g3"], b["sw_id"],
        b["g1_macro"], b["g1_ind"], b["g1_ind_mask"], b["g1_etf"], b["g1_etf_mask"], m_past,
    )
    loss_v = decoupled_variance_nll(out["mu"], out["log_var"], b["y"], b["loss_mask"], model.g4.cal_a, model.g4.cal_b)
    loss_v.backward()
    # Ranking trunk & encoders MUST have zero gradients from variance NLL!
    for name, p in model.named_parameters():
        if any(k in name for k in ("g2.", "g3.", "g1_comp.", "g1_mem.", "g4.trunk.", "g4.rank_head.", "g4.film_net.")):
            assert p.grad is None or float(p.grad.abs().max().item()) == 0.0, f"Variance NLL leaked grad into {name}!"
    # Variance head itself MUST receive non-zero gradient
    vh_grads = [p.grad.abs().max().item() for n, p in model.named_parameters() if "var_head" in n and p.grad is not None]
    assert vh_grads and max(vh_grads) > 0.0
