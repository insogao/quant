"""Unit tests for E066 L7 HOP Phase 0 (`l7/hop/phase0.py`).

Covers all required spec gates:
1. Seed guard refuses gate/test seed blocks (20281208, 20291210).
2. Append-invariance of H2a/H2b inputs and causal B_hat (perturbing >t leaves <=t bit-identical).
3. Strict 6-day purge of H2b lagged rolling factor-IC B_hat (perturbing y at t-5..t leaves B_hat[<=t] bit-identical).
4. Strict purge of P0-5 LUPI ex-post smoothed regime across t_split (B_end_idx >= t_split excluded;
   perturbing regime[>=t_split] leaves all training LUPI targets bit-identical).
5. No audit fields in any model input view / cache / LGBM feature matrix.
6. H2b G1_0 replacement has zero correlation with true regime (removes the one-hop shortcut).
"""
from __future__ import annotations

import numpy as np
import pytest

from research_reframe.l7.adapt.gate_v2 import GATE_V2_BASE_SEED, SPENT_GATE_BASE_SEED_V02, TUNING_BASE_SEED
from research_reframe.l7.hop.phase0 import (
    AUDIT_FORBIDDEN_KEYS,
    LUPI_HALF_WIN,
    PURGE_DAYS,
    V031_A_HASH,
    compute_aux_b_targets,
    compute_bhat_h2a,
    compute_bhat_h2b,
    make_w3_panel,
    strip_audit_view,
)


def test_config_hash_matches_frozen_v031_a() -> None:
    assert V031_A_HASH == "7d439c65c6276c59"


@pytest.mark.parametrize("bad_seed", [SPENT_GATE_BASE_SEED_V02, GATE_V2_BASE_SEED, 20291210])
def test_seed_guard_refuses_gate_blocks(bad_seed: int) -> None:
    with pytest.raises(ValueError, match="Forbidden base_seed"):
        make_w3_panel(0, variant="H2a", base_seed=bad_seed)


def test_no_audit_fields_in_stripped_input_view() -> None:
    pan = make_w3_panel(0, variant="H2b", base_seed=TUNING_BASE_SEED)
    no_aud = strip_audit_view(pan)
    assert not (AUDIT_FORBIDDEN_KEYS & set(no_aud.keys()))
    # B_hat helpers must refuse a panel that still contains audit
    with pytest.raises(AssertionError):
        compute_bhat_h2a(pan)
    with pytest.raises(AssertionError):
        compute_bhat_h2b(pan)


def test_h2b_removes_g1_0_regime_shortcut() -> None:
    pan_a = make_w3_panel(0, variant="H2a", base_seed=TUNING_BASE_SEED)
    pan_b = make_w3_panel(0, variant="H2b", base_seed=TUNING_BASE_SEED)
    reg = pan_a["audit"]["regime"]
    corr_a = abs(float(np.corrcoef(pan_a["g1_etf"][:, 0, 0], reg)[0, 1]))
    corr_b = abs(float(np.corrcoef(pan_b["g1_etf"][:, 0, 0], reg)[0, 1]))
    assert corr_a > 0.35, f"Expected H2a G1_0 correlated with regime, got {corr_a}"
    assert corr_b < 0.15, f"Expected H2b G1_0 pure noise, got {corr_b}"


def test_append_invariance_inputs_and_bhat() -> None:
    pan_a = make_w3_panel(0, variant="H2a", base_seed=TUNING_BASE_SEED)
    pan_b = make_w3_panel(0, variant="H2b", base_seed=TUNING_BASE_SEED)
    t_cut = 400

    # H2a B_hat append-invariance: poison g1_etf at > t_cut
    na_clean = strip_audit_view(pan_a)
    b_a_clean = compute_bhat_h2a(na_clean)
    na_pois = dict(na_clean)
    g1e_p = na_clean["g1_etf"].copy()
    g1e_p[t_cut + 1 :, :, :] = 999.0
    na_pois["g1_etf"] = g1e_p
    b_a_pois = compute_bhat_h2a(na_pois)
    assert np.array_equal(b_a_clean[: t_cut + 1], b_a_pois[: t_cut + 1])

    # H2b B_hat append-invariance + 6-day label purge:
    # Poison g2_daily at > t_cut AND poison y_hold_resid5 at >= t_cut - PURGE_DAYS + 1 (i.e. t_cut-5 .. T-1)
    nb_clean = strip_audit_view(pan_b)
    b_b_clean = compute_bhat_h2b(nb_clean)
    nb_pois = dict(nb_clean)
    g2_p = nb_clean["g2_daily"].copy()
    g2_p[t_cut + 1 :, :, :] = -999.0
    y_p = nb_clean["y_hold_resid5"].copy()
    y_p[t_cut - PURGE_DAYS + 1 :, :] = 123.45
    nb_pois["g2_daily"] = g2_p
    nb_pois["y_hold_resid5"] = y_p
    b_b_pois = compute_bhat_h2b(nb_pois)
    assert np.array_equal(b_b_clean[: t_cut + 1], b_b_pois[: t_cut + 1])


def test_lupi_targets_strictly_purged_across_t_split() -> None:
    pan = make_w3_panel(0, variant="H2a", base_seed=TUNING_BASE_SEED)
    t_sp = pan["t_split"]
    tgt_clean, val_clean = compute_aux_b_targets(pan, variant="H2a", mode="lupi", lupi_half_win=LUPI_HALF_WIN)

    # Every valid training day must satisfy t + LUPI_HALF_WIN < t_split
    valid_days = np.flatnonzero(val_clean)
    assert len(valid_days) > 50
    assert int(valid_days.max()) + LUPI_HALF_WIN < t_sp

    # Poison regime at >= t_split: all valid training LUPI targets must stay bit-identical
    pan_pois = dict(pan)
    aud_p = dict(pan["audit"])
    reg_p = pan["audit"]["regime"].copy()
    reg_p[t_sp:] = -reg_p[t_sp:] * 99.0
    aud_p["regime"] = reg_p
    pan_pois["audit"] = aud_p
    tgt_pois, val_pois = compute_aux_b_targets(pan_pois, variant="H2a", mode="lupi", lupi_half_win=LUPI_HALF_WIN)
    assert np.array_equal(val_clean, val_pois)
    assert np.array_equal(tgt_clean[val_clean], tgt_pois[val_pois])
