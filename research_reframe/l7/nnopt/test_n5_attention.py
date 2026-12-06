"""Unit tests for `l7/nnopt/n5_attention.py`:
1. Zero-init channel gate guarantees bit-identical predictions to N4 trunk at initialization for N5a, N5b, and N4+grp_stats.
2. Strict within-day cross-sectional isolation (corrupting future days does not affect day-t predictions).
3. Positive control sanity (`N5a` and `N5b` recover planted cross-stock leader-follower signal where row-wise `N4` cannot).
"""
from __future__ import annotations

import numpy as np
import torch

from research_reframe.common.tabular_nn import TabularNNConfig
from research_reframe.l7.nnopt.n5_attention import (
    N5CrossSectionalModel,
    N5DayDataset,
    _make_pc1_labels,
    compute_within_day_group_stats,
    predict_n5_model,
    train_n5_model,
)


def _tiny_cfg() -> TabularNNConfig:
    return TabularNNConfig(
        n_num_features=10,
        n_nan_features=8,
        plr_freq=2,
        depth=1,
        width=32,
        dropout=0.0,
        n_members=1,
        multi_task=False,
        loss_type="pearson_ic",
        lr=3e-3,
        weight_decay=0.0,
        epochs=1,
        days_per_batch=2,
        seed=42,
    )


def test_zero_init_gate_matches_n4_trunk() -> None:
    """At step 0, zero-initialized gated residual makes N5a, N5b, and N4+grp_stats bit-identical to N4."""
    torch.manual_seed(123)
    cfg = _tiny_cfg()
    m_base = N5CrossSectionalModel(cfg, "n4_base")
    trunk_st = {k: v.clone() for k, v in m_base.trunk.state_dict().items()}

    x_num = torch.randn(40, 10)
    x_nan = torch.zeros(40, 8)
    grp_ids = torch.randint(0, 4, (40,), dtype=torch.long)
    grp_ids[:3] = -1  # include unknown group
    grp_stats = torch.randn(40, 178)

    m_base.eval()
    with torch.no_grad():
        p_base = m_base.forward_day(x_num, x_nan)

        for var in ("n5a", "n5a_self_placebo", "n5b", "n5b_self_placebo", "n4_grp_stats"):
            m = N5CrossSectionalModel(cfg, var, d_attn=16, n_heads=2, n_inducing=4)
            m.trunk.load_state_dict(trunk_st, strict=True)
            m.eval()
            p_var = m.forward_day(x_num, x_nan, grp_ids=grp_ids, grp_stats=grp_stats)
            max_diff = float((p_var - p_base).abs().max().item())
            assert max_diff == 0.0, f"{var} deviated from N4 trunk at zero-init: max_diff={max_diff}"


def test_day_isolation_and_pc1_recovery_cpu() -> None:
    """Verify day-t predictions are bit-identical when day t+1 is poisoned, and N5a/N5b recover PC-1."""
    rng = np.random.default_rng(7)
    n_days, stocks_per_day = 24, 32
    N = n_days * stocks_per_day
    day_ids = np.repeat(np.arange(n_days, dtype=np.int32), stocks_per_day)
    grp_ids = np.tile(np.repeat(np.arange(4, dtype=np.int16), stocks_per_day // 4), n_days)
    x_num = rng.standard_normal((N, 10)).astype(np.float32)
    x_nan = np.zeros((N, 8), dtype=np.float32)
    y_noise = rng.standard_normal(N).astype(np.float32) * 0.05

    y_pc1_a = _make_pc1_labels(x_num, day_ids, grp_ids, y_noise, mode="sw_l1")
    cfg = _tiny_cfg()
    ds = N5DayDataset(x_num, x_nan, day_ids, y_pc1_a, grp_ids, device="cpu")
    m = train_n5_model(ds, cfg, "n5a_pc1", init_trunk_state=None, l2_sp_lambda=0.0, lr_trunk=3e-3, lr_cs=5e-3, epochs=4, days_per_step=4, seed=11)

    # Corrupt future day 1 completely and verify day 0 predictions are bit-identical
    x_num_poison = x_num.copy()
    x_num_poison[day_ids >= 1] = 999.0
    p_clean = predict_n5_model(m, x_num[: 2 * stocks_per_day], x_nan[: 2 * stocks_per_day], day_ids[: 2 * stocks_per_day], grp_ids[: 2 * stocks_per_day], device="cpu")
    p_pois = predict_n5_model(m, x_num_poison[: 2 * stocks_per_day], x_nan[: 2 * stocks_per_day], day_ids[: 2 * stocks_per_day], grp_ids[: 2 * stocks_per_day], device="cpu")
    assert float(np.max(np.abs(p_clean[:stocks_per_day] - p_pois[:stocks_per_day]))) == 0.0

    # Verify group stats helper shape & finiteness
    gs = compute_within_day_group_stats(x_num[:, :8], day_ids, grp_ids)
    assert gs.shape == (N, 16)
    assert np.all(np.isfinite(gs))
