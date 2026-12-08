"""EXITLABEL §3: parameterised head_weights / primary_idx / n_heads in `tabular_nn.py` must keep every
existing run bit-for-bit. Compares the working copy against the committed (git HEAD) version on CPU."""
from __future__ import annotations

import importlib.util
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from research_reframe.common import tabular_nn as new

REPO = Path(__file__).resolve().parents[3]


def _load_head_module() -> types.ModuleType:
    src = subprocess.run(["git", "-C", str(REPO), "show", "d6873ef:research_reframe/common/tabular_nn.py"],
                         capture_output=True, text=True, encoding="utf-8", check=True).stdout
    assert "resolved_head_weights" not in src, "pinned commit already contains the change"
    mod = types.ModuleType("tabular_nn_head")
    mod.__dict__["__name__"] = "tabular_nn_head"
    mod.__package__ = "research_reframe.common"
    sys.modules["tabular_nn_head"] = mod
    exec(compile(src, "tabular_nn_head", "exec"), mod.__dict__)
    return mod


def _data(n_heads: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    n_days, per = 10, 50
    N = n_days * per
    xn = rng.standard_normal((N, 95)).astype(np.float16)
    xna = (rng.random((N, 89)) < 0.1).astype(np.float16)
    did = np.repeat(np.arange(n_days), per).astype(np.int32)
    y = rng.standard_normal((N, n_heads)).astype(np.float32)
    return xn, xna, did, y


@pytest.mark.parametrize("multi_task", [False, True])
def test_default_config_bit_identical_to_head(multi_task):
    old = _load_head_module()
    H = 3 if multi_task else 1
    xn, xna, did, y = _data(H)
    kw = dict(n_num_features=95, n_nan_features=89, depth=2, width=64, dropout=0.25, n_members=8, multi_task=multi_task,
              loss_type="pearson_ic", lr=1e-3, weight_decay=0.005, epochs=2, days_per_batch=1, swa_last_frac=0.5, seed=7)
    outs = []
    for mod in (old, new):
        ds = mod.GPUDayPackedDataset(xn, xna, did, y, row_weights=np.ones(len(y), np.float32), device="cpu")
        m, _ = mod.train_tabular_nn(ds, mod.TabularNNConfig(**kw))
        outs.append((m.state_dict(), mod.predict_tabular_nn(m, xn, xna, device="cpu")))
    (sd0, p0), (sd1, p1) = outs
    assert list(sd0) == list(sd1)
    for k in sd0:
        assert torch.equal(sd0[k], sd1[k]), k
    assert np.array_equal(p0, p1)


def test_explicit_heads_a2_config():
    xn, xna, did, y = _data(3, seed=1)
    cfg = new.TabularNNConfig(n_num_features=95, n_nan_features=89, depth=2, width=64, n_members=8, multi_task=True,
                              epochs=1, days_per_batch=2, n_heads=3, head_weights=(1.0, 0.5, 0.5), primary_idx=0, seed=3)
    assert cfg.resolved_head_weights() == (1.0, 0.5, 0.5) and cfg.resolved_primary_idx() == 0
    ds = new.GPUDayPackedDataset(xn, xna, did, y, row_weights=np.ones(len(y), np.float32), device="cpu")
    m, _ = new.train_tabular_nn(ds, cfg)
    allh = new.predict_tabular_nn_heads(m, xn, xna, device="cpu")
    prim = new.predict_tabular_nn(m, xn, xna, device="cpu")
    assert allh.shape == (len(xn), 3)
    assert np.allclose(allh[:, 0], prim, atol=1e-6)
    # head weights actually change the loss
    pr = m(torch.from_numpy(xn.astype(np.float32)), torch.from_numpy(xna.astype(np.float32)))
    sl = [(i * 50, (i + 1) * 50) for i in range(10)]
    yt, yv, dw = torch.from_numpy(y), torch.ones(y.shape, dtype=torch.bool), torch.ones(10)
    l_a = new.compute_day_cross_sectional_loss(pr, yt, yv, sl, dw, multi_task=True, head_weights=(1.0, 0.5, 0.5))
    l_b = new.compute_day_cross_sectional_loss(pr, yt, yv, sl, dw, multi_task=True)
    assert not torch.allclose(l_a, l_b)
