"""Unit tests for `research_reframe.common.tabular_nn` (TabM ResMLP, losses, NaN masking, L2-SP, poisoned-future)."""
from __future__ import annotations

import datetime as dt

import numpy as np
import torch

from research_reframe.common.tabular_nn import (
    GPUDayPackedDataset,
    TabularNNConfig,
    TabularResMLP,
    compute_day_cross_sectional_loss,
    predict_tabular_nn,
    prepare_nn_inputs,
    train_tabular_nn,
)
from research_reframe.common.walkforward import compute_label_end_dates, verify_poisoned_future_invariance


def test_tabm_shapes_and_nan_label_masking() -> None:
    rng = np.random.default_rng(11)
    N = 120
    x_feat = rng.normal(0.0, 1.0, size=(N, 12)).astype(np.float32)
    x_feat[0:10, 0] = np.nan
    x_mkt = rng.normal(0.0, 1.0, size=(N, 6)).astype(np.float32)
    xn, xna, mu, sd = prepare_nn_inputs(x_feat, x_mkt, fit_stats=True)
    assert xn.shape == (N, 18) and xna.shape == (N, 12)
    assert np.all(np.isfinite(xn))
    assert np.all(xna[0:10, 0] == 1.0) and np.all(xna[10:, 0] == 0.0)

    day_ids = np.repeat(np.arange(3, dtype=np.int32), 40)
    y = rng.normal(0.0, 1.0, size=(N, 3)).astype(np.float32)
    y[5, 1] = np.nan

    cfg = TabularNNConfig(
        n_num_features=18, n_nan_features=12, plr_freq=4, depth=2, width=32,
        n_members=4, multi_task=True, loss_type="pearson_ic", epochs=2, days_per_batch=2, seed=7,
    )
    model = TabularResMLP(cfg)
    out = model(torch.from_numpy(xn), torch.from_numpy(xna))
    assert out.shape == (N, 4, 3)

    # Corrupting a masked-invalid label value must not change loss
    y1 = torch.from_numpy(np.nan_to_num(y, nan=0.0))
    y2 = y1.clone()
    y2[5, 1] = 1e9
    yv = torch.from_numpy(np.isfinite(y))
    slices = [(0, 40), (40, 80), (80, 120)]
    dw = torch.ones(3)
    for ltype in ("pearson_ic", "listnet"):
        l1 = compute_day_cross_sectional_loss(out, y1, yv, slices, dw, loss_type=ltype, multi_task=True)
        l2 = compute_day_cross_sectional_loss(out, y2, yv, slices, dw, loss_type=ltype, multi_task=True)
        assert abs(float(l1.item() - l2.item())) < 1e-6


def test_train_predict_l2sp_and_poisoned_future_cpu() -> None:
    rng = np.random.default_rng(19)
    n_days, n_syms = 45, 25
    cal = np.array([dt.date(2020, 4, 10) + dt.timedelta(days=i) for i in range(n_days)], dtype="datetime64[D]")
    row_dates = np.repeat(cal, n_syms)
    day_ids = np.repeat(np.arange(n_days, dtype=np.int32), n_syms)
    N = len(row_dates)
    X = rng.normal(0.0, 1.0, size=(N, 10)).astype(np.float32)
    y = (0.6 * X[:, 0] - 0.4 * X[:, 1] + rng.normal(0.0, 0.2, size=N)).astype(np.float32)
    elig = np.ones(N, dtype=bool)
    led = compute_label_end_dates(row_dates, cal, horizon_trading_days=6)
    mkt = np.zeros((N, 6), dtype=np.float32)

    t_k = cal[35].item()
    t_next = cal[40].item()

    def _fit_pred_nn(tr_idx, tr_w, pr_idx, X_mat, y_vec):
        xn_tr, xna_tr, mu, sd = prepare_nn_inputs(X_mat[tr_idx], mkt[tr_idx], fit_stats=True)
        xn_pr, xna_pr, _, _ = prepare_nn_inputs(X_mat[pr_idx], mkt[pr_idx], num_mean=mu, num_std=sd)
        ds = GPUDayPackedDataset(xn_tr, xna_tr, day_ids[tr_idx], y_vec[tr_idx], row_weights=tr_w, device="cpu")
        cfg = TabularNNConfig(
            n_num_features=16, n_nan_features=10, plr_freq=4, depth=2, width=32,
            n_members=2, multi_task=False, loss_type="pearson_ic", epochs=4, days_per_batch=4, seed=13,
        )
        m, _ = train_tabular_nn(ds, cfg)
        return predict_tabular_nn(m, xn_pr, xna_pr, device="cpu")

    res = verify_poisoned_future_invariance(
        row_dates, led, elig, X, y, t_k, t_next, "expanding", _fit_pred_nn, fc_start=cal[0].item(), atol=1e-6
    )
    assert res["max_abs_diff"] <= 1e-6 and res["n_poisoned_y"] > 0
