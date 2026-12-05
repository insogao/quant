"""Unit tests for the L5-P0 capability probe pipeline."""
from __future__ import annotations

import math

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

from research_reframe.l5.probe.data import standardize_targets_robust
from research_reframe.l5.probe.families import BASE_74, FAMILY_ORDER, classify_feature, load_l3_importance
from research_reframe.l5.probe.models import (
    BatchedIndependentMLP,
    _solve_ridge_single,
    evaluate_predictions,
    fit_eval_mlp_all,
    fit_eval_ridge_all,
    make_time_block_splits,
)


def test_family_classification_covers_all_74():
    assert len(BASE_74) == 74
    counts = {fam: 0 for fam in FAMILY_ORDER}
    for feat in BASE_74:
        fam = classify_feature(feat)
        assert fam in counts
        counts[fam] += 1
    assert sum(counts.values()) == 74
    assert counts["截面排名类"] == 0
    assert counts["流动性/规模类"] == 18
    assert counts["极值类（max/min/高低点）"] == 2
    assert counts["比值类"] == 5
    assert counts["长窗口位置/动量（≥20 日）"] == 14
    assert counts["短窗口/日内类"] == 35


def test_l3_importance_loads_74_features():
    imp = load_l3_importance()
    assert len(imp) == 74
    assert abs(sum(r["gain_share"] for r in imp) - 1.0) < 1e-9
    ranks = sorted(r["gain_rank"] for r in imp)
    assert ranks == list(range(1, 75))


def test_robust_standardization_clip_and_nan():
    rng = np.random.default_rng(42)
    y_tr = rng.normal(10.0, 2.0, size=(5000, 2)).astype(np.float32)
    y_va = rng.normal(10.0, 2.0, size=(1000, 2)).astype(np.float32)
    y_tr[0, 0] = np.nan
    y_tr[1, 1] = 1e6  # extreme outlier should be clipped to +5, not distort MAD
    y_va[0, 0] = np.nan
    y_va[1, 0] = -1e6

    z_tr, z_va, stats = standardize_targets_robust(y_tr, y_va, clip_bound=5.0)
    assert np.isnan(z_tr[0, 0])
    assert np.isnan(z_va[0, 0])
    assert z_tr[1, 1] == 5.0
    assert z_va[1, 0] == -5.0
    assert np.nanmax(np.abs(z_tr)) <= 5.0 + 1e-6
    assert np.nanmax(np.abs(z_va)) <= 5.0 + 1e-6
    assert abs(stats[0]["train_median"] - 10.0) < 0.2
    assert abs(stats[0]["train_scale"] - 2.0) < 0.2


def test_time_block_cv_respects_embargo():
    days = np.repeat(np.arange(100, dtype=np.int32) * 2, 10)  # 100 even days
    splits = make_time_block_splits(days, n_blocks=5, embargo=6)
    assert len(splits) == 5
    covered = np.zeros(len(days), dtype=bool)
    for tr_idx, va_idx in splits:
        covered[va_idx] = True
        va_lo, va_hi = int(days[va_idx].min()), int(days[va_idx].max())
        tr_days = days[tr_idx]
        # Zero training days within [va_lo - 6, va_hi + 6]
        assert not np.any((tr_days >= va_lo - 6) & (tr_days <= va_hi + 6))
    assert covered.all()


def test_ridge_matches_sklearn():
    rng = np.random.default_rng(123)
    x = rng.normal(size=(400, 16)).astype(np.float32)
    w_true = rng.normal(size=(16,))
    y = (x @ w_true + 0.3 * rng.normal(size=400) + 1.5).astype(np.float32)

    alphas = (0.1, 10.0, 1000.0)
    ws, bs = _solve_ridge_single(x, y, alphas)

    scaler = StandardScaler().fit(x.astype(np.float64))
    xs = scaler.transform(x.astype(np.float64))
    for i, a in enumerate(alphas):
        sk = Ridge(alpha=a).fit(xs, y.astype(np.float64))
        pred_ours = x.astype(np.float64) @ ws[i] + bs[i]
        pred_sk = sk.predict(xs)
        assert np.max(np.abs(pred_ours - pred_sk)) < 1e-6


def test_batched_mlp_decoupled_and_matches_sequential():
    # Verify exact numerical equivalence with independent nn.Sequential + AdamW even with distinct NaN masks
    rng = np.random.default_rng(7)
    n, d, k = 128, 12, 3
    x = torch.from_numpy(rng.normal(size=(n, d)).astype(np.float32))
    y_np = rng.normal(size=(n, k)).astype(np.float32)
    mask_np = np.ones((n, k), dtype=bool)
    mask_np[:20, 0] = False
    mask_np[30:60, 1] = False
    y_t = torch.from_numpy(np.where(mask_np, y_np, 0.0).astype(np.float32))
    m_t = torch.from_numpy(mask_np.astype(np.float32))

    batched = BatchedIndependentMLP(k=k, in_dim=d, hidden=16, seed=99)
    opt_b = torch.optim.AdamW(batched.parameters(), lr=1e-3, weight_decay=1e-2)

    # Copy exact initial weights into K separate nn.Sequential models
    seqs = []
    opts = []
    for j in range(k):
        l1 = torch.nn.Linear(d, 16)
        l2 = torch.nn.Linear(16, 16)
        l3 = torch.nn.Linear(16, 1)
        with torch.no_grad():
            l1.weight.copy_(batched.w1[j].T)
            l1.bias.copy_(batched.b1[j, 0])
            l2.weight.copy_(batched.w2[j].T)
            l2.bias.copy_(batched.b2[j, 0])
            l3.weight.copy_(batched.w3[j].T)
            l3.bias.copy_(batched.b3[j, 0])
        seq = torch.nn.Sequential(l1, torch.nn.GELU(), l2, torch.nn.GELU(), l3)
        seqs.append(seq)
        opts.append(torch.optim.AdamW(seq.parameters(), lr=1e-3, weight_decay=1e-2))

    for _step in range(5):
        pb = batched(x)
        lb = (((pb - y_t).square() * m_t).sum(dim=0) / m_t.sum(dim=0).clamp_min(1.0)).sum()
        opt_b.zero_grad()
        lb.backward()
        opt_b.step()

        for j in range(k):
            ps = seqs[j](x).squeeze(-1)
            mj = m_t[:, j]
            ls = ((ps - y_t[:, j]).square() * mj).sum() / mj.sum().clamp_min(1.0)
            opts[j].zero_grad()
            ls.backward()
            opts[j].step()

    with torch.no_grad():
        pb_final = batched(x).numpy()
        ps_final = np.column_stack([seqs[j](x).squeeze(-1).numpy() for j in range(k)])
    assert np.max(np.abs(pb_final - ps_final)) < 1e-5


def test_metrics_match_sklearn_and_scipy():
    rng = np.random.default_rng(99)
    days = np.repeat(np.arange(10, dtype=np.int32), 50)
    y_true = rng.normal(size=500).astype(np.float32)
    y_pred = (0.8 * y_true + 0.2 * rng.normal(size=500)).astype(np.float32)
    y_true[5] = np.nan

    res = evaluate_predictions(y_true, y_pred, days)
    fin = np.isfinite(y_true)
    expected_r2 = r2_score(y_true[fin], y_pred[fin])
    expected_sps = [
        spearmanr(y_pred[fin & (days == d)], y_true[fin & (days == d)]).statistic
        for d in range(10)
    ]
    assert abs(res["r2"] - expected_r2) < 1e-6
    assert abs(res["spearman_mean"] - float(np.mean(expected_sps))) < 1e-6
    assert res["spearman_days"] == 10


def test_end_to_end_synthetic_ridge_and_mlp():
    rng = np.random.default_rng(2026)
    n_tr, n_va, d = 1500, 600, 16
    h_tr = rng.normal(size=(n_tr, d)).astype(np.float32)
    h_va = rng.normal(size=(n_va, d)).astype(np.float32)
    # Feature 0: linear; Feature 1: nonlinear (quadratic + product)
    y_tr = np.column_stack([
        h_tr[:, 0] * 1.5 - h_tr[:, 1] * 0.7,
        h_tr[:, 0] ** 2 - h_tr[:, 1] * h_tr[:, 2],
    ]).astype(np.float32)
    y_va = np.column_stack([
        h_va[:, 0] * 1.5 - h_va[:, 1] * 0.7,
        h_va[:, 0] ** 2 - h_va[:, 1] * h_va[:, 2],
    ]).astype(np.float32)
    day_tr = np.repeat(np.arange(50, dtype=np.int32) * 2, 30)
    day_va = np.repeat(np.arange(20, dtype=np.int32), 30)

    r_res = fit_eval_ridge_all(h_tr, h_va, y_tr, y_va, day_tr, day_va, ["lin", "nonlin"])
    m_res, _ = fit_eval_mlp_all(
        h_tr, h_va, y_tr, y_va, day_va, ["lin", "nonlin"], epochs=20, batch_size=128, device="cpu"
    )
    assert r_res[0]["val_r2"] > 0.99
    assert r_res[1]["val_r2"] < 0.1  # Ridge cannot fit pure quadratic/product
    assert m_res[0]["val_r2"] > 0.95
    assert m_res[1]["val_r2"] > 0.70  # 2-layer MLP fits nonlinear feature
