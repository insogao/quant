"""Unit tests for L7 NNOPT Track M (`l7/nnopt/track_m`):
- Parameter counts (`58k`, `250k`, `1M`) and ±10% matching across `MF-own`, `MF-lat`, `MF-owngroup`
- Exact functional equivalence between `TrackMMFNet('MF-owngroup', '58k')` and `l7/mf` `FactorizedMFNet`
- Cross-branch weight decay parameter-group partitioning (`10x`, `3x`, `1x`)
- `make_other_day_row_swap_perm` guarantees 0% same-day collisions and 100% tau preservation
- GPU-resident packed training & inference parity on CUDA/CPU.
"""
from __future__ import annotations

import numpy as np
import torch

from research_reframe.l7.mf.data_build import (
    D_DESC_DIM,
    F_CL_DIM,
    F_LAT_DIM,
    F_OWN_DIM,
    G_MKT_DIM,
    G_SW_PER_DIM,
)
from research_reframe.l7.mf.models import (
    IN_DIM_LAT,
    PCA_DIM,
    FactorizedMFNet,
    GPUGroupTable,
)
from research_reframe.l7.nnopt.track_m.models import (
    CAP_NAMES,
    WD_SPECS,
    GPUPackedFold,
    TrackMMFNet,
    make_other_day_row_swap_perm,
    predict_gpu_packed,
    train_one_epoch_gpu_packed,
)


def test_capacity_targets_and_param_matching() -> None:
    targets = {"58k": 58_500, "250k": 250_000, "1M": 1_000_000}
    for cap in CAP_NAMES:
        counts = {}
        for r in ("MF-own", "MF-lat", "MF-owngroup"):
            m = TrackMMFNet(r, cap)
            counts[r] = m.total_param_count()
        lo, hi = min(counts.values()), max(counts.values())
        rel_spread = (hi - lo) / float(np.mean(list(counts.values())))
        assert rel_spread <= 0.03, f"Param spread too wide for {cap}: {counts} ({rel_spread:.4f})"
        rel_target = abs(counts["MF-owngroup"] - targets[cap]) / float(targets[cap])
        assert rel_target <= 0.02, f"MF-owngroup {cap} off target: {counts['MF-owngroup']} vs {targets[cap]}"

    # Exact match to original l7/mf/models.py 58k rung parameter counts
    for r in ("MF-own", "MF-lat", "MF-owngroup"):
        assert TrackMMFNet(r, "58k").total_param_count() == FactorizedMFNet(r).total_param_count()


def test_exact_equivalence_to_original_mf_owngroup() -> None:
    torch.manual_seed(123)
    orig = FactorizedMFNet("MF-owngroup", dropout=0.0).eval()
    tm = TrackMMFNet("MF-owngroup", "58k", dropout=0.0).eval()

    # Copy weights from orig.net into tm.trunk_in, tm.cross_in, tm.trunk_tail
    with torch.no_grad():
        w0 = orig.net[0].weight
        b0 = orig.net[0].bias
        tm.trunk_in.weight.copy_(w0[:, :IN_DIM_LAT])
        tm.trunk_in.bias.copy_(b0)
        tm.cross_in.weight.copy_(w0[:, IN_DIM_LAT:])
        for i_orig, i_tm in ((1, 0), (4, 3), (5, 4), (8, 7)):
            tm.trunk_tail[i_tm].load_state_dict(orig.net[i_orig].state_dict())

    B = 64
    f_own = torch.randn(B, F_OWN_DIM)
    f_desc = torch.randn(B, D_DESC_DIM)
    f_lat = torch.randn(B, F_LAT_DIM)
    f_cl = torch.randn(B, F_CL_DIM)
    g_m = torch.randn(B, G_MKT_DIM)
    g_s = torch.randn(B, G_SW_PER_DIM)

    y_orig = orig(f_own, f_desc, f_lat, f_cl, g_m, g_s, None)
    y_tm = tm(f_own, f_desc, f_lat, f_cl, g_m, g_s)
    max_diff = float((y_orig - y_tm).abs().max().item())
    assert max_diff < 1e-5, f"Mismatch vs original MF-owngroup: {max_diff}"


def test_cross_branch_weight_decay_param_groups() -> None:
    base_wd = 1e-3
    for cap in CAP_NAMES:
        m = TrackMMFNet("MF-owngroup", cap)
        assert m.cross_branch_param_count() == 32 * m.hidden_width
        for _, mult in WD_SPECS:
            pgs = m.param_groups(base_wd=base_wd, cross_wd_mult=mult)
            assert len(pgs) == 2
            assert abs(pgs[0]["weight_decay"] - base_wd) < 1e-12
            assert abs(pgs[1]["weight_decay"] - base_wd * mult) < 1e-12
            ids_0 = {id(p) for p in pgs[0]["params"]}
            ids_1 = {id(p) for p in pgs[1]["params"]}
            assert ids_0.isdisjoint(ids_1)
            assert ids_0 | ids_1 == {id(p) for p in m.parameters()}
            assert sum(p.numel() for p in pgs[1]["params"]) == 32 * m.hidden_width

        # MF-own and MF-lat have zero cross-branch parameters (1 group only)
        for r in ("MF-own", "MF-lat"):
            mb = TrackMMFNet(r, cap)
            assert mb.cross_branch_param_count() == 0
            pgs_b = mb.param_groups(base_wd=base_wd, cross_wd_mult=10.0)
            assert len(pgs_b) == 1 and abs(pgs_b[0]["weight_decay"] - base_wd) < 1e-12


def test_other_day_row_swap_perm_zero_same_day_exact_tau() -> None:
    rng = np.random.default_rng(7)
    n_days = 20
    dtau_day_idx = np.repeat(np.arange(n_days, dtype=np.int32), 6)
    dtau_tau_idx = np.tile(np.arange(6, dtype=np.int32), n_days)
    row_dtau = rng.integers(0, n_days * 6, size=5000, dtype=np.int32)

    perm = make_other_day_row_swap_perm(row_dtau, dtau_day_idx, dtau_tau_idx, seed=99)
    assert len(perm) == len(row_dtau)
    assert np.all(dtau_tau_idx[row_dtau[perm]] == dtau_tau_idx[row_dtau])
    assert np.all(dtau_day_idx[row_dtau[perm]] != dtau_day_idx[row_dtau])
    # Bijection check: exact marginal distribution preserved
    assert np.array_equal(np.sort(perm), np.arange(len(row_dtau)))


def test_gpu_packed_train_and_predict_smoke() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(42)
    n_rows = 256
    n_dtau = 18
    n_sw = 31
    arrs = {
        "f_own": rng.standard_normal((n_rows, F_OWN_DIM)).astype(np.float16),
        "f_desc": rng.standard_normal((n_rows, D_DESC_DIM)).astype(np.float16),
        "f_lat": rng.standard_normal((n_rows, F_LAT_DIM)).astype(np.float16),
        "f_cl": rng.standard_normal((n_rows, F_CL_DIM)).astype(np.float16),
        "y_rg": rng.standard_normal(n_rows).astype(np.float32),
        "dtau_idx": rng.integers(0, n_dtau, size=n_rows, dtype=np.int32),
        "sw_idx": rng.integers(0, n_sw, size=n_rows, dtype=np.int32),
    }
    G_mkt = rng.standard_normal((n_dtau, G_MKT_DIM)).astype(np.float32)
    G_sw = rng.standard_normal((n_dtau, n_sw, G_SW_PER_DIM)).astype(np.float32)
    G_pca = np.zeros((n_dtau, PCA_DIM), dtype=np.float32)

    gpu_tbl = GPUGroupTable(G_mkt, G_sw, G_pca, device)
    packed = GPUPackedFold(arrs, device)
    idx_gpu = torch.arange(n_rows, device=device, dtype=torch.long)

    m = TrackMMFNet("MF-owngroup", "58k").to(device)
    opt = torch.optim.AdamW(m.param_groups(base_wd=1e-3, cross_wd_mult=3.0), lr=1e-3)
    ep = train_one_epoch_gpu_packed(m, opt, packed, idx_gpu, gpu_tbl, batch_size=64, use_bf16=(device.type == "cuda"))
    assert np.isfinite(ep["mean_loss"]) and ep["samples"] == n_rows

    preds = predict_gpu_packed(m, packed, idx_gpu, gpu_tbl, batch_size=128, use_bf16=(device.type == "cuda"))
    assert preds.shape == (n_rows,) and np.all(np.isfinite(preds))

    from research_reframe.l7.nnopt.track_m.models import predict_gpu_chunked_cpu

    idx_np = np.arange(n_rows, dtype=np.int64)
    preds_cpu = predict_gpu_chunked_cpu(m, arrs, idx_np, gpu_tbl, batch_size=128, use_bf16=(device.type == "cuda"))
    assert float(np.max(np.abs(preds - preds_cpu))) < 1e-5

    perm_np = rng.permutation(n_rows).astype(np.int64)
    perm_gpu = torch.from_numpy(perm_np).to(device)
    p_sw1 = predict_gpu_packed(m, packed, idx_gpu, gpu_tbl, batch_size=128, use_bf16=False, swap_f_cl_perm_gpu=perm_gpu)
    p_sw2 = predict_gpu_chunked_cpu(m, arrs, idx_np, gpu_tbl, batch_size=128, use_bf16=False, swap_f_cl_perm=perm_np)
    assert float(np.max(np.abs(p_sw1 - p_sw2))) < 1e-5

