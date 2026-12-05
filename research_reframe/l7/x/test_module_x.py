"""Pytest suite for L7 Module X: causality, date boundaries, zero cross-day leakage, and parity."""
from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl
import pytest
import torch

from research_reframe.l7.x.config import (
    EMBARGO_DAYS,
    ES_PURGE_DAYS,
    MAX_ALLOWED_DATE,
    MODELS,
    N_FEATURES,
    PARAM_PARITY_TOL,
    SEALED_CUTOFF,
    TEST_START_DATE,
)
from research_reframe.l7.x.data import (
    DayCrossSectionDataset,
    FEATURE_NAMES,
    assert_date_boundary,
    build_temporal_crossfit_day_blocks,
    compute_internal_es_split,
    rank_gaussian_day,
)
from research_reframe.l7.x.eval_stack import compute_causal_market_down_days
from research_reframe.l7.x.models import DeepSetsContext, build_model, count_parameters
from research_reframe.l7.x.train_engine import per_day_rank_mse_loss


def _make_synthetic_batch(
    bsz: int = 3,
    n_max: int = 40,
    n_sw: int = 12,
    seed: int = 123,
) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    x_std = torch.randn(bsz, n_max, N_FEATURES, generator=g)
    x_miss = (torch.rand(bsz, n_max, N_FEATURES, generator=g) < 0.1).float()
    mkt_stats = torch.randn(bsz, 2 * N_FEATURES, generator=g)
    sw_id = torch.randint(0, n_sw, (bsz, n_max), generator=g)
    size_id = torch.randint(1, 4, (bsz, n_max), generator=g)

    valid_mask = torch.zeros(bsz, n_max, dtype=torch.bool)
    for b in range(bsz):
        n_b = n_max - (b * 5 + 3)
        valid_mask[b, :n_b] = True
    return dict(
        x_std=x_std,
        x_miss=x_miss,
        mkt_stats=mkt_stats,
        sw_id=sw_id,
        size_id=size_id,
        valid_mask=valid_mask,
    )


@pytest.mark.parametrize("model_name", MODELS)
def test_no_cross_day_leakage_forward_and_backward(model_name: str) -> None:
    """Perturbing day 1 must have ZERO effect on day 0 and day 2 predictions and gradients."""
    torch.manual_seed(42)
    model = build_model(model_name, n_sw_embeddings=12, dropout=0.0).eval()
    batch = _make_synthetic_batch(bsz=3, n_max=48, n_sw=12, seed=7)

    with torch.no_grad():
        out_base = model(
            batch["x_std"],
            batch["x_miss"],
            batch["mkt_stats"],
            batch["sw_id"],
            batch["size_id"],
            batch["valid_mask"],
        )

    # Heavily perturb every input tensor for day 1 only
    x_std_p = batch["x_std"].clone()
    x_miss_p = batch["x_miss"].clone()
    mkt_p = batch["mkt_stats"].clone()
    sw_p = batch["sw_id"].clone()
    sz_p = batch["size_id"].clone()
    vm_p = batch["valid_mask"].clone()

    x_std_p[1] = x_std_p[1] * -7.0 + 3.5
    x_miss_p[1] = 1.0 - x_miss_p[1]
    mkt_p[1] = mkt_p[1] * 5.0 - 2.0
    sw_p[1] = (sw_p[1] + 3) % 12
    sz_p[1] = (sz_p[1] % 3) + 1
    vm_p[1, 10:] = False

    with torch.no_grad():
        out_pert = model(x_std_p, x_miss_p, mkt_p, sw_p, sz_p, vm_p)

    # Day 0 and day 2 must be bit-for-bit / numerically identical
    diff_d0 = (out_base[0] - out_pert[0]).abs().max().item()
    diff_d2 = (out_base[2] - out_pert[2]).abs().max().item()
    assert diff_d0 < 1e-6, f"{model_name} cross-day leakage on day 0: max_diff={diff_d0}"
    assert diff_d2 < 1e-6, f"{model_name} cross-day leakage on day 2: max_diff={diff_d2}"
    # Day 1 itself must have changed (non-trivial forward)
    assert (out_base[1, :10] - out_pert[1, :10]).abs().max().item() > 1e-4

    # Backward gradient isolation: loss ONLY on day 0 -> zero grad on day 1 & day 2 inputs
    x_req = batch["x_std"].clone().requires_grad_(True)
    preds = model(
        x_req,
        batch["x_miss"],
        batch["mkt_stats"],
        batch["sw_id"],
        batch["size_id"],
        batch["valid_mask"],
    )
    loss_mask = torch.zeros_like(batch["valid_mask"])
    loss_mask[0] = batch["valid_mask"][0]
    y_rank = torch.randn_like(preds)
    loss = per_day_rank_mse_loss(preds, y_rank, loss_mask)
    loss.backward()
    assert x_req.grad is not None
    assert x_req.grad[1].abs().max().item() == 0.0, f"{model_name} backward cross-day grad leak into day 1!"
    assert x_req.grad[2].abs().max().item() == 0.0, f"{model_name} backward cross-day grad leak into day 2!"
    assert x_req.grad[0, batch["valid_mask"][0]].abs().max().item() > 0.0


@pytest.mark.parametrize("model_name", MODELS)
def test_padding_invariance(model_name: str) -> None:
    """Changing values in padded slots or appending extra padding must not affect valid stocks."""
    torch.manual_seed(99)
    model = build_model(model_name, n_sw_embeddings=12, dropout=0.0).eval()
    b = _make_synthetic_batch(bsz=2, n_max=36, n_sw=12, seed=11)

    with torch.no_grad():
        out_base = model(b["x_std"], b["x_miss"], b["mkt_stats"], b["sw_id"], b["size_id"], b["valid_mask"])

    # Fill padded positions with extreme garbage AND append 12 extra padded slots
    extra = 12
    bsz, n_max = b["valid_mask"].shape
    x_std2 = torch.cat([b["x_std"], torch.full((bsz, extra, N_FEATURES), 999.0)], dim=1)
    x_miss2 = torch.cat([b["x_miss"], torch.ones((bsz, extra, N_FEATURES))], dim=1)
    sw2 = torch.cat([b["sw_id"], torch.full((bsz, extra), 5, dtype=torch.long)], dim=1)
    sz2 = torch.cat([b["size_id"], torch.full((bsz, extra), 2, dtype=torch.long)], dim=1)
    vm2 = torch.cat([b["valid_mask"], torch.zeros((bsz, extra), dtype=torch.bool)], dim=1)

    pad_orig = ~b["valid_mask"]
    x_std2[:, :n_max][pad_orig] = -777.0
    sw2[:, :n_max][pad_orig] = 3
    sz2[:, :n_max][pad_orig] = 1

    with torch.no_grad():
        out_pad = model(x_std2, x_miss2, b["mkt_stats"], sw2, sz2, vm2)

    for day_i in range(bsz):
        vm_i = b["valid_mask"][day_i]
        diff = (out_base[day_i, vm_i] - out_pad[day_i, :n_max][vm_i]).abs().max().item()
        assert diff < 1e-5, f"{model_name} failed padding invariance on day {day_i}: max_diff={diff}"
        assert out_pad[day_i, ~vm2[day_i]].abs().max().item() == 0.0


@pytest.mark.parametrize("model_name", MODELS)
def test_within_day_permutation_equivariance(model_name: str) -> None:
    """Permuting stock order within a day must permute outputs identically."""
    torch.manual_seed(17)
    model = build_model(model_name, n_sw_embeddings=12, dropout=0.0).eval()
    b = _make_synthetic_batch(bsz=2, n_max=30, n_sw=12, seed=23)
    b["valid_mask"][:] = True  # All valid for clean permutation check

    perm = torch.randperm(30)
    with torch.no_grad():
        out_orig = model(b["x_std"], b["x_miss"], b["mkt_stats"], b["sw_id"], b["size_id"], b["valid_mask"])
        out_perm = model(
            b["x_std"][:, perm],
            b["x_miss"][:, perm],
            b["mkt_stats"],
            b["sw_id"][:, perm],
            b["size_id"][:, perm],
            b["valid_mask"][:, perm],
        )
    diff = (out_orig[:, perm] - out_perm).abs().max().item()
    assert diff < 1e-5, f"{model_name} failed permutation equivariance: max_diff={diff}"


def test_null_sw_industry_isolation() -> None:
    """Stocks with sw_id == 0 (NULL industry) must receive 0 industry context and never pool together."""
    ds_ctx = DeepSetsContext(max_size_groups=4, n_sw_embeddings=10)
    h = torch.randn(1, 10, 16)
    valid = torch.ones(1, 10, dtype=torch.bool)
    size_id = torch.tensor([[1, 1, 1, 2, 2, 2, 3, 3, 3, 1]], dtype=torch.long)
    # Stocks 0, 1, 2 have sw_id == 0 (NULL); stocks 3..5 have sw_id == 1; stock 6 alone has sw_id == 2
    sw_id = torch.tensor([[0, 0, 0, 1, 1, 1, 2, 3, 3, 3]], dtype=torch.long)

    ctx = ds_ctx(h, valid, size_id, sw_id)  # [1, 10, 7*16]
    sw_mean = ctx[:, :, 5 * 16 : 6 * 16]
    sw_std = ctx[:, :, 6 * 16 : 7 * 16]

    # NULL stocks (0, 1, 2) and singleton industry stock (6) must have exact 0 industry pool
    assert sw_mean[0, [0, 1, 2, 6]].abs().max().item() == 0.0
    assert sw_std[0, [0, 1, 2, 6]].abs().max().item() == 0.0
    # Valid multi-member industries (1 and 3) must be non-zero
    assert sw_mean[0, 3:6].abs().max().item() > 0.0
    assert sw_std[0, 3:6].abs().max().item() > 0.0


def test_parameter_budget_parity_and_shared_trunk() -> None:
    """All 4 models share identical trunk parameter count and total params within +-10%."""
    counts = {}
    trunk_counts = {}
    for m_name in MODELS:
        m = build_model(m_name, n_sw_embeddings=33)
        counts[m_name] = count_parameters(m)
        trunk_counts[m_name] = count_parameters(m.trunk)

    assert len(set(trunk_counts.values())) == 1, f"Trunk param counts differ: {trunk_counts}"
    g2_p = counts["G2"]
    for m_name, p in counts.items():
        rel = abs(p - g2_p) / g2_p
        assert rel <= PARAM_PARITY_TOL, f"{m_name} params {p} differs from G2 {g2_p} by {rel*100:.2f}% > 10%"


def test_hard_date_boundary_assertions() -> None:
    """Assert loader boundary rejects >= 2025-01-01 and >= 2026-10-01."""
    assert_date_boundary(dt.date(2024, 12, 31), MAX_ALLOWED_DATE)
    with pytest.raises((ValueError, RuntimeError)):
        assert_date_boundary(TEST_START_DATE, MAX_ALLOWED_DATE)
    with pytest.raises((ValueError, RuntimeError)):
        assert_date_boundary(None, TEST_START_DATE)
    with pytest.raises((ValueError, RuntimeError)):
        assert_date_boundary(SEALED_CUTOFF, MAX_ALLOWED_DATE)
    with pytest.raises((ValueError, RuntimeError)):
        assert_date_boundary(dt.date(2024, 1, 1), dt.date(2023, 12, 31))


def test_rank_gaussian_day_ties_nans_and_outliers() -> None:
    """Verify exact tie handling, outlier clipping, all-NaN columns, and missingness mask."""
    x = np.array(
        [
            [1.0, np.nan, 10.0, -1e9],
            [2.0, np.nan, np.nan, 0.0],
            [2.0, np.nan, np.nan, 0.5],
            [2.0, np.nan, np.nan, 1.0],
            [5.0, np.nan, np.nan, 1e9],
        ],
        dtype=np.float32,
    )
    xs, xm = rank_gaussian_day(x, clip_val=4.0)
    assert xm.shape == x.shape
    # Column 0: ties at rows 1,2,3 must receive identical rank-Gaussian value 0.0 (quantile 0.5)
    assert np.allclose(xs[1:4, 0], 0.0, atol=1e-3)
    assert xs[0, 0] < 0.0 and xs[4, 0] > 0.0 and np.isclose(xs[0, 0], -xs[4, 0], atol=1e-3)
    # Column 1 (all NaN) and Column 2 (only 1 finite) must be 0.0 with exact missingness mask
    assert np.all(xs[:, 1] == 0.0) and np.all(xm[:, 1] == 1)
    assert np.all(xs[:, 2] == 0.0) and xm[0, 2] == 0 and np.all(xm[1:, 2] == 1)
    # Column 3 extreme outliers bounded within [-4, 4]
    assert np.all(np.abs(xs[:, 3]) <= 4.0) and np.all(np.isfinite(xs))


def test_internal_es_purge_and_crossfit_embargo() -> None:
    """Verify internal ES split never touches validation year and strictly obeys >=12d purge."""
    n_days = 250
    day_ids = np.arange(n_days, dtype=np.int32)
    day_dates = [dt.date(2020, 1, 1) + dt.timedelta(days=int(d)) for d in day_ids]
    day_ptr = np.arange(0, (n_days + 1) * 4, 4, dtype=np.int64)
    n_rows = int(day_ptr[-1])
    tr_raw = day_ids < 200
    tr_even = tr_raw & (day_ids % 2 == 0)
    va = day_ids >= 210

    ds = DayCrossSectionDataset(
        fold_year=2023,
        val_year=2022,
        day_ids=day_ids,
        day_dates=day_dates,
        day_ptr=day_ptr,
        day_is_train_raw=tr_raw,
        day_is_train_even=tr_even,
        day_is_valid=va,
        day_label_end=day_ids + EMBARGO_DAYS,
        day_mkt_stats=np.zeros((n_days, 2 * N_FEATURES), dtype=np.float32),
        sym_idx=np.zeros(n_rows, dtype=np.int32),
        x_std=np.zeros((n_rows, N_FEATURES), dtype=np.float16),
        x_miss=np.zeros((n_rows, N_FEATURES), dtype=np.uint8),
        sw_id=np.ones(n_rows, dtype=np.int16),
        size_id=np.ones(n_rows, dtype=np.int8),
        y_rank=np.zeros(n_rows, dtype=np.float32),
        y_raw=np.zeros(n_rows, dtype=np.float32),
        eligible=np.ones(n_rows, dtype=bool),
        c1_pos_loss_mask=np.ones(n_rows, dtype=bool),
        va_ref_pos=np.full(n_rows, -1, dtype=np.int32),
        sw_vocab={"110000": 1},
        n_sw_embeddings=2,
        n_va_ref_rows=0,
        va_keys=pl.DataFrame(),
        va_ex_mask=np.zeros(0, dtype=bool),
        va_truth=np.zeros(0, dtype=np.float32),
        day_ew_ret=np.zeros(n_days, dtype=np.float32),
        feature_names=FEATURE_NAMES,
        sw_era_stats={},
        scaler_stats={},
    )

    fit_idx, es_idx, info = compute_internal_es_split(ds)
    assert not np.any(ds.day_is_valid[fit_idx])
    assert not np.any(ds.day_is_valid[es_idx])
    assert info["purge_gap_days"] >= ES_PURGE_DAYS + 1
    assert info["fit_max_label_end"] < info["es_start_day_id"] - EMBARGO_DAYS
    assert np.all(ds.day_ids[fit_idx] % 2 == 0)

    blocks = build_temporal_crossfit_day_blocks(ds, n_blocks=4, embargo_days=12)
    assert len(blocks) == 4
    for blk in blocks:
        allowed_days = ds.day_ids[blk["allowed_day_mask"]]
        pred_days = ds.day_ids[blk["pred_day_indices"]]
        assert len(pred_days) > 0 and len(allowed_days) > 0
        # Every allowed day must be at least 13 days away from [b_start, b_end]
        b0, b1 = blk["b_start_day_id"], blk["b_end_day_id"]
        assert np.all((allowed_days < b0 - 12) | (allowed_days > b1 + 12))


def test_causal_market_down_days_boundary() -> None:
    """Verify causal market-down day calculation strictly reads <= 2024-12-31 and uses past-only std."""
    mdf = compute_causal_market_down_days(window=60, min_periods=30, z_thresh=-1.0)
    assert mdf["date"].max() <= MAX_ALLOWED_DATE
    assert mdf["date"].max() < TEST_START_DATE
    # First 30 days cannot have trailing stats
    assert mdf["is_down_day"][:30].sum() == 0
    # Sanity check: some down days exist (~10-20% of days)
    rate = float(mdf["is_down_day"][60:].mean())
    assert 0.05 < rate < 0.30, f"Unexpected market-down day rate: {rate:.3f}"
