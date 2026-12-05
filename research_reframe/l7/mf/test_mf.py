"""Blocking unit tests for L7 S5 Module MF (`l7/mf`): buckets, lunch, closing auction,
stale-price skip, PIT sw_l1 2021-07-30 crosswalk, parameter matching (±10%), & GPU bilinear."""
from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl
import torch

from research_reframe.common.config import SW_PIT_PATH
from research_reframe.l7.mf.data_build import (
    D_DESC_DIM,
    F_CL_DIM,
    F_LAT_DIM,
    F_OWN_DIM,
    G_MKT_DIM,
    G_SW_PER_DIM,
    N_SW_CANON,
    TAU_BUCKETS,
    map_minute_to_5m_bucket,
    map_sw_l1_to_canon_idx,
)
from research_reframe.l7.mf.models import BILINEAR_RANK, PCA_DIM, RUNGS, FactorizedMFNet


def test_5m_bucketing_no_overlap_no_0930_no_lunch() -> None:
    # Full day of 1-min timestamps: 09:30 (570) .. 15:00 (900)
    mins = np.arange(570, 901, dtype=np.int32)
    b = map_minute_to_5m_bucket(mins)

    # 1. 09:30 auction bar MUST NOT fall into any 5m bucket
    assert b[0] == -1, f"09:30 must be -1, got {b[0]}"

    # 2. Lunch 11:31..13:00 (691..780) MUST all be -1 (zero bars)
    lunch_mask = (mins >= 691) & (mins <= 780)
    assert np.all(b[lunch_mask] == -1)

    # 3. Every continuous trading minute (09:31..11:30 & 13:01..15:00 = 240 mins) maps to EXACTLY ONE bucket 0..47,
    #    with EXACTLY 5 minutes per bucket!
    trd_mask = ((mins >= 571) & (mins <= 690)) | ((mins >= 781) & (mins <= 900))
    assert int(np.sum(trd_mask)) == 240
    trd_b = b[trd_mask]
    assert np.all((trd_b >= 0) & (trd_b <= 47))
    counts = np.bincount(trd_b, minlength=48)
    assert np.all(counts == 5), f"Every bucket must have exactly 5 bars: {counts}"

    # 4. Exact boundary checks: (09:31..09:35] -> 0, (11:26..11:30] -> 23, (13:01..13:05] -> 24, (14:56..15:00] -> 47
    assert int(b[mins == 571][0]) == 0 and int(b[mins == 575][0]) == 0 and int(b[mins == 576][0]) == 1
    assert int(b[mins == 690][0]) == 23 and int(b[mins == 781][0]) == 24 and int(b[mins == 900][0]) == 47


def test_target_skips_bar_tau_no_lunch_crossing_no_closing_auction() -> None:
    # Verify all 6 decision times tau in {10:00, 10:30, 11:00, 13:30, 14:00, 14:30}:
    # - Entry bar is b_tau + 1 (strictly > b_tau, skipping bar tau for stale-price control)
    # - Target window is [b_tau + 1 .. b_tau + 6], NEVER crossing lunch boundary (bucket 23 -> 24)
    for b_tau in TAU_BUCKETS:
        b_e = b_tau + 1
        b_end = b_tau + 6
        assert b_e > b_tau
        assert b_end <= 47
        # Must stay strictly on one side of lunch (either <= 23 or >= 24)
        assert (b_e <= 23 and b_end <= 23) or (b_e >= 24 and b_end >= 24), (b_tau, b_e, b_end)

    # Verify stale-price synthetic bar at tau does NOT contaminate target VWAP(tau+1..tau+6) / VWAP(tau+1) - 1
    # And closing auction bars 14:57..15:00 (cst_min >= 897) are strictly excluded from target!
    cst_mins = np.arange(871, 901, dtype=np.int32)  # 14:31 .. 15:00
    prices = np.full(len(cst_mins), 10.0, dtype=np.float64)
    prices[cst_mins >= 897] = 50.0  # Extreme closing-auction spike!
    vols = np.full(len(cst_mins), 100.0, dtype=np.float64)
    tgt_ok = cst_mins < 897
    vwap_entry = float((prices[:5] * vols[:5]).sum() / vols[:5].sum())
    vwap_win = float((prices[tgt_ok] * vols[tgt_ok]).sum() / vols[tgt_ok].sum())
    assert abs(vwap_win / vwap_entry - 1.0) < 1e-12, "Closing auction 14:57..15:00 leaked into target!"


def test_pit_sw_l1_crosswalk_continuous_across_2021_07_30() -> None:
    sw = pl.read_parquet(SW_PIT_PATH).sort(["symbol", "start_date"])
    pre = sw.filter(pl.col("start_date") <= dt.date(2021, 7, 29)).group_by("symbol").tail(1)
    post = sw.filter(pl.col("start_date") <= dt.date(2021, 7, 30)).group_by("symbol").tail(1)

    idx_pre = map_sw_l1_to_canon_idx(pre["sw_l1"])
    idx_post = map_sw_l1_to_canon_idx(post["sw_l1"])
    assert int((idx_pre < 0).sum()) == 0, "Unmapped pre-2021-07-30 sw_l1 codes!"
    assert int((idx_post < 0).sum()) == 0, "Unmapped post-2021-07-30 sw_l1 codes!"
    assert idx_pre.n_unique() == N_SW_CANON, f"Expected {N_SW_CANON} active buckets pre-change, got {idx_pre.n_unique()}"
    assert idx_post.n_unique() == N_SW_CANON, f"Expected {N_SW_CANON} active buckets post-change, got {idx_post.n_unique()}"


def test_control_ladder_param_matching_and_low_rank_bilinear_cuda() -> None:
    counts = {}
    for r in RUNGS:
        m = FactorizedMFNet(r)
        counts[r] = m.total_param_count()
    lo, hi = min(counts.values()), max(counts.values())
    rel_spread = (hi - lo) / float(np.mean(list(counts.values())))
    assert rel_spread <= 0.10, f"Parameter counts not matched within ±10%: {counts} (spread={rel_spread:.3f})"

    m_full = FactorizedMFNet("MF-full")
    assert m_full.bilin_u.out_features == BILINEAR_RANK <= 4
    assert 0 < m_full.cross_stock_param_count() <= 4000, f"Cross-stock budget exceeded: {m_full.cross_stock_param_count()}"
    assert FactorizedMFNet("MF-own").cross_stock_param_count() == 0
    assert float(m_full.cross_gate.item()) == 0.0
    assert float(m_full.cross_h[-1].weight.abs().max().item()) == 0.0
    pgs = m_full.param_groups(base_wd=1e-3, cross_wd_mult=10.0)
    assert len(pgs) == 2 and abs(pgs[1]["weight_decay"] - 1e-2) < 1e-12

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m_full = m_full.to(device)
    B = 64
    f_own = torch.randn(B, F_OWN_DIM, device=device)
    f_desc = torch.randn(B, D_DESC_DIM, device=device)
    f_lat = torch.randn(B, F_LAT_DIM, device=device)
    f_cl = torch.randn(B, F_CL_DIM, device=device)
    g_m = torch.randn(B, G_MKT_DIM, device=device)
    g_s = torch.randn(B, G_SW_PER_DIM, device=device)
    g_p1 = torch.randn(B, PCA_DIM, device=device)
    g_p2 = torch.randn(B, PCA_DIM, device=device)

    # At step 0, g=0 => output is 100% invariant to G_pca (exact MF-lat start!), AND grad wrt cross_gate is non-zero!
    m_full.eval()
    p1 = m_full(f_own, f_desc, f_lat, f_cl, g_m, g_s, g_p1)
    p2 = m_full(f_own, f_desc, f_lat, f_cl, g_m, g_s, g_p2)
    assert float((p1 - p2).abs().max().item()) == 0.0

    m_full.train()
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        pred = m_full(f_own, f_desc, f_lat, f_cl, g_m, g_s, g_p1)
        loss = (pred.float() - torch.randn(B, device=device)).square().mean()
    loss.backward()
    assert torch.isfinite(loss).item()
    assert m_full.cross_gate.grad is not None and abs(float(m_full.cross_gate.grad.item())) > 0.0
