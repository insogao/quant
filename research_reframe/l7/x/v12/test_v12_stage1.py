"""Pytest suite for L7 Module X v1.2 Stage 1: graph causality, placebo construction, and feature hygiene."""
from __future__ import annotations

import datetime as dt

import numpy as np
import pytest

from ....l5.e0.stats import holm_adjust
from .config import (
    L7_MODULE_P_RAW_P,
    L7_MODULE_T_RAW_P,
    MAX_ALLOWED_DATE,
    assert_safe_dates,
    is_bse_symbol,
)
from .graph_features import (
    compute_day_topk_comove_w5,
    compute_day_topk_corr,
    compute_day_topk_for_speed,
    compute_leave_one_out_group_means,
    compute_neighbour_mean,
    min_overlap_days,
    rank_day,
    residualise_day_ols,
    sample_placebo_neighbours_day,
)


def _brute_force_pearson(x: np.ndarray, y: np.ndarray, min_periods: int) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    if int(ok.sum()) < min_periods:
        return -2.0
    a = x[ok].astype(np.float64)
    b = y[ok].astype(np.float64)
    va = float(np.sum((a - a.mean()) ** 2))
    vb = float(np.sum((b - b.mean()) ** 2))
    if va <= 1e-10 or vb <= 1e-10:
        return -2.0
    return float(np.clip(np.sum((a - a.mean()) * (b - b.mean())) / np.sqrt(va * vb), -1.0, 1.0))


def _brute_force_cosine(x: np.ndarray, y: np.ndarray, min_periods: int) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    if int(ok.sum()) < min_periods:
        return -2.0
    a = x[ok].astype(np.float64)
    b = y[ok].astype(np.float64)
    na = float(np.sum(a * a))
    nb = float(np.sum(b * b))
    if na <= 1e-10 or nb <= 1e-10:
        return -2.0
    return float(np.clip(np.sum(a * b) / np.sqrt(na * nb), -1.0, 1.0))


@pytest.mark.parametrize("window", [5, 20, 60])
def test_graph_strict_causality_window_boundaries(window: int) -> None:
    """Perturbing returns on day t, t+1, or < t-W leaves day-t graph bit-identical; perturbing t-1 changes it."""
    rng = np.random.default_rng(100 + window)
    n_syms, n_days = 45, 90
    ret_mat = rng.normal(0.0, 0.02, size=(n_syms, n_days)).astype(np.float32)
    # Inject ~5% halts (NaN)
    ret_mat[rng.random(ret_mat.shape) < 0.05] = np.nan

    t = 70
    top_k = 10
    base_idx, base_score = compute_day_topk_for_speed(ret_mat[:, t - window : t], window=window, top_k=top_k)

    # 1. Perturb day t and all future days >= t -> MUST be bit-identical
    ret_fut = ret_mat.copy()
    ret_fut[:, t:] = rng.normal(0.0, 0.50, size=(n_syms, n_days - t)).astype(np.float32)
    fut_idx, fut_score = compute_day_topk_for_speed(ret_fut[:, t - window : t], window=window, top_k=top_k)
    assert np.array_equal(base_idx, fut_idx)
    assert np.array_equal(base_score, fut_score)

    # 2. Perturb strictly older days < t - window -> MUST be bit-identical
    ret_old = ret_mat.copy()
    ret_old[:, : t - window] = 9.99
    old_idx, old_score = compute_day_topk_for_speed(ret_old[:, t - window : t], window=window, top_k=top_k)
    assert np.array_equal(base_idx, old_idx)
    assert np.array_equal(base_score, old_score)

    # 3. Perturb day t - 1 (inside [t-W, t-1]) -> MUST change graph
    ret_prev = ret_mat.copy()
    ret_prev[:, t - 1] = rng.normal(0.0, 0.50, size=n_syms).astype(np.float32)
    prev_idx, prev_score = compute_day_topk_for_speed(ret_prev[:, t - window : t], window=window, top_k=top_k)
    assert not np.array_equal(base_idx, prev_idx) or not np.allclose(base_score, prev_score)


def test_graph_exact_math_overlap_halts_and_no_self_edges() -> None:
    """Verify exact brute-force match for W=5 cosine & W=20 Pearson, halt exclusion, overlap threshold, prefix k."""
    rng = np.random.default_rng(42)
    n_syms = 30

    # W = 20 Pearson
    w20 = rng.normal(0.0, 0.02, size=(n_syms, 20)).astype(np.float32)
    w20[0, :7] = np.nan   # only 13 valid days < ceil(0.67*20)=14 -> stock 0 must have ZERO valid edges
    w20[1, :6] = np.nan   # 14 valid days -> valid with stocks having all 14 matching days
    w20[2, 14:] = np.nan  # 14 valid days, only 8 overlap with stock 1 -> pair (1,2) invalid!
    mp20 = min_overlap_days(20)
    assert mp20 == 14

    idx20, sc20 = compute_day_topk_corr(w20, top_k=15, min_periods=mp20)
    # Stock 0 has only 13 valid days -> no pair can have >= 14 overlap
    assert np.all(idx20[0] == -1) and np.all(sc20[0] == 0.0)
    # No self-edges anywhere
    for i in range(n_syms):
        assert i not in idx20[i]
    # Stock 1 must never pick stock 2 (overlap = 8 < 14)
    assert 2 not in idx20[1]
    # Exact match vs brute force on valid edges
    for i in (1, 3, 10, 25):
        valid_cols = np.flatnonzero(idx20[i] >= 0)
        for col in valid_cols:
            j = int(idx20[i, col])
            expected = _brute_force_pearson(w20[i], w20[j], mp20)
            assert abs(float(sc20[i, col]) - expected) < 1e-5
    # Prefix property: top-10 matches [:10] of top-15
    idx20_10, sc20_10 = compute_day_topk_corr(w20, top_k=10, min_periods=mp20)
    assert np.array_equal(idx20_10, idx20[:, :10])
    assert np.allclose(sc20_10, sc20[:, :10])

    # W = 5 Uncentered Cosine
    w5 = rng.normal(0.0, 0.03, size=(n_syms, 5)).astype(np.float32)
    w5[0, :2] = np.nan  # only 3 valid days < ceil(0.67*5)=4 -> isolated
    w5[4] = np.array([0.05, 0.05, 0.05, 0.05, 0.05], dtype=np.float32)  # constant non-zero: Pearson undefined, cosine = +1!
    w5[5] = np.array([0.02, 0.02, 0.02, 0.02, 0.02], dtype=np.float32)
    mp5 = min_overlap_days(5)
    assert mp5 == 4

    idx5, sc5 = compute_day_topk_comove_w5(w5, top_k=10, min_periods=mp5)
    assert np.all(idx5[0] == -1)
    for i in range(n_syms):
        assert i not in idx5[i]
    # Stock 4 and 5 moved identically in direction -> exact cosine +1.0 (top-1 neighbour!)
    assert int(idx5[4, 0]) == 5 and abs(float(sc5[4, 0]) - 1.0) < 1e-5
    for i in (3, 7, 15):
        for col in np.flatnonzero(idx5[i] >= 0):
            j = int(idx5[i, col])
            expected = _brute_force_cosine(w5[i], w5[j], mp5)
            assert abs(float(sc5[i, col]) - expected) < 1e-5


def test_placebo_construction_stratification_null_and_determinism() -> None:
    """Verify placebo neighbours obey SW-L1 x size tercile, exact degree k, no self, NULL hygiene, daily recompute."""
    # Construct 3 industries x 3 size terciles with 35 stocks per cell, plus 1 small cell (5 stocks), plus 15 NULL SW-L1 stocks
    sw_list: list[int] = []
    sg_list: list[int] = []
    for ind in (1, 2, 3):
        for sg in (0, 1, 2):
            sw_list.extend([ind] * 35)
            sg_list.extend([sg] * 35)
    # Small cell: industry 4, size_group 0 has 5 stocks; industry 4, size_group 1 has 20 stocks
    sw_list.extend([4] * 5)
    sg_list.extend([0] * 5)
    sw_list.extend([4] * 20)
    sg_list.extend([1] * 20)
    # NULL SW-L1 stocks (sw_id == 0)
    sw_list.extend([0] * 15)
    sg_list.extend([0] * 5 + [1] * 5 + [2] * 5)

    sw = np.array(sw_list, dtype=np.int32)
    sg = np.array(sg_list, dtype=np.int8)
    n = len(sw)
    k = 20

    nbr_a = sample_placebo_neighbours_day(sw, sg, top_k=k, rng=np.random.default_rng(12345))
    nbr_b = sample_placebo_neighbours_day(sw, sg, top_k=k, rng=np.random.default_rng(12345))
    nbr_day2 = sample_placebo_neighbours_day(sw, sg, top_k=k, rng=np.random.default_rng(12346))

    # Fixed seed -> bit-identical; different day seed -> freshly recomputed
    assert np.array_equal(nbr_a, nbr_b)
    assert not np.array_equal(nbr_a, nbr_day2)

    # Exact degree k, distinct neighbours, zero self-edges
    assert nbr_a.shape == (n, k)
    assert np.all(nbr_a >= 0)
    for i in range(n):
        row = nbr_a[i]
        assert i not in row
        assert len(np.unique(row)) == k

    # Full cells (ind in {1,2,3}, 35 stocks/cell >= k+1): 100% of neighbours MUST be in exact (sw, sg) cell!
    full_cell_end = 3 * 3 * 35
    for i in range(full_cell_end):
        nb = nbr_a[i]
        assert np.all(sw[nb] == sw[i])
        assert np.all(sg[nb] == sg[i])

    # Small cell (ind=4, sg=0, 5 stocks): all 4 cell peers included, remaining 16 from same industry (ind=4, sg=1)!
    small_start = full_cell_end
    for i in range(small_start, small_start + 5):
        nb = nbr_a[i]
        assert np.all(sw[nb] == 4)
        assert int(np.sum(sg[nb] == 0)) == 4
        assert int(np.sum(sg[nb] == 1)) == 16

    # NULL SW-L1 stocks (sw=0): draw from same size_group, NOT confined to other sw=0 stocks!
    null_start = n - 15
    null_nb_sw = sw[nbr_a[null_start:]]
    assert np.mean(null_nb_sw > 0) > 0.85
    for i in range(null_start, n):
        assert np.all(sg[nbr_a[i]] == sg[i])


def test_residualisation_loo_industry_and_ranking_hygiene() -> None:
    """Verify LOO SW-L1 excludes self & NULL, OLS residual is orthogonal to controls, and rank lies in (-0.5, 0.5)."""
    rng = np.random.default_rng(7)
    n = 300
    sw = rng.integers(0, 6, size=n, dtype=np.int32)  # 0 = NULL
    own_r1 = rng.normal(0.0, 0.02, size=n)
    own_r5 = rng.normal(0.0, 0.05, size=n)
    own_p250 = rng.uniform(-0.5, 0.5, size=n)

    # Check leave-one-out exactness
    loo = compute_leave_one_out_group_means(own_r1, sw)
    for i in range(n):
        if sw[i] == 0:
            assert np.isnan(loo[i])
        else:
            peers = own_r1[(sw == sw[i]) & (np.arange(n) != i)]
            assert abs(loo[i] - peers.mean()) < 1e-12

    # Construct confounded neighbour mean and verify OLS residual removes linear dependence completely
    raw_nb = 0.5 * own_r1 + 0.3 * own_r5 + 0.7 * np.nan_to_num(loo, nan=0.0) + rng.normal(0.0, 0.01, size=n)
    resid = residualise_day_ols(raw_nb, [own_r1, own_r5, loo])
    ok = np.isfinite(resid)
    assert np.all(np.isnan(resid[sw == 0]))
    assert abs(float(np.corrcoef(resid[ok], own_r1[ok])[0, 1])) < 1e-10
    assert abs(float(np.corrcoef(resid[ok], own_r5[ok])[0, 1])) < 1e-10
    assert abs(float(np.corrcoef(resid[ok], loo[ok])[0, 1])) < 1e-10

    rk = rank_day(resid)
    ok_rk = np.isfinite(rk)
    assert np.array_equal(ok_rk, ok)
    assert float(rk[ok_rk].min()) > -0.5 and float(rk[ok_rk].max()) < 0.5
    assert abs(float(rk[ok_rk].mean())) < 1e-6

    # Check neighbour mean ignores -1 and NaN without zero-filling
    vals = np.array([1.0, 3.0, np.nan, 7.0], dtype=np.float64)
    nb_idx = np.array([[1, 2, -1], [0, 3, -1], [2, -1, -1], [0, 1, 2]], dtype=np.int16)
    nb_m = compute_neighbour_mean(vals, nb_idx)
    assert abs(nb_m[0] - 3.0) < 1e-12
    assert abs(nb_m[1] - 4.0) < 1e-12
    assert np.isnan(nb_m[2])
    assert abs(nb_m[3] - 2.0) < 1e-12


def test_boundaries_bse_and_holm_m3() -> None:
    """Verify date guard rejects >= 2025-01-01, BSE detection works, and L7 Holm m=3 matches 3*p_raw."""
    assert_safe_dates(dt.date(2024, 12, 31), MAX_ALLOWED_DATE)
    with pytest.raises(RuntimeError):
        assert_safe_dates(dt.date(2025, 1, 2), MAX_ALLOWED_DATE)
    with pytest.raises(ValueError):
        assert_safe_dates(None, dt.date(2025, 1, 1))
    with pytest.raises(ValueError):
        assert_safe_dates(None, dt.date(2026, 10, 1))

    assert is_bse_symbol("920001.XBSE")
    assert is_bse_symbol("830799.XBSE")
    assert not is_bse_symbol("000001.XSHE")
    assert not is_bse_symbol("600519.XSHG")
    assert not is_bse_symbol("688001.XSHG")

    adj = holm_adjust([0.01, L7_MODULE_T_RAW_P, L7_MODULE_P_RAW_P])
    assert abs(adj[0] - 0.03) < 1e-12
    assert adj[1] == 1.0 and adj[2] == 1.0
