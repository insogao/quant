"""Strictly causal dynamic market-demeaned co-movement graph & Stage 1 features for L7 Module X v1.2.

Specifications (L7_X_SYNTHESIS_v1.2.md §§2-4 & independent reviews):
1. Dynamic market-demeaned co-movement graph recomputed every trading day `t`:
   - Window: strictly causal `[t - W, t - 1]` for speeds `W in {5, 20, 60}` (day `t` and `> t` NEVER read).
   - Returns: consecutive single-day corporate-action-adjusted returns demeaned cross-sectionally
     on each historical day `u` (EW mean over valid active stocks on day `u`).
     Halted / resumption / suspect-action / missing-factor days are strictly NaN (NEVER zero-filled).
   - Warm-up: early 2020 is warmed up causally from `daily_ext_2011_2019.parquet` (`<= 2019-12-31`).
   - Nodes on day `t`: strictly contemporaneous day-`t` quality stocks (`bars >= 200 & amount > 0`).
   - Pair validity: requires at least `ceil(0.67 * W)` common valid days (`4`, `14`, `41` for `W = 5, 20, 60`).
   - Self-edges (`i == j`) are strictly excluded.
   - Similarity metric:
       * `W in {20, 60}`: exact overlap-aware pairwise Pearson correlation over common valid days `O_ij`:
           corr_W(i, j) = sum_{u in O_ij} (r_{i,u} - mu_{i,O}) (r_{j,u} - mu_{j,O})
                          / sqrt(sum_{u in O_ij} (r_{i,u} - mu_{i,O})^2 * sum_{u in O_ij} (r_{j,u} - mu_{j,O})^2)
       * `W = 5`: Pearson correlation over 4-5 points leaves only 2-3 df and is too noisy, so we use
         the exact overlap-aware **uncentered cosine absolute co-move score** over common valid days `O_ij`:
           comove_5(i, j) = sum_{u in O_ij} (r_{i,u} * r_{j,u})
                            / sqrt(sum_{u in O_ij} r_{i,u}^2 * sum_{u in O_ij} r_{j,u}^2)
         (bounded in `[-1, 1]`, preserves full 5 df and shared directional magnitude without variance-demeaning
         amplification or high-vol hubness, and is scale-invariant across 10%/20%/30% price-limit boards).
   - `same_sw_l1` is tracked as an edge attribute / diagnostic (never all-pairs industry edges).

2. GRAPH_CS features (9 per `k in {10, 20, 40}`, 3 speeds x 3 signals):
   - Signals on day `t`:
       (a) `ret1`: market-demeaned 1-day adjusted return on day `t`
       (b) `ret5`: market-demeaned 5-day adjusted return on day `t`
       (c) `pos250`: equal-weight composite of within-day cross-sectional ranks of
           `(pos_range_250, pos_high_250, pos_ma_250)` (warmed up from 2018-2019 for early 2020)
   - For each `(W, k)` and each signal:
       * Compute equal-weight neighbour mean across valid top-`k` neighbours (NaN if none finite).
       * Residualise per day via cross-sectional OLS with intercept:
           - `ret1`, `ret5`: on `(1, own_ret1, own_ret5, loo_sw_l1_mean)`
           - `pos250`: on `(1, own_pos250, own_ret1, own_ret5, loo_sw_l1_mean_pos250)`
       * Cross-sectionally rank the residuals per day into `(-0.5, +0.5)` (exact mid-ranks; NaN preserved).

3. Nested control `IND_CS` (3 features):
   - Leave-one-out PIT SW-L1 mean of `(ret1, ret5, pos250)`, residualised per day on own features
     and cross-sectionally ranked into `(-0.5, +0.5)`.

4. `PLACEBO(k=20)` (9 features, dimension-matched across 3 independent daily random draws):
   - Recomputed every day with fixed deterministic seeds; draws `k = 20` random non-self neighbours
     within the same `(SW-L1 x size_group)` cell (NULL `sw_l1` never matched as an industry;
     deterministic hierarchical fallback to same-SW-L1 then same-size-group only if cell has `< k + 1` stocks).
   - Passed through the exact same neighbour-mean -> OLS residualisation -> cross-sectional rank pipeline.
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("POLARS_MAX_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import datetime as dt
import gc
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from scipy.stats import rankdata

from ....l4.access import public_scan
from ....l5.e0.sw_pit import attach_sw_l1_pit
from ....l5.img.config import MIN_VALID_FRAC
from ....l5.img.data import DensePanel, compute_causal_ma
from .config import (
    BASE_SIGNALS,
    DIAG_CACHE_PATH,
    EXT_PATH,
    FEAT_CACHE_PATH,
    K_GRID,
    LGBM_THREADS,
    MAX_ALLOWED_DATE,
    MIN_OVERLAP_FRAC,
    PANEL_PATH,
    PANEL_START_DATE,
    PRIMARY_K,
    RESULTS_DIR,
    SEED,
    SPEEDS,
    SW_PIT_PATH,
    WARMUP_START_DATE,
    assert_safe_dates,
    check_rss,
    graph_feature_names,
    ind_feature_names,
    placebo_feature_names,
)


def min_overlap_days(window: int, frac: float = MIN_OVERLAP_FRAC) -> int:
    """Minimum common valid days required for a pair over `[t - W, t - 1]`."""
    return int(math.ceil(frac * window - 1e-12))


def compute_day_topk_corr(
    ret_window: np.ndarray | torch.Tensor,
    top_k: int,
    min_periods: int,
    eps: float = 1e-10,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact overlap-aware pairwise Pearson correlation over `[t - W, t - 1]` for `W in {20, 60}`.

    Args:
        ret_window: `[N_t, W]` float32 array/tensor of market-demeaned daily returns (NaN = halt/missing).
        top_k: number of highest-correlation neighbours per stock (self excluded).
        min_periods: minimum overlapping valid days required (`ceil(0.67 * W)`).

    Returns:
        nbr_idx: `int16 [N_t, top_k]` local indices (`-1` where invalid).
        nbr_score: `float32 [N_t, top_k]` Pearson correlations (`0.0` where invalid).
    """
    w_t = torch.as_tensor(ret_window, dtype=torch.float32)
    n_t, w_len = w_t.shape
    if n_t <= 1 or w_len < min_periods or top_k <= 0:
        return (
            np.full((n_t, top_k), -1, dtype=np.int16),
            np.zeros((n_t, top_k), dtype=np.float32),
        )

    valid = torch.isfinite(w_t)
    m = valid.to(torch.float32)
    x_raw = torch.where(valid, w_t, torch.zeros_like(m))

    # Center each stock by its own valid mean before squaring for numerical stability.
    # Exact invariance holds for Pearson correlation on any overlap subset O_ij.
    cnt_i = m.sum(dim=1, keepdim=True)
    mu_i = x_raw.sum(dim=1, keepdim=True) / cnt_i.clamp(min=1.0)
    x = torch.where(valid, x_raw - mu_i, torch.zeros_like(m))

    n_ij = m @ m.T
    sx = x @ m.T
    sxy = x @ x.T
    sx2 = (x * x) @ m.T

    n_safe = n_ij.clamp(min=1.0)
    cov = sxy - (sx * sx.T) / n_safe
    vx = (sx2 - (sx * sx) / n_safe).clamp(min=0.0)
    vy = vx.T
    denom = torch.sqrt(vx * vy)

    ok_pair = (n_ij >= float(min_periods)) & (vx > eps) & (vy > eps) & (denom > eps)
    corr = torch.where(ok_pair, (cov / denom.clamp(min=eps)).clamp(-1.0, 1.0), torch.full_like(cov, -2.0))
    corr.fill_diagonal_(-2.0)

    k_eff = min(top_k, n_t - 1)
    top_vals, top_idx = torch.topk(corr, k=k_eff, dim=1, largest=True, sorted=True)
    valid_edge = top_vals > -1.5

    nbr_idx = np.full((n_t, top_k), -1, dtype=np.int16)
    nbr_score = np.zeros((n_t, top_k), dtype=np.float32)
    idx_eff = torch.where(valid_edge, top_idx.to(torch.int16), torch.full_like(top_idx, -1, dtype=torch.int16))
    val_eff = torch.where(valid_edge, top_vals, torch.zeros_like(top_vals))
    nbr_idx[:, :k_eff] = idx_eff.numpy()
    nbr_score[:, :k_eff] = val_eff.numpy()
    return nbr_idx, nbr_score


def compute_day_topk_comove_w5(
    ret_window: np.ndarray | torch.Tensor,
    top_k: int,
    min_periods: int,
    eps: float = 1e-10,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact overlap-aware uncentered cosine absolute co-move score over `[t - 5, t - 1]`.

    Formula:
        comove_5(i, j) = sum_{u in O_ij} (r_{i,u} * r_{j,u})
                         / sqrt(sum_{u in O_ij} r_{i,u}^2 * sum_{u in O_ij} r_{j,u}^2)
    where `r_{i,u}` is the market-demeaned adjusted return on day `u`,
    `O_ij = {u in [t-5, t-1] : r_{i,u} and r_{j,u} both finite}`, and `|O_ij| >= min_periods` (`4`).
    Self-edges are strictly excluded; invalid pairs never enter top-k.
    """
    w_t = torch.as_tensor(ret_window, dtype=torch.float32)
    n_t, w_len = w_t.shape
    if n_t <= 1 or w_len < min_periods or top_k <= 0:
        return (
            np.full((n_t, top_k), -1, dtype=np.int16),
            np.zeros((n_t, top_k), dtype=np.float32),
        )

    valid = torch.isfinite(w_t)
    m = valid.to(torch.float32)
    x = torch.where(valid, w_t, torch.zeros_like(m))

    n_ij = m @ m.T
    sxy = x @ x.T
    sx2 = (x * x) @ m.T
    sy2 = sx2.T
    denom = torch.sqrt((sx2 * sy2).clamp(min=0.0))

    ok_pair = (n_ij >= float(min_periods)) & (sx2 > eps) & (sy2 > eps) & (denom > eps)
    score = torch.where(ok_pair, (sxy / denom.clamp(min=eps)).clamp(-1.0, 1.0), torch.full_like(sxy, -2.0))
    score.fill_diagonal_(-2.0)

    k_eff = min(top_k, n_t - 1)
    top_vals, top_idx = torch.topk(score, k=k_eff, dim=1, largest=True, sorted=True)
    valid_edge = top_vals > -1.5

    nbr_idx = np.full((n_t, top_k), -1, dtype=np.int16)
    nbr_score = np.zeros((n_t, top_k), dtype=np.float32)
    idx_eff = torch.where(valid_edge, top_idx.to(torch.int16), torch.full_like(top_idx, -1, dtype=torch.int16))
    val_eff = torch.where(valid_edge, top_vals, torch.zeros_like(top_vals))
    nbr_idx[:, :k_eff] = idx_eff.numpy()
    nbr_score[:, :k_eff] = val_eff.numpy()
    return nbr_idx, nbr_score


def compute_day_topk_for_speed(
    ret_window: np.ndarray | torch.Tensor,
    window: int,
    top_k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Dispatch exact similarity kernel for speed `W in {5, 20, 60}`."""
    mp = min_overlap_days(window)
    if window == 5:
        return compute_day_topk_comove_w5(ret_window, top_k=top_k, min_periods=mp)
    return compute_day_topk_corr(ret_window, top_k=top_k, min_periods=mp)


def sample_placebo_neighbours_day(
    sw_ids: np.ndarray,       # int32 [N_t], 0 = NULL SW-L1
    size_groups: np.ndarray,  # int8  [N_t], 0..2 (-1 if missing)
    top_k: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw `top_k` random non-self neighbours per stock within same `(SW-L1 x size_group)` cell.

    Rules:
    - Self (`j == i`) is strictly excluded.
    - For stocks with known PIT `sw_l1` (`sw_id > 0`), draws uniformly without replacement from
      the exact `(sw_id, size_group)` cell. Only if that cell contains fewer than `top_k` non-self
      peers does it top up without replacement from: (1) remaining same-`sw_id` stocks,
      (2) remaining same-`size_group` stocks, (3) remaining day-`t` stocks.
    - Stocks with NULL `sw_l1` (`sw_id == 0`) NEVER match other NULL stocks as a shared industry;
      they draw uniformly without replacement from same-`size_group` stocks (then remaining stocks).
    """
    n_t = len(sw_ids)
    nbr_idx = np.full((n_t, top_k), -1, dtype=np.int16)
    if n_t <= 1 or top_k <= 0:
        return nbr_idx

    k_eff = min(top_k, n_t - 1)
    sw = np.asarray(sw_ids, dtype=np.int32)
    sg = np.asarray(size_groups, dtype=np.int32)

    cell_map: dict[tuple[int, int], np.ndarray] = {}
    sw_map: dict[int, np.ndarray] = {}
    sg_map: dict[int, np.ndarray] = {}

    # Pre-group indices once per day
    order_all = np.arange(n_t, dtype=np.int32)
    for g in np.unique(sg):
        sg_map[int(g)] = order_all[sg == g]
    for s in np.unique(sw):
        if s > 0:
            idx_s = order_all[sw == s]
            sw_map[int(s)] = idx_s
            for g in np.unique(sg[idx_s]):
                cell_map[(int(s), int(g))] = idx_s[sg[idx_s] == g]

    # Helper to draw `m` distinct elements from `pool` excluding `exclude_val` (and optional `already`)
    def _draw_excluding_self(pool: np.ndarray, self_i: int, m: int) -> np.ndarray:
        # Pool contains `self_i` at some position (or might not).
        # Draw `m` indices from `0..len(pool)-1` excluding self cleanly in O(m).
        n_p = len(pool)
        # Fast path when pool is much larger or equal
        if n_p <= m:
            return pool[pool != self_i]
        # Find self position only when needed
        # Sample m indices from [0, n_p - 1) if self is in pool, else [0, n_p)
        # To avoid scanning large pools repeatedly, check membership via searchsorted (pool is sorted!)
        pos = int(np.searchsorted(pool, self_i))
        has_self = pos < n_p and int(pool[pos]) == self_i
        avail = n_p - (1 if has_self else 0)
        if avail <= m:
            if has_self:
                return np.concatenate([pool[:pos], pool[pos + 1 :]])
            return pool
        raw = rng.choice(avail, size=m, replace=False)
        if has_self:
            raw = np.where(raw >= pos, raw + 1, raw)
        return pool[raw]

    for i in range(n_t):
        si = int(sw[i])
        gi = int(sg[i])

        if si > 0:
            primary = cell_map[(si, gi)]
            if len(primary) - 1 >= k_eff:
                nbr_idx[i, :k_eff] = _draw_excluding_self(primary, i, k_eff).astype(np.int16)
                continue
            # Take all non-self peers in primary cell, then top up deterministically by hierarchy
            chosen_list: list[int] = [int(x) for x in primary if int(x) != i]
            chosen_set = set(chosen_list)
            chosen_set.add(i)

            need = k_eff - len(chosen_list)
            if need > 0:
                sw_pool = sw_map[si]
                rem_sw = np.array([int(x) for x in sw_pool if int(x) not in chosen_set], dtype=np.int32)
                if len(rem_sw) > 0:
                    take = min(need, len(rem_sw))
                    picks = rem_sw if len(rem_sw) == take else rng.choice(rem_sw, size=take, replace=False)
                    for x in picks:
                        chosen_list.append(int(x))
                        chosen_set.add(int(x))
                    need = k_eff - len(chosen_list)

            if need > 0:
                sg_pool = sg_map[gi]
                # Fast rejection sampling from sg_pool
                while need > 0:
                    cand = rng.choice(sg_pool, size=min(len(sg_pool), max(need * 3, 16)), replace=False)
                    added = False
                    for x in cand:
                        xi = int(x)
                        if xi not in chosen_set:
                            chosen_list.append(xi)
                            chosen_set.add(xi)
                            need -= 1
                            added = True
                            if need == 0:
                                break
                    if not added:
                        rem_sg = np.array([int(x) for x in sg_pool if int(x) not in chosen_set], dtype=np.int32)
                        if len(rem_sg) == 0:
                            break
                        take = min(need, len(rem_sg))
                        picks = rem_sg if len(rem_sg) == take else rng.choice(rem_sg, size=take, replace=False)
                        for x in picks:
                            chosen_list.append(int(x))
                            chosen_set.add(int(x))
                        need = k_eff - len(chosen_list)

            if need > 0:
                rem_all = np.array([x for x in range(n_t) if x not in chosen_set], dtype=np.int32)
                take = min(need, len(rem_all))
                picks = rem_all if len(rem_all) == take else rng.choice(rem_all, size=take, replace=False)
                for x in picks:
                    chosen_list.append(int(x))

            nbr_idx[i, : len(chosen_list)] = np.asarray(chosen_list[:k_eff], dtype=np.int16)
        else:
            # NULL SW-L1: never match NULL as an industry; draw from same size_group
            sg_pool = sg_map[gi]
            if len(sg_pool) - 1 >= k_eff:
                nbr_idx[i, :k_eff] = _draw_excluding_self(sg_pool, i, k_eff).astype(np.int16)
            else:
                chosen_list = [int(x) for x in sg_pool if int(x) != i]
                chosen_set = set(chosen_list)
                chosen_set.add(i)
                need = k_eff - len(chosen_list)
                if need > 0:
                    rem_all = np.array([x for x in range(n_t) if x not in chosen_set], dtype=np.int32)
                    take = min(need, len(rem_all))
                    picks = rem_all if len(rem_all) == take else rng.choice(rem_all, size=take, replace=False)
                    for x in picks:
                        chosen_list.append(int(x))
                nbr_idx[i, : len(chosen_list)] = np.asarray(chosen_list[:k_eff], dtype=np.int16)

    return nbr_idx


def compute_neighbour_mean(values: np.ndarray, nbr_idx: np.ndarray) -> np.ndarray:
    """Equal-weight mean of `values` across valid neighbours in `nbr_idx` (`[N_t, k]`)."""
    has_edge = nbr_idx >= 0
    safe_idx = np.where(has_edge, nbr_idx, 0)
    nb_vals = values[safe_idx]
    ok = has_edge & np.isfinite(nb_vals)
    cnt = ok.sum(axis=1)
    tot = np.where(ok, nb_vals, 0.0).sum(axis=1)
    out = np.full(len(values), np.nan, dtype=np.float64)
    good = cnt > 0
    out[good] = tot[good] / cnt[good]
    return out


def compute_leave_one_out_group_means(values: np.ndarray, group_ids: np.ndarray) -> np.ndarray:
    """Leave-one-out mean of finite `values` within each positive `group_id` (`0` = NULL -> NaN)."""
    vals = np.asarray(values, dtype=np.float64)
    gids = np.asarray(group_ids, dtype=np.int32)
    out = np.full(len(vals), np.nan, dtype=np.float64)
    if len(vals) == 0:
        return out
    max_g = int(gids.max())
    if max_g <= 0:
        return out

    fin = np.isfinite(vals) & (gids > 0)
    g_sum = np.bincount(gids[fin], weights=vals[fin], minlength=max_g + 1)
    g_cnt = np.bincount(gids[fin], minlength=max_g + 1)

    pos = gids > 0
    pos_idx = np.flatnonzero(pos)
    g_p = gids[pos_idx]
    is_fin_p = np.isfinite(vals[pos_idx])
    val_p = np.where(is_fin_p, vals[pos_idx], 0.0)

    loo_sum = g_sum[g_p] - val_p
    loo_cnt = g_cnt[g_p] - is_fin_p.astype(np.int64)
    ok = loo_cnt >= 1
    out[pos_idx[ok]] = loo_sum[ok] / loo_cnt[ok]
    return out


def residualise_day_ols(y: np.ndarray, x_cols: list[np.ndarray]) -> np.ndarray:
    """Cross-sectional OLS residualisation `y ~ 1 + X` on a single day (NaN where any input is non-finite)."""
    y_arr = np.asarray(y, dtype=np.float64)
    n = len(y_arr)
    out = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return out

    ok = np.isfinite(y_arr)
    xs = [np.asarray(c, dtype=np.float64) for c in x_cols]
    for c in xs:
        ok &= np.isfinite(c)

    n_ok = int(ok.sum())
    if n_ok < len(xs) + 3:
        return out

    design = np.column_stack([np.ones(n_ok, dtype=np.float64), *[c[ok] for c in xs]])
    beta, _, _, _ = np.linalg.lstsq(design, y_arr[ok], rcond=None)
    out[ok] = y_arr[ok] - design @ beta
    return out


def rank_day(x: np.ndarray) -> np.ndarray:
    """Exact within-day cross-sectional mid-rank scaled to `(-0.5, +0.5)` (NaN preserved)."""
    arr = np.asarray(x, dtype=np.float64)
    out = np.full(len(arr), np.nan, dtype=np.float32)
    ok = np.isfinite(arr)
    n_ok = int(ok.sum())
    if n_ok < 2:
        return out
    r = rankdata(arr[ok], method="average")
    out[ok] = ((r - 0.5) / float(n_ok) - 0.5).astype(np.float32)
    return out


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    if int(ok.sum()) < 10:
        return float("nan")
    aa = a[ok].astype(np.float64)
    bb = b[ok].astype(np.float64)
    sa = float(aa.std())
    sb = float(bb.std())
    if sa <= 1e-12 or sb <= 1e-12:
        return float("nan")
    return float(np.corrcoef(aa, bb)[0, 1])


def _load_unified_returns_and_pos250(
    panel: DensePanel,
) -> tuple[
    np.ndarray,        # r_dm_all: float32 [S, T_all] market-demeaned 1-day adj return
    np.ndarray,        # ret5_dm_panel: float32 [S, T_panel] market-demeaned 5-day adj return
    np.ndarray,        # pos250_panel: float32 [S, T_panel] composite POS_250 (warmed up from 2018-2019)
    np.ndarray,        # quality_panel: bool [S, T_panel] exact day-t quality mask (bars>=200 & amount>0)
    np.ndarray,        # sw_id_panel: int32 [S, T_panel] PIT SW-L1 code id (0 = NULL)
    np.ndarray,        # size_grp_panel: int8 [S, T_panel] size_group (0..2, -1 if missing)
    int,               # warmup_offset (panel day_id d maps to unified index d + warmup_offset)
    dict[str, Any],    # audit metadata
]:
    """Load strictly `<= 2024-12-31` warmed-up daily adjusted prices, returns, POS_250, PIT SW-L1, and size_group."""
    assert_safe_dates(panel.max_date, MAX_ALLOWED_DATE, "DensePanel")
    s_cnt, t_pan = panel.n_symbols, panel.n_days
    sym_map_df = pl.DataFrame({"symbol": panel.symbols, "sym_idx": np.arange(s_cnt, dtype=np.int32)})

    # 1. Warm-up data from daily_ext_2011_2019.parquet (strictly <= 2019-12-31)
    ext_df = (
        pl.scan_parquet(EXT_PATH)
        .filter((pl.col("date") >= pl.lit(WARMUP_START_DATE)) & (pl.col("date") <= pl.lit(dt.date(2019, 12, 31))))
        .select(
            "symbol",
            "date",
            "open",
            "high",
            "low",
            "close",
            "amount",
            "adj_factor",
            "factor_known",
            "is_tradable",
            "suspect_action_v2",
        )
        .collect(engine="streaming")
    )
    assert_safe_dates(ext_df["date"].max(), dt.date(2019, 12, 31), "daily_ext_warmup")
    ext_dates = sorted(ext_df["date"].unique().to_list())
    n_warm = len(ext_dates)
    assert n_warm >= 260, f"Warm-up too short: {n_warm} trading days"
    assert ext_dates[-1] < panel.dates[0], f"Warm-up overlap with panel: {ext_dates[-1]} >= {panel.dates[0]}"

    ext_date_df = pl.DataFrame({"date": ext_dates, "u_idx": np.arange(n_warm, dtype=np.int32)})
    ext_df = ext_df.join(sym_map_df, on="symbol", how="inner").join(ext_date_df, on="date", how="inner")

    t_all = n_warm + t_pan
    adj_high_all = np.zeros((s_cnt, t_all), dtype=np.float32)
    adj_low_all = np.zeros((s_cnt, t_all), dtype=np.float32)
    adj_close_all = np.zeros((s_cnt, t_all), dtype=np.float32)
    valid_all = np.zeros((s_cnt, t_all), dtype=bool)
    suspect_all = np.zeros((s_cnt, t_all), dtype=bool)

    si_e = ext_df["sym_idx"].to_numpy()
    ui_e = ext_df["u_idx"].to_numpy()
    h_e = ext_df["high"].to_numpy().astype(np.float64)
    l_e = ext_df["low"].to_numpy().astype(np.float64)
    c_e = ext_df["close"].to_numpy().astype(np.float64)
    amt_e = ext_df["amount"].to_numpy().astype(np.float64)
    fac_e = ext_df["adj_factor"].to_numpy().astype(np.float64)
    fk_e = ext_df["factor_known"].to_numpy().astype(bool)
    tr_e = ext_df["is_tradable"].to_numpy().astype(bool)
    sus_e = ext_df["suspect_action_v2"].to_numpy().astype(bool)

    suspect_all[si_e[sus_e], ui_e[sus_e]] = True
    ok_e = (
        tr_e
        & fk_e
        & (~sus_e)
        & (amt_e > 0.0)
        & (l_e > 0.0)
        & (h_e >= l_e)
        & (c_e > 0.0)
        & (fac_e > 0.0)
        & np.isfinite(h_e)
        & np.isfinite(l_e)
        & np.isfinite(c_e)
        & np.isfinite(amt_e)
        & np.isfinite(fac_e)
    )
    si_ok = si_e[ok_e]
    ui_ok = ui_e[ok_e]
    adj_high_all[si_ok, ui_ok] = (h_e[ok_e] * fac_e[ok_e]).astype(np.float32)
    adj_low_all[si_ok, ui_ok] = (l_e[ok_e] * fac_e[ok_e]).astype(np.float32)
    adj_close_all[si_ok, ui_ok] = (c_e[ok_e] * fac_e[ok_e]).astype(np.float32)
    valid_all[si_ok, ui_ok] = True
    del ext_df
    gc.collect()

    # Copy 2020-2024 DensePanel slices seamlessly into [:, n_warm:]
    adj_high_all[:, n_warm:] = panel.adj_high
    adj_low_all[:, n_warm:] = panel.adj_low
    adj_close_all[:, n_warm:] = panel.adj_close
    valid_all[:, n_warm:] = panel.valid
    suspect_all[:, n_warm:] = panel.suspect

    # 2. Strictly consecutive single-day adjusted return (NEVER bridges halts or suspect days)
    r1_all = np.full((s_cnt, t_all), np.nan, dtype=np.float32)
    prev_ok = valid_all[:, :-1] & valid_all[:, 1:] & (adj_close_all[:, :-1] > 0.0)
    r1_slice = np.full((s_cnt, t_all - 1), np.nan, dtype=np.float32)
    r1_slice[prev_ok] = (
        adj_close_all[:, 1:][prev_ok].astype(np.float64) / adj_close_all[:, :-1][prev_ok].astype(np.float64) - 1.0
    ).astype(np.float32)
    r1_all[:, 1:] = r1_slice
    del r1_slice

    # Market-demeaned 1-day return on every unified day u
    r_dm_all = np.full((s_cnt, t_all), np.nan, dtype=np.float32)
    for u in range(1, t_all):
        col = r1_all[:, u]
        fin = np.isfinite(col)
        if int(fin.sum()) >= 10:
            mu = float(col[fin].astype(np.float64).mean())
            r_dm_all[fin, u] = (col[fin].astype(np.float64) - mu).astype(np.float32)
    del r1_all

    # 3. 5-day adjusted return on panel days (strictly causal <= t, zero suspect in [t-5, t], no interpolation)
    cs_sus = np.cumsum(suspect_all.astype(np.int32), axis=1)
    ret5_raw_panel = np.full((s_cnt, t_pan), np.nan, dtype=np.float32)
    for d in range(t_pan):
        u = n_warm + d
        sus_win = cs_sus[:, u] - (cs_sus[:, u - 6] if u >= 6 else 0)
        ok5 = valid_all[:, u] & valid_all[:, u - 5] & (adj_close_all[:, u - 5] > 0.0) & (sus_win == 0)
        ret5_raw_panel[ok5, d] = (
            adj_close_all[ok5, u].astype(np.float64) / adj_close_all[ok5, u - 5].astype(np.float64) - 1.0
        ).astype(np.float32)

    # 4. Warmed-up POS_250 composite on panel days (strictly causal [u-249, u])
    w250 = 250
    min_250 = int(math.ceil(MIN_VALID_FRAC * w250 - 1e-12))
    cs_val = np.cumsum(valid_all.astype(np.int32), axis=1)
    win_cnt_250 = cs_val.copy()
    win_sus_250 = cs_sus.copy()
    win_cnt_250[:, w250:] = cs_val[:, w250:] - cs_val[:, :-w250]
    win_sus_250[:, w250:] = cs_sus[:, w250:] - cs_sus[:, :-w250]
    win_ok_250 = valid_all & (win_cnt_250 >= min_250) & (win_sus_250 == 0)

    hi_t = torch.from_numpy(np.where(valid_all, adj_high_all, -np.inf).astype(np.float32)).unsqueeze(1)
    lo_t = torch.from_numpy(np.where(valid_all, -adj_low_all, -np.inf).astype(np.float32)).unsqueeze(1)
    max_h = F.max_pool1d(F.pad(hi_t, (w250 - 1, 0), value=-float("inf")), kernel_size=w250, stride=1).squeeze(1).numpy()
    min_l = (-F.max_pool1d(F.pad(lo_t, (w250 - 1, 0), value=-float("inf")), kernel_size=w250, stride=1).squeeze(1)).numpy()
    ma_250 = compute_causal_ma(adj_close_all, valid_all, w250)
    del hi_t, lo_t

    # Slice strictly to panel days [:, n_warm:]
    ok250_p = win_ok_250[:, n_warm:]
    c_p = adj_close_all[:, n_warm:]
    mh_p = max_h[:, n_warm:]
    ml_p = min_l[:, n_warm:]
    ma_p = ma_250[:, n_warm:]
    span_p = mh_p - ml_p

    pr250 = np.full((s_cnt, t_pan), np.nan, dtype=np.float32)
    ph250 = np.full((s_cnt, t_pan), np.nan, dtype=np.float32)
    pm250 = np.full((s_cnt, t_pan), np.nan, dtype=np.float32)
    ok_r = ok250_p & np.isfinite(span_p) & (span_p > 1e-12)
    ok_h = ok250_p & np.isfinite(mh_p) & (mh_p > 0.0)
    ok_m = ok250_p & np.isfinite(ma_p) & (ma_p > 0.0)
    pr250[ok_r] = ((c_p[ok_r] - ml_p[ok_r]) / span_p[ok_r]).astype(np.float32)
    ph250[ok_h] = (c_p[ok_h] / mh_p[ok_h] - 1.0).astype(np.float32)
    pm250[ok_m] = (c_p[ok_m] / ma_p[ok_m] - 1.0).astype(np.float32)

    del adj_high_all, adj_low_all, adj_close_all, valid_all, suspect_all, max_h, min_l, ma_250
    gc.collect()

    # 5. Load day-t quality mask (`bars >= 200 & amount > 0`), size_group, and PIT SW-L1 from panel.parquet
    pan_meta = (
        public_scan(PANEL_PATH)
        .filter((pl.col("date") >= pl.lit(PANEL_START_DATE)) & (pl.col("date") <= pl.lit(MAX_ALLOWED_DATE)))
        .select("symbol", "date", "day_id", "bars", "amount", "size_group")
        .collect(engine="streaming")
        .sort(["symbol", "date"])
    )
    assert_safe_dates(pan_meta["date"].max(), MAX_ALLOWED_DATE, "panel_meta")
    # Defensive check: zero B-shares
    b_cnt = pan_meta.filter(
        (pl.col("symbol").str.starts_with("200") & pl.col("symbol").str.ends_with("XSHE"))
        | (pl.col("symbol").str.starts_with("900") & pl.col("symbol").str.ends_with("XSHG"))
    ).height
    assert b_cnt == 0, f"Found {b_cnt} B-share rows!"

    sw_df = attach_sw_l1_pit(pan_meta.select("symbol", "date"), parquet_path=SW_PIT_PATH)
    assert pan_meta["symbol"].equals(sw_df["symbol"]) and pan_meta["date"].equals(sw_df["date"])
    sw_codes = sorted(sw_df["sw_l1"].drop_nulls().unique().to_list())
    sw_to_id = {c: idx + 1 for idx, c in enumerate(sw_codes)}
    sw_id_col = sw_df["sw_l1"].replace_strict(sw_to_id, default=0, return_dtype=pl.Int32).to_numpy()
    del sw_df

    pan_meta = pan_meta.join(sym_map_df, on="symbol", how="left")
    si_p = pan_meta["sym_idx"].to_numpy()
    di_p = pan_meta["day_id"].to_numpy()
    qual_p = (pan_meta["bars"].to_numpy() >= 200) & (pan_meta["amount"].to_numpy() > 0.0)
    sg_p = pan_meta["size_group"].fill_null(-1).to_numpy().astype(np.int8)

    quality_panel = np.zeros((s_cnt, t_pan), dtype=bool)
    sw_id_panel = np.zeros((s_cnt, t_pan), dtype=np.int32)
    size_grp_panel = np.full((s_cnt, t_pan), -1, dtype=np.int8)

    quality_panel[si_p, di_p] = qual_p
    sw_id_panel[si_p, di_p] = sw_id_col
    size_grp_panel[si_p, di_p] = sg_p
    del pan_meta
    gc.collect()

    # 6. Demean ret5 across day-t quality stocks & form POS_250 composite across day-t quality stocks
    ret5_dm_panel = np.full((s_cnt, t_pan), np.nan, dtype=np.float32)
    pos250_panel = np.full((s_cnt, t_pan), np.nan, dtype=np.float32)

    for d in range(t_pan):
        q_idx = np.flatnonzero(quality_panel[:, d])
        if len(q_idx) < 10:
            continue
        r5 = ret5_raw_panel[q_idx, d]
        fin5 = np.isfinite(r5)
        if int(fin5.sum()) >= 10:
            mu5 = float(r5[fin5].astype(np.float64).mean())
            ret5_dm_panel[q_idx[fin5], d] = (r5[fin5].astype(np.float64) - mu5).astype(np.float32)

        # POS_250 composite = equal-weight mean of within-day ranks of (pos_range_250, pos_high_250, pos_ma_250)
        rk_r = rank_day(pr250[q_idx, d])
        rk_h = rank_day(ph250[q_idx, d])
        rk_m = rank_day(pm250[q_idx, d])
        stk = np.vstack([rk_r, rk_h, rk_m])  # [3, N_q]
        fin_cnt = np.isfinite(stk).sum(axis=0)
        ok_pos = fin_cnt == 3
        if np.any(ok_pos):
            pos250_panel[q_idx[ok_pos], d] = np.mean(stk[:, ok_pos], axis=0).astype(np.float32)

    del ret5_raw_panel, pr250, ph250, pm250
    gc.collect()

    audit = dict(
        warmup_start=str(ext_dates[0]),
        warmup_end=str(ext_dates[-1]),
        warmup_days=int(n_warm),
        panel_days=int(t_pan),
        n_symbols=int(s_cnt),
        n_sw_codes=int(len(sw_codes)),
        w5_formula="uncentered cosine co-move score: sum(r_i*r_j)/sqrt(sum(r_i^2)*sum(r_j^2)) over common valid days in [t-5,t-1], |O_ij|>=4",
        w20_w60_formula="overlap-aware pairwise Pearson correlation over common valid days in [t-W,t-1], |O_ij|>=ceil(0.67*W)",
        pos250_formula="equal-weight mean of within-day mid-ranks of (pos_range_250, pos_high_250, pos_ma_250) warmed up from 2018-2019",
    )
    return r_dm_all, ret5_dm_panel, pos250_panel, quality_panel, sw_id_panel, size_grp_panel, n_warm, audit


def build_all_stage1_features(
    panel: DensePanel,
    cache_path: Path = FEAT_CACHE_PATH,
    diag_path: Path = DIAG_CACHE_PATH,
    force_rebuild: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Build or load all Stage 1 dense `[S, T]` feature matrices (`GRAPH_CS` for k in {10,20,40}, `IND_CS`, `PLACEBO`)."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    expected_keys: list[str] = []
    for k in K_GRID:
        expected_keys.extend(graph_feature_names(k, SPEEDS))
    expected_keys.extend(ind_feature_names())
    expected_keys.extend(placebo_feature_names(PRIMARY_K, SPEEDS))

    if (not force_rebuild) and cache_path.exists() and diag_path.exists():
        npz = np.load(cache_path)
        if all(k in npz.files for k in expected_keys):
            feats = {k: npz[k].astype(np.float32, copy=False) for k in expected_keys}
            diag = json.loads(diag_path.read_text(encoding="utf-8"))
            print(
                f"[V12-FEAT] Loaded cached {len(feats)} Stage 1 feature arrays from {cache_path.name} "
                f"(RSS={check_rss('after_cache_load'):.2f} GiB)",
                flush=True,
            )
            return feats, diag

    t0 = time.perf_counter()
    torch.set_num_threads(LGBM_THREADS)
    (
        r_dm_all,
        ret5_dm_panel,
        pos250_panel,
        quality_panel,
        sw_id_panel,
        size_grp_panel,
        n_warm,
        audit,
    ) = _load_unified_returns_and_pos250(panel)
    check_rss("after_unified_load")

    s_cnt, t_pan = panel.n_symbols, panel.n_days
    k_max = max(K_GRID)
    feats: dict[str, np.ndarray] = {name: np.full((s_cnt, t_pan), np.nan, dtype=np.float32) for name in expected_keys}

    # Diagnostic accumulators (pooled over validation years 2022-2024 and all 2020-2024)
    graph_stats_acc: dict[str, dict[str, list[float]]] = {}
    for w in SPEEDS:
        for k in K_GRID:
            graph_stats_acc[f"graph_k{k}_w{w}"] = {
                "valid_edge_frac": [],
                "same_sw_l1_frac": [],
                "same_sg_frac": [],
                "indeg_p90": [],
                "indeg_p99": [],
                "indeg_max": [],
                "zero_indeg_frac": [],
                "median_top1_score": [],
                "median_topk_score": [],
            }
    graph_stats_acc[f"placebo_k{PRIMARY_K}"] = {
        "valid_edge_frac": [],
        "same_sw_l1_frac": [],
        "same_sg_frac": [],
        "indeg_p90": [],
        "indeg_p99": [],
        "indeg_max": [],
        "zero_indeg_frac": [],
    }

    # Feature correlation accumulators on validation days (2022-2024)
    val_corr_acc: dict[str, list[float]] = {}

    def _acc_corr(key: str, val: float) -> None:
        if np.isfinite(val):
            val_corr_acc.setdefault(key, []).append(val)

    def _record_graph_diag(
        tag: str,
        nbr_idx: np.ndarray,
        sw_q: np.ndarray,
        sg_q: np.ndarray,
        nbr_score: np.ndarray | None = None,
    ) -> None:
        n_q = len(sw_q)
        has_e = nbr_idx >= 0
        acc = graph_stats_acc[tag]
        acc["valid_edge_frac"].append(float(has_e.mean()))
        if np.any(has_e):
            src_idx = np.broadcast_to(np.arange(n_q, dtype=np.int32)[:, None], nbr_idx.shape)[has_e]
            dst_idx = nbr_idx[has_e].astype(np.int32)
            # same_sw_l1 excluding NULL sw_l1 (0)
            both_sw = (sw_q[src_idx] > 0) & (sw_q[dst_idx] > 0)
            if np.any(both_sw):
                acc["same_sw_l1_frac"].append(float((sw_q[src_idx[both_sw]] == sw_q[dst_idx[both_sw]]).mean()))
            both_sg = (sg_q[src_idx] >= 0) & (sg_q[dst_idx] >= 0)
            if np.any(both_sg):
                acc["same_sg_frac"].append(float((sg_q[src_idx[both_sg]] == sg_q[dst_idx[both_sg]]).mean()))
            indeg = np.bincount(dst_idx, minlength=n_q)
            acc["indeg_p90"].append(float(np.percentile(indeg, 90)))
            acc["indeg_p99"].append(float(np.percentile(indeg, 99)))
            acc["indeg_max"].append(float(indeg.max()))
            acc["zero_indeg_frac"].append(float((indeg == 0).mean()))
            if nbr_score is not None:
                v0 = has_e[:, 0]
                vk = has_e[:, -1]
                if np.any(v0):
                    acc["median_top1_score"].append(float(np.median(nbr_score[v0, 0])))
                if np.any(vk):
                    acc["median_topk_score"].append(float(np.median(nbr_score[vk, -1])))

    print(
        f"[V12-FEAT] Building dynamic causal graphs (W={SPEEDS}, k={K_GRID}) + IND_CS + PLACEBO "
        f"over {t_pan} trading days (warmup={n_warm}d)...",
        flush=True,
    )

    with torch.no_grad():
        for d in range(t_pan):
            q_idx = np.flatnonzero(quality_panel[:, d])
            n_q = len(q_idx)
            if n_q < 20:
                continue

            u = n_warm + d
            is_val_day = panel.dates[d].year >= 2022

            own_r1 = r_dm_all[q_idx, u].astype(np.float64)
            own_r5 = ret5_dm_panel[q_idx, d].astype(np.float64)
            own_p250 = pos250_panel[q_idx, d].astype(np.float64)
            sw_q = sw_id_panel[q_idx, d]
            sg_q = size_grp_panel[q_idx, d]

            # 1. Leave-one-out SW-L1 industry means (for IND_CS and for GRAPH_CS/PLACEBO residualisation)
            ind_r1 = compute_leave_one_out_group_means(own_r1, sw_q)
            ind_r5 = compute_leave_one_out_group_means(own_r5, sw_q)
            ind_p250 = compute_leave_one_out_group_means(own_p250, sw_q)

            ind_cs_r1 = rank_day(residualise_day_ols(ind_r1, [own_r1, own_r5]))
            ind_cs_r5 = rank_day(residualise_day_ols(ind_r5, [own_r1, own_r5]))
            ind_cs_p250 = rank_day(residualise_day_ols(ind_p250, [own_p250, own_r1, own_r5]))

            feats["ind_cs_ret1"][q_idx, d] = ind_cs_r1
            feats["ind_cs_ret5"][q_idx, d] = ind_cs_r5
            feats["ind_cs_pos250"][q_idx, d] = ind_cs_p250

            # 2. Dynamic market-demeaned co-movement graphs for W in {5, 20, 60}
            for w in SPEEDS:
                # STRICT CAUSALITY: window slice is [u - w, u) == [u - w, u - 1], NEVER reads day u!
                win_ret = r_dm_all[q_idx, u - w : u]
                nbr_idx_max, nbr_score_max = compute_day_topk_for_speed(win_ret, window=w, top_k=k_max)

                for k in K_GRID:
                    nb_i = nbr_idx_max[:, :k]
                    nb_s = nbr_score_max[:, :k]
                    if is_val_day:
                        _record_graph_diag(f"graph_k{k}_w{w}", nb_i, sw_q, sg_q, nb_s)

                    raw_nb_r1 = compute_neighbour_mean(own_r1, nb_i)
                    raw_nb_r5 = compute_neighbour_mean(own_r5, nb_i)
                    raw_nb_p250 = compute_neighbour_mean(own_p250, nb_i)

                    res_r1 = residualise_day_ols(raw_nb_r1, [own_r1, own_r5, ind_r1])
                    res_r5 = residualise_day_ols(raw_nb_r5, [own_r1, own_r5, ind_r5])
                    res_p250 = residualise_day_ols(raw_nb_p250, [own_p250, own_r1, own_r5, ind_p250])

                    rk_r1 = rank_day(res_r1)
                    rk_r5 = rank_day(res_r5)
                    rk_p250 = rank_day(res_p250)

                    feats[f"graph_k{k}_w{w}_ret1"][q_idx, d] = rk_r1
                    feats[f"graph_k{k}_w{w}_ret5"][q_idx, d] = rk_r5
                    feats[f"graph_k{k}_w{w}_pos250"][q_idx, d] = rk_p250

                    if is_val_day and k == PRIMARY_K:
                        _acc_corr(f"raw_nb_w{w}_ret1__own_ret1", _safe_corr(raw_nb_r1, own_r1))
                        _acc_corr(f"raw_nb_w{w}_ret1__sw_ret1", _safe_corr(raw_nb_r1, ind_r1))
                        _acc_corr(f"raw_nb_w{w}_ret5__own_ret5", _safe_corr(raw_nb_r5, own_r5))
                        _acc_corr(f"raw_nb_w{w}_ret5__sw_ret5", _safe_corr(raw_nb_r5, ind_r5))
                        _acc_corr(f"raw_nb_w{w}_pos250__own_pos250", _safe_corr(raw_nb_p250, own_p250))
                        _acc_corr(f"raw_nb_w{w}_pos250__sw_pos250", _safe_corr(raw_nb_p250, ind_p250))

                        _acc_corr(f"graph_cs_w{w}_ret1__own_ret1", _safe_corr(rk_r1, own_r1))
                        _acc_corr(f"graph_cs_w{w}_ret1__own_ret5", _safe_corr(rk_r1, own_r5))
                        _acc_corr(f"graph_cs_w{w}_ret1__sw_ret1", _safe_corr(rk_r1, ind_r1))
                        _acc_corr(f"graph_cs_w{w}_ret1__ind_cs_ret1", _safe_corr(rk_r1, ind_cs_r1))
                        _acc_corr(f"graph_cs_w{w}_ret5__own_ret5", _safe_corr(rk_r5, own_r5))
                        _acc_corr(f"graph_cs_w{w}_ret5__sw_ret5", _safe_corr(rk_r5, ind_r5))
                        _acc_corr(f"graph_cs_w{w}_pos250__own_pos250", _safe_corr(rk_p250, own_p250))
                        _acc_corr(f"graph_cs_w{w}_pos250__sw_pos250", _safe_corr(rk_p250, ind_p250))

            # 3. Placebo graph (k=20, 3 independent daily draws inside SW-L1 x size_group, fixed seeds)
            for slot_idx, w in enumerate(SPEEDS):
                rng = np.random.default_rng(SEED + 100003 * (slot_idx + 1) + int(d))
                pl_i = sample_placebo_neighbours_day(sw_q, sg_q, top_k=PRIMARY_K, rng=rng)
                if is_val_day and slot_idx == 0:
                    _record_graph_diag(f"placebo_k{PRIMARY_K}", pl_i, sw_q, sg_q, None)

                pl_r1 = compute_neighbour_mean(own_r1, pl_i)
                pl_r5 = compute_neighbour_mean(own_r5, pl_i)
                pl_p250 = compute_neighbour_mean(own_p250, pl_i)

                feats[f"placebo_k{PRIMARY_K}_w{w}_ret1"][q_idx, d] = rank_day(
                    residualise_day_ols(pl_r1, [own_r1, own_r5, ind_r1])
                )
                feats[f"placebo_k{PRIMARY_K}_w{w}_ret5"][q_idx, d] = rank_day(
                    residualise_day_ols(pl_r5, [own_r1, own_r5, ind_r5])
                )
                feats[f"placebo_k{PRIMARY_K}_w{w}_pos250"][q_idx, d] = rank_day(
                    residualise_day_ols(pl_p250, [own_p250, own_r1, own_r5, ind_p250])
                )

            if (d + 1) % 200 == 0 or (d + 1) == t_pan:
                rss = check_rss(f"day_{d+1}")
                elapsed = time.perf_counter() - t0
                rate = elapsed / (d + 1)
                eta = rate * (t_pan - d - 1)
                print(
                    f"[V12-FEAT] day {d+1:4d}/{t_pan} ({panel.dates[d]}) "
                    f"elapsed={elapsed:5.1f}s eta={eta:5.1f}s RSS={rss:.2f} GiB",
                    flush=True,
                )

    del r_dm_all, ret5_dm_panel, pos250_panel, quality_panel, sw_id_panel, size_grp_panel
    gc.collect()

    # Summarize diagnostics
    graph_summary: dict[str, dict[str, float]] = {}
    for tag, d_acc in graph_stats_acc.items():
        graph_summary[tag] = {
            k: float(np.mean(v)) if v else float("nan")
            for k, v in d_acc.items()
        }
    corr_summary = {k: float(np.mean(v)) if v else float("nan") for k, v in sorted(val_corr_acc.items())}

    diag = dict(
        audit=audit,
        build_seconds=round(time.perf_counter() - t0, 2),
        peak_rss_gib=round(check_rss("after_graph_build"), 3),
        graph_structure_val_2022_2024=graph_summary,
        feature_correlations_val_2022_2024=corr_summary,
    )

    np.savez(cache_path, **feats)
    diag_path.write_text(json.dumps(diag, indent=2), encoding="utf-8")
    print(
        f"[V12-FEAT] Saved {len(feats)} features to {cache_path} in {diag['build_seconds']:.1f}s "
        f"(RSS={diag['peak_rss_gib']:.2f} GiB)",
        flush=True,
    )
    return feats, diag
