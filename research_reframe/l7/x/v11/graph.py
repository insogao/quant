"""Strictly causal trailing 60-day return co-movement graph builder for L7 Module X v1.1.

Guarantees:
- For any trading day t, correlations use ONLY daily returns from days strictly <= t - 1:
  window `[max(0, t - window), t - 1]`. Day t returns and all future days > t are NEVER read.
- Exact overlap-aware pairwise Pearson correlation (handles suspended/missing days accurately
  via centered window sums in float32, requiring >= `min_periods` overlapping valid days).
- Self edges (`i == j`) are strictly excluded from top-k neighbours.
- When loaded from `panel.parquet`, hard-asserts `max_date <= limit_date <= 2024-12-31`
  and never reads any row dated >= 2025-01-01 or >= 2026-10-01.
"""
from __future__ import annotations

import datetime as dt
import time
from typing import Any

import numpy as np
import polars as pl
import torch

from ....l4.access import public_scan
from ..data import assert_date_boundary
from .config import GRAPH_MIN_PERIODS, GRAPH_TOP_K, GRAPH_WINDOW_DAYS, MAX_ALLOWED_DATE, PANEL_PATH


def load_causal_return_matrix(
    symbols: list[str],
    n_days: int,
    max_date: dt.date = MAX_ALLOWED_DATE,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Load dense `[S, T]` daily `ret1` matrix from `panel.parquet` strictly `<= max_date`.

    Only rows with finite `ret1` and `amount > 0` are populated; all other entries are NaN.
    """
    assert_date_boundary(None, max_date)
    df = (
        public_scan(PANEL_PATH)
        .filter(pl.col("date") <= pl.lit(max_date))
        .select("symbol", "date", "day_id", "ret1", "amount")
        .collect(engine="streaming")
    )
    obs_max = df["date"].max()
    assert_date_boundary(obs_max, max_date)

    s_cnt = len(symbols)
    sym_map = pl.DataFrame({"symbol": symbols, "sym_idx": np.arange(s_cnt, dtype=np.int32)})
    df = df.join(sym_map, on="symbol", how="inner")

    si = df["sym_idx"].to_numpy()
    di = df["day_id"].to_numpy()
    ret = df["ret1"].to_numpy().astype(np.float32, copy=False)
    amt = df["amount"].to_numpy().astype(np.float32, copy=False)

    ok = np.isfinite(ret) & (amt > 0.0) & (di >= 0) & (di < n_days)
    ret_mat = np.full((s_cnt, n_days), np.nan, dtype=np.float32)
    ret_mat[si[ok], di[ok]] = ret[ok]

    meta = dict(
        max_date_read=str(obs_max),
        n_symbols=s_cnt,
        n_days=n_days,
        n_valid_entries=int(ok.sum()),
    )
    return ret_mat, meta


def compute_day_topk_corr_torch(
    ret_window: torch.Tensor,  # [N_t, W] float32, NaN for missing
    top_k: int = GRAPH_TOP_K,
    min_periods: int = GRAPH_MIN_PERIODS,
    eps: float = 1e-10,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact overlap-aware pairwise Pearson correlation and extract top-k neighbours.

    Args:
        ret_window: `[N_t, W]` float32 tensor of returns strictly from days `<= t - 1`.
        top_k: number of highest-correlation neighbours per stock (excluding self).
        min_periods: minimum overlapping valid days required for a valid edge.

    Returns:
        nbr_idx: `[N_t, top_k]` int16 local indices (`-1` where fewer than `top_k` valid edges exist).
        nbr_corr: `[N_t, top_k]` float16 Pearson correlations in `[-1, 1]` (`0.0` where invalid).
    """
    n_t, w_len = ret_window.shape
    device = ret_window.device

    if n_t <= 1 or w_len < min_periods:
        return (
            torch.full((n_t, top_k), -1, dtype=torch.int16, device=device),
            torch.zeros((n_t, top_k), dtype=torch.float16, device=device),
        )

    valid = torch.isfinite(ret_window)
    m = valid.to(torch.float32)  # [N_t, W]
    x_raw = torch.where(valid, ret_window.to(torch.float32), torch.zeros_like(m))

    # Center each stock by its own valid window mean before squaring to prevent cancellation.
    # Mathematically invariant for Pearson correlation over any overlap subset O_{ij}.
    cnt_i = m.sum(dim=1, keepdim=True)
    mu_i = x_raw.sum(dim=1, keepdim=True) / cnt_i.clamp(min=1.0)
    x = torch.where(valid, x_raw - mu_i, torch.zeros_like(m))

    n_ij = m @ m.T  # [N_t, N_t]
    sx = x @ m.T    # sum_{u in O_ij} x_{i,u}
    sy = sx.T       # sum_{u in O_ij} x_{j,u}
    sxy = x @ x.T
    sx2 = (x * x) @ m.T
    sy2 = sx2.T

    n_safe = n_ij.clamp(min=1.0)
    cov = sxy - (sx * sy) / n_safe
    vx = (sx2 - (sx * sx) / n_safe).clamp(min=0.0)
    vy = (sy2 - (sy * sy) / n_safe).clamp(min=0.0)

    denom = torch.sqrt(vx * vy)
    ok_pair = (n_ij >= float(min_periods)) & (vx > eps) & (vy > eps) & (denom > eps)
    corr = torch.where(ok_pair, (cov / denom.clamp(min=eps)).clamp(-1.0, 1.0), torch.full_like(cov, -2.0))
    corr.fill_diagonal_(-2.0)

    k_eff = min(top_k, max(n_t - 1, 0))
    if k_eff == 0:
        return (
            torch.full((n_t, top_k), -1, dtype=torch.int16, device=device),
            torch.zeros((n_t, top_k), dtype=torch.float16, device=device),
        )

    top_vals, top_idx = torch.topk(corr, k=k_eff, dim=1, largest=True, sorted=True)
    valid_edge = top_vals > -1.5

    nbr_idx = torch.full((n_t, top_k), -1, dtype=torch.int16, device=device)
    nbr_corr = torch.zeros((n_t, top_k), dtype=torch.float16, device=device)
    nbr_idx[:, :k_eff] = torch.where(valid_edge, top_idx.to(torch.int16), torch.full_like(top_idx, -1, dtype=torch.int16))
    nbr_corr[:, :k_eff] = torch.where(valid_edge, top_vals.to(torch.float16), torch.zeros_like(top_vals, dtype=torch.float16))
    return nbr_idx, nbr_corr


def build_causal_comovement_graph(
    ret_mat: np.ndarray,       # float32 [S, T] daily returns (NaN where missing/inactive)
    day_ids: np.ndarray,       # int32 [D] day_id for each day slot in dataset
    day_ptr: np.ndarray,       # int64 [D+1] contiguous stock slices
    sym_idx: np.ndarray,       # int32 [M] symbol index into ret_mat for each stock-day row
    window: int = GRAPH_WINDOW_DAYS,
    top_k: int = GRAPH_TOP_K,
    min_periods: int = GRAPH_MIN_PERIODS,
    device: torch.device | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Build strictly causal trailing `window`-day top-k co-movement graph for every day in dataset.

    For day slot `k` with calendar index `t = int(day_ids[k])`, strictly reads `ret_mat[:, max(0, t - window) : t]`
    (ONLY days `<= t - 1`, NEVER day `t` or any `> t`).

    Returns:
        nbr_idx: int16 `[M, top_k]` within-day local neighbour indices (`-1` = invalid/missing).
        nbr_corr: float16 `[M, top_k]` trailing Pearson correlation (`0.0` = invalid/missing).
        stats: summary diagnostics dictionary.
    """
    t0 = time.perf_counter()
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    n_days = len(day_ids)
    n_rows = int(day_ptr[-1])
    nbr_idx = np.full((n_rows, top_k), -1, dtype=np.int16)
    nbr_corr = np.zeros((n_rows, top_k), dtype=np.float16)

    top1_corrs: list[float] = []
    topk_corrs: list[float] = []
    valid_edge_fracs: list[float] = []

    with torch.no_grad():
        for k in range(n_days):
            s0, s1 = int(day_ptr[k]), int(day_ptr[k + 1])
            n_k = s1 - s0
            if n_k <= 1:
                continue
            t = int(day_ids[k])
            w_start = max(0, t - window)
            w_end = t  # STRICT EXCLUSION OF DAY t: slice [w_start, t) == [w_start, t - 1]
            if w_end - w_start < min_periods:
                continue

            syms_k = sym_idx[s0:s1]
            win_np = ret_mat[syms_k, w_start:w_end]  # [n_k, W]
            win_t = torch.from_numpy(win_np).to(device=device, dtype=torch.float32, non_blocking=False)
            idx_t, corr_t = compute_day_topk_corr_torch(win_t, top_k=top_k, min_periods=min_periods)

            idx_np = idx_t.cpu().numpy()
            corr_np = corr_t.cpu().numpy()
            nbr_idx[s0:s1] = idx_np
            nbr_corr[s0:s1] = corr_np

            v_mask = idx_np >= 0
            valid_edge_fracs.append(float(v_mask.mean()))
            if np.any(v_mask[:, 0]):
                top1_corrs.append(float(np.median(corr_np[v_mask[:, 0], 0])))
            if np.any(v_mask[:, -1]):
                topk_corrs.append(float(np.median(corr_np[v_mask[:, -1], -1])))

    if device.type == "cuda":
        torch.cuda.empty_cache()

    elapsed = time.perf_counter() - t0
    stats = dict(
        window=window,
        top_k=top_k,
        min_periods=min_periods,
        n_days=n_days,
        n_rows=n_rows,
        mean_valid_edge_frac=float(np.mean(valid_edge_fracs)) if valid_edge_fracs else 0.0,
        median_top1_corr=float(np.median(top1_corrs)) if top1_corrs else float("nan"),
        median_topk_corr=float(np.median(topk_corrs)) if topk_corrs else float("nan"),
        build_seconds=elapsed,
    )
    return nbr_idx, nbr_corr, stats
