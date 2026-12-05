"""Leak-free data loading, per-day standardization, and fold/ES/crossfit splits for L7 Module X.

Strict guarantees:
- NEVER reads any row with date >= 2025-01-01 or >= 2026-10-01 (asserted on every load).
- Excludes B-shares (asserted).
- No interpolation of missing features: NaN -> 0 in x_std + explicit binary missingness mask x_miss.
- Context set on day t = ALL contemporaneous quality stocks (bars >= 200 & amount > 0),
  strictly independent of future label availability.
- Training supervision rows & days matched to C1_POS's exact training subsample
  (even day_id % 2 == 0, deterministic hash up to 1024 eligible stocks/day).
- Internal purged early-stopping split: last 10% of training period, >= 12 trading days purge
  (label_end < es_start_day - 6). Never uses validation years for ES or scaling.
- Per-day rank-Gaussian standardization + training-frozen per-day cross-sectional means/stds
  so market-level information is preserved identically across G0, G1, G1b, G2.
- PIT SW-L1 industry vocabulary frozen on training period; NULL / unseen -> 0 (excluded from
  industry pooling in G1/G2).
"""
from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import datetime as dt
import gc
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch

from ...dataset import CLASSIC, FILTERS, add_filters
from ...l4.access import HOLDOUT_START, public_scan
from ...l4.grid_metrics import execution_mask
from ...l5.e0.features import BASE_74
from ...l5.e0.runner import split_masks_train_valid
from ...l5.e0.sw_pit import attach_sw_l1_pit
from ...l5.img.data import DensePanel, load_dense_panel
from ...l5.img.stage_a_pos import compute_pos_features_dense, pos_feature_names
from ...ranking_v2 import CAP, SEED, cross_rank, sample_rows
from .config import (
    CROSSFIT_BLOCKS,
    CROSSFIT_EMBARGO_DAYS,
    E0_PRED_DIR,
    EMBARGO_DAYS,
    ES_PURGE_DAYS,
    ES_VAL_FRAC,
    MAX_ALLOWED_DATE,
    N_FEATURES,
    PANEL_PATH,
    SEALED_CUTOFF,
    SW_PIT_PATH,
    TEST_START_DATE,
)

FEATURE_NAMES: tuple[str, ...] = tuple(BASE_74) + tuple(pos_feature_names())
assert len(FEATURE_NAMES) == N_FEATURES == 89


def assert_date_boundary(max_date: dt.date | None, limit_date: dt.date) -> None:
    """Hard assertion forbidding any read >= 2025-01-01 or >= 2026-10-01 or > limit_date."""
    if limit_date > MAX_ALLOWED_DATE or limit_date >= TEST_START_DATE or limit_date >= SEALED_CUTOFF or limit_date >= HOLDOUT_START:
        raise ValueError(f"limit_date {limit_date} violates hard pre-test / holdout boundary")
    if max_date is not None:
        if max_date > limit_date or max_date >= TEST_START_DATE or max_date >= SEALED_CUTOFF or max_date >= HOLDOUT_START:
            raise RuntimeError(f"Data boundary violation: observed date {max_date} > limit {limit_date}")


def rank_gaussian_day(x_day: np.ndarray, clip_val: float = 4.0) -> tuple[np.ndarray, np.ndarray]:
    """Exact within-day average-rank Gaussian standardization for a single day `[N, F]`.

    Uses strictly finite values in each column on day t:
    - Computes exact mid-ranks via left/right searchsorted (`0.5 * (lo + hi) / n_valid`).
    - Maps to `Phi^{-1}(u) = erfinv(2u - 1) * sqrt(2)`, clipped to `[-clip_val, clip_val]`.
    - Non-finite entries (or columns with < 2 finite values on day t) are set to 0.0,
      with binary missingness indicator `1` in `x_miss`.

    Returns `(x_std_f16 [N, F], x_miss_u8 [N, F])`.
    """
    n_rows, n_feat = x_day.shape
    finite = np.isfinite(x_day)
    x_miss = (~finite).astype(np.uint8)
    if n_rows == 0:
        return np.zeros((0, n_feat), dtype=np.float16), x_miss

    # Vectorized exact mid-rank in PyTorch on CPU (contiguous [F, N] for searchsorted)
    v = torch.from_numpy(np.where(finite, x_day.astype(np.float32, copy=False), np.inf).T.copy())  # [F, N]
    fin_t = torch.from_numpy(finite.T.copy())  # [F, N]
    n_valid = fin_t.sum(dim=1, keepdim=True)  # [F, 1]

    s, _ = torch.sort(v, dim=1)  # [F, N], +inf at the right end
    lo = torch.searchsorted(s, v, right=False)
    hi = torch.searchsorted(s, v, right=True)

    # Exact uniform quantile u = (avg_rank - 0.5) / n_valid = 0.5 * (lo + hi) / n_valid
    denom = torch.clamp(n_valid.to(torch.float32), min=1.0)
    u = 0.5 * (lo.to(torch.float32) + hi.to(torch.float32)) / denom
    # Guard extreme floating-point edge before erfinv
    eps = 1e-6
    u = torch.clamp(u, min=eps, max=1.0 - eps)
    z = torch.erfinv(2.0 * u - 1.0) * math.sqrt(2.0)
    z = torch.clamp(z, min=-clip_val, max=clip_val)

    valid_col = n_valid >= 2
    ok = fin_t & valid_col
    z = torch.where(ok, z, torch.zeros_like(z))
    x_std = z.T.contiguous().numpy().astype(np.float16)
    return x_std, x_miss


@dataclass
class DayCrossSectionDataset:
    """Compact day-indexed cross-sectional dataset for one fold (`<= 1.6 GiB` RAM).

    Days are stored contiguously in ascending `day_id` order. For day index `k` in `0..n_days-1`,
    its stocks occupy slice `[day_ptr[k], day_ptr[k+1])` across all per-stock arrays.
    All stocks in a day are contemporaneous quality stocks (`bars >= 200 & amount > 0`).
    """

    fold_year: int
    val_year: int
    day_ids: np.ndarray            # int32 [D] sorted ascending
    day_dates: list[dt.date]       # len D
    day_ptr: np.ndarray            # int64 [D+1]
    day_is_train_raw: np.ndarray   # bool  [D] (in tr_raw)
    day_is_train_even: np.ndarray  # bool  [D] (in tr_raw & day_id % 2 == 0)
    day_is_valid: np.ndarray       # bool  [D] (in validation year)
    day_label_end: np.ndarray      # int32 [D] (day_id + 6)
    day_mkt_stats: np.ndarray      # float32 [D, 178] (standardized per-day CS means & stds)

    # Per-stock arrays (length M = day_ptr[-1])
    sym_idx: np.ndarray            # int32   [M] index into DensePanel.symbols
    x_std: np.ndarray              # float16 [M, 89]
    x_miss: np.ndarray             # uint8   [M, 89]
    sw_id: np.ndarray              # int16   [M] (0 = NULL/unseen, 1..K = PIT SW-L1)
    size_id: np.ndarray            # int8    [M] (0 = missing/pad, 1..3 = size_group + 1)
    y_rank: np.ndarray             # float32 [M] (cross_rank(hold_resid5); NaN if ineligible)
    y_raw: np.ndarray              # float32 [M] (hold_resid5; NaN if ineligible)
    eligible: np.ndarray           # bool    [M] (quality & finite hold_resid5)
    c1_pos_loss_mask: np.ndarray   # bool    [M] (exact C1_POS `it` training subsample)
    va_ref_pos: np.ndarray         # int32   [M] (-1 if not in valid_ref, else index 0..N_va-1)

    # Metadata & industry vocabulary
    sw_vocab: dict[str, int]       # code -> 1..K (frozen on training period)
    n_sw_embeddings: int           # K + 1 (including 0 = NULL/unseen)
    n_va_ref_rows: int
    va_keys: pl.DataFrame          # symbol, date, day_id
    va_ex_mask: np.ndarray         # bool [N_va]
    va_truth: np.ndarray           # float32 [N_va]
    day_ew_ret: np.ndarray         # float32 [D] (contemporaneous EW mean ret1 over quality stocks)
    feature_names: tuple[str, ...]
    sw_era_stats: dict[str, Any]
    scaler_stats: dict[str, Any]

    @property
    def n_days(self) -> int:
        return len(self.day_ids)

    @property
    def n_rows(self) -> int:
        return int(self.day_ptr[-1])


def compute_internal_es_split(
    ds: DayCrossSectionDataset,
    allowed_day_mask: np.ndarray | None = None,
    es_frac: float = ES_VAL_FRAC,
    purge_days: int = ES_PURGE_DAYS,
    embargo_days: int = EMBARGO_DAYS,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Split training days into fit days (even C1_POS days) and internal purged ES days (last 10%).

    Strictly internal to training period (never touches validation year):
    - `es_day_indices`: indices into `0..ds.n_days-1` for all `tr_raw` days in the last `es_frac`
      of allowed training days.
    - `fit_day_indices`: indices into `0..ds.n_days-1` for `tr_even` days strictly satisfying
      `day_id <= es_start_day - purge_days - 1` AND `label_end < es_start_day - embargo_days`.
    """
    tr_raw_mask = ds.day_is_train_raw.copy()
    tr_even_mask = ds.day_is_train_even.copy()
    if allowed_day_mask is not None:
        tr_raw_mask &= allowed_day_mask
        tr_even_mask &= allowed_day_mask

    raw_idx = np.flatnonzero(tr_raw_mask)
    if len(raw_idx) == 0:
        raise ValueError("No allowed training days available for internal ES split")

    n_es = max(1, int(round(es_frac * len(raw_idx))))
    es_idx = raw_idx[-n_es:]
    es_start_day = int(ds.day_ids[es_idx[0]])

    # Also require each fit day to have at least one C1_POS supervised stock
    has_sup = np.array(
        [bool(np.any(ds.c1_pos_loss_mask[ds.day_ptr[k] : ds.day_ptr[k + 1]])) for k in range(ds.n_days)],
        dtype=bool,
    )
    fit_mask = (
        tr_even_mask
        & has_sup
        & (ds.day_ids <= (es_start_day - purge_days - 1))
        & (ds.day_label_end < (es_start_day - embargo_days))
    )
    fit_idx = np.flatnonzero(fit_mask)
    if len(fit_idx) == 0 or len(es_idx) == 0:
        raise ValueError(f"Empty internal train/ES split: fit={len(fit_idx)}, es={len(es_idx)}")

    # Double-check zero validation-year contamination
    assert not np.any(ds.day_is_valid[fit_idx]), "Validation day leaked into fit_idx!"
    assert not np.any(ds.day_is_valid[es_idx]), "Validation day leaked into es_idx!"
    assert int(ds.day_ids[fit_idx].max()) <= es_start_day - purge_days - 1
    assert int(ds.day_label_end[fit_idx].max()) < es_start_day - embargo_days

    fit_sup_rows = int(sum(ds.c1_pos_loss_mask[ds.day_ptr[k] : ds.day_ptr[k + 1]].sum() for k in fit_idx))
    es_elig_rows = int(sum(ds.eligible[ds.day_ptr[k] : ds.day_ptr[k + 1]].sum() for k in es_idx))

    info = dict(
        n_allowed_tr_raw_days=int(len(raw_idx)),
        n_fit_days=int(len(fit_idx)),
        n_es_days=int(len(es_idx)),
        es_start_day_id=es_start_day,
        es_start_date=str(ds.day_dates[es_idx[0]]),
        es_end_date=str(ds.day_dates[es_idx[-1]]),
        fit_max_day_id=int(ds.day_ids[fit_idx].max()),
        fit_max_date=str(ds.day_dates[fit_idx[-1]]),
        fit_max_label_end=int(ds.day_label_end[fit_idx].max()),
        purge_gap_days=int(es_start_day - int(ds.day_ids[fit_idx].max())),
        fit_supervised_rows=fit_sup_rows,
        es_eligible_rows=es_elig_rows,
    )
    return fit_idx, es_idx, info


def build_temporal_crossfit_day_blocks(
    ds: DayCrossSectionDataset,
    n_blocks: int = CROSSFIT_BLOCKS,
    embargo_days: int = CROSSFIT_EMBARGO_DAYS,
) -> list[dict[str, Any]]:
    """Partition training days into `n_blocks` contiguous time blocks with `embargo_days` gap.

    For each block `b`:
    - `pred_day_indices`: even training days in block `b` (to receive OOF G2 predictions for C1_POS rows).
    - `allowed_day_mask`: boolean mask over `0..ds.n_days-1` of training days strictly outside
      `[b_start - embargo_days, b_end + embargo_days]`.
    """
    raw_idx = np.flatnonzero(ds.day_is_train_raw)
    raw_day_ids = ds.day_ids[raw_idx]
    day_splits = np.array_split(raw_day_ids, n_blocks)
    blocks: list[dict[str, Any]] = []
    for b, b_days in enumerate(day_splits):
        b_start = int(b_days[0])
        b_end = int(b_days[-1])
        pred_mask = ds.day_is_train_even & (ds.day_ids >= b_start) & (ds.day_ids <= b_end)
        allowed_mask = ds.day_is_train_raw & (
            (ds.day_ids < (b_start - embargo_days)) | (ds.day_ids > (b_end + embargo_days))
        )
        blocks.append(
            dict(
                block_id=b,
                b_start_day_id=b_start,
                b_end_day_id=b_end,
                pred_day_indices=np.flatnonzero(pred_mask),
                allowed_day_mask=allowed_mask,
            )
        )
    return blocks


def _compute_day_market_context(
    raw_by_day_means: np.ndarray,   # float64 [D, 89]
    raw_by_day_stds: np.ndarray,    # float64 [D, 89]
    raw_by_day_valid: np.ndarray,   # bool    [D, 89]
    fit_day_mask: np.ndarray,       # bool    [D]
) -> tuple[np.ndarray, dict[str, Any]]:
    """Standardize per-day CS means & stds (`[D, 178]`) strictly using fit-days statistics."""
    raw_ctx = np.concatenate([raw_by_day_means, raw_by_day_stds], axis=1)  # [D, 178]
    val_ctx = np.concatenate([raw_by_day_valid, raw_by_day_valid], axis=1)  # [D, 178]
    fit_mask_2d = fit_day_mask[:, None] & val_ctx

    d_cnt, c_cnt = raw_ctx.shape
    mu = np.zeros(c_cnt, dtype=np.float64)
    sd = np.ones(c_cnt, dtype=np.float64)
    for j in range(c_cnt):
        ok = fit_mask_2d[:, j] & np.isfinite(raw_ctx[:, j])
        if ok.sum() >= 5:
            vals = raw_ctx[ok, j]
            mu[j] = float(vals.mean())
            s = float(vals.std(ddof=0))
            sd[j] = s if s > 1e-6 else 1.0

    z = np.zeros((d_cnt, c_cnt), dtype=np.float32)
    ok_all = val_ctx & np.isfinite(raw_ctx)
    z_raw = (raw_ctx - mu[None, :]) / sd[None, :]
    z[ok_all] = np.clip(z_raw[ok_all], -5.0, 5.0).astype(np.float32)
    return z, dict(n_fit_days_for_mkt_ctx=int(fit_day_mask.sum()), n_ctx_dims=int(c_cnt))


def build_fold_dataset(
    fold_year: int,
    dense_panel: DensePanel | None = None,
    pos_dense: dict[str, np.ndarray] | None = None,
) -> DayCrossSectionDataset:
    """Build the complete leak-free DayCrossSectionDataset for `fold_year` (validating `fold_year - 1`).

    Reads strictly `date <= (fold_year - 1)-12-31`, builds exact C1_POS 89 features,
    matches C1_POS training rows/days (`it`), aligns validation rows to `fold{f}_valid_ref.parquet`,
    and freezes all scalers & industry vocabularies strictly on the fold's internal fit days.
    """
    max_fold_date = dt.date(fold_year - 1, 12, 31)
    assert_date_boundary(None, max_fold_date)

    # 1. Load POS features (from DensePanel <= MAX_ALLOWED_DATE, filtered to <= max_fold_date below)
    own_panel = False
    if dense_panel is None:
        dense_panel = load_dense_panel(MAX_ALLOWED_DATE)
        own_panel = True
    if pos_dense is None:
        pos_dense = compute_pos_features_dense(dense_panel)
    pos_names = pos_feature_names()

    # 2. Load strictly <= max_fold_date from panel.parquet
    needed_src = list(
        dict.fromkeys(
            [
                "symbol",
                "date",
                "day_id",
                "label_end",
                "bars",
                "amount",
                "open",
                "close",
                "factor",
                "size_group",
                "hold_resid5",
                "ret1",
                "log_amount",
                "rv",
                *CLASSIC,
            ]
        )
    )
    src = (
        public_scan(PANEL_PATH)
        .filter(pl.col("date") <= pl.lit(max_fold_date))
        .select(needed_src)
        .collect(engine="streaming")
        .sort(["symbol", "date"])
    )
    assert_date_boundary(src["date"].max(), max_fold_date)

    # Defensive check: zero B-shares (L7 Ruling 8)
    b_cnt = src.filter(
        (pl.col("symbol").str.starts_with("200") & pl.col("symbol").str.ends_with("XSHE"))
        | (pl.col("symbol").str.starts_with("900") & pl.col("symbol").str.ends_with("XSHG"))
    ).height
    if b_cnt > 0:
        raise RuntimeError(f"Found {b_cnt} B-share rows in panel.parquet!")

    # Attach strictly causal PIT SW-L1 industry
    sw_df = attach_sw_l1_pit(src.select("symbol", "date"), parquet_path=SW_PIT_PATH)
    assert src["symbol"].equals(sw_df["symbol"]) and src["date"].equals(sw_df["date"])
    sw_l1_all = sw_df["sw_l1"].to_list()
    del sw_df

    # 3. Exact C0/C1_POS split masks & training subsample
    tr_raw, va = split_masks_train_valid(src, fold_year, embargo=EMBARGO_DAYS)
    days_all = src["day_id"].to_numpy().astype(np.int32)
    label_ends_all = src["label_end"].to_numpy().astype(np.int32)
    quality_all = (src["bars"].to_numpy() >= 200) & (src["amount"].to_numpy() > 0)
    hashes_all = src.select(pl.struct("date", "symbol").hash(seed=SEED)).to_series().to_numpy()
    raw_y_all = src["hold_resid5"].to_numpy().astype(np.float32)
    rank_y_all = cross_rank(days_all, raw_y_all, quality_all).astype(np.float32)
    eligible_all = quality_all & np.isfinite(raw_y_all)

    tr_even = tr_raw & (days_all % 2 == 0)
    it = sample_rows(days_all, hashes_all, tr_even & eligible_all, cap=CAP)
    iv = np.flatnonzero(va & eligible_all)
    iv = iv[np.argsort(days_all[iv], kind="stable")]

    # Validate exact alignment with frozen C0 valid_ref.parquet
    va_keys = src.select("symbol", "date", "day_id")[iv]
    va_ex_mask = execution_mask(
        va_keys,
        src.select("symbol", "date", "day_id", "open", "close", "factor"),
    )
    va_truth = raw_y_all[iv].copy()
    ref_path = E0_PRED_DIR / f"fold{fold_year}_valid_ref.parquet"
    if ref_path.exists():
        ref = pl.read_parquet(ref_path)
        if not (
            len(ref) == len(va_keys)
            and ref["symbol"].equals(va_keys["symbol"])
            and ref["date"].equals(va_keys["date"])
            and ref["day_id"].equals(va_keys["day_id"])
            and np.array_equal(ref["ex_open_limit"].to_numpy(), va_ex_mask)
        ):
            raise RuntimeError(f"Fold {fold_year} validation keys do not match E0 valid_ref.parquet!")

    # Build lookup masks on all rows of `src`
    n_total = len(src)
    c1_loss_all = np.zeros(n_total, dtype=bool)
    c1_loss_all[it] = True

    va_ref_pos_all = np.full(n_total, -1, dtype=np.int32)
    va_ref_pos_all[iv] = np.arange(len(iv), dtype=np.int32)

    # Keep all contemporaneous quality rows on days in (tr_raw | va)
    tr_raw_day_set = set(np.unique(days_all[tr_raw]).tolist())
    tr_even_day_set = set(np.unique(days_all[tr_even]).tolist())
    va_day_set = set(np.unique(days_all[va]).tolist())
    assert tr_raw_day_set.isdisjoint(va_day_set), "Overlap between training and validation day_ids!"
    kept_day_ids = np.array(sorted(tr_raw_day_set | va_day_set), dtype=np.int32)
    day_id_to_slot = {int(d): i for i, d in enumerate(kept_day_ids)}
    n_days = len(kept_day_ids)

    keep_row = quality_all & np.isin(days_all, kept_day_ids)
    kept_idx = np.flatnonzero(keep_row)
    # Sort kept rows strictly by (day_id, symbol) for contiguous day slices & deterministic order
    # Note: src is already sorted by (symbol, date), so stable argsort on day_id yields (day_id, symbol)!
    order_by_day = np.argsort(days_all[kept_idx], kind="stable")
    kept_idx = kept_idx[order_by_day]

    # Map global row -> position in kept arrays (-1 if excluded)
    kept_pos = np.full(n_total, -1, dtype=np.int32)
    kept_pos[kept_idx] = np.arange(len(kept_idx), dtype=np.int32)
    n_kept = len(kept_idx)

    # Day metadata
    kept_days = days_all[kept_idx]
    day_counts = np.bincount(
        np.fromiter((day_id_to_slot[int(d)] for d in kept_days), dtype=np.int32, count=n_kept),
        minlength=n_days,
    )
    day_ptr = np.zeros(n_days + 1, dtype=np.int64)
    np.cumsum(day_counts, out=day_ptr[1:])

    day_to_date = dict(zip(src["day_id"].to_list(), src["date"].to_list()))
    day_dates = [day_to_date[int(d)] for d in kept_day_ids]
    day_is_train_raw = np.array([int(d) in tr_raw_day_set for d in kept_day_ids], dtype=bool)
    day_is_train_even = np.array([int(d) in tr_even_day_set for d in kept_day_ids], dtype=bool)
    day_is_valid = np.array([int(d) in va_day_set for d in kept_day_ids], dtype=bool)
    day_label_end = kept_day_ids + EMBARGO_DAYS

    # Identify internal fit days (used strictly to freeze robust scaler & SW vocabulary)
    raw_slots = np.flatnonzero(day_is_train_raw)
    n_es = max(1, int(round(ES_VAL_FRAC * len(raw_slots))))
    es_start_day_id = int(kept_day_ids[raw_slots[-n_es]])
    fit_day_mask = (
        day_is_train_even
        & (kept_day_ids <= (es_start_day_id - ES_PURGE_DAYS - 1))
        & (day_label_end < (es_start_day_id - EMBARGO_DAYS))
    )
    assert not np.any(day_is_valid & fit_day_mask)

    # PIT SW-L1 industry vocabulary frozen strictly on training period (tr_raw days)
    tr_sw_codes = sorted({sw_l1_all[i] for i in kept_idx if day_is_train_raw[day_id_to_slot[int(days_all[i])]] and sw_l1_all[i] is not None})
    sw_vocab = {code: idx + 1 for idx, code in enumerate(tr_sw_codes)}
    n_sw_emb = len(sw_vocab) + 1  # 0 reserved for NULL / unseen

    # Compute SW-L1 era diagnostics (pre-2021-07-30 vs post-2021-07-30, L7 Ruling 8)
    sw_kept = [sw_l1_all[i] for i in kept_idx]
    sw_id = np.fromiter((sw_vocab.get(c, 0) if c is not None else 0 for c in sw_kept), dtype=np.int16, count=n_kept)
    sw_era_cutoff = dt.date(2021, 7, 30)
    pre_codes: set[str] = set()
    post_codes: set[str] = set()
    tr_null_cnt = 0
    tr_tot_cnt = 0
    va_null_cnt = 0
    va_unseen_cnt = 0
    va_tot_cnt = 0
    for k in range(n_days):
        s0, s1 = int(day_ptr[k]), int(day_ptr[k + 1])
        d_dt = day_dates[k]
        if day_is_train_raw[k]:
            tr_tot_cnt += s1 - s0
            for j in range(s0, s1):
                c = sw_kept[j]
                if c is None:
                    tr_null_cnt += 1
                elif d_dt < sw_era_cutoff:
                    pre_codes.add(c)
                else:
                    post_codes.add(c)
        elif day_is_valid[k]:
            va_tot_cnt += s1 - s0
            for j in range(s0, s1):
                c = sw_kept[j]
                if c is None:
                    va_null_cnt += 1
                elif c not in sw_vocab:
                    va_unseen_cnt += 1
    sw_era_stats = dict(
        n_train_codes=len(sw_vocab),
        n_pre_20210730_codes=len(pre_codes),
        n_post_20210730_codes=len(post_codes),
        train_null_rate=float(tr_null_cnt / max(tr_tot_cnt, 1)),
        valid_null_rate=float(va_null_cnt / max(va_tot_cnt, 1)),
        valid_unseen_rate=float(va_unseen_cnt / max(va_tot_cnt, 1)),
    )
    del sw_kept, sw_l1_all

    # Size group ID (1, 2, 3; 0 if null/missing)
    sg_raw = src["size_group"].to_numpy()[kept_idx]
    size_id = np.where(np.isfinite(sg_raw), sg_raw.astype(np.int8) + 1, 0).astype(np.int8)

    # Targets & masks
    y_rank = rank_y_all[kept_idx].astype(np.float32)
    y_raw = raw_y_all[kept_idx].astype(np.float32)
    eligible = eligible_all[kept_idx].copy()
    c1_pos_loss_mask = c1_loss_all[kept_idx].copy()
    va_ref_pos = va_ref_pos_all[kept_idx].copy()

    # Verify every single validation ref row is present exactly once in kept rows!
    valid_mapped = va_ref_pos[va_ref_pos >= 0]
    assert len(valid_mapped) == len(iv) and len(np.unique(valid_mapped)) == len(iv), (
        f"Validation ref alignment error: mapped={len(valid_mapped)} vs iv={len(iv)}"
    )

    # Contemporaneous EW market return per day (mean ret1 over quality stocks)
    ret1_kept = src["ret1"].to_numpy().astype(np.float64)[kept_idx]
    day_ew_ret = np.zeros(n_days, dtype=np.float32)
    for k in range(n_days):
        r_slice = ret1_kept[day_ptr[k] : day_ptr[k + 1]]
        fin = np.isfinite(r_slice)
        day_ew_ret[k] = float(r_slice[fin].mean()) if fin.any() else 0.0
    del ret1_kept

    # 4. Extract raw 89 features in bounded RAM (4 symbol chunks for L3 filters + gather POS)
    raw_feat = np.empty((n_kept, N_FEATURES), dtype=np.float32)
    sym_map_df = pl.DataFrame(
        {"symbol": dense_panel.symbols, "sym_idx": np.arange(dense_panel.n_symbols, dtype=np.int32)}
    )
    all_sym_idx = src.select("symbol").join(sym_map_df, on="symbol", how="left")["sym_idx"].to_numpy()
    if np.any(all_sym_idx < 0):
        raise RuntimeError("Unmapped symbol when aligning to DensePanel")

    # Fill POS features (cols 74..88) directly
    kept_sym_idx = all_sym_idx[kept_idx]
    for j, pname in enumerate(pos_names):
        raw_feat[:, len(BASE_74) + j] = pos_dense[pname][kept_sym_idx, kept_days]

    # Fill L3 74 features in 4 symbol-partitioned chunks (add_filters is strictly per-symbol)
    uniq_syms = src["symbol"].unique(maintain_order=True).to_list()
    n_chunks = 4
    chunk_size = (len(uniq_syms) + n_chunks - 1) // n_chunks
    l3_src_cols = list(dict.fromkeys(["symbol", "date", "ret1", "log_amount", "rv", *CLASSIC]))
    src_l3 = src.select(l3_src_cols).with_columns(
        pl.Series("_row_id", np.arange(n_total, dtype=np.int64))
    )
    del src
    gc.collect()

    c_classic = list(CLASSIC)
    c_filters = list(FILTERS)
    assert list(BASE_74) == c_classic + c_filters

    for ci in range(n_chunks):
        sym_slice = uniq_syms[ci * chunk_size : (ci + 1) * chunk_size]
        if not sym_slice:
            continue
        sub = src_l3.filter(pl.col("symbol").is_in(sym_slice))
        rids = sub["_row_id"].to_numpy()
        kp = kept_pos[rids]
        loc = np.flatnonzero(kp >= 0)
        if len(loc) == 0:
            del sub
            continue
        filt = add_filters(sub.select("symbol", "date", "ret1", "log_amount", "rv"))
        assert sub["symbol"].equals(filt["symbol"]) and sub["date"].equals(filt["date"])
        dst = kp[loc]
        raw_feat[dst, : len(c_classic)] = sub.select(c_classic)[loc].to_numpy().astype(np.float32, copy=False)
        raw_feat[dst, len(c_classic) : len(BASE_74)] = filt.select(c_filters)[loc].to_numpy().astype(np.float32, copy=False)
        del sub, filt
        gc.collect()

    del src_l3, kept_pos
    gc.collect()

    raw_feat[~np.isfinite(raw_feat)] = np.nan

    # 5. Freeze feature-level robust center & scale strictly on fit_day_mask (before ES & validation)
    fit_row_mask = np.zeros(n_kept, dtype=bool)
    for k in np.flatnonzero(fit_day_mask):
        fit_row_mask[day_ptr[k] : day_ptr[k + 1]] = True

    feat_med = np.zeros(N_FEATURES, dtype=np.float64)
    feat_scale = np.ones(N_FEATURES, dtype=np.float64)
    # Sample up to 250k fit rows deterministically for fast robust median/MAD estimation
    fit_positions = np.flatnonzero(fit_row_mask)
    if len(fit_positions) > 250_000:
        stride = max(1, len(fit_positions) // 250_000)
        fit_sample_pos = fit_positions[::stride]
    else:
        fit_sample_pos = fit_positions

    for j in range(N_FEATURES):
        col = raw_feat[fit_sample_pos, j]
        fin = col[np.isfinite(col)].astype(np.float64)
        if len(fin) >= 10:
            m = float(np.median(fin))
            mad = float(np.median(np.abs(fin - m)))
            sc = 1.4826 * mad
            if sc < 1e-6:
                p90 = float(np.percentile(fin, 90))
                p10 = float(np.percentile(fin, 10))
                sc = max((p90 - p10) / 2.563, float(np.std(fin)), 1e-6)
            feat_med[j] = m
            feat_scale[j] = sc

    # 6. Per-day rank-Gaussian standardization + per-day CS means & stds of frozen-scaled features
    x_std = np.empty((n_kept, N_FEATURES), dtype=np.float16)
    x_miss = np.empty((n_kept, N_FEATURES), dtype=np.uint8)
    raw_day_means = np.zeros((n_days, N_FEATURES), dtype=np.float64)
    raw_day_stds = np.zeros((n_days, N_FEATURES), dtype=np.float64)
    raw_day_valid = np.zeros((n_days, N_FEATURES), dtype=bool)

    for k in range(n_days):
        s0, s1 = int(day_ptr[k]), int(day_ptr[k + 1])
        day_mat = raw_feat[s0:s1]
        xs, xm = rank_gaussian_day(day_mat)
        x_std[s0:s1] = xs
        x_miss[s0:s1] = xm

        # Market-level per-day CS mean & std on training-frozen robust-scaled features
        scaled = (day_mat.astype(np.float64) - feat_med[None, :]) / feat_scale[None, :]
        fin = np.isfinite(scaled)
        scaled = np.where(fin, np.clip(scaled, -10.0, 10.0), 0.0)
        cnt = fin.sum(axis=0)
        ok_col = cnt >= 2
        if np.any(ok_col):
            mean_d = np.where(ok_col, scaled.sum(axis=0) / np.maximum(cnt, 1), 0.0)
            diff = np.where(fin, scaled - mean_d[None, :], 0.0)
            var_d = np.where(ok_col, (diff * diff).sum(axis=0) / np.maximum(cnt - 1, 1), 0.0)
            raw_day_means[k, ok_col] = mean_d[ok_col]
            raw_day_stds[k, ok_col] = np.sqrt(np.maximum(var_d[ok_col], 0.0))
            raw_day_valid[k, ok_col] = True

    del raw_feat
    gc.collect()

    day_mkt_stats, mkt_scaler_info = _compute_day_market_context(
        raw_day_means, raw_day_stds, raw_day_valid, fit_day_mask
    )

    if own_panel:
        del dense_panel, pos_dense
        gc.collect()

    return DayCrossSectionDataset(
        fold_year=fold_year,
        val_year=fold_year - 1,
        day_ids=kept_day_ids,
        day_dates=day_dates,
        day_ptr=day_ptr,
        day_is_train_raw=day_is_train_raw,
        day_is_train_even=day_is_train_even,
        day_is_valid=day_is_valid,
        day_label_end=day_label_end,
        day_mkt_stats=day_mkt_stats,
        sym_idx=kept_sym_idx.astype(np.int32),
        x_std=x_std,
        x_miss=x_miss,
        sw_id=sw_id,
        size_id=size_id,
        y_rank=y_rank,
        y_raw=y_raw,
        eligible=eligible,
        c1_pos_loss_mask=c1_pos_loss_mask,
        va_ref_pos=va_ref_pos,
        sw_vocab=sw_vocab,
        n_sw_embeddings=n_sw_emb,
        n_va_ref_rows=len(iv),
        va_keys=va_keys,
        va_ex_mask=va_ex_mask.astype(bool),
        va_truth=va_truth,
        day_ew_ret=day_ew_ret,
        feature_names=FEATURE_NAMES,
        sw_era_stats=sw_era_stats,
        scaler_stats=mkt_scaler_info,
    )
