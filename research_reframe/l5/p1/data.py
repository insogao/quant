"""Data loading, exact (symbol, date) alignment, and NaN-preserving L4 representation extraction for L5-P1.

Strict data boundary:
- Never reads any row with date >= 2025-01-01 (test years) or >= 2026-10-01 (sealed holdout).
- Fold 2025 only: train <= 2023 even days (up to 1024 stocks/day), validation = 2024.
- Reuses frozen representation extraction and f1_shared daily cache from `research_reframe.l5.probe.data`.
- Missing representations remain NaN (never dropped, never interpolated, never median-imputed).
"""
from __future__ import annotations

import datetime as dt
import gc
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch

from ...dataset import CLASSIC, FILTERS, OUT, add_filters
from ...l4.access import HOLDOUT_START, assert_public_dates, public_scan
from ...l4.engineering_v2.data import PackedDataset
from ...l4.grid_E import get_store
from ...l4.grid_metrics import execution_mask
from ...ranking_v2 import CAP, SEED, cross_rank, impute, sample_rows
from ..e0.runner import split_masks_train_valid
from ..probe.data import (
    MAX_ALLOWED_DATE,
    MAX_TRAIN_DATE,
    PROTOCOL_TRAIN,
    PROTOCOL_VALID,
    _extract_from_daily_cache,
    load_encoder,
    tree_rss_gib,
)
from ..probe.families import BASE_74

L4_DIM = 128
E0_PRED_DIR = OUT / "l5" / "e0" / "results" / "predictions"
E0_FOLD2025_REF = E0_PRED_DIR / "fold2025_valid_ref.parquet"
E0_FOLD2025_C0_PRED = E0_PRED_DIR / "fold2025_C0.parquet"
E0_FOLD2025_C0_META = E0_PRED_DIR / "fold2025_C0.json"


def l4_feature_names(prefix: str, dim: int = L4_DIM) -> list[str]:
    """Deterministic feature names for a 128-dim L4 representation."""
    return [f"{prefix}_d{i:03d}" for i in range(dim)]


def assert_strict_fold2025_dates(df: pl.DataFrame, max_date: dt.date = MAX_ALLOWED_DATE) -> None:
    """Enforce zero access to test years (>= 2025-01-01) or sealed holdout (>= 2026-10-01)."""
    assert_public_dates(df)
    if len(df) == 0:
        return
    d_max = df["date"].max()
    if d_max is not None and (d_max > max_date or d_max >= HOLDOUT_START):
        raise ValueError(f"Date boundary violated: max date {d_max} > {max_date}")


def map_keys_to_store_rows(
    keys: pl.DataFrame,
    store_index_pub: pl.DataFrame,
) -> np.ndarray:
    """Left-join target (symbol, date) keys onto store_index_pub without dropping any rows.

    Returns int64 array of store row indices, with -1 where a stock-day has no store row.
    """
    assert_strict_fold2025_dates(keys, max_date=MAX_ALLOWED_DATE)
    assert_strict_fold2025_dates(store_index_pub, max_date=MAX_ALLOWED_DATE)

    n_idx = len(store_index_pub)
    n_uniq = store_index_pub.select("symbol", "date").n_unique()
    if n_uniq != n_idx:
        raise ValueError(f"Duplicate (symbol, date) keys in store_index_pub: {n_idx} rows vs {n_uniq} unique")

    joined = keys.select("symbol", "date").join(
        store_index_pub.select("symbol", "date", "row"),
        on=["symbol", "date"],
        how="left",
        maintain_order="left",
    )
    if len(joined) != len(keys):
        raise ValueError(f"Left join changed row count: {len(joined)} != {len(keys)}")
    if not (joined["symbol"].equals(keys["symbol"]) and joined["date"].equals(keys["date"])):
        raise ValueError("Left join altered key order")

    rows = joined["row"].fill_null(-1).to_numpy().astype(np.int64, copy=True)
    return rows


def align_representations_to_keys(
    keys: pl.DataFrame,
    rep_keys: pl.DataFrame,
    reps: np.ndarray,
    dest: np.ndarray | None = None,
) -> tuple[np.ndarray, int]:
    """Align representation rows strictly by (symbol, date) onto `keys`.

    - Preserves exact row count and order of `keys`.
    - Raises ValueError if `rep_keys` contains duplicate (symbol, date) keys.
    - Stock-days absent from `rep_keys` (or with non-finite representation rows) are set to NaN
      and NEVER dropped or interpolated.
    """
    if len(rep_keys) != len(reps):
        raise ValueError(f"rep_keys length ({len(rep_keys)}) != reps rows ({len(reps)})")
    if reps.ndim != 2:
        raise ValueError(f"Expected 2D reps array, got shape {reps.shape}")
    dim = reps.shape[1]

    n_rep = len(rep_keys)
    if rep_keys.select("symbol", "date").n_unique() != n_rep:
        raise ValueError("Duplicate (symbol, date) keys in rep_keys")

    if dest is None:
        out = np.full((len(keys), dim), np.nan, dtype=np.float32)
    else:
        if dest.shape != (len(keys), dim):
            raise ValueError(f"dest shape {dest.shape} != expected {(len(keys), dim)}")
        dest.fill(np.nan)
        out = dest

    rep_indexed = rep_keys.select("symbol", "date").with_row_index("_rep_idx")
    joined = keys.select("symbol", "date").join(
        rep_indexed,
        on=["symbol", "date"],
        how="left",
        maintain_order="left",
    )
    if len(joined) != len(keys):
        raise ValueError("Alignment join altered row count")
    if not (joined["symbol"].equals(keys["symbol"]) and joined["date"].equals(keys["date"])):
        raise ValueError("Alignment join altered key order")

    rep_idx = joined["_rep_idx"].fill_null(-1).to_numpy().astype(np.int64)
    matched = rep_idx >= 0
    if np.any(matched):
        vals = np.asarray(reps[rep_idx[matched]], dtype=np.float32)
        vals = np.where(np.isfinite(vals), vals, np.nan).astype(np.float32, copy=False)
        out[matched] = vals

    missing_rows = int((~matched).sum())
    return out, missing_rows


def impute_l3_only(
    xtr_l3: np.ndarray,
    xv_l3: np.ndarray,
) -> np.ndarray:
    """Apply C0's exact training-period frozen median imputation strictly to the 74 L3 columns.

    Modifies `xtr_l3` and `xv_l3` in-place (works on contiguous arrays or column slices such as
    `xtr[:, :74]`), leaving any L4 representation columns completely untouched so missing L4
    representations stay NaN for LightGBM native missing-value handling.
    """
    return impute(xtr_l3, xv_l3, np.empty((0, xtr_l3.shape[1]), dtype=np.float32))


def load_fold2025_meta() -> dict[str, Any]:
    """Load fold 2025 train/valid keys, targets, execution mask, and store row alignment.

    Strictly filters all inputs to date <= 2024-12-31 and cross-checks against both the frozen
    protocol keys (`2025_H5_train/valid.parquet`) and E0' fold 2025 validation reference.
    """
    t0 = time.perf_counter()
    panel_path = OUT / "data" / "panel.parquet"
    meta_df = (
        public_scan(panel_path)
        .filter(pl.col("date") <= pl.lit(MAX_ALLOWED_DATE))
        .select("symbol", "date", "day_id", "label_end", "bars", "amount", "open", "close", "factor", "hold_resid5")
        .sort(["symbol", "date"])
        .collect(engine="streaming")
    )
    assert_strict_fold2025_dates(meta_df, max_date=MAX_ALLOWED_DATE)

    tr_raw, va = split_masks_train_valid(meta_df, 2025, embargo=6)
    days = meta_df["day_id"].to_numpy()
    tr = tr_raw & (days % 2 == 0)
    quality = (meta_df["bars"].to_numpy() >= 200) & (meta_df["amount"].to_numpy() > 0)
    hashes = meta_df.select(pl.struct("date", "symbol").hash(seed=SEED)).to_series().to_numpy()

    raw = meta_df["hold_resid5"].to_numpy()
    rank = cross_rank(days, raw, quality)
    eligible = quality & np.isfinite(raw)

    it = sample_rows(days, hashes, tr & eligible, cap=CAP)
    iv = np.flatnonzero(va & eligible)
    iv = iv[np.argsort(days[iv], kind="stable")]

    train_keys = meta_df.select("symbol", "date", "day_id")[it]
    valid_keys = meta_df.select("symbol", "date", "day_id")[iv]

    # Verify exact identity against frozen protocol keys
    proto_tr = pl.read_parquet(PROTOCOL_TRAIN)
    proto_va = pl.read_parquet(PROTOCOL_VALID)
    assert_strict_fold2025_dates(proto_tr, max_date=MAX_TRAIN_DATE)
    assert_strict_fold2025_dates(proto_va, max_date=MAX_ALLOWED_DATE)
    if not (
        train_keys["symbol"].equals(proto_tr["symbol"])
        and train_keys["date"].equals(proto_tr["date"])
        and train_keys["day_id"].equals(proto_tr["day_id"])
    ):
        raise ValueError("Fold 2025 train keys differ from frozen protocol 2025_H5_train.parquet")
    if not (
        valid_keys["symbol"].equals(proto_va["symbol"])
        and valid_keys["date"].equals(proto_va["date"])
        and valid_keys["day_id"].equals(proto_va["day_id"])
    ):
        raise ValueError("Fold 2025 valid keys differ from frozen protocol 2025_H5_valid.parquet")
    del proto_tr, proto_va

    ex_mask_valid = execution_mask(
        valid_keys,
        meta_df.select("symbol", "date", "day_id", "open", "close", "factor"),
    )
    raw_valid = raw[iv].astype(np.float64)
    y_train = rank[it].astype(np.float32)
    y_valid = rank[iv].astype(np.float32)
    day_train = days[it].astype(np.int32)
    day_valid = days[iv].astype(np.int32)

    del meta_df, tr_raw, va, days, tr, quality, hashes, raw, rank, eligible, it, iv
    gc.collect()

    # Cross-check against E0' fold 2025 validation reference (used for P1-A = C0)
    e0_ref = pl.read_parquet(E0_FOLD2025_REF)
    if not (
        valid_keys["symbol"].equals(e0_ref["symbol"])
        and valid_keys["date"].equals(e0_ref["date"])
        and valid_keys["day_id"].equals(e0_ref["day_id"])
    ):
        raise ValueError("Fold 2025 valid keys differ from E0' fold2025_valid_ref.parquet")
    if not np.allclose(raw_valid, e0_ref["truth"].to_numpy().astype(np.float64), rtol=0.0, atol=1e-6, equal_nan=True):
        raise ValueError("Fold 2025 raw_valid truth differs from E0' fold2025_valid_ref.parquet")
    if not np.array_equal(ex_mask_valid, e0_ref["ex_open_limit"].to_numpy()):
        raise ValueError("Fold 2025 ex_open_limit mask differs from E0' fold2025_valid_ref.parquet")
    del e0_ref

    # Map keys -> store rows strictly from <= 2024-12-31 store index (missing -> -1, never dropped)
    store = get_store(2025)
    idx_pub = store.index.filter(pl.col("date") <= pl.lit(MAX_ALLOWED_DATE)).select("symbol", "date", "row", "day_id")
    assert_strict_fold2025_dates(idx_pub, max_date=MAX_ALLOWED_DATE)
    train_rows = map_keys_to_store_rows(train_keys, idx_pub)
    valid_rows = map_keys_to_store_rows(valid_keys, idx_pub)
    norm_mean = store.mean.copy()
    norm_scale = store.scale.copy()
    nrows = len(store.index)
    max_2024_day_id = int(idx_pub["day_id"].max())

    # Spot-verify exact reverse (symbol, date) match on mapped rows
    row_to_key = idx_pub.select("row", "symbol", "date")
    for split_name, keys_df, r_arr in (("train", train_keys, train_rows), ("valid", valid_keys, valid_rows)):
        matched_pos = np.flatnonzero(r_arr >= 0)
        if len(matched_pos):
            check_df = pl.DataFrame({"row": r_arr[matched_pos]}).join(row_to_key, on="row", how="left", maintain_order="left")
            if not (
                check_df["symbol"].equals(keys_df["symbol"].gather(matched_pos.tolist()))
                and check_df["date"].equals(keys_df["date"].gather(matched_pos.tolist()))
            ):
                raise ValueError(f"Store row reverse-alignment mismatch in {split_name}")

    del store, idx_pub, row_to_key
    gc.collect()

    print(
        f"[META] Fold 2025 aligned: train={len(train_keys):,} (missing_store={int((train_rows < 0).sum())}), "
        f"valid={len(valid_keys):,} (missing_store={int((valid_rows < 0).sum())}), "
        f"valid_ex={int(ex_mask_valid.sum()):,}, {time.perf_counter()-t0:.1f}s, RSS={tree_rss_gib():.2f} GiB",
        flush=True,
    )
    return dict(
        train_keys=train_keys,
        valid_keys=valid_keys,
        train_rows=train_rows,
        valid_rows=valid_rows,
        y_train=y_train,
        y_valid=y_valid,
        raw_valid=raw_valid,
        day_train=day_train,
        day_valid=day_valid,
        ex_mask_valid=ex_mask_valid,
        norm_mean=norm_mean,
        norm_scale=norm_scale,
        nrows=nrows,
        max_2024_day_id=max_2024_day_id,
    )


def populate_l3_features(
    train_keys: pl.DataFrame,
    valid_keys: pl.DataFrame,
    dest_tr: np.ndarray | None = None,
    dest_va: np.ndarray | None = None,
    n_symbol_buckets: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute raw 74 L3 features strictly from <= 2024-12-31 panel in symbol buckets.

    Aligned strictly on (symbol, date) via left join onto train_keys and valid_keys.
    Peak memory stays low because add_filters is purely per-symbol causal.
    """
    t0 = time.perf_counter()
    assert_strict_fold2025_dates(train_keys, max_date=MAX_TRAIN_DATE)
    assert_strict_fold2025_dates(valid_keys, max_date=MAX_ALLOWED_DATE)

    panel_path = OUT / "data" / "panel.parquet"
    cols = list(dict.fromkeys(["symbol", "date", "log_amount", "rv", *CLASSIC]))

    all_syms = (
        public_scan(panel_path)
        .filter(pl.col("date") <= pl.lit(MAX_ALLOWED_DATE))
        .select("symbol")
        .unique()
        .sort("symbol")
        .collect(engine="streaming")["symbol"]
        .to_list()
    )
    buckets = np.array_split(np.asarray(all_syms, dtype=object), n_symbol_buckets)

    n_tr = len(train_keys)
    n_va = len(valid_keys)
    p = len(BASE_74)

    if dest_tr is None:
        xtr = np.full((n_tr, p), np.nan, dtype=np.float32)
    else:
        if dest_tr.shape != (n_tr, p):
            raise ValueError(f"dest_tr shape {dest_tr.shape} != {(n_tr, p)}")
        dest_tr.fill(np.nan)
        xtr = dest_tr

    if dest_va is None:
        xv = np.full((n_va, p), np.nan, dtype=np.float32)
    else:
        if dest_va.shape != (n_va, p):
            raise ValueError(f"dest_va shape {dest_va.shape} != {(n_va, p)}")
        dest_va.fill(np.nan)
        xv = dest_va

    tr_idx_df = train_keys.select("symbol", "date").with_row_index("_dst")
    va_idx_df = valid_keys.select("symbol", "date").with_row_index("_dst")

    tr_filled = 0
    va_filled = 0
    for b_idx, sym_arr in enumerate(buckets):
        sym_list = sym_arr.tolist()
        if not sym_list:
            continue
        chunk = (
            public_scan(panel_path)
            .filter((pl.col("date") <= pl.lit(MAX_ALLOWED_DATE)) & pl.col("symbol").is_in(sym_list))
            .select(cols)
            .sort(["symbol", "date"])
            .collect(engine="streaming")
        )
        assert_strict_fold2025_dates(chunk, max_date=MAX_ALLOWED_DATE)

        filt = add_filters(chunk.select("symbol", "date", "ret1", "log_amount", "rv"))
        if not (chunk["symbol"].equals(filt["symbol"]) and chunk["date"].equals(filt["date"])):
            raise ValueError(f"add_filters misaligned keys in bucket {b_idx}")
        full = pl.concat([chunk.select("symbol", "date", *CLASSIC), filt.select(FILTERS)], how="horizontal")
        del chunk, filt

        tr_sub = tr_idx_df.filter(pl.col("symbol").is_in(sym_list)).join(
            full, on=["symbol", "date"], how="left", maintain_order="left"
        )
        if len(tr_sub):
            dst = tr_sub["_dst"].to_numpy()
            xtr[dst] = tr_sub.select(BASE_74).to_numpy().astype(np.float32, copy=False)
            tr_filled += len(dst)

        va_sub = va_idx_df.filter(pl.col("symbol").is_in(sym_list)).join(
            full, on=["symbol", "date"], how="left", maintain_order="left"
        )
        if len(va_sub):
            dst = va_sub["_dst"].to_numpy()
            xv[dst] = va_sub.select(BASE_74).to_numpy().astype(np.float32, copy=False)
            va_filled += len(dst)

        del full, tr_sub, va_sub
        gc.collect()

    if tr_filled != n_tr:
        raise ValueError(f"L3 train alignment mismatch: {tr_filled} != {n_tr}")
    if va_filled != n_va:
        raise ValueError(f"L3 valid alignment mismatch: {va_filled} != {n_va}")

    print(
        f"[L3] Populated 74 raw L3 features: train={xtr.shape}, valid={xv.shape}, "
        f"{time.perf_counter()-t0:.1f}s, RSS={tree_rss_gib():.2f} GiB",
        flush=True,
    )
    return xtr, xv


def _filter_cache_available_rows(
    dataset: PackedDataset,
    cache_path: Path,
    rows: np.ndarray,
    k: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """Identify which target indices have complete cache coverage for their k-day window.

    Returns (available_positions, store_rows_for_available). Any row with store_row < 0 or
    missing cache lookup stays excluded so its output representation remains NaN.
    """
    dataset.open()
    cl = np.load(cache_path / "lookup.npy", mmap_mode="r")
    try:
        has_row = rows >= 0
        cand_pos = np.flatnonzero(has_row)
        if len(cand_pos) == 0:
            return cand_pos, np.empty(0, dtype=np.int64)
        cand_rows = rows[cand_pos]
        # Check in chunks to keep memory tiny
        keep_mask = np.ones(len(cand_rows), dtype=bool)
        chunk_sz = 65536
        for s in range(0, len(cand_rows), chunk_sz):
            e = min(s + chunk_sz, len(cand_rows))
            ids = dataset.windows(cand_rows[s:e], k)
            ok = ids >= 0
            idx = cl[ids.clip(0)]
            # Valid endpoint must exist in cache and every valid window day must be in cache
            ep_ok = cl[cand_rows[s:e]] >= 0
            win_ok = np.all(np.where(ok, idx >= 0, True), axis=1)
            keep_mask[s:e] = ep_ok & win_ok
        avail_pos = cand_pos[keep_mask]
        return avail_pos, rows[avail_pos]
    finally:
        cl._mmap.close()


def extract_representations_aligned(
    encoder_name: str,
    meta: dict[str, Any],
    dest_tr: np.ndarray | None = None,
    dest_va: np.ndarray | None = None,
    k: int = 20,
    batch_size: int = 4096,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Extract frozen 128-dim L4 representations aligned to fold-2025 train/valid (symbol, date).

    Reuses `probe.data.load_encoder` and `_extract_from_daily_cache` (`f1_shared` cache).
    Any stock-day without a store row or cache entry is set to NaN (never dropped or interpolated).
    Can write directly into pre-allocated destination buffers (`dest_tr`, `dest_va`) to minimize RSS.
    """
    t0 = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    model, cache_path, info = load_encoder(encoder_name)
    if cache_path is None:
        raise ValueError(f"Encoder {encoder_name} does not have an f1_shared daily cache")

    d = model.d
    n_tr = len(meta["train_rows"])
    n_va = len(meta["valid_rows"])

    if dest_tr is None:
        h_tr = np.full((n_tr, d), np.nan, dtype=np.float32)
    else:
        if dest_tr.shape != (n_tr, d):
            raise ValueError(f"dest_tr shape {dest_tr.shape} != {(n_tr, d)}")
        dest_tr.fill(np.nan)
        h_tr = dest_tr

    if dest_va is None:
        h_va = np.full((n_va, d), np.nan, dtype=np.float32)
    else:
        if dest_va.shape != (n_va, d):
            raise ValueError(f"dest_va shape {dest_va.shape} != {(n_va, d)}")
        dest_va.fill(np.nan)
        h_va = dest_va

    dataset = PackedDataset(
        meta["norm_mean"],
        meta["norm_scale"],
        dtype="float16",
        nrows=meta["nrows"],
    )

    tr_pos, tr_store_rows = _filter_cache_available_rows(dataset, cache_path, meta["train_rows"], k=k)
    va_pos, va_store_rows = _filter_cache_available_rows(dataset, cache_path, meta["valid_rows"], k=k)

    # Strict date boundary check on every store row to be read
    if len(tr_store_rows) and int(np.asarray(dataset.days[tr_store_rows]).max()) > meta["max_2024_day_id"]:
        raise ValueError("Train representation extraction attempted to read day > 2024")
    if len(va_store_rows) and int(np.asarray(dataset.days[va_store_rows]).max()) > meta["max_2024_day_id"]:
        raise ValueError("Valid representation extraction attempted to read day > 2024")

    chunk_sz = 65536
    for pos_arr, store_arr, dst_arr in (
        (tr_pos, tr_store_rows, h_tr),
        (va_pos, va_store_rows, h_va),
    ):
        for s in range(0, len(pos_arr), chunk_sz):
            e = min(s + chunk_sz, len(pos_arr))
            vals = _extract_from_daily_cache(
                model, dataset, cache_path, store_arr[s:e], k=k, batch_size=batch_size
            )
            dst_arr[pos_arr[s:e]] = np.where(np.isfinite(vals), vals, np.nan).astype(np.float32, copy=False)
            del vals

    peak_vram_gib = torch.cuda.max_memory_allocated() / (2**30) if torch.cuda.is_available() else 0.0
    elapsed = time.perf_counter() - t0

    for attr in ("x", "mask", "cz", "co", "cl", "sid", "days", "lookup", "metadata", "boards"):
        arr = getattr(dataset, attr, None)
        mm = getattr(arr, "_mmap", None)
        if mm is not None:
            try:
                mm.close()
            except Exception:
                pass

    del model, dataset
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    missing_tr = int(n_tr - len(tr_pos))
    missing_va = int(n_va - len(va_pos))
    nan_entries_tr = int(np.isnan(h_tr).sum())
    nan_entries_va = int(np.isnan(h_va).sum())

    info.update(
        extract_seconds=elapsed,
        peak_vram_gib=round(peak_vram_gib, 3),
        train_shape=list(h_tr.shape),
        valid_shape=list(h_va.shape),
        missing_train_rows=missing_tr,
        missing_valid_rows=missing_va,
        nan_entries_train=nan_entries_tr,
        nan_entries_valid=nan_entries_va,
        rss_gib=round(tree_rss_gib(), 3),
    )
    print(
        f"[EXTRACT] {encoder_name}: train={h_tr.shape} (missing={missing_tr}), "
        f"valid={h_va.shape} (missing={missing_va}), "
        f"{elapsed:.1f}s, peak_VRAM={peak_vram_gib:.2f}G, RSS={tree_rss_gib():.2f}G",
        flush=True,
    )
    return h_tr, h_va, info
