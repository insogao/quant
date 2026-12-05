"""Low-memory data loading, target standardization, and L4 1M representation extraction.

Strict data boundary:
- Never reads any row with date >= 2025-01-01 (test years) or >= 2026-10-01 (sealed holdout).
- Training period: <= 2023 even days, up to 1024 stocks/day (frozen 2025_H5_train.parquet).
- Evaluation period: all 2024 validation stock-days (frozen 2025_H5_valid.parquet).
"""
from __future__ import annotations

import datetime as dt
import gc
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import psutil
import torch

from ...dataset import CLASSIC, FILTERS, OUT, add_filters
from ...l4.access import HOLDOUT_START, assert_public_dates, public_scan
from ...l4.common import CODE, DATA
from ...l4.engineering_v2.data import PackedDataset
from ...l4.engineering_v2.identity import daily_weights_sha256
from ...l4.engineering_v2.model import EngineeringL4
from ...l4.grid_E import get_store
from ...ranking_v2 import SEED
from .families import BASE_74

MAX_ALLOWED_DATE = dt.date(2024, 12, 31)
MAX_TRAIN_DATE = dt.date(2023, 12, 31)

PROTOCOL_TRAIN = DATA / "protocol" / "2025_H5_train.parquet"
PROTOCOL_VALID = DATA / "protocol" / "2025_H5_valid.parquet"

RUNS_V12 = CODE / "runs" / "grid_E_v12"
PRE100_CKPT = RUNS_V12 / "pre_100" / "best.pt"
PRE100_F2_CKPT = RUNS_V12 / "pre_100_F2" / "best.pt"
PRE100_CACHE_BINDING = RUNS_V12 / "pre_100_F1" / "cache_binding.json"
RANDOM_CACHE_BINDING = RUNS_V12 / "random_frozen_F1" / "cache_binding.json"


def tree_rss_gib() -> float:
    proc = psutil.Process()
    total = proc.memory_info().rss
    for child in proc.children(recursive=True):
        try:
            total += child.memory_info().rss
        except psutil.NoSuchProcess:
            pass
    return total / (2**30)


def seed_all(value: int = SEED) -> None:
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    torch.cuda.manual_seed_all(value)


def standardize_targets_robust(
    y_train_raw: np.ndarray,
    y_valid_raw: np.ndarray,
    clip_bound: float = 5.0,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Standardize each feature using training-only median and 1.4826*MAD, clip to [-5, +5].

    Missing/non-finite values remain NaN (excluded from training and evaluation).
    """
    n_tr, p = y_train_raw.shape
    n_va = y_valid_raw.shape[0]
    y_tr = np.full((n_tr, p), np.nan, dtype=np.float32)
    y_va = np.full((n_va, p), np.nan, dtype=np.float32)
    stats: list[dict[str, Any]] = []

    for j in range(p):
        col_tr = y_train_raw[:, j]
        fin_tr = np.isfinite(col_tr)
        if not np.any(fin_tr):
            raise ValueError(f"Feature index {j} has zero finite training values")
        vals_tr = col_tr[fin_tr].astype(np.float64)
        med = float(np.median(vals_tr))
        mad = float(np.median(np.abs(vals_tr - med)))
        scale = 1.4826 * mad
        scale_kind = "mad_1.4826"
        if scale <= 1e-12:
            q75, q25 = np.percentile(vals_tr, [75.0, 25.0])
            scale = float((q75 - q25) / 1.3489795)
            scale_kind = "iqr_1.349"
        if scale <= 1e-12:
            scale = float(np.std(vals_tr))
            scale_kind = "std"
        if scale <= 1e-12:
            raise ValueError(f"Feature index {j} has degenerate zero scale in training")

        z_tr = np.clip((vals_tr - med) / scale, -clip_bound, clip_bound).astype(np.float32)
        y_tr[fin_tr, j] = z_tr

        col_va = y_valid_raw[:, j]
        fin_va = np.isfinite(col_va)
        z_va = np.clip(
            (col_va[fin_va].astype(np.float64) - med) / scale,
            -clip_bound,
            clip_bound,
        ).astype(np.float32)
        y_va[fin_va, j] = z_va

        stats.append(
            dict(
                index=j,
                feature=BASE_74[j] if j < len(BASE_74) else f"f{j}",
                train_median=med,
                train_scale=scale,
                scale_kind=scale_kind,
                train_valid=int(fin_tr.sum()),
                train_missing_rate=float(1.0 - fin_tr.mean()),
                valid_valid=int(fin_va.sum()),
                valid_missing_rate=float(1.0 - fin_va.mean()),
                train_clipped_rate=float(np.mean(np.abs(z_tr) >= clip_bound - 1e-6)),
                valid_clipped_rate=float(np.mean(np.abs(z_va) >= clip_bound - 1e-6)) if np.any(fin_va) else 0.0,
            )
        )
    return y_tr, y_va, stats


def load_protocol_keys_and_store_meta() -> dict[str, Any]:
    """Load frozen fold-2025 train/valid keys, map to store row indices, and free Store."""
    tr_keys = pl.read_parquet(PROTOCOL_TRAIN)
    va_keys = pl.read_parquet(PROTOCOL_VALID)
    assert_public_dates(tr_keys)
    assert_public_dates(va_keys)
    if tr_keys["date"].max() > MAX_TRAIN_DATE:
        raise ValueError(f"Training keys exceed 2023-12-31: {tr_keys['date'].max()}")
    if va_keys["date"].min() < dt.date(2024, 1, 1) or va_keys["date"].max() > MAX_ALLOWED_DATE:
        raise ValueError(f"Validation keys outside 2024: {va_keys['date'].min()} .. {va_keys['date'].max()}")

    store = get_store(2025)
    # Strictly filter store.index to date <= 2024-12-31 before joining
    idx_pub = store.index.filter(pl.col("date") <= pl.lit(MAX_ALLOWED_DATE)).select(
        "symbol", "date", "row", "day_id"
    )
    assert idx_pub["date"].max() <= MAX_ALLOWED_DATE
    max_2024_day_id = int(idx_pub["day_id"].max())

    tr_j = tr_keys.join(idx_pub.select("symbol", "date", "row"), on=["symbol", "date"], how="left", maintain_order="left")
    va_j = va_keys.join(idx_pub.select("symbol", "date", "row"), on=["symbol", "date"], how="left", maintain_order="left")
    if tr_j["row"].null_count() != 0 or va_j["row"].null_count() != 0:
        raise ValueError("Missing store row indices for fold-2025 protocol keys")

    meta = dict(
        train_keys=tr_keys.select("symbol", "date", "day_id"),
        valid_keys=va_keys.select("symbol", "date", "day_id"),
        train_rows=tr_j["row"].to_numpy().astype(np.int64),
        valid_rows=va_j["row"].to_numpy().astype(np.int64),
        train_days=tr_keys["day_id"].to_numpy().astype(np.int32),
        valid_days=va_keys["day_id"].to_numpy().astype(np.int32),
        norm_mean=store.mean.copy(),
        norm_scale=store.scale.copy(),
        nrows=len(store.index),
        max_2024_day_id=max_2024_day_id,
    )
    del store, idx_pub, tr_j, va_j
    gc.collect()
    return meta


def build_standardized_targets(
    train_keys: pl.DataFrame,
    valid_keys: pl.DataFrame,
    n_symbol_buckets: int = 4,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Compute the 74 L3 features strictly from <=2024-12-31 panel in symbol buckets.

    Processing symbols in buckets keeps peak RSS under ~1.5 GB (add_filters is purely
    per-symbol causal). Returns standardized, clipped-to-[-5,+5] float32 arrays.
    """
    t0 = time.perf_counter()
    panel_path = OUT / "data" / "panel.parquet"
    cols = list(dict.fromkeys(["symbol", "date", "log_amount", "rv", *CLASSIC]))

    # Discover unique symbols <= 2024-12-31 without reading 2025+ rows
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
    y_tr_raw = np.full((n_tr, p), np.nan, dtype=np.float32)
    y_va_raw = np.full((n_va, p), np.nan, dtype=np.float32)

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
        if chunk["date"].max() > MAX_ALLOWED_DATE or chunk["date"].max() >= HOLDOUT_START:
            raise ValueError(f"Date boundary violated in bucket {b_idx}: {chunk['date'].max()}")

        filt = add_filters(chunk.select("symbol", "date", "ret1", "log_amount", "rv"))
        assert chunk["symbol"].equals(filt["symbol"]) and chunk["date"].equals(filt["date"])
        full = pl.concat([chunk.select("symbol", "date", *CLASSIC), filt.select(FILTERS)], how="horizontal")
        del chunk, filt

        tr_sub = tr_idx_df.filter(pl.col("symbol").is_in(sym_list)).join(
            full, on=["symbol", "date"], how="left", maintain_order="left"
        )
        if len(tr_sub):
            dst = tr_sub["_dst"].to_numpy()
            y_tr_raw[dst] = tr_sub.select(BASE_74).to_numpy().astype(np.float32, copy=False)
            tr_filled += len(dst)

        va_sub = va_idx_df.filter(pl.col("symbol").is_in(sym_list)).join(
            full, on=["symbol", "date"], how="left", maintain_order="left"
        )
        if len(va_sub):
            dst = va_sub["_dst"].to_numpy()
            y_va_raw[dst] = va_sub.select(BASE_74).to_numpy().astype(np.float32, copy=False)
            va_filled += len(dst)

        del full, tr_sub, va_sub
        gc.collect()

    assert tr_filled == n_tr, f"Train alignment mismatch: {tr_filled} != {n_tr}"
    assert va_filled == n_va, f"Valid alignment mismatch: {va_filled} != {n_va}"

    y_tr_std, y_va_std, stats = standardize_targets_robust(y_tr_raw, y_va_raw, clip_bound=5.0)
    del y_tr_raw, y_va_raw
    gc.collect()
    print(
        f"[TARGETS] Built 74 standardized targets: train={y_tr_std.shape}, valid={y_va_std.shape}, "
        f"{time.perf_counter()-t0:.1f}s, RSS={tree_rss_gib():.2f} GiB",
        flush=True,
    )
    return y_tr_std, y_va_std, stats


def load_encoder(name: str) -> tuple[EngineeringL4, Path | None, dict[str, Any]]:
    """Load one of the 3 frozen fold-2025 L4 1M encoders: pre_100, random_frozen, pre_100_F2."""
    if name == "pre_100":
        state = torch.load(PRE100_CKPT, map_location="cpu", weights_only=False)
        cfg = state["manifest"]["config"]
        model = EngineeringL4(cfg["size"], patch_minutes=cfg["patch_minutes"], no_scale=cfg["no_scale"]).cuda().eval()
        model.load_state_dict(state["model"])
        del state
        binding = json.loads(PRE100_CACHE_BINDING.read_text(encoding="utf-8"))
        cache_path = Path(binding["cache_path"])
        ident = json.loads((cache_path / "identity.json").read_text(encoding="utf-8"))
        actual_sha = daily_weights_sha256(model)
        if actual_sha != ident["daily_weights_sha256"]:
            raise ValueError(f"pre_100 daily weights SHA mismatch vs cache: {actual_sha} != {ident['daily_weights_sha256']}")
        info = dict(
            checkpoint=str(PRE100_CKPT),
            cache_path=str(cache_path),
            daily_weights_sha256=actual_sha,
            reused_frozen_daily_cache=True,
            fine_tuned=False,
        )
        return model, cache_path, info

    if name == "random_frozen":
        seed_all(SEED)
        model = EngineeringL4("1M", patch_minutes=15, no_scale=False).cuda().eval()
        binding = json.loads(RANDOM_CACHE_BINDING.read_text(encoding="utf-8"))
        cache_path = Path(binding["cache_path"])
        ident = json.loads((cache_path / "identity.json").read_text(encoding="utf-8"))
        actual_sha = daily_weights_sha256(model)
        if actual_sha != ident["daily_weights_sha256"]:
            raise ValueError(
                f"random_frozen daily weights SHA mismatch vs cache: {actual_sha} != {ident['daily_weights_sha256']}"
            )
        info = dict(
            checkpoint=None,
            init_seed=SEED,
            cache_path=str(cache_path),
            daily_weights_sha256=actual_sha,
            reused_frozen_daily_cache=True,
            fine_tuned=False,
            note="Initialized with grid_E_v12 seed=20261128; daily weights bit-identical to random_frozen_F1 frozen cache; cross encoder also untouched random frozen.",
        )
        return model, cache_path, info

    if name == "pre_100_F2":
        state = torch.load(PRE100_F2_CKPT, map_location="cpu", weights_only=False)
        cfg = state["manifest"]["config"]
        model = EngineeringL4(cfg["size"], patch_minutes=cfg["patch_minutes"], no_scale=cfg["no_scale"]).cuda().eval()
        model.load_state_dict(state["model"])
        del state
        actual_sha = daily_weights_sha256(model)
        info = dict(
            checkpoint=str(PRE100_F2_CKPT),
            cache_path=None,
            daily_weights_sha256=actual_sha,
            reused_frozen_daily_cache=False,
            fine_tuned=True,
        )
        return model, None, info

    raise ValueError(f"Unknown encoder name: {name}")


@torch.no_grad()
def _extract_from_daily_cache(
    model: EngineeringL4,
    dataset: PackedDataset,
    cache_path: Path,
    rows: np.ndarray,
    k: int = 20,
    batch_size: int = 4096,
) -> np.ndarray:
    """Compute 128-d L4 20-day window representations using an existing frozen daily cache."""
    model.eval()
    n = len(rows)
    out = np.empty((n, model.d), dtype=np.float32)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        z, seen, valid = dataset.read_cache(rows[start:end], cache_path, k=k)
        zc = z.cuda(non_blocking=True)
        seenc = seen.cuda(non_blocking=True)
        validc = valid.cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z_in = torch.where(validc[..., None], zc, model.day_mask)
            h = model.across(z_in, seenc)
        out[start:end] = h.float().cpu().numpy()
    torch.cuda.synchronize()
    if not np.isfinite(out).all():
        raise ValueError("Non-finite representation detected during cached extraction")
    return out


@torch.no_grad()
def _extract_f2_chunked_by_symbol(
    model: EngineeringL4,
    dataset: PackedDataset,
    train_rows: np.ndarray,
    valid_rows: np.ndarray,
    max_2024_day_id: int,
    k: int = 20,
    n_symbol_chunks: int = 6,
    daily_batch: int = 4096,
    cross_batch: int = 4096,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute 128-d L4 20-day window representations for F2 without writing a disk cache.

    Because 20-day windows never cross symbols, chunking by symbol keeps daily-vector
    RAM under ~250 MB while encoding each unique stock-day only once.
    """
    model.eval()
    dataset.open()
    tr_sids = np.asarray(dataset.sid[train_rows], dtype=np.int32)
    va_sids = np.asarray(dataset.sid[valid_rows], dtype=np.int32)
    unique_sids = np.unique(np.concatenate([tr_sids, va_sids]))
    sid_chunks = np.array_split(unique_sids, n_symbol_chunks)

    h_tr = np.empty((len(train_rows), model.d), dtype=np.float32)
    h_va = np.empty((len(valid_rows), model.d), dtype=np.float32)

    total_unique_days = 0
    for c_idx, chunk_sids in enumerate(sid_chunks):
        sid_lo, sid_hi = int(chunk_sids[0]), int(chunk_sids[-1])
        tr_pos = np.flatnonzero((tr_sids >= sid_lo) & (tr_sids <= sid_hi))
        va_pos = np.flatnonzero((va_sids >= sid_lo) & (va_sids <= sid_hi))
        if len(tr_pos) == 0 and len(va_pos) == 0:
            continue

        chunk_endpoints = np.concatenate([train_rows[tr_pos], valid_rows[va_pos]])
        win_ids = dataset.windows(chunk_endpoints, k)
        valid_ids = win_ids[win_ids >= 0]
        uniq_days = np.unique(valid_ids)
        # Strict data boundary: every window stock-day MUST be <= 2024-12-31
        if len(uniq_days) and int(np.asarray(dataset.days[uniq_days]).max()) > max_2024_day_id:
            raise ValueError("F2 daily window attempted to read a test-year stock-day (> 2024)")

        total_unique_days += len(uniq_days)
        z_chunk = np.empty((len(uniq_days), model.d), dtype=np.float16)
        obs_chunk = np.empty(len(uniq_days), dtype=bool)
        for s in range(0, len(uniq_days), daily_batch):
            e = min(s + daily_batch, len(uniq_days))
            x, mask, meta, board = dataset.read(uniq_days[s:e], k=0)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                zv, ov = model.daily(
                    x.cuda(non_blocking=True),
                    mask.cuda(non_blocking=True),
                    meta.cuda(non_blocking=True),
                    board.cuda(non_blocking=True),
                )
            z_chunk[s:e] = zv.float().cpu().numpy().astype(np.float16)
            obs_chunk[s:e] = ov.cpu().numpy()

        # Map uniq_days -> local index via searchsorted (uniq_days is sorted)
        def run_cross(endpoints: np.ndarray, dest: np.ndarray, pos_idx: np.ndarray) -> None:
            for s in range(0, len(pos_idx), cross_batch):
                e = min(s + cross_batch, len(pos_idx))
                ep = endpoints[s:e]
                ids = dataset.windows(ep, k)
                ok = ids >= 0
                loc = np.searchsorted(uniq_days, ids.clip(0))
                loc = np.where(ok, loc, 0)
                zb = torch.from_numpy(z_chunk[loc].astype(np.float32)).cuda(non_blocking=True)
                ob = torch.from_numpy(obs_chunk[loc] & ok).cuda(non_blocking=True)
                ok_t = torch.from_numpy(ok).cuda(non_blocking=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    z_in = torch.where(ok_t[..., None], zb, model.day_mask)
                    h = model.across(z_in, ob)
                dest[pos_idx[s:e]] = h.float().cpu().numpy()

        if len(tr_pos):
            run_cross(train_rows[tr_pos], h_tr, tr_pos)
        if len(va_pos):
            run_cross(valid_rows[va_pos], h_va, va_pos)

        del z_chunk, obs_chunk, uniq_days, win_ids, valid_ids
        torch.cuda.empty_cache()
        gc.collect()
        print(
            f"  [pre_100_F2] symbol chunk {c_idx+1}/{len(sid_chunks)} done, "
            f"cum_unique_days={total_unique_days:,}, RSS={tree_rss_gib():.2f} GiB",
            flush=True,
        )

    torch.cuda.synchronize()
    if not (np.isfinite(h_tr).all() and np.isfinite(h_va).all()):
        raise ValueError("Non-finite representation detected during F2 extraction")
    return h_tr, h_va


def extract_representations(
    encoder_name: str,
    store_meta: dict[str, Any],
    k: int = 20,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Extract frozen 128-d L4 1M 20-day window representations for train and valid."""
    t0 = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    model, cache_path, info = load_encoder(encoder_name)
    dataset = PackedDataset(
        store_meta["norm_mean"],
        store_meta["norm_scale"],
        dtype="float16",
        nrows=store_meta["nrows"],
    )
    train_rows = store_meta["train_rows"]
    valid_rows = store_meta["valid_rows"]

    if cache_path is not None:
        h_tr = _extract_from_daily_cache(model, dataset, cache_path, train_rows, k=k)
        h_va = _extract_from_daily_cache(model, dataset, cache_path, valid_rows, k=k)
    else:
        h_tr, h_va = _extract_f2_chunked_by_symbol(
            model,
            dataset,
            train_rows,
            valid_rows,
            max_2024_day_id=store_meta["max_2024_day_id"],
            k=k,
        )

    peak_vram_gib = torch.cuda.max_memory_allocated() / (2**30)
    elapsed = time.perf_counter() - t0
    del model, dataset
    torch.cuda.empty_cache()
    gc.collect()

    info.update(
        extract_seconds=elapsed,
        peak_vram_gib=round(peak_vram_gib, 3),
        train_shape=list(h_tr.shape),
        valid_shape=list(h_va.shape),
        rss_gib=round(tree_rss_gib(), 3),
    )
    print(
        f"[EXTRACT] {encoder_name}: train={h_tr.shape}, valid={h_va.shape}, "
        f"{elapsed:.1f}s, peak_VRAM={peak_vram_gib:.2f}G, RSS={tree_rss_gib():.2f}G",
        flush=True,
    )
    return h_tr, h_va, info
