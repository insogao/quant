"""Causal daily OHLCV+amount panel loader and exact C0 fold split builder for L5-IMG (v1.1 prep).

Hard data-access & validity guarantees:
- Never reads any row dated >= fold_year-01-01 (no test years) or >= 2025-01-01.
- Never reads any row dated >= 2026-10-01 (uses `public_scan` + explicit date filter).
- Prices use strictly as-of backward adjustment factors (`raw_price * hfq_factor`).
- Missing adjustment factors (`factor_known == False` or null `hfq_factor`) are NEVER filled
  with 1.0; those days are marked invalid (blank in image and counted against 80% valid threshold).
- Bottom 1/5 bar uses turnover (`amount`, 成交额), which is naturally split-invariant.
- Limit-locked flat bars (一字板: `high == low` on active trading days) are identified with
  per-day flag `is_yizi` and signed direction `yizi_dir` (+1 up, -1 down, 0 normal/flat-0).
"""
from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import datetime as dt
import gc
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from ...dataset import OUT
from ...l4.access import HOLDOUT_START, public_scan
from ...l4.grid_metrics import execution_mask
from ...ranking_v2 import CAP, SEED, cross_rank, sample_rows
from ..e0.runner import split_masks_train_valid
from .config import (
    EMBARGO,
    ES_VAL_FRAC,
    FACTOR_PATH_FALLBACK,
    FACTOR_PATH_PRIMARY,
    MAX_ALLOWED_DATE,
    PANEL_PATH,
    SEALED_CUTOFF,
)

E0_PRED_DIR = OUT / "l5" / "e0" / "results" / "predictions"


def resolve_factor_path() -> Path:
    if FACTOR_PATH_PRIMARY.exists():
        return FACTOR_PATH_PRIMARY
    if FACTOR_PATH_FALLBACK.exists():
        return FACTOR_PATH_FALLBACK
    raise FileNotFoundError("Neither primary nor fallback stock adjustment factor parquet exists.")


def apply_asof_factors(
    ohlcv: pl.DataFrame,
    factors: pl.DataFrame,
    date_col: str = "date",
    factor_date_col: str = "d",
) -> pl.DataFrame:
    """Apply strictly causal as-of (backward) adjustment factors to raw OHLCV+amount rows.

    Every row at `(symbol, t)` receives the latest `hfq_factor` with `factor_date <= t`.
    When no factor exists on or before `t`, `factor_known` is False and adjusted prices
    remain NULL (NEVER filled with 1.0). Never uses any factor dated > t.
    """
    f = (
        factors.rename({factor_date_col: date_col})
        .select("symbol", date_col, "hfq_factor")
        .sort(["symbol", date_col])
    )
    d = ohlcv.sort(["symbol", date_col]).join_asof(
        f,
        on=date_col,
        by="symbol",
        strategy="backward",
        check_sortedness=False,
    )
    fk = pl.col("hfq_factor").is_not_null() & (pl.col("hfq_factor") > 0.0) & pl.col("hfq_factor").is_finite()
    fac = pl.when(fk).then(pl.col("hfq_factor").cast(pl.Float32)).otherwise(None)
    return d.with_columns(
        fk.alias("factor_known"),
        fac.alias("factor"),
        (pl.col("open") * fac).cast(pl.Float32).alias("adj_open"),
        (pl.col("high") * fac).cast(pl.Float32).alias("adj_high"),
        (pl.col("low") * fac).cast(pl.Float32).alias("adj_low"),
        (pl.col("close") * fac).cast(pl.Float32).alias("adj_close"),
        pl.col("amount").cast(pl.Float32).alias("turnover"),
    )


def compute_causal_ma(
    adj_close: np.ndarray,
    valid: np.ndarray,
    window: int,
) -> np.ndarray:
    """Compute strictly causal trailing `window`-day simple moving average of `adj_close`.

    For every `(s, d)`, averages `adj_close[s, u]` over valid days `u` in
    `[max(0, d - window + 1), d]`. Set to NaN wherever `~valid[s, d]`.
    """
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")
    s_cnt, t_cnt = adj_close.shape
    vals = np.where(valid & np.isfinite(adj_close), adj_close.astype(np.float64), 0.0)
    cnts = (valid & np.isfinite(adj_close)).astype(np.int32)

    cs_val = np.cumsum(vals, axis=1)
    cs_cnt = np.cumsum(cnts, axis=1)

    win_sum = cs_val.copy()
    win_cnt = cs_cnt.copy()
    if window < t_cnt:
        win_sum[:, window:] = cs_val[:, window:] - cs_val[:, :-window]
        win_cnt[:, window:] = cs_cnt[:, window:] - cs_cnt[:, :-window]

    ma = np.full((s_cnt, t_cnt), np.nan, dtype=np.float32)
    ok = valid & (win_cnt > 0)
    ma[ok] = (win_sum[ok] / win_cnt[ok]).astype(np.float32)
    return ma


@dataclass
class DensePanel:
    """Compact dense `[S, T]` arrays of causally adjusted daily OHLC + turnover for GPU rendering."""

    symbols: list[str]
    symbol_to_idx: dict[str, int]
    dates: list[dt.date]  # indexed by day_id (0 .. T-1)
    adj_open: np.ndarray   # float32 [S, T]
    adj_high: np.ndarray   # float32 [S, T]
    adj_low: np.ndarray    # float32 [S, T]
    adj_close: np.ndarray  # float32 [S, T]
    amount: np.ndarray     # float32 [S, T]  (成交额, split-invariant)
    valid: np.ndarray      # bool    [S, T]
    suspect: np.ndarray    # bool    [S, T]  (suspect_action flag -> window marked NaN)
    is_yizi: np.ndarray    # bool    [S, T]  (active flat limit-locked bar: high == low & valid)
    yizi_dir: np.ndarray   # int8    [S, T]  (+1 up-limit flat, -1 down-limit flat, 0 otherwise)
    max_date: dt.date
    audit_stats: dict[str, Any]

    @property
    def n_symbols(self) -> int:
        return len(self.symbols)

    @property
    def n_days(self) -> int:
        return len(self.dates)

    def ma(self, window: int) -> np.ndarray:
        return compute_causal_ma(self.adj_close, self.valid, window)

    def valid_window_mask(
        self,
        sym_idx: np.ndarray,
        day_idx: np.ndarray,
        window: int,
        min_valid_days: int,
    ) -> np.ndarray:
        """Exact boolean mask of whether each `(sym_idx, day_idx)` has >= `min_valid_days` valid days
        and zero `suspect_action` days in `[day_idx - window + 1, day_idx]`.
        """
        cs_cnt = np.cumsum(self.valid.astype(np.int32), axis=1)
        cs_sus = np.cumsum(self.suspect.astype(np.int32), axis=1)
        s = np.asarray(sym_idx, dtype=np.int64)
        d = np.asarray(day_idx, dtype=np.int64)
        if len(s) == 0:
            return np.zeros(0, dtype=bool)
        hi = cs_cnt[s, d]
        hi_sus = cs_sus[s, d]
        prev = d - window
        lo = np.where(prev >= 0, cs_cnt[s, np.maximum(prev, 0)], 0)
        lo_sus = np.where(prev >= 0, cs_sus[s, np.maximum(prev, 0)], 0)
        return ((hi - lo) >= min_valid_days) & ((hi_sus - lo_sus) == 0)


def load_dense_panel(max_date: dt.date = MAX_ALLOWED_DATE) -> DensePanel:
    """Load strictly pre-`max_date` daily OHLC + amount + as-of factor from `panel.parquet`.

    Rows with `factor_known == False` are strictly excluded from `valid` (never filled with 1.0).
    """
    if max_date > MAX_ALLOWED_DATE:
        raise ValueError(f"max_date {max_date} exceeds MAX_ALLOWED_DATE {MAX_ALLOWED_DATE}")
    if max_date >= SEALED_CUTOFF or max_date >= HOLDOUT_START:
        raise ValueError(f"max_date {max_date} violates holdout boundary")

    df = (
        public_scan(PANEL_PATH)
        .filter(pl.col("date") <= pl.lit(max_date))
        .select(
            "symbol",
            "date",
            "day_id",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "amount",
            "bars",
            "factor",
            "factor_known",
            "suspect_action",
            "ret1",
        )
        .collect(engine="streaming")
    )
    actual_max = df["date"].max()
    if actual_max is not None and actual_max > max_date:
        raise RuntimeError(f"Data boundary violation: got {actual_max} > {max_date}")

    symbols = sorted(df["symbol"].unique().to_list())
    sym_to_idx = {s: i for i, s in enumerate(symbols)}

    day_table = df.select("day_id", "date").unique().sort("day_id")
    day_ids_u = day_table["day_id"].to_numpy()
    dates_u = day_table["date"].to_list()
    t_cnt = int(day_ids_u.max()) + 1
    if len(day_ids_u) != t_cnt or int(day_ids_u[0]) != 0:
        raise RuntimeError("Unexpected non-contiguous day_id in panel.parquet")

    s_cnt = len(symbols)
    adj_open = np.zeros((s_cnt, t_cnt), dtype=np.float32)
    adj_high = np.zeros((s_cnt, t_cnt), dtype=np.float32)
    adj_low = np.zeros((s_cnt, t_cnt), dtype=np.float32)
    adj_close = np.zeros((s_cnt, t_cnt), dtype=np.float32)
    amount_arr = np.zeros((s_cnt, t_cnt), dtype=np.float32)
    valid = np.zeros((s_cnt, t_cnt), dtype=bool)
    suspect = np.zeros((s_cnt, t_cnt), dtype=bool)
    is_yizi = np.zeros((s_cnt, t_cnt), dtype=bool)
    yizi_dir = np.zeros((s_cnt, t_cnt), dtype=np.int8)

    sym_map_df = pl.DataFrame({"symbol": symbols, "sym_idx": np.arange(s_cnt, dtype=np.int32)})
    df = df.join(sym_map_df, on="symbol", how="left")

    si = df["sym_idx"].to_numpy()
    di = df["day_id"].to_numpy()
    o = df["open"].to_numpy().astype(np.float32, copy=False)
    h = df["high"].to_numpy().astype(np.float32, copy=False)
    l = df["low"].to_numpy().astype(np.float32, copy=False)
    c = df["close"].to_numpy().astype(np.float32, copy=False)
    amt = df["amount"].to_numpy().astype(np.float32, copy=False)
    bars = df["bars"].to_numpy()
    fac = df["factor"].to_numpy().astype(np.float32, copy=False)
    fk = df["factor_known"].to_numpy().astype(bool, copy=False)
    sus = df["suspect_action"].to_numpy().astype(bool, copy=False)
    ret1 = df["ret1"].to_numpy().astype(np.float32, copy=False)

    suspect[si[sus], di[sus]] = True

    # Strictly require factor_known == True and not suspect_action (never fill missing factor with 1.0)
    is_ok = (
        fk
        & (~sus)
        & (bars >= 200)
        & (amt > 0.0)
        & (o > 0.0)
        & (l > 0.0)
        & (h >= l)
        & (c > 0.0)
        & (fac > 0.0)
        & np.isfinite(o)
        & np.isfinite(h)
        & np.isfinite(l)
        & np.isfinite(c)
        & np.isfinite(amt)
        & np.isfinite(fac)
    )

    si_ok = si[is_ok]
    di_ok = di[is_ok]
    fac_ok = fac[is_ok]

    adj_open[si_ok, di_ok] = o[is_ok] * fac_ok
    adj_high[si_ok, di_ok] = h[is_ok] * fac_ok
    adj_low[si_ok, di_ok] = l[is_ok] * fac_ok
    adj_close[si_ok, di_ok] = c[is_ok] * fac_ok
    amount_arr[si_ok, di_ok] = amt[is_ok]
    valid[si_ok, di_ok] = True

    # Identify limit-locked flat bars (一字板: high == low on active trading days)
    flat_ok = h[is_ok] == l[is_ok]
    ret1_ok = ret1[is_ok]
    is_yizi[si_ok, di_ok] = flat_ok
    ydir = np.zeros(len(si_ok), dtype=np.int8)
    ydir[flat_ok & np.isfinite(ret1_ok) & (ret1_ok > 0.0)] = 1
    ydir[flat_ok & np.isfinite(ret1_ok) & (ret1_ok < 0.0)] = -1
    yizi_dir[si_ok, di_ok] = ydir

    n_rows = len(df)
    n_fmiss = int((~fk).sum())
    audit_stats = dict(
        total_rows=int(n_rows),
        valid_rows=int(is_ok.sum()),
        factor_missing_rows=n_fmiss,
        factor_missing_rate=float(n_fmiss / max(n_rows, 1)),
        suspect_action_rows=int(sus.sum()),
        halted_or_zero_amount_rows=int((amt <= 0.0).sum()),
        yizi_total_rows=int(flat_ok.sum()),
        yizi_up_rows=int((ydir == 1).sum()),
        yizi_down_rows=int((ydir == -1).sum()),
        yizi_rate=float(flat_ok.sum() / max(int(is_ok.sum()), 1)),
    )

    del df
    gc.collect()

    return DensePanel(
        symbols=symbols,
        symbol_to_idx=sym_to_idx,
        dates=dates_u,
        adj_open=adj_open,
        adj_high=adj_high,
        adj_low=adj_low,
        adj_close=adj_close,
        amount=amount_arr,
        valid=valid,
        suspect=suspect,
        is_yizi=is_yizi,
        yizi_dir=yizi_dir,
        max_date=actual_max,
        audit_stats=audit_stats,
    )


@dataclass
class FoldSplit:
    """Exact C0-aligned fold sample indices and targets for CNN + LightGBM."""

    fold_year: int
    val_year: int
    tr_sym_idx: np.ndarray     # int32 [N_tr]
    tr_day_id: np.ndarray      # int32 [N_tr]
    tr_label_end: np.ndarray   # int32 [N_tr]
    tr_raw_y: np.ndarray       # float32 [N_tr]  hold_resid5
    tr_bin_y: np.ndarray       # int64   [N_tr]  (hold_resid5 > 0)
    tr_rank_y: np.ndarray      # float32 [N_tr]  cross-sectional rank (for LightGBM)
    tr_row_pos: np.ndarray     # int64   [N_tr]
    tr_all_sym_idx: np.ndarray   # int32 [N_tr_all]
    tr_all_day_id: np.ndarray    # int32 [N_tr_all]
    tr_all_label_end: np.ndarray # int32 [N_tr_all]
    tr_all_bin_y: np.ndarray     # int64 [N_tr_all]
    va_sym_idx: np.ndarray     # int32 [N_va]
    va_day_id: np.ndarray      # int32 [N_va]
    va_raw_y: np.ndarray       # float32 [N_va]
    va_bin_y: np.ndarray       # int64   [N_va]
    va_rank_y: np.ndarray      # float32 [N_va]
    va_ex_mask: np.ndarray     # bool    [N_va]
    va_row_pos: np.ndarray     # int64   [N_va]
    va_keys: pl.DataFrame      # symbol, date, day_id
    n_total_rows: int


def build_fold_split(fold_year: int, panel: DensePanel) -> FoldSplit:
    """Build exact C0-aligned training & validation splits for `fold_year`."""
    max_fold_date = dt.date(fold_year - 1, 12, 31)
    if max_fold_date > MAX_ALLOWED_DATE or max_fold_date >= SEALED_CUTOFF:
        raise ValueError(f"fold_year={fold_year} violates strict pre-test boundary")

    e0_base = OUT / "l5" / "e0" / "cache" / "base_panel_2020_2024.parquet"
    src_path = e0_base if e0_base.exists() else PANEL_PATH
    meta_df = (
        public_scan(src_path)
        .filter(pl.col("date") <= pl.lit(max_fold_date))
        .select(
            "symbol",
            "date",
            "day_id",
            "label_end",
            "bars",
            "amount",
            "open",
            "close",
            "factor",
            "hold_resid5",
        )
        .collect(engine="streaming")
    )
    if src_path == PANEL_PATH:
        meta_df = meta_df.sort(["symbol", "date"])
    assert meta_df["date"].max() <= max_fold_date
    n_total = len(meta_df)

    tr_raw, va = split_masks_train_valid(meta_df, fold_year, embargo=EMBARGO)
    days = meta_df["day_id"].to_numpy()
    label_ends = meta_df["label_end"].to_numpy()
    tr = tr_raw & (days % 2 == 0)
    quality = (meta_df["bars"].to_numpy() >= 200) & (meta_df["amount"].to_numpy() > 0)
    hashes = meta_df.select(pl.struct("date", "symbol").hash(seed=SEED)).to_series().to_numpy()

    raw = meta_df["hold_resid5"].to_numpy()
    rank = cross_rank(days, raw, quality)
    eligible = quality & np.isfinite(raw)

    it = sample_rows(days, hashes, tr & eligible, cap=CAP)
    it_all = np.flatnonzero(tr_raw & eligible)
    it_all = it_all[np.argsort(days[it_all], kind="stable")]
    iv = np.flatnonzero(va & eligible)
    iv = iv[np.argsort(days[iv], kind="stable")]

    va_keys = meta_df.select("symbol", "date", "day_id")[iv]
    ex_mask_valid = execution_mask(
        va_keys,
        meta_df.select("symbol", "date", "day_id", "open", "close", "factor"),
    )

    ref_path = E0_PRED_DIR / f"fold{fold_year}_valid_ref.parquet"
    if ref_path.exists():
        ref = pl.read_parquet(ref_path)
        if not (
            len(ref) == len(va_keys)
            and ref["symbol"].equals(va_keys["symbol"])
            and ref["date"].equals(va_keys["date"])
            and ref["day_id"].equals(va_keys["day_id"])
            and np.array_equal(ref["ex_open_limit"].to_numpy(), ex_mask_valid)
        ):
            raise RuntimeError(f"Fold {fold_year} validation keys do not match C0 valid_ref.parquet!")

    sym_map_df = pl.DataFrame(
        {"symbol": panel.symbols, "sym_idx": np.arange(panel.n_symbols, dtype=np.int32)}
    )
    all_sym_idx = (
        meta_df.select("symbol")
        .join(sym_map_df, on="symbol", how="left")["sym_idx"]
        .to_numpy()
    )
    if np.any(all_sym_idx < 0):
        raise RuntimeError("Unmapped symbol encountered when aligning fold split to DensePanel")

    tr_raw_y = raw[it].astype(np.float32)
    tr_all_raw_y = raw[it_all].astype(np.float32)
    va_raw_y = raw[iv].astype(np.float32)

    split = FoldSplit(
        fold_year=fold_year,
        val_year=fold_year - 1,
        tr_sym_idx=all_sym_idx[it].astype(np.int32),
        tr_day_id=days[it].astype(np.int32),
        tr_label_end=label_ends[it].astype(np.int32),
        tr_raw_y=tr_raw_y,
        tr_bin_y=(tr_raw_y > 0.0).astype(np.int64),
        tr_rank_y=rank[it].astype(np.float32),
        tr_row_pos=it.astype(np.int64),
        tr_all_sym_idx=all_sym_idx[it_all].astype(np.int32),
        tr_all_day_id=days[it_all].astype(np.int32),
        tr_all_label_end=label_ends[it_all].astype(np.int32),
        tr_all_bin_y=(tr_all_raw_y > 0.0).astype(np.int64),
        va_sym_idx=all_sym_idx[iv].astype(np.int32),
        va_day_id=days[iv].astype(np.int32),
        va_raw_y=va_raw_y,
        va_bin_y=(va_raw_y > 0.0).astype(np.int64),
        va_rank_y=rank[iv].astype(np.float32),
        va_ex_mask=ex_mask_valid.astype(bool),
        va_row_pos=iv.astype(np.int64),
        va_keys=va_keys,
        n_total_rows=n_total,
    )
    del meta_df
    gc.collect()
    return split


def split_cnn_train_es(
    tr_day_id: np.ndarray,
    tr_label_end: np.ndarray,
    tr_window_valid: np.ndarray,
    tr_all_day_id: np.ndarray,
    tr_all_window_valid: np.ndarray,
    es_frac: float = ES_VAL_FRAC,
    purge_days: int = 12,
    allowed_tr_mask: np.ndarray | None = None,
    allowed_all_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Split training rows into CNN fit block and all-trading-day ES block (v1.1 §1).

    Per L5_IMG_PREREG_v1.1.md §1:
    - Early-stopping block (`es_idx`, indexing into `tr_all_*`) uses ALL trading days in
      the last 10% (`es_frac`) of the allowed training period.
    - Gradient-descent training block (`fit_idx`, indexing into `tr_*`, C0 even-day 1024/day)
      is purged by >= 12 trading days before `es_start_day` (`day_id <= es_start_day - purge_days - 1`,
      which guarantees both `es_start_day - day_id > 12` and `label_end < es_start_day - 6`).
    - Never touches the validation year.
    """
    tr_ok = tr_window_valid.copy()
    if allowed_tr_mask is not None:
        tr_ok &= allowed_tr_mask
    all_ok = tr_all_window_valid.copy()
    if allowed_all_mask is not None:
        all_ok &= allowed_all_mask

    all_pos = np.flatnonzero(all_ok)
    if len(all_pos) == 0:
        raise ValueError("No valid all-day training windows available for CNN ES split")

    uniq_all_days = np.unique(tr_all_day_id[all_pos])
    n_es_days = max(1, int(round(es_frac * len(uniq_all_days))))
    es_start_day = int(uniq_all_days[-n_es_days])

    es_mask = all_ok & (tr_all_day_id >= es_start_day)
    fit_mask = tr_ok & (tr_day_id <= (es_start_day - purge_days - 1)) & (tr_label_end < (es_start_day - EMBARGO))

    fit_idx = np.flatnonzero(fit_mask)
    es_idx = np.flatnonzero(es_mask)
    if len(fit_idx) == 0 or len(es_idx) == 0:
        raise ValueError(
            f"Empty CNN train/es split: fit={len(fit_idx)}, es={len(es_idx)}, es_start_day={es_start_day}"
        )

    info = dict(
        unique_all_train_days=int(len(uniq_all_days)),
        es_days=int(n_es_days),
        es_start_day_id=es_start_day,
        fit_max_day_id=int(tr_day_id[fit_idx].max()),
        fit_max_label_end=int(tr_label_end[fit_idx].max()),
        purge_gap_days=int(es_start_day - int(tr_day_id[fit_idx].max())),
        fit_rows=int(len(fit_idx)),
        es_rows=int(len(es_idx)),
    )
    return fit_idx, es_idx, info


def build_crossfit_blocks(
    tr_day_id: np.ndarray,
    tr_all_day_id: np.ndarray,
    n_blocks: int = 4,
    embargo_days: int = 12,
) -> list[dict[str, Any]]:
    """Partition training period into `n_blocks` contiguous time blocks with `embargo_days` gap.

    For each block `b`:
    - `pred_tr_mask`: C0 training rows belonging to block `b` (to receive OOF CNN predictions).
    - `allowed_tr_mask`: C0 training rows strictly >= `embargo_days` outside `[b_start, b_end]`.
    - `allowed_all_mask`: all-day training rows strictly >= `embargo_days` outside `[b_start, b_end]`.
    """
    uniq_days = np.unique(tr_all_day_id)
    day_blocks = np.array_split(uniq_days, n_blocks)
    blocks: list[dict[str, Any]] = []
    for b, b_days in enumerate(day_blocks):
        b_start = int(b_days[0])
        b_end = int(b_days[-1])
        pred_tr_mask = (tr_day_id >= b_start) & (tr_day_id <= b_end)
        allowed_tr_mask = (tr_day_id < (b_start - embargo_days)) | (tr_day_id > (b_end + embargo_days))
        allowed_all_mask = (tr_all_day_id < (b_start - embargo_days)) | (tr_all_day_id > (b_end + embargo_days))
        blocks.append(
            dict(
                block_id=b,
                b_start=b_start,
                b_end=b_end,
                pred_tr_mask=pred_tr_mask,
                allowed_tr_mask=allowed_tr_mask,
                allowed_all_mask=allowed_all_mask,
            )
        )
    return blocks
