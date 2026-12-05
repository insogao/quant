"""L7 NNOPT (`l7/nnopt/data_prep.py`) — Fast cached 89-feature dataset builder (2020–2024 & 2011–2019).

Strictly <= 2024-12-31 (`assert_max_date_le_2024` on every load).
Builds and caches under `D:\\quant\\research_reframe\\l7\\nnopt\\cache\\`:
1. `meta_2020_2024.parquet`: symbol, date, day_id, eligible, ex_open_limit, is_bse, size_group, sw_l1,
   hold_resid1, hold_resid5, hold_resid10, y_rank1, y_rank5, y_rank10, label_end_h5, label_end_h10, row_hash.
2. `x_raw_2020_2024.npy`: float32 `(N, 89)` — exact `BASE_74 + POS_15` (with 2019 daily_ext POS warm-up).
3. `x_rg_2020_2024.npy`: float32 `(N, 89)` — strictly causal per-day cross-sectional rank-gauss over
   `eligible(s, t)` ONLY (never conditioned on `isfinite(y)`), NaN preserved as NaN.
4. `mkt_state_2020_2024.parquet`: 6 causal daily market-state scalars (`<= t`):
   `mkt_ew_vol20, mkt_cs_disp, mkt_breadth, mkt_amt_z, mkt_ew_ret5, mkt_ew_ret20`.
5. On-demand 2011–2019 daily-only cache (`meta_2011_2019.parquet`, `x_raw_2011_2019.npy`,
   `x_rg_2011_2019.npy`, `mkt_state_2011_2019.parquet`) for L4-pre and N4 pretraining.
"""
from __future__ import annotations

from research_reframe.common.config import apply_cpu_env_defaults

apply_cpu_env_defaults(polars_threads=10)

import datetime as dt
import gc
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from scipy import stats as sp_stats

from research_reframe.common.config import MAX_ALLOWED_DATE, PANEL_PATH, REFRAME_ROOT, SW_PIT_PATH, assert_max_date_le_2024
from research_reframe.common.data import DAILY_EXT_PATH, attach_sw_pit_unified, is_bse_expr
from research_reframe.common.resources import tree_rss_gib
from research_reframe.common.walkforward import FC_START_DEFAULT, compute_label_end_dates
from research_reframe.dataset import CLASSIC, FILTERS, SCALES, add_filters
from research_reframe.l4.grid_metrics import execution_mask
from research_reframe.l5.e0.features import BASE_74
from research_reframe.l5.img.config import MIN_VALID_FRAC
from research_reframe.l5.img.data import compute_causal_ma
from research_reframe.l5.img.stage_a_pos import POS_WINDOWS
from research_reframe.l7.nnopt.step0_audit import C1_POS_89, DAILY_62, INTRADAY_27, POS_15
from research_reframe.ranking_v2 import SEED

NNOPT_DIR = REFRAME_ROOT / "l7" / "nnopt"
CACHE_DIR = NNOPT_DIR / "cache"

META_2024_PATH = CACHE_DIR / "meta_2020_2024.parquet"
X_RAW_2024_PATH = CACHE_DIR / "x_raw_2020_2024.npy"
X_RG_2024_PATH = CACHE_DIR / "x_rg_2020_2024.npy"
MKT_2024_PATH = CACHE_DIR / "mkt_state_2020_2024.parquet"

META_2019_PATH = CACHE_DIR / "meta_2011_2019.parquet"
X_RAW_2019_PATH = CACHE_DIR / "x_raw_2011_2019.npy"
X_RG_2019_PATH = CACHE_DIR / "x_rg_2011_2019.npy"
MKT_2019_PATH = CACHE_DIR / "mkt_state_2011_2019.parquet"

MKT_STATE_COLS: tuple[str, ...] = (
    "mkt_ew_vol20",
    "mkt_cs_disp",
    "mkt_breadth",
    "mkt_amt_z",
    "mkt_ew_ret5",
    "mkt_ew_ret20",
)


def _compute_rank_gauss_by_day(
    X_raw: np.ndarray,
    day_ids: np.ndarray,
    eligible: np.ndarray,
) -> np.ndarray:
    """Strictly causal per-day rank-gauss (`norm.ppf((rank - 0.5) / n)`), computed ONLY over
    contemporaneous `eligible` stocks. Non-finite entries remain `NaN` (no cross-day leak!).
    """
    N, P = X_raw.shape
    X_rg = np.full((N, P), np.nan, dtype=np.float32)

    # Group row indices by day_id (only eligible rows participate in ranking!)
    order = np.argsort(day_ids, kind="mergesort")
    d_ord = day_ids[order]
    splits = np.flatnonzero(d_ord[1:] != d_ord[:-1]) + 1
    starts = np.r_[0, splits]
    ends = np.r_[splits, N]

    for st, en in zip(starts, ends):
        rows = order[st:en]
        el_rows = rows[eligible[rows]]
        if len(el_rows) < 5:
            continue
        block = X_raw[el_rows]  # (M, P)
        out_blk = np.full(block.shape, np.nan, dtype=np.float32)
        for j in range(P):
            col = block[:, j]
            ok = np.isfinite(col)
            m = int(ok.sum())
            if m < 5:
                continue
            rk = sp_stats.rankdata(col[ok], method="average")
            u = np.clip((rk - 0.5) / float(m), 1e-4, 1.0 - 1e-4)
            out_blk[ok, j] = sp_stats.norm.ppf(u).astype(np.float32)
        X_rg[el_rows] = out_blk
    return X_rg


def _cross_rank_target_by_day(y_raw: np.ndarray, day_ids: np.ndarray, eligible: np.ndarray) -> np.ndarray:
    """Daily cross-sectional centered rank target in `[-0.5, 0.5]` matching `ranking_v2.cross_rank`."""
    N = len(y_raw)
    out = np.full(N, np.nan, dtype=np.float32)
    order = np.argsort(day_ids, kind="mergesort")
    d_ord = day_ids[order]
    splits = np.flatnonzero(d_ord[1:] != d_ord[:-1]) + 1
    starts = np.r_[0, splits]
    ends = np.r_[splits, N]
    for st, en in zip(starts, ends):
        rows = order[st:en]
        ok = eligible[rows] & np.isfinite(y_raw[rows])
        m = int(ok.sum())
        if m < 5:
            continue
        sel = rows[ok]
        rk = sp_stats.rankdata(y_raw[sel], method="average")
        out[sel] = ((rk - 1.0) / float(m - 1) - 0.5).astype(np.float32)
    return out


def _compute_pos_15_stitched(
    pan_df: pl.DataFrame,
    include_2019_warmup: bool = True,
) -> np.ndarray:
    """Compute exact 15 causal POS features (`POS_15`) aligned row-for-row with `pan_df`.

    When `include_2019_warmup=True`, prepends `2018-06..2019-12` from `daily_ext_2011_2019.parquet`
    (verified 100.00% hfq continuity across 3,748/3,748 symbols in Step 0a).
    """
    pan_sub = pan_df.select(
        "symbol",
        "date",
        pl.col("high").cast(pl.Float64),
        pl.col("low").cast(pl.Float64),
        pl.col("close").cast(pl.Float64),
        pl.col("amount").cast(pl.Float64),
        pl.col("factor").cast(pl.Float64),
        pl.col("suspect_action").fill_null(False).cast(pl.Boolean),
    )
    if include_2019_warmup:
        ext_sub = (
            pl.scan_parquet(DAILY_EXT_PATH)
            .filter(pl.col("date") >= dt.date(2018, 6, 1))
            .select(
                "symbol",
                "date",
                pl.col("high").cast(pl.Float64),
                pl.col("low").cast(pl.Float64),
                pl.col("close").cast(pl.Float64),
                pl.col("amount").cast(pl.Float64),
                pl.col("adj_factor").cast(pl.Float64).alias("factor"),
                pl.col("suspect_action_v2").fill_null(False).cast(pl.Boolean).alias("suspect_action"),
            )
            .collect(engine="streaming")
        )
        assert_max_date_le_2024(ext_sub, "pos_warmup_ext")
        comb = pl.concat([ext_sub, pan_sub], how="vertical").sort(["symbol", "date"])
        del ext_sub
    else:
        comb = pan_sub.sort(["symbol", "date"])

    dates = sorted(comb["date"].unique().to_list())
    syms = sorted(comb["symbol"].unique().to_list())
    d_map = {d: i for i, d in enumerate(dates)}
    s_map = {s: i for i, s in enumerate(syms)}
    S, T = len(syms), len(dates)

    adj_h = np.full((S, T), np.nan, dtype=np.float32)
    adj_l = np.full((S, T), np.nan, dtype=np.float32)
    adj_c = np.full((S, T), np.nan, dtype=np.float32)
    valid = np.zeros((S, T), dtype=bool)
    suspect = np.zeros((S, T), dtype=bool)

    si_c = comb["symbol"].replace_strict(s_map).to_numpy().astype(np.int32)
    ti_c = comb["date"].replace_strict(d_map).to_numpy().astype(np.int32)
    fac = comb["factor"].to_numpy()
    hi = comb["high"].to_numpy() * fac
    lo = comb["low"].to_numpy() * fac
    cl = comb["close"].to_numpy() * fac
    amt = comb["amount"].to_numpy()
    sus = comb["suspect_action"].to_numpy().astype(bool)

    ok = np.isfinite(hi) & np.isfinite(lo) & np.isfinite(cl) & (cl > 0) & np.isfinite(amt) & (amt > 0) & np.isfinite(fac) & (fac > 0)
    adj_h[si_c, ti_c] = hi.astype(np.float32)
    adj_l[si_c, ti_c] = lo.astype(np.float32)
    adj_c[si_c, ti_c] = cl.astype(np.float32)
    valid[si_c, ti_c] = ok
    suspect[si_c, ti_c] = sus
    del comb

    cs_val = np.cumsum(valid.astype(np.int32), axis=1)
    cs_sus = np.cumsum(suspect.astype(np.int32), axis=1)
    hi_t = torch.from_numpy(np.where(valid, adj_h, -np.inf).astype(np.float32)).unsqueeze(1)
    neg_lo_t = torch.from_numpy(np.where(valid, -adj_l, -np.inf).astype(np.float32)).unsqueeze(1)

    si_p = pan_df["symbol"].replace_strict(s_map).to_numpy().astype(np.int32)
    ti_p = pan_df["date"].replace_strict(d_map).to_numpy().astype(np.int32)

    out = np.full((len(pan_df), len(POS_15)), np.nan, dtype=np.float32)
    col_i = 0
    for w in POS_WINDOWS:
        min_days = int(math.ceil(MIN_VALID_FRAC * w - 1e-12))
        win_cnt = cs_val.copy()
        win_sus = cs_sus.copy()
        if w < T:
            win_cnt[:, w:] = cs_val[:, w:] - cs_val[:, :-w]
            win_sus[:, w:] = cs_sus[:, w:] - cs_sus[:, :-w]
        win_ok = valid & (win_cnt >= min_days) & (win_sus == 0)

        max_h = F.max_pool1d(F.pad(hi_t, (w - 1, 0), value=-float("inf")), kernel_size=w, stride=1).squeeze(1).numpy()
        min_l = (-F.max_pool1d(F.pad(neg_lo_t, (w - 1, 0), value=-float("inf")), kernel_size=w, stride=1).squeeze(1)).numpy()
        ma_w = compute_causal_ma(adj_c, valid, w)

        span = max_h - min_l
        pr = np.full((S, T), np.nan, dtype=np.float32)
        ok_r = win_ok & np.isfinite(span) & (span > 1e-12)
        pr[ok_r] = ((adj_c[ok_r] - min_l[ok_r]) / span[ok_r]).astype(np.float32)

        ph = np.full((S, T), np.nan, dtype=np.float32)
        ok_h = win_ok & np.isfinite(max_h) & (max_h > 0.0)
        ph[ok_h] = (adj_c[ok_h] / max_h[ok_h] - 1.0).astype(np.float32)

        pm = np.full((S, T), np.nan, dtype=np.float32)
        ok_m = win_ok & np.isfinite(ma_w) & (ma_w > 0.0)
        pm[ok_m] = (adj_c[ok_m] / ma_w[ok_m] - 1.0).astype(np.float32)

        out[:, col_i] = pr[si_p, ti_p]
        out[:, col_i + 1] = ph[si_p, ti_p]
        out[:, col_i + 2] = pm[si_p, ti_p]
        col_i += 3

    del adj_h, adj_l, adj_c, valid, suspect, hi_t, neg_lo_t
    gc.collect()
    return out


def _compute_causal_market_state(df: pl.DataFrame, eligible_col: str = "eligible") -> pl.DataFrame:
    """Compute the 6 strictly causal daily market-state scalars (`<= t`) over contemporaneous eligible stocks."""
    daily = (
        df.filter(pl.col(eligible_col))
        .group_by("date")
        .agg(
            pl.col("ret1").cast(pl.Float64).filter(pl.col("ret1").is_finite()).mean().alias("_ew_ret1"),
            pl.col("ret1").cast(pl.Float64).filter(pl.col("ret1").is_finite()).std().alias("mkt_cs_disp"),
            (pl.col("ret1").cast(pl.Float64).filter(pl.col("ret1").is_finite()) > 0.0).mean().alias("mkt_breadth"),
            pl.col("amount").cast(pl.Float64).sum().log1p().alias("_log_mkt_amt"),
        )
        .sort("date")
        .with_columns(
            pl.col("_ew_ret1").rolling_std(20, min_samples=10).alias("mkt_ew_vol20"),
            ((pl.col("_ew_ret1") + 1.0).log().rolling_sum(5, min_samples=5).exp() - 1.0).alias("mkt_ew_ret5"),
            ((pl.col("_ew_ret1") + 1.0).log().rolling_sum(20, min_samples=15).exp() - 1.0).alias("mkt_ew_ret20"),
            (
                (pl.col("_log_mkt_amt") - pl.col("_log_mkt_amt").rolling_mean(60, min_samples=20))
                / (pl.col("_log_mkt_amt").rolling_std(60, min_samples=20) + 1e-8)
            ).alias("mkt_amt_z"),
        )
        .select("date", *[pl.col(c).cast(pl.Float32) for c in MKT_STATE_COLS])
    )
    return daily


def build_or_load_2020_2024_cache(force: bool = False) -> dict[str, Any]:
    """Build or load the cached `2020–2024` 89-feature NNOPT dataset (raw + rank-gauss + targets + market state)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if (
        not force
        and META_2024_PATH.exists()
        and X_RAW_2024_PATH.exists()
        and X_RG_2024_PATH.exists()
        and MKT_2024_PATH.exists()
    ):
        meta = pl.read_parquet(META_2024_PATH)
        assert_max_date_le_2024(meta, "nnopt_meta_2020_2024_cache")
        mkt = pl.read_parquet(MKT_2024_PATH)
        x_raw = np.load(X_RAW_2024_PATH, mmap_mode="r")
        x_rg = np.load(X_RG_2024_PATH, mmap_mode="r")
        return {"meta": meta, "mkt_state": mkt, "x_raw": x_raw, "x_rg": x_rg}

    t0 = time.perf_counter()
    print("[NNOPT DataPrep] Building 2020–2024 89-feature cache (raw + rank-gauss + multi-task labels)...", flush=True)
    need_cols = sorted(
        set(
            [
                "symbol", "date", "day_id", "label_end", "bars", "amount", "open", "high", "low", "close",
                "factor", "prev_close", "suspect_action", "size_group", "log_amount", "rv",
                "hold_resid1", "hold_resid5", *CLASSIC,
            ]
        )
    )
    df = (
        pl.scan_parquet(PANEL_PATH)
        .filter(pl.col("date") <= pl.lit(MAX_ALLOWED_DATE))
        .select(need_cols)
        .sort(["symbol", "date"])
        .collect(engine="streaming")
    )
    assert_max_date_le_2024(df, "nnopt_panel_build")
    # Attach unified PIT sw_l1 (identical to common.data)
    sw_df = pl.read_parquet(SW_PIT_PATH).filter(pl.col("start_date") <= pl.lit(MAX_ALLOWED_DATE))
    df = attach_sw_pit_unified(df, sw_df)

    # Recompute strictly pre-2025 `hold_resid1`, `hold_resid5`, `hold_resid10` so no 2025 boundary rows ever bleed in!
    df = df.sort(["symbol", "date"]).with_columns(
        (pl.col("open").cast(pl.Float64) * pl.col("factor").cast(pl.Float64)).alias("_ao"),
        ((pl.col("bars") >= 200) & (pl.col("amount") > 0)).alias("eligible"),
        is_bse_expr("symbol").alias("is_bse"),
    )
    for h in (1, 5, 10):
        contig = pl.col("day_id").shift(-(h + 1)).over("symbol") - pl.col("day_id") == (h + 1)
        bad = pl.any_horizontal([pl.col("suspect_action").shift(-k).over("symbol").fill_null(True) for k in range(1, h + 2)])
        ok_h = contig & (~bad)
        raw_h = pl.when(ok_h).then(pl.col("_ao").shift(-(h + 1)).over("symbol") / pl.col("_ao").shift(-1).over("symbol") - 1.0).otherwise(None)
        df = df.with_columns(raw_h.alias(f"_he{h}")).with_columns(
            (pl.col(f"_he{h}") - pl.col(f"_he{h}").mean().over("date")).cast(pl.Float32).alias(f"hold_resid{h}")
        )

    # Compute exact ex_open_limit execution mask (matching l4.grid_metrics.execution_mask verbatim)
    # Only rows with valid next trading day (`hold_resid5` finite, >= 2021-06-01) need evaluation eligibility;
    # never used as a model input or prediction-time filter!
    ex_mask = np.zeros(len(df), dtype=bool)
    eval_rows = np.flatnonzero(
        (df["date"].to_numpy() >= np.datetime64("2021-06-01"))
        & df["eligible"].to_numpy()
        & np.isfinite(df["hold_resid5"].to_numpy())
    )
    if len(eval_rows) > 0:
        mkt_sub = df.filter(pl.col("date") >= dt.date(2021, 5, 1)).select("symbol", "date", "day_id", "open", "close", "factor")
        keys_sub = df.select("symbol", "date", "day_id")[eval_rows]
        ex_mask[eval_rows] = execution_mask(keys_sub, mkt_sub)
        del mkt_sub, keys_sub
    df = df.with_columns(
        pl.Series("ex_open_limit", ex_mask, dtype=pl.Boolean),
        pl.struct("date", "symbol").hash(seed=SEED).alias("row_hash"),
    )

    # Compute exact label_end_dates for h5 (offset=6) and h10 (offset=11)
    cal = np.sort(df["date"].unique().to_numpy()).astype("datetime64[D]")
    r_dates = df["date"].to_numpy().astype("datetime64[D]")
    led_h5 = compute_label_end_dates(r_dates, cal, horizon_trading_days=6)
    led_h10 = compute_label_end_dates(r_dates, cal, horizon_trading_days=11)

    # Compute daily cross-sectional rank targets over eligible rows
    day_ids_np = df["day_id"].to_numpy().astype(np.int32)
    elig_np = df["eligible"].to_numpy().astype(bool)
    y_rank1 = _cross_rank_target_by_day(df["hold_resid1"].to_numpy().astype(np.float64), day_ids_np, elig_np)
    y_rank5 = _cross_rank_target_by_day(df["hold_resid5"].to_numpy().astype(np.float64), day_ids_np, elig_np)
    y_rank10 = _cross_rank_target_by_day(df["hold_resid10"].to_numpy().astype(np.float64), day_ids_np, elig_np)

    # Compute 6 causal market-state scalars
    mkt_df = _compute_causal_market_state(df, "eligible")
    mkt_df.write_parquet(MKT_2024_PATH, compression="zstd")

    # Build exact 89-feature raw matrix: BASE_74 (CLASSIC + FILTERS) + POS_15 (with 2019 daily_ext warmup!)
    print("  [NNOPT DataPrep] Computing BASE_74 + POS_15 (with 2019 warm-up)...", flush=True)
    filt = add_filters(df.select("symbol", "date", "ret1", "log_amount", "rv"))
    assert df["symbol"].equals(filt["symbol"]) and df["date"].equals(filt["date"])

    N = len(df)
    X_raw = np.empty((N, len(C1_POS_89)), dtype=np.float32)
    n_cl = len(CLASSIC)
    n_fl = len(FILTERS)
    X_raw[:, :n_cl] = df.select(CLASSIC).to_numpy().astype(np.float32, copy=False)
    X_raw[:, n_cl : n_cl + n_fl] = filt.select(FILTERS).to_numpy().astype(np.float32, copy=False)
    del filt
    gc.collect()

    pos_mat = _compute_pos_15_stitched(df, include_2019_warmup=True)
    X_raw[:, n_cl + n_fl :] = pos_mat
    del pos_mat
    X_raw[~np.isfinite(X_raw)] = np.nan
    np.save(X_RAW_2024_PATH, X_raw)
    print(f"  [NNOPT DataPrep] Saved x_raw {X_raw.shape} ({X_RAW_2024_PATH.stat().st_size / 2**30:.2f} GiB, RSS={tree_rss_gib():.2f} GiB)", flush=True)

    # Compute strictly causal per-day rank-gauss matrix over `eligible` ONLY
    print("  [NNOPT DataPrep] Computing per-day rank-gauss matrix (eligible <= t only)...", flush=True)
    X_rg = _compute_rank_gauss_by_day(X_raw, day_ids_np, elig_np)
    np.save(X_RG_2024_PATH, X_rg)
    del X_raw, X_rg
    gc.collect()

    meta = df.select(
        "symbol", "date", "day_id", "eligible", "ex_open_limit", "is_bse", "size_group", "sw_l1",
        "hold_resid1", "hold_resid5", "hold_resid10", "row_hash",
    ).with_columns(
        pl.Series("y_rank1", y_rank1, dtype=pl.Float32),
        pl.Series("y_rank5", y_rank5, dtype=pl.Float32),
        pl.Series("y_rank10", y_rank10, dtype=pl.Float32),
        pl.Series("label_end_h5", led_h5).cast(pl.Date),
        pl.Series("label_end_h10", led_h10).cast(pl.Date),
    )
    assert_max_date_le_2024(meta, "nnopt_meta_2020_2024_out")
    meta.write_parquet(META_2024_PATH, compression="zstd")
    del df
    gc.collect()
    print(f"[NNOPT DataPrep] 2020–2024 cache complete in {time.perf_counter()-t0:.1f}s (RSS={tree_rss_gib():.2f} GiB).", flush=True)
    return {
        "meta": meta,
        "mkt_state": mkt_df,
        "x_raw": np.load(X_RAW_2024_PATH, mmap_mode="r"),
        "x_rg": np.load(X_RG_2024_PATH, mmap_mode="r"),
    }


def build_or_load_2011_2019_pretrain_cache(force: bool = False) -> dict[str, Any]:
    """Build or load the `2011–2019` 89-feature pretraining cache (62 daily features + 27 intraday NaN)
    for L4-pre and N4 pretraining (`L7_NNOPT_SYNTHESIS_v0.2.md` §0b, §2, §3)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if (
        not force
        and META_2019_PATH.exists()
        and X_RAW_2019_PATH.exists()
        and X_RG_2019_PATH.exists()
        and MKT_2019_PATH.exists()
    ):
        meta = pl.read_parquet(META_2019_PATH)
        assert_max_date_le_2024(meta, "nnopt_meta_2011_2019_cache")
        mkt = pl.read_parquet(MKT_2019_PATH)
        return {
            "meta": meta,
            "mkt_state": mkt,
            "x_raw": np.load(X_RAW_2019_PATH, mmap_mode="r"),
            "x_rg": np.load(X_RG_2019_PATH, mmap_mode="r"),
        }

    t0 = time.perf_counter()
    print("[NNOPT DataPrep] Building 2011–2019 daily-only pretrain cache (62 daily + 27 intraday NaN)...", flush=True)
    df = (
        pl.scan_parquet(DAILY_EXT_PATH)
        .filter(pl.col("is_tradable") & (pl.col("amount") > 0))
        .select(
            "symbol", "date", "day_id", "open", "high", "low", "close", "volume", "amount",
            pl.col("adj_factor").cast(pl.Float64).alias("factor"),
            pl.col("suspect_action_v2").fill_null(False).cast(pl.Boolean).alias("suspect_action"),
            "sw_l1",
        )
        .sort(["symbol", "date"])
        .collect(engine="streaming")
    )
    assert_max_date_le_2024(df, "nnopt_ext_2011_2019")

    # Compute exact 11 daily classic + 36 daily filters (matching dataset.py formulas verbatim!)
    df = df.with_columns(
        pl.col("close").shift(1).over("symbol").alias("prev_close"),
        (pl.col("factor") / pl.col("factor").shift(1).over("symbol")).fill_null(1.0).alias("_fr"),
        (pl.col("open").cast(pl.Float64) * pl.col("factor").cast(pl.Float64)).alias("_ao"),
        pl.lit(True).alias("eligible"),
    ).with_columns(
        pl.when(~pl.col("suspect_action")).then(pl.col("close") / pl.col("prev_close") * pl.col("_fr") - 1.0).alias("ret1"),
        pl.when(~pl.col("suspect_action")).then(pl.col("open") / pl.col("prev_close") * pl.col("_fr") - 1.0).alias("overnight"),
        (pl.col("close") / pl.col("open") - 1.0).alias("intraday"),
        (pl.col("high") / pl.col("low") - 1.0).alias("range"),
        pl.when((pl.col("high") - pl.col("low")).abs() > 1e-12)
        .then((pl.col("close") - pl.col("low")) / (pl.col("high") - pl.col("low")))
        .otherwise(None)
        .alias("close_location"),
        pl.col("amount").log1p().alias("log_amount"),
    )
    for n in (5, 20):
        df = df.with_columns(
            ((pl.col("ret1") + 1.0).log().rolling_sum(n, min_samples=n).over("symbol").exp() - 1.0).alias(f"ret{n}"),
            pl.col("ret1").rolling_std(n, min_samples=n).over("symbol").alias(f"vol{n}"),
        )
    df = df.with_columns(
        pl.col("amount").rolling_mean(20, min_samples=10).over("symbol").alias("size_proxy"),
        pl.col("volume").rolling_mean(20, min_samples=10).over("symbol").alias("volume20"),
    ).with_columns(
        (pl.col("amount") / pl.col("size_proxy") - 1.0).alias("amount_ratio"),
        (pl.col("volume") / pl.col("volume20") - 1.0).alias("volume_ratio"),
    )
    # Daily multi-scale filters (ret1, log_amount)
    for s in ("ret1", "log_amount"):
        for n in SCALES:
            mn = pl.col(s).rolling_mean(n, min_samples=n).over("symbol")
            sd = pl.col(s).rolling_std(n, min_samples=n).over("symbol")
            ema = pl.col(s).ewm_mean(span=n, adjust=False, min_samples=n, ignore_nulls=False).over("symbol")
            fast = pl.col(s).ewm_mean(span=max(1, n // 2), adjust=False, min_samples=n, ignore_nulls=False).over("symbol")
            df = df.with_columns(
                ema.cast(pl.Float32).alias(f"{s}_ema{n}"),
                (fast - ema).cast(pl.Float32).alias(f"{s}_diff{n}"),
                ((pl.col(s) - mn) / (sd + 1e-8)).cast(pl.Float32).alias(f"{s}_z{n}"),
            )

    # Labels (hold_resid1, hold_resid5, hold_resid10) strictly within 2011–2019
    for h in (1, 5, 10):
        contig = pl.col("day_id").shift(-(h + 1)).over("symbol") - pl.col("day_id") == (h + 1)
        bad = pl.any_horizontal([pl.col("suspect_action").shift(-k).over("symbol").fill_null(True) for k in range(1, h + 2)])
        raw_h = pl.when(contig & (~bad)).then(pl.col("_ao").shift(-(h + 1)).over("symbol") / pl.col("_ao").shift(-1).over("symbol") - 1.0).otherwise(None)
        df = df.with_columns(raw_h.alias(f"_he{h}")).with_columns(
            (pl.col(f"_he{h}") - pl.col(f"_he{h}").mean().over("date")).cast(pl.Float32).alias(f"hold_resid{h}")
        )

    mkt_df = _compute_causal_market_state(df, "eligible")
    mkt_df.write_parquet(MKT_2019_PATH, compression="zstd")

    pos_mat = _compute_pos_15_stitched(df, include_2019_warmup=False)
    N = len(df)
    X_raw = np.full((N, len(C1_POS_89)), np.nan, dtype=np.float32)
    daily_set = set(DAILY_62)
    pos_map = {nm: idx for idx, nm in enumerate(POS_15)}
    for j, cname in enumerate(C1_POS_89):
        if cname not in daily_set:
            continue  # 27 intraday features stay NaN in 2011–2019!
        if cname in pos_map:
            X_raw[:, j] = pos_mat[:, pos_map[cname]]
        else:
            X_raw[:, j] = df[cname].to_numpy().astype(np.float32, copy=False)
    del pos_mat
    X_raw[~np.isfinite(X_raw)] = np.nan
    np.save(X_RAW_2019_PATH, X_raw)

    day_ids_np = df["day_id"].to_numpy().astype(np.int32)
    elig_np = np.ones(N, dtype=bool)
    X_rg = _compute_rank_gauss_by_day(X_raw, day_ids_np, elig_np)
    np.save(X_RG_2019_PATH, X_rg)
    del X_raw, X_rg
    gc.collect()

    cal = np.sort(df["date"].unique().to_numpy()).astype("datetime64[D]")
    r_dates = df["date"].to_numpy().astype("datetime64[D]")
    led_h5 = compute_label_end_dates(r_dates, cal, horizon_trading_days=6)
    led_h10 = compute_label_end_dates(r_dates, cal, horizon_trading_days=11)

    y_rank1 = _cross_rank_target_by_day(df["hold_resid1"].to_numpy().astype(np.float64), day_ids_np, elig_np)
    y_rank5 = _cross_rank_target_by_day(df["hold_resid5"].to_numpy().astype(np.float64), day_ids_np, elig_np)
    y_rank10 = _cross_rank_target_by_day(df["hold_resid10"].to_numpy().astype(np.float64), day_ids_np, elig_np)

    meta = df.select("symbol", "date", "day_id", "eligible", "sw_l1", "hold_resid1", "hold_resid5", "hold_resid10").with_columns(
        pl.Series("y_rank1", y_rank1, dtype=pl.Float32),
        pl.Series("y_rank5", y_rank5, dtype=pl.Float32),
        pl.Series("y_rank10", y_rank10, dtype=pl.Float32),
        pl.Series("label_end_h5", led_h5).cast(pl.Date),
        pl.Series("label_end_h10", led_h10).cast(pl.Date),
    )
    meta.write_parquet(META_2019_PATH, compression="zstd")
    del df
    gc.collect()
    print(f"[NNOPT DataPrep] 2011–2019 pretrain cache complete in {time.perf_counter()-t0:.1f}s (RSS={tree_rss_gib():.2f} GiB).", flush=True)
    return {
        "meta": meta,
        "mkt_state": mkt_df,
        "x_raw": np.load(X_RAW_2019_PATH, mmap_mode="r"),
        "x_rg": np.load(X_RG_2019_PATH, mmap_mode="r"),
    }


if __name__ == "__main__":
    build_or_load_2020_2024_cache()
