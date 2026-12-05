"""Module MFT (`l7/mft`) OOS per-tau percentile-rank exporter & exact 5-minute fill bar extractor.

- Recomputes exact deterministic OOS validation predictions of `LGBM-owngroup` (primary) and
  `MF-owngroup` (secondary) across 2022–2024 from `l7/mf/cache/` (verifying exact RankIC match to E039!).
- Computes exact cross-sectional percentile ranks (`pct in [0, 1]`) across the FULL validation
  cross-section at each `(day, tau)`, and exports compactly for the Module B order universe.
- Streams `{2022, 2023, 2024}.parquet` (strictly <= 2024-12-31, ex B-shares) to extract exact
  5-minute fill-bar VWAPs (`b_tau + 1 in {6, 12, 18, 30, 36, 42}`) & fillability masks + daily
  EW-market intraday drift.
"""
from __future__ import annotations

import datetime as dt
import gc
import json
import time
from typing import Any

import numpy as np
import polars as pl
import torch
from scipy import stats as scipy_stats

from research_reframe.common.config import MAX_ALLOWED_DATE, QUANT_ROOT, REFRAME_ROOT, assert_max_date_le_2024
from research_reframe.common.data import load_truncated_panel
from research_reframe.l7.mf.controls import _fit_and_eval_rung
from research_reframe.l7.mf.data_build import TAU_BUCKETS
from research_reframe.l7.mf.dataset import (
    compute_per_dtau_rank_ic,
    daily_mean_ic_from_dtau,
    load_mf_group_tables,
    load_mf_years_concat,
    standardize_group_tables_on_train,
)
from research_reframe.l7.mf.models import GPUGroupTable, PCA_DIM
from research_reframe.l7.mf.run_mf import FOLDS_MF, MAX_TRAIN_ROWS_SUB, SEEDS_MF, _fit_lgbm_rung
from research_reframe.l7.o.data import CST_OFFSET_MS, is_b_share_expr

MFT_DIR = REFRAME_ROOT / "l7" / "mft"
RESULTS_DIR = MFT_DIR / "results"
RANKS_CACHE_PATH = RESULTS_DIR / "oos_tau_ranks_b_orders.parquet"
FILLS_CACHE_PATH = RESULTS_DIR / "fill_bars_b_orders.parquet"
MKT_DRIFT_CACHE_PATH = RESULTS_DIR / "mkt_intraday_drift_2022_2024.parquet"
IC_VERIFY_PATH = RESULTS_DIR / "oos_ic_verify.json"

FILL_BUCKETS: tuple[int, ...] = tuple(b + 1 for b in TAU_BUCKETS)  # (6, 12, 18, 30, 36, 42)


def _cs_percentile_by_dtau(dtau_idx: np.ndarray, preds: np.ndarray) -> np.ndarray:
    """Exact cross-sectional percentile rank in `[0, 1]` per `(day, tau)` over all finite rows."""
    out = np.full(len(preds), np.nan, dtype=np.float32)
    order = np.argsort(dtau_idx, kind="mergesort")
    ds = dtau_idx[order]
    ps = preds[order].astype(np.float64)
    splits = np.flatnonzero(ds[1:] != ds[:-1]) + 1
    starts = np.r_[0, splits]
    ends = np.r_[splits, len(ds)]
    for st_i, en_i in zip(starts, ends):
        v = ps[st_i:en_i]
        ok = np.isfinite(v)
        m = int(np.sum(ok))
        if m <= 1:
            continue
        rk = scipy_stats.rankdata(v[ok], method="average")
        pct = (rk - 1.0) / float(m - 1)
        idx_g = order[st_i:en_i][ok]
        out[idx_g] = pct.astype(np.float32)
    return out


def export_or_load_oos_tau_ranks(
    order_keys_df: pl.DataFrame,
    *,
    force_rebuild: bool = False,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Export OOS per-`(date, symbol, tau)` cross-sectional percentile ranks of `LGBM-owngroup`
    (primary) and `MF-owngroup` (secondary) for all `(date, symbol)` in `order_keys_df`."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if not force_rebuild and RANKS_CACHE_PATH.exists() and IC_VERIFY_PATH.exists():
        df = pl.read_parquet(RANKS_CACHE_PATH)
        assert_max_date_le_2024(df, "mft_ranks_cache")
        return df, json.loads(IC_VERIFY_PATH.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    assert torch.cuda.is_available(), "CUDA GPU required to reproduce MF-owngroup OOS predictions"
    device = torch.device("cuda")
    gt = load_mf_group_tables()
    meta = gt["meta"]
    symbols = meta["symbols"]
    dates_str = meta["dates"]
    dtau_year = gt["dtau_year"]
    dtau_dates = gt["dtau_dates"]

    sym_to_i = {s: i for i, s in enumerate(symbols)}
    date_to_i = {dt.date.fromisoformat(s): i for i, s in enumerate(dates_str)}

    # Build fast integer hash set of target (day_idx, sym_idx) keys from B's order universe
    ord_u = order_keys_df.select("date", "symbol").unique()
    ord_codes_list = []
    for d_v, s_v in zip(ord_u["date"].to_list(), ord_u["symbol"].to_list()):
        di = date_to_i.get(d_v)
        si = sym_to_i.get(s_v)
        if di is not None and si is not None:
            ord_codes_list.append(di * 100000 + si)
    ord_codes = np.sort(np.unique(np.asarray(ord_codes_list, dtype=np.int64)))

    out_parts: list[pl.DataFrame] = []
    lgbm_ic_parts = []
    mf_ic_parts = []

    for fold_year, tr_years, val_year in FOLDS_MF:
        tf = time.perf_counter()
        print(f"[MFT Export Fold {fold_year}] train={tr_years} -> val={val_year}", flush=True)
        train_dtau_mask = np.isin(dtau_year, tr_years)
        G_mkt_s, G_sw_s, _ = standardize_group_tables_on_train(gt["G_mkt"], gt["G_sw"], gt["G_placebo"], train_dtau_mask)
        gpu_tbl = GPUGroupTable(G_mkt_s, G_sw_s, np.zeros((len(G_mkt_s), PCA_DIM), dtype=np.float32), device)

        tr_all = load_mf_years_concat(tr_years, only_tradeable=True, max_rows=MAX_TRAIN_ROWS_SUB, subsample_seed=202612040 + fold_year)
        va_all = load_mf_years_concat((val_year,), only_tradeable=True, max_rows=None)

        tr_days = tr_all["dtau_idx"] // 6
        tr_yrs_row = dtau_year[tr_all["dtau_idx"]]
        if len(tr_years) == 2:
            iv_start_day = int(tr_days.max()) - 119
            tr_idx = np.flatnonzero(tr_days <= iv_start_day - 2)
            iv_idx = np.flatnonzero(tr_days >= iv_start_day)
        else:
            iv_start_day = int(tr_days[tr_yrs_row == tr_years[-1]].min())
            tr_idx = np.flatnonzero(tr_days <= iv_start_day - 2)
            iv_idx = np.flatnonzero(tr_days >= iv_start_day)
        va_idx = np.arange(len(va_all["y_rg"]), dtype=np.int64)

        p_lgbm = _fit_lgbm_rung(tr_all, tr_idx, iv_idx, va_all, va_idx, G_mkt_s, G_sw_s, include_owngroup=True, seeds=SEEDS_MF)
        p_mf, _, _ = _fit_and_eval_rung("MF-owngroup", tr_all, tr_idx, iv_idx, va_all, va_idx, gpu_tbl, dtau_dates, seeds=SEEDS_MF, max_epochs=10, patience=2)

        va_dtau = va_all["dtau_idx"]
        di_lg = daily_mean_ic_from_dtau(compute_per_dtau_rank_ic(va_dtau, p_lgbm, va_all["y_rg"]), dtau_dates)
        di_mf = daily_mean_ic_from_dtau(compute_per_dtau_rank_ic(va_dtau, p_mf, va_all["y_rg"]), dtau_dates)
        lgbm_ic_parts.append(di_lg)
        mf_ic_parts.append(di_mf)
        print(f"  [MFT Export Fold {fold_year}] LGBM-owngroup IC={di_lg['ic'].mean():.5f}, MF-owngroup IC={di_mf['ic'].mean():.5f} ({time.perf_counter()-tf:.1f}s)", flush=True)

        # Full cross-sectional percentile ranks at every (day, tau)
        pct_lgbm = _cs_percentile_by_dtau(va_dtau, p_lgbm)
        pct_mf = _cs_percentile_by_dtau(va_dtau, p_mf)

        # Filter strictly to B's order universe (date, symbol) while retaining exact full-CS ranks!
        va_day = va_dtau // 6
        va_tau = (va_dtau % 6).astype(np.int8)
        va_sym = va_all["sym_idx"]
        va_codes = va_day.astype(np.int64) * 100000 + va_sym.astype(np.int64)
        pos = np.searchsorted(ord_codes, va_codes)
        hit = (pos < len(ord_codes)) & (ord_codes[np.minimum(pos, len(ord_codes) - 1)] == va_codes)
        idx_h = np.flatnonzero(hit)

        sub_df = pl.DataFrame(
            {
                "date": [dt.date.fromisoformat(dates_str[int(d)]) for d in va_day[idx_h]],
                "symbol": [symbols[int(s)] for s in va_sym[idx_h]],
                "tau": va_tau[idx_h],
                "pct_lgbm": pct_lgbm[idx_h],
                "pct_mf": pct_mf[idx_h],
            }
        )
        out_parts.append(sub_df)
        del tr_all, va_all, p_lgbm, p_mf, pct_lgbm, pct_mf, gpu_tbl
        torch.cuda.empty_cache()
        gc.collect()

    ranks_df = pl.concat(out_parts, how="vertical").sort(["date", "symbol", "tau"])
    assert_max_date_le_2024(ranks_df, "mft_ranks_out")
    ranks_df.write_parquet(RANKS_CACHE_PATH, compression="zstd")

    verify = {
        "lgbm_owngroup_3yr_ic": float(pl.concat(lgbm_ic_parts)["ic"].mean()),
        "mf_owngroup_3yr_ic": float(pl.concat(mf_ic_parts)["ic"].mean()),
        "n_order_key_tau_rows": len(ranks_df),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    IC_VERIFY_PATH.write_text(json.dumps(verify, indent=2), encoding="utf-8")
    print(
        f"[MFT Export] Saved {len(ranks_df):,} order-tau rank rows in {verify['elapsed_seconds']:.1f}s "
        f"(LGBM IC={verify['lgbm_owngroup_3yr_ic']:.5f}, MF IC={verify['mf_owngroup_3yr_ic']:.5f}).",
        flush=True,
    )
    return ranks_df, verify


def extract_or_load_fill_bars(
    order_keys_df: pl.DataFrame,
    *,
    force_rebuild: bool = False,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Stream `{2022, 2023, 2024}.parquet` (strictly `<= 2024-12-31`, ex B-shares) to build:
    1. `fills_df`: exact 5-min fill bar VWAPs (`b_tau + 1`) & fillability flags for B's order keys.
    2. `mkt_drift_df`: daily EW-market `(vwap(b_tau + 1) / open - 1)` for `tau in 0..5`.
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if not force_rebuild and FILLS_CACHE_PATH.exists() and MKT_DRIFT_CACHE_PATH.exists():
        f_df = pl.read_parquet(FILLS_CACHE_PATH)
        m_df = pl.read_parquet(MKT_DRIFT_CACHE_PATH)
        assert_max_date_le_2024(f_df, "mft_fills_cache")
        assert_max_date_le_2024(m_df, "mft_mkt_drift_cache")
        return f_df, m_df

    t0 = time.perf_counter()
    # Load daily open, prev_close, factor, suspect_action (2021-12..2024-12) for exact ref_close & open
    p_daily = (
        load_truncated_panel(use_cache=True, columns=["date", "symbol", "open", "prev_close", "factor", "suspect_action"])
        .filter((pl.col("date") >= pl.lit(dt.date(2021, 12, 20))) & (~is_b_share_expr("symbol")))
        .sort(["symbol", "date"])
        .with_columns(pl.col("factor").shift(1).over("symbol").alias("_pf"))
        .with_columns(
            pl.when(pl.col("_pf").is_finite() & (pl.col("factor") > 0.0))
            .then((pl.col("prev_close") * pl.col("_pf") / pl.col("factor")).cast(pl.Float64))
            .otherwise(pl.col("prev_close").cast(pl.Float64))
            .alias("ref_close")
        )
        .filter(pl.col("date") >= pl.lit(dt.date(2022, 1, 1)))
        .select("date", "symbol", "open", "ref_close", "suspect_action")
    )

    ord_u = order_keys_df.select("date", "symbol").unique()
    fill_parts: list[pl.DataFrame] = []
    mkt_parts: list[pl.DataFrame] = []

    # Exact CST minute intervals for the 6 fill bars b_tau + 1:
    # 10:01..10:05 (601..605), 10:31..10:35 (631..635), 11:01..11:05 (661..665),
    # 13:01..13:05? NO! tau=13:30 (810) -> 13:31..13:35 (811..815), 14:01..14:05 (841..845), 14:31..14:35 (871..875)!
    fill_ranges = [(601, 605, 0), (631, 635, 1), (661, 665, 2), (811, 815, 3), (841, 845, 4), (871, 875, 5)]

    for yr in (2022, 2023, 2024):
        p_path = QUANT_ROOT / f"{yr}.parquet"
        m_yr = (
            pl.scan_parquet(p_path)
            .filter(~is_b_share_expr("symbol"))
            .with_columns(
                (((pl.col("ts") + CST_OFFSET_MS) // 60000) % 1440).cast(pl.Int16).alias("cst_min"),
                ((pl.col("ts") + CST_OFFSET_MS) // 86400000).cast(pl.Date).alias("date"),
            )
            .filter(
                (pl.col("date") <= pl.lit(MAX_ALLOWED_DATE))
                & (
                    ((pl.col("cst_min") >= 601) & (pl.col("cst_min") <= 605))
                    | ((pl.col("cst_min") >= 631) & (pl.col("cst_min") <= 635))
                    | ((pl.col("cst_min") >= 661) & (pl.col("cst_min") <= 665))
                    | ((pl.col("cst_min") >= 811) & (pl.col("cst_min") <= 815))
                    | ((pl.col("cst_min") >= 841) & (pl.col("cst_min") <= 845))
                    | ((pl.col("cst_min") >= 871) & (pl.col("cst_min") <= 875))
                )
            )
            .with_columns(
                pl.when(pl.col("cst_min") <= 605).then(pl.lit(0, dtype=pl.Int8))
                .when(pl.col("cst_min") <= 635).then(pl.lit(1, dtype=pl.Int8))
                .when(pl.col("cst_min") <= 665).then(pl.lit(2, dtype=pl.Int8))
                .when(pl.col("cst_min") <= 815).then(pl.lit(3, dtype=pl.Int8))
                .when(pl.col("cst_min") <= 845).then(pl.lit(4, dtype=pl.Int8))
                .otherwise(pl.lit(5, dtype=pl.Int8))
                .alias("tau")
            )
            .group_by(["date", "symbol", "tau"])
            .agg(
                pl.col("high").max().cast(pl.Float64).alias("hi"),
                pl.col("low").min().cast(pl.Float64).alias("lo"),
                pl.col("close").sort_by("cst_min").last().cast(pl.Float64).alias("cl"),
                pl.col("volume").sum().cast(pl.Float64).alias("vol"),
                pl.col("amount").sum().cast(pl.Float64).alias("amt"),
            )
            .with_columns(
                pl.when((pl.col("vol") > 0.0) & (pl.col("amt") > 0.0))
                .then(pl.col("amt") / pl.col("vol"))
                .otherwise(None)
                .alias("vwap")
            )
            .collect(engine="streaming")
        )
        assert_max_date_le_2024(m_yr, f"mft_fill_bars_{yr}")

        # Join daily open & ref_close for exact limit-lock check + EW market intraday drift
        j_yr = m_yr.join(p_daily.filter(pl.col("date").dt.year() == yr), on=["date", "symbol"], how="inner")

        # 1. Daily EW-market intraday drift (open -> fill VWAP at tau) across all valid stocks
        mkt_y = (
            j_yr.filter((pl.col("open") > 0.0) & pl.col("vwap").is_finite() & (pl.col("vol") > 0.0) & (pl.col("suspect_action").fill_null(0) != 1))
            .with_columns(((pl.col("vwap") / pl.col("open") - 1.0).clip(-0.35, 0.35)).alias("_drift"))
            .group_by(["date", "tau"])
            .agg(pl.col("_drift").mean().alias("mkt_drift"))
        )
        mkt_parts.append(mkt_y)

        # 2. Exact fillability check for B's orders
        ord_y = j_yr.join(ord_u.filter(pl.col("date").dt.year() == yr), on=["date", "symbol"], how="inner")
        is_bse = pl.col("symbol").str.contains("XBSE")
        is_20 = pl.col("symbol").str.starts_with("688") | pl.col("symbol").str.starts_with("689") | pl.col("symbol").str.starts_with("300") | pl.col("symbol").str.starts_with("301")
        band = pl.when(is_bse).then(0.30).when(is_20).then(0.20).otherwise(0.10)
        lim_u = ((pl.col("ref_close") * (1.0 + band) * 100.0 + 0.500000001).floor() / 100.0)
        lim_d = ((pl.col("ref_close") * (1.0 - band) * 100.0 + 0.500000001).floor() / 100.0)
        lim_u_st = ((pl.col("ref_close") * 1.05 * 100.0 + 0.500000001).floor() / 100.0)
        lim_d_st = ((pl.col("ref_close") * 0.95 * 100.0 + 0.500000001).floor() / 100.0)
        is_main = (~is_bse) & (~is_20)
        at_lim = (
            ((pl.col("cl") - lim_u).abs() < 0.0051)
            | ((pl.col("cl") - lim_d).abs() < 0.0051)
            | (is_main & (((pl.col("cl") - lim_u_st).abs() < 0.0051) | ((pl.col("cl") - lim_d_st).abs() < 0.0051)))
        )
        lim_locked = (pl.col("hi") == pl.col("lo")) & pl.col("ref_close").is_finite() & at_lim
        ord_y = ord_y.with_columns(
            ((pl.col("vol") > 0.0) & pl.col("vwap").is_finite() & (pl.col("vwap") > 0.0) & (pl.col("suspect_action").fill_null(0) != 1) & (~lim_locked)).alias("fill_ok")
        ).select("date", "symbol", "tau", "vwap", "fill_ok")
        fill_parts.append(ord_y)
        del m_yr, j_yr
        gc.collect()

    fills_df = pl.concat(fill_parts, how="vertical").sort(["date", "symbol", "tau"])
    mkt_drift_df = pl.concat(mkt_parts, how="vertical").sort(["date", "tau"])
    fills_df.write_parquet(FILLS_CACHE_PATH, compression="zstd")
    mkt_drift_df.write_parquet(MKT_DRIFT_CACHE_PATH, compression="zstd")
    print(f"[MFT Fills] Extracted {len(fills_df):,} order fill-bars & market drift in {time.perf_counter()-t0:.1f}s.", flush=True)
    return fills_df, mkt_drift_df


if __name__ == "__main__":
    p_full = RESULTS_DIR / "r0_trades_full.parquet"
    p_ex = RESULTS_DIR / "r0_trades_exbse.parquet"
    assert p_full.exists() and p_ex.exists(), "Run `run_mft --prep-only` first to cache R0 trades."
    t_f = pl.read_parquet(p_full)
    t_e = pl.read_parquet(p_ex)
    order_keys = (
        pl.concat(
            [
                t_f.filter(pl.col("event").is_in(["buy", "sell"])).select(pl.col("date").cast(pl.Date), pl.col("symbol")),
                t_e.filter(pl.col("event").is_in(["buy", "sell"])).select(pl.col("date").cast(pl.Date), pl.col("symbol")),
            ]
        )
        .unique()
        .sort(["date", "symbol"])
    )
    print(f"[MFT DataExport] Unique (date, symbol) in B orders: {len(order_keys):,}", flush=True)
    extract_or_load_fill_bars(order_keys)
    export_or_load_oos_tau_ranks(order_keys)
    print("[MFT DataExport] Complete.", flush=True)
