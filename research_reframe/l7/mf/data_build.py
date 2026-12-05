"""Module MF (`l7/mf`) factorized streaming minute-to-5-minute data builder (strictly <= 2024-12-31).

Implements every blocking data rule in `L7_MIN_SYNTHESIS_v0.2.md` + Amendment v0.2a:
- Exact 241-bar right-labelled aggregation into 48 five-minute buckets (`0..23` AM, `24..47` PM);
  09:30 (`cst_min=570`) input-only; `14:57..15:00` (`cst_min>=897`) input-only, strictly excluded from targets.
- Stable 28-bucket PIT `sw_l1` crosswalk reconciling the `2021-07-30` (28 -> 31) code change.
- Monthly causal trailing-250-day correlation clusters (`k=30`), warm-started from `daily_ext_2011_2019.parquet`.
- Leaders = top 10% by trailing 20d amount (`<= d-1`) within each group; limit-up leaders stay IN inputs;
  placebo leaders = liquidity-quintile-matched random group members.
- Target = `VWAP(tau+1..tau+6, ex 14:57..15:00) / VWAP(tau+1) - 1`, residualised by same-(day, tau) EW mean
  and rank-gaussianised across tradeable cross-section; entry-bar tradeability mask (never truncating future).
- Factorized memmap storage (`l7/mf/cache/`): per-row own/desc/lat/cl features (`float16`) + compact GPU-resident
  group tables (`G_mkt`, `G_sw`, `G_liqq`, `G_placebo`) stored ONCE per `(day, tau)`.
"""
from __future__ import annotations

import datetime as dt
import gc
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
from scipy import stats as scipy_stats
from sklearn.cluster import MiniBatchKMeans

from research_reframe.common.config import (
    DATA_DIR,
    MAX_ALLOWED_DATE,
    QUANT_ROOT,
    REFRAME_ROOT,
    assert_max_date_le_2024,
)
from research_reframe.common.data import is_bse_expr, load_truncated_panel
from research_reframe.l7.o.data import CST_OFFSET_MS, is_b_share_expr

MF_DIR = REFRAME_ROOT / "l7" / "mf"
CACHE_DIR = MF_DIR / "cache"
RESULTS_DIR = MF_DIR / "results"
EXT_DAILY_PATH = DATA_DIR / "daily_ext_2011_2019.parquet"

# 6 decision times: 10:00, 10:30, 11:00, 13:30, 14:00, 14:30 -> 5m bucket end indices
TAU_LABELS: tuple[str, ...] = ("10:00", "10:30", "11:00", "13:30", "14:00", "14:30")
TAU_BUCKETS: tuple[int, ...] = (5, 11, 17, 29, 35, 41)
GROUP_LAGS: tuple[int, ...] = (1, 3, 6, 12)
N_SW_CANON: int = 28
N_CLUSTERS: int = 30
N_LIQ_Q: int = 5

# Canonical 28 Shenwan L1 codes (2014 standard) + deterministic mapping from 2021 new codes & pre-2014 legacy codes
CANON_SW_CODES: tuple[str, ...] = (
    "110000", "210000", "220000", "230000", "240000", "270000", "280000",
    "330000", "340000", "350000", "360000", "370000", "410000", "420000",
    "430000", "450000", "460000", "480000", "490000", "510000", "610000",
    "620000", "630000", "640000", "650000", "710000", "720000", "730000",
)
SW_CROSSWALK: dict[str, str] = {
    **{c: c for c in CANON_SW_CODES},
    # 2021-07-30 SW-2021 split codes -> official parent SW-2014 bucket (0 discontinuity!)
    "740000": "210000",  # Coal -> Mining & Energy
    "750000": "210000",  # Petroleum & Petrochem -> Mining & Energy
    "760000": "410000",  # Environmental -> Utilities & Environmental
    "770000": "360000",  # Beauty Care -> Light Mfg & Personal Care
    # Legacy pre-2014 codes -> 2014 equivalents
    "250000": "220000",
    "260000": "640000",
    "310000": "280000",
    "320000": "330000",
    "440000": "480000",
    "470000": "460000",
}
CANON_SW_TO_IDX: dict[str, int] = {c: i for i, c in enumerate(CANON_SW_CODES)}

# Feature dimensions (fixed schema)
F_OWN_DIM: int = 32   # 12 own_r + 12 masks + vol_z + vol_m + open_gap + og_m + ret_open + ro_m + min_since_trade + illiq
D_DESC_DIM: int = 14  # 5 liq_q one-hot + log_amt_z + vol20_z + is_sw_leader + 6 tau one-hot
F_LAT_DIM: int = 12   # 3 mkt betas + 3 sw betas + 3 mkt lat responses + 3 sw lat responses
F_CL_DIM: int = 16    # own corr-cluster leader (4 lags x 2 signs) + rest (4 lags x 2 signs)
G_MKT_DIM: int = 8    # market 4 lags x 2 signs
G_SW_PER_DIM: int = 16  # sw leader (8) + sw rest (8)
G_LIQ_DIM: int = 40   # 5 liq quintiles x 4 lags x 2 signs


def map_minute_to_5m_bucket(cst_min: np.ndarray) -> np.ndarray:
    """Pure function mapping CST minute-of-day to exact right-labelled 5-min bucket `0..47` (`-1` if outside).

    - `09:30` (`570`): returns `-1` (auction bar, input only, never in a 5m bucket!).
    - `09:31..11:30` (`571..690`): `(cst_min - 571) // 5` in `0..23`.
    - `11:31..13:00` (`691..780`): lunch -> `-1`.
    - `13:01..15:00` (`781..900`): `24 + (cst_min - 781) // 5` in `24..47`.
    """
    m = np.asarray(cst_min, dtype=np.int32)
    out = np.full_like(m, -1, dtype=np.int32)
    am = (m >= 571) & (m <= 690)
    pm = (m >= 781) & (m <= 900)
    out[am] = (m[am] - 571) // 5
    out[pm] = 24 + (m[pm] - 781) // 5
    return out


def map_sw_l1_to_canon_idx(sw_series: pl.Series) -> pl.Series:
    """Map PIT `sw_l1` string codes onto stable `0..27` canonical Shenwan L1 indices (`-1` if null/unknown)."""
    mapped = sw_series.replace_strict(SW_CROSSWALK, default=None, return_dtype=pl.String)
    return mapped.replace_strict(CANON_SW_TO_IDX, default=-1, return_dtype=pl.Int8)


def build_warmstarted_corr_clusters(
    panel_2020_2024: pl.DataFrame,
    *,
    k: int = N_CLUSTERS,
    window_days: int = 250,
    min_valid_days: int = 120,
    seed: int = 20261204,
) -> pl.DataFrame:
    """Build monthly causal trailing-250-day correlation clusters (`0..k-1`) for 2020–2024,
    warm-started from `daily_ext_2011_2019.parquet` (`2018-09-01..2019-12-31`). Strictly `<= m_end`."""
    assert EXT_DAILY_PATH.exists(), f"Missing {EXT_DAILY_PATH}"
    ext = (
        pl.scan_parquet(EXT_DAILY_PATH)
        .filter((pl.col("date") >= pl.lit(dt.date(2018, 9, 1))) & (~is_b_share_expr("symbol")))
        .select(
            "symbol",
            "date",
            pl.col("ret_1d").cast(pl.Float32).alias("ret1"),
        )
        .collect(engine="streaming")
    )
    cur = panel_2020_2024.select("symbol", "date", pl.col("ret1").cast(pl.Float32))
    comb = pl.concat([ext, cur], how="vertical").sort(["symbol", "date"])
    del ext, cur

    cal_dates = sorted(comb["date"].unique().to_list())
    cal = pl.DataFrame({"date": cal_dates, "di": np.arange(len(cal_dates), dtype=np.int32)})
    cal = cal.with_columns((pl.col("date").dt.year() * 100 + pl.col("date").dt.month()).alias("ym"))
    m_bounds = cal.group_by("ym").agg(pl.col("di").min().alias("d0"), pl.col("di").max().alias("d1")).sort("d0")
    m_yms = m_bounds["ym"].to_list()
    m_d0 = m_bounds["d0"].to_list()
    m_d1 = m_bounds["d1"].to_list()

    syms = sorted(comb["symbol"].unique().to_list())
    s_cnt = len(syms)
    t_cnt = len(cal_dates)
    sym_df = pl.DataFrame({"symbol": syms, "si": np.arange(s_cnt, dtype=np.int32)})

    ret_mat = np.full((s_cnt, t_cnt), np.nan, dtype=np.float32)
    j = comb.join(sym_df, on="symbol", how="left").join(cal.select("date", "di"), on="date", how="left")
    ret_mat[j["si"].to_numpy(), j["di"].to_numpy()] = j["ret1"].to_numpy()
    del j, comb

    cl_mat = np.full((s_cnt, t_cnt), -1, dtype=np.int8)
    for m_idx in range(len(m_yms) - 1):
        if m_yms[m_idx + 1] < 202001:
            continue
        m_end = int(m_d1[m_idx])
        nxt0, nxt1 = int(m_d0[m_idx + 1]), int(m_d1[m_idx + 1])
        w_lo = max(0, m_end - window_days + 1)
        sub = ret_mat[:, w_lo : m_end + 1]  # strictly <= m_end!
        valid = np.isfinite(sub)
        elig = np.flatnonzero(valid.sum(axis=1) >= min_valid_days)
        if len(elig) < k * 2:
            continue
        X = sub[elig].astype(np.float32, copy=True)
        ve = np.isfinite(X)
        mu = np.where(ve, X, 0.0).sum(axis=1, keepdims=True) / np.maximum(ve.sum(axis=1, keepdims=True), 1)
        X = np.where(ve, X - mu, 0.0)
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        ok = norms[:, 0] > 1e-8
        elig = elig[ok]
        X = X[ok] / norms[ok]
        km = MiniBatchKMeans(n_clusters=k, batch_size=min(2048, len(elig)), n_init=3, max_iter=60, random_state=seed + m_idx)
        cl_mat[elig, nxt0 : nxt1 + 1] = km.fit_predict(X).astype(np.int8)[:, None]

    base = panel_2020_2024.select("symbol", "date").join(sym_df, on="symbol", how="left").join(cal.select("date", "di"), on="date", how="left")
    out = base.select("symbol", "date").with_columns(
        pl.Series("cl_idx", cl_mat[base["si"].to_numpy(), base["di"].to_numpy()], dtype=pl.Int8)
    )
    del ret_mat, cl_mat
    gc.collect()
    return out


def _signed_pos_neg(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split returns into non-negative positive and negative magnitudes (crash != rally)."""
    xf = np.nan_to_num(x, nan=0.0)
    return np.maximum(xf, 0.0), np.maximum(-xf, 0.0)


def _rank_gauss_1d(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Rank-gaussianise finite values where `mask` is True; others -> NaN."""
    out = np.full(len(x), np.nan, dtype=np.float32)
    ok = mask & np.isfinite(x)
    m = int(np.sum(ok))
    if m < 10:
        return out
    vals = x[ok]
    order = np.argsort(vals, kind="mergesort")
    u = np.empty(m, dtype=np.float64)
    u[order] = (np.arange(m, dtype=np.float64) + 0.5) / float(m)
    out[ok] = scipy_stats.norm.ppf(u).astype(np.float32)
    return out


def _cs_zscore(mat: np.ndarray, valid_mask: np.ndarray | None = None, clip: float = 5.0) -> np.ndarray:
    """Cross-sectional z-score per column (axis=0) across valid stocks at one `(day, tau)`."""
    x = mat.astype(np.float64, copy=True)
    fin = np.isfinite(x) if valid_mask is None else (np.isfinite(x) & valid_mask)
    cnt = fin.sum(axis=0, keepdims=True)
    mu = np.where(fin, x, 0.0).sum(axis=0, keepdims=True) / np.maximum(cnt, 1)
    diff = np.where(fin, x - mu, 0.0)
    sd = np.sqrt((diff * diff).sum(axis=0, keepdims=True) / np.maximum(cnt - 1, 1))
    z = np.where(fin & (sd > 1e-8), (x - mu) / np.maximum(sd, 1e-8), 0.0)
    return np.clip(z, -clip, clip).astype(np.float32)


def build_mf_dataset(*, force_rebuild: bool = False) -> dict[str, Any]:
    """Build or load the factorized 2020–2024 MF memmap cache (`l7/mf/cache/`).

    Strictly `<= 2024-12-31`, excludes B-shares, streams one year at a time to keep RSS < 8 GiB.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    meta_path = CACHE_DIR / "mf_meta.json"
    if not force_rebuild and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("version") == "v0.2a_complete":
            return meta

    t0 = time.perf_counter()
    print("[MF Data] Loading truncated daily panel (2020-2024 <= 2024-12-31, ex B-shares)...", flush=True)
    p_cols = [
        "date", "symbol", "day_id", "open", "close", "prev_close", "factor",
        "amount", "vol20", "size_proxy", "ret1", "suspect_action", "sw_l1",
    ]
    panel = load_truncated_panel(use_cache=True, columns=p_cols).filter(~is_b_share_expr("symbol")).sort(["symbol", "date"])
    assert_max_date_le_2024(panel, "mf_daily_panel")

    # 1. Warm-started monthly causal correlation clusters (k=30)
    t_cl = time.perf_counter()
    cl_df = build_warmstarted_corr_clusters(panel, k=N_CLUSTERS)
    print(f"[MF Data] Built warm-started causal corr clusters (k={N_CLUSTERS}) in {time.perf_counter()-t_cl:.1f}s.", flush=True)

    # 2. Causal <= d-1 daily metadata: size_proxy_prev, vol20_prev, open_gap (factor-adjusted), ref_close, PIT sw_idx, liq_q, leaders, placebo leaders
    panel = panel.join(cl_df, on=["symbol", "date"], how="left").sort(["symbol", "date"]).with_columns(
        map_sw_l1_to_canon_idx(pl.col("sw_l1")).alias("sw_idx"),
        pl.col("size_proxy").shift(1).over("symbol").alias("amt20_prev"),
        pl.col("vol20").shift(1).over("symbol").alias("vol20_prev"),
        pl.col("factor").shift(1).over("symbol").alias("prev_factor"),
        pl.col("close").shift(1).over("symbol").alias("prev_close_raw"),
        is_bse_expr("symbol").cast(pl.Int8).alias("is_bse"),
    ).with_columns(
        pl.when(pl.col("prev_factor").is_finite() & (pl.col("factor") > 0.0) & (pl.col("prev_close_raw") > 0.0))
        .then(((pl.col("open") * pl.col("factor")) / (pl.col("prev_close_raw") * pl.col("prev_factor")) - 1.0).cast(pl.Float32))
        .otherwise(None)
        .alias("open_gap"),
        pl.when(pl.col("prev_factor").is_finite() & (pl.col("factor") > 0.0))
        .then((pl.col("prev_close") * pl.col("prev_factor") / pl.col("factor")).cast(pl.Float32))
        .otherwise(pl.col("prev_close").cast(pl.Float32))
        .alias("ref_close"),
    )

    # Daily cross-sectional liquidity quintile (0..4) & top-10% leaders strictly from amt20_prev (<= d-1!)
    panel = panel.with_columns(
        pl.col("amt20_prev").rank(method="average").over("date").alias("_rk_amt"),
        pl.col("amt20_prev").count().over("date").alias("_cnt_amt"),
        pl.col("amt20_prev").rank(method="average", descending=True).over(["date", "sw_idx"]).alias("_rk_sw"),
        pl.col("amt20_prev").count().over(["date", "sw_idx"]).alias("_cnt_sw"),
        pl.col("amt20_prev").rank(method="average", descending=True).over(["date", "cl_idx"]).alias("_rk_cl"),
        pl.col("amt20_prev").count().over(["date", "cl_idx"]).alias("_cnt_cl"),
    ).with_columns(
        pl.when(pl.col("amt20_prev").is_finite() & (pl.col("_cnt_amt") > 0))
        .then((((pl.col("_rk_amt") - 1.0) / pl.col("_cnt_amt")) * 5.0).floor().clip(0, 4).cast(pl.Int8))
        .otherwise(pl.lit(-1, dtype=pl.Int8))
        .alias("liq_q"),
        ((pl.col("sw_idx") >= 0) & pl.col("amt20_prev").is_finite() & (pl.col("_rk_sw") <= (pl.col("_cnt_sw") * 0.10).ceil().clip(lower_bound=1))).cast(pl.Int8).alias("is_sw_leader"),
        ((pl.col("cl_idx") >= 0) & pl.col("amt20_prev").is_finite() & (pl.col("_rk_cl") <= (pl.col("_cnt_cl") * 0.10).ceil().clip(lower_bound=1))).cast(pl.Int8).alias("is_cl_leader"),
        # Deterministic random hash within (date, sw_idx, liq_q) for liquidity-matched Placebo leaders!
        pl.struct("date", "symbol").hash(seed=2026120455).alias("_pl_hash"),
    ).with_columns(
        pl.col("_pl_hash").rank(method="ordinal").over(["date", "sw_idx", "liq_q"]).alias("_pl_rk"),
        pl.col("is_sw_leader").sum().over(["date", "sw_idx", "liq_q"]).alias("_n_sw_ldr_q"),
    ).with_columns(
        ((pl.col("sw_idx") >= 0) & (pl.col("liq_q") >= 0) & (pl.col("_pl_rk") <= pl.col("_n_sw_ldr_q"))).cast(pl.Int8).alias("is_placebo_leader")
    ).drop(["_rk_amt", "_cnt_amt", "_rk_sw", "_cnt_sw", "_rk_cl", "_cnt_cl", "_pl_hash", "_pl_rk", "_n_sw_ldr_q"])

    del cl_df
    gc.collect()

    all_dates = sorted(panel["date"].unique().to_list())
    all_syms = sorted(panel["symbol"].unique().to_list())
    n_days_all = len(all_dates)
    n_syms_all = len(all_syms)
    sym_to_i = {s: i for i, s in enumerate(all_syms)}
    date_to_i = {d: i for i, d in enumerate(all_dates)}
    n_dtau_total = n_days_all * len(TAU_BUCKETS)

    # Pre-allocate compact GPU-ready group tables [n_dtau_total, ...]
    G_mkt = np.zeros((n_dtau_total, G_MKT_DIM), dtype=np.float32)
    G_sw = np.zeros((n_dtau_total, N_SW_CANON, G_SW_PER_DIM), dtype=np.float32)
    G_placebo = np.zeros((n_dtau_total, N_SW_CANON, G_SW_PER_DIM), dtype=np.float32)
    G_liqq = np.zeros((n_dtau_total, G_LIQ_DIM), dtype=np.float32)
    dtau_dates = np.empty(n_dtau_total, dtype=np.int32)  # day ordinal YYYYMMDD
    dtau_year = np.empty(n_dtau_total, dtype=np.int16)
    dtau_day_idx = np.empty(n_dtau_total, dtype=np.int32)
    dtau_tau_idx = np.empty(n_dtau_total, dtype=np.int8)
    for d_i, d_v in enumerate(all_dates):
        ymd = d_v.year * 10000 + d_v.month * 100 + d_v.day
        for t_i in range(len(TAU_BUCKETS)):
            idx = d_i * len(TAU_BUCKETS) + t_i
            dtau_dates[idx] = ymd
            dtau_year[idx] = d_v.year
            dtau_day_idx[idx] = d_i
            dtau_tau_idx[idx] = t_i

    # Running causal state across years for:
    # (a) 20-day same-tau log-volume ring buffer [n_syms_all, 6, 20]
    vol_ring = np.full((n_syms_all, 6, 20), np.nan, dtype=np.float32)
    vol_ptr = np.zeros(n_syms_all, dtype=np.int32)
    # (b) 20-day rolling OLS sufficient stats for 5m lagged betas (mkt lag 1..3, sw lag 1..3):
    #     6 predictors x 5 stats (cnt, sx, sy, sxx, sxy) in a 20-day ring buffer [n_syms_all, 20, 6, 5] -> ~130 MB float32!
    ols_ring = np.zeros((n_syms_all, 20, 6, 5), dtype=np.float32)
    ols_ptr = np.zeros(n_syms_all, dtype=np.int32)

    year_meta: dict[str, Any] = {}
    tradeability_audit: dict[str, dict[str, int]] = {}

    for yr in (2020, 2021, 2022, 2023, 2024):
        t_y = time.perf_counter()
        p_path = QUANT_ROOT / f"{yr}.parquet"
        assert p_path.exists(), f"Missing {p_path}"

        p_yr = panel.filter(pl.col("date").dt.year() == yr)
        yr_dates = sorted(p_yr["date"].unique().to_list())
        n_yr_days = len(yr_dates)
        # Process each year in quarterly chunks to keep peak RSS < 7 GiB
        q_chunks = [yr_dates[q : q + 65] for q in range(0, n_yr_days, 65)]

        yr_own_list: list[np.ndarray] = []
        yr_desc_list: list[np.ndarray] = []
        yr_lat_list: list[np.ndarray] = []
        yr_cl_list: list[np.ndarray] = []
        yr_yrg_list: list[np.ndarray] = []
        yr_yraw_list: list[np.ndarray] = []
        yr_dtau_list: list[np.ndarray] = []
        yr_sw_list: list[np.ndarray] = []
        yr_sym_list: list[np.ndarray] = []
        yr_liqq_list: list[np.ndarray] = []
        yr_trd_list: list[np.ndarray] = []
        yr_bse_list: list[np.ndarray] = []
        yr_ldr_list: list[np.ndarray] = []

        n_rows_yr = 0
        n_trd_yr = 0
        n_untrd_yr = 0

        for q_dates in q_chunks:
            d_lo, d_hi = q_dates[0], q_dates[-1]
            # Stream 1-minute bars for this quarter, ex B-shares, <= 2024-12-31
            m_q = (
                pl.scan_parquet(p_path)
                .filter(~is_b_share_expr("symbol"))
                .with_columns(
                    (((pl.col("ts") + CST_OFFSET_MS) // 60000) % 1440).cast(pl.Int16).alias("cst_min"),
                    ((pl.col("ts") + CST_OFFSET_MS) // 86400000).cast(pl.Date).alias("date"),
                )
                .filter(
                    (pl.col("date") >= pl.lit(d_lo))
                    & (pl.col("date") <= pl.lit(d_hi))
                    & (pl.col("date") <= pl.lit(MAX_ALLOWED_DATE))
                    & (
                        ((pl.col("cst_min") >= 571) & (pl.col("cst_min") <= 690))
                        | ((pl.col("cst_min") >= 781) & (pl.col("cst_min") <= 900))
                    )
                )
                .with_columns(
                    pl.when(pl.col("cst_min") <= 690)
                    .then(((pl.col("cst_min") - 571) // 5).cast(pl.Int8))
                    .otherwise((24 + (pl.col("cst_min") - 781) // 5).cast(pl.Int8))
                    .alias("b5"),
                    # Closing auction 14:57..15:00 strictly excluded from target sums!
                    (pl.col("cst_min") < 897).alias("_tgt_ok"),
                    # Trading-minute index 1..240 (excluding lunch) for exact "minutes since last trade"
                    pl.when(pl.col("cst_min") <= 690)
                    .then((pl.col("cst_min") - 570).cast(pl.Int16))
                    .otherwise((120 + (pl.col("cst_min") - 780)).cast(pl.Int16))
                    .alias("t_min"),
                )
                .group_by(["date", "symbol", "b5"])
                .agg(
                    pl.col("close").sort_by("cst_min").last().cast(pl.Float32).alias("c5"),
                    pl.col("high").max().cast(pl.Float32).alias("h5"),
                    pl.col("low").min().cast(pl.Float32).alias("l5"),
                    pl.col("volume").sum().cast(pl.Float64).alias("v5"),
                    pl.col("amount").sum().cast(pl.Float64).alias("a5"),
                    pl.col("volume").filter(pl.col("_tgt_ok")).sum().cast(pl.Float64).alias("v5_tgt"),
                    pl.col("amount").filter(pl.col("_tgt_ok")).sum().cast(pl.Float64).alias("a5_tgt"),
                    pl.col("t_min").filter(pl.col("volume") > 0.0).max().cast(pl.Int16).alias("last_trd_min"),
                )
                .collect(engine="streaming")
            )

            # Group by day so each trading day is processed as clean [N_stocks_day, 48] dense arrays
            p_chunk = p_yr.filter((pl.col("date") >= pl.lit(d_lo)) & (pl.col("date") <= pl.lit(d_hi)))
            m_by_date = {g["date"][0]: g for g in m_q.partition_by("date")}
            p_by_date = {g["date"][0]: g for g in p_chunk.partition_by("date")}
            del m_q, p_chunk

            for d_cur in q_dates:
                pd_day = p_by_date.get(d_cur)
                md_day = m_by_date.get(d_cur)
                if pd_day is None or md_day is None or len(pd_day) < 100:
                    continue
                d_idx = date_to_i[d_cur]

                # Align stocks present on day d_cur
                pd_day = pd_day.sort("symbol")
                d_syms = pd_day["symbol"].to_list()
                n_s = len(d_syms)
                s_global = np.array([sym_to_i[s] for s in d_syms], dtype=np.int32)
                local_map = pl.DataFrame({"symbol": d_syms, "loc": np.arange(n_s, dtype=np.int32)})

                md_j = md_day.join(local_map, on="symbol", how="inner")
                loc_i = md_j["loc"].to_numpy()
                b5_i = md_j["b5"].to_numpy()

                c5 = np.full((n_s, 48), np.nan, dtype=np.float64)
                h5 = np.full((n_s, 48), np.nan, dtype=np.float64)
                l5 = np.full((n_s, 48), np.nan, dtype=np.float64)
                v5 = np.zeros((n_s, 48), dtype=np.float64)
                a5 = np.zeros((n_s, 48), dtype=np.float64)
                v5_tgt = np.zeros((n_s, 48), dtype=np.float64)
                a5_tgt = np.zeros((n_s, 48), dtype=np.float64)
                last_tm = np.full((n_s, 48), -1, dtype=np.int16)

                c5[loc_i, b5_i] = md_j["c5"].to_numpy()
                h5[loc_i, b5_i] = md_j["h5"].to_numpy()
                l5[loc_i, b5_i] = md_j["l5"].to_numpy()
                v5[loc_i, b5_i] = md_j["v5"].to_numpy()
                a5[loc_i, b5_i] = md_j["a5"].to_numpy()
                v5_tgt[loc_i, b5_i] = md_j["v5_tgt"].to_numpy()
                a5_tgt[loc_i, b5_i] = md_j["a5_tgt"].to_numpy()
                ltm_raw = md_j["last_trd_min"].fill_null(-1).to_numpy()
                last_tm[loc_i, b5_i] = ltm_raw

                # Forward-fill last trade minute across buckets 0..47
                cum_last_tm = np.maximum.accumulate(last_tm, axis=1)

                # Daily panel vectors
                d_open = pd_day["open"].to_numpy().astype(np.float64)
                d_ref = pd_day["ref_close"].to_numpy().astype(np.float64)
                d_sus = pd_day["suspect_action"].fill_null(0).to_numpy() == 1
                d_sw = pd_day["sw_idx"].fill_null(-1).to_numpy().astype(np.int8)
                d_cl = pd_day["cl_idx"].fill_null(-1).to_numpy().astype(np.int8)
                d_liqq = pd_day["liq_q"].fill_null(-1).to_numpy().astype(np.int8)
                d_sw_ldr = pd_day["is_sw_leader"].fill_null(0).to_numpy().astype(np.int8)
                d_cl_ldr = pd_day["is_cl_leader"].fill_null(0).to_numpy().astype(np.int8)
                d_pl_ldr = pd_day["is_placebo_leader"].fill_null(0).to_numpy().astype(np.int8)
                d_og = pd_day["open_gap"].to_numpy().astype(np.float64)
                d_amt20 = pd_day["amt20_prev"].to_numpy().astype(np.float64)
                d_vol20 = pd_day["vol20_prev"].to_numpy().astype(np.float64)
                d_bse = pd_day["is_bse"].to_numpy().astype(np.int8)

                # Exact price-limit bounds for entry-bar tradeability mask
                is_bse_arr = d_bse == 1
                is_20_arr = np.array(
                    [s.startswith(("688", "689")) or (s.startswith(("300", "301")) and d_cur >= dt.date(2020, 8, 24))
                     for s in d_syms],
                    dtype=bool,
                )
                band_m = np.where(is_bse_arr, 0.30, np.where(is_20_arr, 0.20, 0.10))
                lim_up_m = np.floor(d_ref * (1.0 + band_m) * 100.0 + 0.500000001) / 100.0
                lim_dn_m = np.floor(d_ref * (1.0 - band_m) * 100.0 + 0.500000001) / 100.0
                lim_up_st = np.floor(d_ref * 1.05 * 100.0 + 0.500000001) / 100.0
                lim_dn_st = np.floor(d_ref * 0.95 * 100.0 + 0.500000001) / 100.0
                is_main_b = (~is_bse_arr) & (~is_20_arr)

                # Within-day 5m close-to-close returns [n_s, 48] (bar 0 uses open -> c5[:, 0])
                r5 = np.full((n_s, 48), np.nan, dtype=np.float64)
                ok0 = np.isfinite(d_open) & (d_open > 0.0) & np.isfinite(c5[:, 0]) & (c5[:, 0] > 0.0)
                r5[ok0, 0] = c5[ok0, 0] / d_open[ok0] - 1.0
                prev_c = c5[:, :-1]
                curr_c = c5[:, 1:]
                okb = np.isfinite(prev_c) & (prev_c > 0.0) & np.isfinite(curr_c) & (curr_c > 0.0)
                r5[:, 1:] = np.where(okb, curr_c / np.where(okb, prev_c, 1.0) - 1.0, np.nan)
                # Clip extreme data glitches (|r5| > 0.35 impossible within 5m on A-shares)
                r5 = np.where(np.abs(r5) <= 0.35, r5, np.nan)

                # Precompute multi-bar cumulative returns for lags {1, 3, 6, 12} at every bucket b:
                # Using log(1+r) cumsum or direct close(b)/close(b-L) - 1 (exact!)
                # Also compute causal 20-day lagged OLS betas BEFORE today (from ols_ring!)
                sums_ols = ols_ring[s_global].sum(axis=1)  # [n_s, 6, 5]
                rn = sums_ols[:, :, 0]
                rx = sums_ols[:, :, 1]
                ry = sums_ols[:, :, 2]
                rxx = sums_ols[:, :, 3]
                rxy = sums_ols[:, :, 4]
                denom_o = rxx - (rx * rx) / np.maximum(rn, 1.0)
                numer_o = rxy - (rx * ry) / np.maximum(rn, 1.0)
                ok_beta = (rn >= 60.0) & (denom_o > 1e-10) & np.isfinite(numer_o)
                betas_day = np.where(ok_beta, np.clip(numer_o / np.maximum(denom_o, 1e-10), -5.0, 5.0), 0.0).astype(np.float32)  # [n_s, 6]

                # Same-tau trailing-20d log-volume stats BEFORE today (from vol_ring!)
                vr_day = vol_ring[s_global]  # [n_s, 6, 20]
                v_fin = np.isfinite(vr_day)
                v_cnt = v_fin.sum(axis=2)
                v_mu = np.where(v_fin, vr_day, 0.0).sum(axis=2) / np.maximum(v_cnt, 1)
                v_diff = np.where(v_fin, vr_day - v_mu[:, :, None], 0.0)
                v_sd = np.sqrt((v_diff * v_diff).sum(axis=2) / np.maximum(v_cnt - 1, 1))

                # Precompute per-bucket market & SW-L1 leader/rest 5m return series for today's OLS update
                mkt_r5 = np.nanmean(r5, axis=0)  # [48]
                sw_ldr_r5 = np.full((N_SW_CANON, 48), np.nan, dtype=np.float64)
                sw_rst_r5 = np.full((N_SW_CANON, 48), np.nan, dtype=np.float64)
                for g_id in range(N_SW_CANON):
                    m_l = (d_sw == g_id) & (d_sw_ldr == 1)
                    m_r = (d_sw == g_id) & (d_sw_ldr == 0)
                    if np.any(m_l):
                        sw_ldr_r5[g_id] = np.nanmean(r5[m_l], axis=0)
                    if np.any(m_r):
                        sw_rst_r5[g_id] = np.nanmean(r5[m_r], axis=0)

                # Standardize daily log_amt20 & vol20 across today's stocks (strictly <= d-1 inputs!)
                log_amt_z = _cs_zscore(np.log1p(np.maximum(d_amt20, 0.0))[:, None])[:, 0]
                vol20_z = _cs_zscore(d_vol20[:, None])[:, 0]

                # Process all 6 decision times tau in {0..5}
                for t_i, b_tau in enumerate(TAU_BUCKETS):
                    dtau_id = d_idx * 6 + t_i
                    t_min_tau = (b_tau + 1) * 5  # 30, 60, 90, 150, 180, 210 trading minutes elapsed

                    # 1. Compute lag-{1,3,6,12} returns up to b_tau for every stock [n_s, 4]
                    lag_rets = np.full((n_s, 4), np.nan, dtype=np.float64)
                    c_now = c5[:, b_tau]
                    for l_i, L in enumerate(GROUP_LAGS):
                        b_prev = b_tau - L
                        if b_prev >= 0:
                            c_prev = c5[:, b_prev]
                            ok_l = np.isfinite(c_now) & (c_now > 0.0) & np.isfinite(c_prev) & (c_prev > 0.0)
                            lag_rets[ok_l, l_i] = np.clip(c_now[ok_l] / c_prev[ok_l] - 1.0, -0.35, 0.35)
                        elif b_prev == -1:
                            ok_l = np.isfinite(c_now) & (c_now > 0.0) & np.isfinite(d_open) & (d_open > 0.0)
                            lag_rets[ok_l, l_i] = np.clip(c_now[ok_l] / d_open[ok_l] - 1.0, -0.35, 0.35)
                        # else: b_prev < -1 (e.g. lag 12 at 10:00) -> remains NaN (strictly within-day!)

                    # Populate GPU Group Tables at dtau_id (limit-up leaders STAY IN!)
                    # (a) Market [8]
                    m_lr = np.nanmean(lag_rets, axis=0)
                    mp, mn = _signed_pos_neg(m_lr)
                    G_mkt[dtau_id, 0:4] = mp
                    G_mkt[dtau_id, 4:8] = mn

                    # (b) SW-L1 leader/rest [28, 16] and Placebo [28, 16]
                    for g_id in range(N_SW_CANON):
                        m_gl = (d_sw == g_id) & (d_sw_ldr == 1)
                        m_gr = (d_sw == g_id) & (d_sw_ldr == 0)
                        if np.any(m_gl):
                            lr = np.nanmean(lag_rets[m_gl], axis=0)
                            p_, n_ = _signed_pos_neg(lr)
                            G_sw[dtau_id, g_id, 0:4] = p_
                            G_sw[dtau_id, g_id, 4:8] = n_
                        if np.any(m_gr):
                            lr = np.nanmean(lag_rets[m_gr], axis=0)
                            p_, n_ = _signed_pos_neg(lr)
                            G_sw[dtau_id, g_id, 8:12] = p_
                            G_sw[dtau_id, g_id, 12:16] = n_
                        # Placebo: liquidity-matched random leaders
                        m_pl = (d_sw == g_id) & (d_pl_ldr == 1)
                        m_pr = (d_sw == g_id) & (d_pl_ldr == 0)
                        if np.any(m_pl):
                            lr = np.nanmean(lag_rets[m_pl], axis=0)
                            p_, n_ = _signed_pos_neg(lr)
                            G_placebo[dtau_id, g_id, 0:4] = p_
                            G_placebo[dtau_id, g_id, 4:8] = n_
                        if np.any(m_pr):
                            lr = np.nanmean(lag_rets[m_pr], axis=0)
                            p_, n_ = _signed_pos_neg(lr)
                            G_placebo[dtau_id, g_id, 8:12] = p_
                            G_placebo[dtau_id, g_id, 12:16] = n_

                    # (c) Liquidity quintiles [40 = 5 x 8]
                    for q_id in range(N_LIQ_Q):
                        m_q_id = d_liqq == q_id
                        if np.any(m_q_id):
                            lr = np.nanmean(lag_rets[m_q_id], axis=0)
                            p_, n_ = _signed_pos_neg(lr)
                            G_liqq[dtau_id, q_id * 8 : q_id * 8 + 4] = p_
                            G_liqq[dtau_id, q_id * 8 + 4 : q_id * 8 + 8] = n_

                    # (d) Own correlation-cluster leader/rest per row [n_s, 16]
                    cl_ldr_tbl = np.zeros((N_CLUSTERS, 8), dtype=np.float32)
                    cl_rst_tbl = np.zeros((N_CLUSTERS, 8), dtype=np.float32)
                    for c_id in range(N_CLUSTERS):
                        m_cl_l = (d_cl == c_id) & (d_cl_ldr == 1)
                        m_cl_r = (d_cl == c_id) & (d_cl_ldr == 0)
                        if np.any(m_cl_l):
                            lr = np.nanmean(lag_rets[m_cl_l], axis=0)
                            p_, n_ = _signed_pos_neg(lr)
                            cl_ldr_tbl[c_id, 0:4], cl_ldr_tbl[c_id, 4:8] = p_, n_
                        if np.any(m_cl_r):
                            lr = np.nanmean(lag_rets[m_cl_r], axis=0)
                            p_, n_ = _signed_pos_neg(lr)
                            cl_rst_tbl[c_id, 0:4], cl_rst_tbl[c_id, 4:8] = p_, n_
                    f_cl = np.zeros((n_s, F_CL_DIM), dtype=np.float32)
                    ok_cl = d_cl >= 0
                    f_cl[ok_cl, 0:8] = cl_ldr_tbl[d_cl[ok_cl]]
                    f_cl[ok_cl, 8:16] = cl_rst_tbl[d_cl[ok_cl]]

                    # 2. Target: VWAP(b_tau+1 .. b_tau+6, ex 14:57..15:00) / VWAP(b_tau+1) - 1
                    b_e = b_tau + 1
                    b_x = b_tau + 7  # exclusive -> b_tau+1 .. b_tau+6
                    v_entry = v5[:, b_e]
                    a_entry = a5[:, b_e]
                    vwap_entry = np.where(v_entry > 0.0, a_entry / np.maximum(v_entry, 1e-12), np.nan)

                    v_win = v5_tgt[:, b_e:b_x].sum(axis=1)
                    a_win = a5_tgt[:, b_e:b_x].sum(axis=1)
                    vwap_win = np.where(v_win > 0.0, a_win / np.maximum(v_win, 1e-12), np.nan)
                    y_raw = np.where(
                        np.isfinite(vwap_entry) & (vwap_entry > 0.0) & np.isfinite(vwap_win) & (vwap_win > 0.0),
                        vwap_win / np.maximum(vwap_entry, 1e-12) - 1.0,
                        np.nan,
                    )

                    # Tradeability mask STRICTLY from entry bar tau+1 (never truncating future!)
                    onep_e = np.isfinite(h5[:, b_e]) & np.isfinite(l5[:, b_e]) & (h5[:, b_e] == l5[:, b_e])
                    ce = c5[:, b_e]
                    at_u = (np.abs(ce - lim_up_m) < 0.0051) | (is_main_b & (np.abs(ce - lim_up_st) < 0.0051))
                    at_d = (np.abs(ce - lim_dn_m) < 0.0051) | (is_main_b & (np.abs(ce - lim_dn_st) < 0.0051))
                    lim_lock_e = onep_e & np.isfinite(d_ref) & (at_u | at_d)
                    tradeable = (
                        (v_entry > 0.0) & np.isfinite(vwap_entry) & (vwap_entry > 0.0)
                        & (~d_sus) & (~lim_lock_e) & np.isfinite(y_raw) & (np.abs(y_raw) < 0.35)
                    )

                    # Residualise by same-(day, tau) EW mean over tradeable rows & rank-gaussianise
                    if np.sum(tradeable) >= 50:
                        ew_m = float(np.mean(y_raw[tradeable]))
                        y_res = y_raw - ew_m
                        y_rg = _rank_gauss_1d(y_res, tradeable)
                    else:
                        y_res = np.full(n_s, np.nan, dtype=np.float64)
                        y_rg = np.full(n_s, np.nan, dtype=np.float32)

                    # 3. Own features [n_s, 32] (cross-sectionally standardised per (day, tau) + missing masks)
                    raw_own_r = np.full((n_s, 12), np.nan, dtype=np.float64)
                    for k_l in range(12):
                        bk = b_tau - k_l
                        if bk >= 0:
                            raw_own_r[:, k_l] = r5[:, bk]
                    own_r_mask = np.isfinite(raw_own_r).astype(np.float32)
                    own_r_z = _cs_zscore(raw_own_r)

                    # Volume z-score vs stock's own trailing-20d same-tau mean/std
                    lv_now = np.where(v5[:, b_tau] > 0.0, np.log1p(v5[:, b_tau]), np.nan)
                    ok_vz = np.isfinite(lv_now) & (v_cnt[:, t_i] >= 5) & (v_sd[:, t_i] > 1e-6)
                    vol_z_raw = np.where(ok_vz, np.clip((lv_now - v_mu[:, t_i]) / np.maximum(v_sd[:, t_i], 1e-6), -5.0, 5.0), np.nan)
                    vol_z_m = ok_vz.astype(np.float32)
                    vol_z_cs = _cs_zscore(vol_z_raw[:, None])[:, 0]

                    og_m = np.isfinite(d_og).astype(np.float32)
                    og_cs = _cs_zscore(d_og[:, None])[:, 0]

                    r_so_raw = np.where(np.isfinite(c_now) & (c_now > 0.0) & np.isfinite(d_open) & (d_open > 0.0), c_now / np.maximum(d_open, 1e-12) - 1.0, np.nan)
                    r_so_m = np.isfinite(r_so_raw).astype(np.float32)
                    r_so_cs = _cs_zscore(r_so_raw[:, None])[:, 0]

                    ltm_tau = cum_last_tm[:, b_tau]
                    min_since = np.where(ltm_tau > 0, np.clip(t_min_tau - ltm_tau, 0, 240), float(t_min_tau)).astype(np.float64)
                    min_since_cs = _cs_zscore(min_since[:, None])[:, 0]
                    illiq_flag = (d_liqq == 0).astype(np.float32)

                    f_own = np.zeros((n_s, F_OWN_DIM), dtype=np.float32)
                    f_own[:, 0:12] = own_r_z
                    f_own[:, 12:24] = own_r_mask
                    f_own[:, 24] = vol_z_cs
                    f_own[:, 25] = vol_z_m
                    f_own[:, 26] = og_cs
                    f_own[:, 27] = og_m
                    f_own[:, 28] = r_so_cs
                    f_own[:, 29] = r_so_m
                    f_own[:, 30] = min_since_cs
                    f_own[:, 31] = illiq_flag

                    # 4. Descriptors d_i [n_s, 14]
                    f_desc = np.zeros((n_s, D_DESC_DIM), dtype=np.float32)
                    for q_id in range(N_LIQ_Q):
                        f_desc[d_liqq == q_id, q_id] = 1.0
                    f_desc[:, 5] = log_amt_z
                    f_desc[:, 6] = vol20_z
                    f_desc[:, 7] = d_sw_ldr.astype(np.float32)
                    f_desc[:, 8 + t_i] = 1.0

                    # 5. Latency features F_lat [n_s, 12] (own lagged response to mkt & own sw_l1, NO other groups!)
                    f_lat = np.zeros((n_s, F_LAT_DIM), dtype=np.float32)
                    f_lat[:, 0:6] = betas_day
                    # Lag 1,2,3 5m market and own-SW returns at b_tau
                    mkt_l123 = np.array([
                        np.nan_to_num(mkt_r5[b_tau], nan=0.0),
                        np.nan_to_num(mkt_r5[b_tau - 1], nan=0.0),
                        np.nan_to_num(mkt_r5[b_tau - 2], nan=0.0),
                    ], dtype=np.float32)
                    sw_l123 = np.zeros((n_s, 3), dtype=np.float32)
                    ok_sw = d_sw >= 0
                    if np.any(ok_sw):
                        sw_l123[ok_sw, 0] = np.nan_to_num(sw_ldr_r5[d_sw[ok_sw], b_tau], nan=0.0)
                        sw_l123[ok_sw, 1] = np.nan_to_num(sw_ldr_r5[d_sw[ok_sw], b_tau - 1], nan=0.0)
                        sw_l123[ok_sw, 2] = np.nan_to_num(sw_ldr_r5[d_sw[ok_sw], b_tau - 2], nan=0.0)
                    raw_lat_resp = np.hstack([betas_day[:, 0:3] * mkt_l123[None, :], betas_day[:, 3:6] * sw_l123])
                    f_lat[:, 6:12] = _cs_zscore(raw_lat_resp)

                    # Keep only rows with valid sw_idx and valid liq_q (count both tradeable & untradeable)
                    keep = (d_sw >= 0) & (d_liqq >= 0)
                    n_k = int(np.sum(keep))
                    if n_k == 0:
                        continue
                    trd_k = tradeable[keep]
                    n_rows_yr += n_k
                    n_trd_yr += int(np.sum(trd_k))
                    n_untrd_yr += int(np.sum(~trd_k))

                    yr_own_list.append(f_own[keep].astype(np.float16))
                    yr_desc_list.append(f_desc[keep].astype(np.float16))
                    yr_lat_list.append(f_lat[keep].astype(np.float16))
                    yr_cl_list.append(f_cl[keep].astype(np.float16))
                    yr_yrg_list.append(y_rg[keep].astype(np.float32))
                    yr_yraw_list.append(y_res[keep].astype(np.float32))
                    yr_dtau_list.append(np.full(n_k, dtau_id, dtype=np.int32))
                    yr_sw_list.append(d_sw[keep].astype(np.int8))
                    yr_sym_list.append(s_global[keep].astype(np.int32))
                    yr_liqq_list.append(d_liqq[keep].astype(np.int8))
                    yr_trd_list.append(trd_k.astype(np.int8))
                    yr_bse_list.append(d_bse[keep].astype(np.int8))
                    yr_ldr_list.append(d_sw_ldr[keep].astype(np.int8))

                # End-of-day causal ring buffer updates (strictly AFTER all 6 decision times of day d_cur!)
                # (a) Update 20d same-tau log-volume ring
                v_slot = vol_ptr[s_global] % 20
                for t_i, b_tau in enumerate(TAU_BUCKETS):
                    vol_ring[s_global, t_i, v_slot] = np.where(v5[:, b_tau] > 0.0, np.log1p(v5[:, b_tau]), np.nan).astype(np.float32)
                vol_ptr[s_global] += 1

                # (b) Update 20d OLS sufficient stats ring (using bars b=3..46 strictly <= 14:55!)
                o_slot = ols_ptr[s_global] % 20
                y_b = r5[:, 3:47]  # [n_s, 44]
                day_stats = np.zeros((n_s, 6, 5), dtype=np.float32)
                for lag_i, lag in enumerate((1, 2, 3)):
                    x_m = mkt_r5[3 - lag : 47 - lag][None, :]  # [1, 44]
                    ok_m = np.isfinite(y_b) & np.isfinite(x_m)
                    xm_f = np.where(ok_m, x_m, 0.0)
                    yb_f = np.where(ok_m, y_b, 0.0)
                    day_stats[:, lag_i, 0] = ok_m.sum(axis=1)
                    day_stats[:, lag_i, 1] = xm_f.sum(axis=1)
                    day_stats[:, lag_i, 2] = yb_f.sum(axis=1)
                    day_stats[:, lag_i, 3] = (xm_f * xm_f).sum(axis=1)
                    day_stats[:, lag_i, 4] = (xm_f * yb_f).sum(axis=1)

                    ok_sw_d = d_sw >= 0
                    x_s = np.full((n_s, 44), np.nan, dtype=np.float64)
                    x_s[ok_sw_d] = sw_ldr_r5[d_sw[ok_sw_d], 3 - lag : 47 - lag]
                    ok_sv = np.isfinite(y_b) & np.isfinite(x_s)
                    xs_f = np.where(ok_sv, x_s, 0.0)
                    ys_f = np.where(ok_sv, y_b, 0.0)
                    day_stats[:, 3 + lag_i, 0] = ok_sv.sum(axis=1)
                    day_stats[:, 3 + lag_i, 1] = xs_f.sum(axis=1)
                    day_stats[:, 3 + lag_i, 2] = ys_f.sum(axis=1)
                    day_stats[:, 3 + lag_i, 3] = (xs_f * xs_f).sum(axis=1)
                    day_stats[:, 3 + lag_i, 4] = (xs_f * ys_f).sum(axis=1)
                ols_ring[s_global, o_slot] = day_stats
                ols_ptr[s_global] += 1

            del m_by_date, p_by_date
            gc.collect()

        # Save per-year memmap arrays cleanly (engineering_v2 compact layout!)
        yr_dir = CACHE_DIR / f"y{yr}"
        yr_dir.mkdir(parents=True, exist_ok=True)
        np.save(yr_dir / "f_own.npy", np.concatenate(yr_own_list, axis=0))
        np.save(yr_dir / "f_desc.npy", np.concatenate(yr_desc_list, axis=0))
        np.save(yr_dir / "f_lat.npy", np.concatenate(yr_lat_list, axis=0))
        np.save(yr_dir / "f_cl.npy", np.concatenate(yr_cl_list, axis=0))
        np.save(yr_dir / "y_rg.npy", np.concatenate(yr_yrg_list, axis=0))
        np.save(yr_dir / "y_raw.npy", np.concatenate(yr_yraw_list, axis=0))
        np.save(yr_dir / "dtau_idx.npy", np.concatenate(yr_dtau_list, axis=0))
        np.save(yr_dir / "sw_idx.npy", np.concatenate(yr_sw_list, axis=0))
        np.save(yr_dir / "sym_idx.npy", np.concatenate(yr_sym_list, axis=0))
        np.save(yr_dir / "liq_q.npy", np.concatenate(yr_liqq_list, axis=0))
        np.save(yr_dir / "tradeable.npy", np.concatenate(yr_trd_list, axis=0))
        np.save(yr_dir / "is_bse.npy", np.concatenate(yr_bse_list, axis=0))
        np.save(yr_dir / "is_sw_leader.npy", np.concatenate(yr_ldr_list, axis=0))

        year_meta[str(yr)] = {"n_rows": n_rows_yr, "n_tradeable": n_trd_yr, "n_untradeable": n_untrd_yr}
        tradeability_audit[str(yr)] = {"total": n_rows_yr, "tradeable": n_trd_yr, "masked_untradeable": n_untrd_yr}
        print(
            f"  [MF Data {yr}] {n_rows_yr:,} rows ({n_trd_yr:,} tradeable, {n_untrd_yr:,} masked = {n_untrd_yr/max(n_rows_yr,1)*100:.2f}%) "
            f"in {time.perf_counter()-t_y:.1f}s",
            flush=True,
        )
        del yr_own_list, yr_desc_list, yr_lat_list, yr_cl_list, yr_yrg_list, yr_yraw_list
        del yr_dtau_list, yr_sw_list, yr_sym_list, yr_liqq_list, yr_trd_list, yr_bse_list, yr_ldr_list
        gc.collect()

    # Save GPU-resident factorized group tables & metadata
    np.save(CACHE_DIR / "G_mkt.npy", G_mkt)
    np.save(CACHE_DIR / "G_sw.npy", G_sw)
    np.save(CACHE_DIR / "G_placebo.npy", G_placebo)
    np.save(CACHE_DIR / "G_liqq.npy", G_liqq)
    np.save(CACHE_DIR / "dtau_dates.npy", dtau_dates)
    np.save(CACHE_DIR / "dtau_year.npy", dtau_year)
    np.save(CACHE_DIR / "dtau_day_idx.npy", dtau_day_idx)
    np.save(CACHE_DIR / "dtau_tau_idx.npy", dtau_tau_idx)

    meta = {
        "version": "v0.2a_complete",
        "max_date": str(all_dates[-1]),
        "n_days": n_days_all,
        "n_syms": n_syms_all,
        "n_dtau": n_dtau_total,
        "symbols": all_syms,
        "dates": [str(d) for d in all_dates],
        "years": year_meta,
        "tradeability_audit": tradeability_audit,
        "dims": {
            "F_own": F_OWN_DIM, "D_desc": D_DESC_DIM, "F_lat": F_LAT_DIM,
            "F_cl": F_CL_DIM, "G_mkt": G_MKT_DIM, "G_sw": [N_SW_CANON, G_SW_PER_DIM],
            "G_liqq": G_LIQ_DIM,
        },
        "elapsed_seconds": time.perf_counter() - t0,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[MF Data] COMPLETE in {meta['elapsed_seconds']:.1f}s -> {CACHE_DIR}", flush=True)
    return meta


if __name__ == "__main__":
    build_mf_dataset(force_rebuild=False)
