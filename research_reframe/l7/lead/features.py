"""Causal cross-stock lead-lag feature builder for L7 S3 (E025 / I028).

Builds all 20 pre-registered causal features strictly <= 2024-12-31:
- Group (a): Monthly causal trailing-250-day return-correlation clusters (k in {30, 60}).
- Group (b): Point-in-time Shenwan Level-1 (`sw_l1`) from `common.data.load_truncated_panel`.
- Leaders: Top 10% by trailing 20-day mean amount (`size_proxy`) within each group.
- Daily & intraday minute-bar features: leader 1d/5d EW returns, own-minus-leader gaps,
  group EW returns, leaders' last-30m returns (`14:30->15:00` CST), and exact trailing-20-day
  OLS betas to lagged leader 5-minute returns (`lags 1..3` for `sw_l1`, `lag 1` for `clust30`),
  streamed from `{2020..2024}.parquet` strictly <= 2024-12-31 with zero interpolation.
"""
from __future__ import annotations

import datetime as dt
import gc
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from sklearn.cluster import MiniBatchKMeans

from research_reframe.common.config import (
    MAX_ALLOWED_DATE,
    QUANT_ROOT,
    REFRAME_ROOT,
    assert_max_date_le_2024,
    filter_minute_files_le_2024,
)
from research_reframe.common.data import load_truncated_panel
from research_reframe.common.resources import tree_rss_gib

LEAD_DIR = REFRAME_ROOT / "l7" / "lead"
RESULTS_DIR = LEAD_DIR / "results"
FEATURES_CACHE_PATH = RESULTS_DIR / "lead_features_2020_2024.parquet"

LEAD_FEATURE_NAMES: tuple[str, ...] = (
    # Group (b): PIT sw_l1 (10 features)
    "lead_sw_ret1",
    "lead_sw_ret5",
    "lead_sw_gap1",
    "lead_sw_gap5",
    "grp_sw_ret1",
    "grp_sw_ret5",
    "lead_sw_close30",
    "beta_sw_lag1",
    "beta_sw_lag2",
    "beta_sw_lag3",
    # Group (a1): Monthly causal correlation clusters k=30 (7 features)
    "lead_c30_ret1",
    "lead_c30_ret5",
    "lead_c30_gap1",
    "lead_c30_gap5",
    "grp_c30_ret1",
    "lead_c30_close30",
    "beta_c30_lag1",
    # Group (a2): Monthly causal correlation clusters k=60 (3 features)
    "lead_c60_ret1",
    "lead_c60_gap1",
    "lead_c60_gap5",
)
assert len(LEAD_FEATURE_NAMES) == 20

CST_OFFSET_MS: int = 8 * 3600 * 1000


def build_monthly_causal_corr_clusters(
    panel_ret: pl.DataFrame,
    *,
    ks: tuple[int, ...] = (30, 60),
    window_days: int = 250,
    min_valid_days: int = 120,
    seed: int = 42,
) -> pl.DataFrame:
    """Build strictly causal monthly trailing-250-day return-correlation clusters.

    At the close of each calendar month `m`, clusters all stocks with >= `min_valid_days` valid
    `ret1` observations in `[m_end - window_days + 1, m_end]` using spherical K-Means on
    row-standardized returns (`||u - v||^2 = 2 * (1 - corr)`), then freezes assignments for
    EVERY trading day in calendar month `m + 1`. Zero future leakage.
    """
    assert_max_date_le_2024(panel_ret, "cluster_input_panel")
    cal = (
        panel_ret.select("date", "day_id")
        .unique()
        .sort("day_id")
        .with_columns(
            pl.col("date").dt.year().alias("yr"),
            pl.col("date").dt.month().alias("mo"),
        )
    )
    month_bounds = (
        cal.group_by(["yr", "mo"])
        .agg(
            pl.col("day_id").min().alias("d_start"),
            pl.col("day_id").max().alias("d_end"),
        )
        .sort("d_start")
    )
    m_starts = month_bounds["d_start"].to_list()
    m_ends = month_bounds["d_end"].to_list()
    day_ids_u = cal["day_id"].to_numpy()
    t_cnt = int(day_ids_u.max()) + 1

    symbols = sorted(panel_ret["symbol"].unique().to_list())
    s_cnt = len(symbols)
    sym_map = pl.DataFrame({"symbol": symbols, "s_idx": np.arange(s_cnt, dtype=np.int32)})

    # Dense [S, T] daily return matrix (float32, NaN where missing)
    ret_mat = np.full((s_cnt, t_cnt), np.nan, dtype=np.float32)
    j = panel_ret.select("symbol", "day_id", "ret1").join(sym_map, on="symbol", how="left")
    ret_mat[j["s_idx"].to_numpy(), j["day_id"].to_numpy()] = j["ret1"].to_numpy().astype(np.float32)
    del j

    # Assign cluster labels per (s_idx, month_idx) strictly from previous month end!
    clust_mats: dict[int, np.ndarray] = {k: np.full((s_cnt, t_cnt), -1, dtype=np.int16) for k in ks}

    for m_idx in range(len(m_ends) - 1):
        m_end = int(m_ends[m_idx])
        next_start = int(m_starts[m_idx + 1])
        next_end = int(m_ends[m_idx + 1])

        w_lo = max(0, m_end - window_days + 1)
        sub = ret_mat[:, w_lo : m_end + 1]  # strictly <= m_end!
        valid = np.isfinite(sub)
        n_val = valid.sum(axis=1)
        elig = np.flatnonzero(n_val >= min_valid_days)
        if len(elig) < max(ks) * 2:
            continue

        X = sub[elig].astype(np.float32, copy=True)
        # Center each stock's returns over its valid days, fill missing with 0, L2-normalize
        v_e = np.isfinite(X)
        cnt_e = np.maximum(v_e.sum(axis=1, keepdims=True), 1)
        mean_e = np.where(v_e, X, 0.0).sum(axis=1, keepdims=True) / cnt_e
        X = np.where(v_e, X - mean_e, 0.0)
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        good_n = norms[:, 0] > 1e-8
        elig = elig[good_n]
        X = X[good_n] / norms[good_n]

        for k in ks:
            if len(elig) < k * 2:
                continue
            km = MiniBatchKMeans(
                n_clusters=k,
                batch_size=min(2048, len(elig)),
                n_init=3,
                max_iter=60,
                random_state=seed + k * 100 + m_idx,
            )
            labels = km.fit_predict(X).astype(np.int16)
            clust_mats[k][elig, next_start : next_end + 1] = labels[:, None]

    # Map back onto panel_ret rows
    base = panel_ret.select("symbol", "date", "day_id").join(sym_map, on="symbol", how="left")
    si = base["s_idx"].to_numpy()
    di = base["day_id"].to_numpy()
    out = base.select("symbol", "date", "day_id").with_columns(
        [
            pl.Series(f"clust{k}", clust_mats[k][si, di], dtype=pl.Int16).replace(-1, None)
            for k in ks
        ]
    )
    del ret_mat, clust_mats
    gc.collect()
    return out


def compute_exact_rolling_ols_beta(
    df_stats: pl.DataFrame,
    prefix: str,
    *,
    window_days: int = 20,
    min_bars: int = 100,
    clip_abs: float = 5.0,
) -> pl.Series:
    """Compute exact trailing-`window_days` OLS beta from daily sufficient statistics
    `(cnt, sx, sy, sxx, sxy)` sorted by `(symbol, day_id)`. Pure vectorized Polars."""
    c_col = f"{prefix}_cnt"
    sx_col = f"{prefix}_sx"
    sy_col = f"{prefix}_sy"
    sxx_col = f"{prefix}_sxx"
    sxy_col = f"{prefix}_sxy"

    roll = df_stats.select(
        pl.col(c_col).fill_null(0).rolling_sum(window_size=window_days, min_samples=1).over("symbol").alias("rn"),
        pl.col(sx_col).fill_null(0.0).rolling_sum(window_size=window_days, min_samples=1).over("symbol").alias("rx"),
        pl.col(sy_col).fill_null(0.0).rolling_sum(window_size=window_days, min_samples=1).over("symbol").alias("ry"),
        pl.col(sxx_col).fill_null(0.0).rolling_sum(window_size=window_days, min_samples=1).over("symbol").alias("rxx"),
        pl.col(sxy_col).fill_null(0.0).rolling_sum(window_size=window_days, min_samples=1).over("symbol").alias("rxy"),
    )
    rn = roll["rn"].to_numpy().astype(np.float64)
    rx = roll["rx"].to_numpy().astype(np.float64)
    ry = roll["ry"].to_numpy().astype(np.float64)
    rxx = roll["rxx"].to_numpy().astype(np.float64)
    rxy = roll["rxy"].to_numpy().astype(np.float64)

    denom = rxx - (rx * rx) / np.maximum(rn, 1.0)
    numer = rxy - (rx * ry) / np.maximum(rn, 1.0)
    ok = (rn >= min_bars) & np.isfinite(denom) & (denom > 1e-10) & np.isfinite(numer)
    beta = np.full(len(rn), np.nan, dtype=np.float32)
    beta[ok] = np.clip(numer[ok] / denom[ok], -clip_abs, clip_abs).astype(np.float32)
    return pl.Series(f"beta_{prefix}", beta, dtype=pl.Float32)


def _compute_minute_daily_stats_for_year(
    year: int,
    grp_meta_yr: pl.DataFrame,
) -> pl.DataFrame:
    """Stream one year (`{year}.parquet`, strictly <= 2024) in 4 quarterly chunks to compute:
    - per-stock-day `close30_m` (`14:30->15:00` CST return)
    - per-stock-day sufficient stats `(cnt, sx, sy, sxx, sxy)` for 5-minute lagged leader OLS betas:
      `sw_lag1`, `sw_lag2`, `sw_lag3`, `c30_lag1`.
    Peak RSS stays < 1.8 GiB; zero cross-day boundary leakage; zero interpolation.
    """
    assert 2020 <= year <= 2024, f"Forbidden minute year: {year}"
    pq_path = filter_minute_files_le_2024(QUANT_ROOT, years=(year,))[0]

    # Map groups & leader flags for this year
    meta = grp_meta_yr.select("date", "symbol", "sw_id", "is_lead_sw", "c30_id", "is_lead_c30")
    valid_dates_yr = set(meta["date"].unique().to_list())

    # Process in 4 quarterly windows via UTC ms predicate pushdown
    quarters = [
        (dt.date(year, 1, 1), dt.date(year, 4, 1)),
        (dt.date(year, 4, 1), dt.date(year, 7, 1)),
        (dt.date(year, 7, 1), dt.date(year, 10, 1)),
        (dt.date(year, 10, 1), dt.date(year + 1, 1, 1)),
    ]
    out_parts: list[pl.DataFrame] = []

    for q_lo, q_hi in quarters:
        # CST midnight -> UTC ms is midnight - 8h
        ts_lo = int(dt.datetime(q_lo.year, q_lo.month, q_lo.day, tzinfo=dt.timezone.utc).timestamp() * 1000) - CST_OFFSET_MS
        ts_hi = int(dt.datetime(q_hi.year, q_hi.month, q_hi.day, tzinfo=dt.timezone.utc).timestamp() * 1000) - CST_OFFSET_MS

        # Aggregate 1-minute bars to 48 five-minute bars (0..23 morning, 24..47 afternoon) directly inside Polars
        q_raw = (
            pl.scan_parquet(pq_path)
            .filter((pl.col("ts") >= ts_lo) & (pl.col("ts") < ts_hi))
            .select("ts", "symbol", "open", "close")
            .with_columns(pl.from_epoch(pl.col("ts") + CST_OFFSET_MS, time_unit="ms").alias("_dt_cst"))
            .with_columns(
                pl.col("_dt_cst").dt.date().alias("date"),
                (pl.col("_dt_cst").dt.hour().cast(pl.Int32) * 60 + pl.col("_dt_cst").dt.minute().cast(pl.Int32)).alias("_mod"),
            )
            .filter(
                (pl.col("date") <= pl.lit(MAX_ALLOWED_DATE))
                & (((pl.col("_mod") >= 571) & (pl.col("_mod") <= 690)) | ((pl.col("_mod") >= 781) & (pl.col("_mod") <= 900)))
            )
            .with_columns(
                pl.when(pl.col("_mod") <= 690)
                .then((pl.col("_mod") - 571) // 5)
                .otherwise(24 + (pl.col("_mod") - 781) // 5)
                .cast(pl.Int16)
                .alias("bar5")
            )
            .sort(["date", "symbol", "ts"])
            .group_by(["date", "symbol", "bar5"], maintain_order=False)
            .agg(
                pl.col("open").first().alias("b_open"),
                pl.col("close").last().alias("b_close"),
            )
            .collect(engine="streaming")
        )
        if len(q_raw) == 0:
            continue
        assert_max_date_le_2024(q_raw, f"minute_5m_{year}_{q_lo}")

        # Filter to panel symbols/dates and compute strictly contiguous within-day 5m returns + close30
        b5 = (
            q_raw.join(meta, on=["date", "symbol"], how="inner")
            .sort(["date", "symbol", "bar5"])
            .with_columns(
                pl.col("bar5").shift(1).over(["date", "symbol"]).alias("_pb"),
                pl.col("b_close").shift(1).over(["date", "symbol"]).alias("_pc"),
            )
            .with_columns(
                pl.when((pl.col("bar5") == 0) & (pl.col("b_open") > 0.0) & (pl.col("b_close") > 0.0))
                .then(pl.col("b_close") / pl.col("b_open") - 1.0)
                .when((pl.col("_pb") == pl.col("bar5") - 1) & (pl.col("_pc") > 0.0) & (pl.col("b_close") > 0.0))
                .then(pl.col("b_close") / pl.col("_pc") - 1.0)
                .otherwise(None)
                .clip(-0.15, 0.15)
                .cast(pl.Float64)
                .alias("r5m")
            )
            .drop("_pb", "_pc")
        )
        del q_raw

        # Last-30-minute return per (date, symbol): close(bar5=47) / open(bar5=42) - 1 (14:30->15:00 CST)
        c30_df = (
            b5.filter(pl.col("bar5").is_in([42, 47]))
            .group_by(["date", "symbol"])
            .agg(
                pl.col("b_open").filter(pl.col("bar5") == 42).first().alias("_o42"),
                pl.col("b_close").filter(pl.col("bar5") == 47).first().alias("_c47"),
            )
            .with_columns(
                pl.when(pl.col("_o42").is_finite() & (pl.col("_o42") > 0.0) & pl.col("_c47").is_finite() & (pl.col("_c47") > 0.0))
                .then(pl.col("_c47") / pl.col("_o42") - 1.0)
                .otherwise(None)
                .clip(-0.20, 0.20)
                .cast(pl.Float32)
                .alias("close30_m")
            )
            .select("date", "symbol", "close30_m")
        )

        # Leader 5m EW return per (date, sw_id, bar5) with lags 1, 2, 3 (strictly within day!)
        lead_sw_5m = (
            b5.filter(pl.col("is_lead_sw") & pl.col("sw_id").is_not_null() & pl.col("r5m").is_finite())
            .group_by(["date", "sw_id", "bar5"])
            .agg(pl.col("r5m").mean().alias("_ls"))
            .sort(["date", "sw_id", "bar5"])
            .with_columns(
                pl.when(pl.col("bar5").shift(1).over(["date", "sw_id"]) == pl.col("bar5") - 1)
                .then(pl.col("_ls").shift(1).over(["date", "sw_id"])).otherwise(None).alias("x_sw1"),
                pl.when(pl.col("bar5").shift(2).over(["date", "sw_id"]) == pl.col("bar5") - 2)
                .then(pl.col("_ls").shift(2).over(["date", "sw_id"])).otherwise(None).alias("x_sw2"),
                pl.when(pl.col("bar5").shift(3).over(["date", "sw_id"]) == pl.col("bar5") - 3)
                .then(pl.col("_ls").shift(3).over(["date", "sw_id"])).otherwise(None).alias("x_sw3"),
            )
            .select("date", "sw_id", "bar5", "x_sw1", "x_sw2", "x_sw3")
        )

        # Leader 5m EW return per (date, c30_id, bar5) with lag 1
        lead_c30_5m = (
            b5.filter(pl.col("is_lead_c30") & pl.col("c30_id").is_not_null() & pl.col("r5m").is_finite())
            .group_by(["date", "c30_id", "bar5"])
            .agg(pl.col("r5m").mean().alias("_lc"))
            .sort(["date", "c30_id", "bar5"])
            .with_columns(
                pl.when(pl.col("bar5").shift(1).over(["date", "c30_id"]) == pl.col("bar5") - 1)
                .then(pl.col("_lc").shift(1).over(["date", "c30_id"])).otherwise(None).alias("x_c301"),
            )
            .select("date", "c30_id", "bar5", "x_c301")
        )

        # Join lagged leader 5m returns back and aggregate exact daily OLS sufficient stats
        j5 = (
            b5.filter(pl.col("r5m").is_finite())
            .select("date", "symbol", "bar5", "sw_id", "c30_id", "r5m")
            .join(lead_sw_5m, on=["date", "sw_id", "bar5"], how="left")
            .join(lead_c30_5m, on=["date", "c30_id", "bar5"], how="left")
        )

        def _agg_exprs(x_col: str, pfx: str) -> list[pl.Expr]:
            ok = pl.col(x_col).is_finite()
            return [
                ok.sum().cast(pl.Int32).alias(f"{pfx}_cnt"),
                pl.when(ok).then(pl.col(x_col)).otherwise(0.0).sum().alias(f"{pfx}_sx"),
                pl.when(ok).then(pl.col("r5m")).otherwise(0.0).sum().alias(f"{pfx}_sy"),
                pl.when(ok).then(pl.col(x_col) * pl.col(x_col)).otherwise(0.0).sum().alias(f"{pfx}_sxx"),
                pl.when(ok).then(pl.col(x_col) * pl.col("r5m")).otherwise(0.0).sum().alias(f"{pfx}_sxy"),
            ]

        daily_suf = j5.group_by(["date", "symbol"]).agg(
            _agg_exprs("x_sw1", "sw_lag1")
            + _agg_exprs("x_sw2", "sw_lag2")
            + _agg_exprs("x_sw3", "sw_lag3")
            + _agg_exprs("x_c301", "c30_lag1")
        )
        q_out = daily_suf.join(c30_df, on=["date", "symbol"], how="full", coalesce=True)
        out_parts.append(q_out)
        del b5, c30_df, lead_sw_5m, lead_c30_5m, j5, daily_suf
        gc.collect()

    return pl.concat(out_parts, how="vertical") if out_parts else pl.DataFrame()


def build_or_load_lead_features(*, force_rebuild: bool = False) -> pl.DataFrame:
    """Build or load cached 20 causal lead-lag features (`2020–2024`, strictly `<= 2024-12-31`)."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if FEATURES_CACHE_PATH.exists() and not force_rebuild:
        df = pl.read_parquet(FEATURES_CACHE_PATH)
        assert_max_date_le_2024(df, "cached_lead_features")
        assert all(c in df.columns for c in LEAD_FEATURE_NAMES)
        return df

    t0 = time.perf_counter()
    print("[S3 Features] Loading truncated panel (<= 2024-12-31) for causal groups & daily features...", flush=True)
    panel = load_truncated_panel(
        use_cache=True,
        columns=["symbol", "date", "day_id", "ret1", "ret5", "amount", "size_proxy", "sw_l1"],
    )
    assert_max_date_le_2024(panel, "lead_feat_panel")

    # 1. Causal monthly correlation clusters k in {30, 60}
    t_cl = time.perf_counter()
    clust_df = build_monthly_causal_corr_clusters(panel.select("symbol", "date", "day_id", "ret1"), ks=(30, 60))
    print(f"[S3 Features] Built monthly causal correlation clusters (k=30,60) in {time.perf_counter()-t_cl:.1f}s.", flush=True)

    # Encode sw_l1 to compact integer sw_id
    sw_vals = sorted(panel["sw_l1"].drop_nulls().unique().to_list())
    sw_lut = pl.DataFrame({"sw_l1": sw_vals, "sw_id": np.arange(len(sw_vals), dtype=np.int16)})

    base = (
        panel.join(clust_df.select("symbol", "date", "clust30", "clust60"), on=["symbol", "date"], how="left")
        .join(sw_lut, on="sw_l1", how="left")
        .rename({"clust30": "c30_id", "clust60": "c60_id"})
        .with_columns(
            (pl.col("amount").is_finite() & (pl.col("amount") > 0.0) & pl.col("size_proxy").is_finite() & (pl.col("size_proxy") > 0.0)).alias("_trad")
        )
    )

    # Identify top-10% leaders by trailing 20d amount (`size_proxy`) within each group on each day
    def _add_leader_flag(df_in: pl.DataFrame, g_col: str, flag_col: str) -> pl.DataFrame:
        return df_in.with_columns(
            pl.when(pl.col("_trad") & pl.col(g_col).is_not_null())
            .then(
                (pl.col("size_proxy").rank(method="ordinal", descending=True).over(["date", g_col])
                 <= (pl.col("_trad").sum().over(["date", g_col]) * 0.10).ceil().clip(lower_bound=1))
                & (pl.col("_trad").sum().over(["date", g_col]) >= 5)
            )
            .otherwise(False)
            .alias(flag_col)
        )

    base = _add_leader_flag(base, "sw_id", "is_lead_sw")
    base = _add_leader_flag(base, "c30_id", "is_lead_c30")
    base = _add_leader_flag(base, "c60_id", "is_lead_c60")

    # 2. Stream minute bars year-by-year (2020..2024 strictly <= 2024) for close30 & lagged 5m beta sufficient stats
    min_parts: list[pl.DataFrame] = []
    for yr in (2020, 2021, 2022, 2023, 2024):
        ty = time.perf_counter()
        sub_meta = base.filter(pl.col("date").dt.year() == yr).select(
            "date", "symbol", "sw_id", "is_lead_sw", "c30_id", "is_lead_c30"
        )
        m_yr = _compute_minute_daily_stats_for_year(yr, sub_meta)
        min_parts.append(m_yr)
        print(f"  [S3 Minute {yr}] {len(m_yr):,} stock-days in {time.perf_counter()-ty:.1f}s, RSS={tree_rss_gib():.2f} GiB", flush=True)
        del sub_meta
        gc.collect()

    min_all = pl.concat(min_parts, how="vertical")
    del min_parts
    gc.collect()

    full = base.join(min_all, on=["date", "symbol"], how="left").sort(["symbol", "day_id"])
    del base, min_all, clust_df, panel
    gc.collect()

    # 3. Compute exact trailing-20-day 5-minute lagged leader OLS betas
    beta_cols = [
        compute_exact_rolling_ols_beta(full, "sw_lag1", window_days=20, min_bars=100),
        compute_exact_rolling_ols_beta(full, "sw_lag2", window_days=20, min_bars=100),
        compute_exact_rolling_ols_beta(full, "sw_lag3", window_days=20, min_bars=100),
        compute_exact_rolling_ols_beta(full, "c30_lag1", window_days=20, min_bars=100),
    ]
    full = full.with_columns(beta_cols)

    # 4. Compute daily leader & group EW returns + catch-up gaps + leaders' last-30m returns
    def _group_agg(df_in: pl.DataFrame, g_col: str, flag_col: str, pfx: str, with_c30: bool, with_grp5: bool) -> pl.DataFrame:
        aggs = [
            pl.col("ret1").filter(pl.col(flag_col) & pl.col("ret1").is_finite()).mean().cast(pl.Float32).alias(f"lead_{pfx}_ret1"),
            pl.col("ret5").filter(pl.col(flag_col) & pl.col("ret5").is_finite()).mean().cast(pl.Float32).alias(f"lead_{pfx}_ret5"),
            pl.col("ret1").filter(pl.col("_trad") & pl.col("ret1").is_finite()).mean().cast(pl.Float32).alias(f"grp_{pfx}_ret1"),
        ]
        if with_grp5:
            aggs.append(pl.col("ret5").filter(pl.col("_trad") & pl.col("ret5").is_finite()).mean().cast(pl.Float32).alias(f"grp_{pfx}_ret5"))
        if with_c30:
            aggs.append(pl.col("close30_m").filter(pl.col(flag_col) & pl.col("close30_m").is_finite()).mean().cast(pl.Float32).alias(f"lead_{pfx}_close30"))
        g_df = df_in.filter(pl.col(g_col).is_not_null()).group_by(["date", g_col]).agg(aggs)
        return df_in.join(g_df, on=["date", g_col], how="left")

    full = _group_agg(full, "sw_id", "is_lead_sw", "sw", with_c30=True, with_grp5=True)
    full = _group_agg(full, "c30_id", "is_lead_c30", "c30", with_c30=True, with_grp5=False)
    full = _group_agg(full, "c60_id", "is_lead_c60", "c60", with_c30=False, with_grp5=False)

    full = full.with_columns(
        (pl.col("ret1").cast(pl.Float32) - pl.col("lead_sw_ret1")).alias("lead_sw_gap1"),
        (pl.col("ret5").cast(pl.Float32) - pl.col("lead_sw_ret5")).alias("lead_sw_gap5"),
        (pl.col("ret1").cast(pl.Float32) - pl.col("lead_c30_ret1")).alias("lead_c30_gap1"),
        (pl.col("ret5").cast(pl.Float32) - pl.col("lead_c30_ret5")).alias("lead_c30_gap5"),
        (pl.col("ret1").cast(pl.Float32) - pl.col("lead_c60_ret1")).alias("lead_c60_gap1"),
        (pl.col("ret5").cast(pl.Float32) - pl.col("lead_c60_ret5")).alias("lead_c60_gap5"),
    )

    out_df = full.select(["symbol", "date", "day_id", *LEAD_FEATURE_NAMES]).sort(["symbol", "date"])
    assert_max_date_le_2024(out_df, "lead_features_final")
    tmp = FEATURES_CACHE_PATH.with_suffix(".parquet.tmp")
    out_df.write_parquet(tmp, compression="zstd", compression_level=3)
    tmp.replace(FEATURES_CACHE_PATH)
    print(f"[S3 Features] Saved {len(out_df):,} rows x {len(LEAD_FEATURE_NAMES)} features in {time.perf_counter()-t0:.1f}s.", flush=True)
    return out_df
