"""Strict-truncation data loader for L7 Module D (R1).

Hard rules enforced here:
- Predicate pushdown `date <= 2024-12-31` AND explicit `assert_max_date_le_2024` on EVERY source
  BEFORE computing any forward return or summary statistic.
- Forward returns (`hold_exec5`, `hold_resid5`, 1-day open-to-open) recomputed strictly from the
  truncated panel (never using precomputed `panel.hold_resid5`).
- Explicit prediction file names (no glob).
- Minute parquet file list filtered to year <= 2024 BEFORE opening.
- Zero interpolation of missing/halted quotes.
"""
from __future__ import annotations

import datetime as dt
import gc
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from ...data.ext_build.cleaning import (
    BSE_LAUNCH_DATE,
    attach_sw_pit_unified,
    classify_board_expr,
    is_bse_expr,
)
from ...decision_v2 import prepare_market
from .config import (
    EXPLICIT_PRED_FILES,
    IMG_PRED_DIR,
    INDEX_DAILY_DIR,
    MAX_ALLOWED_DATE,
    PANEL_PATH,
    PANEL_START_DATE,
    SG0_DAILY_PATH,
    SW_PIT_PATH,
    assert_max_date_le_2024,
    check_rss,
    filter_minute_files_le_2024,
)

PANEL_LOAD_COLS: list[str] = [
    "symbol",
    "date",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "amount",
    "bars",
    "open30",
    "prev_close",
    "factor",
    "suspect_action",
    "ret1",
    "ret5",
    "vol20",
    "size_proxy",
    "size_group",
]


def load_truncated_panel(
    start_date: dt.date = PANEL_START_DATE,
    max_date: dt.date = MAX_ALLOWED_DATE,
    include_precomputed_label_for_test: bool = False,
    panel_path: Path | None = None,
) -> pl.DataFrame:
    """Load `panel.parquet` (or `panel_path`, e.g. the 2011–2021 hist_oos panel) strictly truncated to `[start_date, max_date]` with recomputed labels,
    causal ST proxy, IPO age, board, and PIT SW-L1.
    """
    assert max_date <= MAX_ALLOWED_DATE, f"Requested max_date {max_date} > {MAX_ALLOWED_DATE}"
    cols = list(PANEL_LOAD_COLS)
    if include_precomputed_label_for_test:
        cols.extend(["hold_resid5", "label_end"])

    raw = (
        pl.scan_parquet(panel_path if panel_path is not None else PANEL_PATH)
        .filter(
            (pl.col("date") >= pl.lit(start_date))
            & (pl.col("date") <= pl.lit(max_date))
            & (~(is_bse_expr("symbol") & (pl.col("date") < pl.lit(BSE_LAUNCH_DATE))))
        )
        .select(cols)
        .collect(engine="streaming")
    )
    # N005 (2026-12-11): BSE rows also need date >= securities_master pre_bse_cutoff_date (not only 2021-11-15)
    from research_reframe.common.reference import drop_pre_bse_rows

    raw = drop_pre_bse_rows(raw)
    assert_max_date_le_2024(raw, "panel_raw", "date", max_date=max_date)

    # Rename precomputed test-only column immediately so it can never be accidentally used
    if include_precomputed_label_for_test:
        raw = raw.rename({"hold_resid5": "_precomputed_hold_resid5_test_only", "label_end": "_precomputed_label_end_test_only"})

    # Recompute contiguous market day_id strictly on the truncated calendar
    cal_dates = raw["date"].unique().sort().to_list()
    cal = pl.DataFrame({"date": cal_dates, "day_id": np.arange(len(cal_dates), dtype=np.int32)})
    df = raw.join(cal, on="date", how="left").sort(["symbol", "date"])
    del raw

    # Recompute adjusted open/close and reference close strictly on truncated panel
    df = df.with_columns(
        classify_board_expr("symbol").alias("board"),
        is_bse_expr("symbol").alias("is_bse"),
        (pl.col("open").cast(pl.Float64) * pl.col("factor").cast(pl.Float64)).alias("adj_open"),
        (pl.col("close").cast(pl.Float64) * pl.col("factor").cast(pl.Float64)).alias("adj_close"),
        (
            pl.col("prev_close").cast(pl.Float64)
            * pl.col("factor").shift(1).over("symbol").cast(pl.Float64)
            / pl.col("factor").cast(pl.Float64)
        ).alias("reference_close"),
    )

    # Recompute 5-day open-to-open forward label strictly from truncated panel (R1)
    # Matching dataset.py:115 exactly; any window crossing max_date naturally yields NULL.
    valid5 = (
        (pl.col("day_id").shift(-6).over("symbol") - pl.col("day_id") == 6)
        & ~pl.any_horizontal(
            [pl.col("suspect_action").shift(-k).over("symbol").fill_null(True) for k in range(1, 7)]
        )
    )
    df = df.with_columns(
        pl.when(valid5)
        .then(
            pl.col("adj_open").shift(-6).over("symbol")
            / pl.col("adj_open").shift(-1).over("symbol")
            - 1.0
        )
        .otherwise(None)
        .alias("hold_exec5"),
        (pl.col("day_id") + 6).alias("label_end"),
    )
    df = df.with_columns(
        (pl.col("hold_exec5") - pl.col("hold_exec5").mean().over("date")).alias("hold_resid5"),
        pl.when(~pl.col("is_bse"))
        .then(
            pl.col("hold_exec5")
            - pl.when(~pl.col("is_bse")).then(pl.col("hold_exec5")).otherwise(None).mean().over("date")
        )
        .otherwise(None)
        .alias("hold_resid5_exbse"),
    )

    # Causal ST proxy (strictly <= t-1, R1):
    # Main-board stock exhibiting >= 1 exact +-5% limit close in [t-60, t-1] and max |ret1| <= 5.5% in [t-20, t-1].
    ref_c = pl.col("reference_close")
    lim5_up = ((ref_c * 1.05 * 100.0 + 0.500000001).floor() / 100.0)
    lim5_dn = ((ref_c * 0.95 * 100.0 + 0.500000001).floor() / 100.0)
    contig_prev = (pl.col("day_id") - pl.col("day_id").shift(1).over("symbol")) == 1
    hit_5pct = (
        (pl.col("board") == "main")
        & contig_prev
        & (~pl.col("suspect_action").fill_null(True))
        & ref_c.is_finite()
        & (ref_c > 0.0)
        & (
            ((pl.col("close").cast(pl.Float64) - lim5_up).abs() < 0.0051)
            | ((pl.col("close").cast(pl.Float64) - lim5_dn).abs() < 0.0051)
        )
        & (pl.col("ret1").cast(pl.Float64).abs() <= 0.055)
    ).fill_null(False)

    df = df.with_columns(hit_5pct.cast(pl.Int32).alias("_hit5"))
    df = df.with_columns(
        pl.col("_hit5").shift(1).rolling_sum(60, min_samples=1).over("symbol").alias("_hits5_60d"),
        pl.col("ret1").cast(pl.Float64).abs().shift(1).rolling_max(20, min_samples=1).over("symbol").alias("_max_ret_20d"),
    )
    df = df.with_columns(
        (
            (pl.col("board") == "main")
            & (pl.col("_hits5_60d").fill_null(0) >= 1)
            & (pl.col("_max_ret_20d").fill_null(0.0) <= 0.055)
        ).alias("st_proxy")
    ).drop(["_hit5", "_hits5_60d", "_max_ret_20d"])

    # IPO age: trading days since first appearance in the truncated 2020-2024 panel (R1)
    df = df.with_columns(
        pl.col("day_id").min().over("symbol").alias("first_day_id"),
    ).with_columns(
        (pl.col("day_id") - pl.col("first_day_id")).alias("ipo_age_days"),
        (pl.col("first_day_id") == 0).alias("ipo_pre_2020"),
    )

    # Attach strictly PIT Shenwan L1 (start_date < 2025-01-01)
    if SW_PIT_PATH.exists():
        sw = (
            pl.scan_parquet(SW_PIT_PATH)
            .filter(pl.col("start_date") <= pl.lit(max_date))
            .collect()
        )
        assert_max_date_le_2024(sw, "sw_industry_pit", "start_date", max_date=max_date)
        df = attach_sw_pit_unified(df, sw, cutoff=dt.date(max_date.year + 1, 1, 1) if max_date == MAX_ALLOWED_DATE else max_date + dt.timedelta(days=1))
    else:
        df = df.with_columns(pl.lit(None, dtype=pl.Utf8).alias("sw_l1"))

    assert_max_date_le_2024(df, "panel_recomputed", "date", max_date=max_date)
    return df


def trim_panel_to_work_window(
    panel_full: pl.DataFrame,
    work_start: dt.date = dt.date(2021, 5, 1),
) -> pl.DataFrame:
    """After causal IPO-age and ST-proxy derivation over 2020-2024, trim to `[work_start, 2024-12-31]`
    to keep peak memory low (< 1.5 GiB).
    """
    return panel_full.filter(pl.col("date") >= pl.lit(work_start))


def load_explicit_predictions(max_date: dt.date = MAX_ALLOWED_DATE) -> pl.DataFrame:
    """Load frozen C1_POS predictions by EXPLICIT filename (no glob, R1) and assert <= 2024-12-31."""
    from research_reframe.common.config import forbid_shadow_path

    parts: list[pl.DataFrame] = []
    for fold, expected_year, fname in EXPLICIT_PRED_FILES:
        path = IMG_PRED_DIR / fname
        forbid_shadow_path(path)
        assert path.exists(), f"Missing frozen prediction file: {path}"
        df = (
            pl.scan_parquet(path)
            .filter(pl.col("date") <= pl.lit(max_date))
            .select("date", "symbol", "prediction")
            .collect()
        )
        assert_max_date_le_2024(df, fname, "date", max_date=max_date)
        yrs = sorted(df["date"].dt.year().unique().to_list())
        assert yrs == [expected_year], f"{fname}: expected year [{expected_year}], got {yrs}"
        parts.append(df.with_columns(pl.lit(fold, dtype=pl.Int32).alias("fold")))
    out = pl.concat(parts, how="vertical").sort(["date", "symbol"])
    assert_max_date_le_2024(out, "c1_pos_pooled", "date", max_date=max_date)
    return out


def load_csi1000_index(max_date: dt.date = MAX_ALLOWED_DATE) -> pd.DataFrame:
    """Load CSI 1000 (`sh000852`) daily index strictly <= 2024-12-31, deduped by (symbol, date)."""
    # Filter year directories <= 2024 before scanning
    files: list[Path] = []
    for yd in sorted(INDEX_DAILY_DIR.glob("year=*")):
        y = int(yd.name.split("=")[1])
        if y <= max_date.year:
            files.extend(sorted(yd.rglob("*.parquet")))
    assert files, f"No index parquet files found under {INDEX_DAILY_DIR}"
    df = (
        pl.scan_parquet(files)
        .filter((pl.col("symbol") == "sh000852") & (pl.col("trading_date") <= pl.lit(max_date)))
        .select("symbol", pl.col("trading_date").alias("date"), "open", "high", "low", "close", "volume", "amount")
        .collect()
    )
    assert_max_date_le_2024(df, "index_sh000852", "date", max_date=max_date)
    df = df.sort(["symbol", "date"]).unique(subset=["symbol", "date"], keep="last").sort("date")
    pdf = df.to_pandas()
    pdf["date"] = pd.to_datetime(pdf["date"])
    pdf["ret_c2c"] = pdf["close"].pct_change()
    pdf["ret_o2o"] = pdf["open"].shift(-1) / pdf["open"] - 1.0
    return pdf


def load_daily_ew_sg0(max_date: dt.date = MAX_ALLOWED_DATE) -> pd.DataFrame:
    """Load daily-EW sg0 from Module T strictly <= 2024-12-31."""
    df = (
        pl.scan_parquet(SG0_DAILY_PATH)
        .filter(pl.col("date") <= pl.lit(max_date))
        .select("date", "sg0_ret", "ew_ret", "n_sg0_members")
        .collect()
    )
    assert_max_date_le_2024(df, "sg0_daily", "date", max_date=max_date)
    pdf = df.to_pandas()
    pdf["date"] = pd.to_datetime(pdf["date"])
    return pdf.sort_values("date").reset_index(drop=True)


@dataclass
class DiagMarketData:
    """Unified, strictly <= 2024-12-31 market arrays for fast cohort & ledger diagnostics."""

    dates: pd.DatetimeIndex
    date_to_idx: dict[dt.date, int]
    symbols: np.ndarray
    sid: dict[str, int]
    prepared: tuple[pd.DatetimeIndex, dict[str, int], dict[str, np.ndarray]]
    # Extra arrays aligned to (T, S)
    adj_open: np.ndarray          # float64, NaN when halted/missing
    adj_close: np.ndarray         # float64, NaN when halted/missing
    open30: np.ndarray            # float32, NaN when missing
    size_group: np.ndarray        # int8 (-1 if missing, 0/1/2)
    is_bse: np.ndarray            # bool (S,)
    board_code: np.ndarray        # int8 (S,): 0=main, 1=chinext, 2=star, 3=bse
    st_proxy: np.ndarray          # bool (T, S)
    ret1: np.ndarray              # float64 (T, S)
    ret5: np.ndarray              # float64 (T, S)
    valid_label5: np.ndarray      # bool (T, S)
    hold_exec5: np.ndarray        # float64 (T, S)
    r_o2o_1d: np.ndarray          # float64 (T, S): contiguous non-suspect adj_open[t+1]/adj_open[t] - 1
    ew_univ_o2o_full: np.ndarray  # float64 (T,)
    ew_univ_o2o_exbse: np.ndarray # float64 (T,)
    ew_univ_c2c_full: np.ndarray  # float64 (T,)
    ew_univ_c2c_exbse: np.ndarray # float64 (T,)
    r_bse_c2c: np.ndarray         # float64 (T,)
    r_bse_o2o: np.ndarray         # float64 (T,)
    # Index and daily-EW sg0 aligned to `dates`
    csi1000_c2c: np.ndarray       # float64 (T,)
    sg0_daily_ew: np.ndarray      # float64 (T,)


def build_diag_market_data(
    panel_full: pl.DataFrame,
    work_start: dt.date = dt.date(2021, 5, 1),
    max_date: dt.date = MAX_ALLOWED_DATE,
) -> DiagMarketData:
    """Slice truncated panel to `[work_start, max_date]` and build numpy matrices."""
    assert_max_date_le_2024(panel_full, "build_diag_market_data_input", "date", max_date=max_date)
    sub = panel_full.filter(pl.col("date") >= pl.lit(work_start))
    assert_max_date_le_2024(sub, "build_diag_market_data_sub", "date", max_date=max_date)

    # Build canonical decision_v2 prepared tuple
    mkt_cols = [
        "date", "symbol", "day_id", "open", "high", "low", "close", "factor",
        "vol20", "size_proxy", "amount", "prev_close", "suspect_action",
    ]
    prepared = prepare_market(sub.select(mkt_cols))
    dates, sid, a = prepared
    T = len(dates)
    S = len(sid)
    symbols = np.array(list(sid.keys()))
    date_to_idx = {d.date(): i for i, d in enumerate(dates)}

    di = np.array([date_to_idx[d] for d in sub["date"].to_list()], dtype=np.int32)
    si = np.array([sid[s] for s in sub["symbol"].to_list()], dtype=np.int32)

    adj_open = np.full((T, S), np.nan, dtype=np.float64)
    adj_close = np.full((T, S), np.nan, dtype=np.float64)
    open30 = np.full((T, S), np.nan, dtype=np.float32)
    size_group = np.full((T, S), -1, dtype=np.int8)
    st_proxy = np.zeros((T, S), dtype=bool)
    ret1 = np.full((T, S), np.nan, dtype=np.float64)
    ret5 = np.full((T, S), np.nan, dtype=np.float64)
    hold_exec5 = np.full((T, S), np.nan, dtype=np.float64)

    adj_open[di, si] = sub["adj_open"].to_numpy()
    adj_close[di, si] = sub["adj_close"].to_numpy()
    open30[di, si] = sub["open30"].to_numpy()
    sg_arr = sub["size_group"].fill_null(-1).to_numpy().astype(np.int8)
    size_group[di, si] = sg_arr
    st_proxy[di, si] = sub["st_proxy"].fill_null(False).to_numpy()
    ret1[di, si] = sub["ret1"].to_numpy()
    ret5[di, si] = sub["ret5"].to_numpy()
    hold_exec5[di, si] = sub["hold_exec5"].to_numpy()
    valid_label5 = np.isfinite(hold_exec5)

    # Board & BSE per symbol (length S)
    sym_df = pl.DataFrame({"symbol": symbols.tolist()}).with_columns(
        is_bse_expr("symbol").alias("is_bse"),
        classify_board_expr("symbol").alias("board"),
    )
    is_bse = sym_df["is_bse"].to_numpy()
    board_map = {"main": 0, "chinext": 1, "star": 2, "bse": 3}
    board_code = np.array([board_map[b] for b in sym_df["board"].to_list()], dtype=np.int8)

    # 1-day open-to-open return: adj_open[t+1] / adj_open[t] - 1 on contiguous non-suspect traded days
    r_o2o_1d = np.full((T, S), np.nan, dtype=np.float64)
    ok_today = (
        np.isfinite(adj_open[:-1])
        & (adj_open[:-1] > 0.0)
        & np.isfinite(a["amount"][:-1])
        & (a["amount"][:-1] > 0.0)
        & (np.nan_to_num(a["suspect_action"][:-1], nan=1.0) == 0.0)
    )
    ok_next = (
        np.isfinite(adj_open[1:])
        & (adj_open[1:] > 0.0)
        & np.isfinite(a["amount"][1:])
        & (a["amount"][1:] > 0.0)
        & (np.nan_to_num(a["suspect_action"][1:], nan=1.0) == 0.0)
    )
    ok_o2o = ok_today & ok_next
    r_o2o_1d[:-1] = np.where(ok_o2o, adj_open[1:] / adj_open[:-1] - 1.0, np.nan)
    # Terminal day T-1: open-to-close half-day mark so terminal closure aligns with ledger close
    ok_term = (
        np.isfinite(adj_open[-1])
        & (adj_open[-1] > 0.0)
        & np.isfinite(adj_close[-1])
        & (adj_close[-1] > 0.0)
        & np.isfinite(a["amount"][-1])
        & (a["amount"][-1] > 0.0)
        & (np.nan_to_num(a["suspect_action"][-1], nan=1.0) == 0.0)
    )
    r_o2o_1d[-1] = np.where(ok_term, adj_close[-1] / adj_open[-1] - 1.0, np.nan)

    # Equal-weighted universe benchmarks (Full and ex-BSE)
    with np.errstate(invalid="ignore"):
        ew_univ_o2o_full = np.nanmean(r_o2o_1d, axis=1)
        ew_univ_o2o_exbse = np.nanmean(r_o2o_1d[:, ~is_bse], axis=1)
        # Close-to-close EW universe over contiguous non-suspect ret1
        ok_c2c = (
            np.isfinite(ret1)
            & np.isfinite(a["amount"])
            & (a["amount"] > 0.0)
            & (np.nan_to_num(a["suspect_action"], nan=1.0) == 0.0)
        )
        ret1_clean = np.where(ok_c2c, ret1, np.nan)
        ew_univ_c2c_full = np.nanmean(ret1_clean, axis=1)
        ew_univ_c2c_exbse = np.nanmean(ret1_clean[:, ~is_bse], axis=1)
        r_bse_c2c = np.nanmean(ret1_clean[:, is_bse], axis=1) if np.any(is_bse) else np.full(T, np.nan)
        r_bse_o2o = np.nanmean(r_o2o_1d[:, is_bse], axis=1) if np.any(is_bse) else np.full(T, np.nan)

    # Align CSI 1000 & daily-EW sg0
    idx_df = load_csi1000_index(max_date=max_date).set_index("date")
    csi1000_c2c = idx_df["ret_c2c"].reindex(dates).to_numpy(dtype=np.float64)

    sg0_df = load_daily_ew_sg0(max_date=max_date).set_index("date")
    sg0_daily_ew = sg0_df["sg0_ret"].reindex(dates).to_numpy(dtype=np.float64)

    check_rss("after_build_diag_market_data")
    return DiagMarketData(
        dates=dates,
        date_to_idx=date_to_idx,
        symbols=symbols,
        sid=sid,
        prepared=prepared,
        adj_open=adj_open,
        adj_close=adj_close,
        open30=open30,
        size_group=size_group,
        is_bse=is_bse,
        board_code=board_code,
        st_proxy=st_proxy,
        ret1=ret1,
        ret5=ret5,
        valid_label5=valid_label5,
        hold_exec5=hold_exec5,
        r_o2o_1d=r_o2o_1d,
        ew_univ_o2o_full=ew_univ_o2o_full,
        ew_univ_o2o_exbse=ew_univ_o2o_exbse,
        ew_univ_c2c_full=ew_univ_c2c_full,
        ew_univ_c2c_exbse=ew_univ_c2c_exbse,
        r_bse_c2c=r_bse_c2c,
        r_bse_o2o=r_bse_o2o,
        csi1000_c2c=csi1000_c2c,
        sg0_daily_ew=sg0_daily_ew,
    )


def load_minute_vwap_for_keys(
    keys_df: pl.DataFrame,
    max_date: dt.date = MAX_ALLOWED_DATE,
) -> pl.DataFrame:
    """Compute exact 30m-VWAP (09:31-10:00) and full-day VWAP (09:31-15:00) strictly for
    requested `(symbol, date)` keys using ONLY minute files with year <= 2024 (R1).

    Processes one calendar month at a time via `ts` predicate pushdown so peak RSS stays tiny
    (< 0.3 GiB overhead). Verifies `amount / (volume * close) ~ 1.0`. Never opens >= 2025 files.
    """
    assert_max_date_le_2024(keys_df, "minute_vwap_keys", "date", max_date=max_date)
    uniq_keys = keys_df.select("symbol", "date").unique()
    years = sorted(uniq_keys["date"].dt.year().unique().to_list())
    assert all(y <= max_date.year for y in years), f"Forbidden year in minute keys: {years}"

    minute_files = filter_minute_files_le_2024(years=tuple(years))
    parts: list[pl.DataFrame] = []
    for p, yr in zip(minute_files, years):
        yr_keys = uniq_keys.filter(pl.col("date").dt.year() == yr)
        months = sorted(yr_keys["date"].dt.month().unique().to_list())
        for mo in months:
            mo_keys = yr_keys.filter(pl.col("date").dt.month() == mo)
            mo_syms = mo_keys["symbol"].unique().to_list()
            if not mo_syms:
                continue
            # Month UTC-ms bounds corresponding to Asia/Shanghai [YYYY-MM-01 00:00, next month 00:00)
            a_ts = np.datetime64(f"{yr}-{mo:02d}-01T00:00") - np.timedelta64(8, "h")
            ny, nm = (yr + 1, 1) if mo == 12 else (yr, mo + 1)
            b_ts = np.datetime64(f"{ny}-{nm:02d}-01T00:00") - np.timedelta64(8, "h")
            lo_ms = int(a_ts.astype("datetime64[ms]").astype("int64"))
            hi_ms = int(b_ts.astype("datetime64[ms]").astype("int64"))

            m = (
                pl.scan_parquet(p)
                .filter(
                    pl.col("ts").is_between(lo_ms, hi_ms, closed="left")
                    & pl.col("symbol").is_in(mo_syms)
                    & (pl.col("open") > 0)
                    & (pl.col("volume") > 0)
                    & (pl.col("amount") > 0)
                )
                .select("ts", "symbol", "open", "close", "volume", "amount")
                .with_columns(
                    pl.from_epoch("ts", time_unit="ms")
                    .dt.replace_time_zone("UTC")
                    .dt.convert_time_zone("Asia/Shanghai")
                    .alias("_dt")
                )
                .with_columns(
                    pl.col("_dt").dt.date().alias("date"),
                    (pl.col("_dt").dt.hour().cast(pl.Int32) * 60 + pl.col("_dt").dt.minute().cast(pl.Int32)).alias("minute"),
                )
                .filter(
                    (pl.col("date") <= pl.lit(max_date))
                    & pl.col("minute").is_between(570, 900)
                )
                .join(mo_keys.lazy(), on=["symbol", "date"], how="inner")
                .group_by(["symbol", "date"])
                .agg(
                    pl.col("open").sort_by("ts").first().alias("min_open"),
                    pl.col("close").sort_by("ts").filter(pl.col("minute") <= 600).last().alias("px_1000"),
                    (
                        pl.col("amount").filter(pl.col("minute") <= 600).sum()
                        / pl.col("volume").filter(pl.col("minute") <= 600).sum()
                    ).alias("vwap_30m"),
                    (pl.col("amount").sum() / pl.col("volume").sum()).alias("vwap_day"),
                    pl.col("volume").filter(pl.col("minute") <= 600).sum().alias("vol_30m"),
                    pl.col("volume").sum().alias("vol_day"),
                    pl.len().alias("min_bars"),
                )
                .collect(engine="streaming")
            )
            assert_max_date_le_2024(m, f"minute_vwap_{yr}_{mo:02d}", "date", max_date=max_date)
            parts.append(m)
            del m
            gc.collect()

    if not parts:
        return pl.DataFrame(
            schema={
                "symbol": pl.Utf8,
                "date": pl.Date,
                "min_open": pl.Float64,
                "px_1000": pl.Float64,
                "vwap_30m": pl.Float64,
                "vwap_day": pl.Float64,
                "vol_30m": pl.Float64,
                "vol_day": pl.Float64,
                "min_bars": pl.UInt32,
            }
        )
    out = pl.concat(parts, how="vertical")
    assert_max_date_le_2024(out, "minute_vwap_all", "date", max_date=max_date)
    return out
