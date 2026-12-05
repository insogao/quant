"""Minute-bar verification and daily fill-statistic extraction for L7 Idea I020.

Strict rules:
- Zero reads >= 2025-01-01 or >= 2026-10-01 (asserted via parquet metadata AND row timestamps).
- Zero interpolation of missing 1-minute or 5-minute bars.
- Peak RSS kept well below 5.0 GiB by streaming half-month windows.
- Exact mathematical equivalence between bar-by-bar chronological fill simulation and
  daily sufficient statistics (`max_high_{1m,5m}`, `stress_cap_{1m,5m}`), verified by pytest.
"""
from __future__ import annotations

import calendar
import datetime as dt
import gc
import time
from pathlib import Path
from typing import Iterable
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl
import pyarrow.parquet as pq

from ...dataset import ROOT, disk_check
from ...l5.probe.data import tree_rss_gib

MAX_ALLOWED_DATE: dt.date = dt.date(2024, 12, 31)
FORBIDDEN_TEST_START: dt.date = dt.date(2025, 1, 1)
FORBIDDEN_HOLDOUT_START: dt.date = dt.date(2026, 10, 1)
SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")

MINUTE_YEARS_VERIFY: tuple[int, ...] = (2021, 2022, 2023, 2024)
MINUTE_YEARS_VAL: tuple[int, ...] = (2022, 2023, 2024)
FACTOR_PATH: Path = ROOT / "复权因子" / "all.parquet"


def assert_minute_parquet_date_bounds(path: Path, expected_year: int) -> dict[str, object]:
    """Assert via Parquet row-group metadata that no timestamp >= 2025-01-01 exists."""
    assert expected_year <= 2024, f"Forbidden minute year requested: {expected_year}"
    pf = pq.ParquetFile(path)
    ts_idx = pf.schema_arrow.get_field_index("ts")
    assert ts_idx >= 0, f"Missing 'ts' column in {path}"
    mins: list[int] = []
    maxs: list[int] = []
    for rg in range(pf.metadata.num_row_groups):
        st = pf.metadata.row_group(rg).column(ts_idx).statistics
        if st is not None and st.has_min_max:
            mins.append(int(st.min))
            maxs.append(int(st.max))
    assert mins and maxs, f"Missing ts statistics in {path}"
    mn_dt = dt.datetime.fromtimestamp(min(mins) / 1000.0, SHANGHAI_TZ)
    mx_dt = dt.datetime.fromtimestamp(max(maxs) / 1000.0, SHANGHAI_TZ)
    assert mx_dt.date() <= MAX_ALLOWED_DATE, f"{path}: max date {mx_dt.date()} > {MAX_ALLOWED_DATE}"
    assert mx_dt.date() < FORBIDDEN_TEST_START, f"{path}: forbidden test date {mx_dt.date()}"
    assert mx_dt.date() < FORBIDDEN_HOLDOUT_START, f"{path}: forbidden holdout date {mx_dt.date()}"
    assert mn_dt.year == expected_year and mx_dt.year == expected_year, (
        f"{path}: unexpected year range {mn_dt.date()}..{mx_dt.date()} for {expected_year}"
    )
    return {
        "path": str(path),
        "year": expected_year,
        "rows": int(pf.metadata.num_rows),
        "row_groups": int(pf.metadata.num_row_groups),
        "min_ts_shanghai": mn_dt.isoformat(),
        "max_ts_shanghai": mx_dt.isoformat(),
    }


def check_tp_fill_bar_by_bar(
    slots: np.ndarray,
    highs: np.ndarray,
    volumes: np.ndarray,
    limit_raw: float,
    fill_rule: str,
    eps: float = 1e-9,
) -> bool:
    """Chronological bar-by-bar reference fill evaluator (no look-ahead, no interpolation).

    Parameters
    ----------
    slots : 1D int array, strictly increasing canonical clock bar indices for one symbol-day
        (0..240 for 1m; 0..47 for 5m). Missing bars are simply absent.
    highs : 1D float array of traded highs for each observed bar.
    volumes : 1D float array of volumes for each observed bar.
    limit_raw : float, resting take-profit limit price on 0.01 RMB grid.
    fill_rule : 'conservative' or 'stress'.
    """
    n = len(slots)
    if n == 0 or not np.isfinite(limit_raw):
        return False
    if fill_rule == "conservative":
        for idx in range(n):
            if volumes[idx] > 0.0 and highs[idx] >= limit_raw + 0.01 - eps:
                return True
        return False
    if fill_rule == "stress":
        for idx in range(n - 1):
            if (
                volumes[idx] > 0.0
                and highs[idx] >= limit_raw + 0.01 - eps
                and slots[idx + 1] == slots[idx] + 1
                and volumes[idx + 1] > 0.0
                and highs[idx + 1] >= limit_raw - eps
            ):
                return True
        return False
    raise ValueError(f"Unknown fill_rule={fill_rule!r}")


def aggregate_chunk_bars(df: pl.DataFrame) -> pl.DataFrame:
    """Aggregate clean 1-minute bars into exact daily 1m & 5m TP sufficient statistics.

    Input columns required: `ts`, `symbol`, `open`, `high`, `low`, `volume`.
    Returns one row per `(symbol, date)` with:
    - `max_high_1m`, `stress_cap_1m`, `n_bars_1m`, `n_pos_vol_1m`
    - `max_high_5m`, `stress_cap_5m`, `n_bars_5m`, `n_pos_vol_5m`
    """
    if df.is_empty():
        return pl.DataFrame(
            schema={
                "symbol": pl.String,
                "date": pl.Date,
                "max_high_1m": pl.Float64,
                "stress_cap_1m": pl.Float64,
                "n_bars_1m": pl.UInt16,
                "n_pos_vol_1m": pl.UInt16,
                "max_high_5m": pl.Float64,
                "stress_cap_5m": pl.Float64,
                "n_bars_5m": pl.UInt8,
                "n_pos_vol_5m": pl.UInt8,
            }
        )

    x = (
        df.filter(
            (pl.col("open") > 0.0)
            & (pl.col("high") > 0.0)
            & (pl.col("low") > 0.0)
            & (pl.col("volume") >= 0.0)
        )
        .unique(["symbol", "ts"])
        .with_columns(
            pl.from_epoch("ts", time_unit="ms")
            .dt.replace_time_zone("UTC")
            .dt.convert_time_zone("Asia/Shanghai")
            .alias("dt")
        )
        .with_columns(
            pl.col("dt").dt.date().alias("date"),
            (
                pl.col("dt").dt.hour().cast(pl.Int32) * 60
                + pl.col("dt").dt.minute().cast(pl.Int32)
            ).alias("mod"),
        )
    )
    if x.is_empty():
        return aggregate_chunk_bars(x.head(0))

    max_d = x["date"].max()
    assert max_d is not None and max_d <= MAX_ALLOWED_DATE, f"Forbidden date in minute chunk: {max_d}"

    x = (
        x.filter(pl.col("mod").is_between(570, 690) | pl.col("mod").is_between(781, 900))
        .with_columns(
            pl.when(pl.col("mod") <= 690)
            .then(pl.col("mod") - 570)
            .otherwise(121 + (pl.col("mod") - 781))
            .cast(pl.Int16)
            .alias("slot_1m"),
            pl.when(pl.col("mod") <= 575)
            .then(0)
            .when(pl.col("mod") <= 690)
            .then((pl.col("mod") - 571) // 5)
            .otherwise(24 + (pl.col("mod") - 781) // 5)
            .cast(pl.Int16)
            .alias("slot_5m"),
        )
        .select("symbol", "date", "slot_1m", "slot_5m", "high", "volume")
        .sort(["symbol", "date", "slot_1m"])
    )

    # 1m statistics (sorted by symbol, date, slot_1m -> plain shift(-1) with boundary check)
    same_1m = (
        (pl.col("symbol") == pl.col("symbol").shift(-1))
        & (pl.col("date") == pl.col("date").shift(-1))
        & (pl.col("slot_1m").shift(-1) == pl.col("slot_1m") + 1)
    )
    stress_1m_expr = (
        pl.when(same_1m & (pl.col("volume") > 0.0) & (pl.col("volume").shift(-1) > 0.0))
        .then(pl.min_horizontal(pl.col("high") - 0.01, pl.col("high").shift(-1)))
        .otherwise(None)
        .alias("s1m")
    )
    agg1 = (
        x.with_columns(stress_1m_expr)
        .group_by(["symbol", "date"])
        .agg(
            pl.col("high").filter(pl.col("volume") > 0.0).max().alias("max_high_1m"),
            pl.col("s1m").max().alias("stress_cap_1m"),
            pl.len().cast(pl.UInt16).alias("n_bars_1m"),
            (pl.col("volume") > 0.0).sum().cast(pl.UInt16).alias("n_pos_vol_1m"),
        )
    )

    # 5m statistics: observed buckets only, traded high over volume_1m > 0
    b5 = (
        x.group_by(["symbol", "date", "slot_5m"])
        .agg(
            pl.col("high").filter(pl.col("volume") > 0.0).max().alias("high_5m"),
            pl.col("volume").sum().alias("vol_5m"),
        )
        .sort(["symbol", "date", "slot_5m"])
    )
    same_5m = (
        (pl.col("symbol") == pl.col("symbol").shift(-1))
        & (pl.col("date") == pl.col("date").shift(-1))
        & (pl.col("slot_5m").shift(-1) == pl.col("slot_5m") + 1)
    )
    stress_5m_expr = (
        pl.when(same_5m & (pl.col("vol_5m") > 0.0) & (pl.col("vol_5m").shift(-1) > 0.0))
        .then(pl.min_horizontal(pl.col("high_5m") - 0.01, pl.col("high_5m").shift(-1)))
        .otherwise(None)
        .alias("s5m")
    )
    agg5 = (
        b5.with_columns(stress_5m_expr)
        .group_by(["symbol", "date"])
        .agg(
            pl.col("high_5m").filter(pl.col("vol_5m") > 0.0).max().alias("max_high_5m"),
            pl.col("s5m").max().alias("stress_cap_5m"),
            pl.len().cast(pl.UInt8).alias("n_bars_5m"),
            (pl.col("vol_5m") > 0.0).sum().cast(pl.UInt8).alias("n_pos_vol_5m"),
        )
    )

    out = agg1.join(agg5, on=["symbol", "date"], how="full", coalesce=True).sort(["symbol", "date"])
    return out


def _shanghai_ms(d: dt.date) -> int:
    return int(dt.datetime(d.year, d.month, d.day, 0, 0, 0, tzinfo=SHANGHAI_TZ).timestamp() * 1000)


def build_minute_fill_stats_cache(
    out_path: Path,
    years: Iterable[int] = MINUTE_YEARS_VAL,
    candidate_symbols: set[str] | None = None,
    force: bool = False,
) -> tuple[pl.DataFrame, dict[str, object]]:
    """Stream 2022..2024 minute parquet files in half-month chunks and cache daily fill stats."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta_files: list[dict[str, object]] = []
    for yr in MINUTE_YEARS_VERIFY:
        p = ROOT / f"{yr}.parquet"
        meta_files.append(assert_minute_parquet_date_bounds(p, yr))

    if out_path.exists() and not force:
        cached = pl.read_parquet(out_path)
        max_d = cached["date"].max()
        assert max_d is not None and max_d <= MAX_ALLOWED_DATE, f"Cached stats exceed {MAX_ALLOWED_DATE}: {max_d}"
        return cached, {"reused_cache": True, "minute_files": meta_files, "rows": int(len(cached))}

    parts: list[pl.DataFrame] = []
    t_start = time.perf_counter()
    peak_rss = tree_rss_gib()
    total_minute_rows = 0
    sym_list = sorted(candidate_symbols) if candidate_symbols is not None else None

    for yr in years:
        assert yr <= 2024, f"Forbidden year: {yr}"
        src = ROOT / f"{yr}.parquet"
        for month in range(1, 13):
            last_dom = calendar.monthrange(yr, month)[1]
            # Split into 2 half-month chunks to keep peak RSS well below 5.0 GiB
            windows = [
                (dt.date(yr, month, 1), dt.date(yr, month, 16)),
                (
                    dt.date(yr, month, 16),
                    dt.date(yr + 1, 1, 1) if month == 12 else dt.date(yr, month + 1, 1),
                ),
            ]
            for d0, d1 in windows:
                assert d0 <= MAX_ALLOWED_DATE
                lo = _shanghai_ms(d0)
                hi = _shanghai_ms(d1)
                q = (
                    pl.scan_parquet(src)
                    .select("ts", "symbol", "open", "high", "low", "volume")
                    .filter(pl.col("ts").is_between(lo, hi, closed="left"))
                )
                if sym_list is not None:
                    q = q.filter(pl.col("symbol").is_in(sym_list))
                chunk = q.collect(engine="streaming")
                total_minute_rows += int(len(chunk))
                agg = aggregate_chunk_bars(chunk)
                del chunk
                parts.append(agg)
                rss = tree_rss_gib()
                peak_rss = max(peak_rss, rss)
                assert rss <= 5.0, f"RSS {rss:.3f} GiB exceeded 5.0 GiB during {d0}..{d1}"
                gc.collect()
            disk_check()
            print(
                f"  [minute_stats] {yr}-{month:02d} done | elapsed={time.perf_counter()-t_start:.1f}s | RSS={tree_rss_gib():.2f} GiB (peak={peak_rss:.2f})",
                flush=True,
            )

    full = pl.concat(parts, how="vertical").sort(["symbol", "date"])
    max_d = full["date"].max()
    assert max_d is not None and max_d <= MAX_ALLOWED_DATE, f"Stats max date {max_d} > {MAX_ALLOWED_DATE}"
    assert full.unique(["symbol", "date"]).height == full.height, "Duplicate (symbol, date) in fill stats"
    full.write_parquet(out_path, compression="zstd")
    elapsed = time.perf_counter() - t_start
    return full, {
        "reused_cache": False,
        "minute_files": meta_files,
        "total_minute_rows_scanned": total_minute_rows,
        "symbol_days": int(len(full)),
        "unique_symbols": int(full["symbol"].n_unique()),
        "date_min": str(full["date"].min()),
        "date_max": str(full["date"].max()),
        "seconds": round(elapsed, 2),
        "peak_rss_gib": round(peak_rss, 3),
    }


def verify_factors_and_minute_ohlc(panel: pl.DataFrame) -> dict[str, object]:
    """Verify panel.parquet adjustment factors against 复权因子/all.parquet and minute OHLC against 2021..2024."""
    max_d = panel["date"].max()
    assert max_d is not None and max_d <= MAX_ALLOWED_DATE

    # 1. Verify hfq_factor alignment across entire 2020-2024 panel
    fac = (
        pl.read_parquet(FACTOR_PATH)
        .rename({"d": "date"})
        .select("symbol", "date", "hfq_factor")
        .sort(["symbol", "date"])
    )
    j = (
        panel.select("symbol", "date", "factor")
        .sort(["symbol", "date"])
        .join_asof(fac, on="date", by="symbol", strategy="backward")
        .with_columns(pl.col("hfq_factor").fill_null(1.0).alias("hfq_filled"))
        .with_columns(
            (pl.col("factor").cast(pl.Float64) - pl.col("hfq_filled")).abs().alias("abs_diff"),
            (
                (pl.col("factor").cast(pl.Float64) - pl.col("hfq_filled")).abs()
                / pl.col("hfq_filled").clip(1e-9)
            ).alias("rel_diff"),
        )
    )
    fac_max_rel = float(j["rel_diff"].max())
    fac_mismatch_cnt = int(j.filter(pl.col("rel_diff") > 1e-5).height)
    assert fac_mismatch_cnt == 0, f"Factor mismatch vs all.parquet: {fac_mismatch_cnt} rows"

    # 2. Verify minute-to-daily OHLC agreement on a deterministic sample of symbols across 2021..2024
    sample_syms = ["000001.XSHE", "600000.XSHG", "300059.XSHE", "688001.XSHG", "002594.XSHE"]
    ohlc_checks: list[dict[str, object]] = []
    for yr in MINUTE_YEARS_VERIFY:
        p = ROOT / f"{yr}.parquet"
        m = (
            pl.scan_parquet(p)
            .select("ts", "symbol", "open", "high", "low", "close", "volume")
            .filter(pl.col("symbol").is_in(sample_syms))
            .collect(engine="streaming")
        )
        m = (
            m.filter((pl.col("open") > 0) & (pl.col("low") > 0) & (pl.col("volume") >= 0))
            .unique(["symbol", "ts"])
            .sort(["symbol", "ts"])
            .with_columns(
                pl.from_epoch("ts", time_unit="ms")
                .dt.replace_time_zone("UTC")
                .dt.convert_time_zone("Asia/Shanghai")
                .alias("dt")
            )
            .with_columns(
                pl.col("dt").dt.date().alias("date"),
                (
                    pl.col("dt").dt.hour().cast(pl.Int32) * 60
                    + pl.col("dt").dt.minute().cast(pl.Int32)
                ).alias("mod"),
            )
            .filter(pl.col("mod").is_between(570, 900))
        )
        assert m["date"].max() <= MAX_ALLOWED_DATE
        agg = m.group_by(["symbol", "date"]).agg(
            pl.col("open").first().alias("m_open"),
            pl.col("high").max().alias("m_high"),
            pl.col("low").min().alias("m_low"),
            pl.col("close").last().alias("m_close"),
        )
        p_sub = panel.filter(
            pl.col("symbol").is_in(sample_syms) & (pl.col("date").dt.year() == yr)
        ).select("symbol", "date", "open", "high", "low", "close")
        cmp = p_sub.join(agg, on=["symbol", "date"], how="inner")
        max_rel_err = float(
            max(
                ((cmp["open"] - cmp["m_open"]).abs() / cmp["m_open"].clip(1e-6)).max(),
                ((cmp["high"] - cmp["m_high"]).abs() / cmp["m_high"].clip(1e-6)).max(),
                ((cmp["low"] - cmp["m_low"]).abs() / cmp["m_low"].clip(1e-6)).max(),
                ((cmp["close"] - cmp["m_close"]).abs() / cmp["m_close"].clip(1e-6)).max(),
            )
        )
        assert len(cmp) == len(p_sub), f"Unmatched sample days in {yr}: {len(cmp)} vs {len(p_sub)}"
        assert max_rel_err < 1e-5, f"OHLC mismatch in {yr}: max_rel_err={max_rel_err}"
        ohlc_checks.append(
            {
                "year": yr,
                "sample_symbols": len(sample_syms),
                "matched_symbol_days": int(len(cmp)),
                "max_rel_ohlc_err": max_rel_err,
            }
        )

    return {
        "factor_rows_checked": int(len(j)),
        "factor_max_rel_diff": fac_max_rel,
        "factor_mismatch_rows_gt_1e5": fac_mismatch_cnt,
        "minute_ohlc_checks": ohlc_checks,
    }


def fill_stats_to_matrices(
    stats_df: pl.DataFrame,
    dates: list[dt.date] | np.ndarray,
    sid: dict[str, int],
) -> dict[str, np.ndarray]:
    """Pivot daily fill-stats DataFrame into `(T, S)` float64 arrays aligned to `prepare_market`."""
    did = {pd_d.date() if hasattr(pd_d, "date") else pd_d: idx for idx, pd_d in enumerate(dates)}
    n_dates = len(did)
    n_syms = len(sid)

    cols = ("max_high_1m", "stress_cap_1m", "max_high_5m", "stress_cap_5m")
    out = {c: np.full((n_dates, n_syms), np.nan, dtype=np.float64) for c in cols}

    # Filter to known (date, symbol) pairs
    d_list = stats_df["date"].to_list()
    s_list = stats_df["symbol"].to_list()
    di_list: list[int] = []
    si_list: list[int] = []
    keep_idx: list[int] = []
    for idx, (d_val, s_val) in enumerate(zip(d_list, s_list)):
        d_i = did.get(d_val)
        s_i = sid.get(s_val)
        if d_i is not None and s_i is not None:
            di_list.append(d_i)
            si_list.append(s_i)
            keep_idx.append(idx)

    if not keep_idx:
        return out

    di = np.asarray(di_list, dtype=np.int64)
    si = np.asarray(si_list, dtype=np.int64)
    kp = np.asarray(keep_idx, dtype=np.int64)
    for c in cols:
        vals = stats_df[c].to_numpy().astype(np.float64, copy=False)
        out[c][di, si] = vals[kp]
    return out
