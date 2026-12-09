"""Hard date-cap (`<= 2024-12-31`) enforcement for all L7 IND1 stock and CB data loads.

Per `L7_IND1_SYNTHESIS_v0.2.md` §0:
- Every stock and CB query pushes down `date <= 2024-12-31`.
- Overrides `cb_research.config.END` (which defaults to `'2026-09-30'`) and `SEGMENTS['S3']`.
- Caps `all_last` in `cb_research/panel/build.py`-style endpoint calculations to `<= 2024-12-31`.
- Never touches `D:\\quant\\qmt`.
- Exposes `assert_le_2024` that raises `AssertionError` if ANY loaded frame has a date > `2024-12-31`.
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

import pandas as pd
import polars as pl

from research_reframe.common.config import MAX_ALLOWED_DATE, REFRAME_ROOT

IND1_MAX_DATE: dt.date = dt.date(2024, 12, 31)
IND1_MAX_DATE_STR: str = "2024-12-31"
QUANT_ROOT: Path = REFRAME_ROOT.parent
CB_DATA_ROOT: Path = QUANT_ROOT / "cb_quant_db" / "data"
DATA_QUARK_MINUTE_DIR: Path = QUANT_ROOT / "data_quark" / "minute"

assert IND1_MAX_DATE == MAX_ALLOWED_DATE == dt.date(2024, 12, 31)


def _assert_not_qmt_path(path: Path | str) -> None:
    p_str = str(Path(path).resolve()).lower()
    if "\\qmt\\" in p_str or p_str.endswith("\\qmt") or "\\qmt_data\\" in p_str:
        raise AssertionError(f"FORBIDDEN PATH (never touch QMT): {path}")


def enforce_cb_date_cap() -> dict[str, Any]:
    """Override `cb_research.config.END` and `SEGMENTS['S3']` in-process to `2024-12-31`."""
    import cb_research.config as cb_cfg

    cb_cfg.END = IND1_MAX_DATE_STR
    if isinstance(cb_cfg.SEGMENTS, dict) and "S3" in cb_cfg.SEGMENTS:
        s3_start = cb_cfg.SEGMENTS["S3"][0]
        cb_cfg.SEGMENTS["S3"] = (s3_start, IND1_MAX_DATE_STR)
    assert cb_cfg.END == IND1_MAX_DATE_STR
    assert cb_cfg.SEGMENTS["S3"][1] == IND1_MAX_DATE_STR
    return {"START": cb_cfg.START, "END": cb_cfg.END, "SEGMENTS": dict(cb_cfg.SEGMENTS)}


def cap_all_last(all_last: dt.date | str | pd.Timestamp | None, max_date: dt.date = IND1_MAX_DATE) -> dt.date:
    """Cap `all_last` (as used in `cb_research/panel/build.py`) to `<= max_date`."""
    assert max_date <= IND1_MAX_DATE
    if all_last is None:
        return max_date
    if isinstance(all_last, pd.Timestamp):
        d = all_last.date()
    elif isinstance(all_last, dt.datetime):
        d = all_last.date()
    elif isinstance(all_last, dt.date):
        d = all_last
    else:
        d = dt.date.fromisoformat(str(all_last)[:10])
    return min(d, max_date)


def _extract_max_date(series: pl.Series | pd.Series) -> dt.date | None:
    if isinstance(series, pl.Series):
        s = series.drop_nulls()
        if len(s) == 0:
            return None
        if s.dtype == pl.Date:
            val = s.max()
            return val if isinstance(val, dt.date) else None
        if isinstance(s.dtype, pl.Datetime):
            val = s.dt.date().max()
            return val if isinstance(val, dt.date) else None
        # String dates
        parsed = s.cast(pl.Utf8).str.slice(0, 10).str.to_date("%Y-%m-%d", strict=False).drop_nulls()
        if len(parsed) == 0:
            return None
        val = parsed.max()
        return val if isinstance(val, dt.date) else None
    else:
        s = pd.to_datetime(series.dropna(), errors="coerce").dropna()
        if len(s) == 0:
            return None
        return s.max().date()


def assert_le_2024(
    df: pl.DataFrame | pd.DataFrame,
    name: str,
    date_col: str = "date",
    *,
    max_date: dt.date = IND1_MAX_DATE,
) -> dt.date | None:
    """Raise `AssertionError` if ANY row in `df[date_col]` exceeds `max_date` (<= 2024-12-31)."""
    if max_date > IND1_MAX_DATE:
        raise AssertionError(f"[{name}] Requested max_date={max_date} > IND1_MAX_DATE={IND1_MAX_DATE}")
    if len(df) == 0:
        return None
    if date_col not in df.columns:
        raise KeyError(f"[{name}] Missing date column {date_col!r} in columns={list(df.columns)}")
    mx = _extract_max_date(df[date_col])
    if mx is not None and mx > max_date:
        raise AssertionError(
            f"IND1 HARD DATE CAP VIOLATION in {name!r} ({date_col}): max_date={mx} > allowed={max_date}"
        )
    return mx


def load_cb_parquet_le_2024(
    rel_path: str | Path,
    date_col: str = "trading_date",
    *,
    columns: list[str] | None = None,
    max_date: dt.date = IND1_MAX_DATE,
) -> pl.DataFrame:
    """Load any CB parquet file or partitioned directory under `cb_quant_db/data` with pushdown `<= 2024-12-31`."""
    assert max_date <= IND1_MAX_DATE
    enforce_cb_date_cap()
    p = Path(rel_path)
    if not p.is_absolute():
        p = CB_DATA_ROOT / p
    _assert_not_qmt_path(p)
    files = sorted(p.rglob("*.parquet")) if p.is_dir() else [p]
    assert files, f"No parquet files found at {p}"

    parts: list[pl.DataFrame] = []
    for f in files:
        schema = pl.scan_parquet(f).collect_schema()
        if len(schema) == 0:
            continue
        q = pl.scan_parquet(f)
        if date_col in schema:
            dtype = schema[date_col]
            if dtype == pl.Date:
                q = q.filter(pl.col(date_col).is_null() | (pl.col(date_col) <= pl.lit(max_date)))
            elif isinstance(dtype, pl.Datetime):
                q = q.filter(pl.col(date_col).is_null() | (pl.col(date_col).dt.date() <= pl.lit(max_date)))
            else:
                q = q.filter(
                    pl.col(date_col).is_null()
                    | (pl.col(date_col).cast(pl.Utf8).str.slice(0, 10) <= pl.lit(max_date.isoformat()))
                )
        if columns is not None:
            keep = [c for c in columns if c in schema]
            if keep:
                q = q.select(keep)
        df = q.collect(engine="streaming")
        if len(df) > 0:
            if date_col in df.columns:
                assert_le_2024(df, f"{f.name}", date_col=date_col, max_date=max_date)
            parts.append(df)
    if not parts:
        return pl.DataFrame()
    out = pl.concat(parts, how="diagonal_relaxed")
    if date_col in out.columns:
        assert_le_2024(out, f"cb:{rel_path}", date_col=date_col, max_date=max_date)
    return out


def list_minute_parquets_le_2024(
    start_year: int = 2016,
    end_year: int = 2024,
) -> list[tuple[int, Path]]:
    """Return `(year, path)` for stock 1-minute parquets strictly within `[start_year, min(end_year, 2024)]`."""
    if end_year > 2024:
        raise AssertionError(f"Forbidden minute year > 2024: {end_year}")
    out: list[tuple[int, Path]] = []
    for yr in range(start_year, end_year + 1):
        p = (QUANT_ROOT / f"{yr}.parquet") if yr >= 2020 else (DATA_QUARK_MINUTE_DIR / f"{yr}.parquet")
        _assert_not_qmt_path(p)
        if not p.exists():
            raise FileNotFoundError(f"Missing minute parquet for {yr}: {p}")
        out.append((yr, p))
    return out
