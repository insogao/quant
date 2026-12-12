"""Raw stock daily bars (1d) with a legacy / v2 source switch (data-side v2 migration, architect 2026-12-12).

Layouts
- `v2`:     `datahub/stock/1d/<YYYY>.parquet` (schema v2: no `source` column)
- `legacy`: `data_quark/daily/<YYYY>.parquet` (hard link of `datahub/stock/1d/history/<YYYY>.parquet`; has `source`)

Switch: env `QUANT_DAILY_SOURCE=legacy|v2` (or the `source=` argument). **Default stays `legacy`** until the Colab jobs
running on mirror snapshots (J003/J004/J006) are closed; then the default flips to `v2` (one-line change below).
Readers that already open `datahub/stock/1d/<YYYY>.parquet` directly are v2 readers and are not affected by the switch.

Guard: research years only (<= 2024); every frame is asserted to end before 2025-01-01. `load_daily_year` always returns
the v2 column set plus `source` (null under v2), so downstream code sees one schema.
"""
from __future__ import annotations

import datetime as dt
import os
from pathlib import Path

import polars as pl

from research_reframe.common.paths import quant_root

DAILY_SOURCE_ENV = "QUANT_DAILY_SOURCE"
DEFAULT_DAILY_SOURCE = "legacy"  # flip to "v2" after J003/J004/J006 close (architect 2026-12-12)
DAILY_SOURCES = ("legacy", "v2")
V2_COLS = ["ts", "symbol", "open", "high", "low", "close", "volume", "amount"]
MAX_YEAR = 2024
_CUTOFF_MS = int(dt.datetime(2025, 1, 1, tzinfo=dt.timezone.utc).timestamp() * 1000)


def daily_source(source: str | None = None) -> str:
    s = source if source is not None else (os.environ.get(DAILY_SOURCE_ENV) or DEFAULT_DAILY_SOURCE)
    if s not in DAILY_SOURCES:
        raise ValueError(f"{DAILY_SOURCE_ENV} must be one of {DAILY_SOURCES}, got {s!r}")
    return s


def daily_year_path(year: int, source: str | None = None, root: Path | None = None) -> Path:
    if not 2005 <= int(year) <= MAX_YEAR:
        raise PermissionError(f"daily year {year} outside the research window (<= {MAX_YEAR}); holdout data is exam_runner-only")
    r = root or quant_root()
    if daily_source(source) == "v2":
        return r / "datahub" / "stock" / "1d" / f"{year}.parquet"
    p = r / "data_quark" / "daily" / f"{year}.parquet"
    return p if p.exists() else r / "datahub" / "stock" / "1d" / "history" / f"{year}.parquet"


def load_daily_year(year: int, source: str | None = None, root: Path | None = None, columns: list[str] | None = None) -> pl.DataFrame:
    """One calendar year of raw daily bars; columns = V2_COLS + `source` (null under v2) unless `columns` is given."""
    p = daily_year_path(year, source, root)
    names = pl.read_parquet_schema(p).keys()
    df = pl.read_parquet(p)
    if "source" not in names:
        df = df.with_columns(pl.lit(None, dtype=pl.Utf8).alias("source"))
    df = df.select(V2_COLS + ["source"])
    if df.height:
        mx = df["ts"].max()
        assert mx < _CUTOFF_MS, f"{p} carries ts >= 2025-01-01"
    return df.select(columns) if columns else df


def scan_daily_year(year: int, source: str | None = None, root: Path | None = None) -> pl.LazyFrame:
    """Lazy twin of `load_daily_year` (same columns: V2_COLS + `source`, null under v2) for streaming callers.
    The < 2025-01-01 guard is applied as a filter plus the year check in `daily_year_path`."""
    p = daily_year_path(year, source, root)
    lf = pl.scan_parquet(p)
    if "source" not in lf.collect_schema().names():
        lf = lf.with_columns(pl.lit(None, dtype=pl.Utf8).alias("source"))
    return lf.select(V2_COLS + ["source"]).filter(pl.col("ts") < _CUTOFF_MS)


def adj_factor_path(root: Path | None = None) -> Path:
    """LEGACY hfq factor event table (`symbol`, `d`, `hfq_factor`), the single file all legacy readers use. Kept for
    callers that take a path (rotation `sectors.adj_path`); new code should call `load_adj_factors()`, which follows the
    QUANT_DAILY_SOURCE switch."""
    return (root or quant_root()) / "datahub" / "stock" / "adj_factor" / "history" / "all.parquet"


_V2_SUFFIX = {".SZ": ".XSHE", ".SH": ".XSHG", ".BJ": ".XBSE"}


def load_adj_factors(source: str | None = None, root: Path | None = None, max_date: dt.date = dt.date(2024, 12, 31),
                     legacy_schema: bool = False) -> pl.DataFrame:
    """hfq adjustment-factor EVENT table (rows only where the factor changes; apply with a backward as-of join per
    symbol), sorted by (symbol, date), rows with date <= max_date (<= 2024-12-31 for research).

    - legacy: `datahub/stock/adj_factor/history/all.parquet` (same bytes as `复权因子/all.parquet` and
      `cb_quant_db/data/stock_adjustment_factors/all.parquet`), from 1900-01-01 base rows.
    - v2:     `datahub/stock/adj_factor/<YYYY>.parquet` for 2011..max_date.year (symbol/date/adj_factor; the 2011 file
      carries each symbol's base level). Symbols mapped .SZ/.SH/.BJ -> .XSHE/.XSHG/.XBSE; `.NQ` (pre-BSE NEEQ codes, never
      on a research daily bar) dropped.
    The two event tables differ in rows before 2011 but give identical as-of factors on every 2011..2024 daily bar
    (L8 check 2026-12-12: 11,771,972 bars, 0 nulls on both sides, 0 unequal values).
    Columns: (`symbol`, `date`, `factor`), or (`symbol`, `d`, `hfq_factor`) with `legacy_schema=True`.
    """
    if max_date > dt.date(MAX_YEAR, 12, 31):
        raise PermissionError(f"max_date {max_date} beyond the research window; holdout data is exam_runner-only")
    r = root or quant_root()
    if daily_source(source) == "v2":
        files = [r / "datahub" / "stock" / "adj_factor" / f"{y}.parquet" for y in range(2011, max_date.year + 1)]
        df = pl.concat([pl.read_parquet(f, columns=["symbol", "date", "adj_factor"]) for f in files if f.exists()])
        sfx = pl.col("symbol").str.slice(-3)
        df = (df.filter(sfx.is_in(list(_V2_SUFFIX)))
              .with_columns(pl.concat_str([pl.col("symbol").str.slice(0, 6), sfx.replace_strict(_V2_SUFFIX)]).alias("symbol"))
              .rename({"adj_factor": "factor"}))
    else:
        df = pl.read_parquet(adj_factor_path(r), columns=["symbol", "d", "hfq_factor"]).rename({"d": "date", "hfq_factor": "factor"})
    df = df.with_columns(pl.col("date").cast(pl.Date), pl.col("factor").cast(pl.Float64)).filter(pl.col("date") <= pl.lit(max_date)).sort(["symbol", "date"])
    assert df.height == 0 or df["date"].max() <= max_date
    return df.rename({"date": "d", "factor": "hfq_factor"}) if legacy_schema else df
