"""Unified 1-minute bar loader `load_1m(start, end, symbols)` (closes N003 + F26).

Features:
- Supports BOTH layouts:
    1. `v2_monthly`: `datahub/stock/1m/<YYYY>/<YYYY-MM>.part-NN.parquet` (preferred default)
    2. `legacy_yearly`: `datahub/stock/1m/history/<YYYY>.parquet` (drops `source`, `ingested_at`)
- Filters strictly by year-month in the path BEFORE opening any parquet file.
- Enforces `WindowPolicy` holdout guard (`RESEARCH_POLICY` refuses any date >= 2025-01-01).
- Follows F26 timestamp convention: 1m `ts` is real UTC epoch ms; Beijing time = `ts + 8h`
  (Anchor: 2015-01-05 first 1m bar has `ts = 1_420_421_400_000` -> 09:30 Beijing time).
"""
from __future__ import annotations

import datetime as dt
import re
from pathlib import Path
from typing import Iterator, Literal, Sequence

import polars as pl

from research_reframe.common.config import RESEARCH_POLICY, WindowPolicy, assert_policy_date
from research_reframe.common.paths import quant_root

BJ_OFFSET_MS: int = 8 * 3600 * 1000
CANONICAL_1M_COLS: tuple[str, ...] = ("ts", "symbol", "open", "high", "low", "close", "volume", "amount")
_PART_RE = re.compile(r"^(\d{4})-(\d{2})\.part-\d+\.parquet$")


def _to_date(d: dt.date | dt.datetime | str) -> dt.date:
    if isinstance(d, dt.datetime):
        return d.date()
    if isinstance(d, dt.date):
        return d
    return dt.date.fromisoformat(str(d))


def _beijing_date_bounds_ms(start_d: dt.date, end_d: dt.date) -> tuple[int, int]:
    """Return `[ts_lo, ts_hi)` in real UTC epoch ms covering Beijing dates `[start_d, end_d]` inclusive."""
    t0_utc = dt.datetime(start_d.year, start_d.month, start_d.day, tzinfo=dt.timezone.utc)
    t1_utc = dt.datetime(end_d.year, end_d.month, end_d.day, tzinfo=dt.timezone.utc) + dt.timedelta(days=1)
    lo_ms = int(t0_utc.timestamp() * 1000) - BJ_OFFSET_MS
    hi_ms = int(t1_utc.timestamp() * 1000) - BJ_OFFSET_MS
    return lo_ms, hi_ms


def _ym_range(start_d: dt.date, end_d: dt.date) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    y, m = start_d.year, start_d.month
    while (y, m) <= (end_d.year, end_d.month):
        out.append((y, m))
        if m == 12:
            y, m = y + 1, 1
        else:
            m += 1
    return out


def resolve_1m_files(
    start: dt.date | str,
    end: dt.date | str,
    *,
    layout: Literal["auto", "v2_monthly", "legacy_yearly"] = "auto",
    window_policy: WindowPolicy = RESEARCH_POLICY,
    root: Path | None = None,
) -> list[Path]:
    """Resolve 1m parquet paths filtered by year-month BEFORE opening any file, under holdout guard."""
    start_d = _to_date(start)
    end_d = _to_date(end)
    if end_d < start_d:
        raise ValueError(f"load_1m: end ({end_d}) < start ({start_d})")
    assert_policy_date(start_d, window_policy)
    assert_policy_date(end_d, window_policy)

    base = (root or quant_root()) / "datahub" / "stock" / "1m"
    yms = _ym_range(start_d, end_d)
    ym_set = set(yms)
    years = sorted({y for y, _ in yms})

    selected: list[Path] = []
    for yr in years:
        v2_dir = base / f"{yr:04d}"
        v2_parts: list[Path] = []
        if layout in ("auto", "v2_monthly") and v2_dir.is_dir():
            for p in sorted(v2_dir.iterdir()):
                m_obj = _PART_RE.match(p.name)
                if m_obj is not None:
                    py, pm = int(m_obj.group(1)), int(m_obj.group(2))
                    if (py, pm) in ym_set:
                        v2_parts.append(p)
        if v2_parts:
            selected.extend(v2_parts)
        elif layout in ("auto", "legacy_yearly"):
            leg = base / "history" / f"{yr:04d}.parquet"
            if leg.exists():
                selected.append(leg)
            elif layout == "legacy_yearly":
                raise FileNotFoundError(f"Legacy yearly 1m file not found: {leg}")
        elif layout == "v2_monthly":
            raise FileNotFoundError(f"No v2 monthly 1m parts found under {v2_dir} for requested months")

    return selected


def iter_1m_months(
    start: dt.date | str,
    end: dt.date | str,
    *,
    layout: Literal["auto", "v2_monthly", "legacy_yearly"] = "auto",
    window_policy: WindowPolicy = RESEARCH_POLICY,
    root: Path | None = None,
) -> Iterator[tuple[int, int, list[Path]]]:
    """Yield `(year, month, part_paths)` month-by-month for low-RAM streaming."""
    start_d = _to_date(start)
    end_d = _to_date(end)
    assert_policy_date(start_d, window_policy)
    assert_policy_date(end_d, window_policy)
    for y, m in _ym_range(start_d, end_d):
        m_start = max(start_d, dt.date(y, m, 1))
        m_end = min(end_d, (dt.date(y + 1, 1, 1) if m == 12 else dt.date(y, m + 1, 1)) - dt.timedelta(days=1))
        files = resolve_1m_files(m_start, m_end, layout=layout, window_policy=window_policy, root=root)
        if files:
            yield y, m, files


def load_1m(
    start: dt.date | str,
    end: dt.date | str,
    symbols: Sequence[str] | None = None,
    *,
    columns: Sequence[str] | None = None,
    layout: Literal["auto", "v2_monthly", "legacy_yearly"] = "auto",
    window_policy: WindowPolicy = RESEARCH_POLICY,
    add_beijing_cols: bool = False,
    root: Path | None = None,
) -> pl.DataFrame:
    """Load 1-minute bars for Beijing dates `[start, end]` inclusive under `window_policy`.

    Canonical schema: `['ts', 'symbol', 'open', 'high', 'low', 'close', 'volume', 'amount']`.
    If `add_beijing_cols=True`, appends `date` (`pl.Date`, Beijing trading date) and
    `hhmm_bj` (`pl.Int16`, Beijing HH*100 + MM, e.g. `930` for 09:30).
    """
    start_d = _to_date(start)
    end_d = _to_date(end)
    files = resolve_1m_files(start_d, end_d, layout=layout, window_policy=window_policy, root=root)
    if not files:
        empty_schema = {c: (pl.Int64 if c == "ts" else (pl.Utf8 if c == "symbol" else pl.Float64)) for c in CANONICAL_1M_COLS}
        return pl.DataFrame(schema=empty_schema)

    lo_ms, hi_ms = _beijing_date_bounds_ms(start_d, end_d)
    want_cols = list(CANONICAL_1M_COLS) if columns is None else list(columns)
    scan_cols = list(dict.fromkeys(["ts", "symbol"] + want_cols))

    frames: list[pl.DataFrame] = []
    sym_list = list(symbols) if symbols is not None else None
    for f in files:
        lf = pl.scan_parquet(f).select(scan_cols).filter((pl.col("ts") >= lo_ms) & (pl.col("ts") < hi_ms))
        if sym_list is not None:
            lf = lf.filter(pl.col("symbol").is_in(sym_list))
        df_f = lf.collect(engine="streaming")
        if df_f.height > 0:
            frames.append(df_f)

    if not frames:
        empty_schema = {c: (pl.Int64 if c == "ts" else (pl.Utf8 if c == "symbol" else pl.Float64)) for c in want_cols}
        return pl.DataFrame(schema=empty_schema)

    out = pl.concat(frames, how="vertical") if len(frames) > 1 else frames[0]
    if add_beijing_cols:
        bj_dt = pl.from_epoch(pl.col("ts") + pl.lit(BJ_OFFSET_MS), time_unit="ms")
        out = out.with_columns(
            bj_dt.dt.date().alias("date"),
            (bj_dt.dt.hour().cast(pl.Int16) * 100 + bj_dt.dt.minute().cast(pl.Int16)).alias("hhmm_bj"),
        )
        final_cols = want_cols + [c for c in ("date", "hhmm_bj") if c not in want_cols]
        return out.select(final_cols)
    return out.select(want_cols)
