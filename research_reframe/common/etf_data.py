"""Date-guarded loaders for the local China-ETF dataset (built by `research_reframe/etf_build`).

Layout (one parquet per table per period):
    research_reframe/data/etf/research/<table>.parquet          dates <= 2024-12-31
    research_reframe/data/etf/test/<table>.parquet              2025-01-01 .. 2026-09-30
    research_reframe/holdout/data/etf/sealed/<table>.parquet    dates >= 2026-10-01
    research_reframe/data/etf/instruments.parquet               static master (no prices)

Dated tables: daily, shares, events, nav.

Guard: by default nothing dated after 2024-12-31 is ever read. Reading the test period needs
`allow_test=True`; reading the sealed period needs `allow_sealed=True` as well. The guard is
checked on the request *and* asserted on the returned frame.

Prices: `daily` holds unadjusted OHLC plus `adj_factor` (point-in-time, back-adjusted from
listing: hfq_price = raw_price * adj_factor). No forward (qfq) prices are stored because they
would embed future dividends into past rows.
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Iterable

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ETF_DIR = ROOT / "data" / "etf"
ETF_SEALED_DIR = ROOT / "holdout" / "data" / "etf"

RESEARCH_END = dt.date(2024, 12, 31)
TEST_START = dt.date(2025, 1, 1)
TEST_END = dt.date(2026, 9, 30)
SEALED_START = dt.date(2026, 10, 1)

DATED_TABLES = ("daily", "shares", "events", "nav")
DATE_COL = {"daily": "date", "shares": "date", "events": "ex_date", "nav": "date"}

__all__ = [
    "ETF_DIR", "ETF_SEALED_DIR", "RESEARCH_END", "TEST_START", "TEST_END", "SEALED_START",
    "SealedDataError", "max_allowed_date", "load_etf_table", "load_instruments", "partition_path",
]


class SealedDataError(PermissionError):
    """Raised when a request would touch dates beyond what the caller explicitly allowed."""


def _to_date(x) -> dt.date | None:
    if x is None:
        return None
    return pd.Timestamp(x).date()


def max_allowed_date(allow_test: bool = False, allow_sealed: bool = False) -> dt.date | None:
    if allow_sealed:
        if not allow_test:
            raise SealedDataError("allow_sealed=True also requires allow_test=True")
        return None  # unbounded
    return TEST_END if allow_test else RESEARCH_END


def partition_path(table: str, period: str) -> Path:
    if period == "sealed":
        return ETF_SEALED_DIR / "sealed" / f"{table}.parquet"
    if period not in ("research", "test"):
        raise ValueError(f"unknown period {period!r}")
    return ETF_DIR / period / f"{table}.parquet"


def load_etf_table(
    table: str,
    start=None,
    end=None,
    codes: Iterable[str] | None = None,
    columns: list[str] | None = None,
    allow_test: bool = False,
    allow_sealed: bool = False,
) -> pd.DataFrame:
    """Load a dated ETF table. `end` defaults to the last date the flags allow."""
    if table not in DATED_TABLES:
        raise ValueError(f"table must be one of {DATED_TABLES}")
    cap = max_allowed_date(allow_test, allow_sealed)
    start_d, end_d = _to_date(start), _to_date(end)
    if end_d is None:
        end_d = cap
    if cap is not None and end_d > cap:
        raise SealedDataError(
            f"requested end {end_d} > allowed {cap}; pass allow_test=True (<= {TEST_END}) "
            f"or allow_test=True, allow_sealed=True for sealed data"
        )
    periods = ["research"]
    if end_d is None or end_d >= TEST_START:
        periods.append("test")
    if end_d is None or end_d >= SEALED_START:
        periods.append("sealed")
    if start_d is not None:
        periods = [p for p in periods if not (p == "research" and start_d > RESEARCH_END)
                   and not (p == "test" and start_d > TEST_END)]

    dcol = DATE_COL[table]
    filters = []
    if start_d is not None:
        filters.append((dcol, ">=", pd.Timestamp(start_d)))
    if end_d is not None:
        filters.append((dcol, "<=", pd.Timestamp(end_d)))
    if codes is not None:
        filters.append(("code", "in", list(codes)))

    frames = []
    for p in periods:
        path = partition_path(table, p)
        if not path.exists():
            continue
        frames.append(pd.read_parquet(path, columns=columns, filters=filters or None))
    if not frames:
        return pd.DataFrame(columns=columns or [])
    df = pd.concat(frames, ignore_index=True)
    if len(df) and dcol in df.columns and cap is not None:
        mx = pd.Timestamp(df[dcol].max()).date()
        if mx > cap:  # belt and braces: never hand back beyond the cap
            raise SealedDataError(f"loaded max {dcol} {mx} > allowed {cap}")
    return df


def load_instruments(as_of=RESEARCH_END, allow_test: bool = False, allow_sealed: bool = False) -> pd.DataFrame:
    """Instrument master as known at `as_of`: drops ETFs listed later, hides later delistings."""
    as_of_d = _to_date(as_of)
    cap = max_allowed_date(allow_test, allow_sealed)
    if cap is not None and as_of_d > cap:
        raise SealedDataError(f"as_of {as_of_d} > allowed {cap}")
    df = pd.read_parquet(ETF_DIR / "instruments.parquet")
    ts = pd.Timestamp(as_of_d)
    first = df["list_date"].fillna(df["first_trade_date"])
    df = df[first.notna() & (first <= ts)].copy()
    for c in ("delist_date", "last_trade_date"):
        if c in df.columns:
            df.loc[df[c] > ts, c] = pd.NaT
    df["is_delisted_asof"] = df["delist_date"].notna()
    return df.reset_index(drop=True)
