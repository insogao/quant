"""Shared constants/helpers for the I075 point-in-time fundamentals pull.

Raw caches live under the holdout tree (never mirrored):  research_reframe/holdout/data/fund/_raw/
Built tables: research_reframe/data/fund/research/*.parquet            (announced <= 2024-12-31)
              research_reframe/data/fund/local_only_year=2025-2026/*.parquet  (2025-01-01..2026-09-30; local only)
Nothing announced >= 2026-10-01 is requested or written (filtered at query time AND asserted before write).
"""
from __future__ import annotations

import datetime as dt
import json
import os
import random
import threading
import time
from pathlib import Path

for _k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy"):
    os.environ.pop(_k, None)

import pandas as pd

ROOT = Path(r"D:\quant\research_reframe")
RAW = ROOT / "holdout" / "data" / "fund" / "_raw"
LOGS = RAW / "logs"
OUT = ROOT / "data" / "fund"
OUT_RESEARCH = OUT / "research"
OUT_LOCAL = OUT / "local_only_year=2025-2026"

ANN_START = dt.date(2010, 1, 1)
ANN_END = dt.date(2026, 9, 30)          # last permitted announcement date
SEALED_START = dt.date(2026, 10, 1)
RESEARCH_END = dt.date(2024, 12, 31)
PERIOD_START = dt.date(2009, 12, 31)    # 2009Q4 for 2010 YoY bases
LAST_PERIOD = dt.date(2026, 6, 30)      # 2026Q3 reports are announced in Oct 2026 (sealed) -> never queried

_log_lock = threading.Lock()


def log(name: str, msg: str) -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    line = f"{dt.datetime.now():%Y-%m-%d %H:%M:%S} {msg}"
    with _log_lock:
        with open(LOGS / f"{name}.log", "a", encoding="utf-8") as f:
            f.write(line + "\n")
    print(line, flush=True)


def write_progress(name: str, **kw) -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    kw["updated"] = dt.datetime.now().isoformat(timespec="seconds")
    p = LOGS / f"{name}.progress.json"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(kw, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    tmp.replace(p)


class Throttle:
    def __init__(self, min_gap: float):
        self.min_gap = min_gap
        self.last = 0.0

    def wait(self) -> None:
        d = time.monotonic() - self.last
        need = self.min_gap * random.uniform(1.0, 1.4)
        if d < need:
            time.sleep(need - d)
        self.last = time.monotonic()


def assert_not_sealed(df: pd.DataFrame, date_cols: list[str], what: str) -> None:
    """Hard guard before any write: no row may carry an announcement date >= 2026-10-01."""
    for c in date_cols:
        if c in df.columns and len(df):
            mx = pd.to_datetime(df[c], errors="coerce").max()
            if pd.notna(mx) and mx.date() >= SEALED_START:
                raise AssertionError(f"{what}: {c} max {mx.date()} >= sealed start {SEALED_START}")


def save_parquet(df: pd.DataFrame, path: Path, date_cols: list[str] | None = None, what: str = "") -> None:
    if date_cols:
        assert_not_sealed(df, date_cols, what or str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    df = df.copy()
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].astype("string")
    tmp = path.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)


def quarter_ends(start: dt.date, end: dt.date) -> list[dt.date]:
    out = []
    for y in range(start.year, end.year + 1):
        for m, d in ((3, 31), (6, 30), (9, 30), (12, 31)):
            q = dt.date(y, m, d)
            if start <= q <= end:
                out.append(q)
    return out
