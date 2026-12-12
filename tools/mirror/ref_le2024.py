"""Truncated reference copies for Colab VMs (J007 / J008, 2026-12-12): research-window views of the tables the B-family
and COMBO jobs read, so the minute mirror tier never carries post-2024 reference rows.

Written to `research_reframe/data/ref_le2024/` (local, a few MB) through the guarded loaders; every file is re-checked:
  share_capital.parquet     load_share_capital(max_date=2025-01-01)          available_date < 2025-01-01
  st_history.parquet        load_st_history(max_date=2025-01-01)             intervals clipped to <= 2024-12-31
  securities_master.parquet load_securities_master(max_date=2025-01-01)     PIT-truncated future facts (delistings)
  trade_calendar.parquet    load_trade_calendar(max_date=2025-01-01)         date < 2025-01-01
  adj_factor_all.parquet    legacy hfq event table (symbol, d, hfq_factor)   d <= 2024-12-31
On the VM, ops copies them into the paths the unchanged code reads (see `vm_placement()`); the loaders' own bounds still
apply on top. Light: ops tool, no heavy-job lock needed.

    PYTHONPATH=/d/quant .venv/Scripts/python.exe tools/mirror/ref_le2024.py
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import polars as pl

from research_reframe.common import reference as ref
from research_reframe.common.daily_source import load_adj_factors
from research_reframe.common.paths import quant_root

REL_DIR = "research_reframe/data/ref_le2024"
BOUND = dt.date(2025, 1, 1)
LAST = dt.date(2024, 12, 31)


def vm_placement() -> dict[str, str]:
    """ref_le2024 file -> path (relative to the VM's QUANT_DATA_ROOT) that the unchanged research code reads."""
    return {
        "share_capital.parquet": "datahub/reference/share_capital.parquet",
        "st_history.parquet": "datahub/reference/st_history.parquet",
        "securities_master.parquet": "datahub/reference/securities_master.parquet",
        "trade_calendar.parquet": "datahub/reference/trade_calendar.parquet",
        "adj_factor_all.parquet": "datahub/stock/adj_factor/history/all.parquet",
    }


# per-table event / key date columns that must lie in the research window (calendar look-ahead columns such as
# trade_calendar.next_open are schedule facts known in advance and are what the guarded loader itself returns)
KEY_DATES = {"share_capital.parquet": ["available_date"], "st_history.parquet": ["start_date", "end_date"],
             "trade_calendar.parquet": ["date"], "adj_factor_all.parquet": ["d"]}


def _max_date(df: pl.DataFrame, cols: list[str] | None = None) -> dt.date | None:
    cols = cols or [c for c, t in df.schema.items() if t == pl.Date]
    ds = [df[c].cast(pl.Date).max() for c in cols if c in df.columns and df[c].null_count() < df.height]
    return max(ds) if ds else None


def build(root: Path | None = None) -> dict[str, dict]:
    out = (root or quant_root()) / REL_DIR
    out.mkdir(parents=True, exist_ok=True)
    frames = {
        "share_capital.parquet": ref.load_share_capital(max_date=BOUND),
        "st_history.parquet": ref.load_st_history(max_date=BOUND),
        "securities_master.parquet": ref.load_securities_master(max_date=BOUND),
        "trade_calendar.parquet": ref.load_trade_calendar(max_date=BOUND),
        "adj_factor_all.parquet": load_adj_factors("legacy", max_date=LAST, legacy_schema=True),
    }
    # securities_master: the loader's PIT view still carries post-2024 static dates (names listed 2025+, and BSE cutoffs
    # in 2025-26 that N005 needs to keep their <= 2024 NEEQ rows excluded). Clip every date > 2024-12-31 to the sentinel
    # 2025-01-01: every comparison against a research-window date (d < cutoff, d >= list_date) gives the same answer,
    # and no exact future date reaches the mirror.
    sm = frames["securities_master.parquet"]
    frames["securities_master.parquet"] = sm.with_columns(
        [pl.when(pl.col(c) > pl.lit(LAST)).then(pl.lit(BOUND)).otherwise(pl.col(c)).alias(c) for c, t in sm.schema.items() if t == pl.Date])
    info = {}
    for name, f in frames.items():
        md = _max_date(f, KEY_DATES.get(name))
        lim = BOUND if name == "securities_master.parquet" else LAST
        assert md is None or md <= lim, f"{name}: max date {md} > {lim}"
        f.write_parquet(out / name)
        info[name] = {"rows": f.height, "max_date": str(md), "vm_path": vm_placement()[name]}
    (out / "REF_LE2024.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    return info


if __name__ == "__main__":
    for k, v in build().items():
        print(k, v)
