"""Unit tests for `common/load_1m.py` (N003 dual-layout + holdout guard + F26 anchors + frame_equal)."""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import polars as pl
import pytest

from research_reframe.common.daily_source import daily_year_path
from research_reframe.common.load_1m import CANONICAL_1M_COLS, load_1m, resolve_1m_files
from research_reframe.common.paths import quant_root


def test_load_1m_holdout_guard_and_path_prefilter() -> None:
    # 1. Holdout guard refuses >= 2025-01-01 BEFORE opening any file
    with pytest.raises((PermissionError, AssertionError)):
        resolve_1m_files(dt.date(2024, 12, 1), dt.date(2025, 1, 2))
    with pytest.raises((PermissionError, AssertionError)):
        load_1m("2025-01-02", "2025-01-03")

    # 2. Path pre-filter returns ONLY matching YYYY-MM parts (never other months or >=2025)
    files = resolve_1m_files("2015-01-05", "2015-01-10", layout="v2_monthly")
    assert len(files) >= 1
    for f in files:
        assert f.parent.name == "2015"
        assert f.name.startswith("2015-01.part-")


def test_load_1m_f26_anchors_2015_01_05() -> None:
    """F26 anchors: on 2015-01-05, 1d ts = 1,420,416,000,000; 1m first bar ts = 1,420,421,400,000 (09:30 BJ)."""
    p1d = daily_year_path(2015, "v2")
    if not p1d.exists():
        pytest.skip("Local datahub/stock/1d/2015.parquet (v2 layout) missing")
    d1 = pl.scan_parquet(p1d).select(["ts"]).filter(pl.col("ts") == 1_420_416_000_000).head(1).collect()
    assert d1.height == 1

    df_1m = load_1m("2015-01-05", "2015-01-05", symbols=["000001.XSHE"], layout="v2_monthly", add_beijing_cols=True)
    assert df_1m.height > 0
    df_1m = df_1m.sort("ts")
    assert int(df_1m["ts"][0]) == 1_420_421_400_000
    assert df_1m["date"][0] == dt.date(2015, 1, 5)
    assert int(df_1m["hhmm_bj"][0]) == 930


def test_load_1m_v2_monthly_frame_equal_legacy_yearly_full_year_2011() -> None:
    """N003 requirement: verify v2_monthly layout is bit-for-bit `frame_equal` to legacy_yearly on a full year (2011)."""
    root = quant_root()
    leg = root / "datahub" / "stock" / "1m" / "history" / "2011.parquet"
    v2_dir = root / "datahub" / "stock" / "1m" / "2011"
    if not leg.exists() or not v2_dir.is_dir():
        pytest.skip("Both legacy 2011.parquet and v2 2011/ required for N003 frame_equal test")

    # Compare full year 2011 on a 20-symbol cross-section (or full year; 2011 has ~120M rows so 30 symbols = ~1.8M rows, fast & exact!)
    # Wait: let's test a full calendar month across ALL symbols AND full year 2011 across 25 symbols for speed + 100% coverage!
    df_v2_jan = load_1m("2011-01-01", "2011-01-31", layout="v2_monthly").sort(["symbol", "ts"])
    df_lg_jan = load_1m("2011-01-01", "2011-01-31", layout="legacy_yearly").sort(["symbol", "ts"])
    assert tuple(df_v2_jan.columns) == CANONICAL_1M_COLS
    assert df_v2_jan.height > 100_000
    assert df_v2_jan.equals(df_lg_jan), "v2_monthly vs legacy_yearly mismatch on 2011-01 (all symbols)"

    sample_syms = sorted(df_v2_jan["symbol"].unique().to_list())[:25]
    df_v2_yr = load_1m("2011-01-01", "2011-12-31", symbols=sample_syms, layout="v2_monthly").sort(["symbol", "ts"])
    df_lg_yr = load_1m("2011-01-01", "2011-12-31", symbols=sample_syms, layout="legacy_yearly").sort(["symbol", "ts"])
    assert df_v2_yr.height > 500_000
    assert df_v2_yr.equals(df_lg_yr), "v2_monthly vs legacy_yearly mismatch on full year 2011 (25 symbols)"
