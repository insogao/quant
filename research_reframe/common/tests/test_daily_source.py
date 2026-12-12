"""common.daily_source: legacy/v2 switch, holdout guard, one schema (2011 sample year, local data)."""
from __future__ import annotations

import datetime as dt

import polars as pl
import pytest

from research_reframe.common import daily_source as ds


def test_default_is_legacy_until_jobs_close(monkeypatch):
    monkeypatch.delenv(ds.DAILY_SOURCE_ENV, raising=False)
    assert ds.DEFAULT_DAILY_SOURCE == "legacy" and ds.daily_source() == "legacy"


def test_env_switch_and_validation(monkeypatch):
    monkeypatch.setenv(ds.DAILY_SOURCE_ENV, "v2")
    assert ds.daily_source() == "v2"
    assert ds.daily_year_path(2015).as_posix().endswith("datahub/stock/1d/2015.parquet")
    assert ds.daily_source("legacy") == "legacy"  # explicit argument wins
    monkeypatch.setenv(ds.DAILY_SOURCE_ENV, "bogus")
    with pytest.raises(ValueError):
        ds.daily_source()


@pytest.mark.parametrize("year", [2025, 2026])
def test_holdout_years_refused(year):
    for src in ds.DAILY_SOURCES:
        with pytest.raises(PermissionError):
            ds.daily_year_path(year, src)


def test_same_schema_and_values_2011():
    lg = ds.load_daily_year(2011, "legacy")
    v2 = ds.load_daily_year(2011, "v2")
    assert lg.columns == v2.columns == ds.V2_COLS + ["source"]
    assert v2["source"].null_count() == v2.height and lg["source"].null_count() < lg.height
    a = lg.drop("source").sort(["symbol", "ts"])
    b = v2.drop("source").sort(["symbol", "ts"])
    assert a.equals(b)


def test_scan_matches_load_both_sources():
    for src in ds.DAILY_SOURCES:
        a = ds.scan_daily_year(2012, src).collect()
        b = ds.load_daily_year(2012, src)
        assert a.columns == b.columns and a.equals(b)


def test_adj_factor_path_exists_and_is_source_independent(monkeypatch):
    p = ds.adj_factor_path()
    assert p.exists() and p.as_posix().endswith("datahub/stock/adj_factor/history/all.parquet")
    monkeypatch.setenv(ds.DAILY_SOURCE_ENV, "legacy")
    assert ds.adj_factor_path() == p


@pytest.mark.parametrize("year", [2012, 2020])
def test_adj_factors_v2_equal_legacy_asof_on_daily_bars(year):
    d = (ds.load_daily_year(year, "v2", columns=["ts", "symbol"])
         .with_columns(pl.from_epoch("ts", time_unit="ms").dt.date().alias("date")).drop("ts").sort(["symbol", "date"]))
    lg = ds.load_adj_factors("legacy", max_date=dt.date(year, 12, 31)).rename({"factor": "f_lg"})
    v2 = ds.load_adj_factors("v2", max_date=dt.date(year, 12, 31)).rename({"factor": "f_v2"})
    j = d.join_asof(lg, on="date", by="symbol").join_asof(v2, on="date", by="symbol")
    assert j["f_lg"].null_count() == 0 and j["f_v2"].null_count() == 0
    assert (j["f_lg"] == j["f_v2"]).all()


def test_adj_factors_schema_guard_and_suffix():
    v2 = ds.load_adj_factors("v2", max_date=dt.date(2013, 12, 31))
    assert v2.columns == ["symbol", "date", "factor"] and v2["date"].max() <= dt.date(2013, 12, 31)
    assert v2["symbol"].str.slice(-5).is_in([".XSHE", ".XSHG", ".XBSE"]).all()
    assert ds.load_adj_factors("legacy", max_date=dt.date(2013, 12, 31), legacy_schema=True).columns == ["symbol", "d", "hfq_factor"]
    with pytest.raises(PermissionError):
        ds.load_adj_factors("v2", max_date=dt.date(2025, 1, 1))
