"""Guard tests for `research_reframe.common.etf_data` (synthetic data in tmp_path; no real data read)."""
from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest

from research_reframe.common import etf_data as E


@pytest.fixture()
def fake_store(tmp_path, monkeypatch):
    etf = tmp_path / "data" / "etf"
    sealed = tmp_path / "holdout" / "data" / "etf"
    monkeypatch.setattr(E, "ETF_DIR", etf)
    monkeypatch.setattr(E, "ETF_SEALED_DIR", sealed)
    rows = {
        "research": ["2024-12-30", "2024-12-31"],
        "test": ["2025-01-02", "2026-09-30"],
        "sealed": ["2026-10-08", "2026-12-04"],
    }
    for period, dates in rows.items():
        p = E.partition_path("daily", period)
        p.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"date": pd.to_datetime(dates), "code": ["510300", "510300"], "close": [1.0, 2.0]}).to_parquet(p)
    pd.DataFrame({
        "code": ["510300", "588000"],
        "list_date": pd.to_datetime(["2012-05-28", "2025-03-01"]),
        "first_trade_date": pd.to_datetime(["2012-05-28", "2025-03-01"]),
        "last_trade_date": pd.to_datetime(["2026-12-04", "2026-11-01"]),
        "delist_date": pd.to_datetime(["2026-11-30", None]),
    }).to_parquet(etf / "instruments.parquet")
    return tmp_path


def test_default_refuses_after_2024(fake_store):
    df = E.load_etf_table("daily")
    assert pd.Timestamp(df["date"].max()).date() == dt.date(2024, 12, 31)
    with pytest.raises(E.SealedDataError):
        E.load_etf_table("daily", end="2025-01-01")
    with pytest.raises(E.SealedDataError):
        E.load_etf_table("daily", end="2026-10-08", allow_test=True)


def test_test_flag_reads_test_not_sealed(fake_store):
    df = E.load_etf_table("daily", allow_test=True)
    assert pd.Timestamp(df["date"].max()).date() == dt.date(2026, 9, 30)
    assert len(df) == 4


def test_sealed_needs_both_flags(fake_store):
    with pytest.raises(E.SealedDataError):
        E.load_etf_table("daily", allow_sealed=True)
    df = E.load_etf_table("daily", allow_test=True, allow_sealed=True)
    assert pd.Timestamp(df["date"].max()).date() == dt.date(2026, 12, 4)


def test_start_filter_and_post_assert(fake_store):
    df = E.load_etf_table("daily", start="2024-12-31")
    assert len(df) == 1
    # a mis-partitioned research file must still be caught by the post-load assertion
    bad = pd.DataFrame({"date": pd.to_datetime(["2025-06-01"]), "code": ["510300"], "close": [1.0]})
    p = E.partition_path("daily", "research")
    pd.concat([pd.read_parquet(p), bad]).to_parquet(p)
    # the loader still never returns it (date predicate pushdown + post-load assertion)
    assert pd.Timestamp(E.load_etf_table("daily")["date"].max()).date() <= E.RESEARCH_END


def test_instruments_point_in_time(fake_store):
    m = E.load_instruments()
    assert list(m["code"]) == ["510300"]          # 588000 listed in 2025 is hidden
    assert m["delist_date"].isna().all()           # 2026 delisting is hidden
    assert m["last_trade_date"].isna().all()
    with pytest.raises(E.SealedDataError):
        E.load_instruments(as_of="2025-06-30")
    m2 = E.load_instruments(as_of="2026-09-30", allow_test=True)
    assert set(m2["code"]) == {"510300", "588000"}
