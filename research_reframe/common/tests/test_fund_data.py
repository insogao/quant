"""Tests for research_reframe.common.fund_data: no-lookahead as-of join, sealed guards, Kangmei FY2017."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from research_reframe.common import fund_data as F


@pytest.fixture()
def fake(tmp_path, monkeypatch):
    monkeypatch.setattr(F, "FUND_DIR", tmp_path)
    r = tmp_path / "research"
    l = tmp_path / "local_only_year=2025-2026"
    r.mkdir()
    l.mkdir()
    pd.DataFrame({"symbol": ["000001", "000001"], "period": pd.to_datetime(["2023-12-31", "2024-09-30"]),
                  "ann_date": pd.to_datetime(["2024-03-15", "2024-10-25"]), "np": [1.0, 2.0]}).to_parquet(r / "fin_first.parquet")
    pd.DataFrame({"symbol": ["000001"], "period": pd.to_datetime(["2024-12-31"]),
                  "ann_date": pd.to_datetime(["2025-03-14"]), "np": [3.0]}).to_parquet(l / "fin_first.parquet")
    return tmp_path


def test_default_refuses_test_period(fake):
    df = F.load_fund("fin_first")
    assert pd.Timestamp(df["ann_date"].max()) <= pd.Timestamp("2024-12-31")
    with pytest.raises(F.SealedDataError):
        F.load_fund("fin_first", end="2025-01-02")
    assert len(F.load_fund("fin_first", allow_test=True)) == 3
    with pytest.raises(F.SealedDataError):
        F.load_fund("fin_first", end="2026-10-01", allow_test=True)


def test_sealed_row_in_partition_is_caught(fake):
    p = fake / "local_only_year=2025-2026" / "fin_first.parquet"
    bad = pd.DataFrame({"symbol": ["000001"], "period": pd.to_datetime(["2026-06-30"]),
                        "ann_date": pd.to_datetime(["2026-10-15"]), "np": [9.0]})
    pd.concat([pd.read_parquet(p), bad]).to_parquet(p)
    # pushdown hides it for normal requests; a direct read with a sealed end is refused outright
    assert pd.Timestamp(F.load_fund("fin_first", allow_test=True)["ann_date"].max()) <= pd.Timestamp("2026-09-30")
    monkey_end = F.TEST_END
    try:
        F.TEST_END = pd.Timestamp("2026-12-31").date()  # simulate a mis-set cap
        with pytest.raises(F.SealedDataError):
            F.load_fund("fin_first", allow_test=True)
    finally:
        F.TEST_END = monkey_end


def test_asof_join_no_lookahead(fake):
    fund = F.load_fund("fin_first")
    panel = pd.DataFrame({"symbol": ["000001"] * 4,
                          "date": pd.to_datetime(["2024-03-15", "2024-03-18", "2024-10-25", "2024-10-28"])})
    out = F.asof_join(panel, fund, "np")
    assert pd.isna(out.loc[0, "np"])            # announcement day itself: not yet visible
    assert out.loc[1, "np"] == 1.0              # next trading day: visible
    assert out.loc[2, "np"] == 1.0              # Q3 announced that day: still the old value
    assert out.loc[3, "np"] == 2.0
    assert (out["ann_date"].isna() | (out["ann_date"] < out["date"])).all()


REAL = F.FUND_DIR / "research" / "fin_first.parquet"


@pytest.mark.skipif(not REAL.exists(), reason="fundamentals not built yet")
def test_kangmei_fy2017_first_published():
    ff = F.load_fund("fin_first", symbols=["600518"])
    if ff.empty:
        pytest.skip("600518 not yet pulled from BaoStock (first in the resume queue)")
    v = F.value_asof(ff, "600518", "2017-12-31", "2018-05-01", "netProfit")
    assert v == pytest.approx(4094646237.18, rel=1e-9)     # first published 2018-04-26 (later restated to ~2.15bn)
    assert F.value_asof(ff, "600518", "2017-12-31", "2018-04-26", "netProfit") is None  # same day: not visible


def test_shares_asof_uses_available_date(fake):
    cap = pd.DataFrame({"symbol": ["000001", "000001"],
                        "change_date": pd.to_datetime(["2024-03-01", "2024-06-01"]),
                        "ann_date": pd.to_datetime(["2024-02-20", "2024-06-10"]),
                        "total_shares": [100.0, 150.0], "float_shares": [80.0, 120.0], "free_float_shares": [50.0, 70.0]})
    cap["available_date"] = cap[["change_date", "ann_date"]].max(axis=1)
    panel = pd.DataFrame({"symbol": ["000001"] * 4, "date": pd.to_datetime(["2024-02-29", "2024-03-01", "2024-06-05", "2024-06-10"])})
    out = F.shares_asof(panel, cap)
    assert pd.isna(out.loc[0, "total_shares"])       # change not yet effective
    assert out.loc[1, "total_shares"] == 100.0        # effective date (announced earlier)
    assert out.loc[2, "total_shares"] == 100.0        # change effective 06-01 but announced 06-10: not yet known
    assert out.loc[3, "total_shares"] == 150.0


def test_restructure_mask_3y_window_default(fake):
    p = fake / "research" / "fin_latest.parquet"
    pd.DataFrame({
        "symbol": ["600485"] * 4,
        "period": pd.to_datetime(["2008-12-31", "2013-09-30", "2014-06-30", "2015-09-30"]),
        "ann_date": pd.to_datetime(["2009-04-20", "2013-10-30", "2014-08-20", "2015-10-30"]),
        "PARENT_NETPROFIT": [1.0e8, 1.7e9, 1.8e9, 2.0e9],
        # completion 2014-09-30: 2008 is 5.75y before (outside 3y), 2013Q3 1.0y, 2014Q2 0.25y (covered by fin_first), 2015 after
        "restructure_contaminated": [True, True, False, False],
        "restructure_years_to_completion": [5.75, 1.0, 0.25, np.nan],
        "has_fin_first": [False, False, True, False],
    }).to_parquet(p)
    df = F.load_fund("fin_latest")                      # default: 3-year window
    assert df.loc[0, "PARENT_NETPROFIT"] == 1.0e8        # outside the window -> kept
    assert pd.isna(df.loc[1, "PARENT_NETPROFIT"])        # within 3y before completion -> masked
    assert df.loc[2, "PARENT_NETPROFIT"] == 1.8e9        # covered by fin_first -> kept
    assert df.loc[3, "PARENT_NETPROFIT"] == 2.0e9        # post-completion -> never masked
    full = F.load_fund("fin_latest", restructure_window_years=None)   # old full mask (diagnostics)
    assert pd.isna(full.loc[0, "PARENT_NETPROFIT"]) and pd.isna(full.loc[1, "PARENT_NETPROFIT"])
    raw = F.load_fund("fin_latest", mask_contaminated=False)
    assert raw["PARENT_NETPROFIT"].notna().all()
    one = F.load_fund("fin_latest", restructure_window_years=0.5)
    assert one.loc[1, "PARENT_NETPROFIT"] == 1.7e9       # 1.0y > 0.5y window -> kept


FL_REAL = F.FUND_DIR / "research" / "fin_latest.parquet"


@pytest.mark.skipif(not FL_REAL.exists(), reason="fundamentals not built yet")
def test_cninfo_date_overrides_early_eastmoney_date():
    import pyarrow.parquet as pq
    if "em_notice_date" not in pq.read_schema(FL_REAL).names:
        pytest.skip("built before the 2026-12-09 date rule")
    fl = F.load_fund("fin_latest", columns=["symbol", "period", "ann_date", "em_notice_date", "cn_ann_date", "ann_date_source"],
                     mask_contaminated=False)
    if "em_notice_date" not in fl.columns or fl["em_notice_date"].isna().all():
        pytest.skip("built before the 2026-12-09 date rule")
    early = fl[fl["em_notice_date"] < fl["cn_ann_date"]]
    assert len(early) > 0                                   # the ~500 early-date cases exist
    assert (early["ann_date"] == early["cn_ann_date"]).all()  # never the earlier EM date
    k = fl[(fl["symbol"] == "600518") & (fl["period"] == pd.Timestamp("2019-12-31"))]
    assert len(k) == 1
    assert k["em_notice_date"].iloc[0] == pd.Timestamp("2020-04-30")
    assert k["ann_date"].iloc[0] == pd.Timestamp("2020-06-18")   # actual annual report date
    no_cn = fl[fl["cn_ann_date"].isna()]
    assert (no_cn["ann_date"] > no_cn["em_notice_date"]).all()  # EM-only dates shifted +1 trading day
