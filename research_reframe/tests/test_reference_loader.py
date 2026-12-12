import datetime as dt

import polars as pl
import pytest

from research_reframe.common import reference as ref


def test_trade_calendar_is_open_days_and_guarded():
    cal = ref.load_trade_calendar()
    assert cal.height > 3000
    assert cal["date"].max() < ref.HOLDOUT_CUTOFF
    assert cal["date"].is_sorted()
    assert not cal["date"].is_duplicated().any()
    assert cal["is_open"].all()
    # tightening is allowed, widening is not
    tight = ref.load_trade_calendar(max_date=dt.date(2020, 1, 1))
    assert tight["date"].max() < dt.date(2020, 1, 1)
    with pytest.raises(PermissionError):
        ref.load_trade_calendar(max_date=dt.date(2026, 12, 31))


def test_master_is_one_row_per_symbol():
    m = ref.load_securities_master()
    assert m["symbol"].n_unique() == m.height
    assert set(m["exchange"].unique().to_list()) <= {"XSHG", "XSHE", "XBSE"}


def test_name_history_respects_bound():
    n = ref.load_name_history()
    assert n["first_seen"].max() < ref.HOLDOUT_CUTOFF
    assert n["last_seen"].max() < ref.HOLDOUT_CUTOFF
    wide = ref.load_name_history(max_date=dt.date(2022, 1, 1))
    assert wide["last_seen"].max() < dt.date(2022, 1, 1)
    with pytest.raises(PermissionError):
        ref.load_name_history(max_date=ref.HOLDOUT_CUTOFF + dt.timedelta(days=1))


def test_price_limits_columns_years_and_guard():
    one = ref.load_price_limits(years=[2024], columns=["symbol", "date", "rule_id", "limit_rate"])
    assert one.columns == ["symbol", "date", "rule_id", "limit_rate"]
    assert one["date"].min().year == 2024
    assert one["date"].max().year == 2024
    assert one["date"].max() < ref.HOLDOUT_CUTOFF
    assert one["rule_id"].str.starts_with("R").any()
    two = ref.load_price_limits(years=[2023, 2024], symbols=["000001.XSHE"])
    assert two["symbol"].unique().to_list() == ["000001.XSHE"]
    assert set(two["date"].dt.year().unique().to_list()) == {2023, 2024}
    with pytest.raises(PermissionError):
        ref.load_price_limits(years=[2024], max_date=ref.HOLDOUT_CUTOFF + dt.timedelta(days=1))


def test_st_history_is_guarded_and_ordered():
    s = ref.load_st_history()
    assert s.height > 1000
    assert s["start_date"].max() < ref.HOLDOUT_CUTOFF
    assert s["end_date"].max() < ref.HOLDOUT_CUTOFF
    assert set(s["st_type"].unique().to_list()) <= {"ST", "*ST", "SST", "S*ST"}
    tight = ref.load_st_history(max_date=dt.date(2022, 1, 1))
    assert tight["start_date"].max() < dt.date(2022, 1, 1)
    assert tight["end_date"].max() < dt.date(2022, 1, 1)
    with pytest.raises(PermissionError):
        ref.load_st_history(max_date=ref.HOLDOUT_CUTOFF + dt.timedelta(days=1))


def test_share_capital_is_pit_and_guarded():
    c = ref.load_share_capital()
    assert c.height > 100000
    assert c["available_date"].max() < ref.HOLDOUT_CUTOFF
    assert (c["available_date"] >= c["change_date"]).all()
    assert not c.select(["symbol", "change_date", "ann_date"]).is_duplicated().any()
    tight = ref.load_share_capital(max_date=dt.date(2022, 1, 1))
    assert tight["available_date"].max() < dt.date(2022, 1, 1)
    with pytest.raises(PermissionError):
        ref.load_share_capital(max_date=ref.HOLDOUT_CUTOFF + dt.timedelta(days=1))


def test_bse_code_map_and_master_pre_bse_flags():
    cm = ref.load_bse_code_map()
    assert cm.height >= 310  # F14: pairs grow as authoritative exchange records improve
    assert cm["old_code"].is_unique and not cm["symbol"].is_duplicated().any()
    assert cm["bse_code"].str.starts_with("920").all()
    assert set(cm["pair_basis"].unique().to_list()) <= {
        "both_agree",
        "code_registry",
        "exchange_record",
        "both_conflict",
    }

    m = ref.load_securities_master()
    bse = m.filter(pl.col("board") == "bse")
    assert bse["pre_bse_cutoff_date"].null_count() == 0
    assert (bse["pre_bse_cutoff_date"] >= dt.date(2021, 11, 15)).all()
    assert set(bse["pre_bse_cutoff_quality"].unique().to_list()) <= {"exact", "bse_open_floor"}
    assert bse["bse_list_date"].null_count() == 0
    assert m.filter(pl.col("board") != "bse")["pre_bse_cutoff_date"].null_count() == m.filter(
        pl.col("board") != "bse"
    ).height


def test_assert_research_safe_fails_closed():
    ok = pl.DataFrame({"date": [dt.date(2026, 9, 30)], "x": [1]})
    assert ref.assert_research_safe(ok).height == 1
    bad = pl.DataFrame({"date": [dt.date(2026, 10, 9)], "x": [1]})
    with pytest.raises(PermissionError):
        ref.assert_research_safe(bad)
