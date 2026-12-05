"""Unit tests for redeem_clause parsing and mechanical forced-call counter."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cb_research.prem.call_counter import (
    DEFAULT_CALL_THRESHOLD_PCT,
    DEFAULT_CALL_TRIGGER_DAYS,
    DEFAULT_CALL_WINDOW,
    compute_mechanical_call_counter,
    load_parsed_redeem_clauses,
    parse_redeem_clause,
)


@pytest.mark.parametrize(
    "text, expected",
    [
        (
            "1、到期赎回110%。2、有条件赎回条款：转股期内公司A股股票在任意连续三十个交易日中至少有十五个交易日的收盘价不低于当期转股价格的130%(含130%)",
            (30, 15, 130.0, "parsed_m_of_n"),
        ),
        (
            "有条件赎回条款：连续30个交易日中至少有20个交易日的收盘价格高于当期转股价格的130%(含130%)",
            (30, 20, 130.0, "parsed_m_of_n"),
        ),
        (
            "有条件赎回条款：连续三十个交易日\n中至少有十五个交易日的收盘价\n不低于当期转股价格的 120%(含 120%)",
            (30, 15, 120.0, "parsed_m_of_n"),
        ),
        (
            "提前赎回：若公司股票在任意连续20个交易日的收盘价高于当期转股价格的130%(含130%)",
            (20, 20, 130.0, "parsed_all_n"),
        ),
        (
            "有条件赎回条款：连续三十个交15易日中至少有十五个交易日的收盘价不低于当期转股价格的130%(含130%)",
            (30, 15, 130.0, "parsed_m_of_n"),
        ),
        (
            "有条件赎回条款：连续三十个交易日中至少十五个交易日的收盘价格不低于当期转股价格的(含130%)",
            (30, 15, 130.0, "parsed_m_of_n"),
        ),
        (
            None,
            (DEFAULT_CALL_WINDOW, DEFAULT_CALL_TRIGGER_DAYS, DEFAULT_CALL_THRESHOLD_PCT, "default"),
        ),
        (
            "无相关数字描述",
            (DEFAULT_CALL_WINDOW, DEFAULT_CALL_TRIGGER_DAYS, DEFAULT_CALL_THRESHOLD_PCT, "default"),
        ),
    ],
)
def test_parse_redeem_clause_variants(text, expected):
    parsed = parse_redeem_clause(text)
    assert (parsed.call_window, parsed.call_trigger_days, parsed.call_threshold_pct, parsed.clause_source) == expected


def test_mechanical_call_counter_window_gating_and_reset_step():
    dates = pd.bdate_range("2025-01-02", periods=10)
    # Conversion starts on dates[2]; custom clause 5-day window, 3-day trigger, 130% threshold
    # Days 0..1: before conversion_start (close=14.0 >= 13.0) -> must NOT count!
    # Days 2..4: close=13.5, 13.0, 12.9 -> hits=[1, 1, 0], count=[1, 2, 2]
    # Day 5: stock halted even though close=14.0 -> hit=0, count=2
    # Day 6: cp down-revised from 10.0 to 8.0 (trigger=10.4), close=11.0 >= 10.4 -> hit=1, count=3 (TRIGGERED!)
    # Day 7: day 2 rolls out of 5-day window (window=[3,4,5,6,7]), close=10.0 < 10.4 -> hit=0, count=2 (drops back!)
    # Day 8: day 3 rolls out (window=[4,5,6,7,8]), close=11.0 >= 10.4 -> hit=1, count=2
    # Day 9: close=11.0 >= 10.4 -> hit=1, count=3 (TRIGGERED!)
    panel = pd.DataFrame(
        {
            "bond_code": "110099",
            "trading_date": dates,
            "stock_close": [14.0, 14.0, 13.5, 13.0, 12.9, 14.0, 11.0, 10.0, 11.0, 11.0],
            "pit_conversion_price": [10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 8.0, 8.0, 8.0, 8.0],
            "stock_halted": [False, False, False, False, False, True, False, False, False, False],
        }
    )
    clauses = pd.DataFrame(
        {
            "bond_code": ["110099"],
            "conversion_start": [dates[2]],
            "conversion_end": [dates[-1] + pd.Timedelta(days=365)],
            "call_window": [5],
            "call_trigger_days": [3],
            "call_threshold_pct": [130.0],
            "call_clause_source": ["parsed_m_of_n"],
        }
    )

    out = compute_mechanical_call_counter(panel, clauses)
    assert list(out["call_hit_today"]) == [False, False, True, True, False, False, True, False, True, True]
    assert list(out["call_count_window"]) == [0, 0, 1, 2, 2, 2, 3, 2, 2, 3]
    assert list(out["call_triggered_mech"]) == [False, False, False, False, False, False, True, False, False, True]

    # Strict causality check: truncating at k gives identical call_count_window[:k]
    for k in range(1, len(dates) + 1):
        sub = compute_mechanical_call_counter(panel.iloc[:k].copy(), clauses)
        assert list(sub["call_count_window"]) == list(out["call_count_window"].iloc[:k])


def test_live_bond_terms_parsing_coverage():
    clauses = load_parsed_redeem_clauses()
    assert len(clauses) >= 1000
    parsed_rate = (clauses["call_clause_source"] != "default").mean()
    # 1,053 non-null out of 1,068 bonds -> expect >= 98% parsed directly from text
    assert parsed_rate >= 0.98
