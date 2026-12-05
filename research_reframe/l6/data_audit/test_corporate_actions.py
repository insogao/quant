"""Unit tests for the fixed corporate-action detector (`corporate_actions.py`)."""
from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl
import pytest

from .corporate_actions import (
    detect_unadjusted_corporate_actions,
    window_contaminated_by_suspect,
)


def _make_df(rows: list[dict]) -> pl.DataFrame:
    return pl.DataFrame(rows)


def test_flags_unadjusted_split_with_known_constant_factor() -> None:
    """Core regression test: factor_known=True everywhere, factor unchanged, -50% split MUST be flagged."""
    df = _make_df(
        [
            {"symbol": "600000.XSHG", "date": dt.date(2022, 5, 9), "day_id": 0, "close": 20.0, "factor": 10.0, "factor_known": True, "amount": 1e8},
            {"symbol": "600000.XSHG", "date": dt.date(2022, 5, 10), "day_id": 1, "close": 10.0, "factor": 10.0, "factor_known": True, "amount": 1e8},
            {"symbol": "600000.XSHG", "date": dt.date(2022, 5, 11), "day_id": 2, "close": 10.2, "factor": 10.0, "factor_known": True, "amount": 1e8},
        ]
    )
    out = detect_unadjusted_corporate_actions(df, tol=0.015)
    assert out["suspect_action_v2"].to_list() == [False, True, False]
    assert out["factor_unchanged"].to_list() == [True, True, True]
    assert out["actual_action"].to_list() == [False, False, False]
    assert out["adj_close_gap"][1] == pytest.approx(-0.5, abs=1e-9)


def test_proper_ex_rights_with_factor_change_not_flagged() -> None:
    """When raw close drops -50% on a 10-for-10 split and factor doubles, adjusted gap is ~0 and NOT flagged."""
    df = _make_df(
        [
            {"symbol": "600000.XSHG", "date": dt.date(2022, 5, 9), "day_id": 0, "close": 20.0, "factor": 10.0, "factor_known": True, "amount": 1e8},
            {"symbol": "600000.XSHG", "date": dt.date(2022, 5, 10), "day_id": 1, "close": 10.1, "factor": 20.0, "factor_known": True, "amount": 1e8},
            {"symbol": "600000.XSHG", "date": dt.date(2022, 5, 11), "day_id": 2, "close": 10.3, "factor": 20.0, "factor_known": True, "amount": 1e8},
        ]
    )
    out = detect_unadjusted_corporate_actions(df, tol=0.015)
    assert out["suspect_action_v2"].to_list() == [False, False, False]
    assert out["actual_action"].to_list() == [False, True, False]
    assert out["adj_close_gap"][1] == pytest.approx(0.01, abs=1e-9)


def test_board_price_limit_rules_as_of() -> None:
    """Verify board-specific limits: Main 10%, STAR 20%, ChiNext 10% before 2020-08-24 & 20% from 2020-08-24, BSE 30%."""
    df = _make_df(
        [
            # Main board +10% limit-up -> NOT flagged; +15% -> FLAGGED
            {"symbol": "600001.XSHG", "date": dt.date(2021, 1, 4), "day_id": 0, "close": 10.0, "factor": 1.0},
            {"symbol": "600001.XSHG", "date": dt.date(2021, 1, 5), "day_id": 1, "close": 11.0, "factor": 1.0},
            {"symbol": "600001.XSHG", "date": dt.date(2021, 1, 6), "day_id": 2, "close": 12.65, "factor": 1.0},
            # STAR board +19.9% -> NOT flagged; +25% -> FLAGGED
            {"symbol": "688001.XSHG", "date": dt.date(2021, 1, 4), "day_id": 0, "close": 10.0, "factor": 1.0},
            {"symbol": "688001.XSHG", "date": dt.date(2021, 1, 5), "day_id": 1, "close": 11.99, "factor": 1.0},
            {"symbol": "688001.XSHG", "date": dt.date(2021, 1, 6), "day_id": 2, "close": 14.99, "factor": 1.0},
            # ChiNext BEFORE 2020-08-24: limit is 10%, so +15% IS flagged
            {"symbol": "300001.XSHE", "date": dt.date(2020, 8, 20), "day_id": 0, "close": 10.0, "factor": 1.0},
            {"symbol": "300001.XSHE", "date": dt.date(2020, 8, 21), "day_id": 1, "close": 11.5, "factor": 1.0},
            # ChiNext ON 2020-08-24: limit is 20%, so +18% is NOT flagged
            {"symbol": "300001.XSHE", "date": dt.date(2020, 8, 24), "day_id": 2, "close": 13.57, "factor": 1.0},
            # ChiNext 302* (e.g. 302132.XSHE): limit is 20% from 2020-08-24
            {"symbol": "302132.XSHE", "date": dt.date(2023, 2, 3), "day_id": 0, "close": 10.0, "factor": 1.0},
            {"symbol": "302132.XSHE", "date": dt.date(2023, 2, 6), "day_id": 1, "close": 12.0, "factor": 1.0},
            {"symbol": "302132.XSHE", "date": dt.date(2023, 2, 7), "day_id": 2, "close": 15.0, "factor": 1.0},
            # BSE: limit is 30%, so +29% is NOT flagged; +35% IS flagged
            {"symbol": "830799.XBSE", "date": dt.date(2022, 1, 4), "day_id": 0, "close": 10.0, "factor": 1.0},
            {"symbol": "830799.XBSE", "date": dt.date(2022, 1, 5), "day_id": 1, "close": 12.9, "factor": 1.0},
            {"symbol": "830799.XBSE", "date": dt.date(2022, 1, 6), "day_id": 2, "close": 17.42, "factor": 1.0},
        ]
    )
    out = detect_unadjusted_corporate_actions(df, tol=0.015)
    by_sym = {s[0]: g["suspect_action_v2"].to_list() for s, g in out.group_by("symbol", maintain_order=True)}
    assert by_sym["600001.XSHG"] == [False, False, True]
    assert by_sym["688001.XSHG"] == [False, False, True]
    assert by_sym["300001.XSHE"] == [False, True, False]
    assert by_sym["302132.XSHE"] == [False, False, True]
    assert by_sym["830799.XBSE"] == [False, False, True]


def test_tick_rounding_tolerance_prevents_low_price_false_positive() -> None:
    """A 0.90 yuan stock hitting +10% limit rounds to 0.99 or 1.00 (+11.11%); tol=0.015 avoids false flag."""
    df = _make_df(
        [
            {"symbol": "000001.XSHE", "date": dt.date(2022, 1, 4), "day_id": 0, "close": 0.90, "factor": 1.0},
            {"symbol": "000001.XSHE", "date": dt.date(2022, 1, 5), "day_id": 1, "close": 1.00, "factor": 1.0},
        ]
    )
    out_tol = detect_unadjusted_corporate_actions(df, tol=0.015)
    assert out_tol["suspect_action_v2"].to_list() == [False, False]
    out_strict = detect_unadjusted_corporate_actions(df, tol=0.0)
    assert out_strict["suspect_action_v2"].to_list() == [False, True]


def test_halt_resumption_and_require_contiguous_option() -> None:
    """Default require_contiguous=False catches unadjusted split across a halt; True skips non-contiguous."""
    df = _make_df(
        [
            {"symbol": "600010.XSHG", "date": dt.date(2022, 3, 1), "day_id": 10, "close": 20.0, "factor": 5.0, "amount": 1e7},
            # Halted placeholder row (amount=0)
            {"symbol": "600010.XSHG", "date": dt.date(2022, 3, 2), "day_id": 11, "close": 20.0, "factor": 5.0, "amount": 0.0},
            # Resumes on day_id=15 with unadjusted -40% drop
            {"symbol": "600010.XSHG", "date": dt.date(2022, 3, 8), "day_id": 15, "close": 12.0, "factor": 5.0, "amount": 1e7},
        ]
    )
    out_all = detect_unadjusted_corporate_actions(df, min_active_amount=0.0, require_contiguous=False)
    assert out_all["suspect_action_v2"].to_list() == [False, False, True]
    assert out_all["is_contiguous_day"].to_list() == [False, False, False]

    out_contig = detect_unadjusted_corporate_actions(df, min_active_amount=0.0, require_contiguous=True)
    assert out_contig["suspect_action_v2"].to_list() == [False, False, False]


def test_missing_factor_still_flagged() -> None:
    df = _make_df(
        [
            {"symbol": "600000.XSHG", "date": dt.date(2022, 1, 4), "day_id": 0, "close": 10.0, "factor": 1.0, "factor_known": False},
            {"symbol": "600000.XSHG", "date": dt.date(2022, 1, 5), "day_id": 1, "close": 10.1, "factor": 1.0, "factor_known": True},
        ]
    )
    out = detect_unadjusted_corporate_actions(df)
    assert out["suspect_action_v2"].to_list() == [True, False]


def test_strict_causality_and_unsorted_input() -> None:
    """Mutating future rows strictly after t must not change any output at <= t."""
    rows = [
        {"symbol": "600000.XSHG", "date": dt.date(2022, 1, 4), "day_id": 0, "close": 10.0, "factor": 2.0},
        {"symbol": "600000.XSHG", "date": dt.date(2022, 1, 5), "day_id": 1, "close": 10.5, "factor": 2.0},
        {"symbol": "600000.XSHG", "date": dt.date(2022, 1, 6), "day_id": 2, "close": 5.0, "factor": 2.0},
        {"symbol": "600000.XSHG", "date": dt.date(2022, 1, 7), "day_id": 3, "close": 5.1, "factor": 2.0},
    ]
    # Deliberately pass unsorted
    out1 = detect_unadjusted_corporate_actions(_make_df(list(reversed(rows))))
    rows2 = [dict(r) for r in rows]
    rows2[3]["close"] = 100.0
    rows2[3]["factor"] = 1.0
    out2 = detect_unadjusted_corporate_actions(_make_df(rows2))
    assert out1.head(3).equals(out2.head(3))


def test_window_contaminated_by_suspect() -> None:
    sus = np.zeros((2, 10), dtype=bool)
    sus[0, 3] = True
    mask = window_contaminated_by_suspect(sus, window=4)
    # Day 3 contaminates trailing 4-day windows at t = 3, 4, 5, 6 (NOT 0,1,2 and NOT 7,8,9)
    assert mask[0].tolist() == [False, False, False, True, True, True, True, False, False, False]
    assert not np.any(mask[1])
