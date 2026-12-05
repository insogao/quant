"""Unit tests for PIT conversion price reconstruction, step classification, and Jisilu validation."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cb_research.prem.config import assert_not_sealed
from cb_research.prem.pit_conversion import (
    build_pit_conversion_price,
    run_pit_conversion_pipeline,
    validate_against_jisilu,
)


def _make_va_rows(dates, stock_closes, cps, bond_code="110001", underlying="600001"):
    rows = []
    for d, sc, cp in zip(dates, stock_closes, cps):
        cv = 100.0 * sc / cp if (pd.notna(sc) and pd.notna(cp)) else np.nan
        rows.append(
            {
                "bond_code": bond_code,
                "trading_date": pd.Timestamp(d),
                "underlying_code": underlying,
                "stock_close": sc,
                "conversion_value": cv,
                "reported_conversion_price": np.nan,
            }
        )
    return pd.DataFrame(rows)


def test_sealed_date_guard_rejects_post_cutoff():
    assert_not_sealed("2026-09-30")
    assert_not_sealed("D:/quant/qmt_data/raw/parquet/minute/110063.SH/20260930.parquet")
    with pytest.raises(RuntimeError, match="SEALED DATA VIOLATION"):
        assert_not_sealed("2026-10-01")
    with pytest.raises(RuntimeError, match="SEALED DATA VIOLATION"):
        assert_not_sealed("D:/quant/qmt_data/raw/parquet/minute/110063.SH/20261001.parquet")
    with pytest.raises(RuntimeError, match="SEALED DATA VIOLATION"):
        assert_not_sealed("2026-11-27")


def test_stale_conversion_value_and_spurious_upward_step_dropped():
    dates = pd.bdate_range("2023-07-03", periods=5)
    # True conversion price stays at 10.00, except day 2 has stale conversion_value (same as day 1 while stock rises 5%)
    sc = [10.0, 10.2, 10.71, 10.5, 10.6]
    cv = [100.0, 102.0, 102.0, 105.0, 106.0]  # day 2 stale -> raw_cp = 10.50 (spurious upward +5%!)
    va = pd.DataFrame(
        {
            "bond_code": "110001",
            "trading_date": dates,
            "underlying_code": "600001",
            "stock_close": sc,
            "conversion_value": cv,
            "reported_conversion_price": np.nan,
        }
    )
    adj = pd.DataFrame(columns=["underlying_code", "adj_date", "adj_ratio"])

    daily, steps, spurious = build_pit_conversion_price(va, adj)
    assert np.allclose(daily["pit_conversion_price"].to_numpy(), 10.00)
    assert len(steps) == 0
    assert len(spurious) == 1
    assert spurious.iloc[0]["spurious_reason"] == "stale_cv"
    assert spurious.iloc[0]["spurious_direction"] == "up"


def test_non_cent_and_extreme_upward_spurious_dropped():
    dates = pd.bdate_range("2023-07-03", periods=5)
    # Day 1: non-cent upward glitch 10.4321; Day 3: extreme +80% unconfirmed upward glitch 18.00
    va = _make_va_rows(dates, [10.0, 10.5, 10.3, 10.8, 10.4], [10.00, 10.4321, 10.00, 18.00, 10.00])
    adj = pd.DataFrame(columns=["underlying_code", "adj_date", "adj_ratio"])

    daily, steps, spurious = build_pit_conversion_price(va, adj)
    assert np.allclose(daily["pit_conversion_price"].to_numpy(), 10.00)
    assert len(steps) == 0
    assert len(spurious) == 2
    assert set(spurious["spurious_reason"]) == {"non_cent", "extreme_up_jump"}
    assert (spurious["spurious_direction"] == "up").all()


def test_dividend_bonus_vs_down_revision_split():
    dates = pd.bdate_range("2024-05-01", periods=10)
    # Day 2 (2024-05-03): dividend/bonus 10.00 -> 9.50 (matches hfq jump on same day)
    # Day 5 (2024-05-08): genuine down-revision 9.50 -> 7.20 (no hfq jump nearby, -24.2%)
    # Day 7 (2024-05-10): small non-div corporate down 7.20 -> 7.15 (-0.69%, above -3% threshold)
    # Day 9 (2024-05-14): genuine persistent upward private-placement adjustment 7.15 -> 7.50 (+4.9%)
    cps = [10.00, 10.00, 9.50, 9.50, 9.50, 7.20, 7.20, 7.15, 7.15, 7.50]
    va = _make_va_rows(dates, [10.0] * 10, cps)
    adj = pd.DataFrame(
        {
            "underlying_code": ["600001"],
            "adj_date": [dates[2]],
            "adj_ratio": [0.95],
        }
    )

    daily, steps, spurious = build_pit_conversion_price(va, adj)
    assert len(spurious) == 0
    assert list(steps["step_type"]) == [
        "dividend_bonus",
        "down_revision",
        "small_non_div_down",
        "upward_adjustment",
    ]
    assert list(steps["trading_date"]) == [dates[2], dates[5], dates[7], dates[9]]

    # Validate against synthetic Jisilu reset
    jsl = pd.DataFrame(
        {
            "bond_code": ["110001"],
            "bond_name": ["测试转债"],
            "meeting_date": [dates[4]],
            "old_conversion_price": [9.50],
            "conversion_price": [7.20],
            "effective_date": [dates[5]],
            "reset_floor": [7.20],
        }
    )
    val = validate_against_jisilu(daily, steps, jsl)
    assert val["lag0_match_non_div_down_count"] == 1
    assert val["lag0_match_down_rev_3pct_count"] == 1
    assert val["jsl_misclassified_as_dividend"] == 0
    assert val["price_exact_001_rate_observable"] == 1.0


def test_pit_conversion_price_strict_causality():
    """Truncating input at any day t must produce identical pit_conversion_price[t] and cp_step_type[t]."""
    dates = pd.bdate_range("2024-06-03", periods=8)
    va = _make_va_rows(dates, [10.0, 10.2, 10.1, 9.8, 9.9, 10.5, 10.6, 10.7], [10.0, 10.0, 9.5, 9.5, 9.8765, 9.5, 7.0, 7.0])
    adj = pd.DataFrame({"underlying_code": ["600001"], "adj_date": [dates[2]], "adj_ratio": [0.95]})

    full_daily, _, _ = build_pit_conversion_price(va, adj)
    for k in range(1, len(dates) + 1):
        trunc_va = va.iloc[:k].copy()
        trunc_adj = adj[adj["adj_date"] <= dates[k - 1]].copy()
        part_daily, _, _ = build_pit_conversion_price(trunc_va, trunc_adj)
        np.testing.assert_allclose(
            part_daily["pit_conversion_price"].to_numpy(),
            full_daily["pit_conversion_price"].iloc[:k].to_numpy(),
        )
        assert list(part_daily["cp_step_type"]) == list(full_daily["cp_step_type"].iloc[:k])


def test_live_jisilu_validation_smoke():
    """Live validation against real valuation_audit + 复权因子 + conversion_resets_jsl (<= 2026-09-30)."""
    res = run_pit_conversion_pipeline(start_date="2020-01-01", end_date="2026-09-30")
    v = res.validation
    assert v["jsl_observable_in_va"] >= 450
    assert v["lag0_match_non_div_down_rate_observable"] >= 0.99
    assert v["lag0_match_down_rev_3pct_rate_observable"] >= 0.95
    assert v["jsl_misclassified_as_dividend"] == 0
    assert v["price_exact_001_rate_observable"] >= 0.99
    assert v["spurious_upward_dropped"] > 100
    assert v["pit_cp_coverage_rate"] >= 0.99
