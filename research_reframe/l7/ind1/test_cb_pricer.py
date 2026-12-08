"""Unit tests for shared PIT CB pricer (`l7/ind1/cb_pricer.py`) & two-way clustered SEs.

Required by `L7_IND1_SYNTHESIS_v0.2.md` §E:
1. BS pricer recovers a known `sigma` on synthetic CBs (`< 1e-6`).
2. Bond floor is strictly monotone decreasing in the discount rate `r`.
3. Hard date-cap assertion fails on dates past `2024-12-31`.
4. Return-space hedge ratio `Delta_ret` behaves monotonically from deep OTM (~0) to deep ITM (~1).
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl
import pytest

from research_reframe.l7.ind1.cb_pricer import (
    bs_cb_price,
    compute_bond_floor,
    compute_return_hedge_ratio,
    parse_coupon_schedule,
    parse_maturity_redemption,
    solve_bs_implied_vol,
)
from research_reframe.l7.ind1.date_guard import assert_le_2024


def test_bs_recovers_known_sigma_on_synthetic_cbs() -> None:
    coupons = (0.003, 0.005, 0.010, 0.015, 0.018, 0.020)
    mred = 110.0
    for t_y in (0.75, 2.5, 4.8):
        bf = compute_bond_floor(t_y, coupons, mred, discount_rate=0.05)
        for parity in (85.0, 100.0, 120.0):
            for true_sig in (0.20, 0.38, 0.65):
                px = bs_cb_price(parity, bf, mred, t_y, true_sig, r_f=0.025)
                est_sig = solve_bs_implied_vol(px, parity, bf, mred, t_y, r_f=0.025)
                assert abs(est_sig - true_sig) < 1e-6, (
                    f"Failed sigma recovery: t={t_y}, parity={parity}, true={true_sig}, est={est_sig}"
                )


def test_bond_floor_strictly_monotone_in_discount_rate() -> None:
    coupons = (0.004, 0.006, 0.010, 0.015, 0.018, 0.020)
    mred = 112.0
    rates = [0.02, 0.04, 0.05, 0.06, 0.08, 0.12]
    for t_y in (0.5, 2.2, 5.4):
        floors = [compute_bond_floor(t_y, coupons, mred, discount_rate=r) for r in rates]
        for a, b in zip(floors[:-1], floors[1:]):
            assert a > b, f"Bond floor not strictly decreasing in rate at T={t_y}: {floors}"


def test_return_hedge_ratio_bounds_and_monotonicity() -> None:
    bf = compute_bond_floor(3.0, discount_rate=0.05)
    mred = 108.0
    sig = 0.35
    d_otm = compute_return_hedge_ratio(bs_cb_price(50.0, bf, mred, 3.0, sig), 50.0, mred, 3.0, sig)
    d_atm = compute_return_hedge_ratio(bs_cb_price(105.0, bf, mred, 3.0, sig), 105.0, mred, 3.0, sig)
    d_itm = compute_return_hedge_ratio(bs_cb_price(220.0, bf, mred, 3.0, sig), 220.0, mred, 3.0, sig)
    assert 0.0 <= d_otm < d_atm < d_itm <= 1.05
    assert d_otm < 0.25 and d_itm > 0.70


def test_prospectus_parsers_and_date_cap_failure() -> None:
    c = parse_coupon_schedule("第一年0.3%、第二年0.5%、第三年1.0%、第四年1.5%、第五年1.8%、第六年2.0%。")
    assert c == pytest.approx((0.003, 0.005, 0.010, 0.015, 0.018, 0.020))
    mr = parse_maturity_redemption(
        "(1)到期赎回条款：本公司将以本可转债票面面值的112%(含最后一期利息)赎回。(2)有条件赎回条款：不低于当期转股价格的130%。",
        c,
    )
    assert mr == pytest.approx(112.0)

    df_bad = pl.DataFrame({"date": [dt.date(2024, 12, 31), dt.date(2025, 1, 2)]})
    with pytest.raises(AssertionError, match="IND1 HARD DATE CAP VIOLATION"):
        assert_le_2024(df_bad, "cb_pricer_date_cap_test", "date")


def test_twoway_fe_ols_recovers_slope_and_study_d_report_complete() -> None:
    import json
    import pandas as pd
    from research_reframe.l7.ind1.audit_a import PROTOCOL_SENTENCE
    from research_reframe.l7.ind1.study_d import REPORT_D_MD, STUDY_D_JSON, twoway_fe_ols

    # Synthetic panel with industry-day FE + day shock + firm shock
    rng = np.random.default_rng(42)
    n_days, n_firms = 80, 30
    days = pd.date_range("2022-01-04", periods=n_days, freq="B")
    firms = [f"S{i:03d}" for i in range(n_firms)]
    inds = [f"I{i % 3}" for i in range(n_firms)]
    rows = []
    firm_eff = rng.normal(0, 0.02, n_firms)
    for d in days:
        ind_shocks = {f"I{k}": rng.normal(0, 0.03) for k in range(3)}
        for fi, (fm, ind) in enumerate(zip(firms, inds)):
            x = rng.normal(0, 1.0)
            y = 0.05 * x + ind_shocks[ind] + firm_eff[fi] + rng.normal(0, 0.01)
            rows.append({"date": d, "stock_symbol": fm, "sw_l1": ind, "x": x, "y": y})
    syn = pd.DataFrame(rows)
    res = twoway_fe_ols(syn, "y", ["x"])
    assert abs(res["beta"] - 0.05) < 0.005
    assert res["t"] > 20.0

    # Verify REPORT_D.md & study_d_summary.json exist and satisfy hard date cap & protocol
    assert STUDY_D_JSON.exists() and REPORT_D_MD.exists()
    md = REPORT_D_MD.read_text(encoding="utf-8")
    assert PROTOCOL_SENTENCE in md
    assert "EXEC_v2_VWAP5" in md and "EXEC_v2_NearLimit50" in md
    s = json.loads(STUDY_D_JSON.read_text(encoding="utf-8"))
    assert s["meta"]["max_date_read"] == "2024-12-31"
    assert abs(s["diagnostics"]["null_shuffled"]["t"]) < 2.0
