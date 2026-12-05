"""Unit and reproduction tests for L6 R0 backtest (strictly <= 2024-12-31)."""
from __future__ import annotations

import datetime as dt

import pandas as pd
import polars as pl
import pytest

from research_reframe.dataset import OUT
from research_reframe.decision_v2 import Policy, prepare_market, run_ledger as run_ledger_flat, segment_summary
from research_reframe.l6.r0.backtest import (
    MAX_ALLOWED_DATE,
    compute_daily_ic_summary,
    load_market_panel,
    load_tick_engine,
    load_validation_predictions,
)


def test_strict_date_boundary_and_key_alignment():
    c0, c1, ref = load_validation_predictions()
    assert c0["date"].max() <= MAX_ALLOWED_DATE
    assert c1["date"].max() <= MAX_ALLOWED_DATE
    assert ref["date"].max() <= MAX_ALLOWED_DATE
    assert c0["symbol"].equals(c1["symbol"]) and c0["date"].equals(c1["date"])
    assert c0["symbol"].equals(ref["symbol"]) and c0["date"].equals(ref["date"])
    assert c0["date"].n_unique() == 672
    assert c0["prediction"].null_count() == 0
    assert c1["prediction"].null_count() == 0


def test_daily_ic_matches_stage_a_report():
    c0, c1, ref = load_validation_predictions()
    summary, _ = compute_daily_ic_summary(c0, c1, ref)

    all_ex = summary[(summary["measure"] == "ex_open_limit") & (summary["period"] == "ALL")].iloc[0]
    all_all = summary[(summary["measure"] == "all") & (summary["period"] == "ALL")].iloc[0]
    s1_ex = summary[(summary["measure"] == "ex_open_limit") & (summary["period"] == "S1")].iloc[0]

    assert int(all_ex["days"]) == 672
    assert int(s1_ex["days"]) == 0
    assert abs(all_ex["ic_C0"] - 0.10479) < 2e-5
    assert abs(all_ex["ic_C1"] - 0.11179) < 2e-5
    assert abs(all_ex["delta_ic"] - 0.00700) < 2e-5
    assert abs(all_all["ic_C0"] - 0.10522) < 2e-5
    assert abs(all_all["ic_C1"] - 0.11217) < 2e-5


def test_exact_s2_reproduction_against_p0_1_and_v2():
    """Verify tick_engine and decision_v2 reproduce P0-1 S2 (2022-2023) to <1e-6 without reading >=2024."""
    p0_pred_dir = OUT / "data" / "p0" / "l3_predictions"
    p0_ret_path = OUT / "data" / "p0" / "p0_1_returns.csv"
    if not p0_ret_path.exists():
        pytest.skip("P0-1 reference outputs not present")

    # Strictly <= 2023-12-31 (S2 only; never touches 2025+ test years!)
    mkt_s2 = load_market_panel(start_date=dt.date(2021, 11, 1)).filter(pl.col("date") < dt.date(2024, 1, 1))
    assert mkt_s2["date"].max() <= dt.date(2023, 12, 31)
    pred_s2 = pl.concat(
        [
            pl.read_parquet(p0_pred_dir / "2022_L3Rank_hold_resid5.parquet"),
            pl.read_parquet(p0_pred_dir / "2023_L3Rank_hold_resid5.parquet"),
        ]
    )
    assert pred_s2["date"].max() <= dt.date(2023, 12, 31)

    prepared = prepare_market(mkt_s2)
    tick_mod = load_tick_engine()
    ref_df = pd.read_csv(p0_ret_path)

    for label, eng, costfree in [
        ("L3Rank_H5_buffer_open_limit_N50_carry_gross", run_ledger_flat, True),
        ("L3Rank_H5_buffer_open_limit_N50_carry_old", run_ledger_flat, False),
        ("L3Rank_H5_buffer_open_limit_N50_carry_tick", tick_mod.run_ledger, False),
    ]:
        pol = Policy(
            n=50,
            h=5,
            structure="single",
            buffer=True,
            costfree=costfree,
            stale_days=None,
            lots=True,
            block_opening_limit=True,
            capital=1e6,
        )
        d, _, st = eng(mkt_s2, pred_s2, pol, prepared, record=False)
        seg_s2 = [r for r in segment_summary(d, label) if r["segment"] == "S2"][0]
        ref_s2 = ref_df[(ref_df["strategy"] == label) & (ref_df["segment"] == "S2")].iloc[0]

        assert seg_s2["days"] == int(ref_s2["days"]) == 478
        assert abs(seg_s2["end_nav"] / float(ref_s2["end_nav"]) - 1.0) < 1e-6, (label, seg_s2["end_nav"], ref_s2["end_nav"])
        assert abs(seg_s2["annual_return"] - float(ref_s2["annual_return"])) < 1e-6
        assert abs(seg_s2["max_drawdown"] - float(ref_s2["max_drawdown"])) < 1e-6
        assert abs(seg_s2["sharpe"] - float(ref_s2["sharpe"])) < 1e-6
