"""Verification tests for L6 Long/Short Decomposition & Causal Regime-Conditional Study.

Tests:
    1. Strict causality of market regime classification (perturbing dates > t0 leaves <= t0 and <= 2021 cutoffs invariant).
    2. Strict causality of stock-level ER20/ER60 regime classification.
    3. Short-leg ledger accounting closure, 8%/yr borrow accrual, +10bp/side cost, and limit-down/up execution blocks.
    4. Output artifact audit: data boundary <= 2024-12-31, exact R0 reproduction, RSS <= 5 GiB.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest

from ...decision_v2 import Policy, prepare_market
from .run_study import (
    MAX_ALLOWED_DATE,
    MAX_RSS_GIB,
    RESULTS_DIR,
    SHORT_BORROW_RATE_ANNUAL,
    SHORT_EXTRA_SIDE_BPS,
    TRAIN_END_DATE,
    compute_causal_market_regimes,
    compute_causal_stock_regimes,
    load_tick_engine,
    run_short_ledger,
)


def _synthetic_panel(n_days: int = 800, n_syms: int = 6, seed: int = 42) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-02", periods=n_days).date
    rows = []
    mkt_rets = rng.normal(0.0003, 0.012, size=n_days)
    mkt_rets[0] = np.nan
    for s_idx in range(n_syms):
        sym = f"{600000 + s_idx:06d}.XSHG"
        rets = mkt_rets + rng.normal(0.0, 0.018, size=n_days)
        rets[0] = np.nan
        px = 10.0 * np.cumprod(1.0 + np.nan_to_num(rets, nan=0.0))
        prev_px = np.r_[np.nan, px[:-1]]
        for i, d in enumerate(dates):
            rows.append(
                dict(
                    symbol=sym,
                    date=d,
                    day_id=i,
                    open=float(px[i]),
                    high=float(px[i] * 1.02),
                    low=float(px[i] * 0.98),
                    close=float(px[i]),
                    factor=1.0,
                    vol20=0.02,
                    size_proxy=5e7,
                    amount=5e7,
                    prev_close=float(prev_px[i]) if np.isfinite(prev_px[i]) else np.nan,
                    suspect_action=False,
                    ret1=float(rets[i]) if np.isfinite(rets[i]) else np.nan,
                    market_ret=float(mkt_rets[i]) if np.isfinite(mkt_rets[i]) else np.nan,
                    size_group=s_idx % 3,
                )
            )
    return pl.DataFrame(rows).with_columns(pl.col("date").cast(pl.Date))


def test_market_regime_strict_causality_and_train_only_cutoffs():
    panel = _synthetic_panel(n_days=800, n_syms=4, seed=101)
    reg_base, cut_base = compute_causal_market_regimes(panel)

    # Perturb ALL market returns after 2022-06-15 (validation period)
    t0 = dt.date(2022, 6, 15)
    panel_pert = panel.with_columns(
        pl.when(pl.col("date") > pl.lit(t0))
        .then(pl.lit(-0.085))
        .otherwise(pl.col("market_ret"))
        .alias("market_ret")
    )
    reg_pert, cut_pert = compute_causal_market_regimes(panel_pert)

    # Training-only (<= 2021-12-31) cutoffs must be bit-for-bit invariant
    assert cut_base == cut_pert

    # All dates <= t0 must be bit-for-bit identical in features and regime labels
    b_le = reg_base[reg_base["date"] <= pd.Timestamp(t0)].reset_index(drop=True)
    p_le = reg_pert[reg_pert["date"] <= pd.Timestamp(t0)].reset_index(drop=True)
    pd.testing.assert_frame_equal(b_le, p_le, check_exact=False, rtol=0.0, atol=1e-15)

    # Perturb even more aggressively across ALL validation years (>= 2022-01-01)
    panel_val_pert = panel.with_columns(
        pl.when(pl.col("date") > pl.lit(TRAIN_END_DATE))
        .then(pl.lit(0.09))
        .otherwise(pl.col("market_ret"))
        .alias("market_ret")
    )
    _, cut_val_pert = compute_causal_market_regimes(panel_val_pert)
    assert cut_base == cut_val_pert


def test_stock_regime_strict_causality_and_train_only_cutoffs():
    panel = _synthetic_panel(n_days=800, n_syms=10, seed=202)
    val_rows = panel.filter(pl.col("date") > pl.lit(TRAIN_END_DATE)).select("symbol", "date", "day_id").with_columns(
        pl.lit(0.01).alias("truth"),
        pl.lit(True).alias("ex_open_limit"),
    )
    c0 = val_rows.select("symbol", "date").with_columns(pl.lit(0.1).alias("prediction"))
    c1 = val_rows.select("symbol", "date").with_columns(pl.lit(0.2).alias("prediction"))

    st_base, cut_base = compute_causal_stock_regimes(panel, val_rows, c0, c1)

    t0 = dt.date(2022, 7, 1)
    panel_pert = panel.with_columns(
        pl.when(pl.col("date") > pl.lit(t0))
        .then(pl.lit(0.095))
        .otherwise(pl.col("ret1"))
        .alias("ret1")
    )
    st_pert, cut_pert = compute_causal_stock_regimes(panel_pert, val_rows, c0, c1)

    # Training-only cutoffs must be invariant
    assert cut_base == cut_pert

    # All validation rows with date <= t0 must be identical
    b_le = st_base.filter(pl.col("date") <= pl.lit(t0)).sort(["symbol", "date"]).to_pandas()
    p_le = st_pert.filter(pl.col("date") <= pl.lit(t0)).sort(["symbol", "date"]).to_pandas()
    pd.testing.assert_frame_equal(b_le, p_le, check_exact=False, rtol=0.0, atol=1e-15)


def test_short_ledger_accounting_blocks_and_costs():
    # Build a clean 20-day synthetic market with 4 stocks:
    # - 000001.XSHE: drops 2%/day (profitable short), normal trading
    # - 000002.XSHE: opens at -10% lower limit on day 1 (blocked from short entry!)
    # - 000003.XSHE: rises 2%/day, and on day 6 (planned cover) is one-price +10% upper limit (blocked cover, retried day 7!)
    # - 000004.XSHE: flat price 10.00 (exact borrow & fee verification)
    dates = pd.bdate_range("2024-01-02", periods=20).date
    syms = ["000001.XSHE", "000002.XSHE", "000003.XSHE", "000004.XSHE"]
    rows = []
    for s in syms:
        px = 10.0
        for i, d in enumerate(dates):
            prev_c = px if i > 0 else np.nan
            if s == "000001.XSHE":
                op = round(px * (0.98 if i > 0 else 1.0), 2)
                hi, lo, cl = round(op * 1.01, 2), round(op * 0.99, 2), op
            elif s == "000002.XSHE":
                if i == 1:
                    op = round(prev_c * 0.90, 2)  # exact -10% opening limit-down!
                    hi, lo, cl = op, op, op
                else:
                    op = px
                    hi, lo, cl = round(op * 1.01, 2), round(op * 0.99, 2), op
            elif s == "000003.XSHE":
                if i == 6:
                    op = round(prev_c * 1.10, 2)  # exact +10% one-price limit-up on planned exit!
                    hi, lo, cl = op, op, op
                else:
                    op = round(px * (1.01 if i > 0 else 1.0), 2)
                    hi, lo, cl = round(op * 1.01, 2), round(op * 0.99, 2), op
            else:
                op = hi = lo = cl = 10.0
            rows.append(
                dict(
                    symbol=s,
                    date=d,
                    day_id=i,
                    open=op,
                    high=hi,
                    low=lo,
                    close=cl,
                    factor=1.0,
                    vol20=0.02,
                    size_proxy=1e8,
                    amount=1e8,
                    prev_close=prev_c,
                    suspect_action=False,
                )
            )
            px = cl

    mkt = pl.DataFrame(rows).with_columns(pl.col("date").cast(pl.Date))
    prepared = prepare_market(mkt)
    tick_mod = load_tick_engine()

    # Predictions: on day 0 rank 000002 lowest (blocked), then 000003, 000001, 000004
    # On day 5 flip scores so 000003 is no longer in buffer and must cover on day 6 (blocked!) -> retries day 7
    pred_rows = []
    for i, d in enumerate(dates[:-1]):
        if i < 5:
            scores = {"000002.XSHE": -3.0, "000003.XSHE": -2.0, "000001.XSHE": -1.0, "000004.XSHE": 5.0}
        else:
            scores = {"000004.XSHE": -3.0, "000001.XSHE": -2.0, "000002.XSHE": 4.0, "000003.XSHE": 5.0}
        for s, sc in scores.items():
            pred_rows.append(dict(date=d, symbol=s, prediction=sc))
    pred = pl.DataFrame(pred_rows).with_columns(pl.col("date").cast(pl.Date))

    pol = Policy(n=2, h=5, structure="single", buffer=False, costfree=False, lots=True, block_opening_limit=True, capital=1e6)
    d_net, st_net = run_short_ledger(
        mkt, pred, tick_mod, pol, prepared, borrow_rate_annual=SHORT_BORROW_RATE_ANNUAL, extra_side_bps=SHORT_EXTRA_SIDE_BPS
    )
    assert st_net["blocked_short_open"] >= 1, "Expected opening lower-limit short entry to be blocked"
    assert st_net["blocked_short_cover"] >= 1, "Expected one-price upper-limit short cover to be blocked"
    assert st_net["max_cash_identity_error"] < 1e-8
    assert abs(st_net["final_asset_pnl_identity_error"]) < 1e-6
    assert st_net["total_borrow_cost"] > 0.0
    assert st_net["total_extra_short_fee"] > 0.0

    # Verify flat stock (000004 only) gross PnL == 0 and borrow cost matches exact calendar days / 365 * 8%
    pred_flat = pl.DataFrame([dict(date=d, symbol="000004.XSHE", prediction=-1.0) for d in dates[:-1]]).with_columns(
        pl.col("date").cast(pl.Date)
    )
    pol1 = Policy(n=1, h=5, structure="single", buffer=True, costfree=False, lots=True, block_opening_limit=True, capital=1e6)
    d_flat, st_flat = run_short_ledger(
        mkt.filter(pl.col("symbol") == "000004.XSHE"),
        pred_flat,
        tick_mod,
        pol1,
        prepare_market(mkt.filter(pl.col("symbol") == "000004.XSHE")),
        borrow_rate_annual=0.08,
        extra_side_bps=0.0010,
    )
    assert abs(st_flat["total_gross_pnl"]) < 1e-6
    # Held from day 1 (2024-01-03) to day 19 (2024-01-29) = 26 calendar days on 1,000,000 RMB notional
    cal_span = (dates[-1] - dates[1]).days
    expected_borrow = 1e6 * 0.08 * (cal_span / 365.0)
    assert abs(st_flat["total_borrow_cost"] - expected_borrow) < 1e-4
    # Single short-open on 1,000,000 RMB -> exact 10bp = 1,000 RMB extra fee
    assert abs(st_flat["total_extra_short_fee"] - 1000.0) < 1e-6


def test_study_artifacts_data_boundary_and_r0_match():
    summ_path = RESULTS_DIR / "ls_regime_summary.json"
    if not summ_path.exists():
        pytest.skip("Study results not generated yet")
    summ = json.loads(summ_path.read_text(encoding="utf-8"))
    assert summ["max_allowed_date"] == MAX_ALLOWED_DATE.isoformat()
    assert summ["peak_rss_gib"] <= MAX_RSS_GIB
    for k, err in summ["r0_reproduction_max_err"].items():
        assert err < 1e-10, f"R0 mismatch {k}: {err}"

    # Verify no date > 2024-12-31 in any parquet artifact
    for pq_name in (
        "part1_signal_daily_decomp.parquet",
        "part1_portfolio_daily.parquet",
        "part2_market_regimes.parquet",
        "part2_daily_ic_with_regime.parquet",
    ):
        df = pd.read_parquet(RESULTS_DIR / pq_name)
        assert pd.to_datetime(df["date"]).max() <= pd.Timestamp(MAX_ALLOWED_DATE), pq_name
