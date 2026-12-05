"""Unit & reconciliation tests for L7 Module D (`pytest`).

Covers:
1. Hard R1 truncation guards (`<= 2024-12-31`, minute file list filter, boundary NULL labels,
   and exact match of recomputed `hold_resid5` vs precomputed on non-boundary rows).
2. Jegadeesh-Titman cohort-book arithmetic (open-to-open NAV identity, halt carry without
   interpolation, buy-block drop vs backfill, limit-down sell-block delay).
3. Shapley exact additivity, Holm adjustment, and compounding bridge exactness.
4. Reconciliation of Step 5d to cost-free V0/V4, Step 6 to actual V0/V4 net (< 0.5 bp/day),
   and CAGR bridge (< 0.1 pp vs V0 +25.00%/-7.58% and V4 +27.70%/-1.45% full / ex-2024-09..11).
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import polars as pl
import pytest

from ...decision import performance
from ...decision_v3 import run_ledger
from .config import (
    E_DAILY_PATH,
    EX_EPISODE_END,
    EX_EPISODE_START,
    MAX_ALLOWED_DATE,
    PREREG_PATH,
    REF_CAGR,
    assert_max_date_le_2024,
    filter_minute_files_le_2024,
)
from .data_loader import (
    DiagMarketData,
    build_diag_market_data,
    load_csi1000_index,
    load_explicit_predictions,
    load_truncated_panel,
)
from .stats import (
    compounding_bridge,
    holm_adjust,
    newey_west_mean,
    shapley_matrix_weights,
    shapley_values_5,
)
from .waterfall import (
    get_lens_masks,
    ledger_o2o_returns,
    make_policy,
    run_jt_cohort_book,
)


def test_prereg_frozen_exists() -> None:
    assert PREREG_PATH.exists(), "PREREG.md must exist before any computation"
    text = PREREG_PATH.read_text(encoding="utf-8")
    assert "Order-0" in text or "Gross-ceiling gate" in text
    assert "2024-12-31" in text


def test_truncation_guards_and_minute_filter() -> None:
    # Reject >= 2025-01-01
    bad_2025 = pl.DataFrame({"date": [dt.date(2024, 12, 31), dt.date(2025, 1, 2)]})
    with pytest.raises(AssertionError):
        assert_max_date_le_2024(bad_2025, "test_bad_2025")

    bad_2026 = pl.DataFrame({"date": [dt.date(2026, 10, 5)]})
    with pytest.raises(AssertionError):
        assert_max_date_le_2024(bad_2026, "test_bad_2026")

    ok_2024 = pl.DataFrame({"date": [dt.date(2022, 1, 12), dt.date(2024, 12, 31)]})
    assert_max_date_le_2024(ok_2024, "test_ok_2024")

    # Minute file list filter rejects >= 2025 before opening
    with pytest.raises(AssertionError):
        filter_minute_files_le_2024(years=(2024, 2025))
    files = filter_minute_files_le_2024(years=(2022, 2023, 2024))
    assert [f.name for f in files] == ["2022.parquet", "2023.parquet", "2024.parquet"]


def test_recomputed_labels_truncation_and_exactness() -> None:
    # Load truncated slice of 2024-10..2024-12 to test boundary NULL & exactness quickly
    df = load_truncated_panel(
        start_date=dt.date(2024, 10, 1),
        max_date=MAX_ALLOWED_DATE,
        include_precomputed_label_for_test=True,
    )
    assert df["date"].max() <= MAX_ALLOWED_DATE
    max_did = int(df["day_id"].max())

    # Boundary rows (day_id + 6 > max_did) MUST have NULL hold_exec5 & hold_resid5
    boundary = df.filter(pl.col("day_id") + 6 > max_did)
    assert len(boundary) > 0
    assert boundary["hold_exec5"].is_null().all(), "Boundary rows leaked post-2024 forward opens!"
    assert boundary["hold_resid5"].is_null().all(), "Boundary rows leaked post-2024 hold_resid5!"

    # Non-boundary valid rows must match precomputed hold_resid5 within float32 tolerance (< 1e-4)
    interior = df.filter(
        (pl.col("day_id") + 6 <= max_did)
        & pl.col("hold_resid5").is_not_null()
        & pl.col("_precomputed_hold_resid5_test_only").is_not_null()
    )
    assert len(interior) > 10_000
    max_diff = float((interior["hold_resid5"] - interior["_precomputed_hold_resid5_test_only"]).abs().max())
    assert max_diff < 1e-4, f"Reconstructed hold_resid5 diverged from panel.parquet: max_diff={max_diff}"

    # Verify explicit predictions & CSI 1000 index truncation and uniqueness
    pred = load_explicit_predictions()
    assert pred["date"].max() <= MAX_ALLOWED_DATE
    assert sorted(pred["date"].dt.year().unique().to_list()) == [2022, 2023, 2024]

    idx = load_csi1000_index()
    assert idx["date"].max() <= pd.Timestamp(MAX_ALLOWED_DATE)
    assert not idx.duplicated(subset=["symbol", "date"]).any()


def _make_synthetic_market() -> DiagMarketData:
    """Create a 12-day, 3-stock synthetic market for exact JT cohort arithmetic tests."""
    dates = pd.bdate_range("2024-01-02", periods=12)
    T, S = len(dates), 3
    syms = np.array(["000001.XSHE", "000002.XSHE", "000003.XSHE"])
    sid = {s: i for i, s in enumerate(syms)}
    date_to_idx = {d.date(): i for i, d in enumerate(dates)}

    # Stock 0: clean +2% open-to-open every day (avoids main-board 5% ST-union limit)
    px0 = 10.0 * (1.02 ** np.arange(T))
    # Stock 1: flat 10.0, halts on day 4 (NaN), resumes at 12.0 (+20% gap) on day 5, flat thereafter
    px1 = np.full(T, 10.0, dtype=np.float64)
    px1[4] = np.nan
    px1[5:] = 12.0
    # Stock 2: opens at +10% limit on day 1 (buy-blocked), normal 10.0 days 2..5,
    # one-price -10% limit-down on day 6 (sell-blocked), drops to 8.0 on day 7
    px2 = np.full(T, 10.0, dtype=np.float64)
    px2[1] = 11.0  # +10% over prev_close=10.0
    px2[6] = 9.0   # -10% one-price limit-down
    px2[7:] = 8.0

    op = np.column_stack([px0, px1, px2])
    cl = op.copy()
    hi = op.copy()
    lo = op.copy()
    # Non-one-price normal bars everywhere except day 6 stock 2 (one-price lower limit!)
    hi[:, :] = op * 1.01
    lo[:, :] = op * 0.99
    hi[6, 2] = 9.0
    lo[6, 2] = 9.0

    prev_cl = np.vstack([np.full((1, S), 10.0), cl[:-1]])
    prev_cl[5, 1] = 10.0
    amt = np.where(np.isfinite(op), 1e7, 0.0)
    fac = np.ones((T, S), dtype=np.float64)
    susp = np.zeros((T, S), dtype=np.float32)

    a = {
        "open": op, "high": hi, "low": lo, "close": cl, "factor": fac,
        "vol20": np.full((T, S), 0.02, dtype=np.float32),
        "size_proxy": np.full((T, S), 1e7, dtype=np.float32),
        "amount": amt.astype(np.float32),
        "prev_close": prev_cl, "reference_close": prev_cl,
        "suspect_action": susp,
    }
    r_o2o = np.full((T, S), np.nan, dtype=np.float64)
    ok = np.isfinite(op[:-1]) & np.isfinite(op[1:]) & (amt[:-1] > 0) & (amt[1:] > 0)
    r_o2o[:-1] = np.where(ok, op[1:] / op[:-1] - 1.0, np.nan)
    r_o2o[-1] = 0.0
    ew = np.nanmean(r_o2o, axis=1)

    return DiagMarketData(
        dates=dates,
        date_to_idx=date_to_idx,
        symbols=syms,
        sid=sid,
        prepared=(dates, sid, a),
        adj_open=op,
        adj_close=cl,
        open30=np.zeros((T, S), dtype=np.float32),
        size_group=np.zeros((T, S), dtype=np.int8),
        is_bse=np.zeros(S, dtype=bool),
        board_code=np.zeros(S, dtype=np.int8),
        st_proxy=np.zeros((T, S), dtype=bool),
        ret1=np.zeros((T, S), dtype=np.float64),
        ret5=np.zeros((T, S), dtype=np.float64),
        valid_label5=np.ones((T, S), dtype=bool),
        hold_exec5=np.zeros((T, S), dtype=np.float64),
        r_o2o_1d=r_o2o,
        ew_univ_o2o_full=ew,
        ew_univ_o2o_exbse=ew,
        ew_univ_c2c_full=ew,
        ew_univ_c2c_exbse=ew,
        r_bse_c2c=np.zeros(T, dtype=np.float64),
        r_bse_o2o=np.zeros(T, dtype=np.float64),
        csi1000_c2c=np.zeros(T, dtype=np.float64),
        sg0_daily_ew=np.zeros(T, dtype=np.float64),
    )


def test_cohort_book_arithmetic() -> None:
    m = _make_synthetic_market()

    # 1. Pure single-stock clean +2%/day compounding with H=1 (every day invests in stock 0)
    sig_clean = {i: np.array([0, 1, 2], dtype=np.int32) for i in range(0, 11)}
    res = run_jt_cohort_book(m, sig_clean, h=1, rank_slice=(0, 1), mode="unconditional_exit", first_idx=0)
    # Day 0 is cash (0%), days 1..10 earn exact +2%/day, day 11 open->close is 0%
    assert abs(res["r_raw"][0]) < 1e-12
    assert np.allclose(res["r_raw"][1:11], 0.02, atol=1e-12)
    assert abs(np.prod(1.0 + res["r_raw"]) - res["terminal_nav"]) < 1e-12

    # 2. Halt carry without interpolation: enter stock 1 at day 1 (open=10), halts day 4 (carry=10),
    # resumes day 5 at 12 (+20% realized on resumption day!), exits day 6
    sig_halt = {0: np.array([1], dtype=np.int32)}
    res_h = run_jt_cohort_book(m, sig_halt, h=5, rank_slice=(0, 1), mode="unconditional_exit", first_idx=0)
    # Sleeve 0 holds 1/5 of capital in stock 1 -> portfolio gains (1/5)*20% = +4% on day 4->5 resumption!
    assert abs(res_h["r_raw"][3]) < 1e-12  # Day 3->4 halt day carried flat (no interpolation)
    assert abs(res_h["r_raw"][4] - 0.04) < 1e-12  # Day 4->5 resumption gap realized in full
    assert abs(res_h["terminal_nav"] - 1.04) < 1e-12

    # 3. Buy-block drop vs backfill on day 1 (stock 2 opens at +10% limit -> blocked)
    sig_blk = {0: np.array([2, 0], dtype=np.int32)}
    res_drop = run_jt_cohort_book(m, sig_blk, h=1, rank_slice=(0, 1), mode="unconditional_exit", first_idx=0)
    res_bf = run_jt_cohort_book(m, sig_blk, h=1, rank_slice=(0, 1), mode="unconditional_backfill", first_idx=0)
    assert res_drop["block_counts"]["limit_10_20_30pct"] == 1
    assert abs(res_drop["r_raw"][1]) < 1e-12         # Dropped slot sits in cash
    assert abs(res_bf["r_raw"][1] - 0.02) < 1e-12    # Backfilled to stock 0 (+2%)

    # 4. One-price limit-down sell block on day 6 (stock 2 entered day 2 at 10, due day 6 at 9 one-price -> blocked -> exits day 7 at 8)
    sig_sblk = {1: np.array([2], dtype=np.int32)}
    res_sb = run_jt_cohort_book(m, sig_sblk, h=4, rank_slice=(0, 1), mode="unconditional_exit", first_idx=1)
    assert res_sb["sell_block_retries"] == 1
    # 1/4 of capital lost 20% (10 -> 8) => terminal NAV = 1 - 0.05 = 0.95
    assert abs(res_sb["terminal_nav"] - 0.95) < 1e-12


def test_shapley_holm_and_compounding_bridge() -> None:
    rng = np.random.default_rng(42)
    R_day = rng.normal(0.0, 10.0, size=(32, 300))
    W = shapley_matrix_weights(5)
    daily_phi = W @ R_day
    mean_phi_linear = daily_phi.mean(axis=1)

    payoffs = {tuple((b >> j) & 1 for j in range(5)): float(R_day[b].mean()) for b in range(32)}
    mean_phi_direct = shapley_values_5(payoffs)

    assert np.allclose(mean_phi_linear, mean_phi_direct, atol=1e-12)
    assert abs(mean_phi_direct.sum() - (payoffs[(0, 0, 0, 0, 0)] - payoffs[(1, 1, 1, 1, 1)])) < 1e-12

    # Holm adjustment
    adj = holm_adjust([0.01, 0.04, 0.20])
    assert np.allclose(adj, [0.03, 0.08, 0.20], atol=1e-12)

    # Compounding bridge exactness
    r = rng.normal(0.0005, 0.02, size=720)
    br = compounding_bridge(r)
    perf = performance(r)
    assert abs(br["cagr"] - perf["annual_return"]) < 1e-12
    assert abs((br["arith_ann"] - br["vol_drag_half_var_ann"] + br["higher_order_log_ann"] + br["exp_convexity_ann"]) - br["cagr"]) < 1e-12


def test_reconciliation_step5d_step6_and_cagr_bridge() -> None:
    """Verify Step 5d == cost-free V0/V4, Step 6 == actual V0/V4 net (< 0.5 bp/day residual),
    and CAGR bridge reproduces headline CAGRs within < 0.1 pp (Full and ex-2024-09..11).
    """
    panel = load_truncated_panel(start_date=dt.date(2021, 11, 1), max_date=MAX_ALLOWED_DATE)
    pred = load_explicit_predictions().select("date", "symbol", "prediction")
    m = build_diag_market_data(panel, work_start=dt.date(2021, 11, 1), max_date=MAX_ALLOWED_DATE)

    ed = pd.read_parquet(E_DAILY_PATH)
    ed["date"] = pd.to_datetime(ed["date"])
    assert ed["date"].max() <= pd.Timestamp(MAX_ALLOWED_DATE)

    for vname, h in (("V0", 5), ("V4", 10)):
        # Step 5d (cost-free) vs e_daily gross
        pol_5d = make_policy(h=h, structure="single", buffer=True, lots=True, costfree=True)
        d5d, _, _ = run_ledger(None, pred, pol_5d, prepared=m.prepared, record=False, max_allowed_date=MAX_ALLOWED_DATE)
        ref_g = ed[(ed["variant"] == vname) & (ed["basis"] == "gross")].sort_values("date").reset_index(drop=True)
        assert len(d5d) == len(ref_g)
        assert float((d5d["nav"].to_numpy() - ref_g["nav"].to_numpy()).max()) < 1e-6

        # Step 6 (net) vs e_daily net
        pol_6 = make_policy(h=h, structure="single", buffer=True, lots=True, costfree=False)
        d6, _, _ = run_ledger(None, pred, pol_6, prepared=m.prepared, record=False, max_allowed_date=MAX_ALLOWED_DATE)
        ref_n = ed[(ed["variant"] == vname) & (ed["basis"] == "net")].sort_values("date").reset_index(drop=True)
        assert float(np.max(np.abs(d6["nav"].to_numpy() - ref_n["nav"].to_numpy()))) < 1e-6

        # Open-to-open vs close-to-close arithmetic reconciliation residual < 0.5 bp/day
        r6_o2o = ledger_o2o_returns(d6)
        r6_c2c = d6["return_"].to_numpy(dtype=np.float64)
        masks = get_lens_masks(pd.DatetimeIndex(d6["date"]))
        for sp_k in ("full", "ex_2024_09_11"):
            mk = masks[sp_k]
            resid_bp = abs(float(np.mean(r6_c2c[mk]) - np.mean(r6_o2o[mk])) * 1e4)
            assert resid_bp < 0.5, f"{vname} {sp_k} reconciliation residual {resid_bp:.3f} bp/d >= 0.5"

        # CAGR bridge < 0.1 pp vs reference headline CAGRs
        br_full = compounding_bridge(r6_c2c)
        br_exep = compounding_bridge(r6_c2c[masks["ex_2024_09_11"]])
        assert abs(br_full["cagr"] - REF_CAGR[vname]["full"]) * 100.0 < 0.1
        assert abs(br_exep["cagr"] - REF_CAGR[vname]["ex_ep"]) * 100.0 < 0.1
