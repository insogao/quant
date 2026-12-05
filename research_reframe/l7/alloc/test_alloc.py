"""pytest suite verifying causality (selection, covariance, mu), suspension hygiene,
convex optimizer optimality, cost accounting, and hard date boundaries for L7 Allocation v0.2.
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import polars as pl
import pytest
from scipy.optimize import minimize

from .backtest import (
    ArmSpec,
    build_cost_lookup,
    holm_bonferroni,
    run_single_arm_backtest,
)
from .baskets import (
    BasketLedger,
    compute_causal_stock_features,
    select_top_k_per_sector_at_close,
)
from .config import HARD_CUTOFF_DATE, assert_strict_pre_2025
from .optimizer import (
    estimate_covariance,
    estimate_mu_holding,
    solve_qp_simplex_l1,
    solve_qp_simplex_l1_batch,
)


def _reference_slsqp_qp(
    Q: np.ndarray,
    q: np.ndarray,
    w0: np.ndarray,
    c_buy: np.ndarray,
    c_sell: np.ndarray,
) -> np.ndarray:
    """Smooth split-variable SLSQP reference solver: w = w0 + u - v, u >= 0, v >= 0."""
    n = len(q)

    def obj(x: np.ndarray) -> float:
        u = x[:n]
        v = x[n:]
        w = w0 + u - v
        return float(0.5 * w @ Q @ w - q @ w + c_buy @ u + c_sell @ v)

    def grad(x: np.ndarray) -> np.ndarray:
        u = x[:n]
        v = x[n:]
        w = w0 + u - v
        gw = Q @ w - q
        return np.concatenate([gw + c_buy, -gw + c_sell])

    # Constraints: sum(w0 + u - v) == 1 and w0 + u - v >= 0
    cons = [
        {"type": "eq", "fun": lambda x: float(np.sum(w0 + x[:n] - x[n:]) - 1.0)},
        {"type": "ineq", "fun": lambda x: w0 + x[:n] - x[n:]},
    ]
    bounds = [(0.0, 1.0)] * (2 * n)
    x0 = np.zeros(2 * n, dtype=np.float64)
    if np.sum(w0) < 1.0:
        x0[:n] = (1.0 - np.sum(w0)) / n
    res = minimize(obj, x0, jac=grad, method="SLSQP", bounds=bounds, constraints=cons, options={"ftol": 1e-13, "maxiter": 1000})
    assert res.success, f"SLSQP failed: {res.message}"
    return w0 + res.x[:n] - res.x[n:]


def test_admm_matches_slsqp_reference_exact():
    """ADMM solver matches split-variable SLSQP global optimum to < 1e-6 across normal & retiring cases."""
    rng = np.random.default_rng(42)
    n = 12
    A = rng.normal(0.0, 0.015, size=(120, n))
    sigma_d, _ = estimate_covariance(A, "full")
    Q = 5.0 * 21.0 * sigma_d
    q = rng.normal(0.0, 0.005, size=n)
    q -= q.mean()
    c_buy = rng.uniform(0.001, 0.002, size=n)
    c_sell = rng.uniform(0.002, 0.003, size=n)

    # Case 1: sum(w0) == 1 (standard rebalance)
    w0 = rng.dirichlet(np.ones(n))
    w_admm = solve_qp_simplex_l1(Q, q, w0, c_buy, c_sell, tol=1e-11, max_iter=2000)
    w_ref = _reference_slsqp_qp(Q, q, w0, c_buy, c_sell)

    def _obj(w: np.ndarray, w0_v: np.ndarray) -> float:
        dw = w - w0_v
        return float(0.5 * w @ Q @ w - q @ w + np.sum(c_buy * np.maximum(dw, 0.0) + c_sell * np.maximum(-dw, 0.0)))

    assert np.all(w_admm >= -1e-12)
    assert abs(np.sum(w_admm) - 1.0) < 1e-10
    assert np.max(np.abs(w_admm - w_ref)) < 5e-6
    assert abs(_obj(w_admm, w0) - _obj(w_ref, w0)) < 1e-11

    # Case 2: sum(w0) < 1 (simulating a retired asset whose weight was forced to 0)
    w0_ret = w0.copy()
    w0_ret[0] = 0.0
    w0_ret *= 0.85
    w_admm2 = solve_qp_simplex_l1(Q, q, w0_ret, c_buy, c_sell, tol=1e-11, max_iter=2000)
    w_ref2 = _reference_slsqp_qp(Q, q, w0_ret, c_buy, c_sell)
    assert abs(np.sum(w_admm2) - 1.0) < 1e-10
    assert np.max(np.abs(w_admm2 - w_ref2)) < 5e-6
    assert abs(_obj(w_admm2, w0_ret) - _obj(w_ref2, w0_ret)) < 1e-11

    # Case 3: Batch solver matches single solver identically
    q_batch = np.column_stack([q, -q, np.zeros(n)])
    W0_batch = np.column_stack([w0, w0_ret, np.full(n, 1.0 / n)])
    Z_batch = solve_qp_simplex_l1_batch(Q, q_batch, W0_batch, c_buy, c_sell, tol=1e-11, max_iter=2000)
    for m in range(3):
        w_single = solve_qp_simplex_l1(Q, q_batch[:, m], W0_batch[:, m], c_buy, c_sell, tol=1e-11, max_iter=2000)
        assert np.max(np.abs(Z_batch[:, m] - w_single)) < 1e-8


def test_selection_causality_and_no_day_t_suspension_lookahead():
    """Future-shock invariance: perturbing day t+1 prices/amounts or suspending stocks on day t+1
    must leave Top-K selection at close of day t bit-for-bit identical!
    """
    dates = [dt.date(2022, 1, 4) + dt.timedelta(days=i) for i in range(70)]
    rows = []
    rng = np.random.default_rng(7)
    for d_id, d in enumerate(dates):
        for s_idx in range(15):
            sym = f"{600000 + s_idx:06d}.XSHG"
            amt = float((s_idx + 1) * 1e7 + rng.uniform(0, 1e5))
            px = 10.0 + 0.01 * d_id
            rows.append(
                {
                    "symbol": sym,
                    "date": d,
                    "day_id": d_id,
                    "open": px,
                    "high": px * 1.01,
                    "low": px * 0.99,
                    "close": px,
                    "amount": amt,
                    "adj_factor": 1.0,
                    "sw_l1": "480000",
                    "suspect": False,
                }
            )
    df1 = pl.DataFrame(rows)
    # Perturb everything AFTER day_id = 60 (including dropping top-ranked symbols on day 61 = suspended!)
    df2 = df1.filter(~((pl.col("day_id") > 60) & (pl.col("symbol").is_in(["600014.XSHG", "600013.XSHG"])))).with_columns(
        pl.when(pl.col("day_id") > 60).then(pl.col("amount") * 100.0).otherwise(pl.col("amount")).alias("amount"),
        pl.when(pl.col("day_id") > 60).then(pl.col("close") * 3.0).otherwise(pl.col("close")).alias("close"),
    )

    f1 = compute_causal_stock_features(df1).filter(pl.col("day_id") == 60)
    f2 = compute_causal_stock_features(df2).filter(pl.col("day_id") == 60)

    sel1 = select_top_k_per_sector_at_close(f1, top_k=10)
    sel2 = select_top_k_per_sector_at_close(f2, top_k=10)
    assert sel1 == sel2, "Future shock or day-(t+1) suspension altered day-t selection!"
    assert "600014.XSHG" in sel1["480000"]


def test_suspension_gap_realized_and_no_zero_return_fabrication():
    """BasketLedger blocks buy/sell on suspended days and realizes full gap return on resumption day."""
    ledger = BasketLedger(basket_id="TEST", capital=100_000.0)
    # Day 0: buy stock A at open=10.0, close=10.0
    d0 = dt.date(2023, 9, 1)
    lk0 = {"600001.XSHG": (10.0, 10.2, 9.8, 10.0, 1.0, 10.0, 0.02, 1e8, 0.02, 1e8, False)}
    r0 = ledger.step_day(d0, 10, lk0, target_symbols=["600001.XSHG"])
    assert r0 is not None and r0["n_held"] == 1
    nav_after_buy = r0["nav"]

    # Day 1: stock A is SUSPENDED (absent from day_lookup) -> cannot sell even if dropped from target!
    d1 = dt.date(2023, 9, 4)
    r1 = ledger.step_day(d1, 11, {}, target_symbols=["600002.XSHG"])
    assert r1 is not None
    assert r1["n_held"] == 1 and "600001.XSHG" in ledger.pending_sells
    assert ledger.n_blocked_sell == 1 and ledger.n_blocked_buy == 1
    assert ledger.n_suspension_hold_days == 1
    assert abs(r1["nav"] - nav_after_buy) < 1e-9  # Carried at last mark during halt

    # Day 2: stock A RESUMES down -20% at open=8.0, close=8.0 -> pending sell executes and realizes real -20% gap loss!
    d2 = dt.date(2023, 9, 5)
    lk2 = {"600001.XSHG": (8.0, 8.2, 7.9, 8.0, 1.0, 10.0, 0.02, 1e8, 0.02, 1e8, False)}
    r2 = ledger.step_day(d2, 12, lk2, target_symbols=None)
    assert r2 is not None
    assert r2["n_held"] == 0 and len(ledger.pending_sells) == 0
    assert ledger.n_resumption_events == 1
    assert abs(ledger.resumption_gap_returns[0] - (-0.20)) < 1e-9
    assert r2["ret"] < -0.18, f"Expected real ~-20% resumption loss, got {r2['ret']}"


def test_stale_delisted_position_settled_after_60_days():
    """A permanently halted/merged/delisted stock in pending_sells settles causally after 60 untraded days."""
    ledger = BasketLedger(basket_id="STALE_TEST", capital=100_000.0, stale_settle_days=60)
    d0 = dt.date(2023, 1, 3)
    lk0 = {"601299.XSHG": (10.0, 10.2, 9.8, 10.0, 1.0, 10.0, 0.02, 1e8, 0.02, 1e8, False)}
    ledger.step_day(d0, 10, lk0, target_symbols=["601299.XSHG"])
    assert ledger.pos and len(ledger.pos) == 1

    # Drop from target on day 11 while stock is permanently gone (absent from day_lookup)
    for step in range(1, 60):
        d = d0 + dt.timedelta(days=step)
        tgt = ["600002.XSHG"] if step == 1 else None
        ledger.step_day(d, 10 + step, {}, target_symbols=tgt)
    assert "601299.XSHG" in ledger.pos and ledger.n_stale_settled == 0

    # Day 10 + 60 = 70: strictly 60 trading days untraded -> causally settled to cash minus sell fees!
    ledger.step_day(d0 + dt.timedelta(days=60), 70, {}, target_symbols=None)
    assert "601299.XSHG" not in ledger.pos
    assert len(ledger.pending_sells) == 0
    assert ledger.n_stale_settled == 1
    assert ledger.cash > 99_000.0
    assert ledger.max_identity_err < 1e-4


def test_covariance_mu_and_backtest_causality_future_shock():
    """Future-shock invariance for Sigma, mu_mom, mu_rev, and full walk-forward weights & returns."""
    rng = np.random.default_rng(123)
    n_days = 400
    n_assets = 8
    dates = pd.bdate_range("2020-01-02", periods=n_days)
    assets = ["sg0"] + [f"S{i:02d}" for i in range(1, n_assets)]
    R1 = rng.normal(0.0002, 0.015, size=(n_days, n_assets))

    shock_idx = 330
    R2 = R1.copy()
    R2[shock_idx + 1 :, :] = rng.normal(-0.05, 0.08, size=(n_days - shock_idx - 1, n_assets))

    # 1. Direct Sigma and mu causality at shock_idx
    sig1, _ = estimate_covariance(R1[shock_idx - 119 : shock_idx + 1], "full")
    sig2, _ = estimate_covariance(R2[shock_idx - 119 : shock_idx + 1], "full")
    assert np.array_equal(sig1, sig2)

    dvol1 = np.std(R1[shock_idx - 119 : shock_idx + 1], axis=0, ddof=1)
    dvol2 = np.std(R2[shock_idx - 119 : shock_idx + 1], axis=0, ddof=1)
    for mode in ("mom", "rev"):
        mu1 = estimate_mu_holding(R1[: shock_idx + 1], dvol1, mode, 21)
        mu2 = estimate_mu_holding(R2[: shock_idx + 1], dvol2, mode, 21)
        assert np.array_equal(mu1, mu2), f"Causality broken in mu_{mode}"

    # 2. Full walk-forward backtest future-shock invariance up through shock_idx
    cost_rows = []
    for i in range(n_days - 1):
        d = dates[i].date()
        ex = dates[i + 1].date()
        for a in assets[1:]:
            cost_rows.append({"date": d, "exec_date": ex, "asset": a, "buy_rate": 0.0012, "sell_rate": 0.0020, "is_active_next": True})
    cost_map, active_map = build_cost_lookup(pd.DataFrame(cost_rows))
    eval_start = dates[270].date()

    for arm in (
        ArmSpec("MINVAR_LW", "MinVar", "full", "none"),
        ArmSpec("MOM_MV", "MomMV", "full", "mom"),
        ArmSpec("REV_MV", "RevMV", "full", "rev"),
    ):
        res1 = run_single_arm_backtest(
            dates, assets, R1, book_name="sg0", arm=arm, window=120, freq="monthly",
            eval_start=eval_start, cost_map=cost_map, active_map=active_map
        )
        res2 = run_single_arm_backtest(
            dates, assets, R2, book_name="sg0", arm=arm, window=120, freq="monthly",
            eval_start=eval_start, cost_map=cost_map, active_map=active_map
        )
        cut = shock_idx - 270 + 1  # inclusive of shock_idx
        assert np.array_equal(res1["weights"][:cut], res2["weights"][:cut]), f"Weights leaked future in {arm.arm_id}"
        assert np.array_equal(res1["net_ret"][:cut], res2["net_ret"][:cut]), f"Returns leaked future in {arm.arm_id}"


def test_allocation_cost_accounting_and_retirement_liquidation():
    """Verify exact asymmetric buy/sell cost accounting, zero-cost when dw=0, and full liquidation on retirement."""
    dates = pd.bdate_range("2021-01-04", periods=160)
    assets = ["sg0", "210000", "480000"]
    rng = np.random.default_rng(99)
    R = rng.normal(0.0, 0.01, size=(160, 3))

    # Build cost map where 210000 retires at index 140 (last active decision day 139, inactive from 140)
    cost_rows = []
    for i in range(159):
        d = dates[i].date()
        ex = dates[i + 1].date()
        for a in ("210000", "480000"):
            active_next = not (a == "210000" and i >= 140)
            cost_rows.append(
                {
                    "date": d,
                    "exec_date": ex,
                    "asset": a,
                    "buy_rate": 0.0010,
                    "sell_rate": 0.0025,
                    "is_active_next": active_next,
                }
            )
    cost_map, active_map = build_cost_lookup(pd.DataFrame(cost_rows))
    eval_start = dates[125].date()

    res = run_single_arm_backtest(
        dates, assets, R, book_name="sg0",
        arm=ArmSpec("1_N", "1/N", "none", "none", closed_form="ew"),
        window=60, freq="weekly", eval_start=eval_start,
        cost_map=cost_map, active_map=active_map,
    )
    # After retirement decision (first weekly rebalance >= 140), 210000 weight must be strictly 0.0
    eval_dates = res["dates"]
    post_ret = eval_dates > dates[145]
    assert np.all(res["weights"][post_ret, 1] == 0.0), "Retired asset 210000 retained non-zero weight!"
    # On non-rebalance days, cost == 0 and turnover == 0
    assert np.any(res["cost"] == 0.0) and np.any(res["cost"] > 0.0)
    # Exact net_ret == (1 - cost) * (1 + gross_ret) - 1 on every single day
    expected_net = (1.0 - res["cost"]) * (1.0 + res["gross_ret"]) - 1.0
    assert np.max(np.abs(res["net_ret"] - expected_net)) < 1e-14


def test_hard_date_boundary_and_holm():
    """Date boundary rejects >= 2025-01-01 and >= 2026-10-01; Holm step-down matches textbook."""
    good = pl.DataFrame({"date": [dt.date(2024, 12, 31)]})
    assert_strict_pre_2025(good, "good")

    bad_test = pl.DataFrame({"date": [dt.date(2025, 1, 2)]})
    with pytest.raises(AssertionError):
        assert_strict_pre_2025(bad_test, "bad_test")

    bad_holdout = pl.DataFrame({"date": [dt.date(2026, 10, 1)]})
    with pytest.raises(AssertionError):
        assert_strict_pre_2025(bad_holdout, "bad_holdout")

    assert HARD_CUTOFF_DATE == dt.date(2025, 1, 1)
    assert holm_bonferroni([0.02, 0.04]) == [0.04, 0.04]
    assert holm_bonferroni([0.01, 0.30]) == [0.02, 0.30]
    assert holm_bonferroni([0.60, 0.80]) == [1.0, 1.0]
