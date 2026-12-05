"""Pytest unit and integration tests for decision_v3.py and L7 Module E.

Covers:
- Exposure reduction without forced sells (cash withholding)
- Exposure band trigger (> e_t + 0.20) & full drop to cash (e_t = 0) & invalid e_t guard
- 100/200-share lot rounding (Main board + STAR 688/689)
- 5 RMB minimum commission, tick half-spread, and stamp duty regime shift
- Opening-limit buy block & one-price lower-limit sell retry
- Exact V0 equivalence against decision_v2.py + p0_1_tick_cost.tick_engine()
- V1 (3N buffer), V2 (Gârleanu-Pedersen), V3 (cost-threshold swap), V4 (H10) mechanics
- Strict date boundary guard (rejects >= 2025-01-01)
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import polars as pl
import pytest

from research_reframe.decision_v2 import Policy as PolicyV2, prepare_market
from research_reframe.decision_v3 import (
    PolicyV3,
    compute_fees,
    load_tick_engine,
    run_ledger,
)
from research_reframe.l7.e.run_e import MAX_ALLOWED_DATE, derive_training_rank_slope


def _make_synthetic_panel(
    symbols: list[str],
    n_days: int = 25,
    start_date: dt.date = dt.date(2023, 8, 1),
    base_prices: dict[str, float] | None = None,
    price_overrides: dict[tuple[int, str], dict[str, float]] | None = None,
    factor_overrides: dict[tuple[int, str], float] | None = None,
) -> tuple[pl.DataFrame, list[dt.date]]:
    dates = [d.date() for d in pd.bdate_range(start_date, periods=n_days)]
    rows: list[dict] = []
    for s_idx, sym in enumerate(symbols):
        p0 = float(base_prices[sym]) if (base_prices and sym in base_prices) else float(10.0 + s_idx * 0.5)
        prev_c = p0
        for d_idx, d in enumerate(dates):
            op = prev_c
            hi = round(op * 1.01, 2)
            lo = round(op * 0.99, 2)
            cl = round(op * (1.0 + 0.001 * ((d_idx + s_idx) % 3 - 1)), 2)
            fac = float(factor_overrides.get((d_idx, sym), 1.0)) if factor_overrides else 1.0
            amt = 5e7
            sus = 0.0
            if price_overrides and (d_idx, sym) in price_overrides:
                ov = price_overrides[(d_idx, sym)]
                op = float(ov.get("open", op))
                hi = float(ov.get("high", hi))
                lo = float(ov.get("low", lo))
                cl = float(ov.get("close", cl))
                amt = float(ov.get("amount", amt))
                sus = float(ov.get("suspect_action", sus))
            rows.append(
                dict(
                    date=d,
                    symbol=sym,
                    day_id=d_idx,
                    open=op,
                    high=hi,
                    low=lo,
                    close=cl,
                    factor=fac,
                    vol20=0.02,
                    size_proxy=5e7,
                    amount=amt,
                    prev_close=prev_c,
                    suspect_action=sus,
                )
            )
            prev_c = cl
    return pl.DataFrame(rows), dates


def _make_predictions(
    dates: list[dt.date],
    symbols: list[str],
    score_fn,
) -> pl.DataFrame:
    rows = []
    for d_idx, d in enumerate(dates[:-1]):
        for s_idx, sym in enumerate(symbols):
            rows.append(dict(date=d, symbol=sym, prediction=float(score_fn(d_idx, s_idx, sym))))
    return pl.DataFrame(rows)


def test_min_fee_tick_spread_and_stamp_duty():
    # Small order (2,000 RMB): 2bp = 0.40 RMB -> minimum_premium = 4.60 RMB -> total commission = 5.00 RMB
    f_small = compute_fees(2000.0, sigma=0.02, amount=1e8, sell=False, date="2023-09-01", price=10.0, spread_mode="tick")
    assert abs(f_small["commission"] - 0.40) < 1e-12
    assert abs(f_small["minimum_premium"] - 4.60) < 1e-12
    assert abs(f_small["commission"] + f_small["minimum_premium"] - 5.0) < 1e-12
    assert f_small["stamp"] == 0.0
    # 10.0 RMB -> 0.5 * 0.01 / 10.0 = 5bp == 5bp floor
    assert abs(f_small["spread"] - 2000.0 * 0.0005) < 1e-12

    # Large order (50,000 RMB): 2bp = 10.0 RMB -> minimum_premium = 0.0
    f_large = compute_fees(50000.0, sigma=0.02, amount=1e8, sell=False, date="2023-09-01", price=20.0, spread_mode="tick")
    assert abs(f_large["commission"] - 10.0) < 1e-12
    assert f_large["minimum_premium"] == 0.0

    # Low-price stock (2.00 RMB): tick half-spread = max(5bp, 0.5*0.01/2.00) = 25bp
    f_lowpx = compute_fees(10000.0, sigma=0.02, amount=1e8, sell=False, date="2023-09-01", price=2.0, spread_mode="tick")
    assert abs(f_lowpx["spread"] - 10000.0 * 0.0025) < 1e-12

    # Stamp duty regime change: 10bp before 2023-08-28, 5bp on/after 2023-08-28
    f_pre = compute_fees(10000.0, sigma=0.02, amount=1e8, sell=True, date="2023-08-25", price=10.0, spread_mode="tick")
    f_post = compute_fees(10000.0, sigma=0.02, amount=1e8, sell=True, date="2023-08-28", price=10.0, spread_mode="tick")
    assert abs(f_pre["stamp"] - 10.0) < 1e-12
    assert abs(f_post["stamp"] - 5.0) < 1e-12


def test_lot_rounding_main_and_star():
    symbols = ["000001.XSHE", "688001.XSHG", "688002.XSHG"]
    prices = {
        "000001.XSHE": 12.0,  # 1 lot = 1,200 RMB
        "688001.XSHG": 20.0,  # STAR min 200 shares = 4,000 RMB
        "688002.XSHG": 15.0,  # STAR min 200 shares = 3,000 RMB
    }
    panel, dates = _make_synthetic_panel(symbols, n_days=8, base_prices=prices)
    pred = _make_predictions(dates, symbols, lambda d, s, sym: 10.0 - s)

    # Capital 10,500 across N=3 -> ~3,500 RMB/ticket:
    # - 000001.XSHE @ 12.0 -> 200 shares (2,400 RMB)
    # - 688001.XSHG @ 20.0 -> < 200 shares -> REJECTED (small_lot_buy_orders >= 1)
    # - 688002.XSHG @ 15.0 -> 200 shares (3,000 RMB)
    pol = PolicyV3(n=3, h=5, capital=10500.0, lots=True, buffer=False)
    _, trades, stats = run_ledger(panel, pred, pol, record=True)
    buys = trades[trades["event"] == "buy"]
    bought = dict(zip(buys["symbol"], buys["qty_adjusted"]))

    assert "000001.XSHE" in bought and abs(bought["000001.XSHE"] - 200.0) < 1e-9
    assert "688001.XSHG" not in bought
    assert "688002.XSHG" in bought and abs(bought["688002.XSHG"] - 200.0) < 1e-9
    assert stats["small_lot_buy_orders"] >= 1


def test_exposure_reduction_without_forced_sells():
    """Reducing e_t from 1.0 -> 0.75 on a review day uses cash withholding with zero forced trims."""
    symbols = [f"{i:06d}.XSHE" for i in range(1, 21)]
    panel, dates = _make_synthetic_panel(symbols, n_days=15, base_prices={s: 10.0 for s in symbols})

    # Days 0..4: top 5 are symbols[0..4]; Days 5+: rotate symbols[3..4] outside 2N=10 so 2 names exit naturally
    # (dropping invested share from ~1.0 to ~0.60, or rotate 1 name so invested share drops to ~0.80 <= 0.75+0.20)
    def score_fn(d_idx, s_idx, sym):
        if d_idx < 5:
            return 100.0 - s_idx
        # Push only s_idx == 4 outside rank 10 (buffer 2N=10) so 1 of 5 exits -> actual_exp ~0.80
        # 0.80 is in (0.75, 0.95]: NO forced trim, AND cash from selling s_idx==4 must NOT be reinvested!
        if s_idx == 4:
            return -10.0
        return 100.0 - s_idx if s_idx < 4 else 50.0 - s_idx

    pred = _make_predictions(dates, symbols, score_fn)
    exp_map = {pd.Timestamp(d): (1.0 if idx < 6 else 0.75) for idx, d in enumerate(dates)}

    pol = PolicyV3(n=5, h=5, buffer=True, buffer_mult=2.0, lots=True, capital=500_000.0, exposure_band=0.20)
    daily, _, stats = run_ledger(panel, pred, pol, record=True, exposure=exp_map)

    assert stats["forced_trims"] == 0, f"Expected 0 forced trims, got {stats['forced_trims']}"
    assert stats["cash_withheld_days"] >= 1
    # On review day index 6 (dates[6]): 1 sell, 0 buys (proceeds withheld in cash!), exposure ~0.80 <= 0.95
    day6 = daily[daily["date"] == pd.Timestamp(dates[6])].iloc[0]
    assert int(day6["sells"]) == 1
    assert int(day6["buys"]) == 0
    assert 0.75 <= float(day6["actual_exposure"]) <= 0.85


def test_exposure_band_trigger_and_cash_drop():
    """Exceeding e_t + 0.20 triggers forced trim down to <= e_t; e_t=0 liquidates to cash; invalid e raises."""
    symbols = [f"{i:06d}.XSHE" for i in range(1, 21)]
    panel, dates = _make_synthetic_panel(symbols, n_days=20, base_prices={s: 10.0 for s in symbols})
    pred = _make_predictions(dates, symbols, lambda d, s, sym: 100.0 - s)

    # Invalid exposure value rejected
    with pytest.raises(ValueError, match="allowed discrete set"):
        run_ledger(panel, pred, PolicyV3(n=5, h=5), exposure={dates[1]: 0.33})

    # Days 0..2: e=1.0 (full); Days 3..7: e=0.5 (non-review day 3 has actual=1.0 > 0.70 -> forced trim!);
    # Days 8..11: e=0.0 (actual~0.50 > 0.20 -> forced exit all to cash!);
    # Days 12..19: e=1.0 (ramp back up on review day without daily weight-rebalancing)
    exp_map = {}
    for idx, d in enumerate(dates):
        if idx < 3:
            exp_map[d] = 1.0
        elif idx < 8:
            exp_map[d] = 0.5
        elif idx < 12:
            exp_map[d] = 0.0
        else:
            exp_map[d] = 1.0

    pol = PolicyV3(n=10, h=5, buffer=True, buffer_mult=2.0, lots=True, capital=1_000_000.0, exposure_band=0.20)
    daily, _, stats = run_ledger(panel, pred, pol, record=True, exposure=exp_map)

    assert stats["forced_trims"] > 0
    # After day 3 forced trim to e=0.50: actual exposure <= 0.55 and stays steady on non-review days 4..5
    d3 = daily[daily["date"] == pd.Timestamp(dates[3])].iloc[0]
    assert int(d3["forced_trims"]) > 0
    assert float(d3["actual_exposure"]) <= 0.55
    d4 = daily[daily["date"] == pd.Timestamp(dates[4])].iloc[0]
    assert int(d4["buys"]) == 0 and int(d4["sells"]) == 0  # no daily weight rebalancing!

    # During e=0.0 block (days 8..11): exposure drops to 0.0 (all cash)
    cash_block = daily[(daily["date"] >= pd.Timestamp(dates[8])) & (daily["date"] <= pd.Timestamp(dates[11]))]
    assert float(cash_block["actual_exposure"].max()) == 0.0
    assert int(cash_block["positions"].max()) == 0

    # After returning to e=1.0 on review day 16: exposure recovers near 1.0
    assert float(daily.iloc[-1]["actual_exposure"]) >= 0.90


def test_opening_limit_buy_block_and_lower_limit_sell_retry():
    symbols = ["000001.XSHE", "000002.XSHE", "000003.XSHE", "000004.XSHE"]
    # Day 1: 000001 opens at +10% upper limit (10.0 -> 11.00) -> buy blocked!
    # Day 6 (review exit): 000002 opens at one-price -10% lower limit (10.50 -> 9.45) -> sell blocked, retried Day 7!
    overrides = {
        (1, "000001.XSHE"): {"open": 11.00, "high": 11.00, "low": 10.50, "close": 10.80},
        (6, "000002.XSHE"): {"open": 9.45, "high": 9.45, "low": 9.45, "close": 9.45},
    }
    panel, dates = _make_synthetic_panel(
        symbols,
        n_days=12,
        base_prices={"000001.XSHE": 10.0, "000002.XSHE": 10.5, "000003.XSHE": 11.0, "000004.XSHE": 11.5},
        price_overrides=overrides,
    )
    # Keep 000001 close at 10.00 on day 0 (so day 1 +10% limit = 11.00) and
    # keep 000002 flat at 10.50 on days 0..5 (so day 6 -10% limit = 9.45)
    panel = panel.with_columns(
        pl.when((pl.col("symbol") == "000001.XSHE") & (pl.col("day_id") == 0))
        .then(pl.lit(10.00))
        .when((pl.col("symbol") == "000002.XSHE") & (pl.col("day_id") <= 5))
        .then(pl.lit(10.50))
        .otherwise(pl.col("close"))
        .alias("close"),
        pl.when((pl.col("symbol") == "000001.XSHE") & (pl.col("day_id") == 1))
        .then(pl.lit(10.00))
        .when((pl.col("symbol") == "000002.XSHE") & (pl.col("day_id") == 6))
        .then(pl.lit(10.50))
        .otherwise(pl.col("prev_close"))
        .alias("prev_close"),
    )

    def score_fn(d_idx, s_idx, sym):
        if d_idx < 5:
            return 10.0 - s_idx  # top 2: 000001 (blocked), 000002 (bought)
        # Rotate 000002 to bottom so it tries to sell on day 6
        return {"000003.XSHE": 10.0, "000004.XSHE": 9.0, "000001.XSHE": 8.0, "000002.XSHE": 1.0}[sym]

    pred = _make_predictions(dates, symbols, score_fn)
    pol = PolicyV3(n=2, h=5, buffer=False, lots=True, block_opening_limit=True, sell_blocks=True, capital=200_000.0)
    _, trades, stats = run_ledger(panel, pred, pol, record=True)

    assert stats["blocked_buy"] >= 1
    assert stats["blocked_sell"] >= 1
    sells_2 = trades[(trades["event"] == "sell") & (trades["symbol"] == "000002.XSHE")]
    assert len(sells_2) == 1
    # Blocked on day 6, retried and sold on day 7!
    assert pd.Timestamp(sells_2.iloc[0]["date"]) == pd.Timestamp(dates[7])


def test_v0_exact_equivalence_against_v2_tick_engine():
    """V0 on decision_v3 must match decision_v2 + p0_1_tick_cost.tick_engine() to < 1e-12."""
    symbols = [f"{i:06d}.XSHE" for i in range(1, 21)] + ["688001.XSHG", "688002.XSHG"]
    base_px = {s: (2.2 if idx % 5 == 0 else 10.0 + idx) for idx, s in enumerate(symbols)}
    # Include a 2-for-1 split on day 8 for symbol 000002.XSHE
    fac_ov = {(d, "000002.XSHE"): 2.0 for d in range(8, 25)}
    panel, dates = _make_synthetic_panel(symbols, n_days=25, base_prices=base_px, factor_overrides=fac_ov)
    rng = np.random.default_rng(42)
    scores = rng.normal(0.0, 0.05, size=(len(dates) - 1, len(symbols)))
    pred = _make_predictions(dates, symbols, lambda d, s, sym: scores[d, s])

    prepared = prepare_market(panel)
    tick_mod = load_tick_engine()

    for costfree in (False, True):
        p_v2 = PolicyV2(
            n=6,
            h=5,
            structure="single",
            buffer=True,
            costfree=costfree,
            lots=True,
            block_opening_limit=True,
            capital=500_000.0,
        )
        p_v3 = PolicyV3(
            n=6,
            h=5,
            structure="single",
            buffer=True,
            buffer_mult=2.0,
            execution_mode="buffer",
            spread_mode="tick",
            costfree=costfree,
            lots=True,
            block_opening_limit=True,
            capital=500_000.0,
        )
        d2, t2, s2 = tick_mod.run_ledger(panel, pred, p_v2, prepared, record=True)
        d3, t3, s3 = run_ledger(panel, pred, p_v3, prepared=prepared, record=True)

        assert len(d2) == len(d3)
        assert np.allclose(d2["nav"].to_numpy(), d3["nav"].to_numpy(), rtol=1e-12, atol=1e-10)
        assert np.allclose(d2["cash"].to_numpy(), d3["cash"].to_numpy(), rtol=1e-12, atol=1e-10)
        assert np.allclose(d2["cost"].to_numpy(), d3["cost"].to_numpy(), rtol=1e-12, atol=1e-10)
        assert (d2["positions"].to_numpy() == d3["positions"].to_numpy()).all()
        assert int(s2["trades"]) == int(s3["trades"])
        assert len(t2) == len(t3)


def test_v1_v2_v3_v4_modes_and_strict_date_guard():
    symbols = [f"{i:06d}.XSHE" for i in range(1, 26)]
    panel, dates = _make_synthetic_panel(symbols, n_days=22, base_prices={s: 10.0 for s in symbols})

    # Days 0..4: top 4 are s0..s3; Days 5+: push s3 to rank 10 (inside 3N=12, outside 2N=8)
    # with small score gap (0.005) vs rank 1 (0.060 vs 0.055) -> V3 retains when slope=0.20 (hurdle ~0.022)
    def score_fn(d_idx, s_idx, sym):
        if d_idx < 5:
            return 0.060 - 0.0005 * s_idx
        # Ranks 1..3 are s0..s2 (0.0600..0.0596); ranks 4..9 are s4..s9 (0.0590..0.0570);
        # s3 sits at rank 10 (0.0568), cleanly outside 2N=8 and inside 3N=12!
        if s_idx == 3:
            return 0.0568
        if s_idx in (0, 1, 2):
            return 0.060 - 0.0002 * s_idx
        return 0.059 - 0.0004 * (s_idx - 4)

    pred = _make_predictions(dates, symbols, score_fn)
    prepared = prepare_market(panel)

    # V0 (2N=8) sells s3; V1 (3N=12) retains s3
    _, _, st_v0 = run_ledger(panel, pred, PolicyV3(n=4, h=5, buffer_mult=2.0, execution_mode="buffer"), prepared=prepared)
    _, _, st_v1 = run_ledger(panel, pred, PolicyV3(n=4, h=5, buffer_mult=3.0, execution_mode="buffer"), prepared=prepared)
    assert st_v1["buffer_retentions"] > st_v0["buffer_retentions"]

    # V2 (GP 0.3/day): adjusts partially each day, reaches full target exposure cleanly, closes accounting
    d_v2, _, st_v2 = run_ledger(panel, pred, PolicyV3(n=4, h=5, execution_mode="gp", gp_trade_rate=0.3), prepared=prepared)
    assert int(d_v2.iloc[1]["positions"]) == 1  # Day 1 ramps 0.3 * 4 -> 1 name (partial, not all 4 at once)
    assert float(d_v2.iloc[-1]["actual_exposure"]) >= 0.90  # Reaches full exposure cleanly without cash leak
    assert st_v2["max_cash_identity_error"] < 1e-6
    assert abs(st_v2["final_asset_pnl_identity_error"]) < 1e-5
    assert len(d_v2) > 0

    # V3 (cost threshold): small gap retained, huge gap swapped
    _, _, st_v3_retain = run_ledger(
        panel, pred, PolicyV3(n=4, h=5, execution_mode="cost_threshold", score_to_return_slope=0.20), prepared=prepared
    )
    assert st_v3_retain["cost_threshold_retentions"] > 0

    # V4 (H10): fewer trades than V0 (H5)
    _, _, st_v4 = run_ledger(panel, pred, PolicyV3(n=4, h=10, buffer_mult=2.0, execution_mode="buffer"), prepared=prepared)
    assert st_v4["trades"] <= st_v0["trades"]

    # Strict date boundary assertion: rejects >= 2025-01-01
    bad_panel, bad_dates = _make_synthetic_panel(symbols[:5], n_days=5, start_date=dt.date(2024, 12, 30))
    bad_pred = _make_predictions(bad_dates, symbols[:5], lambda d, s, sym: 1.0 - s)
    with pytest.raises(AssertionError, match="exceed max_allowed_date"):
        run_ledger(bad_panel, bad_pred, PolicyV3(n=2, h=5), max_allowed_date=MAX_ALLOWED_DATE)


def test_training_slope_strictly_pre_2022():
    """Verify training-period slope uses strictly <= 2021-12-31 with label_end embargo."""
    info = derive_training_rank_slope()
    assert info["date_max"] <= "2021-12-31"
    assert info["max_label_end_used"] <= info["max_day_id_2021"]
    assert 0.05 < info["beta_rank_mean"] < 0.50


def test_real_v0_matches_r0_within_tolerance():
    """Verify real 2022-2024 C1_POS V0 backtest matches L6 R0 to < 1e-6 (far tighter than 0.1 pp)."""
    from research_reframe.l7.e.run_e import R0_RETURNS_PATH, RESULTS_DIR

    e_ret_path = RESULTS_DIR / "e_returns.csv"
    if not e_ret_path.exists() or not R0_RETURNS_PATH.exists():
        pytest.skip("Module E or R0 result CSVs not present")
    e_ret = pd.read_csv(e_ret_path)
    r0_ret = pd.read_csv(R0_RETURNS_PATH)
    for basis, r0_basis in (("net", "net_tick"), ("gross", "gross")):
        for seg in ("ALL", "S2", "2022", "2023", "2024"):
            v0 = e_ret[(e_ret["variant"] == "V0") & (e_ret["basis"] == basis) & (e_ret["segment"] == seg)].iloc[0]
            r0 = r0_ret[
                (r0_ret["model"] == "C1")
                & (r0_ret["n"] == 50)
                & (r0_ret["valuation"] == "carry")
                & (r0_ret["cost_basis"] == r0_basis)
                & (r0_ret["segment"] == seg)
            ].iloc[0]
            assert abs(float(v0["annual_return"]) - float(r0["annual_return"])) < 1e-6
            assert abs(float(v0["max_drawdown"]) - float(r0["max_drawdown"])) < 1e-6
            assert abs(float(v0["sharpe"]) - float(r0["sharpe"])) < 1e-6

