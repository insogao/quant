"""Unit tests for L7 INTRAT (I069 / E058).

Covers every required verification from `L7_INTRAT_SYNTHESIS_v0.2.md` & handoff spec:
1. UTC->CST conversion and end-labeled bar convention on one stock-day per era (SH pre-2018, SZ, SH 2019, 2022) + 2016 circuit breakers.
2. Lot rounding (100 shares on Main/ChiNext/BSE; >=200 shares with 1-share increment on STAR).
3. Limit-blocking on sell and restore, including consecutive limit-up (连板) carry + ex-dividend factor adjustment + strict-through limit buyback + vectorized statutory limit parity.
4. Fee arithmetic: primary 0.85‱ no-min commission, stamp duty schedule (2023-08-28 step), transfer fee 0.001%, tick spread & impact, plus secondary 5-RMB min at 2.5‱ & constant 0.05% stamp.
5. Poisoned-future invariance check for Model M (bit-identical predictions).
6. Hard date cap <= 2024-12-31 / <= 2021-12-31, explicit file allow-list (no 2025+), and zero hardcoded drive paths.
"""
from __future__ import annotations

import datetime as dt
import math
import re
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from research_reframe.common.exec_v2 import statutory_limit_price
from research_reframe.common.paths import quant_root
from research_reframe.l7.intrat.build_cache import (
    _add_vectorized_statutory_limits,
    explicit_minute_file_map,
)
from research_reframe.l7.intrat.rules import (
    COST_MIN5_2P5BP,
    COST_PRIMARY,
    COST_STAMP_5BP,
    DISCOVERY_MAX_DATE,
    MAX_INTRAT_DATE,
    assert_date_le,
    check_strict_limit_buyback_fill,
    check_zheng_t_restore_fillable,
    check_zheng_t_sell_fillable,
    compute_leg_fees,
    estimate_roundtrip_cost_rate,
    lot_round_t_shares,
    resolve_carry_buyback_sequence,
    utc_ms_to_cst_date_mod,
)
from research_reframe.l7.intrat.study_intrat import (
    compute_intrat_label_end_dates,
    verify_model_m_poisoned_future,
)

ROOT = quant_root()
HAS_MINUTE_FILES = (ROOT / "data_quark" / "minute" / "2015.parquet").exists() and (ROOT / "2022.parquet").exists()


def test_utc_to_cst_conversion_exact() -> None:
    """Verify UTC epoch-ms -> CST (UTC+8) date and minute-of-day conversion."""
    # 2019-06-03 10:00:00 CST == 2019-06-03 02:00:00 UTC
    ts_1000 = int(dt.datetime(2019, 6, 3, 2, 0, 0, tzinfo=dt.timezone.utc).timestamp() * 1000)
    d, mod = utc_ms_to_cst_date_mod(ts_1000)
    assert d == dt.date(2019, 6, 3)
    assert mod == 600  # 10 * 60

    # 2019-06-03 09:30:00 CST == 2019-06-03 01:30:00 UTC
    ts_0930 = int(dt.datetime(2019, 6, 3, 1, 30, 0, tzinfo=dt.timezone.utc).timestamp() * 1000)
    d0, mod0 = utc_ms_to_cst_date_mod(ts_0930)
    assert d0 == dt.date(2019, 6, 3) and mod0 == 570


@pytest.mark.skipif(not HAS_MINUTE_FILES, reason="Local raw minute parquets not present")
def test_bar_convention_one_stock_day_per_era_and_circuit_breakers() -> None:
    """Hand-checked stock-day per era: pre-2018 SH, SZ 2017, post-2018 SH 2019, 2022, plus 2016 halts."""
    cases = [
        ("SH_pre2018", ROOT / "data_quark" / "minute" / "2015.parquet", "600000.XSHG", dt.date(2015, 6, 1), False),
        ("SZ_2017", ROOT / "data_quark" / "minute" / "2017.parquet", "000001.XSHE", dt.date(2017, 6, 1), True),
        ("SH_post2018", ROOT / "data_quark" / "minute" / "2019.parquet", "600000.XSHG", dt.date(2019, 6, 3), True),
        ("SH_2022", ROOT / "2022.parquet", "600000.XSHG", dt.date(2022, 6, 1), True),
    ]
    for label, path, sym, d, has_close_auction in cases:
        lo = int((dt.datetime(d.year, d.month, d.day, tzinfo=dt.timezone.utc) - dt.timedelta(hours=8)).timestamp() * 1000)
        df = (
            pl.scan_parquet(path)
            .filter((pl.col("symbol") == sym) & (pl.col("ts") >= lo) & (pl.col("ts") < lo + 86400 * 1000))
            .with_columns(pl.from_epoch("ts", time_unit="ms").dt.offset_by("8h").alias("dt_cn"))
            .with_columns((pl.col("dt_cn").dt.hour().cast(pl.Int32) * 60 + pl.col("dt_cn").dt.minute().cast(pl.Int32)).alias("mod"))
            .sort("mod")
            .collect(engine="streaming")
        )
        assert 200 <= len(df) <= 241, f"{label}: unexpected bar count {len(df)}"
        assert int(df["mod"].min()) == 570, f"{label}: first bar should be 09:30 (570)"
        assert int(df["mod"].max()) == 900, f"{label}: last bar should be 15:00 (900)"
        assert df.filter((pl.col("mod") > 690) & (pl.col("mod") <= 780)).height == 0, f"{label}: lunch bars found"
        # 09:30 auction print has open == close
        b570 = df.filter(pl.col("mod") == 570)
        assert abs(float(b570["open"][0]) - float(b570["close"][0])) < 1e-6
        # Check closing auction silence at 14:58-14:59
        vol_898_899 = float(df.filter(pl.col("mod").is_in([898, 899]))["volume"].sum())
        if has_close_auction:
            assert vol_898_899 == 0.0, f"{label}: expected 0 volume in 14:58-14:59 closing auction lock"
        else:
            assert vol_898_899 > 0.0, f"{label}: pre-2018-08-20 SH should trade continuously in 14:58-14:59"

    # 2016 circuit-breaker halt dates (Opus M2): 2016-01-04 (halted 13:34) & 2016-01-07 (halted ~09:59)
    p2016 = ROOT / "data_quark" / "minute" / "2016.parquet"
    for d_cb in (dt.date(2016, 1, 4), dt.date(2016, 1, 7)):
        lo = int((dt.datetime(d_cb.year, d_cb.month, d_cb.day, tzinfo=dt.timezone.utc) - dt.timedelta(hours=8)).timestamp() * 1000)
        df_cb = (
            pl.scan_parquet(p2016)
            .filter((pl.col("symbol") == "600000.XSHG") & (pl.col("ts") >= lo) & (pl.col("ts") < lo + 86400 * 1000))
            .with_columns(pl.from_epoch("ts", time_unit="ms").dt.offset_by("8h").alias("dt_cn"))
            .with_columns((pl.col("dt_cn").dt.hour().cast(pl.Int32) * 60 + pl.col("dt_cn").dt.minute().cast(pl.Int32)).alias("mod"))
            .filter(pl.col("mod").is_between(891, 895))
            .collect(engine="streaming")
        )
        assert float(df_cb["volume"].sum()) == 0.0, f"Circuit-breaker day {d_cb} must have 0 volume in 14:51-14:55"


def test_lot_rounding_all_boards() -> None:
    """Verify legal lot rounding on Main/ChiNext/BSE (100-share lots) and STAR (>=200, 1-share increment)."""
    # Main / ChiNext / BSE
    for sym in ("600000.XSHG", "000001.XSHE", "300750.XSHE", "830799.XBSE"):
        assert lot_round_t_shares(500, 1.0, sym) == 500
        assert lot_round_t_shares(300, 0.5, sym) == 100
        assert lot_round_t_shares(100, 0.5, sym) == 0
        assert lot_round_t_shares(250, 1.0, sym) == 200
        assert lot_round_t_shares(0, 1.0, sym) == 0

    # STAR (688/689): >= 200 shares, 1-share increment above 200
    for sym in ("688001.XSHG", "689009.XSHG"):
        assert lot_round_t_shares(200, 1.0, sym) == 200
        assert lot_round_t_shares(257, 1.0, sym) == 257
        assert lot_round_t_shares(199, 1.0, sym) == 0
        assert lot_round_t_shares(350, 0.5, sym) == 0    # 175 < 200 -> cannot buy back
        assert lot_round_t_shares(450, 0.5, sym) == 225  # 225 >= 200 -> legal STAR increment


def test_limit_blocking_and_consecutive_lianban_carry_and_exdiv() -> None:
    """Verify sell/restore limit blocks, 3-day consecutive limit-up (连板) carry with factor split, and strict-through limit buyback."""
    d0 = dt.date(2021, 5, 10)
    # 1. Sell excluded if at limit-up at 10:00
    ok, why = check_zheng_t_sell_fillable(
        close_decision=11.00, window_vwap=10.95, window_vol=100_000, window_amt=1_095_000,
        window_min_close=10.90, limit_up_px=11.00, limit_down_px=9.00, notional=10_000,
        symbol="600000.XSHG", trade_date=d0,
    )
    assert not ok and why == "excluded_lu_at_decision"

    # 2. Sell blocked if 10:02-10:06 sits at limit-down
    ok, why = check_zheng_t_sell_fillable(
        close_decision=9.10, window_vwap=9.00, window_vol=100_000, window_amt=900_000,
        window_min_close=9.00, limit_up_px=11.00, limit_down_px=9.00, notional=10_000,
        symbol="600000.XSHG", trade_date=d0,
    )
    assert not ok and why == "blocked_sell_limit_down"

    # 3. Sell blocked if low liquidity (> 5% participation)
    ok, why = check_zheng_t_sell_fillable(
        close_decision=10.00, window_vwap=10.00, window_vol=500, window_amt=5_000,
        window_min_close=9.98, limit_up_px=11.00, limit_down_px=9.00, notional=10_000,
        symbol="600000.XSHG", trade_date=d0,
    )
    assert not ok and why == "blocked_low_window_liquidity"

    # 4. Restore blocked if any bar in 14:51-14:55 closes at limit-up
    ok, why = check_zheng_t_restore_fillable(
        window_vwap=10.98, window_vol=50_000, window_amt=549_000, window_max_close=11.00,
        limit_up_px=11.00, notional=10_000, symbol="600000.XSHG", trade_date=d0,
    )
    assert not ok and why == "blocked_restore_limit_up"

    # 5. Consecutive limit-up (连板) carry: d+1 limit-up blocked, d+2 limit-up blocked, d+3 ex-div 2:1 split opens tradable
    # Sell on d0 at ref=10.00, close=11.00 (limit-up), factor=1.0
    subseq = [
        # d+1: opens at +10% limit-up (12.10) -> BLOCKED!
        {"date": dt.date(2021, 5, 11), "open": 12.10, "close": 12.10, "amount": 5e6, "factor": 1.0, "reference_close": 11.00},
        # d+2: opens at +10% limit-up (13.31) -> BLOCKED!
        {"date": dt.date(2021, 5, 12), "open": 13.31, "close": 13.31, "amount": 5e6, "factor": 1.0, "reference_close": 12.10},
        # d+3: 2-for-1 split (factor=2.0, reference_close = 13.31 / 2 = 6.655), opens at 6.90 (< 7.32 limit-up) -> FILLS!
        {"date": dt.date(2021, 5, 13), "open": 6.90, "close": 6.80, "amount": 2e7, "factor": 2.0, "reference_close": 6.655},
    ]
    res = resolve_carry_buyback_sequence(symbol="600000.XSHG", sell_date=d0, sell_factor=1.0, subsequent_days=subseq)
    assert res["filled"] is True
    assert res["carry_days"] == 3
    assert res["n_blocked_days"] == 2
    assert res["fill_date"] == dt.date(2021, 5, 13)
    assert math.isclose(res["fill_px_adj_to_sell_day"], 6.90 * 2.0, rel_tol=1e-9)  # 13.80 -> full +38% overnight loss charged!

    # 6. Strict-through limit buyback (Opus m4): touch does NOT fill; strict 1-tick through fills
    filled_touch, _ = check_strict_limit_buyback_fill(10.00, 0.01, 9.90)
    assert not filled_touch
    filled_thru, px_fill = check_strict_limit_buyback_fill(10.00, 0.01, 9.89)
    assert filled_thru and math.isclose(px_fill, 9.90, abs_tol=1e-9)

    # 7. Vectorized statutory limit parity vs `common.exec_v2.statutory_limit_price`
    df_lim = pl.DataFrame(
        {
            "symbol": ["600000.XSHG", "600000.XSHG", "300750.XSHE", "300750.XSHE", "688001.XSHG", "688001.XSHG", "830799.XBSE"],
            "date": [
                dt.date(2021, 5, 10), dt.date(2021, 5, 10), dt.date(2020, 8, 21), dt.date(2020, 8, 24),
                dt.date(2021, 5, 10), dt.date(2021, 5, 10), dt.date(2022, 5, 10),
            ],
            "reference_close": [10.00, 10.00, 10.00, 10.00, 10.00, 10.00, 10.00],
            "st_proxy_prev": [False, True, False, False, False, False, False],
            "ipo_age_days": [500.0, 500.0, 500.0, 500.0, 500.0, 2.0, 100.0],
            "ipo_pre_2020": [True, True, True, True, True, False, False],
        }
    )
    out_lim = _add_vectorized_statutory_limits(df_lim)
    for row in out_lim.iter_rows(named=True):
        exp_u = statutory_limit_price(
            row["symbol"], row["date"], row["reference_close"], up=True,
            is_st=row["st_proxy_prev"], ipo_age_days=row["ipo_age_days"], ipo_pre_2020=row["ipo_pre_2020"],
        )
        exp_d = statutory_limit_price(
            row["symbol"], row["date"], row["reference_close"], up=False,
            is_st=row["st_proxy_prev"], ipo_age_days=row["ipo_age_days"], ipo_pre_2020=row["ipo_pre_2020"],
        )
        if exp_u is None:
            assert row["limit_up_px"] is None and row["limit_down_px"] is None
        else:
            assert math.isclose(row["limit_up_px"], exp_u, abs_tol=1e-4)
            assert math.isclose(row["limit_down_px"], exp_d, abs_tol=1e-4)


def test_fee_arithmetic_primary_and_secondary() -> None:
    """Verify exact fee arithmetic: 0.85‱ no-min commission, stamp duty step, transfer fee, spread, impact."""
    notional = 10_000.0
    sigma = 0.02
    amt = 20_000_000.0

    # Primary BUY (no stamp, 0.85‱ comm, NO 5-RMB min, 0.001% transfer, 5bp spread at 10 RMB)
    fb = compute_leg_fees(notional, 10.0, sigma, amt, sell=False, trade_date=dt.date(2023, 8, 25), cost_spec=COST_PRIMARY)
    assert math.isclose(fb["commission"], 0.85, abs_tol=1e-9)
    assert fb["minimum_premium"] == 0.0
    assert fb["stamp"] == 0.0
    assert math.isclose(fb["transfer"], 0.10, abs_tol=1e-9)
    assert math.isclose(fb["spread"], 5.00, abs_tol=1e-9)
    assert math.isclose(fb["impact"], notional * sigma * math.sqrt(notional / amt), rel_tol=1e-9)

    # Primary SELL pre-2023-08-28 -> 0.1% stamp (10 RMB)
    fs_pre = compute_leg_fees(notional, 10.0, sigma, amt, sell=True, trade_date=dt.date(2023, 8, 25), cost_spec=COST_PRIMARY)
    assert math.isclose(fs_pre["stamp"], 10.00, abs_tol=1e-9)
    assert fs_pre["minimum_premium"] == 0.0

    # Primary SELL on 2023-08-28 -> 0.05% stamp (5 RMB)
    fs_post = compute_leg_fees(notional, 10.0, sigma, amt, sell=True, trade_date=dt.date(2023, 8, 28), cost_spec=COST_PRIMARY)
    assert math.isclose(fs_post["stamp"], 5.00, abs_tol=1e-9)

    # Low-price tick half-spread (4 RMB stock -> 0.5 * 0.01 / 4.0 = 12.5 bp -> 12.50 RMB)
    f_low = compute_leg_fees(notional, 4.0, sigma, amt, sell=False, trade_date=dt.date(2023, 8, 28), cost_spec=COST_PRIMARY)
    assert math.isclose(f_low["spread"], 12.50, abs_tol=1e-9)

    # Secondary lens: 5-RMB min at 2.5‱
    f_m5 = compute_leg_fees(notional, 10.0, sigma, amt, sell=False, trade_date=dt.date(2023, 8, 28), cost_spec=COST_MIN5_2P5BP)
    assert math.isclose(f_m5["commission"], 2.50, abs_tol=1e-9)
    assert math.isclose(f_m5["minimum_premium"], 2.50, abs_tol=1e-9)  # total comm = 5.00 RMB

    # Secondary lens: constant 0.05% stamp in 2015
    f_s5 = compute_leg_fees(notional, 10.0, sigma, amt, sell=True, trade_date=dt.date(2015, 6, 1), cost_spec=COST_STAMP_5BP)
    assert math.isclose(f_s5["stamp"], 5.00, abs_tol=1e-9)

    # Round-trip rate consistency
    rt_rate = estimate_roundtrip_cost_rate(notional, 10.0, sigma, amt, dt.date(2023, 8, 25), COST_PRIMARY)
    assert math.isclose(rt_rate, (fb["total"] + fs_pre["total"]) / notional, rel_tol=1e-12)


def test_model_m_poisoned_future_invariance() -> None:
    """Poisoned-future invariance check for Model M: corrupting future/embargo rows leaves OOS predictions bit-identical."""
    rng = np.random.default_rng(123)
    # 60 business days in 2012 + 20 business days in 2013, 30 stocks/day = 2,400 rows
    d_2012 = [dt.date(2012, 10, 1) + dt.timedelta(days=k) for k in range(92) if (dt.date(2012, 10, 1) + dt.timedelta(days=k)).weekday() < 5]
    d_2013 = [dt.date(2013, 1, 2) + dt.timedelta(days=k) for k in range(30) if (dt.date(2013, 1, 2) + dt.timedelta(days=k)).weekday() < 5]
    all_d = d_2012 + d_2013
    dates = np.repeat(np.array(all_d, dtype="datetime64[D]"), 30)
    led = compute_intrat_label_end_dates(dates)
    X = rng.normal(0.0, 1.0, size=(len(dates), 12)).astype(np.float32)
    y = (0.01 * X[:, 0] + rng.normal(0.0, 0.02, size=len(dates))).astype(np.float32)
    train_mask = np.ones(len(dates), dtype=bool)

    res = verify_model_m_poisoned_future(
        dates, led, train_mask, X, y, dt.date(2013, 1, 1), dt.date(2013, 2, 1), n_jobs=2
    )
    assert res["bit_identical"] is True
    assert res["max_abs_diff"] == 0.0


def test_date_cap_explicit_allowlist_and_portability() -> None:
    """Hard date cap <= 2024-12-31, explicit allow-list (no 2025+), and zero hardcoded Windows paths."""
    assert_date_le(dt.date(2024, 12, 31), "ok_2024", cap=MAX_INTRAT_DATE)
    with pytest.raises(AssertionError, match="DATE CAP VIOLATION"):
        assert_date_le(dt.date(2025, 1, 2), "bad_2025", cap=MAX_INTRAT_DATE)
    with pytest.raises(AssertionError, match="DATE CAP VIOLATION"):
        assert_date_le(dt.date(2022, 1, 4), "bad_disc", cap=DISCOVERY_MAX_DATE)

    if HAS_MINUTE_FILES:
        fmap = explicit_minute_file_map(ROOT)
        assert sorted(fmap.keys()) == list(range(2011, 2025))
        for yr, p in fmap.items():
            assert str(yr) in p.name and "2025" not in p.name and "2026" not in p.name

    pkg = Path(__file__).parent
    for fname in ("rules.py", "build_cache.py", "study_intrat.py"):
        src = (pkg / fname).read_text(encoding="utf-8")
        assert re.search(r"[A-Za-z]:[/\\]", src) is None, f"Hardcoded Windows drive path found in {fname}!"


def test_placebo_block_sharding_bit_identical_and_aggregate_only(tmp_path: Path) -> None:
    """Verify INTRAT per-draw-index placebo sharding (`--placebo-block i/N`) and `--aggregate-only`
    produce bit-identical draws, MDE80, and verdicts to an unsharded run on a tiny synthetic case."""
    import json
    from research_reframe.l7.intrat.study_intrat import (
        SEED_PLACEBO,
        _save_placebo_block_ckpt,
        aggregate_intrat_from_checkpoints,
        build_intrat_verdicts_and_summary,
        merge_intrat_placebo_blocks,
        parse_placebo_block,
        placebo_block_draw_indices,
        run_matched_placebo,
    )

    # Tiny synthetic 12-day x 6-stock coupled market
    rng = np.random.default_rng(2026)
    syms = ["600000.XSHG", "600001.XSHG", "000001.XSHE", "000002.XSHE", "300001.XSHE", "688001.XSHG"]
    dates = [dt.date(2021, 5, 10) + dt.timedelta(days=k) for k in range(12)]
    base_nav = {d: 1_000_000.0 * (1.0 + 0.001 * k) for k, d in enumerate(dates)}
    base_cash = {d: 10_000.0 for d in dates}
    held_by_day = {d: [(s, 500, 2) for s in syms] for d in dates[1:]}
    mkt_by_day: dict[dt.date, dict[str, dict]] = {}
    for d in dates:
        mkt_by_day[d] = {}
        for j, s in enumerate(syms):
            p0 = 10.0 + float(rng.normal(0.0, 0.3))
            p1 = p0 * (1.0 + float(rng.normal(0.0, 0.01)))
            mkt_by_day[d][s] = {
                "official_open": p0, "close_daily": p1, "amount_daily": 5e7, "factor": 1.0,
                "reference_close": p0, "is_tradable": True, "vol20_prev": 0.02, "size_proxy_prev": 5e7,
                "st_proxy_prev": False, "ipo_age_days": 500.0, "ipo_pre_2020": True,
                "board_id": 2 if s.startswith("688") else (1 if s.startswith("300") else 0),
                "limit_up_px": round(p0 * 1.1, 2), "limit_down_px": round(p0 * 0.9, 2),
                "vol20_terc_prev": j % 3, "ret30_terc": j % 3,
                "close_1000": p0, "vwap_0931_1000": p0, "vwap_1002_1006": p0,
                "amt_1002_1006": 2e6, "vol_1002_1006": 2e5, "open_1002": p0,
                "min_close_1002_1006": p0 * 0.995, "max_close_1002_1006": p0 * 1.005,
                "vwap_1451_1455": p1, "amt_1451_1455": 2e6, "vol_1451_1455": 2e5, "open_1451": p1,
                "min_close_1451_1455": p1 * 0.995, "max_close_1451_1455": p1 * 1.005,
            }
    target_counts = {d: {(0, 0): 1, (1, 0): 1} for d in dates[1:]}
    n_draws = 12

    # 1. Unsharded run (0..11)
    unsh = run_matched_placebo(
        eval_dates=dates, base_nav_map=base_nav, base_cash_map=base_cash,
        held_by_day=held_by_day, mkt_by_day=mkt_by_day, base_exits_set=set(),
        target_counts_by_day=target_counts, match_mode="vol_board",
        n_draws=n_draws, seed=SEED_PLACEBO,
    )

    # 2. Sharded run across 3 blocks (0/3, 1/3, 2/3)
    sh_dir = tmp_path / "sharded_intrat"
    for spec in ("0/3", "1/3", "2/3"):
        bi, nb = parse_placebo_block(spec)
        idxs = placebo_block_draw_indices(n_draws, bi, nb)
        part = run_matched_placebo(
            eval_dates=dates, base_nav_map=base_nav, base_cash_map=base_cash,
            held_by_day=held_by_day, mkt_by_day=mkt_by_day, base_exits_set=set(),
            target_counts_by_day=target_counts, match_mode="vol_board",
            n_draws=n_draws, seed=SEED_PLACEBO, draw_indices=idxs,
        )
        for fam, mm in (("R_fade", "vol_board"), ("M_primary", "vol_board"), ("M_ret30_diag", "ret30")):
            p_ckpt = sh_dir / "_kaggle" / f"quant-e058-s{bi}" / "out" / "ckpts" / "placebo_blocks" / f"placebo_{fam}_b{bi}of{nb}.json"
            _save_placebo_block_ckpt(p_ckpt, fam, mm, SEED_PLACEBO, n_draws, part, block_meta=(bi, nb))

    merged = merge_intrat_placebo_blocks(sh_dir, "R_fade", "vol_board", n_draws)
    assert unsh["draws"] == merged["draws"]  # exact IEEE-754 bit-identity!
    assert unsh["mde80_pp"] == merged["mde80_pp"]
    assert unsh["mean_ann_dg_pp"] == merged["mean_ann_dg_pp"]
    assert unsh["sd_ann_dg_pp"] == merged["sd_ann_dg_pp"]
    assert unsh["q90_pp"] == merged["q90_pp"]
    assert unsh["q95_pp"] == merged["q95_pp"]

    # 3. `--aggregate-only` matches direct `build_intrat_verdicts_and_summary` bit-identically
    prim_stub = {
        "full": {"ann_dg_pp": 1.5, "hac_t": 2.2, "p_joint": 0.015},
        "ex_2015": {"ann_dg_pp": 1.3, "hac_t": 1.9, "p_joint": 0.03},
        "2019_2021": {"ann_dg_pp": 1.4, "hac_t": 1.8, "p_joint": 0.04},
        "delta_mdd_pp": -0.2,
        "stats": {
            "trades_per_day": 5.0, "hit_rate": 0.55, "mean_gross_bp": 25.0, "mean_net_bp": 5.0,
            "mean_cost_bp_rt": 20.0, "cost_share_of_gross": 0.8, "n_restore_failed": 1,
            "restore_fail_rate": 0.01, "restore_fail_net_rmb": -500.0, "lot_skip_rate": 0.02,
        },
    }
    rep_stub = {
        "full": {"ann_dg_pp": 0.8, "hac_t": 1.1},
        "ex_bse": {"full": {"ann_dg_pp": 0.8, "hac_t": 1.1}},
        "ex_ep": {"ann_dg_pp": 0.6, "hac_t": 0.9},
    }
    disc_core = {"primaries": {"R_fade": prim_stub, "M_primary": prim_stub}, "diagnostics": {}, "era_exchange": {}, "secondaries": {}, "secondary_rw_p": {}}
    rep_core = {"primaries": {"R_fade": rep_stub, "M_primary": rep_stub}, "diagnostics": {}}
    p_core = sh_dir / "_kaggle" / "quant-e058-s9" / "out" / "ckpts"
    p_core.mkdir(parents=True, exist_ok=True)
    (p_core / "eval_discovery_core.json").write_text(json.dumps(disc_core), encoding="utf-8")
    (p_core / "eval_replication.json").write_text(json.dumps(rep_core), encoding="utf-8")

    s_agg = aggregate_intrat_from_checkpoints(output_dir=sh_dir, boot_draws=100, placebo_draws=n_draws)
    disc_unsh = {**disc_core, "placebos": {"R_fade": unsh, "M_primary": unsh, "M_ret30_diag": {**unsh, "match_mode": "ret30"}}}
    s_ref = build_intrat_verdicts_and_summary(
        disc_res=disc_unsh, rep_res=rep_core, output_dir=tmp_path / "ref_intrat",
        boot_draws=100, placebo_draws=n_draws, elapsed_sec=0.0,
    )
    assert s_agg["verdicts"] == s_ref["verdicts"]
    assert s_agg["discovery"]["placebos"] == s_ref["discovery"]["placebos"]
    assert (sh_dir / "intrat_summary.json").exists()
    assert (sh_dir / "REPORT_INTRAT.md").exists()


def test_predictability_diagnostics_handles_null_yhat_and_r_pct() -> None:
    """Nulls in yhat_1000 or r_pct_30m must not crash Polars is_finite().to_numpy() boolean sum."""
    from research_reframe.l7.intrat.study_intrat import compute_predictability_diagnostics

    rng = np.random.default_rng(7)
    n = 120
    dates = [dt.date(2015, 6, 1) + dt.timedelta(days=i % 4) for i in range(n)]
    syms = [f"600{i:03d}.XSHG" for i in range(n)]
    yhat = [None if i % 5 == 0 else float(rng.normal(0.0, 0.01)) for i in range(n)]
    rpct = [None if i % 7 == 0 else float(rng.normal(0.0, 0.02)) for i in range(n)]
    y1000 = [float(rng.normal(0.0, 0.01)) for _ in range(n)]
    hbl = [int(i % 2) for i in range(n)]

    df_span = pl.DataFrame(
        {
            "date": dates,
            "symbol": syms,
            "eligible_prev": [True] * n,
            "is_tradable": [True] * n,
            "y_1000": y1000,
            "yhat_1000": pl.Series("yhat_1000", yhat, dtype=pl.Float64),
            "r_pct_30m": pl.Series("r_pct_30m", rpct, dtype=pl.Float64),
            "high_before_low_after_1000": hbl,
        }
    )
    held_df = pl.DataFrame({"date": dates[:80], "symbol": syms[:80]})
    diag = compute_predictability_diagnostics(df_span, held_df)
    assert "all_eligible" in diag and "held_only" in diag
    assert diag["all_eligible"]["hbl_auc_neg_yhat"] is not None
    assert diag["all_eligible"]["hbl_auc_r_pct30m"] is not None
    assert diag["held_only"]["hbl_auc_neg_yhat"] is not None
    assert diag["held_only"]["hbl_auc_r_pct30m"] is not None


def test_near_limit50_crn_sell_and_restore_deterministic_and_iso_date() -> None:
    """Verify near_limit50=True on both sell and restore uses ISO date + ExecV2Config().near_limit_seed deterministically."""
    from research_reframe.common.exec_v2 import ExecV2Config, near_limit_crn_u

    d0 = dt.date(2021, 5, 10)
    seed = int(ExecV2Config().near_limit_seed)
    sym = "600000.XSHG"

    # Near limit-down sell (ref=10.00, limit_down=9.00, vwap=9.05 is within near-limit band)
    exp_sell_blocked = near_limit_crn_u(d0.isoformat(), sym, "sell_T", seed) >= 0.5
    r_sell_1 = check_zheng_t_sell_fillable(
        close_decision=9.20, window_vwap=9.05, window_vol=100_000, window_amt=905_000,
        window_min_close=9.02, limit_up_px=11.00, limit_down_px=9.00, notional=10_000,
        symbol=sym, trade_date=d0, near_limit50=True, reference_close=10.00,
    )
    r_sell_2 = check_zheng_t_sell_fillable(
        close_decision=9.20, window_vwap=9.05, window_vol=100_000, window_amt=905_000,
        window_min_close=9.02, limit_up_px=11.00, limit_down_px=9.00, notional=10_000,
        symbol=sym, trade_date=d0, near_limit50=True, reference_close=10.00,
    )
    assert r_sell_1 == r_sell_2
    assert r_sell_1 == ((False, "blocked_sell_near_limit50") if exp_sell_blocked else (True, "ok"))

    # Near limit-up restore (ref=10.00, limit_up=11.00, vwap=10.95 is within near-limit band)
    exp_buy_blocked = near_limit_crn_u(d0.isoformat(), sym, "buy_T", seed) >= 0.5
    r_buy_1 = check_zheng_t_restore_fillable(
        window_vwap=10.95, window_vol=100_000, window_amt=1_095_000,
        window_max_close=10.98, limit_up_px=11.00, notional=10_000,
        symbol=sym, trade_date=d0, near_limit50=True, reference_close=10.00,
    )
    r_buy_2 = check_zheng_t_restore_fillable(
        window_vwap=10.95, window_vol=100_000, window_amt=1_095_000,
        window_max_close=10.98, limit_up_px=11.00, notional=10_000,
        symbol=sym, trade_date=d0, near_limit50=True, reference_close=10.00,
    )
    assert r_buy_1 == r_buy_2
    assert r_buy_1 == ((False, "blocked_restore_near_limit50") if exp_buy_blocked else (True, "ok"))



