"""Causality, execution mechanics, and accounting tests for L7 Idea I020."""
from __future__ import annotations

import datetime as dt
import math
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import polars as pl
import pytest

from ...dataset import OUT
from ...decision_v2 import prepare_market
from ...decision_v3 import PolicyV3, run_ledger as run_v3_ledger
from .minute_stats import (
    MAX_ALLOWED_DATE,
    aggregate_chunk_bars,
    check_tp_fill_bar_by_bar,
)
from .tp_ledger import PreparedTPContext, TPSpec, build_tp_context, run_tp_ledger
from .volatility import ESTIMATOR_KEYS, compute_all_volatility_matrices

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")


def _make_synthetic_panel(
    n_days: int = 80,
    symbols: list[str] | None = None,
    start_date: dt.date = dt.date(2022, 1, 4),
    seed: int = 42,
) -> pl.DataFrame:
    """Create a clean synthetic daily market panel strictly <= 2024-12-31."""
    rng = np.random.default_rng(seed)
    syms = symbols or ["000001.XSHE", "600000.XSHG", "300059.XSHE", "688001.XSHG", "830001.XBSE"]
    dates = [start_date + dt.timedelta(days=k) for k in range(n_days)]
    rows = []
    for sym in syms:
        px = 10.0
        prev_c = np.nan
        for d_idx, d in enumerate(dates):
            ret = float(rng.normal(0.0, 0.015))
            op = round(max(1.0, px * (1.0 + ret * 0.3)), 2)
            cl = round(max(1.0, op * (1.0 + ret * 0.7)), 2)
            hi = round(max(op, cl) * (1.0 + abs(float(rng.normal(0.0, 0.01)))), 2)
            lo = round(min(op, cl) * (1.0 - abs(float(rng.normal(0.0, 0.01)))), 2)
            lo = max(0.5, min(lo, op, cl))
            hi = max(hi, op, cl)
            rows.append(
                {
                    "date": d,
                    "symbol": sym,
                    "day_id": d_idx,
                    "open": float(op),
                    "high": float(hi),
                    "low": float(lo),
                    "close": float(cl),
                    "factor": 1.0,
                    "vol20": 0.02,
                    "size_proxy": 1e8,
                    "amount": 5e7,
                    "prev_close": float(prev_c) if math.isfinite(prev_c) else float(op),
                    "suspect_action": False,
                }
            )
            prev_c = cl
            px = cl
    return pl.DataFrame(rows)


def test_volatility_strict_causality_and_formulas() -> None:
    """Verify exact formulas, masking, min_samples, and strict causality (future shock invariance)."""
    panel = _make_synthetic_panel(n_days=90, symbols=["000001.XSHE", "600000.XSHG"], seed=7)
    _, _, arrays = prepare_market(panel)

    # Inject a suspect_action day and zero-amount day inside the window to test masking
    arrays["suspect_action"][30, 0] = 1.0
    arrays["amount"][35, 0] = 0.0

    vols_base = compute_all_volatility_matrices(arrays)
    assert set(vols_base.keys()) == set(ESTIMATOR_KEYS)

    # Hand-verify exact scalar formulas at t0 = 65 for symbol 0 across W=20 and W=60
    t0 = 65
    s = 0
    for w in (20, 60):
        idx = np.arange(t0 - w + 1, t0 + 1)
        valid = [
            t
            for t in idx
            if arrays["suspect_action"][t, s] == 0
            and arrays["amount"][t, s] > 0
            and arrays["high"][t, s] >= arrays["low"][t, s] > 0
        ]
        # Parkinson
        pk_terms = [
            (math.log(arrays["high"][t, s] / arrays["low"][t, s]) ** 2) / (4.0 * math.log(2.0))
            for t in valid
        ]
        pk_ref = math.sqrt(np.mean(pk_terms))
        assert abs(vols_base[f"parkinson_{w}"][t0, s] - pk_ref) < 1e-12

        # Garman-Klass
        gk_terms = [
            0.5 * (math.log(arrays["high"][t, s] / arrays["low"][t, s]) ** 2)
            - (2.0 * math.log(2.0) - 1.0) * (math.log(arrays["close"][t, s] / arrays["open"][t, s]) ** 2)
            for t in valid
        ]
        gk_ref = math.sqrt(max(0.0, float(np.mean(gk_terms))))
        assert abs(vols_base[f"gk_{w}"][t0, s] - gk_ref) < 1e-12

        # Rogers-Satchell
        rs_terms = [
            math.log(arrays["high"][t, s] / arrays["close"][t, s])
            * math.log(arrays["high"][t, s] / arrays["open"][t, s])
            + math.log(arrays["low"][t, s] / arrays["close"][t, s])
            * math.log(arrays["low"][t, s] / arrays["open"][t, s])
            for t in valid
        ]
        rs_ref = math.sqrt(max(0.0, float(np.mean(rs_terms))))
        assert abs(vols_base[f"rs_{w}"][t0, s] - rs_ref) < 1e-12

        # Close-to-close (valid adjacent pairs t-1 and t)
        valid_set = set(valid)
        cc_rets = []
        for t in idx:
            prev_ok = (
                t > 0
                and arrays["suspect_action"][t - 1, s] == 0
                and arrays["amount"][t - 1, s] > 0
                and arrays["high"][t - 1, s] >= arrays["low"][t - 1, s] > 0
            )
            if t in valid_set and prev_ok:
                r = math.log(
                    (arrays["close"][t, s] * arrays["factor"][t, s])
                    / (arrays["close"][t - 1, s] * arrays["factor"][t - 1, s])
                )
                cc_rets.append(r)
        cc_ref = float(np.std(cc_rets, ddof=1))
        assert abs(vols_base[f"cc_{w}"][t0, s] - cc_ref) < 1e-12

    # Future shock invariance: wildly mutate all days t > t0
    shocked = {k: v.copy() for k, v in arrays.items()}
    shocked["open"][t0 + 1 :, :] *= 5.0
    shocked["high"][t0 + 1 :, :] *= 9.0
    shocked["low"][t0 + 1 :, :] *= 0.2
    shocked["close"][t0 + 1 :, :] *= 3.0
    shocked["factor"][t0 + 1 :, :] *= 7.5
    shocked["suspect_action"][t0 + 1 :, :] = 1.0

    vols_shocked = compute_all_volatility_matrices(shocked)
    for key in ESTIMATOR_KEYS:
        a_base = vols_base[key][: t0 + 1, :]
        a_shk = vols_shocked[key][: t0 + 1, :]
        np.testing.assert_array_equal(a_base, a_shk)


def _slot1m_to_ts_ms(d: dt.date, slot_1m: int) -> int:
    mod = (570 + slot_1m) if slot_1m <= 120 else (781 + (slot_1m - 121))
    hh, mm = divmod(mod, 60)
    return int(dt.datetime(d.year, d.month, d.day, hh, mm, 0, tzinfo=SHANGHAI_TZ).timestamp() * 1000)


def test_bar_by_bar_vs_fast_threshold_equivalence() -> None:
    """Verify exact equivalence between chronological bar-by-bar simulation and fast sufficient stats."""
    rng = np.random.default_rng(123)
    base_date = dt.date(2023, 5, 10)
    rows = []
    # Build 60 synthetic symbol-days with missing bars, zero-volume spikes, lunch breaks, and end-of-day spikes
    sym_days = []
    for k in range(60):
        sym = f"000{k:03d}.XSHE"
        d = base_date + dt.timedelta(days=k % 5)
        sym_days.append((sym, d))
        # Randomly drop ~15% of 1m slots (never interpolate!)
        present_slots = sorted(rng.choice(241, size=int(rng.integers(150, 241)), replace=False).tolist())
        # Force edge cases on first 4 symbols
        if k == 0:
            # Zero-volume high spike at slot 50, normal prices elsewhere
            present_slots = list(range(241))
        elif k == 1:
            # Final bar of day (slot 240) spikes -> conservative yes, stress NO
            present_slots = list(range(241))
        elif k == 2:
            # Missing bar between two high bars (slot 10 and slot 12, slot 11 missing) -> stress NO on 1m
            present_slots = [s for s in range(241) if s != 11]
        elif k == 3:
            # Lunch boundary: slot 120 (11:30) and slot 121 (13:01) both high -> consecutive trading bars!
            present_slots = list(range(241))

        for sl in present_slots:
            hi = round(10.0 + float(rng.uniform(0.0, 0.40)), 2)
            vol = float(rng.choice([0.0, 100.0, 500.0], p=[0.1, 0.45, 0.45]))
            if k == 0 and sl == 50:
                hi, vol = 12.00, 0.0
            elif k == 0:
                hi, vol = 10.10, 200.0
            elif k == 1:
                hi, vol = (11.50, 300.0) if sl == 240 else (10.10, 200.0)
            elif k == 2:
                hi, vol = (11.50, 300.0) if sl in (10, 12) else (10.10, 200.0)
            elif k == 3:
                hi, vol = (11.50, 300.0) if sl in (120, 121) else (10.10, 200.0)
            rows.append(
                {
                    "ts": _slot1m_to_ts_ms(d, sl),
                    "symbol": sym,
                    "open": max(1.0, hi - 0.05),
                    "high": hi,
                    "low": max(1.0, hi - 0.10),
                    "volume": vol,
                }
            )

    raw_df = pl.DataFrame(rows)
    agg = aggregate_chunk_bars(raw_df)
    agg_map = {(r["symbol"], r["date"]): r for r in agg.iter_rows(named=True)}

    # Check explicit edge cases
    r0 = agg_map[("000000.XSHE", base_date)]
    assert r0["max_high_1m"] == pytest.approx(10.10)  # zero-vol 12.00 spike ignored
    assert r0["max_high_5m"] == pytest.approx(10.10)

    r1 = agg_map[("000001.XSHE", base_date + dt.timedelta(days=1))]
    assert r1["max_high_1m"] == pytest.approx(11.50)  # conservative can fill on final bar
    assert r1["stress_cap_1m"] == pytest.approx(10.09)  # final bar cannot trigger stress
    assert r1["stress_cap_5m"] == pytest.approx(10.09)

    r2 = agg_map[("000002.XSHE", base_date + dt.timedelta(days=2))]
    assert r2["max_high_1m"] == pytest.approx(11.50)
    # Missing slot 11 broke consecutiveness between slot 10 (11.50) and slot 12 (11.50);
    # slot 12 (11.50) -> slot 13 (10.10) gives min(11.49, 10.10) = 10.10 (strictly < 11.49).
    assert r2["stress_cap_1m"] == pytest.approx(10.10)

    r3 = agg_map[("000003.XSHE", base_date + dt.timedelta(days=3))]
    assert r3["stress_cap_1m"] == pytest.approx(11.49)  # slot 120 -> 121 consecutive trading bars
    assert r3["stress_cap_5m"] == pytest.approx(11.49)  # bucket 23 -> 24 consecutive

    # Exhaustive bar-by-bar equivalence check across all 60 symbol-days x 20 limit prices
    test_limits = [round(10.00 + 0.02 * m, 2) for m in range(25)] + [11.48, 11.49, 11.50]
    df_with_slots = raw_df.with_columns(
        pl.from_epoch("ts", time_unit="ms")
        .dt.replace_time_zone("UTC")
        .dt.convert_time_zone("Asia/Shanghai")
        .alias("dt")
    ).with_columns(
        pl.col("dt").dt.date().alias("date"),
        (pl.col("dt").dt.hour().cast(pl.Int32) * 60 + pl.col("dt").dt.minute().cast(pl.Int32)).alias("mod"),
    ).with_columns(
        pl.when(pl.col("mod") <= 690).then(pl.col("mod") - 570).otherwise(121 + (pl.col("mod") - 781)).alias("slot_1m"),
        pl.when(pl.col("mod") <= 575).then(0).when(pl.col("mod") <= 690).then((pl.col("mod") - 571) // 5).otherwise(24 + (pl.col("mod") - 781) // 5).alias("slot_5m"),
    )

    for (sym, d), g in df_with_slots.group_by(["symbol", "date"]):
        g1 = g.sort("slot_1m")
        sl1 = g1["slot_1m"].to_numpy()
        hi1 = g1["high"].to_numpy()
        vo1 = g1["volume"].to_numpy()

        g5 = (
            g.group_by("slot_5m")
            .agg(
                pl.col("high").filter(pl.col("volume") > 0).max().fill_null(-1.0).alias("high_5m"),
                pl.col("volume").sum().alias("vol_5m"),
            )
            .sort("slot_5m")
        )
        sl5 = g5["slot_5m"].to_numpy()
        hi5 = g5["high_5m"].to_numpy()
        vo5 = g5["vol_5m"].to_numpy()

        stat = agg_map[(sym, d)]
        for lim in test_limits:
            for res, sl, hi, vo in (("1m", sl1, hi1, vo1), ("5m", sl5, hi5, vo5)):
                ref_cons = check_tp_fill_bar_by_bar(sl, hi, vo, lim, "conservative")
                cap_c = stat[f"max_high_{res}"]
                fast_cons = (cap_c is not None) and (cap_c >= lim + 0.01 - 1e-9)
                assert ref_cons == fast_cons, (sym, d, res, "conservative", lim, ref_cons, fast_cons)

                ref_str = check_tp_fill_bar_by_bar(sl, hi, vo, lim, "stress")
                cap_s = stat[f"stress_cap_{res}"]
                fast_str = (cap_s is not None) and (cap_s >= lim - 1e-9)
                assert ref_str == fast_str, (sym, d, res, "stress", lim, ref_str, fast_str)


def test_t_plus_1_uplimit_guard_and_cash_zero_accrual() -> None:
    """Verify T+1 block, statutory up-limit guard, TP fill at fixed L_raw, and 0% cash accrual until review."""
    syms = ["000001.XSHE", "300059.XSHE"]
    dates = [dt.date(2023, 1, 3) + dt.timedelta(days=k) for k in range(15)]
    rows = []
    for sym in syms:
        for idx, d in enumerate(dates):
            rows.append(
                {
                    "date": d,
                    "symbol": sym,
                    "day_id": idx,
                    "open": 10.00,
                    "high": 10.20,
                    "low": 9.90,
                    "close": 10.00,
                    "factor": 1.0,
                    "vol20": 0.02,
                    "size_proxy": 1e9,
                    "amount": 5e8,
                    "prev_close": 10.00,
                    "suspect_action": False,
                }
            )
    panel = pl.DataFrame(rows)
    pred_rows = [
        {"date": d, "symbol": sym, "prediction": 1.0 if sym == "000001.XSHE" else 0.5}
        for d in dates[:-1]
        for sym in syms
    ]
    pred = pl.DataFrame(pred_rows)
    ctx = build_tp_context(panel, pred)
    policy = PolicyV3(n=1, h=5, structure="single", buffer=True, lots=True, capital=1e5, spread_mode="tick")

    # Entry happens on day idx=1 (first=0 -> review on i=1, 6, 11).
    # Set constant sigma_hat = 0.05; with k=1.0, flat: L_raw = 10.00 * (1 + 0.05) = 10.50.
    sigma_mat = np.full((len(dates), len(syms)), 0.05, dtype=np.float64)
    fill_mats = {k: np.full((len(dates), len(syms)), 10.10, dtype=np.float64) for k in ("max_high_5m", "stress_cap_5m")}

    # Case A: Massive spike ONLY on entry day (idx=1) -> T+1 MUST block fill!
    fill_mats["max_high_5m"][1, :] = 10.95
    tp_spec = TPSpec(enabled=True, estimator="parkinson", window=20, k=1.0, scaling="flat", bar_res="5m", fill_rule="conservative")
    daily_a, trades_a, stats_a = run_tp_ledger(ctx, policy, tp_spec=tp_spec, sigma_mat=sigma_mat, fill_mats=fill_mats)
    assert stats_a["tp_fills"] == 0, "T+1 violated: TP filled on entry day!"

    # Case B: Up-limit guard: set sigma_hat = 0.12 so L_raw = 11.20 >= U_i (11.00 for Main 000001.XSHE)
    sigma_high = np.full((len(dates), len(syms)), 0.12, dtype=np.float64)
    fill_mats_b = {k: np.full((len(dates), len(syms)), 15.00, dtype=np.float64) for k in ("max_high_5m", "stress_cap_5m")}
    _, _, stats_b = run_tp_ledger(ctx, policy, tp_spec=tp_spec, sigma_mat=sigma_high, fill_mats=fill_mats_b)
    assert stats_b["tp_fills"] == 0
    assert stats_b["tp_blocked_uplimit"] > 0

    # Case C: Valid spike on idx=2 (T+1 day) -> fills at fixed L_raw = 10.50, cash sits at 0% on idx=3,4,5, reinvested on review idx=6!
    fill_mats_c = {k: np.full((len(dates), len(syms)), 10.10, dtype=np.float64) for k in ("max_high_5m", "stress_cap_5m")}
    fill_mats_c["max_high_5m"][2, :] = 10.90  # far above 10.50 + 0.01, yet fill price MUST be 10.50!
    daily_c, trades_c, stats_c = run_tp_ledger(ctx, policy, tp_spec=tp_spec, sigma_mat=sigma_mat, fill_mats=fill_mats_c)
    assert stats_c["tp_fills"] == 1
    tp_ev = trades_c[trades_c["reason"] == "take_profit"].iloc[0]
    assert tp_ev["exit_idx"] == 2
    assert tp_ev["limit_raw"] == pytest.approx(10.50)
    assert tp_ev["exit_adj_price"] == pytest.approx(10.50)
    # Cash stays strictly flat (0% interest) on days 2, 3, 4, 5 (positions == 0) until review day 6
    assert (daily_c.iloc[2:6]["positions"] == 0).all()
    assert daily_c.iloc[2]["cash"] == pytest.approx(daily_c.iloc[5]["cash"], abs=1e-12)
    assert daily_c.iloc[2]["nav"] == pytest.approx(daily_c.iloc[5]["nav"], abs=1e-12)
    # Reinvested on review day 6
    assert daily_c.iloc[6]["positions"] == 1
    assert daily_c.iloc[6]["buys"] == 1


def test_strict_date_guard_rejects_2025_and_holdout() -> None:
    """Assert >= 2025-01-01 and >= 2026-10-01 are strictly rejected."""
    panel_bad = _make_synthetic_panel(n_days=5, start_date=dt.date(2024, 12, 30))
    pred_ok = pl.DataFrame({"date": [dt.date(2024, 12, 30)], "symbol": ["000001.XSHE"], "prediction": [1.0]})
    with pytest.raises(AssertionError):
        build_tp_context(panel_bad, pred_ok)

    # Minute chunk with a 2025-01-02 timestamp must be rejected
    ts_2025 = _slot1m_to_ts_ms(dt.date(2025, 1, 2), 10)
    df_bad_min = pl.DataFrame(
        {"ts": [ts_2025], "symbol": ["000001.XSHE"], "open": [10.0], "high": [10.1], "low": [9.9], "volume": [100.0]}
    )
    with pytest.raises(AssertionError):
        aggregate_chunk_bars(df_bad_min)

    # Holdout date >= 2026-10-01 must be rejected
    ts_holdout = _slot1m_to_ts_ms(dt.date(2026, 10, 8), 10)
    df_holdout = pl.DataFrame(
        {"ts": [ts_holdout], "symbol": ["000001.XSHE"], "open": [10.0], "high": [10.1], "low": [9.9], "volume": [100.0]}
    )
    with pytest.raises(AssertionError):
        aggregate_chunk_bars(df_holdout)


def test_k_inf_reproduces_unmodified_decision_v3_v0_and_v4() -> None:
    """With k=inf (TP disabled), tp_ledger MUST reproduce unmodified decision_v3.py V0 and V4 bit-for-bit."""
    panel_path = OUT / "data" / "panel.parquet"
    pred_dir = OUT / "l5" / "img" / "results" / "predictions"
    mkt = (
        pl.scan_parquet(panel_path)
        .filter((pl.col("date") >= pl.lit(dt.date(2020, 1, 2))) & (pl.col("date") <= pl.lit(MAX_ALLOWED_DATE)))
        .select("date", "symbol", "day_id", "open", "high", "low", "close", "factor", "vol20", "size_proxy", "amount", "prev_close", "suspect_action")
        .collect(engine="streaming")
    )
    pred = pl.concat(
        [pl.read_parquet(pred_dir / f"fold{f}_POS.parquet").select("date", "symbol", "prediction") for f in (2023, 2024, 2025)],
        how="vertical",
    )
    prepared = prepare_market(mkt)
    ctx = build_tp_context(mkt, pred, prepared=prepared)

    for variant, h_val in (("V0", 5), ("V4", 10)):
        pol = PolicyV3(
            n=50,
            h=h_val,
            structure="single",
            buffer=True,
            buffer_mult=2.0,
            execution_mode="buffer",
            lots=True,
            capital=1e6,
            buy_blocks=True,
            sell_blocks=True,
            block_opening_limit=True,
            adjust_limit_reference=True,
            limit_mode="price_band",
            sort_sell_cashflows=True,
            last_known_cost_fallback=True,
            spread_mode="tick",
            stale_days=None,
        )
        d_v3, t_v3, s_v3 = run_v3_ledger(mkt, pred, pol, prepared=prepared, record=True, max_allowed_date=MAX_ALLOWED_DATE)
        d_tp, t_tp, s_tp = run_tp_ledger(ctx, pol, tp_spec=TPSpec(enabled=True, k=math.inf), record=True)

        assert len(d_v3) == len(d_tp) == 720
        max_rel_nav = float(np.max(np.abs(d_tp["nav"].to_numpy() - d_v3["nav"].to_numpy()) / d_v3["nav"].to_numpy()))
        assert max_rel_nav < 1e-12, f"{variant}: max_rel_nav={max_rel_nav}"
        assert s_tp["trades"] == s_v3["trades"]
        assert s_tp["buffer_retentions"] == s_v3["buffer_retentions"]
        assert s_tp["blocked_buy"] == s_v3["blocked_buy"]
        assert s_tp["blocked_sell"] == s_v3["blocked_sell"]
        assert abs(float(d_tp["cost"].sum()) - float(d_v3["cost"].sum())) < 1e-8
