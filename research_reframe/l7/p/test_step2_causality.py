"""Causality, embargo, NaN-handling, taxonomy-boundary, and date-guard tests for L7 Module P Step 2."""
from __future__ import annotations

import datetime as dt
import math

import numpy as np
import polars as pl
import pytest

from research_reframe.l7.p.data import SW2021_START, compute_returns_and_labels
from research_reframe.l7.p.patterns import (
    PATTERN_NAMES,
    build_industry_pattern_cells,
    compute_pattern_flags,
)
from research_reframe.l7.p.step2_features import (
    MKT6_NAMES,
    PATMOM_IND_NAMES,
    PATMOM_MKT_NAMES,
    PATMOM_NAMES,
    assert_step2_dates,
    build_industry_tp_lookup,
    compute_mkt6_daily,
    compute_patmom_features,
    load_mkt6_daily,
)


def _make_weekdays(start: dt.date, n_days: int) -> list[dt.date]:
    out: list[dt.date] = []
    cur = start
    while len(out) < n_days:
        if cur.weekday() < 5:
            out.append(cur)
        cur += dt.timedelta(days=1)
    return out


def _make_synthetic_market(n_days: int = 60, seed: int = 7) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    dates = _make_weekdays(dt.date(2020, 1, 2), n_days)
    ew_ret = rng.normal(0.0005, 0.015, size=n_days)
    pct_up = np.clip(0.5 + ew_ret * 15.0 + rng.normal(0.0, 0.05, size=n_days), 0.02, 0.98)
    n_trad = rng.integers(3800, 4200, size=n_days)
    n_lu = rng.integers(10, 120, size=n_days)
    n_ld = rng.integers(5, 80, size=n_days)
    disp = np.abs(rng.normal(0.025, 0.006, size=n_days)) + 0.005
    return pl.DataFrame(
        {
            "date": dates,
            "scope": ["market"] * n_days,
            "ew_ret": ew_ret,
            "pct_up": pct_up,
            "n_limit_up": n_lu.astype(np.int32),
            "n_limit_down": n_ld.astype(np.int32),
            "n_tradable": n_trad.astype(np.int32),
            "ret_dispersion": disp,
        }
    )


def _make_synthetic_panel(
    n_days: int = 110,
    n_stocks: int = 45,
    start_date: dt.date = dt.date(2020, 1, 2),
    seed: int = 101,
    sw_codes: tuple[str, ...] = ("110000", "220000"),
) -> pl.DataFrame:
    """Create deterministic synthetic multi-stock panel with realistic P1/P2/P3/P5/P6 triggers."""
    rng = np.random.default_rng(seed)
    dates = _make_weekdays(start_date, n_days)
    rows: list[dict[str, object]] = []
    for s_idx in range(n_stocks):
        sym = f"{600000 + s_idx:06d}.XSHG"
        sw = sw_codes[s_idx % len(sw_codes)]
        px = 10.0 + 0.3 * s_idx
        for d_idx, d in enumerate(dates):
            # Include occasional gap-downs that recover (P5) and run-ups (P1/P3)
            gap = float(rng.normal(0.0, 0.015))
            intra = float(rng.normal(0.001, 0.018))
            if (d_idx + s_idx) % 9 == 0:
                gap = -0.018
                intra = 0.024
            o = max(1.0, round(px * (1.0 + gap), 2))
            c = max(1.0, round(o * (1.0 + intra), 2))
            h = round(max(o, c) * 1.01, 2)
            l = round(min(o, c) * 0.99, 2)
            vol = float(rng.integers(50_000, 500_000))
            amt = float(vol * c)
            rows.append(
                {
                    "symbol": sym,
                    "date": d,
                    "day_id": d_idx,
                    "open": o,
                    "high": h,
                    "low": l,
                    "close": c,
                    "volume": vol,
                    "amount": amt,
                    "adj_factor": 1.0,
                    "is_suspended": False,
                    "is_tradable": True,
                    "suspect_action": False,
                    "sw_l1": sw,
                }
            )
            px = c
    raw = pl.DataFrame(rows).with_columns(pl.col("day_id").cast(pl.Int32))
    return compute_returns_and_labels(raw)


def _assert_arrays_equal_with_nan(a: np.ndarray, b: np.ndarray, msg: str) -> None:
    nan_a = np.isnan(a)
    nan_b = np.isnan(b)
    assert np.array_equal(nan_a, nan_b), f"{msg}: NaN mask mismatch"
    fin = ~nan_a
    if np.any(fin):
        assert np.array_equal(a[fin], b[fin]), f"{msg}: finite values differ (max diff={np.max(np.abs(a[fin] - b[fin]))})"


def test_mkt6_strict_causality_and_exact_formulas() -> None:
    """Mutating any market column on days > t_eval NEVER changes MKT6 at <= t_eval; no interpolation."""
    base_mkt = _make_synthetic_market(n_days=60, seed=11)
    t_eval = 35
    eval_date = base_mkt["date"][t_eval]

    pert_mkt = base_mkt.with_columns(
        pl.when(pl.col("date") > pl.lit(eval_date)).then(pl.col("ew_ret") + 0.08).otherwise(pl.col("ew_ret")).alias("ew_ret"),
        pl.when(pl.col("date") > pl.lit(eval_date)).then(0.99).otherwise(pl.col("pct_up")).alias("pct_up"),
        pl.when(pl.col("date") > pl.lit(eval_date)).then(pl.lit(500, dtype=pl.Int32)).otherwise(pl.col("n_limit_up")).alias("n_limit_up"),
        pl.when(pl.col("date") > pl.lit(eval_date)).then(pl.lit(0, dtype=pl.Int32)).otherwise(pl.col("n_limit_down")).alias("n_limit_down"),
        pl.when(pl.col("date") > pl.lit(eval_date)).then(0.15).otherwise(pl.col("ret_dispersion")).alias("ret_dispersion"),
    )

    f_base = compute_mkt6_daily(base_mkt)
    f_pert = compute_mkt6_daily(pert_mkt)

    sub_base = f_base.filter(pl.col("date") <= pl.lit(eval_date))
    sub_pert = f_pert.filter(pl.col("date") <= pl.lit(eval_date))
    for col in MKT6_NAMES:
        _assert_arrays_equal_with_nan(
            sub_base[col].to_numpy(),
            sub_pert[col].to_numpy(),
            f"MKT6 causality violated on {col}",
        )

    # Confirm future day t_eval + 1 genuinely changed
    assert f_base["mkt_ew_ret_5d"][t_eval + 1] != f_pert["mkt_ew_ret_5d"][t_eval + 1]

    # Exact hand-checked values at t_eval
    ew = base_mkt["ew_ret"].to_numpy()
    expected_5d = float(np.prod(1.0 + ew[t_eval - 4 : t_eval + 1]) - 1.0)
    expected_20d = float(np.prod(1.0 + ew[t_eval - 19 : t_eval + 1]) - 1.0)
    expected_vol20 = float(np.std(ew[t_eval - 19 : t_eval + 1], ddof=1))
    expected_lim = float(
        (base_mkt["n_limit_up"][t_eval] - base_mkt["n_limit_down"][t_eval]) / base_mkt["n_tradable"][t_eval]
    )
    assert math.isclose(float(f_base["mkt_ew_ret_5d"][t_eval]), expected_5d, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(float(f_base["mkt_ew_ret_20d"][t_eval]), expected_20d, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(float(f_base["mkt_ew_vol_20d"][t_eval]), expected_vol20, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(float(f_base["mkt_limit_net_share"][t_eval]), expected_lim, rel_tol=1e-12, abs_tol=1e-12)

    # No interpolation: injecting NaN at day 25 must produce NaN in 5d window [25..29] and 20d window [25..44]
    nan_mkt = base_mkt.with_columns(
        pl.when(pl.col("date") == pl.lit(base_mkt["date"][25])).then(None).otherwise(pl.col("ew_ret")).alias("ew_ret")
    )
    f_nan = compute_mkt6_daily(nan_mkt)
    assert np.isnan(f_nan["mkt_ew_ret_5d"][25])
    assert np.isnan(f_nan["mkt_ew_ret_5d"][29])
    assert np.isfinite(f_nan["mkt_ew_ret_5d"][30])
    assert np.isnan(f_nan["mkt_ew_ret_20d"][44])
    assert np.isfinite(f_nan["mkt_ew_ret_20d"][45])
    assert np.isnan(f_nan["mkt_ew_vol_20d"][44])
    assert np.isfinite(f_nan["mkt_ew_vol_20d"][45])


def test_step2_date_boundary_guard_rejects_test_and_holdout() -> None:
    """Hard date assertions must reject >= 2025-01-01 and >= 2026-10-01."""
    df_test = pl.DataFrame({"date": [dt.date(2024, 12, 31), dt.date(2025, 1, 2)]})
    with pytest.raises(AssertionError):
        assert_step2_dates(df_test, "test_leak")

    df_holdout = pl.DataFrame({"date": [dt.date(2024, 12, 31), dt.date(2026, 10, 1)]})
    with pytest.raises(AssertionError):
        assert_step2_dates(df_holdout, "holdout_leak")

    mkt_leak = _make_synthetic_market(n_days=10).with_columns(
        pl.when(pl.col("date") == pl.col("date").max()).then(pl.lit(dt.date(2025, 1, 2))).otherwise(pl.col("date")).alias("date")
    )
    with pytest.raises(AssertionError):
        compute_mkt6_daily(mkt_leak)


def test_patmom_strict_causality_future_open_perturbation() -> None:
    """Mutating stock-specific OHLCV on day >= t_eval + 1 changes hold_resid5(t_eval - 5)
    (label_end = t_eval + 1) yet MUST NOT alter ANY of the 10 PATMOM features at day <= t_eval!
    """
    base = _make_synthetic_panel(n_days=105, n_stocks=45, seed=202)
    t_eval = 72
    eval_date = base.filter(pl.col("day_id") == t_eval)["date"][0]

    # Stock-specific perturbation strictly on day_id > t_eval (starting at t_eval + 1)
    raw_cols = [
        "symbol", "date", "day_id", "open", "high", "low", "close",
        "volume", "amount", "adj_factor", "is_suspended", "is_tradable",
        "suspect_action", "sw_l1",
    ]
    affected = (
        pl.col("symbol").str.ends_with("0.XSHG")
        | pl.col("symbol").str.ends_with("1.XSHG")
        | pl.col("symbol").str.ends_with("2.XSHG")
        | pl.col("symbol").str.ends_with("3.XSHG")
    )
    pert_raw = base.select(raw_cols).with_columns(
        pl.when((pl.col("day_id") > t_eval) & affected).then(pl.col("open") * 1.07).otherwise(pl.col("open")).alias("open"),
        pl.when((pl.col("day_id") > t_eval) & affected).then(pl.col("high") * 1.08).otherwise(pl.col("high")).alias("high"),
        pl.when((pl.col("day_id") > t_eval) & affected).then(pl.col("low") * 1.06).otherwise(pl.col("low")).alias("low"),
        pl.when((pl.col("day_id") > t_eval) & affected).then(pl.col("close") * 1.07).otherwise(pl.col("close")).alias("close"),
    )
    pert = compute_returns_and_labels(pert_raw)

    # Confirm sensitivity: hold_resid5 on day t_eval - 5 MUST have changed (because open[t_eval + 1] changed!)
    hr_base = base.filter(pl.col("day_id") == t_eval - 5).sort("symbol")["hold_resid5"].to_numpy()
    hr_pert = pert.filter(pl.col("day_id") == t_eval - 5).sort("symbol")["hold_resid5"].to_numpy()
    assert np.nanmax(np.abs(hr_base - hr_pert)) > 1e-3, "Perturbation failed to alter hold_resid5(t_eval - 5)"

    p_base, _ = compute_patmom_features(compute_pattern_flags(base), universe="ex_open_limit")
    p_pert, _ = compute_patmom_features(compute_pattern_flags(pert), universe="ex_open_limit")

    sub_b = p_base.filter(pl.col("date") <= pl.lit(eval_date)).sort(["symbol", "date"])
    sub_p = p_pert.filter(pl.col("date") <= pl.lit(eval_date)).sort(["symbol", "date"])
    assert sub_b["symbol"].equals(sub_p["symbol"]) and sub_b["date"].equals(sub_p["date"])

    for col in PATMOM_NAMES:
        _assert_arrays_equal_with_nan(
            sub_b[col].to_numpy(allow_copy=True),
            sub_p[col].to_numpy(allow_copy=True),
            f"PATMOM causality violated on {col} at <= t_eval",
        )


def test_patmom_zero_dependence_on_day_t_future_ex_open_limit() -> None:
    """Flipping ex_open_limit(i, t_eval) to False (via limit-up open at t_eval + 1)
    MUST NOT affect PATMOM features on day t_eval (neither market nor industry)!
    """
    base = _make_synthetic_panel(n_days=105, n_stocks=45, seed=303)
    t_eval = 75
    eval_date = base.filter(pl.col("day_id") == t_eval)["date"][0]

    # Force EVERY stock on day t_eval + 1 to open at +10% upper limit so ex_open_limit(t_eval) becomes False!
    prev_c = base.filter(pl.col("day_id") == t_eval).select("symbol", pl.col("close").alias("_pc"))
    raw_cols = [
        "symbol", "date", "day_id", "open", "high", "low", "close",
        "volume", "amount", "adj_factor", "is_suspended", "is_tradable",
        "suspect_action", "sw_l1",
    ]
    pert_raw = (
        base.select(raw_cols)
        .join(prev_c, on="symbol", how="left")
        .with_columns(
            pl.when(pl.col("day_id") == t_eval + 1)
            .then(((pl.col("_pc") * 1.10 * 100.0 + 0.500000001).floor() / 100.0))
            .otherwise(pl.col("open"))
            .alias("open")
        )
        .drop("_pc")
    )
    pert = compute_returns_and_labels(pert_raw)

    # Confirm ex_open_limit at t_eval actually flipped from mostly True to all False
    assert base.filter(pl.col("day_id") == t_eval)["ex_open_limit"].mean() > 0.8
    assert pert.filter(pl.col("day_id") == t_eval)["ex_open_limit"].mean() == 0.0

    p_base, _ = compute_patmom_features(compute_pattern_flags(base), universe="ex_open_limit")
    p_pert, _ = compute_patmom_features(compute_pattern_flags(pert), universe="ex_open_limit")

    at_b = p_base.filter(pl.col("date") == pl.lit(eval_date)).sort("symbol")
    at_p = p_pert.filter(pl.col("date") == pl.lit(eval_date)).sort("symbol")
    for col in PATMOM_NAMES:
        _assert_arrays_equal_with_nan(
            at_b[col].to_numpy(allow_copy=True),
            at_p[col].to_numpy(allow_copy=True),
            f"Day-t future ex_open_limit leaked into {col}!",
        )


def test_patmom_nan_rules_zero_when_untriggered_and_lt10_industry_nan() -> None:
    """Verify:
    1) Non-triggered rows are strictly 0.0 (never NaN) across all 10 PATMOM features.
    2) Triggered rows in a sparse industry (< 10 trailing triggers) or NULL sw_l1 get NaN
       for `patmom_{k}_ind` while still receiving finite `patmom_{k}_mkt` (when market >= 10).
    3) Suspended rows never trigger and remain strictly 0.0.
    """
    base = _make_synthetic_panel(n_days=105, n_stocks=45, seed=404, sw_codes=("110000",))
    # Reassign 1 stock to a tiny sparse industry "999999" (at most 1 trigger/day, < 10 in 20d)
    # and 1 stock to NULL sw_l1, and suspend 1 stock on day 75.
    raw_cols = [
        "symbol", "date", "day_id", "open", "high", "low", "close",
        "volume", "amount", "adj_factor", "is_suspended", "is_tradable",
        "suspect_action", "sw_l1",
    ]
    mod_raw = base.select(raw_cols).with_columns(
        pl.when(pl.col("symbol") == "600000.XSHG")
        .then(pl.lit("999999"))
        .when(pl.col("symbol") == "600001.XSHG")
        .then(None)
        .otherwise(pl.col("sw_l1"))
        .alias("sw_l1"),
        pl.when((pl.col("symbol") == "600002.XSHG") & (pl.col("day_id") == 75))
        .then(True)
        .otherwise(pl.col("is_suspended"))
        .alias("is_suspended"),
        pl.when((pl.col("symbol") == "600002.XSHG") & (pl.col("day_id") == 75))
        .then(False)
        .otherwise(pl.col("is_tradable"))
        .alias("is_tradable"),
    )
    panel = compute_pattern_flags(compute_returns_and_labels(mod_raw))
    pat_df, _ = compute_patmom_features(panel, universe="ex_open_limit")

    joined = panel.select("symbol", "date", "day_id", "sw_l1", "is_suspended", *PATTERN_NAMES).join(
        pat_df, on=["symbol", "date"], how="inner"
    )
    assert len(joined) == len(panel)

    # 1. Strictly 0.0 when NOT triggered (zero NaNs)
    for k in PATTERN_NAMES:
        nt = joined.filter(~pl.col(k))
        for col in (f"patmom_{k}_mkt", f"patmom_{k}_ind"):
            vals = nt[col].to_numpy(allow_copy=True)
            assert not np.any(np.isnan(vals)), f"Found NaN on untriggered row for {col}"
            assert np.all(vals == 0.0), f"Found non-zero on untriggered row for {col}"

    # 2. Suspended row has zero triggers and strictly 0.0 on all 10 PATMOM features
    susp_row = joined.filter((pl.col("symbol") == "600002.XSHG") & (pl.col("day_id") == 75))
    for col in PATMOM_NAMES:
        assert float(susp_row[col][0]) == 0.0

    # 3. NULL sw_l1 stock: whenever triggered on P1 (which has plenty of market triggers),
    # patmom_P1_ind MUST be NaN while patmom_P1_mkt is finite after day >= 35
    null_sw_p1 = joined.filter((pl.col("symbol") == "600001.XSHG") & pl.col("P1") & (pl.col("day_id") >= 40))
    assert len(null_sw_p1) > 0, "Expected at least one P1 trigger for NULL-sw stock"
    assert null_sw_p1["patmom_P1_ind"].is_null().all(), "NULL sw_l1 triggered row must have NaN industry PATMOM"
    assert null_sw_p1["patmom_P1_mkt"].is_not_null().all(), "Market PATMOM should be finite when market count >= 10"

    # 4. Sparse 1-stock industry "999999": P1 triggers at most ~5 times in 20 days (< 10) -> NaN ind PATMOM
    sparse_p1 = joined.filter((pl.col("symbol") == "600000.XSHG") & pl.col("P1") & (pl.col("day_id") >= 40))
    assert len(sparse_p1) > 0, "Expected at least one P1 trigger for sparse-industry stock"
    assert sparse_p1["patmom_P1_ind"].is_null().all(), "Sparse (<10 triggers) industry cell must yield NaN"


def test_industry_tp_lookup_matches_step1_cells_and_respects_sw_era_boundary() -> None:
    """Verify bit-for-bit equality with Step 1's `build_industry_pattern_cells` on shared cells,
    AND strict zero cross-era straddling across `2021-07-30` (SW2014 -> SW2021).
    """
    # Panel spanning 2021-05-03 .. ~2021-09-20 (crosses SW2021_START = 2021-07-30)
    panel = compute_pattern_flags(
        _make_synthetic_panel(n_days=105, n_stocks=40, start_date=dt.date(2021, 5, 3), seed=505, sw_codes=("110000",))
    )
    for pat in ("P1", "P5"):
        step1_cells = build_industry_pattern_cells(panel, pat, universe="ex_open_limit")
        step2_lookup = build_industry_tp_lookup(panel, pat, universe="ex_open_limit")

        assert len(step1_cells) > 0
        comp = step1_cells.select("day_id", "sw_l1", pl.col("tp").alias("tp1")).join(
            step2_lookup.select("day_id", "sw_l1", pl.col("tp").alias("tp2")),
            on=["day_id", "sw_l1"],
            how="left",
        )
        assert comp["tp2"].is_not_null().all(), f"Missing Step 1 cells in Step 2 lookup for {pat}"
        assert np.allclose(comp["tp1"].to_numpy(), comp["tp2"].to_numpy(), rtol=0.0, atol=1e-14)

        # Verify zero cross-era straddling for the first 25 trading days of SW2021
        cal = panel.select("day_id", "date", "sw_era").unique().sort("day_id")
        sw2021_days = cal.filter(pl.col("date") >= pl.lit(SW2021_START))["day_id"].to_numpy()
        assert len(sw2021_days) > 25
        first_25_ids = set(sw2021_days[:25].tolist())
        leaked_boundary = step2_lookup.filter(pl.col("day_id").is_in(sorted(first_25_ids)))
        assert len(leaked_boundary) == 0, f"Cross-era straddling detected for {pat} across 2021-07-30!"


def test_real_mkt6_2020_2024_clean_and_strictly_pre_2025() -> None:
    """Sanity check on real market_daily_2011_2024.parquet MKT6 features over 2020-2024."""
    mkt6 = load_mkt6_daily()
    assert mkt6["date"].max() == dt.date(2024, 12, 31)
    sub = mkt6.filter(pl.col("date") >= dt.date(2020, 1, 1))
    assert len(sub) == 1212
    for col in MKT6_NAMES:
        arr = sub[col].to_numpy()
        assert np.all(np.isfinite(arr)), f"Non-finite values in real MKT6 {col}"
