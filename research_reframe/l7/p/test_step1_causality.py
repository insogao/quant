"""Causality, embargo, suspension, taxonomy-boundary, and statistical tests for L7 Module P Step 1."""
from __future__ import annotations

import datetime as dt
import math

import numpy as np
import polars as pl
import pytest
from scipy.stats import spearmanr

from research_reframe.data.ext_build.cleaning import clean_raw_daily_frame
from research_reframe.l7.p.data import (
    FORBIDDEN_STEP1_START,
    SW2014_START,
    SW2021_START,
    assert_step1_dates,
    compute_returns_and_labels,
)
from research_reframe.l7.p.patterns import (
    PATTERN_NAMES,
    build_industry_momentum_baseline,
    build_industry_pattern_cells,
    build_market_pattern_series,
    compute_pattern_flags,
)
from research_reframe.l7.p.stats import evaluate_stop_rule, pooled_rank_corr_hac


def _make_synthetic_panel(
    n_days: int = 100,
    n_stocks: int = 40,
    start_date: dt.date = dt.date(2015, 1, 5),
    seed: int = 42,
    sw_codes: tuple[str, ...] = ("110000", "220000"),
) -> pl.DataFrame:
    """Create a deterministic synthetic multi-stock daily panel for causality testing."""
    rng = np.random.default_rng(seed)
    dates = []
    cur = start_date
    while len(dates) < n_days:
        if cur.weekday() < 5:
            dates.append(cur)
        cur += dt.timedelta(days=1)

    rows = []
    for s_idx in range(n_stocks):
        sym = f"{600000 + s_idx:06d}.XSHG"
        sw = sw_codes[s_idx % len(sw_codes)]
        px = 10.0 + 0.5 * s_idx
        for d_idx, d in enumerate(dates):
            # Generate mild non-limit daily moves so ex_open_limit is True
            gap = float(rng.normal(0.0, 0.015))
            intra = float(rng.normal(0.0, 0.015))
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


def test_trailing_window_never_uses_unrealised_labels_end_to_end() -> None:
    """End-to-end price perturbation proof: mutating prices on day > t NEVER alters TP_k(t).

    Crucially, mutating open[t+1] alters hold_resid5(t-5) (since hold_exec5(t-5) uses
    adj_open[t+1] / adj_open[t-4] - 1, label_end = t+1 > t). Both market-level and
    industry-level TP_k(t) MUST be bit-for-bit invariant to all prices at day_id > t.
    """
    base = _make_synthetic_panel(n_days=95, n_stocks=40, seed=101)
    t_eval = 65  # plenty of warm-up for P3 (60d high) and [t-25, t-6]

    # Perturb ALL OHLCV on days > t_eval (starting at t_eval + 1!)
    perturbed_raw = base.select(
        "symbol", "date", "day_id", "open", "high", "low", "close",
        "volume", "amount", "adj_factor", "is_suspended", "is_tradable",
        "suspect_action", "sw_l1",
    ).with_columns(
        pl.when(pl.col("day_id") > t_eval).then(pl.col("open") * 1.07).otherwise(pl.col("open")).alias("open"),
        pl.when(pl.col("day_id") > t_eval).then(pl.col("high") * 1.08).otherwise(pl.col("high")).alias("high"),
        pl.when(pl.col("day_id") > t_eval).then(pl.col("low") * 1.06).otherwise(pl.col("low")).alias("low"),
        pl.when(pl.col("day_id") > t_eval).then(pl.col("close") * 1.07).otherwise(pl.col("close")).alias("close"),
        pl.when(pl.col("day_id") > t_eval).then(pl.col("amount") * 2.5).otherwise(pl.col("amount")).alias("amount"),
    )
    perturbed = compute_returns_and_labels(perturbed_raw)

    # Confirm the perturbation genuinely changed hold_resid5 on day t_eval - 5 (label_end = t_eval + 1)
    # Wait: uniform scaling of open[t+1] across all stocks cancels in cross-sectional mean;
    # so instead apply stock-specific perturbation on day_id == t_eval + 1!
    perturbed_raw2 = base.select(
        "symbol", "date", "day_id", "open", "high", "low", "close",
        "volume", "amount", "adj_factor", "is_suspended", "is_tradable",
        "suspect_action", "sw_l1",
    ).with_columns(
        pl.when((pl.col("day_id") > t_eval) & (pl.col("symbol").str.ends_with("0.XSHG") | pl.col("symbol").str.ends_with("1.XSHG") | pl.col("symbol").str.ends_with("2.XSHG")))
        .then(pl.col("open") * 1.08)
        .otherwise(pl.col("open"))
        .alias("open"),
        pl.when((pl.col("day_id") > t_eval) & (pl.col("symbol").str.ends_with("0.XSHG") | pl.col("symbol").str.ends_with("1.XSHG") | pl.col("symbol").str.ends_with("2.XSHG")))
        .then(pl.col("close") * 1.08)
        .otherwise(pl.col("close"))
        .alias("close"),
    )
    perturbed = compute_returns_and_labels(perturbed_raw2)

    # Verify hold_resid5 at s = t_eval - 5 DID change (proving s = t_eval - 5 depends on t_eval + 1!)
    b_tm5 = base.filter(pl.col("day_id") == t_eval - 5).sort("symbol")["hold_resid5"].to_numpy()
    p_tm5 = perturbed.filter(pl.col("day_id") == t_eval - 5).sort("symbol")["hold_resid5"].to_numpy()
    assert not np.allclose(b_tm5, p_tm5, equal_nan=True), "Test setup failed: hold_resid5(t-5) must depend on open(t+1)"

    # Verify hold_resid5 at s = t_eval - 6 did NOT change (label_end = t_eval <= t_eval)
    b_tm6 = base.filter(pl.col("day_id") == t_eval - 6).sort("symbol")["hold_resid5"].to_numpy()
    p_tm6 = perturbed.filter(pl.col("day_id") == t_eval - 6).sort("symbol")["hold_resid5"].to_numpy()
    assert np.allclose(b_tm6, p_tm6, equal_nan=True), "hold_resid5(t-6) should not depend on day > t"

    base_p = compute_pattern_flags(base)
    pert_p = compute_pattern_flags(perturbed)

    # 1. All pattern flags on days <= t_eval must be bit-for-bit identical
    for pat in PATTERN_NAMES:
        f_b = base_p.filter(pl.col("day_id") <= t_eval).sort(["symbol", "day_id"])[pat].to_numpy()
        f_p = pert_p.filter(pl.col("day_id") <= t_eval).sort(["symbol", "day_id"])[pat].to_numpy()
        assert np.array_equal(f_b, f_p), f"Pattern {pat} leaked future prices at day <= {t_eval}"

    # 2. Market-level TP_k(t) and Industry-level TP_{k,g}(t) for ALL t <= t_eval must be bit-for-bit identical
    for pat in PATTERN_NAMES:
        m_b = build_market_pattern_series(base_p, pat, universe="all", min_trailing_triggers=1)
        m_p = build_market_pattern_series(pert_p, pat, universe="all", min_trailing_triggers=1)
        tp_b = m_b.filter(pl.col("day_id") <= t_eval)["tp"].to_numpy()
        tp_p = m_p.filter(pl.col("day_id") <= t_eval)["tp"].to_numpy()
        assert np.array_equal(tp_b, tp_p, equal_nan=True), f"Market TP_{pat} leaked unrealised label at day <= {t_eval}"

        i_b = build_industry_pattern_cells(base_p, pat, universe="all", min_cell_triggers=1)
        i_p = build_industry_pattern_cells(pert_p, pat, universe="all", min_cell_triggers=1)
        ib_cut = i_b.filter(pl.col("day_id") <= t_eval).sort(["day_id", "sw_l1"])
        ip_cut = i_p.filter(pl.col("day_id") <= t_eval).sort(["day_id", "sw_l1"])
        assert ib_cut.height == ip_cut.height
        assert np.array_equal(ib_cut["tp"].to_numpy(), ip_cut["tp"].to_numpy(), equal_nan=True), (
            f"Industry TP_{pat} leaked unrealised label at day <= {t_eval}"
        )

    # 3. Industry momentum baseline `tp` (trailing 20d return) at day <= t_eval must be invariant
    mom_b = build_industry_momentum_baseline(base_p, universe="all").filter(pl.col("day_id") <= t_eval).sort(["day_id", "sw_l1"])
    mom_p = build_industry_momentum_baseline(pert_p, universe="all").filter(pl.col("day_id") <= t_eval).sort(["day_id", "sw_l1"])
    assert np.array_equal(mom_b["tp"].to_numpy(), mom_p["tp"].to_numpy(), equal_nan=True)


def test_exact_embargo_boundary_s_equals_t_minus_6_vs_t_minus_5() -> None:
    """Verify exact window [t-25, t-6]: mutating day s_mut affects ONLY t in [s_mut+6, s_mut+25].

    - For t <= s_mut + 5 (i.e. label_end = s_mut + 6 > t): TP_k(t) MUST NOT change.
    - For t == s_mut + 6 (i.e. label_end = s_mut + 6 == t): TP_k(t) MUST change.
    - For t >= s_mut + 26 (outside trailing 20d window): TP_k(t) MUST NOT change.
    """
    base = compute_pattern_flags(_make_synthetic_panel(n_days=80, n_stocks=30, seed=7))
    s_mut = 30

    # Ensure P1 triggers on s_mut in both industries for clean exact-boundary check
    base = base.with_columns(
        pl.when(pl.col("day_id") == s_mut).then(True).otherwise(pl.col("P1")).alias("P1")
    )
    mutated = base.with_columns(
        pl.when(pl.col("day_id") == s_mut)
        .then(pl.col("hold_resid5") + 0.50)
        .otherwise(pl.col("hold_resid5"))
        .alias("hold_resid5")
    )

    m_base = build_market_pattern_series(base, "P1", universe="all", min_trailing_triggers=1)
    m_mut = build_market_pattern_series(mutated, "P1", universe="all", min_trailing_triggers=1)

    diff = (m_mut["tp"] - m_base["tp"]).to_numpy()
    days = m_base["day_id"].to_numpy()

    # Strictly zero difference for all t <= s_mut + 5 (label unrealised at t!)
    early = days <= s_mut + 5
    assert np.all(np.isnan(diff[early]) | (diff[early] == 0.0)), "Unrealised label at s_mut leaked to t <= s_mut + 5!"

    # Strictly non-zero difference at exact boundary t == s_mut + 6 (label realised at t!)
    idx_exact = int(np.where(days == s_mut + 6)[0][0])
    assert math.isfinite(diff[idx_exact]) and abs(diff[idx_exact]) > 1e-6, (
        "Boundary t = s_mut + 6 did not include realised label s_mut!"
    )

    # Strictly zero difference after window exits: t >= s_mut + 26
    late = days >= s_mut + 26
    assert np.all(np.isnan(diff[late]) | (diff[late] == 0.0)), "Stale label remained past t = s_mut + 25!"

    # Repeat exact check at SW-L1 industry level
    i_base = build_industry_pattern_cells(base, "P1", universe="all", min_cell_triggers=1)
    i_mut = build_industry_pattern_cells(mutated, "P1", universe="all", min_cell_triggers=1)
    ij = i_base.join(i_mut, on=["day_id", "sw_l1"], suffix="_m")
    ij = ij.with_columns((pl.col("tp_m") - pl.col("tp")).abs().alias("abs_diff"))

    assert ij.filter((pl.col("day_id") <= s_mut + 5) & (pl.col("abs_diff") > 0)).height == 0
    assert ij.filter((pl.col("day_id") == s_mut + 6) & (pl.col("abs_diff") > 1e-6)).height > 0
    assert ij.filter((pl.col("day_id") >= s_mut + 26) & (pl.col("abs_diff") > 0)).height == 0


def test_suspended_rows_are_null_never_zero_and_break_contiguity() -> None:
    """Suspended & zero-volume rows must be strictly NULL, never trigger, and break returns/labels."""
    base = _make_synthetic_panel(n_days=40, n_stocks=10, seed=11)
    target_sym = "600000.XSHG"
    halt_day = 20

    # Inject a zero-volume placeholder row (simulating panel.parquet suspended bar)
    raw = base.select(
        "symbol", "date", "day_id", "open", "high", "low", "close",
        "volume", "amount", "adj_factor", "is_suspended", "is_tradable",
        "suspect_action", "sw_l1",
    ).with_columns(
        pl.when((pl.col("symbol") == target_sym) & (pl.col("day_id") == halt_day))
        .then(0.0)
        .otherwise(pl.col("amount"))
        .alias("amount"),
        pl.when((pl.col("symbol") == target_sym) & (pl.col("day_id") == halt_day))
        .then(0.0)
        .otherwise(pl.col("volume"))
        .alias("volume"),
    )
    lab = compute_pattern_flags(compute_returns_and_labels(raw))
    s_df = lab.filter(pl.col("symbol") == target_sym).sort("day_id")

    # On halt_day: suspended=True, prices/returns/labels strictly NULL, all pattern flags False
    row_h = s_df.filter(pl.col("day_id") == halt_day).row(0, named=True)
    assert row_h["is_suspended"] is True
    assert row_h["is_tradable"] is False
    for col in ("open", "close", "amount", "ret_1d", "ret_5d", "overnight", "hold_resid5"):
        assert row_h[col] is None, f"Suspended row must have NULL {col}, got {row_h[col]}"
    for pat in PATTERN_NAMES:
        assert row_h[pat] is False, f"Suspended row triggered {pat}"

    # Resumption day (halt_day + 1): ret_1d must be NULL (no bridging over halt)
    row_r = s_df.filter(pl.col("day_id") == halt_day + 1).row(0, named=True)
    assert row_r["ret_1d"] is None, "Resumption day ret_1d must be NULL"

    # Days halt_day..halt_day+5: ret_5d must be NULL (5-day window touches halt_day)
    r5_span = s_df.filter(pl.col("day_id").is_between(halt_day, halt_day + 5))["ret_5d"].null_count()
    assert r5_span == 6, "ret_5d must be NULL whenever [t-5..t] includes a suspended session"

    # Days halt_day-6..halt_day-1: hold_resid5 must be NULL (forward [s+1..s+6] includes halt_day)
    h5_span = s_df.filter(pl.col("day_id").is_between(halt_day - 6, halt_day - 1))["hold_resid5"].null_count()
    assert h5_span == 6, "hold_resid5 must be NULL whenever [s+1..s+6] includes a suspended session"


def test_sw_taxonomy_boundary_isolation_and_null_industry_exclusion() -> None:
    """Industry trailing payoffs & industry momentum must NEVER cross 2014-02-21 or 2021-07-30."""
    # Span across SW2014_START (2014-02-21)
    base = _make_synthetic_panel(
        n_days=75,
        n_stocks=24,
        start_date=dt.date(2014, 1, 2),
        seed=23,
        sw_codes=("110000", "220000"),
    )
    # Assign NULL sw_l1 to one stock to verify NULL is never pooled
    base = base.with_columns(
        pl.when(pl.col("symbol") == "600000.XSHG").then(None).otherwise(pl.col("sw_l1")).alias("sw_l1")
    )
    base = compute_pattern_flags(base).with_columns(pl.lit(True).alias("P1"))

    # Mutate ALL payoffs & ret_1d strictly inside SW2003 (date < 2014-02-21)
    mut = base.with_columns(
        pl.when(pl.col("date") < pl.lit(SW2014_START))
        .then(pl.col("hold_resid5") + 0.25)
        .otherwise(pl.col("hold_resid5"))
        .alias("hold_resid5"),
        pl.when(pl.col("date") < pl.lit(SW2014_START))
        .then(pl.col("ret_1d") + 0.03)
        .otherwise(pl.col("ret_1d"))
        .alias("ret_1d"),
    )

    # Industry pattern cells in SW2014 must be 100% invariant to SW2003 mutation
    ind_b = build_industry_pattern_cells(base, "P1", universe="all", min_cell_triggers=1).filter(pl.col("sw_era") == "SW2014")
    ind_m = build_industry_pattern_cells(mut, "P1", universe="all", min_cell_triggers=1).filter(pl.col("sw_era") == "SW2014")
    assert ind_b.height > 0
    assert ind_b.height == ind_m.height
    assert np.array_equal(ind_b["tp"].to_numpy(), ind_m["tp"].to_numpy(), equal_nan=True)
    # Also verify no NULL sw_l1 ever appears in industry cells
    assert ind_b.filter(pl.col("sw_l1").is_null()).height == 0

    # First 25 sessions of SW2014 must have 0 cells (cannot pull [t-25, t-6] from SW2003)
    sw14_first_day = int(base.filter(pl.col("sw_era") == "SW2014")["day_id"].min())
    assert ind_b.filter(pl.col("day_id") < sw14_first_day + 25).height == 0

    # Industry momentum baseline in SW2014 must also be 100% invariant to SW2003 mutation
    mom_b = build_industry_momentum_baseline(base, universe="all").filter(pl.col("sw_era") == "SW2014")
    mom_m = build_industry_momentum_baseline(mut, universe="all").filter(pl.col("sw_era") == "SW2014")
    assert mom_b.height > 0
    assert np.array_equal(mom_b["tp"].to_numpy(), mom_m["tp"].to_numpy(), equal_nan=True)
    assert mom_b.filter(pl.col("day_id") < sw14_first_day + 19).height == 0


def test_hard_date_boundary_and_b_share_exclusion() -> None:
    """Hard assertion must block >= 2022-01-01; B-shares (200/201/900) must be dropped."""
    ok_df = pl.DataFrame({"date": [dt.date(2021, 12, 31)]})
    assert_step1_dates(ok_df, "ok")

    for bad_date in (dt.date(2022, 1, 1), dt.date(2025, 1, 1), dt.date(2026, 10, 1)):
        with pytest.raises(AssertionError):
            assert_step1_dates(pl.DataFrame({"date": [bad_date]}), "bad")

    raw = pl.DataFrame(
        {
            "symbol": ["000001.XSHE", "200002.XSHE", "201872.XSHE", "900901.XSHG", "600000.XSHG"],
            "date": [dt.date(2021, 6, 1)] * 5,
            "open": [10.0] * 5,
            "high": [10.5] * 5,
            "low": [9.8] * 5,
            "close": [10.2] * 5,
            "volume": [1000.0] * 5,
            "amount": [10200.0] * 5,
        }
    )
    cleaned, counts = clean_raw_daily_frame(raw, cutoff=FORBIDDEN_STEP1_START)
    assert counts["n_b_share_dropped"] == 3
    assert cleaned["symbol"].to_list() == ["000001.XSHE", "600000.XSHG"]


def test_pooled_rank_corr_hac_math_and_stop_rule() -> None:
    """Verify exact Spearman rho match, HAC SE inflation under overlap, and Ruling 5 stop rule."""
    rng = np.random.default_rng(999)
    n = 600
    days = np.arange(n, dtype=np.int64)
    # Create positively autocorrelated (overlapping 20-day sum) series with genuine correlation
    eps_x = rng.normal(size=n + 25)
    eps_y = 0.25 * eps_x + rng.normal(size=n + 25)
    x = np.convolve(eps_x, np.ones(20), mode="valid")[:n]
    y = np.convolve(eps_y, np.ones(5), mode="valid")[:n]

    res0 = pooled_rank_corr_hac(days, x, y, lags=0)
    res25 = pooled_rank_corr_hac(days, x, y, lags=25)
    expected_rho = float(spearmanr(x, y).statistic)
    assert math.isclose(res0["rho"], expected_rho, abs_tol=1e-12)
    assert math.isclose(res25["rho"], expected_rho, abs_tol=1e-12)
    # Overlapping autocorrelation must inflate HAC SE at lag=25 relative to lag=0
    assert res25["se_hac"] > res0["se_hac"]
    assert abs(res25["t_hac"]) < abs(res0["t_hac"])

    # Verify stop rule: requires >= 2 patterns with rho > 0 and t_hac > 2
    mkt_1 = {p: {"rho": 0.05 if p == "P1" else -0.01, "t_hac": 2.5 if p == "P1" else -0.5} for p in PATTERN_NAMES}
    ind_0 = {p: {"rho": -0.02, "t_hac": -1.0} for p in PATTERN_NAMES}
    sr_stop = evaluate_stop_rule(mkt_1, ind_0, PATTERN_NAMES)
    assert sr_stop["combined_verdict"] == "STOP"

    mkt_2 = {p: {"rho": 0.05 if p in ("P1", "P2") else 0.0, "t_hac": 2.5 if p in ("P1", "P2") else 0.0} for p in PATTERN_NAMES}
    sr_go = evaluate_stop_rule(mkt_2, ind_0, PATTERN_NAMES)
    assert sr_go["combined_verdict"] == "GO"
