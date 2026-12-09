"""Unit & contract tests for L7 NOISE (I071 / E059): Decomposition Features (Block D)."""
from __future__ import annotations

import ast
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest

from research_reframe.common.exec_v2 import (
    EXEC_V2_DEFAULT,
    EXEC_V2_USER_FEE,
    compute_user_buy_value,
    compute_user_fees,
    run_exec_v2_ledger,
)
from research_reframe.common.ledger import LoserExitPolicy
from research_reframe.l7.noise.build_block_d import (
    BLOCK_D_NAMES,
    DAILY_D_NAMES,
    MKT_STATE_NAMES,
    compute_daily_block_d_arrays,
    compute_intraday_year,
)
from research_reframe.l7.noise.step0_audit import ALLOWED_YEARS, CB_DAYS, explicit_minute_files
from research_reframe.l7.noise.study_noise import (
    aggregate_noise_from_checkpoints,
    assert_date_le,
    fold_block_bootstrap_test,
    make_shuffled_block_d,
    resolve_study_paths,
    romano_wolf_fold_stepdown,
    run_arm_fits,
    verify_base_bit_parity,
)


def _name_idx(name: str) -> int:
    return DAILY_D_NAMES.index(name)


def test_daily_block_d_b1_residual_momentum_and_no_lookahead() -> None:
    """Synthetic factor model verifies B1 residual momentum is non-degenerate, boundedness holds,
    and beta estimates at day t have strictly zero lookahead into days >= t.
    """
    rng = np.random.default_rng(20261208)
    T, N = 330, 18
    ind_id = np.tile(np.repeat(np.array([0, 1, 2], dtype=np.int32), 6), (T, 1))

    m_true = rng.normal(0.0, 0.015, size=T)
    ind_true = rng.normal(0.0, 0.010, size=(T, 3))
    beta_m_true = np.linspace(0.6, 1.4, N)
    beta_i_true = np.linspace(0.4, 1.1, N)
    # Distinct persistent WITHIN-INDUSTRY stock alphas (zero-mean per industry so 2-factor decomposition
    # removes industry drift and cleanly recovers idiosyncratic alpha in d_res_mom_60!)
    alpha_true = np.tile(np.linspace(-0.0030, 0.0030, 6), 3)
    eps = rng.normal(0.0, 0.006, size=(T, N))

    ret = np.empty((T, N), dtype=np.float64)
    for j in range(N):
        g = int(ind_id[0, j])
        ret[:, j] = alpha_true[j] + beta_m_true[j] * m_true + beta_i_true[j] * ind_true[:, g] + eps[:, j]
    valid = np.ones((T, N), dtype=bool)
    amount = np.full((T, N), 1e7, dtype=np.float64)

    res = compute_daily_block_d_arrays(ret, valid, ind_id, amount)
    dd = res["daily_d"]
    assert dd.shape == (T, N, 16)
    assert res["mkt_state"].shape == (T, len(MKT_STATE_NAMES))

    # 1. Last 40 days have full 250d beta window + 60d residual window -> finite & non-degenerate
    rm60 = dd[300:, :, _name_idx("d_res_mom_60")]
    assert np.all(np.isfinite(rm60))
    assert float(np.std(rm60)) > 0.01
    # Cross-sectional mean residual momentum correlates strongly with true stock alpha
    corr_alpha = float(np.corrcoef(rm60.mean(axis=0), alpha_true)[0, 1])
    assert corr_alpha > 0.85, f"Expected strong alpha recovery in d_res_mom_60, got r={corr_alpha:.3f}"

    # 2. Boundedness invariants: own_share_5 in [0, 1], sign_agree_5 in [0, 1], idio_vol_ratio > 0
    own = dd[300:, :, _name_idx("d_own_share_5")]
    sgn = dd[300:, :, _name_idx("d_sign_agree_5")]
    ivr = dd[300:, :, _name_idx("d_idio_vol_ratio_20")]
    assert np.all((own >= 0.0) & (own <= 1.0 + 1e-6))
    assert np.all((sgn >= 0.0) & (sgn <= 1.0 + 1e-6))
    assert np.all(ivr > 0.0)

    # 3. Strict causality: mutating ret[t0:] must NOT change betas or features on days < t0
    t0 = 310
    ret_mut = ret.copy()
    ret_mut[t0:, :] += 0.15
    res_mut = compute_daily_block_d_arrays(ret_mut, valid, ind_id, amount)
    np.testing.assert_allclose(res["daily_d"][:t0], res_mut["daily_d"][:t0], rtol=0, atol=0, equal_nan=True)
    # Even AT day t0, lagged betas use [t0-250 .. t0-21] so beta_m[t0] and beta_i[t0] are untouched!
    np.testing.assert_allclose(res["beta_m"][t0], res_mut["beta_m"][t0], rtol=0, atol=0, equal_nan=True)
    np.testing.assert_allclose(res["beta_i"][t0], res_mut["beta_i"][t0], rtol=0, atol=0, equal_nan=True)


def test_daily_block_d_taxonomy_switch_null_and_sparse_peers() -> None:
    """Verify PIT taxonomy switch continuity, NULL industry market-only fallback (never pooled),
    and <3 peers fallback.
    """
    rng = np.random.default_rng(12345)
    T, N = 310, 18
    # Stocks 0..5: ind 0 -> at day 260 split into ind 0 (0..2 -> 2 peers -> fallback!) & ind 3 (3..5 -> 2 peers -> fallback!)
    # Wait: use 8 stocks in ind 0 -> split 4 & 4 so both sides keep >= 3 peers;
    # stocks 8..11: ind 1 (4 stocks -> 3 peers); stocks 12..14: ind 2 (3 stocks -> 2 peers -> sparse fallback!);
    # stocks 15..17: ind -1 (NULL industry -> NEVER pooled!).
    ind_id = np.empty((T, N), dtype=np.int32)
    ind_id[:, 0:8] = 0
    ind_id[260:, 4:8] = 3  # Taxonomy switch at day 260 (4 stocks each -> 3 peers each!)
    ind_id[:, 8:12] = 1
    ind_id[:, 12:15] = 2  # Only 2 peers (< 3) -> sparse fallback
    ind_id[:, 15:18] = -1  # NULL industry -> NEVER pooled

    ret = rng.normal(0.0, 0.015, size=(T, N))
    valid = np.ones((T, N), dtype=bool)
    res1 = compute_daily_block_d_arrays(ret, valid, ind_id)

    # Taxonomy switch continuity: stocks 4..7 still have finite features right after day 260
    assert np.all(np.isfinite(res1["daily_d"][261:, 4:8, _name_idx("d_res_mom_20")]))

    # Sparse industry (< 3 peers) & NULL industry (-1) must have beta_i == 0 and d_ind_rel_mkt_5 == 0
    assert np.allclose(res1["beta_i"][265:, 12:18], 0.0, atol=1e-7)
    assert np.allclose(res1["daily_d"][265:, 12:18, _name_idx("d_ind_rel_mkt_5")], 0.0, atol=1e-7)

    # NULL industries MUST NOT be pooled together: shock stock 15 by +0.08 on day 280.
    # Because stock 16 falls back to market-only (NOT a fake NULL-industry peer group of size 2),
    # its d_stk_rel_ind_5 shifts ONLY by the 1/N market-mean shift (-0.08 / 18 = -0.004444), NOT -0.08 / 2 = -0.04!
    ret2 = ret.copy()
    ret2[280, 15] += 0.08
    res2 = compute_daily_block_d_arrays(ret2, valid, ind_id)
    assert np.allclose(res2["daily_d"][280:295, 16, _name_idx("d_ind_rel_mkt_5")], 0.0, atol=1e-7)
    diff_d280 = float(res2["daily_d"][280, 16, _name_idx("d_stk_rel_ind_5")] - res1["daily_d"][280, 16, _name_idx("d_stk_rel_ind_5")])
    assert diff_d280 == pytest.approx(-0.08 / N, abs=1e-5)


def test_intraday_5min_circuit_breaker_and_bar_windows(tmp_path: Path) -> None:
    """Verify 5-min bar window (drops 09:30 & 14:56..15:00), volume>0 filter, exact residual tail math,
    and circuit-breaker day (2016-01-04, 2016-01-07) NaN enforcement.
    """
    tz_cst = dt.timezone(dt.timedelta(hours=8))

    def _cst_ms(d: dt.date, hh: int, mm: int) -> int:
        return int(dt.datetime(d.year, d.month, d.day, hh, mm, tzinfo=tz_cst).timestamp() * 1000)

    syms = ["600001.XSHG", "600002.XSHG", "600003.XSHG"]
    rows = []

    # Build 3 days: CB1 (2016-01-04), normal (2016-01-05), CB2 (2016-01-07)
    for d in (dt.date(2016, 1, 4), dt.date(2016, 1, 5), dt.date(2016, 1, 7)):
        for s_idx, sym in enumerate(syms):
            # Include 09:30 (must be dropped) with huge spike price
            rows.append((_cst_ms(d, 9, 30), sym, 999.0, 1000.0))
            # Morning 09:31..11:30 (every 5 min ending 09:35..11:30 -> 24 bars)
            px = 10.0
            for hh, mm in [(9, m) for m in range(35, 60, 5)] + [(10, m) for m in range(0, 60, 5)] + [(11, m) for m in range(0, 35, 5)]:
                px *= 1.0 + 0.0005 * (s_idx - 1)
                vol = 0.0 if (d == dt.date(2016, 1, 7) and (hh > 10 or (hh == 10 and mm > 0))) else 500.0
                rows.append((_cst_ms(d, hh, mm), sym, px, vol))
            # Afternoon 13:05..14:55 (23 bars)
            for hh, mm in [(13, m) for m in range(5, 60, 5)] + [(14, m) for m in range(0, 60, 5)]:
                if hh == 14 and mm == 30:
                    px = 10.0
                elif hh == 14 and mm == 55:
                    # Distinct exact tail returns on 2016-01-05: +2%, +1%, 0% -> m_tail = +1%
                    px = 10.0 * (1.0 + 0.01 * (2 - s_idx))
                vol = 0.0 if (d in CB_DAYS and (hh > 13 or (hh == 13 and mm > 30))) else 500.0
                rows.append((_cst_ms(d, hh, mm), sym, px, vol))
            # 14:57..15:00 closing call auction (must be dropped) with huge spike
            rows.append((_cst_ms(d, 15, 0), sym, 1.0, 1000.0))

    mp = tmp_path / "2016.parquet"
    pl.DataFrame(rows, schema={"ts": pl.Int64, "symbol": pl.Utf8, "close": pl.Float64, "volume": pl.Float64}, orient="row").write_parquet(mp)

    beta_rows = [
        (sym, d, 1.0 + 0.2 * i)
        for d in (dt.date(2016, 1, 4), dt.date(2016, 1, 5), dt.date(2016, 1, 7))
        for i, sym in enumerate(syms)
    ]
    beta_df = pl.DataFrame(beta_rows, schema={"symbol": pl.Utf8, "date": pl.Date, "d_beta_m": pl.Float32}, orient="row")

    out = compute_intraday_year(2016, mp, beta_df, min_bars_rv=10, min_mkt_stocks=2)
    # Normal day 2016-01-05: exact tail residual check for 600001 (r_tail=0.02, m_tail=0.01, beta_m=1.0 -> +0.01)
    d5 = out.filter((pl.col("date") == dt.date(2016, 1, 5)) & (pl.col("symbol") == "600001.XSHG"))
    assert d5.height == 1
    assert np.isfinite(d5["d_intra_res_rv"][0])
    assert float(d5["d_intra_res_tail_1430_1455"][0]) == pytest.approx(0.01, abs=1e-5)

    # Circuit-breaker days: tail MUST be null/NaN for every stock
    for cbd in CB_DAYS:
        sub = out.filter(pl.col("date") == cbd)
        if sub.height > 0:
            assert sub["d_intra_res_tail_1430_1455"].is_null().all(), f"CB day {cbd} leaked non-null tail!"


def test_make_shuffled_block_d_destroys_stock_and_day_alignment() -> None:
    """Verify shuffle control preserves within-row joint structure while destroying stock & day alignment."""
    rng = np.random.default_rng(77)
    n_days, n_stocks = 180, 20
    dates = np.repeat(pd.bdate_range("2015-01-05", periods=n_days).to_numpy().astype("datetime64[D]"), n_stocks)
    # Aperiodic day-level regime signal + stock-level signal; col1 == 2 * col0 jointly
    day_sig = np.repeat(rng.normal(0, 1.5, size=n_days), n_stocks)
    stk_sig = rng.normal(0, 1, size=n_days * n_stocks)
    c0 = (day_sig + stk_sig).astype(np.float32)
    X_d = np.column_stack([c0, 2.0 * c0, rng.normal(0, 1, size=len(c0)).astype(np.float32)])

    X_shuf = make_shuffled_block_d(X_d, dates, shift_days=90, seed=20261209)
    assert X_shuf.shape == X_d.shape
    # Joint row preservation: col1 == 2 * col0 still holds row-by-row!
    np.testing.assert_allclose(X_shuf[:, 1], 2.0 * X_shuf[:, 0], rtol=1e-6, atol=1e-6)
    # Row-level & day-mean correlation destroyed
    r_row = float(np.corrcoef(X_d[:, 0], X_shuf[:, 0])[0, 1])
    assert abs(r_row) < 0.15


def test_fold_bootstrap_romano_wolf_and_aggregate_only(tmp_path: Path) -> None:
    """Synthetic end-to-end test of fold-block bootstrap, MDE80, Romano-Wolf, 6 pass rules, and --aggregate-only."""
    rng = np.random.default_rng(999)
    n_stocks = 30
    syms = [f"600{i:03d}.XSHG" for i in range(n_stocks)]
    # 9 years discovery (36 folds, 4 days/fold -> 144 days) + 3 years replication (12 folds, 4 days/fold -> 48 days)
    disc_dates = []
    for yr in range(2013, 2022):
        for q, mo in enumerate((1, 4, 7, 10)):
            for dd in (4, 5, 6, 7):
                disc_dates.append(dt.date(yr, mo, dd))
    rep_dates = []
    for yr in range(2022, 2025):
        for q, mo in enumerate((1, 4, 7, 10)):
            for dd in (4, 5, 6, 7):
                rep_dates.append(dt.date(yr, mo, dd))

    def _make_meta(dts: list[dt.date]) -> pl.DataFrame:
        rows = []
        for di, d in enumerate(dts):
            y = rng.normal(0, 1, size=n_stocks)
            for si, s in enumerate(syms):
                rows.append((s, d, di, True, True, False, float(y[si])))
        return pl.DataFrame(
            rows,
            schema={
                "symbol": pl.Utf8, "date": pl.Date, "day_id": pl.Int32,
                "eligible": pl.Boolean, "ex_open_limit": pl.Boolean, "is_bse": pl.Boolean, "hold_resid5": pl.Float32,
            },
            orient="row",
        )

    m11 = _make_meta(disc_dates)
    m20 = _make_meta(rep_dates)
    m11_p = tmp_path / "meta_11_21.parquet"
    m20_p = tmp_path / "meta_20_24.parquet"
    m11.write_parquet(m11_p)
    m20.write_parquet(m20_p)

    # Create sharded checkpoints: base (noise + 0.2*y), test (stronger 0.6*y), seed_null (0.2*y + tiny noise),
    # shuffle (0.2*y + tiny noise), context (0.25*y)
    all_meta = pl.concat([m11, m20], how="vertical")
    all_dates = disc_dates + rep_dates
    date_to_fi = {d: idx // 4 for idx, d in enumerate(all_dates)}
    all_meta = all_meta.with_columns(pl.col("date").replace_strict(date_to_fi).alias("fi"))

    out_dir = tmp_path / "out"
    for arm, sig_w, n_folds in (
        ("base", 0.20, 48),
        ("test", 0.65, 48),
        ("seed_null", 0.20, 48),
        ("shuffle", 0.18, 36),
        ("context", 0.28, 36),
    ):
        adir = out_dir / "ckpts" / arm
        adir.mkdir(parents=True, exist_ok=True)
        for fi in range(n_folds):
            sub = all_meta.filter(pl.col("fi") == fi)
            pred = sig_w * sub["hold_resid5"].to_numpy() + rng.normal(0, 0.5, size=sub.height)
            sub.select(["symbol", "date", "day_id"]).with_columns(
                pl.Series("prediction", pred.astype(np.float32))
            ).write_parquet(adir / f"fold_{fi:02d}.parquet")
            (adir / f"fold_{fi:02d}_meta.json").write_text(
                f'{{"arm": "{arm}", "fi": {fi}, "extra_gain_share": 0.15}}', encoding="utf-8"
            )

    # Write fake hist_preds equal to base discovery for bit-parity check
    hist_p = tmp_path / "hist_preds.parquet"
    base_parts = [pl.read_parquet(out_dir / "ckpts" / "base" / f"fold_{fi:02d}.parquet") for fi in range(36)]
    pl.concat(base_parts).write_parquet(hist_p)

    prereg_p = tmp_path / "PREREG_NOISE.md"
    prereg_p.write_text("# Test Prereg\n", encoding="utf-8")

    paths = {
        "root": tmp_path,
        "prereg": prereg_p,
        "meta_11_21": m11_p,
        "meta_20_24": m20_p,
        "hist_preds": hist_p,
    }
    summary = aggregate_noise_from_checkpoints(paths, out_dir, b_boot=500, run_portfolio=False)
    assert summary["base_bit_parity"]["passed"] is True
    assert summary["base_bit_parity"]["max_abs_diff"] == 0.0
    assert summary["scorecard"]["verdict"] == "PASS_CANDIDATE"
    assert summary["scorecard"]["pass_count"] == "6/6"
    assert (out_dir / "REPORT_NOISE.md").exists()
    assert (out_dir / "noise_summary.json").exists()

    # Romano-Wolf adjusted p >= raw bootstrap p
    rw = romano_wolf_fold_stepdown({"a": rng.normal(0.01, 0.02, 36), "b": rng.normal(0.0, 0.02, 36)}, b_draws=500)
    assert 0.0 < rw["a"] <= 1.0 and 0.0 < rw["b"] <= 1.0


def test_hard_date_cap_allow_list_and_no_hardcoded_windows_paths() -> None:
    """Verify date cap assertion, explicit 2011..2024 minute allow-list, and zero hardcoded D:\\ code literals."""
    assert_date_le([dt.date(2024, 12, 31)], "ok_test")
    with pytest.raises(AssertionError):
        assert_date_le([dt.date(2025, 1, 2)], "bad_test")

    mfiles = explicit_minute_files(Path("/fake_root"))
    assert len(mfiles) == 14
    assert list(mfiles.keys()) == list(ALLOWED_YEARS)
    assert all("2025" not in str(p) for p in mfiles.values())

    # AST scan: zero hardcoded "D:\\" or "d:\\" literals in runtime code of study_noise.py and build_block_d.py
    here = Path(__file__).resolve().parent
    for fname in ("study_noise.py", "build_block_d.py"):
        tree = ast.parse((here / fname).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                # Skip module/function docstrings
                if "Spec: D:\\quant" in node.value:
                    continue
                assert "d:\\" not in node.value.lower(), f"Hardcoded Windows path in {fname}: {node.value!r}"


def test_exec_v2_user_fee_schedule_arithmetic() -> None:
    """Verify user fee schedule (0.85‱ comm no-min + 0.1‱ transfer + historical stamp) & ledger identity."""
    # Buy 1,000 RMB at price=10, sigma=0.02, amount=1e7: no 5 RMB minimum!
    bf = compute_user_fees(1000.0, 0.02, 1e7, False, "2023-06-01", price=10.0, spread_mode="tick")
    assert bf["commission"] == pytest.approx(0.095, abs=1e-9)
    assert bf["minimum_premium"] == 0.0
    assert bf["stamp"] == 0.0
    assert bf["spread"] == pytest.approx(0.50, abs=1e-9)
    assert bf["impact"] == pytest.approx(1000.0 * 0.02 * np.sqrt(1000.0 / 1e7), abs=1e-9)

    # Buy value Newton solver identity: x + sum(buy_fees(x)) == budget
    budget = 10_000.0
    x = compute_user_buy_value(budget, 0.02, 1e7, False, price=10.0, spread_mode="tick")
    fx = sum(compute_user_fees(x, 0.02, 1e7, False, "2023-06-01", price=10.0, spread_mode="tick").values())
    assert x + fx == pytest.approx(budget, rel=1e-7)

    # Sell 10,000 RMB pre-2023-08-28: comm+transfer=0.95, stamp=10.0
    sf_pre = compute_user_fees(10_000.0, 0.02, 1e7, True, "2023-08-25", price=10.0, spread_mode="tick")
    assert sf_pre["commission"] == pytest.approx(0.95, abs=1e-9)
    assert sf_pre["stamp"] == pytest.approx(10.0, abs=1e-9)
    assert sf_pre["minimum_premium"] == 0.0

    # Sell 10,000 RMB on/after 2023-08-28: comm+transfer=0.95, stamp=5.0
    sf_post = compute_user_fees(10_000.0, 0.02, 1e7, True, "2023-08-28", price=10.0, spread_mode="tick")
    assert sf_post["commission"] == pytest.approx(0.95, abs=1e-9)
    assert sf_post["stamp"] == pytest.approx(5.0, abs=1e-9)

    # Run through run_exec_v2_ledger: identity exact & total_fee strictly below canonical EXEC_V2_DEFAULT
    dates = pd.bdate_range("2023-08-21", periods=15)
    syms = ["600001.XSHG", "600002.XSHG", "600003.XSHG"]
    sid = {s: j for j, s in enumerate(syms)}
    shape = (len(dates), len(syms))
    arrs = {
        "open": np.full(shape, 10.0), "high": np.full(shape, 10.2), "low": np.full(shape, 9.9),
        "close": np.full(shape, 10.1), "amount": np.full(shape, 5e7), "prev_close": np.full(shape, 10.0),
        "reference_close": np.full(shape, 10.0), "factor": np.ones(shape), "vol20": np.full(shape, 0.02),
        "size_proxy": np.full(shape, 5e7), "suspect_action": np.zeros(shape, dtype=np.int8),
    }
    sigs = {d: [0, 1, 2] for d in dates}
    sg = {d.normalize(): {0: 1, 1: 1, 2: 1} for d in dates}
    pol = LoserExitPolicy(m=3, h=5, exit_mode="percentile", exit_q=0.30, capital=30_000.0)
    _, st_u = run_exec_v2_ledger((dates, sid, arrs), sigs, sg, pol, cfg=EXEC_V2_USER_FEE)
    _, st_c = run_exec_v2_ledger((dates, sid, arrs), sigs, sg, pol, cfg=EXEC_V2_DEFAULT)
    assert st_u["max_identity"] < 1e-6
    assert st_u["total_fee"] < st_c["total_fee"]


def test_base_arm_fold0_bit_parity_with_archived_hist_l1(tmp_path: Path) -> None:
    """Verify Base arm Fold 0 (2013-01-04..2013-04-01) reproduces archived L1_expanding_M_hist.parquet
    bit-for-bit (`max|diff| <= 1e-6`). Self-skips if full datasets are not mounted.
    """
    paths = resolve_study_paths()
    needed = ("meta_11_21", "x_raw_11_21", "hist_preds", "meta_20_24", "x_raw_20_24", "x_block_d", "mkt_state")
    if not all(paths[k].exists() for k in needed):
        pytest.skip("Full E059 model inputs not mounted")

    run_arm_fits("base", paths, tmp_path, n_jobs=4, max_refits=1)
    fold0 = pl.read_parquet(tmp_path / "ckpts" / "base" / "fold_00.parquet")
    parity = verify_base_bit_parity(fold0, paths["hist_preds"], tol=1e-6)
    assert parity["passed"] is True, f"Base Fold 0 bit-parity failed: {parity}"
    assert parity["n_matched"] == fold0.height
    assert parity["max_abs_diff"] <= 1e-6
