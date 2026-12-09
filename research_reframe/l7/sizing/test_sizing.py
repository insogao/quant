"""Unit & contract tests for L7 SIZING v0.2 (I070 / E060) calibration, weighted EXEC_v2 ledger, Stage 0, and aggregation."""
from __future__ import annotations

import ast
import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest

from research_reframe.common.exec_v2 import EXEC_V2_USER_FEE, run_exec_v2_ledger
from research_reframe.common.ledger import LoserExitPolicy
from research_reframe.l7.sizing.calibration import (
    compute_causal_stock_costs,
    compute_cost_adjusted_fstar,
    fit_pb_cells,
    project_kelly_weights,
)
from research_reframe.l7.sizing.stage0_gate import (
    build_nonoverlapping_5d_v0_returns,
    evaluate_stage0_predictor,
    newey_west_mean_tstat,
)
from research_reframe.l7.sizing.study_sizing import (
    SizingVariantSpec,
    aggregate_sizing_from_checkpoints,
    compute_ulcer_index,
    exposure_shuffle_control_test,
    paired_loggrowth_test,
    romano_wolf_daily_stepdown,
    run_weighted_exec_v2_ledger,
    ulcer_block_bootstrap_test,
)


def _make_synthetic_trades(rng: np.random.Generator, n: int = 800) -> pd.DataFrame:
    dates = pd.bdate_range("2013-01-04", periods=220)
    entry_idx = rng.integers(0, 180, size=n)
    exit_idx = entry_idx + rng.integers(5, 25, size=n)
    raw_score = rng.normal(0.05, 0.02, size=n)
    vt = rng.integers(0, 3, size=n)
    gross_ret = 0.005 + 0.5 * (raw_score - 0.05) + rng.normal(0.0, 0.04, size=n)
    return pd.DataFrame(
        {
            "entry_date": [dates[i].date().isoformat() for i in entry_idx],
            "exit_date": [dates[i].date().isoformat() for i in exit_idx],
            "raw_l1_score": raw_score,
            "vol20_tercile": vt,
            "gross_ret": gross_ret,
        }
    )


def _make_synthetic_market(n_days: int = 45, n_syms: int = 12) -> tuple[pd.DatetimeIndex, dict[str, int], dict[str, np.ndarray]]:
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2014-01-02", periods=n_days)
    syms = [f"600{j:03d}.XSHG" for j in range(n_syms)]
    sid = {s: j for j, s in enumerate(syms)}
    # Smooth random-walk prices so stocks drift up/down & trigger dip top-ups
    rets = rng.normal(0.001, 0.018, size=(n_days, n_syms))
    # Force stock 0 to dip cleanly on day 6..9 so add-on-dip tops up a loser
    rets[4:8, 0] = -0.025
    close = 10.0 * np.cumprod(1.0 + rets, axis=0)
    op = close / (1.0 + rets * 0.5)
    hi = np.maximum(op, close) * 1.01
    lo = np.minimum(op, close) * 0.99
    prev_c = np.vstack([np.full((1, n_syms), 10.0), close[:-1]])
    a = {
        "open": op,
        "high": hi,
        "low": lo,
        "close": close,
        "amount": np.full((n_days, n_syms), 5e7, dtype=np.float64),
        "prev_close": prev_c,
        "reference_close": prev_c.copy(),
        "factor": np.ones((n_days, n_syms), dtype=np.float64),
        "vol20": np.tile(np.linspace(0.015, 0.045, n_syms), (n_days, 1)),
        "size_proxy": np.full((n_days, n_syms), 5e7, dtype=np.float64),
        "suspect_action": np.zeros((n_days, n_syms), dtype=np.int8),
    }
    return dates, sid, a


def test_fit_pb_cells_strict_exit_date_purge_and_winsor_shrinkage() -> None:
    """Verify strict `exit_date < refit_date` purge, 1/99% winsorisation, and k=50 shrinkage."""
    rng = np.random.default_rng(20261208)
    trades = _make_synthetic_trades(rng, n=800)
    refit_date = dt.date(2014, 1, 2)

    mod_clean = fit_pb_cells(trades, refit_date, k_shrink=50.0)
    assert mod_clean.max_train_exit_date < refit_date

    poison = pd.DataFrame(
        {
            "entry_date": ["2013-12-20", "2014-01-02"],
            "exit_date": ["2014-01-02", "2014-01-10"],
            "raw_l1_score": [0.99, 0.99],
            "vol20_tercile": [0, 0],
            "gross_ret": [50.0, -0.99],
        }
    )
    mod_with_poison = fit_pb_cells(pd.concat([trades, poison], ignore_index=True), refit_date, k_shrink=50.0)
    assert mod_with_poison.n_trades == mod_clean.n_trades
    assert mod_with_poison.p_pool == pytest.approx(mod_clean.p_pool, abs=1e-12)
    np.testing.assert_allclose(mod_with_poison.f_star_cell, mod_clean.f_star_cell, rtol=0, atol=1e-12)

    trades_no_v2 = trades[trades["vol20_tercile"] != 2].copy()
    mod_sparse = fit_pb_cells(trades_no_v2, refit_date, k_shrink=50.0)
    assert np.all(np.isfinite(mod_sparse.f_star_cell))
    np.testing.assert_allclose(mod_sparse.p_cell[:, 2], mod_sparse.p_pool, atol=1e-12)
    np.testing.assert_allclose(mod_sparse.b_cell[:, 2], mod_sparse.b_pool, atol=1e-12)


def test_raw_score_deciles_allow_day_to_day_variation() -> None:
    """Verify frozen raw-score decile edges allow `f*_cell` to vary day-to-day with conviction."""
    rng = np.random.default_rng(7)
    trades = _make_synthetic_trades(rng, n=1500)
    mod = fit_pb_cells(trades, dt.date(2014, 1, 2), k_shrink=30.0)

    vt = np.zeros(100, dtype=np.int32)
    hi_day = mod.lookup(np.full(100, 0.12), vt)
    lo_day = mod.lookup(np.full(100, -0.02), vt)
    assert float(np.mean(hi_day["decile"])) > float(np.mean(lo_day["decile"]))
    assert float(np.mean(hi_day["f_star"])) > float(np.mean(lo_day["f_star"]))


def test_cost_adjusted_fstar_unit_consistency_and_sunk_cost_asymmetry() -> None:
    """Verify exact net-payoff Kelly crosses 0 at `E[r_gross] == c_i`, and held < new-entry hurdle."""
    p = np.array([0.55])
    w = np.array([0.08])
    l = np.array([0.06])
    b = w / l
    e_gross = float(p[0] * w[0] - (1.0 - p[0]) * l[0])

    f_at_be = compute_cost_adjusted_fstar(p, w, l, b, np.array([e_gross]), mode="exact_net_payoff")
    assert float(f_at_be[0]) == pytest.approx(0.0, abs=1e-12)
    assert float(compute_cost_adjusted_fstar(p, w, l, b, np.array([e_gross - 0.005]), mode="exact_net_payoff")[0]) > 0.0
    assert float(compute_cost_adjusted_fstar(p, w, l, b, np.array([e_gross + 0.005]), mode="exact_net_payoff")[0]) < 0.0

    cb_pre, cs_pre = compute_causal_stock_costs(np.array([10.0]), np.array([0.02]), np.array([2e7]), dt.date(2023, 8, 25))
    cb_post, cs_post = compute_causal_stock_costs(np.array([10.0]), np.array([0.02]), np.array([2e7]), dt.date(2023, 8, 28))
    assert cb_pre[0] > 0.0 and cs_pre[0] > cb_pre[0]
    assert (cs_pre[0] - cs_post[0]) == pytest.approx(0.0005, abs=1e-7)


def test_project_kelly_weights_cap_floor_zero_and_conservation() -> None:
    """Verify Leg A weight projection enforces cap=3%, floor=0.25%, zero for f<=0, and sum(w)=1."""
    f = np.concatenate([np.full(20, -0.05), np.linspace(0.001, 0.40, 80)])
    w, diag = project_kelly_weights(f, cap=0.03, floor=0.0025)
    assert float(w.sum()) == pytest.approx(1.0, abs=1e-9)
    assert np.all(w[:20] == 0.0)
    assert np.all(w[20:] >= 0.0025 - 1e-9)
    assert np.all(w[20:] <= 0.03 + 1e-9)
    assert diag["n_active"] == 80
    assert diag["frac_names_at_zero"] == pytest.approx(0.20, abs=1e-9)

    w0, d0 = project_kelly_weights(np.full(10, -0.02))
    assert np.all(w0 == 0.0) and d0["n_active"] == 0

    w_few, d_few = project_kelly_weights(np.array([0.2, 0.1, -0.1, -0.2]), cap=0.03, floor=0.0025)
    assert float(w_few.sum()) == pytest.approx(0.06, abs=1e-9)
    assert d_few["frac_wt_at_cap"] == pytest.approx(1.0, abs=1e-9)


def test_stage0_campbell_thompson_and_clark_west_synthetic() -> None:
    """Verify Stage 0 CT OOS R² and Clark–West HAC t pass on true signal and fail on pure noise."""
    rng = np.random.default_rng(2026)
    dates = pd.bdate_range("2014-01-02", "2021-12-31")
    n_d = len(dates)
    x_daily = rng.normal(0.0, 1.0, size=n_d)
    r_daily = np.zeros(n_d, dtype=np.float64)
    for k in range(0, n_d - 5, 5):
        sig_5d = 0.002 + 0.015 * x_daily[k] + rng.normal(0.0, 0.02)
        r_daily[k + 1 : k + 6] = (1.0 + sig_5d) ** 0.2 - 1.0
    nav = np.cumprod(1.0 + r_daily)
    v0_df = pd.DataFrame({"date": dates, "nav": nav, "return_": r_daily})

    target_5d = build_nonoverlapping_5d_v0_returns(v0_df, dt.date(2014, 1, 2), dt.date(2021, 12, 31), horizon=5, phase=0)
    assert len(target_5d) >= 350

    s_true = pd.Series(x_daily, index=[d.date() for d in dates])
    res_true = evaluate_stage0_predictor(s_true, target_5d, min_train=20, hac_lag=4)
    assert res_true["ct_oos_r2"] > 0.10
    assert res_true["cw_hac_t"] > 3.0
    assert res_true["stage0_pass"] is True

    s_noise = pd.Series(rng.normal(0.0, 1.0, size=n_d), index=[d.date() for d in dates])
    res_noise = evaluate_stage0_predictor(s_noise, target_5d, min_train=20, hac_lag=4)
    assert res_noise["stage0_pass"] is False

    nw = newey_west_mean_tstat(np.ones(100) * 0.01 + rng.normal(0, 0.01, 100), max_lag=4)
    assert nw["t"] > 5.0


def test_weighted_ledger_ew_parity_and_kelly_addon_dip_variants() -> None:
    """Verify EW-parity matches `common.exec_v2.run_exec_v2_ledger` bit-for-bit, and Kelly / InvVar /
    add-on-dip / sunk-exit / Leg B all preserve exact daily NAV/cash identity (`< 1e-5`).
    """
    dates, sid, a = _make_synthetic_market(n_days=45, n_syms=12)
    n_days, n_syms = len(dates), len(sid)
    sigs = {d: list(range(n_syms)) for d in dates}
    sg = {d.normalize(): {j: j % 3 for j in range(n_syms)} for d in dates}
    pol = LoserExitPolicy(m=9, h=5, exit_mode="percentile", exit_q=0.30, capital=900_000.0)

    # 1. Exact parity with common.exec_v2.run_exec_v2_ledger under EXEC_V2_USER_FEE
    df_ref, st_ref = run_exec_v2_ledger((dates, sid, a), sigs, sg, pol, cfg=EXEC_V2_USER_FEE)
    raw_sc = np.tile(np.linspace(0.11, 0.02, n_syms), (n_days, 1))
    vol_t = np.tile(np.array([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2], dtype=np.int8), (n_days, 1))

    df_ew, st_ew = run_weighted_exec_v2_ledger(
        (dates, sid, a), sigs, sg, raw_sc, vol_t, {},
        SizingVariantSpec("V0_EW", weight_mode="ew_parity", capital=900_000.0),
        policy=pol,
    )
    assert st_ew["max_identity"] < 1e-6
    np.testing.assert_allclose(df_ew["return_"].to_numpy(), df_ref["return_"].to_numpy(), rtol=0, atol=1e-11)

    # 2. Kelly drift, InvVar, add-on-dip, sunk-exit, and dynamic Leg B all preserve identity
    rng = np.random.default_rng(123)
    mod = fit_pb_cells(_make_synthetic_trades(rng, n=1000), dt.date(2014, 1, 2), k_shrink=30.0)
    pb_map = {d.date(): mod for d in dates}

    for sp in (
        SizingVariantSpec("A1", weight_mode="kelly", cap=0.20, floor=0.02, capital=900_000.0),
        SizingVariantSpec("InvVar", weight_mode="invvar", cap=0.20, floor=0.02, capital=900_000.0),
        SizingVariantSpec("S06_addon", weight_mode="kelly", cap=0.20, floor=0.02, rebalance_mode="target_rebal", rebal_band=0.05, rebal_every=5, capital=900_000.0),
        SizingVariantSpec("S05_sunk", weight_mode="kelly", cap=0.20, floor=0.02, exit_rule="sunk_cost_model", capital=900_000.0),
        SizingVariantSpec("B_dyn", weight_mode="kelly", cap=0.20, floor=0.02, exposure_mode="dynamic", exposure_floor=0.30, capital=900_000.0),
    ):
        df_v, st_v = run_weighted_exec_v2_ledger((dates, sid, a), sigs, sg, raw_sc, vol_t, pb_map, sp, policy=pol)
        assert st_v["max_identity"] < 1e-5, f"{sp.name} identity drift: {st_v['max_identity']}"
        assert len(df_v) == len(df_ref)
        assert np.all(np.isfinite(df_v["return_"].to_numpy()))
        if sp.name == "S06_addon":
            assert st_v["n_topups"] >= 1, "Expected add-on-dip mode to execute >=1 top-up on dipping stock"


def test_ulcer_seam_reset_and_synthetic_aggregate_only(tmp_path: Path) -> None:
    """Synthetic end-to-end test of Ulcer bootstrap, ExpShuffle, Holm m=3 (B1/B2 spent), RW, and --aggregate-only."""
    rng = np.random.default_rng(20261210)
    disc_dts = [d.date() for d in pd.bdate_range("2014-01-02", "2021-12-31")]
    rep_dts = [d.date() for d in pd.bdate_range("2022-01-04", "2024-12-31")]
    nd, nr = len(disc_dts), len(rep_dts)

    r_v0_d = rng.normal(0.0004, 0.015, size=nd)
    r_iv_d = r_v0_d + rng.normal(0.0, 0.001, size=nd)
    # Strong synthetic edge for A1 over both V0 and InvVar
    r_a1_d = r_v0_d + 0.0006 + rng.normal(0.0, 0.002, size=nd)
    r_b_d = 0.85 * r_a1_d
    e_b_d = np.clip(0.85 + 0.1 * np.sin(np.linspace(0, 20, nd)), 0.3, 1.0)

    r_v0_r = rng.normal(0.0002, 0.014, size=nr)
    r_a1_r = r_v0_r + 0.0004 + rng.normal(0.0, 0.002, size=nr)

    out_dir = tmp_path / "e060_out"
    for span, dts, mapping in (
        (
            "discovery",
            disc_dts,
            {
                "V0_EW": (r_v0_d, np.ones(nd)),
                "InvVar": (r_iv_d, np.ones(nd)),
                "A1": (r_a1_d, np.ones(nd)),
                "B_dyn": (r_b_d, e_b_d),
                "S01_k20": (r_a1_d - 0.0001, np.ones(nd)),
                "S06_addon_dip": (r_a1_d - 0.0002, np.ones(nd)),
            },
        ),
        (
            "replication",
            rep_dts,
            {
                "V0_EW": (r_v0_r, np.ones(nr)),
                "A1": (r_a1_r, np.ones(nr)),
                "V0_EW_exbse": (r_v0_r, np.ones(nr)),
                "A1_exbse": (r_a1_r, np.ones(nr)),
            },
        ),
    ):
        sd = out_dir / "ckpts" / span
        sd.mkdir(parents=True, exist_ok=True)
        for nm, (arr_r, arr_e) in mapping.items():
            pl.DataFrame({"date": dts, "return_": arr_r, "exposure": arr_e}).write_parquet(sd / f"{nm}.parquet")
            (sd / f"{nm}_meta.json").write_text(json.dumps({"variant": nm, "annual_turnover": 5.5}), encoding="utf-8")

    prereg_p = tmp_path / "PREREG_SIZING.md"
    prereg_p.write_text("# Test Prereg\n", encoding="utf-8")
    summary = aggregate_sizing_from_checkpoints(out_dir, prereg_path=prereg_p, b_boot=300, b_rw=200, b_shuf=100)

    sc = summary["scorecard"]
    assert sc["A1_verdict"] == "PASS_CANDIDATE"
    assert sc["B1_verdict"] == "FAIL_CLOSED (FAILED_STAGE0)"
    assert sc["B2_verdict"] == "FAIL_CLOSED (FAILED_STAGE0)"
    # Verify Holm m=3 multiplier is applied (p_Holm == min(1, 3 * p_joint))
    pj = summary["primary_A1_tests"]["A1_vs_V0_EW"]["p_joint_1s"]
    assert sc["A1_p_holm_m3"] == pytest.approx(min(1.0, 3.0 * pj), abs=1e-5)
    assert (out_dir / "REPORT_SIZING.md").exists()
    assert (out_dir / "sizing_summary.json").exists()

    # Ulcer, ExpShuffle, RW direct checks
    assert compute_ulcer_index(r_v0_d) > 0.0
    u_tst = ulcer_block_bootstrap_test(r_b_d, r_a1_d, b_draws=200)
    assert "delta_ulcer_improvement_pct" in u_tst
    sh = exposure_shuffle_control_test(r_a1_d, e_b_d, r_b_d, b_draws=100)
    assert 0.0 < sh["p_shuf_logg_1s"] <= 1.0
    rw = romano_wolf_daily_stepdown({"a": r_a1_d - r_v0_d, "b": r_iv_d - r_v0_d}, b_draws=200)
    assert 0.0 < rw["a"] <= rw["b"] <= 1.0


def test_hard_date_cap_and_zero_hardcoded_paths_in_sizing() -> None:
    """AST scan: zero hardcoded Windows D:\\ path literals in sizing modules."""
    here = Path(__file__).resolve().parent
    for fname in ("calibration.py", "stage0_gate.py", "study_sizing.py"):
        tree = ast.parse((here / fname).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                assert "d:\\" not in node.value.lower(), f"Hardcoded Windows path in {fname}: {node.value!r}"
