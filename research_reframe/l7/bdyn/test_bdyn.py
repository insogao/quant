"""Unit tests for L7 S4 (E026 / I030) dynamic holding-count Module B (`l7/bdyn`)."""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import polars as pl

from research_reframe.common.ledger import LoserExitPolicy, prepare_market, run_loser_exit_ledger
from research_reframe.common.stats import romano_wolf_studentized_mean_diff
from research_reframe.l7.bdyn.indicators import (
    circular_shift_m_map,
    compute_panic_indicators,
    map_state_to_m,
)


def _make_synth_panel(n_days: int = 320, n_syms: int = 30, seed: int = 123) -> tuple[pl.DataFrame, pl.DataFrame]:
    rng = np.random.default_rng(seed)
    dates: list[dt.date] = []
    d = dt.date(2021, 1, 4)
    while len(dates) < n_days:
        if d.weekday() < 5:
            dates.append(d)
        d += dt.timedelta(days=1)

    mkt = rng.normal(0.0, 0.012, size=n_days)
    # Inject a high-vol panic stretch in the middle when long enough
    if n_days >= 210:
        mkt[180:210] = rng.normal(-0.015, 0.035, size=30)

    rows = []
    pred_rows = []
    for s_i in range(n_syms):
        sym = f"000{s_i:03d}.XSHE"
        px = 10.0 + 0.15 * s_i
        for ti, dt_v in enumerate(dates):
            prev_c = px
            r = float(np.clip(mkt[ti] + rng.normal(0.0, 0.015), -0.099, 0.099))
            op = round(prev_c * (1.0 + 0.2 * r), 2)
            cl = round(prev_c * (1.0 + r), 2)
            hi = round(max(op, cl) * 1.01, 2)
            lo = round(min(op, cl) * 0.99, 2)
            px = cl
            rows.append(
                {
                    "date": dt_v,
                    "symbol": sym,
                    "day_id": ti,
                    "open": op,
                    "high": hi,
                    "low": lo,
                    "close": cl,
                    "prev_close": prev_c,
                    "factor": 1.0,
                    "vol20": 0.02,
                    "size_proxy": 5e7,
                    "amount": 5e7,
                    "suspect_action": 0,
                    "ret1": cl / prev_c - 1.0,
                }
            )
            # Monotonic score: symbol 0 highest, symbol n_syms-1 lowest
            pred_rows.append({"date": dt_v, "symbol": sym, "prediction": float(n_syms - s_i) + rng.normal(0.0, 0.01)})

    return pl.DataFrame(rows), pl.DataFrame(pred_rows)


def test_panic_indicators_strictly_causal_zero_future_leakage() -> None:
    panel1, _ = _make_synth_panel(n_days=320, n_syms=15, seed=7)
    dates = sorted(panel1["date"].unique().to_list())
    cutoff = dates[260]

    # Massively corrupt ALL data strictly after `cutoff`
    panel2 = panel1.with_columns(
        pl.when(pl.col("date") > pl.lit(cutoff)).then(pl.col("ret1") * -4.0 - 0.09).otherwise(pl.col("ret1")).alias("ret1"),
        pl.when(pl.col("date") > pl.lit(cutoff)).then(pl.col("close") * 0.90).otherwise(pl.col("close")).alias("close"),
    )
    ind1 = compute_panic_indicators(panel1, pct_window=200, min_valid_pct=80)
    ind2 = compute_panic_indicators(panel2, pct_window=200, min_valid_pct=80)

    s1 = ind1.filter(pl.col("date") <= pl.lit(cutoff))
    s2 = ind2.filter(pl.col("date") <= pl.lit(cutoff))
    for col in ("I1_pct", "I2_pct", "I3_pct", "I4_pct", "I1_state", "I2_state", "I3_state", "I4_state"):
        assert s1[col].equals(s2[col]), f"Future leakage detected in {col}"

    # Verify circular shift preserves exact mean M and switch count
    m_map, meta = map_state_to_m(ind1, "I1", "concentrate", start_date=dates[200], end_date=dates[-1])
    sh = circular_shift_m_map(m_map, 25)
    assert abs(np.mean(list(m_map.values())) - np.mean(list(sh.values()))) < 1e-12
    v1 = np.array([m_map[k] for k in sorted(m_map)])
    v2 = np.array([sh[k] for k in sorted(sh)])
    # Circular switch count (including wrap-around) is strictly invariant
    c1 = int(np.sum(v1 != np.roll(v1, 1)))
    c2 = int(np.sum(v2 != np.roll(v2, 1)))
    assert c1 == c2 and meta["n_missing"] == 0


def test_dynamic_m_constant_exact_equivalence_and_mode_a_b_accounting() -> None:
    panel, pred = _make_synth_panel(n_days=90, n_syms=30, seed=11)
    dates = sorted(panel["date"].unique().to_list())
    prepared = prepare_market(panel.select("date", "symbol", "day_id", "open", "high", "low", "close", "factor", "vol20", "size_proxy", "amount", "prev_close", "suspect_action"))

    # 1. Constant m_by_date = 15 MUST match m_by_date = None bit-for-bit!
    pol_const = LoserExitPolicy(m=15, h=5, exit_mode="percentile", exit_q=0.30, capital=1e6, costfree=False)
    d_none, t_none, st_none = run_loser_exit_ledger(None, pred, pol_const, prepared=prepared, record=True)
    m_const = {pd.Timestamp(d).normalize(): 15 for d in dates}
    d_eq, t_eq, st_eq = run_loser_exit_ledger(None, pred, pol_const, prepared=prepared, record=True, m_by_date=m_const)
    assert np.max(np.abs(d_none["nav"].to_numpy() - d_eq["nav"].to_numpy())) == 0.0
    assert abs(st_eq["final_asset_pnl_identity_error"]) < 1e-5

    # 2. Mode (a): dynamic M_t shrinking 20 -> 8 -> growing 20 stays fully invested and closes accounting!
    m_dyn = {}
    for idx_d, d in enumerate(dates):
        m_dyn[pd.Timestamp(d).normalize()] = 20 if idx_d < 30 else (8 if idx_d < 60 else 20)
    pol_a = LoserExitPolicy(m=15, h=5, exit_mode="percentile", exit_q=0.30, capital=1e6, sizing_denom=None)
    d_a, t_a, st_a = run_loser_exit_ledger(None, pred, pol_a, prepared=prepared, record=True, m_by_date=m_dyn)
    assert st_a["max_cash_identity_error"] < 1e-6
    assert abs(st_a["final_asset_pnl_identity_error"]) < 1e-4
    # In the shrink regime (days 35..58), held positions <= 8 and Mode (a) stays mostly invested (cash < 15%)
    shrink_slice = d_a.iloc[36:58]
    assert int(shrink_slice["positions"].max()) <= 8
    assert float(shrink_slice["cash_frac"].mean()) < 0.15
    # In the grow-back regime (days 66..85), positions grow back toward 20
    grow_slice = d_a.iloc[66:85]
    assert int(grow_slice["positions"].max()) >= 16
    assert float(grow_slice["cash_frac"].mean()) < 0.15

    # 3. Mode (b): cash-scaled (sizing_denom=20) -> when M_t=8, exposure ~ 8/20 = 40% (cash ~ 60%)!
    pol_b = LoserExitPolicy(m=15, h=5, exit_mode="percentile", exit_q=0.30, capital=1e6, sizing_denom=20)
    d_b, t_b, st_b = run_loser_exit_ledger(None, pred, pol_b, prepared=prepared, record=True, m_by_date=m_dyn)
    assert st_b["max_cash_identity_error"] < 1e-6
    assert abs(st_b["final_asset_pnl_identity_error"]) < 1e-4
    shrink_b = d_b.iloc[36:58]
    assert int(shrink_b["positions"].max()) <= 8
    assert 0.45 < float(shrink_b["cash_frac"].mean()) < 0.75


def test_romano_wolf_studentized_mean_diff() -> None:
    rng = np.random.default_rng(42)
    T = 400
    K = 8
    d_mat = rng.normal(0.0, 0.005, size=(K, T))
    d_mat[0] += 0.0020  # strong true positive signal in cell 0
    res = romano_wolf_studentized_mean_diff(d_mat, mean_block=10.0, n_boot=1000, seed=7, one_sided=True)
    assert res["rw_p"].shape == (K,)
    assert np.all(res["rw_p"] >= res["raw_p_boot"] - 1e-12)
    assert res["rw_p"][0] < 0.01
