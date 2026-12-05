"""Unit tests for L7 Module MA (I024 / E022): grid count, open-split math, no look-ahead, R1==TSMOM."""
from __future__ import annotations

import numpy as np

from research_reframe.l7.ma.run_ma import (
    MACell,
    apply_open_execution,
    build_ma_grid,
    causal_sma,
    compute_signal_exposure,
)


def test_exact_112_unique_cells_and_primary_in_grid() -> None:
    cells = build_ma_grid()
    assert len(cells) == 112
    assert len({c.cell_id for c in cells}) == 112
    assert sum(1 for c in cells if c.family == "R1") == 48
    assert sum(1 for c in cells if c.family == "R2") == 16
    assert sum(1 for c in cells if c.family == "R3") == 48
    assert MACell("R1", 5, 20, 0.5, "sg0") in cells


def test_r1_equals_dual_tsmom_mathematically() -> None:
    rng = np.random.default_rng(7)
    nav = np.cumprod(1.0 + rng.normal(0.0, 0.015, size=200))
    cell = MACell("R1", 5, 20, 0.5, "sg0")
    e_r1 = compute_signal_exposure(nav, cell)

    # Exact dual TSMOM: P[t] < P[t-5] AND P[t] < P[t-20]
    e_ts = np.full_like(e_r1, np.nan)
    for t in range(20, len(nav)):
        cond = (nav[t] < nav[t - 5]) and (nav[t] < nav[t - 20])
        e_ts[t] = 0.5 if cond else 1.0

    valid = np.isfinite(e_r1)
    assert np.all(valid[20:]) and not np.any(valid[:20])
    assert np.array_equal(e_r1[20:], e_ts[20:])


def test_open_execution_no_lookahead_and_split_math() -> None:
    # Construct deterministic series with a single exposure switch from 1.0 -> 0.5 at day 30 open
    n = 40
    target_e = np.ones(n, dtype=np.float64)
    target_e[29:] = 0.5  # Signal computed at close of day 29 -> executes at day 30 open (lag=1)

    r_on = np.full(n, 0.01, dtype=np.float64)
    r_id = np.full(n, -0.02, dtype=np.float64)
    r_c2c = (1.0 + r_on) * (1.0 + r_id) - 1.0

    eval_mask = np.zeros(n, dtype=bool)
    eval_mask[25:] = True

    ex1 = apply_open_execution(target_e, r_c2c, r_on, r_id, eval_mask, lag=1, cost_bps=20.0)
    # Day 29 is index 4 in eval_mask (29-25): signal flipped at close 29, NOT yet active on day 29!
    assert ex1["e_old"][4] == 1.0 and ex1["e_new"][4] == 1.0 and not ex1["switched"][4]
    assert np.isclose(ex1["net_ret"][4], r_c2c[29])

    # Day 30 is index 5: enters with e_old=1.0 overnight, switches at open to e_new=0.5, pays 20bp * 0.5 = 10bp
    assert ex1["e_old"][5] == 1.0 and ex1["e_new"][5] == 0.5 and ex1["switched"][5]
    expected_day30 = (1.0 + 1.0 * 0.01) * (1.0 + 0.5 * (-0.02)) - 1.0 - 0.0020 * 0.5
    assert np.isclose(ex1["net_ret"][5], expected_day30, atol=1e-12)

    # Day 31 is index 6: stays at 0.5, zero cost, pure 0.5 * r_c2c
    assert ex1["e_old"][6] == 0.5 and ex1["e_new"][6] == 0.5 and not ex1["switched"][6]
    assert np.isclose(ex1["net_ret"][6], 0.5 * r_c2c[31], atol=1e-12)

    # Lag=2 check: switch happens at day 31 (index 6), NOT day 30 (index 5)
    ex2 = apply_open_execution(target_e, r_c2c, r_on, r_id, eval_mask, lag=2, cost_bps=20.0)
    assert not ex2["switched"][5] and ex2["switched"][6]


def test_no_future_leakage_in_causal_sma() -> None:
    rng = np.random.default_rng(99)
    nav1 = np.cumprod(1.0 + rng.normal(0.0, 0.01, size=100))
    nav2 = nav1.copy()
    nav2[51:] *= 10.0  # Massive shock strictly AFTER day 50
    for fam, s in (("R1", 5), ("R2", None), ("R3", 5)):
        e1 = compute_signal_exposure(nav1, MACell(fam, s, 20, 0.5, "sg0"))
        e2 = compute_signal_exposure(nav2, MACell(fam, s, 20, 0.5, "sg0"))
        assert np.array_equal(e1[:51], e2[:51], equal_nan=True)
