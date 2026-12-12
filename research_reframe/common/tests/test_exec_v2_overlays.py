"""COMBO risk overlays in `run_exec_v2_ledger` (L8, 2026-12-11): `m_by_date` exposure scaling and
`group_by_date` + `group_cap` group holding caps. Both default None and must be bit-identical when inert."""
from __future__ import annotations

import numpy as np
import pandas as pd

from research_reframe.common.exec_v2 import EXEC_V2_DEFAULT, run_exec_v2_ledger
from research_reframe.common.ledger import LoserExitPolicy


def _market(n_days: int = 60, n_syms: int = 12, seed: int = 0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2016-03-01", periods=n_days)
    syms = [f"{600000 + j:06d}.XSHG" for j in range(n_syms)]
    sid = {s: j for j, s in enumerate(syms)}
    ret = rng.normal(0.0, 0.015, size=(n_days, n_syms))
    close = 10.0 * np.exp(np.cumsum(ret, axis=0))
    prev = np.vstack([np.full((1, n_syms), 10.0), close[:-1]])
    opn = prev * np.exp(rng.normal(0.0, 0.004, size=(n_days, n_syms)))
    a = {
        "open": opn, "close": close,
        "high": np.maximum(opn, close) * 1.005, "low": np.minimum(opn, close) * 0.995,
        "amount": np.full((n_days, n_syms), 5e7), "prev_close": prev, "reference_close": prev,
        "factor": np.ones((n_days, n_syms)), "vol20": np.full((n_days, n_syms), 0.02),
        "size_proxy": np.full((n_days, n_syms), 5e7), "suspect_action": np.zeros((n_days, n_syms), dtype=np.int8),
    }
    sigs = {d: list(rng.permutation(n_syms)) for d in dates[:-1]}
    sg_map = {d.normalize(): {j: 1 for j in range(n_syms)} for d in dates}
    return (dates, sid, a), sigs, sg_map


POL = LoserExitPolicy(m=6, h=3, exit_mode="percentile", exit_q=0.30, capital=1e6)


def _held_counts(prepared, sigs, sg_map, **kw):
    held: list[int] = []

    def rec(ti, pos, _a, _aux):
        held.append(len(pos))
        return []

    df, st = run_exec_v2_ledger(prepared, sigs, sg_map, POL, cfg=EXEC_V2_DEFAULT, overlay_day_end_fn=rec, **kw)
    return df, st, held


def test_inert_overlays_bit_identical() -> None:
    prepared, sigs, sg_map = _market()
    dates = prepared[0]
    df0, st0 = run_exec_v2_ledger(prepared, sigs, sg_map, POL, cfg=EXEC_V2_DEFAULT)
    df1, st1 = run_exec_v2_ledger(prepared, sigs, sg_map, POL, cfg=EXEC_V2_DEFAULT, m_by_date={d: POL.m for d in dates})
    df2, _ = run_exec_v2_ledger(
        prepared, sigs, sg_map, POL, cfg=EXEC_V2_DEFAULT,
        group_by_date={d: {j: "g" for j in range(12)} for d in dates}, group_cap=POL.m,
    )
    for df in (df1, df2):
        assert np.array_equal(df0["return_"].to_numpy(), df["return_"].to_numpy())
        assert np.array_equal(df0["nav"].to_numpy(), df["nav"].to_numpy())
    assert st1["exposure_trims"] == 0


def test_m_by_date_zero_liquidates_then_restores() -> None:
    prepared, sigs, sg_map = _market()
    dates = prepared[0]
    off = set(dates[20:30])
    m_map = {d: (0 if d in off else POL.m) for d in dates}
    _, st, held = _held_counts(prepared, sigs, sg_map, m_by_date=m_map)
    _, _, held0 = _held_counts(prepared, sigs, sg_map)
    first = int(dates.get_indexer([min(sigs)])[0])
    # signal date 20 -> executed on day 21; positions bought on day 21-? cannot exist; all live names sold on day 21
    k21 = 21 - first
    assert held0[k21] > 0
    assert all(h == 0 for h in held[k21 : 31 - first]), held[k21 : 31 - first]
    assert st["exposure_trims"] > 0
    assert max(held[31 - first :]) > 0  # re-enters after the state turns back on
    assert st["max_identity"] < 1e-5


def test_m_by_date_half_caps_count_not_ticket_size() -> None:
    prepared, sigs, sg_map = _market(seed=3)
    dates = prepared[0]
    m_map = {d: POL.m // 2 for d in dates}
    df, st, held = _held_counts(prepared, sigs, sg_map, m_by_date=m_map)
    assert max(held) <= POL.m // 2
    eq = 1.0 - df["cash"].to_numpy() / df["nav"].to_numpy() if "cash" in df.columns else None
    if eq is not None:  # exposure ~ half (ticket stays NAV/M)
        assert np.nanmax(eq[5:]) <= 0.5 + 0.08


def test_group_cap_limits_new_buys() -> None:
    prepared, sigs, sg_map = _market(seed=5)
    dates = prepared[0]
    groups = {d: {j: ("A" if j < 8 else "B") for j in range(12)} for d in dates}
    _, st, _ = _held_counts(prepared, sigs, sg_map, group_by_date=groups, group_cap=2)
    held_by_group: list[int] = []

    def rec(ti, pos, _a, _aux):
        held_by_group.append(sum(1 for s in pos if s < 8))
        return []

    run_exec_v2_ledger(prepared, sigs, sg_map, POL, cfg=EXEC_V2_DEFAULT, overlay_day_end_fn=rec, group_by_date=groups, group_cap=2)
    assert max(held_by_group) <= 2
    assert st["group_cap_skips"] > 0


def test_exec_price_fn_none_is_bit_identical_and_override_applies() -> None:
    prepared, sigs, sg_map = _market(seed=11)
    df0, _ = run_exec_v2_ledger(prepared, sigs, sg_map, POL, cfg=EXEC_V2_DEFAULT)
    df1, st1 = run_exec_v2_ledger(prepared, sigs, sg_map, POL, cfg=EXEC_V2_DEFAULT, exec_price_fn=lambda i, s, side: None)
    assert np.array_equal(df0["return_"].to_numpy(), df1["return_"].to_numpy())
    assert st1["exec_fn_buys"] == 0 and st1["exec_fn_sells"] == 0
    a = prepared[2]
    # sells executed 1% above the open, buys 1% below: strictly better than the open-execution book
    better = lambda i, s, side: float(a["open"][i, s]) * (1.01 if side == "sell" else 0.99)  # noqa: E731
    df2, st2 = run_exec_v2_ledger(prepared, sigs, sg_map, POL, cfg=EXEC_V2_DEFAULT, exec_price_fn=better)
    assert st2["exec_fn_buys"] > 0 and st2["exec_fn_sells"] > 0 and st2["max_identity"] < 1e-5
    assert df2["nav"].iloc[-1] > df0["nav"].iloc[-1]
    # NaN = blocked at the intraday time: no buys at all
    df3, st3 = run_exec_v2_ledger(prepared, sigs, sg_map, POL, cfg=EXEC_V2_DEFAULT, exec_price_fn=lambda i, s, side: float("nan") if side == "buy" else None)
    assert st3["exec_fn_blocked_buys"] > 0 and st3["trades"] == 0
