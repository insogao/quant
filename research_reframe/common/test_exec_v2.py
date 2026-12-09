"""Unit & contract tests for canonical shared `research_reframe/common/exec_v2.py`."""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import polars as pl
import pytest

from research_reframe.common.config import PANEL_PATH
from research_reframe.common.data import is_bse_expr, load_truncated_panel, trim_panel_to_work_window
from research_reframe.common.exec_v2 import (
    BSE_LAUNCH_DATE,
    EXEC_V1_LEGACY,
    EXEC_V2_DEFAULT,
    EXEC_V2_NEARLIMIT50,
    EXEC_V2_VWAP5,
    ExecV2Config,
    at_limit_exec_v2,
    build_exec_v2_aux_arrays,
    compute_stale_exit_cashflow,
    is_buy_blocked_exec_v2,
    is_near_limit_exec_v2,
    is_sell_blocked_exec_v2,
    near_limit_crn_u,
    run_exec_v2_ledger,
    statutory_limit_rate,
)
from research_reframe.common.ledger import LoserExitPolicy, prepare_market
from research_reframe.l7.dr.DR11.run_dr11 import build_causal_sg_map, run_tercile_constrained_b_ledger
from research_reframe.l7.dr.dr_utils import precompute_signals_map
from research_reframe.l7.nnopt.l1_surface_and_report_w import PREDS_DIR


def test_at_limit_exec_v2_all_regimes() -> None:
    # 1. ChiNext 2020-08-24 switch
    assert statutory_limit_rate("300001.XSHE", "2020-08-21") == 0.10
    assert statutory_limit_rate("300001.XSHE", "2020-08-24") == 0.20
    assert at_limit_exec_v2("300001.XSHE", "2020-08-21", 11.00, 10.00, up=True) is True
    assert at_limit_exec_v2("300001.XSHE", "2020-08-24", 11.00, 10.00, up=True) is False
    assert at_limit_exec_v2("300001.XSHE", "2020-08-24", 12.00, 10.00, up=True) is True

    # 2. 302* codes treated as ChiNext (20% post-2020-08-24)
    assert statutory_limit_rate("302132.XSHE", "2023-05-10") == 0.20
    assert at_limit_exec_v2("302132.XSHE", "2023-05-10", 11.00, 10.00, up=True) is False
    assert at_limit_exec_v2("302132.XSHE", "2023-05-10", 12.00, 10.00, up=True) is True
    assert at_limit_exec_v2("302132.XSHE", "2023-05-10", 8.00, 10.00, up=False) is True

    # 3. STAR 20%
    assert statutory_limit_rate("688001.XSHG", "2022-05-10") == 0.20
    assert at_limit_exec_v2("688001.XSHG", "2022-05-10", 12.00, 10.00, up=True) is True
    assert at_limit_exec_v2("688001.XSHG", "2022-05-10", 11.00, 10.00, up=True) is False

    # 4. BSE 30% & pre-launch NEEQ uncapped/dropped
    assert statutory_limit_rate("830799.XBSE", "2021-11-12") is None
    assert statutory_limit_rate("830799.XBSE", "2021-11-15") == 0.30
    assert at_limit_exec_v2("830799.XBSE", "2021-11-15", 13.00, 10.00, up=True) is True
    assert at_limit_exec_v2("920001.XBSE", "2024-06-01", 7.00, 10.00, up=False) is True

    # 5. Board/ST-specific rates (NOT the [.05, .10] union!)
    assert at_limit_exec_v2("600000.XSHG", "2023-06-01", 10.50, 10.00, up=True, is_st=False) is False
    assert at_limit_exec_v2("600000.XSHG", "2023-06-01", 9.50, 10.00, up=False, is_st=False) is False
    assert at_limit_exec_v2("600000.XSHG", "2023-06-01", 10.50, 10.00, up=True, is_st=True) is True
    assert at_limit_exec_v2("600000.XSHG", "2023-06-01", 9.50, 10.00, up=False, is_st=True) is True
    assert at_limit_exec_v2("600000.XSHG", "2023-06-01", 11.00, 10.00, up=True, is_st=False) is True

    # 6. Uncapped IPO days
    assert at_limit_exec_v2("603999.XSHG", "2023-06-01", 11.00, 10.00, up=True, ipo_age_days=4, ipo_pre_2020=False) is False
    assert at_limit_exec_v2("603999.XSHG", "2023-06-01", 11.00, 10.00, up=True, ipo_age_days=5, ipo_pre_2020=False) is True
    assert at_limit_exec_v2("603999.XSHG", "2022-06-01", 11.00, 10.00, up=True, ipo_age_days=1, ipo_pre_2020=False) is True
    assert at_limit_exec_v2("688999.XSHG", "2022-06-01", 12.00, 10.00, up=True, ipo_age_days=4, ipo_pre_2020=False) is False
    assert at_limit_exec_v2("830999.XBSE", "2023-06-01", 13.00, 10.00, up=True, ipo_age_days=0, ipo_pre_2020=False) is False
    assert at_limit_exec_v2("830999.XBSE", "2023-06-01", 13.00, 10.00, up=True, ipo_age_days=1, ipo_pre_2020=False) is True


def test_single_bar_buy_sell_block_helpers_and_stale_cashflow() -> None:
    # EXEC_v2 blocks NON-one-price limit-down open sells (high != low, open == limit-down)
    blk_s, reason_s = is_sell_blocked_exec_v2(
        "600000.XSHG", "2023-06-01", open_px=9.00, high_px=9.40, low_px=9.00, reference_close=10.00, amount=1e7
    )
    assert blk_s is True and reason_s == "sell_opening_lower_blocked"

    # EXEC_v2 blocks NON-one-price limit-up open buys
    blk_b, reason_b = is_buy_blocked_exec_v2(
        "600000.XSHG", "2023-06-01", open_px=11.00, high_px=11.00, low_px=10.60, reference_close=10.00, amount=1e7
    )
    assert blk_b is True and reason_b == "buy_opening_upper"

    # Non-ST main board opening at exact -5% is NOT blocked under EXEC_v2
    blk_s5, _ = is_sell_blocked_exec_v2(
        "600000.XSHG", "2023-06-01", open_px=9.50, high_px=9.50, low_px=9.50, reference_close=10.00, amount=1e7, is_st=False
    )
    assert blk_s5 is False

    # Stale cashflow identity (default -50% haircut)
    rec, loss = compute_stale_exit_cashflow(12345.67, haircut=0.50)
    assert rec == pytest.approx(6172.835)
    assert loss == pytest.approx(6172.835)
    assert rec + loss == pytest.approx(12345.67)

    # Near-limit check
    assert is_near_limit_exec_v2("600000.XSHG", "2023-06-01", 10.92, 10.00, up=True) is True
    assert is_near_limit_exec_v2("600000.XSHG", "2023-06-01", 10.50, 10.00, up=True) is False


_SKIP_NO_SOURCE_PANEL = pytest.mark.skipif(
    not PANEL_PATH.exists(),
    reason="source panel (contains ≥2025 data) is local-only by data policy",
)


@_SKIP_NO_SOURCE_PANEL
def test_truncated_panel_drops_pre_launch_neeq_bse_rows() -> None:
    df = load_truncated_panel(use_cache=True, columns=["symbol", "date", "is_bse"])
    assert df["date"].max() <= dt.date(2024, 12, 31)
    n_pre_bse = df.filter(is_bse_expr("symbol") & (pl.col("date") < pl.lit(BSE_LAUNCH_DATE))).height
    assert n_pre_bse == 0, f"Found {n_pre_bse} pre-2021-11-15 BSE rows in load_truncated_panel!"


@_SKIP_NO_SOURCE_PANEL
def test_exec_v2_ledger_legacy_parity_and_v2_presets() -> None:
    s0, s1 = dt.date(2022, 1, 4), dt.date(2022, 3, 31)
    cols = [
        "symbol", "date", "open", "high", "low", "close", "amount", "prev_close",
        "factor", "vol20", "size_proxy", "size_group", "suspect_action",
        "st_proxy", "ipo_age_days", "ipo_pre_2020",
    ]
    p = load_truncated_panel(use_cache=True, columns=cols)
    pw = trim_panel_to_work_window(p, dt.date(2021, 12, 1)).filter(pl.col("date") <= pl.lit(s1))
    prepared = prepare_market(pw)
    dates, sid, _ = prepared
    sg_map = build_causal_sg_map(pw, sid)
    aux = build_exec_v2_aux_arrays(pw, dates, sid)
    pred = pl.read_parquet(PREDS_DIR / "L1_expanding_M.parquet").filter(
        (pl.col("date") >= pl.lit(s0)) & (pl.col("date") <= pl.lit(s1))
    )
    sigs = precompute_signals_map(pred, sid)
    pol = LoserExitPolicy(m=100, h=5, exit_mode="percentile", exit_q=0.30, capital=1e6)

    # 1. EXEC_V1_LEGACY matches run_tercile_constrained_b_ledger bit-for-bit
    df_ref, _ = run_tercile_constrained_b_ledger(prepared, sigs, sg_map, pol, tercile_caps=(33, 33, 34))
    cfg_leg = ExecV2Config(
        tercile_caps=(33, 33, 34),
        stale_days=None,
        stale_haircut=1.0,
        at_limit_mode="legacy_v2",
        block_opening_limit_sell=False,
    )
    df_leg, st_leg = run_exec_v2_ledger(prepared, sigs, sg_map, pol, cfg=cfg_leg, aux=aux)
    assert np.max(np.abs(df_ref["return_"].to_numpy() - df_leg["return_"].to_numpy())) < 1e-12
    assert st_leg["max_identity"] < 1e-6

    # 2. EXEC_V2_DEFAULT & mandatory lenses run cleanly with exact NAV identity
    for preset in (EXEC_V2_DEFAULT, EXEC_V2_VWAP5, EXEC_V2_NEARLIMIT50):
        df_v2, st_v2 = run_exec_v2_ledger(prepared, sigs, sg_map, pol, cfg=preset, aux=aux)
        assert len(df_v2) == len(df_ref)
        assert st_v2["max_identity"] < 1e-5
        assert np.all(np.isfinite(df_v2["return_"].to_numpy()))


def _make_synthetic_market(
    n_days: int,
    symbols: list[str],
    *,
    base_px: float = 10.0,
) -> tuple[pd.DatetimeIndex, dict[str, int], dict[str, np.ndarray]]:
    dates = pd.bdate_range("2015-05-04", periods=n_days)
    sid = {s: j for j, s in enumerate(symbols)}
    shape = (n_days, len(symbols))
    a: dict[str, np.ndarray] = {
        "open": np.full(shape, base_px, dtype=np.float64),
        "high": np.full(shape, base_px * 1.02, dtype=np.float64),
        "low": np.full(shape, base_px * 0.99, dtype=np.float64),
        "close": np.full(shape, base_px * 1.01, dtype=np.float64),
        "amount": np.full(shape, 5e7, dtype=np.float64),
        "prev_close": np.full(shape, base_px, dtype=np.float64),
        "reference_close": np.full(shape, base_px, dtype=np.float64),
        "factor": np.ones(shape, dtype=np.float64),
        "vol20": np.full(shape, 0.02, dtype=np.float64),
        "size_proxy": np.full(shape, 5e7, dtype=np.float64),
        "suspect_action": np.zeros(shape, dtype=np.int8),
    }
    return dates, sid, a


def test_overlay_exit_hook_day3_limitdown_suspension_tplus1_and_off_parity() -> None:
    """§0.1: verify day t+3 exit bypassing `due`, no t+1 exit, limit-down carry, suspension carry,
    5-day re-entry cooldown, entry-only exclusion, and bit-parity when overlay is off.
    """
    syms = ["600001.XSHG", "600002.XSHG", "600003.XSHG", "600004.XSHG", "600005.XSHG"]
    dates, sid, a = _make_synthetic_market(25, syms, base_px=10.0)
    # 600001 (idx 0): flat/slightly down on entry+2 (i=3) -> P1b triggers at close(i=3), sells open(i=4 = entry+3)
    a["close"][3, 0] = 9.95
    # 600002 (idx 1): triggers on i=1 (entry day) -> must NOT sell on i=1 (T+1), tries open(i=2) which is limit-down -> carries to open(i=3)!
    a["reference_close"][2, 1] = 10.00
    a["open"][2, 1] = 9.00
    a["high"][2, 1] = 9.30
    a["low"][2, 1] = 9.00
    a["close"][2, 1] = 9.10
    # 600003 (idx 2): triggers on i=2 -> suspended on i=3 (amount=0) -> carries and sells open(i=4)!
    a["amount"][3, 2] = 0.0
    a["open"][3, 2] = 10.0

    sigs = {d: [0, 1, 2, 3, 4] for d in dates}
    sg_map = {d.normalize(): {j: 1 for j in range(5)} for d in dates}
    pol = LoserExitPolicy(m=3, h=5, exit_mode="percentile", exit_q=0.30, capital=3e5)

    def _overlay_exit(i_day: int, sym_idx: int, pos: dict, arrs: dict, aux_d: dict):
        # 600001: P1b at entry_i + 2 (day 3 = t+3 -> sells open of t+4 = entry_i + 3)
        if sym_idx == 0 and i_day - pos["entry_i"] == 2:
            c_adj = float(arrs["close"][i_day, sym_idx]) * float(arrs["factor"][i_day, sym_idx])
            if c_adj <= pos["entry_fill_adj"]:
                return "p1b_norise"
        # 600002: trigger on entry day (i_day == entry_i == 1) -> must NOT sell on i=1 (T+1)
        if sym_idx == 1 and i_day == pos["entry_i"]:
            return "p1a_t1_trigger"
        # 600003: trigger on i_day == entry_i + 1 (i=2) -> suspended on i=3, sells i=4
        if sym_idx == 2 and i_day == pos["entry_i"] + 1:
            return "p1a_susp_carry"
        return False

    cfg_ov = ExecV2Config(overlay_cooldown_days=5, record_positions=True, record_trades=True)
    df_ov, st_ov = run_exec_v2_ledger((dates, sid, a), sigs, sg_map, pol, cfg=cfg_ov, overlay_exit_fn=_overlay_exit)
    assert st_ov["max_identity"] < 1e-6
    pos_df = st_ov["positions_df"]
    first_exits = pos_df.groupby("symbol").first()
    # 600001 entered at i=1, due=6, exited via P1b at i=4 (entry+3, bypassing due=6!)
    assert int(first_exits.loc["600001.XSHG", "entry_i"]) == 1
    assert int(first_exits.loc["600001.XSHG", "exit_i"]) == 4
    assert first_exits.loc["600001.XSHG", "exit_reason"] == "overlay:p1b_norise"
    # 600002 entered at i=1, triggered end of i=1, blocked limit-down on i=2, filled i=3 (strictly T+1 & carried!)
    assert int(first_exits.loc["600002.XSHG", "exit_i"]) == 3
    assert st_ov["blocked_sell"] >= 1
    # 600003 entered at i=1, triggered end of i=2, suspended i=3, carried and filled i=4!
    assert int(first_exits.loc["600003.XSHG", "exit_i"]) == 4
    # Re-entry cooldown: 600001 exited i=4 -> cooldown until i=9 -> skipped at review i=6!
    buys_0 = st_ov["trades_df"]
    buys_0 = buys_0[(buys_0["symbol"] == "600001.XSHG") & (buys_0["side"] == "buy")]
    assert len(buys_0) == 1 or (dates.get_indexer([buys_0.iloc[1]["date"]])[0] >= 9)
    assert st_ov["cooldown_skips"] >= 1

    # Entry-only exclusion must NOT force-sell already held symbol when its mask turns True
    mask = np.zeros((25, 5), dtype=bool)
    mask[2:, 0] = True  # Exclude 600001 from new buys from day 2 onward (after bought on day 1)
    cfg_eo = ExecV2Config(entry_only_exclusions=True, record_positions=True)
    df_eo, st_eo = run_exec_v2_ledger((dates, sid, a), sigs, sg_map, pol, cfg=cfg_eo, buy_exclude_mask=mask)
    assert st_eo["max_identity"] < 1e-6
    # 600001 stays ranked #1 so it is NEVER force-sold on review days despite mask=True!
    assert len(st_eo["positions_df"]) == 0 or "600001.XSHG" not in set(st_eo["positions_df"]["symbol"])

    # Overlay OFF matches baseline call bit-for-bit
    df_off1, _ = run_exec_v2_ledger((dates, sid, a), sigs, sg_map, pol, cfg=EXEC_V2_DEFAULT)
    df_off2, _ = run_exec_v2_ledger((dates, sid, a), sigs, sg_map, pol, cfg=EXEC_V2_DEFAULT, overlay_exit_fn=None)
    np.testing.assert_array_equal(df_off1["return_"].to_numpy(), df_off2["return_"].to_numpy())


def test_suspension_seen_stale_identical_for_omitted_vs_zero_filled_2015_wave() -> None:
    """§0.2: 2015-style >60d mass suspension must trigger stale write-off identically whether
    suspended rows are omitted (NaN) or zero-filled (finite close, amount=0).
    """
    syms = ["600010.XSHG", "600011.XSHG", "600012.XSHG", "600013.XSHG"]
    dates, sid, a_omit = _make_synthetic_market(90, syms, base_px=12.0)
    _, _, a_zero = _make_synthetic_market(90, syms, base_px=12.0)

    # Suspend symbols 0 & 1 for 70 consecutive trading days starting at i=5 (last traded i=4)
    # Stale exit must fire at i = 4 + 60 = 64 in BOTH cases!
    for s_idx in (0, 1):
        # Case A: omitted rows (NaN)
        for col in ("open", "high", "low", "close", "amount"):
            a_omit[col][5:75, s_idx] = np.nan
        # Case B: zero-filled rows (finite carried close/open, amount=0)
        a_zero["amount"][5:75, s_idx] = 0.0
        for col in ("open", "high", "low", "close"):
            a_zero[col][5:75, s_idx] = float(a_zero["close"][4, s_idx])

    sigs = {d: [0, 1, 2, 3] for d in dates}
    sg_map = {d.normalize(): {j: 1 for j in range(4)} for d in dates}
    pol = LoserExitPolicy(m=4, h=5, exit_mode="percentile", exit_q=0.30, capital=4e5)

    df_omit, st_omit = run_exec_v2_ledger((dates, sid, a_omit), sigs, sg_map, pol, cfg=EXEC_V2_DEFAULT)
    df_zero, st_zero = run_exec_v2_ledger((dates, sid, a_zero), sigs, sg_map, pol, cfg=EXEC_V2_DEFAULT)

    assert st_omit["stale_positions"] == 2
    assert st_zero["stale_positions"] == 2
    assert [e["date"] for e in st_omit["stale_events"]] == [e["date"] for e in st_zero["stale_events"]]
    assert all(e["days_stale"] == 60 for e in st_zero["stale_events"])
    assert np.max(np.abs(df_omit["return_"].to_numpy() - df_zero["return_"].to_numpy())) < 1e-12
    assert st_omit["stale_loss"] == pytest.approx(st_zero["stale_loss"], rel=1e-12)


def test_near_limit_crn_identical_across_books_overlays_and_universes() -> None:
    """§0.4: NearLimit50 CRN draw u = hash(date, sym, side, seed) must be identical across books."""
    u1 = near_limit_crn_u("2015-07-08", "600001.XSHG", "sell", 20261207)
    u2 = near_limit_crn_u("2015-07-08", "600001.XSHG", "sell", 20261207)
    u_buy = near_limit_crn_u("2015-07-08", "600001.XSHG", "buy", 20261207)
    assert 0.0 <= u1 < 1.0 and u1 == u2 and u1 != u_buy

    # Two books: Book B has an extra near-limit symbol that triggers extra CRN draws;
    # shared symbol 600001 must still receive identical fill decisions!
    syms_a = ["600001.XSHG", "600002.XSHG"]
    syms_b = ["600099.XSHG", "600001.XSHG", "600002.XSHG"]
    d_a, sid_a, arr_a = _make_synthetic_market(15, syms_a, base_px=10.0)
    d_b, sid_b, arr_b = _make_synthetic_market(15, syms_b, base_px=10.0)
    # Put 600001 near limit-up on i=1 (within 1% of 11.00 -> 10.95) and 600099 near limit-up on i=1
    for arr, idx in ((arr_a, 0), (arr_b, 1), (arr_b, 0)):
        arr["reference_close"][1, idx] = 10.00
        arr["open"][1, idx] = 10.95
        arr["high"][1, idx] = 10.98
        arr["low"][1, idx] = 10.90
        arr["close"][1, idx] = 10.95

    pol_a = LoserExitPolicy(m=2, h=5, exit_mode="percentile", exit_q=0.30, capital=2e5)
    pol_b = LoserExitPolicy(m=3, h=5, exit_mode="percentile", exit_q=0.30, capital=3e5)
    cfg_nl = ExecV2Config(near_limit_fill_prob=0.50, near_limit_seed=20261207, record_trades=True)
    _, st_a = run_exec_v2_ledger((d_a, sid_a, arr_a), {d: [0, 1] for d in d_a}, {d.normalize(): {0: 1, 1: 1} for d in d_a}, pol_a, cfg=cfg_nl)
    _, st_b = run_exec_v2_ledger((d_b, sid_b, arr_b), {d: [0, 1, 2] for d in d_b}, {d.normalize(): {0: 1, 1: 1, 2: 1} for d in d_b}, pol_b, cfg=cfg_nl)

    t_a = set(st_a["trades_df"][st_a["trades_df"]["symbol"] == "600001.XSHG"]["date"]) if len(st_a["trades_df"]) else set()
    t_b = set(st_b["trades_df"][st_b["trades_df"]["symbol"] == "600001.XSHG"]["date"]) if len(st_b["trades_df"]) else set()
    assert t_a == t_b


def test_overlay_adjusted_price_invariant_to_bonus_share_ex_rights() -> None:
    """§0.5: 10-for-10 bonus share (raw halves, factor doubles) must NOT trigger P1a/P1b on adjusted prices."""
    syms = ["600020.XSHG", "600021.XSHG"]
    dates, sid, a = _make_synthetic_market(15, syms, base_px=20.0)
    # Stock 0 has a 10-for-10 bonus share ex-date on i=2: raw prices halve, factor doubles -> adjusted price UP +2%!
    a["factor"][2:, 0] = 2.0
    for col in ("open", "high", "low", "close"):
        a[col][2:, 0] = 10.20  # adj = 20.40 > entry_adj = 20.00!
    a["reference_close"][2, 0] = 10.10
    a["reference_close"][3:, 0] = 10.20

    sigs = {d: [0, 1] for d in dates}
    sg_map = {d.normalize(): {0: 1, 1: 1} for d in dates}
    pol = LoserExitPolicy(m=2, h=5, exit_mode="percentile", exit_q=0.30, capital=2e5)

    def _p1_adj_check(i_day: int, sym_idx: int, pos: dict, arrs: dict, aux_d: dict):
        c_adj = float(arrs["close"][i_day, sym_idx]) * float(arrs["factor"][i_day, sym_idx])
        s_adj = pos["entry_fill_adj"] * 0.95
        if c_adj < s_adj:
            return "p1a_stop"
        if i_day - pos["entry_i"] == 2 and c_adj <= pos["entry_fill_adj"]:
            return "p1b_norise"
        return False

    cfg = ExecV2Config(record_positions=True)
    df, st = run_exec_v2_ledger((dates, sid, a), sigs, sg_map, pol, cfg=cfg, overlay_exit_fn=_p1_adj_check)
    assert st["max_identity"] < 1e-6
    assert st["overlay_triggers"] == 0
    assert st["overlay_exits"] == 0
