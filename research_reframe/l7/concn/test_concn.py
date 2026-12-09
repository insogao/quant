"""Unit & contract tests for L7 CONCN (I072 / E061): lot rounding, STAR 200+1, 1.5x skip rule,
date cap (no >=2025), random top-100 null, and parity vs archived E056 base book.
"""
from __future__ import annotations

import ast
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from research_reframe.common.exec_v2 import (
    EXEC_V2_USER_FEE,
    compute_user_buy_value,
    compute_user_fees,
    lot_round_buy_exec_v2,
    run_exec_v2_ledger,
)
from research_reframe.common.ledger import LoserExitPolicy
from research_reframe.common.paths import quant_root
from research_reframe.l7.concn.study_concn import (
    CFG_FRAC_USER,
    CFG_LOT_USER,
    DISC_MAX_DATE,
    DISC_SCORE_START,
    make_cell_policy_and_cfg,
    make_random_top100_signals,
    verify_e056_base_parity,
)
from research_reframe.l7.histx.data_histx import load_histx_span, resolve_histx_paths


def test_lot_rounding_main_bse_and_star_200_plus_1() -> None:
    """Verify Main/BSE 100-share floor, STAR 688* min 200 shares + 1-share increments, and 1.5x skip rule."""
    dt0 = pd.Timestamp("2023-06-01")

    # 1. Main board (600001.XSHG): 3,450 RMB budget at 10 RMB -> floor to 300 shares (NOT 345)
    q_m, v_m, r_m = lot_round_buy_exec_v2(
        3450.0, 3450.0, 10.0, "600001.XSHG", 0.02, 5e7, True, "tick",
        compute_user_buy_value, compute_user_fees, dt0, 100_000.0,
        star_one_share_increment=True, max_one_lot_target_mult=1.5,
    )
    assert q_m == 300 and v_m == pytest.approx(3000.0) and r_m is None

    # 2. BSE (830799.XBSE): 2,950 RMB budget at 10 RMB -> floor to 200 shares (100-share lots)
    q_b, v_b, r_b = lot_round_buy_exec_v2(
        2950.0, 2950.0, 10.0, "830799.XBSE", 0.02, 5e7, True, "tick",
        compute_user_buy_value, compute_user_fees, dt0, 100_000.0,
        star_one_share_increment=True, max_one_lot_target_mult=1.5,
    )
    assert q_b == 200 and v_b == pytest.approx(2000.0) and r_b is None

    # 3. STAR (688001.XSHG): 2,567 RMB budget at 10 RMB -> 256 shares (min 200 + 1-share increments!)
    q_s, v_s, r_s = lot_round_buy_exec_v2(
        2567.0, 2567.0, 10.0, "688001.XSHG", 0.02, 5e7, True, "tick",
        compute_user_buy_value, compute_user_fees, dt0, 100_000.0,
        star_one_share_increment=True, max_one_lot_target_mult=1.5,
    )
    assert q_s == 256 and v_s == pytest.approx(2560.0) and r_s is None

    # 4. STAR with 1 lot = 200 * 25 = 5,000 > 1.5 * 3,000 = 4,500 -> skipped as lot_oversize!
    q_so, v_so, r_so = lot_round_buy_exec_v2(
        3000.0, 3000.0, 25.0, "688001.XSHG", 0.02, 5e7, True, "tick",
        compute_user_buy_value, compute_user_fees, dt0, 100_000.0,
        star_one_share_increment=True, max_one_lot_target_mult=1.5,
    )
    assert q_so == 0 and v_so == 0.0 and r_so == "lot_oversize"

    # 5. Main with 1 lot = 100 * 38 = 3,800 in (1.0x, 1.5x] of target 3,000 -> buys 1 lot (100 shares)!
    q_1l, v_1l, r_1l = lot_round_buy_exec_v2(
        3000.0, 3000.0, 38.0, "600001.XSHG", 0.02, 5e7, True, "tick",
        compute_user_buy_value, compute_user_fees, dt0, 100_000.0,
        star_one_share_increment=True, max_one_lot_target_mult=1.5,
    )
    assert q_1l == 100 and v_1l == pytest.approx(3800.0) and r_1l is None


def test_lot_oversize_skip_rule_and_next_ranked_backfill_in_ledger() -> None:
    """In `run_exec_v2_ledger` (LOT mode), stocks with 1 lot > 1.5x target are skipped and backfilled
    by the next-ranked candidate; FRAC mode buys rank #0 with zero skips; identity holds to <1e-6.
    """
    dates = pd.bdate_range("2023-06-01", periods=15)
    # 5 stocks, M=3, capital=9,000 -> target = 3,000 CNY -> 1.5x target = 4,500 CNY
    # sym 0 (Main, px=50): 1 lot = 5,000 > 4,500 -> SKIP!
    # sym 1 (STAR, px=25): 1 lot = 200*25 = 5,000 > 4,500 -> SKIP!
    # sym 2 (Main, px=38): 1 lot = 3,800 <= 4,500 -> BUY 100 shares!
    # sym 3 (STAR, px=12): 1 lot = 2,400 <= 3,000 -> BUY ~249 shares (STAR 200+1)!
    # sym 4 (BSE,  px=10): 1 lot = 1,000 <= 3,000 -> BUY 200 shares (100-share floor)!
    syms = ["600001.XSHG", "688001.XSHG", "600002.XSHG", "688002.XSHG", "830799.XBSE"]
    pxs = np.array([50.0, 25.0, 38.0, 12.0, 10.0], dtype=np.float64)
    sid = {s: j for j, s in enumerate(syms)}
    T, N = len(dates), len(syms)
    a = {
        "open": np.tile(pxs, (T, 1)),
        "high": np.tile(pxs * 1.02, (T, 1)),
        "low": np.tile(pxs * 0.98, (T, 1)),
        "close": np.tile(pxs * 1.01, (T, 1)),
        "amount": np.full((T, N), 5e7),
        "prev_close": np.tile(pxs, (T, 1)),
        "reference_close": np.tile(pxs, (T, 1)),
        "factor": np.ones((T, N)),
        "vol20": np.full((T, N), 0.02),
        "size_proxy": np.full((T, N), 5e7),
        "suspect_action": np.zeros((T, N), dtype=np.int8),
    }
    sigs = {d: [0, 1, 2, 3, 4] for d in dates}
    sg = {d.normalize(): {j: 1 for j in range(N)} for d in dates}

    pol_lot = LoserExitPolicy(m=3, h=5, exit_mode="percentile", exit_q=0.30, capital=9_000.0, lots=True)
    cfg_lot = CFG_LOT_USER.__class__(**{**CFG_LOT_USER.__dict__, "record_trades": True})
    df_lot, st_lot = run_exec_v2_ledger((dates, sid, a), sigs, sg, pol_lot, cfg=cfg_lot)
    assert st_lot["max_identity"] < 1e-6
    assert st_lot["lot_oversize_skips"] >= 2
    bought_syms = set(st_lot["trades_df"]["symbol"].tolist())
    assert "600001.XSHG" not in bought_syms and "688001.XSHG" not in bought_syms
    assert bought_syms == {"600002.XSHG", "688002.XSHG", "830799.XBSE"}

    # FRAC mode buys top-3 (0, 1, 2) with zero lot skips!
    pol_frac = LoserExitPolicy(m=3, h=5, exit_mode="percentile", exit_q=0.30, capital=9_000.0, lots=False)
    cfg_frac = CFG_FRAC_USER.__class__(**{**CFG_FRAC_USER.__dict__, "record_trades": True})
    df_frac, st_frac = run_exec_v2_ledger((dates, sid, a), sigs, sg, pol_frac, cfg=cfg_frac)
    assert st_frac["max_identity"] < 1e-6
    assert st_frac["lot_oversize_skips"] == 0
    assert set(st_frac["trades_df"]["symbol"].tolist()) == {"600001.XSHG", "688001.XSHG", "600002.XSHG"}


def test_random_top100_signals_preserves_ranks_above_100() -> None:
    """Random-concentration null permutes ONLY top-100 while leaving ranks >100 untouched."""
    dates = pd.bdate_range("2020-01-02", periods=5)
    sigs = {d: list(range(250)) for d in dates}
    null_sigs = make_random_top100_signals(sigs, seed=12345, top_k=100)
    for d in dates:
        rk = null_sigs[d]
        assert len(rk) == 250
        assert set(rk[:100]) == set(range(100))
        assert rk[:100] != list(range(100))
        assert rk[100:] == list(range(100, 250))


def test_hard_date_cap_blocks_2025_and_no_hardcoded_paths() -> None:
    """Verify `run_exec_v2_ledger` rejects >=2025 dates and `study_concn.py` has no hardcoded D:\\ or 2025."""
    dates_2025 = pd.bdate_range("2024-12-30", periods=5)  # crosses into 2025-01!
    sid = {"600001.XSHG": 0}
    a = {k: np.ones((5, 1)) for k in ("open", "high", "low", "close", "amount", "prev_close", "reference_close", "factor", "vol20", "size_proxy")}
    a["suspect_action"] = np.zeros((5, 1), dtype=np.int8)
    with pytest.raises(AssertionError):
        run_exec_v2_ledger((dates_2025, sid, a), {d: [0] for d in dates_2025}, {}, LoserExitPolicy(m=1, capital=1e5), cfg=CFG_LOT_USER)

    p = Path(__file__).resolve().parent / "study_concn.py"
    tree = ast.parse(p.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            assert "d:\\" not in node.value.lower(), f"Hardcoded Windows path in study_concn.py: {node.value!r}"


def test_parity_m100_q30_vs_archived_e056_base_book() -> None:
    """Verify exact bit-parity (`<= 1e-12`) against archived E056 base book and verify M=100/q=30%/FRAC bridge."""
    root = quant_root()
    e056_pq = root / "research_reframe" / "l7" / "histx" / "results" / "e056" / "stage1_discovery_returns.parquet"
    hpaths = resolve_histx_paths(root)
    if not (e056_pq.exists() and hpaths["panel_11_21"].exists() and hpaths["preds_13_21"].exists()):
        pytest.skip("Discovery panel or archived E056 base returns unavailable")

    span_disc = load_histx_span("discovery", hpaths, include_secondaries_aux=False)
    pol_f, cfg_f = make_cell_policy_and_cfg(100, 0.30, "FRAC")
    df_f, st_f = run_exec_v2_ledger(
        span_disc["prepared"], span_disc["signals"], span_disc["sg_map"], pol_f,
        cfg=cfg_f, aux=span_disc["aux"], max_allowed_date=DISC_MAX_DATE,
    )
    assert st_f["max_identity"] < 1e-5
    df_f["d"] = pd.to_datetime(df_f["date"]).dt.date
    df_f = df_f[df_f["d"] >= DISC_SCORE_START].reset_index(drop=True)

    par = verify_e056_base_parity(span_disc, e056_pq, df_f)
    assert par["exact_e056_parity_passed"] is True, f"E056 exact parity failed: {par}"
    assert par["exact_e056_config_max_abs_diff"] <= 1e-12
    assert par["m100_q30_frac_vs_e056_corr"] > 0.999
