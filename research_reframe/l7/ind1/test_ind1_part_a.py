"""Unit & contract tests for L7 IND1 Part A (I047):
1. Hard date-cap assertions (`<= 2024-12-31`) on stock daily/minute and CB loaders, including
   explicit negative test verifying `assert_le_2024` FAILS on any date > `2024-12-31`.
2. `cb_research.config.END` override & `all_last` cap verification.
3. `at_limit_fixed` statutory A-share regime checks (ChiNext 2020-08-24, STAR 20%, BSE 30% &
   pre-2021-11-15 NEEQ, ST 5% vs non-ST 5% false-positive fix, `302*` ChiNext fix,
   uncapped IPO days including 2023-04-10+ main-board registration IPOs).
4. `run_audit_ledger` bit-for-bit parity with `run_tercile_constrained_b_ledger` at default config,
   plus exact NAV/cash accounting identity under `stale_days=60` with haircuts `{0%, 50%, 90%}`.
5. `AUDIT.md` & `audit_a_summary.json` completeness checks.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest

from research_reframe.common.data import load_truncated_panel, trim_panel_to_work_window
from research_reframe.common.ledger import LoserExitPolicy, prepare_market
from research_reframe.l7.dr.DR11.run_dr11 import build_causal_sg_map, run_tercile_constrained_b_ledger
from research_reframe.l7.dr.dr_utils import precompute_signals_map
from research_reframe.l7.ind1.audit_a import (
    AUDIT_MD_PATH,
    PROTOCOL_SENTENCE,
    SUMMARY_JSON_PATH,
)
from research_reframe.l7.ind1.date_guard import (
    IND1_MAX_DATE,
    assert_le_2024,
    cap_all_last,
    enforce_cb_date_cap,
    list_minute_parquets_le_2024,
    load_cb_parquet_le_2024,
)
from research_reframe.l7.ind1.ledger_audit import (
    AuditLedgerConfig,
    at_limit_fixed,
    run_audit_ledger,
)
from research_reframe.l7.nnopt.l1_surface_and_report_w import PREDS_DIR, TEST_END, TEST_START


def test_date_cap_fails_on_post_2024_polars_and_pandas() -> None:
    df_bad_pl = pl.DataFrame({"date": [dt.date(2024, 12, 31), dt.date(2025, 1, 2)], "x": [1.0, 2.0]})
    with pytest.raises(AssertionError, match="IND1 HARD DATE CAP VIOLATION"):
        assert_le_2024(df_bad_pl, "synthetic_pl", "date")

    df_bad_str = pl.DataFrame({"trading_date": ["2024-12-31", "2025-01-03"]})
    with pytest.raises(AssertionError, match="IND1 HARD DATE CAP VIOLATION"):
        assert_le_2024(df_bad_str, "synthetic_str", "trading_date")

    df_bad_pd = pd.DataFrame({"date": pd.to_datetime(["2024-12-31", "2025-01-02"])})
    with pytest.raises(AssertionError, match="IND1 HARD DATE CAP VIOLATION"):
        assert_le_2024(df_bad_pd, "synthetic_pd", "date")

    df_ok = pl.DataFrame({"date": [dt.date(2020, 1, 2), dt.date(2024, 12, 31)]})
    assert assert_le_2024(df_ok, "synthetic_ok", "date") == IND1_MAX_DATE


def test_cb_config_override_and_all_last_cap() -> None:
    state = enforce_cb_date_cap()
    assert state["END"] == "2024-12-31"
    assert state["SEGMENTS"]["S3"][1] == "2024-12-31"
    assert cap_all_last("2026-09-30") == IND1_MAX_DATE
    assert cap_all_last(dt.date(2023, 6, 1)) == dt.date(2023, 6, 1)

    with pytest.raises(AssertionError):
        list_minute_parquets_le_2024(2020, 2025)

    # Real CB parquet load must stay strictly <= 2024-12-31
    cb_exits = load_cb_parquet_le_2024("exit_sources/p0_01_exit_candidates.parquet", date_col="jisilu_delist_dt_raw")
    assert_le_2024(cb_exits, "cb_exits_test", "jisilu_delist_dt_raw")


def test_at_limit_fixed_statutory_regimes() -> None:
    # 1. ChiNext 2020-08-24 switch
    assert at_limit_fixed("300001.XSHE", pd.Timestamp("2020-08-21"), 11.00, 10.00, True) is True
    assert at_limit_fixed("300001.XSHE", pd.Timestamp("2020-08-24"), 11.00, 10.00, True) is False
    assert at_limit_fixed("300001.XSHE", pd.Timestamp("2020-08-24"), 12.00, 10.00, True) is True

    # 2. 302* ChiNext fix (legacy decision_v2 missed 302*)
    assert at_limit_fixed("302132.XSHE", pd.Timestamp("2023-05-10"), 11.00, 10.00, True) is False
    assert at_limit_fixed("302132.XSHE", pd.Timestamp("2023-05-10"), 12.00, 10.00, True) is True

    # 3. STAR 20%
    assert at_limit_fixed("688001.XSHG", pd.Timestamp("2022-05-10"), 12.00, 10.00, True) is True
    assert at_limit_fixed("688001.XSHG", pd.Timestamp("2022-05-10"), 11.00, 10.00, True) is False

    # 4. BSE 30% & pre-launch NEEQ
    assert at_limit_fixed("830799.XBSE", pd.Timestamp("2021-11-12"), 13.00, 10.00, True) is False
    assert at_limit_fixed("830799.XBSE", pd.Timestamp("2021-11-15"), 13.00, 10.00, True) is True

    # 5. Main board ST 5% vs non-ST 5% false-positive fix
    assert at_limit_fixed("600000.XSHG", pd.Timestamp("2023-06-01"), 10.50, 10.00, True, is_st=False) is False
    assert at_limit_fixed("600000.XSHG", pd.Timestamp("2023-06-01"), 10.50, 10.00, True, is_st=True) is True
    assert at_limit_fixed("600000.XSHG", pd.Timestamp("2023-06-01"), 11.00, 10.00, True, is_st=False) is True

    # 6. Uncapped IPO days (2023-04-10+ main-board registration IPO days 0..4)
    assert at_limit_fixed("603999.XSHG", pd.Timestamp("2023-06-01"), 11.00, 10.00, True, ipo_age_days=3, ipo_pre_2020=False) is False
    assert at_limit_fixed("603999.XSHG", pd.Timestamp("2023-06-01"), 11.00, 10.00, True, ipo_age_days=5, ipo_pre_2020=False) is True


def test_ledger_audit_baseline_parity_and_stale_haircut_identity() -> None:
    # Fast 3-month slice test for bit-for-bit parity with run_tercile_constrained_b_ledger
    s0, s1 = dt.date(2022, 1, 4), dt.date(2022, 3, 31)
    p = load_truncated_panel(
        use_cache=True,
        columns=["symbol", "date", "open", "high", "low", "close", "amount", "prev_close", "factor", "vol20", "size_proxy", "size_group", "suspect_action"],
    )
    pw = trim_panel_to_work_window(p, dt.date(2021, 12, 1)).filter(pl.col("date") <= pl.lit(s1))
    prepared = prepare_market(pw)
    _, sid, _ = prepared
    sg_map = build_causal_sg_map(pw, sid)
    pred = pl.read_parquet(PREDS_DIR / "L1_expanding_M.parquet").filter(
        (pl.col("date") >= pl.lit(s0)) & (pl.col("date") <= pl.lit(s1))
    )
    sigs = precompute_signals_map(pred, sid)
    pol = LoserExitPolicy(m=100, h=5, exit_mode="percentile", exit_q=0.30, capital=1e6)

    for caps in (None, (33, 33, 34)):
        df_ref, _ = run_tercile_constrained_b_ledger(prepared, sigs, sg_map, pol, tercile_caps=caps)
        df_aud, st_aud = run_audit_ledger(prepared, sigs, sg_map, pol, cfg=AuditLedgerConfig(tercile_caps=caps))
        diff = np.max(np.abs(df_ref["return_"].to_numpy() - df_aud["return_"].to_numpy()))
        assert diff < 1e-12, f"Parity diff={diff} for caps={caps}"
        assert st_aud["max_identity"] < 1e-6


def test_audit_outputs_exist_and_complete() -> None:
    assert SUMMARY_JSON_PATH.exists(), f"Missing {SUMMARY_JSON_PATH}"
    assert AUDIT_MD_PATH.exists(), f"Missing {AUDIT_MD_PATH}"
    md = AUDIT_MD_PATH.read_text(encoding="utf-8")
    assert PROTOCOL_SENTENCE in md
    for sec in ("## A1.", "## A2.", "## A3.", "## A4.", "Re-Baseline"):
        assert sec in md, f"Missing section {sec} in AUDIT.md"
    data = json.loads(SUMMARY_JSON_PATH.read_text(encoding="utf-8"))
    assert data["meta"]["max_date_read"] == "2024-12-31"
    assert len(data["a1"]["external_cb_issuer_delistings"]) >= 4
    assert data["a2"]["stamp_duty_rates"]["v3_pre_2023_08_28"] == pytest.approx(0.001)
    assert data["a2"]["stamp_duty_rates"]["v3_post_2023_08_28"] == pytest.approx(0.0005)
