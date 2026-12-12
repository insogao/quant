"""Unit tests for `holdout/exam_runner.py` (§5) and `l7/v1_converge/shadow_job.py` (§6)."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from research_reframe.common.config import SHADOW_DATA_DIR, forbid_shadow_path
from research_reframe.common.data import load_explicit_predictions
from research_reframe.common.paths import quant_root
from research_reframe.holdout.exam_runner import (
    build_input_manifest,
    compute_adaptivity_metrics,
    compute_target_vol_overlay,
    run_exam_protocol,
    runner_sha256,
    validate_date_window,
    verify_exam_authorization,
)
from research_reframe.holdout.gatekeeper import forbid_holdout
from research_reframe.l7.v1_converge.shadow_job import (
    REQUIRED_TARGET_COLS,
    replay_shadow_on_2024_dates,
    verify_shadow_date_allowed,
)
from research_reframe.ledger.core import Chain


# ---------------------------------------------------------------------------
# 1. exam_runner.py guardrails & one-use ledger
# ---------------------------------------------------------------------------

def test_exam_runner_refuses_2025_without_exam_and_signed_prereg(tmp_path: Path) -> None:
    # 1. Dry-run refuses >= 2025-01-01
    with pytest.raises(PermissionError):
        validate_date_window([dt.date(2024, 12, 31), dt.date(2025, 1, 2)], exam_mode=False)

    # 2. Exam refuses >= 2026-10-01
    with pytest.raises(PermissionError):
        validate_date_window([dt.date(2025, 1, 2), dt.date(2026, 10, 1)], exam_mode=True)

    # 3. Missing --exam flag
    prereg = tmp_path / "PREREG_V1.md"
    prereg.write_text("# prereg\n", encoding="utf-8")
    psha = hashlib.sha256(prereg.read_bytes()).hexdigest()
    att = tmp_path / "attempts.jsonl"
    att.write_text(
        json.dumps({
            "status": "frozen",
            "architect_signed": True,
            "protocol_id": "V1_EXAM",
            "prereg_sha256": psha,
            "runner_sha256": runner_sha256(),
        }) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(PermissionError):
        verify_exam_authorization(
            exam_flag=False, prereg_sha256=psha, prereg_file=prereg, protocol_id="V1_EXAM", attempts_path=att
        )

    # 4. Unsigned registration refused
    att_unsigned = tmp_path / "attempts_unsigned.jsonl"
    att_unsigned.write_text(
        json.dumps({
            "status": "frozen",
            "architect_signed": False,
            "protocol_id": "V1_EXAM",
            "prereg_sha256": psha,
            "runner_sha256": runner_sha256(),
        }) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(PermissionError):
        verify_exam_authorization(
            exam_flag=True, prereg_sha256=psha, prereg_file=prereg, protocol_id="V1_EXAM", attempts_path=att_unsigned
        )

    # 5. Wrong prereg hash refused
    with pytest.raises(PermissionError):
        verify_exam_authorization(
            exam_flag=True, prereg_sha256="0" * 64, prereg_file=prereg, protocol_id="V1_EXAM", attempts_path=att
        )

    # 6. Exact signed match passes verification (no exam data touched)
    reg = verify_exam_authorization(
        exam_flag=True, prereg_sha256=psha, prereg_file=prereg, protocol_id="V1_EXAM", attempts_path=att
    )
    assert reg["protocol_id"] == "V1_EXAM"


def test_exam_runner_one_use_lock_and_chain(tmp_path: Path) -> None:
    inp = tmp_path / "dummy.bin"
    inp.write_bytes(b"hello_v1_exam")
    ledger_dir = tmp_path / "ledger"

    res = run_exam_protocol(
        protocol_id="TEST_DRY_ONCE",
        exam_mode=False,
        score_start=dt.date(2022, 1, 4),
        score_end=dt.date(2024, 12, 31),
        input_files=[inp],
        eval_fn=lambda: {"scored_date_min": "2022-01-04", "scored_date_max": "2024-12-31", "ok": True},
        root=tmp_path,
        ledger_dir=ledger_dir,
    )
    assert len(res["meta"]["runner_sha256"]) == 64
    assert len(res["result_hash"]) == 64
    # Chain verifies cleanly
    acc = Chain(ledger_dir / "access.jsonl").read()
    assert [r["event"] for r in acc] == ["reserved", "completed"]

    # Second run of same protocol_id MUST be refused
    with pytest.raises(PermissionError, match="already consumed"):
        run_exam_protocol(
            protocol_id="TEST_DRY_ONCE",
            exam_mode=False,
            score_start=dt.date(2022, 1, 4),
            score_end=dt.date(2024, 12, 31),
            input_files=[inp],
            eval_fn=lambda: {"ok": True},
            root=tmp_path,
            ledger_dir=ledger_dir,
        )


def test_exam_runner_overlays_and_manifest(tmp_path: Path) -> None:
    f = tmp_path / "sample.dat"
    f.write_bytes(b"abc123")
    m = build_input_manifest([f], root=tmp_path)
    assert m["sample.dat"]["size_bytes"] == 6 and len(m["sample.dat"]["sha256"]) == 64

    rng = np.random.default_rng(7)
    r = rng.normal(0.0005, 0.015, size=250)
    tv = compute_target_vol_overlay(r)
    assert 0.0 < tv["mean_exposure"] <= 1.0
    ad = compute_adaptivity_metrics(r, rng.normal(0.0, 0.02, size=250), rng.normal(0.0, 0.01, size=250))
    assert ad["n_days"] == 250


# ---------------------------------------------------------------------------
# 2. Shadow job: loader refusal, gitignore, >=2025 refusal, 2024 replay
# ---------------------------------------------------------------------------

def test_shadow_store_refused_by_loaders_and_forbid_holdout_and_gitignored() -> None:
    shadow_file = SHADOW_DATA_DIR / "targets_20261001.parquet"
    with pytest.raises(PermissionError):
        forbid_shadow_path(shadow_file)
    with pytest.raises(PermissionError):
        load_explicit_predictions(shadow_file)
    with pytest.raises(PermissionError):
        forbid_holdout([str(shadow_file)])
    with pytest.raises(PermissionError):
        forbid_holdout(["2026-10-01"])

    # Verify gitignore covers holdout/data/shadow/
    root = quant_root()
    proc = subprocess.run(
        ["git", "check-ignore", "research_reframe/holdout/data/shadow/targets_20261001.parquet"],
        cwd=str(root),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"Shadow path is NOT gitignored! stderr={proc.stderr}"


def test_shadow_refuses_2025_plus_without_signoff() -> None:
    with pytest.raises(PermissionError):
        verify_shadow_date_allowed(dt.date(2025, 1, 2), live_signed_off=False)
    with pytest.raises(PermissionError):
        verify_shadow_date_allowed(dt.date(2026, 10, 1), live_signed_off=False)
    # Even with --live-signed-off, fails if HOLDOUT_POLICY.md lacks signed amendment
    with pytest.raises(PermissionError):
        verify_shadow_date_allowed(dt.date(2026, 10, 1), live_signed_off=True)


def test_shadow_replay_on_2024_dates_targets_only(tmp_path: Path) -> None:
    dates = [dt.date(2024, 12, 26), dt.date(2024, 12, 27), dt.date(2024, 12, 30)]
    shadow_dir = tmp_path / "shadow_replay"
    res = replay_shadow_on_2024_dates(dates, shadow_dir=shadow_dir)
    assert len(res) == 3
    for item in res:
        p = Path(item["target_file"])
        assert p.exists()
        df = pl.read_parquet(p)
        assert tuple(df.columns) == REQUIRED_TARGET_COLS
        # Targets-only: ZERO fill/P&L columns
        for forbidden in ("fill_px", "pnl", "return_", "nav", "fee"):
            assert forbidden not in df.columns
        assert item["integrity"]["ran_ok"] is True
        assert item["integrity"]["pit_check_passed"] is True
        assert item["integrity"]["n_targets"] == 30
        assert (df["model_tag"] == "stale_pre_exam").all()
        assert (df["target_shares"] > 0).all()

    # Hash chain verifies cleanly
    chain_rows = Chain(shadow_dir / "shadow_chain.jsonl").read()
    assert len(chain_rows) == 3

    # Replaying same date again is refused by unique=('signal_date', 'model_tag')
    with pytest.raises(ValueError, match="Duplicate ledger entry"):
        replay_shadow_on_2024_dates([dt.date(2024, 12, 26)], shadow_dir=shadow_dir)


# ---------------------------------------------------------------------------
# 3. Amendment A3: deterministic matched-random null, GO rules, zero >=2025 dry-run
# ---------------------------------------------------------------------------

def test_matched_random_null_deterministic_and_frozen_hash() -> None:
    import pandas as pd
    from research_reframe.common.matched_null import (
        compute_a3_power_statement,
        make_matched_random_signals,
        matched_null_sha256,
        precompute_strata_plan,
    )

    h = matched_null_sha256()
    assert len(h) == 64

    # Synthetic 15-day, 120-stock panel
    rng = np.random.default_rng(7)
    dates = pd.date_range("2024-01-02", periods=15, freq="B")
    n_syms = 120
    pit_mcap = rng.lognormal(21.0, 1.0, size=(15, n_syms))
    amt20 = rng.lognormal(17.0, 1.0, size=(15, n_syms))
    signals = {ts: list(range(n_syms)) for ts in dates}
    held = {i: list(range(30)) for i in range(15)}
    plan = precompute_strata_plan(dates, signals, pit_mcap, amt20, held, k_nn=20, top_m=30)

    s1 = make_matched_random_signals(plan, n_syms, seed=20261211, ar1_rho=0.90)
    s2 = make_matched_random_signals(plan, n_syms, seed=20261211, ar1_rho=0.90)
    s3 = make_matched_random_signals(plan, n_syms, seed=20261212, ar1_rho=0.90)
    assert s1 == s2, "make_matched_random_signals must be bit-identical for same seed"
    assert s1 != s3, "different seeds must produce distinct matched-random draws"

    pw = compute_a3_power_statement()
    assert pw["exam_window_days"] == 420
    assert pw["from_s0b_discovery_2132d"]["mde80_p80_gate_ann_pp"] > 0.0
    assert pw["from_s0b_replication_726d"]["mde80_p80_gate_ann_pp"] > 0.0


def test_a3_go_decision_rules_and_dry_run_no_2025_read() -> None:
    from research_reframe.holdout.exam_runner import evaluate_a3_go_decision, validate_date_window

    # Dry-run date window MUST reject any >= 2025-01-01 date
    with pytest.raises(PermissionError):
        validate_date_window([dt.date(2024, 12, 31), dt.date(2025, 1, 2)], exam_mode=False)

    lenses_ok = {
        "vwap5": {"ann_logg": 0.15, "mdd": -0.22},
        "nearlimit50": {"ann_logg": 0.14, "mdd": -0.23},
    }
    nulls_ok = {
        "vwap5": {
            "n_draws": 250, "book_ann_logg": 0.15, "null_ann_logg_median": 0.03,
            "null_ann_logg_p80": 0.07, "book_null_percentile": 98.0,
            "null_mdd_median": -0.28, "pass_logg_gt_median": True, "pass_pctile_ge_80": True,
        },
        "nearlimit50": {
            "n_draws": 250, "book_ann_logg": 0.14, "null_ann_logg_median": 0.03,
            "null_ann_logg_p80": 0.07, "book_null_percentile": 96.0,
            "null_mdd_median": -0.29, "pass_logg_gt_median": True, "pass_pctile_ge_80": True,
        },
    }
    # Even if RankIC HAC t < 2, A3 GO still passes because RankIC is sanity-only!
    g_pass = evaluate_a3_go_decision(lenses_out=lenses_ok, null_by_lens=nulls_ok, q1_mdd=-0.35, rank_ic_hac_t=1.2)
    assert g_pass["verdict"] == "GO"
    assert g_pass["sanity_rank_ic_t_ge_2"] is False

    # If one lens falls below p80 -> NO_GO even with huge RankIC HAC t = 12!
    nulls_fail = {**nulls_ok, "nearlimit50": {**nulls_ok["nearlimit50"], "book_null_percentile": 74.0, "pass_pctile_ge_80": False}}
    g_fail = evaluate_a3_go_decision(lenses_out=lenses_ok, null_by_lens=nulls_fail, q1_mdd=-0.35, rank_ic_hac_t=12.0)
    assert g_fail["verdict"] == "NO_GO"
    assert g_fail["primary_pass"] is False

    # If book MDD is worse than Q1 MDD -> NO_GO on risk
    g_risk_fail = evaluate_a3_go_decision(lenses_out=lenses_ok, null_by_lens=nulls_ok, q1_mdd=-0.20, rank_ic_hac_t=10.0)
    assert g_risk_fail["verdict"] == "NO_GO"
    assert g_risk_fail["risk_pass"] is False

    # < 250 draws must raise ValueError
    nulls_small = {**nulls_ok, "vwap5": {**nulls_ok["vwap5"], "n_draws": 100}}
    with pytest.raises(ValueError, match="250"):
        evaluate_a3_go_decision(lenses_out=lenses_ok, null_by_lens=nulls_small, q1_mdd=-0.35, rank_ic_hac_t=5.0)


# ---------------------------------------------------------------------------
# 4. Audit F07/F08, F12, F13 guards
# ---------------------------------------------------------------------------

def test_f07_f08_reference_pit_cutoff_and_delist_nulling() -> None:
    """F07/F08: reference default cutoff is 2025-01-01 and securities_master PIT-nulls future delist_date."""
    from research_reframe.common import reference as ref

    assert ref.RESEARCH_CUTOFF == dt.date(2025, 1, 1)
    assert ref._bound(None) == dt.date(2025, 1, 1)
    if not (ref.REFERENCE_DIR / "securities_master.parquet").exists():
        pytest.skip("Local datahub/reference/securities_master.parquet not present")
    sm = ref.load_securities_master(max_date=dt.date(2025, 1, 1))
    if "delist_date" in sm.columns:
        bad = sm.filter(pl.col("delist_date").is_not_null() & (pl.col("delist_date") >= dt.date(2025, 1, 1)))
        assert bad.height == 0, f"F07 leaked {bad.height} post-cutoff delist_date rows"


def test_f12_exam_mode_global_one_use_and_canonical_ledger(tmp_path: Path) -> None:
    """F12: exam mode refuses custom ledger_dir and blocks ANY second mode=='exam' entry regardless of protocol_id."""
    inp = tmp_path / "dummy.bin"
    inp.write_bytes(b"exam_lock")
    prereg = tmp_path / "PREREG_V1.md"
    prereg.write_text("# prereg\n", encoding="utf-8")
    psha = hashlib.sha256(prereg.read_bytes()).hexdigest()
    att = tmp_path / "research_reframe" / "research_log" / "attempts.jsonl"
    att.parent.mkdir(parents=True, exist_ok=True)
    att.write_text(
        json.dumps({
            "status": "frozen",
            "architect_signed": True,
            "protocol_id": "EXAM_CUSTOM_DIR",
            "prereg_sha256": psha,
            "runner_sha256": runner_sha256(),
        }) + "\n",
        encoding="utf-8",
    )
    # 1. Custom ledger_dir in exam mode is refused
    with pytest.raises(PermissionError, match="ledger_dir"):
        run_exam_protocol(
            protocol_id="EXAM_CUSTOM_DIR",
            exam_mode=True,
            score_start=dt.date(2025, 1, 2),
            score_end=dt.date(2026, 9, 30),
            input_files=[inp],
            eval_fn=lambda: {"ok": True},
            root=tmp_path,
            prereg_sha256=psha,
            prereg_file=prereg,
            ledger_dir=tmp_path / "custom_ledger",
        )
    # 2. First exam run succeeds into canonical tmp_path ledger; second exam run with DIFFERENT protocol_id is refused
    att.write_text(
        att.read_text(encoding="utf-8")
        + json.dumps({
            "status": "frozen",
            "architect_signed": True,
            "protocol_id": "EXAM_SECOND_ID",
            "prereg_sha256": psha,
            "runner_sha256": runner_sha256(),
        }) + "\n",
        encoding="utf-8",
    )
    res1 = run_exam_protocol(
        protocol_id="EXAM_CUSTOM_DIR",
        exam_mode=True,
        score_start=dt.date(2025, 1, 2),
        score_end=dt.date(2026, 9, 30),
        input_files=[inp],
        eval_fn=lambda: {"ok": True},
        root=tmp_path,
        prereg_sha256=psha,
        prereg_file=prereg,
    )
    assert res1["meta"]["mode"] == "exam"
    with pytest.raises(PermissionError, match="already contains a mode='exam' entry"):
        run_exam_protocol(
            protocol_id="EXAM_SECOND_ID",
            exam_mode=True,
            score_start=dt.date(2025, 1, 2),
            score_end=dt.date(2026, 9, 30),
            input_files=[inp],
            eval_fn=lambda: {"ok": True},
            root=tmp_path,
            prereg_sha256=psha,
            prereg_file=prereg,
        )


def test_f13_shadow_refuses_exam_window_even_with_signoff() -> None:
    """F13: shadow job strictly refuses 2025-01-01..2026-09-30 even when live_signed_off=True."""
    with pytest.raises(PermissionError, match="exam-window date"):
        verify_shadow_date_allowed(dt.date(2025, 6, 15), live_signed_off=True)
    with pytest.raises(PermissionError, match="exam-window date"):
        verify_shadow_date_allowed(dt.date(2026, 9, 30), live_signed_off=True)
