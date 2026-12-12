"""Ledger convention (architect 2026-12-11): honest append, `kind` in {"look", "replay"}."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from research_reframe.common import logging as clog


def _rows(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def test_log_attempt_kind_default_explicit_env_and_no_dedup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    att = tmp_path / "attempts.jsonl"
    monkeypatch.delenv("QUANT_ATTEMPT_KIND", raising=False)
    clog.log_attempt("fam", {"experiment_id": "E999"}, path=att)
    clog.log_attempt("fam", {"experiment_id": "E999"}, path=att)  # identical row -> still appended
    clog.log_attempt("fam", {"experiment_id": "E999"}, path=att, kind="replay")
    monkeypatch.setenv("QUANT_ATTEMPT_KIND", "replay")
    clog.log_attempt("fam", {"experiment_id": "E999"}, path=att)
    assert [r["kind"] for r in _rows(att)] == ["look", "look", "replay", "replay"]
    with pytest.raises(ValueError):
        clog.log_attempt("fam", {}, path=att, kind="final")


def test_append_attempt_record_honest_append(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    att = tmp_path / "attempts.jsonl"
    monkeypatch.delenv("QUANT_ATTEMPT_KIND", raising=False)
    rec = {"experiment_id": "E070_B6", "look_number": 5}
    clog.append_attempt_record(rec, path=att)
    clog.append_attempt_record(rec, path=att, kind="replay")
    rows = _rows(att)
    assert len(rows) == 2 and [r["kind"] for r in rows] == ["look", "replay"]
    assert "kind" not in rec  # caller's dict not mutated
