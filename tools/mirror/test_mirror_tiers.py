"""Tests for mirror tree date boundaries and opt-in tier guards (`build_mirror.py`, `mirror_loader.py`)."""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import polars as pl
import pytest

from tools.mirror.build_mirror import (
    CUTOFF,
    MANIFEST,
    MANIFEST_RECENT,
    MANIFEST_SEALED,
    SEALED_START,
    STAGE,
    STAGE_RECENT,
    STAGE_SEALED,
    _select_date_expr,
)
from tools.mirror.mirror_loader import MirrorAccessError, load_mirror_table, resolve_mirror_path


def _scan_tree_dates(stage_dir: Path, manifest_path: Path) -> list[tuple[str, dt.date | None, dt.date | None]]:
    man = json.loads(manifest_path.read_text(encoding="utf-8"))
    results = []
    for rel, info in man["files"].items():
        if info.get("dropped") or info.get("kind") != "data":
            continue
        p = stage_dir / rel
        suf = p.suffix.lower()
        if suf not in (".parquet", ".csv") or not p.exists():
            continue
        lf = pl.scan_parquet(p) if suf == ".parquet" else pl.scan_csv(p, try_parse_dates=True, infer_schema_length=10000)
        schema = lf.collect_schema()
        expr, col, _ = _select_date_expr(lf, schema)
        if expr is None:
            continue
        st = lf.select(expr.min().alias("mn"), expr.max().alias("mx")).collect().to_dicts()[0]
        results.append((rel, st["mn"], st["mx"]))
    return results


def test_default_mirror_contains_no_row_ge_2025() -> None:
    assert MANIFEST.exists(), f"Default mirror manifest missing: {MANIFEST}"
    checked = _scan_tree_dates(STAGE, MANIFEST)
    assert len(checked) > 0, "No dated data files found in default mirror"
    violations = [(rel, str(mx)) for rel, _mn, mx in checked if mx is not None and mx >= CUTOFF]
    assert not violations, f"Default mirror contains rows >= 2025-01-01: {violations[:10]}"


def test_recent_mirror_window_strictly_2025_to_2026_09() -> None:
    if not MANIFEST_RECENT.exists():
        pytest.skip("Recent mirror not staged yet")
    checked = _scan_tree_dates(STAGE_RECENT, MANIFEST_RECENT)
    assert len(checked) > 0, "Expected dated files in recent mirror"
    bad_lo = [(rel, str(mn)) for rel, mn, _mx in checked if mn is not None and mn < CUTOFF]
    bad_hi = [(rel, str(mx)) for rel, _mn, mx in checked if mx is not None and mx >= SEALED_START]
    assert not bad_lo, f"Recent mirror contains rows < 2025-01-01: {bad_lo[:10]}"
    assert not bad_hi, f"Recent mirror contains rows >= 2026-10-01: {bad_hi[:10]}"


def test_sealed_mirror_window_strictly_ge_2026_10() -> None:
    if not MANIFEST_SEALED.exists():
        pytest.skip("Sealed mirror not staged yet")
    checked = _scan_tree_dates(STAGE_SEALED, MANIFEST_SEALED)
    bad_lo = [(rel, str(mn)) for rel, mn, _mx in checked if mn is not None and mn < SEALED_START]
    assert not bad_lo, f"Sealed mirror contains rows < 2026-10-01: {bad_lo[:10]}"


def test_opt_in_loader_blocks_recent_and_sealed_by_default() -> None:
    with pytest.raises(MirrorAccessError):
        resolve_mirror_path("research_reframe/data/panel.parquet", tier="recent")
    with pytest.raises(MirrorAccessError):
        resolve_mirror_path("research_reframe/holdout/data/etf/sealed/daily.parquet", tier="sealed")
    with pytest.raises(MirrorAccessError):
        load_mirror_table("research_reframe/holdout/data/etf/sealed/daily.parquet", tier="sealed", allow_recent=True, allow_sealed=True)
