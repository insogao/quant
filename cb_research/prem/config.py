"""Configuration, path constants, sealed-data guards, and research-log helpers for CB-PREM."""
from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psutil
from research_reframe.common.paths import quant_root as _quant_root

QUANT_ROOT = _quant_root()  # QUANT_DATA_ROOT env var, default D:\quant (common/paths.py)
CB_RESEARCH_ROOT = QUANT_ROOT / "cb_research"
PREM_ROOT = CB_RESEARCH_ROOT / "prem"
PREM_OUT = PREM_ROOT / "output"
PREM_REPORTS = PREM_ROOT / "reports"
PREM_FIGURES = PREM_REPORTS / "figures"

CB_QUANT_DB_DATA = QUANT_ROOT / "cb_quant_db" / "data"
VALUATION_AUDIT_PATH = CB_QUANT_DB_DATA / "valuation_audit.parquet"
BOND_TERMS_GLOB = str(CB_QUANT_DB_DATA / "parquet" / "bond_terms" / "**" / "*.parquet")
INSTRUMENT_MASTER_GLOB = str(CB_QUANT_DB_DATA / "parquet" / "instrument_master" / "**" / "*.parquet")
BOND_DAILY_GLOB = str(CB_QUANT_DB_DATA / "parquet" / "bond_daily" / "**" / "*.parquet")
STOCK_DAILY_GLOB = str(CB_QUANT_DB_DATA / "parquet" / "stock_daily" / "**" / "*.parquet")
UNDERLYING_DAILY_1M_GLOB = str(CB_QUANT_DB_DATA / "underlying_daily_from_1m" / "*.parquet")
JSL_RESETS_GLOB = str(CB_QUANT_DB_DATA / "conversion_resets_jsl" / "*.parquet")
ZZ_INDEX_PATH = CB_QUANT_DB_DATA / "zz_convertible_index_000832.parquet"

ADJ_FACTOR_PATH = QUANT_ROOT / "复权因子" / "all.parquet"
REFRAME_PANEL_PATH = QUANT_ROOT / "research_reframe" / "data" / "panel.parquet"
QMT_MINUTE_ROOT = QUANT_ROOT / "qmt_data" / "raw" / "parquet" / "minute"

ATTEMPTS_LOG_PATH = CB_RESEARCH_ROOT / "research_log" / "attempts.jsonl"

# Binding development window limits (PREREG v1.0)
DAILY_START = "2020-01-01"
DAILY_END = "2026-09-30"
REFRAME_STOCK_MAX_DATE = "2024-12-31"
MINUTE_START = "2025-12-01"
MINUTE_END = "2026-09-30"
SEALED_CUTOFF_YYYYMMDD = "20260930"
SEALED_CUTOFF_ISO = "2026-09-30"

SEGMENTS = {
    "S1": ("2020-01-01", "2022-07-31"),
    "S2": ("2022-08-01", "2023-12-31"),
    "S3": ("2024-01-01", "2026-09-30"),
}

# Stock 1m parquet files allowed (strictly <= 2026-09-30)
ALLOWED_STOCK_1M_MONTHS = [
    ("2025-12", QUANT_ROOT / "2025.parquet"),
    ("2026-01", QUANT_ROOT / "2026-01.parquet"),
    ("2026-02", QUANT_ROOT / "2026-02.parquet"),
    ("2026-03", QUANT_ROOT / "2026-03.parquet"),
    ("2026-04", QUANT_ROOT / "2026-04.parquet"),
    ("2026-05", QUANT_ROOT / "2026-05.parquet"),
    ("2026-06", QUANT_ROOT / "2026-06.parquet"),
    ("2026-07", QUANT_ROOT / "2026-07.parquet"),
    ("2026-08", QUANT_ROOT / "2026-08.parquet"),
    ("2026-09", QUANT_ROOT / "2026-09.parquet"),
]

_DATE8_RE = re.compile(r"(20\d{2})(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])")
_DATE_ISO_RE = re.compile(r"(20\d{2})-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])")


def assert_not_sealed(value: str | Path) -> None:
    """Hard guard preventing access to any sealed date (>= 2026-10-01)."""
    s = str(value)
    for m in _DATE_ISO_RE.finditer(s):
        iso = f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
        if iso > SEALED_CUTOFF_ISO:
            raise RuntimeError(f"SEALED DATA VIOLATION: refused to access {s} (date {iso} > {SEALED_CUTOFF_ISO})")
    # Check basename or raw YYYYMMDD tokens
    base = Path(s).name if (os.sep in s or "/" in s) else s
    for m in _DATE8_RE.finditer(base):
        d8 = f"{m.group(1)}{m.group(2)}{m.group(3)}"
        if d8 > SEALED_CUTOFF_YYYYMMDD:
            raise RuntimeError(f"SEALED DATA VIOLATION: refused to access {s} (date {d8} > {SEALED_CUTOFF_YYYYMMDD})")


def list_safe_qmt_minute_files(month_prefix: str | None = None) -> list[tuple[str, str, Path]]:
    """List QMT 1m parquet files strictly <= 20260930 without ever opening sealed files.

    Returns list of (bond_code, trade_date_yyyymmdd, path).
    """
    if month_prefix is not None:
        mp = month_prefix.replace("-", "")
        if len(mp) != 6 or not mp.isdigit() or mp > "202609":
            raise RuntimeError(f"SEALED DATA VIOLATION: invalid month_prefix {month_prefix}")
    else:
        mp = None

    results: list[tuple[str, str, Path]] = []
    for entry in sorted(os.listdir(QMT_MINUTE_ROOT)):
        sub = QMT_MINUTE_ROOT / entry
        if not sub.is_dir():
            continue
        bond_code = entry.split(".")[0]
        for fname in sorted(os.listdir(sub)):
            if not fname.endswith(".parquet"):
                continue
            d8 = fname[:-8]
            if len(d8) != 8 or not d8.isdigit():
                continue
            if d8 > SEALED_CUTOFF_YYYYMMDD:
                # Explicitly skip sealed dates >= 20261001; never touch or stat them
                continue
            if d8 < "20251201":
                continue
            if mp is not None and not d8.startswith(mp):
                continue
            p = sub / fname
            assert_not_sealed(p)
            results.append((bond_code, d8, p))
    return results


def compute_prem_code_sha256() -> str:
    """Deterministic SHA-256 across all Python source files in cb_research/prem/."""
    h = hashlib.sha256()
    for p in sorted(PREM_ROOT.rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        rel = p.relative_to(PREM_ROOT).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def current_rss_gb() -> float:
    """Current process resident set size in GiB."""
    return psutil.Process(os.getpid()).memory_info().rss / (1024 ** 3)


def log_attempt(
    attempt_id: str,
    batch: str,
    role: str,
    spec: dict[str, Any],
    status: str,
    *,
    attempt_category: str = "prem_descriptive",
    metrics: dict[str, Any] | None = None,
    artifact: str | None = None,
    log_path: Path | None = None,
) -> dict[str, Any]:
    """Append a single JSONL record to cb_research/research_log/attempts.jsonl.

    Uses selection_key=None so data-layer & descriptive runs do not inflate the N=83
    strategy selection count.
    """
    target = log_path or ATTEMPTS_LOG_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    record: dict[str, Any] = {
        "attempt_id": attempt_id,
        "batch": batch,
        "role": role,
        "spec": spec,
        "code_sha256": compute_prem_code_sha256(),
        "utc": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "attempt_category": attempt_category,
        "selection_key": None,
        "rss_gb": round(current_rss_gb(), 3),
    }
    if metrics is not None:
        record["metrics"] = metrics
    if artifact is not None:
        record["artifact"] = artifact
        ap = Path(artifact)
        if ap.exists() and ap.is_file():
            record["artifact_sha256"] = hashlib.sha256(ap.read_bytes()).hexdigest()
    with target.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record
