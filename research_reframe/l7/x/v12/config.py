"""Configuration, boundary guards, and attempt logging for L7 Module X v1.2 Stage 1.

Binding spec:
    D:\\quant\\research_reframe\\l7_design\\L7_X_SYNTHESIS_v1.2.md
    D:\\quant\\research_reframe\\l7_design\\reviews\\L7_X_AMEND_REVIEW_opus.md
    D:\\quant\\research_reframe\\l7_design\\reviews\\L7_X_AMEND_REVIEW_gemini.md
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path
from typing import Any

import polars as pl

from ....dataset import OUT
from ....l4.access import HOLDOUT_START
from ....l5.img.config import (
    ATTEMPTS_PATH,
    FOLDS,
    LGBM_THREADS,
    MAX_ALLOWED_DATE,
    MAX_RSS_GIB,
    MEASURES,
    PANEL_PATH,
    PRED_DIR as IMG_PRED_DIR,
    SEALED_CUTOFF,
)
from ....l5.probe.data import tree_rss_gib
from ....ranking_v2 import SEED

# Directories & paths
V12_DIR: Path = OUT / "l7" / "x" / "v12"
RESULTS_DIR: Path = V12_DIR / "results"
PRED_DIR: Path = RESULTS_DIR / "predictions"
FEAT_CACHE_PATH: Path = RESULTS_DIR / "stage1_features.npz"
DIAG_CACHE_PATH: Path = RESULTS_DIR / "graph_diagnostics.json"
SUMMARY_PATH: Path = RESULTS_DIR / "stage1_summary.json"
BT_RETURNS_PATH: Path = RESULTS_DIR / "stage1_backtest_returns.csv"
BT_COSTS_PATH: Path = RESULTS_DIR / "stage1_backtest_costs.csv"
REPORT_PATH: Path = V12_DIR / "STAGE1_REPORT.md"

DESIGN_DOC_PATH: Path = OUT / "l7_design" / "L7_X_SYNTHESIS_v1.2.md"
EXT_PATH: Path = OUT / "data" / "daily_ext_2011_2019.parquet"
SW_PIT_PATH: Path = OUT / "data" / "sw_industry_pit.parquet"

# Strict data access boundaries
FORBIDDEN_TEST_START: dt.date = dt.date(2025, 1, 1)
FORBIDDEN_HOLDOUT_START: dt.date = dt.date(2026, 10, 1)
PANEL_START_DATE: dt.date = dt.date(2020, 1, 2)
WARMUP_START_DATE: dt.date = dt.date(2018, 10, 1)  # ~300 trading days before 2020-01-02 for W=60 & POS_250

# Robustness lens exclusion window (2024-09..11)
EX_WINDOW_START: dt.date = dt.date(2024, 9, 1)
EX_WINDOW_END: dt.date = dt.date(2024, 11, 30)

# Graph & feature grid
SPEEDS: tuple[int, ...] = (5, 20, 60)
K_GRID: tuple[int, ...] = (10, 20, 40)
PRIMARY_K: int = 20
MIN_OVERLAP_FRAC: float = 0.67
BASE_SIGNALS: tuple[str, ...] = ("ret1", "ret5", "pos250")

# L7 combined Holm family (m = 3): Modules {T, P, X}
L7_HOLM_M: int = 3
L7_MODULE_T_RAW_P: float = 0.9863
L7_MODULE_P_RAW_P: float = 0.6041

# Reproduction gate reference (frozen C1_POS ex_open_limit pooled IC)
C1_POS_REF_EX_IC: float = 0.11178702927377399

# Logging metadata
TRIAL_FAMILY: str = "l7_x_v12_stage1"
ATTEMPT_NOTE: str = "third attempt at I012"
IDEA_ID: str = "I012"


def is_bse_symbol(symbol: str) -> bool:
    """Return True if symbol belongs to Beijing Stock Exchange (.XBSE / BSE codes)."""
    s = str(symbol)
    return (
        s.endswith(".XBSE")
        or ("XBSE" in s)
        or s.startswith(("43", "83", "87", "92"))
    )


def is_bse_expr(col: str = "symbol") -> pl.Expr:
    """Polars expression identifying Beijing Stock Exchange (.XBSE / BSE codes)."""
    c = pl.col(col)
    return (
        c.str.ends_with(".XBSE")
        | c.str.contains("XBSE")
        | c.str.starts_with("43")
        | c.str.starts_with("83")
        | c.str.starts_with("87")
        | c.str.starts_with("92")
    )


def assert_safe_dates(
    max_date: dt.date | None,
    limit_date: dt.date = MAX_ALLOWED_DATE,
    label: str = "data",
) -> None:
    """Hard assertion forbidding any data dated >= 2025-01-01 or >= 2026-10-01 or > limit_date."""
    if (
        limit_date > MAX_ALLOWED_DATE
        or limit_date >= FORBIDDEN_TEST_START
        or limit_date >= FORBIDDEN_HOLDOUT_START
        or limit_date >= SEALED_CUTOFF
        or limit_date >= HOLDOUT_START
    ):
        raise ValueError(f"{label}: limit_date {limit_date} violates hard pre-test/holdout boundary")
    if max_date is not None:
        if (
            max_date > limit_date
            or max_date >= FORBIDDEN_TEST_START
            or max_date >= FORBIDDEN_HOLDOUT_START
            or max_date >= SEALED_CUTOFF
            or max_date >= HOLDOUT_START
        ):
            raise RuntimeError(f"{label}: observed date {max_date} violates hard boundary (limit={limit_date})")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_rss(tag: str = "") -> float:
    rss = tree_rss_gib()
    if rss > MAX_RSS_GIB:
        raise MemoryError(f"RSS {rss:.3f} GiB exceeded {MAX_RSS_GIB:.1f} GiB at {tag}")
    return rss


def log_v12_attempt(row: dict[str, Any]) -> None:
    """Append a structured record to `research_log/attempts.jsonl`."""
    record = {
        "trial_family": TRIAL_FAMILY,
        "scope": TRIAL_FAMILY,
        "idea_id": IDEA_ID,
        "note": ATTEMPT_NOTE,
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        "test_access": False,
        "holdout_access": False,
        "max_date_read": MAX_ALLOWED_DATE.isoformat(),
        "rss_gib": round(tree_rss_gib(), 3),
        **row,
    }
    with ATTEMPTS_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=str, allow_nan=True, ensure_ascii=False) + "\n")


def graph_feature_names(k: int, speeds: tuple[int, ...] = SPEEDS) -> list[str]:
    names: list[str] = []
    for w in speeds:
        for sig in BASE_SIGNALS:
            names.append(f"graph_k{k}_w{w}_{sig}")
    return names


def ind_feature_names() -> list[str]:
    return [f"ind_cs_{sig}" for sig in BASE_SIGNALS]


def placebo_feature_names(k: int = PRIMARY_K, speeds: tuple[int, ...] = SPEEDS) -> list[str]:
    names: list[str] = []
    for w in speeds:
        for sig in BASE_SIGNALS:
            names.append(f"placebo_k{k}_w{w}_{sig}")
    return names


__all__ = [
    "ATTEMPTS_PATH",
    "ATTEMPT_NOTE",
    "BASE_SIGNALS",
    "BT_COSTS_PATH",
    "BT_RETURNS_PATH",
    "C1_POS_REF_EX_IC",
    "DESIGN_DOC_PATH",
    "DIAG_CACHE_PATH",
    "EX_WINDOW_END",
    "EX_WINDOW_START",
    "EXT_PATH",
    "FEAT_CACHE_PATH",
    "FOLDS",
    "FORBIDDEN_HOLDOUT_START",
    "FORBIDDEN_TEST_START",
    "IDEA_ID",
    "IMG_PRED_DIR",
    "K_GRID",
    "L7_HOLM_M",
    "L7_MODULE_P_RAW_P",
    "L7_MODULE_T_RAW_P",
    "LGBM_THREADS",
    "MAX_ALLOWED_DATE",
    "MAX_RSS_GIB",
    "MEASURES",
    "MIN_OVERLAP_FRAC",
    "PANEL_PATH",
    "PANEL_START_DATE",
    "PRED_DIR",
    "PRIMARY_K",
    "REPORT_PATH",
    "RESULTS_DIR",
    "SEED",
    "SPEEDS",
    "SUMMARY_PATH",
    "SW_PIT_PATH",
    "TRIAL_FAMILY",
    "V12_DIR",
    "WARMUP_START_DATE",
    "assert_safe_dates",
    "check_rss",
    "graph_feature_names",
    "ind_feature_names",
    "is_bse_expr",
    "is_bse_symbol",
    "log_v12_attempt",
    "placebo_feature_names",
    "sha256_file",
]
