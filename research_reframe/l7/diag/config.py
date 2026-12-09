"""Frozen configuration, paths, seeds, and hard date guards for L7 Module D (E019 / I022).

Authoritative spec: D:\\quant\\research_reframe\\l7_design\\L7_DIAG_SYNTHESIS_v0.2.md (R1-R11).
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path
from typing import Any

import polars as pl
import psutil
from research_reframe.common.paths import quant_root as _quant_root


def tree_rss_gib() -> float:
    proc = psutil.Process()
    total = proc.memory_info().rss
    for child in proc.children(recursive=True):
        try:
            total += child.memory_info().rss
        except psutil.NoSuchProcess:
            pass
    return total / (2**30)

# Strict date boundaries (R1)
HARD_CUTOFF_DATE: dt.date = dt.date(2025, 1, 1)
HOLDOUT_CUTOFF_DATE: dt.date = dt.date(2026, 10, 1)
MAX_ALLOWED_DATE: dt.date = dt.date(2024, 12, 31)
PANEL_START_DATE: dt.date = dt.date(2020, 1, 2)
SG0L_WARMUP_START: dt.date = dt.date(2021, 6, 1)

EX_EPISODE_START: dt.date = dt.date(2024, 9, 1)
EX_EPISODE_END: dt.date = dt.date(2024, 11, 30)

# Frozen prediction files (explicit list, NO glob, R1)
EXPLICIT_PRED_FILES: tuple[tuple[int, int, str], ...] = (
    (2023, 2022, "fold2023_POS.parquet"),
    (2024, 2023, "fold2024_POS.parquet"),
    (2025, 2024, "fold2025_POS.parquet"),
)

# Frozen V3 training slope from 2020-2021 (l7/e/results/e_summary.json, strictly <= 2021-12-31)
V3_TRAIN_BETA_RANK: float = 0.19904352940112677

# Compute & memory caps
MAX_RSS_GIB: float = 5.0

# Paths
QUANT_ROOT: Path = _quant_root()  # QUANT_DATA_ROOT env var, default D:\quant (common/paths.py)
REFRAME_ROOT: Path = QUANT_ROOT / "research_reframe"
DATA_DIR: Path = REFRAME_ROOT / "data"
DIAG_DIR: Path = REFRAME_ROOT / "l7" / "diag"
RESULTS_DIR: Path = DIAG_DIR / "results"
PREREG_PATH: Path = DIAG_DIR / "PREREG.md"
REPORT_PATH: Path = DIAG_DIR / "REPORT.md"

PANEL_PATH: Path = DATA_DIR / "panel.parquet"
SW_PIT_PATH: Path = DATA_DIR / "sw_industry_pit.parquet"
IMG_PRED_DIR: Path = REFRAME_ROOT / "l5" / "img" / "results" / "predictions"
E_DAILY_PATH: Path = REFRAME_ROOT / "l7" / "e" / "results" / "e_daily.parquet"
E_RETURNS_PATH: Path = REFRAME_ROOT / "l7" / "e" / "results" / "e_returns.csv"
SG0_DAILY_PATH: Path = REFRAME_ROOT / "l7" / "t" / "results" / "sg0_daily_2011_2024.parquet"
INDEX_DAILY_DIR: Path = QUANT_ROOT / "cb_quant_db" / "data" / "parquet" / "index_daily" / "source=pytdxdata"
ATTEMPTS_LOG_PATH: Path = REFRAME_ROOT / "research_log" / "attempts.jsonl"
IDEAS_CSV_PATH: Path = QUANT_ROOT / "ideas" / "ideas.csv"
EXPERIMENTS_CSV_PATH: Path = QUANT_ROOT / "ideas" / "experiments.csv"

# Governance identifiers (R11)
TRIAL_FAMILY: str = "l7_diag"
EXPERIMENT_ID: str = "E019"
IDEA_ID: str = "I022"
SELECTION_DOF: list[str] = [
    "coarse_branch_from_{A,B,C,D,E,none}",
    "d2_liquidity_bse_flag",
]

# Fixed random seeds (reproducibility)
SEED_BOOTSTRAP: int = 20261204
SEED_NULL_A: int = 2026120401
SEED_NULL_B: int = 2026120402
SEED_SG0L: int = 2026120403

# Monte Carlo counts (R4, R5)
BOOT_MEAN_BLOCK: float = 20.0
BOOT_N_REPS: int = 2500
NULL_A_REPS: int = 200
NULL_B_REPS: int = 100
SG0L_DRAWS: int = 50

# Headline reference CAGRs from l7/e/results/e_daily.parquet (for < 0.1 pp bridge gate)
REF_CAGR: dict[str, dict[str, float]] = {
    "V0": {"full": 0.250018, "ex_ep": -0.075833},
    "V3": {"full": 0.313275, "ex_ep": -0.027094},
    "V4": {"full": 0.276982, "ex_ep": -0.014470},
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assert_max_date_le_2024(
    df: pl.DataFrame,
    label: str,
    date_col: str = "date",
    max_date: dt.date = MAX_ALLOWED_DATE,
) -> None:
    """Hard R1 truncation guard: reject any date >= 2025-01-01 or > max_date."""
    if len(df) == 0:
        return
    max_d = df[date_col].max()
    assert max_d is not None, f"{label}: empty {date_col}"
    if isinstance(max_d, dt.datetime):
        max_d = max_d.date()
    assert max_d < HARD_CUTOFF_DATE, f"{label}: forbidden date >= 2025-01-01: {max_d}"
    assert max_d < HOLDOUT_CUTOFF_DATE, f"{label}: forbidden holdout date >= 2026-10-01: {max_d}"
    assert max_d <= max_date, f"{label}: max date {max_d} exceeds {max_date}"


def filter_minute_files_le_2024(root: Path = QUANT_ROOT, years: tuple[int, ...] = (2022, 2023, 2024)) -> list[Path]:
    """Filter minute parquet file paths by year <= 2024 BEFORE opening any file (R1)."""
    out: list[Path] = []
    for y in years:
        assert y <= 2024, f"Forbidden minute file year: {y} > 2024"
        p = root / f"{y}.parquet"
        assert p.exists(), f"Expected minute parquet not found: {p}"
        out.append(p)
    # Double-check none of the returned paths mention >= 2025
    for p in out:
        stem_year = int(p.stem[:4])
        assert stem_year <= 2024, f"Forbidden minute file selected: {p}"
    return out


def check_rss(label: str = "") -> float:
    rss = float(tree_rss_gib())
    assert rss <= MAX_RSS_GIB, f"RSS limit exceeded ({label}): {rss:.3f} GiB > {MAX_RSS_GIB:.1f} GiB"
    return rss


def log_attempt(row: dict[str, Any]) -> None:
    """Append a structured audit entry to `research_log/attempts.jsonl` (R11)."""
    record = {
        "trial_family": TRIAL_FAMILY,
        "scope": TRIAL_FAMILY,
        "experiment": EXPERIMENT_ID,
        "idea_id": IDEA_ID,
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        "test_access": False,
        "holdout_access": False,
        "max_date_read": MAX_ALLOWED_DATE.isoformat(),
        "fits": 0,
        "selection_dof": SELECTION_DOF,
        "window_2022_2024_spent_for_design_discovery": True,
        "rss_gib": round(float(tree_rss_gib()), 3),
        **row,
    }
    ATTEMPTS_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with ATTEMPTS_LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=str, allow_nan=True, ensure_ascii=False) + "\n")
