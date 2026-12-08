"""Frozen configuration, constants, paths, and hard date guards for L7 Allocation v0.2.

Hard rules:
- Strictly < 2025-01-01 (NEVER read or retain data >= 2025-01-01 or >= 2026-10-01).
- Zero interpolation of missing / suspended / inactive values (suspensions are NULL).
- CPU only, RSS <= 5.0 GiB.
- Never modify D:\\quant\\qmt, decision_v2/v3, p0_1_tick_cost, or l7/{roles,e,t}.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path
from typing import Any

import polars as pl

from ...l5.probe.data import tree_rss_gib
from research_reframe.common.paths import quant_root as _quant_root

# Hard date boundaries
HARD_CUTOFF_DATE: dt.date = dt.date(2025, 1, 1)
HOLDOUT_CUTOFF_DATE: dt.date = dt.date(2026, 10, 1)
MAX_ALLOWED_DATE: dt.date = dt.date(2024, 12, 31)

# Study windows
STOCK_WARMUP_START: dt.date = dt.date(2013, 9, 1)   # Warmup for 60d trailing amount before 2014-02-21
SW2014_START_DATE: dt.date = dt.date(2014, 2, 21)   # First trading day of SW2014 taxonomy
SW2021_START_DATE: dt.date = dt.date(2021, 7, 30)   # First trading day of SW2021 taxonomy
EVAL_START_DATE: dt.date = dt.date(2015, 1, 1)      # Confirmatory track start (ALL 2015-2024)
EVAL_END_DATE: dt.date = dt.date(2024, 12, 31)
EX_EPISODE_START: dt.date = dt.date(2024, 9, 1)     # ex-2024-09..11 exclusion window
EX_EPISODE_END: dt.date = dt.date(2024, 11, 30)
STAMP_CUT_DATE: dt.date = dt.date(2023, 8, 28)      # A-share stamp duty cut 10bp -> 5bp

# Compute limits
MAX_RSS_GIB: float = 5.0

# Paths
QUANT_ROOT: Path = _quant_root()  # QUANT_DATA_ROOT env var, default D:\quant (common/paths.py)
REFRAME_ROOT: Path = QUANT_ROOT / "research_reframe"
DATA_DIR: Path = REFRAME_ROOT / "data"
ALLOC_DIR: Path = REFRAME_ROOT / "l7" / "alloc"
RESULTS_DIR: Path = ALLOC_DIR / "results"
PREREG_PATH: Path = ALLOC_DIR / "PREREG.md"
REPORT_PATH: Path = ALLOC_DIR / "REPORT.md"
ATTEMPTS_LOG_PATH: Path = REFRAME_ROOT / "research_log" / "attempts.jsonl"

DAILY_EXT_PATH: Path = DATA_DIR / "daily_ext_2011_2019.parquet"
PANEL_PATH: Path = DATA_DIR / "panel.parquet"
MARKET_DAILY_PATH: Path = DATA_DIR / "market_daily_2011_2024.parquet"
SW_PIT_PATH: Path = DATA_DIR / "sw_industry_pit.parquet"
SG0_PATH: Path = REFRAME_ROOT / "l7" / "t" / "results" / "sg0_daily_2011_2024.parquet"
E_DAILY_PATH: Path = REFRAME_ROOT / "l7" / "e" / "results" / "e_daily.parquet"
IMG_PRED_DIR: Path = REFRAME_ROOT / "l5" / "img" / "results" / "predictions"

TRIAL_FAMILY: str = "l7_alloc"

# Frozen basket parameters
BASKET_TOP_K: int = 10
TRAIL_AMT_WINDOW: int = 60          # Calendar trading days [t - 59, t]
BASKET_CAPITAL: float = 1_000_000.0 # Reference basket capital matching decision_v3
ALLOC_SECTOR_TICKET_VAL: float = 10_000.0  # Reference 10% sleeve of 1M RMB across 10 names = 10k/stock

# Canonical small-cap book allocation cost rates from decision_v3 / l7/e/results/e_costs.csv
# (V0/V4 measured 43.3-43.7 bp RT: ~18bp buy + 28bp sell pre-stamp-cut, 23bp sell post-stamp-cut)
BOOK_BUY_COST_RATE: float = 0.00180
BOOK_SELL_COST_PRE_STAMP: float = 0.00280
BOOK_SELL_COST_POST_STAMP: float = 0.00230

# Frozen optimization & grid parameters (PREREG.md §3-4)
WINDOWS: tuple[int, ...] = (60, 120, 250)
FREQS: tuple[str, ...] = ("weekly", "monthly")
PRIMARY_WINDOW: int = 120
PRIMARY_FREQ: str = "monthly"
PRIMARY_GAMMA: float = 5.0
GAMMA_SENSITIVITY: tuple[float, ...] = (2.0, 5.0, 10.0)
HOLDING_DAYS: dict[str, int] = {"weekly": 5, "monthly": 21}

# Fixed expected return signal & shrinkage rules
MOM_LOOKBACK: int = 252
MOM_SKIP: int = 21
REV_LOOKBACK: int = 21
PRIOR_IC_MONTHLY: float = 0.05      # Fixed Grinold-Kahn shrinkage toward zero (no tuning)
Z_CLIP: float = 3.0

# Statistical testing parameters (PREREG.md §4)
BOOT_MEAN_BLOCK: float = 20.0
BOOT_N_REPS: int = 10_000
PERM_N_REPS: int = 500
RANDOM_SEED: int = 20261203

# Descriptive BIG6 (strictly excluded from confirmatory universe)
BIG6_BANKS: tuple[str, ...] = (
    "601398.XSHG",
    "601939.XSHG",
    "601288.XSHG",
    "601988.XSHG",
    "601328.XSHG",
    "601658.XSHG",
)


def book_cost_rates(exec_date: dt.date) -> tuple[float, float]:
    """Return canonical (buy_rate, sell_rate) for the small-cap book on `exec_date`."""
    sell = BOOK_SELL_COST_POST_STAMP if exec_date >= STAMP_CUT_DATE else BOOK_SELL_COST_PRE_STAMP
    return BOOK_BUY_COST_RATE, sell


def assert_strict_pre_2025(df: pl.DataFrame, label: str, date_col: str = "date") -> None:
    """Hard assertion that no row has date >= 2025-01-01 or >= 2026-10-01."""
    if len(df) == 0:
        return
    max_d = df[date_col].max()
    assert max_d is not None, f"{label}: empty date column"
    if isinstance(max_d, dt.datetime):
        max_d = max_d.date()
    assert max_d < HARD_CUTOFF_DATE, f"{label}: forbidden date >= 2025-01-01 read: {max_d}"
    assert max_d < HOLDOUT_CUTOFF_DATE, f"{label}: forbidden date >= 2026-10-01 read: {max_d}"
    assert max_d <= MAX_ALLOWED_DATE, f"{label}: date exceeds 2024-12-31: {max_d}"


def check_rss(label: str = "") -> float:
    """Check and assert process tree RSS <= MAX_RSS_GIB."""
    rss = float(tree_rss_gib())
    assert rss <= MAX_RSS_GIB, f"RSS limit exceeded ({label}): {rss:.3f} GiB > {MAX_RSS_GIB:.1f} GiB"
    return rss


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def log_attempt(row: dict[str, Any]) -> None:
    """Append a structured audit entry to `research_log/attempts.jsonl`."""
    record = {
        "trial_family": TRIAL_FAMILY,
        "scope": TRIAL_FAMILY,
        "experiment": "L7-ALLOC-v0.2",
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        "test_access": False,
        "holdout_access": False,
        "max_date_read": MAX_ALLOWED_DATE.isoformat(),
        "rss_gib": round(float(tree_rss_gib()), 3),
        **row,
    }
    ATTEMPTS_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with ATTEMPTS_LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=str, allow_nan=True, ensure_ascii=False) + "\n")
