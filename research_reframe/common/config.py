"""Shared paths, hard date boundaries, and benchmarked Ryzen 9 7945HX CPU/RAM defaults.

Hardware benchmarked (2026-12-04): AMD Ryzen 9 7945HX (16 physical cores / 32 logical threads),
31.19 GiB RAM. Defaults are chosen from `bench_cpu.py` (`bench_results.json`) to keep >= 2-4
physical cores and >= 6 GiB RAM free.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import polars as pl
import psutil
from research_reframe.common.paths import quant_root as _quant_root

# ---------------------------------------------------------------------------
# Hard data boundaries (never read >= 2025-01-01 or >= 2026-10-01)
# ---------------------------------------------------------------------------
HARD_CUTOFF_DATE: dt.date = dt.date(2025, 1, 1)
HOLDOUT_CUTOFF_DATE: dt.date = dt.date(2026, 10, 1)
MAX_ALLOWED_DATE: dt.date = dt.date(2024, 12, 31)
PANEL_START_DATE: dt.date = dt.date(2020, 1, 2)

# Standard episode exclusion window (ex-2024-09..11 lens)
EX_EPISODE_START: dt.date = dt.date(2024, 9, 1)
EX_EPISODE_END: dt.date = dt.date(2024, 11, 30)

# Explicit frozen C1_POS prediction files (NO glob)
EXPLICIT_PRED_FILES: tuple[tuple[int, int, str], ...] = (
    (2023, 2022, "fold2023_POS.parquet"),
    (2024, 2023, "fold2024_POS.parquet"),
    (2025, 2024, "fold2025_POS.parquet"),
)

# Frozen V3 training slope derived strictly on 2020-2021 (l7/e/results/e_summary.json)
V3_TRAIN_BETA_RANK: float = 0.19904352940112677

# ---------------------------------------------------------------------------
# Benchmarked CPU & memory defaults (Ryzen 9 7945HX 16C/32T, 31.19 GiB RAM)
# ---------------------------------------------------------------------------
# Polars: t=12 hits 0.97s (fastest compute 0.85s vs 1.43s at t=3, avoids t>=24 SMT slowdown)
POLARS_MAX_THREADS: int = 12
# LightGBM: n_jobs=12 gives 1.60x speedup vs n=6 (1.73s vs 2.76s) with bit-for-bit identical
# deterministic predictions (max |diff| = 0.0) while leaving 4 physical cores free.
LGBM_N_JOBS: int = 12
# ProcessPool (Windows spawn, decision_v3 ledgers): w=8 hits 2.91 runs/s (99% of peak),
# peak tree RSS 7.71 GiB, min available RAM 10.98 GiB (>= 6 GiB headroom).
POOL_WORKERS: int = 8
# Prevent BLAS thread oversubscription inside Polars / LightGBM / ProcessPool workers
OPENBLAS_NUM_THREADS: int = 1
MKL_NUM_THREADS: int = 1
WORKER_POLARS_THREADS: int = 1

# Memory guardrails (aligned with l4/engineering_v2/resources.py 12 GiB tree limit + >=6 GiB free)
MAX_TREE_RSS_GIB: float = 12.0
MIN_FREE_RAM_GIB: float = 6.0

# ---------------------------------------------------------------------------
# Canonical repository paths
# ---------------------------------------------------------------------------
QUANT_ROOT: Path = _quant_root()  # QUANT_DATA_ROOT env var, default D:\quant (common/paths.py)
REFRAME_ROOT: Path = QUANT_ROOT / "research_reframe"
DATA_DIR: Path = REFRAME_ROOT / "data"
CACHE_DIR: Path = DATA_DIR / "cache"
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


def apply_cpu_env_defaults(
    *,
    polars_threads: int = POLARS_MAX_THREADS,
    openblas_threads: int = OPENBLAS_NUM_THREADS,
    mkl_threads: int = MKL_NUM_THREADS,
) -> None:
    """Set benchmarked thread-pool env defaults (call BEFORE importing polars/numpy)."""
    os.environ.setdefault("POLARS_MAX_THREADS", str(polars_threads))
    os.environ.setdefault("OPENBLAS_NUM_THREADS", str(openblas_threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(mkl_threads))


def recommended_pool_workers(
    *,
    per_worker_gib: float = 0.9,
    max_workers: int = POOL_WORKERS,
    min_free_gib: float = MIN_FREE_RAM_GIB,
) -> int:
    """Return safe ProcessPool worker count leaving >= `min_free_gib` system RAM free."""
    avail_gib = psutil.virtual_memory().available / (2**30)
    budget = max(0.0, avail_gib - min_free_gib)
    by_ram = max(1, int(budget // max(per_worker_gib, 0.1)))
    phys = psutil.cpu_count(logical=False) or 4
    by_cpu = max(1, phys - 2)
    return max(1, min(max_workers, by_ram, by_cpu))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def assert_max_date_le_2024(
    df: pl.DataFrame,
    label: str,
    date_col: str = "date",
    max_date: dt.date = MAX_ALLOWED_DATE,
) -> None:
    """Hard truncation guard: reject any date >= 2025-01-01, >= 2026-10-01, or > `max_date`."""
    if len(df) == 0:
        return
    max_d = df[date_col].max()
    assert max_d is not None, f"{label}: empty {date_col}"
    if isinstance(max_d, dt.datetime):
        max_d = max_d.date()
    assert max_d < HARD_CUTOFF_DATE, f"{label}: forbidden date >= 2025-01-01: {max_d}"
    assert max_d < HOLDOUT_CUTOFF_DATE, f"{label}: forbidden holdout date >= 2026-10-01: {max_d}"
    assert max_d <= max_date, f"{label}: max date {max_d} exceeds {max_date}"


def filter_minute_files_le_2024(
    root: Path = QUANT_ROOT,
    years: tuple[int, ...] = (2022, 2023, 2024),
) -> list[Path]:
    """Filter minute parquet paths to year <= 2024 BEFORE opening any file."""
    return filter_minute_files(root=root, years=years, policy=RESEARCH_POLICY)


@dataclass(frozen=True)
class WindowPolicy:
    """Mode-aware date boundary policy (F01/F02).

    - `mode="research"` (default everywhere): hard-locked `<= 2024-12-31` (fail-closed).
    - `mode="exam"`: permitted ONLY when minted by `exam_runner.verify_exam_authorization()`
      with a non-empty `auth_token` and `max_date < HOLDOUT_CUTOFF_DATE` (`<= 2026-09-30`).
    """

    mode: Literal["research", "exam"] = "research"
    max_date: dt.date = MAX_ALLOWED_DATE
    auth_token: str | None = None

    def __post_init__(self) -> None:
        if self.max_date >= HOLDOUT_CUTOFF_DATE:
            raise PermissionError(
                f"WindowPolicy max_date {self.max_date} reaches/exceeds sealed cutoff {HOLDOUT_CUTOFF_DATE}"
            )
        if self.mode == "research":
            if self.max_date >= HARD_CUTOFF_DATE:
                raise PermissionError(
                    f"Research WindowPolicy cannot exceed {MAX_ALLOWED_DATE}; got {self.max_date}"
                )
        elif self.mode == "exam":
            if not self.auth_token or not str(self.auth_token).strip():
                raise PermissionError("Exam WindowPolicy requires a non-empty auth_token from exam_runner.")
        else:
            raise ValueError(f"Unknown WindowPolicy mode={self.mode!r}")


RESEARCH_POLICY: WindowPolicy = WindowPolicy(mode="research", max_date=MAX_ALLOWED_DATE, auth_token=None)


def assert_policy_date(
    max_d: dt.date | None,
    label: str,
    policy: WindowPolicy = RESEARCH_POLICY,
) -> None:
    """Assert `max_d` respects `policy` (research <= 2024-12-31; exam <= policy.max_date < 2026-10-01)."""
    if max_d is None:
        return
    if isinstance(max_d, dt.datetime):
        max_d = max_d.date()
    if max_d >= HOLDOUT_CUTOFF_DATE:
        raise PermissionError(f"{label}: forbidden holdout date >= {HOLDOUT_CUTOFF_DATE}: {max_d}")
    if policy.mode == "research" and max_d >= HARD_CUTOFF_DATE:
        raise PermissionError(f"{label}: forbidden date >= {HARD_CUTOFF_DATE} under research policy: {max_d}")
    if max_d > policy.max_date:
        raise PermissionError(f"{label}: max date {max_d} exceeds {policy.mode} policy {policy.max_date}")


def filter_minute_files(
    root: Path = QUANT_ROOT,
    years: tuple[int, ...] = (2022, 2023, 2024),
    policy: WindowPolicy = RESEARCH_POLICY,
) -> list[Path]:
    """Filter minute parquet paths strictly within `policy.max_date.year` BEFORE opening any file."""
    max_yr = int(policy.max_date.year)
    if policy.mode == "research":
        max_yr = min(max_yr, 2024)
    out: list[Path] = []
    for y in years:
        assert y <= max_yr, f"Forbidden minute file year: {y} > {max_yr} (mode={policy.mode})"
        p = root / f"{y}.parquet"
        assert p.exists(), f"Expected minute parquet not found: {p}"
        out.append(p)
    for p in out:
        assert int(p.stem[:4]) <= max_yr, f"Forbidden minute file selected: {p}"
    return out


SHADOW_DATA_DIR: Path = Path(__file__).resolve().parents[1] / "holdout" / "data" / "shadow"


def forbid_shadow_path(path: Path | str) -> None:
    """Refuse any research loader attempting to read from `holdout/data/shadow/` (V1-CONVERGE §6)."""
    p_res = Path(path).resolve()
    shadow_res = SHADOW_DATA_DIR.resolve()
    if p_res == shadow_res or p_res.is_relative_to(shadow_res):
        raise PermissionError(f"Research loaders are forbidden from reading shadow store: {p_res}")
    # Also guard relative/unmounted shadow path strings
    norm = str(path).replace("\\", "/").lower()
    if "holdout/data/shadow" in norm:
        raise PermissionError(f"Research loaders are forbidden from reading shadow store: {path}")
