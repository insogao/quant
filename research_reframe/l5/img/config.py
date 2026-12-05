"""Configuration for L5-IMG aligned to JKX (2023, JF) and v1.1 revision directions."""
from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass
from pathlib import Path

from ...dataset import OUT
from ...ranking_v2 import SEED as BASE_SEED

IMG_DIR = OUT / "l5" / "img"
SAMPLES_DIR = IMG_DIR / "samples"
RESULTS_DIR = IMG_DIR / "results"
CKPT_DIR = RESULTS_DIR / "checkpoints"
PRED_DIR = RESULTS_DIR / "predictions"
LGBM_DIR = RESULTS_DIR / "lgbm"
REPORT_PATH = IMG_DIR / "REPORT.md"
ATTEMPTS_PATH = OUT / "research_log" / "attempts.jsonl"

PANEL_PATH = OUT / "data" / "panel.parquet"
FACTOR_PATH_PRIMARY = Path(r"D:\quant\复权因子\all.parquet")
FACTOR_PATH_FALLBACK = OUT.parent / "cb_quant_db" / "data" / "stock_adjustment_factors" / "all.parquet"

# Strict data access boundary: folds 2023/2024/2025 validate on 2022/2023/2024.
# Never read any test year (>= 2025-01-01) or sealed holdout (>= 2026-10-01).
FOLDS: tuple[int, ...] = (2023, 2024, 2025)
MAX_ALLOWED_DATE = dt.date(2024, 12, 31)
SEALED_CUTOFF = dt.date(2026, 10, 1)

# 5 deterministic seeds anchored to ranking_v2.SEED
SEEDS: tuple[int, ...] = tuple(BASE_SEED + i for i in range(5))

# Fixed JKX training hyperparameters (frozen; no tuning)
LR: float = 1e-5
BATCH_SIZE: int = 128
PATIENCE: int = 2
MAX_EPOCHS: int = 30
DROPOUT: float = 0.5
LEAKY_RELU_SLOPE: float = 0.01
EMBARGO: int = 6
ES_VAL_FRAC: float = 0.10
MIN_VALID_FRAC: float = 0.80

# Resource & disk limits
MAX_RSS_GIB: float = 5.0
MAX_VRAM_GIB: float = 7.0
MAX_OUTPUT_GIB: float = 3.0
MAX_DATALOADER_WORKERS: int = 4
POLARS_THREADS: int = 3
LGBM_THREADS: int = 6

# Evaluation constants
MEASURES: tuple[str, ...] = ("ex_open_limit", "all")
HAC_LAGS: int = 6
EQ_BOUND: float = 0.004


@dataclass(frozen=True)
class WindowSpec:
    name: str
    window: int
    height: int
    width: int
    px_per_day: int
    num_blocks: int
    channels: tuple[int, ...]
    conv1_stride: tuple[int, int]
    conv1_dilation: tuple[int, int]
    conv1_padding: tuple[int, int]
    expected_fc_dim: int

    @property
    def min_valid_days(self) -> int:
        return int(math.ceil(MIN_VALID_FRAC * self.window - 1e-12))

    @property
    def vol_height(self) -> int:
        return self.height // 5

    @property
    def gap_height(self) -> int:
        return 1

    @property
    def price_height(self) -> int:
        return self.height - self.vol_height - self.gap_height

    @property
    def vol_start_row(self) -> int:
        return self.price_height + self.gap_height


# Exact JKX (2023, JF) Table 1 architectures:
# - I5  (32x15):  2 blocks (64, 128),           L1 stride=(1,1) dilation=(1,1) -> FC 15,360  (128 * 8 * 15)
# - I20 (64x60):  3 blocks (64, 128, 256),      L1 stride=(3,1) dilation=(2,1) -> FC 46,080  (256 * 3 * 60)
# - I60 (96x180): 4 blocks (64, 128, 256, 512), L1 stride=(3,1) dilation=(3,1) -> FC 184,320 (512 * 2 * 180)
#   (Note: I60 with dilation=(2,1) & padding=(4,1) also yields exact FC 184,320 = 512 * 2 * 180.)
WINDOW_SPECS: dict[str, WindowSpec] = {
    "I5": WindowSpec(
        name="I5",
        window=5,
        height=32,
        width=15,
        px_per_day=3,
        num_blocks=2,
        channels=(64, 128),
        conv1_stride=(1, 1),
        conv1_dilation=(1, 1),
        conv1_padding=(2, 1),
        expected_fc_dim=15_360,
    ),
    "I20": WindowSpec(
        name="I20",
        window=20,
        height=64,
        width=60,
        px_per_day=3,
        num_blocks=3,
        channels=(64, 128, 256),
        conv1_stride=(3, 1),
        conv1_dilation=(2, 1),
        conv1_padding=(7, 1),
        expected_fc_dim=46_080,
    ),
    "I60": WindowSpec(
        name="I60",
        window=60,
        height=96,
        width=180,
        px_per_day=3,
        num_blocks=4,
        channels=(64, 128, 256, 512),
        conv1_stride=(3, 1),
        conv1_dilation=(3, 1),
        conv1_padding=(6, 1),
        expected_fc_dim=184_320,
    ),
}

WINDOW_ORDER: tuple[str, ...] = ("I5", "I20", "I60")
