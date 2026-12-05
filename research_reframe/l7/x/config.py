"""Configuration and governance constants for L7 Module X (cross-sectional ladder).

Binding specs:
- D:\\quant\\research_reframe\\l7_design\\L7_SYNTHESIS_v1.0.md (Rulings 4, 7, 8)
- D:\\quant\\research_reframe\\l5_design\\L5_ROUND1_SYNTHESIS.md (§4, §7)
- Reviews: L7_REVIEW_opus.md (F6-F9, F13, F18) & L7_REVIEW_gemini.md (C4, M1, M2)

Hard boundaries:
- NEVER read data dated >= 2025-01-01 or >= 2026-10-01.
- Process-tree RSS <= 5.0 GiB; GPU VRAM <= 7.0 GiB.
- Every fit logged to D:\\quant\\research_reframe\\research_log\\attempts.jsonl with trial_family="l7_x".
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

from ...dataset import OUT
from ...ranking_v2 import SEED as BASE_SEED

X_DIR = OUT / "l7" / "x"
RESULTS_DIR = X_DIR / "results"
PRED_DIR = RESULTS_DIR / "predictions"
CKPT_DIR = RESULTS_DIR / "checkpoints"
REPORT_PATH = X_DIR / "REPORT.md"

ATTEMPTS_PATH = OUT / "research_log" / "attempts.jsonl"
PANEL_PATH = OUT / "data" / "panel.parquet"
SW_PIT_PATH = OUT / "data" / "sw_industry_pit.parquet"
E0_PRED_DIR = OUT / "l5" / "e0" / "results" / "predictions"
IMG_PRED_DIR = OUT / "l5" / "img" / "results" / "predictions"

TRIAL_FAMILY = "l7_x"

# Strict pre-test data boundaries
FOLDS: tuple[int, ...] = (2023, 2024, 2025)
MAX_ALLOWED_DATE = dt.date(2024, 12, 31)
TEST_START_DATE = dt.date(2025, 1, 1)
SEALED_CUTOFF = dt.date(2026, 10, 1)

# 5 deterministic seeds anchored to ranking_v2.SEED
SEEDS: tuple[int, ...] = tuple(BASE_SEED + i for i in range(5))

# Model ladder
MODELS: tuple[str, ...] = ("G0", "G1", "G1b", "G2")

# Evaluation constants
MEASURES: tuple[str, ...] = ("ex_open_limit", "all")
HAC_LAGS: int = 6
EQ_BOUND: float = 0.004
L7_COMBINED_HOLM_M: int = 3

# Split / embargo constants
EMBARGO_DAYS: int = 6
ES_VAL_FRAC: float = 0.10
ES_PURGE_DAYS: int = 12
CROSSFIT_BLOCKS: int = 4
CROSSFIT_EMBARGO_DAYS: int = 12

# Training hyperparameters (frozen across G0, G1, G1b, G2)
DAYS_PER_BATCH: int = 4          # 4 trading days per batch (strictly independent across batch dim)
GRAD_ACCUM_STEPS: int = 2        # effective batch = 8 days per optimizer step
LR: float = 1e-3
WEIGHT_DECAY: float = 1e-4
DROPOUT: float = 0.15
GRAD_CLIP: float = 1.0
MAX_EPOCHS: int = 40
PATIENCE: int = 7
WARMUP_EPOCHS: int = 2
USE_BF16: bool = True

# Positive-control training budget (synthetic Fold 2025)
PC_MAX_EPOCHS: int = 35
PC_PATIENCE: int = 8
PC_SEEDS: tuple[int, ...] = SEEDS[:3]  # 3 seeds for fast, low-variance positive controls (or 5 if fast)

# Architecture constants (same trunk, matched param budget within +-10%)
N_BASE_L3: int = 74
N_POS: int = 15
N_FEATURES: int = N_BASE_L3 + N_POS  # 89 C1_POS features
IND_EMB_DIM: int = 8
TRUNK_DIM: int = 128
TRUNK_LAYERS: int = 3
G1B_NUM_GROUPS: int = 32
G2_NUM_INDUCING: int = 128
G2_NUM_HEADS: int = 4
G2_NUM_ISAB_LAYERS: int = 2
G2_ISAB_DIM: int = 64
PARAM_PARITY_TOL: float = 0.10

# Resource caps (shared CPU, RTX 4060 Laptop 8GB)
MAX_RSS_GIB: float = 5.0
MAX_VRAM_GIB: float = 7.0
POLARS_THREADS: int = 3
TORCH_CPU_THREADS: int = 2
LGBM_THREADS: int = 4
MAX_RUNTIME_HOURS: float = 12.0
