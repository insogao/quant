"""Configuration and governance constants for L7 Module X Amendment v1.1 (Gates 1–3).

Binding spec:
- D:\\quant\\research_reframe\\l7_design\\L7_X_AMENDMENT_v1.1.md

Hard boundaries:
- NEVER read data dated >= 2025-01-01 or >= 2026-10-01.
- Gates 2 & 3 use training-period days only (strictly date <= 2021-12-31, zero 2022–2024 validation labels).
- STOP after Gates 1–3; do NOT run real validation folds (2022–2024) without separate approval.
- Process-tree RSS <= 5.0 GiB; GPU VRAM reserved <= 7.0 GiB.
- Every fit logged to D:\\quant\\research_reframe\\research_log\\attempts.jsonl with
  trial_family="l7_x_v11_gates".
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

from ..config import (
    ATTEMPTS_PATH,
    DROPOUT,
    EMBARGO_DAYS,
    ES_PURGE_DAYS,
    GRAD_CLIP,
    IND_EMB_DIM,
    LR,
    MAX_ALLOWED_DATE,
    MAX_RSS_GIB,
    MAX_VRAM_GIB,
    N_FEATURES,
    PANEL_PATH,
    PARAM_PARITY_TOL,
    POLARS_THREADS,
    SEALED_CUTOFF,
    SEEDS,
    SW_PIT_PATH,
    TEST_START_DATE,
    TORCH_CPU_THREADS,
    TRUNK_DIM,
    TRUNK_LAYERS,
    USE_BF16,
    WARMUP_EPOCHS,
    WEIGHT_DECAY,
    X_DIR,
)

V11_DIR: Path = X_DIR / "v11"
V11_RESULTS_DIR: Path = V11_DIR / "results"
V11_CKPT_DIR: Path = V11_RESULTS_DIR / "checkpoints"
V11_REPORT_PATH: Path = V11_DIR / "GATE_REPORT.md"

TRIAL_FAMILY: str = "l7_x_v11_gates"

# Hard training-period-only boundary for Gates 2 and 3 (strictly pre-2022: zero 2022-2024 validation labels!)
TRAIN_ONLY_MAX_DATE: dt.date = dt.date(2021, 12, 31)

# Models evaluated across Gates 1-3
V11_MODELS: tuple[str, ...] = ("G0", "G1", "G2-full", "G2-graph")
V11_CANDIDATES: tuple[str, ...] = ("G2-full", "G2-graph")

# Causal co-movement graph parameters (Amendment v1.1)
GRAPH_WINDOW_DAYS: int = 60
GRAPH_MIN_PERIODS: int = 20
GRAPH_TOP_K: int = 20

# Architecture constants for G2-full and G2-graph (matched to ~291k params within +-10%)
ATTN_DIM: int = 64
ATTN_HEADS: int = 4
ATTN_LAYERS: int = 2

# Batching: 1 day per batch for full attention (per amendment spec), grad_accum=8 -> effective batch 8 days
DAYS_PER_BATCH_FULL: int = 1
GRAD_ACCUM_FULL: int = 8
DAYS_PER_BATCH_GRAPH: int = 2
GRAD_ACCUM_GRAPH: int = 4

# Gate 1 (synthetic noiseless cross-section) parameters
GATE1_N_STOCKS: int = 4500
GATE1_BURN_IN_DAYS: int = 60
GATE1_FIT_DAYS: int = 400
GATE1_ES_DAYS: int = 40
GATE1_VAL_DAYS: int = 60
GATE1_PASS_VAL_CORR: float = 0.50
GATE1_MAX_EPOCHS: int = 30
GATE1_PATIENCE: int = 8
GATE1_SEEDS: tuple[int, ...] = SEEDS[:2]  # 2 seeds for noiseless Gate 1 (deterministic verification)

# Gate 2 (redesigned PC-(b) on real 2020-2021 features, synthetic labels)
GATE2_MAX_EPOCHS: int = 30
GATE2_PATIENCE: int = 7
GATE2_SEEDS: tuple[int, ...] = SEEDS[:3]  # 3 seeds for low-variance ensemble

# Gate 3 (NegCtrl: 5 independent within-day shuffles of real training labels)
GATE3_N_SHUFFLES: int = 5
GATE3_MAX_EPOCHS: int = 20
GATE3_PATIENCE: int = 5
