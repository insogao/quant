"""Thin compatibility shim re-exporting canonical EXEC_v2 logic from `research_reframe.common.exec_v2`.

All studies import directly from `research_reframe.common.exec_v2` (single shared implementation).
"""
from __future__ import annotations

from dataclasses import dataclass

from research_reframe.common.exec_v2 import (
    BSE_LAUNCH_TS,
    CHINEXT_20PCT_TS,
    EXEC_V1_LEGACY,
    EXEC_V2_DEFAULT,
    EXEC_V2_NEARLIMIT50,
    EXEC_V2_VWAP5,
    MAIN_REG_IPO_TS,
    ExecV2Config,
    at_limit_exec_v2 as at_limit_fixed,
    classify_board_sym,
    is_bse_sym,
    is_near_limit_exec_v2 as is_near_limit,
    is_uncapped_ipo_day,
    run_exec_v2_ledger as run_audit_ledger,
)


@dataclass(frozen=True)
class AuditLedgerConfig(ExecV2Config):
    """Legacy Part A audit defaults (reproduces E045/E046 baseline when instantiated with no args)."""

    stale_days: int | None = None
    stale_haircut: float = 1.0
    at_limit_mode: str = "legacy_v2"
    block_opening_limit_sell: bool = False


__all__ = [
    "CHINEXT_20PCT_TS",
    "BSE_LAUNCH_TS",
    "MAIN_REG_IPO_TS",
    "is_bse_sym",
    "classify_board_sym",
    "is_uncapped_ipo_day",
    "at_limit_fixed",
    "is_near_limit",
    "AuditLedgerConfig",
    "ExecV2Config",
    "EXEC_V2_DEFAULT",
    "EXEC_V2_VWAP5",
    "EXEC_V2_NEARLIMIT50",
    "EXEC_V1_LEGACY",
    "run_audit_ledger",
]
