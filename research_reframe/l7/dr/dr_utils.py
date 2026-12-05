"""Shared helpers for Batch DR experiments (l7/dr)."""
from __future__ import annotations

import csv
import datetime as dt
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from research_reframe.common.config import MAX_ALLOWED_DATE, assert_max_date_le_2024
from research_reframe.common.data import (
    is_bse_expr,
    load_explicit_predictions,
    load_truncated_panel,
    trim_panel_to_work_window,
)
from research_reframe.common.ledger import prepare_market
from research_reframe.common.report import summarize_three_lens_returns


def next_free_csv_id(path: Path, prefix: str) -> str:
    """Inspect existing CSV rows right before appending and return next free ID."""
    max_num = 0
    if path.exists():
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.reader(f)
            next(reader, None)
            for row in reader:
                if row and row[0].startswith(prefix):
                    tail = row[0][len(prefix) :]
                    if tail.isdigit():
                        max_num = max(max_num, int(tail))
    return f"{prefix}{max_num + 1:03d}"


def precompute_signals_map(
    pred: pl.DataFrame,
    sid: dict[str, int],
) -> dict[pd.Timestamp, list[int]]:
    """Build `{pd.Timestamp: [sym_id descending by prediction]}` once for reuse."""
    out: dict[pd.Timestamp, list[int]] = {}
    for z in pred.filter(pl.col("prediction").is_finite()).partition_by("date"):
        z_sorted = z.sort(["prediction", "symbol"], descending=[True, False])
        ts = pd.Timestamp(z_sorted["date"][0])
        out[ts] = [sid[s] for s in z_sorted["symbol"].to_list() if s in sid]
    return out


def load_b_market_bundle(
    work_start: dt.date = dt.date(2021, 11, 1),
) -> dict[str, Any]:
    """Load strictly <= 2024-12-31 panel, frozen C1_POS predictions, prepared market arrays,
    and Full / ex-BSE signal maps for B-ledger experiments."""
    panel = load_truncated_panel(use_cache=True)
    assert_max_date_le_2024(panel, "dr_bundle_panel")
    pred = load_explicit_predictions()
    assert_max_date_le_2024(pred, "dr_bundle_pred")
    pred_exbse = pred.filter(~is_bse_expr("symbol"))

    work = trim_panel_to_work_window(panel, work_start)
    prepared = prepare_market(
        work.select(
            "date",
            "symbol",
            "day_id",
            "open",
            "high",
            "low",
            "close",
            "factor",
            "vol20",
            "size_proxy",
            "amount",
            "prev_close",
            "suspect_action",
        )
    )
    dates, sid, arrays = prepared
    signals_full = precompute_signals_map(pred, sid)
    signals_exbse = precompute_signals_map(pred_exbse, sid)
    return {
        "panel": panel,
        "work": work,
        "pred": pred,
        "pred_exbse": pred_exbse,
        "prepared": prepared,
        "dates": dates,
        "sid": sid,
        "arrays": arrays,
        "signals_full": signals_full,
        "signals_exbse": signals_exbse,
    }


def make_returns_rows(
    daily_full: pd.DataFrame,
    daily_exbse: pd.DataFrame | None,
    *,
    variant: str,
    capital: float = 1e6,
) -> list[dict[str, Any]]:
    """Return standard 3-lens + per-year rows with CAGR, Log-Growth (x242), MDD, Calmar, Sharpe, Turnover."""
    return summarize_three_lens_returns(daily_full, daily_exbse, variant=variant, capital=capital)
