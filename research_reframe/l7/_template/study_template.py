"""Minimal research-study template (L8, 2026-12-11). Copy to `l7/<study>/study_<name>.py` and fill in TODOs.

Pre-wired conventions (see `research_reframe/SCAFFOLD_README.md`):
- thread caps set BEFORE importing polars/numpy; single process; RSS guard;
- guarded loaders only (`max_date=MAX_ALLOWED_DATE`, `window_policy=RESEARCH_POLICY`), hard assert on every frame;
- `--out-dir` (default `<study dir>/results/`) so replays never overwrite committed results;
- refuses heavy runs on trading days 15:00-16:30 Beijing (QMT capture window) unless `--allow-qmt-window`;
- honest ledger append via `common.logging.log_attempt(kind=...)`: `--kind replay` only for identical code+data re-runs.
"""
from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "12")
os.environ.setdefault("OMP_NUM_THREADS", "12")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import datetime as dt
import json
import time
from pathlib import Path
from typing import Any

import polars as pl

from research_reframe.common.config import MAX_ALLOWED_DATE, RESEARCH_POLICY, assert_max_date_le_2024
from research_reframe.common.logging import log_attempt
from research_reframe.common.resources import check_memory_headroom

STUDY_DIR = Path(__file__).resolve().parent
EXPERIMENT_ID = "E000_TEMPLATE"  # TODO
TRIAL_FAMILY = "TEMPLATE"  # TODO


def in_qmt_window(now: dt.datetime | None = None) -> bool:
    """True on a trading day between 15:00 and 16:30 Beijing time (local clock is Beijing)."""
    now = now or dt.datetime.now()
    if not (dt.time(15, 0) <= now.time() <= dt.time(16, 30)):
        return False
    try:
        from research_reframe.common.reference import load_trade_calendar

        cal = load_trade_calendar()  # calendar file only; no market data is read
        day = cal.filter(pl.col("date") == now.date())
        if "is_open" in cal.columns:
            day = day.filter(pl.col("is_open").cast(pl.Boolean))
        return bool(day.height > 0)
    except Exception:
        return now.weekday() < 5  # conservative fallback


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", type=Path, default=STUDY_DIR / "results")
    ap.add_argument("--kind", choices=("look", "replay"), default=None, help="ledger kind; default env QUANT_ATTEMPT_KIND or 'look'")
    ap.add_argument("--allow-qmt-window", action="store_true")
    ap.add_argument("--no-log", action="store_true", help="skip ledger (unit/smoke runs only; never for results you read)")
    return ap.parse_args(argv)


def run(out_dir: Path) -> dict[str, Any]:
    """TODO: study body. Load only through guarded loaders, e.g.
    `common.data.load_truncated_panel(max_date=MAX_ALLOWED_DATE, columns=[...])` or
    `common.load_1m.iter_1m_months(start, end, window_policy=RESEARCH_POLICY)`, and assert every frame."""
    df = pl.DataFrame({"date": [dt.date(2024, 12, 31)], "x": [0.0]})
    assert_max_date_le_2024(df, "template_frame")
    check_memory_headroom("after_load")
    return {"n_rows": df.height, "window_policy": RESEARCH_POLICY.mode, "max_date": str(MAX_ALLOWED_DATE)}


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    if in_qmt_window() and not args.allow_qmt_window:
        raise SystemExit("Trading day 15:00-16:30: heavy jobs not allowed (QMT capture window). Use --allow-qmt-window for tiny runs.")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res = run(args.out_dir)
    res["elapsed_s"] = round(time.time() - t0, 1)
    (args.out_dir / f"{EXPERIMENT_ID.lower()}_summary.json").write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    if not args.no_log:
        log_attempt(TRIAL_FAMILY, {"experiment_id": EXPERIMENT_ID, "out_dir": str(args.out_dir), **res}, experiment=EXPERIMENT_ID, kind=args.kind)
    return res


if __name__ == "__main__":
    main()
