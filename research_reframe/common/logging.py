"""Structured logging to `attempts.jsonl` and `ideas.csv` / `experiments.csv` (UTF-8-SIG).

Extracted from `l7/diag/config.py`, `l7/diag/run_diag.py`, and `l7/e/run_e.py`.
"""
from __future__ import annotations

import csv
import datetime as dt
import json
from pathlib import Path
from typing import Any

from .config import (
    ATTEMPTS_LOG_PATH,
    EXPERIMENTS_CSV_PATH,
    IDEAS_CSV_PATH,
    MAX_ALLOWED_DATE,
)
from .resources import tree_rss_gib


def log_attempt(
    trial_family: str,
    row: dict[str, Any],
    *,
    experiment: str | None = None,
    idea_id: str | None = None,
    fits: int = 0,
    test_access: bool = False,
    holdout_access: bool = False,
    max_date_read: dt.date | str = MAX_ALLOWED_DATE,
    path: Path = ATTEMPTS_LOG_PATH,
) -> dict[str, Any]:
    """Append a structured audit record to `research_log/attempts.jsonl`."""
    max_d_str = max_date_read.isoformat() if isinstance(max_date_read, dt.date) else str(max_date_read)
    record: dict[str, Any] = {
        "trial_family": trial_family,
        "scope": trial_family,
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        "test_access": bool(test_access),
        "holdout_access": bool(holdout_access),
        "max_date_read": max_d_str,
        "fits": int(fits),
        "rss_gib": round(tree_rss_gib(), 3),
    }
    if experiment is not None:
        record["experiment"] = experiment
    if idea_id is not None:
        record["idea_id"] = idea_id
    record.update(row)

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=str, allow_nan=True, ensure_ascii=False) + "\n")
    return record


def _csv_has_id(path: Path, row_id: str) -> bool:
    if not path.exists():
        return False
    # Read with utf-8-sig so leading BOM (if present) is stripped cleanly
    text = path.read_text(encoding="utf-8-sig")
    for line in text.splitlines():
        if line.startswith(f"{row_id},"):
            return True
    return False


def _append_csv_utf8_sig(
    path: Path,
    header: list[str],
    row_values: list[str],
    row_id: str,
) -> bool:
    """Idempotently append one row to a UTF-8-SIG CSV. Returns True if appended, False if ID already exists."""
    if _csv_has_id(path, row_id):
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    exists_nonempty = path.exists() and path.stat().st_size > 0
    if not exists_nonempty:
        # New file gets UTF-8 BOM (`utf-8-sig`) so Windows Excel opens Chinese text cleanly
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerow(row_values)
    else:
        # Ensure existing file ends with newline before appending
        raw = path.read_bytes()
        needs_nl = len(raw) > 0 and not raw.endswith((b"\n", b"\r"))
        with path.open("a", encoding="utf-8", newline="") as f:
            if needs_nl:
                f.write("\r\n")
            w = csv.writer(f)
            w.writerow(row_values)
    return True


def append_idea_csv(
    idea_id: str,
    *,
    date_str: str,
    source: str,
    category: str,
    content: str,
    status: str,
    related_exps: str = "",
    summary: str = "",
    next_step: str = "",
    path: Path = IDEAS_CSV_PATH,
) -> bool:
    """Idempotently append a row to `D:\\quant\\ideas\\ideas.csv` (UTF-8-SIG safe)."""
    header = ["idea_id", "日期", "来源", "类别", "灵感内容", "状态", "相关实验", "结论摘要", "下一步"]
    vals = [idea_id, date_str, source, category, content, status, related_exps, summary, next_step]
    return _append_csv_utf8_sig(path, header, vals, idea_id)


def append_experiment_csv(
    exp_id: str,
    *,
    date_str: str,
    name: str,
    ideas: str,
    metric: str,
    result: str,
    conclusion: str,
    report_path: str | Path,
    path: Path = EXPERIMENTS_CSV_PATH,
) -> bool:
    """Idempotently append a row to `D:\\quant\\ideas\\experiments.csv` (UTF-8-SIG safe)."""
    header = ["exp_id", "日期", "实验名称", "使用灵感", "指标", "结果", "结论", "报告路径"]
    vals = [exp_id, date_str, name, ideas, metric, result, conclusion, str(report_path)]
    return _append_csv_utf8_sig(path, header, vals, exp_id)
