"""Targets-only daily shadow job skeleton (L7 V1-CONVERGE v0.2 §6).

STRICT RULES:
- Pre-exam shadow writes TARGETS ONLY (`targets_YYYYMMDD.parquet`):
  `symbol, target_shares, score, rank, git_sha, data_hash, pit_check, model_tag, signal_date`.
- NO fills and NO P&L are computed before the V1 exam completes. Only structural integrity
  counts (`ran_ok`, `n_universe`, `n_targets`, `pit_check_passed`, `nan_rate`, `max_single_weight`)
  are logged.
- Store: `D:\\quant\\research_reframe\\holdout\\data\\shadow\\` (gitignored, hash-chained via
  `ledger.core.Chain`, refused by all research loaders via `forbid_shadow_path`).
- Models: archived `label_end < 2025-01-01 - purge`, tagged `stale_pre_exam`. No refit before exam.
- HARD GUARD: Refuses any date >= 2025-01-01 unless `--live-signed-off` is passed AND
  `HOLDOUT_POLICY.md` contains the signed mechanical-read amendment.
- Replay-tested ONLY on 2024 dates in Step 1. NOT scheduled and NOT run on >= 2025-01-01.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import polars as pl

from research_reframe.common.config import SHADOW_DATA_DIR
from research_reframe.common.exec_v2 import (
    compute_user_buy_value,
    compute_user_fees,
    lot_round_buy_exec_v2,
)
from research_reframe.common.paths import quant_root
from research_reframe.ledger.core import Chain, canonical, file_sha256

REPLAY_MAX_DATE: dt.date = dt.date(2024, 12, 31)
AMENDMENT_SENTINEL: str = "Mechanical read exception. The shadow job may read >= 2026-10 data"
REQUIRED_TARGET_COLS: tuple[str, ...] = (
    "signal_date",
    "symbol",
    "target_shares",
    "score",
    "rank",
    "git_sha",
    "data_hash",
    "pit_check",
    "model_tag",
)


def _current_git_sha(root: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(root),
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        return out.decode("utf-8").strip()
    except Exception:
        return "unknown"


def verify_shadow_date_allowed(
    signal_date: dt.date,
    *,
    live_signed_off: bool = False,
    policy_path: Path | None = None,
) -> None:
    """Refuse 2025-01-01..2026-09-30 ALWAYS (exam window, F13); allow >= 2026-10-01 ONLY with sign-off."""
    if signal_date <= REPLAY_MAX_DATE:
        return
    if signal_date < dt.date(2026, 10, 1):
        raise PermissionError(
            f"Shadow job strictly refuses exam-window date {signal_date} in [2025-01-01, 2026-09-30] "
            "(F13: V1-CONVERGE §6 amendment permits only >= 2026-10-01)."
        )
    if not live_signed_off:
        raise PermissionError(
            f"Shadow job refused signal_date={signal_date} >= 2026-10-01: "
            "go-live requires user sign-off (--live-signed-off) and HOLDOUT_POLICY.md amendment."
        )
    pol_p = policy_path or (quant_root() / "research_reframe/holdout/HOLDOUT_POLICY.md")
    if not pol_p.exists():
        raise PermissionError(f"Missing HOLDOUT_POLICY.md at {pol_p}")
    txt = pol_p.read_text(encoding="utf-8")
    if AMENDMENT_SENTINEL not in txt:
        raise PermissionError(
            "Shadow job refused live run: HOLDOUT_POLICY.md does not yet contain the signed "
            "mechanical-read amendment (V1-CONVERGE v0.2 §6)."
        )


def build_daily_targets(
    day_scores: pl.DataFrame,
    *,
    signal_date: dt.date,
    capital_cny: float = 300_000.0,
    m_names: int = 30,
    max_one_lot_target_mult: float = 1.5,
    max_single_weight_cap: float = 0.08,
    model_tag: str = "stale_pre_exam",
    git_sha: str = "unknown",
    data_hash: str = "",
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Build targets-only dataframe for one trading date (ZERO fills, ZERO P&L).

    Required columns in `day_scores`: `symbol`, `prediction`, `close`, `vol20`, `amount`.
    Optional: `eligible` (bool), `date` (for PIT check).
    """
    if "date" in day_scores.columns and len(day_scores) > 0:
        max_d = day_scores["date"].max()
        if isinstance(max_d, dt.datetime):
            max_d = max_d.date()
        pit_ok = bool(max_d <= signal_date)
    else:
        pit_ok = True
    if not pit_ok:
        raise ValueError(f"PIT violation on {signal_date}: input contains future date {max_d}")

    n_universe = int(day_scores.height)
    nan_rate = float(day_scores["prediction"].null_count() + day_scores["prediction"].is_nan().sum()) / max(n_universe, 1)

    elig_df = day_scores.filter(
        pl.col("prediction").is_finite()
        & pl.col("close").is_finite()
        & (pl.col("close") > 0.0)
    )
    if "eligible" in elig_df.columns:
        elig_df = elig_df.filter(pl.col("eligible").fill_null(False))
    elig_df = elig_df.sort(["prediction", "symbol"], descending=[True, False])

    target_budget = float(capital_cny) / float(m_names)
    rows: list[dict[str, Any]] = []
    skipped_oversize = 0
    for rank_idx, rec in enumerate(elig_df.iter_rows(named=True), start=1):
        if len(rows) >= m_names:
            break
        sym = str(rec["symbol"])
        px = float(rec["close"])
        sigma = float(rec["vol20"]) if rec.get("vol20") is not None and np.isfinite(rec["vol20"]) else 0.02
        amt = float(rec["amount"]) if rec.get("amount") is not None and np.isfinite(rec["amount"]) else 1e7
        qty, notional, reason = lot_round_buy_exec_v2(
            symbol_str=sym,
            fill_px=px,
            avail_budget=target_budget,
            target_budget=target_budget,
            cash=float(capital_cny),
            sigma=sigma,
            amount=amt,
            date=signal_date,
            costfree=False,
            spread_mode="tick",
            buy_val_fn=compute_user_buy_value,
            fee_fn=compute_user_fees,
            star_one_share_increment=True,
            max_one_lot_target_mult=max_one_lot_target_mult,
        )
        if qty <= 0:
            if reason == "lot_oversize":
                skipped_oversize += 1
            continue
        w = notional / float(capital_cny)
        if w > max_single_weight_cap + 1e-9:
            skipped_oversize += 1
            continue
        rows.append(
            {
                "signal_date": signal_date,
                "symbol": sym,
                "target_shares": int(qty),
                "score": float(rec["prediction"]),
                "rank": int(rank_idx),
                "git_sha": str(git_sha),
                "data_hash": str(data_hash),
                "pit_check": bool(pit_ok),
                "model_tag": str(model_tag),
            }
        )

    out_df = pl.DataFrame(rows) if rows else pl.DataFrame(schema={
        "signal_date": pl.Date,
        "symbol": pl.Utf8,
        "target_shares": pl.Int64,
        "score": pl.Float64,
        "rank": pl.Int64,
        "git_sha": pl.Utf8,
        "data_hash": pl.Utf8,
        "pit_check": pl.Boolean,
        "model_tag": pl.Utf8,
    })
    assert tuple(out_df.columns) == REQUIRED_TARGET_COLS

    # Structural integrity counts ONLY (zero fill/P&L outcomes)
    integrity = {
        "signal_date": str(signal_date),
        "ran_ok": True,
        "pit_check_passed": bool(pit_ok),
        "n_universe": n_universe,
        "n_targets": int(out_df.height),
        "skipped_oversize": int(skipped_oversize),
        "nan_rate": round(nan_rate, 6),
        "model_tag": str(model_tag),
        "git_sha": str(git_sha),
        "data_hash": str(data_hash),
    }
    return out_df, integrity


def write_shadow_targets(
    targets_df: pl.DataFrame,
    integrity: dict[str, Any],
    *,
    signal_date: dt.date,
    shadow_dir: Path = SHADOW_DATA_DIR,
    live_signed_off: bool = False,
) -> dict[str, Any]:
    """Write `targets_YYYYMMDD.parquet` atomically ONLY after verifying chain uniqueness (F13).

    Semantics (F13): `targets_YYYYMMDD.parquet` records daily top-30 signal targets (scores, ranks,
    and reference lot sizes) for post-exam deterministic `exec_v2` replay (H=5, q=30% LOT); it is
    NOT a stateful live position book with q=30% holdover buffering.
    """
    verify_shadow_date_allowed(signal_date, live_signed_off=live_signed_off)
    sdir = Path(shadow_dir)
    sdir.mkdir(parents=True, exist_ok=True)
    out_file = sdir / f"targets_{signal_date.strftime('%Y%m%d')}.parquet"
    chain = Chain(sdir / "shadow_chain.jsonl")

    # F13: Check chain uniqueness BEFORE writing/overwriting the target parquet
    key_date = str(integrity.get("signal_date", str(signal_date)))
    key_tag = str(integrity.get("model_tag", ""))
    for prev in chain.read():
        if str(prev.get("signal_date", "")) == key_date and str(prev.get("model_tag", "")) == key_tag:
            raise ValueError(
                f"Duplicate ledger entry for (signal_date={key_date!r}, model_tag={key_tag!r}); "
                "refusing to overwrite existing target file."
            )

    tmp_file = sdir / f".tmp_targets_{signal_date.strftime('%Y%m%d')}.parquet"
    targets_df.write_parquet(tmp_file)
    f_sha = file_sha256(tmp_file)
    tmp_file.replace(out_file)

    entry = chain.append(
        {
            **integrity,
            "target_file": out_file.name,
            "target_sha256": f_sha,
            "written_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        },
        unique=("signal_date", "model_tag"),
    )
    return {
        "target_file": str(out_file),
        "target_sha256": f_sha,
        "chain_seq": entry["seq"],
        "chain_hash": entry["hash"],
        "integrity": integrity,
    }


def replay_shadow_on_2024_dates(
    dates_2024: Sequence[dt.date],
    *,
    shadow_dir: Path,
    root: Path | None = None,
) -> list[dict[str, Any]]:
    """Replay the targets-only shadow job on pre-2025 (2024) dates using archived <=2024 preds."""
    r = Path(root) if root is not None else quant_root()
    for d in dates_2024:
        if d > REPLAY_MAX_DATE or d < dt.date(2024, 1, 1):
            raise ValueError(f"Replay date must be in 2024 (<= 2024-12-31), got {d}")

    from research_reframe.common.data import load_truncated_panel
    from research_reframe.l7.histx.data_histx import resolve_histx_paths

    pred_path = resolve_histx_paths(r)["preds_22_24"]
    preds = pl.read_parquet(pred_path).filter(
        pl.col("date").cast(pl.Date).is_in(list(dates_2024))
    )
    panel = load_truncated_panel(
        use_cache=True,
        columns=["symbol", "date", "close", "vol20", "amount"],
    ).filter(pl.col("date").is_in(list(dates_2024)))
    data_hash = hashlib.sha256(
        canonical({"pred_sha": file_sha256(pred_path), "dates": [str(d) for d in dates_2024]})
    ).hexdigest()[:16]
    git_sha = _current_git_sha(r)

    joined = preds.with_columns(pl.col("date").cast(pl.Date)).join(
        panel, on=["symbol", "date"], how="inner"
    )
    results: list[dict[str, Any]] = []
    for d in sorted(dates_2024):
        day_df = joined.filter(pl.col("date") == pl.lit(d))
        tdf, integ = build_daily_targets(
            day_df,
            signal_date=d,
            capital_cny=300_000.0,
            m_names=30,
            model_tag="stale_pre_exam",
            git_sha=git_sha,
            data_hash=data_hash,
        )
        res = write_shadow_targets(tdf, integ, signal_date=d, shadow_dir=shadow_dir, live_signed_off=False)
        results.append(res)
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="V1-CONVERGE §6 Targets-Only Shadow Job (replay-only until sign-off).")
    ap.add_argument("--replay-dates", nargs="+", required=True, help="ISO dates in 2024 (e.g. 2024-12-26 2024-12-27)")
    ap.add_argument("--shadow-dir", type=str, default=str(SHADOW_DATA_DIR / "replay_2024_smoke"))
    args = ap.parse_args()
    ds = [dt.date.fromisoformat(s) for s in args.replay_dates]
    out = replay_shadow_on_2024_dates(ds, shadow_dir=Path(args.shadow_dir))
    print(json.dumps(out, indent=2, default=str))
