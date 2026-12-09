"""Guarded mirror tree loader enforcing default <=2024 cap and opt-in flags + gatekeeper for recent/sealed trees.

Rules:
- `tier="default"` (`_mirror`): strictly `< 2025-01-01` (always allowed).
- `tier="recent"` (`_mirror_recent`): `2025-01-01..2026-09-30`; requires `allow_recent=True` and passes
  every loaded date through `research_reframe.holdout.gatekeeper.forbid_holdout`.
- `tier="sealed"` (`_mirror_sealed`): `>= 2026-10-01`; requires BOTH `allow_sealed=True` AND a frozen
  `protocol_file`, and delegates strictly to `research_reframe.holdout.gatekeeper.run` (never returns
  unguarded raw sealed rows).
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

import polars as pl

from research_reframe.holdout import gatekeeper

CUTOFF_DEFAULT = dt.date(2025, 1, 1)
SEALED_START = dt.date(2026, 10, 1)

ROOT = Path(r"D:\quant")
TIER_DIRS = {
    "default": ROOT / "tools" / "mirror" / "stage" / "tree",
    "recent": ROOT / "tools" / "mirror" / "stage_recent" / "tree",
    "sealed": ROOT / "tools" / "mirror" / "stage_sealed" / "tree",
}


class MirrorAccessError(PermissionError):
    """Raised when accessing recent or sealed mirror tiers without explicit authorization."""


def resolve_mirror_path(
    rel_path: str,
    *,
    tier: str = "default",
    allow_recent: bool = False,
    allow_sealed: bool = False,
    stage_root: Path | None = None,
) -> Path:
    if tier not in TIER_DIRS:
        raise ValueError(f"Unknown mirror tier: {tier!r}")
    if tier == "recent" and not allow_recent:
        raise MirrorAccessError("Reading `_mirror_recent` (2025-01..2026-09) requires allow_recent=True")
    if tier == "sealed":
        if not (allow_recent and allow_sealed):
            raise MirrorAccessError("Reading `_mirror_sealed` (>=2026-10) requires allow_recent=True, allow_sealed=True, and gatekeeper.run()")
    base = Path(stage_root) if stage_root is not None else TIER_DIRS[tier]
    p = (base / rel_path).resolve()
    if not p.is_relative_to(base.resolve()):
        raise ValueError(f"Path escapes mirror root: {rel_path}")
    return p


def load_mirror_table(
    rel_path: str,
    *,
    tier: str = "default",
    allow_recent: bool = False,
    allow_sealed: bool = False,
    protocol_file: Path | None = None,
    stage_root: Path | None = None,
    date_col: str = "date",
) -> pl.DataFrame | dict[str, Any]:
    """Load a staged mirror parquet/csv with strict tier & gatekeeper enforcement."""
    if tier == "sealed":
        if not (allow_recent and allow_sealed) or protocol_file is None:
            raise MirrorAccessError(
                "`_mirror_sealed` requires allow_recent=True, allow_sealed=True, and a frozen gatekeeper protocol_file"
            )
        base = Path(stage_root) if stage_root is not None else TIER_DIRS["sealed"]
        return gatekeeper.run(protocol_file, root=base)

    p = resolve_mirror_path(rel_path, tier=tier, allow_recent=allow_recent, allow_sealed=allow_sealed, stage_root=stage_root)
    df = pl.read_parquet(p) if p.suffix.lower() == ".parquet" else pl.read_csv(p, try_parse_dates=True)
    if date_col in df.columns and df.height > 0:
        dvals = df[date_col].cast(pl.Date)
        mx = dvals.max()
        mn = dvals.min()
        if tier == "default" and mx is not None and mx >= CUTOFF_DEFAULT:
            raise MirrorAccessError(f"Default mirror violation in {rel_path}: max date {mx} >= {CUTOFF_DEFAULT}")
        if tier == "recent":
            if mn is not None and mn < CUTOFF_DEFAULT:
                raise MirrorAccessError(f"Recent mirror violation in {rel_path}: min date {mn} < {CUTOFF_DEFAULT}")
            gatekeeper.forbid_holdout([str(mx)] if mx is not None else [])
    return df
