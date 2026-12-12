"""Portable research mirror: stage allowlisted subsets of D:\\quant (same layout) and sync to
Google Drive with rclone (checksummed, incremental).

Tree tiers (architect 2026-12-07; user decision 2026-12-08 all data may go on Drive):
- default (`_mirror`, `tools/mirror/stage/tree`): strictly `< 2025-01-01` (<= 2024-12-31).
- opt-in recent (`_mirror_recent`, `tools/mirror/stage_recent/tree`): `2025-01-01 <= date < 2026-10-01`.
- opt-in sealed (`_mirror_sealed`, `tools/mirror/stage_sealed/tree`): `date >= 2026-10-01` (holdout exam only;
  reading requires explicit loader flag + `research_reframe/holdout/gatekeeper.py`).
- opt-in minute (`_mirror_minute`, no stage; `tools/mirror/minute_tier.py`): raw 1m bars with year-month <= 2024-12 +
  `research_reframe/l7/daytoken/cache/blocks_v1/` (architect 2026-12-12; for heavy CPU jobs on Colab VMs).

Exclusions (ALWAYS enforced on every tier):
- `D:\\quant\\qmt*`, credentials/keys/.env/colab-accounts/rclone.conf/kaggle.json, raw minute/tick stores.

Usage:
    python tools/mirror/build_mirror.py --no-sync
    python tools/mirror/build_mirror.py --tree recent --no-sync
    python tools/mirror/build_mirror.py --tree sealed --no-sync
    python tools/mirror/build_mirror.py --tree all --no-sync
"""
from __future__ import annotations

import argparse
import datetime as dt
import fnmatch
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import polars as pl

ROOT = Path(r"D:\quant")
STAGE = ROOT / "tools" / "mirror" / "stage" / "tree"
MANIFEST = ROOT / "tools" / "mirror" / "stage" / "MIRROR_MANIFEST.json"
REMOTE = "gdA:quant_colab/_mirror"

STAGE_RECENT = ROOT / "tools" / "mirror" / "stage_recent" / "tree"
MANIFEST_RECENT = ROOT / "tools" / "mirror" / "stage_recent" / "MIRROR_MANIFEST.json"
REMOTE_RECENT = "gdA:quant_colab/_mirror_recent"

STAGE_SEALED = ROOT / "tools" / "mirror" / "stage_sealed" / "tree"
MANIFEST_SEALED = ROOT / "tools" / "mirror" / "stage_sealed" / "MIRROR_MANIFEST.json"
REMOTE_SEALED = "gdA:quant_colab/_mirror_sealed"

RCLONE = os.environ.get("RCLONE", r"D:\download\rclone-v1.76.0-windows-amd64\rclone-v1.76.0-windows-amd64\rclone.exe")
CUTOFF = dt.date(2025, 1, 1)         # default tree keeps rows strictly before 2025-01-01
SEALED_START = dt.date(2026, 10, 1)  # recent: [2025-01-01, 2026-10-01); sealed: >= 2026-10-01
DATE_COLS = ("date", "trading_date", "trade_date", "d", "datetime", "start_date", "ann_date", "announcement_date", "publish_date", "ts")

CODE_GLOBS = {
    "research_reframe": ["*.py", "*.md", "*.toml", "*.ini", "*.cfg", "requirements*.txt"],
    "cb_research": ["*.py", "*.md", "*.toml", "*.ini", "requirements*.txt"],
    "tools/colab": ["*.py", "*.sh"],
    "tools/mirror": ["*.py", "*.sh"],
    "tools/kaggle": ["*.py"],
    "tools/ops": ["*.py", "*.json"],
}
CODE_EXCLUDE_DIRS = {"__pycache__", "third_party", "results", "cache", "stage", "stage_recent", "stage_sealed", "out", "tmp", "output", "reports", "daily"}
CODE_FILES = ["ideas/ideas.csv", "ideas/experiments.csv", "research_reframe/research_log/attempts.jsonl",
              "research_reframe/l7/pulse/grid.json"]  # E073 frozen grid (sha256-checked by the runners)

# Data the current queue reads (paths relative to ROOT). Directories are taken recursively.
DATA = [
    "research_reframe/data/panel.parquet",
    "research_reframe/data/daily_ext_2011_2019.parquet",
    "research_reframe/data/market_daily_2011_2024.parquet",
    "research_reframe/data/sw_industry_pit.parquet",
    "research_reframe/data/cache/panel_trunc_2024-12-31_2f47f427f8ef.parquet",
    "research_reframe/data/cache/panel_trunc_2024-12-31_2f47f427f8ef.meta.json",
    "research_reframe/data/hist_oos/panel_2011_2021.parquet",
    "research_reframe/data/hist_oos/cache",
    "research_reframe/data/hist_oos/preds",
    "research_reframe/data/hist_oos/README.md",
    "research_reframe/data/hist_oos/CHECKS.json",
    "research_reframe/data/hist_oos/panel_clean_counts.json",
    "research_reframe/data/etf/research",
    "research_reframe/data/etf/instruments.parquet",
    "research_reframe/l7/nnopt/cache",
    "research_reframe/l7/nnopt/results/preds",
    "research_reframe/l7/nnopt/results/*.json",
    "research_reframe/l7/ind1/results",
    "research_reframe/l7/rearview/results",
    "research_reframe/l7/t/results/sg0_daily_2011_2024.parquet",
    "research_reframe/l7/exitlabel/cache",
    "research_reframe/l7/histx/cache",
    "research_reframe/l7/intrat/cache",
    "research_reframe/l7/adapt/cache",
    "research_reframe/l7/adapt/FROZEN_GENERATOR_SHA256.json",
    # J003: N_V1 (V1-CONVERGE) reads Block D from this cache; without it a fresh Colab VM cannot start the leg.
    "research_reframe/l7/noise/cache",
    # J006: T-leg holdings parquet (5 files, 708K) are data, not code -> the code tree skips *.parquet.
    "research_reframe/l7/pulse/out_holdings",
    "cb_quant_db/data/stock_adjustment_factors",
    "cb_quant_db/data/valuation_audit.parquet",
    "cb_quant_db/data/zz_convertible_index_000832.parquet",
    "cb_quant_db/data/underlying_daily_from_1m",
    "cb_quant_db/data/observed_conversion_price_changes.parquet",
    "cb_quant_db/data/conversion_resets_jsl",
    "cb_quant_db/data/cninfo_announcements",
    "cb_quant_db/data/cninfo_announcement_candidates.parquet",
    "cb_quant_db/data/eastmoney_valuation",
    "cb_quant_db/data/parquet/bond_daily",
    "cb_quant_db/data/parquet/bond_terms",
    "cb_quant_db/data/parquet/bond_events",
    "cb_quant_db/data/parquet/bond_balance_history",
    "cb_quant_db/data/parquet/bond_conversion_price_history",
    "cb_quant_db/data/parquet/instrument_master",
    "cb_quant_db/data/parquet/industry_membership",
    "cb_quant_db/data/parquet/stock_corporate_actions",
    "cb_quant_db/data/parquet/index_daily",
    "cb_quant_db/data/parquet/stock_daily",
    "cb_quant_db/data/parquet/bond_minute",
    "cb_quant_db/data/parquet/stock_minute",
    "cb_quant_db/data/parquet/index_minute",
]

# Additional opt-in data items for recent (2025-01..2026-09) and sealed (>=2026-10)
DATA_RECENT_EXTRA = [
    "research_reframe/data/etf/test",
]
DATA_SEALED_EXTRA = [
    "research_reframe/holdout/data/etf/sealed",
    "research_reframe/holdout/*_sha256.txt",
]

HARD_EXCLUDE_COMMON = [
    "qmt*", "*/.config/*", "*colab-accounts*", "*.env", "*.pem", "*.key",
    "*rclone.conf*", "*access_token*", "*kaggle.json*",
    "*/backfill_underlying/*", "*/daily_capture/*", "*/supplement/*", "*/raw/*", "*/staging/*",
]
HARD_EXCLUDE = HARD_EXCLUDE_COMMON + ["*/holdout/*", "*year=2025*", "*year=2026*", "*/sealed*"]
HARD_EXCLUDE_RECENT = HARD_EXCLUDE_COMMON + ["*/holdout/*", "*/sealed*"]
HARD_EXCLUDE_SEALED = HARD_EXCLUDE_COMMON + ["*year=2020*", "*year=2021*", "*year=2022*", "*year=2023*", "*year=2024*", "*year=2025*"]

# built by concatenation so this file does not match itself
SECRET_MARKERS = tuple("".join(x) for x in (("refresh", "_token\":"), ("client", "_secret\":"), ("-----BEGIN ", "PRIVATE KEY"), ("\"access", "_token\": \"ya", "29")))


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def excluded(rel: str, tier: str = "default") -> bool:
    r = rel.replace("\\", "/")
    pats = HARD_EXCLUDE if tier == "default" else (HARD_EXCLUDE_RECENT if tier == "recent" else HARD_EXCLUDE_SEALED)
    return any(fnmatch.fnmatch(r, pat) or fnmatch.fnmatch("/" + r, pat) for pat in pats)


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if dst.stat().st_size == src.stat().st_size and os.path.samefile(src, dst):
            return
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _select_date_expr(lf: pl.LazyFrame, schema: pl.Schema) -> tuple[pl.Expr | None, str | None, str | None]:
    names = schema.names()
    lower = {c.lower(): c for c in names}
    OBS = ("date", "trading_date", "trade_date", "datetime", "ts", "d", "ex_date")
    EVENT = ("known_by_date", "announcement_time_ms", "announce_time", "ann_date", "announcement_date", "publish_date", "event_time",
             "effective_date", "effective_time", "meeting_date", "start_date")
    EXIST = ("issue_date", "listing_date", "im_listing_date", "list_date")
    cols = [lower[c] for c in OBS if c in lower] or [lower[c] for c in EVENT if c in lower] or [lower[c] for c in EXIST if c in lower]
    if not cols:
        other = [c for c in names if c.lower().endswith(("date", "_time", "_time_ms"))]
        return None, None, "no observation/event/existence date" + (f" (term dates only: {other})" if other else "")
    exprs = []
    for col in cols:
        dtype = schema[col]
        if (col == "ts" or col.lower().endswith("_ms")) and dtype.is_integer():
            exprs.append(pl.from_epoch(pl.col(col), time_unit="ms").dt.date())
        elif dtype == pl.Date:
            exprs.append(pl.col(col))
        elif dtype.is_temporal():
            exprs.append(pl.col(col).dt.date())
        elif dtype == pl.Utf8 or dtype == pl.String:
            exprs.append(pl.col(col).str.slice(0, 10).str.replace_all("/", "-").str.to_date(strict=False))
        elif dtype.is_integer():
            exprs.append(pl.col(col).cast(pl.Utf8).str.to_date("%Y%m%d", strict=False))
    if not exprs:
        return None, None, f"date-like columns {cols} not parseable"
    return pl.max_horizontal(exprs), ",".join(cols), None


def date_filter(
    src: Path,
    dst: Path,
    *,
    min_date: dt.date | None = None,
    max_date_exclusive: dt.date | None = CUTOFF,
    drop_if_undated: bool = False,
) -> dict | None:
    """Write a date-window-filtered copy if the table extends outside [min_date, max_date_exclusive).
    Returns filter info, or None if unchanged (fits completely within the window)."""
    suf = src.suffix.lower()
    if suf not in (".parquet", ".csv"):
        if drop_if_undated:
            return {"filtered_on": "non_tabular", "dropped_file": True, "note": "skipped non-tabular file in opt-in tier"}
        return None
    try:
        lf = pl.scan_parquet(src) if suf == ".parquet" else pl.scan_csv(src, try_parse_dates=True, infer_schema_length=10000)
        schema = lf.collect_schema()
    except Exception as e:
        if drop_if_undated:
            return {"filtered_on": "unreadable", "dropped_file": True, "note": f"unreadable: {type(e).__name__}"}
        return {"note": f"unreadable for date check: {type(e).__name__}"}

    expr, col, note = _select_date_expr(lf, schema)
    if expr is None:
        if drop_if_undated:
            return {"filtered_on": "none", "dropped_file": True, "note": note}
        return {"note": note}

    stats = lf.select(expr.min().alias("mn"), expr.max().alias("mx"), pl.len().alias("n")).collect().to_dicts()[0]
    mn, mx, n_all = stats["mn"], stats["mx"], int(stats["n"])
    if n_all == 0 or mx is None:
        if drop_if_undated:
            return {"filtered_on": col, "rows_source": n_all, "rows_kept": 0, "dropped_file": True}
        return None

    # Fast-path: completely inside window -> link/copy directly
    lo_ok = (min_date is None) or (mn is not None and mn >= min_date)
    hi_ok = (max_date_exclusive is None) or (mx < max_date_exclusive)
    if lo_ok and hi_ok:
        return None

    # Fast-path: completely outside window -> drop without collecting full frame
    if (max_date_exclusive is not None and mn is not None and mn >= max_date_exclusive) or (min_date is not None and mx < min_date):
        return {
            "filtered_on": col, "rows_source": n_all, "rows_kept": 0,
            "source_min": str(mn), "source_max": str(mx), "dropped_file": True,
        }

    cond = pl.lit(True)
    if min_date is not None:
        cond = cond & expr.is_not_null() & (expr >= pl.lit(min_date))
    if max_date_exclusive is not None:
        cond = cond & (expr < pl.lit(max_date_exclusive))

    df = lf.filter(cond).collect()
    info = {
        "filtered_on": col, "rows_source": n_all, "rows_kept": df.height,
        "source_min": str(mn), "source_max": str(mx), "source_sha256": sha256(src),
    }
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    if df.height == 0:
        info["dropped_file"] = True
        return info
    if suf == ".parquet":
        df.write_parquet(dst, compression="zstd")
    else:
        df.write_csv(dst)
    return info


def git_state() -> dict:
    def run(*a):
        return subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True, encoding="utf-8").stdout.strip()
    return {"head": run("rev-parse", "HEAD"), "dirty": [l[3:] for l in run("status", "--porcelain").splitlines()]}


def iter_code():
    for base, globs in CODE_GLOBS.items():
        for p in (ROOT / base).rglob("*"):
            if not p.is_file():
                continue
            rel = p.relative_to(ROOT)
            if any(part in CODE_EXCLUDE_DIRS for part in rel.parts[1:-1]):
                continue
            if any(fnmatch.fnmatch(p.name, g) for g in globs):
                yield rel
    for f in CODE_FILES:
        if (ROOT / f).exists():
            yield Path(f)


def iter_data(tier: str = "default"):
    items = list(DATA)
    if tier == "recent":
        items.extend(DATA_RECENT_EXTRA)
    elif tier == "sealed":
        items.extend(DATA_SEALED_EXTRA)
    for item in items:
        if "*" in item:
            yield from (p.relative_to(ROOT) for p in ROOT.glob(item) if p.is_file())
            continue
        p = ROOT / item
        if p.is_dir():
            yield from (q.relative_to(ROOT) for q in p.rglob("*") if q.is_file() and "__pycache__" not in q.parts)
        elif p.is_file():
            yield Path(item)
        else:
            print(f"[warn] missing data item {item}", flush=True)


def build_tier(tier: str, *, sync: bool = False) -> dict:
    assert tier in ("default", "recent", "sealed"), f"Unknown tier: {tier}"
    if tier == "default":
        stage_dir, man_path, remote = STAGE, MANIFEST, REMOTE
        min_d, max_d_excl, drop_undated, include_code = None, CUTOFF, False, True
        exclude_list = HARD_EXCLUDE
    elif tier == "recent":
        stage_dir, man_path, remote = STAGE_RECENT, MANIFEST_RECENT, REMOTE_RECENT
        min_d, max_d_excl, drop_undated, include_code = CUTOFF, SEALED_START, True, False
        exclude_list = HARD_EXCLUDE_RECENT
    else:
        stage_dir, man_path, remote = STAGE_SEALED, MANIFEST_SEALED, REMOTE_SEALED
        min_d, max_d_excl, drop_undated, include_code = SEALED_START, None, True, False
        exclude_list = HARD_EXCLUDE_SEALED

    stage_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, dict] = {}
    streams = ([("code", iter_code())] if include_code else []) + [("data", iter_data(tier))]
    for kind, it in streams:
        for rel in it:
            r = str(rel).replace("\\", "/")
            if excluded(r, tier=tier) or r in files:
                continue
            src, dst = ROOT / rel, stage_dir / rel
            # Keep sealed SHA-256 manifest txt files verbatim in sealed tier
            if tier == "sealed" and r.startswith("research_reframe/holdout/") and r.endswith("_sha256.txt"):
                link_or_copy(src, dst)
                files[r] = {"kind": "manifest", "size": dst.stat().st_size, "sha256": sha256(dst)}
                continue
            info = (
                date_filter(src, dst, min_date=min_d, max_date_exclusive=max_d_excl, drop_if_undated=drop_undated)
                if kind == "data"
                else None
            )
            if info and info.get("dropped_file"):
                files[r] = {"kind": kind, "dropped": True, **info}
                continue
            if info is None or "filtered_on" not in info:
                link_or_copy(src, dst)
            files[r] = {"kind": kind, "size": dst.stat().st_size, "sha256": sha256(dst), **({"filter": info} if info else {})}

    # Remove stale staged files no longer in the allowlist
    keep = {stage_dir / k for k, v in files.items() if not v.get("dropped")}
    for p in list(stage_dir.rglob("*")):
        if p.is_file() and p not in keep:
            p.unlink()

    # Credential scan of staged text files
    bad = []
    for k, v in files.items():
        if v.get("dropped"):
            continue
        p = stage_dir / k
        if p.exists() and p.suffix in (".py", ".sh", ".md", ".json", ".txt", ".toml", ".ini", ".cfg") and p.stat().st_size < 5_000_000:
            t = p.read_text(encoding="utf-8", errors="ignore")
            if any(s in t for s in SECRET_MARKERS):
                bad.append(k)
    assert not bad, f"credential-like content in {bad}"

    tot = sum(v.get("size", 0) for v in files.values() if not v.get("dropped"))
    man = {
        "built": dt.datetime.now().isoformat(timespec="seconds"),
        "tier": tier,
        "remote": remote,
        "requires_explicit_flag": tier != "default",
        "requires_holdout_gatekeeper": tier == "sealed",
        "root_layout": "same as D:\\quant (set QUANT_DATA_ROOT to the pulled tree)",
        "min_date_inclusive": min_d.isoformat() if min_d else None,
        "cutoff_exclusive": max_d_excl.isoformat() if max_d_excl else None,
        "git": git_state(),
        "n_files": sum(1 for v in files.values() if not v.get("dropped")),
        "total_bytes": tot,
        "data_items": DATA + (DATA_RECENT_EXTRA if tier == "recent" else (DATA_SEALED_EXTRA if tier == "sealed" else [])),
        "hard_exclude": exclude_list,
        "files": files,
    }
    man_path.write_text(json.dumps(man, indent=1), encoding="utf-8")
    print(
        f"[{tier}] staged {man['n_files']} files, {tot/2**30:.3f} GiB -> {stage_dir}; "
        f"filtered {sum(1 for v in files.values() if 'filter' in v and 'filtered_on' in v['filter'])}",
        flush=True,
    )
    if sync:
        subprocess.run([RCLONE, "sync", str(stage_dir), f"{remote}/tree", "--checksum", "--transfers", "8", "--drive-chunk-size", "64M",
                        "--stats", "60s", "--stats-one-line"], check=True)
        subprocess.run([RCLONE, "copyto", str(man_path), f"{remote}/MIRROR_MANIFEST.json", "--checksum"], check=True)
        print(f"[{tier}] synced -> {remote}", flush=True)
    return man


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-sync", action="store_true")
    ap.add_argument("--tree", choices=("default", "recent", "sealed", "all", "minute"), default="default",
                    help="Which mirror tree(s) to build. Default builds only <=2024 `_mirror`. `minute` (opt-in, never part of "
                         "`all`): raw 1m <= 2024-12 + DAYTOKEN cache -> `_mirror_minute`, synced from source (tools/mirror/minute_tier.py).")
    a = ap.parse_args()
    if a.tree == "minute":
        from tools.mirror import minute_tier

        minute_tier.main(["--list-only"] if a.no_sync else [])
        return
    tiers = ("default", "recent", "sealed") if a.tree == "all" else (a.tree,)
    for t in tiers:
        build_tier(t, sync=not a.no_sync)


if __name__ == "__main__":
    main()
