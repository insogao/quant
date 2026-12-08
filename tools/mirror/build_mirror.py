"""Portable research mirror: stage an allowlisted subset of D:\\quant (same layout) and sync it to
gdA:quant_colab/_mirror/tree with rclone (checksummed, incremental).

Rules (architect, 2026-12-07):
- Code: research_reframe/ and cb_research/ sources (+ tools/colab, tools/mirror, ideas/*.csv). git hash + dirty list recorded.
- Data: only what the current study queue reads (traced from imports / open paths, see DATA below).
- Exclusions: D:\\quant\\qmt*, credentials/keys/.env/colab-accounts, raw minute/tick stores, sealed/holdout,
  and every row dated >= 2025-01-01 (parquet/csv with a date column are written as date-filtered copies).
- Manifest: MIRROR_MANIFEST.json with sha256 + size per file (and source sha256 + filter info when filtered).

Usage: python tools/mirror/build_mirror.py [--no-sync]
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
import sys
from pathlib import Path

import polars as pl

ROOT = Path(r"D:\quant")
STAGE = ROOT / "tools" / "mirror" / "stage" / "tree"
MANIFEST = ROOT / "tools" / "mirror" / "stage" / "MIRROR_MANIFEST.json"
REMOTE = "gdA:quant_colab/_mirror"
RCLONE = os.environ.get("RCLONE", r"D:\download\rclone-v1.76.0-windows-amd64\rclone-v1.76.0-windows-amd64\rclone.exe")
CUTOFF = dt.date(2025, 1, 1)  # keep rows strictly before
DATE_COLS = ("date", "trading_date", "trade_date", "d", "datetime", "start_date", "ann_date", "announcement_date", "publish_date", "ts")

CODE_GLOBS = {
    "research_reframe": ["*.py", "*.md", "*.toml", "*.ini", "*.cfg", "requirements*.txt"],
    "cb_research": ["*.py", "*.md", "*.toml", "*.ini", "requirements*.txt"],
    "tools/colab": ["*.py", "*.sh"],
    "tools/mirror": ["*.py", "*.sh"],
    "tools/kaggle": ["*.py"],
}
CODE_EXCLUDE_DIRS = {"__pycache__", "third_party", "results", "cache", "stage", "out", "tmp", "output", "reports", "daily"}
CODE_FILES = ["ideas/ideas.csv", "ideas/experiments.csv", "research_reframe/research_log/attempts.jsonl"]

# Data the current queue reads (paths relative to ROOT). Directories are taken recursively.
DATA = [
    "research_reframe/data/panel.parquet",
    "research_reframe/data/daily_ext_2011_2019.parquet",
    "research_reframe/data/market_daily_2011_2024.parquet",
    "research_reframe/data/sw_industry_pit.parquet",
    "research_reframe/data/cache/panel_trunc_2024-12-31_2f47f427f8ef.parquet",  # IND1-B reads this exact cache
    "research_reframe/data/cache/panel_trunc_2024-12-31_2f47f427f8ef.meta.json",
    "research_reframe/data/hist_oos/panel_2011_2021.parquet",
    "research_reframe/data/hist_oos/cache",
    "research_reframe/data/hist_oos/README.md",
    "research_reframe/data/hist_oos/CHECKS.json",
    "research_reframe/data/hist_oos/panel_clean_counts.json",
    "research_reframe/l7/nnopt/cache",
    "research_reframe/l7/nnopt/results/preds",
    "research_reframe/l7/nnopt/results/*.json",
    "research_reframe/l7/ind1/results",
    "research_reframe/l7/rearview/results",
    "research_reframe/l7/t/results/sg0_daily_2011_2024.parquet",
    "research_reframe/l7/exitlabel/cache",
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
HARD_EXCLUDE = ["qmt*", "*/.config/*", "*colab-accounts*", "*.env", "*.pem", "*.key", "*rclone.conf*", "*access_token*",
                "*kaggle.json*", "*/holdout/*", "*year=2025*", "*year=2026*", "*/backfill_underlying/*", "*/sealed*", "*/daily_capture/*", "*/supplement/*", "*/raw/*", "*/staging/*"]


# built by concatenation so this file does not match itself
SECRET_MARKERS = tuple("".join(x) for x in (("refresh", "_token\":"), ("client", "_secret\":"), ("-----BEGIN ", "PRIVATE KEY"), ("\"access", "_token\": \"ya", "29")))


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def excluded(rel: str) -> bool:
    r = rel.replace("\\", "/")
    return any(fnmatch.fnmatch(r, pat) or fnmatch.fnmatch("/" + r, pat) for pat in HARD_EXCLUDE)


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


def date_filter(src: Path, dst: Path) -> dict | None:
    """Write a date-filtered copy if the table has rows >= CUTOFF. Returns filter info, or None if unchanged."""
    suf = src.suffix.lower()
    if suf not in (".parquet", ".csv"):
        return None
    try:
        lf = pl.scan_parquet(src) if suf == ".parquet" else pl.scan_csv(src, try_parse_dates=True, infer_schema_length=10000)
        schema = lf.collect_schema()
    except Exception as e:  # unreadable -> copy unchanged but flag
        return {"note": f"unreadable for date check: {type(e).__name__}"}
    # Filter ONLY on the column(s) saying WHEN a row was observed/known. Contract terms (maturity, expiry,
    # conversion periods, end dates) are known ex ante and are never used. Priority:
    #   1. observation date  2. event/announcement date  3. existence date (issue/listing) for instrument tables
    names = schema.names()
    lower = {c.lower(): c for c in names}
    OBS = ("date", "trading_date", "trade_date", "datetime", "ts", "d")
    EVENT = ("known_by_date", "announcement_time_ms", "announce_time", "ann_date", "announcement_date", "publish_date", "event_time",
             "effective_date", "effective_time", "meeting_date", "start_date")
    EXIST = ("issue_date", "listing_date", "im_listing_date", "list_date")
    cols = [lower[c] for c in OBS if c in lower] or [lower[c] for c in EVENT if c in lower] or [lower[c] for c in EXIST if c in lower]
    if not cols:
        other = [c for c in names if c.lower().endswith(("date", "_time", "_time_ms"))]
        return {"note": "no observation/event/existence date" + (f" (term dates only: {other})" if other else "")}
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
        return {"note": f"date-like columns {cols} not parseable"}
    # keep a row only if every chosen observation/event/existence column is < CUTOFF (or null)
    expr = pl.max_horizontal(exprs)
    col = ",".join(cols)
    mx = lf.select(expr.max()).collect().item()
    if mx is None or mx < CUTOFF:
        return None
    df = lf.filter(expr < pl.lit(CUTOFF)).collect()
    n_all = lf.select(pl.len()).collect().item()
    info = {"filtered_on": col, "rows_source": int(n_all), "rows_kept": df.height, "source_max": str(mx), "source_sha256": sha256(src)}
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


def iter_data():
    for item in DATA:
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-sync", action="store_true")
    a = ap.parse_args()
    STAGE.mkdir(parents=True, exist_ok=True)
    files: dict[str, dict] = {}
    for kind, it in (("code", iter_code()), ("data", iter_data())):
        for rel in it:
            r = str(rel).replace("\\", "/")
            if excluded(r) or r in files:
                continue
            src, dst = ROOT / rel, STAGE / rel
            info = date_filter(src, dst) if kind == "data" else None
            if info is None or "filtered_on" not in info:
                link_or_copy(src, dst)
            if info and info.get("dropped_file"):
                files[r] = {"kind": kind, "dropped": True, **info}
                continue
            files[r] = {"kind": kind, "size": dst.stat().st_size, "sha256": sha256(dst), **({"filter": info} if info else {})}
    # remove stale staged files no longer in the allowlist
    keep = {STAGE / k for k, v in files.items() if not v.get("dropped")}
    for p in list(STAGE.rglob("*")):
        if p.is_file() and p not in keep:
            p.unlink()
    # credential scan of staged text files
    bad = []
    for k in files:
        p = STAGE / k
        if p.exists() and p.suffix in (".py", ".sh", ".md", ".json", ".txt", ".toml", ".ini", ".cfg") and p.stat().st_size < 5_000_000:
            t = p.read_text(encoding="utf-8", errors="ignore")
            if any(s in t for s in SECRET_MARKERS):
                bad.append(k)
    assert not bad, f"credential-like content in {bad}"
    tot = sum(v.get("size", 0) for v in files.values())
    man = {"built": dt.datetime.now().isoformat(timespec="seconds"), "root_layout": "same as D:\\quant (set QUANT_DATA_ROOT to the pulled tree)",
           "cutoff_exclusive": CUTOFF.isoformat(), "git": git_state(), "n_files": sum(1 for v in files.values() if not v.get("dropped")),
           "total_bytes": tot, "data_items": DATA, "hard_exclude": HARD_EXCLUDE, "files": files}
    MANIFEST.write_text(json.dumps(man, indent=1), encoding="utf-8")
    print(f"staged {man['n_files']} files, {tot/2**30:.2f} GiB; filtered {sum(1 for v in files.values() if 'filter' in v and 'filtered_on' in v['filter'])}", flush=True)
    if not a.no_sync:
        subprocess.run([RCLONE, "sync", str(STAGE), f"{REMOTE}/tree", "--checksum", "--transfers", "8", "--drive-chunk-size", "64M",
                        "--stats", "60s", "--stats-one-line"], check=True)
        subprocess.run([RCLONE, "copyto", str(MANIFEST), f"{REMOTE}/MIRROR_MANIFEST.json", "--checksum"], check=True)
        print("synced", flush=True)


if __name__ == "__main__":
    main()
