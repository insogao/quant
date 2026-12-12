"""Opt-in `minute` mirror tier (architect 2026-12-12): raw 1m bars + the DAYTOKEN block-tensor cache, for heavy CPU jobs
on Colab VMs (`gdA:quant_colab/_mirror_minute`).

Contents (all strictly <= 2024-12, enforced by a fail-closed filename rule, unit-tested):
  - `datahub/stock/1m/{YYYY}/{YYYY-MM}.part-NN.parquet` with (YYYY, MM) <= (2024, 12)   (~77 GB)
  - `research_reframe/l7/daytoken/cache/blocks_v1/`: `{YYYY-MM}.blocks.npy`, `{YYYY-MM}.index.parquet` (<= 2024-12),
    `manifest.json`, `daily_ctx.parquet`, `daily_ctx.fingerprint`                    (~6.7 GB)
Anything else (legacy `history/`, `daily/`, 2025+, temp files, unknown names) is excluded.

No staging copy: files are synced straight from D:\\quant with `rclone sync --files-from` (checksummed, incremental).
The manifest (`MIRROR_MANIFEST_minute.json`, also uploaded) carries sha256 for every file so `pull_mirror.py --tier
minute` can verify on the VM; sha256 is reused from the previous manifest when size + mtime are unchanged.

Usage (ops; I/O bound, no heavy-job lock needed):
    python tools/mirror/minute_tier.py --list-only          # build list + manifest, print totals, no upload
    python tools/mirror/minute_tier.py                      # build + rclone sync + upload manifest
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path

ROOT = Path(os.environ.get("QUANT_MIRROR_SRC", r"D:\quant"))
REMOTE_MINUTE = "gdA:quant_colab/_mirror_minute"
OUT_DIR = Path(__file__).resolve().parent / "stage_minute"  # only the file list + manifest live here (KB-sized)
MANIFEST_NAME = "MIRROR_MANIFEST_minute.json"
MAX_YM = (2024, 12)
RCLONE = os.environ.get("RCLONE", r"D:\download\rclone-v1.76.0-windows-amd64\rclone-v1.76.0-windows-amd64\rclone.exe")

_RE_1M = re.compile(r"^datahub/stock/1m/(\d{4})/(\d{4})-(\d{2})\.part-\d{2,3}\.parquet$")
_RE_CACHE = re.compile(r"^research_reframe/l7/daytoken/cache/blocks_v1/(\d{4})-(\d{2})\.(blocks\.npy|index\.parquet)$")
# E073 (2026-12-12): COMBO mmap packs (built strictly <= 2024-12-31, asserted by pack.py) + mode-T holdings (<= 2024)
_RE_PACK = re.compile(r"^research_reframe/l7/combo/cache/pack_(discovery|replication)/(a_[a-z0-9_]+\.npy|aux_[A-Za-z0-9_]+\.npy|sig_[A-Za-z0-9_]+\.npy|"
                      r"dates\.npy|elig\.npy|pre_bse\.npy|pit_mcap\.npy|sg\.npy|sw\.npy|symbols\.json|manifest\.json|state\.parquet)$")
# J008 (2026-12-12): V1 predictions (span 2013-04..2024-12, PRED_MANIFEST) + truncated share capital (available_date < 2025)
_RE_PRED = re.compile(r"^research_reframe/l7/v1_converge/results/preds/(N_V1\.parquet|B_V1\.parquet|L_V1\.parquet|PRED_MANIFEST\.json)$")
_RE_REF = re.compile(r"^research_reframe/data/ref_le2024/((share_capital|st_history|securities_master|trade_calendar|adj_factor_all)\.parquet|REF_LE2024\.json)$")
# J007 (2026-12-12): raw daily v2 (top-level yearly files only; legacy history/ and daily/ never match) + the B3 14:55 cache
_RE_1D = re.compile(r"^datahub/stock/1d/(\d{4})\.parquet$")
_RE_1455 = re.compile(r"^research_reframe/l7/patterns/results/ohlc_1455_2013_2024\.parquet$")
# V1.1 (2026-12-12): Block G rank outputs (J004, <= 2024; raw values not mirrored), N_V1 f046 checkpoint for the repro gate
_RE_BLOCKG = re.compile(r"^research_reframe/l7/daytoken/blockg_opus/out/(blockg_(\d{4})\.parquet|blockg_summary\.json)$")
_RE_F046 = re.compile(r"^research_reframe/l7/v1_converge/results/preds/_ckpt_N_V1/s20261205_f046_2024-10-08\.npz$")
_RE_HOLD = re.compile(r"^research_reframe/l7/pulse/out_holdings/(holdings_[A-Za-z0-9_.]+_(discovery|replication)\.parquet|table_share\.(parquet|json))$")
_CACHE_FIXED = {
    "research_reframe/l7/daytoken/cache/blocks_v1/manifest.json",
    "research_reframe/l7/daytoken/cache/blocks_v1/daily_ctx.parquet",
    "research_reframe/l7/daytoken/cache/blocks_v1/daily_ctx.fingerprint",
}


def allowed(rel: str) -> bool:
    """Fail-closed rule: a path is mirrored only if it matches an explicit pattern AND its year-month <= 2024-12."""
    rel = rel.replace("\\", "/")
    m = _RE_1M.match(rel)
    if m:
        dir_y, y, mo = int(m.group(1)), int(m.group(2)), int(m.group(3))
        return dir_y == y and 1 <= mo <= 12 and (y, mo) <= MAX_YM
    m = _RE_CACHE.match(rel)
    if m:
        y, mo = int(m.group(1)), int(m.group(2))
        return 1 <= mo <= 12 and (y, mo) <= MAX_YM
    m = _RE_BLOCKG.match(rel)
    if m:
        return m.group(2) is None or int(m.group(2)) <= MAX_YM[0]
    if _RE_F046.match(rel):
        return True
    m = _RE_1D.match(rel)
    if m:
        return 2005 <= int(m.group(1)) <= MAX_YM[0]
    if _RE_PACK.match(rel) or _RE_HOLD.match(rel) or _RE_PRED.match(rel) or _RE_REF.match(rel) or _RE_1455.match(rel):
        return True
    return rel in _CACHE_FIXED


def iter_candidates(root: Path = ROOT):
    for base in ("datahub/stock/1m", "research_reframe/l7/daytoken/cache/blocks_v1", "research_reframe/l7/combo/cache", "research_reframe/l7/pulse/out_holdings",
                 "research_reframe/l7/v1_converge/results/preds", "research_reframe/data/ref_le2024", "datahub/stock/1d",
                 "research_reframe/l7/patterns/results", "research_reframe/l7/daytoken/blockg_opus/out"):
        d = root / base
        if not d.is_dir():
            continue
        for p in d.rglob("*"):
            if p.is_file():
                yield p.relative_to(root).as_posix()


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def build_manifest(root: Path = ROOT, out_dir: Path = OUT_DIR) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    prev_p = out_dir / MANIFEST_NAME
    prev = json.loads(prev_p.read_text(encoding="utf-8"))["files"] if prev_p.exists() else {}
    files, excluded = {}, []
    t0 = time.time()
    for rel in sorted(iter_candidates(root)):
        if not allowed(rel):
            excluded.append(rel)
            continue
        p = root / rel
        st = p.stat()
        old = prev.get(rel)
        if old and old.get("size") == st.st_size and old.get("mtime") == int(st.st_mtime):
            sha = old["sha256"]
        else:
            sha = _sha256(p)
        files[rel] = {"kind": "data", "size": st.st_size, "mtime": int(st.st_mtime), "sha256": sha}
    assert all(allowed(k) for k in files), "internal: disallowed file in manifest"
    man = {
        "tier": "minute", "remote": REMOTE_MINUTE, "built_at": dt.datetime.now().isoformat(timespec="seconds"),
        "max_year_month": f"{MAX_YM[0]}-{MAX_YM[1]:02d}", "n_files": len(files),
        "total_gib": round(sum(v["size"] for v in files.values()) / 2**30, 3),
        "n_excluded": len(excluded), "excluded_examples": excluded[:20],
        "git": {"head": "n/a"}, "files": files, "elapsed_s": round(time.time() - t0, 1),
    }
    prev_p.write_text(json.dumps(man, indent=1), encoding="utf-8")
    (out_dir / "files.txt").write_text("\n".join(files) + "\n", encoding="utf-8")
    return man


def sync(out_dir: Path = OUT_DIR, root: Path = ROOT, transfers: int = 8) -> None:
    lst = out_dir / "files.txt"
    subprocess.run([RCLONE, "sync", str(root), f"{REMOTE_MINUTE}/tree", "--files-from", str(lst), "--checksum",
                    "--transfers", str(transfers), "--drive-chunk-size", "64M", "--stats", "60s", "--stats-one-line"], check=True)
    subprocess.run([RCLONE, "copyto", str(out_dir / MANIFEST_NAME), f"{REMOTE_MINUTE}/{MANIFEST_NAME}", "--checksum"], check=True)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list-only", action="store_true")
    ap.add_argument("--transfers", type=int, default=8)
    a = ap.parse_args(argv)
    man = build_manifest()
    print(f"[minute] {man['n_files']} files, {man['total_gib']} GiB (excluded {man['n_excluded']}) in {man['elapsed_s']}s", flush=True)
    if not a.list_only:
        sync(transfers=a.transfers)
        print(f"[minute] synced -> {REMOTE_MINUTE}", flush=True)


if __name__ == "__main__":
    main()
