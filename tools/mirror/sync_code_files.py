"""Targeted code-only update of the default Drive mirror (no data re-staging).

Copies the given repo-relative code files into tools/mirror/stage/tree, updates their entries (kind=code, size,
sha256) in MIRROR_MANIFEST.json, runs the same credential scan as build_mirror.py, then rclone-copies the files and
the manifest to gdA:quant_colab/_mirror. Refuses anything build_mirror would exclude or that is not a code suffix.

Usage: python tools/mirror/sync_code_files.py research_reframe/l7/adapt/diag/run_diag.py [...] [--no-sync]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_mirror as bm  # noqa: E402

CODE_SUFFIXES = {".py", ".sh", ".md", ".toml", ".ini", ".cfg", ".txt", ".json", ".csv", ".jsonl"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--no-sync", action="store_true")
    a = ap.parse_args()
    man = json.loads(bm.MANIFEST.read_text(encoding="utf-8"))
    rels = []
    for f in a.files:
        r = f.replace("\\", "/")
        src = bm.ROOT / r
        assert src.is_file(), f"missing {r}"
        assert Path(r).suffix in CODE_SUFFIXES, f"not a code file: {r}"
        assert not bm.excluded(r, tier="default"), f"excluded by mirror policy: {r}"
        t = src.read_text(encoding="utf-8", errors="ignore")
        assert not any(s in t for s in bm.SECRET_MARKERS), f"credential-like content in {r}"
        dst = bm.STAGE / r
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            dst.unlink()
        shutil.copy2(src, dst)
        man["files"][r] = {"kind": "code", "size": dst.stat().st_size, "sha256": bm.sha256(dst)}
        rels.append(r)
    man["n_files"] = sum(1 for v in man["files"].values() if not v.get("dropped"))
    man["total_bytes"] = sum(v.get("size", 0) for v in man["files"].values() if not v.get("dropped"))
    man.setdefault("code_hotfixes", []).append({"at": dt.datetime.now().isoformat(timespec="seconds"), "files": rels})
    bm.MANIFEST.write_text(json.dumps(man, indent=1), encoding="utf-8")
    print(f"staged {len(rels)} files; manifest n_files={man['n_files']}")
    if a.no_sync:
        return
    lst = bm.MANIFEST.parent / "_hotfix_files.txt"
    lst.write_text("\n".join(rels) + "\n", encoding="utf-8")
    subprocess.run([bm.RCLONE, "copy", str(bm.STAGE), f"{bm.REMOTE}/tree", "--files-from", str(lst), "--checksum"], check=True)
    subprocess.run([bm.RCLONE, "copyto", str(bm.MANIFEST), f"{bm.REMOTE}/MIRROR_MANIFEST.json", "--checksum"], check=True)
    print("HOTFIX_SYNC_OK")


if __name__ == "__main__":
    main()
