"""Pull (or verify) a subset of the research mirror onto a VM's local disk.

Colab / any VM with rclone + the gdA remote:
    python pull_mirror.py --dest /content/quant --prefix research_reframe/l7/nnopt/cache --prefix cb_quant_db/data
Kaggle (no rclone; the subset is attached as a dataset that preserves the mirror layout):
    python pull_mirror.py --dest /kaggle/working/quant --from-local /kaggle/input/<dataset> --prefix ...

Always pulls all CODE files (manifest kind == "code"). Every pulled file is sha256-verified against
MIRROR_MANIFEST.json. Writes <dest>/quant_env.sh with `export QUANT_DATA_ROOT=<dest>` (+ PYTHONPATH).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REMOTE = "gdA:quant_colab/_mirror"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", type=Path, required=True)
    ap.add_argument("--prefix", action="append", default=[], help="mirror-relative data prefix to pull (repeatable)")
    ap.add_argument("--from-local", type=Path, default=None, help="verify/link from an attached copy instead of rclone")
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--transfers", type=int, default=8)
    a = ap.parse_args()
    t0 = time.time()
    a.dest.mkdir(parents=True, exist_ok=True)
    man_p = a.manifest or (a.dest / "MIRROR_MANIFEST.json")
    if not man_p.exists():
        if a.from_local is not None:
            shutil.copy(a.from_local / "MIRROR_MANIFEST.json", man_p)
        else:
            subprocess.run(["rclone", "copyto", f"{REMOTE}/MIRROR_MANIFEST.json", str(man_p)], check=True)
    man = json.loads(man_p.read_text(encoding="utf-8"))
    want = {k: v for k, v in man["files"].items() if not v.get("dropped") and
            (v["kind"] == "code" or any(k == p or k.startswith(p.rstrip("/") + "/") for p in a.prefix))}
    missing_prefix = [p for p in a.prefix if not any(k == p or k.startswith(p.rstrip("/") + "/") for k in want)]
    assert not missing_prefix, f"prefixes not in mirror: {missing_prefix}"
    if a.from_local is None:
        lst = a.dest / ".pull_list.txt"
        lst.write_text("\n".join(want), encoding="utf-8")
        subprocess.run(["rclone", "copy", f"{REMOTE}/tree", str(a.dest), "--files-from", str(lst), "--checksum",
                        "--transfers", str(a.transfers), "--drive-chunk-size", "64M"], check=True)
    else:
        src_root = a.from_local / "tree" if (a.from_local / "tree").is_dir() else a.from_local
        for k in want:
            dst = a.dest / k
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                os.symlink(src_root / k, dst)
    bad = [k for k, v in want.items() if not (a.dest / k).exists() or sha256(a.dest / k) != v["sha256"]]
    assert not bad, f"sha256 mismatch/missing for {len(bad)} files, e.g. {bad[:5]}"
    env = a.dest / "quant_env.sh"
    env.write_text(f"export QUANT_DATA_ROOT={a.dest}\nexport PYTHONPATH={a.dest}:${{PYTHONPATH:-}}\n", encoding="utf-8")
    gb = sum(v["size"] for v in want.values()) / 2**30
    print(f"mirror OK: {len(want)} files ({gb:.2f} GiB) verified in {time.time()-t0:.0f}s; git {man['git']['head'][:10]}; source {env}", flush=True)


if __name__ == "__main__":
    main()
