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
REMOTE_BY_TIER = {
    "default": "gdA:quant_colab/_mirror",
    "recent": "gdA:quant_colab/_mirror_recent",
    "sealed": "gdA:quant_colab/_mirror_sealed",
    "minute": "gdA:quant_colab/_mirror_minute",  # raw 1m <= 2024-12 + DAYTOKEN cache (tools/mirror/minute_tier.py)
}
MANIFEST_NAME_BY_TIER = {"minute": "MIRROR_MANIFEST_minute.json"}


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
    ap.add_argument("--tier", choices=("default", "recent", "sealed", "minute"), default="default")
    ap.add_argument("--allow-recent", action="store_true", help="Explicit opt-in required for `_mirror_recent` (2025-01..2026-09)")
    ap.add_argument("--allow-sealed", action="store_true", help="Explicit opt-in required for `_mirror_sealed` (>=2026-10); requires --gatekeeper-protocol")
    ap.add_argument("--gatekeeper-protocol", type=Path, default=None, help="Frozen holdout gatekeeper protocol JSON required for sealed tier")
    a = ap.parse_args()
    if a.tier == "recent" and not a.allow_recent:
        raise PermissionError("Pulling `_mirror_recent` requires explicit --allow-recent flag")
    if a.tier == "sealed":
        if not (a.allow_recent and a.allow_sealed and a.gatekeeper_protocol is not None and a.gatekeeper_protocol.exists()):
            raise PermissionError("Pulling `_mirror_sealed` requires --allow-recent --allow-sealed and an existing --gatekeeper-protocol file")
    remote = REMOTE_BY_TIER[a.tier]
    t0 = time.time()
    a.dest.mkdir(parents=True, exist_ok=True)
    man_name = MANIFEST_NAME_BY_TIER.get(a.tier, "MIRROR_MANIFEST.json")
    man_p = a.manifest or (a.dest / man_name)
    if not man_p.exists():
        if a.from_local is not None:
            shutil.copy(a.from_local / man_name, man_p)
        else:
            subprocess.run(["rclone", "copyto", f"{remote}/{man_name}", str(man_p)], check=True)
    man = json.loads(man_p.read_text(encoding="utf-8"))
    want = {k: v for k, v in man["files"].items() if not v.get("dropped") and
            (v["kind"] == "code" or any(k == p or k.startswith(p.rstrip("/") + "/") for p in a.prefix))}
    missing_prefix = [p for p in a.prefix if not any(k == p or k.startswith(p.rstrip("/") + "/") for k in want)]
    assert not missing_prefix, f"prefixes not in mirror: {missing_prefix}"
    if a.from_local is None:
        lst = a.dest / ".pull_list.txt"
        lst.write_text("\n".join(want), encoding="utf-8")
        subprocess.run(["rclone", "copy", f"{remote}/tree", str(a.dest), "--files-from", str(lst), "--checksum",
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
    print(f"mirror OK: {len(want)} files ({gb:.2f} GiB) verified in {time.time()-t0:.0f}s; git {man.get('git', {}).get('head', 'n/a')[:10]}; source {env}", flush=True)


if __name__ == "__main__":
    main()
