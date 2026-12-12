#!/usr/bin/env bash
# verify_mirror.sh <account> <session>
# F18 guard: after mirror_bootstrap, prove on the VM that the code + caches actually landed and that the
# A4 hotfix is present. Prints "MIRROR_OK ..." on success; prints "MIRROR_FAIL ..." lines and exits 3 otherwise.
# Exists because `colab exec` does not propagate `!` shell failures back to the local shell.
set -uo pipefail
acct="$1"; sess="$2"
X="bash $(dirname "$0")/colabx.sh $acct"

out=$(cat <<'PY' | $X exec -s "$sess" --timeout 180 2>&1
import hashlib, json, os, sys
root = "/content/quant"
fails = []
req = [
    f"{root}/quant_env.sh",
    f"{root}/MIRROR_MANIFEST.json",
    f"{root}/research_reframe/l7/v1_converge/n_v1.py",
    f"{root}/research_reframe/l7/v1_converge/run_preds.py",
    f"{root}/research_reframe/data/hist_oos/cache/meta_2011_2021.parquet",
    f"{root}/research_reframe/data/hist_oos/cache/x_raw_2011_2021.npy",
    f"{root}/research_reframe/l7/nnopt/cache/meta_2020_2024.parquet",
    f"{root}/research_reframe/l7/nnopt/cache/x_raw_2020_2024.npy",
    f"{root}/research_reframe/l7/noise/cache/x_block_d_2011_2024.npy",
]
for p in req:
    if not os.path.exists(p):
        fails.append("missing " + p)
    elif os.path.getsize(p) == 0:
        fails.append("empty " + p)

nv = rp = ""
try:
    nv = open(f"{root}/research_reframe/l7/v1_converge/n_v1.py", encoding="utf-8").read()
    rp = open(f"{root}/research_reframe/l7/v1_converge/run_preds.py", encoding="utf-8").read()
except OSError as e:
    fails.append(f"unreadable code: {e}")

if nv and 'N_V1_LABEL_NAME: str = "y_rank5"' not in nv:
    fails.append("n_v1.py: N_V1_LABEL_NAME != y_rank5 (A4 hotfix missing)")
if nv and "def assert_rank_target" not in nv:
    fails.append("n_v1.py: assert_rank_target missing (A4 hotfix missing)")
if rp and "_load_verified_ckpt" not in rp:
    fails.append("run_preds.py: _load_verified_ckpt missing (A4 hotfix missing)")
if rp and "label=np.array(N_V1_LABEL_NAME)" not in rp:
    fails.append("run_preds.py: npz label tag not written from N_V1_LABEL_NAME")

git = "?"
try:
    man = json.load(open(f"{root}/MIRROR_MANIFEST.json", encoding="utf-8"))
    for k in ("git", "git_sha", "code_git", "source_git"):
        if isinstance(man, dict) and man.get(k):
            git = str(man[k]); break
    if isinstance(man, dict):
        files = man.get("files") or man.get("entries") or {}
        if isinstance(files, dict) and len(files) == 0:
            fails.append("MIRROR_MANIFEST.json has no file entries")
except Exception as e:
    fails.append(f"manifest unreadable: {e}")

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:12]

if fails:
    for f in fails:
        print("MIRROR_FAIL", f)
    sys.exit(3)
print("MIRROR_OK", "files=%d" % len(req), "git=%s" % git,
      "sha_n_v1=%s" % sha(req[2]), "sha_run_preds=%s" % sha(req[3]),
      "sha_rclone_manifest=%s" % sha(req[1]))
PY
)
rc=$?
printf '%s\n' "$out"
if [ "$rc" -ne 0 ] || ! printf '%s\n' "$out" | grep -q '^MIRROR_OK '; then
  echo "MIRROR_VERIFY_FAILED acct=$acct sess=$sess" >&2
  exit 3
fi
if printf '%s\n' "$out" | grep -q '^MIRROR_FAIL '; then
  echo "MIRROR_VERIFY_FAILED acct=$acct sess=$sess" >&2
  exit 3
fi
exit 0
