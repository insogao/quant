#!/usr/bin/env bash
# mirror_bootstrap.sh <account> <session> [data-prefix ...]
# Make a running Colab VM study-ready from the Drive research mirror (gdA:quant_colab/_mirror):
#   1. give the VM the rclone remote for account A's Drive (no pull),
#   2. pull ALL code + the requested data prefixes to /content/quant (same layout as D:\quant),
#      verifying every file's sha256 against MIRROR_MANIFEST.json,
#   3. install the pinned requirements into /content/quant/pydeps (pip --target, put first on PYTHONPATH only for
#      our jobs; never touches the system site-packages that running GPU jobs use), and write /content/quant/quant_env.sh
#      (export QUANT_DATA_ROOT=/content/quant + PYTHONPATH) for jobs to `source`.
# Example: mirror_bootstrap.sh b l4j research_reframe/l7/ind1/results cb_quant_db/data
# Opt-in minute tier (raw 1m <= 2024-12 + DAYTOKEN cache, ~37 GiB, gdA:quant_colab/_mirror_minute):
#   MIRROR_MINUTE=1 mirror_bootstrap.sh b l4j        (pulls + sha256-verifies after the default mirror)
set -euo pipefail
acct="$1"; sess="$2"; shift 2
X="bash $(dirname "$0")/colabx.sh $acct"
# F18: rclone attach is a hard prerequisite (previously `|| true`, so a dead attach silently left a bare VM).
attached=0
for try in 1 2 3; do
  if timeout 600 bash "$(dirname "$0")/drive_attach.sh" "$acct" "$sess" - >/dev/null 2>&1; then attached=1; break; fi
  echo "[bootstrap] drive_attach attempt $try failed; retrying" >&2; sleep 15
done
[ "$attached" -eq 1 ] || { echo "[bootstrap] drive_attach FAILED on $acct/$sess (no rclone -> aborting)" >&2; exit 3; }
pfx=""; for p in "$@"; do pfx="$pfx --prefix '$p'"; done
minute_line=""
boot_timeout="${BOOT_TIMEOUT:-600}"
if [ "${MIRROR_MINUTE:-0}" = "1" ]; then
  boot_timeout="${BOOT_TIMEOUT:-3600}"   # ~37 GiB pull + sha256 verify
  minute_line="!python /content/quant/tools/mirror/pull_mirror.py --tier minute --dest /content/quant --transfers 16 --prefix datahub/stock/1m --prefix research_reframe/l7/daytoken/cache/blocks_v1"
fi
cat <<EOF | $X exec -s "$sess" --timeout "$boot_timeout" 2>&1 | tail -6
!command -v rclone >/dev/null || (curl -s https://rclone.org/install.sh | bash >/dev/null 2>&1)
!mkdir -p /content/quant && rclone copyto gdA:quant_colab/_mirror/MIRROR_MANIFEST.json /content/quant/MIRROR_MANIFEST.json && rclone copyto gdA:quant_colab/_mirror/tree/tools/mirror/pull_mirror.py /content/quant/tools/mirror/pull_mirror.py
!python /content/quant/tools/mirror/pull_mirror.py --dest /content/quant $pfx
$minute_line
!python -m pip install -q --target /content/quant/pydeps -r /content/quant/research_reframe/requirements.txt 2>&1 | tail -2; printf 'export QUANT_DATA_ROOT=/content/quant\nexport PYTHONPATH=/content/quant/pydeps:/content/quant\n' > /content/quant/quant_env.sh; PYTHONPATH=/content/quant/pydeps python -c "import polars, numpy, lightgbm, pytest; print('pydeps polars', polars.__version__, 'numpy', numpy.__version__, 'lgbm', lightgbm.__version__)"
EOF

# F18: the exec above returns rc=0 even when its `!` lines failed, so prove the result on the VM.
bash "$(dirname "$0")/verify_mirror.sh" "$acct" "$sess" || { echo "[bootstrap] mirror verification FAILED on $acct/$sess" >&2; exit 3; }
