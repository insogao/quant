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
set -euo pipefail
acct="$1"; sess="$2"; shift 2
X="bash $(dirname "$0")/colabx.sh $acct"
bash "$(dirname "$0")/drive_attach.sh" "$acct" "$sess" - >/dev/null 2>&1 || true   # rclone conf + binary only (no pull)
pfx=""; for p in "$@"; do pfx="$pfx --prefix '$p'"; done
cat <<EOF | $X exec -s "$sess" --timeout 600 2>&1 | tail -6
!command -v rclone >/dev/null || (curl -s https://rclone.org/install.sh | bash >/dev/null 2>&1)
!mkdir -p /content/quant && rclone copyto gdA:quant_colab/_mirror/MIRROR_MANIFEST.json /content/quant/MIRROR_MANIFEST.json && rclone copyto gdA:quant_colab/_mirror/tree/tools/mirror/pull_mirror.py /content/quant/tools/mirror/pull_mirror.py
!python /content/quant/tools/mirror/pull_mirror.py --dest /content/quant $pfx
!python -m pip install -q --target /content/quant/pydeps -r /content/quant/research_reframe/requirements.txt 2>&1 | tail -2; printf 'export QUANT_DATA_ROOT=/content/quant\nexport PYTHONPATH=/content/quant/pydeps:/content/quant\n' > /content/quant/quant_env.sh; PYTHONPATH=/content/quant/pydeps python -c "import polars, numpy, lightgbm, pytest; print('pydeps polars', polars.__version__, 'numpy', numpy.__version__, 'lgbm', lightgbm.__version__)"
EOF
