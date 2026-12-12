#!/usr/bin/env bash
# drive_attach.sh <account> <session> [pull_dirs="quant_colab"]
# Give a running Colab VM (on EITHER account) access to account A's Drive via
# rclone, with no interactive drive.mount() click. The rclone token lives only
# in the local rclone.conf (outside the repo) and is sent to the VM's /root.
# Then pulls each dir in pull_dirs from gdA: to /content/<dir> (local disk).
# On the VM afterwards, push results with:
#   rclone copy /content/out gdA:quant_l4/<run>
set -euo pipefail
acct="$1"; sess="$2"; dirs="${3:-quant_colab}"; [ "$dirs" = "-" ] && dirs=""   # "-" = rclone conf only, no pull
X="bash $(dirname "$0")/colabx.sh $acct"
R="${RCLONE:-/d/download/rclone-v1.76.0-windows-amd64/rclone-v1.76.0-windows-amd64/rclone.exe}"
conf=$("$R" config file | tail -1 | tr -d '\r')
[ -f "$conf" ] || { echo "no rclone.conf at $conf" >&2; exit 2; }
b64=$(base64 -w0 "$conf")
pull=""; for d in $dirs; do pull="$pull rclone copy gdA:$d /content/$d --transfers 8 --drive-chunk-size 64M;"; done
cat <<EOF | $X exec -s "$sess" 2>&1 | tail -6
!mkdir -p /root/.config/rclone && echo $b64 | base64 -d > /root/.config/rclone/rclone.conf && chmod 600 /root/.config/rclone/rclone.conf
!command -v rclone >/dev/null || (curl -s https://rclone.org/install.sh | bash >/dev/null 2>&1); rclone version | head -1
!t0=\$(date +%s); $pull echo "pulled in \$(( \$(date +%s)-t0 ))s"; if [ -n "$dirs" ]; then du -sh $(printf "/content/%s " $dirs); else echo "no dirs to pull"; fi
EOF
