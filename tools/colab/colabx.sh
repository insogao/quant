#!/usr/bin/env bash
# colabx <account> <colab args...>   e.g.  colabx a usage ; colabx b new -s j1 --gpu L4
# Each account = its own credential file + its own session file, so two accounts
# can run side by side. Credentials come from colab_login.py.
set -euo pipefail
acct="$1"; shift
dir="$HOME/.config/colab-accounts"
[ -f "$dir/$acct.json" ] || { echo "no credentials for account '$acct' (run colab_login.py)" >&2; exit 2; }
export GOOGLE_APPLICATION_CREDENTIALS="$dir/$acct.json"
# Google APIs need the local proxy after a reboot (sing-box/v2rayN on 127.0.0.1:10808);
# without it the CLI fails with "No valid default credentials" (2026-12-11 crash).
if [ -z "${HTTPS_PROXY:-}" ] && (exec 3<>/dev/tcp/127.0.0.1/10808) 2>/dev/null; then
  export HTTPS_PROXY=http://127.0.0.1:10808
  export HTTP_PROXY="$HTTPS_PROXY" ALL_PROXY="$HTTPS_PROXY"
  exec 3<&- 3>&-
fi
exec colab --auth adc --config "$dir/$acct-sessions.json" "$@"
