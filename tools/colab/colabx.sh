#!/usr/bin/env bash
# colabx <account> <colab args...>   e.g.  colabx a usage ; colabx b new -s j1 --gpu L4
# Each account = its own credential file + its own session file, so two accounts
# can run side by side. Credentials come from colab_login.py.
set -euo pipefail
acct="$1"; shift
dir="$HOME/.config/colab-accounts"
[ -f "$dir/$acct.json" ] || { echo "no credentials for account '$acct' (run colab_login.py)" >&2; exit 2; }
export GOOGLE_APPLICATION_CREDENTIALS="$dir/$acct.json"
exec colab --auth adc --config "$dir/$acct-sessions.json" "$@"
