#!/usr/bin/env bash
# l4_retry.sh <account> <session> [interval_s=300] [deadline_s=1800]
# Try to allocate an L4 every <interval> seconds until <deadline>. On success,
# record VM specs and KEEP the session (the caller decides to run or stop it).
# Exit 0 = got one, 1 = gave up. Never leaves a half-created session behind.
acct="$1"; sess="$2"; every="${3:-300}"; deadline="${4:-1800}"
X="bash $(dirname "$0")/colabx.sh $acct"
t0=$(date +%s); n=0
won="${L4_WON_FLAG:-}"   # optional shared flag: first account to win creates it, others stop
while :; do
  if [ -n "$won" ] && [ -f "$won" ]; then echo "OTHER_ACCOUNT_WON ($(cat "$won"))"; exit 3; fi
  n=$((n+1))
  out=$($X new -s "$sess" --gpu L4 2>&1 | tail -1)
  echo "[$(date +%H:%M:%S)] try $n: $(echo "$out" | cut -c1-90)"
  if echo "$out" | grep -q READY; then
    if [ -n "$won" ] && [ -f "$won" ]; then $X stop -s "$sess" >/dev/null 2>&1; echo "OTHER_ACCOUNT_WON, released mine"; exit 3; fi
    [ -n "$won" ] && echo "$acct" > "$won"
    echo '!nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; nproc; free -g | head -2; df -h /content | tail -1' \
      | $X exec -s "$sess" 2>&1 | tail -5
    echo "GOT_L4 session=$sess account=$acct (still running, billing)"
    exit 0
  fi
  $X stop -s "$sess" >/dev/null 2>&1 || true
  if [ $(( $(date +%s) - t0 + every )) -gt "$deadline" ]; then
    echo "GAVE_UP after $n tries"; exit 1
  fi
  sleep "$every"
done
