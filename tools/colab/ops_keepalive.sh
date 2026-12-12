#!/usr/bin/env bash
# J001 keepalive: ONE process, every 10 min, serial per active session, each call wrapped in timeout 45.
# Reads  results/ops_active_sessions.txt  (lines: <acct> <sess> <logpath-on-vm>)
# Appends one status line per cycle to results/ops_keepalive.log .
# Serializes all colabx.sh calls against manual ops calls via a mkdir lock.
# MUST be started detached from any agent/session (2h caps kill children): on Windows use
#   powershell Start-Process -WindowStyle Hidden "C:\Program Files\Git\bin\bash.exe" -ArgumentList '-lc','bash /d/quant/tools/colab/ops_keepalive.sh'
# and confirm exactly ONE instance is running before/after (kill the old one, clear a stale colabx.lock.d).
set -u
export PATH="$HOME/.local/bin:$PATH"
X=/d/quant/tools/colab/colabx.sh
RES=/d/quant/research_reframe/l7/v1_converge/results
LOG=$RES/ops_keepalive.log
ACTIVE=$RES/ops_active_sessions.txt
LOCKDIR=/c/Users/65487/AppData/Local/Temp/opencode/colabx.lock.d
TMP=/c/Users/65487/AppData/Local/Temp/opencode

kl_lock() { for _ in $(seq 1 120); do mkdir "$LOCKDIR" 2>/dev/null && return 0; if [ -d "$LOCKDIR" ] && [ $(( $(date +%s) - $(stat -c %Y "$LOCKDIR") )) -ge 600 ]; then rmdir "$LOCKDIR" 2>/dev/null; fi; sleep 1; done; return 1; }
kl_unlock() { rmdir "$LOCKDIR" 2>/dev/null || true; }

while true; do
  ts=$(date '+%F %T')
  line="[$ts]"
  if [ -s "$ACTIVE" ]; then
    while read -r acct sess logp REST; do
      [ -z "${acct:-}" ] && continue
      out="$TMP/kl_${acct}.out"
      if kl_lock; then
        timeout 45 bash "$X" "$acct" exec -s "$sess" --timeout 25 <<< "!tail -n 1 $logp" > "$out" 2>&1
        rc=$?
        kl_unlock
      else
        rc=99
      fi
      if [ "$rc" -eq 0 ]; then
        # builtins only (v3, ops process-leak audit 12-12): tail|tr|tr|cut spawned 4 procs per
        # session per cycle; read + parameter expansion does the same with zero extra processes.
        IFS= read -r st < "$out" || st=""
        st=${st//$'\r'/}; st=${st:0:140}
        line="$line | $acct/$sess ok: $st"
      else
        line="$line | $acct/$sess rc=$rc"
      fi
    done < "$ACTIVE"
  else
    line="$line idle(no active sessions)"
  fi
  echo "$line" >> "$LOG"
  sleep 600
done
