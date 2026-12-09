#!/usr/bin/env bash
# e062_diag_m_launch.sh <account> <session> [out_drive_dir]
# E062 Stage 0 DIAGNOSTIC round on W3 (D1/D2: rungs S+M x 4 schedules x 5 TUNING panels (base 20261208) x 3 seeds = 120 fits)
# + D4 (W8, 30 fits), 5 resumable workers packed on one L4. Synthetic panels are generated on the VM (no data pull; code only).
# 5-min rclone sync of the whole out dir; in-kernel watchdog syncs and releases the VM when final.txt appears,
# after 30 min with no GPU process (after the first hour), or after a 4 h hard cap.
set -euo pipefail
acct="$1"; sess="$2"
OUT_DRIVE="${3:-gdA:quant_colab/e062_diag_M}"

bash "$(dirname "$0")/mirror_bootstrap.sh" "$acct" "$sess"

X="bash $(dirname "$0")/colabx.sh $acct"
script_b64=$(cat <<SCRIPT | base64 -w0
set -uo pipefail
source /content/quant/quant_env.sh
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export DIAG_OUT=/content/e062_diag_M
OUT=\$DIAG_OUT; D=$OUT_DRIVE
mkdir -p "\$OUT" /content/logs
rclone copy "\$D" "\$OUT" --exclude 'vm_logs/**' --checksum --transfers 8
echo "resumed ckpts: \$(find "\$OUT/ckpts" -name '*.npz' 2>/dev/null | wc -l)" | tee /content/logs/resume.txt
sha256sum /content/quant/research_reframe/l7/adapt/diag/*.py /content/quant/research_reframe/nullmarket/adapt_worlds.py | tee -a /content/logs/resume.txt
( while true; do sleep 300; rclone copy "\$OUT" "\$D" --checksum --transfers 8; rclone copy /content/logs "\$D/vm_logs" --checksum; done ) &
SYNC=\$!
python -m pytest -q /content/quant/research_reframe/l7/adapt/tests/test_w7_v2.py > /content/logs/pytest.log 2>&1 || { echo "pytest failed" > "\$OUT/FAILED"; }
if [ ! -f "\$OUT/FAILED" ]; then
  for w in 0 1 2 3 4; do
    ( n=0; until [ \$n -ge 4 ]; do n=\$((n+1))
        python -u -m research_reframe.l7.adapt.diag.run_diag --gpu --rungs M --groups W3 --worker \$w --n-workers 5 \
          --device cuda:0 --max-vram-gib 3.5 >> /content/logs/diag_m_w\$w.log 2>&1 && { echo "w\$w ok try\$n" >> /content/logs/workers.txt; break; }
        echo "w\$w rc=\$? try\$n \$(date +%H:%M)" >> /content/logs/workers.txt; sleep 30; done ) &
  done
  wait \$(jobs -p | grep -v "^\$SYNC\\\$")
  if [ \$(grep -c ' ok ' /content/logs/workers.txt) -eq 5 ]; then echo "E062_DIAG_M_DONE \$(date -Iseconds)" > "\$OUT/DONE"; else cp /content/logs/workers.txt "\$OUT/FAILED"; fi
fi
kill \$SYNC 2>/dev/null
rclone copy "\$OUT" "\$D" --checksum --transfers 8; rclone copy /content/logs "\$D/vm_logs" --checksum
echo SYNCED_FINAL > /content/logs/final.txt
SCRIPT
)

cat <<EOF | $X exec -s "$sess" 2>&1 | tail -6
!mkdir -p /content/logs; echo $script_b64 | base64 -d > /content/run_e062_diag.sh; rm -f /content/logs/final.txt; setsid nohup bash /content/run_e062_diag.sh > /content/logs/master.out 2>&1 < /dev/null & echo launched
import threading, time, os, subprocess
from google.colab import runtime
def _busy():
    try: return bool(subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],capture_output=True,text=True,timeout=30).stdout.strip())
    except Exception: return True
def _watch(t0=time.time()):
    idle = 0
    while True:
        time.sleep(120)
        idle = 0 if _busy() else idle + 120
        if os.path.exists('/content/logs/final.txt') or (time.time() - t0 > 3600 and idle >= 1800) or time.time() - t0 > 4 * 3600:
            subprocess.run('rclone copy /content/e062_diag_M $OUT_DRIVE --checksum; rclone copy /content/logs $OUT_DRIVE/vm_logs --checksum', shell=True, timeout=900)
            time.sleep(20); runtime.unassign(); return
threading.Thread(target=_watch, daemon=True).start(); print("watchdog armed (4h cap)")
EOF
