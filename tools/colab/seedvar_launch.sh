#!/usr/bin/env bash
# seedvar_launch.sh <account> <session> [jobs="j4 j5 j6 j1 j2 j3"]
# Launch nnopt_seedvar_b1 jobs on a running Colab L4, 4 at a time (vram 0.22 each),
# fully detached from the laptop. A watchdog thread inside the Jupyter kernel copies
# logs to Drive and releases the VM (runtime.unassign) when the queue finishes or
# after HARD_H hours or 30 min with no GPU process (after the 1st hour); jobs stopped by
# their max-hours guard are re-run from ckpt on the same VM (up to 4 tries), so a closed laptop never burns CUs. Jobs resume from ckpt.
set -euo pipefail
acct="$1"; sess="$2"; jobs="${3:-j4 j5 j6 j1 j2 j3}"; HARD_H="${HARD_H:-25}"   # effectively off; Colab itself ends VMs at 24h
X="bash $(dirname "$0")/colabx.sh $acct"
B=/content/drive/MyDrive/quant_colab/nnopt_seedvar_b1
q=$(cat <<Q | base64 -w0
mkdir -p /content/logs
printf "%s\n" $jobs | xargs -P 4 -I{} sh -c 'sleep \$(( \$(echo {} | tr -dc 0-9) % 4 * 20 )); n=0; while [ ! -f $B/results/{}/DONE ] && [ \$n -lt 4 ]; do n=\$((n+1)); python -u $B/code/run_job.py --job {} --drive-batch-dir $B --local-dir /content/local --output-dir $B/results/{} --vram-fraction 0.22 --max-hours 0 >> /content/logs/{}.log 2>&1; done; echo "{} exit=\$? \$(date +%H:%M)" >> /content/logs/queue.txt'
echo ALL_EXITED >> /content/logs/queue.txt
Q
)
cat <<EOF | $X exec -s "$sess" 2>&1 | tail -4
!mkdir -p /content/logs; rm -f /content/logs/queue.txt; echo $q | base64 -d > /content/run_queue.sh; nohup bash /content/run_queue.sh > /content/logs/queue.out 2>&1 & echo launched: $jobs
import threading, time, os, shutil
from google.colab import runtime
import subprocess
def _busy():  # any GPU compute process alive?
    try: return bool(subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],capture_output=True,text=True,timeout=30).stdout.strip())
    except Exception: return True
def _watch(t0=time.time()):
    idle = 0
    while True:
        time.sleep(120)
        idle = 0 if _busy() else idle + 120
        p = '/content/logs/queue.txt'
        done = os.path.exists(p) and 'ALL_EXITED' in open(p).read()
        if done or time.time() - t0 > $HARD_H * 3600 or (time.time() - t0 > 3600 and idle >= 1800):
            shutil.copytree('/content/logs', '$B/results/vm_logs_' + time.strftime('%m%d_%H%M'), dirs_exist_ok=True)
            time.sleep(30); runtime.unassign(); return
threading.Thread(target=_watch, daemon=True).start(); print("watchdog armed, hard cap ${HARD_H}h")
EOF
