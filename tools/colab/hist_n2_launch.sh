#!/usr/bin/env bash
# hist_n2_launch.sh <account> <session> <even|odd> [max_hours=20]
# hist_oos_k3 N2_expanding_M (job h1) on a Colab L4, bf16, one fold half. Data comes from the research mirror
# (gdA:quant_colab/_mirror, sha256-checked), code from gdA:quant_colab/hist_oos_k3/code. Output is local and
# rclone-synced every 10 min to gdA:quant_colab/hist_oos_k3/results/h1_<sub>_l4 (resume: ckpt is pulled back first).
# Watchdog in the kernel releases the VM when the job exits or after max_hours+1. Date cap 2021-12-31 is asserted by run_job.
set -euo pipefail
acct="$1"; sess="$2"; sub="$3"; MH="${4:-0}"   # 0 = no wall-time guard (Colab: atomic ckpt + 10-min Drive sync make a kill harmless)
X="bash $(dirname "$0")/colabx.sh $acct"
bash "$(dirname "$0")/drive_attach.sh" "$acct" "$sess" - >/dev/null 2>&1
H=/content/hist; D=gdA:quant_colab/hist_oos_k3; M=gdA:quant_colab/_mirror/tree/research_reframe/data/hist_oos/cache
OUT=$D/results/h1_${sub}_l4
q=$(cat <<Q | base64 -w0
set -u; mkdir -p $H/data $H/src /content/logs
rclone copy $D/code $H/code && tar xzf $H/code/code.tar.gz -C $H/src
rclone copy $M $H/data --include "*_2011_2021.*" --transfers 4 --drive-chunk-size 64M
cp $H/code/SHA256SUMS.txt $H/data/ && (cd $H/data && sha256sum -c SHA256SUMS.txt) > /content/logs/h1_sha.txt 2>&1 || { echo "EXIT rc=SHA_FAIL" > /content/logs/h1.status; exit 1; }
rclone copy $OUT $H/out/h1_$sub 2>/dev/null || true
( while [ ! -f /content/logs/h1.status ]; do sleep 600; rclone copy $H/out/h1_$sub $OUT >/dev/null 2>&1; done ) &
cd $H/src; n=0; rc=1
while [ ! -f $H/out/h1_$sub/DONE ] && [ \$n -lt 4 ]; do n=\$((n+1)); PYTHONPATH=$H/src AMP_DTYPE=bf16 python -u $H/code/run_job.py --job h1 --drive-batch-dir $H/data --local-data-dir $H/data \
  --code-dir $H/src --wf-start 2013-01-01 --wf-end 2021-12-31 --wf-step quarterly --fc-start 2011-03-01 --data-tag 2011_2021 \
  --date-cap 2021-12-31 --vram-fraction 0.85 --max-hours $MH --fold-subset $sub --output-dir $H/out/h1_$sub --local-dir /content/local \
  >> /content/logs/h1.log 2>&1; rc=\$?; done   # guard-stopped runs resume from ckpt on the same VM
rclone copy $H/out/h1_$sub $OUT; rclone copy /content/logs $OUT/vm_logs
echo "EXIT rc=\$rc \$(date -u +%H:%M)" > /content/logs/h1.status
Q
)
cat <<EOF | timeout 180 $X exec -s "$sess" --timeout 60 2>&1 | tail -3
!echo $q | base64 -d > /content/run_h1.sh; setsid nohup bash /content/run_h1.sh > /content/logs_h1.out 2>&1 < /dev/null & echo launched h1 $sub
import threading, time, os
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
        stale = time.time() - os.path.getmtime('/content/logs/h1.log') if os.path.exists('/content/logs/h1.log') else 0
        if (os.path.exists('/content/logs/h1.status')
                or (time.time() - t0 > 3600 and idle >= 1800)   # >30 min with no GPU job after the 1st hour
                or stale > 5400):                                # no log line for 90 min = hung; ckpt is already on Drive
            subprocess.run('rclone copy /content/logs $OUT/vm_logs', shell=True, timeout=600)
            time.sleep(60); runtime.unassign(); return
threading.Thread(target=_watch, daemon=True).start(); print("watchdog armed")
EOF
