#!/usr/bin/env bash
# e062_resume_launch.sh <account> <session> [out_drive_dir]
# Resumable relaunch of E062 Stage 0 Rung M (3 seeds packed on one L4) after the 2026-12-09 00:3x VM loss.
# vs e062_stage0_m_launch.sh: (1) pulls existing per-panel ckpts back from Drive first, (2) a 5-min background
# rclone sync of the WHOLE out dir (ckpts included) + logs, (3) per-seed resume loop (run_stage0 skips finished
# (world,panel,seed) ckpts), (4) skips the already-archived profile gate, (5) in-kernel watchdog releases the VM
# when DONE/FAILED appears or after 30 min without a GPU process (after the first hour), syncing first.
set -euo pipefail
acct="$1"; sess="$2"
OUT_DRIVE="${3:-gdA:quant_colab/e062_stage0_M}"

bash "$(dirname "$0")/mirror_bootstrap.sh" "$acct" "$sess" \
    research_reframe/l7/adapt/cache \
    research_reframe/l7/adapt/FROZEN_GENERATOR_SHA256.json \
    research_reframe/data/hist_oos/cache/meta_2011_2021.parquet

X="bash $(dirname "$0")/colabx.sh $acct"
script_b64=$(cat <<SCRIPT | base64 -w0
set -uo pipefail
source /content/quant/quant_env.sh
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 P0_RSS_LIMIT_GIB=24
OUT=/content/e062_stage0_M; D=$OUT_DRIVE
mkdir -p "\$OUT" /content/logs
rclone copy "\$D" "\$OUT" --exclude 'vm_logs/**' --checksum --transfers 8
echo "resumed ckpts: \$(find "\$OUT/ckpts" -name '*.npz' 2>/dev/null | wc -l)" | tee /content/logs/resume.txt
sha256sum /content/quant/research_reframe/l7/adapt/run_stage0.py | tee -a /content/logs/resume.txt
( while true; do sleep 300; rclone copy "\$OUT" "\$D" --checksum --transfers 8; rclone copy /content/logs "\$D/vm_logs" --checksum; done ) &
SYNC=\$!
python -m pytest -q /content/quant/research_reframe/l7/adapt/tests/test_adapt.py > /content/logs/pytest.log 2>&1 || { echo "pytest failed" > "\$OUT/FAILED"; }
if [ ! -f "\$OUT/FAILED" ]; then
  for sd in 101 202 303; do
    ( n=0; until [ \$n -ge 4 ]; do n=\$((n+1))
        python -u -m research_reframe.l7.adapt.run_stage0 --output-dir "\$OUT" --arms ADAPT_M --seeds \$sd \
          --device cuda --max-vram-gib 6.0 >> /content/logs/adapt_m_s\$sd.log 2>&1 && { echo "s\$sd ok try\$n" >> /content/logs/seeds.txt; break; }
        echo "s\$sd rc=\$? try\$n \$(date +%H:%M)" >> /content/logs/seeds.txt; sleep 30; done ) &
  done
  wait \$(jobs -p | grep -v "^\$SYNC\\\$")
  if [ \$(grep -c ' ok ' /content/logs/seeds.txt) -eq 3 ]; then echo "STAGE0_M_ALL_SEEDS_DONE \$(date -Iseconds)" > "\$OUT/DONE"; else cp /content/logs/seeds.txt "\$OUT/FAILED"; fi
fi
kill \$SYNC 2>/dev/null
rclone copy "\$OUT" "\$D" --checksum --transfers 8; rclone copy /content/logs "\$D/vm_logs" --checksum
echo SYNCED_FINAL > /content/logs/final.txt
SCRIPT
)

cat <<EOF | $X exec -s "$sess" 2>&1 | tail -6
!mkdir -p /content/logs; echo $script_b64 | base64 -d > /content/run_e062_resume.sh; rm -f /content/logs/final.txt; setsid nohup bash /content/run_e062_resume.sh > /content/logs/master.out 2>&1 < /dev/null & echo launched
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
        if os.path.exists('/content/logs/final.txt') or (time.time() - t0 > 3600 and idle >= 1800):
            subprocess.run('rclone copy /content/e062_stage0_M $OUT_DRIVE --checksum; rclone copy /content/logs $OUT_DRIVE/vm_logs --checksum', shell=True, timeout=900)
            time.sleep(20); runtime.unassign(); return
threading.Thread(target=_watch, daemon=True).start(); print("watchdog armed")
EOF
