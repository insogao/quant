#!/usr/bin/env bash
# v1_n_v1_launch.sh <account> <session> <profile|n_v1|n_v1_zmse> [seeds_csv] [out_drive]
# Runs L7 V1-CONVERGE (I077 / E065, Amendment A1) on a Colab L4 (24 GB VRAM, GPU-resident, no subsample).
# Detached via setsid nohup + in-kernel watchdog that syncs logs to Drive and calls runtime.unassign() on exit.
# Strictly <= 2024-12-31 (pulls from default <=2024 mirror gdA:quant_colab/_mirror).
set -euo pipefail
acct="$1"; sess="$2"; mode="$3"
SEEDS="${4:-20261205}"
OUT_DRIVE="${5:-gdA:quant_colab/e065_v1_preds}"
FOLD_START="${6:-0}"
FOLD_END="${7:--1}"
AMP_DTYPE="${8:-bf16}"
MICRO_DAYS="${9:-4}"
TAG="${mode}_${acct}_${sess}"

# 1. Bootstrap VM from default <=2024 Drive mirror (code + 107-feature 2011-2024 caches)
bash "$(dirname "$0")/mirror_bootstrap.sh" "$acct" "$sess" \
    research_reframe/data/hist_oos/cache/meta_2011_2021.parquet \
    research_reframe/data/hist_oos/cache/x_raw_2011_2021.npy \
    research_reframe/l7/nnopt/cache/meta_2020_2024.parquet \
    research_reframe/l7/nnopt/cache/x_raw_2020_2024.npy \
    research_reframe/l7/noise/cache/x_block_d_2011_2024.npy

X="bash $(dirname "$0")/colabx.sh $acct"
script_b64=$(cat <<SCRIPT | base64 -w0
set -u
source /content/quant/quant_env.sh
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export POLARS_MAX_THREADS=4
export P0_RSS_LIMIT_GIB=48
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

OUT=/content/v1_out
mkdir -p "\$OUT" /content/logs
rclone copy "$OUT_DRIVE" "\$OUT" --transfers 4 2>/dev/null || true
( while [ ! -f "/content/logs/${TAG}.status" ]; do sleep 600; rclone copy "\$OUT" "$OUT_DRIVE" --checksum --transfers 4 >/dev/null 2>&1 || true; rclone copy /content/logs "$OUT_DRIVE/vm_logs" --checksum >/dev/null 2>&1 || true; done ) &

rc=0
if [ "$mode" = "profile" ]; then
  python -u -m research_reframe.l7.v1_converge.n_v1 \
    --epochs 20 \
    --max-gpu-dataset-gib 20.0 \
    --micro-days 4 \
    --out "\$OUT/n_v1_profile_L4_late2024.json" \
    >> "/content/logs/${TAG}.log" 2>&1 || rc=\$?
elif [ "$mode" = "parity" ]; then
  python -u -m research_reframe.l7.v1_converge.check_micro_parity \
    --micro-days 4 \
    --loss-type pearson_ic \
    --epochs 20 \
    --seed 20261205 \
    --max-gpu-dataset-gib 20.0 \
    --out "\$OUT/micro_days4_pearson_parity_late2024.json" \
    >> "/content/logs/${TAG}.log" 2>&1 || rc=\$?
elif [ "$mode" = "parity_then_n_v1" ]; then
  python -u -m research_reframe.l7.v1_converge.check_micro_parity \
    --micro-days 4 \
    --loss-type pearson_ic \
    --epochs 20 \
    --seed 20261205 \
    --max-gpu-dataset-gib 20.0 \
    --out "\$OUT/micro_days4_pearson_parity_late2024.json" \
    >> "/content/logs/${TAG}.log" 2>&1 || rc=\$?
  rclone copy "\$OUT/micro_days4_pearson_parity_late2024.json" "$OUT_DRIVE" --checksum || true
  if [ "\$rc" -eq 0 ] && python -c "import json,sys; d=json.load(open('\$OUT/micro_days4_pearson_parity_late2024.json')); sys.exit(0 if d.get('gate_per_day_corr_ge_0999') else 1)"; then
    python -u -m research_reframe.l7.v1_converge.run_preds \
      --leg n_v1 \
      --seeds "$SEEDS" \
      --out-dir "\$OUT" \
      --max-gpu-dataset-gib 20.0 \
      --micro-days 4 \
      --epochs 20 \
      --sync-drive "$OUT_DRIVE" \
      >> "/content/logs/${TAG}.log" 2>&1 || rc=\$?
  else
    echo "PARITY_GATE_FAILED rc=\$rc" >> "/content/logs/${TAG}.log"
    rc=2
  fi
elif [ "$mode" = "seed_noise" ]; then
  python -u -m research_reframe.l7.v1_converge.run_seed_noise_baseline \
    --mode run \
    --seed "$SEEDS" \
    --micro-days "$MICRO_DAYS" \
    --epochs 20 \
    --loss-type pearson_ic \
    --max-gpu-dataset-gib 20.0 \
    --out-npz "\$OUT/seed_noise_m${MICRO_DAYS}_s${SEEDS}.npz" \
    --out-json "\$OUT/seed_noise_m${MICRO_DAYS}_s${SEEDS}.json" \
    >> "/content/logs/${TAG}.log" 2>&1 || rc=\$?
else
  python -u -m research_reframe.l7.v1_converge.run_preds \
    --leg "$mode" \
    --seeds "$SEEDS" \
    --out-dir "\$OUT" \
    --max-gpu-dataset-gib 20.0 \
    --micro-days "$MICRO_DAYS" \
    --epochs 20 \
    --fold-start "$FOLD_START" \
    --fold-end "$FOLD_END" \
    --amp-dtype "$AMP_DTYPE" \
    --vm-tag "colab_${acct}_${sess}_${AMP_DTYPE}" \
    --sync-drive "$OUT_DRIVE" \
    >> "/content/logs/${TAG}.log" 2>&1 || rc=\$?
fi

rclone copy "\$OUT" "$OUT_DRIVE" --checksum --transfers 8 || true
rclone copy /content/logs "$OUT_DRIVE/vm_logs" --checksum || true
echo "EXIT rc=\$rc \$(date -Iseconds)" > "/content/logs/${TAG}.status"
SCRIPT
)

# Launch detached worker + daemon watchdog thread (leaves kernel responsive to 10-min keepalive pings)
cat <<EOF | $X exec -s "$sess" --timeout 120 2>&1 | tail -5
!mkdir -p /content/logs; echo $script_b64 | base64 -d > /content/run_${TAG}.sh; setsid nohup bash /content/run_${TAG}.sh > /content/logs/${TAG}_master.out 2>&1 < /dev/null & echo "launched ${TAG}"
import threading, time, os, subprocess
from google.colab import runtime
WATCHDOG_CAP_SEC = 82800  # F17: 23h, just under Colab's 24h session ceiling (was 39600 = 11h)
def _watch():
    t0 = time.time()
    killed = False
    while True:
        time.sleep(60)
        if os.path.exists('/content/logs/${TAG}.status'):
            break
        if time.time() - t0 > WATCHDOG_CAP_SEC:
            killed = True
            break
    subprocess.run('rclone copy /content/v1_out $OUT_DRIVE --checksum --transfers 8', shell=True, timeout=1800)
    subprocess.run('rclone copy /content/logs $OUT_DRIVE/vm_logs --checksum', shell=True, timeout=600)
    if killed and not os.path.exists('/content/logs/${TAG}.status'):
        subprocess.run("echo KILLED_BY_WATCHDOG_23H \$(date -Iseconds) > /content/logs/${TAG}.status", shell=True)
        subprocess.run('rclone copy /content/logs $OUT_DRIVE/vm_logs --checksum', shell=True, timeout=600)
    time.sleep(20)
    runtime.unassign()
    return
threading.Thread(target=_watch, daemon=True).start(); print("watchdog armed for ${TAG} cap=82800s")
EOF
