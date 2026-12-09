#!/usr/bin/env bash
# e062_stage0_m_launch.sh <account> <session> [out_drive_dir]
# Runs L7 ADAPT Stage 0 Rung M (3 seeds packed concurrently on 1 Colab L4, ~1.5 GiB VRAM each -> ~4.5 GiB total)
# PLUS the real-fold 2019Q1 Rung M profile gate from the <=2024 Drive mirror (`gdA:quant_colab/_mirror`).
# Synthetic panels are generated ON the VM by the sha-frozen generator (`nullmarket/adapt_worlds.py`);
# panel_sha256 is recorded in every checkpoint and worker manifest for bit-exact parity check vs local RTX 4060.
set -euo pipefail
acct="$1"; sess="$2"
OUT_DRIVE="${3:-gdA:quant_colab/e062_stage0_M}"

# 1. Bootstrap VM from default <=2024 Drive mirror (code + adapt raw cache + meta_2011_2021 for 2019Q1 profile gate)
bash "$(dirname "$0")/mirror_bootstrap.sh" "$acct" "$sess" \
    research_reframe/l7/adapt/cache \
    research_reframe/l7/adapt/FROZEN_GENERATOR_SHA256.json \
    research_reframe/data/hist_oos/cache/meta_2011_2021.parquet

X="bash $(dirname "$0")/colabx.sh $acct"
script_b64=$(cat <<'SCRIPT' | base64 -w0
set -euo pipefail
source /content/quant/quant_env.sh
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export P0_RSS_LIMIT_GIB=24

OUT=/content/e062_stage0_M
mkdir -p "$OUT" /content/logs

# Step A: Gate unit tests on VM
python -m pytest -q /content/quant/research_reframe/l7/adapt/tests/test_adapt.py | tee /content/logs/pytest.log

# Step B: Real-fold 2019Q1 profile gate for Rung M on L4
python -u -m research_reframe.l7.adapt.run_stage0 --profile-gate-only --output-dir "$OUT" 2>&1 | tee /content/logs/profile_gate_L4.log

# Step C: Pack all 3 seeds (101, 202, 303) of ADAPT_M in parallel on the 24 GB L4 (~1-2 GiB VRAM each)
for sd in 101 202 303; do
  python -u -m research_reframe.l7.adapt.run_stage0 \
    --output-dir "$OUT" \
    --arms ADAPT_M \
    --seeds "$sd" \
    --device cuda \
    --max-vram-gib 6.0 \
    > "/content/logs/adapt_m_s${sd}.log" 2>&1 &
done
wait

echo "STAGE0_M_ALL_SEEDS_DONE $(date -Iseconds)" | tee "$OUT/DONE"
SCRIPT
)

cat <<EOF | $X exec -s "$sess" 2>&1 | tail -6
!mkdir -p /content/logs; echo $script_b64 | base64 -d > /content/run_e062_m.sh
!nohup bash -c "bash /content/run_e062_m.sh && rclone copy /content/e062_stage0_M $OUT_DRIVE --checksum --transfers 8 && rclone copy /content/logs $OUT_DRIVE/vm_logs --checksum" > /content/logs/master.out 2>&1 & echo "E062 Stage0 M launched on $acct/$sess -> $OUT_DRIVE"
EOF
