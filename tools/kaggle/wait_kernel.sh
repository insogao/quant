#!/usr/bin/env bash
# wait_kernel.sh <owner/kernel> <out_dir>: poll until the kernel reaches a terminal state (transient API errors are retried),
# then download its output into <out_dir>.
k="$1"; out="$2"; export TMP='D:\quant\tools\kaggle\tmp' TEMP='D:\quant\tools\kaggle\tmp'
while :; do s=$(kaggle kernels status "$k" 2>&1); echo "$s" | grep -qE "COMPLETE|ERROR|CANCEL" && break; sleep 120; done
echo "$s"; rm -rf "$out"; mkdir -p "$out"; kaggle kernels output "$k" -p "$out" 2>&1 | tail -1; find "$out" -maxdepth 2 | head -30
