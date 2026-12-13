#!/usr/bin/env bash
set -euo pipefail

BACKEND="\${1:?backend: cuda|cute|triton|tilelang}"
SHAPE="\${2:-4096x1024}"
ROOT="$(cd "$(dirname "\${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

mkdir -p benchmarks/softmax/results/ncu
PROFILE="\${MMA_GPU_PROFILE:-unknown}"
REPORT="benchmarks/softmax/results/ncu/\${PROFILE}-\${BACKEND}-\${SHAPE}"

ncu \
  --set full \
  --target-processes all \
  --profile-from-start off \
  --launch-count 1 \
  --export "$REPORT" \
  python benchmarks/softmax/benchmark.py \
    --only "$BACKEND" \
    --shape "$SHAPE" \
    --profile-once

echo "Nsight Compute report: \${REPORT}.ncu-rep"
