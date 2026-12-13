#!/usr/bin/env bash
set -euo pipefail

IMPLEMENTATION="${1:?implementation: cuda.softmax|cuda.block_per_row|cute.softmax|triton.softmax|tilelang.softmax}"
SHAPE="${2:-4096x1024}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

mkdir -p kernels/softmax/results/ncu
PROFILE="${MMA_GPU_PROFILE:-unknown}"
REPORT="kernels/softmax/results/ncu/${PROFILE}-${IMPLEMENTATION//./-}-${SHAPE}"

ncu \
  --set full \
  --target-processes all \
  --profile-from-start off \
  --launch-count 1 \
  --export "$REPORT" \
  python kernels/softmax/benchmark.py \
    --impl "$IMPLEMENTATION" \
    --shape "$SHAPE" \
    --profile-once

echo "Nsight Compute report: ${REPORT}.ncu-rep"
