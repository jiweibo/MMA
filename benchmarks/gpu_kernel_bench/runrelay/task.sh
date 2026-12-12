#!/usr/bin/env bash
set -euo pipefail
PROFILE="${1:?profile}"; MODE="${2:?mode}"
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
CONFIG="benchmarks/gpu_kernel_bench/configs/$PROFILE.json"
case "$MODE" in
  preflight)
    nvidia-smi -L
    nvidia-smi --query-gpu=name,uuid,compute_cap,driver_version --format=csv
    nvcc --version
    ncu --version
    python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(), torch.cuda.get_device_capability())'
    ;;
  bench)
    python benchmarks/gpu_kernel_bench/benchmark.py --config "$CONFIG"
    ;;
  ncu)
    IMPL="${3:?implementation: cuda|cute|triton|tilelang}"
    SHAPE="${4:-4096x1024}"
    mkdir -p benchmarks/gpu_kernel_bench/results/ncu
    ncu --set full --target-processes all --launch-skip 0 --launch-count 1 \
      --export "benchmarks/gpu_kernel_bench/results/ncu/$PROFILE-$IMPL-$SHAPE" \
      python benchmarks/gpu_kernel_bench/benchmark.py --config "$CONFIG" --only "$IMPL" --shape "$SHAPE"
    ;;
  *) echo "unknown mode: $MODE" >&2; exit 2 ;;
esac
