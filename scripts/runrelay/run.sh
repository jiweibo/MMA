#!/usr/bin/env bash
set -euo pipefail

PROFILE="${1:?profile: h20|6000d}"
MODE="${2:?mode: preflight|build|check|bench|profile}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

case "$PROFILE" in
  h20)
    export MMA_GPU_PROFILE=h20
    export TORCH_CUDA_ARCH_LIST=9.0
    export CUTE_DSL_ARCH=sm_90
    ;;
  6000d)
    export MMA_GPU_PROFILE=6000d-sm120
    export TORCH_CUDA_ARCH_LIST=12.0
    export CUTE_DSL_ARCH=sm_120
    ;;
  *)
    echo "Unknown GPU profile: $PROFILE" >&2
    exit 2
    ;;
esac

case "$MODE" in
  preflight)
    echo "=== GPU ==="
    nvidia-smi -L
    nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv
    echo "=== CUDA compiler ==="
    nvcc --version
    echo "=== Nsight Compute ==="
    ncu --version
    echo "=== PyTorch / DSL packages ==="
    python - <<'PY'
import importlib.metadata
import os
import torch

print("PyTorch:", torch.__version__)
print("PyTorch CUDA:", torch.version.cuda)
if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable in this environment")
actual = torch.cuda.get_device_capability()
expected = (9, 0) if os.environ["MMA_GPU_PROFILE"] == "h20" else (12, 0)
print("Device:", torch.cuda.get_device_name())
print("Compute capability:", actual)
if actual != expected:
    raise SystemExit(f"Wrong GPU for profile {os.environ['MMA_GPU_PROFILE']}: expected {expected}, got {actual}")
for package in ("nvidia-cutlass-dsl", "triton", "tilelang"):
    try:
        print(package + ":", importlib.metadata.version(package))
    except importlib.metadata.PackageNotFoundError:
        print(package + ": not installed")
PY
    ;;
  build)
    python kernels/softmax/benchmark.py --config kernels/softmax/benchmark_config.json --build-only
    ;;
  check)
    python kernels/softmax/benchmark.py --config kernels/softmax/benchmark_config.json --check-only
    ;;
  bench)
    python kernels/softmax/benchmark.py --config kernels/softmax/benchmark_config.json
    ;;
  profile)
    IMPLEMENTATION="${3:?implementation: cuda.softmax|cuda.block_per_row|cute.softmax|triton.softmax|tilelang.softmax|torch.softmax}"
    SHAPE="${4:-4096x1024}"
    bash kernels/softmax/profile.sh "$IMPLEMENTATION" "$SHAPE"
    ;;
  *)
    echo "Unknown mode: $MODE" >&2
    exit 2
    ;;
esac
