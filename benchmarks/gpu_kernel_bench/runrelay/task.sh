#!/usr/bin/env bash
set -euo pipefail
PROFILE="${1:?profile}"; MODE="${2:?mode}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="$(cd "$ROOT/../../.." && pwd):${PYTHONPATH:-}"
cd "$ROOT"
CFG="configs/$PROFILE.json"
python -m benchmarks.gpu_kernel_bench.gkbench.cli validate --config "$CFG"
case "$MODE" in
  preflight)
    nvidia-smi -L
    nvidia-smi --query-gpu=name,uuid,compute_cap,driver_version --format=csv
    nvcc --version
    ncu --version
    python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(), torch.cuda.get_device_capability())'
    ;;
  bench)
    python -m benchmarks.gpu_kernel_bench.gkbench.cli bench --config "$CFG"
    ;;
  ncu-cute)
    mkdir -p results/ncu
    echo "NCU profiling entry: map the selected CuTe DSL wrapper to a single-kernel replay before production profiling."
    ncu --set full --launch-skip 3 --launch-count 1 --export "results/ncu/$PROFILE-cute" \
      python -m benchmarks.gpu_kernel_bench.gkbench.cli bench --config "$CFG"
    ;;
  *) echo "unknown mode: $MODE" >&2; exit 2 ;;
esac
