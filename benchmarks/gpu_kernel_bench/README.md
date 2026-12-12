# MMA GPU Kernel Benchmark (lightweight)

Design: one operator directory, one file per implementation, one shared runner. No plugin registry or generic adapter framework.

```text
benchmarks/gpu_kernel_bench/
  benchmark.py       # load implementations, correctness, timing, compare, export
  common.py          # shared reference / CUDA Event / stats / effective bandwidth
  implementations/
    cuda.py          # CUDA C++ Extension wrapper
    cute.py          # CuTe DSL wrapper
    triton.py        # Triton wrapper
    tilelang.py      # TileLang wrapper
  configs/
    h20.json         # Hopper SM90
    6000d.json       # Blackwell SM120
  runrelay/
    task.sh
    runrelay.h20.json
    runrelay.6000d.json
```

## Contract

Every implementation exports `run(x, out) -> Tensor`. It may write into `out` and return it, or return a new Tensor. All implementations must match BF16 input/output, FP32 accumulation and the same row-wise softmax semantics.

The implementation modules are deliberately thin wrappers. Replace the module/function/source constants with the actual existing operator implementations. No kernel source is copied or fabricated.

## Run

From MMA repository root:

```bash
python benchmarks/gpu_kernel_bench/benchmark.py --config benchmarks/gpu_kernel_bench/configs/h20.json
python benchmarks/gpu_kernel_bench/benchmark.py --config benchmarks/gpu_kernel_bench/configs/6000d.json
# Run only selected backends
python benchmarks/gpu_kernel_bench/benchmark.py --config benchmarks/gpu_kernel_bench/configs/6000d.json --only cute triton
```

CPU-only syntax checks do not import CUDA frameworks. GPU execution requires the relevant framework/toolchain and actual backend modules.

## Fair comparison

- FP32 PyTorch reference, BF16 output; tolerances configurable.
- Warmup/JIT occurs before timed samples.
- CUDA Event timing; optional CUDA Graph replay. Graph capture fallback is explicitly printed.
- Backend order alternates each round.
- Report raw samples, per-round medians, across-round median/MAD/P50/P95, logical effective bandwidth and per-shape results.
- Effective traffic assumes one BF16 read + one BF16 write: `2*M*N*2 bytes`. This is not physical DRAM traffic.
- Nsight Compute profiling is separate from timing; use `runrelay/task.sh PROFILE ncu IMPLEMENTATION` after implementing a single-backend profile entry.

## Hardware

- H20: SM90, `TORCH_CUDA_ARCH_LIST=9.0`.
- RTX 6000D: user-confirmed Blackwell SM120, `TORCH_CUDA_ARCH_LIST=12.0`.
Verify actual device, CUDA Toolkit, PyTorch, CuTe DSL/CUTLASS, Triton, TileLang and NCU support on the target machine.

## RunRelay

Copy `runrelay/runrelay.h20.json` or `runrelay/runrelay.6000d.json` to MMA root and replace SSH alias + physical GPU UUID. Then run `runrelay doctor`, `runrelay run preflight`, and `runrelay start bench`. RunRelay only handles remote execution, GPU UUID lock, recovery and artifact retrieval; it does not participate in kernel timing logic.

## Current integration status

The default implementation paths are placeholders. Existing MMA Softmax CUDA exports currently do not prove an existing BF16 binding. Map real BF16 kernels before GPU execution. This PR contains no measured latency/bandwidth claims.
