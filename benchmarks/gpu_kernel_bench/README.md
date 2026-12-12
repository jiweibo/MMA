# MMA Unified GPU Kernel Benchmark

A reusable benchmark harness for MMA operators. The first profile is BF16 Softmax (CuTe DSL vs CUDA C++); future operators can register adapters without reimplementing measurement, statistics, resource coordination, or artifact handling.

## Layout
- `gkbench/`: config validation, adapters, correctness, CUDA Event timing, statistics and CLI.
- `configs/`: independent H20 (SM90) and RTX 6000D (Blackwell SM120) profiles.
- `runrelay/`: RunRelay task templates and task scripts.
- `tests/`: CPU-only tests for configuration, metrics and statistics.

## Install / validate (CPU-only)
From MMA repository root:
```bash
python -m unittest discover -s benchmarks/gpu_kernel_bench/tests -v
python -m benchmarks.gpu_kernel_bench.gkbench.cli validate --config benchmarks/gpu_kernel_bench/configs/h20.json
python -m benchmarks.gpu_kernel_bench.gkbench.cli validate --config benchmarks/gpu_kernel_bench/configs/6000d.json
```
No CUDA, PyTorch, SSH or GPU is required for these checks.

## Kernel integration
Edit `configs/kernel_bindings.json` (copy `kernel_bindings.example.json`). Map the real operator implementation:
- CUDA C++: PyTorch extension source(s), exported function and call style.
- CuTe DSL: existing Python module path, exported wrapper and call style.

The wrapper contract is either `fn(x, out)` (in-place) or `fn(x)` (returns output). Both backends must implement identical BF16 input/output semantics and FP32 accumulation. The package intentionally does not invent or duplicate kernel implementations. Existing MMA Softmax extension patterns in `kernels/softmax/softmax.py` and `.cu` can be adapted, but the currently exported functions must be checked before claiming BF16 support.

## Run locally on a GPU host
```bash
python -m benchmarks.gpu_kernel_bench.gkbench.cli validate --config benchmarks/gpu_kernel_bench/configs/h20.json --check-paths
python -m benchmarks.gpu_kernel_bench.gkbench.cli bench --config benchmarks/gpu_kernel_bench/configs/h20.json
```
For RTX 6000D use `configs/6000d.json`. Build/JIT time is separated from Event samples. Benchmark results are written under `results/<profile>/<timestamp>/` as JSON and CSV.

## RunRelay
Copy the matching template from `runrelay/` to MMA root as `.runrelay.h20.json` or `.runrelay.6000d.json`, replace SSH alias and physical GPU UUID, then:
```bash
runrelay --config .runrelay.h20.json files
runrelay --config .runrelay.h20.json doctor
runrelay --config .runrelay.h20.json run preflight
RUNRELAY_OWNER=mma-bench runrelay --config .runrelay.h20.json start bench
runrelay --config .runrelay.h20.json wait <RUN_ID> --timeout 1800
runrelay --config .runrelay.h20.json artifacts list <RUN_ID> --json
```
RunRelay named resources use `gpu:<UUID>` and the same UUID is assigned to `CUDA_VISIBLE_DEVICES`. This lock coordinates RunRelay tasks that share the same resource registry; it does not prevent unrelated processes from using the GPU.

## BF16 Softmax measurement contract
Default shapes: (1,256), (5,512), (4096,1024), (32768,2048). Reference is `torch.softmax(x.float(), dim=-1).to(torch.bfloat16)`. Default tolerances are configurable starting points, not a universal numerical contract.

Logical effective traffic is one BF16 input read plus one BF16 output write:
`logical_bytes = M * N * 2 * 2`
`effective_GB_s = logical_bytes / latency_seconds / 1e9`
This is a logical/effective bandwidth estimate, not measured DRAM traffic. Use Nsight Compute counters for physical memory traffic and cache behavior.

Each round alternates backend order. Each sample uses CUDA Events; CUDA Graph capture/replay is optional and its mode/fallback is recorded. Profiling runs separately and must not be mixed into timing samples. Report raw samples, per-round median, across-round median/MAD, P50/P95 and speedup. No performance numbers are checked into the repository.

## Hardware profiles
- H20: expected CC 9.0, `TORCH_CUDA_ARCH_LIST=9.0`.
- RTX 6000D: user-confirmed Blackwell SM120, expected CC 12.0, `TORCH_CUDA_ARCH_LIST=12.0`.
Actual device identity and toolchain support must be verified on the target host. SM120 needs a CUDA Toolkit, PyTorch build, CuTe DSL/CUTLASS and Nsight Compute version that support it.

## Scope / safety
This PR adds tooling and configuration only. It does not submit remote jobs, access servers, compile kernels, run GPU tests, or claim measured performance. Review the source bindings and SSH/GPU UUIDs before remote execution.
