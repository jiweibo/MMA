# BF16 Softmax Benchmark

这个目录只做一件事：比较同一个 BF16 Softmax 在不同 Kernel 实现上的正确性和性能。

## 目录

```text
kernels/softmax/
  cuda/
    softmax.py          # shared CUDA loader for all variants
    softmax.cu          # vectorized / 4 rows per CTA
    block_per_row.cu    # one CTA per row
  cute/
    softmax.py          # CuTe DSL implementation
  triton/
    softmax.py
  tilelang/
    softmax.py
  torch/
    softmax.py          # native PyTorch ATen baseline
  benchmark.py          # one benchmark entry point for all variants
  benchmark_config.json
  profile.sh            # one named implementation per NCU run
  README.md
```

## Kernel variant naming

The benchmark selects an individual implementation by `backend.variant`:

- `cuda.softmax`: vectorized BF16 CUDA kernel; 1 warp per row, 4 rows per CTA.
- `cuda.block_per_row`: simple one-CTA-per-row CUDA baseline.
- `cute.softmax`: CuTe DSL implementation.
- `triton.softmax`: Triton baseline.
- `tilelang.softmax`: TileLang baseline.
- `torch.softmax`: native PyTorch ATen CUDA Softmax baseline (uses the ATen `out` overload to write into the preallocated output tensor).

CUDA variants share one loader in `cuda/softmax.py`. Add a new `.cu` file, register its source and exported symbols in the `VARIANTS` table, and add `cuda.my_variant` to the config. DSL variants remain one Python file each and export `prepare(x, y, stream_ptr)`.

The existing top-level `kernels/softmax/softmax.cu` on main contains FP32/FP16 bindings rather than the BF16 entry point used by this comparison. It is left untouched. The BF16 vectorized implementation from the prior experiment is kept in `cuda/softmax.cu`; the new block-per-row kernel is an independent baseline, not a measured winner.

## Run

From MMA repository root:

```bash
# Compare configured variants (CUDA variants + CuTe by default)
python kernels/softmax/benchmark.py

# Compare CUDA variants only
python kernels/softmax/benchmark.py --impl cuda.softmax cuda.block_per_row

# Compare any selected variants
python kernels/softmax/benchmark.py --impl cuda.softmax cuda.block_per_row cute.softmax triton.softmax tilelang.softmax torch.softmax

# Compile / JIT selected implementations and launch once
python kernels/softmax/benchmark.py --build-only --impl cuda.softmax cuda.block_per_row

# Correctness only, no timing
python kernels/softmax/benchmark.py --check-only

# Select shapes
python kernels/softmax/benchmark.py --shapes 1x256 4096x1024
```

The implementation list and workload are in `benchmark_config.json`. Framework-specific compilation/JIT stays in each implementation file. Triton and TileLang require their packages to be installed on the target host.

## Comparison methodology

- Input/output: BF16; intermediate computation: FP32.
- Reference: `torch.softmax(x.float(), dim=-1).to(torch.bfloat16)`.
- Small M additionally tests constant and wide-dynamic-range inputs.
- Each round alternates implementation order to reduce order bias.
- `timing=graph` and `timing=eager` are separate experiment modes. Graph capture failure is an error; rerun explicitly with `timing=eager` rather than mixing modes.
- CUDA Events measure each sample; latency is normalized by the number of launches.
- Reports median, MAD, P50, P95, logical effective bandwidth and speedup. When `torch.softmax` is selected, it is the speedup baseline; otherwise the first selected implementation is the baseline.
- Logical traffic assumes one BF16 input read and one BF16 output write: `M * N * 4 bytes`. It is not physical DRAM traffic from NCU.

Shared timing, correctness and statistics helpers are in `common/benchmark.py`. CUDA variants share one compiler/loader in `cuda/softmax.py`; compiled libraries are cached under the ignored repository `build/kernel_cache/softmax/` directory. Results are written to `kernels/softmax/results/<GPU profile>/<timestamp>/results.json` and `samples.csv`.

## Nsight Compute

NCU is separate from regular timing and profiles one named implementation (including the native PyTorch baseline):

```bash
bash kernels/softmax/profile.sh cuda.softmax 4096x1024
bash kernels/softmax/profile.sh cuda.block_per_row 4096x1024
bash kernels/softmax/profile.sh cute.softmax 4096x1024
bash kernels/softmax/profile.sh torch.softmax 4096x1024
```

The script warms up/compiles the selected implementation, then exposes one launch to NCU. NCU replay time is not included in benchmark latency.

## GPU / RunRelay

Shared remote configuration lives in `scripts/runrelay/`:

- `h20.json`: H20 / SM90.
- `6000d.json`: RTX 6000D / Blackwell SM120.
- `run.sh`: preflight, benchmark and NCU entry point.

From the MMA repository root:

```bash
bash scripts/runrelay/prepare.sh h20
# Edit .runrelay.h20.json: SSH alias and physical GPU UUID
runrelay --config .runrelay.h20.json doctor
runrelay --config .runrelay.h20.json run preflight
runrelay --config .runrelay.h20.json run build
runrelay --config .runrelay.h20.json run check
RUNRELAY_OWNER=softmax-bench runrelay --config .runrelay.h20.json start bench
```

For 6000D use `bash scripts/runrelay/prepare.sh 6000d`. RunRelay only handles remote execution, GPU UUID locking and artifact collection. Kernel timing remains in `benchmark.py`.

SM120 requires a CUDA Toolkit, PyTorch, CuTe DSL, Triton, TileLang and Nsight Compute version that supports the target GPU. The native PyTorch baseline depends on the CUDA kernels included in the installed PyTorch build. The profile does not imply actual compatibility testing.

## Validation boundary

Build-only and check-only modes are available for debugging. Result JSON records source SHA256 hashes, Git commit and toolchain versions. No GPU compilation, correctness run, NCU capture or performance result is claimed by this PR. H20 and RTX 6000D measurements must be collected on the actual devices.
