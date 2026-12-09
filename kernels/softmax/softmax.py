import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

torch.set_grad_enabled(False)

LINE = "-" * 100


def load_lib():
    """Compile (if needed) and load the CUDA kernels as a python module."""
    src = Path(__file__).resolve().parent / "softmax.cu"
    return load(
        name="softmax_lib",
        sources=[str(src)],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
        extra_cflags=["-std=c++17"],
    )


@dataclass(frozen=True)
class Kernel:
    """A kernel to benchmark. It is skipped when H > max_h (e.g. scalar kernels on wide rows)."""

    name: str  # attribute name on the loaded extension module
    tag: str  # label printed in the benchmark output
    max_h: int | None = None

    def enabled(self, h: int) -> bool:
        return self.max_h is None or h <= self.max_h


F32_KERNELS = [
    Kernel("softmax_f32_per_token", "f32(per)", max_h=1024),
    Kernel("softmax_f32x4_per_token", "f32x4(per)", max_h=4096),
    Kernel("safe_softmax_f32_per_token", "f32(safe)", max_h=1024),
    Kernel("safe_softmax_f32x4_per_token", "f32x4(safe)", max_h=4096),
    Kernel("safe_softmax_f32x4_warp_per_token", "f32x4warp(safe)", max_h=1024),
    Kernel("online_safe_softmax_f32_per_token", "f32(safe+online)", max_h=1024),
    Kernel(
        "online_safe_softmax_f32x4_pack_per_token", "f32x4(safe+online)", max_h=4096
    ),
]

F16_KERNELS = [
    Kernel("safe_softmax_f16_f32_per_token", "f16f32(safe)", max_h=1024),
    Kernel("safe_softmax_f16x2_f32_per_token", "f16x2f32(safe)", max_h=2048),
    Kernel("safe_softmax_f16x8_pack_f32_per_token", "f16x8packf32(safe)"),
]

# (S, H) problem sizes
SHAPES = [
    (4096, 256),
    (4096, 512),
    (4096, 1024),
    (4096, 2048),
    (4096, 4096),
    (4096, 8192),
    (8192, 8192),
]


def run_benchmark(
    perf_func: Callable,
    x: torch.Tensor,
    tag: str,
    out: torch.Tensor | None = None,
    warmup: int = 10,
    iters: int = 10,
    show_all: bool = False,
):
    """Time `perf_func` and print mean latency and effective bandwidth.

    `perf_func(x, out)` is called when `out` is given, otherwise `perf_func(x)`
    is called and its return value is used as the output.
    """

    def step():
        return perf_func(x) if out is None else perf_func(x, out)

    if out is not None:
        out.fill_(0)

    result = out
    for _ in range(warmup):
        result = step()
    torch.cuda.synchronize()

    start = time.perf_counter()
    for _ in range(iters):
        result = step()
    torch.cuda.synchronize()
    mean_time = (time.perf_counter() - start) * 1000 / iters  # ms

    if out is None:
        out = result

    out_val = [f"{round(v, 8):<12}" for v in out.flatten()[:3].tolist()]
    # Effective bandwidth: one read of x plus one write of out (ideal traffic).
    total_bytes = x.numel() * x.element_size() + out.numel() * out.element_size()
    bandwidth = total_bytes / (mean_time * 1e-3) / 1e9  # GB/s
    print(
        f"{f'out_{tag}':>24}: {out_val}, time:{mean_time:.8f}ms, "
        f"bandwidth:{bandwidth:.2f}GB/s"
    )
    if show_all:
        print(out)
    return out, mean_time


def bench_group(
    lib,
    kernels: list,
    x: torch.Tensor,
    out: torch.Tensor,
    torch_tag: str,
    **kwargs,
):
    """Benchmark the custom kernels valid for x's row width, then torch.softmax as reference."""
    h = x.shape[1]
    for k in kernels:
        if k.enabled(h):
            print(f"run {k.name}")
            run_benchmark(getattr(lib, k.name), x, k.tag, out, **kwargs)
    run_benchmark(partial(torch.softmax, dim=1, out=out), x, torch_tag, **kwargs)


def bench_shape(lib, s: int, h: int, **kwargs):
    """Benchmark f32 and f16 per-token softmax kernels on an (s, h) input."""
    print(LINE)
    print(" " * 45 + f"S={s}, H={h}")
    print(LINE)

    x = torch.randn((s, h), device="cuda", dtype=torch.float32)
    # f32 kernels are skipped for very wide rows; only benchmark f32 when one applies.
    if any(k.enabled(h) for k in F32_KERNELS):
        bench_group(lib, F32_KERNELS, x, torch.empty_like(x), "f32_th(per)", **kwargs)
        print(LINE)

    x_f16 = x.half()
    bench_group(
        lib, F16_KERNELS, x_f16, torch.empty_like(x_f16), "f16_th(per)", **kwargs
    )
    print(LINE)


def main():
    lib = load_lib()
    for s, h in SHAPES:
        bench_shape(lib, s, h)


if __name__ == "__main__":
    main()
