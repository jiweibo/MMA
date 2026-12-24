"""Real GPU backends only. Import torch and FlashInfer lazily."""

import inspect
import math

from common.benchmark import prepare_workload, summarize

from .qwen35 import storage

BACKENDS = {
    "mm": "bf16", "mv": "bf16",
    "scaled": "fp8", "scaled_fast": "fp8", "fi_fp8": "fp8",
    "cutlass": "nvfp4", "cudnn": "nvfp4",
}


def unsupported(backend, batch, sm):
    if backend == "mv" and batch != 1:
        return "torch.mv requires batch=1"
    if BACKENDS[backend] == "nvfp4" and sm < (10, 0):
        return "native NVFP4 requires Blackwell"
    if BACKENDS[backend] == "fp8" and sm < (8, 9):
        return "FP8 requires SM89+"
    return None


def fp8(t, x):
    data = x.float()
    scale = data.abs().amax().clamp_min(1e-12) / 448.0
    return (data / scale).clamp(-448, 448).to(t.float8_e4m3fn), scale


def nvfp4(fi, x, options):
    multiplier = (448 * 6) / x.float().abs().amax().clamp_min(1e-12)
    rows, k = x.shape
    if k % 64:
        raise ValueError("NVFP4 requires complete 4-group scale tiles (K % 64 == 0)")
    payload, scales = fi.nvfp4_quantize(
        x, multiplier, sfLayout=fi.SfLayout.layout_128x4, do_shuffle=False,
        sf_vec_size=16, **options,
    )
    # Reject a layout/ABI mismatch before handing pointers to GEMM. Metadata
    # checks only: this code also runs during dynamic CUDA Graph capture.
    _, scale_size = storage(rows, k, "nvfp4")
    if (payload.shape != (rows, k // 2) or payload.element_size() != 1
            or scales.numel() != scale_size or scales.element_size() != 1
            or not payload.is_contiguous() or not scales.is_contiguous()):
        raise ValueError("invalid NVFP4 packed data or 128x4 scale storage")
    return payload, scales.reshape(-1, k // 16), multiplier


def linear_scales(scales, rows, k):
    # Undo the 128x4 scale tile: row = inner + 32 * outer.
    return (scales.reshape(-1, k // 64, 32, 4, 4)
            .permute(0, 3, 2, 1, 4).reshape(-1, k // 16)[:rows])


def unpack(t, data, scales, multiplier):
    """Independent E2M1 decode for the correctness oracle, outside timing."""
    rows, half_k = data.shape
    scales = linear_scales(scales.view(t.uint8), rows, 2 * half_k)
    scales = scales.view(t.float8_e4m3fn).float() / multiplier
    lut = t.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.,
                    -0., -.5, -1., -1.5, -2., -3., -4., -6.], device=data.device, dtype=t.float32)
    # Avoid an int64 index tensor the size of the entire vocabulary matrix.
    result = t.empty((rows, 2 * half_k), device=data.device, dtype=t.float32)
    for start in range(0, rows, 4096):
        sl = slice(start, start + 4096)
        packed = data[sl].view(t.uint8)
        codes = t.stack((packed & 15, packed >> 4), dim=-1).long()
        blocks = lut[codes].reshape(len(packed), -1, 16)
        result[sl] = (blocks * scales[sl, :, None]).flatten(1)
    return result


def build(t, backend, x, w, reference, scope):
    """Return the runnable and FP32 product of the actual GEMM operands."""
    if backend == "mm":
        return lambda: t.mm(x, w.T), reference
    if backend == "mv":
        return lambda: t.mv(w, x[0])[None, :], reference
    dynamic = scope == "dynamic"
    if BACKENDS[backend] == "fp8":
        a, sa = fp8(t, x)
        b, sb = fp8(t, w)
        # Reference uses dequantized operands and FP32 accumulation.
        expected = t.mm(a.float() * sa, (b.float() * sb).T)
        if backend == "fi_fp8":
            from flashinfer import bmm_fp8

        def run():
            act, scale = fp8(t, x) if dynamic else (a, sa)
            if backend == "fi_fp8":
                # One matrix pair. Decode batch is GEMM M, not the BMM count.
                return bmm_fp8(act[None], b.T[None], scale.reshape(1), sb.reshape(1),
                               t.bfloat16, backend="cublas")[0]
            return t._scaled_mm(
                act, b.T, scale_a=scale, scale_b=sb, out_dtype=t.bfloat16,
                use_fast_accum=backend == "scaled_fast",
            )

        return run, expected

    import flashinfer as fi

    # 0.7.0 only has the standard recipe. Disable environment-driven 4over6
    # on newer versions so our 448*6 global scale always matches the recipe.
    params = inspect.signature(fi.nvfp4_quantize).parameters
    options = {"nvfp4_4over6": None} if "nvfp4_4over6" in params else {}
    a, sa, ga = nvfp4(fi, x, options)
    b, sb, gb = nvfp4(fi, w, options)
    expected = t.mm(unpack(t, a, sa, ga), unpack(t, b, sb, gb).T)
    alpha = (ga * gb).reciprocal()

    def run():
        if dynamic:
            act, scale, factor = nvfp4(fi, x, options)
            combined = (factor * gb).reciprocal()
        else:
            act, scale, combined = a, sa, alpha
        return fi.mm_fp4(act, b.T, scale, sb.T, combined, out_dtype=t.bfloat16,
                         block_size=16, use_nvfp4=True, backend=backend)

    return run, expected


def verify(t, out, expected, reference):
    if out.shape != reference.shape or out.dtype != t.bfloat16:
        raise ValueError(f"unexpected output {out.shape} {out.dtype}")
    y = out.float()

    def relative(target):
        return ((y - target).norm() / target.norm().clamp_min(1e-12)).item()

    kernel_error, total_error = relative(expected), relative(reference)
    if not (kernel_error <= 0.01 and total_error <= 0.5):
        raise ValueError(f"relative L2: kernel={kernel_error}, total={total_error}")
    # A single corrupt logit can disappear in a global norm over 248320
    # columns. Permit BF16 rounding and a small row-scaled absolute error.
    rms = expected.square().mean(dim=1, keepdim=True).sqrt()
    tolerance = 0.01 * expected.abs() + 0.02 * rms + 1e-5
    worst = ((y - expected).abs() / tolerance).amax().item()
    if not math.isfinite(worst) or worst > 1:
        raise ValueError(f"kernel elementwise error / tolerance = {worst}")
    return dict(kernel_rel_l2=kernel_error, total_rel_l2=total_error,
                kernel_max_error_ratio=worst, max_abs=(y - reference).abs().max().item())


def measure(t, stream, run, expected, reference, cache, eviction, args):
    for _ in range(args.warmup):
        result = run()
    verify(t, result, expected, reference)
    stream.synchronize()

    # Capture external timestamps *inside* the graph. With host-side markers
    # the short hot primer may finish before Python submits the timed replay,
    # whereas a long cold sweep masks that same launch gap.
    event_args = {"enable_timing": True}
    if args.timing == "graph":
        event_args["external"] = True
    start, stop = [t.cuda.Event(**event_args) for _ in range(2)]

    def sample():
        nonlocal result
        if cache == "cold":
            eviction.add_(1)
        else:
            # Keep the primer live so it cannot alias the checked output.
            primer = run()
        start.record(stream)
        result = run()
        stop.record(stream)
        if cache == "hot":
            del primer

    workload, mode = prepare_workload(
        t, sample, {"timing": args.timing, "launches": 1}, stream
    )
    # Force first graph upload outside the sample set. Verify the actual
    # replay, not a stale warmup buffer. Wait for the whole graph to finish.
    if mode == "cuda_graph":
        result.fill_(float("nan"))
    workload()
    stream.synchronize()
    verify(t, result, expected, reference)
    samples = []
    for _ in range(args.samples):
        workload()
        stream.synchronize()
        us = start.elapsed_time(stop) * 1000
        if not math.isfinite(us) or us <= 0:
            raise ValueError("invalid CUDA event duration")
        samples.append(us)
    errors = verify(t, result, expected, reference)
    return dict(timing=mode, samples_us=samples, **summarize(samples), **errors)
