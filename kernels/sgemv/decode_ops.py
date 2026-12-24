"""Real GPU backends only. Import torch and FlashInfer lazily."""

from common.benchmark import prepare_workload, summarize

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


def nvfp4(fi, x):
    multiplier = (448 * 6) / x.float().abs().amax().clamp_min(1e-12)
    payload, scales = fi.nvfp4_quantize(
        x, multiplier, sfLayout=fi.SfLayout.layout_128x4, do_shuffle=False
    )
    return payload, scales, multiplier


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
                    -0., -.5, -1., -1.5, -2., -3., -4., -6.], device=data.device)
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
        expected = t.mm(a.float(), b.float().T) * (sa * sb)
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

    a, sa, ga = nvfp4(fi, x)
    b, sb, gb = nvfp4(fi, w)
    expected = t.mm(unpack(t, a, sa, ga), unpack(t, b, sb, gb).T)
    alpha = (ga * gb).reciprocal()

    def run():
        if dynamic:
            act, scale, factor = nvfp4(fi, x)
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
    return dict(kernel_rel_l2=kernel_error, total_rel_l2=total_error,
                max_abs=(y - reference).abs().max().item())


def measure(t, stream, run, expected, reference, cache, eviction, args):
    # Keep the captured output alive so we can also check the actual replay.
    result = None

    def launch():
        nonlocal result
        result = run()

    for _ in range(args.warmup):
        launch()
    verify(t, result, expected, reference)
    stream.synchronize()
    workload, mode = prepare_workload(
        t, launch, {"timing": args.timing, "launches": 1}, stream
    )
    workload()
    stream.synchronize()
    start, stop = [t.cuda.Event(enable_timing=True) for _ in range(2)]
    start.record(stream)
    stop.record(stream)
    stop.synchronize()
    samples = []
    for _ in range(args.samples):
        if cache == "cold":
            eviction.add_(1)
        else:
            workload()
        start.record(stream)
        workload()
        stop.record(stream)
        stop.synchronize()
        samples.append(start.elapsed_time(stop) * 1000)
    errors = verify(t, result, expected, reference)
    if min(samples) <= 0:
        raise ValueError("invalid CUDA event duration")
    return dict(timing=mode, samples_us=samples, **summarize(samples), **errors)
