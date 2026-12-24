"""Single-GPU, one-token-per-sequence text decode. No CUDA dependencies."""

from dataclasses import dataclass

REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
# Qwen/Qwen3.5-0.8B text_config. See README for the projection definitions.
HIDDEN, INTERMEDIATE, VOCAB = 1024, 3584, 248320
LAYERS, FULL, GDN = 24, 6, 18
Q, KV = 8 * 256, 2 * 256
KEY, VALUE, V_HEADS = 16 * 128, 16 * 128, 16
QKV = 2 * KEY + VALUE


@dataclass(frozen=True)
class Projection:
    name: str
    n: int
    k: int
    calls: int


def projections(layout):
    """Group equal shapes within a family. Do not sum both layouts."""
    if layout == "split":
        parts = [
            Projection("mlp_gate_or_up", INTERMEDIATE, HIDDEN, 2 * LAYERS),
            Projection("attn_q_gate", 2 * Q, HIDDEN, FULL),
            Projection("attn_k_or_v", KV, HIDDEN, 2 * FULL),
            Projection("gdn_qkv", QKV, HIDDEN, GDN),
            Projection("gdn_z", VALUE, HIDDEN, GDN),
            Projection("gdn_b_or_a", V_HEADS, HIDDEN, 2 * GDN),
        ]
    elif layout == "fused":
        parts = [
            Projection("mlp_gate_up", 2 * INTERMEDIATE, HIDDEN, LAYERS),
            Projection("attn_qkv_gate", 2 * Q + 2 * KV, HIDDEN, FULL),
            Projection("gdn_qkvz", QKV + VALUE, HIDDEN, GDN),
            Projection("gdn_ba", 2 * V_HEADS, HIDDEN, GDN),
        ]
    else:
        raise ValueError(layout)
    return parts + [
        Projection("mlp_down", HIDDEN, INTERMEDIATE, LAYERS),
        Projection("attn_out", HIDDEN, Q, FULL),
        Projection("gdn_out", HIDDEN, VALUE, GDN),
        Projection("lm_head", VOCAB, HIDDEN, 1),
    ]


def storage(rows, k, dtype):
    """Payload and scale bytes, including the physical 128x4 SF tile padding."""
    if dtype == "bf16":
        return 2 * rows * k, 0
    if dtype == "fp8":
        return rows * k, 4
    if dtype != "nvfp4" or k % 16:
        raise ValueError((dtype, k))
    return rows * (k // 2), ((rows + 127) // 128) * ((k + 63) // 64) * 512


def operand(rows, k, dtype):
    """Payload, useful scale bytes, unused tile padding."""
    data, padded = storage(rows, k, dtype)
    useful = rows * (k // 16) if dtype == "nvfp4" else padded
    return data, useful, padded - useful


def traffic(p, batch, dtype, scope):
    w, sw, pw = operand(p.n, p.k, dtype)
    x, sx, px = operand(batch, p.k, "bf16" if scope == "dynamic" else dtype)
    # One combined alpha in core, or the offline W multiplier in dynamic.
    alpha = 4 if dtype == "nvfp4" else 0
    y = 2 * batch * p.n
    logical = w + sw + x + sx + alpha + y
    return dict(weight_bytes=w, weight_scale_bytes=sw, input_bytes=x,
                input_scale_bytes=sx, alpha_bytes=alpha, output_bytes=y,
                weight_padding_bytes=pw, input_padding_bytes=px,
                logical_bytes=logical, operand_storage_bytes=logical + pw + px)


def state_bytes(batch, context, state_size):
    """Previous KV entries plus append, recurrent state and 3-token conv window."""
    return {
        "kv_bytes": batch * FULL * 2 * KV * 2 * (context + 1),
        "recurrent_bytes": batch * GDN * 2 * V_HEADS * 128 * 128 * state_size,
        "conv_bytes": batch * GDN * 2 * 3 * QKV * 2,
    }


def use_bf16(p, keep_head, keep_ba):
    return ((keep_head and p.name == "lm_head")
            or (keep_ba and p.name in ("gdn_ba", "gdn_b_or_a")))


def estimate(parts, batch, dtype, context, peak_gbs, state_size, keep_head,
             keep_ba=False, peak_tflops=None):
    weights = padding = head = 0
    flops = {}
    for p in parts:
        fmt = "bf16" if use_bf16(p, keep_head, keep_ba) else dtype
        payload, scale, pad = operand(p.n, p.k, fmt)
        size = (payload + scale + (4 if fmt == "nvfp4" else 0)) * p.calls
        weights += size
        padding += pad * p.calls
        flops[fmt] = flops.get(fmt, 0) + 2 * batch * p.n * p.k * p.calls
        if p.name == "lm_head":
            head = size
    state = state_bytes(batch, context, state_size)
    total = weights + sum(state.values())
    result = dict(batch=batch, dtype=dtype, weights_bytes=weights,
                  weights_storage_bytes=weights + padding, linear_flops=flops,
                  head_bytes=head, **state, decode_bytes=total)
    if peak_gbs:
        bandwidth = total / (peak_gbs * 1000)
        floor = bandwidth
        result.update(weights_floor_us=weights / (peak_gbs * 1000),
                      bandwidth_floor_us=bandwidth, bound_kind="bandwidth_only")
        if peak_tflops:
            # Serial projections, possibly mixed precision. Allow full
            # compute/memory overlap. No compute estimate for nonlinears.
            compute = sum(count / (peak_tflops[fmt] * 1e6)
                          for fmt, count in flops.items())
            floor = max(bandwidth, compute)
            result.update(linear_compute_floor_us=compute,
                          bound_kind="bandwidth_and_linear_compute")
        result.update(decode_floor_us=floor, ceiling_tokens_s=batch * 1e6 / floor)
    return result


def comparison(parts, rows, bound, decode_us=None):
    """Compare only complete sets from the same batch/backend/cache/scope."""
    passed = {r["name"]: r for r in rows if r["status"] == "PASS"}
    missing = [p.name for p in parts if p.name not in passed]
    if missing:
        return {"missing": missing}
    costs = {p.name: p.calls * passed[p.name]["median_us"] for p in parts}
    linear = sum(costs.values())
    out = {"linear_sum_us": linear, "by_projection_us": costs}
    if any(r["cache"] != "cold" for r in rows):
        return out
    if "weights_floor_us" in bound:
        out["linear_over_weights_floor"] = linear / bound["weights_floor_us"]
    if decode_us is not None:
        out["observed_step_us"] = decode_us
        out["observed_minus_linear_us"] = decode_us - linear
        if "decode_floor_us" in bound:
            out["observed_over_decode_floor"] = decode_us / bound["decode_floor_us"]
            out["ceiling_fraction"] = bound["decode_floor_us"] / decode_us
            out["below_assumed_floor"] = decode_us < bound["decode_floor_us"]
    return out
