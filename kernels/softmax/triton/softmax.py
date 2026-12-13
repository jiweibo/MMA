"""Simple Triton BF16 row-wise Softmax baseline."""

import torch
import triton
import triton.language as tl


@triton.jit
def _softmax_kernel(X, Y, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    values = tl.load(X + row * N + col, col < N, other=-float("inf")).to(tl.float32)
    row_max = tl.max(values, axis=0)
    numerators = tl.exp(values - row_max)
    denominator = tl.sum(numerators, axis=0)
    result = numerators / denominator
    tl.store(Y + row * N + col, result, col < N)


def prepare(x, y, stream_ptr):
    if x.dtype != torch.bfloat16 or y.dtype != torch.bfloat16:
        raise ValueError("Triton Softmax expects BF16 input and output.")
    if x.ndim != 2 or x.shape != y.shape or not x.is_contiguous() or not y.is_contiguous():
        raise ValueError("Expected matching contiguous [M,N] tensors.")
    rows, columns = x.shape
    block = triton.next_power_of_2(columns)

    def run():
        _softmax_kernel[(rows,)](x, y, columns, block, num_warps=4)

    return run
