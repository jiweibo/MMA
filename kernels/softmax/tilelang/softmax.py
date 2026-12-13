"""Simple TileLang BF16 row-wise Softmax baseline."""

import torch
import tilelang
import tilelang.language as T


@tilelang.jit
def _softmax_kernel(X, Y, N: int):
    M = T.dynamic("M")
    X: T.Tensor((M, N), T.bfloat16)
    Y: T.Tensor((M, N), T.bfloat16)

    with T.Kernel(M, threads=128) as row:
        values = T.alloc_fragment((N,), T.float32)
        row_max = T.alloc_fragment((1,), T.float32)
        row_sum = T.alloc_fragment((1,), T.float32)

        for col in T.Parallel(N):
            values[col] = T.cast(X[row, col], T.float32)

        T.reduce_max(values, row_max, dim=0)

        for col in T.Parallel(N):
            values[col] = T.exp(values[col] - row_max[0])

        T.reduce_sum(values, row_sum, dim=0)

        for col in T.Parallel(N):
            Y[row, col] = T.cast(values[col] / row_sum[0], T.bfloat16)


def prepare(x, y, stream_ptr):
    if x.dtype != torch.bfloat16 or y.dtype != torch.bfloat16:
        raise ValueError("TileLang Softmax expects BF16 input and output.")
    if x.ndim != 2 or x.shape != y.shape or not x.is_contiguous() or not y.is_contiguous():
        raise ValueError("Expected matching contiguous [M,N] tensors.")
    columns = int(x.shape[1])

    def run():
        _softmax_kernel(x, y, columns)

    return run
