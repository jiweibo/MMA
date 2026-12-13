"""PyTorch native ATen Softmax baseline.

Uses the native out variant to write into the benchmark's preallocated output
tensor, avoiding an extra output allocation/copy in the timed region.
"""

import torch


def prepare(x, y, stream_ptr):
    if (
        x.ndim != 2 or x.shape != y.shape
        or x.dtype != torch.bfloat16 or y.dtype != torch.bfloat16
        or not x.is_cuda or x.device != y.device
        or not x.is_contiguous() or not y.is_contiguous()
    ):
        raise ValueError("Expected matching contiguous BF16 [M,N] CUDA tensors on one device.")

    # ATen's native CUDA Softmax operator. It dispatches through PyTorch's
    # normal backend implementation and writes directly into the supplied out.
    native_softmax_out = torch.ops.aten._softmax.out

    def run():
        native_softmax_out(x, -1, False, out=y)

    return run
