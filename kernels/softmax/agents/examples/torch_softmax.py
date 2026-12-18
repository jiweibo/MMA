"""Reviewed example candidate: PyTorch native BF16 Softmax baseline."""
import torch


def prepare(x, y, stream_ptr):
    if (
        x.ndim != 2 or x.shape != y.shape
        or x.dtype != torch.bfloat16 or y.dtype != torch.bfloat16
        or not x.is_cuda or x.device != y.device
        or not x.is_contiguous() or not y.is_contiguous()
    ):
        raise ValueError("expected matching contiguous BF16 CUDA tensors")
    native_softmax_out = torch.ops.aten._softmax.out

    def run():
        native_softmax_out(x, -1, False, out=y)

    return run
