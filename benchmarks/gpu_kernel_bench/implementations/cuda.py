"""CUDA C++ implementation adapter.

Point SOURCE and FUNCTION at the operator's existing BF16 CUDA extension.
The kernel itself stays in the operator library; this file only builds/calls it.
"""
from pathlib import Path
import torch
from torch.utils.cpp_extension import load
_SOURCE = "kernels/softmax/replace_with_existing_bf16_softmax.cu"
_FUNCTION = "bf16_softmax"
_ext = None
def _load():
    global _ext
    if _ext is None:
        root=Path(__file__).resolve().parents[3]
        _ext=load(name="mma_bf16_softmax_cuda",sources=[str(root/_SOURCE)],
                  extra_cuda_cflags=["-O3","-lineinfo"],extra_cflags=["-O3","-std=c++17"],
                  build_directory=str(root/"build/gpu_kernel_bench/cuda"))
    return _ext
def run(x,out):
    fn=getattr(_load(),_FUNCTION)
    result=fn(x,out)
    return out if result is None else result
