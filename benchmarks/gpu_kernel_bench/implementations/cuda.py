"""CUDA C++ extension wrapper; kernel source remains in the operator library."""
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
        build=root/"build/gpu_kernel_bench/cuda"; build.mkdir(parents=True,exist_ok=True)
        _ext=load(name="mma_bf16_softmax_cuda",sources=[str(root/_SOURCE)],
                  extra_cuda_cflags=["-O3","-lineinfo"],extra_cflags=["-O3","-std=c++17"],
                  build_directory=str(build))
    return _ext
def run(x,out):
    result=getattr(_load(),_FUNCTION)(x,out)
    return out if result is None else result
