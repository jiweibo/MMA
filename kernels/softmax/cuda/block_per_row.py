"""Simple one-CTA-per-row CUDA Softmax baseline."""

import ctypes
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import torch

SUPPORTED_COLUMNS = (256, 512, 1024, 2048)
_LIBRARY = None


def _load_library():
    global _LIBRARY
    if _LIBRARY is not None:
        return _LIBRARY
    nvcc = shutil.which(os.environ.get("NVCC", "nvcc"))
    if nvcc is None:
        raise RuntimeError("nvcc not found")
    arch = os.environ.get("TORCH_CUDA_ARCH_LIST")
    if not arch:
        major, minor = torch.cuda.get_device_capability()
        arch = f"{major}.{minor}"
    arch = "sm_" + arch.split(";")[0].replace(".", "").replace("+PTX", "")
    source = Path(__file__).with_suffix(".cu")
    version = subprocess.check_output([nvcc, "--version"], text=True)
    flags = ("-std=c++17", "-O3", "--shared", "-Xcompiler=-fPIC",
             "--cudart=static", "-lineinfo", f"-arch={arch}")
    key = hashlib.sha256(source.read_bytes() + repr((version, flags)).encode()).hexdigest()[:16]
    build = source.parent / ".build"
    build.mkdir(exist_ok=True)
    library_path = build / f"block_per_row_{arch}_{key}.so"
    if not library_path.exists():
        with tempfile.TemporaryDirectory(dir=build) as temp:
            target = Path(temp) / library_path.name
            subprocess.run([nvcc, *flags, str(source), "-o", str(target)], check=True)
            target.replace(library_path)
    lib = ctypes.CDLL(str(library_path))
    lib.bf16_softmax_block_per_row.argtypes = (
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    )
    lib.bf16_softmax_block_per_row.restype = ctypes.c_int
    lib.bf16_softmax_block_per_row_error.argtypes = (ctypes.c_int,)
    lib.bf16_softmax_block_per_row_error.restype = ctypes.c_char_p
    _LIBRARY = lib
    return lib


def prepare(x, y, stream_ptr):
    if (x.ndim != 2 or x.shape != y.shape or x.dtype != torch.bfloat16
            or y.dtype != torch.bfloat16 or not x.is_cuda or x.device != y.device
            or not x.is_contiguous() or not y.is_contiguous()):
        raise ValueError("Expected matching contiguous BF16 [M,N] CUDA tensors.")
    rows, columns = map(int, x.shape)
    if columns not in SUPPORTED_COLUMNS:
        raise ValueError(f"N must be in {SUPPORTED_COLUMNS}")
    lib = _load_library()
    src, dst = x.data_ptr(), y.data_ptr()

    def run():
        status = lib.bf16_softmax_block_per_row(src, dst, rows, columns, stream_ptr)
        if status:
            message = lib.bf16_softmax_block_per_row_error(status).decode(errors="replace")
            raise RuntimeError(f"CUDA launch failed ({status}): {message}")

    return run
