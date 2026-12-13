"""BF16 Softmax CUDA C++ implementation.

The CUDA kernel is kept in this file so one implementation stays self-contained.
"""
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

CUDA_SOURCE = (Path(__file__).with_suffix(".cu")).read_text(encoding="utf-8")

def _architecture():
    arch = os.environ.get("TORCH_CUDA_ARCH_LIST")
    if not arch:
        major, minor = torch.cuda.get_device_capability()
        arch = f"{major}.{minor}"
    arch = arch.split(";")[0].replace(".", "").replace("+PTX", "")
    return f"sm_{arch}"

def _load_library():
    global _LIBRARY
    if _LIBRARY is not None:
        return _LIBRARY
    nvcc = shutil.which(os.environ.get("NVCC", "nvcc"))
    if nvcc is None:
        raise RuntimeError("nvcc not found; install a CUDA Toolkit matching the target GPU.")
    architecture = _architecture()
    version_text = subprocess.check_output([nvcc, "--version"], text=True)
    flags = ("-std=c++17", "-O3", "--shared", "-Xcompiler=-fPIC",
             "--cudart=static", "-fmad=false", "-lineinfo", f"-arch={architecture}")
    key = hashlib.sha256(
        CUDA_SOURCE.encode() + repr((nvcc, version_text, flags)).encode()
    ).hexdigest()[:16]
    build_dir = Path(__file__).resolve().parent / ".build"
    build_dir.mkdir(exist_ok=True)
    source = build_dir / f"softmax_{architecture}_{key}.cu"
    library_path = build_dir / f"softmax_{architecture}_{key}.so"
    if not library_path.is_file():
        source.write_text(CUDA_SOURCE)
        with tempfile.TemporaryDirectory(dir=build_dir) as work:
            temporary = Path(work) / library_path.name
            subprocess.run([nvcc, *flags, str(source), "-o", str(temporary)], check=True)
            temporary.replace(library_path)
    library = ctypes.CDLL(str(library_path))
    library.bf16_softmax_cuda.argtypes = (
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    )
    library.bf16_softmax_cuda.restype = ctypes.c_int
    library.bf16_softmax_cuda_error.argtypes = (ctypes.c_int,)
    library.bf16_softmax_cuda_error.restype = ctypes.c_char_p
    _LIBRARY = library
    return library

def prepare(x, y, stream_ptr):
    if (x.ndim != 2 or x.shape != y.shape or x.dtype != torch.bfloat16
            or y.dtype != torch.bfloat16 or not x.is_cuda or x.device != y.device
            or not x.is_contiguous() or not y.is_contiguous()):
        raise ValueError("Expected matching contiguous BF16 [M,N] CUDA tensors.")
    rows, columns = map(int, x.shape)
    if columns not in SUPPORTED_COLUMNS or not 1 <= x.numel() <= 2**31 - 1:
        raise ValueError(f"N must be in {SUPPORTED_COLUMNS}; M*N must fit int32.")
    src, dst = x.data_ptr(), y.data_ptr()
    if src % 16 or dst % 16 or abs(src - dst) < 2 * x.numel():
        raise ValueError("Input/output must be 16-byte aligned and non-overlapping.")
    library = _load_library()
    def run():
        status = library.bf16_softmax_cuda(src, dst, rows, columns, stream_ptr)
        if status:
            message = library.bf16_softmax_cuda_error(status).decode(errors="replace")
            raise RuntimeError(f"CUDA Softmax launch failed ({status}): {message}")
    return run
