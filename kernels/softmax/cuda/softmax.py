"""CUDA Softmax variants with one shared NVCC loader.

Add a new variant by adding a .cu file and registering its exported symbol below.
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
CUDA_DIR = Path(__file__).resolve().parent
REPO_ROOT = CUDA_DIR.parents[2]
BUILD_ROOT = REPO_ROOT / "build" / "kernel_cache" / "softmax"
VARIANTS = {
    "softmax": ("softmax.cu", "bf16_softmax_cuda"),
    "block_per_row": ("block_per_row.cu", "bf16_softmax_block_per_row"),
}
_LIBRARIES = {}


def _architecture():
    arch = os.environ.get("TORCH_CUDA_ARCH_LIST")
    if not arch:
        major, minor = torch.cuda.get_device_capability()
        arch = f"{major}.{minor}"
    return "sm_" + arch.split(";")[0].replace(".", "").replace("+PTX", "")


def _compile(variant):
    if variant not in VARIANTS:
        raise ValueError(f"Unknown CUDA Softmax variant {variant!r}; available: {', '.join(VARIANTS)}")
    if variant in _LIBRARIES:
        return _LIBRARIES[variant]

    source_name, symbol = VARIANTS[variant]
    source = CUDA_DIR / source_name
    if not source.is_file():
        raise FileNotFoundError(f"CUDA source not found for cuda.{variant}: {source}")

    nvcc = shutil.which(os.environ.get("NVCC", "nvcc"))
    if nvcc is None:
        raise RuntimeError("nvcc not found. Check CUDA Toolkit installation and PATH.")
    architecture = _architecture()
    version = subprocess.check_output([nvcc, "--version"], text=True)
    flags = ("-std=c++17", "-O3", "--shared", "-Xcompiler=-fPIC",
             "-lineinfo", f"-arch={architecture}")
    digest = hashlib.sha256(source.read_bytes() + repr((version, flags)).encode()).hexdigest()[:16]
    build_dir = BUILD_ROOT / architecture
    build_dir.mkdir(parents=True, exist_ok=True)
    library_path = build_dir / f"{variant}_{digest}.so"

    if not library_path.is_file():
        with tempfile.TemporaryDirectory(dir=build_dir) as temporary_dir:
            temporary_library = Path(temporary_dir) / library_path.name
            command = [nvcc, *flags, str(source), "-o", str(temporary_library)]
            try:
                subprocess.run(command, check=True, text=True, capture_output=True)
            except subprocess.CalledProcessError as exc:
                raise RuntimeError(
                    f"NVCC compilation failed for cuda.{variant}.\n"
                    f"Command: {' '.join(command)}\n"
                    f"stdout:\n{exc.stdout}\nstderr:\n{exc.stderr}"
                ) from exc
            temporary_library.replace(library_path)

    try:
        library = ctypes.CDLL(str(library_path))
    except OSError as exc:
        raise RuntimeError(f"Unable to load compiled CUDA library {library_path}: {exc}") from exc

    launch = getattr(library, symbol)
    launch.argtypes = (
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    )
    launch.restype = ctypes.c_int
    error_string = getattr(library, f"{symbol}_error")
    error_string.argtypes = (ctypes.c_int,)
    error_string.restype = ctypes.c_char_p
    _LIBRARIES[variant] = (launch, error_string)
    return _LIBRARIES[variant]


def prepare(x, y, stream_ptr, variant="softmax"):
    if (x.ndim != 2 or x.shape != y.shape or x.dtype != torch.bfloat16
            or y.dtype != torch.bfloat16 or not x.is_cuda or x.device != y.device
            or not x.is_contiguous() or not y.is_contiguous()):
        raise ValueError("Expected matching contiguous BF16 [M,N] CUDA tensors on one device.")
    rows, columns = map(int, x.shape)
    if columns not in SUPPORTED_COLUMNS or not 1 <= x.numel() <= 2**31 - 1:
        raise ValueError(f"N must be in {SUPPORTED_COLUMNS}; M*N must fit positive int32.")
    if variant == "softmax":
        if x.data_ptr() % 16 or y.data_ptr() % 16:
            raise ValueError("cuda.softmax requires 16-byte aligned input and output.")
        if abs(x.data_ptr() - y.data_ptr()) < 2 * x.numel():
            raise ValueError("cuda.softmax does not support overlapping input/output.")
    launch, error_string = _compile(variant)
    input_ptr, output_ptr = x.data_ptr(), y.data_ptr()

    def run():
        status = launch(input_ptr, output_ptr, rows, columns, stream_ptr)
        if status:
            message = error_string(status).decode(errors="replace")
            raise RuntimeError(
                f"cuda.{variant} launch failed: CUDA error {status}: {message}; "
                f"shape=({rows}, {columns}), device={x.device}"
            )

    return run
