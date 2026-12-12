import importlib.util
import os
import time
from pathlib import Path

class Backend:
    def __init__(self, name, fn, style, module, load_ms):
        self.name, self.fn, self.style, self.module, self.load_ms = name, fn, style, module, load_ms
    def __call__(self, x, out):
        if self.style == "return":
            return self.fn(x)
        result = self.fn(x, out)
        return out if result is None else result

def load_backend(name, cfg, repo_root, cuda_arch):
    start = time.perf_counter()
    if name == "cuda_cpp":
        os.environ["TORCH_CUDA_ARCH_LIST"] = str(cuda_arch)
        from torch.utils.cpp_extension import load
        sources = [str((repo_root / p).resolve()) for p in cfg["sources"]]
        missing = [p for p in sources if not Path(p).is_file()]
        if missing:
            raise FileNotFoundError("missing CUDA source(s): " + ", ".join(missing))
        module = load(name=cfg["module_name"], sources=sources,
                      extra_cuda_cflags=cfg.get("extra_cuda_cflags", ["-O3", "-lineinfo"]),
                      extra_cflags=cfg.get("extra_cflags", ["-O3", "-std=c++17"]),
                      build_directory=str((repo_root / cfg.get("build_directory", "build/gkbench")).resolve()),
                      verbose=cfg.get("verbose", False))
    else:
        path = (repo_root / cfg["module_path"]).resolve()
        spec = importlib.util.spec_from_file_location("gkbench_cute_backend", path)
        if not spec or not spec.loader:
            raise ImportError(f"cannot import CuTe DSL module: {path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    fn = getattr(module, cfg["function"])
    return Backend(name, fn, cfg.get("call_style", "inplace"), module,
                   (time.perf_counter() - start) * 1000)
