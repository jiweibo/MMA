"""TileLang wrapper. Point MODULE_PATH/FUNCTION at the existing TileLang implementation."""
import importlib.util
from pathlib import Path
_MODULE_PATH = "kernels/softmax/bf16_softmax_tilelang.py"
_FUNCTION = "softmax"
_impl = None
def _load():
    global _impl
    if _impl is None:
        root=Path(__file__).resolve().parents[3]
        path=root/_MODULE_PATH
        spec=importlib.util.spec_from_file_location("mma_bf16_softmax_tilelang",path)
        if spec is None or spec.loader is None: raise ImportError(path)
        module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        _impl=getattr(module,_FUNCTION)
    return _impl
def run(x,out):
    result=_load()(x,out)
    return out if result is None else result
