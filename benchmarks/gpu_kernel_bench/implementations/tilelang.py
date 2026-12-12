"""TileLang implementation adapter. Replace module/function with the existing kernel."""
from importlib import import_module
_MODULE = "kernels.softmax.bf16_softmax_tilelang"
_FUNCTION = "softmax"
_impl = None
def run(x,out):
    global _impl
    if _impl is None: _impl=getattr(import_module(_MODULE),_FUNCTION)
    result=_impl(x,out)
    return out if result is None else result
