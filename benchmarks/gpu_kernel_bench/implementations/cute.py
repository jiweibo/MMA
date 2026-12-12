"""CuTe DSL implementation adapter.

Import the existing CuTe DSL implementation and expose run(x, out).
Do not duplicate the kernel here.
"""
from importlib import import_module
_MODULE = "kernels.softmax.bf16_softmax_cute"
_FUNCTION = "softmax"
_impl = None
def run(x,out):
    global _impl
    if _impl is None: _impl=getattr(import_module(_MODULE),_FUNCTION)
    result=_impl(x,out)
    return out if result is None else result
