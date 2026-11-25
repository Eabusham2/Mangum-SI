"""Optional one-reader batch for Standard's existing CPU token labels.

The original source still owns the byte spans, validation, and admissions.
Neither this helper nor its native leaf retains tokens or changes the hashes.
"""
from functools import partial
import gc
import hashlib
import platform
import sys
from types import BuiltinFunctionType, FunctionType

import torch
from torch import _ops
from torch.utils import _python_dispatch

from .acceleration import acceleration_enabled
from . import jsonl_span_runtime as _observer
from .standard_regional_tensor_read import CHUNK_BYTES, StandardRegionalTensorReader, _ReadOnly, _binding
from .trusted_backend_extensions import ordinary_native_observers_qualified


def _load():
    if (sys.platform != "darwin" or sys.implementation.name != "cpython"
            or sys.version_info[:3] != (3, 11, 9) or sys.byteorder != "little"
            or torch.__version__ != "2.10.0" or torch.version.git_version != "449b1768410104d3ed79d3bcfe4ba1d65c7f22c0"
            or platform.machine() != "arm64" or platform.mac_ver()[0] != "26.3"):
        return None
    try:
        from . import _standard_column_batch
    except (ImportError, OSError):
        return None
    from .execution_compatibility import _darwin_hardware_value
    call = getattr(_standard_column_batch, "labels", None)
    abi = getattr(_standard_column_batch, "ABI", None)
    if (type(abi) is int and abi == 1 and type(call) is BuiltinFunctionType and call.__self__ is _standard_column_batch
            and type(_SHA) is BuiltinFunctionType and _SHA.__module__ == "_hashlib" and _SHA.__name__ == "openssl_sha256"
            and _darwin_hardware_value("machdep.cpu.brand_string") == "Apple M1"):
        return call
    return None


_TENSOR, _SHA, _MEMORYVIEW = torch.Tensor, hashlib.sha256, memoryview
_GC = gc.isenabled, gc.get_count, gc.get_threshold, gc.callbacks
_gc_enabled, _gc_count, _gc_limit = map(partial, _GC[:3])
_STACK = _python_dispatch._get_current_dispatch_mode_stack
_PRE = _ops._len_torch_dispatch_stack_pre_dispatch
_PRE_TLS, _PRE_KEY = torch._C._dispatch_tls_is_dispatch_key_included, torch._C.DispatchKey.PreDispatch
_FUNCTION_STACK = torch._C._len_torch_function_stack
_TRANSFORMS = torch._C._are_functorch_transforms_active
_PROFILER = torch.autograd._profiler_enabled
_DUMP = torch._C._dispatch_dump_table
_READ_ONLY = _ReadOnly.__torch_dispatch__
_METHODS = tuple((name, getattr(_TENSOR, name)) for name in (
    "detach", "as_strided", "view", "__getitem__", "numpy", "untyped_storage", "is_shared"))
_READER = tuple((name, getattr(StandardRegionalTensorReader, name))
    for name in ("column_digests", "_raw_storage", "_fragment_bytes"))
_CODES = tuple((fn, code, id(code), default, None if default is None else id(default),
    keyword, None if keyword is None else id(keyword)) for fn in (_STACK, _PRE, _READ_ONLY, _binding,
        *(fn for _, fn in _READER), *(fn for _, fn in _METHODS if type(fn) is FunctionType))
    for code, default, keyword in ((fn.__code__, fn.__defaults__, fn.__kwdefaults__),))
_MODE_FIELDS = frozenset(("storages", "old_dispatch_mode_flags", "old_non_infra_dispatch_mode_flags",
    "old_without_ignore_compile_internals_dispatch_mode_flags"))
_ROWS = (
    ("aten::as_strided", "RegisterCPU_0.cpp:1823 [kernel]", "ADInplaceOrViewType_0.cpp:5013 [kernel]",
        "VariableType_0.cpp:18396 [autograd kernel]"),
    ("aten::slice.Tensor", "RegisterCompositeExplicitAutograd_0.cpp:10288 [default backend kernel]",
        "ADInplaceOrViewType_0.cpp:5013 [kernel]", "VariableType_4.cpp:19698 [autograd kernel]"),
    ("aten::view.dtype", "RegisterCompositeExplicitAutograd_0.cpp:15014 [default backend kernel]",
        "ADInplaceOrViewType_1.cpp:5417 [kernel]", "VariableType_3.cpp:19895 [autograd kernel]"),
    ("aten::detach", "RegisterCompositeExplicitAutograd_0.cpp:10242 [default backend kernel]",
        "VariableTypeManual.cpp:535 [kernel]", "VariableTypeManual.cpp:350 [autograd kernel]"),
)
_KEYS = ("CPU:", "BackendSelect:", "ADInplaceOrView:", "AutogradCPU:")
_BACKEND = "BackendSelectFallbackKernel.cpp:3 [backend fallback]"
_LABELS = _load()
ENABLED = _LABELS is not None


def _quiet():
    # The original per-column SHA objects and ASCII strings are not tracked
    # by CPython GC; each short-lived slice retires before the next one.
    # Do not cross a live collection frontier with the changed object mix.
    return (sys.getprofile is _observer.PROFILE and sys.gettrace is _observer.TRACE
        and _observer.profile() is None and _observer.trace() is None
        and gc.callbacks is _GC[3] and not _GC[3]
        and gc.isenabled is _GC[0] and gc.get_count is _GC[1] and gc.get_threshold is _GC[2]
        and (not _gc_enabled() or _gc_count()[0] + 96 < _gc_limit()[0]))


def _eligible(reader, value, expected, header):
    _, storage_id, byte_count, device, dtype, shape, strides, offset, _ = expected
    if (type(reader) is not StandardRegionalTensorReader or type(value) is not _TENSOR
            or device != "cpu" or dtype != "torch.int64" or len(shape) != 2 or shape[0] != 1
            or strides[1] != 1 or not 4096 <= shape[1] <= 16384 or not 0 <= offset * 8 <= byte_count - shape[1] * 8
            or header != b"((1,), 'torch.int64')" or not _observer.configured()
            or not ordinary_native_observers_qualified() or not _quiet() or _PROFILER()
            or torch.Tensor is not _TENSOR or torch.autograd._profiler_enabled is not _PROFILER
            or hashlib.sha256 is not _SHA or memoryview is not _MEMORYVIEW or type(_LABELS) is not BuiltinFunctionType
            or _DUMP is not torch._C._dispatch_dump_table or _ReadOnly.__torch_dispatch__ is not _READ_ONLY
            or _STACK is not _python_dispatch._get_current_dispatch_mode_stack
            or _PRE is not _ops._len_torch_dispatch_stack_pre_dispatch
            or _FUNCTION_STACK is not torch._C._len_torch_function_stack
            or _TRANSFORMS is not torch._C._are_functorch_transforms_active
            or _PRE_TLS is not torch._C._dispatch_tls_is_dispatch_key_included or _PRE_TLS(_PRE_KEY) or _PRE() != 0
            or _FUNCTION_STACK() != 0 or _TRANSFORMS()
            or any(getattr(_TENSOR, name) is not fn for name, fn in _METHODS)
            or any(name in vars(reader) or getattr(StandardRegionalTensorReader, name) is not fn for name, fn in _READER)):
        return False
    if not all(_observer.matches(fn, address) and _observer.matches_defaults(fn, positional)
            and _observer.matches_kwdefaults(fn, keywords) for fn, _code, address, _default, positional, _keyword, keywords in _CODES):
        return False
    modes = _STACK()
    if not (1 <= len(modes) <= 2 and all(type(mode) is _ReadOnly and vars(mode).keys() <= _MODE_FIELDS
            and type(mode.storages) is frozenset and storage_id in mode.storages for mode in modes)):
        return False
    for operator, cpu, view, grad in _ROWS:
        ending = tuple(line.rsplit("/", 1)[-1] for line in _DUMP(operator).splitlines() if line.startswith(_KEYS))
        if ending != (cpu, _BACKEND, view, grad):
            return False
    return not value.is_shared() and _quiet() and _observer.profile() is None and _observer.trace() is None


def maybe_labels(reader, value, expected, header):
    if not acceleration_enabled() or not _eligible(reader, value, expected, header):
        return None
    extent, start = expected[5][1] * 8, expected[7] * 8
    storage = reader._raw_storage(value)
    results = []
    for offset in range(0, extent, CHUNK_BYTES):
        count = min(CHUNK_BYTES, extent - offset)
        physical = _MEMORYVIEW(reader._fragment_bytes(value, storage, start + offset, count).numpy())
        results.extend(_LABELS(physical))
    if _binding(value) != expected:
        raise ValueError("Standard token columns changed during validation")
    return tuple(results)


from .exact_prefix_reuse import register_native_pure_helpers as _register_pure_helpers
_register_pure_helpers(globals())
