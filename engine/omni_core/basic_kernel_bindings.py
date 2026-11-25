"""Immutable stdlib ctypes call bindings, NOT a Source/owner/model grant.

Capture only immediately after an existing verified Basic loader returns.
Existing kernel custody owns this record and its library/function lifetime;
there is no global library-key registry, loader, build or capability protocol.
Resource callbacks may not substitute an export/prototype/error hook before
the captured native functions are invoked.
"""
from __future__ import annotations

import ctypes
from typing import NamedTuple


_CFUNCTION = ctypes._CFuncPtr
_ARGTYPES, _RESTYPE, _ERRCHECK = _CFUNCTION.argtypes, _CFUNCTION.restype, _CFUNCTION.errcheck
_ARGUMENT_TYPES = frozenset((ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int64, ctypes.c_int32,
    ctypes.c_uint32, ctypes.c_int, ctypes.c_double, ctypes.c_float))


class _Target(NamedTuple):
    name: str
    function: object
    function_type: object
    address: int
    arguments: tuple
    result: object
    error_check: object
    flags: int


class BasicKernelBindings(NamedTuple):
    library: object
    library_type: object
    handle: int
    path: str
    function_type: object
    targets: tuple


def _error_check(function):
    try:
        return _ERRCHECK.__get__(function, type(function))
    except AttributeError:
        return None


def _prototype(function):
    arguments = _ARGTYPES.__get__(function, type(function))
    result = _RESTYPE.__get__(function, type(function))
    error_check = _error_check(function)
    flags = getattr(function, "_flags_", None)
    if (type(arguments) not in (tuple, list) or not 1 <= len(arguments) <= 32
            or any(value not in _ARGUMENT_TYPES for value in arguments)
            or result is not ctypes.c_int or error_check is not None or type(flags) is not int):
        raise RuntimeError("Basic native target has another exact C-status/prototype/error convention")
    return tuple(arguments), result, error_check, flags


def capture_basic_kernel_bindings(library, export_names):
    """Arithmetic metadata only; this does NOT verify an artifact or admit RAM."""
    if (type(library) is not ctypes.CDLL or type(export_names) is not tuple or not 1 <= len(export_names) <= 16
            or any(type(name) is not str or not name.isidentifier() for name in export_names)
            or len(set(export_names)) != len(export_names)):
        raise TypeError("Basic native bindings need their actual verified CDLL and closed export tuple")
    handle, path, function_type = library._handle, library._name, library._FuncPtr
    if type(handle) is not int or handle <= 0 or type(path) is not str or not isinstance(function_type, type):
        raise TypeError("Basic native bindings have another actual mapping identity")
    captured = []
    for name in export_names:
        function = getattr(library, name)
        if type(function) is not function_type or not isinstance(function, _CFUNCTION):
            raise TypeError("Basic native export is not its actual mapped ctypes function")
        arguments, result, error_check, flags = _prototype(function)
        address = ctypes.cast(function, ctypes.c_void_p).value
        # Resolve the symbol independently of CDLL's mutable attribute cache.
        actual = ctypes.CDLL.__getitem__(library, name)
        if type(address) is not int or address <= 0 or ctypes.cast(actual, ctypes.c_void_p).value != address:
            raise RuntimeError("Basic native export address differs from its actual mapped symbol")
        captured.append(_Target(name, function, function_type, address, arguments, result, error_check, flags))
    value = BasicKernelBindings(library, type(library), handle, path, function_type, tuple(captured))
    require_basic_kernel_bindings(value, library)
    return value


def require_basic_kernel_bindings(value, library=None):
    """Check after callbacks, then call returned originals, NEVER re-look up."""
    if type(value) is not BasicKernelBindings:
        raise TypeError("Basic native target check needs its exact immutable binding record")
    actual = value.library
    if (library is not None and library is not actual or type(actual) is not value.library_type
            or type(actual) is not ctypes.CDLL or actual._handle != value.handle or actual._name != value.path
            or actual._FuncPtr is not value.function_type or type(actual._handle) is not int or type(actual._name) is not str):
        raise RuntimeError("Basic original native mapping identity changed")
    functions = []
    for target in value.targets:
        if (type(target) is not _Target or vars(actual).get(target.name) is not target.function
                or type(target.function) is not target.function_type
                or target.function_type is not value.function_type
                or ctypes.cast(target.function, ctypes.c_void_p).value != target.address
                or _prototype(target.function) != (target.arguments, target.result, target.error_check, target.flags)):
            raise RuntimeError("Basic original native target/address/prototype/error hook changed")
        functions.append(target.function)
    return tuple(functions)


__all__ = ["BasicKernelBindings", "capture_basic_kernel_bindings", "require_basic_kernel_bindings"]


if __package__:
    from .exact_prefix_reuse import register_native_pure_helpers as _register_pure_helpers
    _register_pure_helpers(globals())
