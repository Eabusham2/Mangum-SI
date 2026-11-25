"""Image-only candidate for the original Standard raw source receipt.

No numerical conversion, new GPU allocation, or source authority. The ordinary
reader owns its lock, byte window, device command admission, and read fence.
"""
from __future__ import annotations

from functools import partial
import gc
import hashlib
import os
import sys
import types

import torch
from torch.utils import _python_dispatch
from torch import _ops

from .acceleration import acceleration_enabled
from . import jsonl_span_runtime as _definition_runtime
from .execution_instrumentation import callback_code_tree
from .standard_regional import StandardRegionalRevisiting, _Custody
from .standard_regional_tensor_read import (CHUNK_BYTES, StandardRegionalTensorReader, _ReadOnly,
    _BULK_TENSOR, _BULK_SYNC, _BULK_MODE_STACK, _BULK_PRE_DISPATCH, _BULK_PRE_TLS, _BULK_PRE_KEY, _BULK_FENCES,
    _BULK_READER_METHODS, _BULK_TENSOR_METHODS, _BULK_READ_ONLY, _BULK_PYTHON_FUNCTIONS)


_MEASURED_TORCH_REVISION = "449b1768410104d3ed79d3bcfe4ba1d65c7f22c0"
_TRACE, _PROFILE = sys.gettrace, sys.getprofile
_quiet_trace, _quiet_profile = partial(_TRACE), partial(_PROFILE)
_gc_enabled, _gc_count, _gc_threshold = partial(gc.isenabled), partial(gc.get_count), partial(gc.get_threshold)
_MEMORYVIEW = memoryview
_MONITORING = getattr(sys, "monitoring", None)
_EVENTS = getattr(_MONITORING, "get_events", None)
_LOCAL_EVENTS = getattr(_MONITORING, "get_local_events", None)
_DISPATCH_STACK = _BULK_MODE_STACK
_PRE_DISPATCH = _BULK_PRE_DISPATCH
_FUNCTION_COUNT = getattr(torch._C, "_len_torch_function_stack", None)
_TRANSFORMS = getattr(torch._C, "_are_functorch_transforms_active", None)
_TENSOR = _BULK_TENSOR
_SYNCHRONIZE = _BULK_SYNC
_READER_METHODS = _BULK_READER_METHODS
_TENSOR_METHODS = _BULK_TENSOR_METHODS
_READ_ONLY_DISPATCH = _BULK_READ_ONLY
_ARM64 = sys.platform == "darwin" and os.uname().machine == "arm64"
_SOURCE = StandardRegionalRevisiting.source_digest
_ADMIT = StandardRegionalRevisiting._admit_device


def _definition_addresses(definitions):
    return tuple((*row, id(row[1]), None if row[2] is None else id(row[2]), None if row[3] is None else id(row[3]))
        for row in definitions)


_OWNER_CODE = _definition_addresses(tuple((fn, fn.__code__, fn.__defaults__, fn.__kwdefaults__,
    () if fn.__kwdefaults__ is None else tuple(fn.__kwdefaults__.items())) for fn in (_SOURCE, _ADMIT)))
_READER_CODE = _definition_addresses(_BULK_PYTHON_FUNCTIONS)
_DUMP_DISPATCH = getattr(torch._C, "_dispatch_dump_table", None)
_MPS_SYNC = getattr(torch._C, "_mps_deviceSynchronize", None)
_SHA_TYPE = type(hashlib.sha256())
_READ_ONLY_FIELDS = frozenset(("storages", "old_dispatch_mode_flags", "old_non_infra_dispatch_mode_flags",
    "old_without_ignore_compile_internals_dispatch_mode_flags"))
_DEFAULT_ROW = " [default backend kernel]"
_MPS_ROWS = (
    ("aten::copy_", "MPS", "RegisterCompositeExplicitAutograd_0.cpp:3332" + _DEFAULT_ROW),
    ("aten::copy_", "CPU", "RegisterCompositeExplicitAutograd_0.cpp:3332" + _DEFAULT_ROW),
    ("aten::_copy_from", "MPS", "RegisterMPS_0.cpp:6037 [kernel]"),
    ("aten::slice.Tensor", "MPS", "RegisterCompositeExplicitAutograd_0.cpp:10288" + _DEFAULT_ROW),
    ("aten::slice.Tensor", "CPU", "RegisterCompositeExplicitAutograd_0.cpp:10288" + _DEFAULT_ROW),
    ("aten::as_strided", "MPS", "RegisterMPS_0.cpp:3037 [kernel]"),
    ("aten::view.dtype", "MPS", "RegisterCompositeExplicitAutograd_0.cpp:15014" + _DEFAULT_ROW),
    ("aten::detach", "MPS", "RegisterCompositeExplicitAutograd_0.cpp:10242" + _DEFAULT_ROW),
)
_CPU_ROWS = (
    ("aten::slice.Tensor", "CPU", "RegisterCompositeExplicitAutograd_0.cpp:10288" + _DEFAULT_ROW),
    ("aten::as_strided", "CPU", "RegisterCPU_0.cpp:1823 [kernel]"),
    ("aten::view.dtype", "CPU", "RegisterCompositeExplicitAutograd_0.cpp:15014" + _DEFAULT_ROW),
    ("aten::detach", "CPU", "RegisterCompositeExplicitAutograd_0.cpp:10242" + _DEFAULT_ROW),
)


def automatic_image_profile_ready():
    """The measured, closed frozen Apple-Silicon receipt profile."""
    return (getattr(sys, "frozen", False) is True and _ARM64 and sys.implementation.name == "cpython"
        and sys.version_info[:3] == (3, 11, 9) and torch.__version__ == "2.10.0"
        and torch.version.git_version == _MEASURED_TORCH_REVISION)


def _automatic_native_ready():
    from .trusted_backend_extensions import ordinary_native_observers_qualified
    return acceleration_enabled() and automatic_image_profile_ready() and ordinary_native_observers_qualified()


def _code_current(definitions, *, quiet):
    for fn, code, defaults, kwdefaults, items, address, positional, keywords in definitions:
        if quiet:
            # Automatic work may not introduce audited Python metadata reads.
            # Absent startup witnesses do not authorize the bulk read.
            if (not _definition_runtime.matches(fn, address) or not _definition_runtime.matches_defaults(fn, positional)
                    or not _definition_runtime.matches_kwdefaults(fn, keywords)):
                return False
        elif fn.__code__ is not code or fn.__defaults__ is not defaults or fn.__kwdefaults__ is not kwdefaults:
            return False  # Explicit internal diagnostic on a portable runtime.
        if kwdefaults is not None and (len(kwdefaults) != len(items)
                or any(kwdefaults.get(key) is not value for key, value in items)):
            return False
    return True


def _owner_current(runtime, reader):
    admit = reader.admit_device
    metadata = runtime._metadata
    return (type(runtime) is StandardRegionalRevisiting and not runtime._closed and runtime._source_reader is reader
        and type(reader) is StandardRegionalTensorReader and getattr(admit, "__self__", None) is runtime
        and getattr(admit, "__func__", None) is _ADMIT and getattr(runtime.source_digest, "__func__", None) is _SOURCE
        and type(metadata) is _Custody and metadata.runtime is runtime and metadata.lease is not None
        and not metadata._releasing and _code_current(_OWNER_CODE, quiet=True))


class _ImageReceipt:
    def __init__(self, runtime, reader, device):
        self.runtime, self.buffer, self.lease = runtime, reader.buffer, reader.lease
        self.device = device
        # The ordinary constructor reader has no independent lease. Its
        # original 64 KiB buffer is paid by the owning runtime's metadata.
        self.metadata, self.metadata_lease = runtime._metadata, runtime._metadata.lease
        self.storage = reader.buffer.untyped_storage()._cdata


def private_decoded_cpu_image(value, decode, definitions):
    """Keep only a local result from the original out-of-place decoder."""
    if (type(value) is not _TENSOR or value.device.type != "cpu" or not _automatic_native_ready()
            or gc.callbacks or _quiet_trace() is not None or _quiet_profile() is not None
            or getattr(decode, "__func__", None) is not definitions[0][0] or not _code_current(definitions, quiet=True)):
        return None
    return value


def issue_automatic_image_receipt(runtime, reader, value, *, _private_cpu_target=None):
    if (type(value) is not _TENSOR or value.dtype != torch.float32
            or not _automatic_native_ready() or gc.callbacks or _quiet_trace() is not None or _quiet_profile() is not None
            or not _owner_current(runtime, reader) or type(reader.buffer) is not _TENSOR): return False
    device = value.device.type
    if (device not in ("cpu", "mps") or device == "cpu" and (value is not _private_cpu_target
            or value.storage_offset() != 0 or value._base is not None or value.is_shared())):
        return False
    shape = tuple(value.shape)
    if shape not in ((1, 3, 16, 16), (1, 3, 32, 32)) or tuple(value.stride())[1:] != (1, 3 * shape[3], 3):
        return False
    return _ImageReceipt(runtime, reader, device)


def _dispatch_current(device):
    if (type(_DUMP_DISPATCH) is not types.BuiltinFunctionType or torch._C._dispatch_dump_table is not _DUMP_DISPATCH
            or device == "mps" and (type(_MPS_SYNC) is not types.BuiltinFunctionType
                or torch._C._mps_deviceSynchronize is not _MPS_SYNC)):
        return False
    seen = {}
    for operator, key, ending in _MPS_ROWS if device == "mps" else _CPU_ROWS:
        rows = seen.get(operator)
        if rows is None: rows = seen[operator] = _DUMP_DISPATCH(operator).splitlines()
        if not any(line.startswith(key + ": registered at ") and line.endswith("/" + ending) for line in rows):
            return False
    return True


def _eligible(reader, value, expected, width, shape, strides, device):
    return (sys.platform == "darwin" and sys.implementation.name == "cpython"
        and sys.version_info[:2] in ((3, 11), (3, 12))
        and torch.__version__ == "2.10.0" and torch.version.git_version == _MEASURED_TORCH_REVISION
        and type(reader) is StandardRegionalTensorReader and type(value) is _TENSOR
        and value.device.type == device and value.dtype == torch.float32 and width == 4
        and len(shape) == 4 and shape[:2] == (1, 3) and min(shape[2:]) >= 8
        and strides[1:] == (1, 3 * shape[3], 3)
        and 0 <= expected[7] * width <= expected[2] - (size := 3 * shape[2] * shape[3] * width)
        and size <= CHUNK_BYTES and type(reader.buffer) is _TENSOR
        and reader.buffer.device.type == "cpu" and reader.buffer.dtype == torch.uint8
        and tuple(reader.buffer.shape) == (CHUNK_BYTES,) and reader.buffer.is_contiguous())


def _monitor_clear():
    if _IMAGE_CODES is None or getattr(sys, "monitoring", None) is not _MONITORING: return False
    if sys.version_info[:2] == (3, 11): return _MONITORING is None
    if (type(_MONITORING) is not types.ModuleType or _MONITORING.__name__ != "sys.monitoring"
            or type(_EVENTS) is not types.BuiltinFunctionType or type(_LOCAL_EVENTS) is not types.BuiltinFunctionType
            or _EVENTS.__self__ is not _MONITORING or _LOCAL_EVENTS.__self__ is not _MONITORING
            or _MONITORING.get_events is not _EVENTS or _MONITORING.get_local_events is not _LOCAL_EVENTS):
        return False
    # The code set is frozen when this module is loaded. Do not add runtime
    # id/code-introspection audit events when asking about local observers.
    for tool in range(6):
        if _EVENTS(tool) or any(_LOCAL_EVENTS(tool, code) for code in _IMAGE_CODES): return False
    return True


def _unobserved(reader, expected, *, quiet):
    # C partials do not introduce the direct gettrace/getprofile C events
    # that a currently installed profiler could observe during a fallback.
    if (sys.gettrace is not _TRACE or sys.getprofile is not _PROFILE
            or type(_TRACE) is not types.BuiltinFunctionType or type(_PROFILE) is not types.BuiltinFunctionType
            or _quiet_trace() is not None or _quiet_profile() is not None
            or torch.Tensor is not _TENSOR or torch.mps.synchronize is not _SYNCHRONIZE
            or _ReadOnly.__torch_dispatch__ is not _READ_ONLY_DISPATCH
            or _DISPATCH_STACK is None or getattr(_python_dispatch, "_get_current_dispatch_mode_stack", None) is not _DISPATCH_STACK
            or _PRE_DISPATCH is None or getattr(_ops, "_len_torch_dispatch_stack_pre_dispatch", None) is not _PRE_DISPATCH
            or _BULK_PRE_KEY is None or type(_BULK_PRE_TLS) is not types.BuiltinFunctionType
            or getattr(torch._C, "_dispatch_tls_is_dispatch_key_included", None) is not _BULK_PRE_TLS
            or _BULK_PRE_TLS(_BULK_PRE_KEY) is not False
            or _FUNCTION_COUNT is None or getattr(torch._C, "_len_torch_function_stack", None) is not _FUNCTION_COUNT
            or _TRANSFORMS is None or getattr(torch._C, "_are_functorch_transforms_active", None) is not _TRANSFORMS
            or _FUNCTION_COUNT() != 0 or _TRANSFORMS() is not False):
        return False
    if (any(name in vars(reader) or getattr(StandardRegionalTensorReader, name) is not original
            for name, original in _READER_METHODS)
            or any(getattr(_TENSOR, name) is not original for name, original in _TENSOR_METHODS)):
        return False
    if (not _monitor_clear() or any(original is None or getattr(_python_dispatch, name, None) is not original
            for name, original in _BULK_FENCES) or not _code_current(_READER_CODE, quiet=quiet)
            or _PRE_DISPATCH() != 0): return False
    modes = _DISPATCH_STACK()
    return (1 <= len(modes) <= 2 and all(type(mode) is _ReadOnly and
        vars(mode).keys() <= _READ_ONLY_FIELDS and type(mode.storages) is frozenset
        and expected[1] in mode.storages for mode in modes))


def update_dense_image_digest(reader, value, storage, digest, expected, width, shape, strides, qualifier):
    if not acceleration_enabled(): return False
    if qualifier is True: device = "mps"  # The existing explicit device diagnostic.
    elif type(qualifier) is _ImageReceipt: device = qualifier.device
    else: return False
    if not _unobserved(reader, expected, quiet=qualifier is not True) or not _eligible(reader, value, expected, width, shape, strides, device):
        return False
    if qualifier is not True:
        # Admission may have changed the reader, its held backing or the
        # active extension/dispatcher. Refuse before the first bulk byte.
        if (not _automatic_native_ready()
                or not _owner_current(qualifier.runtime, reader) or reader.buffer is not qualifier.buffer
                or reader.lease is not qualifier.lease or reader.buffer.untyped_storage()._cdata != qualifier.storage
                or qualifier.runtime._metadata is not qualifier.metadata or qualifier.metadata.lease is not qualifier.metadata_lease
                or type(storage) is not _TENSOR or storage.dtype != torch.uint8 or storage.device != value.device
                or tuple(storage.stride()) != (1,) or storage.storage_offset() != 0 or storage.numel() != expected[2]
                or storage.untyped_storage()._cdata != expected[1] or not _dispatch_current(device)):
            return False
        if (device == "cpu" and (type(digest) is not _SHA_TYPE or expected[7] != 0
                or expected[2] != 3 * shape[2] * shape[3] * width or value._base is not None or value.is_shared())):
            return False
    # Provenance queries above can themselves activate a trace/profile hook
    # (for example an audit hook observing __code__). Do not eliminate even
    # the second literal fragment once a late observer can see it.
    if ((qualifier is not True and not _automatic_native_ready()) or gc.callbacks
            or _quiet_trace() is not None or _quiet_profile() is not None):
        return False
    # B is a singleton; H/W/C are an exact dense permutation of ONE
    # physical interval. Feed bytes to SHA in lexical NCHW order, not HWC.
    byte_count = 3 * shape[2] * shape[3] * width
    physical = memoryview(reader._fragment_bytes(value, storage, expected[7] * width, byte_count).numpy())
    if (device == "cpu" and shape == (1, 3, 32, 32) and type(qualifier) is _ImageReceipt
            and type(physical) is _MEMORYVIEW and memoryview is _MEMORYVIEW and type(digest) is _SHA_TYPE
            and sys.version_info[:3] == (3, 11, 9) and _quiet_trace() is None and _quiet_profile() is None
            and not gc.callbacks and (not _gc_enabled() or _gc_count()[0] + 16 < _gc_threshold()[0])):
        # Keep the same CPU backing and lexical NCHW SHA bytes. Each row
        # snapshots just 128 bytes (32 native words), not floats.
        # This stays below hashlib's GIL-release threshold; extra tracked
        # view temporaries may not cross a live collection frontier.
        for channel in range(3):
            for row in range(shape[2]):
                start = (row * shape[3] * 3 + channel) * width
                end = start + shape[3] * 3 * width
                copied = None
                if (_quiet_trace() is None and _quiet_profile() is None and not gc.callbacks
                        and (not _gc_enabled() or _gc_count()[0] + 8 < _gc_threshold()[0])):
                    try:
                        copied = physical[start:min(end, byte_count)].cast("I")[::3].tobytes()
                        if _quiet_trace() is not None or _quiet_profile() is not None or gc.callbacks:
                            copied = None
                    except MemoryError:
                        pass
                if copied is None:
                    # Resume at this original row, not at a prior admitted
                    # read and not by mixing partial bytes into the digest.
                    for position in range(start, end, 3 * width):
                        digest.update(physical[position:position + width].tobytes())
                else:
                    digest.update(copied)
        return True
    if device == "cpu":
        # The CPU fragment is a live view, unlike the owned MPS readback.
        # Keep the original four-byte immutable snapshot at each SHA update.
        for channel in range(3):
            for position in range(channel * width, byte_count, 3 * width):
                digest.update(physical[position:position + width].tobytes())
    else:
        for channel in range(3):
            for position in range(channel * width, byte_count, 3 * width):
                digest.update(physical[position:position + width])
    return True


_IMAGE_FUNCTIONS = (
    _eligible, _monitor_clear, _unobserved, update_dense_image_digest, _ReadOnly.__torch_dispatch__,
    StandardRegionalTensorReader.digest, StandardRegionalTensorReader._raw_storage,
    StandardRegionalTensorReader._fragment_bytes, _DISPATCH_STACK, _PRE_DISPATCH, _SYNCHRONIZE,
    automatic_image_profile_ready, _automatic_native_ready, issue_automatic_image_receipt,
    _owner_current, _dispatch_current, _code_current, private_decoded_cpu_image,
)
_IMAGE_CODES = (callback_code_tree(tuple(fn.__code__ for fn in _IMAGE_FUNCTIONS))
    if all(type(fn) is types.FunctionType for fn in _IMAGE_FUNCTIONS) else None)
