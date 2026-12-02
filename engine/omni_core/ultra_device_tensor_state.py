"""Bounded canonical byte readback for owned native state and optional pages.

MPS uses its existing byte-gather; other registered-device state uses a prepaid
CPU byte-copy window, including native strided aliases. No path materializes an entire retained tensor/context on
CPU. A typed caller keeps its source family quiescent
and enters the same native activity scope. `read_fence` setup is callback-free
so the parent can freeze EVERY source before its first admission callback.
"""
from __future__ import annotations

import hashlib
import gc
import math
import sys
import threading
from contextlib import ExitStack, contextmanager, nullcontext
from array import array
from functools import partial
from gc import get_referents

import torch

from .acceleration import acceleration_enabled
from .ultra_device_activity import UltraDeviceActivity, _Factories, current_device_activity, require_device_activity
from .ultra_device_resources import _DeviceCommandWindow
from .ultra_state_store import ByteSource
from .accelerator_storage import OPTIONAL_STORAGE_BACKENDS


_SOURCE = r"""
#include <metal_stdlib>
using namespace metal;
kernel void ultra_owned_tensor_bytes(device uchar* output,device const uchar* source,
 device const ulong* offsets,uint index[[thread_position_in_grid]]) { output[index]=source[offsets[index]]; }
"""
_LIBRARY, _LIBRARY_LOCK = None, threading.RLock()
_DIRECT_GATHER_LIBRARY = None
_DIRECT_GATHER_READY = None
_ORIGINAL_GATHER_SOURCE = _SOURCE
_DTYPES = {torch.float16: ("float16", 2), torch.bfloat16: ("bfloat16", 2), torch.float32: ("float32", 4),
    torch.int8: ("int8", 1), torch.uint8: ("uint8", 1), torch.int16: ("int16", 2), torch.int32: ("int32", 4),
    torch.int64: ("int64", 8), torch.bool: ("bool", 1)}
_DIRECT_READBACK_REVISION = "449b1768410104d3ed79d3bcfe4ba1d65c7f22c0"
_DIRECT_COPY, _DIRECT_GETITEM = torch.Tensor.copy_, torch.Tensor.__getitem__
_DIRECT_DISPATCH_TABLE = getattr(torch._C, "_dispatch_dump_table", None)
_DIRECT_LIBRARY_TYPE = getattr(torch._C, "_mps_ShaderLibrary", None)
_DIRECT_LIBRARY_LOOKUP = None if _DIRECT_LIBRARY_TYPE is None else vars(_DIRECT_LIBRARY_TYPE).get("__getattr__")
_DIRECT_COMPILER_BRIDGE = getattr(torch._C, "_mps_compileShader", None)
_DIRECT_COMPILER = None
_DIRECT_COMPILER_CODES = ()
if sys.platform == "darwin" and torch.version.git_version == _DIRECT_READBACK_REVISION:
    from torch.utils import _cpp_embed_headers as _GATHER_EMBED_MODULE
    from .metal_compile_mode import _known_actual_compile, _state
    _DIRECT_EMBED = _GATHER_EMBED_MODULE._embed_headers
    _DIRECT_EMBED_CODE = _DIRECT_EMBED.__code__
    _DIRECT_EMBED_GLOBALS = tuple((key, vars(_GATHER_EMBED_MODULE).get(key)) for key in ("_match", "read_file"))
    _compiler = torch.mps.compile_shader
    _owned_compile = _state(torch)
    if _known_actual_compile(torch, _compiler) or _owned_compile is not None and _owned_compile.wrapper is _compiler:
        _DIRECT_COMPILER = _compiler
        _DIRECT_COMPILER_CODES = tuple((fn, fn.__code__) for fn in (
            (_compiler,) if _owned_compile is None else (_compiler, _owned_compile.original)))
else:
    _GATHER_EMBED_MODULE = _DIRECT_EMBED = _DIRECT_EMBED_CODE = None
    _DIRECT_EMBED_GLOBALS = ()
_DIRECT_COMMAND_EXECUTE = _DeviceCommandWindow.execute
_DIRECT_TRACE, _DIRECT_PROFILE = sys.gettrace, sys.getprofile
_direct_trace, _direct_profile = partial(_DIRECT_TRACE), partial(_DIRECT_PROFILE)
_DIRECT_READBACK_RUNTIME = (sys.platform == "darwin" and sys.implementation.name == "cpython"
    and sys.version_info[:2] == (3, 11) and torch.version.git_version == _DIRECT_READBACK_REVISION
    and type(_DIRECT_TRACE) is type(len) and _DIRECT_TRACE.__self__ is sys
    and type(_DIRECT_PROFILE) is type(len) and _DIRECT_PROFILE.__self__ is sys)
_DIRECT_SCOPE_METHODS = tuple((owner, name, fn, fn.__code__) for owner, name, fn in (
    (_DeviceCommandWindow, "execute", _DIRECT_COMMAND_EXECUTE),
    (UltraDeviceActivity, "__torch_dispatch__", UltraDeviceActivity.__torch_dispatch__),
    (_Factories, "__torch_function__", _Factories.__torch_function__),
))
_DIRECT_STACK = tuple((name, getattr(torch._C, name, None)) for name in (
    "_len_torch_dispatch_stack", "_get_dispatch_stack_at", "_len_torch_function_stack", "_get_function_stack_at",
))
_DIRECT_MPS_ROWS = (
    ("aten::copy_", "MPS", "/RegisterCompositeExplicitAutograd_0.cpp:3332 [default backend kernel]"),
    ("aten::_copy_from", "MPS", "/RegisterMPS_0.cpp:6037 [kernel]"),
    ("aten::slice.Tensor", "MPS", "/RegisterCompositeExplicitAutograd_0.cpp:10288 [default backend kernel]"),
    ("aten::slice.Tensor", "CPU", "/RegisterCompositeExplicitAutograd_0.cpp:10288 [default backend kernel]"),
    ("aten::as_strided", "MPS", "/RegisterMPS_0.cpp:3037 [kernel]"),
)


def _contiguous_layout(shape, strides):
    expected = 1
    for size, stride in zip(reversed(shape), reversed(strides)):
        if size > 1 and stride != expected: return False
        expected *= size
    return True


_GATHER_ARRAY, _GATHER_RANGE, _GATHER_PRODUCT = array, range, math.prod
_GATHER_LAYOUT, _GATHER_LAYOUT_CODE = _contiguous_layout, _contiguous_layout.__code__
_gather_gc_count, _gather_gc_limit = partial(gc.get_count), partial(gc.get_threshold)


def _bulk_gather_offsets(target, shape, strides, base, width, start, total, elements, storage_bytes):
    """Same int64 addresses, built in a bounded C array before the original gather."""
    n = min(total - start, elements) * width
    if (n < 8192 or array is not _GATHER_ARRAY or type(target) is not _GATHER_ARRAY or target.typecode != "q"
            or range is not _GATHER_RANGE or math.prod is not _GATHER_PRODUCT or n > len(target)
            or gc.callbacks or _gather_gc_limit()[0] - _gather_gc_count()[0] < 128
            or _contiguous_layout is not _GATHER_LAYOUT
            or not any(ref is _GATHER_LAYOUT_CODE for ref in get_referents(_contiguous_layout))):
        return None
    if _contiguous_layout(shape, strides):
        begin, step, lanes = (base + start) * width, 1, 1
    elif len(shape) == 1 and width in (1, 2, 4, 8) and strides[0] > 0:
        lanes, step = width, strides[0] * width
        begin = base * width + start * step
    elif len(shape) >= 2 and width in (1, 2, 4, 8):
        lanes = None
    else:
        return None
    if lanes is not None:
        last = begin + (n // lanes - 1) * step + lanes - 1
        if not 0 <= begin <= last < min(storage_bytes, 1 << 63):
            return None
    try:
        # Stock CPython q-array growth is bounded below 9 bytes/address
        # plus a small header; source/destination and even a relocating
        # temporary fit inside the existing 48× chunk scratch envelope.
        if lanes is None:
            # Flatten only the address calculation of the affine suffix.
            # Compute outer coordinates once per logical row (or chunk
            # fragment of a row), retaining the exact source byte order.
            axis = len(shape) - 1
            while axis and shape[axis] == 1:
                axis -= 1
            step = strides[axis]
            if step <= 0:
                return None
            row = shape[axis]
            while axis and (shape[axis - 1] == 1 or strides[axis - 1] == row * step):
                row *= shape[axis - 1]
                axis -= 1
            if row < 32:
                return None

            values = _GATHER_ARRAY("q", [0]) * n
            limit = storage_bytes if storage_bytes < 1 << 63 else 1 << 63
            outer_axes = _GATHER_RANGE(axis - 1, -1, -1)
            at, written, stop = start, 0, start + n // width
            byte_step = step * width
            while at < stop:
                outer, inner = at // row, at % row
                offset = base + inner * step
                for index in outer_axes:
                    offset += (outer % shape[index]) * strides[index]
                    outer //= shape[index]
                row_left, chunk_left = row - inner, stop - at
                take = row_left if row_left < chunk_left else chunk_left
                first = offset * width
                last = first + (take - 1) * byte_step + width - 1
                if not 0 <= first <= last < limit:
                    return None
                end = written + take * width
                if step == 1 or width == 1:
                    stride = 1 if step == 1 else byte_step
                    values[written:end] = _GATHER_ARRAY("q", _GATHER_RANGE(first, last + stride, stride))
                else:
                    span = take * byte_step
                    for lane in _GATHER_RANGE(width):
                        values[written + lane:end:width] = _GATHER_ARRAY("q",
                            _GATHER_RANGE(first + lane, first + lane + span, byte_step))
                written = end
                at += take
        elif lanes == 1:
            values = _GATHER_ARRAY("q", _GATHER_RANGE(begin, last + step, step))
        else:
            # Interleave the element's original bytes, without rebuilding
            # its logical coordinates once per element in Python.
            values = _GATHER_ARRAY("q", [0]) * n
            span = (n // lanes) * step
            for lane in _GATHER_RANGE(lanes):
                values[lane::lanes] = _GATHER_ARRAY("q", _GATHER_RANGE(begin + lane, begin + lane + span, step))
        if (_direct_trace() is not None or _direct_profile() is not None or gc.callbacks
                or len(values) != n):
            return None
        target[:n] = values  # Same length: no resizing the exported buffer.
    except (MemoryError, OverflowError, BufferError):
        return None
    return n


def _direct_readback_clear(workspace, source, binding):
    if (type(workspace) is not UltraDeviceReadWorkspace or sys.platform != "darwin"
            or sys.implementation.name != "cpython" or sys.version_info[:2] != (3, 11)
            or str(torch.__version__) != "2.10.0" or torch.version.git_version != _DIRECT_READBACK_REVISION
            or workspace.library is not _DIRECT_GATHER_READY or _DIRECT_GATHER_READY is not _DIRECT_GATHER_LIBRARY
            or type(workspace.library) is not _DIRECT_LIBRARY_TYPE
            or vars(_DIRECT_LIBRARY_TYPE).get("__getattr__") is not _DIRECT_LIBRARY_LOOKUP
            or torch.Tensor.copy_ is not _DIRECT_COPY or torch.Tensor.__getitem__ is not _DIRECT_GETITEM
            or _DIRECT_DISPATCH_TABLE is None or torch._C._dispatch_dump_table is not _DIRECT_DISPATCH_TABLE):
        return False
    if (getattr(sys, "monitoring", None) is not None
            or any(fn is None or getattr(torch._C, name, None) is not fn for name, fn in _DIRECT_STACK)):
        return False
    # Read live code identity without emitting a new audited __code__ access
    # from this optional path. The reviewed CPython function owns its code.
    if any(vars(owner).get(name) is not fn or not any(ref is code for ref in get_referents(fn))
            for owner, name, fn, code in _DIRECT_SCOPE_METHODS):
        return False
    scope = workspace.scope
    if (type(scope) is not UltraDeviceActivity or scope.allocator is not workspace.allocator
            or scope.thread != threading.get_ident() or scope._phase is not None
            or "__torch_dispatch__" in vars(scope)):
        return False
    factory = scope._factories
    if (type(factory) is not _Factories or factory.activity is not scope or "__torch_function__" in vars(factory)
            or _DIRECT_STACK[0][1]() != 1 or _DIRECT_STACK[1][1](0) is not scope
            or _DIRECT_STACK[2][1]() != 1 or _DIRECT_STACK[3][1](0) is not factory):
        return False
    window, output = workspace._window, workspace.out_cpu
    if (type(window) is not _DeviceCommandWindow or vars(window).get("execute") is not None
            or workspace.allocator.current_command_window() is not window or type(output) is not torch.Tensor
            or output.device.type != "cpu" or output.dtype is not torch.uint8
            or tuple(output.shape) != (65536,) or tuple(output.stride()) != (1,) or output.storage_offset() != 0
            or output.data_ptr() & 3):
        return False
    if (type(source) is not torch.Tensor or source.device.type != "mps" or source.dtype is not torch.uint8
            or tuple(source.shape) != (binding[1],) or tuple(source.stride()) != (1,)
            or source.storage_offset() != 0 or source.untyped_storage()._cdata != binding[0]):
        return False
    # These records identify the reviewed whole slice -> blocking MPS to CPU
    # copy path. An installed Python/backend replacement must keep the gather.
    return all(any(line.startswith(backend + ": registered at ") and line.endswith(suffix)
        for line in _DIRECT_DISPATCH_TABLE(operation).splitlines()) for operation, backend, suffix in _DIRECT_MPS_ROWS)


def _direct_shader_source_current(compiler, source):
    return (source is _ORIGINAL_GATHER_SOURCE and compiler is _DIRECT_COMPILER and compiler is torch.mps.compile_shader
        and _GATHER_EMBED_MODULE is not None and _GATHER_EMBED_MODULE._embed_headers is _DIRECT_EMBED
        and any(ref is _DIRECT_EMBED_CODE for ref in get_referents(_DIRECT_EMBED))
        and all(vars(_GATHER_EMBED_MODULE).get(key) is value for key, value in _DIRECT_EMBED_GLOBALS)
        and all(any(ref is code for ref in get_referents(fn)) for fn, code in _DIRECT_COMPILER_CODES)
        and getattr(torch._C, "_mps_compileShader", None) is _DIRECT_COMPILER_BRIDGE)


def _library(allocator):
    global _LIBRARY
    with _LIBRARY_LOCK:
        if _LIBRARY is None:
            def compile_source(device):
                global _LIBRARY, _DIRECT_GATHER_LIBRARY
                compiler, source = torch.mps.compile_shader, _SOURCE
                proved = (_DIRECT_READBACK_RUNTIME and sys.gettrace is _DIRECT_TRACE and sys.getprofile is _DIRECT_PROFILE
                    and _direct_trace() is None and _direct_profile() is None
                    and _direct_shader_source_current(compiler, source))
                _LIBRARY = compiler(source)
                if (proved and sys.gettrace is _DIRECT_TRACE and sys.getprofile is _DIRECT_PROFILE
                        and _direct_trace() is None and _direct_profile() is None
                        and _direct_shader_source_current(compiler, source)):
                    _DIRECT_GATHER_LIBRARY = _LIBRARY
                return torch.empty((0,), dtype=torch.uint8, device=device)
            token = allocator._allocate(0, "mps", "Ultra bounded Tensor-state read shader setup", compile_source)
            del token
    return _LIBRARY


def _descriptor(value):
    if (type(value) is not torch.Tensor or value.device.type not in {"mps"} | OPTIONAL_STORAGE_BACKENDS or value.layout != torch.strided
            or value.dtype not in _DTYPES or value.ndim > 64 or value.is_conj() or value.is_neg()):
        raise ValueError("Ultra device state requires its exact supported owned Tensor geometry")
    dtype, width = _DTYPES[value.dtype]
    shape, strides = tuple(value.shape), tuple(value.stride())
    if any(type(item) is not int or item < 0 for item in (*shape, *strides)):
        raise ValueError("Ultra device state cannot infer symbolic/negative-stride allocation geometry")
    return {"dtype": dtype, "shape": shape, "endianness": "little", "bytes": math.prod(shape) * width}, (
        value.untyped_storage()._cdata, value.untyped_storage().nbytes(), shape, strides, value.storage_offset(), value.dtype, value._version)


def _copy_logical_bytes(value, source, outgoing, start, count, width):
    """Copy bounded raw physical runs in logical order into prepaid CPU bytes."""
    if value.is_contiguous():
        outgoing.copy_(source.narrow(0, (value.storage_offset() + start) * width, count * width), non_blocking=False)
        return
    shape, strides, base = tuple(value.shape), tuple(value.stride()), value.storage_offset()
    run, previous, output = None, None, 0
    for ordinal in range(start, start + count):
        cursor, offset = ordinal, base
        for length, stride in zip(reversed(shape), reversed(strides)):
            offset += (cursor % length) * stride; cursor //= length
        offset *= width
        if run is not None and offset != previous + width:
            size = previous + width - run
            outgoing.narrow(0, output, size).copy_(source.narrow(0, run, size), non_blocking=False)
            output += size; run = None
        if run is None: run = offset
        previous = offset
    if run is not None:
        size = previous + width - run
        outgoing.narrow(0, output, size).copy_(source.narrow(0, run, size), non_blocking=False)


class UltraDeviceTensorRead:
    """Held exact source reader; streaming callers never materialize all bytes."""
    def __init__(self, value, resources, *, chunk_bytes=65536):
        if type(chunk_bytes) is not int or not 64 <= chunk_bytes <= 65536:
            raise ValueError("Ultra device byte chunks must be between64bytes and64KiB")
        self.value, self.resources, self.chunk_bytes = value, resources, chunk_bytes
        if type(value) is not torch.Tensor or value.device.type != "mps":
            raise ValueError("standalone device byte readers require MPS; optional pages use their prepared exact source family")
        self.header, self.binding = _descriptor(value)
        self.active, self._fence, self._pins, self._lease = False, None, None, None
        self._phase = None
        self._retired = []

    @contextmanager
    def _transition(self, phase):
        if self._phase is not None:
            error = RuntimeError("cannot reenter or close an active Ultra device byte-stream operation")
            error.retirement_owner = self
            raise error
        self._phase = phase
        try: yield
        finally: self._phase = None

    def __enter__(self):
        with self._transition("admit"):
            return self._enter()

    def _enter(self):
        if self.active or self._retired: raise RuntimeError("Ultra device byte reader is active or awaiting cleanup")
        self.scope = require_device_activity(self.resources)
        self._fence = self.scope.allocator.read_fence((self.value,))
        self._pins = self._fence.__enter__()
        try:
            self._lease = self.resources.acquire(16384 + self.chunk_bytes * 48, "Ultra bounded owned Tensor byte/readback window")
            if self.binding != _descriptor(self.value)[1]: raise RuntimeError("device Tensor source changed during read admission")
            self.active = True
            return self
        except BaseException:
            if self._lease is not None: self._retired.append(self._lease); self._lease = None
            self._fence.__exit__(None, None, None); self._fence, self._pins = None, None
            self._retry_retired()
            raise

    def validate(self):
        if not self.active or require_device_activity(self.resources).allocator is not self.scope.allocator:
            raise RuntimeError("device Tensor byte source requires its exact held activity/read boundary")
        if self.binding != _descriptor(self.value)[1]: raise RuntimeError("device Tensor source changed before read publication")
        return True

    def chunks(self):
        with self._transition("stream"):
            yield from self._chunks()

    def _chunks(self):
        self.validate()
        dtype, width = _DTYPES[self.value.dtype]
        source = self._pins[0]
        # Pure views into the same complete storage, never a floating copy.
        storage = source.as_strided((source.untyped_storage().nbytes() // width,), (1,), 0).view(torch.uint8)
        library, allocator = _library(self.scope.allocator), self.scope.allocator
        shape, strides, base = tuple(source.shape), tuple(source.stride()), source.storage_offset()
        count = math.prod(shape)
        elements = max(1, self.chunk_bytes // width)
        for start in range(0, count, elements):
            self.validate()
            offsets = []
            for ordinal in range(start, min(count, start + elements)):
                cursor, offset = ordinal, base
                for length, stride in zip(reversed(shape), reversed(strides)):
                    offset += (cursor % length) * stride; cursor //= length
                offsets.extend(offset * width + byte for byte in range(width))
            ids = allocator.from_cpu(torch.tensor(offsets, dtype=torch.int64), device="mps", purpose="Ultra bounded Tensor byte addresses")
            outgoing = allocator.empty((len(offsets),), dtype=torch.uint8, device="mps", purpose="Ultra bounded Tensor state bytes")
            def gather(device):
                library.ultra_owned_tensor_bytes(outgoing, storage, ids, threads=len(offsets))
                return torch.empty((0,), dtype=torch.uint8, device=device)
            token = allocator._allocate(0, "mps", "Ultra owned Tensor byte gather command", gather)
            del token
            data = outgoing.cpu().numpy().tobytes()
            self.validate()
            yield data
        self.validate()

    def byte_source(self):
        self.validate()
        return ByteSource(self.header["bytes"], self.chunks)

    def digest(self):
        result = hashlib.sha256()
        for chunk in self.chunks(): result.update(chunk)
        return result.hexdigest()

    def retry_cleanup(self):
        with self._transition("retry-cleanup"):
            self._retry_retired()

    def _retry_retired(self):
        while self._retired:
            try: self._retired[0].release(); self._retired.pop(0)
            except BaseException as error:
                error.retirement_owner = self
                error.operation = "ultra-device-state-read-cleanup"
                raise

    def __exit__(self, kind, error, traceback):
        with self._transition("close"):
            self.active = False
            self._fence.__exit__(kind, error, traceback)
            self._fence, self._pins = None, None
            if self._lease is not None: self._retired.append(self._lease); self._lease = None
            self._retry_retired()
        return False


def _source_allocator(resources):
    """Resolve the real host's allocator without a quota or neural callback."""
    if current_device_activity() is not None:
        return require_device_activity(resources).allocator
    from .ultra_host_resources import UltraHostResources
    resolver = getattr(resources, "device_allocator", None)
    host = getattr(resolver, "__self__", None)
    if type(host) is not UltraHostResources or getattr(resolver, "__func__", None) is not UltraHostResources.device_allocator:
        raise RuntimeError("optional device source requires its actual same-host resource hooks")
    return resolver()


def _source_owners(resources, values):
    from .ultra_device_resources import (OptionalTensorStorageResources, _OPTIONAL_STORAGE_LOCK,
        _OPTIONAL_STORAGE_OWNERS)
    allocator = _source_allocator(resources)
    policy = allocator.policy
    ledger = policy.shared_ledger
    with _OPTIONAL_STORAGE_LOCK:
        optional = tuple(_OPTIONAL_STORAGE_OWNERS)
    groups = {}
    for value in values:
        _descriptor(value)
        if current_device_activity() is not None and allocator.owns_storage(value):
            # Native NPU/TPU activity has the typed Ultra owner, not a byte
            # page owner. Recheck its sealed architecture/selected target.
            allocator.native_target(value.device)
            owner = allocator
        elif value.device.type == "mps":
            if current_device_activity() is None or not allocator.owns_storage(value):
                raise ValueError("MPS source lost its actual native activity/storage owner")
            owner = allocator
        else:
            if not value.is_contiguous():
                raise ValueError("optional byte-storage source requires its original contiguous page")
            matches = [candidate for candidate in optional if type(candidate) is OptionalTensorStorageResources
                and not candidate._closed and candidate.policy.shared_resource_owner_id == policy.shared_resource_owner_id
                and candidate.policy.shared_ledger.path == ledger.path
                and candidate.policy.shared_ledger.pid == ledger.pid and candidate.owns_storage(value)]
            if len(matches) != 1:
                raise ValueError("optional source lost its exact same-policy storage lifetime owner")
            owner = matches[0]
        groups.setdefault(owner, []).append(value)
    return allocator, groups


@contextmanager
def freeze_device_tensors(resources, values):
    """Freeze every actual source owner before any quota/read preparation."""
    if type(values) not in (tuple, list) or len(values) > 4096:
        raise ValueError("device source fence needs a bounded exact tensor inventory")
    _allocator, groups = _source_owners(resources, values)
    with ExitStack() as held:
        pins = []
        for owner, sources in groups.items():
            pins.extend(held.enter_context(owner.read_fence(tuple(sources))))
        yield tuple(pins)


class UltraDeviceReadWorkspace:
    """ONE reusable pre-admitted GPU/CPU workspace across a global CAS.

    Enter after callback-free ALL-source storage/family fences. After entering
    `admitted()`, digest/chunks/metadata validation invoke NO quota or caller
    resource hooks and allocate no GPU storage. The allocator-growth envelope
    stays held until admitted() exits, including after final publication.
    """
    def __init__(self, resources, *, chunk_bytes=65536):
        if type(chunk_bytes) is not int or not 64 <= chunk_bytes <= 65536:
            raise ValueError("held device read workspace requires64bytes--64KiB chunks")
        self.resources, self.chunk_bytes = resources, chunk_bytes
        self._lease, self._window, self._phase = None, None, None
        self.active, self._retired = False, []
        self._streaming = False
        self.offset_array = self.offset_cpu = self.out_cpu = None
        self.offset_gpu = self.out_gpu = self.library = None

    def __enter__(self):
        if self.active or self._phase is not None or self._retired:
            raise RuntimeError("device read workspace is active or awaiting cleanup")
        self._phase = "admit"
        try:
            self.scope = require_device_activity(self.resources)
            self.allocator = self.scope.allocator
            self._lease = self.resources.acquire(32768 + self.chunk_bytes * 48, "Ultra persistent device readback/CAS workspace")
            self.offset_array = array("q", [0]) * self.chunk_bytes
            self.offset_cpu = torch.frombuffer(self.offset_array, dtype=torch.int64)
            self.out_cpu = torch.empty((self.chunk_bytes,), dtype=torch.uint8, device="cpu")
            self.offset_gpu = self.allocator.empty((self.chunk_bytes,), dtype=torch.int64, device="mps", purpose="Ultra persistent raw byte address workspace")
            self.out_gpu = self.allocator.empty((self.chunk_bytes,), dtype=torch.uint8, device="mps", purpose="Ultra persistent raw byte output workspace")
            self.library = _library(self.allocator)
            self.active = True
            return self
        except BaseException:
            self._retire()
            self._retry_retired()
            raise
        finally: self._phase = None

    @contextmanager
    def admitted(self):
        if not self.active or self._phase is not None:
            raise RuntimeError("cannot reenter device CAS read without its prepared idle workspace")
        self._phase = "held-command-window"
        try:
            existing = self.allocator.current_command_window()
            scope = nullcontext(existing) if existing is not None else self.allocator.command_window(
                "mps", purpose="Ultra held raw device state/CAS command envelope")
            with scope as window:
                self._window = window
                try: yield self
                finally: self._window = None
        finally: self._phase = None

    def _check(self, value, binding):
        if (not self.active or self._window is None or not self._window.active
                or self._window.thread != threading.get_ident()
                or current_device_activity() is not self.scope
                or not self.allocator.storage_frozen(value)):
            raise RuntimeError("callback-free GPU state read requires its held workspace and all-source fence")
        header, actual = _descriptor(value)
        if actual != binding: raise RuntimeError("GPU source geometry/storage/version changed across its held read")
        return header

    def binding(self, value):
        return _descriptor(value)[1]

    def header(self, value):
        return _descriptor(value)[0]

    def chunks(self, value, *, binding):
        self._check(value, binding)
        if self._streaming:
            raise RuntimeError("cannot reenter an active shared device readback stream")
        self._streaming = True
        try: yield from self._chunks(value, binding=binding)
        finally: self._streaming = False

    def _chunks(self, value, *, binding):
        global _DIRECT_GATHER_READY
        width = _DTYPES[value.dtype][1]
        shape, strides, base = tuple(value.shape), tuple(value.stride()), value.storage_offset()
        # Only pure metadata views of already-owned storage are made here.
        with torch._C._DisableTorchDispatch(), torch._C.DisableTorchFunction():
            source = value.detach().as_strided((value.untyped_storage().nbytes() // width,), (1,), 0).view(torch.uint8)
        elements = max(1, self.chunk_bytes // width)
        total = math.prod(shape)
        direct_extent = None
        for start in range(0, total, elements):
            self._check(value, binding)
            # A generator may resume inside a narrowed request scope. Read
            # policy before either optional qualification, not before yield.
            accelerated = acceleration_enabled()
            if accelerated and direct_extent is None:
                direct_extent = (_DIRECT_READBACK_RUNTIME and binding[5] in (torch.float32, torch.uint8, torch.int64)
                    and self.chunk_bytes == 65536
                    and 4 * 65536 <= total * width <= binding[1] - base * width
                    and not (base * width) & 3)
            # C partial's inner getter does not emit the new C_CALL event
            # that a profiler could otherwise observe before we decline.
            if (accelerated and direct_extent and total - start >= elements
                    and sys.gettrace is _DIRECT_TRACE and sys.getprofile is _DIRECT_PROFILE
                    and _direct_trace() is None and _direct_profile() is None
                    and _contiguous_layout(shape, strides) and _direct_readback_clear(self, source, binding)):
                # PyTorch's pinned equal-dtype, equal-stride, aligned byte copy
                # blocks until the existing CPU buffer is ready. Keep this
                # inside the same admitted command window and source fence.
                offset = (base + start) * width
                byte_count = 65536
                def read_direct(_device):
                    self.out_cpu[:byte_count].copy_(source[offset:offset + byte_count], non_blocking=False)
                self._window.execute(read_direct)
                self.allocator.record_transfer(byte_count, kind="activation")
                self._check(value, binding)
                yield self.out_cpu[:byte_count].numpy().tobytes()
                continue
            count = None
            if (accelerated and _DIRECT_READBACK_RUNTIME and sys.gettrace is _DIRECT_TRACE and sys.getprofile is _DIRECT_PROFILE
                    and _direct_trace() is None and _direct_profile() is None
                    and sys.version_info[:3] == (3, 11, 9) and getattr(sys, "monitoring", None) is None):
                count = _bulk_gather_offsets(self.offset_array, shape, strides, base, width, start, total, elements, binding[1])
            if count is None:
                count = 0
                for ordinal in range(start, min(math.prod(shape), start + elements)):
                    cursor, offset = ordinal, base
                    for length, stride in zip(reversed(shape), reversed(strides)):
                        offset += (cursor % length) * stride; cursor //= length
                    for byte in range(width):
                        self.offset_array[count] = offset * width + byte; count += 1
            def read(_device):
                self.offset_gpu[:count].copy_(self.offset_cpu[:count])
                self.library.ultra_owned_tensor_bytes(self.out_gpu, source, self.offset_gpu, threads=count)
                self.out_cpu[:count].copy_(self.out_gpu[:count])
            self._window.execute(read)
            self.allocator.record_transfer(count * 9, kind="activation")
            # The first literal dispatch still owns lazy pipeline creation and
            # its errors. Only a completed original gather permits bypassing it.
            if self.library is _DIRECT_GATHER_LIBRARY and _DIRECT_GATHER_LIBRARY is not None:
                _DIRECT_GATHER_READY = self.library
            self._check(value, binding)
            yield self.out_cpu[:count].numpy().tobytes()
        self._check(value, binding)

    def digest(self, value, *, binding):
        result = hashlib.sha256()
        for chunk in self.chunks(value, binding=binding): result.update(chunk)
        return result.hexdigest()

    def byte_source(self, value, *, binding):
        header = self._check(value, binding)
        return ByteSource(header["bytes"], lambda: self.chunks(value, binding=binding))

    def _retire(self):
        self.active = False
        self.offset_gpu = self.out_gpu = self.offset_cpu = self.out_cpu = self.offset_array = self.library = None
        if self._lease is not None: self._retired.append(self._lease); self._lease = None

    def _retry_retired(self):
        while self._retired:
            try: self._retired[0].release(); self._retired.pop(0)
            except BaseException as error:
                error.retirement_owner = self
                raise

    def retry_cleanup(self):
        if self._phase is not None or self._streaming: raise RuntimeError("cannot reenter a held device workspace")
        self._phase = "cleanup"
        try: self._retry_retired()
        finally: self._phase = None

    def __exit__(self, kind, error, traceback):
        if self._phase is not None or self._streaming:
            error = RuntimeError("cannot close a held device workspace command window or active stream")
            error.retirement_owner = self
            raise error
        self._phase = "close"
        try: self._retire(); self._retry_retired()
        finally: self._phase = None
        return False


class _OptionalCompositeReadWorkspace:
    """One bounded CPU byte window plus held, zero-output SDK promises.

    Optional retained pages are contiguous and already owned; native activity
    may also have strided aliases. Reading either needs no Metal shader,
    device-side gather or full CPU restoration. Fixed physical byte aliases
    and blocking copies into prepaid CPU storage run inside the final window.
    """
    def __init__(self, resources, records, allocator, *, chunk_bytes):
        self.resources, self.records, self.allocator = resources, records, allocator
        self.chunk_bytes = chunk_bytes
        self.active, self._phase, self._window, self._streaming = False, None, None, False
        self.scope, self._thread = current_device_activity(), threading.get_ident()
        self._lease, self._out_cpu, self._metal, self._native_window = None, None, None, None
        self._retired, self._retired_device = [], []
        self._flat, self._sources = {}, {}

    def __enter__(self):
        if self.active or self._phase is not None or self._retired or self._retired_device:
            raise RuntimeError("optional source workspace is active or awaiting original cleanup")
        self._phase = "prepare"
        try:
            _allocator, owners = _source_owners(self.resources, tuple(value for _path, value in self.records))
            if _allocator is not self.allocator:
                raise RuntimeError("optional source workspace changed its real host allocator")
            self._sources = {id(value): owner for owner, values in owners.items() for value in values}
            self._lease = self.resources.acquire(65536 + self.chunk_bytes * 4 + len(self.records) * 2048,
                "Ultra bounded optional retained-page read/CAS workspace")
            with torch._C._DisableTorchDispatch(), torch._C.DisableTorchFunction():
                self._out_cpu = torch.empty((self.chunk_bytes,), dtype=torch.uint8, device="cpu")
                for _path, value in self.records:
                    if value.device.type in OPTIONAL_STORAGE_BACKENDS:
                        # view is a storage alias or raises; no reshape/contiguous
                        # materialization or dtype conversion is permitted here.
                        self._flat[id(value)] = value.detach().as_strided(
                            (value.untyped_storage().nbytes() // value.element_size(),), (1,), 0).view(torch.uint8)
            if any(value.device.type == "mps" for _path, value in self.records):
                self._metal = UltraDeviceReadWorkspace(self.resources, chunk_bytes=self.chunk_bytes)
                self._metal.__enter__()
            self.active = True
            return self
        except BaseException:
            self._retire(); self._retry_retired()
            raise
        finally: self._phase = None

    def bind_idle_scope(self):
        current = current_device_activity()
        if (self._thread != threading.get_ident()
                or current is not None and current.allocator is not self.allocator):
            raise RuntimeError("optional source read cannot borrow another thread or native host")
        if current is not self.scope:
            if self._window is not None or self._phase is not None or self._streaming:
                raise RuntimeError("cannot rebind an active optional source validation window")
            self.scope = current
            if self._metal is not None:
                if current is None: raise RuntimeError("mixed MPS source lost its actual activity scope")
                self._metal.scope = current

    @contextmanager
    def admitted(self):
        if not self.active or self._phase is not None:
            raise RuntimeError("optional source CAS requires its prepared idle byte workspace")
        self.bind_idle_scope()
        self._phase = "held-byte-read"
        owner, leases, failure, locked, began = None, [], None, False, False
        try:
            devices = sorted({str(value.device) for _path, value in self.records
                if value.device.type in OPTIONAL_STORAGE_BACKENDS and self._sources[id(value)] is not self.allocator})
            if devices:
                # This is the actual current policy's registered byte owner.
                # Source lifetimes may be older; their separate fences remain
                # held until the family retires. No ownership is borrowed.
                owner = self.allocator.manager.optional_storage_owner()
                owner._lock.acquire()
                locked = True
                owner._begin()
                began = True
                for device in devices:
                    leases.append(owner._reserve(0, device, "Ultra held optional source byte-read envelope", byte_storage=True,
                        read_only_envelope=True))
            with ExitStack() as windows:
                native = tuple(value for _path, value in self.records
                    if value.device.type in OPTIONAL_STORAGE_BACKENDS and self._sources[id(value)] is self.allocator)
                if native:
                    target = self.allocator.native_target(native[0].device)
                    if any(self.allocator.native_target(value.device) != target for value in native):
                        raise RuntimeError("native source family crossed its selected execution device")
                    existing = self.allocator.current_command_window()
                    self._native_window = windows.enter_context(nullcontext(existing) if existing is not None
                        else self.allocator.command_window(target, purpose="Ultra held native source byte-read envelope"))
                if self._metal is not None: windows.enter_context(self._metal.admitted())
                self._window = self
                try: yield self
                finally: self._window, self._native_window = None, None
        finally:
            for lease in reversed(leases):
                try:
                    lease.release()
                    owner._leases.pop(lease.native.token, None)
                except BaseException as error:
                    self._retired_device.append((owner, lease))
                    failure = failure or error
            if began:
                owner._busy = False
            if locked:
                owner._lock.release()
            self._phase = None
            if failure is not None:
                failure.retirement_owner = self
                raise failure

    def _check(self, value, binding):
        owner = self._sources.get(id(value))
        if (not self.active or self._window is not self or self._thread != threading.get_ident()
                or current_device_activity() is not self.scope or owner is None
                or owner._closed or not owner.storage_frozen(value)):
            raise RuntimeError("optional source bytes require their exact held family and storage fence")
        if owner is self.allocator and value.device.type in OPTIONAL_STORAGE_BACKENDS and (
                self._native_window is None or not self._native_window.active
                or self._native_window.thread != threading.get_ident()):
            raise RuntimeError("native source bytes lost their same-owner command envelope")
        header, current = _descriptor(value)
        if current != binding:
            raise RuntimeError("optional source geometry/storage/version changed before publication")
        return header

    def chunks(self, value, *, binding):
        self._check(value, binding)
        if self._streaming:
            raise RuntimeError("cannot reenter an active optional source byte stream")
        self._streaming = True
        try:
            if value.device.type == "mps":
                yield from self._metal.chunks(value, binding=binding)
                return
            width = _DTYPES[value.dtype][1]
            elements = max(1, self.chunk_bytes // width)
            source = self._flat[id(value)]
            for start in range(0, value.numel(), elements):
                self._check(value, binding)
                count = min(elements, value.numel() - start)
                # These exact operations have preallocated output storage and
                # do not invoke Torch activity's neural allocation machinery.
                def read(_device):
                    with torch._C._DisableTorchDispatch(), torch._C.DisableTorchFunction():
                        outgoing = self._out_cpu[:count * width]
                        _copy_logical_bytes(value, source, outgoing, start, count, width)
                        return outgoing.numpy().tobytes()
                data = (self._native_window.execute(read) if self._sources[id(value)] is self.allocator
                    else read(None))
                self._check(value, binding)
                yield data
            self._check(value, binding)
        finally: self._streaming = False

    def digest(self, value, *, binding):
        result = hashlib.sha256()
        for chunk in self.chunks(value, binding=binding): result.update(chunk)
        return result.hexdigest()

    def byte_source(self, value, *, binding):
        header = self._check(value, binding)
        return ByteSource(header["bytes"], lambda: self.chunks(value, binding=binding))

    def _retire(self):
        self.active = False
        self._out_cpu, self._flat, self._sources = None, {}, {}
        if self._metal is not None:
            self._metal.__exit__(None, None, None)
            self._metal = None
        if self._lease is not None:
            self._retired.append(self._lease); self._lease = None

    def _retry_retired(self):
        while self._retired_device:
            owner, lease = self._retired_device[0]
            with owner._lock:
                lease.release(); owner._leases.pop(lease.native.token, None)
            self._retired_device.pop(0)
        while self._retired:
            self._retired[0].release(); self._retired.pop(0)

    def retry_cleanup(self):
        if self._phase is not None or self._streaming:
            raise RuntimeError("cannot retire an active optional source byte-read window")
        self._retry_retired()

    def __exit__(self, kind, error, traceback):
        if self._phase is not None or self._streaming:
            raise RuntimeError("cannot close an active optional source byte-read window")
        self._retire(); self._retry_retired()
        return False


class UltraDeviceTensorFamily:
    """Exact addressed leaves, one persistent workspace, explicit final window.

    The typed family owner supplies its COMPLETE addressed leaf inventory and
    rechecks that inventory at publication. This is not a generic attribute
    crawler. Source storages are frozen before the first resource callback.
    Final digest/chunks are callback-free inside validation_window(); ordinary
    Store streaming may enter temporary windows before that final window.
    """
    def __init__(self, resources, records, *, chunk_bytes=65536):
        if type(records) not in (tuple, list) or len(records) > 4096:
            raise ValueError("device source family needs a bounded exact addressed inventory")
        self.resources, self.records, self.chunk_bytes = resources, records, chunk_bytes
        self.active, self._fence, self._lease, self.workspace = False, None, None, None
        self._pins, self._bindings, self._closure, self._retired = None, {}, None, []
        self._values = {}
        self._held_window = None
        self._device_retirement = None
        self._phase, self._closed = None, False
        self._thread = None
        self._has_optional = False
        self._uses_composite = False

    @staticmethod
    def _address(path):
        if (type(path) is not tuple or not 1 <= len(path) <= 24 or
                any(type(part) is not str or not part or len(part) > 2048 for part in path)):
            raise ValueError("device source leaf address is not a closed bounded path")
        return path

    def _inventory(self, records):
        result, paths = [], set()
        for record in records:
            if type(record) not in (tuple, list) or len(record) != 2: raise ValueError("device source leaf inventory is malformed")
            path, value = record; self._address(path)
            if path in paths: raise ValueError("device source leaf inventory repeats an address")
            paths.add(path)
            _header, binding = _descriptor(value)
            result.append((path, id(value), binding))
        return tuple(result)

    def __enter__(self):
        if (self.active or self._closed or self._phase is not None or self._retired
                or self.workspace is not None or self._device_retirement is not None or self._fence is not None):
            raise RuntimeError("device source family is active, closed or awaiting cleanup")
        self._phase = "prepare"
        try:
            self._thread = threading.get_ident()
            self.allocator = _source_allocator(self.resources)
            inventory = self._inventory(self.records)
            self._has_optional = any(value.device.type in OPTIONAL_STORAGE_BACKENDS for _path, value in self.records)
            self._uses_composite = self._has_optional or not inventory
            self._fence = freeze_device_tensors(self.resources, tuple(value for _path, value in self.records))
            self._pins = self._fence.__enter__()
            self._lease = self.resources.acquire(16384 + len(inventory) * 2048 +
                sum(len(part.encode()) * 8 for path, _identity, _binding in inventory for part in path),
                "Ultra frozen addressed GPU tensor-source metadata")
            if self._inventory(self.records) != inventory: raise RuntimeError("device source closure changed during preparation")
            self._bindings = {id(value): binding for (_path, value), (_address, _identity, binding) in zip(self.records, inventory)}
            self._values = {id(value): value for _path, value in self.records}
            self._closure = inventory
            self.workspace = (_OptionalCompositeReadWorkspace(self.resources, self.records, self.allocator, chunk_bytes=self.chunk_bytes)
                if self._uses_composite
                else UltraDeviceReadWorkspace(self.resources, chunk_bytes=self.chunk_bytes))
            self.workspace.__enter__()
            self.active = True
            return self
        except BaseException:
            self._close()
            raise
        finally: self._phase = None

    def assert_closure(self, records):
        if not self.active or self._inventory(records) != self._closure:
            raise RuntimeError("device source closure changed, replaced or omitted a frozen addressed leaf")

    def _binding(self, value):
        if not self.active or id(value) not in self._bindings:
            raise RuntimeError("device source bytes are outside their held exact family")
        return self._bindings[id(value)]

    @contextmanager
    def validation_window(self):
        if not self.active: raise RuntimeError("device source family is closed")
        self._bind_idle_scope()
        if self.workspace._window is not None:
            yield self
        else:
            with self.workspace.admitted(): yield self

    @contextmanager
    def hold_validation_window(self):
        """Start final CAS window, retained until THIS FAMILY closes.

        The caller enters this only after all GPU captures/workspaces exist.
        Keeping it through the source owner's retirement avoids a new quota
        admission for post-yield validation after the authoritative CAS.
        """
        if not self.active: raise RuntimeError("device source family is closed")
        self._bind_idle_scope()
        if self._held_window is None:
            context = self.workspace.admitted()
            context.__enter__()
            self._held_window = context
        yield self

    def _bind_idle_scope(self):
        """A new same-host app slice may read an existing frozen source.

        This changes no tensor, storage pin, source binding or device owner.
        It is pure metadata and is never an escape from an in-flight stream
        or final command window, nor a transfer to a worker thread.
        """
        if type(self.workspace) is _OptionalCompositeReadWorkspace:
            self.workspace.bind_idle_scope()
            return
        current = current_device_activity()
        if (self._thread != threading.get_ident() or current is None
                or current.allocator is not self.allocator):
            raise RuntimeError("device source read cannot change its allocator owner or thread")
        if current is not self.workspace.scope:
            if self.workspace._window is not None or self.workspace._phase is not None or self.workspace._streaming:
                raise RuntimeError("cannot rebind an active device source stream or final window")
            self.workspace.scope = current

    def contains_tensor(self, value):
        return self.active and type(value) is torch.Tensor and id(value) in self._bindings

    def digest(self, value):
        binding = self._binding(value)
        return self.workspace.digest(value, binding=binding)
    def chunks(self, value):
        binding = self._binding(value)
        return self.workspace.chunks(value, binding=binding)

    def streaming_chunks(self, value):
        self._binding(value)
        if self.workspace._window is not None:
            yield from self.chunks(value)
        else:
            with self.validation_window(): yield from self.chunks(value)

    def tensor_record(self, value):
        binding = self._binding(value)
        header, actual = _descriptor(value)
        if actual != binding: raise RuntimeError("device captured Tensor metadata changed")
        identity = id(value)
        # The exported ByteSource retains an owner+token, NOT a Tensor. A
        # retained encoded tree cannot keep retired captured GPU storage alive.
        return {"dtype": header["dtype"], "shape": header["shape"], "endianness": "little",
            "data": ByteSource(header["bytes"], lambda: self._stream_identity(identity))}

    def _stream_identity(self, identity):
        if not self.active or identity not in self._values:
            raise RuntimeError("device source bytes are outside their held exact family")
        yield from self.streaming_chunks(self._values[identity])

    def _close(self):
        failure = None
        if self._device_retirement is not None:
            # Repeating close cannot acknowledge an earlier uncertain device
            # retirement or discard its frozen source closure. Only explicit
            # retry_cleanup may finish that controller-owned ledger operation.
            from .ultra_device_resources import UltraDeviceCustodyError
            failure = UltraDeviceCustodyError(self, 1)
        if self._held_window is not None:
            try: self._held_window.__exit__(None, None, None)
            except BaseException as error:
                self._device_retirement = getattr(error, "retirement_owner", None)
                failure = error
            finally: self._held_window = None
        if self.workspace is not None:
            try: self.workspace.__exit__(None, None, None)
            except BaseException as error: failure = failure or error
            else: self.workspace = None
        self.active = False
        if self._lease is not None: self._retired.append(self._lease); self._lease = None
        while self._retired:
            try: self._retired[0].release(); self._retired.pop(0)
            except BaseException as error: failure = failure or error; break
        if failure is not None:
            failure.retirement_owner = self
            raise failure
        if self._fence is not None and self._pins is not None:
            self._fence.__exit__(None, None, None); self._fence, self._pins = None, None
        else: self._fence = None
        # A closed boundary object may remain in a receipt/test/user variable.
        # Its addressed inventory must not keep captured GPU states alive.
        self.records, self._bindings, self._values, self._closure = (), {}, {}, None
        self._closed = True

    def retry_cleanup(self):
        if self._phase is not None: raise RuntimeError("cannot reenter a device source family")
        self._phase = "cleanup"
        try:
            from .ultra_device_activity import UltraDeviceActivity
            current = current_device_activity()
            if current is not None and current.allocator is not self.allocator:
                raise RuntimeError("device source cleanup cannot borrow a foreign allocator")
            with (nullcontext(current) if current is not None or self._uses_composite else UltraDeviceActivity(self.allocator)):
                if self._device_retirement is not None:
                    self._device_retirement.retry_cleanup()
                    self._device_retirement = None
                self._close()
        finally: self._phase = None

    def __exit__(self, kind, error, traceback):
        if self._phase is not None: raise RuntimeError("cannot close an active device source family")
        self._phase = "close"
        try: self._close()
        finally: self._phase = None
        return False


__all__ = ["UltraDeviceTensorRead", "UltraDeviceReadWorkspace", "UltraDeviceTensorFamily", "freeze_device_tensors"]
