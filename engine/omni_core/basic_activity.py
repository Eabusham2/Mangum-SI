"""Bounded logical CPU F32 activity framing, not learned state/authority.

Canonical Basic byte streams still use their existing exact contiguous U8
binding. These helpers describe live last-axis activity, including positive
strides and broadcast zero strides; a caller must own/pin/fence the sources
and pre-admit the supplied raw window before invoking the byte reader.
"""
from __future__ import annotations

import ctypes
import hashlib
import platform
import sys
import threading

import torch

from .acceleration import acceleration_enabled
from .basic_ternary_layout import MAX_SAFE_INTEGER
from .execution_instrumentation import python_callbacks_clear
from .jsonl_span_runtime import profile as _profile, trace as _trace
from .trusted_backend_extensions import ordinary_native_observers_qualified


_STRIDE_VIEW = None
_MEMMOVE = ctypes.memmove
_MEMMOVE_ARGS, _MEMMOVE_RESULT = _MEMMOVE.argtypes, _MEMMOVE.restype
_DATA_PTR = torch.Tensor.data_ptr
_FUNCTION_MODE = getattr(torch._C, "_is_torch_function_mode_enabled", None)
_MEMORYVIEW = memoryview
_SHA = hashlib.sha256
_SHA_TYPE = type(_SHA())


def initialize_basic_stride_reader():
    """Optional runtime binding, before the frozen worker accepts requests."""
    global _STRIDE_VIEW
    if _STRIDE_VIEW is not None:
        return True
    if (sys.implementation.name != "cpython" or sys.version_info[:3] != (3, 11, 9)
            or sys.platform != "darwin" or sys.byteorder != "little"
            or platform.machine() != "arm64" or torch.__version__ != "2.10.0"
            or _FUNCTION_MODE is None or threading.current_thread() is not threading.main_thread()
            or not ordinary_native_observers_qualified() or not python_callbacks_clear(_STRIDE_CODES)):
        return False
    try:
        # Indexing creates a private signature, not an edit to Python's loader.
        # PyDLL holds the GIL during the call; PyBUF_READ never exports writes.
        read = ctypes.pythonapi["PyMemoryView_FromMemory"]
        read.argtypes = arguments = (ctypes.c_void_p, ctypes.c_ssize_t, ctypes.c_int)
        read.restype = ctypes.py_object
        if memoryview(b"\0" * 4).cast("I").itemsize != 4:
            return False
    except InterruptedError:
        raise
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError, MemoryError):
        return False
    _STRIDE_VIEW = (read, arguments)
    return True


def activity_binding(value, *, allow_grad=False):
    if (type(value) is not torch.Tensor or value.device.type != "cpu" or value.dtype != torch.float32
            or value.layout != torch.strided or value.is_conj() or value.is_neg() or value.ndim < 1
            or not allow_grad and value.requires_grad or any(stride < 0 for stride in value.stride())):
        raise ValueError("Basic activity requires actual dense CPU F32 last-axis storage")
    shape, strides = tuple(value.shape), tuple(value.stride())
    total = 1
    for extent in shape:
        if (type(extent) is not int or not 0 <= extent <= MAX_SAFE_INTEGER
                or extent and total > MAX_SAFE_INTEGER // extent):
            raise ValueError("Basic activity needs exact safe logical extents")
        total *= extent
    if total > MAX_SAFE_INTEGER // 4:
        raise ValueError("Basic logical activity bytes exceed exact safe arithmetic")
    storage = value.untyped_storage()
    # Preserve the original input binding's shape position for saved-state
    # comparisons. No detached alias can escape storage/version framing.
    return (storage._cdata, storage.nbytes(), value.data_ptr(), shape, strides,
        value.storage_offset(), int(value._version), bool(value.requires_grad))


def activity_geometry(value, width, *, allow_grad=False):
    binding = activity_binding(value, allow_grad=allow_grad)
    if type(width) is not int or width < 1 or binding[3][-1] != width:
        raise ValueError("Basic last-axis activity does not match its actual matrix width")
    samples = value.numel() // width
    return binding[3][:-1], samples


def logical_digest(value, window, address):
    """Raw logical bytes in <=len(window) runs; no Tensor/CPU clone."""
    binding = activity_binding(value, allow_grad=True)
    return _logical_bytes(value, window, address, 4, binding=binding)


_VISION_TILE_BYTES = 256
_VISION_WORDS = ((1 << (_VISION_TILE_BYTES * 8)) - 1) // ((1 << 32) - 1)
_VISION_MAGNITUDE = 0x7fffffff * _VISION_WORDS
_VISION_SIGN = 0x80000000 * _VISION_WORDS
_VISION_BIAS = (0x80000000 - 0x6f800000 - 1) * _VISION_WORDS


def _bounded_vision_words(run):
    # Each binary32 lane gets its own carry test: after removing its sign,
    # adding the bias sets bit 31 iff magnitude exceeds 0x6f800000 (2^96).
    # The largest possible lane sum is 0x907ffffe, so no carry can reach
    # the next lane. Absent high lanes in a short last tile behave as zeros.
    for start in range(0, len(run), _VISION_TILE_BYTES):
        words = int.from_bytes(run[start:start + _VISION_TILE_BYTES], "little")
        if ((words & _VISION_MAGNITUDE) + _VISION_BIAS) & _VISION_SIGN:
            return False
    return True


class _VisionDigest:
    """The existing logical hash plus a bounded non-floating input proof."""
    __slots__ = ("hash", "bounded")

    def __init__(self):
        self.hash = hashlib.sha256()
        self.bounded = True

    def update(self, run):
        self.hash.update(run)
        if self.bounded:
            # Only bounded integer scratch; no second activity buffer or FP
            # conversions (including for signaling NaNs).
            self.bounded = _bounded_vision_words(run)

    def digest(self):
        return self.hash.digest()


def logical_vision_digest(value, window, address):
    """Check the exact same already-filled F32 runs without another buffer."""
    if sys.byteorder != "little":
        return logical_digest(value, window, address), False
    activity_binding(value, allow_grad=True)
    proof = _VisionDigest()
    return _logical_bytes(value, window, address, 4, digest=proof), proof.bounded


def indices_binding(value):
    """Exact original integer IDs, including scalar/empty/strided indices."""
    if (type(value) is not torch.Tensor or value.device.type != "cpu" or value.dtype not in (torch.int32, torch.int64)
            or value.layout != torch.strided or value.is_conj() or value.is_neg() or value.requires_grad
            or any(stride < 0 for stride in value.stride())):
        raise ValueError("Basic table IDs require original dense CPU I32/I64 storage")
    shape, total = tuple(value.shape), 1
    for extent in shape:
        if (type(extent) is not int or not 0 <= extent <= MAX_SAFE_INTEGER
                or extent and total > MAX_SAFE_INTEGER // extent):
            raise ValueError("Basic table index extents exceed exact arithmetic")
        total *= extent
    if total > MAX_SAFE_INTEGER // value.element_size(): raise ValueError("Basic table ID bytes exceed exact arithmetic")
    storage = value.untyped_storage()
    return (storage._cdata, storage.nbytes(), value.data_ptr(), shape, tuple(value.stride()),
        value.storage_offset(), int(value._version), str(value.dtype))


def indices_digest(value, window, address):
    indices_binding(value)
    return _logical_bytes(value, window, address, value.element_size())


def _logical_bytes(value, window, address, element_bytes, *, digest=None, binding=None):
    if (type(window) is not bytearray or not element_bytes <= len(window) <= 65536 or len(window) % element_bytes
            or type(address) is not int or ctypes.addressof(ctypes.c_ubyte.from_buffer(window)) != address):
        raise ValueError("Basic logical reader lost its exact prepaid raw-byte window")
    digest = hashlib.sha256() if digest is None else digest
    block = len(window) // element_bytes
    if value.numel() == 0: return digest.digest()
    if value.is_contiguous():
        for start in range(0, value.numel(), block):
            count = min(block, value.numel() - start)
            ctypes.memmove(address, value.data_ptr() + start * element_bytes, count * element_bytes)
            digest.update(memoryview(window)[:count * element_bytes])
        return digest.digest()
    shape, strides = tuple(value.shape), tuple(value.stride())
    columns, rows = shape[-1], value.numel() // shape[-1]
    candidate = _STRIDE_VIEW if acceleration_enabled() else None
    use_stride_reader = (candidate is not None and binding is not None
        and _profile() is None and _trace() is None and len(window) == 65536
        and hashlib.sha256 is _SHA and type(digest) is _SHA_TYPE and element_bytes == 4
        and len(shape) == 4 and shape[:3] == (1, 3, columns) and columns in (16, 32, 64)
        and strides[1:] == (1, columns * 3, 3) and binding[3] == shape and binding[4] == strides
        and not binding[7] and binding[2] % 4 == 0 and 0 <= binding[5]
        and (binding[5] + rows * columns) * 4 <= binding[1]
        and (address + len(window) <= binding[2] or binding[2] + rows * columns * 4 <= address))
    for row in range(rows):
        remainder, offset = row, 0
        for axis in range(len(shape) - 2, -1, -1):
            remainder, coordinate = divmod(remainder, shape[axis])
            offset += coordinate * strides[axis]
        for start in range(0, columns, block):
            count = min(block, columns - start)
            if strides[-1] == 1:
                ctypes.memmove(address, value.data_ptr() + (offset + start) * element_bytes, count * element_bytes)
            else:
                read = None
                if (use_stride_reader and _profile() is None and _trace() is None
                        and _STRIDE_VIEW is candidate and ctypes.memmove is _MEMMOVE and memoryview is _MEMORYVIEW
                        and _MEMMOVE.argtypes is _MEMMOVE_ARGS and _MEMMOVE.restype is _MEMMOVE_RESULT
                        and _MEMMOVE.errcheck is None and torch.Tensor.data_ptr is _DATA_PTR
                        and torch._C._is_torch_function_mode_enabled is _FUNCTION_MODE and not _FUNCTION_MODE()
                        and ordinary_native_observers_qualified() and python_callbacks_clear(_STRIDE_CODES)):
                    borrow, args = candidate
                    if (borrow.argtypes is args and borrow.restype is ctypes.py_object and borrow.errcheck is None
                            and value.data_ptr() == binding[2]):
                        read = borrow
                if read is not None:
                    try:
                        # Move raw 32-bit words, not floats. The read-only view
                        # stays inside the original storage, and CPython's copy
                        # uses at most one 256-byte overlap staging row.
                        pointer = binding[2] + (offset + start * 3) * 4
                        source = read(pointer, (1 + (count - 1) * 3) * 4, 0x100)
                        memoryview(window).cast("I")[:count] = source.cast("I")[::3]
                    except MemoryError:
                        read = None
                    finally:
                        source = None
                if read is None:
                    for index in range(count):
                        ctypes.memmove(address + index * element_bytes,
                            value.data_ptr() + (offset + (start + index) * strides[-1]) * element_bytes, element_bytes)
            digest.update(memoryview(window)[:count * element_bytes])
    return digest.digest()


_STRIDE_CODES = (_logical_bytes.__code__, logical_digest.__code__, initialize_basic_stride_reader.__code__)


__all__ = ["activity_binding", "activity_geometry", "logical_digest", "indices_binding", "indices_digest"]


if __package__:
    from .exact_prefix_reuse import register_native_pure_helpers as _register_pure_helpers
    _register_pure_helpers(globals())
