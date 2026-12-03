"""Bounded exact Standard activity reads on the original execution device.

Only bytes are read back. Neural computation, state and learned owners never
move to another backend. The read-only dispatch fence exists for one digest,
not across an invocation yield or another thread's work.
"""
from __future__ import annotations

import hashlib
import sys
import threading
import types
from contextlib import contextmanager

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from .accelerator_storage import OPTIONAL_STORAGE_BACKENDS, synchronize_optional_device


CHUNK_BYTES = 65536


def _binding(value):
    if (type(value) is not torch.Tensor or value.device.type not in {"cpu", "mps", "cuda"} | OPTIONAL_STORAGE_BACKENDS
            or value.layout != torch.strided or value.is_conj() or value.is_neg()
            or any(stride < 0 for stride in value.stride())):
        raise ValueError("Standard exact source has unsupported storage/device semantics")
    return (id(value), value.untyped_storage()._cdata, value.untyped_storage().nbytes(),
        str(value.device), str(value.dtype), tuple(value.shape), tuple(value.stride()),
        value.storage_offset(), int(value._version))


def _tensors(value):
    if isinstance(value, torch.Tensor): yield value
    elif type(value) in (tuple, list):
        for child in value: yield from _tensors(child)
    elif type(value) is dict:
        for child in value.values(): yield from _tensors(child)


class _ReadOnly(TorchDispatchMode):
    def __init__(self, storage):
        super().__init__()
        self.storages = frozenset(storage if type(storage) is tuple else (storage,))
    def __torch_dispatch__(self, function, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        for index, argument in enumerate(function._schema.arguments):
            if argument.alias_info is None or not argument.alias_info.is_write: continue
            value = args[index] if index < len(args) else kwargs.get(argument.name)
            if any(tensor.untyped_storage()._cdata in self.storages for tensor in _tensors(value)):
                raise RuntimeError("Standard original source is read-only during bounded validation")
        return function(*args, **kwargs)


@contextmanager
def _source_storage_fence(storages):
    # A joined Standard wave has already installed one actual read-only
    # mode on this lane. Nested reads must not change process-global Torch
    # presence flags while another lane is executing native operations.
    from .standard_best_work_cohort import current_standard_source_lane
    lane = current_standard_source_lane()
    with (lane.protect(storages) if lane is not None else _ReadOnly(storages)):
        yield


@contextmanager
def standard_source_read_fence(values):
    """Hold every selected activity storage before any resource callback."""
    values = tuple(values)
    before = tuple(_binding(value) for value in values)
    with _source_storage_fence(tuple(binding[1] for binding in before)):
        yield
        if tuple(_binding(value) for value in values) != before:
            raise ValueError("Standard selected source closure changed during validation")


def standard_runtime_source_bindings(runtime):
    """Existing native views only; no residency move, page read or clone."""
    result = []
    for name, node in runtime.named_modules():
        excluded = getattr(node, "_non_persistent_buffers_set", ())
        for key, value in node._buffers.items():
            if isinstance(value, torch.Tensor) and key not in excluded and key != "_autograd_trigger":
                result.append((name, "registered", key, value))
        pager = getattr(node, "_native_core_pager", None)
        owner = None if pager is None else pager._owners.get(node)
        if owner is not None:
            for key, value in owner.cold.items():
                if isinstance(value, torch.Tensor) and key not in excluded and key != "_autograd_trigger":
                    result.append((name, "cold", key, value))
    return tuple(result)


@contextmanager
def standard_runtime_source_fence(runtime):
    """Reuse the real learning admission fence for pure quota callbacks only."""
    before = standard_runtime_source_bindings(runtime)
    keys = tuple((name, role, key, id(value)) for name, role, key, value in before)
    with standard_source_read_fence(value for _name, _role, _key, value in before):
        yield
        if keys != tuple((name, role, key, id(value)) for name, role, key, value in standard_runtime_source_bindings(runtime)):
            raise RuntimeError("Standard original learned source bindings changed during admission")


class StandardRegionalTensorReader:
    """One prepaid CPU window with explicit, retryable shared custody."""
    def __init__(self, buffer, *, admit_device, lease=None):
        if (type(buffer) is not torch.Tensor or buffer.device.type != "cpu" or buffer.dtype != torch.uint8
                or tuple(buffer.shape) != (CHUNK_BYTES,) or not buffer.is_contiguous() or not callable(admit_device)):
            raise ValueError("Standard source validation needs its exact prepaid bounded window")
        self.buffer, self.admit_device, self.lease = buffer, admit_device, lease
        self._lock, self._reading, self._references = threading.RLock(), False, 1

    @classmethod
    def allocate(cls, policy):
        if policy is None or not callable(getattr(policy, "reserve_ram", None)):
            raise ValueError("Standard accelerator image needs its actual source resource policy")
        lease = policy.reserve_ram(CHUNK_BYTES, "Standard restored exact source validation window")
        if lease is None or not callable(getattr(lease, "release", None)):
            raise ValueError("Standard source validation did not acquire actual RAM custody")
        def admit(size, device):
            if getattr(policy, "device_resources", None) is None:
                raise ValueError("Standard source readback requires its actual device-resource authority")
            if device.type in OPTIONAL_STORAGE_BACKENDS:
                from .optional_packed_kernels import native_packed_capability
                if native_packed_capability(str(device), architecture="standard16") is None:
                    raise ValueError("Standard optional source requires its current qualified native packed consumer")
            policy.require_device(device, size, "Standard exact source transfer command allowance")
        result = object.__new__(cls)
        result.buffer, result.admit_device, result.lease = None, admit, lease
        result._lock, result._reading, result._references = threading.RLock(), False, 1
        try:
            result.buffer = torch.empty(CHUNK_BYTES, dtype=torch.uint8, device="cpu")
            return result
        except BaseException as operation_error:
            try: result.close()
            except BaseException as cleanup_error:
                cleanup_error.operation_error = operation_error
                raise cleanup_error from operation_error
            raise

    @property
    def references(self):
        with self._lock: return self._references

    @property
    def reading(self):
        from .standard_best_work_cohort import current_standard_source_lane
        lane = current_standard_source_lane()
        if lane is not None:
            reader = lane.reader(self)
            if reader is not self: return reader.reading
        with self._lock: return self._reading

    @staticmethod
    def _raw_storage(value):
        width = value.element_size()
        storage = value.detach().as_strided((value.untyped_storage().nbytes() // width,), (1,), 0)
        return storage if value.device.type in OPTIONAL_STORAGE_BACKENDS else storage.view(torch.uint8)

    def _fragment_bytes(self, value, storage, start, count):
        if value.device.type in OPTIONAL_STORAGE_BACKENDS:
            width = value.element_size()
            if start % width or count % width:
                raise ValueError("optional Standard source fragment must retain exact element boundaries")
            self.buffer[:count].view(value.dtype).copy_(storage[start // width:(start + count) // width], non_blocking=False)
            synchronize_optional_device(torch, str(value.device))
            return self.buffer[:count]
        part = storage[start:start + count]
        if value.device.type == "cpu": return part
        self.buffer[:count].copy_(part, non_blocking=False)
        if value.device.type == "mps": torch.mps.synchronize()
        else: torch.cuda.synchronize(value.device)
        return self.buffer[:count]

    def retain(self):
        with self._lock:
            if self.buffer is None or self._references < 1: raise RuntimeError("Standard source reader is closed")
            self._references += 1
            return self

    def digest(self, value, *, _qualify_bulk_image=False):
        from .standard_best_work_cohort import current_standard_source_lane
        lane = current_standard_source_lane()
        if lane is not None:
            reader = lane.reader(self)
            if reader is not self: return reader.digest(value, _qualify_bulk_image=_qualify_bulk_image)
        if value is None: return hashlib.sha256(b"no-regional-cue").hexdigest()
        if _qualify_bulk_image is not False:
            # Bind the optional reader before the genuine admission can
            # call out. Never enroll replacements made by that admission.
            from .standard_image_source_read import update_dense_image_digest
        with self._lock:
            if self.buffer is None or self._reading: raise RuntimeError("Standard source reader is closed or reentered")
            expected = _binding(value)
            self._reading = True
            try:
                with _source_storage_fence((expected[1],)):
                    if value.device.type != "cpu": self.admit_device(CHUNK_BYTES, value.device)
                    if _binding(value) != expected: raise ValueError("Standard original device source changed during admission")
                    digest = hashlib.sha256(str((tuple(value.shape), str(value.dtype))).encode())
                    width, shape, strides = value.element_size(), tuple(value.shape), tuple(value.stride())
                    storage = self._raw_storage(value)
                    if _qualify_bulk_image is not False:
                        if update_dense_image_digest(self, value, storage, digest, expected, width, shape, strides,
                                _qualify_bulk_image):
                            if _binding(value) != expected:
                                raise ValueError("Standard original device source changed during validation")
                            return digest.hexdigest()
                    if value.is_contiguous():
                        runs = ((value.storage_offset() * width, value.numel() * width),)
                    else:
                        def logical_runs():
                            # A contiguous final dimension is one run; arbitrary
                            # remaining strides retain exact logical ordering.
                            length = max(1, shape[-1]) if shape and strides[-1] == 1 else 1
                            prefix = shape[:-1] if length != 1 else shape
                            prefix_strides = strides[:-1] if length != 1 else strides
                            for ordinal in range(value.numel() // length):
                                cursor, offset = ordinal, value.storage_offset()
                                for extent, stride in zip(reversed(prefix), reversed(prefix_strides)):
                                    offset += cursor % extent * stride; cursor //= extent
                                yield offset * width, length * width
                        runs = logical_runs()
                    for start, length in runs:
                        for offset in range(0, length, CHUNK_BYTES):
                            count = min(CHUNK_BYTES, length - offset)
                            digest.update(self._fragment_bytes(value, storage, start + offset, count).numpy().tobytes())
                    if _binding(value) != expected: raise ValueError("Standard original device source changed during validation")
                    return digest.hexdigest()
            finally: self._reading = False

    def column_digests(self, value):
        """Exact existing [batch] hashes in one bounded source-read wave.

        The caller already owns the selected-window identity metadata. Normal
        token rows use one transfer per <=64 KiB run, not one GPU command per
        token. No whole CPU window or accelerator gather is constructed.
        """
        from .standard_best_work_cohort import current_standard_source_lane
        lane = current_standard_source_lane()
        if lane is not None:
            reader = lane.reader(self)
            if reader is not self: return reader.column_digests(value)
        if type(value) is not torch.Tensor or value.ndim != 2 or value.shape[0] < 1:
            raise ValueError("Standard column identity needs its actual token matrix")
        with self._lock:
            if self.buffer is None or self._reading: raise RuntimeError("Standard source reader is closed or reentered")
            expected = _binding(value)
            self._reading = True
            try:
                with _source_storage_fence((expected[1],)):
                    if value.device.type != "cpu": self.admit_device(CHUNK_BYTES, value.device)
                    if _binding(value) != expected: raise ValueError("Standard token columns changed during admission")
                    header = str(((value.shape[0],), str(value.dtype))).encode()
                    if (_column_batch is not None and _column_batch.ENABLED and expected[5][1] >= 4096
                            and _column_batch._observer.profile() is None and _column_batch._observer.trace() is None):
                        result = _column_batch.maybe_labels(self, value, expected, header)
                        if result is not None:
                            return result
                    digests = [hashlib.sha256(header) for _column in range(value.shape[1])]
                    width = value.element_size()
                    storage = self._raw_storage(value)
                    capacity = CHUNK_BYTES // width if value.stride(1) == 1 else 1
                    for row in range(value.shape[0]):
                        for column in range(0, value.shape[1], capacity):
                            count = min(capacity, value.shape[1] - column)
                            start = (value.storage_offset() + row * value.stride(0) + column * value.stride(1)) * width
                            size = count * width
                            view = memoryview(self._fragment_bytes(value, storage, start, size).numpy())
                            for index in range(count): digests[column + index].update(view[index * width:(index + 1) * width])
                    if _binding(value) != expected: raise ValueError("Standard token columns changed during validation")
                    return tuple(digest.hexdigest() for digest in digests)
            finally: self._reading = False

    def close(self):
        with self._lock:
            if self._reading: raise RuntimeError("Standard source validation cannot retire during a read")
            if self._references > 1:
                self._references -= 1
                return
            if self._references == 0: return
            if self.lease is not None:
                try: self.lease.release()
                except BaseException as error:
                    error.retirement_owner = self
                    raise
                self.lease = None
            self.buffer, self._references = None, 0


__all__ = ["StandardRegionalTensorReader", "standard_source_read_fence", "CHUNK_BYTES",
    "standard_runtime_source_bindings", "standard_runtime_source_fence"]


# Snapshots from the original reader's definition site, not whichever
# functions a late first image request finds in its namespace.
from torch.utils import _python_dispatch as _BULK_DISPATCH
from torch import _ops as _BULK_OPS
_BULK_TENSOR = torch.Tensor
_BULK_SYNC = torch.mps.synchronize
_BULK_MODE_STACK = getattr(_BULK_DISPATCH, "_get_current_dispatch_mode_stack", None)
_BULK_PRE_DISPATCH = getattr(_BULK_OPS, "_len_torch_dispatch_stack_pre_dispatch", None)
_BULK_PRE_TLS = getattr(torch._C, "_dispatch_tls_is_dispatch_key_included", None)
_BULK_PRE_KEY = getattr(getattr(torch._C, "DispatchKey", None), "PreDispatch", None)
_BULK_FENCES = tuple((name, getattr(_BULK_DISPATCH, name, None))
    for name in ("_len_torch_dispatch_stack", "_get_dispatch_stack_at"))
_BULK_READER_METHODS = tuple((name, getattr(StandardRegionalTensorReader, name))
    for name in ("digest", "_raw_storage", "_fragment_bytes"))
_BULK_TENSOR_METHODS = tuple((name, getattr(_BULK_TENSOR, name))
    for name in ("__getitem__", "copy_", "view", "detach", "as_strided", "numpy", "untyped_storage"))
_BULK_READ_ONLY = _ReadOnly.__torch_dispatch__
_BULK_PYTHON_FUNCTIONS = tuple((fn, fn.__code__, fn.__defaults__, fn.__kwdefaults__,
        () if fn.__kwdefaults__ is None else tuple(fn.__kwdefaults__.items()))
    for fn in (_BULK_SYNC, _BULK_MODE_STACK, _BULK_PRE_DISPATCH, _BULK_READ_ONLY,
        *(method for _name, method in _BULK_READER_METHODS)) if type(fn) is types.FunctionType)


from .exact_prefix_reuse import _register_canonical_pure as _register_prefix_reader
_register_prefix_reader(StandardRegionalTensorReader, _ReadOnly)

_column_batch = None
if sys.platform == "darwin" and sys.version_info[:3] == (3, 11, 9) and torch.__version__ == "2.10.0":
    from . import standard_column_digest_batch as _column_batch


if __package__:
    from .exact_prefix_reuse import register_native_pure_helpers as _register_pure_helpers
    _register_pure_helpers(globals())
