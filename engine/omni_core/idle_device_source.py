"""Ordinary-tier exact idle GPU readback under its existing ResourcePolicy.

This is cooperative source/transfer custody, not an Ultra grant or OS memory
containment. Only one pre-admitted CPU window is retained; no decoded model or
GPU output clone is made. Strided source views are read in logical order.
"""
from contextlib import contextmanager
import hashlib
import threading

import torch
from torch.utils._python_dispatch import TorchDispatchMode


def _binding(value):
    if (type(value) is not torch.Tensor or value.device.type not in ("mps", "cuda")
            or value.layout != torch.strided or value.is_conj() or value.is_neg()
            or any(stride < 0 for stride in value.stride())):
        raise ValueError("ordinary idle GPU source has unsupported storage/stride semantics")
    return (id(value), value.untyped_storage()._cdata, value.untyped_storage().nbytes(),
        str(value.device), str(value.dtype), tuple(value.shape), tuple(value.stride()),
        value.storage_offset(), int(value._version))


def _tensors(value):
    if isinstance(value, torch.Tensor): yield value
    elif type(value) in (list, tuple):
        for child in value: yield from _tensors(child)
    elif type(value) is dict:
        for child in value.values(): yield from _tensors(child)


def canonical_execution_device(device):
    """Resolve PyTorch's current-device alias, never substitute a backend."""
    value = torch.device(device)
    if value.index is None and value.type == "mps": return torch.device("mps:0")
    if value.index is None and value.type == "cuda": return torch.device("cuda", torch.cuda.current_device())
    return value


class _ReadFence(TorchDispatchMode):
    def __init__(self, owner): self.owner = owner

    def __torch_dispatch__(self, function, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        for index, argument in enumerate(function._schema.arguments):
            alias = argument.alias_info
            if alias is None or not alias.is_write: continue
            value = args[index] if index < len(args) else kwargs.get(argument.name)
            for tensor in _tensors(value):
                if tensor.device.type != "cpu" and tensor.untyped_storage()._cdata in self.owner._storages:
                    raise RuntimeError("ordinary idle GPU source is held read-only through publication")
        return function(*args, **kwargs)


class StandardIdleDeviceSource:
    CHUNK_BYTES = 65536

    def __init__(self, policy, values, device):
        self.policy, self.device, self.thread = policy, canonical_execution_device(device), threading.get_ident()
        if self.device.type not in ("mps", "cuda"):
            raise ValueError("ordinary idle source requires its actual accelerator")
        if policy.device_resources is None:
            raise ValueError("ordinary idle GPU source requires its actual device-resource authority")
        self.values = tuple((tuple(path), value) for path, value in values)
        if not self.values or any(value.device != self.device for _path, value in self.values):
            raise ValueError("ordinary idle source cannot move to another backend")
        self.bindings = tuple((path, _binding(value)) for path, value in self.values)
        self._objects = {id(value): value for _path, value in self.values}
        self._storages = {value.untyped_storage()._cdata for _path, value in self.values}
        self._lease, self._buffer, self._fence, self._reading = None, None, None, False
        self.active = True
        try:
            self._fence = _ReadFence(self); self._fence.__enter__()
            self._lease = policy.reserve_ram(131072 + 4 * self.CHUNK_BYTES + len(self.values) * 2048,
                "ordinary idle bounded exact GPU source window")
            policy.require_device(self.device, self.CHUNK_BYTES,
                "ordinary idle bounded source transfer command allowance")
            self._buffer = torch.empty(self.CHUNK_BYTES, dtype=torch.uint8, device="cpu")
            self.assert_closure(self.values)
        except BaseException as error:
            try: self.close()
            except BaseException as cleanup_error:
                cleanup_error.operation_error = error
                raise cleanup_error from error
            raise

    def assert_closure(self, values):
        if not self.active or self.thread != threading.get_ident():
            raise RuntimeError("ordinary idle GPU source lost its exact active thread")
        if tuple((tuple(path), _binding(value)) for path, value in values) != self.bindings:
            raise ValueError("ordinary idle GPU source closure changed")

    @contextmanager
    def read_scope(self):
        self.assert_closure(self.values)
        if self._reading: raise RuntimeError("ordinary idle GPU source read cannot reenter")
        self._reading = True
        try: yield self
        finally: self._reading = False

    def digest(self, value):
        self.assert_closure(self.values)
        if not self._reading or self._objects.get(id(value)) is not value:
            raise RuntimeError("ordinary idle GPU digest requires its exact held read scope")
        digest, width = hashlib.sha256(), value.element_size()
        storage = value.detach().as_strided((value.untyped_storage().nbytes() // width,), (1,), 0).view(torch.uint8)
        shape, strides, count = tuple(value.shape), tuple(value.stride()), value.numel()
        if value.is_contiguous():
            start, remaining = value.storage_offset() * width, count * width
            for offset in range(0, remaining, self.CHUNK_BYTES):
                size = min(self.CHUNK_BYTES, remaining - offset)
                self._copy_hash(digest, storage, start + offset, size)
        else:
            # No GPU gather/index Tensor or whole contiguous clone. A strided
            # logical element contributes only its exact original storage run.
            for ordinal in range(count):
                cursor, offset = ordinal, value.storage_offset()
                for length, stride in zip(reversed(shape), reversed(strides)):
                    offset += (cursor % length) * stride; cursor //= length
                self._copy_hash(digest, storage, offset * width, width)
        self.assert_closure(self.values)
        return digest.hexdigest()

    def _copy_hash(self, digest, source, offset, size):
        with torch.no_grad(): self._buffer[:size].copy_(source[offset:offset + size], non_blocking=False)
        if self.device.type == "mps": torch.mps.synchronize()
        else: torch.cuda.synchronize(self.device)
        digest.update(self._buffer[:size].numpy().tobytes())

    def close(self):
        if self._reading: raise RuntimeError("ordinary idle GPU source cannot close during its read scope")
        if self.thread != threading.get_ident(): raise RuntimeError("ordinary idle GPU source must retire on its original thread")
        if self._fence is not None:
            self._fence.__exit__(None, None, None); self._fence = None
        self._buffer = None
        if self._lease is not None:
            try: self._lease.release()
            except BaseException as error:
                error.retirement_owner = self
                raise
            self._lease = None
        self.active = False
        self.values, self._objects, self._storages = (), {}, set()

    retry_cleanup = close

