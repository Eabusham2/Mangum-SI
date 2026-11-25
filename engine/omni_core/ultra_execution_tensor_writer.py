"""Ultra-only execution wire adapter for prepared <=64KiB GPU byte sources.

Ordinary execution writers are unchanged. The output is the same single
``activity`` safetensor record, never another learned tensor/state format.
Incomplete private files remain inert failed-attempt evidence; cleanup only
acknowledges exact owned resource leases, never recursively deletes anything.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import weakref

import torch

from .bounded_tensor_io import _DTYPE_CODES
from .execution_state_codec import ExecutionStateWriter, file_digest
from .ultra_device_tensor_state import UltraDeviceTensorFamily
from .accelerator_storage import OPTIONAL_STORAGE_BACKENDS
from .ultra_native_cortical_runtime import UltraGenerationActivity
from .ultra_working_continuation import _capsule_leaves


class _SpillRetirement:
    def __init__(self, lease, path): self.lease, self.path = lease, path
    def release(self):
        if self.lease is not None:
            # Re-verify actual files after a lost bind/commit acknowledgement;
            # no freed promise can stand in for already allocated disk bytes.
            self.lease.bind_path(self.path)
            self.lease.commit(path=self.path)
            self.lease.release()
            self.lease = None


class UltraExecutionStateWriter(ExecutionStateWriter):
    def __init__(self, directory, *, policy, resources, family, cancelled=None):
        if type(family) is not UltraDeviceTensorFamily or not family.active:
            raise TypeError("Ultra execution writer requires its actual held GPU source family")
        super().__init__(directory, policy=policy, cancelled=cancelled)
        self.resources, self._families = resources, [family]
        self._retired, self._captures, self._busy, self._failed = [], [], False, False

    def _source(self, value):
        for family in reversed(self._families):
            if family.contains_tensor(value): return family
        raise ValueError("execution GPU tensor is outside its typed captured source closure")

    def tensor(self, value):
        if value.device.type == "cpu": return super().tensor(value)
        if self._busy or self._failed: raise RuntimeError("Ultra execution byte writer is active or failed")
        self._check()
        if (type(value) is not torch.Tensor or value.device.type not in {"mps"} | OPTIONAL_STORAGE_BACKENDS or value.layout != torch.strided
                or value.device.type == "mps" and not value.is_contiguous()
                or value.dtype not in _DTYPE_CODES or sys.byteorder != "little"):
            raise ValueError("Ultra execution GPU source has an unsupported exact wire layout")
        family = self._source(value)
        address = (value.data_ptr() if value.device.type == "mps" else
            (value.untyped_storage()._cdata, value.storage_offset()))
        key = (str(value.device), str(value.dtype), address, tuple(value.shape), tuple(value.stride()), int(value._version))
        prior = self._tensor_refs.get(key)
        if prior is not None and prior[0]() is not None: return {"kind": "tensor", "file": prior[1]}
        self._busy = True
        try:
            name = "t-%d.safetensors" % len(self.files)
            path = self.directory / name
            record = family.tensor_record(value)
            self._write(path, value, record["data"])
            self.files[name] = {"sha256": file_digest(path), "bytes": path.stat().st_size,
                "device": str(value.device), "shape": list(value.shape), "dtype": str(value.dtype)}
            self._tensor_refs[key] = (weakref.ref(value), name)
            return {"kind": "tensor", "file": name}
        except BaseException as error:
            self._failed = True
            if self._retired or self._captures: error.retirement_owner = self
            raise
        finally: self._busy = False

    def _write(self, path, value, source):
        size = source.size
        header = {"activity": {"dtype": _DTYPE_CODES[value.dtype], "shape": list(value.shape), "data_offsets": [0, size]}}
        encoded = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        encoded += b" " * ((-len(encoded)) % 8)
        if path.exists() or path.is_symlink(): raise ValueError("execution tensor cannot overwrite an existing immutable file")
        ram, spill, descriptor, owned_path = None, None, None, None
        try:
            ram = self.resources.acquire(196608, "Ultra execution canonical byte transfer and header")
            reserve = getattr(self.policy, "reserve_spill", None)
            if not callable(reserve): raise RuntimeError("Ultra execution GPU files require actual owned disk admission")
            spill = reserve(size + len(encoded) + 65536, "Ultra exact GPU execution tensor file")
            descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=self.directory)
            owned_path = Path(temporary)
            spill.bind_path(owned_path)
            handle = os.fdopen(descriptor, "wb"); descriptor = None
            with handle:
                handle.write(struct.pack("<Q", len(encoded))); handle.write(encoded)
                total = 0
                stream = source._chunks(65536)
                try:
                    for chunk in stream:
                        self._check(); handle.write(chunk); total += len(chunk)
                finally:
                    # Cancellation in the consumer body must close the GPU
                    # source/native command window now, not wait for a cycle
                    # collector to retire its suspended byte-gather frame.
                    stream.close()
                if total != size: raise ValueError("execution GPU source changed its declared byte length")
                self._check(); handle.flush(); os.fsync(handle.fileno())
            os.replace(owned_path, path); owned_path = path
            spill.bind_path(path); spill.commit(path=path)
        finally:
            if descriptor is not None: os.close(descriptor)
            if spill is not None:
                if owned_path is not None: self._retired.append(_SpillRetirement(spill, owned_path))
                else: self._retired.append(spill)
            if ram is not None: self._retired.append(ram)
            self._retry_retired()

    def encode(self, value):
        if type(value) is not UltraGenerationActivity: return super().encode(value)
        if self._busy or self._failed: raise RuntimeError("Ultra execution writer cannot recursively capture activity")
        captured = value.portable()
        entry = [captured, None]
        self._captures.append(entry)
        family = UltraDeviceTensorFamily(self.resources,
            tuple((path, tensor) for path, tensor in _capsule_leaves(captured) if tensor.device.type != "cpu"))
        entry[1] = family
        try:
            family.__enter__(); self._families.append(family)
            try: result = {"kind": "ultra-activity-v1", "fields": super().encode(captured.state)}
            finally: self._families.pop()
            family.retry_cleanup(); captured.close(); self._captures.remove(entry)
            return result
        except BaseException as error:
            self._failed = True; error.retirement_owner = self
            raise

    def _retry_retired(self):
        try:
            while self._retired:
                self._retired[0].release(); self._retired.pop(0)
        except BaseException as error:
            error.retirement_owner = self
            raise

    def retry_cleanup(self):
        if self._busy: raise RuntimeError("cannot clean an active Ultra execution byte stream")
        while self._captures:
            captured, family = self._captures[-1]
            try:
                if family is not None: family.retry_cleanup()
                captured.close(); self._captures.pop()
            except BaseException as error:
                error.retirement_owner = self
                raise
        self._retry_retired()

    close = retry_cleanup


__all__ = ["UltraExecutionStateWriter"]
