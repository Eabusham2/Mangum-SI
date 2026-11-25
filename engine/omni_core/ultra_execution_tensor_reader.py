"""Same-host, main-granted bounded activity restore for Ultra3 cursors.

The wire is unchanged. Only transient activity is allocated; packed learned
authority stays in its original owners. Ordinary version2 readers are untouched.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import sys
import threading
from contextlib import ExitStack, contextmanager

import torch

from .bounded_tensor_io import _DTYPES
from .execution_state_codec import ExecutionStateReader
from .ultra_app_activity import _adapter, native_activity_scope
from .ultra_state_store import _Directory
from .ultra_temporal import UltraTemporalPause


_CHUNK = 65536
_SAFE = (1 << 53) - 1


def _signature(value):
    return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns)


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result: raise ValueError("duplicated Ultra activity header field")
        result[key] = value
    return result


class _TransferRetirement:
    def __init__(self, lease, parts): self.lease, self.parts = lease, parts
    def release(self):
        self.parts.clear()
        if self.lease is not None:
            self.lease.release(); self.lease = None


class _CpuRetirement:
    def __init__(self, lease, value, size):
        self.lease, self.value, self.size, self.marked = lease, value, size, False
    def mark(self):
        if not self.marked:
            self.lease.mark_allocated(self.size); self.marked = True
    def release(self):
        # A lost allocation acknowledgement retains both the real candidate
        # and its charge until this exact idempotent mark can be confirmed.
        self.mark()
        self.value = None
        if self.lease is not None:
            self.lease.release(); self.lease = None


class _DecodeView:
    """Trusted recursive codec calls, distinct from public reentry callbacks."""
    def __init__(self, reader): self.reader = reader
    def __getattr__(self, name): return getattr(self.reader, name)
    def decode(self, value): return ExecutionStateReader.decode(self, value)
    def tensor(self, name, *, page=False): return self.reader._tensor(name, page=page)


class UltraExecutionStateReader(ExecutionStateReader):
    def __init__(self, directory, files, *, brain, pager, device, policy=None, cancelled=None,
                 _idle_speech_source=None, _finalization_source=None):
        if sys.byteorder != "little": raise ValueError("Ultra activity restore requires its explicit little-endian wire")
        actual = _adapter(brain)
        if (actual is None or torch.device(device) != torch.device(brain.device)
                or torch.device(device).type == "cpu" or policy is not brain.resource_policy
                or actual.host.resources.policy is not policy):
            raise ValueError("Ultra GPU execution restore needs its exact prepared same-host main grant")
        actual.allocator.native_target(device)
        directory, engine = Path(directory), Path(brain.engine_path)
        if _idle_speech_source is None:
            source_parts = (".execution", directory.name)
            valid_path = directory.parent == engine / ".execution"
        else:
            from .idle_speech import IdleSpeechRestoreSource
            if type(_idle_speech_source) is not IdleSpeechRestoreSource:
                raise ValueError("idle GPU restore requires its exact authoritative source capability")
            _idle_speech_source.require_reader(brain, directory, files)
            source_parts = ("idle-speech", directory.parent.name, directory.name)
            valid_path = (directory.parent.parent == engine / "idle-speech"
                and re.fullmatch(r"[a-f0-9]{32}", directory.parent.name) is not None)
        if (not valid_path or re.fullmatch(r"[a-f0-9]{32}", directory.name) is None
                or type(files) is not dict or cancelled is not None and not callable(cancelled)):
            raise ValueError("Ultra activity source has another closed native execution directory")
        super().__init__(directory, files, pager=pager, device=device, policy=policy,
            **({"_finalization_source": _finalization_source} if _finalization_source is not None else {}))
        self.brain, self.adapter, self.cancelled = brain, actual, cancelled
        self._idle_speech_source, self._source_parts = _idle_speech_source, source_parts
        self._engine, self._files = engine, files
        self._thread, self._phase, self._closed, self._failed = threading.get_ident(), None, False, False
        self._retired = []
        self.peak_transfer_bytes = 0

    def _check(self):
        if self._thread != threading.get_ident() or self._closed or self._failed:
            raise RuntimeError("Ultra execution reader is closed, failed or belongs to another thread")
        if (_adapter(self.brain) is not self.adapter or self.brain.resource_policy is not self.policy
                or Path(self.brain.engine_path) != self._engine or self.directory != self._engine.joinpath(*self._source_parts)
                or self.files is not self._files or torch.device(self.brain.device) != self.device):
            raise ValueError("Ultra execution reader lost its exact native device authority")
        if self._idle_speech_source is not None:
            self._idle_speech_source.require_reader(self.brain, self.directory, self.files)
        if self.cancelled is not None and self.cancelled():
            raise InterruptedError("Ultra activity restore cancelled before its next bounded value")

    def _descriptor(self, name):
        if type(name) is not str or re.fullmatch(r"t-[0-9]+\.safetensors", name) is None:
            raise ValueError("invalid native activity tensor reference")
        value = self.files.get(name)
        if (type(value) is not dict or set(value) != {"sha256", "bytes", "device", "shape", "dtype"}
                or type(value["sha256"]) is not str or re.fullmatch(r"[a-f0-9]{64}", value["sha256"]) is None
                or type(value["bytes"]) is not int or not 8 <= value["bytes"] <= _SAFE
                or value["device"] not in ("cpu", str(self.device)) or type(value["shape"]) is not list
                or len(value["shape"]) > 8 or any(type(size) is not int or not 0 <= size <= _SAFE for size in value["shape"])
                or type(value["dtype"]) is not str):
            raise ValueError("Ultra execution tensor lost its closed source geometry/backend")
        return (value["sha256"], value["bytes"], value["device"], tuple(value["shape"]), value["dtype"])

    def _cleanup(self):
        while self._retired:
            self._retired[0].release(); self._retired.pop(0)

    def _reserve(self, size, purpose, *, cpu=False):
        token = self.policy.reserve_ram(size, purpose)
        if token is None or token is False:
            raise UltraTemporalPause("Ultra execution restore awaits its existing RAM allocation")
        if not callable(getattr(token, "release", None)):
            raise TypeError("Ultra execution RAM admission needs its exact releasable token")
        if cpu and not callable(getattr(token, "mark_allocated", None)):
            self._retired.append(_TransferRetirement(token, {}))
            raise TypeError("Ultra CPU activity needs its actual allocation acknowledgement")
        return token

    @contextmanager
    def _directory(self):
        with ExitStack() as scopes:
            directory = scopes.enter_context(_Directory.root(self.brain.engine_path))
            for part in self._source_parts:
                directory = scopes.enter_context(directory.child(part))
            yield directory

    def _operation(self, kind, callback):
        if self._phase is not None: raise RuntimeError("cannot reenter an active Ultra execution reader")
        self._phase = kind
        operation = None
        try:
            self._check()
            with native_activity_scope(self.brain): return callback()
        except BaseException as error:
            operation, self._failed = error, True
            error.retirement_owner = self
            raise
        finally:
            try: self._cleanup()
            except BaseException as error:
                self._failed = True; error.retirement_owner = self
                if operation is not None: error.operation_error = operation
                raise
            finally: self._phase = None

    def tensor(self, name, *, page=False):
        return self._operation("tensor", lambda: self._tensor(name, page=page))

    def decode(self, value):
        return self._operation("decode", lambda: _DecodeView(self).decode(value))

    def _tensor(self, name, *, page=False):
        self._check()
        if type(page) is not bool: raise TypeError("Ultra activity page flag must be boolean")
        descriptor = self._descriptor(name)
        if not page and name in self._values: return self._values[name]
        if self._finalization_source is not None:
            self._finalization_source.verify_file_reader(self, name)
        parts, fd, value, operation = {}, None, None, None
        try:
            with self._directory() as source:
                fd = source.open(name)
                before = os.fstat(fd)
                if before.st_size != descriptor[1]: raise ValueError("Ultra activity source size changed")
                prefix = os.read(fd, 8)
                if len(prefix) != 8: raise ValueError("truncated Ultra activity header")
                header_size = struct.unpack("<Q", prefix)[0]
                if not 2 <= header_size <= _CHUNK or 8 + header_size > descriptor[1]:
                    raise ValueError("Ultra activity header exceeds its bounded native protocol")
                lease = self._reserve(8192 + header_size * 128 + _CHUNK * 3,
                    "Ultra exact native execution header and bounded transfer")
                self._retired.append(_TransferRetirement(lease, parts))
                parts["header"] = os.read(fd, header_size)
                if len(parts["header"]) != header_size: raise ValueError("truncated Ultra activity header")
                parts["metadata"] = json.loads(parts["header"], object_pairs_hook=_object)
                header = parts["metadata"]
                if (type(header) is not dict or set(header) not in ({"activity"}, {"activity", "__metadata__"})
                        or "__metadata__" in header and (type(header["__metadata__"]) is not dict
                            or any(type(k) is not str or type(v) is not str for k, v in header["__metadata__"].items()))):
                    raise ValueError("Ultra execution source contains non-activity fields")
                spec = header["activity"]
                if (type(spec) is not dict or set(spec) != {"dtype", "shape", "data_offsets"}
                        or type(spec["dtype"]) is not str or spec["dtype"] not in _DTYPES
                        or type(spec["shape"]) is not list or tuple(spec["shape"]) != descriptor[3]
                        or any(type(size) is not int for size in spec["shape"])):
                    raise ValueError("Ultra execution activity geometry changed")
                dtype, shape = _DTYPES[spec["dtype"]], descriptor[3]
                widths = {torch.bool: 1, torch.uint8: 1, torch.int8: 1, torch.int16: 2, torch.int32: 4,
                    torch.int64: 8, torch.float16: 2, torch.bfloat16: 2, torch.float32: 4, torch.float64: 8}
                byte_count = math.prod(shape) * widths[dtype]
                if (str(dtype) != descriptor[4] or byte_count > _SAFE or spec["data_offsets"] != [0, byte_count]
                        or any(type(offset) is not int for offset in spec["data_offsets"])
                        or 8 + header_size + byte_count != descriptor[1]):
                    raise ValueError("Ultra execution activity byte closure changed")
                expected = hashlib.sha256(); expected.update(prefix); expected.update(parts["header"])
                while True:
                    self._check()
                    parts["chunk"] = os.read(fd, _CHUNK)
                    if not parts["chunk"]: break
                    expected.update(parts["chunk"])
                if expected.hexdigest() != descriptor[0] or _signature(os.fstat(fd)) != _signature(before):
                    raise ValueError("Ultra execution activity checksum changed before allocation")
                target = torch.device("cpu") if page or descriptor[2] == "cpu" else self.device
                self._check()
                if target.type == "cpu":
                    allocation = self._reserve(byte_count, "Ultra exact native CPU execution activity", cpu=True)
                    try: value = torch.empty(shape, dtype=dtype, device="cpu")
                    except BaseException:
                        self._retired.append(_TransferRetirement(allocation, {})); raise
                    charge = _CpuRetirement(allocation, value, byte_count)
                    self._retired.append(charge); charge.mark()
                else:
                    if dtype == torch.float64 and target.type == "mps": raise ValueError("MPS cannot restore float64 native activity")
                    value = self.adapter.allocator._allocate(byte_count, target, "Ultra exact native execution activity",
                        lambda device: torch.empty(shape, dtype=dtype, device=device))
                os.lseek(fd, 8 + header_size, os.SEEK_SET)
                actual = hashlib.sha256(); actual.update(prefix); actual.update(parts["header"])
                parts["scratch"] = bytearray(min(_CHUNK, byte_count))
                parts["flat"] = value.reshape(-1)
                item_bytes = widths[dtype]
                for offset in range(0, byte_count, _CHUNK):
                    self._check()
                    count = min(_CHUNK, byte_count - offset)
                    parts["chunk"] = os.read(fd, count)
                    if len(parts["chunk"]) != count: raise ValueError("Ultra activity was truncated during exact restore")
                    actual.update(parts["chunk"])
                    parts["scratch"][:count] = parts["chunk"]
                    parts["view"] = torch.frombuffer(memoryview(parts["scratch"])[:count], dtype=dtype)
                    parts["flat"][offset // item_bytes:(offset + count) // item_bytes].copy_(parts["view"])
                    self.peak_transfer_bytes = max(self.peak_transfer_bytes, count)
                self._check()
                if (actual.hexdigest() != descriptor[0] or _signature(os.fstat(fd)) != _signature(before)
                        or _signature(source.stat(name)) != _signature(before) or self._descriptor(name) != descriptor):
                    raise ValueError("Ultra execution source changed during its admitted restore")
                if self._finalization_source is not None:
                    self._finalization_source.record_tensor(self, name, value)
                if not page: self._values[name] = value
                return value
        except BaseException as error:
            operation = error
            raise
        finally:
            parts.clear()
            if fd is not None: os.close(fd)
            try: self._cleanup()
            except BaseException as error:
                if operation is not None: error.operation_error = operation
                raise

    def release(self):
        if self._thread != threading.get_ident(): raise RuntimeError("Ultra execution reader belongs to another thread")
        if self._phase is not None: raise RuntimeError("cannot release an active Ultra execution reader")
        self._phase, self._closed = "release", True
        try:
            self._owners.clear(); self._values.clear(); self._cleanup()
        except BaseException as error:
            error.retirement_owner = self; raise
        finally: self._phase = None

    def close(self):
        if self._thread != threading.get_ident(): raise RuntimeError("Ultra execution reader belongs to another thread")
        if self._phase is not None: raise RuntimeError("cannot close an active Ultra execution reader")
        self._phase, self._closed = "close", True
        try:
            failure, failed = None, []
            for owner in reversed(self._owners):
                try: owner.close()
                except BaseException as error: failure = failure or error; failed.append(owner)
            self._owners = list(reversed(failed))
            if failure is not None: raise failure
            self._values.clear(); self._cleanup()
        except BaseException as error:
            error.retirement_owner = self; raise
        finally: self._phase = None

    def retry_cleanup(self):
        if self._thread != threading.get_ident(): raise RuntimeError("Ultra execution reader belongs to another thread")
        if self._phase is not None: raise RuntimeError("cannot retry an active Ultra execution reader")
        self._phase = "cleanup"
        try: self._cleanup()
        except BaseException as error:
            error.retirement_owner = self; raise
        finally: self._phase = None


__all__ = ["UltraExecutionStateReader"]
