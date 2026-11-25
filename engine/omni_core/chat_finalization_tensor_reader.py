"""Prepaid, bounded diagnostic reads of an original chat's tensor sources.

Only exact bytes cross the device boundary. No neural operation, learned state,
whole-tensor CPU copy, process RNG, or replacement invocation is introduced.
The actual request owns the window before generation can call user/resource
callbacks. A cursor borrows it later; its declared source inventory is streamed
rather than copied into a second, potentially unbounded identity table.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import itertools
import math
import platform
import threading
import weakref
from contextlib import nullcontext

import torch
from torch.utils._python_dispatch import TorchDispatchMode


CHUNK_BYTES = 65536
# One actual byte window, one transient bytes/memoryview window, bounded closed
# traversal/framing/shape scratch. This is not a tensor-count or output limit.
WORKSPACE_BYTES = CHUNK_BYTES * 4
_KEY, _ISSUED = object(), weakref.WeakSet()
_DTYPES = frozenset((torch.bool, torch.uint8, torch.int8, torch.int16,
    torch.int32, torch.int64, torch.float16, torch.bfloat16, torch.float32,
    torch.float64))
_MAX_INTEGER = (1 << 63) - 1
_OPTIONAL_STORAGE = frozenset({"xpu", "npu", "tpu", "lpu"})


class FinalizationReadNotQualified(RuntimeError):
    """The selected physical backend is not available for this byte reader."""


def _canonical_device(device):
    device = torch.device(device)
    if device.type == "cpu" and device.index in (None, 0): return torch.device("cpu")
    if device.type == "mps" and device.index in (None, 0): return torch.device("mps")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise FinalizationReadNotQualified("CUDA finalization readback is not qualified on this host")
        index = torch.cuda.current_device() if device.index is None else device.index
        if not 0 <= index < torch.cuda.device_count():
            raise FinalizationReadNotQualified("finalization readback has no available selected CUDA device")
        return torch.device("cuda", index)
    if device.type in _OPTIONAL_STORAGE and device.index is not None:
        return device
    raise FinalizationReadNotQualified("finalization byte readback has no qualified selected backend")


def _request_device(scope):
    value = getattr(scope.brain, "device", None)
    if value is None: value = getattr(scope.policy, "execution_device", None)
    return _canonical_device("cpu" if value is None else value)


def _owner_kind(scope):
    """Only three exact, privately issued runtime owners, never duck grants."""
    from .chat_output_custody import ChatOutputRequest, require_chat_output_request
    if type(scope) is ChatOutputRequest:
        require_chat_output_request(scope)
        return "request"
    from .chat_finalization_sources import (DirectFinalizationSourceScope, RestoreFinalizationSourceScope,
        require_finalization_reader_owner)
    if type(scope) not in (DirectFinalizationSourceScope, RestoreFinalizationSourceScope):
        raise ValueError("finalization reader has no exact privately issued source owner")
    require_finalization_reader_owner(scope)
    return "direct" if type(scope) is DirectFinalizationSourceScope else "restore"


def _legacy_device_observation(device, topology):
    """Validate actual selected-device readings; never issue an allocation grant.

    Kept separate so unavailable hardware's closed routing/negative cases can
    be checked without constructing a Tensor or pretending that device ran.
    Only the private owner preparation below obtains the real observation.
    """
    selected = tuple(item for item in topology["devices"]
        if item.get("executionDevice") == str(device))
    if len(selected) != 1:
        raise FinalizationReadNotQualified("legacy byte read has no unique actual selected physical device")
    observed = selected[0]
    capacity = observed.get("recommendedLimitBytes") if device.type == "mps" else observed.get("totalBytes")
    free, reserved, allocated = (observed.get(name) for name in ("availableBytes", "reservedBytes", "allocatedBytes"))
    if (observed.get("backend") != device.type or observed.get("kind") != "gpu"
            or any(type(value) is not int or value < 0 for value in (capacity, free, reserved, allocated))
            or capacity < CHUNK_BYTES or free < CHUNK_BYTES or free > capacity):
        raise FinalizationReadNotQualified("legacy diagnostic byte read requires measured selected-device headroom")
    if device.type == "mps":
        unified = platform.system() == "Darwin" and platform.machine().lower() in {"arm64", "aarch64"}
        group = "ram:system" if unified else "mps:0"
        if (observed.get("unifiedMemory") is not unified or observed.get("memoryGroupId") != group
                or observed.get("id") != "mps:0"):
            raise FinalizationReadNotQualified("legacy MPS byte read has inconsistent physical unified-device identity")
    elif device.type == "cuda":
        group = observed.get("id")
        if (observed.get("unifiedMemory") is not False or type(group) is not str
                or not group.startswith("cuda:") or observed.get("memoryGroupId") != group):
            raise FinalizationReadNotQualified("legacy CUDA byte read cannot borrow another physical memory pool")
    else:
        raise FinalizationReadNotQualified("legacy diagnostic byte read has no supported measured accelerator")
    return group, capacity, free, reserved, allocated


def _legacy_accelerator_budget(reader):
    """Existing single-device measured-admission semantics, readonly bytes only.

    The actual policy already reserved the CPU window, and the selected
    accelerator has fresh measured headroom. No manager, device percentage,
    allocator grant, GPU storage, or shared/discrete physical pool is invented.
    This is cooperative diagnostic admission, NOT allocator-wide isolation.
    """
    policy = reader.policy
    if (reader.device.type not in ("mps", "cuda")
            or policy.hardware_tier not in ("micro", "personal", "gpu", "workstation")
            or policy.execution_device is None or _canonical_device(policy.execution_device) != reader.device
            or policy.device_resources is not None):
        raise FinalizationReadNotQualified("legacy diagnostic byte read has no existing selected accelerator policy")
    status = policy.status(fresh_memory_sample=True)
    reader.require_owner(reader.scope)
    if status.get("ramAdmissionVerified") is not True or status.get("memoryPressure") is not False:
        raise FinalizationReadNotQualified("legacy diagnostic byte read awaits verified actual RAM headroom")
    from .device_topology import collect_device_topology
    topology = collect_device_topology(policy=policy, measure=False, native_support={})
    reader.require_owner(reader.scope)
    group, capacity, free, reserved, allocated = _legacy_device_observation(reader.device, topology)
    return (id(policy), str(reader.device), group, status["systemRamBudgetBytes"], capacity, free, reserved, allocated)


def _binding(value, selected, *, optional_storage=False):
    if (type(value) is not torch.Tensor or value.layout != torch.strided
            or value.dtype not in _DTYPES or value.ndim > 64
            or value.is_conj() or value.is_neg()):
        raise ValueError("finalization source requires an exact supported strided Tensor/dtype")
    device = _canonical_device(value.device)
    if device.type != "cpu" and device != selected and not (optional_storage and device.type in _OPTIONAL_STORAGE):
        raise ValueError("finalization source belongs to another selected device")
    if device.type in _OPTIONAL_STORAGE and not value.is_contiguous():
        raise ValueError("optional finalization source must be its original contiguous retained page")
    shape, strides = tuple(value.shape), tuple(value.stride())
    storage, width, offset = value.untyped_storage(), value.element_size(), value.storage_offset()
    if (any(type(item) is not int or not 0 <= item <= _MAX_INTEGER for item in (*shape, *strides, offset))
            or storage.nbytes() % width or storage.nbytes() > _MAX_INTEGER):
        raise ValueError("finalization source has unsupported symbolic/negative/oversized geometry")
    count = math.prod(shape)
    if count > _MAX_INTEGER // width:
        raise ValueError("finalization source logical bytes exceed exact bounded integer geometry")
    if count and (offset + sum((extent - 1) * stride for extent, stride in zip(shape, strides)) + 1) * width > storage.nbytes():
        raise ValueError("finalization source exceeds its actual backing storage")
    return (id(value), storage._cdata, storage.nbytes(), str(device), str(value.dtype),
        shape, strides, offset, int(value._version))


def _frame(digest, value):
    # Paths may have many individually bounded components. Frame them without
    # materializing one concatenated path/tuple representation.
    if type(value) is tuple:
        digest.update(b"("); digest.update(str(len(value)).encode("ascii")); digest.update(b":")
        for child in value: _frame(digest, child)
        digest.update(b")")
    elif type(value) is str:
        digest.update(b"s"); digest.update(str(len(value)).encode("ascii")); digest.update(b":")
        for start in range(0, len(value), 2048): digest.update(value[start:start + 2048].encode("utf8"))
    elif type(value) is int:
        digest.update(b"i"); digest.update(str(value).encode("ascii")); digest.update(b";")
    else:
        raise ValueError("finalization source framing received a foreign metadata type")


def _address(path):
    if (type(path) is not tuple or not 1 <= len(path) <= 100
            or any(type(part) is not str or not part or len(part) > 2048 for part in path)):
        raise ValueError("finalization source has an unsupported declared tensor address")
    return path


def _argument_tensors(value, depth=0):
    if depth > 32: raise ValueError("finalization admission write arguments exceed their closed depth")
    if isinstance(value, torch.Tensor): yield value
    elif type(value) in (tuple, list):
        for child in value: yield from _argument_tensors(child, depth + 1)
    elif type(value) is dict:
        for child in value.values(): yield from _argument_tensors(child, depth + 1)


class _OriginalSourcesReadOnly(TorchDispatchMode):
    def __init__(self, reader): self.reader = reader

    def __torch_dispatch__(self, function, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        for index, argument in enumerate(function._schema.arguments):
            if argument.alias_info is None or not argument.alias_info.is_write: continue
            self.reader._validate_closure()
            value = args[index] if index < len(args) else kwargs.get(argument.name)
            for tensor in _argument_tensors(value):
                storage = tensor.untyped_storage()._cdata
                for _path, source in self.reader._sources():
                    if source.untyped_storage()._cdata == storage:
                        raise RuntimeError("original finalization tensor source is read-only during bounded admission")
        return function(*args, **kwargs)


class FinalizationSourceReader:
    """An actual privately issued request's one prepaid readback window.

    bind/read/digest perform no quota calls and allocate no GPU storage. Source
    identity tables are NOT duplicated: a streaming metadata SHA closes the
    actual cursor's addressed inventory, independently of the number of leaves.
    """
    def __init__(self, key, scope):
        if key is not _KEY: raise ValueError("finalization reader requires its actual issued request")
        self.scope, self.policy, self.thread = scope, scope.policy, threading.get_ident()
        self._owner_kind = _owner_kind(scope)
        self.device = _request_device(scope)
        self._device_resources = self.policy.device_resources
        self._policy_execution_device = self.policy.execution_device
        self._lock, self._phase, self._state = threading.RLock(), "prepare", "initializing"
        self._lease = self._buffer = self._cursor = self._closure = None
        self._restored_raw, self._restored_live = None, False
        self._legacy_budget = None
        self._read_depth = 0
        self._optional_reads = None
        _ISSUED.add(self)

    @classmethod
    def for_request(cls, scope):
        from .chat_output_custody import require_chat_output_request
        require_chat_output_request(scope)
        return cls._for_scope(scope, "request")

    @classmethod
    def for_direct(cls, scope):
        return cls._for_scope(scope, "direct")

    @classmethod
    def for_restore(cls, scope):
        return cls._for_scope(scope, "restore")

    @classmethod
    def _for_scope(cls, scope, expected_kind):
        from .offload import ResourcePolicy
        if _owner_kind(scope) != expected_kind:
            raise ValueError("finalization reader cannot substitute another source-owner route")
        if cls is not FinalizationSourceReader or not isinstance(scope.policy, ResourcePolicy):
            raise ValueError("finalization reader needs its exact original ResourcePolicy")
        if scope.source_reader is not None:
            scope.require_source_reader(scope.source_reader)
            scope.source_reader.require()
            return scope.source_reader
        value = cls(_KEY, scope)
        # The actual request owns partial construction BEFORE any admission,
        # allocation, device sampling or fallible cleanup callback.
        scope.bind_source_reader(value)
        try:
            if value.device.type == "mps" and not torch.backends.mps.is_available():
                raise FinalizationReadNotQualified("MPS finalization readback is not qualified on this host")
            value._lease = value.policy.reserve_ram(WORKSPACE_BYTES, "original chat bounded tensor-source reader")
            if value._lease is None or not callable(getattr(value._lease, "release", None)):
                raise ValueError("finalization reader has no actual RAM reservation")
            value.require_owner(scope)
            if value.device.type != "cpu":
                if value._device_resources is None:
                    value._legacy_budget = _legacy_accelerator_budget(value)
                else:
                    grant = value.policy.require_device(value.device, CHUNK_BYTES,
                        "original chat bounded diagnostic byte-transfer window")
                    if grant is None: raise ValueError("finalization device transfer was not admitted")
                value.require_owner(scope)
            value._buffer = torch.empty((CHUNK_BYTES,), dtype=torch.uint8, device="cpu")
            value.require_owner(scope)
            value._state, value._phase = "ready", None
            return value
        except BaseException as operation_error:
            value._state, value._phase = "failed", None
            try: value.close()
            except BaseException as cleanup_error:
                cleanup_error.operation_error = operation_error
                raise cleanup_error from operation_error
            raise

    def require_owner(self, scope):
        """Callback-free issuance/owner check, also valid during preparation."""
        if (type(self) is not FinalizationSourceReader or self not in _ISSUED
                or threading.get_ident() != self.thread
                or self._state == "closed"):
            raise ValueError("finalization reader changed its actual request/thread owner")
        if scope is not self.scope:
            if self._owner_kind != "restore":
                raise ValueError("finalization reader cannot transfer its original source owner")
            from .chat_finalization_sources import require_finalization_reader_borrow
            require_finalization_reader_borrow(self.scope, scope, self)
            # A restored Worker borrows the original private Store authority;
            # the primary owner/window/baseline never changes to that request.
            self.require_owner(self.scope)
            return self
        if _owner_kind(scope) != self._owner_kind:
            raise ValueError("finalization reader changed its privately issued source-owner kind")
        if (scope.policy is not self.policy or scope.root.resource_policy is not self.policy
                or self.policy.device_resources is not self._device_resources
                or self.policy.execution_device != self._policy_execution_device or _request_device(scope) != self.device):
            raise ValueError("finalization reader changed its original device/RCC policy owner")
        return self

    def require(self, cursor=None):
        self.require_owner(self.scope)
        self.scope.require_source_reader(self)
        if self._state != "ready" or self._buffer is None:
            raise RuntimeError("finalization reader is not prepared or awaits actual cleanup")
        if cursor is not None:
            if self._owner_kind == "request":
                from .chat_finalization import require_chat_finalization_source_owner
                require_chat_finalization_source_owner(cursor, self.scope)
            if self._cursor is not cursor: raise ValueError("finalization reader has another cursor owner")
            self._validate_closure()
        return self

    def _sources(self, cursor=None):
        cursor = self._cursor if cursor is None else cursor
        if self._owner_kind == "request":
            from .chat_finalization import _tree, require_chat_finalization_source_owner
            from .ultra_execution_sources import tensor_leaves
            require_chat_finalization_source_owner(cursor, self.scope)
            records = tensor_leaves(_tree(cursor.context, cursor.metadata))
        else:
            from .chat_finalization_sources import finalization_reader_sources
            records = finalization_reader_sources(self.scope, cursor)
        for path, value in records: yield _address(path), value

    def _inventory_digest(self, cursor=None):
        digest, count = hashlib.sha256(), 0
        for path, value in self._sources(cursor):
            _frame(digest, path); _frame(digest, _binding(value, self.device, optional_storage=True))
            if value.device.type in _OPTIONAL_STORAGE:
                self._optional_source_owner(value)
            count += 1
        _frame(digest, count)
        return digest.hexdigest()

    def _validate_closure(self):
        self.require_owner(self.scope)
        if self._cursor is None or self._inventory_digest() != self._closure:
            raise ValueError("original finalization tensor-source closure changed")

    def _optional_source_owner(self, value):
        """Actual source lifetime custody, never a backend-name permission."""
        from .ultra_device_resources import (OptionalTensorStorageResources,
            _OPTIONAL_STORAGE_LOCK, _OPTIONAL_STORAGE_OWNERS)
        if self._device_resources is None:
            raise FinalizationReadNotQualified("optional finalization source has no actual device-resource manager")
        ledger = self.policy.shared_ledger
        with _OPTIONAL_STORAGE_LOCK:
            matches = [owner for owner in _OPTIONAL_STORAGE_OWNERS
                if type(owner) is OptionalTensorStorageResources and not owner._closed
                and owner.policy.shared_resource_owner_id == self.policy.shared_resource_owner_id
                and owner.policy.shared_ledger.path == ledger.path and owner.policy.shared_ledger.pid == ledger.pid
                and owner.owns_storage(value)]
        if len(matches) != 1:
            raise ValueError("optional finalization source lost its exact original storage owner")
        return matches[0]

    def _prepare_optional_reads(self):
        devices = set()
        for _path, value in self._sources():
            if value.device.type in _OPTIONAL_STORAGE:
                self._optional_source_owner(value)
                devices.add(str(value.device))
        if not devices:
            return
        if self._optional_reads is not None:
            if set(self._optional_reads["devices"]) != devices:
                raise ValueError("optional finalization cannot replace its original prepared device family")
            return
        owner = self._device_resources.optional_storage_owner()
        held = {"owner": owner, "devices": tuple(sorted(devices)), "leases": [], "locked": False, "began": False}
        self._optional_reads = held  # Custody precedes every fallible callback.
        owner._lock.acquire(); held["locked"] = True
        try:
            owner._begin(); held["began"] = True
            # Generation is already complete. The original private reader
            # keeps these zero-output allocator envelopes until finalization
            # closes, so digest/CAS has no late quota or reclamation callbacks.
            with _OriginalSourcesReadOnly(self):
                for device in held["devices"]:
                    held["leases"].append(owner._reserve(0, device,
                        "original finalization held optional byte-read envelope", byte_storage=True,
                        read_only_envelope=True))
                self._validate_closure()
        except BaseException as operation_error:
            try: self._close_optional_reads()
            except BaseException as cleanup_error:
                self._state = "retiring"
                cleanup_error.operation_error = operation_error
                cleanup_error.retirement_owner = self
                raise cleanup_error from operation_error
            raise
        finally:
            if held["locked"]:
                if held["began"]:
                    owner._busy = False; held["began"] = False
                owner._lock.release(); held["locked"] = False

    @contextmanager
    def _optional_read_window(self):
        """Only callback-free activity locking during an actual bounded read.

        A retained output-pressure cursor keeps its charged read allowance,
        not an active allocator lock or a globally exclusive allocation lane.
        """
        held = self._optional_reads
        if held is None or held["began"]:
            yield
            return
        owner = held["owner"]
        owner._lock.acquire()
        began = False
        try:
            owner._begin(); began = held["began"] = True
            yield
        finally:
            if began:
                owner._busy = False; held["began"] = False
            owner._lock.release()

    def _close_optional_reads(self):
        held = self._optional_reads
        if held is None:
            return
        owner = held["owner"]
        if not held["locked"]:
            owner._lock.acquire(); held["locked"] = True
        try:
            while held["leases"]:
                lease = held["leases"][0]
                lease.release()
                owner._leases.pop(lease.native.token, None)
                held["leases"].pop(0)
            self._optional_reads = None
        finally:
            if held["began"]:
                owner._busy = False; held["began"] = False
            owner._lock.release(); held["locked"] = False

    def bind_sources(self, cursor, records=None):
        with self._lock:
            self.require()
            if self._phase is not None: raise RuntimeError("cannot reenter finalization source binding")
            self._phase = "bind"
            previous = self._cursor, self._closure, self._restored_raw
            try:
                closure = self._inventory_digest(cursor)
                if records is not None:
                    if type(records) is not tuple:
                        raise ValueError("explicit finalization inventory must be its exact addressed tuple")
                    sentinel = object()
                    for supplied, actual in itertools.zip_longest(records, self._sources(cursor), fillvalue=sentinel):
                        if (supplied is sentinel or actual is sentinel or type(supplied) is not tuple or len(supplied) != 2
                                or supplied[0] != actual[0] or supplied[1] is not actual[1]):
                            raise ValueError("finalization inventory omitted, replaced or invented an actual source")
                if self._cursor is not None and (self._cursor is not cursor or closure != self._closure):
                    raise ValueError("finalization reader cannot rebind its original source closure")
                self._cursor, self._closure = cursor, closure
                self._prepare_optional_reads()
                if self._owner_kind == "restore" and previous[0] is None:
                    # A decoded Tensor may already have been edited by a
                    # later allocation/ACK callback. Never accept its current
                    # bytes as the baseline merely because decode completed.
                    # The exact private RestoreScope verifies authenticated
                    # original file records under this prepaid read fence.
                    self._phase = "bind-verify"
                    with self.read_scope(cursor):
                        before = self._raw_family_digest()
                        self.scope.verify_decoded_sources(self, cursor)
                        if self._raw_family_digest() != before:
                            raise ValueError("decoded finalization sources changed during authenticated verification")
                    self._phase = "bind"
                    self._restored_raw = before
            except BaseException:
                self._cursor, self._closure, self._restored_raw = previous
                raise
            finally: self._phase = None
        return self

    def rebind_after_restore(self, cursor, receipt):
        """One actual Store transfer; the authenticated baseline NEVER resets."""
        with self._lock:
            self.require(cursor)
            if (self._owner_kind != "restore" or self._phase is not None
                    or self._restored_raw is None or self._restored_live):
                raise RuntimeError("finalization restore has no unconsumed authenticated source transition")
            self._phase = "restore-transition"
            try:
                # This is the exact RestoreScope's actual private Store
                # receipt check, not a caller boolean/numeric permission.
                self.scope.require_live_transition(cursor, receipt)
                with self.read_scope(cursor):
                    if self._raw_family_digest() != self._restored_raw:
                        raise ValueError("restored finalization raw sources changed before live adoption")
                self._restored_live = True
            finally: self._phase = None
        return self

    @contextmanager
    def read_scope(self, cursor):
        with self._lock:
            self.require(cursor)
            if self._phase not in (None, "admission", "bind-verify", "restore-transition") or self._read_depth:
                raise RuntimeError("cannot reenter an active finalization tensor read")
            previous, self._phase = self._phase, "read"
            self._read_depth = 1
            try:
                with _OriginalSourcesReadOnly(self), self._optional_read_window():
                    yield self
                    self._validate_closure()
            finally: self._read_depth, self._phase = 0, previous

    def _digest(self, value):
        expected = _binding(value, self.device, optional_storage=True)
        found = any(source is value for _path, source in self._sources())
        if not found: raise ValueError("finalization digest cannot read a foreign undeclared tensor")
        digest = hashlib.sha256()
        shape, strides, width = tuple(value.shape), tuple(value.stride()), value.element_size()
        optional = value.device.type in _OPTIONAL_STORAGE
        owner = self._optional_source_owner(value) if optional else None
        if optional and (self._optional_reads is None or str(value.device) not in self._optional_reads["devices"]
                or not self._optional_reads["began"]):
            raise RuntimeError("optional finalization bytes require their original prepaid device envelope")
        # These are exclusively known metadata views and byte copies into the
        # prepaid CPU window. Disabling dispatch here avoids a diagnostic read
        # recursively invoking neural allocation or user quota callbacks.
        with (owner.read_fence([value]) if optional else nullcontext()), torch._C._DisableTorchDispatch(), torch._C.DisableTorchFunction():
            if optional:
                source = value.detach().view(-1)
                elements = max(1, CHUNK_BYTES // width)
                for start in range(0, value.numel(), elements):
                    count = min(elements, value.numel() - start)
                    outgoing = self._buffer[:count * width]
                    outgoing.view(value.dtype).copy_(source.narrow(0, start, count), non_blocking=False)
                    digest.update(memoryview(outgoing.numpy()))
                if _binding(value, self.device, optional_storage=True) != expected:
                    raise ValueError("original optional finalization tensor changed across bounded readback")
                return digest.hexdigest()
            storage = value.detach().as_strided((value.untyped_storage().nbytes() // width,), (1,), 0).view(torch.uint8)
            if value.is_contiguous():
                runs = ((value.storage_offset() * width, value.numel() * width),)
            else:
                def logical_runs():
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
                    part = storage[start + offset:start + offset + count]
                    if value.device.type == "cpu":
                        digest.update(memoryview(part.numpy()))
                    else:
                        self._buffer[:count].copy_(part, non_blocking=False)
                        if value.device.type == "mps": torch.mps.synchronize()
                        else: torch.cuda.synchronize(value.device)
                        digest.update(memoryview(self._buffer[:count].numpy()))
        if _binding(value, self.device) != expected:
            raise ValueError("original finalization tensor changed across bounded readback")
        return digest.hexdigest()

    def digest(self, value):
        with self._lock:
            self.require(self._cursor)
            if self._phase != "read" or self._read_depth != 1:
                raise RuntimeError("finalization digest requires its actual held read scope")
            return self._digest(value)

    def _raw_family_digest(self):
        with self._optional_read_window():
            result, count = hashlib.sha256(), 0
            for path, value in self._sources():
                _frame(result, path); _frame(result, self._digest(value)); count += 1
            _frame(result, count)
            return result.hexdigest()

    @contextmanager
    def admission_guard(self, cursor):
        with self._lock:
            self.require(cursor)
            if self._phase is not None: raise RuntimeError("cannot reenter original finalization admission")
            self._phase = "admission"
            try:
                with _OriginalSourcesReadOnly(self):
                    before = self._raw_family_digest()
                    operation_error = None
                    try: yield self
                    except BaseException as error:
                        operation_error = error
                        raise
                    finally:
                        try:
                            self._validate_closure()
                            if self._raw_family_digest() != before:
                                raise ValueError("original finalization raw tensor bytes changed during output admission")
                        except BaseException as source_error:
                            if operation_error is not None: source_error.operation_error = operation_error
                            raise
            finally: self._phase = None

    def close(self):
        with self._lock:
            if self._phase is not None or self._read_depth:
                raise RuntimeError("cannot close or recursively retire an active finalization source reader")
            if self._state == "closed": return
            if threading.get_ident() != self.thread:
                raise RuntimeError("finalization reader cleanup cannot transfer its request thread")
            self._phase = "close"
            try:
                try: self._close_optional_reads()
                except BaseException as error:
                    self._state = "retiring"; error.retirement_owner = self
                    raise
                if self._lease is not None:
                    try: self._lease.release()
                    except BaseException as error:
                        self._state = "retiring"; error.retirement_owner = self
                        raise
                    self._lease = None
                self._buffer = self._cursor = self._closure = None
                self._restored_raw = None
                self._state = "closed"
            finally: self._phase = None

    def retry_cleanup(self):
        if self._state in ("retiring", "failed"): self.close()


__all__ = ["FinalizationSourceReader", "FinalizationReadNotQualified", "CHUNK_BYTES", "WORKSPACE_BYTES"]
