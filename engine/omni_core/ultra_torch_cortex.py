"""Explicit tensor-native I--VI recurrence over one packed Ultra authority.

This is an internal operator, not an installed Studio tier. Projection owners
are supplied by the actual native factory; this module never reconstructs a
resident reference cortex or creates another decoder. Activity belongs to a
cursor, not a mutable model-global buffer. Compact learned cell controls are a
separate, discoverable authority, never auxiliary metadata or float masters.

The differentiable dynamics use the reference cell's ranges and equations.
Spike counts have their usual zero derivative away from threshold boundaries.
Training differentiates the complete causal tensor trajectory (not the local
reference learner's surrogate trace). Persistent updates retain its signed26
codes and int16 fixed-point remainder law. Tape pressure raises a real pause;
it never truncates recurrence or substitutes the local surrogate learner.
"""
from __future__ import annotations

from array import array
from collections import deque
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass
import hashlib
import math
import random
import struct
import threading
import weakref

import torch
from torch import nn

from . import ultra_dynamics as dynamics
from .ultra_cortex import CORTICAL_ROLES
from .ultra_temporal import ResourceHooks, UltraTemporalCleanupError, UltraTemporalPause
from .ultra_torch import UltraTorchMatrixOwner, UltraPackedLinear, _UltraLinearAutograd
from .ultra_torch_coordination import COORDINATION_RANGES, INITIAL_CODES


OWNER_REGISTRY = "_ultra_native_owner_registry"
CORTICAL_REGISTRY = "_ultra_native_cortical_registry"
CONTROL_FORMAT = "omni-ultra-tensor-cortical-controls"
CURSOR_FORMAT = "omni-ultra-tensor-cortical-cursor"
VERSION = 2
CONTROL_RANGES = {**dynamics._CONTROL_RANGES, **COORDINATION_RANGES}
CONTROL_NAMES = tuple(CONTROL_RANGES)
STATE_NAMES = tuple(dynamics._STATE_RANGES)
_DTYPES = {torch.float32: ("float32", 4), torch.float64: ("float64", 8)}
_MAX_COUNTER = (1 << 63) - 1
_CONTROL_TILE = 256
_CONTROL_HEADER_BYTES = 44  # Five numeric controls/counters and scalar trigger.
_CONTROL_FIELDS = {"format", "version", "owner_id", "width", "revision", "seed",
                   "learning_rate", "codes", "remainders"}


def _identity(value, name):
    if type(value) is not str or not value or len(value) > 128 or len(value.encode("utf-8")) > 512:
        raise ValueError(name + " must be a bounded nonempty identity")
    return value


def _integer(value, name, minimum=0):
    if type(value) is not int or not minimum <= value <= _MAX_COUNTER:
        raise ValueError(name + " must fit the nonnegative signed64 range")
    return value


def _real(value, name, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(name + " must be finite")
    if positive and value <= 0:
        raise ValueError(name + " must be positive")
    return float(value)


def _finite_tensor(value, shape, name, *, dtype=None, device=None):
    if (not isinstance(value, torch.Tensor) or value.layout != torch.strided or
            tuple(value.shape) != tuple(shape) or value.dtype not in _DTYPES or
            dtype is not None and value.dtype != dtype or device is not None and value.device != device):
        raise ValueError(name + " must have the declared floating activity geometry")
    for part in value.reshape(-1).split(8192):
        if not bool(torch.isfinite(part).all().item()):
            raise ValueError(name + " must contain finite activity")
    return value


def _array_bytes(value):
    return dynamics._wire_bytes(value)


@dataclass
class _Retired:
    lease: object
    payload: object
    size: int


class UltraCorticalControlOwner(nn.Module):
    """Canonical signed26 controls and int16 quantization remainders only."""
    _ultra_cortical_authority = True

    def __init__(self, owner_id, width, *, resources=None, seed=0, learning_rate=.04):
        super().__init__()
        self.owner_id = _identity(owner_id, "cortical control owner")
        self.width = _integer(width, "cortical width", 1)
        self.seed = _integer(seed, "cortical seed")
        self.learning_rate = _real(learning_rate, "cortical control learning rate")
        if not 0 <= self.learning_rate <= 1:
            raise ValueError("cortical control learning rate must be in [0,1]")
        self.resources = resources or ResourceHooks()
        self._lock, self._mutation_phase = threading.RLock(), None
        self._mutation_capability = None
        self._retired, self._closed, self._active_wave, self._readers = deque(), False, None, 0
        self._epoch, self.revision = 0, 0
        self.codes, self.remainders = {}, {}
        self._resident_lease = None
        self.register_buffer("_autograd_trigger", torch.zeros((), requires_grad=True), persistent=False)
        with self._phase("construct", allow_closed=True):
            lease = self.resources.acquire(self.required_bytes(width) + 4096, "Ultra cortical compact learned controls")
            scratch = None
            try:
                scratch = self.resources.acquire(dynamics.UltraNeuronDynamics.required_bytes(width) + 1024,
                    "Ultra bounded cortical control initialization")
                rng = random.Random(seed)
                for role in CORTICAL_ROLES:
                    cell = dynamics.UltraNeuronDynamics(width, seed=rng.randrange(1 << 31), learning_rate=learning_rate)
                    self.codes[role] = {name: array("b", cell._controls[name]) for name in dynamics._CONTROL_RANGES}
                    self.codes[role].update({name: array("b", [value]) * width for name, value in INITIAL_CODES.items()})
                    self.remainders[role] = {name: array("h", [0]) * width for name in CONTROL_NAMES}
                    del cell
                self._resident_lease = lease
            except BaseException:
                self._queue(lease, (self.codes, self.remainders), self.required_bytes(width) + 4096)
                self.codes, self.remainders, self._closed = {}, {}, True
                raise
            finally:
                if scratch is not None:
                    self._queue(scratch, None, dynamics.UltraNeuronDynamics.required_bytes(width) + 1024)
                self._cleanup(committed=self._resident_lease is not None)

    @staticmethod
    def required_bytes(width):
        return 6 * len(CONTROL_NAMES) * _integer(width, "cortical width", 1) * 3 + _CONTROL_HEADER_BYTES

    @contextmanager
    def _phase(self, name, *, allow_closed=False, allow_wave=False, allow_pending=False):
        with self._lock:
            if self._mutation_phase is not None:
                raise RuntimeError("cannot recursively reenter cortical control admission/publication")
            if self._closed and not allow_closed:
                raise RuntimeError("cortical control owner is closed")
            if not allow_wave and (self._active_wave is not None or self._readers):
                raise RuntimeError("cortical controls are frozen by an active trajectory")
            if self._retired and not allow_pending:
                raise UltraTemporalPause("cortical controls await explicit resource cleanup")
            self._mutation_phase = name
            capability = object()
            self._mutation_capability = capability
            try:
                yield capability
            finally:
                self._mutation_phase = None
                self._mutation_capability = None

    def _require_capability(self, capability):
        if capability is None or capability is not self._mutation_capability or self._mutation_phase is None:
            raise RuntimeError("cortical publication needs its exact active control-owner capability")

    @contextmanager
    def read_scope(self):
        with self._lock:
            if self._closed or self._mutation_phase is not None:
                raise RuntimeError("cortical controls cannot be read during mutation or after close")
            self._readers += 1
            signature = self.signature()
        try:
            yield signature
        finally:
            with self._lock:
                self._readers -= 1

    def signature(self):
        with self._lock:
            if self._closed:
                raise RuntimeError("cortical control owner is closed")
            return (self.owner_id, id(self), self.revision, self._epoch, id(self.codes), id(self.remainders))

    def generation_signature(self):
        return self.signature()

    @contextmanager
    def _learned_phase(self):
        """Callback-free phase setup for a collective exact learned digest."""
        with self._phase("learned-code-read"):
            capability = object()
            self._learned_capability = capability
            try:
                yield capability
            finally:
                del self._learned_capability

    @contextmanager
    def learned_read(self, *, chunk_bytes=4096):
        if type(chunk_bytes) is not int or not 64 <= chunk_bytes <= 1024 * 1024:
            raise ValueError("cortical learned chunks must be between64bytes and1MiB")
        with self._learned_phase() as capability:
            size = 8192 + 2 * chunk_bytes
            lease = self.resources.acquire(size, "Ultra bounded cortical learned-code framing")
            try:
                yield capability
            finally:
                self._queue(lease, size=size)
                self._cleanup(committed=False)

    def _iter_learned_chunks(self, *, capability, chunk_bytes=4096):
        if (capability is None or capability is not getattr(self, "_learned_capability", None) or
                self._mutation_phase != "learned-code-read" or
                type(chunk_bytes) is not int or not 64 <= chunk_bytes <= 1024 * 1024):
            raise RuntimeError("cortical learned streaming needs its exact active read capability")
        def split(data):
            view = memoryview(data).cast("B")
            for start in range(0, len(view), chunk_bytes):
                if capability is not getattr(self, "_learned_capability", None) or self._mutation_phase != "learned-code-read":
                    raise RuntimeError("cortical learned read capability has expired")
                yield view[start:start + chunk_bytes].tobytes()
        def field(name, size, chunks):
            label = name.encode("utf-8")
            yield from split(struct.pack("<IQ", len(label), size) + label)
            total = 0
            for chunk in chunks:
                if capability is not getattr(self, "_learned_capability", None) or self._mutation_phase != "learned-code-read":
                    raise RuntimeError("cortical learned read capability has expired")
                if type(chunk) is not bytes or not chunk or len(chunk) > chunk_bytes:
                    raise RuntimeError("cortical learned stream violated its bounded framing")
                total += len(chunk)
                if total > size:
                    raise RuntimeError("cortical learned stream exceeds its declared field")
                yield chunk
            if total != size:
                raise RuntimeError("cortical learned stream ended early")
        label = b"omni-ultra-cortical-signed26-learned-v1"
        yield from field("format:utf8", len(label), split(label))
        yield from field("geometry:u64le", 24, (struct.pack("<QQQ", self.width, 6, len(CONTROL_NAMES)),))
        for role in CORTICAL_ROLES:
            for name, limits in CONTROL_RANGES.items():
                yield from field(role + ":" + name + ":physical-range:f64le", 16, (struct.pack("<dd", *limits),))
                yield from field(role + ":" + name + ":signed26:i8", self.width, split(self.codes[role][name]))

    def iter_learned_chunks(self, *, chunk_bytes=4096):
        with self.learned_read(chunk_bytes=chunk_bytes) as capability:
            yield from self._iter_learned_chunks(capability=capability, chunk_bytes=chunk_bytes)

    def _queue(self, lease, payload=None, size=0):
        if lease is not None:
            self._retired.append(_Retired(lease, payload, size))

    def _cleanup(self, *, committed):
        while self._retired:
            item = self._retired[0]
            try:
                item.lease.release()
            except BaseException as cause:
                error = UltraTemporalCleanupError(len(self._retired), committed=committed)
                error.retirement_owner, error.operation = self, "cortical-control-retirement"
                raise error from cause
            item.payload = None
            self._retired.popleft()

    def retire(self, lease, payload=None, size=0, *, committed=False):
        # The entry becomes reachable before any callback. Finalizers only
        # enqueue when another phase is busy; explicit retry owns the callback.
        with self._lock:
            self._queue(lease, payload, size)
            if self._mutation_phase is not None:
                return
            with self._phase("retire", allow_closed=True, allow_wave=True, allow_pending=True):
                self._cleanup(committed=committed)

    def retry_cleanup(self):
        with self._phase("retry", allow_closed=True, allow_wave=True, allow_pending=True):
            self._cleanup(committed=True)

    @property
    def pending_retirements(self):
        with self._lock:
            return len(self._retired)

    def get_extra_state(self):
        with self._lock:
            if self._closed:
                raise RuntimeError("cortical control owner is closed")
            return {"format": CONTROL_FORMAT, "version": VERSION, "owner_id": self.owner_id,
                "width": self.width, "revision": self.revision, "seed": self.seed,
                "learning_rate": self.learning_rate,
                "codes": {role: {name: _array_bytes(self.codes[role][name]) for name in CONTROL_NAMES}
                          for role in CORTICAL_ROLES},
                "remainders": {role: {name: _array_bytes(self.remainders[role][name]) for name in CONTROL_NAMES}
                               for role in CORTICAL_ROLES}}

    def _validated(self, value):
        if (type(value) is not dict or set(value) != _CONTROL_FIELDS or value["format"] != CONTROL_FORMAT or
                type(value["version"]) is not int or value["version"] != VERSION or
                value["owner_id"] != self.owner_id or type(value["width"]) is not int or value["width"] != self.width or
                value["seed"] != self.seed or type(value["seed"]) is not int):
            raise ValueError("cortical compact learned state has another owner/version/geometry")
        revision = _integer(value["revision"], "cortical control revision")
        rate = _real(value["learning_rate"], "cortical control learning rate")
        if not 0 <= rate <= 1:
            raise ValueError("cortical control learning rate must be in [0,1]")
        result = []
        for field, code, limit in (("codes", "b", 26), ("remainders", "h", dynamics._UPDATE_SCALE - 1)):
            if type(value[field]) is not dict or set(value[field]) != set(CORTICAL_ROLES):
                raise ValueError("cortical compact state lost its six-role closure")
            roles = {}
            for role in CORTICAL_ROLES:
                if type(value[field][role]) is not dict or set(value[field][role]) != set(CONTROL_NAMES):
                    raise ValueError("cortical compact state lost its learned control families")
                roles[role] = {}
                for name in CONTROL_NAMES:
                    vector = dynamics._wire_array(code, value[field][role][name], self.width, "cortical " + field)
                    if any(not -limit <= item <= limit for item in vector):
                        raise ValueError("cortical compact code/remainder exceeds its exact integer range")
                    roles[role][name] = vector
            result.append(roles)
        return (*result, revision, rate)

    def set_extra_state(self, value):
        with self._phase("restore"):
            size = self.required_bytes(self.width) + 4096
            lease = self.resources.acquire(size, "Ultra cortical staged compact state restore")
            try:
                codes, remainders, revision, rate = self._validated(value)
                _integer(self._epoch + 1, "cortical restore epoch")
            except BaseException:
                self._queue(lease, value, size)
                self._cleanup(committed=False)
                raise
            old = (self.codes, self.remainders, self._resident_lease)
            self.codes, self.remainders, self.revision, self.learning_rate = codes, remainders, revision, rate
            self._resident_lease, self._epoch = lease, self._epoch + 1
            self._queue(old[2], old[:2], size)
            self._cleanup(committed=True)

    def inventory(self):
        return {"format": CONTROL_FORMAT, "version": VERSION, "ownerId": self.owner_id,
            "roleCount": 6, "width": self.width, "controlFamilies": len(CONTROL_NAMES),
            "controlCodeBytes": 6 * len(CONTROL_NAMES) * self.width,
            "controlRemainderBytes": 12 * len(CONTROL_NAMES) * self.width,
            "numericHeaderBytes": _CONTROL_HEADER_BYTES,
            "ownedPayloadBytes": self.required_bytes(self.width), "metadataReserveBytes": 4096,
            "floatingLearnedMasters": 0, "revision": self.revision,
            "pendingRetirements": self.pending_retirements,
            "nativeCheckpointIntegrationComplete": False}

    def owned_payload_accounting(self):
        return self.inventory()

    def close(self):
        with self._phase("close", allow_closed=True, allow_pending=True):
            if not self._closed:
                payload, lease = (self.codes, self.remainders), self._resident_lease
                self.codes, self.remainders, self._resident_lease, self._closed = {}, {}, None, True
                self._queue(lease, payload, self.required_bytes(self.width) + 4096)
            self._cleanup(committed=True)


class _Reservation:
    def __init__(self, controls, lease, size):
        self.controls, self.lease, self.size, self.closed = controls, lease, size, False

    def close(self, *, committed=False):
        if not self.closed:
            lease, self.lease, self.closed = self.lease, None, True
            self.controls.retire(lease, size=self.size, committed=committed)

    def __del__(self):
        if not getattr(self, "closed", True):
            try:
                self.close()
            except BaseException:
                pass  # The explicit control retirement queue retains failures.


class _TapeAnchor(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, reservation):
        ctx.reservation = reservation
        return value

    @staticmethod
    def backward(ctx, gradient):
        if ctx.reservation.closed:
            raise RuntimeError("cortical activity tape was explicitly closed before backward")
        return gradient, None


@dataclass
class CorticalResult:
    output: torch.Tensor
    cursor: "UltraCorticalCursor"
    reservation: _Reservation

    def __iter__(self):
        yield self.output
        yield self.cursor

    def close(self):
        self.output = None
        self.reservation.close()


@dataclass
class CorticalCursorSnapshot:
    """Closed portable byte state with an explicitly owned capture allocation."""
    state: dict
    reservation: _Reservation

    def close(self):
        self.state = None
        self.reservation.close()

    def __enter__(self):
        return self.state

    def __exit__(self, kind, error, traceback):
        self.close()
        return False


class _CursorCaptureReservations:
    def __init__(self, base, captures):
        self.base, self.captures = base, captures

    def close(self):
        for controls, lease, size in self.captures:
            with controls._lock:
                controls._queue(lease, size=size)
        self.captures.clear()
        self.base.close()


def _binding(value):
    if type(value) is not str or len(value) != 64 or any(item not in "0123456789abcdef" for item in value):
        raise ValueError("cortical cursor needs its host-verified learned-state sha256 binding")
    return value


def _tensor_record(value):
    kind = {torch.float32: "f", torch.float64: "d", torch.int64: "q", torch.bool: "B"}[value.dtype]
    data = array(kind)
    for chunk in value.detach().reshape(-1).split(8192):
        data.extend(chunk.cpu().tolist())
    raw = _array_bytes(data)
    return {"dtype": "bool" if value.dtype == torch.bool else "int64" if value.dtype == torch.int64 else _DTYPES[value.dtype][0],
        "shape": tuple(value.shape), "bytes": raw, "sha256": hashlib.sha256(raw).hexdigest()}


def _record_bytes(value, shape, dtype):
    name, width = ("bool", 1) if dtype == torch.bool else ("int64", 8) if dtype == torch.int64 else _DTYPES[dtype]
    if (type(value) is not dict or set(value) != {"dtype", "shape", "bytes", "sha256"} or value["dtype"] != name or
            type(value["shape"]) not in (list, tuple) or any(type(item) is not int for item in value["shape"]) or
            tuple(value["shape"]) != tuple(shape) or type(value["bytes"]) is not bytes or
            len(value["bytes"]) != math.prod(shape) * width or
            value["sha256"] != hashlib.sha256(value["bytes"]).hexdigest()):
        raise ValueError("cortical cursor activity record has invalid dtype/shape/bytes/checksum")
    return value["bytes"]


def _record_tensor(value, shape, dtype, device):
    raw = _record_bytes(value, shape, dtype)
    kind = {torch.float32: "f", torch.float64: "d", torch.int64: "q", torch.bool: "B"}[dtype]
    data = dynamics._wire_array(kind, raw, math.prod(shape), "cortical cursor activity")
    if dtype == torch.bool and any(item not in (0, 1) for item in data):
        raise ValueError("cortical boolean activity has a nonboolean encoding")
    result = torch.tensor(data, dtype=dtype, device=device).reshape(shape)
    if dtype != torch.int64 and not bool(torch.isfinite(result).all().item()):
        raise ValueError("cortical cursor activity cannot contain nonfinite values")
    return result


class _BestPickScope:
    def __init__(self, region, invocation_id, branch_id):
        self.region, self.invocation_id, self.branch_id = region, invocation_id, branch_id
        self.thread, self.active = threading.get_ident(), True


class UltraCorticalCursor:
    """Invocation-owned activity with a consecutive, retry-safe token frontier."""
    def __init__(self, region, invocation_id, batch_size, device, dtype):
        self.region = region
        self.invocation_id = _identity(invocation_id, "cortical invocation")
        self.batch_size = _integer(batch_size, "cortical batch size", 1)
        self.device, self.dtype = torch.device(device), dtype
        if self.device.type == "mps" and self.device.index is None:
            self.device = torch.device("mps:0")
        if dtype not in _DTYPES:
            raise ValueError("cortical cursor activity must use float32 or float64")
        if self.device.type != "cpu":
            from .ultra_device_activity import require_device_activity
            require_device_activity(region.resources)
        self._lock, self._phase, self._closed = threading.RLock(), None, False
        self.next_index, self.steps, self._receipt = 0, (0,) * batch_size, None
        self._epoch, self._revision, self._fork_origin = 0, 0, None
        self._tapes, self._lease = [], None
        self.states, self.spikes, self.counts = {}, {}, {}
        self._coordination = None
        size = self.required_bytes(region.width, batch_size, dtype)
        with self._transition("construct"):
            lease = region.resources.acquire(size, "Ultra cortical cursor owned activity")
            try:
                self.states = {role: {name: torch.full((batch_size, region.width),
                    1. if name == "modulation" else 0., dtype=dtype, device=self.device)
                    for name in STATE_NAMES} for role in CORTICAL_ROLES}
                self.spikes = {role: torch.zeros((batch_size, region.width), dtype=torch.int64, device=self.device)
                               for role in CORTICAL_ROLES}
                self.counts = {role: torch.zeros_like(value) for role, value in self.spikes.items()}
                self._lease = lease
            except BaseException:
                region.control_owner.retire(lease, (self.states, self.spikes, self.counts), size)
                self._closed = True
                raise

    @staticmethod
    def required_bytes(width, batch, dtype):
        element = _DTYPES[dtype][1]
        return batch * width * (6 * (len(STATE_NAMES) * element + 16) + element) + batch * 8 + 4096

    @contextmanager
    def _transition(self, name):
        with self._lock:
            if self._phase is not None:
                raise RuntimeError("cannot recursively reenter a cortical cursor transition")
            if self._closed:
                raise RuntimeError("cortical cursor is closed")
            self._phase = name
            try:
                yield
            finally:
                self._phase = None

    def _check_region(self, region):
        if self.region is not region:
            raise ValueError("cortical cursor belongs to another region")
        if self._closed:
            raise RuntimeError("cortical cursor is closed")

    def _detach(self):
        self.states = {role: {name: value.detach() for name, value in state.items()}
                       for role, state in self.states.items()}
        if self._receipt is not None:
            index, digest, output = self._receipt
            self._receipt = index, digest, output.detach()
        self._tapes.clear()
        if self._coordination is not None:
            self._coordination._detached()

    def _signature(self):
        return (id(self), self._epoch, self._revision, self.next_index,
            None if self._receipt is None else self._receipt[:2])

    def fork(self, invocation_id=None):
        if self.device.type != "cpu":
            from .ultra_device_activity import require_device_activity
            require_device_activity(self.region.resources)
        with self._transition("fork"), self.region.control_owner.read_scope():
            if invocation_id is not None and invocation_id != self.invocation_id:
                raise ValueError("a cortical probe fork preserves its invocation; use a new cursor for another invocation")
            size = self.required_bytes(self.region.width, self.batch_size, self.dtype)
            scratch = self.region.resources.acquire(size, "Ultra cortical private cursor COW copy")
            result = None
            try:
                result = self.region.new_cursor(self.invocation_id, self.batch_size, device=self.device, dtype=self.dtype)
                result.states = {role: {name: value.detach().clone() for name, value in state.items()}
                                 for role, state in self.states.items()}
                result.spikes = {role: value.clone() for role, value in self.spikes.items()}
                result.counts = {role: value.clone() for role, value in self.counts.items()}
                result.next_index, result.steps = self.next_index, self.steps
                result._revision = self._revision
                result._fork_origin = weakref.ref(self), self._signature()
                result._receipt = None if self._receipt is None else (
                    self._receipt[0], self._receipt[1], self._receipt[2].detach().clone())
                result._coordination = None if self._coordination is None else self._coordination._fork_detached(result)
            except BaseException:
                if result is not None:
                    result.close()
                raise
            finally:
                try:
                    self.region.control_owner.retire(scratch, size=size)
                except BaseException:
                    if result is not None:
                        result.close()
                    raise
            return result

    def adopt(self, candidate):
        """Consume one selected read-only fork, with exact parent-frontier CAS."""
        if type(candidate) is not UltraCorticalCursor or candidate is self:
            raise ValueError("cortical adoption needs a distinct actual fork cursor")
        with ExitStack() as locks:
            for cursor in sorted((self, candidate), key=id):
                locks.enter_context(cursor._transition("adopt"))
            locks.enter_context(self.region.control_owner.read_scope())
            candidate._check_region(self.region)
            origin = candidate._fork_origin
            if (origin is None or origin[0]() is not self or origin[1] != self._signature() or
                    candidate.invocation_id != self.invocation_id or candidate.batch_size != self.batch_size or
                    candidate.dtype != self.dtype or candidate.device != self.device or candidate.next_index < self.next_index or
                    candidate._tapes or self._tapes or self.region._active_wave is not None):
                raise ValueError("cortical fork is stale, foreign, differentiable or not a direct unconsumed child")
            _integer(self._epoch + 1, "cortical adoption epoch")
            _integer(self._revision + 1, "cortical adoption revision")
            previous, lease = (self.states, self.spikes, self.counts, self._receipt), self._lease
            previous_schedule = self._coordination
            self.states, self.spikes, self.counts = candidate.states, candidate.spikes, candidate.counts
            self.steps, self.next_index, self._receipt = candidate.steps, candidate.next_index, candidate._receipt
            self._lease, candidate._lease = candidate._lease, None
            self._coordination, candidate._coordination = candidate._coordination, None
            self._epoch, self._revision = self._epoch + 1, self._revision + 1
            candidate.states, candidate.spikes, candidate.counts, candidate._receipt = {}, {}, {}, None
            candidate._closed = True
            self.region.control_owner._queue(lease, previous,
                self.required_bytes(self.region.width, self.batch_size, self.dtype))
            if previous_schedule is not None:
                previous_schedule._release(committed=True)
            self.region.control_owner.retire(None, committed=True)
            return self

    def snapshot(self, *, learned_binding):
        """Capture activity only; the host verifies the complete learned binding."""
        if self.device.type != "cpu":
            from .ultra_device_activity import require_device_activity
            require_device_activity(self.region.resources)
        binding = _binding(learned_binding)
        with self._transition("snapshot"), self.region.control_owner.read_scope():
            if self.region._active_wave is not None:
                raise RuntimeError("cortical cursor snapshot requires a completed learning boundary")
            size = 3 * self.required_bytes(self.region.width, self.batch_size, self.dtype) + 1024 * 1024
            lease = self.region.resources.acquire(size, "Ultra cortical closed cursor capture")
            reservation = _Reservation(self.region.control_owner, lease, size)
            captures = []
            try:
                from .ultra_torch_coordination import capture_schedule
                state = {"format": CURSOR_FORMAT, "version": VERSION, "region_id": self.region.owner_id,
                    "invocation_id": self.invocation_id, "width": self.region.width, "batch_size": self.batch_size,
                    "dtype": _DTYPES[self.dtype][0], "next_index": self.next_index, "steps": self.steps,
                    "learned_binding": binding,
                    "states": {role: {name: _tensor_record(value) for name, value in families.items()}
                               for role, families in self.states.items()},
                    "spikes": {role: _tensor_record(value) for role, value in self.spikes.items()},
                    "counts": {role: _tensor_record(value) for role, value in self.counts.items()},
                    "receipt": None if self._receipt is None else {"index": self._receipt[0],
                        "packet_sha256": self._receipt[1], "output": _tensor_record(self._receipt[2])},
                    "coordination": capture_schedule(self, captures, encode=_tensor_record)}
                return CorticalCursorSnapshot(state, _CursorCaptureReservations(reservation, captures))
            except BaseException:
                reservation.close()
                for controls, capture, amount in captures:
                    controls.retire(capture, size=amount)
                raise

    def coordination_digest(self):
        """Exact activity-only queue/delivery digest for native retention checks."""
        from .ultra_torch_coordination import schedule_digest
        with self._transition("native-role-equivalence"), self.region.control_owner.read_scope():
            return schedule_digest(self)

    def close(self):
        with self._lock:
            if self._closed:
                return
            with self._transition("close"):
                self._close_in_phase(committed=True)

    def _close_in_phase(self, *, committed):
        if self._phase is None:
            raise RuntimeError("private cortical cursor close requires its active transition")
        payload = (self.states, self.spikes, self.counts, self._receipt, self._tapes)
        lease, self._lease = self._lease, None
        self.states, self.spikes, self.counts, self._receipt, self._tapes = {}, {}, {}, None, []
        self._closed = True
        schedule, self._coordination = self._coordination, None
        self.region.control_owner._queue(lease, payload,
            self.required_bytes(self.region.width, self.batch_size, self.dtype))
        if schedule is not None:
            schedule._release(committed=committed)
        self.region.control_owner.retire(None, committed=committed)

    def __del__(self):
        if not getattr(self, "_closed", True):
            try:
                self.close()
            except BaseException:
                # Explicit retirements are retained by the control owner. A
                # reference held by an active transition cannot be finalized.
                pass


class _ControlTile(torch.autograd.Function):
    @staticmethod
    def forward(ctx, trigger, owner, learning, role, name, start, count, dtype, device):
        if learning is not None:
            learning.check()
        values = owner.codes[role][name][start:start + count]
        ctx.owner, ctx.learning, ctx.role, ctx.name, ctx.start = owner, learning, role, name, start
        ctx.signature = owner.signature()
        return torch.tensor(values, dtype=dtype, device=device) / float(dynamics._LEVELS)

    @staticmethod
    def backward(ctx, gradient):
        if ctx.learning is not None:
            if ctx.owner.signature() != ctx.signature:
                raise RuntimeError("cortical control graph predates its learned owner")
            ctx.learning.control_gradient(ctx.role, ctx.name, ctx.start, gradient)
        return (None,) * 9


def _cell(region, role, current, state, delta, *, branches=None, learning=None):
    """Tensor port of the reference cell, with an explicit causal old state."""
    previous = state["activity"]
    peer_sum = previous.clamp_min(0).sum(dim=1, keepdim=True)
    fields = {name: [] for name in STATE_NAMES}
    emitted = []
    best_pick = branches is not None
    for start in range(0, region.width, _CONTROL_TILE):
        count = min(_CONTROL_TILE, region.width - start)
        controls = {}
        for name, (lower, upper) in dynamics._CONTROL_RANGES.items():
            if name in dynamics._BRANCH_CONTROLS and not best_pick:
                continue
            trigger = region.control_owner._autograd_trigger
            if learning is None:
                trigger = trigger.detach()
            coordinate = _ControlTile.apply(trigger, region.control_owner, learning, role, name,
                start, count, current.dtype, current.device)
            controls[name] = (lower + upper) * .5 + coordinate * ((upper - lower) * .5)
        old = {name: value[:, start:start + count] for name, value in state.items()}
        x = current[:, start:start + count].clamp(-dynamics._STATE_LIMIT, dynamics._STATE_LIMIT)
        a = torch.exp(-delta / controls["integration_tau"])
        at = torch.exp(-delta / controls["trace_tau"])
        rise_tau = controls["response_rise_tau"]
        decay_tau = rise_tau + controls["response_decay_span"]
        ar, ad = torch.exp(-delta / rise_tau), torch.exp(-delta / decay_tau)
        recent_input = at * old["recent_input"] + (1 - at) * x.abs()
        rise = ar * old["response_rise"] + (1 - ar) * x
        response = ad * old["response_decay"] + (1 - ad) * rise
        modulation = 1 + .5 * torch.tanh(controls["modulation_gain"] * recent_input)
        peers = ((peer_sum - old["activity"].clamp_min(0)) / (region.width - 1)
                 if region.width > 1 else torch.zeros_like(x))
        competition = controls["competition_gain"] * peers
        branch_contribution = 0.
        next_fields = {"branch0": old["branch0"], "branch1": old["branch1"]}
        if best_pick:
            for index in range(2):
                prefix = "branch" + str(index)
                ab = torch.exp(-delta / controls[prefix + "_tau"])
                bx = branches[index][:, start:start + count].clamp(-dynamics._STATE_LIMIT, dynamics._STATE_LIMIT)
                value = ab * old[prefix] + (1 - ab) * controls[prefix + "_route"] * bx
                next_fields[prefix] = value
                branch_contribution = branch_contribution + .5 * controls[prefix + "_mix"] * torch.tanh(value)
        drive = response * modulation + branch_contribution - controls["adaptation_gain"] * old["recent_activity"] - competition
        potential = (a * old["membrane"] + (1 - a) * drive).clamp(-dynamics._STATE_LIMIT, dynamics._STATE_LIMIT)
        activity = torch.tanh(potential / controls["threshold"])
        spikes = torch.floor(potential.clamp_min(0) / controls["threshold"])
        next_fields.update(membrane=potential - spikes * controls["threshold"], response_rise=rise,
            response_decay=response, recent_input=recent_input,
            recent_activity=at * old["recent_activity"] + (1 - at) * activity,
            activity=activity, modulation=modulation, competition=competition)
        for name in STATE_NAMES:
            fields[name].append(next_fields[name])
        emitted.append(spikes.to(torch.int64))
    return {name: torch.cat(parts, dim=1) for name, parts in fields.items()}, torch.cat(emitted, dim=1)


class UltraTorchCorticalRegion(nn.Module):
    """One six-role recurrent view over 36 supplied canonical packed owners.

    No-wave calls differentiate activity but never update learned authority.
    Use ``learning_wave`` explicitly for one exact logical training batch.
    The returned ``CorticalResult`` owns its tape reservation; close it only
    after its output/graph is no longer needed. Cursors own final activity.
    """
    def __init__(self, owner_id, projections, *, resources=None, seed=0,
                 control_learning_rate=.04, best_pick_enabled=False, control_owner=None,
                 coordination_enabled=False, coordination_workers=1):
        super().__init__()
        self.owner_id = _identity(owner_id, "cortical region owner")
        expected = {(source, target) for source in CORTICAL_ROLES for target in CORTICAL_ROLES}
        if type(projections) is not dict or set(projections) != expected:
            raise ValueError("tensor cortex requires its exact 36 source/target projection owners")
        ordered = tuple(projections[(source, target)] for source in CORTICAL_ROLES for target in CORTICAL_ROLES)
        if any(type(owner) is not UltraTorchMatrixOwner for owner in ordered) or len({id(owner) for owner in ordered}) != 36:
            raise ValueError("tensor cortex requires 36 distinct actual Ultra packed authorities")
        if len({owner.owner_id for owner in ordered}) != 36:
            raise ValueError("cortical projection authorities need distinct stable identities")
        self.width = ordered[0].matrix.rows
        if any(owner.matrix.shape != (self.width, self.width) or owner.bias_matrix is not None for owner in ordered):
            raise ValueError("cortical role exchange must be square, same-width and bias-free")
        modes = {owner.activity_state_format for owner in ordered}
        if len(modes) != 1:
            raise ValueError("cortical projection storage cannot mix resident and paged integer owners")
        if ordered[0].activity_state_format == "paged-integer-v3" and len({id(owner.paged_state_pool) for owner in ordered}) != 1:
            raise ValueError("paged cortical projections must use the same authorized brain pool")
        if type(best_pick_enabled) is not bool:
            raise ValueError("Best Pick policy must be boolean; it does not activate compartments by itself")
        if type(coordination_enabled) is not bool or type(coordination_workers) is not int or not 1 <= coordination_workers <= 6:
            raise ValueError("native cortical coordination needs explicit enablement and1--6 admitted worker slots")
        self.resources = resources or ordered[0].resources
        self.best_pick_enabled = best_pick_enabled
        self.coordination_enabled, self.coordination_workers = coordination_enabled, coordination_workers
        self._lock, self._closed, self._closing, self._active_wave = threading.RLock(), False, False, None
        self._cursors, self._scopes = weakref.WeakSet(), set()
        self._native_activity_owners = weakref.WeakSet()
        self.projection_owners = ordered
        self._view_lease = None
        if control_owner is not None:
            if (type(control_owner) is not UltraCorticalControlOwner or control_owner.width != self.width or
                    control_owner.owner_id != owner_id + ":controls" or control_owner.resources is not self.resources or
                    control_owner._closed or control_owner._mutation_phase is not None or
                    control_owner._active_wave is not None or control_owner._readers or control_owner.pending_retirements):
                raise ValueError("supplied cortical controls must be exact idle matching authority/resources")
        self.control_owner = control_owner or UltraCorticalControlOwner(owner_id + ":controls", self.width,
            resources=self.resources, seed=seed, learning_rate=control_learning_rate)
        try:
            with ExitStack() as fences:
                for owner in sorted(ordered, key=lambda value: (value.owner_id, id(value))):
                    fences.enter_context(owner._mutation("cortical-view-construction"))
                fences.enter_context(self.control_owner._phase("cortical-view-construction"))
                size = self._view_metadata_bytes()
                self._view_lease = self.resources.acquire(size, "Ultra cortical role-view metadata")
                self.projections = nn.ModuleDict({source + "_" + target: UltraPackedLinear(projections[source, target])
                    for source in CORTICAL_ROLES for target in CORTICAL_ROLES})
                self.__dict__[OWNER_REGISTRY] = ordered
                self.__dict__[CORTICAL_REGISTRY] = (self.control_owner,)
        except BaseException:
            self.control_owner.retire(self._view_lease, size=self._view_metadata_bytes())
            # An injected owner remains the backend journal's responsibility
            # until this Region has successfully acquired its view closure.
            if control_owner is None:
                self.control_owner.close()
            raise

    def _view_metadata_bytes(self):
        return 4096 + 36 * 512 + len(self.owner_id.encode("utf-8"))

    def _open(self):
        if self._closed or self._closing:
            raise RuntimeError("tensor cortical region is closed or closing")

    def signature(self):
        self._open()
        return (self.control_owner.signature(), tuple(owner.generation_signature() for owner in self.projection_owners),
            self.coordination_enabled)

    def new_cursor(self, invocation_id, batch_size, *, device="cpu", dtype=torch.float32):
        self._open()
        with self.control_owner.read_scope():
            result = UltraCorticalCursor(self, invocation_id, batch_size, device, dtype)
        self._cursors.add(result)
        return result

    def restore_cursor(self, value, *, learned_binding, device="cpu"):
        """Restore a staged closed activity envelope under its verified brain binding.

        ``learned_binding`` must come from the host's authenticated complete
        checkpoint/fingerprint, not an imported object's self-asserted label.
        This operator cannot authenticate an entire outside brain by itself.
        """
        self._open()
        binding = _binding(learned_binding)
        fields = {"format", "version", "region_id", "invocation_id", "width", "batch_size", "dtype",
                  "next_index", "steps", "learned_binding", "states", "spikes", "counts", "receipt", "coordination"}
        if (type(value) is not dict or set(value) != fields or value["format"] != CURSOR_FORMAT or
                type(value["version"]) is not int or value["version"] != VERSION or value["region_id"] != self.owner_id or
                type(value["width"]) is not int or value["width"] != self.width or value["learned_binding"] != binding or
                value["dtype"] not in {"float32", "float64"}):
            raise ValueError("cortical cursor has another owner/version/geometry or learned binding")
        batch = _integer(value["batch_size"], "restored cortical batch size", 1)
        next_index = _integer(value["next_index"], "restored cortical next index")
        if type(value["steps"]) not in (list, tuple) or len(value["steps"]) != batch:
            raise ValueError("cortical cursor lost per-example step counters")
        steps = tuple(_integer(item, "restored cortical example steps") for item in value["steps"])
        if any(item > next_index for item in steps):
            raise ValueError("cortical example counter exceeds its admitted frontier")
        dtype = torch.float32 if value["dtype"] == "float32" else torch.float64
        shape = batch, self.width
        for field in ("states", "spikes", "counts"):
            if type(value[field]) is not dict or set(value[field]) != set(CORTICAL_ROLES):
                raise ValueError("cortical cursor lost its exact six-role activity closure")
        for role in CORTICAL_ROLES:
            if type(value["states"][role]) is not dict or set(value["states"][role]) != set(STATE_NAMES):
                raise ValueError("cortical cursor lost a declared activity family")
            for name in STATE_NAMES:
                _record_bytes(value["states"][role][name], shape, dtype)
            for field in ("spikes", "counts"):
                _record_bytes(value[field][role], shape, torch.int64)
        receipt = value["receipt"]
        if receipt is None:
            if next_index:
                raise ValueError("advanced cortical cursor needs its exact latest receipt")
        elif (type(receipt) is not dict or set(receipt) != {"index", "packet_sha256", "output"} or
                type(receipt["index"]) is not int or receipt["index"] != next_index - 1):
            raise ValueError("cortical receipt does not match its consecutive frontier")
        else:
            _binding(receipt["packet_sha256"])
            _record_bytes(receipt["output"], shape, dtype)
        result, scratch = None, None
        with self.control_owner.read_scope():
            size = 3 * UltraCorticalCursor.required_bytes(self.width, batch, dtype) + 1024 * 1024
            scratch = self.resources.acquire(size, "Ultra cortical staged cursor restore")
            try:
                result = self.new_cursor(value["invocation_id"], batch, dtype=dtype, device=device)
                states = {role: {name: _record_tensor(record, shape, dtype, result.device)
                    for name, record in families.items()} for role, families in value["states"].items()}
                spikes = {role: _record_tensor(record, shape, torch.int64, result.device)
                          for role, record in value["spikes"].items()}
                counts = {role: _record_tensor(record, shape, torch.int64, result.device)
                          for role, record in value["counts"].items()}
                initial = torch.tensor([item == 0 for item in steps], dtype=torch.bool, device=result.device)
                for role in CORTICAL_ROLES:
                    for name, activity in states[role].items():
                        lower, upper = dynamics._STATE_RANGES[name]
                        if bool(((activity < lower) | (activity > upper)).any().item()):
                            raise ValueError("restored cortical activity exceeds its declared range")
                        expected = 1. if name == "modulation" else 0.
                        if bool((activity[initial] != expected).any().item()):
                            raise ValueError("unadvanced cortical example has noninitial activity")
                    if (bool((spikes[role] < 0).any().item()) or bool((counts[role] < spikes[role]).any().item()) or
                            bool((counts[role][initial] != 0).any().item())):
                        raise ValueError("restored cortical spike counters contradict its frontier")
                restored_receipt = None if receipt is None else (receipt["index"], receipt["packet_sha256"],
                    _record_tensor(receipt["output"], shape, dtype, result.device))
                if restored_receipt is not None and bool((restored_receipt[2].abs() > 1).any().item()):
                    raise ValueError("restored cortical output exceeds its activity range")
                result.states, result.spikes, result.counts = states, spikes, counts
                result.next_index, result.steps, result._receipt = next_index, steps, restored_receipt
                result._revision = next_index
                from .ultra_torch_coordination import restore_schedule
                result._coordination = restore_schedule(result, value["coordination"], decode=_record_tensor)
            except BaseException:
                if result is not None:
                    result.close()
                raise
            finally:
                try:
                    self.control_owner.retire(scratch, size=size)
                except BaseException:
                    if result is not None:
                        result.close()
                    raise
        return result

    @contextmanager
    def best_pick_scope(self, invocation_id, branch_id, *, enabled=True):
        self._open()
        if enabled is not True or not self.best_pick_enabled:
            raise ValueError("cortical compartments require an enabled actual Best Pick search")
        scope = _BestPickScope(self, _identity(invocation_id, "Best Pick invocation"),
            _identity(branch_id, "Best Pick branch"))
        with self._lock:
            self._scopes.add(scope)
        try:
            yield scope
        finally:
            with self._lock:
                scope.active = False
                self._scopes.discard(scope)

    def _best_pick(self, scope, cursor):
        if scope is None:
            return False
        if (type(scope) is not _BestPickScope or scope not in self._scopes or scope.region is not self or
                scope.invocation_id != cursor.invocation_id or scope.thread != threading.get_ident() or not scope.active or
                not self.best_pick_enabled):
            raise ValueError("cortical compartments require this invocation's active Best Pick scope")
        return True

    def _learning(self, learning):
        if learning is None:
            return None
        if type(learning) is not CorticalLearningWave or learning.region is not self or learning is not self._active_wave:
            raise ValueError("cortical learning needs its explicit active owned wave")
        learning.check()
        return learning

    def tape_bytes(self, batch_size, tokens, dtype, *, differentiable=True):
        batch_size = _integer(batch_size, "cortical batch size", 1)
        tokens = _integer(tokens, "cortical tape tokens", 1)
        if dtype not in _DTYPES:
            raise ValueError("cortical tape needs a supported activity dtype")
        element = _DTYPES[dtype][1]
        # Conservative declared tensor-activity + graph-container envelope, not
        # measured process RSS. Packed projection snapshots bill themselves.
        steps = tokens if differentiable else 1
        return (batch_size * tokens * self.width * element +
            6 * batch_size * steps * self.width * 2048 +
            6 * steps * ((self.width + _CONTROL_TILE - 1) // _CONTROL_TILE) * 32768 + 8192)

    def _reservation(self, batch, tokens, dtype, *, differentiable):
        size = self.tape_bytes(batch, tokens, dtype, differentiable=differentiable)
        lease = self.resources.acquire(size, "Ultra admitted complete cortical trajectory tape")
        return _Reservation(self.control_owner, lease, size)

    @staticmethod
    def _mask(value, batch, device):
        if value is None:
            return torch.ones((batch,), dtype=torch.bool, device=device)
        if (not isinstance(value, torch.Tensor) or value.dtype != torch.bool or
                value.shape != (batch,) or value.device != device):
            raise ValueError("cortical valid mask must match its cursor batch/device")
        return value

    def _digest(self, cursor, inputs, feedback, mask, delta, scope, branches):
        digest = hashlib.sha256()
        digest.update(cursor.invocation_id.encode("utf-8"))
        digest.update(struct.pack("<d?", delta, scope is not None))
        if scope is not None:
            digest.update(scope.branch_id.encode("utf-8"))
        for value in (inputs, feedback, mask, *(branches or ())):
            digest.update(str((tuple(value.shape), str(value.dtype))).encode("ascii"))
            for chunk in value.detach().reshape(-1).split(8192):
                digest.update(chunk.cpu().contiguous().numpy().tobytes())
        return digest.hexdigest()

    def _step(self, cursor, inputs, *, token_index, valid_mask, feedback, internal_delta,
              best_pick, branch_inputs, learning, reservation):
        cursor._check_region(self)
        if cursor._phase not in {"step", "sequence"}:
            raise RuntimeError("cortical private transition lacks its explicit cursor phase")
        _finite_tensor(inputs, (cursor.batch_size, self.width), "cortical input", dtype=cursor.dtype, device=cursor.device)
        delta = _real(internal_delta, "cortical internal interval", positive=True)
        _integer(token_index, "cortical token index")
        active_best_pick = self._best_pick(best_pick, cursor)
        if branch_inputs is not None and not active_best_pick:
            raise ValueError("branch inputs cannot enter ordinary cortical processing")
        learning = self._learning(learning)
        if learning is not None:
            learning.track_cursor(cursor)
        mask = self._mask(valid_mask, cursor.batch_size, cursor.device)
        if not bool(mask.any().item()):
            raise ValueError("an entirely padded column is not an admitted cortical token")
        feedback = torch.zeros_like(inputs) if feedback is None else _finite_tensor(feedback,
            inputs.shape, "cortical feedback", dtype=cursor.dtype, device=cursor.device)
        if branch_inputs is not None:
            if type(branch_inputs) not in (tuple, list) or len(branch_inputs) != 2:
                raise ValueError("Best Pick needs exactly two cortical branch vectors")
            branch_inputs = tuple(_finite_tensor(value, inputs.shape, "Best Pick branch input",
                dtype=cursor.dtype, device=cursor.device) for value in branch_inputs)
        scratch = self.resources.acquire(131072, "Ultra bounded cortical packet identity scratch")
        try:
            digest = self._digest(cursor, inputs, feedback, mask, delta, best_pick, branch_inputs)
        finally:
            self.control_owner.retire(scratch, size=131072)
        if token_index != cursor.next_index:
            if cursor._receipt is not None and token_index == cursor._receipt[0] and digest == cursor._receipt[1]:
                return CorticalResult(cursor._receipt[2], cursor, _Reservation(self.control_owner, None, 0))
            raise ValueError("cortical token is out of order or repeats with different activity")
        _integer(cursor.next_index + 1, "cortical next token index")
        _integer(cursor._revision + 1, "cortical cursor revision")
        if any(step == _MAX_COUNTER and bool(valid) for step, valid in zip(cursor.steps, mask.detach().cpu().tolist())):
            raise OverflowError("cortical example step counter is full")
        signature = self.signature()
        states, spikes, counts = {}, {}, {}
        scale = 1. / math.sqrt(6 * self.width)
        old_states = cursor.states
        if self.coordination_enabled:
            from .ultra_torch_coordination import transition
            def project(source, target, values):
                owner = self.projections[source + "_" + target].owner
                trigger = owner._autograd_trigger if learning is not None else owner._autograd_trigger.detach()
                return _UltraLinearAutograd.apply(values, trigger, owner, False, learning is not None)
            states, spikes, counts, schedule = transition(self, cursor, inputs, feedback, mask, delta,
                token_index, branch_inputs, learning, cell=_cell, project=project, best_pick=active_best_pick)
            try:
                return self._complete_step(cursor, states, spikes, counts, inputs, mask, token_index,
                    digest, signature, reservation, schedule)
            except BaseException:
                if cursor._coordination is not schedule:
                    schedule._release(committed=False)
                raise
        for target in CORTICAL_ROLES:
            current = torch.zeros_like(inputs)
            for source in CORTICAL_ROLES:
                owner = self.projections[source + "_" + target].owner
                trigger = owner._autograd_trigger if learning is not None else owner._autograd_trigger.detach()
                current = current + scale * _UltraLinearAutograd.apply(old_states[source]["activity"], trigger,
                    owner, False, learning is not None)
            if target == "IV":
                current = current + inputs
            if target == "I":
                current = current + feedback
            branches = ((current, current) if branch_inputs is None else branch_inputs) if active_best_pick and target == "I" else None
            candidate, emitted = _cell(self, target, current, old_states[target], delta,
                branches=branches, learning=learning)
            active = mask.unsqueeze(1)
            states[target] = {name: torch.where(active, value, old_states[target][name]) for name, value in candidate.items()}
            emitted = torch.where(active, emitted, torch.zeros_like(emitted))
            if bool((cursor.counts[target] > _MAX_COUNTER - emitted).any().item()):
                raise OverflowError("cortical spike event counter is full")
            spikes[target] = torch.where(active, emitted, cursor.spikes[target])
            counts[target] = cursor.counts[target] + emitted
        return self._complete_step(cursor, states, spikes, counts, inputs, mask, token_index,
            digest, signature, reservation, None)

    def _complete_step(self, cursor, states, spikes, counts, inputs, mask, token_index,
                       digest, signature, reservation, schedule):
        output = torch.where(mask.unsqueeze(1), states["V"]["activity"], torch.zeros_like(inputs))
        if self.signature() != signature:
            raise RuntimeError("cortical authority changed during a read-only token trial")
        for role in CORTICAL_ROLES:
            for name, value in states[role].items():
                if not bool(torch.isfinite(value).all().item()):
                    raise ValueError("cortical dynamics overflowed before activity publication")
        output = _TapeAnchor.apply(output, reservation)
        old_schedule = cursor._coordination
        cursor.states, cursor.spikes, cursor.counts = states, spikes, counts
        cursor._coordination = schedule
        cursor.steps = tuple(step + int(valid) for step, valid in zip(cursor.steps, mask.detach().cpu().tolist()))
        cursor.next_index += 1
        cursor._revision += 1
        cursor._receipt = token_index, digest, output
        if torch.is_grad_enabled() and output.requires_grad and reservation not in cursor._tapes:
            cursor._tapes.append(reservation)
        if old_schedule is not None:
            old_schedule._release(committed=True)
        return CorticalResult(output, cursor, reservation)

    def step(self, cursor, inputs, *, token_index, valid_mask=None, feedback=None,
             internal_delta=1., best_pick=None, branch_inputs=None, learning=None):
        self._open()
        if isinstance(inputs, torch.Tensor) and inputs.device.type != "cpu":
            from .ultra_device_activity import require_device_activity
            require_device_activity(self.resources)
        with cursor._transition("step"), self.control_owner.read_scope():
            retry = type(token_index) is int and cursor._receipt is not None and token_index == cursor._receipt[0]
            reservation = (_Reservation(self.control_owner, None, 0) if retry else
                self._reservation(cursor.batch_size, 1, cursor.dtype,
                    differentiable=torch.is_grad_enabled() and
                    (isinstance(inputs, torch.Tensor) and inputs.requires_grad or learning is not None)))
            try:
                return self._step(cursor, inputs, token_index=token_index, valid_mask=valid_mask,
                    feedback=feedback, internal_delta=internal_delta, best_pick=best_pick,
                    branch_inputs=branch_inputs, learning=learning, reservation=reservation)
            except BaseException as error:
                committed = (type(token_index) is int and cursor.next_index == token_index + 1 and
                    cursor._receipt is not None and cursor._receipt[0] == token_index)
                if not committed or reservation not in cursor._tapes:
                    reservation.close(committed=committed)
                if isinstance(error, UltraTemporalCleanupError):
                    error.committed, error.operation = committed, "native-cortical-token"
                raise

    def sequence(self, inputs, *, attention_mask=None, feedback=None, cursor=None,
                 internal_delta=1., best_pick=None, branch_inputs=None, learning=None):
        self._open()
        if not isinstance(inputs, torch.Tensor) or inputs.ndim != 3 or inputs.shape[2] != self.width or inputs.shape[1] < 1:
            raise ValueError("cortical sequence must be [batch,time,width] with at least one token")
        if inputs.device.type != "cpu":
            from .ultra_device_activity import require_device_activity
            require_device_activity(self.resources)
        batch, tokens, _width = inputs.shape
        _finite_tensor(inputs, (batch, tokens, self.width), "cortical sequence")
        created = cursor is None
        cursor = cursor or self.new_cursor("sequence:" + str(id(inputs)), batch, device=inputs.device, dtype=inputs.dtype)
        cursor._check_region(self)
        with cursor._transition("sequence"), self.control_owner.read_scope():
            try:
                reservation = self._reservation(batch, tokens, inputs.dtype,
                    differentiable=torch.is_grad_enabled() and (inputs.requires_grad or learning is not None))
            except BaseException:
                if created:
                    cursor._close_in_phase(committed=False)
                raise
            previous = (cursor.states, cursor.spikes, cursor.counts, cursor.steps, cursor.next_index, cursor._receipt,
                        tuple(cursor._tapes), cursor._revision)
            previous_schedule = None if cursor._coordination is None else cursor._coordination._pin()
            try:
                _integer(cursor._epoch + 1, "cortical sequence rollback epoch")
                if attention_mask is None:
                    attention_mask = torch.ones((batch, tokens), dtype=torch.bool, device=inputs.device)
                if (not isinstance(attention_mask, torch.Tensor) or attention_mask.shape != (batch, tokens) or
                        attention_mask.dtype != torch.bool or attention_mask.device != inputs.device or
                        bool((attention_mask[:, 1:] & ~attention_mask[:, :-1]).any().item()) or
                        not bool(attention_mask.any(dim=1).all().item())):
                    raise ValueError("cortical attention mask needs right-padded nonempty rows")
                if feedback is not None:
                    _finite_tensor(feedback, inputs.shape, "cortical sequence feedback", dtype=inputs.dtype, device=inputs.device)
                if branch_inputs is not None:
                    if type(branch_inputs) not in (list, tuple) or len(branch_inputs) != 2:
                        raise ValueError("cortical branch sequences need exactly two inputs")
                    for value in branch_inputs:
                        _finite_tensor(value, inputs.shape, "cortical branch sequence", dtype=inputs.dtype, device=inputs.device)
                output, start = [], cursor.next_index
                for column in range(tokens):
                    mask = attention_mask[:, column]
                    if not bool(mask.any().item()):
                        output.append(torch.zeros_like(inputs[:, column]))
                        continue
                    result = self._step(cursor, inputs[:, column], token_index=start + column, valid_mask=mask,
                        feedback=None if feedback is None else feedback[:, column], internal_delta=internal_delta,
                        best_pick=best_pick, branch_inputs=None if branch_inputs is None else
                            tuple(value[:, column] for value in branch_inputs), learning=learning, reservation=reservation)
                    output.append(result.output)
                return CorticalResult(_TapeAnchor.apply(torch.stack(output, dim=1), reservation), cursor, reservation)
            except BaseException:
                changed = cursor._revision != previous[-1]
                cursor.states, cursor.spikes, cursor.counts, cursor.steps, cursor.next_index, cursor._receipt, tapes, revision = previous
                cursor._tapes = list(tapes)
                cursor._revision = revision
                current_schedule = cursor._coordination
                cursor._coordination, previous_schedule = previous_schedule, None
                if current_schedule is not None:
                    current_schedule._release(committed=False)
                if changed:
                    cursor._epoch += 1
                reservation.close()
                if created:
                    # Close outside the active cursor phase in the caller's
                    # finally path, rather than recursively entering close.
                    cursor._close_after_sequence = True
                raise
            finally:
                if previous_schedule is not None:
                    previous_schedule._release(committed=True)
                if getattr(cursor, "_close_after_sequence", False):
                    cursor._close_after_sequence = False
                    cursor._close_in_phase(committed=False)

    def learning_wave(self):
        return CorticalLearningWave(self)

    def inventory(self):
        control = self.control_owner.inventory()
        return {"format": "omni-ultra-tensor-cortical-region", "version": VERSION,
            "ownerId": self.owner_id, "width": self.width, "roleCount": 6,
            "projectionOwnerCount": 36, "projectionOwnerIds": tuple(owner.owner_id for owner in self.projection_owners),
            "packedProjectionBytes": sum(owner.matrix.packed_authoritative_bytes for owner in self.projection_owners),
            "controlOwner": control, "controlRegistryAttribute": CORTICAL_REGISTRY,
            "viewMetadataReserveBytes": self._view_metadata_bytes(),
            "cursorStateFamilies": STATE_NAMES, "cursorSpikeFamilies": ("spikes", "counts"),
            "cursorFloatingMasters": 0, "bestPickEnabled": self.best_pick_enabled,
            "dendritesRequireExplicitSearchScope": True, "fullCausalDerivatives": True,
            "nativeRoleCoordination": self.coordination_enabled,
            "coordinationWorkerSlots": self.coordination_workers,
            "nativeModelIntegrationComplete": False, "nativeCursorIntegrationComplete": False,
            "nativeCheckpointIntegrationComplete": False, "modalityCoordinationIntegrationComplete": False}

    def close(self):
        with self._lock:
            if self._active_wave is not None or self._scopes:
                raise RuntimeError("cannot close a cortical region during learning or Best Pick")
            if self.control_owner._readers or self.control_owner._mutation_phase is not None:
                raise RuntimeError("cannot close a cortical region during control admission or an active trajectory")
            if any(cursor._phase is not None for cursor in self._cursors):
                raise RuntimeError("cannot close a cortical region during a cursor transition")
            if any(owner._phase is not None or owner._trial_readers for owner in self._native_activity_owners):
                raise RuntimeError("cannot close a cortical region during native activity admission or compute")
            if self._closed:
                self.control_owner.retry_cleanup()
                return
            self._closing = True
            for owner in tuple(self._native_activity_owners):
                owner.close()
            for cursor in tuple(self._cursors):
                cursor.close()
            self.control_owner.close()
            lease, self._view_lease = self._view_lease, None
            self._closed = True
            self.control_owner.retire(lease, self.projections, self._view_metadata_bytes(), committed=True)


class CorticalLearningWave:
    """One explicitly owned full-causal batch, with exact packed rollback.

    The control derivative is d(loss)/d(normalized signed26 coordinate). It
    replaces the reference local surrogate's error-times-partial estimate, not
    its compact representation or remainder law. After summing *all* examples
    and times, -rate*gradient*26 is quantized with scale4096. Remainders stay in
    [-4095,4095]; outward saturation clears windup, as in the reference owner.

    This standalone core transaction intentionally owns only this region's36
    projections and controls. Joining a full native-model learning transaction
    requires an explicit host participant adapter; it is not implied here.
    """
    def __init__(self, region):
        self.region, self.thread = region, threading.get_ident()
        self.phase, self.active, self.failed, self.committed = "new", False, False, False
        self.outer = self.inner = None
        self.gradients = self.gradient_lease = self.candidate_lease = None
        self.gradient_bytes = 0
        self.gradient_scale = 1.
        self.seen, self.cursors = set(), {}
        self._cursor_leases = []
        self._cursor_schedules = {}
        self._control_signature = self._candidate = self._old_controls = None
        self._published = False
        self._joined_coordinator = None

    def check(self):
        if (not self.active or self.phase != "collecting" or self.failed or
                self.thread != threading.get_ident() or self.region._active_wave is not self):
            raise RuntimeError("cortical derivative/forward needs its exact collecting wave")
        if self.region.control_owner.signature() != self._control_signature:
            raise RuntimeError("cortical learned controls changed within the frozen batch")

    def begin(self):
        if self.phase != "new" or self.thread != threading.get_ident():
            raise RuntimeError("cortical wave cannot be reused or transferred to another thread")
        from .ultra_native_learning import _DeferredStep
        from .ultra_torch_ops import UltraLearningTransaction
        from .ultra_paged_gradients import UltraPagedGradientGrid
        region, controls = self.region, self.region.control_owner
        with region._lock:
            region._open()
            if region._active_wave is not None:
                raise RuntimeError("tensor cortex already has an active learning wave")
            region._active_wave = self
        try:
            with controls._phase("learning-admission"):
                _integer(controls._epoch + 1, "cortical rollback epoch")
                controls._active_wave = self
                self._control_signature = controls.signature()
                size = controls.required_bytes(controls.width) + 4096
                self.candidate_lease = region.resources.acquire(size, "Ultra cortical pre-admitted learned control candidate")
                paged = region.projection_owners[0].activity_state_format == "paged-integer-v3"
                self.gradient_bytes = 8192 + (0 if paged else 6 * len(CONTROL_NAMES) * region.width * 8)
                self.gradient_lease = region.resources.acquire(self.gradient_bytes, "Ultra cortical transient loss-control derivatives")
                self.gradients = (UltraPagedGradientGrid(region.projection_owners[0].paged_state_pool,
                    6 * len(CONTROL_NAMES), region.width) if paged else
                    torch.zeros((6 * len(CONTROL_NAMES), region.width), dtype=torch.float64))
                # The outer rollback is deliberate: an inner projection commit
                # may finish before a later control/cleanup failure. Its old
                # authority must remain independently owned until the combined
                # cortical publication has actually committed.
            # Do not hold the control mutex while acquiring projection locks:
            # collective readers use projection-owner -> control-owner order.
            # The explicit active-wave marker already freezes public controls.
            self.outer = UltraLearningTransaction(region.projection_owners).begin()
            count = sum(owner.matrix.rows * owner.matrix.columns + len(owner.matrix.parallel)
                for owner in region.projection_owners)
            self.inner = _DeferredStep(region.projection_owners, count).begin()
            self.active, self.phase = True, "collecting"
            return self
        except BaseException:
            self._discard()
            raise

    def track_cursor(self, cursor):
        self.check()
        if id(cursor) in self.cursors:
            return
        _integer(cursor._epoch + 1, "cortical cursor rollback epoch")
        self.phase = "registering-cursor"
        try:
            lease = self.region.resources.acquire(1024, "Ultra cortical cursor rollback metadata")
            self._cursor_leases.append((lease, 1024))
            self.cursors[id(cursor)] = (cursor, cursor.states, cursor.spikes, cursor.counts,
                cursor.steps, cursor.next_index, cursor._receipt, tuple(cursor._tapes), cursor._revision, cursor._epoch)
            if cursor._coordination is not None:
                self._cursor_schedules[id(cursor)] = cursor._coordination._pin()
        except BaseException:
            self.failed = True
            raise
        finally:
            self.phase = "collecting"

    def control_gradient(self, role, name, start, gradient):
        try:
            self.check()
            if (role not in CORTICAL_ROLES or name not in CONTROL_NAMES or type(start) is not int or start < 0 or
                    not isinstance(gradient, torch.Tensor) or gradient.ndim != 1 or gradient.numel() < 1 or
                    gradient.numel() > _CONTROL_TILE or start + gradient.numel() > self.region.width or
                    not bool(torch.isfinite(gradient).all().item())):
                raise ValueError("cortical control derivative must be a finite bounded family tile")
            row = CORTICAL_ROLES.index(role) * len(CONTROL_NAMES) + CONTROL_NAMES.index(name)
            self.phase = "collecting-control-gradient"
            # MPS cannot stage float64 on the accelerator while combining a
            # dtype/device .to request. The derivative itself was computed on
            # device; only its bounded canonical discrete-credit tile is read.
            part = (gradient.detach().to(dtype=torch.float64, device="cpu") if gradient.device.type == "cpu"
                else gradient.detach().cpu().to(dtype=torch.float64)).unsqueeze(0)
            if isinstance(self.gradients, torch.Tensor):
                destination = self.gradients[row:row + 1, start:start + gradient.numel()]
                candidate = destination + part
                if not bool(torch.isfinite(candidate).all().item()):
                    raise ValueError("combined cortical control derivative overflowed")
                destination.copy_(candidate)
            else:
                self.gradients.add_tile(row, start, part)
            self.seen.add((role, name))
        except BaseException:
            self.failed = True
            raise
        finally:
            if self.phase == "collecting-control-gradient":
                self.phase = "collecting"

    def _prepare_controls(self):
        controls = self.region.control_owner
        if not self.seen:
            return None
        _integer(controls.revision + 1, "cortical control revision")
        codes = {role: {name: array("b", vector) for name, vector in families.items()}
                 for role, families in controls.codes.items()}
        remainders = {role: {name: array("h", vector) for name, vector in families.items()}
                      for role, families in controls.remainders.items()}
        for role, name in sorted(self.seen):
            row = CORTICAL_ROLES.index(role) * len(CONTROL_NAMES) + CONTROL_NAMES.index(name)
            for start in range(0, self.region.width, _CONTROL_TILE):
                count = min(_CONTROL_TILE, self.region.width - start)
                values = (self.gradients[row, start:start + count] if isinstance(self.gradients, torch.Tensor)
                          else self.gradients.read_tile(row, 1, start, count)[0])
                for offset, gradient in enumerate(values.tolist()):
                    index = start + offset
                    gradient *= self.gradient_scale
                    delta = controls.learning_rate * max(-8., min(8., -gradient)) * dynamics._LEVELS
                    accumulated = remainders[role][name][index] + round(delta * dynamics._UPDATE_SCALE)
                    movement = math.trunc(accumulated / dynamics._UPDATE_SCALE)
                    replacement = max(-26, min(26, codes[role][name][index] + movement))
                    remainder = accumulated - movement * dynamics._UPDATE_SCALE
                    if replacement != codes[role][name][index] + movement:
                        remainder = 0
                    codes[role][name][index], remainders[role][name][index] = replacement, remainder
        return codes, remainders

    def _release_gradients(self, *, committed):
        from .ultra_torch import _PackedOwnerResources
        payload, lease = self.gradients, self.gradient_lease
        self.gradients, self.gradient_lease = None, None
        if lease is not None:
            readers = () if isinstance(payload, torch.Tensor) or payload is None else (payload,)
            self.region.control_owner.retire(_PackedOwnerResources(lease, readers), payload,
                self.gradient_bytes, committed=committed)

    def _retire_final(self, *, committed):
        from .ultra_torch_growth import LeaseGroup
        controls = self.region.control_owner
        schedules = tuple(self._cursor_schedules.values())
        self._cursor_schedules.clear()
        with (controls._phase("retire-native-event-snapshots", allow_wave=True, allow_pending=True)
                if controls._mutation_phase is None else nullcontext()):
            for schedule in schedules:
                schedule._release(committed=committed)
        leases = [lease for lease, _size in self._cursor_leases]
        size = sum(size for _lease, size in self._cursor_leases)
        self._cursor_leases.clear()
        if self.candidate_lease is not None:
            leases.append(self.candidate_lease)
            size += controls.required_bytes(controls.width) + 4096
            self.candidate_lease = None
        if self._old_controls is not None and committed:
            leases.append(self._old_controls[2])
            size += controls.required_bytes(controls.width) + 4096
        payload = (tuple(self.cursors.values()), self._candidate, self._old_controls)
        self.cursors.clear()
        self._candidate = self._old_controls = None
        if leases:
            controls.retire(LeaseGroup(leases), payload, size, committed=committed)

    def _uninstall(self):
        with self.region._lock, self.region.control_owner._lock:
            if self.region._active_wave is self:
                self.region._active_wave = None
            if self.region.control_owner._active_wave is self:
                self.region.control_owner._active_wave = None
        self.active, self.phase = False, "finished"

    def _rollback_cursor_schedules(self):
        controls = self.region.control_owner
        with (controls._phase("rollback-native-event-snapshots", allow_wave=True, allow_pending=True)
                if controls._mutation_phase is None else nullcontext()):
            for key, entry in self.cursors.items():
                cursor = entry[0]
                current = cursor._coordination
                cursor._coordination = self._cursor_schedules.pop(key, None)
                if current is not None:
                    current._release(committed=False)

    def commit(self):
        self._finish_allowed()
        try:
            self.check()
        except BaseException:
            self._discard()
            raise
        self.phase = "preparing-publication"
        controls = self.region.control_owner
        try:
            with controls._phase("prepare-control-gradient", allow_wave=True):
                self._candidate = self._prepare_controls()
                # Retire derivative scratch before either learned authority is
                # published. A storage cleanup failure is a full rollback.
            self._release_gradients(committed=False)
            self.inner.commit()
            if self._candidate is not None:
                with controls._phase("publish-control-gradient", allow_wave=True):
                    self._old_controls = (controls.codes, controls.remainders, controls._resident_lease,
                        controls.revision, controls._epoch)
                    controls.codes, controls.remainders = self._candidate
                    controls._resident_lease, self.candidate_lease = self.candidate_lease, None
                    controls.revision += 1
                    self._published = True
            try:
                self.outer.commit()
            except UltraTemporalCleanupError as error:
                if not self.outer.active and error.committed:
                    self.committed = True
                raise
            self.committed = True
        except BaseException as error:
            if not self.committed:
                self._discard()
                if isinstance(error, UltraTemporalCleanupError):
                    error.committed = False
                    error.operation = "cortical-learning-wave"
            else:
                try:
                    self._retire_final(committed=True)
                finally:
                    self._uninstall()
            raise
        try:
            for entry in self.cursors.values():
                entry[0]._detach()
            self._retire_final(committed=True)
        finally:
            self._uninstall()

    def _finish_allowed(self, *, _coordinator=None):
        if self._joined_coordinator is not None and _coordinator is not self._joined_coordinator:
            raise RuntimeError("joined cortical controls publish only through their all-model native coordinator")
        if (self.thread != threading.get_ident() or self.phase != "collecting" or
                self.region._active_wave is not self or self.region.control_owner._mutation_phase is not None or
                self.region.control_owner._readers or any(entry[0]._phase is not None for entry in self.cursors.values())):
            raise RuntimeError("cannot reenter cortical wave completion during admission, forward, backward or cleanup")

    def discard(self):
        if self.phase == "finished":
            return
        self._finish_allowed()
        self._discard()

    def _discard(self):
        if self.committed:
            raise RuntimeError("cannot discard a committed cortical learning wave")
        if self.phase == "finished":
            return
        if self.thread != threading.get_ident() or self.phase == "discarding":
            raise RuntimeError("cannot recursively discard or transfer a cortical learning wave")
        self.phase = "discarding"
        failures = []
        controls = self.region.control_owner
        try:
            if self.inner is not None and self.inner.phase != "finished":
                try:
                    self.inner.discard()
                except BaseException as error:
                    failures.append(error)
            if self._published:
                with controls._phase("rollback-control-gradient", allow_wave=True, allow_pending=True):
                    replacement = controls._resident_lease
                    controls.codes, controls.remainders, controls._resident_lease, controls.revision, epoch = self._old_controls
                    controls._epoch = epoch + 1
                    self.candidate_lease, self._published = replacement, False
            if self.outer is not None and self.outer.active:
                try:
                    self.outer.discard()
                except BaseException as error:
                    failures.append(error)
            self._rollback_cursor_schedules()
            for entry in self.cursors.values():
                cursor, states, spikes, counts, steps, next_index, receipt, tapes, revision, epoch = entry
                with cursor._lock:
                    cursor.states, cursor.spikes, cursor.counts, cursor.steps = states, spikes, counts, steps
                    cursor.next_index, cursor._receipt, cursor._tapes = next_index, receipt, list(tapes)
                    cursor._revision, cursor._epoch = revision, epoch + 1
            try:
                self._release_gradients(committed=False)
            except BaseException as error:
                failures.append(error)
            try:
                self._retire_final(committed=False)
            except BaseException as error:
                failures.append(error)
        finally:
            self._uninstall()
        if failures:
            first = failures[0]
            if isinstance(first, UltraTemporalCleanupError):
                first.committed, first.operation = False, "cortical-learning-rollback"
            raise first

    def __enter__(self):
        return self.begin()

    def __exit__(self, kind, error, traceback):
        if self.phase == "finished":
            return False
        if kind is not None:
            self.discard()
        else:
            self.commit()
        return False


from .exact_prefix_reuse import register_native_pure_module as _register_pure_module
_register_pure_module(globals())

