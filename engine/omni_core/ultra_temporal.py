"""Owned temporal primitives for the opt-in Ultra architecture.

This module deliberately imports neither the brain nor a tensor library. The
ordinary tiers do not use it. External capture timestamps, elapsed monotonic
time and internal simulation time are different quantities; none is inferred
from how many times a decoder happens to run.

Resource admission callbacks reserve before a mutation and may raise their
normal quota/pause exception. Returning ``None`` means admission was denied.
Release callbacks must be idempotent/no-throw in normal operation, as for the
engine's owned leases. Clock/frame owners additionally retain failed retirements
for explicit retry; a failing callback must leave its charge held. A callback
that releases its charge and then raises violates that failure-atomic contract.
Without callbacks the explicit item/byte limits still apply. Serialized output
is a caller-owned snapshot, not an additional uncharged long-lived runtime view.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import heapq
import math
import threading
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from functools import wraps
from typing import Callable, Iterator, Literal, Mapping


VERSION = 1
_SESSION_BYTES = 384
_RANGE_BYTES = 96
_EVENT_BYTES = 512
_FRAME_BYTES = 640
_MAX_INTEGER = (1 << 63) - 1


class UltraTemporalPause(RuntimeError):
    """The owner must increase admission or persist/page work before retrying."""


class UltraTemporalCleanupError(UltraTemporalPause):
    """Published state is coherent; retired process-local leases need retry.

    ``committed`` describes the failed operation, not an entire cross-owner
    observation. A frame can be committed while its enclosing clock observation
    is still pending. The host must resume that explicit phase rather than
    automatically consuming the observation or applying neural learning twice.
    """
    def __init__(self, pending_retirements: int, *, committed: bool):
        self.pending_retirements = pending_retirements
        self.committed = committed
        super().__init__(f"Ultra temporal cleanup awaits explicit retry for {pending_retirements} retired leases")


@contextmanager
def _clock_frame_phase(owner):
    """Fence callbacks before reserving, without rejecting the outer body checks."""
    if owner._clock_frame_busy:
        raise RuntimeError("cannot recursively reenter an Ultra clock/frame admission phase")
    owner._clock_frame_busy = True
    try:
        yield
    finally:
        owner._clock_frame_busy = False


def _clock_frame_mutation(method):
    @wraps(method)
    def guarded(owner, *args, **kwargs):
        with owner._lock, _clock_frame_phase(owner):
            return method(owner, *args, **kwargs)
    return guarded


@dataclass
class _ClockFrameRetirement:
    lease: object
    payload: object = None
    byte_count: int = 0


def _clock_frame_cleanup(owner, *, committed=True):
    count = 0
    while owner._retired_leases:
        entry = owner._retired_leases[0]
        try:
            entry.lease.release()
        except Exception as error:
            raise UltraTemporalCleanupError(len(owner._retired_leases), committed=committed) from error
        # No retired payload remains owned after its charge is successfully
        # released. Failing callbacks must keep their charge or be retry-safe.
        entry.payload = None
        owner._retired_leases.popleft()
        count += 1
    return count


def _text(value: object, name: str, maximum: int = 256) -> str:
    if not isinstance(value, str) or not value or len(value) > maximum:
        raise ValueError(f"{name} must be a nonempty string of at most {maximum} characters")
    if any(ord(char) < 32 for char in value):
        raise ValueError(f"{name} cannot contain control characters")
    return value


def _integer(value: object, name: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum or value > _MAX_INTEGER:
        raise ValueError(f"{name} must be an integer in [{minimum}, {_MAX_INTEGER}]")
    return value


def _seconds(value: object, name: str) -> float:
    if type(value) not in (int, float):
        raise ValueError(f"{name} must be a finite nonnegative time")
    try:
        result = float(value)
    except (OverflowError, ValueError) as error:
        raise ValueError(f"{name} must be a finite nonnegative time") from error
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"{name} must be a finite nonnegative time")
    return result


def _record(value: object, fields: set[str], name: str) -> Mapping:
    if not isinstance(value, Mapping) or set(value) != fields:
        raise ValueError(f"invalid {name} fields")
    return value


def _envelope(value: object, kind: str, owner_id: str, fields: set[str]) -> Mapping:
    result = _record(value, fields | {"version", "kind", "owner_id"}, kind)
    if type(result["version"]) is not int or result["version"] != VERSION:
        raise ValueError(f"unsupported {kind} version")
    if result["kind"] != kind or result["owner_id"] != owner_id:
        raise ValueError(f"{kind} has another kind or owner")
    return result


def _payload(value: object) -> bytes:
    if type(value) is not bytes:
        raise ValueError("temporal payload must be immutable bytes")
    return value


def _payload_state(payload: bytes, *, binary: bool = False) -> dict:
    if type(binary) is not bool:
        raise ValueError("temporal snapshot encoding must be an explicit boolean")
    return {"bytes" if binary else "base64": payload if binary else base64.b64encode(payload).decode("ascii"),
            "sha256": hashlib.sha256(payload).hexdigest()}


def _serialized_payload_size(value: object, maximum: int) -> int:
    binary = isinstance(value, Mapping) and "bytes" in value
    fields = _record(value, {"bytes" if binary else "base64", "sha256"}, "payload")
    digest = fields["sha256"]
    if (not isinstance(digest, str) or len(digest) != 64 or
            any(char not in "0123456789abcdef" for char in digest)):
        raise ValueError("invalid temporal payload checksum")
    if binary:
        payload = fields["bytes"]
        if type(payload) is not bytes or len(payload) > maximum:
            raise ValueError("serialized temporal payload exceeds its byte limit or is mutable")
        return len(payload)
    encoded = fields["base64"]
    if not isinstance(encoded, str) or len(encoded) > ((maximum + 2) // 3) * 4:
        raise ValueError("serialized temporal payload exceeds its byte limit")
    padding = len(encoded) - len(encoded.rstrip("="))
    if len(encoded) % 4 or padding > 2 or "=" in encoded[:-padding or None]:
        raise ValueError("invalid temporal payload encoding")
    size = len(encoded) // 4 * 3 - padding
    if size > maximum:
        raise ValueError("serialized temporal payload exceeds its byte limit")
    return size


def _read_payload(value: object, maximum: int) -> bytes:
    size = _serialized_payload_size(value, maximum)
    fields = value
    try:
        payload = fields["bytes"] if "bytes" in fields else base64.b64decode(fields["base64"], validate=True)
    except (ValueError, binascii.Error) as error:
        raise ValueError("invalid temporal payload encoding") from error
    if len(payload) != size or hashlib.sha256(payload).hexdigest() != fields["sha256"]:
        raise ValueError("invalid temporal payload checksum or size")
    return payload


class _Lease:
    def __init__(self, token: object = None, release: Callable[[object], None] | None = None):
        self.token, self._release = token, release
        self.released = False

    def release(self) -> None:
        if not self.released:
            if self._release is not None:
                self._release(self.token)
            self.released = True


@dataclass(frozen=True)
class ResourceHooks:
    """A reservation function and, optionally, a token-release function.

    When ``release`` is omitted a reserved token must have ``release()``. The
    functions are instance-local and are never included in a snapshot.
    """

    reserve: Callable[[int, str], object] | None = None
    release: Callable[[object], None] | None = None
    device_allocator: Callable[[], object] | None = None

    def __post_init__(self) -> None:
        if self.reserve is not None and not callable(self.reserve):
            raise ValueError("resource reserve must be callable")
        if self.release is not None and not callable(self.release):
            raise ValueError("resource release must be callable")
        if self.release is not None and self.reserve is None:
            raise ValueError("resource release requires a reserve callback")
        if self.device_allocator is not None and not callable(self.device_allocator):
            raise ValueError("device allocator resolver must be callable")

    def acquire(self, byte_count: int, purpose: str) -> _Lease:
        if self.reserve is None:
            return _Lease()
        token = self.reserve(byte_count, purpose)
        if token is None:
            raise UltraTemporalPause(f"Ultra awaits resources for {purpose}")
        if self.release is not None:
            return _Lease(token, self.release)
        release = getattr(token, "release", None)
        if not callable(release):
            raise TypeError("resource reservation must supply a release callback or releasable token")
        return _Lease(token, lambda owned: owned.release())


@dataclass(frozen=True)
class ObservationStamp:
    """One real capture identity and its two external time coordinates.

    ``observed_at`` is wall-clock seconds, ``monotonic_at`` is seconds in the
    capture session's monotonic domain, and ``sequence`` is that session's
    strictly increasing packet identity. A restarted capture clock requires a
    new session ID. Neither coordinate is the brain's logical simulation time.
    """

    session_id: str
    sequence: int
    observed_at: float
    monotonic_at: float

    def __post_init__(self) -> None:
        _text(self.session_id, "capture session")
        _integer(self.sequence, "capture sequence")
        object.__setattr__(self, "observed_at", _seconds(self.observed_at, "observation time"))
        object.__setattr__(self, "monotonic_at", _seconds(self.monotonic_at, "monotonic time"))

    @property
    def identity(self) -> tuple[str, int]:
        return self.session_id, self.sequence

    def snapshot(self) -> dict:
        return {"session_id": self.session_id, "sequence": self.sequence,
                "observed_at": self.observed_at, "monotonic_at": self.monotonic_at}

    @classmethod
    def restore(cls, value: object) -> ObservationStamp:
        fields = _record(value, {"session_id", "sequence", "observed_at", "monotonic_at"},
                         "observation stamp")
        return cls(**fields)


AdmissionStatus = Literal["accepted", "duplicate", "out_of_order", "clock_regressed",
                          "session_required", "retired_session"]


@dataclass(frozen=True)
class ObservationAdmission:
    stamp: ObservationStamp
    status: AdmissionStatus
    elapsed_seconds: float = 0.0
    wall_clock_delta: float | None = None
    sequence_gap: int = 0
    first_in_session: bool = False

    @property
    def accepted(self) -> bool:
        return self.status == "accepted"

    @property
    def wall_clock_regressed(self) -> bool:
        return self.wall_clock_delta is not None and self.wall_clock_delta < 0


@dataclass(frozen=True)
class SessionTransition:
    previous_session_id: str | None
    session_id: str
    changed: bool


@dataclass(frozen=True)
class _Session:
    ranges: tuple[tuple[int, int], ...]
    last_sequence: int | None
    last_observed_at: float | None
    last_monotonic_at: float | None
    leases: tuple[_Lease, ...]


class UltraTemporalClock:
    """Per-owner exactly-once observation boundary plus independent logical time.

    Session transitions are explicit: a late packet cannot switch capture back
    to a retired session. Accepted sequence intervals distinguish duplicates
    from out-of-order packets that fell into an earlier gap. The ledger never
    evicts old identities to make room; admission pauses at its allocated bound.
    """

    def __init__(self, owner_id: str, *, max_sessions: int, max_sequence_ranges: int,
                 resources: ResourceHooks | None = None):
        self.owner_id = _text(owner_id, "temporal owner")
        self.max_sessions = _integer(max_sessions, "max_sessions", 1)
        self.max_sequence_ranges = _integer(max_sequence_ranges, "max_sequence_ranges", 1)
        self.resources = resources or ResourceHooks()
        self.logical_time = 0.0
        self.active_session_id: str | None = None
        self._sessions: dict[str, _Session] = {}
        self._range_count = 0
        self._lock = threading.RLock()
        self._admitting = False
        self._closed = False
        self._clock_frame_busy = False
        self._retired_leases = deque()

    def _mutable(self) -> None:
        if self._closed:
            raise RuntimeError("Ultra temporal clock is closed")
        if self._admitting:
            raise RuntimeError("observation callback cannot mutate its clock recursively")
        if self._retired_leases:
            raise UltraTemporalCleanupError(len(self._retired_leases), committed=False)

    @_clock_frame_mutation
    def begin_session(self, session_id: str) -> SessionTransition:
        session_id = _text(session_id, "capture session")
        with self._lock:
            self._mutable()
            previous = self.active_session_id
            if session_id == previous:
                return SessionTransition(previous, session_id, False)
            if session_id in self._sessions:
                raise ValueError("a retired capture session cannot be reactivated")
            if len(self._sessions) >= self.max_sessions:
                raise UltraTemporalPause("Ultra capture session ledger awaits allocated capacity")
            lease = self.resources.acquire(_SESSION_BYTES + len(session_id) * 4,
                                           "Ultra observation session ledger")
            try:
                staged = dict(self._sessions)
                staged[session_id] = _Session((), None, None, None, (lease,))
            except BaseException:
                self._retired_leases.append(_ClockFrameRetirement(lease))
                _clock_frame_cleanup(self, committed=False)
                raise
            self._sessions = staged
            self.active_session_id = session_id
            return SessionTransition(previous, session_id, True)

    @_clock_frame_mutation
    def advance_internal(self, delta: float) -> float:
        delta = _seconds(delta, "internal time advance")
        with self._lock:
            self._mutable()
            value = self.logical_time + delta
            if not math.isfinite(value):
                raise ValueError("internal time advance would overflow")
            self.logical_time = value
            return value

    @_clock_frame_mutation
    def admit(self, stamp: ObservationStamp, *,
              apply: Callable[[ObservationAdmission], None] | None = None) -> ObservationAdmission:
        """Apply an admitted boundary once; failed application does not consume it.

        ``apply`` is optional and must itself be atomic or phase-aware/rolled
        back by the caller on error. A frame cleanup error marked committed
        does NOT consume this clock identity. The host must finish retirement,
        recognize the already-admitted frame, and resume later phases without
        applying neural state twice. Failure before a frame reservation leaves
        this identity available for ordinary retry.
        All ledger allocation/staging happens before ``apply``; successful
        application is followed only by a non-allocating state commit.
        """
        if not isinstance(stamp, ObservationStamp):
            raise ValueError("admission requires an ObservationStamp")
        if apply is not None and not callable(apply):
            raise ValueError("observation apply must be callable")
        with self._lock:
            self._mutable()
            if stamp.session_id != self.active_session_id:
                status = "retired_session" if stamp.session_id in self._sessions else "session_required"
                return ObservationAdmission(stamp, status)
            session = self._sessions[stamp.session_id]
            previous = session.last_sequence
            if previous is not None and stamp.sequence <= previous:
                duplicate = any(start <= stamp.sequence <= end for start, end in session.ranges)
                return ObservationAdmission(stamp, "duplicate" if duplicate else "out_of_order")
            if session.last_monotonic_at is not None and stamp.monotonic_at < session.last_monotonic_at:
                return ObservationAdmission(stamp, "clock_regressed")
            elapsed = 0.0 if session.last_monotonic_at is None else stamp.monotonic_at - session.last_monotonic_at
            wall_delta = None if session.last_observed_at is None else stamp.observed_at - session.last_observed_at
            receipt = ObservationAdmission(stamp, "accepted", elapsed, wall_delta,
                                           0 if previous is None else stamp.sequence - previous - 1,
                                           previous is None)
            extend_tail = bool(session.ranges and stamp.sequence == session.ranges[-1][1] + 1)
            lease = None
            if not extend_tail:
                if self._range_count >= self.max_sequence_ranges:
                    raise UltraTemporalPause("Ultra observation identity ledger awaits allocated capacity")
                lease = self.resources.acquire(_RANGE_BYTES, "Ultra admitted observation identities")
            try:
                ranges = (session.ranges[:-1] + ((session.ranges[-1][0], stamp.sequence),)
                          if extend_tail else session.ranges + ((stamp.sequence, stamp.sequence),))
                leases = session.leases if lease is None else session.leases + (lease,)
                staged = _Session(ranges, stamp.sequence, stamp.observed_at, stamp.monotonic_at, leases)
                if apply is not None:
                    self._admitting = True
                    try:
                        apply(receipt)
                    finally:
                        self._admitting = False
            except BaseException:
                if lease is not None:
                    self._retired_leases.append(_ClockFrameRetirement(lease))
                    _clock_frame_cleanup(self, committed=False)
                raise
            self._sessions[stamp.session_id] = staged
            self._range_count += int(not extend_tail)
            return receipt

    def snapshot(self) -> dict:
        with self._lock:
            if self._closed:
                raise RuntimeError("Ultra temporal clock is closed")
            return {"version": VERSION, "kind": "ultra-temporal-clock", "owner_id": self.owner_id,
                    "max_sessions": self.max_sessions, "max_sequence_ranges": self.max_sequence_ranges,
                    "logical_time": self.logical_time, "active_session_id": self.active_session_id,
                    "sessions": [{"session_id": identity, "ranges": [list(pair) for pair in session.ranges],
                                  "last_sequence": session.last_sequence,
                                  "last_observed_at": session.last_observed_at,
                                  "last_monotonic_at": session.last_monotonic_at}
                                 for identity, session in self._sessions.items()]}

    @classmethod
    def restore(cls, value: object, *, owner_id: str,
                resources: ResourceHooks | None = None) -> UltraTemporalClock:
        state = _envelope(value, "ultra-temporal-clock", owner_id,
                          {"max_sessions", "max_sequence_ranges", "logical_time", "active_session_id", "sessions"})
        result = cls(owner_id, max_sessions=state["max_sessions"],
                     max_sequence_ranges=state["max_sequence_ranges"], resources=resources)
        logical_time = _seconds(state["logical_time"], "internal time")
        records = state["sessions"]
        if not isinstance(records, list) or len(records) > result.max_sessions:
            raise ValueError("invalid observation session inventory")
        parsed = []
        identities = set()
        range_count = 0
        for item in records:
            item = _record(item, {"session_id", "ranges", "last_sequence", "last_observed_at",
                                  "last_monotonic_at"}, "observation session")
            identity = _text(item["session_id"], "capture session")
            if identity in identities:
                raise ValueError("duplicate capture session in temporal state")
            identities.add(identity)
            ranges = []
            raw_ranges = item["ranges"]
            if not isinstance(raw_ranges, list):
                raise ValueError("invalid admitted sequence ranges")
            for pair in raw_ranges:
                if not isinstance(pair, list) or len(pair) != 2:
                    raise ValueError("invalid admitted sequence range")
                start, end = (_integer(pair[0], "sequence range start"),
                              _integer(pair[1], "sequence range end"))
                if end < start or (ranges and start <= ranges[-1][1] + 1):
                    raise ValueError("admitted sequence ranges must be ordered and coalesced")
                ranges.append((start, end))
            range_count += len(ranges)
            if range_count > result.max_sequence_ranges:
                raise ValueError("admitted sequence inventory exceeds allocation")
            if ranges:
                last = _integer(item["last_sequence"], "last capture sequence")
                observed = _seconds(item["last_observed_at"], "last observation time")
                monotonic = _seconds(item["last_monotonic_at"], "last monotonic time")
                if last != ranges[-1][1]:
                    raise ValueError("last capture sequence disagrees with its admitted ranges")
            else:
                last = observed = monotonic = None
                if any(item[key] is not None for key in ("last_sequence", "last_observed_at", "last_monotonic_at")):
                    raise ValueError("empty capture session contains an observation cursor")
            parsed.append((identity, tuple(ranges), last, observed, monotonic))
        active = state["active_session_id"]
        if active is not None and (not isinstance(active, str) or active not in identities):
            raise ValueError("active capture session is missing from its ledger")
        if parsed and active is None:
            raise ValueError("a populated temporal clock has no active capture session")
        if parsed and active != parsed[-1][0]:
            raise ValueError("active capture session is not the newest explicit session")
        acquired = []
        try:
            for identity, ranges, last, observed, monotonic in parsed:
                leases = [result.resources.acquire(_SESSION_BYTES + len(identity) * 4,
                                                   "restore Ultra observation session ledger")]
                acquired.extend(leases)
                for _ in ranges:
                    lease = result.resources.acquire(_RANGE_BYTES, "restore Ultra admitted observation identities")
                    acquired.append(lease)
                    leases.append(lease)
                result._sessions[identity] = _Session(ranges, last, observed, monotonic, tuple(leases))
        except BaseException:
            for lease in reversed(acquired):
                lease.release()
            raise
        result.logical_time = logical_time
        result.active_session_id = active
        result._range_count = range_count
        return result

    @property
    def pending_retirements(self):
        with self._lock:
            return len(self._retired_leases)

    @_clock_frame_mutation
    def retry_retired_leases(self):
        with self._lock:
            return _clock_frame_cleanup(self, committed=False)

    @_clock_frame_mutation
    def close(self) -> None:
        """Release ownership after persistence or explicit deletion, not an observation reset."""
        with self._lock:
            if self.__dict__.get("_ultra_live_beforeimage") is not None:
                from .ultra_live_clock import _require_unpinned_clock
                _require_unpinned_clock(self)
            if not self._closed:
                _clock_frame_cleanup(self, committed=False)
                self._mutable()
                retired = deque(self._retired_leases)
                for session in self._sessions.values():
                    retired.extend(_ClockFrameRetirement(lease) for lease in session.leases)
                self._retired_leases = retired
                self._sessions.clear()
                self._range_count = 0
                self.active_session_id = None
                self._closed = True
            _clock_frame_cleanup(self)


@dataclass(frozen=True)
class DelayedEvent:
    ordinal: int
    pathway_id: str
    due_at: float
    payload: bytes


def _event_bytes(event: DelayedEvent) -> int:
    return _EVENT_BYTES + len(event.pathway_id) * 4 + len(event.payload)


@dataclass(frozen=True)
class QueueAdmissionParticipant:
    """Prebuilt composite-owner publication, with a no-throw pointer rollback.

    Preparing may allocate/fail; publish must only replace an already-built
    owner root and rollback must restore the previous root. Neither callback
    may mutate this queue. Arbitrary external side effects are not transactions.
    """

    publish: Callable[[], None]
    rollback: Callable[[], None]

    def __post_init__(self):
        if not callable(self.publish) or not callable(self.rollback):
            raise TypeError("queue participant requires publish and rollback callbacks")


@dataclass(frozen=True)
class _DelayedQueueRoot:
    heap: list
    next_ordinal: int
    used_bytes: int


@dataclass
class _QueueRetirement:
    lease: object
    byte_count: int
    payload: object = None


class UltraDelayedEventQueue:
    """Bounded, stable logical-time queue. Peeking never consumes work.

    The owner applies the earliest due event transactionally, then acknowledges
    its ordinal. Failure before acknowledgment leaves the event queued. Callers
    must serialize application/acknowledgment with other owner transactions.
    This avoids pretending that arbitrary callback side effects are rollbackable.
    """

    def __init__(self, owner_id: str, *, max_events: int, max_bytes: int,
                 resources: ResourceHooks | None = None):
        self.owner_id = _text(owner_id, "event owner")
        self.max_events = _integer(max_events, "max_events", 1)
        self.max_bytes = _integer(max_bytes, "max_bytes", 1)
        self.resources = resources or ResourceHooks()
        self._root = _DelayedQueueRoot([], 0, 0)
        self._retired_leases = deque()
        self._closed = False
        self._mutating = False
        self._lock = threading.RLock()

    @property
    def _heap(self): return self._root.heap

    @property
    def _next_ordinal(self): return self._root.next_ordinal

    @property
    def _used_bytes(self): return self._root.used_bytes

    @contextmanager
    def _mutation(self, *, cleanup=False):
        if self._mutating:
            raise RuntimeError("Ultra event queue mutation cannot reenter a resource/publication callback")
        if self._closed and not cleanup:
            raise RuntimeError("Ultra event queue is closed")
        if self._retired_leases and not cleanup:
            error = UltraTemporalCleanupError(len(self._retired_leases), committed=False)
            error.retirement_owner = self
            raise error
        self._mutating = True
        try:
            yield
        finally:
            self._mutating = False

    @staticmethod
    def _publish_participant(prepare, event):
        if prepare is None:
            return
        if not callable(prepare):
            raise TypeError("queue composite preparation must be callable")
        participant = prepare(event)
        if type(participant) is not QueueAdmissionParticipant:
            raise TypeError("queue preparation must return QueueAdmissionParticipant")
        try:
            participant.publish()
        except BaseException:
            participant.rollback()
            raise

    @property
    def pending_count(self) -> int:
        with self._lock:
            return len(self._heap)

    @property
    def retained_bytes(self) -> int:
        with self._lock:
            return self._used_bytes + sum(entry.byte_count for entry in self._retired_leases)

    @property
    def pending_retirements(self):
        with self._lock:
            return len(self._retired_leases)

    @property
    def retired_bytes(self):
        with self._lock:
            return sum(entry.byte_count for entry in self._retired_leases)

    def _cleanup_retired(self, *, committed):
        count = 0
        while self._retired_leases:
            entry = self._retired_leases[0]
            try:
                entry.lease.release()
            except Exception as cause:
                error = UltraTemporalCleanupError(len(self._retired_leases), committed=committed)
                error.retirement_owner = self
                raise error from cause
            entry.payload = None
            self._retired_leases.popleft()
            count += 1
        return count

    def retry_retired_leases(self):
        with self._lock, self._mutation(cleanup=True):
            return self._cleanup_retired(committed=False)

    def schedule(self, pathway_id: str, payload: bytes, *, due_at: float) -> DelayedEvent:
        return self.schedule_composite(pathway_id, payload, due_at=due_at)

    def schedule_composite(self, pathway_id: str, payload: bytes, *, due_at: float,
                           prepare: Callable[[DelayedEvent], QueueAdmissionParticipant] | None = None) -> DelayedEvent:
        """Admit queue and prepared owner state together, or leave both unchanged."""
        pathway_id = _text(pathway_id, "event pathway")
        payload, due_at = _payload(payload), _seconds(due_at, "event logical time")
        with self._lock, self._mutation():
            if self._next_ordinal >= _MAX_INTEGER:
                raise UltraTemporalPause("Ultra delayed event identity counter requires a new owner epoch")
            event = DelayedEvent(self._next_ordinal, pathway_id, due_at, payload)
            size = _event_bytes(event)
            if len(self._heap) >= self.max_events or self._used_bytes + size > self.max_bytes:
                raise UltraTemporalPause("Ultra delayed events await allocated queue capacity")
            lease = self.resources.acquire(size, "Ultra delayed pathway event")
            scratch = None
            scratch_bytes = 1024 + 128 * (len(self._heap) + 1)
            committed = False
            try:
                scratch = self.resources.acquire(scratch_bytes, "Ultra delayed heap index staging")
                staged = list(self._heap)
                heapq.heappush(staged, (due_at, event.ordinal, event, lease))
                root = _DelayedQueueRoot(staged, self._next_ordinal + 1, self._used_bytes + size)
                self._publish_participant(prepare, event)
                self._root = root
                committed = True
                return event
            finally:
                if not committed:
                    self._retired_leases.append(_QueueRetirement(lease, size, event))
                if scratch is not None:
                    self._retired_leases.append(_QueueRetirement(scratch, scratch_bytes))
                self._cleanup_retired(committed=committed)

    def peek_due(self, logical_time: float) -> DelayedEvent | None:
        logical_time = _seconds(logical_time, "queue logical time")
        with self._lock:
            if self._closed:
                raise RuntimeError("Ultra event queue is closed")
            return self._heap[0][2] if self._heap and self._heap[0][0] <= logical_time else None

    def acknowledge(self, ordinal: int) -> None:
        self.acknowledge_composite(ordinal)

    def acknowledge_composite(self, ordinal: int, *,
                              prepare: Callable[[DelayedEvent], QueueAdmissionParticipant] | None = None) -> None:
        ordinal = _integer(ordinal, "event ordinal")
        with self._lock, self._mutation():
            if not self._heap or self._heap[0][1] != ordinal:
                raise ValueError("only the earliest queued event may be acknowledged")
            event, lease = self._heap[0][2:]
            scratch_bytes = 1024 + 128 * len(self._heap)
            scratch = self.resources.acquire(scratch_bytes, "Ultra delayed acknowledgment index staging")
            committed = False
            try:
                staged = list(self._heap)
                heapq.heappop(staged)
                root = _DelayedQueueRoot(staged, self._next_ordinal, self._used_bytes - _event_bytes(event))
                self._publish_participant(prepare, event)
                self._root = root
                committed = True
            finally:
                if committed:
                    self._retired_leases.append(_QueueRetirement(lease, _event_bytes(event), event))
                self._retired_leases.append(_QueueRetirement(scratch, scratch_bytes))
                self._cleanup_retired(committed=committed)

    def snapshot(self, *, binary: bool = False) -> dict:
        with self._lock:
            if type(binary) is not bool:
                raise ValueError("temporal snapshot encoding must be an explicit boolean")
            if self._closed:
                raise RuntimeError("Ultra event queue is closed")
            return {"version": VERSION, "kind": "ultra-delayed-events", "owner_id": self.owner_id,
                    "max_events": self.max_events, "max_bytes": self.max_bytes,
                    "next_ordinal": self._next_ordinal,
                    "events": [{"ordinal": event.ordinal, "pathway_id": event.pathway_id,
                                "due_at": event.due_at, "payload": _payload_state(event.payload, binary=binary)}
                               for _, _, event, _ in sorted(self._heap)]}

    @classmethod
    def restore(cls, value: object, *, owner_id: str,
                resources: ResourceHooks | None = None) -> UltraDelayedEventQueue:
        state = _envelope(value, "ultra-delayed-events", owner_id,
                          {"max_events", "max_bytes", "next_ordinal", "events"})
        result = cls(owner_id, max_events=state["max_events"], max_bytes=state["max_bytes"], resources=resources)
        next_ordinal = _integer(state["next_ordinal"], "next event ordinal")
        records = state["events"]
        if not isinstance(records, list) or len(records) > result.max_events:
            raise ValueError("invalid delayed event inventory")
        parsed, ordinals = [], set()
        used = 0
        previous = None
        for item in records:
            item = _record(item, {"ordinal", "pathway_id", "due_at", "payload"}, "delayed event")
            ordinal = _integer(item["ordinal"], "event ordinal")
            if ordinal in ordinals or ordinal >= next_ordinal:
                raise ValueError("invalid delayed event ordinal inventory")
            ordinals.add(ordinal)
            pathway = _text(item["pathway_id"], "event pathway")
            due_at = _seconds(item["due_at"], "event logical time")
            payload_size = _serialized_payload_size(item["payload"], result.max_bytes)
            key = (due_at, ordinal)
            if previous is not None and key <= previous:
                raise ValueError("delayed event snapshot must be in deterministic due order")
            previous = key
            size = _EVENT_BYTES + len(pathway) * 4 + payload_size
            used += size
            if used > result.max_bytes:
                raise ValueError("delayed event inventory exceeds byte allocation")
            parsed.append((ordinal, pathway, due_at, item["payload"], size))
        acquired = []
        heap = []
        scratch_bytes = 1024 + 128 * len(parsed)
        scratch = result.resources.acquire(scratch_bytes, "restore Ultra delayed heap index staging")
        committed = False
        try:
            for ordinal, pathway, due_at, payload_state, size in parsed:
                lease = result.resources.acquire(size, "restore Ultra delayed pathway event")
                acquired.append(_QueueRetirement(lease, size, payload_state))
                event = DelayedEvent(ordinal, pathway, due_at, _read_payload(payload_state, result.max_bytes))
                heap.append((event.due_at, event.ordinal, event, lease))
            result._root = _DelayedQueueRoot(heap, next_ordinal, used)
            committed = True
        finally:
            if not committed:
                result._retired_leases.extend(reversed(acquired))
            result._retired_leases.append(_QueueRetirement(scratch, scratch_bytes))
            result._cleanup_retired(committed=committed)
        return result

    def close(self) -> None:
        """Release after the owner has persisted the queue or explicitly deleted it."""
        with self._lock:
            if self._mutating:
                raise RuntimeError("Ultra event queue close cannot reenter a resource/publication callback")
            with self._mutation(cleanup=True):
                if not self._closed:
                    previous = self._root
                    retired = deque(self._retired_leases)
                    retired.extend(_QueueRetirement(lease, _event_bytes(event), event) for _, _, event, lease in previous.heap)
                    self._retired_leases = retired
                    self._root = _DelayedQueueRoot([], previous.next_ordinal, 0)
                    self._closed = True
                self._cleanup_retired(committed=True)


@dataclass(frozen=True)
class CapturedFrame:
    stamp: ObservationStamp
    media_type: str
    payload: bytes


@dataclass(frozen=True)
class FrameWindow:
    """Left-masked real samples. Missing slots contain None, never copied frames."""

    session_id: str | None
    samples: tuple[CapturedFrame | None, ...]

    @property
    def validity(self) -> tuple[bool, ...]:
        return tuple(sample is not None for sample in self.samples)

    @property
    def frames(self) -> tuple[CapturedFrame, ...]:
        return tuple(sample for sample in self.samples if sample is not None)

    @property
    def complete(self) -> bool:
        return all(self.validity)


@dataclass(frozen=True)
class FrameAdmission:
    accepted: bool
    status: Literal["accepted", "duplicate", "out_of_order", "clock_regressed", "session_required"]
    evicted: tuple[tuple[str, int], ...] = ()


def _frame_bytes(frame: CapturedFrame) -> int:
    return _FRAME_BYTES + len(frame.stamp.session_id) * 4 + len(frame.media_type) * 4 + len(frame.payload)


class UltraFrameWindow:
    """Real recent frames retained within a per-owner byte/frame allocation.

    Eviction is explicit rolling-window retention, not model learning or source
    deletion. A new frame is reserved before older frames are retired, so denied
    admission leaves the complete previous window available. ``borrow()`` keeps
    its frame leases live while the encoder reads a window.
    """

    def __init__(self, owner_id: str, *, max_frames: int, max_bytes: int,
                 resources: ResourceHooks | None = None):
        self.owner_id = _text(owner_id, "frame owner")
        self.max_frames = _integer(max_frames, "max_frames", 1)
        self.max_bytes = _integer(max_bytes, "max_bytes", 1)
        self.resources = resources or ResourceHooks()
        self.session_id: str | None = None
        self._session_lease: _Lease | None = None
        self._frames: list[tuple[CapturedFrame, _Lease]] = []
        self._last_sequence: int | None = None
        self._last_monotonic_at: float | None = None
        self._used_bytes = 0
        self._closed = False
        self._borrowing = 0
        self._lock = threading.RLock()
        self._clock_frame_busy = False
        self._retired_leases = deque()

    @property
    def retained_bytes(self) -> int:
        with self._lock:
            return self._used_bytes

    def _mutable(self) -> None:
        if self._closed:
            raise RuntimeError("Ultra frame window is closed")
        if self._borrowing:
            raise RuntimeError("cannot mutate an Ultra frame window while its samples are borrowed")
        if self._retired_leases:
            raise UltraTemporalCleanupError(len(self._retired_leases), committed=False)

    @_clock_frame_mutation
    def begin_session(self, session_id: str) -> tuple[tuple[str, int], ...]:
        session_id = _text(session_id, "capture session")
        with self._lock:
            self._mutable()
            if session_id == self.session_id:
                return ()
            lease = self.resources.acquire(_SESSION_BYTES + len(session_id) * 4,
                                           "Ultra recent-frame session")
            try:
                evicted = tuple(frame.stamp.identity for frame, _ in self._frames)
                retired = deque(self._retired_leases)
                retired.extend(_ClockFrameRetirement(previous, frame, _frame_bytes(frame))
                               for frame, previous in self._frames)
                if self._session_lease is not None:
                    retired.append(_ClockFrameRetirement(self._session_lease))
            except BaseException:
                self._retired_leases.append(_ClockFrameRetirement(lease))
                _clock_frame_cleanup(self, committed=False)
                raise
            # Publish a complete, coherent capture identity before retiring any
            # previous storage. A cleanup failure must not resurrect old bytes
            # whose charges may already have been released.
            self._frames = []
            self._session_lease = lease
            self.session_id = session_id
            self._last_sequence = self._last_monotonic_at = None
            self._used_bytes = 0
            self._retired_leases = retired
            _clock_frame_cleanup(self)
            return evicted

    @_clock_frame_mutation
    def append(self, stamp: ObservationStamp, payload: bytes, *, media_type: str) -> FrameAdmission:
        if not isinstance(stamp, ObservationStamp):
            raise ValueError("a captured frame requires an ObservationStamp")
        frame = CapturedFrame(stamp, _text(media_type, "frame media type", 128), _payload(payload))
        if not frame.payload:
            raise ValueError("a real captured frame cannot have an empty payload")
        size = _frame_bytes(frame)
        with self._lock:
            self._mutable()
            if self.session_id != stamp.session_id:
                return FrameAdmission(False, "session_required")
            if self._last_sequence is not None and stamp.sequence <= self._last_sequence:
                retained = any(previous.stamp.sequence == stamp.sequence for previous, _ in self._frames)
                return FrameAdmission(False, "duplicate" if retained else "out_of_order")
            if self._last_monotonic_at is not None and stamp.monotonic_at < self._last_monotonic_at:
                return FrameAdmission(False, "clock_regressed")
            if size > self.max_bytes:
                raise UltraTemporalPause("a real Ultra frame exceeds its allocated window bytes")
            lease = self.resources.acquire(size, "Ultra real recent video frame")
            try:
                staged = self._frames + [(frame, lease)]
                used, evicted_count = self._used_bytes + size, 0
                while len(staged) - evicted_count > self.max_frames or used > self.max_bytes:
                    used -= _frame_bytes(staged[evicted_count][0])
                    evicted_count += 1
                evicted = tuple(previous.stamp.identity for previous, _ in staged[:evicted_count])
                retained = staged[evicted_count:]
                retired = deque(self._retired_leases)
                retired.extend(_ClockFrameRetirement(previous_lease, previous, _frame_bytes(previous))
                               for previous, previous_lease in staged[:evicted_count])
            except BaseException:
                self._retired_leases.append(_ClockFrameRetirement(lease, frame, size))
                _clock_frame_cleanup(self, committed=False)
                raise
            self._frames = retained
            self._used_bytes = used
            self._last_sequence = stamp.sequence
            self._last_monotonic_at = stamp.monotonic_at
            self._retired_leases = retired
            del staged
            _clock_frame_cleanup(self)
            return FrameAdmission(True, "accepted", evicted)

    @contextmanager
    def borrow(self) -> Iterator[FrameWindow]:
        """Borrow for immediate encoding; do not retain samples beyond this scope."""
        with self._lock:
            with _clock_frame_phase(self):
                if self._closed:
                    raise RuntimeError("Ultra frame window is closed")
                if self._retired_leases:
                    raise UltraTemporalCleanupError(len(self._retired_leases), committed=False)
                lease = self.resources.acquire(self.max_frames * 64 + 512,
                                               "Ultra borrowed frame-window mask and references")
                try:
                    samples = ((None,) * (self.max_frames - len(self._frames)) +
                               tuple(frame for frame, _ in self._frames))
                    self._borrowing += 1
                except BaseException:
                    self._retired_leases.append(_ClockFrameRetirement(lease))
                    _clock_frame_cleanup(self, committed=False)
                    raise
            try:
                # The admission fence ends before yield: ordinary nested user
                # borrows are allowed, while _borrowing keeps mutations fenced.
                yield FrameWindow(self.session_id, samples)
            finally:
                with _clock_frame_phase(self):
                    self._borrowing -= 1
                    try:
                        lease.release()
                    except Exception as error:
                        self._retired_leases.append(_ClockFrameRetirement(lease))
                        raise UltraTemporalCleanupError(len(self._retired_leases), committed=True) from error

    def snapshot(self, *, binary: bool = False) -> dict:
        with self._lock:
            if type(binary) is not bool:
                raise ValueError("temporal snapshot encoding must be an explicit boolean")
            if self._closed:
                raise RuntimeError("Ultra frame window is closed")
            return {"version": VERSION, "kind": "ultra-real-frame-window", "owner_id": self.owner_id,
                    "max_frames": self.max_frames, "max_bytes": self.max_bytes,
                    "session_id": self.session_id, "last_sequence": self._last_sequence,
                    "last_monotonic_at": self._last_monotonic_at,
                    "frames": [{"stamp": frame.stamp.snapshot(), "media_type": frame.media_type,
                                "payload": _payload_state(frame.payload, binary=binary)} for frame, _ in self._frames]}

    @classmethod
    def restore(cls, value: object, *, owner_id: str,
                resources: ResourceHooks | None = None) -> UltraFrameWindow:
        state = _envelope(value, "ultra-real-frame-window", owner_id,
                          {"max_frames", "max_bytes", "session_id", "last_sequence", "last_monotonic_at", "frames"})
        result = cls(owner_id, max_frames=state["max_frames"], max_bytes=state["max_bytes"], resources=resources)
        records = state["frames"]
        if not isinstance(records, list) or len(records) > result.max_frames:
            raise ValueError("invalid real-frame inventory")
        session = state["session_id"]
        if session is not None:
            session = _text(session, "capture session")
        parsed, used = [], 0
        for item in records:
            item = _record(item, {"stamp", "media_type", "payload"}, "real frame")
            stamp = ObservationStamp.restore(item["stamp"])
            media_type = _text(item["media_type"], "frame media type", 128)
            payload_size = _serialized_payload_size(item["payload"], result.max_bytes)
            if not payload_size:
                raise ValueError("a real captured frame cannot have an empty payload")
            if stamp.session_id != session:
                raise ValueError("real frame belongs to another capture session")
            if parsed and (stamp.sequence <= parsed[-1][0].sequence or
                           stamp.monotonic_at < parsed[-1][0].monotonic_at):
                raise ValueError("real frames must have increasing identities and monotonic times")
            size = _FRAME_BYTES + len(stamp.session_id) * 4 + len(media_type) * 4 + payload_size
            used += size
            if used > result.max_bytes:
                raise ValueError("real-frame inventory exceeds its byte allocation")
            parsed.append((stamp, media_type, item["payload"], size))
        if parsed:
            last_sequence = _integer(state["last_sequence"], "last real-frame sequence")
            last_monotonic = _seconds(state["last_monotonic_at"], "last real-frame monotonic time")
            if (last_sequence != parsed[-1][0].sequence or
                    last_monotonic != parsed[-1][0].monotonic_at):
                raise ValueError("real-frame cursor disagrees with its newest frame")
        else:
            last_sequence = last_monotonic = None
            if state["last_sequence"] is not None or state["last_monotonic_at"] is not None:
                raise ValueError("empty real-frame window has an observation cursor")
        acquired = []
        try:
            if session is not None:
                result._session_lease = result.resources.acquire(_SESSION_BYTES + len(session) * 4,
                                                                "restore Ultra recent-frame session")
                acquired.append(result._session_lease)
            for stamp, media_type, payload_state, size in parsed:
                lease = result.resources.acquire(size, "restore Ultra real recent video frame")
                acquired.append(lease)
                frame = CapturedFrame(stamp, media_type, _read_payload(payload_state, result.max_bytes))
                result._frames.append((frame, lease))
        except BaseException:
            for lease in reversed(acquired):
                lease.release()
            raise
        result.session_id = session
        result._last_sequence = last_sequence
        result._last_monotonic_at = last_monotonic
        result._used_bytes = used
        return result

    @property
    def pending_retirements(self):
        with self._lock:
            return len(self._retired_leases)

    @property
    def retired_bytes(self):
        with self._lock:
            return sum(entry.byte_count for entry in self._retired_leases)

    @_clock_frame_mutation
    def retry_retired_leases(self):
        with self._lock:
            return _clock_frame_cleanup(self, committed=False)

    @_clock_frame_mutation
    def close(self) -> None:
        """Release a persisted/deleted owner's window, never silently replace it."""
        with self._lock:
            if not self._closed:
                if self._borrowing:
                    raise RuntimeError("cannot close an Ultra frame window while its samples are borrowed")
                retired = deque(self._retired_leases)
                retired.extend(_ClockFrameRetirement(lease, frame, _frame_bytes(frame)) for frame, lease in self._frames)
                if self._session_lease is not None:
                    retired.append(_ClockFrameRetirement(self._session_lease))
                self._retired_leases = retired
                self._frames.clear()
                self._session_lease = None
                self._used_bytes = 0
                self._closed = True
            _clock_frame_cleanup(self)
