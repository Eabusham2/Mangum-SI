"""Ultra's real live-observation intervals, separate from active cognition.

Producer timestampMs is capture-session monotonic time, not Unix time. Wall
coordinates below are explicitly HOST RECEIPT dates. The existing per-brain
ActivityClock continues to own active computation time, including suspension.
No external interval becomes a fabricated internal tick or a required wait.
"""
from __future__ import annotations

from collections import deque
from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
import hashlib
import math
import threading
import time

from .ultra_temporal import (ObservationStamp, ResourceHooks, UltraTemporalClock,
                             UltraTemporalCleanupError, _clock_frame_phase, _clock_frame_cleanup,
                             _Session as _TemporalSession, _Lease as _TemporalLease)


FORMAT = "omni-ultra-live-observation-clocks"
_CHECKPOINT_KEY = object()


@dataclass(frozen=True)
class _Receipt:
    owner: object
    thread: int
    admission: object
    timing: dict


class UltraObservationRejected(RuntimeError):
    def __init__(self, status):
        self.status = status
        self.packet_consumed = status == "duplicate"
        self.automatic_retry_allowed = False
        super().__init__("Ultra live observation was not admitted: " + status)


class UltraLiveObservationClocks:
    def __init__(self, owner_id, *, resources=None):
        if type(owner_id) is not str or not owner_id or len(owner_id) > 256:
            raise ValueError("Ultra live clocks require a bounded brain identity")
        self.owner_id, self.resources = owner_id, resources or ResourceHooks()
        self._lock, self._busy, self._closed = threading.RLock(), True, False
        self._active, self._poisoned = None, False
        self._sessions, self._retired, self._metadata = {}, deque(), None
        self._checkpoint_boundary, self._checkpoint_retired = None, deque()
        try:
            self._metadata = self.resources.acquire(4096, "Ultra external clock registry")
        except BaseException:
            self._closed = True
            raise
        finally:
            self._busy = False

    def _clock_owner(self, session_id):
        return self.owner_id + ":capture:" + hashlib.sha256(session_id.encode("utf-8")).hexdigest()

    def _cleanup(self):
        while self._retired:
            value = self._retired[0]
            try:
                if type(value) is UltraTemporalClock:
                    value.retry_retired_leases(); value.close()
                else: value.release()
            except BaseException as cause:
                error = UltraTemporalCleanupError(len(self._retired), committed=False)
                error.retirement_owner = self
                raise error from cause
            self._retired.popleft()

    @contextmanager
    def _phase(self, *, cleanup=False):
        with self._lock:
            if self._busy or self._closed and not cleanup:
                raise RuntimeError("Ultra live-clock registry is closed or cannot reenter admission")
            if self._poisoned and not cleanup:
                raise RuntimeError("failed live neural effects require the existing explicit brain recovery boundary")
            self._busy = True
            try:
                if (self._retired or self._checkpoint_retired) and not cleanup:
                    error = UltraTemporalCleanupError(len(self._retired) + len(self._checkpoint_retired), committed=False)
                    error.retirement_owner = self
                    raise error
                yield
            finally: self._busy = False

    def _session(self, session_id):
        record = self._sessions.get(session_id)
        if record is not None: return record[0]
        lease = self.resources.acquire(2048 + len(session_id) * 4, "Ultra capture clock metadata")
        clock = None
        try:
            clock = UltraTemporalClock(self._clock_owner(session_id), max_sessions=1,
                max_sequence_ranges=(1 << 53) - 1, resources=self.resources)
            clock.begin_session(session_id)
            self._sessions[session_id] = (clock, lease)
            return clock
        except BaseException:
            if clock is not None: self._retired.append(clock)
            self._retired.append(lease); self._cleanup()
            raise

    def validate_receipt(self, value, *, session_id, sequence):
        if (type(value) is not _Receipt or value is not self._active or value.owner is not self or
                value.thread != threading.get_ident() or not self._busy or
                value.admission.stamp.identity != (session_id, sequence)):
            raise RuntimeError("live elapsed time requires its exact admitted observation receipt")
        return value.admission.elapsed_seconds

    def integrate(self, brain, current, packet):
        stamp = ObservationStamp(packet["session_id"], packet["sequence"], time.time(),
            float(packet["timestamp_ms"]) / 1000.0)
        with self._phase():
            clock, result = self._session(stamp.session_id), [None]
            def apply(admission):
                timing = {"externalElapsedSeconds": admission.elapsed_seconds,
                    "captureMonotonicSeconds": stamp.monotonic_at,
                    "hostReceiptUnixSeconds": stamp.observed_at, "wallTimeSource": "host-receipt",
                    "firstInCaptureSession": admission.first_in_session,
                    "internalActiveSeconds": brain._owned_activity_clock().now(),
                    "internalClockDomain": "active-cognition-seconds",
                    "externalClockDomain": "capture-session-monotonic-seconds"}
                receipt = _Receipt(self, threading.get_ident(), admission, timing)
                self._active = receipt
                try:
                    result[0] = brain._integrate_live_packet(current, **packet, _ultra_clock_receipt=receipt)
                except BaseException:
                    # The existing worker recovery/fence owns unknown partial
                    # neural effects. Never present a second call as safe retry.
                    self._poisoned = True
                    raise
                finally: self._active = None
            admission = clock.admit(stamp, apply=apply)
            if not admission.accepted: raise UltraObservationRejected(admission.status)
            return result[0]

    def snapshot(self):
        with self.save_boundary() as boundary: return boundary.capture()

    def checkpoint_metadata(self):
        """The real host's metadata reader may use its exact held snapshot."""
        boundary = self._checkpoint_boundary
        if boundary is None: return self.snapshot()
        return boundary.capture()

    @contextmanager
    def save_boundary(self):
        with self._phase(), ExitStack() as clocks:
            _hold_current_clocks(self, clocks)
            boundary = _LiveClockBoundary(_CHECKPOINT_KEY, self)
            self._checkpoint_boundary = boundary
            try:
                boundary.prepare()
                yield boundary
                boundary.validate()
            finally:
                self._checkpoint_boundary = None
                boundary.active = False
                try: boundary._release()
                except BaseException as cause:
                    self._checkpoint_retired.append(boundary)
                    error = UltraTemporalCleanupError(len(self._checkpoint_retired), committed=boundary.committed)
                    error.retirement_owner, error.operation_error = self, cause
                    raise error from cause
                finally: boundary.expire()

    @classmethod
    def restore(cls, value, *, owner_id, resources=None):
        if (type(value) is not dict or set(value) != {"format", "version", "ownerId", "sessions"} or
                value["format"] != FORMAT or type(value["version"]) is not int or value["version"] != 1 or
                value["ownerId"] != owner_id or type(value["sessions"]) is not list):
            raise ValueError("Ultra live-clock metadata has another owner/version/closure")
        result = cls(owner_id, resources=resources)
        try:
            with result._phase():
                for record in value["sessions"]:
                    if type(record) is not dict or set(record) != {"sessionId", "clock"}:
                        raise ValueError("Ultra capture clock record is malformed")
                    key = record["sessionId"]
                    if type(key) is not str or key in result._sessions:
                        raise ValueError("Ultra capture clocks need distinct source identities")
                    lease = result.resources.acquire(2048 + len(key) * 4, "Ultra restored capture clock metadata")
                    try:
                        clock = UltraTemporalClock.restore(record["clock"], owner_id=result._clock_owner(key),
                            resources=result.resources)
                        if clock.active_session_id != key or set(clock._sessions) != {key}:
                            result._retired.append(clock)
                            raise ValueError("Ultra capture clock lost its source-session binding")
                        result._sessions[key] = (clock, lease)
                    except BaseException as error:
                        retained = getattr(error, "retirement_owner", None)
                        if type(retained) is UltraTemporalClock: result._retired.append(retained)
                        result._retired.append(lease)
                        raise
            return result
        except BaseException as error:
            try: result.close()
            except BaseException as cleanup:
                cleanup.retirement_owner = result
                raise cleanup from error
            raise

    def retry_cleanup(self):
        with self._phase(cleanup=True), ExitStack() as clocks:
            _hold_current_clocks(self, clocks, cleanup=True)
            for clock, _lease in self._sessions.values(): _clock_frame_cleanup(clock, committed=False)
            while self._checkpoint_retired:
                boundary = self._checkpoint_retired[0]
                try: boundary._release()
                except BaseException as cause:
                    error = UltraTemporalCleanupError(len(self._checkpoint_retired), committed=boundary.committed)
                    error.retirement_owner, error.operation_error = self, cause
                    raise error from cause
                self._checkpoint_retired.popleft()
            self._cleanup()

    def close(self):
        _require_unpinned_clock(self)
        self.retry_cleanup()
        with self._phase(cleanup=True):
            for record in self._sessions.values(): self._retired.extend(record)
            self._sessions.clear()
            if self._metadata is not None:
                self._retired.append(self._metadata); self._metadata = None
            self._closed = True
            self._cleanup()


def _hold_current_clocks(owner, scopes, *, cleanup=False):
    if (type(owner._sessions) is not dict or any(type(key) is not str for key in owner._sessions)
            or owner._active is not None):
        raise RuntimeError("live-clock checkpoint awaits its actual complete observation boundary")
    for key in sorted(owner._sessions):
        record = owner._sessions[key]
        if type(key) is not str or type(record) is not tuple or len(record) != 2 or type(record[0]) is not UltraTemporalClock:
            raise ValueError("live-clock registry has a foreign source owner")
        clock = record[0]
        scopes.enter_context(clock._lock)
        scopes.enter_context(_clock_frame_phase(clock))
        if clock._closed or clock._admitting or clock._retired_leases and not cleanup:
            raise RuntimeError("live-clock source is closed, admitting or awaiting exact cleanup")


def _literal(value):
    """Closed, type-sensitive literal signature; no serialization hooks/IO."""
    kind = type(value)
    if value is None or kind in (str, int, bool): return kind.__name__, value
    if kind is float:
        if not math.isfinite(value): raise ValueError("live clock contains nonfinite time")
        return "float", value.hex()
    if kind is dict:
        if any(type(key) is not str for key in value): raise ValueError("live-clock metadata keys must be textual")
        return "dict", tuple((key, _literal(item)) for key, item in value.items())
    if kind in (tuple, list): return kind.__name__, tuple(_literal(item) for item in value)
    raise ValueError("live-clock checkpoint contains a nonliteral source")


def _clock_signature(owner):
    if (type(owner) is not UltraLiveObservationClocks or not owner._busy or owner._closed
            or owner._active is not None or owner._poisoned or owner._retired or owner._checkpoint_retired
            or type(owner._sessions) is not dict or type(owner._metadata) is not _TemporalLease
            or owner._metadata.released):
        raise RuntimeError("live-clock checkpoint has no exact quiescent owner phase")
    result = []
    for key, (clock, lease) in owner._sessions.items():
        if (type(key) is not str or type(clock) is not UltraTemporalClock or type(lease) is not _TemporalLease
                or lease.released or not clock._clock_frame_busy or clock._closed or clock._admitting
                or clock._retired_leases or clock.owner_id != owner._clock_owner(key)
                or clock.resources is not owner.resources or type(clock._sessions) is not dict
                or clock.active_session_id != key or tuple(clock._sessions) != (key,)):
            raise ValueError("live-clock source lost its actual capture-session identity")
        sessions = []
        ranges = 0
        for identity, session in clock._sessions.items():
            if (type(session) is not _TemporalSession or type(session.ranges) is not tuple
                    or type(session.leases) is not tuple or any(type(lease) is not _TemporalLease or lease.released for lease in session.leases)
                    or any(type(pair) is not tuple or len(pair) != 2
                    or any(type(value) is not int for value in pair) for pair in session.ranges)):
                raise ValueError("live-clock sequence frontiers must be closed immutable ranges")
            ranges += len(session.ranges)
            sessions.append((identity, id(session), session.ranges, session.last_sequence,
                _literal(session.last_observed_at), _literal(session.last_monotonic_at),
                tuple((id(value), value.released) for value in session.leases)))
        if ranges != clock._range_count: raise ValueError("live-clock range inventory changed")
        result.append((key, id(clock), id(clock._lock), id(clock._sessions), id(lease), lease.released,
            clock.owner_id, clock.max_sessions, clock.max_sequence_ranges, _literal(clock.logical_time),
            clock.active_session_id, clock._range_count, tuple(sessions)))
    return (owner.owner_id, id(owner.resources), id(owner._lock), id(owner._sessions),
        id(owner._metadata), owner._metadata is not None and owner._metadata.released, tuple(result))


class _LiveClockBoundary:
    def __init__(self, key, owner):
        if key is not _CHECKPOINT_KEY: raise ValueError("live clock source boundary must be issued by its owner")
        self.key, self.owner, self.thread = key, owner, threading.get_ident()
        self.active, self.committed, self.lease, self.record, self.literal = True, False, None, None, None
        self.before = _clock_signature(owner)

    def prepare(self):
        owner = self.owner
        size = 16384 + sum(8192 + len(key) * 32 + clock._range_count * 1024
            for key, (clock, _lease) in owner._sessions.items())
        self.lease = owner.resources.acquire(size, "Ultra capture clock snapshot metadata held through complete CAS")
        if _clock_signature(owner) != self.before:
            raise ValueError("live-clock source changed during held snapshot admission")
        self.record = {"format": FORMAT, "version": 1, "ownerId": owner.owner_id,
            "sessions": [{"sessionId": key, "clock": clock.snapshot()} for key, (clock, _lease) in owner._sessions.items()]}
        self.literal = _literal(self.record)
        self.validate()

    def validate(self):
        if (self.key is not _CHECKPOINT_KEY or not self.active or self.thread != threading.get_ident()
                or self.owner is None or self.owner._checkpoint_boundary is not self):
            raise RuntimeError("live-clock source validation requires its exact active same-thread boundary")
        if _clock_signature(self.owner) != self.before or _literal(self.record) != self.literal:
            raise ValueError("live-clock source or prepared metadata changed before complete publication")
        return True

    def capture(self):
        self.validate()
        return self.record

    def mark_committed(self):
        self.validate()
        self.committed = True

    def _release(self):
        if self.lease is not None: self.lease.release(); self.lease = None

    def expire(self):
        self.record = self.literal = self.before = self.owner = None


class _BrainClockBoundary:
    def __init__(self, brain, owner, boundary):
        self.brain, self.owner, self.boundary = brain, owner, boundary
        self.thread, self.active = threading.get_ident(), True

    def validate(self):
        if (not self.active or self.thread != threading.get_ident()
                or self.brain.__dict__.get("_ultra_live_observation_clocks") is not self.owner):
            raise ValueError("brain live-clock alias changed from its held complete checkpoint source")
        if self.owner is not None:
            if self.owner.owner_id != self.brain.brain_id: raise ValueError("brain live-clock source belongs to another brain")
            self.boundary.validate()
        return True

    def capture(self):
        self.validate()
        return None if self.boundary is None else self.boundary.capture()

    def mark_committed(self):
        self.validate()
        if self.boundary is not None: self.boundary.mark_committed()


@contextmanager
def brain_live_clock_boundary(brain):
    owner = brain.__dict__.get("_ultra_live_observation_clocks")
    if owner is not None and (type(owner) is not UltraLiveObservationClocks or owner.owner_id != brain.brain_id):
        raise ValueError("brain checkpoint requires its exact live-observation clock registry")
    with ExitStack() as scopes:
        child = None if owner is None else scopes.enter_context(owner.save_boundary())
        boundary = _BrainClockBoundary(brain, owner, child)
        try:
            yield boundary
            boundary.validate()
        finally:
            boundary.active = False
            boundary.brain = boundary.owner = boundary.boundary = None


def complete_live_clock_source(scopes, brain):
    """Freeze CURRENT observation frontiers only for this publication.

    A live source beforeimage is deliberately not borrowed: observations may
    advance during its active generation, before this shorter final-CAS fence.
    """
    return scopes.enter_context(brain_live_clock_boundary(brain))


def _require_unpinned_clock(owner):
    retained = owner.__dict__.get("_ultra_live_beforeimage")
    if retained is not None:
        if type(retained) is not UltraLiveClockBeforeimage or retained.closed:
            raise RuntimeError("live clock has foreign beforeimage lifetime custody")
        raise RuntimeError("live clock retirement must await its actual source transaction")


class UltraLiveClockBeforeimage:
    """Prepaid same-object clock rewind; current observations remain usable.

    Session records and their existing lease tuples are immutable. Retain only
    the original dictionaries and lease IDs, then move (rather than clone) the
    potentially larger CURRENT dictionaries on abort. No recovery admission or
    new clock constructor is needed. Displaced leases retire under all-clock
    guards after the enclosing host/SQL recovery has settled.
    """
    def __init__(self, key, brain, source, resources):
        if (key is not _CHECKPOINT_KEY or type(source) is not _BrainClockBoundary
                or source.brain is not brain or type(resources) is not ResourceHooks):
            raise ValueError("live clock beforeimage requires its exact held brain source")
        source.validate()
        self.key, self.brain, self.owner = key, brain, source.owner
        self.thread, self.closed, self.applied, self.prepared = threading.get_ident(), False, False, False
        self.absent = "_ultra_live_observation_clocks" not in brain.__dict__
        self.lease, self.original, self.kept, self.current, self._fences = None, (), set(), None, None
        self._cleaner, self._pending_release, self._settled = None, None, False
        owner = self.owner
        if owner is not None and owner.__dict__.get("_ultra_live_beforeimage") is not None:
            raise RuntimeError("live clock already belongs to another source transaction")
        size = 32768 if owner is None else 32768 + sum(8192 + clock._range_count * 1024 + len(name) * 32
            for name, (clock, _lease) in owner._sessions.items())
        self.lease = resources.acquire(size, "Ultra retained original live-clock dictionaries and lease inventory")
        source.validate()
        if owner is not None:
            self.sessions = dict(owner._sessions)
            self.owner_fields = (owner._metadata, owner._poisoned, owner._closed)
            self._original_resources = owner.resources
            records = []
            for name, (clock, metadata) in self.sessions.items():
                records.append((name, clock, metadata, dict(clock._sessions), clock.logical_time,
                    clock.active_session_id, clock._range_count, clock.owner_id, clock.max_sessions,
                    clock.max_sequence_ranges, clock.resources))
                self.kept.add(id(metadata))
                for session in clock._sessions.values(): self.kept.update(id(value) for value in session.leases)
            self.kept.add(id(owner._metadata))
            self.original = tuple(records)
            # These pins prevent ordinary close from releasing an original
            # lease while admissions continue on the same live owners.
            owner.__dict__["_ultra_live_beforeimage"] = self
            for _name, clock, *_rest in self.original: clock.__dict__["_ultra_live_beforeimage"] = self
        self.prepared = True

    def _require(self):
        if self.key is not _CHECKPOINT_KEY or self.closed or self.thread != threading.get_ident():
            raise RuntimeError("live clock beforeimage is expired, foreign or on another thread")

    def validate_original(self):
        self._require()
        if self.brain.__dict__.get("_ultra_live_observation_clocks") is not self.owner:
            raise ValueError("original live clock registry alias changed during source capture")
        if self.owner is not None:
            if self.owner.__dict__.get("_ultra_live_beforeimage") is not self:
                raise ValueError("original live clock lost its exact source lifetime pin")
            if (self.owner._sessions != self.sessions or self.owner._metadata is not self.owner_fields[0]
                    or self.owner._poisoned != self.owner_fields[1] or self.owner._closed != self.owner_fields[2]):
                raise ValueError("original live clock registry changed before source activation or after rewind")
            for _name, clock, _metadata, sessions, logical, active, count, *_rest in self.original:
                if (clock._sessions != sessions or clock.logical_time != logical
                        or clock.active_session_id != active or clock._range_count != count):
                    raise ValueError("original live clock changed before source activation")

    def install_guards(self):
        self._require()
        if self._fences is not None: return
        current = self.brain.__dict__.get("_ultra_live_observation_clocks")
        if current is not None and (type(current) is not UltraLiveObservationClocks
                or current.owner_id != self.brain.brain_id):
            raise ValueError("live clock rewind cannot adopt another registry")
        if self.owner is not None and current is not self.owner:
            raise ValueError("live clock rewind lost the original same-object registry")
        if (self.prepared and self.owner is not None and (current._metadata is not self.owner_fields[0]
                or current.resources is not self._original_resources)):
            raise ValueError("live clock rewind cannot replace original registry admissions")
        scopes = ExitStack()
        try:
            if current is not None:
                scopes.enter_context(current._phase(cleanup=True))
                _hold_current_clocks(current, scopes, cleanup=True)
            for name, clock, metadata, _sessions, _logical, _active, _count, owner_id, maximum, ranges, resources in self.original:
                if (current._sessions.get(name) != (clock, metadata) or clock._closed
                        or clock.owner_id != owner_id or clock.max_sessions != maximum
                        or clock.max_sequence_ranges != ranges or clock.resources is not resources
                        or clock.__dict__.get("_ultra_live_beforeimage") is not self):
                    raise ValueError("live clock rewind lost an original clock or its geometry")
            if any(value.released for value in self._original_leases()):
                raise ValueError("live clock rewind lost an original retained admission")
            self._fences = scopes
            self._guard_owner = current
        except BaseException:
            scopes.close()
            raise

    def _original_leases(self):
        if self.owner is None or not self.prepared: return
        yield self.owner_fields[0]
        for _name, _clock, metadata, sessions, *_rest in self.original:
            yield metadata
            for session in sessions.values(): yield from session.leases

    def prepare_publication(self):
        self.install_guards()
        if self.current is not None: return
        owner = self._guard_owner
        self._current_absent = "_ultra_live_observation_clocks" not in self.brain.__dict__
        self.current = (owner, None if owner is None else owner._sessions,
            None if owner is None else (owner._metadata, owner._poisoned, owner._closed, owner._retired, owner._checkpoint_retired),
            tuple((clock, clock._sessions, clock.logical_time, clock.active_session_id, clock._range_count,
                clock._retired_leases) for _name, clock, *_rest in self.original))
        self._current_signature = live_clock_identity_signature(self.brain)
        # Empty replacement retirement deques are prepared, not allocated by
        # callback-free apply/rollback below.
        self._empty = deque(), deque()
        self._clock_empty = tuple(deque() for _record in self.original)
        self._discard_sessions = {}

    def apply(self):
        self._require()
        if self.current is None or self._fences is None or self.applied:
            raise RuntimeError("live clock rewind has no exact prepared publication")
        if live_clock_identity_signature(self.brain) != self._current_signature:
            raise ValueError("current live clock source changed before recovery publication")
        owner = self.owner
        if self.absent: self.brain.__dict__.pop("_ultra_live_observation_clocks", None)
        else: self.brain.__dict__["_ultra_live_observation_clocks"] = owner
        if owner is not None:
            owner.__dict__.update(_sessions=self.sessions, _metadata=self.owner_fields[0],
                _poisoned=self.owner_fields[1], _closed=self.owner_fields[2],
                _retired=self._empty[0], _checkpoint_retired=self._empty[1])
            for index, (_name, clock, _metadata, sessions, logical, active, count, *_rest) in enumerate(self.original):
                clock.__dict__.update(_sessions=sessions, logical_time=logical, active_session_id=active,
                    _range_count=count, _retired_leases=self._clock_empty[index])
        self.applied = True

    def rollback(self):
        self._require()
        if not self.applied: return
        owner, sessions, fields, clocks = self.current
        if self._current_absent: self.brain.__dict__.pop("_ultra_live_observation_clocks", None)
        else: self.brain.__dict__["_ultra_live_observation_clocks"] = owner
        if owner is not None:
            owner.__dict__.update(_sessions=sessions, _metadata=fields[0], _poisoned=fields[1],
                _closed=fields[2], _retired=fields[3], _checkpoint_retired=fields[4])
            for clock, values, logical, active, count, retired in clocks:
                clock.__dict__.update(_sessions=values, logical_time=logical, active_session_id=active,
                    _range_count=count, _retired_leases=retired)
        self.applied = False

    def _displaced_leases(self):
        owner, sessions, fields, clocks = self.current
        if owner is None: return
        if self.owner is None: yield fields[0]
        originals = {id(clock) for _name, clock, *_rest in self.original}
        for clock, metadata in sessions.values():
            if id(metadata) not in self.kept: yield metadata
            values = next((item[1] for item in clocks if item[0] is clock), clock._sessions)
            for session in values.values():
                for lease in session.leases:
                    if id(lease) not in self.kept: yield lease
            retired = next((item[5] for item in clocks if item[0] is clock), clock._retired_leases)
            for entry in retired:
                if id(entry.lease) not in self.kept: yield entry.lease
            if id(clock) not in originals:
                clock.__dict__.update(_closed=True, active_session_id=None, _range_count=0,
                    _sessions=self._discard_sessions)
        for value in fields[3]:
            if type(value) is _TemporalLease: yield value
            elif type(value) is UltraTemporalClock:
                for session in value._sessions.values(): yield from session.leases
                for entry in value._retired_leases: yield entry.lease
            else: raise ValueError("live clock retirement contains a foreign resource")
        for boundary in fields[4]:
            if type(boundary) is not _LiveClockBoundary: raise ValueError("live clock checkpoint retirement is foreign")
            if boundary.lease is not None: yield boundary.lease

    def close(self, *, restored=False):
        if self.closed: return
        self._require()
        self.install_guards()
        if restored != self.applied:
            raise RuntimeError("live clock retirement must match actual host publication fate")
        if restored:
            if self._cleaner is None: self._cleaner = iter(self._displaced_leases())
            while True:
                if self._pending_release is None:
                    try: self._pending_release = next(self._cleaner)
                    except StopIteration: break
                if type(self._pending_release) is not _TemporalLease:
                    raise ValueError("live clock cannot retire a foreign admission")
                self._pending_release.release(); self._pending_release = None
            if self.owner is None and self.current[0] is not None:
                self.current[0].__dict__.update(_closed=True, _sessions=self._discard_sessions,
                    _metadata=None, _retired=self._empty[0], _checkpoint_retired=self._empty[1])
        if self.lease is not None: self.lease.release(); self.lease = None
        if self.owner is not None:
            if self.owner.__dict__.get("_ultra_live_beforeimage") is self:
                self.owner.__dict__.pop("_ultra_live_beforeimage", None)
            for _name, clock, *_rest in self.original:
                if clock.__dict__.get("_ultra_live_beforeimage") is self:
                    clock.__dict__.pop("_ultra_live_beforeimage", None)
        self._fences.close(); self._fences = None
        self.closed = True
        self.brain = self.owner = self.current = self._guard_owner = self._cleaner = None
        self.original, self.kept = (), set()
        self.__dict__.pop("sessions", None)
        self.__dict__.pop("owner_fields", None)


def capture_live_clock_beforeimage(brain, source, *, resources):
    value = UltraLiveClockBeforeimage.__new__(UltraLiveClockBeforeimage)
    try: value.__init__(_CHECKPOINT_KEY, brain, source, resources)
    except BaseException as error:
        if value.__dict__.get("key") is _CHECKPOINT_KEY: error.retirement_owner = value
        raise
    return value


def live_clock_identity_signature(brain):
    """Raw closed source identity/frontiers, without snapshot/admission hooks."""
    owner = brain.__dict__.get("_ultra_live_observation_clocks")
    if owner is None: return None
    if type(owner) is not UltraLiveObservationClocks or type(owner._sessions) is not dict:
        raise ValueError("live clock source requires its actual literal registry")
    records = []
    for name, record in owner._sessions.items():
        if type(name) is not str or type(record) is not tuple or len(record) != 2:
            raise ValueError("live clock source registry row is malformed")
        clock, metadata = record
        if type(clock) is not UltraTemporalClock or type(metadata) is not _TemporalLease:
            raise ValueError("live clock source contains a foreign temporal owner")
        sessions = []
        for key, session in clock._sessions.items():
            if type(key) is not str or type(session) is not _TemporalSession:
                raise ValueError("live clock source contains a foreign session")
            sessions.append((key, id(session), _literal(session.ranges), session.last_sequence,
                _literal(session.last_observed_at), _literal(session.last_monotonic_at),
                tuple((id(lease), lease.released) for lease in session.leases)))
        records.append((name, id(clock), clock.owner_id, id(clock.resources), id(clock._sessions),
            clock.max_sessions, clock.max_sequence_ranges, _literal(clock.logical_time),
            clock.active_session_id, clock._range_count, clock._closed, id(metadata), metadata.released,
            tuple(sessions)))
    return (id(owner), owner.owner_id, id(owner.resources), id(owner._sessions),
        owner._poisoned, owner._closed, id(owner._metadata), owner._metadata is not None and owner._metadata.released,
        tuple(records))


__all__ = ["UltraLiveObservationClocks", "UltraObservationRejected", "brain_live_clock_boundary", "complete_live_clock_source"]
