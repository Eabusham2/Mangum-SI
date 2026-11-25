"""Sparse, learned logical transmission delays for Ultra pathways only.

An observed/executed receiving event credits an identified timestamped source
activity. The local squared timing-error rule changes a packed uint32 delay
code; fractional eligibility accumulates until a discrete step is justified.
Neither the caller nor a UI supplies a per-pathway delay. Logical delay never
sleeps or waits for human nerve-conduction speeds.

Source histories and outcomes are bounded, owned records, not dense state for
every inactive contact. Exhaustion pauses admission without erasing identities.
Provenance here describes TIMING evidence, not the truth of payload contents:
an actually executed imagination-region activation is ``executed`` and can
learn normally. Hypothetical/predicted timestamps cannot label their own timing
as measured evidence. Acknowledgment requires an explicit owner commit
receipt and never follows merely from learning or peeking.
"""

from __future__ import annotations

from contextlib import contextmanager
from collections import deque
from dataclasses import dataclass, replace
import hashlib
import json
import math
import struct
import threading

from .ultra_temporal import (DelayedEvent, QueueAdmissionParticipant, ResourceHooks,
    UltraDelayedEventQueue, UltraTemporalPause, UltraTemporalCleanupError)


VERSION = 1
_CODE = struct.Struct("<I")
_MAX_CODE = (1 << 32) - 1
_PROVENANCE = frozenset({"observed", "executed", "imagination", "prediction"})
_ACTUAL = frozenset({"observed", "executed"})
_PATH_BYTES = 512
_HISTORY_BYTES = 1024
_OUTCOME_BYTES = 1024


def _text(value, name):
    if type(value) is not str or not value or len(value) > 256 or any(ord(char) < 32 for char in value):
        raise ValueError(f"invalid {name}")
    return value


def _int(value, name, minimum=0, maximum=(1 << 63) - 1):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"invalid {name}")
    return value


def _real(value, name, *, nonnegative=False):
    if type(value) not in (int, float):
        raise ValueError(f"invalid {name}")
    try:
        parsed = float(value)
    except (ValueError, OverflowError) as error:
        raise ValueError(f"invalid {name}") from error
    if not math.isfinite(parsed) or (nonnegative and parsed < 0):
        raise ValueError(f"invalid {name}")
    return parsed


def _digest(value):
    if type(value) is not str or len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
        raise ValueError("invalid source/transition digest")
    return value


def _fields(value, expected):
    if type(value) is not dict or set(value) != set(expected):
        raise ValueError("learned-delay snapshot has invalid fields")
    return value


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def _code(value):
    if type(value) is not bytes or len(value) != _CODE.size:
        raise ValueError("delay authority must be one packed uint32 code")
    return _CODE.unpack(value)[0]


@dataclass(frozen=True)
class TransmissionInput:
    """Actual or hypothetical preactivity; provenance qualifies its timestamp.

    Synthetic payload content does not make a real executed timestamp
    hypothetical. The normal brain keeps content provenance in its payload.
    """
    identity: str
    payload: bytes
    activity: float
    source_ref: str
    provenance: str = "executed"

    def __post_init__(self):
        _text(self.identity, "source event identity")
        _text(self.source_ref, "source provenance reference")
        if type(self.payload) is not bytes:
            raise ValueError("transmission payload must be immutable bytes")
        object.__setattr__(self, "activity", _real(self.activity, "source activity"))
        if type(self.provenance) is not str or self.provenance not in _PROVENANCE:
            raise ValueError("invalid transmission provenance")


@dataclass(frozen=True)
class DelayOutcome:
    """Measured receiving activity or an explicitly hypothetical timing target."""
    identity: str
    source_event_id: str
    received_at: float
    receiving_state: float
    source_ref: str
    provenance: str = "executed"
    confidence: float = 1.0

    def __post_init__(self):
        _text(self.identity, "outcome identity")
        _text(self.source_event_id, "credited source identity")
        _text(self.source_ref, "receiving-state provenance reference")
        object.__setattr__(self, "received_at", _real(self.received_at, "receiving logical time", nonnegative=True))
        object.__setattr__(self, "receiving_state", _real(self.receiving_state, "receiving state"))
        object.__setattr__(self, "confidence", _real(self.confidence, "outcome confidence", nonnegative=True))
        if self.confidence > 1 or type(self.provenance) is not str or self.provenance not in _PROVENANCE:
            raise ValueError("invalid outcome confidence/provenance")

    def snapshot(self):
        return dict(identity=self.identity, source_event_id=self.source_event_id, received_at=self.received_at,
            receiving_state=self.receiving_state, source_ref=self.source_ref, provenance=self.provenance, confidence=self.confidence)


@dataclass(frozen=True)
class DeliveryCommit:
    owner_id: str
    source_event_id: str
    ordinal: int
    transition_revision: int
    state_digest: str

    def __post_init__(self):
        _text(self.owner_id, "delivery owner")
        _text(self.source_event_id, "delivered source identity")
        _int(self.ordinal, "delivered ordinal")
        _int(self.transition_revision, "committed transition revision")
        _digest(self.state_digest)

    def snapshot(self):
        return dict(owner_id=self.owner_id, source_event_id=self.source_event_id, ordinal=self.ordinal,
            transition_revision=self.transition_revision, state_digest=self.state_digest)


@dataclass(frozen=True)
class DelayAdmission:
    source_event_id: str
    event: DelayedEvent
    duplicate: bool


@dataclass(frozen=True)
class DelayLearningReceipt:
    outcome_id: str
    source_event_id: str
    pathway_id: str
    previous_code: int
    learned_code: int
    measured_lag: float
    status: str

    def snapshot(self):
        return dict(outcome_id=self.outcome_id, source_event_id=self.source_event_id, pathway_id=self.pathway_id,
            previous_code=self.previous_code, learned_code=self.learned_code, measured_lag=self.measured_lag, status=self.status)


@dataclass(frozen=True)
class _Pathway:
    code: bytes
    eligibility: float
    evidence_count: int
    last_pre_time: float


@dataclass(frozen=True)
class _History:
    pathway_id: str
    pre_time: float
    activity: float
    source_ref: str
    provenance: str
    payload_digest: str
    ordinal: int
    due_at: float
    admitted_code: bytes
    delivery: DeliveryCommit | None = None


@dataclass(frozen=True)
class _DelayRoot:
    pathways: dict
    history: dict
    ordinal_ids: dict
    outcomes: dict
    used_bytes: int


@dataclass
class _DelayRetirement:
    lease: object
    byte_count: int
    payload: object = None


def _credited_path(path, history, outcome, quantum):
    """One replayable local learning transition from measured causal timing."""
    lag = outcome.received_at - history.pre_time
    if lag < 0 or not math.isfinite(lag):
        raise ValueError("receiving outcome precedes its source activity")
    target = lag / quantum
    if not math.isfinite(target) or target > _MAX_CODE:
        raise UltraTemporalPause("Ultra pathway lag requires a wider admitted logical delay representation")
    previous_code, code = _code(path.code), _code(path.code)
    credit, count, status = path.eligibility, path.evidence_count, "unobserved"
    if history.provenance in _ACTUAL and outcome.provenance in _ACTUAL:
        eligibility = min(1.0, abs(history.activity) * abs(outcome.receiving_state)) * outcome.confidence
        status = "no_signal" if not eligibility else "learned"
        if eligibility:
            # Discrete descent on 1/2*(predicted-lag - measured-lag)^2.
            # Actual receiving activity gates credit; timestamps determine the
            # temporal target, never a caller-provided delay configuration.
            rate = 0.25 / math.sqrt(1 + count / 16)
            credit = _real(credit + rate * eligibility * (target - code), "local delay credit")
            steps = int(abs(credit))
            code = max(0, min(_MAX_CODE, code + (steps if credit > 0 else -steps)))
            credit = math.copysign(abs(credit) % 1.0, credit)
            count = _int(count + 1, "delay evidence count")
    updated = _Pathway(_CODE.pack(code), credit, count, path.last_pre_time)
    receipt = DelayLearningReceipt(outcome.identity, outcome.source_event_id, history.pathway_id,
        previous_code, code, lag, status)
    return updated, receipt


class UltraLearnedDelays:
    def __init__(self, owner_id, *, quantum=1.0, max_pathways=1024, max_history=4096,
                 max_outcomes=8192, max_owned_bytes=16 * 1024 * 1024,
                 max_events=4096, max_event_bytes=16 * 1024 * 1024,
                 resources=None, _lineage=()):
        self.owner_id = _text(owner_id, "learned-delay owner")
        self.quantum = _real(quantum, "delay quantum", nonnegative=True)
        if not self.quantum:
            raise ValueError("logical delay quantum must be positive")
        self.max_pathways = _int(max_pathways, "pathway capacity", 1)
        self.max_history = _int(max_history, "history capacity", 1)
        self.max_outcomes = _int(max_outcomes, "outcome capacity", 1)
        self.max_owned_bytes = _int(max_owned_bytes, "owned metadata capacity", 1)
        if type(_lineage) is not tuple:
            raise ValueError("invalid fork ownership lineage")
        for owner in _lineage: _text(owner, "fork ancestor")
        if len(set(_lineage)) != len(_lineage) or owner_id in _lineage:
            raise ValueError("invalid fork ownership lineage")
        self.lineage = _lineage
        self.resources = resources or ResourceHooks()
        self._queue = UltraDelayedEventQueue(owner_id, max_events=max_events, max_bytes=max_event_bytes, resources=self.resources)
        self._lock, self._mutating, self._closed = threading.RLock(), False, False
        self._retired_leases = deque()
        self._base_bytes = 512 + 4 * (len(owner_id) + sum(len(owner) for owner in _lineage))
        if self._base_bytes > self.max_owned_bytes:
            raise UltraTemporalPause("Ultra learned delays await owner metadata allocation")
        self._base_lease = self.resources.acquire(self._base_bytes, "Ultra learned-delay owner")
        self._root = _DelayRoot({}, {}, {}, {}, self._base_bytes)

    @contextmanager
    def _mutation(self, *, cleanup=False):
        if self._mutating:
            raise RuntimeError("learned delay mutation cannot reenter resource/publication callbacks")
        if self._closed and not cleanup:
            raise RuntimeError("Ultra learned delays are closed")
        if self.pending_retirements and not cleanup:
            raise self._cleanup_error(committed=False)
        self._mutating = True
        try:
            yield
        finally:
            self._mutating = False

    def _participant(self, old, new):
        return QueueAdmissionParticipant(lambda: setattr(self, "_root", new), lambda: setattr(self, "_root", old))

    @property
    def retained_bytes(self):
        with self._lock:
            return self._root.used_bytes + self._queue.retained_bytes + sum(entry.byte_count for entry in self._retired_leases)

    @property
    def pending_retirements(self):
        with self._lock:
            return len(self._retired_leases) + self._queue.pending_retirements

    def _cleanup_error(self, *, committed):
        error = UltraTemporalCleanupError(self.pending_retirements, committed=committed)
        error.retirement_owner = self
        return error

    def _finish_retirements(self, *, committed):
        count = 0
        while self._retired_leases:
            entry = self._retired_leases[0]
            try:
                entry.lease.release()
            except Exception as cause:
                raise self._cleanup_error(committed=committed) from cause
            entry.payload = None
            self._retired_leases.popleft()
            count += 1
        if self._queue.pending_retirements:
            raise self._cleanup_error(committed=committed)
        return count

    def retry_retired_leases(self):
        with self._lock, self._mutation(cleanup=True):
            before = self.pending_retirements
            if self._queue.pending_retirements:
                try:
                    self._queue.retry_retired_leases()
                except UltraTemporalCleanupError as cause:
                    raise self._cleanup_error(committed=False) from cause
            self._finish_retirements(committed=False)
            return before

    @property
    def pending_count(self):
        return self._queue.pending_count

    def delay_for(self, pathway_id):
        _text(pathway_id, "pathway identity")
        with self._lock:
            if self._closed: raise RuntimeError("Ultra learned delays are closed")
            path = self._root.pathways.get(pathway_id)
            return (0 if path is None else _code(path[0].code)) * self.quantum

    def forward(self, pathway_id, event: TransmissionInput, logical_time):
        pathway_id = _text(pathway_id, "pathway identity")
        if type(event) is not TransmissionInput:
            raise TypeError("learned delay forward requires TransmissionInput")
        logical_time = _real(logical_time, "source logical time", nonnegative=True)
        digest = hashlib.sha256(event.payload).hexdigest()
        with self._lock, self._mutation():
            old = self._root
            existing = old.history.get(event.identity)
            if existing is not None:
                previous = existing[0]
                if (previous.pathway_id, previous.pre_time, previous.activity, previous.source_ref, previous.provenance,
                        previous.payload_digest) != (pathway_id, logical_time, event.activity, event.source_ref, event.provenance, digest):
                    raise ValueError("source identity conflicts with its retained admission")
                return DelayAdmission(event.identity, DelayedEvent(previous.ordinal, pathway_id, previous.due_at, event.payload), True)
            new_path = pathway_id not in old.pathways
            if len(old.history) >= self.max_history or (new_path and len(old.pathways) >= self.max_pathways):
                raise UltraTemporalPause("Ultra learned delays await pathway/history allocation")
            current = _Pathway(_CODE.pack(0), 0.0, 0, logical_time) if new_path else old.pathways[pathway_id][0]
            if logical_time < current.last_pre_time:
                raise ValueError("source logical time regressed within a pathway")
            due_at = _real(logical_time + _code(current.code) * self.quantum, "learned event due time", nonnegative=True)
            if _code(current.code) and due_at <= logical_time:
                raise UltraTemporalPause("Ultra logical clock resolution cannot represent this learned delay")
            path_size = _PATH_BYTES + len(pathway_id) * 4 if new_path else 0
            history_size = _HISTORY_BYTES + 4 * (len(event.identity) + len(pathway_id) + len(event.source_ref))
            if old.used_bytes + path_size + history_size > self.max_owned_bytes:
                raise UltraTemporalPause("Ultra learned delays await metadata byte allocation")
            leases, scratch, committed = [], None, False
            scratch_bytes = 2048 + 128 * (len(old.history) + len(old.pathways) + 1)
            try:
                if new_path:
                    leases.append(_DelayRetirement(self.resources.acquire(path_size, "Ultra learned pathway delay code"), path_size))
                history_lease = self.resources.acquire(history_size, "Ultra timestamped preactivity eligibility")
                leases.append(_DelayRetirement(history_lease, history_size, event))
                scratch = self.resources.acquire(scratch_bytes, "Ultra learned-delay composite admission staging")
                def prepare(queued):
                    paths, histories, ordinals = dict(old.pathways), dict(old.history), dict(old.ordinal_ids)
                    path_lease = leases[0].lease if new_path else old.pathways[pathway_id][1]
                    paths[pathway_id] = (replace(current, last_pre_time=logical_time), path_lease)
                    history = _History(pathway_id, logical_time, event.activity, event.source_ref, event.provenance,
                        digest, queued.ordinal, queued.due_at, current.code)
                    histories[event.identity] = (history, history_lease)
                    ordinals[queued.ordinal] = event.identity
                    root = _DelayRoot(paths, histories, ordinals, old.outcomes, old.used_bytes + path_size + history_size)
                    return self._participant(old, root)
                queued = self._queue.schedule_composite(pathway_id, event.payload, due_at=due_at, prepare=prepare)
                committed = True
                return DelayAdmission(event.identity, queued, False)
            finally:
                adopted = committed or self._root is not old
                if not adopted:
                    self._retired_leases.extend(reversed(leases))
                if scratch is not None:
                    self._retired_leases.append(_DelayRetirement(scratch, scratch_bytes))
                self._finish_retirements(committed=adopted)

    def learn(self, outcome: DelayOutcome):
        if type(outcome) is not DelayOutcome:
            raise TypeError("learned delay credit requires DelayOutcome")
        fingerprint = _hash(outcome.snapshot())
        with self._lock, self._mutation():
            old = self._root
            if outcome.identity in old.outcomes:
                previous, receipt, _lease = old.outcomes[outcome.identity]
                if _hash(previous.snapshot()) != fingerprint:
                    raise ValueError("outcome identity conflicts with its retained credit")
                return receipt
            if outcome.source_event_id not in old.history:
                raise ValueError("receiving outcome has no retained source activity")
            history = old.history[outcome.source_event_id][0]
            path, path_lease = old.pathways[history.pathway_id]
            updated, receipt = _credited_path(path, history, outcome, self.quantum)
            size = _OUTCOME_BYTES + 4 * (len(outcome.identity) + len(outcome.source_event_id) + len(outcome.source_ref))
            if len(old.outcomes) >= self.max_outcomes or old.used_bytes + size > self.max_owned_bytes:
                raise UltraTemporalPause("Ultra learned delay credit awaits outcome allocation")
            lease = self.resources.acquire(size, "Ultra measured delay outcome")
            scratch, committed = None, False
            scratch_bytes = 2048 + 128 * (len(old.outcomes) + len(old.pathways) + 1)
            try:
                scratch = self.resources.acquire(scratch_bytes, "Ultra learned-delay outcome staging")
                paths, outcomes = dict(old.pathways), dict(old.outcomes)
                paths[history.pathway_id] = (updated, path_lease)
                outcomes[outcome.identity] = (outcome, receipt, lease)
                root = _DelayRoot(paths, old.history, old.ordinal_ids, outcomes, old.used_bytes + size)
                self._root = root
                committed = True
                return receipt
            finally:
                adopted = committed or self._root is not old
                if not adopted: self._retired_leases.append(_DelayRetirement(lease, size, outcome))
                if scratch is not None: self._retired_leases.append(_DelayRetirement(scratch, scratch_bytes))
                self._finish_retirements(committed=adopted)

    def peek_due(self, logical_time):
        with self._lock:
            if self._closed: raise RuntimeError("Ultra learned delays are closed")
            return self._queue.peek_due(logical_time)

    def acknowledge_applied(self, commit: DeliveryCommit):
        if type(commit) is not DeliveryCommit or commit.owner_id != self.owner_id:
            raise ValueError("delivery acknowledgment requires this owner's committed transition receipt")
        with self._lock, self._mutation():
            old = self._root
            if commit.source_event_id not in old.history:
                raise ValueError("delivery receipt has no admitted source identity")
            history, lease = old.history[commit.source_event_id]
            if history.ordinal != commit.ordinal:
                raise ValueError("delivery receipt refers to a different queued event")
            if history.delivery is not None:
                if history.delivery != commit:
                    raise ValueError("delivery receipt conflicts with its committed transition")
                return
            scratch_bytes = 2048 + 128 * len(old.history)
            scratch = self.resources.acquire(scratch_bytes, "Ultra learned delivery acknowledgment staging")
            try:
                def prepare(_event):
                    histories = dict(old.history)
                    histories[commit.source_event_id] = (replace(history, delivery=commit), lease)
                    root = replace(old, history=histories)
                    return self._participant(old, root)
                self._queue.acknowledge_composite(commit.ordinal, prepare=prepare)
            finally:
                self._retired_leases.append(_DelayRetirement(scratch, scratch_bytes))
                self._finish_retirements(committed=self._root is not old)

    def snapshot(self):
        with self._lock:
            if self._closed: raise RuntimeError("Ultra learned delays are closed")
            root = self._root
            return {"version": VERSION, "kind": "ultra-learned-delays", "owner_id": self.owner_id, "lineage": self.lineage,
                "config": dict(quantum=self.quantum, max_pathways=self.max_pathways, max_history=self.max_history,
                    max_outcomes=self.max_outcomes, max_owned_bytes=self.max_owned_bytes,
                    max_events=self._queue.max_events, max_event_bytes=self._queue.max_bytes),
                "pathways": [dict(identity=identity, code=path.code, eligibility=path.eligibility,
                    evidence_count=path.evidence_count, last_pre_time=path.last_pre_time)
                    for identity, (path, _lease) in sorted(root.pathways.items())],
                "history": [dict(identity=identity, **{name: getattr(history, name) for name in
                    ("pathway_id", "pre_time", "activity", "source_ref", "provenance", "payload_digest", "ordinal", "due_at", "admitted_code")},
                    delivery=None if history.delivery is None else history.delivery.snapshot())
                    for identity, (history, _lease) in sorted(root.history.items(), key=lambda item: item[1][0].ordinal)],
                "outcomes": [dict(outcome=outcome.snapshot(), receipt=receipt.snapshot())
                    for _identity, (outcome, receipt, _lease) in root.outcomes.items()],
                "queue": self._queue.snapshot(binary=True)}

    @classmethod
    def restore(cls, snapshot, *, owner_id, resources=None):
        state = _fields(snapshot, {"version", "kind", "owner_id", "lineage", "config", "pathways", "history", "outcomes", "queue"})
        if type(state["version"]) is not int or state["version"] != VERSION or state["kind"] != "ultra-learned-delays" or state["owner_id"] != owner_id:
            raise ValueError("learned delay snapshot has another owner/kind/version")
        config = _fields(state["config"], {"quantum", "max_pathways", "max_history", "max_outcomes", "max_owned_bytes", "max_events", "max_event_bytes"})
        if type(state["lineage"]) not in (list, tuple): raise ValueError("invalid learned-delay lineage")
        result = cls(owner_id, **config, resources=resources, _lineage=tuple(state["lineage"]))
        acquired, scratch, restored_queue, adopted = [], None, None, False
        scratch_bytes = 0
        try:
            if any(type(state[name]) is not list for name in ("pathways", "history", "outcomes")):
                raise ValueError("invalid learned-delay inventories")
            if (len(state["pathways"]) > result.max_pathways or len(state["history"]) > result.max_history
                    or len(state["outcomes"]) > result.max_outcomes):
                raise ValueError("learned-delay inventory exceeds admitted capacity")
            scratch_bytes = 4096 + 512 * (len(state["pathways"]) + len(state["history"]) + len(state["outcomes"]))
            scratch = result.resources.acquire(scratch_bytes,
                "restore Ultra learned-delay closure staging")
            paths, histories, outcomes, ordinals, used = {}, {}, {}, {}, result._base_bytes
            for item in state["pathways"]:
                item = _fields(item, {"identity", "code", "eligibility", "evidence_count", "last_pre_time"})
                identity = _text(item["identity"], "pathway identity")
                _code(item["code"])
                credit = _real(item["eligibility"], "local eligibility")
                if identity in paths or abs(credit) >= 1: raise ValueError("duplicate pathway or unconsumed eligibility")
                path = _Pathway(item["code"], credit, _int(item["evidence_count"], "evidence count"),
                    _real(item["last_pre_time"], "last source logical time", nonnegative=True))
                paths[identity] = (path, None)
                used += _PATH_BYTES + len(identity) * 4
            allowed_owners = set(result.lineage) | {owner_id}
            for item in state["history"]:
                item = _fields(item, {"identity", "pathway_id", "pre_time", "activity", "source_ref", "provenance", "payload_digest",
                    "ordinal", "due_at", "admitted_code", "delivery"})
                identity = _text(item["identity"], "source identity")
                path_id = _text(item["pathway_id"], "pathway identity")
                pre = _real(item["pre_time"], "source logical time", nonnegative=True)
                due = _real(item["due_at"], "due logical time", nonnegative=True)
                ordinal = _int(item["ordinal"], "source event ordinal")
                code = _code(item["admitted_code"])
                if (identity in histories or ordinal in ordinals or path_id not in paths
                        or type(item["provenance"]) is not str or item["provenance"] not in _PROVENANCE
                        or due != pre + code * result.quantum):
                    raise ValueError("invalid timestamped source identity/pathway closure")
                delivery = None if item["delivery"] is None else DeliveryCommit(**_fields(item["delivery"],
                    {"owner_id", "source_event_id", "ordinal", "transition_revision", "state_digest"}))
                if delivery is not None and (delivery.owner_id not in allowed_owners or delivery.source_event_id != identity or delivery.ordinal != ordinal):
                    raise ValueError("invalid inherited delivery receipt")
                history = _History(path_id, pre, _real(item["activity"], "source activity"), _text(item["source_ref"], "source reference"),
                    item["provenance"], _digest(item["payload_digest"]), ordinal, due, item["admitted_code"], delivery)
                histories[identity] = (history, None); ordinals[ordinal] = identity
                used += _HISTORY_BYTES + 4 * (len(identity) + len(path_id) + len(history.source_ref))
            replayed = {identity: _Pathway(_CODE.pack(0), 0.0, 0, path.last_pre_time) for identity, (path, _lease) in paths.items()}
            for item in state["outcomes"]:
                item = _fields(item, {"outcome", "receipt"})
                outcome = DelayOutcome(**_fields(item["outcome"], {"identity", "source_event_id", "received_at", "receiving_state", "source_ref", "provenance", "confidence"}))
                receipt = DelayLearningReceipt(**_fields(item["receipt"], {"outcome_id", "source_event_id", "pathway_id", "previous_code", "learned_code", "measured_lag", "status"}))
                if outcome.identity in outcomes or outcome.source_event_id not in histories: raise ValueError("invalid credited source identity")
                history = histories[outcome.source_event_id][0]
                _int(receipt.previous_code, "previous delay code", maximum=_MAX_CODE)
                _int(receipt.learned_code, "learned delay code", maximum=_MAX_CODE)
                _real(receipt.measured_lag, "measured logical lag", nonnegative=True)
                updated, expected = _credited_path(replayed[history.pathway_id], history, outcome, result.quantum)
                if receipt != expected:
                    raise ValueError("outcome receipt provenance/timing/learning closure is invalid")
                replayed[history.pathway_id] = updated
                outcomes[outcome.identity] = (outcome, receipt, None)
                used += _OUTCOME_BYTES + 4 * (len(outcome.identity) + len(outcome.source_event_id) + len(outcome.source_ref))
            for identity, (path, _lease) in paths.items():
                times = [history.pre_time for history, _lease in histories.values() if history.pathway_id == identity]
                if not times or max(times) != path.last_pre_time or replayed[identity] != path:
                    raise ValueError("pathway timing/evidence closure is incomplete")
            if used > result.max_owned_bytes: raise ValueError("learned delay metadata exceeds allocation")
            queue_state = state["queue"]
            if (type(queue_state) is not dict or queue_state.get("max_events") != config["max_events"]
                    or queue_state.get("max_bytes") != config["max_event_bytes"]):
                raise ValueError("queue allocation does not match its composite owner")
            if sorted(ordinals) != list(range(len(histories))) or queue_state.get("next_ordinal") != len(histories):
                raise ValueError("admitted source identities do not close the queue epoch")
            pending = {history.ordinal: history for history, _lease in histories.values() if history.delivery is None}
            if type(queue_state.get("events")) is not list or len(queue_state["events"]) != len(pending):
                raise ValueError("pending source/event inventory does not close")
            for queued in queue_state["events"]:
                history = pending.get(queued.get("ordinal")) if type(queued) is dict else None
                payload = queued.get("payload") if type(queued) is dict else None
                if history is None or type(payload) is not dict or (queued.get("pathway_id"), queued.get("due_at"), payload.get("sha256")) != (
                        history.pathway_id, history.due_at, history.payload_digest):
                    raise ValueError("queued source payload/timing closure is invalid")
            for identity, (path, _lease) in tuple(paths.items()):
                size = _PATH_BYTES + len(identity) * 4
                lease = result.resources.acquire(size, "restore Ultra learned delay code")
                acquired.append(_DelayRetirement(lease, size, path)); paths[identity] = (path, lease)
            for identity, (history, _lease) in tuple(histories.items()):
                size = _HISTORY_BYTES + 4 * (len(identity) + len(history.pathway_id) + len(history.source_ref))
                lease = result.resources.acquire(size, "restore Ultra timestamped preactivity")
                acquired.append(_DelayRetirement(lease, size, history)); histories[identity] = (history, lease)
            for identity, (outcome, receipt, _lease) in tuple(outcomes.items()):
                size = _OUTCOME_BYTES + 4 * (len(identity) + len(outcome.source_event_id) + len(outcome.source_ref))
                lease = result.resources.acquire(size, "restore Ultra delay outcome")
                acquired.append(_DelayRetirement(lease, size, outcome)); outcomes[identity] = (outcome, receipt, lease)
            try:
                restored_queue = UltraDelayedEventQueue.restore(queue_state, owner_id=owner_id, resources=result.resources)
            except UltraTemporalCleanupError as cause:
                restored_queue = getattr(cause, "retirement_owner", None)
                if type(restored_queue) is not UltraDelayedEventQueue:
                    raise
                if cause.committed:
                    result._queue.close(); result._queue = restored_queue
                    result._root = _DelayRoot(paths, histories, ordinals, outcomes, used)
                    adopted = True
                raise
            result._queue.close(); result._queue = restored_queue
            result._root = _DelayRoot(paths, histories, ordinals, outcomes, used)
            adopted = True
            return result
        except BaseException:
            if not adopted:
                result._retired_leases.extend(reversed(acquired))
                result._retired_leases.append(_DelayRetirement(result._base_lease, result._base_bytes))
                if restored_queue is not None:
                    result._queue.close(); result._queue = restored_queue
                result._root = _DelayRoot({}, {}, {}, {}, 0)
                result._closed = True
            raise
        finally:
            if scratch is not None:
                result._retired_leases.append(_DelayRetirement(scratch, scratch_bytes))
            try:
                result._finish_retirements(committed=adopted)
            except UltraTemporalCleanupError as cause:
                if adopted: cause.result_owner = result
                raise

    def fork(self, owner_id, *, resources=None):
        _text(owner_id, "fork owner")
        with self._lock, self._mutation():
            if owner_id == self.owner_id or owner_id in self.lineage:
                raise ValueError("fork requires a new owner identity")
            scratch_bytes = 4096 + 512 * (len(self._root.history) + len(self._root.pathways) + len(self._root.outcomes))
            scratch = self.resources.acquire(scratch_bytes,
                "Ultra learned-delay fork snapshot staging")
            child, related = None, None
            try:
                state = self.snapshot()
                state["lineage"] = self.lineage + (self.owner_id,)
                state["owner_id"] = owner_id
                state["queue"]["owner_id"] = owner_id
                try:
                    child = self.restore(state, owner_id=owner_id, resources=self.resources if resources is None else resources)
                except UltraTemporalCleanupError as cause:
                    related = getattr(cause, "retirement_owner", None)
                    if cause.committed: child = getattr(cause, "result_owner", related)
                    raise
                return child
            finally:
                self._retired_leases.append(_DelayRetirement(scratch, scratch_bytes))
                try:
                    self._finish_retirements(committed=child is not None)
                except UltraTemporalCleanupError as cause:
                    if child is not None: cause.result_owner = child
                    if related is not None: cause.related_retirement_owners = (related,)
                    raise

    def close(self):
        with self._lock:
            if self._mutating: raise RuntimeError("learned delay close cannot reenter a resource/publication callback")
            with self._mutation(cleanup=True):
                if not self._closed:
                    old = self._root
                    retired = deque(self._retired_leases)
                    retired.extend(_DelayRetirement(lease, _PATH_BYTES + len(identity) * 4, path)
                        for identity, (path, lease) in old.pathways.items())
                    retired.extend(_DelayRetirement(lease, _HISTORY_BYTES + 4 * (len(identity) + len(history.pathway_id) + len(history.source_ref)), history)
                        for identity, (history, lease) in old.history.items())
                    retired.extend(_DelayRetirement(lease, _OUTCOME_BYTES + 4 * (len(identity) + len(outcome.source_event_id) + len(outcome.source_ref)), outcome)
                        for identity, (outcome, _receipt, lease) in old.outcomes.items())
                    retired.append(_DelayRetirement(self._base_lease, self._base_bytes))
                    self._retired_leases = retired
                    self._root = _DelayRoot({}, {}, {}, {}, 0)
                    self._closed = True
                try:
                    self._queue.close()
                except UltraTemporalCleanupError as cause:
                    raise self._cleanup_error(committed=True) from cause
                self._finish_retirements(committed=True)
