"""Ultra-only learned overlapping activation and transactional regional work.

No top-k experts, semantic region presets, tool execution, or neural-runtime
imports live here.  Packed learned gates recommend activity; host permissions
remain authoritative for actions.  Pending vectors survive closed gates and
resource pauses, and independent regions read one prior dependency boundary.

The byte budgets are explicit numeric/queue admission allowances, not measured
process RSS.  Native/paged host integration must include interpreter/container
overhead and charge snapshots retained by the caller separately.
"""
from __future__ import annotations

from array import array
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import math
from numbers import Real
import random
import struct
import threading
from typing import Callable, Mapping, Sequence

from .acceleration import acceleration_enabled, acceleration_scope
from .ultra_connections import UltraConnectionMatrix, UltraConnectionUpdate
from .ultra_cortex import UltraCorticalRegion, UltraCorticalOutput


VERSION = 1
_MAX = (1 << 63) - 1
_SUMMARY_FEATURES = 6
_GATE_HEADER_BYTES = 21  # version(u32), feature count/revision(u64), purpose(u8).
_CORTICAL_HEADER_BYTES = 45  # Ultra cortical format 1 numeric header allowance.
_EVENT_ALLOWANCE = 384
_RECEIPT_ALLOWANCE = 256
_GATE_FIELDS = frozenset({"version", "owner", "purpose", "features", "revision", "matrix", "credit"})
_FIELDS = frozenset({"version", "kind", "owner", "budgets", "revision", "logical_time",
                     "next_event", "regions", "gates", "last_updated", "events", "completed", "receipts"})


class UltraCoordinationPause(RuntimeError):
    """Work remains intact; more declared allocation or external credit is needed."""


def _text(value, name):
    if (not isinstance(value, str) or not value or len(value) > 128
            or any(ord(char) < 32 for char in value)):
        raise ValueError(name + " must be a stable, nonempty identifier")
    return value


def _integer(value, name, minimum=0):
    if type(value) is not int or not minimum <= value <= _MAX:
        raise ValueError(name + " must be an integer in its declared range")
    return value


def _real(value, name, *, nonnegative=False):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(name + " must be finite and real")
    try:
        number = float(value)
    except (OverflowError, ValueError) as error:
        raise ValueError(name + " must be finite and real") from error
    if not math.isfinite(number) or (nonnegative and number < 0):
        raise ValueError(name + " must be finite and in range")
    return number


def _vector(values, size, name, *, bounded=False):
    if not isinstance(values, (list, tuple)) or len(values) != size:
        raise ValueError(name + " must match its declared vector width")
    result = tuple(_real(value, name) for value in values)
    if bounded and any(abs(value) > 1.0 for value in result):
        raise ValueError(name + " must be in [-1, 1]")
    return result


def _record(value, fields, label):
    if not isinstance(value, Mapping) or set(value) != fields:
        raise ValueError(label + " fields are invalid")
    return value


def _contains(ranges, ordinal):
    return any(start <= ordinal <= end for start, end in ranges)


def _completed_with(ranges, ordinals):
    result = []
    for start, end in sorted([*ranges, *((ordinal, ordinal) for ordinal in ordinals)]):
        if result and start <= result[-1][1] + 1:
            result[-1] = (result[-1][0], max(result[-1][1], end))
        else:
            result.append((start, end))
    return tuple(result)


@dataclass(frozen=True)
class GateEvaluation:
    probability: float
    recommended: bool
    features: tuple[float, ...]
    owner_id: str
    gate_revision: int
    # A learned action recommendation is never a host authorization token.
    authorizes_execution: bool = False


class UltraLearnedGate:
    """Small reusable packed gate for attention, region, or action preference.

    ``trained`` returns a private replacement from an observed usefulness target
    in [0, 1].  It never edits its source or directly changes host permissions.
    """

    def __init__(self, owner_id: str, features: int, *, purpose="activation", seed=0):
        self.owner_id = _text(owner_id, "gate owner")
        self.features = _integer(features, "gate feature count", 1)
        if purpose not in ("activation", "attention", "action"):
            raise ValueError("gate purpose is unsupported")
        _integer(seed, "gate seed")
        self.purpose, self.revision = purpose, 0
        rng = random.Random(seed)
        # All regions initially remain available. Later outcomes, not role names
        # or a fixed top-k budget, differentiate their signed learned gates.
        signs = (1, *((0,) * (features - 1)))
        strengths = (rng.choice((1, 2)), *((1,) * (features - 1)))
        self._matrix = UltraConnectionMatrix.from_values(1, features, signs, strengths)
        self._credit = array("h", [0]) * features

    @staticmethod
    def required_payload_bytes(owner_id, features):
        _text(owner_id, "gate owner")
        _integer(features, "gate feature count", 1)
        return (_GATE_HEADER_BYTES + 2 + len(owner_id.encode("utf-8")) + 2 * features
                + sum((features * bits + 7) // 8 for bits in (2, 5, 4)))

    def evaluate(self, features: Sequence[Real]) -> GateEvaluation:
        vector = _vector(features, self.features, "gate features", bounded=True)
        logit = self._matrix.forward([vector])[0][0] / math.sqrt(self.features)
        if logit >= 0:
            probability = 1.0 / (1.0 + math.exp(-logit))
        else:
            exponential = math.exp(logit)
            probability = exponential / (1.0 + exponential)
        return GateEvaluation(probability, probability >= 0.5, vector, self.owner_id, self.revision)

    def trained(self, evaluation: GateEvaluation, usefulness: Real) -> UltraLearnedGate:
        if not isinstance(evaluation, GateEvaluation) or evaluation.authorizes_execution is not False:
            raise ValueError("gate learning requires a non-authorizing evaluation")
        _vector(evaluation.features, self.features, "evaluated gate features", bounded=True)
        probability = _real(evaluation.probability, "evaluated gate probability")
        if (evaluation.owner_id != self.owner_id or type(evaluation.gate_revision) is not int
                or not 0 <= evaluation.gate_revision <= self.revision
                or type(evaluation.recommended) is not bool
                or evaluation.recommended != (probability >= 0.5) or not 0 <= probability <= 1):
            raise ValueError("gate evaluation does not belong to this learned authority")
        if evaluation.gate_revision == self.revision and self.evaluate(evaluation.features) != evaluation:
            raise ValueError("gate evaluation does not match its recorded learned revision")
        target = _real(usefulness, "gate outcome")
        if not 0 <= target <= 1:
            raise ValueError("gate outcome must be in [0, 1]")
        _integer(self.revision + 1, "gate revision")
        credit, updates = array("h", self._credit), []
        for column, feature in enumerate(evaluation.features):
            contact = self._matrix.contact(0, column)
            evidence = round((target - evaluation.probability) * feature * 256)
            accumulated = max(-32767, min(32767, credit[column] + evidence))
            threshold = 256 * (1 + contact.resistance)
            steps = abs(accumulated) // threshold
            if steps:
                direction = 1 if accumulated > 0 else -1
                weight = max(-26, min(26, contact.weight + direction * steps))
                updates.append(UltraConnectionUpdate(0, column, sign=(weight > 0) - (weight < 0),
                                                    strength=abs(weight) if weight else contact.strength))
                accumulated -= direction * steps * threshold
            credit[column] = accumulated
        result = object.__new__(type(self))
        result.owner_id, result.features, result.purpose = self.owner_id, self.features, self.purpose
        result.revision = self.revision + 1
        result._matrix = self._matrix.apply_local_updates(updates)
        result._credit = credit
        return result

    def capture(self):
        return {"version": VERSION, "owner": self.owner_id, "purpose": self.purpose,
                "features": self.features, "revision": self.revision, "matrix": self._matrix.snapshot(),
                "credit": struct.pack("<" + "h" * self.features, *self._credit)}

    @classmethod
    def from_snapshot(cls, snapshot, *, owner_id):
        _text(owner_id, "saved gate owner")
        state = _record(snapshot, _GATE_FIELDS, "gate snapshot")
        if type(state["version"]) is not int or state["version"] != VERSION or state["owner"] != owner_id:
            raise ValueError("gate snapshot version or owner is incompatible")
        features = _integer(state["features"], "gate feature count", 1)
        if state["purpose"] not in ("activation", "attention", "action"):
            raise ValueError("saved gate purpose is unsupported")
        revision = _integer(state["revision"], "gate revision")
        matrix = UltraConnectionMatrix.from_snapshot(state["matrix"])
        if matrix.shape != (1, features) or len(matrix.parallel):
            raise ValueError("gate projection geometry is incompatible")
        raw = state["credit"]
        if type(raw) is not bytes or len(raw) != features * 2:
            raise ValueError("gate credit byte length is invalid")
        credit = struct.unpack("<" + "h" * features, raw)
        if any(abs(value) >= 256 * (matrix.contact(0, column).resistance + 1)
               for column, value in enumerate(credit)):
            raise ValueError("gate credit contains an unapplied whole update")
        result = object.__new__(cls)
        result.owner_id, result.features, result.purpose, result.revision = owner_id, features, state["purpose"], revision
        result._matrix, result._credit = matrix, array("h", credit)
        return result

    def inventory(self):
        return {"packedLearnedBytes": self._matrix.packed_authoritative_bytes,
                "creditBytes": 2 * self.features,
                "headerBytes": _GATE_HEADER_BYTES,
                "ownerBytes": 2 + len(self.owner_id.encode("utf-8")),
                "numericPayloadBytes": self._matrix.packed_authoritative_bytes + 2 * self.features + _GATE_HEADER_BYTES,
                "ownedPayloadBytes": self.required_payload_bytes(self.owner_id, self.features),
                "authorizesExecution": False}


@dataclass(frozen=True)
class RegionalEvent:
    ordinal: int
    target: str
    inputs: tuple[float, ...]
    context: tuple[float, ...]
    due_at: float
    admitted_at: float
    dependencies: tuple[int, ...]
    best_pick: bool
    branch_inputs: tuple[tuple[float, ...], tuple[float, ...]] | None

    @property
    def allowance_bytes(self):
        return (_EVENT_ALLOWANCE + 4 * len(self.target) + 8 * (len(self.inputs) + len(self.context)
                + len(self.dependencies) + (0 if self.branch_inputs is None else 2 * len(self.inputs))))


@dataclass(frozen=True)
class GateReceipt:
    event_id: int
    target: str
    boundary: int
    evaluation: GateEvaluation

    @property
    def allowance_bytes(self):
        return _RECEIPT_ALLOWANCE + 4 * len(self.target) + 8 * len(self.evaluation.features)


@dataclass(frozen=True)
class ActivationFeedback:
    event_id: int
    boundary: int
    usefulness: float


@dataclass(frozen=True)
class CoordinationBoundary:
    revision: int
    logical_time: float
    completed: tuple[int, ...]
    gated: tuple[int, ...]
    blocked: tuple[int, ...]
    outputs: tuple[tuple[str, UltraCorticalOutput], ...]
    receipts: tuple[GateReceipt, ...]
    concurrency: int


class UltraRegionCoordinator:
    """Owner-scoped dependency scheduler with learned overlapping participation.

    Queue capacity is reserved for the lifetime of this owner; individual queue
    admission never borrows it away. Worker slots and working bytes must come
    from the brain's allocation. They constrain concurrency, not which selected
    events are silently discarded. An entire boundary pauses if staging all
    selected results cannot fit.
    """

    def __init__(self, owner_id: str, regions: Mapping[str, UltraCorticalRegion], *,
                 queue_budget_bytes: int, work_budget_bytes: int, worker_slots: int,
                 seed: int = 0, admit: Callable[[int, str], Callable[[], None]] | None = None):
        self.owner_id = _text(owner_id, "coordinator owner")
        self.queue_budget_bytes = _integer(queue_budget_bytes, "queue bytes", 1)
        self.work_budget_bytes = _integer(work_budget_bytes, "working bytes", 1)
        self.worker_slots = _integer(worker_slots, "worker slots", 1)
        _integer(seed, "coordinator seed")
        if not isinstance(regions, Mapping) or not regions:
            raise ValueError("coordinator requires actual cortical regions")
        if admit is not None and not callable(admit):
            raise ValueError("coordinator admission must be callable")
        for key, region in regions.items():
            _text(key, "region identity")
            if not isinstance(region, UltraCorticalRegion):
                raise ValueError("coordinator regions must be actual UltraCorticalRegion owners")
        if len({region.owner_id for region in regions.values()}) != len(regions):
            raise ValueError("cortical owner identities must be unique")
        self._admit = admit
        self._lock, self._mutating, self._closed = threading.RLock(), False, False
        self._regions, self._gates = {}, {}
        self._region_capacity = {key: region.inventory()["numericPayloadBytes"] for key, region in regions.items()}
        persistent = queue_budget_bytes + sum(region.inventory()["numericPayloadBytes"] for region in regions.values())
        # Scalar header, last-update times, capacity values, and owner/key bytes
        # are state too; they are not hidden behind the packed-gate count.
        self._metadata_allowance = (52 + 16 * len(regions) + 2 + len(owner_id.encode("utf-8"))
                                    + sum(2 + len(key.encode("utf-8")) for key in regions))
        persistent += self._metadata_allowance
        # Raw projected input/context/activity patterns plus bounded summaries.
        # Gates can learn content-dependent relevance, not only input energy.
        for key, region in regions.items():
            count = _SUMMARY_FEATURES + 3 * region.width
            persistent += UltraLearnedGate.required_payload_bytes(self._gate_owner(key), count)
        self._persistent_allowance = persistent
        self._lifetime_release = self._reserve(persistent, "Ultra coordinator owned capacity")
        try:
            rng = random.Random(seed)
            for key in sorted(regions):
                self._regions[key] = regions[key].fork()
                self._gates[key] = UltraLearnedGate(self._gate_owner(key),
                    _SUMMARY_FEATURES + 3 * regions[key].width, seed=rng.randrange(1 << 31))
            self._last_updated = {key: 0.0 for key in self._regions}
            self._events, self._receipts = {}, {}
            self._completed = ()
            self._revision = self._next_event = 0
            self._logical_time = 0.0
        except BaseException:
            self._lifetime_release()
            raise

    def _gate_owner(self, key):
        digest = hashlib.sha256((self.owner_id + "\x00" + key).encode("utf-8")).hexdigest()
        return "ultra-gate:" + digest

    def _reserve(self, amount, label):
        if amount == 0:
            return lambda: None
        release = self._admit(amount, label) if self._admit is not None else lambda: None
        if not callable(release):
            raise UltraCoordinationPause("Ultra coordinator admission did not reserve " + label)
        return release

    @contextmanager
    def _transaction(self):
        with self._lock:
            if self._closed:
                raise RuntimeError("Ultra coordinator is closed")
            if self._mutating:
                raise RuntimeError("Ultra coordinator already has an active transaction")
            self._mutating = True
        try:
            yield
        finally:
            with self._lock:
                self._mutating = False

    @staticmethod
    def _used(events, receipts, completed):
        return (sum(event.allowance_bytes for event in events.values())
                + sum(receipt.allowance_bytes for receipt in receipts.values()) + 16 * len(completed))

    def enqueue(self, target, inputs, *, context=None, due_at=None, dependencies=(),
                best_pick=False, branch_inputs=None):
        with self._transaction():
            _text(target, "event target")
            if target not in self._regions:
                raise ValueError("regional event has an unknown target")
            width = self._regions[target].width
            current = _vector(inputs, width, "event input")
            feedback = (0.0,) * width if context is None else _vector(context, width, "event context")
            due = self._logical_time if due_at is None else _real(due_at, "event due time", nonnegative=True)
            if not isinstance(dependencies, (list, tuple)):
                raise ValueError("event dependencies must be a unique list of prior events")
            deps = tuple(sorted(_integer(item, "event dependency") for item in dependencies))
            if len(set(deps)) != len(deps):
                raise ValueError("event dependencies must not contain duplicates")
            if any(item >= self._next_event for item in deps):
                raise ValueError("dependencies must refer to previously admitted events")
            if type(best_pick) is not bool or (branch_inputs is not None and not best_pick):
                raise ValueError("event dendritic input requires Best Pick")
            branches = None
            if branch_inputs is not None:
                if not isinstance(branch_inputs, (list, tuple)) or len(branch_inputs) != 2:
                    raise ValueError("event requires exactly two compartment vectors")
                branches = (_vector(branch_inputs[0], width, "event branch0"),
                            _vector(branch_inputs[1], width, "event branch1"))
            _integer(self._next_event + 1, "next event identity")
            event = RegionalEvent(self._next_event, target, current, feedback, due, self._logical_time,
                                  deps, best_pick, branches)
            events = {**self._events, event.ordinal: event}
            if self._used(events, self._receipts, self._completed) > self.queue_budget_bytes:
                raise UltraCoordinationPause("Ultra regional input awaits retained queue capacity")
            with self._lock:
                self._events, self._next_event = events, self._next_event + 1
            return event.ordinal

    def _features(self, event, logical_time):
        region = self._regions[event.target]
        width = region.width
        bounded = tuple(math.tanh(value) for value in event.inputs)
        energy = math.fsum(abs(value) for value in bounded) / width
        feedback = math.fsum(abs(math.tanh(value)) for value in event.context) / width
        novelty = math.fsum(abs(value - previous) * 0.5
                            for value, previous in zip(bounded, region.activities["IV"])) / width
        activity = math.fsum(abs(value) for value in region.activities["V"]) / width
        age = max(0.0, logical_time - event.admitted_at)
        age_feature = age / (1.0 + age)
        return ((1.0, energy, feedback, novelty, activity, age_feature) + bounded
                + tuple(math.tanh(value) for value in event.context) + tuple(region.activities["V"]))

    def _waves(self, selected, *, worker_slots):
        # All replacement states must coexist until the atomic publish. Working
        # credit then bounds only additional simultaneously executing transitions.
        payloads = {event.ordinal: self._regions[event.target].inventory()["numericPayloadBytes"]
                    for event in selected}
        staging = sum(payloads.values())
        available = self.work_budget_bytes - staging
        if selected and available < max(payloads.values()):
            raise UltraCoordinationPause("Ultra independent boundary awaits enough staging and working allocation")
        waves, current, used = [], [], 0
        for event in selected:
            cost = payloads[event.ordinal]
            if current and (len(current) == worker_slots or used + cost > available):
                waves.append(tuple(current))
                current, used = [], 0
            current.append(event)
            used += cost
        if current:
            waves.append(tuple(current))
        peak = staging + max((sum(payloads[event.ordinal] for event in wave) for wave in waves), default=0)
        return tuple(waves), peak

    def advance(self, *, internal_delta=1.0):
        delta = _real(internal_delta, "coordinator internal interval", nonnegative=True)
        if delta == 0:
            raise ValueError("coordinator interval must be positive")
        with self._transaction():
            logical_time = self._logical_time + delta
            if not math.isfinite(logical_time) or logical_time <= self._logical_time:
                raise ValueError("coordinator clock cannot advance precisely at this interval")
            revision = _integer(self._revision + 1, "coordinator revision")
            first = {}
            for event in sorted(self._events.values(), key=lambda item: (item.due_at, item.ordinal)):
                first.setdefault(event.target, event)
            ready, blocked = [], []
            for event in first.values():
                if event.due_at <= logical_time and all(_contains(self._completed, item) for item in event.dependencies):
                    ready.append(event)
                else:
                    blocked.append(event.ordinal)
            ready.sort(key=lambda item: (item.due_at, item.ordinal))
            selected, gated, decisions = [], [], []
            receipts = dict(self._receipts)
            for event in ready:
                evaluation = self._gates[event.target].evaluate(self._features(event, logical_time))
                receipt = GateReceipt(event.ordinal, event.target, revision, evaluation)
                receipts[event.ordinal, revision] = receipt
                decisions.append(receipt)
                (selected if evaluation.recommended else gated).append(event)
            completed = _completed_with(self._completed, (event.ordinal for event in selected))
            selected_ids = {item.ordinal for item in selected}
            events = {key: event for key, event in self._events.items() if key not in selected_ids}
            if self._used(events, receipts, completed) > self.queue_budget_bytes:
                raise UltraCoordinationPause("Ultra gate evidence awaits retained queue capacity")
            accelerated = acceleration_enabled()
            waves, peak = self._waves(selected, worker_slots=self.worker_slots if accelerated else 1)
            release = self._reserve(peak, "Ultra independent regional boundary")
            results, replacements = {}, {}
            try:
                def execute(event):
                    region = self._regions[event.target].fork()
                    elapsed = logical_time - self._last_updated[event.target]
                    output = region.advance(event.inputs, context=event.context, internal_delta=elapsed,
                                            best_pick=event.best_pick, branch_inputs=event.branch_inputs)
                    return region, output
                def run(event):
                    with acceleration_scope(accelerated):
                        return execute(event)
                for wave in waves:
                    if len(wave) == 1:
                        resolved = [execute(wave[0])]
                    else:
                        with ThreadPoolExecutor(max_workers=len(wave), thread_name_prefix="ultra-region") as executor:
                            futures = [executor.submit(run, event) for event in wave]
                            # Ordered joins make publish independent of completion order.
                            resolved = [future.result() for future in futures]
                    for event, (region, output) in zip(wave, resolved):
                        replacements[event.target], results[event.target] = region, output
                regions = {**self._regions, **replacements}
                updated = {**self._last_updated, **{event.target: logical_time for event in selected}}
                with self._lock:
                    self._regions, self._last_updated = regions, updated
                    self._events, self._receipts, self._completed = events, receipts, completed
                    self._logical_time, self._revision = logical_time, revision
                return CoordinationBoundary(revision, logical_time, tuple(event.ordinal for event in selected),
                    tuple(event.ordinal for event in gated), tuple(sorted(blocked)),
                    tuple((key, results[key]) for key in sorted(results)), tuple(decisions),
                    max((len(wave) for wave in waves), default=0))
            finally:
                release()

    def learn_gates(self, feedback: Sequence[ActivationFeedback]):
        if not isinstance(feedback, (list, tuple)) or not feedback:
            raise ValueError("gate feedback must be a nonempty explicit transaction")
        with self._transaction():
            revision = _integer(self._revision + 1, "coordinator revision")
            ids, regions, validated = set(), set(), []
            for item in feedback:
                if not isinstance(item, ActivationFeedback):
                    raise ValueError("gate feedback requires ActivationFeedback records")
                _integer(item.event_id, "feedback event")
                _integer(item.boundary, "feedback boundary", 1)
                key = item.event_id, item.boundary
                receipt = self._receipts.get(key)
                if receipt is None or key in ids:
                    raise ValueError("gate feedback is stale or duplicated")
                ids.add(key)
                regions.add(receipt.target)
                validated.append((receipt, _real(item.usefulness, "gate usefulness")))
            cost = 2 * sum(self._gates[key].inventory()["numericPayloadBytes"] for key in regions)
            if cost > self.work_budget_bytes:
                raise UltraCoordinationPause("Ultra gate learning awaits working allocation")
            release = self._reserve(cost, "Ultra activation outcome transaction")
            try:
                replacements = {}
                for receipt, usefulness in sorted(validated, key=lambda pair: (pair[0].boundary, pair[0].event_id)):
                    gate = replacements.get(receipt.target, self._gates[receipt.target])
                    replacements[receipt.target] = gate.trained(receipt.evaluation, usefulness)
                receipts = {key: value for key, value in self._receipts.items() if key not in ids}
                with self._lock:
                    self._gates = {**self._gates, **replacements}
                    self._receipts, self._revision = receipts, revision
                return {"revision": revision, "credited": tuple(sorted(ids))}
            finally:
                release()

    def learn_regions(self, desired: Mapping[str, Sequence[Real]]):
        if not isinstance(desired, Mapping) or not desired or any(key not in self._regions for key in desired):
            raise ValueError("regional targets require known owned regions")
        with self._transaction():
            revision = _integer(self._revision + 1, "coordinator revision")
            targets = {key: _vector(value, self._regions[key].width, "regional learning target")
                       for key, value in desired.items()}
            cost = 2 * sum(self._regions[key].inventory()["numericPayloadBytes"] for key in targets)
            if cost > self.work_budget_bytes:
                raise UltraCoordinationPause("Ultra regional learning awaits its allocated working capacity")
            release = self._reserve(cost, "Ultra regional outcome transaction")
            try:
                replacements, reports = {}, {}
                for key in sorted(targets):
                    region = self._regions[key].fork()
                    reports[key] = region.learn(targets[key])
                    replacements[key] = region
                with self._lock:
                    self._regions, self._revision = {**self._regions, **replacements}, revision
                return reports
            finally:
                release()

    def capture(self):
        with self._lock:
            if self._closed:
                raise RuntimeError("Ultra coordinator is closed")
            def event_state(event):
                return {name: getattr(event, name) for name in RegionalEvent.__dataclass_fields__}
            return {"version": VERSION, "kind": "omni-ultra-coordination", "owner": self.owner_id,
                "budgets": (self.queue_budget_bytes, self.work_budget_bytes, self.worker_slots),
                "revision": self._revision, "logical_time": self._logical_time, "next_event": self._next_event,
                "regions": {key: region.capture() for key, region in self._regions.items()},
                "gates": {key: gate.capture() for key, gate in self._gates.items()},
                "last_updated": dict(self._last_updated),
                "events": [event_state(event) for event in sorted(self._events.values(), key=lambda item: item.ordinal)],
                "completed": self._completed,
                "receipts": [{"event_id": receipt.event_id, "target": receipt.target, "boundary": receipt.boundary,
                              "features": receipt.evaluation.features, "probability": receipt.evaluation.probability,
                              "recommended": receipt.evaluation.recommended,
                              "gate_revision": receipt.evaluation.gate_revision}
                             for receipt in sorted(self._receipts.values(), key=lambda item: (item.event_id, item.boundary))]}

    @staticmethod
    def _saved_region_bytes(snapshot, width):
        """Count immutable snapshot buffers before staging a larger candidate."""
        if not isinstance(snapshot, Mapping):
            raise ValueError("saved cortical payload must be a mapping")
        size = _CORTICAL_HEADER_BYTES + 12 * 8 * width
        for field in ("cells", "connections", "eligibility"):
            values = snapshot.get(field)
            if not isinstance(values, Mapping):
                raise ValueError("saved cortical byte inventory is incomplete")
            for value in values.values():
                if field == "cells":
                    if not isinstance(value, Mapping) or any(type(data) is not bytes for data in value.values()):
                        raise ValueError("saved cortical cell byte inventory is invalid")
                    size += sum(len(data) for data in value.values())
                elif field == "eligibility":
                    if type(value) is not bytes:
                        raise ValueError("saved cortical eligibility inventory is invalid")
                    size += len(value)
                else:
                    if not isinstance(value, Mapping) or not isinstance(value.get("parallel"), Mapping):
                        raise ValueError("saved cortical connection inventory is invalid")
                    streams = [value.get(name) for name in ("signs", "strengths", "resistance")]
                    streams += [value["parallel"].get(name) for name in ("endpoints", "signs", "strengths", "resistance")]
                    if any(type(data) is not bytes for data in streams):
                        raise ValueError("saved cortical packed byte inventory is invalid")
                    size += sum(len(data) for data in streams)
        if "parallelEligibility" in snapshot:
            parallel = snapshot["parallelEligibility"]
            if not isinstance(parallel, Mapping):
                raise ValueError("saved parallel eligibility inventory is invalid")
            for records in parallel.values():
                if not isinstance(records, (list, tuple)):
                    raise ValueError("saved parallel eligibility records are invalid")
                for record in records:
                    if (not isinstance(record, (list, tuple)) or len(record) != 2
                            or type(record[0]) is not int or not 0 <= record[0] < 1 << 64
                            or type(record[1]) is not int or not -32767 <= record[1] <= 32767):
                        raise ValueError("saved parallel eligibility numeric record is invalid")
                    size += 10
        return size

    def restore(self, snapshot):
        with self._transaction():
            state = _record(snapshot, _FIELDS, "coordinator snapshot")
            if (type(state["version"]) is not int or state["version"] != VERSION
                    or state["kind"] != "omni-ultra-coordination" or state["owner"] != self.owner_id):
                raise ValueError("coordinator snapshot version or owner is incompatible")
            if (type(state["budgets"]) not in (list, tuple) or len(state["budgets"]) != 3
                    or any(type(value) is not int for value in state["budgets"]) or tuple(state["budgets"]) != (
                    self.queue_budget_bytes, self.work_budget_bytes, self.worker_slots)):
                raise ValueError("coordinator snapshot requires its declared allocation")
            revision = _integer(state["revision"], "saved coordinator revision")
            logical_time = _real(state["logical_time"], "saved logical time", nonnegative=True)
            if not revision and logical_time:
                raise ValueError("saved logical time has no committed boundary")
            next_event = _integer(state["next_event"], "saved next event")
            keys = set(self._regions)
            for field in ("regions", "gates", "last_updated"):
                if not isinstance(state[field], Mapping) or set(state[field]) != keys:
                    raise ValueError("coordinator snapshot owner closure is incomplete")
            saved_sizes = {key: self._saved_region_bytes(state["regions"][key], self._regions[key].width) for key in keys}
            if any(size > self._region_capacity[key] for key, size in saved_sizes.items()):
                raise UltraCoordinationPause("restored regional growth needs a newly admitted persistent owner capacity")
            completed = state["completed"]
            if not isinstance(completed, (tuple, list)):
                raise ValueError("coordinator completion ranges are invalid")
            parsed_ranges, previous = [], -2
            for interval in completed:
                if not isinstance(interval, (list, tuple)) or len(interval) != 2:
                    raise ValueError("coordinator completion interval is invalid")
                start, end = (_integer(value, "completed identity") for value in interval)
                if start <= previous + 1 or start > end or end >= next_event:
                    raise ValueError("coordinator completion ranges overlap or are noncanonical")
                parsed_ranges.append((start, end))
                previous = end
            events = {}
            if not isinstance(state["events"], list):
                raise ValueError("coordinator event inventory is invalid")
            for item in state["events"]:
                fields = _record(item, set(RegionalEvent.__dataclass_fields__), "saved regional event")
                ordinal = _integer(fields["ordinal"], "saved event identity")
                target = fields["target"]
                if target not in keys or ordinal >= next_event or ordinal in events:
                    raise ValueError("saved event owner or identity is invalid")
                width = self._regions[target].width
                due = _real(fields["due_at"], "saved due time", nonnegative=True)
                admitted = _real(fields["admitted_at"], "saved admission time", nonnegative=True)
                if admitted > logical_time:
                    raise ValueError("saved event was admitted in the future")
                dependencies = fields["dependencies"]
                if not isinstance(dependencies, (list, tuple)):
                    raise ValueError("saved event dependencies are invalid")
                deps = tuple(_integer(value, "saved dependency") for value in dependencies)
                if tuple(sorted(set(deps))) != deps or any(value >= ordinal for value in deps):
                    raise ValueError("saved dependencies must be unique earlier event identities")
                best_pick = fields["best_pick"]
                if type(best_pick) is not bool:
                    raise ValueError("saved Best Pick scope is invalid")
                branches = fields["branch_inputs"]
                if branches is not None:
                    if not best_pick or not isinstance(branches, (list, tuple)) or len(branches) != 2:
                        raise ValueError("saved event compartment scope is invalid")
                    branches = tuple(_vector(value, width, "saved branch") for value in branches)
                events[ordinal] = RegionalEvent(ordinal, target, _vector(fields["inputs"], width, "saved input"),
                    _vector(fields["context"], width, "saved context"), due, admitted, deps, best_pick, branches)
            closure = _completed_with(parsed_ranges, events)
            if closure != (() if next_event == 0 else ((0, next_event - 1),)):
                raise ValueError("coordinator snapshot has lost admitted events")
            if any(_contains(parsed_ranges, ordinal) for ordinal in events):
                raise ValueError("coordinator event is both queued and completed")
            receipts, receipt_targets = {}, {}
            if not isinstance(state["receipts"], list):
                raise ValueError("coordinator receipt inventory is invalid")
            for item in state["receipts"]:
                fields = _record(item, {"event_id", "target", "boundary", "features", "probability", "recommended", "gate_revision"},
                                 "saved gate receipt")
                ordinal = _integer(fields["event_id"], "saved receipt identity")
                boundary = _integer(fields["boundary"], "saved receipt boundary", 1)
                target = fields["target"]
                probability = _real(fields["probability"], "saved gate probability")
                gate_revision = _integer(fields["gate_revision"], "saved evaluated gate revision")
                if (ordinal >= next_event or (ordinal, boundary) in receipts or target not in keys or boundary > revision
                        or not 0 <= probability <= 1 or type(fields["recommended"]) is not bool
                        or fields["recommended"] != (probability >= 0.5)
                        or (ordinal in events and (events[ordinal].target != target or fields["recommended"]))
                        or (ordinal in receipt_targets and receipt_targets[ordinal] != target)):
                    raise ValueError("saved gate receipt is inconsistent")
                evaluation = GateEvaluation(probability, fields["recommended"],
                                            _vector(fields["features"], _SUMMARY_FEATURES + 3 * self._regions[target].width,
                                                    "saved features", bounded=True),
                                            self._gate_owner(target), gate_revision)
                receipts[ordinal, boundary] = GateReceipt(ordinal, target, boundary, evaluation)
                receipt_targets[ordinal] = target
            ranges = tuple(parsed_ranges)
            if self._used(events, receipts, ranges) > self.queue_budget_bytes:
                raise ValueError("coordinator snapshot exceeds retained queue capacity")
            updated = {key: _real(value, "saved last update", nonnegative=True)
                       for key, value in state["last_updated"].items()}
            if any(value > logical_time for value in updated.values()):
                raise ValueError("saved regional update occurs after the boundary")
            cost = 2 * sum(region.inventory()["numericPayloadBytes"] for region in self._regions.values())
            if cost > self.work_budget_bytes:
                raise UltraCoordinationPause("Ultra restore awaits working allocation")
            release = self._reserve(cost, "Ultra coordination restore")
            try:
                regions, gates = {}, {}
                for key in sorted(keys):
                    region = self._regions[key].fork()
                    region.restore(state["regions"][key])
                    gate = UltraLearnedGate.from_snapshot(state["gates"][key], owner_id=self._gate_owner(key))
                    if (gate.features != _SUMMARY_FEATURES + 3 * region.width or gate.purpose != "activation"
                            or gate.revision > revision):
                        raise ValueError("coordinator gate role is incompatible")
                    regions[key], gates[key] = region, gate
                if any(receipt.evaluation.gate_revision > gates[receipt.target].revision for receipt in receipts.values()):
                    raise ValueError("saved gate receipt predates an impossible learned revision")
                with self._lock:
                    self._regions, self._gates, self._last_updated = regions, gates, updated
                    self._events, self._completed, self._receipts = events, ranges, receipts
                    self._revision, self._logical_time, self._next_event = revision, logical_time, next_event
            finally:
                release()

    def fork(self):
        with self._transaction():
            clone = UltraRegionCoordinator(self.owner_id, self._regions,
                queue_budget_bytes=self.queue_budget_bytes, work_budget_bytes=self.work_budget_bytes,
                worker_slots=self.worker_slots, admit=self._admit)
            try:
                clone._gates = {key: UltraLearnedGate.from_snapshot(gate.capture(), owner_id=gate.owner_id)
                                for key, gate in self._gates.items()}
                clone._last_updated = dict(self._last_updated)
                # Events/receipts contain only immutable vectors and identities.
                clone._events, clone._receipts = dict(self._events), dict(self._receipts)
                clone._completed = self._completed
                clone._revision, clone._next_event = self._revision, self._next_event
                clone._logical_time = self._logical_time
                return clone
            except BaseException:
                clone.close()
                raise

    def inventory(self):
        with self._lock:
            if self._closed:
                raise RuntimeError("Ultra coordinator is closed")
            return {"regionPayloadBytes": sum(region.inventory()["numericPayloadBytes"] for region in self._regions.values()),
                "gatePayloadBytes": sum(gate.inventory()["numericPayloadBytes"] for gate in self._gates.values()),
                "gateOwnedPayloadBytes": sum(gate.inventory()["ownedPayloadBytes"] for gate in self._gates.values()),
                "coordinatorMetadataAllowance": self._metadata_allowance,
                "pendingEvents": len(self._events), "uncreditedGateReceipts": len(self._receipts),
                "queueAllowanceUsed": self._used(self._events, self._receipts, self._completed),
                "reservedPersistentAllowance": self._persistent_allowance,
                "queueBudgetBytes": self.queue_budget_bytes, "workingBudgetBytes": self.work_budget_bytes,
                "workerSlots": self.worker_slots, "processRssMeasured": False,
                "nativeHostIntegrationComplete": False}

    def close(self):
        """Release only after the owner has persisted or explicitly discarded state."""
        with self._lock:
            if self._closed:
                return
            if self._mutating:
                raise RuntimeError("cannot close an active Ultra coordinator transaction")
            self._lifetime_release()
            self._regions, self._gates, self._events, self._receipts = {}, {}, {}, {}
            self._closed = True


__all__ = ["UltraCoordinationPause", "UltraLearnedGate", "UltraRegionCoordinator", "GateEvaluation",
           "RegionalEvent", "GateReceipt", "ActivationFeedback", "CoordinationBoundary"]
