"""Owned Ultra-only recurrent I--VI circuits, not a second language model.

The six roles have independent adaptive cell activity and actual packed learned
projections. Each step reads the previous boundary before publishing the next,
so feedback cannot read a future token. This small reference owner is also the
numerical contract for the resource-paged/native execution integration. It is
not yet a public Studio tier and never changes an ordinary-tier constructor.
"""
from __future__ import annotations

from array import array
from dataclasses import dataclass
from functools import wraps
import math
from numbers import Real
import random
import struct
import threading
from typing import Callable, Mapping, Sequence

from .ultra_connections import UltraConnectionMatrix, UltraConnectionUpdate
from .ultra_dynamics import UltraNeuronDynamics
from .ultra_native_kernel import UltraProjectionExecutor


ULTRA_CORTEX_FORMAT = "omni-ultra-cortical-region"
ULTRA_CORTEX_VERSION = 1
CORTICAL_ROLES = ("I", "II", "III", "IV", "V", "VI")
_CORTICAL_HEADER_BYTES = 45  # width + four counters (u64), version(u32), pending(bool)
_FIELDS = frozenset({"format", "version", "owner", "width", "revision", "steps",
    "learningCommits", "topologyCommits", "learningPending", "activities", "previous", "cells",
    "connections", "eligibility", "parallelEligibility"})


def _vector(value, width, label):
    if not isinstance(value, (list, tuple)) or len(value) != width:
        raise ValueError(label + " must match the region width")
    if any(isinstance(item, bool) or not isinstance(item, Real) or not math.isfinite(item)
           for item in value):
        raise ValueError(label + " must contain finite real values")
    return tuple(float(item) for item in value)


def _counter(value, label):
    if type(value) is not int or not 0 <= value <= (1 << 63) - 1:
        raise ValueError(label + " must be a nonnegative signed-64-bit counter")
    return value


def _eligibility_bytes(values):
    return struct.pack("<" + "h" * len(values), *values)


def _transition(function):
    @wraps(function)
    def guarded(self, *args, **kwargs):
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("Ultra cortical owner already has an active transition")
        try:
            if self._transition_active:
                raise RuntimeError("Ultra cortical callbacks cannot reenter an active transition")
            self._transition_active = True
            try:
                return function(self, *args, **kwargs)
            finally:
                self._transition_active = False
        finally:
            self._lock.release()
    return guarded


def _read_boundary(function):
    @wraps(function)
    def guarded(self, *args, **kwargs):
        with self._lock:
            return function(self, *args, **kwargs)
    return guarded


@dataclass(frozen=True)
class UltraCorticalOutput:
    activity: tuple[float, ...]
    roles: tuple[tuple[float, ...], ...]
    revision: int
    step: int


class UltraCorticalRegion:
    """Six recurrent circuit roles with transactional state/learning updates.

    ``admit`` reserves transient/candidate payload before mutation and returns
    a release callback. The host integration must additionally account for
    resident Python/native containers and persistent allocations; payload byte
    counts here are deliberately not labeled process RSS.
    """

    def __init__(self, owner_id: str, width: int, *, seed: int = 0,
                 admit: Callable[[int, str], Callable[[], None]] | None = None,
                 projection_executor: UltraProjectionExecutor | None = None):
        if not isinstance(owner_id, str) or not owner_id or len(owner_id) > 128:
            raise ValueError("cortical region owner must be a nonempty stable identifier")
        if type(width) is not int or width < 1:
            raise ValueError("cortical region width must be a positive integer")
        if type(seed) is not int:
            raise ValueError("cortical region seed must be an integer")
        self.owner_id, self.width = owner_id, width
        self._lock, self._transition_active = threading.RLock(), False
        self._admit = admit
        self._executor = projection_executor or UltraProjectionExecutor(reserve=admit)
        release = self._reserve(self.required_payload_bytes(width), "Ultra cortical construction")
        try:
            # Local RNG only: constructing Ultra cannot alter legacy seeding.
            rng = random.Random(seed)
            self.cells = {role: UltraNeuronDynamics(width, seed=rng.randrange(1 << 31))
                          for role in CORTICAL_ROLES}
            self.connections = {
                (source, target): UltraConnectionMatrix.from_values(width, width,
                    (rng.choice((-1, 0, 0, 1)) for _ in range(width * width)))
                for source in CORTICAL_ROLES for target in CORTICAL_ROLES
            }
            self.eligibility = {key: array("h", [0]) * (width * width)
                                for key in self.connections}
            self.parallel_eligibility = {key: {} for key in self.connections}
            self.activities = {role: (0.0,) * width for role in CORTICAL_ROLES}
            self.previous = dict(self.activities)
            self.revision = self.steps = 0
            self.learning_commits = self.topology_commits = 0
            self.learning_pending = False
        finally:
            release()

    def _reserve(self, byte_count, label):
        release = self._admit(byte_count, label) if self._admit is not None else lambda: None
        if not callable(release):
            raise TypeError("Ultra cortical admission must return a release callback")
        return release

    @staticmethod
    def required_payload_bytes(width):
        if type(width) is not int or width < 1:
            raise ValueError("cortical width must be positive")
        packed = width * sum((width * bits + 7) // 8 for bits in (2, 5, 4))
        cells = 6 * UltraNeuronDynamics.required_bytes(width)
        return 36 * (packed + 2 * width * width) + cells + 12 * 8 * width + _CORTICAL_HEADER_BYTES

    @_transition
    def advance(self, inputs: Sequence[Real], *, context: Sequence[Real] | None = None,
                internal_delta: float = 1.0, best_pick: bool = False,
                branch_inputs=None) -> UltraCorticalOutput:
        incoming = _vector(inputs, self.width, "cortical input")
        feedback = (0.0,) * self.width if context is None else _vector(context, self.width, "cortical feedback")
        if isinstance(internal_delta, bool) or not isinstance(internal_delta, Real) or not math.isfinite(internal_delta) or internal_delta <= 0:
            raise ValueError("internal cortical interval must be finite and positive")
        if type(best_pick) is not bool:
            raise ValueError("Best Pick cortical scope must be boolean")
        if branch_inputs is not None and not best_pick:
            raise ValueError("dendritic compartments belong to Best Pick only")
        _counter(self.steps + 1, "cortical steps")
        _counter(self.revision + 1, "cortical revision")
        release = self._reserve(self.inventory()["numericPayloadBytes"], "Ultra cortical next boundary")
        try:
            cells = {role: cell.fork() for role, cell in self.cells.items()}
            activities = {}
            # The role graph is recurrent, not a six-stage serial pipeline.
            # Every target reads only the old boundary, including self-input.
            scale = 1.0 / math.sqrt(6 * self.width)
            for target in CORTICAL_ROLES:
                current = [0.0] * self.width
                for source in CORTICAL_ROLES:
                    routed = self._executor.forward(self.connections[source, target], [self.activities[source]])[0]
                    current = [left + scale * right for left, right in zip(current, routed)]
                if target == "IV":
                    current = [left + right for left, right in zip(current, incoming)]
                if target == "I":
                    current = [left + right for left, right in zip(current, feedback)]
                arguments = {"internal_delta": float(internal_delta), "best_pick": best_pick and target == "I"}
                if target == "I" and branch_inputs is not None:
                    arguments["branch_inputs"] = branch_inputs
                activities[target] = cells[target].advance(current, **arguments).activity
            previous = dict(self.activities)
            self.cells, self.activities, self.previous = cells, activities, previous
            self.steps += 1
            self.revision += 1
            self.learning_pending = True
            return UltraCorticalOutput(activities["V"], tuple(activities[role] for role in CORTICAL_ROLES),
                                       self.revision, self.steps)
        finally:
            release()

    @_transition
    def learn(self, desired_output: Sequence[Real]) -> dict:
        """One local credit transaction from an observed target, not a reward AI.

        Output error propagates through actual packed adjoints to the other
        roles. Receiving errors and previous presynaptic activity contribute to
        bounded int16 eligibility; signed magnitude commits happen only after
        resistance-dependent evidence accumulates. No weight-float mirror is
        introduced, and no unrelated contact is weakened merely for its age.
        """
        target = _vector(desired_output, self.width, "cortical learning target")
        if not self.learning_pending:
            raise ValueError("cortical learning needs a new, not-yet-credited boundary")
        _counter(self.revision + 1, "cortical revision")
        release = self._reserve(2 * self.inventory()["numericPayloadBytes"], "Ultra cortical learning transaction")
        try:
            scale = 1.0 / math.sqrt(6 * self.width)
            output_error = tuple(wanted - actual for wanted, actual in zip(target, self.activities["V"]))
            if not all(math.isfinite(error) for error in output_error):
                raise ValueError("cortical target produced a nonfinite error")
            errors = {"V": output_error}
            for role in CORTICAL_ROLES:
                if role != "V":
                    projected = self._executor.input_gradient(self.connections[role, "V"], [output_error])[0]
                    errors[role] = tuple(math.tanh(value * scale) for value in projected)
            cells = {role: cell.fork() for role, cell in self.cells.items()}
            changed_controls = {role: cells[role].learn(errors[role]) for role in CORTICAL_ROLES}
            connections = dict(self.connections)
            eligibility = {}
            parallel_eligibility = {}
            changed_contacts = 0
            for key, matrix in self.connections.items():
                source, receiving = key
                traces = array("h", self.eligibility[key])
                # Bound each atomic codec transaction. All replacements remain
                # private until every role and projection has succeeded.
                staged = []
                for row in range(self.width):
                    for column in range(self.width):
                        index = row * self.width + column
                        drive = errors[receiving][row] * self.previous[source][column] * scale
                        drive = max(-127.0, min(127.0, drive))
                        credit = max(-32767, min(32767, traces[index] + round(drive * 256)))
                        contact = matrix.contact(row, column)
                        boundary = 256 * (contact.resistance + 1)
                        count = abs(credit) // boundary
                        if count:
                            direction = 1 if credit > 0 else -1
                            weight = max(-26, min(26, contact.weight + direction * count))
                            staged.append(UltraConnectionUpdate(row, column,
                                sign=(weight > 0) - (weight < 0),
                                strength=abs(weight) if weight else contact.strength))
                            credit -= direction * count * boundary
                            changed_contacts += int(weight != contact.weight)
                        traces[index] = credit
                        if len(staged) == 4096:
                            matrix = matrix.apply_local_updates(staged)
                            staged.clear()
                parallel_traces = dict(self.parallel_eligibility[key])
                for contact in matrix.parallel.iter_contacts():
                    drive = errors[receiving][contact.row] * self.previous[source][contact.column] * scale
                    drive = max(-127.0, min(127.0, drive))
                    credit = max(-32767, min(32767,
                        parallel_traces.get(contact.contact_id, 0) + round(drive * 256)))
                    boundary = 256 * (contact.resistance + 1)
                    count = abs(credit) // boundary
                    if count:
                        direction = 1 if credit > 0 else -1
                        weight = max(-26, min(26, contact.weight + direction * count))
                        staged.append(UltraConnectionUpdate(contact.row, contact.column,
                            sign=(weight > 0) - (weight < 0),
                            strength=abs(weight) if weight else contact.strength,
                            contact_id=contact.contact_id))
                        credit -= direction * count * boundary
                        changed_contacts += int(weight != contact.weight)
                    parallel_traces[contact.contact_id] = credit
                    if len(staged) == 4096:
                        matrix = matrix.apply_local_updates(staged)
                        staged.clear()
                connections[key] = matrix.apply_local_updates(staged)
                eligibility[key] = traces
                parallel_eligibility[key] = parallel_traces
            self.cells, self.connections, self.eligibility = cells, connections, eligibility
            self.parallel_eligibility = parallel_eligibility
            self.learning_pending = False
            self.learning_commits += 1
            self.revision += 1
            return {"changedContacts": changed_contacts, "controls": changed_controls, "revision": self.revision}
        finally:
            release()

    @_read_boundary
    def capture(self) -> dict:
        return {"format": ULTRA_CORTEX_FORMAT, "version": ULTRA_CORTEX_VERSION,
            "owner": self.owner_id, "width": self.width, "revision": self.revision, "steps": self.steps,
            "learningCommits": self.learning_commits, "topologyCommits": self.topology_commits,
            "learningPending": self.learning_pending,
            "activities": {role: tuple(self.activities[role]) for role in CORTICAL_ROLES},
            "previous": {role: tuple(self.previous[role]) for role in CORTICAL_ROLES},
            "cells": {role: self.cells[role].capture() for role in CORTICAL_ROLES},
            "connections": {source + ">" + target: matrix.snapshot()
                            for (source, target), matrix in self.connections.items()},
            "eligibility": {source + ">" + target: _eligibility_bytes(values)
                            for (source, target), values in self.eligibility.items()},
            "parallelEligibility": {source + ">" + target: tuple(sorted(values.items()))
                                    for (source, target), values in self.parallel_eligibility.items()}}

    @_transition
    def restore(self, snapshot: Mapping, *, expected_revision: int | None = None,
                expected_state: Mapping | None = None) -> None:
        # CAS belongs inside the mutation lock. Checking in a caller and then
        # acquiring this lock would allow newer activity to be overwritten.
        if expected_revision is not None and (type(expected_revision) is not int or expected_revision != self.revision):
            raise ValueError("cortical restore candidate is stale")
        if expected_state is not None and self.capture() != expected_state:
            raise ValueError("cortical restore candidate is stale; canonical state changed")
        if not isinstance(snapshot, Mapping) or set(snapshot) != _FIELDS:
            raise ValueError("cortical snapshot fields are invalid")
        if snapshot["format"] != ULTRA_CORTEX_FORMAT or type(snapshot["version"]) is not int or snapshot["version"] != ULTRA_CORTEX_VERSION:
            raise ValueError("cortical snapshot version is unsupported")
        if snapshot["owner"] != self.owner_id or type(snapshot["width"]) is not int or snapshot["width"] != self.width:
            raise ValueError("cortical snapshot owner or geometry mismatch")
        revision, steps = _counter(snapshot["revision"], "cortical revision"), _counter(snapshot["steps"], "cortical steps")
        learning_commits = _counter(snapshot["learningCommits"], "cortical learning commits")
        topology_commits = _counter(snapshot["topologyCommits"], "cortical topology commits")
        if (type(snapshot["learningPending"]) is not bool or learning_commits > steps
                or revision != steps + learning_commits + topology_commits
                or (not steps and snapshot["learningPending"])):
            raise ValueError("cortical snapshot frontier is invalid")
        for field in ("activities", "previous", "cells"):
            if not isinstance(snapshot[field], Mapping) or set(snapshot[field]) != set(CORTICAL_ROLES):
                raise ValueError("cortical snapshot role closure is incomplete")
        keys = {source + ">" + target for source in CORTICAL_ROLES for target in CORTICAL_ROLES}
        for field in ("connections", "eligibility", "parallelEligibility"):
            if not isinstance(snapshot[field], Mapping) or set(snapshot[field]) != keys:
                raise ValueError("cortical snapshot connection closure is incomplete")
        # Reserve for the actual incoming closure before creating any new
        # arrays, including grown independent-contact state, not just baseline.
        incoming_payload = _CORTICAL_HEADER_BYTES + 12 * 8 * self.width
        for cells_snapshot in snapshot["cells"].values():
            if not isinstance(cells_snapshot, Mapping) or any(type(value) is not bytes for value in cells_snapshot.values()):
                raise ValueError("saved cortical cell payload must contain owned byte buffers")
            incoming_payload += sum(len(value) for value in cells_snapshot.values())
        for name in keys:
            matrix_snapshot = snapshot["connections"][name]
            if not isinstance(matrix_snapshot, Mapping) or not isinstance(matrix_snapshot.get("parallel"), Mapping):
                raise ValueError("saved cortical connection payload is invalid")
            for part, fields in ((matrix_snapshot, ("signs", "strengths", "resistance")),
                                 (matrix_snapshot["parallel"], ("endpoints", "signs", "strengths", "resistance"))):
                if any(type(part.get(field)) is not bytes for field in fields):
                    raise ValueError("saved cortical connection payload must use packed bytes")
                incoming_payload += sum(len(part[field]) for field in fields)
            raw, entries = snapshot["eligibility"][name], snapshot["parallelEligibility"][name]
            if type(raw) is not bytes or not isinstance(entries, (list, tuple)):
                raise ValueError("saved cortical eligibility payload is invalid")
            incoming_payload += len(raw) + 10 * len(entries)
        release = self._reserve(self.inventory()["numericPayloadBytes"] + incoming_payload, "Ultra cortical restore")
        try:
            activities = {role: _vector(snapshot["activities"][role], self.width, "saved cortical activity") for role in CORTICAL_ROLES}
            previous = {role: _vector(snapshot["previous"][role], self.width, "saved cortical previous activity") for role in CORTICAL_ROLES}
            if any(abs(value) > 1.0 for rows in (activities, previous) for vector in rows.values() for value in vector):
                raise ValueError("saved cortical activity exceeds its cell output range")
            if steps <= 1 and any(value != 0 for vector in previous.values() for value in vector):
                raise ValueError("saved cortical initial previous activity is invalid")
            cells = {role: cell.fork() for role, cell in self.cells.items()}
            for role in CORTICAL_ROLES:
                cells[role].restore(snapshot["cells"][role])
                frontier = cells[role].frontier()
                if (frontier["step"] != steps or frontier["learning_pending"] != snapshot["learningPending"]
                        or frontier["activity"] != activities[role]):
                    raise ValueError("saved cortical role activity or learning frontier disagrees with its cell")
                if role != "I" and frontier["best_pick"]:
                    raise ValueError("saved cortical dendritic scope is not the Best Pick feedback role")
            connections, eligibility, parallel_eligibility = {}, {}, {}
            for source in CORTICAL_ROLES:
                for target in CORTICAL_ROLES:
                    name, key = source + ">" + target, (source, target)
                    matrix = UltraConnectionMatrix.from_snapshot(snapshot["connections"][name])
                    if matrix.shape != (self.width, self.width):
                        raise ValueError("saved cortical projection geometry mismatch")
                    raw = snapshot["eligibility"][name]
                    if type(raw) is not bytes or len(raw) != self.width * self.width * 2:
                        raise ValueError("saved cortical eligibility is invalid")
                    traces = struct.unpack("<" + "h" * (self.width * self.width), raw)
                    if -32768 in traces:
                        raise ValueError("saved cortical eligibility exceeds its bounded range")
                    entries = snapshot["parallelEligibility"][name]
                    if not isinstance(entries, (tuple, list)):
                        raise ValueError("saved parallel cortical eligibility must be a sequence")
                    parallel_traces = {}
                    previous_id = -1
                    for entry in entries:
                        if not isinstance(entry, (tuple, list)) or len(entry) != 2:
                            raise ValueError("saved parallel cortical eligibility record is invalid")
                        identifier, credit = entry
                        if (type(identifier) is not int or identifier <= previous_id or identifier >= 1 << 64
                                or type(credit) is not int or not -32767 <= credit <= 32767):
                            raise ValueError("saved parallel cortical eligibility identity or value is invalid")
                        parallel_traces[identifier] = credit
                        previous_id = identifier
                    if set(parallel_traces) != {contact.contact_id for contact in matrix.parallel.iter_contacts()}:
                        raise ValueError("saved parallel cortical eligibility lost its live contact closure")
                    connections[key], eligibility[key] = matrix, array("h", traces)
                    parallel_eligibility[key] = parallel_traces
            self.activities, self.previous, self.cells = activities, previous, cells
            self.connections, self.eligibility = connections, eligibility
            self.parallel_eligibility = parallel_eligibility
            self.revision, self.steps, self.learning_pending = revision, steps, snapshot["learningPending"]
            self.learning_commits, self.topology_commits = learning_commits, topology_commits
        finally:
            release()

    @_transition
    def fork(self) -> UltraCorticalRegion:
        release = self._reserve(self.inventory()["numericPayloadBytes"], "Ultra cortical private branch")
        try:
            clone = object.__new__(type(self))
            clone.owner_id, clone.width, clone._admit = self.owner_id, self.width, self._admit
            clone._lock, clone._transition_active = threading.RLock(), False
            clone._executor = self._executor
            clone.cells = {role: cell.fork() for role, cell in self.cells.items()}
            # Packed learned authorities are immutable and can be shared until
            # a branch commits a replacement; activity is never shared mutable.
            clone.connections = dict(self.connections)
            clone.eligibility = {key: array("h", values) for key, values in self.eligibility.items()}
            clone.parallel_eligibility = {key: dict(values) for key, values in self.parallel_eligibility.items()}
            clone.activities, clone.previous = dict(self.activities), dict(self.previous)
            clone.revision, clone.steps, clone.learning_pending = self.revision, self.steps, self.learning_pending
            clone.learning_commits, clone.topology_commits = self.learning_commits, self.topology_commits
            return clone
        finally:
            release()

    @_read_boundary
    def inventory(self) -> dict:
        packed = sum(matrix.packed_authoritative_bytes for matrix in self.connections.values())
        eligibility = (2 * sum(len(values) for values in self.eligibility.values())
                       + 10 * sum(len(values) for values in self.parallel_eligibility.values()))
        numeric_cells = sum(cell.inventory()["payload_bytes"] for cell in self.cells.values())
        return {"roleCount": 6, "neurons": 6 * self.width, "projectionOwners": len(self.connections),
            "packedLearnedBytes": packed, "eligibilityBytes": eligibility,
            "cellPayloadBytes": numeric_cells, "activityBytes": 12 * 8 * self.width,
            "headerBytes": _CORTICAL_HEADER_BYTES,
            "numericPayloadBytes": packed + eligibility + numeric_cells + 12 * 8 * self.width + _CORTICAL_HEADER_BYTES,
            "projectionBackend": self._executor.status(),
            "processRssMeasured": False, "nativeHostIntegrationComplete": False}

    @_transition
    def replace_connections(self, replacements: Mapping, *, expected_revision: int) -> None:
        """Publish an admitted topology candidate, not an automatic pruning rule.

        Retention/source checks belong to the refinement coordinator. The region
        itself still enforces geometry, stable contact-eligibility closure,
        revision ownership, resource admission and all-or-nothing publication.
        """
        if type(expected_revision) is not int or expected_revision != self.revision:
            raise ValueError("cortical topology candidate is stale")
        if not isinstance(replacements, Mapping) or not replacements:
            raise ValueError("cortical topology replacement needs explicit projection owners")
        for key, matrix in replacements.items():
            if key not in self.connections or not isinstance(matrix, UltraConnectionMatrix) or matrix.shape != (self.width, self.width):
                raise ValueError("cortical topology replacement changes owner or geometry")
        _counter(self.revision + 1, "cortical revision")
        extra = sum(max(0, matrix.packed_authoritative_bytes - self.connections[key].packed_authoritative_bytes)
                    + 10 * len(matrix.parallel) for key, matrix in replacements.items())
        release = self._reserve(self.inventory()["numericPayloadBytes"] + extra, "Ultra cortical topology candidate")
        try:
            connections = dict(self.connections)
            parallel_eligibility = dict(self.parallel_eligibility)
            for key, matrix in replacements.items():
                connections[key] = matrix
                old = self.parallel_eligibility[key]
                parallel_eligibility[key] = {contact.contact_id: old.get(contact.contact_id, 0)
                    for contact in matrix.parallel.iter_contacts()}
            self.connections, self.parallel_eligibility = connections, parallel_eligibility
            self.topology_commits += 1
            self.revision += 1
        finally:
            release()
