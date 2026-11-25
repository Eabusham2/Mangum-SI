"""Recoverable, evidence-gated Ultra connectivity refinement candidates.

No age/inactivity pruning and no canonical mutation while evaluating. The host
must supply retained-source and contact/dependency closure checks. Passing
finite retained cases is not represented as proof of all possible knowledge;
redundancy additionally requires exact current linear-projection equivalence.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import json
import math
import re
from typing import Callable, Mapping

from .ultra_cortex import CORTICAL_ROLES, UltraCorticalRegion


_REASONS = frozenset({"redundancy", "interference", "allocation-pressure"})
_SHA = re.compile(r"[0-9a-f]{64}\Z")


def _fingerprint(snapshot):
    def binary(value):
        if type(value) is bytes:
            return {"ownedBytes": len(value), "sha256": hashlib.sha256(value).hexdigest()}
        raise TypeError("unsupported cortical refinement snapshot value")
    encoded = json.dumps(snapshot, default=binary, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def _effective_tile(matrix, row, column, height, width):
    # decode_tile intentionally inspects base contacts only. Redundancy proof
    # must also include every independent repeated contact at each endpoint.
    values = [list(values) for values in matrix.decode_tile(row, height, column, width)]
    for contact in matrix.parallel.iter_contacts():
        if row <= contact.row < row + height and column <= contact.column < column + width:
            values[contact.row - row][contact.column - column] += contact.weight
    return tuple(tuple(values) for values in values)


@dataclass(frozen=True)
class UltraContactRemoval:
    source_role: str
    target_role: str
    contact_id: int

    def __post_init__(self):
        if self.source_role not in CORTICAL_ROLES or self.target_role not in CORTICAL_ROLES:
            raise ValueError("refinement contact must name real cortical role owners")
        if type(self.contact_id) is not int or not 0 <= self.contact_id < 1 << 64:
            raise ValueError("refinement contact identity is invalid")


@dataclass(frozen=True)
class UltraRetentionProbe:
    source_id: str
    source_sha256: str
    inputs: tuple[tuple[float, ...], ...]
    contexts: tuple[tuple[float, ...], ...] = ()

    def __post_init__(self):
        if not isinstance(self.source_id, str) or not self.source_id or "\0" in self.source_id:
            raise ValueError("retention probe requires an authoritative source identity")
        if not isinstance(self.source_sha256, str) or _SHA.fullmatch(self.source_sha256) is None:
            raise ValueError("retention probe requires the retained source digest")
        if type(self.inputs) is not tuple or not self.inputs:
            raise ValueError("retention probe must contain an immutable observed sequence")
        if type(self.contexts) is not tuple or (self.contexts and len(self.contexts) != len(self.inputs)):
            raise ValueError("retention context must align with its complete input sequence")
        for vector in (*self.inputs, *self.contexts):
            if type(vector) is not tuple or not vector:
                raise ValueError("retention probe vectors must be nonempty immutable tuples")
            if any(type(value) not in (int, float) or not math.isfinite(value) for value in vector):
                raise ValueError("retention probe values must be finite")


@dataclass(frozen=True, init=False, eq=False)
class UltraRefinementCandidate:
    """Unpublished candidate plus exact rollback state; persist through host store."""

    _before: dict
    _after: dict
    _before_sha: str
    _after_sha: str
    reason: str
    removals: tuple[UltraContactRemoval, ...]
    probes: tuple[UltraRetentionProbe, ...]
    _source_check: Callable
    _closure_check: Callable
    _coverage_check: Callable

    def __init__(self, before, after, *, reason, removals, probes, source_check, closure_check, coverage_check):
        for name, value in (("_before", copy.deepcopy(before)), ("_after", copy.deepcopy(after)),
                ("_before_sha", _fingerprint(before)), ("_after_sha", _fingerprint(after)),
                ("reason", reason), ("removals", removals), ("probes", probes),
                ("_source_check", source_check), ("_closure_check", closure_check), ("_coverage_check", coverage_check)):
            object.__setattr__(self, name, value)

    def receipt(self):
        return {"format": "omni-ultra-refinement-candidate", "version": 1,
            "owner": self._before["owner"], "reason": self.reason,
            "beforeSha256": self._before_sha, "afterSha256": self._after_sha,
            "retainedCases": tuple({"sourceId": probe.source_id, "sha256": probe.source_sha256,
                                    "steps": len(probe.inputs)} for probe in self.probes),
            "removedContacts": tuple((item.source_role, item.target_role, item.contact_id) for item in self.removals),
            "allPossibleKnowledgeProven": False, "recoveryStateRetained": True}

    def recovery_state(self):
        return copy.deepcopy(self._before)

    def promote(self, region: UltraCorticalRegion):
        if _fingerprint(region.capture()) != self._before_sha:
            raise ValueError("refinement candidate is stale; canonical neural state changed")
        if _fingerprint(self._before) != self._before_sha or _fingerprint(self._after) != self._after_sha:
            raise ValueError("refinement candidate or recovery bytes changed")
        _check_evidence(self.removals, self.probes, self._source_check, self._closure_check, self._coverage_check)
        if _fingerprint(self._before) != self._before_sha or _fingerprint(self._after) != self._after_sha:
            raise ValueError("refinement evidence callback changed candidate or recovery bytes")
        if _fingerprint(region.capture()) != self._before_sha:
            raise ValueError("canonical neural state changed during refinement evidence checks")
        region.restore(self._after, expected_revision=self._before["revision"], expected_state=self._before)
        return self.receipt()

    def revert(self, region: UltraCorticalRegion):
        if _fingerprint(region.capture()) != self._after_sha:
            raise ValueError("refinement rollback would overwrite newer neural work")
        restored = self.recovery_state()
        # Restoring prior knowledge is a new canonical mutation, not rewinding
        # the durable revision counter or reusing a prior commit identity.
        restored["topologyCommits"] += 2
        restored["revision"] = self._after["revision"] + 1
        region.restore(restored, expected_revision=self._after["revision"], expected_state=self._after)


def _check_evidence(removals, probes, source_check, closure_check, coverage_check):
    if not all(callable(check) for check in (source_check, closure_check, coverage_check)):
        raise ValueError("refinement requires source, dependency and retention-coverage checks")
    if not probes or any(source_check(probe) is not True for probe in probes):
        raise ValueError("refinement retained-source evidence is absent or changed")
    if any(closure_check(removal) is not True for removal in removals):
        raise ValueError("refinement contact still has an unclosed dependency")
    if coverage_check(removals, probes) is not True:
        raise ValueError("refinement retained evidence does not cover its affected work")


def stage_ultra_refinement(region: UltraCorticalRegion, removals, *, reason: str,
                           probes, source_check: Callable, closure_check: Callable,
                           coverage_check: Callable, tolerance: float = 0.0,
                           cancelled: Callable[[], bool] | None = None,
                           native_evaluator=None, native_scope=None) -> UltraRefinementCandidate:
    # Keep the stdlib foundation free of a Torch import. Only the explicit
    # actual tensor cortical owner enters the native retained-source adapter.
    if type(region).__module__.endswith(".ultra_torch_cortex"):
        from .ultra_native_refinement import stage_native_refinement
        return stage_native_refinement(region, removals, reason=reason, probes=probes,
            source_check=source_check, closure_check=closure_check, coverage_check=coverage_check,
            tolerance=tolerance, cancelled=cancelled, native_evaluator=native_evaluator, native_scope=native_scope)
    if native_evaluator is not None or native_scope is not None:
        raise TypeError("native retained-source evaluation requires an actual tensor cortical owner")
    if type(reason) is not str or reason not in _REASONS:
        raise ValueError("refinement needs redundancy, interference or allocation pressure; never age")
    if type(tolerance) not in (int, float) or not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("retention tolerance must be finite and nonnegative")
    removals, probes = tuple(removals), tuple(probes)
    if not removals or any(not isinstance(item, UltraContactRemoval) for item in removals):
        raise ValueError("refinement requires explicit stable contact removals")
    if len(set(removals)) != len(removals) or any(not isinstance(probe, UltraRetentionProbe) for probe in probes):
        raise ValueError("refinement contact/probe closure is invalid")
    _check_evidence(removals, probes, source_check, closure_check, coverage_check)

    def check():
        if cancelled is not None and cancelled():
            raise InterruptedError("Ultra refinement stopped before canonical promotion")

    check()
    before = region.capture()
    candidate = region.fork()
    replacements = {}
    for removal in removals:
        check()
        key = removal.source_role, removal.target_role
        matrix = replacements.get(key, region.connections[key])
        replacements[key] = matrix.without_parallel_contact(removal.contact_id)
    if reason == "redundancy":
        for key, matrix in replacements.items():
            original = region.connections[key]
            for row_start, column_start, tile in original.iter_weight_tiles(tile_rows=16, tile_columns=128):
                check()
                height, width = len(tile), len(tile[0]) if tile else 0
                replacement = _effective_tile(matrix, row_start, column_start, height, width)
                if _effective_tile(original, row_start, column_start, height, width) != replacement:
                    raise ValueError("claimed redundant contacts change the current projection function")
    candidate.replace_connections(replacements, expected_revision=candidate.revision)
    for probe in probes:
        check()
        baseline_case, changed_case = region.fork(), candidate.fork()
        for index, incoming in enumerate(probe.inputs):
            check()
            context = probe.contexts[index] if probe.contexts else None
            original = baseline_case.advance(incoming, context=context)
            altered = changed_case.advance(incoming, context=context)
            # Check all six role activities, not only currently silent V output.
            if any(abs(left - right) > tolerance for first, second in zip(original.roles, altered.roles)
                   for left, right in zip(first, second)):
                raise ValueError("connectivity candidate fails retained activity coverage")
    check()
    if _fingerprint(region.capture()) != _fingerprint(before):
        raise ValueError("canonical neural state changed during refinement evaluation")
    return UltraRefinementCandidate(before, candidate.capture(), reason=reason,
        removals=removals, probes=probes, source_check=source_check,
        closure_check=closure_check, coverage_check=coverage_check)
