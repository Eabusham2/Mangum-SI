"""Actual packed cortical refinement, used by the existing refinement entrypoint.

Only a computationally redundant, credit-free set of independent contacts may
be removed. The algebraic statement concerns the current projection, not future
learning or every possible knowledge test. Retention probes run the real six
roles on admitted source forwards with separate, disposable activity cursors.
"""
from __future__ import annotations

from array import array
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import math

import torch

from .ultra_connections import UltraConnectionMatrix, UltraContact
from .ultra_paged_connections import UltraPagedConnectionMatrix, release_snapshot_readers
from .ultra_state_store import VerifiedBlob
from .ultra_torch import _credit_bytes
from .ultra_torch_cortex import UltraTorchCorticalRegion, UltraCorticalControlOwner, CORTICAL_ROLES, STATE_NAMES
from .ultra_native_cortical_ownership import cortical_plan, CORTICAL_REGISTRY
from . import ultra_native_neural_state as neural
from . import ultra_native_checkpoint as projection


class UltraNativeRefinementError(ValueError): pass


class UltraNativeRefinementCleanupError(RuntimeError):
    def __init__(self, owner, *, committed=False, operation_error=None):
        self.retirement_owner, self.committed, self.operation_error = owner, committed, operation_error
        super().__init__("Ultra refinement retains owned resources for explicit cleanup retry")


@dataclass(frozen=True)
class UltraNativeRetentionSource:
    source_id: str
    source_sha256: str
    mode: str
    evidence_sha256: str

    def __post_init__(self):
        if type(self.source_id) is not str or not self.source_id or "\0" in self.source_id:
            raise ValueError("native retention requires a stable source identity")
        for value in (self.source_sha256, self.evidence_sha256):
            if type(value) is not str or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                raise ValueError("native retention requires exact source and coverage digests")
        if self.mode not in ("empirical", "algebraic-current-function"):
            raise ValueError("unsupported native retained-source coverage")


def state_sha256(state):
    """Hash closed state bytes, not page-store addresses or Python identities."""
    def leaf(value):
        if type(value) is bytes:
            return {"bytes": len(value), "sha256": hashlib.sha256(value).hexdigest()}
        if type(value) is VerifiedBlob:
            digest, size = hashlib.sha256(), 0
            for chunk in value.iter_chunks(): digest.update(chunk); size += len(chunk)
            if size != value.size: raise UltraNativeRefinementError("retained snapshot leaf length changed")
            return {"bytes": size, "sha256": digest.hexdigest()}
        raise TypeError("refinement snapshot contains an unsupported value")
    value = dict(state)
    # The Store generation number is a commit identity, not learned state.
    value["revision"] = 0
    return hashlib.sha256(json.dumps(value, default=leaf, sort_keys=True, separators=(",", ":"),
        allow_nan=False).encode()).hexdigest()


def _capture_bytes(closure):
    metadata = 0
    for owner in closure.projections:
        metadata += sum(getattr(matrix, "metadata_allowance_bytes", 0) for matrix in
            (owner.matrix, owner.bias_matrix) if matrix is not None)
        if owner._paged_activity_state:
            metadata += sum(vector.inventory()["metadataAllowanceBytes"] for vector in
                (owner._eligibility, owner._bias_eligibility, owner._row_stability, owner._bias_row_stability))
    return neural.UltraNativeNeuralState._size(closure) * 3 + max(4194304, metadata * 32)


def integrity_signature(closure):
    """Also detect in-place resident credit/history edits, not only pointers."""
    hashes = []
    for owner in closure.projections:
        digest = hashlib.sha256()
        if not owner._paged_activity_state:
            for values in (owner._eligibility, owner._bias_eligibility, owner._row_stability, owner._bias_row_stability):
                data = memoryview(values).cast("B")
                digest.update(len(data).to_bytes(8, "little"))
                for start in range(0, len(data), 8192): digest.update(data[start:start + 8192])
        # Paged vectors are immutable readers; replacement IDs/bindings are
        # already in the joint signature and every page verifies its digest.
        hashes.append(digest.digest())
    return neural._signature(closure), tuple(hashes)


@contextmanager
def captured_region(region, scope, revision=0):
    closure = neural._inspect(region)
    partial, lease = [], None
    try:
        with neural._execution(closure, "snapshot"), neural._locked(closure):
            before, identity = integrity_signature(closure), closure.identity()
            with neural._fenced(closure) as capabilities:
                size = _capture_bytes(closure)
                lease = region.resources.acquire(size, "Ultra refinement complete immutable region capture")
                if integrity_signature(closure) != before or neural._inspect(region).identity() != identity:
                    raise UltraNativeRefinementError("native region changed during refinement capture admission")
                state = neural._capture(closure, scope, revision, capabilities, partial)
                digest = state_sha256(state)
                if integrity_signature(closure) != before or neural._inspect(region).identity() != identity:
                    raise UltraNativeRefinementError("native region changed while capturing refinement state")
                yield state, digest
    finally:
        # A failed release keeps the state/pins reachable through the exception.
        cleanup = _Retirements()
        cleanup.add(_SnapshotReaders(partial))
        if lease is not None: cleanup.add(lease, release=True)
        cleanup.close()


class _SnapshotReaders:
    def __init__(self, state): self.state = state
    def close(self): release_snapshot_readers(self.state); self.state = None


class _Retirements:
    def __init__(self): self.pending = []
    def add(self, resource, *, release=False):
        if resource is not None: self.pending.insert(0, (resource, release))
    def close(self, *, committed=False, operation_error=None):
        while self.pending:
            resource, release = self.pending[0]
            try: resource.release() if release else resource.close()
            except BaseException as error:
                raise UltraNativeRefinementCleanupError(self, committed=committed, operation_error=operation_error) from error
            self.pending.pop(0)
    retry_cleanup = close


def _contact_slots(owner):
    parallel = owner.matrix.parallel
    return parallel.iter_contact_slots() if owner._paged_activity_state else enumerate(parallel.iter_contacts())


def discover_redundant_contacts(region):
    """No sampling/count cap: declared RCC admission bounds the complete index."""
    from .ultra_refinement import UltraContactRemoval
    if type(region) is not UltraTorchCorticalRegion:
        raise TypeError("native refinement needs the actual Ultra cortical region")
    count = sum(len(owner.matrix.parallel) for owner in region.projection_owners)
    cleanup = _Retirements()
    lease = region.resources.acquire(4096 + count * 384, "Ultra complete redundant-contact discovery metadata")
    cleanup.add(lease, release=True)
    try:
        result = []
        for source in CORTICAL_ROLES:
            for target in CORTICAL_ROLES:
                owner = region.projections[source + "_" + target].owner
                if type(owner.matrix) not in (UltraConnectionMatrix, UltraPagedConnectionMatrix):
                    raise UltraNativeRefinementError("unknown connection timing/control owner requires its own equivalence proof")
                waiting = {}
                base = owner.matrix.rows * owner.matrix.columns
                for slot, contact in _contact_slots(owner):
                    if type(contact) is not UltraContact:
                        raise UltraNativeRefinementError("extended contact timing/modulation requires an explicit equivalence adapter")
                    if not contact.sign or owner._eligibility[base + slot] != 0: continue
                    key = contact.row, contact.column, contact.strength, contact.resistance
                    opposite = waiting.get((*key, -contact.sign))
                    if opposite:
                        other = opposite.pop()
                        result.extend((UltraContactRemoval(source, target, other),
                                       UltraContactRemoval(source, target, contact.contact_id)))
                    else: waiting.setdefault((*key, contact.sign), []).append(contact.contact_id)
        return tuple(result)
    finally: cleanup.close()


class _QualifiedRetentionScope:
    """Original decoder/cortex pairs in one actual qualified forest only."""
    def __init__(self, candidate, scope):
        from .ultra_connected_ownership import UltraCompositeDomain, composite_domain
        if type(scope) is not UltraCompositeDomain or composite_domain(scope.root.decoder) is not scope:
            raise UltraNativeRefinementError("retention scope requires its actual connected native decoder")
        scope._current()
        scope.region_address(candidate.region)
        count = len(scope._component_nodes) + len(scope._views) + 32
        candidate._cleanup.add(candidate.region.resources.acquire(8192 + count * 1024,
            "Ultra complete qualified retained-forward decoder bindings"), release=True)
        self.scope, self.maximum = scope, count
        self.pairs = self._pairs()
        if not any(region is candidate.region for _module, region, _address in self.pairs):
            raise UltraNativeRefinementError("qualified retention omitted its actual target cortical call")
        self.validate()

    def _pairs(self):
        self.scope._current()
        values = []
        for module in self.scope.root.modules():
            region = getattr(module, "_ultra_cortical_region", None)
            if region is None: continue
            if (type(region) is not UltraTorchCorticalRegion or
                    id(module) not in self.scope._component_nodes and id(module) not in self.scope._views):
                raise UltraNativeRefinementError("retention forward has an unowned decoder/cortical alias")
            values.append((module, region, self.scope.region_address(region)))
            if len(values) > self.maximum:
                raise UltraNativeRefinementError("retention source outgrew its admitted exact module closure")
        return tuple(values)

    def validate(self):
        actual = self._pairs()
        if len(actual) != len(self.pairs) or any(left[0] is not right[0] or left[1] is not right[1] or left[2] != right[2]
                for left, right in zip(actual, self.pairs)):
            raise UltraNativeRefinementError("qualified retained decoder/cortical bindings changed")

    def require_call(self, decoder, region):
        self.validate()
        if not any(module is decoder and original is region for module, original, _address in self.pairs):
            raise UltraNativeRefinementError("retention forward observed a foreign cortical region")


class UltraRetainedProbeObserver:
    """Closed, read-only observer: no adopted generation frame or learned update."""
    def __init__(self, candidate):
        if type(candidate) is not UltraNativeRefinementCandidate:
            raise TypeError("retention observer needs its exact owned native candidate")
        self.candidate, self.source, self.windows, self.tokens = candidate, None, 0, 0
        self._active = False

    def observe(self, decoder, region, hidden, attention_mask, feedback, position):
        if torch.is_grad_enabled() or decoder.training or hidden.requires_grad or position != 0 or self.source is None:
            raise UltraNativeRefinementError("retention observation requires a fresh no-grad source forward, never training")
        scope = self.candidate._retention_scope
        if scope is not None: scope.require_call(decoder, region)
        if region is not self.candidate.region:
            if scope is None: raise UltraNativeRefinementError("retention forward observed a foreign cortical region")
            return  # This exact unchanged same-forest region is not the pruning target.
        if self._active: raise UltraNativeRefinementError("retention probe cannot recursively admit another source")
        self._active = True
        cleanup = _Retirements()
        try:
            tensors = tuple(value for value in (hidden, attention_mask, feedback) if value is not None)
            lease = region.resources.acquire(8192 + sum(value.numel() * value.element_size() * 4 for value in tensors),
                "Ultra bounded retained-source cortical probe input and comparison")
            cleanup.add(lease, release=True)
            incoming = hidden.detach().clone()
            mask = None if attention_mask is None else attention_mask.detach().clone()
            context = None if feedback is None else feedback.detach().clone()
            baseline = region.new_cursor("refinement:" + self.source.source_id, incoming.shape[0], device=incoming.device, dtype=incoming.dtype)
            cleanup.add(baseline)
            changed = self.candidate.changed.new_cursor("refinement:" + self.source.source_id,
                incoming.shape[0], device=incoming.device, dtype=incoming.dtype)
            cleanup.add(changed)
            # Compare every retained role at every real token boundary; a
            # temporarily silent V output must not hide an internal change.
            for column in range(incoming.shape[1]):
                column_mask = None if mask is None else mask[:, column:column + 1]
                if column_mask is not None and not bool(column_mask.any().item()): continue
                step = _Retirements()
                try:
                    kwargs = {"attention_mask": column_mask, "feedback": None if context is None else context[:, column:column + 1],
                        "learning": None}
                    left = region.sequence(incoming[:, column:column + 1], cursor=baseline, **kwargs); step.add(left)
                    right = self.candidate.changed.sequence(incoming[:, column:column + 1], cursor=changed, **kwargs); step.add(right)
                    comparisons = [(left.output, right.output)]
                    for role in CORTICAL_ROLES:
                        comparisons.extend((baseline.states[role][name], changed.states[role][name]) for name in STATE_NAMES)
                        comparisons.extend(((baseline.spikes[role], changed.spikes[role]), (baseline.counts[role], changed.counts[role])))
                    if any(not torch.allclose(a, b, rtol=0., atol=self.candidate.tolerance, equal_nan=False) for a, b in comparisons):
                        raise UltraNativeRefinementError("native connectivity candidate fails retained six-role activity coverage")
                    if baseline.coordination_digest() != changed.coordination_digest():
                        raise UltraNativeRefinementError("native refinement changes retained transmission timing or pending coordination events")
                finally: step.close()
            self.windows += 1
            self.tokens += int(incoming.shape[0] * incoming.shape[1]) if mask is None else int(mask.sum().item())
        finally:
            try: cleanup.close()
            finally: self._active = False


class UltraNativeRefinementCandidate:
    def __init__(self, region, removals, probes, *, tolerance, source_check, closure_check, coverage_check, cancelled):
        self.region, self.removals, self.probes, self.tolerance = region, removals, probes, tolerance
        self.source_check, self.closure_check, self.coverage_check, self.cancelled = source_check, closure_check, coverage_check, cancelled
        self.changed, self._cleanup, self._before, self._identity = None, _Retirements(), None, None
        self._changed_signature = None
        self._recovery = None
        self._retention_scope = None
        self.empirical, self._evaluated, self.closed = [], False, False

    def check(self):
        if self.closed: raise UltraNativeRefinementError("native refinement candidate is closed")
        if self.cancelled is not None and self.cancelled(): raise InterruptedError("native refinement cancelled before promotion")
        if self._retention_scope is not None: self._retention_scope.validate()
        if any(self.source_check(item) is not True for item in self.probes):
            raise UltraNativeRefinementError("retained native source or coverage changed")
        if any(self.closure_check(item) is not True for item in self.removals):
            raise UltraNativeRefinementError("native contact has an active pending dependency")
        if self.coverage_check(self.removals, self.probes) is not True:
            raise UltraNativeRefinementError("native source coverage is incomplete")
        closure = neural._inspect(self.region)
        if self._before is not None and (integrity_signature(closure) != self._before or closure.identity() != self._identity):
            raise UltraNativeRefinementError("native refinement candidate is stale")
        if self._changed_signature is not None and integrity_signature(neural._inspect(self.changed)) != self._changed_signature:
            raise UltraNativeRefinementError("native refinement candidate changed after its equivalence/retention checks")

    def evaluate(self, evaluator):
        from .ultra_native_cortical_runtime import retained_probe_observer
        self.check()
        if not callable(evaluator): raise TypeError("native refinement needs its actual retained-source forward evaluator")
        observer = UltraRetainedProbeObserver(self)
        with retained_probe_observer(observer):
            for source in self.probes:
                if self.cancelled is not None and self.cancelled():
                    raise InterruptedError("native retention source evaluation was cancelled")
                if self.source_check(source) is not True:
                    raise UltraNativeRefinementError("retained native source changed before its actual forward")
                if source.mode != "empirical": continue
                observer.source = source
                before = observer.windows, observer.tokens
                evaluator(source)
                if observer.windows == before[0]:
                    raise UltraNativeRefinementError("retained source evaluation did not traverse the actual cortical boundary")
                self.empirical.append({"sourceId": source.source_id, "sha256": source.source_sha256,
                    "windows": observer.windows - before[0], "tokens": observer.tokens - before[1]})
        self.check(); self._evaluated = True

    def receipt(self):
        if not self._evaluated: raise UltraNativeRefinementError("native retained-source evaluation is unfinished")
        self.check()
        return {"format": "omni-ultra-native-connectivity-refinement", "version": 1,
            "regionId": self.region.owner_id, "reason": "redundancy", "currentProjectionAlgebraicallyEquivalent": True,
            "bitwiseRoundoffEquivalentForAllInputsProven": False,
            "empiricallyProbed": list(self.empirical),
            "algebraicallyProtected": [{"sourceId": source.source_id, "sha256": source.source_sha256,
                "coverageSha256": source.evidence_sha256} for source in self.probes if source.mode != "empirical"],
            "removedContacts": [[item.source_role, item.target_role, item.contact_id] for item in self.removals],
            "removedLogicalContacts": len(self.removals), "physicalDiskSpaceReclaimed": False,
            "allPossibleKnowledgeProven": False, "futureLearningEquivalent": False,
            "ageOrUseFrequencyEvidence": False, "allSixRolesChecked": bool(self.empirical),
            "recoveryStateRetained": self._recovery is not None}

    def close(self):
        self._recovery = None
        self._retention_scope = None
        self._cleanup.close(); self.closed = True
    retry_cleanup = close


def stage_native_refinement(region, removals, *, reason, probes, source_check, closure_check, coverage_check,
                            tolerance=0., cancelled=None, native_evaluator=None, native_scope=None):
    from .ultra_refinement import UltraContactRemoval, _effective_tile
    if type(region) is not UltraTorchCorticalRegion or reason != "redundancy":
        raise UltraNativeRefinementError("native pruning currently requires exact current-function redundancy proof")
    removals, probes = tuple(removals), tuple(probes)
    if (not removals or any(type(item) is not UltraContactRemoval for item in removals) or len(set(removals)) != len(removals)
            or any(type(item) is not UltraNativeRetentionSource for item in probes)
            or not all(callable(item) for item in (source_check, closure_check, coverage_check))):
        raise UltraNativeRefinementError("native refinement needs exact stable contacts and complete source/dependency evidence")
    if type(tolerance) not in (int, float) or not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("native retention tolerance must be finite and nonnegative")
    result = UltraNativeRefinementCandidate(region, removals, probes, tolerance=tolerance,
        source_check=source_check, closure_check=closure_check, coverage_check=coverage_check, cancelled=cancelled)
    try:
        if native_scope is not None: result._retention_scope = _QualifiedRetentionScope(result, native_scope)
        result.check()
        closure = neural._inspect(region)
        with neural._locked(closure):
            result._before, result._identity = integrity_signature(closure), closure.identity()
            size = _capture_bytes(closure) + sum(owner.owned_payload_accounting()["ownedPayloadBytes"] * 4 +
                len(owner.matrix.parallel) * 384 for owner in closure.projections)
            result._cleanup.add(region.resources.acquire(size, "Ultra complete native refinement candidate admission"), release=True)
            result.check()
            recovery = []
            result._cleanup.add(_SnapshotReaders(recovery))
            with neural._fenced(closure) as capabilities:
                result._recovery = neural._capture(closure, "native-refinement:" + region.owner_id, 0, capabilities, recovery)
                result.check()
            replacements, staged = {}, []
            from .ultra_torch_paged_state import binding
            for source in CORTICAL_ROLES:
                for target in CORTICAL_ROLES:
                    selected = {item.contact_id for item in removals if (item.source_role, item.target_role) == (source, target)}
                    if not selected: continue
                    canonical = region.projections[source + "_" + target].owner
                    matrix, base = canonical.matrix, canonical.matrix.rows * canonical.matrix.columns
                    records = tuple(_contact_slots(canonical))
                    actual = {contact.contact_id for _slot, contact in records}
                    if not selected <= actual: raise UltraNativeRefinementError("native refinement contact is missing or foreign")
                    if any(canonical._eligibility[base + slot] != 0 for slot, contact in records if contact.contact_id in selected):
                        raise UltraNativeRefinementError("native refinement cannot discard pending local credit")
                    temporaries, snapshots = [], []
                    try:
                        for identity in sorted(selected):
                            updated = matrix.without_parallel_contact(identity)
                            if matrix is not canonical.matrix and type(matrix) is UltraPagedConnectionMatrix: matrix.close()
                            matrix = updated
                        if type(matrix) is UltraPagedConnectionMatrix: temporaries.append(matrix)
                        for row, column, tile in canonical.matrix.iter_weight_tiles(tile_rows=16, tile_columns=128):
                            if _effective_tile(canonical.matrix, row, column, len(tile), len(tile[0])) != _effective_tile(matrix, row, column, len(tile), len(tile[0])):
                                raise UltraNativeRefinementError("claimed redundant contacts alter the current projection function")
                        state = canonical.get_extra_state(); snapshots.append(state)
                        changed = dict(state); changed["matrix"] = matrix.snapshot(); snapshots.append(changed["matrix"])
                        changed["revision"] += 1
                        if canonical._paged_activity_state:
                            changed["eligibility_binding"] = binding(matrix)
                        else:
                            credits = array("h", canonical._eligibility[:base])
                            credits.extend(canonical._eligibility[base + slot] for slot, contact in records if contact.contact_id not in selected)
                            changed["eligibility"] = _credit_bytes(credits)
                        first = len(staged)
                        try: projection._prepare_projection_restore((canonical,), ({"state": changed},), staged)
                        finally:
                            for candidate in staged[first:]: result._cleanup.add(candidate)
                        candidate = staged[-1]
                        replacements[source, target] = candidate
                    finally:
                        release_snapshot_readers(snapshots)
                        for temporary in temporaries: temporary.close()
            control = region.control_owner
            copied = UltraCorticalControlOwner.__new__(UltraCorticalControlOwner)
            result._cleanup.add(copied)
            UltraCorticalControlOwner.__init__(copied, control.owner_id, control.width, resources=region.resources,
                seed=control.seed, learning_rate=control.learning_rate)
            copied.set_extra_state(control.get_extra_state())
            owners = {(source, target): replacements.get((source, target), region.projections[source + "_" + target].owner)
                for source in CORTICAL_ROLES for target in CORTICAL_ROLES}
            result.changed = UltraTorchCorticalRegion(region.owner_id, owners, resources=region.resources,
                best_pick_enabled=region.best_pick_enabled, control_owner=copied,
                coordination_enabled=region.coordination_enabled, coordination_workers=region.coordination_workers)
            # Region.close owns only its own controls/view/cursors, not shared
            # canonical projections. The private copied control is idempotent.
            result._cleanup.pending.insert(0, (result.changed, False))
            for module, controls in cortical_plan(result.changed, (result.changed,)):
                if controls: module.__dict__[CORTICAL_REGISTRY] = controls
            result._changed_signature = integrity_signature(neural._inspect(result.changed))
            result.check()
        result.evaluate(native_evaluator)
        return result
    except BaseException as error:
        result._cleanup.close(operation_error=error)
        result.closed = True
        raise


__all__ = ["UltraNativeRetentionSource", "UltraNativeRefinementCandidate", "UltraNativeRefinementError",
    "UltraNativeRefinementCleanupError", "UltraRetainedProbeObserver", "discover_redundant_contacts",
    "stage_native_refinement", "captured_region", "state_sha256", "integrity_signature"]
