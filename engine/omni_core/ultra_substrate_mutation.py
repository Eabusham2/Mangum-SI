"""Prepaid same-object rollback for an actual Ultra paged memory source.

This retains a complete private native beforeimage bundle, not another brain,
floating model or Store2.load replacement authority. Every metadata/vector,
packed graph slot/tombstone/contact and active attention member is copied or
independently pinned BEFORE mutation. Abort publishes one canonical root and
closed control fields, without requesting more RAM/disk or reading a corpus.
"""
from __future__ import annotations

from collections import deque, defaultdict
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import threading
import uuid

from .ultra_substrate import UltraNeuralSubstrate, _MAX_RECORD_BYTES
from .ultra_substrate_paging import UltraMetadataCache, UltraPagingBundle, _full_digest, _json, _json_bound


_KEY = object()
_FIELD = "_ultra_mutation_snapshot"
_CONTROL_FIELDS = ("growth_events", "growth_pauses", "state_revision", "persistence_manifest", "_persistence_store_root",
    "_persistence_record_groups", "_persistence_records_per_shard", "_last_recall_audit", "_last_recall_rounds")
_DERIVED_FIELDS = ("_last_recall_paged_state", "_paged_recall_graph", "_paged_idle_selector")


class UltraSubstrateMutationCleanupError(RuntimeError):
    def __init__(self, owner, cause):
        self.retirement_owner, self.recovery_committed = owner, owner.recovery_restored
        self.committed, self.source_accepted, self.operation_error = owner.recovery_restored or owner.accepted, owner.accepted, cause
        super().__init__("Ultra memory mutation retains exact cleanup custody after " +
            ("rollback publication" if owner.recovery_restored else "source acceptance" if owner.accepted else "beforeimage refusal"))


class UltraSubstrateMutationRecoveryRequired(RuntimeError):
    def __init__(self, owner, cause=None):
        self.recovery_owner, self.retirement_owner, self.committed = owner, owner, False
        self.operation_error = cause
        super().__init__("Ultra memory waits for its retained prepaid source rollback")


class _Close:
    def __init__(self, value): self.value = value
    def release(self): self.value.close()


def _controls(owner):
    # Persistence record groups may have tuple keys, so retain their exact
    # known built-in mapping separately rather than invoking arbitrary copy.
    def clone(value, depth=0):
        if depth > 96: raise ValueError("Ultra rollback controls exceed their closed metadata depth")
        kind = type(value)
        if value is None or kind in (str, int, bool, float): return value
        if kind is dict:
            if any(type(key) not in (str, tuple) for key in value): raise ValueError("Ultra rollback control key is not native metadata")
            return {clone(key, depth + 1): clone(item, depth + 1) for key, item in value.items()}
        if kind is tuple: return tuple(clone(item, depth + 1) for item in value)
        if kind is list: return [clone(item, depth + 1) for item in value]
        raise ValueError("Ultra rollback controls cannot execute custom copy hooks")
    result = {}
    for name in _CONTROL_FIELDS:
        if name not in owner.__dict__: continue
        value = owner.__dict__[name]
        if name == "_persistence_store_root":
            if value is not None and type(value) is not type(Path()): raise ValueError("Ultra persistence root is not a native path")
            result[name] = value
        else: result[name] = clone(value)
    return result


def _copy_bundle(owner, directory, *, reserve_spill, cancelled):
    """Bounded native rows plus immutable packed COW pins; no new owner."""
    current = owner._paged_authority
    before = _full_digest(owner)
    binding = dict(format="omni-ultra-metadata-source", version=1, owner=owner.owner_id, profile=owner.SCHEMA,
        kind="live", source={"sessionId": uuid.uuid4().hex, "nativeOwner": owner.owner_id},
        signature=hashlib.sha256(_json(owner.generation_signature())).hexdigest(), contentSha256=before,
        counts=dict(neurons=len(owner.neurons), vectors=len(owner.neuron_vectors), assemblies=len(owner.assemblies), synapses=len(owner.synapses)))
    cache, bundle = None, None
    try:
        cache = UltraMetadataCache(directory, owner.owner_id, owner.space.dimensions, owner.space.seed, binding,
            resources=owner._internal_resources, reserve_spill=reserve_spill, zero_deadband=owner.neuron_vectors.zero_deadband,
            cancelled=cancelled)
        bundle = UltraPagingBundle.create(cache, source=owner, resources=owner._internal_resources, pool=owner.pool,
            block_contacts=owner.synapses.block_contacts)
        def check():
            if cancelled is not None and cancelled(): raise InterruptedError("Ultra memory beforeimage cancelled before source mutation")
        for _identifier, record in owner.neurons.items():
            check()
            if len(_json(dict(record))) > 65536: raise ValueError("Ultra beforeimage neuron exceeds its bounded profile")
            cache.neurons.import_page([dict(record)], max_rows=1, max_payload_bytes=1024 * 1024)
        for identifier in owner.neuron_vectors:
            check(); payload = owner.neuron_vectors.row_payload(identifier)
            if len(payload) > _MAX_RECORD_BYTES: raise ValueError("Ultra beforeimage vector exceeds its admitted window")
            cache.vectors.append_row_payload(identifier, payload, owner.neuron_vectors.update_count(identifier))
        for record in owner.assemblies:
            check()
            if len(_json(dict(record))) > _MAX_RECORD_BYTES: raise ValueError("Ultra beforeimage assembly exceeds its admitted window")
            bundle.assemblies.append(record)
        for index in owner.synapses.allocated_blocks():
            check(); block = owner.synapses._blocks[index]
            records = {position: dict(value) for position, value in block.records.items()}
            if sum(_json_bound(value) for value in records.values()) > 4 * _MAX_RECORD_BYTES:
                raise ValueError("Ultra beforeimage graph controls exceed the admitted block window")
            bundle.synapses.adopt_block(index, block.matrix, records)
        bundle.synapses.restore_geometry(next_slot=owner.synapses.next_slot, allocated_blocks=list(owner.synapses.allocated_blocks()))
        bundle.synapses.graph_revision, bundle.synapses.state_revision = owner.synapses.graph_revision, owner.synapses.state_revision
        # Preserve the actual active generation ID/revision, not a fake empty
        # overlay or freshly invented attention epoch. This bounded primary-key
        # walk uses the same native schema already created for the candidate.
        with current.cache.transaction() as source, cache.transaction(write=True) as destination:
            generation, epoch, legacy, revision = owner._activity()._meta(source)
            destination.execute("DELETE FROM ultra_attention_ids")
            destination.execute("UPDATE ultra_attention_meta SET generation=?,epoch=?,legacy=?,revision=? WHERE singleton=1",
                (generation, epoch, int(legacy), revision))
            for kind, identifier in source.execute("SELECT kind,identifier FROM ultra_attention_ids WHERE generation=? ORDER BY kind,identifier", (generation,)):
                check(); cache._reserve_disk(65536 + len(identifier) * 16, "Ultra beforeimage attention membership")
                destination.execute("INSERT INTO ultra_attention_ids VALUES(?,?,?)", (generation, kind, identifier))
        bundle.validate()
        if _full_digest(owner, bundle) != before or _full_digest(owner) != before:
            raise RuntimeError("Ultra beforeimage lost full graph/vector/attention source identity")
        cache.cancelled, cache._published = None, False
        return bundle
    except BaseException as error:
        if cache is None and type(getattr(error, "retirement_owner", None)) is UltraMetadataCache: cache = error.retirement_owner
        if bundle is not None: owner._retired.append(bundle)
        elif cache is not None: owner._retired.append(_Close(cache))
        raise


class UltraSubstrateMutationSnapshot:
    @classmethod
    def capture(cls, owner, directory, *, reserve_spill=None, cancelled=None):
        return cls._capture(owner, directory, reserve_spill=reserve_spill, cancelled=cancelled)

    @classmethod
    def _capture(cls, owner, directory, *, reserve_spill=None, cancelled=None, group=None, capability=None):
        if group is not None:
            from .ultra_substrate_mutation_group import UltraMemoryMutationGroup
            if type(group) is not UltraMemoryMutationGroup:
                raise TypeError("Ultra collective beforeimage needs its exact typed source group")
            group._require_fence(capability, owner)
        if (type(owner) is not UltraNeuralSubstrate or owner._paged_authority is None or owner._closed
                or owner.__dict__.get(_FIELD) is not None):
            raise ValueError("Ultra mutation beforeimage requires its exact live paged canonical owner")
        if cancelled is not None and not callable(cancelled): raise TypeError("beforeimage cancellation must be callable")
        result = cls()
        result._key, result.owner, result.thread = _KEY, owner, threading.get_ident()
        result._active, result._busy, result.closed, result.accepted, result.recovery_restored = False, False, False, False, False
        result.prepared, result.lease, result.controls, result._before_bundle = None, None, {}, owner._paged_authority
        result.identity = owner.owner_id, id(owner.pool), id(owner.resources), owner.space.dimensions, owner.space.seed
        with owner._lock:
            if ((owner._busy and group is None) or owner._admitting or owner.__dict__.get(_FIELD) is not None):
                raise RuntimeError("Ultra beforeimage cannot reenter a live source transition")
            owner.__dict__[_FIELD] = result
        try:
            with owner.save_boundary() if group is None else nullcontext():
                result.lease = owner._internal_resources.acquire(262144,
                    "Ultra memory beforeimage retained rollback metadata")
                window = owner._internal_resources.acquire(owner._snapshot_scratch_bytes(),
                    "Ultra memory beforeimage bounded copy window")
                try:
                    result.controls = _controls(owner)
                    result.present = frozenset(result.controls)
                    result.resets = {"_assembly_index_source": None, "_assembly_indexed_count": 0, "_assembly_by_id": {},
                        "_assembly_by_fingerprint": {}, "_statistical_index_source": None, "_statistical_indexed_count": 0,
                        "_statistical_pair_index": defaultdict(set), "_statistical_atom_index": defaultdict(set),
                        "_weighted_representation_cache": None, "_recall_graph_cache": None}
                    result.prepared = _copy_bundle(owner, Path(directory), reserve_spill=reserve_spill, cancelled=cancelled)
                finally:
                    owner._retired.append(window)
                    owner._cleanup(committed=False)
            result._active = True
            return result
        except BaseException as error:
            try:
                if group is None: result.close()
                else: group._discard_unadopted_snapshot(result, capability)
            except BaseException as cleanup: raise cleanup from error
            raise

    def _require(self):
        owner = self.owner
        if (self._key is not _KEY or self.closed or self.thread != threading.get_ident()
                or owner.__dict__.get(_FIELD) is not self
                or (owner.owner_id, id(owner.pool), id(owner.resources), owner.space.dimensions, owner.space.seed) != self.identity):
            raise ValueError("Ultra beforeimage lost exact canonical source custody")

    def _publication(self, owner):
        self._require()
        if not self._busy or not self._active or self.prepared is None or self.accepted or self.recovery_restored:
            raise ValueError("Ultra rollback has no unused prepaid source root")
        bundle = self.prepared
        if bundle.attention.source is not owner or bundle.cache.resources is not owner._internal_resources:
            raise ValueError("Ultra rollback candidate no longer binds the original canonical owner")
        queue = deque(owner._retired)
        queue.append(owner._paged_authority)
        for name in _DERIVED_FIELDS:
            value = owner.__dict__.get(name)
            if value is not None:
                target = value[1] if name == "_paged_recall_graph" else value
                queue.append(_Close(target))
        fields = dict(self.controls)
        fields.update(self.resets)
        fields.update({name: None for name in _DERIVED_FIELDS})
        fields.update(_paged_authority=bundle, _attention=None, _retired=queue,
            _ultra_episode_recovery_required=False, _ultra_mutation_recovery_owner=None)
        return fields

    def _remove_absent_controls(self, owner):
        for name in _CONTROL_FIELDS:
            if name not in self.present: owner.__dict__.pop(name, None)

    def restore(self):
        self._require()
        if self._busy or not self._active or self.accepted or self.recovery_restored:
            raise RuntimeError("Ultra source rollback is active, accepted or already restored")
        self._busy = True
        try:
            try: self.owner._restore_prepaid_mutation(self)
            except BaseException as error:
                if not self.recovery_restored:
                    self.owner.__dict__["_ultra_episode_recovery_required"] = True
                    self.owner.__dict__["_ultra_mutation_recovery_owner"] = self
                    raise UltraSubstrateMutationRecoveryRequired(self, error) from error
                raise
            self.retry_cleanup()
        finally: self._busy = False

    def accept(self):
        self._require()
        if self._busy or not self._active or self.recovery_restored or self.accepted:
            raise RuntimeError("Ultra source acceptance has no unused beforeimage")
        with self.owner._lock:
            if self.owner._busy or self.owner._admitting: raise RuntimeError("cannot accept an active memory source callback")
            self.accepted = True
        self.close()

    def retry_cleanup(self):
        try: self.owner.retry_cleanup()
        except BaseException as error: raise UltraSubstrateMutationCleanupError(self, error) from error

    def close(self):
        if self.closed: return
        if self._busy: raise RuntimeError("cannot close an active Ultra memory beforeimage")
        owner = self.owner
        if self._active and not (self.accepted or self.recovery_restored) and not owner._closed:
            owner.__dict__["_ultra_episode_recovery_required"] = True
            owner.__dict__["_ultra_mutation_recovery_owner"] = self
            raise UltraSubstrateMutationRecoveryRequired(self)
        if owner.__dict__.get("_ultra_mutation_recovery_owner") is self and not owner._closed:
            raise UltraSubstrateMutationRecoveryRequired(self)
        if self.prepared is not None:
            owner._retired.append(self.prepared); self.prepared = None
        if self.lease is not None:
            owner._retired.append(self.lease); self.lease = None
        self.retry_cleanup()
        with owner._lock:
            if owner.__dict__.get(_FIELD) is self: owner.__dict__.pop(_FIELD)
        self.closed, self._active = True, False


__all__ = ["UltraSubstrateMutationSnapshot", "UltraSubstrateMutationCleanupError", "UltraSubstrateMutationRecoveryRequired"]
