"""Complete explicit-Ultra checkpoint composition, never a legacy archive.

The authoritative publication is ``engine/brain.json``. Each immutable child
Store may publish a convenience CURRENT first; recovery always follows the
explicit pointers in the globally committed parent. No old16 tensor file,
process RNG snapshot, pickle or fabricated pager owner is involved.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from collections.abc import Mapping
import copy
import hashlib
import json
import os
from pathlib import Path
import threading
import uuid

import torch

from .ultra_host_activity_state import (canonical, metadata_bound, host_activity_boundary,
    stage_activity, _json)
from .ultra_host_resources import UltraHostResources
from .ultra_native_brain_host import UltraNativeBrainHost, MODULE_NAMES
from .ultra_native_neural_state import UltraNativeNeuralState, _roots
from .ultra_private_restore import verified_restore_plan
from .ultra_sqlite_state import sqlite_source_boundary, restore_rows
from .ultra_state_store import UltraStateStore, StatePointer, _Directory, _regular
from .ultra_substrate import UltraNeuralSubstrate


FORMAT = "omni-ultra-complete-brain-state"
VERSION = 1
NEURAL_COMPONENT = "omni-ultra-native-neural-component"
MEMORY_COMPONENT = "omni-ultra-native-memory-component"
SOURCE_BINDING = "omni-ultra-ingestion-generation-binding"
JOINT_FORMAT = "omni-ultra-source-joint-generation"
_MAX = (1 << 53) - 1
_OWNER_FIELD = "_ultra_complete_state_owner"
_SOURCE_FIELDS = ("created_at", "updated_at", "training_sources", "ingestion_checkpoints",
    "ingestion_joint_generation", "distributed_training_seal", "completed_ingestions", "completed_chat_turns",
    "accepted_chat_inputs", "app_observation_frontier", "sparse_transfer_head", "ultra_refinement_head",
    "completed_chat_slow_learning", "pending_chat_slow_learning", "ultra_replay_wave", "current_context",
    "recent_token_context", "fresh_attention_boundary", "unlearningSourceFence", "counters", "modality_training", "teach_fact_receipts",
    "installed_modality_packs", "supplementary_capability_receipts", "ground_up_training_manifest",
    "geometry_holdout_registration", "nap_development_registration", "novelty_streak", "growth_pause", "resource_pause",
    "last_activity_decay", "last_idle_cycle_at", "last_idle_visible_action_at", "_whole_brain_catalog_lineage",
    "_fresh_attention_paged_clear_pending", "mutable_state_manifest", "_ultra_runtime_identity_rebind",
    "_ultra_execution_identity_provenance", "_ultra_metadata_identity_provenance", "_completed_idle_speech", "_completed_idle_handoffs")


class UltraCompleteStateError(ValueError): pass


class UltraCompleteCommitUncertain(RuntimeError):
    def __init__(self, pointer, cause):
        self.committed, self.pointer, self.cause = True, pointer, cause
        super().__init__("complete Ultra brain.json was replaced; durable acknowledgement/cleanup needs recovery")


class UltraCompleteCleanupError(RuntimeError):
    def __init__(self, owner, *, committed, cause=None):
        self.retirement_owner, self.committed, self.cause = owner, committed, cause
        super().__init__("complete Ultra state retains explicit retryable resource ownership; committed=" + str(committed))


def _sha(value):
    return type(value) is str and len(value) == 64 and all(character in "0123456789abcdef" for character in value)


def _copy(value):
    _json(value)
    if type(value) is dict: return {key: _copy(item) for key, item in value.items()}
    if type(value) is list: return [_copy(item) for item in value]
    if type(value) is tuple: return tuple(_copy(item) for item in value)
    return value


def _pointer(value, scope=None):
    pointer = StatePointer.from_record(value) if type(value) is dict else value
    if type(pointer) is not StatePointer or scope is not None and pointer.owner_scope != scope:
        raise UltraCompleteStateError("Ultra child checkpoint pointer has another allocation owner")
    return pointer


def neural_component(pointer):
    return {"format": NEURAL_COMPONENT, "version": 1, "pointer": _pointer(pointer).record()}


def memory_component(pointer, memory):
    return {"format": MEMORY_COMPONENT, "version": 1, "pointer": _pointer(pointer).record(),
        "counts": {"neurons": len(memory.neurons), "assemblies": len(memory.assemblies), "synapses": len(memory.synapses)}}


def component_pointer(value, format):
    expected = {"format", "version", "pointer"} | ({"counts"} if format == MEMORY_COMPONENT else set())
    if (type(value) is not dict or set(value) != expected or value.get("format") != format
            or type(value.get("version")) is not int or value["version"] != 1):
        raise UltraCompleteStateError("Ultra component pointer has an unsupported exact format")
    if format == MEMORY_COMPONENT and (type(value["counts"]) is not dict
            or set(value["counts"]) != {"neurons", "assemblies", "synapses"}
            or any(type(count) is not int or not 0 <= count <= _MAX for count in value["counts"].values())):
        raise UltraCompleteStateError("Ultra memory component counts are invalid")
    return _pointer(value["pointer"])


def paged_source_generations(memory_pointer):
    """The v3 parser's generic generation tokens bind the real Store2 manifest.

    Both logical vector/index projections are in that one immutable memory
    generation; neither token claims a legacy native16 shard or mutable cache.
    The explicit Ultra joint record below carries the real full Store pointer.
    """
    pointer = component_pointer(memory_pointer, MEMORY_COMPONENT)
    digest, counts = pointer.manifest_sha256, memory_pointer["counts"]
    return ({"generationId": digest, "contentSha256": digest, "recordCount": counts["neurons"]},
        {"generationId": digest, "contentSha256": digest, "recordCount": counts["assemblies"],
            "highWaterSequence": counts["assemblies"]})


def validate_ingestion_binding(value):
    expected = {"format", "version", "neural", "memory", "parameterChecksum", "replay", "working"}
    if (type(value) is not dict or set(value) != expected or value.get("format") != SOURCE_BINDING
            or type(value.get("version")) is not int or value["version"] != 1 or not _sha(value["parameterChecksum"])):
        raise UltraCompleteStateError("Ultra source cursor generation binding is invalid")
    component_pointer(value["neural"], NEURAL_COMPONENT)
    component_pointer(value["memory"], MEMORY_COMPONENT)
    for name in ("replay", "working"):
        raw = value[name]
        if (type(raw) is not dict or set(raw) != {"count", "highWaterId", "allocationSequence", "rowSha256"}
                or any(type(raw[key]) is not int or not 0 <= raw[key] <= _MAX
                    for key in ("count", "highWaterId", "allocationSequence"))
                or raw["allocationSequence"] < raw["highWaterId"] or not _sha(raw["rowSha256"])):
            raise UltraCompleteStateError("Ultra source cursor host-history binding is invalid")
    return value


def _sql_reference(record):
    return {key: record[key] for key in ("count", "highWaterId", "allocationSequence", "rowSha256")}


def bind_ingestion(brain, binding):
    """Bind every exact existing parser cursor to this native global boundary."""
    validate_ingestion_binding(binding)
    if not brain.ingestion_checkpoints:
        brain.ingestion_joint_generation = None
        return
    from .ingestion_schedule_v3 import make_checkpoint_binding_v3, checkpoint_binding_sha256
    vector, index = paged_source_generations(binding["memory"])
    for checkpoint in brain.ingestion_checkpoints.values():
        if checkpoint.get("neuralStateChecksum") != binding["parameterChecksum"]:
            raise UltraCompleteStateError("Ultra source cursor does not describe the current complete learned state")
        if checkpoint.get("formatVersion") == 3:
            cursor = {"committedRecords": checkpoint["committedRecords"], "recordPrefixSha256": checkpoint["recordPrefixSha256"]}
            if checkpoint.get("activeRecordWindowSha256"):
                cursor["activeRecordWindowSha256"] = checkpoint["activeRecordWindowSha256"]
            if checkpoint.get("activeMediaWindowSha256"):
                cursor["activeMediaWindowSha256"] = checkpoint["activeMediaWindowSha256"]
            coverage = {key: checkpoint[key] for key in ("visitedRecords", "processedRecords", "rejectedRecords", "processedBytes")}
            coverage.update(expectedRecords=checkpoint.get("expectedRecords"), sourceStreamExhausted=False,
                sourceContentReverifiedSha256=None)
            paged = make_checkpoint_binding_v3(schedule=checkpoint["learningSchedule"],
                schedule_sha256_value=checkpoint["learningScheduleSha256"], neural_state_sha256=binding["parameterChecksum"],
                checkpoint_sequence=checkpoint["commitSequence"], cursor=cursor, coverage=coverage,
                vector_generation=vector, index_generation=index)
            checkpoint["pagedCheckpointBinding"] = paged
            checkpoint["pagedCheckpointBindingSha256"] = checkpoint_binding_sha256(paged)
        else:
            checkpoint["committedGeneration"] = _copy(binding)
            checkpoint["committedGenerationSha256"] = hashlib.sha256(canonical(binding)).hexdigest()
    brain.ingestion_joint_generation = {"format": JOINT_FORMAT, "version": 1,
        "binding": _copy(binding), "sources": {key: {"commitSequence": value["commitSequence"],
            "cursorSha256": hashlib.sha256(canonical(value)).hexdigest()}
            for key, value in brain.ingestion_checkpoints.items()}}


def validate_ingestion_joint(brain, metadata, binding):
    validate_ingestion_binding(binding)
    joint = metadata.get("ingestion_joint_generation")
    if not brain.ingestion_checkpoints:
        if joint is not None: raise UltraCompleteStateError("Ultra source joint generation has no retained cursor")
        return
    expected = {"format": JOINT_FORMAT, "version": 1, "binding": binding,
        "sources": {key: {"commitSequence": value["commitSequence"],
            "cursorSha256": hashlib.sha256(canonical(value)).hexdigest()}
            for key, value in brain.ingestion_checkpoints.items()}}
    if joint != expected: raise UltraCompleteStateError("Ultra source cursor/joint generation differs from its globally committed state")
    vector, index = paged_source_generations(binding["memory"])
    from .ingestion_schedule_v3 import validate_checkpoint_binding_v3
    for checkpoint in brain.ingestion_checkpoints.values():
        if checkpoint.get("neuralStateChecksum") != binding["parameterChecksum"]:
            raise UltraCompleteStateError("Ultra source cursor learned hash differs from its actual restored state")
        if checkpoint.get("formatVersion") == 3:
            validate_checkpoint_binding_v3(checkpoint["pagedCheckpointBinding"], checkpoint["pagedCheckpointBindingSha256"],
                schedule=checkpoint["learningSchedule"], schedule_sha256_value=checkpoint["learningScheduleSha256"],
                source_manifest_sha256=checkpoint["sourceManifestSha256"], parser_manifest_sha256=checkpoint["parserManifestSha256"],
                source_content_sha256=checkpoint["contentHash"], neural_state_sha256=binding["parameterChecksum"],
                vector_generation=vector, index_generation=index)
        elif checkpoint.get("committedGeneration") != binding:
            raise UltraCompleteStateError("Ultra source cursor lost its exact committed host state")


def _source_view(brain):
    result = {name: brain.__dict__[name] for name in _SOURCE_FIELDS if name in brain.__dict__}
    if result.get("unlearningSourceFence") is None: result.pop("unlearningSourceFence", None)
    if not result.get("_completed_idle_speech"): result.pop("_completed_idle_speech", None)
    if not result.get("_completed_idle_handoffs"): result.pop("_completed_idle_handoffs", None)
    if result.get("_ultra_metadata_identity_provenance") is None: result.pop("_ultra_metadata_identity_provenance", None)
    result["config"] = brain.config.to_dict()
    result["recentTokenActivity"] = brain.recent_token_activity.metadata(brain.recent_token_context)
    result["activityClock"] = brain._owned_activity_clock().snapshot()
    if brain.decoder.__dict__.get("_nap_memory_present") is True:
        from .nap_state import capture_nap_state
        result["nap_state"] = capture_nap_state(brain)
    return result


def _disk_head(directory):
    try: descriptor = directory.open("brain.json")
    except FileNotFoundError: return None
    try:
        info, digest = os.fstat(descriptor), hashlib.sha256()
        while True:
            data = os.read(descriptor, 65536)
            if not data: break
            digest.update(data)
        return info.st_dev, info.st_ino, info.st_size, digest.digest()
    finally: os.close(descriptor)


class UltraCompleteState:
    def __init__(self, brain):
        host = brain.__dict__.get("_ultra_native_host")
        if (brain.config.hardware_tier != "ultra-workstation" or type(host) is not UltraNativeBrainHost
                or host.result is None or host.result._closed or type(brain.memory) is not UltraNeuralSubstrate
                or host.result.module.memory is not brain.memory or host.result.substrate_owners != (brain.memory,)
                or any(getattr(brain, name) is not getattr(host.result.module, name) for name in MODULE_NAMES)):
            raise UltraCompleteStateError("complete Ultra persistence requires the actual same-domain native forest and memory")
        self.brain, self.host, self.resources = brain, host, host.resources
        self._lock, self._busy, self._closed, self._committed = threading.RLock(), False, False, False
        self._retired, self._stores = [], []
        self.last_receipt = None
        directory = brain.engine_path / "ultra-state"
        directory.mkdir(mode=0o700, exist_ok=True)
        try:
            self.neural_store = self._store(directory / "neural", host.pool.owner_scope)
            self.memory_store = self._store(directory / "memory", brain.memory.owner_id)
            self.host_store = self._store(directory / "host", "brain-ultra-complete:" + hashlib.sha256(brain.brain_id.encode()).hexdigest())
            neural_root, self.neural_modules = _roots(tuple(getattr(brain, name) for name in MODULE_NAMES))
            self.neural = UltraNativeNeuralState(neural_root, self.neural_store, resources=self.resources.hooks())
        except BaseException:
            self.close(); raise

    def _store(self, path, scope):
        value = UltraStateStore(path, scope, metadata_budget_bytes=8 * 1024 * 1024,
            payload_budget_bytes=_MAX, chunk_bytes=65536, max_depth=128, max_nodes=1000000,
            reserve=self.resources.reserve_ram, reserve_spill=self.resources.reserve_spill)
        self._stores.append(value)
        return value

    def _retain(self, value, method="release"):
        if value is not None: self._retired.append((value, method))

    def retry_cleanup(self):
        if self._busy: raise RuntimeError("complete Ultra cleanup cannot reenter publication")
        while self._retired:
            value, method = self._retired[0]
            try: getattr(value, method)()
            except BaseException as error: raise UltraCompleteCleanupError(self, committed=self._committed, cause=error) from error
            self._retired.pop(0)
        if hasattr(self, "neural"): self.neural.retry_cleanup()
        for store in self._stores: store.retry_disk_commits()

    def _publish(self, metadata, validate, before, committed, *, publication_state=None):
        from .ultra_complete_atomic import publish_complete_json
        from .chat_finalization_checkpoint import acknowledge_replaced_finalization_checkpoint
        def acknowledge():
            self._committed = True
            acknowledge_replaced_finalization_checkpoint(self)
            committed()
        return publish_complete_json(self.brain.engine_path, metadata, validate, before, acknowledge,
            resources=self.resources, retain=self._retain, root=self.brain, publisher_owner=self,
            publication_state=publication_state)

    def save_checkpoint(self, *, reuse_substrate_generation=False, commit_callback=None, _group=None):
        if type(reuse_substrate_generation) is not bool: raise TypeError("Ultra substrate reuse flag must be boolean")
        if _group is not None:
            from .ultra_complete_group import UltraCompleteStateGroup
            if type(_group) is not UltraCompleteStateGroup or not _group.is_staging(self):
                raise UltraCompleteStateError("component checkpoint requires its actual retained group stage")
        with self._lock:
            if self._closed or self._busy and _group is None: raise RuntimeError("complete Ultra state is closed or publishing")
            if _group is None: self.retry_cleanup()
            self._busy, self._committed = True, False
            brain, host = self.brain, self.host
            original, clock, paused_before = None, None, True
            early_sources = publication_state = None
            try:
                if getattr(brain, "_connected_regions", None) is not None:
                    raise UltraCompleteStateError("Ultra connected checkpoints need their explicit multi-domain component protocol")
                if host.result.module.memory is not brain.memory:
                    raise UltraCompleteStateError("Ultra plain memory was replaced outside its owned native lifetime")
                from .ultra_complete_pending import (pending_source, pending_field, guard_idle_source,
                    bind_pending_metadata, publish_idle_reference, idle_completion_source, validate_idle_completion_source)
                idle_completion = idle_completion_source(brain)
                pending_execution = pending_source(brain)
                guard_idle_source(brain, pending_execution)
                from .chat_finalization import require_finalization_save_boundary
                require_finalization_save_boundary(brain)
                if pending_execution is None or pending_field(pending_execution) != "ultra_execution":
                    from .execution_checkpoint import ExecutionCheckpointStore
                    durable = ExecutionCheckpointStore(brain.engine_path, brain.brain_id, policy=brain.resource_policy).current()
                    if durable is not None and durable.get("status") == "suspended" and not any(
                            receipt.get("turnId") == durable["frontier"]["turnId"]
                            and receipt.get("inputSha256") == durable["frontier"]["inputSha256"]
                            for receipt in getattr(brain, "completed_chat_turns", ())):
                        if _group is not None:
                            from .ultra_inherited_execution import UltraInheritedExecutionDelegation
                            delegation = brain.__dict__.get("_ultra_inherited_execution_delegation")
                            if type(delegation) is not UltraInheritedExecutionDelegation:
                                raise UltraCompleteStateError("paused connected component needs its exact inherited-execution custody delegation")
                            delegation.require_child_save(brain, _group)
                        else:
                            if pending_execution is not None:
                                raise UltraCompleteStateError("idle speech cannot replace an unresolved durable chat cursor")
                            from .ultra_checkpoint_noop import reuse_unchanged_suspended_parent
                            return reuse_unchanged_suspended_parent(self, durable, commit_callback=commit_callback)
                from .ultra_working_continuation import working_owner
                accepted_working = working_owner(brain, create=False)
                accepted_activity_ids = set() if accepted_working is None else set(accepted_working.owned_activity_ids())
                if _group is not None: accepted_activity_ids.update(_group.activity_ids)
                activities = {id(value): value for region in host.result.cortical_regions
                    for value in tuple(region._native_activity_owners) if not value._closed}
                if set(activities) - accepted_activity_ids and pending_execution is None:
                    raise UltraCompleteStateError("live Ultra invocation activity must suspend through its exact typed execution cursor before checkpoint")
                if pending_execution is not None:
                    if ((_group is None and set(activities) != set(pending_execution.owned_activity_ids()) | accepted_activity_ids)
                            or (_group is not None and set(activities) - (set(pending_execution.owned_activity_ids()) | accepted_activity_ids))):
                        raise UltraCompleteStateError("Ultra checkpoint has ambiguous invocation/private-branch activity outside its suspended cursor")
                # A reuse request is an optimization only. Complete Ultra
                # snapshots always stage a full same-boundary memory pointer;
                # immutable content blobs are deduplicated by the actual Store.
                from .ultra_live_clock import complete_live_clock_source
                if _group is not None: live_clocks = _group.clock_source(self)
                else:
                    early_sources = ExitStack()
                    # The actual single-owner serialization lock must survive
                    # its Python save frame when candidate fate is unknown.
                    early_sources.enter_context(self._lock)
                    live_clocks = complete_live_clock_source(early_sources, brain)
                from datetime import datetime, timezone
                brain.updated_at = datetime.now(timezone.utc).isoformat()
                clock = brain._owned_activity_clock()
                paused_before = clock.paused
                clock.pause()
                if _group is not None and not paused_before: _group.resume_clock_after_close(self, clock)
                brain.paged_working_memory.persist_activity_baseline()
                brain._drain_packed_stability_events()
                brain.conversation.backfill(brain.messages, brain.traces)
                with _Directory.root(brain.engine_path) as directory: old_head = _disk_head(directory)
                revisions = [pointer.revision for store in self._stores if (pointer := store.current_pointer()) is not None]
                accepted_parent = brain.__dict__.get("ultra_state_manifest")
                if accepted_parent is not None:
                    revisions.append(_pointer(accepted_parent["pointer"], self.host_store.owner_scope).revision)
                revision = max(revisions, default=-1) + 1
                if revision > _MAX: raise UltraCompleteStateError("Ultra complete checkpoint revision exhausted")
                from .ultra_complete_commit import CompletePublicationScope, prepare_complete_publication
                with (_group.component_scope(self) if _group is not None else CompletePublicationScope(self)) as scopes:
                    from .ultra_complete_device import checkpoint_source_fence, enter_checkpoint_validation_windows
                    scopes.enter_context(checkpoint_source_fence(brain, host, self.neural, accepted_working))
                    accepted_boundary, accepted_state = None, None
                    if _group is not None:
                        grouped_accepted, accepted_boundary, accepted_state = _group.source(self)
                        if grouped_accepted is not accepted_working:
                            raise UltraCompleteStateError("accepted component owner changed after group source capture")
                    elif accepted_working is not None:
                        from .ultra_working_state import capture_working_state
                        # Portable activity needs a read lease; acquire it
                        # before the exclusive all-neural snapshot, retaining
                        # the accepted-owner fence through the final CAS.
                        accepted_boundary = scopes.enter_context(accepted_working.save_boundary())
                        accepted_state = scopes.enter_context(capture_working_state(accepted_boundary,
                            resources=self.resources.hooks(), chunk_bytes=self.host_store.chunk_bytes))
                    if _group is None:
                        receipt = scopes.enter_context(host.result.registry_domain._execution_gate.exclusive("snapshot"))
                        receipts = {id(host.result.registry_domain): receipt}
                    else:
                        receipts = dict(_group.receipts)
                        host.result.registry_domain._execution_gate.validate_receipt(receipts.get(id(host.result.registry_domain)), "snapshot")
                    memory_holder = []
                    def before_neural_fence():
                        boundary = scopes.enter_context(brain.memory.save_boundary(_before_fence=brain.parameter_checksum))
                        memory_holder.append(boundary)
                        return boundary.before_fence_result
                    neural = scopes.enter_context(self.neural.save_boundary(_execution_receipts=receipts,
                        _before_fence=before_neural_fence))
                    memory = memory_holder[0]
                    parameter_checksum = neural.before_fence_result
                    activity = scopes.enter_context(host_activity_boundary(brain, host, resources=self.resources.hooks()))
                    replay = scopes.enter_context(sqlite_source_boundary(brain.replay, "replay", resources=self.resources.hooks()))
                    working = scopes.enter_context(sqlite_source_boundary(brain.paged_working_memory, "working", resources=self.resources.hooks()))
                    neural_receipt = neural.save_streamed(revision)
                    memory_pointer = memory.save(self.memory_store, revision)
                    neural_pointer = _pointer(neural_receipt["pointer"], host.pool.owner_scope)
                    brain.mutable_state_manifest = neural_component(neural_pointer)
                    brain.memory.persistence_manifest = memory_component(memory_pointer, brain.memory)
                    binding = {"format": SOURCE_BINDING, "version": 1, "neural": brain.mutable_state_manifest,
                        "memory": brain.memory.persistence_manifest, "parameterChecksum": parameter_checksum,
                        "replay": _sql_reference(replay.capture()), "working": _sql_reference(working.capture())}
                    bind_ingestion(brain, binding)
                    brain.resource_pause = None
                    metadata_lease = self.resources.hooks().acquire(
                        16 * 1024 * 1024 + metadata_bound(_source_view(brain)) * 12,
                        "Ultra exact source histories and complete metadata capture")
                    scopes.callback(lambda: self._retain(metadata_lease))
                    metadata = brain._metadata()
                    if brain.decoder.__dict__.get("_nap_memory_present") is True:
                        from .nap_state import capture_nap_state
                        nap_state = capture_nap_state(brain)
                        if nap_state is not None: metadata["nap_state"] = nap_state
                    clocks_record = live_clocks.capture()
                    if clocks_record is not None: metadata["ultra_live_observation_clocks"] = clocks_record
                    if _group is not None:
                        from .ultra_inherited_execution import UltraInheritedExecutionDelegation, DELEGATION_FIELD
                        delegation = brain.__dict__.get("_ultra_inherited_execution_delegation")
                        if type(delegation) is UltraInheritedExecutionDelegation:
                            metadata[DELEGATION_FIELD] = delegation.current_retirement_record(brain, _group)
                    # These ordinary-tier display retention limits are not a
                    # complete native source/history checkpoint boundary.
                    for name in ("completed_ingestions", "completed_chat_turns", "completed_chat_slow_learning"):
                        metadata[name] = _copy(getattr(brain, name, []))
                    validate_retained_host_metadata(metadata, config=brain.config,
                        human_id=getattr(getattr(brain, "tokenizer", None), "human_id", None))
                    from .ultra_native_identity import native_identity, native_namespace
                    metadata["nativeIdentity"] = native_identity(host.native_identity_owner)
                    if host.pool.owner_scope != native_namespace(metadata["nativeIdentity"]):
                        raise UltraCompleteStateError("Ultra construction identity changed outside its native host")
                    if brain.__dict__.get("_ultra_runtime_identity_rebind") is not None:
                        from .ultra_identity_rebind import validate_rebind
                        metadata["runtimeIdentityRebind"] = _copy(validate_rebind(brain._ultra_runtime_identity_rebind,
                            brain_id=brain.brain_id))
                    from .ultra_identity_provenance import FIELD, IdentityProofBoundary, validate_provenance
                    if brain.__dict__.get("_ultra_execution_identity_provenance") is not None:
                        metadata[FIELD] = _copy(brain._ultra_execution_identity_provenance)
                    validate_provenance(metadata)
                    proof_boundary = scopes.enter_context(IdentityProofBoundary(brain.engine_path, metadata,
                        resources=self.resources, retain=self._retain))
                    from .ultra_metadata_identity import FIELD as METADATA_PROOF, MetadataIdentityProofBoundary
                    if brain.__dict__.get("_ultra_metadata_identity_provenance") is not None:
                        metadata[METADATA_PROOF] = _copy(brain._ultra_metadata_identity_provenance)
                    metadata_proofs = scopes.enter_context(MetadataIdentityProofBoundary(brain.engine_path, metadata,
                        resources=self.resources, retain=self._retain))
                    from .ultra_native_growth import capture_growth_history
                    from .ultra_native_growth_journal import encode_record
                    metadata["ultra_growth_history"] = capture_growth_history(brain.decoder)
                    from .ultra_native_router_geometry import capture_router_geometry, router_geometry_signature
                    router_before = router_geometry_signature(brain)
                    geometry = capture_router_geometry(brain)
                    if geometry is not None: metadata["ultra_router_geometry"] = geometry
                    from .ultra_native_geometry import capture_geometry_timeline, geometry_timeline_signature
                    timeline_before = geometry_timeline_signature(brain)
                    timeline = capture_geometry_timeline(brain)
                    if timeline is not None: metadata["ultra_geometry_timeline"] = timeline
                    domain = host.result.registry_domain
                    growth_before = hashlib.sha256(canonical([domain._growth_counter,
                        [encode_record(record) for record in domain._growth_history]])).digest()
                    metadata["files"] = {"ultraState": "ultra-state/host", "neuralState": "ultra-state/neural",
                        "substrate": "ultra-state/memory", "replay": "state/replay.sqlite3",
                        "conversation": "conversation.sqlite3", "events": "events.sqlite3",
                        "origin": "origin/", "snapshots": "snapshots/", "artifacts": "artifacts/"}
                    from .ultra_whole_brain_catalog import publish_ultra_whole_brain_catalog
                    source_guards = []
                    def hold_source_guard(guard):
                        retained = scopes.enter_context(guard)
                        source_guards.append(retained)
                        return retained
                    metadata["whole_brain_catalog"] = publish_ultra_whole_brain_catalog(brain, metadata, brain.engine_path,
                        neural_store=self.neural_store, memory_store=self.memory_store,
                        neural_boundary=neural, memory_boundary=memory, resources=self.resources, retain=self._retain,
                        _hold_source_guard=hold_source_guard)
                    source_before = hashlib.sha256(canonical(_source_view(brain))).digest()
                    conversation_before = brain.conversation.integrity()
                    from .ultra_checkpoint_noop import FIELD as LIVE_BOUNDARY, live_boundary_record, source_boundary_sha256
                    metadata[LIVE_BOUNDARY] = live_boundary_record(source_boundary_sha256(_source_view(brain)), conversation_before)
                    if pending_execution is not None:
                        bind_pending_metadata(pending_execution, brain, binding, metadata)
                    # brain.json is JSON, so make the immutable parent's copy
                    # exactly that same list/object representation as well.
                    # Typed binary activity retains its own tuple protocols.
                    metadata = json.loads(canonical(metadata))
                    state = {"format": FORMAT, "version": VERSION, "brainId": brain.brain_id,
                        "revision": revision, "neural": neural_pointer.record(), "memory": memory_pointer.record(),
                        "metadata": metadata, "activity": activity.capture(), "binding": binding,
                        "replay": replay.capture(), "working": working.capture(),
                        "acceptedWorking": accepted_state,
                        "freshAttentionPendingClear": bool(brain._fresh_attention_paged_clear_pending)}
                    def validate():
                        proof_boundary.validate()
                        metadata_proofs.validate()
                        if (brain.__dict__.get("_ultra_native_host") is not host or host.result.module.memory is not brain.memory
                                or any(getattr(brain, name) is not getattr(host.result.module, name) for name in MODULE_NAMES)):
                            raise UltraCompleteStateError("application aliases changed from the actual held native forest")
                        neural.validate(); memory.validate(); activity.validate(); replay.validate(); working.validate()
                        live_clocks.validate()
                        for guard in source_guards: guard.validate()
                        live_activity_ids = {id(value) for region in host.result.cortical_regions
                            for value in tuple(region._native_activity_owners) if not value._closed}
                        if live_activity_ids != set(activities):
                            raise UltraCompleteStateError("Ultra invocation ownership changed before complete publication")
                        if brain.__dict__.get("_ultra_working_continuation") is not accepted_working:
                            raise UltraCompleteStateError("Ultra accepted working owner changed before complete publication")
                        if accepted_boundary is not None: accepted_boundary.validate()
                        if native_identity(host.native_identity_owner) != metadata["nativeIdentity"]:
                            raise UltraCompleteStateError("Ultra immutable construction identity changed before publication")
                        if (hashlib.sha256(canonical(_source_view(brain))).digest() != source_before
                                or brain.memory.persistence_manifest != binding["memory"]
                                or hashlib.sha256(canonical([domain._growth_counter,
                                    [encode_record(record) for record in domain._growth_history]])).digest() != growth_before
                                or router_geometry_signature(brain) != router_before
                                or geometry_timeline_signature(brain) != timeline_before
                                or brain.conversation.integrity() != conversation_before):
                            raise UltraCompleteStateError("Ultra exact host/source/conversation frontier changed before global CAS")
                        if pending_execution is not None: pending_execution.validate()
                        validate_idle_completion_source(brain, idle_completion, metadata)
                    bound = metadata_bound(state)
                    # This is explicit RCC-admitted metadata, not a history
                    # truncation or hard source count limit.
                    self.host_store.metadata_budget_bytes = max(self.host_store.metadata_budget_bytes, bound)
                    enter_checkpoint_validation_windows(scopes, brain, accepted_boundary, neural, activity, pending_execution)
                    parent = self.host_store.save(state, revision, validate_source=validate)
                    parent_record = {"format": FORMAT, "version": VERSION, "pointer": parent.record(),
                        "metadataSha256": hashlib.sha256(canonical(metadata)).hexdigest()}
                    published_metadata = dict(metadata, ultra_state=parent_record)
                    from .chat_finalization_checkpoint import stage_complete_finalization_checkpoint
                    stage_complete_finalization_checkpoint(self, parent_record, group=_group)
                    registration = {"state": state, "metadata": published_metadata, "parent": parent_record,
                        "neuralBoundary": neural, "memoryBoundary": memory, "validate": validate}
                    last_receipt = {"format": FORMAT + "-receipt", "version": 1,
                        "committed": True, "pointer": parent_record, "revision": revision,
                        "allSixNativeModules": True, "plainNativeMemory": True,
                        "hostActivity": True, "privateRngOnly": True, "exactReplayAndWorkingRows": True,
                        "parameterChecksum": parameter_checksum, "wholeBrainCapabilityVerified": False}
                    publication_state = prepare_complete_publication(self, group=_group, scopes=scopes,
                        early_sources=early_sources, clock=clock, paused_before=paused_before,
                        parent=parent_record, metadata=published_metadata, pending=pending_execution,
                        memory=memory, live_clocks=live_clocks, register=registration, last_receipt=last_receipt)
                    def committed():
                        publication_state.known_replacement()
                        # Original normal callback order is preserved. The
                        # resolver NEVER replays this arbitrary caller tail.
                        publication_state.initial_callback(commit_callback)
                    from .root_metadata_publication import observe_root_metadata_publication
                    with observe_root_metadata_publication(brain, publication_state.observed,
                            publisher_owner=self, parent=parent_record) as observation:
                        publication_state.bind_observation(observation)
                        self._publish(published_metadata, validate, old_head, committed, publication_state=publication_state)
                    publication_state.register_component()
                    publication_state.normal_return()
                return self.last_receipt
            except BaseException as error:
                original = error
                retirement = getattr(error, "retirement_owner", None)
                if retirement is not None and retirement is not self and retirement is not publication_state:
                    method = "retry_cleanup" if callable(getattr(retirement, "retry_cleanup", None)) else "close" if callable(getattr(retirement, "close", None)) else "release"
                    self._retain(retirement, method)
                if self._committed and not getattr(error, "committed", False):
                    raise UltraCompleteCleanupError(self, committed=True, cause=error) from error
                raise
            finally:
                try:
                    if _group is None and publication_state is not None:
                        if not publication_state.needs_scope(): publication_state.finish_single_exit()
                    elif _group is None:
                        self._busy = False
                        if clock is not None and not paused_before: clock.resume()
                        if early_sources is not None: early_sources.close()
                        self.retry_cleanup()
                except BaseException as cleanup:
                    retirement = getattr(cleanup, "retirement_owner", None)
                    if retirement is not None and retirement is not self and retirement is not publication_state:
                        self._retain(retirement, "retry_cleanup" if callable(getattr(retirement, "retry_cleanup", None)) else "close")
                    if original is not None: cleanup.operation_error = original
                    if self._committed and not getattr(cleanup, "committed", False):
                        raise UltraCompleteCleanupError(self, committed=True, cause=cleanup) from cleanup
                    raise

    def close(self):
        with self._lock:
            from .ultra_inherited_imagination_observation import require_inherited_artifact_retirement
            require_inherited_artifact_retirement(self.brain)
            if self._busy: raise RuntimeError("cannot close active complete Ultra checkpoint")
            if self._closed: return
            self.retry_cleanup()
            if hasattr(self, "neural"): self.neural.close()
            for store in reversed(self._stores): store.close()
            resident = getattr(self, "_resident_activity_lease", None)
            if resident is not None:
                # Explicit unload invalidates the live host, not its immutable
                # saved state. Release the owned tensor references before the
                # admission lease; a source fixture/caller may still retain
                # independent views with its own appropriate lifetime.
                self.brain.liquid_state = None
                self.brain.working_memory = []
                self.brain.memory_lifecycle.afterimage_vectors = []
                for name in ("_starter_action_language_cache", "_starter_action_internal_cache", "_starter_action_target_cache"):
                    setattr(self.brain, name, None)
                try: resident.release()
                except BaseException as error:
                    self._retain(resident)
                    raise UltraCompleteCleanupError(self, committed=self._committed, cause=error) from error
                self._resident_activity_lease = None
            self._closed = True


def owned_complete_state(brain):
    value = brain.__dict__.get(_OWNER_FIELD)
    from .ultra_connected_host import UltraConnectedBrainHost
    from .ultra_connected_complete import UltraConnectedCompleteState
    expected = UltraConnectedCompleteState if type(brain.__dict__.get("_ultra_native_host")) is UltraConnectedBrainHost else UltraCompleteState
    if value is None:
        value = expected(brain)
        brain.__dict__[_OWNER_FIELD] = value
    if type(value) is not expected or value.brain is not brain:
        raise UltraCompleteStateError("complete Ultra checkpoint owner was replaced")
    return value


def is_ultra_metadata(metadata):
    config = metadata.get("config") if isinstance(metadata, Mapping) else None
    return isinstance(config, Mapping) and config.get("hardware_tier") == "ultra-workstation"


def validate_parent(metadata, brain_id=None):
    value = metadata.get("ultra_state")
    if (type(value) is not dict or set(value) != {"format", "version", "pointer", "metadataSha256"}
            or value["format"] != FORMAT or type(value["version"]) is not int or value["version"] != VERSION
            or not _sha(value["metadataSha256"])):
        raise UltraCompleteStateError("Ultra brain has no complete authoritative native parent pointer")
    identifier = metadata.get("brain_id")
    if type(identifier) is not str or not identifier or brain_id is not None and identifier != brain_id:
        raise UltraCompleteStateError("Ultra parent belongs to another brain identity")
    from .ultra_native_identity import validate_native_identity, native_namespace
    identity = validate_native_identity(metadata.get("nativeIdentity"))
    if component_pointer(metadata.get("mutable_state"), NEURAL_COMPONENT).owner_scope != native_namespace(identity):
        raise UltraCompleteStateError("Ultra parent construction identity differs from its actual learned namespace")
    pointer = _pointer(value["pointer"], "brain-ultra-complete:" + hashlib.sha256(identifier.encode()).hexdigest())
    body = {key: item for key, item in metadata.items() if key != "ultra_state"}
    from .ultra_identity_rebind import validate_rebind
    validate_rebind(body.get("runtimeIdentityRebind"), brain_id=identifier)
    from .ultra_identity_provenance import validate_provenance
    validate_provenance(body)
    from .ultra_metadata_identity import validate_metadata_identity_provenance
    validate_metadata_identity_provenance(body)
    if hashlib.sha256(canonical(body)).hexdigest() != value["metadataSha256"]:
        raise UltraCompleteStateError("Ultra brain.json metadata differs from its globally committed parent hash")
    from .ultra_pending_ownership import validate_native_pending_ownership
    validate_native_pending_ownership(body)
    return pointer, body


def validate_retained_host_metadata(metadata, *, config, human_id=None):
    """One read-only host-shape guard before writing or restoring a parent.

    Do not publish a host list as an empty mapping and later reinterpret it.
    Detailed source receipts, graph pointers and cryptographic bindings still
    require their existing independent strict restore validators.
    """
    for name in ("training_sources", "completed_chat_slow_learning", "installed_modality_packs",
            "accepted_chat_inputs", "pending_chat_slow_learning", "completed_chat_turns", "completed_ingestions"):
        if type(metadata.get(name, [])) is not list:
            raise UltraCompleteStateError("Ultra retained host list is invalid: " + name)
    for name in ("modality_training", "ingestion_checkpoints"):
        if type(metadata.get(name, {})) is not dict:
            raise UltraCompleteStateError("Ultra retained host mapping is invalid: " + name)
    from .teach_fact import validated_teach_receipts
    validated_teach_receipts(metadata.get("teach_fact_receipts"), metadata.get("brain_id"))
    counters = metadata.get("counters")
    if type(counters) is not dict or any(type(key) is not str or type(value) is not int or value < 0
            for key, value in counters.items()):
        raise UltraCompleteStateError("Ultra event counters are invalid")
    recent = metadata.get("recent_token_context")
    if (type(recent) is not list or len(recent) > config.max_seq_len
            or any(type(value) is not int or not 0 <= value < config.vocab_size for value in recent)):
        raise UltraCompleteStateError("Ultra exact context cannot be cropped or reinterpreted to load")
    context = metadata.get("current_context")
    if (type(context) is not dict or type(context.get("tokenCount")) is not int
            or not 0 <= context["tokenCount"] <= config.max_seq_len):
        raise UltraCompleteStateError("Ultra current exact context does not fit the selected runtime allocation")
    if human_id is not None:
        from .recent_token_activity import RecentTokenActivity
        RecentTokenActivity.from_state(metadata.get("recent_token_activity"), recent, human_id=human_id)


def _restore_teach_fact_receipts(brain, metadata):
    from .teach_fact import validated_teach_receipts
    brain.teach_fact_receipts = validated_teach_receipts(metadata.get("teach_fact_receipts"), brain.brain_id)


def _restore_host_metadata(brain, metadata, *, binding, _connected_plan=None):
    """Restore the real common host fields without legacy tensor load paths.

    Malformed records reject rather than being filtered, shortened, assigned
    replacement IDs or treated as completed work. Original source/turn/job
    identities and byte cursors are copied exactly after their normal guards.
    """
    validate_retained_host_metadata(metadata, config=brain.config, human_id=brain.tokenizer.human_id)
    cls = type(brain)
    from .ultra_identity_rebind import validate_rebind
    brain._ultra_runtime_identity_rebind = _copy(validate_rebind(metadata.get("runtimeIdentityRebind"), brain_id=brain.brain_id))
    from .ultra_identity_provenance import FIELD, validate_provenance
    brain._ultra_execution_identity_provenance = _copy(validate_provenance(metadata))
    from .ultra_metadata_identity import validate_metadata_identity_provenance
    brain._ultra_metadata_identity_provenance = _copy(validate_metadata_identity_provenance(metadata))
    for name in _SOURCE_FIELDS:
        if name in metadata and name not in {"mutable_state_manifest", "recent_token_context", "counters",
                "ingestion_checkpoints", "accepted_chat_inputs", "pending_chat_slow_learning"}:
            setattr(brain, name, _copy(metadata[name]))
    brain._whole_brain_catalog_lineage = _copy(metadata.get("whole_brain_catalog_lineage"))
    if metadata.get("connected_regions") is not None:
        from .ultra_connected_restore import UltraConnectedRestorePlan
        if type(_connected_plan) is not UltraConnectedRestorePlan:
            raise UltraCompleteStateError("Ultra connected state needs its explicit multi-domain restore, not the single-host loader")
        _connected_plan._require_live(brain._ultra_native_host)
        from .ultra_connected_regions import validate_native_connected_regions
        regions = validate_native_connected_regions(metadata["connected_regions"])
        if (metadata.get("connected_graph_states") is not None or brain._connected_graph_states is not None
                or canonical(brain._connected_regions.descriptor) != canonical(regions)
                or canonical(brain.decoder.layout()) != canonical(metadata.get("connected_layout"))):
            raise UltraCompleteStateError("connected native source wrapper/layout differs from its actual restored forest")
        from .connected_runtime import validate_runtime_adoption, validate_pending_ingestions
        from .connected_execution import validated_connected_executions
        brain.connected_runtime_adoption = validate_runtime_adoption(metadata.get("connected_runtime_adoption"))
        brain.connected_pending_ingestions = validate_pending_ingestions(metadata.get("connected_pending_ingestions"))
        brain.connected_executions = validated_connected_executions(metadata.get("connected_executions"))
    for name in ("training_sources", "completed_chat_slow_learning", "installed_modality_packs"):
        if type(metadata.get(name, [])) is not list:
            raise UltraCompleteStateError("Ultra retained host list is invalid: " + name)
        setattr(brain, name, _copy(metadata.get(name, [])))
    brain.ingestion_checkpoints = cls._validated_ingestion_checkpoints(metadata.get("ingestion_checkpoints"))
    brain.completed_ingestions = cls._validated_completed_ingestions(metadata.get("completed_ingestions"))
    brain.completed_chat_turns = cls._validated_completed_chat_turns(metadata.get("completed_chat_turns"))
    _restore_teach_fact_receipts(brain, metadata)
    from .distributed_seal import validate_distributed_training_seal
    brain.distributed_training_seal = validate_distributed_training_seal(metadata.get("distributed_training_seal"))
    from .app_observation import validate_frontier_head
    from .sparse_substrate_transfer import validate_sparse_transfer_head
    from .ultra_private_restore import refinement_head_for_brain
    brain.app_observation_frontier = validate_frontier_head(metadata.get("app_observation_frontier"))
    brain.sparse_transfer_head = validate_sparse_transfer_head(metadata.get("sparse_transfer_head"))
    brain.ultra_refinement_head = refinement_head_for_brain(brain, metadata.get("ultra_refinement_head"))
    accepted = metadata.get("accepted_chat_inputs", [])
    if type(accepted) is not list: raise UltraCompleteStateError("Ultra accepted source receipts are invalid")
    for value in accepted:
        if (type(value) is not dict or value.get("committed") is not True
                or type(value.get("turnId")) is not str or not value["turnId"]
                or not _sha(value.get("inputSha256")) or type(value.get("humanMessageId")) is not str or not value["humanMessageId"]
                or type(value.get("afterimageId")) is not str or type(value.get("createdAt")) is not str
                or type(value.get("attentionEpoch")) is not int or value["attentionEpoch"] < 0
                or "slowJobId" in value and not _sha(value["slowJobId"])):
            raise UltraCompleteStateError("Ultra accepted source receipt lost its original exact identity")
        if value.get("nativeAudioInput") is not None:
            from .native_audio_chat import validate_native_audio_receipt
            validate_native_audio_receipt(value["nativeAudioInput"], input_sha256=value["inputSha256"])
        if value.get("inputProvenance") is not None:
            from .app_chat_input import validate_app_input_provenance
            validate_app_input_provenance(value["inputProvenance"], input_sha256=value["inputSha256"])
    brain.accepted_chat_inputs = _copy(accepted)
    pending = metadata.get("pending_chat_slow_learning", [])
    if type(pending) is not list: raise UltraCompleteStateError("Ultra pending source jobs are invalid")
    from .ultra_episode_replay import validate_reference, validate_wave
    from .online_replay import validate_replay_cursor
    for value in pending:
        if (type(value) is not dict or not _sha(value.get("jobId")) or not _sha(value.get("inputSha256"))
                or type(value.get("humanMessageId")) is not str or not value["humanMessageId"]
                or value.get("evidenceRole", "human") not in {"human", "brain", "mcp-app"}
                or type(value.get("completedReplayPasses", 0)) is not int or value.get("completedReplayPasses", 0) < 0):
            raise UltraCompleteStateError("Ultra pending replay job lost its original source/cursor")
        validate_replay_cursor(value.get("replayCursor"))
        validate_reference(value.get("ultraEpisode"))
        if value.get("evidenceRole") == "mcp-app":
            from .app_chat_input import validate_app_input_provenance
            validate_app_input_provenance(value.get("inputProvenance"), input_sha256=value["inputSha256"])
    brain.pending_chat_slow_learning = _copy(pending)
    brain.unlearningSourceFence = _copy(metadata.get("unlearningSourceFence"))
    if metadata.get("ultra_replay_wave") is not None:
        brain.ultra_replay_wave = validate_wave(metadata["ultra_replay_wave"])
    counters = metadata.get("counters")
    if type(counters) is not dict or any(type(key) is not str or type(value) is not int or value < 0 for key, value in counters.items()):
        raise UltraCompleteStateError("Ultra event counters are invalid")
    brain.counters = dict(counters)
    recent = metadata.get("recent_token_context")
    if (type(recent) is not list or len(recent) > brain.config.max_seq_len
            or any(type(value) is not int or not 0 <= value < brain.config.vocab_size for value in recent)):
        raise UltraCompleteStateError("Ultra exact context cannot be cropped or reinterpreted to load")
    from .recent_token_activity import RecentTokenActivity
    brain.recent_token_context = list(recent)
    brain.recent_token_activity = RecentTokenActivity.from_state(metadata.get("recent_token_activity"), recent,
        human_id=brain.tokenizer.human_id)
    context = metadata.get("current_context")
    if type(context) is not dict or type(context.get("tokenCount")) is not int or not 0 <= context["tokenCount"] <= brain.config.max_seq_len:
        raise UltraCompleteStateError("Ultra current exact context does not fit the selected runtime allocation")
    brain.current_context = _copy(context)
    brain.fresh_attention_boundary = cls._validated_fresh_attention_boundary(metadata.get("fresh_attention_boundary"))
    # The Store2 memory already restores the exact per-ID attention overlay;
    # configuring a new overlay from a count-only header would erase it.
    if brain.memory.attention_overlay_metadata() != metadata.get("attention_overlay"):
        raise UltraCompleteStateError("Ultra restored native attention overlay differs from its committed owner")
    from .supplementary_capabilities import validated_capability_receipts
    brain.supplementary_capability_receipts = validated_capability_receipts(metadata.get("supplementary_capability_receipts"))
    from .activity_clock import ActivityClock
    brain.activity_clock = ActivityClock.from_state(metadata.get("activity_clock"))
    brain.activity_clock.pause()
    from .working_activity import checkpoint_wall_time
    brain.paged_working_memory.bind_activity_clock(lambda: brain._owned_activity_clock().now(),
        checkpoint_wall_at=checkpoint_wall_time(brain.updated_at))
    if "ultra_live_observation_clocks" in metadata:
        from .ultra_live_clock import UltraLiveObservationClocks
        brain._ultra_live_observation_clocks = UltraLiveObservationClocks.restore(metadata["ultra_live_observation_clocks"],
            owner_id=brain.brain_id, resources=brain._ultra_native_host.resources.hooks())
    saved_head = metadata.get("conversation")
    if type(saved_head) is not dict:
        raise UltraCompleteStateError("Ultra checkpoint has no retained conversation head")
    brain.conversation.integrity()
    brain.conversation.truncate_after_head(saved_head["headSequence"], saved_head["headSha256"])
    if brain.conversation.summary() != saved_head:
        raise UltraCompleteStateError("Ultra committed conversation ledger is incomplete")
    active_epoch, rows = brain._attention_epoch(), max(32, min(1000, int(brain.config.max_seq_len)))
    brain.messages = brain.conversation.recent_payloads("message", rows, attention_epoch=active_epoch)
    brain.traces = brain.conversation.recent_payloads("trace", min(200, rows), attention_epoch=active_epoch)
    brain.mutable_state_manifest = _copy(binding["neural"])
    brain.memory.persistence_manifest = _copy(binding["memory"])
    brain._paged_substrate_required = True
    from .ultra_complete_pending import adopt_idle_metadata
    adopt_idle_metadata(brain, metadata)
    validate_ingestion_joint(brain, metadata, binding)


def restore_complete_components(brain, state, *, plan, owner):
    """Restore a verified parent into its actual unpublished same-domain host.

    This can also be exercised with constructor-free tiny forests. It is not
    evidence that an app brain was created, loaded, trained or evaluated.
    """
    from .ultra_connected_restore import UltraConnectedRestorePlan
    connected = type(plan) is UltraConnectedRestorePlan
    expected = {"format", "version", "brainId", "revision", "neural", "memory", "metadata", "activity",
        "binding", "replay", "working", "acceptedWorking", "freshAttentionPendingClear"}
    if connected: expected.add("connected")
    if (type(state) is not dict or set(state) != expected or state["format"] != FORMAT
            or type(state["version"]) is not int or state["version"] != (2 if connected else VERSION)
            or state["brainId"] != brain.brain_id or type(state["revision"]) is not int
            or not 0 <= state["revision"] <= _MAX or type(state["freshAttentionPendingClear"]) is not bool):
        raise UltraCompleteStateError("complete Ultra parent state is invalid")
    if connected:
        plan._require_live(owner.host)
        from .ultra_connected_complete_header import validate_connected_complete_header
        if (canonical(validate_connected_complete_header(state["connected"], metadata=state["metadata"])) != canonical(plan.header)
                or canonical(owner.host.result.domain.descriptor()) != canonical(plan.header["ownership"])):
            raise UltraCompleteStateError("complete2 restore lost its exact current child/qualified source closure")
    neural_pointer = _pointer(state["neural"], owner.neural_store.owner_scope)
    memory_pointer = _pointer(state["memory"], owner.memory_store.owner_scope)
    from .ultra_identity_rebind import validate_child_revision
    validate_child_revision(state["metadata"], parent_revision=state["revision"], neural=neural_pointer, memory=memory_pointer)
    if state["metadata"].get("ultraMetadataPublication") is not None:
        from .ultra_metadata_history import UltraMetadataHistoryBoundary
        history = getattr(plan, "_metadata_publication_history", None)
        if (type(history) is not UltraMetadataHistoryBoundary or not history.active or history.state is not state
                or history.engine != Path(brain.engine_path) or history.store.owner_scope != owner.host_store.owner_scope):
            raise UltraCompleteStateError("metadata-only child revisions require their actual held complete ancestry proof")
        history.validate()
    if state["metadata"].get("ultra_metadata_identity_provenance") is not None:
        from .ultra_metadata_identity import MetadataIdentityProofBoundary
        proofs = getattr(plan, "_metadata_identity_proofs", None)
        if (type(proofs) is not MetadataIdentityProofBoundary or not proofs.active
                or proofs.engine != Path(brain.engine_path)
                or {key: value for key, value in proofs.metadata.items() if key != "ultra_state"} != state["metadata"]):
            raise UltraCompleteStateError("runtime identity restore needs its actual retained original Stop proof roots")
        proofs.validate()
    from .ultra_identity_provenance import IdentityProofBoundary
    with IdentityProofBoundary(brain.engine_path, state["metadata"], resources=owner.resources, retain=owner._retain):
        pass  # Reject missing/changed inherited authorship before any learned-state adoption.
    binding = validate_ingestion_binding(state["binding"])
    if (component_pointer(binding["neural"], NEURAL_COMPONENT) != neural_pointer
            or component_pointer(binding["memory"], MEMORY_COMPONENT) != memory_pointer
            or binding["replay"] != _sql_reference(state["replay"]) or binding["working"] != _sql_reference(state["working"])):
        raise UltraCompleteStateError("Ultra source host boundary differs from its child pointers")
    candidate, lease, adopted = None, None, False
    working_candidate, working_adopted, staged_working = None, False, None
    working_placement = None
    try:
        # This typed source is the current role/cadence authority. Install it
        # on the unpublished topology before restoring neural views, which
        # independently bind the same normalized masks in their saved state.
        from .nap_state import restore_nap_state
        restore_nap_state(brain, state["metadata"].get("nap_state"))
        values, growth_rng, constructor_rng, counter, lease = stage_activity(state["activity"], resources=owner.resources.hooks())
        candidate = UltraNeuralSubstrate.load(owner.memory_store, memory_pointer, resources=owner.resources.hooks(),
            growth_guard=brain._allow_substrate_growth, pool=owner.host.pool,
            paged_cache_parent=brain._live_paging_cache_directory / "restored-ultra-memory",
            reserve_spill=owner.resources.reserve_spill)
        owner.neural.restore(neural_pointer)
        plan.adopt_memory(owner.host, candidate)
        adopted = True
        for name, value in values.items(): setattr(brain, name, value)
        plan.adopt_generators(owner.host, growth_rng, constructor_rng, counter)
        plan.adopt_runtime_lineage(owner.host, state["metadata"])
        owner._resident_activity_lease = lease
        lease = None
        replay_status = restore_rows(brain.replay, state["replay"], resources=owner.resources.hooks(), reserve_spill=owner.resources.reserve_spill)
        working_status = restore_rows(brain.paged_working_memory, state["working"], resources=owner.resources.hooks(), reserve_spill=owner.resources.reserve_spill)
        _restore_host_metadata(brain, state["metadata"], binding=binding, _connected_plan=plan if connected else None)
        if state["metadata"].get("ultra_geometry_timeline") is not None:
            from .ultra_native_geometry import install_restored_history_geometry
            install_restored_history_geometry(brain, state["metadata"], restore_plan=plan)
        brain._fresh_attention_paged_clear_pending = state["freshAttentionPendingClear"]
        plan.prepare_target_host(brain,state["activity"])
        if state["acceptedWorking"] is not None:
            from .ultra_working_state import StagedWorkingState
            from .ultra_working_continuation import UltraWorkingContinuation
            pager = brain.decoder._working_pager() if callable(getattr(brain.decoder, "_working_pager", None)) else None
            staged_working = StagedWorkingState(state["acceptedWorking"], resources=owner.resources.hooks(), pager=pager)
            if getattr(brain, "device", torch.device("cpu")).type != "cpu":
                from .ultra_device_working_restore import UltraDeviceWorkingRestore
                working_placement = UltraDeviceWorkingRestore(brain.decoder, staged_working, resources=owner.resources.hooks())
                with working_placement as placement:
                    working_candidate = UltraWorkingContinuation.restore(brain.decoder, placement.record,
                        owner_id="working:" + brain.brain_id)
            else:
                working_candidate = UltraWorkingContinuation.restore(brain.decoder, staged_working.record,
                    owner_id="working:" + brain.brain_id)
            working_candidate.recent_pairs(brain.recent_token_context, brain.recent_token_activity)
            plan.adopt_working(owner.host, working_candidate)
            working_adopted = True
            staged_working.close(); staged_working = None
        checksum = brain.parameter_checksum()
        if checksum != binding["parameterChecksum"]:
            raise UltraCompleteStateError("Ultra restored complete learned hash differs from its immutable committed parent")
        refinement_status = None
        if brain.ultra_refinement_head is not None:
            plan._require_live(owner.host)
            head = brain.ultra_refinement_head
            root = Path(brain.engine_path) / "ultra-refinement"
            if root.is_symlink() or not root.is_dir():
                raise UltraCompleteStateError("Ultra refinement recovery lost its exact owner Store")
            pointers = tuple(StatePointer.from_record(head[name]) for name in ("evidence", "before", "after"))
            metadata_bytes = max((root / pointer.generation / "manifest.json").stat().st_size for pointer in pointers)
            recovery = UltraStateStore(root, head["ownerScope"], metadata_budget_bytes=max(8 * 1024 * 1024, metadata_bytes),
                payload_budget_bytes=_MAX, chunk_bytes=65536, max_depth=128, max_nodes=1000000,
                reserve=owner.resources.reserve_ram, reserve_spill=owner.resources.reserve_spill)
            owner._stores.append(recovery)
            for pointer in pointers:
                recovery.load(pointer, lazy=True)
            refinement_status = recovery.recover_current(max(pointers, key=lambda pointer: pointer.revision))
        brain._native_core_load_status = {"mode": "ultra-native-private-connected-complete2-restore" if connected else "ultra-native-private-same-domain-streamed-restore",
            "wholeLegacyTensorMapMaterialized": False, "processRngReadOrRestored": False,
            "neural": neural_pointer.record(), "memory": memory_pointer.record(),
            "replay": replay_status, "working": working_status,
            "refinementRecovery": refinement_status,
            "parameterChecksum": checksum, "brainCapabilityTested": False}
        return brain._native_core_load_status
    except BaseException as error:
        if staged_working is not None: owner._retain(staged_working, "close")
        if working_candidate is not None and not working_adopted: owner._retain(working_candidate, "close")
        for value in getattr(error, "ultra_sqlite_retirements", ()): owner._retain(value)
        retirement = getattr(error, "retirement_owner", None)
        if (retirement is not None and retirement is not owner and retirement is not staged_working
                and (working_adopted or retirement is not working_candidate)):
            method = "close" if callable(getattr(retirement, "close", None)) else "release"
            owner._retain(retirement, method)
        placement_retirement = getattr(error, "cleanup_retirement_owner", None)
        if (working_placement is not None and placement_retirement is working_placement
                and placement_retirement is not retirement):
            owner._retain(working_placement, "close")
        if candidate is not None and not adopted:
            # A lost cleanup acknowledgement after private root adoption must
            # not make both the host and this rollback close its new memory.
            if owner.host.result.module.memory is candidate:
                adopted = True
            else: owner._retain(candidate, "close")
        if lease is not None: owner._retain(lease)
        raise


def load_complete_brain(cls, storage_path, metadata, *, expected_brain_id=None, constructed=None, runtime_config=None,
        _private_parent_source=None):
    """Actual explicit-Ultra load branch; the public tier guard stays in force."""
    from .config import OmniConfig
    from .offload import ResourcePolicy
    from .brain import ENGINE_SCHEMA_VERSION
    pointer, body = validate_parent(metadata, expected_brain_id)
    if body.get("ultra_execution_delegation") is not None and _private_parent_source is None:
        raise UltraCompleteStateError("delegated CURRENT state belongs to its verified connected root queue, not a standalone brain")
    if (type(body.get("schema_version")) is not int or body["schema_version"] != ENGINE_SCHEMA_VERSION
            or body.get("release_format") != "stable-1.0" or body.get("format") != "omni-cortex-engine"):
        raise UltraCompleteStateError("unsupported complete Ultra engine schema/release format")
    engine = Path(storage_path).resolve() / "engine"
    # This intentionally continues to reject while the new tier is guarded.
    # No private restore token or old dictionary path bypasses config.validate.
    from .ultra_native_geometry import width_constructor_config
    config = OmniConfig.from_dict(width_constructor_config(body))
    if runtime_config is not None:
        from .runtime_load_config import apply_runtime_load_config
        minimum = max(len(body.get("recent_token_context", [])), int((body.get("current_context") or {}).get("tokenCount", 0)))
        config = apply_runtime_load_config(config, runtime_config, minimum_context_tokens=minimum)
    if _private_parent_source is not None:
        from .ultra_private_parent import UltraPrivateParentSource
        if type(_private_parent_source) is not UltraPrivateParentSource:
            raise UltraCompleteStateError("private parent loading needs exact source-issued shared-RCC custody")
        if runtime_config is not None: raise UltraCompleteStateError("private parent source geometry cannot be replaced by runtime UI settings")
        policy = _private_parent_source.require_loader(storage_path, metadata)
    else:
        policy = ResourcePolicy(engine, ram_reserve_bytes=config.ram_reserve_bytes, disk_reserve_bytes=config.disk_reserve_bytes,
        system_ram_share_percent=config.system_ram_share_percent, storage_bytes_per_second=config.storage_bytes_per_second,
        hardware_tier=config.hardware_tier, shared_resource_owner_id=body["brain_id"],
        shared_storage_pool_bytes=config.storage_pool_bytes, device_resource_settings=config.device_resource_settings)
    root = engine / "ultra-state" / "host"
    if root.is_symlink() or not root.is_dir(): raise UltraCompleteStateError("Ultra complete parent Store is missing")
    with _Directory.root(root) as directory, directory.child(pointer.generation) as generation:
        manifest_info = generation.stat("manifest.json")
        _regular(manifest_info)
        metadata_bytes = manifest_info.st_size
        if not 0 <= metadata_bytes <= _MAX: raise UltraCompleteStateError("Ultra parent metadata byte inventory is invalid")
    resources = UltraHostResources(policy)
    store = UltraStateStore(root, pointer.owner_scope, metadata_budget_bytes=max(8 * 1024 * 1024, metadata_bytes), reserve=resources.reserve_ram,
        reserve_spill=resources.reserve_spill, payload_budget_bytes=_MAX, max_depth=128, max_nodes=1000000)
    from .ultra_metadata_history import UltraMetadataReadCustody
    history_custody = UltraMetadataReadCustody(store, resources)
    try:
        state = store.load(pointer, lazy=True)
        if (type(state) is not dict or state.get("metadata") != body or state.get("brainId") != body["brain_id"]
                or state.get("revision") != pointer.revision):
            raise UltraCompleteStateError("Ultra parent Store and authoritative brain.json disagree")
        history = None
        if body.get("ultraMetadataPublication") is not None:
            from .ultra_metadata_history import UltraMetadataHistoryBoundary
            history = history_custody.scopes.enter_context(UltraMetadataHistoryBoundary(engine, metadata, state,
                store=store, resources=resources, retain=history_custody.retain))
        from .ultra_metadata_identity import MetadataIdentityProofBoundary
        metadata_proofs = history_custody.scopes.enter_context(MetadataIdentityProofBoundary(engine, metadata,
            resources=resources, retain=history_custody.retain))
        connected = body.get("ultra_connected") is not None
        if connected:
            from .ultra_connected_restore import verified_connected_restore_plan
            plan = verified_connected_restore_plan(brain_id=body["brain_id"], engine_path=engine, config=config, pointer=pointer,
                metadata=body, parent_source=_private_parent_source)
            plan._metadata_publication_history = history
            plan._metadata_identity_proofs = metadata_proofs
            brain = cls(body["brain_id"], storage_path, config, _loading_checkpoint=True, _ultra_connected_plan=plan)
        else:
            plan = verified_restore_plan(brain_id=body["brain_id"], engine_path=engine, config=config, pointer=pointer,
                native_identity=body["nativeIdentity"], parent_source=_private_parent_source)
            plan._metadata_publication_history = history
            plan._metadata_identity_proofs = metadata_proofs
            brain = cls(body["brain_id"], storage_path, config, _loading_checkpoint=True, _ultra_restore_plan=plan)
        if constructed is not None: constructed.append(brain)
        # Exact native growth history is replayed by its own typed adapter;
        # final counts alone cannot reconstruct opaque contact-owner identities.
        timeline = body.get("ultra_geometry_timeline")
        if timeline is not None and not connected:
            from .ultra_native_geometry import restore_geometry_timeline
            restore_geometry_timeline(brain, timeline, restore_plan=plan)
        elif not connected:
            from .ultra_native_growth import restore_growth_history
            restore_growth_history(brain.decoder, body.get("ultra_growth_history"), restore_plan=plan)
        if timeline is None:
            from .ultra_native_router_geometry import restore_router_geometry
            restore_router_geometry(brain, body.get("ultra_router_geometry"), restore_plan=plan)
            plan._router_geometry_restored = True
        elif connected and not plan._geometry_restored:
            raise UltraCompleteStateError("connected width timeline was not replayed before actual Composite construction")
        owner = owned_complete_state(brain)
        restore_complete_components(brain, state, plan=plan, owner=owner)
        brain.ultra_state_manifest = _copy(metadata["ultra_state"])
        owner.neural_store.recover_current(state["neural"])
        owner.memory_store.recover_current(state["memory"])
        owner.host_store.recover_current(pointer)
        if connected:
            from .ultra_inherited_execution import issue_inherited_execution_delegations
            issue_inherited_execution_delegations(brain, tuple(plan.sources))
        if history is not None: history.validate()
        metadata_proofs.validate()
        if connected:
            from .ultra_inherited_binding import reissue_loaded_ultra_selected_participants
            reissue_loaded_ultra_selected_participants(brain, plan)
        plan.finish()
        from .checkpoint_cache_anchor import note_verified_checkpoint_load
        note_verified_checkpoint_load(brain)
        if _private_parent_source is not None:
            brain.__dict__["_ultra_private_parent_source"] = _private_parent_source
        return brain
    finally:
        # The state's lazy leaves are consumed before closing this read handle;
        # actual restored page owners now own their independent native pins.
        history_custody.close()
