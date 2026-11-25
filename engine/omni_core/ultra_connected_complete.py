"""Actual connected complete2 publication over retained component owners.

Each parent keeps its own current complete state and an independent immutable
original execution source. Qualified neural3 bytes are composed from exact
held component snapshots; no family is recaptured under another fake fence.
"""
from __future__ import annotations
from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import threading
import uuid

from .ultra_complete_state import (UltraCompleteState, UltraCompleteStateError, UltraCompleteCleanupError,
    _OWNER_FIELD, _MAX, _copy, _pointer, _source_view, _disk_head, _sql_reference,
    neural_component, memory_component, bind_ingestion, validate_retained_host_metadata)
from .ultra_connected_complete_header import FIELD, FORMAT, VERSION, component_engine_path, validate_connected_complete_header
from .ultra_connected_host import UltraConnectedBrainHost
from .ultra_host_activity_state import canonical, metadata_bound, host_activity_boundary
from .ultra_held_fingerprint import UltraHeldFingerprintSources
from .ultra_native_brain_host import MODULE_NAMES
from .ultra_native_neural_state import UltraNativeNeuralState, _roots, component_neural_root
from .ultra_native_fingerprint import ultra_native_checksum
from .ultra_native_identity import native_identity
from .ultra_private_parent import UltraPrivateParentSource, stage_private_parent_source
from .ultra_sqlite_state import sqlite_source_boundary
from .ultra_state_store import UltraStateStore, _Directory
from .ultra_substrate import UltraNeuralSubstrate


def _connected_source_view(brain):
    result = _source_view(brain)
    for name in ("connected_runtime_adoption", "connected_pending_ingestions", "connected_executions"):
        result[name] = getattr(brain, name, None)
    wrapper = getattr(brain, "_connected_regions", None)
    result["connectedRegions"] = None if wrapper is None else wrapper.descriptor
    result["connectedOwnership"] = brain._ultra_native_host.result.domain.descriptor()
    return result


class UltraConnectedComponentCheckpointError(RuntimeError):
    def __init__(self, cause):
        self.committed, self.component_committed, self.operation_error = False, bool(getattr(cause, "committed", False)), cause
        self.retirement_owner = getattr(cause, "retirement_owner", None)
        super().__init__("connected global parent was not published; private component checkpoint fate is retained separately")


class UltraConnectedCompleteState(UltraCompleteState):
    def __init__(self, brain):
        host = brain.__dict__.get("_ultra_native_host")
        if (brain.config.hardware_tier != "ultra-workstation" or type(host) is not UltraConnectedBrainHost
                or host._closed or host.result is None or host.result._closed or type(brain.memory) is not UltraNeuralSubstrate
                or host.result.module.memory is not brain.memory
                or any(getattr(brain, name) is not getattr(host.result.module, name) for name in MODULE_NAMES)):
            raise UltraCompleteStateError("connected complete2 persistence requires its actual qualified six-root forest")
        sources = tuple(host._parent_shells)
        if len(sources) != len(host.parent_hosts) or not sources:
            raise UltraCompleteStateError("connected persistence has no adopted exact private parent shell lifetimes")
        for source, parent_host, parent in zip(sources, host.parent_hosts, host.result.parents):
            if (type(source) is not UltraPrivateParentSource or source.host is not parent_host or not source._transferred
                    or source._adopted_by is not host or source.region_id != parent.component.region_id
                    or source.policy is not host.resources.policy):
                raise UltraCompleteStateError("connected persistence source/host/region RCC custody differs")
        self.brain, self.host, self.resources, self.sources = brain, host, host.resources, sources
        self._lock, self._busy, self._closed, self._committed = threading.RLock(), False, False, False
        self._retired, self._stores, self.last_receipt = [], [], None
        self.children = tuple(owned_complete_state(source.brain) for source in sources)
        directory = brain.engine_path / "ultra-state"; directory.mkdir(mode=0o700, exist_ok=True)
        try:
            self.neural_store = self._store(directory / "neural", host.pool.owner_scope)
            self.memory_store = self._store(directory / "memory", brain.memory.owner_id)
            self.host_store = self._store(directory / "host", "brain-ultra-complete:" + hashlib.sha256(brain.brain_id.encode()).hexdigest())
            root, self.neural_modules = _roots(tuple(getattr(brain, name) for name in MODULE_NAMES))
            self.neural = UltraNativeNeuralState(root, self.neural_store, resources=self.resources.hooks())
        except BaseException:
            self.close(); raise

    def all_owners(self):
        owners = []
        for child in self.children:
            owners.extend(child.all_owners() if type(child) is UltraConnectedCompleteState else (child,))
        return tuple(dict.fromkeys((*owners, self)))

    def _defer_close(self, scopes, value, method="close"):
        def finish():
            try: getattr(value, method)()
            except BaseException:
                self._retain(value, method)
                raise
        scopes.callback(finish)

    def _stage_current(self, group, scopes):
        parents = []
        for source, owner, parent in zip(self.sources, self.children, self.host.result.parents):
            record = group.records[owner]
            if record["metadata"].get("ultra_execution_delegation") is not None and record["metadata"].get("ultra_execution") is None:
                from .ultra_inherited_execution import UltraInheritedExecutionDelegation
                delegation = source.brain.__dict__.get("_ultra_inherited_execution_delegation")
                if type(delegation) is not UltraInheritedExecutionDelegation:
                    raise UltraCompleteStateError("delegated CURRENT publication lost its exact live root custody")
                delegation.retire_current_cursor(source.brain, group)
            generation = record["parent"]["pointer"]["generation"]
            relative = component_engine_path(source.region_id, "current", generation)
            destination = self.brain.engine_path / relative
            destination.parent.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            snapshot = stage_private_parent_source(source.brain.engine_path, destination.parent, source.region_id, policy=self.resources.policy)
            self._defer_close(scopes, snapshot)
            original_relative = component_engine_path(source.region_id, "source")
            original = self.brain.engine_path / original_relative
            if source.original_engine != original:
                raise UltraCompleteStateError("connected original source must remain in its exact portable immutable engine path")
            if snapshot.metadata["ultra_state"] != record["parent"]:
                raise UltraCompleteStateError("current child snapshot differs from its just-saved held complete parent")
            parents.append({"regionId": source.region_id, "parentIds": list(parent.component.parent_ids),
                "sourceBrainId": source.parent_id, "sourceEnginePath": original_relative,
                "sourceOriginalParent": source.original_metadata["ultra_state"], "sourceMetadataSha256": source.original_metadata_sha256,
                "currentBrainId": source.brain.brain_id, "currentEnginePath": relative,
                "currentParent": record["parent"], "currentMetadataSha256": snapshot.metadata_sha256})
        return parents

    def save_checkpoint(self, *, reuse_substrate_generation=False, commit_callback=None, _group=None):
        if type(reuse_substrate_generation) is not bool: raise TypeError("connected substrate reuse flag must be boolean")
        from .ultra_complete_pending import (pending_source, pending_field, guard_idle_source,
            bind_pending_metadata, publish_idle_reference, idle_completion_source, validate_idle_completion_source)
        idle_completion = idle_completion_source(self.brain)
        pending = pending_source(self.brain)
        guard_idle_source(self.brain, pending)
        from .chat_finalization import require_finalization_save_boundary
        require_finalization_save_boundary(self.brain)
        if pending is None or pending_field(pending) != "ultra_execution":
            from .execution_checkpoint import ExecutionCheckpointStore
            current = ExecutionCheckpointStore(self.brain.engine_path, self.brain.brain_id, policy=self.resources.policy).current()
            if current is not None and current.get("status") == "suspended" and not any(
                    receipt.get("turnId") == current["frontier"]["turnId"]
                    and receipt.get("inputSha256") == current["frontier"]["inputSha256"]
                    for receipt in getattr(self.brain, "completed_chat_turns", ())):
                from .ultra_inherited_execution import UltraInheritedExecutionDelegation
                delegation = self.brain.__dict__.get("_ultra_inherited_execution_delegation")
                if type(delegation) is not UltraInheritedExecutionDelegation or _group is None:
                    raise UltraCompleteStateError("connected complete2 cannot discard a durable paused reply; its exact composite no-op or typed inherited delegation must be verified before any component is checkpointed")
                delegation.require_child_save(self.brain, _group)
        if _group is None:
            from .ultra_complete_group import UltraCompleteStateGroup
            try:
                with UltraCompleteStateGroup(self.all_owners()) as group:
                    return group.stage(self, commit_callback=commit_callback)
            except BaseException as error:
                if self._committed and not getattr(error, "committed", False):
                    raise UltraCompleteCleanupError(self, committed=True, cause=error) from error
                raise
        if not _group.is_staging(self) or self._closed: raise RuntimeError("connected complete save has no active exact group")
        self._committed = False
        brain, host = self.brain, self.host
        try:
            # Descendant source scopes must be entered BEFORE this parent's
            # scope, so target composed proofs close before original proofs.
            for child in self.children:
                if child not in _group.records: _group.stage(child)
            activities = {id(value) for region in host.result.cortical_regions
                for value in tuple(region._native_activity_owners) if not value._closed}
            if activities - _group.activity_ids:
                raise UltraCompleteStateError("connected save has unowned private/invocation activity outside its typed accepted or suspended sources")
            clock = brain._owned_activity_clock()
            if not clock.paused: _group.resume_clock_after_close(self, clock)
            clock.pause()
            brain.updated_at = datetime.now(timezone.utc).isoformat()
            brain.paged_working_memory.persist_activity_baseline()
            brain._drain_packed_stability_events()
            brain.conversation.backfill(brain.messages, brain.traces)
            with _Directory.root(brain.engine_path) as directory: old_head = _disk_head(directory)
            revisions = [pointer.revision for store in self._stores if (pointer := store.current_pointer()) is not None]
            if brain.__dict__.get("ultra_state_manifest") is not None:
                revisions.append(_pointer(brain.ultra_state_manifest["pointer"], self.host_store.owner_scope).revision)
            revision = max(revisions, default=-1) + 1
            if revision > _MAX: raise UltraCompleteStateError("connected complete revision exhausted")
            with _group.component_scope(self) as scopes:
                live_clocks = _group.clock_source(self)
                accepted, accepted_boundary, accepted_state = _group.source(self)
                from .ultra_working_continuation import working_owner
                if working_owner(brain, create=False) is not accepted:
                    raise UltraCompleteStateError("connected accepted source owner changed after group capture")
                memory = scopes.enter_context(brain.memory.save_boundary())
                cache = Path(brain._live_paging_cache_directory); cache.mkdir(mode=0o700, parents=True, exist_ok=True)
                bridge_store = UltraStateStore.create_ephemeral(cache / ("complete2-bridge-" + uuid.uuid4().hex), host.pool.owner_scope,
                    metadata_budget_bytes=8 * 1024 * 1024, payload_budget_bytes=_MAX, chunk_bytes=65536,
                    max_depth=128, max_nodes=1000000, reserve=self.resources.reserve_ram, reserve_spill=self.resources.reserve_spill)
                self._defer_close(scopes, bridge_store, "discard_ephemeral")
                bridge = UltraNativeNeuralState(component_neural_root(host.bridge_host.result), bridge_store, resources=self.resources.hooks())
                self._defer_close(scopes, bridge)
                bridge_boundary = scopes.enter_context(bridge.save_boundary(_execution_receipts=_group.receipts))
                bridge_boundary.save_streamed(revision)
                sources = [(child.neural, _group.records[child]["neuralBoundary"], _group.records[child]["neuralBoundary"].saved_pointer)
                    for child in self.children]
                sources.append((bridge, bridge_boundary, bridge_boundary.saved_pointer))
                neural = scopes.enter_context(self.neural.compose_boundary(sources=sources, _execution_receipts=_group.receipts))
                descendant_owners = tuple(dict.fromkeys(owner for child in self.children
                    for owner in (child.all_owners() if type(child) is UltraConnectedCompleteState else (child,))))
                proof = UltraHeldFingerprintSources([item[1] for item in sources],
                    [memory, *(_group.records[owner]["memoryBoundary"] for owner in descendant_owners)])
                checksum = ultra_native_checksum((*tuple(getattr(brain, name) for name in MODULE_NAMES), *host.result.substrate_owners),
                    reserve=brain._reserve_core_diagnostic_state, _held_sources=proof)
                activity = scopes.enter_context(host_activity_boundary(brain, host.bridge_host, resources=self.resources.hooks()))
                replay = scopes.enter_context(sqlite_source_boundary(brain.replay, "replay", resources=self.resources.hooks()))
                working = scopes.enter_context(sqlite_source_boundary(brain.paged_working_memory, "working", resources=self.resources.hooks()))
                neural_pointer = _pointer(neural.save_streamed(revision)["pointer"], self.neural_store.owner_scope)
                memory_pointer = memory.save(self.memory_store, revision)
                brain.mutable_state_manifest = neural_component(neural_pointer)
                brain.memory.persistence_manifest = memory_component(memory_pointer, brain.memory)
                binding = {"format": "omni-ultra-ingestion-generation-binding", "version": 1,
                    "neural": brain.mutable_state_manifest, "memory": brain.memory.persistence_manifest,
                    "parameterChecksum": checksum, "replay": _sql_reference(replay.capture()), "working": _sql_reference(working.capture())}
                bind_ingestion(brain, binding)
                brain.resource_pause = None
                metadata_lease = self.resources.hooks().acquire(16 * 1024 * 1024 + metadata_bound(_connected_source_view(brain)) * 12,
                    "Ultra connected exact source and component metadata")
                scopes.callback(lambda: self._retain(metadata_lease))
                metadata = brain._metadata()
                from .ultra_metadata_identity import FIELD as METADATA_PROOF, MetadataIdentityProofBoundary
                if brain.__dict__.get("_ultra_metadata_identity_provenance") is not None:
                    metadata[METADATA_PROOF] = _copy(brain._ultra_metadata_identity_provenance)
                metadata_proofs = scopes.enter_context(MetadataIdentityProofBoundary(brain.engine_path, metadata,
                    resources=self.resources, retain=self._retain))
                clocks_record = live_clocks.capture()
                if clocks_record is not None: metadata["ultra_live_observation_clocks"] = clocks_record
                from .ultra_inherited_execution import UltraInheritedExecutionDelegation, DELEGATION_FIELD
                delegation = brain.__dict__.get("_ultra_inherited_execution_delegation")
                if type(delegation) is UltraInheritedExecutionDelegation:
                    metadata[DELEGATION_FIELD] = delegation.current_retirement_record(brain, _group)
                for name in ("completed_ingestions", "completed_chat_turns", "completed_chat_slow_learning"):
                    metadata[name] = _copy(getattr(brain, name, []))
                validate_retained_host_metadata(metadata, config=brain.config,
                    human_id=getattr(getattr(brain, "tokenizer", None), "human_id", None))
                metadata["nativeIdentity"] = native_identity(host.native_identity_owner)
                metadata[FIELD] = {"format": FORMAT, "version": VERSION, "ownership": host.result.domain.descriptor(),
                    "neural": brain.mutable_state_manifest,
                    "bridge": {"nativeIdentity": metadata["nativeIdentity"], "memory": brain.memory.persistence_manifest},
                    "parents": self._stage_current(_group, scopes)}
                from .ultra_native_router_geometry import capture_router_geometry, router_geometry_signature
                router_before = router_geometry_signature(brain)
                geometry = capture_router_geometry(brain)
                if geometry is not None: metadata["ultra_router_geometry"] = geometry
                from .ultra_native_geometry import capture_geometry_timeline, geometry_timeline_signature
                timeline_before = geometry_timeline_signature(brain)
                timeline = capture_geometry_timeline(brain)
                if timeline is not None: metadata["ultra_geometry_timeline"] = timeline
                metadata["files"] = {"ultraState": "ultra-state/host", "neuralState": "ultra-state/neural",
                    "substrate": "ultra-state/memory", "connectedComponents": "ultra-connected/",
                    "replay": "state/replay.sqlite3", "conversation": "conversation.sqlite3", "events": "events.sqlite3",
                    "origin": "origin/", "snapshots": "snapshots/", "artifacts": "artifacts/"}
                source_guards = []
                def hold_guard(guard):
                    retained = scopes.enter_context(guard); source_guards.append(retained); return retained
                from .ultra_whole_brain_catalog import publish_ultra_whole_brain_catalog
                metadata["whole_brain_catalog"] = publish_ultra_whole_brain_catalog(brain, metadata, brain.engine_path,
                    neural_store=self.neural_store, memory_store=self.memory_store, neural_boundary=neural, memory_boundary=memory,
                    resources=self.resources, retain=self._retain, _hold_source_guard=hold_guard)
                from .ultra_checkpoint_noop import live_boundary_record, source_boundary_sha256
                source_before = source_boundary_sha256(_connected_source_view(brain))
                conversation_before = brain.conversation.integrity()
                metadata["ultraLiveBoundary"] = live_boundary_record(source_before, conversation_before)
                pending = pending_source(brain)
                if pending is not None:
                    bind_pending_metadata(pending, brain, binding, metadata)
                metadata = json.loads(canonical(metadata))
                validate_connected_complete_header(metadata[FIELD], metadata=metadata)
                state = {"format": "omni-ultra-complete-brain-state", "version": 2, "brainId": brain.brain_id, "revision": revision,
                    "neural": neural_pointer.record(), "memory": memory_pointer.record(), "metadata": metadata,
                    "activity": activity.capture(), "binding": binding, "replay": replay.capture(), "working": working.capture(),
                    "acceptedWorking": accepted_state, "freshAttentionPendingClear": bool(brain._fresh_attention_paged_clear_pending),
                    "connected": metadata[FIELD]}
                def validate():
                    for child in self.children: _group.records[child]["validate"]()
                    neural.validate(); memory.validate(); activity.validate(); replay.validate(); working.validate(); proof.validate()
                    metadata_proofs.validate()
                    live_clocks.validate()
                    for guard in source_guards: guard.validate()
                    if accepted_boundary is not None: accepted_boundary.validate()
                    if (source_boundary_sha256(_connected_source_view(brain)) != source_before
                            or brain.conversation.integrity() != conversation_before
                            or router_geometry_signature(brain) != router_before
                            or geometry_timeline_signature(brain) != timeline_before
                            or canonical(host.result.domain.descriptor()) != canonical(metadata[FIELD]["ownership"])
                            or {id(value) for region in host.result.cortical_regions
                                for value in tuple(region._native_activity_owners) if not value._closed} != activities):
                        raise UltraCompleteStateError("connected real source/host/ownership frontier changed before global CAS")
                    if (brain.__dict__.get("_ultra_native_host") is not host or host.result.module.memory is not brain.memory
                            or any(getattr(brain, name) is not getattr(host.result.module, name) for name in MODULE_NAMES)):
                        raise UltraCompleteStateError("connected application aliases changed from the actual held forest")
                    if pending is not None: pending.validate()
                    validate_idle_completion_source(brain, idle_completion, metadata)
                self.host_store.metadata_budget_bytes = max(self.host_store.metadata_budget_bytes, metadata_bound(state))
                from .ultra_complete_device import enter_checkpoint_validation_windows
                enter_checkpoint_validation_windows(scopes, brain, accepted_boundary, neural, activity, pending)
                parent = self.host_store.save(state, revision, validate_source=validate)
                parent_record = {"format": "omni-ultra-complete-brain-state", "version": 1, "pointer": parent.record(),
                    "metadataSha256": hashlib.sha256(canonical(metadata)).hexdigest()}
                published = dict(metadata, ultra_state=parent_record)
                from .chat_finalization_checkpoint import stage_complete_finalization_checkpoint
                stage_complete_finalization_checkpoint(self, parent_record, group=_group)
                registration = {"state": state, "metadata": published, "parent": parent_record,
                    "neuralBoundary": neural, "memoryBoundary": memory, "validate": validate}
                last_receipt = {"format": "omni-ultra-complete-brain-state-receipt", "version": 2,
                    "committed": True, "pointer": parent_record, "revision": revision, "parameterChecksum": checksum,
                    "allSixNativeModules": True, "plainNativeMemory": True, "allComponentMemories": True,
                    "hostActivity": True, "privateRngOnly": True, "exactReplayAndWorkingRows": True,
                    "connectedComponents": len(self.sources), "wholeBrainCapabilityVerified": False}
                from .ultra_complete_commit import prepare_complete_publication
                publication_state = prepare_complete_publication(self, group=_group, scopes=scopes,
                    early_sources=None, clock=None, paused_before=True, parent=parent_record,
                    metadata=published, pending=pending, memory=memory, live_clocks=live_clocks,
                    register=registration, last_receipt=last_receipt)
                def committed():
                    publication_state.known_replacement()
                    publication_state.initial_callback(commit_callback)
                from .root_metadata_publication import observe_root_metadata_publication
                with observe_root_metadata_publication(brain, publication_state.observed,
                        publisher_owner=self, parent=parent_record) as observation:
                    publication_state.bind_observation(observation)
                    self._publish(published, validate, old_head, committed, publication_state=publication_state)
                publication_state.register_component()
                publication_state.normal_return()
                return self.last_receipt
        except BaseException as error:
            if self._committed and not getattr(error, "committed", False): raise UltraCompleteCleanupError(self, committed=True, cause=error) from error
            if not self._committed and getattr(error, "committed", False): raise UltraConnectedComponentCheckpointError(error) from error
            raise


def owned_complete_state(brain):
    from .ultra_complete_state import owned_complete_state as owned
    return owned(brain)


__all__ = ["UltraConnectedCompleteState", "UltraConnectedComponentCheckpointError"]
