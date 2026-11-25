"""Reuse one unchanged suspended complete parent without writing a generation.

The persisted source marker is minted under the real complete-parent CAS.
It is not sufficient on its own: every current native/host/SQL/working byte is
compared to its exact saved component, with actual source fences and immutable
file guards held until acknowledgement. Drift is a refusal, never a resume.
"""
from contextlib import ExitStack
import hashlib
import os

from .ultra_complete_state import (UltraCompleteStateError, validate_parent, component_pointer,
    NEURAL_COMPONENT, MEMORY_COMPONENT, _source_view, canonical)
from .ultra_host_activity_state import host_activity_boundary, metadata_bound
from .ultra_sqlite_state import sqlite_source_boundary
from .ultra_state_store import ByteSource, VerifiedBlob
from .ultra_verified_store_source import UltraVerifiedStoreSource
from .ultra_whole_brain_catalog import _SourceGuard, _owned_fd, _identity
from .whole_brain_catalog import read_owned_json, iter_catalog_files, iter_catalog_lineage_files


FIELD = "ultraLiveBoundary"
FORMAT = "omni-ultra-live-boundary"
_IDENTITY_METADATA = (("_ultra_runtime_identity_rebind", "runtimeIdentityRebind"),
    ("_ultra_execution_identity_provenance", "ultra_execution_identity_provenance"),
    ("_whole_brain_catalog_lineage", "whole_brain_catalog_lineage"))


def source_boundary_sha256(source):
    # Rebinding changes these three *references*, not the saved experience.
    # Compare them explicitly to their current authenticated metadata/proofs;
    # do not make an otherwise identical restored brain fail merely because
    # its optional absent reference was restored as None or its ID changed.
    separate = {name for name, _metadata in _IDENTITY_METADATA}
    value = {key: item for key, item in source.items() if key not in separate}
    # A copied brain can receive a different display name without changing
    # its suspended experience. Check that name against the current parent
    # explicitly below, rather than hashing the original display label into
    # an otherwise unchanged learned/source frontier.
    if type(value.get("config")) is dict:
        value["config"] = {key: item for key, item in value["config"].items() if key != "name"}
    return hashlib.sha256(canonical(value)).hexdigest()


def live_boundary_record(source_digest, conversation):
    return {"format": FORMAT, "version": 2, "sourceSha256": source_digest,
        "conversationSha256": hashlib.sha256(canonical(conversation)).hexdigest()}


def _same(saved, current, chunk_bytes, path="state"):
    if type(saved) is VerifiedBlob:
        if type(current) is bytes:
            chunks, size = (memoryview(current)[start:start + chunk_bytes]
                for start in range(0, len(current), chunk_bytes)), len(current)
        elif type(current) is ByteSource:
            chunks, size = current._chunks(chunk_bytes), current.size
        elif type(current) is VerifiedBlob:
            # A current paged authority is not proven by its old manifest
            # label. Read/verify its real bounded pages as for ByteSource.
            chunks, size = current.iter_chunks(), current.size
        else:
            raise UltraCompleteStateError("paused native checkpoint lost its byte owner: " + path)
        digest = hashlib.sha256()
        for part in chunks:
            digest.update(part)
        if (saved.size, saved.sha256) != (size, digest.hexdigest()):
            raise UltraCompleteStateError("paused native checkpoint changed: " + path)
        return
    if type(saved) is not type(current):
        raise UltraCompleteStateError("paused native checkpoint changed type: " + path)
    if type(saved) is dict:
        if saved.keys() != current.keys():
            raise UltraCompleteStateError("paused native checkpoint changed fields: " + path)
        for key in saved:
            _same(saved[key], current[key], chunk_bytes, path + "." + key)
    elif type(saved) in (tuple, list):
        if len(saved) != len(current):
            raise UltraCompleteStateError("paused native checkpoint changed length: " + path)
        for index, (left, right) in enumerate(zip(saved, current)):
            _same(left, right, chunk_bytes, path + "[" + str(index) + "]")
    elif type(saved) in (str, int, float, bool, bytes) or saved is None:
        # Float bit identity matters for signed zero as well as value.
        if canonical(saved) != canonical(current):
            raise UltraCompleteStateError("paused native checkpoint changed: " + path)
    else:
        raise UltraCompleteStateError("paused native checkpoint has an unmapped current owner: " + path)


def _hold_file(guard, name, size, expected):
    guard.prepare(name)
    with _owned_fd(guard.engine, name, size) as descriptor:
        before = _identity(os.fstat(descriptor))
        digest = hashlib.sha256()
        while True:
            part = os.read(descriptor, 65536)
            if not part:
                break
            digest.update(part)
        if digest.hexdigest() != expected:
            raise UltraCompleteStateError("paused native referenced file changed: " + name)
        guard.record(name, descriptor, before, expected)


def reuse_unchanged_suspended_parent(owner, durable, *, commit_callback=None):
    brain, host = owner.brain, owner.host
    if not owner._busy or owner._closed or brain.__dict__.get("_ultra_pending_execution_publication") is not None:
        raise RuntimeError("unchanged checkpoint requires its exact current complete owner")
    from .ultra_working_continuation import working_owner
    from .ultra_working_state import capture_working_state
    from .ultra_native_identity import native_identity
    from .ultra_native_brain_host import MODULE_NAMES
    from .connected_execution import execution_checkpoint_snapshot_entries

    with ExitStack() as scopes:
        files = scopes.enter_context(_SourceGuard(brain.engine_path, owner.resources, owner._retain))
        files.admit(131072, "Ultra paused checkpoint bounded file transfer")
        files.prepare("brain.json")
        metadata, _metadata_sha = read_owned_json(brain.engine_path, "brain.json",
            admit=files.admit, _verified_source=files)
        pointer, body = validate_parent(metadata, brain.brain_id)
        if metadata.get("ultra_execution") != durable or body.get("nativeIdentity") != native_identity(host.native_identity_owner):
            raise UltraCompleteStateError("paused native cursor/identity differs from its complete parent")
        expected = body.get(FIELD)
        if (type(expected) is not dict or set(expected) != {"format", "version", "sourceSha256", "conversationSha256"}
                or expected.get("format") != FORMAT or type(expected.get("version")) is not int or expected["version"] != 2):
            raise UltraCompleteStateError("durable paused native reply has no exact saved live boundary; resume, Stop, or publish its typed suspension first")
        def owned_references():
            if (brain.__dict__.get("_ultra_native_host") is not host or host.result.module.memory is not brain.memory
                    or any(getattr(brain, name) is not getattr(host.result.module, name) for name in MODULE_NAMES)
                    or native_identity(host.native_identity_owner) != body["nativeIdentity"]):
                raise UltraCompleteStateError("paused native actual host/module identity changed")
            if brain.config.to_dict().get("name") != body["config"].get("name"):
                raise UltraCompleteStateError("paused native display name differs from its current authenticated parent")
            for field, metadata_field in _IDENTITY_METADATA:
                if canonical(brain.__dict__.get(field)) != canonical(body.get(metadata_field)):
                    raise UltraCompleteStateError("paused native live identity/origin reference differs from its authenticated parent")
        owned_references()
        accepted = working_owner(brain, create=False)
        accepted_state, accepted_boundary = None, None
        if accepted is not None:
            accepted_boundary = scopes.enter_context(accepted.save_boundary())
            accepted_state = scopes.enter_context(capture_working_state(accepted_boundary,
                resources=owner.resources.hooks(), chunk_bytes=owner.host_store.chunk_bytes))
        accepted_ids = set() if accepted is None else set(accepted.owned_activity_ids())
        activities = {id(value) for region in host.result.cortical_regions
            for value in tuple(region._native_activity_owners) if not value._closed}
        if activities - accepted_ids:
            raise UltraCompleteStateError("paused native reply still has live private invocation activity; retire its published cursor before reuse")
        domain = host.result.registry_domain
        receipt = scopes.enter_context(domain._execution_gate.exclusive("snapshot"))
        memory = []
        def before_neural():
            memory.append(scopes.enter_context(brain.memory.save_boundary()))
        neural = scopes.enter_context(owner.neural.save_boundary(
            _execution_receipts={id(domain): receipt}, _before_fence=before_neural))
        from .ultra_native_router_geometry import capture_router_geometry, router_geometry_signature
        router_before = router_geometry_signature(brain)
        if canonical(capture_router_geometry(brain)) != canonical(body.get("ultra_router_geometry")):
            raise UltraCompleteStateError("paused native router geometry differs from its authenticated construction journal")
        from .ultra_live_clock import brain_live_clock_boundary
        live_clock = scopes.enter_context(brain_live_clock_boundary(brain))
        if canonical(live_clock.capture()) != canonical(body.get("ultra_live_observation_clocks")):
            raise UltraCompleteStateError("paused native live observation clock differs from its authenticated source")
        activity = scopes.enter_context(host_activity_boundary(brain, host, resources=owner.resources.hooks()))
        replay = scopes.enter_context(sqlite_source_boundary(brain.replay, "replay", resources=owner.resources.hooks()))
        working = scopes.enter_context(sqlite_source_boundary(brain.paged_working_memory, "working", resources=owner.resources.hooks()))
        files.admit(files.high_water + 16 * 1024 * 1024 + metadata_bound(_source_view(brain)) * 12,
            "Ultra unchanged checkpoint exact source comparison")
        def source_marker():
            return live_boundary_record(source_boundary_sha256(_source_view(brain)), brain.conversation.integrity())
        if source_marker() != expected:
            raise UltraCompleteStateError("paused native checkpoint changed source/history/conversation or private clock")
        guards = []
        def load(store, selected):
            guard = scopes.enter_context(UltraVerifiedStoreSource(store,
                resources=owner.resources.hooks(), retain=owner._retain))
            guards.append(guard)
            return store.load(selected, lazy=True, _verified_source=guard)
        saved = load(owner.host_store, pointer)
        if saved["metadata"] != body:
            raise UltraCompleteStateError("paused native parent metadata lost its exact saved host binding")
        np = component_pointer(body["mutable_state"], NEURAL_COMPONENT)
        mp = component_pointer(body["substrate"]["persistence"], MEMORY_COMPONENT)
        if brain.mutable_state_manifest != body["mutable_state"] or brain.memory.persistence_manifest != body["substrate"]["persistence"]:
            raise UltraCompleteStateError("paused native component authority changed")
        chunk = owner.host_store.chunk_bytes
        _same(load(owner.neural_store, np), neural.read_only_state(revision=np.revision), chunk, "neural")
        _same(load(owner.memory_store, mp), brain.memory._capture(owner.memory_store.chunk_bytes), chunk, "memory")
        for name, current in (("activity", activity.capture()), ("replay", replay.capture()),
                ("working", working.capture()), ("acceptedWorking", accepted_state)):
            _same(saved[name], current, chunk, name)
        if saved["freshAttentionPendingClear"] != bool(brain._fresh_attention_paged_clear_pending):
            raise UltraCompleteStateError("paused native attention clearing frontier changed")
        for name, path, sha in execution_checkpoint_snapshot_entries(brain.engine_path,
                expected_id=durable["checkpointId"], expected_sha256=hashlib.sha256(canonical(durable)).hexdigest(),
                brain_id=brain.brain_id):
            _hold_file(files, name, path.stat().st_size, sha)
        for name, size, sha in iter_catalog_files(brain.engine_path, metadata, admit=files.admit):
            _hold_file(files, name, size, sha)
        for name, size, sha in iter_catalog_lineage_files(brain.engine_path, metadata, admit=files.admit):
            _hold_file(files, name, size, sha)
        from .ultra_identity_provenance import IdentityProofBoundary
        identity = scopes.enter_context(IdentityProofBoundary(brain.engine_path, metadata,
            resources=owner.resources, retain=owner._retain))
        files.seal()
        def validate():
            owned_references()
            if router_geometry_signature(brain) != router_before:
                raise UltraCompleteStateError("paused native router geometry changed before reuse acknowledgement")
            live_clock.validate()
            files.validate(); identity.validate()
            neural.validate(); memory[0].validate(); activity.validate(); replay.validate(); working.validate()
            for guard in guards:
                guard.validate()
            if accepted_boundary is not None:
                accepted_boundary.validate()
            if (brain.__dict__.get("_ultra_working_continuation") is not accepted or source_marker() != expected
                    or {id(value) for region in host.result.cortical_regions
                        for value in tuple(region._native_activity_owners) if not value._closed} != activities):
                raise UltraCompleteStateError("paused native live source changed before reuse acknowledgement")
        validate()
        owner.last_receipt = {"format": "omni-ultra-complete-brain-state-receipt", "version": 1,
            "committed": True, "pointer": metadata["ultra_state"], "revision": pointer.revision,
            "parameterChecksum": saved["binding"]["parameterChecksum"], "allSixNativeModules": True,
            "plainNativeMemory": True, "hostActivity": True, "privateRngOnly": True,
            "exactReplayAndWorkingRows": True, "wholeBrainCapabilityVerified": False,
            "reusedCommittedParent": True, "newGenerationCreated": False}
        owner._committed = True
        live_clock.mark_committed()
        if commit_callback is not None:
            commit_callback()
            validate()
        return owner.last_receipt


__all__ = ["reuse_unchanged_suspended_parent", "live_boundary_record", "source_boundary_sha256", "FIELD"]
