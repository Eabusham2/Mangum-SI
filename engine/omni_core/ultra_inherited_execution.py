"""Exact delegation of an immutable parent cursor to the real root queue.

This is process-local custody, not a serialized permission bit. A child live
checkpoint can advance under the global held group without rebinding the
original source cursor to changed learned bytes. The original selected source
tree remains independently authenticated and unchanged.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import re
import os
import copy
import threading

from .ultra_host_activity_state import canonical


_KEY = object()
_IDENTITY_FIELDS = ("id", "parentId", "regionPath", "sourceEnginePath", "sourceCheckpointId",
    "sourceManifestSha256", "sourceBindingId", "originalTurnId", "workerStateSha256")
DELEGATION_FIELD = "ultra_execution_delegation"


def validate_execution_delegation(value):
    fields = {"format", "version", "rootBrainId", "regionId", "sourceBrainId", "originalSourceEnginePath",
        "sourceCompleteParent", "sourceMetadataSha256", "queueEntry", "sha256"}
    if (type(value) is not dict or set(value) != fields or value["format"] != "omni-ultra-inherited-execution-delegation"
            or type(value["version"]) is not int or value["version"] != 1
            or any(type(value[key]) is not str or not value[key] or "\0" in value[key] for key in ("rootBrainId", "regionId", "sourceBrainId", "originalSourceEnginePath"))
            or type(value["queueEntry"]) is not dict or set(value["queueEntry"]) != set(_IDENTITY_FIELDS)):
        raise ValueError("native delegated CURRENT execution requires its closed original/root queue proof")
    from .ultra_connected_complete_header import component_engine_path, _parent
    _parent(value["sourceCompleteParent"], value["sourceBrainId"])
    if value["originalSourceEnginePath"] != "engine/" + component_engine_path(value["regionId"], "source"):
        raise ValueError("native delegated cursor has another immutable original source path")
    entry = value["queueEntry"]
    if (re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", value["rootBrainId"]) is None
            or type(entry["sourceCheckpointId"]) is not str or re.fullmatch(r"[a-f0-9]{32}", entry["sourceCheckpointId"]) is None
            or type(entry["originalTurnId"]) is not str or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", entry["originalTurnId"]) is None
            or entry["workerStateSha256"] is not None and (type(entry["workerStateSha256"]) is not str
                or re.fullmatch(r"[a-f0-9]{64}", entry["workerStateSha256"]) is None)):
        raise ValueError("native delegated execution frontier identity differs")
    if entry["parentId"] != value["sourceBrainId"] or entry["regionPath"] != [value["regionId"]] or entry["sourceEnginePath"] != value["originalSourceEnginePath"]:
        raise ValueError("native delegated cursor no longer names its actual direct source/root queue")
    for item in (value["sourceMetadataSha256"], entry["id"], entry["sourceManifestSha256"], entry["sourceBindingId"]):
        if type(item) is not str or re.fullmatch(r"[a-f0-9]{64}", item) is None: raise ValueError("delegated source proof is not an exact digest")
    if hashlib.sha256(canonical({key: item for key, item in value.items() if key != "sha256"})).hexdigest() != value["sha256"]:
        raise ValueError("native delegated execution proof checksum differs")
    return value


class UltraInheritedExecutionDelegation:
    def __init__(self, key, root, source, entry, lease):
        if key is not _KEY: raise ValueError("inherited native execution delegation must come from actual root adoption")
        self._key, self.root, self.source, self.lease = key, root, source, lease
        self.thread, self.closed = threading.get_ident(), False
        self.child, self.host = source.brain, root._ultra_native_host
        self.pointer, self.source_sha = source.pointer.record(), source.metadata_sha256
        self.original_parent = source.original_metadata["ultra_state"]
        self.original_sha = source.original_metadata_sha256
        self.original_engine = source.original_engine
        self.source_identity = source._identity
        self.entry_identity = {name: entry.get(name) for name in _IDENTITY_FIELDS}
        self.metadata_sha = hashlib.sha256(canonical(source.metadata)).hexdigest()
        self._selected_participants, self._selected_unsettled = {}, []
        self._closing_participants = False

    def require_participant_source(self, root, entry):
        """Existing actual parent custody, with no new view/model/compute.

        The original Root-selected source is first authenticated by unchanged
        actual_inherited_source. Later membership checks walk the SAME live
        registered path without cloning the whole queue or granting from its
        inert descriptor. Normal Root operations still own mutation rights.
        """
        from .ultra_connected_host import UltraConnectedBrainHost
        from .ultra_private_parent import UltraPrivateParentSource
        if (self._key is not _KEY or self.closed or self._closing_participants or self.thread != threading.get_ident()
                or type(self.source) is not UltraPrivateParentSource or self.source.brain is not self.child
                or self.child.__dict__.get("_ultra_inherited_execution_delegation") is not self
                or self.child.__dict__.get("_ultra_private_parent_source") is not self.source
                or type(self.host) is not UltraConnectedBrainHost or self.host is not self.root.__dict__.get("_ultra_native_host")
                or self.host._closed or self.source._adopted_by is not self.host or self.source not in self.host._parent_shells
                or self.source._identity != self.source_identity or self.source.pointer.record() != self.pointer
                or self.source.original_metadata_sha256 != self.original_sha
                or self.source.original_metadata["ultra_state"] != self.original_parent
                or self.source.policy is not root.resource_policy or self.child.resource_policy is not root.resource_policy):
            raise ValueError("Ultra selected source no longer has its actual adoption lifetime")
        queue = root.__dict__.get("connected_executions")
        if (type(queue) is not dict or type(queue.get("entries")) is not list
                or not any(row is entry for row in queue["entries"]) or type(entry.get("regionPath")) is not list):
            raise ValueError("Ultra selected participant is not an actual current Root queue member")
        current = root
        selected = None
        for region in entry["regionPath"]:
            host = current.__dict__.get("_ultra_native_host")
            if type(host) is not UltraConnectedBrainHost or host._closed:
                raise ValueError("Ultra selected participant lost its registered nested Root")
            selected = None
            for candidate in host._parent_shells:
                if candidate.region_id != region: continue
                if selected is not None: raise ValueError("Ultra participant path has duplicate actual private owners")
                selected = candidate
            if (type(selected) is not UltraPrivateParentSource or not selected._transferred
                    or selected._adopted_by is not host or selected.policy is not root.resource_policy):
                raise ValueError("Ultra participant path is not its actual transferred source")
            if selected is self.source and (current is not self.root or host is not self.host):
                raise ValueError("Ultra original participant acquired another immediate Root owner")
            current = selected.brain
        if selected is not self.source or current is not self.child or entry.get("parentId") != self.child.brain_id:
            raise ValueError("Ultra selected participant changed its original child author")
        return self.source

    def selected_participant(self, root_id, execution_id, action_id):
        return self._selected_participants.get((root_id, execution_id, action_id))

    def retain_selected_participant(self, selection):
        from .ultra_inherited_binding import UltraInheritedSelectedParticipant, _PARTICIPANTS
        if (type(selection) is not UltraInheritedSelectedParticipant or selection not in _PARTICIPANTS
                or selection.delegation is not self or selection.phase != "committed" or self.closed or self._closing_participants):
            raise TypeError("Ultra participant handoff has no actual committed selected owner")
        # Strong custody precedes even a conflicting/fallible handoff ACK.
        if not any(value is selection for value in self._selected_unsettled): self._selected_unsettled.append(selection)
        data = selection.data
        key = data["rootBrainId"], data["rootExecutionId"], data["rootActionId"]
        previous = self._selected_participants.get(key)
        if previous is not None and previous is not selection:
            raise ValueError("Ultra original selected participant already has another retained live receipt")
        self._selected_participants[key] = selection
        self._selected_unsettled.remove(selection)

    def owns_selected_participant(self, selection):
        data = selection.data
        return (type(data) is dict and self._selected_participants.get(
            (data.get("rootBrainId"), data.get("rootExecutionId"), data.get("rootActionId"))) is selection)

    def holds_selected_participant(self, selection):
        return self.owns_selected_participant(selection) or any(value is selection for value in self._selected_unsettled)

    def _require_group(self, child_brain, group):
        from .ultra_complete_group import UltraCompleteStateGroup
        from .ultra_connected_host import UltraConnectedBrainHost
        from .ultra_private_parent import UltraPrivateParentSource
        from .ultra_connected_complete_header import component_engine_path
        from .connected_execution import validated_connected_executions, _digest, _verify_files
        from .execution_checkpoint import ExecutionCheckpointStore
        root, source, child = self.root, self.source, self.child
        if (self._key is not _KEY or self.closed or self.thread != threading.get_ident() or child_brain is not child
                or type(source) is not UltraPrivateParentSource or source.brain is not child
                or child.__dict__.get("_ultra_private_parent_source") is not source
                or child.__dict__.get("_ultra_inherited_execution_delegation") is not self
                or type(self.host) is not UltraConnectedBrainHost or self.host is not root._ultra_native_host
                or self.host._closed or source not in self.host._parent_shells or source._adopted_by is not self.host
                or source.policy is not root.resource_policy or child.resource_policy is not root.resource_policy
                or type(group) is not UltraCompleteStateGroup):
            raise ValueError("native child checkpoint has no exact live root execution delegation")
        child_owner, root_owner = child.__dict__.get("_ultra_complete_state_owner"), root.__dict__.get("_ultra_complete_state_owner")
        group.require_owner(root_owner)
        if child_owner is None: raise ValueError("delegated child save has no actual checkpoint owner")
        group.require_owner(child_owner)
        immutable = source._immutable_source_custody
        original = root.engine_path / component_engine_path(source.region_id, "source")
        runtime_parent = source.engine.parent
        live_root = original.parent.parent
        if (immutable is None or source.original_engine != original or self.original_engine != original
                or runtime_parent.parent != live_root or re.fullmatch(r"live(?:-restore-[a-f0-9]{32})?", runtime_parent.name) is None
                or source.engine.name != "engine" or child.engine_path != source.engine or source._identity != self.source_identity
                or source.pointer.record() != self.pointer or source.metadata_sha256 != self.source_sha
                or hashlib.sha256(canonical(source.metadata)).hexdigest() != self.metadata_sha
                or source.original_metadata_sha256 != self.original_sha or source.original_metadata["ultra_state"] != self.original_parent):
            raise ValueError("delegated child lost its isolated live path or original complete source pointer")
        immutable.validate()
        entries = validated_connected_executions(root.connected_executions)["entries"]
        entry = next((value for value in entries if value["id"] == self.entry_identity["id"]), None)
        if entry is None or {name: entry.get(name) for name in _IDENTITY_FIELDS} != self.entry_identity:
            raise ValueError("actual root queue no longer owns this exact original execution identity")
        manifest = ExecutionCheckpointStore(original, source.parent_id, policy=root.resource_policy).current(entry["sourceCheckpointId"])
        if (_digest(manifest) != entry["sourceManifestSha256"] or manifest["bindingId"] != entry["sourceBindingId"]
                or manifest["frontier"]["turnId"] != entry["originalTurnId"] or manifest["status"] != "suspended"):
            raise ValueError("delegated original cursor differs from its authenticated manifest/frontier")
        _verify_files(original, manifest)
        return child_owner

    def require_child_save(self, child_brain, group):
        child_owner = self._require_group(child_brain, group)
        if not group.is_staging(child_owner):
            raise ValueError("delegated child save is outside its actual root+child complete group stage")

    def current_retirement_record(self, child_brain, group):
        self.require_child_save(child_brain, group)
        body = {"format": "omni-ultra-inherited-execution-delegation", "version": 1,
            "rootBrainId": self.root.brain_id, "regionId": self.source.region_id, "sourceBrainId": self.source.parent_id,
            "originalSourceEnginePath": self.source.original_engine.relative_to(self.root.storage_path).as_posix(),
            "sourceCompleteParent": copy.deepcopy(self.original_parent), "sourceMetadataSha256": self.original_sha,
            "queueEntry": copy.deepcopy(self.entry_identity)}
        result = {**body, "sha256": hashlib.sha256(canonical(body)).hexdigest()}
        return validate_execution_delegation(result)

    def retire_current_cursor(self, child_brain, group):
        """After actual child CAS only, quarantine its duplicate old cursor."""
        owner = self._require_group(child_brain, group)
        saved = group.records.get(owner)
        if saved is None: raise ValueError("cursor retirement must follow actual held child publication")
        metadata = saved["metadata"]
        record = validate_execution_delegation(metadata.get(DELEGATION_FIELD))
        if (record["queueEntry"] != self.entry_identity or record["sourceCompleteParent"] != self.original_parent
                or record["sourceMetadataSha256"] != self.original_sha or metadata.get("ultra_execution") is not None):
            raise ValueError("CURRENT publication has not delegated the exact old cursor to its real root queue")
        from .persistence import read_json, atomic_write_json
        if canonical(read_json(child_brain.engine_path / "brain.json")) != canonical(metadata):
            raise ValueError("CURRENT cursor retirement lost its just-published child CAS")
        source = self.source.original_engine / ".execution"
        current = child_brain.engine_path / ".execution"
        retired = child_brain.engine_path / (".execution-delegated-" + self.entry_identity["id"])
        marker = ".ultra-delegation.json"
        chosen = current if current.exists() else retired
        if not chosen.exists(): return {"retired": False, "alreadyDelegated": True}
        if chosen.is_symlink() or not chosen.is_dir() or source.is_symlink() or not source.is_dir():
            raise ValueError("delegated CURRENT cursor quarantine is not its private original copy")
        from .execution_state_codec import file_digest
        with self.root.resource_policy.reserve_ram(2 * 1024 * 1024, "Ultra delegated cursor exact-copy validation"):
            for directory, names, files in os.walk(chosen, followlinks=False):
                base = Path(directory)
                if base.is_symlink() or any((base / name).is_symlink() for name in names):
                    raise ValueError("delegated execution copy cannot traverse symbolic links")
                for name in files:
                    path = base / name
                    if path.is_symlink() or not path.is_file(): raise ValueError("delegated execution copy has an unsafe file")
                    relative = path.relative_to(chosen)
                    if relative.as_posix() == marker:
                        if chosen is current or read_json(path) != record: raise ValueError("delegated quarantine marker differs")
                        continue
                    original = source / relative
                    if original.is_symlink() or not original.is_file() or file_digest(path) != file_digest(original):
                        raise ValueError("CURRENT cursor copy progressed independently; do not retire or rebind it")
        if current.exists():
            if retired.exists(): raise ValueError("delegated cursor quarantine already contains other recovery evidence")
            os.rename(current, retired)
        self.root.resource_policy.require_disk(len(canonical(record)) + 65536, "Ultra delegated cursor quarantine marker")
        atomic_write_json(retired / marker, record)
        return {"retired": True, "recoverable": True, "originalUntouched": True, "quarantine": retired.name}

    def close(self):
        if self.closed: return
        self._closing_participants = True
        try:
            while self._selected_unsettled:
                self._selected_unsettled[0].close_delegated(self); self._selected_unsettled.pop(0)
            while self._selected_participants:
                key = next(iter(self._selected_participants))
                self._selected_participants[key].close_delegated(self); self._selected_participants.pop(key)
        finally: self._closing_participants = False
        if self.lease is not None:
            try: self.lease.release()
            except BaseException as error:
                error.retirement_owner = self
                raise
            self.lease = None
        self.closed = True


def issue_inherited_execution_delegations(root, sources):
    from .connected_execution import validated_connected_executions, suspended_execution_identity
    from .ultra_connected_host import UltraConnectedBrainHost
    host = root.__dict__.get("_ultra_native_host")
    if type(host) is not UltraConnectedBrainHost or root.connected_runtime_adoption is None:
        raise ValueError("native execution delegation requires completed actual root runtime/job adoption")
    entries, result = validated_connected_executions(root.connected_executions)["entries"], []
    with host.result.domain.execution_read(kind="snapshot"):
        for source in sources:
            if source._transferred:
                if source._adopted_by is not host or source not in host._parent_shells or source.host not in host.parent_hosts:
                    raise ValueError("restored delegation source is not its actual adopted native runtime")
                if source._immutable_source_custody is None: raise ValueError("restored delegation lost its original source custody")
                source._immutable_source_custody.validate()
            else: source.validate()
            original = suspended_execution_identity(source.original_engine, source.parent_id, policy=root.resource_policy)
            if original is None: continue
            matches = [entry for entry in entries if entry["regionPath"] == [source.region_id] and entry["parentId"] == source.parent_id
                and entry["sourceCheckpointId"] == original["checkpointId"] and entry["sourceManifestSha256"] == original["manifestSha256"]
                and entry["sourceBindingId"] == original["bindingId"]]
            if len(matches) != 1:
                raise ValueError("native selected parent cursor was not uniquely delegated into the real root queue")
            prior = source.brain.__dict__.get("_ultra_inherited_execution_delegation")
            if prior is not None:
                if type(prior) is not UltraInheritedExecutionDelegation or prior.root is not root or prior.source is not source or prior.closed:
                    raise ValueError("native selected parent already has a foreign delegation")
                result.append(prior)
                continue
            lease = host.resources.hooks().acquire(8192 + len(canonical(matches[0])) * 4, "Ultra original execution delegation custody")
            value = UltraInheritedExecutionDelegation(_KEY, root, source, matches[0], lease)
            host._inherited_execution_delegations.append(value)
            source.brain._ultra_inherited_execution_delegation = value
            result.append(value)
    return tuple(result)


__all__ = ["UltraInheritedExecutionDelegation", "issue_inherited_execution_delegations", "validate_execution_delegation", "DELEGATION_FIELD"]
