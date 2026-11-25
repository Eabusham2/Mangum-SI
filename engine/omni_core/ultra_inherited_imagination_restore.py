"""Original choice/intent rehydration from an ACTUAL selected CURRENT source.

Only UltraInheritedExecutionSession's matched native checkpoint issuer enters
this module. Trace JSON is data, not permission; the privately issued origin
also retains the exact selected Complete source, session and decoded cursor.
"""
from __future__ import annotations

import copy
import os
import threading
import weakref

from .ultra_inherited_imagination_files import (digest, validate_choice, validate_choice_pointer,
    validate_intent, validate_intent_pointer)


_KEY = object()
_ORIGINS, _SELECTIONS, _ARTIFACTS = weakref.WeakSet(), weakref.WeakSet(), weakref.WeakSet()


class _OriginalChoiceRestore:
    def __init__(self, key, session, pointer):
        if key is not _KEY: raise TypeError("original media restore needs its actual CURRENT source issuer")
        from .ultra_inherited_authority import UltraInheritedObservationAuthority
        authority = session.source_authority
        if type(authority) is not UltraInheritedObservationAuthority:
            raise TypeError("original media restore has no selected native source capability")
        validate_choice_pointer(pointer)
        authority.selected.validate()
        self.session, self.authority, self.snapshot = session, authority, session.source_snapshot
        self.manifest, self.payload, self.pointer = session.manifest, session.payload, copy.deepcopy(pointer)
        self.thread, self.record, self.lease = threading.get_ident(), None, None
        self.extra_leases, self.closed = [], False
        _ORIGINS.add(self)

    def require(self):
        session = self.session
        session._require()
        if (self.closed or self not in _ORIGINS or self.thread != threading.get_ident() or session.source_authority is not self.authority
                or self.authority.closed or self.authority.selected._closed
                or session.source_snapshot is not self.snapshot or session.manifest is not self.manifest
                or session.payload is not self.payload):
            raise RuntimeError("original media restore lost its actual selected CURRENT source lifetime")
        return session

    def read(self):
        session = self.require()
        source, reference = session.brain, self.pointer["sourceRef"]
        name = reference["sourceRef"]
        if not name.startswith("trace:ultra-inherited-imagination-choice:"):
            raise ValueError("original media choice has another actual trace kind")
        identifier = name[len("trace:"):]
        if source.conversation.entry_reference("trace", identifier) != reference:
            raise ValueError("original media choice is absent from the actual CURRENT source ledger")
        row = source.conversation.connection.execute(
            "SELECT length(CAST(payload_json AS BLOB)),payload_sha256 FROM entries WHERE entry_key=?", (name,)).fetchone()
        if row is None or row[1] != reference["sourceDigest"] or type(row[0]) is not int or row[0] < 1:
            raise ValueError("original media choice has no exact admitted raw ledger extent")
        with self.snapshot.protocol_admission():
            self.lease = session.root._ultra_native_host.resources.hooks().acquire(
                262144 + row[0] * 24 + source.config.idea_dim * 4096,
                "Ultra original CURRENT imagination choice rehydration")
        self.require()
        if source.conversation.entry_reference("trace", identifier) != reference:
            raise ValueError("original media choice changed across its real quota callback")
        value = source.conversation.payload_by_id("trace", identifier)
        record = None if type(value) is not dict else value.get("choice")
        validate_choice(record)
        if (value.get("kind") != "ultra-inherited-imagination-choice" or value.get("turnId") != session.original_turn_id
                or record["sourceBrainId"] != source.brain_id or record["sourceTurnId"] != session.original_turn_id
                or record["cue"]["shape"] != [1, source.config.idea_dim]
                or digest(record) != self.pointer["choiceSha256"] or record["fingerprint"] != self.pointer["fingerprint"]):
            raise ValueError("original media cue differs from its actual selected native source")
        self.record = record
        return record

    def close(self):
        if self.closed: return
        self.record = None
        while self.extra_leases:
            self.extra_leases[0].release(); self.extra_leases.pop(0)
        if self.lease is not None:
            self.lease.release(); self.lease = None
        self.closed = True
        self.session = self.authority = self.snapshot = self.manifest = self.payload = None


class OriginalImaginationArtifactRestore:
    """Exact global Complete source + declared files; data-only cold issuer."""
    def __init__(self, key, worker, session, intent):
        if key is not _KEY: raise TypeError("native artifact restore requires its actual global CURRENT issuer")
        self.worker, self.session, self.root, self.intent = worker, session, session.root, intent
        self.root_source = self.lease = self.file = self.result_file = None
        self.before = self.result_before = None
        self.closed, self.thread = False, threading.get_ident()
        _ARTIFACTS.add(self)

    def prepare(self):
        from .ultra_private_parent import _open_immutable_parent_source
        from .connected_execution import validated_connected_executions
        from .ultra_inherited_imagination_files import checked_data_file, validate_artifact
        from .ultra_host_activity_state import metadata_bound
        session, root, intent = self.session, self.root, self.intent
        session._require(); intent.require_selected(intent.action)
        if (self.worker.brains.get(root.brain_id) is not root or intent.record["rootBrainId"] != root.brain_id
                or intent.record["rootTurnId"] != session.root_turn_id):
            raise ValueError("historical artifact data cannot rearm a foreign imported root action")
        self.root_source = _open_immutable_parent_source(root.engine_path, "imagination-" + intent.record["rootActionId"], policy=root.resource_policy)
        entries = validated_connected_executions(self.root_source.metadata.get("connected_executions"))["entries"]
        matches = [row for row in entries if row["id"] == session.entry["id"]]
        pointer = next((row for row in matches[0].get("ultraNativeResume", {}).get("imaginationIntents", [])
            if row["sourceActionId"] == intent.action_id), None) if len(matches) == 1 else None
        if (pointer is None or pointer["intentSha256"] != digest(intent.record)
                or pointer["sourceRef"] != intent.source_ref or pointer["rootRef"] != intent.root_ref
                or pointer["artifact"] != intent.artifact_record):
            raise ValueError("native artifact restore is not included in the actual global Complete CURRENT parent")
        self.record = validate_artifact(pointer["artifact"])
        self.lease = root._ultra_native_host.resources.hooks().acquire(
            1024 * 1024 + metadata_bound(intent.record) * 24, "native inherited artifact exact cold file custody")
        for result in (False, True):
            path = root.engine_path / self.record["resultPath" if result else "path"]
            before, _sha = checked_data_file(path, size=self.record["resultBytes" if result else "bytes"],
                sha256=self.record["resultSha256" if result else "sha256"], policy=root.resource_policy)
            handle = os.fdopen(os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)), "rb", buffering=0)
            if result: self.result_file, self.result_before = handle, before
            else: self.file, self.before = handle, before
            value = os.fstat(handle.fileno())
            if (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns) != before:
                raise ValueError("native cold artifact changed between authenticated hash and descriptor retention")
        self.root_source.validate()
        return self

    def close(self):
        if self.closed: return
        if self.file is not None: self.file.close(); self.file = None
        if self.result_file is not None: self.result_file.close(); self.result_file = None
        if self.root_source is not None: self.root_source.close(); self.root_source = None
        if self.lease is not None: self.lease.release(); self.lease = None
        self.closed = True


def original_artifact_restore(worker, session, intent):
    value = OriginalImaginationArtifactRestore(_KEY, worker, session, intent)
    session._imagination_artifact_restore_custody.append(value)  # Before first FD/resource callback.
    return value.prepare()


def require_original_artifact_restore(value):
    if (type(value) is not OriginalImaginationArtifactRestore or value not in _ARTIFACTS or value.closed
            or value.thread != threading.get_ident() or value.root_source is None or value.file is None or value.result_file is None):
        raise TypeError("native artifact data has no actual global CURRENT immutable source issuer")
    value.session._require()
    return value


class UltraInheritedRestoredSelection:
    """Historical selected action proof; never emits or selects another action."""
    def __init__(self, key, origin, action):
        if key is not _KEY: raise TypeError("restored media selection needs its exact CURRENT source issuer")
        session = origin.require()
        if session._ledger_actions().get(action.get("actionId")) is not action:
            raise ValueError("restored media selection is not its actual decoded cursor action")
        self.origin, self.action = origin, action
        self.action_sha = digest(action)
        _SELECTIONS.add(self)

    def require(self, action):
        session = self.origin.require()
        if (self not in _SELECTIONS or action is not self.action or digest(action) != self.action_sha
                or session._ledger_actions().get(action.get("actionId")) is not action):
            raise ValueError("restored media action changed from its exact decoded cursor")


def require_original_choice_restore(value):
    if type(value) is not _OriginalChoiceRestore or value not in _ORIGINS:
        raise TypeError("imagination cue data has no actual CURRENT native source issuer")
    value.require()
    return value


def require_restored_imagination_selection(value, action):
    if type(value) is not UltraInheritedRestoredSelection or value not in _SELECTIONS:
        raise TypeError("restored imagination action has no actual CURRENT cursor issuer")
    value.require(action)


def restore_inherited_imagination(session):
    from .ultra_connected_execution import UltraInheritedExecutionSession
    from .ultra_inherited_imagination import restore_original_imagination_choice, restore_original_imagination_intent
    if type(session) is not UltraInheritedExecutionSession:
        raise TypeError("imagination recovery needs its actual native inherited session")
    session._require()
    proof = session.entry.get("ultraNativeResume")
    if proof is None or proof["version"] < 4: return
    for pointer in proof["imaginationChoices"]:
        origin = _OriginalChoiceRestore(_KEY, session, pointer)
        # Strong source custody precedes its first allocation callback and is
        # retired only by this exact session's settlement, never by a flag.
        session._imagination_restore_custody.append(origin)
        origin.read()
        restore_original_imagination_choice(origin)
    actions = session._ledger_actions()
    for pointer in proof["imaginationIntents"]:
        validate_intent_pointer(pointer)
        action = actions.get(pointer["sourceActionId"])
        if action is None: raise ValueError("restored imagination intent lost its exact decoded action")
        source_ref, root_ref = pointer["sourceRef"], pointer["rootRef"]
        names = [ref["sourceRef"][len("trace:"):] for ref in (source_ref, root_ref)]
        for brain, name, expected in ((session.brain, names[0], source_ref), (session.root, names[1], root_ref)):
            if brain.conversation.entry_reference("trace", name) != expected:
                raise ValueError("restored imagination intent lost its exact child/root SQL source")
        # Choice's held admission covers its exact same cue/record material;
        # larger selected action metadata receives a separate admission below.
        raw_extent = session.brain.conversation.connection.execute(
            "SELECT length(CAST(payload_json AS BLOB)),payload_sha256 FROM entries WHERE entry_key=?", (source_ref["sourceRef"],)).fetchone()
        if raw_extent is None or raw_extent[1] != source_ref["sourceDigest"]:
            raise ValueError("restored imagination intent lost its exact raw source extent")
        if not session._imagination_restore_custody:
            raise ValueError("restored selected intent has no actual original choice source custody")
        origin = session._imagination_restore_custody[0]
        with session.source_snapshot.protocol_admission():
            origin.extra_leases.append(session.root._ultra_native_host.resources.hooks().acquire(
                raw_extent[0] * 24 + 262144, "native inherited exact CURRENT selected intent metadata"))
        if session.brain.conversation.entry_reference("trace", names[0]) != source_ref:
            raise ValueError("restored imagination intent changed across its exact metadata admission")
        row = session.brain.conversation.payload_by_id("trace", names[0])
        record = None if type(row) is not dict else row.get("intent")
        validate_intent(record)
        if digest(record) != pointer["intentSha256"] or record["sourceActionId"] != action["actionId"]:
            raise ValueError("restored imagination intent has another original selected record")
        from .native_action_protocol import action_fingerprint
        choice = session._imagination_choices.get(action_fingerprint(action))
        if choice is None: raise ValueError("restored imagination intent has no original producer source")
        origin = next(value for value in session._imagination_restore_custody if value.pointer["fingerprint"] == choice.fingerprint)
        selected = UltraInheritedRestoredSelection(_KEY, origin, action)
        restore_original_imagination_intent(session, choice, selected, action, record, pointer)


__all__ = ["restore_inherited_imagination", "require_original_choice_restore", "require_restored_imagination_selection",
    "original_artifact_restore", "require_original_artifact_restore"]
