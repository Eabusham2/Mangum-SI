"""Authenticate an original cursor against the SAME preserved native owners.

CURRENT complete pointers can advance without changing any native authority.
This narrow capability verifies all neural bytes/credits/history/activity and
plain-memory streams against the selected immutable source before decoding.
It never relabels a cursor, installs old pointers as new learned authority,
loads another brain, or reads/restores process RNG.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
import copy
import hashlib
from pathlib import Path
import struct
import threading
import weakref

from .ultra_state_store import ByteSource, VerifiedBlob


_KEY = object()
_CHUNK = 65536
_PARTICIPANT_KEY = object()
_PARTICIPANTS = weakref.WeakSet()
_PARTICIPANT_BINDINGS = weakref.WeakKeyDictionary()
_PARTICIPANT_ENTRY = ("id", "parentId", "regionPath", "rootTurnId", "sourceEnginePath", "sourceCheckpointId",
    "sourceManifestSha256", "sourceBindingId", "originalTurnId")


class UltraInheritedAdoptionBaseline:
    """Owned scalar adoption frontier from the immutable ORIGINAL parent.

    The counters/row high-water/job identities are not the changing CURRENT
    runtime. This owner stores no model, tensors or permission capability.
    Its independent metadata charge follows the session until cleanup ACK.
    """
    def __init__(self, metadata, host_state, resources):
        from .ultra_host_activity_state import metadata_bound
        counters, pending = metadata["counters"], metadata.get("pending_chat_slow_learning", [])
        lifecycle = host_state["activity"]["lifecycle"]
        if type(counters) is not dict or type(pending) is not list:
            raise ValueError("inherited original adoption frontier lost its counters/job metadata")
        self._custody = None
        self._lease = resources.acquire(metadata_bound(counters) + metadata_bound(pending) + 4096,
            "Ultra immutable ORIGINAL inherited adoption frontier")
        self.closed = False
        try:
            self.before_counters = copy.deepcopy(counters)
            self.before_replay_sequence = int(host_state["replay"]["highWaterId"])
            self.before_pending = frozenset(row["jobId"] for row in pending)
            self.before_lifecycle = {public: int(lifecycle[internal]) for public, internal in (
                ("settledExperiences", "settled_experiences"), ("settledRestCycles", "settled_rest_cycles"),
                ("expiredAfterimages", "expired_afterimages"), ("reinforcementEvents", "reinforcement_events"))}
        except BaseException as operation:
            try: self.close()
            except BaseException as cleanup: raise cleanup from operation
            raise

    def close(self):
        if self.closed: return
        try:
            if self._custody is not None:
                self._custody.close(); self._custody = None
            self._lease.release()
        except BaseException as error:
            error.retirement_owner = self
            raise
        self._lease, self.closed = None, True


def _original_adoption_baseline(root, entry, source, resources):
    """Use actual immutable source custody, never CURRENT counters as zero."""
    from .ultra_private_parent import _open_immutable_parent_source
    from .connected_execution import _inside, _digest, _verify_files
    from .execution_checkpoint import ExecutionCheckpointStore
    from .ultra_complete_state import validate_parent
    path = _inside(root.storage_path, entry["sourceEnginePath"])
    # A transferred generic staging capability cannot be validated as a
    # readonly original. Issue the existing distinct read-only file custody
    # instead, for paired AND generic parents, and retain it with this owner.
    original = _open_immutable_parent_source(path, "inherited-original-adoption", policy=root.resource_policy)
    result = None
    try:
        if (original.parent_id != entry["parentId"] or original.metadata_sha256 != source.original_metadata_sha256
                or original.metadata["ultra_state"] != source.original_metadata["ultra_state"]):
            raise ValueError("inherited adoption ORIGINAL header differs from its authenticated historical source")
        manifest = ExecutionCheckpointStore(original.engine, entry["parentId"], policy=root.resource_policy).current(entry["sourceCheckpointId"])
        if (_digest(manifest) != entry["sourceManifestSha256"] or manifest["bindingId"] != entry["sourceBindingId"]
                or manifest["frontier"]["turnId"] != entry["originalTurnId"]):
            raise ValueError("inherited adoption ORIGINAL capsule changed its exact queue proof")
        _verify_files(original.engine, manifest, require_supported=False)
        pointer, metadata = validate_parent(original.metadata)
        if pointer != original.pointer:
            raise ValueError("inherited adoption ORIGINAL complete pointer changed")
        _store, state, _manifest = original._stage.source_store("ultra-state/host", pointer)
        if state["metadata"] != metadata or state["brainId"] != entry["parentId"]:
            raise ValueError("inherited adoption ORIGINAL host bytes differ from their exact parent metadata")
        result = UltraInheritedAdoptionBaseline(metadata, state, resources)
        result._custody = original
        original.validate()
        return result
    except BaseException as operation:
        retained = getattr(operation, "retirement_owner", None)
        if result is None and type(retained) is UltraInheritedAdoptionBaseline:
            retained._custody = original
            raise
        try:
            if result is not None: result.close()
            else: original.close()
        except BaseException as cleanup: raise cleanup from operation
        raise


def _leaf(value):
    if type(value) is bytes: return len(value), hashlib.sha256(value).digest()
    if type(value) not in (ByteSource, VerifiedBlob): return None
    digest, total = hashlib.sha256(), 0
    iterator = iter(value.iter_chunks())
    try:
        for raw in iterator:
            if type(raw) is not bytes or not raw or len(raw) > 16 * 1024 * 1024:
                raise ValueError("native inherited byte leaf exceeded its admitted bounded profile")
            total += len(raw); digest.update(raw)
    finally:
        close = getattr(iterator, "close", None)
        if close is not None: close()
    if total != value.size: raise ValueError("native inherited source leaf has a different exact length")
    return total, digest.digest()


def require_same_native_state(current, original, *, label="native state", depth=0):
    """Closed semantic bytes, not pointer/revision guesses or float masters."""
    if depth > 128: raise ValueError("native inherited state exceeds its closed nesting contract")
    left = _leaf(current)
    if left is not None:
        if left != _leaf(original): raise ValueError(label + " changed from the exact inherited source bytes")
        return
    if type(current) is not type(original): raise ValueError(label + " changed its native schema/type")
    kind = type(current)
    if kind is dict:
        if current.keys() != original.keys(): raise ValueError(label + " changed its native field closure")
        for key, value in current.items(): require_same_native_state(value, original[key], label=label + "." + str(key), depth=depth + 1)
    elif kind in (tuple, list):
        if len(current) != len(original): raise ValueError(label + " changed its retained native member count")
        for position, (left, right) in enumerate(zip(current, original)):
            require_same_native_state(left, right, label=label + "." + str(position), depth=depth + 1)
    elif kind is float:
        if struct.pack("<d", current) != struct.pack("<d", original): raise ValueError(label + " changed its exact floating control bits")
    elif current is None or kind in (str, int, bool):
        if current != original: raise ValueError(label + " changed its retained native metadata")
    else: raise ValueError(label + " contains unsupported executable or implicit state")


def actual_inherited_source(root, entry):
    from .ultra_connected_host import UltraConnectedBrainHost
    from .ultra_private_parent import UltraPrivateParentSource
    host = root.__dict__.get("_ultra_native_host")
    if type(host) is not UltraConnectedBrainHost or host._closed:
        raise ValueError("inherited native source requires its actual same-allocation connected host")
    from .connected_execution import validated_connected_executions
    queue = validated_connected_executions(root.connected_executions)
    selected = [value for value in queue["entries"] if value["id"] == entry.get("id")]
    if len(selected) != 1 or selected[0] != entry:
        raise ValueError("inherited native source is not the exact current root queue entry")
    source = None
    for position, region in enumerate(entry["regionPath"]):
        matches = [value for value in host._parent_shells if value.region_id == region]
        if len(matches) != 1: raise ValueError("inherited source lost its exact preserved regional lifetime")
        source = matches[0]
        if (type(source) is not UltraPrivateParentSource or not source._transferred or source._adopted_by is not host
                or source.policy is not root.resource_policy or source.brain.resource_policy is not root.resource_policy):
            raise ValueError("inherited source is not the actual privately restored same-brain custody")
        if position + 1 < len(entry["regionPath"]):
            host = source.host
            if type(host) is not UltraConnectedBrainHost: raise ValueError("inherited source path has no preserved nested native forest")
    if source is None or source.brain.brain_id != entry["parentId"]:
        raise ValueError("inherited source changes its original brain author")
    return source


class UltraInheritedSelectedParticipant:
    """Actual committed provenance/membership, NEVER generation permission.

    The original execution view/snapshot may close. The existing private
    parent delegation, not a weak reference or JSON author flag, then owns
    this receipt and its admitted metadata until genuine lifetime cleanup.
    Current mutation/learning still needs its normal Root operation/journal.
    """
    def __init__(self, key, intent):
        if key is not _PARTICIPANT_KEY:
            raise TypeError("Ultra selected membership requires its actual source preparation")
        from .ultra_inherited_imagination import require_inherited_imagination_intent
        intent = require_inherited_imagination_intent(intent, intent.session)
        session = intent._require()
        from .ultra_inherited_imagination import UltraInheritedImaginationSelection, _SELECTIONS
        producer = intent.choice.selection
        if type(producer) is not UltraInheritedImaginationSelection or producer not in _SELECTIONS:
            raise ValueError("cold original DATA needs its actual verified load/adoption participant issuer; it cannot prepare a LIVE receipt")
        self.root, self.source = session.root, actual_inherited_source(session.root, session.entry)
        self.delegation = self.source.brain.__dict__.get("_ultra_inherited_execution_delegation")
        from .ultra_inherited_execution import UltraInheritedExecutionDelegation
        if type(self.delegation) is not UltraInheritedExecutionDelegation:
            raise ValueError("Ultra selected participant has no actual original adoption delegation")
        self.delegation.require_participant_source(self.root, session.entry)
        self.intent, self.entry_id, self.thread = intent, session.entry["id"], threading.get_ident()
        self.lease, self.phase = None, "preparing"
        self._metadata_admission = None
        self.entry_identity = self.data = self.data_sha = self.root_parent = None
        self.stage_group = None
        self.modules = self.owners = self.addresses = None
        self.media_family = None
        _PARTICIPANTS.add(self)

    def prepare(self):
        intent, root = self.intent, self.root
        intent._require()
        if self.phase != "preparing" or self.lease is not None:
            raise RuntimeError("Ultra participant preparation cannot replace its original owner")
        from .ultra_host_activity_state import metadata_bound, canonical
        session = intent.session
        identity = {name: session.entry[name] for name in _PARTICIPANT_ENTRY}
        result = self.source.host.result
        groups = (result.owners, result.recurrence_owners, result.cortical_owners, result.substrate_owners)
        if any(type(values) is not tuple for values in groups):
            raise ValueError("Ultra selected participant has no actual original registered contributor inventory")
        domain = root._ultra_native_host.result.domain
        contributor_bound = sum(2048 + sum(128 + len(part) * 64 for part in domain.qualified_address(owner))
            for values in groups for owner in values)
        # Intent retains self BEFORE this first fallible admission. Nothing
        # here copies a model, a learned array or an old SourceSnapshot.
        with intent.snapshot.protocol_admission():
            self._admit_metadata(
                262144 + contributor_bound
                    + metadata_bound(identity) * 16 + metadata_bound(intent.record["predictionRef"]) * 16)
        intent._require()
        self.delegation.require_participant_source(root, session.entry)
        if {name: session.entry[name] for name in _PARTICIPANT_ENTRY} != identity:
            raise ValueError("Ultra selected participant changed its original queue identity during admission")
        from .ultra_native_brain_host import MODULE_NAMES
        child, host = self.source.brain, self.source.host
        if (result is not host.result or any(current is not original for current, original in zip(
                (result.owners, result.recurrence_owners, result.cortical_owners, result.substrate_owners), groups))):
            raise ValueError("Ultra participant original contributor inventory changed during admission")
        modules = tuple(getattr(child, name) for name in MODULE_NAMES)
        if any(module is not getattr(host.result.module, name) for name, module in zip(MODULE_NAMES, modules)):
            raise ValueError("Ultra selected participant omitted an actual registered child module")
        self.entry_identity, self.modules = copy.deepcopy(identity), modules
        self.owners = tuple(owner for values in groups for owner in values)
        domain = root._ultra_native_host.result.domain
        self.addresses = tuple(tuple(domain.qualified_address(owner)) for owner in self.owners)
        self.data = {"format": "omni-ultra-selected-participant-source", "version": 1,
            "rootBrainId": root.brain_id, "rootExecutionId": session.entry["id"], "rootTurnId": session.root_turn_id,
            "sourceBrainId": child.brain_id, "sourceTurnId": session.original_turn_id,
            "sourceActionId": intent.action_id, "rootActionId": intent.record["rootActionId"],
            "predictionRef": copy.deepcopy(intent.record["predictionRef"]),
            "predictionSha256": intent.record["predictionSha256"], "intentSha256": hashlib.sha256(canonical(intent.record)).hexdigest(),
            "sourceIntentRef": copy.deepcopy(intent.source_ref), "rootIntentRef": copy.deepcopy(intent.root_ref),
            "sourceParent": None, "sourceMetadataSha256": None, "sourceConversation": None,
            "contributorAddresses": [list(value) for value in self.addresses]}
        self.data_sha = hashlib.sha256(canonical(self.data)).hexdigest()
        _PARTICIPANT_BINDINGS[self] = (root, self.source, self.delegation, root._ultra_native_host,
            host, root.resource_policy, modules, copy.deepcopy(self.entry_identity), self.owners, self.addresses, self.data_sha)
        self.phase = "prepared"

    def _admit_metadata(self, byte_count):
        """Actual selected membership owns its lower grant before RETURN."""
        from .offload import ResourcePolicy, _PolicyResourceLease
        from .shared_resource_ledger import SharedAllocationLease
        if self not in _PARTICIPANTS or type(self.root.resource_policy) is not ResourcePolicy:
            raise TypeError("selected participant metadata needs its actual original Root policy")
        if self._metadata_admission is not None:
            self._resolve_metadata()
            if self._metadata_admission["pending"]: raise RuntimeError("original selected membership admission remains unresolved")
            if self.lease is not None: return
            if not self._metadata_admission.get("refused"): raise RuntimeError("original selected membership grant cannot be replaced")
        self._metadata_admission = {"bytes": byte_count, "pending": True, "error": None}
        try:
            value = self.root.resource_policy.reserve_ram(byte_count, "Ultra exact selected original participant provenance custody")
            lower = value._lease if type(value) is _PolicyResourceLease else value
            if type(lower) is not SharedAllocationLease or lower.kind != "ram" or lower.ledger is not self.root.resource_policy.shared_ledger:
                raise ValueError("selected membership received another actual lower metadata owner")
            self.lease, self._metadata_admission["pending"] = lower, False
        except BaseException as error:
            self._metadata_admission["error"] = error
            self._resolve_metadata()
            raise

    def _resolve_metadata(self):
        from .offload import ResourcePolicy, _PolicyResourceLease, NeuralStateResourcePause
        from .shared_resource_ledger import SharedAllocationLease, SharedResourceLedger, SharedQuotaPause
        record = self._metadata_admission
        if record is None or not record["pending"] or record["error"] is None: return
        policy, seen, trace = self.root.resource_policy, False, record["error"].__traceback__
        while trace is not None:
            frame = trace.tb_frame
            if (frame.f_code is ResourcePolicy.reserve_ram.__code__ and frame.f_locals.get("self") is policy
                    and frame.f_locals.get("estimated_bytes") == record["bytes"]
                    and frame.f_locals.get("operation") == "Ultra exact selected original participant provenance custody"):
                seen = True
                lower = frame.f_locals.get("lease")
                if type(lower) is _PolicyResourceLease: lower = lower._lease
                if type(lower) is SharedAllocationLease and lower.kind == "ram" and lower.ledger is policy.shared_ledger:
                    self.lease, record["pending"], record["error"] = lower, False, None
                    return
                status = frame.f_locals.get("status")
                if (type(record["error"]) is NeuralStateResourcePause and "lease" not in frame.f_locals
                        and type(status) is dict and status == record["error"].status and status.get("memoryPressure") is True):
                    record["pending"], record["refused"] = False, True
                    return
            trace = trace.tb_next
        cause = record["error"].__cause__
        trace = cause.__traceback__ if seen and type(cause) is SharedQuotaPause else None
        while trace is not None:
            frame = trace.tb_frame
            if (frame.f_code is SharedResourceLedger.reserve.__code__ and frame.f_locals.get("self") is policy.shared_ledger
                    and frame.f_locals.get("kind") == "ram" and frame.f_locals.get("owner") == policy.shared_resource_owner_id
                    and frame.f_locals.get("byte_count") == record["bytes"] and frame.f_locals.get("status") == cause.status):
                record["pending"], record["refused"] = False, True
                return
            trace = trace.tb_next

    def stage(self, intent, group, child_owner, root_owner):
        from .ultra_host_activity_state import canonical
        if self.phase == "committed":
            if self.data["intentSha256"] != hashlib.sha256(canonical(intent.record)).hexdigest():
                raise ValueError("Ultra committed participant cannot replace its original intent")
            return require_ultra_selected_participant(self.root, self)
        if self.intent is not intent or self.phase not in ("prepared", "staged"):
            raise ValueError("Ultra selected participant changed its original preparation")
        self._require_membership()
        from .ultra_complete_group import UltraCompleteStateGroup
        if (type(group) is not UltraCompleteStateGroup or child_owner.brain is not self.source.brain
                or root_owner.brain is not self.root):
            raise TypeError("Ultra participant source needs the actual Root/child checkpoint group")
        group.require_owner(child_owner); group.require_owner(root_owner)
        self.delegation._require_group(self.source.brain, group)
        record = group.records.get(child_owner)
        if record is None or record["metadata"].get("conversation") != self.source.brain.conversation.integrity():
            raise ValueError("Ultra selected participant source precedes its actual child SQL/Parent CAS")
        from .execution_state_codec import file_digest
        data = dict(self.data, sourceParent=copy.deepcopy(record["parent"]),
            sourceMetadataSha256=file_digest(self.source.brain.engine_path / "brain.json"),
            sourceConversation=copy.deepcopy(record["metadata"]["conversation"]))
        from .ultra_inherited_imagination_files import validate_selected_participant
        validate_selected_participant(data)
        self.data, self.data_sha = data, hashlib.sha256(canonical(data)).hexdigest()
        old = _PARTICIPANT_BINDINGS[self]
        _PARTICIPANT_BINDINGS[self] = (*old[:-1], self.data_sha)
        self.stage_group, self.phase = group, "staged"

    def committed(self, intent, group, root_owner):
        if self.phase == "committed":
            return require_ultra_selected_participant(self.root, self)  # Fixed same original membership ACK only.
        if self.intent is not intent or self.phase != "staged" or self.stage_group is not group:
            raise ValueError("Ultra selected participant lacks its exact staged original source")
        session = intent._require()
        group.require_owner(root_owner)
        if (root_owner.brain is not self.root or not group.is_staging(root_owner)
                or session._imagination_commit_scope != (group, root_owner) or not session._committed):
            raise ValueError("Ultra selected participant did not enter the actual lexical Root commit callback")
        from .root_metadata_publication import require_complete_publication
        parent = self.root.__dict__.get("ultra_state_manifest")
        require_complete_publication(self.root.engine_path, parent)
        # Record genuine fate and strong ownership BEFORE later fallible
        # row/file/cleanup work. A lost callback ACK must not unpublish it.
        self.root_parent, self.phase = copy.deepcopy(parent), "committed"
        self.delegation.retain_selected_participant(self)
        self.intent, self.stage_group = None, None
        return require_ultra_selected_participant(self.root, self)

    def _require_membership(self):
        from .ultra_host_activity_state import canonical
        binding = _PARTICIPANT_BINDINGS.get(self)
        if (self not in _PARTICIPANTS or binding is None or self.phase not in ("prepared", "staged", "committed")
                or threading.get_ident() != self.thread or self.root is not binding[0] or self.source is not binding[1]
                or self.delegation is not binding[2] or self.root.__dict__.get("_ultra_native_host") is not binding[3]
                or self.source.host is not binding[4] or self.root.resource_policy is not binding[5]
                or self.modules != binding[6] or self.entry_identity != binding[7]
                or self.owners is not binding[8] or self.addresses is not binding[9]
                or self.data_sha != binding[10] or hashlib.sha256(canonical(self.data)).hexdigest() != binding[10]):
            raise ValueError("Ultra selected participant changed its actual issued source/membership")
        entry = next((row for row in self.root.connected_executions["entries"] if row["id"] == self.entry_id), None)
        if entry is None or {name: entry[name] for name in _PARTICIPANT_ENTRY} != self.entry_identity:
            raise ValueError("Ultra selected participant lost its original Root queue author/frontier")
        self.delegation.require_participant_source(self.root, entry)
        from .ultra_native_brain_host import MODULE_NAMES
        if any(getattr(self.source.brain, name) is not module or getattr(self.source.host.result.module, name) is not module
                for name, module in zip(MODULE_NAMES, self.modules)):
            raise ValueError("Ultra selected contributor subset is no longer its registered original child")
        domain = self.root._ultra_native_host.result.domain
        if any(getattr(owner, "_closed", False) or tuple(domain.qualified_address(owner)) != address
                for owner, address in zip(self.owners, self.addresses)):
            raise ValueError("Ultra original contributor was removed/replaced, not merely advanced by unrelated learning")
        return entry

    def acknowledge_root_publication(self, intent, publication):
        from .ultra_inherited_imagination_publication import require_imagination_publication
        original = require_imagination_publication(publication, self.root, intent)
        if self.phase == "committed":
            require_ultra_selected_participant(self.root, self)
            if self.media_family is None and getattr(intent.choice, "media_family", None) is not None:
                intent.choice.media_family.delegate_to(self, intent, publication)
            return self
        if (self.intent is not intent or self.phase != "staged" or self.data["sourceParent"] != original[1]
                or self.data["intentSha256"] != original[0]):
            raise ValueError("Ultra participant observer changed its original prepared child publication")
        self._require_membership()
        self.root_parent, self.phase = copy.deepcopy(publication.parent), "committed"
        self.delegation.retain_selected_participant(self)  # Strong fate before later validation/return ACK.
        if getattr(intent.choice, "media_family", None) is not None:
            intent.choice.media_family.delegate_to(self, intent, publication)
        self.intent, self.stage_group = None, None
        return require_ultra_selected_participant(self.root, self)

    def contributor_roots(self, root):
        require_ultra_selected_participant(root, self)
        return self.modules  # Existing actual child roots, never new Root/unused sibling leaves.

    def contributor_owners(self, root):
        require_ultra_selected_participant(root, self)
        return self.owners  # Fixed ORIGINAL owner subset; new sibling/growth leaves are not historical credit.

    def original_source(self, root):
        require_ultra_selected_participant(root, self)
        return self.source

    def close_prepared(self, intent):
        if self.phase == "retired": return
        if self.intent is not intent or self.phase not in ("preparing", "prepared", "staged", "retiring"):
            raise RuntimeError("committed Ultra participant custody belongs to its actual adoption delegation")
        if not intent.session._closing and intent.session._imagination_rebind_scope is not intent.session._imagination_rebind_key:
            raise RuntimeError("prepared Ultra participant cleanup requires its actual source settlement")
        self._retire()

    def close_delegated(self, delegation):
        if self.phase == "retired": return
        if self.delegation is not delegation or not delegation._closing_participants:
            raise RuntimeError("Ultra participant lifetime cleanup requires its actual closing delegation")
        self._retire()

    def _retire(self):
        self.phase = "retiring"
        self._resolve_metadata()
        if self._metadata_admission is not None and self._metadata_admission["pending"]:
            raise RuntimeError("selected participant retains its unknown original metadata grant") from self._metadata_admission["error"]
        if self.media_family is not None:
            self.media_family.close_delegated(self); self.media_family = None
        self.data = self.modules = self.owners = self.addresses = self.entry_identity = self.root_parent = None
        _PARTICIPANT_BINDINGS.pop(self, None)
        if self.lease is not None: self.lease.release(); self.lease = None
        self._metadata_admission = None
        self.root = self.source = self.delegation = self.intent = self.stage_group = None
        self.phase = "retired"


def prepare_ultra_selected_participant(intent):
    """Actual Intent-owned pre-admission, not a public or DATA constructor."""
    value = getattr(intent, "selected_participant", None)
    if value is None:
        session = intent._require()
        source = actual_inherited_source(session.root, session.entry)
        from .ultra_inherited_execution import UltraInheritedExecutionDelegation
        delegation = source.brain.__dict__.get("_ultra_inherited_execution_delegation")
        if type(delegation) is not UltraInheritedExecutionDelegation:
            raise ValueError("Ultra selected participant lost its actual original delegation")
        previous = delegation.selected_participant(session.root.brain_id, session.entry["id"], intent.record["rootActionId"])
        if previous is not None:
            value = require_ultra_selected_participant(session.root, previous)
            from .ultra_host_activity_state import canonical
            if value.data["intentSha256"] != hashlib.sha256(canonical(intent.record)).hexdigest():
                raise ValueError("Ultra selected participant retry changed its immutable original intent")
            intent.selected_participant = value
            return value
        value = UltraInheritedSelectedParticipant(_PARTICIPANT_KEY, intent)
        intent.selected_participant = value  # BEFORE the first fallible resource callback.
    if type(value) is not UltraInheritedSelectedParticipant or value not in _PARTICIPANTS:
        raise TypeError("Ultra participant preparation lost its privately issued actual owner")
    if value.phase == "preparing": value.prepare()
    return value


def reissue_loaded_ultra_selected_participants(root, plan):
    """Original membership from the ACTUAL verified Complete2 load only.

    This never restores an old execution/generation permission, cue Tensor,
    RNG, SourceSnapshot or compute lease. A later actual current Root journal
    owns learning. Imported/cold DATA alone cannot call this issuance branch.
    """
    from .ultra_connected_restore import UltraConnectedRestorePlan
    from .ultra_native_brain_host import MODULE_NAMES
    from .ultra_inherited_execution import UltraInheritedExecutionDelegation
    from .ultra_inherited_imagination_files import validate_selected_participant, validate_intent
    from .ultra_host_activity_state import canonical, metadata_bound
    if type(plan) is not UltraConnectedRestorePlan or plan.brain is not root:
        raise TypeError("Ultra original membership requires its actual verified connected restore plan")
    plan._require_live(root._ultra_native_host)
    from .ultra_connected_complete_header import _parent
    selected_parent = root.ultra_state_manifest
    if (not plan._memory_adopted or _parent(selected_parent, root.brain_id) != plan.pointer
            or selected_parent["metadataSha256"] != plan.metadata_sha.hex()
            or root.connected_executions != plan.metadata.get("connected_executions")):
        raise ValueError("Ultra original membership precedes the actual restored complete Root/components")
    # These SAME original boundaries were prepared by load_complete before
    # construction and checked again AFTER all real role/ledger restoration.
    plan._metadata_identity_proofs.validate()
    history = plan._metadata_publication_history
    if history is not None: history.validate()
    for entry in root.connected_executions["entries"]:
        pointers = entry.get("ultraNativeResume", {}).get("imaginationIntents", ())
        for pointer in pointers:
            original = pointer.get("participant")
            if original is None: continue  # Legacy pending DATA never manufactures historical membership.
            original = validate_selected_participant(original)
            if original["rootBrainId"] != root.brain_id:
                continue  # Imported original-author DATA stays dormant; no identity rewrite/old grant.
            source = actual_inherited_source(root, entry)
            delegation = source.brain.__dict__.get("_ultra_inherited_execution_delegation")
            if type(delegation) is not UltraInheritedExecutionDelegation:
                raise ValueError("loaded original membership lost its actual adoption delegation")
            delegation.require_participant_source(root, entry)
            previous = delegation.selected_participant(root.brain_id, entry["id"], original["rootActionId"])
            if previous is not None:
                value = require_ultra_selected_participant(root, previous)
                if value.data != original: raise ValueError("loaded original membership cannot replace another same-author receipt")
                continue
            if (original["rootBrainId"] != root.brain_id or original["rootExecutionId"] != entry["id"]
                    or original["rootTurnId"] != entry["rootTurnId"] or original["sourceBrainId"] != source.brain.brain_id
                    or original["sourceTurnId"] != entry["originalTurnId"]
                    or original["sourceActionId"] != pointer["sourceActionId"] or original["intentSha256"] != pointer["intentSha256"]
                    or original["sourceIntentRef"] != pointer["sourceRef"] or original["rootIntentRef"] != pointer["rootRef"]):
                raise ValueError("loaded participant cannot rewrite original authors/actions/intent provenance")
            child, result, domain = source.brain, source.host.result, root._ultra_native_host.result.domain
            groups = (result.owners, result.recurrence_owners, result.cortical_owners, result.substrate_owners)
            actual = {}
            for group in groups:
                for owner in group:
                    address = tuple(domain.qualified_address(owner))
                    if address in actual and actual[address] is not owner: raise ValueError("loaded original contributor address is ambiguous")
                    actual[address] = owner
            addresses = tuple(tuple(address) for address in original["contributorAddresses"])
            if any(address not in actual for address in addresses):
                # Ordinary current work still loads. ONLY this old action has
                # no LIVE original subset; its immutable pending DATA remains.
                continue
            # Exact repository-owned class, not a fake model/scope. The REAL
            # restored private modules below remain the only native owners.
            value = object.__new__(UltraInheritedSelectedParticipant)
            value.root, value.source, value.delegation = root, source, delegation
            value.intent, value.entry_id, value.thread = None, entry["id"], threading.get_ident()
            value.lease, value.phase, value._metadata_admission = None, "preparing", None
            value.entry_identity = value.data = value.data_sha = value.root_parent = None
            value.stage_group = value.modules = value.owners = value.addresses = value.media_family = None
            _PARTICIPANTS.add(value)
            delegation._selected_unsettled.append(value)  # BEFORE ANY new allocation/read/callback.
            references = (original["predictionRef"], original["sourceIntentRef"], original["rootIntentRef"])
            sizes = []
            for brain, reference in zip((child, child, root), references):
                row = brain.conversation.connection.execute("SELECT length(CAST(payload_json AS BLOB)) FROM entries WHERE entry_key=?",
                    (reference["sourceRef"],)).fetchone()
                if row is None or type(row[0]) is not int or row[0] < 1:
                    raise ValueError("loaded original participant lost its actual original raw ledger payload")
                sizes.append(row[0])
            value._admit_metadata(262144 + metadata_bound(original) * 32 + sum(sizes) * 32)
            plan._require_live(root._ultra_native_host)
            delegation.require_participant_source(root, entry)
            if (_parent(root.ultra_state_manifest, root.brain_id) != plan.pointer
                    or root.ultra_state_manifest["metadataSha256"] != plan.metadata_sha.hex()
                    or root.connected_executions != plan.metadata["connected_executions"]):
                raise ValueError("loaded original membership changed its actual selected Root queue during admission")
            for brain, reference in zip((child, child, root), references):
                if brain.conversation.entry_reference("trace", reference["sourceRef"][6:]) != reference:
                    raise ValueError("loaded participant's original author/row bytes changed during admission")
            head = original["sourceConversation"]
            row = child.conversation.connection.execute("SELECT row_sha256 FROM entries WHERE sequence=?", (head["headSequence"],)).fetchone()
            if row != (head["headSha256"],):
                raise ValueError("loaded original contributor rows lost their authenticated original ledger prefix")
            prediction = child.conversation.payload_by_id("trace", original["predictionRef"]["sourceRef"][6:])
            child_intent = child.conversation.payload_by_id("trace", original["sourceIntentRef"]["sourceRef"][6:])
            intent_row = root.conversation.payload_by_id("trace", original["rootIntentRef"]["sourceRef"][6:])
            intent = validate_intent(None if intent_row is None else intent_row.get("intent"))
            if (prediction is None or hashlib.sha256(canonical(prediction.get("prediction"))).hexdigest() != original["predictionSha256"]
                    or hashlib.sha256(canonical(intent)).hexdigest() != original["intentSha256"]
                    or child_intent is None or child_intent.get("intent") != intent
                    or intent["predictionRef"] != original["predictionRef"]):
                raise ValueError("loaded original participant changed its original selected prediction/cue/RNG source")
            modules = tuple(getattr(child, name) for name in MODULE_NAMES)
            if any(module is not getattr(source.host.result.module, name) for name, module in zip(MODULE_NAMES, modules)):
                raise ValueError("loaded original participant has another current registered module family")
            result, domain = source.host.result, root._ultra_native_host.result.domain
            groups = (result.owners, result.recurrence_owners, result.cortical_owners, result.substrate_owners)
            actual = {}
            for group in groups:
                for owner in group:
                    address = tuple(domain.qualified_address(owner))
                    if address in actual and actual[address] is not owner: raise ValueError("loaded original contributor address is ambiguous")
                    actual[address] = owner
            addresses = tuple(tuple(address) for address in original["contributorAddresses"])
            if any(address not in actual for address in addresses):
                raise ValueError("loaded original contributor changed during admission; no all-current-leaf fallback")
            value.modules, value.owners, value.addresses = modules, tuple(actual[address] for address in addresses), addresses
            value.entry_identity = copy.deepcopy({name: entry[name] for name in _PARTICIPANT_ENTRY})
            value.data, value.data_sha = copy.deepcopy(original), hashlib.sha256(canonical(original)).hexdigest()
            value.root_parent, value.phase = copy.deepcopy(selected_parent), "committed"
            _PARTICIPANT_BINDINGS[value] = (root, source, delegation, root._ultra_native_host,
                source.host, root.resource_policy, modules, copy.deepcopy(value.entry_identity), value.owners, addresses, value.data_sha)
            delegation.retain_selected_participant(value)
            require_ultra_selected_participant(root, value)
    return root


def find_ultra_selected_participant(root, entry, action_id):
    """Only an extant privately issued LIVE receipt; never cold DATA reissue."""
    source = actual_inherited_source(root, entry)
    from .ultra_inherited_execution import UltraInheritedExecutionDelegation
    delegation = source.brain.__dict__.get("_ultra_inherited_execution_delegation")
    if type(delegation) is not UltraInheritedExecutionDelegation:
        raise ValueError("Ultra participant lookup lost its actual original adoption lifetime")
    selection = delegation.selected_participant(root.brain_id, entry["id"], action_id)
    return None if selection is None else require_ultra_selected_participant(root, selection)


def require_ultra_selected_participant(root, selection):
    if (type(selection) is not UltraInheritedSelectedParticipant or selection not in _PARTICIPANTS
            or selection.phase != "committed" or selection.root is not root):
        raise TypeError("Ultra selection is not an actual LIVE Root-committed participant receipt")
    selection._require_membership()
    if not selection.delegation.owns_selected_participant(selection):
        raise ValueError("Ultra selected participant has no strong actual adoption custody")
    child, data = selection.source.brain, selection.data
    if (child.conversation.entry_reference("trace", "ultra-action-prediction:" + data["sourceActionId"]) != data["predictionRef"]
            or child.conversation.entry_reference("trace", "ultra-inherited-imagination-intent:" + data["sourceActionId"]) != data["sourceIntentRef"]
            or root.conversation.entry_reference("trace", "ultra-inherited-imagination-intent:" + data["rootActionId"]) != data["rootIntentRef"]):
        raise ValueError("Ultra selected participant's original prediction/intent rows changed")
    return selection


@contextmanager
def _conversation_source(brain, expected, resources):
    """Stable same-ledger read transaction and admitted maximum-row scratch."""
    connection = brain.conversation.connection
    if connection.in_transaction:
        raise RuntimeError("inherited conversation source has an unfinished SQL mutation")
    query_only = int(connection.execute("PRAGMA query_only").fetchone()[0])
    lease = None
    connection.execute("PRAGMA query_only=ON")
    try:
        connection.execute("BEGIN")
        maximum = int(connection.execute("SELECT COALESCE(MAX(LENGTH(CAST(payload_json AS BLOB))),0) FROM entries").fetchone()[0])
        lease = resources.acquire(maximum * 8 + 65536, "Ultra exact inherited conversation maximum-row and chain validation")
        before = brain.conversation.integrity()
        if before != expected:
            raise ValueError("inherited conversation source moved beyond its exact original committed head")
        yield
        if brain.conversation.integrity() != before:
            raise ValueError("inherited conversation rows changed during source decoding")
    finally:
        try:
            if lease is not None:
                try: lease.release()
                except BaseException as error:
                    if getattr(error, "retirement_owner", None) is None: error.retirement_owner = lease
                    raise
        finally:
            connection.rollback()
            connection.execute("PRAGMA query_only=" + str(query_only))


@contextmanager
def _decode_read_fence(closure):
    """Projection/Rec writes denied; legitimate nested cortical readers work."""
    from . import ultra_native_neural_state as neural
    with ExitStack() as stack:
        capabilities = {}
        for owner in closure.projections:
            capabilities[id(owner)] = stack.enter_context(owner._mutation("inherited-cursor-decode"))
        for owner in closure.recurrences:
            capabilities[id(owner)] = stack.enter_context(owner._learned_phase())
        for owner in closure.cortical: stack.enter_context(owner.read_scope())
        marker = object()
        for node in closure.activity: node.__dict__[neural._FENCE] = marker
        try: yield capabilities
        finally:
            for node in closure.activity:
                if node.__dict__.get(neural._FENCE) is marker: node.__dict__.pop(neural._FENCE)


class UltraInheritedCursorBinding:
    def __init__(self, key, root, source, entry, original, manifest):
        if key is not _KEY: raise ValueError("inherited cursor binding must come from actual native source comparison")
        from .connected_execution import _digest
        self.root, self.source, self.brain, self.entry = root, source, source.brain, entry
        self.original, self.manifest_sha = original, _digest(manifest)
        self.thread, self.active, self.used = threading.get_ident(), False, False
        self._decode_capabilities, self._whole = None, None
        self._observation_authority, self._authority_taken = None, False
        self._adoption_baseline, self._baseline_taken = None, False

    def retain_adoption_baseline(self):
        if (not self.active or self.thread != threading.get_ident() or self._baseline_taken
                or type(self._adoption_baseline) is not UltraInheritedAdoptionBaseline or self._adoption_baseline.closed):
            raise RuntimeError("inherited ORIGINAL adoption frontier must transfer once inside its exact source binding")
        self._baseline_taken = True
        return self._adoption_baseline

    def retain_observation_authority(self):
        if not self.active or not self.used or self.thread != threading.get_ident() or self._authority_taken:
            raise RuntimeError("inherited source observation custody must transfer exactly once during verified restore")
        self._authority_taken = True
        return self._observation_authority

    def require_restore(self, store, brain, value):
        from .connected_execution import _digest
        if (not self.active or self.used or self.thread != threading.get_ident() or brain is not self.brain
                or store.engine.resolve() != self.original.engine or store.brain_id != self.entry["parentId"]
                or _digest(value) != self.manifest_sha or value.get("version") != 3
                or actual_inherited_source(self.root, self.entry) is not self.source):
            raise ValueError("native continuation has no exact active original-source binding capability")
        self.original.validate()
        self.used = True
        return value["bindingId"]

    def require_diagnostic(self, roots, closure):
        if not self.active or not self.used or self.thread != threading.get_ident() or self._whole is None:
            raise RuntimeError("native diagnostic restore has no active inherited read capability")
        if any(getattr(self.brain, name, None) is not module for name, module in roots):
            raise ValueError("inherited diagnostic source belongs to another canonical module")
        if not set(closure.domains) <= set(self._whole.domains):
            raise ValueError("inherited diagnostic source is outside its actual root writers")
        for domain in self._whole.domains:
            if not domain._execution_gate.owns("slow"):
                raise RuntimeError("inherited diagnostic restore needs the genuine held slow writer")
        for owner in closure.projections:
            if (owner._mutation_phase != "inherited-cursor-decode"
                    or owner._mutation_capability is not self._decode_capabilities.get(id(owner))):
                raise RuntimeError("inherited projection read capability expired")
        for owner in closure.recurrences:
            if (not owner._busy or owner.__dict__.get("_learned_capability") is not self._decode_capabilities.get(id(owner))):
                raise RuntimeError("inherited recurrence read capability expired")
        for owner in closure.cortical:
            if owner._closed or owner._mutation_phase is not None or owner._readers < 1:
                raise RuntimeError("inherited cortical reader no longer freezes its actual controls")


@contextmanager
def matched_inherited_cursor(root, entry):
    """Yield (binding, selected Store, checkpoint) under real native guards."""
    from . import ultra_native_neural_state as neural
    from .ultra_native_brain_host import MODULE_NAMES
    from .ultra_private_parent import _open_immutable_parent_source
    from .ultra_complete_state import component_pointer, NEURAL_COMPONENT, MEMORY_COMPONENT
    from .ultra_substrate_mutation_group import UltraMemoryMutationGroup
    from .ultra_paged_connections import release_snapshot_readers
    from .connected_execution import _inside, _digest, _verify_files
    from .execution_checkpoint import ExecutionCheckpointStore
    from .ultra_connected_execution_files import validate_native_resume, validate_alias_receipts
    from .ultra_inherited_authority import selected_observation_authority
    from .ultra_host_activity_state import host_activity_boundary
    from .ultra_working_continuation import working_owner
    from .ultra_working_state import capture_working_state
    from .ultra_sqlite_state import sqlite_source_boundary
    source = actual_inherited_source(root, entry)
    brain, host = source.brain, source.host
    if str(root.device) != "cpu" or str(brain.device) != "cpu" or entry["backend"] != "cpu":
        raise ValueError("inherited native connected device composition is not yet qualified for this recorded backend")
    global_root, _ = neural._roots(tuple(getattr(root, name) for name in MODULE_NAMES))
    current_root, _ = neural._roots(tuple(getattr(brain, name) for name in MODULE_NAMES))
    whole, current = neural._inspect(global_root), neural._inspect(current_root)
    if not set(current.domains) <= set(whole.domains): raise ValueError("inherited source is outside the actual root domain closure")
    memories = UltraMemoryMutationGroup(root._ultra_native_host.result.memories, root._live_paging_cache_directory / "inherited-read")
    resources = root._ultra_native_host.resources.hooks()
    partial, original, binding, adoption_baseline = [], None, None, None
    with ExitStack() as held:
        for domain in whole.domains: held.enter_context(domain.slow_transaction())
        held.enter_context(neural._locked(whole))
        held.enter_context(memories.fence("inherited-full-source-comparison"))
        try:
            with neural._fenced(whole) as capabilities:
                before = neural._signature(whole)
                resumed = "resumeEnginePath" in entry
                engine = _inside(root.storage_path, entry["resumeEnginePath" if resumed else "sourceEnginePath"])
                original = _open_immutable_parent_source(engine, "inherited-cursor-source", policy=root.resource_policy)
                if original.parent_id != entry["parentId"]: raise ValueError("inherited selected source has another original native author")
                if resumed:
                    proof = validate_native_resume(entry.get("ultraNativeResume"), entry["parentId"])
                    if original.metadata_sha256 != proof["currentMetadataSha256"] or original.metadata["ultra_state"] != proof["currentParent"]:
                        raise ValueError("inherited resumed source has another exact CURRENT parent")
                store = ExecutionCheckpointStore(original.engine, entry["parentId"], policy=root.resource_policy)
                checkpoint = entry["resumeCheckpointId" if resumed else "sourceCheckpointId"]
                manifest = store.current(checkpoint)
                expected = entry["resumeManifestSha256" if resumed else "sourceManifestSha256"]
                expected_binding = entry["ultraNativeResume"]["bindingId"] if resumed else entry["sourceBindingId"]
                if (_digest(manifest) != expected or manifest["bindingId"] != expected_binding
                        or manifest["frontier"]["turnId"] != entry["originalTurnId"] or manifest.get("version") != 3):
                    raise ValueError("inherited source capsule differs from its original queue proof")
                _verify_files(original.engine, manifest)
                original_manifest = manifest
                if resumed:
                    original_path = _inside(root.storage_path, entry["sourceEnginePath"])
                    original_manifest = ExecutionCheckpointStore(original_path, entry["parentId"], policy=root.resource_policy).current(entry["sourceCheckpointId"])
                    if _digest(original_manifest) != entry["sourceManifestSha256"]:
                        raise ValueError("inherited resumed action aliases lost the exact original capsule")
                    validate_alias_receipts(entry["ultraNativeResume"], manifest, original_manifest, executing=True)
                np = component_pointer(original.metadata["mutable_state"], NEURAL_COMPONENT)
                mp = component_pointer(original.metadata["substrate"]["persistence"], MEMORY_COMPONENT)
                _ns, expected_neural, _nm = original._stage.source_store("ultra-state/neural", np)
                _ms, expected_memory, _mm = original._stage.source_store("ultra-state/memory", mp)
                # Production Ultra hosts are page-backed. A separate resident
                # compatibility migration is not silently fabricated here.
                if any(not owner._paged_activity_state for owner in current.projections):
                    raise ValueError("inherited original binding requires actual native paged owner3 storage")
                size = (brain.memory._snapshot_scratch_bytes() + len(whole.projections) * 65536
                    + sum(owner.required_bytes(owner.width) * 2 for owner in whole.cortical)
                    + sum(value.numel() * value.element_size() * 2 for node in whole.activity for value in node._buffers.values())
                    + sum((owner.pre_neurons + owner.post_neurons) * 16 for owner in whole.recurrences))
                lease = resources.acquire(size, "Ultra exact inherited full-state comparison metadata and bounded byte windows")
                try:
                    actual_neural = neural._capture(current, np.owner_scope, np.revision, capabilities, partial)
                    require_same_native_state(actual_neural, expected_neural, label="inherited neural/control/credit state")
                    actual_memory = brain.memory._capture(_CHUNK)
                    require_same_native_state(actual_memory, expected_memory, label="inherited complete plain-memory state")
                finally:
                    for value in partial: release_snapshot_readers(value)
                    partial.clear(); lease.release()
                if neural._signature(whole) != before: raise RuntimeError("native inherited owners changed during source authentication")
                adoption_baseline = _original_adoption_baseline(root, entry, source, resources)
            # The legitimate capsule binder needs read leases/control readers,
            # not a forged snapshot-writer permission. Writes remain fenced.
            with _decode_read_fence(whole) as decode_capabilities, ExitStack() as reads:
                hp = original.pointer
                _hs, expected_host, _hm = original._stage.source_store("ultra-state/host", hp)
                reads.enter_context(_conversation_source(brain, expected_host["metadata"]["conversation"], resources))
                activity = reads.enter_context(host_activity_boundary(brain,
                    host.bridge_host if hasattr(host, "bridge_host") else host, resources=resources))
                require_same_native_state(activity.capture(), expected_host["activity"], label="inherited host/private RNG activity")
                for name, owner in (("replay", brain.replay), ("working", brain.paged_working_memory)):
                    boundary = reads.enter_context(sqlite_source_boundary(owner, name, resources=resources))
                    require_same_native_state(boundary.capture(), expected_host[name], label="inherited " + name + " source rows")
                accepted = working_owner(brain, create=False)
                if expected_host["acceptedWorking"] is None:
                    if accepted is not None:
                        # Birth composition may instantiate the canonical
                        # lazy service without observing any token/event. It
                        # is not a new working state or an activity rebase.
                        with accepted._transition("verify-unobserved-empty-working-service"):
                            if (accepted.activity is not None or accepted.recent_spans or accepted.revision != 0 or accepted.epoch != 0
                                    or accepted._completed is not None or accepted._retired
                                    or any(not request._closed for request in accepted._requests)):
                                raise ValueError("inherited source gained actual working state beyond its absent original service")
                elif accepted is None:
                    raise ValueError("inherited accepted working source is missing")
                else:
                    boundary = reads.enter_context(accepted.save_boundary())
                    actual = reads.enter_context(capture_working_state(boundary, resources=resources))
                    require_same_native_state(actual, expected_host["acceptedWorking"], label="inherited accepted working source/frontier")
                binding = UltraInheritedCursorBinding(_KEY, root, source, entry, original, manifest)
                binding._adoption_baseline = adoption_baseline
                binding._observation_authority = selected_observation_authority(root, source, original, entry, manifest, original_manifest)
                binding.active, binding._decode_capabilities, binding._whole = True, decode_capabilities, whole
                yield binding, store, checkpoint
                activity.validate(); original.validate()
                if neural._signature(whole) != before: raise RuntimeError("native inherited state changed during exact cursor decoding")
        finally:
            if binding is not None: binding.active = False
            baseline = binding._adoption_baseline if binding is not None else adoption_baseline
            if baseline is not None and not (binding is not None and binding._baseline_taken): baseline.close()
            for value in partial: release_snapshot_readers(value)
            if original is not None and not (binding is not None and binding._authority_taken): original.close()


__all__ = ["actual_inherited_source", "matched_inherited_cursor", "UltraInheritedCursorBinding",
    "UltraInheritedAdoptionBaseline", "require_same_native_state", "UltraInheritedSelectedParticipant",
    "require_ultra_selected_participant", "prepare_ultra_selected_participant", "find_ultra_selected_participant"]
