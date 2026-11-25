"""Live finalizer -> actual committed capsule custody, never reply delivery.

Only the real Complete post-CAS acknowledgement can commit this receipt. That
acknowledgement retains the old request before any later cleanup can fail; it
does NOT retire sources still used by the held publication. Ready and retired
are distinct, and recovery never invokes another CAS, sampler or finisher.
"""
from __future__ import annotations

import threading
import weakref


_KEY = object()
_ISSUED = weakref.WeakSet()
_ORDINARY_ISSUED = weakref.WeakSet()


def _fingerprint(value):
    from .ultra_execution_sources import fingerprint
    return fingerprint(value)


def require_finalization_checkpoint_receipt(value):
    """Closed private lifecycle union, never a shaped/serialized receipt."""
    if type(value) is UltraFinalizationCheckpointReceipt and value in _ISSUED: return value
    if type(value) is OrdinaryFinalizationCheckpointReceipt and value in _ORDINARY_ISSUED: return value
    raise ValueError("checkpoint lifecycle needs its actual privately issued backend receipt")


class OrdinaryFinalizationCheckpointReceipt:
    """SAME original request, selected ordinary Root+capsule, cleanup only."""
    def __init__(self, key, publication):
        from .execution_checkpoint import OrdinaryFinalizationPublication, _ORDINARY_PUBLICATIONS
        if key is not _KEY or type(publication) is not OrdinaryFinalizationPublication or publication not in _ORDINARY_PUBLICATIONS:
            raise ValueError("ordinary receipt needs its actual existing Store publication")
        publication.require()
        self.publication, self.scope, self.cursor = publication, publication.scope, publication.cursor
        self.permit, self.reader, self.journal = self.scope.permit, self.scope.source_reader, publication.journal
        self.root, self.brain = publication.root, publication.brain
        self.thread, self._state, self._phase = threading.get_ident(), "prepared", None
        self._scope_ref, self._cursor_ref = weakref.ref(self.scope), weakref.ref(self.cursor)
        self._checkpoint_id, self._record, self._record_sha, self._result = publication.identifier, None, None, None
        self._publication = self.cursor.restore_origin_record()
        self._retention = None
        _ORDINARY_ISSUED.add(self)

    @property
    def checkpoint_id(self): return self._checkpoint_id

    @property
    def actual_commit_known(self):
        return self in _ORDINARY_ISSUED and (self._state in ("committed", "ready", "retired")
            or self.publication is not None and self.publication.root_selected)

    def _identity(self, scope, cursor):
        if (self not in _ORDINARY_ISSUED or threading.get_ident() != self.thread
                or scope is not self._scope_ref() or cursor is not self._cursor_ref()):
            raise ValueError("ordinary checkpoint lost its same original request/cursor/thread")

    def require_prepared(self, scope, cursor):
        self._identity(scope, cursor)
        from .chat_output_custody import require_chat_output_request
        require_chat_output_request(scope)
        if (self._state != "prepared" or self.publication.receipt is not self or not self.publication.active
                or scope.permit is not self.permit or self.permit.finalization_cursor is not cursor or not self.permit.active
                or self.permit.lease is not None or self.permit.allocated or self.permit.borrows
                or scope.result is not None or scope.custodian is not None or scope.retirement_required
                or scope.source_reader is not self.reader or cursor._state != "pending" or cursor._phase is not None
                or cursor.context is not self.publication.context or cursor._journal is not self.journal):
            raise ValueError("ordinary checkpoint preparation changed its actual unadmitted source")
        return self

    def stage(self, record):
        self.require_prepared(self.scope, self.cursor)
        if self._record is not None or record is not self.publication.record:
            raise ValueError("ordinary checkpoint cannot replace its original staged capsule")
        self._record, self._record_sha = record, _fingerprint(record)
        self._result = {"checkpointed": True, "turnCommitted": False, "neuralWorkRepeated": False,
            "brainId": self.root.brain_id, "checkpointId": self.checkpoint_id, "resume": dict(record["frontier"])}
        if self.publication.session is not None:
            session = self.publication.session
            self._result.update(turnId=session.root_turn_id, executionId=session.entry["id"], inheritedNative=True)
            self._result["resume"]["turnId"] = session.root_turn_id

    def committed(self, proof):
        self._identity(self.scope, self.cursor)
        if (self._state not in ("prepared", "committed") or self._record is None
                or self.publication.root_observation.proof() is not proof or not self.publication.root_selected
                or not self.publication.durable):
            raise ValueError("ordinary checkpoint lacks its actual selected durable Root observer")
        self.publication._proof_record(proof, self.root)
        self._state = "committed"
        from .chat_output_custody import retain_chat_output_checkpoint
        retained = retain_chat_output_checkpoint(self.scope, self)
        if self._retention is not None and self._retention is not retained: raise ValueError("ordinary checkpoint changed its actual retention ACK")
        self._retention = retained

    def require_committed_identity(self, scope, cursor):
        self._identity(scope, cursor)
        if (self._state not in ("committed", "ready") or not self.publication.root_selected or not self.publication.durable
                or self.publication.record is not self._record or scope.permit is not self.permit or self.permit.finalization_cursor is not cursor):
            raise ValueError("ordinary checkpoint has no original committed retention identity")
        return self

    def require(self, scope, cursor):
        self.require_committed_identity(scope, cursor)
        from .chat_output_custody import require_chat_output_request
        require_chat_output_request(scope)
        cursor.require(self.brain, self.publication.context)
        if (_fingerprint(self._record) != self._record_sha or cursor.restore_origin_record() != self._publication
                or scope.publication_frontier() != self._publication or scope.source_reader is not self.reader):
            raise ValueError("ordinary checkpoint changed original capsule/publication/source bytes")
        return self

    def ready(self):
        self.require(self.scope, self.cursor)
        if self.publication.active or not self.publication.derived:
            raise RuntimeError("ordinary checkpoint source is still in its actual publication window")
        self._state = "ready"
        return self

    def require_ready(self, scope, cursor):
        self.require(scope, cursor)
        if self._state != "ready" or self.publication.active or not self.publication.derived:
            raise RuntimeError("ordinary checkpoint does not yet own source retirement")
        return self

    def require_abandon_prepared(self, scope, cursor):
        self._identity(scope, cursor)
        if self._state != "prepared" or self.actual_commit_known or self.publication.child_staged:
            raise RuntimeError("known/uncertain selected capsule is not an uncommitted preparation")
        fate = self.publication.root_observation
        if fate is not None and fate.resolve_fate() not in ("old", "not-attempted"):
            raise RuntimeError("unknown Root capsule must retain its actual original source")
        if not self.publication._capture_done:
            # The existing canonical pre-grant witness is allocation DATA,
            # not a Basic backend/Source permission. Earlier codec returns
            # reached this refusal normally; unknown-return exceptions do
            # NOT pass it and remain held. No failed-attempt files are erased.
            from .basic_batch_snapshot import _known_ram_refusal
            if (fate is None or fate.proof() is not None or fate.fate() != "not-attempted"
                    or not _known_ram_refusal(self.publication.error, scope.policy)):
                raise RuntimeError("partial/unknown capsule capture retains its exact original allocation fate")
        return self

    def abandon_prepared(self):
        self.require_abandon_prepared(self.scope, self.cursor)
        publication, scope, cursor = self.publication, self.scope, self.cursor
        publication.classify_unselected()
        if publication.root_observation.fate() == "old": publication.root_observation.retire_old()
        from .chat_output_custody import abort_chat_output_checkpoint
        abort_chat_output_checkpoint(scope, self)
        publication._observers.close()
        if publication._metadata_lease is not None:
            publication._metadata_lease.release(); publication._metadata_lease = None
        if publication._unselected_lease is not None:
            publication._unselected_lease.release(); publication._unselected_lease = None
        if not publication._paused_before: publication._clock.resume()
        publication.active = False
        from .execution_checkpoint import _ORDINARY_SLOT
        for owner in (publication.brain, publication.root):
            if owner.__dict__.get(_ORDINARY_SLOT) is publication: owner.__dict__.pop(_ORDINARY_SLOT)
        self._state = "abandoned"
        publication.context = publication.cursor = publication.scope = publication.writer = None
        publication.brain = publication.root = publication.session = None
        publication.root_observation = publication.child_observation = publication._clock = publication.error = publication.store = None
        publication._observers = None
        self.publication = self.scope = self.cursor = self.root = self.brain = self.permit = self.reader = self.journal = None

    def retired(self, scope, cursor):
        self._identity(scope, cursor)
        if self._state == "retired": return self
        if self._state != "ready" or not cursor._closed or not self.journal.closed or self.reader._state != "closed" or scope.active:
            raise RuntimeError("ordinary checkpoint did not ACK all exact source cleanup")
        session = self.publication.session
        if session is not None and session._retained_finalization_cursor is cursor: session._retained_finalization_cursor = None
        self._state = "retired"
        publication = self.publication
        publication.context = publication.cursor = publication.scope = publication.writer = None
        publication.brain = publication.root = publication.session = None
        publication.root_observation = publication.child_observation = publication._clock = publication.error = publication.store = None
        publication._observers = None
        self.publication = self.scope = self.cursor = self.root = self.brain = self.permit = self.reader = self.journal = None
        self._record = self._publication = self._retention = None
        return self

    def resume_settlement(self):
        if self not in _ORDINARY_ISSUED or threading.get_ident() != self.thread or self._phase is not None:
            raise RuntimeError("ordinary checkpoint settlement has no idle original receipt")
        self._phase = "settlement"
        try:
            if self._state == "retired":
                scope = self._scope_ref()
                if scope is not None:
                    from .chat_output_custody import settle_chat_output_checkpoint
                    settle_chat_output_checkpoint(scope, self)
            elif self._state == "ready":
                from .chat_output_custody import settle_chat_output_checkpoint
                settle_chat_output_checkpoint(self.scope, self)
            elif self._state == "abandoned":
                scope = self._scope_ref()
                if scope is None or not scope.active or scope.permit is None:
                    raise RuntimeError("original OLD finisher already advanced after its exact bookkeeping handoff")
                scope.permit.finalization_cursor.require_prepared_source_integrity()
                from .chat_output_custody import ChatOutputMaterializationPending
                raise ChatOutputMaterializationPending(scope.permit, RuntimeError("actual OLD capsule retained the original finisher"))
            elif self._state == "committed" and not self.publication.active:
                # Backend publication/observer/metadata-close ACKs already
                # returned. Only reconcile the SAME ready/retirement suffix.
                self.ready()
                from .chat_output_custody import settle_chat_output_checkpoint
                settle_chat_output_checkpoint(self.scope, self)
            else:
                publication = self.publication
                from .basic_batch_snapshot import _known_ram_refusal
                known_no_write = (publication.root_observation is not None and publication.root_observation.proof() is None
                    and publication.root_observation.fate() == "not-attempted" and _known_ram_refusal(publication.error, self.scope.policy))
                if (self._state == "prepared" and publication.session is None and publication.root_observation is not None
                        and (publication.root_observation.resolve_fate() == "old" or known_no_write)):
                    permit = self.permit
                    self.cursor.require_prepared_source_integrity()
                    self.abandon_prepared()
                    from .chat_output_custody import ChatOutputMaterializationPending
                    raise ChatOutputMaterializationPending(permit, RuntimeError("actual OLD capsule publication retained its original live finisher"))
                publication.finish(retry_root=True)
            return self._result
        finally: self._phase = None


def prepare_ordinary_finalization_checkpoint(publication):
    receipt = OrdinaryFinalizationCheckpointReceipt(_KEY, publication)
    publication.receipt = receipt
    from .chat_output_custody import prepare_chat_output_checkpoint
    prepare_chat_output_checkpoint(receipt.scope, receipt)
    return receipt


class UltraFinalizationCheckpointReceipt:
    def __init__(self, key, publication, owner, session):
        if key is not _KEY: raise ValueError("finalizer checkpoint needs actual Complete publication custody")
        from .chat_finalization import NativeChatFinalizationCursor
        from .chat_output_custody import (chat_output_finalization_origin, require_chat_output_request,
            ChatOutputMaterializationPermit, _PERMITS)
        from .ultra_execution_checkpoint import UltraExecutionPublication
        from .ultra_complete_state import UltraCompleteState
        from .ultra_connected_complete import UltraConnectedCompleteState
        from .parameter_diagnostics import ParameterDeltaJournal
        if (type(publication) is not UltraExecutionPublication or not publication.active
                or type(publication.cursor) is not NativeChatFinalizationCursor
                or type(owner) not in (UltraCompleteState, UltraConnectedCompleteState)
                or owner.brain.__dict__.get("_ultra_complete_state_owner") is not owner
                or type(publication.journal) is not ParameterDeltaJournal):
            raise ValueError("finalizer checkpoint has no actual native publication/Complete owner")
        cursor, brain, root = publication.cursor, publication.brain, owner.brain
        scope = chat_output_finalization_origin(brain)
        require_chat_output_request(scope)
        if (scope.root is not root or scope.brain is not brain or scope.execution_session is not session
                or cursor.context is not publication.context or cursor._journal is not publication.journal
                or cursor.origin is not scope or type(scope.permit) is not ChatOutputMaterializationPermit
                or scope.permit not in _PERMITS or not scope.permit.active or scope.retirement_required
                or scope.source_reader is None
                or scope.permit.finalization_cursor is not cursor or scope.permit.lease is not None
                or scope.permit.allocated or scope.permit.borrows or scope.result is not None or scope.custodian is not None
                or cursor._state != "pending" or cursor._phase is not None):
            raise ValueError("checkpoint handoff needs the SAME unadmitted pending original request")
        cursor.require(brain, publication.context)
        if session is None:
            if root is not brain: raise ValueError("single finalizer cannot claim a different root CAS")
        else:
            from .ultra_connected_execution import UltraInheritedExecutionSession
            if type(session) is not UltraInheritedExecutionSession or session.root is not root or session.brain is not brain:
                raise ValueError("checkpoint handoff has another actual inherited source")
            session._require()
        self.publication, self.owner, self.session = publication, owner, session
        self.brain, self.root, self.scope, self.cursor = brain, root, scope, cursor
        self.context = publication.context
        self._scope_ref, self._cursor_ref = weakref.ref(scope), weakref.ref(cursor)
        self.permit, self.reader, self.journal = scope.permit, scope.source_reader, publication.journal
        self.snapshot = None if session is None else session.source_snapshot
        self.thread, self._state, self._phase = threading.get_ident(), "prepared", None
        self._before_parent = root.__dict__.get("ultra_state_manifest")
        self._before = _fingerprint(self._before_parent)
        self._parent = self._record = self._record_sha = self._entry_sha = None
        self._publication = cursor.restore_origin_record()
        self._derived, self._result = False, None
        self._staged, self._staged_group, self._replacement_known = False, None, False
        self._checkpoint_retention = None
        self._checkpoint_id = publication.identifier
        _ISSUED.add(self)

    @property
    def checkpoint_id(self): return self._checkpoint_id

    @property
    def actual_commit_known(self):
        if self not in _ISSUED: return False
        if self._state in ("committed", "ready", "retired"): return True
        return self._state == "prepared" and self._replacement_known

    def _identity(self, scope, cursor):
        if (self not in _ISSUED or threading.get_ident() != self.thread
                or scope is not self._scope_ref() or cursor is not self._cursor_ref()):
            raise ValueError("checkpoint settlement changed its privately issued original owner")

    def require_prepared(self, scope, cursor):
        """Pre-CAS custody only; this never means a capsule was committed."""
        self._identity(scope, cursor)
        from .chat_output_custody import require_chat_output_request
        require_chat_output_request(scope)
        if (self._state != "prepared" or self.owner.__dict__.get("_finalization_checkpoint_candidate") is not self
                or self.publication.__dict__.get("_finalization_checkpoint") is not self
                or not self.publication.active or self.publication._global_committed
                or scope.permit is not self.permit or not self.permit.active
                or scope.retirement_required or scope.source_reader is not self.reader
                or self.reader is None or self.permit.finalization_cursor is not cursor
                or self.permit.lease is not None or self.permit.allocated or self.permit.borrows
                or scope.result is not None or scope.custodian is not None or cursor._closed
                or cursor._state != "pending" or cursor._phase is not None
                or cursor.context is not self.context or cursor._journal is not self.journal):
            raise ValueError("checkpoint preparation lost its SAME unadmitted original source")
        return self

    def require_abandon_prepared(self, scope, cursor):
        """Exact failed preparation may relinquish only its extra bookkeeping."""
        self._identity(scope, cursor)
        if (self._state != "prepared" or self._replacement_known or self.publication._global_committed
                or any(value is not None and value is not self for value in (
                    self.owner.__dict__.get("_finalization_checkpoint_candidate"),
                    self.publication.__dict__.get("_finalization_checkpoint"),
                    None if self.session is None else self.session.__dict__.get("_finalization_checkpoint_receipt")))
                or scope.permit is not self.permit or self.permit.finalization_cursor is not cursor):
            raise RuntimeError("an actual saved checkpoint cannot be abandoned as pre-CAS preparation")
        return self

    def stage_parent(self, owner, parent, *, group=None):
        """Precompute the real immutable parent/record proofs BEFORE JSON CAS."""
        self.require_prepared(self.scope, self.cursor)
        if (owner is not self.owner or not owner._busy or owner._committed or self._staged
                or self.root.__dict__.get("ultra_state_manifest") is not self._before_parent
                or _fingerprint(self._before_parent) != self._before
                or type(parent) is not dict or _fingerprint(parent) == self._before
                or self.publication.record is None):
            raise RuntimeError("finalizer checkpoint has no actual unpublished Complete parent")
        if group is not None:
            from .ultra_complete_group import UltraCompleteStateGroup
            if type(group) is not UltraCompleteStateGroup or not group.active or not group.is_staging(owner):
                raise ValueError("checkpoint parent belongs to another actual Complete group")
        elif self.session is not None:
            raise ValueError("inherited finalizer needs its actual global Complete group")
        record = self.publication.record
        if record.get("checkpointId") != self.checkpoint_id:
            raise ValueError("finalizer parent changed its actual capsule source")
        entry_sha = None
        if self.session is not None:
            from .connected_execution import _digest
            entry = self.session.entry
            if (entry.get("resumeCheckpointId") != self.checkpoint_id
                    or entry.get("resumeManifestSha256") != _digest(record)):
                raise ValueError("global finalizer parent lost its actual capsule queue binding")
            entry_sha = _fingerprint(entry)
        self._record_sha, self._parent_sha = _fingerprint(record), _fingerprint(parent)
        self._parent, self._record, self._entry_sha = parent, record, entry_sha
        self._result = {"checkpointed": True, "turnCommitted": False, "neuralWorkRepeated": False,
            "brainId": self.root.brain_id, "checkpointId": self.checkpoint_id,
            "resume": dict(record["frontier"])}
        if self.session is not None:
            self._result.update(turnId=self.session.root_turn_id, executionId=self.session.entry["id"], inheritedNative=True)
            self._result["resume"]["turnId"] = self.session.root_turn_id
        self._staged_group, self._staged = group, True
        return self

    def acknowledge_replacement(self, owner):
        """Fixed mark from the actual JSON replacement callback, not an error."""
        self._identity(self.scope, self.cursor)
        if (self._state not in ("prepared", "committed") or not self._staged or owner is not self.owner
                or not owner._busy or not owner._committed
                or owner.brain is not self.root or self.scope is None or self.cursor is None
                or self.scope.permit is not self.permit or not self.permit.active
                or self.permit.finalization_cursor is not self.cursor or self.cursor._closed
                or not self.publication.active or self.publication.cursor is not self.cursor
                or self.publication.context is not self.context or self.cursor.context is not self.context
                or self.publication.record is not self._record or self._parent is None
                or self.publication.__dict__.get("_finalization_checkpoint") is not self
                or owner.__dict__.get("_finalization_checkpoint_candidate") is not self
                or self.root.__dict__.get("_ultra_complete_state_owner") is not owner
                or (self.root.__dict__.get("ultra_state_manifest") is not self._before_parent
                    and self.root.__dict__.get("ultra_state_manifest") is not self._parent)):
            raise RuntimeError("finalizer replacement ACK lost its exact prepared Complete writer")
        group = self._staged_group
        if group is not None:
            from .ultra_complete_group import UltraCompleteStateGroup
            if type(group) is not UltraCompleteStateGroup or not group.active or not group.is_staging(owner):
                raise ValueError("finalizer replacement retry needs its SAME still-live original Complete group")
        elif self.session is not None:
            raise ValueError("inherited finalizer replacement cannot lose its staged original group")
        self._replacement_known = True
        self.publication._global_committed = True
        if self.session is not None: self.session._committed = True
        return self

    def require_committed_identity(self, scope, cursor):
        """Fixed private fate publication, without new hashes or allocation."""
        self._identity(scope, cursor)
        if (self._state not in ("committed", "ready") or not self._staged
                or self.root.__dict__.get("ultra_state_manifest") is not self._parent
                or scope.permit is not self.permit or self.permit.finalization_cursor is not cursor
                or self.publication.record is not self._record):
            raise ValueError("checkpoint fate lost its preallocated original source identity")
        return self

    def committed(self, owner, *, group=None):
        """Called by the real post-replacement callback, never a JSON flag."""
        self._identity(self.scope, self.cursor)
        publication = self.publication
        if (self._state not in ("prepared", "committed") or not self._staged or not self._replacement_known
                or owner is not self.owner or not owner._busy or not owner._committed
                or not publication.active or not publication._global_committed
                or publication.cursor is not self.cursor or publication.context is not self.cursor.context
                or self.scope is None or self.scope.permit is not self.permit or not self.permit.active
                or self.permit.finalization_cursor is not self.cursor or self.cursor._closed
                or self.root.__dict__.get("_ultra_complete_state_owner") is not owner
                or self.root.__dict__.get("ultra_state_manifest") is not self._parent
                or publication.record is not self._record or publication.__dict__.get("_finalization_checkpoint") is not self
                or owner.__dict__.get("_finalization_checkpoint_candidate") is not self
                or group is not self._staged_group):
            raise RuntimeError("finalizer checkpoint has no actual Complete CAS acknowledgement")
        if group is not None:
            from .ultra_complete_group import UltraCompleteStateGroup
            if type(group) is not UltraCompleteStateGroup or not group.active or not group.is_staging(owner):
                raise ValueError("inherited finalizer needs its actual active global Complete group")
        elif self.session is not None:
            raise ValueError("inherited finalizer cannot lose its staged global group")
        self._state = "committed"
        from .chat_output_custody import retain_chat_output_checkpoint
        retained = retain_chat_output_checkpoint(self.scope, self)
        if self._checkpoint_retention is not None and retained is not self._checkpoint_retention:
            raise ValueError("finalizer retention ACK changed its original preallocated settlement")
        # The existing retain function accepts only that SAME private owner in
        # prepared/held state. A lost return ACK may reconcile it; committed
        # state alone never says the retention ACK completed.
        self._checkpoint_retention = retained
        return retained

    def abandon_prepared(self):
        """Cancel failed pre-CAS bookkeeping; never close the original source."""
        self.require_abandon_prepared(self.scope, self.cursor)
        from .chat_output_custody import abort_chat_output_checkpoint
        abort_chat_output_checkpoint(self.scope, self)
        if self.owner.__dict__.get("_finalization_checkpoint_candidate") is self:
            self.owner.__dict__.pop("_finalization_checkpoint_candidate")
        if self.publication.__dict__.get("_finalization_checkpoint") is self:
            self.publication.__dict__.pop("_finalization_checkpoint")
        if self.session is not None and self.session.__dict__.get("_finalization_checkpoint_receipt") is self:
            self.session.__dict__.pop("_finalization_checkpoint_receipt")
        self._state = "abandoned"
        self._drop_sources()

    def require(self, scope, cursor):
        """Callback-free committed authorization; not retirement readiness."""
        self._identity(scope, cursor)
        from .chat_output_custody import require_chat_output_request
        require_chat_output_request(scope)
        if (self._state not in ("committed", "ready") or scope.permit is not self.permit
                or self.permit.finalization_cursor is not cursor or self.permit.lease is not None
                or self.permit.allocated or self.permit.borrows or scope.result is not None or scope.custodian is not None
                or cursor._closed or cursor._state != "pending" or cursor._phase is not None
                or cursor.context is not self.context
                or cursor.restore_origin_record() != self._publication
                or scope.publication_frontier() != self._publication
                or self.root.__dict__.get("ultra_state_manifest") is not self._parent
                or _fingerprint(self._parent) != self._parent_sha
                or _fingerprint(self._record) != self._record_sha
                or self.session is not None and _fingerprint(self.session.entry) != self._entry_sha):
            raise ValueError("checkpoint handoff changed its committed capsule/original pending source")
        return self

    def require_ready(self, scope, cursor):
        self.require(scope, cursor)
        if (self._state != "ready" or self.publication.active or not self._derived
                or self.publication._source_family is not None or self.publication._source_writer is not None
                or self.snapshot is not None and (not self.snapshot.closed or self.snapshot.state != "accepted")):
            raise RuntimeError("checkpoint CAS exists but its original publication/source retirement is not ready")
        return self

    def ready(self):
        self.require(self.scope, self.cursor)
        if (not self._derived or self.publication.active or self.publication._source_family is not None or self.publication._source_writer is not None
                or self.snapshot is not None and (not self.snapshot.closed or self.snapshot.state != "accepted")):
            raise RuntimeError("cannot retire a finalizer still used by actual checkpoint sources")
        self._state = "ready"
        return self

    def derived_published(self, result):
        self.require(self.scope, self.cursor)
        if result is not self._record: raise ValueError("derived pointer did not acknowledge this actual saved capsule")
        self._derived = True

    def retired(self, scope, cursor):
        """Terminal ACK uses held identities, not already disposed live fields."""
        self._identity(scope, cursor)
        if self._state == "retired": return self
        from .chat_output_custody import _REQUEST_SLOT, _FINALIZATION_SLOT, _MATERIALIZATION_SLOT
        if (self._state != "ready" or not cursor._closed or not self.journal.closed
                or self.reader._state != "closed" or scope.active
                or any(owner.__dict__.get(_REQUEST_SLOT) is scope for owner in (self.brain, self.root))
                or any(owner.__dict__.get(name) is self.permit for owner in (self.brain, self.root)
                    for name in (_FINALIZATION_SLOT, _MATERIALIZATION_SLOT))):
            raise RuntimeError("checkpoint handoff has not acknowledged all original source cleanup")
        self._state = "retired"
        if self.session is not None and self.session._retained_finalization_cursor is cursor:
            self.session._retained_finalization_cursor = None
        if not self.publication.active:
            self.publication.cursor = self.publication.context = self.publication.continuation = None
        if self.owner.__dict__.get("_finalization_checkpoint_candidate") is self:
            self.owner.__dict__.pop("_finalization_checkpoint_candidate")
        # Retained terminal errors may keep the small receipt alive, not the
        # entire expired native forest, context, original tensors or request.
        self._drop_sources()
        return self

    def _drop_sources(self):
        self.publication = self.owner = self.session = self.snapshot = self._staged_group = None
        self._checkpoint_retention = None
        self.brain = self.root = self.scope = self.cursor = self.context = None
        self.reader = self.journal = self.permit = self._record = self._publication = self._parent = self._before_parent = None

    def resume_settlement(self):
        """Retry post-CAS work only; never run generation, output or another CAS."""
        if self not in _ISSUED or threading.get_ident() != self.thread:
            raise ValueError("checkpoint settlement has no actual issued owner/thread")
        if self._phase is not None: raise RuntimeError("checkpoint settlement is already active")
        self._phase = "settlement"
        try:
            if self._state == "retired":
                # A real terminal ACK may be lost after this receipt drops
                # heavy fields but before the fixed consumer removes its
                # own slots. That consumer still strongly owns the original
                # scope/cursor. Retry it by exact weak identity, not by any
                # disposed live source or another checkpoint publication.
                scope = self._scope_ref()
                if scope is not None:
                    from .chat_output_custody import settle_chat_output_checkpoint
                    settle_chat_output_checkpoint(scope, self)
                return self._result
            self._identity(self.scope, self.cursor)
            if self._state == "ready":
                # The exact consumer owns its retained retirement record.
                # A previous close may already have disposed the cursor; do
                # not fingerprint it again or repeat any completed phase.
                from .chat_output_custody import settle_chat_output_checkpoint
                settle_chat_output_checkpoint(self.scope, self)
                return self._result
            if self._state == "prepared" and self.actual_commit_known:
                # The original lexical Complete acknowledgement may have
                # lost its own ACK after the real replacement. The exact
                # preallocated parent/capsule owner survives; no second CAS
                # or expired Group is used to settle that known fate.
                current = self.root.__dict__.get("ultra_state_manifest")
                if current is not self._parent:
                    if current is not self._before_parent or _fingerprint(current) != self._before:
                        raise ValueError("known checkpoint replacement has a foreign runtime parent alias")
                    self.root.__dict__["ultra_state_manifest"] = self._parent
                self._state = "committed"
            self.require(self.scope, self.cursor)
            from .chat_output_custody import retain_chat_output_checkpoint
            retain_chat_output_checkpoint(self.scope, self)
            if self.publication.active: raise RuntimeError("checkpoint publication has not left its held source context")
            owners = self.owner.all_owners() if hasattr(self.owner, "all_owners") else (self.owner,)
            for owner in owners: owner.retry_cleanup()
            self.publication.close_sources()
            if not self._derived:
                with self.cursor.admission_guard():
                    self.publication.store._publish(self.publication.directory, self._record)
                self._derived = True
            if self.snapshot is not None and not self.snapshot.closed: self.snapshot.accept()
            self.ready()
            from .chat_output_custody import settle_chat_output_checkpoint
            settle_chat_output_checkpoint(self.scope, self)
            return self._result
        except BaseException as error:
            error.retirement_owner = self
            error.checkpoint_committed = self._state in ("committed", "ready", "retired")
            raise
        finally: self._phase = None


def prepare_finalization_checkpoint(publication, owner, *, session=None):
    from .chat_finalization import NativeChatFinalizationCursor
    if type(publication.cursor) is not NativeChatFinalizationCursor: return None
    from .chat_output_custody import chat_output_finalization_origin
    if chat_output_finalization_origin(publication.brain) is None: return None
    from .chat_output_custody import require_no_pending_chat_output_checkpoint
    require_no_pending_chat_output_checkpoint(publication.brain)
    if owner.__dict__.get("_finalization_checkpoint_candidate") is not None:
        raise RuntimeError("the actual Complete owner already retains another finalizer checkpoint")
    if publication.__dict__.get("_finalization_checkpoint") is not None or session is not None and session.__dict__.get("_finalization_checkpoint_receipt") is not None:
        raise RuntimeError("another finalizer checkpoint already owns this actual publication/session")
    # Grow the exact runtime dictionaries before an issued candidate exists.
    # Failure here leaves only inert None slots and the original request's
    # existing strong source owner; later publication only replaces values.
    publication.__dict__.setdefault("_finalization_checkpoint", None)
    owner.__dict__.setdefault("_finalization_checkpoint_candidate", None)
    if session is not None: session.__dict__.setdefault("_finalization_checkpoint_receipt", None)
    receipt = UltraFinalizationCheckpointReceipt(_KEY, publication, owner, session)
    try:
        publication._finalization_checkpoint = receipt
        owner._finalization_checkpoint_candidate = receipt
        if session is not None: session._finalization_checkpoint_receipt = receipt
        from .chat_output_custody import prepare_chat_output_checkpoint
        prepare_chat_output_checkpoint(receipt.scope, receipt)
    except BaseException as operation_error:
        try: receipt.abandon_prepared()
        except BaseException as cleanup:
            cleanup.operation_error = operation_error
            cleanup.retirement_owner, cleanup.checkpoint_committed = receipt, False
            raise
        raise
    return receipt


def stage_complete_finalization_checkpoint(owner, parent, *, group=None):
    """Called from the actual Complete owner's pre-CAS publication window."""
    receipt = owner.__dict__.get("_finalization_checkpoint_candidate")
    if receipt is None: return
    if type(receipt) is not UltraFinalizationCheckpointReceipt or receipt not in _ISSUED:
        raise ValueError("Complete checkpoint has a foreign finalizer custody candidate")
    receipt.stage_parent(owner, parent, group=group)


def acknowledge_replaced_finalization_checkpoint(owner):
    """Only the actual Complete JSON CAS callback invokes this fixed mark."""
    receipt = owner.__dict__.get("_finalization_checkpoint_candidate")
    if receipt is None: return
    if type(receipt) is not UltraFinalizationCheckpointReceipt or receipt not in _ISSUED:
        raise ValueError("Complete replacement has a foreign finalizer custody candidate")
    receipt.acknowledge_replacement(owner)


__all__ = ["UltraFinalizationCheckpointReceipt", "prepare_finalization_checkpoint", "stage_complete_finalization_checkpoint",
    "acknowledge_replaced_finalization_checkpoint"]
