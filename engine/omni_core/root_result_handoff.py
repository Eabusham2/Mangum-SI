"""Exact inherited LOCAL-result -> Root publication suffix, never learning.

The Session owns the real cursor/permit/result and keeps their existing RAM
lease. The registry is weak in BOTH directions and cannot extend a retired
result's lifetime or accept a serialized local-state flag.
"""
from __future__ import annotations

import threading
import weakref
from contextlib import contextmanager


_KEY, _ISSUED = object(), weakref.WeakSet()
_CURSORS = weakref.WeakKeyDictionary()
_PENDING = weakref.WeakSet()


class RootResultHandoffPending(RuntimeError):
    def __init__(self, key, handoff, cause):
        if key is not _KEY or handoff not in _ISSUED or handoff.result is None:
            raise TypeError("Root publication pending has no actual retained result handoff")
        self.handoff, self.scope = handoff, handoff.permit.scope
        scope = self.scope
        if scope is None: raise ValueError("Root publication retry has no actual Worker request")
        handoff.require(handoff._session, handoff.cursor, handoff.permit)
        self.retirement_owner = handoff
        # Existing closed result-materialization routing, NOT a commit/body
        # grant. Main must still prove the actual final Parent+ledger/body.
        self.data = {"chatOutputSourcePending": True, "recoverable": True, "sourcePreserved": True,
            "neuralWorkRepeated": False, "brainId": scope.brain_id, "originalRequestId": scope.request_id,
            "originalMethod": scope.method, "turnId": scope.turn_id, "inputSha256": scope.input_sha256,
            "executionId": scope.execution_id, "resumeId": scope.resume_id, "stage": "result-materialization"}
        _PENDING.add(self)
        super().__init__("original local result retains its Root publication: " + type(cause).__name__ + ": " + str(cause)[:256])


class _RootResultHandoff:
    def __init__(self, key, session, cursor, permit):
        if key is not _KEY: raise TypeError("Root result suffix needs its actual inherited finisher")
        from .chat_output_custody import ChatOutputMaterializationPermit, _PERMITS
        from .chat_finalization import NativeChatFinalizationCursor, _ISSUED as cursors
        if (type(permit) is not ChatOutputMaterializationPermit or permit not in _PERMITS
                or type(cursor) is not NativeChatFinalizationCursor or cursor not in cursors
                or permit.inherited_finish is not session or cursor.inherited_session is not session
                or permit.finalization_cursor is not cursor or permit.context is not cursor.context):
            raise TypeError("Root result suffix changed its actual cursor/materialization owner")
        permit.require(); cursor.require(session.brain, permit.context)
        self._session, self._cursor, self._permit = session, cursor, permit
        self._root, self._thread = session.root, threading.get_ident()
        self._result, self._publication, self._phase = None, None, "prepared"
        self._semantic_items = self._semantic_signature = None
        self._semantic_keys = None
        self._event_log_warning = None
        self._backend_result = None
        self._allocation_ack = None
        self._materialization_returned = False
        self._busy = False
        self._admitting = False
        _ISSUED.add(self)

    def require(self, session, cursor, permit):
        if (self not in _ISSUED or self._session is not session or self._cursor is not cursor or self._permit is not permit
                or self._thread != threading.get_ident() or session.root is not self._root and self._backend_result is None
                or session.__dict__.get("_root_result_handoff") is not self):
            raise ValueError("Root publication suffix lost its actual original Session/cursor/permit")
        permit.require()
        if permit.lease is None: raise ValueError("Root result suffix has no real held materialization quota")
        if self._result is not None: self.require_result_integrity()
        return self

    def _capture_allocation_ack(self):
        from .offload import _PolicyResourceLease
        from .shared_resource_ledger import SharedAllocationLease
        upper, scope = self._permit.lease, self._permit.scope
        if type(upper) is not _PolicyResourceLease or scope is None or type(upper._lease) is not SharedAllocationLease:
            return  # No weakened/fake positive fallback; legacy direct scopes keep their existing guard.
        lower = upper._lease
        if lower.kind != "ram": raise ValueError("Root result allocation is not its actual RAM lease")
        with lower.ledger._transaction() as db:
            row = db.execute("SELECT owner,kind,bytes,state,pid,session FROM leases WHERE token=?", (lower.token,)).fetchone()
        expected = (self._permit.policy.shared_resource_owner_id, "ram", self._permit.bytes, lower.ledger.pid, lower.ledger.session)
        if row is None or (row[0], row[1], row[2], row[4], row[5]) != expected or row[3] not in ("pending", "allocated"):
            raise ValueError("Root result lost its same actual original RAM token/ledger row")
        self._allocation_ack = (upper, lower, lower.ledger, lower.token, expected)

    def require_backend_allocation_ack(self, scope):
        """ACK-only post-suffix custody. NEVER old Source/learning permission."""
        if (self not in _ISSUED or self._backend_result is not self._result or self._backend_result is None
                or self._permit.scope is not scope or scope.permit is not self._permit or self._thread != threading.get_ident()
                or scope.root is not self._root or scope.worker.brains.get(scope.brain_id) is not self._root
                or scope.permit.result is not None and scope.permit.result is not self._result or self._allocation_ack is None):
            raise ValueError("Root result has no actual same backend-returned allocation acknowledgement")
        self.require_result_integrity()
        upper, lower, ledger, token, expected = self._allocation_ack
        if (self._permit.lease is not upper or upper._lease is not lower or lower.ledger is not ledger or lower.token != token
                or self._permit.bytes != expected[2]):
            raise ValueError("Root result allocation ACK cannot replace its original lease/token")
        with ledger._transaction() as db:
            row = db.execute("SELECT owner,kind,bytes,state,pid,session FROM leases WHERE token=?", (token,)).fetchone()
        if row is None and not (self._materialization_returned and scope.result is self._result and self._permit.allocated and lower.allocated):
            raise ValueError("Root result allocation ACK has no exact still-held real ledger state")
        if row is not None and ((row[0], row[1], row[2], row[4], row[5]) != expected or row[3] not in ("pending", "allocated")):
            raise ValueError("Root result allocation ACK has no exact still-held real ledger state")
        return self

    def require_result_integrity(self):
        """Post-learning retained RESULT, not the initial model fingerprint.

        Bound under the actual materialization lease with <=4096-character
        UTF8 scratch. Metrics/runtimeCard are separately admitted late metadata
        and may be added by the suffix; reply/actions/provenance never rebase.
        """
        from .chat_output_custody import _json_profile
        if self._result is None or self._semantic_items is None:
            raise ValueError("Root result has no actual original semantic binding")
        excluded = ("metrics", "runtimeCard") + (("eventLogWarning",) if self._event_log_warning is not None else ())
        if tuple(key for key in self._result if key not in excluded) != self._semantic_keys:
            raise ValueError("Root result added/dropped an originally retained semantic field")
        if self._event_log_warning is not None and self._result.get("eventLogWarning") != self._event_log_warning:
            raise ValueError("Root result changed its exact issued late event-log diagnostic")
        for key, present, value in self._semantic_items:
            if (key in self._result) != present or self._result.get(key) is not value:
                raise ValueError("Root result replaced an originally retained projection member")
        if _json_profile(self._semantic_items)[0] != self._semantic_signature:
            raise ValueError("Root retained post-learning result/proposal bytes changed")
        return self

    def note_event_log_warning(self, error):
        """Preserve the original suffix's one scalar diagnostic, not a seal reset."""
        self.require(self._session, self._cursor, self._permit)
        if (not isinstance(error, BaseException) or self._result is None or self._phase == "complete"
                or "eventLogWarning" in self._semantic_keys):
            raise ValueError("Root event warning has no actual original publication suffix")
        warning = type(error).__name__
        if not warning.isidentifier() or len(warning) > 128:
            raise ValueError("Root event warning is not its bounded exception-kind diagnostic")
        if self._event_log_warning is not None and self._event_log_warning != warning:
            raise ValueError("Root suffix cannot replace its original issued event diagnostic")
        self._event_log_warning = warning
        self._result["eventLogWarning"] = warning
        self.require_result_integrity()

    @contextmanager
    def admission_guard(self):
        self.require(self._session, self._cursor, self._permit)
        if self._busy or self._admitting: raise RuntimeError("retained Root result review cannot reenter publication/admission")
        self._admitting = True
        try:
            self.require_result_integrity()
            yield self
            self.require(self._session, self._cursor, self._permit)
        finally: self._admitting = False

    @property
    def result(self): return self._result
    @property
    def publication(self): return self._publication
    @property
    def cursor(self): return self._cursor
    @property
    def permit(self): return self._permit
    @property
    def acknowledged(self): return self._phase == "complete"

    def bind_result(self, result):
        self.require(self._session, self._cursor, self._permit)
        if (self._busy or type(result) is not dict or result.get("brainId") != self._root.brain_id
                or result.get("turnCommitted") is not True or self._cursor._state != "local"
                or self._permit.local_result is None):
            raise ValueError("Root result suffix precedes its actual completed child/root projection")
        if self._result is not None and self._result is not result:
            raise ValueError("Root publication suffix cannot replace its original admitted result")
        if self._result is None:
            from .chat_output_custody import _json_profile
            self._semantic_keys = tuple(key for key in result if key not in ("metrics", "runtimeCard"))
            self._semantic_items = tuple((key, True, result[key]) for key in self._semantic_keys)
            self._semantic_signature = _json_profile(self._semantic_items)[0]
            self._capture_allocation_ack()
        self._result, self._phase = result, "root-result"
        self.require_result_integrity()

    def bind_publication(self, observation):
        from .root_metadata_publication import RootMetadataPublicationObservation
        self.require(self._session, self._cursor, self._permit)
        if type(observation) is not RootMetadataPublicationObservation or self._result is None:
            raise TypeError("Root result needs its actual preallocated file publication observer")
        if observation._state()["root"] is not self._root:
            raise ValueError("Root result observer belongs to another actual root/thread")
        if self._publication is not None and self._publication is not observation:
            raise ValueError("Root result suffix cannot replace its original Save observer")
        self._publication = observation

    def retire_unselected_publication(self, observation):
        """Exact known-OLD attempt cleanup before retrying this DATA suffix.

        This never permits an UNKNOWN/SELECTED publication to be replaced,
        nor reruns the child finisher or releases its result allocation.
        """
        self.require(self._session, self._cursor, self._permit)
        if observation is not self._publication or observation._state()["root"] is not self._root:
            raise ValueError("Root suffix cannot detach another actual issued observer/root/thread")
        fate = observation.resolve_fate()
        if fate == "not-attempted" and observation.proof() is None:
            self._publication = None  # Routing detach only; no file/admission cleanup or success claim.
            return
        if fate != "old":
            raise ValueError("Root suffix cannot replace unknown/selected original file fate")
        observation.retire_old()  # Original convenience rollback + exact FD/RAM retirement ACK first.
        self._publication = None

    def finish(self):
        if self._phase == "complete": return self._result  # Fixed exact return ACK; not a new copy grant.
        self.require(self._session, self._cursor, self._permit)
        if self._busy: raise RuntimeError("Root-only publication cannot stack/reenter")
        if self._result is None:
            from .offload import NeuralStateResourcePause
            error = NeuralStateResourcePause("original child is local; unfinished Root data adoption is retained but not replayable",
                {"paused": True, "recoverable": True, "rootResultPreparationPending": True})
            error.retirement_owner = self
            raise error
        self._busy = True
        try:
            from .ultra_connected_execution import UltraInheritedExecutionSession
            from .connected_execution import ConnectedExecutionSession
            result = self._backend_result
            if result is None:
                if type(self) is UltraRootResultHandoff and type(self._session) is UltraInheritedExecutionSession:
                    result = UltraInheritedExecutionSession._continue_root_result_handoff(self._session, self)
                elif type(self) is ConnectedRootResultHandoff and type(self._session) is ConnectedExecutionSession:
                    result = ConnectedExecutionSession._continue_root_result_handoff(self._session, self)
                else: raise TypeError("Root result suffix has another actual backend/session")
                if result is not self._result: raise ValueError("Root publisher returned a replacement result graph")
                self._backend_result = result  # Actual RETURN point BEFORE either fallible materialization ACK.
            if result is not self._result: raise ValueError("Root publisher returned a replacement result graph")
            self.require_result_integrity()
            if not self._materialization_returned:
                self._permit.materialized(result)
                self._materialization_returned = True  # Actual same lease/ledger/result RETURN ACK before cursor ACK.
            if self._cursor._state != "committed": self._cursor.materialized(result)
            self._phase = "complete"
            return result
        finally: self._busy = False


class UltraRootResultHandoff(_RootResultHandoff): pass
class ConnectedRootResultHandoff(_RootResultHandoff): pass


def prepare_root_result_handoff(session, cursor, permit):
    existing = session.__dict__.get("_root_result_handoff")
    if existing is not None: return existing.require(session, cursor, permit)
    from .ultra_connected_execution import UltraInheritedExecutionSession
    from .connected_execution import ConnectedExecutionSession
    kind = UltraRootResultHandoff if type(session) is UltraInheritedExecutionSession else ConnectedRootResultHandoff if type(session) is ConnectedExecutionSession else None
    if kind is None: raise TypeError("Root result suffix needs an actual inherited backend")
    value = kind(_KEY, session, cursor, permit)
    session._root_result_handoff = value
    _CURSORS[cursor] = weakref.ref(value)
    return value


def root_result_handoff_for(cursor):
    reference = _CURSORS.get(cursor)
    value = None if reference is None else reference()
    if type(value) not in (UltraRootResultHandoff, ConnectedRootResultHandoff) or value not in _ISSUED: return None
    return value.require(value._session, cursor, value._permit)


def root_result_allocation_ack(scope):
    """Only the original private backend-returned bridge, never flags/duck types."""
    permit = scope.permit
    cursor = None if permit is None else permit.finalization_cursor
    if cursor is None: return None  # Normal original request construction precedes its first permit/cursor.
    reference = _CURSORS.get(cursor)
    value = None if reference is None else reference()
    if (type(value) not in (UltraRootResultHandoff, ConnectedRootResultHandoff) or value not in _ISSUED
            or value._backend_result is None or value.acknowledged): return None
    return value.require_backend_allocation_ack(scope)


def root_result_handoff_pending(scope, cause):
    from .chat_output_custody import ChatOutputRequest, _SCOPES
    if (type(scope) is not ChatOutputRequest or scope not in _SCOPES or not scope.active or scope.retirement_required
            or scope.permit is None or scope.permit.finalization_cursor is None): return None
    try: handoff = root_result_handoff_for(scope.permit.finalization_cursor)
    except (ValueError, RuntimeError): return None  # Retained-unqualified, never sourcePreserved routing.
    if (handoff is None or handoff.permit is not scope.permit or handoff.permit.scope is not scope or handoff.result is None
            or handoff.cursor._state not in ("local", "committed")): return None
    handoff.require(handoff._session, handoff.cursor, handoff.permit)
    if type(cause) is RootResultHandoffPending and cause in _PENDING and cause.handoff is handoff:
        pending = cause
    else: pending = RootResultHandoffPending(_KEY, handoff, cause)
    scope.pressure = handoff.permit.pressure = True
    # The SAME real permit/lease/result survives. No prelearning-source check,
    # root mutation authority, new cursor, Load or input acceptance is added.
    return pending


__all__ = ["UltraRootResultHandoff", "ConnectedRootResultHandoff", "RootResultHandoffPending", "prepare_root_result_handoff",
    "root_result_handoff_for", "root_result_handoff_pending"]
