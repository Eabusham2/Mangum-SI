"""Actual ordinary-turn output ownership, distinct from an idle result grant.

Full-output admission precedes decode. Pressure retains the original generated
tensor/context (and, when supplied, its issued finalization cursor); it is not
permission to run the neural request again. Immutable wire ownership is issued
only after the actual root completion has been proved and materialized.
"""
from contextlib import contextmanager, nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import stat
import sys
import threading
import uuid
import weakref


_KEY = object()
_SCOPES, _PERMITS = weakref.WeakSet(), weakref.WeakSet()
_CUSTODIANS = weakref.WeakSet()
_WIRE_SOURCES = weakref.WeakSet()
_CHECKPOINTS = weakref.WeakKeyDictionary()
_CHECKPOINT_SETTLEMENTS = weakref.WeakSet()
_RESULTS = {}
_LAST_RECEIPT = "_chat_output_delivery_receipt"
_REQUEST_SLOT = "_chat_output_request"
_FINALIZATION_SLOT = "_chat_output_pending_finalization"
_MATERIALIZATION_SLOT = "_chat_output_active_materialization"
_DELIVERY_SLOT = "_chat_output_delivery"
_CHECKPOINT_SLOT = "_chat_output_checkpoint_settlement"
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
_SHA = re.compile(r"[a-f0-9]{64}\Z")


def _identifier(value):
    if type(value) is not str or not _ID.fullmatch(value):
        raise ValueError("chat output changed its actual request/turn identity")
    return value


def _canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(",", ":"), allow_nan=False).encode("utf8")


def _generated_signature(generated):
    import torch
    if (not isinstance(generated, torch.Tensor) or generated.dtype != torch.long
            or generated.ndim != 2 or generated.shape[0] != 1):
        raise ValueError("chat output requires the actual retained I64 generation tensor")
    return (id(generated), tuple(generated.shape), str(generated.device),
        str(generated.dtype), int(generated._version), generated.data_ptr(),
        int(generated.storage_offset()), tuple(generated.stride()))


def _context_signature(brain, context):
    from .chat_continuation import FINAL_FIELDS
    if type(context) is not dict or set(context) not in (set(FINAL_FIELDS), set(FINAL_FIELDS) | {"ultra_working_source"}):
        raise ValueError("chat output requires its actual closed finalization context")
    generated, prompt = context["generated"], context["prompt_ids"]
    signature = _generated_signature(generated)
    if (not hasattr(prompt, "shape") or len(prompt.shape) != 2 or prompt.shape[0] != 1
            or int(prompt.shape[1]) > int(generated.shape[1])
            or type(context["input_sha256"]) is not str or not _SHA.fullmatch(context["input_sha256"])
            or type(context["turn_id"]) is not str or len(context["turn_id"]) > 128):
        raise ValueError("chat output changed its original prompt/input/turn source")
    return signature, _generated_signature(prompt), id(context), brain.resource_policy, context["input_sha256"], context["turn_id"]


def _require_inherited_owner(session, brain, root):
    from .ultra_connected_execution import UltraInheritedExecutionSession
    from .connected_execution import ConnectedExecutionSession
    if (type(session) not in {UltraInheritedExecutionSession, ConnectedExecutionSession}
            or session.root is not root or session.brain is not brain or session.closed
            or root.__dict__.get("_connected_execution_active") != session.entry["id"]
            or type(session) is UltraInheritedExecutionSession
            and root.__dict__.get("_ultra_retained_inherited_execution_session") is not session):
        raise ValueError("chat output lost its exact actual inherited root/source owner")


class ChatOutputMaterializationPending(RuntimeError):
    """A live original finisher, never a committed target/body receipt."""
    def __init__(self, permit, cause):
        if type(permit) is not ChatOutputMaterializationPermit or permit not in _PERMITS:
            raise ValueError("finalization pressure has no actual issued output owner")
        self.retirement_owner = permit.scope or permit
        self.permit, self.finalization_cursor = permit, permit.finalization_cursor
        self.committed = False
        scope = permit.scope
        self.data = {"chatFinalizationPending": True, "recoverable": True,
            "sourcePreserved": True, "committed": False, "neuralWorkRepeated": False,
            "brainId": permit.root.brain_id, "resumeId": permit.resume_id}
        if scope is not None:
            self.data.update(originalRequestId=scope.request_id, originalMethod=scope.method,
                turnId=scope.turn_id, inputSha256=scope.input_sha256, executionId=scope.execution_id)
        super().__init__("original chat finalization awaits output admission: "
            + type(cause).__name__ + ": " + str(cause)[:256])


class ChatOutputSourcePending(RuntimeError):
    """Exact live request/cleanup/result owner, not an issued body target."""
    def __init__(self, scope, cause):
        require_chat_output_request(scope)
        if scope.result is None and scope.permit is not None:
            scope.permit.require()  # Changed source is not preserved pressure.
        self.retirement_owner, self.scope = scope, scope
        self.data = {"chatOutputSourcePending": True, "recoverable": True, "sourcePreserved": True,
            "neuralWorkRepeated": False, "brainId": scope.root.brain_id,
            "originalRequestId": scope.request_id, "originalMethod": scope.method,
            "turnId": scope.turn_id, "inputSha256": scope.input_sha256,
            "executionId": scope.execution_id, "resumeId": scope.resume_id,
            "stage": "source-cleanup" if scope.retirement_required else "result-materialization" if scope.result is not None else "original-request"}
        super().__init__("original chat output still owns its source: " + type(cause).__name__ + ": " + str(cause)[:256])


class ChatOutputCheckpointPending(RuntimeError):
    """Actual saved-source retirement, never another live finisher grant."""
    def __init__(self, owner, cause):
        if type(owner) is not _ChatOutputCheckpointSettlement or owner not in _CHECKPOINT_SETTLEMENTS:
            raise ValueError("checkpoint status has no actual retained source receipt")
        self.retirement_owner = owner.receipt
        scope = owner.scope_ref()
        if scope is None: raise ValueError("checkpoint status lost its actual original request")
        self.data = {"chatCheckpointSettlementPending": owner.state != "retired", "recoverable": True,
            "checkpointCommitKnown": owner.receipt.actual_commit_known,
            "brainId": scope.brain_id, "checkpointId": owner.receipt.checkpoint_id,
            "originalRequestId": scope.request_id, "originalMethod": scope.method,
            "turnId": scope.turn_id, "inputSha256": scope.input_sha256, "executionId": scope.execution_id,
            "turnCommitted": False, "neuralWorkRepeated": False}
        super().__init__("the exact saved chat source awaits checkpoint settlement: "
            + type(cause).__name__ + ": " + str(cause)[:256])


class ChatOutputRequest:
    def __init__(self, key, worker, brain, request_id, *, turn_id, input_sha256, execution_session=None,
                 _restored_cursor=None):
        if key is not _KEY:
            raise ValueError("chat output requires its actual Worker invocation")
        root = execution_session.root if execution_session is not None else brain
        with worker._active_request_lock:
            active = worker._active_request
        if (worker.worker_role != "neural" or worker.brains.get(root.brain_id) is not root
                or active is None or active[0] not in {"chat", "resume_chat", "resume_inherited_chat"}
                or active[1] != request_id or type(input_sha256) is not str or not _SHA.fullmatch(input_sha256)
                or root.__dict__.get(_REQUEST_SLOT) is not None
                or root.__dict__.get(_FINALIZATION_SLOT) is not None
                or root.__dict__.get(_DELIVERY_SLOT) is not None
                or root.__dict__.get(_CHECKPOINT_SLOT) is not None
                or root.__dict__.get("_chat_saved_origin_refusal_attempt") is not None):
            raise ValueError("chat output invocation changed its actual loaded root/request owner")
        self.worker, self.brain, self.root = worker, brain, root
        self.brain_id = _identifier(root.brain_id)
        self.engine_path = getattr(root, "engine_path", None)
        self.decoder = getattr(brain, "decoder", None)
        self.transport_request_id, self.transport_method = _identifier(request_id), active[0]
        self._transport_origin = self.transport_request_id, self.transport_method
        self.request_id, self.method = self.transport_request_id, self.transport_method
        self.turn_id, self.input_sha256 = _identifier(turn_id), input_sha256
        self.execution_session = execution_session
        self.execution_id = None if execution_session is None else execution_session.entry["id"]
        self._restored_source_cursor = _restored_cursor
        publication = None
        if _restored_cursor is not None:
            from .chat_finalization import NativeChatFinalizationCursor
            if type(_restored_cursor) is not NativeChatFinalizationCursor:
                raise ValueError("saved chat output requires its exact verified original cursor")
            _restored_cursor.require_verified_restoration(brain, inherited_session=execution_session)
            publication = _restored_cursor.restore_origin_record()
            if (self.transport_method != ("resume_inherited_chat" if execution_session is not None else "resume_chat")
                    or _restored_cursor.root is not root or publication["brainId"] != root.brain_id
                    or publication["turnId"] != turn_id or publication["inputSha256"] != input_sha256
                    or publication["executionId"] != self.execution_id):
                raise ValueError("saved chat output changed its actual loaded root/original invocation mapping")
            self.request_id, self.method = publication["originalRequestId"], publication["originalMethod"]
        if (self.method == "resume_inherited_chat") != (self.execution_id is not None):
            raise ValueError("chat output invocation changed its exact inherited root source")
        if self.execution_id is not None: _identifier(self.execution_id)
        self.policy, self.thread = root.resource_policy, threading.get_ident()
        self.device_resources = self.policy.device_resources
        self.resume_id = uuid.uuid4().hex
        self.permit = self.result = self.custodian = None
        # Existing request storage owns a preparation even when publishing a
        # WeakMap/root-slot pointer fails or its removal loses an ACK.
        self._checkpoint_preparation = None
        self.source_reader = None
        self._publication = ({"lastStreamSequence": 0, "outputTokens": 0, "publishedText": ""} if publication is None
            else {name: publication[name] for name in ("lastStreamSequence", "outputTokens", "publishedText")})
        self.active, self.pressure, self.retirement_required = True, _restored_cursor is not None, False
        _SCOPES.add(self)
        root.__dict__[_REQUEST_SLOT] = self
        if brain is not root: brain.__dict__[_REQUEST_SLOT] = self
        self.require()

    def require(self):
        if (self not in _SCOPES or not self.active or threading.get_ident() != self.thread
                or self.worker.worker_role != "neural" or self.worker.brains.get(self.brain_id) is not self.root
                or self.root.brain_id != self.brain_id or getattr(self.root, "engine_path", None) != self.engine_path
                or getattr(self.brain, "decoder", None) is not self.decoder
                or self.root.resource_policy is not self.policy
                or self.policy.device_resources is not self.device_resources
                or (self.transport_request_id, self.transport_method) != self._transport_origin
                or self.root.__dict__.get(_REQUEST_SLOT) is not self
                or self.brain.__dict__.get(_REQUEST_SLOT) is not self):
            raise ValueError("chat output lost its actual loaded invocation/policy owner")
        if self.execution_session is not None:
            session = self.execution_session
            if session.entry["id"] != self.execution_id:
                raise ValueError("chat output lost its actual inherited finalization owner")
            if self.result is None:
                from .root_result_handoff import root_result_allocation_ack
                if root_result_allocation_ack(self) is None:
                    _require_inherited_owner(session, self.brain, self.root)
            elif (type(self.permit) is not ChatOutputMaterializationPermit or self.permit not in _PERMITS
                    or self.permit.scope is not self or self.permit.result is not self.result or not self.permit.allocated):
                raise ValueError("chat output has no original admitted root result after inherited cleanup")

    def retain(self, permit):
        self.require()
        if type(permit) is not ChatOutputMaterializationPermit or permit not in _PERMITS or permit.scope is not self:
            raise ValueError("chat finalization handoff has another actual output owner")
        if self.permit is not None and self.permit is not permit:
            raise ValueError("another finisher already owns this original chat output")
        self.permit, self.pressure = permit, True
        self.root.__dict__[_FINALIZATION_SLOT] = permit

    def note_publication(self, sequence, published_text, output_tokens):
        self.stream_frontier()
        if (type(sequence) is not int or sequence < self._publication["lastStreamSequence"]
                or type(output_tokens) is not int or output_tokens < self._publication["outputTokens"]
                or type(published_text) is not str):
            raise ValueError("chat output publication lost its original scalar frontier")
        # Existing immutable string pointer, not decode/UTF8/list reconstruction.
        self._publication = {"lastStreamSequence": sequence, "outputTokens": output_tokens, "publishedText": published_text}

    def stream_frontier(self):
        # The actual stream closure also serves existing codec preview threads.
        # This lane observes only issued-owner/scalar flags, never a Tensor or
        # a neural-thread grant. Its caller already holds sequence_lock.
        if (self not in _SCOPES or not self.active or self.worker.brains.get(self.brain_id) is not self.root
                or self.root.resource_policy is not self.policy or self.root.brain_id != self.brain_id
                or self.root.__dict__.get(_REQUEST_SLOT) is not self):
            raise ValueError("chat stream lost its actual original publication owner")
        return dict(self._publication)

    def publication_frontier(self):
        self.require()
        return {"brainId": self.root.brain_id, "originalRequestId": self.request_id, "originalMethod": self.method,
            "turnId": self.turn_id, "inputSha256": self.input_sha256, "executionId": self.execution_id, **self._publication}

    def bind_source_reader(self, reader):
        self.require()
        from .chat_finalization_tensor_reader import FinalizationSourceReader
        if type(reader) is not FinalizationSourceReader:
            raise ValueError("chat output source reader has no actual issued runtime type")
        reader.require_owner(self)
        if self.source_reader is not None and self.source_reader is not reader:
            raise ValueError("another exact reader owns this original chat invocation")
        self.source_reader = reader

    def require_source_reader(self, reader):
        self.require()
        from .chat_finalization_tensor_reader import FinalizationSourceReader
        if type(reader) is not FinalizationSourceReader or self.source_reader is not reader:
            raise ValueError("chat output reader changed its actual invocation owner")
        reader.require_owner(self)

    def prepare_source_reader(self):
        self.require()
        from .chat_finalization_tensor_reader import FinalizationSourceReader
        if self._restored_source_cursor is not None:
            self.borrow_restored_source_reader(self._restored_source_cursor)
            from .chat_output_ram import pin_chat_output_ram_origin
            # The authenticated original bytes remain frozen through ledger
            # IO/callbacks; a new request cannot reset their Store baseline.
            with self._restored_source_cursor.admission_guard(): pin_chat_output_ram_origin(self)
            return self.source_reader
        if self.source_reader is None: FinalizationSourceReader.for_request(self)
        self.require_source_reader(self.source_reader)
        from .chat_output_ram import pin_chat_output_ram_origin
        pin_chat_output_ram_origin(self)
        return self.source_reader

    def borrow_restored_source_reader(self, cursor):
        self.require()
        if cursor is not self._restored_source_cursor:
            raise ValueError("saved output cannot borrow another original completed frontier")
        cursor.require_verified_restoration(self.brain, inherited_session=self.execution_session)
        reader = cursor.verified_source_reader()
        self.bind_source_reader(reader)  # Exact private Store borrow validator.
        cursor.attach_request_origin(self)
        self.require_source_reader(reader)
        return reader

    def leave(self):
        self.require()
        if self.pressure or self.result is not None or self.custodian is not None or self.retirement_required:
            return  # Exact pending/committed output still owns its lifetime.
        if (self._restored_source_cursor is not None and not self._restored_source_cursor._closed
                and (self.permit is None or not self.permit.yielded)):
            # Unwinding a new RPC does not retire the authenticated stored
            # cursor/window. Only its real finisher/body or explicit fate can.
            self.pressure = True
            return
        if self.permit is not None and self.permit.lease is not None and not self.permit.allocated:
            # An admitted finisher failed after its boundary. Its exact cursor/
            # context/allowance stay retained for real source recovery, not a
            # new finisher or a guessed allocation-release acknowledgement.
            self.retirement_required = True
            return
        if self.permit is not None and self.permit.yielded and self.permit.finalization_cursor is not None:
            self.permit.finalization_cursor.close()
        if self.source_reader is not None:
            try: self.source_reader.close()
            except BaseException as error:
                self.retirement_required = True; error.retirement_owner = self
                raise
            self.source_reader = None
        self.active = False
        for brain in (self.root, self.brain):
            if brain.__dict__.get(_REQUEST_SLOT) is self: brain.__dict__.pop(_REQUEST_SLOT)


def issue_chat_output_request(worker, brain, request_id, *, turn_id, input_sha256, execution_session=None):
    return ChatOutputRequest(_KEY, worker, brain, request_id, turn_id=turn_id,
        input_sha256=input_sha256, execution_session=execution_session)


def issue_restored_chat_output_request(worker, brain, request_id, *, cursor, execution_session=None):
    """New transport, original verified publication; not activated by JSON.

    The normal resume route must separately have Main's actual saved-origin
    proof before invoking this issuer. Store runtime authority, not decoded
    publication data, grants this Worker-only source/reader borrow.
    """
    from .chat_finalization import NativeChatFinalizationCursor
    if type(cursor) is not NativeChatFinalizationCursor:
        raise ValueError("saved chat output requires its exact verified original cursor")
    cursor.require_verified_restoration(brain, inherited_session=execution_session)
    publication = cursor.restore_origin_record()
    scope = ChatOutputRequest(_KEY, worker, brain, request_id, turn_id=publication["turnId"],
        input_sha256=publication["inputSha256"], execution_session=execution_session, _restored_cursor=cursor)
    try:
        # No quota/decode/reader construction here. Retain the exact cursor
        # BEFORE borrow validation or any later admission callback can fail.
        permit = ChatOutputMaterializationPermit(_KEY, brain, cursor.context, scope=scope,
            inherited_finish=execution_session, finalization_cursor=cursor)
        scope.retain(permit)
        scope.borrow_restored_source_reader(cursor)
    except BaseException as error:
        scope.retirement_required = True
        error.retirement_owner = scope
        raise
    return scope


def prepare_single_restored_chat_output(worker, brain, params, request_id, payload, manifest):
    """Actual Single Store source only; never a renderer/phase-flag grant.

    The current RPC is only transport. The privately restored publication's
    original nine fields, reader, context and policy remain the source owner.
    Main's separate saved-file capability is still needed to accept its body.
    """
    from .chat_finalization import NativeChatFinalizationCursor, PHASE, FRONTIER, is_finalization_continuation
    from .execution_checkpoint import _VerifiedFinalizationRestore, _FINALIZATION_RESTORES
    from .chat_finalization_sources import RestoreFinalizationSourceScope, require_finalization_reader_owner
    allowed = {"brainId", "storagePath", "checkpointId", "streamId", "toolSchemas", "pendingObservations", "savedOriginAttempt"}
    if (type(params) is not dict or set(params) - allowed or type(payload) is not dict
            or type(payload.get("cursor")) is not NativeChatFinalizationCursor or type(manifest) is not dict):
        raise ValueError("restored finalization accepts only its exact saved source, never input/config overrides")
    cursor = payload["cursor"]
    cursor.require_verified_restoration(brain, inherited_session=None)
    receipt = cursor._verified_restore
    source = cursor._source_owner
    if (type(receipt) is not _VerifiedFinalizationRestore or receipt not in _FINALIZATION_RESTORES
            or receipt.brain is not brain or receipt.manifest is not manifest or receipt.payload is not payload
            or receipt.cursor is not cursor or receipt.context is not payload.get("context")
            or cursor.context is not payload["context"] or cursor.root is not brain or cursor.brain is not brain
            or cursor.inherited_session is not None or type(source) is not RestoreFinalizationSourceScope
            or receipt.source_scope is not source or source.store is not receipt.store
            or source.manifest is not manifest or source.reader is not receipt.reader
            or receipt.store.policy is not brain.resource_policy or receipt.store.engine != Path(brain.engine_path)
            or worker.worker_role != "neural" or worker.brains.get(brain.brain_id) is not brain):
        raise ValueError("restored finalization has no exact selected Single Store/loaded source custody")
    require_finalization_reader_owner(source)
    original = cursor.restore_origin_record()
    with worker._active_request_lock: active = worker._active_request
    if (active != ("resume_chat", request_id) or type(request_id) is not str or not _ID.fullmatch(request_id)
            or params.get("brainId") != brain.brain_id or original["brainId"] != brain.brain_id
            or original["executionId"] is not None or type(params.get("storagePath")) is not str
            or Path(params["storagePath"]) != Path(brain.storage_path)
            or not Path(params["storagePath"]).is_absolute()
            or params.get("checkpointId") != manifest.get("checkpointId")
            or params.get("streamId") != original["turnId"]
            or type(params.get("toolSchemas", [])) is not list
            or type(params.get("pendingObservations", [])) is not list):
        raise ValueError("restored finalization changed its actual new transport/original saved tuple")
    if params.get("pendingObservations"):
        # A completed sample cannot pretend to ingest another observation.
        # Main retains its queue; public activation remains gated on that
        # separate reconciliation, never silent loss or another sample.
        raise ValueError("restored finalization retains new observations for separate reconciliation; none were ingested")
    # Store already checked the closed PRE-bind payload before adding its real
    # parameter journal. Validate the closed bound context here instead of
    # relabeling that pre-bind wire validator to accept a runtime journal.
    _context_signature(brain, payload["context"])
    if (manifest.get("phase") != PHASE or manifest.get("frontier", {}).get("phase") != FRONTIER
            or not is_finalization_continuation(payload.get("continuation"))):
        raise ValueError("restored finalization lost its exact verified continuation phase")
    saved_worker, frontier = manifest.get("worker"), manifest.get("frontier")
    if (type(saved_worker) is not dict or type(frontier) is not dict
            or saved_worker.get("brainId") != brain.brain_id or saved_worker.get("turnId") != original["turnId"]
            or saved_worker.get("lastStreamSequence") != original["lastStreamSequence"]
            or saved_worker.get("publishedText") != original["publishedText"]
            or frontier.get("turnId") != original["turnId"] or frontier.get("inputSha256") != original["inputSha256"]
            or frontier.get("lastStreamSequence") != original["lastStreamSequence"]
            or frontier.get("publishedTokens") != original["outputTokens"]
            or manifest.get("status") != "suspended"):
        raise ValueError("restored finalization changed its authenticated saved worker publication frontier")
    # No outer admission guard here: attach/borrow validates through its own
    # exact prepared reader. Holding one around it would recursively enter it.
    return issue_restored_chat_output_request(worker, brain, request_id, cursor=cursor)


def chat_output_finalization_origin(brain):
    scope = brain.__dict__.get(_REQUEST_SLOT)
    if scope is None: return None
    if type(scope) is not ChatOutputRequest or scope not in _SCOPES:
        raise ValueError("chat finalization has no actual issued request origin")
    scope.require(); return scope


def require_chat_output_request(scope):
    if type(scope) is not ChatOutputRequest or scope not in _SCOPES:
        raise ValueError("chat output source has no actual privately issued request")
    scope.require(); return scope


class _ChatOutputCheckpointSettlement:
    """Strong preparation/cleanup owner installed before the possible CAS."""
    def __init__(self, key, scope, receipt, cursor, permit):
        if key is not _KEY: raise ValueError("checkpoint settlement requires its actual source owner")
        self.scope_ref = weakref.ref(scope)
        self.receipt, self.cursor, self.permit, self.reader = receipt, cursor, permit, scope.source_reader
        self.brain, self.root, self.policy, self.manager = scope.brain, scope.root, scope.policy, scope.device_resources
        self.thread, self.state = scope.thread, "prepared"
        _CHECKPOINT_SETTLEMENTS.add(self)

    def require_owner(self, scope, receipt):
        if (type(scope) is not ChatOutputRequest or self not in _CHECKPOINT_SETTLEMENTS or self.scope_ref() is not scope or self.receipt is not receipt
                or scope not in _SCOPES or threading.get_ident() != self.thread):
            raise ValueError("checkpoint settlement changed its original privately held owner")
        if self.state == "retired": return
        mapped = _CHECKPOINTS.get(scope)
        if (scope._checkpoint_preparation is not self or mapped is not self and (self.state != "prepared" or mapped is not None)
                or self.root.resource_policy is not self.policy
                or self.policy.device_resources is not self.manager or scope.policy is not self.policy
                or scope.worker.brains.get(scope.brain_id) is not self.root or scope.permit is not self.permit
                or self.permit.scope is not scope or self.permit.lease is not None or self.permit.allocated
                or self.permit.borrows or scope.result is not None or scope.custodian is not None
                or any(brain.__dict__.get(_CHECKPOINT_SLOT) is not self
                    and (self.state != "prepared" or brain.__dict__.get(_CHECKPOINT_SLOT) is not None)
                    for brain in (self.brain, self.root))):
            raise ValueError("checkpoint retirement lost its exact original request/policy/source custody")


def prepare_chat_output_checkpoint(scope, receipt):
    """Preallocate exact preparation custody BEFORE a possible global CAS."""
    from .chat_finalization_checkpoint import require_finalization_checkpoint_receipt
    require_finalization_checkpoint_receipt(receipt)
    require_chat_output_request(scope)
    permit = scope.permit
    if (type(permit) is not ChatOutputMaterializationPermit or permit not in _PERMITS
            or permit.scope is not scope or permit.lease is not None or permit.allocated or permit.borrows
            or not permit.active or scope.result is not None or scope.custodian is not None
            or scope.retirement_required or scope.source_reader is None):
        raise ValueError("checkpoint retention has no actual unadmitted original finisher")
    cursor = permit.finalization_cursor
    receipt.require_prepared(scope, cursor)
    old = scope._checkpoint_preparation
    if old is not None:
        old.require_owner(scope, receipt)
        if (old.cursor is not cursor or old.permit is not permit or _CHECKPOINTS.get(scope) is not old
                or any(brain.__dict__.get(_CHECKPOINT_SLOT) is not old for brain in (scope.brain, scope.root))):
            raise ValueError("another original finisher already owns this checkpoint preparation")
        return old
    if _CHECKPOINTS.get(scope) is not None:
        raise ValueError("another actual checkpoint map owns this original request")
    for brain in (scope.brain, scope.root):
        if brain.__dict__.get(_CHECKPOINT_SLOT) is not None:
            raise ValueError("another actual saved-source settlement owns this neural host")
    owner = _ChatOutputCheckpointSettlement(_KEY, scope, receipt, cursor, permit)
    scope._checkpoint_preparation = owner
    # Every owner/map/root-slot allocation is BEFORE CAS. Publish the map
    # first so the issuer's exact abort can find even a partially installed
    # preparation if a later dictionary allocation fails.
    _CHECKPOINTS[scope] = owner
    for brain in (scope.brain, scope.root): brain.__dict__[_CHECKPOINT_SLOT] = owner
    return owner


def retain_chat_output_checkpoint(scope, receipt):
    """Actual post-CAS callback: fixed state publication, no new custody."""
    from .chat_finalization_checkpoint import require_finalization_checkpoint_receipt
    require_finalization_checkpoint_receipt(receipt)
    owner = scope._checkpoint_preparation if type(scope) is ChatOutputRequest and scope in _SCOPES else None
    if (type(owner) is not _ChatOutputCheckpointSettlement
            or owner.receipt is not receipt or owner.scope_ref() is not scope or threading.get_ident() != owner.thread
            or owner.state not in ("prepared", "held")):
        raise ValueError("global checkpoint acknowledgement has no preallocated exact original owner")
    # The receipt's actual Complete callback proves the fate before calling
    # here. All semantic/raw-source validation belongs before CAS or in the
    # later ready proof, never between global replacement and this mark.
    receipt.require_committed_identity(scope, owner.cursor)
    owner.state = "held"
    return owner


def abort_chat_output_checkpoint(scope, receipt):
    """Known pre-CAS preparation abort only; preserve the original finisher."""
    from .chat_finalization_checkpoint import require_finalization_checkpoint_receipt
    require_finalization_checkpoint_receipt(receipt)
    if type(scope) is not ChatOutputRequest or scope not in _SCOPES:
        raise ValueError("checkpoint abort has no actual original request/receipt")
    permit = scope.permit
    if (type(permit) is not ChatOutputMaterializationPermit or permit not in _PERMITS
            or permit.scope is not scope):
        raise ValueError("checkpoint abort lost its actual original finisher")
    receipt.require_abandon_prepared(scope, permit.finalization_cursor)
    owner = scope._checkpoint_preparation
    if owner is None:
        # Preparation may fail before the WeakMap insertion (including the
        # owner allocation itself). That is a known no-CAS no-op, not an
        # excuse to mask the original MemoryError or close live sources.
        if (_CHECKPOINTS.get(scope) is not None
                or any(brain.__dict__.get(_CHECKPOINT_SLOT) is not None for brain in (scope.brain, scope.root))):
            raise ValueError("checkpoint abort found a foreign source settlement")
        return
    if (type(owner) is not _ChatOutputCheckpointSettlement or owner not in _CHECKPOINT_SETTLEMENTS
            or owner.scope_ref() is not scope or owner.receipt is not receipt
            or owner.state != "prepared" or threading.get_ident() != owner.thread
            or owner.brain is not scope.brain or owner.root is not scope.root or owner.permit is not permit
            or owner.cursor is not permit.finalization_cursor
            or _CHECKPOINTS.get(scope) is not None and _CHECKPOINTS.get(scope) is not owner
            or any(brain.__dict__.get(_CHECKPOINT_SLOT) is not None
                and brain.__dict__.get(_CHECKPOINT_SLOT) is not owner for brain in (owner.brain, owner.root))):
        raise ValueError("checkpoint abort has no exact partially prepared original owner")
    # Unlike committed retirement, failed preparation may have installed
    # only one root slot. Remove ONLY actual installed pointers; absence is
    # not a source/close acknowledgement, and foreign pointers are refused.
    try:
        for brain in (owner.brain, owner.root):
            if brain.__dict__.get(_CHECKPOINT_SLOT) is owner: brain.__dict__.pop(_CHECKPOINT_SLOT)
        if _CHECKPOINTS.get(scope) is owner: _CHECKPOINTS.pop(scope)
    except BaseException as error:
        error.retirement_owner, error.checkpoint_committed = receipt, False
        raise
    scope._checkpoint_preparation = None
    owner.state = "aborted"
    owner.cursor = owner.permit = owner.reader = None
    owner.brain = owner.root = owner.policy = owner.manager = None


def settle_chat_output_checkpoint(scope, receipt):
    """Retire only the SAME pending source after its genuine saved fate.

    No flag, decoded record, standalone save acknowledgement or stdout result
    can grant this handoff. A failed close retains the exact cleanup owner;
    subsequent calls never require disposed cursor state or repeat a CAS.
    """
    from .chat_finalization_checkpoint import require_finalization_checkpoint_receipt
    if type(scope) is not ChatOutputRequest or scope not in _SCOPES:
        raise ValueError("checkpoint settlement has no actual original issued request")
    owner = _CHECKPOINTS.get(scope)
    require_finalization_checkpoint_receipt(receipt)
    if type(owner) is not _ChatOutputCheckpointSettlement:
        raise ValueError("checkpoint settlement has no actual post-CAS retained receipt")
    owner.require_owner(scope, receipt)
    if owner.state == "retired": return
    if owner.state == "prepared":
        raise ValueError("checkpoint preparation is not a committed safe-retirement receipt")
    if owner.state == "held":
        receipt.require_ready(scope, owner.cursor)
        owner.state = "retiring"  # BEFORE the first fallible close.
    try:
        # After this boundary only held identities authorize cleanup. In
        # particular, cursor.require/receipt.require_ready cannot be called
        # again after the cursor has correctly disposed its live fields.
        owner.cursor.close()
        owner.reader.close()
        owner.require_owner(scope, receipt)
        from .chat_output_ram import retire_chat_output_ram_origin
        retire_chat_output_ram_origin(scope)
        scope.source_reader = None
        scope.permit.active = False
        scope.active = False
        for brain in (owner.brain, owner.root):
            if brain.__dict__.get(_REQUEST_SLOT) is scope: brain.__dict__.pop(_REQUEST_SLOT)
            for name in (_FINALIZATION_SLOT, _MATERIALIZATION_SLOT):
                if brain.__dict__.get(name) is owner.permit: brain.__dict__.pop(name)
        receipt.retired(scope, owner.cursor)
    except BaseException as error:
        error.retirement_owner = receipt
        error.checkpoint_committed = True
        raise
    for brain in (owner.brain, owner.root):
        if brain.__dict__.get(_CHECKPOINT_SLOT) is owner: brain.__dict__.pop(_CHECKPOINT_SLOT)
    scope._checkpoint_preparation = None
    scope.permit = None
    scope.pressure = scope.retirement_required = False
    owner.state = "retired"
    # Keep only the small exact receipt/idempotence record, not the expired
    # native forest, generated/context tensors or a WeakKey->strong-key cycle.
    owner.cursor = owner.permit = owner.reader = None
    owner.brain = owner.root = owner.policy = owner.manager = None


def require_no_pending_chat_output_checkpoint(brain):
    owner = brain.__dict__.get(_CHECKPOINT_SLOT)
    if owner is None:
        scope = brain.__dict__.get(_REQUEST_SLOT)
        if type(scope) is ChatOutputRequest and scope in _SCOPES: owner = scope._checkpoint_preparation
        if owner is None: return
    if type(owner) is not _ChatOutputCheckpointSettlement or owner not in _CHECKPOINT_SETTLEMENTS:
        raise ValueError("saved chat source slot has no actual retained checkpoint owner")
    scope = owner.scope_ref()
    owner.require_owner(scope, owner.receipt)
    raise ChatOutputCheckpointPending(owner, RuntimeError("settle the actual committed capsule before another neural request"))


def chat_output_checkpoint_pending(scope, cause):
    """Actual post-CAS failure status only, not a retry/loaded-source grant."""
    owner = scope._checkpoint_preparation if type(scope) is ChatOutputRequest and scope in _SCOPES else None
    if owner is None: return None
    owner.require_owner(scope, owner.receipt)
    return ChatOutputCheckpointPending(owner, cause)


def chat_output_retained_finalization_pending(scope, cause):
    """Keep the real unmaterialized finisher on non-quota failures too.

    Known pre-CAS preparation failure is not permission for Worker rollback.
    Raw/source validation can grant the existing finish-only pause, or report
    retained-but-unqualified custody; it can never bless changed bytes.
    """
    if type(scope) is not ChatOutputRequest or scope not in _SCOPES or not scope.active:
        return None
    checkpoint = chat_output_checkpoint_pending(scope, cause)
    if checkpoint is not None: return checkpoint
    from .execution_checkpoint import ordinary_completion_pending
    completion = ordinary_completion_pending(scope, cause)
    if completion is not None: return completion
    permit = scope.permit
    if (type(permit) is not ChatOutputMaterializationPermit or permit not in _PERMITS
            or permit.scope is not scope or not permit.active or permit.allocated
            or scope.result is not None or scope.custodian is not None):
        return None
    from .chat_finalization import NativeChatFinalizationCursor, _ISSUED as issued_cursors
    cursor = permit.finalization_cursor
    if type(cursor) is not NativeChatFinalizationCursor or cursor not in issued_cursors:
        return None
    # Retain before any fallible signature/read validation or error-record
    # construction. Even corrupt/unqualified bytes must not be rolled back
    # into a new sampler by a generic Worker error handler. An existing output
    # lease is not proof that its finisher succeeded: save/learning can fail
    # after admission and leave a failed cursor. Preserve that exact owner,
    # not a SourcePending constructor which would re-require the failed cursor
    # and mask the original error.
    scope.pressure = permit.pressure = True
    try:
        scope.require(); permit.require()
        if cursor._state != "pending" or cursor._phase is not None or cursor.origin is not scope:
            raise ValueError("the original finalizer is not at its intact pending boundary")
        cursor.require_prepared_source_integrity()
    except BaseException as source_error:
        scope.retirement_required = True
        from .chat_finalization_tensor_reader import FinalizationReadNotQualified
        retained = FinalizationReadNotQualified("original chat finalizer is retained but source integrity is not qualified: "
            + type(source_error).__name__ + "; original failure: " + type(cause).__name__ + ": " + str(cause)[:256])
        retained.retirement_owner, retained.source_error, retained.operation_error = scope, source_error, cause
        retained.data = {"stage": "finalization-source-integrity", "sourcePreserved": False,
            "originalOwnerRetained": True, "committed": False, "neuralWorkRepeated": False,
            "brainId": scope.brain_id, "originalRequestId": scope.request_id, "originalMethod": scope.method,
            "turnId": scope.turn_id, "inputSha256": scope.input_sha256, "executionId": scope.execution_id}
        return retained
    return ChatOutputMaterializationPending(permit, cause)


class ChatOutputMaterializationPermit:
    def __init__(self, key, brain, context, *, scope=None, inherited_finish=None, finalization_cursor=None):
        if key is not _KEY or scope is not None and (type(scope) is not ChatOutputRequest or scope not in _SCOPES):
            raise ValueError("chat output materialization has no actual issued source")
        self.brain, self.context, self.scope = brain, context, scope
        self.inherited_finish = inherited_finish
        self.root = inherited_finish.root if inherited_finish is not None else brain
        if scope is not None:
            scope.require()
            if scope.brain is not brain or scope.root is not self.root or scope.execution_session is not inherited_finish:
                raise ValueError("chat materialization changed its actual root/child invocation")
        if inherited_finish is not None:
            _require_inherited_owner(inherited_finish, brain, self.root)
        self.signature = _context_signature(brain, context)
        self.policy, self.thread = self.root.resource_policy, threading.get_ident()
        self.finalization_cursor, self.resume_id = finalization_cursor, scope.resume_id if scope is not None else uuid.uuid4().hex
        if finalization_cursor is not None:
            from .chat_finalization import NativeChatFinalizationCursor
            if type(finalization_cursor) is not NativeChatFinalizationCursor:
                raise ValueError("chat output refusal has no actual finalization cursor")
            finalization_cursor.require(brain, context)
        tokens = int(context["generated"].shape[1]) - int(context["prompt_ids"].shape[1])
        # Transfer/int-list/Unicode reply/binding+trace aliases, never a future
        # serialization allowance. Inherited root remapping coexists with the
        # child result until the real root publication completes.
        self.bytes = 524288 + tokens * (384 if inherited_finish is not None else 192)
        self.lease, self.allocated, self.local_result, self.result = None, False, None, None
        self.pressure, self.active, self.borrows, self.yielded = False, True, 0, False
        _PERMITS.add(self)
        self.require()

    def require(self):
        if (self not in _PERMITS or not self.active or threading.get_ident() != self.thread
                or self.root.resource_policy is not self.policy
                or self.brain.resource_policy is not self.signature[3]
                or _context_signature(self.brain, self.context) != self.signature):
            raise ValueError("chat output materialization changed its actual generated/context/policy source")
        if self.scope is not None: self.scope.require()
        if self.finalization_cursor is not None:
            from .execution_checkpoint import ordinary_completion_owner
            completion = ordinary_completion_owner(self.finalization_cursor)
            if completion is not None: completion.require_completion_custody(self.scope, self)
            else: self.finalization_cursor.require(self.brain, self.context)

    def admit(self):
        self.require()
        if self.lease is None:
            from .offload import NeuralStateResourcePause
            try:
                guard = self.finalization_cursor.admission_guard() if self.finalization_cursor is not None else nullcontext()
                with guard:
                    self.lease = self.policy.reserve_ram(self.bytes, "ordinary full-output predecode materialization")
                    self.require()
            except NeuralStateResourcePause as cause:
                self.require()  # Source drift is not a preserved-pressure receipt.
                self.pressure = True
                if self.scope is not None: self.scope.retain(self)
                else: self.root.__dict__[_FINALIZATION_SLOT] = self
                if self.finalization_cursor is not None: self.finalization_cursor.require_prepared_source_integrity()
                raise ChatOutputMaterializationPending(self, cause) from cause
            self.require()
        self.pressure = False
        if self.scope is not None: self.scope.pressure = False

    def materialized(self, result):
        self.require()
        if self.lease is None or type(result) is not dict or self.yielded:
            raise ValueError("chat output allocation acknowledgement has no actual admitted result")
        if self.inherited_finish is not None and result.get("brainId") == self.brain.brain_id:
            self.local_result = result
            return  # Root adoption/copies still need this pending allowance.
        if result.get("brainId") != self.root.brain_id or result.get("turnCommitted") is not True:
            raise ValueError("chat output has not materialized its actual root committed result")
        from .execution_checkpoint import ordinary_completion_owner
        completion = ordinary_completion_owner(self.finalization_cursor)
        if completion is not None:
            completion._require_selected_completion()
            if completion.require_completion_result() is not result:
                raise ValueError("ordinary output allocation changed its original learned result")
        if self.inherited_finish is not None:
            from .ultra_connected_execution import UltraInheritedExecutionSession
            if type(self.inherited_finish) is UltraInheritedExecutionSession and not self.inherited_finish._committed:
                raise ValueError("local inherited participant completion is not a root publication")
            if type(self.inherited_finish) is not UltraInheritedExecutionSession and not getattr(self.inherited_finish, "_chat_finalization_root_committed", False):
                raise ValueError("inherited root result allocation has no completed root fate")
        if self.result is not None and self.result is not result:
            raise ValueError("chat output cannot replace its original materialized result")
        self.result = result
        if not self.allocated:
            self.lease.mark_allocated(self.bytes); self.allocated = True
        if self.scope is not None:
            self.scope.result = result
            if self.scope.root.__dict__.get(_FINALIZATION_SLOT) is self: self.scope.root.__dict__.pop(_FINALIZATION_SLOT)
        elif self.root.__dict__.get(_FINALIZATION_SLOT) is self:
            self.root.__dict__.pop(_FINALIZATION_SLOT)

    def uncommitted_yield(self, result):
        self.require()
        if (self.lease is None or type(result) is not dict or result.get("turnCommitted") is not False
                or result.get("zeroTokenYield") is not True or result.get("text") != "" or result.get("response") != ""
                or result.get("actions") != [] or type(result.get("steered")) is not bool or type(result.get("nativeStopped")) is not bool
                or result.get("steered") == result.get("nativeStopped")
                or result.get("brainId") not in {self.brain.brain_id, self.root.brain_id}
                or result.get("inputSha256") != self.context["input_sha256"] or self.result is not None):
            raise ValueError("chat output yield is not its exact uncommitted zero-text Steer/Stop fate")
        # The actual token transfer/decode and small yield record exist; no
        # canonical result/body or future copy allowance is inferred from it.
        if not self.allocated:
            self.lease.mark_allocated(self.bytes); self.allocated = True
        self.yielded, self.pressure = True, False
        if self.scope is not None: self.scope.pressure = False
        if self.root.__dict__.get(_FINALIZATION_SLOT) is self: self.root.__dict__.pop(_FINALIZATION_SLOT)


@contextmanager
def chat_output_materialization(brain, context, *, inherited_finish=None, finalization_cursor=None):
    require_no_pending_chat_output_checkpoint(brain)
    scope = brain.__dict__.get(_REQUEST_SLOT)
    if scope is not None and (type(scope) is not ChatOutputRequest or scope not in _SCOPES):
        raise ValueError("chat finalization has a forged request scope")
    if inherited_finish is None and scope is not None: inherited_finish = scope.execution_session
    retained = scope.permit if scope is not None else (
        brain.__dict__.get(_MATERIALIZATION_SLOT) or brain.__dict__.get(_FINALIZATION_SLOT))
    if retained is None and inherited_finish is not None:
        retained = inherited_finish.root.__dict__.get(_MATERIALIZATION_SLOT) or inherited_finish.root.__dict__.get(_FINALIZATION_SLOT)
    if (inherited_finish is None and type(retained) is ChatOutputMaterializationPermit and retained in _PERMITS
            and retained.brain is brain and retained.context is context):
        inherited_finish = retained.inherited_finish
    if retained is not None:
        if (type(retained) is not ChatOutputMaterializationPermit or retained not in _PERMITS
                or retained.brain is not brain or retained.context is not context or retained.inherited_finish is not inherited_finish
                or finalization_cursor is not None and retained.finalization_cursor is not finalization_cursor):
            raise ValueError("another original finisher owns the retained chat context")
        permit = retained
    else:
        permit = ChatOutputMaterializationPermit(_KEY, brain, context, scope=scope,
            inherited_finish=inherited_finish, finalization_cursor=finalization_cursor)
        if scope is not None: scope.permit = permit
    for owner in (permit.brain, permit.root):
        current = owner.__dict__.get(_MATERIALIZATION_SLOT)
        if current is not None and current is not permit:
            raise ValueError("another actual output materialization owns this root/child")
    for owner in (permit.brain, permit.root): owner.__dict__[_MATERIALIZATION_SLOT] = permit
    entered = False
    try:
        permit.admit(); permit.borrows += 1; entered = True
        yield permit
    except BaseException as error:
        from .execution_checkpoint import ordinary_completion_pending
        completion_pending = ordinary_completion_pending(scope, error)
        if completion_pending is not None:
            if completion_pending is error: raise
            raise completion_pending from error
        from .root_result_handoff import root_result_handoff_pending
        root_pending = root_result_handoff_pending(scope, error)
        if root_pending is not None:
            if root_pending is error: raise
            raise root_pending from error
        if not isinstance(error, ChatOutputMaterializationPending) and permit.lease is not None and not permit.allocated:
            if scope is not None: scope.retirement_required = True
            pending = permit.root.__dict__.setdefault("_chat_output_materialization_retirements", [])
            if not any(owner is permit for owner in pending): pending.append(permit)
            error.retirement_owner = scope or permit
        raise
    finally:
        if entered: permit.borrows -= 1
        if not permit.borrows and not permit.pressure and (permit.allocated or permit.lease is None):
            for owner in (permit.brain, permit.root):
                if owner.__dict__.get(_MATERIALIZATION_SLOT) is permit: owner.__dict__.pop(_MATERIALIZATION_SLOT)
        # Allocated escrow is retired only by a later verified RSS sample,
        # never merely because this return/context manager has unwound.


class ChatBranchOutputMaterializationPermit:
    """Transient candidate text, not a root result/delivery capability."""
    def __init__(self, key, brain, session, prompt_length):
        from .cooperative_generation import CooperativeNativeGeneration
        from .generation_invocation import GenerationInvocation
        if (key is not _KEY or type(session) is not CooperativeNativeGeneration or session.decoder is not brain.decoder
                or not session.done or type(session.closed) is not bool or type(session.result) is not tuple or len(session.result) != 2
                or type(session.invocation) is not GenerationInvocation
                or session.invocation.owners.get(id(brain.decoder)) is not brain.decoder
                or type(prompt_length) is not int or prompt_length != int(session.input_ids.shape[1])):
            raise ValueError("branch output requires its actual completed cooperative session")
        self.brain, self.session, self.generated = brain, session, session.result[0]
        self.invocation, self.original_result, self.closed = session.invocation, session.result, session.closed
        self.input_signature = _generated_signature(session.input_ids)
        self.signature, self.prompt_length = _generated_signature(self.generated), prompt_length
        if prompt_length > int(self.generated.shape[1]): raise ValueError("branch output has another original prompt frontier")
        self.policy, self.thread = brain.resource_policy, threading.get_ident()
        self.bytes, self.lease, self.allocated = 262144 + (int(self.generated.shape[1]) - prompt_length) * 128, None, False
        self.result = None

    def require(self):
        if (threading.get_ident() != self.thread or self.brain.resource_policy is not self.policy
                or self.session.decoder is not self.brain.decoder or self.session.closed is not self.closed or not self.session.done
                or self.session.invocation is not self.invocation or self.invocation.owners.get(id(self.brain.decoder)) is not self.brain.decoder
                or self.session.result is not self.original_result or _generated_signature(self.session.input_ids) != self.input_signature
                or self.session.result[0] is not self.generated or _generated_signature(self.generated) != self.signature):
            raise ValueError("branch output changed its actual completed generation/policy source")

    def admit(self):
        self.require()
        # Keep the native quota error. The scheduler's exact finish-only
        # pressure handler freezes the SAME done sessions and invocation.
        from .chat_finalization import _ReadOnlyOriginals
        with _ReadOnlyOriginals((self.generated, self.session.input_ids)):
            self.lease = self.policy.reserve_ram(self.bytes, "Best Pick full candidate output materialization")
            self.require()

    def materialized(self, result):
        self.require()
        if (self.lease is None or type(result) is not dict or result.get("tensor") is not self.generated
                or type(result.get("text")) is not str or self.result is not None and self.result is not result):
            raise ValueError("branch output acknowledgement has another actual admitted result")
        self.result = result
        if not self.allocated:
            self.lease.mark_allocated(self.bytes); self.allocated = True


@contextmanager
def chat_branch_output_materialization(brain, session, *, prompt_length):
    permit = ChatBranchOutputMaterializationPermit(_KEY, brain, session, prompt_length)
    try:
        permit.admit()
        yield permit
    finally:
        if permit.lease is not None and not permit.allocated:
            # This helper performs no neural mutation. On failed materialization
            # its transient values unwind to the scheduler, which retains the
            # original done Tensor/invocation via its existing pause owner.
            permit.lease.release()


def require_no_pending_chat_output(brain):
    require_no_pending_chat_output_checkpoint(brain)
    delivery = brain.__dict__.get(_DELIVERY_SLOT)
    if delivery is not None:
        if delivery not in _CUSTODIANS or delivery.brain is not brain:
            raise ValueError("chat delivery slot has no actual issued result owner")
        delivery.require()
        raise delivery.pending(RuntimeError("receive the original result before another mutation"))
    permit = brain.__dict__.get(_FINALIZATION_SLOT)
    if permit is not None:
        if type(permit) is not ChatOutputMaterializationPermit or permit not in _PERMITS or permit.root is not brain:
            raise ValueError("chat finalization slot has no actual issued owner")
        permit.require()
        raise ChatOutputMaterializationPending(permit, RuntimeError("finish the original retained turn before another mutation"))
    scope = brain.__dict__.get(_REQUEST_SLOT)
    if scope is not None:
        if type(scope) is not ChatOutputRequest or scope not in _SCOPES or scope.root is not brain:
            raise ValueError("chat result slot has no actual issued owner")
        scope.require()
        raise ChatOutputSourcePending(scope, RuntimeError("settle the exact original request/result before another mutation"))


def _json_profile(value):
    """Bounded scratch, no stringify/clone and no caller-provided byte grant."""
    digest, active, size = hashlib.sha256(), set(), 1048576
    stack = [(iter((value,)), None)]
    while stack:
        iterator, container = stack[-1]
        try: item = next(iterator)
        except StopIteration:
            stack.pop()
            if container is not None: active.remove(id(container)); digest.update(b";")
            continue
        kind = type(item)
        if kind is str:
            digest.update(("s%d:" % len(item)).encode("ascii"))
            # Worst JSON escaping is six ASCII bytes per source codepoint;
            # include simultaneous Unicode, original/body bytes and append.
            size += 256 + len(item) * 96
            for offset in range(0, len(item), 4096): digest.update(item[offset:offset + 4096].encode("utf8"))
            digest.update(b"\0")
        elif kind in (dict, list, tuple):
            if id(item) in active: raise ValueError("chat result contains a cyclic non-JSON source")
            active.add(id(item)); digest.update(("c%d:%d:" % (id(item), len(item))).encode("ascii")); size += 512 + len(item) * 128
            if kind is dict:
                if any(type(key) is not str for key in item): raise ValueError("chat result has a non-string JSON key")
                def members(source):
                    for key, child in source.items(): yield key; yield child
                children = members(item)
            else: children = iter(item)
            stack.append((children, item))
        elif item is None or kind is bool:
            digest.update(b"n" if item is None else b"t" if item else b"f"); size += 32
        elif kind is int:
            if item.bit_length() > 64: raise ValueError("chat result integer is outside its native scalar protocol")
            digest.update(("i%d;" % item).encode("ascii")); size += 256
        elif kind is float and math.isfinite(item):
            digest.update(("f%s;" % item.hex()).encode("ascii")); size += 256
        else: raise ValueError("chat result contains a non-native or non-finite JSON value")
    return digest.digest(), size


def _file_identity(value):
    if stat.S_ISDIR(value.st_mode):
        # Child-entry churn (including quota journals) is not directory source
        # content. Keep the actual directory/permissions pinned, while named
        # content files below retain their full mutation-sensitive identity.
        return (value.st_dev, value.st_ino, value.st_mode)
    return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns, value.st_mode)


def _delivery_target(value, *, format="omni-chat-result-delivery"):
    fields = {"format", "version", "brainId", "originalRequestId", "originalMethod", "turnId", "inputSha256",
        "executionId", "turnReceiptSha256", "parentSha256", "resultSha256"}
    if (type(value) is not dict or set(value) != fields or value.get("format") != format
            or type(value.get("version")) is not int or value["version"] != 1
            or value["originalMethod"] not in {"chat", "resume_chat", "resume_inherited_chat"}
            or any(type(value[key]) is not str or not _ID.fullmatch(value[key]) for key in ("brainId", "originalRequestId", "turnId"))
            or any(type(value[key]) is not str or not _SHA.fullmatch(value[key]) for key in ("inputSha256", "turnReceiptSha256", "parentSha256", "resultSha256"))
            or not (value["executionId"] is None or type(value["executionId"]) is str and _ID.fullmatch(value["executionId"]))
            or (value["originalMethod"] == "resume_inherited_chat") != (value["executionId"] is not None)):
        raise ValueError("chat result delivery changed its original request/turn/root identity")
    return value


class ChatOutputDeliveryPending(RuntimeError):
    def __init__(self, owner, cause):
        if type(owner) is not ChatOutputCustodian or owner not in _CUSTODIANS or owner.target is None:
            raise ValueError("chat output pending target has no actual sealed result owner")
        self.retirement_owner, self.committed = owner, True
        self.data = {"chatOutputDeliveryPending": True, "recoverable": True, "sourcePreserved": True,
            "committed": True, "neuralWorkRepeated": False, "delivery": dict(owner.target)}
        super().__init__("committed chat result retains its original delivery: " + type(cause).__name__ + ": " + str(cause)[:256])


class _ConnectedMiniSelectedOutput:
    """A new delivery of an existing selected result; no live cursor or effects."""

    def __init__(self, key, scope, result):
        from .mini_connected_application_state import mini_connected_completed_turn_rows

        require_chat_output_request(scope)
        mount = getattr(scope.brain, "_mini_connected_mount", None)
        if (key is not _KEY or mount is None or scope.execution_id is not None or scope.permit is not None
                or scope.root is not scope.brain or scope.result is not None or type(result) is not dict
                or result.get("brainId") != scope.brain_id or result.get("turnCommitted") is not True
                or result.get("idempotentCompletion") is not True or result.get("actions") != []):
            raise ValueError("Connected Mini output retry needs its original selected receipt")
        receipt = result.get("turnReceipt")
        if (type(receipt) is not dict or receipt.get("turnId") != scope.turn_id
                or receipt.get("inputSha256") != scope.input_sha256):
            raise ValueError("Connected Mini output retry changed its exact observed input identity")
        expected = mini_connected_completed_turn_rows(scope.brain, receipt)
        if tuple(result.get(name) for name in ("humanMessage", "message", "trace")) != expected:
            raise ValueError("Connected Mini output retry changed its original selected native payload")
        self.scope, self.result = scope, result
        self.finalization_cursor = self.lease = None
        self.active, self.allocated, self.yielded = True, True, False
        _PERMITS.add(self)
        scope.permit, scope.result = self, result


def retain_connected_mini_selected_output(scope, result):
    return _ConnectedMiniSelectedOutput(_KEY, scope, result)


class ChatOutputCustodian:
    """Actual root result/body, retained until Main's durable host receipt."""
    def __init__(self, key, scope, result):
        require_chat_output_request(scope)
        if (key is not _KEY or type(scope.permit) not in (ChatOutputMaterializationPermit, _ConnectedMiniSelectedOutput)
                or scope.permit not in _PERMITS
                or not scope.permit.allocated or scope.permit.result is not result or scope.result is not result
                or type(result) is not dict or result.get("brainId") != scope.brain_id or result.get("turnCommitted") is not True
                or scope.custodian is not None or "chatDelivery" in result or scope.engine_path is None):
            raise ValueError("chat body requires the actual admitted root committed result")
        path = Path(scope.engine_path)
        if not path.is_absolute() or path.resolve(strict=True) != path:
            raise ValueError("chat output source must be the exact real loaded engine path")
        self.scope, self.brain, self.worker, self.policy, self.result = scope, scope.root, scope.worker, scope.policy, result
        self.thread, self.brain_id, self.engine_path = scope.thread, scope.brain_id, path
        self.active, self.borrows, self.handles, self.leases = True, 0, {}, []
        self.database = None
        self.target = self.body = self._body = self._target_bytes = self.body_raw_sha256 = None
        self.body_lease = self.scratch_lease = self.parent_lease = None
        self.body_allocated = self.prepared = False
        self.wire_requests, self.retry = {}, None
        _CUSTODIANS.add(self); scope.custodian = self

    def require(self):
        self.scope.require()
        if (self not in _CUSTODIANS or not self.active or threading.get_ident() != self.thread
                or self.scope.custodian is not self or self.scope.result is not self.result
                or self.brain.resource_policy is not self.policy or self.brain.brain_id != self.brain_id):
            raise ValueError("chat result lost its actual original custody")
        if self.target is not None and (self.brain.__dict__.get(_DELIVERY_SLOT) is not self
                or self.body is not self._body or _canonical(self.target) != self._target_bytes):
            raise ValueError("chat result changed its actual immutable body/target")

    def _open(self, path, directory=False):
        self.require()
        if path in self.handles: return self.handles[path][0]
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | (getattr(os, "O_DIRECTORY", 0) if directory else 0))
        # Immediate custody, including first-stat/constructor faults.
        self.handles[path] = descriptor, None
        info = os.fstat(descriptor)
        if not (stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode)):
            raise ValueError("chat output selected source is not a native directory/file")
        self.handles[path] = descriptor, _file_identity(info)
        return descriptor

    def _require_files(self):
        self.require()
        for path, (descriptor, identity) in self.handles.items():
            if identity is None or _file_identity(os.fstat(descriptor)) != identity or _file_identity(os.stat(path, follow_symlinks=False)) != identity:
                raise ValueError("chat output selected parent/native ledger changed")

    def _reserve(self, size, purpose):
        self.require()
        lease = self.policy.reserve_ram(size, purpose)
        self.leases.append(lease)  # Retain before any following source check.
        self.require(); return lease

    def _read(self, path, count):
        descriptor = self._open(path)
        raw = bytearray(count)
        for offset in range(0, count, 32768):
            self._require_files()
            part = os.pread(descriptor, min(32768, count - offset), offset)
            if len(part) != min(32768, count - offset): raise ValueError("chat parent ended before its actual selected stat size")
            raw[offset:offset + len(part)] = part
        self._require_files(); return raw

    def _root_proof(self):
        self._open(self.engine_path.parent, True); self._open(self.engine_path, True)
        parent_path, ledger_path = self.engine_path / "brain.json", self.engine_path / "conversation.sqlite3"
        descriptor = self._open(parent_path)
        count = os.fstat(descriptor).st_size
        if self.parent_lease is None: self.parent_lease = self._reserve(1048576 + count * 48, "ordinary committed output selected-parent proof")
        self._require_files()
        raw = self._read(parent_path, count)
        def unique(pairs):
            output = {}
            for key, value in pairs:
                if key in output: raise ValueError("chat selected parent repeats a JSON field")
                output[key] = value
            return output
        metadata = json.loads(raw, object_pairs_hook=unique)
        if type(metadata) is not dict or metadata.get("brain_id") != self.brain_id or _canonical(metadata) != raw:
            raise ValueError("chat selected root parent is not the actual canonical commit")
        mount = getattr(self.brain, "_mini_connected_mount", None)
        if mount is not None:
            from .mini_connected_application_state import mini_connected_completed_turn_rows, validate_application_state
            from .mini_creation_origin import _owned_file

            root_sha = hashlib.sha256(raw).hexdigest()
            receipt = self.result.get("turnReceipt")
            if (self.scope.execution_id is not None or root_sha != mount.root_sha256 or metadata != mount.checkpoint.selected_root
                    or type(receipt) is not dict or receipt.get("turnId") != self.scope.turn_id
                    or receipt.get("inputSha256") != self.scope.input_sha256):
                raise ValueError("Connected Mini output lost its exact selected turn scope")
            image = validate_application_state(metadata.get("applicationState"))["conversation"]
            self._open(_owned_file(self.engine_path, image["path"]))
            human, message, trace = mini_connected_completed_turn_rows(self.brain, receipt)
            if (tuple(self.result.get(key) for key in ("humanMessage", "message", "trace")) != (human, message, trace)
                    or any(self.result.get(key) != message.get("content") for key in ("text", "response", "content"))):
                raise ValueError("Connected Mini result differs from the selected native conversation")
            self._require_files()
            return root_sha, hashlib.sha256(_canonical(receipt)).hexdigest()
        self._open(ledger_path)
        receipts = [item for item in metadata.get("completed_chat_turns", []) if type(item) is dict
            and item.get("turnId") == self.scope.turn_id and item.get("inputSha256") == self.scope.input_sha256]
        receipt = self.result.get("turnReceipt")
        if (len(receipts) != 1 or type(receipt) is not dict or receipts[0] != receipt or receipt.get("format") != "omni-completed-chat-turn"
                or receipt.get("formatVersion") != 1 or type(receipt.get("inferenceCount")) is not int or receipt["inferenceCount"] < 1
                or type(receipt.get("parameterChecksumAfter")) is not str or not _SHA.fullmatch(receipt["parameterChecksumAfter"])):
            raise ValueError("chat output has no actual selected root completion receipt")
        if self.scope.execution_id is not None:
            entries = metadata.get("connected_executions", {}).get("entries", [])
            selected = [entry for entry in entries if type(entry) is dict and entry.get("id") == self.scope.execution_id]
            completion = selected[0].get("completion", {}) if len(selected) == 1 else {}
            if (len(selected) != 1 or selected[0].get("status") != "complete" or selected[0].get("rootTurnId") != self.scope.turn_id
                    or selected[0].get("rootHumanMessageId") != receipt.get("humanMessageId")
                    or completion.get("turnId") != self.scope.turn_id or type(completion.get("resultPath")) is not str
                    or type(completion.get("sha256")) is not str or not _SHA.fullmatch(completion["sha256"])):
                raise ValueError("inherited participant save is not the selected root Complete fate")
            path = self.engine_path.parent / completion["resultPath"]
            if Path(completion["resultPath"]).is_absolute() or path.resolve(strict=True) != path or not path.is_relative_to(self.engine_path.parent):
                raise ValueError("inherited root completion escaped its actual source")
            fd = self._open(path); checksum = hashlib.sha256()
            for offset in range(0, os.fstat(fd).st_size, 32768):
                self._require_files(); checksum.update(os.pread(fd, 32768, offset))
            if checksum.hexdigest() != completion["sha256"]: raise ValueError("inherited root completion checksum changed")
        if self.database is None:
            self.database = sqlite3.connect(ledger_path.as_uri() + "?mode=ro", uri=True)
            self.database.execute("PRAGMA query_only=ON"); self.database.execute("PRAGMA cache_size=-256"); self.database.execute("BEGIN")
        database = self.database
        for key, expected in (("brain_id", self.brain_id), ("format", "omni-neural-conversation-ledger")):
            if database.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone() != (expected,):
                raise ValueError("chat result has another actual native ledger owner")
        bindings = {}
        for field, kind, receipt_field in (("humanMessage", "message", "humanMessageId"), ("message", "message", "brainMessageId"), ("trace", "trace", "traceId")):
            identifier = _identifier(receipt[receipt_field]); value = self.result.get(field)
            row = database.execute("SELECT sequence,LENGTH(CAST(payload_sha256 AS BLOB)) FROM entries WHERE entry_key=? AND kind=?", (kind + ":" + identifier, kind)).fetchone()
            if row is None or row[1] != 64: raise ValueError("chat receipt references no exact native ledger row")
            payload = database.execute("SELECT payload_sha256 FROM entries WHERE sequence=?", (row[0],)).fetchone()[0]
            if type(value) is not dict or value.get("id") != identifier or hashlib.sha256(_canonical(value)).hexdigest() != payload:
                raise ValueError("chat result differs from its committed native payload")
            bindings[row[0]] = kind + ":" + identifier, payload
        conversation = metadata.get("conversation", {})
        sequence, expected = conversation.get("headSequence"), conversation.get("headSha256")
        if type(sequence) is not int or sequence < max(bindings) or type(expected) is not str or not _SHA.fullmatch(expected):
            raise ValueError("chat selected parent has no actual native ledger head")
        if database.execute("SELECT sequence,row_sha256 FROM entries ORDER BY sequence DESC LIMIT 1").fetchone() != (sequence, expected):
            raise ValueError("chat parent and actual native ledger heads differ")
        for index in range(sequence, min(bindings) - 1, -1):
            self._require_files()
            sizes = database.execute("SELECT LENGTH(CAST(entry_key AS BLOB)),LENGTH(CAST(kind AS BLOB)),LENGTH(CAST(created_at AS BLOB)),LENGTH(CAST(payload_sha256 AS BLOB)),LENGTH(CAST(previous_sha256 AS BLOB)),LENGTH(CAST(row_sha256 AS BLOB)) FROM entries WHERE sequence=?", (index,)).fetchone()
            if sizes is None or not 1 <= sizes[0] <= 2048 or not 1 <= sizes[1] <= 16 or not 1 <= sizes[2] <= 128 or sizes[3:] != (64, 64, 64):
                raise ValueError("chat native ledger header exceeds its bounded scalar proof")
            row = database.execute("SELECT entry_key,kind,created_at,attention_epoch,payload_sha256,previous_sha256,row_sha256 FROM entries WHERE sequence=?", (index,)).fetchone()
            key, kind, created, epoch, payload, previous, actual = row
            header = {"sequence": index, "entryKey": key, "kind": kind, "createdAt": created, "attentionEpoch": epoch,
                "payloadSha256": payload, "previousSha256": previous}
            if actual != expected or hashlib.sha256(_canonical(header)).hexdigest() != expected or index in bindings and bindings[index] != (key, payload):
                raise ValueError("chat native payload is not anchored to the actual selected root")
            expected = previous
        message, human, trace = self.result["message"], self.result["humanMessage"], self.result["trace"]
        from .native_audio_chat import observed_input_sha256
        human_turn = self.scope.turn_id
        if self.scope.execution_id is not None:
            alias = self.result.get("inheritedInputAlias")
            if (type(alias) is not dict or set(alias) != {"humanMessageId", "originalTurnId", "attentionEpoch", "inputSha256"}
                    or alias["humanMessageId"] != receipt["humanMessageId"] or alias["humanMessageId"] != human.get("id")
                    or type(alias["originalTurnId"]) is not str or not _ID.fullmatch(alias["originalTurnId"])
                    or alias["originalTurnId"] != human.get("turn_id") or type(alias["attentionEpoch"]) is not int
                    or alias["attentionEpoch"] < 0 or alias["attentionEpoch"] != human.get("attention_epoch", human.get("attentionEpoch", 0))
                    or alias["inputSha256"] != self.scope.input_sha256 or self.result.get("executionId") != self.scope.execution_id
                    or self.result.get("turnId") != self.scope.turn_id):
                raise ValueError("inherited output changed its actual authenticated historical human alias")
            human_turn = alias["originalTurnId"]
        if (human.get("turn_id") != human_turn or message.get("turn_id") != self.scope.turn_id or trace.get("turn_id") != self.scope.turn_id
                or observed_input_sha256(human) != self.scope.input_sha256 or trace.get("input_sha256") != self.scope.input_sha256
                or trace.get("parameter_checksum_after") != receipt["parameterChecksumAfter"]
                or any(self.result.get(key) != message.get("content") for key in ("text", "response", "content"))):
            raise ValueError("chat result aliases/input/trace differ from the actual root completion")
        self._require_files()
        return hashlib.sha256(raw).hexdigest(), hashlib.sha256(_canonical(receipt)).hexdigest()

    def seal(self):
        self.require()
        if self.target is not None: return self
        if self.scratch_lease is None: self.scratch_lease = self._reserve(262144, "ordinary committed output bounded profile scratch")
        signature, forecast = _json_profile(self.result)
        if self.body_lease is None: self.body_lease = self._reserve(forecast, "ordinary committed output immutable full result")
        if _json_profile(self.result) != (signature, forecast): raise ValueError("chat result source changed during actual output admission")
        parent_sha, receipt_sha = self._root_proof()
        if _json_profile(self.result) != (signature, forecast): raise ValueError("chat result changed during its selected root proof")
        text = json.dumps(self.result, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        raw = text.encode("utf8")
        target = {"format": "omni-chat-result-delivery", "version": 1, "brainId": self.brain_id,
            "originalRequestId": self.scope.request_id, "originalMethod": self.scope.method,
            "turnId": self.scope.turn_id, "inputSha256": self.scope.input_sha256, "executionId": self.scope.execution_id,
            "turnReceiptSha256": receipt_sha, "parentSha256": parent_sha, "resultSha256": hashlib.sha256(raw).hexdigest()}
        _delivery_target(target)
        body = raw[:-1] + b',"chatDelivery":' + _canonical(target) + b"}"
        if _json_profile(self.result) != (signature, forecast): raise ValueError("chat result changed while materializing its immutable body")
        self._require_files()
        # These actual copies now exist, not an allowance for a future _send.
        observed = sys.getsizeof(text) + sys.getsizeof(raw) + sys.getsizeof(body)
        if observed > forecast: raise ValueError("chat immutable body exceeded its actual structural copy forecast")
        self.body_lease.mark_allocated(observed)
        self.body_allocated = True
        self.body = self._body = body; self.body_raw_sha256 = hashlib.sha256(body).hexdigest()
        self.target, self._target_bytes = target, _canonical(target)
        self.result["chatDelivery"] = dict(target)
        self.brain.__dict__[_DELIVERY_SLOT] = self
        self.wire_requests[self.scope.transport_request_id] = self.result
        _RESULTS[id(self.result)] = self
        self.prepare()
        return self

    def prepare(self):
        self.require()
        if self.target is None: raise ValueError("chat wire cannot borrow an unsealed result")
        cursor = self.scope.permit.finalization_cursor
        if cursor is not None: cursor.close()
        if self.scope.source_reader is not None:
            self.scope.source_reader.close(); self.scope.source_reader = None
        self.prepared = True

    def pending(self, cause):
        self.require()
        return ChatOutputDeliveryPending(self, cause) if self.target is not None else ChatOutputSourcePending(self.scope, cause)

    def retire(self):
        self.require()
        if self.borrows: raise ValueError("chat receipt cannot retire a still-borrowed result wire")
        self.prepare()
        from .chat_output_wire import retry_chat_output_wire_cleanup
        with _borrow_source(self, self.scope.request_id) as source: retry_chat_output_wire_cleanup(source)
        if self.database is not None: self.database.close(); self.database = None
        for path in tuple(self.handles):
            descriptor, _identity = self.handles[path]
            os.close(descriptor); del self.handles[path]
        # Drop all future body/result producers before releasing the actual
        # allocations. A wire flush alone never reaches this method.
        _RESULTS.pop(id(self.result), None)
        if self.retry is not None: _RESULTS.pop(id(self.retry), None)
        self.body = self._body = None
        while self.leases:
            self.leases[0].release(); self.leases.pop(0)
        self.brain.__dict__[_LAST_RECEIPT] = dict(self.target)
        from .chat_output_ram import retire_chat_output_ram_origin
        retire_chat_output_ram_origin(self.scope)
        self.brain.__dict__.pop(_DELIVERY_SLOT, None)
        self.scope.custodian = self.scope.result = None
        self.scope.pressure = self.scope.retirement_required = False
        self.scope.permit.active = False
        self.scope.permit = None
        self.result = self.retry = None
        # The real host receipt has ended the historical result owner. Its
        # inherited session may correctly have closed after root commit, so
        # do not pretend this is an uncommitted scope.leave()/new admission.
        for brain in (self.scope.root, self.scope.brain):
            if brain.__dict__.get(_REQUEST_SLOT) is self.scope: brain.__dict__.pop(_REQUEST_SLOT)
        self.scope.active = self.active = False


def issue_chat_output_result(scope, result):
    require_chat_output_request(scope)
    owner = scope.custodian
    if owner is None: owner = ChatOutputCustodian(_KEY, scope, result)
    if type(owner) is not ChatOutputCustodian or owner not in _CUSTODIANS or owner.result is not result:
        raise ValueError("another actual result owns this chat output invocation")
    try: return owner.seal()
    except ValueError as error:
        if owner.target is not None: raise owner.pending(error) from error
        # A corrupted/replaced committed source is not quota refusal and must
        # not advertise an automatic source-preserved finalization retry.
        scope.retirement_required = True; error.retirement_owner = owner
        raise
    except BaseException as error: raise owner.pending(error) from error


class ChatOutputWireSource:
    def __init__(self, key, owner, request_id):
        if key is not _KEY or type(owner) is not ChatOutputCustodian or owner not in _CUSTODIANS:
            raise ValueError("chat wire has no actual privately issued result source")
        owner.require()
        if owner.target is None: raise ValueError("chat wire has no actually materialized digest/body")
        self.owner, self.request_id, self.active = owner, _identifier(request_id), True
        self.worker, self.brain, self.policy = owner.worker, owner.brain, owner.policy
        self.body, self.body_raw_sha256, self.target = owner.body, owner.body_raw_sha256, owner.target
        _WIRE_SOURCES.add(self)

    def require(self):
        if self not in _WIRE_SOURCES or not self.active: raise ValueError("chat wire borrow has expired")
        self.owner.require(); self.require_control(self.worker)

    def require_control(self, worker):
        owner = self.owner
        if (self not in _WIRE_SOURCES or not self.active or owner not in _CUSTODIANS or not owner.active
                or owner.worker is not worker or worker.worker_role != "neural" or worker.brains.get(owner.brain_id) is not owner.brain
                or owner.scope.custodian is not owner or owner.brain.__dict__.get(_DELIVERY_SLOT) is not owner
                or owner.brain.resource_policy is not self.policy or owner.body is not self.body or owner.body is not owner._body
                or owner.body_raw_sha256 != self.body_raw_sha256 or owner.target is not self.target):
            raise ValueError("chat wire control changed its actual waiting Worker/result owner")

    def same_owner(self, other):
        self.require()
        return type(other) is ChatOutputWireSource and other in _WIRE_SOURCES and other.owner is self.owner

    def prepare_wire(self):
        self.require(); self.owner.prepare()
        from .chat_output_wire import retry_chat_output_wire_cleanup
        retry_chat_output_wire_cleanup(self)

    def pending(self, cause): return self.owner.pending(cause)


@contextmanager
def _borrow_source(owner, request_id):
    source = ChatOutputWireSource(_KEY, owner, request_id)
    owner.borrows += 1
    try: yield source
    finally: source.active = False; owner.borrows -= 1


@contextmanager
def chat_output_wire_source(message):
    result = message.get("result") if type(message) is dict else None
    owner = _RESULTS.get(id(result))
    if owner is None:
        yield None; return
    if type(owner) is not ChatOutputCustodian or owner not in _CUSTODIANS:
        raise ValueError("chat wire result lookup has no actual issued custodian")
    owner.require()
    request_id = message.get("id")
    if owner.wire_requests.get(request_id) is not result:
        raise ValueError("chat wire cannot relabel an original result as another RPC")
    with _borrow_source(owner, request_id) as source: yield source


def _selected_delivery(brain, params, format):
    if type(params) is not dict or "storagePath" not in params: raise ValueError("chat result request has no actual loaded path")
    target = _delivery_target({key: value for key, value in params.items() if key != "storagePath"}, format=format)
    if (target["brainId"] != brain.brain_id or type(params["storagePath"]) is not str
            or not Path(params["storagePath"]).is_absolute() or Path(params["storagePath"]) != Path(brain.engine_path).parent):
        raise ValueError("chat result request changed its exact loaded source")
    return {**target, "format": "omni-chat-result-delivery"}


def retry_chat_output(brain, params, request_id):
    target = _selected_delivery(brain, params, "omni-chat-result-delivery")
    owner = brain.__dict__.get(_DELIVERY_SLOT)
    if type(owner) is not ChatOutputCustodian or owner not in _CUSTODIANS: raise ValueError("chat result retry has no original retained body")
    owner.require()
    if owner.target != target: raise ValueError("chat result retry selected another original result")
    try: owner.prepare()
    except BaseException as error: raise owner.pending(error) from error
    if owner.retry is not None: _RESULTS.pop(id(owner.retry), None)
    result = {**owner.target, "format": "omni-chat-result-delivery-ack", "result": owner.result}
    owner.retry = result; owner.wire_requests = {_identifier(request_id): result}
    _RESULTS[id(result)] = owner
    return result


def acknowledge_chat_output(brain, params):
    target = _selected_delivery(brain, params, "omni-chat-result-delivery-receipt")
    owner = brain.__dict__.get(_DELIVERY_SLOT)
    if owner is None:
        if brain.__dict__.get(_LAST_RECEIPT) != target: raise ValueError("chat receipt has no exact original retired target")
    else:
        if type(owner) is not ChatOutputCustodian or owner not in _CUSTODIANS: raise ValueError("chat receipt has no actual issued owner")
        owner.require()
        if owner.target != target: raise ValueError("chat receipt acknowledges another original result")
        try: owner.retire()
        except BaseException as error: raise owner.pending(error) from error
    return {**target, "format": "omni-chat-result-delivery-receipt-ack", "retired": True}


def resume_chat_output(worker, brain, params, request_id):
    require_no_pending_chat_output_checkpoint(brain)
    fields = {"format", "version", "brainId", "storagePath", "originalRequestId", "originalMethod", "turnId", "inputSha256", "executionId", "resumeId"}
    scope = brain.__dict__.get(_REQUEST_SLOT)
    require_chat_output_request(scope)
    expected = {"format": "omni-chat-output-resume", "version": 1, "brainId": scope.brain_id,
        "storagePath": str(Path(scope.engine_path).parent), "originalRequestId": scope.request_id, "originalMethod": scope.method,
        "turnId": scope.turn_id, "inputSha256": scope.input_sha256, "executionId": scope.execution_id, "resumeId": scope.resume_id}
    if (worker is not scope.worker or brain is not scope.root or type(params) is not dict or set(params) != fields
            or params != expected or type(params["version"]) is not int or scope.retirement_required):
        raise ValueError("chat output resume changed its actual original invocation/source")
    _identifier(request_id)
    if scope.custodian is not None and scope.custodian.target is not None:
        raise scope.custodian.pending(RuntimeError("use exact committed result delivery, not another finisher"))
    if scope.permit is not None:
        from .execution_checkpoint import ordinary_completion_owner, ordinary_completion_pending
        completion = ordinary_completion_owner(scope.permit.finalization_cursor)
        if completion is not None and not completion._ordinary_completion["acknowledged"]:
            try: completion.resume_ordinary_completion()
            except BaseException as error:
                pending = ordinary_completion_pending(scope, error)
                if pending is not None:
                    if pending is error: raise
                    raise pending from error
                raise
    if scope.permit is not None and scope.permit.finalization_cursor is not None:
        from .root_result_handoff import root_result_allocation_ack
        ack = root_result_allocation_ack(scope)
        if ack is not None and not ack.acknowledged:
            ack.finish()  # SAME result/lease ACKs only; actual backend suffix already returned.
    if scope.result is None:
        permit = scope.permit
        if type(permit) is not ChatOutputMaterializationPermit or permit not in _PERMITS or permit.finalization_cursor is None:
            raise ValueError("chat output has no actual retained original finalization cursor")
        permit.require()
        # This is the same completed frontier. No input acceptance, generator,
        # sampler, tool effect, source reload or second cursor is constructed.
        try: result = permit.finalization_cursor.finish(stream_callback=None, cancel_check=None)
        except BaseException as error:
            from .root_result_handoff import root_result_handoff_pending
            root_pending = root_result_handoff_pending(scope, error)
            if root_pending is not None:
                if root_pending is error: raise
                raise root_pending from error
            raise
        if scope.result is not result:
            raise ValueError("resumed finisher did not publish its actual original root result")
    owner = issue_chat_output_result(scope, scope.result)
    owner.wire_requests = {request_id: owner.result}
    return owner.result
