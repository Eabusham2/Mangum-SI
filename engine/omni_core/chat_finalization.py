"""A completed neural frontier awaiting output admission, never token replay.

The original Tensor, context and declared decoder metadata stay owned. This
cursor has no invented sampler/cache/invocation: generation has already ended.
It can enter only the common finisher, once. A separate exact request owner
owns quota refusal and delivery; a local inherited result is not root commit.
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
import hashlib
import math
import re
import threading
import time
import weakref

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from .chat_continuation import FINAL_FIELDS
from .generation_invocation import GENERATION_FIELDS


FORMAT = "omni-native-chat-finalization"
VERSION = 1
FRONTIER = "native-chat-finalization-boundary"
PHASE = "reply-finalization"
_KEY = object()
_ISSUED = weakref.WeakSet()
_SLOT = "_native_chat_finalization_cursor"
_SHA = re.compile(r"[a-f0-9]{64}\Z")
_METADATA_FIELDS = tuple(name for name in GENERATION_FIELDS
    if name not in ("last_generation_ultra_activity", "last_generation_standard_activity", "last_generation_connected_standard_activity"))
_RECORD_FIELDS = frozenset(("format", "version", "brainId", "turnId", "inputSha256", "generated",
    "inputLength", "emissionStart", "metadata", "publication"))
_PUBLICATION_FIELDS = frozenset(("brainId", "originalRequestId", "originalMethod", "turnId", "inputSha256",
    "executionId", "lastStreamSequence", "outputTokens", "publishedText"))
_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
_CONTINUATION = {"format": "omni-chat-finalization-continuation", "version": 1, "phase": PHASE}
_PENDING_BEST_WORK_FIELD = "pendingBestWorkEndFeedback"


def _publication(value, *, sampled):
    if value is None: return None
    if (type(value) is not dict or set(value) != _PUBLICATION_FIELDS
            or any(type(value[name]) is not str or not _IDENTIFIER.fullmatch(value[name])
                for name in ("brainId", "originalRequestId", "turnId"))
            or value["originalMethod"] not in ("chat", "resume_chat", "resume_inherited_chat")
            or type(value["inputSha256"]) is not str or not _SHA.fullmatch(value["inputSha256"])
            or value["executionId"] is not None and (type(value["executionId"]) is not str
                or not re.fullmatch(r"[a-f0-9]{64}", value["executionId"]))
            or (value["originalMethod"] == "resume_inherited_chat") != (value["executionId"] is not None)
            or any(type(value[name]) is not int or not 0 <= value[name] <= (1 << 53) - 1
                for name in ("lastStreamSequence", "outputTokens"))
            or value["outputTokens"] > sampled or type(value["publishedText"]) is not str):
        raise ValueError("finalization lost its original request publication frontier")
    return dict(value)  # Existing immutable text pointer, not another full decode/copy.


def _inherited_owner(brain):
    native, ordinary = (brain.__dict__.get(name) for name in
        ("_ultra_inherited_execution_session", "_connected_execution_session"))
    if native is not None and ordinary is not None:
        raise ValueError("one completed frontier has two inherited source owners")
    session = native if native is not None else ordinary
    if session is None: return None
    from .connected_execution import ConnectedExecutionSession
    from .ultra_connected_execution import UltraInheritedExecutionSession
    if (type(session) not in (ConnectedExecutionSession, UltraInheritedExecutionSession)
            or session.brain is not brain or session.closed
            or session.root.__dict__.get("_connected_execution_active") != session.entry["id"]
            or type(session) is UltraInheritedExecutionSession and
                session.root.__dict__.get("_ultra_retained_inherited_execution_session") is not session):
        raise ValueError("finalization changed its exact inherited original owner")
    return session


def _tensor_binding(value):
    if (type(value) is not torch.Tensor or value.dtype != torch.long or value.ndim != 2
            or value.shape[0] != 1 or value.layout != torch.strided or not value.is_contiguous()):
        raise ValueError("finalization needs the actual contiguous completed I64 token frontier")
    return (id(value), value.untyped_storage()._cdata, value.untyped_storage().nbytes(),
        tuple(value.shape), tuple(value.stride()), value.storage_offset(), str(value.device), int(value._version))


def _closed_context(brain, context):
    if (type(context) is not dict or set(context) not in (set(FINAL_FIELDS), set(FINAL_FIELDS) | {"ultra_working_source"})
            or type(context["turn_id"]) is not str or len(context["turn_id"]) > 128
            or type(context["input_sha256"]) is not str or not _SHA.fullmatch(context["input_sha256"])):
        raise ValueError("finalization lost its exact closed original chat context")
    generated, prompt = context["generated"], context["prompt_ids"]
    _tensor_binding(generated); _tensor_binding(prompt)
    if generated.device != prompt.device or generated.shape[1] < prompt.shape[1]:
        raise ValueError("finalization has a foreign completed prompt/token frontier")
    return generated, prompt


def _tree(context, metadata):
    return {"context": {key: value for key, value in context.items() if key != "before_parameters"},
        "metadata": metadata}


class _ReadOnlyOriginals(TorchDispatchMode):
    def __init__(self, tensors): self.storages = frozenset(value.untyped_storage()._cdata for value in tensors)
    def __torch_dispatch__(self, function, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        def tensors(value):
            if isinstance(value, torch.Tensor): yield value
            elif type(value) in (tuple, list):
                for child in value: yield from tensors(child)
            elif type(value) is dict:
                for child in value.values(): yield from tensors(child)
        for index, argument in enumerate(function._schema.arguments):
            if argument.alias_info is None or not argument.alias_info.is_write: continue
            value = args[index] if index < len(args) else kwargs.get(argument.name)
            if any(tensor.untyped_storage()._cdata in self.storages for tensor in tensors(value)):
                raise RuntimeError("original finalization sources are read-only during output admission")
        return function(*args, **kwargs)


@contextmanager
def decoded_finalization_sources(cursor, context, continuation):
    """Hold original decoded CPU sources BEFORE baseline restore callbacks.

    This is not an output materialization grant or a model read. The new
    saved-finalization device path needs its own prepaid reader join; existing
    sampling/device continuation routes are deliberately unaffected.
    """
    from .ultra_execution_sources import fingerprint, tensor_leaves
    if type(cursor) is not NativeChatFinalizationCursor or cursor._state != "unbound":
        raise ValueError("decoded finalization source needs its actual unbound cursor")
    tree = {"cursor": cursor, "context": context, "continuation": continuation}
    for _path, value in tensor_leaves(tree):
        if value.device.type != "cpu":
            from .chat_finalization_tensor_reader import FinalizationReadNotQualified
            raise FinalizationReadNotQualified("saved reply-finalization device-source guard is not joined; retain the original cursor rather than restore it without a prepaid raw-byte guard")
    before = fingerprint(tree)
    class ReadOnly(TorchDispatchMode):
        def __torch_dispatch__(self, function, types, args=(), kwargs=None):
            kwargs = {} if kwargs is None else kwargs
            def values(item):
                if isinstance(item, torch.Tensor): yield item
                elif type(item) in (tuple, list):
                    for child in item: yield from values(child)
                elif type(item) is dict:
                    for child in item.values(): yield from values(child)
            for index, argument in enumerate(function._schema.arguments):
                if argument.alias_info is None or not argument.alias_info.is_write: continue
                item = args[index] if index < len(args) else kwargs.get(argument.name)
                for written in values(item):
                    if any(written.untyped_storage()._cdata == original.untyped_storage()._cdata
                            for _path, original in tensor_leaves(tree)):
                        raise RuntimeError("decoded original finalization sources are read-only during baseline admission")
            return function(*args, **kwargs)
    operation = None
    try:
        with ReadOnly(): yield
    except BaseException as error:
        operation = error
        raise
    finally:
        if fingerprint(tree) != before:
            error = ValueError("decoded original finalization sources changed during baseline admission")
            if operation is not None: error.operation_error = operation
            raise error from operation


class NativeChatFinalizationCursor:
    frontier_kind = FRONTIER
    def __init__(self, key, brain, context, *, published_tokens=0, inherited_session=None):
        if key is not _KEY: raise ValueError("finalization cursor must be issued by the actual finisher")
        generated, prompt = _closed_context(brain, context)
        count = int(generated.shape[1] - prompt.shape[1])
        if type(published_tokens) is not int or not 0 <= published_tokens <= count:
            raise ValueError("finalization published frontier is not its actual emitted token count")
        self.brain, self.context, self.inherited_session = brain, context, inherited_session
        self.root = brain if inherited_session is None else inherited_session.root
        if inherited_session is not _inherited_owner(brain):
            raise ValueError("finalization changed its exact inherited original owner")
        self.generated, self.input_length = generated, int(prompt.shape[1])
        self.emission_start, self.metadata = self.input_length + published_tokens, {
            name: getattr(brain.decoder, name) for name in _METADATA_FIELDS if hasattr(brain.decoder, name)}
        self._metadata_ref = self.metadata
        self.brain_id, self.turn_id, self.input_sha256 = brain.brain_id, context["turn_id"], context["input_sha256"]
        self.policy, self.thread = self.root.resource_policy, threading.get_ident()
        self._phase, self._state, self._result, self._closed = None, "pending", None, False
        self._tokens, self._prompt, self._journal = _tensor_binding(generated), _tensor_binding(prompt), context["before_parameters"]
        self._signature, self._source_reader, self._source_owner, self.origin = None, None, None, None
        self._publication, self._verified_restore = None, None
        from .best_work_feedback import has_pending_best_work_feedback
        self._pending_best_work_end_feedback = has_pending_best_work_feedback(brain)
        _ISSUED.add(self)
        for owner in (brain, self.root):
            existing = owner.__dict__.get(_SLOT)
            if existing is not None and existing is not self:
                raise RuntimeError("another original completed frontier owns chat finalization")
        for owner in (brain, self.root): owner.__dict__[_SLOT] = self
        # No quota callback, text decode or token-list copy occurs here.
        try:
            from .chat_output_custody import chat_output_finalization_origin
            self.origin = chat_output_finalization_origin(brain)
            if self.origin is not None:
                frontier = _publication(self.origin.publication_frontier(), sampled=count)
                if (frontier["brainId"] != self.root.brain_id or frontier["inputSha256"] != self.input_sha256
                        or frontier["turnId"] != (self.turn_id if inherited_session is None else inherited_session.root_turn_id)
                        or frontier["executionId"] != (None if inherited_session is None else inherited_session.entry["id"])):
                    raise ValueError("finalization request changed its actual original root/input/source tuple")
                self._publication = frontier
                count = frontier["outputTokens"]
                if type(count) is not int or not 0 <= count <= self.generated.shape[1] - self.input_length:
                    raise ValueError("actual request publication exceeds its completed generated frontier")
                self.emission_start = self.input_length + count
                reader = self.origin.source_reader
                if reader is None:
                    raise ValueError("actual request did not prepare its source reader before generation")
                self.origin.require_source_reader(reader)
                self._source_reader = reader
                reader.bind_sources(self)
            else:
                from .chat_finalization_sources import current_direct_source
                source = current_direct_source(brain)
                if source is not None:
                    self._source_owner, self._source_reader, source.cursor = source, source.source_reader, self
                    source.require_source_reader(self._source_reader)
                    self._source_reader.bind_sources(self)
            self._signature = self._source_fingerprint()
            self.require(brain, context)
            self._retain_journal()
        except BaseException:
            for owner in (brain, self.root):
                if owner.__dict__.get(_SLOT) is self: owner.__dict__.pop(_SLOT)
            self._closed = True
            raise

    def _source_fingerprint(self):
        from .ultra_execution_sources import fingerprint
        if self._source_reader is not None:
            with self._source_reader.read_scope(self):
                return fingerprint(self._source_tree(), device_read=self._source_reader)
        return fingerprint(self._source_tree(), gpu_metadata_only=True)

    def _source_tree(self):
        return {**_tree(self.context, self.metadata), "publication": self._publication}

    def _retain_journal(self):
        from .parameter_diagnostics import ParameterDeltaJournal, retain_finalization_journal
        if type(self._journal) is ParameterDeltaJournal:
            retain_finalization_journal(self._journal, self)

    def _require_identity(self, brain, context):
        if (self not in _ISSUED or self._closed or threading.get_ident() != self.thread
                or brain is not self.brain or context is not self.context
                or self.root.resource_policy is not self.policy or brain.resource_policy is not self.policy
                or self.metadata is not self._metadata_ref
                or brain.brain_id != self.brain_id or context.get("turn_id") != self.turn_id
                or context.get("input_sha256") != self.input_sha256
                or context.get("generated") is not self.generated or context.get("before_parameters") is not self._journal
                or _tensor_binding(self.generated) != self._tokens or _tensor_binding(context["prompt_ids"]) != self._prompt
                or any(owner.__dict__.get(_SLOT) is not self for owner in (brain, self.root))):
            raise ValueError("finalization cursor lost its original context/Tensor/resource owner")
        return self

    def require(self, brain, context):
        self._require_identity(brain, context)
        if self._state == "failed":
            raise RuntimeError("failed finalization requires its actual source recovery, not another finisher")
        if self._state == "pending":
            if self._signature != self._source_fingerprint():
                raise ValueError("original completed finalization source changed before output admission")
        return self

    def require_prepared_source_integrity(self):
        """Truthful pressure custody; pointer/version is not device-byte proof."""
        self.require(self.brain, self.context)
        if self._source_reader is not None:
            self._source_reader.require(self)
            return self
        from .ultra_execution_sources import tensor_leaves
        if any(value.device.type != "cpu" for _path, value in tensor_leaves(self._source_tree())):
            from .chat_finalization_tensor_reader import FinalizationReadNotQualified
            error = FinalizationReadNotQualified("direct device finalization has no pre-generation raw-source reader; the actual cursor stays retained but unchanged bytes are not qualified")
            error.retirement_owner = self
            error.data = {"stage": "finalization-source-integrity", "sourcePreserved": False,
                "originalOwnerRetained": True, "committed": False, "neuralWorkRepeated": False}
            raise error
        # Pending CPU require() above has reread canonical bytes, including
        # context/metadata aliases rather than just the generated token view.
        return self

    @contextmanager
    def admission_guard(self):
        self.require(self.brain, self.context)
        if self._phase is not None:
            raise RuntimeError("cannot recursively admit or retire an original finalization source")
        self._phase = "admission"
        try:
            guard = (self._source_reader.admission_guard(self) if self._source_reader is not None else
                _ReadOnlyOriginals((self.generated, self.context["prompt_ids"])))
            with guard:
                self.require(self.brain, self.context)
                yield self
                self.require(self.brain, self.context)
        finally: self._phase = None

    @contextmanager
    def finishing(self, brain, context):
        self.require(brain, context)
        if self._phase is not None or self._state != "pending":
            raise RuntimeError("a completed original frontier can enter its finisher only once")
        self._phase, self._state = "finishing", "finishing"
        try:
            from .parameter_diagnostics import ParameterDeltaJournal, finalization_journal_scope
            journal_scope = (finalization_journal_scope(self._journal, self)
                if type(self._journal) is ParameterDeltaJournal else nullcontext())
            with _ReadOnlyOriginals((self.generated, context["prompt_ids"])), journal_scope:
                yield self
        except BaseException:
            self._state = "failed"
            raise
        finally: self._phase = None

    def materialized(self, result):
        self.require(self.brain, self.context)
        if type(result) is not dict or result.get("turnCommitted") is not True:
            raise ValueError("finalization has no actual committed result")
        if self.inherited_session is not None and result.get("brainId") == self.brain_id:
            if self._phase != "finishing" or self._state != "finishing":
                raise RuntimeError("local finalization acknowledgement has no actual active finisher")
            self._state = "local"
            return
        if (self.inherited_session is None and (self._phase != "finishing" or self._state != "finishing")
                or self.inherited_session is not None and self._state != "local"):
            raise RuntimeError("root finalization acknowledgement has no actual finisher/publication phase")
        if result.get("brainId") != self.root.brain_id or self.inherited_session is not None and not (
                getattr(self.inherited_session, "_committed", False)
                or getattr(self.inherited_session, "_chat_finalization_root_committed", False)):
            raise ValueError("local participant completion is not root finalization")
        self._state, self._result = "committed", result

    def acknowledge_ordinary_completion(self, owner, result):
        """Terminal-only ACK of an already learned, Root-selected result.

        A failed cursor NEVER becomes pending/finishing again. Only the actual
        Store receipt can finish these same publication/allocation ACKs.
        """
        from .execution_checkpoint import ordinary_completion_owner
        if (ordinary_completion_owner(self) is not owner
                or self._state not in ("finishing", "failed", "committed")
                or self._phase not in (None, "finishing")):
            raise ValueError("ordinary terminal ACK has no same original completion owner")
        owner.require_completion_terminal_ack(self, result)
        self._state, self._result = "committed", result

    def uncommitted_yield(self, result):
        self.require(self.brain, self.context)
        if (type(result) is not dict or result.get("turnCommitted") is not False
                or result.get("zeroTokenYield") is not True or result.get("text") != ""
                or result.get("response") != "" or result.get("actions") != []):
            raise ValueError("only the actual empty-frontier yield can leave an uncommitted finisher")
        self._state, self._result = "yielded", result

    def finish(self, *, stream_callback=None, cancel_check=None):
        from .execution_checkpoint import ordinary_completion_owner
        completion = ordinary_completion_owner(self)
        if completion is not None and self._state == "failed" and self._phase is None:
            return completion.resume_ordinary_completion()
        self.require(self.brain, self.context)
        if self._state == "committed": return self._result
        if self._state == "local" and self._phase is None:
            from .root_result_handoff import root_result_handoff_for
            handoff = root_result_handoff_for(self)
            if handoff is not None: return handoff.finish()
        if self._state != "pending" or self._phase is not None:
            raise RuntimeError("finalization cannot repeat admitted neural learning or a local participant")
        from .ultra_connected_execution import UltraInheritedExecutionSession
        session = self.inherited_session
        scope = session.invocation() if type(session) is UltraInheritedExecutionSession and not session._call_depth else nullcontext()
        with scope:
            return self.brain._finish_chat_continuation(self.context, stream_callback=stream_callback,
                cancel_check=cancel_check, _chat_finalization_cursor=self)

    def minimum_context_tokens(self): return self.input_length

    def continuation(self):
        self.require(self.brain, self.context)
        if self._state != "pending" or self._phase is not None:
            raise RuntimeError("only the original unadmitted finisher can be suspended")
        started = self.context["generation_started_at"]
        if type(started) not in (int, float) or not math.isfinite(started):
            raise ValueError("completed generation lost its actual elapsed-time origin")
        return {**_CONTINUATION, "generationElapsedSeconds": max(0., time.perf_counter() - started),
            **({_PENDING_BEST_WORK_FIELD: True} if self._pending_best_work_end_feedback else {})}

    def restore_origin_record(self):
        if self not in _ISSUED or self._closed or self._publication is None:
            raise ValueError("finalization has no original request publication record")
        return _publication(self._publication, sampled=self.generated.shape[1] - self.input_length)

    def require_verified_restoration(self, brain, *, inherited_session=None):
        from .execution_checkpoint import _VerifiedFinalizationRestore
        if (type(self._verified_restore) is not _VerifiedFinalizationRestore
                or self.inherited_session is not inherited_session or inherited_session is not _inherited_owner(brain)):
            raise ValueError("request restoration needs its actually verified completed-frontier source")
        self._verified_restore.require_bound(self, brain, self.context)
        self.require(brain, self.context)
        return self

    def attach_request_origin(self, scope):
        """Borrow the real restored request's already-admitted byte reader."""
        from .chat_output_custody import chat_output_finalization_origin
        self.require_verified_restoration(self.brain, inherited_session=self.inherited_session)
        if chat_output_finalization_origin(self.brain) is not scope:
            raise ValueError("restored finisher cannot adopt another actual request scope")
        record = _publication(scope.publication_frontier(), sampled=self.generated.shape[1] - self.input_length)
        if record != self._publication:
            raise ValueError("restored request changed the original publication tuple")
        reader = scope.source_reader
        scope.require_source_reader(reader)
        if self.origin not in (None, scope) or self._source_reader not in (None, reader):
            raise ValueError("another real request owns this completed finisher")
        previous_origin, previous_reader = self.origin, self._source_reader
        self.origin, self._source_reader = scope, reader
        try:
            if self._source_owner is None:
                reader.bind_sources(self)
            # Stored source reader retains its authenticated ORIGINAL byte
            # baseline. A new transport origin cannot reset that baseline.
            self.require(self.brain, self.context)
        except BaseException:
            # An attachment is only another transport borrower. Failure must
            # not discard the independently authenticated Store window or
            # cause a later attempt to baseline the current bytes anew.
            self.origin, self._source_reader = previous_origin, previous_reader
            raise
        return self.require(self.brain, self.context)

    def verified_source_reader(self):
        self.require_verified_restoration(self.brain, inherited_session=self.inherited_session)
        from .chat_finalization_sources import RestoreFinalizationSourceScope
        if (type(self._source_owner) is not RestoreFinalizationSourceScope
                or not self._source_owner._live or self._source_reader is not self._source_owner.source_reader):
            raise ValueError("restored finalizer lost its exact authenticated source window")
        self._source_owner.require_source_reader(self._source_reader)
        return self._source_reader

    def record(self):
        """Closed activity only; no live brain, policy, callable or sampler."""
        if self._closed or self._state not in ("pending", "unbound") or self._phase is not None:
            raise RuntimeError("only an unadmitted original finisher can be checkpointed")
        return {"format": FORMAT, "version": VERSION, "brainId": self.brain_id,
            "turnId": self.turn_id, "inputSha256": self.input_sha256, "generated": self.generated,
            "inputLength": self.input_length, "emissionStart": self.emission_start, "metadata": self.metadata,
            "publication": self._publication}

    @classmethod
    def from_record(cls, record):
        if (cls is not NativeChatFinalizationCursor or type(record) is not dict or set(record) != _RECORD_FIELDS
                or record["format"] != FORMAT or type(record["version"]) is not int or record["version"] != VERSION
                or type(record["brainId"]) is not str or not record["brainId"] or len(record["brainId"]) > 128
                or type(record["turnId"]) is not str or len(record["turnId"]) > 128
                or type(record["inputSha256"]) is not str or not _SHA.fullmatch(record["inputSha256"])
                or type(record["inputLength"]) is not int or type(record["emissionStart"]) is not int
                or type(record["metadata"]) is not dict or not set(record["metadata"]) <= set(_METADATA_FIELDS)):
            raise ValueError("unknown or malformed completed-finalization activity record")
        _tensor_binding(record["generated"])
        if not 1 <= record["inputLength"] <= record["emissionStart"] <= record["generated"].shape[1]:
            raise ValueError("completed-finalization record lost its actual token frontier")
        publication = _publication(record["publication"], sampled=record["generated"].shape[1] - record["inputLength"])
        if publication is not None and (publication["inputSha256"] != record["inputSha256"]
                or publication["outputTokens"] != record["emissionStart"] - record["inputLength"]):
            raise ValueError("completed-finalization record disagrees with its published token frontier")
        value = object.__new__(cls)
        value.generated, value.input_length, value.emission_start = record["generated"], record["inputLength"], record["emissionStart"]
        value.brain_id, value.turn_id, value.input_sha256 = record["brainId"], record["turnId"], record["inputSha256"]
        value.metadata = value._metadata_ref = record["metadata"]
        value.brain = value.root = value.context = value.inherited_session = None
        value.policy = value._prompt = value._journal = value._signature = value._source_reader = value._source_owner = value.origin = None
        value._publication, value._verified_restore = publication, None
        value._pending_best_work_end_feedback = False  # Only the verified Store payload can restore this bit.
        value._tokens, value.thread = _tensor_binding(value.generated), threading.get_ident()
        value._phase, value._state, value._result, value._closed = None, "unbound", None, False
        _ISSUED.add(value)
        return value

    def bind_verified_context(self, brain, context, *, _verification=None):
        """Only after ExecutionCheckpointStore verified its full parent/fate."""
        from .execution_checkpoint import _VerifiedFinalizationRestore
        if (type(_verification) is not _VerifiedFinalizationRestore
                or self not in _ISSUED or self._closed or self._state != "unbound"):
            raise RuntimeError("restored finalization can bind its actual source only once")
        _verification.require(self, brain, context)
        generated, prompt = _closed_context(brain, context)
        if (generated is not self.generated or brain.brain_id != self.brain_id
                or context["turn_id"] != self.turn_id or context["input_sha256"] != self.input_sha256
                or prompt.shape[1] != self.input_length
                or generated.device.type == "cpu" and not torch.equal(generated[:, :self.input_length], prompt)):
            raise ValueError("restored finalization has another original input/context/Tensor")
        session = _inherited_owner(brain)
        root = brain if session is None else session.root
        if self._publication is not None and (self._publication["brainId"] != root.brain_id
                or self._publication["turnId"] != (self.turn_id if session is None else session.root_turn_id)
                or self._publication["executionId"] != (None if session is None else session.entry["id"])):
            raise ValueError("restored finisher has another actual original root request")
        for owner in (brain, root):
            if owner.__dict__.get(_SLOT) not in (None, self):
                raise RuntimeError("another completed frontier already owns this restored source")
        self.brain, self.root, self.context, self.inherited_session = brain, root, context, session
        self.policy, self.thread, self._journal = root.resource_policy, threading.get_ident(), context["before_parameters"]
        self._prompt, self._state = _tensor_binding(prompt), "pending"
        if _verification.source_scope is not None:
            self._source_owner = _verification.source_scope
            self._source_reader = self._source_owner.source_reader
        try:
            for owner in (brain, root): owner.__dict__[_SLOT] = self
            self._signature = self._source_fingerprint()
            self.require(brain, context)
            self._retain_journal()
        except BaseException:
            for owner in (brain, root):
                if owner.__dict__.get(_SLOT) is self: owner.__dict__.pop(_SLOT)
            self.brain = self.root = self.context = self.inherited_session = self.policy = None
            self._state = "unbound"
            raise
        # All provenance/source checks precede callback-free metadata adoption.
        for name, value in self.metadata.items(): setattr(brain.decoder, name, value)
        self._verified_restore = _verification
        _verification.bound = True
        return self

    def bind_verified_cache(self, decoder):
        if self.brain is None or self.brain.decoder is not decoder:
            raise ValueError("finalization metadata needs its actual verified original decoder")
        self.require(self.brain, self.context)

    def close(self):
        if self._closed: return
        from .execution_checkpoint import ordinary_completion_owner
        completion = ordinary_completion_owner(self)
        if completion is not None and not completion._ordinary_completion["acknowledged"]:
            raise RuntimeError("original learned result still owns its completion publication/ACK")
        if self._phase is not None:
            raise RuntimeError("cannot close an admitted original finalization source")
        from .parameter_diagnostics import ParameterDeltaJournal, close_finalization_journal
        self._phase = "cleanup"
        try:
            if (type(self._journal) is ParameterDeltaJournal
                    and getattr(self._journal, "_finalization_owner", None) is not None):
                close_finalization_journal(self._journal, self)
            if self._source_owner is not None and not self._source_owner._call_active:
                self._source_owner.close()
        finally: self._phase = None
        for owner in (self.brain, self.root):
            if owner is not None and owner.__dict__.get(_SLOT) is self: owner.__dict__.pop(_SLOT)
        self._closed = True
        self.context = self.brain = self.root = self.metadata = self._metadata_ref = self._result = self._source_reader = self._source_owner = self.origin = None
        self.generated = self._journal = self._verified_restore = self._publication = None


def capture_chat_finalization_cursor(brain, context, *, published_tokens=0, inherited_session=None):
    existing = brain.__dict__.get(_SLOT)
    if existing is not None:
        if type(existing) is not NativeChatFinalizationCursor: raise ValueError("untyped pending finalization owner")
        existing.require(brain, context)
        if existing.inherited_session is not inherited_session:
            raise ValueError("finalization changed its exact inherited source")
        return existing
    return NativeChatFinalizationCursor(_KEY, brain, context, published_tokens=published_tokens,
        inherited_session=inherited_session)


def require_no_pending_finalization(brain):
    cursor = brain.__dict__.get(_SLOT)
    if cursor is not None:
        if type(cursor) is not NativeChatFinalizationCursor or cursor not in _ISSUED:
            raise ValueError("brain has an untyped finalization owner")
        cursor.require(cursor.brain, cursor.context)
        raise RuntimeError("finish or explicitly recover the original retained chat before another turn")


def require_chat_finalization_source_owner(cursor, scope):
    """Brand/identity only; a prepared reader calls this without recursion."""
    from .chat_output_custody import ChatOutputRequest, chat_output_finalization_origin
    if type(cursor) is not NativeChatFinalizationCursor or cursor not in _ISSUED or type(scope) is not ChatOutputRequest:
        raise ValueError("finalization readback needs its actual issued cursor/request owner")
    scope.require()
    if (cursor._closed or threading.get_ident() != cursor.thread or cursor.brain is not scope.brain
            or cursor.root is not scope.root or cursor.policy is not scope.policy
            or chat_output_finalization_origin(cursor.brain) is not scope
            or cursor.metadata is not cursor._metadata_ref
            or any(owner.__dict__.get(_SLOT) is not cursor for owner in (cursor.brain, cursor.root))
            or cursor.context.get("generated") is not cursor.generated
            or _tensor_binding(cursor.generated) != cursor._tokens
            or _tensor_binding(cursor.context["prompt_ids"]) != cursor._prompt):
        raise ValueError("finalization readback crossed an original context/Tensor/request identity")
    return cursor


def require_chat_finalization_journal_owner(cursor, journal):
    if (type(cursor) is not NativeChatFinalizationCursor or cursor not in _ISSUED or cursor._closed
            or threading.get_ident() != cursor.thread or cursor._journal is not journal
            or cursor.context is None or cursor.context.get("before_parameters") is not journal
            or any(owner.__dict__.get(_SLOT) is not cursor for owner in (cursor.brain, cursor.root))):
        raise ValueError("parameter baseline has no exact original finalization cursor owner")
    return cursor


def retained_restored_finalization(brain, payload, reader):
    """Keep actual Store custody on pressure/failure, not a byte-proof grant.

    This deliberately does not fingerprint: even corrupted original sources
    must not be discarded by a caller's ambient ``finally``. The same actual
    cursor/Store receipt still owns diagnosis or explicit retirement.
    """
    cursor = payload.get("cursor") if type(payload) is dict else None
    if type(cursor) is not NativeChatFinalizationCursor or cursor._closed:
        return None
    from .execution_checkpoint import _VerifiedFinalizationRestore
    receipt = cursor._verified_restore
    if (type(receipt) is not _VerifiedFinalizationRestore or receipt.reader is not reader
            or receipt.payload is not payload or cursor.context is not payload.get("context")
            or cursor.brain is not brain or cursor.thread != threading.get_ident()
            or any(owner.__dict__.get(_SLOT) is not cursor for owner in (brain, cursor.root))):
        raise ValueError("restored finalization cleanup changed its actual Store lifetime")
    receipt.require_bound(cursor, brain, cursor.context)
    return cursor if cursor._state in ("pending", "failed", "finishing", "local") else None


def bind_verified_finalization_cursor(store, brain, manifest, payload, *, _receipt=None):
    """Store-only post-verification bind; decoded JSON cannot grant it."""
    from .execution_checkpoint import ExecutionCheckpointStore, _VerifiedFinalizationRestore
    cursor, context = payload["cursor"], payload["context"]
    if (type(store) is not ExecutionCheckpointStore or type(cursor) is not NativeChatFinalizationCursor
            or type(_receipt) is not _VerifiedFinalizationRestore or _receipt.store is not store
            or _receipt.manifest is not manifest or _receipt.payload is not payload
            or store.brain_id != brain.brain_id or manifest["brainId"] != brain.brain_id
            or manifest["frontier"]["phase"] != FRONTIER or manifest["phase"] != PHASE
            or not is_finalization_continuation(payload.get("continuation"))):
        raise ValueError("verified finalization bind differs from its actual checkpoint frontier")
    cursor.bind_verified_context(brain, context, _verification=_receipt)
    cursor._pending_best_work_end_feedback = _PENDING_BEST_WORK_FIELD in payload["continuation"]


def is_finalization_continuation(value):
    return (type(value) is dict and set(value) - {_PENDING_BEST_WORK_FIELD} == {*_CONTINUATION, "generationElapsedSeconds"}
        and (_PENDING_BEST_WORK_FIELD not in value or value[_PENDING_BEST_WORK_FIELD] is True)
        and all(value[key] == expected and type(value[key]) is type(expected) for key, expected in _CONTINUATION.items())
        and type(value["generationElapsedSeconds"]) in (int, float)
        and math.isfinite(value["generationElapsedSeconds"]) and value["generationElapsedSeconds"] >= 0.)


def require_finalization_checkpoint_source(cursor, brain, context, *, phase, worker_state, continuation):
    """A finished frontier may be saved only with its real publication owner."""
    if (type(cursor) is not NativeChatFinalizationCursor or phase != PHASE
            or not is_finalization_continuation(continuation)):
        raise ValueError("completed checkpoint has another execution phase")
    cursor.require(brain, context)
    if cursor._pending_best_work_end_feedback != (_PENDING_BEST_WORK_FIELD in continuation):
        raise ValueError("finished checkpoint changed its outstanding Best Work end notice")
    if cursor._state != "pending" or cursor._phase is not None:
        raise RuntimeError("an admitted/local finisher cannot masquerade as an unadmitted saved frontier")
    publication = cursor.restore_origin_record()
    if (worker_state.get("brainId") != brain.brain_id or worker_state.get("turnId") != cursor.turn_id
            or worker_state.get("publishedText") != publication["publishedText"]
            or worker_state.get("lastStreamSequence") != publication["lastStreamSequence"]
            or cursor.emission_start - cursor.input_length != publication["outputTokens"]):
        raise ValueError("finished checkpoint changed its original actual worker publication")


def require_finalization_payload(cursor, context, manifest, continuation):
    if (type(cursor) is not NativeChatFinalizationCursor or not is_finalization_continuation(continuation)
            or manifest["phase"] != PHASE or manifest["frontier"]["phase"] != FRONTIER
            or type(context) is not dict
            or set(context) not in (set(FINAL_FIELDS) - {"before_parameters"},
                (set(FINAL_FIELDS) - {"before_parameters"}) | {"ultra_working_source"})
            or context.get("generated") is not cursor.generated or context.get("turn_id") != cursor.turn_id
            or context.get("input_sha256") != cursor.input_sha256):
        raise ValueError("finished checkpoint lost its one canonical completed tensor/phase")
    _tensor_binding(context["prompt_ids"])
    if (context["prompt_ids"].device != cursor.generated.device
            or context["prompt_ids"].shape[1] != cursor.input_length):
        raise ValueError("finished checkpoint changed its actual original prompt")
    publication = cursor.restore_origin_record()
    if (publication["publishedText"] != manifest["presentation"]["publishedText"]
            or publication["lastStreamSequence"] != manifest["frontier"]["lastStreamSequence"]
            or publication["outputTokens"] != manifest["frontier"]["publishedTokens"]):
        raise ValueError("finished checkpoint lost its sealed original publication frontier")


def require_finalization_save_boundary(brain):
    """Do not silently omit a live completed generation from a plain save."""
    cursor = brain.__dict__.get(_SLOT)
    if cursor is None: return
    if type(cursor) is not NativeChatFinalizationCursor or cursor not in _ISSUED or cursor._closed:
        raise ValueError("checkpoint has an untyped completed-generation owner")
    # The original finisher's own learned publication is necessary. A public
    # plain save while still pending is not a durable finalization cursor.
    if cursor._state in ("finishing", "local", "committed", "yielded"):
        if cursor._state == "finishing" and cursor._phase != "finishing":
            raise RuntimeError("checkpoint lost the actual finisher phase")
        if cursor._state == "local" and (cursor.inherited_session is None
                or not getattr(cursor.inherited_session, "_finalizing", False)):
            raise RuntimeError("a failed local participant cannot publish without its actual root finalization phase")
        return
    publication = cursor.brain.__dict__.get("_ultra_pending_execution_publication")
    if publication is not None:
        from .ultra_execution_checkpoint import UltraExecutionPublication
        if (type(publication) is UltraExecutionPublication and publication.active
                and publication.brain is cursor.brain and publication.cursor is cursor
                and publication.context is cursor.context and publication.phase == PHASE):
            return
    from .execution_checkpoint import ordinary_finalization_publication
    publication = ordinary_finalization_publication(brain)
    if (publication is not None and publication.cursor is cursor and publication.context is cursor.context
            and publication.saving is brain and publication.phase == PHASE):
        return
    raise RuntimeError("the original completed generation must remain retained until its exact finalization checkpoint or finish")


def completed_action_records(payload):
    """Actual finished ledger records, not inferred action IDs or arguments."""
    if type(payload.get("cursor")) is not NativeChatFinalizationCursor:
        return None
    if not is_finalization_continuation(payload.get("continuation")):
        raise ValueError("finished action records have another source continuation")
    actions = payload["context"].get("proposed_actions")
    if type(actions) is not list:
        raise ValueError("finished continuation lost its actual selected ledger actions")
    found = {}
    for action in actions:
        if (type(action) is not dict or type(action.get("actionId")) is not str
                or not re.fullmatch(r"[a-f0-9]{32}", action["actionId"]) or action["actionId"] in found):
            raise ValueError("finished continuation contains conflicting or malformed ledger actions")
        found[action["actionId"]] = action
    return found


def retained_session_finalizer(session):
    """Exact live source custody, including an admitted failure needing recovery."""
    cursor = session.__dict__.get("_retained_finalization_cursor")
    if cursor is None: return None
    if (type(cursor) is not NativeChatFinalizationCursor or cursor not in _ISSUED or cursor._closed
            or cursor.inherited_session is not session or cursor.brain is not session.brain or cursor.root is not session.root
            or any(owner.__dict__.get(_SLOT) is not cursor for owner in (session.brain, session.root))):
        raise ValueError("inherited cleanup lost its exact retained finalization source")
    return cursor if cursor._state not in ("committed", "yielded") else None


__all__ = ["NativeChatFinalizationCursor", "capture_chat_finalization_cursor", "require_no_pending_finalization",
    "require_chat_finalization_source_owner", "require_chat_finalization_journal_owner", "retained_restored_finalization"]


from .exact_prefix_reuse import register_native_pure_helpers as _register_pure_helpers
_register_pure_helpers(globals())
