"""Exact flags-only idle handoff ownership, separate from a human chat.

An acknowledgement only latches a direction on an actual current worker
request. Saved records describe completed work; they never grant mutation.
No Torch/model operation is performed by the control-thread methods.
"""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sqlite3
import threading
from urllib.parse import quote
import weakref


_KEY = object()
_LIVE = weakref.WeakSet()
_COMPLETIONS = weakref.WeakSet()
SLOT = "_idle_speech_request"
COGNITION_SLOT = "_idle_cognition_handoff_completion"
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
_SHORT = re.compile(r"[a-f0-9]{32}\Z")
_SHA = re.compile(r"[a-f0-9]{64}\Z")


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf8")


def _matches(value, expression): return type(value) is str and expression.fullmatch(value) is not None


def validate_idle_steer(value, *, brain_id=None):
    fields = {"format", "version", "brainId", "controlId", "successorTurnId", "inputSha256", "target"}
    if (type(value) is not dict or set(value) != fields or value["format"] != "omni-idle-speech-steer"
            or type(value["version"]) is not int or value["version"] != 1
            or not _matches(value["brainId"], _ID) or not _matches(value["controlId"], _SHORT)
            or not _matches(value["successorTurnId"], _ID) or not _matches(value["inputSha256"], _SHA)
            or brain_id is not None and value["brainId"] != brain_id):
        raise ValueError("idle handoff lost its actual successor identity")
    target = value["target"]
    if type(target) is not dict: raise ValueError("idle handoff has no exact source target")
    if target.get("kind") == "active-request":
        if set(target) != {"kind", "requestId"} or not _matches(target["requestId"], _ID):
            raise ValueError("idle handoff needs its exact active request")
    elif target.get("kind") == "paused-job":
        if (set(target) != {"kind", "jobId", "traceId", "checkpointId", "bindingId"}
                or any(not _matches(target[name], _SHORT) for name in ("jobId", "traceId", "checkpointId"))
                or not _matches(target["bindingId"], _SHA)):
            raise ValueError("idle handoff needs its exact paused source")
    else: raise ValueError("idle handoff has another source kind")
    return value


class IdleSpeechOwnerUnavailable(ValueError):
    def __init__(self):
        super().__init__("idle handoff requires its exact current resident request; no replacement was started")
        self.data = {"idleOwnerUnavailable": True, "recoverable": True, "sourcePreserved": True}


class IdleSpeechRequest:
    def __init__(self, key, worker, brain, request_id, *, method):
        if key is not _KEY or method not in ("idle_cycle", "steer_idle_speech"):
            raise TypeError("idle direction belongs to an actual worker request")
        if (not _matches(request_id, _ID) or worker.worker_role != "neural"
                or worker.brains.get(brain.brain_id) is not brain
                or worker._active_request != (method, request_id)):
            raise IdleSpeechOwnerUnavailable()
        self.worker, self.brain, self.request_id, self.method = worker, brain, request_id, method
        self.thread, self.lock = threading.get_ident(), threading.RLock()
        self.active, self.phase, self.session = True, "cognition", None
        self._bound_session = None
        self._control = self._control_sha = self.receipt = None
        self._presentation_requested = False
        _LIVE.add(self)

    def _current(self, *, neural=False):
        if (self not in _LIVE or not self.active or self.worker.__dict__.get(SLOT) is not self
                or self.worker.brains.get(self.brain.brain_id) is not self.brain
                or self.worker._active_request != (self.method, self.request_id)
                or self.session is not None and (self._bound_session is not self.session
                    or self.brain.__dict__.get("_idle_speech_session") is not self.session)
                or neural and self.thread != threading.get_ident()):
            raise IdleSpeechOwnerUnavailable()
        if self._control is not None and hashlib.sha256(canonical(self._control)).hexdigest() != self._control_sha:
            raise ValueError("idle handoff direction changed after admission")

    def offer(self, value):
        validate_idle_steer(value, brain_id=self.brain.brain_id)
        with self.lock:
            self._current()
            target = value["target"]
            if target["kind"] == "active-request":
                if self.method != "idle_cycle" or target["requestId"] != self.request_id:
                    raise IdleSpeechOwnerUnavailable()
            else:
                if self.method != "steer_idle_speech": raise IdleSpeechOwnerUnavailable()
                from .idle_speech import _manifest
                selected = _manifest(self.brain)
                if (self.method != "steer_idle_speech" or selected is None or target != {
                        "kind": "paused-job", "jobId": selected["jobId"], "traceId": selected["source"]["traceId"],
                        "checkpointId": selected["checkpointId"], "bindingId": selected["bindingId"]}):
                    raise IdleSpeechOwnerUnavailable()
            if self._control is not None:
                if canonical(value) != canonical(self._control): raise ValueError("another successor already owns this idle handoff")
            elif self.phase not in ("cognition", "speech"):
                raise IdleSpeechOwnerUnavailable()
            else:
                self._control = {**value, "target": dict(target)}
                self._control_sha = hashlib.sha256(canonical(self._control)).hexdigest()
            return {**self.control_record(), "format": "omni-idle-speech-steer-ack", "status": "requested"}

    def control_record(self):
        with self.lock:
            self._current()
            return None if self._control is None else {**self._control, "target": dict(self._control["target"])}

    def requested(self):
        with self.lock:
            self._current(neural=True)
            return self._control is not None

    def bind_session(self, session):
        from .idle_speech import IdleSpeechSession, LIVE_SLOT
        with self.lock:
            self._current(neural=True)
            if (type(session) is not IdleSpeechSession or session.brain is not self.brain
                    or self.brain.__dict__.get(LIVE_SLOT) is not session or self.session not in (None, session)):
                raise ValueError("idle handoff cannot bind another speech invocation")
            self.session, self._bound_session, self.phase = session, session, "speech"

    def require_session(self, session):
        self._current(neural=True)
        if self.session is not session or self.phase not in ("speech", "finishing"):
            raise ValueError("idle steer has no exact active speech source")

    def seal_session(self, session):
        with self.lock:
            self.require_session(session)
            if type(self._presentation_requested) is not bool:
                raise ValueError("idle presentation flag lost its exact bounded owner")
            self.phase = "finishing"
            return self.control_record()

    def complete_cognition(self, trace):
        with self.lock:
            self._current(neural=True)
            if self.phase != "cognition" or self.session is not None:
                raise ValueError("idle cognition handoff has another invocation phase")
            if self._control is None:
                self.phase = "settled"
                return None
            completion = IdleCognitionCompletion(_KEY, self, trace)
            self.phase = "finishing-cognition"
            return completion

    def emit(self, kind, data):
        self._current(neural=True)
        self.worker.notify(kind, brain_id=self.brain.brain_id,
            stream_id=None if self.session is None else self.session.continuation["jobId"],
            data={"requestId": self.request_id, **data})

    def request_presentation(self, params):
        fields = {"format", "version", "brainId", "requestId"}
        if (type(params) is not dict or set(params) != fields or params["format"] != "omni-idle-speech-presentation"
                or type(params["version"]) is not int or params["version"] != 1
                or params["brainId"] != self.brain.brain_id or params["requestId"] != self.request_id):
            raise ValueError("idle presentation must target its actual current request")
        with self.lock:
            self._current()
            accepted = self.phase == "speech" and self.session is not None and self.session.phase == "running"
            if accepted: self._presentation_requested = True  # One bounded, coalesced flag.
            return {"format": "omni-idle-speech-presentation-ack", "version": 1,
                "brainId": self.brain.brain_id, "requestId": self.request_id, "requested": accepted}

    def take_presentation(self, session):
        with self.lock:
            self.require_session(session)
            if type(self._presentation_requested) is not bool:
                raise ValueError("idle presentation flag lost its exact bounded owner")
            result, self._presentation_requested = self._presentation_requested, False
            return result

    def close(self):
        with self.lock:
            self.active = False
            if self.worker.__dict__.get(SLOT) is self: self.worker.__dict__.pop(SLOT)
            self.session = None
            self._bound_session = None


@contextmanager
def idle_request(worker, brain, request_id, *, method="idle_cycle"):
    current = worker.__dict__.get(SLOT)
    if current is not None: raise ValueError("another idle request already owns this worker")
    value = IdleSpeechRequest(_KEY, worker, brain, request_id, method=method)
    worker.__dict__[SLOT] = value
    try: yield value
    finally: value.close()


def offer_idle_steer(worker, value):
    current = worker.__dict__.get(SLOT)
    if type(current) is not IdleSpeechRequest: raise IdleSpeechOwnerUnavailable()
    return current.offer(value)


def request_idle_presentation(worker, value):
    current = worker.__dict__.get(SLOT)
    if type(current) is not IdleSpeechRequest: raise IdleSpeechOwnerUnavailable()
    return current.request_presentation(value)


def parent_metadata_sha256(brain):
    """Derived after CAS; never part of its own parent body."""
    path, digest = Path(brain.engine_path) / "brain.json", hashlib.sha256()
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0))
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
            raise ValueError("idle handoff parent is not an exact owned file")
        while True:
            chunk = os.read(descriptor, 65536)
            if not chunk: break
            digest.update(chunk)
        fields = lambda info: (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
        if fields(before) != fields(os.fstat(descriptor)) or fields(before) != fields(path.stat(follow_symlinks=False)):
            raise ValueError("idle handoff parent changed while deriving its receipt")
    finally: os.close(descriptor)
    return digest.hexdigest()


def validate_completed_idle_handoffs(value, *, brain_id):
    if type(value) is not list: raise ValueError("idle cognition handoffs must be ordered receipts")
    seen = set()
    fields = {"format", "version", "brainId", "control", "traceId", "status", "promptFree", "cognitionRepeated"}
    for row in value:
        if (type(row) is not dict or set(row) != fields or row["format"] != "omni-idle-cognition-handoff-completion"
                or type(row["version"]) is not int or row["version"] != 1 or row["brainId"] != brain_id
                or not _matches(row["traceId"], _SHORT) or row["status"] != "safe-handoff"
                or row["promptFree"] is not True or row["cognitionRepeated"] is not False):
            raise ValueError("idle cognition handoff has no exact completed pass identity")
        control = validate_idle_steer(row["control"], brain_id=brain_id)
        if control["target"]["kind"] != "active-request" or control["controlId"] in seen:
            raise ValueError("idle cognition handoff cannot invent a speech job or repeat a direction")
        seen.add(control["controlId"])
    return value


class IdleCognitionCompletion:
    """Fate of an actual completed idle pass, not a serialized permission."""
    def __init__(self, key, request, trace):
        if key is not _KEY or type(request) is not IdleSpeechRequest:
            raise ValueError("idle cognition completion requires its actual request")
        request._current(neural=True)
        control = request.control_record()
        if (request.phase != "cognition" or request.session is not None or control is None
                or control["target"] != {"kind": "active-request", "requestId": request.request_id}
                or type(trace) is not dict or not _matches(trace.get("id"), _SHORT)
                or trace.get("promptTokenCount") != 0 or trace.get("hiddenBehavioralPrompt") is not False):
            raise ValueError("idle cognition handoff requires its genuine prompt-free pass")
        self.brain, self.trace_id, self.thread = request.brain, trace["id"], threading.get_ident()
        self.active, self._global_committed = True, False
        self.receipt = {"format": "omni-idle-cognition-handoff-completion", "version": 1,
            "brainId": self.brain.brain_id, "control": control, "traceId": self.trace_id,
            "status": "safe-handoff", "promptFree": True, "cognitionRepeated": False}
        self._receipt_hash = hashlib.sha256(canonical(self.receipt)).hexdigest()
        self._counter = self.brain.counters["idle_cognition_cycles"]
        self._clock = (self.brain.last_idle_cycle_at, self.brain.last_activity_decay)
        self.trace, self.actions = trace, None
        self._trace_hash = hashlib.sha256(canonical(trace)).hexdigest()
        if type(self._counter) is not int or self._counter < 1:
            raise ValueError("idle cognition handoff precedes its actual completed cycle")
        _COMPLETIONS.add(self)

    def validate(self):
        if (self not in _COMPLETIONS or not self.active or self.thread != threading.get_ident()
                or self.brain.__dict__.get(COGNITION_SLOT) is not self
                or self.brain.counters["idle_cognition_cycles"] != self._counter
                or (self.brain.last_idle_cycle_at, self.brain.last_activity_decay) != self._clock
                or hashlib.sha256(canonical(self.trace)).hexdigest() != self._trace_hash
                or hashlib.sha256(canonical(self.receipt)).hexdigest() != self._receipt_hash):
            raise ValueError("idle cognition completion lost its exact current pass")
        validate_completed_idle_handoffs([self.receipt], brain_id=self.brain.brain_id)


def require_idle_cognition_mutation_allowed(brain, *, operation):
    completion = brain.__dict__.get(COGNITION_SLOT)
    if completion is None: return
    if type(completion) is not IdleCognitionCompletion or completion.brain is not brain:
        raise ValueError("idle cognition mutation guard has another live pass owner")
    completion.validate()
    if operation == "checkpoint-publication": return
    if completion._global_committed:
        # The actual acknowledged owner (never a JSON flag) has no remaining
        # learned/activity work to replay. Its durable row supports read-only
        # delivery reconciliation independently of this convenience reference.
        brain.__dict__.pop(COGNITION_SLOT)
        completion.active = False
        return
    error = ValueError("completed idle cognition retains its exact parent publication; finish that handoff before mutation")
    error.data = {"paused": True, "recoverable": True, "idleCognitionPending": True, "brainId": brain.brain_id,
        "idleTraceId": completion.trace_id, "discarded": False, "cognitionRepeated": False, "resourceShortage": False}
    raise error


def finish_idle_cognition_handoff(brain, trace, actions, request):
    if request is None: return None
    if type(request) is not IdleSpeechRequest or request.brain is not brain:
        raise ValueError("idle cognition has another request handoff owner")
    completion = request.complete_cognition(trace)
    if completion is None: return None
    if brain.__dict__.get(COGNITION_SLOT) is not None:
        raise ValueError("another exact idle cognition completion is retained")
    rows = [*brain.__dict__.get("_completed_idle_handoffs", []), completion.receipt]
    validate_completed_idle_handoffs(rows, brain_id=brain.brain_id)
    completion.actions = actions
    brain.__dict__[COGNITION_SLOT] = completion
    brain.__dict__["_completed_idle_handoffs"] = rows
    return resume_idle_cognition_handoff(brain)


def resume_idle_cognition_handoff(brain):
    completion = brain.__dict__.get(COGNITION_SLOT)
    if completion is None: return None
    if type(completion) is not IdleCognitionCompletion or completion.brain is not brain:
        raise ValueError("idle cognition resume has another actual pass owner")
    if brain.config.hardware_tier != "ultra-workstation":
        from .standard_idle_checkpoint_fate import resolve_standard_idle_fate
        resolve_standard_idle_fate(brain)
    completion.validate()
    if brain.config.hardware_tier == "ultra-workstation":
        from .ultra_complete_state import owned_complete_state
        completion._root_commit_owner = owned_complete_state(brain)
    try:
        if not completion._global_committed: brain.save()
        if not completion._global_committed:
            raise RuntimeError("idle cognition handoff lacks its actual parent commit acknowledgement")
        result = {"brainId": brain.brain_id, "ran": True, "trace": completion.trace, "actions": completion.actions,
            "metrics": brain.metrics(), "runtimeCard": brain.runtime_card(),
            "idleHandoff": cognition_handoff_receipt(brain, completion)}
    except BaseException as error:
        error.retirement_owner = getattr(error, "retirement_owner", completion)
        from .standard_idle_checkpoint_fate import standard_idle_fate_requires_retention
        error.committed = (None if brain.config.hardware_tier != "ultra-workstation" and standard_idle_fate_requires_retention(brain)
            else completion._global_committed)
        raise
    brain.__dict__.pop(COGNITION_SLOT)
    completion.active = False
    return result


def idle_cognition_metadata(brain):
    rows = brain.__dict__.get("_completed_idle_handoffs", [])
    if not rows: return {}
    return {"completed_idle_handoffs": validate_completed_idle_handoffs(rows, brain_id=brain.brain_id)}


def adopt_idle_cognition_metadata(brain, metadata):
    rows = validate_completed_idle_handoffs(metadata.get("completed_idle_handoffs", []), brain_id=brain.brain_id)
    if rows: brain.__dict__["_completed_idle_handoffs"] = rows
    else: brain.__dict__.pop("_completed_idle_handoffs", None)


def acknowledge_idle_cognition_completion(brain, metadata):
    completion = brain.__dict__.get(COGNITION_SLOT)
    if completion is None: return
    if type(completion) is not IdleCognitionCompletion or completion.brain is not brain:
        raise ValueError("idle cognition acknowledgement has another live fate owner")
    completion.validate()
    if completion.receipt not in validate_completed_idle_handoffs(metadata.get("completed_idle_handoffs", []), brain_id=brain.brain_id):
        raise ValueError("idle cognition completion is absent from its committed parent")
    from .ultra_complete_state import UltraCompleteState
    from .ultra_connected_complete import UltraConnectedCompleteState
    owner = getattr(completion, "_root_commit_owner", None)
    if (type(owner) not in (UltraCompleteState, UltraConnectedCompleteState) or owner.brain is not brain
            or brain.__dict__.get("_ultra_complete_state_owner") is not owner or not owner._committed):
        raise ValueError("idle cognition handoff has no actual complete-parent replacement")
    completion._global_committed = True


def _speech_receipt(brain_id, row, digest):
    evidence, control = row["handoff"], row["handoff"]["control"]
    return {"format": "omni-idle-speech-handoff", "version": 1, "brainId": brain_id,
        "controlId": control["controlId"], "successorTurnId": control["successorTurnId"], "inputSha256": control["inputSha256"],
        "jobId": row["jobId"], "traceId": row["traceId"], "status": "steered", "committed": True,
        "promptFree": True, "cognitionRepeated": False, "prefixMessageId": row["jobId"] if evidence["publishedUtf8Bytes"] else None,
        "generatedTokens": row["generatedTokens"], "publishedUtf8Bytes": evidence["publishedUtf8Bytes"],
        "prefixSha256": evidence["prefixSha256"], "parentMetadataSha256": digest}


def _cognition_receipt(brain_id, row, digest):
    control = row["control"]
    return {"format": "omni-idle-cognition-handoff", "version": 1, "brainId": brain_id,
        "requestId": control["target"]["requestId"], "controlId": control["controlId"],
        "successorTurnId": control["successorTurnId"], "inputSha256": control["inputSha256"], "traceId": row["traceId"],
        "status": "safe-handoff", "committed": True, "promptFree": True, "cognitionRepeated": False,
        "parentMetadataSha256": digest}


def cognition_handoff_receipt(brain, completion):
    if (type(completion) is not IdleCognitionCompletion or completion.brain is not brain or not completion._global_committed):
        raise ValueError("idle cognition handoff has no actual committed pass")
    completion.validate()
    with brain.resource_policy.reserve_ram(131072, "idle cognition committed parent receipt"):
        return _cognition_receipt(brain.brain_id, completion.receipt, parent_metadata_sha256(brain))


def _identity(info): return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _strict_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result: raise ValueError("idle selected metadata has duplicate keys")
        result[key] = value
    return result


@contextmanager
def _selected_parent(brain):
    """Bounded, descriptor-held file evidence; never a model load or save."""
    engine = Path(brain.engine_path)
    directory = os.open(engine, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0))
    descriptor, lease = None, None
    try:
        directory_before = os.fstat(directory)
        descriptor = os.open("brain.json", os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0), dir_fd=directory)
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1: raise ValueError("idle selected parent is not an isolated regular file")
        lease = brain.resource_policy.reserve_ram(before.st_size * 16 + 262144, "idle read-only selected handoff metadata")
        remaining, parts, digest = before.st_size, [], hashlib.sha256()
        while remaining:
            raw = os.read(descriptor, min(65536, remaining))
            if not raw: raise ValueError("idle selected parent ended during its exact bounded read")
            digest.update(raw); parts.append(raw); remaining -= len(raw)
        if os.read(descriptor, 1): raise ValueError("idle selected parent grew during its exact bounded read")
        def validate():
            if (_identity(os.fstat(descriptor)) != _identity(before)
                    or _identity(os.stat("brain.json", dir_fd=directory, follow_symlinks=False)) != _identity(before)
                    or _identity(os.fstat(directory)) != _identity(directory_before)
                    or _identity(engine.stat(follow_symlinks=False)) != _identity(directory_before)):
                raise ValueError("idle selected parent changed during handoff reconciliation")
        validate()
        metadata = json.loads(b"".join(parts), object_pairs_hook=_strict_object,
            parse_constant=lambda _value: (_ for _ in ()).throw(ValueError("idle metadata has a nonfinite number")))
        if type(metadata) is not dict or metadata.get("brain_id") != brain.brain_id:
            raise ValueError("idle selected parent belongs to another brain")
        yield metadata, digest.hexdigest(), validate
        validate()
    finally:
        if descriptor is not None: os.close(descriptor)
        os.close(directory)
        if lease is not None: lease.release()


def _verify_prefix(brain, metadata, row):
    evidence = row["handoff"]
    if evidence["publishedUtf8Bytes"] == 0:
        if evidence["prefixSha256"] != hashlib.sha256(b"").hexdigest():
            raise ValueError("idle empty prefix has a different selected checksum")
        return
    if (metadata.get("files") or {}).get("conversation") != "conversation.sqlite3":
        raise ValueError("idle handoff has no exact selected conversation ledger")
    path = Path(brain.engine_path) / "conversation.sqlite3"
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    connection = lease = None
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1: raise ValueError("idle conversation source is not owned")
        connection = sqlite3.connect("file:" + quote(str(path)) + "?mode=ro", uri=True)
        connection.execute("PRAGMA query_only=ON"); connection.execute("PRAGMA cache_size=-64"); connection.execute("PRAGMA mmap_size=0")
        owner = connection.execute("SELECT value FROM meta WHERE key='brain_id'").fetchone()
        if owner != (brain.brain_id,): raise ValueError("idle conversation belongs to another brain")
        head = metadata.get("conversation") or {}
        selected_head = connection.execute("SELECT row_sha256 FROM entries WHERE sequence=?", (head.get("headSequence"),)).fetchone()
        if selected_head != (head.get("headSha256"),): raise ValueError("idle conversation lacks the selected committed head")
        key = "message:" + row["jobId"]
        geometry = connection.execute("SELECT length(CAST(payload_json AS BLOB)),sequence FROM entries WHERE entry_key=?", (key,)).fetchone()
        if geometry is None or geometry[1] > head["headSequence"]:
            raise ValueError("idle prefix is absent from its selected committed ledger")
        lease = brain.resource_policy.reserve_ram(131072 + int(geometry[0]) * 16, "idle exact selected prefix ledger row")
        payload = connection.execute("SELECT payload_json,payload_sha256,row_sha256,sequence,entry_key,kind,created_at,attention_epoch,previous_sha256 FROM entries WHERE entry_key=?", (key,)).fetchone()
        raw = payload[0].encode("utf8")
        if len(raw) != geometry[0] or hashlib.sha256(raw).hexdigest() != payload[1]: raise ValueError("idle prefix ledger payload checksum changed")
        from .conversation_ledger import NeuralConversationLedger
        proof = dict(zip(("sequence", "entry_key", "kind", "created_at", "attention_epoch", "payload_sha256", "previous_sha256"),
            (payload[3], payload[4], payload[5], payload[6], payload[7], payload[1], payload[8])))
        if NeuralConversationLedger._row_sha(proof) != payload[2]: raise ValueError("idle prefix ledger row checksum failed")
        value = json.loads(raw, object_pairs_hook=_strict_object)
        text = value.get("content")
        if (value.get("id") != row["jobId"] or value.get("idle_job_id") != row["jobId"]
                or value.get("trace_id", value.get("traceId")) != row["traceId"] or value.get("role") != "brain"
                or type(text) is not str or not value.get("created_at") or value["created_at"] != payload[6]
                or len(text.encode("utf8")) != evidence["publishedUtf8Bytes"]
                or hashlib.sha256(text.encode("utf8")).hexdigest() != evidence["prefixSha256"]):
            raise ValueError("idle prefix differs from its exact original job, trace or bytes")
        if _identity(before) != _identity(os.fstat(descriptor)) or _identity(before) != _identity(path.stat(follow_symlinks=False)):
            raise ValueError("idle conversation changed during read-only reconciliation")
    finally:
        if connection is not None: connection.close()
        os.close(descriptor)
        if lease is not None: lease.release()


def idle_handoff_status(brain, params):
    fields = {"brainId", "storagePath", "successorTurnId", "inputSha256"}
    if (type(params) is not dict or set(params) not in (fields, fields | {"control"})
            or params["brainId"] != brain.brain_id or not _matches(params["successorTurnId"], _ID)
            or not _matches(params["inputSha256"], _SHA) or type(params["storagePath"]) is not str
            or Path(params["storagePath"]).resolve() != Path(brain.engine_path).parent.resolve()):
        raise ValueError("idle handoff status requires its exact resident brain and successor")
    expected = validate_idle_steer(params["control"], brain_id=brain.brain_id) if "control" in params else None
    if expected is not None and (expected["successorTurnId"] != params["successorTurnId"] or expected["inputSha256"] != params["inputSha256"]):
        raise ValueError("idle handoff status changed its original successor")
    result = {"format": "omni-idle-handoff-status", "version": 1, "brainId": brain.brain_id,
        "successorTurnId": params["successorTurnId"], "inputSha256": params["inputSha256"], "found": False}
    with _selected_parent(brain) as (metadata, digest, validate):
        from .idle_speech import validate_completed_idle_speech
        speech = validate_completed_idle_speech(metadata.get("completed_idle_speech", []), brain_id=brain.brain_id)
        cognition = validate_completed_idle_handoffs(metadata.get("completed_idle_handoffs", []), brain_id=brain.brain_id)
        matches = []
        for row in speech:
            if row["version"] == 2: matches.append((row["handoff"]["control"], row, True))
        matches.extend((row["control"], row, False) for row in cognition)
        matches = [(control, row, is_speech) for control, row, is_speech in matches
            if control["successorTurnId"] == params["successorTurnId"] and control["inputSha256"] == params["inputSha256"]]
        if len(matches) > 1: raise ValueError("idle successor has ambiguous selected handoff receipts")
        if matches:
            control, row, is_speech = matches[0]
            if expected is not None and canonical(control) != canonical(expected):
                raise ValueError("idle handoff status differs from its original direction")
            if metadata.get("idle_speech") is not None or metadata.get("ultra_idle_speech") is not None:
                raise ValueError("idle handoff is not a settled selected source boundary")
            if is_speech: _verify_prefix(brain, metadata, row)
            result.update(found=True, control=control,
                receipt=_speech_receipt(brain.brain_id, row, digest) if is_speech else _cognition_receipt(brain.brain_id, row, digest))
        validate()
    return result

