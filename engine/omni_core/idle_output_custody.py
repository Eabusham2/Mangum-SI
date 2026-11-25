"""Issued idle-result delivery, not neural replay or a JSON permission.

The immutable canonical body is materialized while the finished session still
holds its output-sized admission. Later stdout writes borrow bounded chunks.
Only a real main-side projection receipt retires the original result.
"""
from contextlib import contextmanager
import base64
import hashlib
import json
from pathlib import Path
import re
import sys
import threading
import weakref


_KEY = object()
_ISSUED = weakref.WeakSet()
_RESULTS = {}
_RETRIES = {}
_SLOT = "_idle_output_delivery"
_LAST = "_idle_output_delivery_receipt"
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
_JOB = re.compile(r"[a-f0-9]{32}\Z")
_SHA = re.compile(r"[a-f0-9]{64}\Z")
_CHUNK = 32768
_WIRE_LOCK = threading.RLock()
_WAITING_WIRES = {}


def _canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf8")


def _target(value, format):
    fields = {"format", "version", "brainId", "originalRequestId", "jobId", "resultSha256"}
    if (type(value) is not dict or set(value) != fields or value["format"] != format
            or type(value["version"]) is not int or value["version"] != 1
            or any(type(value[key]) is not str or not expression.fullmatch(value[key]) for key, expression in
                (("brainId", _ID), ("originalRequestId", _ID), ("jobId", _JOB), ("resultSha256", _SHA)))):
        raise ValueError("idle delivery needs its exact original request/job/digest")
    return value


class IdleOutputDeliveryPending(RuntimeError):
    def __init__(self, owner, cause):
        self.retirement_owner, self.committed = owner, True
        self.data = {"outputDeliveryPending": True, "recoverable": True, "sourcePreserved": True,
            "committed": True, "cognitionRepeated": False, "delivery": dict(owner.target)}
        super().__init__("committed idle output retains its exact delivery: " + type(cause).__name__ + ": " + str(cause)[:256])


class IdleOutputCustodian:
    def __init__(self, key, session, result):
        from .idle_speech import IdleSpeechSession, _SESSIONS, LIVE_SLOT
        if (key is not _KEY or type(session) is not IdleSpeechSession or session not in _SESSIONS
                or session.brain.__dict__.get(LIVE_SLOT) is not session or session.phase != "finishing"
                or session.completion is None or not session.completion._global_committed
                or session._output_materialization_lease is None or session._output_materialization_allocated
                or session._output_materialization_policy is not session.brain.resource_policy
                or session.handoff is None or session.handoff.method != "idle_cycle"
                or type(result) is not dict or result.get("actions") is not session.actions
                or result.get("trace") is not session.trace or result.get("brainId") != session.brain.brain_id):
            raise ValueError("idle delivery requires its actual committed speech result")
        session.handoff.require_session(session)
        if session.brain.__dict__.get(_SLOT) is not None:
            raise ValueError("an original idle result still owns delivery")
        self.session, self.brain, self.policy, self.result = session, session.brain, session.brain.resource_policy, result
        self.brain_id, self.thread = self.brain.brain_id, threading.get_ident()
        self.receipt = session.completion.receipt
        self.receipt_sha256 = hashlib.sha256(_canonical(self.receipt)).hexdigest()
        # This is inside the actual session's pending output-sized reservation,
        # not a future wire allocation being prematurely marked as resident.
        raw = _canonical(result)
        self.target = {"format": "omni-idle-speech-result-delivery", "version": 1, "brainId": self.brain_id,
            "originalRequestId": session.handoff.request_id, "jobId": session.continuation["jobId"],
            "resultSha256": hashlib.sha256(raw).hexdigest()}
        _target(self.target, "omni-idle-speech-result-delivery")
        self.body = raw[:-1] + b',"idleDelivery":' + _canonical(self.target) + b"}"
        self.body_raw_sha256 = hashlib.sha256(self.body).hexdigest()
        self._body, self._target_bytes = self.body, _canonical(self.target)
        result["idleDelivery"] = dict(self.target)
        self.active, self.retirements, self.retry = True, [], None
        _ISSUED.add(self)
        _RESULTS[id(result)] = self
        self.brain.__dict__[_SLOT] = self

    def require(self):
        if (self not in _ISSUED or not self.active or threading.get_ident() != self.thread
                or self.brain.__dict__.get(_SLOT) is not self or self.brain.brain_id != self.brain_id
                or self.brain.resource_policy is not self.policy
                or self.body is not self._body or _canonical(self.target) != self._target_bytes
                or hashlib.sha256(_canonical(self.receipt)).hexdigest() != self.receipt_sha256
                or not self.session.completion._global_committed):
            raise ValueError("idle output delivery lost its actual original owner")

    def retry_cleanup(self):
        self.require()
        while self.retirements:
            self.retirements[0].close(); self.retirements.pop(0)

    def prepare(self):
        self.retry_cleanup()
        # Only retirement of this already-committed owner's buffers remains.
        # No forward, cognition, clock advancement, save or Load is invoked.
        self.session._acknowledge_output_materialization()
        self.session.close(committed=True)

    def pending(self, cause):
        return IdleOutputDeliveryPending(self, cause)


def issue_idle_output(session, result):
    return IdleOutputCustodian(_KEY, session, result)


def require_no_pending_idle_output(brain):
    owner = brain.__dict__.get(_SLOT)
    if owner is None: return
    if type(owner) is not IdleOutputCustodian or owner.brain is not brain:
        raise ValueError("idle delivery slot contains no issued result owner")
    owner.require()
    raise owner.pending(RuntimeError("receive the original result before another idle pass"))


def _selected(brain, params, format):
    if type(params) is not dict or set(params) != {"format", "version", "brainId", "storagePath", "originalRequestId", "jobId", "resultSha256"}:
        raise ValueError("idle delivery request has unknown source fields")
    value = _target({key: item for key, item in params.items() if key != "storagePath"}, format)
    if (value["brainId"] != brain.brain_id or type(params["storagePath"]) is not str
            or Path(params["storagePath"]).resolve() != Path(brain.engine_path).parent.resolve()):
        raise ValueError("idle delivery request changed its loaded source")
    expected = {**value, "format": "omni-idle-speech-result-delivery"}
    return expected


def retry_idle_output(brain, params, request_id):
    target = _selected(brain, params, "omni-idle-speech-result-delivery")
    if type(request_id) is not str or not _ID.fullmatch(request_id):
        raise ValueError("idle delivery retry has no actual serial RPC identity")
    owner = brain.__dict__.get(_SLOT)
    if type(owner) is not IdleOutputCustodian or owner.brain is not brain:
        raise ValueError("idle delivery retry has no original retained result")
    owner.require()
    if target != owner.target: raise ValueError("idle delivery retry selected another original result")
    try: owner.prepare()
    except BaseException as error: raise owner.pending(error) from error
    if owner.retry is not None: _RETRIES.pop(id(owner.retry[0]), None)
    result = {**owner.target, "format": "omni-idle-speech-result-delivery-ack", "result": owner.result}
    owner.retry = result, request_id
    _RETRIES[id(result)] = owner
    return result


def acknowledge_idle_output(brain, params):
    target = _selected(brain, params, "omni-idle-speech-result-receipt")
    owner = brain.__dict__.get(_SLOT)
    if owner is None:
        if brain.__dict__.get(_LAST) != target: raise ValueError("idle receipt has no exact original result")
    else:
        if type(owner) is not IdleOutputCustodian or owner.brain is not brain:
            raise ValueError("idle receipt has no issued result owner")
        owner.require()
        if owner.target != target: raise ValueError("idle receipt acknowledges another result")
        owner.prepare()
        _RESULTS.pop(id(owner.result), None)
        if owner.retry is not None: _RETRIES.pop(id(owner.retry[0]), None)
        brain.__dict__[_LAST] = dict(target)
        brain.__dict__.pop(_SLOT)
        owner.active = False
        owner.body = owner._body = b""
        owner.result = owner.retry = owner.session = None
    return {**target, "format": "omni-idle-speech-result-receipt-ack", "retired": True}


class _WaitingWire:
    """One actual wire's flags-only Main receive decision, never neural work."""
    def __init__(self, owner, request_id):
        owner.require()
        if type(request_id) is not str or not _ID.fullmatch(request_id):
            raise ValueError("idle wire has no actual RPC identity")
        self.owner, self.request_id = owner, request_id
        self.worker = owner.session.handoff.worker
        self.body, self.digest = owner.body, owner.body_raw_sha256
        self.target = _canonical(owner.target)
        self.event, self.control, self.active = threading.Event(), None, True
        with _WIRE_LOCK:
            if request_id in _WAITING_WIRES: raise ValueError("another idle body already owns this RPC wire")
            _WAITING_WIRES[request_id] = self

    def begin(self):
        return {"format": "omni-idle-output-receive", "version": 1, "phase": "begin", "requestId": self.request_id,
            "delivery": dict(self.owner.target), "bodyBytes": len(self.body), "bodyRawSha256": self.digest}

    def offer(self, worker, value):
        expected = {"format", "version", "phase", "requestId", "delivery", "bodyBytes", "bodyRawSha256", "receiveId", "status"}
        with _WIRE_LOCK:
            owner = self.owner
            if (not self.active or _WAITING_WIRES.get(self.request_id) is not self or worker is not self.worker
                    or worker.worker_role != "neural" or worker.brains.get(owner.brain_id) is not owner.brain
                    or type(owner) is not IdleOutputCustodian or owner not in _ISSUED or not owner.active
                    or owner.brain.__dict__.get(_SLOT) is not owner or owner.brain.resource_policy is not owner.policy
                    or owner.body is not self.body or owner.body is not owner._body or _canonical(owner.target) != self.target
                    or type(value) is not dict or set(value) != expected
                    or value["format"] != "omni-idle-output-receive" or type(value["version"]) is not int or value["version"] != 1
                    or value["phase"] != "control" or value["requestId"] != self.request_id
                    or _canonical(_target(value["delivery"], "omni-idle-speech-result-delivery")) != self.target
                    or type(value["bodyBytes"]) is not int or value["bodyBytes"] != len(self.body)
                    or value["bodyRawSha256"] != self.digest
                    or type(value["receiveId"]) is not str or not _JOB.fullmatch(value["receiveId"])
                    or value["status"] not in ("ready", "denied")):
                raise ValueError("idle receive control has no exact issued waiting wire/source")
            frozen = {**value, "delivery": dict(value["delivery"])}
            if self.control is not None and _canonical(self.control) != _canonical(frozen):
                raise ValueError("idle wire already has another receive decision")
            self.control = frozen
            self.event.set()
            return {"format": "omni-idle-output-receive-control-ack", "version": 1,
                "requestId": self.request_id, "receiveId": value["receiveId"], "status": "requested"}

    def wait(self):
        # Waiting owns no stdout lock: the real stdin control thread can emit
        # its tiny acknowledgement. No timeout discards a committed result.
        self.event.wait()
        self.owner.require()
        with _WIRE_LOCK:
            if not self.active or self.control is None: raise ValueError("idle wire lost its exact receive decision")
            if self.control["status"] != "ready": raise RuntimeError("Main refused the actual idle receive allocation; output is retained")
            return self.control["receiveId"]

    def close(self):
        with _WIRE_LOCK:
            self.active = False
            if _WAITING_WIRES.get(self.request_id) is self: _WAITING_WIRES.pop(self.request_id)


def offer_idle_output_receive(worker, value):
    if type(value) is not dict or type(value.get("requestId")) is not str:
        raise ValueError("idle receive control requires its actual waiting RPC")
    with _WIRE_LOCK: waiting = _WAITING_WIRES.get(value["requestId"])
    if type(waiting) is not _WaitingWire: raise ValueError("idle receive control has no actual waiting wire")
    return waiting.offer(worker, value)


class _WireAllocation:
    def __init__(self, owner, prefix, suffix, request_id):
        self.owner, self.prefix, self.suffix = owner, prefix, suffix
        self.request_id = request_id
        self.lease, self.observed, self.allocated = None, 0, False
        self.lease = owner.policy.reserve_ram(262144 + len(prefix) * 16 + len(suffix) * 16,
            "idle exact result bounded wire transfer")
        self.observed = sys.getsizeof(prefix) + sys.getsizeof(suffix)
        try: owner.require()
        except BaseException:
            try: self.close()
            except BaseException: owner.retirements.append(self)
            raise

    def _write_line(self, stream, params):
        line = _canonical({"jsonrpc": "2.0", "method": "idle_output_receive", "params": params}) + b"\n"
        held = sys.getsizeof(line) + sys.getsizeof(params) + sys.getsizeof(params.get("dataBase64", ""))
        self.observed = max(self.observed, held)
        binary = getattr(stream, "buffer", None)
        for start in range(0, len(line), _CHUNK):
            part = memoryview(line)[start:start + _CHUNK] if binary is not None else line[start:start + _CHUNK].decode("ascii")
            position = 0
            while position < len(part):
                piece = part[position:]
                self.observed = max(self.observed, held + sys.getsizeof(part) + sys.getsizeof(piece))
                count = (binary if binary is not None else stream).write(piece)
                if type(count) is not int or count <= 0 or count > len(part) - position:
                    raise OSError("idle stdout did not acknowledge its exact bounded frame bytes")
                position += count
        (binary if binary is not None else stream).flush()

    def write(self, stream, lock):
        waiting = _WaitingWire(self.owner, self.request_id)
        try:
            with lock: self._write_line(stream, waiting.begin())
            receive_id = waiting.wait()
            # All body frames are bounded ordinary protocol lines. The whole
            # body sequence cannot be interleaved, but no lock was held while
            # waiting for actual Main allocation admission.
            with lock:
                for offset in range(0, len(self.owner.body), _CHUNK):
                    self.owner.require()
                    chunk = memoryview(self.owner.body)[offset:offset + _CHUNK]
                    self._write_line(stream, {"format": "omni-idle-output-receive", "version": 1, "phase": "chunk",
                        "requestId": self.request_id, "receiveId": receive_id, "offset": offset,
                        "dataBase64": base64.b64encode(chunk).decode("ascii")})
                self.owner.require()
                self._write_line(stream, {"format": "omni-idle-output-receive", "version": 1, "phase": "end",
                    "requestId": self.request_id, "receiveId": receive_id, "bodyBytes": len(self.owner.body),
                    "bodyRawSha256": waiting.digest})
        finally: waiting.close()

    def close(self):
        if self.lease is None: return
        if not self.allocated and self.observed:
            self.lease.mark_allocated(self.observed)
            self.allocated = True
        self.lease.release()
        self.lease = None


@contextmanager
def idle_output_wire(message):
    owner = None
    result = message.get("result") if type(message) is dict else None
    if type(result) is dict:
        candidate = _RESULTS.get(id(result))
        if candidate is not None and candidate.result is result:
            owner = candidate
            if message.get("id") != owner.target["originalRequestId"]:
                raise ValueError("idle result changed its original RPC identity")
            prefix, suffix = b'{"jsonrpc":"2.0","id":' + _canonical(message["id"]) + b',"result":', b"}\n"
        else:
            candidate = _RETRIES.get(id(result))
            if candidate is not None and candidate.retry[0] is result:
                owner = candidate
                if message.get("id") != owner.retry[1]: raise ValueError("idle retry changed its actual serial RPC identity")
                header = {key: item for key, item in result.items() if key != "result"}
                prefix = b'{"jsonrpc":"2.0","id":' + _canonical(message["id"]) + b',"result":' + _canonical(header)[:-1] + b',"result":'
                suffix = b"}}\n"
            elif "idleDelivery" in result or result.get("format") == "omni-idle-speech-result-delivery-ack":
                raise ValueError("serialized idle metadata cannot issue result delivery custody")
    if owner is None:
        yield None
        return
    allocation = None
    try:
        owner.prepare()
        allocation = _WireAllocation(owner, prefix, suffix, message["id"])
        yield allocation
    except BaseException as error:
        if isinstance(error, IdleOutputDeliveryPending): raise
        raise owner.pending(error) from error
    finally:
        if allocation is not None:
            try: allocation.close()
            except BaseException as error:
                owner.retirements.append(allocation)
                raise owner.pending(error) from error
