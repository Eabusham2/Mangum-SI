"""Bounded transport for an actual retained committed chat result.

This module never issues result ownership.  The separately owned custody
module must lend its exact private source before a wire or flags-only receive
decision can exist.  Unrelated JSON-RPC replies keep their ordinary framing.
"""
from contextlib import contextmanager
import base64
import json
import re
import sys
import threading
import weakref


_KEY = object()
_ISSUED = weakref.WeakSet()
_RETIREMENTS = []
_LOCK = threading.RLock()
_WAITING = {}
_CHUNK = 32768
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
_RECEIVE_ID = re.compile(r"[a-f0-9]{32}\Z")
_SHA = re.compile(r"[a-f0-9]{64}\Z")


def _canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(",", ":"), allow_nan=False).encode("utf8")


def _source_module():
    # Health/control/legacy results must not import neural custody or acquire
    # a brain merely because Worker._send checks for a special result owner.
    module = sys.modules.get(__package__ + ".chat_output_custody")
    if (module is None or not hasattr(module, "ChatOutputWireSource")
            or not hasattr(module, "ChatOutputDeliveryPending")
            or not callable(getattr(module, "chat_output_wire_source", None))):
        return None
    return module


def is_chat_output_pending(error):
    module = _source_module()
    return module is not None and type(error) is module.ChatOutputDeliveryPending


def _require_source(source, *, control_worker=None):
    module = _source_module()
    if module is None or type(source) is not module.ChatOutputWireSource:
        raise ValueError("chat wire requires its actual issued result source")
    if control_worker is None:
        source.require()
    else:
        source.require_control(control_worker)


def retry_chat_output_wire_cleanup(source):
    """One finite pass, restricted to this actual original result owner."""
    _require_source(source)
    with _LOCK:
        pending = tuple(allocation for allocation in _RETIREMENTS
            if type(allocation) is _ChatWireAllocation and allocation in _ISSUED
            and source.same_owner(allocation.source))
    for allocation in pending:
        allocation.close()
        with _LOCK:
            if allocation in _RETIREMENTS:
                _RETIREMENTS.remove(allocation)


def _retain(allocation):
    if type(allocation) is not _ChatWireAllocation or allocation not in _ISSUED:
        raise ValueError("chat wire retirement has no actual allocation owner")
    with _LOCK:
        if allocation not in _RETIREMENTS:
            _RETIREMENTS.append(allocation)


class _WaitingChatWire:
    def __init__(self, source):
        _require_source(source)
        if (type(source.request_id) is not str or not _ID.fullmatch(source.request_id)
                or type(source.body) is not bytes or type(source.body_raw_sha256) is not str
                or not _SHA.fullmatch(source.body_raw_sha256)):
            raise ValueError("chat wire changed its exact request/body identity")
        self.source, self.request_id = source, source.request_id
        self.worker, self.body, self.digest = source.worker, source.body, source.body_raw_sha256
        self.target = _canonical(source.target)
        self.event, self.control, self.active = threading.Event(), None, True
        with _LOCK:
            if self.request_id in _WAITING:
                raise ValueError("another committed chat body owns this RPC wire")
            _WAITING[self.request_id] = self

    def begin(self):
        return {"format": "omni-chat-output-receive", "version": 1,
            "phase": "begin", "requestId": self.request_id,
            "delivery": dict(self.source.target), "bodyBytes": len(self.body),
            "bodyRawSha256": self.digest}

    def offer(self, worker, value):
        fields = {"format", "version", "phase", "requestId", "delivery",
            "bodyBytes", "bodyRawSha256", "receiveId", "status"}
        with _LOCK:
            _require_source(self.source, control_worker=worker)
            if (not self.active or _WAITING.get(self.request_id) is not self
                    or worker is not self.worker
                    or self.source.request_id != self.request_id or self.source.body is not self.body
                    or self.source.body_raw_sha256 != self.digest
                    or _canonical(self.source.target) != self.target
                    or type(value) is not dict or set(value) != fields
                    or value["format"] != "omni-chat-output-receive"
                    or type(value["version"]) is not int or value["version"] != 1
                    or value["phase"] != "control" or value["requestId"] != self.request_id
                    or _canonical(value["delivery"]) != self.target
                    or type(value["bodyBytes"]) is not int or value["bodyBytes"] != len(self.body)
                    or value["bodyRawSha256"] != self.digest
                    or type(value["receiveId"]) is not str or not _RECEIVE_ID.fullmatch(value["receiveId"])
                    or value["status"] not in ("ready", "denied")):
                raise ValueError("chat receive control lacks its exact waiting result source")
            frozen = {**value, "delivery": dict(value["delivery"])}
            if self.control is not None and _canonical(self.control) != _canonical(frozen):
                raise ValueError("chat wire already has another receive decision")
            self.control = frozen
            self.event.set()
            return {"format": "omni-chat-output-receive-control-ack", "version": 1,
                "requestId": self.request_id, "receiveId": value["receiveId"], "status": "requested"}

    def wait(self):
        # No stdout lock, neural work, or timeout-based result discard while
        # the real Main process obtains its own host allocation lease.
        self.event.wait()
        _require_source(self.source)
        with _LOCK:
            if not self.active or self.control is None:
                raise ValueError("chat wire lost its exact receive decision")
            if self.control["status"] != "ready":
                raise RuntimeError("Main refused chat receive RAM; the original result remains retained")
            return self.control["receiveId"]

    def close(self):
        with _LOCK:
            self.active = False
            if _WAITING.get(self.request_id) is self:
                _WAITING.pop(self.request_id)


def offer_chat_output_receive(worker, value):
    if type(value) is not dict or type(value.get("requestId")) is not str:
        raise ValueError("chat receive control requires its exact waiting RPC")
    with _LOCK:
        waiting = _WAITING.get(value["requestId"])
    if type(waiting) is not _WaitingChatWire:
        raise ValueError("chat receive control has no actual waiting source")
    return waiting.offer(worker, value)


class _ChatWireAllocation:
    def __init__(self, key, source):
        if key is not _KEY:
            raise ValueError("chat wire allocation has no private source issuer")
        _require_source(source)
        self.source, self.lease = source, None
        self.observed, self.allocated = 0, False
        _ISSUED.add(self)
        self.lease = source.policy.reserve_ram(524288, "committed chat bounded wire transfer")
        try:
            _require_source(source)
        except BaseException:
            try:
                self.close()
            except BaseException:
                _retain(self)
            raise

    def _write_line(self, stream, params):
        line = _canonical({"jsonrpc": "2.0", "method": "chat_output_receive", "params": params}) + b"\n"
        held = sys.getsizeof(line) + sys.getsizeof(params) + sys.getsizeof(params.get("dataBase64", ""))
        self.observed = max(self.observed, held)
        binary = getattr(stream, "buffer", None)
        for offset in range(0, len(line), _CHUNK):
            part = memoryview(line)[offset:offset + _CHUNK] if binary is not None else line[offset:offset + _CHUNK].decode("ascii")
            position = 0
            while position < len(part):
                piece = part[position:]
                self.observed = max(self.observed, held + sys.getsizeof(part) + sys.getsizeof(piece))
                count = (binary if binary is not None else stream).write(piece)
                if type(count) is not int or count <= 0 or count > len(part) - position:
                    raise OSError("chat stdout did not acknowledge exact bounded frame bytes")
                position += count
        (binary if binary is not None else stream).flush()

    def write(self, stream, lock):
        _require_source(self.source)
        waiting = _WaitingChatWire(self.source)
        try:
            with lock:
                self._write_line(stream, waiting.begin())
            receive_id = waiting.wait()
            with lock:
                for offset in range(0, len(waiting.body), _CHUNK):
                    _require_source(self.source)
                    chunk = memoryview(waiting.body)[offset:offset + _CHUNK]
                    self._write_line(stream, {"format": "omni-chat-output-receive", "version": 1,
                        "phase": "chunk", "requestId": waiting.request_id, "receiveId": receive_id,
                        "offset": offset, "dataBase64": base64.b64encode(chunk).decode("ascii")})
                _require_source(self.source)
                self._write_line(stream, {"format": "omni-chat-output-receive", "version": 1,
                    "phase": "end", "requestId": waiting.request_id, "receiveId": receive_id,
                    "bodyBytes": len(waiting.body), "bodyRawSha256": waiting.digest})
        finally:
            waiting.close()

    def close(self):
        if self not in _ISSUED:
            raise ValueError("chat wire cannot retire another allocation")
        if self.lease is None:
            return
        if not self.allocated and self.observed:
            self.lease.mark_allocated(self.observed)
            self.allocated = True
        self.lease.release()
        self.lease = None


@contextmanager
def chat_output_wire(message):
    module = _source_module()
    result = message.get("result") if type(message) is dict else None
    marker = type(result) is dict and ("chatDelivery" in result
        or result.get("format") == "omni-chat-result-delivery-ack")
    if module is None:
        if marker:
            raise ValueError("serialized chat delivery metadata cannot issue result ownership")
        yield None
        return
    with module.chat_output_wire_source(message) as source:
        if source is None:
            if marker:
                raise ValueError("chat delivery body has no actual retained result owner")
            yield None
            return
        allocation = None
        try:
            _require_source(source)
            source.prepare_wire()
            allocation = _ChatWireAllocation(_KEY, source)
            yield allocation
        except BaseException as error:
            if isinstance(error, module.ChatOutputDeliveryPending):
                raise
            raise source.pending(error) from error
        finally:
            if allocation is not None:
                try:
                    allocation.close()
                except BaseException as error:
                    _retain(allocation)
                    raise source.pending(error) from error
