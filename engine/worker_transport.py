"""Serial neural dispatch with a narrow metadata/flags-only control lane."""
import json
import os
import queue
import re
import sys
import threading
import traceback
from collections import deque
from contextlib import nullcontext
from types import BuiltinFunctionType
from stdio_request_admission import (AdmittedRequest, RequestAllocationReceipt, RequestMemoryPressure,
    CONTROL_WORKING_SET_BYTES, SHUTDOWN_FRAME_BYTES, LARGE_REQUEST_BOUND_BYTES, PreAdmittedShutdownFrame,
    decoded_request_bound, decoded_request_bound_spans, request_id_hint, reserve_request_bytes)


_LITERAL_BOUND, _LITERAL_BOUND_CODE = decoded_request_bound, decoded_request_bound.__code__
_SPAN_BOUND, _SPAN_BOUND_CODE = decoded_request_bound_spans, decoded_request_bound_spans.__code__
_SPAN_BOUND_DEFAULTS = _SPAN_BOUND.__defaults__
# The app writes this fixed header before params. This is only a reason to
# decline the optional estimate, never authority to parse or admit a frame.
_MAIN_ACCELERATION_OFF = re.compile(
    rb'\A\{"jsonrpc":"2\.0","id":"[A-Za-z0-9][A-Za-z0-9._-]{0,127}",'
    rb'"method":"[A-Za-z0-9._-]{1,128}","accelerationEnabled":false,"params":').match
_PROFILE_QUERY, _TRACE_QUERY = sys.getprofile, sys.gettrace
_MONITOR = getattr(sys, "monitoring", None)
_GLOBAL_EVENTS = getattr(_MONITOR, "get_events", None)
_LOCAL_EVENTS = getattr(_MONITOR, "get_local_events", None)
_MONITOR_SLOTS = (0, 1, 2, 3, 4, 5)
_LEGACY_OBSERVERS = sys.version_info < (3, 12)
_STOCK_PROFILE_QUERIES = all(type(value) is BuiltinFunctionType and value.__self__ is sys
    and value.__name__ == name for value, name in ((_PROFILE_QUERY, "getprofile"), (_TRACE_QUERY, "gettrace")))
_STOCK_MONITOR_QUERIES = all(type(value) is BuiltinFunctionType and value.__self__ is _MONITOR
    and value.__name__ == name for value, name in ((_GLOBAL_EVENTS, "get_events"), (_LOCAL_EVENTS, "get_local_events")))


class ProtocolLineReader:
    """Bounded OS reads; a daemon never holds CPython's buffered-stdin lock."""
    def __init__(self, descriptor):
        self.descriptor = descriptor
        self.chunks, self.buffered = deque(), 0
        self.reserve_memory = None
        self.line_lease = None
        # None means the remaining chunks need a scan; zero means every
        # buffered byte is already known not to contain a newline. This keeps
        # fragmented large frames linear without another buffer/read-ahead.
        self._known_line_length = 0

    def _line_length(self):
        if self._known_line_length is not None:
            return self._known_line_length
        total = 0
        for chunk, start in self.chunks:
            position = chunk.find(b"\n", start)
            if position >= 0:
                self._known_line_length = total + position - start + 1
                return self._known_line_length
            total += len(chunk) - start
        self._known_line_length = 0
        return 0

    def _take(self, length):
        lease = reserve_request_bytes(self.reserve_memory, length * 2 + 256, "stdio complete raw frame")
        try:
            # Most control frames fit in the first immutable OS chunk. The
            # old one-element parts list/join/popleft/appendleft adds no bytes
            # or ownership: one admitted slice and cursor update are enough.
            if self.chunks and length <= len(self.chunks[0][0]) - self.chunks[0][1]:
                chunk, start = self.chunks[0]
                line = chunk[start:start + length]
                if start + length < len(chunk): self.chunks[0] = (chunk, start + length)
                else: self.chunks.popleft()
            else:
                parts, remaining = [], length
                for chunk, start in self.chunks:
                    count = min(remaining, len(chunk) - start)
                    parts.append(chunk[start:start + count])
                    remaining -= count
                    if not remaining: break
                line = b"".join(parts)
                remaining = length
                while remaining:
                    chunk, start = self.chunks.popleft()
                    count = min(remaining, len(chunk) - start)
                    if start + count < len(chunk): self.chunks.appendleft((chunk, start + count))
                    remaining -= count
            self.buffered -= length
            if self._known_line_length:
                self._known_line_length = (self._known_line_length - length
                    if length < self._known_line_length else None)
            self.line_lease = lease
            return line
        except BaseException:
            if lease is not None: lease.release()
            raise

    def readline(self, size=-1):
        while True:
            length = self._line_length()
            if size > 0 and (not length or length > size) and self.buffered >= size:
                length = size
            if length:
                return self._take(length)
            remaining = max(1, size - self.buffered) if size > 0 else 65536
            count = min(65536, remaining)
            lease = reserve_request_bytes(self.reserve_memory, count * 2 + 256, "stdio OS read chunk")
            try:
                chunk = os.read(self.descriptor, count)
                if chunk:
                    if self._known_line_length == 0:
                        position = chunk.find(b"\n")
                        if position >= 0:
                            self._known_line_length = self.buffered + position + 1
                    self.chunks.append((chunk, 0)); self.buffered += len(chunk)
                    if lease is not None: lease.mark_allocated(len(chunk) * 2 + 256)
            finally:
                if lease is not None: lease.release()
            if not chunk:
                return self._take(self.buffered) if self.buffered else b""

    def discard_line(self, prefix=b""):
        """Discard only the rejected frame; preserve bytes after its newline."""
        self._known_line_length = None
        captured = bytearray(prefix[:4096])
        while True:
            while self.chunks:
                chunk, start = self.chunks.popleft(); self.buffered -= len(chunk) - start
                newline = chunk.find(b"\n", start)
                end = newline + 1 if newline >= 0 else len(chunk)
                if len(captured) < 4096: captured.extend(chunk[start:min(end, start + 4096 - len(captured))])
                if newline >= 0:
                    if newline + 1 < len(chunk):
                        self.chunks.appendleft((chunk, newline + 1)); self.buffered += len(chunk) - newline - 1
                    return bytes(captured)
            chunk = os.read(self.descriptor, 4096)  # covered by retained drain reserve
            if not chunk: return bytes(captured)
            self.chunks.append((chunk, 0)); self.buffered += len(chunk)

    def request_prefix(self):
        parts, remaining = [], 4096
        for chunk, start in self.chunks:
            count = min(remaining, len(chunk) - start)
            parts.append(chunk[start:start + count]); remaining -= count
            if not remaining: break
        return b"".join(parts)


def serve_worker_stdio(worker, stream, send, available_memory, rpc_fault_type,
                       reserve_request_memory=None, request_memory_headroom=None, normal_dispatch_scope=None):
    # The supervisor writes at most one normal RPC at a time. Bound ordinary
    # prefetch too; only the explicit control method bypasses neural dispatch.
    requests = queue.Queue(maxsize=1)
    eof = object()

    def release_queued():
        while True:
            try: item = requests.get_nowait()
            except queue.Empty: return
            if item is not eof:
                _request, receipt = item
                receipt.release()
    if reserve_request_memory is None: reserve_request_memory = getattr(worker, "reserve_stdio_memory", None)
    if request_memory_headroom is None: request_memory_headroom = getattr(worker, "stdio_memory_headroom", None)
    if isinstance(stream, ProtocolLineReader): stream.reserve_memory = reserve_request_memory

    def dispatch(request, receipt, control=False):
        request_id = request.get("id") if isinstance(request, dict) else None
        try:
            response = (worker.dispatch_control(request) if control else worker.dispatch(request))
            if response is not None:
                send(response)
        except rpc_fault_type as error:
            payload = {"code": error.code, "message": error.message}
            if error.data is not None:
                payload["data"] = error.data
            send({"jsonrpc": "2.0", "id": request_id, "error": payload})
        except Exception as error:
            diagnostic = traceback.format_exc()
            sys.stderr.write(diagnostic)
            sys.stderr.flush()
            send({"jsonrpc": "2.0", "id": request_id, "error": {
                "code": -32000, "message": "%s: %s" % (type(error).__name__, error),
                "data": {"traceback": diagnostic[-8000:]}}})
        finally:
            receipt.release()

    def reject_frame(prefix, error):
        cause_class = type(error.__cause__).__name__ if error.__cause__ is not None else type(error).__name__
        if not cause_class.isidentifier() or len(cause_class) > 80: cause_class = "Exception"
        send({"jsonrpc": "2.0", "id": request_id_hint(prefix), "error": {
            "code": -32010, "message": str(error), "data": {"resourcePaused": True,
                "recoverable": True, "frameRejected": True, "inputTruncated": False,
                "workerRestartRequired": False, "causeClass": cause_class,
                "status": getattr(error, "status", {})}}})

    def drain_rejected(prefix=b""):
        discard = getattr(stream, "discard_line", None)
        if callable(discard): return discard(prefix)
        captured = bytearray(prefix[:4096])
        while True:
            part = stream.readline(4096)
            if len(captured) < 4096: captured.extend(part[:4096 - len(captured)])
            if not part or part.endswith(b"\n"): return bytes(captured)

    def read_requests():
        drain_lease = None
        drain_receipt = None
        bound_observer_codes = (read_requests.__code__, _LITERAL_BOUND_CODE, _SPAN_BOUND_CODE)

        def reserved_shutdown(prefix=b"", complete=False):
            if drain_receipt is None or len(prefix) > SHUTDOWN_FRAME_BYTES:
                return None
            # Only this bounded terminal control may borrow the already-held
            # working set; ordinary frames keep their normal allocation gate.
            budget = PreAdmittedShutdownFrame(drain_receipt)
            raw = prefix
            try:
                if not complete and not raw.endswith(b"\n"):
                    remaining = SHUTDOWN_FRAME_BYTES - len(raw)
                    if isinstance(stream, ProtocolLineReader):
                        previous_reserve, previous_line = stream.reserve_memory, stream.line_lease
                        try:
                            # Charge these bounded reads/copies to the held
                            # control budget, not an unaccounted None callback.
                            stream.reserve_memory = budget.reserve
                            raw += stream.readline(remaining)
                        finally:
                            stream.reserve_memory, stream.line_lease = previous_reserve, previous_line
                    else:
                        budget.reserve(remaining * 2 + 256, "pre-admitted shutdown raw read")
                        raw += stream.readline(remaining)
                complete = complete or not raw or raw.endswith(b"\n")
                request = budget.parse(raw) if complete else None
                if request is not None:
                    return request, budget.transfer(), raw, complete
                return None, None, raw, complete
            except (RequestMemoryPressure, ValueError, UnicodeError, RecursionError, MemoryError, OverflowError):
                return None, None, raw, complete
            finally:
                budget.close()

        def queue_shutdown(attempt):
            if attempt is None or attempt[0] is None:
                return False
            request, allocation, _raw, _complete = attempt
            requests.put((AdmittedRequest(request, drain_receipt), allocation))
            return True

        try:
            # Small fixed control/drain working set is reserved before normal
            # work starts, so a rejected large frame never disables its suffix.
            while worker.running and drain_lease is None and reserve_request_memory is not None:
                try:
                    drain_lease = reserve_request_bytes(reserve_request_memory, CONTROL_WORKING_SET_BYTES, "stdio control/drain safety working set")
                except RequestMemoryPressure as error:
                    reject_frame(b"", error)
                    threading.Event().wait(0.25)
            if drain_lease is not None:
                drain_receipt = RequestAllocationReceipt([drain_lease])
            while worker.running:
                available = available_memory()
                limit = max(1, available // 8) if available is not None else None
                if callable(request_memory_headroom):
                    selected = max(0, int(request_memory_headroom())) // 4
                    limit = min(limit, selected) if limit is not None else selected
                if limit is not None: limit = max(1, limit)
                try:
                    raw = stream.readline(limit + 1) if limit is not None else stream.readline()
                except (RequestMemoryPressure, MemoryError, OverflowError) as error:
                    attempt = reserved_shutdown()
                    if queue_shutdown(attempt): return
                    if attempt is not None and not attempt[2]: break
                    if attempt is None: prefix = drain_rejected()
                    elif attempt[3]: prefix = attempt[2][:4096]
                    else: prefix = drain_rejected(attempt[2][:4096])
                    reject_frame(prefix, error); continue
                if not raw:
                    break
                raw_lease = getattr(stream, "line_lease", None)
                if isinstance(stream, ProtocolLineReader): stream.line_lease = None
                if limit is not None and len(raw) > limit:
                    attempt = reserved_shutdown(raw, raw.endswith(b"\n"))
                    if queue_shutdown(attempt):
                        if raw_lease is not None: RequestAllocationReceipt([raw_lease]).release()
                        return
                    if attempt is not None: raw = attempt[2]
                    prefix = raw[:4096] if raw.endswith(b"\n") else drain_rejected(raw[:4096])
                    reject_frame(prefix, RequestMemoryPressure("request frame exceeds the selected-budget protocol envelope"))
                    if raw_lease is not None: RequestAllocationReceipt([raw_lease]).release()
                    continue
                try:
                    decode_lease = None
                    bound = decoded_request_bound
                    # The raw-read/copy callbacks have finished. Check this
                    # actual thread and the literal scanner only now, before
                    # considering the bounded native skips.
                    use_spans = False
                    if (type(raw) is bytes and len(raw) >= LARGE_REQUEST_BOUND_BYTES
                            and type(stream) is ProtocolLineReader
                            and bound is _LITERAL_BOUND and bound.__code__ is _LITERAL_BOUND_CODE
                            and decoded_request_bound_spans is _SPAN_BOUND
                            and _SPAN_BOUND.__code__ is _SPAN_BOUND_CODE
                            and _SPAN_BOUND.__defaults__ is _SPAN_BOUND_DEFAULTS
                            and _STOCK_PROFILE_QUERIES
                            and sys.getprofile is _PROFILE_QUERY and sys.gettrace is _TRACE_QUERY
                            and _PROFILE_QUERY() is None and _TRACE_QUERY() is None
                            and _MAIN_ACCELERATION_OFF(raw) is None):
                        # Inline: don't enter an additional Python verifier
                        # before checking for its own local observers.
                        if _LEGACY_OBSERVERS:
                            use_spans = getattr(sys, "monitoring", None) is None
                        elif (_STOCK_MONITOR_QUERIES and getattr(sys, "monitoring", None) is _MONITOR
                                and _MONITOR.get_events is _GLOBAL_EVENTS and _MONITOR.get_local_events is _LOCAL_EVENTS):
                            use_spans = True
                            for slot in _MONITOR_SLOTS:
                                if _GLOBAL_EVENTS(slot):
                                    use_spans = False
                                    break
                                for code in bound_observer_codes:
                                    if _LOCAL_EVENTS(slot, code):
                                        use_spans = False
                                        break
                                if not use_spans:
                                    break
                    if use_spans:
                        try:
                            bound_size = _SPAN_BOUND(raw)
                        except MemoryError:
                            # Optional fixed-size scratch isn't required by
                            # the protocol and can't change its admission.
                            bound_size = bound(raw)
                    else:
                        bound_size = bound(raw)
                    decode_lease = reserve_request_bytes(reserve_request_memory, bound_size, "stdio decoded request")
                    request = json.loads(raw.decode("utf-8"))
                except RequestMemoryPressure as error:
                    attempt = reserved_shutdown(raw, True)
                    if queue_shutdown(attempt):
                        if raw_lease is not None: RequestAllocationReceipt([raw_lease]).release()
                        return
                    reject_frame(raw[:4096], error)
                    if raw_lease is not None: RequestAllocationReceipt([raw_lease]).release()
                    continue
                except (ValueError, UnicodeError, RecursionError, MemoryError) as error:
                    RequestAllocationReceipt([raw_lease, decode_lease]).release()
                    send({"jsonrpc": "2.0", "id": None, "error": {
                        "code": -32700, "message": "parse error: %s" % error}})
                    continue
                receipt = RequestAllocationReceipt([raw_lease, decode_lease])
                if isinstance(request, dict): request = AdmittedRequest(request, receipt)
                if isinstance(request, dict) and request.get("method") in {"cancel_inline_generation", "steer_chat", "steer_best_work", "steer_agent_best_work", "chat_self_wait", "idle_speech_steer", "idle_speech_presentation", "idle_speech_handoff_status", "idle_output_receive_control", "chat_output_receive_control", "suspend_chat", "instance_status", "inherited_execution_presentation", "resolve_codec_runtime", "cancel_artifact_request", "observe_chat_action", "authorize_inline_imagination", "inline_generation_status", "claim_inherited_imagination", "read_inherited_imagination_result", "copy_inherited_imagination_artifact", "router_activity_control", "decoder_execution_status", "decoder_execution_stop", "cached_decoder_execution_status", "cached_decoder_execution_stop", "native_operation_auto_status", "native_operation_auto_plans", "native_operation_auto_stop", "mcp_sampling_enqueue", "mcp_sampling_status", "mcp_sampling_cancel", "mcp_sampling_consume", "enqueue_live_observation", "cancel_weight_inspection", "enqueue_exact_memory_context", "cancel_exact_memory_context"}:
                    # dispatch_control validates the exact ownership tuple and
                    # cannot execute/load/save a brain or alter chat cancellation.
                    dispatch(request, receipt, control=True)
                else:
                    retire_private = getattr(worker, "retire_private_native_work", None)
                    if callable(retire_private): retire_private()
                    reserve = getattr(worker, "reserve_chat_steering", None)
                    if isinstance(request, dict) and request.get("method") in {"chat", "resume_chat", "resume_inherited_chat"} and callable(reserve):
                        try:
                            reserve(request)
                        except rpc_fault_type as error:
                            send({"jsonrpc": "2.0", "id": request.get("id"), "error": {
                                "code": error.code, "message": error.message}})
                            receipt.release()
                            continue
                    requests.put((request, receipt))
        finally:
            retire_private = getattr(worker, "retire_private_native_work", None)
            if callable(retire_private): retire_private()
            if drain_receipt is not None: drain_receipt.release()
            if worker.running: requests.put(eof)
            else: release_queued()

    reader = threading.Thread(target=read_requests, name="omni-stdio-control", daemon=True)
    reader.start()
    try:
        while worker.running:
            try:
                item = requests.get_nowait()
            except queue.Empty:
                private_step = getattr(worker, "step_private_native_work", None)
                if callable(private_step) and private_step():
                    continue
                item = requests.get()
            if item is eof:
                break
            request, receipt = item
            with (nullcontext() if normal_dispatch_scope is None else normal_dispatch_scope(request, reader)):
                dispatch(request, receipt)
    finally:
        release_queued()
