"""Exact current-turn memory handoff, independent of the neural runtime.

The reader only queues immutable metadata/flags. A response claiming admission
is sent by ExactMemoryAdmission.commit after the actual writer retains tokens.
"""
from __future__ import annotations

import json
import re
import threading
import weakref
from collections import deque


EXACT_MEMORY_ENQUEUE = "enqueue_exact_memory_context"
EXACT_MEMORY_CANCEL = "cancel_exact_memory_context"
EXACT_MEMORY_CONTROLS = frozenset({EXACT_MEMORY_ENQUEUE, EXACT_MEMORY_CANCEL})
TRANSFER_FORMAT = "omni-memory-exact-context-transfer-v1"
SOURCE_FORMAT = "omni-memory-exact-context-jsonl-1"
TRANSFER_FIELDS = {"format", "brainId", "streamId", "neuralActionId", "requestId", "snapshotId",
    "snapshotSha256", "capturedBytes", "encodedBytes", "encodingSha256", "stageId", "fileIdentity"}
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
_SHA = re.compile(r"[a-f0-9]{64}\Z")
_ACTION = re.compile(r"[a-f0-9]{32}\Z")
_STAGE = re.compile(r"[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}\Z")


def checked_transfer(value, owner):
    if not isinstance(value, dict) or set(value) != TRANSFER_FIELDS or value.get("format") != TRANSFER_FORMAT:
        raise ValueError("invalid exact memory transfer metadata")
    if (value.get("brainId"), value.get("streamId")) != owner[:2]:
        raise ValueError("exact memory transfer has another brain/turn owner")
    for key in ("brainId", "streamId", "requestId", "snapshotId"):
        if not isinstance(value[key], str) or not _ID.fullmatch(value[key]):
            raise ValueError("invalid exact memory source identity")
    if not isinstance(value["neuralActionId"], str) or not _ACTION.fullmatch(value["neuralActionId"]):
        raise ValueError("invalid exact memory native action")
    if any(not isinstance(value[key], str) or not _SHA.fullmatch(value[key]) for key in ("snapshotSha256", "encodingSha256")):
        raise ValueError("invalid exact memory byte commitment")
    if not isinstance(value["stageId"], str) or not _STAGE.fullmatch(value["stageId"]):
        raise ValueError("exact memory stage must be a bootstrap-relative identity")
    if any(type(value[key]) is not int or not 0 <= value[key] <= (1 << 53) - 1 for key in ("capturedBytes", "encodedBytes")) or not value["encodedBytes"]:
        raise ValueError("invalid exact memory byte coverage")
    identity = value["fileIdentity"]
    if (not isinstance(identity, dict) or set(identity) != {"device", "inode", "size"}
            or any(not isinstance(identity[key], str) or not re.fullmatch(r"(?:0|[1-9][0-9]{0,39})", identity[key]) for key in ("device", "inode"))
            or type(identity["size"]) is not int or identity["size"] != value["encodedBytes"]):
        raise ValueError("invalid exact memory staging file identity")
    # Reader-owned immutable copy only; never an open file, tensor or callback.
    return json.loads(json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")))


class ExactMemoryRequest:
    def __init__(self, rpc_id, source, allocation):
        self.rpc_id, self.source, self.allocation = rpc_id, source, allocation
        self.cancelled = threading.Event()
        self.terminal = False

    def release(self):
        allocation, self.allocation = self.allocation, None
        if allocation is not None:
            allocation.release()


class ExactMemoryInbox:
    def __init__(self, brain_id, turn_id, request_id, send, current):
        self.owner = (brain_id, turn_id, request_id)
        self.send, self.current = send, current
        self.pending, self.entries, self.actions = deque(), {}, {}
        self.lock, self.closed = threading.RLock(), False

    def register(self, action_id, action):
        if not isinstance(action, dict) or action.get("kind") != "tool":
            return
        if not isinstance(action_id, str) or not _ACTION.fullmatch(action_id):
            raise ValueError("invalid emitted exact memory action identity")
        arguments = action.get("arguments", {})
        if not isinstance(arguments, dict):
            raise ValueError("emitted exact memory action has no operands")
        direct_memory = action.get("toolId") == "system.memory"
        if direct_memory and action.get("action") in {"capture", "context"} and arguments.get("mode", "auto") == "partial":
            return
        snapshot = arguments.get("snapshotId") if direct_memory and action.get("action") == "context" else None
        with self.lock:
            if not self.closed:
                # An emitted custom tool can resolve to a nested memory call.
                # This records only its actual parent identity, not permission
                # or a claim that this outer action directly reads memory.
                # Main's live outer+nested authorization owns that attestation.
                self.actions[action_id] = snapshot

    def has_pending(self):
        with self.lock:
            return not self.closed and bool(self.pending) and self.current()

    def offer(self, request, allocation):
        if allocation is None:
            raise ValueError("exact memory control needs its ordinary admitted metadata allocation")
        source = checked_transfer(request.get("params"), self.owner)
        with self.lock:
            if self.closed or not self.current():
                raise ValueError("exact memory turn has retired")
            action = source["neuralActionId"]
            if action not in self.actions or self.actions[action] not in (None, source["snapshotId"]):
                raise ValueError("exact memory source has no matching emitted memory action")
            if source["requestId"] in self.entries:
                raise ValueError("exact memory request is already owned; it was not replayed")
            item = ExactMemoryRequest(request.get("id"), source, allocation)
            self.entries[source["requestId"]] = item
            self.pending.append(item)
            return item  # Not an admission/use ACK.

    def take(self):
        with self.lock:
            if self.closed or not self.current() or not self.pending:
                return None
            return self.pending.popleft()

    def is_current(self, item):
        with self.lock:
            return (not self.closed and not item.terminal and not item.cancelled.is_set()
                and self.entries.get(item.source["requestId"]) is item and self.current())

    def cancel(self, params):
        if (not isinstance(params, dict) or set(params) != {"brainId", "streamId", "requestId", "neuralActionId"}
                or (params.get("brainId"), params.get("streamId")) != self.owner[:2]):
            raise ValueError("invalid exact memory cancellation owner")
        with self.lock:
            item = self.entries.get(params.get("requestId"))
            if item is None or item.source["neuralActionId"] != params.get("neuralActionId"):
                return {"requested": False, "terminal": True}
            if not item.terminal:
                item.cancelled.set()
            return {"requested": not item.terminal, "terminal": item.terminal}

    def finish(self, item, *, result=None, error=None):
        with self.lock:
            if item.terminal:
                return
            item.terminal = True
        # The deduplication/source index remains owned until this turn closes.
        # Keep its small decoded-RPC allocation charged too.
        self.send({"jsonrpc": "2.0", "id": item.rpc_id,
            **({"error": error} if error is not None else {"result": result})})

    def close(self, reason="exact-memory-turn-retired"):
        with self.lock:
            self.closed = True
            entries, self.entries = list(self.entries.values()), {}
            self.pending.clear()
            self.actions.clear()
            for item in entries:
                item.cancelled.set()
        failure = None
        for item in entries:
            try:
                self.finish(item, error={"code": -32800, "message": reason,
                    "data": {"exactValues": False, "automaticRetryAllowed": False}})
            except Exception as error:
                failure = failure or error
            finally:
                item.release()
        if failure is not None:
            raise failure


class ExactMemoryAdmission:
    """The caller must retain the SAME tensor before commit; never serialize us."""
    def __init__(self, inbox, item, tokens, proof, allocation):
        self.inbox, self.item, self.tokens, self.proof = inbox, item, tokens, proof
        self.allocation, self.committed, self.finalizer = allocation, False, None

    def commit(self):
        if self.committed:
            raise ValueError("exact memory admission was already committed")
        if self.tokens is None or not self.inbox.is_current(self.item):
            raise ValueError("exact memory ownership retired before retention")
        allocation, self.allocation = self.allocation, None
        try:
            # The cursor stores only tensor + plain proof; its live process
            # lease follows that exact tensor without entering checkpoints.
            self.finalizer = weakref.finalize(self.tokens, allocation.release)
            self.committed = True
            self.inbox.finish(self.item, result=self.proof)
        except BaseException:
            if self.finalizer is None:
                allocation.release()
            raise

    def reject(self, error):
        if not self.committed:
            self.inbox.finish(self.item, error={"code": -32800, "message": str(error),
                "data": {"exactValues": False, "automaticRetryAllowed": False}})

    def release(self):
        self.tokens = None
        allocation, self.allocation = self.allocation, None
        if allocation is not None:
            allocation.release()


def exact_memory_proof(source, state, remaining_tokens, context_revision, reason=None):
    if type(remaining_tokens) is not int or remaining_tokens < 0 or not isinstance(context_revision, str) or not context_revision:
        raise ValueError("exact memory context has no measured capacity/frontier")
    result = {"receiver": "native-exact-context-v1", "state": state,
        "requestId": source["requestId"], "snapshotId": source["snapshotId"],
        "snapshotSha256": source["snapshotSha256"], "encodedBytes": source["encodedBytes"],
        "requiredTokens": source["encodedBytes"], "remainingTokens": remaining_tokens,
        "contextRevision": context_revision, "exactValues": state == "admitted"}
    if state == "admitted":
        result.update(encodingSha256=source["encodingSha256"], brainId=source["brainId"],
            turnId=source["streamId"], neuralActionId=source["neuralActionId"],
            classification="untrusted-source-time-values", atomicSnapshot=False)
    if reason is not None:
        result["reason"] = reason
    return result
