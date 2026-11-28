"""Evidence only for already-consumed local utility tools on one saved Mini turn."""
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
import json
import re

from .chat_tool_observation import FIELDS, FORMAT
from .ultra_inherited_tool_timing import observation_identity


_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
_ACTION = re.compile(r"[a-f0-9]{32}\Z")
_SHA = re.compile(r"[a-f0-9]{64}\Z")
_ROUTES = {"utility.calculate": frozenset({"evaluate"}), "utility.convert": frozenset({"units", "time", "duration", "list"})}
_USED = ("observationId", "payloadSha256", "neuralActionId", "actionEventId", "executionId", "toolId", "action", "completedAt")
_RECEIPT_FIELDS = FIELDS - {"payloadJson"}


def _digest(value):
    checksum = sha256()
    for chunk in json.JSONEncoder(ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).iterencode(value):
        checksum.update(chunk.encode("utf-8"))
    return checksum.hexdigest()


def _identifier(value, pattern):
    return type(value) is str and pattern.fullmatch(value) is not None


@dataclass(frozen=True)
class _SettledReadOnlyTools:
    action_ids: frozenset
    worker_sha256: str
    tool_observations_sha256: str
    observations_sha256: str

    def matches_saved_ledger(self, worker_actions, continuation, turn_id):
        if type(continuation) is not dict or continuation.get("phase") != "single-pass":
            return False
        ledger, activity = continuation.get("ledger"), continuation.get("activity")
        if (type(ledger) is not dict or ledger.get("turnId") != turn_id or type(ledger.get("actions")) is not dict
                or len(ledger["actions"]) != len(self.action_ids) or type(activity) is not dict
                or set(activity) != {"cue", "decisionIndex"}):
            return False
        actions = list(ledger["actions"].values())
        if any(type(row) is not dict or not _identifier(row.get("actionId"), _ACTION) for row in actions):
            return False
        return ({row["actionId"]: row for row in actions} == {row["actionId"]: row for row in worker_actions}
                and type(continuation.get("initialActions")) is list
                and all(row in worker_actions for row in continuation["initialActions"]))

    def matches_worker(self, actions, ids, inbox, decoder):
        return (not inbox.live_result_activity and not inbox.awaiting and not inbox.pending and not inbox.unsupported_imagination
                and ids == self.action_ids and len(actions) == len(self.action_ids)
                and len(inbox.seen) == len(inbox.expected) == len(inbox.receipts) == len(self.action_ids)
                and _digest([actions, inbox.expected, sorted(inbox.seen), inbox.receipts]) == self.worker_sha256
                and _digest(getattr(decoder, "last_generation_tool_observations", None)) == self.tool_observations_sha256
                and _digest(getattr(decoder, "last_generation_observations", None)) == self.observations_sha256
                and getattr(decoder, "last_generation_sensory_observations", []) == []
                and getattr(decoder, "last_generation_exact_memory_context", []) == [])

    def matches_final_trace(self, trace):
        return (trace.get("proposed_action_kinds") == ["tool"] * len(self.action_ids)
                and trace.get("sensory_observations_used") == []
                and _digest(trace.get("tool_observations_used")) == self.tool_observations_sha256)


def certify_settled_read_only_tools(manifest, metadata, brain_id, turn_id):
    """Classify only authenticated, already-restored data; does not grant tool effects or Resume."""
    worker, binding = manifest.get("worker"), manifest.get("binding")
    if (manifest.get("phase") != "single-pass" or type(binding) is not dict or "trustedBackendExtensionsSha256" in binding
            or type(worker) is not dict or worker.get("brainId") != brain_id or worker.get("turnId") != turn_id
            or type(metadata) is not dict):
        return None
    actions, inbox = worker.get("actions"), worker.get("inbox")
    if (type(actions) is not list or not actions or type(inbox) is not dict
            or inbox.get("format") != "omni-chat-observation-frontier" or inbox.get("version") != 2
            or inbox.get("brainId") != brain_id or inbox.get("turnId") != turn_id
            or inbox.get("awaiting") != [] or inbox.get("pending") != []):
        return None
    seen, expected, receipts = inbox.get("seen"), inbox.get("expected"), inbox.get("receipts")
    if (type(seen) is not list or type(expected) is not dict or type(receipts) is not dict
            or len(seen) != len(expected) or len(seen) != len(receipts) or len(seen) != len(actions)
            or any(not _identifier(key, _SHA) for key in seen) or len(set(seen)) != len(seen) or set(seen) != receipts.keys()):
        return None
    routes = {}
    for action in actions:
        if type(action) is not dict or action.get("kind") != "tool":
            return None
        key, tool_id, name = action.get("actionId"), action.get("toolId"), action.get("action")
        if (not _identifier(key, _ACTION) or key in routes or type(tool_id) is not str or type(name) is not str
                or name not in _ROUTES.get(tool_id, ()) or expected.get(key) != [tool_id, name]
                or "parentPonderActionId" in action
                or any(flag in action and action[flag] is not False for flag in ("bestWorkInlineResult", "bestWorkDeferredResult"))):
            return None
        routes[key] = (tool_id, name)
    eligible = set()
    for key in seen:
        row = receipts[key]
        if (type(row) is not dict or set(row) != _RECEIPT_FIELDS or row["format"] != FORMAT or row["brainId"] != brain_id
                or row["turnId"] != turn_id or row["observationId"] != key or not _identifier(row["payloadSha256"], _SHA)
                or any(not _identifier(row[name], _ID) for name in ("neuralActionId", "actionEventId", "executionId"))
                or type(row["completedAt"]) is not str or row["neuralActionId"] in eligible
                or routes.get(row["neuralActionId"]) != (row["toolId"], row["action"])):
            return None
        try:
            datetime.fromisoformat(row["completedAt"].replace("Z", "+00:00"))
            if observation_identity(row) != key:
                return None
        except (ValueError, UnicodeError):
            return None
        eligible.add(row["neuralActionId"])
    if eligible != routes.keys() or any(metadata.get(field, []) != []
            for field in ("last_generation_sensory_observations", "last_generation_exact_memory_context")):
        return None
    histories = []
    for field in ("last_generation_tool_observations", "last_generation_observations"):
        values = metadata.get(field)
        consumed = set()
        if type(values) is not list or len(values) != len(seen):
            return None
        for value in values:
            if type(value) is not dict:
                return None
            key, step = value.get("observationId"), value.get("generationStep")
            if (not _identifier(key, _SHA) or key in consumed or key not in receipts or value.get("nativeDecodingUsed") is not True
                    or type(step) is not int or not 0 <= step < (1 << 53) or type(value.get("tokenOffset")) is not int
                    or value["tokenOffset"] != step or any(value.get(name) != receipts[key][name] for name in _USED)):
                return None
            consumed.add(key)
        histories.append(_digest(values))
    return _SettledReadOnlyTools(frozenset(routes), _digest([actions, expected, sorted(seen), receipts]), *histories)
