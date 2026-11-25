"""Exact same-owner, metadata-only Complete parent ancestry.

This is not an identity rebind or a learned-state migration. Every previous
host generation is selected by its full immutable pointer. A Stop may change
one inherited queue disposition and append its already-published prefix; all
learned pointers, cursor bytes, runtime activity and original evidence remain
identical. The full validator is used before any model/host adoption.
"""
from __future__ import annotations

from datetime import datetime
import hashlib
import json
import re

from .ultra_connected_complete_header import _parent
from .ultra_state_store import VerifiedBlob


FIELD = "ultraMetadataPublication"
FORMAT = "omni-ultra-metadata-publication"
_SHA = re.compile(r"[a-f0-9]{64}\Z")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def _digest(value): return hashlib.sha256(canonical(value)).hexdigest()


def validate_metadata_publication(value, *, brain_id, parent_revision=None):
    if (type(value) is not dict or set(value) != {"format", "version", "operation", "sourceParent",
            "executionId", "resultPath", "resultSha256", "sha256"}
            or value["format"] != FORMAT or type(value["version"]) is not int or value["version"] != 1
            or value["operation"] != "inherited-stop"
            or any(type(value[key]) is not str or _SHA.fullmatch(value[key]) is None
                for key in ("executionId", "resultSha256", "sha256"))
            or value["resultPath"] != "engine/connected-executions/" + value["executionId"] + "/result.json"
            or _digest({key: item for key, item in value.items() if key != "sha256"}) != value["sha256"]):
        raise ValueError("Ultra metadata publication has another closed same-owner Stop receipt")
    source = _parent(value["sourceParent"], brain_id)
    if parent_revision is not None and (type(parent_revision) is not int or not source.revision < parent_revision <= (1 << 53) - 1):
        raise ValueError("Ultra metadata publication ancestry must strictly decrease actual owner revisions")
    return value


def make_metadata_publication(source_parent, execution_id, result_path, result_sha256, *, brain_id):
    value = {"format": FORMAT, "version": 1, "operation": "inherited-stop", "sourceParent": source_parent,
        "executionId": execution_id, "resultPath": result_path, "resultSha256": result_sha256}
    value["sha256"] = _digest(value)
    return validate_metadata_publication(value, brain_id=brain_id)


def _same(left, right, path="host"):
    if type(left) is VerifiedBlob and type(right) is VerifiedBlob:
        if (left.size, left.sha256) != (right.size, right.sha256): raise ValueError("metadata Stop changed immutable host bytes: " + path)
        return
    if type(left) is not type(right): raise ValueError("metadata Stop changed a typed host field: " + path)
    if type(left) is dict:
        if left.keys() != right.keys(): raise ValueError("metadata Stop changed host fields: " + path)
        for key in left: _same(left[key], right[key], path + "." + key)
    elif type(left) in (tuple, list):
        if len(left) != len(right): raise ValueError("metadata Stop changed a host sequence: " + path)
        for index, (a, b) in enumerate(zip(left, right)): _same(a, b, path + "." + str(index))
    elif type(left) is bytes:
        if left != right: raise ValueError("metadata Stop changed host bytes: " + path)
    elif canonical(left) != canonical(right): raise ValueError("metadata Stop changed host value: " + path)


def validate_stop_result(result, entry, *, brain_id, prefix, attention_epoch):
    fields = {"brainId", "turnId", "executionId", "text", "message", "stopped", "turnCommitted", "actions",
        "inheritedNative", "inputReceiptRetained", "learnedRuntimeResident", "idempotentCompletion"}
    if (type(result) is not dict or set(result) != fields or result["brainId"] != brain_id
            or result["turnId"] != entry["rootTurnId"] or result["executionId"] != entry["id"]
            or type(prefix) is not str or result["text"] != prefix or result["actions"] != []
            or any(result[key] is not True for key in ("stopped", "inheritedNative", "inputReceiptRetained"))
            or any(result[key] is not False for key in ("turnCommitted", "learnedRuntimeResident", "idempotentCompletion"))):
        raise ValueError("native unloaded Stop result has another source owner/frontier")
    message = result["message"]
    if not prefix:
        if message is not None: raise ValueError("an empty stopped prefix must not invent a conversation message")
        return None
    if type(message) is not dict or set(message) != {"id", "role", "content", "created_at", "turn_id", "attention_epoch",
            "generation_end", "inheritedNative"}:
        raise ValueError("stopped prefix message has another closed source shape")
    expected = {"id": _digest(["inherited-stopped-prefix-1", entry["id"]]), "role": "brain", "content": prefix,
        "created_at": message["created_at"], "turn_id": entry["rootTurnId"], "attention_epoch": attention_epoch,
        "generation_end": "stopped", "inheritedNative": {"executionId": entry["id"], "parentId": entry["parentId"],
            "originalTurnId": entry["originalTurnId"]}}
    if canonical(message) != canonical(expected) or type(message["created_at"]) is not str:
        raise ValueError("stopped prefix message changed its original execution authorship")
    try: date = datetime.fromisoformat(message["created_at"])
    except ValueError as error: raise ValueError("stopped prefix host receipt date is invalid") from error
    if date.tzinfo is None: raise ValueError("stopped prefix date requires its actual host timezone")
    return message


def expected_conversation(previous, message):
    if message is None: return previous
    sequence = previous["headSequence"] + 1
    row = {"sequence": sequence, "entryKey": "message:" + message["id"], "kind": "message",
        "createdAt": message["created_at"], "attentionEpoch": message["attention_epoch"],
        "payloadSha256": _digest(message), "previousSha256": previous["headSha256"]}
    return dict(previous, totalEntries=previous["totalEntries"] + 1, messageCount=previous["messageCount"] + 1,
        attentionEpoch=max(previous["attentionEpoch"], message["attention_epoch"]), headSequence=sequence, headSha256=_digest(row))


def validate_publication_delta(previous_state, current_state, receipt, result, *, prefix):
    previous, current = previous_state["metadata"], current_state["metadata"]
    validate_metadata_publication(receipt, brain_id=current["brain_id"], parent_revision=current_state["revision"])
    source = _parent(receipt["sourceParent"], current["brain_id"])
    if (previous_state["revision"] != source.revision or _digest(previous) != receipt["sourceParent"]["metadataSha256"]
            or previous_state["brainId"] != current_state["brainId"] or previous.get("brain_id") != current["brain_id"]
            or current.get(FIELD) != receipt or previous.get("ultra_connected") is None):
        raise ValueError("metadata-only Stop does not authenticate its actual previous complete host")
    if previous_state.keys() != current_state.keys(): raise ValueError("metadata-only Stop changed complete host schema")
    for key in previous_state:
        if key not in {"revision", "metadata"}: _same(previous_state[key], current_state[key], key)
    allowed = {"connected_executions", "conversation", "updated_at", FIELD, "ultraLiveBoundary"}
    if canonical({key: value for key, value in previous.items() if key not in allowed}) != canonical(
            {key: value for key, value in current.items() if key not in allowed}):
        raise ValueError("metadata-only Stop changed unrelated source/configuration/learned metadata")
    if "ultraLiveBoundary" in current: raise ValueError("metadata-only Stop cannot forge a new live runtime boundary")
    if type(current.get("updated_at")) is not str:
        raise ValueError("metadata-only Stop requires its actual host publication date")
    try: published = datetime.fromisoformat(current["updated_at"])
    except ValueError as error: raise ValueError("metadata-only Stop host date is invalid") from error
    if published.tzinfo is None: raise ValueError("metadata-only Stop host date requires its actual timezone")
    before, after = previous["connected_executions"], current["connected_executions"]
    entries = [row for row in before["entries"] if row["id"] == receipt["executionId"]]
    if len(entries) != 1 or entries[0]["status"] not in ("queued", "suspended"):
        raise ValueError("metadata-only Stop has no exact pending previous queue entry")
    entry = entries[0]
    epoch = (previous.get("fresh_attention_boundary") or {}).get("epoch", 0)
    if type(epoch) is not int or epoch < 0: raise ValueError("stopped prefix attention epoch is invalid")
    message = validate_stop_result(result, entry, brain_id=current["brain_id"], prefix=prefix, attention_epoch=epoch)
    if _digest(result) != receipt["resultSha256"]: raise ValueError("metadata-only Stop result differs from its immutable receipt")
    stopped = dict(entry, status="stopped", completion={"resultPath": receipt["resultPath"],
        "sha256": receipt["resultSha256"], "turnId": entry["rootTurnId"]})
    expected = dict(before, entries=[stopped if row["id"] == entry["id"] else row for row in before["entries"]])
    if canonical(after) != canonical(expected): raise ValueError("metadata-only Stop changed another inherited entry or its source capsule")
    if canonical(current["conversation"]) != canonical(expected_conversation(previous["conversation"], message)):
        raise ValueError("metadata-only Stop changed more than its one authenticated visible-prefix row")
    return True


__all__ = ["FIELD", "FORMAT", "validate_metadata_publication", "make_metadata_publication",
    "validate_stop_result", "expected_conversation", "validate_publication_delta"]
