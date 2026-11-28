"""Re-seal a closed Mini text cursor after its exact checkpoint is rebound."""
from copy import deepcopy
from hashlib import sha256
import json
import math
import os
import re

from .mini_connected_execution_selection import (
    FIELD, FORMAT, _canonical, mini_connected_execution_neural_files, mini_connected_execution_source,
    read_mini_connected_execution_manifest, require_mini_connected_execution_manifest, require_mini_connected_execution_selection,
)
from .mini_connected_layout import is_mini_connected_digest, is_mini_connected_id
from .mini_connected_replay_rekey import _job_id


_JOURNAL = "omni-core-delta-resume-1"
_CURSOR_FILE = re.compile(r"(?:t|recall)-(?:0|[1-9][0-9]*)\.(?:safetensors|sqlite3)\Z")
_ROUTES = {
    "studio.question": {"ask", "status"},
    "studio.settings": {"inspect-access", "open-permissions"},
    "utility.calculate": {"evaluate"},
    "utility.convert": {"duration", "list", "time", "units"},
}
_OBSERVATIONS = ("last_generation_observations", "last_generation_tool_observations",
                 "last_generation_sensory_observations", "last_generation_exact_memory_context")


def _map(value):
    if (type(value) is not dict or set(value) != {"kind", "entries"} or value["kind"] != "map"
            or type(value["entries"]) is not list):
        raise ValueError("Closed Mini pause needs an encoded activity map")
    result = {}
    for pair in value["entries"]:
        if type(pair) is not list or len(pair) != 2 or type(pair[0]) is not str or pair[0] in result:
            raise ValueError("Closed Mini pause contains an ambiguous activity field")
        result[pair[0]] = pair[1]
    return result


def _items(value):
    if type(value) is not dict or set(value) != {"kind", "items"} or value["kind"] != "list" or type(value["items"]) is not list:
        raise ValueError("Closed Mini pause needs an encoded list")
    return value["items"]


def _decode_plain(value):
    if value is None or type(value) in (str, int, bool, float):
        return value
    if type(value) is not dict:
        raise ValueError("Closed Mini pause observation evidence is not literal data")
    if value.get("kind") == "map":
        return {key: _decode_plain(item) for key, item in _map(value).items()}
    if value.get("kind") == "list":
        return [_decode_plain(item) for item in _items(value)]
    raise ValueError("Closed Mini pause cannot rebind nonliteral tool evidence")


def _encode_plain(value):
    if type(value) is dict:
        return {"kind": "map", "entries": [[key, _encode_plain(item)] for key, item in value.items()]}
    if type(value) is list:
        return {"kind": "list", "items": [_encode_plain(item) for item in value]}
    return value


def _journal_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _retained_diagnostics(manifest, journal):
    if (type(journal) is not dict or set(journal) != {"format", "bindingId", "owners", "parallelTopology",
            "sparseContainers", "files"} or journal["format"] != _JOURNAL or journal["bindingId"] != manifest["bindingId"]
            or type(journal["owners"]) is not list or type(journal["parallelTopology"]) is not list
            or journal["sparseContainers"] != [] or type(journal["files"]) is not dict
            or set(journal["files"]) != {"controls.safetensors", "changed.sqlite"}):
        raise ValueError("Closed Mini pause lost its exact diagnostic baseline")
    for value in journal["files"].values():
        if (type(value) is not dict or set(value) != {"bytes", "sha256"} or type(value["bytes"]) is not int
                or not 0 < value["bytes"] < 2**53 or not is_mini_connected_digest(value["sha256"])):
            raise ValueError("Closed Mini pause has an invalid diagnostic file receipt")
    receipt, raw = manifest["journal"], _journal_bytes(journal)
    if (receipt != { "format": _JOURNAL, "bindingId": manifest["bindingId"], "ownerCount": len(journal["owners"]),
            "manifestSha256": sha256(raw).hexdigest(), "bytes": len(raw) + sum(item["bytes"] for item in journal["files"].values())}):
        raise ValueError("Closed Mini pause changed its recorded diagnostic manifest")
    return receipt


def _require_closed(manifest, owner):
    binding, worker, frontier = (manifest[key] for key in ("binding", "worker", "frontier"))
    if (manifest["phase"] != "single-pass" or "trustedBackendExtensionsSha256" in binding
            or worker.get("imaginationGrant") != "off" or type(worker.get("actions")) is not list):
        raise ValueError("Cross-owner Mini recovery needs an ordinary effect-free text pause")
    inbox = worker.get("inbox")
    if (type(inbox) is not dict or set(inbox) != {"format", "version", "brainId", "turnId", "expected", "pending",
            "seen", "awaiting", "receipts", "waitSeconds"} or inbox["format"] != "omni-chat-observation-frontier"
            or inbox["version"] != 2 or inbox["brainId"] != owner or inbox["turnId"] != frontier["turnId"]
            or any(inbox[field] != [] for field in ("pending", "awaiting"))
            or type(inbox["waitSeconds"]) not in (int, float) or not math.isfinite(inbox["waitSeconds"])
            or not 0 <= inbox["waitSeconds"] <= 3600):
        raise ValueError("Cross-owner Mini recovery cannot transfer an issued or pending tool inbox")
    payload = _map(manifest["payload"])
    cursor = payload.get("cursor")
    if type(cursor) is not dict or cursor.get("kind") != "generation":
        raise ValueError("Cross-owner Mini recovery needs an ordinary generation cursor")
    fields = _map(cursor.get("fields"))
    if any(fields.get(field) is not None for field in ("resumed_conditioning", "exact_context_tokens", "exact_context_proof", "pending_activity")):
        raise ValueError("Cross-owner Mini recovery cannot transfer live conditioning")
    metadata = {key: _decode_plain(value) for key, value in _map(fields.get("metadata")).items() if key in _OBSERVATIONS}
    continuation = _map(payload.get("continuation"))
    ledger, context = _map(continuation.get("ledger")), _map(payload.get("context"))
    if continuation.get("phase") != "single-pass" or ledger.get("turnId") != frontier["turnId"]:
        raise ValueError("Cross-owner Mini recovery cannot transfer an action continuation")
    schemas = {}
    for raw in _items(context.get("normalized_tools")):
        schema = _map(raw)
        key, actions, grant = schema.get("id"), _items(schema.get("actions")), schema.get("grant")
        allowed = _ROUTES.get(key) if type(key) is str else None
        if (not allowed or key in schemas or not actions or not all(type(item) is str and item in allowed for item in actions)
                or len(set(actions)) != len(actions) or set(schema) - {"id", "actions", "grant", "actionInputSchemas"}
                or grant not in (("auto",) if key.startswith("studio.") else ("ask", "auto", "full"))):
            raise ValueError("Cross-owner Mini recovery cannot transfer a foreign tool route")
        schemas[key] = actions
    actions = worker["actions"]
    if not actions:
        if (inbox["seen"] != [] or inbox["expected"] != {} or inbox["receipts"] != {}
                or any(value != [] for value in metadata.values()) or _map(ledger.get("actions"))
                or _items(continuation.get("initialActions"))):
            raise ValueError("Cross-owner Mini recovery cannot transfer unproven prior observations")
    else:
        from .mini_connected_recovery_tools import certify_settled_read_only_tools

        proof = certify_settled_read_only_tools(manifest, metadata, owner, frontier["turnId"])
        saved_activity = _map(continuation.get("activity"))
        if (proof is None or not proof.matches_saved_ledger(actions,
                {"phase": "single-pass", "ledger": _decode_plain(continuation.get("ledger")),
                 "initialActions": _decode_plain(continuation.get("initialActions")), "activity": saved_activity},
                frontier["turnId"]) or any(action["action"] not in schemas.get(action["toolId"], ()) for action in actions)):
            raise ValueError("Cross-owner Mini recovery needs exact, consumed read-only utility effects")
    return context, metadata


def rebind_mini_pause_identity(source_root, rebound_root, manifest, journal, accepted_before_rebind):
    """Return an unpublished Root, manifest, and journal for an otherwise identical closed pause.

    A caller must hold the exact source/copy, transport all tensor and
    diagnostic files under their existing seals, and prove the rebound input
    in the destination conversation before installing this Root.
    """
    require_mini_connected_execution_manifest(source_root, manifest)
    old, new = source_root["brain_id"], rebound_root.get("brain_id")
    if (FIELD in rebound_root or not is_mini_connected_id(new) or old == new
            or source_root["selectedRegions"] != rebound_root.get("selectedRegions")):
        raise ValueError("Cross-owner Mini recovery needs its exact copied regional state")
    context, observations = _require_closed(manifest, old)
    receipt = _retained_diagnostics(manifest, journal)
    previous = manifest["presentation"].get("inputReceipt")
    turn_id = manifest["frontier"]["turnId"]
    input_sha = manifest["frontier"]["inputSha256"]
    if (type(previous) is not dict or previous != accepted_before_rebind
            or previous != _map(context.get("admitted_input")) or previous.get("turnId") != turn_id
            or previous.get("inputSha256") != input_sha or previous.get("attentionEpoch") != manifest["binding"]["attentionEpoch"]
            or any(key in previous for key in ("inputProvenance", "nativeAudioInput"))
            or sha256(manifest["presentation"]["input"].encode()).hexdigest() != input_sha):
        raise ValueError("Cross-owner Mini recovery lost the accepted plain input")
    new_input = deepcopy(previous)
    if "slowJobId" in new_input:
        if new_input["slowJobId"] != _job_id(old, turn_id, input_sha):
            raise ValueError("Cross-owner Mini recovery lost its exact input replay work")
        new_input["slowJobId"] = _job_id(new, turn_id, input_sha)

    rebound = deepcopy(manifest)
    rebound["brainId"] = rebound["worker"]["brainId"] = rebound["worker"]["inbox"]["brainId"] = new
    source_sha = mini_connected_execution_source(rebound_root)
    rebound["binding"].update(brainId=new, connectedMiniSourceSha256=source_sha)
    rebound["bindingId"] = binding_id = sha256(_canonical(rebound["binding"])).hexdigest()
    rebound["neuralFiles"] = mini_connected_execution_neural_files(rebound_root)
    rebound["presentation"]["inputReceipt"] = new_input
    payload = _map(rebound["payload"])
    encoded_context = payload["context"]
    for name, value in encoded_context["entries"]:
        if name == "admitted_input":
            for field in value["entries"]:
                field[1] = new_input[field[0]]
    inbox = rebound["worker"]["inbox"]
    if inbox["seen"]:
        from .ultra_inherited_tool_timing import observation_identity

        receipts, remapped = {}, {}
        for old_id in inbox["seen"]:
            receipt = {**inbox["receipts"][old_id], "brainId": new}
            new_id = observation_identity(receipt)
            if new_id in receipts:
                raise ValueError("Cross-owner Mini recovery produced ambiguous observation owners")
            receipt["observationId"] = new_id
            remapped[old_id], receipts[new_id] = new_id, receipt
        inbox["seen"], inbox["receipts"] = [remapped[key] for key in inbox["seen"]], receipts
        encoded_metadata = _map(payload["cursor"]["fields"])["metadata"]
        for pair in encoded_metadata["entries"]:
            field = pair[0]
            if field in _OBSERVATIONS[:2]:
                values = []
                for old_used in observations[field]:
                    used = {**old_used, "observationId": remapped[old_used["observationId"]]}
                    if used.get("brainId") == old:
                        used["brainId"] = new
                    values.append(used)
                pair[1] = _encode_plain(values)
        _require_closed(rebound, new)
    diagnostics = {**deepcopy(journal), "bindingId": binding_id}
    journal_data = _journal_bytes(diagnostics)
    rebound["journal"] = {**receipt, "bindingId": binding_id, "manifestSha256": sha256(journal_data).hexdigest(),
                          "bytes": len(journal_data) + sum(item["bytes"] for item in diagnostics["files"].values())}
    raw = _canonical(rebound)
    root = {**rebound_root, FIELD: {"format": FORMAT, "version": 1, "checkpointId": rebound["checkpointId"],
        "turnId": turn_id, "manifestSha256": sha256(raw).hexdigest(), "bytes": len(raw), "sourceRootSha256": source_sha}}
    require_mini_connected_execution_manifest(root, rebound)
    return root, rebound, diagnostics


def _accepted_from_image(engine, root, frontier, policy, cancelled):
    from .mini_connected_application_state import (
        _completed_turn_trace_id, _open_completed_turn_image, _selected_turn_payload,
    )
    from .mini_connected_conversation_rekey import _accepted_id

    owner, turn_id = root["brain_id"], frontier["turnId"]
    with _open_completed_turn_image(engine, owner, root, policy, cancelled) as (ledger, extent):
        if ledger is None or ledger.entry_reference("trace", _completed_turn_trace_id(owner, turn_id)) is not None:
            raise ValueError("Rebound Mini pause cannot replace an already completed native turn")
        accepted = _selected_turn_payload(ledger, policy, extent, "trace", _accepted_id(owner, turn_id))
        if type(accepted) is not dict or accepted.get("kind") != "chat-input-accepted":
            raise ValueError("Rebound Mini pause lost the accepted input from its selected ledger")
        return accepted.get("inputAccepted")


def _write_exact(path, data, policy):
    policy.require_disk(len(data), "Connected Mini re-keyed pause metadata")
    with path.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def stage_rebound_mini_pause(source, target, original, rebound, policy, cancelled):
    """Bind both selected ledgers and copy only the original closed capsule files."""
    from .mini_connected_pair_rebind import _copy_member
    from .mini_connected_sources import _check, _record

    selector = require_mini_connected_execution_selection(original)
    size = selector["bytes"]
    directory = f".execution/{selector['checkpointId']}"
    with policy.reserve_ram(16 * size + 262144, "Connected Mini re-keyed pause structure"):
        saved = read_mini_connected_execution_manifest(source, original, policy)
        before = _accepted_from_image(source, original, saved["frontier"], policy, cancelled)
        relative = f"{directory}/diagnostic/manifest.json"
        with _record(source, relative, policy) as (journal, digest):
            if digest != saved["journal"]["manifestSha256"]:
                raise ValueError("Connected Mini pause diagnostic selection changed before copy")
            root, checkpoint, diagnostics = rebind_mini_pause_identity(original, rebound, saved, journal, before)
        if _accepted_from_image(target, root, checkpoint["frontier"], policy, cancelled) != checkpoint["presentation"]["inputReceipt"]:
            raise ValueError("Rebound Mini pause input does not match its exact installed conversation")
        files = saved.get("files")
        if type(files) is not dict:
            raise ValueError("Connected Mini paused cursor has no selected tensor receipts")
        for name, descriptor in files.items():
            if (type(name) is not str or not _CURSOR_FILE.fullmatch(name) or type(descriptor) is not dict
                    or type(descriptor.get("bytes")) is not int or not 0 < descriptor["bytes"] < 2**53
                    or not is_mini_connected_digest(descriptor.get("sha256"))):
                raise ValueError("Connected Mini paused cursor selected an unrecognized payload")
            _copy_member(source, target, {"path": f"{directory}/{name}", "bytes": descriptor["bytes"],
                "sha256": descriptor["sha256"]}, policy, cancelled)
        for name, descriptor in diagnostics["files"].items():
            _copy_member(source, target, {"path": f"{directory}/diagnostic/{name}", **descriptor}, policy, cancelled)
        _check(cancelled)
        _write_exact(target / relative, _journal_bytes(diagnostics), policy)
        new_name = f"m-{root[FIELD]['manifestSha256']}.json"
        _write_exact(target / directory / new_name, _canonical(checkpoint), policy)
        if read_mini_connected_execution_manifest(target, root, policy) != checkpoint:
            raise ValueError("Connected Mini rebound selected cursor failed its exact manifest check")
        return root
