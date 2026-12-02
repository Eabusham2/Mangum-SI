"""Learn one actual supported read-only outcome consumed by a selected Mini reply."""
from contextlib import contextmanager, nullcontext
from datetime import datetime, timedelta
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import stat
import uuid

import torch

from .mini_connected_application_state import (
    _completed_turn_trace_id, _open_completed_turn_image, _open_selected_completed_turn_ledger,
    _selected_turn_payload, mini_connected_completed_turn_trace,
)
from .mini_connected_file_media import _file_media_saved_activations
from .mini_connected_layout import is_mini_connected_digest
from .mini_connected_learning import _mounted_graph, _replay_publications, _text_objective
from .mini_connected_sources import _record
from .ultra_inherited_tool_timing import observation_identity
from .ultra_whole_brain_catalog import _identity
from .unlearning_action_result import reject_completed_action_payload
from .unlearning_fence import reject_source
from .working_attention_paging import _scoped_resident_saved_activation_hooks


_HOST_FORMAT = "omni-completed-action-result-v1"
_FORMAT = "omni-mini-connected-action-result-learning"
_KIND = "connected-mini-action-result-learning"
_UTILITY_ACTIONS = {("utility.calculate", "evaluate"), ("system.time", "now"),
    *(("utility.convert", name) for name in ("units", "time", "duration", "list"))}
_CLOCK_ZONE = re.compile(r"[A-Za-z][A-Za-z0-9_+/\-]{0,99}\Z")
_CLOCK_SESSION = re.compile(r"[a-f0-9]{8}-[a-f0-9]{4}-4[a-f0-9]{3}-[89ab][a-f0-9]{3}-[a-f0-9]{12}\Z")
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
_NATIVE_ID = re.compile(r"[a-f0-9]{32}\Z")
_MAX_EVIDENCE_BYTES = 128 * 1024
_MAX_PAYLOAD_BYTES = 32 * 1024
_HOST = {"format", "originBrainId", "actionEventId", "neuralActionId", "chatTurnId", "toolId", "action", "completedAt", "executionState", "dispatchStarted"}
_BODY = {"evidenceId", "executionId", "startedAt", "arguments", "outputPresent", "output"}
_RECEIPT_FIELDS = {"format", "version", "traceId", "turnId", "neuralActionId", "actionEventId", "nativeTraceId", "observationId",
    "payloadSha256", "payloadBytes", "parameterChecksumBefore", "parameterChecksumAfter", "trainingWindows", "regions"}


class ConnectedMiniUnpairedActionResult(ValueError):
    """Saved host evidence had no eligible native consumption; no mutation."""


def _strict_json(raw):
    def entries(pairs):
        value = {}
        for key, item in pairs:
            if key in value:
                raise ValueError("Connected Mini tool evidence contains a duplicate field")
            value[key] = item
        return value

    def invalid(_value):
        raise ValueError("Connected Mini tool evidence contains a nonfinite value")

    return json.loads(raw, object_pairs_hook=entries, parse_constant=invalid)


@contextmanager
def _held_evidence(brain, path, evidence_id, expected_sha, check):
    local = brain.engine_path / "action-result-learning" / "evidence" / (evidence_id + ".jsonl")
    if type(path) is not str or Path(path) != local or local.resolve(strict=True) != local:
        raise ValueError("Connected Mini result needs its exact owned immutable host spool")
    before = local.lstat()
    size = before.st_size
    if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1 or not 0 < size <= _MAX_EVIDENCE_BYTES:
        raise ConnectedMiniUnpairedActionResult("The original tool evidence is not in the admitted result extent")
    stamp = _identity(before)
    fd = os.open(local, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0) | getattr(os, "O_NONBLOCK", 0))
    try:
        def require_current():
            if (_identity(os.fstat(fd)) != stamp or _identity(local.lstat()) != stamp
                    or local.resolve(strict=True) != local):
                raise ValueError("Connected Mini original tool evidence changed during training")

        require_current()
        with brain.resource_policy.reserve_ram(65536 + 32 * size, "Connected Mini original tool evidence JSON"):
            raw = bytearray()
            while len(raw) <= size:
                check()
                block = os.read(fd, min(65536, size + 1 - len(raw)))
                if not block:
                    break
                raw.extend(block)
            require_current()
            if len(raw) != size or raw[-1:] != b"\n" or sha256(raw).hexdigest() != expected_sha:
                raise ValueError("Connected Mini result no longer matches its actual evidence seal")
            yield _strict_json(raw.decode("utf-8", errors="strict")), require_current
    finally:
        os.close(fd)


def _clock_output(args, value):
    if (not args.keys() <= {"timeZone"} or "timeZone" in args
            and (type(args["timeZone"]) is not str or _CLOCK_ZONE.fullmatch(args["timeZone"]) is None)
            or type(value) is not dict or value.keys() != {"epochMilliseconds", "utc", "local", "timeZone",
                "utcOffsetMinutes", "monotonicMilliseconds", "sessionId"}):
        return False
    epoch, offset, monotonic = (value[key] for key in ("epochMilliseconds", "utcOffsetMinutes", "monotonicMilliseconds"))
    if (type(epoch) is not int or not 0 <= epoch <= 253402300799999 or type(offset) is not int or not -1440 <= offset <= 1440
            or type(monotonic) not in (int, float) or not 0 <= monotonic <= (1 << 53) - 1
            or type(value["timeZone"]) is not str or _CLOCK_ZONE.fullmatch(value["timeZone"]) is None
            or type(value["sessionId"]) is not str or _CLOCK_SESSION.fullmatch(value["sessionId"]) is None):
        return False
    # Main checked the original IANA selection. Use the captured offset here,
    # without the worker's local time zone, clock, or another host read.
    try:
        instant = datetime(1970, 1, 1) + timedelta(milliseconds=epoch)
        local = instant + timedelta(minutes=offset)
    except OverflowError:
        return False
    return (value["utc"] == instant.isoformat(timespec="milliseconds") + "Z"
        and value["local"] in (local.strftime("%Y-%m-%d, %H:%M:%S"), local.strftime("%m/%d/%Y, %H:%M:%S")))


def _utility_output(tool, action, args, value):
    if tool == "system.time":
        return action == "now" and _clock_output(args, value)
    if type(value) is not dict or type(value.get("version")) is not int or value["version"] != 1:
        return False

    def text(data, limit):
        return type(data) is str and 0 < len(data) <= limit and "\0" not in data

    def number(data):
        return type(data) in (int, float) and abs(data) <= 1.7976931348623157e308

    def integer(data, lower, upper):
        return type(data) is int and lower <= data <= upper

    def zone(data):
        return text(data, 100) and re.fullmatch(r"[A-Za-z][A-Za-z0-9_+/\-]*", data) is not None

    safe = (1 << 53) - 1
    if tool == "utility.calculate":
        return (value.keys() == {"format", "version", "expression", "value", "angleUnit", "arithmetic"}
            and value["format"] == "omni-utility-calculation" and value["angleUnit"] == "radian" and value["arithmetic"] == "IEEE-754-binary64"
            and text(value["expression"], 4096) and value["expression"] == args.get("expression") and number(value["value"]))
    if action == "units":
        original = value.get("input")
        return (value.keys() == {"format", "version", "category", "input", "value", "unit"} and value["format"] == "omni-utility-conversion"
            and text(value["category"], 32) and text(value["unit"], 32) and value["unit"] == args.get("to") and number(value["value"])
            and type(original) is dict and original.keys() == {"value", "unit"} and text(original["unit"], 32) and original["unit"] == args.get("from")
            and number(original["value"]) and number(args.get("value")) and original["value"] == args["value"])
    if action == "time":
        return (value.keys() == {"format", "version", "sourceInstant", "epochMs", "utc", "timeZone", "weekday", "utcOffsetSeconds", "localIso"}
            and value["format"] == "omni-utility-time" and text(value["sourceInstant"], 35) and value["sourceInstant"] == args.get("instant")
            and zone(args.get("timeZone")) and zone(value["timeZone"]) and integer(value["epochMs"], -safe, safe)
            and integer(value["utcOffsetSeconds"], -86400, 86400) and text(value["utc"], 32) and text(value["localIso"], 48)
            and value["weekday"] in ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"))
    if action == "duration":
        components, elapsed = value.get("components"), value.get("milliseconds")
        limits = {"days": safe // 86400000, "hours": 23, "minutes": 59, "seconds": 59, "milliseconds": 999}
        return (value.keys() == {"format", "version", "milliseconds", "sign", "components", "isoDuration"}
            and value["format"] == "omni-utility-duration" and integer(elapsed, -safe, safe) and integer(args.get("milliseconds"), -safe, safe)
            and elapsed == args["milliseconds"] and type(value["sign"]) is int and value["sign"] == (elapsed > 0) - (elapsed < 0)
            and text(value["isoDuration"], 90) and type(components) is dict and components.keys() == limits.keys()
            and all(integer(components[key], 0, limit) for key, limit in limits.items()))
    units, category = value.get("units"), args.get("category")
    return (action == "list" and value.keys() == {"format", "version", "caseSensitive", "units"} and value["format"] == "omni-utility-units"
        and value["caseSensitive"] is True and type(units) is list and 0 < len(units) <= 256 and (category is None or text(category, 32))
        and all(type(unit) is dict and unit.keys() == {"code", "name", "category"} and text(unit["code"], 32)
            and text(unit["name"], 128) and text(unit["category"], 32) and (category is None or unit["category"] == category) for unit in units)
        and len({unit["code"] for unit in units}) == len(units))


def _matched_payload(body, provenance, evidence_id, execution_id, payload_json):
    if (type(body) is not dict or not _HOST | _BODY <= body.keys() <= _HOST | _BODY | {"learningRoute"}
            or {key: body[key] for key in _HOST} != provenance or body["evidenceId"] != evidence_id
            or body["executionId"] != execution_id or type(body["startedAt"]) is not str or body["outputPresent"] is not True
            or type(body["arguments"]) is not dict or type(body["output"]) is not dict):
        raise ValueError("Connected Mini host facts differ from the original completed execution")
    result = body["output"]
    tool, action, args = provenance["toolId"], provenance["action"], body["arguments"]
    if not _utility_output(tool, action, args, result):
        raise ValueError("Connected Mini result needs its original typed successful read-only output")
    if type(payload_json) is not str or not 0 < len(payload_json) <= _MAX_PAYLOAD_BYTES:
        raise ValueError("Connected Mini tool payload exceeds its admitted extent")
    literal = payload_json.encode("utf-8", errors="strict")
    payload = _strict_json(payload_json)
    if (len(literal) > _MAX_PAYLOAD_BYTES or type(payload) is not dict or payload.keys() != {"outputPresent", "output"}
            or payload["outputPresent"] is not True or payload["output"] != result or not _utility_output(tool, action, args, payload["output"])):
        raise ValueError("Connected Mini native payload differs from the immutable completed host output")
    return literal


def _observation(brain_id, provenance, execution_id, payload_sha):
    return {"format": "omni-chat-tool-observation-v1", "brainId": brain_id, "turnId": provenance["chatTurnId"],
        **{key: provenance[key] for key in ("neuralActionId", "actionEventId", "toolId", "action", "completedAt")},
        "executionId": execution_id, "payloadSha256": payload_sha}


def _native_pair(brain, ledger, extent, provenance, execution_id, payload_sha):
    payer = brain.resource_policy
    turn_id = provenance["chatTurnId"]
    selected_id = _completed_turn_trace_id(brain.brain_id, turn_id)
    completed = _selected_turn_payload(ledger, payer, extent, "trace", selected_id)
    if completed is None:
        raise ConnectedMiniUnpairedActionResult("No completed native reply has selected this original tool result")
    selected_ref = ledger.entry_reference("trace", selected_id)
    receipt = completed.get("turnCompleted")
    if (selected_ref is None or type(receipt) is not dict or receipt.get("turnId") != turn_id
            or mini_connected_completed_turn_trace(brain.brain_id, receipt, attention_epoch=selected_ref["attentionEpoch"]) != completed):
        raise ValueError("Connected Mini selected result lost the original completion receipt")
    if selected_ref["attentionEpoch"] != brain._attention_epoch():
        raise ConnectedMiniUnpairedActionResult("The original tool result is outside this Fresh Attention boundary")
    trace_id = receipt["traceId"]
    trace = _selected_turn_payload(ledger, payer, extent, "trace", trace_id)
    reference = ledger.entry_reference("trace", trace_id)
    if (type(trace) is not dict or reference is None or trace.get("id") != trace_id or trace.get("turn_id") != turn_id
            or trace.get("input_sha256") != receipt["inputSha256"] or trace.get("parameter_checksum_after") != receipt["parameterChecksumAfter"]
            or reference["attentionEpoch"] != selected_ref["attentionEpoch"] or trace.get("attention_epoch") != reference["attentionEpoch"]):
        raise ValueError("Connected Mini tool result lacks its actual original inference trace")
    source = _observation(brain.brain_id, provenance, execution_id, payload_sha)
    observation_id = observation_identity(source)
    expected = {key: value for key, value in source.items() if key not in {"format", "brainId", "turnId"}}
    observations = trace.get("tool_observations_used")
    matches = [] if type(observations) is not list else [row for row in observations if type(row) is dict and row.get("observationId") == observation_id]
    if not matches:
        raise ConnectedMiniUnpairedActionResult("The tool result was not actually consumed by the selected native reply")
    if (len(matches) != 1 or any(matches[0].get(key) != value for key, value in expected.items())
            or matches[0].get("nativeDecodingUsed") is not True or type(matches[0].get("generationStep")) is not int
            or matches[0]["generationStep"] < 0 or matches[0].get("tokenOffset") != matches[0]["generationStep"]):
        raise ValueError("Connected Mini actual native consumption does not match the completed host execution")
    reject_source(brain, logical_ids=("trace:" + trace_id,), hashes=(reference["sourceDigest"],), turn_ids=(turn_id,))
    return trace_id, observation_id


def _checked_receipt(ledger, brain, extent, operation, evidence_id, execution_id, evidence_sha, provenance, payload_sha, payload_bytes):
    row = _selected_turn_payload(ledger, brain.resource_policy, extent, "trace", operation)
    if row is None:
        return None
    ref = ledger.entry_reference("trace", operation)
    value = row.get("learning")
    if (ref is None or row.keys() != {"id", "kind", "created_at", "attention_epoch", "evidenceId", "executionId", "evidenceSha256", "learning"}
            or row["id"] != operation or row["kind"] != _KIND or row["created_at"] != ref["recordedAt"]
            or row["attention_epoch"] != ref["attentionEpoch"] or (row["evidenceId"], row["executionId"], row["evidenceSha256"]) != (evidence_id, execution_id, evidence_sha)
            or type(value) is not dict or value.keys() != _RECEIPT_FIELDS or value["format"] != _FORMAT
            or type(value["version"]) is not int or value["version"] != 1 or value["traceId"] != operation
            or value["turnId"] != provenance["chatTurnId"] or value["neuralActionId"] != provenance["neuralActionId"]
            or value["actionEventId"] != provenance["actionEventId"] or value["payloadSha256"] != payload_sha
            or type(value["payloadBytes"]) is not int or value["payloadBytes"] != payload_bytes
            or type(value["nativeTraceId"]) is not str or _NATIVE_ID.fullmatch(value["nativeTraceId"]) is None
            or value["observationId"] != observation_identity(_observation(brain.brain_id, provenance, execution_id, payload_sha))
            or not all(is_mini_connected_digest(value[key]) for key in ("parameterChecksumBefore", "parameterChecksumAfter"))
            or value["parameterChecksumBefore"] == value["parameterChecksumAfter"] or type(value["trainingWindows"]) is not int
            or not 0 < value["trainingWindows"] <= payload_bytes + 1 or type(value["regions"]) is not list
            or value["regions"] != [region.identity.region_id for region in brain.decoder.regions]):
        raise ValueError("Connected Mini lost the exact selected tool learning receipt")
    return value, ref["sequence"]


def _packed_publications(host):
    # Mini streams are packed weights, FP32 masters, then optional packed
    # bias. A master-only/revision change cannot claim deployed learning.
    return tuple((owner, digests[0], digests[2:]) for owner, digests in _replay_publications((host,)))


def learn_connected_mini_action_result(worker, brain, *, evidence_id, execution_id, evidence_path, evidence_sha,
                                      provenance, payload_json, expected_root_sha, cancelled):
    from .brain import _iso_now

    mount, hosts = _mounted_graph(brain)
    if (worker is not mount.request.worker or "connectedExecution" in mount.checkpoint.selected_root
            or not all(is_mini_connected_digest(value) for value in (evidence_id, evidence_sha, expected_root_sha))
            or type(execution_id) is not str or str(uuid.UUID(execution_id)) != execution_id.lower() or type(provenance) is not dict
            or provenance.keys() != _HOST or provenance["format"] != _HOST_FORMAT or provenance["originBrainId"] != brain.brain_id
            or type(provenance["toolId"]) is not str or type(provenance["action"]) is not str
            or (provenance["toolId"], provenance["action"]) not in _UTILITY_ACTIONS or provenance["executionState"] != "complete"
            or provenance["dispatchStarted"] is not True or type(provenance["neuralActionId"]) is not str
            or _NATIVE_ID.fullmatch(provenance["neuralActionId"]) is None
            or any(type(provenance[key]) is not str or _ID.fullmatch(provenance[key]) is None for key in ("chatTurnId", "actionEventId"))
            or type(provenance["completedAt"]) is not str or "\0" in provenance["completedAt"]
            or sha256(f"{brain.brain_id}\0{execution_id}\0completed-action-result-v1".encode()).hexdigest() != evidence_id):
        raise ValueError("Connected Mini result learning requires one original completed read-only execution")
    if brain.config.online_learning is not True:
        raise ValueError("Connected Mini automatic result learning is disabled")
    operation = sha256(f"{brain.brain_id}\0{evidence_id}\0mini-action-result-v1".encode()).hexdigest()
    mount.require_checkpoint_authority(worker, brain, operation)
    reject_source(brain, logical_ids=("evidence:" + evidence_id, "action:" + provenance["actionEventId"]),
                  hashes=(evidence_sha,), turn_ids=(provenance["chatTurnId"],))

    def check():
        if cancelled():
            raise InterruptedError("Connected Mini tool learning stopped before Root publication")

    def response(record, duplicate):
        value, sequence = record
        return {"brainId": brain.brain_id, "evidenceId": evidence_id, "executionId": execution_id, "evidenceSha256": evidence_sha,
            "committed": True, "processed": not duplicate, "duplicate": duplicate, "sourceIdentity": operation, "commitSequence": sequence,
            "connectedMini": value, "connectedMiniSelectedRootSha256": mount.root_sha256}

    mutation_started = False
    payer = brain.resource_policy
    try:
        with _held_evidence(brain, evidence_path, evidence_id, evidence_sha, check) as (body, require_current):
            literal = _matched_payload(body, provenance, evidence_id, execution_id, payload_json)
            payload_bytes, payload_sha = len(literal), sha256(literal).hexdigest()
            reject_source(brain, hashes=(payload_sha,))
            reject_completed_action_payload(brain, payload_json, cancelled=cancelled)
            receipt_args = (operation, evidence_id, execution_id, evidence_sha, provenance, payload_sha, payload_bytes)
            with _open_selected_completed_turn_ledger(brain) as (ledger, extent):
                if ledger is None:
                    raise ConnectedMiniUnpairedActionResult("No native reply has selected this original tool result")
                prior = _checked_receipt(ledger, brain, extent, *receipt_args)
                if prior is not None:
                    require_current()
                    return response(prior, True)
                if mount.root_sha256 != expected_root_sha:
                    raise ValueError("Connected Mini no longer selects the reviewed tool learning Root")
                native_trace, observation_id = _native_pair(brain, ledger, extent, provenance, execution_id, payload_sha)
            regions = tuple(brain.decoder.regions)
            limit = min(payload_bytes + 2, brain.config.max_seq_len, brain._runtime_training_max_seq_len,
                        *(region.decoder.maximum_forward_tokens(1) for region in regions))
            if limit < 2:
                brain.working_attention_pager._pause("Connected Mini tool result needs a selected training token window", maximumForwardTokens=limit)

            def boundary(label):
                check()
                require_current()
                brain._check_neural_learning_boundary(label)

            def commit_cancelled():
                if cancelled():
                    return True
                require_current()
                return False

            regional = tuple(region.decoder.working_attention_pager for region in regions)
            resident = (_scoped_resident_saved_activation_hooks(regional, payer,
                lambda pager: _file_media_saved_activations(pager, "text", _relay_nested=True))
                if not brain.working_attention_pager.scratch_budget_bytes else nullcontext())
            with (payer.reserve_ram(65536 + 128 * payload_bytes + 32 * brain.memory.dimensions + 256 * limit,
                                    "Connected Mini actual read-only consequence and regional cues"),
                  torch.inference_mode(False), torch.no_grad()):
                cue = brain.memory.vector_for_text(payload_json)
                parameter_before = brain.parameter_checksum()
                before = tuple(_packed_publications(host) for host in hosts)
                boundary("Connected Mini selected tool result learning")
                with resident:
                    mutation_started = True
                    measured, windows = _text_objective(brain, hosts, payload_json, cue, limit, 1,
                                                        cancelled, boundary, sha256(literal).digest())
                parameter_after = brain.parameter_checksum()
                if (windows != (payload_bytes + limit - 1) // (limit - 1) or not math.isfinite(measured["loss"])
                        or any(old == _packed_publications(host) for old, host in zip(before, hosts, strict=True))
                        or parameter_before == parameter_after):
                    raise RuntimeError("Connected Mini tool result did not change all original packed contributors")
                brain.counters["training_steps"] += windows
                value = {"format": _FORMAT, "version": 1, "traceId": operation, "turnId": provenance["chatTurnId"],
                    "neuralActionId": provenance["neuralActionId"], "actionEventId": provenance["actionEventId"], "nativeTraceId": native_trace,
                    "observationId": observation_id, "payloadSha256": payload_sha, "payloadBytes": payload_bytes,
                    "parameterChecksumBefore": parameter_before, "parameterChecksumAfter": parameter_after,
                    "trainingWindows": windows, "regions": [region.identity.region_id for region in regions]}
                brain.conversation.append("trace", [{"id": operation, "kind": _KIND, "created_at": _iso_now(),
                    "attention_epoch": brain._attention_epoch(), "evidenceId": evidence_id, "executionId": execution_id,
                    "evidenceSha256": evidence_sha, "learning": value}])
                boundary("Connected Mini selected tool result publication")
                mount.commit_checkpoint(worker, brain, operation, cancelled=commit_cancelled)
            # After CAS Stop cannot turn a selected learning receipt into a
            # precommit cancellation or authorize another model/effect run.
            with _record(brain.engine_path, "brain.json", payer) as (root, stamp):
                if stamp != mount.root_sha256 or root != mount.checkpoint.selected_root:
                    raise RuntimeError("Connected Mini tool result lost its committed Root")
                with _open_completed_turn_image(brain.engine_path, brain.brain_id, root, payer, None) as (ledger, extent):
                    selected = None if ledger is None else _checked_receipt(ledger, brain, extent, *receipt_args)
                    if selected is None or selected[0] != value:
                        raise RuntimeError("Connected Mini tool result lost its selected packed receipt")
            mount.require_owner()
            return response(selected, False)
    except BaseException:
        if mutation_started:
            mount.retiring = True
        raise
