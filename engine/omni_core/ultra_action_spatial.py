"""Previously observed tool poses, never requested/imagined coordinates.

The existing checked conversation ledger owns these small source receipts.
There is no separate mutable pose cache or new checkpoint owner. Full result
bytes remain in their original observation/evidence source.
"""
from __future__ import annotations

import hashlib
import math

from .ultra_tool_timing import validate_tool_timing

FORMAT = "omni-ultra-observed-spatial-source"
PREFIX = "ultra-observed-spatial:"
_FIELDS = {"id", "format", "version", "brainId", "executionId", "neuralActionId", "frame", "position", "ultraTiming",
    "observationId", "payloadSha256", "predictionSource", "created_at", "attention_epoch"}


def _position(value):
    if (type(value) is not list or len(value) != 4 or
            any(type(part) not in (int, float) or not math.isfinite(part) for part in value)):
        raise ValueError("observed spatial position lacks four finite coordinates")
    return list(value)


def spatial_from_output(value, *, tool_id=None):
    if type(value) is not dict: return None
    observation = value.get("spatialObservation")
    if type(observation) is dict and set(observation) == {"frame", "position"}:
        frame = observation["frame"]
        if type(frame) is str and frame and len(frame) <= 256:
            return frame, _position(observation["position"])
    coordinates = value.get("coords")
    if (type(coordinates) is dict and tool_id == "system.location" and value.get("format") == "omni-location"
            and type(value.get("version")) is int and value["version"] == 1
            and value.get("coordinateSystem") == "WGS84" and value.get("source") == "device-geolocation"):
        latitude, longitude = coordinates.get("latitude"), coordinates.get("longitude")
        if (type(latitude) in (int, float) and type(longitude) in (int, float)
                and math.isfinite(latitude) and math.isfinite(longitude)
                and -90 <= latitude <= 90 and -180 <= longitude <= 180):
            return "WGS84-normalized-longitude-latitude", [longitude / 180., latitude / 90., 0., 0.]
    return None


def _owner_prefix(brain):
    return PREFIX + hashlib.sha256(brain.brain_id.encode()).hexdigest() + ":"


def _prediction(brain, native_id):
    identifier = "ultra-action-prediction:" + native_id
    record = brain.conversation.payload_by_id("trace", identifier)
    source = brain.conversation.entry_reference("trace", identifier)
    if (record is None or source is None or record.get("prediction", {}).get("brainId") != brain.brain_id):
        raise ValueError("observed pose lacks its actual same-brain selected action source")
    return record, source


def retain_observed_spatial(brain, *, spatial, timing, turn_id, native_id, action_event_id,
        execution_id, tool_id, action, completed_at, payload_sha256, observation=None):
    if spatial is None: return
    receipt = {"format": "omni-chat-tool-observation-v1", "brainId": brain.brain_id, "turnId": turn_id,
        "neuralActionId": native_id, "actionEventId": action_event_id, "executionId": execution_id,
        "toolId": tool_id, "action": action, "completedAt": completed_at, "payloadSha256": payload_sha256,
        "ultraTiming": timing}
    from .ultra_inherited_tool_timing import validate_observation_timing, observation_identity
    receipt["observationId"] = observation_identity(receipt)
    if observation is not None and any(observation.get(key) != part for key, part in receipt.items()):
        raise ValueError("observed pose changed its actual admitted tool receipt")
    timing = validate_observation_timing(receipt, brain_id=brain.brain_id, turn_id=turn_id, brain=brain)
    selected, source = _prediction(brain, native_id)
    ticket = selected["prediction"]
    if (selected.get("turnId") != turn_id or ticket.get("toolId") != tool_id or ticket.get("action") != action
            or type(payload_sha256) is not str or len(payload_sha256) != 64
            or any(char not in "0123456789abcdef" for char in payload_sha256)):
        raise ValueError("observed pose changed its exact selected tool/result source")
    observed_id = receipt["observationId"]
    identifier = _owner_prefix(brain) + hashlib.sha256(execution_id.encode()).hexdigest()
    record = {"id": identifier, "format": FORMAT, "version": 1, "brainId": brain.brain_id,
        "executionId": execution_id, "neuralActionId": native_id, "frame": spatial[0], "position": _position(spatial[1]),
        "ultraTiming": timing, "observationId": observed_id, "payloadSha256": payload_sha256,
        "predictionSource": source, "created_at": completed_at, "attention_epoch": source["attentionEpoch"]}
    if timing["brainId"] != brain.brain_id:
        # Keep dispatch authorship separate from the receiving source brain.
        # A future before-pose read must reprove this exact mapped receipt;
        # the checked ledger alone is not foreign root execution authority.
        record.update(version=2, observationReceipt=receipt)
    # The canonical body is identical for a live receipt and its later durable
    # learning source. Delivery/learning retries cannot make it a newer pose.
    brain.conversation.append("trace", (record,))


def retain_live_spatial(brain, observation):
    from .chat_tool_observation import _RetainedObservation
    if type(observation) is not _RetainedObservation:
        raise ValueError("live observed pose requires its actually admitted result owner")
    spatial = observation.observed_spatial
    if spatial is None: return
    retain_observed_spatial(brain, spatial=spatial, timing=observation.get("ultraTiming"), turn_id=observation["turnId"],
        native_id=observation["neuralActionId"], action_event_id=observation["actionEventId"], execution_id=observation["executionId"],
        tool_id=observation["toolId"], action=observation["action"], completed_at=observation["completedAt"],
        payload_sha256=observation["payloadSha256"], observation=observation)


def _read_source(brain, identifier):
    record = brain.conversation.payload_by_id("trace", identifier)
    reference = brain.conversation.entry_reference("trace", identifier)
    if (record is None or reference is None or record.get("format") != FORMAT or type(record.get("version")) is not int
            or (record["version"], frozenset(record)) not in ((1, frozenset(_FIELDS)), (2, frozenset(_FIELDS | {"observationReceipt"})))
            or record.get("brainId") != brain.brain_id or record.get("id") != identifier
            or type(record.get("frame")) is not str or not record["frame"] or len(record["frame"]) > 256):
        raise ValueError("before-action spatial source has another observed owner")
    _position(record.get("position"))
    selected, selected_ref = _prediction(brain, record["neuralActionId"])
    if record["version"] == 1:
        validate_tool_timing(record.get("ultraTiming"), brain_id=brain.brain_id, execution_id=record.get("executionId"))
    else:
        from .chat_tool_observation import FIELDS as OBSERVATION_FIELDS
        from .ultra_inherited_tool_timing import validate_observation_timing, observation_identity
        observed = record["observationReceipt"]
        if (type(observed) is not dict or set(observed) != OBSERVATION_FIELDS - {"payloadJson"} | {"ultraTiming"}
                or observed.get("brainId") != brain.brain_id or observed.get("turnId") != selected.get("turnId")
                or observed.get("neuralActionId") != record["neuralActionId"] or observed.get("executionId") != record["executionId"]
                or observed.get("toolId") != selected["prediction"].get("toolId") or observed.get("action") != selected["prediction"].get("action")
                or observed.get("completedAt") != record["created_at"] or observed.get("payloadSha256") != record["payloadSha256"]
                or observed.get("observationId") != record["observationId"] or observed.get("ultraTiming") != record["ultraTiming"]
                or observation_identity(observed) != record["observationId"]):
            raise ValueError("foreign observed pose lost its original exact routed tool receipt")
        validate_observation_timing(observed, brain_id=brain.brain_id, turn_id=observed["turnId"], brain=brain)
    if selected_ref != record.get("predictionSource") or selected_ref["sequence"] >= reference["sequence"]:
        raise ValueError("before-action spatial source lost its original actual selected effect")
    return record, reference


def last_observed_spatial(brain):
    epoch = brain._attention_epoch()
    selected = brain.conversation.connection.execute(
        "SELECT entry_key,length(payload_json) FROM entries WHERE kind='trace' AND entry_key GLOB ? AND attention_epoch=? ORDER BY sequence DESC LIMIT 1",
        ("trace:" + _owner_prefix(brain) + "*", epoch)).fetchone()
    if selected is None: return None
    if selected[1] > 16384: raise ValueError("observed pose source exceeds its admitted compact receipt")
    from .ultra_inherited_tool_timing import UltraInheritedTimingAuthorityUnavailable
    try: record, source = _read_source(brain, str(selected[0])[len("trace:"):])
    except UltraInheritedTimingAuthorityUnavailable:
        # The original audit/source remains in the checked ledger. Without an
        # actual current source authority it is not a verified current pose.
        return None
    return {"frame": record["frame"], "position": list(record["position"]), "source": source, "ultraTiming": dict(record["ultraTiming"])}


def validate_before_spatial(brain, value, prediction_source):
    if value is None: return None
    if type(value) is not dict or set(value) != {"frame", "position", "source", "ultraTiming"} or type(value["source"]) is not dict:
        raise ValueError("requested coordinates are not an observed before-action source")
    reference = value["source"]
    source_ref = reference.get("sourceRef")
    if type(source_ref) is not str or not source_ref.startswith("trace:" + PREFIX):
        raise ValueError("before-action pose lacks its exact observed source reference")
    record, actual = _read_source(brain, source_ref[len("trace:"):])
    if (actual != reference or record["frame"] != value["frame"] or record["position"] != value["position"]
            or record["ultraTiming"] != value["ultraTiming"] or actual["sequence"] >= prediction_source["sequence"]
            or actual["attentionEpoch"] != prediction_source["attentionEpoch"]):
        raise ValueError("before-action observed frame changed or was received after selection")
    return value


def comparable_spatial(before, after, timing):
    if before is None or after is None or before["frame"] != after[0]: return False
    prior = before["ultraTiming"]
    return prior["clockId"] == timing["clockId"] and prior["completedMicros"] <= timing["dispatchMicros"]
