"""Native prospective action activity joined to actual observed source commits.

Predictions live in the existing checksum-chained conversation ledger. They
are never observations or permissions. The only teaching entry is the exact
completed-action spool, under its original hash-bound ingestion cursor and the
same all-six native learning transaction as other existing brain objectives.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os

import torch
from torch.nn import functional as F

from .native_action_protocol import action_fingerprint
from .ultra_native_regional import UltraRegionalHeads
from .ultra_action_spatial import (spatial_from_output, last_observed_spatial, validate_before_spatial,
    comparable_spatial, retain_observed_spatial)
from .ultra_tool_timing import validate_tool_timing


FORMAT = "omni-ultra-native-action-prediction"
_ACTIVE = ContextVar("omni_ultra_authenticated_action_outcome", default=None)
_PENDING = "_ultra_native_action_prediction"


def _json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _sha(value): return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


def _effect(action):
    if action.get("toolId") == "modality.imagine":
        arguments = dict(action.get("arguments", {}))
        arguments.pop("neuralActionId", None); arguments.pop("chatTurnId", None)
        action = {**action, "arguments": arguments}
    return action_fingerprint(action)


def _source_unchanged(context):
    descriptor = os.open(context.path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    checksum = hashlib.sha256()
    with os.fdopen(descriptor, "rb") as stream:
        for piece in iter(lambda: stream.read(65536), b""): checksum.update(piece)
    if checksum.hexdigest() != context.source_sha:
        raise ValueError("native outcome's immutable observed evidence changed")


def _heads(brain):
    value = getattr(brain.modalities, "ultra_regional", None)
    if type(value) is not UltraRegionalHeads:
        raise ValueError("Ultra action feedback has no actual native regional-head closure")
    return value


def _vector(value, width, label):
    if (type(value) is not list or len(value) != width or
            any(type(part) not in (int, float) or not math.isfinite(part) for part in value)):
        raise ValueError("Ultra action " + label + " is not recorded finite native activity")
    return value


def _mean_rows(embedding, ids, width, *, device, offset=0):
    if not ids: raise ValueError("observed action activity has no actual bytes/tokens")
    total = None
    for start in range(0, len(ids), 64):
        indices = torch.tensor([int(value) + offset for value in ids[start:start + 64]], dtype=torch.long, device=device)
        values = embedding(indices)
        if values.shape != (indices.numel(), width) or not bool(torch.isfinite(values).all()):
            raise ValueError("observed action bytes have incompatible native concept activity")
        subtotal = values.sum(dim=0, keepdim=True)
        total = subtotal if total is None else total + subtotal
    return F.normalize(total / len(ids), dim=-1)


def _arguments(brain, action):
    heads = _heads(brain)
    def size(value):
        if type(value) is str: return 128 + len(value) * 8
        if type(value) is dict: return 256 + sum(size(key) + size(part) for key, part in value.items())
        if type(value) in (list, tuple): return 128 + sum(size(part) for part in value)
        if value is None or type(value) in (bool, int, float): return 128
        raise ValueError("native action argument is not inert closed JSON")
    payload = [action.get("toolId"), action.get("action"), action.get("arguments", {})]
    embedding = brain.decoder.action_argument_head.token_embedding
    device = heads.heads["transition"].owner._autograd_trigger.device
    with heads._activity(16384 + size(payload) * 4, device) as reservation:
        content = _json(payload).encode("utf-8")
        return heads._retain(_mean_rows(embedding, content, heads.idea_dim, device=device), reservation)


def _observed(brain, record):
    # Only authenticated observed output/error, never the predicted state,
    # expected answer, planned tool arguments or simulated content as a fact.
    provenance = record["provenance"]
    content = _json({"executionState": provenance["executionState"], "outputPresent": record["outputPresent"],
        **({"output": record["output"]} if record["outputPresent"] else {}),
        **({"executionError": provenance["executionError"]} if provenance.get("executionError") is not None else {})})
    from .tokenizer import ByteTokenizer
    if type(brain.tokenizer) is not ByteTokenizer:
        raise ValueError("native outcome tokenization requires the actual byte-token protocol")
    with torch.no_grad():
        heads = _heads(brain)
        return _mean_rows(brain.decoder.embedding, content.encode("utf-8"), heads.idea_dim,
            device=heads.heads["transition"].owner._autograd_trigger.device,
            offset=brain.tokenizer.byte_offset).detach()


def _spatial(value, *, tool_id=None):
    return spatial_from_output(value, tool_id=tool_id)


@torch.no_grad()
def _prepare_prediction(brain, action, state):
    """Materialize selected-dispatch activity under publish_prediction's lease."""
    if getattr(brain.config, "hardware_tier", None) != "ultra-workstation": return
    if type(action) is not dict or not isinstance(action.get("toolId"), str) or not isinstance(action.get("action"), str): return
    if _PENDING in action: return
    heads = _heads(brain)
    if (not isinstance(state, torch.Tensor) or state.shape != (1, heads.idea_dim)
            or not bool(torch.isfinite(state).all()) or action.get("kind") not in heads.action_kinds):
        raise ValueError("Ultra prospective action lost its actual shared neural state")
    arguments = _arguments(brain, action)
    # An action's coordinates are an intention, never a measurement. Only a
    # retained, authenticated earlier tool result supplies a before pose.
    spatial = last_observed_spatial(brain)
    coordinates = None if spatial is None else state.new_tensor([spatial["position"]])
    predicted = heads.predict(state, arguments, spatial=coordinates, spatial_valid=spatial is not None)
    action[_PENDING] = {"format": FORMAT, "version": 1, "brainId": brain.brain_id,
        "kind": action["kind"], "toolId": action["toolId"], "action": action["action"],
        "effectSha256": _effect(action), "beforeState": state.detach().cpu().reshape(-1).tolist(),
        "argumentState": arguments.detach().cpu().reshape(-1).tolist(),
        "predictedState": predicted["state"].detach().cpu().reshape(-1).tolist(),
        "predictedSpatialDelta": predicted["spatialDelta"].detach().cpu().reshape(-1).tolist(),
        "spatial": spatial,
        "headRevisions": {name: projection.owner.revision for name, projection in heads.heads.items()},
        "verified": False, "simulated": False}


def _persist_prediction(brain, action, *, turn_id):
    """Only selected/executable outward actions enter the durable source ledger."""
    if getattr(brain.config, "hardware_tier", None) != "ultra-workstation": return
    prediction = action.get(_PENDING)
    if prediction is None: return
    identifier = action.get("actionId")
    if (type(identifier) is not str or len(identifier) != 32 or any(char not in "0123456789abcdef" for char in identifier)
            or prediction.get("effectSha256") != _effect(action)):
        raise ValueError("selected Ultra action changed after native prediction")
    record_id = "ultra-action-prediction:" + identifier
    old = brain.conversation.payload_by_id("trace", record_id)
    if old is not None:
        if (old.get("prediction", {}).get("effectSha256") != prediction["effectSha256"]
                or old.get("turnId") != turn_id):
            raise ValueError("Ultra action prediction source identity conflicts")
        record = old
    else:
        record = {"id": record_id, "kind": "ultra-action-prediction", "actionId": identifier,
            "turnId": str(turn_id), "created_at": datetime.now(timezone.utc).isoformat(),
            "attention_epoch": brain._attention_epoch(), "prediction": dict(prediction)}
        brain.conversation.append("trace", (record,))
    reference = brain.conversation.entry_reference("trace", record_id)
    action["ultraPrediction"] = {"format": FORMAT, "version": 1, "sourceRef": reference["sourceRef"],
        "sourceDigest": reference["sourceDigest"], "predictionSha256": _sha(record["prediction"]), "verified": False}
    # Activity is already durable; expose only its bounded source pointer in
    # action cards/continuations, not a duplicate raw internal vector payload.
    action.pop(_PENDING, None)


@torch.no_grad()
def publish_prediction(brain, action, state, *, turn_id):
    """One admitted selected-dispatch lifetime; private branches keep no list.

    The state is sampled at selected dispatch, before the host can execute the
    action. It is not represented as the private branch's historical choice
    state, and it cannot become an observation or a permission.
    """
    if (getattr(brain.config, "hardware_tier", None) != "ultra-workstation" or type(action) is not dict
            or not isinstance(action.get("toolId"), str) or not isinstance(action.get("action"), str)):
        return
    if action.get("ultraPrediction") is not None: return
    heads = _heads(brain)
    # JSON float/list materialization plus SQLite serialization are held only
    # until the existing ledger owns the exact record; outward state is a
    # bounded reference. No new branch-owner/checkpoint family is necessary.
    try:
        with heads._activity(65536 + heads.idea_dim * 4096,
                heads.heads["transition"].owner._autograd_trigger.device):
            try:
                action.pop(_PENDING, None)
                _prepare_prediction(brain, action, state)
                action[_PENDING]["predictionBoundary"] = "selected-dispatch-before-host-execution"
                _persist_prediction(brain, action, turn_id=turn_id)
            finally:
                action.pop(_PENDING, None)
    finally:
        action.pop(_PENDING, None)


@dataclass
class _Outcome:
    brain: object
    evidence_id: str
    execution_id: str
    path: object
    source_sha: str
    provenance: dict
    record: dict
    ticket: dict
    source_ref: dict
    applied: bool = False
    receipt: object = None
    committed: bool = False
    learning_sha: object = None
    media_sum: object = None
    media_windows: int = 0
    prediction_brain: object = None
    prediction_id: object = None
    inherited_artifact: object = None


@contextmanager
def observed_outcome(brain, *, evidence_id, execution_id, path, source_sha, provenance):
    if getattr(brain.config, "hardware_tier", None) != "ultra-workstation" or not provenance.get("neuralActionId"):
        yield None; return
    if _ACTIVE.get() is not None: raise ValueError("native outcome source scopes cannot overlap recursively")
    from .ultra_inherited_imagination_observation import current_inherited_artifact_learning
    inherited = current_inherited_artifact_learning(brain)
    prediction_brain = brain if inherited is None else inherited.child
    heads = _heads(prediction_brain)
    reservation = None
    context = None
    try:
        size = os.stat(path, follow_symlinks=False).st_size
        with heads._activity(131072 + size * 64 + heads.idea_dim * 512,
                heads.heads["transition"].owner._autograd_trigger.device) as reservation:
            pass
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        with os.fdopen(descriptor, "rb") as stream:
            if os.fstat(stream.fileno()).st_size != size: raise ValueError("completed action source geometry changed")
            raw = stream.read(size + 1)
        if len(raw) != size or hashlib.sha256(raw).hexdigest() != source_sha:
            raise ValueError("completed action source bytes changed before native credit")
        record = json.loads(raw)
        source_provenance = ({key: value for key, value in record.items() if key not in
            {"evidenceId", "executionId", "startedAt", "learningRoute", "arguments", "outputPresent", "output"}}
            if type(record) is dict else None)
        if (type(record) is not dict or record.get("evidenceId") != evidence_id or record.get("executionId") != execution_id
                or source_provenance != dict(provenance) or type(record.get("arguments")) is not dict
                or type(record.get("outputPresent")) is not bool or record["outputPresent"] != ("output" in record)
                or provenance.get("originBrainId") != brain.brain_id
                or provenance.get("executionState") not in ("complete", "failed")
                or provenance.get("executionState") == "failed" and provenance.get("dispatchStarted") is not True):
            raise ValueError("native outcome is not an authenticated observed terminal action")
        # Internal normalized access only. The immutable captured bytes and
        # their original flat host schema/hash are never rewritten.
        record["provenance"] = dict(provenance)
        identifier = provenance["neuralActionId"] if inherited is None else inherited.selection.data["sourceActionId"]
        source_ref = prediction_brain.conversation.entry_reference("trace", "ultra-action-prediction:" + identifier)
        stored = prediction_brain.conversation.payload_by_id("trace", "ultra-action-prediction:" + identifier)
        if source_ref is None or stored is None:
            raise ValueError("native action outcome waits for its exact selected prediction source")
        ticket = stored.get("prediction")
        if (type(ticket) is not dict or ticket.get("format") != FORMAT or ticket.get("version") != 1
                or ticket.get("brainId") != prediction_brain.brain_id or ticket.get("verified") is not False or ticket.get("simulated") is not False
                or ticket.get("predictionBoundary") != "selected-dispatch-before-host-execution"
                or ticket.get("toolId") != provenance["toolId"] or ticket.get("action") != provenance["action"]
                or ticket.get("kind") not in heads.action_kinds
                or (provenance.get("chatTurnId") is not None and provenance["chatTurnId"] != stored.get("turnId")
                    if inherited is None else inherited.selection.data["sourceTurnId"] != stored.get("turnId"))
                or ticket.get("effectSha256") != _effect({"kind": ticket.get("kind"), "toolId": provenance["toolId"],
                    "action": provenance["action"], "arguments": record["arguments"]})):
            raise ValueError("completed action does not match its same-brain prospective source")
        if inherited is not None:
            inherited.require(brain)
            if (source_ref != inherited.selection.data["predictionRef"] or _sha(ticket) != inherited.selection.data["predictionSha256"]
                    or provenance["neuralActionId"] != inherited.selection.data["rootActionId"]
                    or execution_id != inherited.binding[2]):
                raise ValueError("native consequence cannot relabel its original child prediction/Root execution")
        for name in ("beforeState", "argumentState", "predictedState"): _vector(ticket.get(name), heads.idea_dim, name)
        _vector(ticket.get("predictedSpatialDelta"), 4, "predicted spatial delta")
        validate_before_spatial(prediction_brain, ticket.get("spatial"), source_ref)
        timing = validate_tool_timing(provenance.get("ultraTiming"), brain_id=brain.brain_id, execution_id=execution_id)
        observed_spatial = _spatial(record.get("output"), tool_id=provenance["toolId"]) if record["outputPresent"] else None
        payload = {"outputPresent": record["outputPresent"], **({"output": record["output"]} if record["outputPresent"] else {}),
            **({"executionState": "failed", "dispatchStarted": True,
                **({"executionError": provenance["executionError"]} if provenance.get("executionError") is not None else {})}
                if provenance["executionState"] == "failed" else {})}
        retain_observed_spatial(prediction_brain, spatial=observed_spatial, timing=timing, turn_id=stored["turnId"],
            native_id=identifier, action_event_id=provenance["actionEventId"], execution_id=execution_id,
            tool_id=provenance["toolId"], action=provenance["action"], completed_at=provenance["completedAt"], payload_sha256=_sha(payload))
        context = _Outcome(brain, evidence_id, execution_id, path, source_sha, dict(provenance), record, ticket, source_ref)
        context.prediction_brain, context.prediction_id, context.inherited_artifact = prediction_brain, identifier, inherited
        context.learning_sha = source_sha if inherited is None or inherited.failed else inherited.publication.record["sha256"]
        token = _ACTIVE.set(context)
        try: yield context
        finally: _ACTIVE.reset(token)
    finally:
        if reservation is not None: reservation.close(committed=bool(context and context.committed))


def apply_before_source_commit(brain, *, content_sha256, record_count, partial_window, transaction_id, source_identity):
    """Called before the existing ingestion cursor/save, never after commit."""
    context = _ACTIVE.get()
    if context is None: return None
    if (context.brain is not brain or content_sha256 != context.learning_sha or type(record_count) is not int):
        raise ValueError("native outcome credit entered a foreign ingestion transaction")
    if partial_window or record_count < 1: return None
    if record_count != 1: raise ValueError("completed action evidence is not its exact single-record source")
    if context.applied: return context.receipt
    _source_unchanged(context)
    prediction_brain = context.prediction_brain or brain
    prediction_id = context.prediction_id or context.provenance["neuralActionId"]
    if context.inherited_artifact is not None:
        context.inherited_artifact.require(brain)
        if not context.inherited_artifact.failed and (context.media_sum is None or context.media_windows < 1):
            raise ValueError("native imagination consequence requires actual complete original-child media, never JSON-as-pixels")
    current = prediction_brain.conversation.entry_reference("trace", "ultra-action-prediction:" + prediction_id)
    if current != context.source_ref: raise ValueError("native prediction source changed before observed credit")
    from .ultra_native_training import native_training_batch
    from .ultra_inherited_imagination_observation import inherited_artifact_mutation
    heads = _heads(prediction_brain)
    device = heads.heads["transition"].owner._autograd_trigger.device
    with inherited_artifact_mutation(brain), native_training_batch(prediction_brain):
        before = torch.tensor([context.ticket["beforeState"]], dtype=torch.float32, device=device)
        action = {"kind": context.ticket["kind"], "toolId": context.provenance["toolId"],
            "action": context.provenance["action"], "arguments": context.record["arguments"]}
        argument = _arguments(prediction_brain, action)
        observed = (_observed(prediction_brain, context.record) if context.media_sum is None else
            F.normalize(context.media_sum.to(device=device) / context.media_windows, dim=-1).detach())
        prior = context.ticket.get("spatial")
        after = _spatial(context.record.get("output"), tool_id=context.provenance["toolId"]) if context.record["outputPresent"] else None
        validate_before_spatial(prediction_brain, prior, context.source_ref)
        timing = validate_tool_timing(context.provenance.get("ultraTiming"), brain_id=brain.brain_id, execution_id=context.execution_id)
        comparable = comparable_spatial(prior, after, timing)
        coordinates = None if not comparable else before.new_tensor([_vector(prior["position"], 4, "prior spatial observation")])
        actual_coordinates = None if not comparable else before.new_tensor([after[1]])
        elapsed = timing["elapsedMicros"] / 1_000_000.
        loss = heads.outcome_loss(before, argument, observed, action_kind=context.ticket["kind"],
            succeeded=context.provenance["executionState"] == "complete", spatial=coordinates,
            observed_spatial=actual_coordinates, spatial_valid=bool(comparable), elapsed=elapsed)
        if not bool(torch.isfinite(loss)): raise ValueError("native action outcome objective is nonfinite")
        loss.backward()
        error = float(F.mse_loss(before.new_tensor([context.ticket["predictedState"]]), observed).detach())
    _source_unchanged(context)
    if prediction_brain.conversation.entry_reference("trace", "ultra-action-prediction:" + prediction_id) != context.source_ref:
        raise ValueError("prediction source changed during native outcome learning; outer source recovery is required")
    brain.counters["training_steps"] = int(brain.counters.get("training_steps", 0)) + 1
    if prediction_brain is not brain:
        prediction_brain.counters["training_steps"] = int(prediction_brain.counters.get("training_steps", 0)) + 1
    context.applied = True
    context.receipt = {"format": "omni-ultra-native-observed-outcome-credit", "version": 1,
        "evidenceId": context.evidence_id, "executionId": context.execution_id, "contentSha256": context.learning_sha,
        "evidenceSha256": context.source_sha, "transactionId": transaction_id, "sourceIdentity": source_identity,
        "predictionSource": dict(context.source_ref), "observedStateError": error,
        "spatialFrameComparable": bool(comparable), "simulatedEvidenceCredited": False,
        "creditRule": "current-native-transition-from-recorded-before-state-not-exact-historical-bptt"}
    if context.inherited_artifact is not None:
        context.receipt["originalContributor"] = {"sourceBrainId": prediction_brain.brain_id,
            "sourceActionId": prediction_id, "rootActionId": context.provenance["neuralActionId"],
            "rootExecutionId": context.inherited_artifact.selection.data["rootExecutionId"],
            "participantSha256": context.inherited_artifact.selection.data_sha}
    return context.receipt


def validate_credit(value, *, content_sha256, transaction_id, source_identity):
    fields = {"format", "version", "evidenceId", "executionId", "contentSha256", "evidenceSha256", "transactionId", "sourceIdentity",
        "predictionSource", "observedStateError", "spatialFrameComparable", "simulatedEvidenceCredited", "creditRule"}
    optional = {"originalContributor"} if type(value) is dict and "originalContributor" in value else set()
    if (type(value) is not dict or set(value) != fields | optional or value["format"] != "omni-ultra-native-observed-outcome-credit"
            or type(value["version"]) is not int or value["version"] != 1
            or value["contentSha256"] != content_sha256 or value["transactionId"] != transaction_id
            or value["sourceIdentity"] != source_identity or value["simulatedEvidenceCredited"] is not False
            or type(value["spatialFrameComparable"]) is not bool or type(value["observedStateError"]) not in (int, float)
            or not math.isfinite(value["observedStateError"]) or value["observedStateError"] < 0
            or value["creditRule"] != "current-native-transition-from-recorded-before-state-not-exact-historical-bptt"):
        raise ValueError("native outcome credit has another closed source/cursor contract")
    import uuid
    try: uuid.UUID(value["executionId"])
    except (ValueError, TypeError, AttributeError): raise ValueError("native outcome execution identity is invalid") from None
    for key in ("evidenceId", "contentSha256", "evidenceSha256", "transactionId", "sourceIdentity"):
        part = value[key]
        if type(part) is not str or len(part) != 64 or any(char not in "0123456789abcdef" for char in part):
            raise ValueError("native outcome credit source digest is invalid")
    source = value["predictionSource"]
    if (type(source) is not dict or set(source) != {"sequence", "sourceRef", "sourceDigest", "rowDigest", "attentionEpoch", "recordedAt"}
            or type(source["sequence"]) is not int or source["sequence"] < 1
            or type(source["attentionEpoch"]) is not int or source["attentionEpoch"] < 0
            or type(source["recordedAt"]) is not str or type(source["sourceRef"]) is not str
            or not source["sourceRef"].startswith("trace:ultra-action-prediction:")):
        raise ValueError("native outcome credit lost its exact prediction source")
    for key in ("sourceDigest", "rowDigest"):
        part = source[key]
        if type(part) is not str or len(part) != 64 or any(char not in "0123456789abcdef" for char in part):
            raise ValueError("native prediction source digest is invalid")
    result = {**value, "predictionSource": dict(source)}
    if optional:
        contributor = value["originalContributor"]
        if (type(contributor) is not dict or set(contributor) != {"sourceBrainId", "sourceActionId", "rootActionId", "rootExecutionId", "participantSha256"}
                or any(type(contributor[name]) is not str or not contributor[name] or len(contributor[name]) > 128
                    or any(char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-" for char in contributor[name])
                    for name in ("sourceBrainId", "rootExecutionId"))
                or any(type(contributor[name]) is not str or len(contributor[name]) != size
                    or any(char not in "0123456789abcdef" for char in contributor[name])
                    for name, size in (("sourceActionId", 32), ("rootActionId", 32), ("participantSha256", 64)))
                or source["sourceRef"] != "trace:ultra-action-prediction:" + contributor["sourceActionId"]):
            raise ValueError("native outcome lost its closed original-contributor DATA address")
        result["originalContributor"] = dict(contributor)
    return result


def resume_checkpoint_credit(brain, checkpoint):
    context = _ACTIVE.get()
    if context is None or "ultraOutcomeCredit" not in checkpoint: return
    if context.brain is not brain: raise ValueError("native outcome cursor belongs to another brain")
    receipt = validate_credit(checkpoint["ultraOutcomeCredit"], content_sha256=context.learning_sha,
        transaction_id=checkpoint["transactionId"], source_identity=checkpoint["sourceIdentity"])
    if (receipt["evidenceId"] != context.evidence_id or receipt["executionId"] != context.execution_id
            or receipt["evidenceSha256"] != context.source_sha or receipt["predictionSource"] != context.source_ref
            or checkpoint["committedRecords"] != 1):
        raise ValueError("native outcome cursor does not own these exact recorded prediction/effect sources")
    inherited = context.inherited_artifact
    expected = None if inherited is None else {"sourceBrainId": context.prediction_brain.brain_id,
        "sourceActionId": context.prediction_id, "rootActionId": context.provenance["neuralActionId"],
        "rootExecutionId": inherited.selection.data["rootExecutionId"], "participantSha256": inherited.selection.data_sha}
    if receipt.get("originalContributor") != expected:
        raise ValueError("native outcome cursor changed its actual selected original contributor")
    context.applied, context.receipt = True, receipt


def bind_selected_image(brain, selected):
    context = _ACTIVE.get()
    if context is None: return
    from .web_image_observation import validate_selection
    safe = validate_selection(selected, brain_id=brain.brain_id, turn_id=context.provenance.get("chatTurnId"))
    if (context.brain is not brain or context.provenance["toolId"] != "web.fetch"
            or context.provenance["action"] != "inspect-image" or _sha(safe) != _sha(context.record.get("output"))):
        raise ValueError("native outcome cannot acquire an unrelated selected image learning source")
    context.learning_sha = safe["download"]["sha256"]


def observe_media_embedding(brain, embedding, content_sha256):
    context = _ACTIVE.get()
    if context is None or (context.prediction_brain or context.brain) is not brain or context.learning_sha != content_sha256 or context.learning_sha == context.source_sha:
        return
    value = embedding.detach().float().cpu()
    if value.shape != (1, _heads(brain).idea_dim) or not bool(torch.isfinite(value).all()):
        raise ValueError("observed selected media has incompatible native concept activity")
    context.media_sum = value.clone() if context.media_sum is None else context.media_sum + value
    context.media_windows += 1


def capture_inherited_media_observation(record):
    """Bounded activity DATA for the SAME original source's window commit."""
    from .ultra_inherited_imagination_observation import require_inherited_media_record
    record = require_inherited_media_record(record)
    context = _ACTIVE.get()
    owner = record.owner
    if (context is None or context.inherited_artifact is not owner or context.brain is not owner.root
            or context.prediction_brain is not owner.child or context.source_sha != owner.binding[1]
            or context.execution_id != owner.binding[2] or context.learning_sha != owner.publication.record["sha256"]):
        raise ValueError("media observation cursor lost its actual original outcome/source")
    if context.media_sum is None:
        if context.media_windows: raise ValueError("original media observation count has no actual activity")
        return None
    value = context.media_sum
    if (value.shape != (1, owner.child.config.idea_dim) or value.dtype != torch.float32
            or str(value.device) != "cpu" or not bool(torch.isfinite(value).all()) or context.media_windows < 1):
        raise ValueError("original media observation changed its actual activity geometry")
    return {"windows": context.media_windows, "sum": value[0].tolist()}


def restore_inherited_media_observation(record, value):
    """No teaching: restore only the original committed observation aggregate."""
    from .ultra_inherited_imagination_observation import require_inherited_media_record
    record = require_inherited_media_record(record)
    context = _ACTIVE.get(); owner = record.owner
    if (context is None or context.inherited_artifact is not owner or context.brain is not owner.root
            or context.prediction_brain is not owner.child or context.source_sha != owner.binding[1]
            or context.execution_id != owner.binding[2] or context.learning_sha != owner.publication.record["sha256"]
            or context.applied or record.cursor is None or value is not record.cursor["observedMedia"]):
        raise ValueError("original media observation has no current bound ingestion continuation")
    if value is None: return
    _vector(value["sum"], owner.child.config.idea_dim, "committed original media sum")
    if value["windows"] != record.cursor["streams"]["primary"]["windows"]:
        raise ValueError("original media observation omitted a committed sensory window")
    if context.media_sum is not None or context.media_windows:
        raise ValueError("original media observation cannot rebase or repeat its live aggregate")
    context.media_sum = torch.tensor([value["sum"]], dtype=torch.float32, device="cpu")
    context.media_windows = value["windows"]


def current_source_receipt(brain):
    value = _ACTIVE.get()
    return {**value.receipt, "predictionSource": dict(value.receipt["predictionSource"])} if value is not None and value.brain is brain and value.receipt is not None else None


__all__ = ["publish_prediction", "observed_outcome", "apply_before_source_commit", "current_source_receipt",
    "validate_credit", "resume_checkpoint_credit", "bind_selected_image", "observe_media_embedding"]
