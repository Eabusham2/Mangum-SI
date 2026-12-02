"""Selected earlier activity joined to explicit later feedback in one brain.

Original source refs authenticate what actually contributed. The current
native controller separately owns today's update/rollback boundary; historical
weights need not equal current weights. This is approximate local eligibility,
not a reward model, invented spike pairs or historical backpropagation.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
import copy
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

import torch

from .conversation_ledger import NeuralConversationLedger
from .persistence import read_json
from .offload import NeuralStateResourcePause
from .slow_state_snapshot import snapshot_metadata_bytes
from .standard_regional import standard_regional_for
from .standard_regional_eligibility import (StandardRegionalContribution, validate_contribution,
    validate_snapshot, contribution_values, contribution_digest, executed_calls, FORMAT as CONTRIBUTION_FORMAT)
from .standard_regional_learning import standard_regional_learning_batch
from .standard_regional_tensor_read import standard_source_read_fence, standard_runtime_source_fence


FORMAT = "omni-standard-selected-eligibility"
REFERENCE_FORMAT = FORMAT + "-reference"
FEEDBACK_FORMAT = "omni-standard-delayed-local-feedback"


def _json(value): return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
def _sha(value): return hashlib.sha256(_json(value).encode()).hexdigest()


def _stream_sha(value):
    digest = hashlib.sha256()
    for piece in json.JSONEncoder(sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).iterencode(value):
        digest.update(piece.encode())
    return digest.hexdigest()


def _metadata_admission(step, size, purpose):
    previous, step._admitting = step._admitting, True
    try:
        with step._admission_source_fence(): return step.runtime._acquire(size, purpose)
    finally: step._admitting = previous


def _ledger(brain):
    value = brain.conversation
    if type(value) is not NeuralConversationLedger or value.brain_id != brain.brain_id:
        raise ValueError("Standard eligibility needs its actual same-brain source ledger")
    return value


def publish_selected_eligibility(brain, snapshot, generated, message, trace, *, _connected_route=None):
    """Only the selected finalizer may issue this existing-ledger reference."""
    runtime = standard_regional_for(brain.decoder)
    if runtime is None:
        if _connected_route is None:
            from .standard_connected_learning import publish_connected_eligibility
            return publish_connected_eligibility(brain, snapshot, generated, message, trace)
        from .standard_connected_runtime import StandardConnectedRoute
        if type(_connected_route) is not StandardConnectedRoute or _connected_route.author_brain() is not brain:
            raise ValueError("connected selected eligibility needs its actual root route")
        _leaf, runtime = _connected_route.require(brain.decoder)
    if snapshot is None: return None
    ledger = _ledger(brain)
    if (type(message) is not dict or message.get("role") != "brain" or type(message.get("content")) is not str
            or type(message.get("id")) is not str or type(trace) is not dict or type(trace.get("id")) is not str
            or message.get("turn_id") != trace.get("turn_id")):
        raise ValueError("Standard eligibility has no actual selected reply/trace boundary")
    originals = contribution_values(snapshot["contribution"]) + (generated,)
    with standard_source_read_fence(originals), standard_runtime_source_fence(runtime):
        validate_snapshot(snapshot, runtime, brain_id=brain.brain_id, generated=generated)
        if snapshot["contribution"]["batch"] != 1:
            raise ValueError("selected Standard chat eligibility must have its one actual reply row")
        before = snapshot["sha256"]
        size = 262144 + 64 * sum(value.numel() for value in originals[:-1]) + 8 * snapshot_metadata_bytes(snapshot)
        with runtime._operation("selected-eligibility-ledger-admission"):
            held = runtime._acquire(size, "Standard selected contribution JSON and existing-ledger publication")
        try:
            validate_snapshot(snapshot, runtime, brain_id=brain.brain_id, generated=generated)
            if snapshot["sha256"] != before:
                raise ValueError("Standard selected source changed during ledger admission")
            message_ref = ledger.entry_reference("message", message["id"])
            if message_ref is None or message_ref["sourceDigest"] != NeuralConversationLedger._payload_sha(message):
                raise ValueError("Standard eligibility has no exact selected observed message source")
            contribution = dict(snapshot["contribution"], geometry=dict(snapshot["contribution"]["geometry"]),
                factors=[{"owner": factor["owner"], **{key: factor[key].detach().cpu().tolist()
                    for key in ("pre", "post", "scale")}} for factor in snapshot["contribution"]["factors"]])
            identity = [brain.brain_id, message["id"], trace["id"], before]
            if _connected_route is not None: identity.append(_connected_route.record())
            identifier = "standard-eligibility:" + _sha(identity)
            record = {"id": identifier, "kind": FORMAT, "version": 1, "brainId": brain.brain_id,
                "turnId": message.get("turn_id"), "brainMessageId": message["id"], "chatTraceId": trace["id"],
                "created_at": message.get("created_at", ""), "attention_epoch": message.get("attention_epoch", 0),
                "messageSource": message_ref, "source": copy.deepcopy(snapshot["source"]),
                "snapshotSha256": before, "contribution": contribution,
                "creditRule": "normalized-original-pre-post-local-correlation-not-historical-bptt"}
            if _connected_route is not None: record["connectedRoute"] = _connected_route.record()
            validate_snapshot(snapshot, runtime, brain_id=brain.brain_id, generated=generated)
            if snapshot["sha256"] != before or ledger.entry_reference("message", message["id"]) != message_ref:
                raise ValueError("Standard selected source changed before its ledger publication")
            ledger.append("trace", (record,))
            reference = ledger.entry_reference("trace", identifier)
            if reference is None or reference["sourceDigest"] != NeuralConversationLedger._payload_sha(record):
                raise ValueError("Standard selected activity has no exact ledger acknowledgement")
            return {"format": REFERENCE_FORMAT, "version": 1, "source": reference,
                "snapshotSha256": before, "brainMessageId": message["id"]}
        finally: held.close()


@contextmanager
def _payload(brain, step, kind, identifier):
    ledger = _ledger(brain)
    before = ledger.entry_reference(kind, identifier)
    row = ledger.connection.execute("SELECT length(CAST(payload_json AS BLOB)) FROM entries WHERE entry_key=?",
        (kind + ":" + identifier,)).fetchone()
    if before is None or row is None or type(row[0]) is not int or row[0] < 2:
        raise ValueError("Standard delayed feedback has no authenticated earlier source")
    held = _metadata_admission(step, 131072 + row[0] * 32, "Standard bounded earlier-source JSON admission")
    try:
        value = ledger.payload_by_id(kind, identifier)
        if (value is None or ledger.entry_reference(kind, identifier) != before
                or NeuralConversationLedger._payload_sha(value) != before["sourceDigest"]):
            raise ValueError("Standard earlier source changed during admitted reading")
        yield value, before
        if ledger.entry_reference(kind, identifier) != before:
            raise ValueError("Standard earlier source changed before delayed-feedback retirement")
    finally:
        with step._admission_source_fence(): held.close()


@contextmanager
def _saved_metadata(brain, step):
    path = Path(brain.engine_path) / "brain.json"
    size = path.stat().st_size
    held = _metadata_admission(step, 131072 + 32 * size, "Standard exact feedback selector metadata admission")
    try:
        value = read_json(path)
        if type(value) is not dict or value.get("brain_id") != brain.brain_id:
            raise ValueError("Standard delayed feedback has another saved source selector")
        yield value
    finally:
        with step._admission_source_fence(): held.close()


def _committed_reference(ledger, saved, reference):
    head = saved.get("conversation")
    if (type(head) is not dict or type(head.get("headSequence")) is not int
            or head["headSequence"] < reference["sequence"]): return False
    row = ledger.connection.execute("SELECT row_sha256 FROM entries WHERE sequence=?", (head["headSequence"],)).fetchone()
    return row is not None and row[0] == head.get("headSha256")


def _restore_plain_contribution(brain, step, record, source, *, runtime=None, original_author=None):
    runtime, plain = step.runtime if runtime is None else runtime, record["contribution"]
    if not any(runtime is actual for actual in step.runtimes):
        raise ValueError("Standard earlier contribution has no current root-owned regional destination")
    fields = {"format", "version", "owner", "geometry", "bestPick", "batch", "factors"}
    if (type(plain) is not dict or set(plain) != fields or plain.get("geometry") != runtime.geometry
            or plain.get("format") != CONTRIBUTION_FORMAT or type(plain.get("version")) is not int or plain["version"] != 1
            or plain.get("owner") != runtime.owner_id or type(plain.get("bestPick")) is not bool
            or type(plain.get("batch")) is not int or plain["batch"] != 1 or type(plain.get("factors")) is not list):
        raise ValueError("Standard earlier contribution has unmapped native geometry")
    names = tuple(executed_calls(runtime.regions, runtime.revisits, plain["bestPick"]))
    if len(names) != len(plain["factors"]):
        raise ValueError("Standard earlier contribution omitted an actual call")
    for name, factor in zip(names, plain["factors"]):
        if type(factor) is not dict or set(factor) != {"owner", "pre", "post", "scale"} or factor["owner"] != name:
            raise ValueError("Standard earlier contribution changed stable owner/call order")
        width = runtime.width
        for key, length in (("pre", width), ("post", width * (2 if name.startswith(("branches.", "dynamics.")) else 1)), ("scale", 2)):
            value = factor[key]
            if type(value) is not list or len(value) != 1 or type(value[0]) is not list or len(value[0]) != length:
                raise ValueError("Standard earlier contribution changed factor geometry")
            if key == "scale":
                if any(type(part) not in (int, float) or not math.isfinite(part) or part < 0 for part in value[0]):
                    raise ValueError("Standard earlier numerical scale is invalid")
            elif any(type(part) is not int or not -32767 <= part <= 32767 for part in value[0]):
                raise ValueError("Standard earlier local activity is not an issued int16 factor")
    with step._admission_source_fence():
        result = StandardRegionalContribution(runtime, 1, torch.device(brain.device), best_pick=plain["bestPick"])
    try:
        for factor in plain["factors"]:
            copied = {"owner": factor["owner"], **{key: torch.tensor(factor[key], device=brain.device,
                dtype=torch.float32 if key == "scale" else torch.int16) for key in ("pre", "post", "scale")}}
            for key in ("pre", "post", "scale"): result.promise.bind(copied[key])
            result.factors.append(copied)
        decoded = result.record()
        from .standard_regional_eligibility import SNAPSHOT_FORMAT
        author = brain.brain_id if original_author is None else original_author
        validate_snapshot({"format": SNAPSHOT_FORMAT, "version": 1, "brainId": author,
            "source": source, "contribution": decoded, "sha256": record["snapshotSha256"]}, runtime, brain_id=author)
        return result
    except BaseException: result.close(); raise


def _stage_original_credit(step, contribution, sign, *, owner_prefix="decoder.standard_regional."):
    """One existing bounded gradient row, no dense connection eligibility."""
    runtime = contribution.runtime
    if not any(runtime is actual for actual in step.runtimes):
        raise ValueError("Standard local credit belongs to another logical root")
    record = validate_contribution(contribution.record(), geometry=runtime.geometry)
    with standard_source_read_fence(contribution_values(record)):
        for factor in record["factors"]:
            owner = step.owners.get(owner_prefix + factor["owner"])
            if owner is not runtime.get_submodule(factor["owner"]):
                raise ValueError("Standard earlier factor changed its exact registered derivative owner")
            if owner is None or owner.in_features != factor["pre"].shape[1] or owner.out_features != factor["post"].shape[1]:
                raise ValueError("Standard earlier activity cannot map its stable current native owner")
            with step.controller._scope(owner):
                packed = owner._packed_forward_weight
                pre = factor["pre"].float() / 32767.
                for row in range(owner.out_features):
                    post = factor["post"][:, row:row+1].float() / 32767.
                    gradient = (-sign / record["batch"]) * post.transpose(0, 1).matmul(pre)
                    step.stage(owner, packed, owner.in_features, row, gradient,
                        owner.online_learning_rate, owner._packed_forward_scale,
                        owner._row_stability, owner._packed_stability_strength)


class StandardFeedbackPublication:
    """One privately issued original controller/selector fate, not a new queue."""
    def __init__(self, step, held, old, prior_head, prior_selector_sha, selected_head, receipt_id, receipt_ref, after, result):
        step._check()
        if not step.committed: raise RuntimeError("Standard publication must retain its actual committed beforeimages")
        self.step, self.brain, self.held, self.old = step, step.brain, held, old
        self.prior_head, self.prior_selector_sha = prior_head, prior_selector_sha
        self.selected_head, self.receipt_id, self.receipt_ref = selected_head, receipt_id, receipt_ref
        self.after, self.result, self.public_result = after, result, None
        self.expected_manifest, self.expected_manifest_sha = None, None
        self.settled, self.published, self._running = False, False, False
        self._seal = (step, step.controller, step._epoch, step._source, step._before, step._step, step._raw_policy, step._decoder)
        if step.publication_owner is not None: raise RuntimeError("Standard feedback already has an exact publication owner")
        step.publication_owner = self

    def _check(self):
        step = self.step
        if (self._seal != (step, step.controller, step._epoch, step._source, step._before, step._step,
                step._raw_policy, step._decoder) or step.publication_owner is not self or step.brain is not self.brain):
            raise RuntimeError("Standard feedback publication lost its original source/controller")

    def capture_expected(self):
        self._check()
        self.expected_manifest = self.brain.mutable_state_manifest
        self.expected_manifest_sha = _stream_sha(self.expected_manifest)

    def acknowledged(self):
        self.capture_expected()
        self.published, self.settled = True, True

    def resolve_current(self):
        self._check()
        self.step.require_publication_entry(self)
        if self._running or self.expected_manifest_sha is None:
            raise RuntimeError("Standard feedback selector fate is recursively entered or unissued")
        self._running = True
        try:
            with _saved_metadata(self.brain, self.step) as saved:
                if (self.brain.parameter_checksum() != self.after
                        or _stream_sha(self.expected_manifest) != self.expected_manifest_sha):
                    raise RuntimeError("Standard pending feedback changed its actual neural/publication source")
                if (saved.get("conversation") == self.selected_head
                        and _stream_sha(saved.get("mutable_state")) == self.expected_manifest_sha
                        and _ledger(self.brain).entry_reference("trace", self.receipt_id) == self.receipt_ref):
                    self.published, self.settled = True, True
                    return True
                if _stream_sha(saved) != self.prior_selector_sha:
                    raise NeuralStateResourcePause("Standard feedback waits for its exact original selector fate",
                        {"paused": True, "recoverable": True, "sourcePreserved": True, "feedbackPublicationPending": True})
            self.step.rollback()
            for key, value in self.old.items(): setattr(self.brain, key, value)
            _ledger(self.brain).truncate_after_head(self.prior_head["headSequence"], self.prior_head["headSha256"])
            self.settled = True
            return False
        finally: self._running = False

    def close(self):
        if not self.settled:
            self._check()
            with self.step.retry_feedback_publication(self):
                with self.step._admission_source_fence():
                    for runtime in self.step.runtimes: runtime.retry_cleanup()
                self.resolve_current()
        self.step.close()
        if self.held is not None:
            with self.step._admission_source_fence(): self.held.close()
            self.held = None
        self.old = self.expected_manifest = None
        self.step.publication_owner = None
        selection = None if self.step._connected is None else self.step._connected.selection
        if selection is not None and selection.ephemeral:
            from .standard_connected_learning import retire_loaded_standard_participant
            retire_loaded_standard_participant(self.brain, selection)


def _retain_publication(owner):
    pending = owner.brain.__dict__.setdefault("_standard_regional_learning_cleanup", [])
    if owner not in pending: pending.append(owner)


def apply_delayed_feedback(brain, text, direction, *, trace_id, message_id, require_feedback_source):
    ledger, runtime = _ledger(brain), standard_regional_for(brain.decoder)
    from .standard_connected_learning import has_standard_learning_owners
    if (not has_standard_learning_owners(brain.decoder) or direction not in ("up", "down") or type(trace_id) is not str or not trace_id
            or type(message_id) is not str or not message_id or max(len(trace_id), len(message_id)) > 4096):
        raise ValueError("Standard delayed feedback needs its selected original message and trace")
    trace_ref, message_ref = ledger.entry_reference("trace", trace_id), ledger.entry_reference("message", message_id)
    if trace_ref is None or message_ref is None:
        raise ValueError("Standard delayed feedback has no earlier source to credit")
    signal = _sha([brain.brain_id, trace_ref, message_ref, direction])
    receipt_id = "standard-local-feedback:" + signal
    source_sha = _sha({"format": FEEDBACK_FORMAT, "trace": trace_ref, "message": message_ref, "direction": direction})
    from .standard_connected_learning import find_standard_selected_participant
    selection = find_standard_selected_participant(brain, trace_id, message_id, missing_ok=True)
    publication = None
    step = None
    try:
      with standard_regional_learning_batch(brain, source_sha256=source_sha,
              **({"_selected_participant": selection} if selection is not None else {})) as step:
        with step._admission_source_fence():
            for current in step.runtimes: current.retry_cleanup()
        with ExitStack() as sources:
            trace, current_trace_ref = sources.enter_context(_payload(brain, step, "trace", trace_id))
            message, current_message_ref = sources.enter_context(_payload(brain, step, "message", message_id))
            if (current_trace_ref != trace_ref or current_message_ref != message_ref or message.get("role") != "brain"
                    or message.get("content") != text or trace.get("turn_id") != message.get("turn_id")
                    or selection is None and not any(value.get("traceId") == trace_id and value.get("brainMessageId") == message_id
                        and value.get("turnId") == message.get("turn_id") for value in brain.completed_chat_turns)):
                raise ValueError("Standard feedback is not bound to its exact committed earlier reply")
            reference = trace.get("standardEligibility")
            originals = []
            if selection is not None:
                from .standard_connected_learning import participant_credit_sources
                originals.extend(sources.enter_context(participant_credit_sources(step, selection, trace, message,
                    current_trace_ref, current_message_ref)))
                credit_routes = ()
            elif trace.get("standardEligibilityOrigin") is not None or trace.get("mergeOriginal") is not None:
                # A serialized origin/index descriptor is DATA, never a LIVE
                # receipt or a substitute author/current-unused-leaf credit.
                raise ValueError("Standard inherited/historical feedback waits for its genuine selected-participant issuer")
            elif step._connected is None:
                credit_routes = ((None, step.runtime, "decoder.standard_regional.", reference),)
            else:
                from .standard_connected_learning import selected_credit_routes
                credit_routes = selected_credit_routes(step, reference, message_id)
            for route, destination, prefix, leaf_reference in credit_routes:
                if (type(leaf_reference) is not dict or set(leaf_reference) != {"format", "version", "source", "snapshotSha256", "brainMessageId"}
                        or leaf_reference["format"] != REFERENCE_FORMAT or type(leaf_reference["version"]) is not int or leaf_reference["version"] != 1
                        or leaf_reference["brainMessageId"] != message_id or type(leaf_reference["source"]) is not dict
                        or type(leaf_reference["source"].get("sourceRef")) is not str
                        or not leaf_reference["source"]["sourceRef"].startswith("trace:standard-eligibility:")):
                    raise ValueError("the original reply has no recorded Standard contribution; current cues are not historical credit")
                identifier = leaf_reference["source"]["sourceRef"][6:]
                record, original_ref = sources.enter_context(_payload(brain, step, "trace", identifier))
                if (original_ref != leaf_reference["source"] or record.get("kind") != FORMAT or type(record.get("version")) is not int
                        or record["version"] != 1 or record.get("brainId") != brain.brain_id or record.get("chatTraceId") != trace_id
                        or record.get("brainMessageId") != message_id or record.get("turnId") != message.get("turn_id")
                        or record.get("messageSource") != message_ref or record.get("snapshotSha256") != leaf_reference["snapshotSha256"]
                        or record.get("snapshotSha256") != _sha({"brainId": brain.brain_id, "source": record.get("source")})
                        or route is not None and _sha(record.get("connectedRoute")) != _sha(route.record())
                        or route is None and "connectedRoute" in record):
                    raise ValueError("Standard original contribution's same-brain source binding changed")
                originals.append((route, destination, prefix, record, original_ref, original_ref, brain.brain_id))
            with _saved_metadata(brain, step) as saved:
                prior_selector_sha = _stream_sha(saved)
                if (not _committed_reference(ledger, saved, trace_ref) or not _committed_reference(ledger, saved, message_ref)
                        or any(not _committed_reference(ledger, saved, item[4]) for item in originals)):
                    raise ValueError("Standard earlier reply/activity lacks its actual saved-selector commit")
                previous = ledger.entry_reference("trace", receipt_id)
                if previous is not None:
                    if not _committed_reference(ledger, saved, previous):
                        raise ValueError("Standard feedback has an unacknowledged retained publication, not a replay grant")
                    stored, _ref = sources.enter_context(_payload(brain, step, "trace", receipt_id))
                    step.finish_without_update()
                    return {**stored["result"], "duplicate": True, "committed": True, "metrics": brain.metrics()}
            prior_head = ledger.summary()
            held = _metadata_admission(step, 262144 + 8 * snapshot_metadata_bytes((brain.ingestion_checkpoints,
                brain.ingestion_joint_generation, brain.mutable_state_manifest)), "Standard feedback publication metadata beforeimage")
            try:
                old = {key: copy.deepcopy(getattr(brain, key)) for key in
                    ("ingestion_checkpoints", "ingestion_joint_generation", "mutable_state_manifest")}
                before = brain.parameter_checksum()
                for route, destination, prefix, record, retained_ref, original_ref, author in originals:
                    contribution = _restore_plain_contribution(brain, step, record, record["source"], runtime=destination,
                        **({"original_author": author} if author != brain.brain_id else {}))
                    try: _stage_original_credit(step, contribution, 1 if direction == "up" else -1, owner_prefix=prefix)
                    finally: contribution.close()
                require_feedback_source()
                step.commit()
                after = brain.parameter_checksum()
                local = {"source": original_ref, "recordedCalls": len(record["contribution"]["factors"]),
                    "creditRule": record["creditRule"], "historicalBackpropagation": False,
                    "historicalBestPick": record["contribution"]["bestPick"]}
                if step._connected is not None:
                    local = {"leaves": [{"route": route.record(), "source": original_ref,
                        **({"sourceAuthor": author, "rootRetainedEvidence": retained_ref} if author != brain.brain_id else {}),
                        "recordedCalls": len(record["contribution"]["factors"]),
                        "creditRule": record["creditRule"], "historicalBestPick": record["contribution"]["bestPick"]}
                        for route, _destination, _prefix, record, retained_ref, original_ref, author in originals],
                        "historicalBackpropagation": False, "oneRootJournal": True}
                result = {"brainId": brain.brain_id, "direction": direction, "messageId": message_id, "traceId": trace_id,
                    "parameterChecksumBefore": before, "parameterChecksumAfter": after,
                    "localEligibility": local, "rewardModel": False, "rlhf": False, "committed": True, "duplicate": False}
                receipt = {"id": receipt_id, "kind": FEEDBACK_FORMAT, "version": 1, "brainId": brain.brain_id,
                    "created_at": datetime.now(timezone.utc).isoformat(), "attention_epoch": trace.get("attention_epoch", 0),
                    "signalSha256": signal, "currentNativeSourceSha256": step._before, "result": result}
                require_feedback_source()
                ledger.append("trace", (receipt,))
                selected_head = ledger.summary()
                publication = StandardFeedbackPublication(step, held, old, prior_head, prior_selector_sha, selected_head,
                    receipt_id, ledger.entry_reference("trace", receipt_id), after, result)
                held = None
                try:
                    brain._save_observed_neural_boundary(before, receipt_id)
                except BaseException as save_error:
                    publication.capture_expected()
                    try: committed = publication.resolve_current()
                    except BaseException as verification_error:
                        if publication.settled and publication.published:
                            publication.public_result = {**result, "saveAcknowledgementRecovered": True,
                                "regionalLearningCleanupPending": True, "metrics": brain.metrics()}
                            return publication.public_result
                        pause = NeuralStateResourcePause("Standard feedback preserves its actual publication and beforeimages until selector verification",
                            {"paused": True, "recoverable": True, "sourcePreserved": True, "feedbackPublicationPending": True})
                        pause.retirement_owner, pause.operation_error = publication, save_error
                        raise pause from verification_error
                    if not committed: raise
                    publication.public_result = {**result, "saveAcknowledgementRecovered": True, "metrics": brain.metrics()}
                    return publication.public_result
                publication.acknowledged()
                publication.public_result = {**result, "metrics": brain.metrics()}
                return publication.public_result
            except BaseException:
                if step.committed and publication is None:
                    step.rollback()
                    for key, value in old.items(): setattr(brain, key, value)
                    ledger.truncate_after_head(prior_head["headSequence"], prior_head["headSha256"])
                raise
            finally:
                if held is not None:
                    with step._admission_source_fence(): held.close()
    finally:
        if publication is not None and publication.settled:
            try: publication.close()
            except BaseException as cleanup_error:
                _retain_publication(publication)
                if publication.public_result is not None: publication.public_result["regionalLearningCleanupPending"] = True
                if not publication.published:
                    cleanup_error.retirement_owner = publication
                    raise
        if (selection is not None and selection.ephemeral and step is not None and step._closed
                and publication is None):
            from .standard_connected_learning import retire_loaded_standard_participant
            retire_loaded_standard_participant(brain, selection)


__all__ = ["publish_selected_eligibility", "apply_delayed_feedback", "StandardFeedbackPublication"]
