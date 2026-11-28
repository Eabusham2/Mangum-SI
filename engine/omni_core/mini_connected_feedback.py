"""An explicit vote on one selected original response, with authentic Mini STDP."""
from hashlib import sha256
import math
import re
import struct

import torch

from .basic_router_layout import router_block_address
from .mini_connected_application_state import (
    _completed_turn_trace_id, _open_completed_turn_image, _open_selected_completed_turn_ledger,
    _selected_turn_payload, mini_connected_completed_turn_trace,
)
from .mini_connected_layout import is_mini_connected_digest
from .mini_connected_learning import _mounted_graph
from .mini_connected_sources import _record
from .mini_native_router import _binding, _require_owned
from .mini_router_learning import mini_router_learning
from .unlearning_fence import reject_source


_ID = re.compile(r"[a-f0-9]{32}\Z")
_KIND = "connected-mini-neural-feedback"
_FORMAT = "omni-mini-connected-neural-feedback"


def _router_checksum(regions, check):
    digest = sha256(b"omni-mini-connected-feedback-lateral-v1\0")
    for region in regions:
        check()
        binding = _binding(region.router)
        taps = sha256()
        with binding.pager._lock:
            _require_owned(region.router, binding)
            digest.update(region.identity.region_id.encode("utf-8") + b"\0")
            for key, (_, owner) in sorted(binding.blocks.items()):
                check()
                _, _, row0, col0, rows, cols = router_block_address(binding.declaration, key)
                with owner.inference(pager=binding.pager, workspace_bytes=16384) as source:
                    for row in range(rows):
                        for col, value in enumerate(source.projection.gather((row,))[0][:cols]):
                            if not math.isfinite(value):
                                raise ValueError("Mini feedback encountered a nonfinite original lateral tap")
                            if value:
                                # Revisions, counters and zero-born tiles cannot pass as a changed tap.
                                taps.update(struct.pack("<QQd", row0 + row, col0 + col, value))
        digest.update(taps.digest())
    return digest.hexdigest()


def _feedback_region(router, idea, positive, payer, check):
    binding = _binding(router)
    if not binding.declaration.learning_rate:
        return 0., 0
    with binding.pager._lock, payer.reserve_ram(327680 + 128 * router.neurons + 32 * router.idea_dim,
                                               "Connected Mini explicit STDP activity"):
        _require_owned(router, binding)
        if tuple(idea.shape) != (1, router.idea_dim) or not bool(idea.isfinite().all()):
            raise ValueError("Connected Mini feedback needs its exact original regional idea")
        before = int(router.synapses.plasticity_events)
        with mini_router_learning(router, binding) as transaction:
            projected = router.input_projection(idea).sigmoid()[0]
            pre = (projected >= projected.mean()).to(projected)
            post, silence = pre.roll(1), torch.zeros_like(pre)
            # Stock feedback's causal/anti-causal old-trace order, applied to
            # the actual LittleBit lateral tiles; no old generation reruns.
            router.synapses.pre_trace.zero_()
            router.synapses.post_trace.zero_()
            first, second = ((pre, silence), (silence, post)) if positive else ((silence, post), (pre, silence))
            transaction.step(*first, check=check)
            magnitude = transaction.step(*second, check=check)
            check()
        return magnitude, int(router.synapses.plasticity_events) - before


def _selected_vote(ledger, payer, extent, operation, brain_id, message_id, direction):
    selected = _selected_turn_payload(ledger, payer, extent, "trace", operation)
    if selected is None:
        return None
    ref = ledger.entry_reference("trace", operation)
    value = selected.get("feedback")
    fields = {"format", "formatVersion", "brainId", "operationId", "messageId", "traceId", "direction", "createdAt",
              "messagePayloadSha256", "textSha256", "parameterChecksumBefore", "parameterChecksumAfter", "synapseChecksumBefore",
              "synapseChecksumAfter", "timingMagnitude", "plasticityEvents", "rewardModel", "rlhf"}
    if (ref is None or selected.keys() != {"id", "kind", "created_at", "attention_epoch", "feedback"}
            or selected["id"] != operation or selected["kind"] != _KIND or selected["created_at"] != ref["recordedAt"]
            or selected["attention_epoch"] != ref["attentionEpoch"] or type(value) is not dict or value.keys() != fields
            or value["format"] != _FORMAT or type(value["formatVersion"]) is not int or value["formatVersion"] != 1
            or value["brainId"] != brain_id or value["operationId"] != operation or value["messageId"] != message_id
            or value["direction"] != direction or value["createdAt"] != selected["created_at"]
            or type(value["traceId"]) is not str or _ID.fullmatch(value["traceId"]) is None
            or not all(is_mini_connected_digest(value[field]) for field in fields if field.endswith("Sha256") or "Checksum" in field)
            or value["parameterChecksumBefore"] == value["parameterChecksumAfter"] or value["synapseChecksumBefore"] == value["synapseChecksumAfter"]
            or type(value["plasticityEvents"]) is not int or not 0 < value["plasticityEvents"] < (1 << 53)
            or type(value["timingMagnitude"]) is not float or not 0 < value["timingMagnitude"] < math.inf
            or value["rewardModel"] is not False or value["rlhf"] is not False):
        raise ValueError("Connected Mini feedback lost its selected packed-learning receipt")
    return value


def _selected_source(brain, ledger, extent, message_id, check, cancelled):
    row = ledger.connection.execute("SELECT length(CAST(payload_json AS BLOB)) FROM entries WHERE entry_key=?",
                                    ("message:" + message_id,)).fetchone()
    if row is None or type(row[0]) is not int or not 0 < row[0] <= extent:
        raise ValueError("Connected Mini feedback needs an exact saved reply extent")
    with brain.resource_policy.reserve_ram(65536 + 16 * row[0], "Connected Mini feedback source lifetime"):
        return _selected_source_cue(brain, ledger, extent, message_id, check, cancelled)


def _selected_source_cue(brain, ledger, extent, message_id, check, cancelled):
    payer = brain.resource_policy
    message = _selected_turn_payload(ledger, payer, extent, "message", message_id)
    ref = ledger.entry_reference("message", message_id)
    if (ref is None or type(message) is not dict or message.get("id") != message_id or message.get("role") != "brain"
            or type(message.get("turn_id")) is not str or message.get("attention_epoch", 0) != ref["attentionEpoch"]
            or message.get("created_at") != ref["recordedAt"] or type(message.get("content")) is not str):
        raise ValueError("Connected Mini feedback requires an original selected brain reply")
    turn = message["turn_id"]
    receipt_row = _selected_turn_payload(ledger, payer, extent, "trace", _completed_turn_trace_id(brain.brain_id, turn))
    receipt = None if receipt_row is None else receipt_row.get("turnCompleted")
    if (type(receipt) is not dict or receipt.get("brainMessageId") != message_id or receipt.get("turnId") != turn
            or mini_connected_completed_turn_trace(brain.brain_id, receipt, attention_epoch=ref["attentionEpoch"]) != receipt_row
            or type(receipt.get("traceId")) is not str or _ID.fullmatch(receipt["traceId"]) is None
            or ledger.entry_reference("trace", receipt["traceId"]) is None):
        raise ValueError("Connected Mini feedback requires that reply's own completed native turn")
    clean = message["content"].replace("\0", "").strip()
    if not clean:
        raise ValueError("Feedback requires a nonempty selected reply")
    text_sha = sha256(clean.encode("utf-8")).hexdigest()
    reject_source(brain, logical_ids=("message:" + message_id, "trace:" + receipt["traceId"]), hashes=(text_sha, ref["sourceDigest"]), turn_ids=(turn,))
    check()
    cue = brain.memory.vector_for_text(clean)
    # Recall is the existing read-only native cue lookup, not raw prompt or
    # generation replay. Do not replace unrelated current audit presentation.
    audit = brain.memory._joint_recall_audit
    try:
        settled, hits = brain.memory.recall_vector(cue, workspace_slots=brain.config.working_memory_slots, cancelled=cancelled)
    finally:
        brain.memory._joint_recall_audit = audit
    return receipt["traceId"], ref["sourceDigest"], text_sha, brain._idea_model_vector(settled if hits else cue)


def apply_mini_connected_feedback(worker, brain, message_id, direction, expected_root_sha256, cancelled):
    from .brain import _iso_now

    mount, _ = _mounted_graph(brain)
    if (worker is not mount.request.worker or "connectedExecution" in mount.checkpoint.selected_root
            or type(message_id) is not str or _ID.fullmatch(message_id) is None or direction not in ("up", "down")
            or not is_mini_connected_digest(expected_root_sha256)):
        raise ValueError("Connected Mini feedback needs one exact selected response and quiet Root")
    operation = sha256(f"{brain.brain_id}\0{message_id}\0{direction}\0mini-feedback-v1".encode("utf-8")).hexdigest()

    def check():
        if cancelled():
            raise InterruptedError("Connected Mini feedback stopped before Root publication")

    mount.require_checkpoint_authority(worker, brain, operation)
    check()
    regions = brain._mini_connected_cortex._require()
    payer = brain.resource_policy
    with payer.reserve_ram(65536 + 32 * (brain.memory.dimensions + sum(region.config.d_model for region in regions)),
                           "Connected Mini feedback retained cue"), torch.inference_mode(False), torch.no_grad():
        with _open_selected_completed_turn_ledger(brain) as (ledger, extent):
            if ledger is None:
                raise ValueError("Connected Mini feedback needs saved original response history")
            prior = _selected_vote(ledger, payer, extent, operation, brain.brain_id, message_id, direction)
            if prior is not None:
                check()
                return prior
            if mount.root_sha256 != expected_root_sha256:
                raise ValueError("Connected Mini feedback no longer selects the reviewed Root")
            if not any(_binding(region.router).declaration.learning_rate for region in regions):
                raise ValueError("The selected Mini regions have STDP disabled")
            trace_id, message_sha, text_sha, idea = _selected_source(brain, ledger, extent, message_id, check, cancelled)
        check()
        parameter_before = brain.parameter_checksum()
        fast_before = _router_checksum(regions, check)
        mutation_started = False
        try:
            changes = []
            for region, value in zip(regions, idea.split(tuple(region.config.d_model for region in regions), -1), strict=True):
                check()
                mutation_started = True
                changes.append(_feedback_region(region.router, value, direction == "up", payer, check))
            fast_after = _router_checksum(regions, check)
            parameter_after = brain.parameter_checksum()
            magnitude, events = sum(item[0] for item in changes), sum(item[1] for item in changes)
            if (not 0 < magnitude < math.inf or not 0 < events < (1 << 53) or fast_before == fast_after or parameter_before == parameter_after):
                raise RuntimeError("Connected Mini feedback caused no measured packed synapse update")
            now = _iso_now()
            value = {"format": _FORMAT, "formatVersion": 1, "brainId": brain.brain_id, "operationId": operation,
                "messageId": message_id, "traceId": trace_id, "direction": direction, "createdAt": now, "messagePayloadSha256": message_sha,
                "textSha256": text_sha, "parameterChecksumBefore": parameter_before, "parameterChecksumAfter": parameter_after,
                "synapseChecksumBefore": fast_before, "synapseChecksumAfter": fast_after, "timingMagnitude": magnitude,
                "plasticityEvents": events, "rewardModel": False, "rlhf": False}
            check()
            brain.conversation.append("trace", [{"id": operation, "kind": _KIND, "created_at": now,
                "attention_epoch": brain._attention_epoch(), "feedback": value}])
            mount.commit_checkpoint(worker, brain, operation, cancelled=cancelled)
            # After publication a late Stop cannot turn the durable result
            # into a precommit cancellation. Reopen the exact selected receipt.
            mount.require_owner()
            with _record(brain.engine_path, "brain.json", payer) as (root, stamp):
                if stamp != mount.root_sha256 or root != mount.checkpoint.selected_root:
                    raise RuntimeError("Connected Mini feedback lost the committed Root")
                with _open_completed_turn_image(brain.engine_path, brain.brain_id, root, payer, None) as (ledger, extent):
                    if ledger is None or _selected_vote(ledger, payer, extent, operation, brain.brain_id, message_id, direction) != value:
                        raise RuntimeError("Connected Mini feedback did not select the measured receipt")
            mount.require_owner()
            return value
        except BaseException:
            # Each regional pager rolls back its own rejected update. Cross-
            # region uncertainty must never leave a half-voted brain usable.
            if mutation_started:
                mount.retiring = True
            raise
