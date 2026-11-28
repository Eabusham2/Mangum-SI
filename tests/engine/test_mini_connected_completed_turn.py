from hashlib import sha256

import pytest

from omni_core.mini_connected_adoption import MiniConnectedLoadPlan, admit_mini_connected_load
from omni_core.mini_connected_application_state import lookup_mini_connected_completed_turn, mini_connected_completed_turn_trace
from omni_core.offload import MIB
from omni_core.persistence import read_json
from tests.engine.test_mini_connected_sources import parents
from tests.engine.test_mini_connected_worker import rpc, selected_minis
from worker import RpcFault, Worker


def _plan(payer, stamp):
    return MiniConnectedLoadPlan(payer, stamp, cpu_hot_bytes=2 * MIB, resident_bytes=MIB,
        scratch_bytes=MIB, tile_bytes=MIB, page_tokens=2)


def _fixture_turn(brain, turn_id, text):
    stamp = "2026-11-26T00:00:00.000Z"
    digest = sha256(text.encode("utf-8")).hexdigest()
    human = {"id": turn_id + "-human", "turn_id": turn_id, "role": "human", "content": text,
        "created_at": stamp, "attention_epoch": 0}
    assistant = {"id": turn_id + "-brain", "turn_id": turn_id, "role": "brain", "content": "Stored completion",
        "created_at": stamp, "attention_epoch": 0}
    trace = {"id": turn_id + "-trace", "turn_id": turn_id, "input_sha256": digest,
        "parameter_checksum_after": brain.parameter_checksum(), "available_tool_ids": ["historical-test-tool"],
        "created_at": stamp, "attention_epoch": 0}
    receipt = {"format": "omni-completed-chat-turn", "formatVersion": 1, "turnId": turn_id, "inputSha256": digest,
        "humanMessageId": human["id"], "brainMessageId": assistant["id"], "traceId": trace["id"],
        "inferenceCount": 1, "parameterChecksumAfter": trace["parameter_checksum_after"], "committedAt": stamp}
    return receipt, human, assistant, trace


def test_connected_mini_resolves_a_completed_turn_from_the_selected_ledger_after_worker_reopen(selected_minis):
    storage, payer, _, _, original = selected_minis
    root_path = storage / "engine" / "brain.json"
    worker, cold = Worker(), Worker()
    try:
        with admit_mini_connected_load(worker, storage, _plan(payer, original[root_path])):
            rpc(worker, storage, "load")
        brain = worker.brains[storage.name]
        receipt, human, assistant, trace = _fixture_turn(brain, "format9-completed-retry", "Selected prior message")
        # This fixture supplies a typed completion without claiming generation.
        # Its final trace and source messages are separate real ledger entries.
        receipt_key = sha256((brain.brain_id + "\0" + receipt["turnId"] + "\0completed-turn-v1").encode()).hexdigest()
        typed = {"id": receipt_key, "kind": "chat-turn-completed", "turn_id": receipt["turnId"],
            "created_at": receipt["committedAt"], "attention_epoch": 0, "turnCompleted": receipt}
        assert mini_connected_completed_turn_trace(brain.brain_id, receipt, attention_epoch=0) == typed
        brain.messages.extend((human, assistant))
        brain.traces.extend((trace, typed))
        committed = rpc(worker, storage, "checkpoint", operationId="select-completed-ledger-fixture")
        assert lookup_mini_connected_completed_turn(brain, receipt["turnId"], receipt["inputSha256"]) == receipt
        unselected, pending_human, pending_assistant, pending_trace = _fixture_turn(brain, "unselected-turn", "Only in scratch")
        brain.conversation.backfill((pending_human, pending_assistant), (pending_trace,
            mini_connected_completed_turn_trace(brain.brain_id, unselected, attention_epoch=0)))
        assert lookup_mini_connected_completed_turn(brain, unselected["turnId"], unselected["inputSha256"]) is None
        with pytest.raises(ValueError, match="does not match the selected turn receipt"):
            brain._completed_chat_result(unselected)
        rpc(worker, storage, "unload")

        with admit_mini_connected_load(cold, storage, _plan(payer, committed["metadataSha256"])):
            rpc(cold, storage, "load")
        reopened = cold.brains[storage.name]
        assert reopened.messages == reopened.traces == reopened.completed_chat_turns == []
        assert reopened.counters["inference_count"] == 0
        loaded_receipt = lookup_mini_connected_completed_turn(reopened, receipt["turnId"], receipt["inputSha256"])
        assert loaded_receipt == receipt
        with pytest.raises(ValueError, match="identity conflicts"):
            lookup_mini_connected_completed_turn(reopened, receipt["turnId"], "0" * 64)
        with pytest.raises(ValueError, match="does not match the selected turn receipt"):
            reopened._completed_chat_result({**receipt, "traceId": "not-the-selected-trace"})
        result = reopened._completed_chat_result(loaded_receipt)
        assert result["humanMessage"] == human and result["message"] == assistant and result["trace"] == trace
        assert result["turnReceipt"] == receipt and result["text"] == "Stored completion"
        assert result["turnCommitted"] and result["idempotentCompletion"] and result["actions"] == []
        assert result["metrics"] == {"scope": "selected-completed-turn", "counters": {"inference_count": 1}}
        assert reopened.counters["inference_count"] == 0  # a receipt read is not a fresh inference
        assert sha256(root_path.read_bytes()).hexdigest() == committed["metadataSha256"]
        root = read_json(root_path)
        image = root_path.parent / root["applicationState"]["conversation"]["path"]
        assert sha256(image.read_bytes()).hexdigest() == root["applicationState"]["conversation"]["sha256"]
        assert all(sha256(path.read_bytes()).hexdigest() == digest for path, digest in original.items() if path != root_path)
        with pytest.raises(RpcFault, match="Connected Mini.*mount"):
            rpc(cold, storage, "restore_snapshot")
    finally:
        cold.shutdown({}, None)
        worker.shutdown({}, None)
