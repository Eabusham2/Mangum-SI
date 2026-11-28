from hashlib import sha256
from pathlib import Path

import pytest

from omni_core.mini_connected_adoption import admit_mini_connected_load
from omni_core.mini_connected_application_state import mini_connected_completed_turn_trace
from omni_core.persistence import read_json
from tests.engine.test_mini_connected_completed_turn import _fixture_turn, _plan
from tests.engine.test_mini_connected_sources import parents
from tests.engine.test_mini_connected_worker import rpc, selected_minis
from worker import RpcFault, Worker


def test_worker_queries_real_selected_connected_receipt_without_loading_or_rewriting(selected_minis):
    storage, payer, descriptor, _, original = selected_minis
    engine = storage / "engine"
    root = engine / "brain.json"
    worker, cold = Worker(), Worker()
    try:
        with admit_mini_connected_load(worker, storage, _plan(payer, original[root])):
            rpc(worker, storage, "load")
        brain = worker.brains[storage.name]
        receipt, human, assistant, trace = _fixture_turn(brain, "actual-receipt-lookup", "source for a selected completion")
        initial_factors = brain.parameter_checksum()
        # Seed the genuine ledger and selected controller store without
        # running generation or learning in this readonly RPC fixture.
        brain.counters["inference_count"] = 1
        brain.messages.extend((human, assistant))
        brain.traces.extend((trace, mini_connected_completed_turn_trace(brain.brain_id, receipt, attention_epoch=0)))
        committed = rpc(worker, storage, "checkpoint", operationId="select-connected-chat-receipt")
        application = read_json(root)["applicationState"]["conversation"]
        closed_image = engine / application["path"]
        assert sha256(root.read_bytes()).hexdigest() == committed["metadataSha256"]
        prior_root, prior_image = root.read_bytes(), closed_image.read_bytes()
        request = {"turnId": receipt["turnId"], "inputSha256": receipt["inputSha256"], "minimumInferenceCount": 0}

        brain.counters["inference_count"] = 4  # Deliberately not selected.
        unselected, *rows = _fixture_turn(brain, "scratch-only", "unpublished receipt")
        brain.conversation.backfill(rows[:2], (rows[2], mini_connected_completed_turn_trace(brain.brain_id, unselected, attention_epoch=0)))
        result = rpc(worker, storage, "chat_receipt", **request)
        assert result["committed"] and result["turnCommitted"] and result["idempotentCompletion"]
        assert not result["legacyMatched"] and result["inferenceCount"] == 1
        assert result["trace"] == trace
        assert result["humanMessage"]["content"] == human["content"]
        assert result["brainMessage"]["content"] == assistant["content"] and result["brainMessage"]["traceId"] == trace["id"]
        assert result["connectedMini"] == {"formatVersion": 9, "architectureSha256": descriptor["sha256"],
            "selectedRootSha256": committed["metadataSha256"], "conversationSha256": application["sha256"]}
        assert {"substrateGeneration", "mutableStateGeneration", "plasticityEvents", "consolidationCycles"}.isdisjoint(result)
        stale = rpc(worker, storage, "chat_receipt", **{**request, "minimumInferenceCount": 1})
        assert not stale["committed"] and stale["inferenceCount"] == 1
        assert not rpc(worker, storage, "chat_receipt", turnId=unselected["turnId"], inputSha256=unselected["inputSha256"])["committed"]
        with pytest.raises(RpcFault, match="identity conflicts"):
            rpc(worker, storage, "chat_receipt", **{**request, "inputSha256": "0" * 64})
        with pytest.raises(RpcFault, match="storage"):
            rpc(worker, storage, "chat_receipt", **request, storagePath=str(storage.parent / "other" / storage.name))
        assert root.read_bytes() == prior_root and closed_image.read_bytes() == prior_image
        assert brain.parameter_checksum() == initial_factors and brain.counters["inference_count"] == 4
        rpc(worker, storage, "unload")

        assert rpc(cold, storage, "chat_receipt", **request) == result
        assert not cold.brains and not cold._brain_leases
        assert not (engine / "conversation.sqlite3").exists()
        assert root.read_bytes() == prior_root and closed_image.read_bytes() == prior_image
        assert not any(Path(str(closed_image) + suffix).exists() for suffix in ("-wal", "-shm", "-journal"))
        closed_image.write_bytes(prior_image[:-1] + bytes((prior_image[-1] ^ 1,)))
        try:
            with pytest.raises(RpcFault, match="conversation|SQLite"):
                rpc(cold, storage, "chat_receipt", **request)
            assert root.read_bytes() == prior_root and not cold.brains and not cold._brain_leases
        finally:
            closed_image.write_bytes(prior_image)
    finally:
        cold.shutdown({}, None)
        worker.shutdown({}, None)
