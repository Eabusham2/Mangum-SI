"""Selected Mini application state: completion receipts, controller state, and events."""

from contextlib import closing
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import sqlite3

import pytest

from omni_core.mini_connected_adoption import MiniConnectedLoadPlan, admit_mini_connected_load
from omni_core.mini_connected_application_state import (
    lookup_mini_connected_completed_turn,
    mini_connected_completed_turn_trace,
    write_mini_connected_controller_state,
)
from omni_core.offload import MIB
from omni_core.persistence import EventLog, atomic_write_json, read_json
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


def test_connected_worker_restores_only_its_selected_current_bounded_token_state(selected_minis):
    storage, policy, _, _, original = selected_minis
    root_path = storage / "engine" / "brain.json"
    worker, cold = Worker(), Worker()

    def load(owner, stamp):
        with admit_mini_connected_load(owner, storage, _plan(policy, stamp)):
            rpc(owner, storage, "load")
        return owner.brains[storage.name]

    try:
        brain = load(worker, original[root_path])
        assert brain.recent_token_context == [] and brain.counters["inference_count"] == 0
        archive = {"id": "old-archived-entry", "role": "human", "content": "forgotten-memories"}
        brain.conversation.append("message", [archive])
        brain._append_recent_dialogue(archive["content"], "old reply", afterimage_id="expired-episode")
        brain._append_recent_dialogue("hi", "X", afterimage_id="active-episode")
        expected = [259, 107, 108, 260, 91, 2]
        assert brain.recent_token_context == expected  # The stock cooling path removed the first span.
        brain.current_context.update(tokenCount=5, tokenHash=sha256(b"1,259,107,108,260").hexdigest())
        snapshot = brain._recent_dialogue_snapshot()
        brain.counters["inference_count"] = 3
        committed = rpc(worker, storage, "checkpoint", operationId="select-controller-token-cut")
        status = rpc(worker, storage, "instance_status")
        assert status["learnedRuntimeResident"] is True and status["minimumContextTokens"] == len(expected)
        assert status["connectedMini"]["selectedRootSha256"] == committed["metadataSha256"]
        brain._append_recent_dialogue("unsaved", "Y", afterimage_id="unselected-episode")
        brain.counters["inference_count"] = 4
        write_mini_connected_controller_state(brain, brain._mini_connected_mount.application_stores)
        assert brain._recent_dialogue_snapshot() != snapshot
        rpc(worker, storage, "unload")

        status = rpc(cold, storage, "instance_status")
        assert status["learnedRuntimeResident"] is False and status["minimumContextTokens"] == len(expected)
        assert status["connectedMini"]["selectedRootSha256"] == committed["metadataSha256"]
        assert storage.name not in cold.brains and storage.name not in cold._brain_leases
        reopened = load(cold, committed["metadataSha256"])
        assert reopened._recent_dialogue_snapshot() == snapshot
        assert reopened.counters["inference_count"] == 3
        assert reopened.conversation.payload_by_id("message", archive["id"]) == archive
        _, actual_history = reopened._prompt_with_recent_context("next")
        assert actual_history == expected
        assert sha256(root_path.read_bytes()).hexdigest() == committed["metadataSha256"]
        capacity = reopened.config.max_seq_len
        try:
            reopened.config.max_seq_len = capacity + 1
            with pytest.raises(ValueError, match="exact runtime context capacity"):
                write_mini_connected_controller_state(reopened, reopened._mini_connected_mount.application_stores)
        finally:
            reopened.config.max_seq_len = capacity
        reopened.recent_token_activity.spans[0]["rawText"] = "not a stock activity field"
        with pytest.raises(ValueError, match="exact stock recent token activity"):
            write_mini_connected_controller_state(reopened, reopened._mini_connected_mount.application_stores)
        rpc(cold, storage, "unload")

        # A re-sealed fixture with a foreign controller row cannot borrow
        # another identity even though the outer SQLite file checks succeed.
        root = read_json(root_path)
        selected = root["applicationState"]["conversation"]
        image = root_path.parent / selected["path"]
        with closing(sqlite3.connect(image)) as db, db:
            db.execute("UPDATE mini_connected_controller_state SET brain_id=?", ("another-owner",))
        selected.update(bytes=image.stat().st_size, sha256=sha256(image.read_bytes()).hexdigest())
        atomic_write_json(root_path, root)
        with pytest.raises(ValueError, match="controller state owner"):
            load(cold, sha256(root_path.read_bytes()).hexdigest())
    finally:
        cold.shutdown({}, None)
        worker.shutdown({}, None)


def test_connected_worker_selects_real_event_log_with_the_same_conversation_image(selected_minis):
    storage, payer, _, _, original = selected_minis
    engine = storage / "engine"
    root_file = engine / "brain.json"
    worker, cold = Worker(), Worker()

    try:
        with admit_mini_connected_load(worker, storage, _plan(payer, original[root_file])):
            rpc(worker, storage, "load")
        brain = worker.brains[storage.name]
        assert type(brain.events) is EventLog
        assert brain.events.path == brain.conversation.path
        assert brain.events.connection.execute("PRAGMA journal_mode").fetchone() == ("wal",)
        message = {"id": "event-audit-source", "content": "Conversation co-selected with its event"}
        brain.conversation.append("message", [message])
        payload = {"traceId": "format9-audit-fixture", "parameterChecksumAfter": brain.parameter_checksum()}
        event_id = brain.events.append("chat-mutation", payload, job_id="operation-fixture")
        saved = rpc(worker, storage, "checkpoint", operationId="select-real-event-log")
        brain.events.append("unselected-event", {"notice": "cannot return after cold reopen"})
        rpc(worker, storage, "unload")

        root = read_json(root_file)
        assert set(root["applicationState"]) == {"conversation", "replay", "working"}
        selected = root["applicationState"]["conversation"]
        image = engine / selected["path"]
        assert sha256(image.read_bytes()).hexdigest() == selected["sha256"]
        assert not any(image.with_name(image.name + suffix).exists() for suffix in ("-wal", "-shm", "-journal"))
        with closing(sqlite3.connect(image.as_uri() + "?mode=ro&immutable=1", uri=True)) as snapshot:
            assert snapshot.execute("PRAGMA journal_mode").fetchone() == ("delete",)
            assert snapshot.execute("SELECT event_id, brain_id FROM events").fetchall() == [(event_id, storage.name)]
        with admit_mini_connected_load(cold, storage, _plan(payer, saved["metadataSha256"])):
            rpc(cold, storage, "load")
        loaded = cold.brains[storage.name]
        assert loaded.conversation.payload_by_id("message", message["id"]) == message
        row, = loaded.events.recent()
        assert (row["eventId"], row["kind"], row["jobId"], row["payload"]) == (event_id, "chat-mutation", "operation-fixture", payload)
        assert loaded.events.integrity() == "ok"
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            loaded.events.connection.execute("DELETE FROM events WHERE event_id=?", (event_id,))
        rpc(cold, storage, "unload")
        assert all(sha256(path.read_bytes()).hexdigest() == digest for path, digest in original.items() if path != root_file)

        # Even if an invalid fixture recomputes the outer content seal, the
        # built-in EventLog constructor cannot silently repair its schema.
        with closing(sqlite3.connect(image)) as damaged:
            damaged.execute("DROP TRIGGER events_no_delete")
        corrupt_root = deepcopy(root)
        corrupt_root["applicationState"]["conversation"].update(bytes=image.stat().st_size,
            sha256=sha256(image.read_bytes()).hexdigest())
        atomic_write_json(root_file, corrupt_root)
        with admit_mini_connected_load(cold, storage, _plan(payer, sha256(root_file.read_bytes()).hexdigest())):
            with pytest.raises(ValueError, match="event log schema"):
                rpc(cold, storage, "load")
        assert storage.name not in cold.brains
    finally:
        cold.shutdown({}, None)
        worker.shutdown({}, None)
