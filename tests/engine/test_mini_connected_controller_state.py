from contextlib import closing
from hashlib import sha256
import sqlite3

import pytest

from omni_core.mini_connected_adoption import MiniConnectedLoadPlan, admit_mini_connected_load
from omni_core.mini_connected_application_state import write_mini_connected_controller_state
from omni_core.offload import MIB
from omni_core.persistence import atomic_write_json, read_json
from tests.engine.test_mini_connected_sources import parents
from tests.engine.test_mini_connected_worker import rpc, selected_minis
from worker import Worker


def test_connected_worker_restores_only_its_selected_current_bounded_token_state(selected_minis):
    storage, policy, _, _, original = selected_minis
    root_path = storage / "engine" / "brain.json"
    worker, cold = Worker(), Worker()

    def load(owner, stamp):
        plan = MiniConnectedLoadPlan(policy, stamp, cpu_hot_bytes=2 * MIB, resident_bytes=MIB,
            scratch_bytes=MIB, tile_bytes=MIB, page_tokens=2)
        with admit_mini_connected_load(owner, storage, plan):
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
