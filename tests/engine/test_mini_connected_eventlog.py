from copy import deepcopy
from hashlib import sha256
import sqlite3
from contextlib import closing

import pytest

from omni_core.mini_connected_adoption import MiniConnectedLoadPlan, admit_mini_connected_load
from omni_core.offload import MIB
from omni_core.persistence import EventLog, atomic_write_json, read_json
from tests.engine.test_mini_connected_sources import parents
from tests.engine.test_mini_connected_worker import rpc, selected_minis
from worker import Worker


def test_connected_worker_selects_real_event_log_with_the_same_conversation_image(selected_minis):
    storage, payer, _, _, original = selected_minis
    engine = storage / "engine"
    root_file = engine / "brain.json"
    worker, cold = Worker(), Worker()

    def plan(stamp):
        return MiniConnectedLoadPlan(payer, stamp, cpu_hot_bytes=2 * MIB, resident_bytes=MIB,
            scratch_bytes=MIB, tile_bytes=MIB, page_tokens=2)

    try:
        with admit_mini_connected_load(worker, storage, plan(original[root_file])):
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
        with admit_mini_connected_load(cold, storage, plan(saved["metadataSha256"])):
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
        with admit_mini_connected_load(cold, storage, plan(sha256(root_file.read_bytes()).hexdigest())):
            with pytest.raises(ValueError, match="event log schema"):
                rpc(cold, storage, "load")
        assert storage.name not in cold.brains
    finally:
        cold.shutdown({}, None)
        worker.shutdown({}, None)
