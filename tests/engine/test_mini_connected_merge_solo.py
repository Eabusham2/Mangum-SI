"""Quiet mixed Merge admission, using only ordinary sealed SQLite and typed metadata."""
from hashlib import sha256
from contextlib import closing
from dataclasses import replace
import json
import sqlite3
import struct

import pytest

from omni_core.conversation_ledger import NeuralConversationLedger
from omni_core.offload import DurableReplayBuffer, PagedWorkingMemory, ResourcePolicy, MIB
from omni_core.recent_token_activity import RecentTokenActivity, token_hash


def _quiet_book(tmp_path):
    engine = tmp_path / "solo" / "engine"
    engine.mkdir(parents=True)
    policy = ResourcePolicy(tmp_path, shared_resource_owner_id="mixed", shared_storage_pool_bytes=64 * MIB,
        hardware_tier="micro", execution_device="cpu", include_accelerator_memory=False)
    book = NeuralConversationLedger(engine / "conversation.sqlite3", "solo")
    try:
        book.append("message", [{"id": "history-preserved", "role": "human", "content": "fixture history", "created_at": "2026-11-27T15:00:00Z"}])
        summary = book.summary()
    finally:
        book.close()
    replay, working = DurableReplayBuffer(engine / "state" / "replay.sqlite3", policy), PagedWorkingMemory(engine / "state" / "working-memory.sqlite3", policy)
    for image in (replay.path, working.path):
        with closing(sqlite3.connect(image)) as db:
            assert db.execute("PRAGMA journal_mode=DELETE").fetchone() == ("delete",)
    empty = sha256().hexdigest()
    root = {"brain_id": "solo", "format": "omni-cortex-engine", "release_format": "stable-1.0",
        "workspace_items": [], "memory_lifecycle": {"afterimageItems": [], "scratchItems": [], "activeFocus": []},
        "recent_token_context": [], "recent_token_activity": RecentTokenActivity().metadata([]),
        "current_context": {"tokenCount": 0, "tokenHash": "", "sensorySlots": 0, "recentTokenCount": 0, "recentTokenHash": token_hash([]),
            "updatedAt": "2026-11-27T15:00:00Z"}, "conversation": summary,
        "paged_working_memory": {"format": "omni-working-memory-pages", "formatVersion": 1, "temporary": True,
            "count": 0, "highWaterId": 0, "contentSha256": empty}, "pending_chat_slow_learning": [],
        "accepted_chat_inputs": [], "completed_chat_turns": [], "ingestion_checkpoints": {}, "app_observation_frontier": None,
        "counters": {"training_steps": 23, "inference_count": 7}, "updated_at": "2026-11-27T15:01:00Z"}
    return engine, root, policy, {"format": "omni-replay-sqlite", "formatVersion": 1, "count": 0, "highWaterId": 0, "contentSha256": empty}


def test_quiet_solo_uses_exact_sealed_image_receipts_and_passive_history(tmp_path):
    from omni_core.mini_connected_merge_solo import read_quiet_solo_application

    engine, root, policy, replay = _quiet_book(tmp_path)
    paths = ["conversation.sqlite3", "state/replay.sqlite3", "state/working-memory.sqlite3"]
    before = {path: (engine / path).read_bytes() for path in paths}
    receipts = read_quiet_solo_application(engine, root, replay, policy=policy)
    assert receipts == {role: {"path": path, "bytes": len(before[path]), "sha256": sha256(before[path]).hexdigest()}
        for role, path in zip(("conversation", "replay", "working"), paths, strict=True)}
    assert all((engine / path).read_bytes() == data for path, data in before.items())


@pytest.mark.parametrize(("variant", "error"), [("ring", "prompt|dialogue"), ("pending", "pending"),
    ("afterimage", "afterimage"), ("app", "App"), ("actual-page", "working"), ("actual-replay", "replay"),
    ("unfinished-turn", "accepted"), ("sidecar", "standalone|sealed")])
def test_solo_lift_does_not_silently_drop_live_or_unsealed_state(tmp_path, variant, error):
    from omni_core.mini_connected_merge_solo import read_quiet_solo_application

    engine, root, policy, replay = _quiet_book(tmp_path)
    if variant == "ring":
        root["recent_token_context"] = [1, 2]
    elif variant == "pending":
        root["pending_chat_slow_learning"] = [{"jobId": "not-transferred"}]
    elif variant == "afterimage":
        root["memory_lifecycle"]["afterimageItems"] = [{"id": "live"}]
    elif variant == "app":
        root["app_observation_frontier"] = {"state": "observed"}
    elif variant in ("actual-page", "actual-replay"):
        file, table, shape = (("state/working-memory.sqlite3", "working_pages", ("p", "", "{}", "a" * 64, "torch.float32", "[1]", b"junk", 17))
            if variant == "actual-page" else ("state/replay.sqlite3", "replay", (17, "a" * 64, "torch.float32", "[1]", b"junk")))
        with closing(sqlite3.connect(engine / file)) as db, db:
            db.execute(f"INSERT INTO {table} VALUES (NULL,{','.join('?' for _ in shape)})", shape)
    elif variant == "unfinished-turn":
        root["accepted_chat_inputs"] = [{"turnId": "unfinished", "inputSha256": "a" * 64, "humanMessageId": "original"}]
    else:
        (engine / "state" / "replay.sqlite3-wal").write_bytes(b"live fixture")
    with pytest.raises(ValueError, match=error):
        read_quiet_solo_application(engine, root, replay, policy=policy)


@pytest.mark.parametrize("with_hidden_working", [False, True])
def test_frozen_solo_state_copy_keeps_the_real_mss_and_sqlite_bytes(tmp_path, with_hidden_working):
    from omni_core.config import OmniConfig
    from omni_core.mini_connected_identity_rebind import _padded_header
    from omni_core.mini_connected_merge_solo import copy_frozen_mini_solo_state
    from omni_core.offload import _canonical_sha
    from tests.engine.test_mini_descriptor_boundary import descriptor

    engine, root, policy, replay = _quiet_book(tmp_path)
    restored = tmp_path / "private-frozen" / "solo" / "engine"
    restored.mkdir(parents=True)
    layout = descriptor()
    config = replace(OmniConfig.micro(), native_architecture=layout, device="cpu", max_seq_len=layout["shape"]["maxSequenceLength"])
    tensors = {"state.liquid": {"dtype": "F32", "shape": [1, 1], "data_offsets": [0, 4]}}
    if with_hidden_working:
        tensors["state.working_memory"] = {"dtype": "F32", "shape": [1, 1], "data_offsets": [4, 8]}
    header = _padded_header(tensors)
    plastic = struct.pack("<Q", len(header)) + header + bytes(4 * len(tensors))
    roles = {}
    for role, raw, count in (("core", b"opaque-original-packed-core", 1), ("plasticity", plastic, len(tensors)),
                            ("optimizer", b"opaque-original-optimizer", 0)):
        stamp = sha256(raw).hexdigest()
        path = f"blobs/{stamp}.safetensors"
        (engine / "state" / path).parent.mkdir(exist_ok=True)
        (engine / "state" / path).write_bytes(raw)
        roles[role] = {"path": path, "bytes": len(raw), "sha256": stamp, "tensorCount": count}
    app = "omni-mini-application-checkpoint-1"
    body = {"format": "omni-mutable-state", "formatVersion": 1, "brainId": "solo", "roles": roles, "replay": replay,
        "metadata": {"miniApplicationFormat": app, "nativeArchitectureSha256": layout["sha256"], "trainingSteps": 23,
            "runtimeContextTokens": config.max_seq_len, "parameterChecksum": "f" * 64}}
    state = _canonical_sha(body)
    path = f"generations/{state}/manifest.json"
    raw = json.dumps({**body, "contentSha256": state}, indent=2).encode() + b"\n"
    (engine / "state" / path).parent.mkdir(parents=True)
    (engine / "state" / path).write_bytes(raw)
    pointer = {"activeGeneration": state, "contentSha256": state, "generationManifest": path,
        "generationManifestSha256": sha256(raw).hexdigest()}
    (engine / "state" / "manifest.json").write_text(json.dumps(pointer, indent=2) + "\n")
    root.update(config=config.to_dict(), mutable_state=pointer,
        mini_application_checkpoint={"format": app, "coreSha256": roles["core"]["sha256"], "generationSha256": state,
            "nativeArchitectureSha256": layout["sha256"]},
        files={"core": "state/" + roles["core"]["path"], "substrate": "state/" + roles["core"]["path"],
            "plasticity": "state/" + roles["plasticity"]["path"]})
    (engine / "brain.json").write_text(json.dumps(root) + "\n")
    before = {path.relative_to(engine): path.read_bytes() for path in engine.rglob("*") if path.is_file() and path.name != "brain.json"}
    if with_hidden_working:
        with pytest.raises(ValueError, match="workspace or afterimage tensors"):
            copy_frozen_mini_solo_state(engine, restored, root, policy=policy)
        assert not list(restored.iterdir())
    else:
        copy_frozen_mini_solo_state(engine, restored, root, policy=policy)
        assert {path.relative_to(restored): path.read_bytes() for path in restored.rglob("*") if path.is_file()} == before
    assert all((engine / path).read_bytes() == raw for path, raw in before.items())


def test_mixed_application_keeps_solo_history_and_counts_beside_scoped_connected_jobs(tmp_path):
    from omni_core.mini_connected_conversation import adopt_nested_mini_connected_conversation
    from omni_core.mini_connected_merge_dialogue import adopt_nested_mini_dialogue
    from omni_core.mini_connected_merge_replay import stage_nested_mini_replay_queue
    from omni_core.mini_connected_merge_solo import read_quiet_solo_application
    from omni_core.mini_connected_merge_sources import MiniConnectedSoloLift, plan_mini_connected_flatten
    from tests.engine.test_mini_connected_inherited_replay_data import _selected_pending_parents
    from tests.engine.test_mini_connected_merge_banks import _region

    target, policy, _, sources, original_jobs = _selected_pending_parents(tmp_path)
    engine, solo, _, solo_replay = _quiet_book(tmp_path)
    solo_raw = json.dumps(solo).encode()
    (engine / "brain.json").write_bytes(solo_raw)
    stamp = sha256(solo_raw).hexdigest()
    inputs, ordered = {**sources, "solo": engine}, []
    for owner in ("left-graph", "solo", "right-graph"):
        path = inputs[owner]
        if owner == "solo":
            shape = {**_region(0, owner, 16), "rootSha256": stamp}
            declaration = MiniConnectedSoloLift(shape, read_quiet_solo_application(engine, solo, solo_replay, policy=policy))
        else:
            declaration = json.loads((path / "mini-connected-sources" / "mini-connected-sources.json").read_bytes())
        root = (path / "brain.json").read_bytes()
        ordered.append((declaration, root, sha256(root).hexdigest()))
    plan = plan_mini_connected_flatten("target-graph", tuple(ordered))
    destination = NeuralConversationLedger(target / "mixed.sqlite3", "target-graph")
    try:
        adopt_nested_mini_connected_conversation(destination, plan, inputs, payer=policy)
        source, = destination.connection.execute("SELECT original_id FROM mini_connected_conversation_sources WHERE parent_id='solo' AND kind='message'").fetchone()
        assert source == "history-preserved"
        caps = (("left-graph", 32), ("solo", 32), ("right-graph", 40))
        dialogue = adopt_nested_mini_dialogue(destination, plan, inputs, caps, policy=policy)
        assert dialogue["tokens"] == 0 and dialogue["inferenceCount"] == 7
        proof = stage_nested_mini_replay_queue(destination, plan, inputs, 38, policy=policy)
        assert proof["trainingSteps"] == 38 and proof["pending"] == 2
        raw, = destination.connection.execute("SELECT payload FROM mini_connected_replay_queue").fetchone()
        queue = json.loads(raw)
        assert [job["inheritedReplay"]["sourceJobId"] for job in queue["pending"]] == [job["jobId"] for job in original_jobs]
        assert list(queue["inheritedReplay"]["streaks"]) == ["left-graph", "right-graph"]
    finally:
        destination.close()
