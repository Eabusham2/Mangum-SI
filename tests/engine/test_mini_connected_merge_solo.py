"""Quiet mixed Merge admission, using only ordinary sealed SQLite and typed metadata."""
from hashlib import sha256
from contextlib import closing
from dataclasses import replace
import gc
import json
import sqlite3
import struct

import pytest

from omni_core.conversation_ledger import NeuralConversationLedger
from omni_core.offload import DurableReplayBuffer, PagedWorkingMemory, ResourcePolicy, MIB
from omni_core.recent_token_activity import RecentTokenActivity, token_hash


def _quiet_book(tmp_path, *, owner="solo"):
    engine = tmp_path / owner / "engine"
    engine.mkdir(parents=True)
    policy = ResourcePolicy(tmp_path, shared_resource_owner_id="mixed", shared_storage_pool_bytes=64 * MIB,
        hardware_tier="micro", execution_device="cpu", include_accelerator_memory=False)
    book = NeuralConversationLedger(engine / "conversation.sqlite3", owner)
    try:
        book.append("message", [{"id": "history-preserved", "role": "human", "content": "fixture history", "created_at": "2026-11-27T15:00:00Z"}])
        summary = book.summary()
    finally:
        book.close()
    replay, working = DurableReplayBuffer(engine / "state" / "replay.sqlite3", policy), PagedWorkingMemory(engine / "state" / "working-memory.sqlite3", policy)
    gc.collect()  # Finalize SQLite handles owned by the completed fixture transactions.
    for image in (replay.path, working.path):
        with closing(sqlite3.connect(image)) as db:
            assert db.execute("PRAGMA journal_mode=DELETE").fetchone() == ("delete",)
    empty = sha256().hexdigest()
    root = {"brain_id": owner, "format": "omni-cortex-engine", "release_format": "stable-1.0",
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


def test_quiet_solo_admits_only_the_receipted_retained_replay(tmp_path):
    import torch
    from omni_core.mini_connected_merge_solo import read_quiet_solo_application

    engine, root, policy, _ = _quiet_book(tmp_path)
    root["config"] = {"d_model": 16, "idea_dim": 16}
    path = engine / "state/replay.sqlite3"
    original = DurableReplayBuffer(path, policy)
    original.append(torch.arange(16, dtype=torch.float32))
    checkpoint = original.checkpoint()
    gc.collect()
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("PRAGMA journal_mode=DELETE").fetchone() == ("delete",)
    raw = path.read_bytes()
    receipt = read_quiet_solo_application(engine, root, checkpoint, policy=policy)["replay"]
    assert receipt == {"path": "state/replay.sqlite3", "bytes": len(raw), "sha256": sha256(raw).hexdigest()}
    assert path.read_bytes() == raw
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("INSERT INTO replay(created_at,sha256,dtype,shape_json,payload) SELECT created_at,sha256,dtype,shape_json,payload FROM replay")
    with pytest.raises(ValueError, match="replay.*checkpoint"):
        read_quiet_solo_application(engine, root, checkpoint, policy=policy)


@pytest.mark.parametrize("variant", ["text", "superseded", "structured", "tampered-audit", "wrong-count"])
def test_mixed_merge_keeps_only_proved_quiet_solo_app_history(tmp_path, variant):
    from types import SimpleNamespace
    from omni_core.app_observation import HEAD_FORMAT
    from omni_core.app_observation_audit import AppObservationAuditWriter, copy_app_observation_audit_snapshot
    from omni_core.mini_connected_application_state import _open_mini_connected_genesis_stores, save_application_state
    from omni_core.mini_connected_layout import mini_region_engine_path
    from omni_core.mini_connected_merge_app import stage_nested_mini_app_observations, verify_nested_mini_app_observations
    from omni_core.mini_connected_merge_solo import read_quiet_solo_application
    from omni_core.mini_connected_merge_sources import MiniConnectedSoloLift, plan_mini_connected_flatten
    from tests.engine.test_mini_connected_inherited_replay_data import _selected_pending_parents
    from tests.engine.test_mini_connected_merge_banks import _region

    target, policy, _, sources, _ = _selected_pending_parents(tmp_path)
    engine, solo, _, solo_replay = _quiet_book(tmp_path)
    solo["counters"]["experiences"] = 8 if variant != "wrong-count" else 0
    learned = {"kind": "experience", "source": "mcp-app", "steps": 0, "sourceLabel": "reviewed-mcp-app:source/artifact",
        "experienceCountBefore": 6, "experienceCountAfter": 7, "assemblyId": "a" * 24, "afterimageId": "b" * 32,
        "textSha256": "c" * 64, "textBytes": 7}
    head = {"format": HEAD_FORMAT, "version": 1, "streamId": "solo-app-queue", "ordinal": 3,
        "recordSha256": "d" * 64, "dataSha256": "e" * 64, "previousSha256": "f" * 64,
        "baseFrontierSha256": "a" * 64, "disposition": "observe", "state": "observed", "committedAt": "2026-11-27T15:00:10Z",
        "learning": learned}
    audit = None
    if variant == "superseded":
        head.update(disposition="superseded", state="advanced-without-observation", learning=None)
    if variant in ("structured", "tampered-audit"):
        writer = AppObservationAuditWriter(SimpleNamespace(engine_path=engine, brain_id="solo", resource_policy=policy),
            SimpleNamespace(record_sha256=head["recordSha256"], data_sha256=head["dataSha256"]))
        try:
            writer.add({"format": "omni-native-app-observation-block", "version": 1, "sourceBrainId": "solo",
                "recordSha256": head["recordSha256"], "dataSha256": head["dataSha256"], "blockIndex": 0,
                "kind": "structured", "sourceEncoding": "approved-data-json", "sourceSha256": "f" * 64,
                "sourceBytes": 7, "wholeInputTraversed": True, "nativeSensory": False, "fetched": False})
            head["content"] = writer.finalize()
            writer.committed = True
        finally:
            writer.close()
        audit = engine / head["content"]["audit"]["path"]
    solo["app_observation_frontier"] = head
    solo_raw = json.dumps(solo).encode()
    (engine / "brain.json").write_bytes(solo_raw)
    stamp = sha256(solo_raw).hexdigest()
    if variant == "wrong-count":
        with pytest.raises(ValueError, match="App.*experience count"):
            read_quiet_solo_application(engine, solo, solo_replay, policy=policy)
        return
    shape = {**_region(0, "solo", 16), "rootSha256": stamp}
    solo_input = (MiniConnectedSoloLift(shape, read_quiet_solo_application(engine, solo, solo_replay, policy=policy)), solo_raw, stamp)
    connected = sources["left-graph"]
    connected_raw = (connected / "brain.json").read_bytes()
    original = json.loads((connected / "mini-connected-sources/mini-connected-sources.json").read_bytes())
    plan = plan_mini_connected_flatten("target-graph", ((original, connected_raw, sha256(connected_raw).hexdigest()), solo_input))
    scratch = target / ".mini-assembly-solo-app-fixture"
    scratch.mkdir()
    with _open_mini_connected_genesis_stores(target.parent, scratch / "application", policy) as stores:
        book = stores.conversation_ledger
        if variant == "tampered-audit":
            audit.write_bytes(audit.read_bytes().replace(b'structured', b'structurEd'))
            with pytest.raises(ValueError, match="App.*audit"):
                stage_nested_mini_app_observations(book, plan, {"solo": engine, "left-graph": connected}, policy=policy)
            assert book.connection.execute("SELECT 1 FROM sqlite_schema WHERE name='mini_connected_inherited_app_observations'").fetchone() is None
            return
        if audit is not None:
            audit_before = audit.read_bytes()
        proof = stage_nested_mini_app_observations(book, plan, {"solo": engine, "left-graph": connected}, policy=policy)
        owner, source_root, epoch, raw = book.connection.execute(
            "SELECT source_graph_id,source_root_sha256,source_attention_epoch,payload FROM mini_connected_inherited_app_observations").fetchone()
        assert (owner, source_root, epoch) == ("solo", stamp, 0)
        assert json.loads(raw) == {"version": 1, "head": head, "experienceCount": 8}
        assert book.connection.execute("SELECT 1 FROM sqlite_schema WHERE name='mini_connected_app_observation'").fetchone() is None
        selected = save_application_state(target, stores, policy, None)
        if audit is not None:
            assert audit.read_bytes() == audit_before
    retained = target / "mini-connected-sources" / mini_region_engine_path(2)
    retained.mkdir(parents=True)
    (retained / "brain.json").write_bytes(solo_raw)
    copy_app_observation_audit_snapshot(engine, retained, solo, policy=policy)
    verify_nested_mini_app_observations(target, plan.architecture, selected["conversation"], proof, policy=policy)
    if variant == "structured":
        from tests.engine.test_mini_connected_merge_banks import _approved_parent

        # Reorder the entire first group; re-read the original retained leaf
        # at its source-local region offset, never the new display offset.
        other = sources["right-graph"]
        other_raw = (other / "brain.json").read_bytes()
        other_arch = json.loads((other / "mini-connected-sources/mini-connected-sources.json").read_bytes())
        bank = {**plan.parents[0].selected_bank, "descriptorSha256": plan.architecture["sha256"]}
        prior = _approved_parent(plan.architecture, bank, extra={"applicationState": selected})
        (target / "brain.json").write_bytes(prior[1])
        remerge = plan_mini_connected_flatten("another-target", ((other_arch, other_raw, sha256(other_raw).hexdigest()), prior))
        ledger = NeuralConversationLedger(tmp_path / "another.sqlite3", "another-target")
        try:
            assert stage_nested_mini_app_observations(ledger, remerge, {"right-graph": other, "target-graph": target}, policy=policy) == proof
        finally:
            ledger.close()
        retained_audit = retained / head["content"]["audit"]["path"]
        retained_audit.write_bytes(retained_audit.read_bytes().replace(b'structured', b'structurEd'))
        with pytest.raises(ValueError, match="App.*audit"):
            verify_nested_mini_app_observations(target, plan.architecture, selected["conversation"], proof, policy=policy)
    assert (engine / "brain.json").read_bytes() == solo_raw


@pytest.mark.parametrize("excluded", [False, True])
def test_initial_mini_merge_keeps_a_solo_app_receipt_passive_in_the_selected_book(tmp_path, monkeypatch, excluded):
    from omni_core import mini_connected_conversation as adoption
    from omni_core.app_observation import HEAD_FORMAT
    from omni_core.mini_connected_application_state import _open_mini_connected_genesis_stores, save_application_state
    from omni_core.mini_connected_layout import make_mini_connected_architecture, mini_region_engine_path
    from omni_core.mini_connected_merge_app import verify_nested_mini_app_observations
    from tests.engine.test_mini_connected_merge_banks import _region

    owner = "new-joined"
    engine = tmp_path / owner / "engine"
    stage = engine / "mini-connected-sources"
    policy = ResourcePolicy(tmp_path, shared_resource_owner_id=owner, shared_storage_pool_bytes=64 * MIB,
        hardware_tier="micro", execution_device="cpu", include_accelerator_memory=False)
    head = {"format": HEAD_FORMAT, "version": 1, "streamId": "fixture-app", "ordinal": 1,
        "recordSha256": "1" * 64, "dataSha256": "2" * 64, "previousSha256": "0" * 64,
        "baseFrontierSha256": "0" * 64, "disposition": "observe", "state": "observed",
        "committedAt": "2026-11-27T15:00:10Z",
        "learning": {"kind": "experience", "source": "mcp-app", "steps": 0, "sourceLabel": "reviewed-mcp-app:source/artifact",
            "experienceCountBefore": 0, "experienceCountAfter": 1, "assemblyId": "a" * 24, "afterimageId": "b" * 32,
            "textSha256": "c" * 64, "textBytes": 7}}
    parents, regions = [], []
    for index, parent_owner in enumerate(("left-solo", "right-solo")):
        path = stage / mini_region_engine_path(index)
        path.mkdir(parents=True)
        parents.append(path)
        ledger = NeuralConversationLedger(path / "conversation.sqlite3", parent_owner)
        try:
            text = "excluded fixture source" if index else "ordinary parent history"
            ledger.append("message", [{"id": "message", "role": "human", "content": text}])
            if index and excluded:
                digest, = ledger.connection.execute("SELECT payload_sha256 FROM entries").fetchone()
                with ledger.connection as db:
                    db.execute("INSERT INTO unlearning_learning_exclusions VALUES(?,?,?,?,?,?)",
                        ("d" * 64, "message:message", digest, sha256(text.encode()).hexdigest(), 1, 1))
            root = {"brain_id": parent_owner, "conversation": ledger.summary(),
                **({"app_observation_frontier": head, "counters": {"experiences": 1}} if not index else {})}
            ledger.connection.execute("PRAGMA journal_mode=DELETE")
        finally:
            ledger.close()
        raw = json.dumps(root).encode()
        (path / "brain.json").write_bytes(raw)
        regions.append({**_region(index, parent_owner, 16), "rootSha256": sha256(raw).hexdigest()})
    descriptor = make_mini_connected_architecture(owner, regions)
    (stage / "mini-connected-sources.json").write_text(json.dumps(descriptor))
    # The native tensor closure is independently tested. Here the real
    # adoption code still verifies both Roots and reads the sealed ledgers.
    monkeypatch.setattr(adoption, "verify_mini_connected_sources", lambda *_args, **_kwargs: tuple(parents))
    witness = {file: file.read_bytes() for path in parents for file in (path / "brain.json", path / "conversation.sqlite3")}
    scratch = engine / ".mini-assembly-app-fixture"
    scratch.mkdir()
    with _open_mini_connected_genesis_stores(engine.parent, scratch / "application", policy) as stores:
        book = stores.conversation_ledger
        if excluded:
            with pytest.raises(ValueError, match="grouped source exclusions"):
                adoption.adopt_mini_connected_conversation(book, descriptor, stage, payer=policy)
            assert book.integrity()["totalEntries"] == 0
        else:
            receipt = adoption.adopt_mini_connected_conversation(book, descriptor, stage, payer=policy)
            assert receipt["counts"]["inserted"] == 2
            row, = book.connection.execute(
                "SELECT source_graph_id,source_root_sha256,source_attention_epoch,payload FROM mini_connected_inherited_app_observations").fetchall()
            assert row[:3] == ("left-solo", regions[0]["rootSha256"], 0)
            assert json.loads(row[3]) == {"version": 1, "head": head, "experienceCount": 1}
            assert adoption.adopt_mini_connected_conversation(book, descriptor, stage, payer=policy)["counts"]["inserted"] == 0
            selected = save_application_state(engine, stores, policy, None)
            digest = sha256((json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode()).hexdigest()
            verify_nested_mini_app_observations(engine, descriptor, selected["conversation"], {"rows": 1, "sha256": digest}, policy=policy)
        assert book.connection.execute(
            "SELECT 1 FROM sqlite_schema WHERE name='mini_connected_app_observation'").fetchone() is None
    assert all(path.read_bytes() == raw for path, raw in witness.items())


def test_connected_mini_runtime_keeps_the_reviewed_sum_of_working_slots():
    from types import SimpleNamespace
    from omni_core.config import OmniConfig
    from omni_core import mini_connected_decoder

    configs = [replace(OmniConfig.micro(), d_model=16, idea_dim=16, working_memory_slots=4, max_seq_len=40),
               replace(OmniConfig.micro(), d_model=24, idea_dim=24, working_memory_slots=7, max_seq_len=32)]
    joined = mini_connected_decoder._joined_mini_config([SimpleNamespace(config=config) for config in configs])
    assert (joined.d_model, joined.idea_dim, joined.working_memory_slots, joined.max_seq_len) == (40, 40, 11, 32)
    assert [(config.d_model, config.working_memory_slots) for config in configs] == [(16, 4), (24, 7)]


@pytest.mark.parametrize("excluded", [False, True])
def test_initial_mini_cold_state_keeps_exact_parent_features_without_importing_a_live_turn(tmp_path, monkeypatch, excluded):
    import torch
    from omni_core import mini_connected_merge_solo as solo
    from omni_core.mini_connected_application_state import _open_mini_connected_genesis_stores, save_application_state
    from omni_core.mini_connected_layout import make_mini_connected_architecture
    from omni_core.mini_connected_merge_replay import verify_nested_mini_latent_replay
    from omni_core.mini_connected_merge_working import verify_nested_mini_cold_working
    from tests.engine.test_mini_connected_merge_banks import _region

    target = tmp_path / "target"
    target.mkdir()
    engine = target / "engine"
    scratch = engine / ".mini-assembly-opaque-fixture"
    scratch.mkdir(parents=True)
    policy = ResourcePolicy(tmp_path, shared_resource_owner_id="target", shared_storage_pool_bytes=64 * MIB,
        hardware_tier="micro", execution_device="cpu", include_accelerator_memory=False)
    sources, regions, replay_choices, originals = {}, [], {}, {}
    for index, (owner, width) in enumerate((("left", 16), ("right", 24))):
        source = target / "merge" / "parents" / owner / "engine"
        source.mkdir(parents=True)
        sources[owner] = source
        book = NeuralConversationLedger(source / "conversation.sqlite3", owner)
        try:
            book.append("message", [{"id": "excluded-if-marked", "role": "human", "content": "fixture"}])
            if excluded and index == 0:
                digest, = book.connection.execute("SELECT payload_sha256 FROM entries").fetchone()
                with book.connection as db:
                    db.execute("INSERT INTO unlearning_learning_exclusions VALUES(?,?,?,?,?,?)",
                        ("a" * 64, "message:excluded-if-marked", digest, "b" * 64, 1, 1))
            book.connection.execute("PRAGMA journal_mode=DELETE")
            head = book.summary()
        finally:
            book.close()
        working = PagedWorkingMemory(source / "state/working-memory.sqlite3", policy)
        replay = DurableReplayBuffer(source / "state/replay.sqlite3", policy)
        if index:
            working.append(torch.arange(width, dtype=torch.float32), {"id": "a" * 32, "assemblyId": "c" * 24,
                "source": "fixture", "salience": 0.25, "rehearsals": 1, "enteredAt": "2026-11-27T15:00:00Z",
                "lastActiveAt": "2026-11-27T15:00:00Z"})
        else:
            replay.append(torch.arange(width, dtype=torch.float32))
        replay_choices[source] = {"replay": replay.checkpoint()}
        root = {"brain_id": owner, "format": "omni-cortex-engine", "release_format": "stable-1.0", "conversation": head,
            "config": {"d_model": width, "idea_dim": width, "working_memory_slots": index + 4},
            "paged_working_memory": working.checkpoint(), "recent_token_context": [5, 6],
            "pending_chat_slow_learning": [{"jobId": "no-live-authority"}]}
        gc.collect()
        for path in (working.path, replay.path):
            with closing(sqlite3.connect(path)) as db:
                db.execute("PRAGMA journal_mode=DELETE")
            originals[path] = path.read_bytes()
        raw = json.dumps(root).encode()
        (source / "brain.json").write_bytes(raw)
        originals[source / "brain.json"] = raw
        regions.append({**_region(index, owner, width), "rootSha256": sha256(raw).hexdigest()})
    descriptor = make_mini_connected_architecture("target", regions)
    # Replace only the tensor-generation lookup; the selected replay
    # receipt, working checkpoint and real SQLite page bytes are verified.
    monkeypatch.setattr(solo, "_selection", lambda source, _root: (None, replay_choices[source]))
    with _open_mini_connected_genesis_stores(target, scratch / "application", policy) as stores:
        if excluded:
            with pytest.raises(ValueError, match="grouped .* exclusions"):
                solo.stage_initial_mini_cold_state(stores, descriptor, sources, policy=policy)
            assert stores.paged_working_memory.count() == len(stores.replay) == 0
        else:
            proof = solo.stage_initial_mini_cold_state(stores, descriptor, sources, policy=policy)
            selected = save_application_state(engine, stores, policy, None)
            assert proof["working"]["rows"] == proof["replay"]["rows"] == 1
            verify_nested_mini_latent_replay(engine, "target", selected["replay"], 40, proof["replay"], policy=policy)
            verify_nested_mini_cold_working(engine, "target", selected["working"], 40, 2, proof["working"], policy=policy)
            assert [value.tolist() for value in stores.replay] == [list(range(16)) + [0] * 24]
            with closing(sqlite3.connect(stores.paged_working_memory.path)) as db:
                assembly, raw = db.execute("SELECT assembly_id,payload FROM working_pages").fetchone()
            assert assembly == "mini-region-1/" + "c" * 24
            assert struct.unpack("<40f", raw) == (0.,) * 16 + tuple(map(float, range(24)))
            assert stores.conversation_ledger.connection.execute(
                "SELECT 1 FROM sqlite_schema WHERE name IN ('mini_connected_controller_state','mini_connected_replay_queue')").fetchone() is None
    assert all(path.read_bytes() == raw for path, raw in originals.items())


@pytest.mark.parametrize(("variant", "error"), [("ring", "prompt|dialogue"), ("pending", "pending"),
    ("ring-hash", "context bindings"), ("ring-afterimage", "afterimage"), ("ring-sensory", "sensory"),
    ("afterimage", "afterimage"), ("app", "App"), ("actual-page", "working"), ("actual-replay", "replay"),
    ("unfinished-turn", "accepted"), ("sidecar", "standalone|sealed")])
def test_solo_lift_does_not_silently_drop_live_or_unsealed_state(tmp_path, variant, error):
    from omni_core.mini_connected_merge_solo import read_quiet_solo_application

    engine, root, policy, replay = _quiet_book(tmp_path)
    if variant == "ring":
        root["recent_token_context"] = [1, 2]
    elif variant.startswith("ring-"):
        tokens = [65, 66]
        span = {"tokenCount": 2, "afterimageId": "a" * 32 if variant == "ring-afterimage" else ""}
        root["config"] = {"max_seq_len": 32}
        root["recent_token_context"] = tokens
        root["recent_token_activity"] = RecentTokenActivity([span]).metadata(tokens)
        root["current_context"].update(tokenCount=2, tokenHash=token_hash(tokens), recentTokenCount=2,
            recentTokenHash="a" * 64 if variant == "ring-hash" else token_hash(tokens),
            sensorySlots=1 if variant == "ring-sensory" else 0)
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


def _typed_solo_source(tmp_path, variant, *, owner="solo", cycle=19):
    from omni_core.config import OmniConfig
    from omni_core.memory_lifecycle import OrganicMemoryLifecycle
    from omni_core.mini_connected_identity_rebind import _padded_header
    from omni_core.offload import _canonical_sha
    from tests.engine.test_mini_descriptor_boundary import descriptor

    engine, root, policy, replay = _quiet_book(tmp_path, owner=owner)
    layout = descriptor()
    config = replace(OmniConfig.micro(), native_architecture=layout, device="cpu", max_seq_len=layout["shape"]["maxSequenceLength"])
    tensors = {"state.liquid": {"dtype": "F32", "shape": [1, 32], "data_offsets": [0, 128]}}
    payload, afterimages = bytes(128), ()
    if variant == "hidden-working":
        tensors["state.working_memory"] = {"dtype": "F32", "shape": [1, 1], "data_offsets": [128, 132]}
        payload += bytes(4)
    elif variant != "quiet":
        lifecycle = OrganicMemoryLifecycle(cycle=cycle, settled_experiences=cycle, last_source="live-audio",
            last_settled_at="2026-11-27T15:00:01Z")
        # Same IDs in different retained owners must never share a clock or vector.
        for i in (1, 2):
            lifecycle.afterimage_items.append({"id": str(i) * 32, "assemblyId": str(i) * 24,
                "source": "live-audio" if i == 1 else "live-image", "strength": 0.4,
                "salience": 0.4, "novelty": 0.3, "predictionError": 0.2, "rehearsals": 1,
                "signals": {"activation": 0.25}, "retentionScore": 0.4, "activityScore": 0.25,
                "plasticityScore": 0.2, "reinforcementDrive": 0.1, "unfinishedScore": 0.2, "unfinished": False,
                "introducedCycle": cycle - i, "lastActiveCycle": cycle - i,
                "lastRescoredCycle": cycle, "lastSettledCycle": cycle, "ageCycles": i, "inactiveCycles": i})
        if variant != "hidden-afterimages":
            root["memory_lifecycle"] = lifecycle.metadata()
        if variant == "linked-ring":
            recent = [259, 99, 260, 111, 2]
            root["recent_token_context"] = recent
            root["recent_token_activity"] = RecentTokenActivity([{"afterimageId": "1" * 32, "tokenCount": len(recent)}]).metadata(recent)
            root["current_context"].update({"tokenCount": len(recent), "tokenHash": token_hash(recent),
                "recentTokenCount": len(recent), "recentTokenHash": token_hash(recent)})
        if variant == "active-sensory":
            root["current_context"]["sensorySlots"] = 1
        if variant == "unfinished-afterimage":
            for item in (root["memory_lifecycle"]["afterimageItems"][0], root["memory_lifecycle"]["scratchItems"][0]):
                item.update(unfinished=True, unfinishedScore=0.8)
        root["activity_clock"] = {"format": "omni-native-activity-clock", "version": 1, "elapsed": cycle * 11.0, "paused": False}
        width = 31 if variant == "wrong-width" else 32
        afterimages = (struct.pack(f"<{width}f", -0.0, *([float(cycle)] * (width - 1))),
                       struct.pack(f"<{width}f", float("nan") if variant == "nonfinite" else 0.0625, *([1.] * (width - 1))))
        if variant != "missing-tensor":
            tensors["memory_lifecycle.afterimage_vectors"] = {"dtype": "F32", "shape": [2, width],
                "data_offsets": [len(payload), len(payload) + sum(map(len, afterimages))]}
            payload += b"".join(afterimages)
    header = _padded_header(tensors)
    plastic = struct.pack("<Q", len(header)) + header + payload
    roles = {}
    for role, raw, count in (("core", b"opaque-original-packed-core", 1), ("plasticity", plastic, len(tensors)),
                            ("optimizer", b"opaque-original-optimizer", 0)):
        stamp = sha256(raw).hexdigest()
        path = f"blobs/{stamp}.safetensors"
        (engine / "state" / path).parent.mkdir(exist_ok=True)
        (engine / "state" / path).write_bytes(raw)
        roles[role] = {"path": path, "bytes": len(raw), "sha256": stamp, "tensorCount": count}
    app = "omni-mini-application-checkpoint-1"
    body = {"format": "omni-mutable-state", "formatVersion": 1, "brainId": owner, "roles": roles, "replay": replay,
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
    return engine, root, policy, roles, afterimages


@pytest.mark.parametrize(("variant", "error"), [("quiet", None), ("afterimages", None),
    ("hidden-working", "workspace"), ("hidden-afterimages", "afterimage"), ("missing-tensor", "afterimage"),
    ("wrong-width", "afterimage"), ("nonfinite", "afterimage"), ("linked-ring", "afterimage"),
    ("unfinished-afterimage", "afterimage"), ("active-sensory", "sensory")])
def test_frozen_solo_state_copy_keeps_the_real_mss_and_sqlite_bytes(tmp_path, variant, error):
    from omni_core.mini_connected_merge_solo import copy_frozen_mini_solo_state

    engine, root, policy, _, _ = _typed_solo_source(tmp_path, variant)
    restored = tmp_path / "private-frozen" / "solo" / "engine"
    restored.mkdir(parents=True)
    before = {path.relative_to(engine): path.read_bytes() for path in engine.rglob("*") if path.is_file() and path.name != "brain.json"}
    if error:
        with pytest.raises(ValueError, match=error):
            copy_frozen_mini_solo_state(engine, restored, root, policy=policy)
        assert not list(restored.iterdir())
    else:
        copy_frozen_mini_solo_state(engine, restored, root, policy=policy)
        assert {path.relative_to(restored): path.read_bytes() for path in restored.rglob("*") if path.is_file()} == before
    assert all((engine / path).read_bytes() == raw for path, raw in before.items())


@pytest.mark.parametrize("group_exclusion", [False, True])
def test_mixed_merge_reopens_exact_saved_afterimages_under_independent_leaf_clocks(tmp_path, group_exclusion):
    from shutil import copytree

    from omni_core.mini_connected_application_state import (_open_application_stores, _open_mini_connected_genesis_stores,
        save_application_state)
    from omni_core.mini_connected_layout import make_mini_connected_architecture, mini_region_engine_path
    from omni_core.mini_connected_link_checkpoint import _FORMAT as bank_format
    from omni_core.mini_connected_merge_afterimages import (iter_mini_connected_saved_afterimages, retire_mini_connected_saved_afterimages,
        stage_nested_mini_saved_afterimages, verify_nested_mini_saved_afterimages)
    from omni_core.mini_connected_merge_solo import verify_frozen_solo_mini_application
    from omni_core.mini_connected_merge_sources import MiniConnectedSoloLift, plan_mini_connected_flatten
    from omni_core.mini_connected_merge_working import adopt_nested_mini_cold_working, verify_nested_mini_cold_working
    from tests.engine.test_mini_connected_merge_banks import _approved_parent, _dialogue_fixture, _region

    target, policy, baseline, engines, _, _, _ = _dialogue_fixture(tmp_path, "excluded-opaque" if group_exclusion else "app-clock")
    selections, original = [], {}
    for owner, cycle in (("solo", 19), ("solo-b", 41)):
        leaf, root, _, roles, data = _typed_solo_source(tmp_path, "afterimages", owner=owner, cycle=cycle)
        raw = (leaf / "brain.json").read_bytes()
        selected = sha256(raw).hexdigest()
        _, images = verify_frozen_solo_mini_application(leaf, root, policy=policy)
        region = {**_region(0, owner, 32), "rootSha256": selected, "roles": roles,
            "nativeArchitectureSha256": root["config"]["native_architecture"]["sha256"],
            "stateGeneration": root["mutable_state"]["activeGeneration"],
            "generationManifestSha256": root["mutable_state"]["generationManifestSha256"]}
        selections.append((MiniConnectedSoloLift(region, images), raw, selected))
        engines[owner] = leaf
        original[owner] = (root, data)
    connected = baseline.parents[0]
    connected_arch = baseline.architecture["regions"][:2]
    source_desc = make_mini_connected_architecture(connected.brain_id, connected_arch)
    plan = plan_mini_connected_flatten("target-graph", (selections[0], (source_desc,
        (engines[connected.brain_id] / "brain.json").read_bytes(), connected.root_sha256), selections[1]))
    other = engines.pop("right-graph")
    for index, owner in ((0, "solo"), (3, "solo-b")):
        copytree(engines[owner], target / "mini-connected-sources" / mini_region_engine_path(index))
    scratch = target / ".mini-assembly-afterimage-fixture"
    scratch.mkdir()
    with _open_mini_connected_genesis_stores(target.parent, scratch / "application", policy) as stores:
        if group_exclusion:
            with pytest.raises(ValueError, match="grouped afterimage exclusions"):
                stage_nested_mini_saved_afterimages(stores.paged_working_memory, plan, engines, policy=policy)
            with closing(stores.paged_working_memory._connect()) as db:
                assert db.execute("SELECT 1 FROM sqlite_schema WHERE name='mini_connected_saved_afterimages'").fetchone() is None
            return
        proof = stage_nested_mini_saved_afterimages(stores.paged_working_memory, plan, engines, policy=policy)
        assert proof["owners"] == 2 and proof["rows"] == 4
        selected = save_application_state(target, stores, policy, None)
    verify_nested_mini_saved_afterimages(target, plan.architecture, selected["working"], proof, policy=policy)

    def select_root(engine, descriptor, receipts):
        bank = {"format": bank_format, "descriptorSha256": descriptor["sha256"],
            "path": "mini-connected-banks/" + "f" * 32 + ".safetensors", "sha256": "f" * 64, "bytes": 128}
        selection = _approved_parent(descriptor, bank, "f", extra={"applicationState": receipts, "selectedRegions": []})
        (engine / "mini-connected-sources" / "mini-connected-sources.json").write_text(json.dumps(descriptor))
        (engine / "brain.json").write_bytes(selection[1])
        return selection

    selected_target = select_root(target, plan.architecture, selected)
    with pytest.raises(ValueError, match="afterimage.*Root"):
        list(iter_mini_connected_saved_afterimages(target, "f" * 64, policy=policy))
    reopened = list(iter_mini_connected_saved_afterimages(target, selected_target[2], policy=policy))
    assert [(record["sourceBrainId"], record["regionIndex"], record["lifecycleCycle"], record["activityClock"]["elapsed"],
             record["item"]["id"], record["tensorBytes"]) for record in reopened] == [
        (owner, index, cycle, cycle * 11.0, str(i) * 32, original[owner][1][i - 1])
        for index, owner, cycle in ((0, "solo", 19), (3, "solo-b", 41)) for i in (1, 2)]
    for record in reopened:
        assert record["item"] == original[record["sourceBrainId"]][0]["memory_lifecycle"]["afterimageItems"][int(record["item"]["id"][0]) - 1]

    joined = tmp_path / "next-graph" / "engine"
    joined_scratch = joined / ".mini-assembly-afterimage-fixture"
    joined_scratch.mkdir(parents=True)
    other_regions = [{**region, "path": mini_region_engine_path(i)} for i, region in enumerate(baseline.architecture["regions"][2:])]
    other_desc = make_mini_connected_architecture("right-graph", other_regions)
    other_raw = (other / "brain.json").read_bytes()
    next_plan = plan_mini_connected_flatten("next-graph", ((other_desc, other_raw, sha256(other_raw).hexdigest()), selected_target))
    for index, owner in ((2, "solo"), (5, "solo-b")):
        copytree(engines[owner], joined / "mini-connected-sources" / mini_region_engine_path(index))
    nested_sources = {"target-graph": target, "right-graph": other}
    with _open_mini_connected_genesis_stores(joined.parent, joined_scratch / "application", policy) as stores:
        page_proof = adopt_nested_mini_cold_working(stores.paged_working_memory, next_plan, nested_sources, 8, policy=policy)
        assert page_proof["rows"] == 1 and page_proof["clockBound"] is True
        remapped = stage_nested_mini_saved_afterimages(stores.paged_working_memory, next_plan, nested_sources, policy=policy)
        assert remapped == proof
        selected_next = save_application_state(joined, stores, policy, None)
    verify_nested_mini_cold_working(joined, "next-graph", selected_next["working"], 152, 6, page_proof, policy=policy)
    next_root = select_root(joined, next_plan.architecture, selected_next)
    assert list(iter_mini_connected_saved_afterimages(joined, next_root[2], policy=policy)) == [
        {**record, "regionIndex": 2 + record["regionIndex"]} for record in reopened]

    with _open_application_stores(joined, joined_scratch / "fresh-attention", policy, selected_next) as stores:
        assert retire_mini_connected_saved_afterimages(stores.paged_working_memory) == 4
        assert retire_mini_connected_saved_afterimages(stores.paged_working_memory) == 0
        assert stores.paged_working_memory.count() == 1
        cleared = save_application_state(joined, stores, policy, None)
    cleared_root = select_root(joined, next_plan.architecture, cleared)
    assert list(iter_mini_connected_saved_afterimages(joined, cleared_root[2], policy=policy)) == []

    blob = target / "mini-connected-sources" / mini_region_engine_path(3) / original["solo-b"][0]["files"]["plasticity"]
    blob.write_bytes(blob.read_bytes()[:-4] + struct.pack("<f", 3.5))
    with pytest.raises(ValueError, match="afterimage.*checksum"):
        verify_nested_mini_saved_afterimages(target, plan.architecture, selected["working"], proof, policy=policy)


@pytest.mark.parametrize("with_solo_dialogue", [False, True, "owned-side"])
def test_mixed_application_keeps_solo_history_and_counts_beside_scoped_connected_jobs(tmp_path, with_solo_dialogue):
    from omni_core.mini_connected_conversation import adopt_nested_mini_connected_conversation
    from omni_core.mini_connected_merge_dialogue import adopt_nested_mini_dialogue
    from omni_core.mini_connected_merge_replay import stage_nested_mini_replay_queue
    from omni_core.mini_connected_merge_solo import read_quiet_solo_application
    from omni_core.mini_connected_merge_sources import MiniConnectedSoloLift, plan_mini_connected_flatten
    from tests.engine.test_mini_connected_inherited_replay_data import _selected_pending_parents
    from tests.engine.test_mini_connected_merge_banks import _region

    target, policy, _, sources, original_jobs = _selected_pending_parents(tmp_path)
    engine, solo, _, solo_replay = _quiet_book(tmp_path)
    tokens = [65, 66, 67] if with_solo_dialogue else []
    side_id = "sidechat-00000001-0002-0003-0004-000000000005"
    source_spans = [{"tokenCount": 2, "afterimageId": ""}, {"tokenCount": 1, "afterimageId": ""}] if with_solo_dialogue else []
    expected = source_spans
    if with_solo_dialogue == "owned-side":
        from omni_core.side_chat import finished_turn
        from omni_core.tokenizer import ByteTokenizer

        tokens = finished_turn(ByteTokenizer(), "original-turn", "retained", "yes")["tokens"]
        source_spans = [{"tokenCount": len(tokens), "afterimageId": f"side:{side_id}:original-turn", "retainUntilCapacity": True}]
        identity = "side:" + sha256((side_id + "\0original-turn").encode()).hexdigest()
        expected = [{**source_spans[0], "afterimageId": identity}]
    if with_solo_dialogue:
        activity = RecentTokenActivity(source_spans)
        solo["config"] = {"max_seq_len": 32}
        solo["recent_token_context"] = tokens
        solo["recent_token_activity"] = activity.metadata(tokens)
        solo["current_context"].update(tokenCount=len(tokens), tokenHash=token_hash(tokens),
            recentTokenCount=len(tokens), recentTokenHash=token_hash(tokens))
        prior = {"turnId": "completed-solo-turn", "inputSha256": "a" * 64, "humanMessageId": "history-preserved"}
        solo["accepted_chat_inputs"] = [prior]
        solo["completed_chat_turns"] = [dict(prior)]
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
        assert dialogue["tokens"] == len(tokens) and dialogue["inferenceCount"] == 7
        data, spans = destination.connection.execute("SELECT tokens,activity FROM mini_connected_controller_state").fetchone()
        assert data == struct.pack(f"<{len(tokens)}H", *tokens)
        assert json.loads(spans)["spans"] == expected
        assert (engine / "brain.json").read_bytes() == solo_raw
        proof = stage_nested_mini_replay_queue(destination, plan, inputs, 38, policy=policy)
        assert proof["trainingSteps"] == 38 and proof["pending"] == 2
        raw, = destination.connection.execute("SELECT payload FROM mini_connected_replay_queue").fetchone()
        queue = json.loads(raw)
        assert [job["inheritedReplay"]["sourceJobId"] for job in queue["pending"]] == [job["jobId"] for job in original_jobs]
        assert list(queue["inheritedReplay"]["streaks"]) == ["left-graph", "right-graph"]
    finally:
        destination.close()
