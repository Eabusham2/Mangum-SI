"""Sealed source-owned format-9 workspaces across a dormant remerge."""
from contextlib import closing
from hashlib import sha256
import json
import struct

import pytest
import torch

from omni_core.mini_connected_application_state import _open_mini_connected_genesis_stores, _open_application_stores, save_application_state
from omni_core.mini_connected_controller_state import _DDL, _json
from omni_core.mini_connected_layout import make_mini_connected_architecture, mini_region_engine_path
from omni_core.mini_connected_merge_dialogue import adopt_nested_mini_dialogue
from omni_core.mini_connected_merge_sources import plan_mini_connected_flatten
from omni_core.mini_connected_merge_working import adopt_nested_mini_cold_working
from omni_core.mini_connected_resident_working import MiniConnectedResidentWorkingBinding, write_mini_connected_resident_working
from omni_core.offload import MIB, ResourcePolicy
from omni_core.recent_token_activity import RecentTokenActivity, token_hash
from tests.engine.test_mini_connected_merge_banks import _approved_parent, _region


_STAMP = "2026-11-26T16:40:00Z"


def _select(engine, architecture, application):
    from omni_core.mini_connected_link_checkpoint import _FORMAT

    bank = {"format": _FORMAT, "descriptorSha256": architecture["sha256"], "path": "mini-connected-banks/" + "e" * 32 + ".safetensors",
        "sha256": "e" * 64, "bytes": 128}
    source = _approved_parent(architecture, bank, extra={"applicationState": application, "selectedRegions": []})
    stage = engine / "mini-connected-sources"
    stage.mkdir(exist_ok=True)
    (stage / "mini-connected-sources.json").write_text(json.dumps(architecture))
    (engine / "brain.json").write_bytes(source[1])
    return source


def _source(scratch, policy, owner, widths, elapsed, *, mode="resident", row_count=1):
    engine = scratch / owner / "engine"
    work = engine / ".mini-assembly-source"
    work.mkdir(parents=True)
    regions = []
    for index, width in enumerate(widths):
        leaf = f"{owner}-leaf-{index}"
        root = json.dumps({"brain_id": leaf, "config": {"max_seq_len": 16, "working_memory_slots": 3,
            "memory_resident_items": 4, "d_model": width, "idea_dim": width}}).encode()
        directory = engine / "mini-connected-sources" / mini_region_engine_path(index)
        directory.mkdir(parents=True)
        (directory / "brain.json").write_bytes(root)
        regions.append({**_region(index, leaf, width), "rootSha256": sha256(root).hexdigest()})
    descriptor = make_mini_connected_architecture(owner, regions)
    binding = MiniConnectedResidentWorkingBinding(tuple((row["sourceId"], row["stateGeneration"], row["dModel"]) for row in regions),
        capacity=4, attention_epoch=0, sensory_slots=0 if mode in ("zero-slots", "empty") else 2)
    vector = (-0.0, *(elapsed / 100 + i / 8 for i in range(1, sum(widths))))
    item = {"id": "f" * 32, "assemblyId": "mini-region-1/" + "c" * 24, "source": "live-audio" if len(vector) == 5 else "live-video",
        "salience": 0.75, "rehearsals": 3, "enteredAt": _STAMP, "lastActiveAt": _STAMP}
    clock = {"format": "omni-native-activity-clock", "version": 1, "elapsed": elapsed, "paused": True}
    with _open_mini_connected_genesis_stores(engine.parent, work / "application", policy) as stores:
        book = stores.conversation_ledger
        with book.connection as db:
            db.execute(_DDL)
            current = {"tokenCount": 0, "tokenHash": "", "sensorySlots": binding.sensory_slots, "updatedAt": _STAMP,
                "recentTokenCount": 0, "recentTokenHash": token_hash([])}
            db.execute("INSERT INTO mini_connected_controller_state VALUES(1,1,?,?,?,?,?,?)",
                (owner, 16, 4, b"", _json(RecentTokenActivity().metadata([])), _json(current)))
        if mode == "excluded":
            book.append("message", [{"id": "hidden-source", "role": "human", "content": "fixture", "created_at": _STAMP}])
            payload, = book.connection.execute("SELECT payload_sha256 FROM entries WHERE entry_key='message:hidden-source'").fetchone()
            with book.connection as db:
                db.execute("INSERT INTO unlearning_learning_exclusions VALUES(?,?,?,?,?,?)",
                    ("8" * 64, "message:hidden-source", payload, "9" * 64, 1, 1))
        if mode not in ("legacy-count", "empty", "excluded"):
            vectors = [torch.tensor(vector, dtype=torch.float32) + i / 100 for i in range(row_count)]
            vectors[0][0] = -0.0
            items = [item, *({**item, "id": f"{i:032x}"} for i in range(1, row_count))]
            write_mini_connected_resident_working(stores.paged_working_memory, binding, vectors,
                items, clock, legacy_slots_unproved=mode == "unbound-legacy")
        selected = save_application_state(engine, stores, policy, None)
    return engine, _select(engine, descriptor, selected), item, clock, struct.pack(f"<{len(vector)}f", *vector)


@pytest.fixture
def policy(tmp_path):
    return ResourcePolicy(tmp_path, shared_resource_owner_id="resident-fixture", shared_storage_pool_bytes=64 * MIB,
        hardware_tier="micro", execution_device="cpu", include_accelerator_memory=False)


@pytest.mark.parametrize("mode", ["resident", "zero-slots"])
def test_dormant_resident_archive_keeps_exact_vectors_clocks_and_region_scope_through_remerge(tmp_path, policy, mode, monkeypatch):
    from omni_core.mini_connected_merge_resident import (iter_mini_connected_resident_archive, nested_mini_resident_archive_proof,
        retire_mini_connected_resident_archive, stage_nested_mini_resident_archive, verify_nested_mini_resident_archive)

    left = _source(tmp_path, policy, "left-owner", [2, 3], 17.5, mode=mode)
    right = _source(tmp_path, policy, "right-owner", [3, 4], 51.25)

    def join(owner, sources):
        engine = tmp_path / owner / "engine"
        scratch = engine / ".mini-assembly-fixture"
        scratch.mkdir(parents=True)
        plan = plan_mini_connected_flatten(owner, tuple(source[1] for source in sources))
        inputs = {source[0].parent.name: source[0] for source in sources}
        caps = tuple((group.brain_id, 16) for group in plan.parents)
        proof, native = nested_mini_resident_archive_proof(plan, inputs, policy=policy)
        with _open_mini_connected_genesis_stores(engine.parent, scratch / "application", policy) as stores:
            assert stage_nested_mini_resident_archive(stores.paged_working_memory, plan, inputs, policy=policy) == (proof, native)
            adopt_nested_mini_cold_working(stores.paged_working_memory, plan, inputs, 20, policy=policy, resident_sources=native)
            assert adopt_nested_mini_dialogue(stores.conversation_ledger, plan, inputs, caps, policy=policy,
                resident_sources=native)["tokens"] == 0
            selected_state, = stores.conversation_ledger.connection.execute("SELECT current_context FROM mini_connected_controller_state").fetchone()
            assert json.loads(selected_state)["sensorySlots"] == 0  # Never secretly activate a source archive.
            stored = save_application_state(engine, stores, policy, None)
        verify_nested_mini_resident_archive(engine, plan.architecture, stored["working"], proof, policy=policy)
        selected = _select(engine, plan.architecture, stored)
        return engine, selected, scratch, stored

    if mode == "zero-slots":
        from omni_core.mini_connected_merge_solo import verify_frozen_solo_mini_application
        from omni_core.mini_connected_merge_sources import MiniConnectedSoloLift
        from tests.engine.test_mini_connected_merge_solo import _typed_solo_source

        engine, root, _, roles, _ = _typed_solo_source(tmp_path, "quiet")
        raw = (engine / "brain.json").read_bytes()
        stamp = sha256(raw).hexdigest()
        _, application = verify_frozen_solo_mini_application(engine, root, policy=policy)
        region = {**_region(0, "solo", 32), "rootSha256": stamp, "roles": roles}
        solo = (engine, (MiniConnectedSoloLift(region, application), raw, stamp))
        parents, right_indexes = (left, solo, right), (3, 4)
    else:
        parents, right_indexes = (left, right), (2, 3)
    originals = {file: sha256(file.read_bytes()).hexdigest() for parent in parents for file in parent[0].rglob("*") if file.is_file()}
    first = join("joined", parents)
    original_rows = list(iter_mini_connected_resident_archive(first[0], first[1][2], policy=policy))
    assert [(row["sourceGraphId"], row["sourceRootSha256"], row["targetRegions"], row["activityClock"], row["item"], row["tensorBytes"])
        for row in original_rows] == [(source[0].parent.name, source[1][2], indexes, source[3], source[2], source[4])
        for source, indexes in ((left, (0, 1)), (right, right_indexes))]
    earlier = _source(tmp_path, policy, "earlier", [2, 2], 8.0, mode="empty")
    from tests.engine.test_unlearning_fence import fence_for

    fences = tmp_path / "installation-source-fences"
    fences.mkdir()
    (fences / "left-owner.json").write_text(json.dumps(fence_for("left-owner")))
    with monkeypatch.context() as excluded:
        excluded.setenv("OMNI_UNLEARNING_SOURCE_FENCE_ROOT", str(fences))
        with pytest.raises(ValueError, match="source exclusions"):
            list(iter_mini_connected_resident_archive(first[0], first[1][2], policy=policy))
        with pytest.raises(ValueError, match="resident working exclusions"):
            join("excluded", (earlier, first))
    second = join("again", (earlier, first))
    assert list(iter_mini_connected_resident_archive(second[0], second[1][2], policy=policy)) == [
        {**row, "targetRegions": tuple(index + 2 for index in row["targetRegions"])} for row in original_rows]
    with _open_application_stores(second[0], second[2] / "retire", policy, second[3]) as stores:
        assert retire_mini_connected_resident_archive(stores.paged_working_memory) == 2
        retired = save_application_state(second[0], stores, policy, None)
    selected = _select(second[0], second[1][0], retired)
    assert list(iter_mini_connected_resident_archive(second[0], selected[2], policy=policy)) == []
    assert all(sha256(file.read_bytes()).hexdigest() == digest for file, digest in originals.items())


@pytest.mark.parametrize("mode", ["legacy-count", "unbound-legacy", "excluded"])
def test_dormant_working_archive_refuses_missing_legacy_bytes_or_group_exclusions(tmp_path, policy, mode):
    from omni_core.mini_connected_merge_resident import nested_mini_resident_archive_proof

    left = _source(tmp_path, policy, "left-owner", [2, 3], 17.5, mode=mode)
    right = _source(tmp_path, policy, "right-owner", [3, 4], 51.25)
    plan = plan_mini_connected_flatten("joined", (left[1], right[1]))
    with pytest.raises(ValueError, match="sensory|exclusions"):
        nested_mini_resident_archive_proof(plan, {"left-owner": left[0], "right-owner": right[0]}, policy=policy)


def test_complete_resident_source_rows_enter_the_real_selected_joined_working_bank(tmp_path, policy):
    from shutil import copytree
    from types import SimpleNamespace

    from omni_core.activity_clock import ActivityClock
    from omni_core.mini_connected_application_state import open_mini_connected_application_stores
    from omni_core.mini_connected_controller_state import restore_mini_connected_controller_state, write_mini_connected_controller_state
    from omni_core.mini_connected_merge_resident import (stage_nested_mini_resident_archive,
        stage_nested_mini_active_residents, verify_nested_mini_active_residents)
    from omni_core.mini_connected_merge_working import _working_image
    from omni_core.mini_connected_merge_sources import nested_original_region_engine
    from omni_core.mini_connected_resident_conditioning import scoped_resident_working_vector
    from omni_core.mini_connected_resident_working import read_mini_connected_resident_working, restore_mini_connected_resident_working
    from omni_core.tokenizer import ByteTokenizer

    left = _source(tmp_path, policy, "left-owner", [2, 3], 17.5)
    right = _source(tmp_path, policy, "right-owner", [3, 4], 51.25)
    plan = plan_mini_connected_flatten("joined", (left[1], right[1]))
    inputs = {"left-owner": left[0], "right-owner": right[0]}
    target = tmp_path / "joined" / "engine"
    scratch = target / ".mini-assembly-fixture"
    scratch.mkdir(parents=True)
    with _open_mini_connected_genesis_stores(target.parent, scratch / "active", policy) as stores:
        _, native = stage_nested_mini_resident_archive(stores.paged_working_memory, plan, inputs, policy=policy)
        stage_nested_mini_active_residents(stores.paged_working_memory, plan, inputs, native, policy=policy)
        assert adopt_nested_mini_dialogue(stores.conversation_ledger, plan, inputs, (("left-owner", 16), ("right-owner", 16)),
            policy=policy, resident_sources=native, activate_residents=True)["tokens"] == 0
        context, = stores.conversation_ledger.connection.execute("SELECT current_context FROM mini_connected_controller_state").fetchone()
        assert json.loads(context)["sensorySlots"] == 4
        selected = save_application_state(target, stores, policy, None)
    verify_nested_mini_active_residents(target, selected["working"], plan, inputs, native, policy=policy)
    binding = MiniConnectedResidentWorkingBinding(tuple((row["sourceId"], row["stateGeneration"], row["dModel"])
        for row in plan.architecture["regions"]), capacity=4, attention_epoch=0, sensory_slots=4)
    with _working_image(target, "joined", selected["working"], policy, None) as db:
        active = read_mini_connected_resident_working(db, binding, policy=policy, extent=selected["working"]["bytes"])
    assert [tensor.numpy().tobytes() for tensor in active.vectors] == [left[4] + bytes(28), bytes(20) + right[4]]
    assert [item["assemblyId"] for item in active.metadata] == ["mini-region-1/" + "c" * 24, "mini-region-3/" + "c" * 24]
    for index, source in enumerate((left, right)):
        item = active.metadata[index]
        assert item["connectedMiniWorkingScope"] == {"sourceGraphId": source[0].parent.name,
            "sourceRootSha256": source[1][2], "firstRegion": 2 * index, "regionCount": 2}
        assert {key: item[key] for key in ("enteredAt", "lastActiveAt", "salience", "rehearsals", "source")} == {
            key: source[2][key] for key in ("enteredAt", "lastActiveAt", "salience", "rehearsals", "source")}

    # Same controller restore that Load calls, with only decoder/lease doubles.
    root = json.loads(_select(target, plan.architecture, selected)[1])
    for entry in plan.regions:
        copytree(nested_original_region_engine(plan, inputs, entry), target / "mini-connected-sources" / entry.ancestor["path"])
    config = SimpleNamespace(idea_dim=12, max_seq_len=16, memory_resident_items=4, working_memory_slots=12, vocab_size=261)
    decoder = SimpleNamespace(config=config, regions=tuple(SimpleNamespace(
        identity=SimpleNamespace(parent_id=source, generation_sha256=stamp), config=SimpleNamespace(d_model=width))
        for source, stamp, width in binding.regions))
    with open_mini_connected_application_stores(target.parent, root, scratch / "reopen", policy) as stores:
        mount = SimpleNamespace(retiring=False, require_owner=lambda: None, application_stores=stores,
            checkpoint=SimpleNamespace(decoder=decoder, selected_root=root))
        owner_clock = ActivityClock(0, paused=True)
        controller = SimpleNamespace(_mini_connected_mount=mount, decoder=decoder, config=config, resource_policy=policy,
            brain_id="joined", conversation=stores.conversation_ledger, paged_working_memory=stores.paged_working_memory,
            tokenizer=ByteTokenizer(), counters={"inference_count": 0}, _attention_epoch=lambda: 0,
            _owned_activity_clock=lambda: owner_clock, working_memory=[], workspace_items=[])
        mount.request = SimpleNamespace(worker=SimpleNamespace(brains={"joined": controller}))
        assert restore_mini_connected_controller_state(controller, stores)
        restore_mini_connected_resident_working(controller, stores)
        assert controller.current_context["sensorySlots"] == 4 and controller.workspace_items == active.metadata
        assert controller._mini_connected_working_origin_ids == ("left-owner", "left-owner-leaf-0", "left-owner-leaf-1",
            "right-owner", "right-owner-leaf-0", "right-owner-leaf-1")
        expected = torch.tensor([struct.unpack("<5f", left[4]) + struct.unpack("<7f", right[4])], dtype=torch.float32).tanh()
        assert torch.equal(scoped_resident_working_vector(controller.working_memory, controller.workspace_items, (2, 3, 3, 4)), expected)

        # One subsequent local neural cue legitimately overlaps both retained scopes.
        controller.working_memory.append(torch.linspace(-0.6, 0.6, 12))
        controller.workspace_items.append({**left[2], "id": "e" * 32, "assemblyId": "mini-region-3/" + "a" * 24})
        controller.current_context["sensorySlots"] = 5
        before_remerge = scoped_resident_working_vector(controller.working_memory, controller.workspace_items, (2, 3, 3, 4))
        write_mini_connected_controller_state(controller, stores)
        later = save_application_state(target, stores, policy, None)
    later_root = _select(target, plan.architecture, later)
    ahead = _source(tmp_path, policy, "ahead", [2, 2], 8.0)
    next_plan = plan_mini_connected_flatten("again-active", (ahead[1], later_root))
    next_inputs = {"ahead": ahead[0], "joined": target}
    final_engine = tmp_path / "again-active" / "engine"
    final_scratch = final_engine / ".mini-assembly-fixture"
    final_scratch.mkdir(parents=True)
    with _open_mini_connected_genesis_stores(final_engine.parent, final_scratch / "application", policy) as stores:
        _, native = stage_nested_mini_resident_archive(stores.paged_working_memory, next_plan, next_inputs, policy=policy)
        stage_nested_mini_active_residents(stores.paged_working_memory, next_plan, next_inputs, native, policy=policy)
        after = save_application_state(final_engine, stores, policy, None)
    verify_nested_mini_active_residents(final_engine, after["working"], next_plan, next_inputs, native, policy=policy)
    remerged_binding = MiniConnectedResidentWorkingBinding(tuple((row["sourceId"], row["stateGeneration"], row["dModel"])
        for row in next_plan.architecture["regions"]), capacity=4, attention_epoch=0, sensory_slots=7)
    with _working_image(final_engine, "again-active", after["working"], policy, None) as db:
        remerged = read_mini_connected_resident_working(db, remerged_binding, policy=policy, extent=after["working"]["bytes"])
    assert len(remerged.vectors) == 4
    after_remerge = scoped_resident_working_vector(remerged.vectors, remerged.metadata, (2, 2, 2, 3, 3, 4))
    assert torch.equal(after_remerge[:, 4:], before_remerge)
    assert torch.equal(after_remerge[:, :4], torch.tensor([struct.unpack("<4f", ahead[4])]).tanh())


def test_merged_active_resident_refuses_over_capacity_instead_of_dropping_rows(tmp_path, policy):
    from omni_core.mini_connected_merge_resident import stage_nested_mini_active_residents, stage_nested_mini_resident_archive

    left = _source(tmp_path, policy, "left-owner", [2, 3], 17.5, row_count=3)
    right = _source(tmp_path, policy, "right-owner", [3, 4], 51.25, row_count=2)
    target = tmp_path / "joined" / "engine"
    scratch = target / ".mini-assembly-fixture"
    scratch.mkdir(parents=True)
    plan = plan_mini_connected_flatten("joined", (left[1], right[1]))
    inputs = {"left-owner": left[0], "right-owner": right[0]}
    with _open_mini_connected_genesis_stores(target.parent, scratch / "active", policy) as stores:
        _, native = stage_nested_mini_resident_archive(stores.paged_working_memory, plan, inputs, policy=policy)
        with pytest.raises(ValueError, match="resident capacity; no rows were dropped"):
            stage_nested_mini_active_residents(stores.paged_working_memory, plan, inputs, native, policy=policy)
        with closing(stores.paged_working_memory._connect()) as db:
            assert db.execute("SELECT name FROM sqlite_schema WHERE name='mini_connected_resident_working'").fetchone() is None
        assert not (target / "brain.json").exists()
