from hashlib import sha256
import json
import struct

import pytest
from safetensors.torch import save_file
import torch

from omni_core.offload import MIB, ResourcePolicy


_OWNER = "original-solo"
_STAMP = "2026-11-28T03:11:07Z"
_ROWS = [[-0.0, 2.5, -3.25], [1.5, -0.25, 8.0]]
_NAME = "state.working_memory"


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def _blob(blobs, tensors, role, owner):
    data = blobs / f"{role}-fixture.safetensors"
    save_file(tensors, data, metadata={"format": "omni-mutable-state-blob", "role": role, "brain_id": owner})
    stamp = sha256(data.read_bytes()).hexdigest()
    blob = blobs / (stamp + ".safetensors")
    data.rename(blob)
    return {"path": "blobs/" + blob.name, "sha256": stamp, "bytes": blob.stat().st_size, "tensorCount": len(tensors)}


def _freeze(tmp_path, *, change=None, tensor=None, checkpoint=None, owner=_OWNER):
    engine = tmp_path / owner / "engine"
    blobs = engine / "state" / "blobs"
    blobs.mkdir(parents=True)
    quiet, config, replay = checkpoint if checkpoint is not None else ({}, {
        "working_memory_slots": 4, "memory_resident_items": 2, "d_model": 3, "idea_dim": 3, "origin_kind": "ground-up",
        "native_architecture": {"formatVersion": 8, "architectureChoice": "mini", "sha256": "a" * 64}}, {"count": 0})
    width = config["d_model"]
    tensors = {"state.liquid": torch.ones(width)}
    if tensor is not False:
        tensors[_NAME] = torch.tensor([row + [0.] * (width - 3) for row in _ROWS], dtype=torch.float32) if tensor is None else tensor
    role = _blob(blobs, tensors, "plasticity", owner)
    # The application receipt authenticates these roles but the fixture does
    # not construct the unrelated native core or optimizer.
    roles = {"plasticity": role, "core": _blob(blobs, {"fixture": torch.ones(1)}, "core", owner),
        "optimizer": _blob(blobs, {}, "optimizer", owner)}
    native = config["native_architecture"]["sha256"]
    manifest = {"format": "omni-mutable-state", "formatVersion": 1, "brainId": owner, "createdAt": 1795835467,
        "roles": roles,
        "activationState": sorted(tensors), "metadata": {"miniApplicationFormat": "omni-mini-application-checkpoint-1",
            "nativeArchitectureSha256": native, "trainingSteps": quiet.get("counters", {}).get("training_steps", 0),
            "runtimeContextTokens": config.get("max_seq_len", 16), "parameterChecksum": "f" * 64},
        "optimizerStructure": {}, "replay": replay, "safeTensorOnly": True, "transactional": True}
    generation = sha256(_canonical(manifest)).hexdigest()
    manifest_file = f"generations/{generation}/manifest.json"
    manifest_path = engine / "state" / manifest_file
    manifest_path.parent.mkdir(parents=True)
    manifest_data = _canonical({**manifest, "contentSha256": generation})
    manifest_path.write_bytes(manifest_data)
    root = {**quiet, "brain_id": owner, "format": "omni-cortex-engine", "release_format": "stable-1.0", "config": config,
        "mutable_state": {"format": "omni-mutable-state", "formatVersion": 1, "activeGeneration": generation,
            "contentSha256": generation, "generationManifest": manifest_file, "generationManifestSha256": sha256(manifest_data).hexdigest(),
            "replayCount": replay["count"]},
        "files": {"core": "state/" + roles["core"]["path"], "substrate": "state/" + roles["core"]["path"],
            "plasticity": "state/" + role["path"]},
        "mini_application_checkpoint": {"format": "omni-mini-application-checkpoint-1", "coreSha256": roles["core"]["sha256"],
            "generationSha256": generation, "nativeArchitectureSha256": native},
        "workspace_items": [{"id": item_id, "assemblyId": assembly, "source": source, "salience": 0.375,
            "rehearsals": 2, "enteredAt": _STAMP, "lastActiveAt": _STAMP} for item_id, assembly, source in (
                ("c" * 32, "", "chat"), ("e" * 32, "f" * 24, "live-audio"))],
        "activity_clock": {"format": "omni-native-activity-clock", "version": 1, "elapsed": 39.125, "paused": True},
        "fresh_attention_boundary": {"format": "omni-fresh-attention-boundary", "formatVersion": 1, "epoch": 5},
        "current_context": {"sensorySlots": 3, "freshAttentionEpoch": 5, "tokenCount": 0, "tokenHash": "", "updatedAt": _STAMP},
        "accepted_chat_inputs": [], "completed_chat_turns": [], "pending_chat_slow_learning": [], "ingestion_checkpoints": {}}
    if change:
        change(root)
    root_data = _canonical(root)
    (engine / "brain.json").write_bytes(root_data)
    policy = ResourcePolicy(tmp_path, shared_resource_owner_id="solo-resident-fixture", shared_storage_pool_bytes=64 * MIB,
        hardware_tier="micro", execution_device="cpu", include_accelerator_memory=False)
    return engine, root, role, policy, sha256(root_data).hexdigest()


def _frozen_application(tmp_path, owner, *, index=0, active=True):
    from dataclasses import replace

    from omni_core.config import OmniConfig
    from omni_core.mini_connected_merge_solo import verify_frozen_solo_mini_application
    from tests.engine.test_mini_connected_merge_banks import _region
    from tests.engine.test_mini_connected_merge_solo import _quiet_book
    from tests.engine.test_mini_descriptor_boundary import descriptor

    _, quiet, _, replay = _quiet_book(tmp_path, owner=owner)
    layout = descriptor()
    config = replace(OmniConfig.micro(), device="cpu", native_architecture=layout, memory_resident_items=2)

    def empty(root):
        root["workspace_items"] = []
        root["current_context"]["sensorySlots"] = 0

    engine, root, _, policy, stamp = _freeze(tmp_path, checkpoint=(quiet, config.to_dict(), replay), owner=owner,
        tensor=None if active else False, change=None if active else empty)
    generation, app = verify_frozen_solo_mini_application(engine, root, policy=policy)
    region = {**_region(index, owner, 32), "rootSha256": stamp, "nativeArchitectureSha256": layout["sha256"],
        "stateGeneration": generation["contentSha256"], "generationManifestSha256": root["mutable_state"]["generationManifestSha256"],
        "vsaDimensions": 64, "roles": generation["roles"]}
    return engine, root, policy, region, app


def test_solo_resident_custody_reads_exact_f32_positions_and_clock_without_attributing_slots(tmp_path):
    from omni_core.mini_connected_solo_resident import read_mini_solo_resident_working

    engine, root, role, policy, stamp = _freeze(tmp_path)
    with read_mini_solo_resident_working(engine, root, role, policy=policy, expected_root_sha256=stamp) as state:
        assert state is not None
        assert [row.numpy().tobytes() for row in state.vectors] == [struct.pack("<3f", *row) for row in _ROWS]
        assert [row["id"] for row in state.metadata] == ["c" * 32, "e" * 32]
        assert [row["assemblyId"] for row in state.metadata] == ["", "f" * 24]
        assert [row["source"] for row in state.metadata] == ["chat", "live-audio"]
        assert state.region == (_OWNER, root["mutable_state"]["activeGeneration"], 3)
        assert state.activity_clock == {"format": "omni-native-activity-clock", "version": 1, "elapsed": 39.125, "paused": True}
        assert (state.region_width, state.capacity, state.attention_epoch, state.sensory_slots) == (3, 2, 5, 3)


@pytest.mark.parametrize(("field", "value", "pattern"), [
    ("pending_chat_slow_learning", [{"job": "next"}], "pending"),
    ("ingestion_checkpoints", {"job": {}}, "pending"),
    ("native_execution", {"status": "paused"}, "execution"),
    ("accepted_chat_inputs", [{"turnId": "unfinished"}], "unfinished"),
    ("activity_clock", None, "activity clock"),
    ("workspace_items", [], "metadata|rows"),
])
def test_solo_resident_rejects_state_that_cannot_be_represented(tmp_path, field, value, pattern):
    from omni_core.mini_connected_solo_resident import read_mini_solo_resident_working

    engine, root, role, policy, stamp = _freeze(tmp_path, change=lambda root: root.update({field: value}))
    with pytest.raises(ValueError, match=pattern):
        with read_mini_solo_resident_working(engine, root, role, policy=policy, expected_root_sha256=stamp):
            pytest.fail("unrepresentable solo state was admitted")


@pytest.mark.parametrize("tensor", [False, torch.ones((2, 4)), torch.ones((2, 3), dtype=torch.float16),
    torch.full((2, 3), float("nan"))])
def test_solo_resident_rejects_absent_or_nonrepresentable_native_bytes(tmp_path, tensor):
    from omni_core.mini_connected_solo_resident import read_mini_solo_resident_working

    engine, root, role, policy, stamp = _freeze(tmp_path, tensor=tensor)
    with pytest.raises(ValueError, match="native F32|nonfinite"):
        with read_mini_solo_resident_working(engine, root, role, policy=policy, expected_root_sha256=stamp):
            pytest.fail("unproved solo bytes were admitted")


@pytest.mark.parametrize("slots", [0, 1])
def test_solo_resident_never_materializes_a_bank_from_a_sensory_counter(tmp_path, slots):
    from omni_core.mini_connected_solo_resident import read_mini_solo_resident_working

    def no_rows(root):
        root["workspace_items"] = []
        root["current_context"]["sensorySlots"] = slots

    engine, root, role, policy, stamp = _freeze(tmp_path, change=no_rows, tensor=False)
    if slots:
        with pytest.raises(ValueError, match="sensory"):
            with read_mini_solo_resident_working(engine, root, role, policy=policy, expected_root_sha256=stamp):
                pytest.fail("a sensory counter was admitted without resident bytes")
    else:
        with read_mini_solo_resident_working(engine, root, role, policy=policy, expected_root_sha256=stamp) as state:
            assert state is None


def test_solo_resident_requires_the_original_plasticity_bytes(tmp_path):
    from omni_core.mini_connected_solo_resident import read_mini_solo_resident_working

    engine, root, role, policy, stamp = _freeze(tmp_path)
    blob = engine / "state" / role["path"]
    saved = blob.read_bytes()
    blob.write_bytes(saved[:-4] + struct.pack("<f", 7.0))
    with pytest.raises(ValueError, match="plasticity checksum"):
        with read_mini_solo_resident_working(engine, root, role, policy=policy, expected_root_sha256=stamp):
            pytest.fail("changed bytes reached Merge")


def test_solo_resident_refuses_an_active_execution_marker(tmp_path):
    from omni_core.mini_connected_solo_resident import read_mini_solo_resident_working

    engine, root, role, policy, stamp = _freeze(tmp_path)
    active = engine / ".execution" / "active.json"
    active.parent.mkdir()
    active.write_text("{}")
    with pytest.raises(ValueError, match="execution owner"):
        with read_mini_solo_resident_working(engine, root, role, policy=policy, expected_root_sha256=stamp):
            pytest.fail("a saved bank acquired live execution ownership")


def test_solo_resident_checks_retirement_before_and_after_reading(tmp_path, monkeypatch):
    from omni_core.mini_connected_solo_resident import read_mini_solo_resident_working

    engine, root, role, policy, stamp = _freeze(tmp_path)
    policy_dir = tmp_path / "trusted-exclusions"
    policy_dir.mkdir()
    monkeypatch.setenv("OMNI_UNLEARNING_SOURCE_FENCE_ROOT", str(policy_dir))
    selection = {"brainId": _OWNER, "revision": 1, "unknownReplayState": "none", "cutoffs": {}, "selected": [
        {"store": "native-message", "id": "x", "logicalId": "message:x", "sha256": "c" * 64, "suppress": True}]}
    marker = {**selection, "format": "omni-unlearning-source-fence", "version": 1, "statusRevision": 1,
        "operationId": "retire-source", "state": "complete", "chatConsent": "accepted", "hostClean": True, "nativeClean": True,
        "createdAt": _STAMP, "updatedAt": _STAMP, "selectionSha256": sha256(_canonical(selection)).hexdigest()}
    with pytest.raises(ValueError, match="unlearning exclusions"):
        with read_mini_solo_resident_working(engine, root, role, policy=policy, expected_root_sha256=stamp) as state:
            assert len(state.vectors) == 2
            (policy_dir / f"{_OWNER}.json").write_bytes(_canonical(marker))
    with pytest.raises(ValueError, match="unlearning exclusions"):
        with read_mini_solo_resident_working(engine, root, role, policy=policy, expected_root_sha256=stamp):
            pytest.fail("the retired source reached Merge")


def test_selected_mixed_merge_preserves_the_real_solo_resident_rows(tmp_path):
    from omni_core.mini_connected_application_state import _open_mini_connected_genesis_stores, save_application_state
    from omni_core.mini_connected_merge_dialogue import adopt_nested_mini_dialogue, nested_mini_dialogue_capacities
    from omni_core.mini_connected_merge_resident import (iter_mini_connected_resident_archive, nested_mini_resident_archive_proof,
        stage_nested_mini_active_residents, stage_nested_mini_resident_archive, verify_nested_mini_active_residents,
        verify_nested_mini_resident_archive)
    from omni_core.mini_connected_merge_sources import MiniConnectedSoloLift, plan_mini_connected_flatten
    from omni_core.mini_connected_merge_working import _working_image
    from omni_core.mini_connected_resident_working import MiniConnectedResidentWorkingBinding, read_mini_connected_resident_working
    from tests.engine.test_mini_connected_merge_resident import _select, _source

    solo, root, policy, region, app = _frozen_application(tmp_path, _OWNER)
    stamp = region["rootSha256"]
    neighbor = _source(tmp_path, policy, "connected-parent", [2, 3], 17.5)
    plan = plan_mini_connected_flatten("mixed-active", (neighbor[1],
        (MiniConnectedSoloLift(region, app), (solo / "brain.json").read_bytes(), stamp)))
    parents = {"connected-parent": neighbor[0], _OWNER: solo}
    original = {file: file.read_bytes() for file in solo.rglob("*") if file.is_file()}
    proof, native = nested_mini_resident_archive_proof(plan, parents, policy=policy)
    assert (proof["owners"], proof["rows"]) == (2, 3)
    assert native[_OWNER] == (stamp, app["working"]["sha256"], 3, 2)

    target = tmp_path / "mixed-active" / "engine"
    scratch = target / ".mini-assembly-fixture"
    scratch.mkdir(parents=True)
    with _open_mini_connected_genesis_stores(target.parent, scratch / "active", policy) as stores:
        assert stage_nested_mini_resident_archive(stores.paged_working_memory, plan, parents, policy=policy) == (proof, native)
        stage_nested_mini_active_residents(stores.paged_working_memory, plan, parents, native, policy=policy)
        capacities = nested_mini_dialogue_capacities(plan, parents, policy=policy)
        adopt_nested_mini_dialogue(stores.conversation_ledger, plan, parents, capacities,
            policy=policy, resident_sources=native, activate_residents=True)
        row, = stores.conversation_ledger.connection.execute("SELECT current_context FROM mini_connected_controller_state").fetchone()
        assert json.loads(row)["sensorySlots"] == 5
        selected = save_application_state(target, stores, policy, None)

    verify_nested_mini_resident_archive(target, plan.architecture, selected["working"], proof, policy=policy)
    verify_nested_mini_active_residents(target, selected["working"], plan, parents, native, policy=policy)
    binding = MiniConnectedResidentWorkingBinding(tuple((row["sourceId"], row["stateGeneration"], row["dModel"])
        for row in plan.architecture["regions"]), capacity=4, attention_epoch=0, sensory_slots=5)
    with _working_image(target, "mixed-active", selected["working"], policy, None) as db:
        active = read_mini_connected_resident_working(db, binding, policy=policy, extent=selected["working"]["bytes"])
    local = [struct.pack("<3f", *row) + bytes(116) for row in _ROWS]
    assert [vector.numpy().tobytes() for vector in active.vectors] == [neighbor[4] + bytes(128),
        bytes(20) + local[0], bytes(20) + local[1]]
    assert [item["assemblyId"] for item in active.metadata[1:]] == ["", "mini-region-2/" + "f" * 24]
    assert all(item["connectedMiniWorkingScope"] == {"sourceGraphId": _OWNER, "sourceRootSha256": stamp,
        "firstRegion": 2, "regionCount": 1} for item in active.metadata[1:])

    _, _, target_stamp = _select(target, plan.architecture, selected)
    archived = [row for row in iter_mini_connected_resident_archive(target, target_stamp, policy=policy) if row["sourceGraphId"] == _OWNER]
    assert [(row["targetRegions"], row["attentionEpoch"], row["sensorySlots"], row["activityClock"], row["item"], row["tensorBytes"])
        for row in archived] == [((2,), 5, 3, root["activity_clock"], item, raw) for item, raw in zip(root["workspace_items"], local, strict=True)]
    assert all(file.read_bytes() == content for file, content in original.items())


def test_first_birth_from_solo_leaves_reopens_the_selected_active_residents(tmp_path):
    from types import SimpleNamespace

    from omni_core.activity_clock import ActivityClock
    from omni_core.mini_connected_application_state import (_open_mini_connected_genesis_stores,
        open_mini_connected_application_stores, save_application_state)
    from omni_core.mini_connected_controller_state import restore_mini_connected_controller_state
    from omni_core.mini_connected_layout import make_mini_connected_architecture
    from omni_core.mini_connected_merge_resident import verify_nested_mini_active_residents, verify_nested_mini_resident_archive
    from omni_core.mini_connected_merge_solo import stage_initial_mini_cold_state
    from omni_core.mini_connected_resident_working import restore_mini_connected_resident_working
    from omni_core.tokenizer import ByteTokenizer
    from tests.engine.test_mini_connected_merge_resident import _select

    storage = tmp_path / "first-birth"
    frozen = storage / "merge" / "parents"
    target = storage / "engine"
    scratch = target / ".mini-assembly-fixture"
    scratch.mkdir(parents=True)
    left, source_root, policy, left_region, _ = _frozen_application(frozen, _OWNER)
    right, _, _, right_region, _ = _frozen_application(frozen, "plain-solo", index=1, active=False)
    descriptor = make_mini_connected_architecture("first-birth", [left_region, right_region])
    parents = {_OWNER: left, "plain-solo": right}

    with _open_mini_connected_genesis_stores(storage, scratch / "active", policy) as stores:
        proof = stage_initial_mini_cold_state(stores, descriptor, parents, policy=policy)["resident"]
        context, = stores.conversation_ledger.connection.execute("SELECT current_context FROM mini_connected_controller_state").fetchone()
        assert json.loads(context)["sensorySlots"] == 3
        selected = save_application_state(target, stores, policy, None)
    assert (proof["archive"]["owners"], proof["archive"]["rows"]) == (1, 2)
    verify_nested_mini_resident_archive(target, descriptor, selected["working"], proof["archive"], policy=policy)
    verify_nested_mini_active_residents(target, selected["working"], proof["plan"], parents, proof["sources"], policy=policy)

    selected_root = json.loads(_select(target, descriptor, selected)[1])
    config = SimpleNamespace(idea_dim=64, max_seq_len=256, memory_resident_items=2, working_memory_slots=256,
        vocab_size=ByteTokenizer.vocab_size)
    decoder = SimpleNamespace(config=config, regions=tuple(SimpleNamespace(config=SimpleNamespace(d_model=32),
        identity=SimpleNamespace(parent_id=region["sourceId"], generation_sha256=region["stateGeneration"]))
        for region in (left_region, right_region)))
    with open_mini_connected_application_stores(storage, selected_root, scratch / "reopen", policy) as stores:
        mount = SimpleNamespace(retiring=False, require_owner=lambda: None, application_stores=stores,
            checkpoint=SimpleNamespace(decoder=decoder, selected_root=selected_root))
        owner_clock = ActivityClock(0, paused=True)
        controller = SimpleNamespace(_mini_connected_mount=mount, decoder=decoder, config=config, resource_policy=policy,
            brain_id="first-birth", conversation=stores.conversation_ledger, paged_working_memory=stores.paged_working_memory,
            tokenizer=ByteTokenizer(), counters={"inference_count": 0}, _attention_epoch=lambda: 0,
            _owned_activity_clock=lambda: owner_clock, working_memory=[], workspace_items=[])
        assert restore_mini_connected_controller_state(controller, stores)
        restore_mini_connected_resident_working(controller, stores)
        assert controller.current_context["sensorySlots"] == 3
        assert [row.numpy().tobytes() for row in controller.working_memory] == [struct.pack("<3f", *row) + bytes(244) for row in _ROWS]
        assert [item["id"] for item in controller.workspace_items] == [item["id"] for item in source_root["workspace_items"]]
        assert [item["assemblyId"] for item in controller.workspace_items] == ["", "mini-region-0/" + "f" * 24]
        assert [item["connectedMiniWorkingScope"] for item in controller.workspace_items] == [{"sourceGraphId": _OWNER,
            "sourceRootSha256": left_region["rootSha256"], "firstRegion": 0, "regionCount": 1}] * 2
