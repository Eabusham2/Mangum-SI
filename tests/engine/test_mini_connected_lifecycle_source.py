"""Read selected standalone Mini lifecycle data without constructing a model."""
from contextlib import closing
from dataclasses import replace
from hashlib import sha256
import json
import sqlite3
import struct

import pytest
from safetensors.torch import save_file
import torch

from omni_core.config import OmniConfig
from omni_core.memory_lifecycle import OrganicMemoryLifecycle
from omni_core.mini_adaptive_application import mini_born_plan
from omni_core.recent_token_activity import RecentTokenActivity, token_hash
from tests.engine.test_mini_connected_merge_solo import _quiet_book
from tests.engine.test_mini_connected_solo_resident import _blob, _canonical
from tests.engine.test_mini_descriptor_boundary import descriptor


_BLANK = "2026-11-27T15:00:00Z"
_LATER = "2026-11-27T15:00:16Z"
_ROW = (-0.0, 0.625, -1.375, *([0.125] * 29))
_ASSEMBLY = "b" * 24
_EPISODE = "c" * 32
_NAME = "memory_lifecycle.afterimage_vectors"


def frozen_lifecycle_source(tmp_path, *, owner="source-mini", variant="valid", cycle=21):
    """A real sealed selected MSS lifecycle fixture, with no packed model allocation."""
    engine, root, policy, replay = _quiet_book(tmp_path, owner=owner)
    native = descriptor()
    config = replace(OmniConfig.micro(), device="cpu", native_architecture=native)
    signals = {key: 0.25 for key in ("activation", "recurrence", "reuse", "salience", "stability", "interference", "decayPressure")}
    item = {"id": _EPISODE, "assemblyId": _ASSEMBLY, "source": "chat", "strength": 0.625,
        "salience": 0.75, "novelty": 0.375, "predictionError": 0.125, "rehearsals": 3, "signals": signals,
        "retentionScore": 0.5, "activityScore": 0.25, "plasticityScore": 0.625, "reinforcementDrive": 0.125,
        "unfinishedScore": 0.75, "unfinished": True, "introducedCycle": cycle - 10, "lastActiveCycle": cycle - 4,
        "lastRescoredCycle": cycle, "lastSettledCycle": cycle, "ageCycles": 10, "inactiveCycles": 4}
    focus = {"assemblyId": _ASSEMBLY, "activation": 0.625, "currentlyFiring": True}
    lifecycle = OrganicMemoryLifecycle(cycle=cycle, afterimage_items=[item], active_focus=[focus],
        settled_experiences=cycle - 1, settled_rest_cycles=1, expired_afterimages=3, reinforcement_events=2,
        last_settled_at=_LATER, last_source="rest")
    tokens = [259, 81, 260, 82, 2]
    span = {"afterimageId": _EPISODE, "tokenCount": len(tokens)}
    if variant == "retired-span":
        span["afterimageId"] = "d" * 32
    elif variant == "future-cycle":
        item["lastActiveCycle"] = cycle + 1
    elif variant == "foreign-focus":
        focus["assemblyId"] = "d" * 24
    elif variant == "future-settle":
        lifecycle.last_settled_at = "2026-11-27T15:02:16Z"
    elif variant == "paused":
        root["native_execution"] = {"status": "paused"}

    root.update(config=config.to_dict(), memory_lifecycle=lifecycle.metadata(), recent_token_context=tokens,
        recent_token_activity=RecentTokenActivity([span]).metadata(tokens), activity_clock={
            "format": "omni-native-activity-clock", "version": 1, "elapsed": 47.25, "paused": False})
    root["current_context"].update(tokenCount=len(tokens), tokenHash=token_hash(tokens),
        recentTokenCount=len(tokens), recentTokenHash=token_hash(tokens), updatedAt=_LATER)

    blobs = engine / "state" / "blobs"
    blobs.mkdir(parents=True)
    tensor = torch.tensor([_ROW], dtype=torch.float16 if variant == "wrong-dtype" else torch.float32)
    if variant == "nonfinite":
        tensor[0, 7] = float("nan")
    afterimages = {} if variant == "missing-vector" else {_NAME: tensor}
    plastic = _blob(blobs, {"state.liquid": torch.zeros(1, 32), **afterimages}, "plasticity", owner)
    topology = _canonical({"format": "omni-mini-memory-topology-1", "dimensions": 64,
        "assemblyAliases": [_ASSEMBLY], "assemblies": [{"id": _ASSEMBLY, "assembly_neuron_id": _ASSEMBLY}],
        "neurons": [{"id": _ASSEMBLY, "neuron_id": _ASSEMBLY, "region": "assembly"}]})
    core_source = blobs / "native-core.safetensors"
    save_file({"memory_topology": torch.frombuffer(bytearray(topology), dtype=torch.uint8)}, core_source, metadata={
        "format": "omni-mini-native-host-1", "plan": mini_born_plan(config).record_sha256, "owners": "{}",
        "controls": json.dumps({"memory_topology": sha256(topology).hexdigest()})})
    core_digest = sha256(core_source.read_bytes()).hexdigest()
    name = f"{core_digest}.safetensors"
    core_source.rename(blobs / name)
    core = {"path": "blobs/" + name, "bytes": (blobs / name).stat().st_size, "sha256": core_digest, "tensorCount": 1}
    manifest = {"format": "omni-mutable-state", "formatVersion": 1, "brainId": owner, "createdAt": 1795835467,
        "roles": {"core": core, "plasticity": plastic, "optimizer": _blob(blobs, {}, "optimizer", owner)},
        "activationState": ["state.liquid"], "metadata": {"miniApplicationFormat": "omni-mini-application-checkpoint-1",
            "nativeArchitectureSha256": native["sha256"], "trainingSteps": 23,
            "runtimeContextTokens": config.max_seq_len, "parameterChecksum": "f" * 64},
        "optimizerStructure": {}, "replay": replay, "safeTensorOnly": True, "transactional": True}
    generation = sha256(_canonical(manifest)).hexdigest()
    relative = f"generations/{generation}/manifest.json"
    generation_path = engine / "state" / relative
    generation_path.parent.mkdir(parents=True)
    data = _canonical({**manifest, "contentSha256": generation})
    generation_path.write_bytes(data)
    pointer = {"format": "omni-mutable-state", "formatVersion": 1, "activeGeneration": generation,
        "contentSha256": generation, "generationManifest": relative, "generationManifestSha256": sha256(data).hexdigest(),
        "replayCount": replay["count"]}
    (engine / "state" / "manifest.json").write_bytes(_canonical(pointer))
    root.update(mutable_state=pointer, files={"core": "state/" + core["path"], "substrate": "state/" + core["path"],
        "plasticity": "state/" + plastic["path"]}, mini_application_checkpoint={"format": "omni-mini-application-checkpoint-1",
        "coreSha256": core_digest, "generationSha256": generation, "nativeArchitectureSha256": native["sha256"]})
    raw = _canonical(root)
    (engine / "brain.json").write_bytes(raw)
    if variant == "tampered-blob":
        path = engine / "state" / plastic["path"]
        blob = path.read_bytes()
        path.write_bytes(blob[:-1] + bytes([blob[-1] ^ 1]))
    elif variant == "excluded":
        with closing(sqlite3.connect(engine / "conversation.sqlite3")) as db, db:
            payload, = db.execute("SELECT payload_sha256 FROM entries WHERE entry_key='message:history-preserved'").fetchone()
            db.execute("INSERT INTO unlearning_learning_exclusions VALUES(?,?,?,?,?,?)",
                ("7" * 64, "message:history-preserved", payload, "8" * 64, 1, 1))
    return engine, root, policy, sha256(raw).hexdigest()


def test_selected_f8_lifecycle_reads_stock_clock_focus_link_and_exact_vector_bits(tmp_path):
    from omni_core.mini_connected_lifecycle_source import read_mini_connected_lifecycle_source

    engine, root, policy, stamp = frozen_lifecycle_source(tmp_path)
    originals = {path: path.read_bytes() for path in engine.rglob("*") if path.is_file()}
    with read_mini_connected_lifecycle_source(engine, root["brain_id"], stamp, 32, policy=policy) as state:
        assert type(state) is OrganicMemoryLifecycle
        assert state.metadata() == root["memory_lifecycle"]
        assert len(state.afterimage_vectors) == 1
        assert state.afterimage_vectors[0].numpy().tobytes() == struct.pack("<32f", *_ROW)
        assert state.afterimage_items[0]["unfinished"] is True and state.cycle == 21
        state.afterimage_items[0]["signals"]["activation"] = 0.5  # Caller owns its exact detached mutable object.
    assert all(path.read_bytes() == data for path, data in originals.items())


@pytest.mark.parametrize(("variant", "error"), [
    ("retired-span", "retired|reference"), ("future-cycle", "cycle"), ("foreign-focus", "assembly"),
    ("future-settle", "time|timestamp"), ("paused", "execution"), ("missing-vector", "F32|vector"),
    ("wrong-dtype", "F32|vector"), ("nonfinite", "nonfinite"), ("tampered-blob", "checksum"),
    ("excluded", "exclusion"),
])
def test_selected_f8_lifecycle_refuses_unproved_or_stale_source_activity(tmp_path, variant, error):
    from omni_core.mini_connected_lifecycle_source import read_mini_connected_lifecycle_source

    engine, root, policy, stamp = frozen_lifecycle_source(tmp_path, variant=variant)
    with pytest.raises(ValueError, match=error):
        with read_mini_connected_lifecycle_source(engine, root["brain_id"], stamp, 32, policy=policy):
            pytest.fail("an unproved lifecycle was admitted")


def test_merge_selects_real_lifecycle_rows_and_keeps_colliding_episode_links_scoped(tmp_path):
    from omni_core.mini_connected_application_state import _open_application_stores, _open_mini_connected_genesis_stores, save_application_state
    from omni_core.mini_connected_layout import make_mini_connected_architecture
    from omni_core.mini_connected_lifecycle_runtime import lifecycle_scope_id
    from omni_core.mini_connected_lifecycle_store import LifecycleScope, read_regional_lifecycles, write_regional_lifecycles
    from omni_core.mini_connected_merge_dialogue import adopt_nested_mini_dialogue, verify_nested_mini_dialogue
    from omni_core.mini_connected_merge_lifecycles import (stage_mini_merge_lifecycles, verify_mini_merge_lifecycles)
    from omni_core.mini_connected_merge_solo import verify_frozen_solo_mini_application
    from omni_core.mini_connected_merge_sources import (MiniConnectedFlattenedParent, MiniConnectedFlattenedPlan,
        MiniConnectedFlattenedRegion, MiniConnectedSoloLift, plan_mini_connected_flatten)
    from omni_core.mini_connected_merge_working import _working_image
    from tests.engine.test_mini_connected_merge_banks import _region
    from tests.engine.test_mini_connected_merge_resident import _select

    inputs, groups, regions = {}, [], []
    for index, (owner, cycle) in enumerate((("left-lifecycle", 21), ("right-lifecycle", 34))):
        engine, root, policy, digest = frozen_lifecycle_source(tmp_path, owner=owner, cycle=cycle)
        generation, application = verify_frozen_solo_mini_application(engine, root, policy=policy)
        region = {**_region(index, owner, 32), "rootSha256": digest, "roles": generation["roles"],
            "nativeArchitectureSha256": root["config"]["native_architecture"]["sha256"],
            "stateGeneration": generation["contentSha256"], "generationManifestSha256": root["mutable_state"]["generationManifestSha256"]}
        inputs[owner] = engine
        groups.append(MiniConnectedFlattenedParent(owner, digest, index, 1, region["nativeArchitectureSha256"],
            None, root, False, MiniConnectedSoloLift(region, application)))
        regions.append(MiniConnectedFlattenedRegion(owner, 0, index, region, None))
    engine = tmp_path / "joined-lifecycle" / "engine"
    scratch = engine / ".mini-assembly-lifecycle-fixture"
    scratch.mkdir(parents=True)
    architecture = make_mini_connected_architecture("joined-lifecycle", [row.ancestor for row in regions])
    plan = MiniConnectedFlattenedPlan(architecture, tuple(groups), tuple(regions))
    caps = tuple((row.brain_id, 256) for row in groups)
    with _open_mini_connected_genesis_stores(engine.parent, scratch / "selected", policy) as stores:
        proof = stage_mini_merge_lifecycles(stores.paged_working_memory, plan, inputs, policy=policy)
        dialogue = adopt_nested_mini_dialogue(stores.conversation_ledger, plan, inputs, caps, policy=policy, lifecycle_proof=proof)
        spans, = stores.conversation_ledger.connection.execute("SELECT activity FROM mini_connected_controller_state").fetchone()
        assert json.loads(spans)["spans"] == [{"afterimageId": _EPISODE, "tokenCount": 5,
            "lifecycleScope": lifecycle_scope_id(group.brain_id, group.root_sha256)} for group in groups]
        selected = save_application_state(engine, stores, policy, None)
    verify_mini_merge_lifecycles(engine, architecture, selected["working"], proof, policy=policy)
    verify_nested_mini_dialogue(engine, engine.parent.name, selected["conversation"], 256, dialogue, policy=policy,
        lifecycle_proof=proof)
    with pytest.raises(ValueError, match="lifecycle"):
        verify_nested_mini_dialogue(engine, engine.parent.name, selected["conversation"], 256, dialogue, policy=policy)

    merged_before = _select(engine, architecture, selected)
    original_scopes = [LifecycleScope(group.brain_id, group.root_sha256, 32) for group in groups]
    # Advance a real selected scope and save again. A second Merge must read
    # the current F9 store, not fall back to the unchanged F8 leaf bytes.
    with _open_application_stores(engine, scratch / "advanced", policy, selected) as stores:
        with closing(stores.paged_working_memory._connect()) as database:
            states = read_regional_lifecycles(database, original_scopes, policy=policy, extent=selected["working"]["bytes"])
        updated = states[original_scopes[0]]
        updated.cycle += 1
        updated.settled_rest_cycles += 1
        updated.afterimage_vectors[0][7] = -0.5
        write_regional_lifecycles(stores.paged_working_memory, states)
        newer = save_application_state(engine, stores, policy, None)
    merged_after = _select(engine, architecture, newer)
    assert merged_after[2] != merged_before[2]
    fresh, root, _, newest = frozen_lifecycle_source(tmp_path, owner="third-lifecycle", cycle=47)
    generation, images = verify_frozen_solo_mini_application(fresh, root, policy=policy)
    new_region = {**_region(0, "third-lifecycle", 32), "rootSha256": newest, "roles": generation["roles"]}
    next_plan = plan_mini_connected_flatten("remerged-lifecycle", (merged_after,
        (MiniConnectedSoloLift(new_region, images), (fresh / "brain.json").read_bytes(), newest)))
    nest = tmp_path / "remerged-lifecycle" / "engine"
    nest_scratch = nest / ".mini-assembly-lifecycle-fixture"
    nest_scratch.mkdir(parents=True)
    with _open_mini_connected_genesis_stores(nest.parent, nest_scratch / "selected", policy) as stores:
        paths = {"joined-lifecycle": engine, "third-lifecycle": fresh}
        nested_proof = stage_mini_merge_lifecycles(stores.paged_working_memory, next_plan, paths, policy=policy)
        nested_dialogue = adopt_nested_mini_dialogue(stores.conversation_ledger, next_plan, paths,
            (("joined-lifecycle", 256), ("third-lifecycle", 256)), policy=policy, lifecycle_proof=nested_proof)
        row, = stores.conversation_ledger.connection.execute("SELECT activity FROM mini_connected_controller_state").fetchone()
        assert {span["lifecycleScope"] for span in json.loads(row)["spans"]} == {
            lifecycle_scope_id(group.brain_id, group.root_sha256) for group in groups} | {lifecycle_scope_id("third-lifecycle", newest)}
        snapshot = save_application_state(nest, stores, policy, None)
    verify_mini_merge_lifecycles(nest, next_plan.architecture, snapshot["working"], nested_proof, policy=policy)
    verify_nested_mini_dialogue(nest, nest.parent.name, snapshot["conversation"], 256, nested_dialogue,
        policy=policy, lifecycle_proof=nested_proof)
    with _working_image(nest, nest.parent.name, snapshot["working"], policy, None) as db:
        scopes = [*original_scopes, LifecycleScope("third-lifecycle", newest, 32)]
        actual = read_regional_lifecycles(db, scopes, policy=policy, extent=snapshot["working"]["bytes"])
    assert [actual[scope].cycle for scope in scopes] == [22, 34, 47]
    assert actual[scopes[0]].afterimage_vectors[0][7].item() == -0.5


def test_unlinked_newest_turn_keeps_its_source_scope_for_native_cooling():
    from omni_core.mini_connected_merge_lifecycles import scoped_mini_dialogue_spans

    scope = "e" * 64
    tokens = [17, 19, 23]
    original = [{"tokenCount": 2, "afterimageId": _EPISODE}, {"tokenCount": 1, "afterimageId": ""}]
    projected = scoped_mini_dialogue_spans(tokens, original, 16, bindings={scope: {_EPISODE}}, solo=True)
    assert projected == [{**span, "lifecycleScope": scope} for span in original]
    assert RecentTokenActivity(projected).cool(tokens, [], 0, scoped_lifecycles={scope: ([], 37)}) == [23]
