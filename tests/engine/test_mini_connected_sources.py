from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from shutil import copytree

import pytest
import torch

from omni_core.acceleration import acceleration_scope
from omni_core.basic_native_architecture import basic_constructor_plan_from_shape, basic_native_architecture_sha256
from omni_core.bounded_tensor_io import BoundedTensorFile, atomic_save_tensors_bounded
from omni_core.brain import AdaptiveBrain
from omni_core.config import OmniConfig
from omni_core.mini_adaptive_application import construct_mini_application
from omni_core.mini_native_architecture import mini_inventory
from omni_core.offload import MIB, ResourcePolicy, _canonical_sha
from omni_core.persistence import atomic_write_json, read_json
from tests.engine.test_mini_descriptor_boundary import descriptor


def _raw_sha(path):
    return sha256(path.read_bytes()).hexdigest()


def _logits(brain):
    with acceleration_scope(False), torch.no_grad():
        return brain.decoder(torch.tensor([[3, 7, 19]]))["logits"].clone()


@pytest.fixture(scope="module")
def parents(tmp_path_factory):
    root = tmp_path_factory.mktemp("mini-connected-parents")
    config = replace(OmniConfig.micro(liquid_steps=4), device="cpu", storage_pool_bytes=64 * MIB,
                     native_architecture=descriptor())
    records = []
    for index, identity in enumerate(("left-mini", "right-mini")):
        seed = 13 + index
        born = descriptor()
        if index:
            born["shape"].update(dModel=48, feedForward=96, imageSize=12)
        born["constructorPlan"] = basic_constructor_plan_from_shape(born["shape"], seed=seed)
        born["sizing"] = mini_inventory(born["constructorPlan"])
        born["sha256"] = basic_native_architecture_sha256(born)
        width = born["shape"]["dModel"]
        brain = construct_mini_application(identity, root / identity, replace(config, seed=seed, d_model=width,
            idea_dim=width, d_ff=born["shape"]["feedForward"], image_size=born["shape"]["imageSize"],
            native_architecture=born))
        try:
            cue = f"small native graph {identity}"
            learned = brain.memory.learn(cue, source_label="connected source fixture")
            vector = brain.memory.vector_for_text(cue)
            brain.replay.append(vector)
            brain.conversation.append("message", [{"id": identity + "-history", "content": cue}])
            brain.save()
            records.append(({"brainId": identity, "enginePath": brain.engine_path,
                             "rootSha256": _raw_sha(brain.engine_path / "brain.json")},
                            brain.parameter_checksum(), _logits(brain), vector, learned["assembly_id"]))
        finally:
            brain.close()
    return tuple(records)


@pytest.fixture
def policy(tmp_path):
    return ResourcePolicy(tmp_path, shared_storage_pool_bytes=64 * MIB)


def test_format9_stages_both_littlebit_regions_and_directed_links_without_rewriting_parents(tmp_path, parents, policy):
    from omni_core.mini_connected_sources import stage_mini_connected_sources, verify_mini_connected_sources

    destination = tmp_path / "staged"
    architecture = stage_mini_connected_sources(destination, "joined-mini", tuple(row[0] for row in parents), policy=policy)
    assert architecture["formatVersion"] == 9 and architecture["architectureChoice"] == "mini"
    assert architecture["shape"] == {"regions": 2, "dModel": 80, "vsaDimensions": 128, "vocabSize": 261}
    assert [(row["kind"], row["source"], row["target"], row["rows"], row["columns"]) for row in architecture["links"]] == [
        ("regional-recall", 0, 0, 64, 32), ("regional-recall", 1, 1, 64, 48),
        ("action-argument", 1, 0, 32, 48), ("action-argument", 0, 1, 48, 32),
        ("workspace", 1, 0, 32, 48), ("workspace", 0, 1, 48, 32),
        ("cortical", 1, 0, 32, 48), ("cortical", 0, 1, 48, 32),
    ]
    assert [row["ranks"] for row in architecture["links"]] == [[8]] * 8
    assert [row["payloadBytes"] for row in architecture["links"]] == [304, 352] + [256] * 6
    assert not (destination / "engine" / "brain.json").exists()
    verified = verify_mini_connected_sources(destination, architecture["sha256"], policy=policy)
    for region, resolved, (source, checksum, logits, vector, assembly_id) in zip(architecture["regions"], verified, parents):
        original_engine = source["enginePath"]
        assert _raw_sha(original_engine / "brain.json") == _raw_sha(resolved / "brain.json") == source["rootSha256"]
        for role in region["roles"].values():
            relative = "state/" + role["path"]
            assert _raw_sha(original_engine / relative) == _raw_sha(resolved / relative) == role["sha256"]
        # Qualify preserved data in a working copy; never load/mutate the sealed input.
        clone = tmp_path / source["brainId"]
        copytree(resolved, clone / "engine")
        reopened = AdaptiveBrain.load(clone, expected_brain_id=source["brainId"])
        try:
            assert reopened.parameter_checksum() == checksum and torch.equal(_logits(reopened), logits)
            assert reopened.memory.assemblies[0]["id"] == assembly_id and torch.equal(reopened.replay[0], vector)
            assert reopened.conversation.payload_by_id("message", source["brainId"] + "-history") is not None
        finally:
            reopened.close()


def test_format9_rejects_a_rewritten_original_learned_byte(tmp_path, parents, policy):
    from omni_core.mini_connected_sources import stage_mini_connected_sources, verify_mini_connected_sources

    destination = tmp_path / "staged"
    record = stage_mini_connected_sources(destination, "joined-mini", tuple(row[0] for row in parents), policy=policy)
    left, *_ = verify_mini_connected_sources(destination, record["sha256"], policy=policy)
    core = left / "state" / record["regions"][0]["roles"]["core"]["path"]
    stream = next(spec for key, spec in BoundedTensorFile(core).specs.items()
                  if key.startswith("memory.") and key.endswith("._mini_packed_weights"))
    with core.open("r+b") as blob:
        blob.seek(stream.offset)
        value = blob.read(1)
        blob.seek(stream.offset)
        blob.write(bytes((value[0] ^ 1,)))
    with pytest.raises(ValueError, match="(?:core blob checksum|selected LittleBit source)"):
        verify_mini_connected_sources(destination, record["sha256"], policy=policy)
    role = record["regions"][0]["roles"]["core"]
    assert _raw_sha(parents[0][0]["enginePath"] / "state" / role["path"]) == role["sha256"]


def test_format9_rejects_a_basic_parent_before_staging(tmp_path, parents, policy):
    from omni_core.basic_native_architecture import RUNTIME_PROFILE
    from omni_core.mini_connected_sources import stage_mini_connected_sources

    first, second = (row[0] for row in parents)
    foreign = tmp_path / "basic-parent" / "engine"
    copytree(second["enginePath"], foreign)
    raw = read_json(foreign / "brain.json")
    basic = deepcopy(raw["config"]["native_architecture"])
    basic.update(architectureChoice="basic", formatVersion=6, runtimeProfile=RUNTIME_PROFILE)
    basic["sha256"] = basic_native_architecture_sha256(basic)
    raw["config"]["native_architecture"] = basic
    atomic_write_json(foreign / "brain.json", raw)
    destination = tmp_path / "staged"
    with pytest.raises(ValueError, match="Mini.*format-8"):
        stage_mini_connected_sources(destination, "joined-mini", (
            first, {**second, "enginePath": foreign, "rootSha256": _raw_sha(foreign / "brain.json")}), policy=policy)
    assert not destination.exists()


def test_format9_rejects_a_rehashed_foreign_core_under_a_mini_descriptor(tmp_path, parents, policy):
    from omni_core.mini_connected_sources import stage_mini_connected_sources

    first, second = (row[0] for row in parents)
    foreign = tmp_path / "foreign-parent" / "engine"
    copytree(second["enginePath"], foreign)
    root = read_json(foreign / "brain.json")
    # No inspection catalog has authority to stand in for the actual host.
    root.pop("whole_brain_catalog", None)
    pointer = root["mutable_state"]
    generation = read_json(foreign / "state" / pointer["generationManifest"])
    blob = foreign / "state" / "blobs" / "foreign.safetensors"
    atomic_save_tensors_bounded(blob, {"foreign": torch.ones(1)})
    sha = _raw_sha(blob)
    relative = f"blobs/{sha}.safetensors"
    blob.rename(foreign / "state" / relative)
    generation["roles"]["core"] = {"path": relative, "sha256": sha, "bytes": (foreign / "state" / relative).stat().st_size,
                                   "tensorCount": 1}
    identity = _canonical_sha({key: value for key, value in generation.items() if key != "contentSha256"})
    generation["contentSha256"] = identity
    manifest = f"generations/{identity}/manifest.json"
    atomic_write_json(foreign / "state" / manifest, generation)
    pointer.update(activeGeneration=identity, contentSha256=identity, generationManifest=manifest,
                   generationManifestSha256=_raw_sha(foreign / "state" / manifest))
    root["mini_application_checkpoint"].update(coreSha256=sha, generationSha256=identity)
    root["files"].update(core=f"state/{relative}", substrate=f"state/{relative}")
    atomic_write_json(foreign / "brain.json", root)

    destination = tmp_path / "staged"
    with pytest.raises(ValueError, match="Mini.*native host"):
        stage_mini_connected_sources(destination, "joined-mini", (
            first, {**second, "enginePath": foreign, "rootSha256": _raw_sha(foreign / "brain.json")}), policy=policy)
    assert not destination.exists()
