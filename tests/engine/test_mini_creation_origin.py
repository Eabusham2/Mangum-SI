"""Real tiny Mini checkpoints; no invented startup curriculum receipts."""
from dataclasses import replace

import pytest

from omni_core.config import OmniConfig
from omni_core.mini_adaptive_application import construct_mini_application
from omni_core.offload import MIB
from omni_core.persistence import read_json
from tests.engine.test_mini_descriptor_boundary import descriptor


@pytest.fixture
def mini(tmp_path):
    brain = construct_mini_application("mini-origin", tmp_path / "mini-origin",
        replace(OmniConfig.micro(liquid_steps=4), device="cpu", storage_pool_bytes=64 * MIB,
                native_architecture=descriptor()))
    try:
        brain.save()
        yield brain
    finally:
        brain.close()


def test_origin_snapshot_owns_selected_checkpoint_after_live_store_gc(mini):
    # Losing the copied generation/core to live state-store GC breaks recovery.
    from omni_core.mini_creation_origin import copy_mini_application_origin, mini_origin_checkpoint_proof

    origin = mini.engine_path / "origin"
    facts = copy_mini_application_origin(mini, origin)
    root = read_json(origin / "brain.json")
    assert root == read_json(mini.engine_path / "brain.json")
    core = origin / root["files"]["core"]
    assert core.is_file()
    assert not (origin / "core.safetensors").exists()
    assert not (origin / "packed-ternary").exists()
    selected = root["mutable_state"]["generationManifest"]
    for index in range(3):
        mini._optimize_experience("A newer save " + str(index), mini.memory.vector_for_text("save"), 1)
        mini.save()
    mini.state_store.prune_unreferenced([mini.mutable_state_manifest])
    assert not (mini.engine_path / "state" / selected).exists()
    assert mini_origin_checkpoint_proof(mini, origin) == facts


def test_origin_snapshot_refuses_unsaved_current_learned_state(mini):
    # Selecting an older journal as the current startup checkpoint must fail.
    from omni_core.mini_creation_origin import copy_mini_application_origin

    mini._optimize_experience("An unsaved update", mini.memory.vector_for_text("update"), 1)
    with pytest.raises(ValueError, match="current.*checkpoint|checkpoint.*current"):
        copy_mini_application_origin(mini, mini.engine_path / "origin")
    assert not (mini.engine_path / "origin").exists()


def test_origin_checkpoint_corruption_is_not_hidden_by_previous_verification(mini):
    # A same-length changed packed stream invalidates previously verified DATA.
    from omni_core.mini_creation_origin import copy_mini_application_origin, mini_origin_checkpoint_proof

    origin = mini.engine_path / "origin"
    copy_mini_application_origin(mini, origin)
    core = origin / read_json(origin / "brain.json")["files"]["core"]
    with core.open("r+b") as stream:
        stream.seek(-1, 2)
        byte = stream.read(1)
        stream.seek(-1, 2)
        stream.write(bytes([byte[0] ^ 1]))
    with pytest.raises(ValueError, match="checksum"):
        mini_origin_checkpoint_proof(mini, origin)


def test_valid_checkpoint_is_not_a_curriculum_or_action_readiness_receipt(mini):
    # A real host without engine startup training must never be called ready.
    from omni_core.mini_creation_origin import (copy_mini_application_origin, mini_origin_complete,
        finalize_mini_ground_up_creation, verify_mini_ground_up_action_origin)

    copy_mini_application_origin(mini, mini.engine_path / "origin")
    assert not mini_origin_complete(mini, mini.engine_path / "origin")
    assert not verify_mini_ground_up_action_origin(mini)
    with pytest.raises(RuntimeError, match="manifest.*missing"):
        finalize_mini_ground_up_creation(mini)


def test_copied_native_origin_reopens_actual_learned_memory_and_logits(mini, tmp_path):
    # A metadata-only or forest-only origin cannot recover learned memory.
    import torch
    from omni_core.brain import AdaptiveBrain
    from omni_core.mini_creation_origin import copy_mini_application_origin

    cue = "The owl finds its learned native memory"
    learned = mini.memory.learn(cue, source_label="origin recovery fixture")
    vector = mini.memory.vector_for_text(cue)
    mini.replay.append(vector)
    mini._optimize_experience(cue, vector, 1)
    tokens = torch.tensor([[1, 4, 8]])
    with torch.no_grad():
        expected = mini.decoder(tokens)["logits"].clone()
    mini.save()
    recovery = tmp_path / "independent-origin-recovery"
    recovery.mkdir()
    copy_mini_application_origin(mini, recovery / "engine")
    restored = AdaptiveBrain.load(recovery, expected_brain_id="mini-origin")
    try:
        assert len(restored.replay) == 1
        assert restored.counters["training_steps"] == mini.counters["training_steps"]
        _, recalled = restored.memory.recall_vector(vector)
        assert recalled[0]["assembly_id"] == learned["assembly_id"]
        with torch.no_grad():
            assert torch.equal(restored.decoder(tokens)["logits"], expected)
    finally:
        restored.close()


def test_failed_origin_copy_retires_partial_directory_not_original_checkpoint(mini, monkeypatch):
    # An interrupted state copy must not leave a selectable partial origin.
    from omni_core import offload
    from omni_core.mini_creation_origin import copy_mini_application_origin, mini_origin_checkpoint_proof

    before = read_json(mini.engine_path / "brain.json")
    origin = mini.engine_path / "origin"
    def interrupted_copy(*args, **kwargs):
        raise OSError("fixture interrupted native state copy")

    monkeypatch.setattr(offload, "copy_mutable_state_snapshot", interrupted_copy)
    with pytest.raises(OSError, match="interrupted native state copy"):
        copy_mini_application_origin(mini, origin)
    assert not origin.exists()
    assert read_json(mini.engine_path / "brain.json") == before
    assert mini_origin_checkpoint_proof(mini, mini.engine_path)["stateGeneration"] == before["mutable_state"]["activeGeneration"]


def test_native_origin_source_cannot_omit_a_born_module_owner(mini, tmp_path):
    # Self-consistent stream hashes do not permit a partial six-root graph.
    import json
    from safetensors.torch import save_file
    from omni_core.bounded_tensor_io import BoundedTensorFile
    from omni_core.mini_creation_origin import _host_checksum

    metadata = read_json(mini.engine_path / "brain.json")
    reader = BoundedTensorFile(mini.engine_path / metadata["files"]["core"])
    wire = dict(reader.metadata)
    owners = json.loads(wire["owners"])
    del owners["decoder.language_head"]
    wire["owners"] = json.dumps(owners, sort_keys=True, separators=(",", ":"))
    tensors = {name: reader.tensor(name) for name in reader.specs
               if not name.startswith("forest.decoder.language_head.owner.")}
    partial = tmp_path / "partial-native-host.safetensors"
    save_file(tensors, partial, metadata=wire)
    with pytest.raises(ValueError, match="omitted a born owner"):
        _host_checksum(mini, partial, mini.config)


def test_origin_core_changed_after_native_scan_is_not_accepted(mini, monkeypatch):
    # A replacement between generation validation and native reading is fenced.
    from omni_core import mini_creation_origin as origin_module

    scan = origin_module._host_checksum
    def changed_after_scan(brain, path, config):
        result = scan(brain, path, config)
        with path.open("r+b") as stream:
            stream.seek(-1, 2)
            byte = stream.read(1)
            stream.seek(-1, 2)
            stream.write(bytes([byte[0] ^ 1]))
        return result

    monkeypatch.setattr(origin_module, "_host_checksum", changed_after_scan)
    with pytest.raises(ValueError, match="checksum|changed"):
        origin_module.mini_origin_checkpoint_proof(mini, mini.engine_path)
