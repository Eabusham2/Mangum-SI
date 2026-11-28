from dataclasses import replace

import pytest
import torch

from omni_core.acceleration import acceleration_scope
from omni_core.brain import AdaptiveBrain
from omni_core.config import OmniConfig
from omni_core.mini_adaptive_application import construct_mini_application
from omni_core.offload import MIB
from omni_core.persistence import atomic_write_json, read_json
from omni_core.recent_token_activity import RecentTokenActivity
from tests.engine.test_mini_descriptor_boundary import descriptor


@pytest.fixture
def selected_mini(tmp_path):
    storage = tmp_path / "mini-context-capacity"
    config = replace(OmniConfig.micro(liquid_steps=4), device="cpu", storage_pool_bytes=64 * MIB,
                     native_architecture=descriptor())
    brain = construct_mini_application(storage.name, storage, config)
    try:
        brain.recent_token_context = [3] * 24
        brain.recent_token_activity = RecentTokenActivity.from_state(None, brain.recent_token_context,
                                                                    human_id=brain.tokenizer.human_id)
        with acceleration_scope(False), torch.no_grad():
            logits = brain.decoder(torch.tensor([[3, 7, 19]]))["logits"].clone()
        signature = brain.parameter_checksum()
        brain.save()
    finally:
        brain.close()
    return storage, signature, logits


def _assert_context(brain, tokens):
    assert brain.config.max_seq_len == brain.decoder.config.max_seq_len == tokens
    assert all(block.attention.rotary.max_seq_len == tokens for block in brain.decoder.blocks)
    assert brain.config.native_architecture["shape"]["maxSequenceLength"] == 256


def test_cold_and_warm_mini_context_resize_preserve_exact_native_factors_and_retained_tokens(selected_mini):
    storage, signature, logits = selected_mini
    root = storage / "engine" / "brain.json"
    original = root.read_bytes()
    brain = AdaptiveBrain.load(storage, expected_brain_id=storage.name,
        runtime_config={"contextWindowTokens": 384, "workingMemoryMode": "manual"})
    try:
        _assert_context(brain, 384)
        assert root.read_bytes() == original
        assert brain.config.working_memory_mode == "manual"
        assert brain.parameter_checksum() == signature and brain.recent_token_context == [3] * 24
        with pytest.raises(ValueError, match="retained"):
            brain.update_config({"contextWindowTokens": 16})
        _assert_context(brain, 384)
        assert root.read_bytes() == original and brain.recent_token_context == [3] * 24

        owner_policy = brain.resource_policy
        brain.update_config({"contextWindowTokens": 128, "workingMemoryMode": "manual",
                             "contextOffloadBudgetBytes": 0, "storageBytesPerSecond": 125 * MIB})
        _assert_context(brain, 128)
        assert brain.resource_policy is owner_policy and brain.memory.policy is owner_policy
        assert owner_policy.storage_bytes_per_second == 125 * MIB
        assert brain.parameter_checksum() == signature and brain.recent_token_context == [3] * 24
        metadata = read_json(root)
        generation = read_json(storage / "engine" / "state" / metadata["mutable_state"]["generationManifest"])
        assert metadata["config"]["max_seq_len"] == generation["metadata"]["runtimeContextTokens"] == 128
    finally:
        brain.close()

    restored = AdaptiveBrain.load(storage, expected_brain_id=storage.name)
    try:
        _assert_context(restored, 128)
        assert restored.config.working_memory_mode == "manual"
        assert restored.parameter_checksum() == signature and restored.recent_token_context == [3] * 24
        with acceleration_scope(False), torch.no_grad():
            assert torch.equal(restored.decoder(torch.tensor([[3, 7, 19]]))["logits"], logits)
    finally:
        restored.close()


def test_mini_format8_root_cannot_claim_a_context_not_selected_by_its_generation(selected_mini):
    storage, _, _ = selected_mini
    root = storage / "engine" / "brain.json"
    metadata = read_json(root)
    metadata["config"]["max_seq_len"] = 512
    atomic_write_json(root, metadata)
    with pytest.raises(ValueError, match="runtime context.*generation"):
        AdaptiveBrain.load(storage, expected_brain_id=storage.name)


def test_worker_mini_context_settings_round_trip_with_the_same_native_checkpoint(selected_mini):
    from worker import Worker

    storage, signature, _ = selected_mini
    worker = Worker()

    def dispatch(method, **params):
        return worker.dispatch({"jsonrpc": "2.0", "id": method, "method": method, "accelerationEnabled": False,
            "params": {"brainId": storage.name, "storagePath": str(storage), **params}})["result"]

    try:
        dispatch("load", config={"contextWindowTokens": 384, "workingMemoryMode": "manual"})
        brain = worker.brains[storage.name]
        _assert_context(brain, 384)
        applied = dispatch("update_config", config={"contextWindowTokens": 96, "workingMemoryMode": "manual",
            "workingMemorySlots": brain.config.working_memory_slots, "storageBytesPerSecond": 125 * MIB})
        assert "max_seq_len" in applied["changed"]
        dispatch("unload")
        dispatch("load")
        saved = worker.brains[storage.name]
        _assert_context(saved, 96)
        assert saved.parameter_checksum() == signature and saved.recent_token_context == [3] * 24
    finally:
        if storage.name in worker.brains:
            dispatch("unload")


def test_original_and_resized_mini_copies_each_keep_their_exact_context_receipt(selected_mini):
    from omni_core.mini_creation_origin import copy_mini_application_origin, mini_origin_checkpoint_proof

    storage, signature, _ = selected_mini
    brain = AdaptiveBrain.load(storage, expected_brain_id=storage.name)
    original, resized = storage.parent / "original-copy", storage.parent / "resized-copy"
    try:
        baseline = copy_mini_application_origin(brain, original)
        brain.update_config({"contextWindowTokens": 384, "workingMemoryMode": "manual"})
        current = copy_mini_application_origin(brain, resized)
        assert mini_origin_checkpoint_proof(brain, original) == baseline
        assert mini_origin_checkpoint_proof(brain, resized) == current
        assert baseline["parameterChecksum"] == current["parameterChecksum"] == signature
        assert baseline["stateGeneration"] != current["stateGeneration"]
        assert read_json(original / "brain.json")["config"]["max_seq_len"] == 256
        assert read_json(resized / "brain.json")["config"]["max_seq_len"] == 384
    finally:
        brain.close()


@pytest.mark.parametrize("already_selected", [False, True])
def test_mini_resize_keeps_only_the_proven_checkpoint_outcome(selected_mini, monkeypatch, already_selected):
    from omni_core import persistence

    storage, signature, _ = selected_mini
    root = storage / "engine" / "brain.json"
    original = root.read_bytes()
    brain = AdaptiveBrain.load(storage, expected_brain_id=storage.name)
    try:
        write_json = persistence.atomic_write_json

        def fail_root(path, payload):
            if path != root:
                return write_json(path, payload)
            assert payload["config"]["max_seq_len"] == 384
            if already_selected:
                write_json(path, payload)
            raise OSError("fixture interrupts Mini context checkpoint acknowledgment")

        with monkeypatch.context() as failure:
            failure.setattr(persistence, "atomic_write_json", fail_root)
            with pytest.raises(OSError, match="fixture interrupts Mini context"):
                brain.update_config({"contextWindowTokens": 384, "workingMemoryMode": "manual"})
        expected = 384 if already_selected else 256
        _assert_context(brain, expected)
        assert (root.read_bytes() != original) is already_selected
        assert brain.config.working_memory_mode == ("manual" if already_selected else "auto")
        assert brain.parameter_checksum() == signature and brain.recent_token_context == [3] * 24
    finally:
        brain.close()
