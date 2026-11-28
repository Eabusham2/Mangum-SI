from dataclasses import replace

import pytest
import torch

from omni_core.brain import AdaptiveBrain
from omni_core.config import OmniConfig
from omni_core.offload import MIB
from tests.engine.test_mini_descriptor_boundary import descriptor


def test_adaptive_brain_can_install_one_real_private_mini_host(tmp_path):
    from omni_core.mini_adaptive_application import construct_mini_application

    config = replace(OmniConfig.micro(liquid_steps=4), device="cpu", storage_pool_bytes=64 * MIB,
        native_architecture=descriptor())
    storage = tmp_path / "mini-adaptive-fixture"
    with pytest.raises(ValueError, match="Mini.*runtime"):
        AdaptiveBrain("mini-adaptive-fixture", storage, config)
    assert not storage.exists()
    brain = construct_mini_application("mini-adaptive-fixture", storage, config)
    try:
        host = brain._mini_native_host
        assert type(brain) is AdaptiveBrain
        assert brain.memory is host.memory and brain.decoder is host.forest.decoder
        assert brain.core_pager is host.memory.pager and brain.resource_policy is host.memory.policy
        assert set(host.owners()) == set(brain.core_pager._owners)
        assert brain._native_backend_residency["nativePackedArchitecture"] == "mini-littlebit"
        with torch.no_grad():
            scores = brain.decoder(torch.tensor([[3, 7, 17]]))["logits"]
        assert scores.shape == (1, 3, 261) and bool(scores.isfinite().all())
        owner = next(owner for owner in host.owners() if owner._name == "decoder.language_head")
        before = owner.revision
        text = "A small source."
        result = brain._optimize_experience(text, brain.memory.vector_for_text(text), 1)
        assert result["language_loss"] > 0 and result["workspace_loss"] > 0
        assert owner.revision > before and brain.counters["training_steps"] > 0
    finally:
        brain.close()


def test_actual_application_save_reopens_memory_context_and_replay(tmp_path, monkeypatch):
    from omni_core.mini_adaptive_application import construct_mini_application
    from omni_core.persistence import read_json
    from omni_core.recent_token_activity import RecentTokenActivity

    identity = "mini-application-reopen"
    storage = tmp_path / identity
    config = replace(OmniConfig.micro(liquid_steps=4), device="cpu", storage_pool_bytes=64 * MIB,
        native_architecture=descriptor())
    cue = "winter owl reads the stars"
    row = torch.tensor([[1, 27, 32, 8]])
    brain = construct_mini_application(identity, storage, config)
    try:
        learned = brain.memory.learn(cue, source_label="mini restart fixture")
        vector = brain.memory.vector_for_text(cue)
        brain._optimize_experience(cue, vector, 1)
        brain.replay.append(vector)
        brain.working_memory = [vector.clone()]
        brain.workspace_items = [{"id": "mini-checkpoint-workspace", "assemblyId": learned["assembly_id"],
                                  "source": "fixture", "salience": .5, "rehearsals": 1}]
        brain.recent_token_context = row[0].tolist()
        brain.recent_token_activity = RecentTokenActivity.from_state(None, brain.recent_token_context)
        brain.messages.append({"id": "mini-message-1", "role": "human", "content": "A local checkpoint message.",
                               "created_at": "2026-11-26T12:00:00Z", "attention_epoch": 0})
        brain.liquid_state.fill_(.125)
        with torch.no_grad():
            expected = brain.decoder(row)["logits"].clone()
        saved_steps = brain.counters["training_steps"]
        brain.save()
        metadata = read_json(storage / "engine" / "brain.json")
        assert metadata["config"]["native_architecture"]["architectureChoice"] == "mini"
        assert metadata["mutable_state"]["replayCount"] == 1
        assert not (storage / "engine" / "core.safetensors").exists()
        from omni_core import persistence

        actual_write = persistence.atomic_write_json
        def refuse_root(path, value, *args, **kwargs):
            if path == storage / "engine" / "brain.json":
                raise OSError("fixture stopped before root selection")
            return actual_write(path, value, *args, **kwargs)

        with monkeypatch.context() as local:
            local.setattr(persistence, "atomic_write_json", refuse_root)
            brain.replay.append(vector)
            brain.messages.append({"id": "incomplete-mini-message", "role": "human", "content": "Not yet committed.",
                                   "created_at": "2026-11-26T12:00:01Z", "attention_epoch": 0})
            with pytest.raises(OSError, match="before root selection"):
                brain.save()
        assert read_json(storage / "engine" / "brain.json")["mutable_state"] == metadata["mutable_state"]
        assert brain.mutable_state_manifest == metadata["mutable_state"]
    finally:
        brain.close()

    restored = AdaptiveBrain.load(storage, expected_brain_id=identity, runtime_config={"storagePoolBytes": 96 * MIB})
    try:
        runtime = restored.summary()["runtimeCard"]
        assert runtime["weight_forward"] == "LittleBit binary factors with FP16 scales"
        assert runtime["active_modules"]["littleBit"] is True
        assert runtime["active_modules"]["ternary"] is False
        assert runtime["parameterAccounting"]["miniReferenceBitsPerWeight"] == .30
        assert runtime["parameterAccounting"]["miniActualPayloadBitsPerWeight"] > 0
        assert restored._mini_native_host.memory is restored.memory
        assert restored.counters["training_steps"] == saved_steps
        assert len(restored.replay) == 1
        assert restored.config.storage_pool_bytes == 96 * MIB
        assert [row["id"] for row in restored.messages] == ["mini-message-1"]
        assert restored.recent_token_context == row[0].tolist()
        assert restored.workspace_items[0]["id"] == "mini-checkpoint-workspace"
        assert torch.equal(restored.working_memory[0], vector)
        assert torch.equal(restored.liquid_state, torch.full((1, 32), .125))
        _, recalled = restored.memory.recall_vector(vector)
        assert recalled[0]["assembly_id"] == learned["assembly_id"]
        with torch.no_grad():
            assert torch.equal(restored.decoder(row)["logits"], expected)
    finally:
        restored.close()


def test_actual_mini_create_enters_existing_curriculum_before_publishing(tmp_path):
    identity = "mini-create-admission"
    storage = tmp_path / identity
    storage.mkdir()
    application_document = storage / "brain.json"
    application_document.write_text('{"status":"initializing"}')
    config = replace(OmniConfig.micro(liquid_steps=4), device="cpu", storage_pool_bytes=64 * MIB,
        native_architecture=descriptor())
    visited = []

    def progress(phase, _amount, _message, metrics):
        visited.append(phase)
        assert metrics["recordsTotal"] > 1
        assert not (storage / "engine" / "brain.json").exists()
        if phase == "capability-curriculum":
            assert len(metrics["parameterChecksum"]) == 64
            raise InterruptedError("fixture stopped at real curriculum entry")

    with pytest.raises(InterruptedError, match="real curriculum entry"):
        AdaptiveBrain.create(identity, storage, config, progress=progress)
    assert visited == ["allocating", "capability-curriculum"]
    assert not (storage / "engine" / "brain.json").exists()
    assert application_document.read_text() == '{"status":"initializing"}'


def test_fresh_mini_build_refuses_unselected_existing_engine_state(tmp_path):
    storage = tmp_path / "mini-existing-engine"
    engine = storage / "engine"
    engine.mkdir(parents=True)
    owner = engine / "unselected-state"
    owner.write_bytes(b"retain existing contents")
    config = replace(OmniConfig.micro(liquid_steps=4), device="cpu", storage_pool_bytes=64 * MIB,
                     native_architecture=descriptor())

    with pytest.raises(FileExistsError):
        AdaptiveBrain.create("mini-existing-engine", storage, config)
    assert owner.read_bytes() == b"retain existing contents"


def test_mini_worker_refuses_unknown_engine_without_deleting_inline_directory(tmp_path):
    from worker import Worker

    identity = "mini-unowned-retry-inline"
    storage = tmp_path / identity
    staging = storage / "engine" / ".inline-imagination"
    staging.mkdir(parents=True)
    unknown = staging / "unselected-file"
    unknown.write_bytes(b"must remain unmodified")
    worker = Worker()

    with pytest.raises(FileExistsError):
        worker.create({"brainId": identity, "storagePath": str(storage), "hardwareTier": "micro",
                       "nativeArchitecture": descriptor(), "config": {"architectureChoice": "mini"}}, request_id=None)
    assert unknown.read_bytes() == b"must remain unmodified"
    assert identity not in worker._brain_leases


def test_mini_curriculum_reports_the_first_committed_original_record_before_next(tmp_path, monkeypatch):
    from omni_core.mini_substrate import MiniNeuralSubstrate

    config = replace(OmniConfig.micro(liquid_steps=4), device="cpu", storage_pool_bytes=64 * MIB,
                     native_architecture=descriptor())
    storage = tmp_path / "mini-build-visible-record"
    original = MiniNeuralSubstrate.learn
    completed = 0

    def learn(memory, text, *args, **kwargs):
        nonlocal completed
        if kwargs.get("kind") != "ground-up-tool-trajectory":
            return original(memory, text, *args, **kwargs)
        assert completed == 0, "another training record ran before Mini reported the first"
        result = original(memory, text, *args, **kwargs)
        completed += 1
        return result

    monkeypatch.setattr(MiniNeuralSubstrate, "learn", learn)

    def progress(phase, amount, _message, metrics):
        if metrics["recordsVisited"]:
            assert phase == "capability-curriculum" and .18 < amount < .66
            assert completed == metrics["recordsVisited"] == 1
            assert metrics["recordsTotal"] == 67
            assert metrics["assemblyDelta"] > 0 and metrics["synapseDelta"] > 0
            assert "parameterChecksum" not in metrics
            raise InterruptedError("cancel after observed curriculum record")

    with pytest.raises(InterruptedError, match="after observed curriculum record"):
        AdaptiveBrain.create(storage.name, storage, config, progress=progress)
    assert not (storage / "engine" / "brain.json").exists()


def test_worker_routes_exact_mini_selection_under_normal_owner_lease(tmp_path, monkeypatch):
    from worker import RpcFault, Worker

    worker = Worker()
    storage = tmp_path / "mini-worker-fixture"
    storage.mkdir()
    parameters = {
        "brainId": storage.name, "storagePath": str(storage), "hardwareTier": "micro",
        "nativeArchitecture": descriptor(), "streamId": "mini-build-stream",
        "config": {"architectureChoice": "mini", "device": "cpu", "storagePoolBytes": 64 * MIB},
    }

    def reject_constructor(*_args, **_kwargs):
        pytest.fail("unsupported Mini Build reached the native constructor")

    with monkeypatch.context() as guarded:
        guarded.setattr(AdaptiveBrain, "create", reject_constructor)
        for changes, reason in (
                ({"architectureChoice": "basic"}, "matching top-level native architecture"),
                ({"contextWindowTokens": 512}, "planned context"),
                ({"device": "mps"}, "CPU"),
                ({"workingMemoryMode": "manual"}, "automatic working memory")):
            mismatched = {**parameters, "config": {**parameters["config"], **changes}}
            with pytest.raises(RpcFault, match=reason):
                worker.create(mismatched, request_id=None)
            assert not worker._brain_leases and not (storage / "engine").exists()

    def notify(kind, **details):
        assert kind == "build-progress" and details["data"]["phase"] == "allocating"
        worker._brain_leases[storage.name].assert_exclusive()
        assert not (storage / "engine" / "brain.json").exists()
        raise InterruptedError("stopped actual Mini Worker build before training")

    monkeypatch.setattr(worker, "notify", notify)
    with pytest.raises(InterruptedError, match="actual Mini Worker build"):
        worker.create(parameters, request_id=None)
    assert storage.name not in worker.brains and storage.name not in worker._brain_leases
    assert not (storage / "engine" / "brain.json").exists()


def test_worker_preflights_saved_mini_identity_before_loading(tmp_path, monkeypatch):
    import json
    from worker import RpcFault, Worker

    worker = Worker()
    storage = tmp_path / "mini-worker-mismatched-fixture"
    engine = storage / "engine"
    engine.mkdir(parents=True)
    native = descriptor()
    existing = OmniConfig._from_main_selected_mini({"hardwareTier": "micro", "vision_enabled": False},
                                                  native_architecture=native)
    (engine / "brain.json").write_text(json.dumps({"config": existing.to_dict()}))
    def reject_load(*_args, **_kwargs):
        pytest.fail("mismatched Mini Build cannot reach the existing engine state")
    monkeypatch.setattr(AdaptiveBrain, "create", reject_load)

    with pytest.raises(RpcFault, match="existing brain architecture.*vision_enabled"):
        worker.create({"brainId": storage.name, "storagePath": str(storage), "hardwareTier": "micro",
                       "nativeArchitecture": native, "config": {"architectureChoice": "mini"}}, request_id=None)
    assert not worker.brains and not worker._brain_leases


def test_real_mini_experience_reaches_memory_router_and_optimizer(tmp_path):
    from omni_core.mini_adaptive_application import construct_mini_application

    identity = "mini-curriculum-experience"
    config = replace(OmniConfig.micro(liquid_steps=4), device="cpu", storage_pool_bytes=64 * MIB,
                     native_architecture=descriptor())
    brain = construct_mini_application(identity, tmp_path / identity, config)
    try:
        previous = brain.parameter_checksum()
        brain.learn_experience("A small local experience.", kind="ground-up-tool-curriculum-whole", steps=1)
        assert len(brain.memory.assemblies) > 0 and len(brain.replay) > 0
        assert brain.counters["training_steps"] > 0
        assert brain.parameter_checksum() != previous
        trained = brain.parameter_checksum()
        reset = brain._clear_ground_up_transient_state()
        assert reset["routerMembraneAbsoluteSumAfter"] == reset["routerPreTraceAbsoluteSumAfter"] == 0
        assert not brain.working_memory and len(brain.replay) == 0
        assert brain.parameter_checksum() == trained and len(brain.memory.assemblies) > 0
    finally:
        brain.close()


def test_real_mini_chat_prepare_obeys_acceleration_and_preserves_prior_decoder_activity(tmp_path):
    from omni_core.acceleration import acceleration_scope
    from omni_core.mini_adaptive_application import construct_mini_application

    storage = tmp_path / "mini-runtime-auto-qualification"
    config = replace(OmniConfig.micro(liquid_steps=4), device="cpu", storage_pool_bytes=64 * MIB,
                     native_architecture=descriptor())
    brain = construct_mini_application(storage.name, storage, config)
    try:
        decoder = brain.decoder
        ids = torch.tensor([[3, 7, 19]])
        with torch.no_grad(), acceleration_scope(False):
            decoder.generate(ids, max_new_tokens=1, seed=21, use_cache=True)
        original_state = decoder.last_generation_neural_state
        original_mode = decoder.last_generation_cache_mode
        checksum = brain.parameter_checksum()
        rng = torch.get_rng_state().clone()
        with acceleration_scope(False):
            off = brain.prepare_native_execution(operation="chat", quiescent=True)
        assert off["miniAcceleration"]["status"] == "off"
        with acceleration_scope(True):
            chosen = brain.prepare_native_execution(operation="chat", quiescent=True)
            reused = brain.prepare_native_execution(operation="chat", quiescent=True)
        performance = chosen["miniAcceleration"]
        assert performance["status"] in {"verified-candidate", "stock-faster"}
        assert performance["exact"] is True and performance["qualificationReused"] is False
        assert reused["miniAcceleration"]["qualificationReused"] is True
        assert len(performance["referenceSeconds"]) == len(performance["candidateSeconds"]) == 2
        assert decoder.last_generation_neural_state is original_state
        assert decoder.last_generation_cache_mode == original_mode
        assert brain.parameter_checksum() == checksum
        assert torch.equal(torch.get_rng_state(), rng)
        assert brain.working_attention_pager.status()["livePages"] == 0
    finally:
        brain.close()


def test_mini_application_teaches_exact_dialogue_targets_and_reopens(tmp_path):
    from omni_core.acceleration import acceleration_scope
    from omni_core.brain import LOCAL_TYPED_TARGET_WINDOW_POLICY
    from omni_core.mini_adaptive_application import construct_mini_application
    from omni_core.mini_application_checkpoint import mini_core_namespace_checksum

    storage = tmp_path / "mini-supervised-application"
    config = replace(OmniConfig.micro(liquid_steps=4), device="cpu", storage_pool_bytes=64 * MIB,
                     native_architecture=descriptor())
    brain = construct_mini_application(storage.name, storage, config)
    try:
        before = mini_core_namespace_checksum(brain, "decoder.")
        with acceleration_scope(False):
            result = brain._apply_supervised_dialogue("Count in Greek", "ένα!",
                local_exact_response_windows=True, local_exact_training_sequence_tokens=8,
                local_exact_target_window_policy=LOCAL_TYPED_TARGET_WINDOW_POLICY)["local"]
        assert result["target_tokens"] == 8  # 6 UTF-8 bytes, exclamation, final EOS
        assert result["target_windows"] > 1 and result["optimizer_steps"] == 1
        after = mini_core_namespace_checksum(brain, "decoder.")
        assert after != before
        brain.save()
    finally:
        brain.close()
    restored = AdaptiveBrain.load(storage, expected_brain_id=storage.name)
    try:
        assert mini_core_namespace_checksum(restored, "decoder.") == after
        assert restored.counters["training_steps"] == 1
    finally:
        restored.close()
