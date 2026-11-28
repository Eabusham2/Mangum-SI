from dataclasses import replace
import base64
import hashlib

import pytest
import torch

from omni_core.brain import AdaptiveBrain
from omni_core.config import OmniConfig
from omni_core.mini_adaptive_application import construct_mini_application
from omni_core.offload import MIB
from omni_core.persistence import read_json
from tests.engine.test_mini_descriptor_boundary import descriptor
from tests.engine.test_mini_live_perception import _packet


@pytest.fixture
def application(tmp_path):
    storage = tmp_path / "mini-live-image"
    config = replace(OmniConfig.micro(liquid_steps=4), device="cpu", storage_pool_bytes=64 * MIB,
                     native_architecture=descriptor())
    brain = construct_mini_application(storage.name, storage, config)
    try:
        brain.save()
        yield brain
    finally:
        if not brain._mini_native_host.forest._closed:
            brain.close()


def test_live_neural_image_returns_only_after_the_exact_native_memory_reopens(application):
    brain = application
    root = brain.engine_path / "brain.json"
    prior = read_json(root)["mutable_state"]
    before = brain.parameter_checksum()
    packet = {**_packet(), "retention": "neural"}
    image_sha = hashlib.sha256(packet["payload"]).hexdigest()
    observation = brain.observe_live_packet(**packet)
    identifier = observation["assemblyId"]
    record = brain.memory.assembly_by_id[identifier]
    vector = brain.memory.assembly_vectors[identifier].clone()
    after = brain.parameter_checksum()
    selected = read_json(root)
    assert selected["mutable_state"] != prior and after != before
    assert selected["mini_application_checkpoint"]["generationSha256"] == selected["mutable_state"]["activeGeneration"]
    assert observation["memoryAdmission"] == "episode-replay-and-settling"
    assert observation["packetSha256"] == image_sha and not observation["rawPacketStored"]
    assert record["source"] == "live-observation" and record["kind"] == "image-perception"
    fingerprint = hashlib.sha256(("sensory:image-perception:live:image:" + image_sha).encode()).hexdigest()
    assert record["fingerprint"] == fingerprint and "source_text" not in record
    assert brain.events.recent()[0]["payload"]["packetSha256"] == image_sha
    brain.close()
    with_packet = AdaptiveBrain.load(brain.storage_path, expected_brain_id=brain.brain_id)
    try:
        assert with_packet.parameter_checksum() == after
        assert torch.equal(with_packet.memory.assembly_vectors[identifier], vector)
        assert with_packet.memory.assembly_by_id[identifier]["fingerprint"] == fingerprint
    finally:
        with_packet.close()


def test_late_stop_keeps_the_selected_root_and_blocks_partial_live_image_save(application):
    brain = application
    root = brain.engine_path / "brain.json"
    old = root.read_bytes()
    before = brain.parameter_checksum()
    packet = {**_packet(), "retention": "neural"}
    with pytest.raises(InterruptedError, match="before checkpoint"):
        brain.observe_live_packet(**packet, cancelled=lambda: bool(brain.memory.assemblies))
    assert brain.memory.assemblies and brain.parameter_checksum() != before
    assert root.read_bytes() == old and not brain.events.recent()
    with pytest.raises(RuntimeError, match="reload"):
        brain.save()
    brain.close()
    recovered = AdaptiveBrain.load(brain.storage_path, expected_brain_id=brain.brain_id)
    try:
        assert not recovered.memory.assemblies and recovered.parameter_checksum() == before
    finally:
        recovered.close()


def test_stop_after_native_staging_prevents_actual_root_replacement(application, monkeypatch):
    brain = application
    root = brain.engine_path / "brain.json"
    old = root.read_bytes()
    staged = None
    original_stage = brain.state_store.stage_generation

    def stage_then_stop(*args, **kwargs):
        nonlocal staged
        staged = original_stage(*args, **kwargs)
        return staged

    monkeypatch.setattr(brain.state_store, "stage_generation", stage_then_stop)
    with pytest.raises(InterruptedError, match="Root selection"):
        brain.observe_live_packet(**{**_packet(), "retention": "neural"}, cancelled=lambda: staged is not None)
    assert staged is not None and brain.memory.assemblies
    assert root.read_bytes() == old and not brain.events.recent()


@pytest.mark.parametrize("retire_after_selection", (False, True), ids=("lost-pointer-ack", "post-selection-stop"))
def test_actual_worker_keeps_the_already_selected_mini_image(application, monkeypatch, retire_after_selection):
    from worker import LiveObservationSessionState, RpcFault, Worker, capture_permission_hash

    params = {"brainId": application.brain_id, "storagePath": str(application.storage_path)}
    root = application.engine_path / "brain.json"
    prior = read_json(root)["mutable_state"]
    application.close()
    worker = Worker()
    try:
        worker.load(params, None)
        brain = worker.brains[params["brainId"]]
        permission = {"source": "camera", "granted": True, "scope": "session", "grantedAt": "local-fixture"}
        session = LiveObservationSessionState("image-session", brain.brain_id, ("image",), permission,
            "neural", [], {}, "local-fixture", 4096, capture_revision=1)
        # The already-authorized capture fixture tests delivery, not full
        # startup capability training. All receipt, lease and Root I/O is real.
        worker._observation_sessions[session.session_id] = session
        attempts = []

        def lose_convenience_pointer_ack(pointer):
            assert read_json(root)["mutable_state"] == pointer
            attempts.append(pointer)
            if retire_after_selection:
                worker.stop_observation({"sessionId": session.session_id}, None)
            raise OSError("lost convenience pointer acknowledgement after actual Root selection")

        monkeypatch.setattr(brain.state_store, "publish", lose_convenience_pointer_ack)
        packet = _packet()
        rpc = {**params, "sessionId": session.session_id, "captureRevision": 1,
            "permissionSha256": capture_permission_hash(permission), "modality": "image",
            "mimeType": "image/png", "dataBase64": base64.b64encode(packet["payload"]).decode("ascii"),
            "packetSha256": hashlib.sha256(packet["payload"]).hexdigest(), "sequence": 2,
            "timestampMs": 6.0, "settings": packet["settings"]}
        if retire_after_selection:
            with pytest.raises(RpcFault, match="stopped after") as stopped:
                worker.observe_packet(rpc, None)
            assert stopped.value.data["packetCommitted"] is True
            assert stopped.value.data["packetSha256"] == rpc["packetSha256"]
            assert session.session_id not in worker._observation_sessions
        else:
            result = worker.observe_packet(rpc, None)
            assert session.episode_assembly_id == result["observation"]["assemblyId"]
            assert result["session"]["packetsAccepted"] == 1
            with pytest.raises(RpcFault, match="sequence must increase"):
                worker.observe_packet(rpc, None)
        assert len(attempts) == 1 and attempts[0] != prior
        assert len([event for event in brain.events.recent() if event["kind"] == "live-observation"]) == 1
        assert read_json(root)["mutable_state"] == attempts[0]
    finally:
        worker.shutdown({}, None)
