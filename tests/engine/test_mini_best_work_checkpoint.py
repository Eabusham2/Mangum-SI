from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from shutil import copytree

import pytest

from omni_core.config import OmniConfig
from omni_core.execution_checkpoint import ExecutionCheckpointStore, canonical
from omni_core.mini_adaptive_application import construct_mini_application
from omni_core.offload import MIB
from omni_core.persistence import read_json
from tests.engine.test_mini_descriptor_boundary import descriptor
from worker import Worker


def test_mini_best_work_resumes_its_private_search_from_the_selected_native_host(tmp_path, monkeypatch):
    identity, turn = "mini-best-work", "mini-private-search-turn"
    reference, resumed = tmp_path / "reference", tmp_path / "resumed"
    config = replace(OmniConfig.micro(liquid_steps=4), device="cpu", storage_pool_bytes=64 * MIB,
                     native_architecture=descriptor(), best_work_enabled=True, best_work_exploration_branches=2)
    brain = construct_mini_application(identity, reference, config)
    try:
        brain.save()
    finally:
        brain.close()
    copytree(reference, resumed)

    def dispatch(worker, storage, method, **params):
        return worker.dispatch({"jsonrpc": "2.0", "id": f"fixture-{method}", "method": method,
            "accelerationEnabled": False,
            "params": {"brainId": identity, "storagePath": str(storage), **params}})["result"]

    def receive(worker, storage, result):
        assert dispatch(worker, storage, "chat_result_delivery_receipt", **{
            **result["chatDelivery"], "format": "omni-chat-result-delivery-receipt"})["retired"] is True

    chat = dict(input="hi", maxNewTokens=5, seed=7, streamId=turn, onlineLearning=False, toolObservationWaitMs=0)
    events, requests = [], []
    worker = Worker()

    def watch(message):
        event = message["params"]
        events.append(event)
        progress = event.get("data") or {}
        if (event["type"] == "chat-cognition" and progress.get("phase") == "best-work"
                and progress.get("active") is True and progress.get("totalCandidateTokens", 0) > 0 and not requests):
            result = worker.dispatch_control({"jsonrpc": "2.0", "id": "pause", "method": "suspend_chat",
                "params": {"brainId": identity, "streamId": turn}})["result"]
            requests.append(result["requested"])

    monkeypatch.setattr(worker, "_send", watch)
    try:
        dispatch(worker, resumed, "load")
        paused = dispatch(worker, resumed, "chat", **chat)
        assert requests == [True]
        assert paused["suspended"] is True and paused["turnCommitted"] is False
        frontier = paused["resume"]
        assert frontier["phase"] == "native-private-search-boundary"
        assert frontier["sampledTokens"] == frontier["publishedTokens"] == 0
        assert not any(event["type"] in {"chat-token", "chat-action"} for event in events)
        engine = resumed / "engine"
        selected = read_json(engine / "brain.json")
        store = ExecutionCheckpointStore(engine, identity)
        saved = store.current(frontier["checkpointId"])
        assert saved["binding"]["mutable"] == selected["mutable_state"]
        assert saved["binding"]["miniSource"] == selected["mini_application_checkpoint"]
        assert saved["neuralFiles"]["core.safetensors"]["sha256"] == selected["mini_application_checkpoint"]["coreSha256"]
        assert not (engine / "core.safetensors").exists()
        assert not (engine / "plasticity.safetensors").exists()
        wrong_runtime = deepcopy(saved)
        wrong_runtime["binding"]["miniRuntimeSha256"] = "0" * 64
        wrong_runtime["bindingId"] = sha256(canonical(wrong_runtime["binding"])).hexdigest()
        with pytest.raises(ValueError, match="Mini continuation runtime changed"):
            store.require_supported_frontier(wrong_runtime)
        assert dispatch(worker, resumed, "suspend_instance", expectedCheckpointId=frontier["checkpointId"])["unloaded"] is True
    finally:
        if identity in worker.brains:
            dispatch(worker, resumed, "unload")

    worker = Worker()
    monkeypatch.setattr(worker, "_send", lambda message: events.append(message["params"]))
    try:
        cold = dispatch(worker, resumed, "instance_status")
        assert cold["learnedRuntimeResident"] is False and cold["resume"] == frontier
        assert cold["resumeCompatibility"] == {"compatible": True}
        dispatch(worker, resumed, "load")
        completed = dispatch(worker, resumed, "resume_chat", checkpointId=frontier["checkpointId"], streamId=turn)
        receive(worker, resumed, completed)
        assert completed["turnCommitted"] is True
        assert completed["trace"]["best_work"]["searchActivated"] is True
        assert len([event for event in events if event["type"] == "chat-input-accepted"]) == 1
        assert "".join(event["data"]["delta"] for event in events if event["type"] == "chat-token") == completed["text"]
    finally:
        if identity in worker.brains:
            dispatch(worker, resumed, "unload")

    worker = Worker()
    monkeypatch.setattr(worker, "_send", lambda _message: None)
    try:
        dispatch(worker, reference, "load")
        uninterrupted = dispatch(worker, reference, "chat", **chat)
        receive(worker, reference, uninterrupted)
        assert completed["text"] == uninterrupted["text"]
        assert completed["trace"]["best_work"]["selected"] == uninterrupted["trace"]["best_work"]["selected"]
        assert completed["trace"]["generated_token_count"] == uninterrupted["trace"]["generated_token_count"]
    finally:
        if identity in worker.brains:
            dispatch(worker, reference, "unload")
