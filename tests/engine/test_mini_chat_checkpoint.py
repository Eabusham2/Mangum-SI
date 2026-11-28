from copy import deepcopy
from dataclasses import replace
import hashlib
from pathlib import Path

import pytest
import torch

from omni_core.brain import ChatGenerationCancelled
from omni_core.config import OmniConfig
from omni_core.mini_adaptive_application import construct_mini_application
from omni_core.offload import MIB
from omni_core.persistence import read_json
from tests.engine.test_mini_descriptor_boundary import descriptor
from worker import RpcFault, Worker


_SETTLING_FIELDS = (
    "memory_strength", "retention_score", "activity_score", "plasticity_score",
    "reinforcement_drive", "unfinished_score", "unfinished", "settling_signals",
    "last_settled_at",
)


def test_mini_visible_pause_reopens_after_derived_pointer_write_fails(tmp_path, monkeypatch):
    from omni_core.execution_checkpoint import ExecutionCheckpointStore

    identity, turn = "mini-root-pause", "mini-token-frontier"
    storage = tmp_path / identity
    config = replace(OmniConfig.micro(liquid_steps=4), device="cpu", storage_pool_bytes=64 * MIB,
                     native_architecture=descriptor(), best_work_enabled=False)
    brain = construct_mini_application(identity, storage, config)
    try:
        brain.save()
    finally:
        brain.close()
    engine = storage / "engine"
    worker, packets, cuts, requested = Worker(), [], [], []

    def dispatch(method, **params):
        return worker.dispatch({"jsonrpc": "2.0", "id": f"fixture-{method}", "method": method,
            "accelerationEnabled": False,
            "params": {"brainId": identity, "storagePath": str(storage), **params}})["result"]

    def observe(message):
        data = message.get("params", {})
        if data.get("type") == "chat-token":
            packets.append(data["data"]["delta"])
            if not requested:
                requested.append(worker.dispatch_control({"jsonrpc": "2.0", "id": "pause", "method": "suspend_chat",
                    "params": {"brainId": identity, "streamId": turn}})["result"]["requested"])

    publish = ExecutionCheckpointStore._publish

    def fail_derived_once(store, directory, value):
        if value["status"] == "suspended" and value["frontier"]["phase"] == "native-text-token-boundary" and not cuts:
            cuts.append(value["checkpointId"])
            raise OSError("fixture lost the derived execution pointer after selected Root")
        return publish(store, directory, value)

    monkeypatch.setattr(worker, "_send", observe)
    monkeypatch.setattr(ExecutionCheckpointStore, "_publish", fail_derived_once)
    try:
        dispatch("load")
        result = dispatch("chat", input="hi", streamId=turn, maxNewTokens=4, seed=7,
                          onlineLearning=False, toolObservationWaitMs=0)
        frontier = result["resume"]
        assert requested == [True] and cuts == [frontier["checkpointId"]] and result["suspended"]
        assert frontier["publishedTokens"] >= 1 and not (engine / ".execution" / "active.json").exists()
        root = read_json(engine / "brain.json")
        saved = ExecutionCheckpointStore(engine, identity).current(frontier["checkpointId"])
        assert root["native_execution"] == saved and saved["binding"]["mutable"] == root["mutable_state"]
        assert saved["binding"]["miniSource"] == root["mini_application_checkpoint"]
        assert dispatch("suspend_instance", expectedCheckpointId=frontier["checkpointId"])["unloaded"]
        assert dispatch("instance_status")["resume"] == frontier
        dispatch("load")
        finished = dispatch("resume_chat", checkpointId=frontier["checkpointId"], streamId=turn)
        assert finished["turnCommitted"] and "".join(packets) == finished["text"]
        assert dispatch("chat_result_delivery_receipt", **{
            **finished["chatDelivery"], "format": "omni-chat-result-delivery-receipt"})["retired"]
    finally:
        worker.shutdown({}, None)


def test_mini_chat_persists_settled_input_before_reply_and_reopens_it(tmp_path, monkeypatch):
    identity = "mini-chat-checkpoint"
    storage = tmp_path / identity
    config = replace(OmniConfig.micro(liquid_steps=4), device="cpu", storage_pool_bytes=64 * MIB,
                     native_architecture=descriptor())
    brain = construct_mini_application(identity, storage, config)
    try:
        brain.save()
    finally:
        brain.close()
    root = storage / "engine" / "brain.json"
    initial = read_json(root)
    assert initial["config"]["native_architecture"]["formatVersion"] == 8

    worker = Worker()
    turn = "mini-checkpoint-turn"
    snapshots = []

    def dispatch(method, **params):
        return worker.dispatch({"jsonrpc": "2.0", "id": f"fixture-{method}", "method": method,
            "params": {"brainId": identity, "storagePath": str(storage), **params}})["result"]

    def settling(record):
        return deepcopy({key: record[key] for key in _SETTLING_FIELDS})

    def observe_wire(message):
        event = message["params"]
        if event["type"] != "chat-input-accepted":
            return
        receipt = event["data"]
        assert receipt["turnId"] == turn and receipt["committed"] is True
        assert receipt["inputSha256"] == hashlib.sha256(b"hi").hexdigest()
        selected = read_json(root)
        assert selected["mutable_state"] != initial["mutable_state"]
        assert selected["accepted_chat_inputs"] == [receipt]
        loaded = worker.brains[identity]
        (assembly,) = loaded.memory.assemblies
        node = loaded.memory.neurons[assembly["id"]]
        assert assembly["source_label"] == node["label"] == "chat"
        assert node["region"] == "assembly"
        assert 0 < assembly["retention_score"] <= 1
        (afterimage,) = loaded.memory_lifecycle.afterimage_vectors
        (afterimage_item,) = loaded.memory_lifecycle.afterimage_items
        assert afterimage_item["id"] == receipt["afterimageId"]
        assert afterimage_item["assemblyId"] == assembly["id"]
        snapshots.append((receipt, assembly["id"], settling(assembly), settling(node), afterimage.clone()))
        # Exercise the real input checkpoint, leaving response sampling out of this test.
        raise ChatGenerationCancelled("fixture stops after the committed input receipt")

    monkeypatch.setattr(worker, "_send", observe_wire)
    try:
        assert dispatch("load")["runtimeCard"]["active_modules"]["littleBit"] is True
        with pytest.raises(RpcFault, match="fixture stops after the committed input receipt") as cancelled:
            dispatch("chat", input="hi", maxNewTokens=1, seed=7, streamId=turn,
                     onlineLearning=False, toolObservationWaitMs=0)
        assert cancelled.value.code == -32800
        ((receipt, assembly_id, assembly_state, node_state, expected_afterimage),) = snapshots
        dispatch("unload")
        dispatch("load")

        restored = worker.brains[identity]
        (assembly,) = restored.memory.assemblies
        assert assembly["id"] == assembly_id
        assert settling(assembly) == assembly_state
        assert settling(restored.memory.neurons[assembly_id]) == node_state
        (afterimage,) = restored.memory_lifecycle.afterimage_vectors
        assert torch.equal(afterimage, expected_afterimage)
        assert restored.accepted_chat_inputs == [receipt]
        assert restored.conversation.payload_by_id("message", receipt["humanMessageId"])["content"] == "hi"
    finally:
        if identity in worker.brains:
            dispatch("unload")


def test_loaded_mini_chat_runs_real_routing_and_commits_a_durable_reply(tmp_path, monkeypatch):
    identity = "mini-chat-routing"
    storage = tmp_path / identity
    config = replace(OmniConfig.micro(liquid_steps=4), device="cpu", storage_pool_bytes=64 * MIB,
                     native_architecture=descriptor())
    brain = construct_mini_application(identity, storage, config)
    try:
        brain.save()
    finally:
        brain.close()

    worker = Worker()
    accepted = []
    routing_shapes = []

    def dispatch(method, **params):
        return worker.dispatch({"jsonrpc": "2.0", "id": f"fixture-{method}", "method": method,
            "params": {"brainId": identity, "storagePath": str(storage), **params}})["result"]

    def observe_wire(message):
        event = message["params"]
        if event["type"] == "chat-input-accepted":
            accepted.append(event["data"]["committed"])

    def observe_real_logits(_module, _arguments, outputs):
        if not accepted:
            return
        logits = outputs["logits"]
        assert torch.is_grad_enabled() is False
        assert logits.ndim == 3 and logits.shape[-1] == 261 and bool(torch.isfinite(logits).all())
        routing_shapes.append(tuple(logits.shape))

    monkeypatch.setattr(worker, "_send", observe_wire)
    try:
        dispatch("load")
        with worker.brains[identity].decoder.register_forward_hook(observe_real_logits):
            result = dispatch("chat", input="hi", maxNewTokens=1, seed=7, streamId="mini-routing-turn",
                              onlineLearning=False, toolObservationWaitMs=0)
        received = dispatch("chat_result_delivery_receipt", **{
            **result["chatDelivery"], "format": "omni-chat-result-delivery-receipt"})
        assert received["retired"] is True
        assert routing_shapes and result["turnCommitted"] is True and result["noReply"] is False
        assert accepted == [True] and torch.is_grad_enabled()
        message = result["message"]
        assert isinstance(message["content"], str) and message["content"]
        dispatch("unload")
        dispatch("load")
        assert worker.brains[identity].conversation.payload_by_id("message", message["id"])["content"] == message["content"]
    finally:
        if identity in worker.brains:
            dispatch("unload")


@pytest.mark.parametrize("failure", ["none", "before-root", "after-root", "unknown-root"])
def test_worker_mini_online_replay_publishes_decoder_factors_once_and_reopens(tmp_path, monkeypatch, failure):
    from omni_core import persistence
    from omni_core.mini_application_checkpoint import mini_core_namespace_checksum

    identity = "mini-online-replay"
    storage = tmp_path / identity
    config = replace(OmniConfig.micro(liquid_steps=4), device="cpu", online_steps=1,
                     storage_pool_bytes=64 * MIB, native_architecture=descriptor())
    brain = construct_mini_application(identity, storage, config)
    try:
        brain.save()
    finally:
        brain.close()

    worker = Worker()
    monkeypatch.setattr(worker, "_send", lambda _notification: None)

    def dispatch(method, **params):
        return worker.dispatch({"jsonrpc": "2.0", "id": f"online-{method}", "method": method,
            "accelerationEnabled": False,
            "params": {"brainId": identity, "storagePath": str(storage), **params}})["result"]

    try:
        dispatch("load")
        brain = worker.brains[identity]
        before = mini_core_namespace_checksum(brain, "decoder.")
        result = dispatch("chat", input="hi", maxNewTokens=1, seed=7, streamId="mini-online-turn",
                          onlineLearning=True, toolObservationWaitMs=0)
        assert result["turnCommitted"] is True
        assert dispatch("chat_result_delivery_receipt", **{
            **result["chatDelivery"], "format": "omni-chat-result-delivery-receipt"})["retired"] is True
        job = next(item for item in brain.pending_chat_slow_learning if item.get("evidenceRole", "human") == "human")
        assert mini_core_namespace_checksum(brain, "decoder.") == before
        if failure == "before-root":
            root = storage / "engine" / "brain.json"
            committed = root.read_bytes()
            counters = dict(brain.counters)
            owners = tuple(brain._mini_native_host.forest.owners())
            seals = tuple(owner._publication for owner in owners)
            write_json = persistence.atomic_write_json

            def fail_before_root(path, payload, *args, **kwargs):
                if path == root:
                    assert mini_core_namespace_checksum(brain, "decoder.") != before
                    assert payload["counters"]["training_steps"] > counters["training_steps"]
                    raise OSError("fixture refused the new Mini replay root before publication")
                return write_json(path, payload, *args, **kwargs)

            with monkeypatch.context() as owned:
                owned.setattr(persistence, "atomic_write_json", fail_before_root)
                with pytest.raises(OSError, match="fixture refused the new Mini replay root"):
                    dispatch("consolidate_chat_learning", jobId=job["jobId"])
            assert root.read_bytes() == committed
            assert mini_core_namespace_checksum(brain, "decoder.") == before
            assert tuple(owner._publication for owner in owners) == seals
            assert brain.counters == counters
            assert job in brain.pending_chat_slow_learning and job["jobId"] not in brain.completed_chat_slow_learning

        if failure == "unknown-root":
            from omni_core.root_metadata_publication import RootMetadataPublication, RootMetadataPublicationUncertain
            import os

            root = storage / "engine" / "brain.json"
            committed = root.read_bytes()
            replace_file = os.replace

            def unavailable_replace(source, target, *args, **kwargs):
                if Path(target) == root:
                    raise OSError("fixture makes Mini Root selection temporarily unreadable")
                return replace_file(source, target, *args, **kwargs)

            with monkeypatch.context() as owned:
                owned.setattr(os, "replace", unavailable_replace)
                owned.setattr(RootMetadataPublication, "resolve_fate", lambda _proof: "unknown")
                with pytest.raises(RootMetadataPublicationUncertain):
                    dispatch("consolidate_chat_learning", jobId=job["jobId"])
            # The unclear commit cannot trigger a compensating publish,
            # duplicate replay, or a rewind of this still-owned candidate.
            assert root.read_bytes() == committed
            assert mini_core_namespace_checksum(brain, "decoder.") != before
            with pytest.raises(RpcFault, match="explicit Unload"):
                dispatch("consolidate_chat_learning", jobId=job["jobId"])
            dispatch("unload")  # The real witness can now settle its OLD outcome.
            dispatch("load")
            brain = worker.brains[identity]
            assert mini_core_namespace_checksum(brain, "decoder.") == before
            assert job in brain.pending_chat_slow_learning

        if failure == "after-root":
            root = storage / "engine" / "brain.json"
            write_json = persistence.atomic_write_json

            def interrupt_ack(path, payload, *args, **kwargs):
                written = write_json(path, payload, *args, **kwargs)
                if path == root:
                    raise OSError("fixture lost the Mini commit acknowledgement")
                return written

            with monkeypatch.context() as owned:
                owned.setattr(persistence, "atomic_write_json", interrupt_ack)
                learned = dispatch("consolidate_chat_learning", jobId=job["jobId"])
            assert learned["postCommitFinalizationError"] == "fixture lost the Mini commit acknowledgement"
        else:
            learned = dispatch("consolidate_chat_learning", jobId=job["jobId"])
        assert learned["processed"] is True and learned["jobComplete"] is True
        assert learned["corticalParametersUpdated"] is True and "decoder" in learned["updatedTrainableModules"]
        after = mini_core_namespace_checksum(brain, "decoder.")
        assert after != before
        assert dispatch("consolidate_chat_learning", jobId=job["jobId"])["idempotent"] is True
        dispatch("unload")
        dispatch("load")
        restored = worker.brains[identity]
        assert mini_core_namespace_checksum(restored, "decoder.") == after
        assert job["jobId"] in restored.completed_chat_slow_learning
        assert (dispatch("consolidate_chat_learning", jobId=job["jobId"]))["idempotent"] is True
    finally:
        if identity in worker.brains:
            dispatch("unload")
