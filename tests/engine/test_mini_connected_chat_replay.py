from hashlib import sha256

import pytest

from omni_core.brain import ChatGenerationCancelled
from tests.engine.test_mini_connected_chat_input import _load
from tests.engine.test_mini_connected_sources import parents
from tests.engine.test_mini_connected_worker import rpc, selected_minis
from worker import RpcFault, Worker


def test_connected_worker_keeps_real_deferred_chat_sources_and_queue_across_reload(selected_minis):
    storage, policy, _, _, roots = selected_minis
    path = storage / "engine" / "brain.json"
    worker = Worker()
    accepted = []
    turn = {"turn_id": "deferred-connected-turn", "seed": 7, "max_new_tokens": 1, "defer_slow_learning": True}

    def emit(kind, payload):
        if kind == "input-accepted":
            accepted.append(payload)

    try:
        brain = _load(worker, storage, policy, roots[path])
        brain.config.online_learning = brain.config.best_work_enabled = False
        brain.config.online_steps = 1
        with pytest.raises(ChatGenerationCancelled):
            brain.chat("hi", **turn, stream_callback=emit, cancel_check=lambda: bool(accepted))
        receipt, = accepted
        assert receipt["committed"] and receipt["slowJobId"]
        pending, = brain.pending_chat_slow_learning
        assert pending["jobId"] == receipt["slowJobId"] and pending["evidenceRole"] == "human"
        rpc(worker, storage, "unload")
        brain = _load(worker, storage, policy, sha256(path.read_bytes()).hexdigest())
        assert brain.pending_chat_slow_learning == [pending]
        brain.config.online_learning = brain.config.best_work_enabled = False
        brain.config.online_steps = 1
        result = brain.chat("hi", **turn)
        assert result["turnCommitted"]
        rows = list(brain.pending_chat_slow_learning)
        assert [row["jobId"] for row in rows if row["evidenceRole"] == "human"] == [receipt["slowJobId"]]
        if result["text"]:
            own, = (row for row in rows if row["evidenceRole"] == "brain")
            assert own["inputSha256"] == sha256(result["text"].encode()).hexdigest()
            assert own["humanMessageId"] == result["message"]["id"]
        seal = sha256(path.read_bytes()).hexdigest()
        rpc(worker, storage, "unload")
        brain = _load(worker, storage, policy, seal)
        assert brain.pending_chat_slow_learning == rows
        assert brain.chat("hi", **turn)["idempotentCompletion"]
        assert brain.pending_chat_slow_learning == rows and sha256(path.read_bytes()).hexdigest() == seal
        brain.pending_chat_slow_learning[0] = {**rows[0], "inputSha256": "3" * 64}
        with pytest.raises(RpcFault, match="lost its exact observed message"):
            rpc(worker, storage, "checkpoint", operationId="mismatched-replay-source")
        assert sha256(path.read_bytes()).hexdigest() == seal
    finally:
        worker.shutdown({}, None)


@pytest.mark.parametrize("acceleration", [False, True])
def test_admitted_connected_worker_chat_uses_the_native_delivery_receipt(selected_minis, acceleration):
    storage, policy, _, _, roots = selected_minis
    path = storage / "engine" / "brain.json"
    worker = Worker()
    try:
        brain = _load(worker, storage, policy, roots[path])
        brain.config.best_work_enabled = False
        brain.config.online_steps = 1
        turn = {"input": "hi", "maxNewTokens": 1, "seed": 7, "streamId": "joined-rpc-chat",
                "onlineLearning": False, "toolObservationWaitMs": 0}
        result = rpc(worker, storage, "chat", acceleration=acceleration, **turn)
        assert result["turnCommitted"] and result["chatDelivery"]["brainId"] == storage.name
        with pytest.raises(RpcFault, match="[Dd]elivery|[Rr]eceipt"):
            rpc(worker, storage, "unload")
        assert worker.brains[storage.name] is brain
        delivered = rpc(worker, storage, "chat_result_delivery_receipt", **{
            **result["chatDelivery"], "format": "omni-chat-result-delivery-receipt"})
        assert delivered["retired"] is True
        seal = sha256(path.read_bytes()).hexdigest()
        suspended = rpc(worker, storage, "suspend_instance")
        assert suspended["unloaded"] is True and not suspended["learnedRuntimeResident"]
        assert suspended["connectedMini"]["selectedRootSha256"] == seal
        brain = _load(worker, storage, policy, seal)
        retry = rpc(worker, storage, "chat", acceleration=acceleration, **turn)
        assert retry["turnReceipt"] == result["turnReceipt"] and retry["idempotentCompletion"] and not retry["actions"]
        assert rpc(worker, storage, "chat_result_delivery_receipt", **{
            **retry["chatDelivery"], "format": "omni-chat-result-delivery-receipt"})["retired"] is True
        assert sha256(path.read_bytes()).hexdigest() == seal
    finally:
        worker.shutdown({}, None)


@pytest.mark.parametrize("fail_reply_checkpoint", [False, True])
def test_admitted_connected_worker_consumes_a_real_queued_window_once(selected_minis, fail_reply_checkpoint, monkeypatch):
    storage, policy, _, _, roots = selected_minis
    path = storage / "engine" / "brain.json"
    worker = Worker()
    try:
        brain = _load(worker, storage, policy, roots[path], learning=True)
        brain.config.online_steps = 1
        receipt, _, _ = brain._admit_connected_mini_text_input("hi", "queued-connected-training", defer_slow_learning=True)
        pending, = brain.pending_chat_slow_learning
        before, prior = brain.parameter_checksum(), sha256(path.read_bytes()).hexdigest()
        if fail_reply_checkpoint:
            from omni_core import mini_connected_application as application

            real_write = application.atomic_write_json

            def fail_root(destination, value):
                if destination == path:
                    assert brain._mini_connected_cortex.learned_checksum() != before
                    raise OSError("fixture refused learning Root write")
                return real_write(destination, value)

            with monkeypatch.context() as inject:
                inject.setattr(application, "atomic_write_json", fail_root)
                with pytest.raises(OSError, match="refused learning Root"):
                    rpc(worker, storage, "consolidate_chat_learning", jobId=receipt["slowJobId"], onlineLearning=True)
            assert brain._mini_connected_mount.retiring and sha256(path.read_bytes()).hexdigest() == prior
            rpc(worker, storage, "unload")
            brain = _load(worker, storage, policy, prior, learning=True)
            assert brain.parameter_checksum() == before and brain.pending_chat_slow_learning == [pending]
        learned = rpc(worker, storage, "consolidate_chat_learning", jobId=receipt["slowJobId"], onlineLearning=True)
        assert learned["processed"] and learned["jobComplete"] and learned["replayTargetsVisited"] == 3
        assert learned["jobId"] == pending["jobId"] and learned["corticalParametersUpdated"]
        after, seal = brain.parameter_checksum(), sha256(path.read_bytes()).hexdigest()
        assert after != before and seal != prior and not brain.pending_chat_slow_learning
        steps = brain.counters["training_steps"]
        assert steps > 0
        rpc(worker, storage, "unload")
        brain = _load(worker, storage, policy, seal, learning=True)
        assert brain.parameter_checksum() == after and brain.counters["training_steps"] == steps
        again = rpc(worker, storage, "consolidate_chat_learning", jobId=receipt["slowJobId"], onlineLearning=True)
        assert again["idempotent"] and not again["processed"] and after == brain.parameter_checksum()
        assert sha256(path.read_bytes()).hexdigest() == seal
    finally:
        worker.shutdown({}, None)
