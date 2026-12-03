"""Connected Mini turn admissions, deferred learning, and exact replay."""

from hashlib import sha256

import pytest

from omni_core.brain import ChatGenerationCancelled
from omni_core.mini_connected_adoption import MiniConnectedLoadPlan, admit_mini_connected_load
from omni_core.offload import MIB
from tests.engine.test_mini_connected_sources import parents
from tests.engine.test_mini_connected_worker import rpc, selected_minis
from worker import RpcFault, Worker


def _load(worker, storage, policy, seal, *, learning=False):
    plan = MiniConnectedLoadPlan(policy, seal, cpu_hot_bytes=2 * MIB, resident_bytes=(16 if learning else 1) * MIB,
        scratch_bytes=(8 if learning else 1) * MIB, tile_bytes=MIB, page_tokens=2)
    with admit_mini_connected_load(worker, storage, plan):
        rpc(worker, storage, "load")
    return worker.brains[storage.name]


def test_connected_chat_input_is_learned_and_committed_once_across_reload(selected_minis):
    storage, policy, _, _, roots = selected_minis
    path = storage / "engine" / "brain.json"
    turn, text = "joined-input-turn", "moss near clear water"
    worker = Worker()
    try:
        brain = _load(worker, storage, policy, roots[path])
        before = brain.parameter_checksum()
        receipt, message, experience = brain._admit_connected_mini_text_input(text, turn)
        assert receipt["committed"] and receipt["turnId"] == turn and message["content"] == text
        assert receipt["inputSha256"] == sha256(text.encode()).hexdigest()
        assert {row["regionId"] for row in receipt["miniRegionalAdmissions"]} == {"mini-region-0", "mini-region-1"}
        assert experience["idea"].shape == (1, 80) and experience["assemblies_created"] > 0
        learned = brain.parameter_checksum()
        assert learned != before
        seal = sha256(path.read_bytes()).hexdigest()
        assert seal != roots[path]
        rpc(worker, storage, "unload")
        brain = _load(worker, storage, policy, seal)
        assert brain.parameter_checksum() == learned
        for selected in receipt["miniRegionalAdmissions"]:
            owner = dict(brain.memory.iter_memories())[selected["regionId"]]
            assert selected["assemblyId"].split("/", 1)[1] in owner.assembly_by_id
        retry, restored_message, restored = brain._admit_connected_mini_text_input(text, turn)
        assert retry == receipt and restored_message == message
        assert restored["memory_settling"]["previouslyAdmittedInput"]
        assert brain.parameter_checksum() == learned and sha256(path.read_bytes()).hexdigest() == seal
        assert brain.conversation.counts()["messageCount"] == 1
        with pytest.raises(ValueError, match="identity conflicts"):
            brain._admit_connected_mini_text_input("different source", turn)
        assert all(sha256(file.read_bytes()).hexdigest() == digest for file, digest in roots.items() if file != path)
    finally:
        worker.shutdown({}, None)


def test_connected_chat_input_partial_region_failure_never_selects_the_candidate(selected_minis, monkeypatch):
    storage, policy, _, _, roots = selected_minis
    path = storage / "engine" / "brain.json"
    turn, text = "partial-input-turn", "chalk in a garden"
    worker = Worker()
    try:
        brain = _load(worker, storage, policy, roots[path])
        original = brain.parameter_checksum()
        first, second = tuple(memory for _, memory in brain.memory.iter_memories())
        count = len(first.assemblies)

        def fail(*_args, **_kwargs):
            assert len(first.assemblies) > count  # A genuine first owner already learned.
            raise InterruptedError("stop before second regional publication")

        monkeypatch.setattr(second, "learn", fail)
        with pytest.raises(InterruptedError, match="second regional"):
            brain._admit_connected_mini_text_input(text, turn)
        assert brain._mini_connected_mount.retiring
        assert sha256(path.read_bytes()).hexdigest() == roots[path]
        rpc(worker, storage, "unload")
        brain = _load(worker, storage, policy, roots[path])
        assert brain.parameter_checksum() == original
        assert brain.conversation.counts()["messageCount"] == 0
        assert brain._accepted_input_receipt(turn, sha256(text.encode()).hexdigest()) is None
    finally:
        worker.shutdown({}, None)


def test_normal_chat_ack_commits_connected_input_before_stop(selected_minis):
    storage, policy, _, _, roots = selected_minis
    path = storage / "engine" / "brain.json"
    turn, text = "ordinary-ack-turn", "clay in soft rain"
    worker = Worker()
    acknowledgements = []

    def stream(kind, value):
        if kind == "input-accepted":
            acknowledgements.append(value)
        assert kind != "token", "Stop should end the turn before decoding"

    try:
        brain = _load(worker, storage, policy, roots[path])
        with pytest.raises(ChatGenerationCancelled):
            brain.chat(text, turn_id=turn, seed=7, max_new_tokens=1, stream_callback=stream,
                       cancel_check=lambda: bool(acknowledgements))
        assert len(acknowledgements) == 1 and acknowledgements[0]["committed"]
        seal = sha256(path.read_bytes()).hexdigest()
        assert seal != roots[path] and not brain._mini_connected_mount.retiring
        rpc(worker, storage, "unload")
        reloaded = _load(worker, storage, policy, seal)
        assert reloaded._accepted_input_receipt(turn, sha256(text.encode()).hexdigest()) == acknowledgements[0]
        assert reloaded.conversation.counts()["messageCount"] == 1
        neurons = [(row, owner.effective_activation(row))
            for _, owner in reloaded.memory.iter_memories() for row in owner.neurons.values()]
        assert neurons
        organic = reloaded._organic_state()
        assert organic["sampledNeurons"] == len(neurons) and not organic["activityEstimated"]
        assert organic["activeFraction"] == sum(activity >= .1 for _, activity in neurons) / len(neurons)
        assert organic["uncertainty"] == pytest.approx(sum(float(row["uncertainty"]) for row, _ in neurons) / len(neurons))
    finally:
        worker.shutdown({}, None)


@pytest.mark.parametrize("before_reply_root", [False, True])
def test_normal_connected_chat_generates_saves_and_replays_the_original_reply(selected_minis, before_reply_root, monkeypatch):
    storage, policy, _, _, roots = selected_minis
    path = storage / "engine" / "brain.json"
    worker = Worker()
    events, actual_logits = [], []
    from omni_core import mini_connected_application as application

    def on_forward(_module, _inputs, output):
        if "input-accepted" in events:
            actual_logits.append(output["logits"].shape[-1])

    try:
        brain = _load(worker, storage, policy, roots[path])
        brain.config.online_learning = brain.config.best_work_enabled = False
        turn = {"turn_id": "joined-native-reply", "seed": 7, "max_new_tokens": 1,
                "stream_callback": lambda kind, _: events.append(kind)}
        if before_reply_root:
            original_write = application.atomic_write_json

            def fail_reply_only(target, value):
                if target == path and "input-accepted" in events:
                    raise OSError("fixture reply Root write refused")
                return original_write(target, value)

            with monkeypatch.context() as inject:
                inject.setattr(application, "atomic_write_json", fail_reply_only)
                with pytest.raises(OSError, match="reply Root write refused"):
                    brain.chat("hi", **turn)
            assert brain._mini_connected_mount.retiring and events.count("input-accepted") == 1
            selected_input = sha256(path.read_bytes()).hexdigest()
            assert selected_input != roots[path]
            rpc(worker, storage, "unload")
            brain = _load(worker, storage, policy, selected_input)
            brain.config.online_learning = brain.config.best_work_enabled = False
            assert brain.conversation.counts()["messageCount"] == 1
            events.clear()
        with brain.decoder.register_forward_hook(on_forward):
            first = brain.chat("hi", **turn)
        assert events.count("input-accepted") == 1 and actual_logits and all(size == 261 for size in actual_logits)
        assert first["turnCommitted"] is True and not first["noReply"] and first["message"]["content"]
        accounting = first["runtimeCard"]["parameterAccounting"]
        assert first["runtimeCard"]["scale"]["regionalDimensions"] == [32, 48]
        assert accounting["miniReferenceBitsPerWeight"] == .30 and accounting["packedTernaryParameters"] == 0
        assert accounting["packedLearnedStateBytes"] > 0 and first["metrics"]["messages"] == 2
        selected = sha256(path.read_bytes()).hexdigest()
        digest = brain.parameter_checksum()
        rpc(worker, storage, "unload")
        brain = _load(worker, storage, policy, selected)
        def no_more_inference(*_):
            pytest.fail("cold completed retry re-entered native generation")

        with brain.decoder.register_forward_hook(no_more_inference):
            retry = brain.chat("hi", turn_id="joined-native-reply", seed=12, max_new_tokens=2)
        assert retry["idempotentCompletion"] and not retry["actions"]
        assert retry["message"] == first["message"] and retry["turnReceipt"] == first["turnReceipt"]
        assert retry["trace"] == first["trace"]
        event = brain.events.recent(1)[0]
        assert event["kind"] == "chat-mutation" and event["payload"]["traceId"] == first["trace"]["id"]
        assert brain.parameter_checksum() == digest and sha256(path.read_bytes()).hexdigest() == selected
        assert brain.conversation.counts()["messageCount"] == 2
    finally:
        worker.shutdown({}, None)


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
