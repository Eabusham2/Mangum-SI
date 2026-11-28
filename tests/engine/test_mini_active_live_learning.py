import base64
import hashlib
import struct

import pytest
import torch

from omni_core.operation_auto_registry import PRIVATE_OPERATION
from omni_core.persistence import read_json
from tests.engine.test_mini_live_image_learning import application
from tests.engine.test_mini_live_av_learning import _frame
from tests.engine.test_mini_live_perception import _packet
from worker import LiveObservationSessionState, RpcFault, Worker, capture_permission_hash


@pytest.mark.parametrize(("modality", "stop"), (("image", "after-ack"), ("audio", "none"), ("image", "before-root"),
    ("video", "none"), ("video", "before-root"), ("video", "after-ack")))
def test_retained_mini_resume_selects_packet_and_cursor_before_ack(application, monkeypatch, modality, stop):
    from omni_core.execution_checkpoint import ExecutionCheckpointStore

    brain_id, storage = application.brain_id, application.storage_path
    engine = application.engine_path
    application.config.best_work_enabled = False
    application.save()
    application.close()
    turn, session_id = "mini-retained-turn", "retained-live-fixture"
    if modality == "image":
        packet = _packet()
        data, settings, mime, device = packet["payload"], packet["settings"], "image/png", "camera"
    elif modality == "video":
        packet = _frame(2)
        data, settings, mime, device = packet["payload"], packet["settings"], packet["mime_type"], "camera"
    else:
        samples = [value for index in range(203) for value in ((index * 701) % 24000 - 12000, (index * 373) % 18000 - 9000)]
        data, settings, mime, device = struct.pack("<406h", *samples), {"sampleRate": 48000, "channels": 2}, "audio/pcm-s16le", "microphone"
    sha = hashlib.sha256(data).hexdigest()
    permission = {"source": device, "granted": True, "scope": "session", "grantedAt": "local-fixture"}
    base = {"brainId": brain_id, "storagePath": str(storage)}
    capture = {**base, "sessionId": session_id, "captureRevision": 1,
        "permissionSha256": capture_permission_hash(permission), "modality": modality, "mimeType": mime,
        "dataBase64": base64.b64encode(data).decode("ascii"), "packetSha256": sha,
        "sequence": 2, "timestampMs": 6.0, "settings": settings}
    following = None
    if modality == "video" and stop == "none":
        extra = _frame(3, "JPEG")
        following = {**capture, "sequence": 3, "timestampMs": 7.0, "mimeType": extra["mime_type"],
            "dataBase64": base64.b64encode(extra["payload"]).decode("ascii"),
            "packetSha256": hashlib.sha256(extra["payload"]).hexdigest()}
    worker = Worker()
    phase = "pause"
    messages, acks, repeats, visible = [], [], [], []

    def dispatch(method, **params):
        return worker.dispatch({"jsonrpc": "2.0", "id": f"fixture-{method}-{phase}", "method": method,
            "accelerationEnabled": False, "params": {**base, **params}})["result"]

    open_inbox = worker.open_live_sensory

    def opened(key, request):
        inbox = open_inbox(key, request)
        if phase in {"learn", "cold"}:
            session = LiveObservationSessionState(session_id, brain_id, (modality,), permission, "neural", [], {},
                "local-fixture", 4096, max_in_flight=3, capture_revision=1)
            worker._observation_sessions[session_id] = session
            inbox.offer({"id": "retained-packet" if phase == "learn" else "duplicate-packet", "params": {"brainId": brain_id, "streamId": turn,
                "operation": "observe_packet", "payload": capture}},
                worker.brains[brain_id].resource_policy.reserve_ram(32768, "retained fixture packet"),
                worker._live_session_binding(session))
            if phase == "learn" and following is not None:
                inbox.offer({"id": "retained-packet-two", "params": {"brainId": brain_id, "streamId": turn,
                    "operation": "observe_packet", "payload": following}},
                    worker.brains[brain_id].resource_policy.reserve_ram(32768, "second retained fixture packet"),
                    worker._live_session_binding(session))
        return inbox

    def request_pause():
        assert worker.dispatch_control({"jsonrpc": "2.0", "id": "pause", "method": "suspend_chat",
            "params": {"brainId": brain_id, "streamId": turn}})["result"]["requested"]

    def receive(message):
        event = message.get("params", {})
        if event.get("type") == "chat-input-accepted":
            messages.append(event["data"]["humanMessageId"])
            if phase == "pause" and modality == "video":
                request_pause()
        if event.get("type") == "chat-token":
            visible.append(event["data"]["delta"])
            if phase == "pause" and modality != "video" and len(visible) == 1:
                request_pause()
        if message.get("id") in {"retained-packet", "retained-packet-two"}:
            root = read_json(engine / "brain.json")
            acks.append((message, root, len(visible)))
            if "result" in message and stop == "after-ack":
                worker._cooperative_cancel.set()  # Interrupt after durable ACK, before the packet's forward step.
        if message.get("id") == "duplicate-packet":
            repeats.append(message)

    monkeypatch.setattr(worker, "_send", receive)
    monkeypatch.setattr(worker, "open_live_sensory", opened)
    try:
        dispatch("load")
        paused = dispatch("chat", input="hi", maxNewTokens=8 if modality == "video" else 4, seed=7, streamId=turn,
            onlineLearning=False, toolObservationWaitMs=0)["resume"]
        old = ExecutionCheckpointStore(engine, brain_id).current(paused["checkpointId"])
        earlier_root = (engine / "brain.json").read_bytes()
        prefix = len(visible)
        phase = "learn"
        if stop == "before-root":
            native_store = worker.brains[brain_id].state_store
            stage = native_store.stage_generation

            def stage_and_stop(*args, **kwargs):
                replacement = stage(*args, **kwargs)
                worker._cooperative_cancel.set()
                return replacement

            monkeypatch.setattr(native_store, "stage_generation", stage_and_stop)
        try:
            reply = dispatch("resume_chat", checkpointId=paused["checkpointId"], streamId=turn)
        except RpcFault as error:
            assert stop != "none" and error.code == -32800
            reply = None
        ack, selected, at_ack = acks[0]
        assert len(acks) == (2 if following is not None else 1)
        if stop == "before-root":
            assert ack["error"]["data"]["effectDisposition"] == "not-selected"
            assert ack["error"]["data"]["packetCommitted"] is False
            assert (engine / "brain.json").read_bytes() == earlier_root and selected["native_execution"] == old
            assert reply is None and len(visible) == prefix
            if modality == "video":
                frame_owner = worker.brains[brain_id]._mini_neural_live_video_windows
                assert session_id not in frame_owner._sessions and not frame_owner._retired
            dispatch("unload")
            phase = "retry-original"
            assert dispatch("instance_status")["resume"] == paused
            dispatch("load")
            assert not any(entry.get("kind") == "chat-live-sensory-observed" for entry in worker.brains[brain_id].traces)
            reply = dispatch("resume_chat", checkpointId=paused["checkpointId"], streamId=turn)
            assert reply["turnCommitted"] and "".join(visible).strip() == reply["text"]
            assert dispatch("chat_result_delivery_receipt", **{
                **reply["chatDelivery"], "format": "omni-chat-result-delivery-receipt"})["retired"]
            return
        assert "result" in ack, ack
        assert at_ack == prefix
        cursor = selected["native_execution"]
        assert cursor["checkpointId"] != old["checkpointId"]
        assert cursor["frontier"]["sampledTokens"] == old["frontier"]["sampledTokens"]
        assert cursor["binding"]["mutable"] == selected["mutable_state"] and cursor["binding"]["miniSource"] == selected["mini_application_checkpoint"]
        if modality == "video":
            assert ack["result"]["observation"]["perception"]["frameSequences"] == [2]
        if following is not None:
            second, selected, _ = acks[1]
            assert second["result"]["observation"]["perception"]["frameSequences"] == [2, 3]
            assert second["result"]["observation"]["assemblyId"] == ack["result"]["observation"]["assemblyId"]
            assert selected["native_execution"]["checkpointId"] != cursor["checkpointId"]
            cursor = selected["native_execution"]
        if stop == "after-ack":
            assert reply is None and len(visible) == prefix
            dispatch("unload")
            phase = "cold"
            assert dispatch("instance_status")["resume"]["checkpointId"] == cursor["checkpointId"]
            dispatch("load")
            reply = dispatch("resume_chat", checkpointId=cursor["checkpointId"], streamId=turn)
            (repeat,) = repeats
            repeat_error = repeat["error"]
            # A reply that naturally finishes on the restored forward can
            # retire its inbox before reading another frame. Either outcome
            # must preserve the single selected trace below.
            assert (repeat_error.get("data", {}).get("effectDisposition") == "already-committed"
                    or repeat_error == {"code": -32800, "message": "capture-turn-retired"}), repeat_error
        assert ExecutionCheckpointStore(engine, brain_id).current(cursor["checkpointId"])["status"] == "completed"
        used = reply["trace"]["sensory_observations_used"]
        assert [item["observationId"] for item in used if item["nativeDecodingUsed"]] == [
            message["result"]["sensoryBinding"]["observationId"] for message, *_ in acks]
        learned = [entry["liveSensory"]["packetSha256"] for entry in worker.brains[brain_id].traces
            if entry.get("kind") == "chat-live-sensory-observed"]
        assert learned == ([sha] if following is None else [sha, following["packetSha256"]])
        assert len(messages) == 1 and "".join(visible).strip() == reply["text"]
        assert dispatch("chat_result_delivery_receipt", **{
            **reply["chatDelivery"], "format": "omni-chat-result-delivery-receipt"})["retired"]
    finally:
        worker.shutdown({}, None)


@pytest.mark.parametrize("stop_cut", ("after-ack", "after-staging", "complete"))
def test_active_mini_live_packet_is_selected_once_before_stop_and_cold_retry(application, monkeypatch, stop_cut):
    brain_id, storage = application.brain_id, application.storage_path
    root = application.engine_path / "brain.json"
    if stop_cut == "after-ack":
        application.memory.learn("hi", kind="knowledge", source="local-fixture")
        application.save()
    application.close()
    turn, session_id = "mini-live-active-turn", "active-live-fixture"
    packet = _packet()
    sha = hashlib.sha256(packet["payload"]).hexdigest()
    trace_id = hashlib.sha256("\0".join(("omni-mini-active-live-sensory-v1", brain_id, turn, session_id, "1", "2")).encode()).hexdigest()
    permission = {"source": "camera", "granted": True, "scope": "session", "grantedAt": "local-fixture"}
    base = {"brainId": brain_id, "storagePath": str(storage)}
    capture = {**base, "sessionId": session_id, "captureRevision": 1,
        "permissionSha256": capture_permission_hash(permission), "modality": "image", "mimeType": "image/png",
        "dataBase64": base64.b64encode(packet["payload"]).decode("ascii"), "packetSha256": sha,
        "sequence": 2, "timestampMs": 6.0, "settings": packet["settings"]}
    chat = dict(input="hi", maxNewTokens=2, seed=7, streamId=turn, onlineLearning=False, toolObservationWaitMs=0)
    worker = Worker()
    acks, selected, private_tests, input_boundary = [], [], [], []
    attempt = 0

    def dispatch(method, **params):
        return worker.dispatch({"jsonrpc": "2.0", "id": f"fixture-{method}-{attempt}", "method": method,
            "params": {**base, **params}})["result"]

    def fresh_session():
        worker._observation_sessions[session_id] = LiveObservationSessionState(session_id, brain_id,
            ("image",), permission, "neural", [], {}, "local-fixture", 4096, capture_revision=1)

    def receive(message):
        brain = worker.brains[brain_id]
        if message.get("params", {}).get("type") == "chat-input-accepted":
            inbox = worker._live_sensory[(brain_id, turn)]
            session = worker._observation_sessions[session_id]
            def offer(identifier, payload):
                inbox.offer({"id": identifier, "params": {"brainId": brain_id, "streamId": turn,
                    "operation": "observe_packet", "payload": payload}},
                    brain.resource_policy.reserve_ram(32768, "actual fixture capture request"),
                    worker._live_session_binding(session))

            offer("capture-rpc", capture)
            if attempt:
                offer("changed-capture-rpc", {**capture, "settings": {**capture["settings"], "resolutionMode": "custom"}})
            if not attempt:
                prior = root.read_bytes()
                input_boundary.append((prior, brain.parameter_checksum(), brain.memory_lifecycle.cycle))
                if stop_cut == "after-staging":
                    stage = brain.state_store.stage_generation

                    def stage_then_stop(*args, **kwargs):
                        pointer = stage(*args, **kwargs)
                        assert any(trace.get("id") == trace_id for trace in brain.traces)
                        worker._cooperative_cancel.set()
                        return pointer

                    monkeypatch.setattr(brain.state_store, "stage_generation", stage_then_stop)
                flag = PRIVATE_OPERATION.set(True)
                try:
                    with pytest.raises(RuntimeError, match="private operation"):
                        worker.drain_live_sensory(inbox, brain, brain, None, 0, next(iter(brain.memory.assembly_by_id)))
                finally:
                    PRIVATE_OPERATION.reset(flag)
                assert inbox.has_pending() and root.read_bytes() == prior
                private_tests.append(True)
        if message.get("id") not in {"capture-rpc", "changed-capture-rpc"}:
            return
        acks.append(message)
        if attempt == 0 and "result" in message:
            receipt = brain.conversation.payload_by_id("trace", trace_id)["liveSensory"]
            checkpoint = read_json(root)
            entry = brain.conversation.entry_reference("trace", trace_id)
            assert entry["sequence"] <= checkpoint["conversation"]["headSequence"]
            assert receipt["turnId"] == turn and receipt["packetSha256"] == sha
            assert receipt["observationId"] == message["result"]["sensoryBinding"]["observationId"]
            assert receipt["episodeAssemblyId"] in brain.memory.assembly_by_id
            assert len(brain.memory.assemblies) == 1  # The original conversation episode, not a second brain/assembly.
            assert brain.memory_lifecycle.cycle > input_boundary[0][2]
            selected.append((checkpoint["mutable_state"], receipt, brain.parameter_checksum(), brain.memory_lifecycle.cycle,
                             brain.working_memory[-1].clone()))
            if stop_cut == "after-ack":
                worker._cooperative_cancel.set()  # Turn Stop after ACK, before reply finalization.

    monkeypatch.setattr(worker, "_send", receive)
    try:
        dispatch("load")
        fresh_session()
        if stop_cut == "complete":
            reply = dispatch("chat", **chat)
            assert reply["turnCommitted"] and len(acks) == len(selected) == 1
            used, = reply["trace"]["sensory_observations_used"]
            assert used["nativeDecodingUsed"] and used["observationId"] == selected[0][1]["observationId"]
            assert dispatch("chat_result_delivery_receipt", **{
                **reply["chatDelivery"], "format": "omni-chat-result-delivery-receipt"})["retired"]
            dispatch("unload")
            dispatch("load")
            assert worker.brains[brain_id].conversation.payload_by_id("trace", trace_id)["liveSensory"] == selected[0][1]
            return
        with pytest.raises(RpcFault, match="cancelled") as stopped:
            dispatch("chat", **chat)
        assert stopped.value.code == -32800
        assert private_tests == [True] and len(acks) == 1
        if stop_cut == "after-staging":
            assert not selected and acks[0]["error"]["data"]["packetCommitted"] is False
            assert acks[0]["error"]["data"]["effectDisposition"] == "not-selected"
            prior, checksum, cycle = input_boundary[0]
            assert root.read_bytes() == prior
            brain = worker.brains[brain_id]
            assert brain._native_execution_restore_required
            with pytest.raises(RuntimeError, match="reload"):
                brain.save()
            dispatch("unload")
            dispatch("load")
            recovered = worker.brains[brain_id]
            assert recovered.parameter_checksum() == checksum and recovered.memory_lifecycle.cycle == cycle
            assert recovered.conversation.payload_by_id("trace", trace_id) is None
            assert not any(item["kind"] == "live-observation" for item in recovered.events.recent())
            return
        assert len(selected) == 1
        pointer, receipt, checksum, cycle, sensory_working = selected[0]
        assert read_json(root)["mutable_state"] == pointer
        dispatch("unload")
        dispatch("load")
        brain = worker.brains[brain_id]
        assert brain.conversation.payload_by_id("trace", trace_id)["liveSensory"] == receipt
        assert brain.parameter_checksum() == checksum and brain.memory_lifecycle.cycle == cycle
        assert torch.equal(brain.working_memory[-1], sensory_working)
        attempt = 1
        fresh_session()  # A cold transport lost its original volatile sequence cursor.
        reply = dispatch("chat", **chat)
        assert reply["turnCommitted"] and len(acks) == 3
        assert dispatch("chat_result_delivery_receipt", **{
            **reply["chatDelivery"], "format": "omni-chat-result-delivery-receipt"})["retired"]
        assert acks[1]["error"]["data"]["packetCommitted"] is True
        assert acks[1]["error"]["data"]["effectDisposition"] == "already-committed"
        assert acks[2]["error"]["data"]["effectDisposition"] == "not-started"
        assert "different packet evidence" in acks[2]["error"]["message"]
        observations = [item for item in brain.events.recent() if item["kind"] == "live-observation"]
        assert len(observations) == 1 and observations[0]["payload"]["packetSha256"] == sha
        assert brain.conversation.payload_by_id("trace", trace_id)["liveSensory"] == receipt
    finally:
        worker.shutdown({}, None)
