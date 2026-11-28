import base64
import hashlib
import struct

import pytest

from omni_core.persistence import read_json
from tests.engine.test_mini_live_image_learning import application
from worker import LiveObservationSessionState, RpcFault, Worker, capture_permission_hash


def test_active_stereo_pcm_reconfirms_its_cold_order_and_conditions_the_real_reply(application, monkeypatch):
    brain_id, storage = application.brain_id, application.storage_path
    root = application.engine_path / "brain.json"
    application.close()
    worker = Worker()
    turn, session_id = "mini-active-pcm-turn", "local-stereo-capture"
    permission = {"source": "microphone", "granted": True, "scope": "session", "grantedAt": "fixture-device"}
    base = {"brainId": brain_id, "storagePath": str(storage)}
    chat = dict(input="hi", maxNewTokens=2, seed=7, streamId=turn, onlineLearning=False, toolObservationWaitMs=0)
    playback, responses, receipts = False, {}, {}

    def capture(sequence, timestamp):
        frames = [value for index in range(203) for value in
            ((index * 701 + 281 * sequence) % 24000 - 12000, (index * 373 + 573 * sequence) % 18000 - 9000)]
        data = struct.pack("<406h", *frames)
        return {**base, "sessionId": session_id, "captureRevision": 1, "sequence": sequence, "timestampMs": timestamp,
            "permissionSha256": capture_permission_hash(permission), "modality": "audio", "mimeType": "audio/pcm-s16le",
            "dataBase64": base64.b64encode(data).decode(), "packetSha256": hashlib.sha256(data).hexdigest(),
            "settings": {"sampleRate": 48000, "channels": 2}}

    first = capture(2, 50.0)
    fresh = {**capture(3, 75.0), "captureRevision": 2}

    def dispatch(method, **params):
        request = {"jsonrpc": "2.0", "id": f"active-pcm-{method}-{int(playback)}", "method": method,
            "accelerationEnabled": False, "params": {**base, **params}}
        return worker.dispatch(request)["result"]

    def fresh_session():
        worker._observation_sessions[session_id] = LiveObservationSessionState(session_id, brain_id,
            ("audio",), permission, "neural", [], {}, "fixture-device", 4096, max_in_flight=5, capture_revision=1)

    def offer(brain, identifier, packet, operation="observe_packet"):
        inbox = worker._live_sensory[(brain_id, turn)]
        session = worker._observation_sessions[session_id]
        inbox.offer({"id": identifier, "params": {"brainId": brain_id, "streamId": turn,
            "operation": operation, "payload": packet}},
            brain.resource_policy.reserve_ram(32768, "actual retained stereo PCM request"),
            worker._live_session_binding(session))

    def receive(message):
        brain = worker.brains[brain_id]
        if message.get("params", {}).get("type") == "chat-input-accepted":
            offered = (("first", first),) if not playback else (
                ("duplicate", first),
                ("changed-rate", {**first, "settings": {**first["settings"], "sampleRate": 44100}}),
                ("stale", capture(1, 60.0)),
                ("regressed", capture(3, 40.0)),
            )
            for identifier, packet in offered:
                offer(brain, identifier, packet)
            if playback:
                offer(brain, "configure", {**base, "sessionId": session_id, "control": {"id": "capture-next",
                    "sessionId": session_id, "kind": "configure", "state": "applied", "actual": {"revision": 2}}},
                    "resolve_observation_control")
        name = message.get("id")
        if name == "configure":
            assert message["result"]["recorded"]
            assert worker._observation_sessions[session_id].capture_revision == 2
            offer(brain, "stale-after-configure", {**capture(2, 70.0), "captureRevision": 2})
            offer(brain, "fresh", fresh)
            return
        if name not in {"first", "duplicate", "changed-rate", "stale", "regressed", "stale-after-configure", "fresh"}:
            return
        responses[name] = message
        if "result" in message and name in {"first", "fresh"}:
            response = message["result"]
            observation, binding = response["observation"], response["sensoryBinding"]
            detail = observation["perception"]
            assert (detail["sourceSampleRate"], detail["sourceSampleFrames"], detail["modelSampleRate"],
                    detail["modelSamples"], detail["decodedWindows"]) == (48000, 203, 16000, 68, 2)
            assert detail["wholeInputTraversed"] and detail["nativeSensory"] and not detail["transcriptUsed"]
            assert not observation["rawPacketStored"] and not detail["rawSourceRetained"]
            identifier = hashlib.sha256("\0".join(("omni-mini-active-live-sensory-v1", brain_id, turn, session_id,
                str(binding["captureRevision"]), str(binding["sequence"]))).encode()).hexdigest()
            selected = read_json(root)
            reference = brain.conversation.entry_reference("trace", identifier)
            assert reference["sequence"] <= selected["conversation"]["headSequence"]
            receipt = brain.conversation.payload_by_id("trace", identifier)["liveSensory"]
            assert receipt["observationId"] == binding["observationId"]
            assert receipt["packetSha256"] == observation["packetSha256"] == detail["sourceSha256"]
            receipts[name] = (identifier, receipt)
            if name == "first":
                worker._cooperative_cancel.set()

    monkeypatch.setattr(worker, "_send", receive)
    try:
        dispatch("load")
        fresh_session()
        with pytest.raises(RpcFault) as stopped:
            dispatch("chat", **chat)
        assert stopped.value.code == -32800 and "first" in receipts
        dispatch("unload")
        dispatch("load")
        playback = True
        fresh_session()
        reply = dispatch("chat", **chat)
        assert reply["turnCommitted"]
        assert dispatch("chat_result_delivery_receipt", **{
            **reply["chatDelivery"], "format": "omni-chat-result-delivery-receipt"})["retired"]
        assert responses["duplicate"]["error"]["data"]["effectDisposition"] == "already-committed"
        assert "different packet evidence" in responses["changed-rate"]["error"]["message"]
        assert "error" in responses["stale"] and "sequence" in responses["stale"]["error"]["message"]
        assert "error" in responses["regressed"] and "timestamp" in responses["regressed"]["error"]["message"]
        assert "sequence" in responses["stale-after-configure"]["error"]["message"]
        assert responses["fresh"]["result"]["session"]["lastSequence"] == 3
        assert responses["fresh"]["result"]["session"]["packetsAccepted"] == 1
        used, = reply["trace"]["sensory_observations_used"]
        assert used["nativeDecodingUsed"] and used["observationId"] == receipts["fresh"][1]["observationId"]
        dispatch("unload")
        dispatch("load")
        brain = worker.brains[brain_id]
        assert len(brain.memory.assemblies) >= 1  # The original accepted episode remains authoritative.
        first_receipt, last_receipt = receipts["first"][1], receipts["fresh"][1]
        assert first_receipt["humanMessageId"] == last_receipt["humanMessageId"] == reply["turnReceipt"]["humanMessageId"]
        assert first_receipt["episodeAssemblyId"] == last_receipt["episodeAssemblyId"]
        assert (first_receipt["captureRevision"], last_receipt["captureRevision"]) == (1, 2)
        for identifier, receipt in receipts.values():
            assert brain.conversation.payload_by_id("trace", identifier)["liveSensory"] == receipt
        assert [event["payload"]["sequence"] for event in reversed(brain.events.recent())
                if event["kind"] == "live-observation"] == [2, 3]
    finally:
        worker.shutdown({}, None)
