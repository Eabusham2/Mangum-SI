from base64 import b64encode
from hashlib import sha256
from io import BytesIO

import pytest
from PIL import Image

from live_sensory_queue import capture_permission_hash
from tests.engine.test_mini_connected_file_media import _load_no_spill
from tests.engine.test_mini_connected_sources import parents
from tests.engine.test_mini_connected_worker import rpc, selected_minis
from worker import RpcFault, Worker


def test_connected_capture_selects_two_real_frames_and_retires_raw_window(selected_minis, tmp_path):
    storage, policy, _, _, old = selected_minis
    root = storage / "engine/brain.json"
    lesson = tmp_path / "original-video.gif"
    colors = ((22, 139, 44), (240, 31, 70))
    with Image.new("RGB", (8, 8), colors[0]) as first, Image.new("RGB", (8, 8), colors[1]) as second:
        first.save(lesson, save_all=True, append_images=[second], duration=[35, 60])
    worker = Worker()
    permission = {"source": "camera", "granted": True, "scope": "session", "grantedAt": "2026-10-01T12:00:00Z"}
    registered = dict(sessionId="real-visual-session", modalities=["video"], permission=permission, retention="neural",
                      capture={"width": 8, "height": 8, "revision": 0}, maxPacketBytes=4096, maxInFlight=1)
    try:
        brain = _load_no_spill(worker, storage, policy, old[root])
        with pytest.raises(RpcFault, match="trained"):
            rpc(worker, storage, "start_observation", **registered)
        rpc(worker, storage, "ingest", path=str(lesson), name=lesson.name, kind="video", policy="encode",
            contentHash=sha256(lesson.read_bytes()).hexdigest(), transactionKey=sha256(b"local video lesson").hexdigest())
        started = rpc(worker, storage, "start_observation", **registered)
        assert started["capabilities"]["videoNeural"] is True and started["lastSequence"] == -1
        packets = []
        for index, color in enumerate(colors):
            with Image.new("RGB", (8, 8), color) as image, BytesIO() as encoded:
                image.save(encoded, "JPEG")
                raw = encoded.getvalue()
            packets.append(dict(sessionId=started["id"], modality="video", mimeType="image/jpeg", sequence=index,
                timestampMs=300 + index * 20, captureRevision=0, permissionSha256=capture_permission_hash(permission),
                packetSha256=sha256(raw).hexdigest(), dataBase64=b64encode(raw).decode("ascii"), settings={"width": 8, "height": 8}))
        with pytest.raises(RpcFault, match="checksum"):
            rpc(worker, storage, "observe_packet", **{**packets[0], "packetSha256": "0" * 64})
        before = sha256(root.read_bytes()).hexdigest()
        initial = rpc(worker, storage, "observe_packet", **packets[0])
        selected = rpc(worker, storage, "observe_packet", **packets[1])
        proof, observation = selected["connectedMiniCapture"], selected["observation"]
        assert initial["observation"]["perception"]["frameSequences"] == [0]
        assert observation["perception"]["frameSequences"] == [0, 1]
        assert observation["perception"]["temporalPadding"] == "none" and observation["rawPacketStored"] is False
        assert observation["assemblyId"] == initial["observation"]["assemblyId"]
        assert proof["selectedRootSha256"] == sha256(root.read_bytes()).hexdigest() != before
        with pytest.raises(RpcFault, match="sequence"):
            rpc(worker, storage, "observe_packet", **packets[1])
        def stop(**flags):
            payload = {"brainId": storage.name, "storagePath": str(storage), "sessionId": started["id"], **flags}
            return worker.dispatch_control({"jsonrpc": "2.0", "id": "visual-stop", "method": "enqueue_live_observation",
                "params": {"brainId": storage.name, "streamId": started["id"], "operation": "stop_observation", "payload": payload}})["result"]

        assert stop(retireOnly=True)["state"] == "stopping"
        acknowledged = stop()
        assert acknowledged["state"] == "stopped" and stop() == acknowledged
        assert not worker._observation_sessions and brain._mini_connected_visual_owner.video is None
        rpc(worker, storage, "unload")
        cold = _load_no_spill(worker, storage, policy, proof["selectedRootSha256"])
        trace = cold.conversation.payload_by_id("trace", proof["receiptId"])
        assert trace["kind"] == "connected-mini-live-visual" and trace["capture"]["packetSha256"] == packets[1]["packetSha256"]
        assert trace["capture"]["observation"]["perception"]["frameSequences"] == [0, 1]
        assert "dataBase64" not in repr(trace) and all(packet["dataBase64"] not in repr(trace) for packet in packets)
        assert all(sha256(path.read_bytes()).hexdigest() == digest for path, digest in old.items() if path != root)
    finally:
        worker.shutdown({}, None)


def test_working_snapshot_and_temporary_resolution_leave_the_learned_root_unchanged(selected_minis, tmp_path):
    storage, policy, _, _, old = selected_minis
    root = storage / "engine/brain.json"
    lesson = tmp_path / "working-snapshot-lesson.gif"
    colors = ((34, 121, 53), (233, 27, 85))
    with Image.new("RGB", (8, 8), colors[0]) as first, Image.new("RGB", (8, 8), colors[1]) as second:
        first.save(lesson, save_all=True, append_images=[second], duration=[35, 60])
    worker = Worker()
    permission = {"source": "screen", "granted": True, "scope": "session", "grantedAt": "2026-10-01T12:00:00Z"}
    session_id, control_id = "working-screen", "explicit-working-snapshot"
    requested = {"resolutionMode": "current", "burstCount": 2, "intervalMs": 250}
    control = {"id": control_id, "sessionId": session_id, "source": "human", "kind": "snapshot", "temporary": True,
        "createdAt": "2026-10-01T12:01:00Z", "updatedAt": "2026-10-01T12:01:00Z", "state": "requested", "requested": requested}
    actual = {**requested, "mode": "auto", "width": 8, "height": 8, "fps": 4, "revision": 0}
    try:
        brain = _load_no_spill(worker, storage, policy, old[root])
        rpc(worker, storage, "ingest", path=str(lesson), name=lesson.name, kind="video", policy="encode",
            contentHash=sha256(lesson.read_bytes()).hexdigest(), transactionKey=sha256(b"working snapshot lesson").hexdigest())
        started = rpc(worker, storage, "start_observation", sessionId=session_id, modalities=["video"], permission=permission,
            retention="working", capture={"width": 8, "height": 8, "fps": 4, "revision": 0}, maxPacketBytes=4096, maxInFlight=1)
        assert started["capabilities"]["fixedCurrentSnapshotBurst"] is True
        original = root.read_bytes()
        before = sha256(original).hexdigest()
        ready = rpc(worker, storage, "resolve_observation_control", sessionId=session_id, control=control)
        assert ready["format"] == "omni-mini-connected-working-snapshot-control"
        assert ready["unchangedRootSha256"] == before and ready["acceptedFrames"] == 0
        with pytest.raises(RpcFault, match="until all"):
            rpc(worker, storage, "resolve_observation_control", sessionId=session_id, control={**control, "state": "applied", "actual": actual})
        digest = "0" * 64
        for index, color in enumerate(colors):
            with Image.new("RGB", (8, 8), color) as image, BytesIO() as encoded:
                image.save(encoded, "JPEG")
                raw = encoded.getvalue()
            content = sha256(raw).hexdigest()
            params = dict(sessionId=session_id, modality="video", mimeType="image/jpeg", sequence=index,
                timestampMs=500 + 250 * index, captureRevision=0, permissionSha256=capture_permission_hash(permission),
                packetSha256=content, dataBase64=b64encode(raw).decode("ascii"), settings={"width": 8, "height": 8})
            if index == 0:
                with pytest.raises(RpcFault, match="active Working-only snapshot"):
                    rpc(worker, storage, "observe_packet", **params)
            params["settings"].update(observationControlId=control_id, burstIndex=index, burstCount=2, resolutionMode="current")
            captured = rpc(worker, storage, "observe_packet", **params)
            observation, proof = captured["observation"], captured["connectedMiniCapture"]
            assert observation["burstIndex"] == index and observation["assemblyId"] is None
            assert observation["rawPacketStored"] is False and proof["unchangedRootSha256"] == before and proof["packetCommitted"] is False
            assert brain.conversation.entry_reference("trace", proof["receiptId"]) is None
            digest = sha256(f"{digest}\0{proof['receiptId']}\0{content}".encode("ascii")).hexdigest()
        settled = rpc(worker, storage, "resolve_observation_control", sessionId=session_id, control={**control, "state": "applied", "actual": actual})
        assert settled["unchangedRootSha256"] == before and settled["acceptedFrames"] == 2 and settled["framesSha256"] == digest
        for phase in ("requested", "applied"):
            key = sha256(f"omni-mini-connected-snapshot-control\0{storage.name}\0{session_id}\0{control_id}\0{phase}".encode()).hexdigest()
            assert brain.conversation.entry_reference("trace", key) is None
        assert root.read_bytes() == original
        owner = brain._mini_connected_visual_owner
        assert owner.snapshot_burst is None and owner.working_carry is not None
        assert started["capabilities"]["measuredConfigure"] is True
        resolution = {"width": 4, "height": 6, "fps": 4, "mode": "auto", "durationMs": 5000}
        resize = {**control, "id": "working-resolution", "kind": "configure", "requested": resolution}
        with pytest.raises(RpcFault, match="preserves capture mode"):
            rpc(worker, storage, "resolve_observation_control", sessionId=session_id,
                control={**resize, "requested": {**resolution, "mode": "motion"}})
        ready = rpc(worker, storage, "resolve_observation_control", sessionId=session_id, control=resize)
        assert ready["format"] == "omni-mini-connected-working-capture-configure" and ready["unchangedRootSha256"] == before
        applied = rpc(worker, storage, "resolve_observation_control", sessionId=session_id,
            control={**resize, "state": "applied", "actual": {**resolution, "revertToRevision": 0, "revision": 1}})
        assert applied["geometry"] == {"width": 4, "height": 6, "fps": 4, "mode": "auto"} and applied["captureRevision"] == 1
        assert owner.video is None and owner.working_carry is not None  # Previous raw frames do not cross the new shape.
        with Image.new("RGB", (4, 6), colors[0]) as image, BytesIO() as encoded:
            image.save(encoded, "JPEG")
            raw = encoded.getvalue()
        packet = dict(sessionId=session_id, modality="video", mimeType="image/jpeg", sequence=2,
            timestampMs=1000, captureRevision=1, permissionSha256=capture_permission_hash(permission),
            packetSha256=sha256(raw).hexdigest(), dataBase64=b64encode(raw).decode("ascii"), settings={"width": 4, "height": 6})
        with pytest.raises(RpcFault, match="revision"):
            rpc(worker, storage, "observe_packet", **{**packet, "captureRevision": 0})
        resized = rpc(worker, storage, "observe_packet", **packet)
        assert resized["observation"]["perception"]["frameSequences"] == [2]
        assert resized["connectedMiniCapture"]["unchangedRootSha256"] == before
        reverted = rpc(worker, storage, "resolve_observation_control", sessionId=session_id,
            control={**resize, "state": "reverted", "actual": {"width": 8, "height": 8, "fps": 4, "mode": "auto", "revision": 2}})
        assert reverted["unchangedRootSha256"] == before and reverted["captureRevision"] == 2
        assert (owner.width, owner.height, owner.snapshot_mode, owner.snapshot_fps) == (8, 8, "auto", 4)
        assert owner.configure_control is None and owner.video is None and root.read_bytes() == original
        assert rpc(worker, storage, "stop_observation", sessionId=session_id)["state"] == "stopped"
        assert owner.video is None and owner.working_carry is None and root.read_bytes() == original
    finally:
        worker.shutdown({}, None)
