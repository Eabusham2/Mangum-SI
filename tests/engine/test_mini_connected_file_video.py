from hashlib import sha256
import wave

import pytest
import torch
from PIL import Image

from omni_core.acceleration import acceleration_scope
from tests.engine.test_mini_connected_file_media import _load_no_spill
from tests.engine.test_mini_connected_sources import parents
from tests.engine.test_mini_connected_worker import rpc, selected_minis
from worker import RpcFault, Worker


def _digest(path):
    return sha256(path.read_bytes()).hexdigest()


def _video_owners(brain):
    return tuple(owner for region in brain.decoder.regions
                 for owner in (region.modalities.video.encoder[0].owner, region.modalities.imagination_selector.owner))


def test_connected_gif_visits_real_frames_and_tail_before_atomic_native_root(selected_minis, tmp_path):
    storage, policy, _, _, old = selected_minis
    selected_root = storage / "engine/brain.json"
    source = tmp_path / "three-local-frames.gif"
    frames = [Image.new("RGB", (8, 8), color) for color in ((17, 210, 25), (242, 31, 70), (33, 12, 235))]
    frames[0].save(source, format="GIF", save_all=True, append_images=frames[1:], duration=[40, 80, 60], loop=0)
    for frame in frames:
        frame.close()
    source_sha = _digest(source)
    transaction = sha256(b"one native animated GIF file Encode").hexdigest()
    wire = {"path": str(source), "kind": "video", "policy": "encode", "name": source.name, "contentHash": source_sha,
            "transactionKey": transaction, "idempotencyKey": transaction, "manifestId": "local-video-fixture",
            "manifestHash": "a" * 64, "entryIndex": 0, "epoch": 0, "allowReplay": False, "committedSqliteSnapshot": False}
    worker = Worker()
    try:
        initial = _load_no_spill(worker, storage, policy, old[selected_root])
        prior = initial.parameter_checksum()
        owners = _video_owners(initial)
        revisions = tuple(owner.revision for owner in owners)
        rng = torch.random.get_rng_state().clone()

        with pytest.raises(RpcFault, match="source identity"):
            rpc(worker, storage, "ingest", **{**wire, "contentHash": "0" * 64})
        trailing = tmp_path / "trailing.gif"
        trailing.write_bytes(source.read_bytes() + b";")
        with pytest.raises(RpcFault, match="GIF.*extent"):
            rpc(worker, storage, "ingest", **{**wire, "path": str(trailing), "contentHash": _digest(trailing)})

        thin = tmp_path / "too-tall-for-selected-codec.gif"
        with Image.new("RGB", (10, 65000), (40, 0, 80)) as first, Image.new("RGB", (10, 65000), (0, 80, 40)) as second:
            first.save(thin, format="GIF", save_all=True, append_images=[second], duration=50)
        with pytest.raises(RpcFault, match="GIF frame/receipt extent exceeds") as pressure:
            rpc(worker, storage, "ingest", **{**wire, "path": str(thin), "contentHash": _digest(thin)})
        assert pressure.value.code == -32020
        assert not initial._mini_connected_mount.retiring and _digest(selected_root) == old[selected_root]

        audio = tmp_path / "disabled-audio.wav"
        with wave.open(str(audio), "wb") as writer:
            writer.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            writer.writeframes(b"\x10\0" * 16)
        original = initial.decoder.regions[0].config
        original.audio_enabled = False
        try:
            with pytest.raises(RpcFault, match="enabled.*audio codec"):
                rpc(worker, storage, "ingest", **{**wire, "path": str(audio), "kind": "audio", "contentHash": _digest(audio)})
        finally:
            original.audio_enabled = True
        assert not initial._mini_connected_mount.retiring and _digest(selected_root) == old[selected_root]

        from omni_core.mini_connected_file_video import ingest_mini_connected_video

        with acceleration_scope(False), pytest.raises(InterruptedError, match="video.*stopped"):
            ingest_mini_connected_video(worker, initial, source, source_name=source.name, content_sha256=source_sha,
                transaction_key=transaction, cancelled=lambda: owners[0].revision > revisions[0])
        assert initial._mini_connected_mount.retiring and _digest(selected_root) == old[selected_root]
        rpc(worker, storage, "unload")
        active = _load_no_spill(worker, storage, policy, old[selected_root])
        assert active.parameter_checksum() == prior

        done = rpc(worker, storage, "ingest", **wire)
        assert done["format"] == "omni-mini-connected-file-video" and done["formatVersion"] == 1
        assert done["transactionKey"] == transaction and done["committed"] and not done["idempotentCompletion"]
        assert done["source"]["modality_trained"] is True and done["source"]["parameter_update_steps"] == 2
        assert done["mediaCoverage"] == {"unit": "frames", "windowSize": 2, "windows": 2, "discoveredUnits": 3,
            "processedUnits": 3, "processedFrames": 3, "tailUnits": 1, "tailFrames": 1, "sensoryAssemblies": 6, "complete": True}
        assert done["coverage"]["processedBytes"] == source.stat().st_size and done["coverage"]["processedRecords"] == 1
        assert [(item["regionId"], len(item["windowAssemblyIds"])) for item in done["regionalAssemblies"]] == [("mini-region-0", 2), ("mini-region-1", 2)]
        assert tuple(owner.revision for owner in _video_owners(active)) == tuple(revision + 2 for revision in revisions)
        assert torch.equal(torch.random.get_rng_state(), rng)
        usage = active.working_attention_pager.status()
        assert usage["scratchBudgetBytes"] == usage["spillBytes"] == usage["livePages"] == usage["bytesWritten"] == 0
        assert 0 < usage["peakConnectedVideoResidentActivationBytes"] <= usage["deviceTileBudgetBytes"]
        after, learned = _digest(selected_root), active.parameter_checksum()
        assert after != old[selected_root] and learned != prior and done["selectedRootSha256"] == after

        rpc(worker, storage, "unload")
        cold = _load_no_spill(worker, storage, policy, after)
        sealed = cold.conversation.payload_by_id("trace", done["source"]["id"])
        assert sealed["videoIngestion"]["sourceBytes"] == source.stat().st_size
        assert rpc(worker, storage, "ingest", **wire) == {**done, "idempotentCompletion": True, "duplicate": True}
        assert cold.parameter_checksum() == learned and _digest(selected_root) == after
        assert all(_digest(path) == digest for path, digest in old.items() if path != selected_root)
        assert _digest(source) == source_sha
    finally:
        worker.shutdown({}, None)
