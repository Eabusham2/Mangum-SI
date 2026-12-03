"""Connected Mini file learning and exact ownership for image, audio, and video."""

from hashlib import sha256
import struct
import wave

import pytest
import torch
from PIL import Image

from omni_core.acceleration import acceleration_scope
from omni_core.mini_connected_adoption import MiniConnectedLoadPlan, admit_mini_connected_load
from omni_core.offload import MIB, NeuralStateResourcePause, ResourcePolicy
from omni_core.shared_resource_ledger import SharedResourceLedger
from omni_core.working_attention_paging import WorkingAttentionPager
from tests.engine.test_mini_connected_sources import parents
from tests.engine.test_mini_connected_worker import rpc, selected_minis
from worker import RpcFault, Worker


def _digest(path):
    return sha256(path.read_bytes()).hexdigest()


def _image_owners(brain):
    return tuple(owner for region in brain.decoder.regions
                 for owner in (region.modalities.image.encoder[0].owner, region.modalities.vision.features[0].owner))


def _load_no_spill(worker, storage, policy, seal):
    # Actual managed Load witness for these original regional dimensions.
    plan = MiniConnectedLoadPlan(policy, seal, cpu_hot_bytes=2 * MIB, resident_bytes=278784,
        scratch_bytes=0, tile_bytes=26955776, page_tokens=2)
    with admit_mini_connected_load(worker, storage, plan):
        rpc(worker, storage, "load")
    return worker.brains[storage.name]


def test_resident_image_activations_snapshot_strided_values_and_refuse_an_unadmitted_extent(tmp_path):
    from omni_core.mini_connected_file_media import _image_saved_activations

    ledger = SharedResourceLedger(tmp_path / "isolated-image-escrow.sqlite3")
    policy = ResourcePolicy(tmp_path, shared_ledger=ledger, execution_device="cpu", include_accelerator_memory=False)
    working = WorkingAttentionPager(tmp_path / "working", resident_budget_bytes=128, scratch_budget_bytes=0,
                                    device_tile_budget_bytes=8192, page_tokens=2, resource_policy=policy)
    try:
        image = torch.arange(192, dtype=torch.float32).reshape(3, 8, 8).transpose(1, 2).requires_grad_()
        assert not image.is_contiguous()
        before = image.detach().clone()
        with working.activate(), _image_saved_activations(working):
            loss = image.square().sum()
            assert ledger.status()["ramEscrowBytes"] >= image.numel() * image.element_size()
            with torch.no_grad():
                image.add_(3)
            loss.backward()
        assert torch.equal(image.grad, 2 * before) and ledger.status()["ramEscrowBytes"] == 0

        too_big = torch.ones(4096, dtype=torch.float32, requires_grad=True)
        with pytest.raises(NeuralStateResourcePause, match="selected CPU compute reservation") as refused:
            with working.activate(), _image_saved_activations(working):
                too_big.square()
        assert refused.value.status["requiredResidentActivationBytes"] > 8192
        assert ledger.status()["ramEscrowBytes"] == 0 and working.status()["spillBytes"] == 0
    finally:
        working.close()


def test_native_connected_image_file_selects_one_root_and_cold_retry_does_not_relearn(selected_minis, tmp_path):
    from omni_core.mini_connected_file_media import ingest_mini_connected_image

    storage, policy, _, _, old = selected_minis
    root = storage / "engine/brain.json"
    source = tmp_path / "one-real-image.png"
    Image.frombytes("RGB", (8, 8), bytes((i * 13 + 112) % 256 for i in range(8 * 8 * 3))).save(source, format="PNG")
    source_sha = _digest(source)
    transaction = sha256(b"one authentic encode job").hexdigest()
    worker = Worker()
    try:
        initial = _load_no_spill(worker, storage, policy, old[root])
        start_checksum = initial.parameter_checksum()
        owners = _image_owners(initial)
        start_revisions = tuple(owner.revision for owner in owners)
        rng = torch.random.get_rng_state().clone()

        def ingest(brain, digest=source_sha, **options):
            return ingest_mini_connected_image(worker, brain, source, source_name="bounded real fixture image",
                content_sha256=digest, transaction_key=transaction, **options)

        wire = {"path": str(source), "kind": "image", "policy": "encode", "name": "bounded real fixture image",
                "contentHash": source_sha, "transactionKey": transaction, "idempotencyKey": transaction,
                "epoch": 0, "manifestId": "synthetic-dataset", "manifestHash": "a" * 64, "entryIndex": 0,
                "allowReplay": False, "committedSqliteSnapshot": False, "config": {"architectureChoice": "mini", "device": "cuda"}}
        with pytest.raises(RpcFault, match="source identity"):
            rpc(worker, storage, "ingest", **{**wire, "contentHash": "0" * 64})
        assert not initial._mini_connected_mount.retiring and _digest(root) == old[root]
        with acceleration_scope(False), pytest.raises(InterruptedError, match="image.*stopped"):
            ingest(initial, cancelled=lambda: any(owner.revision != revision for owner, revision in zip(owners, start_revisions)))
        assert initial._mini_connected_mount.retiring and _digest(root) == old[root]
        with pytest.raises(RpcFault, match="retir|mount"):
            rpc(worker, storage, "checkpoint", operationId="would-publish-uncommitted-image")
        rpc(worker, storage, "unload")
        active = _load_no_spill(worker, storage, policy, old[root])
        assert active.parameter_checksum() == start_checksum
        assert tuple(owner.revision for owner in _image_owners(active)) == start_revisions

        result = rpc(worker, storage, "ingest", **wire)
        paging = active.working_attention_pager.status()
        assert paging["residentBudgetBytes"] == 278784 and paging["deviceTileBudgetBytes"] == 26955776
        assert paging["scratchBudgetBytes"] == paging["spillBytes"] == paging["livePages"] == paging["bytesWritten"] == 0
        assert paging["residentBudgetBytes"] < paging["peakConnectedImageResidentActivationBytes"] <= paging["deviceTileBudgetBytes"]
        assert result["committed"] is True and result["idempotentCompletion"] is False
        assert result["transactionKey"] == transaction and result["coverage"]["processedRecords"] == 1
        assert result["coverage"]["complete"] is True
        assert result["source"]["content_hash"] == source_sha and result["source"]["modality_trained"] is True
        assert result["mediaCoverage"]["processedUnits"] == 1 and 0 < result["modalityLoss"] < 100
        assert tuple(owner.revision for owner in _image_owners(active)) == tuple(revision + 1 for revision in start_revisions)
        assert [row["regionId"] for row in result["regionalAssemblies"]] == ["mini-region-0", "mini-region-1"]
        assert all(row["wholeRecordAssemblyId"].startswith(row["regionId"] + "/") for row in result["regionalAssemblies"])
        selected, learned = _digest(root), active.parameter_checksum()
        assert selected != old[root] and learned != start_checksum and result["selectedRootSha256"] == selected
        assert torch.equal(torch.random.get_rng_state(), rng)
        rpc(worker, storage, "unload")
        cold = _load_no_spill(worker, storage, policy, selected)
        retry = rpc(worker, storage, "ingest", **wire)
        assert retry == {**result, "idempotentCompletion": True, "duplicate": True}
        assert cold.parameter_checksum() == learned and _digest(root) == selected
        assert all(_digest(path) == expected for path, expected in old.items() if path != root)
        assert _digest(source) == source_sha
    finally:
        worker.shutdown({}, None)


def _audio_owners(brain):
    return tuple(owner for region in brain.decoder.regions
                 for owner in (region.modalities.audio.encoder[0].owner, region.modalities.imagination_selector.owner))


def test_connected_pcm_file_commits_two_native_windows_including_unpadded_tail_count(selected_minis, tmp_path):
    storage, policy, _, _, old = selected_minis
    root = storage / "engine/brain.json"
    source = tmp_path / "local-source.wav"
    with wave.open(str(source), "wb") as file:
        file.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        file.writeframes(struct.pack("<97h", *((i * 769 + 200) % 24000 - 12000 for i in range(97))))
    source_sha = _digest(source)
    transaction = sha256(b"one connected PCM WAV dataset job").hexdigest()
    wire = {"path": str(source), "kind": "audio", "policy": "encode", "name": "local WAV fixture", "contentHash": source_sha,
            "transactionKey": transaction, "idempotencyKey": transaction, "manifestId": "owned-dataset-fixture",
            "manifestHash": "a" * 64, "entryIndex": 0, "epoch": 0, "allowReplay": False, "committedSqliteSnapshot": False}
    worker = Worker()
    try:
        initial = _load_no_spill(worker, storage, policy, old[root])
        prior = initial.parameter_checksum()
        owners = _audio_owners(initial)
        revisions = tuple(owner.revision for owner in owners)
        rng = torch.random.get_rng_state().clone()
        with pytest.raises(RpcFault, match="source identity"):
            rpc(worker, storage, "ingest", **{**wire, "contentHash": "0" * 64})

        malformed = tmp_path / "uncovered-tail.wav"
        malformed.write_bytes(source.read_bytes() + b"\0\0")
        with pytest.raises(RpcFault, match="canonical.*WAV"):
            rpc(worker, storage, "ingest", **{**wire, "path": str(malformed), "contentHash": _digest(malformed)})
        assert not initial._mini_connected_mount.retiring and _digest(root) == old[root]

        from omni_core.mini_connected_file_audio import ingest_mini_connected_audio

        with acceleration_scope(False), pytest.raises(InterruptedError, match="audio.*stopped"):
            ingest_mini_connected_audio(worker, initial, source, source_name=wire["name"], content_sha256=source_sha,
                transaction_key=transaction, cancelled=lambda: owners[0].revision > revisions[0])
        assert initial._mini_connected_mount.retiring and _digest(root) == old[root]
        rpc(worker, storage, "unload")
        brain = _load_no_spill(worker, storage, policy, old[root])
        assert brain.parameter_checksum() == prior

        result = rpc(worker, storage, "ingest", **wire)
        assert result["format"] == "omni-mini-connected-file-audio" and result["formatVersion"] == 1
        assert result["transactionKey"] == transaction and result["committed"] and not result["idempotentCompletion"]
        assert result["source"]["modality_trained"] is True and result["source"]["parameter_update_steps"] == 2
        assert result["mediaCoverage"] == {"unit": "samples", "windowSize": 64, "windows": 2, "discoveredUnits": 97,
            "processedUnits": 97, "processedSamples": 97, "tailUnits": 33, "tailSamples": 33, "sampleRate": 16000,
            "sensoryAssemblies": 6, "complete": True}
        assert result["coverage"]["processedBytes"] == 238 and result["coverage"]["processedRecords"] == 1
        assert [(row["regionId"], len(row["windowAssemblyIds"])) for row in result["regionalAssemblies"]] == [("mini-region-0", 2), ("mini-region-1", 2)]
        assert tuple(owner.revision for owner in _audio_owners(brain)) == tuple(revision + 2 for revision in revisions)
        paging = brain.working_attention_pager.status()
        assert paging["scratchBudgetBytes"] == paging["spillBytes"] == paging["livePages"] == paging["bytesWritten"] == 0
        assert 0 < paging["peakConnectedAudioResidentActivationBytes"] <= paging["deviceTileBudgetBytes"]
        selected, learned = _digest(root), brain.parameter_checksum()
        assert selected != old[root] and learned != prior and result["selectedRootSha256"] == selected
        assert torch.equal(torch.random.get_rng_state(), rng)

        rpc(worker, storage, "unload")
        cold = _load_no_spill(worker, storage, policy, selected)
        retry = rpc(worker, storage, "ingest", **wire)
        assert retry == {**result, "idempotentCompletion": True, "duplicate": True}
        assert cold.parameter_checksum() == learned and _digest(root) == selected
        assert all(_digest(path) == expected for path, expected in old.items() if path != root)
        assert _digest(source) == source_sha
    finally:
        worker.shutdown({}, None)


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
