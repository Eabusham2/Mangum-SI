from hashlib import sha256
import struct
import wave

import pytest
import torch

from omni_core.acceleration import acceleration_scope
from tests.engine.test_mini_connected_file_media import _load_no_spill
from tests.engine.test_mini_connected_sources import parents
from tests.engine.test_mini_connected_worker import rpc, selected_minis
from worker import RpcFault, Worker


def _digest(path):
    return sha256(path.read_bytes()).hexdigest()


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
