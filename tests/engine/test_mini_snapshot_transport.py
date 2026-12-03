from contextlib import contextmanager
from dataclasses import replace
import hashlib
from pathlib import Path
import shutil

import pytest
import torch

from omni_core.acceleration import acceleration_scope
from omni_core.brain import AdaptiveBrain
from omni_core.config import OmniConfig
from omni_core.mini_adaptive_application import construct_mini_application
from omni_core.offload import MIB
from omni_core.persistence import read_json, snapshot_required_bytes
from tests.engine.test_mini_descriptor_boundary import descriptor
from worker import RpcFault, Worker


@contextmanager
def _loaded_mini(storage):
    config = replace(OmniConfig.micro(liquid_steps=4), device="cpu", storage_pool_bytes=64 * MIB,
                     native_architecture=descriptor())
    brain = construct_mini_application(storage.name, storage, config)
    try:
        brain.save()
    finally:
        brain.close()
    worker = Worker()

    def dispatch(method, **params):
        return worker.dispatch({"jsonrpc": "2.0", "id": method, "method": method,
            "accelerationEnabled": False,
            "params": {"brainId": storage.name, "storagePath": str(storage), **params}})["result"]

    try:
        dispatch("load")
        yield worker, dispatch
    finally:
        dispatch("unload")


def _logits(brain):
    with acceleration_scope(False), torch.no_grad():
        return brain.decoder(torch.tensor([[3, 7, 19]]))["logits"].clone()


def test_worker_mini_snapshot_is_independently_loadable_and_restores_native_state(tmp_path):
    storage = tmp_path / "mini-snapshot-transport"
    replay = torch.arange(32, dtype=torch.float32)
    cold = torch.arange(64, dtype=torch.float32) / 64
    with _loaded_mini(storage) as (worker, dispatch):
        brain = worker.brains[storage.name]
        brain.replay.append(replay)
        cold_id = brain.paged_working_memory.append(cold, {"assemblyId": "fixture-cold-cue"})
        brain.conversation.append("message", [{"id": "fixture-first", "content": "one"}])
        original_checksum = brain.parameter_checksum()
        original_logits = _logits(brain)

        first = dispatch("snapshot", label="Mini transport first")
        first_dir = Path(first["path"])
        assert first["checksum"] == hashlib.sha256((first_dir / "brain.json").read_bytes()).hexdigest()
        assert snapshot_required_bytes(first_dir, include_packed_ternary=True) > (first_dir / "brain.json").stat().st_size
        for name in ("core.safetensors", "plasticity.safetensors", "packed-ternary"):
            assert not (first_dir / name).exists()

        brain._apply_supervised_dialogue("fixture cue", "ok")
        changed_checksum = brain.parameter_checksum()
        assert changed_checksum != original_checksum
        brain.replay.append(replay + 1)
        brain.paged_working_memory.clear()
        brain.conversation.append("message", [{"id": "fixture-second", "content": "two"}])
        dispatch("update_config", config={"contextWindowTokens": 128, "workingMemoryMode": "manual"})
        second = dispatch("snapshot", label="Mini transport second")

        # A new storage root has neither the live generation files nor their SQLite journals.
        standalone = tmp_path / "standalone"
        shutil.copytree(first_dir, standalone / "engine")
        copied = AdaptiveBrain.load(standalone, expected_brain_id=storage.name)
        try:
            assert copied.parameter_checksum() == original_checksum
            assert torch.equal(_logits(copied), original_logits)
            assert torch.equal(copied.replay[0], replay)
            assert torch.equal(copied.paged_working_memory.read(cold_id, touch=False)[0], cold)
            assert copied.conversation.payload_by_id("message", "fixture-first")["content"] == "one"
        finally:
            copied.close()

        result = dispatch("restore_snapshot", snapshotPath=str(first_dir))
        restored = worker.brains[storage.name]
        assert "packedTernary" not in result
        assert result["parameterChecksum"] == restored.parameter_checksum() == original_checksum
        assert restored.config.max_seq_len == 256
        assert torch.equal(_logits(restored), original_logits)
        assert len(restored.replay) == 1 and torch.equal(restored.replay[0], replay)
        assert torch.equal(restored.paged_working_memory.read(cold_id, touch=False)[0], cold)
        assert restored.conversation.payload_by_id("message", "fixture-second") is None
        assert read_json(restored.engine_path / "brain.json")["mutable_state"] == read_json(first_dir / "brain.json")["mutable_state"]

        # Older restore removes its replay/conversation suffix; later snapshot must own it.
        dispatch("unload")
        assert dispatch("restore_snapshot", snapshotPath=second["path"])["parameterChecksum"] == changed_checksum
        restored = worker.brains[storage.name]
        assert restored.config.max_seq_len == 128
        assert len(restored.replay) == 2 and torch.equal(restored.replay[1], replay + 1)
        assert restored.conversation.payload_by_id("message", "fixture-second")["content"] == "two"


@pytest.mark.parametrize("damaged", ["native-core", "working-memory"])
def test_mini_restore_rejects_damaged_selected_files_before_retiring_live_host(tmp_path, damaged):
    storage = tmp_path / "mini-damaged-snapshot"
    with _loaded_mini(storage) as (worker, dispatch):
        checksum = worker.brains[storage.name].parameter_checksum()
        saved = dispatch("snapshot")
        snapshot = Path(saved["path"])
        metadata = read_json(snapshot / "brain.json")
        target = snapshot / (metadata["files"]["core"] if damaged == "native-core" else "state/working-memory.sqlite3")
        with target.open("r+b") as stream:
            stream.seek(-1, 2)
            original = stream.read(1)
            stream.seek(-1, 2)
            stream.write(bytes([original[0] ^ 1]))

        dispatch("update_config", config={"contextWindowTokens": 128, "workingMemoryMode": "manual"})
        brain = worker.brains[storage.name]
        committed = (brain.engine_path / "brain.json").read_bytes()
        with pytest.raises(RpcFault, match="Mini snapshot state failed") as rejected:
            dispatch("restore_snapshot", snapshotPath=str(snapshot))
        assert rejected.value.code == -32602
        assert worker.brains[storage.name] is brain
        assert (brain.engine_path / "brain.json").read_bytes() == committed
        assert brain.parameter_checksum() == checksum
        assert not list(brain.engine_path.glob(".mini-snapshot-restore-*"))


@pytest.mark.parametrize("selected", [False, True])
def test_mini_restore_root_failure_obeys_actual_file_selection(tmp_path, monkeypatch, selected):
    from omni_core import mini_snapshot_transport

    storage = tmp_path / "mini-snapshot-root-failure"
    engine = storage / "engine"
    root = engine / "brain.json"
    with _loaded_mini(storage) as (worker, dispatch):
        saved = dispatch("snapshot")
        target = Path(saved["path"]) / "brain.json"
        warm = worker.brains[storage.name]
        replay = torch.ones(32)
        warm.replay.append(replay)
        dispatch("update_config", config={"contextWindowTokens": 128, "workingMemoryMode": "manual"})
        old_root = root.read_bytes()
        actual_replace = mini_snapshot_transport.os.replace

        def fail_at_root(source, destination):
            source = Path(source)
            if (Path(destination) == root and source.parent.name == "selected"
                    and source.parent.parent.name.startswith(".mini-snapshot-restore-")):
                if selected:
                    actual_replace(source, destination)
                raise OSError("fixture interrupts Mini recovery Root acknowledgment")
            return actual_replace(source, destination)

        with monkeypatch.context() as failure:
            failure.setattr(mini_snapshot_transport.os, "replace", fail_at_root)
            if selected:
                dispatch("restore_snapshot", snapshotPath=saved["path"])
            else:
                with pytest.raises(RpcFault, match="fixture interrupts Mini recovery Root"):
                    dispatch("restore_snapshot", snapshotPath=saved["path"])
        assert root.read_bytes() == (target.read_bytes() if selected else old_root)
        assert not list(engine.glob(".mini-snapshot-restore-*"))
        if not selected:
            dispatch("load")
        reopened = worker.brains[storage.name]
        assert reopened.config.max_seq_len == (256 if selected else 128)
        if selected:
            assert len(reopened.replay) == 0
        else:
            assert len(reopened.replay) == 1 and torch.equal(reopened.replay[0], replay)


def test_worker_checkpoint_acknowledges_selected_mini_without_ternary_export(tmp_path):
    storage = tmp_path / "mini-recovery-point-receipt"
    with _loaded_mini(storage) as (worker, dispatch):
        brain = worker.brains[storage.name]
        receipt = dispatch("checkpoint", operationId="mini-native-recovery")
        root = storage / "engine" / "brain.json"
        metadata = read_json(root)
        assert receipt["formatVersion"] == 4 and receipt["committed"] is True
        assert receipt["brainId"] == storage.name and receipt["operationId"] == "mini-native-recovery"
        assert receipt["metadataSha256"] == hashlib.sha256(root.read_bytes()).hexdigest()
        assert receipt["parameterChecksum"] == brain.parameter_checksum()
        assert receipt["miniState"] == metadata["mini_application_checkpoint"]
        assert receipt["snapshotCreated"] is False and not (root.parent / "snapshots").exists()
        assert not (root.parent / "packed-ternary").exists()
