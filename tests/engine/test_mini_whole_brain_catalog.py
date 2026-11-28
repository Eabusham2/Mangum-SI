from dataclasses import replace
import hashlib
from pathlib import Path

import pytest

from omni_core.brain import AdaptiveBrain
from omni_core.config import OmniConfig
from omni_core.mini_adaptive_application import construct_mini_application
from omni_core.mini_creation_origin import copy_mini_application_origin, mini_origin_checkpoint_proof
from omni_core.offload import MIB
from omni_core.persistence import read_json
from omni_core.whole_brain_catalog import iter_catalog_files
from tests.engine.test_mini_descriptor_boundary import descriptor
from worker import RpcFault, Worker


@pytest.fixture
def mini(tmp_path):
    storage = tmp_path / "mini-catalog"
    config = replace(OmniConfig.micro(liquid_steps=4), device="cpu", storage_pool_bytes=64 * MIB,
                     native_architecture=descriptor())
    brain = construct_mini_application(storage.name, storage, config)
    try:
        yield brain
    finally:
        if not brain.core_pager._closed:
            brain.close()


def _query(worker, storage, **query):
    return worker.dispatch({"jsonrpc": "2.0", "id": "catalog", "method": "query_whole_brain",
        "params": {"brainId": "mini-catalog", "storagePath": str(storage), "query": query}})["result"]


def _tree(engine):
    return {
        str(path.relative_to(engine)): (path.stat().st_mtime_ns, hashlib.sha256(path.read_bytes()).hexdigest())
        for path in sorted(engine.rglob("*")) if path.is_file()
    }


def test_real_mini_save_selects_its_native_catalog_and_reads_owners_cold(mini):
    # A stock/Basic census, a missing memory owner, or a legacy tensor binding
    # cannot stand in for the learned native checkpoint selected by Save.
    mini.memory.learn("owl", source_label="catalog fixture")
    mini.save()
    checkpoint = mini.engine_path / "brain.json"
    saved = read_json(checkpoint)
    pointer = saved.get("whole_brain_catalog")
    assert pointer is not None, "native Mini Save did not select a real whole-brain catalog"
    assert pointer["binding"]["miniSource"] == saved["mini_application_checkpoint"]
    assert "basicSource" not in pointer["binding"] and "nativeSource" not in pointer["binding"]
    assert pointer["binding"]["coreGeneration"] == pointer["binding"]["substrateGeneration"] == saved["mutable_state"]["activeGeneration"]
    assert pointer["counts"]["inspections"] == 0  # no legacy blob/cortex authority
    assert not (mini.engine_path / "core.safetensors").exists()

    actual_owner_names = {owner._name for owner in mini._mini_native_host.owners()}
    assert "decoder.language_head" in actual_owner_names
    assert any(name.startswith("memory.vectors.") for name in actual_owner_names)
    assert any(name.startswith("memory.edges.") for name in actual_owner_names)
    closure = list(iter_catalog_files(mini.engine_path, saved, admit=lambda _size, _reason: None))
    records = [record for relative, _, _ in closure if relative.endswith(".json")
               for record in read_json(mini.engine_path / relative)["records"]]
    owners = {record["nativeOwnerId"]: record for record in records if record.get("sourceKind") == "mini-unified-mss"}
    assert owners.keys() == actual_owner_names
    head = owners["decoder.language_head"]
    assert head["canonicalAlias"] == "decoder.language_head.owner"
    head_streams = {stream["field"]: stream for stream in head["miniStreams"]}
    assert set(head_streams) == {"_mini_packed_weights", "_mini_fp32_masters"}
    assert head_streams["_mini_packed_weights"]["tensorKey"] == "forest.decoder.language_head.owner._mini_packed_weights"
    assert head_streams["_mini_fp32_masters"]["encoding"] == "f32le-training-master"
    assert head["sourceGeneration"] == saved["mutable_state"]["activeGeneration"]

    mini.close()
    before = _tree(mini.engine_path)
    worker = Worker()
    overview = _query(worker, mini.storage_path, pageSize=32)
    assert overview["catalog"]["available"]
    assert overview["snapshot"]["miniSource"] == saved["mini_application_checkpoint"]
    assert {item["label"] for item in overview["records"] if item["kind"] == "region"} == {
        "Whole brain", "decoder", "memory_bridge", "idea_adapter", "router", "liquid", "modalities", "memory"}
    detail = _query(worker, mini.storage_path, ownerId=head["id"])
    assert head in detail["records"] + detail["anchors"]
    with pytest.raises(RpcFault, match="Mini.*catalog"):
        _query(worker, mini.storage_path, entity="cortex")
    assert worker.brains == {}
    assert _tree(mini.engine_path) == before


def test_mini_catalog_query_refuses_same_length_core_damage(mini):
    # The receipt and registry are unchanged; an altered selected native file
    # must still fence off the saved catalog.
    mini.save()
    core = mini.engine_path / read_json(mini.engine_path / "brain.json")["files"]["core"]
    with core.open("r+b") as stream:
        stream.seek(-1, 2)
        byte = stream.read(1)
        stream.seek(-1, 2)
        stream.write(bytes([byte[0] ^ 1]))
    with pytest.raises(RpcFault, match="Mini.*checksum"):
        _query(Worker(), mini.storage_path)


def test_mini_origin_copies_its_exact_catalog_independently(mini, tmp_path):
    # The immutable origin needs its own catalog after the active scope
    # changes. Neither the old/current pointer nor the learned host is rebuilt.
    mini.save()
    destination = tmp_path / "separate" / "engine"
    destination.parent.mkdir()
    proof = copy_mini_application_origin(mini, destination)
    origin = read_json(destination / "brain.json")
    assert origin.get("whole_brain_catalog") is not None, "immutable Mini origin lost its saved registry"
    selected = list(iter_catalog_files(destination, origin, admit=lambda _size, _reason: None))
    assert selected and all((destination / relative).stat().st_size == size for relative, size, _ in selected)
    mini._apply_supervised_dialogue("catalog origin fixture", "ok")
    mini.save()
    assert read_json(mini.engine_path / "brain.json")["whole_brain_catalog"]["binding"] != origin["whole_brain_catalog"]["binding"]
    assert mini_origin_checkpoint_proof(mini, destination) == proof
    cold = _query(Worker(), destination.parent, pageSize=32)
    assert cold["snapshot"]["miniSource"] == origin["mini_application_checkpoint"]
    restored = AdaptiveBrain.load(destination.parent, expected_brain_id=mini.brain_id)
    try:
        assert restored.parameter_checksum() == proof["parameterChecksum"]
    finally:
        restored.close()


def test_mini_worker_restore_reinstalls_the_snapshot_catalog(mini):
    # Recovery can reinstall the selected native catalog even when immutable
    # files from that older generation aren't present in the live namespace.
    mini.save()
    mini.close()
    worker = Worker()

    def dispatch(method, **params):
        return worker.dispatch({"jsonrpc": "2.0", "id": method, "method": method, "accelerationEnabled": False,
            "params": {"brainId": mini.brain_id, "storagePath": str(mini.storage_path), **params}})["result"]

    try:
        dispatch("load")
        snapshot = Path(dispatch("snapshot")["path"])
        committed = read_json(snapshot / "brain.json")
        old_files = list(iter_catalog_files(snapshot, committed, admit=lambda _size, _reason: None))
        dispatch("update_config", config={"contextWindowTokens": 128, "workingMemoryMode": "manual"})
        new_files = {relative for relative, _, _ in iter_catalog_files(mini.engine_path,
            read_json(mini.engine_path / "brain.json"), admit=lambda _size, _reason: None)}
        needed = [relative for relative, _, _ in old_files if relative not in new_files]
        assert needed
        for relative in needed:
            (mini.engine_path / relative).unlink()
        dispatch("restore_snapshot", snapshotPath=str(snapshot))
        assert _query(worker, mini.storage_path)["snapshot"]["miniSource"] == committed["mini_application_checkpoint"]
    finally:
        if worker.brains:
            dispatch("unload")
