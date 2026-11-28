from hashlib import sha256
import json
from shutil import copytree
import struct

import pytest
import torch

from omni_core.acceleration import acceleration_scope
from omni_core.mini_connected_application import open_mini_connected_checkpoint, save_mini_connected_checkpoint
from omni_core.mini_connected_application_state import _open_mini_connected_genesis_stores
from omni_core.mini_connected_identity_rebind import rebind_mini_connected_descriptor_and_bank
from omni_core.mini_connected_links import construct_mini_connected_links
from omni_core.mini_connected_sources import stage_mini_connected_sources
from omni_core.mini_native_linear import mini_linear_learning
from omni_core.native_architecture import native_architecture_sha256
from omni_core.offload import MIB, ResourcePolicy
from omni_core.persistence import atomic_write_json, read_json
from tests.engine.test_mini_connected_application import _pagers
from tests.engine.test_mini_connected_sources import parents


def _payer(path):
    return ResourcePolicy(path, shared_resource_owner_id=path.name, shared_storage_pool_bytes=128 * MIB,
        hardware_tier="micro", execution_device="cpu", include_accelerator_memory=False)


def _seal(path):
    return sha256(path.read_bytes()).hexdigest()


def _tree(root):
    return {path.relative_to(root).as_posix(): _seal(path) for path in root.rglob("*") if path.is_file()}


@pytest.fixture(scope="module")
def native_archive(tmp_path_factory, parents):
    scratch = tmp_path_factory.mktemp("mini-rebind-archive-fixture")
    storage = scratch / "original-joined-mini"
    engine = storage / "engine"
    engine.mkdir(parents=True)
    payer = _payer(storage)
    stage = engine / "mini-connected-sources"
    descriptor = stage_mini_connected_sources(stage, storage.name, tuple(row[0] for row in parents), policy=payer)
    weights, working = _pagers(scratch, "original-archive-banks", payer)
    try:
        links = construct_mini_connected_links(stage, descriptor, weights)
        routes = tuple(links.workspace_exchange.bridges.values())
        with mini_linear_learning(tuple((layer, 0) for layer in routes)) as updates:
            links.workspace_exchange.alignment_loss((torch.eye(32)[:1], torch.eye(48)[:1])).backward()
            with torch.no_grad():
                for update in updates:
                    latent = update.training_state.primary.l
                    latent.sub_(0.25 * latent.grad)
                    update.publish()
        assert [layer.owner.revision for layer in routes] == [1, 1]
        assembly = engine / ".mini-assembly-original-archive"
        assembly.mkdir()
        with _open_mini_connected_genesis_stores(storage, assembly / "application", payer) as stores:
            stores.conversation_ledger.append("message", [{"id": "existing-history", "role": "human", "content": "keep the archived source"}])
            save_mini_connected_checkpoint(storage, descriptor, links, application_stores=stores)
        assembly.rmdir()
    finally:
        working.close()
        weights.close()
    return storage


def _already_retained(source, root, label="new-joined-mini"):
    target = root / label
    suffix = "engine/mini-connected-sources/regions"
    copytree(source / suffix, target / suffix)
    return target


def _wire_header(path):
    raw = path.read_bytes()
    length = struct.unpack("<Q", raw[:8])[0]
    return json.loads(raw[8:8 + length]), raw[8 + length:]


def _observed_forward(storage, scratch, label):
    weights, working = _pagers(scratch, label, _payer(storage))
    try:
        with open_mini_connected_checkpoint(storage, weights, working, scratch / (label + "-regions")) as opened:
            with torch.no_grad(), acceleration_scope(False):
                activation = opened.decoder(torch.tensor([[3, 7, 19]]))["logits"].clone()
                exchange = opened.links.workspace_exchange(torch.cat((torch.eye(32)[:1], torch.eye(48)[:1]), dim=-1)).clone()
            return activation, exchange
    finally:
        working.close()
        weights.close()


def test_rebind_only_changes_the_directed_bank_header_and_preserves_exact_native_forward(native_archive, tmp_path):
    source = native_archive
    baseline = _tree(source)
    source_root = read_json(source / "engine/brain.json")
    source_manifest = read_json(source / "engine/mini-connected-sources/mini-connected-sources.json")
    target = _already_retained(source, tmp_path)
    original_target_files = _tree(target)
    rebound = rebind_mini_connected_descriptor_and_bank(source, target, expected_root_sha256=baseline["engine/brain.json"], policy=_payer(target))
    assert {key: value for key, value in rebound.architecture.items() if key not in {"graphId", "sha256"}} == {
        key: value for key, value in source_manifest.items() if key not in {"graphId", "sha256"}}
    assert rebound.architecture["graphId"] == target.name
    assert rebound.architecture["sha256"] != source_manifest["sha256"]
    assert rebound.architecture["sha256"] == native_architecture_sha256(rebound.architecture)
    selected = rebound.selected_link_bank
    assert selected["descriptorSha256"] == rebound.architecture["sha256"]
    old_bank = source / "engine" / source_root["selectedLinkBank"]["path"]
    new_bank = target / "engine" / selected["path"]
    old_header, old_payload = _wire_header(old_bank)
    new_header, new_payload = _wire_header(new_bank)
    old_header["__metadata__"]["plan"] = rebound.architecture["sha256"]
    assert new_header == old_header and new_payload == old_payload
    assert selected["sha256"] == _seal(new_bank) != _seal(old_bank)
    assert selected["bytes"] == old_bank.stat().st_size == new_bank.stat().st_size
    new_target_files = _tree(target)
    assert set(new_target_files) - set(original_target_files) == {"engine/mini-connected-sources/mini-connected-sources.json", "engine/" + selected["path"]}
    assert all(new_target_files[path] == value for path, value in original_target_files.items())
    assert _tree(source) == baseline

    # Test-only minimal native Root (no changed application state, installation
    # record or live Worker admission). Use the original native deferred reader.
    atomic_write_json(target / "engine/brain.json", {"format": source_root["format"], "formatVersion": 1, "brain_id": target.name,
        "architectureSha256": rebound.architecture["sha256"], "selectedLinkBank": selected})
    before = _observed_forward(source, tmp_path, "source-deferred")
    after = _observed_forward(target, tmp_path, "target-deferred")
    assert all(torch.equal(old, new) for old, new in zip(before, after, strict=True))
    assert _tree(source) == baseline


def test_rebind_refuses_stale_selected_root_without_writing_to_target(native_archive, tmp_path):
    target = _already_retained(native_archive, tmp_path)
    before = _tree(target)
    with pytest.raises(ValueError, match="selected source Root"):
        rebind_mini_connected_descriptor_and_bank(native_archive, target, expected_root_sha256="0" * 64, policy=_payer(target))
    assert _tree(target) == before

    def stop_during_copy():
        return any((target / "engine/mini-connected-banks").glob("*.safetensors"))

    with pytest.raises(InterruptedError):
        rebind_mini_connected_descriptor_and_bank(native_archive, target,
            expected_root_sha256=_seal(native_archive / "engine/brain.json"), policy=_payer(target), cancelled=stop_during_copy)
    assert _tree(target) == before


def test_rebind_refuses_reshashed_corrupt_stream_and_changed_retained_target(native_archive, tmp_path):
    target = _already_retained(native_archive, tmp_path)
    source = tmp_path / "tampered" / native_archive.name
    copytree(native_archive, source)
    root_file = source / "engine/brain.json"
    root = read_json(root_file)
    bank = source / "engine" / root["selectedLinkBank"]["path"]
    raw = bank.read_bytes()
    bank.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    root["selectedLinkBank"]["sha256"] = _seal(bank)
    atomic_write_json(root_file, root)
    before = _tree(target)
    with pytest.raises(ValueError, match="stream.*seal"):
        rebind_mini_connected_descriptor_and_bank(source, target, expected_root_sha256=_seal(root_file), policy=_payer(target))
    assert _tree(target) == before

    changed = target / "engine/mini-connected-sources/regions/0/engine/brain.json"
    changed.write_bytes(changed.read_bytes() + b"\n")
    before = _tree(target)
    with pytest.raises(ValueError, match="Root|retained"):
        rebind_mini_connected_descriptor_and_bank(native_archive, target,
            expected_root_sha256=_seal(native_archive / "engine/brain.json"), policy=_payer(target))
    assert _tree(target) == before
