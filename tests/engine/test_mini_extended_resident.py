from hashlib import sha256

import pytest
import torch

from omni_core.acceleration import acceleration_scope
from omni_core.basic_native_architecture import basic_native_architecture_sha256
from omni_core.brain import AdaptiveBrain
from omni_core.config import OmniConfig
from omni_core.mini_adaptive_application import construct_mini_application
from omni_core.mini_connected_sources import _parent_selection
from omni_core.mini_native_architecture import mini_inventory
from omni_core.offload import MIB
from omni_core.persistence import atomic_write_json, read_json
from omni_core.recent_token_activity import RecentTokenActivity
from tests.engine.test_mini_descriptor_boundary import descriptor
from worker import RpcFault, Worker


def _selection():
    from omni_core.basic_native_architecture import basic_constructor_plan_from_shape

    born = descriptor()
    born["shape"].update(workingMemoryItems=256, workspaceLatents=64, maxSequenceLength=512)
    born["constructorPlan"] = basic_constructor_plan_from_shape(born["shape"])
    born["sizing"] = mini_inventory(born["constructorPlan"])
    born["sha256"] = basic_native_architecture_sha256(born)
    wire = {"architectureChoice": "mini", "hardwareTier": "micro", "device": "cpu", "storagePoolBytes": 64 * MIB,
            "workingMemoryMode": "extended", "extendedWorkingMemory": True,
            "workingMemorySlots": 256, "contextWindowTokens": 512}
    return born, wire


def _device_settings(*allocations, directories=()):
    return {"version": 1, "allowStorageSpill": True, "autoIncreaseStorage": False,
            "storageDirectories": list(directories), "allocations": [
                {"deviceId": key, "enabled": True, "mode": "auto", "percent": 90, "autoIncrease": False}
                for key in allocations]}


def _resident(brain):
    assert brain.config.working_memory_mode == "extended" and brain.config.extended_working_memory is True
    assert brain.device.type == "cpu" and brain.config.working_memory_slots == 256
    assert brain.config.max_seq_len == brain.decoder.config.max_seq_len == 512
    assert brain.decoder.global_workspace.slots == 64
    assert brain.decoder.blocks[0].attention.rotary.max_seq_len == 512
    status = brain.working_attention_pager.status()
    assert status["scratchBudgetBytes"] == status["spillBytes"] == 0
    assert not status["retainedContextPools"]


def test_extended_mini_keeps_exact_born_geometry_and_learned_state_on_cold_reopen(tmp_path):
    storage = tmp_path / "mini-extended-resident"
    born, raw = _selection()
    config = OmniConfig._from_main_selected_mini(raw, native_architecture=born)
    original = construct_mini_application(storage.name, storage, config)
    try:
        _resident(original)  # Omitted spill grant must never infer a scratch pool.
        before = original.parameter_checksum()
        fact = original.memory.learn("synthetic moss keeps a warm glass bead", source_label="fixture")
        witness = original.memory.assembly_vectors[fact["assembly_id"]].clone()
        learned = original.parameter_checksum()
        assert learned != before
        original.recent_token_context = [3] * 24
        original.recent_token_activity = RecentTokenActivity.from_state(None, original.recent_token_context,
                                                                        human_id=original.tokenizer.human_id)
        with torch.no_grad(), acceleration_scope(False):
            logits = original.decoder(torch.tensor([[3, 7, 19]]))["logits"].clone()
        original.save()
    finally:
        original.close()

    worker = Worker()
    root = storage / "engine/brain.json"

    def rpc(method, **params):
        return worker.dispatch({"jsonrpc": "2.0", "id": method, "method": method, "accelerationEnabled": False,
            "params": {"brainId": storage.name, "storagePath": str(storage), **params}})["result"]

    review = {"workingMemoryMode": "extended", "extendedWorkingMemory": True, "workingMemorySlots": 256,
              "contextWindowTokens": 512}
    try:
        rpc("load", config=review)
        cold = worker.brains[storage.name]
        _resident(cold)
        seal = root.read_bytes()
        for change in ({"extendedWorkingMemory": False}, {"contextOffloadBudgetBytes": 1},
                       {"memoryOffloadBytes": 1}, {"workingMemorySlots": 257}):
            with pytest.raises(RpcFault, match="(?i)Mini.*(extended|spill|resize)"):
                rpc("update_config", config=change)
            assert root.read_bytes() == seal
            _resident(cold)
        applied = rpc("update_config", config={**review, "storageBytesPerSecond": 120 * MIB})
        assert "storage_bytes_per_second" in applied["changed"]
        _resident(cold)
        assert cold.config.native_architecture == born
        assert cold.parameter_checksum() == learned and cold.recent_token_context == [3] * 24
        assert torch.equal(cold.memory.assembly_vectors[fact["assembly_id"]], witness)
        with torch.no_grad(), acceleration_scope(False):
            assert torch.equal(cold.decoder(torch.tensor([[3, 7, 19]]))["logits"], logits)
        rpc("unload")
        assert storage.name not in worker.brains and storage.name not in worker._brain_leases
    finally:
        worker.shutdown({}, None)

    selected = root.read_bytes()
    parent = _parent_selection(storage / "engine", storage.name, sha256(selected).hexdigest(), cold.resource_policy)
    assert (parent["nativeArchitectureSha256"], parent["parameterChecksum"]) == (born["sha256"], learned)
    assert root.read_bytes() == selected  # Selected format-8 source proof is read-only.
    saved = read_json(root)
    assert saved["config"]["working_memory_mode"] == "extended" and saved["config"]["extended_working_memory"] is True
    assert saved["config"]["max_seq_len"] == 512 and saved["config"]["working_memory_slots"] == 256

    for runtime in ({**review, "extendedWorkingMemory": False}, {**review, "contextOffloadBudgetBytes": 1}):
        with pytest.raises(ValueError, match="(?i)Mini.*(extended|spill)"):
            AdaptiveBrain.load(storage, expected_brain_id=storage.name, runtime_config=runtime)
        assert root.read_bytes() == selected
    # Reviewed overrides cannot silently repair an incoherent on-disk pair.
    saved["config"]["extended_working_memory"] = False
    atomic_write_json(root, saved)
    with pytest.raises(ValueError, match="(?i)Mini.*extended"):
        AdaptiveBrain.load(storage, expected_brain_id=storage.name, runtime_config=review)


@pytest.mark.parametrize("change", [
    {"workingMemoryMode": "auto"}, {"workingMemoryMode": "manual"},
    {"extendedWorkingMemory": False}, {"extendedWorkingMemory": 1},
    {"memoryOffloadBytes": 1}, {"contextOffloadBudgetBytes": 1}, {"device": "mps"},
    {"deviceResources": _device_settings("ram:system", "gpu:mps:0")},
    {"deviceResources": _device_settings("ram:system", directories=("alternate",))},
])
def test_mini_build_refuses_conflicting_extended_selection_before_allocation(change):
    born, wire = _selection()
    with pytest.raises(ValueError, match="(?i)Mini"):
        OmniConfig._from_main_selected_mini({**wire, **change}, native_architecture=born)


def test_dormant_storage_preference_does_not_grant_extended_context_spill():
    born, wire = _selection()
    config = OmniConfig._from_main_selected_mini({**wire, "deviceResources": _device_settings("ram:system")},
                                                native_architecture=born)
    assert config.device_resource_settings["allowStorageSpill"] is True
    assert config.working_attention_scratch_budget_bytes == config.memory_offload_bytes == 0
