from contextlib import contextmanager
from hashlib import sha256
import sys
from types import ModuleType

import pytest
import torch

from omni_core.acceleration import acceleration_scope
from omni_core.brain import AdaptiveBrain
from omni_core.brain_lease import BrainLeaseBusy, BrainOwnerLease
from omni_core.mini_connected_application import save_mini_connected_checkpoint
from omni_core.mini_connected_decoder import MiniConnectedDecoder, load_mini_connected_decoder
from omni_core.mini_connected_links import construct_mini_connected_links
from omni_core.mini_connected_sources import stage_mini_connected_sources
from omni_core.offload import MIB, ResourcePolicy
from tests.engine.test_mini_connected_application import _pagers
from tests.engine.test_mini_connected_sources import parents
from worker import RpcFault, Worker


@pytest.fixture
def selected_minis(tmp_path, parents):
    storage = tmp_path / "lease-owned-connected-mini"
    engine = storage / "engine"
    engine.mkdir(parents=True)
    policy = ResourcePolicy(engine, hardware_tier="micro", shared_resource_owner_id=storage.name,
        shared_storage_pool_bytes=64 * MIB, include_accelerator_memory=False, execution_device="cpu")
    stage = engine / "mini-connected-sources"
    selected = stage_mini_connected_sources(stage, storage.name, tuple(row[0] for row in parents), policy=policy)
    weights, working = _pagers(tmp_path, "selected-minis", policy)
    decoder = None
    try:
        bank = construct_mini_connected_links(stage, selected, weights)
        save_mini_connected_checkpoint(storage, selected, bank)
        decoder = load_mini_connected_decoder(stage, selected, bank, working, tmp_path / "selected-regions")
        with acceleration_scope(False), torch.no_grad():
            logits = decoder(torch.tensor([[3, 7, 19]]))["logits"].clone()
    finally:
        if decoder is not None:
            decoder.close()
        working.close()
        weights.close()
    roots = {row[0]["enginePath"] / "brain.json": row[0]["rootSha256"] for row in parents}
    for record, source in zip(selected["regions"], (row[0] for row in parents), strict=True):
        roots.update({source["enginePath"] / "state" / role["path"]: role["sha256"] for role in record["roles"].values()})
    root = engine / "brain.json"
    roots[root] = sha256(root.read_bytes()).hexdigest()
    return storage, policy, selected, logits, roots


def rpc(worker, storage, method, *, acceleration=False, **params):
    return worker.dispatch({"jsonrpc": "2.0", "id": method, "method": method, "accelerationEnabled": acceleration,
        "params": {"brainId": storage.name, "storagePath": str(storage), **params}})["result"]


def test_connected_mini_only_enters_the_cpu_candidate_for_a_mounted_accelerated_chat(selected_minis, monkeypatch):
    from omni_core.acceleration import acceleration_enabled
    from omni_core.mini_connected_adoption import MiniConnectedLoadPlan, admit_mini_connected_load

    storage, policy, _, _, roots = selected_minis
    root = storage / "engine" / "brain.json"
    worker = Worker()
    try:
        plan = MiniConnectedLoadPlan(policy, roots[root], cpu_hot_bytes=2 * MIB, resident_bytes=MIB,
            scratch_bytes=MIB, tile_bytes=MIB, page_tokens=2)
        with admit_mini_connected_load(worker, storage, plan):
            rpc(worker, storage, "load")
        brain = worker.brains[storage.name]
        order = []

        @contextmanager
        def candidate(decoder, *, cancelled=None):
            assert decoder is brain.decoder and acceleration_enabled()
            assert callable(cancelled) and not cancelled()
            order.append("enter")
            try:
                yield {"status": "stock-faster"}
            finally:
                order.append("exit")

        boundary = ModuleType("omni_core.mini_connected_cpu_acceleration")
        boundary.mini_connected_cpu_execution = candidate
        monkeypatch.setitem(sys.modules, boundary.__name__, boundary)
        monkeypatch.setitem(worker.methods, "chat", lambda params, request_id: {"step": order.append(request_id)})
        monkeypatch.setitem(worker.methods, "consolidate_chat_learning", lambda params, request_id: {"step": order.append(request_id)})
        for method, request_id, acceleration in (("chat", "off", False), ("chat", "on", True),
                                                   ("consolidate_chat_learning", "learning", True)):
            worker.dispatch({"jsonrpc": "2.0", "id": request_id, "method": method, "accelerationEnabled": acceleration,
                "params": {"brainId": storage.name, "storagePath": str(storage)}})
        assert order == ["off", "enter", "on", "exit", "learning"]
        assert all(sha256(path.read_bytes()).hexdigest() == digest for path, digest in roots.items())
    finally:
        worker.shutdown({}, None)


def test_worker_refuses_selected_connected_mini_without_private_cpu_admission(selected_minis):
    storage, _, _, _, roots = selected_minis
    worker = Worker()
    try:
        with pytest.raises(ValueError, match="Connected Mini.*admitted CPU"):
            rpc(worker, storage, "load")
        assert storage.name not in worker.brains
        with BrainOwnerLease(storage):
            pass
        assert all(sha256(path.read_bytes()).hexdigest() == digest for path, digest in roots.items())
    finally:
        worker.shutdown({}, None)


def test_cold_mini_suspend_witness_requires_the_exact_saved_root(selected_minis):
    storage, _, _, _, roots = selected_minis
    stamp = roots[storage / "engine" / "brain.json"]
    worker = Worker()
    try:
        result = rpc(worker, storage, "suspend_instance", expectedMiniSelectedRootSha256=stamp)
        assert result["unloaded"] and not result["learnedRuntimeResident"]
        assert result["connectedMini"]["selectedRootSha256"] == stamp
        assert not worker.brains
        with pytest.raises((ValueError, RpcFault), match="[Ee]xact.*Root"):
            rpc(worker, storage, "suspend_instance", expectedMiniSelectedRootSha256="f" * 64)
        assert all(sha256(path.read_bytes()).hexdigest() == digest for path, digest in roots.items())
    finally:
        worker.shutdown({}, None)


def test_worker_mounts_exact_native_connected_mini_under_its_lease(selected_minis):
    from omni_core.mini_connected_adoption import MiniConnectedLoadPlan, admit_mini_connected_load

    storage, policy, selected, logits, roots = selected_minis
    root_sha = roots[storage / "engine" / "brain.json"]
    plan = MiniConnectedLoadPlan(policy, root_sha, cpu_hot_bytes=2 * MIB, resident_bytes=MIB,
        scratch_bytes=MIB, tile_bytes=MIB, page_tokens=2)
    worker = Worker()
    try:
        with admit_mini_connected_load(worker, storage, plan):
            loaded = rpc(worker, storage, "load")
        brain = worker.brains[storage.name]
        assert type(brain) is AdaptiveBrain and type(brain.decoder) is MiniConnectedDecoder
        assert brain.resource_policy is policy and len(brain.decoder.regions) == 2
        assert loaded == brain.summary() == rpc(worker, storage, "list")["brains"][0]
        assert loaded["connectedMini"] == {"formatVersion": 9, "architectureSha256": selected["sha256"],
            "selectedRootSha256": root_sha, "executionDevice": "cpu", "regionCount": 2, "mountOnly": True}
        with acceleration_scope(False), torch.no_grad():
            assert torch.equal(brain.decoder(torch.tensor([[3, 7, 19]]))["logits"], logits)
        with pytest.raises(BrainLeaseBusy):
            BrainOwnerLease(storage).acquire()
        with pytest.raises(RpcFault, match="Connected Mini.*mount"):
            rpc(worker, storage, "state")
        assert rpc(worker, storage, "unload") == {"brainId": storage.name, "unloaded": True}
        assert brain.core_pager.status()["closed"] and storage.name not in worker.brains
        with BrainOwnerLease(storage):
            pass
        assert all(sha256(path.read_bytes()).hexdigest() == digest for path, digest in roots.items())
        assert not (storage / "engine" / "core.safetensors").exists()
    finally:
        worker.shutdown({}, None)


def test_cold_connected_mini_refuses_solo_restore_without_touching_its_storage(selected_minis):
    storage, _, _, _, roots = selected_minis
    unowned = storage / "engine" / ".inline-imagination"
    unowned.write_bytes(b"not owned by a connected Mini")
    worker = Worker()
    try:
        with pytest.raises(RpcFault, match="Connected Mini.*mount"):
            rpc(worker, storage, "restore_snapshot")
        assert unowned.read_bytes() == b"not owned by a connected Mini"
        assert all(sha256(path.read_bytes()).hexdigest() == digest for path, digest in roots.items())
    finally:
        worker.shutdown({}, None)


def test_worker_checkpoint_saves_live_mini_connected_state_under_its_original_lease(selected_minis):
    from omni_core.mini_connected_adoption import MiniConnectedLoadPlan, admit_mini_connected_load
    from omni_core.persistence import read_json

    storage, policy, selected, _, roots = selected_minis
    root_file = storage / "engine" / "brain.json"
    initial = roots[root_file]

    def plan(seal):
        return MiniConnectedLoadPlan(policy, seal, cpu_hot_bytes=2 * MIB, resident_bytes=MIB,
            scratch_bytes=MIB, tile_bytes=MIB, page_tokens=2)

    worker = Worker()
    reopened_worker = None
    try:
        with admit_mini_connected_load(worker, storage, plan(initial)):
            rpc(worker, storage, "load")
        brain = worker.brains[storage.name]
        initial_parameters = brain.parameter_checksum()
        assert len(initial_parameters) == 64
        memory = brain.decoder.mini_memory.observe_region("mini-region-0", torch.eye(32)[0], event_key="worker-saved-mini-note")
        assembly = memory["assembly_id"].split("/", 1)[1]
        latent = torch.arange(80, dtype=torch.float32)
        turn = "format9-checkpoint-turn"
        message = {"id": "format9-ledger-message", "content": "selected connected conversation", "role": "human", "turn_id": turn}
        input_hash = sha256(message["content"].encode()).hexdigest()
        accepted = {"turnId": turn, "inputSha256": input_hash, "humanMessageId": message["id"], "committed": True}
        trace = {"id": sha256((storage.name + "\0" + turn + "\0accepted-input-v1").encode()).hexdigest(),
            "kind": "chat-input-accepted", "inputAccepted": accepted}
        brain.messages.append(message)
        brain.traces.append(trace)
        brain.replay.append(latent)
        cold_id = brain.paged_working_memory.append(latent * .5, {"assemblyId": memory["assembly_id"], "salience": .75})
        ids = torch.tensor([[3, 7, 19]])
        with acceleration_scope(False), torch.no_grad():
            logits = brain.decoder(ids)["logits"].clone()
        learned_parameters = brain.parameter_checksum()
        assert learned_parameters != initial_parameters
        assert brain.parameter_checksum() == learned_parameters
        with pytest.raises(RpcFault, match="different storage"):
            rpc(worker, storage, "checkpoint", operationId="wrong-location", storagePath=str(storage / "other"))
        receipt = rpc(worker, storage, "checkpoint", operationId="worker-native-save")
        saved = read_json(root_file)
        stamp = sha256(root_file.read_bytes()).hexdigest()
        assert stamp != initial
        assert receipt["formatVersion"] == 5 and receipt["operationId"] == "worker-native-save"
        assert receipt["committed"] is True and receipt["snapshotCreated"] is False
        assert receipt["metadataSha256"] == stamp
        assert receipt["connectedMini"]["architectureSha256"] == selected["sha256"]
        assert receipt["connectedMini"]["selectedLinkBank"] == saved["selectedLinkBank"]
        assert receipt["connectedMini"]["selectedRegions"] == saved["selectedRegions"]
        assert receipt["connectedMini"]["applicationState"] == saved["applicationState"]
        assert set(saved["applicationState"]) == {"conversation", "replay", "working"}
        assert brain.summary()["connectedMini"]["selectedRootSha256"] == stamp
        with pytest.raises(BrainLeaseBusy):
            BrainOwnerLease(storage).acquire()
        rpc(worker, storage, "unload")
        reopened_worker = Worker()
        with admit_mini_connected_load(reopened_worker, storage, plan(stamp)):
            rpc(reopened_worker, storage, "load")
        reloaded = reopened_worker.brains[storage.name]
        assert reloaded.parameter_checksum() == learned_parameters
        assert reloaded.conversation.payload_by_id("message", message["id"]) == message
        assert reloaded.conversation.payload_by_id("trace", trace["id"]) == trace
        assert reloaded._accepted_input_receipt(turn, input_hash) == accepted
        assert torch.equal(reloaded.replay[0], latent)
        assert reloaded.paged_working_memory.page_ids() == (cold_id,)
        working, details = reloaded.paged_working_memory.page_in(cold_id)
        assert torch.equal(working, latent * .5) and details["assemblyId"] == memory["assembly_id"]
        reopened = reloaded.decoder
        memories = dict(reopened.mini_memory.iter_memories())
        assert assembly in {record["id"] for record in memories["mini-region-0"].assemblies}
        assert assembly not in {record["id"] for record in memories["mini-region-1"].assemblies}
        with acceleration_scope(False), torch.no_grad():
            assert torch.equal(reopened(ids)["logits"], logits)
        assert all(sha256(path.read_bytes()).hexdigest() == digest for path, digest in roots.items() if path != root_file)
        rpc(reopened_worker, storage, "unload")
    finally:
        if reopened_worker is not None:
            reopened_worker.shutdown({}, None)
        worker.shutdown({}, None)


def test_worker_keeps_connected_mini_custody_when_checkpoint_cannot_establish_selection(selected_minis, monkeypatch):
    from omni_core import mini_connected_application as application
    from omni_core.mini_connected_adoption import MiniConnectedLoadPlan, admit_mini_connected_load

    storage, policy, _, _, roots = selected_minis
    root = storage / "engine" / "brain.json"
    plan = MiniConnectedLoadPlan(policy, roots[root], cpu_hot_bytes=2 * MIB, resident_bytes=MIB,
        scratch_bytes=MIB, tile_bytes=MIB, page_tokens=2)
    worker = Worker()
    write = application.atomic_write_json
    save_links = application.save_mini_connected_links
    try:
        with admit_mini_connected_load(worker, storage, plan):
            rpc(worker, storage, "load")
        def cancel_after_staging(*args, **kwargs):
            staged = save_links(*args, **kwargs)
            worker._cooperative_cancel.set()
            return staged
        with monkeypatch.context() as fixture:
            fixture.setattr(application, "save_mini_connected_links", cancel_after_staging)
            with pytest.raises(RpcFault) as interrupted:
                rpc(worker, storage, "checkpoint", operationId="worker-cancelled-save")
        assert interrupted.value.code == -32800 and interrupted.value.data == {"cancelled": True, "safeBoundary": True}
        assert sha256(root.read_bytes()).hexdigest() == roots[root]
        def conflicting_acknowledgment(path, value):
            write(path, {**value, "selectedRegions": []})
            raise OSError("fixture writer lost the exact selected generation")
        with monkeypatch.context() as fixture:
            fixture.setattr(application, "atomic_write_json", conflicting_acknowledgment)
            with pytest.raises(RpcFault, match="neither the old nor the proposed") as result:
                rpc(worker, storage, "checkpoint", operationId="worker-ambiguous-save")
        assert result.value.data == {"reloadRequired": True}
        with pytest.raises(BrainLeaseBusy):
            BrainOwnerLease(storage).acquire()
        with pytest.raises(RpcFault, match="Connected Mini.*retirement"):
            rpc(worker, storage, "load")
        assert rpc(worker, storage, "unload")["unloaded"] is True
        with BrainOwnerLease(storage):
            pass
    finally:
        worker.shutdown({}, None)


def test_connected_mini_holds_its_original_lease_until_shared_activity_retires(selected_minis):
    from omni_core.mini_connected_adoption import MiniConnectedLoadPlan, admit_mini_connected_load

    storage, policy, _, _, roots = selected_minis
    plan = MiniConnectedLoadPlan(policy, roots[storage / "engine" / "brain.json"], cpu_hot_bytes=2 * MIB,
        resident_bytes=MIB, scratch_bytes=MIB, tile_bytes=MIB, page_tokens=2)
    worker = Worker()
    try:
        with admit_mini_connected_load(worker, storage, plan):
            rpc(worker, storage, "load")
        working = worker.brains[storage.name].working_attention_pager
        sequence = working.sequence(torch.ones((1, 2, 2)))
        shared = sequence.fork()
        try:
            with pytest.raises(RuntimeError, match="still owns shared"):
                rpc(worker, storage, "unload")
            with pytest.raises(BrainLeaseBusy):
                BrainOwnerLease(storage).acquire()
            with pytest.raises(RpcFault, match="Connected Mini.*retirement"):
                rpc(worker, storage, "load")
        finally:
            shared.close()
            sequence.close()
        assert rpc(worker, storage, "unload")["unloaded"] is True
        with BrainOwnerLease(storage):
            pass
    finally:
        worker.shutdown({}, None)
