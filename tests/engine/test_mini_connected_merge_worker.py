from hashlib import sha256
from contextlib import closing
import json
from shutil import copytree
import sqlite3

import pytest

from omni_core.brain_lease import BrainOwnerLease
from omni_core.offload import MIB, ResourcePolicy
from omni_core.persistence import read_json
from tests.engine.test_mini_connected_sources import parents
from tests.engine.test_mini_connected_worker import rpc
from worker import RpcFault, Worker


def test_private_worker_merges_and_reopens_exact_mini_parents_without_rebuilding_them(tmp_path, parents, monkeypatch):
    from omni_core import mini_connected_application
    from omni_core.mini_connected_merge import MiniConnectedAssemblyPlan, MiniConnectedParentSource, admit_mini_connected_assembly

    storage = tmp_path / "mini-worker-merged"
    engine = storage / "engine"
    engine.mkdir(parents=True)
    payer = ResourcePolicy(engine, hardware_tier="micro", shared_resource_owner_id=storage.name,
        shared_storage_pool_bytes=64 * MIB, include_accelerator_memory=False, execution_device="cpu")
    declarations, approved = [], []
    for index, (source, *_other) in enumerate(parents):
        relative = f"parents/{index}/engine"
        copytree(source["enginePath"], storage / relative)
        generation = sha256(f"approved-private-parent-{index}".encode()).hexdigest()
        declarations.append({"brainId": source["brainId"], "enginePath": relative, "generationSha256": generation})
        approved.append(MiniConnectedParentSource(source["brainId"], relative, generation, source["rootSha256"]))
    plan = MiniConnectedAssemblyPlan(payer, tuple(approved), cpu_hot_bytes=2 * MIB,
        resident_bytes=MIB, scratch_bytes=MIB, tile_bytes=MIB, page_tokens=2)
    worker = Worker()
    build = {"config": {"architectureChoice": "mini"}, "parents": declarations}
    try:
        # JSON claims alone must not enable this not-yet-public merge.
        with pytest.raises(ValueError, match="Mini.*runtime"):
            rpc(worker, storage, "full_merge_assemble", **build)
        assert not (engine / "brain.json").exists()
        with admit_mini_connected_assembly(worker, storage, plan):
            with pytest.raises(ValueError, match="approved .*parent"):
                rpc(worker, storage, "full_merge_assemble", **{**build, "parents": list(reversed(declarations))})
            assert not (engine / "mini-connected-sources").exists()
            def stop_at_linking(_event, **payload):
                if payload.get("data", {}).get("phase") == "linking":
                    worker._cooperative_cancel.set()
            with monkeypatch.context() as fixture:
                fixture.setattr(worker, "notify", stop_at_linking)
                with pytest.raises(RpcFault, match="cancelled") as stopped:
                    rpc(worker, storage, "full_merge_assemble", **build)
            assert stopped.value.data == {"cancelled": True, "safeBoundary": True}
            assert not (engine / "brain.json").exists()
            source_manifest = engine / "mini-connected-sources" / "mini-connected-sources.json"
            sealed_stage = (source_manifest.stat().st_ino, source_manifest.read_bytes())
            def stop_after_history(_event, **payload):
                if payload.get("data", {}).get("phase") == "history-staged":
                    assert payload["data"]["imported"] == 2
                    worker._cooperative_cancel.set()
            with monkeypatch.context() as fixture:
                fixture.setattr(worker, "notify", stop_after_history)
                with pytest.raises(RpcFault, match="cancelled") as stopped_history:
                    rpc(worker, storage, "full_merge_assemble", **build)
            assert stopped_history.value.data == {"cancelled": True, "safeBoundary": True}
            assert not (engine / "brain.json").exists() and not list(engine.glob(".mini-assembly-*"))
            publications = []
            publish = mini_connected_application.atomic_write_json

            def observe(path, value):
                if path == engine / "brain.json":
                    publications.append(value)
                return publish(path, value)

            with monkeypatch.context() as fixture:
                fixture.setattr(mini_connected_application, "atomic_write_json", observe)
                receipt = rpc(worker, storage, "full_merge_assemble", **build)
            assert (source_manifest.stat().st_ino, source_manifest.read_bytes()) == sealed_stage
        assert len(publications) == 1 and "applicationState" in publications[0], "first actual Worker Root omitted parent application history"
        selected_state = publications[0]["applicationState"]
        assert set(selected_state) == {"conversation", "replay", "working"}
        original = engine / selected_state["conversation"]["path"]
        with closing(sqlite3.connect(original.as_uri() + "?mode=ro&immutable=1", uri=True)) as history:
            assert history.execute("SELECT value FROM meta WHERE key='brain_id'").fetchone() == (storage.name,)
            payloads = [json.loads(row[0]) for row in history.execute("SELECT payload_json FROM entries ORDER BY sequence")]
            assert {row["mergeOriginal"]["id"] for row in payloads} == {"left-mini-history", "right-mini-history"}
            assert {row[0] for row in history.execute("SELECT parent_id FROM mini_connected_conversation_sources")} == {"left-mini", "right-mini"}
        assert receipt["brainId"] == storage.name and receipt["applicationReady"] is False
        assert receipt["architectureVersion"] == 9 and receipt["regionCount"] == 2
        root = (engine / "brain.json").read_bytes()
        assert receipt["selectedRootSha256"] == sha256(root).hexdigest()
        before = set((engine / "mini-connected-banks").iterdir())
        with admit_mini_connected_assembly(worker, storage, plan):
            assert rpc(worker, storage, "full_merge_assemble", **build) == receipt
        assert set((engine / "mini-connected-banks").iterdir()) == before
        bank = engine / read_json(engine / "brain.json")["selectedLinkBank"]["path"]
        exact_bank = bank.read_bytes()
        try:
            bank.write_bytes(exact_bank[:-1] + bytes((exact_bank[-1] ^ 1,)))
            with admit_mini_connected_assembly(worker, storage, plan), pytest.raises(ValueError, match="selected .*link bank.*checksum"):
                rpc(worker, storage, "full_merge_assemble", **build)
            assert (engine / "brain.json").read_bytes() == root
            assert set((engine / "mini-connected-banks").iterdir()) == before
        finally:
            bank.write_bytes(exact_bank)
        with admit_mini_connected_assembly(worker, storage, plan):
            verified = rpc(worker, storage, "full_merge_verify")
        assert verified["selectedRootSha256"] == receipt["selectedRootSha256"]
        assert verified["exactNativeReopen"] is True and verified["executionDevice"] == "cpu"
        from omni_core.mini_connected_application_state import open_mini_connected_application_stores
        with open_mini_connected_application_stores(storage, read_json(engine / "brain.json"), engine / "verify-ledger", payer) as stores:
            assert stores.conversation_ledger.integrity()["messageCount"] == 2
            assert len(stores.replay) == 0 and stores.paged_working_memory.checkpoint()["count"] == 0
        assert (engine / "brain.json").read_bytes() == root
        assert storage.name not in worker.brains and storage.name not in worker._brain_leases
        with BrainOwnerLease(storage):
            pass
        for source, *_ in parents:
            assert sha256((source["enginePath"] / "brain.json").read_bytes()).hexdigest() == source["rootSha256"]
    finally:
        worker.shutdown({}, None)
