"""Actual canonical host placement/retirement via unbound restore capability.

Uses an actual tiny complete component parent and real MPS quota tables. No
AdaptiveBrain or OmniDecoder constructor, source corpus or application load.
"""
from __future__ import annotations

import gc
import importlib
import os
from unittest.mock import patch
import unittest

import torch
import test_ultra_connected_complete as fixture


P = fixture.P
R = importlib.import_module(P + ".ultra_private_restore")
D = importlib.import_module(P + ".ultra_complete_device")
S = importlib.import_module(P + ".ultra_substrate")
A = importlib.import_module(P + ".ultra_host_activity_state")


@unittest.skipUnless(torch.backends.mps.is_available(), "actual MPS unavailable")
class CompleteDeviceCases(unittest.TestCase):
    def setUp(self):
        self.case = fixture.ConnectedCompleteCases(methodName="test_actual_parent_child_neural_memory_sql_host_publish_through_one_global_cas")
        self.case.setUp(); self.addCleanup(self.case.doCleanups)
        self.policy, self.ledger = self.case.policy, self.case.fixture.ledger
        manager = importlib.import_module(P + ".device_resources")
        self.policy.device_resources = manager.DeviceResourceManager({"version": 1, "allocations": [],
            "allowStorageSpill": True, "autoIncreaseStorage": False, "storageDirectories": []}, policy=self.policy)
        # A main-issued tiny device selection in the SAME existing ledger;
        # no second per-component RAM budget or unsupported runtime fallback.
        self.policy.configure_shared_resources(owner_id="device-component", storage_pool_bytes=64 * fixture.O.MIB)
        budget = int(self.policy.status(fresh_memory_sample=True)["systemRamBudgetBytes"])
        self.ledger.register_owner("device-component", 0, budget)
        with self.ledger._transaction() as db:
            db.execute("CREATE TABLE active_runtime_ram(owner TEXT PRIMARY KEY,budget INTEGER NOT NULL,maximum INTEGER NOT NULL,minimum INTEGER NOT NULL,demand INTEGER NOT NULL,mode TEXT NOT NULL,epoch INTEGER NOT NULL,pid INTEGER NOT NULL,session TEXT NOT NULL)")
            db.execute("CREATE TABLE active_runtime_devices(owner TEXT,device_id TEXT,execution_device TEXT,memory_group_id TEXT,ceiling INTEGER,shared_with_ram INTEGER,epoch INTEGER,pid INTEGER,session TEXT,selection_sha256 TEXT,PRIMARY KEY(owner,device_id))")
            db.execute("INSERT INTO active_runtime_ram VALUES(?,?,?,?,?,?,?,?,?)", ("device-component", budget, budget, 0, 1, "manual", 1, os.getpid(), "actual-host-component"))
            db.execute("INSERT INTO active_runtime_devices VALUES(?,?,?,?,?,?,?,?,?,?)", ("device-component", "mps:0", "mps", "ram:system", 128 * fixture.O.MIB, 1, 1, os.getpid(), "actual-host-component", "a" * 64))

    def test_actual_saved_host_cpu_stage_to_owned_mps_and_exact_retirement(self):
        brain = self.case.fresh(self.case.root / "brain", "canonical-device", fixture.config(2))
        owner = fixture.single.C.owned_complete_state(brain)
        owner.save_checkpoint()
        from_json = importlib.import_module(P + ".persistence").read_json(brain.engine_path / "brain.json")
        pointer, _body = fixture.single.C.validate_parent(from_json)
        state = owner.host_store.load(pointer, lazy=True)
        cpu_bits = {path: value.view(torch.uint8).clone() for path, value in A.host_tensor_leaves(brain, brain._ultra_native_host)}
        brain.device, brain.device_backend = torch.device("cpu"), "cpu"
        brain._native_backend_residency = {}
        self.policy.execution_device = "mps"
        plan = R.verified_restore_plan(brain_id=brain.brain_id, engine_path=brain.engine_path, config=brain.config,
            pointer=pointer, native_identity=from_json["nativeIdentity"])
        plan.canonical_constructor_device(brain, torch.device("mps"), "mps")
        host, root = brain._ultra_native_host, brain._ultra_native_host.result.module
        with patch.object(R, "construct_unpublished_brain_host", return_value=(host, root)):
            plan.construct_for(brain)
        restored = S.UltraNeuralSubstrate.load(owner.memory_store, state["memory"], resources=host.resources.hooks(),
            growth_guard=brain._allow_substrate_growth, pool=host.pool,
            paged_cache_parent=brain._live_paging_cache_directory / "restored-memory", reserve_spill=host.resources.reserve_spill)
        plan.adopt_memory(host, restored); brain.memory = restored
        original_growth = host.result.registry_domain.generator.get_state().clone()
        with patch.object(torch, "get_rng_state", side_effect=AssertionError("process RNG read")), \
                patch.object(torch, "set_rng_state", side_effect=AssertionError("process RNG write")):
            placement = plan.prepare_target_host(brain, state["activity"])
        self.assertTrue(placement.committed)
        self.assertEqual(brain.device.type, "mps")
        self.assertEqual(host.native_identity_owner, from_json["nativeIdentity"]["constructionOwner"])
        self.assertTrue(torch.equal(host.result.registry_domain.generator.get_state(), original_growth))
        for path, value in A.host_tensor_leaves(brain, host):
            self.assertEqual(value.device.type, "mps")
            self.assertTrue(host._device_adapter.allocator.owns_storage(value))
            self.assertTrue(torch.equal(value.cpu().view(torch.uint8), cpu_bits[path]))
        del value
        D.retire_restored_host_device(brain)
        self.assertIsNone(brain.liquid_state)
        self.assertEqual(brain.working_memory, [])
        gc.collect(); torch.mps.synchronize()
        host._device_adapter.retry_cleanup()
        plan.finish()
        placement.close()


if __name__ == "__main__": unittest.main()
