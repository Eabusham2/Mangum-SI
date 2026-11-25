"""Actual budget dispatch on constructor-free brains; no neural execution."""
from __future__ import annotations

import importlib
import types
import unittest
from unittest.mock import patch

import torch

import test_ultra_native_construction as fixture

PACKAGE = fixture.PACKAGE
B = importlib.import_module(PACKAGE + ".brain")
U = importlib.import_module(PACKAGE + ".ultra_native_budget")
MIB = 1024 * 1024


class BudgetPolicy:
    def __init__(self):
        self.readings = {"systemRamBudgetBytes": 1000 * MIB,
            "processMemoryBytes": 100 * MIB, "admissionResidentMemoryBytes": 100 * MIB,
            "availableSafeRamBytes": 900 * MIB}
        self.selected = None

    def status(self): return dict(self.readings)
    def device_budget(self, device, readings): return self.selected


class UltraBudgetCases(unittest.TestCase):
    def brain(self, *, tier="ultra-workstation", mode="manual", device="cpu"):
        return types.SimpleNamespace(config=types.SimpleNamespace(hardware_tier=tier,
            working_memory_mode=mode, d_model=8, n_layers=1, working_memory_slots=8,
            max_seq_len=1024, training_accelerator_budget_bytes=0, router_neurons=0,
            native_architecture=None), resource_policy=BudgetPolicy(), device=torch.device(device),
            _native_residency_baseline_bytes=100 * MIB,
            decoder=types.SimpleNamespace(modules=lambda: ()))

    def paging(self, **changes):
        return dict(ultraNativePaging=True, cpuHeapBytes=0,
            minimumPackedTileBytes=MIB, minimumPackedTileScratchBytes=MIB,
            minimumRouterActivityTileBytes=4096, maximumPackedOwnerBytes=4000 * MIB,
            corticalReadoutBytesPerToken=48, **changes)

    def budget(self, brain, paging):
        return B.AdaptiveBrain._native_core_budget_for_device(brain, paging)

    def test_actual_brain_dispatch_uses_tile_not_larger_than_ram_whole_owner(self):
        brain = self.brain()
        result = self.budget(brain, self.paging())
        self.assertEqual(result["maximumPackedOwnerBytes"], 4000 * MIB)
        self.assertEqual(result["minimumPackedTileBytes"], MIB)
        self.assertEqual(result["coreResidencyUnit"], "ultra-packed-tile")
        self.assertTrue(result["exactTileInventoryAvailable"])
        self.assertFalse(result["deviceActivityAllocationVerified"])
        self.assertLess(result["sharedCorePartitionBytes"], result["maximumPackedOwnerBytes"])

    def test_bootstrap_is_not_an_inventory_or_fit_claim(self):
        result = self.budget(self.brain(), {})
        self.assertFalse(result["exactTileInventoryAvailable"])
        self.assertEqual(result["maximumPackedOwnerBytes"], 0)
        with self.assertRaises(ValueError):
            self.budget(self.brain(), {"cpuHeapBytes": 0})

    def test_every_inventory_field_is_strict_and_cannot_be_silently_omitted(self):
        for field in self.paging():
            paging = self.paging(); del paging[field]
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.budget(self.brain(), paging)
        for bad in (True, -1, 1.5, 1 << 53):
            paging = self.paging(); paging["minimumPackedTileBytes"] = bad
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.budget(self.brain(), paging)

    def test_real_tile_or_scratch_pressure_pauses_without_reducing_geometry(self):
        for field, count in (("minimumPackedTileBytes", 800 * MIB),
                             ("minimumPackedTileScratchBytes", 200 * MIB)):
            brain = self.brain(); paging = self.paging(); paging[field] = count
            original = dict(vars(brain.config))
            with self.subTest(field=field), self.assertRaises(B.NeuralStateResourcePause) as caught:
                self.budget(brain, paging)
            self.assertTrue(caught.exception.status["noInputDropped"])
            self.assertTrue(caught.exception.status["noNeuralGeometryChanged"])
            self.assertEqual(vars(brain.config), original)

    def test_manual_minimum_can_exceed_auto_share_without_a_negative_core_budget(self):
        paging = self.paging(); paging["minimumPackedTileBytes"] = 600 * MIB
        result = self.budget(self.brain(), paging)
        self.assertGreaterEqual(result["corePartitionBytes"], paging["minimumPackedTileBytes"])
        self.assertLessEqual(result["sharedCorePartitionBytes"] + result["manualContextRamReservationBytes"]
            + result["trainingTransferPartitionBytes"], result["residualEnvelopeBytes"])
        with self.assertRaises(B.NeuralStateResourcePause):
            self.budget(self.brain(mode="auto"), paging)

    def test_native_cortical_readouts_are_included_in_requested_context_not_double_billed(self):
        first = self.paging(); first["corticalReadoutBytesPerToken"] = 0
        second = self.paging()
        a = self.budget(self.brain(), first)
        b = self.budget(self.brain(), second)
        self.assertEqual(b["manualContextRamReservationBytes"] - a["manualContextRamReservationBytes"], 1024 * 48)
        self.assertEqual(b["routerCoreReservationBytes"], 4096)
        self.assertTrue(b["recurrentPackedCacheShared"])

    def test_device_ceiling_never_authorizes_gpu_work_or_double_counts_admitted_bytes(self):
        brain = self.brain(device="cuda:0")
        brain.resource_policy.selected = {"enabled": True, "liveCeilingBytes": 100 * MIB,
            "remainingBytes": 2 * MIB}
        paging = self.paging(); paging["acceleratorAdmittedByDevice"] = {"cuda:0": MIB}
        result = self.budget(brain, paging)
        self.assertEqual(result["acceleratorCoreHotBytes"], 3 * MIB)
        self.assertFalse(result["deviceActivityAllocationVerified"])
        brain.resource_policy.selected["enabled"] = False
        self.assertEqual(self.budget(brain, paging)["acceleratorCoreHotBytes"], 0)

    def test_all_old_tiers_keep_actual_original_dispatch_and_report_shape(self):
        for tier in ("micro", "personal", "gpu", "workstation"):
            brain = self.brain(tier=tier, mode="auto")
            with self.subTest(tier=tier), patch.object(U, "ultra_native_residency_budget", side_effect=AssertionError("Ultra invoked")):
                result = self.budget(brain, {})
                self.assertEqual(result["sharedCorePartitionBytes"], 495 * MIB)
                self.assertEqual(result["routerCoreReservationBytes"], 0)
                self.assertNotIn("coreResidencyUnit", result)
                self.assertNotIn("exactTileInventoryAvailable", result)

    def test_actual_context_configuration_consumes_typed_tile_inventory_not_legacy_owners(self):
        brain = self.brain()
        for name, value in dict(storage_pool_bytes=0, working_attention_scratch_budget_bytes=None,
                training_scratch_budget_bytes=0, disk_state_offload=True).items():
            setattr(brain.config, name, value)
        topology = {"devices": [{"id": "ram:system", "kind": "ram", "memoryGroupId": "ram:system"},
            {"id": "gpu:one", "kind": "gpu", "backend": "cuda", "executionDevice": "cuda:0",
             "memoryGroupId": "gpu:one", "unifiedMemory": False, "nativeComputeSupported": True,
             "totalBytes": 1024 * MIB, "availableBytes": 1024 * MIB}]}
        brain.resource_policy.device_resources = types.SimpleNamespace(settings={}, topology=lambda: topology,
            budgets=lambda _readings: [{"deviceId": "gpu:one", "memoryGroupId": "gpu:one",
                "enabled": True, "ceilingBytes": 1024 * MIB}])
        paging = self.paging()
        class TypedCore:
            def status(self): return paging
            def fixed_control_residency(self): return {"cuda:0": 2048}
            @property
            def _owners(self): raise AssertionError("legacy buffer enumeration")
        class Activity:
            def status(self): return {"residentBytes": 0}
            def configure_retained_context_pools(self, pools): self.pools = pools
        brain.core_pager = TypedCore()
        brain.working_attention_pager = Activity()
        brain.working_attention_pager.resource_policy = brain.resource_policy
        brain._native_core_budget_for_device = lambda paging: self.budget(brain, paging)
        brain._reclaim_packed_for_context = lambda *_args: None
        brain._trainable_modules = lambda: (_ for _ in ()).throw(AssertionError("legacy tree enumeration"))
        brain.decoder.configure_working_attention = lambda pager: None
        # No router_state_pager exists: Ultra must not debit a second cache.
        B.AdaptiveBrain._configure_working_attention_resources(brain)
        pool = brain.working_attention_pager.pools[0]
        self.assertEqual(pool["minimumPackedTileBytes"], MIB)
        self.assertNotIn("minimumPackedOwnerBytes", pool)
        self.assertEqual(pool["controlReserveBytes"], 2048)
        self.assertEqual(brain._working_attention_envelope["sharedPartition"]["mode"], "manual-current-tile-minimums")
        self.assertEqual(brain._working_attention_envelope["activityCapacityBytes"],
            self.budget(brain, paging)["manualContextRamReservationBytes"])

    def test_actual_manual_reclaim_trims_typed_cache_without_touching_retained_context(self):
        brain = self.brain()
        cancelled, reclaimed = [], []
        brain.working_attention_pager = types.SimpleNamespace(check_cancelled=lambda: cancelled.append(True))
        brain.core_pager = types.SimpleNamespace(reclaim_for_context=lambda *args, **kwargs: reclaimed.append((args, kwargs)))
        B.AdaptiveBrain._reclaim_packed_for_context(brain, torch.device("cpu"), 8192)
        self.assertEqual(reclaimed[0][0], (torch.device("cpu"), 8192))
        self.assertIs(reclaimed[0][1]["cancelled"], brain.working_attention_pager.check_cancelled)
        self.assertEqual(cancelled, [True])
        brain.config.working_memory_mode = "auto"
        B.AdaptiveBrain._reclaim_packed_for_context(brain, torch.device("cpu"), 8192)
        self.assertEqual(len(reclaimed), 1)


if __name__ == "__main__": unittest.main()
