"""Actual policy/SQLite quota integration; no brain or device workload."""
from __future__ import annotations

from dataclasses import replace
import importlib
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch


PACKAGE = "_omni_ultra_host_resources_contract"
if PACKAGE not in sys.modules:
    package = types.ModuleType(PACKAGE)
    package.__path__ = [str(Path(__file__).resolve().parents[2] / "engine" / "omni_core")]
    sys.modules[PACKAGE] = package
offload = importlib.import_module(PACKAGE + ".offload")
ledger_module = importlib.import_module(PACKAGE + ".shared_resource_ledger")
host = importlib.import_module(PACKAGE + ".ultra_host_resources")
operators = importlib.import_module(PACKAGE + ".ultra_torch")
connections = importlib.import_module(PACKAGE + ".ultra_connections")


class UltraHostResourceTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory(prefix="omni-ultra-host-")
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        self.environment = patch.dict(os.environ, {}, clear=True)
        self.environment.start()
        self.addCleanup(self.environment.stop)
        self.ledger = ledger_module.SharedResourceLedger(self.root / "quota.sqlite3", process_alive=lambda _pid: True)
        self.reading = offload.ResourceReading(128 * offload.MIB, 112 * offload.MIB,
            offload.MIB, 128 * offload.GIB, 100 * offload.GIB)
        self.policy = self.make_policy("ultra-workstation")
        self.binding = host.UltraHostResources(self.policy)

    def make_policy(self, tier):
        return offload.ResourcePolicy(self.root, hardware_tier=tier,
            ram_reserve_bytes=offload.MIB, disk_reserve_bytes=offload.MIB,
            shared_resource_owner_id="brain/ultra", shared_storage_pool_bytes=offload.MIB,
            shared_ledger=self.ledger, reading_provider=lambda: self.reading)

    def test_ultra_does_not_raise_the_workstation_auto_ceiling(self):
        for speed in (0, 50 * offload.MIB, 200 * offload.MIB, 1000 * offload.MIB):
            self.assertEqual(self.policy._adaptive_system_ram_share("ultra-workstation", speed),
                             self.policy._adaptive_system_ram_share("workstation", speed))
        status = self.binding.status()
        self.assertEqual(status["hardwareTier"], "ultra-workstation")
        self.assertEqual(status["systemRamSharePercent"], 75)
        self.assertFalse(status["hardRssIsolation"])
        self.assertFalse(status["osPhysicalPagePinning"])

    def test_architecture_choices_do_not_grant_different_auto_ram_ceilings(self):
        for tier in ("micro", "personal", "gpu", "workstation", "ultra-workstation"):
            with self.subTest(tier=tier):
                self.assertEqual(self.make_policy(tier).status()["systemRamSharePercent"], 75)

    def test_auto_ram_capacity_and_drive_policy_matches_the_main_planner(self):
        for gib, fast, slow, moderate in ((4, 75, 75, 75), (8, 75, 75, 75),
                (16, 60, 63, 62), (32, 45, 47, 46), (64, 30, 30, 30), (128, 30, 30, 30)):
            for speed, expected in ((0, fast), (offload.GIB, fast),
                    (40 * offload.MIB, slow), (300 * offload.MIB, moderate)):
                with self.subTest(gib=gib, speed=speed):
                    self.reading = replace(self.reading, total_memory_bytes=gib * offload.GIB,
                        available_memory_bytes=gib * offload.GIB - offload.GIB)
                    self.policy.storage_bytes_per_second = speed
                    status = self.policy.status()
                    self.assertEqual(status["systemRamSharePercent"], expected)
                    self.assertEqual(status["systemRamBudgetBytes"],
                        int((gib * offload.GIB - offload.MIB) * expected / 100))

    def test_auto_keeps_its_ceiling_through_pressure_and_unknown_capacity_is_not_admitted(self):
        self.reading = replace(self.reading, total_memory_bytes=32 * offload.GIB,
            available_memory_bytes=31 * offload.GIB)
        selected = self.policy.status()
        self.reading = replace(self.reading, available_memory_bytes=0)
        busy = self.policy.status()
        self.assertEqual(selected["systemRamBudgetBytes"], busy["systemRamBudgetBytes"])
        self.assertTrue(busy["memoryPressure"])
        self.reading = replace(self.reading, total_memory_bytes=None)
        unknown = self.policy.status()
        self.assertEqual(unknown["systemRamBudgetBytes"], 0)
        self.assertFalse(unknown["ramAdmissionVerified"])
        self.assertTrue(unknown["memoryPressure"])

    def test_manual_ram_share_is_not_replaced_by_the_auto_recommendation(self):
        for share in (30, 47.5, 100):
            policy = offload.ResourcePolicy(self.root, hardware_tier="ultra-workstation",
                system_ram_share_percent=share, ram_reserve_bytes=offload.MIB,
                reading_provider=lambda: self.reading)
            self.assertEqual(policy.status()["systemRamSharePercent"], share)

    def test_only_explicit_real_ultra_policies_can_bind(self):
        for policy in (object(), types.SimpleNamespace(hardware_tier="ultra-workstation"),
                       self.make_policy("workstation")):
            with self.assertRaises(ValueError):
                host.UltraHostResources(policy)

    def test_owner_and_temporary_leases_use_the_same_real_ram_escrow(self):
        hooks = self.binding.hooks()
        resident = hooks.acquire(4096, "Ultra resident fixture")
        self.addCleanup(resident.release)
        self.assertEqual(self.ledger.status()["ramEscrowBytes"], 4096)
        with self.binding.temporary(2048, "Ultra bounded transfer fixture"):
            self.assertEqual(self.ledger.status()["ramEscrowBytes"], 6144)
        self.assertEqual(self.ledger.status()["ramEscrowBytes"], 4096)
        resident.release()
        self.assertEqual(self.ledger.status()["ramEscrowBytes"], 0)

    def test_actual_packed_owner_and_old_graph_pin_keep_their_charges(self):
        matrix = connections.UltraConnectionMatrix.from_values(1, 1, [1], [26])
        owner = operators.UltraTorchMatrixOwner("brain/owner", matrix, resources=self.binding.hooks())
        self.addCleanup(owner.close)
        resident = self.ledger.status()["ramEscrowBytes"]
        self.assertGreater(resident, matrix.packed_authoritative_bytes)
        snapshot = owner.capture_projection(pinned_activity_bytes=32)
        self.addCleanup(snapshot.close)
        pinned = self.ledger.status()["ramEscrowBytes"]
        self.assertGreater(pinned, resident)
        snapshot.close()
        self.assertEqual(self.ledger.status()["ramEscrowBytes"], resident)
        owner.close()
        self.assertEqual(self.ledger.status()["ramEscrowBytes"], 0)

    def test_real_policy_pressure_propagates_without_disabling_an_owner(self):
        self.reading = replace(self.reading, available_memory_bytes=0)
        with self.assertRaises(offload.NeuralStateResourcePause) as caught:
            self.binding.hooks().acquire(1024, "Ultra blocked fixture")
        self.assertTrue(caught.exception.status["capacityPersistsAcrossPressure"])
        self.assertEqual(self.ledger.status()["ramEscrowBytes"], 0)

    def test_real_spill_lease_tracks_actual_backing_until_removed(self):
        path = self.root / "owned-page.bin"
        lease = self.binding.reserve_spill(8192, "Ultra owned page fixture")
        self.addCleanup(lease.release)
        lease.bind_path(path)
        path.write_bytes(b"packed fixture")
        lease.commit(path=path)
        self.assertGreater(self.ledger.status()["physicalSpillUsageBytes"], 0)
        lease.release()
        self.assertGreater(self.ledger.status()["physicalSpillUsageBytes"], 0)
        path.unlink()
        self.ledger.reconcile_owner("brain/ultra")
        self.assertEqual(self.ledger.status()["physicalSpillUsageBytes"], 0)

    def test_invalid_requests_never_reach_the_native_allocator(self):
        for count, purpose in ((True, "bad"), (-1, "bad"), (1.0, "bad"),
                               (1 << 53, "bad"), (1, ""), (1, "line\nbreak")):
            for method in (self.binding.reserve_ram, self.binding.reserve_spill):
                with self.subTest(count=count, method=method.__name__):
                    with self.assertRaises(ValueError):
                        method(count, purpose)
        self.assertEqual(self.ledger.status()["ramEscrowBytes"], 0)
        self.assertEqual(self.ledger.status()["physicalSpillUsageBytes"], 0)


if __name__ == "__main__":
    unittest.main()
