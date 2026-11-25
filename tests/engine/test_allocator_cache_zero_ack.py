"""Exact real SQLite retirement on a deterministic unified-allocator sample."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from tests.engine import test_ultra_device_resources as fixture

D, L, O = fixture.D, fixture.L, fixture.O


def ram_rows(ledger):
    with ledger._transaction() as db:
        return dict(db.execute("SELECT token,bytes FROM leases WHERE kind='ram'"))


@unittest.skipUnless(torch.backends.mps.is_available(), "Metal resource manager required")
class AllocatorCacheRetirementCases(unittest.TestCase):
    def test_uncertain_shrink_uses_durable_bytes_before_fresh_growth(self):
        for target, lost_ack in ((1024, False), (1024, True), (0, False), (0, True)):
            with self.subTest(target=target, lost_ack=lost_ack), TemporaryDirectory() as directory:
                ledger = L.SharedResourceLedger(Path(directory) / "quota.sqlite")
                policy = O.ResourcePolicy(Path(directory), shared_ledger=ledger,
                    hardware_tier="ultra-workstation", execution_device="cpu", shared_resource_owner_id="brain-device",
                    device_resource_settings={"version": 1, "allocations": [], "allowStorageSpill": False,
                        "autoIncreaseStorage": False, "storageDirectories": []})
                status = policy.status(fresh_memory_sample=True)
                self.assertTrue(status["ramAdmissionVerified"])
                fixture.DeviceStorageCases.main_grant(SimpleNamespace(policy=policy, ledger=ledger,
                    ram_budget=status["systemRamBudgetBytes"]))
                owner = D.UltraDeviceResources(policy)
                observed = [4096]
                with patch.object(torch.mps, "current_allocated_memory", side_effect=lambda: observed[0]), \
                        patch.object(torch.mps, "driver_allocated_memory", side_effect=lambda: observed[0]):
                    try:
                        self.assertTrue(owner.require_context_capacity("mps", 0)["targetReached"])
                        original = owner._cache_ram[0]
                        exact_token, = ram_rows(ledger)
                        shrink = ledger.shrink_pending_ram
                        attempts = []
                        fault = OSError("exact partial shrink acknowledgement lost")

                        def uncertain(token, amount):
                            attempts.append((token, amount))
                            if len(attempts) == 1:
                                if lost_ack: shrink(token, amount)
                                raise fault
                            return shrink(token, amount)

                        observed[0] = target
                        with patch.object(ledger, "shrink_pending_ram", side_effect=uncertain):
                            with self.assertRaises(D.UltraDeviceCustodyError) as caught:
                                owner.retry_cleanup()
                            self.assertIs(caught.exception.operation_error, fault)
                            self.assertEqual(ram_rows(ledger), {exact_token: target if lost_ack else 4096})
                            observed[0] = 3072
                            owner.retry_cleanup()
                            actual = ram_rows(ledger)
                            self.assertEqual(sum(actual.values()), 3072)
                            if lost_ack and target == 0:
                                self.assertNotIn(exact_token, actual)
                                self.assertFalse(any(entry is original for entry in owner._cache_ram))
                            else:
                                self.assertEqual(actual[exact_token], target if lost_ack else 3072)
                                self.assertIs(owner._cache_ram[0], original)
                            self.assertEqual(attempts, [(exact_token, target)] if lost_ack else [(exact_token, target), (exact_token, 3072)])
                            self.assertEqual(owner.status()["pendingRamRetirements"], 0)
                    finally:
                        observed[0] = 0
                        owner.close()
                    self.assertEqual(ram_rows(ledger), {})

    def test_zero_cache_lease_retries_only_release_before_regrowth(self):
        for lost_ack in (False, True):
            with self.subTest(lost_ack=lost_ack), TemporaryDirectory() as directory:
                ledger = L.SharedResourceLedger(Path(directory) / "quota.sqlite")
                policy = O.ResourcePolicy(Path(directory), shared_ledger=ledger,
                    hardware_tier="ultra-workstation", execution_device="cpu",
                    shared_resource_owner_id="brain-device",
                    device_resource_settings={"version": 1, "allocations": [], "allowStorageSpill": False,
                        "autoIncreaseStorage": False, "storageDirectories": []})
                status = policy.status(fresh_memory_sample=True)
                self.assertTrue(status["ramAdmissionVerified"])
                fixture.DeviceStorageCases.main_grant(SimpleNamespace(policy=policy, ledger=ledger,
                    ram_budget=status["systemRamBudgetBytes"]))
                owner = D.UltraDeviceResources(policy)
                # Script just the observations; both the original manager
                # preflight and the actual on-disk lease operations run.
                observed = [4096]
                with patch.object(torch.mps, "current_allocated_memory", side_effect=lambda: observed[0]), \
                        patch.object(torch.mps, "driver_allocated_memory", side_effect=lambda: observed[0]):
                    saved = None
                    try:
                        self.assertTrue(owner.require_context_capacity("mps", 0)["targetReached"])
                        entry, = owner._cache_ram
                        self.assertEqual(entry["size"], 4096)
                        saved = token = entry["lease"]._lease.token
                        self.assertEqual(ram_rows(ledger), {token: 4096})
                        original_release, original_shrink = ledger.release, ledger.shrink_pending_ram
                        attempts, shrinks = [], []
                        refusal = OSError("exact cache release ACK refusal")
                        second = OSError("second exact cache release refusal")

                        def retire(actual):
                            if actual != token:
                                return original_release(actual)
                            attempts.append(actual)
                            if len(attempts) == 1:
                                if lost_ack:
                                    original_release(actual)
                                raise refusal
                            if len(attempts) == 2:
                                raise second
                            return original_release(actual)

                        def shrink(actual, amount):
                            shrinks.append((actual, amount))
                            return original_shrink(actual, amount)

                        observed[0] = 0
                        with patch.object(ledger, "release", side_effect=retire), \
                                patch.object(ledger, "shrink_pending_ram", side_effect=shrink):
                            with self.assertRaises(D.UltraDeviceCustodyError) as first:
                                owner.retry_cleanup()
                            self.assertIs(first.exception.operation_error, refusal)
                            self.assertEqual(ram_rows(ledger), {} if lost_ack else {token: 0})
                            # A later growth observation does not replace or
                            # forgive the original zero-sized lease receipt.
                            observed[0] = 8192
                            with self.assertRaises(D.UltraDeviceCustodyError) as retry:
                                owner.retry_cleanup()
                            self.assertIs(retry.exception.operation_error, second)
                            self.assertEqual(ram_rows(ledger), {} if lost_ack else {token: 0})
                            owner.retry_cleanup()
                            self.assertEqual(shrinks, [(token, 0)])
                            self.assertEqual(attempts, [token, token, token])
                        self.assertEqual(owner.status()["retainedUnifiedAllocatorRamBytes"], 8192)
                        self.assertNotIn(token, ram_rows(ledger))
                    finally:
                        # Fixtures may exercise broken stock. Retire only the
                        # exact private test token and then the actual owner.
                        if saved is not None:
                            ledger.release(saved)
                        observed[0] = 0
                        owner.close()
                    self.assertEqual(ram_rows(ledger), {})
                    self.assertEqual(owner.status()["processRuntimeTransfers"], ())
