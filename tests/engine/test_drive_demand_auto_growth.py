"""Tiny selected-drive/SQLite DATA checks; no brain, Torch or GPU work."""
import copy
import hashlib
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest


SOURCE = Path(__file__).resolve().parents[2] / "engine" / "omni_core"
PACKAGE = "omni_drive_demand_data_fixture"
package = ModuleType(PACKAGE)
package.__path__ = [str(SOURCE)]
sys.modules[PACKAGE] = package


def data_module(name):
    spec = importlib.util.spec_from_file_location(PACKAGE + "." + name, SOURCE / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


data_module("demand_allocation")
LEDGER = data_module("shared_resource_ledger")
DRIVE = data_module("drive_pool")
KIB = 1024


class DriveDemandGrowthTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="omni-drive-demand-data-")
        self.root = Path(self.temporary.name)
        self.ledger = LEDGER.SharedResourceLedger(self.root / "quota.sqlite3", process_alive=lambda _: True)
        self.owner = "drive-data-only"
        self.ledger.register_owner(self.owner, 1024 * KIB)
        self.roots = []
        with self.ledger._transaction() as db:
            for index in range(2):
                root = self.root / ("drive-%d" % index)
                root.mkdir()
                backing = root / ".omni-spill-data-fixture"
                backing.mkdir()
                source, owned = root.stat(), backing.stat()
                db.execute("INSERT INTO drive_pools VALUES(?,?,?,?,?,?,?,?,?)", (str(index), str(root), str(backing),
                    str(source.st_dev), str(source.st_ino), str(owned.st_dev), str(owned.st_ino), "data-volume-%d" % index, 100 - index))
                db.execute("INSERT INTO drive_access VALUES(?,?)", (self.owner, str(index)))
                self.roots.append(root)
        self.free = {str(root): 64 * KIB for root in self.roots}
        self.settings = {"version": 1, "allocations": [{"deviceId": "storage:" + hashlib.sha256(str(root).encode()).hexdigest()[:24],
            "enabled": True, "mode": "manual", "percent": 50, "autoIncrease": True} for root in self.roots],
            "allowStorageSpill": True, "autoIncreaseStorage": True, "storageDirectories": [str(root) for root in self.roots]}
        policy = SimpleNamespace(shared_ledger=self.ledger, shared_resource_owner_id=self.owner,
            configured_disk_reserve=0, _adaptive_disk_reserve=lambda _: 0)
        self.manager = DRIVE.DrivePoolManager(policy, self.settings,
            disk_usage=lambda root: SimpleNamespace(total=128 * KIB, free=self.free[str(root)]))
        self.leases = []

    def tearDown(self):
        for lease in self.leases:
            if lease.path.exists():
                lease.path.unlink()
            lease.backing_closed() if lease.allocated else lease.release()
        self.temporary.cleanup()

    def allocate(self, byte_count):
        lease = self.manager.allocate(byte_count, "DATA fixture", ".activity")
        self.leases.append(lease)
        return lease

    def limit(self, pool_id="0"):
        with self.ledger._transaction() as db:
            row = db.execute("SELECT ceiling FROM drive_limits WHERE owner=? AND pool_id=?", (self.owner, pool_id)).fetchone()
            return row[0] if row else 0

    def test_allocate_really_grows_the_selected_ledger_limit_without_changing_preferences(self):
        before = copy.deepcopy(self.settings)
        selected = self.allocate(32 * KIB)
        self.assertEqual(selected.grant["pool_id"], "0")  # Existing measured-speed order.
        self.assertGreater(self.limit(), 32 * KIB)
        group = self.ledger.drive_usage(self.owner)[0]
        self.assertLess(group["pendingBytes"] * 10, group["largestConfiguredPoolBytes"] * 9)
        self.assertEqual(self.ledger.status()["largestConfiguredPoolBytes"], 1024 * KIB)
        self.assertEqual(self.settings, before)
        proposal = next(iter(self.manager.demand_proposals().values()))
        self.assertTrue(proposal["proposalOnly"])
        self.assertFalse(proposal["preferencesMutated"])

    def test_existing_open_backing_growth_counts_only_the_next_additional_upper_bound(self):
        lease = self.allocate(28 * KIB)
        descriptor = lease.open()
        try:
            os.ftruncate(descriptor, 28 * KIB)
        finally:
            os.close(descriptor)
        lease.commit(path=lease.path, promised_bytes=28 * KIB, retain_open_backing=True)
        identity, token = lease.path.stat().st_ino, lease.quota.token
        self.assertEqual(self.limit(), 32 * KIB)
        lease.extend_promise(32 * KIB)
        self.assertEqual((lease.path.stat().st_ino, lease.quota.token), (identity, token))
        proposal = next(iter(self.manager.demand_proposals().values()))
        self.assertEqual(proposal["requiredBytes"], 32 * KIB)
        self.assertGreater(self.limit(), 32 * KIB)
        self.assertEqual(self.ledger.status()["physicalSpillUsageBytes"], 32 * KIB)
        self.assertEqual(self.ledger.status()["pendingSpillBytes"], 0)

    def test_growth_never_expands_the_shared_pool_or_ignores_other_group_charges(self):
        self.ledger.register_owner(self.owner, 32 * KIB)
        self.allocate(16 * KIB)
        grant, selection = self.manager._selected()[1]
        proposed = self.manager._proposed_ceiling(grant, selection,
            SimpleNamespace(total=128 * KIB, free=64 * KIB), 0, 32 * KIB)
        self.assertEqual(proposed, 16 * KIB)
        proposal = self.manager.demand_proposals()[selection["deviceId"]]
        self.assertEqual(proposal["authorizedMaximumBytes"], 16 * KIB)
        self.assertFalse(proposal["fitsSelectedMargin"])
        with self.assertRaises(LEDGER.SharedQuotaPause):
            self.allocate(32 * KIB)
        self.assertEqual(self.ledger.status()["pendingSpillBytes"], 16 * KIB)
        self.assertEqual(self.ledger.status()["largestConfiguredPoolBytes"], 32 * KIB)

    def test_remembered_selection_does_not_bypass_live_free_space(self):
        first = self.allocate(4096)
        first.release()
        self.leases.remove(first)
        for root in self.roots:
            self.free[str(root)] = 4096
        with self.assertRaises(LEDGER.SharedQuotaPause):
            self.allocate(8192)
        self.assertEqual(self.ledger.status()["pendingSpillBytes"], 0)
        self.assertEqual(self.limit(), 32 * KIB)

    def test_storage_auto_switch_and_unselected_paths_keep_their_authority(self):
        self.settings["autoIncreaseStorage"] = False
        with self.assertRaises(LEDGER.SharedQuotaPause):
            self.allocate(40 * KIB)
        self.assertEqual(self.manager.demand_proposals(), {})
        self.settings["autoIncreaseStorage"] = True
        self.settings["storageDirectories"] = [str(self.root / "not-authorized")]
        with self.assertRaises(LEDGER.SharedQuotaPause) as error:
            self.allocate(4096)
        self.assertTrue(error.exception.status["storageAuthorizationRequired"])
        self.assertEqual(self.ledger.status()["pendingSpillBytes"], 0)

    def test_explicit_percentage_change_does_not_retain_an_old_selection(self):
        first = self.allocate(4096)
        first.release()
        self.leases.remove(first)
        self.assertEqual(self.limit(), 32 * KIB)
        self.settings["allocations"][0]["percent"] = 25
        self.allocate(4096)
        self.assertEqual(self.limit(), 16 * KIB)


if __name__ == "__main__":
    unittest.main()
