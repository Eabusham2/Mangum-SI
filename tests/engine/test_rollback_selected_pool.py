"""Actual PlacedSpillLease joins; injected tiny volume limits, not hardware claims."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

import torch

from .test_multi_drive_spill import MultiDriveSpillTests as _Fixture
from omni_core.bounded_tensor_io import atomic_save_tensors_bounded, _begin_owned_tensor_publication


CHILD = r'''
import json,os,sys
from pathlib import Path
from types import SimpleNamespace
import torch
from omni_core.offload import ResourcePolicy,ResourceReading,GIB
from omni_core.shared_resource_ledger import SharedResourceLedger
from omni_core.device_resources import DeviceResourceManager
from omni_core.drive_pool import DrivePoolManager
from omni_core.bounded_tensor_io import atomic_save_tensors_bounded,_begin_owned_tensor_publication
root=Path(sys.argv[1]);settings=json.loads(sys.argv[2]);mode=sys.argv[3]
ledger=SharedResourceLedger(root/'quota.sqlite3')
policy=ResourcePolicy(root/'child',reading_provider=lambda:ResourceReading(16*GIB,12*GIB,1024,500*GIB,300*GIB),
    shared_resource_owner_id='fixture-a',shared_storage_pool_bytes=32768,shared_ledger=ledger)
policy.device_resources=DeviceResourceManager(settings,policy=policy,torch_module=SimpleNamespace())
policy.device_resources._drive_pool=DrivePoolManager(policy,settings,disk_usage=lambda _path:SimpleNamespace(total=500*GIB,free=16385))
lease=policy.allocate_spill_file(8192,'actual selected snapshot','.packed-rollback')
publication=_begin_owned_tensor_publication(lease.path)
if mode=='after':
    original=os.replace
    def replace(*arguments,**options):original(*arguments,**options);os._exit(0)
    os.replace=replace
def chunk(*_parts):
    if mode=='before':os._exit(0)
atomic_save_tensors_bounded(lease.path,{'codes':torch.arange(4096,dtype=torch.int64).to(torch.uint8)},
    chunk_bytes=4096,on_chunk=chunk,spill_lease=lease,_publication=publication)
raise AssertionError('selected crash hook was not reached')
'''


class RollbackSelectedPoolTests(unittest.TestCase):
    setUp = _Fixture.setUp
    tearDown = _Fixture.tearDown
    policy = _Fixture.policy

    def test_original_selected_lease_prepares_temp_without_arbitrary_retarget_and_finishes(self):
        policy = self.policy()
        lease = policy.allocate_spill_file(8192, "actual selected snapshot", ".packed-rollback")
        publication = _begin_owned_tensor_publication(lease.path)
        try:
            atomic_save_tensors_bounded(lease.path, {"codes": torch.arange(4096, dtype=torch.int64).to(torch.uint8)},
                spill_lease=lease, _publication=publication)
            with self.assertRaises(ValueError): lease.bind_path(lease.path.with_name("foreign"))
            self.assertGreater(self.ledger.status()["physicalSpillUsageBytes"], 0)
            with self.ledger._transaction() as db:
                row = db.execute("SELECT path,publication FROM leases WHERE token=?", (lease.quota.token,)).fetchone()
            self.assertEqual(row[0], str(lease.path.absolute()))
            self.assertEqual(json.loads(row[1])["phase"], "complete")
        finally:
            publication.close(); lease.backing_closed(); lease.release()
        self.assertFalse(lease.path.exists()); self.assertEqual(self.ledger.status()["physicalSpillUsageBytes"], 0)

    def test_existing_orphan_collector_cleans_only_proven_created_temp_or_final(self):
        for mode in ("before", "after"):
            with self.subTest(mode=mode):
                self.policy()  # Install the same actual fixture access rows.
                environment = dict(os.environ)
                environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[2] / "engine")
                result = subprocess.run([sys.executable, "-c", CHILD, str(self.root), json.dumps(self.settings), mode],
                    env=environment, capture_output=True, text=True, timeout=30)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.ledger.reconcile_owner("fixture-a")
                with self.ledger._transaction() as db:
                    row = db.execute("SELECT path,publication FROM leases WHERE publication IS NOT NULL").fetchone()
                self.assertIsNotNone(row)
                actual = Path(row[0]); self.assertTrue(actual.exists())
                self.assertEqual(actual.suffix == ".tmp", mode == "before")
                preserved = actual.parent / "user-data.txt"; preserved.write_bytes(b"never sweep the directory")
                recovered = self.policy()
                manager = recovered.device_resources._drive_pool
                with patch.object(self.ledger, "file_publication_cleanup_allowed", side_effect=InterruptedError("actual orphan collector Stop")):
                    with self.assertRaisesRegex(InterruptedError, "collector Stop"):
                        manager.cleanup_stale(manager._selected())
                self.assertTrue(actual.exists())
                manager.cleanup_stale(manager._selected())
                self.assertFalse(actual.exists())
                self.assertEqual(preserved.read_bytes(), b"never sweep the directory")
                self.assertEqual(self.ledger.status()["physicalSpillUsageBytes"], 0)


del _Fixture

if __name__ == "__main__": unittest.main()
