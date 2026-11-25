"""Genuine Basic component snapshot controls, without a brain or learning.

Disk selection injects only a scoped low-available-RAM reading at the genuine
policy reservation. It does not forge a policy lease, Main grant or model plan,
and is not evidence of real hardware memory pressure.
"""
from __future__ import annotations

from dataclasses import replace
import hashlib
import os
import unittest
from unittest.mock import patch

import torch

from .test_basic_cold_tables import BasicColdTableTests as _Fixture
from omni_core import basic_batch_snapshot as S
from omni_core.device_resources import DeviceResourceManager
from omni_core.drive_pool import DrivePoolManager


class BasicSnapshotPublicationTests(unittest.TestCase):
    setUpClass = classmethod(_Fixture.setUpClass.__func__)
    retire_native = classmethod(_Fixture.retire_native.__func__)
    setUp = _Fixture.setUp
    retire = _Fixture.retire
    pager = _Fixture.pager
    activity = _Fixture.activity
    born = _Fixture.born
    raw = staticmethod(_Fixture.raw)
    reference = _Fixture.reference

    def forced_disk(self):
        actual = self.policy.reserve_ram
        reading = self.policy.readings(fresh_memory_sample=True)
        refused = replace(reading, available_memory_bytes=0)
        def reserve(count, purpose):
            if purpose == "Basic complete compressed-byte/RNG beforeimage":
                with patch.object(self.policy, "reading_provider", lambda: refused):
                    return actual(count, purpose)
            return actual(count, purpose)
        return patch.object(self.policy, "reserve_ram", reserve)

    def state(self, domain):
        return tuple((owner._canonical_state, owner._digests()) for owner in domain._owners.values())

    def test_original_ram_snapshot_control_and_rng_path_are_unchanged(self):
        domain, _views = self.born("ram-snapshot")
        before, rng, head = self.state(domain), domain._rng_state(), domain._learning_head
        global_rng = torch.get_rng_state().clone()
        snapshot = S.BasicBatchSnapshot.capture(domain)
        self.assertIsNone(snapshot._disk_publication)
        self.assertIsNone(snapshot._disk)
        snapshot.restore(); snapshot.close()
        self.assertIsNone(domain._batch_snapshot)
        self.assertEqual(self.state(domain), before)
        self.assertTrue(torch.equal(domain._rng_state(), rng))
        self.assertIs(domain._learning_head, head)
        self.assertTrue(torch.equal(torch.get_rng_state(), global_rng))

    def test_original_disk_snapshot_uses_actual_writer_holder_then_retires_it(self):
        domain, _views = self.born("disk-snapshot")
        before, rng, head = self.state(domain), domain._rng_state(), domain._learning_head
        global_rng = torch.get_rng_state().clone()
        with self.forced_disk(): snapshot = S.BasicBatchSnapshot.capture(domain)
        publication = snapshot._disk_publication
        held = publication.fd
        path = snapshot._disk_path
        self.assertIs(snapshot._disk._file_retirement.publication, publication)
        self.assertTrue(publication.published); self.assertTrue(path.is_file())
        self.assertEqual(os.fstat(held).st_size, path.stat().st_size)
        snapshot.restore(); snapshot.close()
        self.assertTrue(publication.closed); self.assertFalse(path.exists())
        with self.assertRaises(OSError): os.fstat(held)
        self.assertIsNone(domain._batch_snapshot)
        self.assertEqual(self.state(domain), before)
        self.assertTrue(torch.equal(domain._rng_state(), rng))
        self.assertIs(domain._learning_head, head)
        self.assertTrue(torch.equal(torch.get_rng_state(), global_rng))

    def test_writer_return_loss_retains_actual_basic_owner_before_disk_wrapper_exists(self):
        domain, _views = self.born("lost-snapshot-ack")
        before, rng, head = self.state(domain), domain._rng_state(), domain._learning_head
        original = S.atomic_save_tensors_bounded
        def lost(*arguments, **settings):
            original(*arguments, **settings)
            raise OSError("actual Basic beforeimage writer return ACK lost")
        with self.forced_disk(), patch.object(S, "atomic_save_tensors_bounded", lost):
            with self.assertRaisesRegex(OSError, "return ACK") as raised:
                S.BasicBatchSnapshot.capture(domain)
        snapshot = raised.exception.retirement_owner
        self.assertIs(domain._batch_snapshot, snapshot)
        self.assertIsNone(snapshot._disk)
        publication = snapshot._disk_publication
        held, path = publication.fd, snapshot._disk_path
        self.assertTrue(publication.published); self.assertTrue(path.is_file())
        snapshot.close()
        self.assertTrue(publication.closed); self.assertFalse(path.exists())
        with self.assertRaises(OSError): os.fstat(held)
        self.assertIsNone(domain._batch_snapshot)
        self.assertEqual(self.state(domain), before)
        self.assertTrue(torch.equal(domain._rng_state(), rng))
        self.assertIs(domain._learning_head, head)

    def test_actual_basic_selected_beforeimage_uses_supported_original_pool_suffix(self):
        domain, _views = self.born("selected-disk-snapshot")
        drive = self.directory / "selected-drive"; drive.mkdir()
        backing = drive / ".omni-spill-component"; backing.mkdir()
        original, owned = drive.stat(), backing.stat()
        with self.ledger._transaction() as db:
            db.execute("INSERT INTO drive_pools VALUES(?,?,?,?,?,?,?,?,?)", ("basic-selected", str(drive), str(backing),
                str(original.st_dev), str(original.st_ino), str(owned.st_dev), str(owned.st_ino), "basic-component-volume", 1))
            db.execute("INSERT INTO drive_access VALUES(?,?)", (self.policy.shared_resource_owner_id, "basic-selected"))
        settings = dict(version=1, allocations=[dict(deviceId="storage:" + hashlib.sha256(str(drive).encode()).hexdigest()[:24],
            enabled=True, mode="manual", percent=100, autoIncrease=False)], allowStorageSpill=True,
            autoIncreaseStorage=False, storageDirectories=[str(drive)])
        self.policy.device_resources = DeviceResourceManager(settings, policy=self.policy)
        self.policy.device_resources._drive_pool = DrivePoolManager(self.policy, settings)
        before, rng = self.state(domain), domain._rng_state()
        with self.forced_disk(): snapshot = S.BasicBatchSnapshot.capture(domain)
        self.assertEqual(snapshot._disk_path.suffix, ".packed-rollback")
        self.assertEqual(snapshot._disk_path.parent.parent, backing)
        self.assertIsNotNone(snapshot._placed)
        self.assertTrue(snapshot._disk_publication.published)
        path = snapshot._disk_path
        snapshot.restore(); snapshot.close()
        self.assertFalse(path.exists())
        self.assertEqual(self.state(domain), before)
        self.assertTrue(torch.equal(domain._rng_state(), rng))


del _Fixture

if __name__ == "__main__": unittest.main()
