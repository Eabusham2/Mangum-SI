"""Actual tiny page files; injected two-volume capacity/identity fixtures."""
import gc
import hashlib
import os
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from omni_core.device_resources import DeviceResourceManager
from omni_core.bounded_tensor_io import BoundedTensorFile, atomic_save_tensors_bounded
from omni_core.drive_pool import DrivePoolManager, PlacedSpillLease
from omni_core.native_core_paging import NativeCorePager
from omni_core.router_state_paging import RouterStatePager
from omni_core.offload import GIB, NeuralStateResourcePause, ResourcePolicy, ResourceReading
from omni_core.shared_resource_ledger import SharedResourceLedger
from omni_core.working_attention_paging import WorkingAttentionPager, WorkingAttentionCancelled, SavedActivityTensor


_SELECTED_FIXED_KV = (os.name == "posix" and sys.implementation.name == "cpython" and not hasattr(sys, "monitoring")
    and all(hasattr(os, item) for item in ("pread", "pwrite", "statvfs")))


class MultiDriveSpillTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="omni-two-drive-")
        self.root = Path(self.temporary.name)
        self.roots = [self.root / "drive-a", self.root / "drive-b"]
        self.backings = []
        self.ledger = SharedResourceLedger(self.root / "quota.sqlite3")
        # Explicit tiny volume headroom, independent of the removed fixed
        # 20-GiB reserve. This forces actual two-drive quota fallback.
        self.free = {str(root): 16 * 1024 + 1 for root in self.roots}
        with self.ledger._transaction() as db:
            for index, root in enumerate(self.roots):
                root.mkdir()
                backing = root / (".omni-spill-fixture-%d" % index); backing.mkdir()
                self.backings.append(backing)
                original, owned = root.stat(), backing.stat()
                db.execute("INSERT INTO drive_pools VALUES(?,?,?,?,?,?,?,?,?)", (str(index), str(root), str(backing),
                    str(original.st_dev), str(original.st_ino), str(owned.st_dev), str(owned.st_ino), "fixture-volume-%d" % index, 100-index))
        self.settings = {"version": 1, "allocations": [{"deviceId": "storage:" + hashlib.sha256(str(root).encode()).hexdigest()[:24],
            "enabled": True, "mode": "manual", "percent": 100, "autoIncrease": False} for root in self.roots],
            "allowStorageSpill": True, "autoIncreaseStorage": False, "storageDirectories": [str(root) for root in self.roots]}
        self.pagers = []

    def tearDown(self):
        for pager in self.pagers:
            pager.close()
        gc.collect()
        self.temporary.cleanup()

    def policy(self, owner="fixture-a", *, authorize=True, pool=32 * 1024):
        if authorize:
            with self.ledger._transaction() as db:
                for index in range(2): db.execute("INSERT OR IGNORE INTO drive_access VALUES(?,?)", (owner, str(index)))
        value = ResourcePolicy(self.root / "instance" / owner, reading_provider=lambda: ResourceReading(
            total_memory_bytes=16*GIB, available_memory_bytes=12*GIB, process_memory_bytes=1024,
            disk_total_bytes=500*GIB, disk_free_bytes=300*GIB), shared_resource_owner_id=owner,
            shared_storage_pool_bytes=pool, shared_ledger=self.ledger)
        value.device_resources = DeviceResourceManager(self.settings, policy=value, torch_module=SimpleNamespace())
        value.device_resources._drive_pool = DrivePoolManager(value, self.settings,
            disk_usage=lambda path: SimpleNamespace(total=500*GIB, free=self.free[str(path)]))
        return value

    def native(self, policy):
        pager = NativeCorePager(self.root / "local-pages", cpu_hot_bytes=0, accelerator_hot_bytes=0,
            resource_policy=policy, reserve_disk=policy.require_disk)
        self.pagers.append(pager)
        return pager

    def test_native_pages_really_span_two_drives_and_live_maps_remain_charged(self):
        policy = self.policy()
        pager = self.native(policy)
        first, second = nn.Module(), nn.Module()
        a = pager.allocate(first, "value", (12 * 1024,), fill=7); first.register_buffer("value", a); pager.attach(first, loaded=True)
        b = pager.allocate(second, "value", (12 * 1024,), fill=9); second.register_buffer("value", b); pager.attach(second, loaded=True)
        pager.flush()
        paths = list(pager._owned_files)
        self.assertEqual({path.parent.parent for path in paths}, set(self.backings))
        self.assertFalse(pager.directory.exists())
        self.assertEqual(int(a.sum()), 12 * 1024 * 7)
        self.assertEqual(int(b.sum()), 12 * 1024 * 9)
        exported = self.root / "portable-state.safetensors"
        atomic_save_tensors_bounded(exported, {"first": a, "second": b})
        portable = BoundedTensorFile(exported)
        self.assertTrue(torch.equal(portable.tensor("first"), a))
        self.assertTrue(torch.equal(portable.tensor("second"), b))
        self.assertNotIn(b".omni-spill-", exported.read_bytes())
        charged = self.ledger.status()["physicalSpillUsageBytes"]
        self.assertGreaterEqual(charged, 24 * 1024)
        pager.close()
        self.assertEqual(self.ledger.status()["physicalSpillUsageBytes"], charged)
        self.assertFalse(any(path.exists() for path in paths))
        del a, b
        gc.collect()
        self.assertEqual(self.ledger.status()["physicalSpillUsageBytes"], 0)

    def test_native_selected_release_can_acknowledge_after_its_session_directory_is_gone(self):
        pager, owner = self.native(self.policy()), nn.Module()
        owner.register_buffer("value", pager.allocate(owner, "value", (4096,), fill=23))
        pager.attach(owner, loaded=True)
        path, = pager._owned_files
        lease = pager._quota_leases[path]
        release = lease.release
        stop = InterruptedError("original quota and empty session committed before ACK")

        def interrupted():
            release()
            raise stop

        with patch.object(lease, "release", interrupted), self.assertRaises(InterruptedError) as caught:
            pager.close()
        self.assertIs(caught.exception, stop)
        self.assertFalse(path.parent.exists())
        self.assertIs(pager._quota_leases[path], lease)
        self.assertFalse(pager.close()["osHeldResidue"])
        self.assertNotIn(path, pager._owned_files)

    @unittest.skipUnless(os.name == "posix", "POSIX unlink of a mapped inode")
    def test_native_selected_lost_unlink_ack_retains_a_live_view_charge(self):
        pager, owner = self.native(self.policy()), nn.Module()
        owner.register_buffer("value", pager.allocate(owner, "value", (4096,), fill=23))
        pager.attach(owner, loaded=True)
        path, = pager._owned_files
        alias = owner.value.view(-1)[1:]
        original_unlink = os.unlink
        stop = InterruptedError("original unlink completed before ACK")

        def interrupted(name, *, dir_fd=None):
            original_unlink(name, dir_fd=dir_fd)
            if Path(name).name == path.name:
                raise stop

        supports = set(os.supports_dir_fd)
        if original_unlink in supports: supports.add(interrupted)
        charged = self.ledger.status()["physicalSpillUsageBytes"]
        self.assertGreater(charged, 0)
        with patch.object(os, "unlink", interrupted), patch.object(os, "supports_dir_fd", supports), \
                self.assertRaises(InterruptedError) as caught:
            pager.close()
        self.assertIs(caught.exception, stop)
        self.assertFalse(path.exists())
        self.assertFalse(pager.close()["osHeldResidue"])
        self.assertTrue(bool(alias.eq(23).all()))
        self.assertEqual(self.ledger.status()["physicalSpillUsageBytes"], charged)
        del alias
        gc.collect()
        self.assertEqual(self.ledger.status()["physicalSpillUsageBytes"], 0)

    def test_activity_pages_roundtrip_on_both_selected_volumes(self):
        policy = self.policy()
        pager = WorkingAttentionPager(self.root / "local-activity", resident_budget_bytes=0,
            scratch_budget_bytes=32*1024, device_tile_budget_bytes=128*1024, resource_policy=policy)
        self.pagers.append(pager)
        values = [torch.arange(3072, dtype=torch.float32), torch.arange(3072, dtype=torch.float32) * 2]
        identifiers = [pager.save_page(value) for value in values]
        self.assertEqual({page.path.parent.parent for page in pager._pages.values()}, set(self.backings))
        for identifier, expected in zip(identifiers, values):
            self.assertTrue(torch.equal(pager.read_page(identifier), expected))
        self.assertEqual(pager.status()["logicalSpillBytes"], 24 * 1024)
        pager.close()
        self.assertEqual(self.ledger.status()["physicalSpillUsageBytes"], 0)

    def test_retained_kv_only_spills_exact_pages_to_the_original_selected_drive(self):
        policy = self.policy()
        policy.probe_path.mkdir(parents=True)
        policy.execution_device = "cpu"
        pager = WorkingAttentionPager(policy.probe_path / "activity", resident_budget_bytes=24,
            scratch_budget_bytes=24 * 1024, device_tile_budget_bytes=128 * 1024, page_tokens=2,
            resource_policy=policy, retained_kv_spill_only=True)
        self.pagers.append(pager)
        with self.assertRaisesRegex(NeuralStateResourcePause, "retained KV"):
            pager.reserve_owned_spill(4)
        expected = torch.arange(10, dtype=torch.float32).reshape(1, 1, 5, 2)
        sequence = pager.sequence(expected)
        try:
            paths = [pager._pages[identifier].path for identifier in sequence.pages if pager._pages[identifier].path is not None]
            self.assertTrue(paths)
            self.assertTrue(all(path.parent.parent in self.backings for path in paths))
            self.assertFalse(pager.directory.exists())
            self.assertTrue(torch.equal(sequence.read(0, 5, torch.device("cpu")), expected))
        finally:
            sequence.close()
        self.assertFalse(any(path.exists() for path in paths))
        self.assertEqual(self.ledger.status()["physicalSpillUsageBytes"], 0)
        with self.ledger._transaction() as db:
            db.execute("DELETE FROM drive_access WHERE owner=?", (policy.shared_resource_owner_id,))
        with self.assertRaisesRegex(NeuralStateResourcePause, "select the requested spill directories"):
            pager.sequence(expected)
        self.assertFalse(pager.directory.exists())
        self.assertEqual(self.ledger.status()["physicalSpillUsageBytes"], 0)

    def test_retained_kv_uses_external_room_before_the_faster_checkpoint_volume(self):
        policy = self.policy()
        policy.probe_path.mkdir(parents=True)
        policy.execution_device = "cpu"
        with self.ledger._transaction() as db:
            db.execute("INSERT INTO spill_volumes(device,physical_group) VALUES(?,?)",
                (str(policy.probe_path.stat().st_dev), "fixture-volume-0"))
        pager = WorkingAttentionPager(policy.probe_path / "activity", resident_budget_bytes=24,
            scratch_budget_bytes=16 * 1024, device_tile_budget_bytes=128 * 1024, page_tokens=2,
            resource_policy=policy, retained_kv_spill_only=True)
        self.pagers.append(pager)
        sequence = pager.sequence(torch.arange(10, dtype=torch.float32).reshape(1, 1, 5, 2))
        try:
            saved = [pager._pages[item].path for item in sequence.pages if pager._pages[item].path is not None]
            self.assertTrue(saved)
            self.assertTrue(all(path.parent.parent == self.backings[1] for path in saved))
        finally:
            sequence.close()

    def _fixed_kv_quota_rows(self):
        with self.ledger._transaction() as db:
            return (
                db.execute("SELECT token,state,bytes,identity,path,held,pool_group FROM leases "
                           "WHERE kind='spill' ORDER BY token").fetchall(),
                db.execute("SELECT identity,bytes,path,pool_group,physical FROM files ORDER BY identity").fetchall(),
            )

    def _fixed_selected_pair(self, *, split):
        unit = max(4096, int(os.statvfs(self.roots[0]).f_frsize))
        self.assertEqual(unit, max(4096, int(os.statvfs(self.roots[1]).f_frsize)))
        # Same real filesystem, two independently granted selected-volume
        # fixtures. Charge one actual filesystem allocation unit per tail.
        self.free = {str(self.roots[0]): (unit if split else 2 * unit) + 1,
                     str(self.roots[1]): unit + 1}
        policy = self.policy(owner="fixed-kv-" + ("split" if split else "same"), pool=2 * unit)
        pager = WorkingAttentionPager(self.root / "local-fixed-activity", resident_budget_bytes=0,
            scratch_budget_bytes=2 * unit, device_tile_budget_bytes=128 * 1024, resource_policy=policy, page_tokens=4)
        self.pagers.append(pager)
        bits = [0, -0x80000000, 1, 0x7FC01234, 0x3F012345, -0x400001, -0x7FFFFF, 0x3E400000]
        words = torch.tensor([bits[(index + row) % len(bits)] for row in range(4) for index in range(8)],
                             dtype=torch.int32).reshape(1, 1, 4, 8)
        sources = words.view(torch.float32), words.roll(3, dims=-1).flip(-2).view(torch.float32)
        sequences, pages, identities, roots = [], [], [], []
        for source in sources:
            sequence = pager.sequence(source[..., :1, :], _fixed_tail=True)
            sequences.append(sequence)
            (identifier,) = sequence.pages
            page = pager._pages[identifier]
            lease = page.quota_lease
            self.assertIs(type(lease), PlacedSpillLease)
            self.assertIs(page.backing.native_lease, lease.quota)
            self.assertEqual(page.path, lease.path)
            info = page.path.stat()
            self.assertEqual((page.capacity, page.allocated_size, lease.promised_bytes,
                              info.st_size, info.st_blocks * 512), (unit,) * 5)
            self.assertIn(page.path.parent.parent, self.backings)
            pages.append(page)
            identities.append((page.path, info.st_dev, info.st_ino, lease))
            roots.append(Path(lease.grant["path"]))
        self.assertEqual(roots, self.roots if split else self.roots[:1] * 2)
        self.assertFalse(pager.directory.exists())
        quota = self._fixed_kv_quota_rows()
        self.assertEqual(len(quota[0]), 2)
        self.assertEqual(len(quota[1]), 2)
        self.assertEqual({row[1] for row in quota[0]}, {"allocated"})
        self.assertEqual({row[6] for row in quota[0]}, {f"fixture-volume-{i}" for i in range(2 if split else 1)})
        self.assertEqual(self.ledger.status()["physicalSpillUsageBytes"], 2 * unit)
        self._assert_fixed_pair_prefix(sequences, sources, pages, count=1)
        return pager, tuple(sequences), sources, tuple(pages), tuple(identities), roots, quota, unit

    def _assert_fixed_pair_prefix(self, sequences, sources, pages, *, count):
        for sequence, source, page in zip(sequences, sources, pages):
            expected = source[..., :count, :]
            actual = sequence.read(0, count, torch.device("cpu"))
            self.assertEqual((sequence.length, tuple(sequence.ends), sequence.shape),
                             (count, (count,), tuple(expected.shape)))
            self.assertTrue(torch.equal(actual.contiguous().view(torch.int32), expected.contiguous().view(torch.int32)))
            payload = expected.movedim(-2, 0).contiguous().view(torch.uint8).numpy().tobytes()
            self.assertEqual((page.size, page.digest), (len(payload), hashlib.sha256(payload).hexdigest()))

    def _assert_fixed_selected_append(self, pager, sequences, sources, pages, identities, quota, unit):
        def unexpected(*_args, **_kwargs):
            self.fail("fixed selected KV append attempted a new allocation or fell back to local spill")

        with patch.object(pager.resource_policy, "allocate_spill_file", new=unexpected), \
                patch.object(pager.resource_policy, "reserve_spill", new=unexpected), \
                patch.object(self.ledger, "reserve_drive", new=unexpected):
            self.assertTrue(pager.append_fixed_kv_pair(*sequences, *(part[..., 1:, :] for part in sources)))
        self._assert_fixed_pair_prefix(sequences, sources, pages, count=4)
        for page, (path, device, inode, lease) in zip(pages, identities):
            info = page.path.stat()
            self.assertEqual((page.path, info.st_dev, info.st_ino), (path, device, inode))
            self.assertIs(page.quota_lease, lease)
            self.assertEqual((page.capacity, info.st_size, info.st_blocks * 512), (unit,) * 3)
        self.assertEqual(self._fixed_kv_quota_rows(), quota)
        self.assertEqual(self.ledger.status()["physicalSpillUsageBytes"], 2 * unit)
        self.assertEqual(pager.status()["peakSpillBytes"], 2 * unit)
        self.assertFalse(pager.directory.exists())
        for sequence in sequences:
            sequence.close()
        pager.close()
        self.assertEqual(self._fixed_kv_quota_rows(), ([], []))
        self.assertEqual(self.ledger.status()["physicalSpillUsageBytes"], 0)

    @unittest.skipUnless(_SELECTED_FIXED_KV, "selected fixed KV needs ordinary CPython and positional I/O")
    @torch.no_grad()
    def test_fixed_kv_uses_two_original_paid_extents_on_one_selected_drive(self):
        pager, sequences, sources, pages, identities, _roots, quota, unit = self._fixed_selected_pair(split=False)
        self._assert_fixed_selected_append(pager, sequences, sources, pages, identities, quota, unit)

    @unittest.skipUnless(_SELECTED_FIXED_KV, "selected fixed KV needs ordinary CPython and positional I/O")
    @torch.no_grad()
    def test_fixed_kv_uses_two_original_paid_extents_across_selected_drives(self):
        # A previous owner may contribute a larger authorized ceiling to a
        # group. Start with this test's own pool ledger to force two drives.
        pager, sequences, sources, pages, identities, _roots, quota, unit = self._fixed_selected_pair(split=True)
        self._assert_fixed_selected_append(pager, sequences, sources, pages, identities, quota, unit)

    @unittest.skipUnless(_SELECTED_FIXED_KV, "selected fixed KV needs ordinary CPython and positional I/O")
    @torch.no_grad()
    def test_fixed_kv_revoked_second_drive_refuses_before_writing_either_suffix(self):
        pager, sequences, sources, pages, identities, _roots, quota, unit = self._fixed_selected_pair(split=True)
        value_lease = pages[1].quota_lease
        grant = pager.resource_policy.shared_resource_owner_id, value_lease.grant["pool_id"]
        originals = tuple(page.path.read_bytes() for page in pages)
        with self.ledger._transaction() as db:
            db.execute("DELETE FROM drive_access WHERE owner=? AND pool_id=?", grant)
        try:
            with patch.object(os, "pwrite", wraps=os.pwrite) as write, self.assertRaises(NeuralStateResourcePause):
                pager.append_fixed_kv_pair(*sequences, *(part[..., 1:, :] for part in sources))
            write.assert_not_called()
            self.assertEqual(tuple(seq.length for seq in sequences), (1, 1))
            self.assertEqual(tuple(page.path.read_bytes() for page in pages), originals)
            self.assertEqual(self._fixed_kv_quota_rows(), quota)
            self.assertEqual(self.ledger.status()["physicalSpillUsageBytes"], 2 * unit)
            self.assertFalse(pager.directory.exists())
        finally:
            with self.ledger._transaction() as db:
                db.execute("INSERT OR IGNORE INTO drive_access VALUES(?,?)", grant)
        self._assert_fixed_pair_prefix(sequences, sources, pages, count=1)
        self._assert_fixed_selected_append(pager, sequences, sources, pages, identities, quota, unit)

    @unittest.skipUnless(_SELECTED_FIXED_KV, "selected fixed KV needs ordinary CPython and positional I/O")
    @torch.no_grad()
    def test_fixed_kv_zero_free_space_on_second_drive_refuses_before_either_write(self):
        pager, sequences, sources, pages, identities, roots, quota, unit = self._fixed_selected_pair(split=True)
        originals = tuple(page.path.read_bytes() for page in pages)
        measured_drive = str(roots[1])
        available = self.free[measured_drive]
        self.free[measured_drive] = 0
        try:
            with patch.object(os, "pwrite", wraps=os.pwrite) as write, self.assertRaises(NeuralStateResourcePause):
                pager.append_fixed_kv_pair(*sequences, *(part[..., 1:, :] for part in sources))
            write.assert_not_called()
            self._assert_fixed_pair_prefix(sequences, sources, pages, count=1)
            self.assertEqual(tuple(page.path.read_bytes() for page in pages), originals)
            self.assertEqual(self._fixed_kv_quota_rows(), quota)
            self.assertEqual(self.ledger.status()["physicalSpillUsageBytes"], 2 * unit)
            self.assertFalse(pager.directory.exists())
        finally:
            self.free[measured_drive] = available
        self._assert_fixed_selected_append(pager, sequences, sources, pages, identities, quota, unit)

    @unittest.skipUnless(_SELECTED_FIXED_KV, "selected fixed KV needs ordinary CPython and positional I/O")
    @torch.no_grad()
    def test_fixed_kv_detached_drive_after_first_suffix_never_publishes_either_cursor(self):
        pager, sequences, sources, pages, identities, roots, quota, unit = self._fixed_selected_pair(split=True)
        originals = tuple(page.path.read_bytes() for page in pages)
        prefixes = tuple((seq.length, seq.shape, tuple(seq.ends), page.size, page.digest) for seq, page in zip(sequences, pages))
        writes, displaced = [], []
        detached = self.root / "detached-other-fixed-kv-drive"
        pwrite = os.pwrite

        def append_then_detach_other(fd, payload, offset):
            info = os.fstat(fd)
            index = next(i for i, original in enumerate(identities) if original[1:3] == (info.st_dev, info.st_ino))
            result = pwrite(fd, payload, offset)
            self.assertGreaterEqual(offset, prefixes[index][3])
            writes.append(index)
            if not displaced:
                other = 1 - index
                roots[other].rename(detached)
                displaced.append(other)
            return result

        try:
            with patch.object(os, "pwrite", new=append_then_detach_other), \
                    self.assertRaises((OSError, ValueError, NeuralStateResourcePause)):
                pager.append_fixed_kv_pair(*sequences, *(part[..., 1:, :] for part in sources))
            (other,) = displaced
            self.assertEqual(writes, [1 - other])
            self.assertEqual(tuple((seq.length, seq.shape, tuple(seq.ends), page.size, page.digest)
                                   for seq, page in zip(sequences, pages)), prefixes)
            self.assertEqual((detached / pages[other].path.relative_to(roots[other])).read_bytes(), originals[other])
            first = pages[1 - other]
            self.assertEqual(first.path.read_bytes()[:first.size], originals[1 - other][:first.size])
            self.assertEqual(self._fixed_kv_quota_rows(), quota)
            self.assertEqual(self.ledger.status()["physicalSpillUsageBytes"], 2 * unit)
            self.assertFalse(pager.directory.exists())
        finally:
            if displaced:
                detached.rename(roots[displaced[0]])
        self._assert_fixed_pair_prefix(sequences, sources, pages, count=1)
        self._assert_fixed_selected_append(pager, sequences, sources, pages, identities, quota, unit)

    @unittest.skipUnless(_SELECTED_FIXED_KV, "selected fixed KV needs ordinary CPython and positional I/O")
    @torch.no_grad()
    def test_fixed_kv_revocation_after_both_suffix_writes_fences_pair_publication(self):
        pager, sequences, sources, pages, identities, _roots, quota, unit = self._fixed_selected_pair(split=True)
        grant = pager.resource_policy.shared_resource_owner_id, pages[0].quota_lease.grant["pool_id"]
        prefixes = tuple(page.path.read_bytes()[:page.size] for page in pages)
        pwrite = os.pwrite
        writes, revoked = set(), []

        def append_then_revoke(fd, payload, offset):
            info = os.fstat(fd)
            result = pwrite(fd, payload, offset)
            writes.add((info.st_dev, info.st_ino))
            if len(writes) == 2 and not revoked:
                with self.ledger._transaction() as db:
                    db.execute("DELETE FROM drive_access WHERE owner=? AND pool_id=?", grant)
                revoked.append(True)
            return result

        try:
            with patch.object(os, "pwrite", new=append_then_revoke), self.assertRaises(NeuralStateResourcePause):
                pager.append_fixed_kv_pair(*sequences, *(part[..., 1:, :] for part in sources))
            self.assertEqual(writes, {item[1:3] for item in identities})
            self.assertEqual(revoked, [True])
            self.assertEqual(tuple(seq.length for seq in sequences), (1, 1))
            self.assertEqual(tuple(page.path.read_bytes()[:page.size] for page in pages), prefixes)
            self.assertEqual(self._fixed_kv_quota_rows(), quota)
            self.assertEqual(self.ledger.status()["physicalSpillUsageBytes"], 2 * unit)
            self.assertFalse(pager.directory.exists())
        finally:
            with self.ledger._transaction() as db:
                db.execute("INSERT OR IGNORE INTO drive_access VALUES(?,?)", grant)
        self._assert_fixed_pair_prefix(sequences, sources, pages, count=1)
        self._assert_fixed_selected_append(pager, sequences, sources, pages, identities, quota, unit)

    def test_activity_spill_does_not_charge_a_selected_drive_replacement_at_commit(self):
        pager = WorkingAttentionPager(self.root / "local-activity", resident_budget_bytes=0,
            scratch_budget_bytes=32*1024, device_tile_budget_bytes=128*1024, resource_policy=self.policy())
        self.pagers.append(pager)
        source = torch.arange(16, dtype=torch.float32).reshape(4, 4)
        original = source.numpy().tobytes()
        replacement = b"F" * len(original)
        parked, foreign = self.root / "parked-activity", self.root / "foreign-activity"
        recorded = []
        commit = self.ledger.commit_spill

        def replace_at_commit(token, path, *args, **kwargs):
            path = Path(path)
            self.assertIn(path.parent.parent, self.backings)
            self.assertFalse(recorded)
            self.assertEqual(path.read_bytes(), original)
            recorded.append((token, path))
            path.rename(parked)
            path.write_bytes(replacement)
            return commit(token, path, *args, **kwargs)

        try:
            with patch.object(self.ledger, "commit_spill", new=replace_at_commit), self.assertRaises((ValueError, OSError)):
                pager.save_page(source)
            (token, path), = recorded
            self.assertEqual(parked.read_bytes(), original)
            self.assertEqual(path.read_bytes(), replacement)
            page, = pager._pages.values()
            self.assertTrue(page.retire_unreturned)
            self.assertIsNone(page.path)
            self.assertEqual(page.backing.native_lease.token, token)
            with self.ledger._transaction() as db:
                state, identity, held, promised, named = db.execute(
                    "SELECT state,identity,held,bytes,path FROM leases WHERE token=?", (token,)).fetchone()
                self.assertEqual(db.execute("SELECT identity FROM files").fetchall(), [])
            self.assertEqual((state, identity, held, named), ("pending", None, 0, str(path)))
            self.assertGreaterEqual(promised, len(original))
            self.assertEqual(self.ledger.status()["pendingSpillBytes"], promised)
        finally:
            if parked.exists():
                _, named = recorded[0]
                if named.exists(): named.rename(foreign)
                parked.rename(named)
        pager.close()
        self.assertEqual(self.ledger.status()["pendingSpillBytes"], 0)
        self.assertEqual(self.ledger.status()["physicalSpillUsageBytes"], 0)
        self.assertEqual(foreign.read_bytes(), replacement)

    def test_activity_retirement_retains_detached_drive_and_retries_a_lost_placed_release_ack(self):
        policy = self.policy()
        pager = WorkingAttentionPager(self.root / "local-activity", resident_budget_bytes=0,
            scratch_budget_bytes=32*1024, device_tile_budget_bytes=128*1024, resource_policy=policy)
        self.pagers.append(pager)
        source = torch.arange(1024, dtype=torch.float32)
        identifier = pager.save_page(source)
        page = pager._pages[identifier]
        lease = page.quota_lease
        drive = next(root for root in self.roots if page.path.is_relative_to(root))
        detached = self.root / "temporarily-unplugged-working-page"
        moved = detached / page.path.relative_to(drive)
        charged = self.ledger.status()["physicalSpillUsageBytes"]
        self.assertGreater(charged, 0)
        drive.rename(detached)
        try:
            with self.assertRaises(OSError): pager.release_page(identifier)
            self.assertTrue(moved.is_file())
            self.assertIs(pager._pages[identifier], page)
            self.assertIs(page.quota_lease, lease)
            self.assertEqual(self.ledger.status()["physicalSpillUsageBytes"], charged)
        finally:
            detached.rename(drive)
        self.assertTrue(torch.equal(pager.read_page(identifier), source))

        original = lease.release
        stop = InterruptedError("lost acknowledgement after selected-drive spill release")
        def lost_ack():
            original()
            raise stop
        with patch.object(lease, "release", lost_ack), self.assertRaises(InterruptedError) as caught:
            pager.release_page(identifier)
        self.assertIs(caught.exception, stop)
        self.assertIs(pager._pages[identifier], page)
        self.assertFalse(page.path.parent.exists())
        self.assertEqual(self.ledger.status()["physicalSpillUsageBytes"], 0)
        pager.release_page(identifier)
        self.assertNotIn(identifier, pager._pages)

    def test_global_pool_is_largest_instance_not_sum_and_shared_volume_is_not_doubled(self):
        one, two = self.policy("one"), self.policy("two")
        a = one.allocate_spill_file(16*1024, "fixture", ".activity")
        b = two.allocate_spill_file(16*1024, "fixture", ".activity")
        try:
            self.assertNotEqual(a.grant["pool_id"], b.grant["pool_id"])
            self.assertEqual(self.ledger.status()["largestConfiguredPoolBytes"], 32*1024)
            with self.assertRaises(NeuralStateResourcePause):
                two.allocate_spill_file(1, "fixture", ".activity")
        finally:
            a.release(); b.release()
        with self.ledger._transaction() as db:
            db.execute("UPDATE drive_pools SET physical_group='shared-fixture-volume'")
        a = one.allocate_spill_file(12*1024, "fixture", ".activity")
        try:
            with self.assertRaises(NeuralStateResourcePause):
                two.allocate_spill_file(12*1024, "fixture", ".activity")
        finally: a.release()

    def test_imported_paths_without_owner_grants_cannot_write(self):
        policy = self.policy(authorize=False)
        with self.assertRaises(NeuralStateResourcePause) as error:
            policy.allocate_spill_file(4096, "fixture", ".activity")
        self.assertTrue(error.exception.status["storageAuthorizationRequired"])
        self.assertFalse(any(list(root.iterdir()) for root in self.backings))
        self.assertEqual(self.ledger.status()["pendingSpillBytes"], 0)

    def test_allocation_failure_and_cancellation_release_only_owned_pending_files(self):
        policy = self.policy()
        pager = self.native(policy)
        sentinel = self.roots[0] / "user-file.txt"; sentinel.write_text("untouched")
        with patch("omni_core.native_core_paging.mmap.mmap", side_effect=OSError("fixture map failed")), self.assertRaises(OSError):
            pager.allocate(nn.Module(), "value", (4096,), fill=1)
        self.assertEqual(self.ledger.status()["pendingSpillBytes"], 0)
        self.assertEqual(self.ledger.status()["physicalSpillUsageBytes"], 0)
        calls = 0
        def cancel():
            nonlocal calls
            calls += 1
            if calls == 2: raise WorkingAttentionCancelled("fixture stop")
        with self.assertRaises(WorkingAttentionCancelled):
            policy.allocate_spill_file(4096, "fixture", ".activity", cancelled=cancel)
        self.assertEqual(self.ledger.status()["pendingSpillBytes"], 0)
        self.assertEqual(sentinel.read_text(), "untouched")
        self.assertFalse(any(list(root.iterdir()) for root in self.backings))

    def test_rate_order_actual_free_space_and_explicit_auto_increase(self):
        with self.ledger._transaction() as db: db.execute("UPDATE drive_pools SET rate=1000 WHERE pool_id='1'")
        policy = self.policy(pool=64*1024)
        selected = policy.allocate_spill_file(4096, "fixture", ".activity")
        self.assertEqual(selected.grant["pool_id"], "1")
        selected.release()
        self.free[str(self.roots[1])] = 0
        fallback = policy.allocate_spill_file(4096, "fixture", ".activity")
        self.assertEqual(fallback.grant["pool_id"], "0"); fallback.release()
        self.free[str(self.roots[0])] = 32 * 1024
        with self.assertRaises(NeuralStateResourcePause): policy.allocate_spill_file(24*1024, "fixture", ".activity")
        self.settings["allocations"][0]["autoIncrease"] = True
        with self.assertRaises(NeuralStateResourcePause): policy.allocate_spill_file(24*1024, "fixture", ".activity")
        self.settings["autoIncreaseStorage"] = True
        grown = policy.allocate_spill_file(24*1024, "fixture", ".activity")
        self.assertEqual(grown.grant["pool_id"], "0"); grown.release()

    def test_replaced_root_and_caller_selected_file_path_fail_closed(self):
        policy = self.policy()
        lease = policy.allocate_spill_file(4096, "fixture", ".activity")
        try:
            with self.assertRaises(ValueError): lease.bind_path(self.root / "user-data")
        finally: lease.release()
        old = self.backings[0].with_name("old-backing")
        self.backings[0].rename(old)
        self.backings[0].mkdir()
        with self.assertRaises(ValueError): policy.allocate_spill_file(4096, "fixture", ".activity")

    def test_activity_staging_failure_does_not_leak_pending_quota(self):
        policy = self.policy()
        pager = WorkingAttentionPager(self.root / "local-activity", resident_budget_bytes=0,
            scratch_budget_bytes=32*1024, device_tile_budget_bytes=128*1024, resource_policy=policy)
        self.pagers.append(pager)
        with patch.object(torch.Tensor, "numpy", side_effect=MemoryError("fixture staging failure")), self.assertRaises(MemoryError):
            pager.save_page(torch.ones(1024))
        self.assertEqual(self.ledger.status()["pendingSpillBytes"], 0)
        self.assertEqual(self.ledger.status()["physicalSpillUsageBytes"], 0)
        self.assertEqual(pager.status()["livePages"], 0)
        self.assertFalse(any(list(root.iterdir()) for root in self.backings))

    def test_saved_activation_restores_from_another_drive_and_outlives_pager(self):
        policy = self.policy()
        pager = WorkingAttentionPager(self.root / "local-activity", resident_budget_bytes=0,
            scratch_budget_bytes=32*1024, device_tile_budget_bytes=128*1024, resource_policy=policy)
        self.pagers.append(pager)
        expected = torch.arange(3072, dtype=torch.float32)
        saved = SavedActivityTensor(pager, expected)
        restored = saved.restore(torch.device("cpu"))
        self.assertTrue(torch.equal(restored, expected))
        self.assertEqual(saved._restore_image.path.parent.parent, self.backings[1])
        saved.close(); pager.close()
        self.assertTrue(torch.equal(restored, expected))
        self.assertGreaterEqual(self.ledger.status()["physicalSpillUsageBytes"], 12*1024)
        del restored, saved
        gc.collect()
        self.assertEqual(self.ledger.status()["physicalSpillUsageBytes"], 0)

    def test_new_manager_reclaims_only_registered_dead_job_backings(self):
        policy = self.policy()
        previous = policy.allocate_spill_file(4096, "fixture", ".activity")
        descriptor = previous.open(os.O_WRONLY)
        os.write(descriptor, b"x" * 4096); os.close(descriptor)
        previous.commit(path=previous.path)
        old_path = previous.path
        sentinel = self.backings[0] / "user-file.txt"; sentinel.write_text("untouched")
        with self.ledger._transaction() as db:
            db.execute("UPDATE leases SET pid=2000000000 WHERE token=?", (previous.quota.token,))
        self.ledger.process_alive = lambda pid: pid == os.getpid()
        recovered = self.policy()
        current = recovered.allocate_spill_file(4096, "fixture", ".activity")
        try:
            self.assertFalse(old_path.exists())
            self.assertEqual(self.ledger.status()["physicalSpillUsageBytes"], 0)
            self.assertEqual(sentinel.read_text(), "untouched")
        finally: current.release()

    def test_private_mcp_media_uses_authorized_drive_and_registered_dead_source_cleanup_only(self):
        policy = self.policy()
        previous = policy.allocate_spill_file(4096, "private MCP media", ".mcp-media")
        descriptor = previous.open(os.O_WRONLY)
        os.write(descriptor, b"private reviewed source" * 32); os.close(descriptor)
        previous.commit(path=previous.path)
        old_path = previous.path
        self.assertIn(old_path.parent.parent, self.backings)
        sentinel = self.backings[0] / "user-photo.png"; sentinel.write_bytes(b"untouched")
        with self.ledger._transaction() as db:
            db.execute("UPDATE leases SET pid=2000000000 WHERE token=?", (previous.quota.token,))
        self.ledger.process_alive = lambda pid: pid == os.getpid()
        recovered = self.policy()
        current = recovered.allocate_spill_file(4096, "private MCP media", ".mcp-media")
        try:
            self.assertFalse(old_path.exists())
            self.assertEqual(sentinel.read_bytes(), b"untouched")
            self.assertEqual(self.ledger.status()["physicalSpillUsageBytes"], 0)
        finally:
            current.release()
        denied = self.policy("no-media-authority", authorize=False)
        with self.assertRaises(NeuralStateResourcePause):
            denied.allocate_spill_file(4096, "private MCP media", ".mcp-media")

    def test_live_backing_alias_prevents_dead_job_cleanup(self):
        policy = self.policy()
        previous = policy.allocate_spill_file(4096, "fixture", ".activity")
        descriptor = previous.open(os.O_WRONLY)
        os.write(descriptor, b"x" * 4096); os.close(descriptor)
        previous.commit(path=previous.path)
        alias = previous.path.with_name("f" * 32 + ".activity")
        os.link(previous.path, alias)
        shared = self.ledger.reserve("fixture-a", "spill", 4096)
        shared.bind_path(alias); shared.commit(path=alias)
        with self.ledger._transaction() as db:
            self.assertEqual(self.ledger._drive_status(db, "fixture-volume-0")["chargedBytes"], 4096)
        with self.ledger._transaction() as db:
            db.execute("UPDATE leases SET pid=2000000000 WHERE token=?", (previous.quota.token,))
        self.ledger.process_alive = lambda pid: pid == os.getpid()
        recovered = self.policy()
        current = recovered.allocate_spill_file(4096, "fixture", ".activity")
        try:
            self.assertTrue(previous.path.exists())
            self.assertTrue(alias.exists())
        finally:
            current.release(); previous.path.unlink(); previous.release(); alias.unlink(); shared.release()

    def test_detached_drive_is_not_mistaken_for_a_deleted_backing(self):
        policy = self.policy()
        lease = policy.allocate_spill_file(4096, "fixture", ".activity")
        descriptor = lease.open(os.O_WRONLY)
        os.write(descriptor, b"x" * 4096); os.close(descriptor)
        lease.commit(path=lease.path)
        detached = self.root / "temporarily-detached-drive"
        self.roots[0].rename(detached)
        try:
            lease.release()
            self.ledger.reconcile_owner("fixture-a")
            self.assertEqual(self.ledger.status()["physicalSpillUsageBytes"], 4096)
        finally:
            detached.rename(self.roots[0])
        lease.path.unlink(); lease.release()
        self.assertEqual(self.ledger.status()["physicalSpillUsageBytes"], 0)

    def test_preopen_native_spill_keeps_its_exact_lease_while_selected_drive_is_detached(self):
        policy = self.policy()
        pager = self.native(policy)
        created, attempts = [], []
        stop, lost = InterruptedError("Stop before selected-drive open"), OSError("selected-drive release refused")
        allocate, release = policy.allocate_spill_file, self.ledger.release_unopened_spill

        def allocation(*args, **kwargs):
            lease = allocate(*args, **kwargs)
            created.append(lease)
            original = lease.bind_path
            def bind(path):
                original(path)
                raise stop
            lease.bind_path = bind
            return lease

        def release_once(token, path):
            attempts.append(token)
            if len(attempts) == 1: raise lost
            return release(token, path)

        with patch.object(policy, "allocate_spill_file", allocation), \
                patch.object(self.ledger, "release_unopened_spill", release_once):
            with self.assertRaises(InterruptedError) as stopped:
                pager.allocate(nn.Module(), "value", (1024,))
            self.assertIs(stopped.exception, stop)
            self.assertIs(stop.cleanup_error, lost)
            lease, = created
            self.assertIs(pager._quota_leases[lease.path], lease)
            self.assertFalse(lease.path.exists())
            drive = next(root for root in self.roots if lease.path.is_relative_to(root))
            detached = self.root / "temporarily-unplugged-before-open"
            drive.rename(detached)
            try:
                pager.close()
                self.assertEqual(attempts, [lease.quota.token])
                self.assertIs(pager._quota_leases[lease.path], lease)
                self.assertGreater(self.ledger.status()["pendingSpillBytes"], 0)
            finally: detached.rename(drive)
            self.assertEqual(pager.close()["filesUnlinked"], 0)
            self.assertEqual(attempts, [lease.quota.token, lease.quota.token])
            self.assertNotIn(lease.path, pager._quota_leases)
            self.assertEqual(self.ledger.status()["pendingSpillBytes"], 0)

    def test_disabled_spill_does_not_fall_back_to_an_unselected_local_drive(self):
        for roots in ([], self.settings["storageDirectories"]):
            self.settings["storageDirectories"] = roots
            self.settings["allowStorageSpill"] = False
            policy = self.policy()
            with self.assertRaisesRegex(NeuralStateResourcePause, "spill is disabled"):
                policy.allocate_spill_file(4096, "fixture", ".activity")
        self.assertEqual(self.ledger.status()["physicalSpillUsageBytes"], 0)

    def test_ram_only_saved_activation_round_trip_needs_no_disk_image(self):
        self.settings["storageDirectories"] = []
        self.settings["allowStorageSpill"] = False
        policy = self.policy()
        pager = WorkingAttentionPager(self.root / "attention-ram-only", resident_budget_bytes=65536,
            scratch_budget_bytes=65536, device_tile_budget_bytes=65536, resource_policy=policy)
        self.pagers.append(pager)
        expected = torch.arange(128, dtype=torch.float32).reshape(8, 16)
        saved = SavedActivityTensor(pager, expected)
        restored = saved.restore()
        self.assertTrue(torch.equal(restored, expected))
        self.assertIsNone(saved._restore_image)
        self.assertEqual(self.ledger.status()["physicalSpillUsageBytes"], 0)
        saved.close()

    def test_router_controls_use_both_selected_drives_and_retain_live_export_charge(self):
        policy = self.policy()
        pager = RouterStatePager(self.root / "local-router", hot_bytes=0, tile_bytes=65536, journal_ram_bytes=65536, resource_policy=policy)
        self.pagers.append(pager)
        owner = nn.Module()
        first = pager.allocate(owner, "first", (16384,), torch.uint8, fill=0, loading=True)
        owner.register_buffer("first", first)
        second = pager.allocate(owner, "second", (16384,), torch.uint8, fill=0, loading=True)
        owner.register_buffer("second", second)
        entries = list(pager._entries.values())
        self.assertEqual({entry.path.parent.parent for entry in entries}, set(self.backings))
        first.fill_(37); second.fill_(84)
        pager.release_chunk(first, 0, first.numel()); pager.release_chunk(second, 0, second.numel())
        pager.close()
        self.assertEqual(int(first[0]), 37); self.assertEqual(int(second[-1]), 84)
        self.assertEqual(self.ledger.status()["physicalSpillUsageBytes"], 32768)
        del first, second, entries
        gc.collect()
        self.assertEqual(self.ledger.status()["physicalSpillUsageBytes"], 0)

    def test_router_selected_drive_path_receipt_does_not_authorize_replacement_inode(self):
        policy = self.policy()
        pager = RouterStatePager(self.root / "local-router", hot_bytes=0,
            tile_bytes=65536, journal_ram_bytes=0, resource_policy=policy)
        self.pagers.append(pager)
        module = nn.Module()
        size = 16384
        held = pager.allocate(module, "_packed_weights", (size,), torch.uint8, fill=61)
        module.register_buffer("_packed_weights", held)
        path = pager._entries[(id(module), "_packed_weights")].path
        self.assertIn(path.parent.parent, self.backings)
        original = self.root / "moved-router-original"
        path.rename(original)
        path.write_bytes(b"F" * size)
        try:
            with self.assertRaisesRegex(ValueError, "original named file"):
                pager.flush()
            pager.release_owner(module)
            self.assertEqual(path.read_bytes(), b"F" * size)
            self.assertEqual(original.read_bytes(), bytes([61]) * size)
            del held
            gc.collect()
            self.assertEqual(self.ledger.status()["physicalSpillUsageBytes"], size)
        finally:
            if path.exists(): path.rename(self.root / "router-fixture-replacement")
            if original.exists(): original.rename(path)
            pager.close()
        self.assertEqual(self.ledger.status()["physicalSpillUsageBytes"], 0)


if __name__ == "__main__":
    unittest.main()
