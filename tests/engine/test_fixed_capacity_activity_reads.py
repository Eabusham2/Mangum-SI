"""Committed-prefix proofs over a real private full-extent activity file."""
from array import array
from contextlib import contextmanager
import hashlib
import importlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from .test_attention_page_read_session import A, PACKAGE, R, raw_equal


@unittest.skipUnless(os.name == "posix" and hasattr(os, "pwrite"), "physical extent probe requires Unix")
class FixedCapacityActivityReadCases(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory(prefix="fixed-activity-reader-")
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name).resolve()
        unit = max(4096, int(os.statvfs(root).f_frsize))
        ledger_type = importlib.import_module(PACKAGE + ".shared_resource_ledger").SharedResourceLedger
        policy_type = importlib.import_module(PACKAGE + ".offload").ResourcePolicy
        self.ledger = ledger_type(root / "quota.sqlite")
        self.policy = policy_type(root, shared_ledger=self.ledger, shared_resource_owner_id="fixed-reader",
            shared_storage_pool_bytes=unit)
        self.pager = A.WorkingAttentionPager(root / "activity", resource_policy=self.policy,
            resident_budget_bytes=0, scratch_budget_bytes=unit, device_tile_budget_bytes=1 << 20, page_tokens=4)
        self.addCleanup(self.pager.close)
        self.original = torch.tensor([0, -2147483648, 1, 0x7fc01234, 0x3f800000, -0x800000,
            -0x400000, 0x3f000003], dtype=torch.int32).view(torch.float32).reshape(2, 4)
        self.prefix = self.original.view(torch.uint8).numpy().tobytes()
        self.pager.directory.mkdir()
        self.backing = backing = A._ActivitySpill(self.pager.directory / "fixture.activity", "fixture-fixed")
        self.pager._owned_spill_leases[backing.key] = 0
        quota, promised = self.pager._reserve_page_spill(unit, "fixed-reader witness", ".activity", backing=backing)
        self.assertEqual(promised, unit)
        self.path = path = backing.receipt.path
        try:
            backing.open_attempted = True
            fd = backing.descriptor = os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
            backing.receipt.capture(fd)
            backing.descriptor_identity = backing.receipt.identity
            padded = self.prefix + b"Z" * (unit - len(self.prefix))
            self.assertEqual(os.pwrite(fd, padded, 0), unit)
            os.fsync(fd)
            backing.receipt.resized(fd, unit)
            backing.finished = True
            if os.fstat(fd).st_blocks * 512 != unit:
                self.skipTest("private file did not occupy one exact physical allocation unit")
            backing.close_fd()
            quota.bind_path(path)
            backing.held = True
            quota.commit(unit, path=path, promised_bytes=unit, retain_open_backing=True, _expected_file=backing.receipt)
        except BaseException:
            backing.retire()
            self.pager._owned_spill_leases.pop(backing.key, None)
            raise
        self.pager._owned_spill_leases.pop(backing.key)
        self.page = page = A._ActivityPage("fixture-fixed", tuple(self.original.shape), self.original.dtype,
            len(self.prefix), None, path=path, digest=hashlib.sha256(self.prefix).hexdigest(), allocated_size=unit,
            quota_lease=quota, backing=backing, capacity=unit)
        self.pager._pages[page.identifier] = page
        self.pager._allocated_spill_bytes = unit
        self.pager._spill_bytes = page.size
        self.pager._writes_since_policy = unit
        self.assertEqual(self.ledger.status()["physicalSpillUsageBytes"], unit)

    def test_range_checkpoint_reader_and_signatures_never_expose_suffix(self):
        identifier = self.page.identifier
        with R.ReadSession((), activity_pagers=(self.pager,)) as reader:
            self.assertTrue(raw_equal(self.pager.read_page_range(identifier, 1, 2), self.original[1:]))
            self.assertTrue(raw_equal(self.pager.read_page(identifier), self.original))
            self.assertEqual((reader.opened_activity_files, reader.reused_activity_files), (1, 1))
        self.assertEqual(self.page.references, 1)
        self.assertEqual(self.pager._metrics["bytesRead"], len(self.prefix) * 2 + len(self.prefix) // 2)
        with patch.object(self.pager, "check_cancelled", side_effect=AssertionError("source CAS cancellation")), \
                patch.object(self.policy, "reserve_ram", side_effect=AssertionError("source CAS RAM reservation")):
            self.assertEqual(self.pager.content_signatures([identifier], chunk_bytes=3),
                ((identifier, tuple(self.original.shape), str(self.original.dtype), len(self.prefix),
                    hashlib.sha256(self.prefix).hexdigest()),))
        with self.pager._verified_page_file(self.page) as file:
            buffer = bytearray(len(self.prefix) + 12)
            file.seek(0)
            self.assertEqual(file.readinto(buffer), len(self.prefix))
            self.assertEqual(buffer, self.prefix + bytes(12))
            self.assertEqual(file.readinto(buffer), 0)
            typed = array("I", [0] * (len(self.prefix) // 4 + 3))
            file.seek(0)
            self.assertEqual(file.readinto(typed), len(self.prefix))
            self.assertEqual(typed.tobytes(), self.prefix + bytes(12))
            with self.assertRaisesRegex(ValueError, "escaped"):
                file.seek(len(self.prefix) + 1)
        with self.assertRaisesRegex(ValueError, "committed tensor prefix"):
            self.pager._verified_file(self.page)
        self.pager.release_page(identifier)
        self.assertEqual(self.ledger.status()["physicalSpillUsageBytes"], 0)

    def test_aborted_suffix_changes_are_invisible_but_prefix_and_logical_proof_are_checked(self):
        identifier = self.page.identifier
        self.assertTrue(raw_equal(self.pager.read_page(identifier), self.original))
        with self.path.open("r+b", buffering=0) as stream:
            stream.seek(len(self.prefix)); stream.write(b"new-uncommitted")
        self.assertTrue(raw_equal(self.pager.read_page(identifier), self.original))
        previous = self.page.digest
        try:
            # File stamp and owner did not change: a different committed
            # binding cannot reuse the earlier verified-stat shortcut.
            self.page.digest = "b" * 64
            with self.assertRaisesRegex(ValueError, "checksum"):
                self.pager.read_page(identifier)
        finally:
            self.page.digest = previous
        with self.path.open("r+b", buffering=0) as stream:
            stream.write(b"x")
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.pager.read_page(identifier)
        with self.assertRaisesRegex(ValueError, "committed source bytes"):
            self.pager.content_signatures([identifier])

    def test_fixed_reader_requires_original_inode_physical_extent_and_geometry(self):
        identifier, extent = self.page.identifier, self.page.capacity
        with self.path.open("r+b", buffering=0) as stream:
            stream.truncate(extent + 1)
            try:
                with self.assertRaisesRegex(ValueError, "descriptor or path"):
                    self.pager.read_page(identifier)
                with self.assertRaisesRegex(ValueError, "descriptor or path"):
                    self.pager.content_signatures([identifier])
            finally:
                stream.truncate(extent)
        parked = self.path.with_suffix(".fixture-original")
        self.path.rename(parked)
        try:
            self.path.write_bytes(self.prefix + b"X" * (extent - len(self.prefix)))
            with self.assertRaisesRegex(ValueError, "descriptor or path"):
                self.pager.read_page(identifier)
            with self.assertRaisesRegex(ValueError, "descriptor or path"):
                self.pager.content_signatures([identifier])
        finally:
            self.path.unlink(missing_ok=True)  # Only this fixture owns its replacement.
            parked.rename(self.path)
        shape = self.page.shape
        try:
            self.page.shape = (2, 3)
            with self.assertRaisesRegex(ValueError, "committed geometry"):
                self.pager.read_page(identifier)
            with self.assertRaisesRegex(ValueError, "committed geometry"):
                self.pager.content_signatures([identifier])
        finally:
            self.page.shape = shape
        self.assertTrue(raw_equal(self.pager.read_page(identifier), self.original))

    def test_fixed_read_pins_span_nested_admission_release_and_stopped_io(self):
        identifier, reserve = self.page.identifier, self.policy.reserve_ram
        observations = []

        @contextmanager
        def observed_reservation(count, purpose):
            observations.append((purpose, self.pager._fixed_read_pins[identifier]))
            if purpose == "bounded cold activity page":
                nested = self.pager.read_page_range(identifier, 1, 2)
                self.assertTrue(raw_equal(nested, self.original[1:]))
                self.assertEqual(self.pager._fixed_read_pins[identifier], 1)
            with reserve(count, purpose) as held:
                yield held
                self.assertIn(identifier, self.pager._fixed_read_pins)

        with patch.object(self.policy, "reserve_ram", side_effect=observed_reservation):
            self.assertTrue(raw_equal(self.pager.read_page(identifier), self.original))
        self.assertEqual(observations, [("bounded cold activity page", 1), ("bounded cold activity fragment", 2)])
        self.assertFalse(self.pager._fixed_read_pins)
        stop = A.WorkingAttentionCancelled("fixture stopped in pinned read")

        def cancelled():
            if self.pager._fixed_read_pins:
                raise stop
            return False

        with self.pager.activate(cancelled), self.assertRaises(A.WorkingAttentionCancelled) as caught:
            self.pager.read_page(identifier)
        self.assertIs(caught.exception, stop)
        self.assertFalse(self.pager._fixed_read_pins)


if __name__ == "__main__": unittest.main()
