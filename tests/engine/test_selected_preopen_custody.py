"""Real selected-drive promise cleanup before any spill descriptor opens."""
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from omni_core.drive_pool import PlacedSpillLease
from tests.engine import test_multi_drive_spill as spill_fixture


class SelectedPreopenCustodyTests(unittest.TestCase):
    def setUp(self):
        self.fixture = spill_fixture.MultiDriveSpillTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.tearDown)
        self.owner = "selected-preopen-fixture"
        self.policy = self.fixture.policy(owner=self.owner)
        self.manager = self.policy.device_resources._drive_pool
        self.ledger = self.fixture.ledger

    def _rows(self):
        with self.ledger._transaction() as db:
            return db.execute("SELECT token,state,bytes,identity,path,held FROM leases "
                "WHERE owner=? AND kind='spill' ORDER BY token", (self.owner,)).fetchall()

    def _files(self):
        with self.ledger._transaction() as db:
            return db.execute("SELECT identity,bytes,path FROM files").fetchall()

    def _stop_after_bind(self, prepare=None):
        stop = InterruptedError("Stop after selected allocation bind but before open")
        previous = {row[0] for row in self._rows()}
        seen = []

        def cancelled():
            bound = [row for row in self._rows() if row[0] not in previous and row[4] is not None]
            if not bound:
                return
            self.assertEqual(len(bound), 1)
            row = bound[0]
            path = Path(row[4])
            self.assertTrue(any(path.is_relative_to(root) for root in self.fixture.roots))
            self.assertEqual((row[1], row[3], row[5]), ("pending", None, 0))
            self.assertFalse(path.exists())
            seen.append(row)
            if prepare is not None:
                prepare(path)
            raise stop

        with patch.object(PlacedSpillLease, "open", side_effect=AssertionError("pre-open fault opened a backing")), \
                patch.object(self.ledger, "release", side_effect=AssertionError("generic spill release cannot prove absence")), \
                self.assertRaises(InterruptedError) as caught:
            self.policy.allocate_spill_file(32, "selected pre-open fixture", ".activity", cancelled=cancelled)
        self.assertIs(caught.exception, stop)
        self.assertEqual(len(seen), 1)
        return stop, seen[0]

    def test_named_unopened_collision_stays_pending_and_retries_without_adoption(self):
        marker = b"unrelated fixture file, never opened by the writer"
        stop, before = self._stop_after_bind(lambda path: path.write_bytes(marker))
        path = Path(before[4]); inode = path.stat().st_ino
        self.assertEqual(self._rows(), [before])
        self.assertEqual(self._files(), [])
        self.assertEqual(self.ledger.status()["pendingSpillBytes"], before[2])
        retirement = stop.retirement_owner
        self.assertIs(stop.cleanup_retirement_owner, retirement)
        self.assertEqual(retirement.path, path)
        self.assertEqual(retirement.quota.token, before[0])
        with self.assertRaises(OSError):
            retirement.close()
        self.assertEqual((path.stat().st_ino, path.read_bytes()), (inode, marker))
        self.assertEqual(self._rows(), [before])
        self.assertEqual(self._files(), [])

        path.unlink()  # Only the unrelated synthetic file this fixture just created.
        following = self.policy.allocate_spill_file(32, "retry prior original promise", ".activity")
        self.addCleanup(following.release_unopened_spill, following.path)
        self.assertEqual([row[0] for row in self._rows()], [following.quota.token])
        self.assertFalse(self.manager._unopened_reservations)
        self.assertEqual(self._files(), [])

    def test_known_absent_name_retires_and_preserves_a_live_unopened_sibling(self):
        sibling = self.policy.allocate_spill_file(32, "original unopened sibling", ".activity")
        self.addCleanup(sibling.release_unopened_spill, sibling.path)
        rows = self._rows()
        stop, aborted = self._stop_after_bind()
        self.assertEqual(Path(aborted[4]).parent, sibling.directory)
        self.assertFalse(hasattr(stop, "retirement_owner"))
        self.assertEqual(self._rows(), rows)
        self.assertFalse(self.manager._unopened_reservations)
        self.assertTrue(sibling.owns_path(sibling.path))
        descriptor = sibling.open()
        try:
            self.assertEqual(os.fstat(descriptor).st_ino, sibling.path.stat().st_ino)
        finally:
            os.close(descriptor)
            sibling.path.unlink()  # The actual empty backing opened by this fixture.
            sibling.release()
        self.assertEqual((self._rows(), self._files()), ([], []))

    def test_public_unopened_release_does_not_remove_another_pending_lease_parent(self):
        first = self.policy.allocate_spill_file(32, "first unopened lease", ".activity")
        self.addCleanup(first.release_unopened_spill, first.path)
        second = self.policy.allocate_spill_file(32, "second unopened lease", ".activity")
        self.addCleanup(second.release_unopened_spill, second.path)
        self.assertEqual(first.directory, second.directory)
        self.assertEqual(list(first.directory.iterdir()), [])
        self.assertTrue(second.release_unopened_spill(second.path))
        self.assertTrue(first.owns_path(first.path))
        self.assertEqual([row[0] for row in self._rows()], [first.quota.token])
        self.assertTrue(first.release_unopened_spill(first.path))
        self.assertFalse(first.directory.exists())
        self.assertEqual((self._rows(), self._files()), ([], []))

    def test_nonempty_session_skips_the_idle_directory_ledger_scan(self):
        lease = self.policy.allocate_spill_file(32, "nonempty selected session fixture", ".activity")
        self.addCleanup(lease.release_unopened_spill, lease.path)
        sibling = lease.directory / "fixture-known-sibling"
        sibling.write_bytes(b"not part of the attempted retirement")
        try:
            with self.manager._lock, patch.object(self.ledger, "_transaction",
                    side_effect=AssertionError("nonempty directory cannot be retired")):
                self.manager._retire_empty_unopened_directory(lease.directory, lease.identity, self.ledger)
            self.assertEqual(sibling.read_bytes(), b"not part of the attempted retirement")
        finally:
            sibling.unlink()  # Only the synthetic file this test created.

    def test_lost_release_ack_keeps_exact_holder_and_preserves_original_stop(self):
        release = self.ledger.release_unopened_spill
        ack = OSError("lost the committed unopened-release acknowledgement")
        released = []

        def release_then_refuse(token, path):
            self.assertTrue(release(token, path))
            released.append((token, Path(path)))
            raise ack

        with patch.object(self.ledger, "release_unopened_spill", side_effect=release_then_refuse):
            stop, before = self._stop_after_bind()
        self.assertIs(stop.cleanup_error, ack)
        retirement = stop.retirement_owner
        self.assertIn(retirement, self.manager._unopened_reservations)
        self.assertEqual((self._rows(), self._files()), ([], []))
        self.assertEqual(released, [(before[0], Path(before[4]))])
        retirement.close()
        retirement.close()  # An already acknowledged result cannot settle twice.
        self.assertFalse(self.manager._unopened_reservations)
        self.assertEqual((self._rows(), self._files()), ([], []))

    def test_known_unbound_no_file_stop_has_no_spill_charge(self):
        stop = InterruptedError("Stop before the placed wrapper binds its path")

        def refuse(*_args, **_kwargs):
            row, = self._rows()
            self.assertEqual((row[1], row[3], row[4]), ("pending", None, None))
            raise stop

        with patch.object(PlacedSpillLease, "__init__", side_effect=refuse), \
                patch.object(self.ledger, "release", side_effect=AssertionError("generic release unexpectedly called")), \
                self.assertRaises(InterruptedError) as caught:
            self.policy.allocate_spill_file(32, "unbound selected fixture", ".activity")
        self.assertIs(caught.exception, stop)
        self.assertEqual((self._rows(), self._files()), ([], []))
        self.assertFalse(self.manager._unopened_reservations)
