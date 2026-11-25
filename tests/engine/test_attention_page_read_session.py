"""Exact KV byte/attention primitives only; no brain or model constructor."""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
import contextvars
import errno
import importlib
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import threading
import types
import unittest
from unittest.mock import patch

import torch


ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "owned_attention_page_io_fixture"
namespace = types.ModuleType(PACKAGE); namespace.__path__ = [str(ROOT / "engine/omni_core")]
sys.modules[PACKAGE] = namespace
A = importlib.import_module(PACKAGE + ".working_attention_paging")
R = importlib.import_module(PACKAGE + ".paged_read_session")
acceleration_scope = importlib.import_module(PACKAGE + ".acceleration").acceleration_scope


class Lease:
    def __init__(self, policy, size): self.policy, self.size, self.closed = policy, size, False
    def __enter__(self): return self
    def __exit__(self, *_): self.release()
    def mark_allocated(self, _size): pass
    def release(self):
        if not self.closed:
            self.closed = True; self.policy.active -= self.size


class Policy:
    def __init__(self): self.active, self.peak, self.calls, self.refuse_metadata = 0, 0, [], False
    def status(self, **_kwargs):
        return {"ramAdmissionVerified": True, "availableMemoryBytes": 1 << 30,
            "ramReserveBytes": 0, "systemRamBudgetBytes": 1 << 30, "admissionResidentMemoryBytes": 0}
    def reserve_ram(self, size, purpose):
        self.calls.append((size, purpose))
        if self.refuse_metadata and purpose == "two operation-local activity file descriptors":
            raise A.NeuralStateResourcePause("optional descriptor metadata declined", {})
        self.active += size; self.peak = max(self.peak, self.active)
        return Lease(self, size)
    def require_device(self, *_args): pass


def raw_equal(left, right):
    dtype = torch.int64 if left.dtype == torch.float64 else torch.int32
    return torch.equal(left.detach().contiguous().view(dtype).cpu(), right.detach().contiguous().view(dtype).cpu())


class AttentionPageIOCases(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="attention-byte-pages-")
        self.addCleanup(self.temporary.cleanup)
        self.policy = Policy()
        self.pager = A.WorkingAttentionPager(Path(self.temporary.name), resident_budget_bytes=0,
            scratch_budget_bytes=4 * 1024 * 1024, device_tile_budget_bytes=1 << 20,
            resource_policy=self.policy, page_tokens=16)
        self.addCleanup(self.pager.close)

    def pages(self, *, dtype=torch.float32):
        source = torch.arange(64, dtype=dtype).reshape(1, 1, 16, 4)
        key, value = self.pager.sequence(source), self.pager.sequence(source.flip(-1))
        self.addCleanup(key.close); self.addCleanup(value.close)
        return source, key, value

    def _ledger_pager(self, name, *, resident_bytes=0):
        offload = importlib.import_module(PACKAGE + ".offload")
        ledger_type = importlib.import_module(PACKAGE + ".shared_resource_ledger").SharedResourceLedger
        root = Path(self.temporary.name).resolve() / name
        root.mkdir()
        ledger = ledger_type(root / "quota.sqlite")
        policy = offload.ResourcePolicy(root, shared_ledger=ledger,
            shared_resource_owner_id="brain:" + name, shared_storage_pool_bytes=4 * 1024 * 1024)
        pager = A.WorkingAttentionPager(root / "activity", resident_budget_bytes=resident_bytes,
            scratch_budget_bytes=4 * 1024 * 1024, device_tile_budget_bytes=1 << 20, resource_policy=policy, page_tokens=4)
        self.addCleanup(pager.close)
        return pager, ledger

    def test_cold_spill_commit_binds_only_original_inode_at_both_sqlite_boundaries(self):
        source = torch.tensor([0, -2147483648, 1, 0x7fc01234], dtype=torch.int32).view(torch.float32)
        for stage in ("before checked stat", "after checked stat"):
            with self.subTest(stage=stage):
                pager, ledger = self._ledger_pager(stage.replace(" ", "-"), resident_bytes=4096)
                identifier = pager.save_page(source)
                page = pager._pages[identifier]
                path = pager.directory / (identifier + ".activity")
                original_path = path.with_suffix(".moved-by-fixture")
                replacement = b"R" * (source.numel() * source.element_size())
                commit, transaction = ledger.commit_spill, ledger._transaction
                original_inode, replacement_inode = [], []

                def file_identity(file):
                    info = file.stat()
                    return "%d:%d" % (info.st_dev, info.st_ino)

                def swap():
                    if original_inode: return
                    original_inode.append(file_identity(path))
                    path.rename(original_path)
                    path.write_bytes(replacement)
                    replacement_inode.append(file_identity(path))

                def swap_at_sqlite(*args, **kwargs):
                    swap()
                    return transaction(*args, **kwargs)

                def wrapped_commit(*args, **kwargs):
                    if stage == "before checked stat":
                        swap()
                        return commit(*args, **kwargs)
                    with patch.object(ledger, "_transaction", new=swap_at_sqlite):
                        return commit(*args, **kwargs)

                try:
                    with patch.object(ledger, "commit_spill", new=wrapped_commit), self.assertRaises((OSError, ValueError)):
                        pager._evict_to(0)
                    self.assertIsNone(page.path)
                    self.assertTrue(raw_equal(pager.read_page(identifier), source))
                    self.assertEqual(path.read_bytes(), replacement)
                    self.assertEqual(original_path.read_bytes(), source.view(torch.uint8).numpy().tobytes())
                    token = page.backing.native_lease.token
                    with transaction() as db:
                        binding = db.execute("SELECT state,identity FROM leases WHERE token=?", (token,)).fetchone()
                        files = [row[0] for row in db.execute("SELECT identity FROM files")]
                    expected = ("pending", None) if stage == "before checked stat" else ("allocated", original_inode[0])
                    self.assertEqual(binding, expected)
                    self.assertNotIn(replacement_inode[0], files)
                finally:
                    if original_path.exists():
                        path.unlink()  # The synthetic replacement belongs to this fixture.
                        original_path.rename(path)
                    pager.release_page(identifier)
                with transaction() as db:
                    self.assertFalse(db.execute("SELECT 1 FROM leases WHERE kind='spill'").fetchone())
                self.assertEqual(ledger.status()["physicalSpillUsageBytes"], 0)

    def test_first_cold_retirement_refuses_an_absent_or_replaced_original_and_resumes(self):
        pager, ledger = self._ledger_pager("first-cold-retirement")
        source = torch.arange(8, dtype=torch.float32).reshape(1, 1, 2, 4)
        seq = pager.sequence(source); self.addCleanup(seq.close)
        (identifier,) = seq.pages
        page = pager._pages[identifier]
        path, lease = page.path, page.quota_lease
        self.assertIsNone(page.verified_stat)  # No read/checksum cache may supply deletion authority.
        original = path.read_bytes()
        replacement = b"F" * len(original)
        parked = path.with_suffix(".owned-fixture")
        status = ledger.status()
        charged = status["physicalSpillUsageBytes"]
        self.assertGreater(charged, 0)
        used = pager.status()["spillBytes"]
        path.rename(parked)
        try:
            with self.assertRaises(OSError): seq.close()
            path.write_bytes(replacement)
            with self.assertRaises(OSError): seq.close()
            self.assertEqual(path.read_bytes(), replacement)
            self.assertEqual(parked.read_bytes(), original)
            self.assertIs(pager._pages[identifier], page)
            self.assertIs(page.quota_lease, lease)
            self.assertFalse(page.unlink_confirmed)
            self.assertEqual(page.references, 1)
            self.assertEqual(tuple(seq.pages), (identifier,))
            self.assertEqual(pager.status()["spillBytes"], used)
            self.assertEqual(ledger.status()["physicalSpillUsageBytes"], charged)
        finally:
            parked.replace(path)  # Both files belong to this fixture.
        seq.close()
        self.assertFalse(path.exists())
        self.assertEqual(pager.status()["livePages"], 0)
        self.assertEqual(ledger.status()["physicalSpillUsageBytes"], 0)

    def test_cold_tail_coalesces_only_with_real_staging_space_and_preserves_a_shared_tail(self):
        for shared in (False, True):
            with self.subTest(shared=shared):
                pager, ledger = self._ledger_pager("coalesce-headroom-" + str(shared))
                # Exact raw F32 bits, including negative zero and subnormal.
                values = torch.tensor([0, -(1 << 31), 1, 1065353216, 2, 0, 1073741824, -1],
                    dtype=torch.int32).view(torch.float32).reshape(1, 1, 2, 4)
                original = pager.sequence(values[..., :1, :]); self.addCleanup(original.close)
                old_id, = original.pages
                old_page = pager._pages[old_id]
                old_path = old_page.path
                cpu = torch.device("cpu")
                old_charge = ledger.status()["physicalSpillUsageBytes"]
                self.assertGreater(old_charge, 0)
                sibling = original.fork() if shared else None
                if sibling is not None: self.addCleanup(sibling.close)

                block = max(old_page.allocated_size, pager.status()["filesystemAllocationUnitBytes"])
                pager.scratch_budget_bytes = block
                with self.assertRaisesRegex(A.NeuralStateResourcePause, "spill pool is full"):
                    original.append(values[..., 1:, :])
                self.assertIs(pager._pages[old_id], old_page)
                self.assertEqual(original.pages, [old_id])
                self.assertEqual((original.ends, original.length), ([1], 1))
                self.assertEqual(ledger.status()["physicalSpillUsageBytes"], old_charge)
                self.assertTrue(raw_equal(original.read(0, 1, cpu), values[..., :1, :]))

                # Now authorize one real extra block. Observe both independently
                # charged inodes at the boundary where original retirement starts.
                pager.scratch_budget_bytes = 2 * block
                observed = []
                release = pager.release_page
                def see_both(identifier):
                    if identifier == old_id:
                        (replacement,) = (entry for key, entry in pager._pages.items() if key != old_id)
                        self.assertTrue(old_path.is_file())
                        self.assertTrue(replacement.path.is_file())
                        self.assertNotEqual(old_path.stat().st_ino, replacement.path.stat().st_ino)
                        self.assertEqual((original.pages, original.ends), ([old_id], [1]))
                        observed.append(ledger.status()["physicalSpillUsageBytes"])
                        self.assertEqual(observed[-1], old_charge + replacement.allocated_size)
                        self.assertLessEqual(observed[-1], pager.scratch_budget_bytes)
                    return release(identifier)
                with patch.object(pager, "release_page", side_effect=see_both):
                    original.append(values[..., 1:, :])
                self.assertEqual(len(observed), 1)
                self.assertEqual(len(original.pages), 1)
                self.assertEqual(original.ends, [2])
                self.assertTrue(raw_equal(original.read(0, 2, cpu), values))
                self.assertEqual(old_path.exists(), shared)
                if sibling is not None:
                    self.assertEqual(sibling.pages, [old_id])
                    self.assertTrue(raw_equal(sibling.read(0, 1, cpu), values[..., :1, :]))
                    self.assertEqual(ledger.status()["physicalSpillUsageBytes"], observed[0])
                original.close()
                if sibling is not None:
                    self.assertEqual(ledger.status()["physicalSpillUsageBytes"], old_charge)
                    sibling.close()
                self.assertEqual(ledger.status()["physicalSpillUsageBytes"], 0)

    def test_last_reference_cannot_be_retained_inside_its_native_release_ack(self):
        pager, ledger = self._ledger_pager("reentrant-cold-release")
        source = torch.arange(8, dtype=torch.float32)
        last = pager.save_page(source)
        other = pager.save_page(source + 1)
        lease = pager._pages[last].quota_lease
        backing_closed = lease.backing_closed

        def release():
            with self.assertRaisesRegex(ValueError, "cannot retain"):
                pager.retain_page(last)
            pager.retain_page(other)
            return backing_closed()

        with patch.object(lease, "backing_closed", release):
            pager.release_page(last)
        self.assertNotIn(last, pager._pages)
        self.assertEqual(pager._pages[other].references, 2)
        self.assertTrue(raw_equal(pager.read_page(other), source + 1))
        self.assertEqual(ledger.status()["physicalSpillUsageBytes"], pager._allocation_unit)
        pager.release_page(other)
        pager.release_page(other)
        self.assertEqual(ledger.status()["physicalSpillUsageBytes"], 0)

    def test_first_cold_retirement_refuses_an_unreadable_inode_proof(self):
        pager, ledger = self._ledger_pager("unreadable-cold-retirement")
        identifier = pager.save_page(torch.arange(8, dtype=torch.float32))
        page = pager._pages[identifier]
        path = page.path
        info = path.stat()
        charged = ledger.status()["physicalSpillUsageBytes"]
        fstat = os.fstat
        def unreadable(fd):
            result = fstat(fd)
            if (result.st_dev, result.st_ino) == (info.st_dev, info.st_ino):
                raise PermissionError(errno.EACCES, "fixture cannot read the exact cold inode")
            return result
        with patch.object(os, "fstat", unreadable), self.assertRaises(OSError):
            pager.release_page(identifier)
        self.assertTrue(path.is_file())
        self.assertIs(pager._pages[identifier], page)
        self.assertEqual(ledger.status()["physicalSpillUsageBytes"], charged)
        pager.release_page(identifier)
        self.assertEqual(ledger.status()["physicalSpillUsageBytes"], 0)

    def test_lost_first_unlink_ack_retains_charge_and_never_unlinks_a_successor(self):
        pager, ledger = self._ledger_pager("first-unlink-ack")
        identifier = pager.save_page(torch.arange(8, dtype=torch.float32))
        page = pager._pages[identifier]
        path, lease = page.path, page.quota_lease
        charged = ledger.status()["physicalSpillUsageBytes"]
        unlink = os.unlink
        stop = InterruptedError("lost ack after unlinking the exact cold page")
        def lost_ack(name, *args, **kwargs):
            unlink(name, *args, **kwargs)
            if Path(name).name == path.name: raise stop
        supported = os.supports_dir_fd | ({lost_ack} if unlink in os.supports_dir_fd else set())
        with patch.object(os, "unlink", lost_ack), patch.object(os, "supports_dir_fd", supported), \
                self.assertRaises(InterruptedError) as raised:
            pager.release_page(identifier)
        self.assertIs(raised.exception, stop)
        self.assertFalse(path.exists())
        self.assertIs(pager._pages[identifier], page)
        self.assertIs(page.quota_lease, lease)
        self.assertTrue(page.unlink_confirmed)
        self.assertEqual(ledger.status()["physicalSpillUsageBytes"], charged)
        path.write_bytes(b"unrelated successor")
        try:
            with self.assertRaises(OSError): pager.release_page(identifier)
            self.assertEqual(path.read_bytes(), b"unrelated successor")
        finally:
            path.unlink()
        pager.release_page(identifier)
        self.assertEqual(ledger.status()["physicalSpillUsageBytes"], 0)

    def test_failed_cold_publication_keeps_hot_bytes_and_refuses_foreign_rollback(self):
        pager, ledger = self._ledger_pager("cold-commit-stop", resident_bytes=1 << 20)
        source = torch.arange(8, dtype=torch.float32)
        identifier = pager.save_page(source)
        page = pager._pages[identifier]
        original = pager._reserve_page_spill
        stop = InterruptedError("fixture lost the genuine spill commit acknowledgement")
        fault = {}

        def reserve(*args, **kwargs):
            lease, available = original(*args, **kwargs)
            commit = lease.commit
            def commit_then_stop(size, *, path, **options):
                commit(size, path=path, **options)
                parked = path.with_suffix(".original")
                path.rename(parked)
                fault.update(path=path, parked=parked)
                path.write_bytes(b"F" * source.numel() * source.element_size())
                raise stop
            self.enterContext(patch.object(lease, "commit", commit_then_stop))
            return lease, available

        try:
            with patch.object(pager, "_reserve_page_spill", reserve), self.assertRaises(InterruptedError) as caught:
                pager._evict_to(0)
            self.assertIs(caught.exception, stop)
            path, parked = fault["path"], fault["parked"]
            self.assertIsNone(page.path)
            self.assertTrue(raw_equal(pager.read_page(identifier), source))
            self.assertEqual(path.read_bytes(), b"F" * source.numel() * source.element_size())
            self.assertTrue(parked.is_file())
            self.assertGreater(ledger.status()["physicalSpillUsageBytes"], 0)
            with self.assertRaises(OSError): pager.release_page(identifier)
            self.assertIs(pager._pages[identifier], page)
        finally:
            if "parked" in fault: fault["parked"].replace(fault["path"])
        pager.release_page(identifier)
        self.assertEqual(pager.status()["livePages"], 0)
        self.assertEqual(ledger.status()["physicalSpillUsageBytes"], 0)

    def test_unreturned_page_retries_retirement_instead_of_consuming_the_next_spill_slot(self):
        pager, ledger = self._ledger_pager("unreturned-cold-page")
        pager.scratch_budget_bytes = 2 * pager._allocation_unit
        source = torch.arange(8, dtype=torch.float32).reshape(1, 1, 2, 4)
        committed = pager.sequence(source)
        self.addCleanup(committed.close)
        sibling = committed.fork()
        self.addCleanup(sibling.close)
        (original_id,) = committed.pages
        original_page = pager._pages[original_id]
        original_spill = ledger.status()["physicalSpillUsageBytes"]
        self.assertEqual(original_spill, pager._allocation_unit)
        reserve = pager._reserve_page_spill
        stop = InterruptedError("lost the unpublished page's actual commit acknowledgement")
        refusal = OSError("unpublished page quota release was refused")
        retired = []

        def fault(*args, **kwargs):
            lease, bytes_available = reserve(*args, **kwargs)
            commit, backing_closed = lease.commit, lease.backing_closed

            def commit_then_stop(size, *, path, **options):
                commit(size, path=path, **options)
                raise stop

            def refuse_once():
                retired.append(lease)
                if len(retired) == 1:
                    raise refusal
                return backing_closed()

            self.enterContext(patch.object(lease, "commit", commit_then_stop))
            self.enterContext(patch.object(lease, "backing_closed", refuse_once))
            return lease, bytes_available

        with patch.object(pager, "_reserve_page_spill", fault), self.assertRaises(InterruptedError) as caught:
            pager.sequence(source + 16)
        self.assertIs(caught.exception, stop)
        self.assertIs(stop.cleanup_error, refusal)
        self.assertIs(stop.retirement_owner, pager)
        (unreturned_id,) = set(pager._pages).difference({original_id})
        self.assertTrue(pager._pages[unreturned_id].backing.receipt.unlinked)
        self.assertEqual(ledger.status()["physicalSpillUsageBytes"], 2 * original_spill)

        delayed_stop = threading.Event()
        with pager.activate(delayed_stop.is_set), self.assertRaises(A.WorkingAttentionCancelled):
            delayed_stop.set()
            pager._evict_to(0)
        self.assertIn(unreturned_id, pager._pages)
        self.assertEqual(len(retired), 1)
        self.assertEqual(ledger.status()["physicalSpillUsageBytes"], 2 * original_spill)

        new = pager.sequence(source + 32)
        self.addCleanup(new.close)
        self.assertNotIn(unreturned_id, pager._pages)
        self.assertEqual(len(retired), 2)
        self.assertIs(retired[0], retired[1])
        self.assertIs(pager._pages[original_id], original_page)
        self.assertEqual(original_page.references, 2)
        self.assertTrue(raw_equal(committed.read(0, 2, torch.device("cpu")), source))
        self.assertTrue(raw_equal(sibling.read(0, 2, torch.device("cpu")), source))
        self.assertTrue(raw_equal(new.read(0, 2, torch.device("cpu")), source + 32))
        self.assertEqual(ledger.status()["physicalSpillUsageBytes"], 2 * original_spill)
        new.close(); sibling.close(); committed.close()
        self.assertEqual(ledger.status()["physicalSpillUsageBytes"], 0)
        self.assertEqual(pager.status()["livePages"], 0)

    def test_exclusive_cold_open_collision_never_deletes_or_adopts_foreign_file(self):
        pager, ledger = self._ledger_pager("cold-exclusive-collision", resident_bytes=1 << 20)
        source = torch.arange(8, dtype=torch.float32)
        identifier = pager.save_page(source)
        page = pager._pages[identifier]
        pager.directory.mkdir(parents=True, exist_ok=True)
        path = pager.directory / (identifier + ".activity")
        path.write_bytes(b"preexisting and not pager owned")
        try:
            with self.assertRaises(FileExistsError): pager._evict_to(0)
            self.assertEqual(path.read_bytes(), b"preexisting and not pager owned")
            self.assertIsNone(page.path)
            self.assertTrue(raw_equal(pager.read_page(identifier), source))
            # Inspect raw accounting without asking the generic ledger to adopt a pathname.
            with ledger._transaction() as database:
                self.assertFalse(database.execute("SELECT 1 FROM leases WHERE kind='spill' AND identity IS NOT NULL").fetchone())
        finally:
            path.unlink(missing_ok=True)  # The preexisting file belongs to this fixture.
        pager._evict_to(0)
        self.assertTrue(raw_equal(pager.read_page(identifier), source))
        pager.release_page(identifier)
        self.assertEqual(ledger.status()["physicalSpillUsageBytes"], 0)

    def test_stop_after_cold_reserve_before_open_retires_the_unopened_promise(self):
        pager, ledger = self._ledger_pager("cold-unopened-stop", resident_bytes=1 << 20)
        source = torch.arange(8, dtype=torch.float32)
        identifier = pager.save_page(source)
        page = pager._pages[identifier]
        stop = InterruptedError("fixture stopped the actual spill transfer before open")
        with patch.object(pager, "_copy", side_effect=stop), self.assertRaises(InterruptedError) as raised:
            pager._evict_to(0)
        self.assertIs(raised.exception, stop)
        self.assertIsNone(page.path)
        self.assertTrue(raw_equal(pager.read_page(identifier), source))
        self.assertFalse(tuple(pager.directory.glob("*.activity")))
        with ledger._transaction() as database:
            self.assertFalse(database.execute("SELECT 1 FROM leases WHERE kind='spill'").fetchone())
        pager.release_page(identifier)

    def test_cold_tail_release_ack_retains_replacement_without_exposing_a_dead_cursor(self):
        pager, ledger = self._ledger_pager("tail-ack")
        values = torch.arange(12, dtype=torch.float32).reshape(1, 1, 3, 4)
        seq = pager.sequence(values[..., :2, :]); self.addCleanup(seq.close)
        original_id, = seq.pages
        original = pager._pages[original_id]
        path, lease = original.path, original.quota_lease
        self.assertTrue(path.is_file())
        unlink = os.unlink
        refusal = OSError("old tail unlink refused before changing the directory")
        def refuse_unlink(target, *args, **kwargs):
            if Path(target).name == path.name: raise refusal
            return unlink(target, *args, **kwargs)
        with patch.object(os, "unlink", refuse_unlink), self.assertRaises(OSError) as denied:
            seq.append(values[..., 2:, :])
        self.assertIs(denied.exception, refusal)
        self.assertEqual(tuple(pager._pages), (original_id,))
        self.assertTrue(raw_equal(seq.read(0, 2, torch.device("cpu")), values[..., :2, :]))
        fork = seq.fork(); seq.close()
        seq = fork; self.addCleanup(seq.close)

        release = lease.backing_closed
        stop = InterruptedError("lost acknowledgement after actual old cold tail lease release")

        def lost_ack():
            self.assertFalse(path.exists())
            release()
            raise stop

        with patch.object(lease, "backing_closed", lost_ack), self.assertRaises(InterruptedError) as raised:
            seq.append(values[..., 2:, :])
        self.assertIs(raised.exception, stop)
        self.assertIs(raised.exception.retirement_owner, seq)
        self.assertEqual(seq.length, 2)
        with self.assertRaisesRegex(ValueError, "released activity page"): pager.retain_page(original_id)
        staged, = (page for key, page in pager._pages.items() if key != original_id)
        self.assertTrue(staged.path.is_file())
        self.assertTrue(raw_equal(pager.read_page(staged.identifier).movedim(0, seq.axis), values))
        for action in (lambda: seq.read(0, 2, torch.device("cpu")), seq.fork, lambda: seq.append(values[..., 2:, :])):
            with self.assertRaisesRegex(RuntimeError, "tail retirement"):
                action()
        # A path occupied after unlink is not authority to unlink that new
        # file. The fixture removes only the unrelated file it just created.
        path.write_bytes(b"foreign replacement")
        try:
            with self.assertRaises(OSError): seq.close()
            self.assertEqual(path.read_bytes(), b"foreign replacement")
        finally: path.unlink()
        meta = seq._fork_meta_lease
        resume_release = meta.release
        late = OSError("lost acknowledgement releasing the fork's RAM metadata")
        def lost_meta_ack():
            resume_release()
            raise late
        with patch.object(meta, "release", lost_meta_ack), self.assertRaises(OSError) as closing:
            seq.close()
        self.assertIs(closing.exception, late)
        self.assertEqual(pager.status()["livePages"], 0)
        with self.assertRaisesRegex(RuntimeError, "tail retirement"):
            seq.append(values[..., 2:, :])
        seq.close()
        self.assertEqual(pager.status()["livePages"], 0)
        self.assertEqual(ledger.status()["physicalSpillUsageBytes"], 0)

    def test_interrupted_sequence_close_cannot_remap_surviving_pages(self):
        pager, ledger = self._ledger_pager("sequence-close-prefix")
        cpu = torch.device("cpu")
        first = torch.arange(16, dtype=torch.float32).reshape(1, 1, 4, 4)
        last = torch.full((1, 1, 1, 4), 99.0)
        original = pager.sequence(first)
        self.addCleanup(original.close)
        sibling = original.fork()
        self.addCleanup(sibling.close)
        original.append(last)
        first_id, last_id = original.pages
        coordinates = original._logical_page_groups()
        self.assertEqual(next(coordinates), (0, 4, first_id))
        stop = InterruptedError("Stop before the original second page unlink")
        retire = pager._retire_page_backing
        attempted = []

        def refuse_last(page):
            attempted.append(page.identifier)
            if page.identifier == last_id:
                for action in (original.close, original.fork, lambda: original.read(0, 1, cpu)):
                    with self.assertRaisesRegex(RuntimeError, "page retirement") as reentered:
                        action()
                    self.assertIs(reentered.exception.retirement_owner, original)
                raise stop
            return retire(page)

        with patch.object(pager, "_retire_page_backing", side_effect=refuse_last):
            with self.assertRaises(InterruptedError) as interrupted:
                original.close()
        self.assertIs(interrupted.exception, stop)
        self.assertEqual(attempted, [last_id])
        self.assertEqual(original.pages, [last_id])
        self.assertEqual(pager._pages[first_id].references, 1)
        self.assertTrue(raw_equal(sibling.read(0, 4, cpu), first))

        try:
            misplaced = original.read(0, 1, cpu)
        except RuntimeError as error:
            self.assertIs(error.retirement_owner, original)
        else:
            self.fail(f"retiring cursor returned {misplaced.flatten().tolist()} as its original first row")
        for action in (original.fork, lambda: original.append(last),
                lambda: list(original._logical_page_groups()), lambda: next(coordinates),
                lambda: original.shape, lambda: original.length):
            with self.assertRaisesRegex(RuntimeError, "retirement"):
                action()
        codec = importlib.import_module(PACKAGE + ".execution_state_codec")
        writer = codec.ExecutionStateWriter(Path(self.temporary.name) / "retired-state")
        with self.assertRaisesRegex(RuntimeError, "page retirement"):
            writer.encode(original)
        self.assertEqual(writer.files, {})
        self.assertFalse(writer.directory.exists())

        original.close()
        self.assertNotIn(last_id, pager._pages)
        self.assertTrue(raw_equal(sibling.read(0, 4, cpu), first))
        sibling.close()
        self.assertEqual(pager.status()["livePages"], 0)
        self.assertEqual(ledger.status()["physicalSpillUsageBytes"], 0)

    def test_append_stop_keeps_every_unacknowledged_staged_page_originally_owned(self):
        self.pager.page_tokens = 2
        values = torch.arange(24, dtype=torch.float32).reshape(1, 1, 6, 4)
        seq = self.pager.sequence(values[..., :2, :]); self.addCleanup(seq.close)
        original_id, = seq.pages
        saved, refused = [], []
        save, check, release = self.pager.save_page, self.pager.check_cancelled, self.pager.release_page
        stop = InterruptedError("actual append stopped after staging both new pages")
        fault = OSError("unacknowledged first staged page retirement")

        def capture(*args, **kwargs):
            identifier = save(*args, **kwargs)
            saved.append(identifier)
            return identifier

        def cancelled():
            if len(saved) == 2: raise stop
            check()

        def cannot_retire(identifier):
            refused.append(identifier)
            if identifier == saved[0]: raise fault
            release(identifier)

        with patch.object(self.pager, "save_page", capture), patch.object(self.pager, "check_cancelled", cancelled), \
                patch.object(self.pager, "release_page", cannot_retire), self.assertRaises(InterruptedError) as raised:
            seq.append(values[..., 2:, :])
        self.assertIs(raised.exception, stop)
        self.assertIs(raised.exception.cleanup_error, fault)
        self.assertIs(raised.exception.retirement_owner, seq)
        self.assertEqual(refused, saved[:1])
        self.assertEqual(tuple(self.pager._pages), (original_id, *saved))
        self.assertTrue(raw_equal(seq.read(0, 2, torch.device("cpu")), values[..., :2, :]))
        with self.assertRaisesRegex(RuntimeError, "tail retirement"): seq.append(values[..., 2:, :])
        with patch.object(self.pager, "release_page", cannot_retire), self.assertRaises(OSError) as closing:
            seq.close()
        self.assertIs(closing.exception, fault)
        self.assertEqual(tuple(self.pager._pages), (original_id, *saved))
        self.assertTrue(raw_equal(seq.read(0, 2, torch.device("cpu")), values[..., :2, :]))
        fork = seq.fork()
        try:
            self.assertTrue(raw_equal(fork.read(0, 2, torch.device("cpu")), values[..., :2, :]))
        finally: fork.close()
        seq.close()
        self.assertEqual(self.pager.status()["livePages"], 0)

    def test_sequence_construction_preserves_stop_if_staged_cleanup_retry_fails(self):
        self.pager.page_tokens = 2
        values = torch.arange(16, dtype=torch.float32).reshape(1, 1, 4, 4)
        staged, attempts = [], []
        save, check = self.pager.save_page, self.pager.check_cancelled
        stop = InterruptedError("initial two-page sequence interrupted before publication")
        fault = OSError("staged retirement still unacknowledged")

        def capture(*args, **kwargs):
            identifier = save(*args, **kwargs)
            staged.append(identifier)
            return identifier

        def cancelled():
            if len(staged) == 2: raise stop
            check()

        def refuse(identifier):
            attempts.append(identifier)
            raise fault

        with patch.object(self.pager, "save_page", capture), patch.object(self.pager, "check_cancelled", cancelled), \
                patch.object(self.pager, "release_page", refuse), self.assertRaises(InterruptedError) as raised:
            self.pager.sequence(values)
        self.assertIs(raised.exception, stop)
        self.assertIs(raised.exception.cleanup_error, fault)
        self.assertEqual(attempts, [staged[0], staged[0]])
        self.assertEqual(tuple(self.pager._pages), tuple(staged))
        self.assertEqual(raised.exception.retirement_owner.length, 0)
        raised.exception.retirement_owner.close()
        self.assertEqual(self.pager.status()["livePages"], 0)

    def test_two_operation_local_fds_reused_without_retaining_tensor_or_byte_buffers(self):
        source, keys, values = self.pages()
        session = R.ReadSession((), activity_pagers=(self.pager,))
        with session:
            for start in range(0, 16, 2):
                self.assertTrue(raw_equal(keys.read(start, start + 2, torch.device("cpu")), source[..., start:start + 2, :]))
                values.read(start, start + 2, torch.device("cpu"))
            self.assertEqual(session.opened_activity_files, 2)
            self.assertEqual(session.reused_activity_files, 14)
            self.assertEqual(len(session._activity_files), 2)
            handles = [entry.handle for entry in session._activity_files.values()]
            for entry in session._activity_files.values():
                self.assertEqual(set(vars(entry)), {"handle", "descriptor", "descriptor_retired",
                    "binding", "identity", "borrowed", "retained"})
                self.assertTrue(all(not isinstance(value, (torch.Tensor, bytes, bytearray, memoryview))
                    for value in vars(entry).values()))
            self.assertEqual(self.policy.active, R._ACTIVITY_FILE_METADATA_BYTES)
        self.assertTrue(all(handle.closed for handle in handles))
        self.assertEqual(self.policy.active, 0)
        self.assertEqual(len(session._activity_files), 0)
        self.assertIsNone(R._ACTIVITY_READ.get())

    def test_cached_fd_keeps_existing_spill_charge_until_physical_close(self):
        identifier = self.pager.save_page(torch.arange(64, dtype=torch.float32))
        page = self.pager._pages[identifier]
        path, charged = page.path, self.pager.status()["spillBytes"]
        session = R.ReadSession((), activity_pagers=(self.pager,))
        with session:
            self.pager.read_page_range(identifier, 0, 4)
            self.assertEqual(page.references, 2)
            self.pager.release_page(identifier)
            self.assertEqual(page.references, 1)
            self.assertTrue(path.exists())
            self.assertEqual(self.pager.status()["spillBytes"], charged)
        self.assertFalse(path.exists())
        self.assertNotIn(identifier, self.pager._pages)
        self.assertEqual(self.pager.status()["spillBytes"], 0)

    def test_mutating_a_returned_tile_cannot_modify_page_or_future_read(self):
        source, keys, _values = self.pages()
        with R.ReadSession((), activity_pagers=(self.pager,)):
            tile = keys.read(2, 6, torch.device("cpu")); tile.zero_()
            again = keys.read(2, 6, torch.device("cpu"))
            self.assertTrue(raw_equal(again, source[..., 2:6, :]))

    def test_reentrant_read_uses_an_independent_cursor_and_pool_stays_at_two_slots(self):
        source, keys, values = self.pages()
        session = R.ReadSession((), activity_pagers=(self.pager,))
        with session:
            page = self.pager._pages[keys.pages[0]]
            with self.pager._verified_page_file(page) as outer:
                outer.seek(0)
                inner = keys.read(2, 4, torch.device("cpu"))
                self.assertTrue(raw_equal(inner, source[..., 2:4, :]))
                self.assertEqual(outer.tell(), 0)
                values.read(0, 2, torch.device("cpu"))
                extra = self.pager.save_page(torch.arange(64, dtype=torch.float32))
                try:
                    self.pager.read_page_range(extra, 0, 4)
                    self.assertLessEqual(len(session._activity_files), 2)
                    self.assertFalse(outer.closed)
                finally:
                    self.pager.release_page(extra)

    def test_close_failure_keeps_descriptor_and_metadata_owned_for_retry(self):
        _source, keys, _values = self.pages()
        session = R.ReadSession((), activity_pagers=(self.pager,))
        class RefuseClose:
            fail = True
            def __init__(self, handle): self.handle = handle
            def close(self):
                if self.fail: raise OSError("fixture descriptor close refused")
                self.handle.close()
        with self.assertRaisesRegex(RuntimeError, "cleanup awaits retirement") as raised:
            with session:
                keys.read(0, 2, torch.device("cpu"))
                entry = next(iter(session._activity_files.values()))
                entry.handle = RefuseClose(entry.handle)
        self.assertIs(raised.exception.retirement_owner, session)
        self.assertEqual(len(session._activity_files), 1)
        self.assertEqual(self.policy.active, R._ACTIVITY_FILE_METADATA_BYTES)
        self.assertIsNone(R._ACTIVITY_READ.get())
        entry.handle.fail = False
        session.close_activity_files()
        self.assertEqual(self.policy.active, 0)

    def test_native_stop_keeps_failed_descriptor_with_original_pager_until_unload(self):
        _source, keys, values = self.pages()
        session = R.ReadSession((), activity_pagers=(self.pager,))
        stop = A.WorkingAttentionCancelled("inert native Stop")
        close = os.close
        descriptor = None

        def refuse(selected):
            if selected == descriptor:
                raise OSError("inert descriptor refusal")
            return close(selected)

        with patch.object(R.os, "close", side_effect=refuse):
            with self.assertRaises(A.WorkingAttentionCancelled) as received:
                with session:
                    keys.read(0, 2, torch.device("cpu"))
                    descriptor = next(iter(session._activity_files.values())).descriptor
                    values.read(0, 2, torch.device("cpu"))
                    raise stop
            self.assertIs(received.exception, stop)
            self.assertIs(self.pager._deferred_activity_readers, session)
            self.assertEqual(len(session._activity_files), 1)
            keys.close()
            values.close()
            with self.assertRaisesRegex(RuntimeError, "cleanup awaits retirement"):
                self.pager.close()
            self.assertEqual(self.policy.active, R._ACTIVITY_FILE_METADATA_BYTES)
        self.pager.close()
        self.assertIsNone(self.pager._deferred_activity_readers)
        self.assertEqual(self.policy.active, 0)

    def test_partial_descriptor_open_keeps_native_stop_and_paid_retirement(self):
        pager, ledger = self._ledger_pager("partial-descriptor-stop")
        source = torch.arange(64, dtype=torch.float32)
        identifier = pager.save_page(source, retained_context=True)
        page = pager._pages[identifier]
        session = R.ReadSession((), activity_pagers=(pager,))
        self.addCleanup(session.close_activity_files)
        stop = A.WorkingAttentionCancelled("native Stop while wrapping the acquired descriptor")
        original_open, original_wrap, original_close = os.open, os.fdopen, os.close
        descriptors, refused_closes = [], []

        def track(path, *args, **kwargs):
            result = original_open(path, *args, **kwargs)
            if Path(path) == page.path:
                descriptors.append(result)
            return result

        def stop_before_wrapper(descriptor, *args, **kwargs):
            if descriptor in descriptors and kwargs.get("closefd") is False:
                raise stop
            return original_wrap(descriptor, *args, **kwargs)

        def refuse_close(descriptor):
            if descriptor in descriptors:
                refused_closes.append(descriptor)
                raise OSError("original partial descriptor close refused")
            return original_close(descriptor)

        with (patch.object(R.os, "open", track), patch.object(R.os, "fdopen", stop_before_wrapper),
              patch.object(R.os, "close", refuse_close)):
            with self.assertRaises(A.WorkingAttentionCancelled) as received, session:
                pager.read_page(identifier)
            self.assertIs(received.exception, stop)
            self.assertIs(stop.retirement_owner, session)
            self.assertIs(pager._deferred_activity_readers, session)
            self.assertEqual(len(descriptors), 1)
            self.assertEqual(refused_closes, descriptors * 2)
            self.assertEqual(len(session._activity_files), 1)
            entry = next(iter(session._activity_files.values()))
            self.assertEqual(entry.descriptor, descriptors[0])
            self.assertIsNone(entry.handle)
            self.assertTrue(entry.retained)
            os.fstat(descriptors[0])  # the real original FD stays live
            with ledger._transaction() as db:
                self.assertEqual(db.execute("SELECT count(*) FROM leases WHERE state='pending' AND kind='ram'").fetchone()[0], 1)

        pager.release_page(identifier)
        pager.close()
        self.assertIsNone(pager._deferred_activity_readers)
        with self.assertRaises(OSError) as closed:
            os.fstat(descriptors[0])
        self.assertEqual(closed.exception.errno, errno.EBADF)
        with ledger._transaction() as db:
            self.assertEqual(db.execute("SELECT count(*) FROM leases WHERE state='pending'").fetchone()[0], 0)

    def test_ambiguous_close_retry_never_closes_reused_foreign_fd_or_credits_unknown_custody(self):
        _source, keys, _values = self.pages()
        session = R.ReadSession((), activity_pagers=(self.pager,))
        foreign_path = Path(self.temporary.name) / "unrelated-fixture.bin"
        foreign_path.write_bytes(b"unrelated fixture")
        original_close, reused, interrupted = os.close, [], [False]
        descriptor = None
        def ambiguous_close(value):
            if value == descriptor and not interrupted[0]:
                interrupted[0] = True
                original_close(value)
                reused.append(os.open(foreign_path, os.O_RDONLY))
                self.assertEqual(reused[0], descriptor)
                raise OSError(errno.EINTR, "fixture ambiguous close after actual retirement")
            return original_close(value)
        try:
            with self.assertRaisesRegex(RuntimeError, "cleanup awaits retirement"):
                with patch.object(R.os, "close", side_effect=ambiguous_close), session:
                    keys.read(0, 2, torch.device("cpu"))
                    descriptor = next(iter(session._activity_files.values())).descriptor
            self.assertEqual(os.fstat(reused[0]).st_size, len(b"unrelated fixture"))
            with patch.object(R.os, "close", wraps=original_close) as closing:
                with self.assertRaisesRegex(RuntimeError, "cleanup awaits retirement"):
                    session.close_activity_files()
                self.assertEqual(closing.call_count, 0)
            self.assertEqual(self.policy.active, R._ACTIVITY_FILE_METADATA_BYTES)
            self.assertEqual(len(session._activity_files), 1)
            original_close(reused.pop())
            session.close_activity_files()  # EBADF is observed; no stale close.
            self.assertEqual(self.policy.active, 0)
            self.assertEqual(len(session._activity_files), 0)
        finally:
            for value in reused:
                original_close(value)
            session.close_activity_files()

    def test_metadata_refusal_uses_original_independent_reads_without_new_pause(self):
        source, keys, _values = self.pages()
        self.policy.refuse_metadata = True
        session = R.ReadSession((), activity_pagers=(self.pager,))
        with session:
            for start in range(0, 16, 2):
                self.assertTrue(raw_equal(keys.read(start, start + 2, torch.device("cpu")), source[..., start:start + 2, :]))
        self.assertEqual(session.opened_activity_files, 0)
        self.assertEqual(sum(label == "two operation-local activity file descriptors" for _size, label in self.policy.calls), 1)
        self.assertEqual(self.policy.active, 0)

    def test_same_operation_rejects_atomic_replace_inplace_tamper_and_truncate(self):
        for change in ("replace", "inplace", "truncate"):
            with self.subTest(change=change):
                source = torch.arange(16, dtype=torch.float32)
                identifier = self.pager.save_page(source)
                page = self.pager._pages[identifier]
                original = page.path.read_bytes()
                parked = page.path.with_suffix(".original")
                try:
                    with R.ReadSession((), activity_pagers=(self.pager,)):
                        self.pager.read_page_range(identifier, 0, 4)
                        if change == "replace":
                            replacement = page.path.with_suffix(".replacement")
                            replacement.write_bytes(original)
                            page.path.rename(parked)
                            os.replace(replacement, page.path)
                        elif change == "inplace":
                            with page.path.open("r+b") as handle:
                                handle.write(b"bad!")
                        else:
                            with page.path.open("r+b") as handle:
                                handle.truncate(4)
                        with self.assertRaisesRegex(ValueError, "descriptor or path changed"):
                            self.pager.read_page_range(identifier, 4, 8)
                finally:
                    if parked.exists(): parked.replace(page.path)
                    elif change != "replace": page.path.write_bytes(original)
                    self.pager.release_page(identifier)

    def test_change_during_read_is_rejected_before_tensor_publication(self):
        identifier = self.pager.save_page(torch.arange(16, dtype=torch.float32))
        page = self.pager._pages[identifier]
        original = self.pager._read_activity_bytes
        def changed(handle, count):
            result = original(handle, count)
            with page.path.open("r+b") as writer:
                writer.write(b"bad!")
            return result
        try:
            with patch.object(self.pager, "_read_activity_bytes", side_effect=changed), \
                    patch.object(torch, "frombuffer", side_effect=AssertionError("unverified bytes must not publish")):
                with self.assertRaisesRegex(ValueError, "descriptor or path changed"):
                    self.pager.read_page_range(identifier, 0, 4)
        finally:
            self.pager.release_page(identifier)

    @unittest.skipUnless(hasattr(os, "O_NOFOLLOW"), "no-follow descriptor support required")
    def test_cold_page_symlink_is_never_followed(self):
        identifier = self.pager.save_page(torch.arange(16, dtype=torch.float32))
        page = self.pager._pages[identifier]
        victim = page.path.with_suffix(".unrelated")
        parked = page.path.with_suffix(".original")
        victim.write_bytes(page.path.read_bytes())
        page.path.rename(parked)
        try:
            page.path.symlink_to(victim)
            with self.assertRaises(OSError):
                self.pager.read_page_range(identifier, 0, 4)
            with self.assertRaises(OSError):
                self.pager.release_page(identifier)
            self.assertTrue(page.path.is_symlink())
        finally:
            parked.replace(page.path)
            self.pager.release_page(identifier); victim.unlink()

    def test_short_readinto_is_completed_and_early_eof_never_zero_fills(self):
        class Parts:
            def __init__(self, data): self.data, self.offset = data, 0
            def readinto(self, target):
                count = min(3, len(target), len(self.data) - self.offset)
                target[:count] = self.data[self.offset:self.offset + count]
                self.offset += count
                return count
        self.assertEqual(self.pager._read_activity_bytes(Parts(b"123456789"), 9), bytearray(b"123456789"))
        with self.assertRaisesRegex(ValueError, "shorter"):
            self.pager._read_activity_bytes(Parts(b"short"), 9)

    def test_fresh_cold_full_read_rejects_corruption_before_tensor_publication(self):
        pager, _ledger = self._ledger_pager("first-verified-corrupt")
        source = torch.arange(256, dtype=torch.float32)
        identifier = pager.save_page(source, retained_context=True)
        page = pager._pages[identifier]
        original = page.path.read_bytes()
        page.path.write_bytes(bytes([original[0] ^ 1]) + original[1:])
        before = pager._metrics["pageReads"]
        try:
            with patch.object(torch, "frombuffer", side_effect=AssertionError("unchecked tensor escaped")):
                with self.assertRaisesRegex(ValueError, "checksum or size mismatch"):
                    pager.read_page(identifier)
            self.assertIsNone(page.verified_stat)
            self.assertEqual(pager._metrics["pageReads"], before)
        finally:
            page.path.write_bytes(original)
            pager.release_page(identifier)

    def test_cross_thread_or_retired_context_never_borrows_retained_descriptor(self):
        source, keys, _values = self.pages()
        session = R.ReadSession((), activity_pagers=(self.pager,))
        with session:
            keys.read(0, 2, torch.device("cpu"))
            context = contextvars.copy_context()
            outputs = []
            thread = threading.Thread(target=lambda: outputs.append(context.run(keys.read, 2, 4, torch.device("cpu"))))
            thread.start(); thread.join()
            self.assertTrue(raw_equal(outputs[0], source[..., 2:4, :]))
            self.assertEqual(session.reused_activity_files, 0)
            self.assertEqual(session.opened_activity_files, 1)
        again = context.run(keys.read, 4, 6, torch.device("cpu"))
        self.assertTrue(raw_equal(again, source[..., 4:6, :]))
        self.assertEqual(session.opened_activity_files, 1)

    def test_nested_raw_operation_preserves_parent_sqlite_keeper_and_closes_own_fds(self):
        _source, keys, _values = self.pages()
        path = Path(self.temporary.name) / "metadata.sqlite"
        with sqlite3.connect(path) as connection:
            connection.execute("CREATE TABLE value (number INTEGER)")
        store = types.SimpleNamespace(path=path)
        parent = R.ReadSession((store,))
        child = R.ReadSession((), activity_pagers=(self.pager,))
        with parent:
            connection = sqlite3.connect(path, isolation_level=None)
            parent.enlist(str(path.resolve()), connection)
            with child as returned:
                self.assertIs(returned, parent)
                keys.read(0, 2, torch.device("cpu"))
                self.assertIs(R.borrow_read_connection(path)._participant.connection, connection)
            self.assertEqual(len(child._activity_files), 0)
            self.assertIs(R._READ.get(), parent)
            self.assertIsNone(R._ACTIVITY_READ.get())
            self.assertEqual(len(parent.connections), 1)
        self.assertEqual(len(parent.connections), 0)

    def test_raw_only_operation_does_not_interpose_on_unrelated_sqlite_access(self):
        session = R.ReadSession((), activity_pagers=(self.pager,))
        self.assertIsNone(R._READ.get())
        with session:
            self.assertIsNone(R._READ.get())
            self.assertIs(R._ACTIVITY_READ.get(), session)
        self.assertIsNone(R._ACTIVITY_READ.get())

    def test_stop_closes_retained_descriptors_and_releases_metadata(self):
        _source, keys, values = self.pages()
        session = R.ReadSession((), activity_pagers=(self.pager,))
        with self.assertRaises(A.WorkingAttentionCancelled):
            with session:
                keys.read(0, 2, torch.device("cpu")); values.read(0, 2, torch.device("cpu"))
                self.pager._cancelled = lambda: True
                keys.read(2, 4, torch.device("cpu"))
        self.pager._cancelled = None
        self.assertEqual(len(session._activity_files), 0)
        self.assertEqual(self.policy.active, 0)
        self.assertIsNone(R._ACTIVITY_READ.get())

    def test_actual_attention_forward_bits_rng_tiles_and_file_reuse_match_unkept_reads(self):
        for dtype in (torch.float32, torch.float64):
            source, keys, values = self.pages(dtype=dtype)
            query = source[..., :4, :].div(13)
            options = dict(position_offset=12, query_chunk_tokens=2, key_chunk_tokens=2,
                dropout=.25, training=True, pager=self.pager)
            torch.manual_seed(833)
            with acceleration_scope(False), patch.object(A, "ReadSession",
                    side_effect=AssertionError("Acceleration Off entered optional descriptor reuse")):
                expected = A.exact_causal_attention(query, keys, values, **options)
            expected_rng = torch.get_rng_state()
            observed = []
            def entered(*args, **kwargs):
                session = R.ReadSession(*args, **kwargs); observed.append(session); return session
            torch.manual_seed(833)
            with patch.object(A, "ReadSession", side_effect=entered):
                actual = A.exact_causal_attention(query, keys, values, **options)
            self.assertTrue(raw_equal(actual, expected), dtype)
            self.assertTrue(torch.equal(torch.get_rng_state(), expected_rng))
            self.assertEqual(len(observed), 1)
            self.assertGreater(observed[0].reused_activity_files, 0)
            self.assertEqual(len(observed[0]._activity_files), 0)

    def test_acceleration_off_skips_cold_pairs_but_keeps_paging_and_attention_bits(self):
        cold = importlib.import_module(PACKAGE + ".cold_kv_pair")
        generator = torch.Generator().manual_seed(173)
        source = torch.rand((1, 4, 20, 64), generator=generator)
        keys, values = self.pager.sequence(source), self.pager.sequence(source.flip(-1))
        self.addCleanup(keys.close)
        self.addCleanup(values.close)
        query = source[..., -1:, :]
        args = (query, keys, values, 19, 1, 16, 0., 0, self.pager)
        with patch.object(cold, "maybe_read_pair", return_value=None) as on:
            literal = A._attention_forward(*args)
        self.assertGreater(on.call_count, 0)
        with acceleration_scope(False), patch.object(cold, "maybe_read_pair",
                side_effect=AssertionError("Acceleration Off entered cold-pair admission")):
            off = A._attention_forward(*args)
        self.assertTrue(all(raw_equal(a, b) for a, b in zip(literal, off)))

    def test_ultra_readout_stop_keeps_original_pending_metadata_owner(self):
        cortical = importlib.import_module(PACKAGE + ".ultra_native_cortical_runtime")
        temporal = importlib.import_module(PACKAGE + ".ultra_temporal")
        for operation, lost in (("append", False), ("fork", True)):
            with self.subTest(operation=operation, lost=lost):
                pager, ledger = self._ledger_pager("readout-stop-" + operation)
                root = types.SimpleNamespace(_working_pager=lambda: pager)
                held, attempts = [], []
                target = ("Ultra cortical readout index" if operation == "append"
                          else "Ultra private cortical readout index")
                stop, refusal = InterruptedError("original paged readout Stop"), OSError("RAM release refused")
                foreign = object()
                stop.retirement_owner = foreign

                def reserve(size, purpose):
                    lease = pager.resource_policy.reserve_ram(size, purpose)
                    if purpose == target: held.append(lease)
                    return lease

                def release(lease):
                    if held and lease is held[0]:
                        attempts.append(lease._lease.token)
                        if len(attempts) == 1:
                            if lost: lease.release()
                            raise refusal
                    lease.release()

                region = types.SimpleNamespace(width=4, resources=temporal.ResourceHooks(reserve, release))
                values = torch.arange(8, dtype=torch.float32).reshape(1, 2, 4)
                source = pager.sequence(values)
                try:
                    history = cortical._Readouts.restore(region, root,
                        {"keys": {"first": 0, "second": 1}, "sequence": source, "resident": ()}, 1, values.dtype)
                finally:
                    source.close()
                try:
                    with patch.object(type(history.sequence), operation, side_effect=stop):
                        with self.assertRaises(InterruptedError) as caught:
                            if operation == "append": history.append("unpublished", values[:, 0])
                            else: history.fork(root)
                    self.assertIs(caught.exception, stop)
                    self.assertIs(stop.retirement_owner, foreign)
                    owner = stop.readout_retirement_owner
                    self.assertIs(stop.readout_cleanup_error.__cause__, refusal)
                    if operation == "append": self.assertIs(owner, history)
                    else: self.assertIn((owner, None), history._retired)
                    self.assertEqual(history.keys, {"first": 0, "second": 1})
                    self.assertTrue(raw_equal(history.read("first", torch.device("cpu")), values[:, 0]))
                    token = held[0]._lease.token
                    self.assertEqual(attempts, [token])
                    with ledger._transaction() as db:
                        pending = db.execute("SELECT state FROM leases WHERE token=?", (token,)).fetchone()
                    self.assertEqual(pending, None if lost else ("pending",))
                    history._cleanup(committed=False)
                    self.assertEqual(attempts, [token, token])
                    with ledger._transaction() as db:
                        self.assertIsNone(db.execute("SELECT token FROM leases WHERE token=?", (token,)).fetchone())
                finally:
                    history.close()

    def test_first_order_gradient_bits_and_dropout_rng_match_original_read_schedule(self):
        generator = torch.Generator().manual_seed(91)
        tensors = [torch.randn(shape, generator=generator, dtype=torch.float64)
            for shape in ((1, 1, 4, 4), (1, 1, 16, 4), (1, 1, 16, 4))]
        outputs, gradients, states = [], [], []
        for retained in (False, True):
            values = [value.clone().requires_grad_() for value in tensors]
            torch.manual_seed(737)
            window = nullcontext() if retained else patch.object(A, "_attention_page_read_window", lambda *_args: nullcontext())
            with window:
                output = A.exact_causal_attention(*values, position_offset=12, query_chunk_tokens=2,
                    key_chunk_tokens=2, dropout=.2, training=True, pager=self.pager)
                derivative = torch.autograd.grad(output, values, torch.ones_like(output))
            outputs.append(output); gradients.append(derivative); states.append(torch.get_rng_state())
        self.assertTrue(raw_equal(*outputs))
        for left, right in zip(*gradients): self.assertTrue(raw_equal(left, right))
        self.assertTrue(torch.equal(*states))

    def test_resident_prefill_joins_exact_owned_head_lanes_without_reordering_pager(self):
        from collections import OrderedDict

        lanes = importlib.import_module(PACKAGE + ".prefill_head_lanes")
        if not lanes._reference_backend(): self.skipTest("qualified arm64 CPU MatMul required")

        class HeadPolicy(Policy):
            def reserve_ram(self, size, purpose, **kwargs):
                return super().reserve_ram(size, purpose)

        policy = HeadPolicy()
        resident = A.WorkingAttentionPager(Path(self.temporary.name) / "heads", resident_budget_bytes=8 << 20,
            scratch_budget_bytes=4 << 20, device_tile_budget_bytes=16 << 20, resource_policy=policy, page_tokens=64)
        self.addCleanup(resident.close)
        generator = torch.Generator().manual_seed(31)
        query = torch.randn((1, 8, 64, 64), generator=generator)
        key, value = (resident.sequence(torch.randn((1, 8, 128, 64), generator=generator)) for _ in range(2))
        self.addCleanup(key.close); self.addCleanup(value.close)
        self.assertEqual(resident._spill_bytes, 0)
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)

        def run():
            events = []
            def stopped():
                events.append(("stop", threading.get_ident()))
                return False
            with resident.activate(stopped), torch.no_grad():
                output, norm = A._attention_forward(query, key, value, 64, 64, 64, 0., 0, resident)
            return output, norm, events

        with patch.object(lanes, "_reference_backend", return_value=False):
            stock, stock_norm, stock_events = run()
        worker_threads = []
        lane = lanes._lane
        def trace_lane(*args):
            worker_threads.append(threading.get_ident())
            return lane(*args)

        # Clock fixture exercises an accepted dispatch, not a performance claim.
        clock = iter((0, 200, 200, 240, 440, 440, 441, 500))
        with (patch.object(lanes, "_COST", OrderedDict()), patch.object(lanes, "_POLICY", HeadPolicy),
                patch.object(lanes, "_RESERVE", HeadPolicy.reserve_ram), patch.object(lanes, "_lane", trace_lane),
                patch.object(lanes, "maybe_resident_prefill_statistics", return_value=None),
                patch.object(lanes, "perf_counter_ns", side_effect=lambda: next(clock))):
            parallel, parallel_norm, parallel_events = run()
            self.assertEqual(list(lanes._COST.values()), [True])
        self.assertTrue(raw_equal(stock, parallel) and raw_equal(stock_norm, parallel_norm))
        self.assertEqual(parallel_events, stock_events)
        self.assertEqual(len(worker_threads), 2)
        self.assertNotIn(threading.get_ident(), worker_threads)
        self.assertEqual(sum(purpose == "resident prefill head-lane staging" for _, purpose in policy.calls), 2)

    def test_prefill_query_lanes_split_positions_and_keep_every_key_and_state_bit(self):
        from collections import OrderedDict

        lanes = importlib.import_module(PACKAGE + ".prefill_head_lanes")
        if not lanes._reference_backend(): self.skipTest("qualified arm64 CPU reductions required")

        class QueryPolicy(Policy):
            def reserve_ram(self, size, purpose, **kwargs):
                return super().reserve_ram(size, purpose)

        policy = QueryPolicy()
        resident = A.WorkingAttentionPager(Path(self.temporary.name) / "positions", resident_budget_bytes=8 << 20,
            scratch_budget_bytes=4 << 20, device_tile_budget_bytes=16 << 20, resource_policy=policy, page_tokens=64)
        self.addCleanup(resident.close)
        generator = torch.Generator().manual_seed(49)
        query = torch.randn((1, 8, 64, 64), generator=generator)
        key, value = (resident.sequence(torch.randn((1, 8, 128, 64), generator=generator)) for _ in range(2))
        self.addCleanup(key.close); self.addCleanup(value.close)
        self.assertEqual(resident._spill_bytes, 0)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

        def run():
            events = []
            read = A._read
            def stopped():
                events.append(("stop", threading.get_ident()))
                return False
            def observed(source, start, end, device):
                events.append(("key" if source is key else "value", start, end, threading.get_ident()))
                return read(source, start, end, device)
            with resident.activate(stopped), torch.no_grad(), patch.object(A, "_read", observed):
                output, norm = A._attention_forward(query, key, value, 64, 64, 64, 0., 0, resident)
            return output, norm, events

        with (patch.object(lanes, "maybe_resident_prefill_statistics", return_value=None),
                patch.object(lanes, "maybe_resident_prefill_score", return_value=None)):
            stock, stock_norm, original_events = run()
        visited = []
        query_lane = lanes._query_lane
        def traced(maximum, mass, scores, begin, end, inference):
            visited.append((begin, end, scores.shape[1], scores.shape[-1], threading.get_ident()))
            return query_lane(maximum, mass, scores, begin, end, inference)

        # Exercise the accepted runtime path without a timing-dependent test.
        clock = iter((0, 200, 200, 240, 440, 440, 441, 500))
        with (patch.object(lanes, "_QUERY_COST", OrderedDict()), patch.object(lanes, "_POLICY", QueryPolicy),
                patch.object(lanes, "_RESERVE", QueryPolicy.reserve_ram), patch.object(lanes, "_query_lane", traced),
                patch.object(lanes, "maybe_resident_prefill_score", return_value=None),
                patch.object(lanes, "perf_counter_ns", side_effect=lambda: next(clock))):
            parallel, parallel_norm, parallel_events = run()
            self.assertEqual(list(lanes._QUERY_COST.values()), [True])
        self.assertTrue(raw_equal(stock, parallel) and raw_equal(stock_norm, parallel_norm))
        self.assertEqual(parallel_events, original_events)
        self.assertEqual(sorted(record[:4] for record in visited), [(0, 32, 8, 64)] * 2 + [(32, 64, 8, 64)] * 2)
        owner = threading.get_ident()
        self.assertTrue(all((record[-1] == owner) == (record[0] == 0) for record in visited))

    def test_resident_lookahead_joins_exact_mass_and_value_or_falls_back(self):
        from collections import OrderedDict

        method = importlib.import_module(PACKAGE + ".resident_attention_decomposition")
        lanes = method.lanes
        if not lanes._reference_backend(): self.skipTest("qualified arm64 CPU attention required")

        class DecompositionPolicy(Policy):
            def reserve_ram(self, size, purpose, **kwargs):
                return super().reserve_ram(size, purpose)

        policy = DecompositionPolicy()
        resident = A.WorkingAttentionPager(Path(self.temporary.name) / "decomposition", resident_budget_bytes=8 << 20,
            scratch_budget_bytes=4 << 20, device_tile_budget_bytes=16 << 20, resource_policy=policy, page_tokens=128)
        self.addCleanup(resident.close)
        random = torch.Generator().manual_seed(51)
        query = torch.randn((1, 8, 32, 64), generator=random)
        key, value = (resident.sequence(torch.randn((1, 8, 256, 64), generator=random)) for _ in range(2))
        self.addCleanup(key.close); self.addCleanup(value.close)
        self.assertEqual(resident._spill_bytes, 0)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

        def run():
            events, read = [], A._read
            def stopped():
                events.append(("stop", threading.get_ident()))
                return False
            def watched(source, start, end, device):
                events.append(("key" if source is key else "value", start, end, threading.get_ident()))
                return read(source, start, end, device)
            with resident.activate(stopped), torch.no_grad(), patch.object(A, "_read", watched):
                output, norm = A._attention_forward(query, key, value, 224, 32, 128, 0., 0, resident)
            return output, norm, events

        with patch.object(method, "maybe_decompose_resident_tile", return_value=None):
            stock, stock_norm, stock_events = run()
        for faster, times, count in ((True, (0, 200, 200, 240, 440, 440, 441, 500), 2),
                (False, (0, 200, 200, 500, 700, 700, 701), 1)):
            worker = []
            mass_lane, clock = method._mass_lane, iter(times)
            def watched_mass(correction, mass, weights, inference):
                worker.append((weights.shape[-1], threading.get_ident()))
                return mass_lane(correction, mass, weights, inference)
            with (patch.object(method, "_COST", OrderedDict()), patch.object(lanes, "_POLICY", DecompositionPolicy),
                    patch.object(lanes, "_RESERVE", DecompositionPolicy.reserve_ram),
                    patch.object(method, "_mass_lane", watched_mass),
                    patch.object(method, "perf_counter_ns", side_effect=lambda: next(clock))):
                chosen, chosen_norm, events = run()
                self.assertEqual(list(method._COST.values()), [faster])
            self.assertTrue(raw_equal(stock, chosen) and raw_equal(stock_norm, chosen_norm))
            self.assertEqual(events, stock_events)
            self.assertEqual([keys for keys, _ in worker], [128] * count)
            self.assertNotIn(threading.get_ident(), [thread for _, thread in worker])

    @unittest.skipUnless(torch.backends.mps.is_available(), "actual MPS attention primitive required")
    def test_actual_mps_transfers_attention_bits_and_rng_match_unkept_io(self):
        source, keys, values = self.pages()
        query = source[..., :4, :].div(13).to("mps")
        options = dict(position_offset=12, query_chunk_tokens=2, key_chunk_tokens=2,
            dropout=.25, training=True, pager=self.pager)
        outputs, states = [], []
        for retained in (False, True):
            torch.manual_seed(613)
            window = nullcontext() if retained else patch.object(A, "_attention_page_read_window", lambda *_args: nullcontext())
            with window:
                outputs.append(A.exact_causal_attention(query, keys, values, **options))
            states.append(torch.mps.get_rng_state())
        self.assertTrue(raw_equal(*outputs))
        self.assertTrue(torch.equal(*states))


if __name__ == "__main__": unittest.main()
