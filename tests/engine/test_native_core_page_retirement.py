"""Real private mmap/SQLite quota retirement; no neural model or provider."""
from __future__ import annotations

import gc
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from omni_core import native_core_paging as N
from omni_core.shared_resource_ledger import SharedResourceLedger
from .test_native_core_paging import StorageOwner


class Lease:
    def __init__(self, actual): self.actual, self.fail_release = actual, False
    def __getattr__(self, name): return getattr(self.actual, name)
    def release(self):
        if self.fail_release:
            self.fail_release = False
            raise OSError("actual quota release ACK refused")
        return self.actual.release()


class Policy:
    def __init__(self, ledger): self.ledger, self.leases = ledger, []
    def reserve_spill(self, size, _purpose):
        result = Lease(self.ledger.reserve("page-component", "spill", size))
        self.leases.append(result)
        return result


class NativeCorePageRetirementTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="omni-native-retirement-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.ledger = SharedResourceLedger(self.root / "quota.sqlite3")
        self.ledger.register_owner("page-component", 2 * 1024 * 1024)
        self.policy = Policy(self.ledger)
        self.pagers = []
        self.addCleanup(self.cleanup)

    def cleanup(self):
        for pager in self.pagers: pager.close()
        gc.collect()

    def pager(self):
        result = N.NativeCorePager(self.root / ("pages-" + str(len(self.pagers))),
            cpu_hot_bytes=0, chunk_bytes=128, resource_policy=self.policy)
        self.pagers.append(result)
        return result

    def owner(self, pager):
        with pager.construction(): return StorageOwner((4, 1024))

    @staticmethod
    def page_path(pager, owner): return pager._owners[owner].maps["_packed_forward_weight"].path

    def charged(self):
        status = self.ledger.status()
        return status["physicalSpillUsageBytes"] + status["pendingSpillBytes"]

    def test_mutable_original_pages_retire_but_exported_mapping_keeps_real_charge(self):
        pager = self.pager(); owner = self.owner(pager)
        path = self.page_path(pager, owner)
        exported = owner._packed_forward_weight.detach()
        exported.fill_(0xAA)
        used = owner._packed_forward_weight.numel()
        self.assertGreater(used, 0)
        report = pager.close()
        self.assertFalse(path.exists())
        self.assertFalse(report["mappingForceClosed"])
        self.assertTrue(bool(exported.eq(0xAA).all()))
        self.assertGreaterEqual(self.charged(), exported.numel())
        del exported
        gc.collect()
        self.ledger.reconcile_owner("page-component")
        self.assertEqual(self.charged(), 0)

    def test_same_size_replacement_is_preserved_with_original_quota_until_restored(self):
        pager = self.pager(); owner = self.owner(pager)
        path = self.page_path(pager, owner)
        original = self.root / "actual-original.page"
        path.rename(original)
        foreign = b"user" * 1024
        path.write_bytes(foreign)
        used = owner._packed_forward_weight.numel()
        report = pager.close()
        self.assertEqual(path.read_bytes(), foreign)
        self.assertGreaterEqual(self.charged(), used)
        self.assertIn(path, pager._owned_files)
        self.assertIsNotNone(pager._quota_leases.get(path))
        self.assertTrue(report["osHeldResidue"])
        preserved = self.root / "preserved-user-file"
        path.rename(preserved); original.rename(path)
        second = pager.close()
        self.assertFalse(path.exists()); self.assertFalse(second["osHeldResidue"])
        self.assertEqual(preserved.read_bytes(), foreign)
        self.assertEqual(self.charged(), 0)

    def test_symlink_and_hardlink_are_never_unlinked_or_refreshed_as_owned_pages(self):
        for kind in ("symlink", "hardlink"):
            with self.subTest(kind=kind):
                pager = self.pager(); owner = self.owner(pager)
                path = self.page_path(pager, owner)
                lease = pager._quota_leases[path]
                alias = self.root / (kind + "-alias")
                original = self.root / (kind + "-original")
                if kind == "symlink":
                    path.rename(original); alias.write_bytes(b"keep this user data"); path.symlink_to(alias)
                else: os.link(path, alias)
                before = owner._packed_forward_weight.numel()
                with patch.object(lease, "refresh_physical", side_effect=AssertionError("foreign page refresh")):
                    owner._packed_forward_weight.fill_(0xAA)
                    report = pager.close()
                self.assertTrue(report["osHeldResidue"])
                self.assertGreaterEqual(self.charged(), before)
                self.assertIn(path, pager._owned_files)
                if kind == "symlink":
                    self.assertEqual(alias.read_bytes(), b"keep this user data")
                    self.assertTrue(path.is_symlink()); path.unlink(); original.rename(path)
                else:
                    self.assertTrue(path.exists()); self.assertTrue(alias.exists()); alias.unlink()
                pager.close()
                self.assertFalse(path.exists()); self.assertEqual(self.charged(), 0)

    def test_replaced_parent_does_not_redirect_cleanup_to_foreign_directory(self):
        pager = self.pager(); owner = self.owner(pager)
        path = self.page_path(pager, owner)
        original = self.root / "held-original-directory"
        pager.directory.rename(original); pager.directory.mkdir()
        path.write_bytes(b"foreign file at old parent/name")
        foreign = path.read_bytes()
        before = self.charged()
        report = pager.close()
        self.assertTrue(report["osHeldResidue"])
        self.assertEqual(path.read_bytes(), foreign)
        self.assertGreaterEqual(self.charged(), before)
        preserved = self.root / "preserved-foreign-directory"
        pager.directory.rename(preserved); original.rename(pager.directory)
        pager.close()
        self.assertEqual((preserved / path.name).read_bytes(), foreign)
        self.assertEqual(self.charged(), 0)

    def test_failed_unlink_keeps_receipt_and_closed_cleanup_is_retryable(self):
        pager = self.pager(); owner = self.owner(pager)
        path = self.page_path(pager, owner)
        original = os.unlink
        def refuse(name, *arguments, **settings):
            if Path(name).name == path.name: raise OSError("actual unlink refusal")
            return original(name, *arguments, **settings)
        with patch.object(N.os, "unlink", refuse): report = pager.close()
        self.assertTrue(path.exists()); self.assertTrue(report["osHeldResidue"])
        self.assertIn(path, pager._owned_file_receipts)
        self.assertGreater(self.charged(), 0)
        report = pager.close()
        self.assertFalse(path.exists()); self.assertFalse(report["osHeldResidue"])
        self.assertEqual(self.charged(), 0)

    def test_release_ack_failure_keeps_unlinked_receipt_and_never_deletes_replacement(self):
        pager = self.pager(); owner = self.owner(pager)
        path = self.page_path(pager, owner)
        lease = pager._quota_leases[path]
        lease.fail_release = True
        with self.assertRaisesRegex(OSError, "release ACK"): pager.close()
        self.assertFalse(path.exists())
        self.assertIn(path, pager._owned_files)
        self.assertIs(pager._quota_leases[path], lease)
        self.assertTrue(pager._owned_file_receipts[path].unlinked)
        path.write_bytes(b"new user file after original unlink")
        pager.close()
        self.assertEqual(path.read_bytes(), b"new user file after original unlink")
        self.assertIn(path, pager._owned_files)
        path.unlink(); pager.close()
        self.assertNotIn(path, pager._owned_files)
        self.assertEqual(self.charged(), 0)

    def test_partial_truncation_and_mapping_failure_delete_only_genuine_created_file(self):
        for failure in ("truncate", "map"):
            with self.subTest(failure=failure):
                pager = self.pager()
                if failure == "map":
                    fault = patch.object(N.mmap, "mmap", side_effect=OSError("actual map refusal"))
                else:
                    operation = "posix_fallocate" if hasattr(os, "posix_fallocate") else "ftruncate"
                    original = os.ftruncate
                    def truncate(descriptor, *settings):
                        original(descriptor, 19)
                        raise OSError("actual truncate refusal")
                    fault = patch.object(N.os, operation, truncate)
                with fault, self.assertRaisesRegex(OSError, "actual .* refusal"): self.owner(pager)
                self.assertFalse(pager._owned_files)
                self.assertFalse(pager._quota_leases)
                self.assertEqual(self.charged(), 0)
                pager.close()

    def test_partial_opener_without_a_returned_fd_never_mints_path_authority(self):
        pager = self.pager()
        original = os.open
        def create_then_fail(name, flags, *arguments, **settings):
            descriptor = original(name, flags, *arguments, **settings)
            if str(name).endswith(".packed-page"):
                os.close(descriptor)
                raise OSError("opener failed before returning actual FD")
            return descriptor
        with patch.object(N.os, "open", create_then_fail), self.assertRaisesRegex(OSError, "actual FD"):
            self.owner(pager)
        self.assertEqual(len(pager._owned_files), 1)
        path = next(iter(pager._owned_files))
        self.assertIsNone(pager._owned_file_receipts[path].identity)
        self.assertGreater(self.charged(), 0)
        report = pager.close()
        self.assertTrue(path.exists()); self.assertTrue(report["osHeldResidue"])
        # Only the fixture removes its known synthetic residue. This does not
        # grant the pager a posthoc receipt or change any production policy.
        path.unlink(); pager._quota_leases[path].release()
        self.assertEqual(self.charged(), 0)

    def test_receipt_holder_allocation_precedes_the_actual_spill_promise_and_open(self):
        pager = self.pager()
        original = os.open
        opened = []
        error = MemoryError("actual spill receipt allocation refused")

        def observe(name, flags, *arguments, **settings):
            descriptor = original(name, flags, *arguments, **settings)
            if str(name).endswith(".packed-page"):
                opened.append((Path(name), descriptor))
            return descriptor

        try:
            with patch.object(N.os, "open", observe), patch.object(N, "_NativeFileReceipt", side_effect=error):
                with self.assertRaises(MemoryError) as raised: self.owner(pager)
            self.assertIs(raised.exception, error)
            self.assertEqual(opened, [])
            self.assertEqual(self.policy.leases, [])
            self.assertEqual(self.charged(), 0)
        finally:
            # Retire only fixture-owned resources if this regression is run
            # against the old code that loses their cleanup holder.
            for path, descriptor in opened:
                os.close(descriptor)
                path.unlink()
            for lease in self.policy.leases: lease.release()

    def test_unopened_spill_release_retries_its_original_lease_without_unlinking(self):
        pager = self.pager()
        original = self.policy.reserve_spill
        attempts = []
        stop, cleanup = InterruptedError("Stop before spill open"), OSError("unopened spill release refused")

        def reserve(size, purpose):
            lease = original(size, purpose)
            release = lease.actual.release_unopened_spill

            def bind(path):
                lease.actual.bind_path(path)
                raise stop

            def release_once(path):
                attempts.append(lease)
                if len(attempts) == 1: raise cleanup
                if len(attempts) == 2: path.write_bytes(b"unrelated same-name marker")
                return release(path)

            lease.bind_path, lease.release_unopened_spill = bind, release_once
            return lease

        with patch.object(self.policy, "reserve_spill", reserve):
            with self.assertRaises(InterruptedError) as raised: self.owner(pager)
        self.assertIs(raised.exception, stop)
        self.assertIs(stop.cleanup_error, cleanup)
        self.assertIs(stop.cleanup_retirement_owner, pager)
        lease, = self.policy.leases
        path, = pager._owned_files
        self.assertEqual(attempts, [lease])
        self.assertIs(pager._quota_leases[path], lease)
        self.assertFalse(path.exists())
        self.assertGreater(self.charged(), 0)
        try:
            observed = pager.close()
            self.assertEqual(path.read_bytes(), b"unrelated same-name marker")
            self.assertEqual(attempts, [lease, lease])
            self.assertIs(pager._quota_leases[path], lease)
            self.assertEqual(self.ledger.status()["physicalSpillUsageBytes"], 0)
            self.assertGreater(self.ledger.status()["pendingSpillBytes"], 0)
            self.assertTrue(observed["osHeldResidue"])
        finally: path.unlink()
        last = pager.close()
        self.assertEqual(attempts, [lease, lease, lease])
        self.assertEqual(last["filesUnlinked"], 0)
        self.assertEqual(self.charged(), 0)

    def test_cooling_stop_survives_lost_spill_release_ack_without_publishing_partial_bytes(self):
        import importlib
        W = importlib.import_module(N.__package__ + ".working_attention_paging")
        pager = self.pager()
        pager.cpu_hot_bytes = 2 * 1024 * 1024
        owner = self.owner(pager)
        source = owner._packed_forward_weight
        expected = source.clone()
        original = self.policy.reserve_spill
        retries = []
        stop = W.WorkingAttentionCancelled("Stop partway through a bounded spill copy")
        cleanup = OSError("partial spill release did not acknowledge")

        def reserve(size, purpose):
            lease = original(size, purpose)
            release = lease.release
            def retire():
                retries.append(lease)
                if len(retries) == 1: raise cleanup
                return release()
            lease.release = retire
            return lease

        def cancelled():
            if pager._transfer_bytes == pager.chunk_bytes: raise stop

        with patch.object(self.policy, "reserve_spill", reserve):
            with self.assertRaises(type(stop)) as raised: pager.cool_to_budget(0, cancelled=cancelled)
        self.assertIs(raised.exception, stop)
        self.assertIs(stop.cleanup_error, cleanup)
        self.assertIs(stop.cleanup_retirement_owner, pager)
        self.assertIs(owner._packed_forward_weight, source)
        self.assertTrue(torch.equal(owner._packed_forward_weight, expected))
        self.assertFalse(pager._owners[owner].maps)
        self.assertEqual(pager._transfer_bytes, pager.chunk_bytes)
        loan, = self.policy.leases
        path, = pager._owned_files
        self.assertIs(pager._quota_leases[path], loan)
        self.assertEqual(retries, [loan])
        self.assertFalse(path.exists())
        pager.close()
        self.assertEqual(retries, [loan, loan])
        self.assertFalse(pager._owned_files)
        self.assertTrue(torch.equal(source, expected))
        stop.__traceback__ = cleanup.__traceback__ = None
        gc.collect()
        self.ledger.reconcile_owner("page-component")
        self.assertEqual(self.charged(), 0)

    def test_dirty_quota_refresh_can_change_heap_before_later_owner_cools(self):
        pager = self.pager()
        early = self.owner(pager)
        pager.cpu_hot_bytes = 8192
        later = self.owner(pager)
        with pager.construction():
            tiny = [StorageOwner((1, 8)) for _ in range(6)]
        hot = later._packed_forward_weight
        original = early._packed_forward_weight
        lease = pager._quota_leases[self.page_path(pager, early)]
        refresh = lease.refresh_physical
        original.fill_(0x5A)

        def grow_later_owner():
            refresh()
            hot.resize_(10, 1024).fill_(0x36)

        with patch.object(lease, "refresh_physical", grow_later_owner):
            pager.cool_to_budget()
        self.assertIs(early._packed_forward_weight, original)
        self.assertTrue(bool(original.eq(0x5A).all()))
        self.assertIsNot(later._packed_forward_weight, hot)
        self.assertTrue(torch.equal(later._packed_forward_weight, hot))
        self.assertEqual(pager.status()["cpuMappedLogicalBytes"], 14340)
        self.assertEqual(pager.status()["registeredPackedOwners"], 2 + len(tiny))

    def test_hot_promotion_stop_retains_exact_ram_lease_until_actual_target_storage_retires(self):
        from omni_core.generation_history import retry_generation_history_cleanup
        from omni_core.offload import GIB, ResourcePolicy
        for phase in ("allocate", "copy"):
            with self.subTest(phase=phase):
                policy = ResourcePolicy(self.root, ram_reserve_bytes=1024 * 1024, disk_reserve_bytes=GIB,
                    shared_resource_owner_id="page-component", shared_storage_pool_bytes=2 * 1024 * 1024,
                    shared_ledger=self.ledger, execution_device="cpu")
                pager = N.NativeCorePager(self.root / ("promotion-" + phase), cpu_hot_bytes=0,
                    chunk_bytes=128, resource_policy=policy)
                self.pagers.append(pager)
                module = self.owner(pager)
                source = module._packed_forward_weight
                before = source.clone()
                pager.cpu_hot_bytes = 1024 * 1024
                stop, refused = InterruptedError("Stop during cold-to-hot promotion"), OSError("RAM release ACK refused")
                loans, attempts, survivors = [], [], []
                allocate, copy = torch.empty_like, pager._copy_bounded
                reserve, release = policy.reserve_ram, self.ledger.release

                def admission(size, label):
                    lease = reserve(size, label)
                    if label == "native cold-to-hot packed promotion": loans.append(lease)
                    return lease

                def allocate_first(value, **kwargs):
                    if value is source and phase == "allocate": raise stop
                    return allocate(value, **kwargs)

                def copy_then_stop(value, target, **kwargs):
                    count = copy(value, target, **kwargs)
                    if value is source and phase == "copy":
                        survivors.append(target.detach().reshape(-1)[:13])
                        raise stop
                    return count

                def retire(token):
                    if any(lease._lease.token == token for lease in loans):
                        attempts.append(token)
                        if len(attempts) == 1: raise refused
                    return release(token)

                def pending(token):
                    with self.ledger._transaction() as db:
                        return db.execute("SELECT state FROM leases WHERE token=?", (token,)).fetchone()

                with patch.object(policy, "reserve_ram", admission), patch.object(torch, "empty_like", allocate_first), \
                        patch.object(pager, "_copy_bounded", copy_then_stop), patch.object(self.ledger, "release", retire):
                    try:
                        with self.assertRaises(InterruptedError) as error: pager.promote_hot_to_budget()
                        self.assertIs(error.exception, stop)
                        self.assertIs(stop.cleanup_error, refused)
                        self.assertIs(stop.cleanup_retirement_owner, pager)
                        lease, = loans
                        token = lease._lease.token
                        self.assertEqual(pending(token), ("pending",))
                        self.assertIs(module._packed_forward_weight, source)
                        self.assertTrue(torch.equal(source, before))
                        self.assertIn("_packed_forward_weight", pager._owners[module].maps)
                        pager.close()
                        if phase == "copy":
                            self.assertEqual(attempts, [token])
                            self.assertEqual(pending(token), ("pending",))
                            self.assertTrue(torch.equal(survivors[0], before.reshape(-1)[:13]))
                            survivors.clear()
                            # Stop and its cleanup exception can also own the
                            # still-unpublished torch target via traceback.
                            stop.__traceback__ = refused.__traceback__ = None
                            gc.collect()
                            retry_generation_history_cleanup()
                        self.assertIsNone(pending(token))
                        self.assertEqual(attempts, [token, token])
                        self.assertTrue(torch.equal(source, before))
                    finally:
                        survivors.clear()
                        stop.__traceback__ = refused.__traceback__ = None
                        if not hasattr(stop, "cleanup_retirement_owner"):
                            for lease in loans: release(lease._lease.token)

    def test_custom_promotion_context_cannot_publish_a_suppressed_partial_copy(self):
        pager = self.pager()
        owner = self.owner(pager)
        source = owner._packed_forward_weight
        original = source.clone()
        pager.cpu_hot_bytes = 1024 * 1024
        stop = InterruptedError("Stop during a custom promotion context")
        effects = []

        class Custom:
            def __enter__(self): effects.append("enter"); return self
            def __exit__(self, _error_type, error, _trace):
                effects.append(error)
                return True
            def mark_allocated(self, _size): raise AssertionError("partial copy cannot be committed")
            def release(self): raise AssertionError("consumed custom context cannot be retried")

        def copy(_source, target):
            target.reshape(-1)[0] = 0xff
            raise stop

        with patch.object(self.policy, "reserve_ram", return_value=Custom(), create=True), \
                patch.object(pager, "_copy_bounded", copy):
            with self.assertRaises(InterruptedError) as caught: pager.promote_hot_to_budget()
        self.assertIs(caught.exception, stop)
        self.assertEqual(effects, ["enter", stop])
        self.assertIsNone(pager._pending_promotion_ram)
        self.assertIs(owner._packed_forward_weight, source)
        self.assertTrue(torch.equal(source, original))
        self.assertIn("_packed_forward_weight", pager._owners[owner].maps)

    def test_quota_callback_replacement_refuses_publication_and_preserves_both_files(self):
        pager = self.pager()
        original_reserve = self.policy.reserve_spill
        original_file = self.root / "pre-publication-original"
        def reserve(size, purpose):
            lease = original_reserve(size, purpose)
            def commit(*arguments, **settings):
                result = lease.actual.commit(*arguments, **settings)
                path = Path(settings["path"])
                path.rename(original_file)
                path.write_bytes(b"foreign same-name page after quota callback")
                return result
            lease.commit = commit
            return lease
        with patch.object(self.policy, "reserve_spill", reserve):
            with self.assertRaisesRegex(ValueError, "changed during quota publication") as raised:
                self.owner(pager)
        self.assertIs(raised.exception.retirement_owner, pager)
        path = next(iter(pager._owned_files))
        self.assertEqual(path.read_bytes(), b"foreign same-name page after quota callback")
        self.assertGreater(self.charged(), 0)
        preserved = self.root / "preserved-foreign-publication"
        path.rename(preserved); original_file.rename(path)
        pager.close()
        self.assertFalse(path.exists())
        self.assertEqual(preserved.read_bytes(), b"foreign same-name page after quota callback")
        self.assertEqual(self.charged(), 0)

    def test_unpublished_mapping_close_refusal_retains_file_and_pending_quota(self):
        pager = self.pager()
        original_map = N.mmap.mmap
        original_reserve = self.policy.reserve_spill
        class RefusingMap(original_map):
            failures = 1
            def close(self):
                if self.failures:
                    self.failures -= 1
                    raise OSError("actual partial mapping close refusal")
                return super().close()
        def reserve(size, purpose):
            lease = original_reserve(size, purpose)
            def commit(*_arguments, **_settings): raise OSError("actual quota publication refusal")
            lease.commit = commit
            return lease
        with patch.object(N.mmap, "mmap", RefusingMap), patch.object(self.policy, "reserve_spill", reserve):
            with self.assertRaisesRegex(OSError, "mapping close refusal") as raised: self.owner(pager)
        self.assertIs(raised.exception.retirement_owner, pager)
        self.assertEqual(len(pager._pending_mapping_closes), 1)
        path = next(iter(pager._owned_files))
        self.assertTrue(path.exists()); self.assertGreater(self.charged(), 0)
        pager.close()
        gc.collect()
        self.assertFalse(path.exists()); self.assertFalse(pager._pending_mapping_closes)
        self.assertEqual(self.charged(), 0)

    def test_stop_during_unlink_propagates_and_keeps_retry_custody(self):
        pager = self.pager(); owner = self.owner(pager)
        path = self.page_path(pager, owner)
        original = os.unlink
        def stop(name, *arguments, **settings):
            if Path(name).name == path.name: raise InterruptedError("actual unlink Stop")
            return original(name, *arguments, **settings)
        with patch.object(N.os, "unlink", stop), self.assertRaisesRegex(InterruptedError, "unlink Stop"):
            pager.close()
        self.assertTrue(path.exists()); self.assertIn(path, pager._owned_files)
        self.assertGreater(self.charged(), 0)
        pager.close(); self.assertFalse(path.exists()); self.assertEqual(self.charged(), 0)


if __name__ == "__main__": unittest.main()
