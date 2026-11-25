"""Actual tiny writer/rollback/SQLite custody faults, never a neural model."""
from __future__ import annotations

import copy
from contextlib import contextmanager, ExitStack
import errno
import os
from pathlib import Path
import pickle
import tempfile
import sys
import types
import unittest
import uuid
from unittest.mock import patch

import torch

from omni_core import bounded_tensor_io as B, native_core_paging as N
from omni_core.shared_resource_ledger import SharedResourceLedger
from .test_native_core_paging import StorageOwner


class WindowsSharing:
    """Real POSIX files plus explicit Windows share-delete rules, not NT runtime."""
    def __init__(self):
        self.crt, self.shared, self.native_opens = {}, {}, []
        self.original_mkstemp = tempfile.mkstemp
        self.fail_unlink = False
        self.refuse_proof_once = False
    @staticmethod
    def identity(descriptor):
        info = os.fstat(descriptor)
        return info.st_dev, info.st_ino
    def mkstemp(self, *arguments, **settings):
        descriptor, path = self.original_mkstemp(*arguments, **settings)
        self.crt[descriptor] = self.identity(descriptor); self.shared.pop(descriptor, None)
        return descriptor, path
    def open_shared(self, path, *, directory):
        if directory: raise AssertionError("file proof must not open a directory")
        if self.refuse_proof_once:
            self.refuse_proof_once = False
            raise PermissionError("emulated Windows proof-open refusal")
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        self.shared[descriptor] = self.identity(descriptor); self.crt.pop(descriptor, None)
        self.native_opens.append(Path(path))
        return self, descriptor
    def blocked(self, path):
        info = Path(path).stat(follow_symlinks=False)
        identity = info.st_dev, info.st_ino
        for descriptor, original in tuple(self.crt.items()):
            try: current = self.identity(descriptor)
            except OSError: continue
            if current == original == identity and self.shared.get(descriptor) != identity: return True
        return False


class WindowsOs:
    name = "nt"
    def __init__(self, sharing):
        self.sharing = sharing
        self.original_open, self.original_dup = os.open, os.dup
        self.original_replace, self.original_unlink = os.replace, os.unlink
    def __getattr__(self, name): return getattr(os, name)
    def open(self, *arguments, **settings):
        descriptor = self.original_open(*arguments, **settings)
        self.sharing.crt[descriptor] = self.sharing.identity(descriptor)
        self.sharing.shared.pop(descriptor, None)
        return descriptor
    def dup(self, original):
        result = self.original_dup(original)
        identity = self.sharing.identity(result)
        if self.sharing.shared.get(original) == identity: self.sharing.shared[result] = identity
        else: self.sharing.crt[result] = identity
        return result
    def replace(self, source, target, *arguments, **settings):
        if self.sharing.blocked(source): raise PermissionError(errno.EACCES, "emulated Windows rename sharing violation")
        return self.original_replace(source, target, *arguments, **settings)
    def unlink(self, path, *arguments, **settings):
        if self.sharing.fail_unlink:
            self.sharing.fail_unlink = False
            raise PermissionError(errno.EACCES, "emulated transient Windows unlink refusal")
        if self.sharing.blocked(path): raise PermissionError(errno.EACCES, "emulated Windows deletion sharing violation")
        return self.original_unlink(path, *arguments, **settings)


@contextmanager
def windows_sharing():
    from omni_core import root_metadata_publication as metadata
    sharing = WindowsSharing()
    proxy = WindowsOs(sharing)
    with ExitStack() as stack:
        stack.enter_context(patch.object(B, "os", proxy))
        stack.enter_context(patch.object(N, "os", proxy))
        stack.enter_context(patch.object(os, "unlink", proxy.unlink))
        stack.enter_context(patch.object(B.tempfile, "mkstemp", sharing.mkstemp))
        stack.enter_context(patch.object(metadata, "_nt_open", sharing.open_shared))
        stack.enter_context(patch.object(metadata, "_nt_close", lambda _api, handle: os.close(handle)))
        stack.enter_context(patch.dict(sys.modules, {"msvcrt": types.SimpleNamespace(open_osfhandle=lambda handle, _flags: handle)}))
        yield sharing


class Placed:
    """Exact-selected-name protocol with real SQLite leases, not a Main grant."""
    def __init__(self, path, actual):
        self.path, self.actual, self.bindings = path, actual, []
        self.fail_release = False
    def bind_path(self, path):
        if Path(path) != self.path: raise ValueError("selected lease cannot bind a random temporary")
        self.bindings.append(Path(path)); self.actual.bind_path(path)
    def commit(self, *arguments, **settings): return self.actual.commit(*arguments, **settings)
    def begin_file_publication(self, publication): return self.actual.begin_file_publication(publication)
    def prepare_file_publication(self, publication): return self.actual.prepare_file_publication(publication)
    def finish_file_publication(self, publication): return self.actual.finish_file_publication(publication)
    def backing_closed(self): return self.actual.backing_closed()
    def release(self):
        if self.fail_release:
            self.fail_release = False
            raise OSError("actual rollback quota release ACK refused")
        self.actual.release()


class RollbackPublicationTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(prefix="omni-rollback-publication-")
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.ledger = SharedResourceLedger(self.root / "quota.sqlite3")
        self.ledger.register_owner("rollback-component", 1024 * 1024)
        self.leases, self.snapshots = [], []
        self.owner = StorageOwner((4, 1024))
        self.addCleanup(self.cleanup)

    def cleanup(self):
        for snapshot in self.snapshots: snapshot.close()

    def allocate(self, count, _purpose, suffix):
        directory = self.root / "selected"; directory.mkdir(exist_ok=True)
        value = Placed(directory / (uuid.uuid4().hex + suffix),
            self.ledger.reserve("rollback-component", "spill", count))
        self.leases.append(value)
        return value

    def capture(self, *, placed=True):
        value = N.BoundedPackedRollback.capture((self.owner,), directory=self.root / "private",
            allocate_spill=self.allocate if placed else None, chunk_bytes=127)
        self.snapshots.append(value)
        return value

    def charged(self):
        value = self.ledger.status()
        return value["physicalSpillUsageBytes"] + value["pendingSpillBytes"]

    def test_default_writer_wire_chunk_order_and_rng_are_unchanged(self):
        directory = self.root / "wire"; directory.mkdir()
        tensors = {"codes": torch.arange(513, dtype=torch.int64).to(torch.uint8),
            "control": torch.tensor([0., -0., float("nan")], dtype=torch.float32)}
        before = torch.get_rng_state().clone()
        old, owned = directory / "old.safetensors", directory / "owned.safetensors"
        first, second = [], []
        self.assertIsNone(B.atomic_save_tensors_bounded(old, tensors, metadata={"mode": "exact"}, chunk_bytes=31,
            on_chunk=lambda value, start, count: first.append((value.dtype, start, count))))
        publication = B._begin_owned_tensor_publication(owned)
        try:
            self.assertIsNone(B.atomic_save_tensors_bounded(owned, tensors, metadata={"mode": "exact"}, chunk_bytes=31,
                on_chunk=lambda value, start, count: second.append((value.dtype, start, count)), _publication=publication))
            self.assertEqual(old.read_bytes(), owned.read_bytes()); self.assertEqual(first, second)
            self.assertTrue(torch.equal(before, torch.get_rng_state()))
            with self.assertRaises(TypeError): pickle.dumps(publication)
            with self.assertRaises(TypeError): copy.deepcopy(publication)
        finally: publication.close()
        self.assertFalse(owned.exists()); self.assertTrue(old.exists())
        with self.assertRaises(TypeError): B.atomic_save_tensors_bounded(owned, tensors, _publication={"approved": True})

    def test_real_selected_target_lease_and_repeated_restore_retire_original_fds(self):
        snapshot = self.capture()
        publication = snapshot._file_retirement.publication
        held, parent = publication.fd, publication.parent_fd
        expected = self.owner._packed_forward_weight.clone()
        for level in (0xAA, 0):
            self.owner._packed_forward_weight.fill_(level)
            snapshot.restore()
            self.assertTrue(torch.equal(self.owner._packed_forward_weight, expected))
        self.assertTrue(all(path == snapshot.path for path in self.leases[0].bindings))
        self.assertGreater(self.charged(), 0)
        snapshot.close()
        self.assertEqual(self.charged(), 0); self.assertFalse(snapshot.path.exists())
        for descriptor in (held, parent):
            if descriptor is not None:
                with self.assertRaises(OSError): os.fstat(descriptor)

    def test_replacement_links_and_parent_redirection_refuse_delete_and_restore(self):
        for kind in ("replacement", "symlink", "hardlink", "parent"):
            with self.subTest(kind=kind):
                snapshot = self.capture()
                path = snapshot.path
                original = self.root / (kind + "-original")
                foreign = self.root / (kind + "-foreign")
                if kind == "hardlink": os.link(path, foreign)
                elif kind == "parent":
                    path.parent.rename(original); path.parent.mkdir()
                    path.write_bytes(b"foreign parent entry")
                else:
                    path.rename(original)
                    foreign.write_bytes(b"untouched user file")
                    if kind == "symlink": path.symlink_to(foreign)
                    else: path.write_bytes(b"foreign replacement")
                before = self.owner._packed_forward_weight.clone()
                with self.assertRaises((ValueError, OSError)): snapshot.restore()
                self.assertTrue(torch.equal(before, self.owner._packed_forward_weight))
                with self.assertRaises((ValueError, OSError)): snapshot.close()
                self.assertGreater(self.charged(), 0)
                if kind == "hardlink": foreign.unlink()
                elif kind == "parent":
                    path.parent.rename(foreign); original.rename(path.parent)
                else:
                    if kind == "symlink": self.assertEqual(foreign.read_bytes(), b"untouched user file")
                    path.unlink(); original.rename(path)
                snapshot.close(); self.assertFalse(path.exists()); self.assertEqual(self.charged(), 0)

    def test_write_cancel_and_fsync_failures_clean_only_fd_proved_temporary(self):
        original_writer = N.atomic_save_tensors_bounded
        for failure in ("cancel", "fsync", "write"):
            with self.subTest(failure=failure):
                def writer(*arguments, **settings):
                    if failure == "cancel": settings["cancelled"] = lambda: True
                    if failure == "write":
                        def fail(*_parts): raise OSError("actual chunk callback write failure")
                        settings["on_chunk"] = fail
                    return original_writer(*arguments, **settings)
                fault = (patch.object(B.os, "fsync", side_effect=OSError("actual fsync failure"))
                    if failure == "fsync" else patch.object(N, "atomic_save_tensors_bounded", writer))
                with fault, self.assertRaises((OSError, InterruptedError)):
                    self.capture()
                self.assertFalse(self.leases[-1].path.exists())
                self.assertFalse(list(self.leases[-1].path.parent.glob("*.tmp")))
                self.assertEqual(self.charged(), 0)

    def test_rename_and_writer_return_ack_losses_keep_exact_fate(self):
        original_replace, original_writer = os.replace, N.atomic_save_tensors_bounded
        for failure in ("before-rename", "after-rename", "after-writer"):
            with self.subTest(failure=failure):
                def replace(*arguments, **settings):
                    if failure == "after-rename": original_replace(*arguments, **settings)
                    raise OSError("actual rename ACK lost")
                def writer(*arguments, **settings):
                    original_writer(*arguments, **settings)
                    raise OSError("actual writer return ACK lost")
                fault = (patch.object(N, "atomic_save_tensors_bounded", writer) if failure == "after-writer"
                    else patch.object(B.os, "replace", replace))
                with fault, self.assertRaisesRegex(OSError, "ACK lost"): self.capture()
                self.assertFalse(self.leases[-1].path.exists())
                self.assertFalse(list(self.leases[-1].path.parent.glob("*.tmp")))
                self.assertEqual(self.charged(), 0)

    def test_snapshot_constructor_return_failure_does_not_lose_issued_cleanup_owner(self):
        class RefusingSnapshot(N.BoundedPackedRollback):
            def __init__(self, *arguments, **settings):
                super().__init__(*arguments, **settings)
                raise OSError("actual snapshot constructor return failure")
        with self.assertRaisesRegex(OSError, "constructor return"):
            RefusingSnapshot.capture((self.owner,), directory=self.root / "private", allocate_spill=self.allocate)
        self.assertEqual(self.charged(), 0); self.assertFalse(self.leases[-1].path.exists())

    def test_unlink_and_quota_release_errors_remain_retryable(self):
        snapshot = self.capture()
        original = os.unlink
        def refuse(name, *arguments, **settings):
            if Path(name).name == snapshot.path.name: raise OSError("actual rollback unlink refused")
            return original(name, *arguments, **settings)
        with patch.object(B.os, "unlink", refuse), self.assertRaises(ValueError): snapshot.close()
        self.assertTrue(snapshot.path.exists()); self.assertGreater(self.charged(), 0)
        self.leases[-1].fail_release = True
        with self.assertRaisesRegex(OSError, "release ACK") as raised: snapshot.close()
        self.assertIs(raised.exception.retirement_owner, snapshot._file_retirement)
        self.assertFalse(hasattr(raised.exception.retirement_owner, "restore"))
        snapshot.close(); self.assertEqual(self.charged(), 0)

    def test_original_descriptor_close_lost_ack_never_closes_reused_foreign_fd(self):
        snapshot = self.capture(placed=False)
        publication = snapshot._file_retirement.publication
        original_close, held = os.close, publication.fd
        unrelated = self.root / "unrelated-file"; unrelated.write_bytes(b"foreign descriptor")
        reused = []
        def close(descriptor):
            original_close(descriptor)
            if descriptor == held and not reused:
                fresh = os.open(unrelated, os.O_RDONLY)
                if fresh != held:
                    os.dup2(fresh, held); original_close(fresh)
                reused.append(held)
                raise OSError("actual original descriptor close ACK lost")
        with patch.object(B.os, "close", close), self.assertRaisesRegex(OSError, "close ACK"):
            snapshot.close()
        try:
            self.assertEqual(os.read(reused[0], 64), b"foreign descriptor")
            snapshot.close()
            os.fstat(reused[0])
        finally: original_close(reused[0])

    def test_private_directory_rmdir_return_ack_loss_resolves_held_directory(self):
        snapshot = self.capture(placed=False)
        original = os.rmdir
        fired = []
        def rmdir(path, *arguments, **settings):
            result = original(path, *arguments, **settings)
            if Path(path) == snapshot.path.parent and not fired:
                fired.append(True)
                raise OSError("actual private rmdir ACK lost")
            return result
        with patch.object(B.os, "rmdir", rmdir), self.assertRaisesRegex(OSError, "rmdir ACK"):
            snapshot.close()
        snapshot.close(); self.assertFalse(snapshot.path.parent.exists())

    def test_reused_parent_or_original_descriptor_never_grants_foreign_access(self):
        for field in ("parent_fd", "fd"):
            with self.subTest(field=field):
                snapshot = self.capture()
                publication = snapshot._file_retirement.publication
                number = getattr(publication, field)
                if number is None: continue
                saved = os.dup(number)
                unrelated = self.root / (field + "-unrelated")
                if field == "parent_fd":
                    unrelated.mkdir(); foreign = os.open(unrelated, os.O_RDONLY | os.O_DIRECTORY)
                else:
                    unrelated.write_bytes(b"unrelated original descriptor")
                    foreign = os.open(unrelated, os.O_RDONLY)
                try:
                    os.dup2(foreign, number)
                    with self.assertRaises(ValueError): snapshot.restore()
                    with self.assertRaises(ValueError): snapshot.close()
                    os.fstat(number)
                    self.assertTrue(snapshot.path.exists()); self.assertGreater(self.charged(), 0)
                finally:
                    os.dup2(saved, number); os.close(saved); os.close(foreign)
                snapshot.close(); self.assertEqual(self.charged(), 0)

    def test_unlink_after_success_lost_ack_uses_original_inode_fate_on_retry(self):
        snapshot = self.capture()
        original = os.unlink
        fired = []
        def lost(name, *arguments, **settings):
            result = original(name, *arguments, **settings)
            if Path(name).name == snapshot.path.name and not fired:
                fired.append(True)
                raise InterruptedError("actual unlink-after-success Stop")
            return result
        with patch.object(B.os, "unlink", lost), self.assertRaisesRegex(InterruptedError, "after-success Stop"):
            snapshot.close()
        self.assertFalse(snapshot.path.exists()); self.assertGreater(self.charged(), 0)
        snapshot.close(); self.assertEqual(self.charged(), 0)

    def test_original_buffered_writer_close_return_ack_loss_has_no_fd_or_file_leak(self):
        original = os.fdopen
        class LostClose:
            def __init__(self, handle): self.handle, self.fired = handle, False
            def __getattr__(self, name): return getattr(self.handle, name)
            def __enter__(self): return self
            def __exit__(self, *_cause): self.close()
            def close(self):
                self.handle.close()
                if not self.fired:
                    self.fired = True
                    raise OSError("actual buffered close ACK lost")
        def fdopen(*arguments, **settings): return LostClose(original(*arguments, **settings))
        with patch.object(B.os, "fdopen", fdopen), self.assertRaisesRegex(OSError, "buffered close ACK"):
            self.capture()
        self.assertFalse(self.leases[-1].path.exists())
        self.assertFalse(list(self.leases[-1].path.parent.glob("*.tmp")))
        self.assertEqual(self.charged(), 0)

    def test_existing_foreign_target_is_not_replaced_and_keeps_real_cleanup_custody(self):
        original = N.atomic_save_tensors_bounded
        def writer(*arguments, **settings):
            target = Path(arguments[0])
            def install(*_chunk):
                if not target.exists(): target.write_bytes(b"foreign target before atomic publication")
            settings["on_chunk"] = install
            return original(*arguments, **settings)
        with patch.object(N, "atomic_save_tensors_bounded", writer), self.assertRaises(ValueError) as raised:
            self.capture()
        retirement = raised.exception.retirement_owner
        publication = retirement.publication
        self.assertFalse(publication.publish_attempted)
        self.assertEqual(publication.path.read_bytes(), b"foreign target before atomic publication")
        self.assertTrue(publication.temporary.exists()); self.assertGreater(self.charged(), 0)
        publication.path.unlink()  # Fixture removes only its synthetic foreign file.
        retirement.close(); self.assertFalse(publication.temporary.exists()); self.assertEqual(self.charged(), 0)

    def test_replaced_temporary_never_acquires_create_fd_cleanup_authority(self):
        original = N.atomic_save_tensors_bounded
        held_original = self.root / "held-original-temporary"
        def writer(*arguments, **settings):
            publication = settings["_publication"]
            fired = []
            def install(*_chunk):
                if not fired:
                    fired.append(True)
                    publication.temporary.rename(held_original)
                    publication.temporary.write_bytes(b"foreign temporary replacement")
            settings["on_chunk"] = install
            return original(*arguments, **settings)
        with patch.object(N, "atomic_save_tensors_bounded", writer), self.assertRaises(ValueError) as raised:
            self.capture()
        retirement = raised.exception.retirement_owner
        publication = retirement.publication
        self.assertEqual(publication.temporary.read_bytes(), b"foreign temporary replacement")
        self.assertTrue(held_original.exists()); self.assertGreater(self.charged(), 0)
        publication.temporary.unlink(); held_original.rename(publication.temporary)
        retirement.close(); self.assertEqual(self.charged(), 0)

    def test_create_fd_dup_failure_keeps_original_receipt_until_real_cleanup(self):
        original = os.dup
        calls = []
        def dup(descriptor):
            calls.append(descriptor)
            if len(calls) == 2: raise OSError("actual create-FD dup refusal")
            return original(descriptor)
        with patch.object(B.os, "dup", dup), self.assertRaisesRegex(OSError, "create-FD dup"):
            self.capture()
        self.assertFalse(self.leases[-1].path.exists())
        self.assertFalse(list(self.leases[-1].path.parent.glob("*.tmp")))
        self.assertEqual(self.charged(), 0)

    def test_parent_swap_during_create_refuses_before_writing_payload(self):
        original = B.tempfile.mkstemp
        old = self.root / "original-selected-parent"
        unknown = self.root / "preserved-unknown-parent"
        def swapped(*arguments, **settings):
            parent = Path(settings["dir"])
            parent.rename(old); parent.mkdir()
            return original(*arguments, **settings)
        with patch.object(B.tempfile, "mkstemp", swapped), self.assertRaises(ValueError) as raised:
            self.capture()
        retirement = raised.exception.retirement_owner
        publication = retirement.publication
        self.assertEqual(publication.temporary.stat().st_size, 0)
        self.assertGreater(self.charged(), 0)
        temporary_name = publication.temporary.name
        publication.path.parent.rename(unknown); old.rename(publication.path.parent)
        (unknown / temporary_name).rename(publication.temporary)
        retirement.close(); self.assertEqual(self.charged(), 0)

    def test_windows_shared_proof_survives_rename_reads_and_transient_unlink_retry(self):
        with windows_sharing() as sharing:
            snapshot = self.capture()
            publication = snapshot._file_retirement.publication
            held = publication.fd
            self.assertTrue(publication.delete_shared_proof)
            self.assertIn(held, sharing.shared)
            expected = self.owner._packed_forward_weight.clone()
            self.owner._packed_forward_weight.fill_(0xAA)
            snapshot.restore()
            self.assertTrue(torch.equal(self.owner._packed_forward_weight, expected))
            sharing.fail_unlink = True
            with self.assertRaises(ValueError): snapshot.close()
            self.assertEqual(publication.fd, held)
            os.fstat(held)
            self.assertGreater(self.charged(), 0)
            snapshot.close()
            self.assertGreaterEqual(len(sharing.native_opens), 3)  # Retained proof + each verifier.
            self.assertFalse(snapshot.path.exists()); self.assertEqual(self.charged(), 0)

    def test_windows_failed_shared_proof_acquisition_keeps_actual_create_fd_for_cleanup(self):
        with windows_sharing() as sharing:
            sharing.refuse_proof_once = True
            with self.assertRaisesRegex(PermissionError, "proof-open refusal"): self.capture()
            self.assertFalse(self.leases[-1].path.exists())
            self.assertFalse(list(self.leases[-1].path.parent.glob("*.tmp")))
            self.assertEqual(self.charged(), 0)

    def test_begin_sql_commit_return_ack_loss_keeps_original_holder_retireable(self):
        original = self.ledger.begin_file_publication
        def lost(*arguments, **settings):
            original(*arguments, **settings)
            raise OSError("actual begin-publication commit ACK lost")
        with patch.object(self.ledger, "begin_file_publication", lost), self.assertRaisesRegex(OSError, "commit ACK"):
            self.capture()
        self.assertEqual(self.charged(), 0)
        with self.ledger._transaction() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM leases WHERE publication IS NOT NULL").fetchone()[0], 0)

    def test_publication_alias_parent_and_file_checks_propagate_stop(self):
        snapshot = self.capture()
        with self.ledger._transaction() as db:
            raw = db.execute("SELECT publication FROM leases WHERE token=?", (self.leases[-1].actual.token,)).fetchone()[0]
        binding = self.ledger._publication_data(raw)
        with patch.object(Path, "lstat", side_effect=InterruptedError("actual custody lstat Stop")):
            for operation in (lambda: self.ledger._alias_state(snapshot.path, "0:0"),
                    lambda: self.ledger._publication_parent_current(binding),
                    lambda: self.ledger._publication_file_current(binding, snapshot.path)):
                with self.assertRaisesRegex(InterruptedError, "lstat Stop"): operation()


if __name__ == "__main__": unittest.main()
