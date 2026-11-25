"""Actual packed projection logical-batch retries; no decoder/brain/corpus."""
from __future__ import annotations

from contextlib import ExitStack
import importlib
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "owned_ultra_native_rollback_fixture"
namespace = types.ModuleType(PACKAGE)
namespace.__path__ = [str(ROOT / "engine/omni_core")]
sys.modules[PACKAGE] = namespace
R = importlib.import_module(PACKAGE + ".ultra_native_rollback")
C = importlib.import_module(PACKAGE + ".ultra_native_checkpoint")
U = importlib.import_module(PACKAGE + ".ultra_torch")
K = importlib.import_module(PACKAGE + ".ultra_connections")
T = importlib.import_module(PACKAGE + ".ultra_temporal")
O = importlib.import_module(PACKAGE + ".optimizers")
S = importlib.import_module(PACKAGE + ".ultra_state_store")
L = importlib.import_module(PACKAGE + ".shared_resource_ledger")


class Ledger:
    def __init__(self):
        self.serial, self.held = 0, {}
        self.callback = None
        self.fail_releases = set()

    def reserve(self, size, label):
        if self.callback:
            self.callback(size, label)
        self.serial += 1
        self.held[self.serial] = (size, label)
        return self.serial

    def release(self, token):
        if token in self.fail_releases:
            raise OSError("injected retained lease")
        if token not in self.held:
            raise AssertionError("rollback reservation released twice")
        del self.held[token]

    def hooks(self):
        return T.ResourceHooks(self.reserve, self.release)


class Spill:
    def __init__(self):
        self.path = None
        self.committed = self.released = False

    def bind_path(self, path):
        self.path = Path(path)

    def commit(self, *, path):
        if Path(path) != self.path or not self.path.is_file():
            raise AssertionError("spill did not commit its exact file")
        self.committed = True

    def release(self):
        if self.path is not None and self.path.exists():
            raise AssertionError("spill charge released before backing deletion")
        self.released = True


class UltraRollbackCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="omni-ultra-batch-rollback-")
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name).resolve()
        self.ledger = Ledger()
        matrix = K.UltraConnectionMatrix.from_values(2, 2, [1, -1, 0, 1], [26, 19, 1, 7], [3, 0, 2, 8])
        matrix = matrix.with_parallel_contact(0, 1, sign=-1, strength=23)
        bias = K.UltraConnectionMatrix.from_values(1, 2, [1, -1], [4, 20])
        self.first = U.UltraTorchMatrixOwner("batch:first", matrix, bias=bias, resources=self.ledger.hooks(), learning_rate=0.5)
        self.second = U.UltraTorchMatrixOwner("batch:second", matrix, resources=self.ledger.hooks(), learning_rate=0.25)
        self.addCleanup(self.first.close)
        self.addCleanup(self.second.close)
        self.first._eligibility[1] = 37
        self.first._row_stability[1] = 5
        self.first._pending_stability_events = 7
        self.first.configure_packed_stability(enabled=True, strength=0.025)
        self.root = nn.Module()
        self.root.first = U.UltraPackedLinear(self.first)
        self.root.alias = self.root.first
        self.root.lookup = U.UltraPackedEmbedding(self.first)
        self.root.second = U.UltraPackedLinear(self.second)
        self.root.__dict__[R.REGISTRY_ATTRIBUTE] = (self.first, self.second)
        for view in (self.root.first, self.root.lookup):
            view.__dict__[R.REGISTRY_ATTRIBUTE] = (self.first,)

    def state(self):
        return self.first.get_extra_state(), self.second.get_extra_state()

    def change(self):
        self.first.learn_from_gradient(torch.tensor([[0.5, -0.75]]), torch.tensor([[1.0, -1.0]]), use_bias=True)
        self.second.learn_from_gradient(torch.tensor([[1.0, -0.5]]), torch.tensor([[-1.0, 1.0]]))

    def capture(self, **kwargs):
        result = O.PackedMutationSnapshot.capture((self.root,), **kwargs)
        self.addCleanup(result.close)
        return result

    def disk(self, **kwargs):
        calls = []
        def deny_first(size):
            calls.append(size)
            if len(calls) == 1:
                raise MemoryError("deny complete RAM snapshot")
        result = self.capture(reserve=deny_first, disk_directory=self.directory / "rollback",
            disk_reserve=lambda _size, _label: None, disk_chunk_bytes=16, **kwargs)
        return result, calls

    def test_actual_dispatch_captures_all_state_once_per_owner_and_supports_repeated_retries(self):
        before, reserved = self.state(), []
        snapshot = self.capture(reserve=lambda size: reserved.append(size))
        self.assertIsInstance(snapshot, R.UltraNativeMutationSnapshot)
        self.assertEqual(snapshot.storage_mode, "reserved-cpu-packed-bytes")
        self.assertEqual(reserved, [snapshot.byte_count])
        self.assertEqual(len(snapshot._state["owners"]), 2)
        self.assertEqual(snapshot._state["owners"][0]["paths"],
                         ("roots.0.first.owner", "roots.0.alias.owner", "roots.0.lookup.owner"))
        epochs = self.first._epoch, self.second._epoch
        for _attempt in range(3):
            self.change()
            self.assertNotEqual(self.state(), before)
            snapshot.restore()
            self.assertEqual(self.state(), before)
        self.assertEqual((self.first._epoch, self.second._epoch), (epochs[0] + 3, epochs[1] + 3))
        self.assertIs(self.root.first, self.root.alias)
        self.assertIs(self.root.lookup.owner, self.first)
        self.assertFalse(snapshot._state["owners"][0]["state"]["matrix"]["parallel"]["endpoints"] == b"")

    def test_multiple_overlapping_roots_preserve_aliases_but_bill_each_authority_once(self):
        snapshot = O.PackedMutationSnapshot.capture((self.root, self.root.first), reserve=lambda _size: None)
        self.addCleanup(snapshot.close)
        self.assertEqual(len(snapshot._state["owners"]), 2)
        self.assertEqual(snapshot._state["owners"][0]["paths"][-1], "roots.1.owner")
        before = self.state()
        self.change()
        snapshot.restore()
        self.assertEqual(self.state(), before)

    def test_logical_batch_lifetime_retains_one_snapshot_until_all_retries_finish(self):
        snapshots = []
        @O.packed_snapshot_lifetime
        def logical_batch():
            snapshot = self.capture(reserve=lambda _size: None)
            snapshots.append(snapshot)
            for _ in range(2):
                self.change()
                snapshot.restore()
                self.assertFalse(snapshot._closed)
            self.assertEqual(O._BATCH_SNAPSHOTS.get(), snapshots)
        logical_batch()
        self.assertTrue(snapshots[0]._closed)
        self.assertIsNone(O._BATCH_SNAPSHOTS.get())
        with self.assertRaisesRegex(RuntimeError, "closed"):
            snapshots[0].restore()

    def test_mixed_legacy_float_and_persistent_auxiliary_state_rejected_before_admission_or_work(self):
        legacy = nn.Module()
        legacy.authoritative_packed_tensors = lambda: ()
        for other in (nn.Linear(2, 2), legacy):
            self.root.extra = other
            calls = []
            with self.assertRaises(R.UltraNativeRollbackError):
                self.capture(reserve=lambda size: calls.append(size))
            self.assertFalse(calls)
            del self.root.extra
        for dtype in (torch.uint8, torch.float32, torch.int64):
            self.root.register_buffer("extra", torch.ones(2, dtype=dtype))
            calls = []
            with self.assertRaisesRegex(R.UltraNativeRollbackError, "auxiliary"):
                self.capture(reserve=lambda size: calls.append(size), include_all_uint8=True)
            self.assertFalse(calls)
            del self.root.extra

    def test_ordinary_legacy_snapshot_path_is_unchanged_and_does_not_import_dispatch(self):
        native = importlib.import_module(PACKAGE + ".model")
        source = native.PackedAdaptiveBitLinear(2, 2)
        before = source._packed_forward_weight.clone()
        calls = []
        with patch.object(R.UltraNativeMutationSnapshot, "capture", side_effect=AssertionError("legacy dispatched Ultra")):
            snapshot = O.PackedMutationSnapshot.capture((source,), reserve=lambda size: calls.append(size))
        self.addCleanup(snapshot.close)
        self.assertIs(type(snapshot), O.PackedMutationSnapshot)
        self.assertEqual(calls, [snapshot.byte_count])
        source.fill_ternary_(1)
        snapshot.restore()
        self.assertTrue(torch.equal(source._packed_forward_weight, before))

    def test_full_ram_denial_does_not_copy_state_or_create_files_without_real_disk_authority(self):
        before = self.state()
        with patch.object(self.first, "get_extra_state", side_effect=AssertionError("unadmitted copy")):
            with self.assertRaisesRegex(MemoryError, "RAM denied"):
                self.capture(reserve=lambda _size: (_ for _ in ()).throw(MemoryError("RAM denied")),
                             disk_directory=self.directory / "not-authorized")
        self.assertEqual(self.state(), before)
        self.assertFalse((self.directory / "not-authorized").exists())

    def test_real_disk_fallback_streams_compact_arrays_without_full_state_copy_and_retries(self):
        before = self.state()
        with ExitStack() as patches:
            for owner in (self.first, self.second):
                patches.enter_context(patch.object(owner, "get_extra_state", side_effect=AssertionError("full RAM copy after denial")))
            snapshot, calls = self.disk()
        self.assertGreaterEqual(len(calls), 2)
        self.assertEqual(snapshot.storage_mode, "private-disk-packed-snapshot")
        self.assertEqual(snapshot.snapshot_backend, "ultra-packed26-state-store")
        self.assertIs(type(snapshot.state_store), S.UltraStateStore)
        path = snapshot.state_store.root
        self.assertTrue((path / "CURRENT").is_file())
        for _attempt in range(2):
            self.change()
            snapshot.restore()
            self.assertEqual(self.state(), before)
        snapshot.close()
        self.assertFalse(path.exists())

    def test_disk_streaming_fence_blocks_same_thread_mutation_in_callbacks(self):
        calls, attempted = 0, []
        def ram(_size):
            nonlocal calls
            calls += 1
            if calls == 1: raise MemoryError("choose disk")
        original = S.ByteSource._chunks
        def inspect(source, chunk_bytes):
            if not attempted:
                attempted.append(True)
                with self.assertRaisesRegex(RuntimeError, "reenter"):
                    self.first.configure_packed_stability(enabled=False, strength=0)
            yield from original(source, chunk_bytes)
        before = self.state()
        with patch.object(S.ByteSource, "_chunks", inspect):
            snapshot = self.capture(reserve=ram, disk_directory=self.directory / "fenced",
                disk_reserve=lambda _size, _label: None, disk_chunk_bytes=16)
        self.assertTrue(attempted)
        self.assertEqual(self.state(), before)
        snapshot.close()

    def test_actual_per_file_spill_leases_follow_files_and_release_after_ephemeral_cleanup(self):
        calls, spills = 0, []
        ledger = L.SharedResourceLedger(self.directory / "real-spill-ledger.sqlite3")
        ledger.register_owner("ultra-rollback-fixture", 4 * 1024 * 1024)
        def ram(_size):
            nonlocal calls
            calls += 1
            if calls == 1: raise MemoryError("choose disk")
        def reserve_disk(size, _label):
            value = ledger.reserve("ultra-rollback-fixture", "spill", size)
            spills.append(value)
            return value
        snapshot = self.capture(reserve=ram, disk_directory=self.directory / "leased",
                                disk_reserve=reserve_disk, disk_chunk_bytes=16)
        self.assertTrue(spills)
        self.assertTrue(all(value.allocated and value._path.is_file() for value in spills))
        self.assertGreater(ledger.status()["physicalSpillUsageBytes"], 0)
        snapshot.close()
        status = ledger.status()
        self.assertEqual(status["physicalSpillUsageBytes"], 0)
        self.assertEqual(status["pendingSpillBytes"], 0)

    def test_single_file_drive_grant_is_released_and_never_rebound_or_redirected(self):
        placed = Spill()
        placed.path = self.directory / "drive-picked.packed-rollback"
        calls = 0
        def ram(_size):
            nonlocal calls
            calls += 1
            if calls == 1: raise MemoryError("choose disk")
        with self.assertRaisesRegex(R.UltraNativeRollbackError, "single-file"):
            self.capture(reserve=ram, disk_directory=self.directory / "must-not-write",
                disk_reserve=lambda _size, _label: None, disk_allocate=lambda *_args: placed)
        self.assertTrue(placed.released)
        self.assertFalse((self.directory / "must-not-write").exists())

    def test_capture_and_restore_refuse_active_deferred_work_and_preserve_new_resource_callback_work(self):
        self.first.__dict__["_ultra_native_deferred_step"] = object()
        try:
            with self.assertRaisesRegex(C.UltraNativeCheckpointError, "deferred"):
                self.capture()
        finally:
            self.first.__dict__.pop("_ultra_native_deferred_step")
        snapshot = self.capture()
        changed = False
        def mutate(_size, label):
            nonlocal changed
            if not changed and label == "Ultra Torch packed authority and integer eligibility":
                changed = True
                self.first.drain_packed_stability_events()
        self.ledger.callback = mutate
        try:
            with self.assertRaisesRegex(C.UltraNativeCheckpointError, "changed"):
                snapshot.restore()
        finally:
            self.ledger.callback = None
        self.assertEqual(self.first._pending_stability_events, 0)

    def test_cleanup_failure_after_restore_retains_committed_flag_and_old_payload_for_retry(self):
        snapshot = self.capture()
        original = self.state()
        self.change()
        old_token = self.first._resident_lease.token
        self.ledger.fail_releases.add(old_token)
        try:
            with self.assertRaises(C.UltraNativeCheckpointCleanupError) as caught:
                snapshot.restore()
            self.assertTrue(caught.exception.committed)
            self.assertIs(caught.exception.retirement_owner, snapshot)
            self.assertEqual(self.state(), original)
            with self.assertRaises(C.UltraNativeCheckpointCleanupError) as again:
                snapshot.retry_cleanup()
            self.assertTrue(again.exception.committed)
        finally:
            self.ledger.fail_releases.clear()
        snapshot.retry_cleanup()
        snapshot.restore()
        self.assertEqual(self.state(), original)

    def test_disk_cleanup_preserves_unowned_file_and_is_explicitly_retryable(self):
        snapshot, _calls = self.disk()
        path = snapshot.state_store.root
        user_file = path / "user-kept.txt"
        user_file.write_text("preserve me")
        with self.assertRaises(C.UltraNativeCheckpointCleanupError) as caught:
            snapshot.close()
        self.assertIs(caught.exception.retirement_owner, snapshot)
        self.assertEqual(user_file.read_text(), "preserve me")
        user_file.unlink()
        snapshot.close()
        self.assertFalse(path.exists())

    def test_disk_restore_cleanup_failure_keeps_outer_snapshot_and_owned_admission_reachable(self):
        calls = 0
        def ram(size):
            nonlocal calls
            calls += 1
            if calls == 1: raise MemoryError("choose disk")
            return self.ledger.hooks().acquire(size, "caller-owned rollback admission")
        snapshot = self.capture(reserve=ram, disk_directory=self.directory / "retryable-outer",
            disk_reserve=lambda _size, _label: None, disk_chunk_bytes=16)
        path, before = snapshot.state_store.root, self.state()
        self.change()
        old_token = self.first._resident_lease.token
        self.ledger.fail_releases.add(old_token)
        try:
            with self.assertRaises(C.UltraNativeCheckpointCleanupError) as failed:
                snapshot.restore()
            self.assertIs(failed.exception.retirement_owner, snapshot)
            self.assertTrue(failed.exception.committed)
            self.assertEqual(self.state(), before)
            with self.assertRaises(C.UltraNativeCheckpointCleanupError) as again:
                snapshot.close()
            self.assertIs(again.exception.retirement_owner, snapshot)
            self.assertTrue(path.exists())
        finally:
            self.ledger.fail_releases.clear()
        snapshot.close()
        self.assertFalse(path.exists())
        self.assertEqual(len(self.ledger.held), 2)


if __name__ == "__main__":
    unittest.main()
