"""Actual tiny owner3 save/retry contracts; not whole-brain lifecycle proof."""
from __future__ import annotations

import gc
import importlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn

from test_ultra_native_checkpoint import Ledger, C, U, K, S, T, PACKAGE

P = importlib.import_module(PACKAGE + ".ultra_paged_connections")
V = importlib.import_module(PACKAGE + ".ultra_paged_activity")
R = importlib.import_module(PACKAGE + ".ultra_native_rollback")


class PagedNativeCheckpointCases(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.temp = tempfile.TemporaryDirectory(prefix="omni-ultra-paged-checkpoint-")
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name).resolve()
        self.ledger = Ledger()
        self.pool = P.UltraPagePool(self.directory / "pages", "brain:page-checkpoint",
            page_bytes=32, cache_bytes=128, batch_pages=8, resources=self.ledger.hooks())
        self.owners = []
        self.root = nn.Module()
        for name in ("first", "second"):
            matrix = P.UltraPagedConnectionMatrix.from_values(self.pool, 2, 3,
                [1, -1, 0, 1, 1, -1], [2, 3, 4, 5, 6, 7])
            appended = matrix.with_parallel_contacts((K.UltraContact(1, 2, -1, 4), K.UltraContact(1, 2, 1, 3)))
            matrix.close()
            matrix = appended.without_parallel_contact(0)
            appended.close()
            bias = P.UltraPagedConnectionMatrix.from_values(self.pool, 1, 2, [1, -1], [2, 3])
            owner = U.UltraTorchMatrixOwner("projection:" + name, matrix, bias=bias, scale=0.25,
                learning_rate=0.02, resources=self.ledger.hooks(), paged_state_pool=self.pool)
            matrix.close(); bias.close()
            self.owners.append(owner)
            setattr(self.root, name, U.UltraPackedLinear(owner))
        self.root.alias = self.root.first
        self.root.__dict__[C.REGISTRY_ATTRIBUTE] = tuple(self.owners)
        self.store = S.UltraStateStore(self.directory / "checkpoint", "brain:page-checkpoint",
            chunk_bytes=32, metadata_budget_bytes=128 * 1024, payload_budget_bytes=1024 * 1024)
        self.checkpoint = C.UltraNativeCheckpoint(self.root, self.store, resources=self.ledger.hooks())
        self.snapshots = []
        self.addCleanup(self.cleanup)

    def cleanup(self):
        self.ledger.reserve_callback = self.ledger.release_callback = None
        self.ledger.fail_label = None
        self.ledger.fail_releases.clear()
        for snapshot in self.snapshots: snapshot.close()
        self.checkpoint.close()
        for owner in self.owners: owner.close()
        gc.collect()
        self.pool.retry_cleanup()
        self.pool.close()
        self.store.close()
        self.assertEqual(self.ledger.held, {})

    def states(self):
        return tuple((owner.matrix.identity(), owner.bias_matrix.identity(),
            tuple(owner._eligibility.values(0, len(owner._eligibility))),
            tuple(owner._bias_eligibility.values(0, len(owner._bias_eligibility))),
            tuple(owner._row_stability.values(0, len(owner._row_stability))),
            tuple(owner._bias_row_stability.values(0, len(owner._bias_row_stability))),
            dict(owner._credit_binding), owner.scale, owner.learning_rate,
            owner._packed_stability_strength, owner._pending_stability_events, owner.revision)
            for owner in self.owners)

    def alter(self):
        for owner in self.owners:
            owner.learn_from_gradient(torch.tensor([[0.25, -0.5, 0.75]]),
                torch.tensor([[1.0, -1.0]]), use_bias=True)

    def test_safe_roundtrip_is_lazy_same_pool_and_preserves_alias_and_permanent_slots(self):
        before, ids = self.states(), tuple(id(owner) for owner in self.owners)
        saved = self.checkpoint.save(0)
        self.alter()
        self.assertNotEqual(self.states(), before)
        materialize = S.VerifiedBlob.materialize
        def page_only(blob, **kwargs):
            self.assertLessEqual(blob.size, self.pool.page_bytes)
            return materialize(blob, **kwargs)
        with patch.object(C, "_materialize", side_effect=AssertionError("paged full materialization forbidden")), \
                patch.object(S.VerifiedBlob, "materialize", page_only), \
                patch.object(U, "_read_credits", side_effect=AssertionError("resident credit allocation forbidden")):
            receipt = self.checkpoint.restore(saved["pointer"])
        self.assertEqual(self.states(), before)
        self.assertEqual(tuple(id(owner) for owner in self.owners), ids)
        self.assertIs(self.root.first, self.root.alias)
        self.assertFalse(receipt["fullBrainCheckpoint"])
        for owner in self.owners:
            self.assertIs(owner.paged_state_pool, self.pool)
            self.assertEqual(owner.matrix.parallel.slots, 2)
            self.assertEqual(owner.matrix.parallel.slot(1), 1)
            self.assertEqual(len(owner._eligibility), 8)
            self.assertIs(type(owner._eligibility), V.UltraPagedVector)

    def test_restore_materialization_admission_excludes_paged_payload(self):
        self.checkpoint.save(0)
        start = len(self.ledger.calls)
        self.checkpoint.restore()
        amount = next(amount for amount, label in self.ledger.calls[start:]
            if label == "Ultra complete projection restore materialization and candidates")
        self.assertEqual(amount, 4 * self.store.chunk_bytes + len(self.owners) * 16384)

    def test_bad_later_binding_range_version_or_storage_never_publishes_any_owner(self):
        self.checkpoint.save(0)
        pointer = self.store.current_pointer()
        changes = (
            lambda state: state["eligibility_binding"].update(topology_sha256="0" * 64),
            lambda state: state["eligibility"].update(length=7),
            lambda state: state["storage"].update(owner_scope="brain:foreign"),
            lambda state: state.update(version=2),
            lambda state: state["row_stability"].update(value_range=[0, 255]),
        )
        for index, change in enumerate(changes, 1):
            value = self.store.load(pointer, lazy=False)
            value["revision"] = index
            change(value["owners"][1]["state"])
            saved = self.store.save(value, index)
            before = self.states()
            with self.subTest(index=index), self.assertRaises(ValueError): self.checkpoint.restore(saved)
            self.assertEqual(self.states(), before)
            self.assertEqual(self.checkpoint.inventory()["pendingRetirements"], 0)

    def test_all_owners_are_fenced_before_snapshot_pin_admission_callbacks(self):
        rejected = []
        def probe(_amount, label):
            if "generation reader pin" not in label: return
            for owner in self.owners:
                try: owner.configure_packed_stability(enabled=True, strength=0.1)
                except RuntimeError: rejected.append(owner.owner_id)
                else: raise AssertionError("snapshot callback mutated another canonical owner")
        self.ledger.reserve_callback = probe
        self.checkpoint.save(0)
        self.ledger.reserve_callback = None
        self.assertEqual(set(rejected), {owner.owner_id for owner in self.owners})

    def test_candidate_admission_failure_and_cas_race_preserve_current_source(self):
        self.checkpoint.save(0)
        self.alter()
        before = self.states()
        self.ledger.fail_label = "packed authority and integer eligibility"
        with self.assertRaises(MemoryError): self.checkpoint.restore()
        self.ledger.fail_label = None
        self.assertEqual(self.states(), before)
        changed = False
        def race(_amount, label):
            nonlocal changed
            if not changed and "complete projection restore" in label:
                changed = True
                self.owners[0].configure_packed_stability(enabled=True, strength=2.0)
        self.ledger.reserve_callback = race
        with self.assertRaisesRegex(C.UltraNativeCheckpointError, "changed"):
            self.checkpoint.restore()
        self.ledger.reserve_callback = None
        self.assertEqual(self.owners[0]._packed_stability_strength, 8.0)
        self.assertEqual(self.states()[1], before[1])

    def test_memory_batch_snapshot_restores_paged_state_repeatedly(self):
        before = self.states()
        snapshot = R.UltraNativeMutationSnapshot.capture((self.root,))
        self.snapshots.append(snapshot)
        for _ in range(2):
            self.alter()
            snapshot.restore()
            self.assertEqual(self.states(), before)

    def test_partial_capture_failure_releases_snapshot_pins_even_with_traceback_retained(self):
        module = importlib.import_module(PACKAGE + ".ultra_torch_paged_state")
        original, calls = module.snapshot, []
        count = self.pool.pinned_readers
        def fail_later(owner, **kwargs):
            calls.append(owner.owner_id)
            if len(calls) == 2: raise OSError("fixture later owner capture failure")
            return original(owner, **kwargs)
        tracebacks = []
        with patch.object(module, "snapshot", fail_later):
            try: self.checkpoint.save(0)
            except OSError as error: tracebacks.append(error.__traceback__)
            else: self.fail("later owner snapshot did not fail")
        self.assertIsNotNone(tracebacks[-1])
        self.assertEqual(self.pool.pinned_readers, count)
        self.assertIsNone(self.store.current_pointer())
        calls.clear()
        with patch.object(module, "snapshot", fail_later):
            try: R.UltraNativeMutationSnapshot.capture((self.root,))
            except OSError as error: tracebacks.append(error.__traceback__)
            else: self.fail("later owner batch snapshot did not fail")
        self.assertIsNotNone(tracebacks[-1])
        self.assertEqual(self.pool.pinned_readers, count)

    def test_post_save_pin_retirement_is_committed_retryable_and_does_not_save_twice(self):
        count = self.pool.pinned_readers
        def fail_one(token):
            if "generation reader pin" in self.ledger.held[token][1]:
                self.ledger.fail_releases.add(token)
                self.ledger.release_callback = None
        self.ledger.release_callback = fail_one
        with self.assertRaises(C.UltraNativeCheckpointCleanupError) as raised:
            self.checkpoint.save(0)
        error = raised.exception
        self.assertTrue(error.committed)
        self.assertIs(error.retirement_owner, self.checkpoint)
        pointer = self.store.current_pointer()
        self.assertEqual(pointer.revision, 0)
        self.assertGreater(self.pool.pinned_readers, count)
        self.ledger.fail_releases.clear()
        self.checkpoint.retry_cleanup()
        self.assertEqual(self.pool.pinned_readers, count)
        self.assertEqual(self.pool.pending_retirements, 0)
        self.assertEqual(self.store.current_pointer(), pointer)

    def test_mixed_explicit_resident_and_paged_owners_restore_atomically(self):
        matrix = K.UltraConnectionMatrix.from_values(1, 2, [1, -1], [7, 8])
        resident = U.UltraTorchMatrixOwner("projection:resident", matrix, resources=self.ledger.hooks())
        self.addCleanup(resident.close)
        self.root.resident = U.UltraPackedLinear(resident)
        self.root.__dict__[C.REGISTRY_ATTRIBUTE] = (*self.owners, resident)
        before, resident_before = self.states(), resident.get_extra_state()
        self.checkpoint.save(0)
        self.alter()
        resident.learn_from_gradient(torch.tensor([[1.0, -1.0]]), torch.tensor([[1.0]]))
        self.checkpoint.restore()
        self.assertEqual(self.states(), before)
        self.assertEqual(resident.get_extra_state(), resident_before)

    def test_failed_candidate_initialization_retains_its_unopened_cleanup_owner(self):
        self.checkpoint.save(0)
        before = self.states()
        armed = False
        def fail_pin(_amount, label):
            nonlocal armed
            if not armed and "generation reader pin" in label:
                armed = True
                self.ledger.fail_label = "generation reader pin"
                token = max(token for token, (_size, purpose) in self.ledger.held.items()
                    if purpose == "Ultra Torch packed authority and integer eligibility")
                self.ledger.fail_releases.add(token)
        self.ledger.reserve_callback = fail_pin
        with self.assertRaises(C.UltraNativeCheckpointCleanupError) as raised:
            self.checkpoint.restore()
        self.ledger.reserve_callback = None
        self.ledger.fail_label = None
        self.assertFalse(raised.exception.committed)
        self.assertIs(raised.exception.retirement_owner, self.checkpoint)
        self.assertEqual(self.states(), before)
        self.ledger.fail_releases.clear()
        self.checkpoint.retry_cleanup()
        self.assertEqual(self.checkpoint.inventory()["pendingRetirements"], 0)
        self.assertEqual(self.states(), before)

    def test_disk_batch_snapshot_streams_paged_leaves_and_restores_without_dense_copy(self):
        before = self.states()
        calls = []
        def reserve(amount):
            calls.append(amount)
            if len(calls) == 1: raise MemoryError("fixture RAM snapshot refusal")
        snapshot = R.UltraNativeMutationSnapshot.capture((self.root,), reserve=reserve,
            disk_directory=self.directory, disk_reserve=lambda *_: None, disk_chunk_bytes=32)
        self.snapshots.append(snapshot)
        self.assertEqual(snapshot.storage_mode, "private-disk-packed-snapshot")
        self.alter()
        with patch.object(C, "_materialize", side_effect=AssertionError("paged full materialization forbidden")):
            snapshot.restore()
        self.assertEqual(self.states(), before)

    def test_batch_rollback_rejects_nonprojection_learned_registry_before_admission(self):
        self.root.__dict__["_ultra_native_recurrence_registry"] = (object(),)
        calls = len(self.ledger.calls)
        with self.assertRaisesRegex(R.UltraNativeRollbackError, "recurrence"):
            R.UltraNativeMutationSnapshot.capture((self.root,))
        self.assertEqual(len(self.ledger.calls), calls)

    def test_hybrid_resident_activity_paged_contacts_cannot_save_an_unrestorable_checkpoint(self):
        hybrid = U.UltraTorchMatrixOwner("projection:hybrid", self.owners[0].matrix,
            resources=self.ledger.hooks())
        self.addCleanup(hybrid.close)
        self.root.hybrid = U.UltraPackedLinear(hybrid)
        self.root.__dict__[C.REGISTRY_ATTRIBUTE] = (*self.owners, hybrid)
        count = self.pool.pinned_readers
        with self.assertRaisesRegex(C.UltraNativeCheckpointError, "owner3"):
            self.checkpoint.save(0)
        self.assertIsNone(self.store.current_pointer())
        self.assertEqual(self.pool.pinned_readers, count)


if __name__ == "__main__": unittest.main()
