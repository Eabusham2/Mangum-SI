"""Actual tiny packed projection lifecycle; no decoder, brain or saved instance."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import importlib
from pathlib import Path
import sys
import tempfile
import threading
import types
import unittest
from unittest.mock import patch

import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "owned_ultra_native_checkpoint_fixture"
namespace = types.ModuleType(PACKAGE)
namespace.__path__ = [str(ROOT / "engine/omni_core")]
sys.modules[PACKAGE] = namespace
C = importlib.import_module(PACKAGE + ".ultra_native_checkpoint")
U = importlib.import_module(PACKAGE + ".ultra_torch")
K = importlib.import_module(PACKAGE + ".ultra_connections")
S = importlib.import_module(PACKAGE + ".ultra_state_store")
T = importlib.import_module(PACKAGE + ".ultra_temporal")


class Ledger:
    def __init__(self):
        self.serial, self.held, self.calls = 0, {}, []
        self.reserve_callback = self.release_callback = None
        self.fail_label = None
        self.fail_releases = set()

    def reserve(self, amount, label):
        self.calls.append((amount, label))
        if self.reserve_callback is not None:
            self.reserve_callback(amount, label)
        if self.fail_label is not None and self.fail_label in label:
            raise MemoryError("injected checkpoint admission failure")
        self.serial += 1
        self.held[self.serial] = (amount, label)
        return self.serial

    def release(self, token):
        if self.release_callback is not None:
            self.release_callback(token)
        if token in self.fail_releases:
            raise OSError("injected failure-atomic retirement")
        if token not in self.held:
            raise AssertionError("checkpoint reservation released twice")
        del self.held[token]

    def hooks(self):
        return T.ResourceHooks(self.reserve, self.release)


def owner(identity, values, *, ledger, bias=False):
    matrix = K.UltraConnectionMatrix.from_values(2, 2, values, [26, 4, 11, 7], [2, 3, 1, 8])
    matrix = matrix.with_parallel_contact(0, 1, sign=1, strength=19)
    companion = K.UltraConnectionMatrix.from_values(1, 2, [1, -1], [9, 21]) if bias else None
    result = U.UltraTorchMatrixOwner(identity, matrix, bias=companion, scale=0.25,
                                    learning_rate=0.5, resources=ledger.hooks())
    result.configure_packed_stability(enabled=True, strength=0.025)
    result._pending_stability_events = 3
    result._eligibility[0] = 117
    result._row_stability[1] = 8
    return result


class UltraNativeCheckpointCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="omni-ultra-projection-checkpoint-")
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name).resolve()
        self.ledger = Ledger()
        self.first = owner("projection:first", [1, -1, 0, 1], ledger=self.ledger, bias=True)
        self.second = owner("projection:second", [-1, 1, 1, 0], ledger=self.ledger)
        self.addCleanup(self.first.close)
        self.addCleanup(self.second.close)
        self.root = nn.Module()
        self.root.left = U.UltraPackedLinear(self.first).eval()
        self.root.alias = self.root.left
        self.root.embedding = U.UltraPackedEmbedding(self.first).eval()
        self.root.workspace = nn.Module()
        self.root.workspace.right = U.UltraPackedLinear(self.second).eval()
        self.root.__dict__[C.REGISTRY_ATTRIBUTE] = (self.second, self.first)
        self.store = S.UltraStateStore(self.directory / "store", "brain:projection-fixture",
            metadata_budget_bytes=128 * 1024, payload_budget_bytes=1024 * 1024, chunk_bytes=8)
        self.addCleanup(self.store.close)
        self.checkpoint = C.UltraNativeCheckpoint(self.root, self.store, resources=self.ledger.hooks())
        self.addCleanup(self.checkpoint.close)

    def states(self):
        return self.first.get_extra_state(), self.second.get_extra_state()

    def alter(self):
        self.first.learn_from_gradient(torch.tensor([[0.25, -0.5]]), torch.tensor([[1.0, -1.0]]), use_bias=True)
        self.second.learn_from_gradient(torch.tensor([[0.5, 0.75]]), torch.tensor([[-1.0, 1.0]]))

    def test_safe_round_trip_preserves_objects_aliases_controls_and_all_actual_packed_state(self):
        before, old_ids = self.states(), (id(self.first), id(self.second), id(self.root.left), id(self.root.alias))
        signatures = (self.first.generation_signature(), self.second.generation_signature())
        hooks = (self.first.resources, self.second.resources, self.first.executor, self.second.executor)
        with patch.object(torch, "load", side_effect=AssertionError("Torch loader forbidden")), \
             patch.object(torch, "save", side_effect=AssertionError("Torch serializer forbidden")), \
             patch.object(self.root, "state_dict", side_effect=AssertionError("state_dict forbidden")):
            saved = self.checkpoint.save(0)
            self.alter()
            self.assertNotEqual(self.states(), before)
            with patch.object(self.first.executor, "_run", side_effect=AssertionError("checkpoint executor forbidden")), \
                 patch.object(self.second.executor, "_run", side_effect=AssertionError("checkpoint executor forbidden")):
                result = self.checkpoint.restore(saved["pointer"])
        self.assertTrue(result["committed"])
        self.assertFalse(result["fullBrainCheckpoint"])
        self.assertEqual(self.states(), before)
        self.assertEqual(old_ids, (id(self.first), id(self.second), id(self.root.left), id(self.root.alias)))
        self.assertIs(self.root.left, self.root.alias)
        self.assertIs(self.root.embedding.owner, self.first)
        self.assertEqual(hooks, (self.first.resources, self.second.resources, self.first.executor, self.second.executor))
        self.assertNotEqual(signatures, (self.first.generation_signature(), self.second.generation_signature()))
        self.assertEqual(self.checkpoint.inventory()["pendingRetirements"], 0)
        state = self.store.load(lazy=False)
        first = state["owners"][0]
        self.assertEqual(first["paths"], ("left.owner", "alias.owner", "embedding.owner"))
        self.assertEqual([entry["path"] for entry in state["views"]],
                         ["left", "alias", "embedding", "workspace.right"])

    def test_lazy_blobs_materialize_only_after_complete_candidate_admission_and_in_bounded_chunks(self):
        self.checkpoint.save(0)
        original = S.VerifiedBlob.iter_chunks
        seen = []
        def bounded(blob):
            self.assertTrue(any("complete projection restore" in label for _amount, label in self.ledger.held.values()))
            for chunk in original(blob):
                self.assertLessEqual(len(chunk), 8)
                seen.append(len(chunk))
                yield chunk
        with patch.object(S.VerifiedBlob, "materialize", side_effect=AssertionError("unadmitted full materialize")), \
             patch.object(S.VerifiedBlob, "iter_chunks", bounded):
            self.checkpoint.restore()
        self.assertTrue(seen)

    def test_missing_extra_foreign_owner_and_alias_or_view_mismatches_never_publish(self):
        self.checkpoint.save(0)
        base = self.store.current_pointer()
        changes = (
            lambda value: value["owners"][0].__setitem__("ownerId", "foreign"),
            lambda value: value.__setitem__("owners", value["owners"][:-1]),
            lambda value: value.__setitem__("owners", value["owners"] + (value["owners"][0],)),
            lambda value: value["owners"][0].__setitem__("paths", ("different.owner",)),
            lambda value: value["views"][0]["configuration"].__setitem__("in_features", 9),
        )
        for index, change in enumerate(changes, 1):
            with self.subTest(index=index):
                source = self.store.load(base, lazy=False)
                change(source)
                source["revision"] = index
                pointer = self.store.save(source, index)
                before, held = self.states(), dict(self.ledger.held)
                with self.assertRaises(C.UltraNativeCheckpointError):
                    self.checkpoint.restore(pointer)
                self.assertEqual(self.states(), before)
                self.assertEqual(self.ledger.held, held)

    def test_malformed_later_owner_geometry_credit_or_version_validates_all_before_publish(self):
        self.checkpoint.save(0)
        base = self.store.current_pointer()
        changes = (
            lambda state: state["matrix"].__setitem__("shape", (1, 4)),
            lambda state: state.__setitem__("eligibility", b""),
            lambda state: state.__setitem__("row_stability", b"\x00\x10"),
            lambda state: state.__setitem__("version", True),
            lambda state: state.__setitem__("owner_id", "foreign"),
        )
        for index, change in enumerate(changes, 1):
            with self.subTest(index=index):
                value = self.store.load(base, lazy=False)
                value["revision"] = index
                change(value["owners"][1]["state"])
                pointer = self.store.save(value, index)
                before, held = self.states(), dict(self.ledger.held)
                with self.assertRaises(ValueError):
                    self.checkpoint.restore(pointer)
                self.assertEqual(self.states(), before)
                self.assertEqual(self.ledger.held, held)

    def test_live_missing_foreign_and_duplicate_registries_fail_closed(self):
        for registry in (None, (self.first,), (self.first, self.first), (self.first, "foreign")):
            with self.subTest(registry=registry):
                self.root.__dict__[C.REGISTRY_ATTRIBUTE] = registry
                held = dict(self.ledger.held)
                with self.assertRaises(C.UltraNativeCheckpointError):
                    self.checkpoint.save(0)
                self.assertEqual(self.ledger.held, held)

    def test_active_deferred_learning_is_rejected_at_capture_and_publication(self):
        self.first.__dict__["_ultra_native_deferred_step"] = object()
        try:
            with self.assertRaisesRegex(C.UltraNativeCheckpointError, "deferred"):
                self.checkpoint.save(0)
        finally:
            del self.first.__dict__["_ultra_native_deferred_step"]
        self.checkpoint.save(0)
        changed = False
        def activate(_size, label):
            nonlocal changed
            if not changed and "complete projection restore" in label:
                changed = True
                self.first.__dict__["_ultra_native_deferred_step"] = object()
        self.ledger.reserve_callback = activate
        before = self.states()
        try:
            with self.assertRaisesRegex(C.UltraNativeCheckpointError, "deferred"):
                self.checkpoint.restore()
        finally:
            self.ledger.reserve_callback = None
            self.first.__dict__.pop("_ultra_native_deferred_step", None)
        self.assertEqual(self.states(), before)

    def test_active_owner_mutation_phase_is_rejected_without_crossing_checkpoint(self):
        self.first.__dict__["_mutation_phase"] = True
        try:
            with self.assertRaisesRegex(C.UltraNativeCheckpointError, "mutation phase"):
                self.checkpoint.save(0)
        finally:
            self.first.__dict__["_mutation_phase"] = None
        self.assertIsNone(self.store.current_pointer())

    def test_complete_admission_counts_reused_blobs_for_each_candidate_consumer(self):
        self.checkpoint.save(0)
        pointer = self.store.current_pointer()
        loaded = self.store.load(pointer)
        unique = C._byte_inventory(loaded, self.store, pointer)
        logical = sum(C._logical_bytes(entry["state"]) for entry in loaded["owners"])
        self.assertGreater(logical, unique)
        start = len(self.ledger.calls)
        self.checkpoint.restore(pointer)
        amount = next(amount for amount, label in self.ledger.calls[start:]
                      if label == "Ultra complete projection restore materialization and candidates")
        self.assertEqual(amount, unique * 3 + logical * 2 + self.store.chunk_bytes * 4 + 2 * 16384)

    def test_resource_callback_learning_and_pending_event_drain_fail_cas_without_overwriting_new_work(self):
        self.checkpoint.save(0)
        for operation in (lambda: self.first.learn_from_gradient(torch.ones((1, 2)), torch.ones((1, 2))),
                          self.first.drain_packed_stability_events):
            changed, retained = False, None
            def mutate(_amount, label):
                nonlocal changed, retained
                if not changed and "complete projection restore" in label:
                    changed = True
                    operation()
                    retained = self.states()
            self.ledger.reserve_callback = mutate
            held = dict(self.ledger.held)
            try:
                with self.assertRaisesRegex(C.UltraNativeCheckpointError, "changed"):
                    self.checkpoint.restore()
            finally:
                self.ledger.reserve_callback = None
            self.assertEqual(self.states(), retained)
            self.assertEqual(self.ledger.held, held)

    def test_snapshot_admission_mutation_refuses_save_but_learning_after_capture_keeps_whole_old_snapshot(self):
        before = self.states()
        changed = False
        def mutate(_amount, label):
            nonlocal changed
            if not changed and "complete immutable projection" in label:
                changed = True
                self.alter()
        self.ledger.reserve_callback = mutate
        try:
            with self.assertRaisesRegex(C.UltraNativeCheckpointError, "changed"):
                self.checkpoint.save(0)
        finally:
            self.ledger.reserve_callback = None
        self.assertIsNone(self.store.current_pointer())
        retained = self.states()
        original = self.store.save
        def learn_after_capture(snapshot, revision):
            self.alter()
            return original(snapshot, revision)
        with patch.object(self.store, "save", learn_after_capture):
            self.checkpoint.save(0)
        saved = self.store.load(lazy=False)
        self.assertEqual(tuple(entry["state"] for entry in saved["owners"]), retained)
        self.assertNotEqual(self.states(), before)

    def test_failure_allocating_second_staged_owner_releases_all_candidates_and_keeps_sources(self):
        self.checkpoint.save(0)
        before, held = self.states(), dict(self.ledger.held)
        count = 0
        def fail_second(_amount, label):
            nonlocal count
            if label == "Ultra Torch packed authority and integer eligibility":
                count += 1
                if count == 2:
                    raise MemoryError("second candidate denied")
        self.ledger.reserve_callback = fail_second
        try:
            with self.assertRaisesRegex(MemoryError, "second candidate"):
                self.checkpoint.restore()
        finally:
            self.ledger.reserve_callback = None
        self.assertEqual(self.states(), before)
        self.assertEqual(self.ledger.held, held)

    def test_failed_old_owner_retirement_keeps_committed_restore_and_retryable_old_payload(self):
        self.checkpoint.save(0)
        saved = self.states()
        self.alter()
        old_token = self.first._resident_lease.token
        self.ledger.fail_releases.add(old_token)
        try:
            with self.assertRaises(C.UltraNativeCheckpointCleanupError) as caught:
                self.checkpoint.restore()
            self.assertTrue(caught.exception.committed)
            self.assertEqual(caught.exception.receipt["operation"], "restore")
            self.assertEqual(self.states(), saved)
            self.assertIn(old_token, self.ledger.held)
            self.assertGreater(self.checkpoint.inventory()["retainedCleanupReserveBytes"], 0)
            self.alter()
            retained = self.states()
            with self.assertRaises(C.UltraNativeCheckpointCleanupError) as retry:
                self.checkpoint.retry_cleanup()
            self.assertTrue(retry.exception.committed)
            self.assertEqual(self.states(), retained)
        finally:
            self.ledger.fail_releases.clear()
        self.assertGreater(self.checkpoint.retry_cleanup(), 0)
        self.assertNotIn(old_token, self.ledger.held)
        self.assertEqual(self.states(), retained)

    def test_uncommitted_candidate_cleanup_failure_retains_retryable_owner_and_original_error(self):
        self.checkpoint.save(0)
        before, held = self.states(), dict(self.ledger.held)
        changed = False
        def mutate_after_stage(_amount, label):
            nonlocal changed
            if not changed and label == "Ultra Torch packed authority and integer eligibility":
                changed = True
                self.first._pending_stability_events = 27
        self.ledger.reserve_callback = mutate_after_stage
        def fail_new_owner(token):
            amount, label = self.ledger.held[token]
            if token not in held and label == "Ultra Torch packed authority and integer eligibility":
                self.ledger.fail_releases.add(token)
        self.ledger.release_callback = fail_new_owner
        try:
            with self.assertRaises(C.UltraNativeCheckpointCleanupError) as caught:
                self.checkpoint.restore()
            self.assertFalse(caught.exception.committed)
            self.assertIsInstance(caught.exception.operation_error, C.UltraNativeCheckpointError)
            self.assertEqual(self.first._pending_stability_events, 27)
            self.assertEqual(self.second.get_extra_state(), before[1])
            self.assertGreater(self.checkpoint.inventory()["pendingRetirements"], 0)
        finally:
            self.ledger.reserve_callback = self.ledger.release_callback = None
            self.ledger.fail_releases.clear()
        self.checkpoint.retry_cleanup()
        self.assertEqual(self.ledger.held, held)

    def test_blob_tampering_or_foreign_store_pointer_never_changes_live_authority(self):
        self.checkpoint.save(0)
        pointer = self.store.current_pointer()
        lazy = self.store.load(pointer)
        blob = lazy["owners"][0]["state"]["matrix"]["signs"]
        path = self.store.root / pointer.generation / "blobs" / (blob.sha256 + ".bin")
        path.write_bytes(b"\x00" * blob.size)
        before, held = self.states(), dict(self.ledger.held)
        with self.assertRaises(S.UltraStateError):
            self.checkpoint.restore(pointer)
        self.assertEqual(self.states(), before)
        self.assertEqual(self.ledger.held, held)
        foreign = S.StatePointer("brain:foreign", pointer.generation, pointer.revision, pointer.manifest_sha256)
        with self.assertRaises(C.UltraNativeCheckpointError):
            self.checkpoint.restore(foreign)

    def test_publication_holds_all_owner_locks_and_racing_learning_is_never_partially_overwritten(self):
        self.checkpoint.save(0)
        self.alter()
        entered, resume = threading.Event(), threading.Event()
        original = self.store.load
        def pause_load(*args, **kwargs):
            value = original(*args, **kwargs)
            entered.set()
            if not resume.wait(timeout=5): raise AssertionError("test restore did not resume")
            return value
        with patch.object(self.store, "load", pause_load), ThreadPoolExecutor(max_workers=1) as workers:
            task = workers.submit(self.checkpoint.restore)
            self.assertTrue(entered.wait(timeout=5))
            self.alter()
            retained = self.states()
            resume.set()
            with self.assertRaisesRegex(C.UltraNativeCheckpointError, "changed"):
                task.result(timeout=5)
        self.assertEqual(self.states(), retained)

    def test_save_acknowledgement_uncertainty_preserves_committed_pointer_and_complete_state(self):
        original = self.store._publish_pointer
        def publish_and_fail(name):
            original(name)
            raise OSError("lost durable acknowledgement")
        with patch.object(self.store, "_publish_pointer", publish_and_fail):
            with self.assertRaises(S.UltraStateCommitUncertain):
                self.checkpoint.save(0)
        self.assertIsNotNone(self.store.current_pointer())
        self.checkpoint.restore()


if __name__ == "__main__":
    unittest.main()
