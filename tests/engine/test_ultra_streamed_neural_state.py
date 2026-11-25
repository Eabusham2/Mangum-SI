"""Persistent bounded native saves over tiny actual owners, never a brain."""
from __future__ import annotations

import unittest
from collections import Counter
from contextlib import contextmanager
from dataclasses import replace
import importlib
import threading
from unittest.mock import patch

import torch

import test_ultra_native_neural_state as fixtures

N, STORE = fixtures.N, fixtures.STORE


class StreamedNeuralCases(unittest.TestCase):
    setUpClass = fixtures.JointNeuralCases.__dict__["setUpClass"]
    setUp = fixtures.JointNeuralCases.setUp
    cleanup = fixtures.JointNeuralCases.cleanup
    fixture = fixtures.JointNeuralCases.fixture
    alter = staticmethod(fixtures.JointNeuralCases.alter)
    live = staticmethod(fixtures.JointNeuralCases.live)

    def test_default_and_explicit_persistent_save_stream_every_native_family_without_full_snapshot(self):
        for paged in (False, True):
            with self.subTest(paged=paged):
                result, adapter, store = self.fixture(paged=paged, cortical=True, aliases=True)
                control = result.cortical_owners[0]
                for role in N.CORTICAL_ROLES:
                    for index, name in enumerate(N.CONTROL_NAMES):
                        control.codes[role][name][0] = index % 25 + 1
                        control.remainders[role][name][0] = index - 10
                control.revision += 1
                before, held, admissions = self.live(result), dict(self.ledger.held), []
                self.ledger.callback = lambda size, label: admissions.append((size, label))
                with patch.object(N.UltraNativeNeuralState, "_size", side_effect=AssertionError("payload-wide RAM sizing")), \
                     patch.object(type(result.owners[0]), "get_extra_state", side_effect=AssertionError("copied projection snapshot")), \
                     patch.object(type(result.module.router.synapses), "_snapshot", side_effect=AssertionError("copied recurrent snapshot")), \
                     patch.object(type(control), "get_extra_state", side_effect=AssertionError("copied cortical snapshot")), \
                     patch.object(torch, "save", side_effect=AssertionError("Torch archive")):
                    saved = adapter.save(7) if paged else adapter.save_streamed(7)
                self.ledger.callback = None
                expected = store.metadata_budget_bytes * 32 + store.chunk_bytes * 8 + 32768
                self.assertEqual([size for size, label in admissions if "bounded streamed" in label], [expected])
                self.assertEqual(saved["snapshotAdmissionBytes"], expected)
                self.assertTrue(saved["streamed"]); self.assertFalse(saved["wholeBrainCheckpoint"])
                self.assertEqual(saved["storageMode"], "bounded-streamed-native-neural")
                self.assertEqual(saved["transferChunkBytes"], store.chunk_bytes)
                self.assertEqual(saved["corticalControlOwnerCount"], 1)
                self.assertEqual(Counter(self.ledger.held.values()), Counter(held.values()))
                state = store.load(lazy=False)
                self.assertEqual(state["revision"], 7)
                self.assertEqual(set(state["cortical"][0]["state"]["codes"][N.CORTICAL_ROLES[0]]), set(N.CONTROL_NAMES))
                self.alter(result)
                control.codes[N.CORTICAL_ROLES[0]][N.CONTROL_NAMES[-1]][0] = -26
                control.remainders[N.CORTICAL_ROLES[-1]][N.CONTROL_NAMES[-1]][0] = 999
                adapter.restore(saved["pointer"])
                self.assertEqual(self.live(result), before)

    def test_both_store_passes_hold_the_actual_source_capabilities_and_activity_fences(self):
        result, adapter, _store = self.fixture(paged=True, cortical=True)
        closure, streamed, reentry = adapter._inspect(), [], []
        original = STORE.ByteSource._chunks
        def chunks(source, chunk_bytes):
            for chunk in original(source, chunk_bytes):
                self.assertTrue(all(owner._mutation_phase == "joint-neural-state" for owner in closure.projections))
                self.assertTrue(all(owner._mutation_phase == "joint-neural-state" for owner in closure.cortical))
                self.assertTrue(all(owner._busy for owner in closure.recurrences))
                self.assertTrue(all(module.__dict__.get(N._FENCE) is not None for module in closure.activity))
                if not reentry:
                    with self.assertRaises(RuntimeError): result.module.router.reset_activity()
                    with self.assertRaises(RuntimeError): result.cortical_owners[0].close()
                    with self.assertRaises(RuntimeError): adapter.close()
                    reentry.append(True)
                streamed.append(id(source))
                yield chunk
        with patch.object(STORE.ByteSource, "_chunks", chunks): saved = adapter.save_streamed(0)
        self.assertTrue(saved["committed"]); self.assertTrue(reentry); self.assertTrue(streamed)
        self.assertTrue(all(owner._mutation_phase is None for owner in closure.projections))
        self.assertTrue(all(owner._mutation_phase is None for owner in closure.cortical))
        self.assertTrue(all(not owner._busy for owner in closure.recurrences))
        self.assertTrue(all(N._FENCE not in module.__dict__ for module in closure.activity))

    def test_typed_outer_snapshot_receipt_is_reused_and_wrong_receipt_is_refused(self):
        _result, adapter, store = self.fixture(paged=True)
        closure = adapter._inspect()
        self.assertEqual(len(closure.domains), 1)
        domain = closure.domains[0]
        with domain._execution_gate.exclusive("snapshot") as gate:
            number = self.ledger.number
            with self.assertRaises(RuntimeError): adapter.save_streamed(0, _execution_receipts={id(domain): object()})
            self.assertEqual(self.ledger.number, number)
            saved = adapter.save_streamed(0, _execution_receipts={id(domain): gate})
            self.assertEqual(store.current_pointer().record(), saved["pointer"])
            self.assertTrue(domain._execution_gate.owns("snapshot"))

    def test_typed_boundary_keeps_source_fenced_through_global_metadata_cas_and_then_expires(self):
        result, adapter, _store = self.fixture(paged=True, cortical=True)
        global_store = STORE.UltraStateStore(self.directory / "global-boundary", "brain:pool", chunk_bytes=8)
        self.stores.append(global_store)
        closure = adapter._inspect()
        with adapter.save_boundary() as boundary:
            saved = boundary.save_streamed(4)
            self.assertTrue(all(owner._mutation_phase == "joint-neural-state" for owner in closure.projections))
            self.assertTrue(all(owner._mutation_phase == "learned-code-read" and
                owner._learned_capability is boundary._capabilities[id(owner)] for owner in closure.cortical))
            self.assertTrue(all(owner._busy for owner in closure.recurrences))
            self.assertTrue(all(module.__dict__.get(N._FENCE) is not None for module in closure.activity))
            pointer = global_store.save({"neural": saved["pointer"]}, 0, validate_source=boundary.validate)
            self.assertEqual(global_store.current_pointer(), pointer)
            with self.assertRaises(RuntimeError): result.module.router.reset_activity()
            with self.assertRaisesRegex(ValueError, "one streamed"): boundary.save_streamed(5)
            boundary.validate()
        for operation in (boundary.validate, lambda: boundary.save_streamed(5),
                          lambda: adapter.save_streamed(5, _boundary=boundary)):
            with self.assertRaisesRegex(ValueError, "active owner/thread"): operation()
        self.assertEqual(boundary._capabilities, {})
        self.assertEqual(boundary._progress["partial"], [])

    def test_prefence_capture_uses_existing_exact_learned_checksum_without_nesting_family_phases(self):
        result, adapter, store = self.fixture(cortical=True)
        fingerprint = importlib.import_module(fixtures.PACKAGE + ".ultra_native_fingerprint")
        expected = fingerprint.ultra_native_checksum((result.module,))
        calls = []
        def capture():
            calls.append(True)
            self.assertTrue(all(owner._mutation_phase is None for owner in result.owners))
            with self.assertRaises(RuntimeError): adapter.save_streamed(0)
            return fingerprint.ultra_native_checksum((result.module,))
        with adapter.save_boundary(_before_fence=capture) as boundary:
            self.assertEqual(boundary.before_fence_result, expected)
            saved = boundary.save_streamed(0)
            self.assertEqual(store.current_pointer().record(), saved["pointer"])
            boundary.validate()
        self.assertEqual(calls, [True]); self.assertEqual(boundary._capabilities, {})

    def test_prefence_raw_source_work_or_invalid_callback_cannot_be_adopted_as_a_save_boundary(self):
        result, adapter, store = self.fixture()
        number = self.ledger.number
        with self.assertRaises(TypeError):
            with adapter.save_boundary(_before_fence=False): self.fail("invalid callback entered")
        self.assertEqual(self.ledger.number, number)
        original = result.owners[0]._eligibility[0]
        def mutate():
            result.owners[0]._eligibility[0] += 1
            return "not a source proof"
        with self.assertRaisesRegex(ValueError, "source changed"):
            with adapter.save_boundary(_before_fence=mutate): self.fail("changed source entered")
        self.assertEqual(result.owners[0]._eligibility[0], original + 1)
        self.assertIsNone(store.current_pointer()); self.assertEqual(self.ledger.number, number)

    def test_boundary_refuses_forged_foreign_wrong_thread_and_scope_claims_before_capture(self):
        _result, adapter, _store = self.fixture()
        _other_result, other, _other_store = self.fixture()
        with adapter.save_boundary() as boundary:
            forged = replace(boundary)
            with self.assertRaises(ValueError): forged.validate()
            with self.assertRaises(ValueError): other.save_streamed(0, _boundary=boundary)
            errors = []
            def cross_thread():
                try: boundary.validate()
                except BaseException as error: errors.append(error)
            thread = threading.Thread(target=cross_thread); thread.start(); thread.join(3)
            self.assertFalse(thread.is_alive()); self.assertEqual(len(errors), 1)
            self.assertIsInstance(errors[0], N.UltraNativeNeuralStateError)
            original_scope = adapter.store.owner_scope
            adapter.store.owner_scope = "foreign:scope"
            try:
                with self.assertRaises(ValueError): boundary.validate()
                with self.assertRaises(ValueError): boundary.save_streamed(0)
            finally: adapter.store.owner_scope = original_scope
            self.assertIsNone(adapter.store.current_pointer())
            saved = adapter.save_streamed(0, _boundary=boundary)
            self.assertTrue(saved["committed"])

    def test_final_global_cas_rejects_late_raw_mutation_after_neural_component_committed(self):
        result, adapter, _store = self.fixture(cortical=True)
        global_store = STORE.UltraStateStore(self.directory / "global-late-cas", "global:brain", chunk_bytes=8)
        self.stores.append(global_store)
        previous = global_store.save({"retained": b"previous complete brain boundary"}, 0)
        changed = []
        class Spill:
            def bind_path(self, path): pass
            def commit(self, *, path):
                if path.name.startswith("current-") and not changed:
                    changed.append(True); result.module.router.population.membrane.add_(.125)
            def release(self): pass
        global_store.reserve_spill = lambda _size, _purpose: Spill()
        with self.assertRaisesRegex(ValueError, "source changed"):
            with adapter.save_boundary() as boundary:
                saved = boundary.save_streamed(0)
                self.assertEqual(adapter.store.current_pointer().record(), saved["pointer"])
                global_store.save({"neural": saved["pointer"]}, 1, validate_source=boundary.validate)
        self.assertTrue(changed); self.assertEqual(global_store.current_pointer(), previous)
        self.assertEqual(adapter.store.current_pointer().record(), saved["pointer"])
        self.assertFalse(adapter._retired)

    def test_source_callback_cannot_reenter_the_active_boundary_to_write_a_second_generation(self):
        _result, adapter, store = self.fixture()
        rejected = []
        with adapter.save_boundary() as boundary:
            def callback(_size, _purpose):
                if not rejected:
                    with self.assertRaisesRegex(ValueError, "one streamed"): boundary.save_streamed(1)
                    rejected.append(True)
            @contextmanager
            def reserve(size, purpose):
                lease = self.ledger.hooks().acquire(size, purpose)
                try: yield
                finally: lease.release()
            store.reserve = reserve
            self.ledger.callback = callback
            try: saved = boundary.save_streamed(0)
            finally: self.ledger.callback = None
        self.assertTrue(rejected); self.assertEqual(saved["pointer"]["revision"], 0)

    def test_restore_reuses_only_the_exact_preheld_typed_restore_gate_receipt(self):
        result, adapter, _store = self.fixture()
        before = self.live(result); adapter.save_streamed(0); self.alter(result)
        domain = adapter._inspect().domains[0]
        with domain._execution_gate.exclusive("restore") as gate:
            number = self.ledger.number
            with self.assertRaises(RuntimeError): adapter.restore(_execution_receipts={id(domain): object()})
            self.assertEqual(self.ledger.number, number)
            restored = adapter.restore(_execution_receipts={id(domain): gate})
            self.assertTrue(domain._execution_gate.owns("restore"))
            self.assertTrue(restored["committed"]); self.assertEqual(self.live(result), before)

    def test_denied_stream_admission_never_writes_or_copies_any_paged_payload(self):
        result, adapter, store = self.fixture(paged=True, cortical=True)
        before, held = self.live(result), dict(self.ledger.held)
        self.ledger.deny = "bounded streamed"
        try:
            with self.assertRaises(MemoryError): adapter.save_streamed(0)
        finally: self.ledger.deny = None
        self.assertIsNone(store.current_pointer()); self.assertEqual(self.ledger.held, held)
        self.assertEqual(self.live(result), before)

    def test_failed_payload_write_keeps_previous_pointer_and_retires_all_partial_source_pins(self):
        result, adapter, store = self.fixture(paged=True, cortical=True)
        saved = adapter.save_streamed(0)
        before, held, pins = self.live(result), dict(self.ledger.held), self.pools[-1].pinned_readers
        original, calls = store._write_blob, []
        def write(*args, **kwargs):
            calls.append(True)
            if len(calls) == 2: raise OSError("fixture refused streamed disk write")
            return original(*args, **kwargs)
        with patch.object(store, "_write_blob", write), self.assertRaises(OSError): adapter.save_streamed(1)
        self.assertEqual(store.current_pointer().record(), saved["pointer"])
        self.assertEqual(Counter(self.ledger.held.values()), Counter(held.values()))
        self.assertEqual(self.pools[-1].pinned_readers, pins)
        self.assertEqual(self.live(result), before)
        self.assertEqual(adapter.save_streamed(1)["pointer"]["revision"], 1)

    def test_post_commit_scratch_release_keeps_committed_receipt_and_explicit_retry_owner(self):
        result, adapter, store = self.fixture(paged=True, cortical=True)
        before, held = self.live(result), dict(self.ledger.held)
        self.ledger.fail_release = "bounded streamed"
        with self.assertRaises(N.UltraNativeNeuralCleanupError) as raised: adapter.save_streamed(0)
        error = raised.exception
        self.assertTrue(error.committed); self.assertIs(error.retirement_owner, adapter)
        self.assertEqual(error.receipt["pointer"], store.current_pointer().record())
        self.assertTrue(error.receipt["streamed"]); self.assertGreater(error.pending_retirements, 0)
        with self.assertRaises(N.UltraNativeNeuralCleanupError): adapter.save_streamed(1)
        adapter.retry_cleanup(); self.assertEqual(Counter(self.ledger.held.values()), Counter(held.values()))
        self.assertEqual(self.live(result), before)

    def test_partial_snapshot_reader_release_failure_is_owned_and_retryable_after_commit(self):
        result, adapter, store = self.fixture(paged=True)
        before, held, pins = self.live(result), dict(self.ledger.held), self.pools[-1].pinned_readers
        self.ledger.fail_release = "immutable packed generation reader pin"
        with self.assertRaises(N.UltraNativeNeuralCleanupError) as raised: adapter.save_streamed(0)
        self.assertTrue(raised.exception.committed); self.assertIs(raised.exception.retirement_owner, adapter)
        self.assertEqual(raised.exception.receipt["pointer"], store.current_pointer().record())
        self.assertGreater(self.pools[-1].pinned_readers, pins)
        adapter.retry_cleanup(); self.assertEqual(self.pools[-1].pinned_readers, pins)
        self.assertEqual(Counter(self.ledger.held.values()), Counter(held.values()))
        self.assertEqual(self.live(result), before)

    def test_failed_write_and_failed_source_retirement_retain_uncommitted_failure_custody(self):
        result, adapter, store = self.fixture(paged=True)
        saved = adapter.save_streamed(0)
        held, pins = dict(self.ledger.held), self.pools[-1].pinned_readers
        self.ledger.fail_release = "immutable packed generation reader pin"
        with patch.object(store, "_write_blob", side_effect=OSError("fixture failed write")), \
             self.assertRaises(N.UltraNativeNeuralCleanupError) as raised:
            adapter.save_streamed(1)
        error = raised.exception
        self.assertFalse(error.committed); self.assertIs(error.retirement_owner, adapter)
        self.assertIsInstance(error.operation_error, OSError); self.assertIsNone(error.receipt)
        self.assertEqual(store.current_pointer().record(), saved["pointer"])
        self.assertGreater(self.pools[-1].pinned_readers, pins)
        adapter.retry_cleanup(); self.assertEqual(self.pools[-1].pinned_readers, pins)
        self.assertEqual(Counter(self.ledger.held.values()), Counter(held.values()))

    def test_expired_boundary_keeps_failed_pin_custody_only_until_actual_retry_releases_it(self):
        _result, adapter, _store = self.fixture(paged=True)
        with self.assertRaises(N.UltraNativeNeuralCleanupError):
            with adapter.save_boundary() as boundary:
                boundary.save_streamed(0)
                self.ledger.fail_release = "immutable packed generation reader pin"
        self.assertEqual(boundary._capabilities, {})
        self.assertTrue(boundary._progress["partial"])
        with self.assertRaises(ValueError): boundary.validate()
        adapter.retry_cleanup()
        self.assertEqual(boundary._progress["partial"], [])

    def test_lost_pointer_acknowledgement_exposes_the_committed_stream_receipt_without_retrying_save(self):
        result, adapter, store = self.fixture(paged=True, cortical=True)
        before, held = self.live(result), dict(self.ledger.held)
        original = store._publish_pointer
        def publish(name):
            original(name)
            raise OSError("fixture lost rename acknowledgement")
        with patch.object(store, "_publish_pointer", publish), self.assertRaises(STORE.UltraStateCommitUncertain) as raised:
            adapter.save_streamed(3)
        self.assertTrue(raised.exception.committed)
        self.assertEqual(raised.exception.receipt["pointer"], store.current_pointer().record())
        self.assertEqual(raised.exception.receipt["pointer"]["revision"], 3)
        self.assertEqual(Counter(self.ledger.held.values()), Counter(held.values()))
        self.assertEqual(self.live(result), before)

    def test_final_file_accounting_callback_raw_mutations_fail_source_cas_before_current_publication(self):
        for kind in ("control", "activity", "closure", "projection-credit", "recurrent-control", "recurrent-next-layer"):
            with self.subTest(kind=kind):
                result, adapter, store = self.fixture(paged=kind in ("control", "activity", "closure"), cortical=True)
                saved = adapter.save_streamed(0)
                changed, leases = [], []
                class Spill:
                    def bind_path(self, path): self.path = path
                    def commit(self, *, path):
                        if path.name.startswith("current-") and not changed:
                            changed.append(True)
                            if kind == "control":
                                values = result.cortical_owners[0].codes[N.CORTICAL_ROLES[0]][N.CONTROL_NAMES[-1]]
                                values[0] = values[0] + 1 if values[0] < 26 else -26
                            elif kind == "activity": result.module.router.population.membrane.add_(.125)
                            elif kind == "projection-credit": result.owners[0]._eligibility[0] += 1
                            elif kind == "recurrent-control": next(iter(result.module.router.synapses._blocks.values())).controls["eligibility"]._data[0] += 1
                            elif kind == "recurrent-next-layer":
                                layers = result.module.router.synapses._next_layer
                                key = next(iter(layers)); layers[key] += 1
                            else: result.module.same_cortex = result.module.cortex
                    def release(self): pass
                def reserve(_size, _purpose):
                    lease = Spill(); leases.append(lease); return lease
                store.reserve_spill = reserve
                with self.assertRaisesRegex(N.UltraNativeNeuralStateError, "source changed"):
                    adapter.save_streamed(1)
                self.assertTrue(changed); self.assertTrue(leases)
                self.assertEqual(store.current_pointer().record(), saved["pointer"])
                self.assertFalse(adapter._retired)
                if kind == "control":
                    self.assertNotEqual(result.cortical_owners[0].codes[N.CORTICAL_ROLES[0]][N.CONTROL_NAMES[-1]][0],
                        store.load(lazy=False)["cortical"][0]["state"]["codes"][N.CORTICAL_ROLES[0]][N.CONTROL_NAMES[-1]][0])
                elif kind == "activity": self.assertGreater(float(result.module.router.population.membrane.max()), 0)
                elif kind == "closure": del result.module.same_cortex

    def test_streamed_save_rejects_foreign_scope_and_invalid_revision_before_admission(self):
        result, adapter, _store = self.fixture(paged=True)
        number = self.ledger.number
        for revision in (-1, 1.0, True, 1 << 63):
            with self.assertRaises(ValueError): adapter.save_streamed(revision)
        foreign = STORE.UltraStateStore(self.directory / "foreign-streamed", "foreign:brain", chunk_bytes=8)
        self.stores.append(foreign)
        other = N.UltraNativeNeuralState(result.module, foreign, resources=self.ledger.hooks())
        self.adapters.append(other)
        with self.assertRaisesRegex(N.UltraNativeNeuralStateError, "allocation owner scope"): other.save_streamed(0)
        self.assertEqual(self.ledger.number, number)

    def test_store_source_validator_must_be_callable_and_default_wire_format_is_unchanged(self):
        _result, _adapter, store = self.fixture()
        callbacks = []
        first = store.save({"packed": b"old"}, 0)
        with self.assertRaises(TypeError): store.save({"packed": b"bad"}, 1, validate_source=False)
        def validate():
            callbacks.append(True)
            raise RuntimeError("fixture source changed")
        with self.assertRaisesRegex(RuntimeError, "source changed"):
            store.save({"packed": b"new"}, 1, validate_source=validate)
        self.assertEqual(callbacks, [True]); self.assertEqual(store.current_pointer(), first)
        self.assertEqual(store.load(lazy=False), {"packed": b"old"})
        second = store.save({"packed": b"new"}, 1)
        self.assertEqual(store.load(second, lazy=False), {"packed": b"new"})


if __name__ == "__main__": unittest.main()
