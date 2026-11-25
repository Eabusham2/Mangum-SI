"""Saturation grows independently owned contacts, never an over-range weight.

Actual tiny CPU operators and page files only; no brain, decoder or corpus.
"""
from __future__ import annotations

import gc
import importlib
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import torch


ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "owned_ultra_torch_saturation_fixture"
namespace = types.ModuleType(PACKAGE)
namespace.__path__ = [str(ROOT / "engine/omni_core")]
sys.modules[PACKAGE] = namespace
U = importlib.import_module(PACKAGE + ".ultra_torch")
O = importlib.import_module(PACKAGE + ".ultra_torch_ops")
C = importlib.import_module(PACKAGE + ".ultra_connections")
P = importlib.import_module(PACKAGE + ".ultra_paged_connections")
H = importlib.import_module(PACKAGE + ".ultra_torch_paged_state")
T = importlib.import_module(PACKAGE + ".ultra_temporal")


class Ledger:
    def __init__(self):
        self.held, self.calls, self.serial = {}, [], 0
        self.deny = self.fail_release = None

    def reserve(self, size, label):
        self.calls.append((size, label))
        if self.deny is not None and self.deny in label:
            return None
        self.serial += 1
        self.held[self.serial] = (size, label)
        return self.serial

    def release(self, token):
        if token not in self.held:
            raise AssertionError("saturation released one charge twice")
        if self.fail_release is not None and self.fail_release in self.held[token][1]:
            raise RuntimeError("injected failure-atomic saturation retirement refusal")
        del self.held[token]

    def hooks(self):
        return T.ResourceHooks(self.reserve, self.release)


def values(vector):
    return vector.values(0, len(vector)) if hasattr(vector, "values") else tuple(vector)


def logical_state(owner):
    def matrix(value):
        if value is None:
            return None
        return (value.shape, tuple(value.contact(r, c) for r in range(value.rows)
            for c in range(value.columns)), tuple(value.parallel.iter_contacts()),
            value.parallel.next_id)
    return (matrix(owner.matrix), matrix(owner.bias_matrix), values(owner._eligibility),
        values(owner._bias_eligibility), values(owner._row_stability), values(owner._bias_row_stability),
        owner.revision, owner._packed_stability_strength, owner._pending_stability_events,
        owner._credit_binding, owner._bias_credit_binding)


class UltraTorchSaturationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.temporary = tempfile.TemporaryDirectory(prefix="omni-ultra-saturation-")
        self.addCleanup(self.temporary.cleanup)
        self.ledger = Ledger()
        self.pool = P.UltraPagePool(Path(self.temporary.name).resolve() / "pages", "saturation:pool",
            page_bytes=33, cache_bytes=99, batch_pages=8, resources=self.ledger.hooks())
        self.owners, self.readers = [], []
        self.addCleanup(self.cleanup)

    def cleanup(self):
        self.ledger.deny = self.ledger.fail_release = None
        for owner in self.owners:
            owner.close()
        for reader in self.readers:
            reader.close()
        self.owners.clear()
        self.readers.clear()
        gc.collect()
        self.pool.retry_cleanup()
        self.pool.close()
        self.assertFalse(self.ledger.held)

    def reader(self, matrix):
        value = P.UltraPagedConnectionMatrix.from_resident(self.pool, matrix)
        self.readers.append(value)
        return value

    def owner(self, identity="saturation:owner", *, paged=False, weight=26, resistance=0,
              parallel=(), bias=None, rows=1, columns=1):
        sign = (weight > 0) - (weight < 0)
        matrix = C.UltraConnectionMatrix.from_values(rows, columns, [sign] * (rows * columns),
            [abs(weight) or 1] * (rows * columns), [resistance] * (rows * columns))
        if parallel:
            matrix = matrix.with_parallel_contacts(parallel)
        companion = None if bias is None else C.UltraConnectionMatrix.from_values(1, rows,
            [(bias > 0) - (bias < 0)] * rows, [abs(bias) or 1] * rows)
        if paged:
            matrix = self.reader(matrix)
            companion = None if companion is None else self.reader(companion)
        owner = U.UltraTorchMatrixOwner(identity, matrix, bias=companion, learning_rate=1,
            resources=self.ledger.hooks(), paged_state_pool=self.pool if paged else None)
        self.owners.append(owner)
        return owner

    @staticmethod
    def learn(owner, gradient=-1., *, use_bias=False):
        return owner.learn_from_gradient(torch.ones((1, owner.matrix.columns)),
            torch.full((1, owner.matrix.rows), gradient), use_bias=use_bias)

    def test_both_signs_and_storage_modes_append_one_independent_contact(self):
        for paged in (False, True):
            for sign in (-1, 1):
                with self.subTest(paged=paged, sign=sign):
                    owner = self.owner(f"saturation:{paged}:{sign}", paged=paged, weight=26 * sign)
                    self.assertEqual(self.learn(owner, -float(sign)), 1)
                    base = owner.matrix.contact(0, 0)
                    contacts = tuple(owner.matrix.parallel.iter_contacts())
                    self.assertEqual((base.weight, base.strength), (26 * sign, 26))
                    self.assertEqual([(c.contact_id, c.weight, c.resistance) for c in contacts], [(0, sign, 0)])
                    self.assertEqual(values(owner._eligibility), (0, 0))
                    snapshot = owner.capture_projection()
                    self.assertEqual(owner.project(torch.ones((1, 1)), snapshot).item(), 27 * sign)
                    snapshot.close()

    def test_metaplastic_saturation_preserves_original_resistance_and_row_history(self):
        for paged in (False, True):
            with self.subTest(paged=paged):
                owner = self.owner(f"saturation:adaptive:{paged}", paged=paged, resistance=3)
                owner.configure_packed_stability(enabled=True, strength=.025)
                self.assertEqual(self.learn(owner, -2.), 1)
                self.assertEqual((owner.matrix.contact(0, 0).weight, owner.matrix.contact(0, 0).resistance), (26, 3))
                self.assertEqual(values(owner._row_stability), (0,))
                self.assertEqual(owner._pending_stability_events, 1)
                self.assertEqual([(c.weight, c.resistance) for c in owner.matrix.parallel.iter_contacts()], [(1, 0)])

    def test_saturated_parallel_grows_its_own_new_identity_without_recrediting_newborns(self):
        for paged in (False, True):
            with self.subTest(paged=paged):
                owner = self.owner(f"saturation:parallel:{paged}", paged=paged, weight=0,
                    parallel=(C.UltraContact(0, 0, 1, 26, 0),))
                self.assertEqual(self.learn(owner), 2)
                self.assertEqual(owner.matrix.contact(0, 0).weight, 1)
                self.assertEqual([(c.contact_id, c.weight) for c in owner.matrix.parallel.iter_contacts()], [(0, 26), (1, 1)])
                self.assertEqual(values(owner._eligibility), (0, 0, 0))
                self.assertEqual(owner.matrix.parallel.next_id, 2)

    def test_all_accepted_overflow_units_and_bias_are_distinct_contacts(self):
        for paged in (False, True):
            with self.subTest(paged=paged):
                owner = self.owner(f"saturation:units:{paged}", paged=paged, weight=25, bias=26)
                self.assertEqual(self.learn(owner, -3., use_bias=True), 6)
                self.assertEqual(owner.matrix.contact(0, 0).weight, 26)
                self.assertEqual([(c.contact_id, c.weight) for c in owner.matrix.parallel.iter_contacts()], [(0, 1), (1, 1)])
                self.assertEqual([(c.contact_id, c.weight) for c in owner.bias_matrix.parallel.iter_contacts()], [(0, 1), (1, 1), (2, 1)])
                self.assertEqual(values(owner._eligibility), (0, 0, 0))
                self.assertEqual(values(owner._bias_eligibility), (0, 0, 0, 0))

    def test_new_contacts_have_independent_resistance_and_credit(self):
        for paged in (False, True):
            with self.subTest(paged=paged):
                owner = self.owner(f"saturation:independent:{paged}", paged=paged, resistance=1)
                self.learn(owner, -2.)
                self.assertEqual(values(owner._eligibility), (0, 0))
                self.learn(owner, -1.)
                self.assertEqual(values(owner._eligibility), (1024, 0))
                self.assertEqual(owner.matrix.contact(0, 0).resistance, 1)
                self.assertEqual([(c.contact_id, c.weight, c.resistance) for c in owner.matrix.parallel.iter_contacts()], [(0, 2, 0)])

    def test_adaptive_sampling_intentionally_accepts_one_step_not_every_whole_bucket(self):
        for paged in (False, True):
            with self.subTest(paged=paged):
                owner = self.owner(f"saturation:sampled:{paged}", paged=paged)
                owner.configure_packed_stability(enabled=True, strength=.025)
                self.assertEqual(self.learn(owner, -31.), 1)
                self.assertEqual([(c.contact_id, c.weight) for c in owner.matrix.parallel.iter_contacts()], [(0, 1)])
                self.assertEqual(values(owner._eligibility), (0, 0))

    def test_resident_growth_replaces_full_persistent_charge_not_initial_lease(self):
        owner = self.owner()
        old = owner._resident_lease
        self.learn(owner)
        expected = owner.owned_payload_accounting()["ownedPayloadBytes"] + 4096
        self.assertIsNot(owner._resident_lease, old)
        self.assertTrue(old.released)
        self.assertEqual(list(self.ledger.held.values()), [(expected, "Ultra persistent saturation-grown packed generation")])
        self.assertEqual(set(owner.get_extra_state()), U._FIELDS)
        self.assertEqual(owner.get_extra_state()["version"], 2)

    def test_resident_incremental_and_persistent_refusal_leave_pressure_unconsumed(self):
        for refused in ("incremental saturation", "persistent saturation"):
            with self.subTest(refused=refused):
                owner = self.owner("saturation:refused:" + refused)
                before, lease, held = logical_state(owner), owner._resident_lease, dict(self.ledger.held)
                self.ledger.deny = refused
                with self.assertRaises(T.UltraTemporalPause):
                    self.learn(owner)
                self.ledger.deny = None
                self.assertEqual(logical_state(owner), before)
                self.assertIs(owner._resident_lease, lease)
                self.assertEqual(self.ledger.held, held)
                self.assertEqual(self.learn(owner), 1)

    def test_late_bias_refusal_never_publishes_already_staged_weight_growth(self):
        owner = self.owner(bias=26)
        before, held = logical_state(owner), dict(self.ledger.held)
        calls = 0
        reserve = self.ledger.reserve
        def fail_second(size, label):
            nonlocal calls
            if "persistent saturation" in label:
                calls += 1
                if calls == 2:
                    return None
            return reserve(size, label)
        object.__setattr__(owner.resources, "reserve", fail_second)
        with self.assertRaises(T.UltraTemporalPause):
            self.learn(owner, use_bias=True)
        self.assertEqual(calls, 2)
        self.assertEqual(logical_state(owner), before)
        self.assertEqual(self.ledger.held, held)

    def test_transaction_discard_transfers_independent_snapshot_charge_after_growth(self):
        owner = self.owner()
        before = logical_state(owner)
        initial = owner._resident_lease
        transaction = O.UltraLearningTransaction([owner]).begin()
        saved = transaction._saved[0]
        self.learn(owner)
        expanded = owner._resident_lease
        self.assertTrue(initial.released)
        transaction.discard()
        self.assertEqual(logical_state(owner), before)
        self.assertIs(owner._resident_lease, saved.lease)
        self.assertFalse(saved.lease.released)
        self.assertTrue(expanded.released)
        self.assertEqual(list(self.ledger.held.values()), [(saved.reservation_bytes, "Ultra pre-reserved multi-owner learning rollback")])
        self.learn(owner)
        self.assertTrue(saved.lease.released)

    def test_second_owner_failure_rolls_back_topology_resistance_and_full_allocation(self):
        first = self.owner("saturation:a")
        second = self.owner("saturation:b")
        first.configure_packed_stability(enabled=True, strength=.025)
        before = (logical_state(first), logical_state(second))
        transaction = O.UltraLearningTransaction([first, second]).begin()
        self.learn(first, -2.)
        self.ledger.deny = "persistent saturation"
        with self.assertRaises(T.UltraTemporalPause):
            self.learn(second)
        self.ledger.deny = None
        transaction.discard()
        self.assertEqual((logical_state(first), logical_state(second)), before)
        self.assertEqual(len(self.ledger.held), 2)
        self.assertFalse(transaction.active)

    def test_growth_retirement_refusal_exposes_committed_generation_and_retry(self):
        owner = self.owner()
        self.ledger.fail_release = "packed authority and integer eligibility"
        with self.assertRaises(T.UltraTemporalCleanupError) as raised:
            self.learn(owner)
        self.assertTrue(raised.exception.committed)
        self.assertEqual(owner.revision, 1)
        self.assertEqual(len(owner.matrix.parallel), 1)
        self.assertGreater(owner.pending_retirements, 0)
        self.ledger.fail_release = None
        owner.retry_retired_leases()
        self.assertEqual(len(self.ledger.held), 1)

    def test_rollback_retirement_refusal_preserves_restored_snapshot_charge(self):
        owner = self.owner()
        before = logical_state(owner)
        transaction = O.UltraLearningTransaction([owner]).begin()
        self.learn(owner)
        self.ledger.fail_release = "persistent saturation"
        with self.assertRaises(T.UltraTemporalCleanupError) as raised:
            transaction.discard()
        self.assertFalse(raised.exception.committed)
        self.assertEqual(logical_state(owner), before)
        self.assertFalse(owner._resident_lease.released)
        self.assertFalse(transaction.active)
        self.ledger.fail_release = None
        owner.retry_retired_leases()
        self.assertEqual(len(self.ledger.held), 1)

    def test_resident_overflow_larger_than_one_update_plan_admits_each_generation(self):
        owner = self.owner(rows=1, columns=133)
        self.assertEqual(self.learn(owner, -31.), 4123)
        contacts = tuple(owner.matrix.parallel.iter_contacts())
        self.assertEqual(len(contacts), 4123)
        self.assertEqual(tuple(c.contact_id for c in contacts), tuple(range(4123)))
        self.assertTrue(all(c.weight == 1 and c.resistance == 0 for c in contacts))
        self.assertEqual(len(owner._eligibility), 133 + 4123)
        self.assertEqual(sum("persistent saturation" in label for _size, label in self.ledger.calls), 2)
        self.assertEqual(sum(size for size, _label in self.ledger.held.values()), owner.owned_payload_accounting()["ownedPayloadBytes"] + 4096)

    def test_paged_growth_updates_bindings_and_survives_restore_fork_and_rollback(self):
        owner = self.owner(paged=True)
        self.learn(owner)
        grown = logical_state(owner)
        self.assertEqual(owner._credit_binding, H.binding(owner.matrix))
        state = owner.get_extra_state()
        self.assertEqual(state["eligibility"]["length"], 2)
        self.assertEqual(state["eligibility_binding"]["parallel_slots"], 1)
        fork = owner.fork("saturation:fork")
        self.owners.append(fork)
        self.assertEqual(logical_state(fork), grown)
        self.learn(owner)
        owner.set_extra_state(state)
        self.assertEqual(logical_state(owner), grown)
        transaction = O.UltraLearningTransaction([owner]).begin()
        self.learn(owner)
        transaction.discard()
        self.assertEqual(logical_state(owner), grown)

    def test_paged_append_or_credit_resize_admission_denial_never_consumes_pressure(self):
        for refused in ("parallel append record plan", "activity resized page table"):
            with self.subTest(refused=refused):
                owner = self.owner("saturation:paged-refused:" + refused, paged=True)
                before, readers = logical_state(owner), self.pool.pinned_readers
                self.ledger.deny = refused
                with self.assertRaises(T.UltraTemporalPause):
                    self.learn(owner)
                self.ledger.deny = None
                self.assertEqual(logical_state(owner), before)
                self.assertEqual(self.pool.pinned_readers, readers)
                self.assertEqual(self.learn(owner), 1)

    def test_paged_disk_refusal_preserves_original_topology_and_exact_credit_slots(self):
        owner = self.owner(paged=True)
        before, readers = logical_state(owner), self.pool.pinned_readers
        limit = self.pool.max_disk_bytes
        self.pool.max_disk_bytes = self.pool.disk_bytes
        try:
            with self.assertRaises(T.UltraTemporalPause):
                self.learn(owner)
        finally:
            self.pool.max_disk_bytes = limit
        self.assertEqual(logical_state(owner), before)
        self.assertEqual(self.pool.pinned_readers, readers)
        self.assertEqual(self.learn(owner), 1)

    def test_paged_postappend_storage_cleanup_failure_is_not_neural_publication(self):
        owner = self.owner(paged=True)
        before, readers = logical_state(owner), self.pool.pinned_readers
        self.ledger.fail_release = "parallel append record plan"
        with self.assertRaises(T.UltraTemporalCleanupError) as raised:
            self.learn(owner)
        self.assertFalse(raised.exception.committed)
        self.assertEqual(logical_state(owner), before)
        # The still-failing release explicitly retains staged readers and
        # their charges; they must not disappear before the authorized retry.
        self.assertGreater(owner.pending_retirements, 0)
        self.ledger.fail_release = None
        owner.retry_retired_leases()
        self.pool.retry_cleanup()
        self.assertEqual(self.pool.pinned_readers, readers)
        self.assertEqual(self.learn(owner), 1)

    def test_paged_late_row_failure_retires_already_grown_matrix_and_resized_credit(self):
        owner = self.owner(paged=True)
        before, readers = logical_state(owner), self.pool.pinned_readers
        original = H.UltraPagedVector.candidate
        def fail_rows(vector, **options):
            candidate = original(vector, **options)
            if vector.dtype == "uint8":
                def fail():
                    raise MemoryError("injected row commit after paged saturation")
                candidate.commit = fail
            return candidate
        with patch.object(H.UltraPagedVector, "candidate", fail_rows):
            with self.assertRaisesRegex(MemoryError, "row commit"):
                self.learn(owner)
        self.assertEqual(logical_state(owner), before)
        self.assertEqual(self.pool.pinned_readers, readers)

    def test_resident_vector_mode_can_grow_a_paged_projection_without_borrowing_its_pin(self):
        reader = self.reader(C.UltraConnectionMatrix.from_values(1, 1, [1], [26]))
        owner = U.UltraTorchMatrixOwner("saturation:resident-vector-paged-matrix", reader,
            resources=self.ledger.hooks(), learning_rate=1)
        self.owners.append(owner)
        self.assertEqual(owner.activity_state_format, "resident-int16-v2")
        reader.close()
        self.assertEqual(self.learn(owner), 1)
        self.assertEqual(owner.matrix.parallel.locate(0)[1].weight, 1)
        self.assertEqual(len(owner._eligibility), 2)
        persistent = [(size, label) for size, label in self.ledger.held.values() if "persistent saturation" in label]
        self.assertEqual(persistent, [(owner.owned_payload_accounting()["ownedPayloadBytes"] + 4096,
            "Ultra persistent saturation-grown packed generation")])

    def test_resident_vector_paged_snapshot_fences_reentry_and_fork_fails_before_admission(self):
        reader = self.reader(C.UltraConnectionMatrix.from_values(1, 1, [1], [26]))
        owner = U.UltraTorchMatrixOwner("saturation:paged2-snapshot", reader,
            resources=self.ledger.hooks(), learning_rate=1)
        self.owners.append(owner)
        reserve, attempted = self.ledger.reserve, []
        def callback(size, label):
            if "generation reader pin" in label and not attempted:
                attempted.append(label)
                with self.assertRaisesRegex(RuntimeError, "reenter"):
                    owner.close()
            return reserve(size, label)
        object.__setattr__(owner.resources, "reserve", callback)
        # Matrix.snapshot uses the pool's hooks, so install the same callback
        # at that real boundary rather than mocking the immutable matrix.
        object.__setattr__(self.pool.resources.hooks, "reserve", callback)
        state = owner.get_extra_state()
        self.assertTrue(attempted)
        self.assertEqual(state["eligibility"], b"\x00\x00")
        self.assertFalse(owner._closed)
        del state
        attempts_before = len(self.ledger.calls)
        with self.assertRaisesRegex(ValueError, "paged-integer-v3"):
            owner.fork("saturation:paged2-fork")
        self.assertEqual(len(self.ledger.calls), attempts_before)
        self.assertFalse(owner._closed)

    def test_closed_linear_forward_reports_closed_owner_before_matrix_dereference(self):
        owner = self.owner()
        linear = U.UltraPackedLinear(owner)
        owner.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            linear(torch.ones((1, 1)))


if __name__ == "__main__":
    unittest.main()
