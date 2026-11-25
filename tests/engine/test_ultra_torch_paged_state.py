"""Actual tiny paged integer owner state; no brain, decoder or corpus."""
from __future__ import annotations

import gc
import hashlib
import importlib
from pathlib import Path
import struct
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import torch


ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "owned_ultra_torch_paged_state_fixture"
namespace = types.ModuleType(PACKAGE)
namespace.__path__ = [str(ROOT / "engine/omni_core")]
sys.modules[PACKAGE] = namespace
U = importlib.import_module(PACKAGE + ".ultra_torch")
O = importlib.import_module(PACKAGE + ".ultra_torch_ops")
C = importlib.import_module(PACKAGE + ".ultra_connections")
P = importlib.import_module(PACKAGE + ".ultra_paged_connections")
A = importlib.import_module(PACKAGE + ".ultra_paged_activity")
H = importlib.import_module(PACKAGE + ".ultra_torch_paged_state")
S = importlib.import_module(PACKAGE + ".ultra_state_store")
T = importlib.import_module(PACKAGE + ".ultra_temporal")


def clone(value):
    if type(value) is dict:
        return {key: clone(item) for key, item in value.items()}
    if type(value) is list:
        return [clone(item) for item in value]
    if type(value) is tuple:
        return tuple(clone(item) for item in value)
    return value  # Closed immutable byte/blob leaves retain their own pin.


class Ledger:
    def __init__(self):
        self.held, self.serial, self.calls = {}, 0, []
        self.deny, self.fail_release, self.callback = None, None, None
        self.fail_token = None

    def reserve(self, amount, label):
        self.calls.append((amount, label))
        if self.callback is not None:
            self.callback(label)
        if self.deny is not None and self.deny in label:
            raise MemoryError("injected paged owner admission denial")
        self.serial += 1
        self.held[self.serial] = (amount, label)
        return self.serial

    def release(self, token):
        if token not in self.held:
            raise AssertionError("paged activity owner released a charge twice")
        if self.fail_token == token:
            self.fail_token = None
            raise RuntimeError("injected exact activity pin retirement denial")
        if self.fail_release is not None and self.fail_release in self.held[token][1]:
            self.fail_release = None
            raise RuntimeError("injected paged activity owner retirement denial")
        del self.held[token]

    def hooks(self):
        return T.ResourceHooks(self.reserve, self.release)


class UltraTorchPagedStateTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.temporary = tempfile.TemporaryDirectory(prefix="omni-ultra-paged-state-")
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name).resolve()
        self.ledger = Ledger()
        self.pool = P.UltraPagePool(self.directory / "pages", "state:fixture", page_bytes=33,
            cache_bytes=99, batch_pages=8, resources=self.ledger.hooks())
        self.owners, self.readers = [], []
        self.addCleanup(self.cleanup)

    def cleanup(self):
        self.ledger.deny = self.ledger.fail_release = self.ledger.callback = None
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

    def owner(self, identity="state:owner", *, rows=2, columns=20, bias=True, matrix=None, paged=True):
        if matrix is None:
            matrix = self.reader(C.UltraConnectionMatrix.from_values(rows, columns,
                [1] * (rows * columns), [2] * (rows * columns)))
        companion = self.reader(C.UltraConnectionMatrix.from_values(1, matrix.rows,
            [0] * matrix.rows)) if bias else None
        value = U.UltraTorchMatrixOwner(identity, matrix, bias=companion, learning_rate=1,
            resources=self.ledger.hooks(), paged_state_pool=self.pool if paged else None)
        self.owners.append(value)
        return value

    @staticmethod
    def values(vector):
        return vector.values(0, len(vector))

    def test_opt_in_owns_actual_typed_integer_pages_and_bills_only_resident_controls(self):
        canonical = self.owner()
        self.assertEqual(canonical.activity_state_format, "paged-integer-v3")
        self.assertIs(canonical.paged_state_pool, self.pool)
        for value, dtype, limits, length in (
            (canonical._eligibility, "int16", (-32767, 32767), 40),
            (canonical._bias_eligibility, "int16", (-32767, 32767), 2),
            (canonical._row_stability, "uint8", (0, 15), 2),
            (canonical._bias_row_stability, "uint8", (0, 15), 1),
        ):
            self.assertIs(type(value), A.UltraPagedVector)
            self.assertEqual((value.dtype, value.value_range, len(value)), (dtype, limits, length))
        status = canonical.owned_payload_accounting()
        self.assertEqual(status["ownedPayloadBytes"], 16)
        self.assertEqual(status["residentEligibilityBytes"], 0)
        self.assertEqual(status["pagedPayloadBytes"], status["packedLearnedBytes"] + status["eligibilityBytes"] + 3)
        owner_charges = [amount for amount, label in self.ledger.calls if label == "Ultra Torch packed authority and integer eligibility"]
        self.assertEqual(owner_charges, [4112])

    def test_resident_default_and_version2_field_closure_remain_unchanged(self):
        canonical = self.owner(paged=False)
        state = canonical.get_extra_state()
        self.assertEqual(canonical.activity_state_format, "resident-int16-v2")
        self.assertEqual(state["version"], 2)
        self.assertEqual(set(state), U._FIELDS)
        self.assertIs(type(state["eligibility"]), bytes)

    def test_paged_credit_and_metaplasticity_match_actual_resident_owner_rule(self):
        for adaptive in (False, True):
            with self.subTest(adaptive=adaptive):
                paged = self.owner("state:paged:" + str(adaptive), rows=1, columns=2)
                reference = self.owner("state:reference:" + str(adaptive), rows=1, columns=2, paged=False)
                for current in (paged, reference):
                    current.configure_packed_stability(enabled=adaptive, strength=0.025)
                inputs = torch.tensor([[1., .5]])
                for _ in range(3):
                    for current in (paged, reference):
                        current.learn_from_gradient(inputs, torch.tensor([[.7]]), use_bias=True)
                self.assertEqual(paged.matrix.decode_tile(0, 1, 0, 2), reference.matrix.decode_tile(0, 1, 0, 2))
                self.assertEqual(self.values(paged._eligibility), tuple(reference._eligibility))
                self.assertEqual(self.values(paged._bias_eligibility), tuple(reference._bias_eligibility))
                self.assertEqual(self.values(paged._row_stability), tuple(reference._row_stability))
                self.assertEqual(paged._pending_stability_events, reference._pending_stability_events)

    def test_learning_uses_bounded_cow_pages_without_resident_array_credit_fallback(self):
        canonical = self.owner(rows=2, columns=40)
        with patch.object(U.UltraTorchMatrixOwner, "_credit_candidate", side_effect=AssertionError("resident array expansion")):
            canonical.learn_from_gradient(torch.ones((1, 40)), torch.full((1, 2), .25), use_bias=True)
        self.assertEqual(self.values(canonical._eligibility), (-256,) * 80)
        self.assertEqual(canonical.revision, 1)
        scratch = [size for size, label in self.ledger.calls if label == "Ultra atomic tensor-to-discrete local credit"]
        self.assertEqual(scratch, [8192 + 4096 * 512])
        self.assertLessEqual(self.pool.cached_bytes, self.pool.cache_bytes)

    def test_parallel_credit_addresses_permanent_slots_after_tombstones(self):
        matrix = self.reader(C.UltraConnectionMatrix.from_values(1, 1, [0]))
        for resistance in (0, 0, 2):
            matrix = matrix.with_parallel_contact(0, 0, sign=0, resistance=resistance)
            self.readers.append(matrix)
        matrix = matrix.without_parallel_contact(0)
        self.readers.append(matrix)
        canonical = self.owner(matrix=matrix, bias=False)
        self.assertEqual(len(canonical._eligibility), 4)  # One base plus ALL three slots.
        canonical.learn_from_gradient(torch.ones((1, 1)), torch.tensor([[-.5]]))
        self.assertEqual(self.values(canonical._eligibility), (512, 0, 512, 512))
        canonical.learn_from_gradient(torch.ones((1, 1)), torch.tensor([[-.5]]))
        self.assertEqual(self.values(canonical._eligibility), (0, 0, 0, 1024))
        self.assertEqual(canonical.matrix.parallel.slot(1), 1)
        self.assertEqual(canonical.matrix.parallel.locate(1)[1].weight, 1)

    def test_snapshot_is_explicit_version3_with_closed_page_leaves_and_bindings(self):
        canonical = self.owner()
        state = canonical.get_extra_state()
        self.assertEqual((state["format"], state["version"]), (H.FORMAT, 3))
        self.assertEqual(set(state), H.FIELDS)
        self.assertEqual(state["storage"]["owner_scope"], self.pool.owner_scope)
        self.assertEqual(state["eligibility"]["dtype"], "int16")
        self.assertEqual(state["row_stability"]["value_range"], (0, 15))
        self.assertIs(type(state["eligibility"]["pages"][0]["blob"]), S.VerifiedBlob)
        self.assertEqual(state["eligibility_binding"], H.binding(canonical.matrix))

    def test_actual_durable_snapshot_restore_and_fork_keep_pages_typed_and_independent(self):
        canonical = self.owner()
        canonical.learn_from_gradient(torch.ones((1, 20)), torch.full((1, 2), .25), use_bias=True)
        expected = self.values(canonical._eligibility)
        state = canonical.get_extra_state()
        with S.UltraStateStore(self.directory / "checkpoint", self.pool.owner_scope, chunk_bytes=16) as store:
            store.save(state, 0)
            canonical.learn_from_gradient(torch.ones((1, 20)), torch.full((1, 2), .25), use_bias=True)
            canonical.set_extra_state(store.load(lazy=True))
            self.assertEqual(self.values(canonical._eligibility), expected)
        fork = canonical.fork("state:fork")
        self.owners.append(fork)
        self.assertIs(fork.paged_state_pool, self.pool)
        self.assertIsNot(fork._eligibility, canonical._eligibility)
        fork.learn_from_gradient(torch.ones((1, 20)), torch.full((1, 2), .25), use_bias=True)
        self.assertEqual(self.values(canonical._eligibility), expected)
        self.assertNotEqual(self.values(fork._eligibility), expected)

    def test_restore_rejects_wrong_topology_dtype_range_scope_or_version_without_publication(self):
        canonical = self.owner()
        original = canonical.get_extra_state()
        signature = canonical.generation_signature()
        for modify in (
            lambda state: state.update(version=2),
            lambda state: state["storage"].update(owner_scope="foreign"),
            lambda state: state["eligibility"].update(dtype="uint8"),
            lambda state: state["row_stability"].update(value_range=(0, 255)),
            lambda state: state["eligibility"].update(length=39),
            lambda state: state["eligibility_binding"].update(topology_sha256="0" * 64),
        ):
            state = clone(original)
            modify(state)
            with self.assertRaises(ValueError):
                canonical.set_extra_state(state)
            self.assertEqual(canonical.generation_signature(), signature)

    def test_illegal_int16_storage_value_is_rejected_before_any_adoption(self):
        canonical = self.owner()
        state = canonical.get_extra_state()
        record = state["eligibility"]["pages"][0]
        raw = record["blob"].materialize()
        record["blob"] = struct.pack("<h", -32768) + raw[2:]
        record["sha256"] = hashlib.sha256(record["blob"]).hexdigest()
        before = canonical.generation_signature()
        with self.assertRaises(ValueError):
            canonical.set_extra_state(state)
        self.assertEqual(canonical.generation_signature(), before)

    def test_ram_or_disk_denial_during_staging_preserves_neural_and_credit_generation(self):
        canonical = self.owner()
        before = canonical.generation_signature()
        self.ledger.deny = "activity bounded dirty page"
        with self.assertRaises(MemoryError):
            canonical.learn_from_gradient(torch.ones((1, 20)), torch.full((1, 2), .25), use_bias=True)
        self.ledger.deny = None
        self.assertEqual(canonical.generation_signature(), before)
        self.assertEqual(self.values(canonical._eligibility), (0,) * 40)
        limit = self.pool.max_disk_bytes
        self.pool.max_disk_bytes = self.pool.disk_bytes
        with self.assertRaises(T.UltraTemporalPause):
            canonical.learn_from_gradient(torch.ones((1, 20)), torch.full((1, 2), .25), use_bias=True)
        self.pool.max_disk_bytes = limit
        self.assertEqual(canonical.generation_signature(), before)
        self.assertEqual(self.values(canonical._eligibility), (0,) * 40)

    def test_all_owner_transaction_pins_integer_history_and_can_rollback_without_array_expansion(self):
        canonical = self.owner()
        before = self.values(canonical._eligibility)
        transaction = O.UltraLearningTransaction((canonical,)).begin()
        canonical.learn_from_gradient(torch.ones((1, 20)), torch.full((1, 2), .25), use_bias=True)
        self.assertNotEqual(self.values(canonical._eligibility), before)
        transaction.discard()
        self.assertEqual(self.values(canonical._eligibility), before)
        self.assertEqual(canonical.revision, 0)
        rollback = [size for size, label in self.ledger.calls if label == "Ultra pre-reserved multi-owner learning rollback"]
        self.assertEqual(rollback, [8192])

    def test_paged_owner_requires_one_explicit_authorized_pool_and_no_implicit_resident_restore(self):
        resident = C.UltraConnectionMatrix.from_values(1, 1, [1])
        with self.assertRaises(ValueError):
            U.UltraTorchMatrixOwner("state:bad", resident, paged_state_pool=self.pool)
        canonical = self.owner()
        ordinary = self.owner("state:ordinary", paged=False)
        state = ordinary.get_extra_state()
        state["owner_id"] = canonical.owner_id
        with self.assertRaisesRegex(ValueError, "version3"):
            canonical.set_extra_state(state)
        state = canonical.get_extra_state()
        state["owner_id"] = ordinary.owner_id
        with self.assertRaises(ValueError):
            ordinary.set_extra_state(state)

    def test_late_row_candidate_failure_retires_staged_credit_without_adopting_anything(self):
        canonical = self.owner()
        before = canonical.generation_signature()
        initial_readers = self.pool.pinned_readers
        original = A.UltraPagedVectorCandidate.commit
        calls = []
        def failing(candidate):
            calls.append(candidate.dtype)
            if candidate.dtype == "uint8":
                raise MemoryError("injected row candidate refusal")
            return original(candidate)
        with patch.object(A.UltraPagedVectorCandidate, "commit", failing):
            with self.assertRaisesRegex(MemoryError, "row candidate"):
                canonical.learn_from_gradient(torch.ones((1, 20)), torch.full((1, 2), .25), use_bias=True)
        self.assertEqual(calls, ["int16", "uint8"])
        self.assertEqual(canonical.generation_signature(), before)
        self.assertEqual(self.pool.pinned_readers, initial_readers)
        self.assertEqual(self.values(canonical._eligibility), (0,) * 40)

    def test_committed_activity_stage_cleanup_is_not_neural_publication(self):
        canonical = self.owner()
        before = canonical.generation_signature()
        self.ledger.fail_release = "activity candidate metadata"
        with self.assertRaises(T.UltraTemporalCleanupError) as raised:
            canonical.learn_from_gradient(torch.ones((1, 20)), torch.full((1, 2), .25), use_bias=True)
        self.assertFalse(raised.exception.committed)
        self.assertEqual(canonical.generation_signature(), before)
        self.assertEqual(self.values(canonical._eligibility), (0,) * 40)
        self.pool.retry_cleanup()

    def test_old_credit_pin_retirement_error_preserves_published_generation(self):
        canonical = self.owner()
        old = canonical._eligibility
        self.ledger.fail_token = old._pin_owner.lease.lease.token
        projection = canonical.capture_projection()
        try:
            with self.assertRaises(T.UltraTemporalCleanupError) as raised:
                canonical.learn_from_gradient(torch.ones((1, 20)), torch.full((1, 2), .25),
                    snapshot=projection, use_bias=True)
            self.assertTrue(raised.exception.committed)
            self.assertIs(raised.exception.retirement_owner, canonical)
            self.assertEqual(canonical.revision, 1)
            self.assertIsNot(canonical._eligibility, old)
            self.assertGreater(canonical.pending_retirements, 0)
            canonical.retry_retired_leases()
            self.pool.retry_cleanup()
            self.assertEqual(self.values(canonical._eligibility), (-256,) * 40)
        finally:
            projection.close()

    def test_bias_pin_failure_retires_the_already_issued_matrix_reader(self):
        canonical = self.owner()
        self.assertIsNotNone(canonical.bias_matrix)
        before = self.pool.pinned_readers
        state = canonical.generation_signature()
        literal_pin = P.UltraPagedConnectionMatrix.pin
        witnesses = []
        refusal = MemoryError("decline only the second, bias reader")
        def pin(reader):
            if reader is canonical.bias_matrix: raise refusal
            self.assertIs(reader, canonical.matrix)
            borrowed = literal_pin(reader)
            witnesses.append(borrowed)
            return borrowed
        try:
            with patch.object(P.UltraPagedConnectionMatrix, "pin", pin):
                with self.assertRaises(MemoryError) as caught: canonical.capture_projection()
            self.assertIs(caught.exception, refusal)
            self.assertEqual(len(witnesses), 1)
            self.assertTrue(witnesses[0]._closed)
            self.assertEqual(self.pool.pinned_readers, before)
            self.assertEqual(canonical.generation_signature(), state)
            self.assertFalse(canonical.pending_retirements)
        finally:
            refusal.__traceback__ = None
            for reader in witnesses: reader.close()

    def test_constructor_discards_unassigned_activity_result_after_storage_cleanup_error(self):
        source = self.reader(C.UltraConnectionMatrix.from_values(1, 1, [1], [2]))
        before_readers = self.pool.pinned_readers
        self.ledger.fail_release = "paged packed transaction transfer scratch"
        with self.assertRaises(T.UltraTemporalCleanupError) as raised:
            U.UltraTorchMatrixOwner("state:failed-init", source, paged_state_pool=self.pool,
                                    resources=self.ledger.hooks())
        self.assertFalse(raised.exception.committed)
        self.assertEqual(self.pool.pinned_readers, before_readers)
        self.pool.retry_cleanup()
        self.assertEqual(source.contact(0, 0).weight, 2)


if __name__ == "__main__":
    unittest.main()
