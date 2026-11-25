"""Real isolated Ultra regional arrays and gates; no brain/app/provider work."""
from __future__ import annotations

import copy
import importlib
import math
from pathlib import Path
import random
import sys
import threading
import types
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "owned_ultra_coordination_fixture"
namespace = types.ModuleType(PACKAGE)
namespace.__path__ = [str(ROOT / "engine/omni_core")]
sys.modules[PACKAGE] = namespace
U = importlib.import_module(PACKAGE + ".ultra_coordination")
C = importlib.import_module(PACKAGE + ".ultra_cortex")
A = importlib.import_module(PACKAGE + ".acceleration")


def regions(names=("a", "b"), *, admit=None):
    return {name: C.UltraCorticalRegion("region:" + name, 2, seed=index + 3, admit=admit)
            for index, name in enumerate(names)}


def coordinator(names=("a", "b"), *, queue=1_000_000, work=10_000_000, workers=2, admit=None):
    return U.UltraRegionCoordinator("coordination:fixture", regions(names), queue_budget_bytes=queue,
        work_budget_bytes=work, worker_slots=workers, seed=14, admit=admit)


class UltraLearnedGateTests(unittest.TestCase):
    def test_outcomes_learn_signed_packed_gates_not_float_or_fixed_role_presets(self):
        gate = U.UltraLearnedGate("gate:sample", 3, seed=13)
        first = gate.capture()
        features = (1.0, 0.7, 0.2)
        initial = gate.evaluate(features)
        self.assertTrue(initial.recommended)
        for _ in range(25):
            gate = gate.trained(gate.evaluate(features), 0.0)
        self.assertFalse(gate.evaluate(features).recommended)
        self.assertLess(gate.evaluate(features).probability, initial.probability)
        self.assertNotEqual(first["matrix"], gate.capture()["matrix"])
        self.assertIsInstance(gate.capture()["matrix"]["signs"], bytes)
        self.assertEqual(gate.inventory()["creditBytes"], 6)

    def test_gate_updates_are_private_and_delayed_owned_feedback_remains_creditable(self):
        source = U.UltraLearnedGate("gate:delayed", 2)
        original = source.capture()
        old = source.evaluate((1.0, 0.8))
        replacement = source.trained(old, 0.0)
        replacement = replacement.trained(old, 0.0)
        self.assertEqual(source.capture(), original)
        self.assertEqual(replacement.revision, 2)
        foreign = U.UltraLearnedGate("foreign", 2).evaluate((1.0, 0.8))
        with self.assertRaisesRegex(ValueError, "authority"):
            source.trained(foreign, 1.0)

    def test_action_gate_never_authorizes_execution_and_restores_all_credit(self):
        gate = U.UltraLearnedGate("gate:action", 4, purpose="action", seed=17)
        for _ in range(5):
            evaluation = gate.evaluate((1.0, 0.2, -0.5, 0.8))
            self.assertFalse(evaluation.authorizes_execution)
            gate = gate.trained(evaluation, 0.2)
        restored = U.UltraLearnedGate.from_snapshot(gate.capture(), owner_id="gate:action")
        self.assertEqual(gate.capture(), restored.capture())
        self.assertEqual(gate.evaluate((1.0, -0.1, 0.4, 0.2)), restored.evaluate((1.0, -0.1, 0.4, 0.2)))

    def test_invalid_gate_outcome_and_snapshot_do_not_mutate_source(self):
        gate = U.UltraLearnedGate("gate:valid", 2)
        original = gate.capture()
        for target in (float("nan"), -0.1, 1.1, True):
            with self.assertRaises(ValueError):
                gate.trained(gate.evaluate((1.0, 0.1)), target)
        bad = copy.deepcopy(original)
        bad["credit"] = b"\xff\x7f\x00\x00"
        with self.assertRaises(ValueError):
            U.UltraLearnedGate.from_snapshot(bad, owner_id="gate:valid")
        self.assertEqual(gate.capture(), original)


class UltraCoordinationTests(unittest.TestCase):
    def test_all_regions_can_overlap_without_fixed_top_k_or_global_rng_effects(self):
        before = random.getstate()
        owner = coordinator(("a", "b", "c", "d"), workers=4)
        ids = tuple(owner.enqueue(name, [0.7, 0.2]) for name in ("a", "b", "c", "d"))
        boundary = owner.advance()
        self.assertEqual(boundary.completed, ids)
        self.assertEqual(boundary.concurrency, 4)
        self.assertEqual(boundary.gated, ())
        self.assertEqual(len(boundary.outputs), 4)
        self.assertEqual(before, random.getstate())

    def test_constructor_owns_real_detached_regions(self):
        supplied = regions(("a",))
        original = supplied["a"].capture()
        owner = U.UltraRegionCoordinator("own", supplied, queue_budget_bytes=10_000,
                                        work_budget_bytes=100_000, worker_slots=1)
        owner.enqueue("a", [0.7, 0.3])
        owner.advance()
        self.assertEqual(supplied["a"].capture(), original)
        self.assertNotEqual(owner.capture()["regions"]["a"], original)

    def test_gate_can_learn_content_patterns_with_identical_energy_not_just_summary_statistics(self):
        owner = coordinator(("a",))
        first = owner.enqueue("a", [0.7, 0.0])
        second = owner.enqueue("a", [0.0, 0.7])
        left = owner._features(owner._events[first], 1.0)
        right = owner._features(owner._events[second], 1.0)
        self.assertEqual(left[:6], right[:6])
        self.assertNotEqual(left, right)
        gate = owner._gates["a"]
        for _ in range(90):
            gate = gate.trained(gate.evaluate(left), 1.0)
            gate = gate.trained(gate.evaluate(right), 0.0)
        self.assertTrue(gate.evaluate(left).recommended)
        self.assertFalse(gate.evaluate(right).recommended)

    def test_dependencies_wait_for_a_committed_previous_boundary(self):
        owner = coordinator()
        first = owner.enqueue("a", [0.4, 0.5])
        second = owner.enqueue("b", [0.2, 0.3], dependencies=(first,))
        one = owner.advance()
        self.assertEqual(one.completed, (first,))
        self.assertEqual(one.blocked, (second,))
        two = owner.advance()
        self.assertEqual(two.completed, (second,))
        self.assertEqual(owner.capture()["completed"], ((0, 1),))

    def test_multiple_same_region_events_retain_stable_due_order_without_dropping(self):
        owner = coordinator(("a",))
        later = owner.enqueue("a", [0.1, 0.4], due_at=4.0)
        sooner = owner.enqueue("a", [0.7, 0.2], due_at=1.0)
        self.assertEqual(owner.advance().completed, (sooner,))
        self.assertEqual([item["ordinal"] for item in owner.capture()["events"]], [later])
        self.assertEqual(owner.advance(internal_delta=3).completed, (later,))

    def test_gate_closure_skips_calculation_preserves_pending_input_then_can_relearn(self):
        owner = coordinator(("a",))
        closed_event = None
        for _ in range(30):
            if not owner.inventory()["pendingEvents"]:
                owner.enqueue("a", [0.3, 0.6])
            boundary = owner.advance()
            receipt = boundary.receipts[0]
            owner.learn_gates([U.ActivationFeedback(receipt.event_id, receipt.boundary, 0.0)])
            if boundary.gated:
                closed_event = boundary.gated[0]
                break
        self.assertIsNotNone(closed_event)
        before = owner.capture()["regions"]["a"]
        last_update = owner.capture()["last_updated"]["a"]
        for _ in range(4):
            boundary = owner.advance(internal_delta=2)
            self.assertEqual(boundary.gated, (closed_event,))
            self.assertEqual(owner.capture()["regions"]["a"], before)
            self.assertEqual(owner.capture()["last_updated"]["a"], last_update)
            self.assertEqual(owner.capture()["events"][0]["ordinal"], closed_event)
        for _ in range(30):
            boundary = owner.advance()
            receipt = boundary.receipts[0]
            owner.learn_gates([U.ActivationFeedback(receipt.event_id, receipt.boundary, 1.0)])
            if boundary.completed:
                break
        self.assertEqual(boundary.completed, (closed_event,))
        cell = owner._regions["a"].cells["IV"].frontier()
        self.assertEqual(cell["delta"], boundary.logical_time - last_update)

    def test_late_gate_outcomes_and_duplicate_or_replaced_receipts(self):
        owner = coordinator(("a",))
        owner.enqueue("a", [0.2, 0.8])
        first = owner.advance().receipts[0]
        owner.enqueue("a", [0.3, 0.6])
        second = owner.advance().receipts[0]
        owner.learn_gates([U.ActivationFeedback(first.event_id, first.boundary, 0.0)])
        owner.learn_gates([U.ActivationFeedback(second.event_id, second.boundary, 0.0)])
        before = owner.capture()
        with self.assertRaisesRegex(ValueError, "stale"):
            owner.learn_gates([U.ActivationFeedback(first.event_id, first.boundary, 0.0)])
        self.assertEqual(before, owner.capture())

    def test_every_uncredited_gated_decision_survives_and_same_region_batch_credit_is_ordered(self):
        owner = coordinator(("a",))
        for _ in range(30):
            if not owner.inventory()["pendingEvents"]:
                owner.enqueue("a", [0.3, 0.6])
            boundary = owner.advance()
            receipt = boundary.receipts[0]
            owner.learn_gates([U.ActivationFeedback(receipt.event_id, receipt.boundary, 0.0)])
            if boundary.gated:
                break
        retained = []
        for _ in range(4):
            boundary = owner.advance()
            self.assertTrue(boundary.gated)
            retained.append(boundary.receipts[0])
        saved = owner.capture()
        recorded = {(item["event_id"], item["boundary"]) for item in saved["receipts"]}
        self.assertTrue({(item.event_id, item.boundary) for item in retained}.issubset(recorded))
        before_revision = saved["gates"]["a"]["revision"]
        owner.learn_gates([U.ActivationFeedback(item.event_id, item.boundary, 0.25) for item in reversed(retained)])
        self.assertEqual(owner.capture()["gates"]["a"]["revision"], before_revision + 4)
        self.assertEqual(owner.inventory()["uncreditedGateReceipts"], 0)
        self.assertEqual(owner.inventory()["pendingEvents"], 1)

    def test_bad_last_gate_outcome_rolls_back_the_entire_feedback_transaction(self):
        owner = coordinator()
        for name in ("a", "b"):
            owner.enqueue(name, [0.2, 0.5])
        receipts = owner.advance().receipts
        before = owner.capture()
        feedback = [U.ActivationFeedback(receipts[0].event_id, receipts[0].boundary, 0.0),
                    U.ActivationFeedback(receipts[1].event_id, receipts[1].boundary, 1.5)]
        with self.assertRaises(ValueError):
            owner.learn_gates(feedback)
        self.assertEqual(owner.capture(), before)

    def test_uncredited_learning_receipts_apply_real_queue_pressure_instead_of_eviction(self):
        owner = coordinator(("a",), queue=1000)
        saved_receipts = []
        for _ in range(2):
            owner.enqueue("a", [0.2, 0.5])
            saved_receipts.append(owner.advance().receipts[0])
        before = owner.capture()
        with self.assertRaises(U.UltraCoordinationPause):
            owner.enqueue("a", [0.1, 0.5])
        self.assertEqual(before, owner.capture())
        owner.learn_gates([U.ActivationFeedback(item.event_id, item.boundary, 1.0) for item in saved_receipts])
        self.assertEqual(owner.enqueue("a", [0.1, 0.5]), 2)

    def test_declared_resource_budget_changes_concurrency_not_selected_coverage(self):
        supplied = regions()
        each = supplied["a"].inventory()["numericPayloadBytes"]
        serial = U.UltraRegionCoordinator("budget", supplied, queue_budget_bytes=1_000_000,
                                         work_budget_bytes=3 * each, worker_slots=2, seed=9)
        parallel = U.UltraRegionCoordinator("budget", supplied, queue_budget_bytes=1_000_000,
                                           work_budget_bytes=4 * each, worker_slots=2, seed=9)
        for owner in (serial, parallel):
            for name in ("a", "b"):
                owner.enqueue(name, [0.6, 0.3])
        left, right = serial.advance(), parallel.advance()
        self.assertEqual((left.concurrency, right.concurrency), (1, 2))
        self.assertEqual(left.completed, right.completed)
        self.assertEqual(left.outputs, right.outputs)
        self.assertEqual(serial.capture()["regions"], parallel.capture()["regions"])

    def test_actual_independent_cortex_transitions_execute_concurrently(self):
        enabled = False
        barrier = threading.Barrier(2)
        workers = set()
        lock = threading.Lock()
        def admit(_amount, label):
            if enabled and label == "Ultra cortical next boundary":
                with lock:
                    workers.add(threading.get_ident())
                barrier.wait(timeout=3)
            return lambda: None
        supplied = regions(admit=admit)
        owner = U.UltraRegionCoordinator("threads", supplied, queue_budget_bytes=1_000_000,
                                        work_budget_bytes=1_000_000, worker_slots=2)
        owner.enqueue("a", [0.6, 0.1])
        owner.enqueue("b", [0.4, 0.7])
        enabled = True
        self.assertEqual(owner.advance().concurrency, 2)
        self.assertEqual(len(workers), 2)

    def test_acceleration_off_keeps_legacy_selected_work_and_state_unchanged(self):
        parallel, serial = coordinator(), coordinator()
        for owner in (parallel, serial):
            self.addCleanup(owner.close)
            owner.enqueue("a", [0.6, 0.3])
            owner.enqueue("b", [0.4, 0.7])
        with A.acceleration_scope(True):
            ahead = parallel.advance()
        with A.acceleration_scope(False), \
                patch.object(U, "ThreadPoolExecutor", side_effect=AssertionError("Off must not start role workers")):
            ordinary = serial.advance()
        self.assertEqual((ahead.concurrency, ordinary.concurrency), (2, 1))
        self.assertEqual((ahead.completed, ahead.outputs), (ordinary.completed, ordinary.outputs))
        self.assertEqual(parallel.capture(), serial.capture())

    def test_work_queue_and_external_admission_pause_without_partial_state(self):
        too_small = coordinator(work=1)
        too_small.enqueue("a", [0.3, 0.5])
        before = too_small.capture()
        with self.assertRaises(U.UltraCoordinationPause):
            too_small.advance()
        self.assertEqual(before, too_small.capture())
        tiny_queue = coordinator(queue=20)
        before = tiny_queue.capture()
        with self.assertRaises(U.UltraCoordinationPause):
            tiny_queue.enqueue("a", [0.3, 0.5])
        self.assertEqual(before, tiny_queue.capture())
        denied = False
        releases = []
        def admit(_amount, _label):
            if denied:
                raise MemoryError("allocation is paused")
            releases.append(False)
            slot = len(releases) - 1
            return lambda: releases.__setitem__(slot, True)
        owner = coordinator(admit=admit)
        owner.enqueue("a", [0.3, 0.5])
        before = owner.capture()
        denied = True
        with self.assertRaises(MemoryError):
            owner.advance()
        self.assertEqual(before, owner.capture())
        owner.close()
        self.assertTrue(all(releases))

    def test_one_failed_worker_rolls_back_regions_receipts_clock_and_acknowledgments(self):
        denied = False
        def fail_on_advance(_amount, label):
            if denied and label == "Ultra cortical next boundary":
                raise MemoryError("worker lost admission")
            return lambda: None
        supplied = regions()
        supplied["b"] = C.UltraCorticalRegion("region:b", 2, seed=4, admit=fail_on_advance)
        owner = U.UltraRegionCoordinator("worker-fail", supplied, queue_budget_bytes=1_000_000,
                                        work_budget_bytes=1_000_000, worker_slots=2)
        owner.enqueue("a", [0.6, 0.1])
        owner.enqueue("b", [0.4, 0.7])
        before = owner.capture()
        denied = True
        with self.assertRaisesRegex(MemoryError, "worker lost"):
            owner.advance()
        self.assertEqual(before, owner.capture())

    def test_snapshot_resume_includes_delayed_events_dependencies_and_gate_credit(self):
        owner = coordinator()
        first = owner.enqueue("a", [0.4, 0.6], best_pick=True, branch_inputs=([0.9, 0.1], [0.1, 0.8]))
        owner.enqueue("b", [0.2, 0.9], dependencies=(first,), due_at=3.0)
        receipt = owner.advance().receipts[0]
        owner.learn_gates([U.ActivationFeedback(receipt.event_id, receipt.boundary, 0.25)])
        checkpoint = owner.capture()
        expected = owner.advance(internal_delta=2)
        expected_state = owner.capture()
        owner.restore(checkpoint)
        self.assertEqual(owner.advance(internal_delta=2), expected)
        self.assertEqual(owner.capture(), expected_state)

    def test_fork_isolates_pending_vectors_gates_and_real_cortical_learning(self):
        owner = coordinator()
        owner.enqueue("a", [0.4, 0.6])
        owner.advance()
        owner.enqueue("b", [0.2, 0.9], due_at=2.0)
        before = owner.capture()
        branch = owner.fork()
        self.assertEqual(branch.capture(), before)
        branch.advance()
        branch.learn_regions({"a": [0.7, 0.3], "b": [0.9, 0.8]})
        self.assertEqual(owner.capture(), before)
        self.assertNotEqual(branch.capture(), before)

    def test_restore_validation_is_complete_and_atomic(self):
        owner = coordinator()
        owner.enqueue("a", [0.4, 0.6])
        owner.enqueue("b", [0.2, 0.9], due_at=2.0)
        owner.advance()
        valid = owner.capture()
        corruptions = []
        missing = copy.deepcopy(valid)
        missing["events"] = []
        corruptions.append(missing)
        bad = copy.deepcopy(valid)
        bad["completed"] = ((0, 1),)
        corruptions.append(bad)
        bad = copy.deepcopy(valid)
        bad["last_updated"]["a"] = 99.0
        corruptions.append(bad)
        bad = copy.deepcopy(valid)
        bad["events"][0]["dependencies"] = (1,)
        corruptions.append(bad)
        bad = copy.deepcopy(valid)
        bad["gates"]["b"]["owner"] = "foreign"
        corruptions.append(bad)
        bad = copy.deepcopy(valid)
        bad["regions"]["b"]["connections"]["VI>VI"]["signs"] = b""
        corruptions.append(bad)
        for malformed in corruptions:
            with self.assertRaises(ValueError):
                owner.restore(malformed)
            self.assertEqual(valid, owner.capture())

    def test_owner_hashes_do_not_alias_long_region_keys(self):
        prefix = "r" * 100
        keys = (prefix + "a", prefix + "b")
        owner = coordinator(keys)
        saved = owner.capture()
        self.assertNotEqual(saved["gates"][keys[0]]["owner"], saved["gates"][keys[1]]["owner"])

    def test_restored_growth_requires_new_persistent_admission_before_staging(self):
        owner = coordinator(("a",))
        grown = regions(("a",))
        key = ("I", "II")
        replacement = grown["a"].connections[key].with_parallel_contact(0, 0, sign=1, strength=7)
        grown["a"].replace_connections({key: replacement}, expected_revision=grown["a"].revision)
        source = U.UltraRegionCoordinator("coordination:fixture", grown, queue_budget_bytes=1_000_000,
                                         work_budget_bytes=10_000_000, worker_slots=2, seed=14)
        snapshot = source.capture()
        before = owner.capture()
        with self.assertRaisesRegex(U.UltraCoordinationPause, "persistent owner capacity"):
            owner.restore(snapshot)
        self.assertEqual(owner.capture(), before)

    def test_saved_byte_inventory_includes_sparse_parallel_credit_records(self):
        region = regions(("a",))["a"]
        snapshot = region.capture()
        base = U.UltraRegionCoordinator._saved_region_bytes(snapshot, 2)
        self.assertEqual(base, region.inventory()["numericPayloadBytes"])
        snapshot["parallelEligibility"] = {"I>II": ((0, 300), (5, -80))}
        self.assertEqual(U.UltraRegionCoordinator._saved_region_bytes(snapshot, 2), base + 20)

    def test_reentrant_admission_cannot_enqueue_during_a_boundary(self):
        reference = [None]
        def admit(_amount, label):
            if reference[0] is not None and label == "Ultra independent regional boundary":
                reference[0].enqueue("a", [0.3, 0.2])
            return lambda: None
        owner = coordinator(("a",), admit=admit)
        reference[0] = owner
        owner.enqueue("a", [0.2, 0.8])
        before = owner.capture()
        with self.assertRaisesRegex(RuntimeError, "active transaction"):
            owner.advance()
        self.assertEqual(before, owner.capture())

    def test_validation_reentrancy_and_inventory_boundaries(self):
        owner = coordinator()
        before = owner.capture()
        for operation in (lambda: owner.enqueue("unknown", [0, 0]),
                          lambda: owner.enqueue("a", [True, 0]),
                          lambda: owner.enqueue("a", [0, 0], dependencies=(0,)),
                          lambda: owner.advance(internal_delta=0)):
            with self.assertRaises(ValueError):
                operation()
            self.assertEqual(before, owner.capture())
        owner.enqueue("a", [0.2, 0.8])
        owner.advance()
        inventory = owner.inventory()
        self.assertEqual(inventory["pendingEvents"], 0)
        self.assertEqual(inventory["uncreditedGateReceipts"], 1)
        self.assertLessEqual(inventory["queueAllowanceUsed"], inventory["queueBudgetBytes"])
        self.assertEqual(inventory["reservedPersistentAllowance"], inventory["queueBudgetBytes"]
                         + inventory["regionPayloadBytes"] + inventory["gateOwnedPayloadBytes"]
                         + inventory["coordinatorMetadataAllowance"])
        self.assertFalse(inventory["processRssMeasured"])
        self.assertFalse(inventory["nativeHostIntegrationComplete"])
        owner.close()
        owner.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            owner.capture()


if __name__ == "__main__":
    unittest.main()
