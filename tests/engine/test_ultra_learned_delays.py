"""Learned temporal alignment and composite admission; inert stdlib fixtures."""
from __future__ import annotations

import copy
import hashlib
import importlib
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "owned_ultra_learned_delays_contract"
package = types.ModuleType(PACKAGE)
package.__path__ = [str(ROOT / "engine/omni_core")]
sys.modules[PACKAGE] = package
D = importlib.import_module(PACKAGE + ".ultra_learned_delays")
T = importlib.import_module(PACKAGE + ".ultra_temporal")


class Pressure(RuntimeError): pass


class Ledger:
    def __init__(self):
        self.held, self.calls, self.next, self.fail_on, self.probe = {}, 0, 0, None, None
        self.purposes, self.fail_reserve_purpose, self.fail_release_purposes, self.release_probe = {}, None, set(), None

    def reserve(self, size, purpose):
        self.calls += 1
        if self.probe is not None:
            self.probe(purpose)
        if purpose == self.fail_reserve_purpose:
            self.fail_reserve_purpose = None
            raise Pressure("inert allocation refusal")
        if self.calls == self.fail_on:
            raise Pressure("inert allocation refusal")
        token = self.next; self.next += 1
        self.held[token] = size
        self.purposes[token] = purpose
        return token

    def release(self, token):
        if token not in self.held: raise AssertionError("lease released twice")
        purpose = self.purposes[token]
        if self.release_probe is not None:
            self.release_probe(purpose)
        if purpose in self.fail_release_purposes:
            self.fail_release_purposes.remove(purpose)
            raise RuntimeError("inert failure-atomic release refusal")
        del self.held[token]

    def hooks(self): return T.ResourceHooks(self.reserve, self.release)


def source(identity, *, activity=1, provenance="executed"):
    return D.TransmissionInput(identity, identity.encode("ascii"), activity, "fixture:source/" + identity, provenance)


def outcome(identity, event_id, received_at, *, state=1, provenance="executed"):
    return D.DelayOutcome(identity, event_id, received_at, state, "fixture:receiver/" + identity, provenance)


def owner(ledger=None, **settings):
    return D.UltraLearnedDelays("brain/region/stream", resources=None if ledger is None else ledger.hooks(), **settings)


def commit(controller, admission):
    return D.DeliveryCommit(controller.owner_id, admission.source_event_id, admission.event.ordinal,
        admission.event.ordinal, hashlib.sha256(admission.event.payload).hexdigest())


class LearnedDelayCases(unittest.TestCase):
    def test_wrong_lag_learns_from_timestamped_source_and_real_receiving_target(self):
        controller = owner()
        self.addCleanup(controller.close)
        admissions = []
        # A deterministic executed digital fixture emits a receiving event
        # three logical units after its source. No requested delay is passed.
        def receiving_fixture(source_time, activity):
            return source_time + 3, activity
        for index in range(20):
            pre_time = index * 10
            event_id = "pulse-" + str(index)
            admissions.append(controller.forward("input-to-receiver", source(event_id), pre_time))
            received_at, state = receiving_fixture(pre_time, 1)
            receipt = controller.learn(outcome("measured-" + str(index), event_id, received_at, state=state))
            self.assertEqual(receipt.status, "learned")
        self.assertEqual(controller.delay_for("input-to-receiver"), 3)
        next_event = controller.forward("input-to-receiver", source("next"), 500)
        self.assertEqual(next_event.event.due_at, 503)
        # Learning does not rewrite the due time or acknowledge old work.
        self.assertEqual(admissions[0].event.due_at, 0)
        self.assertEqual(controller.peek_due(500), admissions[0].event)
        self.assertEqual(controller.pending_count, 21)

    def test_learning_can_reverse_a_previously_learned_lag(self):
        controller = owner()
        self.addCleanup(controller.close)
        for ordinal in range(60):
            pre = ordinal * 10
            identity = str(ordinal)
            controller.forward("path", source(identity), pre)
            controller.learn(outcome("o" + identity, identity, pre + (4 if ordinal < 20 else 1)))
        self.assertEqual(controller.delay_for("path"), 1)

    def test_prediction_imagination_or_zero_signal_does_not_forge_measured_learning(self):
        controller = owner()
        self.addCleanup(controller.close)
        for ordinal, (pre_kind, post_kind, state, expected) in enumerate((("prediction", "executed", 1, "unobserved"),
                ("executed", "imagination", 1, "unobserved"), ("observed", "observed", 0, "no_signal"))):
            identity = str(ordinal)
            controller.forward("path", source(identity, provenance=pre_kind), ordinal * 10)
            receipt = controller.learn(outcome("o" + identity, identity, ordinal * 10 + 20, state=state, provenance=post_kind))
            self.assertEqual(receipt.status, expected)
        self.assertEqual(controller.delay_for("path"), 0)
        self.assertEqual(controller.snapshot()["pathways"][0]["evidence_count"], 0)

    def test_only_activated_pathways_allocate_delay_state(self):
        ledger = Ledger()
        controller = owner(ledger, max_pathways=100000)
        self.addCleanup(controller.close)
        self.assertEqual(controller.snapshot()["pathways"], [])
        controller.forward("one-active-path", source("a"), 0)
        self.assertEqual(len(controller.snapshot()["pathways"]), 1)
        self.assertEqual(len(controller.snapshot()["pathways"][0]["code"]), 4)
        self.assertEqual(controller.delay_for("never-active"), 0)
        self.assertEqual(len(controller.snapshot()["pathways"]), 1)
        self.assertEqual(controller.retained_bytes, sum(ledger.held.values()))

    def test_input_and_outcome_retries_are_exact_and_idempotent(self):
        controller = owner()
        self.addCleanup(controller.close)
        first = controller.forward("path", source("a"), 0)
        duplicate = controller.forward("path", source("a"), 0)
        self.assertTrue(duplicate.duplicate)
        self.assertEqual(first.event, duplicate.event)
        receipt = controller.learn(outcome("o", "a", 3))
        before = controller.snapshot()
        self.assertIs(controller.learn(outcome("o", "a", 3)), receipt)
        self.assertEqual(controller.snapshot(), before)
        with self.assertRaises(ValueError): controller.forward("path", source("a", activity=2), 0)
        with self.assertRaises(ValueError): controller.learn(outcome("o", "a", 4))

    def test_every_forward_admission_failure_preserves_root_queue_and_next_identity(self):
        for delta in range(1, 6):
            ledger = Ledger()
            controller = owner(ledger)
            self.addCleanup(controller.close)
            before, held = controller.snapshot(), dict(ledger.held)
            ledger.fail_on = ledger.calls + delta
            with self.assertRaises(Pressure): controller.forward("path", source("a"), 0)
            self.assertEqual(controller.snapshot(), before)
            self.assertEqual(ledger.held, held)
            ledger.fail_on = None
            self.assertEqual(controller.forward("path", source("a"), 0).event.ordinal, 0)

    def test_learning_pressure_does_not_consume_outcome_or_change_delay(self):
        for delta in (1, 2):
            ledger = Ledger()
            controller = owner(ledger)
            self.addCleanup(controller.close)
            controller.forward("path", source("a"), 0)
            before, held = controller.snapshot(), dict(ledger.held)
            ledger.fail_on = ledger.calls + delta
            with self.assertRaises(Pressure): controller.learn(outcome("o", "a", 30))
            self.assertEqual(controller.snapshot(), before)
            self.assertEqual(ledger.held, held)
            ledger.fail_on = None
            controller.learn(outcome("o", "a", 30))
            self.assertGreater(controller.delay_for("path"), 0)

    def test_capacity_limits_pause_without_discarding_source_or_queue_work(self):
        controller = owner(max_history=1)
        self.addCleanup(controller.close)
        admission = controller.forward("path", source("a"), 0)
        before = controller.snapshot()
        with self.assertRaises(T.UltraTemporalPause): controller.forward("path", source("b"), 1)
        self.assertEqual(controller.snapshot(), before)
        self.assertEqual(controller.peek_due(1), admission.event)

    def test_acknowledgment_requires_committed_owner_receipt_and_keeps_identity_after_delivery(self):
        controller = owner()
        self.addCleanup(controller.close)
        first = controller.forward("path", source("a"), 0)
        second = controller.forward("path", source("b"), 1)
        before = controller.snapshot()
        with self.assertRaises(ValueError): controller.acknowledge_applied(None)
        with self.assertRaises(ValueError): controller.acknowledge_applied(commit(controller, second))
        self.assertEqual(controller.snapshot(), before)
        applied = commit(controller, first)
        controller.acknowledge_applied(applied)
        controller.acknowledge_applied(applied)
        self.assertEqual(controller.pending_count, 1)
        self.assertTrue(controller.forward("path", source("a"), 0).duplicate)

    def test_resource_reentry_cannot_admit_learn_ack_or_close_inside_mutation(self):
        ledger = Ledger()
        controller = owner(ledger)
        self.addCleanup(controller.close)
        first = controller.forward("path", source("first"), 0)
        attempts = []
        def probe(_purpose):
            for action in (lambda: controller.forward("other", source("intruder"), 1),
                    lambda: controller.learn(outcome("bad", "first", 3)),
                    lambda: controller.acknowledge_applied(commit(controller, first)), controller.close):
                with self.assertRaises(RuntimeError): action()
                attempts.append(True)
        ledger.probe = probe
        controller.forward("path", source("second"), 1)
        ledger.probe = None
        self.assertTrue(attempts)
        self.assertEqual(controller.pending_count, 2)
        self.assertEqual(controller.snapshot()["queue"]["next_ordinal"], 2)

    def test_snapshot_restore_and_fork_preserve_learning_queue_history_and_independence(self):
        ledger = Ledger()
        controller = owner(ledger)
        self.addCleanup(controller.close)
        first = controller.forward("path", source("a"), 0)
        controller.learn(outcome("o", "a", 5))
        controller.acknowledge_applied(commit(controller, first))
        controller.forward("path", source("b"), 10)
        saved = controller.snapshot()
        restored = D.UltraLearnedDelays.restore(saved, owner_id=controller.owner_id)
        self.addCleanup(restored.close)
        self.assertEqual(restored.snapshot(), saved)
        forked = controller.fork("brain/region/stream/branch")
        self.addCleanup(forked.close)
        self.assertEqual(forked.delay_for("path"), controller.delay_for("path"))
        self.assertEqual(forked.pending_count, controller.pending_count)
        forked.learn(outcome("new-outcome", "b", 20))
        self.assertEqual(controller.snapshot(), saved)
        self.assertGreater(sum(ledger.held.values()), controller.retained_bytes)

    def test_restore_requires_saved_code_and_eligibility_to_follow_recorded_learning(self):
        controller = owner()
        self.addCleanup(controller.close)
        controller.forward("path", source("a"), 0)
        controller.learn(outcome("o", "a", 3))
        saved = controller.snapshot()
        changes = (lambda state: state["pathways"][0].update(code=b"\x20\x00\x00\x00"),
            lambda state: state["pathways"][0].update(eligibility=0.25),
            lambda state: state["outcomes"][0]["receipt"].update(learned_code=5))
        for change in changes:
            corrupt, ledger = copy.deepcopy(saved), Ledger()
            change(corrupt)
            with self.assertRaisesRegex(ValueError, "closure"):
                D.UltraLearnedDelays.restore(corrupt, owner_id=controller.owner_id, resources=ledger.hooks())
            self.assertEqual(ledger.held, {})

    def test_fork_uses_parent_resource_policy_and_failure_preserves_parent(self):
        ledger = Ledger(); controller = owner(ledger)
        self.addCleanup(controller.close)
        controller.forward("path", source("a"), 0)
        before, held = controller.snapshot(), dict(ledger.held)
        ledger.fail_on = ledger.calls + 2  # Fork staging passes; child owner admission fails.
        with self.assertRaises(Pressure): controller.fork("private-branch")
        self.assertEqual(controller.snapshot(), before)
        self.assertEqual(ledger.held, held)

    def test_unrepresentable_timing_and_invalid_outcomes_never_consume_identity(self):
        controller = owner()
        self.addCleanup(controller.close)
        controller.forward("path", source("a"), 10)
        before = controller.snapshot()
        with self.assertRaises(ValueError): controller.learn(outcome("bad", "a", 9))
        with self.assertRaises(T.UltraTemporalPause): controller.learn(outcome("huge", "a", 1e30))
        with self.assertRaises(ValueError): controller.learn(outcome("missing", "unknown", 13))
        self.assertEqual(controller.snapshot(), before)
        controller.learn(outcome("good", "a", 40))
        before = controller.snapshot()
        with self.assertRaises(T.UltraTemporalPause): controller.forward("path", source("too-large-clock"), 1e100)
        self.assertEqual(controller.snapshot(), before)

    def test_restore_closure_corruption_and_pressure_release_every_acquired_lease(self):
        controller = owner()
        self.addCleanup(controller.close)
        controller.forward("path", source("a"), 0)
        controller.learn(outcome("o", "a", 3))
        saved = controller.snapshot()
        changes = (lambda state: state.update(owner_id="foreign"), lambda state: state["history"][0].update(ordinal=1),
            lambda state: state["history"][0].update(due_at=9), lambda state: state["pathways"][0].update(code=b"x"),
            lambda state: state["pathways"][0].update(evidence_count=9),
            lambda state: state["queue"]["events"][0]["payload"].update(sha256="0" * 64))
        for change in changes:
            corrupt, ledger = copy.deepcopy(saved), Ledger()
            change(corrupt)
            with self.assertRaises(ValueError):
                D.UltraLearnedDelays.restore(corrupt, owner_id=controller.owner_id, resources=ledger.hooks())
            self.assertEqual(ledger.held, {})
        for delta in range(1, 8):
            ledger = Ledger(); ledger.fail_on = delta
            with self.assertRaises(Pressure):
                D.UltraLearnedDelays.restore(saved, owner_id=controller.owner_id, resources=ledger.hooks())
            self.assertEqual(ledger.held, {})


class CompositeQueueCases(unittest.TestCase):
    def queue(self, ledger):
        queue = T.UltraDelayedEventQueue("owned", max_events=8, max_bytes=10000, resources=ledger.hooks())
        self.addCleanup(queue.close)
        return queue

    def test_partial_owner_publication_failure_rolls_back_both_roots_and_leases(self):
        ledger = Ledger(); queue = self.queue(ledger)
        first = queue.schedule("path", b"first", due_at=5)
        before, held = queue.snapshot(), dict(ledger.held)
        holder = {"root": "old"}
        def prepare(_event):
            def publish():
                holder["root"] = "new"
                raise RuntimeError("inert publication fault")
            return T.QueueAdmissionParticipant(publish, lambda: holder.update(root="old"))
        with self.assertRaises(RuntimeError):
            queue.schedule_composite("path", b"second", due_at=1, prepare=prepare)
        self.assertEqual(holder["root"], "old")
        self.assertEqual(queue.snapshot(), before)
        self.assertEqual(ledger.held, held)
        self.assertEqual(queue.peek_due(5), first)

    def test_staged_heap_failure_never_mutates_live_index_or_consumes_identity(self):
        ledger = Ledger(); queue = self.queue(ledger)
        queue.schedule("path", b"first", due_at=5)
        before, held = queue.snapshot(), dict(ledger.held)
        push = T.heapq.heappush
        def mutate_staged_then_fail(heap, entry):
            push(heap, entry)
            raise MemoryError("inert heap staging failure")
        with patch.object(T.heapq, "heappush", mutate_staged_then_fail):
            with self.assertRaises(MemoryError): queue.schedule("path", b"second", due_at=1)
        self.assertEqual(queue.snapshot(), before)
        self.assertEqual(ledger.held, held)
        self.assertEqual(queue.schedule("path", b"retry", due_at=1).ordinal, 1)

    def test_resource_callback_reentry_is_rejected_before_duplicate_ordinal_admission(self):
        ledger = Ledger(); queue = self.queue(ledger)
        first = queue.schedule("path", b"first", due_at=0)
        attempts = []
        def probe(_purpose):
            for action in (lambda: queue.schedule("nested", b"bad", due_at=0),
                    lambda: queue.acknowledge(first.ordinal), queue.close):
                with self.assertRaises(RuntimeError): action()
                attempts.append(True)
            self.assertEqual(queue.peek_due(0), first)
        ledger.probe = probe
        second = queue.schedule("path", b"second", due_at=1)
        ledger.probe = None
        self.assertTrue(attempts)
        self.assertEqual(second.ordinal, 1)
        self.assertEqual(queue.pending_count, 2)


class ReleasePhaseCases(unittest.TestCase):
    def queue(self, ledger):
        queue = T.UltraDelayedEventQueue("owned", max_events=8, max_bytes=10000, resources=ledger.hooks())
        self.addCleanup(queue.close)
        return queue

    def test_postpublish_queue_scratch_failure_keeps_composite_and_adopted_charges(self):
        ledger = Ledger(); controller = owner(ledger)
        self.addCleanup(controller.close)
        ledger.fail_release_purposes.add("Ultra delayed heap index staging")
        with self.assertRaises(T.UltraTemporalCleanupError) as failure:
            controller.forward("path", source("a"), 0)
        self.assertTrue(failure.exception.committed)
        self.assertIs(failure.exception.retirement_owner, controller)
        self.assertEqual(controller.pending_count, 1)
        self.assertEqual(len(controller.snapshot()["history"]), 1)
        self.assertEqual(controller.retained_bytes, sum(ledger.held.values()))
        with self.assertRaises(T.UltraTemporalCleanupError): controller.forward("path", source("a"), 0)
        controller.retry_retired_leases()
        self.assertTrue(controller.forward("path", source("a"), 0).duplicate)
        self.assertEqual(controller.pending_count, 1)
        self.assertEqual(controller.snapshot()["queue"]["next_ordinal"], 1)
        self.assertEqual(controller.retained_bytes, sum(ledger.held.values()))

    def test_failed_admission_release_remains_owned_but_does_not_consume_source_identity(self):
        for reserve_purpose, release_purpose in (("Ultra delayed heap index staging", "Ultra delayed pathway event"),
                ("Ultra timestamped preactivity eligibility", "Ultra learned pathway delay code")):
            ledger = Ledger(); controller = owner(ledger)
            self.addCleanup(controller.close)
            before = controller.snapshot()
            ledger.fail_reserve_purpose = reserve_purpose
            ledger.fail_release_purposes.add(release_purpose)
            with self.assertRaises(T.UltraTemporalCleanupError) as failure:
                controller.forward("path", source("a"), 0)
            self.assertFalse(failure.exception.committed)
            self.assertEqual(controller.snapshot(), before)
            self.assertEqual(controller.retained_bytes, sum(ledger.held.values()))
            controller.retry_retired_leases()
            self.assertEqual(controller.forward("path", source("a"), 0).event.ordinal, 0)

    def test_learning_cleanup_failure_keeps_once_only_credit_and_owned_outcome(self):
        ledger = Ledger(); controller = owner(ledger)
        self.addCleanup(controller.close)
        controller.forward("path", source("a"), 0)
        ledger.fail_release_purposes.add("Ultra learned-delay outcome staging")
        with self.assertRaises(T.UltraTemporalCleanupError) as failure:
            controller.learn(outcome("o", "a", 30))
        self.assertTrue(failure.exception.committed)
        before = controller.snapshot()
        self.assertEqual(before["pathways"][0]["evidence_count"], 1)
        self.assertEqual(controller.retained_bytes, sum(ledger.held.values()))
        controller.retry_retired_leases()
        controller.learn(outcome("o", "a", 30))
        self.assertEqual(controller.snapshot(), before)

    def test_ack_cleanup_failure_preserves_committed_receipt_without_reapplying_event(self):
        ledger = Ledger(); controller = owner(ledger)
        self.addCleanup(controller.close)
        admission = controller.forward("path", source("a"), 0)
        applied = commit(controller, admission)
        ledger.fail_release_purposes.add("Ultra delayed pathway event")
        with self.assertRaises(T.UltraTemporalCleanupError) as failure:
            controller.acknowledge_applied(applied)
        self.assertTrue(failure.exception.committed)
        self.assertEqual(controller.pending_count, 0)
        self.assertIsNotNone(controller.snapshot()["history"][0]["delivery"])
        self.assertEqual(controller.retained_bytes, sum(ledger.held.values()))
        controller.retry_retired_leases()
        controller.acknowledge_applied(applied)
        self.assertEqual(controller.pending_count, 0)
        self.assertEqual(controller.retained_bytes, sum(ledger.held.values()))

    def test_restore_cleanup_error_returns_reachable_complete_owner_and_keeps_charges(self):
        original = owner(); self.addCleanup(original.close)
        original.forward("path", source("a"), 0)
        original.learn(outcome("o", "a", 3))
        saved = original.snapshot()
        for purpose in ("restore Ultra delayed heap index staging", "restore Ultra learned-delay closure staging"):
            ledger = Ledger(); ledger.fail_release_purposes.add(purpose)
            with self.assertRaises(T.UltraTemporalCleanupError) as failure:
                D.UltraLearnedDelays.restore(saved, owner_id=original.owner_id, resources=ledger.hooks())
            restored = failure.exception.result_owner
            self.addCleanup(restored.close)
            self.assertTrue(failure.exception.committed)
            self.assertIs(restored, failure.exception.retirement_owner)
            self.assertEqual(restored.snapshot(), saved)
            self.assertEqual(restored.retained_bytes, sum(ledger.held.values()))
            restored.retry_retired_leases()
            restored.close()
            self.assertEqual(ledger.held, {})

    def test_failed_restore_cleanup_owner_is_reachable_without_partial_state_adoption(self):
        original = owner(); self.addCleanup(original.close)
        original.forward("path", source("a"), 0)
        saved = original.snapshot()
        saved["history"][0]["due_at"] = 999
        ledger = Ledger(); ledger.fail_release_purposes.add("Ultra learned-delay owner")
        with self.assertRaises(T.UltraTemporalCleanupError) as failure:
            D.UltraLearnedDelays.restore(saved, owner_id=original.owner_id, resources=ledger.hooks())
        failed = failure.exception.retirement_owner
        self.addCleanup(failed.close)
        self.assertFalse(failure.exception.committed)
        with self.assertRaises(RuntimeError): failed.snapshot()
        self.assertEqual(failed.retained_bytes, sum(ledger.held.values()))
        failed.retry_retired_leases()
        self.assertEqual(ledger.held, {})

    def test_fork_cleanup_failure_exposes_child_instead_of_losing_its_ownership(self):
        ledger = Ledger(); original = owner(ledger)
        self.addCleanup(original.close)
        original.forward("path", source("a"), 0)
        before = original.snapshot()
        ledger.fail_release_purposes.add("Ultra learned-delay fork snapshot staging")
        with self.assertRaises(T.UltraTemporalCleanupError) as failure:
            original.fork("private-branch")
        child = failure.exception.result_owner
        self.addCleanup(child.close)
        self.assertTrue(failure.exception.committed)
        self.assertIs(failure.exception.retirement_owner, original)
        self.assertEqual(original.snapshot(), before)
        self.assertEqual(child.pending_count, 1)
        self.assertEqual(original.retained_bytes + child.retained_bytes, sum(ledger.held.values()))
        original.retry_retired_leases()
        child.close()
        self.assertEqual(original.retained_bytes, sum(ledger.held.values()))

    def test_compound_fork_cleanup_failures_keep_both_retirement_owners_reachable(self):
        ledger = Ledger(); original = owner(ledger)
        self.addCleanup(original.close)
        original.forward("path", source("a"), 0)
        ledger.fail_release_purposes.update({"Ultra learned-delay fork snapshot staging", "restore Ultra delayed heap index staging"})
        with self.assertRaises(T.UltraTemporalCleanupError) as failure:
            original.fork("private-branch")
        child = failure.exception.result_owner
        self.addCleanup(child.close)
        self.assertTrue(failure.exception.committed)
        self.assertIn(child, failure.exception.related_retirement_owners)
        self.assertGreater(child.pending_retirements, 0)
        self.assertGreater(original.pending_retirements, 0)
        self.assertEqual(original.retained_bytes + child.retained_bytes, sum(ledger.held.values()))
        original.retry_retired_leases(); child.retry_retired_leases(); child.close()
        self.assertEqual(original.retained_bytes, sum(ledger.held.values()))

    def test_failed_fork_and_parent_cleanup_do_not_lose_partial_child_retirements(self):
        ledger = Ledger(); original = owner(ledger)
        self.addCleanup(original.close)
        original.forward("path", source("a"), 0)
        before = original.snapshot()
        ledger.fail_reserve_purpose = "restore Ultra learned-delay closure staging"
        ledger.fail_release_purposes.update({"Ultra learned-delay fork snapshot staging", "Ultra learned-delay owner"})
        with self.assertRaises(T.UltraTemporalCleanupError) as failure:
            original.fork("private-branch")
        failed = failure.exception.related_retirement_owners[0]
        self.addCleanup(failed.close)
        self.assertFalse(failure.exception.committed)
        self.assertEqual(original.snapshot(), before)
        with self.assertRaises(RuntimeError): failed.snapshot()
        self.assertEqual(original.retained_bytes + failed.retained_bytes, sum(ledger.held.values()))
        original.retry_retired_leases(); failed.retry_retired_leases()
        self.assertEqual(original.retained_bytes, sum(ledger.held.values()))

    def test_close_fault_keeps_every_retired_charge_until_explicit_retry(self):
        ledger = Ledger(); controller = owner(ledger)
        self.addCleanup(controller.close)
        controller.forward("path", source("a"), 0)
        ledger.fail_release_purposes.add("Ultra delayed pathway event")
        with self.assertRaises(T.UltraTemporalCleanupError) as failure: controller.close()
        self.assertTrue(failure.exception.committed)
        self.assertEqual(controller.retained_bytes, sum(ledger.held.values()))
        self.assertGreater(controller.pending_retirements, 0)
        controller.retry_retired_leases()
        self.assertEqual(controller.retained_bytes, 0)
        self.assertEqual(ledger.held, {})

    def test_release_callback_cannot_reenter_queue_mutation_even_during_retry(self):
        ledger = Ledger()
        queue = T.UltraDelayedEventQueue("owned", max_events=8, max_bytes=10000, resources=ledger.hooks())
        self.addCleanup(queue.close)
        attempts = []
        def probe(_purpose):
            for action in (lambda: queue.schedule("bad", b"bad", due_at=0), lambda: queue.acknowledge(0), queue.close):
                with self.assertRaises(RuntimeError): action()
                attempts.append(True)
        ledger.release_probe = probe
        ledger.fail_release_purposes.add("Ultra delayed heap index staging")
        with self.assertRaises(T.UltraTemporalCleanupError): queue.schedule("path", b"accepted", due_at=0)
        queue.retry_retired_leases()
        ledger.release_probe = None
        self.assertTrue(attempts)
        self.assertEqual(queue.snapshot()["next_ordinal"], 1)
        self.assertEqual(queue.retained_bytes, sum(ledger.held.values()))

    def test_failed_acknowledgment_publication_preserves_pending_work(self):
        ledger = Ledger(); queue = self.queue(ledger)
        first = queue.schedule("path", b"first", due_at=0)
        before, held = queue.snapshot(), dict(ledger.held)
        def prepare(_event):
            def publish(): raise RuntimeError("inert acknowledgment fault")
            return T.QueueAdmissionParticipant(publish, lambda: None)
        with self.assertRaises(RuntimeError): queue.acknowledge_composite(first.ordinal, prepare=prepare)
        self.assertEqual(queue.snapshot(), before)
        self.assertEqual(ledger.held, held)

    def test_readonly_snapshot_and_peek_remain_available_during_composite_preparation(self):
        ledger = Ledger(); queue = self.queue(ledger)
        first = queue.schedule("path", b"first", due_at=0)
        before = queue.snapshot()
        roots = {"value": "old"}
        def prepare(_event):
            self.assertEqual(queue.snapshot(), before)
            self.assertEqual(queue.peek_due(0), first)
            return T.QueueAdmissionParticipant(lambda: roots.update(value="new"), lambda: roots.update(value="old"))
        queue.schedule_composite("path", b"second", due_at=1, prepare=prepare)
        self.assertEqual(roots["value"], "new")
        self.assertEqual(queue.pending_count, 2)


if __name__ == "__main__":
    unittest.main()
