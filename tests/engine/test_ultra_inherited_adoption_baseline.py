"""ORIGINAL scalar-frontier ownership and constructor selection regressions.

No source capability/root CAS is simulated as proof. The constructor-only
case deliberately uses inert custody adapters and a real tiny empty reader;
it verifies selection/lifetime wiring, not generated reply/finalization.
"""
from __future__ import annotations

from contextlib import contextmanager
import copy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import test_ultra_inherited_session_lifetime as lifetime


X = lifetime.X
B = X.UltraInheritedAdoptionBaseline
H = lifetime.importlib.import_module("omni_core.ultra_temporal")


def values():
    return ({"counters": {"inference_count": 2}, "pending_chat_slow_learning": [{"jobId": "already-adopted"}]},
        {"replay": {"highWaterId": 11}, "activity": {"lifecycle": {"settled_experiences": 3,
            "settled_rest_cycles": 5, "expired_afterimages": 7, "reinforcement_events": 9}}})


class OriginalAdoptionBaseline(unittest.TestCase):
    def test_original_counter_rows_jobs_and_lifecycle_are_independent_of_later_current_values(self):
        original, state = values()
        held = {}
        hooks = H.ResourceHooks(lambda size, purpose: held.setdefault("token", (size, purpose)), lambda token: held.clear())
        owner = B(original, state, hooks)
        self.addCleanup(owner.close)
        original["counters"]["inference_count"] = 99
        original["pending_chat_slow_learning"].append({"jobId": "new-current-job"})
        state["replay"]["highWaterId"] = 100
        state["activity"]["lifecycle"]["settled_experiences"] = 100
        self.assertEqual(owner.before_counters, {"inference_count": 2})
        self.assertEqual(owner.before_replay_sequence, 11)
        self.assertEqual(owner.before_pending, {"already-adopted"})
        self.assertEqual(owner.before_lifecycle["settledExperiences"], 3)
        self.assertTrue(held)
        owner.close()
        self.assertFalse(held)

    def test_original_metadata_charge_is_admitted_before_copying_frontier(self):
        original, state = values()
        hooks = H.ResourceHooks(lambda size, purpose: None)
        with patch.object(copy, "deepcopy", side_effect=AssertionError("copy before admission")) as duplicate:
            with self.assertRaises(H.UltraTemporalPause): B(original, state, hooks)
            duplicate.assert_not_called()

    def test_failed_metadata_retirement_keeps_same_owned_frontier_until_ack(self):
        original, state = values()
        calls, held = [], {"token"}
        def release(token):
            calls.append(token)
            if len(calls) == 1: raise OSError("injected baseline release refusal")
            held.remove(token)
        owner = B(original, state, H.ResourceHooks(lambda size, purpose: "token", release))
        with self.assertRaisesRegex(OSError, "refusal") as caught: owner.close()
        self.assertIs(caught.exception.retirement_owner, owner)
        self.assertFalse(owner.closed)
        self.assertEqual(owner.before_counters, {"inference_count": 2})
        owner.close()
        self.assertTrue(owner.closed)
        self.assertFalse(held)

    def test_actual_session_constructor_uses_verified_original_baseline_not_current_counter_copy(self):
        original, state = values()
        baseline = B(original, state, H.ResourceHooks())
        class ForbiddenCurrentCounters(dict):
            def __deepcopy__(self, memo): raise AssertionError("CURRENT is not the adoption baseline")
        root = SimpleNamespace()
        brain = SimpleNamespace(counters=ForbiddenCurrentCounters(inference_count=99))
        source = SimpleNamespace(brain=brain)
        authority = SimpleNamespace(close=lambda: None, original_action_ids=frozenset())
        reader = lifetime.R.ExecutionStateReader("unused-empty-reader", {}, pager=None, device="cpu")
        payload = {"context": {}, "continuation": {"ledger": {"turnId": "source-turn", "actions": {}}}}
        manifest = {"worker": {"actions": [], "inbox": None, "lastStreamSequence": 0}}
        binding = SimpleNamespace(retain_adoption_baseline=lambda: baseline, retain_observation_authority=lambda: authority)
        store = SimpleNamespace(restore=lambda *args, **kwargs: (manifest, payload, reader))
        @contextmanager
        def matched(*args): yield binding, store, "checkpoint"
        snapshot = SimpleNamespace(closed=False)
        snapshot.close = lambda: setattr(snapshot, "closed", True)
        entry = {"id": "a" * 64, "rootTurnId": "root-turn", "originalTurnId": "source-turn", "parentId": "source"}
        with patch.object(X, "actual_inherited_source", return_value=source), \
                patch.object(X, "matched_inherited_cursor", matched), \
                patch.object(X.UltraConnectedSourceSnapshot, "capture", return_value=snapshot):
            session = X.UltraInheritedExecutionSession(root, entry)
            self.assertIs(session.owner, baseline)
            self.assertEqual(session.owner.before_counters["inference_count"], 2)
            self.assertEqual(brain.counters["inference_count"], 99)
            session.close()
        self.assertTrue(baseline.closed)
        self.assertIsNone(session.root)
        self.assertIsNone(session.payload)
        self.assertNotIn("_ultra_retained_inherited_execution_session", root.__dict__)


if __name__ == "__main__": unittest.main()
