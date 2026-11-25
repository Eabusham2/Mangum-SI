"""Actual suspend method ordering with inert owner/store seams only.

No worker, AdaptiveBrain or OmniDecoder constructor/load/learning executes.
The mocked source proof does not certify a neural candidate's quality.
"""
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from worker_lifecycle import WorkerLifecycle
from omni_core import brain as B, model as N
from omni_core import ultra_native_evolution as E


class NativeEvolutionSuspendProtocolTests(unittest.TestCase):
    def setUp(self):
        for owner, name in ((B.AdaptiveBrain, "__init__"), (B.AdaptiveBrain, "load"), (N.OmniDecoder, "__init__")):
            guard = patch.object(owner, name, side_effect=AssertionError("brain/model construction/load forbidden"))
            guard.start(); self.addCleanup(guard.stop)
        self.log, self.boundary = [], {"format": "omni-ultra-evolution-suspend-request", "version": 1,
            "brainId": "fixture", "candidateId": "a" * 32, "operation": "promote", "operationId": "owned-install",
            "beforeStateChecksum": "b" * 64, "beforeParameterChecksum": "c" * 64, "priorMetadataSha256": "d" * 64}
        clock = SimpleNamespace(paused=False)
        def pause(): self.log.append("pause"); clock.paused = True
        def resume(): self.log.append("resume"); clock.paused = False
        clock.pause, clock.resume = pause, resume
        self.brain = SimpleNamespace(_owned_activity_clock=lambda: clock,
            save=lambda: self.log.append("save"), close=lambda: self.log.append("close"))
        self.worker = object.__new__(WorkerLifecycle)
        self.worker.brains = {"fixture": self.brain}
        self.worker._brain_id = lambda _params: "fixture"
        self.worker._execution_store = lambda _params, **_options: SimpleNamespace(current=lambda _expected: None,
            mark_unloaded=lambda: self.log.append("mark-unloaded"))
        self.worker._steering_lock, self.worker._inline_lock, self.worker._observation_lock = [threading.RLock() for _ in range(3)]
        self.worker._chat_steering, self.worker._inline_generations, self.worker._observation_sessions = {}, {}, {}
        self.worker.instance_status = lambda _params: {"brainId": "fixture", "learnedRuntimeResident": "fixture" in self.worker.brains}
        self.worker._release_owner_lease = lambda _id: self.log.append("release-owner")

    def test_exact_source_is_measured_before_pause_and_postsave_ack_is_closed_before_owner_release(self):
        def validate(brain, expected, current):
            self.assertIs(brain, self.brain); self.assertIsNone(current); self.assertEqual(expected, self.boundary)
            self.assertEqual(self.log, []); self.log.append("validate-source"); return dict(expected)
        def saved(brain, expected):
            self.assertIs(brain, self.brain); self.assertEqual(self.log, ["validate-source", "pause", "save"])
            self.log.append("saved-source"); return {**expected, "format": "omni-ultra-evolution-suspend-boundary",
                "savedMetadataSha256": "e" * 64, "savedParent": {"fixture": "not-neural-proof"}}
        with patch.object(E, "validate_suspend_boundary", side_effect=validate), patch.object(E, "saved_suspend_boundary", side_effect=saved):
            result = self.worker.suspend_instance({"nativeEvolutionBoundary": self.boundary})
        self.assertEqual(self.log, ["validate-source", "pause", "save", "saved-source", "close", "mark-unloaded", "release-owner"])
        self.assertFalse(result["learnedRuntimeResident"]); self.assertTrue(result["unloaded"])
        self.assertEqual(result["nativeEvolutionBoundary"]["operationId"], self.boundary["operationId"])

    def test_stale_source_refusal_happens_before_pause_save_or_close(self):
        with patch.object(E, "validate_suspend_boundary", side_effect=ValueError("pre-pause source changed")), \
                patch.object(E, "saved_suspend_boundary", side_effect=AssertionError("no saved ACK after stale source")):
            with self.assertRaisesRegex(ValueError, "pre-pause source changed"):
                self.worker.suspend_instance({"nativeEvolutionBoundary": self.boundary})
        self.assertEqual(self.log, []); self.assertIs(self.worker.brains["fixture"], self.brain)

    def test_ordinary_suspend_has_no_native_evolution_proof_or_added_authority(self):
        with patch.object(E, "validate_suspend_boundary", side_effect=AssertionError("ordinary owner entered native path")), \
                patch.object(E, "saved_suspend_boundary", side_effect=AssertionError("ordinary owner fabricated native ACK")):
            result = self.worker.suspend_instance({})
        self.assertNotIn("nativeEvolutionBoundary", result)
        self.assertEqual(self.log, ["pause", "save", "close", "mark-unloaded", "release-owner"])

    def test_failed_postsave_source_proof_never_closes_or_releases_the_actual_owner(self):
        with patch.object(E, "validate_suspend_boundary", side_effect=lambda _brain, expected, _current: dict(expected)), \
                patch.object(E, "saved_suspend_boundary", side_effect=ValueError("saved source drift")):
            with self.assertRaisesRegex(ValueError, "saved source drift"):
                self.worker.suspend_instance({"nativeEvolutionBoundary": self.boundary})
        self.assertEqual(self.log, ["pause", "save"]); self.assertIs(self.worker.brains["fixture"], self.brain)


if __name__ == "__main__": unittest.main()
