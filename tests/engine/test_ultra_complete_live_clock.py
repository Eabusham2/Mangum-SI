"""Actual six-root Complete CAS closes real external observation clocks."""
from __future__ import annotations

import importlib
import json
import unittest
from unittest.mock import patch

import test_ultra_complete_state as fixture


C = importlib.import_module(fixture.PACKAGE + ".ultra_live_clock")
T = importlib.import_module(fixture.PACKAGE + ".ultra_temporal")


class CompleteLiveClockCases(unittest.TestCase):
    def setUp(self):
        self.case = fixture.CompleteStateCases(methodName="test_parent_metadata_tamper_is_rejected_independently_of_valid_child_pointers")
        self.case.setUp(); self.addCleanup(self.case.doCleanups)
        self.brain, self.owner = self.case.brain, self.case.owner
        self.clocks = C.UltraLiveObservationClocks(self.brain.brain_id, resources=self.owner.resources.hooks())
        self.brain._ultra_live_observation_clocks = self.clocks
        self.addCleanup(self.clocks.close)
        with self.clocks._phase():
            self.camera = self.clocks._session("camera")
            self.camera.admit(T.ObservationStamp("camera", 0, 100., 1.))
            self.camera.admit(T.ObservationStamp("camera", 2, 101., 1.25))

    def test_real_parent_contains_exact_clock_frontiers_and_rejects_late_raw_drift_without_new_clock_callbacks(self):
        expected = self.clocks.snapshot()
        publish = self.owner._publish
        checked = []
        def verify(metadata, validate, before, committed):
            with patch.object(self.clocks, "snapshot", side_effect=AssertionError("late clock snapshot")), \
                    patch.object(T.UltraTemporalClock, "snapshot", side_effect=AssertionError("late session snapshot")), \
                    patch.object(T.ResourceHooks, "acquire", side_effect=AssertionError("late source admission")), \
                    patch.object(C.time, "time", side_effect=AssertionError("late capture wall clock")):
                validate()
            checked.append(True)
            return publish(metadata, validate, before, committed)
        with patch.object(self.owner, "_publish", verify): self.owner.save_checkpoint()
        self.assertEqual(checked, [True])
        saved = (self.case.engine / "brain.json").read_bytes()
        metadata = json.loads(saved)
        pointer, body = fixture.C.validate_parent(metadata, self.brain.brain_id)
        self.assertEqual(body["ultra_live_observation_clocks"], expected)
        self.assertEqual(self.owner.host_store.load(pointer, lazy=True)["metadata"]["ultra_live_observation_clocks"], expected)
        def mutate(metadata, validate, before, committed):
            old = self.camera.logical_time
            self.camera.logical_time += 4.
            try: return publish(metadata, validate, before, committed)
            finally: self.camera.logical_time = old
        with patch.object(self.owner, "_publish", mutate):
            with self.assertRaises((ValueError, fixture.C.UltraCompleteStateError)): self.owner.save_checkpoint()
        self.assertEqual((self.case.engine / "brain.json").read_bytes(), saved)
        self.assertEqual(self.clocks.snapshot(), expected)


if __name__ == "__main__": unittest.main()
