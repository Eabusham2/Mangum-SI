"""Real temporal clock owners under a held final-CAS boundary, Torch-free."""
from __future__ import annotations

import importlib
import os
from pathlib import Path
import sys
import threading
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch


PACKAGE = "owned_ultra_live_clock_checkpoint_fixture"
package = ModuleType(PACKAGE)
package.__path__ = [str(Path(__file__).resolve().parents[2] / "engine/omni_core")]
sys.modules[PACKAGE] = package
C = importlib.import_module(PACKAGE + ".ultra_live_clock")
T = importlib.import_module(PACKAGE + ".ultra_temporal")


class Lease:
    def __init__(self, owner, size, label): self.owner, self.size, self.label, self.released = owner, size, label, False
    def release(self):
        if self.released: return
        if self.owner.release_probe is not None: self.owner.release_probe(self.label)
        if self.owner.fail_release and "snapshot metadata" in self.label:
            self.owner.fail_release -= 1
            raise OSError("lost held-clock lease ACK")
        self.released = True
        self.owner.held -= self.size


class Ledger:
    def __init__(self): self.held, self.probe, self.release_probe, self.fail_release = 0, None, None, 0
    def reserve(self, size, label):
        if self.probe is not None: self.probe(label)
        self.held += size
        return Lease(self, size, label)


class ClockCheckpointCases(unittest.TestCase):
    def setUp(self):
        self.ledger = Ledger()
        self.owner = C.UltraLiveObservationClocks("same-brain", resources=T.ResourceHooks(self.ledger.reserve))
        self.addCleanup(self.close)
        with self.owner._phase():
            for key in ("camera", "microphone"):
                clock = self.owner._session(key)
                clock.admit(T.ObservationStamp(key, 2, 100., 1.))
                clock.admit(T.ObservationStamp(key, 4, 101., 1.25))
                clock.advance_internal(2.5)

    def close(self):
        self.ledger.probe = self.ledger.release_probe = None
        self.ledger.fail_release = 0
        self.owner.close()
        self.assertEqual(self.ledger.held, 0)

    def test_prepared_metadata_and_final_source_validate_have_no_resource_snapshot_time_or_io_calls(self):
        original = self.owner.snapshot()
        with self.owner.save_boundary() as source:
            self.assertEqual(source.capture(), original)
            with patch.object(self.owner, "snapshot", side_effect=AssertionError("late owner snapshot")), \
                    patch.object(T.UltraTemporalClock, "snapshot", side_effect=AssertionError("late child snapshot")), \
                    patch.object(self.ledger, "reserve", side_effect=AssertionError("late resource admission")), \
                    patch.object(C.time, "time", side_effect=AssertionError("late wall time")), \
                    patch.object(os, "open", side_effect=AssertionError("late file IO")):
                self.assertTrue(source.validate())
                self.assertEqual(self.owner.checkpoint_metadata(), original)
                source.mark_committed()
        with self.assertRaises(RuntimeError): source.validate()
        self.assertIsNone(source.owner)
        self.assertIsNone(source.record)

    def test_all_child_clocks_are_frozen_before_first_admission_and_during_retirement(self):
        calls = []
        def probe(label):
            if "snapshot metadata" not in label: return
            calls.append(label)
            with self.assertRaises(RuntimeError): self.owner.snapshot()
            for clock, _lease in self.owner._sessions.values():
                with self.assertRaises(RuntimeError): clock.advance_internal(1.)
                with self.assertRaises(RuntimeError): clock.begin_session("callback")
        self.ledger.probe = self.ledger.release_probe = probe
        with self.owner.save_boundary() as source: source.validate()
        self.assertEqual(len(calls), 2)

    def test_raw_source_or_prepared_record_mutation_is_detected_and_foreign_thread_refused(self):
        with self.owner.save_boundary() as source:
            clock = self.owner._sessions["camera"][0]
            previous = clock.logical_time
            clock.logical_time = previous + 1.
            with self.assertRaisesRegex(ValueError, "source or prepared"): source.validate()
            clock.logical_time = previous
            record = source.capture()
            record["sessions"][0]["clock"]["logical_time"] = previous + 2.
            with self.assertRaisesRegex(ValueError, "source or prepared"): source.validate()
            record["sessions"][0]["clock"]["logical_time"] = previous
            results = []
            def foreign():
                try: source.validate()
                except RuntimeError: results.append("refused")
            thread = threading.Thread(target=foreign); thread.start(); thread.join()
            self.assertEqual(results, ["refused"])

    def test_admission_raw_mutation_refuses_without_accepting_new_snapshot(self):
        def mutate(label):
            if "snapshot metadata" in label:
                self.owner._sessions["camera"][0].logical_time += 1.
        self.ledger.probe = mutate
        with self.assertRaisesRegex(ValueError, "during held snapshot"): self.owner.snapshot()
        self.assertFalse(self.owner._busy)
        self.assertIsNone(self.owner._checkpoint_boundary)

    def test_lost_cleanup_ack_retains_real_lease_and_every_clock_guard_on_retry(self):
        self.ledger.fail_release = 1
        with self.assertRaises(T.UltraTemporalCleanupError) as failed:
            with self.owner.save_boundary() as source: source.mark_committed()
        self.assertTrue(failed.exception.committed)
        self.assertIs(failed.exception.retirement_owner, self.owner)
        self.assertEqual(len(self.owner._checkpoint_retired), 1)
        with self.assertRaises(T.UltraTemporalCleanupError): self.owner.snapshot()
        def probe(label):
            if "snapshot metadata" in label:
                for clock, _lease in self.owner._sessions.values():
                    with self.assertRaises(RuntimeError): clock.advance_internal(1.)
        self.ledger.release_probe = probe
        self.owner.retry_cleanup()
        self.assertFalse(self.owner._checkpoint_retired)
        self.assertEqual(len(self.owner.snapshot()["sessions"]), 2)

    def test_brain_alias_and_absent_clock_creation_are_not_silent(self):
        brain = SimpleNamespace(brain_id="same-brain", _ultra_live_observation_clocks=self.owner)
        with C.brain_live_clock_boundary(brain) as source:
            brain._ultra_live_observation_clocks = None
            with self.assertRaisesRegex(ValueError, "alias changed"): source.validate()
            brain._ultra_live_observation_clocks = self.owner
            self.assertEqual(source.capture()["ownerId"], brain.brain_id)
        empty = SimpleNamespace(brain_id="same-brain")
        with C.brain_live_clock_boundary(empty) as source:
            self.assertIsNone(source.capture())
            empty._ultra_live_observation_clocks = self.owner
            with self.assertRaisesRegex(ValueError, "alias changed"): source.validate()
            empty._ultra_live_observation_clocks = None


if __name__ == "__main__": unittest.main()
