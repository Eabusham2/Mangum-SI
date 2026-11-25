"""Prepaid same-owner temporal abort, with legitimate intervening captures."""
from __future__ import annotations

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import test_ultra_live_clock_checkpoint as fixture


C, T = fixture.C, fixture.T


class ClockBeforeimageCases(unittest.TestCase):
    def setUp(self):
        self.ledger = fixture.Ledger()
        self.hooks = T.ResourceHooks(self.ledger.reserve)
        self.owner = C.UltraLiveObservationClocks("same-brain", resources=self.hooks)
        self.brain = SimpleNamespace(brain_id="same-brain", _ultra_live_observation_clocks=self.owner)
        with self.owner._phase():
            clock = self.owner._session("camera")
            clock.admit(T.ObservationStamp("camera", 2, 100., 1.))
        self.addCleanup(self.cleanup)
        self.journal = None

    def cleanup(self):
        self.ledger.probe = self.ledger.release_probe = None
        self.ledger.fail_release = 0
        if self.journal is not None and not self.journal.closed:
            self.journal.close(restored=self.journal.applied)
        self.owner.close()
        current = self.brain.__dict__.get("_ultra_live_observation_clocks")
        if current is not None and current is not self.owner: current.close()
        self.assertEqual(self.ledger.held, 0)

    def capture(self):
        with C.brain_live_clock_boundary(self.brain) as source:
            self.journal = C.capture_live_clock_beforeimage(self.brain, source, resources=self.hooks)
        return self.journal

    def advance(self):
        with self.owner._phase():
            clock = self.owner._session("camera")
            clock.admit(T.ObservationStamp("camera", 5, 101., 1.5))
            clock.advance_internal(7.)
            extra = self.owner._session("microphone")
            extra.admit(T.ObservationStamp("microphone", 1, 102., 2.))

    def test_captures_advance_then_abort_restores_original_objects_without_new_admission(self):
        before = self.owner.snapshot()
        camera = self.owner._sessions["camera"][0]
        original_session = camera._sessions["camera"]
        before_charge = self.ledger.held
        journal = self.capture(); self.advance()
        self.assertEqual(camera.logical_time, 7.)
        self.assertEqual(camera._sessions["camera"].last_sequence, 5)
        with self.assertRaisesRegex(RuntimeError, "source transaction"): self.owner.close()
        with self.assertRaisesRegex(RuntimeError, "source transaction"): camera.close()
        journal.prepare_publication()
        with patch.object(T.ResourceHooks, "acquire", side_effect=AssertionError("late clock admission")), \
                patch.object(C.time, "time", side_effect=AssertionError("late wall clock")):
            journal.apply(); journal.validate_original(); journal.close(restored=True)
        self.assertIs(self.brain._ultra_live_observation_clocks, self.owner)
        self.assertIs(self.owner._sessions["camera"][0], camera)
        self.assertIs(camera._sessions["camera"], original_session)
        self.assertEqual(self.owner.snapshot(), before)
        self.assertEqual(self.ledger.held, before_charge)

    def test_callback_free_rollback_returns_current_frontier_and_accept_keeps_new_captures(self):
        journal = self.capture(); self.advance()
        current = self.owner.snapshot()
        journal.prepare_publication()
        journal.apply(); journal.rollback()
        journal.close(restored=False)
        self.assertEqual(self.owner.snapshot(), current)
        self.assertEqual(self.owner._sessions["camera"][0].logical_time, 7.)

    def test_original_absence_and_new_registry_are_rewound_without_losing_retirement_custody(self):
        self.brain.__dict__.pop("_ultra_live_observation_clocks")
        journal = self.capture()
        created = C.UltraLiveObservationClocks("same-brain", resources=self.hooks)
        self.brain._ultra_live_observation_clocks = created
        with created._phase():
            clock = created._session("new")
            clock.admit(T.ObservationStamp("new", 0, 101., 3.))
        journal.prepare_publication(); journal.apply()
        self.assertNotIn("_ultra_live_observation_clocks", self.brain.__dict__)
        journal.rollback()
        self.assertIs(self.brain._ultra_live_observation_clocks, created)
        journal.apply(); journal.close(restored=True)
        self.assertTrue(created._closed)
        self.assertEqual(created._sessions, {})
        created.close()
        self.assertNotIn("_ultra_live_observation_clocks", self.brain.__dict__)

    def test_lost_retirement_ack_keeps_all_current_clocks_frozen_until_exact_retry(self):
        journal = self.capture(); self.advance()
        journal.prepare_publication(); journal.apply()
        actual = journal.lease.release
        def lost():
            actual()
            raise OSError("lost original-clock metadata release acknowledgement")
        with patch.object(journal.lease, "release", lost):
            with self.assertRaisesRegex(OSError, "acknowledgement"): journal.close(restored=True)
        self.assertFalse(journal.closed)
        with self.assertRaises(RuntimeError): self.owner.snapshot()
        with self.assertRaises(RuntimeError): self.owner._sessions["camera"][0].advance_internal(2.)
        journal.close(restored=True)
        self.assertFalse(self.owner._busy)


if __name__ == "__main__": unittest.main()
