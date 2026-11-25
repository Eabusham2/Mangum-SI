"""Real capture intervals through actual sensory methods, no brain creation."""
from __future__ import annotations

import copy
import importlib
import json
import types
import unittest
from unittest.mock import patch

import torch

import test_ultra_live_video as video

C = video.CLOCK
T = video.T
L = importlib.import_module(video.PACKAGE + ".liquid")


class LiveClockCases(unittest.TestCase):
    setUpClass = classmethod(lambda cls: torch.set_num_threads(1))
    setUp = video.LiveVideoCases.setUp
    cleanup = video.LiveVideoCases.cleanup
    owner = video.LiveVideoCases.owner
    clocks = video.LiveVideoCases.clocks
    png = staticmethod(video.LiveVideoCases.png)
    backend = video.LiveVideoCases.backend
    build = video.LiveVideoCases.build

    def brain(self): return video.PacketBoundary(self.owner(), self.clocks())

    def packet(self, brain, sequence, timestamp, *, session="camera", retention="working"):
        return brain.observe_live_packet(modality="video", mime_type="image/png", payload=self.png(20 + sequence),
            session_id=session, sequence=sequence, timestamp_ms=timestamp, retention=retention)

    def test_actual_live_liquid_uses_capture_seconds_and_wall_clock_regression_does_not_change_delta(self):
        brain = self.brain()
        with patch.object(C.time, "time", return_value=100.): first = self.packet(brain, 0, 1000.)
        with patch.object(C.time, "time", return_value=90.): second = self.packet(brain, 1, 1125.)
        self.assertEqual(brain.intervals, [0., .125])
        self.assertEqual(first["ultraTiming"]["externalElapsedSeconds"], 0.)
        self.assertEqual(second["ultraTiming"]["hostReceiptUnixSeconds"], 90.)
        self.assertEqual(second["ultraTiming"]["wallTimeSource"], "host-receipt")
        self.assertEqual(second["ultraTiming"]["internalActiveSeconds"], 17.)

    def test_independent_capture_sessions_do_not_inherit_each_others_elapsed_time(self):
        brain = self.brain()
        self.packet(brain, 0, 1000.)
        self.packet(brain, 0, 900000., session="microphone-camera")
        self.packet(brain, 1, 1500.)
        self.assertEqual(brain.intervals, [0., 0., .5])

    def test_duplicate_and_regressed_capture_time_cannot_reapply_neural_effects(self):
        brain = self.brain(); self.packet(brain, 0, 1000.)
        with self.assertRaises(C.UltraObservationRejected) as duplicate:
            self.packet(brain, 0, 1000.)
        self.assertTrue(duplicate.exception.packet_consumed)
        with self.assertRaises(C.UltraObservationRejected) as regressed:
            self.packet(brain, 1, 500.)
        self.assertEqual(regressed.exception.status, "clock_regressed")
        self.assertEqual(len(brain.working), 1)
        self.packet(brain, 1, 1300.)
        self.assertEqual(brain.intervals[0], 0.)
        self.assertAlmostEqual(brain.intervals[1], .3)

    def test_failed_identity_admission_leaves_packet_unconsumed_and_retryable(self):
        brain = self.brain()
        self.ledger.deny = "admitted observation identities"
        with self.assertRaisesRegex(RuntimeError, "allocation refusal"):
            self.packet(brain, 0, 100.)
        self.assertFalse(brain.working)
        self.assertFalse(brain._ultra_live_observation_clocks._poisoned)
        self.packet(brain, 0, 100.)
        self.assertEqual(brain.intervals, [0.])

    def test_partial_neural_failure_requires_existing_explicit_recovery_not_automatic_reapply(self):
        brain = self.brain()
        def failed(*_args, **_options): raise RuntimeError("failure after actual liquid routing")
        brain._append_working_memory = failed
        with self.assertRaisesRegex(RuntimeError, "after actual liquid"):
            self.packet(brain, 0, 100.)
        self.assertTrue(brain._ultra_live_observation_clocks._poisoned)
        with self.assertRaisesRegex(RuntimeError, "explicit brain recovery"):
            self.packet(brain, 0, 100.)
        with self.assertRaisesRegex(RuntimeError, "explicit brain recovery"):
            brain._ultra_live_observation_clocks.snapshot()
        self.assertEqual(len(brain.intervals), 1)

    def test_clock_metadata_roundtrip_preserves_elapsed_and_duplicate_frontier_without_raw_capture(self):
        brain = self.brain(); self.packet(brain, 0, 500.)
        state = brain._ultra_live_observation_clocks.snapshot()
        self.assertNotIn("payload", json.dumps(state))
        restored = C.UltraLiveObservationClocks.restore(state, owner_id=brain.brain_id, resources=self.ledger.hooks())
        self.addCleanup(restored.close)
        resumed = video.PacketBoundary(self.owner(), restored)
        with self.assertRaises(C.UltraObservationRejected): self.packet(resumed, 0, 500.)
        result = self.packet(resumed, 1, 900.)
        self.assertEqual(resumed.intervals, [.4])
        self.assertEqual(result["perception"]["frameSequences"], [1])

    def test_clock_restore_rejects_foreign_unknown_and_duplicate_records_without_leaks(self):
        brain = self.brain(); self.packet(brain, 0, 500.)
        original = brain._ultra_live_observation_clocks.snapshot()
        before = dict(self.ledger.held)
        for mutate in (lambda state: state.update(ownerId="different"),
                lambda state: state.update(unknown=True),
                lambda state: state["sessions"].append(copy.deepcopy(state["sessions"][0])),
                lambda state: state["sessions"][0]["clock"].update(unknown=True)):
            state = copy.deepcopy(original); mutate(state)
            with self.assertRaises(ValueError):
                C.UltraLiveObservationClocks.restore(state, owner_id=brain.brain_id, resources=self.ledger.hooks())
            self.assertEqual(self.ledger.held, before)

    def test_snapshot_admission_fences_every_capture_clock_and_releases_retryable_scratch(self):
        brain = self.brain(); self.packet(brain, 0, 100.)
        owner = brain._ultra_live_observation_clocks
        attempted = []
        def probe(label):
            if "snapshot metadata" not in label: return
            clock = owner._sessions["camera"][0]
            try: clock.advance_internal(3.)
            except RuntimeError: attempted.append(True)
            else: self.fail("snapshot admission mutated a frozen capture clock")
        self.ledger.probe = probe
        owner.snapshot()
        self.ledger.probe = None
        self.assertTrue(attempted)
        self.ledger.fail_release = "snapshot metadata"
        self.ledger.fail_releases_left = 1
        with self.assertRaises(T.UltraTemporalCleanupError) as failed: owner.snapshot()
        self.assertIs(failed.exception.retirement_owner, owner)
        self.assertFalse(failed.exception.committed)
        owner.retry_cleanup()
        self.assertEqual(len(owner.snapshot()["sessions"]), 1)

    def test_first_neural_episode_receives_the_same_real_elapsed_receipt(self):
        brain = self.brain(); brain.working_memory = []
        admitted = []
        def admit(_embedding, **options):
            admitted.append(options["elapsed_seconds"])
            brain.working_memory.append(torch.ones((1, 2)))
            return {"assemblyId": "episode", "spikeRate": .2, "novelty": .4, "memorySettling": {}}
        brain._admit_sensory_embedding = admit
        result = self.packet(brain, 0, 100., retention="neural")
        self.assertEqual(admitted, [0.])
        self.assertEqual(result["assemblyId"], "episode")

    def test_actual_packed_liquid_controller_receives_real_intervals_without_changing_global_rng(self):
        backend = self.backend()
        result = self.build(backend, lambda: L.LiquidController(2, mode="cfc", solver_steps=2))
        controller = result.module
        values = torch.tensor([[.2, -.4]])
        before = torch.get_rng_state().clone()
        with torch.no_grad():
            zero, _ = controller(values, state=torch.zeros_like(values), elapsed=0.)
            short, _ = controller(values, state=torch.zeros_like(values), elapsed=.125)
            long, _ = controller(values, state=torch.zeros_like(values), elapsed=2.)
        self.assertTrue(bool(torch.isfinite(zero).all() and torch.isfinite(short).all() and torch.isfinite(long).all()))
        self.assertFalse(torch.equal(short, long))
        self.assertTrue(torch.equal(before, torch.get_rng_state()))


if __name__ == "__main__": unittest.main()
