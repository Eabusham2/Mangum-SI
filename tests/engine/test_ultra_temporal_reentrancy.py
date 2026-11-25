"""Reserve-callback reentrancy regressions using real owned temporal primitives.

The callback is deliberately armed once, so these are finite counterexamples,
not recursive stress tests. No tensor/model, capture device, brain, or queue is
created. Each case must reject mutation while admission is in progress without
breaking ordinary clock.apply -> separate frame-owner admission or user borrows.
"""
from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path


NAME = "_omni_ultra_temporal_reentrancy_contract"
if NAME not in sys.modules:
    path = Path(__file__).resolve().parents[2] / "engine" / "omni_core" / "ultra_temporal.py"
    spec = importlib.util.spec_from_file_location(NAME, path)
    temporal = importlib.util.module_from_spec(spec)
    sys.modules[NAME] = temporal
    spec.loader.exec_module(temporal)
else:
    temporal = sys.modules[NAME]


class Ledger:
    def __init__(self):
        self.held = {}
        self.released = []
        self.next_token = 0
        self.callback = None
        self.purpose = ""
        self.rejected = []
        self.fail_release_once = set()
        self.release_callback = None

    def arm(self, callback, purpose):
        self.callback, self.purpose = callback, purpose

    def reserve(self, size, purpose):
        if self.callback is not None and self.purpose in purpose:
            callback, self.callback = self.callback, None
            try:
                callback()
            except RuntimeError as error:
                self.rejected.append(str(error))
        token = self.next_token
        self.next_token += 1
        self.held[token] = size
        return token

    def release(self, token):
        if self.release_callback is not None:
            callback, self.release_callback = self.release_callback, None
            try:
                callback()
            except RuntimeError as error:
                self.rejected.append(str(error))
        if token in self.fail_release_once:
            self.fail_release_once.remove(token)
            raise ReleaseFailure("inert lease retirement failed before changing its charge")
        if token not in self.held:
            raise AssertionError("temporal lease released twice")
        del self.held[token]
        self.released.append(token)

    def hooks(self):
        return temporal.ResourceHooks(self.reserve, self.release)


class ReleaseFailure(RuntimeError):
    pass


def stamp(sequence=0, session="capture-a"):
    return temporal.ObservationStamp(session, sequence, 1000 + sequence, 10 + sequence)


def clock(ledger, sessions=4):
    return temporal.UltraTemporalClock("brain/stream", max_sessions=sessions,
                                       max_sequence_ranges=8, resources=ledger.hooks())


def frames(ledger, maximum=2):
    return temporal.UltraFrameWindow("brain/stream", max_frames=maximum,
                                     max_bytes=10_000, resources=ledger.hooks())


class UltraTemporalReserveReentrancyTests(unittest.TestCase):
    def test_same_session_begin_cannot_overwrite_and_leak_a_nested_session_lease(self):
        ledger = Ledger()
        owner = clock(ledger)
        ledger.arm(lambda: owner.begin_session("capture-a"), "observation session ledger")
        owner.begin_session("capture-a")
        owner.close()
        self.assertEqual(ledger.held, {}, "a recursively overwritten session lease became unreachable")
        self.assertEqual(len(ledger.rejected), 1)

    def test_recursive_begin_cannot_exceed_the_checked_session_capacity(self):
        ledger = Ledger()
        owner = clock(ledger, sessions=1)
        ledger.arm(lambda: owner.begin_session("capture-b"), "observation session ledger")
        try:
            owner.begin_session("capture-a")
            state = owner.snapshot()
            self.assertEqual(len(state["sessions"]), 1, "both begins used the same pre-reservation capacity check")
            self.assertEqual(state["active_session_id"], "capture-a")
            self.assertEqual(len(ledger.rejected), 1)
        finally:
            owner.close()

    def test_same_observation_is_not_applied_twice_from_a_reservation_callback(self):
        ledger = Ledger()
        owner = clock(ledger)
        owner.begin_session("capture-a")
        applied = []
        ledger.arm(lambda: owner.admit(stamp(), apply=lambda _receipt: applied.append("nested")),
                   "admitted observation identities")
        try:
            owner.admit(stamp(), apply=lambda _receipt: applied.append("outer"))
            self.assertEqual(applied, ["outer"], "one observation was applied twice before either identity committed")
            self.assertEqual(owner._range_count, 1)
            self.assertEqual(owner.snapshot()["sessions"][0]["ranges"], [[0, 0]])
            self.assertEqual(len(ledger.rejected), 1)
        finally:
            owner.close()

    def test_recursive_observation_admission_cannot_orphan_a_range_reservation(self):
        ledger = Ledger()
        owner = clock(ledger)
        owner.begin_session("capture-a")
        ledger.arm(lambda: owner.admit(stamp()), "admitted observation identities")
        owner.admit(stamp())
        owner.close()
        self.assertEqual(ledger.held, {}, "outer admission replaced the inner admitted-range lease")
        self.assertEqual(len(ledger.rejected), 1)

    def test_admission_callback_cannot_retire_the_capture_before_outer_apply(self):
        ledger = Ledger()
        owner = clock(ledger)
        owner.begin_session("capture-a")
        ledger.arm(lambda: owner.begin_session("capture-b"), "admitted observation identities")
        try:
            result = owner.admit(stamp())
            self.assertTrue(result.accepted)
            self.assertEqual(owner.active_session_id, "capture-a", "old-session input committed after reentrant retirement")
            self.assertEqual(len(ledger.rejected), 1)
        finally:
            owner.close()

    def test_frame_append_cannot_commit_an_old_frame_under_a_new_session_identity(self):
        ledger = Ledger()
        owner = frames(ledger)
        owner.begin_session("capture-a")
        owner.append(stamp(), b"old frame", media_type="image/png")
        ledger.arm(lambda: owner.begin_session("capture-b"), "real recent video frame")
        try:
            self.assertTrue(owner.append(stamp(1), b"new frame", media_type="image/png").accepted)
            state = owner.snapshot()
            self.assertEqual(state["session_id"], "capture-a")
            self.assertTrue(all(item["stamp"]["session_id"] == state["session_id"] for item in state["frames"]),
                            "append combined an old capture frame with a new capture-session header")
            restored = temporal.UltraFrameWindow.restore(state, owner_id=owner.owner_id)
            restored.close()
            self.assertEqual(len(ledger.rejected), 1)
        finally:
            owner.close()

    def test_recursive_append_cannot_duplicate_a_frame_identity_in_one_window(self):
        ledger = Ledger()
        owner = frames(ledger, maximum=3)
        owner.begin_session("capture-a")
        owner.append(stamp(), b"frame zero", media_type="image/png")
        ledger.arm(lambda: owner.append(stamp(1), b"inner frame one", media_type="image/png"),
                   "real recent video frame")
        try:
            owner.append(stamp(1), b"outer frame one", media_type="image/png")
            identities = [item["stamp"]["sequence"] for item in owner.snapshot()["frames"]]
            self.assertEqual(identities, [0, 1], "two accepted appends stored the same capture identity twice")
            self.assertEqual(len(ledger.rejected), 1)
        finally:
            owner.close()

    def test_append_reservation_cannot_start_a_borrow_then_evict_its_still_live_frame(self):
        ledger = Ledger()
        owner = frames(ledger, maximum=1)
        owner.begin_session("capture-a")
        owner.append(stamp(), b"borrowed old payload", media_type="image/png")
        held_frame = owner._frames[0][1].token
        borrowed = []
        def borrow_during_admission():
            context = owner.borrow()
            window = context.__enter__()
            borrowed.append((context, window))
        ledger.arm(borrow_during_admission, "real recent video frame")
        try:
            owner.append(stamp(1), b"new payload", media_type="image/png")
            unsafe = bool(borrowed and held_frame not in ledger.held and
                          borrowed[0][1].frames[0].payload == b"borrowed old payload")
            self.assertFalse(unsafe, "a borrowed old payload outlived its released RCC frame reservation")
            self.assertEqual(borrowed, [], "a borrow entered while frame admission was still in progress")
            self.assertEqual(len(ledger.rejected), 1)
        finally:
            for context, _window in reversed(borrowed): context.__exit__(None, None, None)
            owner.close()

    def test_session_begin_cannot_release_a_frame_pinned_by_a_reentrant_borrow(self):
        ledger = Ledger()
        owner = frames(ledger, maximum=1)
        owner.begin_session("capture-a")
        owner.append(stamp(), b"borrowed old payload", media_type="image/png")
        held_frame = owner._frames[0][1].token
        borrowed = []
        def borrow_during_transition():
            context = owner.borrow()
            window = context.__enter__()
            borrowed.append((context, window))
        ledger.arm(borrow_during_transition, "recent-frame session")
        try:
            owner.begin_session("capture-b")
            self.assertFalse(borrowed and held_frame not in ledger.held,
                             "session transition released storage still visible to its reentrant borrower")
            self.assertEqual(borrowed, [])
            self.assertEqual(len(ledger.rejected), 1)
        finally:
            for context, _window in reversed(borrowed): context.__exit__(None, None, None)
            owner.close()

    def test_borrow_reservation_cannot_close_the_owner_before_it_yields(self):
        ledger = Ledger()
        owner = frames(ledger)
        owner.begin_session("capture-a")
        owner.append(stamp(), b"real payload", media_type="image/png")
        ledger.arm(owner.close, "borrowed frame-window mask")
        try:
            with owner.borrow() as window:
                self.assertFalse(owner._closed, "borrow yielded after a reserve callback had closed its owner")
                self.assertEqual([frame.payload for frame in window.frames], [b"real payload"])
            self.assertEqual(len(ledger.rejected), 1)
        finally:
            owner.close()

    def test_separate_owner_apply_and_ordinary_nested_borrow_remain_supported(self):
        clock_ledger, frame_ledger = Ledger(), Ledger()
        observation_owner, frame_owner = clock(clock_ledger), frames(frame_ledger)
        observation_owner.begin_session("capture-a")
        frame_owner.begin_session("capture-a")
        try:
            result = observation_owner.admit(stamp(), apply=lambda receipt: frame_owner.append(
                receipt.stamp, b"actual frame", media_type="image/png"))
            self.assertTrue(result.accepted)
            with frame_owner.borrow() as outer:
                with frame_owner.borrow() as inner:
                    self.assertEqual(outer.frames, inner.frames)
                    self.assertEqual(outer.frames[0].payload, b"actual frame")
        finally:
            observation_owner.close()
            frame_owner.close()
        self.assertEqual(clock_ledger.held, {})
        self.assertEqual(frame_ledger.held, {})

    def test_failed_eviction_publishes_coherent_new_frame_and_keeps_retirement_retryable(self):
        ledger = Ledger()
        owner = frames(ledger, maximum=1)
        owner.begin_session("capture-a")
        owner.append(stamp(), b"old payload", media_type="image/png")
        old_token = owner._frames[0][1].token
        ledger.fail_release_once.add(old_token)
        with self.assertRaises(temporal.UltraTemporalCleanupError) as failure:
            owner.append(stamp(1), b"new payload", media_type="image/png")
        self.assertTrue(failure.exception.committed)
        self.assertEqual(owner.pending_retirements, 1)
        self.assertGreater(owner.retired_bytes, 0)
        self.assertIn(old_token, ledger.held)
        state = owner.snapshot()
        self.assertEqual([item["stamp"]["sequence"] for item in state["frames"]], [1])
        restored = temporal.UltraFrameWindow.restore(state, owner_id=owner.owner_id)
        restored.close()
        with self.assertRaises(temporal.UltraTemporalCleanupError) as blocked:
            owner.append(stamp(2), b"not admitted", media_type="image/png")
        self.assertFalse(blocked.exception.committed)
        self.assertEqual(owner.retry_retired_leases(), 1)
        self.assertNotIn(old_token, ledger.held)
        self.assertEqual(owner.pending_retirements, 0)
        self.assertEqual(owner.retired_bytes, 0)
        self.assertEqual(owner.append(stamp(1), b"retry", media_type="image/png").status, "duplicate")
        owner.close()
        self.assertEqual(ledger.held, {})

    def test_failed_session_cleanup_never_restores_old_frames_with_released_charges(self):
        ledger = Ledger()
        owner = frames(ledger, maximum=3)
        owner.begin_session("capture-a")
        owner.append(stamp(), b"first retired payload", media_type="image/png")
        owner.append(stamp(1), b"second retired payload", media_type="image/png")
        first_token, second_token = [lease.token for _frame, lease in owner._frames]
        ledger.fail_release_once.add(second_token)
        with self.assertRaises(temporal.UltraTemporalCleanupError) as failure:
            owner.begin_session("capture-b")
        self.assertTrue(failure.exception.committed)
        self.assertNotIn(first_token, ledger.held)
        self.assertIn(second_token, ledger.held)
        state = owner.snapshot()
        self.assertEqual(state["session_id"], "capture-b")
        self.assertEqual(state["frames"], [])
        self.assertEqual(owner.pending_retirements, 2)  # Failed frame and old session.
        self.assertEqual(owner.retry_retired_leases(), 2)
        self.assertEqual(len(ledger.held), 1)  # Only the new capture-session lease.
        owner.append(stamp(0, session="capture-b"), b"actual new-session frame", media_type="image/png")
        owner.close()
        self.assertEqual(ledger.held, {})

    def test_failed_frame_close_keeps_all_retired_ownership_for_a_second_close(self):
        ledger = Ledger()
        owner = frames(ledger)
        owner.begin_session("capture-a")
        owner.append(stamp(), b"actual payload", media_type="image/png")
        ledger.fail_release_once.add(owner._frames[0][1].token)
        with self.assertRaises(temporal.UltraTemporalCleanupError) as failure:
            owner.close()
        self.assertTrue(failure.exception.committed)
        self.assertTrue(owner._closed)
        self.assertGreater(owner.pending_retirements, 0)
        owner.close()
        self.assertEqual(owner.pending_retirements, 0)
        self.assertEqual(ledger.held, {})

    def test_failed_clock_close_keeps_range_lease_retryable_after_publication(self):
        ledger = Ledger()
        owner = clock(ledger)
        owner.begin_session("capture-a")
        owner.admit(stamp())
        range_token = owner._sessions["capture-a"].leases[-1].token
        ledger.fail_release_once.add(range_token)
        with self.assertRaises(temporal.UltraTemporalCleanupError): owner.close()
        self.assertTrue(owner._closed)
        self.assertEqual(owner.pending_retirements, 1)
        self.assertIn(range_token, ledger.held)
        owner.close()
        self.assertEqual(ledger.held, {})

    def test_failed_borrow_mask_retirement_is_explicit_and_does_not_lose_the_frame(self):
        ledger = Ledger()
        owner = frames(ledger)
        owner.begin_session("capture-a")
        owner.append(stamp(), b"actual frame", media_type="image/png")
        with self.assertRaises(temporal.UltraTemporalCleanupError) as failure:
            with owner.borrow() as window:
                self.assertEqual(window.frames[0].payload, b"actual frame")
                mask_token = max(ledger.held)
                ledger.fail_release_once.add(mask_token)
        self.assertTrue(failure.exception.committed)
        self.assertEqual(owner._borrowing, 0)
        self.assertEqual(owner.pending_retirements, 1)
        self.assertIn(mask_token, ledger.held)
        self.assertEqual(len(owner.snapshot()["frames"]), 1)
        owner.retry_retired_leases()
        self.assertNotIn(mask_token, ledger.held)
        owner.close()
        self.assertEqual(ledger.held, {})

    def test_frame_committed_clock_pending_requires_explicit_phase_aware_resume(self):
        clock_ledger, frame_ledger = Ledger(), Ledger()
        observation_owner, frame_owner = clock(clock_ledger), frames(frame_ledger, maximum=1)
        observation_owner.begin_session("capture-a")
        frame_owner.begin_session("capture-a")
        observation_owner.admit(stamp(), apply=lambda receipt: frame_owner.append(
            receipt.stamp, b"first frame", media_type="image/png"))
        frame_ledger.fail_release_once.add(frame_owner._frames[0][1].token)
        neural_boundaries = []
        def initial_apply(receipt):
            frame_owner.append(receipt.stamp, b"second frame", media_type="image/png")
            neural_boundaries.append(receipt.stamp.identity)
        with self.assertRaises(temporal.UltraTemporalCleanupError) as failure:
            observation_owner.admit(stamp(1), apply=initial_apply)
        self.assertTrue(failure.exception.committed)  # Only the frame component.
        self.assertEqual(observation_owner.snapshot()["sessions"][0]["last_sequence"], 0)
        self.assertEqual(frame_owner.snapshot()["last_sequence"], 1)
        self.assertEqual(neural_boundaries, [])
        frame_owner.retry_retired_leases()
        self.assertEqual(observation_owner.snapshot()["sessions"][0]["last_sequence"], 0)
        def resume_after_frame(receipt):
            self.assertEqual(frame_owner.append(receipt.stamp, b"second frame", media_type="image/png").status, "duplicate")
            neural_boundaries.append(receipt.stamp.identity)
        self.assertTrue(observation_owner.admit(stamp(1), apply=resume_after_frame).accepted)
        self.assertEqual(observation_owner.admit(stamp(1), apply=resume_after_frame).status, "duplicate")
        self.assertEqual(neural_boundaries, [("capture-a", 1)])
        observation_owner.close()
        frame_owner.close()
        self.assertEqual(clock_ledger.held, {})
        self.assertEqual(frame_ledger.held, {})

    def test_failed_apply_and_failed_range_rollback_do_not_consume_the_observation(self):
        ledger = Ledger()
        owner = clock(ledger)
        owner.begin_session("capture-a")
        ledger.fail_release_once.add(ledger.next_token)
        def fail(_receipt): raise ValueError("inert later observation phase failed")
        with self.assertRaises(temporal.UltraTemporalCleanupError) as failure:
            owner.admit(stamp(), apply=fail)
        self.assertFalse(failure.exception.committed)
        self.assertEqual(owner.snapshot()["sessions"][0]["ranges"], [])
        self.assertEqual(owner.pending_retirements, 1)
        owner.retry_retired_leases()
        self.assertTrue(owner.admit(stamp()).accepted)
        owner.close()
        self.assertEqual(ledger.held, {})

    def test_frame_retirement_release_callback_cannot_reenter_the_published_window(self):
        ledger = Ledger()
        owner = frames(ledger, maximum=1)
        owner.begin_session("capture-a")
        owner.append(stamp(), b"old frame", media_type="image/png")
        ledger.release_callback = lambda: owner.append(stamp(2), b"callback frame", media_type="image/png")
        owner.append(stamp(1), b"new frame", media_type="image/png")
        self.assertEqual(len(ledger.rejected), 1)
        self.assertEqual([item["stamp"]["sequence"] for item in owner.snapshot()["frames"]], [1])
        owner.close()
        self.assertEqual(ledger.held, {})

    def test_clock_rollback_release_callback_cannot_apply_the_uncommitted_identity(self):
        ledger = Ledger()
        owner = clock(ledger)
        owner.begin_session("capture-a")
        applied = []
        ledger.release_callback = lambda: owner.admit(stamp(), apply=lambda _receipt: applied.append("callback"))
        def fail(_receipt): raise ValueError("later phase failed")
        with self.assertRaisesRegex(ValueError, "later phase"):
            owner.admit(stamp(), apply=fail)
        self.assertEqual(applied, [])
        self.assertEqual(len(ledger.rejected), 1)
        self.assertEqual(owner.snapshot()["sessions"][0]["ranges"], [])
        self.assertTrue(owner.admit(stamp()).accepted)
        owner.close()
        self.assertEqual(ledger.held, {})


if __name__ == "__main__": unittest.main()
