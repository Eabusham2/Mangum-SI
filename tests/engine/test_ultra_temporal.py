"""Inert Ultra time/event/frame contracts. No model, capture device or training."""
from __future__ import annotations

import copy
import importlib.util
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch


MODULE_NAME = "_omni_ultra_temporal_inert_contract"
SOURCE = Path(__file__).resolve().parents[2] / "engine" / "omni_core" / "ultra_temporal.py"
if MODULE_NAME not in sys.modules:
    spec = importlib.util.spec_from_file_location(MODULE_NAME, SOURCE)
    temporal = importlib.util.module_from_spec(spec)
    sys.modules[MODULE_NAME] = temporal
    spec.loader.exec_module(temporal)
else:
    temporal = sys.modules[MODULE_NAME]


class AllocationFailure(RuntimeError):
    pass


class Ledger:
    """Owned inert reservations; a failed request never manufactures a lease."""

    def __init__(self):
        self.held = {}
        self.next_token = 0
        self.calls = 0
        self.fail_on = None
        self.releases = []

    @property
    def used(self):
        return sum(self.held.values())

    def reserve(self, size, purpose):
        self.calls += 1
        if self.calls == self.fail_on:
            raise AllocationFailure(purpose)
        token = self.next_token
        self.next_token += 1
        self.held[token] = size
        return token

    def release(self, token):
        if token not in self.held:
            raise AssertionError("reservation released twice")
        self.held.pop(token)
        self.releases.append(token)

    def deny_next(self):
        self.fail_on = self.calls + 1

    def hooks(self):
        return temporal.ResourceHooks(self.reserve, self.release)


def stamp(sequence=0, *, session="capture-a", observed=1_000.0, monotonic=10.0):
    return temporal.ObservationStamp(session, sequence, observed, monotonic)


def clock(*, resources=None, sessions=4, ranges=16):
    return temporal.UltraTemporalClock("brain/region/stream", max_sessions=sessions,
                                       max_sequence_ranges=ranges, resources=resources)


def event_queue(*, resources=None, events=8, byte_count=20_000):
    return temporal.UltraDelayedEventQueue("brain/region/stream", max_events=events,
                                           max_bytes=byte_count, resources=resources)


def frame_window(*, resources=None, frames=3, byte_count=20_000):
    return temporal.UltraFrameWindow("brain/region/stream", max_frames=frames,
                                     max_bytes=byte_count, resources=resources)


def encoded_roundtrip(value):
    return json.loads(json.dumps(value, allow_nan=False))


class UltraClockTests(unittest.TestCase):
    def test_observation_elapsed_is_real_and_independent_from_internal_work(self):
        owner = clock()
        owner.begin_session("capture-a")
        owner.advance_internal(900)
        first = owner.admit(stamp())
        self.assertTrue(first.accepted)
        self.assertTrue(first.first_in_session)
        self.assertEqual(first.elapsed_seconds, 0)
        self.assertIsNone(first.wall_clock_delta)
        next_observation = owner.admit(stamp(1, observed=1000.125, monotonic=10.125))
        self.assertEqual(next_observation.elapsed_seconds, 0.125)
        self.assertEqual(next_observation.wall_clock_delta, 0.125)
        self.assertEqual(owner.logical_time, 900)
        owner.advance_internal(1_000_000)
        self.assertEqual(owner.admit(stamp(2, monotonic=10.25)).elapsed_seconds, 0.125)

    def test_real_wall_clock_adjustment_does_not_invent_negative_elapsed_time(self):
        owner = clock()
        owner.begin_session("capture-a")
        owner.admit(stamp())
        receipt = owner.admit(stamp(1, observed=995, monotonic=12))
        self.assertTrue(receipt.accepted)
        self.assertTrue(receipt.wall_clock_regressed)
        self.assertEqual(receipt.wall_clock_delta, -5)
        self.assertEqual(receipt.elapsed_seconds, 2)

    def test_identity_intervals_distinguish_duplicate_from_late_gap(self):
        owner = clock()
        owner.begin_session("capture-a")
        owner.admit(stamp(5))
        receipt = owner.admit(stamp(8, monotonic=11))
        self.assertEqual(receipt.sequence_gap, 2)
        before = owner.snapshot()
        called = []
        self.assertEqual(owner.admit(stamp(5), apply=called.append).status, "duplicate")
        self.assertEqual(owner.admit(stamp(8), apply=called.append).status, "duplicate")
        self.assertEqual(owner.admit(stamp(6), apply=called.append).status, "out_of_order")
        self.assertEqual(owner.snapshot(), before)
        self.assertEqual(called, [])

    def test_capture_sessions_transition_explicitly_and_cannot_be_reactivated(self):
        owner = clock()
        self.assertEqual(owner.admit(stamp()).status, "session_required")
        transition = owner.begin_session("capture-a")
        self.assertTrue(transition.changed)
        owner.admit(stamp())
        self.assertFalse(owner.begin_session("capture-a").changed)
        self.assertEqual(owner.admit(stamp(session="capture-b")).status, "session_required")
        transition = owner.begin_session("capture-b")
        self.assertEqual(transition.previous_session_id, "capture-a")
        self.assertTrue(owner.admit(stamp(session="capture-b", monotonic=0)).first_in_session)
        self.assertEqual(owner.admit(stamp(1)).status, "retired_session")
        with self.assertRaisesRegex(ValueError, "retired"):
            owner.begin_session("capture-a")

    def test_monotonic_regression_is_rejected_without_consuming_identity(self):
        owner = clock()
        owner.begin_session("capture-a")
        owner.admit(stamp())
        before = owner.snapshot()
        self.assertEqual(owner.admit(stamp(1, monotonic=9)).status, "clock_regressed")
        self.assertEqual(owner.snapshot(), before)
        self.assertTrue(owner.admit(stamp(1, monotonic=11)).accepted)

    def test_capacity_pause_keeps_all_identities_and_allows_contiguous_extension(self):
        owner = clock(sessions=1, ranges=2)
        owner.begin_session("capture-a")
        owner.admit(stamp(0))
        owner.admit(stamp(2))
        before = owner.snapshot()
        with self.assertRaises(temporal.UltraTemporalPause):
            owner.admit(stamp(4))
        with self.assertRaises(temporal.UltraTemporalPause):
            owner.begin_session("capture-b")
        self.assertEqual(owner.snapshot(), before)
        self.assertTrue(owner.admit(stamp(3)).accepted)
        self.assertEqual(owner.snapshot()["sessions"][0]["ranges"], [[0, 0], [2, 3]])

    def test_reservation_and_failed_apply_are_atomic_and_retryable(self):
        ledger = Ledger()
        owner = clock(resources=ledger.hooks())
        owner.begin_session("capture-a")
        before, held = owner.snapshot(), dict(ledger.held)
        ledger.deny_next()
        with self.assertRaises(AllocationFailure):
            owner.admit(stamp())
        self.assertEqual(owner.snapshot(), before)
        self.assertEqual(ledger.held, held)
        ledger.fail_on = None

        def failed_application(_receipt):
            raise AllocationFailure("downstream frame reservation")

        with self.assertRaises(AllocationFailure):
            owner.admit(stamp(), apply=failed_application)
        self.assertEqual(owner.snapshot(), before)
        self.assertEqual(ledger.held, held)
        receipts = []
        self.assertTrue(owner.admit(stamp(), apply=receipts.append).accepted)
        owner.admit(stamp(), apply=receipts.append)
        self.assertEqual(len(receipts), 1)

    def test_application_cannot_recursively_change_capture_or_logical_time(self):
        owner = clock()
        owner.begin_session("capture-a")
        before = owner.snapshot()
        for mutate in (lambda _receipt: owner.begin_session("capture-b"),
                       lambda _receipt: owner.advance_internal(10),
                       lambda _receipt: owner.admit(stamp(1)),
                       lambda _receipt: owner.close()):
            with self.subTest(mutate=mutate), self.assertRaisesRegex(RuntimeError, "recursively"):
                owner.admit(stamp(), apply=mutate)
            self.assertEqual(owner.snapshot(), before)

    def test_snapshot_restore_keeps_simulation_time_and_retired_duplicate_ledger(self):
        owner = clock()
        owner.begin_session("capture-a")
        owner.admit(stamp(3))
        owner.admit(stamp(5, monotonic=11))
        owner.begin_session("capture-b")
        owner.admit(stamp(0, session="capture-b", observed=5, monotonic=0))
        owner.advance_internal(123.5)
        saved = encoded_roundtrip(owner.snapshot())
        restored = temporal.UltraTemporalClock.restore(saved, owner_id=owner.owner_id)
        self.assertEqual(restored.snapshot(), saved)
        self.assertEqual(restored.admit(stamp()).status, "retired_session")
        self.assertEqual(restored.admit(stamp(0, session="capture-b", observed=5, monotonic=0)).status,
                         "duplicate")
        self.assertEqual(restored.admit(stamp(1, session="capture-b", observed=6, monotonic=1)).elapsed_seconds, 1)
        self.assertEqual(restored.logical_time, 123.5)

    def test_restore_does_not_resurrect_a_retired_capture_session(self):
        owner = clock()
        owner.begin_session("capture-a")
        owner.begin_session("capture-b")
        state = owner.snapshot()
        state["active_session_id"] = "capture-a"
        with self.assertRaisesRegex(ValueError, "newest"):
            temporal.UltraTemporalClock.restore(state, owner_id=owner.owner_id)

    def test_corrupt_clock_state_is_rejected_before_acquiring_resources(self):
        owner = clock()
        owner.begin_session("capture-a")
        owner.admit(stamp())
        saved = owner.snapshot()
        changes = [lambda state: state.update(version=True),
                   lambda state: state.update(owner_id="different-brain"),
                   lambda state: state.update(logical_time=float("nan")),
                   lambda state: state.update(active_session_id="unknown"),
                   lambda state: state["sessions"][0].update(last_sequence=10),
                   lambda state: state["sessions"][0].update(ranges=[[0, 0], [1, 2]]),
                   lambda state: state["sessions"].append(copy.deepcopy(state["sessions"][0]))]
        for change in changes:
            corrupt, ledger = copy.deepcopy(saved), Ledger()
            change(corrupt)
            with self.subTest(state=corrupt), self.assertRaises(ValueError):
                temporal.UltraTemporalClock.restore(corrupt, owner_id=owner.owner_id, resources=ledger.hooks())
            self.assertEqual(ledger.calls, 0)

    def test_restore_resource_failure_releases_every_prior_reservation(self):
        owner = clock()
        owner.begin_session("capture-a")
        owner.admit(stamp(0))
        owner.admit(stamp(2))
        ledger = Ledger()
        ledger.fail_on = 3
        with self.assertRaises(AllocationFailure):
            temporal.UltraTemporalClock.restore(owner.snapshot(), owner_id=owner.owner_id,
                                                  resources=ledger.hooks())
        self.assertEqual(ledger.used, 0)
        self.assertEqual(len(ledger.releases), 2)

    def test_invalid_time_and_bool_sequence_never_mutate_state(self):
        for invalid in (-1, True, float("nan"), float("inf"), "1", 10**500):
            with self.subTest(value=invalid), self.assertRaises(ValueError):
                stamp(monotonic=invalid)
        with self.assertRaises(ValueError):
            stamp(True)
        with self.assertRaises(ValueError):
            stamp(1 << 63)
        owner = clock()
        owner.advance_internal(1e308)
        with self.assertRaises(ValueError):
            owner.advance_internal(1e308)
        self.assertEqual(owner.logical_time, 1e308)

    def test_clock_close_is_idempotent_and_releases_all_owned_ledger_state(self):
        ledger = Ledger()
        owner = clock(resources=ledger.hooks())
        owner.begin_session("capture-a")
        owner.admit(stamp())
        owner.close()
        owner.close()
        self.assertEqual(ledger.used, 0)
        with self.assertRaises(RuntimeError):
            owner.admit(stamp(1))


class UltraDelayedEventTests(unittest.TestCase):
    def test_due_order_is_stable_and_internal_not_wall_clock_time(self):
        queue = event_queue()
        later = queue.schedule("III-to-I", b"late", due_at=20)
        first = queue.schedule("IV-to-II", b"first", due_at=4)
        tied = queue.schedule("II-to-V", b"tied", due_at=4)
        self.assertIsNone(queue.peek_due(3.999))
        self.assertEqual(queue.peek_due(4), first)
        queue.acknowledge(first.ordinal)
        self.assertEqual(queue.peek_due(4), tied)
        queue.acknowledge(tied.ordinal)
        self.assertIsNone(queue.peek_due(19))
        self.assertEqual(queue.peek_due(20), later)

    def test_peek_failed_consumer_and_invalid_acknowledgment_preserve_work(self):
        queue = event_queue()
        first = queue.schedule("path", b"actual pending work", due_at=1)
        second = queue.schedule("path", b"other work", due_at=2)
        before = queue.snapshot()
        with self.assertRaises(RuntimeError):
            _event = queue.peek_due(3)
            raise RuntimeError("owner transaction rolled back before acknowledgment")
        with self.assertRaises(ValueError):
            queue.acknowledge(second.ordinal)
        self.assertEqual(queue.snapshot(), before)
        self.assertEqual(queue.peek_due(3), first)

    def test_queue_capacity_and_reservation_failure_do_not_drop_or_renumber(self):
        ledger = Ledger()
        queue = event_queue(resources=ledger.hooks(), events=2)
        first = queue.schedule("path", b"a", due_at=5)
        before, held = queue.snapshot(), dict(ledger.held)
        ledger.deny_next()
        with self.assertRaises(AllocationFailure):
            queue.schedule("path", b"b", due_at=1)
        self.assertEqual(queue.snapshot(), before)
        self.assertEqual(ledger.held, held)
        ledger.fail_on = None
        second = queue.schedule("path", b"b", due_at=1)
        self.assertEqual(second.ordinal, first.ordinal + 1)
        before = queue.snapshot()
        with self.assertRaises(temporal.UltraTemporalPause):
            queue.schedule("path", b"c", due_at=0)
        self.assertEqual(queue.snapshot(), before)
        self.assertEqual(queue.pending_count, 2)

    def test_acknowledge_releases_exact_owned_bytes_and_close_releases_rest(self):
        ledger = Ledger()
        queue = event_queue(resources=ledger.hooks())
        queue.schedule("a", b"small", due_at=0)
        queue.schedule("a-much-longer-path", b"a larger payload", due_at=1)
        self.assertEqual(queue.retained_bytes, ledger.used)
        queue.acknowledge(queue.peek_due(0).ordinal)
        self.assertEqual(queue.retained_bytes, ledger.used)
        self.assertEqual(queue.pending_count, 1)
        queue.close()
        queue.close()
        self.assertEqual(ledger.used, 0)

    def test_event_snapshot_roundtrip_keeps_bytes_order_and_next_identity(self):
        queue = event_queue()
        consumed = queue.schedule("a", b"\x00\xff\x01", due_at=0)
        queue.acknowledge(consumed.ordinal)
        queue.schedule("b", b"\x02\x00\x10", due_at=1.5)
        queue.schedule("a", b"third", due_at=1.5)
        saved = encoded_roundtrip(queue.snapshot())
        restored = temporal.UltraDelayedEventQueue.restore(saved, owner_id=queue.owner_id)
        self.assertEqual(restored.snapshot(), saved)
        self.assertEqual(restored.peek_due(1.5).payload, b"\x02\x00\x10")
        self.assertEqual(restored.schedule("next", b"4", due_at=2).ordinal, 3)

    def test_payload_decode_happens_only_after_its_resource_reservation(self):
        queue = event_queue()
        queue.schedule("a", b"payload", due_at=0)
        ledger = Ledger()
        ledger.deny_next()
        with patch.object(temporal, "_read_payload", side_effect=AssertionError("decoded before admission")):
            with self.assertRaises(AllocationFailure):
                temporal.UltraDelayedEventQueue.restore(queue.snapshot(), owner_id=queue.owner_id,
                                                         resources=ledger.hooks())

    def test_restore_failure_or_corrupt_payload_releases_all_allocations(self):
        queue = event_queue()
        queue.schedule("a", b"first", due_at=0)
        queue.schedule("b", b"second", due_at=1)
        saved = queue.snapshot()
        ledger = Ledger()
        ledger.fail_on = 2
        with self.assertRaises(AllocationFailure):
            temporal.UltraDelayedEventQueue.restore(saved, owner_id=queue.owner_id, resources=ledger.hooks())
        self.assertEqual(ledger.used, 0)
        ledger = Ledger()
        saved["events"][1]["payload"]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "checksum"):
            temporal.UltraDelayedEventQueue.restore(saved, owner_id=queue.owner_id, resources=ledger.hooks())
        self.assertEqual(ledger.used, 0)

    def test_invalid_event_snapshot_and_limits_are_rejected(self):
        queue = event_queue()
        queue.schedule("a", b"first", due_at=0)
        queue.schedule("b", b"second", due_at=1)
        saved = queue.snapshot()
        changes = [lambda state: state.update(version=2),
                   lambda state: state.update(owner_id="another-brain"),
                   lambda state: state.update(next_ordinal=1),
                   lambda state: state.update(max_bytes=10),
                   lambda state: state["events"].reverse(),
                   lambda state: state["events"][1].update(ordinal=0),
                   lambda state: state["events"][0].update(due_at=float("nan")),
                   lambda state: state["events"][0]["payload"].update(base64="????")]
        for change in changes:
            corrupt = copy.deepcopy(saved)
            change(corrupt)
            with self.subTest(state=corrupt), self.assertRaises(ValueError):
                temporal.UltraDelayedEventQueue.restore(corrupt, owner_id=queue.owner_id)

    def test_invalid_mutable_payload_and_oversize_event_leave_queue_empty(self):
        queue = event_queue(byte_count=600)
        with self.assertRaises(ValueError):
            queue.schedule("path", bytearray(b"mutable"), due_at=0)
        with self.assertRaises(temporal.UltraTemporalPause):
            queue.schedule("path", b"x" * 100, due_at=0)
        self.assertEqual(queue.pending_count, 0)
        self.assertEqual(queue.snapshot()["next_ordinal"], 0)


class UltraFrameWindowTests(unittest.TestCase):
    def test_partial_window_masks_missing_slots_without_repeating_frames(self):
        window = frame_window(frames=4)
        window.begin_session("capture-a")
        with window.borrow() as empty:
            self.assertEqual(empty.validity, (False, False, False, False))
            self.assertEqual(empty.frames, ())
        window.append(stamp(0), b"real frame zero", media_type="image/png")
        window.append(stamp(2, monotonic=10.5), b"real frame two", media_type="image/png")
        with window.borrow() as recent:
            self.assertEqual(recent.validity, (False, False, True, True))
            self.assertEqual(recent.samples[:2], (None, None))
            self.assertFalse(recent.complete)
            self.assertEqual([item.stamp.sequence for item in recent.frames], [0, 2])
            self.assertEqual([item.stamp.monotonic_at for item in recent.frames], [10, 10.5])
            self.assertEqual([item.payload for item in recent.frames], [b"real frame zero", b"real frame two"])

    def test_identical_pixels_from_distinct_real_captures_remain_valid(self):
        window = frame_window(frames=2)
        window.begin_session("capture-a")
        window.append(stamp(), b"stationary screen", media_type="image/png")
        window.append(stamp(1, monotonic=11), b"stationary screen", media_type="image/png")
        with window.borrow() as recent:
            self.assertTrue(recent.complete)
            self.assertNotEqual(recent.frames[0].stamp.identity, recent.frames[1].stamp.identity)

    def test_rolling_eviction_is_explicit_ordered_and_releases_old_bytes(self):
        ledger = Ledger()
        window = frame_window(frames=2, resources=ledger.hooks())
        window.begin_session("capture-a")
        window.append(stamp(), b"zero", media_type="image/png")
        window.append(stamp(1, monotonic=11), b"one", media_type="image/png")
        receipt = window.append(stamp(2, monotonic=12), b"two", media_type="image/png")
        self.assertEqual(receipt.evicted, (("capture-a", 0),))
        with window.borrow() as recent:
            self.assertEqual([item.stamp.sequence for item in recent.frames], [1, 2])
        self.assertEqual(len(ledger.held), 3)  # Session plus two real frames.
        window.close()
        self.assertEqual(ledger.used, 0)

    def test_byte_budget_can_evict_more_than_frame_count_requires(self):
        window = frame_window(frames=5, byte_count=1600)
        window.begin_session("capture-a")
        window.append(stamp(), b"0" * 100, media_type="image/png")
        receipt = window.append(stamp(1), b"1" * 100, media_type="image/png")
        self.assertEqual(receipt.evicted, (("capture-a", 0),))
        with window.borrow() as recent:
            self.assertEqual([item.stamp.sequence for item in recent.frames], [1])
        self.assertLessEqual(window.retained_bytes, window.max_bytes)

    def test_failed_frame_reservation_precedes_eviction_and_preserves_retry(self):
        ledger = Ledger()
        window = frame_window(frames=1, resources=ledger.hooks())
        window.begin_session("capture-a")
        window.append(stamp(), b"keep me", media_type="image/png")
        before, held = window.snapshot(), dict(ledger.held)
        ledger.deny_next()
        with self.assertRaises(AllocationFailure):
            window.append(stamp(1, monotonic=11), b"new frame", media_type="image/png")
        self.assertEqual(window.snapshot(), before)
        self.assertEqual(ledger.held, held)
        ledger.fail_on = None
        self.assertTrue(window.append(stamp(1, monotonic=11), b"new frame", media_type="image/png").accepted)

    def test_clock_and_frame_admission_can_fail_and_retry_as_one_boundary(self):
        ledger = Ledger()
        owner = clock()
        owner.begin_session("capture-a")
        window = frame_window(resources=ledger.hooks())
        window.begin_session("capture-a")
        before = owner.snapshot()
        ledger.deny_next()

        def append(receipt):
            self.assertTrue(window.append(receipt.stamp, b"real capture", media_type="image/png").accepted)

        with self.assertRaises(AllocationFailure):
            owner.admit(stamp(), apply=append)
        self.assertEqual(owner.snapshot(), before)
        ledger.fail_on = None
        self.assertTrue(owner.admit(stamp(), apply=append).accepted)
        self.assertEqual(owner.admit(stamp(), apply=append).status, "duplicate")
        with window.borrow() as recent:
            self.assertEqual(len(recent.frames), 1)

    def test_duplicate_late_or_regressed_frames_do_not_change_window(self):
        window = frame_window()
        window.begin_session("capture-a")
        window.append(stamp(2), b"real", media_type="image/png")
        before = window.snapshot()
        cases = [(stamp(2), "duplicate"), (stamp(1), "out_of_order"),
                 (stamp(3, monotonic=9), "clock_regressed"),
                 (stamp(3, session="unknown"), "session_required")]
        for incoming, status in cases:
            self.assertEqual(window.append(incoming, b"not admitted", media_type="image/png").status, status)
            self.assertEqual(window.snapshot(), before)

    def test_session_change_never_mixes_old_and_new_capture_frames(self):
        window = frame_window()
        window.begin_session("capture-a")
        window.append(stamp(), b"old session", media_type="image/png")
        self.assertEqual(window.begin_session("capture-b"), (("capture-a", 0),))
        self.assertTrue(window.append(stamp(session="capture-b", monotonic=0), b"new", media_type="image/png").accepted)
        with window.borrow() as recent:
            self.assertEqual(recent.session_id, "capture-b")
            self.assertEqual([frame.payload for frame in recent.frames], [b"new"])

    def test_session_reservation_failure_keeps_prior_window_and_session(self):
        ledger = Ledger()
        window = frame_window(resources=ledger.hooks())
        window.begin_session("capture-a")
        window.append(stamp(), b"keep me", media_type="image/png")
        before, held = window.snapshot(), dict(ledger.held)
        ledger.deny_next()
        with self.assertRaises(AllocationFailure):
            window.begin_session("capture-b")
        self.assertEqual(window.snapshot(), before)
        self.assertEqual(ledger.held, held)

    def test_borrow_keeps_leases_and_rejects_reentrant_eviction_or_close(self):
        ledger = Ledger()
        window = frame_window(resources=ledger.hooks())
        window.begin_session("capture-a")
        window.append(stamp(), b"borrowed", media_type="image/png")
        held = dict(ledger.held)
        with window.borrow() as recent:
            with window.borrow() as nested:
                self.assertEqual(recent.frames, nested.frames)
            for mutate in (lambda: window.append(stamp(1), b"new", media_type="image/png"),
                           lambda: window.begin_session("capture-b"), lambda: window.close()):
                with self.assertRaisesRegex(RuntimeError, "borrowed"):
                    mutate()
            self.assertTrue(all(ledger.held[token] == size for token, size in held.items()))
            self.assertEqual(len(ledger.held), len(held) + 1)  # Borrowed mask is separately admitted.
        self.assertEqual(ledger.held, held)
        self.assertTrue(window.append(stamp(1), b"new", media_type="image/png").accepted)

    def test_frame_snapshot_restores_real_bytes_mask_and_capture_cursor(self):
        window = frame_window(frames=4)
        window.begin_session("capture-a")
        window.append(stamp(5), b"\x00\xffPNG", media_type="image/png")
        window.append(stamp(7, monotonic=11), b"\x00\xffJPEG", media_type="image/jpeg")
        saved = encoded_roundtrip(window.snapshot())
        restored = temporal.UltraFrameWindow.restore(saved, owner_id=window.owner_id)
        self.assertEqual(restored.snapshot(), saved)
        with restored.borrow() as recent:
            self.assertEqual(recent.validity, (False, False, True, True))
            self.assertEqual([item.payload for item in recent.frames], [b"\x00\xffPNG", b"\x00\xffJPEG"])
        self.assertEqual(restored.append(stamp(7), b"duplicate", media_type="image/png").status, "duplicate")

    def test_restore_reserves_before_decoding_and_releases_partial_failure(self):
        window = frame_window()
        window.begin_session("capture-a")
        window.append(stamp(), b"first", media_type="image/png")
        window.append(stamp(1), b"second", media_type="image/png")
        ledger = Ledger()
        ledger.fail_on = 2  # Session succeeds, first payload admission is denied.
        with patch.object(temporal, "_read_payload", side_effect=AssertionError("decoded before admission")):
            with self.assertRaises(AllocationFailure):
                temporal.UltraFrameWindow.restore(window.snapshot(), owner_id=window.owner_id,
                                                    resources=ledger.hooks())
        self.assertEqual(ledger.used, 0)
        ledger = Ledger()
        ledger.fail_on = 3
        with self.assertRaises(AllocationFailure):
            temporal.UltraFrameWindow.restore(window.snapshot(), owner_id=window.owner_id,
                                                resources=ledger.hooks())
        self.assertEqual(ledger.used, 0)

    def test_invalid_frame_snapshot_is_rejected_without_adopting_partial_state(self):
        window = frame_window()
        window.begin_session("capture-a")
        window.append(stamp(), b"first", media_type="image/png")
        window.append(stamp(1, monotonic=11), b"second", media_type="image/png")
        saved = window.snapshot()
        changes = [lambda state: state.update(version=100),
                   lambda state: state.update(owner_id="another-brain"),
                   lambda state: state.update(session_id=None),
                   lambda state: state.update(last_sequence=10),
                   lambda state: state.update(last_monotonic_at=0),
                   lambda state: state.update(max_bytes=1),
                   lambda state: state["frames"].reverse(),
                   lambda state: state["frames"][0]["stamp"].update(session_id="other-session"),
                   lambda state: state["frames"][0]["payload"].update(sha256="0" * 64)]
        for change in changes:
            corrupt, ledger = copy.deepcopy(saved), Ledger()
            change(corrupt)
            with self.subTest(state=corrupt), self.assertRaises(ValueError):
                temporal.UltraFrameWindow.restore(corrupt, owner_id=window.owner_id, resources=ledger.hooks())
            self.assertEqual(ledger.used, 0)

    def test_oversize_frame_is_rejected_without_losing_existing_real_frame(self):
        window = frame_window(byte_count=800)
        window.begin_session("capture-a")
        window.append(stamp(), b"small", media_type="image/png")
        before = window.snapshot()
        with self.assertRaises(temporal.UltraTemporalPause):
            window.append(stamp(1), b"x" * 200, media_type="image/png")
        self.assertEqual(window.snapshot(), before)

    def test_empty_frame_and_denied_borrow_do_not_create_fake_samples_or_leak(self):
        ledger = Ledger()
        window = frame_window(resources=ledger.hooks())
        window.begin_session("capture-a")
        with self.assertRaisesRegex(ValueError, "empty"):
            window.append(stamp(), b"", media_type="image/png")
        window.append(stamp(), b"real", media_type="image/png")
        before, held = window.snapshot(), dict(ledger.held)
        ledger.deny_next()
        with self.assertRaises(AllocationFailure):
            with window.borrow():
                self.fail("denied borrowed mask was allocated")
        self.assertEqual(window.snapshot(), before)
        self.assertEqual(ledger.held, held)

    def test_empty_and_closed_windows_have_no_fabricated_payloads(self):
        ledger = Ledger()
        window = frame_window(resources=ledger.hooks())
        restored = temporal.UltraFrameWindow.restore(window.snapshot(), owner_id=window.owner_id)
        with restored.borrow() as recent:
            self.assertEqual(recent.frames, ())
            self.assertIsNone(recent.session_id)
        window.begin_session("capture-a")
        window.append(stamp(), b"actual", media_type="image/png")
        window.close()
        window.close()
        self.assertEqual(ledger.used, 0)
        with self.assertRaises(RuntimeError):
            with window.borrow():
                self.fail("closed window was readable")


class ResourceHooksTests(unittest.TestCase):
    def test_denial_return_and_lease_token_release_are_explicit(self):
        hooks = temporal.ResourceHooks(lambda _size, _purpose: None)
        with self.assertRaises(temporal.UltraTemporalPause):
            hooks.acquire(1, "denied")

        class Token:
            def __init__(self): self.releases = 0
            def release(self): self.releases += 1

        token = Token()
        lease = temporal.ResourceHooks(lambda _size, _purpose: token).acquire(1, "owned")
        lease.release()
        lease.release()
        self.assertEqual(token.releases, 1)


if __name__ == "__main__":
    unittest.main()
