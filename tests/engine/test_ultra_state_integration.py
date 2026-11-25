"""Cross-owner durable component fixtures, not an integrated Studio brain.

Frames are inert byte payloads, not decoded video or camera evidence. No user
data, neural runtime, application, model training or external tool is used.
"""
from __future__ import annotations

import copy
import importlib
from pathlib import Path
import sys
import tempfile
import types
import unittest

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "owned_ultra_state_integration_fixture"
namespace = types.ModuleType(PACKAGE)
namespace.__path__ = [str(ROOT / "engine/omni_core")]
sys.modules[PACKAGE] = namespace
C = importlib.import_module(PACKAGE + ".ultra_cortex")
T = importlib.import_module(PACKAGE + ".ultra_temporal")
S = importlib.import_module(PACKAGE + ".ultra_state_store")


class UltraOwnedStateIntegrationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="omni-ultra-cross-owner-")
        self.addCleanup(temporary.cleanup)
        self.store = S.UltraStateStore(Path(temporary.name).resolve() / "state", "fixture:owned",
            metadata_budget_bytes=1024 * 1024, payload_budget_bytes=1024 * 1024, chunk_bytes=128)
        self.addCleanup(self.store.close)

    def fixture(self):
        cortex = C.UltraCorticalRegion("fixture:owned:cortex", 2, seed=42)
        clock = T.UltraTemporalClock("fixture:owned:clock", max_sessions=4, max_sequence_ranges=16)
        queue = T.UltraDelayedEventQueue("fixture:owned:queue", max_events=16, max_bytes=65536)
        frames = T.UltraFrameWindow("fixture:owned:frames", max_frames=3, max_bytes=65536)
        for owner in (clock, queue, frames):
            self.addCleanup(owner.close)
        clock.begin_session("capture")
        frames.begin_session("capture")
        for sequence in (0, 1):
            stamp = T.ObservationStamp("capture", sequence, 1000.0 + sequence, 10.0 + .25 * sequence)
            receipt = clock.admit(stamp, apply=lambda admitted: frames.append(admitted.stamp,
                bytes([admitted.stamp.sequence + 1]) * 32, media_type="image/png"))
            self.assertTrue(receipt.accepted)
            cortex.advance([.2 + .1 * sequence, .5])
            cortex.learn([.7, .3])
        clock.advance_internal(.5)
        queue.schedule("IV>V", b"owned-event-bytes", due_at=1.0)
        return cortex, clock, queue, frames

    @staticmethod
    def snapshot(cortex, clock, queue, frames):
        return {"cortex": cortex.capture(), "clock": clock.snapshot(),
                "events": queue.snapshot(binary=True), "frames": frames.snapshot(binary=True)}

    def test_complete_component_frontiers_round_trip_and_next_computation_matches(self):
        cortex, clock, queue, frames = self.fixture()
        saved = self.snapshot(cortex, clock, queue, frames)
        pointer = self.store.save(saved, cortex.revision)
        restored = self.store.load(pointer, lazy=False)
        self.assertEqual(saved, restored)
        resumed = C.UltraCorticalRegion("fixture:owned:cortex", 2, seed=99)
        resumed.restore(restored["cortex"])
        resumed_clock = T.UltraTemporalClock.restore(restored["clock"], owner_id=clock.owner_id)
        resumed_queue = T.UltraDelayedEventQueue.restore(restored["events"], owner_id=queue.owner_id)
        resumed_frames = T.UltraFrameWindow.restore(restored["frames"], owner_id=frames.owner_id)
        for owner in (resumed_clock, resumed_queue, resumed_frames):
            self.addCleanup(owner.close)
        self.assertEqual(cortex.advance([.8, .1]), resumed.advance([.8, .1]))
        self.assertEqual(cortex.learn([.4, .9]), resumed.learn([.4, .9]))
        self.assertEqual(cortex.capture(), resumed.capture())
        duplicate = T.ObservationStamp("capture", 1, 1001.0, 10.25)
        self.assertEqual(resumed_clock.admit(duplicate).status, "duplicate")
        next_stamp = T.ObservationStamp("capture", 2, 1002.0, 10.75)
        self.assertEqual(resumed_clock.admit(next_stamp).elapsed_seconds, .5)
        self.assertEqual(queue.peek_due(1.0), resumed_queue.peek_due(1.0))
        with frames.borrow() as original, resumed_frames.borrow() as actual:
            self.assertEqual(original, actual)
            self.assertEqual(actual.validity, (False, True, True))

    def test_large_temporal_bytes_are_blob_pages_not_base64_metadata(self):
        cortex, clock, queue, frames = self.fixture()
        state = self.snapshot(cortex, clock, queue, frames)
        pointer = self.store.save(state, cortex.revision)
        lazy = self.store.load(pointer, lazy=True)
        blob = lazy["frames"]["frames"][0]["payload"]["bytes"]
        self.assertIsInstance(blob, S.VerifiedBlob)
        self.assertEqual(blob.materialize(), b"\x01" * 32)
        manifest = (self.store.root / pointer.generation / "manifest.json").read_text()
        self.assertNotIn('"base64"', manifest)
        lazy_pointer = self.store.save(lazy, cortex.revision + 1)
        self.assertEqual(self.store.load(lazy_pointer, lazy=False), state)

    def test_binary_temporal_payload_rejects_corruption_and_mixed_encodings(self):
        _cortex, _clock, queue, frames = self.fixture()
        original = queue.snapshot(binary=True)
        corrupt = copy.deepcopy(original)
        corrupt["events"][0]["payload"]["bytes"] = b"different bytes"
        with self.assertRaises(ValueError):
            T.UltraDelayedEventQueue.restore(corrupt, owner_id=queue.owner_id)
        mixed = copy.deepcopy(frames.snapshot(binary=True))
        mixed["frames"][0]["payload"]["base64"] = "AA=="
        with self.assertRaises(ValueError):
            T.UltraFrameWindow.restore(mixed, owner_id=frames.owner_id)
        self.assertEqual(queue.snapshot(binary=True), original)


if __name__ == "__main__":
    unittest.main()
