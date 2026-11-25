"""Real raw SQLite rows with admitted native-coordinate reads, no brain."""
import gc
import importlib
import sqlite3
import unittest

import test_ultra_sqlite_state as fixture

torch, O = fixture.torch, fixture.O
G = importlib.import_module(fixture.activity.PACKAGE + ".ultra_history_geometry")
J = importlib.import_module(fixture.activity.PACKAGE + ".ultra_geometry_journal")
H = importlib.import_module(fixture.activity.PACKAGE + ".generation_history")


def record(before, after, ordinal=0, *, parents=None):
    old, new = (before, before * 2, 1, before), (after, after * 2, 1, after)
    if parents is None: scope, a, b, segments = "single", (), (), ((0, 0, before),)
    else:
        scope, a, b = "bridge", *parents
        segments, start, stop = [], 0, 0
        for x, y in zip(a, b): segments.append((start, stop, x)); start += x; stop += y
        segments = tuple(segments)
    return J.WidthRecord(ordinal, scope, "", old, new, a, b, segments, "a" * 64, b"x", b"y")


class NativeHistoricalGeometryTests(unittest.TestCase):
    setUp = fixture.SqliteCases.setUp

    def install(self, owner, records, *, resources=None):
        value = G.issue_history_geometry(owner, records, self.resources if resources is None else resources)
        self.addCleanup(value.close)
        setattr(owner, G.ATTRIBUTE, value)
        return value

    def test_actual_replay_and_cold_reads_preserve_raw_rows_ids_times_and_checksums(self):
        self.replay.append(torch.tensor([1., -0.]))
        self.replay.append(torch.tensor([2., 3., 4., 5.]))
        page = self.working.append(torch.tensor([6., 7.]), {"assemblyId": "source", "custom": "unchanged"})
        before = self.replay.checkpoint(), self.working.checkpoint()
        self.install(self.replay, (record(2, 4),))
        self.install(self.working, (record(2, 4),))
        self.assertIs(type(self.replay), O.DurableReplayBuffer)
        self.assertIs(type(self.working), O.PagedWorkingMemory)
        value = self.replay[0]
        self.assertEqual(value.tolist(), [1., -0., 0., 0.])
        current = self.replay[1]
        self.assertEqual(current.tolist(), [2., 3., 4., 5.])
        hot, metadata = self.working.read(page, touch=False)
        self.assertEqual(hot.tolist(), [6., 7., 0., 0.])
        self.assertEqual(metadata["custom"], "unchanged")
        self.assertEqual((self.replay.checkpoint(), self.working.checkpoint()), before)
        self.assertGreater(self.ledger.status()["ramEscrowBytes"], 0)
        del value, current, hot
        gc.collect(); H.retry_generation_history_cleanup()
        for source in (self.replay, self.working): source.__dict__[G.ATTRIBUTE].close()
        self.assertEqual(self.ledger.status()["ramEscrowBytes"], 0)

    def test_bridge_map_shifts_later_parent_coordinates_and_composes_real_history(self):
        self.replay.append(torch.tensor([1., 2., 3., 4.]))
        self.install(self.replay, (record(4, 6, parents=((2, 2), (4, 2))),
            record(6, 8, 1, parents=((4, 2), (4, 4)))))
        result = self.replay[0]
        self.assertEqual(result.tolist(), [1., 2., 0., 0., 3., 4., 0., 0.])
        del result
        gc.collect(); H.retry_generation_history_cleanup()

    def test_actual_guarded_backend_sql_tensor_promises_do_not_reenter_constructor_callbacks(self):
        construction = importlib.import_module(fixture.activity.PACKAGE + ".ultra_native_construction")
        backend = construction.UltraNativeConstruction("historical-callback-lifetime", resources=self.resources)
        self.addCleanup(backend.close)
        self.replay.append(torch.tensor([1., 2.]))
        page = self.working.append(torch.tensor([3., 4.]), {"assemblyId": "original"})
        before = self.replay.checkpoint(), self.working.checkpoint()
        replay = self.install(self.replay, (record(2, 4),), resources=backend.resources)
        working = self.install(self.working, (record(2, 4),), resources=backend.resources)
        self.assertIs(replay._read_resources, self.resources)
        self.assertIs(working._read_resources, self.resources)
        for _ in range(8):
            self.assertEqual(self.replay[0].tolist(), [1., 2., 0., 0.])
            self.assertEqual(self.working.read(page, touch=False)[0].tolist(), [3., 4., 0., 0.])
        gc.collect(); H.retry_generation_history_cleanup()
        self.assertEqual((self.replay.checkpoint(), self.working.checkpoint()), before)
        # No global callback guard was relaxed to make returned tensors work.
        with backend._callback_phase():
            with self.assertRaisesRegex(RuntimeError, "recursively reenter"):
                backend.resources.acquire(1, "still-forbidden recursive construction")
        replay.close(); working.close(); backend.close()
        self.assertEqual(self.ledger.status()["ramEscrowBytes"], 0)

    def test_same_width_feed_forward_growth_has_identity_despite_parent_segment_boundaries(self):
        source = J.WidthRecord(0, "bridge", "", (4, 8, 1, 4), (4, 12, 1, 4), (2, 2), (2, 2),
            ((0, 0, 2), (2, 2, 2)), "a" * 64, b"x", b"y")
        self.assertNotIn("parentCoordinateSegments", J.encode_width(source))
        self.assertEqual(J.decode_width(J.encode_width(source)), source)
        adapter = self.install(self.replay, (source,))
        value = torch.tensor([1., 2., 3., 4.])
        with adapter.read(self.replay, "[4]", 16) as mapped:
            self.assertIs(mapped(value), value)
        del value
        gc.collect(); H.retry_generation_history_cleanup()

    def test_nested_parent_embedding_maps_real_sql_rows_and_retains_old_flat_wire_identity(self):
        source = J.WidthRecord(0, "bridge", "", (6, 12, 1, 6), (8, 16, 1, 8), (4, 2), (6, 2),
            ((0, 0, 2), (2, 4, 2), (4, 6, 2)), "a" * 64, b"x", b"y",
            (((0, 0, 2), (2, 4, 2)), ((0, 0, 2),)))
        self.assertEqual(J.decode_width(J.encode_width(source)), source)
        self.assertEqual(J.width_embedding((source,), 8, 6, 8), J.canonical_axis_embedding(6, 8, source.segments))
        with self.assertRaisesRegex(ValueError, "no authenticated"):
            J.width_embedding((source,), 8, 4, 8)
        self.replay.append(torch.tensor([1., 2., 3., 4., 5., 6.]))
        before = self.replay.checkpoint()
        self.install(self.replay, (source,))
        self.assertEqual(self.replay[0].tolist(), [1., 2., 0., 0., 3., 4., 5., 6.])
        self.assertEqual(self.replay.checkpoint(), before)
        gc.collect(); H.retry_generation_history_cleanup()

    def test_unknown_width_or_admission_failure_cannot_consume_a_cold_page(self):
        page = self.working.append(torch.tensor([1., 2., 3.]), {"assemblyId": "keep"})
        self.install(self.working, (record(2, 4),))
        before = self.working.checkpoint()
        with self.assertRaisesRegex(G.UltraHistoryGeometryError, "provenance"):
            self.working.page_in(page)
        self.assertEqual(self.working.checkpoint(), before)
        page = self.working.append(torch.tensor([1., 2.]), {"assemblyId": "admit-first"})
        before = self.working.checkpoint()
        with unittest.mock.patch.object(type(self.resources), "acquire", side_effect=RuntimeError("denied")):
            with self.assertRaisesRegex(RuntimeError, "denied"): self.working.page_in(page)
        self.assertEqual(self.working.checkpoint(), before)

    def test_cold_page_in_returns_mapped_vector_and_retires_only_the_addressed_row(self):
        page = self.working.append(torch.tensor([8., 9.]), {"assemblyId": "exact"})
        self.install(self.working, (record(2, 4),))
        result, metadata = self.working.page_in(page)
        self.assertEqual(result.tolist(), [8., 9., 0., 0.])
        self.assertEqual(metadata["pageId"], page)
        self.assertEqual(self.working.checkpoint()["count"], 0)
        del result
        gc.collect(); H.retry_generation_history_cleanup()

    def test_current_width_is_the_exact_original_tensor_object_and_iteration_tracks_sequence_not_offsets(self):
        adapter = self.install(self.replay, (record(2, 4),))
        value = torch.tensor([1., 2., 3., 4.])
        with adapter.read(self.replay, "[4]", 16) as mapped: self.assertIs(mapped(value), value)
        del value
        gc.collect(); H.retry_generation_history_cleanup()
        self.replay.append(torch.tensor([.5, .25]))
        iterator = iter(self.replay)
        first = next(iterator)
        self.replay.append(torch.tensor([2., 3., 4., 5.]))
        second = next(iterator)
        self.assertEqual(first.tolist(), [.5, .25, 0., 0.])
        self.assertEqual(second.tolist(), [2., 3., 4., 5.])
        with self.assertRaises(StopIteration): next(iterator)
        del iterator, first, second
        gc.collect(); H.retry_generation_history_cleanup()

    def test_external_payload_growth_during_admission_refuses_before_unadmitted_blob_decode(self):
        self.replay.append(torch.tensor([1., 2.]))
        self.install(self.replay, (record(2, 4),))
        original = type(self.resources).acquire
        changed = []
        def reserve(hooks, size, purpose):
            if hooks is self.resources and "unchanged historical row" in purpose and not changed:
                changed.append(True)
                with sqlite3.connect(self.replay.path) as external:
                    external.execute("UPDATE replay SET payload=zeroblob(1048576) WHERE sequence=1")
            return original(hooks, size, purpose)
        with unittest.mock.patch.object(type(self.resources), "acquire", reserve), \
                unittest.mock.patch.object(self.replay, "_decode", side_effect=AssertionError("unadmitted raw BLOB decode")):
            with self.assertRaisesRegex(ValueError, "changed during"):
                self.replay[0]
        self.assertTrue(changed)
        self.assertEqual(len(self.replay), 1)


if __name__ == "__main__": unittest.main()
