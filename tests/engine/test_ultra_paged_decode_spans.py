"""Tiny packed SSD row/embedding primitives; no brain, decoder or training."""
from __future__ import annotations

import importlib
import ast
import inspect
import sys
import textwrap
import types
import unittest
from unittest.mock import patch

from .test_ultra_paged_connections import PagedCases as _Fixture, P, C, S


def ordinary_decode(matrix, row_start, row_count, column_start, column_count):
    """Literal original per-contact decode, including its existing admission."""
    matrix._tile_geometry(row_start, row_count, column_start, column_count)
    with matrix.pool._temporary(8192 + row_count * column_count * 40, "Ultra bounded integer tile decode"):
        return tuple(
            tuple((matrix._code("signs", row, col, matrix.columns, 2) - 1)
                * (matrix._code("strengths", row, col, matrix.columns, 5) + 1)
                for col in range(column_start, column_start + column_count))
            for row in range(row_start, row_start + row_count))


class UltraPagedDecodeSpanTests(unittest.TestCase):
    setUp = _Fixture.setUp
    cleanup = _Fixture.cleanup
    keep = _Fixture.keep
    fixture = _Fixture.fixture
    convert = _Fixture.convert

    def test_decode_retains_literal_original_body_without_grouped_guard_tax(self):
        source = textwrap.dedent(inspect.getsource(P.UltraPagedConnectionMatrix.decode_tile))
        function = ast.parse(source).body[0]
        self.assertEqual(len(function.body), 2)
        self.assertIsInstance(function.body[1], ast.With)
        self.assertEqual(len(function.body[1].body), 1)
        self.assertIsInstance(function.body[1].body[0], ast.Return)
        self.assertNotIn("_warm_packed_slice", source)

    def test_exact_levels_offsets_row_padding_and_page_tails(self):
        for rows, columns in ((1, 8), (7, 39), (3, 257)):
            resident = self.fixture(rows, columns)
            matrix = self.convert(resident)
            for row in range(rows):
                height = min(2, rows - row)
                for column in (0, 1, 2, 3, 4, 5, 6, 7, 8, 17, 31, columns - 1):
                    if column >= columns: continue
                    for width in (0, 1, 7, 8, 9, 17, 33, columns):
                        width = min(width, columns - column)
                        with self.subTest(rows=rows, columns=columns, row=row, column=column, width=width):
                            self.assertEqual(matrix.decode_tile(row, height, column, width),
                                resident.decode_tile(row, height, column, width))
            self.assertEqual(matrix.decode_tile(rows, 0, columns, 0), ())
            self.assertEqual(matrix.decode_tile(rows, 0, 0, columns), ())

    def test_profiled_reads_keep_the_literal_contact_sequence(self):
        matrix = self.convert(self.fixture(2, 39))
        code = P._Stream.read.__code__
        streams = {id(matrix._streams[role]) for role in ("signs", "strengths")}
        def count(operation):
            calls = []
            previous = sys.getprofile()
            def trace(frame, event, _argument):
                if event == "call" and frame.f_code is code and id(frame.f_locals.get("self")) in streams:
                    calls.append((frame.f_locals["start"], frame.f_locals["count"]))
            try:
                sys.setprofile(trace)
                result = operation()
            finally: sys.setprofile(previous)
            return result, calls
        actual, spans = count(lambda: matrix.decode_tile(0, 2, 5, 31))
        expected, contacts = count(lambda: ordinary_decode(matrix, 0, 2, 5, 31))
        self.assertEqual(actual, expected)
        self.assertEqual(len(spans), 124)
        self.assertEqual(len(contacts), 124)
        small, small_calls = count(lambda: matrix.decode_tile(0, 1, 1, 7))
        self.assertEqual(small, ordinary_decode(matrix, 0, 1, 1, 7))
        self.assertEqual(len(small_calls), 14)

    def test_effectful_profile_and_trace_on_original_reader_preserve_values(self):
        matrix = self.convert(self.fixture(3, 39))
        self.pool.set_cache_budget(8192)
        ordinary_decode(matrix, 1, 1, 3, 23)
        code, stride = P.UltraPagedConnectionMatrix._code.__code__, P._stride
        pristine = ordinary_decode(matrix, 1, 1, 3, 23)
        for install, query in ((sys.setprofile, sys.getprofile), (sys.settrace, sys.gettrace)):
            def run(operation):
                calls = []
                def callback(frame, event, _argument):
                    if event == "call" and frame.f_code is code:
                        calls.append(1)
                        P._stride = lambda _columns, _bits: 0
                    return callback
                previous = query()
                try:
                    install(callback)
                    result = operation()
                finally:
                    install(previous)
                    P._stride = stride
                return result, calls
            actual, calls = run(lambda: matrix.decode_tile(1, 1, 3, 23))
            expected, original_calls = run(lambda: ordinary_decode(matrix, 1, 1, 3, 23))
            self.assertEqual(actual, expected)
            self.assertNotEqual(actual, pristine)
            self.assertEqual(len(calls), len(original_calls))
            self.assertEqual(len(calls), 46)

    @unittest.skipUnless(hasattr(sys, "monitoring"), "requires official PEP669 API")
    def test_global_and_freed_local_reader_callbacks_keep_literal_results(self):
        matrix = self.convert(self.fixture(3, 39))
        self.pool.set_cache_budget(8192)
        ordinary_decode(matrix, 1, 1, 3, 23)
        monitoring = sys.monitoring
        tool = next((value for value in range(6) if monitoring.get_tool(value) is None), None)
        if tool is None: self.skipTest("all monitoring IDs are owned")
        code, stride = P.UltraPagedConnectionMatrix._code.__code__, P._stride
        for local in (False, True):
            def run(operation):
                calls = []
                def callback(current, *_arguments):
                    if current is code:
                        calls.append(1)
                        P._stride = lambda _columns, _bits: 0
                monitoring.use_tool_id(tool, "packed-span-observer")
                try:
                    monitoring.register_callback(tool, monitoring.events.PY_START, callback)
                    if local:
                        monitoring.set_local_events(tool, code, monitoring.events.PY_START)
                        monitoring.free_tool_id(tool)
                        self.assertIsNone(monitoring.get_tool(tool))
                    else:
                        monitoring.set_events(tool, monitoring.events.PY_START)
                    return operation(), calls
                finally:
                    if monitoring.get_tool(tool) is None:
                        monitoring.use_tool_id(tool, "packed-span-cleanup")
                    monitoring.set_events(tool, 0)
                    monitoring.set_local_events(tool, code, 0)
                    monitoring.register_callback(tool, monitoring.events.PY_START, None)
                    monitoring.free_tool_id(tool)
                    P._stride = stride
            actual, calls = run(lambda: matrix.decode_tile(1, 1, 3, 23))
            expected, original_calls = run(lambda: ordinary_decode(matrix, 1, 1, 3, 23))
            self.assertEqual(actual, expected)
            self.assertEqual(len(calls), len(original_calls))
            self.assertEqual(len(calls), 46)

    def test_warm_extent_proof_skips_no_resource_hooks_and_holds_existing_lock(self):
        import threading
        matrix = self.convert(self.fixture(3, 39))
        self.pool.set_cache_budget(8192)
        expected = ordinary_decode(matrix, 0, 1, 3, 23)
        held, calls = threading.Event(), []
        def forbidden(purpose):
            if "bounded packed page read" in purpose:
                raise AssertionError("warm grouped read invoked a resource hook")
            calls.append(purpose)
        self.ledger.probe = forbidden
        try:
            with P._warm_packed_slice(matrix, 0, 1, 3, 23, P._ROLES[:2]) as grouped:
                self.assertTrue(grouped)
                thread = threading.Thread(target=lambda: (self.pool._lock.acquire(), held.set(), self.pool._lock.release()))
                thread.start()
                self.assertFalse(held.wait(.01))
                self.assertEqual(matrix.decode_tile(0, 1, 3, 23), expected)
            thread.join(1)
            self.assertTrue(held.is_set())
        finally: self.ledger.probe = None
        self.assertEqual(calls, ["Ultra bounded integer tile decode"])

        self.pool.set_cache_budget(0)
        def run(operation):
            seen = []
            self.ledger.probe = lambda purpose: seen.append(purpose)
            try: result = operation()
            finally: self.ledger.probe = None
            return result, seen
        actual, calls = run(lambda: matrix.decode_tile(1, 1, 3, 23))
        expected, original_calls = run(lambda: ordinary_decode(matrix, 1, 1, 3, 23))
        self.assertEqual(actual, expected)
        self.assertEqual(calls, original_calls)
        self.assertGreater(len(calls), 46)

    def test_partial_or_custom_cache_and_modified_read_defaults_stay_literal(self):
        matrix = self.convert(self.fixture(3, 39))
        self.pool.set_cache_budget(8192)
        ordinary_decode(matrix, 0, 1, 3, 23)
        with P._warm_packed_slice(matrix, 0, 1, 3, 23, P._ROLES[:2]) as grouped:
            self.assertTrue(grouped)
        self.pool.trim_cache(0)
        matrix._streams["signs"].read(0, 1)
        with P._warm_packed_slice(matrix, 1, 1, 3, 23, P._ROLES[:2]) as grouped:
            self.assertFalse(grouped)
        function = P._Stream.read
        defaults = function.__defaults__
        try:
            function.__defaults__ = (0,)
            self.assertFalse(P._canonical_packed_slice_source(matrix))
        finally: function.__defaults__ = defaults

    def test_cached_multi_page_span_declines_and_keeps_exact_lru_and_next_hook_calls(self):
        matrix = self.convert(self.fixture(3, 39))
        self.pool.set_cache_budget(8192)
        ordinary_decode(matrix, 1, 1, 3, 23)
        with P._warm_packed_slice(matrix, 1, 1, 3, 23, P._ROLES[:2]) as grouped:
            self.assertFalse(grouped)
        def run(operation):
            self.pool.set_cache_budget(8192)
            self.pool.trim_cache(0)
            ordinary_decode(matrix, 1, 1, 3, 23)
            self.pool.set_cache_budget(self.pool.cached_bytes)
            calls = []
            self.ledger.probe = lambda purpose: calls.append(purpose)
            try:
                value = operation()
                order = tuple(self.pool._cache)
                matrix._streams["strengths"].read(70, 1)
                return value, order, tuple(self.pool._cache), calls
            finally: self.ledger.probe = None
        self.assertEqual(run(lambda: matrix.decode_tile(1, 1, 3, 23)),
            run(lambda: ordinary_decode(matrix, 1, 1, 3, 23)))

    def test_extent_endpoints_distinguish_single_page_and_crossing_rows(self):
        original = self.fixture(3, 39)
        matrix = self.convert(original)
        self.pool.set_cache_budget(8192)
        # Populate every needed page first, so crossing a boundary cannot
        # accidentally get tested as just a cache miss.
        matrix.resident_tile(0, 3, 0, 5)
        with self.pool._lock:
            before = tuple(self.pool._cache)
            self.assertTrue(P._packed_slice_cache_ready(matrix, 0, 2, 0, 5, P._ROLES[:3]))
            self.assertFalse(P._packed_slice_cache_ready(matrix, 0, 3, 0, 5, P._ROLES[:3]))
            self.assertEqual(tuple(self.pool._cache), before)
        grouped = matrix.resident_tile(0, 2, 0, 5)
        for row in range(2):
            for col in range(5):
                self.assertEqual(grouped.contact(row, col), original.contact(row, col))

    def test_changed_actual_borrow_closure_keeps_every_original_effectful_read(self):
        matrix = self.convert(self.fixture(3, 39))
        self.pool.set_cache_budget(8192)
        ordinary_decode(matrix, 0, 1, 3, 23)
        function = P.UltraPagePool.borrow
        original = function.__wrapped__
        cell = next(cell for cell in function.__closure__ if cell.cell_contents is original)
        calls = []
        def changed(pool, page):
            calls.append(page.digest)
            yield from original(pool, page)
        try:
            cell.cell_contents = changed
            self.assertIs(function.__wrapped__, original)
            self.assertFalse(P._canonical_packed_slice_source(matrix))
            actual = matrix.decode_tile(0, 1, 3, 23)
            actual_calls = tuple(calls)
            calls.clear()
            expected = ordinary_decode(matrix, 0, 1, 3, 23)
            self.assertEqual(actual, expected)
            self.assertEqual(actual_calls, tuple(calls))
            self.assertEqual(len(calls), 46)
        finally: cell.cell_contents = original

    def test_warm_proof_refuses_replacement_of_the_actual_held_lock(self):
        import threading
        matrix = self.convert(self.fixture(3, 39))
        self.pool.set_cache_budget(8192)
        ordinary_decode(matrix, 0, 1, 3, 23)
        original = self.pool._lock
        try:
            with self.assertRaisesRegex(C.UltraConnectionError, "original held cache lock"):
                with P._warm_packed_slice(matrix, 0, 1, 3, 23, P._ROLES[:2]) as grouped:
                    self.assertTrue(grouped)
                    self.pool._lock = threading.RLock()
        finally: self.pool._lock = original

    def test_inherited_attribute_hook_reaches_literal_before_any_extra_pool_read(self):
        matrix = self.convert(self.fixture(3, 39))
        original = C.UltraConnectionMatrix.__getattribute__
        calls = []
        def inherited(value, name):
            if value is matrix and name == "pool": calls.append(name)
            return original(value, name)
        with patch.object(C.UltraConnectionMatrix, "__getattribute__", inherited):
            actual = matrix.decode_tile(0, 1, 3, 23)
            actual_calls = tuple(calls)
            calls.clear()
            expected = ordinary_decode(matrix, 0, 1, 3, 23)
        self.assertEqual(actual, expected)
        self.assertEqual(actual_calls, tuple(calls))
        self.assertEqual(len(calls), 1)

    def test_custom_and_in_place_modified_code_keep_literal_contact_order(self):
        matrix = self.convert(self.fixture(2, 39))
        expected = ordinary_decode(matrix, 0, 2, 3, 17)
        function = P.UltraPagedConnectionMatrix._code
        pristine = types.FunctionType(function.__code__, function.__globals__)
        calls = []
        def custom(owner, role, row, column, columns, bits):
            calls.append((role, row, column))
            return pristine(owner, role, row, column, columns, bits)
        order = [(role, row, column) for row in range(2) for column in range(3, 20)
            for role in ("signs", "strengths")]
        with patch.object(P.UltraPagedConnectionMatrix, "_code", custom):
            self.assertEqual(matrix.decode_tile(0, 2, 3, 17), expected)
        self.assertEqual(calls, order)
        calls.clear()
        original_code = function.__code__
        replacement = compile("def changed(self, role, row, column, columns, bits):\n"
            "    return _span_test_custom(self, role, row, column, columns, bits)\n", "<test>", "exec")
        namespace = {}
        exec(replacement, namespace)
        try:
            with patch.dict(P.__dict__, {"_span_test_custom": custom}):
                function.__code__ = namespace["changed"].__code__
                self.assertEqual(matrix.decode_tile(0, 2, 3, 17), expected)
        finally: function.__code__ = original_code
        self.assertEqual(calls, order)

    def test_custom_stream_read_keeps_original_effectful_read_sequence(self):
        matrix = self.convert(self.fixture(2, 39))
        original = P._Stream.read
        calls = []
        def read(stream, start, count):
            calls.append((id(stream), start, count))
            return original(stream, start, count)
        with patch.object(P._Stream, "read", read):
            actual = matrix.decode_tile(1, 1, 7, 23)
            actual_calls = tuple(calls); calls.clear()
            expected = ordinary_decode(matrix, 1, 1, 7, 23)
        self.assertEqual(actual, expected)
        self.assertEqual(actual_calls, tuple(calls))
        self.assertEqual(len(calls), 46)

    def test_cold_source_tamper_and_stop_do_not_publish_decoded_values(self):
        matrix = self.convert(self.fixture(3, 257))
        self.pool.set_cache_budget(0)
        probes = []
        def stop(purpose):
            if "bounded packed page read" in purpose:
                probes.append(purpose)
                if len(probes) == 3: raise InterruptedError("actual row source Stop")
        self.ledger.probe = stop
        try:
            with self.assertRaisesRegex(InterruptedError, "row source Stop"):
                matrix.decode_tile(0, 1, 0, 257)
        finally: self.ledger.probe = None
        self.assertEqual(matrix.decode_tile(0, 1, 3, 17), self.fixture(3, 257).decode_tile(0, 1, 3, 17))
        page = matrix._streams["signs"].pages[0]
        blob_path = page.blob.store.root / page.blob.pointer.generation / "blobs" / (page.digest + ".bin")
        original = blob_path.read_bytes()
        try:
            blob_path.write_bytes(b"x" * len(original))
            with self.assertRaises(S.UltraStateError): matrix.decode_tile(0, 1, 0, 17)
        finally: blob_path.write_bytes(original)

    def test_existing_tile_admission_precedes_any_source_page_read(self):
        matrix = self.convert(self.fixture(3, 257))
        self.pool.set_cache_budget(0)
        self.ledger.fail_reserve = "bounded integer tile decode"
        with patch.object(S.VerifiedBlob, "materialize", side_effect=AssertionError("read before tile admission")):
            with self.assertRaisesRegex(RuntimeError, "RAM refusal"):
                matrix.decode_tile(0, 1, 3, 129)
        self.assertEqual(matrix.decode_tile(0, 1, 3, 129), self.fixture(3, 257).decode_tile(0, 1, 3, 129))

    def test_real_cold_warm_embedding_preserves_scale_cast_parallel_and_generation(self):
        import torch
        operators = importlib.import_module(P.__package__ + ".ultra_torch")
        resident = self.fixture(17, 39).with_parallel_contact(1, 5, sign=-1, strength=26)
        matrix = self.convert(resident)
        self.pool.set_cache_budget(8192)
        indices = torch.tensor([[1, 1, 16], [0, 5, 1]], dtype=torch.int64).t()
        dense = torch.tensor(resident.decode_tile(0, 17, 0, 39), dtype=torch.float64)
        dense[1, 5] -= 26
        rng = torch.get_rng_state().clone()
        for scale in (0.1, 0.12345678912345678, 0.000000123456789, 3.141592653589793):
            owner = operators.UltraTorchMatrixOwner("brain/paged-row-fixture", matrix, scale=scale,
                resources=self.ledger.hooks())
            try:
                state = owner.revision, owner._epoch, owner.matrix.identity()
                for dtype in (torch.float32, torch.float64):
                    self.pool.trim_cache(0)
                    snapshot = owner.capture_projection()
                    try:
                        original = S.VerifiedBlob.materialize
                        reads = []
                        def materialize(blob, **settings):
                            reads.append(blob.sha256)
                            return original(blob, **settings)
                        with patch.object(S.VerifiedBlob, "materialize", materialize):
                            cold = owner.embedding(indices, snapshot, dtype=dtype)
                            cold_reads = len(reads)
                            warm = owner.embedding(indices, snapshot, dtype=dtype)
                        self.assertGreater(cold_reads, 0)
                        self.assertEqual(len(reads), cold_reads)
                        self.assertTrue(torch.equal(cold.view(torch.uint8), warm.view(torch.uint8)))
                        expected = (dense[indices] * scale).to(dtype)
                        self.assertTrue(torch.equal(cold.view(torch.uint8), expected.contiguous().view(torch.uint8)))
                        with patch.object(P.UltraPagedConnectionMatrix, "decode_tile", ordinary_decode):
                            previous = owner.embedding(indices, snapshot, dtype=dtype)
                        self.assertTrue(torch.equal(cold.view(torch.uint8), previous.view(torch.uint8)))
                    finally: snapshot.close()
                self.assertEqual((owner.revision, owner._epoch, owner.matrix.identity()), state)
            finally: owner.close()
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        self.assertLessEqual(self.pool.cached_bytes, self.pool.cache_bytes)

    def test_existing_standard_ssd_embedding_reads_touched_rows_and_promotes_without_change(self):
        import torch
        from omni_core.model import PackedAdaptiveTernaryEmbedding, pack_ternary_weight
        from omni_core.native_core_paging import NativeCorePager
        pager = NativeCorePager(self.root / "standard-rows", cpu_hot_bytes=0, chunk_bytes=128)
        self.addCleanup(pager.close)
        rng = torch.get_rng_state().clone()
        with pager.construction():
            table = PackedAdaptiveTernaryEmbedding(17, 39, padding_idx=0, scale=0.125, initial_level=1).eval()
        levels = (torch.arange(17 * 39).reshape(17, 39) % 3 - 1).to(torch.int8)
        levels[0].zero_()
        connection = (torch.arange(17 * 39).reshape(17, 39) % 256).to(torch.uint8)
        table._packed_forward_weight.copy_(pack_ternary_weight(levels))
        table._connection_state.copy_(connection)
        pager.finish_load()
        self.assertGreater(pager.status()["cpuMappedLogicalBytes"], 0)
        exported = table._packed_forward_weight.detach()
        expected_bytes = exported.clone()
        ids = torch.tensor([[1, 1, 16], [0, 5, 1]], dtype=torch.int64).t()
        expected = (levels.to(torch.int64) * ((connection & 15).to(torch.int64) + 1)).float()[ids] * 0.125
        original = torch.Tensor.index_select
        selected = []
        def read_rows(source, dimension, values, *arguments, **keywords):
            if source is table._packed_forward_weight or source is table._connection_state:
                selected.append((source, dimension, values.clone()))
            return original(source, dimension, values, *arguments, **keywords)
        with torch.no_grad(), patch.object(torch.Tensor, "index_select", read_rows):
            actual = table(ids)
        self.assertTrue(torch.equal(actual.view(torch.uint8), expected.contiguous().view(torch.uint8)))
        self.assertEqual(len(selected), 2)
        for _source, dimension, rows in selected:
            self.assertEqual(dimension, 0)
            self.assertTrue(torch.equal(rows, ids.reshape(-1)))
        pager.cpu_hot_bytes = 8192
        with pager.use(table, torch.device("cpu")):
            pager.promote_hot_to_budget()
            self.assertEqual(table._packed_forward_weight.untyped_storage()._cdata, exported.untyped_storage()._cdata)
        pager.promote_hot_to_budget()
        self.assertEqual(pager.status()["cpuMappedLogicalBytes"], 0)
        self.assertTrue(torch.equal(exported, expected_bytes))
        with torch.no_grad(): hot = table(ids)
        self.assertTrue(torch.equal(actual.view(torch.uint8), hot.view(torch.uint8)))
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))


del _Fixture


if __name__ == "__main__": unittest.main()
