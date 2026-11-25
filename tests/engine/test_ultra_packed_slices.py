"""Pure packed slices/verified page reads; no Torch, brain or model import."""
import ast
from contextlib import contextmanager
import gc
import importlib
import random
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from test_ultra_paged_connections import P, C, S
import test_ultra_paged_connections as PAGED_FIXTURE

SLICE = importlib.import_module(C.__package__ + ".ultra_packed_slices")
ACCELERATION = importlib.import_module(C.__package__ + ".acceleration")
ROOT = Path(__file__).resolve().parents[2]


def fixture(rows, columns):
    return C.UltraConnectionMatrix.from_values(rows, columns,
        ((index * 7 + 1) % 3 - 1 for index in range(rows * columns)),
        ((index * 13 + 5) % 26 + 1 for index in range(rows * columns)),
        ((index * 11 + 3) % 16 for index in range(rows * columns)))


def legacy_tile(matrix, row, rows, column, columns):
    def contacts(): return (matrix.contact(r, c) for r in range(row, row + rows) for c in range(column, column + columns))
    return C.UltraConnectionMatrix.from_values(rows, columns, (entry.sign for entry in contacts()),
        (entry.strength for entry in contacts()), (entry.resistance for entry in contacts()))


@contextmanager
def counted_calls(*functions):
    """Observe the real implementation without replacing codec semantics."""
    codes = {function.__code__ for function in functions}
    counts = {}
    def profile(frame, event, _argument):
        if event == "call" and frame.f_code in codes:
            key = (frame.f_code, frame.f_locals.get("role"))
            counts[key] = counts.get(key, 0) + 1
    previous = sys.getprofile()
    sys.setprofile(profile)
    try: yield counts
    finally: sys.setprofile(previous)


def device_base_function():
    path = ROOT / "engine/omni_core/ultra_device_projection.py"
    tree = ast.parse(path.read_text())
    body = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_base")
    namespace = {"__package__": C.__package__, "UltraConnectionMatrix": C.UltraConnectionMatrix,
        "acceleration_enabled": ACCELERATION.acceleration_enabled}
    exec(compile(ast.Module(body=[body], type_ignores=[]), str(path), "exec"), namespace)
    namespace["_PACKED_BASE_CALLBACK_CODES"] = C._slice_instrumentation.callback_code_tree((namespace["_base"].__code__,))
    return namespace["_base"]


def slow_validation(stream, rows, columns, bits, largest, padding, label):
    stride = (columns * bits + 7) // 8
    if type(stream) is not bytes or len(stream) != rows * stride:
        raise C.UltraConnectionError(f"{label} stream has an invalid byte length or type")
    if not columns: return
    used = columns * bits % 8
    mask = (255 << used) & 255 if used else 0
    for row in range(rows):
        if mask and stream[(row + 1) * stride - 1] & mask != padding & mask:
            raise C.UltraConnectionError(f"{label} stream contains noncanonical row padding")
        for column in range(columns):
            if C._read(stream, row, column, columns, bits) > largest:
                raise C.UltraConnectionError(f"{label} stream contains a reserved code")


class PackedSliceCases(unittest.TestCase):
    def assert_same(self, actual, expected):
        self.assertEqual((actual.shape, actual.signs, actual.strengths, actual.resistance, actual.parallel.snapshot()),
            (expected.shape, expected.signs, expected.strengths, expected.resistance, expected.parallel.snapshot()))

    def test_packed_values_cannot_add_an_arbitrary_tile_callback(self):
        with self.assertRaisesRegex(TypeError, "internal to the verified paged reader"):
            C.UltraConnectionMatrix.from_values(1, 1, [0], _after_first=lambda first: self.fail(first))

    def test_every_small_row_column_offset_and_tail_matches_original_packing_bytes(self):
        matrix = fixture(3, 17)
        for row in range(4):
            for rows in range(4 - row):
                for column in range(18):
                    for columns in range(18 - column):
                        self.assert_same(SLICE.resident_base_tile(matrix, row, rows, column, columns),
                            legacy_tile(matrix, row, rows, column, columns))

    def test_wide_byte_boundaries_canonical_padding_and_empty_shapes(self):
        for width in (67, 259):
            matrix = fixture(3, width)
            for column in range(width + 1):
                for count in (0, 1, 3, 4, 7, 8, 9, 16, 31, 32, 64, 256, width - column):
                    if count <= width - column:
                        self.assert_same(SLICE.resident_base_tile(matrix, 1, 2, column, count),
                            legacy_tile(matrix, 1, 2, column, count))
        for rows, columns in ((0, 0), (0, 23), (7, 0)):
            matrix = fixture(rows, columns)
            self.assert_same(SLICE.resident_base_tile(matrix, 0, rows, 0, columns), matrix)

    def test_profiled_device_base_keeps_original_contact_decode_and_packing(self):
        matrix = fixture(35, 519).with_parallel_contact(3, 3, sign=1, strength=26)
        expected = legacy_tile(matrix, 2, 32, 7, 256)
        base = device_base_function()
        with counted_calls(C.UltraConnectionMatrix.contact, C.UltraConnectionMatrix.from_values.__func__, C._read, C._write, C._pack) as calls:
            actual = base(matrix, 2, 32, 7, 256)
        self.assertGreater(sum(calls.values()), 0)
        self.assert_same(actual, expected)
        self.assertEqual(len(actual.parallel), 0)
        self.assertEqual(len(matrix.parallel), 1)
        source = (ROOT / "engine/omni_core/ultra_device_projection.py").read_text()
        self.assertIn('torch.frombuffer(bytearray(raw or b"\\0"), dtype=torch.uint8)', source)
        self.assertNotIn("list(raw)", source)

    def test_effectful_profile_on_resident_reader_keeps_original_bytes(self):
        matrix = fixture(3, 17)
        code, codebook = C._read.__code__, C.ULTRA_STRENGTH_CODEBOOK
        pristine = legacy_tile(matrix, 1, 2, 3, 9)
        def run(operation):
            calls = []
            def callback(frame, event, _argument):
                if event == "call" and frame.f_code is code:
                    calls.append(1)
                    C.ULTRA_STRENGTH_CODEBOOK = tuple(reversed(codebook))
            previous = sys.getprofile()
            try:
                sys.setprofile(callback)
                return operation(), calls
            finally:
                sys.setprofile(previous)
                C.ULTRA_STRENGTH_CODEBOOK = codebook
        actual, calls = run(lambda: SLICE.resident_base_tile(matrix, 1, 2, 3, 9))
        expected, original_calls = run(lambda: legacy_tile(matrix, 1, 2, 3, 9))
        self.assert_same(actual, expected)
        self.assertNotEqual(actual.strengths, pristine.strengths)
        self.assertEqual(len(calls), len(original_calls))

    def test_unavailable_code_metadata_keeps_literal_readers(self):
        matrix = fixture(3, 17)
        expected = legacy_tile(matrix, 1, 2, 3, 9)
        with patch.object(SLICE, "_RESIDENT_SLICE_CODES", None):
            self.assert_same(SLICE.resident_base_tile(matrix, 1, 2, 3, 9), expected)
        with patch.object(C, "_PACKED_SLICE_OBSERVER_CODES", None):
            self.assert_same(SLICE.resident_base_tile(matrix, 1, 2, 3, 9), expected)

    @unittest.skipUnless(hasattr(sys, "monitoring"), "requires official PEP669 API")
    def test_freed_local_original_contact_and_added_caller_masks_decline(self):
        monitoring = sys.monitoring
        tool = next((value for value in range(6) if monitoring.get_tool(value) is None), None)
        if tool is None: self.skipTest("all monitoring IDs are owned")
        matrix = fixture(3, 17)
        for code in (C.UltraConnectionMatrix.contact.__code__, SLICE.resident_base_tile.__code__,
                next(value for value in SLICE._RESIDENT_SLICE_CODES if value.co_name == "<genexpr>")):
            monitoring.use_tool_id(tool, "resident-span-local")
            try:
                monitoring.register_callback(tool, monitoring.events.LINE, lambda *_arguments: None)
                monitoring.set_local_events(tool, code, monitoring.events.LINE)
                monitoring.free_tool_id(tool)
                self.assertFalse(C._canonical_packed_slice_codec(callback_codes=SLICE._RESIDENT_SLICE_CODES))
                self.assert_same(SLICE.resident_base_tile(matrix, 1, 2, 3, 9), legacy_tile(matrix, 1, 2, 3, 9))
            finally:
                if monitoring.get_tool(tool) is None: monitoring.use_tool_id(tool, "resident-span-cleanup")
                monitoring.set_local_events(tool, code, 0)
                monitoring.register_callback(tool, monitoring.events.LINE, None)
                monitoring.free_tool_id(tool)

    def test_opaque_matrix_retains_original_contact_reader_path(self):
        matrix, calls = fixture(3, 17), []
        class Opaque:
            def contact(self, row, column): calls.append((row, column)); return matrix.contact(row, column)
        actual = device_base_function()(Opaque(), 1, 2, 3, 9)
        self.assert_same(actual, legacy_tile(matrix, 1, 2, 3, 9))
        self.assertEqual(len(calls), 2 * 9 * 3)

    def test_backend_contact_codec_and_code_object_overrides_keep_the_original_path(self):
        matrix = fixture(3, 17); base = device_base_function()
        original = C.UltraConnectionMatrix.contact
        def modified(value, row, column):
            result = original(value, row, column)
            return C.UltraContact(row, column, -result.sign, 27 - result.strength, 15 - result.resistance)
        with patch.object(C.UltraConnectionMatrix, "contact", modified):
            self.assertFalse(C._canonical_packed_slice_codec())
            self.assert_same(base(matrix, 1, 2, 3, 9), legacy_tile(matrix, 1, 2, 3, 9))
        pack = C._pack
        original_pack = pack
        calls = []
        def traced_pack(*args): calls.append(True); return original_pack(*args)
        with patch.object(C, "_pack", traced_pack):
            self.assert_same(base(matrix, 1, 2, 3, 9), legacy_tile(matrix, 1, 2, 3, 9))
            self.assertEqual(len(calls), 2)
        code = C._stride.__code__
        def equivalent_stride(columns, bits): return (bits * columns + 7) // 8
        try:
            C._stride.__code__ = equivalent_stride.__code__
            self.assertFalse(C._canonical_packed_slice_codec())
            with counted_calls(C.UltraConnectionMatrix.contact) as calls: base(matrix, 1, 2, 3, 9)
            self.assertEqual(sum(calls.values()), 2 * 9 * 3)
        finally: C._stride.__code__ = code
        self.assertTrue(C._canonical_packed_slice_codec())

    def test_custom_validation_reader_is_not_bypassed_by_word_validation(self):
        matrix = fixture(1, 259)
        original = C._read
        reads = []
        def custom_read(*arguments): reads.append(arguments); return original(*arguments)
        with patch.object(C, "_read", custom_read):
            C._validate_streams(1, 259, matrix.signs, matrix.strengths, matrix.resistance)
        self.assertEqual(len(reads), 3 * 259)

    def test_effectful_profile_and_freed_local_validator_reader_are_not_skipped(self):
        matrix = fixture(1, 259)
        code = C._read.__code__
        def rejected(*_arguments): raise C.UltraConnectionError("original validation reader observed")
        def validate(): C._validate_stream(matrix.strengths, 1, 259, 5, largest_code=25, padding=0, label="strength")
        def profile(frame, event, _argument):
            if frame.f_code is code and event == "call": rejected()
        previous = sys.getprofile()
        try:
            sys.setprofile(profile)
            with self.assertRaisesRegex(C.UltraConnectionError, "original validation reader observed"): validate()
        finally: sys.setprofile(previous)
        if not hasattr(sys, "monitoring"): return
        monitoring = sys.monitoring
        tool = next((value for value in range(6) if monitoring.get_tool(value) is None), None)
        if tool is None: return
        monitoring.use_tool_id(tool, "word-validation-local")
        try:
            monitoring.register_callback(tool, monitoring.events.PY_START, rejected)
            monitoring.set_local_events(tool, code, monitoring.events.PY_START)
            monitoring.free_tool_id(tool)
            with self.assertRaisesRegex(C.UltraConnectionError, "original validation reader observed"): validate()
        finally:
            if monitoring.get_tool(tool) is None: monitoring.use_tool_id(tool, "word-validation-cleanup")
            monitoring.set_local_events(tool, code, 0)
            monitoring.register_callback(tool, monitoring.events.PY_START, None)
            monitoring.free_tool_id(tool)

    def test_plain_word_validation_and_literal_bit_counts_agree(self):
        self.assertTrue(C._canonical_packed_slice_codec())
        for bits, largest, padding in ((2, 2, 0x55), (5, 25, 0), (4, 15, 0)):
            for code in range(1 << bits):
                value = bytearray((8 * bits + 7) // 8)
                for column in range(8): C._write(value, 0, column, 8, bits, code)
                outcomes = []
                for operation in (lambda: slow_validation(bytes(value), 1, 8, bits, largest, padding, "fixture"),
                        lambda: C._validate_stream(bytes(value), 1, 8, bits, largest_code=largest, padding=padding, label="fixture")):
                    try: operation(); outcomes.append(None)
                    except C.UltraConnectionError as error: outcomes.append(str(error))
                self.assertEqual(outcomes[0], outcomes[1])

    def test_reserved_code_and_padding_fast_validation_matches_original_for_random_bytes(self):
        rng = random.Random(71)
        for bits, largest, padding in ((2, 2, 0x55), (5, 25, 0), (4, 15, 0)):
            for columns in range(1, 34):
                stride = (columns * bits + 7) // 8
                for _case in range(12):
                    value = bytes(rng.randrange(256) for _ in range(stride * 2))
                    outcomes = []
                    for validate in (lambda: slow_validation(value, 2, columns, bits, largest, padding, "fixture"),
                                     lambda: C._validate_stream(value, 2, columns, bits, largest_code=largest, padding=padding, label="fixture")):
                        try: validate(); outcomes.append(None)
                        except C.UltraConnectionError as error: outcomes.append(str(error))
                    self.assertEqual(outcomes[0], outcomes[1], (bits, columns, value.hex()))

    def test_strength_swar_predicate_is_exact_for_all_codes_and_each_packed_lane(self):
        for lanes in (8, 128):
            lane_mask = ((1 << (5 * lanes)) - 1) // 31
            self.assertEqual(lane_mask, sum(1 << (5 * index) for index in range(lanes)))
            for lane in range(lanes):
                for code in range(32):
                    word = code << (lane * 5)
                    invalid = bool((word >> 4) & (word >> 3) & ((word >> 2) | (word >> 1)) & lane_mask)
                    self.assertEqual(invalid, code >= 26)

    def test_acceleration_off_validates_each_contact_and_preserves_bytes_and_errors(self):
        sample = fixture(2, 129)
        before = sample.snapshot()
        invalid = bytearray(sample.strengths)
        C._write(invalid, 0, 128, sample.columns, 5, 26)  # Last used code in row one.
        invalid[-1] |= 0x80  # Later row's padding must not preempt the reserved code.
        for mode in (True, False):
            with ACCELERATION.acceleration_scope(mode), self.assertRaisesRegex(C.UltraConnectionError,
                    "strength stream contains a reserved code"):
                C.UltraConnectionMatrix(sample.rows, sample.columns, sample.signs, bytes(invalid), sample.resistance)
        with ACCELERATION.acceleration_scope(False), patch.object(C, "_canonical_packed_slice_codec",
                side_effect=AssertionError("optional packed validation while Off")), patch.object(C, "_read", wraps=C._read) as reads:
            restored = C.UltraConnectionMatrix.from_snapshot(before)
            self.assertEqual(reads.call_count, sample.rows * sample.columns * 3)
        self.assertEqual(restored.snapshot(), before)

    def test_wide_validation_crosses_blocks_and_preserves_first_error_and_padding(self):
        self.assertTrue(C._canonical_packed_slice_codec())
        for bits, largest, padding, columns_set in (
                (2, 2, 0x55, (124, 125, 128, 319, 320, 321, 647)),
                (5, 25, 0, (49, 50, 51, 127, 128, 129, 259, 519))):
            columns_per_block = 640 // bits
            for columns in columns_set:
                stride = (columns * bits + 7) // 8
                used = columns * bits % 8
                good = bytes([padding]) * (2 * stride)
                values = [good]
                for column in {0, columns - 1, columns_per_block - 1, columns_per_block}:
                    if column < columns:
                        for code in (largest, largest + 1, (1 << bits) - 1):
                            bad = bytearray(good)
                            C._write(bad, 0, column, columns, bits, code)
                            values.append(bytes(bad))
                            if used:
                                # A later row's padding cannot preempt a
                                # reserved code in the earlier row.
                                bad[-1] ^= 1 << used
                                values.append(bytes(bad))
                if used:
                    bad = bytearray(good)
                    C._write(bad, 0, 0, columns, bits, largest + 1)
                    bad[stride - 1] ^= 1 << used  # Same row's padding still wins.
                    values.append(bytes(bad))
                for value in values:
                    outcomes = []
                    for validate in (lambda: slow_validation(value, 2, columns, bits, largest, padding, "fixture"),
                            lambda: C._validate_stream(value, 2, columns, bits, largest_code=largest, padding=padding, label="fixture")):
                        try: validate(); outcomes.append(None)
                        except C.UltraConnectionError as error: outcomes.append(str(error))
                    self.assertEqual(outcomes[0], outcomes[1], (bits, columns))

    def test_invalid_geometry_or_mutable_reader_is_rejected_before_publication(self):
        matrix = fixture(3, 17)
        for arguments in ((True, 1, 0, 1), (-1, 1, 0, 1), (0, 4, 0, 1), (0, 1, 16, 2)):
            with self.assertRaises(C.UltraConnectionError): SLICE.resident_base_tile(matrix, *arguments)
        with self.assertRaises(C.UltraConnectionError):
            SLICE.packed_base_tile(1, 8, lambda _role, _start, count: bytearray(count), 0, 1, 0, 8)

    def test_byte_identical_tiles_keep_reference_forward_and_adjoint_results(self):
        matrix = fixture(7, 67)
        for column, columns in ((0, 32), (1, 31), (7, 33), (8, 59), (63, 4)):
            actual = SLICE.resident_base_tile(matrix, 1, 5, column, columns)
            expected = legacy_tile(matrix, 1, 5, column, columns)
            incoming = [[(index % 7 - 3) / 8 for index in range(columns)], [1e20, *([-.125] * (columns - 1))]]
            self.assertEqual(actual.forward(incoming), expected.forward(incoming))
            self.assertEqual(actual.input_gradient([[.125, -.25, 1e20, -1e20, .5]]),
                expected.input_gradient([[.125, -.25, 1e20, -1e20, .5]]))


class PagedPackedSliceCases(unittest.TestCase):
    # Reuse the real verified-blob fixture without rediscovering/duplicating
    # its already separately exercised test methods under another class.
    setUp = PAGED_FIXTURE.PagedCases.setUp
    cleanup = PAGED_FIXTURE.PagedCases.cleanup
    keep = PAGED_FIXTURE.PagedCases.keep
    fixture = PAGED_FIXTURE.PagedCases.fixture
    convert = PAGED_FIXTURE.PagedCases.convert

    def test_recurrent_tile_uses_only_original_warm_sign_strength_and_keeps_late_stop(self):
        if not C._COLD_RUNTIME or not P._slice_runtime.initialize_at_worker_startup():
            self.skipTest("requires the qualified arm64 startup witness")
        for geometry in ((64, 64, 8), (23, 48, 7)):
            with self.subTest(geometry=geometry):
                self.assert_recurrent_tile_stop(*geometry)

    def assert_recurrent_tile_stop(self, rows, columns, count):
        self.pool.page_bytes = 65536
        self.pool.cache_bytes = 65536
        resident = self.fixture(rows, columns)
        matrix = self.convert(resident)
        self.pool.trim_cache(0)
        gc.collect()
        start = len(self.ledger.calls)
        self.assertEqual(matrix.decode_tile(16, count, 0, columns), resident.decode_tile(16, count, 0, columns))
        expected = resident.decode_tile(16, count, 0, columns)
        pages = [matrix._streams[role].pages[0] for role in ("signs", "strengths")]
        self.assertEqual(list(self.pool._cache), [page.digest for page in pages])
        self.assertEqual([entry for entry in self.ledger.calls[start:] if entry[1] in
            ("Ultra bounded integer tile decode", "Ultra bounded packed page read")],
            [(8192 + count * columns * 40, "Ultra bounded integer tile decode"),
            *((page.size * 4 + 1024, "Ultra bounded packed page read") for page in pages)])
        self.assertEqual(P._maybe_warm_recurrent_weights(matrix, 16, count, columns, expected[0][0]), expected)

        self.pool.trim_cache(0)
        gc.collect()
        stop = InterruptedError("Stop installed on second original packed page issue")
        issues, seen = [], []
        original = sys.getprofile()
        code = P.UltraPagedConnectionMatrix._code.__code__

        def profile(frame, event, argument):
            if event == "c_call" and argument in (sys.getprofile, sys.gettrace):
                self.fail("optional tile decode called an observable profile query")
            if event == "call" and frame.f_code is code:
                seen.append((frame.f_locals["role"], frame.f_locals["row"], frame.f_locals["column"]))
                raise stop

        def on_grant(op):
            if op == "Ultra bounded packed page read":
                issues.append(op)
                if len(issues) == 2: sys.setprofile(profile)

        self.ledger.probe = on_grant
        try:
            with self.assertRaises(InterruptedError) as error:
                matrix.decode_tile(16, count, 0, columns)
        finally:
            self.ledger.probe = None
            sys.setprofile(original)
        self.assertIs(error.exception, stop)
        self.assertEqual(seen, [("signs", 16, 1)])
        self.assertEqual(list(self.pool._cache), [page.digest for page in pages])

    def test_recurrent_edge_tiles_keep_row_padding_and_the_literal_small_tail(self):
        if not C._COLD_RUNTIME or not P._slice_runtime.initialize_at_worker_startup():
            self.skipTest("requires the qualified arm64 startup witness")
        self.pool.page_bytes = 65536
        self.pool.cache_bytes = 65536
        for rows, cols in ((32, 32), (33, 33), (64, 33), (47, 37), (63, 63), (33, 64),
                (23, 48), (48, 23), (63, 25), (22, 64), (47, 31)):
            with self.subTest(rows=rows, cols=cols):
                resident = self.fixture(rows, cols)
                matrix = self.convert(resident)
                self.pool.trim_cache(0)
                gc.collect()
                for row in range(0, rows, 8):
                    count = min(8, rows - row)
                    expected = resident.decode_tile(row, count, 0, cols)
                    self.assertEqual(matrix.decode_tile(row, count, 0, cols), expected)
                    packed = P._maybe_warm_recurrent_weights(matrix, row, count, cols, expected[0][0])
                    if count * cols >= 128 and min(rows, cols) >= 23 and (min(rows, cols) >= 32 or max(rows, cols) >= 48):
                        self.assertEqual(packed, expected)
                    else:
                        self.assertIsNone(packed)
                self.assertEqual(matrix.decode_tile(0, 8, 1, cols - 2),
                    resident.decode_tile(0, 8, 1, cols - 2))

    def test_warm_recurrent_repeats_keep_order_tombstones_and_late_reader_stop(self):
        if not C._COLD_RUNTIME or not P._slice_runtime.initialize_at_worker_startup():
            self.skipTest("requires the qualified arm64 startup witness")
        self.pool.page_bytes = 65536
        self.pool.cache_bytes = 65536
        resident = self.fixture(47, 47)
        for trailing_deleted in (False, True):
            with self.subTest(trailing_deleted=trailing_deleted):
                dense = self.convert(resident)
                with_repeats = self.keep(dense.with_parallel_contacts(tuple(
                    C.UltraContact((i * 5) % 47, (i * 7) % 47, (i % 3) - 1, (i % 26) + 1, i % 16)
                    for i in range(1024))))
                matrix = self.keep(with_repeats.without_parallel_contact(0))
                if trailing_deleted: matrix = self.keep(matrix.without_parallel_contact(1023))
                vector = ((1e16, 1., -1e16, -0., 2.5) * 10)[:47]
                stock, actual = [0.] * 47, [0.] * 47
                self.pool.trim_cache(0)
                C.UltraConnectionMatrix._accumulate_forward_repeats(matrix, vector, stock, None)
                order = tuple(self.pool._cache)
                gc.collect()
                matrix._accumulate_forward_repeats(vector, actual, None)
                self.assertEqual(tuple(x.hex() for x in actual), tuple(x.hex() for x in stock))
                self.assertEqual(tuple(self.pool._cache), order)
                first = next(matrix.parallel.iter_contacts())
                alternative = [0.] * 47
                alternative[first.row] += vector[first.column] * first.weight
                self.assertTrue(P._maybe_warm_repeated_forward(matrix, matrix.parallel, first, vector, alternative))
                self.assertEqual(tuple(x.hex() for x in alternative), tuple(x.hex() for x in stock))

                stop = InterruptedError("Stop at original next repeated slot")
                probes, slots = [], []
                original = sys.getprofile()
                slot_code = P._PagedParallel._slot.__code__
                def profile(frame, event, _argument):
                    if event == "call" and frame.f_code is slot_code:
                        slots.append(frame.f_locals["index"])
                        raise stop
                def on_reserve(op):
                    if op == "Ultra bounded packed page read":
                        probes.append(op)
                        if len(probes) == 5: sys.setprofile(profile)
                self.pool.trim_cache(0)
                gc.collect()
                self.ledger.probe = on_reserve
                try:
                    with self.assertRaises(InterruptedError) as caught:
                        matrix._accumulate_forward_repeats(vector, [0.] * 47, None)
                finally:
                    self.ledger.probe = None
                    sys.setprofile(original)
                self.assertIs(caught.exception, stop)
                self.assertEqual(slots, [2])
                cancelled = [0.] * 47
                with self.assertRaisesRegex(InterruptedError, "sparse page boundary"):
                    matrix._accumulate_forward_repeats(vector, cancelled, lambda: True)
                self.assertEqual(cancelled, [0.] * 47)

    def test_cold_packed_tile_preserves_unaligned_bytes_page_issues_and_shared_lru(self):
        if not C._COLD_RUNTIME or not P._slice_runtime.initialize_at_worker_startup():
            self.skipTest("requires the qualified arm64 startup witness")
        self.pool.page_bytes = 65536
        self.pool.cache_bytes = 2 << 20
        alias = C.UltraConnectionMatrix.from_values(520, 1, [0] * 520, [7] * 520, [6] * 520)
        for resident, rect, issuances in ((self.fixture(32, 259), (2, 17, 3, 147), 3), (alias, (3, 513, 0, 1), 2)):
            with self.subTest(rect=rect):
                matrix = self.convert(resident)
                expected = legacy_tile(resident, *rect)
                self.pool.trim_cache(0)
                start = len(self.ledger.calls)
                got = matrix.resident_tile(*rect)
                self.assertEqual(got, expected)
                calls = self.ledger.calls[start:]
                pages = tuple(matrix._streams[name].pages[0] for name in ("signs", "strengths", "resistance"))
                actual = [count for count, operation in calls if operation == "Ultra bounded packed page read"]
                self.assertEqual(actual, list({page.digest: page.size * 4 + 1024 for page in pages}.values()))
                self.assertEqual(len(actual), issuances)
                self.assertEqual(list(self.pool._cache), list(dict.fromkeys(page.digest for page in pages)))
                self.assertFalse(any(entry.borrows for entry in self.pool._cache.values()))
                # Test the staged copy itself carries the already-written first
                # cell, even when the current verified page holds other bytes.
                with self.pool._temporary(1024 * 1024, "existing bounded caller tile scratch"):
                    streams = P._cold_tile_handoff(matrix, *rect, (2, 20, 15))
                    self.assertIsNotNone(streams)
                    first = C.UltraConnectionMatrix(rect[1], rect[3], *streams).contact(0, 0)
                    self.assertEqual(first, C.UltraContact(0, 0, 1, 21, 15))

    def test_cold_packed_tile_keeps_stop_installed_by_third_original_page_issue(self):
        if not C._COLD_RUNTIME or not P._slice_runtime.initialize_at_worker_startup():
            self.skipTest("requires the qualified arm64 startup witness")
        self.pool.page_bytes = 65536
        self.pool.cache_bytes = 2 << 20
        matrix = self.convert(self.fixture(32, 256))
        self.pool.trim_cache(0)
        code = P.UltraPagedConnectionMatrix._code.__code__
        stop = InterruptedError("stop after the first packed cell")
        issues, seen = [], []
        before = sys.getprofile()
        def profile(frame, event, argument):
            if event == "c_call" and argument in (sys.getprofile, sys.gettrace):
                self.fail("optional handoff introduced a live observer query")
            if event == "call" and frame.f_code is code:
                seen.append((frame.f_locals["role"], frame.f_locals["row"], frame.f_locals["column"]))
                raise stop
        def observe(purpose):
            if purpose == "Ultra bounded packed page read":
                issues.append(purpose)
                if len(issues) == 3: sys.setprofile(profile)
        self.ledger.probe = observe
        try:
            with self.assertRaises(InterruptedError) as observed:
                matrix.resident_tile(0, 32, 0, 256)
        finally:
            self.ledger.probe = None
            sys.setprofile(before)
        self.assertIs(observed.exception, stop)
        self.assertEqual(len(issues), 3)
        self.assertEqual(seen, [("signs", 0, 1)])
        self.assertEqual(len(self.pool._cache), 3)

    def test_warm_page_batch_matches_scalar_split_cell_and_digest_alias_order(self):
        if not C._COLD_RUNTIME or not P._slice_runtime.initialize_at_worker_startup():
            self.skipTest("requires the qualified arm64 startup witness")
        self.pool.page_bytes = 65536
        self.pool.cache_bytes = 2 << 20
        alias = C.UltraConnectionMatrix.from_values(32, 4096, (index % 3 - 1 for index in range(32 * 4096)))
        for resident, rect in ((self.fixture(32, 4097), (0, 32, 2303, 253)), (alias, (0, 32, 0, 256))):
            with self.subTest(rect=rect):
                matrix = self.convert(resident)
                if resident is alias:
                    self.assertEqual(matrix._streams["strengths"].pages[0].digest,
                        matrix._streams["resistance"].pages[0].digest)
                else:
                    byte, bit = divmod(2417 * 5, 8)
                    self.assertEqual(25 * ((4097 * 5 + 7) // 8) + byte, 65535)
                    self.assertGreater(bit + 5, 8)
                pages = tuple(page for role in P._ROLES[:3] for page in reversed(matrix._streams[role].pages))

                def warm_in_fixed_order():
                    self.pool.trim_cache(0)
                    for page in pages:
                        with self.pool.borrow(page): pass

                warm_in_fixed_order()
                with patch.object(P, "_cold_cache_spans_tile", return_value=None):
                    expected = matrix.resident_tile(*rect)
                expected_order = tuple(self.pool._cache)
                warm_in_fixed_order()
                start = len(self.ledger.calls)
                results = []
                normal = P._cold_cache_spans_tile

                def witness(*args):
                    result = normal(*args)
                    results.append(result is not None)
                    return result

                with patch.object(P, "_cold_cache_spans_tile", witness):
                    self.assertEqual(matrix.resident_tile(*rect), expected)
                self.assertEqual(results, [True])
                self.assertEqual(expected, legacy_tile(resident, *rect))
                self.assertEqual(tuple(self.pool._cache), expected_order)
                self.assertFalse(any(entry.borrows for entry in self.pool._cache.values()))
                self.assertFalse(any(purpose == "Ultra bounded packed page read" for _size, purpose in self.ledger.calls[start:]))

    def test_cold_page_batch_miss_preserves_original_fourth_read_stop(self):
        if not C._COLD_RUNTIME or not P._slice_runtime.initialize_at_worker_startup():
            self.skipTest("requires the qualified arm64 startup witness")
        self.pool.page_bytes = 65536
        self.pool.cache_bytes = 2 << 20
        matrix = self.convert(self.fixture(32, 4097))
        stop = InterruptedError("ordinary page admission after the first packed cell")

        def capture():
            self.pool.trim_cache(0)
            issues = []
            start = len(self.ledger.calls)

            def observer(purpose):
                if purpose == "Ultra bounded packed page read":
                    issues.append(purpose)
                    if len(issues) == 4: raise stop

            self.ledger.probe = observer
            try:
                with self.assertRaises(InterruptedError) as caught:
                    matrix.resident_tile(0, 32, 2303, 253)
                self.assertIs(caught.exception, stop)
                self.assertEqual(len(issues), 4)
                self.assertFalse(any(entry.borrows for entry in self.pool._cache.values()))
                self.assertEqual(self.pool.pending_retirements, 0)
                return self.ledger.calls[start:], tuple(self.pool._cache)
            finally:
                self.ledger.probe = None

        with patch.object(P, "_cold_cache_spans_tile", return_value=None):
            expected = capture()
        self.assertEqual(capture(), expected)

    def test_cold_packed_tile_does_not_add_a_live_reader_defaults_audit(self):
        if not C._COLD_RUNTIME or not P._slice_runtime.initialize_at_worker_startup():
            self.skipTest("requires the qualified arm64 startup witness")
        self.pool.page_bytes = 65536
        self.pool.cache_bytes = 2 << 20
        resident = self.fixture(32, 256)
        matrix = self.convert(resident)
        self.pool.trim_cache(0)
        expected = legacy_tile(resident, 0, 32, 0, 256)
        reader = P._Stream.read
        defaults = reader.__defaults__
        self.assertTrue(P._slice_runtime.matches_defaults(reader, None if defaults is None else id(defaults)))
        armed, issues = False, 0
        def audit(event, args):
            if (armed and event == "object.__getattr__" and args[0] is reader
                    and args[1] in ("__code__", "__defaults__", "__kwdefaults__")):
                raise AssertionError("additional stream-reader audit after original page admission")
        def mark(purpose):
            nonlocal armed, issues
            if purpose == "Ultra bounded packed page read":
                issues += 1
                armed = issues == 3
        sys.addaudithook(audit)
        self.ledger.probe = mark
        try:
            self.assertEqual(matrix.resident_tile(0, 32, 0, 256), expected)
            self.assertTrue(armed)
            self.assertEqual(issues, 3)
        finally:
            armed = False
            self.ledger.probe = None

    def test_paged_device_base_reads_verified_rows_not_contact_values_or_whole_streams(self):
        resident = self.fixture(7, 259)
        paged = self.convert(resident); base = device_base_function()
        expected = legacy_tile(resident, 1, 5, 7, 249)
        pins = self.pool.pinned_readers
        with self.pool._temporary(1024 * 1024, "inert existing projection host-transfer scratch"), \
                counted_calls(P.UltraPagedConnectionMatrix.contact, P.UltraPagedConnectionMatrix._code) as calls:
            actual = base(paged, 1, 5, 7, 249)
        self.assertGreater(sum(calls.values()), 0)
        self.assertEqual((actual.signs, actual.strengths, actual.resistance), (expected.signs, expected.strengths, expected.resistance))
        self.assertEqual(self.pool.pinned_readers, pins)
        with self.assertRaises(P.PagedAuthorityAccessError): _ = paged.signs

    def test_custom_paged_contact_code_and_stream_readers_retain_original_semantics(self):
        paged = self.convert(self.fixture(3, 67)); base = device_base_function()
        original_contact = P.UltraPagedConnectionMatrix.contact
        def custom_contact(value, row, column):
            result = original_contact(value, row, column)
            return C.UltraContact(row, column, -result.sign, 27 - result.strength, result.resistance)
        with patch.object(P.UltraPagedConnectionMatrix, "contact", custom_contact):
            self.assertFalse(P._canonical_packed_slice_source(paged))
            self.assertEqual(base(paged, 1, 2, 7, 17), legacy_tile(paged, 1, 2, 7, 17))
        original_code = P.UltraPagedConnectionMatrix._code
        def custom_code(value, role, *arguments):
            result = original_code(value, role, *arguments)
            return 25 - result if role == "strengths" else result
        with patch.object(P.UltraPagedConnectionMatrix, "_code", custom_code):
            expected = legacy_tile(paged, 1, 2, 7, 17)
            self.assertEqual(base(paged, 1, 2, 7, 17), expected)
            self.assertEqual(paged.resident_tile(1, 2, 7, 17), expected)
        original_read = P._Stream.read
        reads = []
        def custom_read(value, start, count): reads.append(count); return original_read(value, start, count)
        with patch.object(P._Stream, "read", custom_read):
            self.assertEqual(base(paged, 1, 2, 7, 17), legacy_tile(paged, 1, 2, 7, 17))
        self.assertTrue(reads)
        self.assertLessEqual(max(reads), 2)
        self.assertTrue(P._canonical_packed_slice_source(paged))

    def test_read_pin_closure_generation_change_and_integrity_errors_remain_authoritative(self):
        resident = self.fixture(3, 67); original = self.convert(resident)
        reader = self.keep(original.pin())
        changed = self.keep(original.apply_local_updates([C.UltraConnectionUpdate(1, 9, strength=26)]))
        original.close(); self.pool.collect()
        with self.pool._temporary(65536, "inert existing projection scratch"):
            before = reader._resident_base_tile(1, 1, 7, 17)
            after = changed._resident_base_tile(1, 1, 7, 17)
        self.assertEqual(before.contact(0, 2).strength, resident.contact(1, 9).strength)
        self.assertEqual(after.contact(0, 2).strength, 26)
        reader.close()
        with self.assertRaisesRegex(RuntimeError, "closed"): reader._resident_base_tile(0, 1, 0, 8)
        # Force actual blob materialization by removing only the expendable
        # verified read cache through its normal owned eviction path.
        self.pool.trim_cache(0)
        held = dict(self.ledger.held)
        with patch.object(S.VerifiedBlob, "materialize", side_effect=C.UltraConnectionError("fixture source digest rejected")):
            with self.assertRaisesRegex(C.UltraConnectionError, "digest"):
                changed._resident_base_tile(0, 1, 0, 8)
        self.assertEqual(self.ledger.held, held)


if __name__ == "__main__": unittest.main()
