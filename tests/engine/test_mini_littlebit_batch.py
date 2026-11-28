"""Focused, dependency-free checks against Mini's scalar binary64 oracle."""

import importlib
from pathlib import Path
import struct
import sys
import tracemalloc
import types
import unittest


PACKAGE = "_omni_mini_littlebit_batch_contract"
package = types.ModuleType(PACKAGE)
package.__path__ = [str(Path(__file__).resolve().parents[2] / "engine" / "omni_core")]
sys.modules[PACKAGE] = package
codec = importlib.import_module(PACKAGE + ".mini_littlebit")


def _bits(values):
    return b"".join(struct.pack("<d", value) for value in values)


class MiniLittleBitBatchTests(unittest.TestCase):
    def setUp(self):
        try:
            self.batch = importlib.import_module(PACKAGE + ".mini_littlebit_batch")
        except ModuleNotFoundError as error:
            self.fail(str(error))

    def test_ordered_binary64_results_match_reference_per_input(self):
        inputs = (
            (2**53, 1, -(2**53), -0.0, 0.0),
            (1.0, 2**-1074, -1.0, -2.0, 1.5),
            (-0.0, 0.0, -0.0, 0.0, -0.0),
            (sys.float_info.max, -sys.float_info.max, 3, 1, -1),
        )
        for ranks in ((3,), (2, 2)):
            with self.subTest(ranks=ranks):
                layout = codec.MiniLayout(4, 5, ranks)
                paths = tuple(codec.MiniPath(
                    (1, -0.0, -2, 2**-24),
                    (1, 1, 1, -0.5, 65504),
                    (2, -1, 3)[:rank],
                    tuple(-1 if (i + p) % 3 == 1 else 1 for i in range(4 * rank)),
                    tuple(-1 if (i + p) % 7 > 4 else 1 for i in range(rank * 5)),
                ) for p, rank in enumerate(ranks))
                payload = codec.pack_payload(layout, paths)
                actual = self.batch.batch_forward(layout, payload, (iter(x) for x in inputs))
                expected = tuple(_bits(codec.reference_forward(layout, payload, x)) for x in inputs)
                self.assertEqual(tuple(map(_bits, actual)), expected)

    def test_shape_and_finite_inputs_are_checked_per_vector(self):
        layout = codec.MiniLayout(1, 3, (1,))
        payload = bytes.fromhex("003c003c003c003c003c0107")
        for invalid in ((1, 2), (1, 2, 3, 4), (1, float("nan"), 3),
                        (1, float("inf"), 3), (1, 2**1024, 3), (1, None, 3), None):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.batch.batch_forward(layout, payload, ((1, 2, 3), invalid))

    def test_cancellation_uses_column_order_and_rank_order(self):
        layout = codec.MiniLayout(3, 3, (3,))
        path = codec.MiniPath((1, 1, 1), (1, 1, 1), (2, 1, -2), (1,) * 9,
                             (1, 1, -1, 1, -1, 1, 1, 1, -1))
        payload = codec.pack_payload(layout, (path,))
        values = self.batch.batch_forward(layout, payload, ((2**52, 2**52, 1),))
        self.assertEqual(_bits(values[0]), _bits((2.0,) * 3))

        layout = codec.MiniLayout(1, 3, (1,))
        payload = bytes.fromhex("003c003c003c003c003c0107")
        values = self.batch.batch_forward(layout, payload, ((2**53, 1, -(2**53)),))
        self.assertEqual(_bits(values[0]), bytes(8))

    def test_malformed_payload_is_rejected_even_for_empty_batch(self):
        layout = codec.MiniLayout(1, 3, (1,))
        payload = bytes.fromhex("003c003c003c003c003c0107")
        self.assertEqual(self.batch.batch_forward(layout, payload, ()), ())
        for invalid in (payload[:-1], payload[:-1] + b"\x87", b"\x00\x7c" + payload[2:]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.batch.batch_forward(layout, invalid, ())

    def test_only_exact_immutable_bytes_are_admitted(self):
        layout = codec.MiniLayout(1, 1, (1,))
        payload = bytes.fromhex("003c003c003c0101")
        mutable = bytearray(payload)
        for alias in (mutable, memoryview(mutable).toreadonly(), memoryview(payload)):
            with self.subTest(alias=alias), self.assertRaises(ValueError):
                self.batch.batch_forward(layout, alias, ((1,),))

    def test_batch_bound_accepts_32_vectors_and_consumes_only_one_extra(self):
        layout = codec.MiniLayout(1, 1, (1,))
        payload = bytes.fromhex("003c003c003c0101")
        self.assertEqual(self.batch.batch_forward(layout, payload, ((2,),) * 32), ((2.0,),) * 32)

        def oversized():
            yield from ((2,),) * 33
            self.fail("read past the first excess vector")

        with self.assertRaises(ValueError):
            self.batch.batch_forward(layout, payload, oversized())

    def test_workspace_does_not_expand_the_dense_weight_matrix(self):
        if tracemalloc.is_tracing():
            self.skipTest("requires an isolated allocation trace")
        layout = codec.MiniLayout(512, 513, (2,))
        path = codec.MiniPath((1,) * 512, (1,) * 513, (1, 1), (1,) * 1024, (1,) * 1026)
        payload = codec.pack_payload(layout, (path,))
        inputs = ((1,) * 513, (2,) * 513)
        tracemalloc.start()
        try:
            values = self.batch.batch_forward(layout, payload, inputs)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertEqual(values, ((1026.0,) * 512, (2052.0,) * 512))
        # Allow interpreter allocation variance while staying well under the
        # 2 MiB of references alone in a dense Python float matrix of this size.
        self.assertLess(peak, 256 * 1024)
