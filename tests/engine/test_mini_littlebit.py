"""Small stdlib-only fixtures; no brains, native kernels, or app imports."""

import importlib
from pathlib import Path
import sys
import types
import unittest


PACKAGE = "_omni_mini_littlebit_contract"
package = types.ModuleType(PACKAGE)
package.__path__ = [str(Path(__file__).resolve().parents[2] / "engine" / "omni_core")]
sys.modules[PACKAGE] = package


class MiniLittleBitTests(unittest.TestCase):
    def setUp(self):
        try:
            self.codec = importlib.import_module(PACKAGE + ".mini_littlebit")
        except ModuleNotFoundError as error:
            self.fail(str(error))

    def test_rank_choices_charge_all_scale_bytes_and_each_sign_stream_padding(self):
        for rows, cols, ranks, budget, payload, minimum, fits in (
            (512, 512, (22, 22), 9830, 9816, 3088, True),
            (256, 256, (21,), 2457, 2410, 1552, True),
            (257, 257, (21,), 2476, 2420, 1558, True),
            (205, 748, (8, 8), 5750, 5750, 2875, True),
            (96, 507, (8,), 1825, 1825, 1825, True),
            (3, 5, (3,), 0, 26, 26, False),
        ):
            with self.subTest(rows=rows, cols=cols):
                layout = self.codec.choose_layout(rows, cols)
                self.assertEqual(layout.ranks, ranks)
                self.assertEqual(layout.budget_bytes, budget)
                self.assertEqual(layout.payload_bytes, payload)
                self.assertEqual(layout.minimum_payload_bytes, minimum)
                self.assertIs(layout.fits_budget, fits)

    def test_reports_only_unavoidable_minimum_rank_overhead(self):
        tiny = self.codec.choose_layout(3, 5)
        exact = self.codec.choose_layout(96, 507)
        self.assertEqual(tiny.minimum_overhead_bytes, 26)
        self.assertEqual(exact.minimum_overhead_bytes, 0)

    def test_rejects_invalid_layout_dimensions_and_rank_capacity(self):
        for args in ((0, 3), (3, -1), (True, 4), (4, 4.0)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                self.codec.choose_layout(*args)
        for ranks in ((), (0,), (2, 1), (2, 2), (1, 1, 1), (True,)):
            with self.subTest(ranks=ranks), self.assertRaises(ValueError):
                self.codec.MiniLayout(3, 3, ranks)

    def _fixture(self):
        layout = self.codec.MiniLayout(2, 3, (1, 1))
        paths = (
            self.codec.MiniPath((2, -3), (.5, 2, -1), (.25,), (1, -1), (1, -1, 1)),
            self.codec.MiniPath((1, 2), (1, 1, 1), (-2,), (-1, -1), (1, 1, -1)),
        )
        payload = bytes.fromhex("004000c20038004000bc00340105 003c0040003c003c003c00c00003")
        return layout, paths, payload

    def test_exact_canonical_fp16_and_lsb_first_bytes(self):
        layout, paths, payload = self._fixture()
        self.assertEqual(layout.payload_bytes, 28)
        self.assertEqual(self.codec.pack_payload(layout, paths), payload)
        self.assertEqual(self.codec.unpack_payload(layout, payload), paths)

    def test_finite_fp16_rounding_preserves_subnormal_and_signed_zero(self):
        layout = self.codec.MiniLayout(1, 1, (1,))
        path = self.codec.MiniPath((1 + 2**-11,), (2**-24,), (-0.0,), (-1,), (1,))
        payload = self.codec.pack_payload(layout, (path,))
        self.assertEqual(payload, bytes.fromhex("003c010000800001"))
        self.assertEqual(self.codec.pack_payload(layout, self.codec.unpack_payload(layout, payload)), payload)

    def test_rejects_malformed_payload_instead_of_repairing(self):
        layout, _, payload = self._fixture()
        bad_u = payload[:12] + b"\x81" + payload[13:]
        bad_v = payload[:27] + b"\x83"
        infinity = b"\x00\x7c" + payload[2:]
        nan = payload[:24] + b"\x01\x7e" + payload[26:]
        for invalid in (payload[:-1], payload + b"\0", bad_u, bad_v, infinity, nan):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.codec.validate_payload(layout, invalid)
        self.assertIsNone(self.codec.validate_payload(layout, payload))

    def test_pack_refuses_non_signs_bad_lengths_and_unrepresentable_scales(self):
        layout, paths, _ = self._fixture()
        h, g, l, u, v = paths[0].h, paths[0].g, paths[0].l, paths[0].u, paths[0].v
        for path in (
            self.codec.MiniPath(h, g, l, (1, 0), v),
            self.codec.MiniPath(h, g, l, (1, True), v),
            self.codec.MiniPath(h, g, l, u, (1, -1)),
            self.codec.MiniPath(h, g, l, u, (1, -1, 1, -1)),
            self.codec.MiniPath((2,), g, l, u, v),
            self.codec.MiniPath(h, g, (65520,), u, v),
            self.codec.MiniPath(h, g, (float("nan"),), u, v),
        ):
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.codec.pack_payload(layout, (path, paths[1]))
        with self.assertRaises(ValueError):
            self.codec.pack_payload(layout, paths[:1])

    def test_reference_evaluates_nonuniform_signed_scales_and_sums_paths(self):
        layout, _, payload = self._fixture()
        self.assertEqual(self.codec.reference_forward(layout, payload, (4, 1, 2)), (5.0, 10.5))
        with self.assertRaises(ValueError):
            self.codec.reference_forward(layout, payload, (1, 2))
        for invalid in (float("inf"), 2**1024, None):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.codec.reference_forward(layout, payload, (1, invalid, 2))

    def test_reference_folds_columns_left_to_right_for_cancellation(self):
        layout = self.codec.MiniLayout(1, 3, (1,))
        path = self.codec.MiniPath((1,), (1, 1, 1), (1,), (1,), (1, 1, 1))
        payload = self.codec.pack_payload(layout, (path,))
        self.assertEqual(self.codec.reference_forward(layout, payload, (2**53, 1, -(2**53))), (0.0,))

    def test_reference_crosses_factor_rows_and_bytes_in_row_major_order(self):
        layout = self.codec.MiniLayout(3, 5, (2,))
        path = self.codec.MiniPath(
            (1, 2, 3), (1, 1, 1, 1, 1), (2, 3), (1, -1, 1, 1, -1, 1),
            (1, 1, 1, -1, -1, -1, -1, -1, 1, 1),
        )
        payload = self.codec.pack_payload(layout, (path,))
        self.assertEqual(payload[-3:], b"\x2d\x07\x03")
        self.assertEqual(self.codec.reference_forward(layout, payload, (1, 2, 3, 4, 5)), (-15.0, 6.0, 45.0))
