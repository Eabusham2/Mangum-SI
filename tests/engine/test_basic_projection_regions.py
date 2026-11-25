"""Tiny CPU packed-operator fixtures; no model, brain, driver or SDK work."""
import importlib
from pathlib import Path
import sys
import types
import unittest

import torch


ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "_omni_basic_projection_regions_component"
if PACKAGE not in sys.modules:
    package = types.ModuleType(PACKAGE)
    package.__path__ = [str(ROOT / "engine/omni_core")]
    sys.modules[PACKAGE] = package
R = importlib.import_module(PACKAGE + ".basic_projection_regions")
C = importlib.import_module(PACKAGE + ".basic_ternary_codec")


def packed(values, scales):
    return (torch.tensor(list(b"".join(C.iter_pack_trits(values, len(values)))), dtype=torch.uint8),
        torch.tensor(list(b"".join(C.iter_pack_scales(scales, len(scales)))), dtype=torch.uint8))


class BasicProjectionRegionContracts(unittest.TestCase):
    def run_window(self, accumulator, activity, codes, scales, start, columns, *, transpose=False):
        window = R.projection_window(self.count, start, columns)
        result = R.accumulate_f64_window(accumulator, activity,
            codes[window.code_start:window.code_start + window.code_bytes],
            scales[window.scale_start:window.scale_start + window.scale_bytes], window, transpose=transpose)
        self.assertIs(result, accumulator)

    def test_original_bit_alignment_and_shared_scales_survive_column_windows_without_repacking(self):
        rows, width = 3, 137
        self.count = rows * width
        trits = [index % 3 - 1 for index in range(self.count)]
        gains = [.25 * (index + 1) for index in range((self.count + 127) // 128)]
        codes, scales = packed(trits, gains)
        activity = torch.arange(width * 2, dtype=torch.float32).remainder(17).reshape(2, width) / 8
        expected, actual = torch.empty((2, rows)), torch.empty((2, rows))
        with torch.no_grad():
            for row in range(rows):
                accumulator = torch.zeros((2, 1), dtype=torch.float64)
                for start in range(0, width, 19):
                    count = min(19, width - start)
                    self.run_window(accumulator, activity[:, start:start + count], codes, scales,
                        row * width + start, count)
                actual[:, row:row + 1].copy_(accumulator.to(dtype=torch.float32))
                for sample in range(2):
                    total = 0.0
                    for column in range(width):
                        ordinal = row * width + column
                        total += float(activity[sample, column]) * trits[ordinal] * gains[ordinal // 128]
                    expected[sample, row] = total
        self.assertTrue(torch.equal(actual, expected))

    def test_adjoint_output_columns_keep_original_row_reduction_order(self):
        rows, width = 7, 41
        self.count = rows * width
        trits = [(index * 7 + index // 9) % 3 - 1 for index in range(self.count)]
        gains = [.5, 1.5, 2.0]
        codes, scales = packed(trits, gains)
        gradient = torch.tensor([[2. ** 24, 1., -2. ** 24, 2., -3., .25, .5]])
        actual, expected = torch.empty((1, width)), torch.empty((1, width))
        with torch.no_grad():
            for start in range(0, width, 11):
                count = min(11, width - start)
                accumulator = torch.zeros((1, count), dtype=torch.float64)
                for row in range(rows):
                    self.run_window(accumulator, gradient[:, row:row + 1], codes, scales,
                        row * width + start, count, transpose=True)
                actual[:, start:start + count].copy_(accumulator.to(dtype=torch.float32))
            for column in range(width):
                total = 0.0
                for row in range(rows):
                    ordinal = row * width + column
                    total += float(gradient[0, row]) * trits[ordinal] * gains[ordinal // 128]
                expected[0, column] = total
        self.assertTrue(torch.equal(actual, expected))

    def test_cancellation_sensitive_sum_is_not_rounded_between_windows(self):
        self.count = 3
        codes, scales = packed([1, 1, 1], [1.0])
        activity = torch.tensor([[2. ** 24, 1., -2. ** 24]])
        result = torch.zeros((1, 1), dtype=torch.float64)
        with torch.no_grad():
            for column in range(3):
                self.run_window(result, activity[:, column:column + 1], codes, scales, column, 1)
        self.assertEqual(result.to(dtype=torch.float32).item(), 1.0)
        window = R.projection_window(self.count, 0, 3)
        with self.assertRaisesRegex(ValueError, "actual F64"):
            R.accumulate_f64_window(result.float(), activity, codes, scales, window)

    def test_cancelled_region_never_returns_a_completed_partial_sum(self):
        codes, scales = packed([1, 1, 1], [1.0])
        window = R.projection_window(3, 0, 3)
        output = torch.zeros((1, 1), dtype=torch.float64)
        calls = iter((False, True))
        with torch.no_grad(), self.assertRaisesRegex(InterruptedError, "cancelled"):
            R.accumulate_f64_window(output, torch.ones((1, 3)), codes, scales, window,
                cancelled=lambda: next(calls))
        self.assertEqual(output.item(), 1.0)


if __name__ == "__main__":
    unittest.main()
