"""Tiny CPU numerical components only; no brain, SDK or driver allocation."""
import importlib
from pathlib import Path
import sys
import types
import unittest

import torch


ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "_omni_basic_optional_component"
if PACKAGE not in sys.modules:
    package = types.ModuleType(PACKAGE)
    package.__path__ = [str(ROOT / "engine/omni_core")]
    sys.modules[PACKAGE] = package
C = importlib.import_module(PACKAGE + ".basic_ternary_codec")
K = importlib.import_module(PACKAGE + ".basic_optional_kernels")


def packed(trits, scales):
    return (torch.tensor(list(b"".join(C.iter_pack_trits(trits, len(trits)))), dtype=torch.uint8),
        torch.tensor(list(b"".join(C.iter_pack_scales(scales, len(scales)))), dtype=torch.uint8))


class BasicOptionalKernelContracts(unittest.TestCase):
    def test_canonical_203_bit_groups_cross_rows_and_final_tail_in_both_directions(self):
        for rows, width in ((3, 7), (3, 71), (2, 137), (33, 2)):
            with self.subTest(rows=rows, width=width), torch.no_grad():
                trits = [(index * 7) % 3 - 1 for index in range(rows * width)]
                scales = [0.125 * (1 + group % 4) for group in range((len(trits) + 127) // 128)]
                codes, scale_bytes = packed(trits, scales)
                dense = torch.tensor([value * scales[index // 128] for index, value in enumerate(trits)]).view(rows, width)
                activity = torch.arange(2 * width, dtype=torch.float32).view(2, width) / 17
                gradient = torch.arange(2 * rows, dtype=torch.float32).view(2, rows) / 11
                K.validate_basic_streams(codes, scale_bytes, width=width, rows=rows)
                torch.testing.assert_close(K.basic_float_forward(activity, codes, scale_bytes,
                    width=width, rows=rows), activity @ dense.T, rtol=1e-5, atol=1e-5)
                torch.testing.assert_close(K.basic_float_input_gradient(gradient, codes, scale_bytes,
                    width=width, rows=rows), gradient @ dense, rtol=1e-5, atol=1e-5)

    def test_shared_binary16_subnormal_scale_is_not_zeroed_or_per_edge_strength(self):
        with torch.no_grad():
            codes, scale_bytes = packed([1, -1, 0, 1], [2.0 ** -24])
            source = torch.tensor([[1.0, 3.0, 8.0, 2.0]])
            result = K.basic_float_forward(source, codes, scale_bytes, width=4, rows=1)
            self.assertEqual(result.item(), 0.0)
            result = K.basic_float_forward(torch.ones((1, 4)), codes, scale_bytes, width=4, rows=1)
            self.assertEqual(result.item(), 2.0 ** -24)

    def test_explicit_native_fp32_profile_does_not_claim_cpu_abi3_double_accumulation(self):
        codes, scales = packed([1, 1, 1], [1.0])
        incoming = torch.tensor([[float(2 ** 24), 1.0, -float(2 ** 24)]])
        with torch.no_grad():
            result = K.basic_float_forward(incoming, codes, scales, width=3, rows=1)
        self.assertEqual(result.item(), 0.0)
        self.assertEqual(sum(float(value) for value in incoming[0]), 1.0)

    def test_reserved_rank_padding_and_nonpositive_nonfinite_scales_refuse(self):
        codes, scales = packed([0], [1.0])
        for broken in (3, 128):
            with self.subTest(code=broken), self.assertRaises(ValueError):
                K.validate_basic_streams(torch.tensor([broken], dtype=torch.uint8), scales, width=1, rows=1)
        for low, high in ((0, 0), (0, 128), (0, 124), (1, 124)):
            with self.subTest(scale=(low, high)), self.assertRaises(ValueError):
                K.validate_basic_streams(codes, torch.tensor([low, high], dtype=torch.uint8), width=1, rows=1)

    def test_byte_geometry_cannot_accept_five_trits_per_byte_or_per_connection_strength(self):
        codes, scales = packed([1] * 256, [1.0, 2.0])
        activity = torch.ones((0, 64))
        self.assertEqual(K.basic_float_forward(activity, codes, scales, width=64, rows=4).shape, (0, 4))
        with self.assertRaisesRegex(ValueError, "extents"):
            K.basic_float_forward(torch.ones((1, 64)), torch.zeros((52,), dtype=torch.uint8), scales,
                width=64, rows=4)
        with self.assertRaisesRegex(ValueError, "extents"):
            K.basic_float_forward(torch.ones((1, 64)), codes, torch.ones((256,), dtype=torch.uint8), width=64, rows=4)


if __name__ == "__main__":
    unittest.main()
