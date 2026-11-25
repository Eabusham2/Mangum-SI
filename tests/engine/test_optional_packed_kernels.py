"""Small CPU tensor arithmetic contracts, not optional-hardware proof."""
import importlib.util
import importlib
import ctypes
from pathlib import Path
import random
import sys
import unittest
import types
from unittest.mock import patch

import torch


ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("owned_optional_packed_math", ROOT / "engine/omni_core/optional_packed_kernels.py")
K = importlib.util.module_from_spec(spec); sys.modules[spec.name] = K; spec.loader.exec_module(K)


def fixture(codec, rows=3, width=5):
    signs = [[(row * 3 + column * 7) % 3 for column in range(width)] for row in range(rows)]
    largest = 16 if codec == "standard16" else 26
    gains = [[1 + (row * 11 + column * 3) % largest for column in range(width)] for row in range(rows)]
    packed = torch.tensor(list(K._fixture_stream(signs, 2, padding=0x55)), dtype=torch.uint8).reshape(rows, (width * 2 + 7) // 8)
    if codec == "standard16":
        auxiliary = torch.tensor([[(column % 16) * 16 + gain - 1 for column, gain in enumerate(row)] for row in gains], dtype=torch.uint8)
    else:
        auxiliary = torch.tensor(list(K._fixture_stream([[value - 1 for value in row] for row in gains], 5)), dtype=torch.uint8).reshape(rows, (width * 5 + 7) // 8)
    weights = torch.tensor([[(code - 1) * gain for code, gain in zip(row, strength)] for row, strength in zip(signs, gains)], dtype=torch.int64)
    return packed, auxiliary, weights


class PackedDeviceArithmeticCases(unittest.TestCase):
    def test_original_cpu_floating_accumulation_preserves_cancellation(self):
        package = "owned_packed_cpu_dispatch"
        namespace = types.ModuleType(package); namespace.__path__ = [str(ROOT / "engine/omni_core")]
        sys.modules[package] = namespace
        native = importlib.import_module(package + ".packed_native_kernel")
        def floating(inputs, _signs, _states, _batch, _width, _rows, output):
            values = ctypes.cast(inputs, ctypes.POINTER(ctypes.c_float))
            ctypes.cast(output, ctypes.POINTER(ctypes.c_float))[0] = sum(float(values[index]) for index in range(3))
            return 0
        library = types.SimpleNamespace(omni_weighted_ternary_forward_f32=floating,
            omni_weighted_ternary_input_gradient_f32=floating)
        values = torch.tensor([[float(1 << 24), 1., -float(1 << 24)]])
        with patch.object(native, "_library", return_value=library):
            forward = native.packed_forward_float(values, torch.tensor([[0x6a]], dtype=torch.uint8), None, 3, 1)
            adjoint = native.packed_input_gradient_f32(values, torch.tensor([[0x56], [0x56], [0x56]], dtype=torch.uint8), None, 1, 3)
        self.assertEqual(forward.item(), 1.)
        self.assertEqual(adjoint.item(), 1.)

    def test_both_actual_codecs_signed_byte_projection_exact_across_row_and_column_tiles(self):
        for codec in ("standard16", "ultra26"):
            signs, strength, weights = fixture(codec, 37, 263)
            activity = torch.tensor([[((column * 9 + sample) % 256) - 128 for column in range(263)] for sample in range(2)], dtype=torch.int8)
            K.validate_packed_streams(signs, strength, codec=codec, width=263, rows=37)
            pairs = K.packed_i8_limbs(activity, signs, strength, codec=codec, width=263, rows=37)
            result = pairs.contiguous().view(torch.int64).reshape(2, 37)
            self.assertTrue(torch.equal(result, activity.to(torch.int64) @ weights.T))

    def test_standard_i8_gemm_tiles_keep_exact_results_and_cancel_boundaries(self):
        rows, width = 33, 37
        signs, strength, weights = fixture("standard16", rows, width)
        activity = torch.arange(-128, -128 + 2 * width, dtype=torch.int8).reshape(2, width)
        base = torch.tensor([[(row * 3 + column * 7) % 3 - 1
            for column in range(width)] for row in range(rows)], dtype=torch.int64)
        for states, reference in ((None, base), (strength, weights)):
            ordinary_boundaries, tiled_boundaries = [], []
            options = dict(codec="standard16", width=width, rows=rows)
            ordinary = K.packed_i8_limbs(activity, signs, states, **options,
                cancelled=lambda: ordinary_boundaries.append(None))
            with patch.object(K, "_xpu_standard_i8_mm", return_value=torch.ops.aten._int_mm.default):
                actual = K.packed_i8_limbs(activity, signs, states, **options,
                    cancelled=lambda: tiled_boundaries.append(None))
            self.assertTrue(torch.equal(actual, ordinary))
            self.assertTrue(torch.equal(actual.view(torch.int64).reshape(2, rows), activity.to(torch.int64) @ reference.T))
            self.assertEqual(tiled_boundaries, ordinary_boundaries)

    def test_standard_i8_out_reuses_one_sized_slab_and_retires_before_stream_switch(self):
        rows, width = 33, 37
        signs, strength, weights = fixture("standard16", rows, width)
        activity = torch.arange(-128, -128 + 3 * width, dtype=torch.int8).reshape(3, width)
        options = dict(codec="standard16", width=width, rows=rows)
        expected = activity.to(torch.int64) @ weights.T
        outputs, boundaries = [], []

        def out(left, right, *, out):
            self.assertEqual(tuple(out.shape), (left.shape[0], right.shape[1]))
            self.assertEqual(out.dtype, torch.int32)
            self.assertTrue(out.is_contiguous())
            outputs.append(out)
            return torch.ops.aten._int_mm.out(left, right, out=out)

        with patch.object(K, "BATCH_TILE", 2), patch.object(K, "_xpu_standard_i8_mm", return_value=torch.ops.aten._int_mm.default):
            ordinary = K.packed_i8_limbs(activity, signs, strength, **options,
                cancelled=lambda: boundaries.append(None))
            callbacks, stream = [], [0]
            def canceled():
                callbacks.append(None)
                return False
            with patch.object(K, "_xpu_standard_i8_mm_out", return_value=(out, lambda _: stream[0], lambda: True)):
                actual = K.packed_i8_limbs(activity, signs, strength, **options, cancelled=canceled)
                self.assertTrue(torch.equal(actual, ordinary))
                self.assertTrue(torch.equal(actual.view(torch.int64).reshape(3, rows), expected))
                self.assertEqual(callbacks, boundaries)
                self.assertEqual(len(outputs), 12)
                self.assertEqual(len({id(value) for value in outputs}), 4)
                self.assertTrue(all(outputs[index] is outputs[index + 1] is outputs[index + 2] for index in range(0, 12, 3)))

                outputs.clear()
                callbacks.clear()
                def switch():
                    callbacks.append(None)
                    if len(callbacks) == 4: stream[0] += 1
                    return False
                actual = K.packed_i8_limbs(activity, signs, strength, **options, cancelled=switch)
                self.assertTrue(torch.equal(actual, ordinary))
                self.assertEqual(callbacks, boundaries)
                self.assertEqual(len(outputs), 1)

                outputs.clear()
                callbacks.clear()
                def stop():
                    callbacks.append(None)
                    return len(callbacks) == 4
                with self.assertRaisesRegex(InterruptedError, "cancelled"):
                    K.packed_i8_limbs(activity, signs, strength, **options, cancelled=stop)
                self.assertEqual(len(outputs), 1)

    def test_floating_projection_and_input_gradient_keep_resistance_out_of_multiply(self):
        for codec in ("standard16", "ultra26"):
            signs, strength, weights = fixture(codec, 4, 9)
            activity = torch.arange(18, dtype=torch.float32).reshape(2, 9) / 8
            gradient = torch.arange(8, dtype=torch.float32).reshape(2, 4) / 4
            self.assertTrue(torch.equal(K.packed_float_forward(activity, signs, strength, codec=codec, width=9, rows=4), activity @ weights.float().T))
            self.assertTrue(torch.equal(K.packed_float_input_gradient(gradient, signs, strength, codec=codec, width=9, rows=4), gradient @ weights.float()))
            if codec == "standard16":
                changed = torch.remainder(strength, 16) + 240
                self.assertTrue(torch.equal(K.packed_float_forward(activity, signs, changed, codec=codec, width=9, rows=4), activity @ weights.float().T))

    def test_signed64_to_float32_is_exact_nearest_even_not_rounded_float_accumulation(self):
        rng = random.Random(173)
        values = [0, 1, -1, (1 << 24) + 1, (1 << 24) + 3, (1 << 31) - 1, 1 << 31,
            (1 << 63) - 1, -(1 << 63), -(1 << 31) - 1]
        values += [rng.randrange(-(1 << 63), 1 << 63) for _ in range(256)]
        original = torch.tensor(values, dtype=torch.int64)
        actual = K.packed_integer_to_float(original)
        self.assertTrue(torch.equal(actual.view(torch.int32), original.float().view(torch.int32)))

    def test_independent_contacts_and_integer_concatenation_preserve_carries(self):
        value = torch.tensor([[(1 << 31) - 1, -(1 << 31)], [(1 << 53) + 3, -1]], dtype=torch.int64)
        expected = value.clone()
        activity = torch.tensor([127, -128], dtype=torch.int8)
        K.packed_add_contact_column(value, 0, activity, -16)
        expected[:, 0].add_(activity.to(torch.int64) * -16)
        self.assertTrue(torch.equal(value, expected))
        joined = K.packed_integer_cat([value, value], -1)
        self.assertTrue(torch.equal(joined, torch.cat([value, value], -1)))

    def test_reserved_signs_strengths_and_noncanonical_padding_are_rejected(self):
        signs, auxiliary, _weights = fixture("ultra26")
        invalid = signs.clone(); invalid[0, 0] = 255
        with self.assertRaisesRegex(ValueError, "sign"):
            K.validate_packed_streams(invalid, auxiliary, codec="ultra26", width=5, rows=3)
        invalid = auxiliary.clone(); invalid[0, 0] = 31
        with self.assertRaisesRegex(ValueError, "strength"):
            K.validate_packed_streams(signs, invalid, codec="ultra26", width=5, rows=3)
        invalid = auxiliary.clone(); invalid[0, -1] = 255
        with self.assertRaises(ValueError): K.validate_packed_streams(signs, invalid, codec="ultra26", width=5, rows=3)

    def test_cpu_reference_math_cannot_issue_native_hardware_receipts(self):
        self.assertIsNone(K.native_packed_capability("cpu"))
        with self.assertRaises(K.NativePackedKernelNotQualified):
            K.qualify_native_packed_backend(object(), "cpu")
        self.assertIsNone(K.native_packed_capability("npu:0"))
        with patch.dict("os.environ", {"TORCH_NPU_FALLBACK_CPU_DISABLE": "0"}):
            with self.assertRaisesRegex(K.NativePackedKernelNotQualified, "FALLBACK_CPU_DISABLE"):
                K.qualify_native_packed_backend(object(), "npu:0")


if __name__ == "__main__": unittest.main()
