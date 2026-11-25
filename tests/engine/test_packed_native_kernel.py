import platform
import sys
import unittest
from unittest.mock import Mock, patch

import torch

from omni_core.acceleration import acceleration_scope
from omni_core.model import PackedAdaptiveBitLinear, pack_ternary_weight
from omni_core.packed_native_kernel import (
    native_packed_kernel_available, packed_forward_i8, packed_input_gradient_f32,
)


def _assert_projection_rows_invariant(case, device):
    generator = torch.Generator().manual_seed(351)
    for width in (257, 2048, 4096):
        activity = torch.randint(-127, 128, (8, width), generator=generator, dtype=torch.int8).to(device)
        signs = pack_ternary_weight(torch.randint(-1, 2, (64, width), generator=generator, dtype=torch.int8)).to(device)
        strengths = torch.randint(0, 256, (64, width), generator=generator, dtype=torch.uint8).to(device)
        for states in (None, strengths):
            with case.subTest(device=device, width=width, strengths=states is not None):
                serial = torch.cat([packed_forward_i8(row[None], signs, states, width, 64) for row in activity]).cpu()
                for count in (2, 4, 8):
                    batch = packed_forward_i8(activity[:count], signs, states, width, 64).cpu()
                    case.assertTrue(torch.equal(batch, serial[:count]), f"batch size {count} changed a row")


@unittest.skipUnless(native_packed_kernel_available(), "build native kernel before running native checks")
class NativePackedKernelTest(unittest.TestCase):
    def test_projection_is_batch_size_invariant(self):
        _assert_projection_rows_invariant(self, "cpu")

    def test_acceleration_off_uses_native_literal_cpu_forward_and_adjoint(self):
        from omni_core import packed_native_kernel

        generator = torch.Generator().manual_seed(85)
        width, rows = 33, 16
        activity = torch.randint(-128, 128, (4, width), generator=generator, dtype=torch.int8)
        signs = pack_ternary_weight(torch.randint(-1, 2, (rows, width), generator=generator, dtype=torch.int8))
        states = torch.randint(0, 256, (rows, width), generator=generator, dtype=torch.uint8)
        gradient = torch.randn((4, rows), generator=generator)
        expected = packed_forward_i8(activity, signs, states, width, rows)
        expected_adjoint = packed_input_gradient_f32(gradient, signs, states, width, rows)
        library = packed_native_kernel._library()
        forward, adjoint = library.omni_weighted_ternary_forward_i8_literal, library.omni_weighted_ternary_input_gradient_f32_literal
        with acceleration_scope(False), patch.object(library, "omni_weighted_ternary_forward_i8_literal",
                wraps=forward) as literal_forward, patch.object(library, "omni_weighted_ternary_input_gradient_f32_literal",
                wraps=adjoint) as literal_adjoint:
            actual = packed_forward_i8(activity, signs, states, width, rows)
            actual_adjoint = packed_input_gradient_f32(gradient, signs, states, width, rows)
            literal_forward.assert_called_once()
            literal_adjoint.assert_called_once()
        self.assertTrue(torch.equal(actual, expected))
        self.assertTrue(torch.equal(actual_adjoint.view(torch.int32), expected_adjoint.view(torch.int32)))

    @unittest.skipUnless(sys.platform == "darwin" and platform.machine() == "arm64", "Arm CPU pair kernel")
    def test_ordered_expert_pair_keeps_original_gate_indices_and_rounding(self):
        from omni_core.parallel_experts import _combine_ordered_pair

        generator = torch.Generator().manual_seed(70)
        mixed, first, second = [torch.randn((4, 2, 2051), generator=generator) * 1e12 for _ in range(3)]
        routing = torch.rand((4, 7), generator=generator)
        routing[0, 1] = -0.0
        mixed[0, 0, 0] = first[0, 0, 0] = second[0, 0, 0] = -0.0
        expected = (mixed + first * routing[:, 1, None, None]) + second * routing[:, 5, None, None]
        self.assertTrue(_combine_ordered_pair(mixed, (first, second), routing, (1, 5)))
        self.assertTrue(torch.equal(mixed.view(torch.int32), expected.view(torch.int32)))

        second[-1, -1, -1] = float("nan")  # No prefix may be written on refusal.
        unchanged = mixed.clone()
        self.assertFalse(_combine_ordered_pair(mixed, (first, second), routing, (1, 5)))
        second[-1, -1, -1] = 0
        self.assertFalse(_combine_ordered_pair(mixed, (mixed, second), routing, (1, 5)))
        self.assertFalse(_combine_ordered_pair(mixed, (first, second), routing, (5, 1)))
        self.assertTrue(torch.equal(mixed.view(torch.int32), unchanged.view(torch.int32)))

    def test_standard_projection_retains_row_bits_through_quantization_scale_and_bias(self):
        width, outputs = 257, 65
        generator = torch.Generator().manual_seed(302)
        layer = PackedAdaptiveBitLinear(width, outputs, scale=.017, bias=True).eval()
        layer.set_ternary_weight_(torch.randint(-1, 2, (outputs, width), dtype=torch.int8, generator=generator))
        layer.set_connection_strengths_(torch.randint(1, 17, (outputs, width), dtype=torch.uint8, generator=generator))
        with torch.no_grad():
            bias = torch.arange(outputs, dtype=torch.int8).remainder(3).sub(1).view(1, -1)
            layer._packed_forward_bias.copy_(pack_ternary_weight(bias))
            rows = torch.randn((8, width), generator=generator) * torch.logspace(-4, 4, 8).view(-1, 1)
            for device in ("cpu", "mps") if torch.backends.mps.is_available() else ("cpu",):
                with self.subTest(device=device):
                    placed, inputs = layer.to(device), rows.to(device)
                    solo = torch.cat([placed(row[None]).cpu() for row in inputs]).view(torch.int32)
                    for count in (2, 4, 8):
                        batch = placed(inputs[-count:]).cpu().view(torch.int32)
                        self.assertTrue(torch.equal(batch, solo[-count:]), f"batch size {count} changed projected bits")

    def test_odd_widths_and_every_strength_match_exact_integer_reference(self):
        generator = torch.Generator().manual_seed(91)
        for width in (1, 3, 4, 5, 19, 257):
            signs = torch.randint(-1, 2, (7, width), dtype=torch.int8, generator=generator)
            states = torch.randint(0, 256, signs.shape, dtype=torch.uint8, generator=generator)
            activity = torch.randint(-127, 128, (3, width), dtype=torch.int8, generator=generator)
            expected = activity.to(torch.int64) @ (signs.to(torch.int64) * ((states.to(torch.int64) & 15) + 1)).t()
            with patch("omni_core.model.unpack_ternary_weight_rows", side_effect=AssertionError("weight decoding must stay inside kernel")):
                actual = packed_forward_i8(activity, pack_ternary_weight(signs), states, width, 7)
            self.assertTrue(torch.equal(actual, expected), width)

    def test_unit_strength_uses_original_native_signs(self):
        signs = torch.tensor([[-1, 0, 1], [1, -1, 0]], dtype=torch.int8)
        activity = torch.tensor([[127, -127, 13]], dtype=torch.int8)
        self.assertTrue(torch.equal(packed_forward_i8(activity, pack_ternary_weight(signs), None, 3, 2),
            activity.to(torch.int64) @ signs.to(torch.int64).t()))

    def test_direct_packed_input_gradient(self):
        signs = torch.tensor([[-1, 1, 0], [1, -1, 1]], dtype=torch.int8)
        states = torch.tensor([[0, 1, 255], [15, 240, 8]], dtype=torch.uint8)
        gradient = torch.tensor([[.5, -2], [4, 3]], dtype=torch.float32)
        expected = gradient @ (signs.float() * ((states & 15).float() + 1))
        self.assertTrue(torch.equal(packed_input_gradient_f32(gradient, pack_ternary_weight(signs), states, 3, 2), expected))

    def test_rejects_reserved_signs_and_wrong_buffers(self):
        activity = torch.ones(1, 3, dtype=torch.int8)
        with self.assertRaisesRegex(ValueError, "reserved"):
            packed_forward_i8(activity, torch.tensor([[0x57]], dtype=torch.uint8), None, 3, 1)
        with self.assertRaisesRegex(ValueError, "connection state"):
            packed_forward_i8(activity, torch.tensor([[0x55]], dtype=torch.uint8), torch.ones(2, 3, dtype=torch.uint8), 3, 1)
        with self.assertRaisesRegex(ValueError, "int8 activations"):
            packed_forward_i8(activity.float(), torch.tensor([[0x55]], dtype=torch.uint8), None, 3, 1)

    def test_empty_batch_is_valid(self):
        result = packed_forward_i8(torch.empty(0, 3, dtype=torch.int8), torch.tensor([[0x55]], dtype=torch.uint8), None, 3, 1)
        self.assertEqual(tuple(result.shape), (0, 1))

    def test_neutral_batch_proves_every_used_sign_and_ignores_padding(self):
        samples, width, rows = 5, 259, 3
        activity = (torch.arange(samples * width) % 256 - 128).to(torch.int8).reshape(samples, width)
        states = (torch.arange(rows * width) * 17 % 256).to(torch.uint8).reshape(rows, width)
        signs = torch.full((rows, (width + 3) // 4), 0x55, dtype=torch.uint8)
        signs[:, -1].bitwise_or_(0xc0)  # Unused trit is reserved; the used trits are neutral.
        expected = torch.zeros((samples, rows), dtype=torch.int64)
        self.assertTrue(torch.equal(packed_forward_i8(activity, signs, states, width, rows), expected))
        signs[-1, -1] = 0xe5  # The last USED trit now adds one nonzero coefficient.
        expected[:, -1] = activity[:, -1].to(torch.int64) * (int(states[-1, -1]) % 16 + 1)
        self.assertTrue(torch.equal(packed_forward_i8(activity, signs, states, width, rows), expected))
        signs[-1, -1] = 0xf5
        with self.assertRaisesRegex(ValueError, "reserved"):
            packed_forward_i8(activity, signs, states, width, rows)

    def test_neutral_base_does_not_remove_independent_repeated_contacts(self):
        layer = PackedAdaptiveBitLinear(259, 33, scale=.25, bias=True).eval()
        layer.fill_ternary_(0)
        layer.add_parallel_connection_(32, 258, sign=1, strength=16)
        layer.add_parallel_connection_(32, 258, sign=-1, strength=3)
        with torch.no_grad():
            output = layer(torch.ones((5, 259)))
        expected = torch.zeros((5, 33))
        expected[:, -1] = (127.0 * (16 - 3)) * (1.0 / 127.0) * .25
        self.assertTrue(torch.equal(output, expected))


@unittest.skipUnless(torch.backends.mps.is_available() and hasattr(torch.mps, "compile_shader"), "Metal compiler unavailable")
class MetalPackedKernelTest(unittest.TestCase):
    def test_projection_is_batch_size_invariant(self):
        _assert_projection_rows_invariant(self, "mps")

    def test_acceleration_off_preserves_metal_device_without_matrix_calibration(self):
        from omni_core import packed_native_kernel as native

        # Cover the wide-row grouping threshold and its odd padded tail, not
        # just a narrow shape where the grouped shader is already scalar.
        generator = torch.Generator().manual_seed(516)
        for width in (32, 1024, 1025):
            for weighted in (False, True):
                with self.subTest(width=width, weighted=weighted):
                    rows = 16
                    activity = torch.randint(-128, 128, (8, width), generator=generator, dtype=torch.int8)
                    weights = torch.randint(-1, 2, (rows, width), generator=generator, dtype=torch.int8)
                    signs = pack_ternary_weight(weights)
                    states = (torch.randint(0, 256, (rows, width), generator=generator, dtype=torch.uint8)
                              if weighted else None)
                    reference = activity.to(torch.int64) @ (weights.to(torch.int64) * (
                        (states.to(torch.int64) & 15) + 1 if weighted else 1)).t()
                    observed = Mock(wraps=native._metal_library())
                    observed.packed_forward_i8.side_effect = AssertionError("grouped kernel while Off")
                    with acceleration_scope(False), patch.object(native, "_metal_library", return_value=observed), patch(
                            "omni_core.metal_packed_i8_matrix.maybe_dispatch_matrix_i8",
                            side_effect=AssertionError("matrix selection while Off")):
                        actual = packed_forward_i8(activity.to("mps"), signs.to("mps"),
                            states.to("mps") if weighted else None, width, rows)
                    observed.packed_forward_i8_literal.assert_called_once()
                    self.assertEqual(actual.device.type, "mps")
                    self.assertTrue(torch.equal(actual.cpu(), reference))

    def test_metal_matches_exact_cpu_for_negative_and_positive_sums(self):
        generator = torch.Generator().manual_seed(122)
        for width in (1, 7, 256, 1001):
            signs = torch.randint(-1, 2, (9, width), dtype=torch.int8, generator=generator)
            states = torch.randint(0, 256, signs.shape, dtype=torch.uint8, generator=generator)
            activity = torch.randint(-127, 128, (4, width), dtype=torch.int8, generator=generator)
            packed = pack_ternary_weight(signs)
            expected = packed_forward_i8(activity, packed, states, width, 9)
            actual = packed_forward_i8(activity.to("mps"), packed.to("mps"), states.to("mps"), width, 9).cpu()
            self.assertTrue(torch.equal(actual, expected), width)
            gradients = torch.randn(4, 9, generator=generator)
            expected_gradient = packed_input_gradient_f32(gradients, packed, states, width, 9)
            actual_gradient = packed_input_gradient_f32(gradients.to("mps"), packed.to("mps"), states.to("mps"), width, 9).cpu()
            torch.testing.assert_close(actual_gradient, expected_gradient, rtol=1e-5, atol=2e-5)

    def test_metal_accumulates_beyond_int32_without_float_rounding(self):
        width = 1_100_000
        signs = torch.full((1, (width + 3) // 4), 0xaa, dtype=torch.uint8, device="mps")
        states = torch.full((1, width), 15, dtype=torch.uint8, device="mps")
        activity = torch.full((1, width), 127, dtype=torch.int8, device="mps")
        for enabled in (True, False):
            with acceleration_scope(enabled), self.subTest(acceleration=enabled):
                actual = packed_forward_i8(activity, signs, states, width, 1).cpu().item()
                self.assertEqual(actual, width * 127 * 16)
                self.assertGreater(actual, 2**31)


if __name__ == "__main__":
    unittest.main()
