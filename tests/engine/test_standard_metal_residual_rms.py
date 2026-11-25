"""One real Standard packed gain, no decoder/brain construction or weights import."""
from types import SimpleNamespace
import unittest

import torch

from omni_core import standard_metal_residual_rms as fusion
from omni_core.metal_compile_mode import install_owned_metal_compile_recorder, witnessed_safe_metal_compile
from omni_core.model import DecoderBlock, RMSNorm


class StandardResidualRmsTests(unittest.TestCase):
    @unittest.skipUnless(torch.backends.mps.is_available() and fusion._qualified_host(),
                         "requires the measured M1/Metal operator")
    def test_real_packed_gain_and_residual_keep_their_bits(self):
        if not install_owned_metal_compile_recorder():
            self.skipTest("requires owned stock Metal compilation")
        fusion._library()
        if not witnessed_safe_metal_compile():
            self.skipTest("requires known Safe compiler mode")
        with torch.no_grad():
            rng = torch.Generator().manual_seed(573)
            a, b = [torch.randn((1, 128, 4096), generator=rng) for _ in range(2)]
            # Retain the device's precise pow and separately rounded tail
            # even at signed zero, normal/subnormal and nonfinite boundaries.
            a[0, 0, :8] = torch.tensor([0x80000000, 1, 0x20000000, 0x7F800000,
                0xFF800000, 0x7F80ABCD, 0x7FC01234, 0], dtype=torch.int64).to(torch.int32).view(torch.float32)
            b[0, 0, :8] = 0
            a, b = a.to("mps"), b.to("mps")
            norm = RMSNorm(4096).eval()
            norm.scale_delta.fill_ternary_(-1)
            norm.to("mps")
            owner = SimpleNamespace(feed_forward_norm=norm)
            residual = a + b
            expected = norm(residual)
            self.assertIsNotNone(fusion.maybe_residual_rms(norm, a, b))
            actual = DecoderBlock._attention_epilogue(owner, a, b)
            for got, want in zip(actual, (residual, expected)):
                self.assertTrue(torch.equal(got.cpu().view(torch.int32), want.cpu().view(torch.int32)))
            self.assertIsNone(fusion.maybe_residual_rms(norm, a[:, :1], b[:, :1]))
            # The ordinary hook is never bypassed; no replay of the gain.
            visible = []
            with norm.register_forward_hook(lambda *_args: visible.append(True)):
                self.assertIsNone(fusion.maybe_residual_rms(norm, a, b))
                DecoderBlock._attention_epilogue(owner, a, b)
            self.assertEqual(visible, [True])

    def test_cpu_keeps_original_residual_norm(self):
        norm = RMSNorm(12).eval()
        owner = SimpleNamespace(feed_forward_norm=norm)
        a, b = torch.arange(12).float()[None], torch.ones((1, 12))
        with torch.no_grad():
            self.assertIsNone(fusion.maybe_residual_rms(norm, a, b))
            merged, normalized = DecoderBlock._attention_epilogue(owner, a, b)
            self.assertTrue(torch.equal(merged, a + b))
            self.assertTrue(torch.equal(normalized, norm(a + b)))
