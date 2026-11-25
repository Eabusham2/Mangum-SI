"""Actual private Q/K row views; no decoder or brain construction."""
import unittest
from unittest.mock import patch

import torch

from omni_core import standard_metal_rotary as fused
from omni_core.metal_compile_mode import install_owned_metal_compile_recorder, witnessed_safe_metal_compile
from omni_core.model import RotaryEmbedding


@unittest.skipUnless(torch.backends.mps.is_available() and fused._qualified_host(),
                     "requires the measured M1/Metal operator")
class StandardMetalRotaryTests(unittest.TestCase):
    @torch.no_grad()
    def test_paired_views_match_literal_at_cached_and_large_positions(self):
        if not install_owned_metal_compile_recorder():
            self.skipTest("requires owned stock Metal compilation")
        fused._library()
        if not witnessed_safe_metal_compile():
            self.skipTest("requires known Safe compiler mode")
        rng = torch.Generator().manual_seed(40)
        for heads, width, sequence, offset in ((4, 64, 1, 7), (12, 56, 32, 256),
                                               (32, 128, 128, 2**24 + 4)):
            with self.subTest(heads=heads, width=width, sequence=sequence, offset=offset):
                raw = torch.randn((1, sequence, 3 * heads * width), generator=rng)
                edges = torch.tensor([0x80000000, 1, 0x20000000, 0x7F800000, 0xFF800000,
                    0x7F80ABCD, 0x7FC01234, 0], dtype=torch.int64).to(torch.int32).view(torch.float32)
                raw[0, 0, :len(edges)] = edges
                raw[0, 0, heads * width:heads * width + len(edges)] = edges.flip(0)
                q, k, v = [x.view(1, sequence, heads, width).transpose(1, 2)
                           for x in raw.to("mps").chunk(3, dim=-1)]
                untouched = v.cpu().contiguous().view(torch.int32).clone()
                owner = RotaryEmbedding(width, 2**25).eval()
                with patch.object(fused, "maybe_rotate_pair", return_value=None):
                    expected = owner(q, k, position_offset=offset)
                with patch.object(fused, "_library", wraps=fused._library) as launch:
                    outputs = owner(q, k, position_offset=offset)
                launch.assert_called_once_with()
                for actual, wanted in zip(outputs, expected):
                    self.assertEqual(actual.stride(), wanted.stride())
                    self.assertTrue(torch.equal(actual.cpu().view(torch.int32), wanted.cpu().view(torch.int32)))
                self.assertTrue(torch.equal(v.cpu().contiguous().view(torch.int32), untouched))

    @torch.no_grad()
    def test_non_qkv_layout_never_forces_native_dispatch(self):
        owner = RotaryEmbedding(64, 64).eval()
        q, k = torch.ones((1, 4, 32, 64), device="mps"), torch.zeros((1, 4, 32, 64), device="mps")
        with patch.object(fused, "_library", side_effect=AssertionError("unexpected borrowed dispatch")):
            a, b = owner(q, k)
        self.assertEqual(a.shape, q.shape)
        self.assertTrue(torch.equal(b.cpu(), k.cpu()))
