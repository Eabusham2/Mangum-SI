"""Real packed Metal primitive differentials; no brain/model constructor."""
from __future__ import annotations

from pathlib import Path
import random
import unittest
import warnings

import torch


ROOT = Path(__file__).resolve().parents[2] / "engine/omni_core/kernels"


def pack(values, bits):
    result = bytearray((len(values) * bits + 7) // 8)
    for index, value in enumerate(values):
        bit = index * bits
        shifted = value << (bit % 8)
        result[bit // 8] |= shifted & 255
        if bit % 8 + bits > 8:
            result[bit // 8 + 1] |= shifted >> 8
    return list(result)


def reference_source(source, ultra):
    """Restore the previous scalar-per-lane loop as an independent GPU oracle."""
    start = source.index("    const uint pack =")
    if not ultra:
        start = source.rfind("    // Decode a sign byte", 0, start)
    end = source.index("    partial[lane] =", start)
    weight = ("ultra26_weight(signs, strengths, row, column, width)" if ultra else
        "packed_weight(signs, states, row, column, width, has_state)")
    loop = """    for (uint column = lane; column < width;) {
        const int product = int(activity[sample * width + column]) * WEIGHT;
        const uint previous = low;
        low += uint(product);
        high += product < 0 ? 0xffffffffu : 0u;
        high += uint(low < previous);
        if (width - column <= 128) break;
        column += 128;
    }
""".replace("WEIGHT", weight)
    return source[:start] + loop + source[end:]


@unittest.skipUnless(torch.backends.mps.is_available() and hasattr(torch.mps, "compile_shader"),
    "real Metal shader compiler is unavailable")
class LosslessMetalCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.libraries = {}
        for ultra, name in ((False, "weighted_ternary"), (True, "ultra_weighted_ternary")):
            source = (ROOT / (name + ".metal")).read_text()
            cls.libraries[ultra] = (torch.mps.compile_shader(reference_source(source, ultra)),
                torch.mps.compile_shader(source))

    def compare(self, ultra, width, *, samples=2, rows=3, overflow=False, no_states=False):
        rng = random.Random(width + int(ultra))
        signs = [[rng.randrange(3) for _ in range(width)] for _ in range(rows)]
        gains = [[rng.randrange(26 if ultra else 16) for _ in range(width)] for _ in range(rows)]
        incoming = [[rng.randrange(-128, 128) for _ in range(width)] for _ in range(samples)]
        if overflow:
            signs = [[2] * width]
            gains = [[25 if ultra else 15] * width]
            incoming = [[127] * width]
        activity = torch.tensor(incoming, dtype=torch.int8, device="mps")
        packed = torch.tensor([pack(row, 2) for row in signs], dtype=torch.uint8, device="mps")
        states = (torch.tensor([pack(row, 5) for row in gains], dtype=torch.uint8, device="mps") if ultra else
            torch.tensor(gains, dtype=torch.uint8, device="mps"))
        shape = torch.tensor([width, rows, samples if ultra else int(not no_states)], dtype=torch.int32, device="mps")
        outputs = [torch.empty((samples, rows), dtype=torch.int64, device="mps") for _ in range(2)]
        name = "ultra26_forward_i8" if ultra else "packed_forward_i8"
        for library, output in zip(self.libraries[ultra], outputs):
            getattr(library, name)(output, activity, packed, states, shape,
                threads=samples * rows * 128, group_size=128)
        self.assertTrue(torch.equal(*outputs), (ultra, width))
        if overflow:
            expected = width * 127 * (26 if ultra else 16)
            self.assertGreater(expected, 2**31)
            self.assertEqual(outputs[1].cpu().item(), expected)
        else:
            expected = [[sum(incoming[b][c] * (signs[r][c] - 1) *
                (1 if no_states else gains[r][c] + 1) for c in range(width)) for r in range(rows)]
                for b in range(samples)]
            self.assertEqual(outputs[1].cpu().tolist(), expected)

    def test_standard_shape_factory_preserves_a_no_mode_mps_dispatch_refusal(self):
        from omni_core import packed_native_kernel as native
        activity = torch.zeros((1, 64), dtype=torch.int8, device="mps")
        signs = torch.full((1, 16), 0x55, dtype=torch.uint8, device="mps")
        factory = torch.tensor
        exception = InterruptedError("original Standard MPS shape factory")
        calls = []

        def refuse(*_args, **_kwargs):
            calls.append(True)
            raise exception

        library = torch.library.Library("aten", "IMPL", "MPS")
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="Warning only once for all operators.*", category=UserWarning)
                library.impl("lift_fresh", refuse)
            self.assertIs(torch.tensor, factory)
            self.assertEqual(torch._C._len_torch_dispatch_stack(), 0)
            with self.assertRaises(InterruptedError) as caught:
                native.packed_forward_i8(activity, signs, None, 64, 1, validate_reserved=False)
            self.assertIs(caught.exception, exception)
            self.assertEqual(calls, [True])
        finally:
            library._destroy()

    def test_standard_group_thresholds_padding_signed_values_and_no_strengths(self):
        for width in (1, 127, 128, 511, 512, 513, 1023, 1024, 1025, 1026, 1027, 4097):
            for no_states in (False, True):
                with self.subTest(width=width, no_states=no_states):
                    self.compare(False, width, no_states=no_states)

    def test_ultra_group_thresholds_strength_bit_offsets_and_tails(self):
        for width in (1, 127, 128, 511, 512, 513, 514, 515, 516, 517, 519, 1024, 4097):
            with self.subTest(width=width):
                self.compare(True, width)

    def test_both_grouped_kernels_accumulate_beyond_signed_int32(self):
        for ultra in (False, True):
            with self.subTest(ultra=ultra):
                self.compare(ultra, 1_100_000, samples=1, rows=1, overflow=True)


if __name__ == "__main__":
    unittest.main()
