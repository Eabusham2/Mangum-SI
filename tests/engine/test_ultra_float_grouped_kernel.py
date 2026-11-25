"""Original-Metal bitwise oracle for Ultra floating rate decode optimization.

Only scalar packed projection primitives are executed. No brain/model
construction, source-data training, provider or saved-instance changes.
"""
import hashlib
import importlib
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "engine/omni_core/kernels/ultra_weighted_ternary.metal"
PACKAGE = "owned_ultra_float_grouped_fixture"
package = types.ModuleType(PACKAGE); package.__path__ = [str(ROOT / "engine/omni_core")]
sys.modules[PACKAGE] = package
MODE = importlib.import_module(PACKAGE + ".metal_compile_mode")
MODE.install_owned_metal_compile_recorder(torch)
FLOAT = importlib.import_module(PACKAGE + ".ultra_float_projection_kernel")
from test_metal_packed_i8_matrix import pack


def _controlled_clock(calibrate, budgets):
    """Exercise the real parity gate, not hardware performance thresholds."""
    budgets = iter(budgets)

    def compare(ordinary, alternative, unchanged, allowed, **kwargs):
        elapsed = [0]

        def timed(call, ticks):
            def run():
                call()
                elapsed[0] += ticks
            return run

        return calibrate(timed(ordinary, 100), timed(alternative, 40), unchanged, allowed,
            **dict(kwargs, clock=lambda: elapsed[0], budget_ns=next(budgets)))

    return compare


class SourceOrderCases(unittest.TestCase):
    def test_original_metal_float_oracle_is_retained_unchanged(self):
        source = SOURCE.read_text()
        original = source[source.index("kernel void ultra26_forward_f32("):source.index("kernel void ultra26_input_gradient_f32(")]
        self.assertEqual(hashlib.sha256(original.encode()).hexdigest(), "4fb32b28e6c1c26f09ffc5f405e7f8de87b6ccc7e13b8ae4cda99db66d729ae6")
        grouped = source[source.index("kernel void ultra26_forward_f32_grouped("):]
        self.assertIn("float sum = 0;", grouped)
        self.assertIn("for (uint column = 0; column < width; ++column)", grouped)
        self.assertIn("sum += activity[sample * width + column] * float(coefficient);", grouped)
        self.assertNotIn("simdgroup_", grouped)
        self.assertNotIn("fma(", grouped)
        self.assertNotIn("half(", grouped)

    def test_unknown_math_mode_returns_before_reading_tensor_or_library_metadata(self):
        class Unknown:
            def __getattribute__(self, name): raise AssertionError("unknown context must not inspect operands")
        with patch.object(FLOAT, "witnessed_safe_metal_compile", return_value=False):
            self.assertFalse(FLOAT.maybe_grouped_float_forward(Unknown(), Unknown(), Unknown(), Unknown(), Unknown(),
                columns=256, rows=32, samples=128, library=Unknown(), library_source_sha="a" * 64, grouped_source_known=True))

    def test_real_production_entry_uses_grouped_forward_without_changing_adjoint_or_epilogue(self):
        source = (ROOT / "engine/omni_core/ultra_device_projection.py").read_text()
        self.assertIn("if not transpose and device.type == \"mps\"", source)
        self.assertIn("grouped = maybe_grouped_float_forward(result, incoming, signs, strengths, shape,", source)
        self.assertIn("if not grouped:", source)
        self.assertIn('"ultra26_input_gradient_f32" if transpose else "ultra26_forward_f32"', source)
        self.assertIn("library.ultra_device_repeat_f32(result, incoming, endpoints", source)
        self.assertIn("_store(allocator, library, output, result", source)


@unittest.skipUnless(torch.backends.mps.is_available() and callable(getattr(torch.mps, "compile_shader", None)),
    "actual Metal compiler/runtime required")
class StrictMetalFloatCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.library = torch.mps.compile_shader(SOURCE.read_text())

    def paired(self, activity, codes, strength_codes):
        samples, width = activity.shape; rows = codes.shape[0]
        signs, gains = pack(codes, 2).to("mps"), pack(strength_codes, 5).to("mps")
        incoming = activity.to("mps")
        shape = torch.tensor([width, rows, samples], dtype=torch.int32, device="mps")
        old = torch.empty((samples, rows), dtype=torch.float32, device="mps")
        new = torch.empty_like(old)
        self.library.ultra26_forward_f32(old, incoming, signs, gains, shape, threads=old.numel())
        self.library.ultra26_forward_f32_grouped(new, incoming, signs, gains, shape, threads=new.numel())
        return old.cpu(), new.cpu()

    def assert_bits(self, old, new):
        self.assertTrue(torch.equal(old.view(torch.int32), new.view(torch.int32)),
            "grouped decode changed original Metal float bits")

    def calibration_admission(self):
        folder = tempfile.TemporaryDirectory(prefix="owned-ultra-float-parity-")
        self.addCleanup(folder.cleanup)
        path = Path(folder.name).resolve()
        offload = importlib.import_module(PACKAGE + ".offload")
        ledger_type = importlib.import_module(PACKAGE + ".shared_resource_ledger").SharedResourceLedger
        history = importlib.import_module(PACKAGE + ".generation_history")
        ledger = ledger_type(path / "quota.sqlite")
        policy = offload.ResourcePolicy(path, execution_device="mps", shared_ledger=ledger,
            shared_resource_owner_id="ultra-float-parity", shared_storage_pool_bytes=0)
        reading = policy.status(fresh_memory_sample=True)
        if not reading["ramAdmissionVerified"] or reading["memoryPressure"]:
            self.skipTest("actual RAM headroom is unavailable for the tiny readback proof")
        leases = []

        def reserve(byte_count, purpose):
            lease = policy.reserve_ram(byte_count, purpose)
            leases.append((lease, byte_count))
            return lease

        def assert_released():
            history.retry_generation_history_cleanup()
            with ledger._transaction() as db:
                for lease, _byte_count in leases:
                    self.assertIsNone(db.execute("SELECT token FROM leases WHERE token=?", (lease._lease.token,)).fetchone())

        return reserve, leases, assert_released

    def test_all_raw_codes_and_strengths_at_every_byte_position(self):
        width, rows = 259, 128
        row = torch.arange(rows).unsqueeze(1); column = torch.arange(width).unsqueeze(0)
        signs = ((row // 32) + column).remainder(4)
        gains = (row + column * 17).remainder(32)
        activity = torch.eye(width, dtype=torch.float32)
        old, new = self.paired(activity, signs, gains)
        self.assert_bits(old, new)
        self.assertTrue(torch.equal(new, ((signs - 1) * (gains + 1)).T.float()))

    def test_cancellation_signed_zero_subnormals_and_mixed_exponents_at_prefix_boundaries(self):
        values = torch.tensor([0x00000000, -2147483648, 0x00000001, -2147483647, 0x007fffff,
            -2139095041, 0x00800000, -2139095040, 0x3f800000, -1082130432, 0x4b800000,
            -880803840, 0x7e000001, -33554431], dtype=torch.int32).view(torch.float32)
        for width in (1, 2, 3, 4, 5, 7, 8, 9, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 259):
            rows = 33
            column = torch.arange(width)
            activity = torch.stack([values[(column + sample) % len(values)] for sample in range(8)])
            signs = (torch.arange(rows).unsqueeze(1) + column).remainder(4)
            gains = (torch.arange(rows).unsqueeze(1) * 13 + column * 17).remainder(32)
            old, new = self.paired(activity, signs, gains)
            self.assert_bits(old, new)

    def test_random_finite_rate_patterns_at_real_production_tile_shapes(self):
        rng = torch.Generator().manual_seed(39)
        for samples, rows, width in ((1, 1, 1), (8, 32, 256), (128, 32, 256), (129, 35, 259), (32, 64, 1024)):
            mantissa = torch.randint(-(1 << 23), 1 << 23, (samples, width), generator=rng).float() / (1 << 23)
            exponents = torch.randint(-100, 100, (samples, width), generator=rng)
            activity = torch.ldexp(mantissa, exponents)
            signs = torch.randint(0, 3, (rows, width), generator=rng)
            gains = torch.randint(0, 26, (rows, width), generator=rng)
            old, new = self.paired(activity, signs, gains)
            self.assert_bits(old, new)

    def test_actual_safe_shader_preference_consumption_matches_original_bits(self):
        if not MODE.witnessed_safe_metal_compile(torch): self.skipTest("only witnessed Safe compiler can use optimization")
        samples, rows, columns = 128, 32, 256
        rng = torch.Generator().manual_seed(71)
        activity = torch.randn((samples, columns), generator=rng).to("mps")
        codes = torch.randint(0, 3, (rows, columns), generator=rng)
        gains = torch.randint(0, 26, (rows, columns), generator=rng)
        signs, strengths = pack(codes, 2).to("mps"), pack(gains, 5).to("mps")
        shape = torch.tensor([columns, rows, samples], dtype=torch.int32, device="mps")
        ordinary = torch.empty((samples, rows), device="mps")
        self.library.ultra26_forward_f32(ordinary, activity, signs, strengths, shape, threads=ordinary.numel())
        output = torch.empty_like(ordinary)
        reserve, leases, assert_released = self.calibration_admission()
        args = dict(columns=columns, rows=rows, samples=samples, library=self.library,
            library_source_sha=hashlib.sha256(SOURCE.read_text().encode()).hexdigest(), grouped_source_known=True,
            reserve_calibration_ram=reserve)
        # First complete timing loop lands past its deadline and stays
        # undecided. The second loop passes with actual bitwise readback.
        qualified = _controlled_clock(FLOAT._calibrate_variant, (600, 10000))
        with patch.object(FLOAT, "_PREFERENCES", FLOAT.OrderedDict()), patch.object(FLOAT, "_safe_to_calibrate", return_value=True), \
                patch.object(FLOAT, "_BUDGET_NS", 5_000_000_000), \
                patch.object(FLOAT, "_calibrate_variant", side_effect=qualified) as calibration:
            self.assertTrue(FLOAT.maybe_grouped_float_forward(output, activity, signs, strengths, shape, **args))
            self.assertEqual(calibration.call_count, 1)
            self.assert_bits(ordinary.cpu(), output.cpu())
            self.assertFalse(FLOAT._PREFERENCES)
            self.assertTrue(FLOAT.maybe_grouped_float_forward(output, activity, signs, strengths, shape, **args))
            self.assertEqual(calibration.call_count, 2)
            self.assert_bits(ordinary.cpu(), output.cpu())
            self.assertTrue(FLOAT.maybe_grouped_float_forward(output, activity, signs, strengths, shape, **args))
            self.assertEqual(calibration.call_count, 2)
            self.assert_bits(ordinary.cpu(), output.cpu())
            self.assertEqual(len(FLOAT._PREFERENCES), 1)
            self.assertIs(next(iter(FLOAT._PREFERENCES.values()))[0], True)
        self.assertEqual(len(leases), 2)  # No host admission at the warmed call.
        self.assertTrue(all(amount >= output.nbytes * 2 for _lease, amount in leases))
        assert_released()

    def test_faster_grouped_result_with_one_negative_zero_bit_is_not_a_winner(self):
        if not MODE.witnessed_safe_metal_compile(torch): self.skipTest("only witnessed Safe compiler can use optimization")
        samples, rows, columns = 8, 16, 16
        activity = torch.ones((samples, columns), device="mps")
        signs = torch.full((rows, (columns + 3) // 4), 0x55, dtype=torch.uint8, device="mps")
        strengths = torch.zeros((rows, (columns * 5 + 7) // 8), dtype=torch.uint8, device="mps")
        shape = torch.tensor([columns, rows, samples], dtype=torch.int32, device="mps")
        output = torch.empty((samples, rows), dtype=torch.float32, device="mps")
        raw_writer = torch.mps.compile_shader("""
            #include <metal_stdlib>
            using namespace metal;
            kernel void flip_zero_sign(device uint* values [[buffer(0)]], uint i [[thread_position_in_grid]]) {
                if (i == 0u) values[0] ^= 0x80000000u;
            }
        """)
        written = []

        def corrupt_one_bit(result, *args, **kwargs):
            self.library.ultra26_forward_f32_grouped(result, *args, **kwargs)
            version = result._version
            # Raw native dispatch leaves the Tensor metadata/version alone;
            # a Torch in-place op would reject at the source fence first.
            raw_writer.flip_zero_sign(result, threads=1)
            self.assertEqual(result._version, version)
            written.append(result)

        library = types.SimpleNamespace(ultra26_forward_f32=self.library.ultra26_forward_f32,
            ultra26_forward_f32_grouped=corrupt_one_bit)
        reserve, leases, assert_released = self.calibration_admission()
        args = dict(columns=columns, rows=rows, samples=samples, library=library,
            library_source_sha=hashlib.sha256(SOURCE.read_text().encode()).hexdigest(), grouped_source_known=True,
            reserve_calibration_ram=reserve)
        reference = torch.zeros((samples, rows), dtype=torch.float32)
        with patch.object(FLOAT, "_PREFERENCES", FLOAT.OrderedDict()), patch.object(FLOAT, "_safe_to_calibrate", return_value=True), \
                patch.object(FLOAT, "_BUDGET_NS", 5_000_000_000), \
                patch.object(FLOAT, "_calibrate_variant", side_effect=_controlled_clock(FLOAT._calibrate_variant, (10000,))):
            self.assertTrue(FLOAT.maybe_grouped_float_forward(output, activity, signs, strengths, shape, **args))
            self.assert_bits(reference, output.cpu())  # Restore the ordinary +0, not a float-equal -0.
            self.assertFalse(FLOAT._PREFERENCES)
        self.assertTrue(written and all(result is output for result in written))
        self.assertEqual(len(leases), 1)
        assert_released()

    def test_unknown_shader_source_and_unversioned_activity_keep_ordinary(self):
        if not MODE.witnessed_safe_metal_compile(torch): self.skipTest("witnessed Safe mode unavailable")
        samples, rows, columns = 8, 32, 256
        with torch.inference_mode():
            activity = torch.ones((samples, columns), device="mps")
            output = torch.empty((samples, rows), device="mps")
            signs = torch.zeros((rows, columns // 4), dtype=torch.uint8, device="mps")
            gains = torch.zeros((rows, columns * 5 // 8), dtype=torch.uint8, device="mps")
            shape = torch.tensor([columns, rows, samples], dtype=torch.int32, device="mps")
            args = dict(columns=columns, rows=rows, samples=samples, library=self.library,
                library_source_sha="a" * 64, grouped_source_known=False)
            self.assertFalse(FLOAT.maybe_grouped_float_forward(output, activity, signs, gains, shape, **args))
            with patch.object(FLOAT, "_safe_to_calibrate", return_value=True):
                self.assertFalse(FLOAT.maybe_grouped_float_forward(output, activity, signs, gains, shape, **{**args, "grouped_source_known": True}))


if __name__ == "__main__": unittest.main()
