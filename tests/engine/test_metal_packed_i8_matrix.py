"""Exact packed-i8 primitive tests only; no model/brain construction or load."""
import importlib
import hashlib
import sys
import types
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "owned_integer_matrix_fixture"
package = types.ModuleType(PACKAGE); package.__path__ = [str(ROOT / "engine/omni_core")]
sys.modules[PACKAGE] = package
MATRIX = importlib.import_module(PACKAGE + ".metal_packed_i8_matrix")


def pack(values, bits):
    rows, width = values.shape
    stride = (width * bits + 7) // 8
    data = bytearray(rows * stride)
    for row, source in enumerate(values.tolist()):
        for column, value in enumerate(source):
            offset, shift = divmod(column * bits, 8)
            data[row * stride + offset] |= (value << shift) & 255
            if shift + bits > 8: data[row * stride + offset + 1] |= value >> (8 - shift)
    return torch.tensor(list(data), dtype=torch.uint8).reshape(rows, stride)


def fixture(codec, rows, width, *, seed=17):
    rng = torch.Generator().manual_seed(seed)
    signs = torch.randint(0, 4, (rows, width), generator=rng)
    largest = 16 if codec == "standard16" else 32
    codes = torch.randint(0, largest, (rows, width), generator=rng)
    weights = (signs - 1) * (codes + 1)
    strengths = (codes + torch.arange(rows).remainder(16).unsqueeze(1) * 16).to(torch.uint8) if codec == "standard16" else pack(codes, 5)
    return pack(signs, 2), strengths, weights


class MatrixIntegerProofCases(unittest.TestCase):
    def test_missing_optional_allocator_capacity_api_keeps_ordinary_path(self):
        with patch.object(torch.mps, "recommended_max_memory", None, create=True):
            self.assertFalse(MATRIX._safe_to_calibrate())

    def test_all_raw_products_and_any_chunk_partial_fit_exact_fp32_integer_range(self):
        # Covers canonical strengths plus validation-skipped sign3/strength31.
        largest_product = max(abs(value * sign * strength)
            for value in range(-128, 128) for sign in (-1, 0, 1, 2) for strength in range(1, 33))
        self.assertEqual(largest_product, 8192)
        self.assertLessEqual(largest_product * 1024, 1 << 23)
        self.assertLess(largest_product * 1024, 1 << 24)
        source = (ROOT / "engine/omni_core/kernels/packed_i8_matrix.metal").read_text()
        self.assertIn("OMNI_INTEGER_CHUNK = 1024", source)
        self.assertIn("simdgroup_float8x8", source)
        self.assertNotIn("simdgroup_half", source)
        self.assertIn("omni_add_signed(totals[item]", source)
        self.assertEqual(hashlib.sha256(source.encode()).hexdigest(), MATRIX.MATRIX_SHADER_SHA256)

    def test_shared_tile_limits_pipeline_width_and_package_data_are_explicit(self):
        self.assertEqual(MATRIX.MATRIX_SHARED_BYTES, {8: (8 * 64 + 64 * 8 + 64) * 4,
            32: (32 * 64 + 64 * 8 + 256) * 4})
        small = types.SimpleNamespace(thread_execution_width=32, max_threads_per_threadgroup=1024,
            static_thread_group_memory_length=4352)
        large = types.SimpleNamespace(thread_execution_width=32, max_threads_per_threadgroup=1024,
            static_thread_group_memory_length=11264)
        with patch.object(MATRIX, "matrix_library", return_value=types.SimpleNamespace(omni_packed_i8_matrix=small,
                omni_packed_i8_matrix32=large)), patch.object(MATRIX, "_threadgroup_memory_limit", return_value=8192):
            self.assertIs(MATRIX._kernel(8), small)
            self.assertIsNone(MATRIX._kernel(32))
            small.thread_execution_width = 64
            self.assertIsNone(MATRIX._kernel(8))
        self.assertIn('engine/omni_core/kernels:omni_core/kernels', (ROOT / 'scripts/build-engine-posix.sh').read_text())
        self.assertIn("engine\\omni_core\\kernels');omni_core/kernels", (ROOT / 'scripts/build-engine.ps1').read_text())

    def test_aba_variant_selection_has_excluded_warmup_and_keeps_ordinary_output(self):
        now, calls, checks = [0], [], []
        def ordinary(): calls.append("ordinary"); now[0] += 100
        def alternative(): calls.append("matrix"); now[0] += 40
        def verify(is_ordinary):
            checks.append("ordinary" if is_ordinary else "matrix")
            if not is_ordinary:
                now[0] += 500  # Proof effort must not count as matrix kernel time.
            return True
        preferred, ready = MATRIX._calibrate_variant(ordinary, alternative, lambda: True, lambda: True,
            clock=lambda: now[0], synchronize=lambda: None, budget_ns=10000, verify_output=verify)
        self.assertTrue(preferred); self.assertTrue(ready)
        self.assertEqual(calls, ["ordinary", "matrix", "ordinary", "matrix", "ordinary", "ordinary", "matrix", "ordinary"])
        self.assertEqual(checks, calls)

    def test_mismatched_or_incomplete_output_proof_restores_ordinary_without_a_verdict(self):
        for bad_leg, failure in (("warm", False), ("timed", False), ("timed", None), ("timed", 1)):
            with self.subTest(bad_leg=bad_leg, failure=failure):
                now, calls, checks, output = [0], [], [], [None]
                bad_matrix_call = 1 if bad_leg == "warm" else 2
                def ordinary():
                    calls.append("ordinary"); now[0] += 100
                    output[0] = b"ordinary"
                def alternative():
                    calls.append("matrix"); now[0] += 40
                    output[0] = b"changed" if calls.count("matrix") == bad_matrix_call else b"ordinary"
                def verify(is_ordinary):
                    checks.append("ordinary" if is_ordinary else "matrix")
                    return True if output[0] == b"ordinary" else failure
                result = MATRIX._calibrate_variant(ordinary, alternative, lambda: True, lambda: True,
                    clock=lambda: now[0], synchronize=lambda: None, budget_ns=10000, verify_output=verify)
                self.assertEqual(result, (None, True))
                self.assertEqual(output[0], b"ordinary")
                expected_checks = ["ordinary", "matrix"] * bad_matrix_call
                self.assertEqual(checks, expected_checks)
                self.assertEqual(calls, expected_checks + ["ordinary"])

    def test_proof_uses_total_deadline_even_when_its_cost_is_excluded_from_kernel_time(self):
        now, checks, output = [0], [], [None]
        def ordinary(): output[0] = "ordinary"; now[0] += 100
        def alternative(): output[0] = "matrix"; now[0] += 40
        def verify(is_ordinary):
            checks.append(is_ordinary)
            if not is_ordinary:
                now[0] += 100
            return True
        result = MATRIX._calibrate_variant(ordinary, alternative, lambda: True, lambda: True,
            clock=lambda: now[0], synchronize=lambda: None, budget_ns=200, verify_output=verify)
        self.assertEqual(result, (None, True))
        self.assertEqual(checks, [True, False])
        self.assertEqual(output[0], "ordinary")

    def test_small_gain_drift_expired_budget_pressure_and_mutation_keep_ordinary(self):
        for scenario in ("small", "drift", "budget", "pressure", "mutation"):
            now, calls, version = [0], [], [0]
            def ordinary():
                calls.append("ordinary")
                now[0] += (140 if scenario == "drift" and len(calls) % 2 else 100)
            def alternative():
                calls.append("matrix"); now[0] += 98 if scenario == "small" else 60
                if scenario == "mutation": version[0] += 1
            preferred, ready = MATRIX._calibrate_variant(ordinary, alternative, lambda: version[0] == 0,
                lambda: scenario != "pressure", clock=lambda: now[0], synchronize=lambda: None,
                budget_ns=150 if scenario == "budget" else 10000)
            self.assertIs(preferred, False if scenario in ("small", "drift") else None, scenario)
            if ready: self.assertEqual(calls[-1], "ordinary", scenario)
            self.assertLessEqual(len(calls), 8)

    def test_budget_expiring_inside_the_final_ordinary_leg_cannot_choose_or_cache_a_winner(self):
        now, calls = [0], []
        def ordinary(): calls.append("ordinary"); now[0] += 100
        def alternative(): calls.append("matrix"); now[0] += 40
        preferred, ready = MATRIX._calibrate_variant(ordinary, alternative, lambda: True, lambda: True,
            clock=lambda: now[0], synchronize=lambda: None, budget_ns=600)
        self.assertEqual(now, [620])
        self.assertEqual(calls[-1], "ordinary")
        self.assertTrue(ready)
        self.assertIsNone(preferred)

    def test_original_and_unexpected_matrix_failures_are_not_hidden(self):
        for failure in ("ordinary", "matrix"):
            def ordinary():
                if failure == "ordinary": raise RuntimeError("original failure")
            def alternative(): raise RuntimeError("matrix failure")
            with self.assertRaisesRegex(RuntimeError, "original failure" if failure == "ordinary" else "matrix failure"):
                MATRIX._calibrate_variant(ordinary, alternative, lambda: True, lambda: True,
                    synchronize=lambda: None, budget_ns=1000000000)

    def test_missing_unsupported_and_tampered_shader_have_distinct_behavior(self):
        fake_torch = types.SimpleNamespace(backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: True)),
            mps=types.SimpleNamespace(compile_shader=lambda _source: self.fail("tampered/missing source must not compile")))
        MATRIX.matrix_library.cache_clear()
        try:
            with patch.object(MATRIX, "torch", fake_torch), patch.object(MATRIX.Path, "read_text", side_effect=FileNotFoundError):
                self.assertIsNone(MATRIX.matrix_library())
            MATRIX.matrix_library.cache_clear()
            with patch.object(MATRIX, "torch", fake_torch), patch.object(MATRIX.Path, "read_text", return_value="changed shader"):
                with self.assertRaisesRegex(RuntimeError, "integrity"):
                    MATRIX.matrix_library()
            MATRIX.matrix_library.cache_clear()
            fake_torch.mps.compile_shader = lambda _source: (_ for _ in ()).throw(SyntaxError("simdgroup is only supported on Apple family GPUs"))
            with patch.object(MATRIX, "torch", fake_torch):
                self.assertIsNone(MATRIX.matrix_library())
        finally: MATRIX.matrix_library.cache_clear()


@unittest.skipUnless(torch.backends.mps.is_available() and callable(getattr(torch.mps, "compile_shader", None)),
    "actual Metal SIMD-group matrix runtime required")
class MetalIntegerMatrixCases(unittest.TestCase):
    def run_matrix(self, activity, signs, strengths, *, codec, block_samples=None):
        samples, width = activity.shape; rows = signs.shape[0]
        out = torch.empty((samples, rows), dtype=torch.int64, device="mps")
        MATRIX.dispatch_matrix_i8(out, activity.to("mps"), signs.to("mps"), None if strengths is None else strengths.to("mps"),
            width, rows, codec=codec, block_samples=block_samples)
        return out.cpu()

    def test_every_signed_byte_times_every_raw_sign_and_strength(self):
        activity = torch.arange(-128, 128, dtype=torch.int16).to(torch.int8).reshape(256, 1)
        for codec, count in (("standard16", 16), ("ultra26", 32)):
            signs = torch.arange(4).repeat_interleave(count).reshape(-1, 1)
            gains = torch.arange(count).repeat(4).reshape(-1, 1)
            strengths = gains.to(torch.uint8) if codec == "standard16" else pack(gains, 5)
            expected = activity.to(torch.int64) @ ((signs - 1) * (gains + 1)).T
            for block_samples in (8, 32):
                actual = self.run_matrix(activity, pack(signs, 2), strengths, codec=codec, block_samples=block_samples)
                self.assertTrue(torch.equal(actual, expected), (codec, block_samples))

    def test_random_raw_contacts_ragged_tiles_and_chunk_boundaries(self):
        for codec in ("standard16", "ultra26"):
            for samples, rows, width in ((1, 1, 1), (8, 8, 7), (9, 17, 63), (17, 9, 65),
                                         (9, 9, 1023), (8, 17, 1024), (33, 9, 1025), (9, 17, 2049), (33, 9, 4097)):
                with self.subTest(codec=codec, samples=samples, rows=rows, width=width):
                    signs, strengths, weights = fixture(codec, rows, width)
                    rng = torch.Generator().manual_seed(width)
                    activity = torch.randint(-128, 128, (samples, width), dtype=torch.int8, generator=rng)
                    self.assertTrue(torch.equal(self.run_matrix(activity, signs, strengths, codec=codec), activity.to(torch.int64) @ weights.T))

    def test_unweighted_standard_and_zero_width_or_empty_output(self):
        activity = torch.tensor([[127, -128, -1, 0, 1, 2, 3, 4, 5]] * 9, dtype=torch.int8)
        codes = torch.arange(17 * 9).remainder(4).reshape(17, 9)
        self.assertTrue(torch.equal(self.run_matrix(activity, pack(codes, 2), None, codec="standard16"),
            activity.to(torch.int64) @ (codes - 1).T))
        for samples, rows, width in ((8, 9, 0), (0, 9, 8), (8, 0, 8)):
            signs, strengths, _weights = fixture("standard16", rows, width)
            self.assertTrue(torch.equal(self.run_matrix(torch.empty((samples, width), dtype=torch.int8), signs, strengths,
                codec="standard16"), torch.zeros((samples, rows), dtype=torch.int64)))

    def test_actual_unsigned_carry_and_negative_borrow_across_many_fp32_chunks(self):
        # Fixed constant streams avoid any expanded dense weight matrix even in
        # this test. Values exceed both signed32 and unsigned32 result ranges.
        for codec, width, coefficient in (("standard16", 1100001, 32), ("ultra26", 600001, 64)):
            samples, rows = 8, 8
            activity = torch.tensor([127, -128] * 4, dtype=torch.int8, device="mps").unsqueeze(1).expand(samples, width).contiguous()
            signs = torch.full((rows, (width + 3) // 4), 255, dtype=torch.uint8, device="mps")
            strengths = torch.full((rows, width if codec == "standard16" else (width * 5 + 7) // 8),
                15 if codec == "standard16" else 255, dtype=torch.uint8, device="mps")
            output = torch.empty((samples, rows), dtype=torch.int64, device="mps")
            MATRIX.dispatch_matrix_i8(output, activity, signs, strengths, width, rows, codec=codec)
            expected = torch.tensor([127, -128] * 4, dtype=torch.int64).unsqueeze(1).expand(samples, rows) * (coefficient * width)
            self.assertTrue(torch.equal(output.cpu(), expected), codec)

    def test_invalid_geometries_and_output_alias_are_rejected_before_dispatch(self):
        activity = torch.ones((8, 64), dtype=torch.int8, device="mps")
        signs = torch.zeros((8, 16), dtype=torch.uint8, device="mps")
        output = torch.empty((8, 8), dtype=torch.int64, device="mps")
        with self.assertRaises(ValueError): MATRIX.dispatch_matrix_i8(output, activity.float(), signs, None, 64, 8)
        with self.assertRaises(ValueError): MATRIX.dispatch_matrix_i8(output, activity, signs, None, 64, 8, codec="ultra26")
        alias = output.view(torch.int8).reshape(8, 64)
        with self.assertRaisesRegex(ValueError, "alias"):
            MATRIX.dispatch_matrix_i8(output, alias, signs, None, 64, 8)

    def test_real_standard_entry_consumes_shape_preference_without_changing_raw_math(self):
        native = importlib.import_module(PACKAGE + ".packed_native_kernel")
        offload = importlib.import_module(PACKAGE + ".offload")
        hooks = importlib.import_module(PACKAGE + ".packed_collective_hooks")
        history = importlib.import_module(PACKAGE + ".generation_history")
        pager_module = importlib.import_module(PACKAGE + ".native_core_paging")
        ledger_module = importlib.import_module(PACKAGE + ".shared_resource_ledger")
        directory = Path(self.enterContext(TemporaryDirectory()))
        ledger = ledger_module.SharedResourceLedger(directory / "quota.sqlite")
        policy = offload.ResourcePolicy(directory, shared_ledger=ledger,
            shared_resource_owner_id="standard-matrix-proof", shared_storage_pool_bytes=8 << 20, execution_device="mps")
        status = policy.status(fresh_memory_sample=True)
        if not status["ramAdmissionVerified"] or status["memoryPressure"]:
            self.skipTest("Measured RAM admission is unavailable for the tiny Metal proof")
        pager = pager_module.NativeCorePager(directory / "pages", resource_policy=policy)
        self.addCleanup(pager.close)
        owner = types.SimpleNamespace(_native_core_pager=pager)

        signs, strengths, weights = fixture("standard16", 64, 64)
        activity = torch.arange(32 * 64).remainder(256).sub(128).to(torch.int8).reshape(32, 64)
        activity, signs, strengths = activity.to("mps"), signs.to("mps"), strengths.to("mps")
        expected = activity.cpu().to(torch.int64) @ weights.T
        versions = [value._version for value in (activity, signs, strengths)]
        calibrate, dispatch_matrix = MATRIX._calibrate_variant, MATRIX.dispatch_matrix_i8
        outcomes, corrupt = [], [True]
        def qualify(ordinary, alternative, unchanged, allowed, *, budget_ns, verify_output):
            # Force reproducible preference timing, keeping real kernels, sync,
            # byte comparison and the actual owner's SQLite/RAM reservation.
            now = [0]
            def timed_ordinary(): ordinary(); now[0] += 100
            def timed_alternative(): alternative(); now[0] += 40
            result = calibrate(timed_ordinary, timed_alternative, unchanged, allowed,
                budget_ns=budget_ns, clock=lambda: now[0], verify_output=verify_output)
            outcomes.append(result)
            return result
        def matrix(output, *args, **kwargs):
            dispatch_matrix(output, *args, **kwargs)
            if corrupt[0]:
                output[-1, -1].fill_(1_000_000)  # Only the last, normally unsampled value changes.
        def check_forward():
            actual = native.packed_forward_i8(activity, signs, strengths, 64, 64, validate_reserved=False)
            self.assertTrue(torch.equal(actual.cpu(), expected))

        with patch.object(MATRIX, "_PREFERENCES", MATRIX.OrderedDict()), \
                patch.object(MATRIX, "_CALIBRATION_BUDGET_NS", 10_000_000_000), \
                patch.object(MATRIX, "_safe_to_calibrate", return_value=True), \
                patch.object(MATRIX, "_calibrate_variant", side_effect=qualify) as trial, \
                patch.object(MATRIX, "dispatch_matrix_i8", side_effect=matrix) as dispatch:
            with patch.object(MATRIX, "_kernel", side_effect=AssertionError("unowned calibration must not open the optional kernel")):
                check_forward()
            trial.assert_not_called()
            dispatch.assert_not_called()
            self.assertFalse(MATRIX._PREFERENCES)

            refusal = offload.NeuralStateResourcePause("proof allocation refused", {"memoryPressure": True})
            with hooks.packed_row_owner(owner), patch.object(policy, "reserve_ram", side_effect=refusal) as reserve:
                check_forward()
                reserve.assert_called_once()
                trial.assert_not_called()
                dispatch.assert_not_called()
                self.assertFalse(MATRIX._PREFERENCES)

            with hooks.packed_row_owner(owner), patch.object(policy, "reserve_ram", wraps=policy.reserve_ram) as reserve:
                check_forward()  # Real mismatched output; carry back the ordinary kernel's result.
                self.assertEqual(outcomes, [(None, True)])
                self.assertEqual(dispatch.call_count, 1)
                self.assertFalse(MATRIX._PREFERENCES)
                history.retry_generation_history_cleanup()
                self.assertEqual(ledger.status()["ramEscrowBytes"], 0)

                corrupt[0] = False
                check_forward()
                self.assertEqual(outcomes, [(None, True), (True, True)])
                self.assertEqual(dispatch.call_count, 4)
                self.assertEqual(reserve.call_count, 2)
                self.assertTrue(all(2 * expected.numel() * expected.element_size() <= call.args[0] <= 256 * 1024
                    for call in reserve.call_args_list))
                history.retry_generation_history_cleanup()
                self.assertEqual(ledger.status()["ramEscrowBytes"], 0)

                check_forward()  # Warm preference: no new proof or RCC reservation.
                self.assertEqual(dispatch.call_count, 5)
                self.assertEqual(reserve.call_count, 2)
                self.assertEqual(trial.call_count, 2)
            self.assertEqual(len(MATRIX._PREFERENCES), 1)
            self.assertTrue(all(not isinstance(value, torch.Tensor) for key in MATRIX._PREFERENCES for value in key))
        self.assertEqual([value._version for value in (activity, signs, strengths)], versions)

    def test_real_standard_compares_both_tile_sizes_and_keeps_small_supported_tile(self):
        native = importlib.import_module(PACKAGE + ".packed_native_kernel")
        hooks = importlib.import_module(PACKAGE + ".packed_collective_hooks")
        offload = importlib.import_module(PACKAGE + ".offload")
        history = importlib.import_module(PACKAGE + ".generation_history")
        if any(MATRIX._kernel(block) is None for block in (8, 32)):
            self.skipTest("both actual Metal tiles are required by this selection proof")
        directory = Path(self.enterContext(TemporaryDirectory()))
        policy = offload.ResourcePolicy(directory, shared_resource_owner_id="standard-tile-choice",
            shared_storage_pool_bytes=0, execution_device="mps")
        status = policy.status(fresh_memory_sample=True)
        if not status["ramAdmissionVerified"] or status["memoryPressure"]:
            self.skipTest("actual RAM admission is unavailable for the tile readback")
        owner = types.SimpleNamespace(_native_core_pager=types.SimpleNamespace(shared_resource_policy=policy))
        signs, strengths, weights = fixture("standard16", 32, 256)
        activity = torch.arange(32 * 256).remainder(256).sub(128).to(torch.int8).reshape(32, 256)
        expected = activity.to(torch.int64) @ weights.T
        activity, signs, strengths = activity.to("mps"), signs.to("mps"), strengths.to("mps")
        native_trial, native_kernel = MATRIX._calibrate_variants, MATRIX._kernel
        dispatch = MATRIX.dispatch_matrix_i8

        def clocked(ordinary, candidates, *args, **kwargs):
            now = [0]
            def timed(run, ticks):
                def execute():
                    run()
                    now[0] += ticks
                return execute
            return native_trial(timed(ordinary, 100), tuple((block, timed(run, 40 if block == 8 else 65))
                for block, run in candidates), *args, **dict(kwargs, clock=lambda: now[0]))

        for large_supported in (True, False):
            with self.subTest(large_supported=large_supported), hooks.packed_row_owner(owner), \
                    patch.object(MATRIX, "_PREFERENCES", MATRIX.OrderedDict()), \
                    patch.object(MATRIX, "_safe_to_calibrate", return_value=True), \
                    patch.object(MATRIX, "_CALIBRATION_BUDGET_NS", 5_000_000_000), \
                    patch.object(MATRIX, "_kernel", side_effect=lambda block: native_kernel(block)
                        if block == 8 or large_supported else None), \
                    patch.object(MATRIX, "_calibrate_variants", side_effect=clocked), \
                    patch.object(MATRIX, "dispatch_matrix_i8", wraps=dispatch) as kernels:
                def forward():
                    return native.packed_forward_i8(activity, signs, strengths, 256, 32, validate_reserved=False).cpu()
                self.assertTrue(torch.equal(forward(), expected))
                preferred, _expires = next(iter(MATRIX._PREFERENCES.values()))
                self.assertEqual(preferred, 8)
                self.assertEqual({call.kwargs["block_samples"] for call in kernels.call_args_list},
                    {8, 32} if large_supported else {8})
                kernels.reset_mock()
                self.assertTrue(torch.equal(forward(), expected))
                kernels.assert_called_once()
                self.assertEqual(kernels.call_args.kwargs["block_samples"], 8)
            history.retry_generation_history_cleanup()

    def test_unversioned_inference_activity_keeps_working_without_calibration_capture(self):
        native = importlib.import_module(PACKAGE + ".packed_native_kernel")
        with torch.inference_mode():
            activity = torch.ones((8, 64), dtype=torch.int8, device="mps")
            signs = torch.full((8, 16), 170, dtype=torch.uint8, device="mps")
            with patch.object(MATRIX, "_PREFERENCES", MATRIX.OrderedDict()), patch.object(MATRIX, "_safe_to_calibrate", return_value=True):
                actual = native.packed_forward_i8(activity, signs, None, 64, 8, validate_reserved=False)
                self.assertTrue(torch.equal(actual.cpu(), torch.full((8, 8), 64, dtype=torch.int64)))
                self.assertEqual(len(MATRIX._PREFERENCES), 0)


if __name__ == "__main__": unittest.main()
