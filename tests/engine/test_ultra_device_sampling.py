"""Tiny real MPS logits/RNG; no decoder/brain/model constructor or training."""
from __future__ import annotations

import importlib
import hashlib
import json
import gc
import struct
import sys
from contextlib import ExitStack
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from . import test_ultra_device_resources as fixture

A = importlib.import_module(fixture.PACKAGE + ".ultra_device_activity")
S = importlib.import_module(fixture.PACKAGE + ".ultra_device_sampling")
N = importlib.import_module(fixture.PACKAGE + ".native_token_sampling")
UTF8 = importlib.import_module(fixture.PACKAGE + ".utf8_text_boundary")
from . import test_ultra_native_device as native_fixture


@unittest.skipUnless(torch.backends.mps.is_available(), "actual MPS is unavailable")
class DeviceSamplingCases(unittest.TestCase):
    setUp = fixture.DeviceStorageCases.setUp
    cleanup = fixture.DeviceStorageCases.cleanup
    main_grant = fixture.DeviceStorageCases.main_grant

    def gpu(self, values):
        return self.controller.from_cpu(values, device="mps", purpose="tiny actual token logits")

    def test_private_rng_replays_exact_state_without_changing_cpu_or_mps_process_rng(self):
        self.main_grant(); cpu_before, mps_before = torch.get_rng_state().clone(), torch.mps.get_rng_state().clone()
        with A.UltraDeviceActivity(self.controller):
            generator = S.UltraDeviceGenerator(self.controller, 719)
            try:
                before = generator.get_state()
                first = generator.rand((2, 7))
                generator.set_state(before)
                second = generator.rand((2, 7))
                self.assertTrue(torch.equal(first, second)); self.assertTrue(self.controller.owns_storage(first))
                self.assertEqual(generator.initial_seed(), 719)
                self.assertEqual(generator.rng_home.type, "cpu")
                self.assertFalse(torch.equal(generator.get_state(), before))
            finally: generator.close()
        self.assertTrue(torch.equal(torch.get_rng_state(), cpu_before)); self.assertTrue(torch.equal(torch.mps.get_rng_state(), mps_before))

    def test_actual_gpu_categorical_and_token_metrics_use_no_cpu_logits_executor(self):
        self.main_grant()
        values = self.gpu(torch.tensor([[0., 1., 2., 3.], [4., 1., -2., -3.]]))
        with A.UltraDeviceActivity(self.controller):
            generator = S.UltraDeviceGenerator(self.controller, 123)
            original_softmax = S.F.softmax
            def gpu_softmax(value, *args, **kwargs):
                self.assertEqual(value.device.type, "mps"); return original_softmax(value, *args, **kwargs)
            try:
                before = generator.get_state()
                with patch.object(S.F, "softmax", gpu_softmax), patch.object(torch, "multinomial", side_effect=AssertionError("legacy CPU categorical executor")):
                    token, likelihood, entropy = N.sample_native_token(values, generator, temperature=.8, top_k=2, noise=.1,
                        text_boundaries=None, remaining_tokens=2)
                self.assertEqual(tuple(token.shape), (2, 1)); self.assertEqual(token.device.type, "mps")
                self.assertTrue(self.controller.owns_storage(token)); self.assertLessEqual(likelihood, 0); self.assertGreaterEqual(entropy, 0)
                generator.set_state(before)
                repeated = N.sample_native_token(values, generator, temperature=.8, top_k=2, noise=.1,
                    text_boundaries=None, remaining_tokens=2)
                self.assertTrue(torch.equal(token, repeated[0])); self.assertEqual((likelihood, entropy), repeated[1:])
            finally: generator.close()

    def test_utf8_masks_structure_and_incomplete_scalar_without_losing_natural_eos(self):
        self.main_grant()
        with A.UltraDeviceActivity(self.controller):
            generator = S.UltraDeviceGenerator(self.controller, 41)
            boundary = UTF8.Utf8TextBoundary()
            try:
                logits = self.gpu(torch.zeros(1, 259))
                logits[0, 0] = 100.; logits[0, 1] = 100.; logits[0, 2] = 99.
                token, _, _ = N.sample_native_token(logits, generator, temperature=1., top_k=1, noise=0,
                    text_boundaries=[boundary], remaining_tokens=1)
                self.assertEqual(token.item(), 2)
                boundary.accept(3 + 0xC2)
                logits.zero_(); logits[0, 2] = 100.; logits[0, 3 + 0xA2] = 99.
                token, _, _ = N.sample_native_token(logits, generator, temperature=1., top_k=1, noise=0,
                    text_boundaries=[boundary], remaining_tokens=1)
                self.assertEqual(token.item(), 3 + 0xA2)
            finally: generator.close()

    def test_quota_failure_and_reentrant_seed_attempt_leave_exact_rng_state_unchanged(self):
        self.main_grant()
        with A.UltraDeviceActivity(self.controller):
            generator = S.UltraDeviceGenerator(self.controller, 51)
            try:
                before = generator.get_state()
                original = self.policy.reserve_ram
                def reserve(size, purpose):
                    if purpose == "Ultra bounded private CPU random-number transfer window": generator.manual_seed(99)
                    return original(size, purpose)
                with patch.object(self.policy, "reserve_ram", reserve), self.assertRaisesRegex(RuntimeError, "reenter"):
                    generator.rand((2, 3))
                self.assertTrue(torch.equal(generator.get_state(), before))
                original_upload, count = self.controller.from_cpu, [0]
                def late_failure(value, **kwargs):
                    count[0] += 1
                    if count[0] == 2: raise RuntimeError("second bounded random upload refused")
                    return original_upload(value, **kwargs)
                with patch.object(self.controller, "from_cpu", late_failure), self.assertRaisesRegex(RuntimeError, "upload refused"):
                    generator.rand((S._CHUNK + 1,))
                self.assertTrue(torch.equal(generator.get_state(), before))
            finally: generator.close()

    def test_ordinary_cpu_sampling_calls_original_generator_and_multinomial(self):
        logits = torch.tensor([[.1, .2, .3]])
        generator = torch.Generator().manual_seed(99)
        original, seen = torch.multinomial, []
        def multinomial(values, *args, **kwargs):
            seen.append((values.device.type, kwargs["generator"])); return original(values, *args, **kwargs)
        with patch.object(torch, "multinomial", multinomial):
            N.sample_native_token(logits, generator, temperature=1., top_k=0, noise=0, text_boundaries=None, remaining_tokens=1)
        self.assertEqual(seen, [("cpu", generator)])

    def test_mid_chunk_random_cancellation_rolls_back_private_state_without_leaking_owner(self):
        self.main_grant(); calls = [0]
        def cancelled(): calls[0] += 1; return calls[0] >= 3
        with A.UltraDeviceActivity(self.controller):
            generator = S.UltraDeviceGenerator(self.controller, 19, cancelled=cancelled)
            before = generator.get_state()
            try:
                with self.assertRaisesRegex(RuntimeError, "stopped before committing RNG"):
                    generator.rand((S._CHUNK + 1,))
                self.assertEqual(calls[0], 3); self.assertTrue(torch.equal(generator.get_state(), before))
            finally: generator.close()

    def test_mid_draw_stop_survives_original_transfer_retirement_failure(self):
        self.main_grant()
        cancelled_type = importlib.import_module(fixture.PACKAGE + ".working_attention_paging").WorkingAttentionCancelled
        reserve, release = self.policy.reserve_ram, self.ledger.release
        purpose = "Ultra bounded private CPU random-number transfer window"
        with A.UltraDeviceActivity(self.controller):
            for lost in (False, True):
                with self.subTest(lost_acknowledgement=lost):
                    calls, retained, releases, original = [0], [], [], []
                    failure = OSError("draw transfer lease acknowledgement refused")

                    def cancelled():
                        calls[0] += 1
                        return calls[0] == 3

                    def admission(size, label):
                        lease = reserve(size, label)
                        if label == purpose: retained.append(lease)
                        return lease

                    def retirement(token):
                        if not retained or token != retained[0]._lease.token: return release(token)
                        releases.append(token)
                        if len(releases) > 1 or lost: release(token)
                        if len(releases) == 1: raise failure

                    generator = S.UltraDeviceGenerator(self.controller, 11, cancelled=cancelled)
                    before, check = generator.get_state(), generator._check_cancelled

                    def remember_stop():
                        try: check()
                        except cancelled_type as stop: original.append(stop); raise

                    try:
                        with (patch.object(self.policy, "reserve_ram", admission),
                              patch.object(self.ledger, "release", retirement),
                              patch.object(generator, "_check_cancelled", remember_stop)):
                            with self.assertRaises(cancelled_type) as caught:
                                generator.rand((S._CHUNK + 1,))
                            self.assertEqual(calls[0], 3)  # first real MPS chunk, no second chunk
                            self.assertEqual(len(original), 1)
                            self.assertIs(caught.exception, original[0])
                            self.assertIs(original[0].cleanup_error, failure)
                            self.assertIs(original[0].retirement_owner, generator)
                            self.assertTrue(torch.equal(generator.get_state(), before))
                            self.assertEqual(len(retained), 1)
                            self.assertIs(generator._pending, retained[0])
                            token = retained[0]._lease.token
                            self.assertEqual(releases, [token])
                            with self.ledger._transaction() as db:
                                row = db.execute("SELECT bytes,state FROM leases WHERE token=?", (token,)).fetchone()
                                self.assertEqual(row, None if lost else (32768 + S._CHUNK * 16, "pending"))
                            generator.retry_cleanup()
                            self.assertEqual(releases, [token, token])
                            with self.ledger._transaction() as db:
                                self.assertIsNone(db.execute("SELECT token FROM leases WHERE token=?", (token,)).fetchone())
                    finally:
                        generator.close()
                        failure.__traceback__ = None
                        failure.__context__ = None
                        for stop in original: stop.__traceback__ = None

    def test_utf8_stop_keeps_foreign_owner_and_original_pending_metadata(self):
        self.main_grant()
        reserve, release = self.policy.reserve_ram, self.ledger.release
        tracked, attempts = [], []
        stop = InterruptedError("original boundary Stop")
        foreign_owner, foreign_cleanup = object(), OSError("another owner's cleanup")
        stop.retirement_owner, stop.cleanup_error = foreign_owner, foreign_cleanup
        refused = OSError("UTF-8 metadata release acknowledgement refused")

        def admit(size, label):
            lease = reserve(size, label)
            if label == "Ultra bounded UTF8 boundary token-ID metadata": tracked.append(lease)
            return lease

        def retire(token):
            if tracked and token == tracked[0]._lease.token:
                attempts.append(token)
                if len(attempts) == 1: raise refused
            return release(token)

        with A.UltraDeviceActivity(self.controller):
            logits = self.gpu(torch.zeros(1, 261))
            generator = S.UltraDeviceGenerator(self.controller, 213)
            boundary = UTF8.Utf8TextBoundary()
            initial = generator.get_state()
            try:
                with (patch.object(self.policy, "reserve_ram", side_effect=admit),
                      patch.object(self.ledger, "release", side_effect=retire),
                      patch.object(boundary, "allowed_token_ids", side_effect=stop)):
                    with self.assertRaises(InterruptedError) as caught:
                        S.sample_ultra_token(logits, generator, temperature=1.0, top_k=4, noise=0.0,
                            text_boundaries=[boundary], remaining_tokens=16)
                    self.assertIs(caught.exception, stop)
                    self.assertIs(stop.retirement_owner, foreign_owner)
                    self.assertIs(stop.cleanup_error, foreign_cleanup)
                    self.assertIs(stop.sampler_transfer_retirement_owner, generator)
                    self.assertIs(stop.sampler_transfer_cleanup_error, refused)
                    self.assertIs(generator._pending, tracked[0])
                    self.assertTrue(torch.equal(generator.get_state(), initial))
                    token = tracked[0]._lease.token
                    self.assertEqual(attempts, [token])
                    generator.retry_cleanup()
                    self.assertEqual(attempts, [token, token])
                    with self.ledger._transaction() as db:
                        self.assertIsNone(db.execute("SELECT token FROM leases WHERE token=?", (token,)).fetchone())
            finally:
                generator.close()
                stop.__traceback__ = refused.__traceback__ = None

    def test_stop_at_original_rng_snapshot_leaves_sampler_retryable_without_drawing(self):
        self.main_grant()
        cancel_checks = []
        with A.UltraDeviceActivity(self.controller):
            generator = S.UltraDeviceGenerator(self.controller, 71, cancelled=lambda: cancel_checks.append(True))
            before = generator.get_state()
            code = type(generator).operation.__wrapped__.__code__
            previous = sys.getprofile()
            try:
                for event_kind in ("c_call", "c_return"):
                    with self.subTest(event_kind=event_kind):
                        stop = InterruptedError("original Stop at native generator snapshot")
                        def profile(frame, event, method):
                            if (frame.f_code is code and event == event_kind
                                    and getattr(method, "__self__", None) is generator._raw
                                    and method.__name__ == "get_state"):
                                raise stop
                        try:
                            sys.setprofile(profile)
                            with self.assertRaises(InterruptedError) as caught:
                                generator.rand((3,))
                        finally: sys.setprofile(previous)
                        self.assertIs(caught.exception, stop)
                        self.assertFalse(generator._busy)
                        self.assertEqual(cancel_checks, [])
                        self.assertTrue(torch.equal(generator.get_state(), before))
                reference = torch.Generator(device="cpu")
                reference.set_state(before)
                expected = torch.rand((3,), generator=reference)
                actual = generator.rand((3,))
                self.assertTrue(self.controller.owns_storage(actual))
                self.assertTrue(torch.equal(actual.cpu(), expected))
                self.assertTrue(torch.equal(generator.get_state(), reference.get_state()))
            finally:
                # Let a deliberately wedged stock fixture close on failure.
                generator._busy = False
                generator.close()


@unittest.skipUnless(torch.backends.mps.is_available(), "actual MPS is unavailable")
class MetricCommandCases(unittest.TestCase):
    setUp = fixture.DeviceStorageCases.setUp
    cleanup = fixture.DeviceStorageCases.cleanup
    main_grant = fixture.DeviceStorageCases.main_grant
    gpu = DeviceSamplingCases.gpu

    def start(self):
        if not S._metric_runtime() or not S._observer.initialize_at_worker_startup():
            self.skipTest("exact M1 metric bundle runtime unavailable")
        self.main_grant()

    @torch.no_grad()
    def test_owned_noisy_masked_top40_reuses_one_score_admission_with_exact_rng(self):
        self.start()
        logits = self.gpu((torch.arange(261, dtype=torch.float32) * .31).sin().reshape(1, -1))
        cpu_rng, mps_rng = torch.get_rng_state(), torch.mps.get_rng_state()
        options = dict(temperature=.85, top_k=40, noise=.03,
            text_boundaries=[UTF8.Utf8TextBoundary()], remaining_tokens=4)
        stage, admissions = S._bounded_sampler_stage, []

        def watch(*args, **kwargs):
            result = stage(*args, **kwargs)
            if args[-1] == "noisy score intermediates":
                admissions.append((args[2], result is not None))
            return result

        with A.UltraDeviceActivity(self.controller):
            generator = S.UltraDeviceGenerator(self.controller, 158)
            try:
                for lead in (None, 0xE0):
                    boundary = UTF8.Utf8TextBoundary()
                    if lead is not None: boundary.accept(lead + 3)
                    options["text_boundaries"] = [boundary]
                    initial = generator.get_state()
                    with patch.object(S, "_bounded_noisy_scores", return_value=None):
                        reference, expected_lp, expected_entropy = S.sample_ultra_token(logits, generator, **options)
                    expected_rng = generator.get_state()
                    generator.set_state(initial)
                    gc.collect()
                    with patch.object(S, "_bounded_sampler_stage", watch):
                        token, lp, entropy = S.sample_ultra_token(logits, generator, **options)
                    self.assertTrue(torch.equal(token, reference))
                    self.assertTrue(self.controller.owns_storage(token))
                    self.assertEqual(struct.pack("<dd", lp, entropy), struct.pack("<dd", expected_lp, expected_entropy))
                    self.assertTrue(torch.equal(generator.get_state(), expected_rng))
                    del token, reference
            finally:
                generator.close()
        self.assertEqual(admissions, [((1044, 1044, 1044), True)] * 2)
        self.assertTrue(torch.equal(torch.get_rng_state(), cpu_rng))
        self.assertTrue(torch.equal(torch.mps.get_rng_state(), mps_rng))
        del logits
        self.controller.retry_cleanup()
        self.assertFalse(self.controller._leases)

    @torch.no_grad()
    def test_owned_noisy_sampler_retains_original_observed_addition_stop(self):
        self.start()
        logits = self.gpu(torch.ones(1, 261))
        stop = InterruptedError("original noisy MPS addition Stop")
        observed = []

        class StopAtAdd(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                if func is torch.ops.aten.add.Tensor and args[0] is logits:
                    observed.append(self_controller.owns_storage(args[1]))
                    raise stop
                return func(*args, **(kwargs or {}))

        self_controller = self.controller
        with A.UltraDeviceActivity(self.controller):
            generator = S.UltraDeviceGenerator(self.controller, 218)
            try:
                initial = generator.get_state()
                with StopAtAdd(), self.assertRaises(InterruptedError) as caught:
                    S.sample_ultra_token(logits, generator, temperature=.85, top_k=40, noise=.03,
                        text_boundaries=[UTF8.Utf8TextBoundary()], remaining_tokens=4)
                self.assertIs(caught.exception, stop)
                self.assertEqual(observed, [True])
                self.assertTrue(torch.equal(generator.get_state(), initial))
            finally:
                generator.close()

    @torch.no_grad()
    def test_owned_categorical_noisy_utf8_sample_matches_literal_metrics_and_rng(self):
        self.start()
        logits = self.gpu((torch.arange(261, dtype=torch.float32) * .31).sin().reshape(1, -1))
        cpu_rng, mps_rng = torch.get_rng_state(), torch.mps.get_rng_state()
        with A.UltraDeviceActivity(self.controller):
            generator = S.UltraDeviceGenerator(self.controller, 158)
            try:
                boundary = UTF8.Utf8TextBoundary(); boundary.accept(3 + 0xC2)
                options = dict(temperature=.85, top_k=40, noise=.03, text_boundaries=[boundary], remaining_tokens=4)
                initial = generator.get_state()
                with patch.object(S, "_categorical_operators_are_stock", return_value=False):
                    reference, expected_lp, expected_entropy = S.sample_ultra_token(logits, generator, **options)
                expected_rng = generator.get_state()
                generator.set_state(initial)
                stage, receipts = S._categorical_stage, []
                def watch(*args, **kwargs):
                    result = stage(*args, **kwargs); receipts.append((args[-1], result is not None)); return result
                gc.collect()
                with patch.object(S, "_categorical_stage", watch):
                    actual, lp, entropy = S.sample_ultra_token(logits, generator, **options)
                self.assertEqual(receipts, [("categorical finite intermediates", True),
                    ("categorical sign intermediates", True), ("categorical finite intermediates", True),
                    ("categorical sign intermediates", True), ("categorical normalization intermediates", True)])
                self.assertTrue(torch.equal(reference, actual)); self.assertTrue(self.controller.owns_storage(actual))
                self.assertEqual(struct.pack("<dd", lp, entropy), struct.pack("<dd", expected_lp, expected_entropy))
                self.assertTrue(torch.equal(generator.get_state(), expected_rng))
                del reference, actual
            finally:
                generator.close()
        self.assertTrue(torch.equal(torch.get_rng_state(), cpu_rng)); self.assertTrue(torch.equal(torch.mps.get_rng_state(), mps_rng))

    @torch.no_grad()
    def test_owned_categorical_original_invalid_first_errors_and_no_draws(self):
        self.start()
        with A.UltraDeviceActivity(self.controller):
            generator = S.UltraDeviceGenerator(self.controller, 982)
            try:
                initial = generator.get_state()
                highest = torch.finfo(torch.float32).max
                for payload, stage_count, reason in (([float("nan"), -1.], 1, "finite and nonnegative"),
                        ([-1., 1.], 2, "finite and nonnegative"), ([highest, highest], 3, "finite positive mass"),
                        ([-0., 0.], 4, "finite positive mass")):
                    with self.subTest(payload=payload):
                        probabilities = self.gpu(torch.tensor([payload + [0.] * 38], dtype=torch.float32))
                        with patch.object(S, "_categorical_operators_are_stock", return_value=False):
                            with self.assertRaisesRegex(ValueError, reason) as literal:
                                generator.categorical(probabilities)
                        stage, receipts = S._categorical_stage, []
                        def watch(*args, **kwargs):
                            result = stage(*args, **kwargs); receipts.append(result is not None); return result
                        gc.collect()
                        with patch.object(S, "_categorical_stage", watch), self.assertRaisesRegex(ValueError, reason) as owned:
                            generator.categorical(probabilities)
                        self.assertEqual(str(owned.exception), str(literal.exception))
                        self.assertEqual(receipts, [True] * stage_count)
                        self.assertTrue(torch.equal(generator.get_state(), initial))
                        del probabilities
            finally:
                generator.close()

    @torch.no_grad()
    def test_categorical_preserves_original_next_compare_stop_after_finite_read(self):
        self.start()
        probabilities = self.gpu(torch.ones(1, 40))
        stop = InterruptedError("original Stop at the first sign comparison")
        finite, stage, receipts = S._categorical_finite, S._categorical_stage, []
        def compare(_value, _lower):
            raise stop
        change = patch.object(torch.Tensor, "__lt__", compare)
        def after_finite(*args):
            result = finite(*args)
            self.assertTrue(result)
            change.start()
            return result
        def watch(*args, **kwargs):
            result = stage(*args, **kwargs); receipts.append(result is not None); return result
        with A.UltraDeviceActivity(self.controller):
            generator = S.UltraDeviceGenerator(self.controller, 20)
            initial = generator.get_state()
            try:
                gc.collect()
                with patch.object(S, "_categorical_finite", after_finite), patch.object(S, "_categorical_stage", watch):
                    with self.assertRaises(InterruptedError) as caught:
                        generator.categorical(probabilities)
                self.assertIs(caught.exception, stop)
                self.assertEqual(receipts, [True, False])
                self.assertTrue(torch.equal(generator.get_state(), initial))
            finally:
                change.stop(); generator.close()

    @torch.no_grad()
    def test_singleton_top1_keeps_ties_mask_metrics_rng_and_invalid_rollback(self):
        self.start()
        logits = self.gpu(torch.ones(1, 261))  # Real tied candidates under the original topk.
        invalid = self.gpu(torch.full((1, 261), torch.nan))
        options = dict(temperature=.8, top_k=1, noise=0.0,
            text_boundaries=[UTF8.Utf8TextBoundary()], remaining_tokens=4)
        with A.UltraDeviceActivity(self.controller):
            generator = S.UltraDeviceGenerator(self.controller, 59)
            try:
                initial = generator.get_state()
                with patch.object(S.UltraDeviceGenerator, "_categorical_top1", S.UltraDeviceGenerator._categorical):
                    expected, expected_lp, expected_entropy = S.sample_ultra_token(logits, generator, **options)
                final = generator.get_state()
                generator.set_state(initial)
                gc.collect()
                with patch.object(S.UltraDeviceGenerator, "_categorical", side_effect=AssertionError("general scan")):
                    actual, lp, entropy = S.sample_ultra_token(logits, generator, **options)
                self.assertTrue(torch.equal(actual, expected)); self.assertTrue(self.controller.owns_storage(actual))
                self.assertEqual(struct.pack("<dd", lp, entropy), struct.pack("<dd", expected_lp, expected_entropy))
                self.assertTrue(torch.equal(generator.get_state(), final)); self.assertFalse(torch.equal(final, initial))
                with self.assertRaisesRegex(ValueError, "finite and nonnegative"):
                    S.sample_ultra_token(invalid, generator, **options)
                self.assertTrue(torch.equal(generator.get_state(), final))
            finally:
                generator.close()

    @torch.no_grad()
    def test_owned_top1_and_full_token_bits_rng_and_metric_read_order(self):
        self.start()
        logits = self.gpu(torch.arange(261, dtype=torch.float32).sin().reshape(1, -1))
        cpu_rng, mps_rng = torch.get_rng_state(), torch.mps.get_rng_state()
        with A.UltraDeviceActivity(self.controller):
            generator = S.UltraDeviceGenerator(self.controller, 111)
            initial = generator.get_state()
            try:
                for top_k, masked in ((1, False), (0, False), (1, True), (0, True)):
                    options = dict(temperature=.8, top_k=top_k, noise=0.0,
                        text_boundaries=[UTF8.Utf8TextBoundary()] if masked else None, remaining_tokens=4)
                    generator.set_state(initial)
                    with patch.object(S, "_metric_runtime", return_value=False):
                        expected, lp, entropy = S.sample_ultra_token(logits, generator, **options)
                    final = generator.get_state()
                    generator.set_state(initial)
                    stage, calls = S._metric_stage, []

                    def watch(*args):
                        result = stage(*args)
                        calls.append((args[-1], result is not None))
                        return result

                    with patch.object(S, "_metric_stage", watch):
                        outputs, got_lp, got_entropy = S.sample_ultra_token(logits, generator, **options)
                    self.assertEqual(calls, [("sampling likelihood intermediates", True), ("sampling entropy intermediates", True)])
                    self.assertTrue(torch.equal(outputs, expected))
                    self.assertTrue(torch.equal(generator.get_state(), final))
                    self.assertEqual(struct.pack("<dd", got_lp, got_entropy), struct.pack("<dd", lp, entropy))
                    del outputs, expected
            finally:
                generator.close()
        self.assertTrue(torch.equal(torch.get_rng_state(), cpu_rng))
        self.assertTrue(torch.equal(torch.mps.get_rng_state(), mps_rng))

    @torch.no_grad()
    def test_first_scalar_stop_and_late_observer_keep_the_original_entropy_boundary(self):
        self.start()
        probs, selected = self.gpu(torch.full((1, 261), 1 / 261)), self.gpu(torch.full((1, 1), 1 / 261))
        with A.UltraDeviceActivity(self.controller):
            expected = N.sampling_metrics(probs, selected)
            old_profile, item, stage = sys.getprofile(), torch.Tensor.item, S._metric_stage
            caller = S._owned_metric_readouts.__code__
            for stop in (None, InterruptedError("original first scalar Stop")):
                reads, stages = [], []

                def first_read(value):
                    if sys._getframe(1).f_code is not caller:
                        return item(value)  # The TorchFunctionMode delegates the same call.
                    reads.append(True)
                    if len(reads) == 1 and stop is not None:
                        raise stop
                    result = item(value)
                    if len(reads) == 1:
                        sys.setprofile(lambda *_: None)
                    return result

                def watch(*args):
                    result = stage(*args)
                    stages.append((args[-1], result is not None))
                    return result

                try:
                    with patch.object(torch.Tensor, "item", first_read), patch.object(S, "_metric_stage", watch):
                        if stop is None:
                            actual = S._owned_metric_readouts(probs, selected, N.sampling_metrics)
                            self.assertEqual(struct.pack("<dd", *actual), struct.pack("<dd", *expected))
                        else:
                            with self.assertRaises(InterruptedError) as caught:
                                S._owned_metric_readouts(probs, selected, N.sampling_metrics)
                            self.assertIs(caught.exception, stop)
                finally:
                    sys.setprofile(old_profile)
                self.assertEqual(stages, [("sampling likelihood intermediates", True)])
                self.assertEqual(len(reads), 2 if stop is None else 1)
                if stop is not None:
                    stop.__traceback__ = None

    @torch.no_grad()
    def test_stock_policy_observer_and_known_prework_capacity_pause(self):
        self.start()
        probs = self.gpu(torch.ones(1, 1))
        with A.UltraDeviceActivity(self.controller) as activity:
            original = self.policy.reserve_ram
            with patch.object(self.policy, "reserve_ram", wraps=original) as reserve:
                self.assertFalse(S._metric_quiet(activity))
                with patch.object(S, "_metric_stage", side_effect=AssertionError("observer lost native ops")):
                    self.assertEqual(S._owned_metric_readouts(probs, probs, N.sampling_metrics), (0.0, -0.0))
                self.assertTrue(reserve.called)
            refusal = S.NeuralStateResourcePause("controlled optional window capacity", {"memoryPressure": True})
            with patch.object(self.controller, "_allocate_outputs", side_effect=refusal):
                self.assertIsNone(S._metric_stage(activity, probs, (4,), (lambda _: self.fail("admission did not finish"),),
                    "tiny metric capacity control"))

    @torch.no_grad()
    def test_mid_metric_stop_keeps_original_partial_device_custody(self):
        self.start()
        source = self.gpu(torch.ones(1, 1))
        stop = InterruptedError("original Stop after one real metric intermediate")

        def request_stop(_value):
            raise stop

        with A.UltraDeviceActivity(self.controller) as activity:
            prior = set(self.controller._leases)
            with self.assertRaises(InterruptedError) as caught:
                S._metric_stage(activity, source, (4, 4), (lambda value: value.clamp_min(1e-45), request_stop),
                    "tiny metric Stop custody control")
            self.assertIs(caught.exception, stop)
            self.assertIs(stop.device_reservation_retirement_owner, self.controller)
            self.assertIs(stop.cleanup_error.operation_error, stop)
            own = set(self.controller._leases) - prior
            self.assertEqual(len(own), 1)
            token, = own
            self.assertEqual(len(self.controller._leases[token].weaks), 1)
            self.assertFalse(self.controller._busy)
            self.assertIsNone(activity._phase)
            cleanup = stop.cleanup_error
            for error in (stop, cleanup):
                error.__traceback__ = error.__context__ = error.__cause__ = None
            del cleanup, caught
            self.controller.retry_cleanup()
            self.assertNotIn(token, self.controller._leases)


@unittest.skipUnless(torch.backends.mps.is_available(), "actual MPS is unavailable")
class DecoderGenerationCases(unittest.TestCase):
    setUp = native_fixture.NativeDeviceCases.setUp
    cleanup = native_fixture.NativeDeviceCases.cleanup
    main_grant = native_fixture.NativeDeviceCases.main_grant
    host = native_fixture.NativeDeviceCases.host

    def source(self, host, *, vocab_size=259, with_experts=False):
        N, S = native_fixture.N, native_fixture.S
        root = torch.nn.Module()
        decoder = object.__new__(N.OmniDecoder); torch.nn.Module.__init__(decoder)
        decoder.config = SimpleNamespace(seed=41, hardware_tier="ultra-workstation", d_model=1, d_ff=2,
            n_layers=0, n_heads=1, vocab_size=vocab_size, max_seq_len=8, gradient_checkpointing=False)
        decoder.native_core_pager = None
        decoder.embedding = N.PackedAdaptiveTernaryEmbedding(vocab_size, 1)
        decoder.global_workspace = N.GlobalWorkspace(1, 8, iterations=1)
        decoder.workspace_strength = N.PackedAdaptiveTernaryScalar(.12, digits=2)
        decoder.memory_strength = N.PackedAdaptiveTernaryScalar(.15, digits=2)
        decoder.memory_projection = N.PackedAdaptiveBitLinear(1, 1)
        decoder.final_norm = N.RMSNorm(1)
        decoder.language_head = N.PackedAdaptiveBitLinear(1, vocab_size)
        decoder.action_policy = N.PackedAdaptiveBitLinear(1, 3)
        decoder.blocks, decoder.experts, decoder.expert_prototypes = (torch.nn.ModuleList() for _ in range(3))
        if with_experts:
            for level in (1, -1):
                expert = N.TernaryExpert(1, 2)
                route = N.PackedAdaptiveBitLinear(1, 1, scale=4.)
                host.backend.initialize_fresh_projection(route, level=level)
                host.backend.initialize_fresh_projection(expert.network.down, level=1)
                decoder.experts.append(expert)
                decoder.expert_prototypes.append(route)
        decoder._ultra_cortical_region = host.backend.construct_cortical_region(1)
        root.decoder = decoder
        root.memory_bridge = N.PackedAdaptiveBitLinear(16, 1)
        root.idea_adapter = torch.nn.Sequential(N.PackedAdaptiveBitLinear(1, 2), torch.nn.SiLU(), N.PackedAdaptiveBitLinear(2, 1))
        root.router = S.AssociativeSpikingRouter(1, 2)
        root.liquid = native_fixture.L.LiquidController(1)
        root.modalities = N.PackedAdaptiveBitLinear(1, 1)
        root.memory = native_fixture.NC.construct_native_substrate(native_fixture.V.NeuralSubstrate, (16,), {"seed": 41})
        return root

    def test_mps_lookahead_recognizes_only_the_decoder_owned_device_modes(self):
        self.main_grant()
        host = self.host()
        decoder = host.build(lambda: self.source(host, vocab_size=261)).decoder
        adapter = native_fixture.D.UltraNativeDeviceAdapter(host).prepare()
        lookahead = importlib.import_module(fixture.PACKAGE + ".portable_lookahead")
        values = torch.tensor([[4, 8]], dtype=torch.long)
        foreign = values.to(device="mps", copy=True)
        window = adapter.allocator.from_cpu(values, device="mps", purpose="tiny real lookahead mode proof")
        try:
            self.assertFalse(lookahead._decoder_modes(decoder, window, ultra=True))
            with adapter.activity(), torch.no_grad():
                self.assertTrue(lookahead._decoder_modes(decoder, window, ultra=True))
                self.assertFalse(lookahead._decoder_modes(decoder, window, ultra=False))
                self.assertFalse(lookahead._decoder_modes(decoder, foreign, ultra=True))
                with TorchDispatchMode():
                    self.assertFalse(lookahead._decoder_modes(decoder, window, ultra=True))
                self.assertTrue(lookahead._decoder_modes(decoder, window, ultra=True))
                self.assertTrue(torch.equal((window + 1).cpu(), values + 1))
        finally:
            foreign = window = None
            torch.mps.synchronize()
            adapter.allocator.retry_cleanup()

    def test_actual_metal_expert_block_matches_literal_supported_routes_and_residual(self):
        self.main_grant(); host = self.host(); N = native_fixture.N
        with patch.object(N.OmniDecoder, "__init__", side_effect=AssertionError("full decoder constructor forbidden")):
            root = host.build(lambda: self.source(host, with_experts=True))
        adapter = native_fixture.D.UltraNativeDeviceAdapter(host).prepare()
        decoder = root.decoder
        decoder.eval()
        cpu_rng, mps_rng = torch.get_rng_state().clone(), torch.mps.get_rng_state().clone()
        with adapter.activity(), torch.no_grad():
            for host_input, expected_active in (([[[.5], [1.5]]], (0,)),
                    ([[[.5], [1.5]], [[-.25], [-.75]]], (0, 1))):
                with self.subTest(active=expected_active):
                    hidden = adapter.allocator.from_cpu(torch.tensor(host_input), device="mps",
                        purpose="actual native expert input")
                    pooled = N.F.normalize(hidden.mean(dim=1), dim=-1)
                    expected_routing = N.overlapping_expert_gates(torch.cat(
                        [route(pooled) for route in decoder.expert_prototypes], dim=-1))
                    ordered, _receipt = N.expert_activation_selection(expected_routing.cpu(), gradient_enabled=False)
                    self.assertEqual(ordered, expected_active)
                    mixed = torch.zeros_like(hidden)
                    for index in ordered:
                        mixed = mixed + decoder.experts[index](hidden) * expected_routing[:, index, None, None]
                    expected = (hidden + mixed).cpu().view(torch.int32)
                    calls = []
                    with ExitStack() as cleanup:
                        for index, expert in enumerate(decoder.experts):
                            handle = expert.register_forward_hook(lambda *_args, index=index: calls.append(index))
                            cleanup.callback(handle.remove)
                        actual, routing = decoder._apply_experts(hidden)
                    self.assertEqual(tuple(calls), ordered)
                    self.assertTrue(adapter.allocator.owns_storage(actual))
                    self.assertTrue(torch.equal(actual.cpu().view(torch.int32), expected))
                    self.assertTrue(torch.equal(routing.cpu().view(torch.int32), expected_routing.cpu().view(torch.int32)))
                    self.assertEqual(decoder.last_expert_activation["skippedExperts"], len(decoder.experts) - len(ordered))
        self.assertTrue(torch.equal(torch.get_rng_state(), cpu_rng))
        self.assertTrue(torch.equal(torch.mps.get_rng_state(), mps_rng))

    def test_actual_constructor_free_decoder_generation_uses_private_mps_sampling_and_releases_scope_at_yield(self):
        self.main_grant(); host = self.host()
        with patch.object(native_fixture.N.OmniDecoder, "__init__", side_effect=AssertionError("full decoder constructor forbidden")):
            root = host.build(lambda: self.source(host))
        adapter = native_fixture.D.UltraNativeDeviceAdapter(host).prepare()
        tokens = adapter.allocator.from_cpu(torch.tensor([[1, 4]], dtype=torch.int64), device="mps", purpose="tiny generation input IDs")
        before, mps_before = torch.get_rng_state().clone(), torch.mps.get_rng_state().clone()
        iterator = root.decoder._generate_scoped_iter(tokens, max_new_tokens=1, seed=41, top_k=1,
            printable_only=True, use_cache=False)
        with patch.object(native_fixture.C.UltraConnectionMatrix, "forward", side_effect=AssertionError("CPU neural arithmetic fallback")):
            event = next(iterator)
            self.assertIsNone(A.current_device_activity())
            self.assertEqual(event["step"], 0)
            self.assertEqual(host.result.registry_domain.execution_status()["activeReadLeases"], 0)
            with self.assertRaises(StopIteration) as stopped: next(iterator)
        output, entropy = stopped.exception.value
        self.assertEqual(output.device.type, "mps"); self.assertEqual(len(entropy), 1)
        self.assertTrue(adapter.allocator.owns_storage(output))
        self.assertTrue(torch.equal(torch.get_rng_state(), before)); self.assertTrue(torch.equal(torch.mps.get_rng_state(), mps_before))
        iterator.close()

    def test_stop_during_private_token_window_read_retires_unbuilt_trial(self):
        self.main_grant(); host = self.host()
        with patch.object(native_fixture.N.OmniDecoder, "__init__", side_effect=AssertionError("full decoder constructor forbidden")):
            root = host.build(lambda: self.source(host)).decoder
        adapter = native_fixture.D.UltraNativeDeviceAdapter(host).prepare()
        runtime = importlib.import_module(fixture.PACKAGE + ".ultra_native_cortical_runtime")
        invocation = importlib.import_module(fixture.PACKAGE + ".generation_invocation")
        frame = invocation.GenerationInvocation((("", root),))
        original_cpu, original_release = torch.Tensor.cpu, self.ledger.release
        tokens = None

        def ram_row(token):
            with self.ledger._transaction() as db:
                return db.execute("SELECT bytes FROM leases WHERE kind='ram' AND token=?", (token,)).fetchone()

        try:
            with frame.activate(), adapter.activity(), torch.no_grad():
                tokens = adapter.allocator.from_cpu(torch.arange(32, dtype=torch.int64).reshape(1, -1),
                    device="mps", purpose="tiny actual private-forward readback source")
                current = runtime.invocation_activity(root)
                current.prepare(tokens, generated_length=32, window_start=0)
                original_fork, accepted_digest = current.fork, current.pending["tokenSha256"]
                for fail_retirement in (False, True):
                    with self.subTest(fail_retirement=fail_retirement):
                        stop = InterruptedError("Stop at the actual second Metal token-window read")
                        lost = OSError("private candidate RAM lease retirement was refused")
                        candidates, releases, reads, failures = [], [], [], []

                        def fork():
                            candidate = original_fork()
                            token = candidate._lease.lease.token._lease.token
                            candidates.append((candidate, token))
                            return candidate

                        def cpu(value, *args, **kwargs):
                            if (value.device.type == "mps" and value.dtype == torch.int64
                                    and tuple(value.shape) == (32,)):
                                reads.append(1)
                                raise stop
                            return original_cpu(value, *args, **kwargs)

                        def release(token):
                            if candidates and token == candidates[0][1]:
                                releases.append(token)
                                if fail_retirement and len(releases) == 1:
                                    raise lost
                            return original_release(token)

                        try:
                            with patch.object(current, "fork", fork), patch.object(self.ledger, "release", release), \
                                    patch.object(torch.Tensor, "cpu", cpu):
                                try:
                                    with runtime.generation_trial(root, tokens):
                                        self.fail("an interrupted private source read delivered a forward trial")
                                except InterruptedError as error:
                                    failures.append(error)  # Keep the genuine traceback live.
                            (candidate, token), = candidates
                            (failure,) = failures
                            self.assertIs(failure, stop)
                            self.assertEqual(reads, [1])
                            self.assertEqual(releases, [token])
                            self.assertTrue(candidate._closed)
                            self.assertFalse(current._closed)
                            self.assertEqual(current._trial_readers, 0)
                            self.assertEqual(current.pending["tokenSha256"], accepted_digest)
                            if fail_retirement:
                                self.assertIs(stop.cleanup_retirement_owner, candidate)
                                self.assertIs(stop.cleanup_error.__cause__, lost)
                                self.assertIsNotNone(ram_row(token))
                                candidate.retry_cleanup()
                            self.assertIsNone(ram_row(token))
                        finally:
                            for candidate, _token in candidates:
                                candidate.close()
                            cleanup = getattr(stop, "cleanup_error", None)
                            if cleanup is not None:
                                cleanup.__traceback__ = cleanup.__cause__ = cleanup.__context__ = None
                            stop.__traceback__ = stop.__cause__ = stop.__context__ = None
                            lost.__traceback__ = lost.__cause__ = lost.__context__ = None
        finally:
            tokens = None
            frame.close_ultra_activity()

    def test_actual_private_mcp_generation_uses_same_mps_host_and_restores_main_controls(self):
        self.main_grant(); host = self.host(); root = host.build(lambda: self.source(host, vocab_size=261))
        adapter = native_fixture.D.UltraNativeDeviceAdapter(host).prepare()
        B = importlib.import_module(fixture.PACKAGE + ".brain")
        MCP = importlib.import_module(fixture.PACKAGE + ".mcp_sampling")
        TOKEN = importlib.import_module(fixture.PACKAGE + ".tokenizer")
        with patch.object(B.AdaptiveBrain, "__init__", side_effect=AssertionError("full brain constructor forbidden")):
            brain = object.__new__(B.AdaptiveBrain)
        for name in native_fixture.H.MODULE_NAMES: setattr(brain, name, getattr(root, name))
        brain.memory, brain.resource_policy, brain._ultra_native_host = root.memory, self.policy, host
        brain.device, brain.device_backend, brain.brain_id = torch.device("mps:0"), "mps", "tiny-owned-mcp"
        brain.config = root.decoder.config
        brain.config.working_memory_slots, brain.config.temperature, brain.config.top_k = 1, .65, 1
        brain.tokenizer = TOKEN.ByteTokenizer()
        brain.liquid_state = adapter.allocator.from_cpu(torch.zeros(1, 1), device="mps", purpose="exact MCP host liquid activity")
        observations = [{"main": "not part of private reply"}]
        brain.decoder.last_generation_observations = observations
        liquid, membrane = brain.liquid_state, brain.router.population.membrane
        liquid_bits, membrane_bits = liquid.cpu().clone(), membrane.cpu().clone()
        private_rng, before = host.result.registry_domain.generator.get_state().clone(), torch.get_rng_state().clone()
        mps_before = torch.mps.get_rng_state().clone()
        raw = json.dumps(dict(format=MCP.FORMAT, brainId=brain.brain_id, requestId="mps-private-read",
            messages=[dict(role="user", content=dict(type="text", text="a"))], maxTokens=1))
        request = MCP.parse_approved_sampling(dict(brainId=brain.brain_id, requestId="mps-private-read",
            inputSha256=hashlib.sha256(raw.encode()).hexdigest(), approvedInputJson=raw))
        with ExitStack() as stack:
            for owner, names in ((torch.random, ("get_rng_state", "set_rng_state")), (MCP.random, ("getstate", "setstate")),
                    (torch.mps, ("get_rng_state", "set_rng_state")), (torch.cuda, ("get_rng_state_all", "set_rng_state_all"))):
                for name in names: stack.enter_context(patch.object(owner, name, side_effect=AssertionError("global RNG transaction")))
            result = MCP.sample_native_mcp(brain, request)
        self.assertTrue(result["privateWorkspace"]); self.assertFalse(result["parametersMutated"])
        self.assertIs(brain.liquid_state, liquid); self.assertIs(brain.router.population.membrane, membrane)
        torch.testing.assert_close(liquid.cpu(), liquid_bits, rtol=0, atol=0)
        torch.testing.assert_close(membrane.cpu(), membrane_bits, rtol=0, atol=0)
        self.assertIs(brain.decoder.last_generation_observations, observations)
        self.assertTrue(torch.equal(host.result.registry_domain.generator.get_state(), private_rng))
        self.assertTrue(torch.equal(torch.get_rng_state(), before)); self.assertTrue(torch.equal(torch.mps.get_rng_state(), mps_before))
        self.assertIsNone(A.current_device_activity())
        self.assertEqual(host.result.registry_domain.execution_status()["activeReadLeases"], 0)
        brain.liquid_state = None

    def test_actual_decoder_cancel_before_forward_keeps_gpu_prefix_and_rng_unmodified(self):
        self.main_grant(); host = self.host(); root = host.build(lambda: self.source(host))
        adapter = native_fixture.D.UltraNativeDeviceAdapter(host).prepare()
        tokens = adapter.allocator.from_cpu(torch.tensor([[1, 4]], dtype=torch.int64), device="mps", purpose="cancel-before-forward IDs")
        before, mps_before = torch.get_rng_state().clone(), torch.mps.get_rng_state().clone()
        iterator = root.decoder._generate_scoped_iter(tokens, max_new_tokens=1, seed=41, top_k=1,
            printable_only=True, use_cache=False, cancelled=lambda: True)
        with patch.object(root.decoder, "_isolated_generation_logits", side_effect=AssertionError("cancelled work reached neural forward")):
            with self.assertRaises(StopIteration) as stopped: next(iterator)
        output, entropy = stopped.exception.value
        self.assertIs(output, tokens); self.assertEqual(entropy, [])
        self.assertEqual(root.decoder.last_generation_stop_reason, "cancelled")
        self.assertIsNone(A.current_device_activity())
        self.assertTrue(torch.equal(torch.get_rng_state(), before)); self.assertTrue(torch.equal(torch.mps.get_rng_state(), mps_before))


if __name__ == "__main__": unittest.main()
