"""Inert owned M1 attention tiles, without a decoder or brain."""

import gc
import importlib
import unittest
from contextlib import nullcontext
from unittest.mock import patch

import torch

from . import test_ultra_device_sampling as sampling_fixture
from .test_ultra_device_resources import PACKAGE


A, S = sampling_fixture.A, sampling_fixture.S
P = importlib.import_module(PACKAGE + ".working_attention_paging")
T = importlib.import_module(PACKAGE + ".ultra_attention_tile")


@unittest.skipUnless(torch.backends.mps.is_available(), "actual MPS is unavailable")
class UltraAttentionTileCases(unittest.TestCase):
    setUp = sampling_fixture.DeviceSamplingCases.setUp
    cleanup = sampling_fixture.DeviceSamplingCases.cleanup
    main_grant = sampling_fixture.DeviceSamplingCases.main_grant
    gpu = sampling_fixture.DeviceSamplingCases.gpu

    def start(self):
        if not S._metric_runtime() or not S._observer.initialize_at_worker_startup():
            self.skipTest("requires the exact M1 native attention profile")
        self.main_grant()
        pager = P.WorkingAttentionPager(self.directory / "attention", resource_policy=self.policy,
            resident_budget_bytes=2 * 1024 * 1024, scratch_budget_bytes=0,
            device_tile_budget_bytes=4 * 1024 * 1024, compute_device=torch.device("mps"))
        self.addCleanup(pager.close)
        return pager

    def _raw(self, activity, tensors):
        with activity.external_callback():
            return tuple((value.cpu().contiguous().numpy().tobytes(), value.stride(), value._version)
                        for value in tensors)

    @torch.no_grad()
    def test_other_native_head_geometries_keep_the_same_owned_result(self):
        pager = self.start()
        generator = torch.Generator().manual_seed(8612)
        geometries = ((1, 4, 16), (1, 8, 32), (1, 8, 48), (1, 16, 64), (1, 16, 128),
            (4, 8, 64), (8, 8, 32), (8, 16, 64), (16, 8, 32), (32, 16, 64))
        for sequence, heads, width in geometries:
            with self.subTest(sequence=sequence, heads=heads, width=width):
                context = max(17, sequence + 5)
                query, key, value = (self.gpu(torch.randn((1, heads, length, width), generator=generator))
                    for length in (sequence, context, context))
                actual = []
                original = T.maybe_online_statistics
                def watch(activity, maximum, mass, scores):
                    result = original(activity, maximum, mass, scores)
                    actual.append((tuple(scores.shape), result is not None))
                    return result
                with A.UltraDeviceActivity(self.controller) as activity:
                    def forward():
                        return P._attention_forward(query, key, value, context - sequence, sequence, 256, 0., 0, pager, True)
                    with patch.object(T, "maybe_online_statistics", return_value=None):
                        stock = forward()
                    expected = self._raw(activity, stock)
                    del stock
                    gc.collect()
                    with patch.object(T, "maybe_online_statistics", watch):
                        new = forward()
                    self.assertEqual(actual, [((1, heads, sequence, context), True)])
                    self.assertEqual(self._raw(activity, new), expected)
                    self.assertTrue(all(self.controller.owns_storage(value) for value in new))
                    del new
                del query, key, value

    @torch.no_grad()
    def test_same_owned_paged_tail_math_and_cancellation_boundary(self):
        pager = self.start()
        cpu_rng, mps_rng = torch.get_rng_state(), torch.mps.get_rng_state()
        generator = torch.Generator().manual_seed(114)
        q = self.gpu(torch.randn((1, 8, 1, 64), generator=generator))
        operands = tuple(torch.randn((1, 8, 257, 64), generator=generator) for _ in range(2))
        key, value = tuple(P.PagedTensorSequence(pager, tuple(x.shape), x.dtype) for x in operands)
        self.addCleanup(value.close); self.addCleanup(key.close)
        for page, operand in zip((key, value), operands): page.append(operand)

        with A.UltraDeviceActivity(self.controller) as activity:
            forward = lambda: P._attention_forward(q, key, value, 256, 1, 256, 0., 0, pager, True)
            before = pager._metrics["cancellationChecks"]
            with patch.object(T, "maybe_online_statistics", return_value=None): stock = forward()
            stock_checks = pager._metrics["cancellationChecks"] - before
            expected = self._raw(activity, stock)
            del stock
            original, used = T.maybe_online_statistics, []

            def observe(*args):
                result = original(*args)
                used.append((args[-1].shape[-1], result is not None))
                return result

            gc.collect()
            before = pager._metrics["cancellationChecks"]
            with patch.object(T, "maybe_online_statistics", observe): actual = forward()
            self.assertEqual(pager._metrics["cancellationChecks"] - before, stock_checks)
            self.assertEqual([length for length, _selected in used], [256, 1])
            self.assertTrue(any(selected for _length, selected in used), used)
            self.assertTrue(all(self.controller.owns_storage(tensor) for tensor in actual))
            self.assertEqual(self._raw(activity, actual), expected)
            del actual

            cancelled_reads, stop = [], P.WorkingAttentionCancelled("Stop at the original next query/key tile")
            def cancel():
                cancelled_reads.append(None)
                if len(cancelled_reads) == 3: raise stop
                return False

            for enabled in (False, True):
                cancelled_reads.clear()
                with (nullcontext() if enabled else patch.object(T, "maybe_online_statistics", return_value=None)):
                    with self.assertRaises(P.WorkingAttentionCancelled) as stopped, pager.activate(cancelled=cancel):
                        forward()
                self.assertIs(stopped.exception, stop)
                self.assertEqual(len(cancelled_reads), 3)
                self.assertIsNone(activity._phase)
                stop.__traceback__ = None
        self.assertTrue(torch.equal(cpu_rng, torch.get_rng_state()))
        self.assertTrue(torch.equal(mps_rng, torch.mps.get_rng_state()))

    @torch.no_grad()
    def test_live_mps_admission_can_install_the_original_next_operator_stop(self):
        pager = self.start()
        q, k, v = (self.gpu(torch.ones((1, 8, length, 64))) for length in (1, 8, 8))
        native = torch.mps.driver_allocated_memory
        original_stop = InterruptedError("original MPS amax was stopped")
        changed = []

        def amax(*_args, **_kwargs): raise original_stop

        change = patch.object(torch.Tensor, "amax", amax)
        with A.UltraDeviceActivity(self.controller) as activity:
            def after_driver_observation():
                result = native()
                if activity._phase == T._METRIC_PHASE and not changed:
                    change.start(); changed.append(True)
                return result

            gc.collect()
            try:
                with patch.object(torch.mps, "driver_allocated_memory", after_driver_observation):
                    with self.assertRaises(InterruptedError) as caught:
                        P._attention_forward(q, k, v, 7, 1, 256, 0., 0, pager, True)
                self.assertEqual(changed, [True])
                self.assertIs(caught.exception, original_stop)
                self.assertIsNone(activity._phase)
                self.assertFalse(self.controller._busy)
            finally:
                change.stop()
                original_stop.__traceback__ = None

    @torch.no_grad()
    def test_resident_value_accumulation_keeps_full_tile_bits_and_literal_tail(self):
        pager = self.start()
        rng = torch.Generator().manual_seed(819)
        original_rng = torch.get_rng_state(), torch.mps.get_rng_state()
        query = torch.randn((1, 8, 1, 64), generator=rng)
        keys, values = (torch.randn((1, 8, 257, 64), generator=rng) for _ in range(2))
        values[0, 0, 127, 16] = float("nan")
        values[0, 2, 128, 32] = -0.
        with A.UltraDeviceActivity(self.controller) as activity:
            q = self.gpu(query)
            key, value = pager.sequence(keys), pager.sequence(values)
            try:
                def forward():
                    return P._attention_forward(q, key, value, 256, 1, 256, 0., 0, pager, True)

                def meters():
                    return tuple(pager._metrics[k] for k in ("cancellationChecks", "pageReads", "bytesRead", "bytesTransferred"))

                actual, seen = T.maybe_value_accumulation, []
                def witness(*args):
                    output = actual(*args)
                    seen.append((args[3].shape[-1], output is not None))
                    if output is not None:
                        self.assertTrue(self.controller.owns_storage(output))
                    return output

                thresholds = gc.get_threshold()
                before = meters()
                try:
                    # Exercise the real low-headroom refusal, not a stub.
                    gc.set_threshold(0, *thresholds[1:])
                    with patch.object(T, "maybe_value_accumulation", witness):
                        stock = forward()
                finally:
                    gc.set_threshold(*thresholds)
                self.assertEqual(seen, [(256, False)])
                reference = self._raw(activity, stock)
                expected_meters = tuple(y - x for x, y in zip(before, meters()))
                del stock

                seen.clear()
                before = meters()
                gc.collect()
                try:
                    # Prior cases can leave different GC headroom by the time
                    # this forward reaches the four-result admission.
                    gc.set_threshold(max(thresholds[0], gc.get_count()[0] + 4096), *thresholds[1:])
                    with patch.object(T, "maybe_value_accumulation", witness):
                        fast = forward()
                finally:
                    gc.set_threshold(*thresholds)
                self.assertEqual(seen, [(256, True)])
                self.assertEqual(self._raw(activity, fast), reference)
                self.assertEqual(tuple(y - x for x, y in zip(before, meters())), expected_meters)
                self.assertTrue(all(self.controller.owns_storage(x) for x in fast))
                del fast

                stop = P.WorkingAttentionCancelled("Stop before the original tail tile finishes")
                checks = []
                def stopped():
                    checks.append(None)
                    if len(checks) == expected_meters[0]:
                        raise stop
                    return False
                with self.assertRaises(P.WorkingAttentionCancelled) as raised, pager.activate(cancelled=stopped):
                    forward()
                self.assertIs(raised.exception, stop)
                self.assertIsNone(activity._phase)
                stop.__traceback__ = None
            finally:
                key.close(); value.close()
            del key, value, q
        self.assertTrue(torch.equal(torch.get_rng_state(), original_rng[0]))
        self.assertTrue(torch.equal(torch.mps.get_rng_state(), original_rng[1]))

    @torch.no_grad()
    def test_value_matmul_failure_keeps_the_earlier_owned_products_and_exact_stop(self):
        pager = self.start()
        original = torch.matmul
        stop = InterruptedError("injected V matmul failure after original products")
        failed = []
        with A.UltraDeviceActivity(self.controller) as activity:
            q = self.gpu(torch.ones((1, 8, 1, 64)))
            key, value = (pager.sequence(torch.ones((1, 8, 256, 64))) for _ in range(2))
            try:
                def observed_matmul(left, right):
                    if activity._phase == T._METRIC_PHASE:
                        failed.append(left)
                        raise stop
                    if failed:
                        self.fail("the failed value matmul was replayed outside its admitted group")
                    return original(left, right)

                # Deliberately bind a throwing V matmul at the trusted-method
                # seam. The input to this fault is a real, newly allocated MPS product.
                gc.collect()
                with (patch.object(T, "_MATMUL", observed_matmul), patch.object(torch, "matmul", observed_matmul),
                        self.assertRaises(InterruptedError) as raised):
                    P._attention_forward(q, key, value, 255, 1, 256, 0., 0, pager, True)
                self.assertIs(raised.exception, stop)
                self.assertEqual(len(failed), 1)
                self.assertTrue(self.controller.owns_storage(failed[0]))
                self.assertIs(stop.device_reservation_retirement_owner, self.controller)
                self.assertIsNone(activity._phase)
                self.assertFalse(self.controller._busy)
            finally:
                stop.__traceback__ = None
                failed.clear()
                key.close(); value.close()
            del key, value, q
