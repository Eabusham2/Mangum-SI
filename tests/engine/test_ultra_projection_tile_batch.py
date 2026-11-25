"""Actual bounded B1 Ultra projection stages and Metal allocation ownership."""
from contextlib import closing
import gc
import importlib
import unittest
from unittest.mock import patch

import torch

from . import test_ultra_device_projection as F


B = importlib.import_module(F.PACKAGE + ".ultra_projection_tile_batch")
A = importlib.import_module(F.PACKAGE + ".ultra_device_activity")
J = importlib.import_module(F.PACKAGE + ".jsonl_span_runtime")
R = importlib.import_module(F.PACKAGE + ".device_resources")


def raw(value):
    return value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()


class UltraProjectionTileBatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (torch.backends.mps.is_available() and B._runtime() and J.initialize_at_worker_startup()):
            raise unittest.SkipTest("qualified Ultra B1 Metal runtime unavailable")

    def setUp(self):
        self.fixture = F.Cases(methodName="test_actual_projection_and_adjoint_read_all26levels_and_independent_contacts_on_mps")
        self.addCleanup(self.fixture.doCleanups)
        self.fixture.setUp()
        self.fixture.policy.execution_device = torch.device("cpu")

    def project(self, *, bias=False):
        f = self.fixture
        matrix = F.C.UltraConnectionMatrix.from_values(32, 256, (i % 3 - 1 for i in range(8192)), (i % 26 + 1 for i in range(8192)))
        matrix = matrix.with_parallel_contact(3, 219, sign=1, strength=24, resistance=11)
        bt = F.C.UltraConnectionMatrix.from_values(1, 32, (i % 3 - 1 for i in range(32))) if bias else None
        owner = f.owner(matrix, bias=bt, scale=.25)
        values = f.device([[i % 11 / 16 - .25 for i in range(256)]])
        def invoke():
            with closing(owner.capture_projection()) as snapshot, A.UltraDeviceActivity(f.allocator):
                return owner.project(values, snapshot, use_bias=bias)
        return invoke

    @torch.no_grad()
    def test_live_contact_projection_reuses_one_exact_grant_and_bias_stays_literal(self):
        invoke = self.project()
        before = torch.get_rng_state().clone(), torch.mps.get_rng_state().clone()
        with patch.object(B, "maybe_tile_outputs", return_value=None):
            expected = raw(invoke())
        used, candidate = [], B.maybe_tile_outputs

        def record(*args, **kwargs):
            output = candidate(*args, **kwargs)
            used.append(output is not None)
            return output

        gc.collect()
        with patch.object(B, "maybe_tile_outputs", record):
            self.assertEqual(raw(invoke()), expected)
        self.assertEqual(used, [True])
        self.assertTrue(torch.equal(before[0], torch.get_rng_state()))
        self.assertTrue(torch.equal(before[1], torch.mps.get_rng_state()))
        biased = self.project(bias=True)
        expected_bias = raw(biased())
        with patch.object(B, "maybe_tile_outputs", side_effect=AssertionError("biased projection entered the optional batch")):
            self.assertEqual(raw(biased()), expected_bias)

    @torch.no_grad()
    def test_optional_batch_capacity_refusal_uses_two_original_allocations(self):
        invoke = self.project()
        with patch.object(B, "maybe_tile_outputs", return_value=None):
            expected = raw(invoke())
        ledger = self.fixture.ledger
        native = ledger.reserve_device_allocation
        refused = []

        def reserve(owner, device, byte_count, **kwargs):
            if byte_count in (140, 152):
                refused.append(byte_count)
                raise R.DeviceResourceAdmissionError("combined tiny outputs await their grant", {"memoryPressure": True})
            return native(owner, device, byte_count, **kwargs)

        gc.collect()
        with patch.object(ledger, "reserve_device_allocation", reserve):
            self.assertEqual(raw(invoke()), expected)
        self.assertEqual(len(refused), 1)

    @torch.no_grad()
    def test_actual_native_construction_resource_adapter_keeps_the_metal_lane(self):
        f = self.fixture
        native = importlib.import_module(F.PACKAGE + ".ultra_native_construction")
        matrix = F.C.UltraConnectionMatrix.from_values(32, 256, (i % 3 - 1 for i in range(8192)))
        values = f.device([[i % 11 / 16 - .25 for i in range(256)]])
        results, original = [], B.maybe_tile_outputs

        def capture(*args, **kwargs):
            pair = original(*args, **kwargs)
            results.append(pair is not None)
            return pair

        with closing(native.UltraNativeConstruction("metal-b1-owner-proof", seed=83, resources=f.binding.hooks())) as backend:
            with closing(F.T.UltraTorchMatrixOwner("metal-b1-owner-proof:t", matrix, resources=backend.resources)) as owner:
                def invoke():
                    with closing(owner.capture_projection()) as snapshot, A.UltraDeviceActivity(f.allocator):
                        return owner.project(values, snapshot)
                with patch.object(B, "maybe_tile_outputs", return_value=None):
                    reference = raw(invoke())
                gc.collect()
                with patch.object(B, "maybe_tile_outputs", capture):
                    self.assertEqual(raw(invoke()), reference)
        self.assertEqual(results, [True])

    @torch.no_grad()
    def test_original_partial_factory_stop_keeps_the_real_result_lease(self):
        allocator = self.fixture.allocator
        stop = InterruptedError("Stop at geometry materialization after native result allocation")

        def fail(_geometry):
            raise stop

        gc.collect()
        try:
            with self.assertRaises(InterruptedError) as caught:
                B.maybe_tile_outputs(allocator, 1, 32, (256, 32, 1), torch.device("mps"),
                    cpu_geometry=fail, original=(fail, fail.__code__))
            self.assertIs(caught.exception, stop)
            self.assertIs(stop.device_reservation_retirement_owner, allocator)
            owned = [lease for lease in allocator._leases.values() if getattr(lease, "weaks", None)]
            self.assertTrue(any(lease.size == 140 and len(lease.weaks) == 1 for lease in owned))
        finally:
            cleanup = getattr(stop, "cleanup_error", None)
            if cleanup is not None:
                cleanup.__traceback__ = None
                cleanup.__cause__ = None
                cleanup.__context__ = None
                stop.cleanup_error = None
            stop.__traceback__ = None
            stop.__context__ = None
        gc.collect()
        allocator.retry_cleanup()
        self.assertFalse(any(lease.size == 140 for lease in allocator._leases.values()))
