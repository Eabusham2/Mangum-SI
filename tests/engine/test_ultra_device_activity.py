"""Tiny real MPS activity/storage fixtures; no model or decoder construction."""
from __future__ import annotations

import gc
import hashlib
import weakref
import importlib
import sys
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import traceback
import unittest
from unittest.mock import patch

import torch

from . import test_ultra_device_resources as fixture


D = fixture.D
A = importlib.import_module(fixture.PACKAGE + ".ultra_device_activity")
T = importlib.import_module(fixture.PACKAGE + ".ultra_torch")
C = importlib.import_module(fixture.PACKAGE + ".ultra_connections")
V = importlib.import_module(fixture.PACKAGE + ".ultra_torch_ops")
X = importlib.import_module(fixture.PACKAGE + ".ultra_torch_cortex")
READ = importlib.import_module(fixture.PACKAGE + ".ultra_device_tensor_state")
STORE = importlib.import_module(fixture.PACKAGE + ".ultra_state_store")
RESOURCES = importlib.import_module(fixture.PACKAGE + ".ultra_temporal")
ACCELERATION = importlib.import_module(fixture.PACKAGE + ".acceleration")


@unittest.skipUnless(torch.backends.mps.is_available(), "actual MPS device is unavailable")
class BatchCases(unittest.TestCase):
    setUp = fixture.DeviceStorageCases.setUp
    cleanup = fixture.DeviceStorageCases.cleanup
    main_grant = fixture.DeviceStorageCases.main_grant

    def test_batch_reserves_total_before_first_output_and_pins_until_all_views_retire(self):
        self.main_grant()
        called = []
        def build(device):
            status = self.ledger.device_status("brain-device", "ram:system")
            called.append((status["ownerDeviceBytes"], status["groupPendingDeviceBytes"]))
            self.assertTrue(self.controller.in_owned_factory())
            return torch.empty(2, device=device), torch.empty(4, device=device)
        first, second = self.controller._allocate_outputs((8, 16), "mps", "actual two-output activity", build)
        self.assertEqual(called[0][0], 24); self.assertGreaterEqual(called[0][1], 24)
        self.assertFalse(self.controller.in_owned_factory())
        self.assertTrue(self.controller.owns_storage(first)); self.assertTrue(self.controller.owns_storage(second))
        alias = second[1:]
        self.assertTrue(self.controller.owns_storage(alias))
        del first, second; gc.collect(); self.controller.retry_cleanup()
        self.assertEqual(self.controller.status()["retainedLogicalBytes"], 24)
        del alias; gc.collect(); torch.mps.synchronize(); self.controller.retry_cleanup()
        self.assertEqual(self.controller.status()["retainedLogicalBytes"], 0)

    def test_batch_refuses_unknown_or_malformed_sizes_before_factory(self):
        self.main_grant(); called = []
        for sizes in ([], (), (True,), (-1,), (1.5,), (1 << 53,)):
            with self.assertRaises(ValueError):
                self.controller._allocate_outputs(sizes, "mps", "invalid tuple", lambda _device: called.append(True))
        self.assertFalse(called)

    def test_batch_resource_refusal_never_materializes_outputs(self):
        self.main_grant(); called = []
        with patch.object(self.policy, "reserve_ram", side_effect=RuntimeError("actual RAM refused")):
            with self.assertRaisesRegex(RuntimeError, "RAM refused"):
                self.controller._allocate_outputs((8, 16), "mps", "denied outputs", lambda _device: called.append(True))
        self.assertFalse(called); self.assertFalse(self.controller.in_owned_factory())

    def test_lost_batch_ack_retains_every_real_storage_and_charge(self):
        self.main_grant(); original = self.ledger.bind_device
        def bind(token, **options):
            original(token, **options)
            raise OSError("lost batch device acknowledgement")
        with patch.object(self.ledger, "bind_device", bind), self.assertRaises(D.UltraDeviceCustodyError) as raised:
            self.controller._allocate_outputs((8, 16), "mps", "lost tuple ack",
                lambda device: (torch.empty(2, device=device), torch.empty(4, device=device)))
        error = raised.exception
        self.assertIs(error.retirement_owner, self.controller)
        self.assertEqual(self.controller.status()["retainedLogicalBytes"], 24)
        lease = next(iter(self.controller._leases.values()))
        self.assertEqual(len(lease.weaks), 2)
        traceback.clear_frames(error.__traceback__); traceback.clear_frames(error.operation_error.__traceback__)
        error.__traceback__ = error.operation_error.__traceback__ = None
        error.__cause__ = error.__context__ = None
        del lease; gc.collect(); torch.mps.synchronize(); self.controller.retry_cleanup()
        self.assertEqual(self.controller.status()["retainedLogicalBytes"], 0)

    def test_alias_or_wrong_storage_validation_preserves_uncertain_owned_outputs(self):
        self.main_grant()
        def incorrect(device):
            value = torch.empty(2, device=device)
            return value, value[:]
        with self.assertRaises(D.UltraDeviceCustodyError) as raised:
            self.controller._allocate_outputs((8, 8), "mps", "reject aliased batch", incorrect)
        error = raised.exception
        self.assertIsInstance(error.operation_error, ValueError)
        self.assertEqual(self.controller.status()["retainedLogicalBytes"], 16)
        traceback.clear_frames(error.__traceback__); traceback.clear_frames(error.operation_error.__traceback__)
        error.__traceback__ = error.operation_error.__traceback__ = None
        error.__cause__ = error.__context__ = None
        gc.collect(); torch.mps.synchronize(); self.controller.retry_cleanup()
        self.assertEqual(self.controller.status()["retainedLogicalBytes"], 0)


@unittest.skipUnless(torch.backends.mps.is_available(), "actual MPS device is unavailable")
class ActivityCases(unittest.TestCase):
    setUp = fixture.DeviceStorageCases.setUp
    cleanup = fixture.DeviceStorageCases.cleanup
    main_grant = fixture.DeviceStorageCases.main_grant

    def test_owned_mps_expert_support_matches_literal_order_and_mask_receipt(self):
        self.main_grant()
        gates = importlib.import_module(fixture.PACKAGE + ".expert_activation")
        samples = ([[0., .5, 0., 1., 0.]],
            [[0., .5, 0., .75, 0.], [.125, 0., .25, 0., 0.]],
            [[0., 0., 0., 0., 0.], [0., 0., 0., 0., 0.]])
        for rows in samples:
            expected = gates.expert_activation_selection(torch.tensor(rows), gradient_enabled=False)
            routing = self.device(rows)
            # Keep a failing device operation's actual Tensor lifetimes out of
            # the surviving unittest assertion and cleanup frames.
            refusal = None
            with A.UltraDeviceActivity(self.controller), torch.no_grad():
                try: actual = gates.expert_activation_selection(routing, gradient_enabled=False)
                except A.UltraTemporalPause as error: refusal = str(error)
            del routing
            self.assertIsNone(refusal)
            self.assertEqual(actual, expected)

    def test_owned_mps_expert_support_keeps_validation_and_admission_stop(self):
        self.main_grant()
        gates = importlib.import_module(fixture.PACKAGE + ".expert_activation")
        routing, invalid = self.device([[.25, 0., 1.]]), self.device([[-1., 0., .5]])
        expected = gates.expert_activation_selection(torch.tensor([[.25, 0., 1.]]), gradient_enabled=False)
        original, admissions = self.policy.reserve_ram, []
        stop = InterruptedError("exact expert support RAM Stop")

        def reserve(size, purpose):
            if purpose == "Ultra bounded expert support metadata":
                admissions.append(size)
                raise stop
            return original(size, purpose)

        with A.UltraDeviceActivity(self.controller), torch.no_grad():
            with patch.object(self.policy, "reserve_ram", reserve):
                with self.assertRaisesRegex(ValueError, "finite nonnegative"):
                    gates.expert_activation_selection(invalid, gradient_enabled=False)
                self.assertEqual(gates.expert_activation_selection(routing, gradient_enabled=True)[0], (0, 1, 2))
                self.assertEqual(admissions, [])
                with self.assertRaises(InterruptedError) as stopped:
                    gates.expert_activation_selection(routing, gradient_enabled=False)
                self.assertIs(stopped.exception, stop)
                self.assertEqual(len(admissions), 1)
            self.assertEqual(gates.expert_activation_selection(routing, gradient_enabled=False), expected)
        self.assertFalse(self.controller._read_fences)

    def test_owned_mps_expert_support_retires_before_late_profile_fallback(self):
        self.main_grant()
        gates = importlib.import_module(fixture.PACKAGE + ".expert_activation")
        routing = self.device([[.25, 0., 1.]])
        original, tokens = self.policy.reserve_ram, []
        before_profile, getters = sys.getprofile(), (sys.gettrace, sys.getprofile)

        def profile(frame, event, function):
            if frame.f_globals is vars(gates) and event == "c_call" and function in getters:
                raise InterruptedError("introduced expert observer-query event")

        def reserve(size, purpose):
            lease = original(size, purpose)
            if purpose == "Ultra bounded expert support metadata":
                tokens.append(lease._lease.token)
                sys.setprofile(profile)
            return lease

        try:
            with A.UltraDeviceActivity(self.controller), torch.no_grad(), patch.object(self.policy, "reserve_ram", reserve):
                # An unqualified observer keeps the original operation instead
                # of receiving a silently different expert-support read.
                with self.assertRaisesRegex(A.UltraTemporalPause, "aten.nonzero.default"):
                    gates.expert_activation_selection(routing, gradient_enabled=False)
        finally: sys.setprofile(before_profile)
        self.assertEqual(len(tokens), 1)
        with self.ledger._transaction() as db:
            self.assertIsNone(db.execute("SELECT token FROM leases WHERE token=?", (tokens[0],)).fetchone())
        self.assertFalse(self.controller._read_fences)

    def test_owned_mps_expert_support_streams_wide_rows_and_partial_row_groups(self):
        self.main_grant()
        gates = importlib.import_module(fixture.PACKAGE + ".expert_activation")
        limit = A._MAX_READBACK_BYTES
        read_bytes = gates._checked_support_bytes
        for batch, columns, expected_tiles in ((1, limit + 3, 2), (3, limit // 2 - 1, 2),
                (2, limit + 1, 4)):
            with self.subTest(batch=batch, columns=columns):
                host = torch.zeros((batch, columns), dtype=torch.float32)
                host[0, 0], host[0, -1], host[-1, -2] = .5, 1., .75
                if columns > limit: host[-1, limit - 1] = .125
                expected = gates.expert_activation_selection(host, gradient_enabled=False)
                routing = self.controller.from_cpu(host, device="mps", purpose="large actual owned expert routing")
                cancelled_checks, transfers = [], []

                def check_bytes(cpu, size):
                    self.assertEqual(cpu.device.type, "cpu")
                    self.assertEqual(cpu.dtype, torch.uint8)
                    self.assertEqual(cpu.numel(), size)
                    transfers.append(size)
                    return read_bytes(cpu, size)

                with A.UltraDeviceActivity(self.controller), torch.no_grad(), \
                        patch.object(gates, "_checked_support_bytes", check_bytes):
                    result = gates.expert_activation_selection(routing, gradient_enabled=False,
                        check_cancelled=lambda: cancelled_checks.append(True))
                self.assertEqual(result, expected)
                self.assertEqual(len(cancelled_checks), expected_tiles + 1)
                self.assertEqual(len(transfers), expected_tiles)
                self.assertEqual(sum(transfers), batch * columns)
                self.assertLessEqual(max(transfers), limit)
                self.assertFalse(self.controller._read_fences)

    def test_exact_expert_stop_between_large_readbacks_keeps_used_host_quota(self):
        self.main_grant()
        gates = importlib.import_module(fixture.PACKAGE + ".expert_activation")
        host = torch.zeros((1, A._MAX_READBACK_BYTES + 1), dtype=torch.float32)
        host[0, 0] = .5
        routing = self.controller.from_cpu(host, device="mps", purpose="owned expert mask stopped between chunks")
        stop, checks, tokens = InterruptedError("exact Stop at second expert readback"), [], []
        original = self.policy.reserve_ram

        def reserve(size, purpose):
            lease = original(size, purpose)
            if purpose == "Ultra bounded expert support metadata": tokens.append(lease._lease.token)
            return lease

        def check():
            checks.append(True)
            if len(checks) == 2: raise stop

        with A.UltraDeviceActivity(self.controller), torch.no_grad(), patch.object(self.policy, "reserve_ram", reserve):
            with self.assertRaises(InterruptedError) as stopped:
                gates.expert_activation_selection(routing, gradient_enabled=False, check_cancelled=check)
            self.assertIs(stopped.exception, stop)
        self.assertEqual(len(checks), 2)
        self.assertEqual(len(tokens), 1)
        self.assertFalse(self.controller._read_fences)
        with self.ledger._transaction() as db:
            state, size = db.execute("SELECT state,bytes FROM leases WHERE token=?", (tokens[0],)).fetchone()
        self.assertEqual(state, "allocated")
        self.assertGreaterEqual(size, A._MAX_READBACK_BYTES)
        self.assertEqual(self.controller.status()["pendingRamRetirements"], 0)

    def test_expert_support_lost_accounting_ack_retries_only_same_used_receipt(self):
        self.main_grant()
        gates = importlib.import_module(fixture.PACKAGE + ".expert_activation")
        host = torch.ones((1, A._MAX_READBACK_BYTES + 1), dtype=torch.float32)
        routing = self.controller.from_cpu(host, device="mps", purpose="owned expert receipt ack control")
        original, marks = self.policy.reserve_ram, []
        refusal = OSError("exact expert receipt acknowledgement lost")

        class LostAck:
            def __init__(self, lease): self.lease = lease
            def mark_allocated(self, size):
                marks.append((self.lease._lease.token, size))
                self.lease.mark_allocated(size)
                if len(marks) == 1: raise refusal
            def release(self): raise AssertionError("used expert memory must not be credited early")

        def reserve(size, purpose):
            lease = original(size, purpose)
            if purpose == "Ultra bounded expert support metadata": return LostAck(lease)
            return lease

        with A.UltraDeviceActivity(self.controller), torch.no_grad(), patch.object(self.policy, "reserve_ram", reserve):
            with self.assertRaises(OSError) as caught:
                gates.expert_activation_selection(routing, gradient_enabled=False)
            self.assertIs(caught.exception, refusal)
            self.assertIs(caught.exception.retirement_owner, self.controller)
        self.assertEqual(len(marks), 1)
        self.assertEqual(self.controller.status()["pendingRamRetirements"], 1)
        self.assertFalse(self.controller._read_fences)
        self.controller.retry_cleanup()
        self.assertEqual(marks, [marks[0], marks[0]])
        self.assertEqual(self.controller.status()["pendingRamRetirements"], 0)

    def device(self, values, *, dtype=torch.float32):
        return self.controller.from_cpu(torch.tensor(values, dtype=dtype), device="mps", purpose="explicit caller activity")

    def test_actual_forward_and_backward_intermediates_have_same_owned_storage_custody(self):
        self.main_grant()
        values = self.device([[1., 2.], [3., 4.]]).requires_grad_(True)
        with A.UltraDeviceActivity(self.controller):
            output = torch.tanh(values) * values
            self.assertTrue(self.controller.owns_storage(output))
            loss = output.sum()
            loss.backward()
            self.assertTrue(self.controller.owns_storage(values.grad))
        expected = torch.tensor([[1., 2.], [3., 4.]], requires_grad=True)
        (torch.tanh(expected) * expected).sum().backward()
        torch.testing.assert_close(values.grad.cpu(), expected.grad, rtol=1e-5, atol=1e-6)

    def test_real_multioutput_reduction_is_one_atomic_batch_and_aliases_keep_original_custody(self):
        self.main_grant(); values = self.device([[1., 4., 2.], [3., 2., 1.]])
        before = self.controller.status()["retainedLogicalBytes"]
        with A.UltraDeviceActivity(self.controller):
            maximum, index = torch.max(values, dim=1)
            alias = maximum[:]
            alias.add_(1)
            self.assertTrue(self.controller.owns_storage(alias))
        self.assertTrue(self.controller.owns_storage(maximum)); self.assertTrue(self.controller.owns_storage(index))
        self.assertEqual(self.controller.status()["retainedLogicalBytes"] - before, 2 * 4 + 2 * 8)
        self.assertEqual(maximum.cpu().tolist(), [5., 4.]); self.assertEqual(index.cpu().tolist(), [1, 0])

    def test_unknown_data_dependent_output_pauses_before_actual_allocation(self):
        self.main_grant(); values = self.device([1., 0., 2.])
        before = self.controller.status()["retainedLogicalBytes"]
        with A.UltraDeviceActivity(self.controller), self.assertRaisesRegex(A.UltraTemporalPause, "allocation geometry"):
            torch.nonzero(values)
        self.assertEqual(self.controller.status()["retainedLogicalBytes"], before)

    def test_arity_mismatch_keeps_both_actual_outputs_charged_until_last_view_retires(self):
        self.main_grant(); values = self.device([[1., 4., 2.], [3., 2., 1.]])
        original = A._walk
        escaped = []

        def mismatch(value, **options):
            yield from original(value, **options)
            if (type(value) is tuple and len(value) == 2
                    and all(type(item) is torch.Tensor for item in value)):
                if value[0].device.type == "meta":
                    # Change only metadata arity; its unique-storage inventory stays exact.
                    yield value[0]
                    yield value[1]
                elif value[0].device.type == "mps":
                    escaped.extend(value)
                    # A borrowed input in the refused inventory must keep only
                    # its existing lease; it cannot pin the rejected batch.
                    yield values

        with A.UltraDeviceActivity(self.controller), patch.object(A, "_walk", mismatch):
            try:
                torch.max(values, dim=1)
            except RuntimeError as error:
                refusal = error
            else:
                self.fail("a real result with mismatched metadata arity must be refused")
        self.assertEqual(len(escaped), 2)
        self.assertTrue(all(self.controller.owns_storage(value) for value in escaped),
            "refusing publication must not release the still-live actual allocations")
        self.assertIsInstance(refusal, D.UltraDeviceCustodyError)
        self.assertIs(refusal.retirement_owner, self.controller)
        self.assertIn("output closure changed", str(refusal.operation_error))
        self.assertEqual(self.controller.status()["retainedLogicalBytes"], 48)

        traceback.clear_frames(refusal.__traceback__)
        traceback.clear_frames(refusal.operation_error.__traceback__)
        refusal.__traceback__ = refusal.operation_error.__traceback__ = None
        refusal.__cause__ = refusal.__context__ = None
        alias = escaped[-1][:]
        escaped.clear(); gc.collect(); self.controller.retry_cleanup()
        self.assertEqual(self.controller.status()["retainedLogicalBytes"], 48)
        del alias; gc.collect(); torch.mps.synchronize(); self.controller.retry_cleanup()
        self.assertEqual(self.controller.status()["retainedLogicalBytes"], 24)

    def test_source_tensor_factory_is_uploaded_under_native_custody_before_exposure(self):
        self.main_grant()
        with A.UltraDeviceActivity(self.controller):
            values = torch.tensor([[1., 2.], [3., 4.]], device="mps", requires_grad=True)
            self.assertTrue(self.controller.owns_storage(values))
            self.assertTrue(values.requires_grad)
        self.assertEqual(values.cpu().tolist(), [[1., 2.], [3., 4.]])

    def test_resource_callback_cannot_allocate_or_mutate_device_activity_reentrantly(self):
        self.main_grant(); values = self.device([1., 2.]); original = self.policy.reserve_ram
        def reserve(size, purpose):
            if purpose == "Ultra bounded aten output metadata":
                torch.empty((2,), device="mps")
            return original(size, purpose)
        with A.UltraDeviceActivity(self.controller), patch.object(self.policy, "reserve_ram", reserve):
            with self.assertRaisesRegex(RuntimeError, "recursively"):
                values + 1
        self.assertEqual(values.cpu().tolist(), [1., 2.])

    def test_source_factory_callback_cannot_bypass_dispatch_before_device_creation(self):
        self.main_grant(); values = self.device([1., 2.]); original = self.policy.reserve_ram
        def reserve(size, purpose):
            if purpose == "Ultra bounded aten output metadata":
                torch.tensor([7.], device="mps")
            return original(size, purpose)
        with A.UltraDeviceActivity(self.controller), patch.object(self.policy, "reserve_ram", reserve):
            with self.assertRaisesRegex(RuntimeError, "reenter"):
                values + 1

    def test_resource_callback_cannot_escape_modes_using_external_app_callback_suspension(self):
        self.main_grant(); values = self.device([1., 2.]); original = self.policy.reserve_ram
        with A.UltraDeviceActivity(self.controller) as activity:
            def reserve(size, purpose):
                if purpose == "Ultra bounded aten output metadata":
                    with activity.external_callback(): self.fail("resource callback escaped its guard")
                return original(size, purpose)
            with patch.object(self.policy, "reserve_ram", reserve), self.assertRaisesRegex(RuntimeError, "cannot suspend"):
                values + 1
            self.assertIs(A.current_device_activity(), activity)
            self.assertEqual((values + 2).cpu().tolist(), [3., 4.])

    def test_ultra_autograd_callback_thread_policy_restores_exact_prior_state_on_exception(self):
        self.main_grant()
        prior = torch.autograd.is_multithreading_enabled()
        with self.assertRaisesRegex(ValueError, "leave scope"):
            with A.UltraDeviceActivity(self.controller):
                self.assertFalse(torch.autograd.is_multithreading_enabled())
                with self.assertRaisesRegex(RuntimeError, "reenter"):
                    with A.UltraDeviceActivity(self.controller): pass
                self.assertFalse(torch.autograd.is_multithreading_enabled())
                raise ValueError("leave scope")
        self.assertEqual(torch.autograd.is_multithreading_enabled(), prior)
        with torch.autograd.set_multithreading_enabled(False):
            with A.UltraDeviceActivity(self.controller): self.assertFalse(torch.autograd.is_multithreading_enabled())
            self.assertFalse(torch.autograd.is_multithreading_enabled())
        self.assertEqual(torch.autograd.is_multithreading_enabled(), prior)

    def test_large_readback_and_unowned_inputs_are_not_silently_adopted(self):
        self.main_grant(); values = self.controller.empty((17000,), dtype=torch.float32, device="mps", purpose="bounded test source")
        with A.UltraDeviceActivity(self.controller), self.assertRaisesRegex(A.UltraTemporalPause, "readback"):
            values.cpu()
        unowned = torch.empty((1,), device="mps")
        with A.UltraDeviceActivity(self.controller), self.assertRaisesRegex(A.UltraTemporalPause, "unowned"):
            unowned + 1

    def test_explicit_role_worker_threads_receive_independent_activity_scope_state(self):
        self.main_grant(); inputs = self.device([1., 2.])
        with A.UltraDeviceActivity(self.controller) as parent:
            def run(offset):
                with parent.for_thread():
                    self.assertIsNot(A.current_device_activity(), parent)
                    result = torch.tanh(inputs + offset)
                    self.assertTrue(self.controller.owns_storage(result))
                    return result
            with ThreadPoolExecutor(max_workers=2) as executor:
                outputs = list(executor.map(run, (0., 1.)))
        self.assertEqual(len(outputs), 2)
        torch.testing.assert_close(outputs[0].cpu(), torch.tanh(torch.tensor([1., 2.])))

    def test_gain_and_norm_keep_real_device_forward_backward_activity_under_custody(self):
        self.main_grant()
        matrix = C.UltraConnectionMatrix.from_values(1, 3, [0, 0, 0], [1, 2, 3])
        for native_type in (V.UltraPackedGain, V.UltraRMSNorm):
            owner = T.UltraTorchMatrixOwner("activity-gain", matrix, resources=self.binding.hooks())
            reference = T.UltraTorchMatrixOwner("activity-reference", matrix)
            try:
                source = torch.tensor([[1., 2., 3.], [-1., 3., -2.]], requires_grad=True)
                expected = native_type(reference)(source); expected.sum().backward()
                inputs = self.device(source.detach().tolist()).requires_grad_(True)
                operator = native_type(owner)
                with self.assertRaisesRegex(A.UltraTemporalPause, "activity scope"):
                    operator(inputs)
                with A.UltraDeviceActivity(self.controller):
                    output = operator(inputs)
                    self.assertTrue(self.controller.owns_storage(output))
                    output.sum().backward()
                    self.assertTrue(self.controller.owns_storage(inputs.grad))
                torch.testing.assert_close(output.cpu(), expected.detach(), rtol=1e-5, atol=1e-6)
                torch.testing.assert_close(inputs.grad.cpu(), source.grad, rtol=1e-5, atol=1e-6)
            finally: owner.close(); reference.close()

    def test_scalar_uses_owned_device_trigger_instead_of_silently_executing_cpu(self):
        self.main_grant()
        matrix = C.UltraConnectionMatrix.from_values(1, 4, [1, -1, 1, -1], [2, 3, 4, 5])
        owner = T.UltraTorchMatrixOwner("activity-scalar", matrix, scale=.25, resources=self.binding.hooks())
        try:
            owner._buffers["_autograd_trigger"] = self.controller.from_cpu(torch.zeros((), dtype=torch.float32),
                device="mps", purpose="explicit scalar activity trigger").requires_grad_(True)
            scalar = V.UltraPackedScalar(owner, base=.1)
            with A.UltraDeviceActivity(self.controller):
                output = scalar()
                self.assertEqual(output.device.type, "mps"); self.assertTrue(self.controller.owns_storage(output))
                output.backward()
            torch.testing.assert_close(output.cpu(), torch.tanh(torch.tensor(.1 + .25 * (2 - 3 + 4 - 5))), rtol=1e-5, atol=1e-6)
        finally: owner.close()


@unittest.skipUnless(torch.backends.mps.is_available(), "actual MPS device is unavailable")
class CortexCases(unittest.TestCase):
    main_grant = fixture.DeviceStorageCases.main_grant

    def setUp(self):
        self.owners, self.regions, self.results = [], [], []
        fixture.DeviceStorageCases.setUp(self)

    def cleanup(self):
        for result in self.results: result.close()
        self.results.clear()
        for region in self.regions: region.close()
        self.regions.clear()
        for owner in self.owners: owner.close()
        self.owners.clear()
        fixture.DeviceStorageCases.cleanup(self)

    def region(self, identity, *, resources):
        projections = {}
        for source in X.CORTICAL_ROLES:
            for target in X.CORTICAL_ROLES:
                matrix = C.UltraConnectionMatrix.from_values(2, 2, [1] * 4, [1] * 4)
                owner = T.UltraTorchMatrixOwner(identity + ":" + source + ">" + target, matrix,
                    scale=.15, learning_rate=0, resources=resources)
                self.owners.append(owner); projections[source, target] = owner
        region = X.UltraTorchCorticalRegion(identity, projections, resources=resources, seed=7,
            coordination_enabled=True, coordination_workers=2)
        self.regions.append(region)
        return region

    def test_actual_six_role_device_activity_uses_owned_cursors_and_no_cpu_projection_fallback(self):
        self.main_grant()
        region = self.region("mps-role", resources=self.binding.hooks())
        reference = self.region("cpu-role", resources=None)
        cpu = torch.tensor([[[.1, .2]]])
        with torch.no_grad():
            expected = reference.sequence(cpu); self.results.append(expected)
        with A.UltraDeviceActivity(self.controller), torch.no_grad(), ExitStack() as forbidden:
            for owner in region.projection_owners:
                forbidden.enter_context(patch.object(owner.executor, "forward", side_effect=AssertionError("CPU projection fallback")))
            inputs = self.controller.from_cpu(cpu, device="mps", purpose="tiny six-role source")
            actual = region.sequence(inputs); self.results.append(actual)
            self.assertEqual(actual.output.device.type, "mps")
            self.assertTrue(self.controller.owns_storage(actual.output))
            self.assertEqual(actual.cursor.next_index, 1)
            self.assertEqual(actual.cursor._coordination.concurrency, 2)
            self.assertGreater(float(actual.cursor.states["IV"]["activity"].abs().sum().item()), 0.)
            for role in X.CORTICAL_ROLES:
                for state in actual.cursor.states[role].values():
                    self.assertTrue(self.controller.owns_storage(state))
        torch.testing.assert_close(actual.output.cpu(), expected.output, rtol=1e-4, atol=1e-5)

    def test_actual_cortical_backward_keeps_device_derivatives_and_bounded_canonical_credit_reads(self):
        self.main_grant()
        region = self.region("mps-gradient", resources=self.binding.hooks())
        # The real causal V readout first receives prior IV activity on the
        # second boundary. One token legitimately has a zero readout gradient.
        source = torch.tensor([[[.1, .2], [.2, .3]]])
        with A.UltraDeviceActivity(self.controller), ExitStack() as forbidden:
            for owner in region.projection_owners:
                forbidden.enter_context(patch.object(owner.executor, "forward", side_effect=AssertionError("CPU projection fallback")))
                forbidden.enter_context(patch.object(owner.executor, "input_gradient", side_effect=AssertionError("CPU adjoint fallback")))
            inputs = self.controller.from_cpu(source, device="mps", purpose="tiny differentiable cortical source").requires_grad_(True)
            with region.learning_wave() as wave:
                result = region.sequence(inputs, learning=wave); self.results.append(result)
                result.output.sum().backward()
                self.assertTrue(wave.seen)
                self.assertGreater(float(wave.gradients.abs().sum()), 0.)
                self.assertTrue(self.controller.owns_storage(inputs.grad))
            self.assertEqual(region.control_owner.revision, 1)
            self.assertEqual(result.cursor.next_index, 2)

    def test_mid_admission_refusal_leaves_cortical_frontier_history_and_canonical_state_unchanged(self):
        self.main_grant(); region = self.region("mps-pressure", resources=self.binding.hooks())
        with A.UltraDeviceActivity(self.controller), torch.no_grad():
            inputs = self.controller.from_cpu(torch.tensor([[[.1, .2]]]), device="mps", purpose="tiny refused cortical source")
            cursor = region.new_cursor("retry-same-input", 1, device="mps")
            before = {role: {name: id(value) for name, value in fields.items()} for role, fields in cursor.states.items()}
            binding = region.control_owner.signature()
            original, calls = self.controller._allocate_outputs, []
            def refuse(*args, **kwargs):
                calls.append(True)
                if len(calls) == 20: raise A.UltraTemporalPause("injected device candidate admission refusal")
                return original(*args, **kwargs)
            with patch.object(self.controller, "_allocate_outputs", refuse), self.assertRaisesRegex(A.UltraTemporalPause, "candidate admission"):
                region.sequence(inputs, cursor=cursor)
            self.assertEqual(len(calls), 20)
            self.assertEqual(cursor.next_index, 0); self.assertIsNone(cursor._coordination)
            self.assertEqual(before, {role: {name: id(value) for name, value in fields.items()} for role, fields in cursor.states.items()})
            self.assertEqual(binding, region.control_owner.signature())


@unittest.skipUnless(torch.backends.mps.is_available(), "actual MPS device is unavailable")
class TensorStateCases(unittest.TestCase):
    setUp = fixture.DeviceStorageCases.setUp
    cleanup = fixture.DeviceStorageCases.cleanup
    main_grant = fixture.DeviceStorageCases.main_grant

    def test_acceleration_off_uses_original_gather_before_any_optional_readback_qualification(self):
        self.main_grant()
        host = torch.arange(65545, dtype=torch.int32) * 2027718737
        source = self.controller.from_cpu(host.view(torch.float32), device="mps", purpose="actual aligned byte source")
        hooks = self.binding.hooks()
        with A.UltraDeviceActivity(self.controller):
            value, warmup = source[4:65541], source[4:16388]
            expected = host[4:65541].numpy().tobytes()
            with READ.freeze_device_tensors(hooks, (value, warmup)), READ.UltraDeviceReadWorkspace(hooks) as workspace:
                binding = workspace.binding(value)
                with workspace.admitted(), ExitStack() as qualification_fixture:
                    self.assertEqual(b"".join(workspace.chunks(warmup, binding=workspace.binding(warmup))), expected[:65536])
                    if not READ._DIRECT_READBACK_RUNTIME or sys.version_info[:3] != (3, 11, 9):
                        # Supply only the optional runtime qualification in an
                        # unpinned interpreter. Both byte paths below still run
                        # on real MPS with the original held source and window.
                        qualification_fixture.enter_context(patch.object(READ, "_DIRECT_READBACK_RUNTIME", True))
                        qualification_fixture.enter_context(patch.object(READ, "_direct_readback_clear", lambda *_: True))
                        qualification_fixture.enter_context(patch.object(READ, "sys", SimpleNamespace(
                            version_info=(3, 11, 9), gettrace=sys.gettrace, getprofile=sys.getprofile)))
                    workspace.offset_array[0] = -1
                    stream = workspace.chunks(value, binding=binding)
                    first = next(stream)
                    self.assertEqual(workspace.offset_array[0], -1)  # Warm On path uses the direct copy.
                    with (ACCELERATION.acceleration_scope(False),
                            patch.object(READ, "_direct_readback_clear", wraps=READ._direct_readback_clear) as direct,
                            patch.object(READ, "_bulk_gather_offsets", wraps=READ._bulk_gather_offsets) as bulk):
                        second = next(stream)
                        second_offset = workspace.offset_array[0]
                        self.assertEqual(first + second + b"".join(stream), expected)
                        optional_calls = direct.call_count, bulk.call_count
                        self.assertTrue(self.controller.storage_frozen(value))
                        self.assertEqual(workspace.binding(value), binding)
        self.assertFalse(self.controller.storage_frozen(value))
        del source, value, warmup
        self.assertEqual(optional_calls, (0, 0))
        self.assertEqual(second_offset, 65536 + 16)

    @unittest.skipUnless(sys.platform == "darwin" and sys.version_info[:2] == (3, 11)
        and torch.version.git_version == READ._DIRECT_READBACK_REVISION, "reviewed Metal byte-copy runtime is unavailable")
    def test_large_aligned_readback_keeps_exact_bytes_and_rechecks_mode_after_yield(self):
        self.main_grant()
        self.addCleanup(torch.mps.synchronize)
        words = torch.arange(65545, dtype=torch.int32) * 2027718737
        words[4:8] = torch.tensor([-2147483648, 0x7fc12345, 1, -0x00800000], dtype=torch.int32)
        source = self.controller.from_cpu(words.view(torch.float32), device="mps", purpose="actual aligned byte source")
        hooks = self.binding.hooks()
        from torch.overrides import TorchFunctionMode

        class BorrowedMode(TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                return func(*args, **(kwargs or {}))

        with A.UltraDeviceActivity(self.controller):
            value, warmup = source[4:65541], source[4:16388]
            expected = words[4:65541].numpy().tobytes()
            with READ.freeze_device_tensors(hooks, (value, warmup)), READ.UltraDeviceReadWorkspace(hooks) as workspace:
                binding, warmup_binding = workspace.binding(value), workspace.binding(warmup)
                with workspace.admitted():
                    self.assertEqual(b"".join(workspace.chunks(warmup, binding=warmup_binding)), expected[:65536])
                    workspace.offset_array[0] = -1
                    stream = workspace.chunks(value, binding=binding)
                    first = next(stream)
                    self.assertEqual(workspace.offset_array[0], -1)  # canonical direct copy ran
                    with BorrowedMode():
                        second = next(stream)
                    # The same stream now takes the original gather, retaining
                    # its actual non-zero storage base and command envelope.
                    self.assertEqual(workspace.offset_array[0], 65536 + 16)
                    old_profile = sys.getprofile()
                    def sensitive_profile(_frame, event, function):
                        if event == "c_call" and function in (sys.gettrace, sys.getprofile):
                            raise InterruptedError("introduced observer query in held readback")
                    try:
                        sys.setprofile(sensitive_profile)
                        third = next(stream)
                    finally: sys.setprofile(old_profile)
                    self.assertEqual(workspace.offset_array[0], 2 * 65536 + 16)
                    fourth, tail = tuple(stream)
                    self.assertEqual(len(tail), 4)
                    self.assertEqual(workspace.offset_array[0], 4 * 65536 + 16)
                    self.assertEqual(first + second + third + fourth + tail, expected)
                    self.assertTrue(self.controller.storage_frozen(value))
                    self.assertEqual(workspace.binding(value), binding)
        self.assertFalse(self.controller.storage_frozen(value))

    @unittest.skipUnless(sys.platform == "darwin" and READ._GATHER_EMBED_MODULE is not None,
        "reviewed Metal shader source bridge is unavailable")
    def test_modified_shader_embedder_cannot_enable_direct_readback(self):
        self.main_grant()
        cpu = torch.arange(65536, dtype=torch.float32)
        value = self.controller.from_cpu(cpu, device="mps", purpose="actual custom gather control")
        original = READ._DIRECT_EMBED

        def changed(lines, *args):
            # Returning the global to its original value during compilation
            # cannot give a custom-produced library the original receipt.
            READ._GATHER_EMBED_MODULE._embed_headers = original
            return original([line.replace("source[offsets[index]]", "uchar(source[offsets[index]] ^ 1)")
                for line in lines], *args)

        hooks = self.binding.hooks()
        with patch.object(READ, "_LIBRARY", None), patch.object(READ, "_DIRECT_GATHER_LIBRARY", None), \
                patch.object(READ, "_DIRECT_GATHER_READY", None), patch.object(READ._GATHER_EMBED_MODULE, "_embed_headers", changed), \
                A.UltraDeviceActivity(self.controller), READ.freeze_device_tensors(hooks, (value,)), \
                READ.UltraDeviceReadWorkspace(hooks) as workspace:
            with workspace.admitted():
                output = b"".join(workspace.chunks(value, binding=workspace.binding(value)))
                self.assertEqual(output, bytes(byte ^ 1 for byte in cpu.numpy().tobytes()))
                self.assertIsNone(READ._DIRECT_GATHER_LIBRARY)
                self.assertIsNone(READ._DIRECT_GATHER_READY)

    @unittest.skipUnless(sys.platform == "darwin" and sys.version_info[:2] == (3, 11)
        and torch.version.git_version == READ._DIRECT_READBACK_REVISION, "reviewed Metal byte-copy runtime is unavailable")
    def test_packed_byte_and_index_readbacks_preserve_raw_bytes_alignment_and_tails(self):
        self.main_grant()
        hooks = self.binding.hooks()
        with A.UltraDeviceActivity(self.controller):
            for dtype, width, start, step, direct in (
                    (torch.uint8, 1, 4, 1, True), (torch.int64, 8, 3, 1, True),
                    (torch.uint8, 1, 1, 1, False), (torch.uint8, 1, 4, 2, False)):
                with self.subTest(dtype=dtype, start=start, step=step):
                    count = 4 * 65536 // width + 1
                    host = (torch.arange(start + count * step, dtype=torch.int64) * 2506993).to(dtype=dtype)
                    base = self.controller.from_cpu(host, device="mps", purpose="actual packed checkpoint input")
                    value = base[start:start + count * step:step]
                    warmup = base[:128]
                    expected = host[start:start + count * step:step].contiguous().numpy().tobytes()
                    with READ.freeze_device_tensors(hooks, (value, warmup)), READ.UltraDeviceReadWorkspace(hooks) as workspace:
                        with workspace.admitted():
                            list(workspace.chunks(warmup, binding=workspace.binding(warmup)))
                            workspace.offset_array[0] = -1
                            chunks = workspace.chunks(value, binding=workspace.binding(value))
                            first = next(chunks)
                            self.assertEqual(workspace.offset_array[0] == -1, direct)
                            rest = tuple(chunks)
                            self.assertEqual(tuple(map(len, rest)), (65536, 65536, 65536, width))
                            self.assertEqual(first + b"".join(rest), expected)
                            self.assertEqual(workspace.offset_array[0], start * width + 4 * 65536 * step)
                    self.assertFalse(self.controller.storage_frozen(value))

    @unittest.skipUnless(READ._DIRECT_READBACK_RUNTIME and sys.version_info[:3] == (3, 11, 9),
        "requires the reviewed CPython array-prefill runtime")
    def test_large_gather_offsets_keep_original_bytes_and_late_profile_path(self):
        self.main_grant()
        hooks = self.binding.hooks()
        with A.UltraDeviceActivity(self.controller):
            for dtype, width, start, stride in ((torch.uint8, 1, 1, 1), (torch.uint8, 1, 4, 2),
                    (torch.float16, 2, 3, 2), (torch.float32, 4, 4, 3), (torch.int64, 8, 3, 2)):
                with self.subTest(dtype=dtype, start=start, stride=stride):
                    elements = 65536 // width
                    needed = 2 * elements + 17
                    host = (torch.arange(start + needed * stride, dtype=torch.int64) * 239).to(dtype)
                    source = self.controller.from_cpu(host, device="mps", purpose="actual gather-only raw view")
                    value = source[start:start + needed * stride:stride]
                    expected = host[start:start + needed * stride:stride].contiguous().numpy().tobytes()
                    used = []
                    original = READ._bulk_gather_offsets

                    def observe(target, *args):
                        length = original(target, *args)
                        if length is not None: used.append((length, target[0], target[length - 1]))
                        return length

                    def no_new_offsets(frame, event, _arg):
                        if event == "call" and frame.f_code is observe.__code__:
                            raise InterruptedError("late observer must remain in the literal gather lane")

                    with (READ.freeze_device_tensors(hooks, (value,)), READ.UltraDeviceReadWorkspace(hooks) as workspace,
                            workspace.admitted(), patch.object(READ, "_bulk_gather_offsets", observe)):
                        gc.collect()
                        stream = workspace.chunks(value, binding=workspace.binding(value))
                        first = next(stream)
                        self.assertEqual(used, [(65536, start * width,
                            (start + (elements - 1) * stride) * width + width - 1)])
                        profile = sys.getprofile()
                        try:
                            sys.setprofile(no_new_offsets)
                            second = next(stream)
                        finally:
                            sys.setprofile(profile)
                        self.assertEqual(workspace.offset_array[0], (start + elements * stride) * width)
                        self.assertEqual(first + second + b"".join(stream), expected)
                        self.assertEqual(len(used), 1)  # The 17-element tail remains literal.
                    self.assertFalse(self.controller.storage_frozen(value))

    @unittest.skipUnless(READ._DIRECT_READBACK_RUNTIME and sys.version_info[:3] == (3, 11, 9),
        "requires the reviewed CPython array-prefill runtime")
    def test_row_gather_offsets_match_original_chunks_and_late_profile_path(self):
        self.main_grant()
        hooks = self.binding.hooks()
        cases = (
            (torch.float32, 4, (65, 1031), lambda data: data[:, 3:-6]),
            (torch.uint8, 1, (513, 513), lambda data: data[:, 1::2]),
            (torch.float16, 2, (129, 1025), lambda data: data[:, 1::2]),
            (torch.int64, 8, (4, 34, 259), lambda data: data[:, 1:-1, :].transpose(1, 2)),
            (torch.float32, 4, (3, 29, 16, 131), lambda data: data[:, ::2, :, :]),
        )
        with A.UltraDeviceActivity(self.controller):
            for dtype, width, dimensions, view in cases:
                with self.subTest(dtype=dtype, dimensions=dimensions):
                    size = 1
                    for dimension in dimensions: size *= dimension
                    host = ((torch.arange(size, dtype=torch.int64) * 239) % 60101).to(dtype).reshape(dimensions)
                    source = self.controller.from_cpu(host, device="mps", purpose="actual row-gather source")
                    value = view(source)
                    self.assertFalse(value.is_contiguous())
                    expected = view(host).contiguous().numpy().tobytes()
                    used = []
                    original = READ._bulk_gather_offsets

                    def observe(target, *args):
                        length = original(target, *args)
                        if length is not None:
                            used.append((length, target[0], target[length - 1]))
                        return length

                    def original_offset(ordinal):
                        result = value.storage_offset()
                        for dimension, stride in zip(reversed(value.shape), reversed(value.stride())):
                            ordinal, coordinate = divmod(ordinal, dimension)
                            result += coordinate * stride
                        return result * width

                    def no_new_offsets(frame, event, _arg):
                        if event == "call" and frame.f_code is observe.__code__:
                            raise InterruptedError("late profiler must remain in the literal row-gather lane")

                    with (READ.freeze_device_tensors(hooks, (value,)), READ.UltraDeviceReadWorkspace(hooks) as workspace,
                            workspace.admitted(), patch.object(READ, "_bulk_gather_offsets", observe)):
                        gc.collect()
                        stream = workspace.chunks(value, binding=workspace.binding(value))
                        first = next(stream)
                        elements = 65536 // width
                        self.assertEqual(used, [(65536, original_offset(0), original_offset(elements - 1) + width - 1)])
                        profile = sys.getprofile()
                        try:
                            sys.setprofile(no_new_offsets)
                            second = next(stream)
                        finally:
                            sys.setprofile(profile)
                        self.assertEqual(workspace.offset_array[0], original_offset(elements))
                        self.assertEqual(len(used), 1)
                        self.assertEqual(first + second + b"".join(stream), expected)
                    self.assertFalse(self.controller.storage_frozen(value))

    @unittest.skipUnless(READ._DIRECT_READBACK_RUNTIME and sys.version_info[:3] == (3, 11, 9),
        "requires the reviewed CPython array-prefill runtime")
    def test_row_gather_offsets_refuse_before_modifying_original_offset_array(self):
        from array import array
        target = array("q", [-1]) * 65536
        gc.collect()
        self.assertIsNone(READ._bulk_gather_offsets(target, (8192, 3), (9, 1), 1, 4, 0, 24576, 16384, 294912))
        # Several valid rows fit before the first out-of-range one. The
        # optional scratch must never leak those partial addresses.
        self.assertIsNone(READ._bulk_gather_offsets(target, (1024, 257), (260, 1), 2, 4, 0, 263168, 16384, 4096))
        self.assertEqual(target, array("q", [-1]) * 65536)

    def test_actual_strided_gpu_byte_stream_and_safe_store_byte_source_match_cpu_canonical_layout(self):
        self.main_grant(); cpu = torch.arange(39, dtype=torch.float32).reshape(3, 13)
        base = self.controller.from_cpu(cpu, device="mps", purpose="tiny retained state source")
        with A.UltraDeviceActivity(self.controller):
            value = base[:, 1::2]
            with READ.UltraDeviceTensorRead(value, self.binding.hooks(), chunk_bytes=64) as reader:
                expected = cpu[:, 1::2].contiguous().numpy().tobytes()
                self.assertEqual(b"".join(reader.chunks()), expected)
                store = STORE.UltraStateStore(self.directory.resolve() / "gpu-byte-stream", "tiny-gpu-state")
                pointer = store.save({"header": reader.header, "data": reader.byte_source()}, 1)
                loaded = store.load(pointer, lazy=False)
                self.assertEqual(loaded["data"], expected)
                self.assertEqual(loaded["header"]["shape"], (3, 6))

    def test_all_family_fence_blocks_data_alias_writes_during_first_read_admission(self):
        self.main_grant()
        first = self.controller.from_cpu(torch.tensor([1., 2.]), device="mps", purpose="first frozen activity")
        second = self.controller.from_cpu(torch.tensor([3., 4.]), device="mps", purpose="second frozen activity")
        original = self.policy.reserve_ram
        def mutate(size, purpose):
            if purpose == "Ultra bounded owned Tensor byte/readback window": second.data.add_(1)
            return original(size, purpose)
        with A.UltraDeviceActivity(self.controller), READ.freeze_device_tensors(self.binding.hooks(), (first, second)):
            with patch.object(self.policy, "reserve_ram", mutate), self.assertRaisesRegex(RuntimeError, "frozen Ultra device source"):
                with READ.UltraDeviceTensorRead(first, self.binding.hooks(), chunk_bytes=64): pass
            self.assertTrue(self.controller.storage_frozen(first)); self.assertTrue(self.controller.storage_frozen(second))
        self.assertFalse(self.controller.storage_frozen(first)); self.assertFalse(self.controller.storage_frozen(second))
        self.assertEqual(second.cpu().tolist(), [3., 4.])

    def test_reader_requires_owned_scope_and_rejects_expired_byte_source(self):
        self.main_grant(); value = self.controller.from_cpu(torch.tensor([1.]), device="mps", purpose="held byte source")
        with self.assertRaisesRegex(A.UltraTemporalPause, "activity scope"):
            with READ.UltraDeviceTensorRead(value, self.binding.hooks()): pass
        with A.UltraDeviceActivity(self.controller):
            with READ.UltraDeviceTensorRead(value, self.binding.hooks(), chunk_bytes=64) as reader:
                source = reader.byte_source()
            with self.assertRaisesRegex(RuntimeError, "held activity/read boundary"):
                list(source.iter_chunks())

    def test_reader_admission_reentry_and_premature_stream_close_are_refused(self):
        self.main_grant(); value = self.controller.from_cpu(torch.arange(33, dtype=torch.float32), device="mps", purpose="retry-safe source bytes")
        reader = READ.UltraDeviceTensorRead(value, self.binding.hooks(), chunk_bytes=64)
        original, calls = self.policy.reserve_ram, []
        def reenter(size, purpose):
            if purpose == "Ultra bounded owned Tensor byte/readback window":
                with self.assertRaisesRegex(RuntimeError, "reenter"):
                    reader.__enter__()
                calls.append(True)
            return original(size, purpose)
        with A.UltraDeviceActivity(self.controller), patch.object(self.policy, "reserve_ram", reenter):
            reader.__enter__()
            stream = reader.chunks(); self.assertEqual(len(next(stream)), 64)
            with self.assertRaisesRegex(RuntimeError, "active Ultra device byte-stream"):
                reader.__exit__(None, None, None)
            self.assertTrue(reader.active); self.assertTrue(self.controller.storage_frozen(value))
            stream.close(); reader.__exit__(None, None, None)
            self.assertFalse(reader.active); self.assertFalse(self.controller.storage_frozen(value))
        self.assertEqual(calls, [True])

    def test_failed_read_window_release_stays_owned_for_exact_retry(self):
        self.main_grant(); value = self.controller.from_cpu(torch.tensor([1.]), device="mps", purpose="retained read-cleanup source")
        original, pending = self.binding.reserve_ram, []
        class FailOnce:
            def __init__(self, lease): self.lease, self.failed = lease, False
            def release(self):
                if not self.failed:
                    self.failed = True; raise OSError("read window release failed atomically")
                self.lease.release()
        def reserve(size, purpose):
            lease = original(size, purpose)
            if purpose == "Ultra bounded owned Tensor byte/readback window":
                pending.append(size); return FailOnce(lease)
            return lease
        resources = RESOURCES.ResourceHooks(reserve, device_allocator=self.binding.device_allocator)
        reader = READ.UltraDeviceTensorRead(value, resources, chunk_bytes=64)
        before = self.ledger.status()["ramEscrowBytes"]
        with A.UltraDeviceActivity(self.controller):
            with self.assertRaisesRegex(OSError, "release failed") as raised:
                with reader: pass
            self.assertIs(raised.exception.retirement_owner, reader)
            self.assertFalse(reader.active); self.assertFalse(self.controller.storage_frozen(value))
            self.assertEqual(len(reader._retired), 1)
            self.assertEqual(self.ledger.status()["ramEscrowBytes"], before + pending[0])
            reader.retry_cleanup()
            self.assertFalse(reader._retired); self.assertEqual(self.ledger.status()["ramEscrowBytes"], before)

    def test_shared_workspace_final_digest_has_no_resource_or_allocation_callbacks(self):
        self.main_grant(); cpu = torch.arange(65, dtype=torch.float32).reshape(5, 13)
        base = self.controller.from_cpu(cpu, device="mps", purpose="small held workspace source")
        resources = self.binding.hooks()
        with A.UltraDeviceActivity(self.controller):
            value = base[:, 1::2]
            expected = cpu[:, 1::2].contiguous().numpy().tobytes()
            with READ.freeze_device_tensors(resources, (base, value)):
                with READ.UltraDeviceReadWorkspace(resources, chunk_bytes=64) as workspace:
                    binding = workspace.binding(value)
                    with workspace.admitted(), ExitStack() as stack:
                        for target, name in ((self.policy, "reserve_ram"), (self.controller, "_allocate"),
                                (self.controller, "_allocate_outputs"), (self.controller, "empty"),
                                (self.controller, "from_cpu")):
                            stack.enter_context(patch.object(target, name, side_effect=AssertionError("new admission during final CAS")))
                        self.assertEqual(b"".join(workspace.chunks(value, binding=binding)), expected)
                        self.assertEqual(workspace.digest(value, binding=binding), hashlib.sha256(expected).hexdigest())
                        source = workspace.byte_source(value, binding=binding)
                        self.assertEqual(b"".join(source.iter_chunks()), expected)
                        self.assertEqual(workspace.header(value)["shape"], (5, 6))
                        store = STORE.UltraStateStore(self.directory.resolve() / "held-gpu-workspace", "held-byte-source")
                        pointer = store.save({"data": source}, 1)
                        self.assertEqual(store.load(pointer, lazy=False)["data"], expected)
                        self.assertEqual(workspace.digest(value, binding=binding), hashlib.sha256(expected).hexdigest())
                    with self.assertRaisesRegex(RuntimeError, "held workspace"):
                        list(source.iter_chunks())

    def test_shared_workspace_refuses_unfenced_sources_nested_streams_and_premature_close(self):
        self.main_grant(); value = self.controller.from_cpu(torch.arange(35, dtype=torch.float32),
            device="mps", purpose="shared streaming source")
        resources = self.binding.hooks()
        with A.UltraDeviceActivity(self.controller), READ.UltraDeviceReadWorkspace(resources, chunk_bytes=64) as workspace:
            binding = workspace.binding(value)
            with workspace.admitted():
                with self.assertRaisesRegex(RuntimeError, "all-source fence"):
                    workspace.digest(value, binding=binding)
            with READ.freeze_device_tensors(resources, (value,)), workspace.admitted():
                stream = workspace.chunks(value, binding=binding); self.assertEqual(len(next(stream)), 64)
                with self.assertRaisesRegex(RuntimeError, "shared device readback stream"):
                    workspace.digest(value, binding=binding)
                with self.assertRaisesRegex(RuntimeError, "cannot close"):
                    workspace.__exit__(None, None, None)
                with self.assertRaisesRegex(RuntimeError, "reenter"):
                    with workspace.admitted(): pass
                stream.close()
                self.assertEqual(len(b"".join(workspace.chunks(value, binding=binding))), 140)

    def test_command_window_foreign_close_cannot_corrupt_held_envelope_and_body_failure_retires(self):
        self.main_grant()
        with A.UltraDeviceActivity(self.controller):
            with self.assertRaisesRegex(ValueError, "trusted read failed"):
                with self.controller.command_window("mps", purpose="inert held command fault") as window:
                    with ThreadPoolExecutor(max_workers=1) as executor:
                        failure = executor.submit(window.__exit__, None, None, None)
                        with self.assertRaisesRegex(RuntimeError, "cannot transfer"): failure.result()
                    self.assertTrue(window.active); self.assertTrue(self.controller._busy)
                    window.execute(lambda _device: None)
                    raise ValueError("trusted read failed")
            self.assertFalse(self.controller._busy); self.assertFalse(window.active)
            with self.assertRaisesRegex(RuntimeError, "close twice"): window.__exit__(None, None, None)

    def test_shared_workspace_scratch_release_fault_remains_owned_and_retryable(self):
        self.main_grant(); original, pending = self.binding.reserve_ram, []
        class FailOnce:
            def __init__(self, lease): self.lease, self.failed = lease, False
            def release(self):
                if not self.failed:
                    self.failed = True; raise OSError("held workspace scratch release failed")
                self.lease.release()
        def reserve(size, purpose):
            lease = original(size, purpose)
            if purpose == "Ultra persistent device readback/CAS workspace":
                pending.append(size); return FailOnce(lease)
            return lease
        resources = RESOURCES.ResourceHooks(reserve, device_allocator=self.binding.device_allocator)
        workspace = READ.UltraDeviceReadWorkspace(resources, chunk_bytes=64)
        with A.UltraDeviceActivity(self.controller):
            with self.assertRaisesRegex(OSError, "scratch release failed") as raised:
                with workspace: pass
            self.assertIs(raised.exception.retirement_owner, workspace)
            self.assertFalse(workspace.active); self.assertEqual(len(workspace._retired), 1)
            self.assertEqual(self.ledger.status()["ramEscrowBytes"] - self.controller.status()["retainedUnifiedAllocatorRamBytes"], pending[0])
            workspace.retry_cleanup(); self.assertFalse(workspace._retired)

    def test_command_window_lost_commit_ack_retains_pending_custody_until_retry(self):
        self.main_grant(); original = self.ledger.bind_device
        def lost(token, **options):
            original(token, **options); raise OSError("held command acknowledgement lost")
        with A.UltraDeviceActivity(self.controller):
            with patch.object(self.ledger, "bind_device", lost), self.assertRaises(D.UltraDeviceCustodyError) as raised:
                with self.controller.command_window("mps", purpose="held command cleanup fault") as window:
                    window.execute(lambda _device: None)
            self.assertIs(raised.exception.retirement_owner, self.controller)
            self.assertFalse(window.active); self.assertFalse(self.controller._busy)
            self.assertEqual(self.controller.status()["retainedStorageLifetimes"], 1)
            self.controller.retry_cleanup()
            self.assertEqual(self.controller.status()["retainedStorageLifetimes"], 0)

    def test_two_prepared_gpu_source_families_share_one_final_window_and_callback_free_reads(self):
        self.main_grant(); resources = self.binding.hooks()
        first = self.controller.from_cpu(torch.arange(12, dtype=torch.float32), device="mps", purpose="first addressed GPU family")
        second = self.controller.from_cpu(torch.arange(7, dtype=torch.int64), device="mps", purpose="second addressed GPU family")
        records = ((("accepted", "state"), first),)
        other = ((("host", "state"), second),)
        with A.UltraDeviceActivity(self.controller), READ.freeze_device_tensors(resources, (first, second)):
            with READ.UltraDeviceTensorFamily(resources, records, chunk_bytes=64) as a, \
                    READ.UltraDeviceTensorFamily(resources, other, chunk_bytes=64) as b:
                a.assert_closure(records); b.assert_closure(other)
                with a.hold_validation_window():
                    original = self.controller.current_command_window()
                    with b.hold_validation_window():
                        self.assertIs(b.workspace._window, original)
                        with patch.object(self.policy, "reserve_ram", side_effect=AssertionError("final validation admission")):
                            self.assertEqual(a.digest(first), hashlib.sha256(torch.arange(12, dtype=torch.float32).numpy().tobytes()).hexdigest())
                            self.assertEqual(b.digest(second), hashlib.sha256(torch.arange(7, dtype=torch.int64).numpy().tobytes()).hexdigest())
                    self.assertIs(self.controller.current_command_window(), original)
                # Owner-scoped final window survives short context exit, so
                # post-Store validation never needs a fresh admission.
                self.assertIs(self.controller.current_command_window(), original)
                with self.assertRaisesRegex(RuntimeError, "closure changed"):
                    a.assert_closure(())
            self.assertIsNone(self.controller.current_command_window())

    def test_addressed_gpu_family_streams_store_bytes_and_rejects_expired_or_omitted_leaf(self):
        self.main_grant(); resources = self.binding.hooks()
        value = self.controller.from_cpu(torch.arange(18, dtype=torch.float32).reshape(3, 6), device="mps", purpose="addressed state payload")
        with A.UltraDeviceActivity(self.controller):
            records = ((("capsule", "state"), value[:, 1::2]),)
            family = READ.UltraDeviceTensorFamily(resources, records, chunk_bytes=64)
            with family:
                record = family.tensor_record(records[0][1])
                store = STORE.UltraStateStore(self.directory.resolve() / "addressed-state", "addressed-family")
                pointer = store.save(record, 0)
                expected = torch.arange(18, dtype=torch.float32).reshape(3, 6)[:, 1::2].contiguous().numpy().tobytes()
                self.assertEqual(store.load(pointer, lazy=False)["data"], expected)
                family.assert_closure(records)
            with self.assertRaisesRegex(RuntimeError, "held exact family"):
                list(record["data"].iter_chunks())

    def test_retained_encoded_gpu_byte_source_does_not_keep_closed_capture_tensor_alive(self):
        self.main_grant(); resources = self.binding.hooks()
        def capture():
            with A.UltraDeviceActivity(self.controller):
                value = self.controller.from_cpu(torch.ones(2), device="mps", purpose="captured-only GPU payload")
                reference = weakref.ref(value)
                with READ.UltraDeviceTensorFamily(resources, ((("captured",), value),), chunk_bytes=64) as family:
                    record = family.tensor_record(value)
                return reference, record
        reference, encoded = capture()
        gc.collect()
        self.assertIsNone(reference())
        with self.assertRaisesRegex(RuntimeError, "held exact family"):
            list(encoded["data"].iter_chunks())

    def test_idle_frozen_family_rebinds_only_same_allocator_thread_between_actual_app_slices(self):
        self.main_grant(); resources = self.binding.hooks()
        value = self.controller.from_cpu(torch.ones(2), device="mps", purpose="cross-slice frozen source")
        family = READ.UltraDeviceTensorFamily(resources, ((("pending", "source"), value),), chunk_bytes=64)
        with A.UltraDeviceActivity(self.controller): family.__enter__()
        try:
            with self.assertRaisesRegex(RuntimeError, "owner or thread"):
                with family.validation_window(): pass
            with A.UltraDeviceActivity(self.controller) as second:
                with family.validation_window():
                    self.assertEqual(family.digest(value), hashlib.sha256(torch.ones(2).numpy().tobytes()).hexdigest())
                self.assertIs(family.workspace.scope, second)
                with ThreadPoolExecutor(max_workers=1) as executor:
                    def foreign():
                        with A.UltraDeviceActivity(self.controller):
                            with family.validation_window(): pass
                    with self.assertRaisesRegex(RuntimeError, "owner or thread"): executor.submit(foreign).result()
                with family.hold_validation_window(): pass
            with A.UltraDeviceActivity(self.controller):
                with self.assertRaisesRegex(RuntimeError, "active device source"):
                    with family.validation_window(): pass
            self.assertTrue(self.controller.storage_frozen(value))
        finally: family.retry_cleanup()
        self.assertFalse(self.controller.storage_frozen(value))

    def test_family_failed_workspace_retirement_retains_fence_and_blocks_new_capture(self):
        self.main_grant(); original = self.binding.reserve_ram
        value = self.controller.from_cpu(torch.ones(2), device="mps", purpose="failed addressed workspace source")
        class FailOnce:
            def __init__(self, lease): self.lease, self.failed = lease, False
            def release(self):
                if not self.failed:
                    self.failed = True; raise OSError("addressed workspace retirement failed")
                self.lease.release()
        def reserve(size, purpose):
            lease = original(size, purpose)
            return FailOnce(lease) if purpose == "Ultra persistent device readback/CAS workspace" else lease
        resources = RESOURCES.ResourceHooks(reserve, device_allocator=self.binding.device_allocator)
        family = READ.UltraDeviceTensorFamily(resources, ((("accepted", "source"), value),), chunk_bytes=64)
        with A.UltraDeviceActivity(self.controller):
            family.__enter__(); original_fence = family._fence
            try:
                with self.assertRaisesRegex(OSError, "retirement failed") as raised:
                    family.__exit__(None, None, None)
                self.assertIs(raised.exception.retirement_owner, family)
                self.assertTrue(self.controller.storage_frozen(value))
                with self.assertRaisesRegex(RuntimeError, "awaiting cleanup"):
                    family.__enter__()
                family.retry_cleanup()
                self.assertFalse(self.controller.storage_frozen(value))
                self.assertIsNone(family.workspace)
            finally:
                family.retry_cleanup()
                # Also release the original fence if the regressed reentry
                # path overwrote it before this assertion failed.
                original_fence.__exit__(None, None, None)

    def test_family_lost_final_window_ack_retains_custody_until_retry(self):
        self.main_grant(); resources = self.binding.hooks()
        value = self.controller.from_cpu(torch.ones(2), device="mps", purpose="lost addressed final acknowledgement")
        original = self.ledger.bind_device
        def lost(token, **options):
            original(token, **options); raise OSError("addressed final acknowledgement lost")
        family = READ.UltraDeviceTensorFamily(resources, ((("accepted", "source"), value),), chunk_bytes=64)
        with A.UltraDeviceActivity(self.controller):
            family.__enter__(); original_fence = family._fence
            try:
                with family.hold_validation_window():
                    self.assertEqual(family.digest(value), hashlib.sha256(torch.ones(2).numpy().tobytes()).hexdigest())
                with patch.object(self.ledger, "bind_device", lost), self.assertRaises(D.UltraDeviceCustodyError) as raised:
                    family.__exit__(None, None, None)
                self.assertIs(raised.exception.retirement_owner, family)
                self.assertIs(family._device_retirement, self.controller)
                self.assertTrue(self.controller.storage_frozen(value))
                with self.assertRaisesRegex(RuntimeError, "awaiting cleanup"):
                    family.__enter__()
                with self.assertRaises(D.UltraDeviceCustodyError):
                    family.__exit__(None, None, None)
                self.assertTrue(self.controller.storage_frozen(value))
                family.retry_cleanup()
                self.assertFalse(self.controller.storage_frozen(value))
                self.assertIsNone(family._device_retirement)
            finally:
                family.retry_cleanup()
                original_fence.__exit__(None, None, None)

    def test_final_window_ack_callback_cannot_execute_prepared_source_commands(self):
        self.main_grant(); resources = self.binding.hooks()
        value = self.controller.from_cpu(torch.ones(2), device="mps", purpose="callback fenced final source")
        family = READ.UltraDeviceTensorFamily(resources, ((("accepted", "source"), value),), chunk_bytes=64)
        original, observed = self.ledger.bind_device, []
        def acknowledge(token, **options):
            with self.assertRaisesRegex(RuntimeError, "held workspace"):
                family.digest(value)
            with self.assertRaisesRegex(RuntimeError, "held native window"):
                window.execute(lambda _device: self.fail("an ACK callback executed a native command"))
            observed.append(True)
            return original(token, **options)
        with A.UltraDeviceActivity(self.controller):
            family.__enter__()
            try:
                with family.hold_validation_window():
                    window = self.controller.current_command_window()
                with patch.object(self.ledger, "bind_device", acknowledge):
                    family.__exit__(None, None, None)
                self.assertEqual(observed, [True])
            finally: family.retry_cleanup()


if __name__ == "__main__": unittest.main()
