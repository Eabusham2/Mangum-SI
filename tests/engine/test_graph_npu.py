"""Constructor-free integrated NPU contracts; no vendor hardware or brain.

Small NumPy/Torch CPU tensors exercise exact digit math. Vendor sessions are
inert adapters, not physical-device qualification or performance evidence.
"""
import ast
import contextvars
import importlib
from pathlib import Path
import sys
import threading
import types
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "_omni_graph_npu_component"
if PACKAGE not in sys.modules:
    package = types.ModuleType(PACKAGE)
    package.__path__ = [str(ROOT / "engine/omni_core")]
    sys.modules[PACKAGE] = package
G = importlib.import_module(PACKAGE + ".graph_npu")
P = importlib.import_module(PACKAGE + ".graph_npu_projection")
N = importlib.import_module(PACKAGE + ".packed_native_kernel")
ACCEL = importlib.import_module(PACKAGE + ".acceleration")


class Lease:
    def __init__(self): self.released = 0
    def release(self): self.released += 1
    def __enter__(self): return self
    def __exit__(self, *_args): self.release()


class DigitSession:
    runtime, version, provider = "component-simulation", "1", "simulated-NPU"
    def __init__(self): self.calls, self.closed = 0, False
    def run(self, left, right):
        self.calls += 1
        return (left.astype(np.float16) @ right.astype(np.float16)).astype(np.float16)
    def close(self): self.closed = True


class GraphNpuContracts(unittest.TestCase):
    def tearDown(self): G.close_graph_npu_runtimes()

    def runtime(self):
        runtime = G.GraphNpuRuntime("graphnpu:intel:0", DigitSession(), Lease())
        runtime.qualify()
        self.addCleanup(runtime.close)
        return runtime

    def budget(self, **patches):
        return {"enabled": True, "capacityMeasured": True, "ceilingBytes": 128 * 1024 * 1024,
            "remainingBytes": 128 * 1024 * 1024, **patches}

    def test_qualification_clock_is_used_only_when_diagnostics_are_requested(self):
        with patch.object(G.time, "perf_counter_ns", side_effect=AssertionError("unrequested timing")):
            runtime = self.runtime()
            ordinary = runtime.require()
        self.assertIsNone(ordinary.elapsed_ns)
        self.assertTrue(ordinary.exact_integer_digits)

        with patch.object(G.time, "perf_counter_ns", side_effect=(100, 235)) as clock:
            measured = runtime.qualify(measure_elapsed=True)
        self.assertEqual(clock.call_count, 2)
        self.assertEqual(measured.elapsed_ns, 135)
        self.assertTrue(measured.exact_integer_digits)
        self.assertEqual(measured.operations, ordinary.operations)

    def test_exact_signed_projection_spans_odd_tiles_without_a_dense_parameter_shadow(self):
        runtime = self.runtime()
        values = ((np.arange(11 * 23).reshape(11, 23) * 29) % 256 - 128).astype(np.int8)
        weights = ((np.arange(13 * 23).reshape(13, 23) * 17) % 53 - 26).astype(np.int8)
        calls = []
        def coefficients(row, count, column, columns):
            calls.append((count, columns))
            return weights[row:row + count, column:column + columns]
        before = weights.copy()
        output = G.project_i8(runtime, values, coefficients, width=23, rows=13)
        np.testing.assert_array_equal(output, values.astype(np.int64) @ weights.astype(np.int64).T)
        np.testing.assert_array_equal(weights, before)
        self.assertTrue(all(max(item) <= G.TILE for item in calls))
        self.assertGreater(runtime.session.calls, 4)

    def test_unqualified_runtime_bad_digits_and_changed_numeric_outputs_are_rejected(self):
        runtime = G.GraphNpuRuntime("graphnpu:intel:0", DigitSession(), Lease())
        with self.assertRaisesRegex(G.GraphNpuUnavailable, "qualification"):
            G.project_i8(runtime, np.ones((1, 1), np.int8), lambda *_args: np.ones((1, 1), np.int8), width=1, rows=1)
        runtime.qualify()
        invalid = np.full((8, 8), 4, np.int8)
        with self.assertRaises(ValueError): runtime.digit_tile(invalid, invalid)
        runtime.session.run = lambda *_args: np.full((8, 8), 0.25, np.float16)
        with self.assertRaises(G.GraphNpuUnavailable): runtime.digit_tile(np.ones((8, 8), np.int8), np.ones((8, 8), np.int8))
        runtime.close()

    def test_cancelled_projection_cannot_return_a_partial_result(self):
        runtime = self.runtime()
        with self.assertRaises(InterruptedError):
            G.project_i8(runtime, np.ones((1, 1), np.int8), lambda *_args: np.ones((1, 1), np.int8), width=1, rows=1, cancelled=lambda: True)

    def test_zero_dimensions_and_int64_overflow_bounds_are_explicit(self):
        runtime = self.runtime()
        self.assertEqual(G.project_i8(runtime, np.zeros((2, 0), np.int8), lambda *_args: self.fail("must not read weights"), width=0, rows=3).shape, (2, 3))
        with self.assertRaises(ValueError):
            G.project_i8(runtime, np.ones((1, 1), np.float32), lambda *_args: None, width=1, rows=1)
        with self.assertRaises(ValueError):
            G.project_i8(runtime, np.ones((1, 1), np.int8), lambda *_args: np.full((1, 1), 27, np.int8), width=1, rows=1)

    def test_plain_discovery_does_not_compile_or_claim_physical_memory(self):
        observed = [("graphnpu:intel:0", "openvino", "NPU", "Intel NPU")]
        with patch.object(G, "_observed_devices", return_value=observed), patch.object(G, "_OpenVinoSession") as factory:
            row = G.discover_graph_npus()[0]
        factory.assert_not_called()
        self.assertFalse(row["nativeComputeSupported"])
        self.assertEqual(row["nativeComputeArchitectures"], [])
        self.assertTrue(row["projectionOnly"])
        self.assertFalse(row["tensorStorageSupported"])
        self.assertEqual(row["memoryGroupId"], "ram:system")
        self.assertIsNone(row["totalBytes"])

    def test_qualification_requires_admission_and_releases_failed_session(self):
        observed = [("graphnpu:intel:0", "openvino", "NPU", "Intel NPU")]
        lease, session = Lease(), DigitSession()
        session.run = lambda *_args: np.zeros((8, 8), np.float16)
        policy = types.SimpleNamespace(reserve_ram=Mock(return_value=lease))
        with patch.object(G, "_observed_devices", return_value=observed), patch.object(G, "_OpenVinoSession", return_value=session):
            row = G.discover_graph_npus(measure=True, policy=policy)[0]
        self.assertFalse(row["nativeComputeSupported"])
        self.assertEqual(lease.released, 1)
        self.assertTrue(session.closed)
        self.assertEqual(G._RUNTIMES, {})
        with self.assertRaises(G.GraphNpuUnavailable): G.get_graph_npu_runtime("graphnpu:intel:0", qualify=True)

    def test_successful_process_receipt_is_projection_only_and_retains_compilation_lease(self):
        observed = [("graphnpu:intel:0", "openvino", "NPU", "Intel NPU")]
        lease, session = Lease(), DigitSession()
        policy = types.SimpleNamespace(reserve_ram=Mock(return_value=lease))
        with patch.object(G, "_observed_devices", return_value=observed), patch.object(G, "_OpenVinoSession", return_value=session):
            row = G.discover_graph_npus(measure=True, policy=policy)[0]
        self.assertTrue(row["nativeComputeSupported"])
        self.assertEqual(row["nativeComputeArchitectures"], ["standard16"])
        self.assertEqual(lease.released, 0)
        self.assertIs(G.get_graph_npu_runtime(row["executionDevice"], policy=policy).session, session)
        G.close_graph_npu_runtimes()
        self.assertEqual(lease.released, 1)
        self.assertEqual(G.discover_graph_npus.__name__, "discover_graph_npus")

    def test_each_rcc_owner_has_its_own_session_lease_and_targeted_cleanup(self):
        observed = [("graphnpu:intel:0", "openvino", "NPU", "Intel NPU")]
        first_lease, second_lease = Lease(), Lease()
        first = types.SimpleNamespace(reserve_ram=Mock(return_value=first_lease))
        second = types.SimpleNamespace(reserve_ram=Mock(return_value=second_lease))
        with patch.object(G, "_observed_devices", return_value=observed), patch.object(G, "_OpenVinoSession", side_effect=lambda *_args: DigitSession()):
            a = G.get_graph_npu_runtime("graphnpu:intel:0", policy=first, qualify=True)
            b = G.get_graph_npu_runtime("graphnpu:intel:0", policy=second, qualify=True)
            self.assertIsNot(a, b)
            self.assertEqual(len(G._RUNTIMES), 2)
            G.close_graph_npu_runtimes(policy=first)
            self.assertEqual(first_lease.released, 1)
            self.assertEqual(second_lease.released, 0)
            self.assertIs(G.get_graph_npu_runtime("graphnpu:intel:0", policy=second), b)
            with self.assertRaises(G.GraphNpuUnavailable): G.get_graph_npu_runtime("graphnpu:intel:0", policy=first)

    def test_failed_cleanup_keeps_its_exact_original_lease_for_retry(self):
        runtime = self.runtime()
        lease = runtime.lease
        runtime.session.close = Mock(side_effect=[RuntimeError("not retired"), None])
        with self.assertRaisesRegex(RuntimeError, "not retired"): runtime.close()
        self.assertIs(runtime.lease, lease)
        self.assertEqual(lease.released, 0)
        self.assertTrue(runtime.closing)
        with self.assertRaises(G.GraphNpuUnavailable): runtime.qualify()
        with self.assertRaises(G.GraphNpuUnavailable): runtime.digit_tile(np.ones((8, 8), np.int8), np.ones((8, 8), np.int8))
        runtime.close()
        self.assertEqual(lease.released, 1)

    def test_concurrent_close_waits_for_inference_and_qualification_and_cannot_republish_receipt(self):
        for operation in ("inference", "qualification"):
            with self.subTest(operation=operation):
                runtime = self.runtime()
                entered, release, attempted, done = (threading.Event() for _ in range(4))
                inner = threading.RLock()
                class TrackedLock:
                    def __enter__(self):
                        if threading.current_thread().name == "graph-close": attempted.set()
                        inner.acquire()
                        return self
                    def __exit__(self, *_args): inner.release()
                runtime.lock = TrackedLock()
                original = runtime.session.run
                original_close = runtime.session.close
                def blocking(left, right):
                    entered.set()
                    if not release.wait(5): raise AssertionError("test did not release simulated inference")
                    return original(left, right)
                runtime.session.run = blocking
                retired = Mock(side_effect=original_close)
                runtime.session.close = retired
                failures = []
                def work():
                    try:
                        if operation == "qualification": runtime.qualify()
                        else: runtime.digit_tile(np.ones((8, 8), np.int8), np.ones((8, 8), np.int8))
                    except BaseException as error: failures.append(error)
                def close():
                    try: runtime.close()
                    except BaseException as error: failures.append(error)
                    finally: done.set()
                worker = threading.Thread(target=work, name="graph-work", daemon=True)
                closer = threading.Thread(target=close, name="graph-close", daemon=True)
                worker.start()
                try:
                    self.assertTrue(entered.wait(5))
                    closer.start()
                    self.assertTrue(attempted.wait(5))
                    self.assertFalse(done.is_set())
                    retired.assert_not_called()
                    self.assertEqual(runtime.lease.released, 0)
                finally:
                    release.set()
                    worker.join(5)
                    if closer.ident is not None: closer.join(5)
                self.assertFalse(worker.is_alive())
                self.assertFalse(closer.is_alive())
                self.assertEqual(failures, [])
                self.assertTrue(runtime.closed)
                self.assertIsNone(runtime.receipt)
                retired.assert_called_once()
                with self.assertRaises(G.GraphNpuUnavailable): runtime.require()

    def test_reentrant_retirement_cannot_republish_qualification(self):
        runtime = G.GraphNpuRuntime("graphnpu:intel:0", DigitSession(), Lease())
        original = runtime.session.run
        def retiring(left, right):
            result = original(left, right)
            runtime.close()
            return result
        runtime.session.run = retiring
        with self.assertRaises(G.GraphNpuUnavailable): runtime.qualify()
        self.assertTrue(runtime.closed)
        self.assertIsNone(runtime.receipt)

    def test_failed_requalification_cannot_leave_an_old_qualified_receipt(self):
        runtime = self.runtime()
        runtime.session.run = lambda *_args: np.zeros((8, 8), np.float16)
        with self.assertRaises(G.GraphNpuUnavailable): runtime.qualify()
        self.assertIsNone(runtime.receipt)
        with self.assertRaises(G.GraphNpuUnavailable): runtime.require()

    def test_failed_qualification_retirement_is_registered_for_exact_owner_retry(self):
        observed = [("graphnpu:intel:0", "openvino", "NPU", "Intel NPU")]
        lease, session = Lease(), DigitSession()
        session.run = lambda *_args: np.zeros((8, 8), np.float16)
        session.close = Mock(side_effect=[RuntimeError("release ACK unknown"), None])
        policy = types.SimpleNamespace(reserve_ram=Mock(return_value=lease))
        with patch.object(G, "_observed_devices", return_value=observed), patch.object(G, "_OpenVinoSession", return_value=session):
            with self.assertRaisesRegex(RuntimeError, "ACK unknown"):
                G.get_graph_npu_runtime("graphnpu:intel:0", policy=policy, qualify=True)
        self.assertEqual(lease.released, 0)
        self.assertEqual(len(G._RUNTIMES), 1)
        with self.assertRaises(G.GraphNpuUnavailable): G.get_graph_npu_runtime("graphnpu:intel:0", policy=policy)
        G.close_graph_npu_runtimes(policy=policy)
        self.assertEqual(lease.released, 1)
        self.assertEqual(G._RUNTIMES, {})

    def test_standard_seam_uses_original_packed_bytes_and_current_shared_ram_budget(self):
        runtime = self.runtime()
        activity = torch.tensor([[-128, -3, 127, 1, 0]], dtype=torch.int8)
        signs = torch.tensor([[0b00011000, 1], [0b01000110, 2]], dtype=torch.uint8)
        states = torch.tensor([[0, 1, 2, 3, 4], [15, 14, 13, 12, 11]], dtype=torch.uint8)
        lease = Lease()
        manager = types.SimpleNamespace(settings={"allocations": [{"deviceId": "graphnpu:intel:0", "enabled": True}]},
            topology=lambda: {"devices": [{"id": "graphnpu:intel:0", "executionDevice": "graphnpu:intel:0", "projectionOnly": True}]},
            device_budget=Mock(return_value=self.budget()))
        policy = types.SimpleNamespace(device_resources=manager, status=Mock(return_value={}), require_device=Mock(), reserve_ram=Mock(return_value=lease))
        owner = types.SimpleNamespace(_native_core_pager=types.SimpleNamespace(shared_resource_policy=policy))
        packed_forward_i8 = N._ORIGINAL_STANDARD_I8_OPERATOR
        with patch.object(P, "get_graph_npu_runtime", return_value=runtime):
            result = P.maybe_graph_npu_projection(packed_forward_i8, activity, signs, states, 5, 2, owner)
        weights = np.array([[-1, 2, 0, -4, 0], [16, 0, -14, 0, 12]], dtype=np.int64)
        np.testing.assert_array_equal(result.numpy(), activity.numpy().astype(np.int64) @ weights.T)
        self.assertEqual(result.device.type, "cpu")
        self.assertEqual(result.dtype, torch.int64)
        policy.require_device.assert_called_once()
        self.assertEqual(lease.released, 1)

    def test_gradient_non_i8_and_unselected_paths_stay_ordinary_cpu(self):
        activity = torch.ones((1, 1), dtype=torch.int8)
        manager = types.SimpleNamespace(settings={"allocations": []}, topology=Mock(side_effect=AssertionError("should not inspect")))
        owner = types.SimpleNamespace(_native_core_pager=types.SimpleNamespace(shared_resource_policy=types.SimpleNamespace(device_resources=manager)))
        def packed_forward_i8(*_args, **_kwargs): return torch.tensor([[123]], dtype=torch.int64)
        with patch.object(P, "get_graph_npu_runtime") as factory:
            self.assertIsNone(P.maybe_graph_npu_projection(packed_forward_i8, activity, None, None, 1, 1, owner, transpose=True))
        factory.assert_not_called()
        source = (ROOT / "engine/omni_core/model.py").read_text()
        tree = ast.parse(source)
        function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_native_packed_projection")
        namespace = {"__package__": PACKAGE, "torch": torch, "acceleration_enabled": ACCEL.acceleration_enabled}
        exec(compile(ast.Module(body=[function], type_ignores=[]), "inert_projection_seam", "exec"), namespace)
        with patch.object(P, "maybe_graph_npu_projection") as bridge:
            output = namespace["_native_packed_projection"](packed_forward_i8, activity, None, None, 1, 1, owner)
        self.assertEqual(output.item(), 123)
        bridge.assert_not_called()
        manager.topology.assert_not_called()

    def test_model_hook_requires_measured_npu_selection_and_never_launches_directly_after_decline(self):
        source = (ROOT / "engine/omni_core/model.py").read_text()
        function = next(node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef) and node.name == "_native_packed_projection")
        namespace = {"__package__": PACKAGE, "torch": torch, "acceleration_enabled": ACCEL.acceleration_enabled}
        exec(compile(ast.Module(body=[function], type_ignores=[]), "inert_projection_seam", "exec"), namespace)
        manager = types.SimpleNamespace(settings={"allocations": [{"deviceId": "graphnpu:intel:0", "enabled": True}]})
        policy = types.SimpleNamespace(device_resources=manager)
        owner = types.SimpleNamespace(_native_core_pager=types.SimpleNamespace(shared_resource_policy=policy))
        original = Mock(return_value=torch.tensor([[11]], dtype=torch.int64), __name__="packed_forward_i8")
        activity = torch.ones((1, 1), dtype=torch.int8)
        cooperation = importlib.import_module(PACKAGE + ".cooperative_projection")
        standard = importlib.import_module(PACKAGE + ".standard_measured_projection")
        for automatic in (False, True):
            policy._cooperative_projection_auto = automatic
            original.reset_mock()
            with (patch.object(P, "maybe_graph_npu_projection") as direct,
                    patch.object(standard, "maybe_standard_measured_projection", return_value=None),
                    patch.object(cooperation, "maybe_cooperative_projection",
                        side_effect=[torch.tensor([[19]], dtype=torch.int64), None]) as measured):
                hook = namespace["_native_packed_projection"]
                self.assertEqual(hook(original, activity, None, None, 1, 1, owner).item(), 19)
                original.assert_not_called()
                self.assertEqual(hook(original, activity, None, None, 1, 1, owner).item(), 11)
                original.assert_called_once()
                with ACCEL.acceleration_scope(False):
                    self.assertEqual(hook(original, activity, None, None, 1, 1, owner).item(), 11)
            self.assertEqual(measured.call_count, 2)
            direct.assert_not_called()
            self.assertEqual(original.call_count, 2)

    def test_only_exact_faster_measured_graph_npu_can_replace_the_ordinary_projection(self):
        cooperation = importlib.import_module(PACKAGE + ".cooperative_projection")
        graph = "graphnpu:intel:0"
        row = {"executionDevice": graph, "backend": "intel", "projectionOnly": True}
        activity = torch.ones((1, 4), dtype=torch.int8)
        signs = torch.zeros((2, 1), dtype=torch.uint8)
        reference = torch.tensor([[7, 9]], dtype=torch.int64)
        for exact, graph_ns, expected in ((False, 100, "cpu"), (True, 2000, "cpu"), (True, 100, graph)):
            with self.subTest(exact=exact, graph_ns=graph_ns):
                clock = [0]
                manager = types.SimpleNamespace(settings={})
                policy = types.SimpleNamespace(reserve_ram=lambda *_: Lease())
                owner = type("InertProjectionOwner", (), {})()
                controller = cooperation._Controller(policy)
                self.addCleanup(controller.close)

                def run(plan, _axis, *_args):
                    on_npu = any(device == graph for device, _first, _end in plan)
                    clock[0] += graph_ns if on_npu else 1000
                    return reference.clone() if exact or not on_npu else reference + 1

                runner = types.SimpleNamespace(row=row, qualify=lambda *_: None, close=lambda: None)
                function = lambda *_args: reference.clone()
                with (patch.object(cooperation, "_GraphRunner", return_value=runner),
                        patch.object(controller, "_identity", return_value=(("current",), [row])),
                        patch.object(controller, "_run", side_effect=run),
                        patch.object(cooperation.time, "perf_counter_ns", side_effect=lambda: clock[0])):
                    output = controller.execute(function, activity, signs, None, 4, 2, owner, manager, lambda: False)
                self.assertTrue(torch.equal(output, reference))
                self.assertEqual(controller.last["selectedDevices"], [expected])

    def test_selected_device_denial_never_executes_or_substitutes_cpu(self):
        runtime = self.runtime()
        calls = runtime.session.calls
        manager = types.SimpleNamespace(settings={"allocations": [{"deviceId": "graphnpu:intel:0", "enabled": True}]},
            topology=lambda: {"devices": [{"id": "graphnpu:intel:0", "executionDevice": "graphnpu:intel:0", "projectionOnly": True}]},
            device_budget=Mock(return_value=self.budget()))
        policy = types.SimpleNamespace(device_resources=manager, status=Mock(return_value={}), require_device=Mock(side_effect=RuntimeError("current allocation denied")), reserve_ram=Mock())
        owner = types.SimpleNamespace(_native_core_pager=types.SimpleNamespace(shared_resource_policy=policy))
        packed_forward_i8 = N._ORIGINAL_STANDARD_I8_OPERATOR
        with patch.object(P, "get_graph_npu_runtime", return_value=runtime):
            with self.assertRaisesRegex(RuntimeError, "allocation denied"):
                P.maybe_graph_npu_projection(packed_forward_i8, torch.ones((1, 1), dtype=torch.int8), None, None, 1, 1, owner)
        self.assertEqual(runtime.session.calls, calls)
        policy.reserve_ram.assert_not_called()

    def test_selected_missing_topology_never_silently_substitutes_cpu(self):
        manager = types.SimpleNamespace(settings={"allocations": [{"deviceId": "graphnpu:intel:0", "enabled": True}]},
            topology=lambda: {"devices": []})
        policy = types.SimpleNamespace(device_resources=manager)
        owner = types.SimpleNamespace(_native_core_pager=types.SimpleNamespace(shared_resource_policy=policy))
        packed_forward_i8 = N._ORIGINAL_STANDARD_I8_OPERATOR
        with patch.object(P, "get_graph_npu_runtime") as factory:
            with self.assertRaisesRegex(G.GraphNpuUnavailable, "CPU substitution"):
                P.maybe_graph_npu_projection(packed_forward_i8, torch.ones((1, 1), dtype=torch.int8), None, None, 1, 1, owner)
        factory.assert_not_called()

    def test_explicit_selected_device_order_is_retained_instead_of_topology_order(self):
        runtime = self.runtime()
        identities = ["graphnpu:intel:0", "graphnpu:amd:0"]
        manager = types.SimpleNamespace(settings={"allocations": [{"deviceId": identity, "enabled": True} for identity in identities]},
            topology=lambda: {"devices": [{"id": identity, "executionDevice": identity, "projectionOnly": True} for identity in reversed(identities)]},
            device_budget=Mock(return_value=self.budget()))
        policy = types.SimpleNamespace(device_resources=manager, status=Mock(return_value={}), require_device=Mock(), reserve_ram=lambda *_args: Lease())
        owner = types.SimpleNamespace(_native_core_pager=types.SimpleNamespace(shared_resource_policy=policy))
        packed_forward_i8 = N._ORIGINAL_STANDARD_I8_OPERATOR
        with patch.object(P, "get_graph_npu_runtime", return_value=runtime) as factory:
            P.maybe_graph_npu_projection(packed_forward_i8, torch.ones((1, 1), dtype=torch.int8),
                torch.ones((1, 1), dtype=torch.uint8), None, 1, 1, owner)
        self.assertEqual(factory.call_args.args[0], identities[0])

    def test_graph_card_cache_ceiling_is_checked_before_vendor_compilation(self):
        from _omni_graph_npu_component.offload import NeuralStateResourcePause
        manager = types.SimpleNamespace(settings={"allocations": [{"deviceId": "graphnpu:intel:0", "enabled": True}]},
            topology=lambda: {"devices": [{"id": "graphnpu:intel:0", "executionDevice": "graphnpu:intel:0", "projectionOnly": True}]},
            device_budget=Mock(return_value=self.budget(ceilingBytes=G.COMPILATION_RAM_BYTES - 1)))
        policy = types.SimpleNamespace(device_resources=manager, status=Mock(return_value={}), require_device=Mock(), reserve_ram=Mock())
        owner = types.SimpleNamespace(_native_core_pager=types.SimpleNamespace(shared_resource_policy=policy))
        packed_forward_i8 = N._ORIGINAL_STANDARD_I8_OPERATOR
        with patch.object(P, "get_graph_npu_runtime") as factory:
            with self.assertRaisesRegex(NeuralStateResourcePause, "selected shared-RAM budget"):
                P.maybe_graph_npu_projection(packed_forward_i8, torch.ones((1, 1), dtype=torch.int8), None, None, 1, 1, owner)
        factory.assert_not_called()
        policy.require_device.assert_not_called()
        policy.reserve_ram.assert_not_called()
        policy.status.assert_called_once_with(fresh_memory_sample=True)

    def test_retained_graph_cache_is_not_charged_to_global_remaining_ram_twice(self):
        runtime = self.runtime()
        manager = types.SimpleNamespace(settings={"allocations": [{"deviceId": "graphnpu:intel:0", "enabled": True}]},
            topology=lambda: {"devices": [{"id": "graphnpu:intel:0", "executionDevice": "graphnpu:intel:0", "projectionOnly": True}]},
            device_budget=Mock(return_value=self.budget(ceilingBytes=G.COMPILATION_RAM_BYTES + 1024 * 1024, remainingBytes=1024 * 1024)))
        policy = types.SimpleNamespace(device_resources=manager, status=Mock(return_value={}), require_device=Mock(), reserve_ram=lambda *_args: Lease())
        owner = types.SimpleNamespace(_native_core_pager=types.SimpleNamespace(shared_resource_policy=policy))
        packed_forward_i8 = N._ORIGINAL_STANDARD_I8_OPERATOR
        with patch.object(P, "get_graph_npu_runtime", return_value=runtime):
            result = P.maybe_graph_npu_projection(packed_forward_i8, torch.ones((1, 1), dtype=torch.int8),
                torch.ones((1, 1), dtype=torch.uint8), None, 1, 1, owner)
        self.assertEqual(result.item(), 0)
        self.assertLess(policy.require_device.call_args.args[1], G.COMPILATION_RAM_BYTES)

    def test_exact_projection_rejects_wrong_shape_and_nonfinite_runtime_output(self):
        runtime = self.runtime()
        left = np.ones((8, 8), dtype=np.int8)
        for value in (np.full((8, 8), np.nan), np.zeros((1, 1)), np.full((8, 8), 73)):
            runtime.session.run = lambda *_args, value=value: value
            with self.assertRaises(G.GraphNpuUnavailable): runtime.digit_tile(left, left)

    def test_cancellation_uses_only_the_current_matching_brain_policy_scope(self):
        active = contextvars.ContextVar("inert_active_cancellation", default=None)
        module = types.ModuleType(PACKAGE + ".working_attention_paging")
        module._ACTIVE_CANCELLATION = active
        policy = types.SimpleNamespace()
        with patch.dict(sys.modules, {module.__name__: module}):
            cancelled = P._projection_cancelled(policy)
            self.assertFalse(cancelled())
            other = types.SimpleNamespace(resource_policy=object())
            marker = active.set((other, lambda: True))
            try: self.assertFalse(cancelled())
            finally: active.reset(marker)
            own = types.SimpleNamespace(resource_policy=policy)
            marker = active.set((own, lambda: True))
            try: self.assertTrue(cancelled())
            finally: active.reset(marker)

    def test_openvino_compiles_two_runtime_operands_on_npu_only_and_checks_execution_devices(self):
        class Request:
            def infer(self, values): self.result = values[0] @ values[1]
            def get_output_tensor(self, _index): return types.SimpleNamespace(data=self.result)
        request = Request()
        compiled = types.SimpleNamespace(create_infer_request=lambda: request,
            get_property=Mock(return_value=["NPU.0"]))
        core = types.SimpleNamespace(available_devices=["NPU.0"], get_property=lambda *_args: "Intel NPU",
            compile_model=Mock(return_value=compiled))
        ops = types.SimpleNamespace(parameter=lambda *args, **kw: (args, kw), matmul=lambda *args: args)
        module = types.SimpleNamespace(__version__="test", Core=lambda: core, opset13=ops, Model=lambda *args: args)
        session = G._OpenVinoSession("NPU.0", module=module)
        self.assertEqual(core.compile_model.call_args.args[1], "NPU.0")
        self.assertEqual(core.compile_model.call_args.args[2], {"PERF_COUNT": False})
        result = session.run(np.ones((8, 8), np.int8), np.ones((8, 8), np.int8))
        np.testing.assert_array_equal(result, np.full((8, 8), 8))
        compiled.get_property.return_value = ["CPU"]
        with self.assertRaises(G.GraphNpuUnavailable): session.run(np.ones((8, 8), np.int8), np.ones((8, 8), np.int8))

    def test_onnx_vendor_sessions_disable_both_partition_and_python_fallback(self):
        for vendor, provider in (("amd", "VitisAIExecutionProvider"), ("qualcomm", "QNNExecutionProvider")):
            with self.subTest(vendor=vendor):
                options = types.SimpleNamespace(add_session_config_entry=Mock())
                session = types.SimpleNamespace(disable_fallback=Mock(), get_providers=lambda: [provider, "CPUExecutionProvider"],
                    run=Mock(return_value=[np.full((8, 8), 136, dtype=np.uint16) if vendor == "qualcomm" else np.full((8, 8), 8, dtype=np.float32)]))
                factory = Mock(return_value=session)
                module = types.SimpleNamespace(__version__="test", get_available_providers=lambda: [provider], SessionOptions=lambda: options,
                    ExecutionMode=types.SimpleNamespace(ORT_SEQUENTIAL=1), GraphOptimizationLevel=types.SimpleNamespace(ORT_DISABLE_ALL=0), InferenceSession=factory)
                helper = types.SimpleNamespace(make_tensor_value_info=lambda *args: args, make_tensor=lambda *args: args,
                    make_node=lambda *args, **kwargs: (args, kwargs), make_graph=lambda *args, **kwargs: (args, kwargs),
                    make_model=lambda *args, **kwargs: types.SimpleNamespace(SerializeToString=lambda: b"inert stateless graph"), make_opsetid=lambda *args: args)
                onnx = types.SimpleNamespace(helper=helper, TensorProto=types.SimpleNamespace(UINT8=2, UINT16=4, FLOAT=1))
                adapter = G._OrtSession(vendor, module=module, onnx_module=onnx)
                options.add_session_config_entry.assert_called_once_with("session.disable_cpu_ep_fallback", "1")
                session.disable_fallback.assert_called_once()
                self.assertEqual(factory.call_args.kwargs["providers"], [provider])
                output = adapter.run(np.ones((8, 8), np.int8), np.ones((8, 8), np.int8))
                np.testing.assert_array_equal(output, np.full((8, 8), 8))


if __name__ == "__main__": unittest.main()
