"""Closed CPU operator/seam and simulated placement checks, never brains."""
import ast
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from functools import partial
import importlib
import os
from pathlib import Path
import sys
import tempfile
import threading
import typing
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch


PACKAGE = "_standard_measured_operator_tests"
package = ModuleType(PACKAGE)
package.__path__ = [str(Path(__file__).resolve().parents[2] / "engine/omni_core")]
sys.modules[PACKAGE] = package
S = importlib.import_module(PACKAGE + ".standard_measured_projection")
N = importlib.import_module(PACKAGE + ".packed_native_kernel")
ACCEL = importlib.import_module(PACKAGE + ".acceleration")


class Lease:
    def __enter__(self): return self
    def __exit__(self, *_): pass
    def release(self): pass


def fixture(rows=5, width=13, batch=3, dtype=torch.float32):
    codes = (torch.arange(rows * width).reshape(rows, width) * 7 % 3).to(torch.uint8)
    signs = torch.full((rows, (width + 3) // 4), 0x55, dtype=torch.uint8)
    for column in range(width):
        shift = column % 4 * 2
        signs[:, column // 4] = (signs[:, column // 4] & (255 ^ (3 << shift))) | (codes[:, column] << shift)
    state = (torch.arange(rows * width).reshape(rows, width) * 11 % 256).to(torch.uint8)
    a = ((torch.arange(batch * width).reshape(batch, width) * .125) - 3).to(dtype)
    return a, signs, state


def policy_fixture():
    rows = [{"id": "mps:0", "backend": "mps", "executionDevice": "mps", "kind": "gpu",
             "memoryGroupId": "ram:system", "totalBytes": 1 << 30, "unifiedMemory": True},
            {"id": "xpu:opaque", "backend": "xpu", "executionDevice": "xpu:0", "kind": "gpu",
             "memoryGroupId": "physical:xpu", "totalBytes": 1 << 30, "unifiedMemory": False}]
    manager = SimpleNamespace(settings={"allocations": [{"deviceId": row["id"], "enabled": True} for row in rows]},
                              topology=Mock(return_value={"devices": rows}))
    policy = SimpleNamespace(device_resources=manager, _cooperative_projection_auto=True,
        shared_resource_owner_id="owner", shared_ledger=SimpleNamespace(device_grant=lambda *_: {"ceiling": 1 << 30}),
        reserve_ram=lambda *_: Lease())
    owner = torch.nn.Module()
    owner._native_core_pager = SimpleNamespace(shared_resource_policy=policy, mutation_revision=0)
    return policy, owner


class FakeFloatingRunner:
    def __init__(self, policy, row): self.row, self.closed = dict(row), False
    def project(self, a, s, t, width, rows, *, transpose, accumulator, cancelled):
        return S._float_math(a, s, t, width, rows, transpose=transpose, accumulator=accumulator, cancelled=cancelled)
    def close(self): self.closed = True


class StandardMeasuredTests(unittest.TestCase):
    @torch.no_grad()
    def test_cpu_home_standard_compares_the_confirmed_exact_cuda_family_kernel(self):
        cooperative = importlib.import_module(PACKAGE + ".cooperative_projection")
        for variant, launched, exact, native_ns, chosen in (
                ("native-packed", True, True, 20, "native-packed"),
                ("native-packed", True, True, 900, "torch"),
                ("native-packed", False, True, 20, "torch"),
                ("native-packed", True, False, 20, "torch"),
                ("vulkan-linux", True, True, 20, "vulkan-linux")):
            with self.subTest(variant=variant, launched=launched, exact=exact, native_ns=native_ns):
                policy, owner = policy_fixture()
                row = {"id": "cuda:fixture", "executionDevice": "cuda:0", "backend": "cuda", "kind": "gpu",
                       "memoryGroupId": "cuda:fixture", "totalBytes": 1 << 30, "unifiedMemory": False}
                policy.device_resources.topology.return_value = {"devices": [row]}
                policy.device_resources.settings["allocations"] = [{"deviceId": row["id"], "enabled": True}]
                policy.reserve_ram = lambda *_args, **_kwargs: Lease()
                adapter = S._StandardSearch(policy)
                self.addCleanup(adapter.close)
                policy._standard_measured_projection = adapter
                clock, dispatches, native_available = [0], [], [launched]
                native_error = [None]
                a = torch.tensor([[-128, 127, -1, 3, 5]], dtype=torch.int8)
                s = torch.tensor([[0x92, 0x54]], dtype=torch.uint8)
                t = torch.tensor([[0, 1, 15, 7, 0xF3]], dtype=torch.uint8)
                expected = torch.tensor([[-378]], dtype=torch.int64)

                def qualify(runner, _function, identity, _cancelled):
                    if runner.receipt is None or runner.receipt.identity != identity:
                        runner.receipt = cooperative._GpuReceipt(identity)
                    runner._native_kernel_qualified = True
                    runner._native_implementation = variant

                def simulate_transport(runner, function, activity, signs, states, width, rows, cancelled,
                                       *, implementation=None):
                    cooperative._check(cancelled)
                    mode = implementation or runner._execution_mode
                    dispatches.append(mode)
                    if mode == variant and native_error[0] is not None:
                        raise native_error[0]
                    runner._last_native_executed = mode == variant and native_available[0]
                    clock[0] += native_ns if mode == variant else 600
                    output = function(activity, signs, states, width, rows, validate_reserved=False)
                    return output + 1 if mode == variant and not exact else output

                search = adapter.search.execute
                adapter.search.clock_ns = lambda: clock[0]

                def time_cpu_incumbent(**trial):
                    run = trial["run"]

                    def timed(plan, axis, stop):
                        output = run(plan, axis, stop)
                        if plan[0][0] == "cpu":
                            clock[0] += 1000
                        return output

                    return search(**{**trial, "run": timed})

                with patch.object(S._GpuRunner, "qualify", qualify), \
                        patch.object(S._GpuRunner, "execute", simulate_transport), \
                        patch.object(adapter.search, "execute", side_effect=time_cpu_incumbent), \
                        patch.object(cooperative.time, "perf_counter_ns", side_effect=(0, 1000, 1000, 1600,
                            1600, 1600 + native_ns, 1600 + native_ns, 2200 + native_ns)):
                    self.assertTrue(torch.equal(S.maybe_standard_measured_projection(N.packed_forward_i8,
                        a, s, t, 5, 1, owner), expected))
                    self.assertEqual(adapter.last["selectedDevices"], ["cuda:0"])
                    self.assertEqual(dispatches[:2], ["torch", variant])
                    dispatches.clear()
                    self.assertTrue(torch.equal(S.maybe_standard_measured_projection(N.packed_forward_i8,
                        a, s, t, 5, 1, owner), expected))
                    self.assertEqual(dispatches, [chosen])
                    dispatches.clear()
                    if chosen == variant:
                        unsettled = RuntimeError("fixture native retirement has no acknowledgement")
                        unsettled.retirement_owner = object()
                        unsettled.status = {"memoryPressure": True}
                        native_error[0] = unsettled
                        with self.assertRaises(RuntimeError) as blocked:
                            S.maybe_standard_measured_projection(N.packed_forward_i8, a, s, t, 5, 1, owner)
                        self.assertIs(blocked.exception, unsettled)
                        self.assertEqual(dispatches, [variant])
                        dispatches.clear()
                        native_error[0] = None
                        native_available[0] = False
                        self.assertTrue(torch.equal(S.maybe_standard_measured_projection(N.packed_forward_i8,
                            a, s, t, 5, 1, owner), expected))
                        self.assertTrue(adapter.last["cachedRouteUnavailable"])
                        self.assertEqual(dispatches.count(variant), 1)
                        dispatches.clear()
                    with ACCEL.acceleration_scope(False):
                        self.assertIsNone(S.maybe_standard_measured_projection(N.packed_forward_i8,
                            a, s, t, 5, 1, owner))
                        self.assertTrue(torch.equal(N.packed_forward_i8(a, s, t, 5, 1, validate_reserved=False), expected))
                    self.assertEqual(dispatches, [])

    @torch.no_grad()
    def test_fitted_graph_npu_replays_exact_receipt_without_compiling_and_respects_stop(self):
        graph = importlib.import_module(PACKAGE + ".graph_npu")
        fitted = importlib.import_module(PACKAGE + ".fitted_standard_projection")
        policy, owner = policy_fixture()
        device = "graphnpu:intel:0"
        row = {"id": device, "backend": "npu", "executionDevice": device,
               "memoryGroupId": "ram:system", "projectionOnly": True, "projectionRuntime": "openvino"}
        policy.require_device = Mock(return_value={"enabled": True})
        adapter = S._StandardSearch(policy)
        self.addCleanup(adapter.close)
        pager = owner._native_core_pager
        a, s, t = fixture(dtype=torch.int8)
        expected = N.packed_forward_i8(a, s, t, 13, 5, validate_reserved=False)

        class SimulatedDigits:
            runtime, version, provider = "openvino", "fixture", "NPU"
            calls = 0
            def run(self, left, right):
                self.calls += 1
                return left.astype("int64") @ right.astype("int64")
            def close(self): pass

        runtime = graph.GraphNpuRuntime(device, SimulatedDigits(), Lease(), policy=policy)
        self.addCleanup(runtime.close)
        runtime.qualify()
        plan = ((device, 0, 5),)

        def choose_test_route(**trial):
            result = trial["run"](plan, "rows", trial["cancelled"])
            self.assertTrue(trial["matches"](result, expected))
            adapter.search.states[trial["key"]] = {"binding": trial["binding"], "uses": 0, "cadence": 4,
                "committed": (plan, "rows"), "leases": [],
                "status": {"selectedDevices": [device], "selectionScope": "test-selected"}}
            return result

        with patch.dict(graph._RUNTIMES, {(id(policy), device): runtime}), \
                patch.object(adapter.controller, "_identity", return_value=(("current",), (row,))), \
                patch.object(adapter.search, "execute", side_effect=choose_test_route), \
                patch.object(graph, "_observed_devices", side_effect=AssertionError("no graph recompilation")):
            self.assertTrue(torch.equal(adapter.execute(N.packed_forward_i8, a, s, t, 13, 5, owner,
                transpose=False, cancelled=lambda: False), expected))

            def replay(scope):
                return adapter.replay_fitted_gpu(scope, N.packed_forward_i8, a, s, t, 13, 5, owner, pager)

            scope = fitted.FittedProjectionScope(policy, lambda: False)
            self.assertTrue(torch.equal(replay(scope), expected))
            self.assertEqual(len(scope.completed), 1)
            leaf = scope.completed[0]
            self.assertTrue(leaf.current())
            calls = runtime.session.calls
            with self.assertRaises(InterruptedError):
                replay(fitted.FittedProjectionScope(policy, lambda: True, expected=(leaf,)))
            self.assertEqual(runtime.session.calls, calls)

            # Identical provider/version metadata does not make a new probe
            # receipt the one the ordinary run actually fitted and timed.
            runtime.qualify()
            calls = runtime.session.calls
            self.assertFalse(leaf.current())
            self.assertIsNone(replay(fitted.FittedProjectionScope(policy, lambda: False, expected=(leaf,))))
            self.assertEqual(runtime.session.calls, calls)

    def test_exact_contract_keeps_dtype_shape_and_signed_zero(self):
        self.assertFalse(S._same_result(torch.tensor([0.]), torch.tensor([-0.])))
        self.assertFalse(S._same_result(torch.tensor([1.]), torch.tensor([1.], dtype=torch.float64)))
        self.assertFalse(S._same_result(torch.tensor([[1.]]), torch.tensor([1.])))

    def test_half_keeps_original_f64_to_f32_to_half_double_rounding(self):
        a = torch.tensor([[1., 2. ** -11, 2. ** -24]], dtype=torch.float16)
        signs = torch.tensor([[0x6a]], dtype=torch.uint8)
        expected = N.packed_forward_float(a, signs, None, 3, 1, validate_reserved=False)
        actual = S._float_math(a, signs, None, 3, 1, transpose=False,
                              accumulator=torch.float64, cancelled=lambda: False)
        self.assertTrue(torch.equal(actual, expected))
        self.assertEqual(float(actual.item()), 1.)

    def test_ordered_floating_and_adjoint_match_original_cpu_abi(self):
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            a, s, t = fixture(dtype=dtype)
            for state in (None, t):
                # The original half/bfloat path promotes to F32 before ABI.
                expected = N.packed_forward_float(a, s, state, 13, 5, validate_reserved=False)
                actual = S._float_math(a, s, state, 13, 5, transpose=False,
                                      accumulator=torch.float64, cancelled=lambda: False)
                self.assertTrue(torch.equal(actual, expected), str(dtype))
        g = fixture(rows=5, width=5)[0]
        _a, s, t = fixture()
        expected = N.packed_input_gradient_f32(g, s, t, 13, 5, validate_reserved=False)
        actual = S._float_math(g, s, t, 13, 5, transpose=True, accumulator=torch.float64, cancelled=lambda: False)
        self.assertTrue(torch.equal(actual, expected))

    def test_float_and_gradient_use_measured_cpu_or_optional_splits_without_dtype_change(self):
        policy, owner = policy_fixture()
        adapter = S._StandardSearch(policy)
        self.addCleanup(adapter.close)
        clock = [0]
        adapter.search.clock_ns = lambda: clock[0]
        execute = adapter.search.execute
        def measured(**kwargs):
            run = kwargs["run"]
            def timed(plan, axis, stop):
                value = run(plan, axis, stop)
                clock[0] += 10 if all(part[0] == "xpu:0" for part in plan) else 1000
                return value
            return execute(**{**kwargs, "run": timed})
        with patch.object(S, "_FloatingRunner", FakeFloatingRunner), patch.object(S, "_optional_identity", return_value=()), \
                patch.object(adapter.controller, "_identity", return_value=(("grants",), policy.device_resources.topology()["devices"])), \
                patch.object(adapter.search, "execute", side_effect=measured):
            a, s, t = fixture()
            value = adapter.execute(N.packed_forward_float, a, s, t, 13, 5, owner, transpose=False, cancelled=lambda: False)
            self.assertTrue(torch.equal(value, N.packed_forward_float(a, s, t, 13, 5, validate_reserved=False)))
            self.assertEqual(adapter.last["selectedDevices"], ["xpu:0"])
            self.assertIn(("mps", "Metal has no FP64 arithmetic for this operation law"), adapter.last["unavailableCandidates"])
            self.assertEqual(value.dtype, a.dtype)
            g = fixture(rows=5, width=5)[0]
            value = adapter.execute(N.packed_input_gradient_f32, g, s, t, 13, 5, owner, transpose=True, cancelled=lambda: False)
            self.assertTrue(torch.equal(value, N.packed_input_gradient_f32(g, s, t, 13, 5, validate_reserved=False)))
            self.assertEqual(adapter.last["selectedDevices"], ["xpu:0"])

    def test_actual_model_seam_offers_gpu_resident_forward_and_gradient_to_search(self):
        tree = ast.parse((Path(__file__).resolve().parents[2] / "engine/omni_core/model.py").read_text())
        node = next(value for value in tree.body if isinstance(value, ast.FunctionDef) and value.name == "_native_packed_projection")
        namespace = {"__package__": PACKAGE, "torch": torch, "acceleration_enabled": ACCEL.acceleration_enabled}
        exec(compile(ast.Module(body=[node], type_ignores=[]), "actual GPU routing seam", "exec"), namespace)
        policy, owner = policy_fixture()
        for transpose in (False, True):
            activity = SimpleNamespace(device=torch.device("mps"), dtype=torch.float32)
            marker = object()
            with patch.object(S, "maybe_standard_measured_projection", return_value=marker) as search:
                actual = namespace["_native_packed_projection"](N.packed_input_gradient_f32 if transpose else N.packed_forward_i8,
                                                                activity, None, None, 13, 5, owner, transpose=transpose)
            self.assertIs(actual, marker)
            self.assertEqual(search.call_args.kwargs["transpose"], transpose)

    def test_private_manual_and_plugin_paths_are_not_probed_or_duplicated(self):
        policy, owner = policy_fixture()
        a, s, t = fixture(dtype=torch.int8)
        token = S.PRIVATE_OPERATION.set(True)
        try:
            self.assertIsNone(S.maybe_standard_measured_projection(N.packed_forward_i8, a, s, t, 13, 5, owner))
        finally:
            S.PRIVATE_OPERATION.reset(token)
        policy.device_resources.settings["regionalExecution"] = {"enabled": True}
        self.assertIsNone(S.maybe_standard_measured_projection(N.packed_forward_i8, a, s, t, 13, 5, owner))
        policy.device_resources.settings.pop("regionalExecution")
        wrapped = Mock(wraps=N.packed_forward_i8)
        self.assertIsNone(S.maybe_standard_measured_projection(wrapped, a, s, t, 13, 5, owner))
        wrapped.assert_not_called()
        policy.device_resources.topology.assert_not_called()
        trusted = importlib.import_module(PACKAGE + ".trusted_backend_extensions")
        graph = importlib.import_module(PACKAGE + ".graph_npu_projection")
        cooperative = importlib.import_module(PACKAGE + ".cooperative_projection")
        token = trusted._ACTIVE.set(SimpleNamespace(closed=False, fingerprint="explicit custom backend"))
        try:
            self.assertIsNone(S.maybe_standard_measured_projection(N.packed_forward_i8, a, s, t, 13, 5, owner))
            self.assertIsNone(cooperative.maybe_cooperative_projection(N.packed_forward_i8, a, s, t, 13, 5, owner))
            self.assertIsNone(graph.maybe_graph_npu_projection(N.packed_forward_i8, a, s, t, 13, 5, owner))
        finally:
            trusted._ACTIVE.reset(token)
        policy.device_resources.topology.assert_not_called()

    def test_return_home_requires_original_destination_admission_before_copy(self):
        policy, _owner = policy_fixture()
        adapter = S._StandardSearch(policy)
        self.addCleanup(adapter.close)
        events = []
        value = SimpleNamespace(device=torch.device("cpu"), numel=lambda: 8, element_size=lambda: 4,
                                to=lambda **_: events.append("copied") or "output")
        pager = SimpleNamespace(reserve_admission=lambda amount, device: events.append(("admitted", amount, str(device))))
        policy.require_device = lambda *args: events.append(("Main", args[0], args[1]))
        self.assertEqual(adapter._return_home(value, torch.device("mps"), pager), "output")
        self.assertEqual(events, [("admitted", 32, "mps"), ("Main", "mps", 32), "copied"])

    def test_gpu_home_does_not_offer_explicitly_disabled_cpu_as_a_candidate(self):
        policy, owner = policy_fixture()
        policy.device_resources.settings["allocations"].append({"deviceId": "ram:system", "enabled": False})
        adapter = S._StandardSearch(policy)
        self.addCleanup(adapter.close)
        a = SimpleNamespace(device=torch.device("mps"), dtype=torch.int8, shape=(1, 13))
        _values, signs, states = fixture(dtype=torch.int8)
        with patch.object(adapter.controller, "_identity", return_value=(("home",), [])), \
                patch.object(adapter.search, "execute", return_value="kept original home") as search:
            original = Mock(return_value="kept original home")
            original.__code__ = N.packed_forward_i8.__code__
            result = adapter.execute(original, a, signs, states, 13, 5, owner,
                                     transpose=False, cancelled=lambda: False)
        self.assertEqual(result, "kept original home")
        search.assert_not_called()
        original.assert_called_once()
        self.assertEqual(adapter.last["eligibleDevices"], ["mps"])

    def test_close_invalidates_warm_cpu_hints_for_retained_owner(self):
        policy, owner = policy_fixture()
        adapter = S._StandardSearch(policy)
        a, signs, states = fixture(dtype=torch.int8)
        with patch.object(adapter.controller, "_identity", return_value=(("cpu",), [])):
            adapter.execute(N.packed_forward_i8, a, signs, states, 13, 5, owner,
                            transpose=False, cancelled=lambda: False)
        self.assertIn("_cooperative_cpu_projection", owner.__dict__)
        adapter.close()
        self.assertNotIn("_cooperative_cpu_projection", owner.__dict__)
        self.assertTrue(adapter.closed)

    def test_cpu_only_router_retains_original_speed_path_without_timing_or_metadata(self):
        policy, owner = policy_fixture()
        owner.__dict__.pop("_native_core_pager")
        owner._router_state_pager = SimpleNamespace(resource_policy=policy)
        adapter = S._StandardSearch(policy)
        policy._standard_measured_projection = adapter
        self.addCleanup(adapter.close)
        a, s, t = fixture()
        with patch.object(adapter.controller, "_identity", return_value=(("no alternate",), [])) as identify, \
                patch.object(adapter.search, "execute", side_effect=AssertionError("do not time identical CPU-only work")):
            for _ in range(3):
                result = S.maybe_standard_measured_projection(N.packed_forward_float, a, s, t, 13, 5, owner)
                self.assertTrue(torch.equal(result, N.packed_forward_float(a, s, t, 13, 5, validate_reserved=False)))
            self.assertEqual(identify.call_count, 1)
            owner._cooperative_cpu_projection["uses"] = owner._cooperative_cpu_projection["cadence"]
            S.maybe_standard_measured_projection(N.packed_forward_float, a, s, t, 13, 5, owner)
            self.assertEqual(identify.call_count, 2)
        self.assertFalse(adapter.search.states)
        cooperative = importlib.import_module(PACKAGE + ".cooperative_projection")
        status = cooperative.cooperative_projection_status(policy)
        self.assertEqual(status["routingFamily"], "standard")
        self.assertEqual(status["selectedDevices"], ["cpu"])

    def test_warm_cpu_hint_cannot_override_active_manual_provider_or_region(self):
        tree = ast.parse((Path(__file__).resolve().parents[2] / "engine/omni_core/model.py").read_text())
        node = next(value for value in tree.body if isinstance(value, ast.FunctionDef) and value.name == "_native_packed_projection")
        namespace = {"__package__": PACKAGE, "torch": torch, "acceleration_enabled": ACCEL.acceleration_enabled}
        exec(compile(ast.Module(body=[node], type_ignores=[]), "actual warm manual guard", "exec"), namespace)
        policy, owner = policy_fixture()
        a, s, t = fixture(dtype=torch.int8)
        hint = S._CpuFastPlan(policy=policy, settings=policy.device_resources.settings,
            pager=owner._native_core_pager, geometry=(a.shape[0], 13, 5), function=N.packed_forward_i8,
            code=N.packed_forward_i8.__code__, uses=0, cadence=256, measured_search=Mock(), measured_key="shape")
        owner._cooperative_cpu_projection = hint
        policy._cooperative_cpu_winners = True
        regional = importlib.import_module(PACKAGE + ".regional_execution")
        for provider in (True, False):
            policy.device_resources.regional_execution_provider = lambda: {"active": provider}
            token = regional._ACTIVE_REGIONAL.set(None if provider else ("actual reviewed route",))
            try:
                with patch.object(S, "maybe_standard_measured_projection", side_effect=AssertionError("manual route must not be probed")):
                    value = namespace["_native_packed_projection"](N.packed_forward_i8, a, s, t, 13, 5, owner)
            finally:
                regional._ACTIVE_REGIONAL.reset(token)
            self.assertTrue(torch.equal(value, N.packed_forward_i8(a, s, t, 13, 5, validate_reserved=False)))
            self.assertEqual(hint["uses"], 0)

    def test_cancelled_ordered_math_stops_without_changing_packed_bytes(self):
        a, s, t = fixture(width=65)
        before = (s.clone(), t.clone())
        count = [0]
        def stop(): count[0] += 1; return count[0] > 2
        with self.assertRaises(InterruptedError):
            S._float_math(a, s, t, 65, 5, transpose=False, accumulator=torch.float64, cancelled=stop)
        self.assertTrue(torch.equal(s, before[0]))
        self.assertTrue(torch.equal(t, before[1]))


@unittest.skipUnless(os.environ.get("OMNI_TEST_REAL_MPS_OPERATOR") == "1" and torch.backends.mps.is_available(),
                     "explicit tiny real-Metal operator opt-in required")
class RealGpuHomeRouting(unittest.TestCase):
    @contextmanager
    def owned_fixture(self):
        """Actual Metal math, synthetic Main quota; no brain/app throughput proof."""
        import psutil
        ledger_type = importlib.import_module(PACKAGE + ".shared_resource_ledger").SharedResourceLedger
        with tempfile.TemporaryDirectory(prefix="omni-standard-home-operator-") as directory:
            ledger = ledger_type(Path(directory) / "quota.sqlite", process_alive=lambda _: True)
            ram_budget = psutil.Process().memory_info().rss + 256 * 1024 * 1024
            gpu_budget = min(128 * 1024 * 1024, torch.mps.recommended_max_memory())
            ledger.register_owner("home-operator", 0, ram_budget)
            with ledger._transaction() as db:
                db.execute("CREATE TABLE active_runtime_ram(owner TEXT PRIMARY KEY,budget INTEGER,maximum INTEGER,minimum INTEGER,demand INTEGER,mode TEXT,epoch INTEGER,pid INTEGER,session TEXT)")
                db.execute("CREATE TABLE active_runtime_devices(owner TEXT,device_id TEXT,execution_device TEXT,memory_group_id TEXT,ceiling INTEGER,shared_with_ram INTEGER,epoch INTEGER,pid INTEGER,session TEXT,selection_sha256 TEXT,PRIMARY KEY(owner,device_id))")
                db.execute("INSERT INTO active_runtime_ram VALUES(?,?,?,?,?,?,?,?,?)", ("home-operator", ram_budget, ram_budget, 0, 1, "manual", 1, os.getpid(), "fixture"))
                db.execute("INSERT INTO active_runtime_devices VALUES(?,?,?,?,?,?,?,?,?,?)", ("home-operator", "mps:0", "mps", "ram:system", gpu_budget, 1, 1, os.getpid(), "fixture", "c" * 64))
            row = {"id": "mps:0", "executionDevice": "mps", "backend": "mps", "kind": "gpu", "memoryGroupId": "ram:system",
                   "unifiedMemory": True, "totalBytes": psutil.virtual_memory().total, "nativeComputeSupported": True}
            def entry(*_args, **_kwargs):
                return {**row, "allocatedBytes": torch.mps.current_allocated_memory(), "reservedBytes": torch.mps.driver_allocated_memory(),
                    "availableBytes": max(0, torch.mps.recommended_max_memory() - torch.mps.driver_allocated_memory()),
                    "recommendedLimitBytes": torch.mps.recommended_max_memory()}, {}
            def budget(*_args, **_kwargs):
                observed = entry()[0]
                used = max(observed["allocatedBytes"], observed["reservedBytes"])
                return {"deviceId": "mps:0", "executionDevice": "mps", "memoryGroupId": "ram:system", "backend": "mps",
                    "sharedWithRam": True, "capacityMeasured": True, "enabled": True, "nativeComputeSupported": True,
                    "ceilingBytes": gpu_budget, "remainingBytes": max(0, gpu_budget - used), "allocatedBytes": used}
            def require(_device, amount, _operation):
                value = budget()
                if amount > value["remainingBytes"]:
                    error = RuntimeError("fixture device capacity")
                    error.cooperative_projection_capacity_denied = True
                    raise error
                return value
            manager = SimpleNamespace(settings={"allocations": []}, topology=lambda **_: {"devices": [row]},
                effective_allocations=lambda **_: [{"deviceId": "mps:0", "enabled": True}], _entry=entry, device_budget=budget,
                apply_allocator_limit=lambda *_args, **_kwargs: torch.mps.set_per_process_memory_fraction(gpu_budget / torch.mps.recommended_max_memory()))
            policy = SimpleNamespace(device_resources=manager, shared_ledger=ledger, shared_resource_owner_id="home-operator",
                status=lambda **_: {}, require_device=require, _cooperative_projection_auto=True,
                reserve_ram=lambda size, *_: ledger.reserve("home-operator", "ram", size,
                    observed_ram_bytes=psutil.Process().memory_info().rss, ram_budget_bytes=ram_budget, verified=True))
            owner = torch.nn.Module()
            owner._native_core_pager = SimpleNamespace(shared_resource_policy=policy, mutation_revision=0,
                reserve_admission=lambda amount, device: require(str(device), amount, "result"))
            adapter = S._StandardSearch(policy)
            try:
                yield policy, owner, adapter
            finally:
                adapter.close()
                torch.mps.set_per_process_memory_fraction(1.)

    def test_gpu_resident_integer_projection_compares_cpu_and_preserves_home(self):
        with self.owned_fixture() as (_policy, owner, adapter):
            a, s, t = fixture(dtype=torch.int8)
            gpu_a, gpu_s, gpu_t = a.to("mps"), s.to("mps"), t.to("mps")
            for replacement in (gpu_a, -gpu_a):
                result = adapter.execute(N.packed_forward_i8, replacement, gpu_s, gpu_t, 13, 5, owner,
                                         transpose=False, cancelled=lambda: False)
                expected = N.packed_forward_i8(replacement.to("cpu"), s, t, 13, 5, validate_reserved=False)
                self.assertEqual(result.device.type, "mps")
                self.assertTrue(torch.equal(result.to("cpu"), expected))
                self.assertEqual(set(adapter.last["eligibleDevices"]), {"cpu", "mps"})
                self.assertEqual(adapter.last["homeDevice"], "mps")

    @torch.no_grad()
    def test_private_cpu_home_replays_only_a_fitted_metal_leaf(self):
        model = importlib.import_module(PACKAGE + ".model")
        fitted = importlib.import_module(PACKAGE + ".fitted_standard_projection")
        registry = importlib.import_module(PACKAGE + ".operation_auto_registry")
        with self.owned_fixture() as (policy, owner, adapter):
            policy._standard_measured_projection = adapter
            a, s, t = fixture(dtype=torch.int8)
            expected = N.packed_forward_i8(a, s, t, 13, 5, validate_reserved=False)

            def select_known_leaf(**trial):
                # Test-selected placement, real I64 device arithmetic and
                # actual quota/transport. This fixture asserts no speed win.
                plan = (("mps", 0, 5),)
                result = trial["run"](plan, "rows", trial["cancelled"])
                self.assertTrue(trial["matches"](result, expected))
                adapter.search.states[trial["key"]] = {"binding": trial["binding"], "uses": 0, "cadence": 4,
                    "committed": (plan, "rows"), "leases": [],
                    "status": {"selectedDevices": ["mps"], "selectionScope": "test-selected"}}
                return result

            with patch.object(adapter.search, "execute", side_effect=select_known_leaf):
                adapter.execute(N.packed_forward_i8, a, s, t, 13, 5, owner, transpose=False, cancelled=lambda: False)
            with patch.object(adapter.search, "execute", side_effect=AssertionError("private search prohibited")):
                token = registry.PRIVATE_OPERATION.set(True)
                try:
                    scope = fitted.FittedProjectionScope(policy, lambda: False)
                    with scope.activate():
                        result = model._native_packed_projection(N.packed_forward_i8, a, s, t, 13, 5, owner)
                    self.assertTrue(torch.equal(result, expected))
                    self.assertEqual(len(scope.completed), 1)
                    proof = fitted.FittedDecodeCost(tuple(scope.completed), tuple(scope.completed))
                    runner = adapter.controller.runners["mps"]
                    self.assertFalse(runner.pending)
                    self.assertTrue(proof.current())
                    adapter.search.states[scope.completed[0].key]["committed"] = None
                    self.assertFalse(proof.current())
                finally:
                    registry.PRIVATE_OPERATION.reset(token)


class StandardCpuRowTests(unittest.TestCase):
    """Actual tiny sealed CPU CABI; no learned decoder or brain lifecycle."""
    def setUp(self):
        # Tiny actual-CABI components exercise the production ownership path;
        # no hardware speed claim is made from lowering this test-only gate.
        C = importlib.import_module(PACKAGE + ".cooperative_projection")
        self.work_gate = patch.object(C, "_CPU_ROW_MIN_WORK", 262144)
        self.work_gate.start(); self.addCleanup(self.work_gate.stop)
    def data(self, *, batch=1, width=4099, rows=67):
        activity = ((torch.arange(batch * width).reshape(batch, width) * 31 % 256) - 128).to(torch.int8)
        signs = torch.full((rows, (width + 3) // 4), 0x64, dtype=torch.uint8)
        states = (torch.arange(rows * width).reshape(rows, width) * 11 % 256).to(torch.uint8)
        return activity, signs, states, width, rows

    def cpu(self):
        policy, owner = policy_fixture()
        policy.device_resources.settings["allocations"] = []
        policy.device_resources.topology.return_value = {"devices": []}
        return policy, owner

    def contract(self, data):
        a, s, t, width, rows = data
        value = S.cpu_row_contract(N.packed_forward_i8, a, s, t, width, rows)
        if value is None: self.skipTest("sealed CPU ABI/physical cores/current thread allowance unavailable")
        return value

    def registered(self):
        policy, _owner = self.cpu()
        adapter = S._StandardSearch(policy); self.addCleanup(adapter.close)
        policy._standard_measured_projection = adapter
        return policy, adapter

    def test_linux_cpuset_counts_physical_siblings_once_before_tuning(self):
        C = importlib.import_module(PACKAGE + ".cooperative_projection")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for cpu, siblings in ((0, b"0,8\n"), (8, b"0,8\n"), (1, b"1,9\n"), (9, b"1,9\n")):
                topology = root / ("cpu%d" % cpu) / "topology"
                topology.mkdir(parents=True)
                (topology / "thread_siblings_list").write_bytes(siblings)
            census = C._linux_affinity_physical_cores
            self.assertEqual(census(root, (0, 8)), 1)
            self.assertEqual(census(root, (0, 1)), 2)
            self.assertEqual(census(root, (0, 1, 8, 9)), 2)
            with patch.object(C, "_LINUX_CPU_TOPOLOGY", root), patch.object(C.sys, "platform", "linux"):
                self.assertEqual(C._cpu_row_affinity_capacity(8, (0, 8)), 1)
                self.assertEqual(C._cpu_row_affinity_capacity(8, (0, 7)), 2)  # Missing sysfs keeps the existing limit.

        with patch.object(C, "_cpu_row_affinity_capacity", return_value=1):
            self.assertIsNone(S.cpu_row_contract(N.packed_forward_i8, *self.data()))

    def test_route_can_rebalance_only_after_a_settled_pre_dispatch_admission_failure(self):
        C = importlib.import_module(PACKAGE + ".cooperative_projection")
        O = importlib.import_module(PACKAGE + ".offload")
        search = importlib.import_module(PACKAGE + ".measured_cooperative_search")
        policy, _owner = self.cpu()
        controller = C._Controller(policy)
        self.addCleanup(controller.close)
        controller._dispatch_binding = controller._identity(policy.device_resources)[0]
        data = self.data()
        plan = (("cpu", 0, 30), ("cpu", 30, data[-1]))
        error = O.NeuralStateResourcePause("coordination denied before dispatch", {"memoryPressure": True})

        def run():
            return controller._run(plan, "rows", N.packed_forward_i8, *data, lambda: False)

        with patch.object(policy, "reserve_ram", side_effect=error), patch.object(controller, "_dispatch") as dispatch:
            with self.assertRaises(search.CandidateUnavailable) as caught: run()
            self.assertIs(caught.exception.__cause__, error)
            dispatch.assert_not_called()
            error.device_reservation_retirement_owner = object()
            self.assertFalse(search.candidate_capacity_denied(error))
            with self.assertRaises(O.NeuralStateResourcePause) as caught: run()
            self.assertIs(caught.exception, error)
            dispatch.assert_not_called()

        del error.device_reservation_retirement_owner
        with patch.object(controller, "_dispatch", side_effect=error):
            with self.assertRaises(O.NeuralStateResourcePause) as caught: run()
            self.assertIs(caught.exception, error)

    def test_actual_cpu_rows_preserve_i64_bits_rng_and_live_stack_ownership(self):
        C = importlib.import_module(PACKAGE + ".cooperative_projection")
        policy, _ = self.cpu()
        leases = []
        class Held(Lease):
            def __init__(self, size, label): self.size, self.label, self.closed = size, label, False
            def release(self): self.closed = True
            def __exit__(self, *_): self.release()
        def reserve(size, label):
            value = Held(size, label); leases.append(value); return value
        policy.reserve_ram = reserve
        c = C._Controller(policy); self.addCleanup(c.close)
        data = self.data(); a, s, t, width, rows = data
        before_rng, before_threads = torch.get_rng_state(), (torch.get_num_threads(), torch.get_num_interop_threads())
        for strength in (None, t):
            contract = self.contract((a, s, strength, width, rows))
            original = N.packed_forward_i8(a, s, strength, width, rows, validate_reserved=False)
            inputs = [value.clone() for value in (a, s, strength) if value is not None]
            c._dispatch_binding = c._identity(policy.device_resources)[0]
            with patch.object(torch, "set_num_threads", side_effect=AssertionError("global thread setter")), \
                    patch.object(torch, "set_num_interop_threads", side_effect=AssertionError("global interop setter")):
                for plan, axis in S.cpu_row_variants((("cpu", 0, 1),), "samples", rows, contract):
                    output = c._run(plan, axis, N.packed_forward_i8, a, s, strength, width, rows,
                        lambda: False, cpu_contract=contract)
                    self.assertTrue(torch.equal(output.view(torch.uint8), original.view(torch.uint8)))
                    self.assertGreaterEqual(c.executor._max_workers, len(plan))
                    self.assertFalse(c._executor_lease.closed)
                    self.assertGreaterEqual(c._executor_lease.size, len(plan) * 8 * 1024 * 1024)
            for value, expected in zip((value for value in (a, s, strength) if value is not None), inputs):
                self.assertTrue(torch.equal(value, expected))
        self.assertTrue(torch.equal(before_rng, torch.get_rng_state()))
        self.assertEqual(before_threads, (torch.get_num_threads(), torch.get_num_interop_threads()))
        c.close()
        self.assertTrue(all(value.closed for value in leases))

    def test_unknown_capacity_small_float_alias_and_dispatch_mode_decline_new_workers(self):
        C = importlib.import_module(PACKAGE + ".cooperative_projection")
        from torch.utils._python_dispatch import TorchDispatchMode
        data = self.data(); a, s, t, width, rows = data
        with patch("psutil.cpu_count", return_value=None):
            self.assertIsNone(S.cpu_row_contract(N.packed_forward_i8, a, s, t, width, rows))
        with patch.object(torch, "get_num_threads", return_value=1):
            self.assertIsNone(S.cpu_row_contract(N.packed_forward_i8, a, s, t, width, rows))
        small = self.data(width=9, rows=3)
        self.assertIsNone(S.cpu_row_contract(N.packed_forward_i8, *small))
        self.assertIsNone(S.cpu_row_contract(N.packed_forward_float, a.float(), s, t, width, rows))
        shared = torch.empty(a.numel() + s.numel() + t.numel(), dtype=torch.uint8)
        alias_a = shared[:a.numel()].view(torch.int8).reshape(a.shape)
        alias_s = shared[a.numel():a.numel() + s.numel()].reshape(s.shape)
        alias_t = shared[-t.numel():].reshape(t.shape)
        self.assertIsNone(S.cpu_row_contract(N.packed_forward_i8, alias_a, alias_s, alias_t, width, rows))
        class Unknown(TorchDispatchMode):
            def __torch_dispatch__(self, function, types, args=(), kwargs=None):
                return function(*args, **(kwargs or {}))
        with Unknown(): self.assertIsNone(S.cpu_row_contract(N.packed_forward_i8, a, s, t, width, rows))
        contract = self.contract(data)
        mixed = (("cpu", 0, 51), ("mps", 51, rows))
        for plan, axis in C.cpu_row_variants(mixed, "rows", rows, contract):
            self.assertEqual(plan[-1], mixed[-1]); self.assertEqual(axis, "rows")
            self.assertEqual({name for name, _first, _end in plan}, {"cpu", "mps"})
            self.assertEqual([(first, end) for name, first, end in plan if name == "cpu"][-1][1], 51)

    def test_current_input_and_native_entry_pin_changes_fail_before_new_work(self):
        C = importlib.import_module(PACKAGE + ".cooperative_projection")
        data = self.data(); a, s, t, width, rows = data
        contract = self.contract(data)
        policy, _ = self.cpu(); c = C._Controller(policy); self.addCleanup(c.close)
        c._dispatch_binding = c._identity(policy.device_resources)[0]
        plan, axis = S.cpu_row_variants((("cpu", 0, 1),), "samples", rows, contract)[0]
        s[0, 0] ^= 1
        with self.assertRaisesRegex(RuntimeError, "source changed"):
            c._run(plan, axis, N.packed_forward_i8, a, s, t, width, rows, lambda: False, cpu_contract=contract)
        self.assertIsNone(c.executor)
        contract = self.contract(data)
        with patch.object(contract["library"], "omni_weighted_ternary_forward_i8", lambda *_args: 0):
            self.assertFalse(C.cpu_row_current(contract, N.packed_forward_i8, a, s, t))
        self.assertTrue(C.cpu_row_current(contract, N.packed_forward_i8, a, s, t))

    def test_prefill_auto_measures_simd_aligned_samples_without_changing_decode_candidates(self):
        C = importlib.import_module(PACKAGE + ".cooperative_projection")
        data = self.data(batch=17, width=257, rows=67); a, s, t, width, rows = data
        contract = self.contract(data)
        variants = C.cpu_row_variants((("cpu", 0, 17),), "samples", rows, contract)
        sample_plans = [plan for plan, axis in variants if axis == "samples"]
        self.assertEqual(sample_plans[0], (("cpu", 0, 8), ("cpu", 8, 17)))
        for plan in sample_plans:
            self.assertTrue(all(first % 4 == 0 and end - first >= 4 for _target, first, end in plan))
            self.assertEqual(plan[-1][-1], 17)
        decode = self.contract(self.data())
        self.assertTrue(all(axis == "rows" for _plan, axis in C.cpu_row_variants(
            (("cpu", 0, 1),), "samples", rows, decode)))

        policy, owner = self.cpu()
        adapter = S._StandardSearch(policy); self.addCleanup(adapter.close)
        clock, measured_axes = [0], []
        adapter.search.clock_ns = lambda: clock[0]
        execute = adapter.search.execute

        def measured(**kwargs):
            run = kwargs["run"]

            def timed(plan, axis, stop):
                output = run(plan, axis, stop)
                if len(plan) > 1: measured_axes.append(axis)
                clock[0] += (100 if len(plan) > 1 and axis == "samples" else 800 if len(plan) > 1 else 1000)
                return output

            return execute(**{**kwargs, "run": timed})

        original_rng = torch.get_rng_state().clone()
        reference = N.packed_forward_i8(*data, validate_reserved=False)
        with patch.object(adapter.search, "execute", side_effect=measured), \
                patch.object(torch, "set_num_threads", side_effect=AssertionError("global thread setter")):
            output = adapter.execute(N.packed_forward_i8, *data, owner, transpose=False, cancelled=lambda: False)
        self.assertEqual(set(measured_axes), {"rows", "samples"})
        self.assertEqual(adapter.last["partitionAxis"], "samples")
        self.assertIn(adapter.last["partitions"], sample_plans)
        self.assertTrue(torch.equal(output.view(torch.uint8), reference.view(torch.uint8)))
        self.assertTrue(torch.equal(torch.get_rng_state(), original_rng))

    def test_real_standard_search_selects_owned_workers_not_a_serial_hint(self):
        policy, owner = self.cpu()
        reservations, original_reserve = [], policy.reserve_ram
        def reserve(size, label): reservations.append(label); return original_reserve(size, label)
        policy.reserve_ram = reserve
        adapter = S._StandardSearch(policy); self.addCleanup(adapter.close)
        data = self.data(); a, s, t, width, rows = data
        self.contract(data)
        clock, trace = [0], []
        adapter.search.clock_ns = lambda: clock[0]
        execute = adapter.search.execute
        def measured(**kwargs):
            run = kwargs["run"]
            def timed(plan, axis, stop):
                value = run(plan, axis, stop)
                workers = sum(name == "cpu" for name, _first, _end in plan)
                trace.append(workers); clock[0] += 1000 // workers
                return value
            return execute(**{**kwargs, "run": timed})
        with patch.object(adapter.search, "execute", side_effect=measured):
            output = adapter.execute(N.packed_forward_i8, a, s, t, width, rows, owner, transpose=False, cancelled=lambda: False)
            selected = adapter.last["cpuRowWorkers"]
            self.assertGreater(selected, 1)
            self.assertEqual(adapter.last["selectedDevices"], ["cpu"])
            self.assertEqual(len(adapter.last["cpuThreadPlanSha256"]), 64)
            self.assertNotIn("_cooperative_cpu_projection", owner.__dict__)
            expected = N.packed_forward_i8(a, s, t, width, rows, validate_reserved=False)
            self.assertTrue(torch.equal(output.view(torch.uint8), expected.view(torch.uint8)))
            trace.clear()
            replacement = -a
            output = adapter.execute(N.packed_forward_i8, replacement, s, t, width, rows, owner, transpose=False, cancelled=lambda: False)
            expected = N.packed_forward_i8(replacement, s, t, width, rows, validate_reserved=False)
            self.assertTrue(torch.equal(output.view(torch.uint8), expected.view(torch.uint8)))
            self.assertEqual(trace, [selected])
            self.assertEqual(reservations.count("CPU row qualification retained outputs"), 1)
            with patch.object(torch, "get_num_threads", return_value=1):
                output = adapter.execute(N.packed_forward_i8, replacement, s, t, width, rows, owner,
                    transpose=False, cancelled=lambda: False)
                self.assertEqual(adapter.last["selectedDevices"], ["cpu"])
                self.assertIsNone(adapter.controller.executor)
                self.assertIsNone(adapter.controller._executor_lease)
                self.assertTrue(torch.equal(output.view(torch.uint8), expected.view(torch.uint8)))

    def test_changed_sign_version_retires_dense_timing_before_the_neutral_call(self):
        policy, owner = self.cpu()
        adapter = S._StandardSearch(policy); self.addCleanup(adapter.close)
        a, signs, states, width, rows = self.data(batch=5)
        self.contract((a, signs, states, width, rows))
        original_version = signs._version
        clock, calls = [0], []
        adapter.search.clock_ns = lambda: clock[0]
        execute = adapter.search.execute
        def measured(**kwargs):
            run = kwargs["run"]
            def timed(plan, axis, stop):
                value = run(plan, axis, stop)
                workers = len(plan)
                calls.append((signs._version, workers))
                # Only the time model is synthetic. Both candidates run the
                # real installed ABI with current signs and strength bytes.
                clock[0] += (2000 // workers if signs._version == original_version
                             else 50 if workers == 1 else 500)
                return value
            return execute(**{**kwargs, "run": timed})

        rng = torch.get_rng_state().clone()
        with patch.object(adapter.search, "execute", side_effect=measured):
            # A partial keeps the real worker guard's bounded caller walk in
            # the same shape under the full suite as under a single test.
            automatic = partial(adapter.execute, N.packed_forward_i8, signs=signs, states=states,
                width=width, rows=rows, owner=owner, transpose=False, cancelled=lambda: False)
            self.assertTrue(torch.equal(automatic(a), N.packed_forward_i8(a, signs, states, width, rows)))
            dense, = adapter.search.states.values()
            self.assertGreater(adapter.last["cpuRowWorkers"], 1, adapter.last)
            calls.clear()
            self.assertTrue(torch.equal(automatic(-a), N.packed_forward_i8(-a, signs, states, width, rows)))
            self.assertEqual(len(calls), 1, "new input activity does not invalidate weight timing")
            self.assertIs(next(iter(adapter.search.states.values())), dense)
            signs.fill_(0x55)
            calls.clear()
            exact = automatic(a)
            neutral, = adapter.search.states.values()
            self.assertIsNot(neutral, dense)
            self.assertEqual(dense["leases"], [])
            self.assertEqual(calls, [(signs._version, 1)])
            self.assertIsNone(neutral["committed"])
            self.assertEqual(adapter.last["selectionScope"], "incumbent-retune-deferred")
            self.assertIsNone(adapter.controller.executor)
            self.assertNotIn("_cooperative_cpu_projection", owner.__dict__)
            self.assertTrue(torch.equal(exact, torch.zeros_like(exact)))

            # If the owner's weights keep changing, defer again. Once they
            # stabilize, this same regular route can qualify without a new API.
            signs.fill_(0x55)
            calls.clear()
            self.assertTrue(torch.equal(automatic(a), exact))
            self.assertEqual(calls, [(signs._version, 1)])
            calls.clear()
            self.assertTrue(torch.equal(automatic(a), exact))
            self.assertEqual(calls[:3], [(signs._version, 1)] * 3)
            self.assertEqual(adapter.last["cpuRowWorkers"], 1)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))

    def test_qualifier_output_refusal_runs_original_once_and_preserves_cheap_serial_hint(self):
        policy, owner = self.cpu()
        attempts = []
        def reserve(size, label):
            if label == "CPU row qualification retained outputs":
                attempts.append(size)
                raise MemoryError("isolated2Q qualifier refusal")
            return Lease()
        policy.reserve_ram = reserve
        data = self.data(); a, s, t, width, rows = data
        self.contract(data)
        tree = ast.parse((Path(__file__).resolve().parents[2] / "engine/omni_core/model.py").read_text())
        node = next(value for value in tree.body if isinstance(value, ast.FunctionDef) and value.name == "_native_packed_projection")
        namespace = {"__package__": PACKAGE, "torch": torch, "_packed_kernel": N, "PACKED_TERNARY_OUTPUT_BLOCK": 64,
            "acceleration_enabled": ACCEL.acceleration_enabled}
        exec(compile(ast.Module(body=[node], type_ignores=[]), "actual output-refusal seam", "exec"), namespace)
        # Qualifier admission is intentionally tested without an interpreter
        # observer. An active profiler now correctly keeps the serial route;
        # the second phase counts that ordinary call without authorizing a
        # private qualification cohort under the profiler.
        namespace["_native_packed_projection"](N.packed_forward_i8, a, s, t, width, rows, owner)
        calls, previous = [], sys.getprofile()
        def trace(frame, event, _arg):
            if event == "call" and frame.f_code is N.packed_forward_i8.__code__: calls.append(True)
        sys.setprofile(trace)
        try:
            for _ in range(21): output = namespace["_native_packed_projection"](N.packed_forward_i8, a, s, t, width, rows, owner)
        finally:
            sys.setprofile(previous)
            adapter = policy.__dict__.get("_standard_measured_projection")
            if adapter is not None: self.addCleanup(adapter.close)
        self.assertEqual(attempts, [a.shape[0] * rows * 8 * 2])
        self.assertEqual(len(calls), 21)
        self.assertTrue(adapter.last["qualificationOutputAdmissionDeferred"])
        self.assertEqual(adapter.search.states, {}); self.assertIsNone(adapter.controller.executor)
        self.assertTrue(torch.equal(output, N.packed_forward_i8(a, s, t, width, rows, validate_reserved=False)))

    def test_cold_admission_fallback_checks_current_delivery_before_installing_a_hint(self):
        ledger_module = importlib.import_module(PACKAGE + ".shared_resource_ledger")
        native = N.packed_forward_i8
        for label in ("measured cooperative routing metadata", "CPU row qualification retained outputs"):
            for fault in ("clean", "source-before", "source-after", "stop-after", "unknown-ownership"):
                with self.subTest(label=label, fault=fault), tempfile.TemporaryDirectory() as directory:
                    policy, owner = self.cpu()
                    a, signs, states, width, rows = data = self.data()
                    self.contract(data)
                    expected = native(*data, validate_reserved=False)
                    ledger = ledger_module.SharedResourceLedger(Path(directory) / "quota.sqlite")
                    budget = 2 * 1024 * 1024
                    ledger.register_owner("cold-fallback-fixture", 0, budget)
                    calls, attempts = [], []
                    stop = InterruptedError("original native return Stop")
                    owner_failure = RuntimeError("unknown optional grant ownership")
                    owner_failure.retirement_owner = object()
                    stopped = False

                    def cancelled():
                        if stopped: raise stop
                        return False

                    def changed():
                        signs.fill_(0x55)
                        owner._native_core_pager.mutation_revision += 1

                    def profile(frame, event, _value):
                        nonlocal stopped
                        if frame.f_code is native.__code__:
                            if event == "call": calls.append(owner._native_core_pager.mutation_revision)
                            elif event == "return":
                                if fault == "source-after": changed()
                                if fault == "stop-after": stopped = True

                    def reserve(size, purpose):
                        attempts.append(purpose)
                        if purpose == label:
                            if fault == "source-before": changed()
                            if fault == "unknown-ownership": raise owner_failure
                            # The current native contract has already been
                            # checked. Follow the live return without adding a
                            # profiler to that original eligibility test.
                            sys.setprofile(profile)
                        return ledger.reserve("cold-fallback-fixture", "ram", size,
                            observed_ram_bytes=0, ram_budget_bytes=size-1 if purpose == label else budget, verified=True)

                    policy._learning_cancel_check, policy.reserve_ram = cancelled, reserve
                    previous = sys.getprofile()
                    try:
                        def execute(): return S.maybe_standard_measured_projection(native, *data, owner)
                        if fault == "clean":
                            self.assertTrue(torch.equal(execute(), expected))
                            hint = owner.__dict__["_cooperative_cpu_projection"]
                            self.assertTrue(torch.equal(execute(), expected))
                            self.assertIs(owner.__dict__["_cooperative_cpu_projection"], hint)
                            self.assertEqual(hint["uses"], 1)
                        elif fault == "stop-after":
                            with self.assertRaises(InterruptedError) as caught: execute()
                            self.assertIs(caught.exception, stop)
                        elif fault == "unknown-ownership":
                            with self.assertRaises(RuntimeError) as caught: execute()
                            self.assertIs(caught.exception, owner_failure)
                        else:
                            with self.assertRaisesRegex(RuntimeError, "measured cooperative source binding changed"): execute()
                        adapter = policy._standard_measured_projection
                        self.assertEqual(attempts.count(label), 1)
                        if fault != "clean":
                            self.assertNotIn("_cooperative_cpu_projection", owner.__dict__)
                            self.assertIsNone(adapter.last)
                        self.assertEqual(calls, [0, 0] if fault == "clean" else [0] if fault.endswith("after") else [])
                        if fault != "unknown-ownership": self.assertFalse(adapter.search.states)
                    finally:
                        sys.setprofile(previous)
                        adapter = policy.__dict__.get("_standard_measured_projection")
                        if adapter is not None: adapter.close()
                    with ledger._transaction() as connection:
                        self.assertEqual(connection.execute("SELECT COUNT(*) FROM leases WHERE kind='ram'").fetchone(), (0,))

    def test_cold_fallback_rechecks_after_retiring_prior_cpu_workers(self):
        ledger_module = importlib.import_module(PACKAGE + ".shared_resource_ledger")
        native = N.packed_forward_i8
        for fault in ("stop", "source"):
            with self.subTest(fault=fault), tempfile.TemporaryDirectory() as directory:
                policy, owner = self.cpu()
                data = self.data()
                contract = self.contract(data)
                ledger = ledger_module.SharedResourceLedger(Path(directory) / "quota.sqlite")
                owner_id, budget = "prior-pool-release-fixture", 64 * 1024 * 1024
                ledger.register_owner(owner_id, 0, budget)
                stop, changed = InterruptedError("Stop in real prior-pool retirement"), False

                def cancelled():
                    if changed and fault == "stop": raise stop
                    return False

                def reserve(size, purpose):
                    selected = size - 1 if purpose == "measured cooperative routing metadata" else budget
                    return ledger.reserve(owner_id, "ram", size, ram_budget_bytes=selected,
                        observed_ram_bytes=0, verified=True)

                policy._learning_cancel_check, policy.reserve_ram = cancelled, reserve
                adapter = S._StandardSearch(policy)
                policy._standard_measured_projection = adapter
                try:
                    self.assertTrue(adapter.controller._cpu_pool(2, contract))
                    worker = adapter.controller.executor
                    self.assertTrue(worker.submit(lambda: True).result())
                    token = adapter.controller._executor_lease.token
                    original = ledger.release

                    def release(current):
                        nonlocal changed
                        original(current)
                        if current == token:
                            changed = True
                            if fault == "source":
                                data[1].fill_(0x55)
                                owner._native_core_pager.mutation_revision += 1

                    with patch.object(ledger, "release", release):
                        if fault == "stop":
                            with self.assertRaises(InterruptedError) as caught:
                                S.maybe_standard_measured_projection(native, *data, owner)
                            self.assertIs(caught.exception, stop)
                        else:
                            with self.assertRaisesRegex(RuntimeError, "measured cooperative source binding changed"):
                                S.maybe_standard_measured_projection(native, *data, owner)
                    self.assertTrue(changed)
                    self.assertIsNone(adapter.controller.executor)
                    self.assertIsNone(adapter.controller._executor_lease)
                    self.assertNotIn("_cooperative_cpu_projection", owner.__dict__)
                    self.assertIsNone(adapter.last)
                finally:
                    adapter.close()
                with ledger._transaction() as connection:
                    self.assertEqual(connection.execute("SELECT COUNT(*) FROM leases WHERE kind='ram'").fetchone(), (0,))

    def test_unobserved_qualifier_failure_stays_charged_through_views_and_exception_frames(self):
        H = importlib.import_module(PACKAGE + ".generation_history")
        policy, owner = self.cpu()
        extra = []
        class Held(Lease):
            def __init__(self): self.closed, self.marked = False, False
            def release(self): self.closed = True
            def mark_allocated(self, _amount): self.marked = True
        def reserve(_size, label):
            value = Held()
            if label == "CPU row qualification retained outputs": extra.append(value)
            return value
        policy.reserve_ram = reserve
        adapter = S._StandardSearch(policy); self.addCleanup(adapter.close)
        data = self.data(); a, s, t, width, rows = data
        self.contract(data)
        execute, views, errors, calls = adapter.search.execute, [], [], [0]
        def failing(**kwargs):
            run = kwargs["run"]
            def wrapped(plan, axis, stop):
                value = run(plan, axis, stop); calls[0] += 1
                if calls[0] == 2:
                    views.append(value[:, :1])
                    raise RuntimeError("retained2Q failure frame")
                return value
            return execute(**{**kwargs, "run": wrapped})
        with patch.object(adapter.search, "execute", side_effect=failing):
            try: adapter.execute(N.packed_forward_i8, a, s, t, width, rows, owner, transpose=False, cancelled=lambda: False)
            except RuntimeError as error: errors.append(error)
        self.assertTrue(errors); self.assertEqual(len(extra), 1)
        self.assertFalse(extra[0].marked); self.assertFalse(extra[0].closed)
        views.clear(); H.retry_generation_history_cleanup()
        self.assertFalse(extra[0].closed)  # The real failure frame still owns it.
        errors[0].__traceback__ = None; errors.clear()
        H.retry_generation_history_cleanup()
        self.assertTrue(extra[0].closed)

    def test_qualifier_owner_constructor_failure_precedes_any_extra_issued_lease(self):
        H = importlib.import_module(PACKAGE + ".generation_history")
        policy, owner = self.cpu()
        labels, original = [], policy.reserve_ram
        def reserve(size, label): labels.append(label); return original(size, label)
        policy.reserve_ram = reserve
        adapter = S._StandardSearch(policy); self.addCleanup(adapter.close)
        data = self.data(); a, s, t, width, rows = data
        self.contract(data)
        with patch.object(H, "_HistoryPromise", side_effect=MemoryError("isolated owner metadata refusal")):
            output = adapter.execute(N.packed_forward_i8, a, s, t, width, rows, owner, transpose=False, cancelled=lambda: False)
        self.assertNotIn("CPU row qualification retained outputs", labels)
        self.assertEqual(adapter.search.states, {}); self.assertIsNone(adapter.controller.executor)
        self.assertTrue(adapter.last["qualificationOutputAdmissionDeferred"])
        self.assertTrue(torch.equal(output, N.packed_forward_i8(a, s, t, width, rows, validate_reserved=False)))

    def test_qualifier_release_failure_preserves_exact_stop_and_retry_owner(self):
        H = importlib.import_module(PACKAGE + ".generation_history")
        ledger_type = importlib.import_module(PACKAGE + ".shared_resource_ledger").SharedResourceLedger
        data = self.data(); a, s, t, width, rows = data
        self.contract(data)
        stop = InterruptedError("original Stop in admitted CPU qualification")
        failure = OSError("retained qualifier RAM release was not acknowledged")
        with tempfile.TemporaryDirectory(prefix="omni-cpu-qualifier-stop-") as directory:
            policy, owner = self.cpu()
            ledger = ledger_type(Path(directory) / "quota.sqlite")
            budget = 2 * 1024 * 1024
            ledger.register_owner("qualifier-component", 0, budget)
            extra, attempts = [], []
            def reserve(size, label):
                lease = ledger.reserve("qualifier-component", "ram", size, observed_ram_bytes=0,
                                       ram_budget_bytes=budget, verified=True)
                if label == "CPU row qualification retained outputs": extra.append(lease)
                return lease
            def cancelled():
                if extra: raise stop
                return False
            release = ledger.release
            def lose_ack(token):
                if extra and token == extra[0].token:
                    attempts.append(token)
                    if len(attempts) == 1: raise failure
                return release(token)
            policy.reserve_ram = reserve
            adapter = S._StandardSearch(policy)
            try:
                with patch.object(ledger, "release", lose_ack):
                    with self.assertRaises(InterruptedError) as caught:
                        adapter.execute(N.packed_forward_i8, a, s, t, width, rows, owner,
                                        transpose=False, cancelled=cancelled)
                    self.assertIs(caught.exception, stop)
                    original, = extra
                    self.assertEqual(attempts, [original.token])
                    self.assertIsInstance(stop.cleanup_error, H.GenerationHistoryCustodyError)
                    self.assertIs(stop.cleanup_error.operation_error, failure)
                    retirement = stop.cleanup_error.retirement_owner
                    self.assertIs(stop.cleanup_retirement_owner, retirement)
                    self.assertIs(retirement.lease, original)
                    with ledger._transaction() as connection:
                        self.assertEqual(connection.execute("SELECT state, bytes FROM leases WHERE token=?", (original.token,)).fetchone(),
                                         ("pending", a.shape[0] * rows * 8 * 2))
                    H.retry_generation_history_cleanup()
                    self.assertEqual(attempts, [original.token, original.token])
                    self.assertIsNone(retirement.lease)
            finally:
                H.retry_generation_history_cleanup()
                adapter.close()
            self.assertEqual(ledger.status()["ramEscrowBytes"], 0)

    def test_qualifier_marks_real_three_output_boundary_and_only_fresh_rss_absorbs_extra(self):
        import psutil
        import time
        H = importlib.import_module(PACKAGE + ".generation_history")
        ledger_type = importlib.import_module(PACKAGE + ".shared_resource_ledger").SharedResourceLedger
        data = self.data(); a, s, t, width, rows = data
        self.contract(data)
        with tempfile.TemporaryDirectory(prefix="omni-cpu-qualifier-rss-") as directory:
            policy, owner = self.cpu()
            ledger = ledger_type(Path(directory) / "quota.sqlite", process_alive=lambda _pid: True)
            process = psutil.Process(); budget = process.memory_info().rss + 64 * 1024 * 1024
            ledger.register_owner("qualifier-component", 0, budget)
            extra, boundaries = [], []
            def reserve(size, label):
                if label == "Standard CPU row worker stacks": raise MemoryError("component retains original route")
                value = ledger.reserve("qualifier-component", "ram", size,
                    observed_ram_bytes=process.memory_info().rss, ram_budget_bytes=budget, verified=True)
                if label == "CPU row qualification retained outputs":
                    extra.append(value)
                    original = value.mark_allocated
                    def mark(amount):
                        promise = sys._getframe(1).f_locals["qualifier"]
                        boundaries.append(sum(not torch.UntypedStorage._expired(weak) for weak in promise.storages.values()))
                        self.assertEqual(amount, a.shape[0] * rows * 8 * 2)
                        return original(amount)
                    value.mark_allocated = mark
                return value
            policy.reserve_ram = reserve
            adapter = S._StandardSearch(policy)
            try:
                output = adapter.execute(N.packed_forward_i8, a, s, t, width, rows, owner, transpose=False, cancelled=lambda: False)
                self.assertEqual(boundaries, [3]); self.assertEqual(len(extra), 1)
                with ledger._transaction() as db:
                    state, size, committed = db.execute("SELECT state,bytes,committed FROM leases WHERE token=?", (extra[0].token,)).fetchone()
                self.assertEqual((state, size), ("allocated", a.shape[0] * rows * 8 * 2))
                ledger.status(observed_ns=committed - 1, verified=True, owner="qualifier-component")
                ledger.status(observed_ns=committed + 1, verified=False, owner="qualifier-component")
                with ledger._transaction() as db:
                    self.assertIsNotNone(db.execute("SELECT 1 FROM leases WHERE token=?", (extra[0].token,)).fetchone())
                observed_ns = time.time_ns(); process.memory_info()
                ledger.status(observed_ns=observed_ns, verified=True, owner="qualifier-component")
                with ledger._transaction() as db:
                    self.assertIsNone(db.execute("SELECT 1 FROM leases WHERE token=?", (extra[0].token,)).fetchone())
                self.assertTrue(torch.equal(output, N.packed_forward_i8(a, s, t, width, rows, validate_reserved=False)))
                del output
            finally:
                adapter.close(); H.retry_generation_history_cleanup()

    def test_optional_worker_stack_refusal_keeps_original_cpu_output(self):
        policy, owner = self.cpu()
        def reserve(size, label):
            if label == "Standard CPU row worker stacks": raise MemoryError("tiny fixture refuses extra worker stacks")
            return Lease()
        policy.reserve_ram = reserve
        adapter = S._StandardSearch(policy); self.addCleanup(adapter.close)
        data = self.data(); a, s, t, width, rows = data
        self.contract(data)
        output = adapter.execute(N.packed_forward_i8, a, s, t, width, rows, owner, transpose=False, cancelled=lambda: False)
        self.assertEqual(adapter.last["selectedDevices"], ["cpu"])
        self.assertIsNone(adapter.controller.executor)
        self.assertTrue(torch.equal(output, N.packed_forward_i8(a, s, t, width, rows, validate_reserved=False)))

    def test_late_worker_stack_growth_retires_real_lease_and_preserves_serial_output(self):
        import gc
        import psutil
        import time
        C = importlib.import_module(PACKAGE + ".cooperative_projection")
        ledgers = importlib.import_module(PACKAGE + ".shared_resource_ledger")
        history = importlib.import_module(PACKAGE + ".generation_history")
        data = self.data(); a, s, t, width, rows = data
        contract = self.contract(data)
        expected = N.packed_forward_i8(a, s, t, width, rows, validate_reserved=False)
        with tempfile.TemporaryDirectory(prefix="standard-stack-binding-") as directory:
            policy, owner = self.cpu()
            ledger = ledgers.SharedResourceLedger(Path(directory) / "quota.sqlite")
            process = psutil.Process()
            owner_id, budget = "standard-late-stack", process.memory_info().rss + 128 * 1024 * 1024
            ledger.register_owner(owner_id, 0, budget)
            origin, previous = threading.get_ident(), C._CPU_ROW_STACK_GET()
            larger = contract["stack"] + 4 * 1024 * 1024
            issued, output_leases, worker_calls = [], [], []

            def cancelled():
                if threading.get_ident() != origin: worker_calls.append(True)
                return False

            def reserve(size, purpose):
                lease = ledger.reserve(owner_id, "ram", size, ram_budget_bytes=budget,
                    observed_ram_bytes=process.memory_info().rss, verified=True)
                if purpose == "Standard CPU row worker stacks":
                    issued.append((lease.token, size))
                    threading.stack_size(larger)
                elif purpose == "CPU row qualification retained outputs":
                    output_leases.append(lease.token)
                return lease

            policy.reserve_ram = reserve
            adapter = S._StandardSearch(policy)
            result = None
            try:
                result = adapter.execute(N.packed_forward_i8, *data, owner, transpose=False, cancelled=cancelled)
                self.assertTrue(issued)
                self.assertEqual(C._CPU_ROW_STACK_GET(), larger)
                self.assertEqual(worker_calls, [])
                self.assertIsNone(adapter.controller.executor)
                self.assertIsNone(adapter.controller._executor_lease)
                self.assertEqual(adapter.last["selectedDevices"], ["cpu"])
                self.assertEqual(adapter.last["cpuRowWorkers"], 1)
                self.assertTrue(torch.equal(result.view(torch.uint8), expected.view(torch.uint8)))
                with ledger._transaction() as db:
                    for token, _ in issued:
                        self.assertIsNone(db.execute("SELECT token FROM leases WHERE token=?", (token,)).fetchone())
                    self.assertEqual(len(output_leases), 1)
                    self.assertIsNotNone(db.execute("SELECT token FROM leases WHERE token=?", (output_leases[0],)).fetchone())
            finally:
                threading.stack_size(previous)
                # The normal output lease stays charged until this exact
                # returned storage retires, independently from worker stacks.
                result = None
                adapter.close()
                gc.collect()
                history.retry_generation_history_cleanup()
                # The allocated output token is absorbed by the first fresh
                # verified RSS sample, not by the pending-stack release API.
                observed_ns = time.time_ns()
                process.memory_info()
                ledger.status(observed_ns=observed_ns, verified=True, owner=owner_id)
            with ledger._transaction() as db:
                self.assertEqual(db.execute("SELECT COUNT(*) FROM leases WHERE kind='ram'").fetchone(), (0,))

    def test_late_equal_count_affinity_change_no_work_and_exact_stop(self):
        C = importlib.import_module(PACKAGE + ".cooperative_projection")
        search = importlib.import_module(PACKAGE + ".measured_cooperative_search")
        data = self.data(); a, s, t, width, rows = data
        first_set, other_set = {0, 1, 2, 3}, {4, 5, 6, 7}
        for stopping in (False, True):
            with self.subTest(stopping=stopping):
                affinity = first_set
                with patch.object(C.os, "sched_getaffinity", lambda _pid: affinity, create=True):
                    contract = self.contract(data)
                    policy, _ = self.cpu(); c = C._Controller(policy)
                    stop = InterruptedError("Stop in original worker admission")
                    c._dispatch_binding = c._identity(policy.device_resources)[0]
                    plan, axis = S.cpu_row_variants((("cpu", 0, rows),), "rows", rows, contract)[0]
                    def reserve(_size, purpose):
                        nonlocal affinity
                        if purpose == "Standard CPU row worker stacks": affinity = other_set
                        return Lease()
                    def cancelled():
                        self.assertIs(threading.current_thread(), threading.main_thread())
                        if stopping and affinity is other_set: raise stop
                        return False
                    policy.reserve_ram = reserve
                    try:
                        kind = InterruptedError if stopping else search.CandidateUnavailable
                        with self.assertRaises(kind) as caught:
                            c._run(plan, axis, N.packed_forward_i8, a, s, t, width, rows, cancelled,
                                cpu_contract=contract)
                        if stopping:
                            self.assertIs(caught.exception, stop)
                            self.assertIsNotNone(c._executor_lease)
                            self.assertEqual(len(c.executor._threads), 0)
                        else:
                            self.assertIsNone(c.executor)
                            self.assertIsNone(c._executor_lease)
                            self.assertNotEqual(self.contract(data)["identity"], contract["identity"])
                    finally:
                        c.close()

    def test_fully_started_warm_workers_check_stack_once_per_join(self):
        C = importlib.import_module(PACKAGE + ".cooperative_projection")
        data = self.data(); a, s, t, width, rows = data
        policy, _ = self.cpu(); c = C._Controller(policy); self.addCleanup(c.close)
        retired = []
        class StackLease(Lease):
            def release(self): retired.append(self)
        policy.reserve_ram = lambda _n, purpose: StackLease() if purpose == "Standard CPU row worker stacks" else Lease()
        c._dispatch_binding = c._identity(policy.device_resources)[0]
        with patch.object(C.os, "sched_getaffinity", Mock(return_value={0, 1, 2, 3}), create=True) as affinity, \
                patch.object(threading, "stack_size", side_effect=AssertionError("stack wrapper is not a read-only probe")):
            contract = self.contract(data)
            plan, axis = S.cpu_row_variants((("cpu", 0, rows),), "rows", rows, contract)[0]
            self.assertTrue(c._cpu_pool(len(plan), contract))
            gate = threading.Barrier(len(plan) + 1, timeout=5)
            warm = [c.executor.submit(gate.wait) for _ in plan]
            gate.wait()
            for future in warm: future.result()
            self.assertEqual(len(c.executor._threads), c.executor._max_workers)
            affinity.reset_mock()
            actual = c._run(plan, axis, N.packed_forward_i8, a, s, t, width, rows, lambda: False,
                cpu_contract=contract)
            affinity.assert_called_once_with(0)
            old_pool, stack_lease = c.executor, c._executor_lease
            self.assertEqual(retired, [])
            affinity.return_value = {4, 5, 6, 7}
            revised = self.contract(data)
            other = c._run(plan, axis, N.packed_forward_i8, a, s, t, width, rows, lambda: False,
                cpu_contract=revised)
            self.assertIsNot(c.executor, old_pool)
            self.assertEqual(retired, [stack_lease])
            self.assertFalse(any(thread.is_alive() for thread in old_pool._threads))
            self.assertTrue(torch.equal(other, actual))
        self.assertTrue(torch.equal(actual, N.packed_forward_i8(a, s, t, width, rows, validate_reserved=False)))

    def test_late_affinity_after_first_submit_joins_returned_future_before_retiring(self):
        for worker_stops in (False, True):
            with self.subTest(worker_stops=worker_stops):
                self._assert_late_affinity_after_first_submit(worker_stops)

    def _assert_late_affinity_after_first_submit(self, worker_stops):
        C = importlib.import_module(PACKAGE + ".cooperative_projection")
        search = importlib.import_module(PACKAGE + ".measured_cooperative_search")
        data = self.data(); a, s, t, width, rows = data
        first_set, other_set = {0, 1, 2, 3}, {4, 5, 6, 7}
        affinity, contexts, worker_ids, retired = first_set, [], [], []
        entered, finish = threading.Event(), threading.Event()
        origin = threading.get_ident()
        stop = InterruptedError("the original Stop from the first admitted CPU worker")
        policy, _ = self.cpu(); c = C._Controller(policy); self.addCleanup(c.close)
        context_copy = C.copy_context

        def changing_copy():
            nonlocal affinity
            if contexts:
                self.assertTrue(entered.wait(5))
                affinity = other_set
                finish.set()
            contexts.append(c.executor)
            return context_copy()

        def cancelled():
            if threading.get_ident() != origin:
                worker_ids.append(threading.get_ident())
                entered.set()
                self.assertTrue(finish.wait(5))
                if worker_stops: raise stop
            return False

        class StackLease(Lease):
            def release(self):
                retired.extend(thread.is_alive() for thread in contexts[0]._threads)

        policy.reserve_ram = lambda _n, purpose: StackLease() if purpose == "Standard CPU row worker stacks" else Lease()
        with patch.object(C.os, "sched_getaffinity", lambda _pid: affinity, create=True), \
                patch.object(C, "copy_context", changing_copy):
            contract = self.contract(data)
            c._dispatch_binding = c._identity(policy.device_resources)[0]
            plan, axis = S.cpu_row_variants((("cpu", 0, rows),), "rows", rows, contract)[0]
            try:
                kind = InterruptedError if worker_stops else search.CandidateUnavailable
                with self.assertRaises(kind) as caught:
                    c._run(plan, axis, N.packed_forward_i8, a, s, t, width, rows, cancelled, cpu_contract=contract)
            finally:
                finish.set()
        self.assertEqual(len(contexts), 2)
        self.assertEqual(len(set(worker_ids)), 1)
        if worker_stops:
            self.assertIs(caught.exception, stop)
            self.assertEqual(retired, [])
            self.assertIsNotNone(c._executor_lease)
            c.close()
        self.assertEqual(retired, [False])
        self.assertIsNone(c._executor_lease)

    def test_stop_joins_every_cpu_future_before_its_stack_lease_can_retire(self):
        C = importlib.import_module(PACKAGE + ".cooperative_projection")
        data = self.data(); a, s, t, width, rows = data
        contract = self.contract(data)
        policy, _ = self.cpu(); c = C._Controller(policy); self.addCleanup(c.close)
        c._dispatch_binding = c._identity(policy.device_resources)[0]
        plan, axis = S.cpu_row_variants((("cpu", 0, 1),), "samples", rows, contract)[0]
        guard, calls = threading.Lock(), [0]
        def stopped():
            with guard:
                calls[0] += 1
                return calls[0] >= 3
        with patch.object(C, "wait", wraps=C.wait) as joined:
            with self.assertRaises(InterruptedError):
                c._run(plan, axis, N.packed_forward_i8, a, s, t, width, rows, stopped, cpu_contract=contract)
        self.assertTrue(joined.call_args_list)
        self.assertTrue(all(future.done() for future in joined.call_args.args[0]))
        self.assertIsNotNone(c._executor_lease)

    def test_lost_old_stack_release_ack_retains_owner_custody_until_close_retry(self):
        C = importlib.import_module(PACKAGE + ".cooperative_projection")
        data = self.data(); contract = self.contract(data)
        if 4 not in contract["choices"]: self.skipTest("four current CPU workers unavailable")
        policy, _ = self.cpu()
        leases = []
        class Held(Lease):
            def __init__(self): self.fail, self.closed = False, False
            def release(self):
                if self.fail:
                    self.fail = False
                    raise RuntimeError("lost old stack release ACK")
                self.closed = True
        def reserve(*_args): value = Held(); leases.append(value); return value
        policy.reserve_ram = reserve
        c = C._Controller(policy); self.addCleanup(c.close)
        self.assertTrue(c._cpu_pool(2, contract))
        original = c._executor_lease; original.fail = True
        with self.assertRaises(C.ProjectionRetirementPending) as raised:
            c._cpu_pool(4, contract)
        self.assertIs(raised.exception.retirement_owner, c)
        self.assertIs(c._executor_lease, original)
        self.assertFalse(original.closed)
        self.assertTrue(leases[-1].closed)
        c.close()
        self.assertTrue(all(value.closed for value in leases))

    def test_nonsharded_mixed_winner_retires_its_unused_cpu_row_pool(self):
        C = importlib.import_module(PACKAGE + ".cooperative_projection")
        contract = self.contract(self.data())
        policy, _ = self.cpu()
        class Held(Lease):
            closed = False
            def release(self): self.closed = True
        policy.reserve_ram = lambda *_args: Held()
        c = C._Controller(policy); self.addCleanup(c.close)
        self.assertTrue(c._cpu_pool(2, contract))
        lease = c._executor_lease
        c.retire_unused_cpu_pool((("cpu", 0, 32), ("mps", 32, 64)))
        self.assertTrue(lease.closed)
        self.assertIsNone(c.executor); self.assertIsNone(c._executor_lease)

    def test_pressure_reclaims_only_idle_registered_pool_and_real_ram_escrow(self):
        import psutil
        C = importlib.import_module(PACKAGE + ".cooperative_projection")
        ledger_type = importlib.import_module(PACKAGE + ".shared_resource_ledger").SharedResourceLedger
        contract = self.contract(self.data())
        with tempfile.TemporaryDirectory(prefix="omni-cpu-row-idle-quota-") as directory:
            policy, adapter = self.registered()
            ledger = ledger_type(Path(directory) / "quota.sqlite", process_alive=lambda _pid: True)
            process = psutil.Process(); budget = process.memory_info().rss + 64 * 1024 * 1024
            ledger.register_owner("idle-component", 0, budget)
            policy.reserve_ram = lambda amount, _label: ledger.reserve("idle-component", "ram", amount,
                observed_ram_bytes=process.memory_info().rss, ram_budget_bytes=budget, verified=True)
            self.assertTrue(adapter.controller._cpu_pool(2, contract))
            adapter.controller.executor.submit(lambda: None).result()
            self.assertEqual(ledger.status(owner="idle-component")["ownerRamEscrowBytes"], 16 * 1024 * 1024)
            self.assertTrue(C.reclaim_optional_cpu_row_workers(policy))
            self.assertEqual(ledger.status(owner="idle-component")["ownerRamEscrowBytes"], 0)
            self.assertIsNone(adapter.controller.executor)
            self.assertFalse(C.reclaim_optional_cpu_row_workers(policy))
            adapter.close()

    def test_pressure_drops_only_stale_cpu_row_choice_not_gpu_runners_or_neural_data(self):
        C = importlib.import_module(PACKAGE + ".cooperative_projection")
        policy, adapter = self.registered(); contract = self.contract(self.data())
        self.assertTrue(adapter.controller._cpu_pool(2, contract))
        pool = adapter.controller.executor; pool.submit(lambda: None).result()
        lease, clock = adapter.controller._executor_lease, [0]
        adapter.search.clock_ns = lambda: clock[0]
        def run(plan, axis, stop): stop(); clock[0] += 200 if len(plan) > 1 else 1000; return 37
        adapter.search.execute(key="owned timing", binding="actual component", names=("cpu",), incumbent="cpu",
            extents={"rows": 4}, run=run, matches=lambda value, reference: value == reference,
            plan_variants=lambda _plan, _axis: (((("cpu", 0, 2), ("cpu", 2, 4)), "rows"),))
        adapter.last = {**adapter.search.status("owned timing"), "cpuRowWorkers": 2, "cpuThreadPlanSha256": "a" * 64}
        sentinel = Mock(); adapter.controller.runners["mps"] = sentinel
        self.assertTrue(C.reclaim_optional_cpu_row_workers(policy))
        self.assertEqual(adapter.search.status("owned timing")["partitions"], (("cpu", 0, 4),))
        self.assertEqual(adapter.last["cpuRowWorkers"], 1)
        self.assertNotIn("cpuThreadPlanSha256", adapter.last)
        self.assertTrue(adapter.last["idleCPUWorkersReclaimed"])
        self.assertIs(adapter.controller.runners["mps"], sentinel); sentinel.close.assert_not_called()
        self.assertTrue(all(not worker.is_alive() for worker in pool._threads))
        self.assertIsNone(adapter.controller._executor_lease)

    def test_pressure_refuses_active_setup_own_worker_foreign_and_locked_custody(self):
        C = importlib.import_module(PACKAGE + ".cooperative_projection")
        policy, adapter = self.registered(); c = adapter.controller
        contract = self.contract(self.data()); self.assertTrue(c._cpu_pool(2, contract))
        original = c._executor_lease
        self.assertFalse(C.reclaim_optional_cpu_row_workers(SimpleNamespace(_standard_measured_projection=adapter)))
        with c.cpu_operation(): self.assertFalse(C.reclaim_optional_cpu_row_workers(policy))
        with c.cpu_operation(setup=True): self.assertFalse(C.reclaim_optional_cpu_row_workers(policy))
        c._cpu_reclaiming = True
        try:
            self.assertFalse(C.reclaim_optional_cpu_row_workers(policy)); self.assertTrue(c._cpu_reclaiming)
        finally: c._cpu_reclaiming = False
        self.assertFalse(c.executor.submit(lambda: C.reclaim_optional_cpu_row_workers(policy)).result(timeout=2))
        observed = []
        with adapter.lock:
            worker = threading.Thread(target=lambda: observed.append(C.reclaim_optional_cpu_row_workers(policy)))
            worker.start(); worker.join(2)
            self.assertFalse(worker.is_alive())
        self.assertEqual(observed, [False]); self.assertIs(c._executor_lease, original)
        self.assertTrue(C.reclaim_optional_cpu_row_workers(policy))

    def test_pressure_during_pool_growth_or_release_callback_cannot_recurse(self):
        C = importlib.import_module(PACKAGE + ".cooperative_projection")
        policy, adapter = self.registered(); c = adapter.controller
        contract = self.contract(self.data())
        if 4 not in contract["choices"]: self.skipTest("four current CPU workers unavailable")
        observed = []
        class Held(Lease):
            closed = False
            def release(_self):
                observed.append(("release", C.reclaim_optional_cpu_row_workers(policy)))
                _self.closed = True
        policy.reserve_ram = lambda *_args: Held()
        self.assertTrue(c._cpu_pool(2, contract))
        def reserve(*_args):
            observed.append(("setup", C.reclaim_optional_cpu_row_workers(policy)))
            return Held()
        policy.reserve_ram = reserve
        self.assertTrue(c._cpu_pool(4, contract))
        self.assertTrue(C.reclaim_optional_cpu_row_workers(policy))
        self.assertTrue(observed); self.assertTrue(all(not result for _stage, result in observed))

    def test_pressure_close_failure_preserves_stack_charge_and_choice_until_ack_retry(self):
        C = importlib.import_module(PACKAGE + ".cooperative_projection")
        policy, adapter = self.registered(); c = adapter.controller
        contract = self.contract(self.data())
        class Held(Lease):
            fail, closed = True, False
            def release(_self):
                if _self.fail:
                    _self.fail = False
                    raise RuntimeError("unacknowledged idle stack release")
                _self.closed = True
        policy.reserve_ram = lambda *_args: Held()
        self.assertTrue(c._cpu_pool(2, contract)); lease = c._executor_lease
        self.assertFalse(C.reclaim_optional_cpu_row_workers(policy))
        self.assertIs(c._executor_lease, lease); self.assertFalse(lease.closed)
        self.assertFalse(c._cpu_reclaiming)
        self.assertTrue(C.reclaim_optional_cpu_row_workers(policy))
        self.assertTrue(lease.closed); self.assertIsNone(c._executor_lease)

    def test_original_full_shaped_quantization_and_float_epilogue_remain_bit_identical(self):
        tree = ast.parse((Path(__file__).resolve().parents[2] / "engine/omni_core/model.py").read_text())
        names = {"_quantize_activation_int8", "_packed_ternary_forward"}
        declarations = {"_ROUTER_PROJECTION_GROUP", "_CPU_TILED_PREFILL_GEOMETRIES"}
        nodes = [node for node in tree.body if (isinstance(node, ast.FunctionDef) and node.name in names
            or isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id in declarations
                for target in node.targets))]
        namespace = dict(torch=torch, Tuple=typing.Tuple, List=typing.List, Optional=typing.Optional,
            PACKED_TERNARY_OUTPUT_BLOCK=64, packed_forward_i8=N.packed_forward_i8, _packed_kernel=N,
            nullcontext=nullcontext, ContextVar=ContextVar, acceleration_enabled=ACCEL.acceleration_enabled)
        exec(compile(ast.Module(body=nodes, type_ignores=[]), "actual full Standard projection/epilogue", "exec"), namespace)
        policy, owner = self.cpu()
        owner.iter_parallel_connection_records = lambda **_kwargs: ()
        adapter = S._StandardSearch(policy); self.addCleanup(adapter.close)
        a, signs, states, width, rows = self.data(batch=64, rows=128)
        self.contract((a, signs[:64], states[:64], width, 64))
        inputs, scale = a.float() * .03125, torch.tensor([.125])
        ordinary = lambda function, a, s, t, width, rows, _owner: function(a, s, t, width, rows, validate_reserved=False)
        namespace["_native_packed_projection"] = ordinary
        expected = namespace["_packed_ternary_forward"](inputs, signs, width, rows, scale, states, owner)
        calls, clock = [], [0]
        adapter.search.clock_ns = lambda: clock[0]
        execute = adapter.search.execute
        def measured(**kwargs):
            run = kwargs["run"]
            def timed(plan, axis, stop):
                value = run(plan, axis, stop); clock[0] += 1000 // len(plan); return value
            return execute(**{**kwargs, "run": timed})
        def joined(function, a, s, t, width, rows, current_owner):
            calls.append((tuple(a.shape), rows))
            return adapter.execute(function, a, s, t, width, rows, current_owner, transpose=False, cancelled=lambda: False)
        namespace["_native_packed_projection"] = joined
        original_quantization = namespace["_quantize_activation_int8"]
        namespace["_quantize_activation_int8"] = Mock(wraps=original_quantization)
        before_rng = torch.get_rng_state()
        with patch.object(adapter.search, "execute", side_effect=measured):
            actual = namespace["_packed_ternary_forward"](inputs, signs, width, rows, scale, states, owner)
        self.assertTrue(torch.equal(actual.view(torch.uint8), expected.view(torch.uint8)))
        self.assertTrue(torch.equal(before_rng, torch.get_rng_state()))
        self.assertEqual(calls, [((64, width), 64), ((64, width), 64)])
        namespace["_quantize_activation_int8"].assert_called_once()

    def test_model_shortcut_cannot_misread_a_multiworker_plan_as_serial(self):
        tree = ast.parse((Path(__file__).resolve().parents[2] / "engine/omni_core/model.py").read_text())
        node = next(value for value in tree.body if isinstance(value, ast.FunctionDef) and value.name == "_native_packed_projection")
        namespace = {"__package__": PACKAGE, "torch": torch, "acceleration_enabled": ACCEL.acceleration_enabled}
        exec(compile(ast.Module(body=[node], type_ignores=[]), "actual CPU routing seam", "exec"), namespace)
        policy, owner = self.cpu()
        a, s, t = fixture(dtype=torch.int8)
        hint = dict(policy=policy, settings=policy.device_resources.settings, pager=owner._native_core_pager,
            geometry=(a.shape[0], 13, 5), function=N.packed_forward_i8, code=N.packed_forward_i8.__code__,
            uses=0, cadence=256, measured_search=SimpleNamespace(states={}), measured_key="thread-plan", cpu_row_workers=2)
        for workers, allowance in ((2, None), (1, torch.get_num_threads() + 1)):
            hint["cpu_row_workers"], hint["cpu_row_allowance"] = workers, allowance
            owner.__dict__["_cooperative_cpu_projection"] = hint
            marker = object()
            with patch.object(S, "maybe_standard_measured_projection", return_value=marker) as search:
                self.assertIs(namespace["_native_packed_projection"](N.packed_forward_i8, a, s, t, 13, 5, owner), marker)
            search.assert_called_once(); self.assertEqual(hint["uses"], 0)

    def test_only_incumbent_rechecks_stop_and_source_after_real_retirement_and_return(self):
        offload = importlib.import_module(PACKAGE + ".offload")
        ledgers = importlib.import_module(PACKAGE + ".shared_resource_ledger")
        for point, expected in (("retirement", InterruptedError), ("return", RuntimeError),
                                ("retirement activity", RuntimeError), ("return activity", RuntimeError),
                                ("literal settings", RuntimeError)):
            with self.subTest(point=point), tempfile.TemporaryDirectory(prefix="standard-serial-fence-") as temp:
                directory = Path(temp)
                ledger = ledgers.SharedResourceLedger(directory / "scope.sqlite3")
                real = offload.ResourcePolicy(directory, shared_ledger=ledger,
                    shared_resource_owner_id="serial-only-test")
                policy, owner = self.cpu()
                policy.reserve_ram, policy.shared_ledger = real.reserve_ram, ledger
                policy.device_resources.settings["allowStorageSpill"] = True
                adapter = S._StandardSearch(policy)
                a, signs, states = fixture()
                token = None
                if point != "literal settings":
                    lease = real.reserve_ram(65536, "Standard CPU row worker stacks")
                    token = lease._lease.token
                    adapter.controller._executor_lease = lease
                stopped, calls, released = [], [], []
                release, previous = ledger.release, sys.getprofile()

                def retire(actual):
                    release(actual)
                    if actual == token:
                        released.append(actual)
                        if point == "retirement": stopped.append(True)
                        if point == "retirement activity": a[0, 0].add_(1)

                def profile(frame, event, _result):
                    if frame.f_code is N.packed_forward_float.__code__:
                        if event == "call": calls.append(True)
                        if event == "return" and point == "return": signs[0, 0] = 0x55
                        if event == "return" and point == "return activity": a[0, 0].add_(1)
                        if event == "return" and point == "literal settings":
                            policy.device_resources.settings["allowStorageSpill"] = False

                try:
                    with patch.object(ledger, "release", side_effect=retire):
                        try:
                            sys.setprofile(profile)
                            with self.assertRaises(expected):
                                adapter.execute(N.packed_forward_float, a, signs, states, 13, 5, owner,
                                                transpose=False, cancelled=lambda: bool(stopped))
                        finally: sys.setprofile(previous)
                    self.assertEqual(released, [] if token is None else [token])
                    self.assertEqual(len(calls), 0 if point.startswith("retirement") else 1)
                    self.assertIsNone(adapter.last)
                    self.assertNotIn("_cooperative_cpu_projection", owner.__dict__)
                    if token is not None:
                        with ledger._transaction() as db:
                            self.assertIsNone(db.execute("SELECT token FROM leases WHERE token=?", (token,)).fetchone())
                finally: adapter.close()

    def test_only_incumbent_keeps_original_inference_tensor_path(self):
        policy, owner = self.cpu()
        adapter = S._StandardSearch(policy)
        self.addCleanup(adapter.close)
        _a, signs, states = fixture()
        with torch.inference_mode():
            a = _a.clone()
            self.assertTrue(a.is_inference())
            expected = N.packed_forward_float(a, signs, states, 13, 5, validate_reserved=False)
            actual = adapter.execute(N.packed_forward_float, a, signs, states, 13, 5, owner,
                transpose=False, cancelled=lambda: False)
        self.assertTrue(torch.equal(expected.view(torch.uint8), actual.view(torch.uint8)))

    def test_real_tiled_batch_one_keeps_one_original_call_and_no_cpu_qualification(self):
        self.work_gate.stop()  # Actual production threshold, not the tiny gate.
        tree = ast.parse((Path(__file__).resolve().parents[2] / "engine/omni_core/model.py").read_text())
        node = next(value for value in tree.body if isinstance(value, ast.FunctionDef) and value.name == "_native_packed_projection")
        namespace = {"__package__": PACKAGE, "torch": torch, "_packed_kernel": N, "PACKED_TERNARY_OUTPUT_BLOCK": 64,
            "acceleration_enabled": ACCEL.acceleration_enabled}
        exec(compile(ast.Module(body=[node], type_ignores=[]), "actual tiled decode routing seam", "exec"), namespace)
        policy, owner = self.cpu()
        a, s, t, width, rows = self.data(rows=64)
        calls, previous = [], sys.getprofile()
        def trace(frame, event, _arg):
            if event == "call" and frame.f_code is N.packed_forward_i8.__code__: calls.append(True)
        sys.setprofile(trace)
        try:
            for _ in range(21): namespace["_native_packed_projection"](N.packed_forward_i8, a, s, t, width, rows, owner)
        finally:
            sys.setprofile(previous)
            adapter = policy.__dict__.get("_standard_measured_projection")
            if adapter is not None: self.addCleanup(adapter.close)
        self.assertEqual(len(calls), 21)
        self.assertEqual(adapter.search.states, {})
        self.assertIsNone(adapter.controller.executor)
        self.assertEqual(adapter.last["selectionScope"], "incumbent-only-no-compatible-alternative")


if __name__ == "__main__": unittest.main()
