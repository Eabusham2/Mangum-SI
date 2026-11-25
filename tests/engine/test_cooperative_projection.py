"""Tiny CPU numeric and inert dispatch/Main-ledger contracts, not speed proof.

No brain or vendor SDK is constructed. Simulated timing data tests selection;
the real thread-wave test separately checks overlapping CPU/accelerator tasks.
"""
from __future__ import annotations

import importlib
import ast
import copy
import pickle
import functools
import os
from pathlib import Path
import sys
import tempfile
import threading
import types
import unittest
from unittest.mock import Mock, patch
from contextlib import contextmanager

import torch


PACKAGE = "_cooperative_projection_component"
package = types.ModuleType(PACKAGE)
package.__path__ = [str(Path(__file__).resolve().parents[2] / "engine/omni_core")]
sys.modules[PACKAGE] = package
C = importlib.import_module(PACKAGE + ".cooperative_projection")
ACCEL = importlib.import_module(PACKAGE + ".acceleration")
L = importlib.import_module(PACKAGE + ".shared_resource_ledger")
N = importlib.import_module(PACKAGE + ".packed_native_kernel")


def fixture(rows=9, width=17, batch=4):
    codes = (torch.arange(rows * width).reshape(rows, width) * 7 % 3).to(torch.uint8)
    signs = torch.full((rows, (width + 3) // 4), 0x55, dtype=torch.uint8)
    for column in range(width):
        shift = (column % 4) * 2
        signs[:, column // 4] = (signs[:, column // 4] & (255 ^ (3 << shift))) | (codes[:, column] << shift)
    states = ((torch.arange(rows * width).reshape(rows, width) * 11) % 256).to(torch.uint8)
    activity = ((torch.arange(batch * width).reshape(batch, width) * 31 % 256) - 128).to(torch.int8)
    return activity, signs, states


def packed_forward_i8(activity, signs, states, width, rows, *, validate_reserved=False):
    columns = torch.arange(width, dtype=torch.int64)
    codes = (signs.index_select(1, columns // 4).to(torch.int64) >> ((columns % 4) * 2)) & 3
    gain = 1 if states is None else ((states.to(torch.int64) & 15) + 1)
    return activity.to(torch.int64) @ ((codes - 1) * gain).T


class Lease:
    def __init__(self): self.closed = False
    def release(self): self.closed = True
    def __enter__(self): return self
    def __exit__(self, *_): self.release()


def policy_fixture(*, auto=True, graph=True):
    rows = [{"id": "cuda:unit", "executionDevice": "cuda:0", "kind": "gpu", "backend": "cuda", "memoryGroupId": "gpu0", "unifiedMemory": False, "totalBytes": 1 << 30}]
    if graph: rows.append({"id": "graphnpu:intel:0", "executionDevice": "graphnpu:intel:0", "kind": "npu", "backend": "npu", "memoryGroupId": "ram:system", "unifiedMemory": True, "projectionOnly": True})
    manager = types.SimpleNamespace(settings={"allocations": [{"deviceId": row["id"], "enabled": True} for row in rows]}, topology=Mock(return_value={"devices": rows}))
    ledger = types.SimpleNamespace(device_grant=Mock(return_value={"ceiling": 1 << 30, "epoch": 1, "device_id": "cuda:unit", "memory_group_id": "gpu0", "selection_sha256": "a" * 64}))
    leases = []
    def reserve(*_): value = Lease(); leases.append(value); return value
    policy = types.SimpleNamespace(device_resources=manager, shared_ledger=ledger, shared_resource_owner_id="actor", _cooperative_projection_auto=auto, reserve_ram=reserve)
    owner = torch.nn.Module()  # Empty source ownership façade, no brain.
    owner._native_core_pager = types.SimpleNamespace(shared_resource_policy=policy, mutation_revision=0)
    return policy, owner, leases


class FakeRunner:
    def __init__(self, policy, row): self.policy, self.row, self.closed = policy, row, False
    def qualify(self, *_): pass
    def execute(self, function, activity, signs, states, width, rows, cancelled):
        C._check(cancelled)
        return function(activity, signs, states, width, rows, validate_reserved=False)
    def close(self): self.closed = True


class ProjectionContracts(unittest.TestCase):
    def test_owned_gpu_stop_preserves_identity_and_pending_window_without_deadline_fallback(self):
        for operation_stop in (InterruptedError("operation Stop"), C._TooSlow("calibration deadline"), None):
            with self.subTest(stop=type(operation_stop).__name__):
                runner = C._GpuRunner(None, {"executionDevice": "mps"})
                failure = OSError("retirement acknowledgement refused")
                class Window:
                    def __init__(self): self.attempts, self.closed = 0, False
                    def close(self):
                        self.attempts += 1
                        if self.attempts == 1: raise failure
                        self.closed = True
                window = Window()
                def admit(_amount): runner.pending.append(window); return window
                def compute(actual):
                    self.assertIs(actual, window)
                    if operation_stop is not None: raise operation_stop
                    return "completed but not safe to deliver"
                runner._window = admit
                expected = InterruptedError if type(operation_stop) is InterruptedError else C.ProjectionRetirementPending
                with self.assertRaises(expected) as caught:
                    runner.run_owned(4096, compute)
                self.assertEqual(runner.pending, [window])
                self.assertIs(caught.exception.retirement_owner, runner)
                if expected is InterruptedError:
                    self.assertIs(caught.exception, operation_stop)
                    self.assertIs(caught.exception.cleanup_error.__cause__, failure)
                else:
                    self.assertIs(caught.exception.__cause__, failure)
                runner._retire()
                self.assertEqual(runner.pending, [])
                self.assertTrue(window.closed)
                self.assertEqual(window.attempts, 2)

    def setUp(self):
        # This namespace explicitly declares its tiny pure CPU math fixture.
        # Production accepts only the sealed original native primitive.
        seal = patch.multiple(N, _ORIGINAL_STANDARD_I8_OPERATOR=packed_forward_i8,
            _ORIGINAL_STANDARD_I8_CODE=packed_forward_i8.__code__)
        seal.start(); self.addCleanup(seal.stop)
    def test_ephemeral_cpu_hint_is_not_cloned_or_serialized_as_brain_authority(self):
        hint = C._CpuFastPlan(policy=object(), uses=0)
        self.assertIsNone(copy.deepcopy(hint))
        self.assertIsNone(pickle.loads(pickle.dumps(hint)))
    def test_exact_vector_tiles_match_original_standard_at_extremes_and_tile_edges(self):
        for rows, width, batch in ((3, 9, 2), (67, 263, 11), (1, 1, 1)):
            activity, signs, states = fixture(rows, width, batch)
            for strengths in (None, states):
                actual = C._cuda_i8(activity, signs, strengths, width, rows)
                self.assertTrue(torch.equal(actual, packed_forward_i8(activity, signs, strengths, width, rows)))
                self.assertEqual(actual.dtype, torch.int64)

    @unittest.skipUnless(torch.cuda.is_available(), "requires a physical CUDA/ROCm device")
    def test_resident_integer_tiles_keep_actual_cuda_home_and_exact_i64_values(self):
        device = torch.device("cuda", torch.cuda.current_device())
        for rows, width, batch in ((64, 256, 1), (67, 263, 3)):
            activity, signs, strengths = fixture(rows, width, batch)
            expected = packed_forward_i8(activity, signs, strengths, width, rows)
            actual = C._cuda_i8(activity.to(device), signs.to(device), strengths.to(device), width, rows)
            torch.cuda.synchronize(device)
            self.assertEqual(actual.device, device)
            self.assertEqual(actual.dtype, torch.int64)
            self.assertTrue(torch.equal(actual.cpu(), expected))

    def test_cached_layer_projection_dispatches_before_other_routes_and_can_decline(self):
        source = Path(__file__).resolve().parents[2] / "engine/omni_core/model.py"
        node = next(value for value in ast.parse(source.read_text()).body
            if isinstance(value, ast.FunctionDef) and value.name == "_native_packed_projection")
        namespace = {"__package__": PACKAGE, "sys": sys, "acceleration_enabled": ACCEL.acceleration_enabled}
        exec(compile(ast.Module(body=[node], type_ignores=[]), "cached-cuda-layer-dispatch", "exec"), namespace)
        project = namespace["_native_packed_projection"]
        one = types.SimpleNamespace(device=types.SimpleNamespace(type="cuda"))
        module_name = PACKAGE + ".cached_decoder_native"
        cached, ordinary = object(), object()
        direct = Mock(return_value=cached)
        fallback = Mock(return_value=ordinary)
        stub = types.SimpleNamespace(maybe_resident_cached_projection=direct)
        owner = types.SimpleNamespace()
        with patch.dict(sys.modules, {module_name: stub}):
            self.assertIs(project(fallback, one, 1, 2, 3, 4, owner), cached)
            direct.assert_called_once_with(fallback, one, 1, 2, 3, 4, owner, transpose=False)
            fallback.assert_not_called()
            with ACCEL.acceleration_scope(False):
                self.assertIs(project(fallback, one, 1, 2, 3, 4, owner), ordinary)
            direct.assert_called_once()
            direct.return_value = None
            self.assertIs(project(fallback, one, 1, 2, 3, 4, owner), ordinary)
            self.assertIs(project(fallback, one, 1, 2, 3, 4, owner, transpose=True), ordinary)
            self.assertEqual(direct.call_count, 2)

    def test_no_selected_accelerators_and_noneligible_paths_remain_cheap_unchanged(self):
        policy, owner, _ = policy_fixture()
        policy.device_resources.settings["allocations"] = []
        activity, signs, states = fixture()
        for transpose, value in ((False, activity), (True, activity), (False, activity.float())):
            self.assertIsNone(C.maybe_cooperative_projection(packed_forward_i8, value, signs, states, 17, 9, owner, transpose=transpose))
        policy.device_resources.topology.assert_not_called()
        self.assertFalse(hasattr(policy, "_cooperative_projection_controller"))

    def test_gpu_storage_checkbox_does_not_grant_compute_on_explicit_cpu(self):
        policy, owner, _ = policy_fixture(auto=False, graph=False)
        activity, signs, states = fixture()
        self.assertIsNone(C.maybe_cooperative_projection(packed_forward_i8, activity, signs, states, 17, 9, owner))
        policy.device_resources.topology.assert_not_called()

    def test_manual_regional_intent_bypasses_new_auto_dispatch(self):
        policy, owner, _ = policy_fixture()
        policy.device_resources.settings["regionalExecution"] = {"enabled": True}
        activity, signs, states = fixture()
        self.assertIsNone(C.maybe_cooperative_projection(packed_forward_i8, activity, signs, states, 17, 9, owner))
        policy.device_resources.topology.assert_not_called()

    def test_reviewed_operation_cpu_scope_is_not_silently_overridden_by_gpu_auto(self):
        from _cooperative_projection_component.regional_execution import _ACTIVE_REGIONAL
        policy, owner, _ = policy_fixture()
        a, s, t = fixture()
        token = _ACTIVE_REGIONAL.set((object(), "inert-reviewed-epoch", "cpu"))
        try: self.assertIsNone(C.maybe_cooperative_projection(packed_forward_i8, a, s, t, 17, 9, owner))
        finally: _ACTIVE_REGIONAL.reset(token)
        policy.device_resources.topology.assert_not_called()

    def test_private_cpu_trial_skips_both_offload_helpers_without_probes_or_world_callbacks(self):
        from _cooperative_projection_component.operation_auto_registry import PRIVATE_OPERATION
        from _cooperative_projection_component.reply_execution_planner import _WorldCallback
        graph = importlib.import_module(PACKAGE + ".graph_npu_projection")
        policy, owner, _ = policy_fixture()
        policy.device_resources.topology.side_effect = AssertionError("private CPU must not discover accelerators")
        policy.shared_ledger.device_grant.side_effect = AssertionError("private CPU must not inspect GPU grants")
        policy.reserve_ram = Mock(side_effect=AssertionError("private CPU must not reserve offload RAM"))
        policy.require_device = Mock(side_effect=AssertionError("private CPU must not admit offload"))
        callback = Mock(return_value=False)
        policy._learning_cancel_check = _WorldCallback(callback)
        a, s, t = fixture()
        source = Path(__file__).resolve().parents[2] / "engine/omni_core/model.py"
        node = next(value for value in ast.parse(source.read_text()).body
            if isinstance(value, ast.FunctionDef) and value.name == "_native_packed_projection")
        namespace = {"__package__": PACKAGE, "sys": sys, "torch": torch, "acceleration_enabled": ACCEL.acceleration_enabled}
        exec(compile(ast.Module(body=[node], type_ignores=[]), "actual-private-cpu-projection-seam", "exec"), namespace)
        calls = []
        def original(*args, **kwargs):
            calls.append("original CPU operator")
            return packed_forward_i8(*args, **kwargs)
        original.__name__ = "packed_forward_i8"
        token = PRIVATE_OPERATION.set(True)
        try:
            # The genuine wrapped callback would fail here. Neither helper
            # may try calling it, even just to ask whether Stop was pressed.
            with self.assertRaisesRegex(RuntimeError, "private operation"):
                policy._learning_cancel_check()
            with patch.multiple(N, _ORIGINAL_STANDARD_I8_OPERATOR=original, _ORIGINAL_STANDARD_I8_CODE=original.__code__), \
                    patch.object(C, "_Controller", side_effect=AssertionError("private CPU must not create a co-op owner")), \
                    patch.object(graph, "get_graph_npu_runtime", side_effect=AssertionError("private CPU must not call a vendor")):
                self.assertIsNone(C.maybe_cooperative_projection(original, a, s, t, 17, 9, owner))
                self.assertIsNone(graph.maybe_graph_npu_projection(original, a, s, t, 17, 9, owner))
                result = namespace["_native_packed_projection"](original, a, s, t, 17, 9, owner)
        finally:
            PRIVATE_OPERATION.reset(token)
        self.assertTrue(torch.equal(result, packed_forward_i8(a, s, t, 17, 9)))
        self.assertEqual(calls, ["original CPU operator"])
        callback.assert_not_called()
        policy.device_resources.topology.assert_not_called()
        policy.shared_ledger.device_grant.assert_not_called()
        policy.require_device.assert_not_called()
        policy.reserve_ram.assert_not_called()

    def test_real_thread_wave_overlaps_independent_cpu_gpu_npu_shards_and_joins(self):
        policy, _, _ = policy_fixture()
        controller = C._Controller(policy)
        self.addCleanup(controller.close)
        barrier = threading.Barrier(3, timeout=3)
        observed = []
        class Runner(FakeRunner):
            def execute(self, function, *args):
                barrier.wait(); observed.append(self.row["executionDevice"])
                return super().execute(packed_forward_i8, *args)
        controller.runners = {name: Runner(policy, {"executionDevice": name}) for name in ("cuda:0", "graphnpu:intel:0")}
        def cpu(activity, signs, states, width, rows, **kwargs):
            barrier.wait(); observed.append("cpu")
            return packed_forward_i8(activity, signs, states, width, rows, **kwargs)
        activity, signs, states = fixture()
        plan = C._partitions(("cpu", "cuda:0", "graphnpu:intel:0"), 9)
        actual = controller._dispatch(plan, "rows", cpu, activity, signs, states, 17, 9, lambda: False)
        self.assertTrue(torch.equal(actual, packed_forward_i8(activity, signs, states, 17, 9)))
        self.assertCountEqual(observed, ["cpu", "cuda:0", "graphnpu:intel:0"])

    def test_sample_row_and_split_k_partitions_keep_exact_i64_with_uneven_sizes(self):
        policy, _, _ = policy_fixture()
        controller = C._Controller(policy); self.addCleanup(controller.close)
        controller.runners = {name: FakeRunner(policy, {"executionDevice": name}) for name in ("cuda:0", "graphnpu:intel:0")}
        activity, signs, states = fixture(11, 21, 7)
        # Column partitions use packed-byte offsets. The last shard has a
        # partial byte when the logical input width is 21.
        for axis, extent in (("rows", 11), ("samples", 7), ("columns", (21 + 3) // 4)):
            plan = C._partitions(("cpu", "cuda:0", "graphnpu:intel:0"), extent, {"cpu": 2., "cuda:0": 7., "graphnpu:intel:0": 3.})
            actual = controller._dispatch(plan, axis, packed_forward_i8, activity, signs, states, 21, 11, lambda: False)
            self.assertEqual(actual.dtype, torch.int64)
            self.assertTrue(torch.equal(actual, packed_forward_i8(activity, signs, states, 21, 11)))

    def test_queued_cuda_split_k_hands_off_ordered_prefix_while_peer_is_running(self):
        policy, _, leases = policy_fixture()
        controller = C._Controller(policy); self.addCleanup(controller.close)
        cuda = C._GpuRunner(policy, {"executionDevice": "cuda:0"})
        cuda._execution_mode = C._QUEUED_CUDA
        peer_name = "graphnpu:intel:0"
        peer = FakeRunner(policy, {"executionDevice": peer_name})
        controller.runners = {"cuda:0": cuda, peer_name: peer}
        controller._dispatch_binding = controller._identity(policy.device_resources)[0]
        controller.executor = C.ThreadPoolExecutor(max_workers=3)
        executor_submit = controller.executor.submit
        ready, prefix_joined = threading.Event(), threading.Event()
        order, joined, sources = [], [], {}
        def submit(entry, task, piece):
            order.append(piece[0])
            future = executor_submit(entry, task, piece)
            if piece[0] == "cuda:0": future.add_done_callback(lambda _: ready.set())
            return future
        def tagged(name, a, s, t, width, rows):
            if name == "cpu": self.assertTrue(ready.wait(1))  # CUDA finishes first.
            if name == peer_name: self.assertTrue(prefix_joined.wait(1))  # Still working while the prefix joins.
            value = packed_forward_i8(a, s, t, width, rows)
            sources[value.data_ptr()] = name
            self.assertFalse(leases[0].closed)  # Coordination is still held.
            return value
        cuda.execute = lambda _function, a, s, t, w, r, _stop: tagged("cuda:0", a, s, t, w, r)
        peer.execute = lambda _function, a, s, t, w, r, _stop: tagged(peer_name, a, s, t, w, r)
        def cpu(a, s, t, w, r, **_options): return tagged("cpu", a, s, t, w, r)
        original_add = torch.Tensor.add_
        def add(output, value):
            result = original_add(output, value)
            joined.append(sources[value.data_ptr()])
            if len(joined) == 2: prefix_joined.set()
            return result
        a, s, t = fixture(11, 21, 7)
        plan = C._partitions(("cpu", "cuda:0", peer_name), (21 + 3) // 4)
        with patch.object(controller.executor, "submit", side_effect=submit), patch.object(torch.Tensor, "add_", add):
            actual = controller._run(plan, "columns", cpu, a, s, t, 21, 11, lambda: False)
        self.assertEqual(order, ["cuda:0", "cpu", peer_name])
        self.assertEqual(joined, ["cpu", "cuda:0", peer_name])
        self.assertTrue(torch.equal(actual, packed_forward_i8(a, s, t, 21, 11)))
        self.assertTrue(leases[0].closed)

    def calibrate(self, cost):
        policy, owner, leases = policy_fixture()
        controller = C._Controller(policy); self.addCleanup(controller.close)
        activity, signs, states = fixture()
        clock = [0]
        original = controller._run
        observed = []
        def timed(plan, axis, *args):
            observed.append((plan, axis)); value = original(plan, axis, *args); clock[0] += cost(plan); return value
        with patch.object(C, "_GpuRunner", FakeRunner), patch.object(C, "_GraphRunner", FakeRunner), \
                patch.object(C.time, "perf_counter_ns", side_effect=lambda: clock[0]), patch.object(controller, "_run", side_effect=timed):
            result = controller.execute(packed_forward_i8, activity, signs, states, 17, 9, owner, policy.device_resources, lambda: False)
        return controller, policy, owner, leases, activity, signs, states, result, observed

    def test_actual_same_operation_samples_choose_profitable_cooperation_and_cache_fresh_work(self):
        c, policy, owner, _, a, s, t, actual, _ = self.calibrate(lambda plan: 3000 // len(plan) if len(plan) > 1 else 5000 if plan[0][0] == "cpu" else 3000)
        self.assertTrue(c.last["cooperative"])
        self.assertEqual(len(c.last["selectedDevices"]), 3)
        self.assertTrue(c.last["includesUploadComputeReadbackAndCoordination"])
        self.assertFalse(c.last["wholeBrainSpeedMeasured"])
        self.assertTrue(torch.equal(actual, packed_forward_i8(a, s, t, 17, 9)))
        replacement = -a
        actual = c.execute(packed_forward_i8, replacement, s, t, 17, 9, owner, policy.device_resources, lambda: False)
        self.assertTrue(torch.equal(actual, packed_forward_i8(replacement, s, t, 17, 9)))

    def test_slower_hardware_is_not_forced_and_cached_cpu_has_no_topology_or_ram_resample(self):
        c, policy, owner, _, a, s, t, _, _ = self.calibrate(lambda plan: 100 if plan == (("cpu", 0, 9),) else 1000)
        self.assertEqual(c.last["selectedDevices"], ["cpu"])
        policy.device_resources.topology.reset_mock()
        policy.reserve_ram = Mock(side_effect=AssertionError("CPU winner must use original pre-admitted path"))
        actual = c.execute(packed_forward_i8, a, s, t, 17, 9, owner, policy.device_resources, lambda: False)
        self.assertTrue(torch.equal(actual, packed_forward_i8(a, s, t, 17, 9)))
        policy.device_resources.topology.assert_not_called()

    def test_missing_selected_accelerator_is_not_a_silent_cpu_fallback(self):
        c, policy, owner, _, a, s, t, _, _ = self.calibrate(lambda plan: 3000 // len(plan) if len(plan) > 1 else 5000 if plan[0][0] == "cpu" else 3000)
        policy.device_resources.topology.return_value["devices"] = []
        with self.assertRaisesRegex(RuntimeError, "disappeared"):
            c.execute(packed_forward_i8, a, s, t, 17, 9, owner, policy.device_resources, lambda: False)

    def test_online_learning_reuses_geometry_timing_but_always_executes_current_bytes_and_checks_stop(self):
        c, policy, owner, _, a, s, t, _, _ = self.calibrate(lambda plan: 100)
        entry = next(iter(c.cache.values()))
        s[0, 0] ^= 1
        with self.assertRaises(InterruptedError):
            c.execute(packed_forward_i8, a, s, t, 17, 9, owner, policy.device_resources, lambda: True)
        self.assertFalse(entry["lease"].closed)
        for _ in range(32):
            s[0, 0] ^= 1
            actual = c.execute(packed_forward_i8, a, s, t, 17, 9, owner, policy.device_resources, lambda: False)
            self.assertTrue(torch.equal(actual, packed_forward_i8(a, s, t, 17, 9)))
        self.assertIs(next(iter(c.cache.values())), entry)
        self.assertNotEqual(entry["source"], entry["calibratedSource"])

    def test_worker_failure_joins_every_task_before_output_lease_can_retire(self):
        policy, _, _ = policy_fixture()
        c = C._Controller(policy); self.addCleanup(c.close)
        ended, started = threading.Event(), threading.Event()
        class Failing(FakeRunner):
            def execute(self, *args):
                if not started.wait(2): raise AssertionError("peer did not start")
                raise RuntimeError("inert GPU failed")
        class Finishing(FakeRunner):
            def execute(self, *args):
                started.set()
                try: return super().execute(*args)
                finally: ended.set()
        c.runners = {"cuda:0": Failing(policy, {}), "graphnpu:intel:0": Finishing(policy, {})}
        a, s, t = fixture()
        with self.assertRaisesRegex(RuntimeError, "inert GPU"):
            c._dispatch(C._partitions(("cpu", "cuda:0", "graphnpu:intel:0"), 9), "rows", packed_forward_i8, a, s, t, 17, 9, lambda: False)
        self.assertTrue(ended.is_set())

    def test_first_failed_future_signals_and_joins_a_waiting_peer_without_waiting_for_full_job(self):
        policy, _, _ = policy_fixture()
        c = C._Controller(policy); self.addCleanup(c.close)
        started, stopped = threading.Event(), threading.Event()
        class Failing(FakeRunner):
            def execute(self, *_):
                if not started.wait(2): raise AssertionError("peer did not start")
                raise RuntimeError("first shard failed")
        class Waiting(FakeRunner):
            def execute(self, function, a, s, t, width, rows, cancelled):
                started.set()
                if not cancelled.wait(2): raise AssertionError("failed future did not promptly signal its peer")
                stopped.set()
                return packed_forward_i8(a, s, t, width, rows)
        c.runners = {"cuda:0": Failing(policy, {}), "graphnpu:intel:0": Waiting(policy, {})}
        a, s, t = fixture()
        with self.assertRaisesRegex(RuntimeError, "first shard failed"):
            c._dispatch(C._partitions(("cuda:0", "graphnpu:intel:0"), 9), "rows", packed_forward_i8, a, s, t, 17, 9, lambda: False)
        self.assertTrue(stopped.is_set())

    def test_gpu_cleanup_keeps_original_leases_after_lost_bind_ack_and_retries_exact_owner(self):
        policy, _, _ = policy_fixture()
        runner = C._GpuRunner(policy, {"executionDevice": "cuda:0"})
        runner.sample = Mock(return_value={"active": 0, "used": 32, "host": {}, "actual": {"availableBytes": 1}})
        runner._retirement_observation = Mock(return_value={})
        window = C._Window(runner)
        native, ram = Mock(), Mock()
        native.bind_allocated.side_effect = [RuntimeError("lost bind ACK"), None]
        window.native, window.ram, window.touched = native, ram, True
        runner.pending.append(window)
        with patch.object(C, "_sync"):
            with self.assertRaises(C.ProjectionRetirementPending): runner._retire()
            self.assertIs(window.native, native); self.assertIs(window.ram, ram)
            native.release.assert_not_called(); ram.release.assert_not_called()
            runner._retire()
        native.release.assert_called_once()
        ram.shrink_pending.assert_called_once_with(32)
        self.assertEqual(runner.cache_ram, [(ram, 32)])

    def test_cuda_private_staging_keeps_original_ram_and_inputs_until_known_fence(self):
        from _cooperative_projection_component.offload import ResourcePolicy

        with tempfile.TemporaryDirectory() as path:
            ceiling = 1 << 24
            ledger = L.SharedResourceLedger(Path(path) / "quota.sqlite")
            ledger.register_owner("actor", 0, ceiling)
            policy = ResourcePolicy.__new__(ResourcePolicy)
            policy._shared_ledger_instance, policy._shared_owner_registered = ledger, True
            policy._shared_ledger_lock, policy.shared_resource_owner_id = threading.RLock(), "actor"
            status = {"memoryPressure": False, "systemRamBudgetBytes": ceiling, "admissionResidentMemoryBytes": 0,
                "ramAdmissionVerified": True, "separateOwnerMemoryAccounting": False}
            policy.status = Mock(side_effect=[{**status, "memoryPressure": True}, status, status])
            runner = C._GpuRunner(policy, {"executionDevice": "cuda:0"})
            runner.sample = Mock(return_value={"active": 0})
            runner.restore_limit = Mock()
            window = C._Window(runner)
            window.touched = True
            runner.pending.append(window)
            sources = fixture()
            originals = tuple(source.clone() for source in sources)
            self.assertIsNone(window.stage_cpu_inputs(sources))  # Known denial is an ordinary fallback.
            self.assertIsNone(window.pinned_upload)
            pin_oom = getattr(torch, "AcceleratorError", MemoryError)("inert CUDA host allocation failed")
            pin_oom.error_code = 2
            with patch.object(torch, "empty", side_effect=pin_oom):
                self.assertIsNone(window.stage_cpu_inputs(sources))
            self.assertIsNone(window.pinned_upload)
            backing = torch.empty(sum(source.numel() for source in sources), dtype=torch.uint8)
            with patch.object(torch, "empty", return_value=backing) as allocate, patch.object(torch.Tensor, "is_pinned", return_value=True):
                staged = window.stage_cpu_inputs(sources)  # Real RAM ledger; no CUDA or driver is instantiated.
                allocate.assert_called_once_with((backing.numel(),), dtype=torch.uint8, device="cpu", pin_memory=True)
            for source in sources: source.zero_()
            self.assertTrue(all(torch.equal(value, original) for value, original in zip(staged, originals, strict=True)))
            stage = window.pinned_upload
            token = stage.lease._lease.token
            stage.submitted = True
            destination = object()
            window.values.append(destination)
            with patch.object(C, "_sync", side_effect=[OSError("fence acknowledgement lost"), None]):
                with self.assertRaises(C.ProjectionRetirementPending): runner._retire()
                self.assertIs(stage.buffer, backing)
                self.assertEqual(window.values, [destination])
                with ledger._transaction() as db:
                    self.assertEqual(db.execute("SELECT state,bytes FROM leases WHERE token=?", (token,)).fetchone(),
                        ("pending", stage.charge))
                runner._retire()
            self.assertIsNone(stage.buffer)
            self.assertEqual(window.values, [])
            with ledger._transaction() as db:
                self.assertEqual(db.execute("SELECT state,bytes FROM leases WHERE token=?", (token,)).fetchone(),
                    ("allocated", stage.charge))

    def test_cuda_upload_uses_one_pinned_copy_and_reuses_its_known_fence(self):
        # CPU storage stand-ins only; verify transport topology and bytes,
        # not hardware performance or a CUDA/ROCm numerical qualification.
        policy, _, _ = policy_fixture()
        for queued in (True, False):
            with self.subTest(queued=queued):
                runner = C._GpuRunner(policy, {"executionDevice": "cuda:0"})
                runner.sample = Mock(return_value={"active": 0})
                runner.restore_limit = Mock()
                sources = fixture()
                expected = packed_forward_i8(*sources, 17, 9)
                window = C._Window(runner)
                window.touched = True
                if queued:
                    stage = window.pinned_upload = C._PinnedUpload(0)
                    stage.submitted = True
                    stage.buffer = torch.cat([source.view(torch.uint8).view(-1) for source in sources])
                copies, layouts = [], []
                original_to = torch.Tensor.to

                def transport(value, *args, **options):
                    if options.get("device") in ("cuda:0", "cpu"):
                        copies.append((options["device"], value.numel(), options.get("non_blocking", False)))
                        return value.clone()
                    return original_to(value, *args, **options)

                def integer(a, s, t, width, rows, **_):
                    self.assertTrue(all(torch.equal(actual, source) for actual, source in zip((a, s, t), sources)))
                    layouts.extend(value.untyped_storage().data_ptr() for value in (a, s, t))
                    return packed_forward_i8(a, s, t, width, rows)

                def keep(value):
                    window.values.append(value)
                    return value

                with patch.object(torch.Tensor, "to", transport), patch.object(window, "keep", keep), \
                        patch.object(C, "_cuda_i8", integer), patch.object(C, "_sync") as fence:
                    result = runner._compute_uploaded(window, packed_forward_i8, sources, 17, 9, lambda: False, queued=queued)
                    self.assertTrue(window.upload_fenced)
                    window.close()
                    fence.assert_called_once_with("cuda:0")
                self.assertTrue(torch.equal(result, expected))
                self.assertEqual(copies, ([("cuda:0", sum(source.numel() for source in sources), True)] if queued
                    else [("cuda:0", source.numel(), False) for source in sources]) + [("cpu", expected.numel(), False)])
                self.assertEqual(len(set(layouts)), 1 if queued else 3)
                self.assertEqual(window.values, [])

    def test_gpu_cleanup_retries_release_without_rebinding_an_acknowledged_device_lease(self):
        policy, _, _ = policy_fixture()
        runner = C._GpuRunner(policy, {"executionDevice": "cuda:0"})
        runner.sample = Mock(return_value={"active": 0, "used": 32, "host": {}, "actual": {"availableBytes": 1}})
        runner._retirement_observation = Mock(return_value={})
        window = C._Window(runner)
        native, ram = Mock(), Mock()
        native.release.side_effect = [RuntimeError("inert lost post-commit release ACK"), None]
        window.native, window.ram, window.touched = native, ram, True
        runner.pending.append(window)
        with patch.object(C, "_sync"):
            with self.assertRaises(C.ProjectionRetirementPending):
                runner._retire()
            self.assertIs(window.native, native)
            self.assertIs(window.ram, ram)
            ram.shrink_pending.assert_not_called()
            runner._retire()
        native.bind_allocated.assert_called_once()
        self.assertEqual(native.release.call_count, 2)
        ram.shrink_pending.assert_called_once_with(32)
        self.assertEqual(runner.cache_ram, [(ram, 32)])

    def test_calibration_capacity_denial_does_not_make_a_valid_cpu_projection_need_more_rcc(self):
        from _cooperative_projection_component.offload import NeuralStateResourcePause
        policy, owner, _ = policy_fixture()
        c = C._Controller(policy); self.addCleanup(c.close)
        class Unfit(FakeRunner):
            def execute(self, *_args):
                raise NeuralStateResourcePause("inert geometry does not fit this GPU grant", {"enabled": True, "capacityMeasured": True, "remainingBytes": 0})
        a, s, t = fixture()
        with patch.object(C, "_GpuRunner", Unfit), patch.object(C, "_GraphRunner", Unfit):
            actual = c.execute(packed_forward_i8, a, s, t, 17, 9, owner, policy.device_resources, lambda: False)
        self.assertEqual(c.last["selectedDevices"], ["cpu"])
        self.assertTrue(any(row.get("unavailableForGeometry") == "current-resource-capacity" for row in c.last["candidates"]))
        self.assertTrue(torch.equal(actual, packed_forward_i8(a, s, t, 17, 9)))

    def test_cached_selected_route_denial_and_unknown_hardware_remain_failures_not_cpu_substitution(self):
        from _cooperative_projection_component.offload import NeuralStateResourcePause
        c, policy, owner, _, a, s, t, _, _ = self.calibrate(lambda plan: 3000 // len(plan) if len(plan) > 1 else 5000 if plan[0][0] == "cpu" else 3000)
        error = NeuralStateResourcePause("inert chosen GPU no longer fits", {"enabled": True, "capacityMeasured": True, "remainingBytes": 0})
        for runner in c.runners.values(): runner.execute = Mock(side_effect=error)
        with self.assertRaises(NeuralStateResourcePause):
            c.execute(packed_forward_i8, a, s, t, 17, 9, owner, policy.device_resources, lambda: False)

    def test_source_revision_change_during_calibration_cannot_publish_a_timing_plan(self):
        policy, owner, _ = policy_fixture()
        c = C._Controller(policy); self.addCleanup(c.close)
        class Changed(FakeRunner):
            def qualify(self, *_): owner._native_core_pager.mutation_revision += 1
        a, s, t = fixture()
        with patch.object(C, "_GpuRunner", Changed), patch.object(C, "_GraphRunner", Changed):
            with self.assertRaisesRegex(RuntimeError, "source/Main selection changed"):
                c.execute(packed_forward_i8, a, s, t, 17, 9, owner, policy.device_resources, lambda: False)
        self.assertEqual(c.cache, {})


class PluginOperatorContracts(unittest.TestCase):
    def test_wrapped_or_replaced_native_operator_runs_once_without_any_offload_probe(self):
        graph = importlib.import_module(PACKAGE + ".graph_npu_projection")
        source = Path(__file__).resolve().parents[2] / "engine/omni_core/model.py"
        node = next(value for value in ast.parse(source.read_text()).body
            if isinstance(value, ast.FunctionDef) and value.name == "_native_packed_projection")
        namespace = {"__package__": PACKAGE, "torch": torch, "acceleration_enabled": ACCEL.acceleration_enabled}
        exec(compile(ast.Module(body=[node], type_ignores=[]), "actual-plugin-projection-seam", "exec"), namespace)
        original = N._ORIGINAL_STANDARD_I8_OPERATOR
        self.assertTrue(N.is_original_standard_i8_operator(original))
        for wrapped in (False, True):
            with self.subTest(functools_wraps=wrapped):
                policy, owner, _ = policy_fixture()
                policy.device_resources.topology.side_effect = AssertionError("custom operator must not discover offload")
                policy.shared_ledger.device_grant.side_effect = AssertionError("custom operator must not inspect GPU grants")
                policy.reserve_ram = Mock(side_effect=AssertionError("custom operator must not reserve calibration RAM"))
                policy.require_device = Mock(side_effect=AssertionError("custom operator must not admit offload"))
                policy._learning_cancel_check = Mock(side_effect=AssertionError("custom operator must not tick a callback"))
                calls = []
                def custom(activity, signs, states, width, rows, **kwargs):
                    calls.append("custom backend")
                    return torch.full((activity.shape[0], rows), 314159, dtype=torch.int64)
                if wrapped: custom = functools.wraps(original)(custom)
                else: custom.__name__ = original.__name__
                self.assertFalse(N.is_original_standard_i8_operator(custom))
                a, s, t = fixture()
                with patch.object(N, "packed_forward_i8", custom), \
                        patch.object(N, "_library", side_effect=AssertionError("custom operator must not run an original CPU reference")), \
                        patch.object(C, "_Controller", side_effect=AssertionError("custom operator must not create a calibration owner")), \
                        patch.object(graph, "get_graph_npu_runtime", side_effect=AssertionError("custom operator must not call a vendor")):
                    self.assertIsNone(C.maybe_cooperative_projection(custom, a, s, t, 17, 9, owner))
                    self.assertIsNone(graph.maybe_graph_npu_projection(custom, a, s, t, 17, 9, owner))
                    result = namespace["_native_packed_projection"](custom, a, s, t, 17, 9, owner)
                self.assertEqual(calls, ["custom backend"])
                self.assertTrue(torch.equal(result, torch.full((4, 9), 314159, dtype=torch.int64)))
                policy.device_resources.topology.assert_not_called()
                policy.shared_ledger.device_grant.assert_not_called()
                policy.reserve_ram.assert_not_called()
                policy.require_device.assert_not_called()
                policy._learning_cancel_check.assert_not_called()

    def test_original_function_with_replaced_code_is_not_a_sealed_primitive(self):
        original = N._ORIGINAL_STANDARD_I8_OPERATOR
        before = original.__code__
        def changed(*args, **kwargs): return None
        try:
            original.__code__ = changed.__code__
            self.assertFalse(N.is_original_standard_i8_operator(original))
        finally:
            original.__code__ = before
        self.assertTrue(N.is_original_standard_i8_operator(original))


class OptionalProjectionTransportContracts(unittest.TestCase):
    def test_i32_limbs_decode_on_cpu_without_requiring_device_i64_storage(self):
        K = importlib.import_module(PACKAGE + ".optional_packed_kernels")
        policy, _, _ = policy_fixture()
        # Tiny CPU DATA exercises the closed body, not a hardware receipt.
        runner = C._OptionalRunner(policy, {"executionDevice": "cpu", "backend": "xpu"})
        a, s, t = fixture(9, 67, 3)
        kept, events = [], []
        def keep(value):
            kept.append(value.dtype)
            self.assertNotEqual(value.dtype, torch.int64)
            return value
        window = types.SimpleNamespace(keep=keep, touched=False)
        @contextmanager
        def audit(device, **kwargs):
            self.assertTrue(kwargs["strict_composites"])
            events.append(("enter", device))
            try: yield
            finally: events.append(("exit", device))
        with patch.object(K, "_optional_native_dispatch", side_effect=audit), patch.object(C, "_sync"):
            actual = runner._compute(window, packed_forward_i8, a, s, t, 67, 9, lambda: False)
        self.assertTrue(torch.equal(actual, packed_forward_i8(a, s, t, 67, 9)))
        self.assertEqual(kept, [torch.int8, torch.uint8, torch.uint8, torch.int32])
        self.assertEqual(events, [("enter", "cpu"), ("exit", "cpu")])
        self.assertIsNone(runner.receipt)

    def test_new_optional_dispatch_rejects_generic_cpu_fallback_for_every_backend(self):
        K = importlib.import_module(PACKAGE + ".optional_packed_kernels")
        operation = torch.ops.aten.add.Tensor
        for backend in ("npu", "tpu", "lpu", "xpu"):
            with self.subTest(backend=backend):
                key = "XPU" if backend == "xpu" else "PrivateUse1"
                runtime = types.SimpleNamespace(_C=types.SimpleNamespace(
                    _dispatch_key_for_device=lambda _value, key=key: key,
                    _get_privateuse1_backend_name=lambda backend=backend: backend,
                    _dispatch_has_kernel_for_dispatch_key=lambda _name, _key: False))
                with self.assertRaisesRegex(K.NativePackedKernelNotQualified, "no native device kernel"):
                    K._require_optional_native_operator(runtime, operation, backend)
                runtime._C._dispatch_has_kernel_for_dispatch_key = lambda _name, selected, key=key: selected == key
                self.assertIsNone(K._require_optional_native_operator(runtime, operation, backend))
                runtime._C._dispatch_key_for_device = lambda _value: "CPU"
                with self.assertRaisesRegex(K.NativePackedKernelNotQualified, "foreign device dispatch"):
                    K._require_optional_native_operator(runtime, operation, backend)

    def test_selected_device_composite_cannot_hide_cpu_arithmetic_between_transfers(self):
        K = importlib.import_module(PACKAGE + ".optional_packed_kernels")
        values = torch.tensor([1, 2], dtype=torch.int32)
        # Deliberately inert dispatch metadata; the fallback body runs tiny
        # CPU DATA so the audit can be exercised without a vendor device.
        facade = types.SimpleNamespace(Tensor=torch.Tensor, _C=types.SimpleNamespace(
            _dispatch_key_for_device=lambda _: "PrivateUse1", _get_privateuse1_backend_name=lambda: "tpu",
            _dispatch_has_kernel_for_dispatch_key=lambda _name, key: key == "CompositeExplicitAutograd",
            DispatchKey=torch._C.DispatchKey))
        class CpuComposite:
            _schema = torch.ops.aten._to_copy.default._schema
            def _op_dk(self, key, tensor, **kwargs): return tensor + 1
        with patch.object(K, "torch", facade):
            mode = K._optional_native_dispatch("tpu:0", strict_composites=True)
            with self.assertRaisesRegex(K.NativePackedKernelNotQualified, "composite attempted CPU data arithmetic"):
                mode.__torch_dispatch__(CpuComposite(), (), (values,), {"device": "tpu:0"})
            self.assertEqual(mode.composite_depth, 0)

    def test_packed_optional_cancellation_is_checked_within_bounded_column_work(self):
        K = importlib.import_module(PACKAGE + ".optional_packed_kernels")
        a, s, t = fixture(9, 257, 3)
        calls = []
        def cancelled(): calls.append(1); return len(calls) >= 4
        with patch.object(K, "_coefficients", wraps=K._coefficients) as coefficient:
            with self.assertRaises(InterruptedError):
                K.packed_i8_limbs(a, s, t, codec="standard16", width=257, rows=9, cancelled=cancelled)
        self.assertEqual(len(calls), 4)
        self.assertEqual(coefficient.call_count, 16)

    def test_npu_cpu_fallback_override_never_gets_narrow_native_qualification(self):
        policy, _, _ = policy_fixture()
        runner = C._OptionalRunner(policy, {"executionDevice": "npu:0", "backend": "npu"})
        with patch.dict(os.environ, {"TORCH_NPU_FALLBACK_CPU_DISABLE": "0"}), patch.object(C, "optional_device_snapshot") as probe:
            with self.assertRaisesRegex(RuntimeError, "fallback disabled"):
                runner.qualify(packed_forward_i8, ("inert",), lambda: False)
        probe.assert_not_called()
        self.assertIsNone(runner.receipt)

    def test_missing_registered_sdk_is_not_qualified_and_cleanup_does_not_touch_hardware(self):
        policy, _, _ = policy_fixture()
        runner = C._OptionalRunner(policy, {"executionDevice": "tpu:0", "backend": "tpu"})
        with patch.object(C, "optional_device_snapshot", side_effect=RuntimeError("inert missing SDK")):
            with self.assertRaisesRegex(RuntimeError, "missing SDK"):
                runner.qualify(packed_forward_i8, ("inert",), lambda: False)
        with patch.object(C, "_sync", side_effect=AssertionError("unused SDK must not execute")):
            runner.close()
        self.assertTrue(runner.closed)
        self.assertIsNone(runner.receipt)

    def test_optional_provider_and_version_replacement_invalidate_runtime_identity(self):
        row = {"id": "physical", "executionDevice": "lpu:0", "backend": "lpu", "memoryGroupId": "HBM", "totalBytes": 65536}
        first = types.SimpleNamespace(__name__="inert_lpu_vendor", __version__="1")
        with patch.object(torch, "lpu", first, create=True):
            identity = C._optional_identity(row)
            first.__version__ = "2"
            self.assertNotEqual(identity, C._optional_identity(row))
            first.__version__ = "1"
            with patch.object(torch, "lpu", types.SimpleNamespace(__name__="inert_lpu_vendor", __version__="1")):
                self.assertNotEqual(identity, C._optional_identity(row))


class SharedCudaTransportContracts(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="omni-shared-cuda-transport-")
        self.addCleanup(temporary.cleanup)
        self.ledger = L.SharedResourceLedger(Path(temporary.name) / "ledger.sqlite", process_alive=lambda _: True)
        self.ledger.register_owner("actor", 0, 1000)
        with self.ledger._transaction() as db:
            db.execute("CREATE TABLE active_runtime_ram(owner TEXT PRIMARY KEY,budget INTEGER,maximum INTEGER,minimum INTEGER,demand INTEGER,mode TEXT,epoch INTEGER,pid INTEGER,session TEXT)")
            db.execute("CREATE TABLE active_runtime_devices(owner TEXT,device_id TEXT,execution_device TEXT,memory_group_id TEXT,ceiling INTEGER,shared_with_ram INTEGER,epoch INTEGER,pid INTEGER,session TEXT,selection_sha256 TEXT,PRIMARY KEY(owner,device_id))")
            db.execute("INSERT INTO active_runtime_ram VALUES(?,?,?,?,?,?,?,?,?)", ("actor", 1000, 1000, 0, 1, "manual", 1, os.getpid(), "main"))
            db.execute("INSERT INTO active_runtime_devices VALUES(?,?,?,?,?,?,?,?,?,?)", ("actor", "apu", "cuda:0", "ram:system", 500, 1, 1, os.getpid(), "main", "a" * 64))

    def ram(self, size=64):
        value = self.ledger.reserve("actor", "ram", size, observed_ram_bytes=0, ram_budget_bytes=1000, verified=True)
        self.addCleanup(value.release)
        return value

    def reserve(self, escrow=None, patch_row=None):
        def observe(grant):
            return {"deviceId": "apu", "executionDevice": "cuda:0", "memoryGroupId": "ram:system", "backend": "cuda",
                "enabled": True, "sharedWithRam": True, "capacityMeasured": True, "allocatedBytes": 0,
                "ceilingBytes": 500, "remainingBytes": 500, "tensorStorageSupported": True,
                "retainedStorageSupported": False, "nativeComputeSupported": False, **(patch_row or {})}
        lease = self.ledger.reserve_device_allocation("actor", "cuda:0", 16, observe=observe, apply_limit=lambda *_: None,
            maximum_growth_bytes=64, byte_storage=True, shared_ram_escrow=escrow)
        self.addCleanup(lease.release)
        return lease

    def test_shared_cuda_transport_requires_exact_pending_ram_escrow_and_does_not_claim_native_math(self):
        with self.assertRaises(L.SharedQuotaPause): self.reserve()
        ram = self.ram()
        lease = self.reserve(ram)
        self.assertFalse(lease.observer()["nativeComputeSupported"])
        with self.assertRaises(L.SharedQuotaPause): ram.release()
        with self.assertRaises(L.SharedQuotaPause): ram.shrink_pending(32)
        with self.assertRaises(L.SharedQuotaPause): ram.mark_allocated()
        lease.release(); ram.release()

    def test_ram_token_cannot_be_reused_forged_released_or_too_small(self):
        for size in (32, 128):
            with self.assertRaises(L.SharedQuotaPause): self.reserve(self.ram(size))
        ram = self.ram(); first = self.reserve(ram); first.release()
        with self.assertRaises(L.SharedQuotaPause): self.reserve(ram)
        revoked = self.ram(); revoked.release()
        with self.assertRaises(L.SharedQuotaPause): self.reserve(revoked)
        with self.assertRaises(ValueError): self.reserve(types.SimpleNamespace(token=ram.token, kind="ram", ledger=self.ledger))

    def test_shared_tensor_flag_and_main_physical_grant_remain_mandatory(self):
        for changes in ({"tensorStorageSupported": False}, {"sharedWithRam": False}, {"memoryGroupId": "foreign"},
                {"deviceId": "foreign"}, {"capacityMeasured": False}, {"enabled": False}, {"executionDevice": "cuda:1"}):
            with self.assertRaises(L.SharedQuotaPause): self.reserve(self.ram(), changes)

    def test_shared_optional_transport_uses_current_ram_escrow_without_recommended_limit_or_setter(self):
        for backend in ("npu", "tpu", "lpu", "xpu"):
            with self.subTest(backend=backend):
                name = backend + ":0"
                with self.ledger._transaction() as db:
                    db.execute("UPDATE active_runtime_devices SET device_id=?,execution_device=?", ("shared-chip", name))
                row = {"id": "shared-chip", "executionDevice": name, "backend": backend, "memoryGroupId": "ram:system",
                    "unifiedMemory": True, "totalBytes": 1000}
                actual = {**row, "allocatedBytes": 0, "reservedBytes": 0, "availableBytes": 1000}
                budget = {"deviceId": "shared-chip", "executionDevice": name, "backend": backend, "memoryGroupId": "ram:system",
                    "sharedWithRam": True, "enabled": True, "capacityMeasured": True, "ceilingBytes": 500, "remainingBytes": 500,
                    "allocatedBytes": 0, "tensorStorageSupported": True, "retainedStorageSupported": False, "nativeComputeSupported": False}
                manager = types.SimpleNamespace(_entry=lambda *_args, **_kwargs: (actual, budget),
                    device_budget=lambda *_args, **_kwargs: budget)
                policy = types.SimpleNamespace(device_resources=manager, shared_ledger=self.ledger, shared_resource_owner_id="actor",
                    status=lambda **_: {}, require_device=lambda *_: budget, reserve_ram=lambda size, *_: self.ram(size))
                runner = C._OptionalRunner(policy, row)
                with patch.object(C, "optional_allocator_limit", return_value=False) as cap:
                    window = runner._window(16)
                    self.assertFalse(window.native.observer()["nativeComputeSupported"])
                    cap.assert_called_once_with(torch, name, .5)
                    window.close(); runner._retire(); runner.close()
                self.assertTrue(runner.closed)
                self.assertEqual(self.ledger.status()["ramEscrowBytes"], 0)

    def test_real_same_pool_pending_envelope_denial_is_classified_only_after_retirement(self):
        amount = 128 * 1024 * 1024
        self.ledger.register_owner("actor", 0, amount * 4)
        with self.ledger._transaction() as db:
            db.execute("UPDATE active_runtime_ram SET budget=?,maximum=?", (amount * 4, amount * 4))
            db.execute("UPDATE active_runtime_devices SET ceiling=?", (amount,))
            db.execute("INSERT INTO active_runtime_devices VALUES(?,?,?,?,?,?,?,?,?,?)",
                ("actor", "xpu-chip", "xpu:0", "ram:system", amount, 1, 1, os.getpid(), "main", "a" * 64))
        def reserve_ram(size, *_):
            lease = self.ledger.reserve("actor", "ram", size, observed_ram_bytes=0, ram_budget_bytes=amount * 4, verified=True)
            self.addCleanup(lease.release)
            return lease
        first_ram = reserve_ram(8 * 1024 * 1024)
        def observation(grant):
            return {"deviceId": grant["device_id"], "executionDevice": grant["execution_device"],
                "backend": grant["execution_device"].split(":")[0], "memoryGroupId": "ram:system", "sharedWithRam": True,
                "enabled": True, "capacityMeasured": True, "allocatedBytes": 0, "tensorStorageSupported": True,
                "retainedStorageSupported": False, "nativeComputeSupported": False, "ceilingBytes": amount, "remainingBytes": amount}
        first = self.ledger.reserve_device_allocation("actor", "cuda:0", 16, observe=observation,
            apply_limit=lambda *_: None, maximum_growth_bytes=8 * 1024 * 1024, byte_storage=True, shared_ram_escrow=first_ram)
        self.addCleanup(first.release)
        row = {"id": "xpu-chip", "executionDevice": "xpu:0", "backend": "xpu", "memoryGroupId": "ram:system", "unifiedMemory": True, "totalBytes": amount * 4}
        actual = {**row, "allocatedBytes": 0, "reservedBytes": 0, "availableBytes": amount * 4}
        budget = observation(self.ledger.device_grant("actor", "xpu:0"))
        manager = types.SimpleNamespace(_entry=lambda *_args, **_kwargs: (actual, budget), device_budget=lambda *_args, **_kwargs: budget)
        policy = types.SimpleNamespace(device_resources=manager, shared_ledger=self.ledger, shared_resource_owner_id="actor",
            status=lambda **_: {}, require_device=lambda *_: budget, reserve_ram=reserve_ram)
        runner = C._OptionalRunner(policy, row)
        a, s, t = fixture()
        with patch.object(C, "optional_allocator_limit", return_value=False), patch.object(runner, "_compute", side_effect=AssertionError("denied window must not execute")):
            with self.assertRaises(L.SharedQuotaPause) as caught:
                runner.execute(packed_forward_i8, a, s, t, 17, 9, lambda: False)
        self.assertTrue(caught.exception.cooperative_projection_capacity_denied)
        self.assertIsNone(getattr(caught.exception, "retirement_owner", None))
        self.assertEqual(runner.pending, [])
        self.assertEqual(self.ledger.status()["ramEscrowBytes"], 8 * 1024 * 1024)
        runner.close()


@unittest.skipUnless(os.environ.get("OMNI_TEST_REAL_MPS_OPERATOR") == "1" and torch.backends.mps.is_available(),
    "explicit bounded real-MPS operator smoke only; never a brain")
class RealMpsProjectionSmoke(unittest.TestCase):
    def test_actual_tiny_metal_projection_matches_cpu_under_test_only_main_grant(self):
        # Real device arithmetic, synthetic Main fixture: this is NOT evidence
        # that a saved brain, live app grant or global workload is validated.
        import psutil
        N = importlib.import_module(PACKAGE + ".packed_native_kernel")
        with tempfile.TemporaryDirectory(prefix="omni-projection-mps-smoke-") as directory:
            ledger = L.SharedResourceLedger(Path(directory) / "quota.sqlite", process_alive=lambda _: True)
            ram_budget = psutil.Process().memory_info().rss + 256 * 1024 * 1024
            ledger.register_owner("tiny-operator", 0, ram_budget)
            gpu_budget = min(128 * 1024 * 1024, torch.mps.recommended_max_memory())
            with ledger._transaction() as db:
                db.execute("CREATE TABLE active_runtime_ram(owner TEXT PRIMARY KEY,budget INTEGER,maximum INTEGER,minimum INTEGER,demand INTEGER,mode TEXT,epoch INTEGER,pid INTEGER,session TEXT)")
                db.execute("CREATE TABLE active_runtime_devices(owner TEXT,device_id TEXT,execution_device TEXT,memory_group_id TEXT,ceiling INTEGER,shared_with_ram INTEGER,epoch INTEGER,pid INTEGER,session TEXT,selection_sha256 TEXT,PRIMARY KEY(owner,device_id))")
                db.execute("INSERT INTO active_runtime_ram VALUES(?,?,?,?,?,?,?,?,?)", ("tiny-operator", ram_budget, ram_budget, 0, 1, "manual", 1, os.getpid(), "operator-smoke"))
                db.execute("INSERT INTO active_runtime_devices VALUES(?,?,?,?,?,?,?,?,?,?)", ("tiny-operator", "mps:0", "mps", "ram:system", gpu_budget, 1, 1, os.getpid(), "operator-smoke", "b" * 64))
            row = {"id": "mps:0", "executionDevice": "mps", "backend": "mps", "kind": "gpu", "memoryGroupId": "ram:system", "unifiedMemory": True,
                "totalBytes": psutil.virtual_memory().total, "nativeComputeSupported": True}
            def entry(*_args, **_kwargs):
                value = {**row, "allocatedBytes": torch.mps.current_allocated_memory(), "reservedBytes": torch.mps.driver_allocated_memory(),
                    "availableBytes": torch.mps.recommended_max_memory() - torch.mps.driver_allocated_memory(), "recommendedLimitBytes": torch.mps.recommended_max_memory()}
                return value, {"ceilingBytes": gpu_budget}
            def budget(*args, **kwargs):
                actual, _ = entry()
                used = max(actual["allocatedBytes"], actual["reservedBytes"])
                return {"deviceId": "mps:0", "executionDevice": "mps", "memoryGroupId": "ram:system", "backend": "mps",
                    "sharedWithRam": True, "capacityMeasured": True, "enabled": True, "nativeComputeSupported": True,
                    "ceilingBytes": gpu_budget, "remainingBytes": max(0, gpu_budget - used), "allocatedBytes": used}
            manager = types.SimpleNamespace(_entry=entry, device_budget=budget,
                apply_allocator_limit=lambda *_args, **_kwargs: torch.mps.set_per_process_memory_fraction(gpu_budget / torch.mps.recommended_max_memory()))
            policy = types.SimpleNamespace(device_resources=manager, shared_ledger=ledger, shared_resource_owner_id="tiny-operator",
                status=lambda **_: {}, require_device=lambda *_: budget(),
                reserve_ram=lambda size, *_: ledger.reserve("tiny-operator", "ram", size,
                    observed_ram_bytes=psutil.Process().memory_info().rss, ram_budget_bytes=ram_budget, verified=True))
            runner = C._GpuRunner(policy, row)
            controller = C._Controller(policy)
            controller.runners["mps:0"] = runner
            try:
                runner.qualify(N.packed_forward_i8, ("real-mps-operator-smoke",), lambda: False)
                activity, signs, states = fixture(17, 73, 3)
                actual = runner.execute(N.packed_forward_i8, activity, signs, states, 73, 17, lambda: False)
                expected = N.packed_forward_i8(activity, signs, states, 73, 17, validate_reserved=False)
                self.assertTrue(torch.equal(actual, expected))
                self.assertIsNotNone(runner.receipt)

                model = importlib.import_module(PACKAGE + ".model")
                inputs, scale = activity.float(), torch.tensor(0.03125)
                ordinary = model._packed_ternary_forward(inputs, signs, 73, 17, scale, connection_state=states)
                for axis, extent in (("rows", 17), ("columns", (73 + 3) // 4)):
                    plan = C._partitions(("cpu", "mps:0"), extent)
                    joined = controller._dispatch(plan, axis, N.packed_forward_i8, activity, signs, states, 73, 17, lambda: False)
                    self.assertTrue(torch.equal(joined, expected))

                    def partition(function, activity, signs, states, width, rows, _owner, *, transpose=False):
                        self.assertFalse(transpose)
                        return controller._dispatch(plan, axis, function, activity, signs, states, width, rows, lambda: False)

                    with patch.object(model, "_native_packed_projection", side_effect=partition):
                        scaled = model._packed_ternary_forward(inputs, signs, 73, 17, scale, connection_state=states)
                    self.assertTrue(torch.equal(scaled.view(torch.uint8), ordinary.view(torch.uint8)))
            finally:
                controller.close()
                torch.mps.set_per_process_memory_fraction(1.)


if __name__ == "__main__": unittest.main()
