"""Inert routing/custody DATA and tiny CPU assembly, never GPU speed proof.

CPU oracle doubles stand in for the separately tested ABI3/math primitives.
The concurrency checks run real threads, but their accelerator names are
metadata only: no brain, driver, SDK installation or device allocation runs.
"""
import importlib
import copy
import pickle
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import threading
import types
import unittest
import weakref
from unittest.mock import Mock, patch

import torch


ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "_basic_measured_projection_component"
if PACKAGE not in sys.modules:
    package = types.ModuleType(PACKAGE)
    package.__path__ = [str(ROOT / "engine/omni_core")]
    sys.modules[PACKAGE] = package
M = importlib.import_module(PACKAGE + ".basic_measured_projection")
L = importlib.import_module(PACKAGE + ".basic_ternary_layout")
C = importlib.import_module(PACKAGE + ".basic_ternary_codec")


class Lease:
    def __init__(self): self.closed = False
    def release(self): self.closed = True


class Policy:
    def __init__(self, names=("cuda:0", "xpu:0")):
        self.rows = [{"id": "physical-" + name, "executionDevice": name,
            "kind": "gpu" if name.split(":")[0] in {"cuda", "xpu", "mps"} else name.split(":")[0],
            "backend": name.split(":")[0], "memoryGroupId": "pool-" + name,
            "unifiedMemory": name == "mps", "totalBytes": 1024 ** 3} for name in names]
        self.device_resources = types.SimpleNamespace(settings={"allocations": [
            {"deviceId": row["id"], "enabled": True} for row in self.rows]},
            topology=lambda: {"devices": self.rows})
        def grant(owner, name):
            row = next(item for item in self.rows if item["executionDevice"] == name)
            return {"device_id": row["id"], "memory_group_id": row["memoryGroupId"],
                "ceiling": 512 * 1024 ** 2, "epoch": 1, "selection_sha256": "a" * 64}
        self.shared_ledger = types.SimpleNamespace(device_grant=Mock(side_effect=grant))
        self.shared_resource_owner_id = "inert-owner"
        self._cooperative_basic_projection_auto = True
        self.leases = []
    def reserve_ram(self, *_):
        lease = Lease(); self.leases.append(lease); return lease


class Runner:
    def __init__(self, policy, row, oracle):
        self.policy, self.row, self.oracle, self.closed = policy, row, oracle, False
    def qualify_basic(self, *_): pass
    def execute_region(self, activity, buffers, layout, operation, first, end, cancelled):
        M._check(cancelled)
        return self.oracle(activity, layout, operation)[:, first:end]
    def _retire(self): pass
    def close(self): self.closed = True


class BasicMeasuredProjectionContracts(unittest.TestCase):
    def setUp(self):
        self.policy = Policy()
        self.owner = types.SimpleNamespace(_policy=self.policy)
        self.controller = M.BasicMeasuredProjection(self.owner)
        self.owner._basic_measured_projection = self.controller
        self.addCleanup(lambda: self.controller.close())
        self.layout = L.BasicOwnerLayout(4, 7)
        self.dense = (torch.arange(28).remainder(3).reshape(4, 7) - 1).double()
        self.origin = threading.get_ident()
        def require():
            self.assertEqual(threading.get_ident(), self.origin, "source custody must remain on original thread")
        self.source = types.SimpleNamespace(require=Mock(side_effect=require))
        self.automatic = patch.object(M, "measured_basic_enabled", return_value=True)
        self.automatic.start(); self.addCleanup(self.automatic.stop)
        for row in self.policy.rows:
            name = row["executionDevice"]
            self.controller.runners[name] = Runner(self.policy, row, self.oracle)
            self.controller.qualifications[name] = ("fixture", name)

    def oracle(self, activity, layout, operation):
        return ((activity.double() @ self.dense.T) if operation == "forward" else
            (activity.double() @ self.dense)).float()

    def cpu(self, functions, activity, buffers, layout, operation, first, end, cancelled):
        M._check(cancelled)
        return self.oracle(activity, layout, operation)[:, first:end]

    def dispatch(self, activity, operation, plan, axis):
        binding = self.controller.identity()[0]
        with patch.object(M, "_cpu_region", side_effect=self.cpu):
            return self.controller._dispatch(self.source, activity, (), {}, self.layout,
                operation, plan, axis, binding, lambda: False)

    def test_sample_and_independent_output_partitions_preserve_forward_and_adjoint(self):
        activity = torch.arange(35).reshape(5, 7).float() / 8
        for plan, axis in (((('cpu', 0, 2), ('cuda:0', 2, 5)), 'samples'),
                ((('cuda:0', 0, 2), ('xpu:0', 2, 4)), 'rows')):
            torch.testing.assert_close(self.dispatch(activity, "forward", plan, axis),
                self.oracle(activity, self.layout, "forward"), rtol=0, atol=0)
        gradient = torch.arange(20).reshape(5, 4).float() / 4
        torch.testing.assert_close(self.dispatch(gradient, "input-adjoint",
            (("cpu", 0, 3), ("cuda:0", 3, 7)), "rows"),
            self.oracle(gradient, self.layout, "input-adjoint"), rtol=0, atol=0)

    def test_real_thread_wave_never_calls_source_guard_off_origin_thread(self):
        barrier = threading.Barrier(3)
        lock, live = threading.Lock(), [0, 0]
        def overlap(activity, layout, operation):
            with lock:
                live[0] += 1; live[1] = max(live[1], live[0])
            try:
                barrier.wait(timeout=3)
                return self.oracle(activity, layout, operation)
            finally:
                with lock: live[0] -= 1
        for runner in self.controller.runners.values(): runner.oracle = overlap
        def cpu(*args):
            return overlap(args[1], args[3], args[4])[:, args[5]:args[6]]
        activity = torch.ones((3, 7))
        binding = self.controller.identity()[0]
        with patch.object(M, "_cpu_region", side_effect=cpu):
            value = self.controller._dispatch(self.source, activity, (), {}, self.layout, "forward",
                (("cpu", 0, 1), ("cuda:0", 1, 2), ("xpu:0", 2, 3)), "samples", binding, lambda: False)
        torch.testing.assert_close(value, self.oracle(activity, self.layout, "forward"))
        self.assertEqual(live, [0, 3])
        self.assertEqual(self.source.require.call_count, 2)

    def test_all_device_kinds_are_considered_from_metadata_not_stable_id_prefix(self):
        self.controller.close()
        self.policy = Policy(("cuda:0", "mps", "xpu:0", "npu:0", "tpu:0", "lpu:0"))
        self.owner = types.SimpleNamespace(_policy=self.policy)
        self.controller = M.BasicMeasuredProjection(self.owner)
        binding, candidates = self.controller.identity()
        self.assertEqual({row["executionDevice"] for row in candidates},
            {"cuda:0", "mps", "xpu:0", "npu:0", "tpu:0", "lpu:0"})
        self.assertEqual(len(binding[-1]), 6)
        row = candidates[0]
        self.policy.shared_ledger.device_grant = Mock(return_value={"device_id": "foreign", "memory_group_id": row["memoryGroupId"]})
        with self.assertRaisesRegex(RuntimeError, "Main grant"):
            self.controller.identity()

    def auto_transport_manager(self, allocations):
        resources = importlib.import_module(PACKAGE + ".device_resources")
        for row in self.policy.rows:
            row.update(nativeComputeSupported=False, tensorStorageSupported=True,
                availableBytes=512 * 1024 ** 2, allocatedBytes=0, reservedBytes=0)
        settings = {"version": 1, "allocations": allocations, "allowStorageSpill": False,
                    "autoIncreaseStorage": False, "storageDirectories": []}
        self.policy.device_resources = resources.DeviceResourceManager(settings, policy=self.policy,
            topology_provider=lambda: {"devices": self.policy.rows})
        return self.policy.device_resources

    def test_live_and_resume_use_default_on_cuda_without_changing_disabled_xpu_setting(self):
        disabled = {"deviceId": "physical-xpu:0", "enabled": False, "mode": "manual", "percent": 45,
                    "autoIncrease": False}
        manager = self.auto_transport_manager([disabled])
        _binding, candidates = self.controller.identity()
        self.assertEqual([row["executionDevice"] for row in candidates], ["cuda:0"])
        grant = self.policy.shared_ledger.device_grant
        grant.assert_called_once_with("inert-owner", "cuda:0")
        grant.reset_mock()
        resume = M.basic_measured_runtime_binding(self.policy)
        self.assertEqual([row["executionDevice"] for row in resume["candidates"]], ["cuda:0"])
        grant.assert_not_called()  # Resume records candidate interface, not device grant authority.
        activity = torch.ones((2, 7))
        self.assertTrue(torch.equal(self.dispatch(activity, "forward", (("cuda:0", 0, 4),), "rows"),
                                    self.oracle(activity, self.layout, "forward")))
        self.assertEqual(manager.settings["allocations"], [disabled])
        acceleration = importlib.import_module(PACKAGE + ".acceleration")
        source = types.SimpleNamespace(_identity=Mock(return_value=self.owner))
        grant.reset_mock()
        with acceleration.acceleration_scope(False):
            self.assertFalse(M.maybe_measured_basic_projection(source, activity, torch.empty((2, 4))))
        source._identity.assert_not_called()
        grant.assert_not_called()

    def test_default_gpu_without_main_grant_stays_ineligible_until_admitted(self):
        grant_error = importlib.import_module(PACKAGE + ".shared_resource_ledger").SharedQuotaPause
        disabled = {"deviceId": "physical-xpu:0", "enabled": False, "mode": "auto", "percent": 90,
                    "autoIncrease": False}
        self.auto_transport_manager([disabled])
        grant = self.policy.shared_ledger.device_grant
        issue = grant.side_effect
        refused = grant_error("device admission requires one current main-issued runtime grant",
            {"owner": "inert-owner", "executionDevice": "cuda:0", "deviceGrantVerified": False})
        grant.side_effect = refused
        self.assertEqual(self.controller.identity()[1], [])
        grant.side_effect = issue
        self.assertEqual([row["executionDevice"] for row in self.controller.identity()[1]], ["cuda:0"])
        grant.side_effect = refused
        with self.assertRaises(grant_error) as blocked:
            self.controller.identity()
        self.assertIs(blocked.exception, refused)  # Never reuse a previously admitted/lost identity.

    def test_changed_main_binding_is_hard_not_a_silent_cpu_fallback(self):
        binding = self.controller.identity()[0]
        self.policy.shared_ledger.device_grant = Mock(return_value={"device_id": "foreign", "memory_group_id": "foreign"})
        with self.assertRaisesRegex(RuntimeError, "Main grant"):
            self.controller._dispatch(self.source, torch.ones((2, 7)), (), {}, self.layout,
                "forward", (("cpu", 0, 2),), "samples", binding, lambda: False)

    def test_failed_peer_joins_native_wave_before_original_source_can_retire(self):
        entered, exited = threading.Event(), threading.Event()
        def cpu(*args):
            self.assertTrue(entered.wait(3))
            raise RuntimeError("original CPU operation failed")
        runner = self.controller.runners["cuda:0"]
        def native(activity, buffers, layout, operation, first, end, cancelled):
            entered.set()
            try:
                while not cancelled(): threading.Event().wait(.001)
                M._check(cancelled)
            finally:
                exited.set()
        runner.execute_region = native
        binding = self.controller.identity()[0]
        with patch.object(M, "_cpu_region", side_effect=cpu):
            with self.assertRaisesRegex(RuntimeError, "original CPU operation failed"):
                self.controller._dispatch(self.source, torch.ones((2, 7)), (), {}, self.layout,
                    "forward", (("cpu", 0, 1), ("cuda:0", 1, 2)), "samples", binding, lambda: False)
        self.assertTrue(exited.is_set(), "every peer must stop before the pinned caller receives an error")

    def test_partial_submit_failure_stops_and_joins_already_submitted_worker(self):
        entered, exited = threading.Event(), threading.Event()
        pool = ThreadPoolExecutor(max_workers=1)
        class Executor:
            _max_workers = 2
            calls = 0
            def submit(inner, *args):
                inner.calls += 1
                if inner.calls == 2:
                    self.assertTrue(entered.wait(3))
                    raise RuntimeError("late submit failed")
                return pool.submit(*args)
            def shutdown(inner, wait=True): pool.shutdown(wait=wait)
        self.controller.executor = Executor()
        def native(activity, buffers, layout, operation, first, end, cancelled):
            entered.set()
            try:
                while not cancelled(): threading.Event().wait(.001)
                M._check(cancelled)
            finally:
                exited.set()
        self.controller.runners["cuda:0"].execute_region = native
        binding = self.controller.identity()[0]
        with self.assertRaisesRegex(RuntimeError, "late submit failed"):
            self.controller._dispatch(self.source, torch.ones((2, 7)), (), {}, self.layout,
                "forward", (("cuda:0", 0, 1), ("xpu:0", 1, 2)), "samples", binding, lambda: False)
        self.assertTrue(exited.is_set())

    def test_submit_enqueued_without_returning_future_still_joins_every_worker(self):
        events = {name: (threading.Event(), threading.Event()) for name in ("cuda:0", "xpu:0")}
        pool = ThreadPoolExecutor(max_workers=2)
        class Executor:
            _max_workers = 2
            calls = 0
            def submit(inner, *args):
                inner.calls += 1
                future = pool.submit(*args)
                if inner.calls == 2:
                    self.assertTrue(events["xpu:0"][0].wait(3))
                    raise RuntimeError("submit return ACK lost")
                return future
            def shutdown(inner, wait=True): pool.shutdown(wait=wait)
        self.controller.executor = Executor()
        def work(name):
            def run(activity, buffers, layout, operation, first, end, cancelled):
                events[name][0].set()
                try:
                    while not cancelled(): threading.Event().wait(.001)
                    M._check(cancelled)
                finally: events[name][1].set()
            return run
        for name in events: self.controller.runners[name].execute_region = work(name)
        binding = self.controller.identity()[0]
        with self.assertRaisesRegex(RuntimeError, "submit return ACK lost"):
            self.controller._dispatch(self.source, torch.ones((2, 7)), (), {}, self.layout,
                "forward", (("cuda:0", 0, 1), ("xpu:0", 1, 2)), "samples", binding, lambda: False)
        self.assertTrue(all(exited.is_set() for entered, exited in events.values()))

    def test_executor_cleanup_ack_precedes_scratch_or_device_retirement(self):
        window = M._RamWorkingSet(self.controller, 64, "inert source scratch").admit()
        executor = types.SimpleNamespace(shutdown=Mock(side_effect=[RuntimeError("lost shutdown ACK"), None]))
        self.controller.executor, self.controller.executor_retiring = executor, True
        with self.assertRaises(M.ProjectionRetirementPending): self.controller.settle()
        self.assertIs(self.controller.executor, executor)
        self.assertFalse(window.closed)
        self.controller.settle()
        self.assertIsNone(self.controller.executor)
        self.assertTrue(window.closed)

    def test_real_region_body_matches_cpu_law_including_bias_and_adjoint_coordinates(self):
        class Window:
            def __init__(self): self.values = []
            def keep(self, value): self.values.append(value); return value
        layout = L.BasicOwnerLayout(3, 73, True)
        trits = [index % 3 - 1 for index in range(layout.weights.count)]
        gains = [.5, 1.5]
        def encoded(values): return torch.tensor(list(b"".join(C.iter_pack_trits(values, len(values)))), dtype=torch.uint8)
        def scaled(values): return torch.tensor(list(b"".join(C.iter_pack_scales(values, len(values)))), dtype=torch.uint8)
        buffers = {"_basic_codes": encoded(trits), "_basic_scales_le": scaled(gains),
            "_basic_bias_codes": encoded([1, -1, 0]), "_basic_bias_scales_le": scaled([.125])}
        weights = torch.tensor([value * gains[index // 128] for index, value in enumerate(trits)], dtype=torch.float64).reshape(3, 73)
        activity = torch.arange(146).remainder(17).reshape(2, 73).float() / 8
        gradient = torch.tensor([[2. ** 24, 1., -2. ** 24], [.5, -.25, .125]])
        with torch.no_grad(), patch.object(M, "_sync", side_effect=lambda device: None):
            forward = M._device_region(Window(), "cpu", activity, buffers, layout, "forward", 1, 3, lambda: False)
            adjoint = M._device_region(Window(), "cpu", gradient, buffers, layout, "input-adjoint", 5, 17, lambda: False)
        expected = (activity.double() @ weights.T).float() + torch.tensor([[.125, -.125, 0.]])
        torch.testing.assert_close(forward, expected[:, 1:3], rtol=0, atol=0)
        torch.testing.assert_close(adjoint, (gradient.double() @ weights).float()[:, 5:17], rtol=0, atol=0)

    def test_measured_runtime_seals_new_math_and_scheduler_sources_without_volatile_free_bytes(self):
        compat = types.ModuleType(PACKAGE + ".execution_compatibility")
        compat._digest = lambda path: "a" * 64
        with patch.dict(sys.modules, {compat.__name__: compat}):
            before = M.basic_measured_runtime_binding(self.policy)
            self.policy.rows[0]["availableBytes"] = 12
            self.assertEqual(M.basic_measured_runtime_binding(self.policy), before)
            self.assertTrue({"basic_measured_projection.py", "basic_projection_regions.py",
                "measured_cooperative_search.py"}.issubset(before["sourceHashes"]))
            self.policy.rows[0]["totalBytes"] += 1
            self.assertNotEqual(M.basic_measured_runtime_binding(self.policy), before)

    def test_original_source_execute_uses_shared_search_and_releases_working_set(self):
        origin = self.origin
        owner = self.owner
        class Source:
            _operation = "forward"
            _geometry = ((), 3)
            def _identity(self): return owner
            def require(self):
                if threading.get_ident() != origin: raise AssertionError("source escaped origin")
        source = Source()
        fake_module = types.ModuleType(PACKAGE + ".basic_packed_owner")
        fake_module.BasicReadSource = Source
        self.owner.layout = self.layout
        self.owner._canonical = lambda: ()
        self.owner._load_kernel = Mock(return_value=object())
        self.owner._kernel_targets = Mock(return_value=())
        class Search:
            def execute(inner, **args):
                self.assertEqual(args["names"], ("cpu", "cuda:0", "xpu:0"))
                self.assertEqual(args["extents"], {"samples": 3, "rows": 4})
                self.assertTrue(args["validate"]())
                value = args["run"]((("cpu", 0, 1), ("cuda:0", 1, 2), ("xpu:0", 2, 3)), "samples", lambda: False)
                reference = args["run"]((("cpu", 0, 3),), "samples", lambda: False)
                self.assertTrue(args["matches"](value, reference))
                return value
            def status(inner, key): return {"selectedDevices": ["cpu", "cuda:0", "xpu:0"]}
            def close(inner): pass
        self.controller.search.close()
        self.controller.search = Search()
        activity, output = torch.arange(21).reshape(3, 7).float() / 4, torch.empty((3, 4))
        with patch.dict(sys.modules, {fake_module.__name__: fake_module}), patch.object(M, "_cpu_region", side_effect=self.cpu):
            self.assertTrue(self.controller.execute(source, activity, output, lambda: False))
        torch.testing.assert_close(output, self.oracle(activity, self.layout, "forward"), rtol=0, atol=0)
        self.assertFalse(self.controller.pending_ram)
        self.assertTrue(all(lease.closed for lease in self.policy.leases))
        self.assertIsNone(self.controller.active_source)

    def test_new_auto_selector_keeps_cpu_canonical_without_memory_proxy_probes(self):
        optional = importlib.import_module(PACKAGE + ".basic_optional_execution")
        manager = types.SimpleNamespace(topology=Mock(side_effect=AssertionError("no copy proxy")))
        policy = types.SimpleNamespace(_cooperative_basic_projection_auto=True, device_resources=manager)
        result = optional.select_basic_projection_placement(types.SimpleNamespace(), policy, current_device="npu:0")
        self.assertEqual(result["targetDevice"], "cpu")
        self.assertEqual(result["reason"], "basic-per-operation-measured-routing")
        manager.topology.assert_not_called()

    def test_exact_contract_checks_float_bits_including_signed_zero(self):
        self.assertTrue(M._same_output(torch.tensor([[1., -0.]]), torch.tensor([[1., -0.]])))
        self.assertFalse(M._same_output(torch.tensor([[1., -0.]]), torch.tensor([[1., 0.]])))
        self.assertFalse(M._same_output(torch.tensor([[1.]]), torch.tensor([[1. + 2. ** -20]])))

    def test_forks_and_serialization_do_not_copy_live_router_or_retire_its_custody(self):
        window = M._RamWorkingSet(self.controller, 64, "inert source scratch").admit()
        self.assertIsNone(copy.deepcopy(self.controller))
        self.assertIsNone(pickle.loads(pickle.dumps(self.controller)))
        self.assertFalse(window.closed)
        self.assertIn(window, self.controller.pending_ram)

    def test_private_manual_and_plugin_owners_keep_their_declared_route(self):
        self.automatic.stop()
        regional = importlib.import_module(PACKAGE + ".regional_execution")
        extensions = importlib.import_module(PACKAGE + ".trusted_backend_extensions")
        self.assertTrue(M.measured_basic_enabled(self.policy))
        token = M.PRIVATE_OPERATION.set(True)
        try: self.assertFalse(M.measured_basic_enabled(self.policy))
        finally: M.PRIVATE_OPERATION.reset(token)
        token = regional._ACTIVE_REGIONAL.set(object())
        try: self.assertFalse(M.measured_basic_enabled(self.policy))
        finally: regional._ACTIVE_REGIONAL.reset(token)
        self.policy.device_resources.settings["regionalExecution"] = {"enabled": True}
        self.assertFalse(M.measured_basic_enabled(self.policy))
        self.policy.device_resources.settings.pop("regionalExecution")
        with patch.object(extensions, "current_backend_fingerprint", return_value="a" * 64):
            self.assertFalse(M.measured_basic_enabled(self.policy))

    def test_standalone_projection_has_no_connected_host_but_real_mapped_guard_stays_closed(self):
        host = importlib.import_module(PACKAGE + ".basic_connected_brain")
        factory = importlib.import_module(PACKAGE + ".basic_native_factory")
        class Actor: pass
        owner, domain, plan = Actor(), Actor(), Actor()
        plan.busy = True
        owners = weakref.WeakKeyDictionary()
        hosts = weakref.WeakKeyDictionary()
        with patch.object(factory, "_OWNER_DOMAINS", owners), patch.object(host, "_BY_DOMAIN", hosts):
            self.assertIsNone(host.basic_connected_host_projection_entry(owner))
            owners[owner] = domain
            hosts[domain] = plan
            with self.assertRaisesRegex(RuntimeError, "cannot reenter"):
                host.basic_connected_host_projection_entry(owner)
            with self.assertRaises(TypeError):
                host.basic_connected_host_projection_entry(None)
        growth = importlib.import_module(PACKAGE + ".basic_brain_growth")
        forests = weakref.WeakKeyDictionary()
        owners = weakref.WeakKeyDictionary()
        with patch.object(factory, "_OWNER_DOMAINS", owners), patch.object(growth, "_FORESTS", forests):
            self.assertIsNone(growth.basic_brain_growth_projection_entry(owner))
            owners[owner] = domain
            forests[domain] = {"pending": object()}
            with self.assertRaisesRegex(RuntimeError, "unfinished original growth"):
                growth.basic_brain_growth_projection_entry(owner)
            with self.assertRaises(TypeError):
                growth.basic_brain_growth_projection_entry(None)

    def test_mps_or_graph_law_refusal_does_not_allocate_or_claim_native_f64(self):
        row = {"executionDevice": "mps", "backend": "mps", "memoryGroupId": "ram:system"}
        runner = M.BasicF64Runner(self.policy, row)
        with patch.object(runner, "run_owned", side_effect=AssertionError("no dtype-incompatible allocation")):
            with self.assertRaisesRegex(M.CandidateUnavailable, "no native F64"):
                runner.qualify_basic(("fixture",), lambda: False)
        self.assertIsNone(runner.receipt)
        runner.close()

    def test_optional_native_guard_and_unknown_cleanup_are_not_cpu_arithmetic_fallback(self):
        row = {"executionDevice": "npu:0", "backend": "npu", "memoryGroupId": "npu:physical"}
        runner = M.BasicF64Runner(self.policy, row)
        with patch.dict(M.os.environ, {"TORCH_NPU_FALLBACK_CPU_DISABLE": "0"}), \
                patch.object(runner, "run_owned", side_effect=AssertionError("no unsafe native dispatch")):
            with self.assertRaisesRegex(M.CandidateUnavailable, "fallback disabled"):
                runner.execute_region(None, None, None, "forward", 0, 1, lambda: False)
        retired = M.ProjectionRetirementPending(object(), RuntimeError("float64 unsupported"))
        with patch.dict(M.os.environ, {"TORCH_NPU_FALLBACK_CPU_DISABLE": "1"}), \
                patch.object(runner, "run_owned", side_effect=retired):
            with self.assertRaises(M.ProjectionRetirementPending):
                runner.execute_region(torch.ones((1, 7)), {}, self.layout, "forward", 0, 1, lambda: False)
        runner.close()

    def test_unknown_or_failed_ram_cleanup_retains_exact_window_until_ack(self):
        window = M._RamWorkingSet(self.controller, 64, "inert scratch")
        with self.assertRaises(M.ProjectionRetirementPending): window.release()
        self.assertIn(window, self.controller.pending_ram)
        window.unknown = False
        window.lease = types.SimpleNamespace(release=Mock(side_effect=[RuntimeError("lost ACK"), None]))
        with self.assertRaisesRegex(RuntimeError, "lost ACK"): window.release()
        self.assertIn(window, self.controller.pending_ram)
        window.release()
        self.assertNotIn(window, self.controller.pending_ram)


if __name__ == "__main__":
    unittest.main()
