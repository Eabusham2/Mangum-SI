"""Production fan-out helper with stdlib fake tensors; no Torch/model runtime.

AST-load the actual expert functions, supplying only inert arithmetic, clocks,
resource leases and owner identities. The region executor itself is imported
directly from its dependency-free production file. Timing values are synthetic:
these tests prove selection/fencing/ordering, not neural equality or speed.
"""

import ast
import importlib.util
import itertools
import sys
import threading
import unittest
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from types import SimpleNamespace
from omni_core.acceleration import acceleration_enabled


CORE = (Path(__file__).resolve().parents[2] / "engine") / "omni_core"
spec = importlib.util.spec_from_file_location("inert_production_region_wave", CORE / "parallel_regions.py")
regions = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = regions
spec.loader.exec_module(regions)


class FakePause(RuntimeError): pass


class Tensor:
    def __init__(self, value, shape=(1, 1, 1)):
        self.value, self.shape, self.dtype = float(value), tuple(shape), "fake-float32"
        self.device = SimpleNamespace(type="cpu")
    def numel(self):
        result = 1
        for size in self.shape: result *= size
        return result
    def __add__(self, other): return Tensor(self.value + other.value, self.shape)
    def __mul__(self, scale): return Tensor(self.value * scale, self.shape)


class Routing:
    def __init__(self, scales): self.scales = scales
    def __getitem__(self, key): return self.scales[key[1]]


class Policy:
    def __init__(self):
        self.calls, self.active, self.fail_label = [], 0, None
        self.budget = {"ramAdmissionVerified": True, "systemRamBudgetBytes": 100_000_000,
            "globalRamCeilingBytes": 200_000_000, "sharedQuota": {"ownerRamCeilingBytes": 100_000_000},
            "managedMemoryScope": "managed-brain-worker-process-family", "managedMemoryRootPid": 11,
            "globalManagedMemoryRootPid": 10, "ownerRamHeadroomBytes": 80_000_000,
            "globalRamHeadroomBytes": 160_000_000, "admissionResidentMemoryBytes": 20_000_000}
    def status(self): return self.budget
    def reserve_ram(self, size, label):
        self.calls.append((size, label))
        if self.fail_label and self.fail_label in label: raise FakePause("inert admission denied")
        policy = self
        class Lease:
            def __enter__(self): policy.active += 1; return self
            def __exit__(self, *_): policy.active -= 1
        return Lease()


class Harness:
    def __init__(self, values=(2, 3), *, fast_parallel=True, cpus=8):
        self.grad = threading.local(); self.grad.enabled = False
        self.read_only = ContextVar("inert_expert_read_only", default=False)
        self.observation_hidden = ContextVar("inert_expert_observation", default=False)
        self.private = ContextVar("inert_expert_private", default=False)
        self.cpus, self.intraop, self.affinity_error, self.stopped = cpus, 1, None, False
        self.policy, self.calls, self.errors, self.barrier = Policy(), [], {}, None
        self.native = SimpleNamespace(learning_revision=7, _observation_requests={})
        self.pager = SimpleNamespace(resource_policy=self.policy, device_tile_budget_bytes=100_000_000)
        self.lock = threading.Lock(); self.clock_calls = 0
        self.times = itertools.cycle((0, 1000, 2000, 2100) if fast_parallel else (0, 100, 200, 1200))
        harness = self
        class Expert:
            training = False
            def __init__(self, index, value):
                self.index, self.value = index, value
                self.network = SimpleNamespace(down=SimpleNamespace(in_features=4))
            def __call__(self, hidden):
                worker = threading.current_thread().name.startswith("omni-region")
                if getattr(harness.grad, "enabled", True): raise AssertionError("no_grad did not enter this thread")
                if worker and not harness.read_only.get(): raise AssertionError("worker lost read-only ownership")
                if harness.policy.active < 1: raise AssertionError("qualification/wave lease released before work")
                with harness.lock:
                    harness.calls.append((self.index, worker, harness.read_only.get(), harness.observation_hidden.get()))
                if worker and harness.barrier is not None: harness.barrier.wait(timeout=2)
                if worker and self.index in harness.errors: raise harness.errors[self.index]
                if worker and getattr(harness, "change_owner", False): harness.native.learning_revision += 1
                value = self.value + (getattr(harness, "parallel_difference", 0) if worker else 0)
                return Tensor(value, hidden.shape)
        self.expert_type = Expert
        self.owner = SimpleNamespace(training=False, experts=[Expert(index, value) for index, value in enumerate(values)],
            _working_pager=lambda: self.pager, native_core_pager=self.native)
        self.hidden, self.routing = Tensor(1), Routing([1 for _ in values])
        self.active_indices = tuple(range(len(values)))
        self.activation_mask = ("test-policy", (1, len(values)), "all-active", False)
        @contextmanager
        def no_grad():
            before = getattr(self.grad, "enabled", True); self.grad.enabled = False
            try: yield
            finally: self.grad.enabled = before
        @contextmanager
        def read_only():
            token = self.read_only.set(True)
            try: yield
            finally: self.read_only.reset(token)
        @contextmanager
        def suppress():
            token = self.observation_hidden.set(True)
            try: yield
            finally: self.observation_hidden.reset(token)
        def affinity(_):
            if self.affinity_error: raise self.affinity_error
            return range(self.cpus)
        def clock(): self.clock_calls += 1; return next(self.times)
        source = ast.parse((CORE / "parallel_experts.py").read_text(encoding="utf-8"))
        functions = [node for node in source.body if isinstance(node, ast.FunctionDef)]
        for function in functions:
            # The stdlib fake owner has no Basic learning domain. Keep that
            # declaration inert rather than importing the neural package.
            function.body = [node for node in function.body if not (
                isinstance(node, ast.ImportFrom) and node.module == "basic_generation" and node.level == 1)]
        namespace = {"contextmanager": contextmanager, "nullcontext": __import__("contextlib").nullcontext,
            "acceleration_enabled": acceleration_enabled,
            "os": SimpleNamespace(sched_getaffinity=affinity, cpu_count=lambda: self.cpus),
            "time": SimpleNamespace(perf_counter_ns=clock),
            "torch": SimpleNamespace(no_grad=no_grad, is_grad_enabled=lambda: getattr(self.grad, "enabled", True),
                get_num_threads=lambda: self.intraop, zeros_like=lambda value: Tensor(0, value.shape),
                equal=lambda left, right: left.value == right.value and left.shape == right.shape),
            "PRIVATE_OPERATION": self.private, "NeuralStateResourcePause": FakePause,
            "native_parameter_read_only": read_only, "suppress_native_activity_observation": suppress,
            "admitted_region_width": regions.admitted_region_width,
            "independent_region_wave": regions.independent_region_wave,
            "inference_thread_stopped": lambda: self.stopped,
            "basic_generation_domain": lambda _owner: None}
        exec(compile(ast.Module(body=functions, type_ignores=[]), str(CORE / "parallel_experts.py"), "exec"), namespace)
        self.run = lambda: namespace["expert_residual"](self.owner, self.hidden, self.routing, self.expert_type,
            active_indices=self.active_indices, activation_mask=self.activation_mask)


class ParallelExpertContract(unittest.TestCase):
    def test_inactive_experts_are_never_called_in_serial_or_parallel_trials(self):
        f = Harness((2, 1000, 3, 2000))
        f.active_indices = (0, 2)
        f.activation_mask = ("test-policy", (1, 4), "1010", False)
        self.assertEqual(f.run().value, 5)
        self.assertEqual([row[0] for row in f.calls], [0, 2, 0, 2])
        self.assertEqual(f.owner.last_expert_execution["activeExperts"], 2)
        f.run()
        self.assertEqual({row[0] for row in f.calls}, {0, 2})

    def test_full_batch_mask_change_invalidates_parallel_qualification(self):
        f = Harness()
        f.run()
        self.assertEqual(f.clock_calls, 4)
        f.activation_mask = ("test-policy", (1, 2), "changed-per-row-support", False)
        f.run()
        self.assertEqual(f.clock_calls, 8)
        f.activation_mask = ("new-policy", (1, 2), "changed-per-row-support", False)
        f.run()
        self.assertEqual(f.clock_calls, 12)

    def test_zero_or_one_active_expert_does_not_launch_qualification(self):
        for indices in ((), (1,)):
            f = Harness(); f.active_indices = indices
            self.assertIsNone(f.run())
            self.assertEqual(f.calls, [])
            self.assertEqual(f.policy.calls, [])

    def test_active_set_must_be_owned_and_graph_ordered(self):
        for indices in ((1, 0), (0, 0), (-1,), (3,), (True,)):
            f = Harness(); f.active_indices = indices
            with self.assertRaisesRegex(ValueError, "ordered, unique and owned"):
                f.run()
            self.assertEqual(f.calls, [])

    def test_qualified_wave_uses_real_threads_copied_scopes_and_reuses_owner_evidence(self):
        f = Harness(); f.barrier = threading.Barrier(2)
        self.assertEqual(f.run().value, 5)
        self.assertTrue(f.owner.last_expert_execution["exactOutputEqual"])
        self.assertEqual(f.owner.last_expert_execution["mode"], "parallel-cpu-threads")
        self.assertEqual(len(f.calls), 4); self.assertTrue(all(row[2:] == (True, True) for row in f.calls))
        self.assertEqual(f.policy.active, 0); self.assertFalse(f.observation_hidden.get())
        self.assertEqual(f.run().value, 5); self.assertEqual(len(f.calls), 6)
        self.assertTrue(f.owner.last_expert_execution["reusedOwnerQualification"])
        self.assertEqual(f.clock_calls, 4)
        self.assertTrue(all(not row[3] for row in f.calls[4:]))

    def test_graph_order_sum_is_preserved_not_reduced_in_completion_order(self):
        f = Harness((1e16, 1, -1e16), cpus=2)
        self.assertEqual(f.run().value, 0)
        self.assertTrue(f.owner.last_expert_execution["orderedReduction"])
        self.assertEqual(len(f.calls), 6); self.assertEqual(f.policy.active, 0)

    def test_failed_output_comparison_keeps_baseline_and_cached_serial_fallback(self):
        f = Harness(); f.parallel_difference = 1
        self.assertEqual(f.run().value, 5); self.assertFalse(f.owner.last_expert_execution["exactOutputEqual"])
        self.assertIsNone(f.run()); self.assertEqual(len(f.calls), 4); self.assertEqual(f.clock_calls, 4)

    def test_slower_parallel_keeps_the_same_serial_graph_without_extra_trial_on_reuse(self):
        f = Harness(fast_parallel=False)
        self.assertEqual(f.run().value, 5); self.assertEqual(f.owner.last_expert_execution["mode"], "serial")
        self.assertIsNone(f.run()); self.assertEqual(len(f.calls), 4)

    def test_changed_learned_owner_aborts_without_selecting_or_caching_stale_output(self):
        f = Harness(); f.change_owner = True
        with self.assertRaisesRegex(RuntimeError, "owner changed"):
            f.run()
        self.assertIsNone(f.owner._qualified_expert_parallel)
        self.assertEqual(f.owner.last_expert_execution["mode"], "aborted")
        self.assertEqual(f.policy.active, 0); self.assertFalse(f.observation_hidden.get())

    def test_affinity_failure_is_optional_serial_fallback_before_any_work(self):
        f = Harness(); f.affinity_error = PermissionError("inert affinity denied")
        self.assertIsNone(f.run()); self.assertEqual(f.calls, []); self.assertEqual(f.policy.calls, [])
        self.assertEqual(f.owner.last_expert_execution["reason"], "cpu-affinity-unavailable")

    def test_training_grad_accelerator_private_and_nested_calls_are_not_parallelized(self):
        mutations = (lambda f: setattr(f.owner, "training", True), lambda f: setattr(f.grad, "enabled", True),
            lambda f: setattr(f.hidden.device, "type", "mps"), lambda f: setattr(f.owner.experts[0], "training", True),
            lambda f: setattr(f, "cpus", 1))
        for change in mutations:
            f = Harness(); change(f); self.assertIsNone(f.run()); self.assertEqual(f.calls, [])
        f = Harness(); token = f.private.set(True)
        try: self.assertIsNone(f.run())
        finally: f.private.reset(token)
        self.assertEqual(f.calls, [])
        token = regions._ACTIVE.set(True)
        try: self.assertIsNone(f.run())
        finally: regions._ACTIVE.reset(token)

    def test_initial_qualification_denial_falls_back_without_starting_a_task(self):
        f = Harness(); f.policy.fail_label = "paired CPU"
        self.assertIsNone(f.run()); self.assertEqual(f.calls, []); self.assertEqual(f.policy.active, 0)

    def test_cached_wave_denial_is_truthful_not_a_hidden_serial_retry(self):
        f = Harness(); f.run(); count = len(f.calls); f.policy.fail_label = "concurrent same-brain"
        with self.assertRaises(FakePause): f.run()
        self.assertEqual(len(f.calls), count); self.assertEqual(f.policy.active, 0)

    def test_intraop_threads_policy_object_and_selected_budget_invalidate_qualification(self):
        f = Harness(); f.run(); self.assertEqual(f.clock_calls, 4)
        f.intraop = 2; f.run(); self.assertEqual(f.clock_calls, 8)
        f.policy.budget["globalRamCeilingBytes"] += 1; f.run(); self.assertEqual(f.clock_calls, 12)
        f.policy.budget["systemRamBudgetBytes"] -= 1; f.run(); self.assertEqual(f.clock_calls, 16)
        f.policy.budget["sharedQuota"]["ownerRamCeilingBytes"] -= 1; f.run(); self.assertEqual(f.clock_calls, 20)
        f.policy = Policy(); f.pager.resource_policy = f.policy; f.run(); self.assertEqual(f.clock_calls, 24)

    def test_live_usage_drift_does_not_fabricate_a_new_budget_identity(self):
        f = Harness(); f.run()
        f.policy.budget.update(admissionResidentMemoryBytes=30_000_000, ownerRamHeadroomBytes=70_000_000, globalRamHeadroomBytes=150_000_000)
        f.run(); self.assertEqual(f.clock_calls, 4)
        self.assertEqual(len(f.policy.calls), 2)  # Initial pair, then a fresh actual wave lease.

    def test_task_error_joins_workers_releases_lease_and_does_not_retry(self):
        f = Harness(); f.barrier = threading.Barrier(2); f.errors[1] = ValueError("inert expert failure")
        with self.assertRaisesRegex(ValueError, "inert expert failure"): f.run()
        self.assertEqual(len(f.calls), 4); self.assertEqual(f.policy.active, 0)
        self.assertFalse(f.observation_hidden.get()); self.assertFalse(f.read_only.get())
        self.assertFalse(hasattr(f.owner, "_qualified_expert_parallel"))

    def test_active_map_requests_get_a_selected_pass_not_private_trial_observations(self):
        f = Harness(); f.native._observation_requests = {"expert": (0, 1)}
        self.assertEqual(f.run().value, 5); self.assertEqual(len(f.calls), 6)
        self.assertTrue(all(row[3] for row in f.calls[:4])); self.assertTrue(all(not row[3] for row in f.calls[4:]))

    def test_stop_before_qualification_does_not_publish_or_retry_a_result(self):
        f = Harness(); f.stopped = True
        with self.assertRaises(InterruptedError): f.run()
        self.assertEqual(f.calls, []); self.assertEqual(f.policy.active, 0)

    def test_private_map_guard_is_the_actual_production_context_not_a_fake_callback(self):
        tree = ast.parse((CORE / "native_core_paging.py").read_text(encoding="utf-8"))
        context = next(node for node in tree.body if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "_ACTIVITY_OBSERVATION" for target in node.targets))
        suppress = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "suppress_native_activity_observation")
        observe = next(method for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "NativeCorePager"
            for method in node.body if isinstance(method, ast.FunctionDef) and method.name == "observe_output")
        namespace = {"contextvars": __import__("contextvars"), "contextmanager": contextmanager}
        exec(compile(ast.Module(body=[context, suppress, observe], type_ignores=[]), "inert-actual-map-guard", "exec"), namespace)
        class ForbiddenObservation:
            @property
            def _owners(self): raise AssertionError("actual map observation reached")
        with namespace["suppress_native_activity_observation"]():
            self.assertIsNone(namespace["observe_output"](ForbiddenObservation(), None, None, None))
        with self.assertRaisesRegex(AssertionError, "actual map observation"):
            namespace["observe_output"](ForbiddenObservation(), None, None, None)

    def test_production_stop_reader_reads_bound_events_in_copied_worker_contexts(self):
        tree = ast.parse((CORE / "reply_execution_planner.py").read_text(encoding="utf-8"))
        nodes = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))
            and node.name in {"ReplyControlFlags", "inference_thread_stopped", "bind_reply_controls", "retire_reply_controls"}]
        active_path, reply = ContextVar("inert_native_path", default=None), ContextVar("inert_native_reply", default=None)
        namespace = {"_REPLY": reply, "_EVENT_TYPE": threading.Event, "current_owned_path": active_path.get}
        exec(compile(ast.Module(body=nodes, type_ignores=[]), "inert-actual-stop-reader", "exec"), namespace)
        identity = SimpleNamespace(brain_id="saved-brain")
        path = SimpleNamespace(operation="chat", request_id="request", scheduler=SimpleNamespace(ops=SimpleNamespace(brain=identity)))
        session = SimpleNamespace(brain_id="saved-brain", stream_id="turn", requested=threading.Event(), suspension_requested=threading.Event())
        sessions, key, cancellation = {}, ("saved-brain", "turn"), threading.Event(); sessions[key] = session
        path_token = active_path.set(path)
        try:
            flags = namespace["bind_reply_controls"](identity, "request", "turn", sessions=sessions, key=key, session=session, cancellation=cancellation)
            self.assertIsNotNone(flags); token = reply.set(SimpleNamespace(flags=flags))
            try:
                with regions.independent_region_wave([namespace["inference_thread_stopped"]] * 2,
                        reserve=__import__("contextlib").nullcontext,
                        worker_scope=__import__("contextlib").nullcontext, cancelled=lambda: False) as values:
                    self.assertEqual(values, [False, False])
                session.suspension_requested.set(); self.assertTrue(namespace["inference_thread_stopped"]())
                namespace["retire_reply_controls"](identity, flags)
                self.assertTrue(namespace["inference_thread_stopped"]())
            finally: reply.reset(token)
        finally: active_path.reset(path_token)


if __name__ == "__main__": unittest.main()
