"""Real joined threads with inert forwards/policies, never a native model."""
from __future__ import annotations

import ast
import importlib.util
import threading
import unittest
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace


CORE = (Path(__file__).resolve().parents[2] / "engine") / "omni_core"
spec = importlib.util.spec_from_file_location("pure_joined_best_work", CORE / "best_work_parallel.py")
joined = importlib.util.module_from_spec(spec); spec.loader.exec_module(joined)


class Pause(RuntimeError): pass
class Region: pass


class Lease:
    def __init__(self, policy): self.policy = policy
    def __enter__(self): self.policy.active += 1; return self
    def __exit__(self, *_): self.policy.active -= 1


class Policy:
    def __init__(self):
        self.active, self.denied, self.admissions, self.maximum = 0, False, [], float("inf")
        self.device_admissions, self.device_denied = [], False
    def reserve_ram(self, count, label, **_options):
        self.admissions.append((count, label))
        if self.denied or count > self.maximum: raise Pause("inert no parallel headroom")
        return Lease(self)
    def require_device(self, device, count, label):
        self.device_admissions.append((device, count, label))
        if self.device_denied: raise Pause("inert no Metal headroom")
        return {"enabled": True, "capacityMeasured": True, "sharedWithRam": True}


class Recall:
    def __init__(self, decoder, policy, *, cancelled):
        assert policy.active == 1
        self.policy, self.checked, self.closed = policy, False, False
        decoder.recall = self
    def validate(self): self.checked = True
    def close(self): self.closed = True


class Request:
    def __init__(self, decoder, index, barrier=None):
        self.decoder, self.index, self.barrier = decoder, index, barrier
        self.window = SimpleNamespace(device=SimpleNamespace(type="cpu"))
        self.invocation = object()
        self.done = self.closed = False
        self.error = None
        self.calls, self.thread = 0, None
    def run(self, stopped, *, recall_wave=None):
        self.calls += 1; self.thread = threading.get_ident()
        if self.barrier: self.barrier.wait(timeout=2)
        if stopped(): self.error = InterruptedError("inert stop")
        self.done = True


class CudaFixtureDevice:
    type = "cuda"
    def __str__(self): return "cuda:1"


tree = ast.parse((CORE / "best_work_parallel.py").read_text())
function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "execute_admitted_forward_wave")
function.body = [node for node in function.body if not isinstance(node, (ast.Import, ast.ImportFrom))]
space = dict(vars(joined), torch=SimpleNamespace(get_num_threads=lambda: 1),
    os=SimpleNamespace(cpu_count=lambda: 4), NativeRegion=Region, PreparedConnectedRecallWave=Recall, NeuralStateResourcePause=Pause,
    requires_serial_standard_fence=lambda decoder: getattr(decoder, "standard_owner_lane", False))
exec(compile(ast.fix_missing_locations(ast.Module(body=[ast.parse("from __future__ import annotations").body[0], function], type_ignores=[])),
    "inert-admitted-best-work-wave", "exec"), space)
execute = space["execute_admitted_forward_wave"]


def owner():
    policy = Policy()
    pager = SimpleNamespace(resource_policy=policy, device_tile_budget_bytes=4096)
    decoder = SimpleNamespace(_working_pager=lambda: pager, modules=lambda: iter((Region(),)))
    return policy, decoder


class BestWorkParallelTests(unittest.TestCase):
    def test_borrowed_projection_lanes_reuse_a_retired_slot_under_the_same_ram_grant(self):
        policy, decoder = owner()
        barrier = threading.Barrier(2)
        requests = [Request(decoder, index, barrier if index < 2 else None) for index in range(3)]
        used = []
        def project(lane, request, stopped, forward):
            self.assertEqual(policy.active, 1)
            self.assertFalse(stopped())
            used.append((lane, request.index))
            forward()
            return True
        report = execute(requests, policy=policy, cancelled=lambda: False,
            branch_projection=SimpleNamespace(width=2, run=project))
        claimed = {index: lane for lane, index in used}
        self.assertEqual((claimed[0], claimed[1]), (0, 1))
        self.assertIn(claimed[2], (0, 1))
        self.assertEqual([request.calls for request in requests], [1, 1, 1])
        self.assertEqual(report["projectedBranches"], 3)
        self.assertEqual(report["projectedWaves"], 1)
        self.assertEqual(report["concurrency"], "parallel-regional-cuda-projection-waves")
        self.assertEqual(report["waves"], 1)
        self.assertEqual(policy.active, 0)

    def test_borrowed_projection_is_never_called_when_ram_only_fits_serial(self):
        policy, decoder = owner()
        policy.denied = True
        requests = [Request(decoder, index) for index in range(2)]
        def refused(*_):
            self.fail("GPU projection started without a joined memory reservation")
        report = execute(requests, policy=policy, cancelled=lambda: False,
            branch_projection=SimpleNamespace(width=2, run=refused))
        self.assertEqual(report["projectedWaves"], 0)
        self.assertEqual([request.calls for request in requests], [1, 1])

    def test_cuda_submits_from_both_workers_on_the_exact_outer_stream_then_drains_before_release(self):
        # Only the unavailable NV driver/grant is a fixture. Actual worker
        # lifetimes, reservation handling, context order and drain are tested.
        policy, decoder = owner()
        barrier, local = threading.Barrier(2), threading.local()
        requests = [Request(decoder, index, barrier) for index in range(2)]
        for request in requests: request.window.device = CudaFixtureDevice()
        device_id, target = "cuda:GPU-fixture", "cuda:1"
        native_read = (device_id, 42, "sealed-selection", 99)
        drains, calls = [], []
        def drain():
            self.assertEqual(policy.active, 1)
            self.assertTrue(all(request.done for request in requests))
            drains.append(True)
        stream = SimpleNamespace(synchronize=drain)
        def require_device(device, amount, purpose):
            calls.append((device, amount, purpose))
            return {"deviceId": device_id, "memoryGroupId": device_id, "sharedWithRam": False}
        policy.require_device = require_device
        @contextmanager
        def device_context(device):
            self.assertEqual(device, target)
            local.device = device
            try: yield
            finally: del local.device
        @contextmanager
        def stream_context(identity):
            self.assertIs(identity, stream)
            local.stream = identity
            try: yield
            finally: del local.stream
        for request in requests:
            original = request.run
            def forward(stopped, *, recall_wave=None, original=original):
                self.assertEqual(local.device, target)
                self.assertIs(local.stream, stream)
                return original(stopped, recall_wave=recall_wave)
            request.run = forward
        fixture_torch = SimpleNamespace(cuda=SimpleNamespace(device=device_context, stream=stream_context))
        from unittest.mock import patch
        with patch.dict(space, torch=fixture_torch, _cuda_home_read=lambda *_: (native_read, stream)):
            result = execute(requests, policy=policy, cancelled=lambda: False)
        self.assertEqual(calls, [(target, 8192, "joined Best Work CUDA decoder wave")])
        self.assertEqual(drains, [True])
        self.assertEqual(result["concurrency"], "parallel-cuda-owner-stream-decoder-waves")
        self.assertEqual(result["peakConcurrentTasks"], 2)
        self.assertFalse(result["speedupVerified"])
        self.assertEqual(policy.active, 0)

    def test_cuda_grant_replaced_during_ram_admission_uses_owner_without_dispatch(self):
        from unittest.mock import patch
        for owner_stream_id in (0, 99):
            with self.subTest(owner_stream=owner_stream_id):
                policy, decoder = owner()
                device_id, owner_thread = "cuda:GPU-fixture", threading.get_ident()
                epoch = [1]
                queue_work = []
                stream = SimpleNamespace(synchronize=lambda: queue_work.append("drain"))
                original_reserve = policy.reserve_ram
                def reserve(*args, **kwargs):
                    lease = original_reserve(*args, **kwargs)
                    epoch[0] = 2  # Same physical device; a different capacity grant.
                    return lease
                policy.reserve_ram = reserve
                policy.require_device = lambda *_: {"deviceId": device_id, "memoryGroupId": device_id, "sharedWithRam": False}
                requests = [Request(decoder, index) for index in range(2)]
                for request in requests:
                    request.window.device = CudaFixtureDevice()
                    original = request.run
                    def forward(stopped, *, recall_wave=None, drain_before_release=None, original=original):
                        queue_work.append((threading.get_ident(), policy.active, recall_wave))
                        return original(stopped, recall_wave=recall_wave)
                    request.run = forward
                def create_streams(*_):
                    queue_work.append("allocate-private-streams")
                    return (stream, stream)
                fake_cuda = SimpleNamespace(device=lambda _: nullcontext(), stream=lambda _: nullcontext())
                home = lambda *_: ((device_id, epoch[0], "selected-owner", owner_stream_id), stream)
                with patch.dict(space, torch=SimpleNamespace(cuda=fake_cuda), _cuda_home_read=home,
                        _private_cuda_streams=create_streams, _drain_private_cuda_streams=lambda *_: queue_work.append("drain")):
                    result = execute(requests, policy=policy, cancelled=lambda: False)
                self.assertEqual(result["parallelWaves"], 0)
                self.assertEqual(queue_work, [(owner_thread, 0, None), (owner_thread, 0, None)])
                self.assertEqual([request.calls for request in requests], [1, 1])
                self.assertEqual(policy.active, 0)
                self.assertTrue(decoder.recall.closed)

    def test_cuda_requires_explicit_home_live_matching_discrete_grant_and_no_graph_capture(self):
        import sys
        from unittest.mock import patch
        qualified_cuda_home = joined.qualified_cuda_home
        target, identifier = "cuda:1", "cuda:GPU-fixture"
        status = {"backend": "cuda", "executionDevice": target, "deviceId": identifier, "memoryGroupId": identifier,
                  "enabled": True, "capacityMeasured": True, "allocatorMeasurementVerified": True,
                  "retainedStorageSupported": True, "sharedWithRam": False}
        grant = {"device_id": identifier, "memory_group_id": identifier, "epoch": 4,
                 "selection_sha256": "selected", "shared_with_ram": False}
        policy = SimpleNamespace(execution_device=target, shared_resource_owner_id="fixture",
            shared_ledger=SimpleNamespace(device_grant=lambda *_: dict(grant)), device_budget=lambda *_a, **_k: dict(status))
        brain = SimpleNamespace(device=target, device_backend="cuda", resource_policy=policy, config=SimpleNamespace(device=target),
            working_attention_pager=SimpleNamespace(compute_device=target))
        capture, stream_handle = [False], [139]
        fake_cuda = SimpleNamespace(is_available=lambda: True, is_initialized=lambda: True,
            get_device_properties=lambda _device: SimpleNamespace(uuid="GPU-fixture"), device=lambda _device: nullcontext(),
            is_current_stream_capturing=lambda: capture[0],
            current_stream=lambda _device: SimpleNamespace(device=target, cuda_stream=stream_handle[0]))
        fake_torch = SimpleNamespace(cuda=fake_cuda, version=SimpleNamespace(cuda="fixture", hip=None))
        with patch.dict(sys.modules, torch=fake_torch):
            self.assertEqual(qualified_cuda_home(brain, target), (identifier, 4, "selected", 139))
            def no_second_allocator_probe(*_a, **_kw):
                raise AssertionError("a prelaunch grant-only check must not remeasure allocator capacity")
            with patch.object(policy, "device_budget", no_second_allocator_probe):
                self.assertEqual(joined._cuda_home_read(policy, target, False)[0], (identifier, 4, "selected", 139))
                with patch.dict(grant, epoch=5, selection_sha256="new-policy"):
                    self.assertEqual(joined._cuda_home_read(policy, target, False)[0], (identifier, 5, "new-policy", 139))
                with patch.dict(grant, device_id="foreign"):
                    self.assertIsNone(joined._cuda_home_read(policy, target, False))
            for owner, field, unavailable in ((brain.config, "device", "auto"), (policy, "execution_device", "cuda:0"),
                    (status, "capacityMeasured", False), (status, "sharedWithRam", True), (grant, "device_id", "foreign")):
                with self.subTest(field=field), (patch.dict(owner, {field: unavailable}) if isinstance(owner, dict)
                        else patch.object(owner, field, unavailable)):
                    self.assertIsNone(qualified_cuda_home(brain, target))
            capture[0] = True
            self.assertIsNone(qualified_cuda_home(brain, target))
            capture[0] = False
            stream_handle[0] = 0
            self.assertIsNone(qualified_cuda_home(brain, target))
            fake_cuda.Stream = lambda **_kwargs: None
            fake_cuda.default_stream = fake_cuda.current_stream
            self.assertEqual(qualified_cuda_home(brain, target), (identifier, 4, "selected", 0))
            stream_handle[0] = 2
            self.assertIsNone(qualified_cuda_home(brain, target))

    def test_rocm_home_requires_physical_identity_and_dedicated_memory(self):
        import torch
        from unittest.mock import patch
        from omni_core.best_work_parallel import qualified_cuda_home
        from omni_core import integrated_gpu
        target, identifier = "cuda:1", "cuda:0000:ab:00.0"
        props = SimpleNamespace(uuid="", pci_bus_id="", is_integrated=False, gcnArchName="gfx1100")
        status = {"backend": "cuda", "executionDevice": target, "deviceId": identifier, "memoryGroupId": identifier,
                  "enabled": True, "capacityMeasured": True, "allocatorMeasurementVerified": True,
                  "retainedStorageSupported": True, "sharedWithRam": False}
        grant = {"device_id": identifier, "memory_group_id": identifier, "epoch": 4,
                 "selection_sha256": "selected", "shared_with_ram": False}
        policy = SimpleNamespace(execution_device=target, shared_resource_owner_id="fixture",
            shared_ledger=SimpleNamespace(device_grant=lambda *_: dict(grant)), device_budget=lambda *_a, **_k: dict(status))
        brain = SimpleNamespace(device=target, device_backend="cuda", resource_policy=policy, config=SimpleNamespace(device=target),
            working_attention_pager=SimpleNamespace(compute_device=target))
        stream = SimpleNamespace(device=target, cuda_stream=0)
        fake = SimpleNamespace(is_available=lambda: True, is_initialized=lambda: True,
            get_device_properties=lambda _device: props, device=lambda _device: nullcontext(),
            is_current_stream_capturing=lambda: False, current_stream=lambda _device: stream,
            default_stream=lambda _device: stream, Stream=lambda **_kw: None)
        with patch.dict("os.environ", clear=True), patch.multiple(torch, cuda=fake, __version__="2.10.0+rocm",
                version=SimpleNamespace(cuda=None, hip="fixture")), patch.object(integrated_gpu, "hip_device_pci_identity", return_value="0000:ab:00.0") as native:
            self.assertEqual(qualified_cuda_home(brain, target), (identifier, 4, "selected", 0, 108 * 1024**2))
            with patch.object(props, "is_integrated", True):
                self.assertIsNone(qualified_cuda_home(brain, target))
            with patch.dict(grant, device_id="cuda:0000:cd:00.0"):
                self.assertIsNone(qualified_cuda_home(brain, target))
            with patch.dict("os.environ", {"ROCBLAS_WORKSPACE_CONFIG": "vendor-specific unmeasured"}):
                self.assertIsNone(qualified_cuda_home(brain, target))
            native.return_value = None
            self.assertIsNone(qualified_cuda_home(brain, target))

    def _default_home_uses_every_admitted_private_stream_and_refills_it(self, rocm_workspace):
        from unittest.mock import patch
        policy, decoder = owner()
        target = "cuda:1"
        default = SimpleNamespace(device=target, cuda_stream=0, dependency=False, synchronize=lambda: None)
        stamp = ("cuda:GPU-fixture", 1, "selected-owner", 0) + ((rocm_workspace,) if rocm_workspace else ())
        barrier = threading.Barrier(3)
        requests = [Request(decoder, index, barrier if index < 3 else None) for index in range(5)]
        local, lanes, recorded, thread_by_stream = threading.local(), [], {}, {}
        bids = []
        def required(count):
            return (4096 + rocm_workspace) * count
        def admit(device, size, label):
            bids.append((device, size, label))
            if size > required(3): raise Pause("inert three-lane budget")
            return {"deviceId": stamp[0], "memoryGroupId": stamp[0], "sharedWithRam": False}
        policy.require_device = admit
        class Lane:
            def __init__(self, *, device):
                self.device, self.cuda_stream, self.dependency, self.drained = device, len(lanes) + 11, False, 0
                lanes.append(self)
            def wait_stream(self, dependency):
                if dependency is not default: raise AssertionError("incorrect producer stream")
                self.dependency = True
            def synchronize(self):
                if policy.active != 1 or decoder.recall.closed: raise AssertionError("unowned device drain")
                self.drained += 1
        @contextmanager
        def current(lane):
            local.lane = lane
            try: yield
            finally: del local.lane
        for request in requests:
            request.window.device = CudaFixtureDevice()
            original = request.run
            def run(stopped, *, recall_wave=None, drain_before_release=None, original=original, request=request):
                if not hasattr(local, "lane"):
                    request.barrier = None
                    return original(stopped, recall_wave=recall_wave)
                self.assertTrue(local.lane.dependency)
                recorded[request.index] = local.lane.cuda_stream
                thread_by_stream.setdefault(local.lane.cuda_stream, set()).add(threading.get_ident())
                original(stopped, recall_wave=recall_wave)
                self.assertIsNotNone(drain_before_release)
                drain_before_release()
            request.run = run
        fixture = SimpleNamespace(cuda=SimpleNamespace(device=lambda _target: nullcontext(), stream=current, Stream=Lane))
        with patch.dict(space, torch=fixture, _cuda_home_read=lambda *_: (stamp, default)):
            report = execute(requests, policy=policy, cancelled=lambda: False)
        self.assertEqual({index: recorded.get(index) for index in range(3)}, {0: 11, 1: 12, 2: 13})
        self.assertEqual(set(recorded), set(range(5)))
        self.assertTrue(set(recorded.values()) <= {11, 12, 13})
        if rocm_workspace:
            self.assertEqual([len(thread_by_stream[stream]) for stream in (11, 12, 13)], [1, 1, 1])
        self.assertEqual([lane.device for lane in lanes], [target] * 3)
        self.assertTrue(all(lane.drained for lane in lanes))
        self.assertEqual([call[1] for call in bids], [required(5), required(4), required(3)])
        self.assertEqual((report["peakConcurrentTasks"], report["waves"]), (3, 1))
        backend = "rocm" if rocm_workspace else "cuda"
        self.assertEqual(report["concurrency"], f"parallel-{backend}-private-stream-decoder-waves")
        self.assertEqual([request.calls for request in requests], [1] * 5)
        self.assertEqual(policy.active, 0)

    def test_cuda_default_home_uses_every_admitted_private_stream_and_refills_it(self):
        self._default_home_uses_every_admitted_private_stream_and_refills_it(0)

    def test_rocm_default_home_charges_both_blas_workspace_pools_before_refilling(self):
        self._default_home_uses_every_admitted_private_stream_and_refills_it(108 * 1024**2)

    def test_real_metal_tensor_waves_preserve_branch_results_without_a_model(self):
        import torch
        from omni_core.best_work_parallel import execute_admitted_forward_wave
        if not torch.backends.mps.is_available(): self.skipTest("MPS is unavailable")

        policy, decoder = Policy(), torch.nn.Module()
        pager = SimpleNamespace(resource_policy=policy, device_tile_budget_bytes=4096)
        decoder._working_pager = lambda: pager
        ready = threading.Barrier(2)
        requests = [Request(decoder, index) for index in range(2)]
        for index, request in enumerate(requests):
            request.window = torch.tensor([2, -3, index], dtype=torch.int32, device="mps")

            def forward(stopped, *, recall_wave=None, request=request):
                self.assertIsNotNone(recall_wave)
                ready.wait(timeout=2)
                self.assertFalse(stopped())
                request.result = (request.window * 3) + 1
                request.done = True

            request.run = forward
        result = execute_admitted_forward_wave(requests, policy=policy, cancelled=lambda: False)
        self.assertEqual((result["parallelWaves"], result["peakConcurrentTasks"]), (1, 2))
        self.assertEqual([request.result.device.type for request in requests], ["mps", "mps"])
        self.assertEqual([request.result.cpu().tolist() for request in requests], [[7, -8, 1], [7, -8, 4]])
        self.assertEqual(policy.active, 0)

    def test_metal_launches_are_joined_and_drained_before_the_unified_grant_is_released(self):
        policy, decoder = owner()
        barrier = threading.Barrier(2)
        requests = [Request(decoder, index, barrier) for index in range(2)]
        for request in requests: request.window.device.type = "mps"
        completed = []
        def drain():
            self.assertEqual(policy.active, 1)
            self.assertTrue(all(request.done for request in requests))
            completed.append("mps")
        space["torch"].mps = SimpleNamespace(synchronize=drain)
        try:
            result = execute(requests, policy=policy, cancelled=lambda: False)
        except ValueError as error:
            self.fail(f"same-device Metal wave was refused: {error}")
        self.assertEqual(policy.device_admissions, [("mps", 8192, "joined Best Work Metal decoder wave")])
        self.assertEqual(completed, ["mps"])
        self.assertEqual((result["concurrency"], result["peakConcurrentTasks"]), ("parallel-metal-decoder-waves", 2))
        self.assertFalse(result["speedupVerified"])
        self.assertEqual(policy.active, 0)

    def test_metal_denial_uses_serial_once_without_a_trial_device_drain(self):
        policy, decoder = owner(); policy.device_denied = True
        requests = [Request(decoder, index) for index in range(2)]
        for request in requests: request.window.device.type = "mps"
        space["torch"].mps = SimpleNamespace(synchronize=lambda: self.fail("denied Metal wave reached an async drain"))
        result = execute(requests, policy=policy, cancelled=lambda: False)
        self.assertEqual(result["parallelWaves"], 0)
        self.assertEqual([request.thread for request in requests], [threading.get_ident()] * 2)
        self.assertEqual([request.calls for request in requests], [1, 1])
        self.assertEqual(policy.active, 0)

    def test_standard_source_fence_never_enters_joined_worker_or_reserves_parallel_capacity(self):
        policy, decoder = owner()
        decoder.standard_owner_lane = True
        owner_thread = threading.get_ident()
        forwards = [Request(decoder, 0), Request(decoder, 1)]
        outcome = execute(forwards, policy=policy, cancelled=lambda: False)
        self.assertEqual(outcome["concurrency"], "serial-standard-source-fence")
        self.assertEqual(outcome["parallelWaves"], 0)
        self.assertEqual([event.thread for event in forwards], [owner_thread, owner_thread])
        self.assertEqual(policy.admissions, [])
        self.assertFalse(hasattr(decoder, "recall"))

    def test_joined_outputs_keep_order_despite_real_task_overlap(self):
        barrier = threading.Barrier(3)
        tasks = [lambda stopped, i=index: (barrier.wait(timeout=2), i)[1] for index in range(3)]
        values, peak = joined.joined_forward_tasks(tasks, cancelled=lambda: False)
        self.assertEqual(values, [0, 1, 2]); self.assertEqual(peak, 3)
    def test_failure_signals_other_tasks_and_joins_before_return(self):
        ready, exited = threading.Event(), threading.Event()
        def long(stopped):
            ready.set()
            try:
                while not stopped(): threading.Event().wait(.002)
            finally: exited.set()
        def fail(_):
            assert ready.wait(2)
            raise ValueError("inert forward failure")
        with self.assertRaisesRegex(ValueError, "forward failure"):
            joined.joined_forward_tasks((long, fail), cancelled=lambda: False)
        self.assertTrue(exited.is_set())
    def test_stop_before_dispatch_starts_no_task(self):
        tasks = [lambda _: self.fail("stopped wave dispatched work") for _ in range(2)]
        with self.assertRaises(InterruptedError): joined.joined_forward_tasks(tasks, cancelled=lambda: True)
    def test_actual_admitted_dispatch_holds_ram_and_connected_identity_until_join(self):
        policy, decoder = owner(); barrier = threading.Barrier(2)
        requests = [Request(decoder, index, barrier) for index in range(2)]
        result = execute(requests, policy=policy, cancelled=lambda: False)
        self.assertEqual(result["concurrency"], "parallel-cpu-decoder-waves")
        self.assertEqual(result["peakConcurrentTasks"], 2)
        self.assertTrue(result["ownerSerializedActivity"])
        self.assertFalse(result["speedupVerified"])
        self.assertTrue(decoder.recall.checked and decoder.recall.closed)
        self.assertEqual(policy.active, 0)
        self.assertEqual([request.calls for request in requests], [1, 1])
    def test_resource_refusal_uses_owner_serial_path_without_retry(self):
        policy, decoder = owner(); policy.denied = True
        requests = [Request(decoder, index) for index in range(2)]
        result = execute(requests, policy=policy, cancelled=lambda: False)
        self.assertEqual(result["concurrency"], "serial-resource-or-cpu-fallback")
        self.assertEqual([request.thread for request in requests], [threading.get_ident()] * 2)
        self.assertEqual([request.calls for request in requests], [1, 1])
        self.assertFalse(hasattr(decoder, "recall")); self.assertEqual(policy.active, 0)
    def test_freed_cpu_lane_starts_waiting_forward_before_the_slower_branch_finishes(self):
        policy, decoder = owner()
        policy.maximum = 65536 + 16384 + 4 * 2048 + 2 * 4096
        first_started, refill_started = threading.Event(), threading.Event()
        requests = [Request(decoder, index) for index in range(4)]
        slow_run, short_run, refill_run = (requests[index].run for index in range(3))
        def slow(stopped, **kwargs):
            first_started.set()
            self.assertTrue(refill_started.wait(1), "a free admitted lane waited for an unrelated branch")
            return slow_run(stopped, **kwargs)
        def short(stopped, **kwargs):
            self.assertTrue(first_started.wait(1))
            return short_run(stopped, **kwargs)
        def refill(stopped, **kwargs):
            self.assertEqual(policy.active, 1)
            self.assertFalse(requests[0].done)
            refill_started.set()
            return refill_run(stopped, **kwargs)
        requests[0].run, requests[1].run, requests[2].run = slow, short, refill
        result = execute(requests, policy=policy, cancelled=lambda: False)
        self.assertEqual((result["peakConcurrentTasks"], result["parallelWaves"]), (2, 1))
        self.assertEqual([request.calls for request in requests], [1, 1, 1, 1])
        self.assertEqual(policy.active, 0)
    def test_failed_forward_is_not_reexecuted_and_grants_close(self):
        policy, decoder = owner()
        request = Request(decoder, 0)
        def fail(_stopped, **_): request.calls += 1; request.error = ValueError("owned failure")
        request.run = fail
        with self.assertRaisesRegex(ValueError, "owned failure"):
            execute([request, Request(decoder, 1)], policy=policy, cancelled=lambda: False)
        self.assertEqual(request.calls, 1); self.assertEqual(policy.active, 0)
        self.assertTrue(decoder.recall.closed)

    def test_rolling_failure_does_not_start_waiting_work(self):
        policy, decoder = owner()
        policy.maximum = 65536 + 16384 + 3 * 2048 + 2 * 4096
        ready, stopped = threading.Event(), threading.Event()
        requests = [Request(decoder, index) for index in range(3)]
        def fail(_cancel, **_):
            self.assertTrue(ready.wait(1))
            requests[0].calls += 1
            requests[0].error = ValueError("original branch failure")
        def peer(cancel, **_):
            requests[1].calls += 1
            ready.set()
            while not cancel(): stopped.wait(.002)
            stopped.set()
        requests[0].run, requests[1].run = fail, peer
        with self.assertRaisesRegex(ValueError, "original branch failure"):
            execute(requests, policy=policy, cancelled=lambda: False)
        self.assertTrue(stopped.is_set())
        self.assertEqual([request.calls for request in requests], [1, 1, 0])
        self.assertEqual(policy.active, 0)
    def test_foreign_brain_duplicate_owner_or_unqualified_device_refused_before_admission(self):
        for cause in ("duplicate", "device", "brain"):
            policy, decoder = owner(); first, second = Request(decoder, 0), Request(decoder, 1)
            if cause == "duplicate": second.invocation = first.invocation
            if cause == "device": second.window.device.type = "cuda"
            if cause == "brain": second.decoder = object()
            with self.subTest(cause=cause), self.assertRaises(ValueError):
                execute((first, second), policy=policy, cancelled=lambda: False)
            self.assertEqual(policy.admissions, [])


if __name__ == "__main__": unittest.main()
