"""Real joined threads with inert forwards/policies, never a native model."""
from __future__ import annotations

import ast
import importlib.util
import threading
import unittest
from contextlib import nullcontext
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
    def __init__(self): self.active, self.denied, self.admissions, self.maximum = 0, False, [], float("inf")
    def reserve_ram(self, count, label, **_options):
        self.admissions.append((count, label))
        if self.denied or count > self.maximum: raise Pause("inert no parallel headroom")
        return Lease(self)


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
    def test_wide_wave_refusal_still_joins_the_largest_pair_that_fits(self):
        policy, decoder = owner()
        policy.maximum = 65536 + 16384 + 4 * 2048 + 2 * 4096
        barriers = [threading.Barrier(2), threading.Barrier(2)]
        requests = [Request(decoder, index, barriers[index // 2]) for index in range(4)]
        result = execute(requests, policy=policy, cancelled=lambda: False)
        self.assertEqual((result["peakConcurrentTasks"], result["parallelWaves"]), (2, 2))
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
