"""Real threads/inert tasks only: no torch, weights or model construction."""
import contextvars
import importlib.util
import threading
import unittest
from contextlib import contextmanager, nullcontext
from pathlib import Path

path = (Path(__file__).resolve().parents[2] / "engine") / "omni_core/parallel_regions.py"
spec = importlib.util.spec_from_file_location("inert_parallel_regions", path)
P = importlib.util.module_from_spec(spec); spec.loader.exec_module(P)


class ParallelRegions(unittest.TestCase):
    def test_width_respects_cpu_threads_memory_and_nested_scope(self):
        options = dict(cpu_count=12, intraop_threads=4, scratch_bytes=100, compute_budget=1000)
        self.assertEqual(P.admitted_region_width(8, **options), 3)
        self.assertEqual(P.admitted_region_width(8, **{**options, "compute_budget": 200}), 2)
        self.assertEqual(P.admitted_region_width(8, **{**options, "intraop_threads": 16}), 1)
        self.assertEqual(P.admitted_region_width(8, **{**options, "scratch_bytes": True}), 1)
        token = P._ACTIVE.set(True)
        try: self.assertEqual(P.admitted_region_width(8, **options), 1)
        finally: P._ACTIVE.reset(token)

    def test_real_overlap_separate_contexts_order_and_lease_lifetime(self):
        owner = contextvars.ContextVar("owner", default="missing")
        owner.set("actual-owner")
        barrier, events = threading.Barrier(2), []
        @contextmanager
        def reserve():
            events.append("admitted")
            try: yield
            finally: events.append("released")
        def task(index):
            self.assertEqual(owner.get(), "actual-owner")
            owner.set(str(index))
            self.assertEqual(P.admitted_region_width(4, cpu_count=8, intraop_threads=1, scratch_bytes=1, compute_budget=100), 1)
            barrier.wait(timeout=2)
            self.assertEqual(owner.get(), str(index))
            return index
        with P.independent_region_wave([lambda: task(0), lambda: task(1)], reserve=reserve,
                worker_scope=nullcontext, cancelled=lambda: False) as outputs:
            self.assertEqual(outputs, [0, 1])
            self.assertEqual(events, ["admitted"])
            self.assertEqual(owner.get(), "actual-owner")
        self.assertEqual(events, ["admitted", "released"])
        self.assertEqual(outputs, [])

    def test_failure_joins_sibling_and_never_replays_work(self):
        barrier, completed, events = threading.Barrier(2), [], []
        @contextmanager
        def reserve():
            try: yield
            finally: events.append(list(completed))
        def fail():
            barrier.wait(timeout=2)
            raise RuntimeError("inert region failure")
        def finish():
            barrier.wait(timeout=2)
            completed.append("once")
            return "finished"
        with self.assertRaisesRegex(RuntimeError, "inert region failure"):
            with P.independent_region_wave([fail, finish], reserve=reserve,
                    worker_scope=nullcontext, cancelled=lambda: False): self.fail("must not publish partial result")
        self.assertEqual(completed, ["once"])
        self.assertEqual(events, [["once"]])

    def test_stop_before_dispatch_executes_nothing_and_releases(self):
        events = []
        @contextmanager
        def reserve():
            try: yield
            finally: events.append("released")
        with self.assertRaises(InterruptedError):
            with P.independent_region_wave([lambda: events.append("bad")] * 2, reserve=reserve,
                    worker_scope=nullcontext, cancelled=lambda: True): self.fail("must not publish")
        self.assertEqual(events, ["released"])


if __name__ == "__main__": unittest.main()
