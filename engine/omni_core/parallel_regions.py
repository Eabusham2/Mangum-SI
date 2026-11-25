"""Bounded, joined independent inference work; no model/hardware on import.

Only the caller knows that its regions are independent at this graph boundary.
This helper does not schedule actions, mutate weights, or call a second model.
The resource lease stays live until the caller consumes the ordered outputs.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from threading import Event

_ACTIVE = ContextVar("omni_parallel_independent_region_wave", default=False)


def admitted_region_width(count, *, cpu_count, intraop_threads, scratch_bytes, compute_budget):
    if any(type(value) is not int or value < 1 for value in (count, cpu_count, intraop_threads, scratch_bytes, compute_budget)):
        return 1
    if _ACTIVE.get(): return 1
    return max(1, min(count, cpu_count // intraop_threads, compute_budget // scratch_bytes))


@contextmanager
def independent_region_wave(tasks, *, reserve, worker_scope, cancelled):
    """Run a pre-admitted independent wave, reduce in original graph order.

    All workers join even on failure/Stop. A failed task is never retried or
    silently replaced by a serial execution. Each task receives a separate copy
    of the parent's ContextVars; mutable resource owners must be thread-safe.
    """
    if _ACTIVE.get(): raise RuntimeError("nested region thread pools are not admitted")
    tasks = tuple(tasks)
    if len(tasks) < 2: raise ValueError("a parallel wave requires two independent regions")
    with reserve():
        if cancelled(): raise InterruptedError("parallel region owner was stopped before dispatch")
        stopped = Event()
        def run(task):
            token = _ACTIVE.set(True)
            try:
                with worker_scope():
                    if stopped.is_set() or cancelled(): raise InterruptedError("parallel region owner was stopped")
                    result = task()
                    if stopped.is_set() or cancelled(): raise InterruptedError("parallel region owner was stopped")
                    return result
            finally:
                _ACTIVE.reset(token)
        futures = []
        # No scope or lease is released while a worker still holds activity.
        with ThreadPoolExecutor(max_workers=len(tasks), thread_name_prefix="omni-region") as pool:
            try:
                for task in tasks:
                    context = copy_context()
                    futures.append(pool.submit(context.run, run, task))
                pending = set(futures)
                while pending:
                    _done, pending = wait(pending, timeout=.032, return_when=FIRST_COMPLETED)
                    if cancelled():
                        stopped.set()
                        raise InterruptedError("parallel region owner was stopped")
                outputs = [future.result() for future in futures]
            except BaseException:
                stopped.set()
                for future in futures: future.cancel()
                raise
        try:
            yield outputs
        finally:
            outputs.clear()
