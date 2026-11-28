"""Joined CPU decoder waves; every action/sample remains on the owner lane.

No model is created. No task outlives its reservation. A failed forward is
not retried. These are real concurrent task lifetimes, not a speed guarantee.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from contextlib import ExitStack
from contextvars import copy_context
from threading import Event, Lock
import os


def joined_forward_tasks(tasks, *, cancelled):
    tasks = tuple(tasks)
    if len(tasks) < 2: raise ValueError("a joined decoder wave needs at least two owned tasks")
    stopped, lock = Event(), Lock()
    active = peak = 0
    def halted(): return stopped.is_set() or cancelled()
    def run(task):
        nonlocal active, peak
        if halted(): raise InterruptedError("private decoder wave stopped before dispatch")
        with lock:
            active += 1; peak = max(peak, active)
        try: return task(halted)
        finally:
            with lock: active -= 1
    futures = []
    with ThreadPoolExecutor(max_workers=len(tasks), thread_name_prefix="omni-private-decoder") as pool:
        try:
            for task in tasks:
                if halted(): raise InterruptedError("private decoder wave stopped while dispatching")
                context = copy_context()
                futures.append(pool.submit(context.run, run, task))
            pending = set(futures)
            while pending:
                done, pending = wait(pending, timeout=.032, return_when=FIRST_COMPLETED)
                if cancelled(): raise InterruptedError("private decoder wave stopped")
                for future in done:
                    error = future.exception()
                    if error is not None: raise error
            values = [future.result() for future in futures]
        except BaseException:
            stopped.set()
            for future in futures: future.cancel()
            raise
        # Executor exit joins every admitted thread before any caller can
        # close a request, snapshot a frontier or release a memory grant.
    return values, peak


def requires_serial_standard_fence(decoder):
    """Standard borrows a Torch mode whose concurrent lifetime is unqualified."""
    from .standard_regional import standard_regional_for
    from .standard_connected_runtime import connected_standard_routes
    # Standard's read-only source fence uses TorchDispatchMode. Its Python
    # flags are process-global on the pinned runtime, even though the
    # dispatcher stacks are thread-local. Overlapping exits can give both
    # false present and false absent signals. Do not mutate Torch globals.
    return standard_regional_for(decoder) is not None or bool(connected_standard_routes(decoder))


def execute_admitted_forward_wave(requests, *, policy, cancelled):
    """Consume exactly these ready private forwards, in bounded joined waves.

    The caller must provide flags-only cancellation and must not invoke this
    before every session is at a pure-forward boundary. Requests retain their
    results for subsequent owner-ordered sampling/Ponder; nothing is emitted.
    """
    import torch
    from .connected_regions import NativeRegion
    from .connected_recall_wave import PreparedConnectedRecallWave
    from .offload import NeuralStateResourcePause

    requests = tuple(requests)
    if not requests: return {"concurrency": "no-ready-forwards", "peakConcurrentTasks": 0, "waves": 0}
    decoder = requests[0].decoder
    if (len({id(request) for request in requests}) != len(requests)
            or len({id(request.invocation) for request in requests}) != len(requests)
            or any(request.decoder is not decoder or request.window.device.type != "cpu" or request.done or request.closed
                for request in requests)):
        raise ValueError("CPU decoder wave lost its distinct same-brain ready owners")
    pager = decoder._working_pager()
    if pager is None or pager.resource_policy is not policy:
        raise ValueError("CPU decoder wave has no current working-memory resource owner")
    if requires_serial_standard_fence(decoder):
        for request in requests:
            if cancelled(): raise InterruptedError("private decoder serial fallback stopped")
            request.run(cancelled)
            if request.error is not None: raise request.error
        return {"concurrency": "serial-standard-source-fence", "peakConcurrentTasks": 1,
            "waves": len(requests), "parallelWaves": 0, "ownerSerializedActivity": True,
            "candidateHostEffects": 0, "speedupVerified": False}
    try: cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    except OSError: cpus = 1
    width = max(1, min(len(requests), cpus // max(1, torch.get_num_threads())))
    regions = sum(isinstance(module, NativeRegion) for module in decoder.modules())
    metadata_bytes = 65536 + regions * 16384 + len(requests) * 2048
    # Each forward already chooses bounded kernel tiles. Reserve their full
    # possible simultaneous envelopes, not a guessed cheap prefix sample.
    forward_bytes = max(1, int(pager.device_tile_budget_bytes))
    peak, waves, parallel_waves = 1, 0, 0
    offset = 0
    while offset < len(requests):
        if cancelled(): raise InterruptedError("private decoder wave stopped before admission")
        with ExitStack() as lifetime:
            held = None
            count = min(width, len(requests) - offset)
            while count > 1:
                if cancelled(): raise InterruptedError("private decoder wave stopped during admission")
                try:
                    held = policy.reserve_ram(metadata_bytes + forward_bytes * count,
                        "joined Best Work CPU decoder wave", _optional_coalesced=True)
                    break
                except NeuralStateResourcePause:
                    # Only size bids may be retried. No forward has started.
                    count -= 1
            if held is None:
                request = requests[offset]
                request.run(cancelled)
                if request.error is not None: raise request.error
                waves += 1
                offset += 1
                continue
            lifetime.enter_context(held)
            batch = requests[offset:offset + count]
            try:
                recall = PreparedConnectedRecallWave(decoder, policy, cancelled=cancelled)
            except (ValueError, NeuralStateResourcePause) as error:
                if vars(decoder).get("mini_memory") is None or getattr(error, "retirement_owner", None) is not None:
                    raise
                # The optional Mini source capture refused before any worker
                # ran. Return its envelope before the original owner forwards.
                lifetime.close()
                request = requests[offset]
                request.run(cancelled)
                if request.error is not None: raise request.error
                waves += 1
                offset += 1
                continue
            lifetime.callback(recall.close)
            def execute(request, stopped):
                request.run(stopped, recall_wave=recall)
                if request.error is not None: raise request.error
                return None
            _values, observed = joined_forward_tasks(
                [lambda stopped, request=request: execute(request, stopped) for request in batch], cancelled=cancelled)
            recall.validate()
            peak = max(peak, observed)
            waves += 1; parallel_waves += 1
            offset += count
    return {"concurrency": "parallel-cpu-decoder-waves" if parallel_waves else "serial-resource-or-cpu-fallback",
        "peakConcurrentTasks": peak, "waves": waves, "parallelWaves": parallel_waves,
        "ownerSerializedActivity": True, "candidateHostEffects": 0, "speedupVerified": False}
