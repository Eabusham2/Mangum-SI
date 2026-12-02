"""Joined CPU and same-owner GPU decoder waves; actions/sample stay on the owner lane.

No model is created. No task outlives its reservation. A failed forward is
not retried. These are real concurrent task lifetimes, not a speed guarantee.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from contextlib import ExitStack
from contextvars import copy_context
from threading import Event, Lock
import os
import re


def joined_forward_tasks(tasks, *, cancelled):
    tasks = tuple(tasks)
    return _join_forward_lanes(tuple(lambda stopped, _lane, task=task: task(stopped) for task in tasks),
                               width=len(tasks), cancelled=cancelled)


def _join_forward_lanes(tasks, *, width, cancelled, stable_threads=False):
    """Refill only retired slots and return results in original owner order."""
    if type(width) is not int or not 2 <= width <= len(tasks):
        raise ValueError("a joined decoder wave needs at least two admitted lanes")
    stopped, lock = Event(), Lock()
    active = peak = 0
    failure = None
    def halted(): return stopped.is_set() or cancelled()
    def run(task, lane):
        nonlocal active, peak, failure
        if halted(): raise InterruptedError("private decoder wave stopped before dispatch")
        with lock:
            active += 1; peak = max(peak, active)
        try: return task(halted, lane)
        except BaseException as error:
            with lock:
                if failure is None: failure = error
                stopped.set()
            raise
        finally:
            with lock: active -= 1
    next_index = 0
    results, pending = [None] * len(tasks), {}
    with ExitStack() as workers:
        if stable_threads:
            # Refill the same host thread as well as the same device stream:
            # the existing ROCm contract prices one workspace pair per lane.
            pools = tuple(workers.enter_context(ThreadPoolExecutor(max_workers=1,
                thread_name_prefix=f"omni-private-decoder-{lane}")) for lane in range(width))
        else:
            shared = workers.enter_context(ThreadPoolExecutor(max_workers=width, thread_name_prefix="omni-private-decoder"))
            pools = (shared,) * width
        def check():
            if cancelled(): raise InterruptedError("private decoder wave stopped")
            if failure is not None: raise failure
        def submit(lane):
            nonlocal next_index
            check()
            index = next_index
            next_index += 1
            context = copy_context()
            pending[pools[lane].submit(context.run, run, tasks[index], lane)] = (index, lane)
        try:
            for lane in range(width): submit(lane)
            while pending:
                done, _ = wait(tuple(pending), timeout=.032, return_when=FIRST_COMPLETED)
                check()
                retired = []
                for future in sorted(done, key=lambda item: pending[item][0]):
                    index, lane = pending.pop(future)
                    results[index] = future.result()
                    retired.append(lane)
                for lane in retired:
                    if next_index < len(tasks): submit(lane)
        except BaseException:
            stopped.set()
            for future in pending: future.cancel()
            raise
        # Executor exit joins every admitted thread before any caller can
        # close a request, snapshot a frontier or release a memory grant.
    return results, peak


def requires_serial_standard_fence(decoder):
    """Standard borrows a Torch mode whose concurrent lifetime is unqualified."""
    from .standard_regional import standard_regional_for
    from .standard_connected_runtime import connected_standard_routes
    # Standard's read-only source fence uses TorchDispatchMode. Its Python
    # flags are process-global on the pinned runtime, even though the
    # dispatcher stacks are thread-local. Overlapping exits can give both
    # false present and false absent signals. Do not mutate Torch globals.
    return standard_regional_for(decoder) is not None or bool(connected_standard_routes(decoder))


def _rocm_home_identity(torch, device, properties):
    from .integrated_gpu import hip_device_pci_identity, integrated_gpu_identity
    from .mini_projection_preferences import _ROCM_PROJECTION

    # Price both PyTorch 2.10 workspace pools. An altered or unknown runtime
    # keeps its incumbent schedule instead of guessing its launch footprint.
    if str(torch.__version__).split("+", 1)[0] != "2.10.0" or any(name in os.environ for name in (
            "CUBLAS_WORKSPACE_CONFIG", "HIPBLAS_WORKSPACE_CONFIG", "ROCBLAS_WORKSPACE_CONFIG",
            "CUBLASLT_WORKSPACE_SIZE", "HIPBLASLT_WORKSPACE_SIZE")):
        return None
    index = int(device.split(":", 1)[1])
    identity = integrated_gpu_identity(torch, index, properties)
    if identity["rocm"] is not True or identity["integrated"] is not False:
        return None
    def stable(value):
        return (_ROCM_PROJECTION.fullmatch("cuda:" + value) is not None
                and any(char not in "0-" for char in value.lower().removeprefix("gpu-")))
    native = str(getattr(properties, "uuid", "") or getattr(properties, "pci_bus_id", "") or "")
    if not stable(native):
        native = hip_device_pci_identity(torch, index) or ""
    if not stable(native): return None
    arch = getattr(properties, "gcnArchName", "")
    base = 128 if not arch or "gfx94" in arch or "gfx95" in arch else 32
    return "cuda:" + native, (base + 76) * 1024**2


def _cuda_home_read(policy, device, measure_allocator=True):
    """Read the dedicated Torch CUDA/HIP owner and its actual stream."""
    import torch
    hip = getattr(torch.version, "hip", None)
    if (re.fullmatch(r"cuda:[0-9]+", device) is None or str(policy.execution_device) != device
            or getattr(policy, "_cooperative_projection_auto", False) or getattr(policy, "_cooperative_cpu_winners", False)
            or not (getattr(torch.version, "cuda", None) or hip)
            or not torch.cuda.is_available() or not torch.cuda.is_initialized()):
        return None
    try:
        props = torch.cuda.get_device_properties(device)
        workspace = ()
        if hip:
            native = _rocm_home_identity(torch, device, props)
            if native is None: return None
            expected, per_pair = native
            workspace = (per_pair,)
        else:
            expected = "cuda:" + str(props.uuid)
        grant = policy.shared_ledger.device_grant(policy.shared_resource_owner_id, device)
        if (not grant or grant["device_id"] != expected or grant["memory_group_id"] != expected or grant["shared_with_ram"]):
            return None
        if measure_allocator:
            budget = policy.device_budget(device, fresh=True)
            if (not budget or budget.get("backend") != "cuda" or budget.get("executionDevice") != device
                    or budget.get("deviceId") != expected or budget.get("memoryGroupId") != expected
                    or budget.get("enabled") is not True or budget.get("capacityMeasured") is not True
                    or budget.get("allocatorMeasurementVerified") is not True or budget.get("retainedStorageSupported") is not True
                    or budget.get("sharedWithRam") is not False):
                return None
        with torch.cuda.device(device):
            if torch.cuda.is_current_stream_capturing(): return None
            stream = torch.cuda.current_stream(device)
        if str(stream.device) != device or type(stream.cuda_stream) is not int:
            return None
        if stream.cuda_stream == 0:
            # A default stream is observed only from its owner thread. It
            # becomes a producer dependency, never a worker launch queue.
            if not callable(getattr(torch.cuda, "Stream", None)) or torch.cuda.default_stream(device) != stream:
                return None
        elif stream.cuda_stream <= 2:
            return None  # Do not transfer ambiguous legacy/per-thread sentinels.
        return (expected, grant["epoch"], grant["selection_sha256"], stream.cuda_stream, *workspace), stream
    except InterruptedError:
        raise
    except (AttributeError, TypeError, ValueError, RuntimeError, KeyError, OSError):
        return None  # Unknown physical identity/capacity never issues a new route.


def qualified_cuda_home(brain, device):
    """No placement authority: only an already-selected concrete live home."""
    if (getattr(brain.config, "device", None) != device or getattr(brain, "device_backend", None) != "cuda"
            or str(brain.device) != device or str(getattr(brain.working_attention_pager, "compute_device", None)) != device):
        return None
    observed = _cuda_home_read(brain.resource_policy, device)
    return None if observed is None else observed[0]


def _private_cuda_streams(torch, target, owner_stream, count):
    # The caller is the CUDA owner and keeps the input windows, cache forks,
    # and learned read-only owners alive until all borrowed streams retire.
    with torch.cuda.device(target):
        lanes = tuple(torch.cuda.Stream(device=target) for _ in range(count))
        handles = [lane.cuda_stream for lane in lanes]
        if (len(set(handles)) != count or any(type(handle) is not int or handle <= 2 for handle in handles)
                or any(str(lane.device) != target for lane in lanes)):
            raise ValueError("the CUDA runtime did not supply distinct same-owner branch streams")
        for lane in lanes:
            lane.wait_stream(owner_stream)
    return lanes


def _drain_private_cuda_streams(torch, target, lanes):
    failure = None
    for lane in lanes:
        try: lane.synchronize()
        except BaseException as error: failure = failure or error
    if failure is not None:
        # Retire other queues even when one failed; never replay a forward.
        try: torch.cuda.synchronize(target)
        except BaseException as cleanup: raise failure from cleanup
        raise failure


def joined_forward_width(count, *, device, cpu_slots, private_cuda=False):
    """The first bid, not a grant. RCC tries smaller envelopes before dispatch."""
    if device == "cuda" and private_cuda:
        # Ordinary branch plus the existing maximum sixteen alternatives.
        return min(count, 17)
    if device in {"mps", "cuda"}:
        return min(count, 2)  # Existing shared-stream submission overlap.
    return min(count, max(1, cpu_slots))


def execute_admitted_forward_wave(requests, *, policy, cancelled, branch_projection=None):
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
    decoder, device = requests[0].decoder, requests[0].window.device.type
    if branch_projection is not None and (device != "cpu" or type(branch_projection.width) is not int
            or not 2 <= branch_projection.width <= 8 or not callable(branch_projection.run)):
        raise ValueError("borrowed branch projection needs bounded distinct lanes for CPU-owned forwards")
    cuda = device == "cuda"
    target = str(requests[0].window.device) if cuda else device
    if (device not in {"cpu", "mps", "cuda"} or len({id(request) for request in requests}) != len(requests)
            or len({id(request.invocation) for request in requests}) != len(requests)
            or any(request.decoder is not decoder or request.window.device.type != device or request.done or request.closed
                or (cuda and str(request.window.device) != target)
                for request in requests)):
        raise ValueError("decoder wave lost its distinct same-brain, same-device ready owners")
    pager = decoder._working_pager()
    if pager is None or pager.resource_policy is not policy:
        raise ValueError("decoder wave has no current working-memory resource owner")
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
    # MPS has one Torch command stream. Two owned host tasks may overlap
    # preparation/submission. CUDA may use private lanes after the default
    # owner stream's producer dependency, or the incumbent explicit stream.
    metal = device == "mps"
    gpu = metal or cuda
    cuda_home = _cuda_home_read(policy, target) if cuda else None
    private_cuda = cuda_home is not None and cuda_home[0][3] == 0
    rocm_workspace = cuda_home[0][4] if cuda_home is not None and len(cuda_home[0]) > 4 else 0
    pinned_rocm = private_cuda and rocm_workspace > 0
    cpu_slots = cpus // max(1, torch.get_num_threads()) if not gpu else 1
    width = joined_forward_width(len(requests), device=device, cpu_slots=cpu_slots, private_cuda=private_cuda)
    if branch_projection is not None:
        width = min(width, branch_projection.width)
    backend = "Metal" if metal else "ROCm" if rocm_workspace else "CUDA" if cuda else "CPU"
    purpose = f"joined Best Work {backend} decoder wave"
    regions = sum(isinstance(module, NativeRegion) for module in decoder.modules())
    metadata_bytes = 65536 + regions * 16384 + len(requests) * 2048
    # Each forward already chooses bounded kernel tiles. Reserve their full
    # possible simultaneous envelopes, not a guessed cheap prefix sample.
    forward_bytes = max(1, int(pager.device_tile_budget_bytes))
    peak, waves, parallel_waves, projected_waves, projected_branches = 1, 0, 0, 0, 0
    offset = 0
    while offset < len(requests):
        if cancelled(): raise InterruptedError("private decoder wave stopped before admission")
        with ExitStack() as lifetime:
            held = None
            count = min(width, len(requests) - offset)
            while count > 1:
                if cancelled(): raise InterruptedError("private decoder wave stopped during admission")
                try:
                    if gpu:
                        if cuda:
                            current = _cuda_home_read(policy, target)
                            if cuda_home is None or current is None or current[0] != cuda_home[0]: break
                        # ROCm uses either one shared stream or one persistent
                        # worker per private stream, so only count pairs exist.
                        allocation = policy.require_device(target, (forward_bytes + rocm_workspace) * count, purpose)
                        if (not allocation or allocation.get("sharedWithRam") is not metal
                                or (cuda and (allocation.get("deviceId") != cuda_home[0][0]
                                    or allocation.get("memoryGroupId") != cuda_home[0][0]))):
                            break  # No matching current allocator headroom for this bid.
                    held = policy.reserve_ram(metadata_bytes + forward_bytes * count, purpose, _optional_coalesced=True)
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
            # CPU forwards and private CUDA lanes release their per-forward
            # work before returning. Refill a freed slot under this same
            # reservation instead of waiting for the slowest peer. Shared
            # device streams still drain the complete fixed group together.
            rolling = device == "cpu" or private_cuda
            batch = requests[offset:] if rolling else requests[offset:offset + count]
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
            if cuda:
                # RAM admission and the recall capture can outlive the device
                # bid. Recheck the exact owner, epoch and stream before issuing
                # any private work; the already-priced bid needs no new probe.
                dispatch_home = _cuda_home_read(policy, target, False)
                if dispatch_home is None or dispatch_home[0] != cuda_home[0]:
                    lifetime.close()
                    if cancelled(): raise InterruptedError("private decoder wave stopped after its CUDA bid changed")
                    request = requests[offset]
                    request.run(cancelled)
                    if request.error is not None: raise request.error
                    waves += 1
                    offset += 1
                    continue
            stream = None if cuda_home is None else cuda_home[1]
            streams = ()
            if private_cuda:
                try: streams = _private_cuda_streams(torch, target, stream, count)
                except InterruptedError: raise
                except (AttributeError, TypeError, ValueError, RuntimeError, OSError):
                    # No branch forward has entered. Release this optional
                    # bid before using the original serial decoder once.
                    lifetime.close()
                    request = requests[offset]
                    request.run(cancelled)
                    if request.error is not None: raise request.error
                    waves += 1
                    offset += 1
                    continue
            def execute(request, stopped, lane):
                projected = False
                if cuda:
                    owner = streams[lane] if streams else stream
                    with torch.cuda.device(target), torch.cuda.stream(owner):
                        if streams: request.run(stopped, recall_wave=recall, drain_before_release=owner.synchronize)
                        else: request.run(stopped, recall_wave=recall)
                elif branch_projection is not None:
                    entered = False
                    def once():
                        nonlocal entered
                        if entered:
                            raise RuntimeError("projected Best Work branch attempted to replay a forward")
                        entered = True
                        request.run(stopped, recall_wave=recall)
                        if request.error is not None: raise request.error
                    used = branch_projection.run(lane, request, stopped, once)
                    projected = used is True and entered
                    if not entered:
                        once()  # A device may decline before the original has entered.
                else:
                    request.run(stopped, recall_wave=recall)
                if request.error is not None: raise request.error
                return projected
            def join():
                tasks = tuple(lambda stopped, lane, request=request: execute(request, stopped, lane) for request in batch)
                return _join_forward_lanes(tasks, width=count, cancelled=cancelled, stable_threads=pinned_rocm)
            if gpu:
                drain = torch.mps.synchronize if metal else (lambda: _drain_private_cuda_streams(torch, target, streams)) if streams else stream.synchronize
                try:
                    _values, observed = join()
                except BaseException as error:
                    try: drain()
                    except BaseException as completion_error:
                        if not callable(getattr(error, "add_note", None)): raise error from completion_error
                        error.add_note(f"{backend} wave completion also failed: {completion_error}")
                    raise
                # Python thread lifetimes ending do not retire asynchronous
                # device work. Drain it before closing branches, recall or RAM.
                drain()
                if cuda:
                    current = _cuda_home_read(policy, target)
                    if current is None or current[0] != cuda_home[0]:
                        raise RuntimeError(f"Best Work {backend} owner/grant changed during its joined wave")
            else:
                _values, observed = join()
            recall.validate()
            if branch_projection is not None:
                submitted = sum(value is True for value in _values)
                projected_branches += submitted
                projected_waves += int(observed > 1 and submitted > 1)
            peak = max(peak, observed)
            waves += 1
            parallel_waves += int(observed > 1)
            offset += len(batch)
    stream_kind = "-private-stream" if private_cuda else "-owner-stream" if cuda else ""
    return {"concurrency": ("parallel-regional-cuda-projection-waves" if projected_waves else
            f"parallel-{backend.lower()}{stream_kind}-decoder-waves" if parallel_waves else
            f"serial-resource-or-{backend.lower()}-fallback"),
        "peakConcurrentTasks": peak, "waves": waves, "parallelWaves": parallel_waves,
        "ownerSerializedActivity": True, "candidateHostEffects": 0, "speedupVerified": False,
        **({"projectedBranches": projected_branches, "projectedWaves": projected_waves} if branch_projection is not None else {})}
