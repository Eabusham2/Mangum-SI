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


def _join_forward_lanes(tasks, *, width, cancelled, stable_threads=False, owner_reads=None, native_cohort=None):
    """Refill only retired slots and return results in original owner order."""
    if type(width) is not int or not 2 <= width <= len(tasks):
        raise ValueError("a joined decoder wave needs at least two admitted lanes")
    if native_cohort is not None and (len(tasks) != width or owner_reads is not None):
        raise ValueError("native mode cohorts need fixed lanes without a host operand mailbox")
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
        if native_cohort is not None:
            # Registered before pools: the assertion runs only after their
            # exits have joined every lane and its thread-affine cleanup.
            workers.callback(native_cohort.require_retired)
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
            if native_cohort is not None and native_cohort.failure is not None:
                raise native_cohort.failure
            if failure is not None: raise failure
        def submit(lane):
            nonlocal next_index
            check()
            index = next_index
            next_index += 1
            context = copy_context()
            future = pools[lane].submit(context.run, run, tasks[index], lane)
            pending[future] = (index, lane)
            if owner_reads is not None:
                future.add_done_callback(lambda _completed: owner_reads.wake.set())
        try:
            for lane in range(width): submit(lane)
            while pending:
                if owner_reads is None:
                    done, _ = wait(tuple(pending), timeout=.032, return_when=FIRST_COMPLETED)
                else:
                    owner_reads.wake.clear()
                    check()
                    serviced = owner_reads.service_one()
                    done, _ = wait(tuple(pending), timeout=0, return_when=FIRST_COMPLETED)
                    if not done and not serviced:
                        owner_reads.wake.wait(.032)
                check()
                retired = []
                for future in sorted(done, key=lambda item: pending[item][0]):
                    index, lane = pending.pop(future)
                    results[index] = future.result()
                    retired.append(lane)
                for lane in retired:
                    if next_index < len(tasks): submit(lane)
        except BaseException as error:
            stopped.set()
            if native_cohort is not None:
                native_cohort.abort(error)
            if owner_reads is not None:
                # A lane may be waiting for a host operand, not in Future
                # cancellation. Retire the mailbox before the pool joins.
                owner_reads.abort()
            for future in pending: future.cancel()
            raise
        # Executor exit joins every admitted thread before any caller can
        # close a request, snapshot a frontier or release a memory grant.
    return results, peak


def requires_serial_standard_fence(decoder):
    """Standard needs serial execution UNLESS its actual ordered cohort owns the modes."""
    from .standard_regional import standard_regional_for
    from .standard_connected_runtime import connected_standard_routes
    # Standard's read-only source fence uses TorchDispatchMode. Its Python
    # flags are process-global on the pinned runtime, even though the
    # dispatcher stacks are thread-local. Overlapping exits can give both
    # false present and false absent signals. Only the explicit native cohort
    # may overlap these lifetimes; do not mutate Torch globals or drop fences.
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
    if device in {"mps", "cuda", "npu", "tpu", "lpu", "xpu"} or device.split(":", 1)[0] in {"npu", "tpu", "lpu", "xpu"}:
        return min(count, 2)  # Existing shared-stream submission overlap.
    return min(count, max(1, cpu_slots))


def execute_admitted_forward_wave(requests, *, policy, cancelled, branch_projection=None, basic_owner=None, ultra_owner=None,
                                  standard_owner=None, transfer_owner=None):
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
    ultra_brain = None
    standard_brain = None
    transfer_brain = None
    if transfer_owner is not None:
        from .best_work_controls import BestWorkControlFlags
        transfer_brain, transfer_flags = transfer_owner
        if (type(transfer_flags) is not BestWorkControlFlags or not transfer_flags.current()
                or transfer_flags.brain is not transfer_brain or transfer_brain.decoder is not decoder
                or transfer_brain.resource_policy is not policy):
            raise ValueError("retained transport joins require their actual same-brain admitted owner")
    optional = device in {"npu", "tpu", "lpu", "xpu"}
    if standard_owner is not None:
        from .best_work_controls import BestWorkControlFlags
        from .standard_best_work_cohort import standard_cohort_eligible
        from .accelerator_storage import OPTIONAL_STORAGE_BACKENDS
        standard_brain, standard_flags = standard_owner
        optional = device in OPTIONAL_STORAGE_BACKENDS
        if (basic_owner is not None or ultra_owner is not None or branch_projection is not None
                or type(standard_flags) is not BestWorkControlFlags or not standard_flags.current()
                or standard_flags.brain is not standard_brain or standard_brain.decoder is not decoder
                or standard_brain.resource_policy is not policy or not standard_cohort_eligible(standard_brain)):
            raise ValueError("Standard native cohorts require their actual same-home admitted owner")
    if ultra_owner is not None:
        from .best_work_controls import BestWorkControlFlags
        ultra_brain, ultra_flags = ultra_owner
        if (basic_owner is not None or branch_projection is not None or device not in {"cpu", "mps"} and not optional
                or type(ultra_flags) is not BestWorkControlFlags or not ultra_flags.current()
                or ultra_flags.brain is not ultra_brain or ultra_brain.decoder is not decoder
                or ultra_brain.resource_policy is not policy):
            raise ValueError("Ultra mode cohorts require their actual admitted native owner")
    if basic_owner is not None:
        from .basic_best_work_reads import basic_read_cleanup_pending, prepare_basic_best_work_reads, run_basic_serial
        brain, domain, flags = basic_owner
        if device != "cpu" or branch_projection is not None or brain.decoder is not decoder or domain.policy is not policy:
            raise ValueError("Basic host reads require their actual CPU wave")
        def serial(request):
            run_basic_serial(request, cancelled, brain, domain, flags)
    else:
        def serial(request):
            request.run(cancelled)
    if branch_projection is not None and (device != "cpu" or type(branch_projection.width) is not int
            or not 2 <= branch_projection.width <= 8 or not callable(branch_projection.run)):
        raise ValueError("borrowed branch projection needs bounded distinct lanes for CPU-owned forwards")
    cuda = device == "cuda"
    target = str(requests[0].window.device) if cuda or optional else device
    if (device not in {"cpu", "mps", "cuda"} and not optional or len({id(request) for request in requests}) != len(requests)
            or len({id(request.invocation) for request in requests}) != len(requests)
            or any(request.decoder is not decoder or request.window.device.type != device or request.done or request.closed
                or ((cuda or optional) and str(request.window.device) != target)
                for request in requests)):
        raise ValueError("decoder wave lost its distinct same-brain, same-device ready owners")
    pager = decoder._working_pager()
    if pager is None or pager.resource_policy is not policy:
        raise ValueError("decoder wave has no current working-memory resource owner")
    standard_transfers = None
    if standard_brain is not None or ultra_brain is not None or basic_owner is not None or transfer_brain is not None:
        from .standard_best_work_cohort import StandardTransferJoin
        transport_brain = (standard_brain if standard_brain is not None else ultra_brain if ultra_brain is not None
            else brain if basic_owner is not None else transfer_brain)
        standard_transfers = StandardTransferJoin(transport_brain)
    if requires_serial_standard_fence(decoder) and standard_brain is None:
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
    gpu = metal or cuda or optional
    cuda_home = _cuda_home_read(policy, target) if cuda else None
    private_cuda = cuda_home is not None and cuda_home[0][3] == 0
    rocm_workspace = cuda_home[0][4] if cuda_home is not None and len(cuda_home[0]) > 4 else 0
    pinned_rocm = private_cuda and rocm_workspace > 0
    cpu_slots = cpus // max(1, torch.get_num_threads()) if not gpu else 1
    width = joined_forward_width(len(requests), device=device, cpu_slots=cpu_slots, private_cuda=private_cuda)
    if standard_brain is not None: width = min(width, 17)
    if branch_projection is not None:
        width = min(width, branch_projection.width)
    backend = "Metal" if metal else "ROCm" if rocm_workspace else "CUDA" if cuda else device.upper() if optional else "CPU"
    purpose = f"joined Best Work {backend} decoder wave"
    regions = sum(isinstance(module, NativeRegion) for module in decoder.modules())
    metadata_bytes = 65536 + regions * 16384 + len(requests) * 2048
    if basic_owner is not None:
        from .model import OmniDecoder
        from .connected_regions import ConnectedOmniDecoder
        metadata_bytes += 32768 + sum(1 for _ in decoder.modules()) * 1024
        # Nested signatures repeat only owner/control METADATA, not learned
        # bytes. Price every actual decoder subtree before constructing those
        # private read frontiers, including deeply retained parent forests.
        metadata_bytes += sum(32768 + sum(1 for _ in node.modules()) * 2048
            for node in decoder.modules() if type(node) in (OmniDecoder, ConnectedOmniDecoder))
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
                    if standard_transfers is not None: standard_transfers.admit(count, forward_bytes)
                    if gpu:
                        if cuda:
                            current = _cuda_home_read(policy, target)
                            if cuda_home is None or current is None or current[0] != cuda_home[0]: break
                        # ROCm uses either one shared stream or one persistent
                        # worker per private stream, so only count pairs exist.
                        allocation = policy.require_device(target, (forward_bytes + rocm_workspace) * count, purpose)
                        if (not allocation or (not optional and allocation.get("sharedWithRam") is not metal)
                                or (optional and (allocation.get("enabled") is not True
                                    or allocation.get("capacityMeasured") is not True
                                    or allocation.get("executionDevice") != target))
                                or (cuda and (allocation.get("deviceId") != cuda_home[0][0]
                                    or allocation.get("memoryGroupId") != cuda_home[0][0]))):
                            break  # No matching current allocator headroom for this bid.
                    held = policy.reserve_ram(metadata_bytes + forward_bytes * count, purpose, _optional_coalesced=True)
                    break
                except NeuralStateResourcePause as error:
                    # Only size bids may be retried. No forward has started.
                    # A prior owner that failed retirement is not a smaller
                    # capacity bid: it must settle before another can enter.
                    if basic_owner is not None and basic_read_cleanup_pending(error): raise
                    if any(getattr(error, field, None) is not None for field in
                            ("retirement_owner", "device_reservation_retirement_owner", "cleanup_error")):
                        raise
                    count -= 1
            if held is None:
                request = requests[offset]
                serial(request)
                if request.error is not None: raise request.error
                waves += 1
                offset += 1
                continue
            lifetime.enter_context(held)
            # CPU forwards and private CUDA lanes release their per-forward
            # work before returning. Refill a freed slot under this same
            # reservation instead of waiting for the slowest peer. Shared
            # device streams still drain the complete fixed group together.
            rolling = (ultra_brain is None or device == "cpu") and (device == "cpu" or private_cuda)
            batch = requests[offset:] if rolling else requests[offset:offset + count]
            owner_reads = (None if basic_owner is None else
                prepare_basic_best_work_reads(brain, domain, flags, batch))
            if basic_owner is not None and owner_reads is None:
                lifetime.close()
                request = requests[offset]
                serial(request)
                if request.error is not None: raise request.error
                waves += 1
                offset += 1
                continue
            if owner_reads is not None:
                lifetime.callback(owner_reads.abort)
            try:
                # A Basic loan executes its actual recall/condition Source
                # on the original host. Do not create legacy paged views or
                # copy callbacks into workers; the broker proves that graph.
                recall = None if owner_reads is not None else PreparedConnectedRecallWave(decoder, policy, cancelled=cancelled)
            except (ValueError, NeuralStateResourcePause) as error:
                if vars(decoder).get("mini_memory") is None or any(getattr(error, field, None) is not None for field in
                        ("retirement_owner", "device_reservation_retirement_owner", "cleanup_error")):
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
            if recall is not None: lifetime.callback(recall.close)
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
                except (AttributeError, TypeError, ValueError, RuntimeError, OSError) as error:
                    # No branch forward has entered. Release this optional
                    # bid before using the original serial decoder once.
                    if any(getattr(error, field, None) is not None for field in
                            ("retirement_owner", "device_reservation_retirement_owner", "cleanup_error")):
                        raise
                    lifetime.close()
                    request = requests[offset]
                    request.run(cancelled)
                    if request.error is not None: raise request.error
                    waves += 1
                    offset += 1
                    continue
            native_cohort = None
            def standard_drain():
                standard_transfers.drain()
            if standard_transfers is not None:
                standard_transfers.validate()
                try: standard_drain()
                except BaseException:
                    standard_transfers.retirement_resources = lifetime.pop_all()
                    raise
            def execute(request, stopped, lane):
                projected = False
                if native_cohort is not None and standard_brain is None:
                    with native_cohort.worker(lane, stopped, standard_drain):
                        request.run(stopped, recall_wave=recall, drain_before_release=standard_drain)
                        if request.error is not None: raise request.error
                elif standard_brain is not None:
                    # The Standard lane's persistent source mode is already
                    # held by join(); each job still owns its actual working
                    # and recall resource scopes until device completion.
                    request.run(stopped, recall_wave=recall,
                        **({"drain_before_release": standard_drain} if standard_transfers.devices else {}))
                elif cuda:
                    owner = streams[lane] if streams else stream
                    with torch.cuda.device(target), torch.cuda.stream(owner):
                        if standard_transfers is not None and standard_transfers.pools:
                            def complete_cuda_and_retained():
                                failure = None
                                try: owner.synchronize()
                                except BaseException as error: failure = error
                                try: standard_drain()
                                except BaseException as error: failure = failure or error
                                if failure is not None: raise failure
                            request.run(stopped, recall_wave=recall, drain_before_release=complete_cuda_and_retained)
                        elif streams: request.run(stopped, recall_wave=recall, drain_before_release=owner.synchronize)
                        else: request.run(stopped, recall_wave=recall)
                elif branch_projection is not None:
                    entered = False
                    def once():
                        nonlocal entered
                        if entered:
                            raise RuntimeError("projected Best Work branch attempted to replay a forward")
                        entered = True
                        request.run(stopped, recall_wave=recall,
                            **({"drain_before_release": standard_drain}
                                if standard_transfers is not None and standard_transfers.pools else {}))
                        if request.error is not None: raise request.error
                    used = branch_projection.run(lane, request, stopped, once)
                    projected = used is True and entered
                    if not entered:
                        once()  # A device may decline before the original has entered.
                elif owner_reads is not None:
                    with owner_reads.worker(request, stopped):
                        request.run(stopped, recall_wave=recall,
                            **({"drain_before_release": standard_drain} if standard_transfers is not None and standard_transfers.devices else {}))
                else:
                    request.run(stopped, recall_wave=recall,
                        **({"drain_before_release": standard_drain} if standard_transfers is not None and standard_transfers.devices else {}))
                if request.error is not None: raise request.error
                return projected
            def join():
                nonlocal native_cohort
                tasks = tuple(lambda stopped, lane, request=request: execute(request, stopped, lane) for request in batch)
                if standard_brain is not None:
                    from .standard_best_work_cohort import standard_mode_cohort, standard_cohort_eligible, StandardCohortUnavailable
                    if not standard_cohort_eligible(standard_brain):
                        raise StandardCohortUnavailable("Standard native source owner changed before cohort entry")
                    native_cohort = standard_mode_cohort(count, policy)
                    # Keep each actual mode installed while its slot refills.
                    # No new mode entry/exit overlaps a sibling tensor op;
                    # the final barrier joins/drains all current and queued
                    # jobs before reverse TLS retirement.
                    cursor, cursor_lock = 0, Lock()
                    def lane_tasks(stopped, lane):
                        nonlocal cursor
                        with native_cohort.worker(lane, stopped, standard_drain):
                            while True:
                                with cursor_lock:
                                    if cursor == len(batch): break
                                    index, cursor = cursor, cursor + 1
                                if stopped(): raise InterruptedError("Standard source lane stopped before refill")
                                execute(batch[index], stopped, lane)
                        return False
                    return _join_forward_lanes((lane_tasks,) * count, width=count, cancelled=cancelled,
                        native_cohort=native_cohort)
                if ultra_brain is not None and device != "cpu":
                    from .ultra_best_work_cohort import OrderedUltraModeCohort
                    from .ultra_device_activity import ultra_cohort_owner_scope

                    with ultra_cohort_owner_scope(ultra_brain) as make_lane:
                        native_cohort = OrderedUltraModeCohort(count, make_lane)
                        return _join_forward_lanes(tasks, width=count, cancelled=cancelled, native_cohort=native_cohort)
                return _join_forward_lanes(tasks, width=count, cancelled=cancelled, stable_threads=pinned_rocm,
                    **({"owner_reads": owner_reads} if owner_reads is not None else {}))
            if gpu:
                drain = (standard_drain if standard_transfers is not None else torch.mps.synchronize if metal else
                    (lambda: _drain_private_cuda_streams(torch, target, streams)) if streams else stream.synchronize)
                try:
                    _values, observed = join()
                except BaseException as error:
                    if native_cohort is not None and (native_cohort.cleanup_error is not None or native_cohort.scopes):
                        # An uncertain drain/TLS exit still owns its readback
                        # buffers, recall and wave memory. Quarantine that
                        # exact resource stack with the native scope owner;
                        # unwinding must not release its live RCC charges.
                        native_cohort.retirement_resources = lifetime.pop_all()
                        raise  # The exact native drain/scope owner is retained; do not re-enter it.
                    try: drain()
                    except BaseException as completion_error:
                        if not callable(getattr(error, "add_note", None)): raise error from completion_error
                        error.add_note(f"{backend} wave completion also failed: {completion_error}")
                    raise
                # Python thread lifetimes ending do not retire asynchronous
                # device work. Drain it before closing branches, recall or RAM.
                try: drain()
                except BaseException:
                    if standard_transfers is not None:
                        standard_transfers.retirement_resources = lifetime.pop_all()
                    raise
                if cuda:
                    current = _cuda_home_read(policy, target)
                    if current is None or current[0] != cuda_home[0]:
                        raise RuntimeError(f"Best Work {backend} owner/grant changed during its joined wave")
            else:
                try:
                    _values, observed = join()
                    if standard_transfers is not None: standard_drain()
                except BaseException as error:
                    if native_cohort is not None and (native_cohort.cleanup_error is not None or native_cohort.scopes):
                        native_cohort.retirement_resources = lifetime.pop_all()
                    elif standard_transfers is not None:
                        # A failed final endpoint drain keeps the same
                        # admitted resources even after clean TLS retirement.
                        if getattr(error, "standard_transfer_retirement_owner", None) is standard_transfers:
                            standard_transfers.retirement_resources = lifetime.pop_all()
                    raise
            if owner_reads is not None:
                owner_reads.validate()
            if standard_transfers is not None: standard_transfers.validate()
            if recall is not None: recall.validate()
            if branch_projection is not None:
                submitted = sum(value is True for value in _values)
                projected_branches += submitted
                projected_waves += int(observed > 1 and submitted > 1)
            peak = max(peak, observed)
            waves += 1
            parallel_waves += int(observed > 1)
            offset += len(batch)
    stream_kind = "-private-stream" if private_cuda else "-owner-stream" if cuda else ""
    return {"concurrency": ("parallel-cpu-basic-decoder-waves-host-reads" if basic_owner is not None and parallel_waves else
            "parallel-regional-cuda-projection-waves" if projected_waves else
            f"parallel-{backend.lower()}{stream_kind}-decoder-waves" if parallel_waves else
            f"serial-resource-or-{backend.lower()}-fallback"),
        "peakConcurrentTasks": peak, "waves": waves, "parallelWaves": parallel_waves,
        "ownerSerializedActivity": True, "candidateHostEffects": 0, "speedupVerified": False,
        **({"projectedBranches": projected_branches, "projectedWaves": projected_waves} if branch_projection is not None else {})}
