"""Request-local pure-feature transport for original staged MPS forwards.

Cache bytes may be host-paged; neural operators, replayed typed trials and
their results stay on the original MPS device. No persistent GPU authority,
new allocator, changed arithmetic, Basic/connected route or ordinary control
capability is introduced here.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import threading
import types
import weakref

import torch

from . import exact_prefix_reuse as common
from . import prefix_feature_bank as base
# Load the definition-only helpers used by the existing placement check
# before taking the code/import witness. Discovering them for the first time
# inside require_device() would otherwise invalidate that very witness. These
# imports issue no device probe, allocator, SDK registration or RAM grant.
from . import graph_npu as _placement_graph_npu, optional_native_execution as _placement_native
from .standard_regional_tensor_read import _binding, standard_source_read_fence


_EVENT, _EVENT_CODES = base._MPS_EVENT, base._MPS_EVENT_CODES
_API_SYNC, _SYNC_CODE = base._MPS_SYNC, base._MPS_SYNC_CODE
_SYNC = base._MPS_EVENT_NATIVE["_mps_deviceSynchronize"]
_KNOWN_EVENT_PROTOCOLS = {("2.10.0", "449b1768410104d3ed79d3bcfe4ba1d65c7f22c0")}
_WORKERS = weakref.WeakKeyDictionary()
_WORKER_FIELDS = ("dispatch", "dispatch_control", "chat", "_chat", "resume_chat", "_snapshot_inline_generation",
    "_authorize_inline_imagination", "_get", "_owner_lease", "_decoder_control_owner", "reserve_chat_steering",
    "step_private_native_work", "retire_private_native_work", "stdio_memory_headroom", "reserve_stdio_memory", "__getattribute__")


def _placement_helpers_current():
    for module, name in ((_placement_native, "attach_native_compute_capability"),
                          (_placement_graph_npu, "discover_graph_npus")):
        if type(module) is not types.ModuleType:
            return False
        namespace = vars(module)
        module_name = namespace.get("__name__")
        function = namespace.get(name)
        if (type(module_name) is not str or sys.modules.get(module_name) is not module
                or common.canonical_pure_global(namespace, name, function) is not True
                or not common.canonical_pure_function(function)):
            return False
    return True


def _queue_callbacks_clear(known=None):
    if not common._callbacks_clear((_queue_callbacks_clear.__code__,), include_future_threads=True): return False
    codes, pending = {id(code): code for code in _EVENT_CODES.values() if type(code) is types.CodeType}, []
    namespace = vars(sys.modules[__name__])
    for value in namespace.values():
        if type(value) is types.FunctionType and value.__module__ == __name__: pending.append(value.__code__)
        elif isinstance(value, type) and value.__module__ == __name__:
            for member in vars(value).values():
                if isinstance(member, (staticmethod, classmethod)): member = member.__func__
                if type(member) is types.FunctionType: pending.append(member.__code__)
    if known is not None:
        functions, reporter, dispatch, reader, serve, _backend = known
        pending.extend((dispatch, reader, serve))
        for owner, fields in ((functions, ("serve", "driver_sample")), (reporter, ("_run", "sample_once", "close"))):
            for field in fields:
                function = common._instance_method(owner, field)
                for _reference, code, *_state in common._callable_state(function):
                    if code is not None: pending.append(code)
    frame = sys._getframe()
    for _ in range(96):
        if frame is None: break
        pending.append(frame.f_code); frame = frame.f_back
    if frame is not None: return False
    while pending:
        code = pending.pop()
        if type(code) is not types.CodeType or id(code) in codes: continue
        codes[id(code)] = code
        pending.extend(value for value in code.co_consts if type(value) is types.CodeType)
    return common._callbacks_clear(tuple(codes.values()), include_future_threads=True)


def register_worker_provenance(namespace):
    """Definition-only pins, no worker/model creation or execution grant."""
    caller = sys._getframe(1)
    path = Path(str(namespace.get("__file__", ""))).resolve()
    if (caller.f_globals is not namespace or path.stem != "worker"
            or path.parent != Path(__file__).resolve().parents[1]): return False
    worker, serve = namespace.get("Worker"), namespace.get("serve_worker_stdio")
    reporter_module = sys.modules.get("worker_device_reporting")
    if not isinstance(worker, type) or not isinstance(serve, types.FunctionType) or reporter_module is None:
        return False
    reporter = reporter_module.WorkerDeviceReporter
    from .best_work_controls import BestWorkControlFlags
    from .trusted_backend_extensions import _BackendRequestScope
    functions = type("_CanonicalWorkerQueueFunctions", (), {
        "serve": staticmethod(serve), "driver_sample": staticmethod(reporter_module._driver_samples)})
    common._register_canonical_pure(worker, fields=_WORKER_FIELDS)
    common._register_canonical_pure(BestWorkControlFlags, fields=("current", "computation_stopped", "__getattribute__"))
    common._register_canonical_pure(reporter, fields=("_run", "sample_once", "close"))
    common._register_canonical_pure(_BackendRequestScope, fields=("activate",))
    common._register_canonical_pure(functions, fields=("serve", "driver_sample"))
    codes = {value.co_name: value for value in serve.__code__.co_consts if type(value) is types.CodeType}
    if "dispatch" not in codes or "read_requests" not in codes: return False
    _WORKERS[worker] = functions, reporter, codes["dispatch"], codes["read_requests"], serve.__code__, _BackendRequestScope
    return True


def worker_queue_proof(brain):
    """Read-only SAME-process submitter inventory from real serial stdio.

    This is not a global SDK mutex or a caller/JSON-issued exclusive flag.
    Direct library callers, unknown threads, extensions and modified workers
    cannot attribute elapsed default-stream work to this pure prefix.
    """
    try: return _worker_queue_proof(brain)
    except (AttributeError, KeyError, TypeError, ValueError, RuntimeError): return None


def _worker_queue_proof(brain):
    # Unknown same-thread instrumentation can itself submit device work even
    # when the Python thread inventory is unchanged.
    if not _queue_callbacks_clear(): return None
    from .best_work_controls import BestWorkControlFlags
    flags = brain.__dict__.get("_native_search_private_flags")
    if (type(flags) is not BestWorkControlFlags or "worker_ref" in vars(BestWorkControlFlags)
            or any(not common.canonical_pure_type(BestWorkControlFlags, field)
                for field in ("current", "computation_stopped", "__getattribute__"))): return None
    reference = vars(flags).get("worker_ref")
    if type(reference) is not weakref.ReferenceType: return None
    worker = reference()
    known = None if worker is None else _WORKERS.get(type(worker))
    if known is None: return None
    if not _queue_callbacks_clear(known): return None
    functions, reporter_type, dispatch_code, reader_code, serve_code, backend_scope = known
    if not common.canonical_pure_type(type(worker), "__getattribute__"): return None
    if (type(vars(flags).get("sessions")) is not dict or type(vars(flags).get("active")) is not bool
            or type(vars(flags).get("key")) is not tuple
            or any(type(value) is not str for value in vars(flags)["key"])):
        return None
    if (worker.worker_role != "neural" or worker._mps_unaccountable_native_submitters is not False
            or type(worker.brains) is not dict or len(worker.brains) != 1
            or worker.brains.get(brain.brain_id) is not brain
            or worker._chat_steering is not flags.sessions or not flags.current()
            or worker._active_request not in (("chat", flags.request_id), ("resume_chat", flags.request_id))
            or any(field in vars(worker) or not common.canonical_pure_type(type(worker), field) for field in _WORKER_FIELDS)
            or not common.canonical_pure_type(functions, "serve")
            or not common.canonical_pure_type(backend_scope, "activate")):
        return None
    if (type(worker._inline_generations) is not dict or worker._inline_generations
            or getattr(worker, "_native_imagination_jobs", None)):
        return None
    dispatch = outer = None
    frame = sys._getframe(1)
    for _ in range(96):
        if frame.f_code is dispatch_code and frame.f_locals.get("worker") is worker:
            dispatch = frame
        if frame.f_code is serve_code and frame.f_locals.get("worker") is worker:
            outer = frame; break
        frame = frame.f_back
        if frame is None: break
    if dispatch is None or outer is None or dispatch.f_locals.get("control") is not False: return None
    request = dispatch.f_locals.get("request")
    if (not isinstance(request, dict) or request.get("method") != worker._active_request[0]
            or str(request.get("id", "")) != flags.request_id
            or not isinstance(request.get("params"), dict) or request["params"].get("brainId") != brain.brain_id):
        return None
    if type(worker.methods) is not dict: return None
    method = worker.methods.get(request["method"])
    if (getattr(method, "__self__", None) is not worker
            or getattr(method, "__func__", None) is not getattr(type(worker), request["method"], None)):
        return None
    reader = outer.f_locals.get("reader")
    if type(reader) is not threading.Thread or not reader.is_alive(): return None
    target = getattr(reader, "_target", None)
    if (type(target) is not types.FunctionType or target.__code__ is not reader_code
            or dict(zip(target.__code__.co_freevars, (cell.cell_contents for cell in target.__closure__ or ()))).get("worker") is not worker):
        return None
    allowed = {threading.current_thread(), reader}
    reporter = getattr(worker, "_device_reporter", None)
    if reporter is not None:
        if (type(reporter) is not reporter_type or reporter.sample_provider is not functions.driver_sample
                or not common.canonical_pure_type(functions, "driver_sample")
                or any(field in vars(reporter) or not common.canonical_pure_type(reporter_type, field)
                    for field in ("_run", "sample_once", "close"))):
            return None
        thread = reporter._thread
        target = getattr(thread, "_target", None)
        if (type(thread) is not threading.Thread or not thread.is_alive()
                or getattr(target, "__self__", None) is not reporter
                or getattr(target, "__func__", None) is not reporter_type._run): return None
        allowed.add(thread)
    # Inline CPU executors are deliberately not granted a timing exception.
    # A worker with any other live Python submitter retains ordinary work.
    actual = set(threading.enumerate())
    if actual != allowed: return None
    return (os.getpid(), id(worker), threading.get_ident(), id(dispatch), id(outer), id(request),
        flags.request_id, tuple(sorted(id(thread) for thread in actual)))


def _timing_law():
    protocol = (str(torch.__version__).split("+", 1)[0], getattr(torch.version, "git_version", None))
    return (protocol in _KNOWN_EVENT_PROTOCOLS and _EVENT is not None and _SYNC is not None and torch.backends.mps.is_available()
        and getattr(torch.mps, "Event", None) is _EVENT
        and torch.mps.synchronize is _API_SYNC and getattr(_API_SYNC, "__code__", None) is _SYNC_CODE
        and all(callable(value) and getattr(torch._C, name, None) is value for name, value in base._MPS_EVENT_NATIVE.items())
        and all(getattr(getattr(_EVENT, name, None), "__code__", None) is code for name, code in _EVENT_CODES.items()))


def completed_clock():
    if not _timing_law(): raise ValueError("MPS prefix completion law changed")
    _SYNC()
    return common._clock_ns()


class _Markers:
    """Only nonempty actual GPU intervals; never record an empty pair."""
    def __init__(self, policy, *, owner_check=None):
        self.lease = policy.reserve_ram(8192, "MPS exact prefix completion markers")
        self.owner_check = owner_check
        self.start = self.end = None
        self.completed, self.active, self.retiring = False, False, False
        try:
            self.lease.mark_allocated(8192)
        except BaseException as operation:
            try: self.close()
            except BaseException as cleanup:
                cleanup.retirement_owner = self
                cleanup.operation_error = operation
                raise cleanup from operation
            raise
    def begin(self):
        if self.active or self.retiring or self.lease is None: raise ValueError("MPS pure timing cannot be reentered or reopened")
        self.started = common._clock_ns()
        if not _timing_law() or self.owner_check is not None and not self.owner_check(): return False
        # Fresh acquired pairs reset native completion timestamps. Reusing a
        # start event can expose its previous notification timestamp.
        self.start = self.end = None
        self.start, self.end = _EVENT(enable_timing=True), _EVENT(enable_timing=True)
        self.start.record()
        self.completed, self.active = False, True
        self.invalid = False
        return True
    def finish(self):
        if not self.active: raise ValueError("MPS empty interval has no recorded timing authority")
        if not _timing_law():
            self.active, self.invalid = False, True
            _SYNC()
            return 0, max(0, common._clock_ns() - self.started)
        self.end.record()
        # Torch's native elapsedTime already COMMIT_AND_WAITs and consumes its
        # CPU completion notification. Calling end.synchronize first can
        # consume that same notification twice and deadlock (Torch2.10).
        gpu = float(self.start.elapsed_time(self.end)) * 1_000_000
        host = common._clock_ns() - self.started
        checked = common._clock_ns()
        current = self.owner_check is None or self.owner_check()
        ownership_ns = max(0, common._clock_ns() - checked)
        self.completed, self.active = True, False
        if not current or host < 0 or not math.isfinite(gpu) or gpu <= 0:
            self.invalid = True
            return 0, max(0, host) + ownership_ns
        compute = min(host, int(gpu))
        return compute, max(0, host - compute) + ownership_ns
    def close(self):
        self.retiring = True
        self.owner_check = None  # Cleanup retains no brain/input/cue callback graph.
        _SYNC()
        for event in (self.start, self.end):
            if event is not None and (type(event) is not _EVENT
                    or getattr(_EVENT.__del__, "__code__", None) is not _EVENT_CODES["__del__"]
                    or getattr(torch._C, "_mps_releaseEvent", None) is not base._MPS_EVENT_NATIVE["_mps_releaseEvent"]):
                raise ValueError("MPS marker retains an unproven native event retirement protocol")
        self.start = self.end = None
        if self.lease is not None:
            self.lease.release()
            self.lease = None  # Only the acknowledged release retires custody.


class MpsFeatureEntry(base.FeatureEntry):
    def close(self):
        _SYNC()
        try: return super().close()
        finally: _SYNC()


class MpsFeatureAttempt(base.FeatureAttempt):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.markers = None
        self._initial_interval, self._empty_started = True, None
        if not self.reused:
            from .offload import NeuralStateResourcePause
            started = self.clock()
            try: self.markers = _Markers(self.ops.policy, owner_check=self.ops.queue_current)
            except InterruptedError as error:
                owner = getattr(error, "retirement_owner", None)
                if type(owner) is _Markers:
                    self.scope.brain.__dict__.setdefault("_exact_prefix_retirements", []).append(owner)
                raise
            except (MemoryError, NeuralStateResourcePause, ValueError, OSError) as error:
                owner = getattr(error, "retirement_owner", None)
                if type(owner) is _Markers:
                    self.scope.brain.__dict__.setdefault("_exact_prefix_retirements", []).append(owner)
                self.disabled = True
            self.capture_ns += max(0, self.clock() - started)
    def pure_begin(self):
        if not self.disabled and not self.reused and self.markers is not None:
            if self._initial_interval and self.ops.cue is None:
                self._initial_interval = False
                self._empty_started = common._clock_ns()
                return  # No records/queries for the known empty cue setup.
            self._initial_interval = False
            if not self.markers.begin():
                self.disabled = True
                self.scope.decline(self.key, "declined-unproven-MPS-queue-owner")
                return
            self._started = True
    def pure_end(self):
        if self._empty_started is not None:
            self.capture_ns += max(0, common._clock_ns() - self._empty_started)
            self._empty_started = None
            return
        if self._started is not None:
            self._started = None
            compute, overhead = self.markers.finish()
            self.compute_ns += compute; self.capture_ns += overhead
            if self.markers.invalid:
                self.disabled = True
                self.scope.decline(self.key, "declined-changed-MPS-timing-owner", setup_ns=self.capture_ns)
    def checkpoint(self, *args):
        # Intermediate/signed GPU checkpoints are separate coverage. This
        # first bank is one request-local complete compatible prefix only.
        return None
    def finish(self, *args):
        if self.markers is not None:
            started = self.clock()
            try: self.markers.close()
            except InterruptedError:
                self.scope.brain.__dict__.setdefault("_exact_prefix_retirements", []).append(self.markers)
                self.markers = None
                raise
            except (OSError, ValueError):
                self.scope.brain.__dict__.setdefault("_exact_prefix_retirements", []).append(self.markers)
                self.markers = None
                self.retire_capture()
                return
            self.markers = None
            self.capture_ns += max(0, self.clock() - started)
        return super().finish(*args)
    def close(self):
        try: super().close()
        finally:
            if self.markers is not None:
                marker, self.markers = self.markers, None
                try: marker.close()
                except InterruptedError:
                    self.scope.brain.__dict__.setdefault("_exact_prefix_retirements", []).append(marker)
                    raise
                except Exception: self.scope.brain.__dict__.setdefault("_exact_prefix_retirements", []).append(marker)


class MpsFeatureBank(base.FeatureBank):
    def __init__(self, ops, tokens):
        super().__init__(ops.pager, ops.policy, tokens, ops.source[1])
        self.ops = ops
    def append(self, position, hidden, context, feedback):
        copied, owners = [], []
        try:
            # Freeze the COMPLETE current GPU source set before the first
            # reserve/copy callback, including the other original cue/input.
            with self.ops.sources((hidden, context, feedback)):
                for value in (hidden, context, feedback):
                    if value is None: copied.append(None)
                    else:
                        cpu, owner = self.ops.copy_tensor(value)
                        copied.append(cpu); owners.append(owner)
                super().append(position, *copied)
        finally:
            copied.clear()
            while owners:
                owner = owners[-1]
                if owner is not None: owner.release()
                owners.pop()
    def proof(self, *, ops=None):
        current = self.ops if ops is None else ops
        ids = tuple(dict.fromkeys(identifier for _position, _count, values in self.rows
            for value, _digest in values if value is not None for identifier in value.pages))
        return current.page_proof(ids)
    def materialize(self, *, ops=None):
        if type(ops) is not MpsPrefixOps: raise ValueError("MPS feature restore needs its current original forward")
        result = _DeviceFeatures([], [])
        cpu = super().materialize()
        try:
            # Every returned upload has its reserved holder slot before any
            # later Python container work can fail or another upload can Stop.
            result.owners = [None] * sum(value is not None for _position, _count, values in cpu.rows for value in values)
            slot = 0
            for position, count, values in cpu.rows:
                restored = []
                for value in values:
                    if value is None: restored.append(None)
                    else:
                        device, owner = ops.to_device(value)
                        result.owners[slot] = owner
                        slot += 1
                        restored.append(device)
                result.rows.append((position, count, tuple(restored)))
        except BaseException as error:
            result.discard(cpu, error)
            raise
        try:
            cpu.close()
        except BaseException as error:
            # A partially retired CPU result cannot publish its GPU sibling.
            # Its original native lease is already retryable; try the sibling
            # without immediately repeating the refused CPU release.
            result.discard(cpu, error, cpu_already_attempted=True)
            raise
        return result
    def close(self):
        try: return super().close()
        finally: self.ops = None


class _DeviceFeatures(base.MaterializedFeatures):
    def __init__(self, rows, owners):
        super().__init__(rows, None); self.owners = owners
    def close(self):
        _SYNC()
        self.rows.clear()
        while self.owners:
            owner = self.owners[-1]
            if owner is not None: owner.release()
            self.owners.pop()
        _SYNC()

    def discard(self, cpu, error, *, cpu_already_attempted=False):
        try: previous = getattr(error, "activity_retirement_owner", None)
        except BaseException: previous = None
        base.retire_activity_siblings((None if cpu_already_attempted else cpu, self),
            operation_error=error, deferred_owner=cpu if cpu_already_attempted else None)
        try:
            pending = getattr(error, "activity_retirement_owner", None)
            scope = common._REQUEST.get()
            if pending is not None and pending is not previous and scope is not None:
                scope.brain.__dict__.setdefault("_exact_prefix_retirements", []).append(pending)
        except BaseException: pass  # The original error still carries the retry owner.


class MpsPrefixOps(base.FeatureOps):
    allow_persistent = False
    entry_type, attempt_type = MpsFeatureEntry, MpsFeatureAttempt
    clock = staticmethod(completed_clock)
    def __init__(self, *args, runtime=None, resources=None, allocator=None, **kwargs):
        self.runtime, self.resources, self.allocator = runtime, resources, allocator
        super().__init__(*args, **kwargs)
        self.queue = worker_queue_proof(self.brain)
        if self.queue is None: raise ValueError("MPS prefix timing has no original serial Worker authority")
        self.placement = self.placement_law()
    def make_bank(self, tokens): return MpsFeatureBank(self, tokens)
    def modes(self):
        if self.mode == "standard": return common._modes_clear()
        from .ultra_device_activity import UltraDeviceActivity, _Factories, current_device_activity
        from torch.utils._python_dispatch import _get_current_dispatch_mode_stack
        from torch.overrides import _get_current_function_mode_stack
        current = current_device_activity()
        dispatch, functions = _get_current_dispatch_mode_stack(), _get_current_function_mode_stack()
        return (type(current) is UltraDeviceActivity and current.allocator is self.allocator
            and current.thread == threading.get_ident() and current._phase is None
            and len(dispatch) == 1 and dispatch[0] is current and len(functions) == 1
            and type(functions[0]) is _Factories and functions[0].activity is current
            and common.canonical_pure_type(UltraDeviceActivity, "__torch_dispatch__")
            and common.canonical_pure_type(_Factories, "__torch_function__")
            and not torch._C._are_functorch_transforms_active())
    def code(self):
        original = common._code(self.decoder, device_modes=self.modes)
        if original is None: return None
        queue = worker_queue_proof(self.brain)
        return None if original is None or queue is None else (original, queue)
    def queue_current(self): return worker_queue_proof(self.brain) == self.queue
    def placement_law(self):
        manager = getattr(self.policy, "device_resources", None)
        if manager is None or manager.policy is not self.policy or not _placement_helpers_current():
            raise ValueError("MPS prefix lost its RCC device authority or original placement helpers")
        self.policy.require_device(self.window.device, 0, "MPS exact prefix current placement")
        return (id(manager), json.dumps(manager.settings, sort_keys=True, separators=(",", ":")),
            str(getattr(self.brain, "device", "cpu")), str(self.pager.compute_device), id(self.runtime), id(self.allocator))
    def unchanged(self):
        return (super().unchanged() and self.placement_law() == self.placement and _timing_law()
            and (self.mode != "standard" or self.standard_reader_current())
            and (self.mode != "ultra" or self.ultra_resources_current()) and self.queue_current())
    def ultra_resources_current(self):
        from .ultra_temporal import ResourceHooks
        from .ultra_host_resources import UltraHostResources
        resolver = getattr(self.resources, "device_allocator", None)
        host = getattr(resolver, "__self__", None)
        return (type(self.resources) is ResourceHooks and type(host) is UltraHostResources
            and host.policy is self.policy and self.resources.release is None
            and getattr(self.resources.reserve, "__self__", None) is host
            and getattr(self.resources.reserve, "__func__", None) is UltraHostResources.reserve_ram
            and getattr(resolver, "__func__", None) is UltraHostResources.device_allocator
            and common.canonical_pure_type(ResourceHooks, "acquire")
            and common.canonical_pure_type(UltraHostResources, "reserve_ram")
            and common.canonical_pure_type(UltraHostResources, "device_allocator")
            and self.resources.device_allocator() is self.allocator)
    def standard_reader_current(self):
        from .standard_regional import StandardRegionalRevisiting
        from .standard_regional_tensor_read import StandardRegionalTensorReader
        return (self.runtime._source_reader is self.reader and not self.runtime._closed
            and type(self.reader) is StandardRegionalTensorReader and self.reader.buffer is not None
            and "digest" not in vars(self.reader) and self.reader.references > 0
            and getattr(self.reader.admit_device, "__self__", None) is self.runtime
            and getattr(self.reader.admit_device, "__func__", None) is StandardRegionalRevisiting._admit_device
            and common.canonical_pure_type(StandardRegionalTensorReader, "digest")
            and common.canonical_pure_type(StandardRegionalRevisiting, "_admit_device"))
    @contextmanager
    def sources(self, values):
        all_values = tuple(dict((id(value), value) for value in (self.window, self.cue, *values)
            if type(value) is torch.Tensor).values())
        if len(all_values) > 4096: raise ValueError("MPS prefix source family exceeds its optional envelope")
        with ExitStack() as held:
            held.enter_context(standard_source_read_fence(all_values))
            if self.mode == "ultra":
                from .ultra_device_tensor_state import freeze_device_tensors
                held.enter_context(freeze_device_tensors(self.resources, tuple(value for value in all_values if value.device.type == "mps")))
            yield
    def digest(self, value):
        if value.device.type == "cpu":
            raw = base._digest(value)
            if self.mode != "standard": return raw
            digest = hashlib.sha256(str((tuple(value.shape), str(value.dtype))).encode())
            flat = value.detach().reshape(-1).contiguous().view(torch.uint8)
            for offset in range(0, flat.numel(), 8192): digest.update(flat[offset:offset + 8192].numpy().tobytes())
            return digest.hexdigest()
        if value.device.type != "mps": raise ValueError("MPS prefix cannot change its arithmetic device")
        if self.mode == "standard": return self.reader.digest(value)
        from .ultra_device_tensor_state import UltraDeviceTensorFamily
        with UltraDeviceTensorFamily(self.resources, ((('prefix', 'value'), value),), chunk_bytes=8192) as family:
            with family.validation_window(): return family.digest(value)
    @common.optional_prefix_work
    def copy_tensor(self, value):
        if value.device.type == "cpu": return common.NativePrefixOps.copy_tensor(self, value)
        size = value.numel() * value.element_size()
        if size * 2 + 32768 > common._METADATA_LIMIT or not value.is_contiguous(): raise ValueError("MPS optional copy exceeds bounded source geometry")
        owner = common._StorageLease(None)
        try:
            with self.sources((value,)):
                lease = self.policy.reserve_ram(size * 2 + 32768, "MPS pure prefix host-byte snapshot")
                owner.promise.lease = lease
                copied = value.detach().to(device="cpu", copy=True).contiguous()
                owner.promise.bind(copied)
                if self.digest(value) != self.digest(copied): raise ValueError("MPS snapshot differs from its original exact bytes")
                lease.mark_allocated(size)
                return copied, owner
        except BaseException as error:
            owner.retire_after_failure(error)
            raise
    @common.optional_prefix_work
    def to_device(self, value):
        if value.device.type != "cpu" or not value.is_contiguous(): raise ValueError("MPS restore needs its exact pure host snapshot")
        size = value.numel() * value.element_size()
        if size * 2 + 32768 > common._METADATA_LIMIT: raise ValueError("MPS pure restore exceeds its optional copy envelope")
        owner = None
        try:
            with self.sources((value,)):
                if self.mode == "ultra":
                    result = self.allocator.from_cpu(value, device="mps", purpose="MPS exact prefix restored feature")
                    # The actual allocator's StorageImpl lease owns all views.
                else:
                    self.policy.require_device(self.window.device, size, "MPS exact prefix restored feature")
                    owner = common._StorageLease(None)
                    lease = self.policy.reserve_ram(size, "MPS pure prefix retained unified storage")
                    owner.promise.lease = lease
                    result = value.to(device=self.window.device, copy=True)
                    owner.promise.bind(result)
                    lease.mark_allocated(size)
                with self.sources((result,)):
                    if self.digest(result) != self.digest(value): raise ValueError("MPS restored feature differs from its exact source bytes")
                return result, owner
        except BaseException as error:
            # Both source fences can refuse on exit after the candidate copy
            # was produced. Retire that partial transfer before returning.
            if owner is not None: owner.retire_after_failure(error)
            raise
    def equal_values(self, left, right):
        if left.shape != right.shape or left.dtype != right.dtype: return False
        with self.sources((left, right)): return self.digest(left) == self.digest(right)
    equal_tokens = equal_values
    @common.optional_prefix_work
    def fork(self, cache, *, restore=False):
        from .cached_activity_snapshot import fork_decoder_cache
        from .model import _DecoderInferenceCache, _WorkspaceInferenceChunk, _AttentionInferenceCache
        from .working_attention_paging import PagedTensorSequence, SavedActivityTensor
        if type(cache) is not _DecoderInferenceCache: raise ValueError("MPS prefix has a foreign cache")
        with self.sources((cache.hidden_sum, cache.memory_hidden, cache.neural_state)):
            return fork_decoder_cache(cache, activity=lambda value: value.fork() if type(value) in
                (PagedTensorSequence, SavedActivityTensor) else None, tensor=self.to_device if restore else self.copy_tensor,
                workspace=_WorkspaceInferenceChunk, attention=_AttentionInferenceCache, decoder=_DecoderInferenceCache,
                reserve_metadata=lambda size: self.policy.reserve_ram(size, "MPS pure prefix COW metadata"))
    @common.optional_prefix_work
    def page_proof(self, identifiers):
        try: values = tuple(self.pager._pages[identifier].tensor for identifier in identifiers)
        except KeyError as error: raise ValueError("MPS optional proof lost an immutable page") from error
        with self.sources(tuple(value for value in values if value is not None)), \
                self.policy.reserve_ram(32768 + len(identifiers) * 512, "MPS pure prefix immutable page proof"):
            result = []
            for identifier, original in zip(identifiers, values):
                page = self.pager._pages[identifier]
                if original is None or original.device.type == "cpu":
                    result.extend(self.pager.content_signatures((identifier,), chunk_bytes=8192))
                else:
                    digest = "mps-exact:" + self.digest(original)
                    if self.pager._pages.get(identifier) is not page or page.tensor is not original:
                        raise ValueError("MPS proof page changed across source admission")
                    result.append((identifier, page.shape, str(page.dtype), page.size, digest))
            return tuple(result)
    def proof(self, cache): return self.page_proof(self.pages(cache))


def resolve_mps_prefix(scope, request, decoder, window, cue, signature, mode):
    """Only a genuine current staged unmerged MPS lane may obtain these ops."""
    from .generation_forward import NativeForwardRequest
    from .model import OmniDecoder
    from .residual_loop import current_layer_loop_policy
    from .expert_activation import _ADDITIONAL_EXPERT_SAMPLING
    if (type(request) is not NativeForwardRequest or type(decoder) is not OmniDecoder or mode not in {"standard", "ultra"}
            or not _timing_law() or not _placement_helpers_current()
            or torch.is_grad_enabled() or decoder.training or window.device.type != "mps"
            or window.dtype != torch.long or window.ndim != 2 or window.shape[1] < 1
            or str(getattr(scope.brain, "device", "cpu")) not in {"mps", "mps:0"}
            or current_layer_loop_policy() is not None or _ADDITIONAL_EXPERT_SAMPLING.get() is not None
            or getattr(getattr(scope.brain, "_regional_execution", None), "active", False)):
        return None
    if worker_queue_proof(scope.brain) is None: return None
    pager = decoder._working_pager()
    from .working_attention_paging import WorkingAttentionPager
    if type(pager) is not WorkingAttentionPager or pager.resource_policy is not scope.policy: return None
    runtime = resources = allocator = None
    if mode == "standard":
        from .standard_regional import StandardRegionalRevisiting
        from .standard_regional_tensor_read import StandardRegionalTensorReader, _ReadOnly
        runtime = decoder._modules.get("standard_regional")
        reader = None if runtime is None else runtime._source_reader
        if (type(runtime) is not StandardRegionalRevisiting or runtime.working_pager is not pager
                or type(reader) is not StandardRegionalTensorReader or "digest" in vars(reader)
                or not common.canonical_pure_type(StandardRegionalTensorReader, "digest")
                or not common.canonical_pure_type(_ReadOnly, "__torch_dispatch__")
                or getattr(reader.admit_device, "__self__", None) is not runtime
                or getattr(reader.admit_device, "__func__", None) is not StandardRegionalRevisiting._admit_device
                or not common.canonical_pure_type(StandardRegionalRevisiting, "_admit_device")):
            return None
    else:
        from .ultra_device_activity import require_device_activity
        from .ultra_host_resources import UltraHostResources
        from .ultra_temporal import ResourceHooks
        region = getattr(decoder, "_ultra_cortical_region", None)
        resources = getattr(region, "resources", None)
        resolver = getattr(resources, "device_allocator", None)
        host = getattr(resolver, "__self__", None)
        if (type(resources) is not ResourceHooks or type(host) is not UltraHostResources
                or getattr(resolver, "__func__", None) is not UltraHostResources.device_allocator
                or host.policy is not scope.policy or resources.release is not None
                or getattr(resources.reserve, "__self__", None) is not host
                or getattr(resources.reserve, "__func__", None) is not UltraHostResources.reserve_ram
                or not common.canonical_pure_type(ResourceHooks, "acquire")
                or not common.canonical_pure_type(UltraHostResources, "reserve_ram")
                or not common.canonical_pure_type(UltraHostResources, "device_allocator")):
            return None
        allocator = require_device_activity(resources).allocator
        if allocator.policy is not scope.policy or str(allocator.native_target(window.device)) != "mps": return None
    from .offload import NeuralStateResourcePause
    try:
        descriptor, controls = base._descriptor(decoder, window, cue, mode), base._prefix_controls(decoder)
        if descriptor is None or controls is None: return None
        # Resolve the mode law before admitting any optional snapshot bytes.
        provisional = object.__new__(MpsPrefixOps)
        provisional.mode, provisional.allocator, provisional.decoder, provisional.brain = mode, allocator, decoder, scope.brain
        code = provisional.code()
        if code is None: return None
        source = (signature, decoder._prefill_block_tokens(window.shape[0]), code, common._execution(),
            id(pager), id(scope.policy), tuple(window.shape), str(window.dtype), str(window.device), mode,
            (descriptor, controls), id(scope.brain.__dict__.get("fresh_attention_boundary")))
        if common._size(source) > common._METADATA_LIMIT: return None
        ops = MpsPrefixOps(decoder, window, cue, source, pager, scope.policy, brain=scope.brain, mode=mode,
            runtime=runtime, resources=resources, allocator=allocator)
        ops.reader = None if runtime is None else runtime._source_reader
        ops.request = request
        return scope, ops
    except InterruptedError: raise
    except (MemoryError, NeuralStateResourcePause, ValueError): return None
