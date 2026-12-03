"""Closed, explicit Ultra qualified-device activity allocation boundary.

Only metadata is mirrored on Meta. The REAL aten operation still runs on
the selected device after exact fresh output storage admission. Views/in-place results retain
their original StorageImpl leases. Unknown/data-dependent allocation geometry
pauses before execution; this is not a CPU neural-arithmetic fallback, a
generic Python allocation sandbox, or proof for a complete brain host.

The host must enter this boundary around BOTH forward and backward and must
propagate a fresh boundary into each actual role-worker thread. Nothing is
installed process-wide and ordinary tiers never enter it.
"""
from __future__ import annotations

from array import array
from contextlib import contextmanager
from contextvars import ContextVar
import math
import sys
import threading

import torch
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode

from .ultra_device_resources import UltraDeviceResources, _RefusedDeviceOutputs
from .ultra_temporal import UltraTemporalPause
from .ultra_activity_lifecycle import (ModeLease, AutogradLease, LOCK as _MODE_LOCK,
    UltraActivityCleanupError, require_clean as _require_clean_modes, retain as _retain_modes,
    retired as _retired_modes)


_ACTIVE = ContextVar("omni_ultra_owned_device_activity", default=None)
_MAX_LEAVES = 4096
_MAX_HOST_VALUES = 65536
_MAX_READBACK_BYTES = 65536


class UltraCohortUnavailable(RuntimeError):
    """A private cohort declined before executing the forbidden callback."""


def _walk(value, *, depth=0, counter=None):
    counter = [0] if counter is None else counter
    if depth > 32: raise UltraTemporalPause("Ultra activity metadata nesting exceeds its admitted closure")
    if type(value) in (tuple, list):
        if len(value) > _MAX_LEAVES: raise UltraTemporalPause("Ultra activity argument list requires explicit partitioning")
        for item in value: yield from _walk(item, depth=depth + 1, counter=counter)
    elif type(value) is dict:
        if len(value) > _MAX_LEAVES: raise UltraTemporalPause("Ultra activity keyword metadata requires explicit partitioning")
        for item in value.values(): yield from _walk(item, depth=depth + 1, counter=counter)
    else:
        counter[0] += 1
        if counter[0] > _MAX_LEAVES: raise UltraTemporalPause("Ultra activity arguments exceed their bounded metadata window")
        yield value


def _map(value, convert):
    if type(value) is tuple: return tuple(_map(item, convert) for item in value)
    if type(value) is list: return [_map(item, convert) for item in value]
    if type(value) is dict: return {key: _map(item, convert) for key, item in value.items()}
    return convert(value)


def _device(value):
    try: return torch.device(value)
    except (TypeError, ValueError, RuntimeError): return None


def _gpu_call(args, kwargs):
    requested = _device(kwargs.get("device"))
    tensors = tuple(item for item in _walk((args, kwargs)) if isinstance(item, torch.Tensor))
    devices = {str(item.device) for item in tensors if item.device.type not in ("cpu", "meta")}
    if requested is not None and requested.type not in ("cpu", "meta"): devices.add(str(requested))
    return tensors, devices, requested


class _Factories(TorchFunctionMode):
    """torch.tensor can allocate before Dispatch; close that exact factory."""
    def __init__(self, activity): self.activity = activity

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        tensors, devices, requested = _gpu_call(args, kwargs)
        activity = self.activity
        if func in (torch.tensor, torch.as_tensor) and requested is not None and requested.type != "cpu":
            if activity._phase is not None and not activity.allocator.in_owned_factory():
                raise RuntimeError("cannot reenter Ultra device activity from an allocation/resource callback")
            activity.target(requested)
            if activity.allocator.in_owned_factory(): return func(*args, **kwargs)
            if len(args) != 1 or set(kwargs) - {"device", "dtype", "requires_grad"}:
                raise UltraTemporalPause("Ultra device source factory requires its closed bounded upload arguments")
            if tensors:
                # Explicit Tensor copies use the already-owned aten path, not
                # a hidden torch.tensor/device constructor allocation.
                if len(tensors) != 1 or type(args[0]) is not torch.Tensor:
                    raise UltraTemporalPause("Ultra device source upload requires an explicit bounded source")
                source = args[0]
                if source.device.type not in ("cpu", "meta"):
                    activity.target(source.device)
                    result = source.detach().to(device=requested, dtype=kwargs.get("dtype", source.dtype), copy=func is torch.tensor)
                    return result.requires_grad_(bool(kwargs.get("requires_grad", False)))
            count = 0
            def count_values(value, depth=0):
                nonlocal count
                if depth > 32: raise UltraTemporalPause("Ultra source factory nesting exceeds its bounded upload window")
                if type(value) in (list, tuple, array):
                    if len(value) > _MAX_HOST_VALUES: raise UltraTemporalPause("Ultra source factory requires chunked uploads")
                    for item in value: count_values(item, depth + 1)
                elif type(value) in (bool, int, float):
                    count += 1
                elif type(value) is torch.Tensor and value.device.type == "cpu":
                    count += value.numel()
                else: raise UltraTemporalPause("Ultra source factory cannot invoke arbitrary source conversion code")
                if count > _MAX_HOST_VALUES: raise UltraTemporalPause("Ultra source factory requires chunked uploads")
            count_values(args[0])
            if requested.type == "mps" and kwargs.get("dtype") == torch.float64: raise UltraTemporalPause("MPS does not support float64 activity")
            with activity._operation("source-upload"), activity._reactivate():
                lease = activity.allocator.policy.reserve_ram(8192 + count * 24, "Ultra bounded CPU source upload metadata")
                try:
                    source = torch.tensor(args[0], dtype=kwargs.get("dtype"), device="cpu")
                    result = activity.allocator.from_cpu(source.detach().contiguous(), device=requested, purpose="Ultra closed source activity upload")
                    return result.requires_grad_(bool(kwargs.get("requires_grad", False)))
                finally: lease.release()
        return func(*args, **kwargs)


class UltraDeviceActivity(TorchDispatchMode):
    """One explicit thread's actual qualified operations under one native owner."""
    def __init__(self, allocator, *, purpose="Ultra native device activity"):
        super().__init__()
        if type(allocator) is not UltraDeviceResources: raise TypeError("Ultra activity requires its exact main-granted device allocator")
        if type(purpose) is not str or not purpose or len(purpose) > 200: raise ValueError("Ultra activity needs a bounded purpose")
        self.allocator, self.purpose = allocator, purpose
        self.thread, self._phase, self._token, self._factories = None, None, None, None
        self._autograd_threading = None
        self._mode_leases, self._prior, self._callback_token = [], None, None
        self._cohort = False

    def for_thread(self):
        result = type(self)(self.allocator, purpose=self.purpose)
        result._cohort = self._cohort
        return result

    def target(self, device=None):
        try:
            return self.allocator.native_target(device)
        except (ValueError, NotImplementedError, RuntimeError) as error:
            raise UltraTemporalPause("Ultra activity has no qualified requested accelerator backend") from error

    def __enter__(self):
        with _MODE_LOCK:
            _require_clean_modes()
            prior = _ACTIVE.get()
            if self.thread is not None or prior is not None and (prior.allocator is not self.allocator or prior.thread == threading.get_ident()):
                raise RuntimeError("Ultra device activity scopes must not alias/reenter across threads")
            self.thread, self._prior = threading.get_ident(), prior
            try:
                self._token = _ACTIVE.set(self)
                # Journal objects are delivered to this owner BEFORE their
                # stock constructors/entries may change TLS or mode flags.
                self._autograd_threading = AutogradLease()
                self._factories = _Factories(self)
                self._install_modes()
                return self
            except BaseException as operation:
                self._retire_lifecycle(operation)
                raise

    def _install_modes(self):
        self._autograd_threading.enter()
        factory = ModeLease(self._factories, function=True)
        self._mode_leases.append(factory)
        factory.enter()
        dispatch = ModeLease(self)
        self._mode_leases.append(dispatch)
        dispatch.enter()

    def _pop_modes(self, boundary=0):
        with _MODE_LOCK:
            while len(self._mode_leases) > boundary:
                self._mode_leases[-1].close()
                self._mode_leases.pop()
            if not boundary and self._autograd_threading is not None:
                self._autograd_threading.close()

    def _cleanup_failure(self, cleanup, operation=None):
        failure = _retain_modes(self, cleanup, operation)
        if isinstance(operation, (InterruptedError, KeyboardInterrupt)):
            operation.cleanup_error = cleanup
            operation.retirement_owner = self
            raise operation from failure
        raise failure from cleanup

    def _retire_lifecycle(self, operation=None):
        with _MODE_LOCK:
            if self.thread is None: return
            if self.thread != threading.get_ident():
                self._cleanup_failure(RuntimeError("Ultra mode cleanup must run on its original TLS owner"), operation)
            try:
                self._pop_modes()
                current = _ACTIVE.get()
                if current is self or self._phase == "external-callback" and current is None:
                    if self._token is not None: _ACTIVE.reset(self._token)
                    else: _ACTIVE.set(self._prior)
                elif current is not self._prior:
                    raise RuntimeError("Ultra mode cleanup cannot replace a foreign activity context")
                self.thread, self._token, self._prior = None, None, None
                self._factories, self._autograd_threading = None, None
                self._callback_token, self._phase = None, None
                _retired_modes(self)
            except BaseException as cleanup:
                self._cleanup_failure(cleanup, operation)

    def retry_cleanup(self):
        """Retry only proven-own stock transitions on their original thread."""
        self._retire_lifecycle()

    def quarantine(self, error):
        """A failed drain keeps this exact lane's native/TLS cleanup owner."""
        if self.thread != threading.get_ident():
            raise RuntimeError("Ultra cohort quarantine requires its original live TLS lane")
        raise _retain_modes(self, error)

    def __exit__(self, kind, error, traceback):
        self._retire_lifecycle(error)
        return False

    @contextmanager
    def _operation(self, phase):
        if self.thread != threading.get_ident() or self._phase is not None:
            raise RuntimeError("cannot recursively enter an Ultra device activity operation")
        self._phase = phase
        try: yield
        finally: self._phase = None

    @contextmanager
    def _reactivate(self):
        # Dispatch/Function handlers are popped by Torch while executing their
        # bodies. Reinstall during resource callbacks so reentry is refused
        # BEFORE a callback can materialize an unowned accelerator allocation.
        boundary, operation = len(self._mode_leases), None
        try:
            with _MODE_LOCK:
                factory = ModeLease(_Factories(self), function=True)
                self._mode_leases.append(factory); factory.enter()
                dispatch = ModeLease(self)
                self._mode_leases.append(dispatch); dispatch.enter()
            yield
        except BaseException as error:
            operation = error
            raise
        finally:
            try: self._pop_modes(boundary)
            except BaseException as cleanup:
                # Torch has temporarily popped the outer handler. Never try
                # to retire that outer TLS frame until its dispatcher restores
                # it and the actual enclosing activity exits.
                self._cleanup_failure(cleanup, operation)

    @contextmanager
    def external_callback(self):
        """Leave BOTH neural modes/TLS for an explicit app callback only.

        Resource callbacks cannot use this escape hatch: they execute during
        an admitted operation and must remain guarded against raw mutation.
        The callback may enter a new explicitly owned native command; no
        outer execution gate is acquired or silently transferred here.
        """
        if self._cohort:
            raise UltraCohortUnavailable("a private Ultra cohort cannot pop native modes for an external callback")
        if (self.thread != threading.get_ident() or current_device_activity() is not self
                or self._phase is not None):
            raise RuntimeError("cannot suspend Ultra activity from an allocation/resource callback")
        operation = None
        try:
            # Another lane's allocation completes before this transition;
            # reentrant allocation/resource callbacks fail under the RLock.
            # No allocator lock is held while the external callback runs.
            with self.allocator.external_activity_transition(), _MODE_LOCK:
                self._phase = "external-callback"
                self._pop_modes()
                self._callback_token = _ACTIVE.set(None)
        except BaseException as error:
            self._retire_lifecycle(error)
            raise
        try:
            yield
        except BaseException as error:
            operation = error
            raise
        finally:
            try:
                with self.allocator.external_activity_transition(), _MODE_LOCK:
                    _require_clean_modes()
                    if _ACTIVE.get() is not None:
                        raise RuntimeError("Ultra callback returned with a foreign live activity owner")
                    if self._callback_token is not None: _ACTIVE.reset(self._callback_token)
                    else: _ACTIVE.set(self)
                    self._callback_token = None
                    self._install_modes()
                    self._phase = None
            except BaseException as error:
                self._retire_lifecycle(operation or error)
                raise

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if self.thread != threading.get_ident():
            # Torch propagates its dispatch stack into actual autograd engine
            # workers, but Python scope/phase state must remain thread-owned.
            # A closed caller scope is never permission for later GPU work.
            if self.thread is None:
                raise UltraTemporalPause("Ultra autograd device execution requires its still-active host activity scope")
            with self.for_thread() as worker:
                return worker.__torch_dispatch__(func, types, args, kwargs)
        kwargs = {} if kwargs is None else kwargs
        tensors, devices, requested = _gpu_call(args, kwargs)
        if not devices: return func(*args, **kwargs)
        targets = tuple(self.target(value) for value in devices)
        target = targets[0]
        if func._schema.is_mutable:
            for index, field in enumerate(func._schema.arguments):
                if field.alias_info is None or not field.alias_info.is_write: continue
                value = args[index] if index < len(args) else kwargs.get(field.name)
                if any(self.allocator.storage_frozen(item) for item in _walk(value) if isinstance(item, torch.Tensor)):
                    raise RuntimeError("cannot mutate a frozen Ultra device source during capture/publication")
        if self.allocator.in_owned_factory(): return func(*args, **kwargs)
        with self._operation("aten-output-admission"), self._reactivate():
            for value in tensors:
                if value.device.type not in ("cpu", "meta") and not self.allocator.owns_storage(value):
                    raise UltraTemporalPause("Ultra activity cannot adopt an unowned device Tensor; use the explicit native upload")
            if str(func) in ("aten._local_scalar_dense.default", "aten.equal.default"):
                # Both have a closed constant-sized Python scalar result, not
                # data-dependent Tensor geometry. Actual device comparison is
                # still executed under the native command-growth envelope.
                return self._command(func, args, kwargs)
            mirrors, inputs = {}, {}
            def mirror(value):
                if isinstance(value, torch.Tensor):
                    if type(value) is not torch.Tensor or value.layout != torch.strided:
                        raise UltraTemporalPause("Ultra activity requires exact strided Tensor metadata")
                    storage = value.untyped_storage()
                    key = (str(value.device), storage._cdata)
                    if key not in mirrors: mirrors[key] = torch.empty((storage.nbytes(),), dtype=torch.uint8, device="meta")
                    base = mirrors[key].view(value.dtype)
                    result = base.as_strided(tuple(value.shape), tuple(value.stride()), value.storage_offset())
                    inputs[result.untyped_storage()._cdata] = key
                    return result
                return value
            metadata = self.allocator.policy.reserve_ram(16384 + 2048 * len(tensors), "Ultra bounded aten output metadata")
            try:
                meta_args = _map(args, mirror); meta_kwargs = _map(kwargs, mirror)
                if "device" in meta_kwargs: meta_kwargs["device"] = torch.device("meta")
                try: output = func(*meta_args, **meta_kwargs)
                except (RuntimeError, NotImplementedError, TypeError, ValueError) as error:
                    raise UltraTemporalPause("Ultra operation requires explicit bounded allocation geometry before execution: " + str(func)) from error
                values = tuple(value for value in _walk(output) if isinstance(value, torch.Tensor))
                fresh, seen = [], set(inputs)
                for value in values:
                    key = value.untyped_storage()._cdata
                    if key in seen: continue
                    seen.add(key); fresh.append((key, value.untyped_storage().nbytes()))
                    if value.dtype == torch.float64 and target.type == "mps" and (requested is None or requested.type != "cpu"):
                        raise UltraTemporalPause("MPS does not support float64 activity")
                if requested is not None and requested.type == "cpu":
                    if sum(size for _key, size in fresh) > _MAX_READBACK_BYTES:
                        raise UltraTemporalPause("Ultra device readback requires its bounded CPU chunk window")
                    result = self._command(func, args, kwargs)
                    self._observe_transfer(func, args, kwargs, result)
                    return result
                if not fresh:
                    result = self._command(func, args, kwargs)
                    self._observe_transfer(func, args, kwargs, result)
                    return result
                box = []
                fresh_keys = {key for key, _size in fresh}
                def materialize(_device):
                    actual = func(*args, **kwargs)
                    box.append(actual)
                    actual_values = tuple(value for value in _walk(actual) if isinstance(value, torch.Tensor))
                    if len(actual_values) != len(values):
                        # A real device result now exists, even though we cannot
                        # deliver it. Report fresh storages before unwinding so
                        # live views/tracebacks keep the original quota promise.
                        unowned = tuple(value for value in actual_values if type(value) is torch.Tensor
                            and value.device.type == target.type and not self.allocator.owns_storage(value))
                        return _RefusedDeviceOutputs(unowned,
                            RuntimeError("Ultra aten output closure changed after metadata admission"))
                    result, actual_seen = [], set()
                    for meta, value in zip(values, actual_values):
                        key = meta.untyped_storage()._cdata
                        if key not in fresh_keys or key in actual_seen: continue
                        actual_seen.add(key); result.append(value)
                    return tuple(result)
                self.allocator._allocate_outputs(tuple(size for _key, size in fresh), target, self.purpose + ": " + str(func), materialize)
                result = box.pop()
                self._observe_transfer(func, args, kwargs, result)
                return result
            finally: metadata.release()

    def _observe_transfer(self, func, args, kwargs, result):
        # Completed materialized copies only. Owned factories account their
        # explicit transfer once at the allocator boundary instead.
        name = func._schema.name
        source = args[1] if name == "aten::copy_" and len(args) > 1 else args[0] if name == "aten::_to_copy" and args else None
        target = args[0] if name == "aten::copy_" and args else result
        if type(source) is torch.Tensor and type(target) is torch.Tensor and source.device != target.device:
            self.allocator.record_transfer(target.numel() * target.element_size(), kind="activation")

    def _command(self, func, args, kwargs):
        # Scalar reads/CPU transfers/in-place commands can grow backend pools
        # even without a new public Tensor result. Admit that actual command
        # through the same allocator-wide envelope, using a zero-byte token.
        box = []
        def command(device):
            box.append(func(*args, **kwargs))
            return torch.empty((0,), dtype=torch.uint8, device=device)
        token = self.allocator._allocate(0, self.target(), self.purpose + ": " + str(func), command)
        del token
        return box.pop()


def current_device_activity(): return _ACTIVE.get()


def ultra_cohort_eligible(brain):
    """Recognize a prepared actual native owner and its exact live modes."""
    from .ultra_activity_lifecycle import require_runtime
    from .ultra_app_activity import _adapter
    from .exact_prefix_reuse import _modes_clear, _autocast_active, canonical_pure_type
    from .execution_instrumentation import python_callbacks_clear
    from .standard_metal_decode_boundary import _audit_delivery_clear
    from .trusted_backend_extensions import ordinary_native_observers_qualified
    from .accelerator_storage import optional_storage_execution
    _require_clean_modes()  # Retained cleanup is never a clean unsupported bid.
    try:
        require_runtime()
        target = "mps" if str(brain.device) == "mps:0" else str(brain.device)
        optional = optional_storage_execution(target)
        if (target != "mps" and not optional or _autocast_active()
                or torch.autograd._profiler_enabled() or not ordinary_native_observers_qualified()
                or not python_callbacks_clear((), include_future_threads=True) or not _audit_delivery_clear()):
            return False
        adapter = _adapter(brain)
        if adapter is None or adapter.allocator.canonical(adapter.allocator.native_target()) != target:
            return False
        policy = brain.resource_policy
        budget = policy.device_budget(target, fresh=True)
        grant = policy.shared_ledger.device_grant(policy.shared_resource_owner_id, target)
        if (not budget or not grant or budget.get("backend") != target.split(":", 1)[0]
                or budget.get("executionDevice") != target or budget.get("enabled") is not True
                or budget.get("capacityMeasured") is not True or budget.get("allocatorMeasurementVerified") is not True
                or budget.get("deviceId") != grant["device_id"]
                or budget.get("memoryGroupId") != grant["memory_group_id"]
                or (not optional and (grant["memory_group_id"] != "ram:system" or not grant["shared_with_ram"]))):
            return False
        if optional:
            from .optional_packed_kernels import native_packed_capability
            from .standard_best_work_cohort import _optional_rng_getter
            receipt = native_packed_capability(target, architecture="ultra26")
            if receipt is None or not receipt.cpu_fallback_disabled or _optional_rng_getter(target) is None:
                return False
        current = current_device_activity()
        if current is None: return _modes_clear()
        if (type(current) is not UltraDeviceActivity or current.allocator is not adapter.allocator
                or current.thread != threading.get_ident() or current._phase is not None or current._cohort
                or type(current._factories) is not _Factories or current._factories.activity is not current
                or len(current._mode_leases) != 2
                or not canonical_pure_type(UltraDeviceActivity, "__torch_dispatch__")
                or not canonical_pure_type(_Factories, "__torch_function__")):
            return False
        from torch.utils._python_dispatch import _get_current_dispatch_mode_stack
        from torch.overrides import _get_current_function_mode_stack
        dispatch, functions = _get_current_dispatch_mode_stack(), _get_current_function_mode_stack()
        return (len(dispatch) == len(functions) == 1 and dispatch[0] is current
            and functions[0] is current._factories)
    except UltraActivityCleanupError:
        raise
    except (AttributeError, TypeError, ValueError, RuntimeError, OSError):
        return False


@contextmanager
def ultra_cohort_owner_scope(brain):
    """Yield a lane factory only outside the original exact host mode scope.

    The coordinator must order real entries, start no work before ALL enter,
    drain every device lane, and reverse-order every exit. This helper does
    not supply those barriers or qualify timing/equality by itself.
    """
    if not ultra_cohort_eligible(brain):
        raise UltraCohortUnavailable("Ultra fixed cohort has no current genuine native owner/mode grant")
    from contextlib import nullcontext
    from .ultra_app_activity import _adapter
    from .exact_prefix_reuse import _modes_clear
    adapter, original = _adapter(brain), current_device_activity()
    suspended = nullcontext() if original is None else original.external_callback()
    with suspended:
        if current_device_activity() is not None or not _modes_clear():
            raise UltraCohortUnavailable("Ultra cohort cannot inherit an opaque owner mode stack")
        def make_lane():
            _require_clean_modes()
            if current_device_activity() is not None:
                raise UltraCohortUnavailable("Ultra cohort lane inherited another thread's activity scope")
            scope = adapter.domain_activity()
            if type(scope) is not UltraDeviceActivity or scope.allocator is not adapter.allocator or scope.thread is not None:
                raise UltraCohortUnavailable("Ultra cohort requires an actual fresh same-owner lane scope")
            scope._cohort = True
            return scope
        yield make_lane


def require_device_activity(resources):
    current = current_device_activity()
    resolver = getattr(resources, "device_allocator", None)
    if current is None or not callable(resolver) or current.allocator is not resolver():
        raise UltraTemporalPause("Ultra native device arithmetic requires its same-owner forward/backward activity scope")
    return current


__all__ = ["UltraDeviceActivity", "UltraCohortUnavailable", "UltraActivityCleanupError",
    "current_device_activity", "require_device_activity", "ultra_cohort_eligible", "ultra_cohort_owner_scope"]


from .exact_prefix_reuse import _register_canonical_pure as _register_prefix_modes
_register_prefix_modes(UltraDeviceActivity, _Factories)
from torch.utils._python_dispatch import _get_current_dispatch_mode_stack as _direct_dispatch_query
from torch.overrides import _get_current_function_mode_stack as _direct_function_query
_DIRECT_ACTIVITY_STACK_QUERIES = (_direct_dispatch_query, _direct_dispatch_query.__code__,
    _direct_function_query, _direct_function_query.__code__)
_DIRECT_ACTIVITY_ACTIVE_CONTEXT = _ACTIVE
_DIRECT_ACTIVITY_THREAD_IDENT = threading.get_ident

# The convolution adapter is lazy. Capture the original mode and CPU factory
# definitions here, before a later import could bless a replaced handler.
_CONV_BUFFER_OWNER = (UltraDeviceActivity, _Factories, current_device_activity, _ACTIVE, threading.get_ident)
_CONV_BUFFER_FACTORIES = (array, torch.tensor, torch.frombuffer, torch.Tensor, torch.Tensor.view, torch.Tensor.to)
_CONV_BUFFER_STACK = tuple((name, getattr(torch._C, name, None)) for name in (
    "_len_torch_dispatch_stack", "_get_dispatch_stack_at", "_len_torch_function_stack", "_get_function_stack_at",
    "_dispatch_tls_is_dispatch_key_included", "_get_default_device", "_are_functorch_transforms_active"))
_CONV_BUFFER_DUMP = getattr(torch._C, "_dispatch_dump_table", None)
_CONV_BUFFER_KEYS = ("CPU:", "AutogradCPU:", "BackendSelect:")
_CONV_BUFFER_DISPATCH = (tuple((operation, tuple(line for line in _CONV_BUFFER_DUMP(operation).splitlines()
        if line.startswith(_CONV_BUFFER_KEYS))) for operation in (
            "aten::view", "aten::lift_fresh", "aten::to.dtype", "aten::_to_copy", "aten::copy_", "aten::empty_strided"))
    if sys.platform == "darwin" and sys.version_info[:3] == (3, 11, 9) and _CONV_BUFFER_DUMP is not None
    and getattr(torch.version, "git_version", None) == "449b1768410104d3ed79d3bcfe4ba1d65c7f22c0" else ())
_CONV_BUFFER_CODE = tuple((namespace, name, fn, code, id(code), defaults, None if defaults is None else id(defaults),
        keywords, None if keywords is None else id(keywords), () if keywords is None else tuple(keywords.items()))
    for namespace, names in ((globals(), ("current_device_activity", "_device", "_walk", "_gpu_call")),
        (vars(UltraDeviceActivity), ("__torch_dispatch__",)), (vars(_Factories), ("__torch_function__",)))
    for name in names for fn in (namespace[name],) for code, defaults, keywords in ((fn.__code__, fn.__defaults__, fn.__kwdefaults__),))
_CONV_BUFFER_ATTRIBUTES = tuple((namespace, name, namespace.get(name))
    for namespace in (vars(UltraDeviceActivity), vars(_Factories))
    for name in ("__getattribute__", "__getattr__", "__dict__", "allocator", "_phase", "_factories"))

from .exact_prefix_reuse import register_native_pure_helpers as _register_direct_native_helpers
_register_direct_native_helpers(globals())
