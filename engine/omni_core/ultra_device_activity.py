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


_ACTIVE = ContextVar("omni_ultra_owned_device_activity", default=None)
_MAX_LEAVES = 4096
_MAX_HOST_VALUES = 65536
_MAX_READBACK_BYTES = 65536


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

    def for_thread(self):
        return type(self)(self.allocator, purpose=self.purpose)

    def target(self, device=None):
        try:
            return self.allocator.native_target(device)
        except (ValueError, NotImplementedError, RuntimeError) as error:
            raise UltraTemporalPause("Ultra activity has no qualified requested accelerator backend") from error

    def __enter__(self):
        prior = _ACTIVE.get()
        if self.thread is not None or prior is not None and (prior.allocator is not self.allocator or prior.thread == threading.get_ident()):
            raise RuntimeError("Ultra device activity scopes must not alias/reenter across threads")
        self.thread = threading.get_ident()
        self._token = _ACTIVE.set(self)
        # Native learning transactions deliberately hold their canonical
        # RLocks on the caller thread. Native arithmetic stays on the device;
        # only Python/autograd callback scheduling stays with that authority.
        self._autograd_threading = torch.autograd.set_multithreading_enabled(False)
        self._autograd_threading.__enter__()
        self._factories = _Factories(self)
        self._factories.__enter__()
        super().__enter__()
        return self

    def __exit__(self, kind, error, traceback):
        try: return super().__exit__(kind, error, traceback)
        finally:
            self._factories.__exit__(kind, error, traceback)
            self._autograd_threading.__exit__(kind, error, traceback)
            _ACTIVE.reset(self._token)
            self.thread, self._token, self._factories, self._autograd_threading = None, None, None, None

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
        factories = _Factories(self)
        factories.__enter__(); TorchDispatchMode.__enter__(self)
        try: yield
        finally:
            TorchDispatchMode.__exit__(self, None, None, None)
            factories.__exit__(None, None, None)

    @contextmanager
    def external_callback(self):
        """Leave BOTH neural modes/TLS for an explicit app callback only.

        Resource callbacks cannot use this escape hatch: they execute during
        an admitted operation and must remain guarded against raw mutation.
        The callback may enter a new explicitly owned native command; no
        outer execution gate is acquired or silently transferred here.
        """
        if (self.thread != threading.get_ident() or current_device_activity() is not self
                or self._phase is not None or self.allocator._busy):
            raise RuntimeError("cannot suspend Ultra activity from an allocation/resource callback")
        self._phase = "external-callback"
        TorchDispatchMode.__exit__(self, None, None, None)
        self._factories.__exit__(None, None, None)
        self._autograd_threading.__exit__(None, None, None)
        token = _ACTIVE.set(None)
        try: yield
        finally:
            _ACTIVE.reset(token)
            # Keep the original context object's prior state. Replacing it
            # here would accidentally adopt callback-local threading changes.
            torch.autograd.set_multithreading_enabled(False)
            self._factories.__enter__()
            TorchDispatchMode.__enter__(self)
            self._phase = None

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
                    return self._command(func, args, kwargs)
                if not fresh:
                    return self._command(func, args, kwargs)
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
                return box.pop()
            finally: metadata.release()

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


def require_device_activity(resources):
    current = current_device_activity()
    resolver = getattr(resources, "device_allocator", None)
    if current is None or not callable(resolver) or current.allocator is not resolver():
        raise UltraTemporalPause("Ultra native device arithmetic requires its same-owner forward/backward activity scope")
    return current


__all__ = ["UltraDeviceActivity", "current_device_activity", "require_device_activity"]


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
