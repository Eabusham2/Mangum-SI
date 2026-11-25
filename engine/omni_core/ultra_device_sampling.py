"""Private Ultra device randomness; categorical arithmetic stays native.

Only random-number generation and token/boundary metadata use CPU. Logits,
probabilities, top-k, cumulative mass, categorical choice, entropy and selected
likelihood are actual owned device operations. No process RNG is read/swapped.
This is a new Ultra RNG law, not a promise of CPU/backend seed equivalence.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
import gc
import math
import sys
import threading

import torch
from torch.nn import functional as F

from . import jsonl_span_runtime as _observer
from . import native_token_sampling as _native_sampling
from . import shared_resource_ledger as _ledger
from . import ultra_device_activity as _activity
from .acceleration import acceleration_enabled
from .device_resources import DeviceResourceManager
from .offload import NeuralStateResourcePause, ResourcePolicy
from .trusted_backend_extensions import ordinary_native_observers_qualified
from .ultra_device_activity import current_device_activity
from .ultra_device_resources import UltraDeviceCustodyError, UltraDeviceResources, _RefusedDeviceOutputs
from .ultra_temporal import UltraTemporalPause
from .utf8_text_boundary import Utf8TextBoundary


_SAMPLERS = ContextVar("ultra_owned_invocation_samplers", default=None)
_CHUNK = 4096


# TensorFold's sampler launches a bounded sequence for one owner's scores.
# Keep Omni's existing ATen math, RNG, and two separate scalar reads. Only
# the known fresh Tensor intermediates of each metric share an admission.
_METRIC_ORDINARY = _native_sampling.sampling_metrics
_METRIC_PHASE = "sampling-metric-tensor-envelope"
_METRIC_TORCH = (torch.Tensor, torch.Tensor.clamp_min, torch.Tensor.log, torch.Tensor.mean,
    torch.Tensor.sum, torch.Tensor.__mul__, torch.Tensor.__neg__)
_METRIC_TABLE = getattr(torch._C, "_dispatch_dump_table", None)
_METRIC_ATEN = (
    ("aten::clamp_min", "RegisterMPS_0.cpp:5729 [kernel]", "VariableType_3.cpp:19895"),
    ("aten::log", "RegisterMPS_0.cpp:10482 [kernel]", "VariableType_2.cpp:20339"),
    ("aten::mean", "RegisterCompositeExplicitAutograd_0.cpp:7251 [default backend kernel]", "VariableType_3.cpp:19895"),
    ("aten::sum.dim_IntList", "RegisterMPS_0.cpp:16998 [kernel]", "VariableType_2.cpp:20339"),
    ("aten::mul.Tensor", "RegisterMPS_0.cpp:13204 [kernel]", "VariableType_0.cpp:18396"),
    ("aten::neg", "RegisterMPS_0.cpp:13885 [kernel]", "VariableType_0.cpp:18396"),
)
_CATEGORICAL_ATEN = (
    ("aten::eq.Tensor", "RegisterMPS_0.cpp:21512 [kernel]", "VariableType_0.cpp:18396"),
    ("aten::abs", "RegisterCompositeExplicitAutograd_0.cpp:1737 [default backend kernel]", "VariableType_1.cpp:17226"),
    ("aten::ne.Scalar", "RegisterMPS_0.cpp:24071 [kernel]", "VariableType_1.cpp:17226"),
    ("aten::all", "RegisterMPS_0.cpp:30484 [kernel]", "VariableType_2.cpp:20339"),
    ("aten::lt.Scalar", "RegisterMPS_0.cpp:25647 [kernel]", "VariableType_2.cpp:20339"),
    ("aten::le.Scalar", "RegisterMPS_0.cpp:24859 [kernel]", "VariableType_0.cpp:18396"),
    ("aten::any", "RegisterMPS_0.cpp:30613 [kernel]", "VariableType_4.cpp:19698"),
    ("aten::div.Tensor", "RegisterMPS_0.cpp:7144 [kernel]", "VariableType_1.cpp:17226"),
    ("aten::cumsum", "RegisterMPS_0.cpp:6947 [kernel]", "VariableType_0.cpp:18396"),
)
_CATEGORICAL_METHODS = ("eq", "abs", "ne", "all", "__lt__", "__le__", "any", "__truediv__", "cumsum", "__bool__")
_CATEGORICAL_TORCH = torch.isfinite, tuple(getattr(torch.Tensor, name) for name in _CATEGORICAL_METHODS)
_CATEGORICAL_GC = gc.get_count, gc.get_threshold
_CATEGORICAL_INF = float("inf")
_CATEGORICAL_WIDTHS = (1, 40, 261)
_TOP1_SCALAR_READ = torch.Tensor.item
_SCORE_ATEN = (
    _METRIC_ATEN[4],  # aten::mul.Tensor
    ("aten::add.Tensor", "RegisterMPS_0.cpp:1642 [kernel]", "VariableType_2.cpp:20339"),
    _CATEGORICAL_ATEN[7],  # aten::div.Tensor
)
_SCORE_TORCH = torch.Tensor.__rmul__, torch.Tensor.__add__, torch.Tensor.__truediv__
_SCORE_SCALARS = float, max
_SCORE_GC = gc.get_count, gc.get_threshold
_METRIC_CLASS_METHODS = (
    (_activity.UltraDeviceActivity, ("__torch_dispatch__", "_operation", "_command", "target")),
    (_activity._Factories, ("__torch_function__",)),
    (UltraDeviceResources, ("_allocate_outputs", "_reserve", "_reserve_once", "_apply_limit", "_reap", "_refresh_cache",
        "_observation", "owns_storage", "in_owned_factory", "native_target")),
    (ResourcePolicy, ("status", "readings", "reserve_ram", "_project_device_ram_demand")),
    (DeviceResourceManager, ("device_budget", "budgets", "topology")),
    (_ledger.SharedResourceLedger, ("_transaction", "reserve", "release", "device_grant", "reserve_device_allocation",
        "bind_device", "release_device")),
)
_METRIC_WITNESSES = tuple((cls, name, fn, code, id(code))
    for cls, names in _METRIC_CLASS_METHODS for name in names
    for fn in (getattr(cls, name),) for code in (fn.__code__,))
_METRIC_OWNERS = {cls: names for cls, names in _METRIC_CLASS_METHODS}
_METRIC_ORDINARY_CODE = _METRIC_ORDINARY.__code__
_METRIC_ACTIVITY_CODE = current_device_activity.__code__
_METRIC_UTF8 = Utf8TextBoundary.allowed_token_ids
_METRIC_UTF8_CODE = _METRIC_UTF8.__code__


def _metric_dispatch_is_stock(registrations=_METRIC_ATEN):
    # Known original registrations of the pinned wheel, including Meta:
    # the ordinary activity guard would also execute its Meta operators.
    # A changed registration present at module import is not evidence.
    if _METRIC_TABLE is None or torch._C._dispatch_dump_table is not _METRIC_TABLE:
        return False
    for operation, mps, autograd in registrations:
        rows = _METRIC_TABLE(operation).splitlines()
        for prefix, suffix in (
            ("MPS: registered at ", "/build/aten/src/ATen/" + mps),
            ("Meta: registered at ", "/torch/_meta_registrations.py:51 [kernel]"),
            ("BackendSelect: fallthrough registered at ", "/aten/src/ATen/core/BackendSelectFallbackKernel.cpp:3 [backend fallback]"),
            ("AutogradMPS: registered at ", "/torch/csrc/autograd/generated/" + autograd + " [autograd kernel]"),
            ("AutogradMeta: registered at ", "/torch/csrc/autograd/generated/" + autograd + " [autograd kernel]"),
        ):
            if not any(row.startswith(prefix) and row.endswith(suffix) for row in rows):
                return False
    return True


@lru_cache(maxsize=1)
def _metric_runtime():
    if (sys.platform != "darwin" or sys.version_info[:3] != (3, 11, 9) or sys.implementation.name != "cpython"
            or torch.__version__ != "2.10.0" or getattr(torch.version, "git_version", None) != "449b1768410104d3ed79d3bcfe4ba1d65c7f22c0"):
        return False
    import platform
    from .execution_compatibility import _darwin_hardware_value
    return (platform.machine() == "arm64" and platform.mac_ver()[0] == "26.3"
        and _darwin_hardware_value("machdep.cpu.brand_string") == "Apple M1")


def _metric_quiet(activity, *, inside=False):
    if (not _observer.configured() or sys.getprofile is not _observer.PROFILE or sys.gettrace is not _observer.TRACE
            or _observer.profile() is not None or _observer.trace() is not None or gc.callbacks
            or not ordinary_native_observers_qualified() or not _metric_runtime()
            or torch.autograd._profiler_enabled() or torch._C._are_functorch_transforms_active()
            or torch.is_grad_enabled() or torch.jit.is_scripting() or torch.jit.is_tracing() or torch.compiler.is_compiling()
            or type(activity) is not _activity.UltraDeviceActivity
            or current_device_activity is not _activity.current_device_activity
            or not _observer.matches(current_device_activity, id(_METRIC_ACTIVITY_CODE))
            or _native_sampling.sampling_metrics is not _METRIC_ORDINARY
            or not _observer.matches(_METRIC_ORDINARY, id(_METRIC_ORDINARY_CODE))):
        return False
    dispatch, function = _activity._DIRECT_ACTIVITY_STACK_QUERIES[::2]
    if not _observer.matches(dispatch, id(_activity._DIRECT_ACTIVITY_STACK_QUERIES[1])) or not _observer.matches(function,
            id(_activity._DIRECT_ACTIVITY_STACK_QUERIES[3])):
        return False
    modes, factories = dispatch(), function()
    if len(modes) != 1 or modes[0] is not activity or len(factories) != 1:
        return False
    state = vars(activity)
    allocator = state.get("allocator")
    factory = factories[0]
    if (type(allocator) is not UltraDeviceResources or type(factory) is not _activity._Factories
            or state.get("_factories") is not factory or vars(factory).get("activity") is not activity
            or state.get("thread") != threading.get_ident()
            or state.get("_phase") != (_METRIC_PHASE if inside else None)
            or allocator._busy is not inside or allocator._closed is not False):
        return False
    policy = allocator.policy
    if type(policy) is not ResourcePolicy or policy.reading_provider is not None:
        return False
    manager, ledger = allocator.manager, vars(policy).get("_shared_ledger_instance")
    if (type(manager) is not DeviceResourceManager or type(ledger) is not _ledger.SharedResourceLedger
            or policy.device_resources is not manager or manager.policy is not policy or manager.torch is not torch
            or manager.topology_provider is not None or manager.regional_execution_provider is not None
            or ledger.process_alive is not _ledger._DIRECT_ACTIVITY_LEDGER_ALIVE
            or ledger.now_ns is not _ledger._DIRECT_ACTIVITY_LEDGER_CLOCK):
        return False
    if any(any(name in vars(instance) for name in _METRIC_OWNERS[type(instance)])
            for instance in (activity, factory, allocator, policy, manager, ledger)):
        return False
    for cls, name, fn, _held, addr in _METRIC_WITNESSES:
        if getattr(cls, name) is not fn or not _observer.matches(fn, addr):
            return False
    return (_metric_dispatch_is_stock()
        and (torch.Tensor, torch.Tensor.clamp_min, torch.Tensor.log, torch.Tensor.mean, torch.Tensor.sum,
            torch.Tensor.__mul__, torch.Tensor.__neg__) == _METRIC_TORCH
        and _observer.profile() is None and _observer.trace() is None)


def _metric_text_scope(boundaries):
    if boundaries is None:
        return True
    return (type(boundaries) in (tuple, list) and len(boundaries) == 1
        and type(boundaries[0]) is Utf8TextBoundary and "allowed_token_ids" not in vars(boundaries[0])
        and Utf8TextBoundary.allowed_token_ids is _METRIC_UTF8 and _observer.matches(_METRIC_UTF8, id(_METRIC_UTF8_CODE)))


class _MetricStageDeclined(Exception):
    pass


def _bounded_sampler_stage(activity, source, sizes, steps, purpose, *, additional_witness=None):
    allocator = activity.allocator
    started = False
    refusal = None

    def materialize(_device):
        nonlocal started, refusal
        # The normal device admission can install a scope observer. Decline
        # before running even the first metric operator if it did so.
        if (not _metric_quiet(activity, inside=True) or not allocator.owns_storage(source)
                or additional_witness is not None and not additional_witness()):
            raise _MetricStageDeclined()
        started = True
        values = []
        try:
            value = source
            for step in steps:
                value = step(value)
                values.append(value)
            return tuple(values)
        except BaseException as error:
            refusal = error
            # The original allocator retains every actual returned storage if
            # an operator refuses later in this one admitted inventory.
            return _RefusedDeviceOutputs(tuple(values), error)

    try:
        with activity._operation(_METRIC_PHASE):
            return allocator._allocate_outputs(sizes, source.device, activity.purpose + ": " + purpose, materialize)[-1]
    except _MetricStageDeclined:
        return None
    except UltraDeviceCustodyError as cleanup:
        from .working_attention_paging import WorkingAttentionCancelled
        if refusal is not None and isinstance(refusal, (InterruptedError, KeyboardInterrupt, WorkingAttentionCancelled)):
            if getattr(refusal, "device_reservation_retirement_owner", None) is None:
                refusal.device_reservation_retirement_owner = allocator
            if getattr(refusal, "cleanup_error", None) is None:
                refusal.cleanup_error = cleanup
            raise refusal from None
        raise
    except (NeuralStateResourcePause, MemoryError) as error:
        if (not started and getattr(error, "device_reservation_retirement_owner", None) is None):
            from .measured_cooperative_search import candidate_capacity_denied
            if candidate_capacity_denied(error):
                return None
        raise


_metric_stage = _bounded_sampler_stage


def _score_operators_are_stock():
    return (torch.Tensor.__rmul__ is _SCORE_TORCH[0]
        and torch.Tensor.__add__ is _SCORE_TORCH[1] and torch.Tensor.__truediv__ is _SCORE_TORCH[2]
        and float is _SCORE_SCALARS[0] and max is _SCORE_SCALARS[1]
        and gc.get_count is _SCORE_GC[0] and gc.get_threshold is _SCORE_GC[1]
        and gc.get_threshold()[0] - gc.get_count()[0] >= 128
        and _metric_dispatch_is_stock(_SCORE_ATEN))


def _bounded_noisy_scores(logits, jitter, generator, scale, temperature, boundaries):
    # TensorFold groups dependent work in an owned decode round. Reuse this
    # sampler's existing bounded inventory, not TensorFold's sampling math:
    # multiply, add and divide are three separate, rounded ATen results.
    if (type(logits) is not torch.Tensor or type(jitter) is not torch.Tensor
            or type(scale) is not float or type(temperature) is not float
            or not _metric_text_scope(boundaries)
            or not _metric_quiet(activity := current_device_activity())
            or activity.allocator is not generator.allocator or not _score_operators_are_stock()):
        return None
    if any(value.device.type != "mps" or value.dtype != torch.float32 or value.shape != (1, 261)
            or not value.is_contiguous() or value.requires_grad or value.is_conj() or value.is_neg()
            for value in (logits, jitter)):
        return None
    return _bounded_sampler_stage(activity, logits, (1044, 1044, 1044),
        (lambda _: scale * jitter, lambda value: logits + value,
         lambda value: value / max(float(temperature), 1e-4)), "noisy score intermediates",
        additional_witness=lambda: (_score_operators_are_stock() and activity.allocator.owns_storage(jitter)))


def _owned_metric_readouts(probabilities, selected_probability, ordinary):
    activity = current_device_activity()
    if not _metric_quiet(activity):
        return ordinary(probabilities, selected_probability)
    if (type(probabilities) is not torch.Tensor or type(selected_probability) is not torch.Tensor
            or probabilities.dtype != torch.float32 or selected_probability.dtype != torch.float32
            or probabilities.device.type != "mps" or selected_probability.device != probabilities.device
            or tuple(probabilities.shape) not in ((1, 1), (1, 261)) or tuple(selected_probability.shape) != (1, 1)
            or probabilities.requires_grad or selected_probability.requires_grad):
        return ordinary(probabilities, selected_probability)
    if not activity.allocator.owns_storage(probabilities):
        return ordinary(probabilities, selected_probability)
    likelihood_tensor = _metric_stage(activity, selected_probability, (4, 4, 4),
        (lambda value: value.clamp_min(1e-45), lambda value: value.log(), lambda value: value.mean()),
        "sampling likelihood intermediates")
    if likelihood_tensor is None:
        return ordinary(probabilities, selected_probability)
    likelihood = float(likelihood_tensor.item())
    del likelihood_tensor
    # Keep the first scalar observation BEFORE any entropy operator. A new
    # observer/pressure here changes only the scheduling of the remainder.
    if _metric_quiet(activity):
        width = probabilities.shape[-1] * 4
        entropy_tensor = _metric_stage(activity, probabilities, (width, width, width, 4, 4, 4),
            (lambda value: value.clamp_min(1e-9), lambda value: value.log(), lambda value: probabilities * value,
             lambda value: value.sum(dim=-1), lambda value: -value, lambda value: value.mean()),
            "sampling entropy intermediates")
        if entropy_tensor is not None:
            return likelihood, float(entropy_tensor.item())
    entropy = -(probabilities * probabilities.clamp_min(1e-9).log()).sum(dim=-1)
    return likelihood, float(entropy.mean().item())


def _categorical_operators_are_stock():
    if (torch.isfinite is not _CATEGORICAL_TORCH[0]
            or any(getattr(torch.Tensor, name) is not original
                   for name, original in zip(_CATEGORICAL_METHODS, _CATEGORICAL_TORCH[1]))
            or gc.get_count is not _CATEGORICAL_GC[0] or gc.get_threshold is not _CATEGORICAL_GC[1]
            or gc.get_threshold()[0] - gc.get_count()[0] < 128
            or not _metric_dispatch_is_stock(_CATEGORICAL_ATEN)):
        return False
    composite = "/build/aten/src/ATen/RegisterCompositeImplicitAutograd_0.cpp:15475 [math kernel]"
    rows = _METRIC_TABLE("aten::isfinite").splitlines()
    return all(any(row.startswith(key) and row.endswith(composite) for row in rows)
        for key in ("MPS: registered at ", "Meta: registered at ", "AutogradMPS: registered at ", "AutogradMeta: registered at "))


def _categorical_stage(activity, source, sizes, steps, description, *, other=None):
    if _metric_quiet(activity) and _categorical_operators_are_stock():
        return _bounded_sampler_stage(activity, source, sizes, steps, description,
            additional_witness=lambda: (_categorical_operators_are_stock()
                and (other is None or activity.allocator.owns_storage(other))))
    return None


def _categorical_finite(activity, source, count):
    # Pinned ATen Float32 isfinite decomposes into these four device ops,
    # in this order. Admit every fresh storage; do not combine scalar reads.
    equal = None

    def compare_self(value):
        nonlocal equal
        equal = value.eq(value)
        return equal

    result = _categorical_stage(activity, source, (count, 4 * count, count, count, 1),
        (compare_self, lambda _: source.abs(), lambda value: value.ne(_CATEGORICAL_INF),
         lambda value: equal * value, lambda value: value.all()), "categorical finite intermediates")
    return bool(torch.isfinite(source).all() if result is None else result)


def _categorical_negative(activity, source, count, *, include_zero=False):
    compare = (lambda value: value <= 0) if include_zero else (lambda value: value < 0)
    result = _categorical_stage(activity, source, (count, 1),
        (compare, lambda value: value.any()), "categorical sign intermediates")
    return bool(compare(source).any() if result is None else result)


def _owned_categorical_prefix(activity, probabilities):
    # TensorFold-style bounded command grouping only. The four original
    # Bool readbacks, original total and reduction roundings stay in order.
    width = probabilities.shape[1]
    if not _categorical_finite(activity, probabilities, width) or _categorical_negative(activity, probabilities, width):
        raise ValueError("Ultra categorical probabilities must be finite and nonnegative")
    total = probabilities.sum(-1, keepdim=True)
    if not _categorical_finite(activity, total, 1) or _categorical_negative(activity, total, 1, include_zero=True):
        raise ValueError("Ultra categorical row has no finite positive mass")
    result = _categorical_stage(activity, probabilities, (width * 4, width * 4),
        (lambda value: value / total, lambda value: value.cumsum(-1)), "categorical normalization intermediates", other=total)
    return (probabilities / total).cumsum(-1) if result is None else result


@contextmanager
def device_sampling_scope(owners):
    if type(owners) is not list: raise TypeError("Ultra sampler lifetime requires its exact invocation list")
    token = _SAMPLERS.set(owners)
    try: yield
    finally: _SAMPLERS.reset(token)


def close_device_samplers(owners):
    while owners:
        owners[-1].close()
        owners.pop()


def retire_device_sampler(owner):
    """Explicit one-use media unit retirement, without keeping prior tiles."""
    if type(owner) is not UltraDeviceGenerator: raise TypeError("only the exact private device sampler can retire here")
    owner.close()
    owners = _SAMPLERS.get()
    if owners is not None and owner in owners: owners.remove(owner)


class UltraDeviceGenerator:
    """A locally reserved CPU RNG state feeding one real qualified owner."""
    def __init__(self, allocator, seed=0, *, cancelled=None):
        if type(allocator) is not UltraDeviceResources:
            raise TypeError("Ultra RNG requires its exact granted native device allocator")
        self.allocator, self._lock = allocator, threading.RLock()
        if cancelled is not None and not callable(cancelled): raise TypeError("private RNG cancellation must be callable")
        self.cancelled = cancelled
        self._busy, self._closed, self._metadata, self._raw, self._pending = True, False, None, None, None
        self._scope()
        try:
            self._metadata = self._admit(65536, "Ultra private CPU RNG state/control owner")
            self._raw = torch.Generator(device="cpu")
            self._raw.manual_seed(int(seed))
            self._state_bytes = self._raw.get_state().numel()
            owners = _SAMPLERS.get()
            if owners is not None:
                if len(owners) >= 64: raise UltraTemporalPause("native invocation needs an explicit bounded sampler lifetime")
                owners.append(self)
        except BaseException as error:
            try: self._retire()
            except BaseException as cleanup:
                cleanup.retirement_owner, cleanup.operation_error = self, error
                raise
            raise
        finally: self._busy = False

    @property
    def device(self):
        target = self.allocator.native_target()
        return torch.device("mps:0") if target.type == "mps" else target
    @property
    def rng_home(self): return torch.device("cpu")

    def _scope(self):
        scope = current_device_activity()
        if scope is None or scope.allocator is not self.allocator:
            raise UltraTemporalPause("Ultra private RNG requires its same-owner device activity scope")
        return scope

    def _admit(self, size, purpose):
        scope = self._scope()
        with scope._operation("private-rng-host-admission"), scope._reactivate():
            return self.allocator.policy.reserve_ram(size, purpose)

    def _release(self, lease):
        scope = self._scope()
        with scope._operation("private-rng-host-retirement"), scope._reactivate(): lease.release()

    def _hold_failed_host_release(self, lease, operation, cleanup):
        self._pending = lease
        preserve_stop = isinstance(operation, (InterruptedError, KeyboardInterrupt))
        if operation is not None and not preserve_stop:
            from .working_attention_paging import WorkingAttentionCancelled
            preserve_stop = isinstance(operation, WorkingAttentionCancelled)
        report = operation if preserve_stop else cleanup
        try:
            if getattr(report, "retirement_owner", None) is None:
                report.retirement_owner = self
            else:
                report.sampler_transfer_retirement_owner = self
            if preserve_stop:
                if getattr(report, "cleanup_error", None) is None:
                    report.cleanup_error = cleanup
                else:
                    report.sampler_transfer_cleanup_error = cleanup
        except BaseException:
            pass  # The same private sampler still holds the original loan.
        return preserve_stop

    @contextmanager
    def operation(self):
        with self._lock:
            self._scope()
            if self._closed or self._busy or self._pending is not None:
                raise RuntimeError("Ultra private RNG is closed, awaits cleanup or cannot reenter a sampling/resource callback")
            before = None
            try:
                self._busy = True
                before = self._raw.get_state()
                yield
            except BaseException:
                # Capturing the private state allocates. If it refused or
                # stopped, no RNG draw ran and there is nothing to roll back.
                if before is not None: self._raw.set_state(before)
                raise
            finally: self._busy = False

    def manual_seed(self, seed):
        with self.operation(): self._raw.manual_seed(int(seed))
        return self

    def initial_seed(self):
        with self._lock:
            if self._closed or self._busy: raise RuntimeError("cannot read a closed/reentered Ultra RNG")
            return self._raw.initial_seed()

    def get_state(self):
        with self._lock:
            if self._closed or self._busy: raise RuntimeError("cannot capture a closed/reentered Ultra RNG")
            return self._raw.get_state()

    def set_state(self, state):
        if (type(state) is not torch.Tensor or state.device.type != "cpu" or state.dtype != torch.uint8
                or state.ndim != 1 or not state.is_contiguous() or state.numel() != self._state_bytes):
            raise ValueError("Ultra private RNG requires its exact canonical CPU byte state")
        with self.operation(): self._raw.set_state(state)
        return self

    def _draw(self, shape, *, dtype, normal):
        shape = tuple(shape)
        if (len(shape) > 16 or any(type(n) is not int or n < 0 for n in shape)
                or math.prod(shape) > (1 << 53) - 1 or dtype not in (torch.float16, torch.bfloat16, torch.float32)):
            raise ValueError("Ultra random activity needs exact supported bounded device geometry")
        lease, outgoing, operation = None, None, None
        try:
            self._check_cancelled()
            lease = self._admit(32768 + _CHUNK * 16, "Ultra bounded private CPU random-number transfer window")
            outgoing = self.allocator.empty(shape or (1,), dtype=dtype, device=self.device, purpose="Ultra owned random activity")
            flat = outgoing.reshape(-1)
            for start in range(0, math.prod(shape), _CHUNK):
                self._check_cancelled()
                count = min(_CHUNK, math.prod(shape) - start)
                values = (torch.randn if normal else torch.rand)((count,), generator=self._raw, dtype=dtype, device="cpu")
                uploaded = self.allocator.from_cpu(values, device=self.device, purpose="Ultra bounded private random numbers")
                flat[start:start + count].copy_(uploaded)
            self._check_cancelled()
            return outgoing.reshape(shape)
        except BaseException as error:
            operation = error
            raise
        finally:
            if lease is not None:
                try: self._release(lease)
                except BaseException as cleanup:
                    if not self._hold_failed_host_release(lease, operation, cleanup): raise

    def _check_cancelled(self):
        if self.cancelled is not None and self.cancelled():
            from .working_attention_paging import WorkingAttentionCancelled
            raise WorkingAttentionCancelled("private Ultra random activity stopped before committing RNG state")

    def rand(self, shape, *, dtype=torch.float32):
        with self.operation(): return self._draw(shape, dtype=dtype, normal=False)

    def randn(self, shape, *, dtype=torch.float32):
        with self.operation(): return self._draw(shape, dtype=dtype, normal=True)

    def _categorical(self, probabilities):
        if (type(probabilities) is not torch.Tensor or (device := probabilities.device) != self.device
                or probabilities.ndim != 2 or (columns := probabilities.shape[1]) < 1 or (rows := probabilities.shape[0]) < 1):
            raise ValueError("Ultra categorical needs its actual two-dimensional GPU probabilities")
        # Keep the literal validation/error stages and short-circuit reads.
        # No random value is drawn until both original stages pass.
        if (acceleration_enabled() and type(self) is UltraDeviceGenerator and rows == 1 and columns in _CATEGORICAL_WIDTHS and device.type == "mps"
                and _metric_quiet(activity := current_device_activity()) and _categorical_operators_are_stock()
                and probabilities.dtype == torch.float32 and not probabilities.requires_grad
                and probabilities.is_contiguous() and not probabilities.is_conj() and not probabilities.is_neg()
                and activity.allocator is self.allocator and self.allocator.owns_storage(probabilities)):
            cumulative = _owned_categorical_prefix(activity, probabilities)
        else:
            if not bool(torch.isfinite(probabilities).all()) or bool((probabilities < 0).any()):
                raise ValueError("Ultra categorical probabilities must be finite and nonnegative")
            total = probabilities.sum(-1, keepdim=True)
            if not bool(torch.isfinite(total).all()) or bool((total <= 0).any()):
                raise ValueError("Ultra categorical row has no finite positive mass")
            cumulative = (probabilities / total).cumsum(-1)
        cumulative[:, -1] = 1.
        uniform = self._draw((probabilities.shape[0], 1), dtype=torch.float32, normal=False)
        return (cumulative <= uniform).sum(-1, keepdim=True).clamp_max(probabilities.shape[1] - 1)

    def _categorical_top1(self, probabilities):
        # TensorFold separates single-winner selection from the general
        # sampler. Omni's top-k still supplies its original tied index and
        # its RNG still spends the same draw. Once the sole mass is exactly
        # one, a cumulative scan cannot change the chosen column (zero).
        activity = current_device_activity() if acceleration_enabled() else None
        if (activity is not None and type(probabilities) is torch.Tensor and probabilities.shape == (1, 1)
                and probabilities.device == self.device and self.device.type == "mps"
                and probabilities.dtype == torch.float32 and not probabilities.requires_grad
                and not probabilities.is_conj() and not probabilities.is_neg()
                and type(self) is UltraDeviceGenerator and torch.Tensor.item is _TOP1_SCALAR_READ
                and _metric_quiet(activity) and activity.allocator is self.allocator
                and self.allocator.owns_storage(probabilities)
                and probabilities.item() == 1.0 and _metric_quiet(activity)):
            uniform = self._draw((1, 1), dtype=torch.float32, normal=False)
            # Keep the original random transfer owned through publication of
            # the result. Error/Stop still rolls back the private generator.
            selected = self.allocator.empty((1, 1), dtype=torch.int64, device=uniform.device,
                purpose="Ultra owned single-candidate categorical index", zero=True)
            return selected
        return self._categorical(probabilities)

    def categorical(self, probabilities):
        with self.operation(): return self._categorical(probabilities)

    def _retire(self):
        pending = getattr(self, "_pending", None)
        if pending is not None: self._release(pending); self._pending = None
        if self._metadata is not None: self._release(self._metadata); self._metadata = None
        self._raw, self._closed = None, True

    def close(self):
        with self._lock:
            if self._closed: return
            if self._busy: raise RuntimeError("cannot close a sampling/admitting Ultra private RNG")
            self._busy = True
            try: self._retire()
            except BaseException as error:
                error.retirement_owner = self
                raise
            finally: self._busy = False

    retry_cleanup = close


def private_generator_for_module(root, device, seed, *, cancelled=None):
    from .ultra_native_factory import UltraRegistryDomain
    domain = root.__dict__.get("_ultra_native_registry_domain")
    if type(domain) is UltraRegistryDomain:
        adapter = getattr(domain, "_device_adapter", None)
        if (adapter is None or not adapter.prepared or adapter.result is not domain.lifetime
                or not any(module is root for module in domain.lifetime.module.modules())):
            raise UltraTemporalPause("Ultra sampling needs its actual prepared native module allocation owner")
    else:
        from .ultra_connected_ownership import UltraCompositeDomain
        from .ultra_connected_device import UltraConnectedDeviceCoordinator
        adapter = getattr(domain, "_device_coordinator", None)
        if (type(domain) is not UltraCompositeDomain or type(adapter) is not UltraConnectedDeviceCoordinator
                or adapter.result.domain is not domain or not any(module is root for module in adapter.result.module.modules())):
            raise UltraTemporalPause("connected Ultra sampling needs its actual same-domain device coordinator")
        adapter.require()
    adapter.allocator.native_target(device)
    return UltraDeviceGenerator(adapter.allocator, seed, cancelled=cancelled)


def sample_ultra_token(logits, generator, *, temperature, top_k, noise, text_boundaries, remaining_tokens):
    if type(generator) is not UltraDeviceGenerator or logits.device != generator.device:
        raise TypeError("Ultra native token readout needs its exact private RNG and device logits")
    accelerated = acceleration_enabled()
    with generator.operation():
        adjusted = None
        if noise > 0:
            scale = float(noise)
            jitter = generator._draw(logits.shape, dtype=logits.dtype, normal=True)
            if (accelerated and type(top_k) is int and top_k == 40 and text_boundaries is not None
                    and type(logits) is torch.Tensor and logits.device.type == "mps"):
                adjusted = _bounded_noisy_scores(logits, jitter, generator, scale, temperature, text_boundaries)
            if adjusted is None:
                logits = logits + scale * jitter
            del jitter
        if adjusted is None:
            logits = logits / max(float(temperature), 1e-4)
        else:
            logits = adjusted
            del adjusted
        if text_boundaries is not None:
            if len(text_boundaries) != logits.shape[0]: raise ValueError("Ultra text boundary count differs from the GPU batch")
            mask = torch.zeros_like(logits, dtype=torch.bool)
            lease, operation = None, None
            try:
                for row, boundary in enumerate(text_boundaries):
                    if lease is None:
                        lease = generator._admit(65536, "Ultra bounded UTF8 boundary token-ID metadata")
                    allowed = boundary.allowed_token_ids(remaining_tokens)
                    if len(allowed) > 65536: raise UltraTemporalPause("Ultra boundary token metadata needs bounded partitioning")
                    ids = generator.allocator.from_cpu(torch.tensor(allowed, dtype=torch.int64), device=generator.device, purpose="Ultra owned boundary token IDs")
                    mask[row].index_fill_(0, ids, True)
            except BaseException as error:
                operation = error
                raise
            finally:
                if lease is not None:
                    try: generator._release(lease)
                    except BaseException as cleanup:
                        if not generator._hold_failed_host_release(lease, operation, cleanup): raise
            logits = logits.masked_fill(~mask, -float("inf"))
        if top_k > 0 and top_k < logits.shape[-1]:
            values, indices = torch.topk(logits, top_k, dim=-1)
            probabilities = F.softmax(values.float(), dim=-1)
            selected = (generator._categorical_top1(probabilities) if accelerated and type(top_k) is int and top_k == 1
                else generator._categorical(probabilities))
            token = indices.gather(-1, selected)
        else:
            probabilities = F.softmax(logits.float(), dim=-1)
            token = selected = generator._categorical(probabilities)
        selected_probability = probabilities.gather(-1, selected)
        from .native_token_sampling import sampling_metrics
        if (accelerated and type(noise) in (int, float) and noise == 0 and type(top_k) is int and top_k in (0, 1)
                and sampling_metrics is _METRIC_ORDINARY and _metric_text_scope(text_boundaries)):
            log_probability, entropy = _owned_metric_readouts(probabilities, selected_probability, sampling_metrics)
        else:
            log_probability, entropy = sampling_metrics(probabilities, selected_probability)
        return token, log_probability, entropy


__all__ = ["UltraDeviceGenerator", "private_generator_for_module", "sample_ultra_token", "device_sampling_scope", "close_device_samplers", "retire_device_sampler"]


