"""Independent learned overlap; no top-k, region deletion or learned FP state.

The forward gate is binary sparsemax against an inactive alternative (Martins
and Astudillo, 2016, section 2.4). Its sigmoid surrogate derivative is an
explicit adaptation: gradient-enabled learning evaluates regions densely so
inactive routes can relearn. Inference skips whole experts whose batch gates
are all zero. A route may reactivate on any later input or parameter update.
"""
from __future__ import annotations

import hashlib
from contextvars import ContextVar
from functools import partial
import sys
import threading
from types import ModuleType

import torch


EXPERT_ACTIVATION_POLICY = "independent-binary-sparsemax-sigmoid-surrogate-v1"
# Operational, invocation-local sampling only; no learned state or default
# routing change. The explicit Nap sampler owns and retires this scope.
_ADDITIONAL_EXPERT_SAMPLING = ContextVar("omni_additional_expert_sampling", default=None)

_SUPPORT_TRACE, _SUPPORT_PROFILE = sys.gettrace, sys.getprofile
_support_trace, _support_profile = partial(_SUPPORT_TRACE), partial(_SUPPORT_PROFILE)
_MPS_SUPPORT_RUNTIME = (sys.platform == "darwin" and sys.implementation.name == "cpython"
    and sys.version_info[:2] == (3, 11)
    and type(_SUPPORT_TRACE) is type(len) and _SUPPORT_TRACE.__self__ is sys
    and type(_SUPPORT_PROFILE) is type(len) and _SUPPORT_PROFILE.__self__ is sys)
_SUPPORT_STACK = tuple((name, getattr(torch._C, name, None)) for name in (
    "_len_torch_dispatch_stack", "_get_dispatch_stack_at",
    "_len_torch_function_stack", "_get_function_stack_at"))
_SUPPORT_READ = tuple((name, getattr(torch.Tensor, name)) for name in ("to", "contiguous", "numpy", "__getitem__"))
_SUPPORT_MODULE = (__package__ + ".ultra_device_activity") if __package__ else None
_PROMPT_ADDCMUL = torch.addcmul


def _support_modes_clear(activity, factory):
    return (activity._phase is None and activity.thread == threading.get_ident()
        and activity._factories is factory and factory.activity is activity
        and not any(fn is None or getattr(torch._C, name, None) is not fn for name, fn in _SUPPORT_STACK)
        and not any(getattr(torch.Tensor, name) is not fn for name, fn in _SUPPORT_READ)
        and getattr(sys, "monitoring", None) is None
        and _SUPPORT_STACK[0][1]() == 1 and _SUPPORT_STACK[1][1](0) is activity
        and _SUPPORT_STACK[2][1]() == 1 and _SUPPORT_STACK[3][1](0) is factory)


class _SupportRamReceipt:
    """Only unused promises can be released; a materialized prefix stays charged."""
    __slots__ = ("lease", "bytes")

    def __init__(self):
        self.lease, self.bytes = None, 0

    def release(self):
        if self.bytes:
            self.lease.mark_allocated(self.bytes)
        else:
            self.lease.release()


def _support_sections(batch, count, limit):
    if count <= limit:
        rows = limit // count
        for start in range(0, batch, rows):
            yield start, min(batch, start + rows), 0, count
    else:
        for row in range(batch):
            for start in range(0, count, limit):
                yield row, row + 1, start, min(count, start + limit)


def _checked_support_bytes(cpu, size):
    raw = cpu.contiguous().numpy().tobytes()
    if type(raw) is not bytes or len(raw) != size or raw.count(0) + raw.count(1) != size:
        raise RuntimeError("Ultra expert support lost its bounded byte inventory")
    return raw


def _support_scope_current(activity, factory, allocator, current_device_activity):
    return (sys.gettrace is _SUPPORT_TRACE and sys.getprofile is _SUPPORT_PROFILE
        and _support_trace() is None and _support_profile() is None
        and current_device_activity() is activity and activity.allocator is allocator
        and _support_modes_clear(activity, factory))


def _owned_mps_expert_support(activity, mask, check_cancelled=None):
    """Read the already-required row-major mask once, not a dynamic GPU index list."""
    from .acceleration import acceleration_enabled
    if not acceleration_enabled(): return None
    from .ultra_device_activity import UltraDeviceActivity, _Factories, _MAX_READBACK_BYTES, current_device_activity
    from .ultra_device_resources import UltraDeviceCustodyError
    if (type(activity) is not UltraDeviceActivity or current_device_activity() is not activity
            or type(mask) is not torch.Tensor):
        return None
    factory = activity._factories
    if type(factory) is not _Factories or not _support_modes_clear(activity, factory):
        return None
    if mask.device.type != "mps" or mask.dtype is not torch.bool or mask.ndim != 2:
        return None
    batch, count = mask.shape
    size = batch * count
    allocator = activity.allocator
    if not allocator.owns_storage(mask):
        return None
    if not size:
        return (), hashlib.sha256(b"").hexdigest()
    # Bound the temporary CPU view/bytes and the normal ordered Python index
    # receipt using the existing owner's actual RAM policy.
    scratch = 16384 + min(size, _MAX_READBACK_BYTES) * 3 + count * 64
    receipt = _SupportRamReceipt()  # Have cleanup custody before requesting the lease.
    with allocator.read_fence((mask,)) as (source,):
        with activity._operation("expert-support-host-admission"), activity._reactivate():
            receipt.lease = allocator.policy.reserve_ram(scratch, "Ultra bounded expert support metadata")
        operation = None
        accounted = False
        accounting_attempted = False
        try:
            # A real resource callback may have installed an observer while
            # this lease was issued. Decline before touching the readback and
            # retire the lease before the caller takes its literal path.
            if not _support_scope_current(activity, factory, allocator, current_device_activity):
                return None
            if size <= _MAX_READBACK_BYTES:
                receipt.bytes = 8192 + size * 2
                raw = _checked_support_bytes(mask.to(device="cpu", dtype=torch.uint8), size)
                active = (tuple(index for index, flag in enumerate(raw) if flag) if batch == 1 else
                    tuple(index for index in range(count) if any(raw[index::count])))
                digest = hashlib.sha256(raw).hexdigest()
            else:
                receipt.bytes = 8192 + count
                support = bytearray(count)
                sha = hashlib.sha256()
                for r0, r1, c0, c1 in _support_sections(batch, count, _MAX_READBACK_BYTES):
                    if check_cancelled is not None: check_cancelled()
                    if not _support_scope_current(activity, factory, allocator, current_device_activity):
                        return None
                    if not allocator.storage_frozen(source):
                        raise RuntimeError("Ultra expert support lost its held source")
                    part = source[r0:r1, c0:c1]
                    if not _support_scope_current(activity, factory, allocator, current_device_activity):
                        return None
                    block = (r1 - r0) * (c1 - c0)
                    receipt.bytes = max(receipt.bytes, 8192 + count + block * 2)
                    cpu = part.to(device="cpu", dtype=torch.uint8, memory_format=torch.contiguous_format)
                    if not _support_scope_current(activity, factory, allocator, current_device_activity):
                        return None
                    raw = _checked_support_bytes(cpu, block)
                    sha.update(raw)
                    if r1 - r0 == 1:
                        for index, flag in enumerate(raw, c0):
                            if flag: support[index] = 1
                    else:
                        for index in range(count):
                            if any(raw[index::count]): support[index] = 1
                    del part, cpu, raw  # Only one owned CPU byte window at a time.
                if check_cancelled is not None: check_cancelled()
                if not _support_scope_current(activity, factory, allocator, current_device_activity):
                    return None
                active = tuple(index for index, flag in enumerate(support) if flag)
                digest = sha.hexdigest()
            receipt.bytes += len(active) * 48
            with activity._operation("expert-support-host-accounting"), activity._reactivate():
                accounting_attempted = True
                receipt.release()
            accounted = True
            return active, digest
        except BaseException as error:
            operation = error
            if accounting_attempted and not accounted:
                # Do not cancel or immediately repeat an ambiguous original
                # mark. The allocator will retry this exact receipt and bytes.
                with allocator._lock: allocator._retired_ram.append(receipt)
                try: error.retirement_owner = allocator
                except BaseException: pass
            raise
        finally:
            # A committed RAM receipt is absorbed only by a later valid
            # residency sample, just like other CPU admission leases.
            if not accounted and not accounting_attempted:
                try:
                    with activity._operation("expert-support-host-retirement"), activity._reactivate():
                        receipt.release()
                except BaseException as cleanup:
                    with allocator._lock: allocator._retired_ram.append(receipt)
                    if operation is None:
                        raise UltraDeviceCustodyError(allocator, 1, operation_error=cleanup) from cleanup
                    try: operation.cleanup_error, operation.retirement_owner = cleanup, allocator
                    except BaseException: pass


def _prompt_prefix_fusion(hidden, running, mask, tokens):
    if (not __package__ or type(hidden) is not torch.Tensor or type(running) is not torch.Tensor
            or type(mask) is not torch.Tensor or mask.dtype != torch.bool or mask.shape != hidden.shape[:2]
            or tokens < 16 or hidden.device.type != "cpu" or running.device != hidden.device
            or running.shape != (hidden.shape[0], hidden.shape[2])
            or hidden.dtype != torch.float32 or running.dtype != hidden.dtype
            or hidden.is_neg() or running.is_neg() or torch.is_grad_enabled()
            or torch.addcmul is not _PROMPT_ADDCMUL or sys.gettrace() is not None or sys.getprofile() is not None):
        return False
    from .acceleration import acceleration_enabled
    if not acceleration_enabled(): return False
    from .exact_prefix_reuse import _autocast_active, _modes_clear
    from .trusted_backend_extensions import ordinary_native_observers_qualified
    return (ordinary_native_observers_qualified() and _modes_clear() and not _autocast_active()
        and torch.autograd.forward_ad._current_level < 0)


def causal_expert_sequence(decoder, hidden, *, attention_mask=None, previous_sum=None, previous_count=0):
    """Share causal-prefix arithmetic, keeping the original expert router.

    Standard and Ultra retain their own activity/learning owners. This helper
    creates neither an expert nor a new gate and does not change ordinary
    decoder dispatch; only their existing causal adapters call it.
    """
    if not decoder.experts:
        return decoder._apply_experts(hidden, attention_mask=attention_mask)
    batch, tokens, width = hidden.shape
    mask = (torch.ones((batch, tokens), device=hidden.device, dtype=torch.bool)
        if attention_mask is None else attention_mask.to(device=hidden.device, dtype=torch.bool))
    running = hidden.new_zeros((batch, width)) if previous_sum is None else previous_sum
    counts = hidden.new_full((batch, 1), float(previous_count))
    fused = _prompt_prefix_fusion(hidden, running, mask, tokens)
    outputs, routes = [], []
    for column in range(tokens):
        valid = mask[:, column:column + 1].to(hidden.dtype)
        row = hidden[:, column]
        # As in TensorFold's fused recurrent prompt scan, merge adjacent
        # operations without moving any token boundary. This uses Omni's
        # actual binary validity mask: multiplying by 0 or 1 adds no finite
        # rounding boundary to this accumulation. No parallel prefix sum.
        running = _PROMPT_ADDCMUL(running, row, valid) if fused else running + row * valid
        counts = counts + valid
        value, route = decoder._apply_experts(hidden[:, column:column + 1], pooled_hidden=running / counts.clamp_min(1))
        outputs.append(value)
        if route is not None: routes.append(route)
    return torch.cat(outputs, dim=1), None if not routes else torch.stack(routes, dim=1)


def overlapping_expert_gates(logits):
    if logits.ndim != 2 or not logits.is_floating_point() or not bool(torch.isfinite(logits).all()):
        raise ValueError("expert route logits must be a finite floating batch matrix")
    sparse = ((logits + 1.0) * 0.5).clamp(0.0, 1.0)
    if torch.is_grad_enabled():
        smooth = torch.sigmoid(logits)
        # Parenthesized subtraction is exactly zero in the forward pass. This
        # keeps hard zeros exact while carrying only the surrogate derivative.
        return sparse.detach() + (smooth - smooth.detach())
    return sparse


def expert_activation_selection(routing, *, gradient_enabled, check_cancelled=None):
    """Return ordered execution indices and exact support identity, not scores.

    No fixed expert count is selected. During learning all regions are evaluated
    for the surrogate gradient; inference executes the union of active rows.
    The mask hash is operational state, never a learned routing parameter.
    """
    if type(gradient_enabled) is not bool:
        raise ValueError("expert activation learning state must be a boolean")
    if routing.ndim != 2 or not bool(torch.isfinite(routing).all()) or bool((routing < 0).any()):
        raise ValueError("expert routing requires finite nonnegative batch gates")
    if gradient_enabled:
        # Learning never qualifies a parallel sparse pass. Avoid an unused
        # device-to-host support transfer on every gradient-enabled forward.
        return tuple(range(int(routing.shape[1]))), (EXPERT_ACTIVATION_POLICY, tuple(routing.shape), "dense-gradient", True)
    mask = routing.detach().gt(0)
    if (_MPS_SUPPORT_RUNTIME and _SUPPORT_MODULE in sys.modules
            and sys.gettrace is _SUPPORT_TRACE and sys.getprofile is _SUPPORT_PROFILE
            and _support_trace() is None and _support_profile() is None):
        module = sys.modules.get(_SUPPORT_MODULE)
        fields = vars(module) if type(module) is ModuleType else {}
        scope = fields.get("_DIRECT_ACTIVITY_ACTIVE_CONTEXT")
        activity = scope.get() if type(scope) is ContextVar and fields.get("_ACTIVE") is scope else None
        support = _owned_mps_expert_support(activity, mask, check_cancelled) if activity is not None else None
        if support is not None:
            active, digest = support
            return active, (EXPERT_ACTIVATION_POLICY, tuple(routing.shape), digest, False)
    active = tuple(
        int(index) for index in torch.nonzero(mask.any(dim=0), as_tuple=False).reshape(-1).tolist()
    )
    identity = (EXPERT_ACTIVATION_POLICY, tuple(routing.shape),
        hashlib.sha256(mask.to(device="cpu", dtype=torch.uint8).contiguous().numpy().tobytes()).hexdigest(),
        bool(gradient_enabled))
    return active, identity
