"""Two exact epilogue stages for the existing Standard CPU projection.

The up projection remains the original public call and returns its full FP32
tensor to its pager and any observer. SiLU and multiplication still run only
after that observer and packed-owner retirement have completed.
"""
from __future__ import annotations

from collections import OrderedDict
from contextvars import ContextVar
import gc
import platform
import sys
import threading

import torch
from torch import nn
from torch.nn import functional as F

from . import native_core_paging as _paging, packed_native_kernel as _native
from .execution_instrumentation import python_callbacks_clear
from .operation_auto_registry import PRIVATE_OPERATION
from .packed_collective_hooks import current_packed_derivative_sink, current_packed_row_owner
from .regional_execution import _ACTIVE_REGIONAL
from .trusted_backend_extensions import ordinary_native_observers_qualified


def _qualified_host():
    if (sys.platform != "darwin" or platform.machine() != "arm64"
            or sys.version_info[:3] != (3, 11, 9)):
        return False
    from .execution_compatibility import _darwin_hardware_value
    return _darwin_hardware_value("machdep.cpu.brand_string") == "Apple M1"


TARGET_RUNTIME = _qualified_host()
SUPPORTED = TARGET_RUNTIME
# One warm qualified lane per tested shape; four rows and other widths
# continue through Torch and the unchanged ordinary Standard ABI1.
PACKED_GEOMETRIES = {(256, 768): frozenset((1, 16))}
_SHAPES = frozenset((samples, width, hidden) for (width, hidden), batches in PACKED_GEOMETRIES.items()
    for samples in batches)
_CURRENT = ContextVar("omni_standard_cpu_swiglu_request", default=None)
_MODEL = None
_MODEL_BINDINGS = ()
_HOOKS = ("_forward_pre_hooks", "_forward_hooks", "_backward_pre_hooks", "_backward_hooks")
_GLOBAL_HOOKS = tuple(name for name in vars(nn.modules.module)
    if name.startswith("_global_") and "hook" in name and name != "_global_is_full_backward_hook")


def _bindings(groups):
    return tuple((obj, name, value, getattr(value, "__code__", None))
        for obj, names in groups for name in names if (value := getattr(obj, name, None)) is not None)


_TORCH_BINDINGS = _bindings((
    (torch, ("empty", "empty_like", "cat", "get_default_device", "get_default_dtype", "is_grad_enabled", "is_autocast_enabled")),
        (torch.Tensor, ("chunk", "data_ptr", "__getitem__", "__mul__", "float", "to", "detach", "is_contiguous")),
    (F, ("silu",)), (nn.Module, ("_call_impl", "_wrapped_call_impl", "__call__")),
    (gc, ("get_count", "get_threshold", "isenabled")),
))
_PROFILE_CODES = ()


def bind_original_model(model):
    """Enroll the stock functions at their definition site, before use."""
    global _MODEL, _MODEL_BINDINGS, _PROFILE_CODES
    if _MODEL is not None:
        raise RuntimeError("Standard CPU epilogue is already bound")
    _MODEL = model
    _MODEL_BINDINGS = _bindings((
        (model, ("_packed_ternary_forward", "_quantize_activation_int8", "_native_packed_projection")),
        (model.SwiGLU, ("forward",)),
        (model.PackedAdaptiveBitLinear, ("forward", "packed_forward_weight", "_packed_residency_scope",
            "iter_parallel_connection_records")),
        (model._PackedOnlyTernaryLinear, ("forward",)),
    ))
    _PROFILE_CODES = tuple(code for _, _, _, code in (*_TORCH_BINDINGS, *_MODEL_BINDINGS) if code is not None)


def _live(bindings):
    for owner, name, original, code in bindings:
        current = getattr(owner, name, None)
        if current is not original or getattr(current, "__code__", None) is not code:
            return False
    return True


def _quiet():
    if (not ordinary_native_observers_qualified() or not python_callbacks_clear(_PROFILE_CODES)
            or gc.callbacks or not _live(_TORCH_BINDINGS) or not _live(_MODEL_BINDINGS)):
        return False
    if gc.isenabled() and gc.get_count()[0] + 96 >= gc.get_threshold()[0]:
        return False
    if (torch.is_grad_enabled() or torch.is_inference_mode_enabled() or torch.is_autocast_enabled("cpu")
            or torch.get_default_device().type != "cpu" or torch.get_default_dtype() is not torch.float32
            or torch._C._len_torch_dispatch_stack() or torch._C._len_torch_function_stack()
            or torch._C._are_functorch_transforms_active() or torch.compiler.is_compiling()
            or torch.jit.is_tracing() or torch.jit.is_scripting() or current_packed_derivative_sink() is not None):
        return False
    for name in _GLOBAL_HOOKS:
        value = getattr(nn.modules.module, name, None)
        if type(value) not in (dict, OrderedDict) or value:
            return False
    return True


def _module_clear(module):
    fields = vars(module)
    return (fields.get("training") is False and fields.get("_compiled_call_impl") is None
        and not any(name in fields for name in ("forward", "_call_impl", "_wrapped_call_impl", "__call__"))
        and all(type(fields.get(name)) in (dict, OrderedDict) and not fields[name] for name in _HOOKS))


def _route(owner, pager):
    fields = vars(owner)
    if (type(pager) is not _paging.NativeCorePager or fields.get("_native_core_pager") is not pager
            or "_owned_staged_readout_projection" in fields or "_cooperative_cpu_projection" in fields
            or fields.get("_online_transaction") is not None or PRIVATE_OPERATION.get() or _ACTIVE_REGIONAL.get() is not None
            or owner.has_bias or owner.parallel_connections._by_bucket):
        return False
    policy = pager.shared_resource_policy
    if (policy is None or getattr(policy, "_cooperative_projection_auto", False)
            or getattr(policy, "_cooperative_cpu_winners", False)):
        return False
    manager = getattr(policy, "device_resources", None)
    if manager is None:
        return True
    settings = manager.settings
    return (type(settings) is dict
        and (settings.get("regionalExecution") or {}).get("enabled") is not True
        and not any(entry.get("enabled") is True and str(entry.get("deviceId", "")).startswith("graphnpu:")
            for entry in settings.get("allocations", ())))


class _Request:
    __slots__ = ("up", "pager", "activity", "descriptor", "thread", "token", "raw", "used")

    def __init__(self, up, pager, activity, descriptor):
        self.up, self.pager, self.activity, self.descriptor = up, pager, activity, descriptor
        self.thread, self.token, self.raw, self.used = threading.get_ident(), None, None, False

    def __enter__(self):
        self.token = _CURRENT.set(self)
        return self

    def __exit__(self, kind, value, stack):
        _CURRENT.reset(self.token)
        self.token = None
        if kind is not None:
            self.raw = None

    def activate(self, raw):
        previous, self.raw = self.raw, None
        if (self.token is not None or raw is not previous or not _module_clear(self.up) or not _quiet()
                or type(raw) is not torch.Tensor or raw.dtype is not torch.float32
                or raw.device.type != "cpu" or not raw.is_contiguous() or raw.is_neg() or raw.is_conj()
                or raw.shape != (*self.activity.shape[:-1], self.up.out_features)):
            return None
        samples, width = raw.numel() // raw.shape[-1], raw.shape[-1] // 2
        if (samples, self.up.in_features, width) not in _SHAPES:
            return None
        if self.descriptor[1] is None:
            gate, value = raw.chunk(2, dim=-1)
            activated = F.silu(gate)
            if (type(activated) is not torch.Tensor or activated.device.type != "cpu"
                    or activated.dtype is not torch.float32 or not activated.is_contiguous()
                    or activated.is_neg() or activated.is_conj() or activated.shape != value.shape):
                return activated * value
            try:
                output = torch.empty_like(activated, memory_format=torch.contiguous_format)
            except (MemoryError, torch.OutOfMemoryError):
                return activated * value
            if not _quiet():
                del output
                return activated * value
            multiply = self.descriptor[2]
            status = multiply(activated.data_ptr(), raw.data_ptr(), output.data_ptr(), samples, width)
            if status in (2, 3, 4):
                del output
                return activated * value
            _native._finish(status)
            return output
        try:
            output = torch.empty((*raw.shape[:-1], width), dtype=torch.float32, device="cpu")
        except (MemoryError, torch.OutOfMemoryError):
            return None
        if not _quiet():
            return None
        _, operation, exp = self.descriptor
        status = operation(raw.data_ptr(), output.data_ptr(), samples, width, exp)
        if status in (2, 3):  # Untouched geometry/FP-mode refusal.
            return None
        _native._finish(status)
        return output


def prepare(module, activity):
    if (not SUPPORTED or _MODEL is None or type(module) is not _MODEL.SwiGLU or type(activity) is not torch.Tensor
            or torch.is_grad_enabled() or activity.device.type != "cpu" or activity.dtype is not torch.float32):
        return None
    up = module.up
    if (type(up) is not _MODEL.PackedAdaptiveBitLinear or type(module.down) is not _MODEL.PackedAdaptiveBitLinear
            or activity.ndim < 1 or activity.shape[-1] != up.in_features
            or (activity.numel() // up.in_features, up.in_features, up.out_features // 2) not in _SHAPES
            or up.out_features % 2 or not _module_clear(module) or not _module_clear(up) or not _quiet()):
        return None
    pager = up._native_core_pager
    if not _route(up, pager):
        return None
    get_descriptor = getattr(_native, "standard_cpu_swiglu_descriptor", None)
    descriptor = None if get_descriptor is None else get_descriptor()
    return _Request(up, pager, activity, descriptor) if descriptor is not None else None


def request_for(owner):
    request = _CURRENT.get() if SUPPORTED else None
    return request if request is not None and request.up is owner else None


def maybe_activation(module, hidden):
    from .acceleration import acceleration_enabled
    if not acceleration_enabled():
        return None
    request = prepare(module, hidden)
    if request is None:
        return None
    # From this point on the caller must not replay up, even if either
    # optional native stage declines. This is the same Module/pager call.
    with request:
        raw = module.up(hidden)
    result = request.activate(raw)
    if result is not None:
        return result
    gate, value = raw.chunk(2, dim=-1)
    return F.silu(gate) * value


def maybe_raw(request, activity, quantized, scale, packed, weights, state, owner, in_features, out_features, connection_offset):
    """Already admitted and quantized. A miss continues at the original block loop."""
    if (request is not _CURRENT.get() or request.used or owner is not request.up or activity is not request.activity
            or request.thread != threading.get_ident() or current_packed_row_owner() is not owner
            or connection_offset or owner.has_bias or in_features != owner.in_features or out_features != owner.out_features
            or not _native.is_original_standard_i8_operator(_MODEL.packed_forward_i8)
            or not _route(owner, request.pager) or not _quiet()):
        return None
    request.used = True
    samples, hidden = quantized.shape[0], out_features // 2
    if (samples, in_features, hidden) not in _SHAPES or out_features != 2 * hidden:
        return None
    roles = ((quantized, torch.int8, (samples, in_features)),
        (packed, torch.uint8, (out_features, (in_features + 3) // 4)),
        (state, torch.uint8, (out_features, in_features)))
    if any(type(tensor) is not torch.Tensor or tensor.dtype is not dtype or tensor.shape != shape
            or tensor.device.type != "cpu" or not tensor.is_contiguous() or tensor.is_neg() or tensor.is_conj()
            for tensor, dtype, shape in roles):
        return None
    if any(type(t) is not torch.Tensor or t.dtype is not torch.float32 or t.device.type != "cpu"
            or not t.is_contiguous() or t.is_neg() or t.is_conj() for t in (scale, weights)
            ) or scale.numel() != samples or weights.numel() != 1:
        return None
    # The original per-block int64 tensors and their full concatenation are
    # simultaneously live. The native tiles plus the raw FP32 output are
    # smaller for every qualified shape and use that same existing envelope.
    try:
        raw = torch.empty((*activity.shape[:-1], out_features), dtype=torch.float32, device="cpu")
    except (MemoryError, torch.OutOfMemoryError):
        return None
    if not _route(owner, request.pager) or not _quiet():
        return None
    operation, _, _ = request.descriptor
    status = operation(quantized.data_ptr(), packed.data_ptr(), state.data_ptr(), scale.data_ptr(),
        weights.data_ptr(), None, raw.data_ptr(), samples, in_features, hidden)
    if status in (2, 3):  # Untouched refusal, no duplicate quantizer.
        return None
    _native._finish(status)
    request.raw = raw
    return raw


from .exact_prefix_reuse import register_native_pure_helpers as _register_pure_helpers
_register_pure_helpers(globals())
