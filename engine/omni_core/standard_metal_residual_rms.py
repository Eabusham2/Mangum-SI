"""Exact Standard residual/RMS epilogue for qualified Apple M1 shapes.

TensorFold's add_norm_xs retains the rounded residual alongside the norm.
Omni keeps that structure, but not TensorFold's BF16 reductions or FMA. The
stock FP32 mean, inverse RMS, and packed gain read are still the authority.
"""
from functools import lru_cache
import gc
import platform
import sys

import torch

from .exact_prefix_reuse import _autocast_active, _global_hooks_clear, _modes_clear
from .execution_instrumentation import python_callbacks_clear
from .metal_compile_mode import witnessed_safe_metal_compile
from .trusted_backend_extensions import ordinary_native_observers_qualified


# Single-token geometry was slower once the real gain and guards were counted.
_SHAPES = frozenset({(128, 4096)})
_ORIGINAL = None
_TORCH = (torch.empty_like, torch.rsqrt, torch.Tensor.__add__, torch.Tensor.__mul__,
          torch.Tensor.float, torch.Tensor.pow, torch.Tensor.mean, torch.Tensor.to)
_SOURCE = """
#include <metal_stdlib>
using namespace metal;
kernel void add_square(device const float *left, device const float *right,
                       device float *residual, device float *square,
                       constant float &power, uint i [[thread_position_in_grid]]) {
    const float rounded = left[i] + right[i];
    residual[i] = rounded;
    // Torch MPS pow(2) is not bit-equivalent to multiplying x by x.
    square[i] = metal::precise::pow(rounded, power);
}
kernel void normalized_gain(device const float *residual, device const float *inverse,
                            device const float *delta, device float *output,
                            constant uint &width, uint i [[thread_position_in_grid]]) {
    const float normalized = residual[i] * inverse[i / width];
    output[i] = normalized * (1.0f + delta[i % width]);
}
"""


def bind_original_norm(cls):
    global _ORIGINAL
    _ORIGINAL = cls, cls.forward, cls.forward.__code__


@lru_cache(maxsize=1)
def _qualified_host():
    if (sys.platform != "darwin" or platform.machine() != "arm64" or platform.mac_ver()[0] != "26.3"
            or sys.version_info[:3] != (3, 11, 9)):
        return False
    from .execution_compatibility import _darwin_hardware_value
    return _darwin_hardware_value("machdep.cpu.brand_string") == "Apple M1"


@lru_cache(maxsize=1)
def _library():
    return torch.mps.compile_shader(_SOURCE)


def _quiet(norm):
    cls, method, code = _ORIGINAL
    return (witnessed_safe_metal_compile() and type(norm) is cls
        and getattr(norm.forward, "__func__", None) is method and method.__code__ is code
        and type(norm.eps) is float and norm.eps == 1e-6 and not norm.training and norm._compiled_call_impl is None
        and not any(getattr(norm, name, None) for name in
            ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks", "_backward_pre_hooks"))
        and _global_hooks_clear() and ordinary_native_observers_qualified() and not gc.callbacks
        and python_callbacks_clear((code,)) and _modes_clear() and not _autocast_active()
        and not torch.is_autocast_enabled("mps") and not torch.is_grad_enabled()
        and torch.autograd.forward_ad._current_level < 0 and not torch.autograd._profiler_enabled()
        and not torch.jit.is_scripting() and not torch.jit.is_tracing() and not torch.compiler.is_compiling()
        and (torch.empty_like, torch.rsqrt, torch.Tensor.__add__, torch.Tensor.__mul__,
            torch.Tensor.float, torch.Tensor.pow, torch.Tensor.mean, torch.Tensor.to) == _TORCH)


def maybe_residual_rms(norm, left, right):
    from .acceleration import acceleration_enabled
    if not acceleration_enabled():
        return None
    if (type(left) is not torch.Tensor or left.device.type != "mps" or left.dtype != torch.float32
            or type(right) is not torch.Tensor or right.device != left.device or right.dtype != left.dtype
            or left.shape != right.shape or not left.ndim or not (width := left.shape[-1])
            or (left.numel() // width, width) not in _SHAPES
            or any(not value.is_contiguous() or value.is_conj() or value.is_neg() or value.requires_grad
                for value in (left, right))
            or _ORIGINAL is None or not _qualified_host() or not _quiet(norm)):
        return None
    shader = _library()
    residual, square = torch.empty_like(left), torch.empty_like(left)
    shader.add_square(left, right, residual, square, 2.0, threads=left.numel())
    inverse = torch.rsqrt(square.mean(dim=-1, keepdim=True) + norm.eps)
    del square
    # No shadow learned data: use the same owner's existing read once, after
    # the residual and inverse RMS were produced, just like RMSNorm.forward.
    delta = norm.scale_delta(norm._gain_index.to(device=residual.device)).squeeze(0).to(dtype=residual.dtype)
    if (type(delta) is not torch.Tensor or delta.device != left.device or delta.shape != (width,)
            or not delta.is_contiguous() or delta.is_conj() or delta.is_neg() or not _quiet(norm)):
        return residual, (residual * inverse) * (1.0 + delta)
    output = torch.empty_like(left)
    shader.normalized_gain(residual, inverse, delta, output, width, threads=left.numel())
    return residual, output
