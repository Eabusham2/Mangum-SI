"""Share one Metal Q/K launch over two strided views of the original QKV.

TensorFold's LFM3 Q/K batching (#3079) shares dispatch while each lane keeps
its original rows/phase. Here the two lanes are this owner's Q and K, with
Omni's existing cosine/sine sources and separately rounded FP32 arithmetic.
"""
from functools import lru_cache
import gc

import torch

from .exact_prefix_reuse import _autocast_active, _modes_clear
from .execution_instrumentation import python_callbacks_clear
from .metal_compile_mode import witnessed_safe_metal_compile
from .standard_metal_residual_rms import _qualified_host
from .trusted_backend_extensions import ordinary_native_observers_qualified


_HEADS = frozenset({(4, 64), (12, 56), (16, 64), (32, 128)})
_TOKENS = frozenset({1, 32, 128})
_TORCH = (torch.stack, torch.empty, torch.Tensor.__getitem__, torch.Tensor.__mul__,
          torch.Tensor.__add__, torch.Tensor.__sub__, torch.Tensor.flatten)
_SOURCE = """
#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)
kernel void rotate_pair(device const float *q, device const float *k,
                        device const float *cosine, device const float *sine,
                        device float *q_out, device float *k_out,
                        constant uint &width, constant uint &heads, constant uint &sequence,
                        uint i [[thread_position_in_grid]]) {
    const uint pairs = width / 2;
    const uint pair = i % pairs, row = (i / pairs) % sequence, head = i / (sequence * pairs);
    const uint at = 3 * row * heads * width + head * width + 2 * pair;
    const uint phase = row * pairs + pair;
    const float c = cosine[phase], s = sine[phase];
    const float q0 = q[at], q1 = q[at + 1], k0 = k[at], k1 = k[at + 1];
    q_out[2 * i] = q0 * c - q1 * s;
    q_out[2 * i + 1] = q0 * s + q1 * c;
    k_out[2 * i] = k0 * c - k1 * s;
    k_out[2 * i + 1] = k0 * s + k1 * c;
}
"""


@lru_cache(maxsize=1)
def _library():
    return torch.mps.compile_shader(_SOURCE)


def maybe_rotate_pair(query, key, cosine, sine, original):
    from .acceleration import acceleration_enabled
    if not acceleration_enabled():
        return None
    if (type(query) is not torch.Tensor or query.device.type != "mps" or query.dtype != torch.float32
            or query.ndim != 4 or query.shape[0] != 1):
        return None
    _, heads, sequence, width = query.shape
    row = 3 * heads * width
    if ((heads, width) not in _HEADS or sequence not in _TOKENS or not _qualified_host()
            or not witnessed_safe_metal_compile() or not ordinary_native_observers_qualified()
            or gc.callbacks or not python_callbacks_clear((original.__code__,))
            or not _modes_clear() or _autocast_active() or torch.is_autocast_enabled("mps")
            or torch.is_grad_enabled() or torch.autograd.forward_ad._current_level >= 0
            or torch.autograd._profiler_enabled() or torch.compiler.is_compiling()
            or torch.jit.is_scripting() or torch.jit.is_tracing()
            or (torch.stack, torch.empty, torch.Tensor.__getitem__, torch.Tensor.__mul__,
                torch.Tensor.__add__, torch.Tensor.__sub__, torch.Tensor.flatten) != _TORCH
            or any(type(value) is not torch.Tensor or value.device != query.device or value.dtype != query.dtype
                   or value.is_conj() or value.is_neg() or value.requires_grad
                   for value in (query, key, cosine, sine))
            or key.shape != query.shape
            # Singleton batch/token strides may legitimately differ after
            # view(). The shader never walks either singleton coordinate.
            or any(value.stride(1) != width or value.stride(3) != 1
                   or (sequence > 1 and value.stride(2) != row) for value in (query, key))
            or any(value.shape != (1, 1, sequence, width // 2) or not value.is_contiguous()
                   for value in (cosine, sine))):
        return None
    shader = _library()
    q_out, k_out = (torch.empty(query.shape, device=query.device, dtype=query.dtype) for _ in range(2))
    shader.rotate_pair(query, key, cosine, sine, q_out, k_out, width, heads, sequence, threads=query.numel() // 2)
    return q_out, k_out
