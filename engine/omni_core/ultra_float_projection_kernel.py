"""Same-order Ultra FP32 rate projection with grouped integer decoding.

No activity conversion, matrix-multiply reduction, extra output allocation or
learned-state change. Unknown compile/math/dispatch provenance stays ordinary.
Only pure same-owner kernel variants can be measured in the existing output.
"""
from __future__ import annotations

from collections import OrderedDict
import threading
import time

import torch

from .metal_compile_mode import witnessed_safe_metal_compile
from .metal_packed_i8_matrix import (_calibrate_variant, _calibration_output_check,
    _require_calibrated_output_delivery, _safe_to_calibrate, _tensor_frontier)

GROUPED_FLOAT_SHADER_SHA256 = "fbc2370ab4d041f33e2d2af70c82b1bf021c1af24b2c27aadf5d3f1dfba56650"
_PREFERENCES, _LOCK, _CALIBRATING = OrderedDict(), threading.Lock(), False
_TTL_NS, _BUDGET_NS = 300_000_000_000, 250_000_000


def _owned_dispatch(values):
    from torch.utils._python_dispatch import _get_current_dispatch_mode_stack
    from torch.overrides import _get_current_function_mode_stack
    dispatch, functions = _get_current_dispatch_mode_stack(), _get_current_function_mode_stack()
    if not dispatch and not functions: return True
    from .ultra_device_activity import UltraDeviceActivity, current_device_activity
    activity = current_device_activity()
    return (type(activity) is UltraDeviceActivity and dispatch == [activity] and functions == [activity._factories]
        and activity._phase is None and all(activity.allocator.owns_storage(value) for value in values))


def maybe_grouped_float_forward(output, incoming, signs, strengths, shape, *, columns, rows, samples,
                                 library, library_source_sha, grouped_source_known, reserve_calibration_ram=None):
    """Return True only when the existing output was supplied by this seam."""
    from .acceleration import acceleration_enabled
    if not acceleration_enabled() or not witnessed_safe_metal_compile(): return False
    values = (output, incoming, signs, strengths, shape)
    if any(type(value) is not torch.Tensor for value in values) or not _owned_dispatch(values): return False
    if (torch.jit.is_tracing() or torch.jit.is_scripting() or torch.compiler.is_compiling()
            or torch._C._are_functorch_transforms_active()
            or any(torch._is_functional_tensor(value) for value in values)):
        return False
    if (not grouped_source_known or type(library_source_sha) is not str or len(library_source_sha) != 64
            or any(value.device.type != "mps" or value.device != incoming.device or not value.is_contiguous()
                   or value.is_conj() or value.is_neg() for value in values)
            or output.dtype != torch.float32 or incoming.dtype != torch.float32
            or signs.dtype != torch.uint8 or strengths.dtype != torch.uint8 or shape.dtype != torch.int32
            or tuple(incoming.shape) != (samples, columns) or tuple(output.shape) != (samples, rows)
            or signs.numel() != rows * ((columns * 2 + 7) // 8)
            or strengths.numel() != rows * ((columns * 5 + 7) // 8) or shape.numel() != 3
            or columns < 16 or samples * rows < 128 or samples * rows * columns > 16 * 1024 * 1024):
        return False
    if any(output.untyped_storage().data_ptr() == value.untyped_storage().data_ptr() for value in values[1:]):
        return False
    candidate = getattr(library, "ultra26_forward_f32_grouped", None)
    if candidate is None: return False
    ordinary_kernel = library.ultra26_forward_f32
    def ordinary(): ordinary_kernel(output, incoming, signs, strengths, shape, threads=samples * rows)
    def grouped(): candidate(output, incoming, signs, strengths, shape, threads=samples * rows)
    key = (str(incoming.device), str(torch.__version__), library_source_sha, id(library), samples, rows, columns)
    now = time.perf_counter_ns()
    global _CALIBRATING
    with _LOCK:
        entry = _PREFERENCES.pop(key, None)
        if entry is not None and now < entry[1]:
            _PREFERENCES[key] = entry
            preferred = entry[0]
        elif _CALIBRATING: return False
        else:
            preferred = None
            _CALIBRATING = True
    if preferred is False: return False
    if preferred is True:
        grouped()
        return True
    try:
        if not callable(reserve_calibration_ram) or not _safe_to_calibrate(): return False
        try: before = tuple(_tensor_frontier(value) for value in values)
        except NotImplementedError: return False
        def unchanged(): return before == tuple(_tensor_frontier(value) for value in values)
        remaining = _BUDGET_NS - (time.perf_counter_ns() - now)
        if remaining <= 0: return False
        with _calibration_output_check(output, reserve_calibration_ram) as verify_output:
            if verify_output is None: return False
            remaining = _BUDGET_NS - (time.perf_counter_ns() - now)
            if remaining <= 0: return False
            winner, ready = _calibrate_variant(ordinary, grouped, unchanged,
                lambda: witnessed_safe_metal_compile() and _safe_to_calibrate(), budget_ns=remaining,
                verify_output=verify_output)
            final_frontier = _tensor_frontier(output) if ready else None
        if ready:
            decided_at = (time.perf_counter_ns()
                if winner is not None and witnessed_safe_metal_compile() and _safe_to_calibrate() else None)
            _require_calibrated_output_delivery(unchanged, output, final_frontier)
        if ready and decided_at is not None:
            if decided_at - now < _BUDGET_NS:
                with _LOCK:
                    _PREFERENCES[key] = (winner, decided_at + _TTL_NS)
                    while len(_PREFERENCES) > 64: _PREFERENCES.popitem(last=False)
        return ready
    finally:
        with _LOCK: _CALIBRATING = False

from .exact_prefix_reuse import register_native_pure_helpers as _register_direct_native_helpers
_register_direct_native_helpers(globals())
