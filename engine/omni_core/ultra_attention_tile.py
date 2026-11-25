"""Share only the device admission for an existing B1 attention tile."""

import gc

import torch

from .offload import NeuralStateResourcePause
from .ultra_device_sampling import _METRIC_PHASE, _METRIC_TABLE, _bounded_sampler_stage, _metric_dispatch_is_stock, _metric_quiet
from .ultra_device_resources import UltraDeviceCustodyError, _RefusedDeviceOutputs


_TENSOR = torch.Tensor
_MAXIMUM = torch.maximum
_METHODS = ("amax", "__sub__", "exp", "__mul__", "sum", "__add__")
_DESCRIPTORS = tuple(vars(torch._C.TensorBase).get(name) for name in _METHODS)
_ATEN = (
    ("aten::amax", "RegisterMPS_0.cpp:12227 [kernel]", "VariableType_1.cpp:17226"),
    ("aten::maximum", "RegisterMPS_0.cpp:29953 [kernel]", "VariableType_1.cpp:17226"),
    ("aten::sub.Tensor", "RegisterMPS_0.cpp:19190 [kernel]", "VariableType_4.cpp:19698"),
    ("aten::exp", "RegisterMPS_0.cpp:8192 [kernel]", "VariableType_2.cpp:20339"),
    ("aten::mul.Tensor", "RegisterMPS_0.cpp:13204 [kernel]", "VariableType_0.cpp:18396"),
    ("aten::sum.dim_IntList", "RegisterMPS_0.cpp:16998 [kernel]", "VariableType_2.cpp:20339"),
    ("aten::add.Tensor", "RegisterMPS_0.cpp:1642 [kernel]", "VariableType_2.cpp:20339"),
)
_GC_COUNT, _GC_THRESHOLD = gc.get_count, gc.get_threshold
_MATMUL, _AUTOCAST_QUERY = torch.matmul, torch.is_autocast_enabled
_NAMES = vars(torch._C.TensorBase).get("names")
_MATRIX_KEYS = ("MPS:", "Meta:", "AutogradMPS:", "AutogradMeta:", "AutocastMPS:", "BackendSelect:")
_AUTOGRAD3 = "/torch/csrc/autograd/generated/VariableType_3.cpp:19895 [autograd kernel]"
_AUTOGRAD4 = "/torch/csrc/autograd/generated/VariableType_4.cpp:19698 [autograd kernel]"
_AUTOCAST = "/aten/src/ATen/autocast_mode.cpp:213 [kernel]"
_AUTOCAST_FALLBACK = "/aten/src/ATen/autocast_mode.cpp:209 [backend fallback]"
_SELECT = "/aten/src/ATen/core/BackendSelectFallbackKernel.cpp:3 [backend fallback]"
_MATH = "/build/aten/src/ATen/RegisterCompositeImplicitAutograd_0.cpp:6406 [math kernel]"
_RESHAPE = "/build/aten/src/ATen/RegisterCompositeImplicitAutograd_0.cpp:7760 [math kernel]"
_EXPAND = "/build/aten/src/ATen/RegisterCompositeExplicitAutograd_0.cpp:4993 [default backend kernel]"
_STOCK_META = "/torch/_meta_registrations.py:51 [kernel]"
_MATRIX_REGISTRATIONS = (
    ("aten::matmul", (_MATH, _MATH, _MATH, _MATH, _AUTOCAST, _SELECT)),
    ("aten::bmm", ("/build/aten/src/ATen/RegisterMPS_0.cpp:4420 [kernel]", _STOCK_META,
        _AUTOGRAD3, _AUTOGRAD3, _AUTOCAST, _SELECT)),
    ("aten::expand", (_EXPAND, _EXPAND, _AUTOGRAD3, _AUTOGRAD3, _AUTOCAST_FALLBACK, _SELECT)),
    ("aten::view", ("/build/aten/src/ATen/RegisterMPS_0.cpp:19739 [kernel]",
        "/build/aten/src/ATen/RegisterMeta_0.cpp:14349 [kernel]", _AUTOGRAD3, _AUTOGRAD3, _AUTOCAST_FALLBACK, _SELECT)),
    ("aten::reshape", (_RESHAPE, _RESHAPE, _RESHAPE, _RESHAPE, _AUTOCAST_FALLBACK, _SELECT)),
    ("aten::_reshape_alias", ("/build/aten/src/ATen/RegisterMPS_0.cpp:13970 [kernel]",
        "/build/aten/src/ATen/RegisterMeta_0.cpp:9927 [kernel]", _AUTOGRAD3, _AUTOGRAD3, _AUTOCAST_FALLBACK, _SELECT)),
    ("aten::_unsafe_view", ("/build/aten/src/ATen/RegisterCompositeExplicitAutograd_0.cpp:11660 [default backend kernel]",
        _STOCK_META, _AUTOGRAD4, _AUTOGRAD4, _AUTOCAST_FALLBACK, _SELECT)),
)
# Query window, heads, head width, from existing native model geometries.
ATTENTION_GEOMETRIES = frozenset(((1, 8, 64), (1, 4, 16), (1, 8, 32), (1, 8, 48),
    (1, 16, 64), (1, 16, 128), (4, 8, 64), (8, 8, 32), (8, 16, 64), (16, 8, 32), (32, 16, 64)))


def _quiet(activity, *, inside=False):
    if (torch.maximum is not _MAXIMUM or torch.Tensor is not _TENSOR
            or gc.get_count is not _GC_COUNT or gc.get_threshold is not _GC_THRESHOLD
            or _GC_THRESHOLD()[0] - _GC_COUNT()[0] < 128
            or not all(expected is not None and getattr(_TENSOR, name) is expected
                       for name, expected in zip(_METHODS, _DESCRIPTORS))
            or not _metric_quiet(activity, inside=inside) or not _metric_dispatch_is_stock(_ATEN)):
        return False
    # This optional grouped admission may not request a larger user grant.
    settings = activity.allocator.manager.settings
    return not any(entry.get("autoIncrease") for entry in settings["allocations"]
                   if entry.get("deviceId") in {"ram:system", "mps:0"})


def _stock_matrix_view_chain():
    if (_METRIC_TABLE is None or torch._C._dispatch_dump_table is not _METRIC_TABLE
            or torch.matmul is not _MATMUL or torch.is_autocast_enabled is not _AUTOCAST_QUERY
            or _NAMES is None or _TENSOR.names is not _NAMES
            or _AUTOCAST_QUERY("mps")):
        return False
    for operation, suffixes in _MATRIX_REGISTRATIONS:
        rows = _METRIC_TABLE(operation).splitlines()
        if not all(any(row.startswith(key + " ") and row.endswith(suffix) for row in rows)
                   for key, suffix in zip(_MATRIX_KEYS, suffixes)):
            return False
    return True


def maybe_value_accumulation(activity, correction, numerator, weights, value, drop):
    """Group custody of the four original FP32 results in a resident B1 tile."""
    # No multiply, rounding, or sum is removed. The measured matrix layouts
    # fold only the singleton batch dimension: all of matmul's pre/post bmm
    # expand/view operations alias native storage rather than allocate copies.
    if type(drop) is not float or drop != 1.0 or not _quiet(activity) or not _stock_matrix_view_chain():
        return None
    operands = correction, numerator, weights, value
    allocator = activity.allocator

    def owns_original_layouts():
        return (all(type(x) is _TENSOR and x.device.type == "mps" and x.dtype is torch.float32
                and x.layout is torch.strided and x.names == (None, None, None, None)
                and not x.requires_grad and not x.is_conj() and not x.is_neg() and allocator.owns_storage(x) for x in operands)
            and all(x.is_contiguous() for x in operands[:3])
            and correction.shape == (1, 8, 1, 1) and numerator.shape == (1, 8, 1, 64)
            and weights.shape == (1, 8, 1, 256) and value.shape == (1, 8, 256, 64)
            and value.stride()[-3:] in ((64, 512, 1), (16384, 64, 1)))

    if not owns_original_layouts():
        return None
    decayed = [None]

    def decay(_):
        result = correction * numerator
        decayed[0] = result
        return result

    return _bounded_sampler_stage(activity, numerator, (2048, 8192, 2048, 2048),
        (decay, lambda _: weights * drop, lambda scaled: torch.matmul(scaled, value),
         lambda weighted: decayed[0] + weighted), "attention numerator intermediates",
        additional_witness=lambda: (_quiet(activity, inside=True) and _stock_matrix_view_chain() and owns_original_layouts()))


class _TileDeclined(Exception):
    pass


def maybe_online_statistics(activity, maximum, mass, scores):
    """Run the same rounded MPS operations in the same order inside one grant.

    TensorFold's shared-dispatch design retains each row's arithmetic. At
    this boundary we likewise group only the admission: the K/V reads, score,
    mask, dropout, numerator, and next tile stay at their literal call sites.
    """
    if not _quiet(activity):
        return None
    operands = (maximum, mass, scores)
    if (type(scores) is not _TENSOR or scores.ndim != 4 or scores.device.type != "mps"
            or scores.shape[0] != 1 or scores.shape[1] not in (4, 8, 16)
            or scores.shape[2] not in (1, 4, 8, 16, 32)
            or not 1 <= scores.shape[-1] <= 256
            or any(type(x) is not _TENSOR or x.dtype is not torch.float32 or x.device != scores.device
                   or x.requires_grad or not x.is_contiguous() or x.is_conj() or x.is_neg() for x in operands)
            or tuple(maximum.shape) != (*scores.shape[:3], 1) or maximum.shape != mass.shape):
        return None
    allocator = activity.allocator
    if not all(allocator.owns_storage(x) for x in operands):
        return None
    scalar = 4 * scores.shape[1] * scores.shape[2]
    vector = scalar * scores.shape[-1]
    sizes = (scalar, scalar, scalar, scalar, vector, vector, scalar, scalar, scalar)
    started, refusal = False, None

    def materialize(_target):
        nonlocal started, refusal
        if not _quiet(activity, inside=True) or not all(allocator.owns_storage(x) for x in operands):
            raise _TileDeclined()
        # Slots are allocated before the first operation so any partial
        # outcome can be handed back to the existing storage-custody path.
        values = [None] * len(sizes)
        started = True
        try:
            values[0] = scores.amax(dim=-1, keepdim=True)
            values[1] = torch.maximum(maximum, values[0])
            values[2] = maximum - values[1]
            values[3] = values[2].exp()
            values[4] = scores - values[1]
            values[5] = values[4].exp()
            values[6] = values[3] * mass
            values[7] = values[5].sum(dim=-1, keepdim=True)
            values[8] = values[6] + values[7]
            return tuple(values)
        except BaseException as error:
            refusal = error
            return _RefusedDeviceOutputs(tuple(x for x in values if x is not None), error)

    try:
        # Share the already qualified native tensor-envelope phase, never
        # enter it on top of an active Torch/resource callback.
        with activity._operation(_METRIC_PHASE):
            values = allocator._allocate_outputs(sizes, scores.device,
                activity.purpose + ": attention tile statistics", materialize)
        return values[1], values[3], values[5], values[8]
    except _TileDeclined:
        return None
    except UltraDeviceCustodyError as cleanup:
        from .working_attention_paging import WorkingAttentionCancelled
        if isinstance(refusal, (InterruptedError, KeyboardInterrupt, WorkingAttentionCancelled)):
            if getattr(refusal, "device_reservation_retirement_owner", None) is None:
                refusal.device_reservation_retirement_owner = allocator
            if getattr(refusal, "cleanup_error", None) is None:
                refusal.cleanup_error = cleanup
            raise refusal from None
        raise
    except (NeuralStateResourcePause, MemoryError) as error:
        if not started and getattr(error, "device_reservation_retirement_owner", None) is None:
            from .measured_cooperative_search import candidate_capacity_denied
            if candidate_capacity_denied(error):
                return None
        raise
