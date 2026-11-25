"""Native Basic region arithmetic preserving CPU ABI3's reduction law.

Canonical bytes are never repacked or decoded on CPU. A window carries the
original group boundaries, bit alignment, and shared scale bytes. One device
F64 accumulator survives all successive reduction windows; only the complete
projection is converted to F32. Devices without this dtype/law cannot qualify.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .basic_ternary_layout import BasicTernarySpec, GROUP_TRITS, group_bit_span
from .basic_optional_kernels import _row_coefficients


@dataclass(frozen=True)
class BasicProjectionWindow:
    source_count: int
    logical_start: int
    columns: int
    group_start: int
    bit_shift: int
    code_start: int
    code_bytes: int
    scale_start: int
    scale_bytes: int


def projection_window(source_count, logical_start, columns):
    spec = BasicTernarySpec(source_count)
    if (type(logical_start) is not int or type(columns) is not int or logical_start < 0
            or columns < 1 or logical_start + columns > source_count):
        raise ValueError("Basic projection region exceeds its canonical logical source")
    first = group_bit_span(spec, logical_start // GROUP_TRITS)
    last = group_bit_span(spec, (logical_start + columns - 1) // GROUP_TRITS)
    return BasicProjectionWindow(source_count, logical_start, columns, first.group, first.bit_shift,
        first.byte_start, last.byte_start + last.byte_count - first.byte_start,
        first.group * 2, (last.group - first.group + 1) * 2)


def accumulate_f64_window(accumulator, activity, encoded, scales, window, *, transpose=False, cancelled=lambda: False):
    """Add original-order terms on the actual selected tensor device.

    Forward callers visit columns in order for each output row. Adjoint
    callers visit original matrix rows in order for each output-column span.
    No partial sum is rounded to F32 and no cross-device sum is introduced.
    """
    if type(window) is not BasicProjectionWindow or window != projection_window(
            window.source_count, window.logical_start, window.columns):
        raise ValueError("Basic projection window metadata differs from its canonical span")
    if (type(accumulator) is not torch.Tensor or accumulator.dtype != torch.float64 or accumulator.ndim != 2
            or type(activity) is not torch.Tensor or activity.dtype != torch.float32 or activity.ndim != 2
            or type(encoded) is not torch.Tensor or encoded.dtype != torch.uint8 or encoded.ndim != 1
            or type(scales) is not torch.Tensor or scales.dtype != torch.uint8 or scales.ndim != 1
            or not encoded.is_contiguous() or not scales.is_contiguous()
            or encoded.numel() != window.code_bytes or scales.numel() != window.scale_bytes
            or any(value.device != activity.device for value in (accumulator, encoded, scales))
            or accumulator.shape != (activity.shape[0], window.columns if transpose else 1)
            or activity.shape[1] != (1 if transpose else window.columns)):
        raise ValueError("Basic region arithmetic requires actual F64 accumulation and original F32/U8 operands")
    coefficients = _row_coefficients(encoded, scales, BasicTernarySpec(window.source_count),
        row=0, count=1, width=window.columns, logical_start=window.logical_start,
        group_base=window.group_start, bit_shift=window.bit_shift)
    incoming = activity.to(dtype=torch.float64) if transpose else None
    for column, coefficient in enumerate(coefficients):
        if cancelled():
            raise InterruptedError("Basic ordered F64 window cancelled")
        value = incoming if transpose else activity[:, column:column + 1].to(dtype=torch.float64)
        term = value * coefficient.to(dtype=torch.float64).reshape(1, 1)
        if transpose:
            accumulator[:, column:column + 1].add_(term)
        else:
            accumulator.add_(term)
    return accumulator


__all__ = ["BasicProjectionWindow", "projection_window", "accumulate_f64_window"]
