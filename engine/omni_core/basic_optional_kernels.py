"""Bounded device arithmetic over Basic's canonical radix3/g128 bytes.

The 203-bit group rank is divided using thirteen positive 16-bit limbs in
int32 tensors. No int64 device arithmetic, dense learned-weight shadow, or
CPU read of learned values is needed. Groups are flat across matrix rows;
their positive binary16 scales remain one value per 128 connections.

These pure functions do not select a device or grant allocations. The actual
Basic read owner admits and pins every operand before using them. CPU calls
are numerical component references, never accelerator qualification. This
native FP32 accumulation profile is distinct from CPU ABI3's double sum/F32
output; it must never replace the latter merely because an SDK is installed.
"""
from __future__ import annotations

import torch

from .basic_ternary_layout import BasicTernarySpec, GROUP_TRITS, FULL_GROUP_BITS


ROW_TILE = 32
BATCH_TILE = 128
_LIMBS = (FULL_GROUP_BITS + 15) // 16


def _geometry(activity, encoded, scale_bytes, *, width, rows, transpose=False):
    if (type(width) is not int or type(rows) is not int or min(width, rows) < 1
            or type(activity) is not torch.Tensor or activity.dtype != torch.float32
            or activity.ndim != 2 or activity.shape[1] != (rows if transpose else width)
            or type(encoded) is not torch.Tensor or encoded.dtype != torch.uint8
            or type(scale_bytes) is not torch.Tensor or scale_bytes.dtype != torch.uint8
            or encoded.ndim != 1 or scale_bytes.ndim != 1
            or not encoded.is_contiguous() or not scale_bytes.is_contiguous()
            or activity.device != encoded.device or activity.device != scale_bytes.device):
        raise ValueError("Basic native projection needs its original F32 activity and flat U8 streams")
    spec = BasicTernarySpec(width * rows)
    if encoded.numel() != spec.code_bytes or scale_bytes.numel() != spec.scale_bytes:
        raise ValueError("Basic native projection differs from its exact radix3/g128 byte extents")
    return spec


def _gather_bytes(stream, offsets):
    """Small metadata offsets only; out-of-stream rank padding reads as zero.

    The scalar-slice route also handles a very large stream on devices whose
    index-select primitive has only int32 indices. It still reads the actual
    encoded bytes on the selected device, not a CPU-decoded weight copy.
    """
    valid = [0 <= index < stream.numel() for index in offsets]
    if max(offsets, default=0) > 0x7fffffff:
        return torch.cat([stream[index:index + 1].to(dtype=torch.int32)
            if okay else torch.zeros((1,), dtype=torch.int32, device=stream.device)
            for index, okay in zip(offsets, valid)])
    indices = torch.tensor([index if okay else 0 for index, okay in zip(offsets, valid)],
        dtype=torch.int32, device=stream.device)
    values = stream.index_select(0, indices).to(dtype=torch.int32)
    return values * torch.tensor(valid, dtype=torch.int32, device=stream.device)


def _ranks(encoded, groups, spec, *, group_base=0, bit_shift=0):
    starts = [(group - group_base) * FULL_GROUP_BITS + bit_shift for group in groups]
    shifts = torch.tensor([start % 8 for start in starts], dtype=torch.int32, device=encoded.device)
    bits = [((3 ** min(GROUP_TRITS, spec.count - group * GROUP_TRITS)) - 1).bit_length()
        for group in groups]
    ranks = []
    for limb in range(_LIMBS):
        offsets = [start // 8 + limb * 2 for start in starts]
        value = (_gather_bytes(encoded, offsets)
            + _gather_bytes(encoded, [offset + 1 for offset in offsets]) * 256
            + _gather_bytes(encoded, [offset + 2 for offset in offsets]) * 65536)
        mask = torch.tensor([(1 << max(0, min(16, count - limb * 16))) - 1 for count in bits],
            dtype=torch.int32, device=encoded.device)
        ranks.append(torch.bitwise_and(torch.bitwise_right_shift(value, shifts), mask))
    return ranks


def _divide3(ranks):
    carry = torch.zeros_like(ranks[0])
    quotient = [None] * _LIMBS
    for limb in range(_LIMBS - 1, -1, -1):
        value = ranks[limb] + carry * 65536
        quotient[limb] = torch.div(value, 3, rounding_mode="floor")
        carry = value - quotient[limb] * 3
    return quotient, carry


def _scales(scale_bytes, groups, *, group_base=0):
    bits = (_gather_bytes(scale_bytes, [(group - group_base) * 2 for group in groups])
        + _gather_bytes(scale_bytes, [(group - group_base) * 2 + 1 for group in groups]) * 256)
    exponent = torch.div(bits, 1024, rounding_mode="floor")
    fraction = torch.remainder(bits, 1024).to(dtype=torch.float32)
    normal = (fraction + 1024.0) * torch.pow(2.0, exponent.to(dtype=torch.float32) - 25.0)
    return torch.where(exponent == 0, fraction * (2.0 ** -24), normal)


def _row_coefficients(encoded, scale_bytes, spec, *, row, count, width,
        logical_start=0, row_stride=None, group_base=0, bit_shift=0):
    """Stream one bounded coefficient vector; no decoded matrix is retained."""
    stride = width if row_stride is None else row_stride
    ordinals = [logical_start + (row + index) * stride for index in range(count)]
    groups = [ordinal // GROUP_TRITS for ordinal in ordinals]
    offsets = [ordinal % GROUP_TRITS for ordinal in ordinals]
    ranks = _ranks(encoded, groups, spec, group_base=group_base, bit_shift=bit_shift)
    scales = _scales(scale_bytes, groups, group_base=group_base)
    for skipped in range(max(offsets, default=0)):
        quotient, _digit = _divide3(ranks)
        advance = torch.tensor([offset > skipped for offset in offsets], dtype=torch.bool, device=encoded.device)
        ranks = [torch.where(advance, new, old) for new, old in zip(quotient, ranks)]
    for column in range(width):
        if column:
            current = [(ordinal + column) // GROUP_TRITS for ordinal in ordinals]
            changed = [old != new for old, new in zip(groups, current)]
            if any(changed):
                replacement = _ranks(encoded, current, spec, group_base=group_base, bit_shift=bit_shift)
                choose = torch.tensor(changed, dtype=torch.bool, device=encoded.device)
                ranks = [torch.where(choose, new, old) for new, old in zip(replacement, ranks)]
                scales = torch.where(choose, _scales(scale_bytes, current, group_base=group_base), scales)
                groups = current
        ranks, digit = _divide3(ranks)
        yield (digit - 1).to(dtype=torch.float32) * scales


def validate_basic_streams(encoded, scale_bytes, *, width, rows):
    """Validate only canonical rank/scale status; return no learned values."""
    empty = torch.empty((0, width), dtype=torch.float32, device=encoded.device)
    spec = _geometry(empty, encoded, scale_bytes, width=width, rows=rows)
    for start in range(0, spec.groups, ROW_TILE):
        groups = list(range(start, min(spec.groups, start + ROW_TILE)))
        ranks = _ranks(encoded, groups, spec)
        counts = [min(GROUP_TRITS, spec.count - group * GROUP_TRITS) for group in groups]
        for step in range(max(counts)):
            quotient, _digit = _divide3(ranks)
            advance = torch.tensor([count > step for count in counts], dtype=torch.bool, device=encoded.device)
            ranks = [torch.where(advance, new, old) for new, old in zip(quotient, ranks)]
        if any(bool((limb != 0).any().item()) for limb in ranks):
            raise ValueError("noncanonical Basic radix3 group rank")
        bits = (_gather_bytes(scale_bytes, [group * 2 for group in groups])
            + _gather_bytes(scale_bytes, [group * 2 + 1 for group in groups]) * 256)
        if bool(((bits <= 0) | (bits >= 0x7c00)).any().item()):
            raise ValueError("Basic shared group scale must be positive finite binary16")
    used = spec.code_bits % 8
    if used and bool((encoded[-1].to(dtype=torch.int32) >= (1 << used)).item()):
        raise ValueError("noncanonical Basic final rank padding")


def basic_float_forward(activity, encoded, scale_bytes, *, width, rows):
    spec = _geometry(activity, encoded, scale_bytes, width=width, rows=rows)
    output = torch.zeros((activity.shape[0], rows), dtype=torch.float32, device=activity.device)
    for row in range(0, rows, ROW_TILE):
        count = min(ROW_TILE, rows - row)
        for column, coefficient in enumerate(_row_coefficients(encoded, scale_bytes, spec,
                row=row, count=count, width=width)):
            for sample in range(0, activity.shape[0], BATCH_TILE):
                output[sample:sample + BATCH_TILE, row:row + count].add_(
                    activity[sample:sample + BATCH_TILE, column:column + 1] * coefficient.unsqueeze(0))
    return output


def basic_float_input_gradient(activity, encoded, scale_bytes, *, width, rows):
    spec = _geometry(activity, encoded, scale_bytes, width=width, rows=rows, transpose=True)
    output = torch.zeros((activity.shape[0], width), dtype=torch.float32, device=activity.device)
    for row in range(0, rows, ROW_TILE):
        count = min(ROW_TILE, rows - row)
        for column, coefficient in enumerate(_row_coefficients(encoded, scale_bytes, spec,
                row=row, count=count, width=width)):
            for sample in range(0, activity.shape[0], BATCH_TILE):
                output[sample:sample + BATCH_TILE, column].add_((
                    activity[sample:sample + BATCH_TILE, row:row + count] * coefficient.unsqueeze(0)).sum(dim=1))
    return output


__all__ = ["basic_float_forward", "basic_float_input_gradient", "validate_basic_streams"]


if __package__:
    from .exact_prefix_reuse import register_native_pure_helpers as _register_direct_native_helpers
    _register_direct_native_helpers(globals())
