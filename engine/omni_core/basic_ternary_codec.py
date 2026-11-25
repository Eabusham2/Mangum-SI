"""Bounded stdlib codec for Basic's independent plain-ternary DATA streams.

Digits are q+1 for q in{-1,0,+1}, lowest logical trit first. Each group rank
occupies its exact fixed bit width, little-endian, with no group byte padding.
Unused FINAL high bits must be zero. No per-edge strength, resistance, row
plasticity, optimizer accumulator or floating weight master is represented.

These helpers grant no live runtime/IO/RCC authority. Callers must admit their
own input/output buffers, pin original source bytes and serialize mutation.
replace_group_window is a PURE transformation, not an atomic publication:
live owners must hold the exact owner lock/CAS across reading and committing
all overlapping group windows. Adjacent groups can share a physical byte.
"""
from __future__ import annotations

from itertools import repeat
import math
import struct
import sys

from .basic_ternary_layout import (BasicOwnerLayout, BasicTernaryError, BasicTernarySpec,
    GROUP_TRITS, MAX_SAFE_INTEGER, SCALE_BYTES, _POWERS_3, _integer, group_bit_span)
from .execution_instrumentation import callback_code_tree, python_callbacks_clear
from .trusted_backend_extensions import ordinary_native_observers_qualified


MAX_CHUNK_BYTES = 65536
_HALF = struct.Struct("<e")


def _view(value, label, *, writable=False):
    try:
        view = memoryview(value)
    except TypeError as error:
        raise BasicTernaryError(label + " must expose a contiguous byte buffer") from error
    if (view.ndim != 1 or view.itemsize != 1 or not view.c_contiguous
            or view.format not in ("B", "b", "c") or writable and view.readonly):
        raise BasicTernaryError(label + " must expose a contiguous " + ("writable " if writable else "") + "byte buffer")
    return view if view.format == "B" else view.cast("B")


def _spec(value):
    if type(value) is not BasicTernarySpec:
        raise BasicTernaryError("plain ternary bytes need their exact versioned spec")
    return value


def _buffer_root(view):
    # Built-in views retain their original exporter, including read-only,
    # sliced and cast views. Do not guess custom providers' storage graphs.
    while isinstance(view, memoryview):
        view = view.obj
    return view


def _chunk_size(value):
    _integer(value, "chunk bytes", 1)
    if value > MAX_CHUNK_BYTES:
        raise BasicTernaryError("codec chunks exceed the bounded implementation window")
    return value


def _rank(values, count):
    rank, power = 0, 1
    for _ in range(count):
        try:
            value = next(values)
        except StopIteration as error:
            raise BasicTernaryError("trit iterator ended before its exact count") from error
        if type(value) is not int or value not in (-1, 0, 1):
            raise BasicTernaryError("plain trits must be exact integers -1,0,+1")
        rank += (value + 1) * power
        power *= 3
    return rank


def _ended(values, label):
    try:
        next(values)
    except StopIteration:
        return
    raise BasicTernaryError(label + " contains values beyond its exact count")


def iter_pack_trits(values, count, *, chunk_bytes=MAX_CHUNK_BYTES):
    """Yield <=chunk_bytes with O(one128-trit rank + one chunk) scratch.

    A late invalid/extra value can fail after earlier chunks were yielded.
    A writer must stage the stream and publish ONLY after complete iteration;
    a yielded prefix is never a committed/canonical whole-owner receipt.
    """
    spec, chunk_bytes = BasicTernarySpec(count), _chunk_size(chunk_bytes)
    values, output, pending, bits = iter(values), bytearray(), 0, 0
    for group in range(spec.groups):
        span = group_bit_span(spec, group)
        pending |= _rank(values, span.trits) << bits
        bits += span.rank_bits
        while bits >= 8:
            output.append(pending & 255)
            pending >>= 8
            bits -= 8
            if len(output) == chunk_bytes:
                yield bytes(output)
                output.clear()
    _ended(values, "trit iterator")
    if bits:
        output.append(pending)  # Only these low bits are valid; high padding0.
    if output:
        yield bytes(output)


def iter_pack_scales(values, groups, *, chunk_bytes=MAX_CHUNK_BYTES):
    """Yield canonical positive finite little-endian FP16 group scales.

    New float inputs are explicitly rounded to binary16. Underflow to zero,
    overflow, negative/zero/NaN/Inf and excess/missing values are refused.
    Existing binary16 input bytes are validated, never silently repaired.
    """
    groups, chunk_bytes = _integer(groups, "scale group count"), _chunk_size(chunk_bytes)
    _integer(groups * SCALE_BYTES, "scale byte count")
    values, output = iter(values), bytearray()
    for _ in range(groups):
        try:
            value = next(values)
        except StopIteration as error:
            raise BasicTernaryError("scale iterator ended before its exact count") from error
        if type(value) not in (int, float) or value <= 0:
            raise BasicTernaryError("group scales must be positive finite numbers")
        try:
            if not math.isfinite(value):
                raise BasicTernaryError("group scales must be positive finite numbers")
            encoded = _HALF.pack(value)
        except (OverflowError, struct.error) as error:
            raise BasicTernaryError("group scale exceeds positive finite binary16") from error
        _valid_scale_bits(encoded[0] | encoded[1] << 8)
        for byte in encoded:
            output.append(byte)
            if len(output) == chunk_bytes:
                yield bytes(output)
                output.clear()
    _ended(values, "scale iterator")
    if output:
        yield bytes(output)


def _valid_scale_bits(value):
    if not 0 < value < 0x7c00:
        raise BasicTernaryError("group scales must encode positive finite nonzero binary16")


_SCALE_PACKER = iter_pack_scales
_SCALE_HALF, _SCALE_ISFINITE, _SCALE_CHECK = _HALF, math.isfinite, _valid_scale_bits
_SCALE_CODES = callback_code_tree(tuple(function.__code__ for function in
    (_SCALE_PACKER, _integer, _chunk_size, _SCALE_CHECK, _ended)))


def iter_pack_shared_scale(value, groups, *, chunk_bytes=MAX_CHUNK_BYTES):
    """Emit the literal repeated scale stream for a constructor-owned scalar.

    The one-entry encoded lookup is local to this stream. It doesn't change
    the stored layout, phase of a chunk boundary, or the generic iterator's
    support for nonuniform scales. Recheck observers after each consumer call.
    """
    if (sys.implementation.name != "cpython" or type(groups) is not int
            or not 128 <= groups <= MAX_SAFE_INTEGER // SCALE_BYTES
            or type(chunk_bytes) is not int or not 2 <= chunk_bytes <= MAX_CHUNK_BYTES
            or chunk_bytes % SCALE_BYTES):
        yield from iter_pack_scales(repeat(value, groups), groups, chunk_bytes=chunk_bytes)
        return
    encoded = None
    while groups:
        if (iter_pack_scales is not _SCALE_PACKER or _HALF is not _SCALE_HALF
                or math.isfinite is not _SCALE_ISFINITE or _valid_scale_bits is not _SCALE_CHECK
                or not ordinary_native_observers_qualified() or not python_callbacks_clear(_SCALE_CODES)):
            yield from iter_pack_scales(repeat(value, groups), groups, chunk_bytes=chunk_bytes)
            return
        if encoded is None:
            encoded, = _SCALE_PACKER((value,), 1, chunk_bytes=SCALE_BYTES)
        take = min(groups, chunk_bytes // SCALE_BYTES)
        yield encoded * take
        groups -= take


def _codes(spec, values):
    values = _view(values, "codes")
    if len(values) != spec.code_bytes:
        raise BasicTernaryError("code extent differs from the exact logical count")
    used = spec.code_bits % 8
    if used and values[-1] >> used:
        raise BasicTernaryError("plain ternary final padding bits must be zero")
    return values


def _group_rank(window, span):
    if len(window) != span.byte_count:
        raise BasicTernaryError("group window has another exact byte extent")
    rank = (int.from_bytes(window, "little") >> span.bit_shift) & ((1 << span.rank_bits) - 1)
    if rank >= _POWERS_3[span.trits]:
        raise BasicTernaryError("group rank exceeds its ternary alphabet")
    return rank


def validate_plain_streams(spec, codes, scales):
    """Validate the complete flat streams with bounded per-group scratch."""
    spec = _spec(spec)
    codes, scales = _codes(spec, codes), _view(scales, "scales")
    if len(scales) != spec.scale_bytes:
        raise BasicTernaryError("scale extent differs from the exact group count")
    for group in range(spec.groups):
        span = group_bit_span(spec, group)
        _group_rank(codes[span.byte_start:span.byte_start + span.byte_count], span)
        _valid_scale_bits(scales[2 * group] | scales[2 * group + 1] << 8)


def _window(spec, start, count):
    _integer(start, "logical window start")
    if start > spec.count:
        raise BasicTernaryError("logical window exceeds the stream")
    count = spec.count - start if count is None else _integer(count, "logical window count")
    if count > spec.count - start:
        raise BasicTernaryError("logical window exceeds the stream")
    return start, count


def iter_unpack_trits(spec, codes, *, start=0, count=None):
    """Decode only requested logical trits, reading <=27 bytes per group.

    This checks the extent/final pad and EACH TOUCHED rank, not unrelated
    groups/scales. A live owner must first authenticate its full canonical
    source (validate_plain_streams plus its real immutable identity/integrity).
    Row boundaries have no packing significance: logical order is flat C.
    """
    spec = _spec(spec)
    start, count = _window(spec, start, count)
    codes = _codes(spec, codes)
    stop = start + count
    while start < stop:
        span = group_bit_span(spec, start // GROUP_TRITS)
        rank = _group_rank(codes[span.byte_start:span.byte_start + span.byte_count], span)
        within = start - span.logical_start
        rank //= _POWERS_3[within]
        take = min(stop - start, span.trits - within)
        for _ in range(take):
            rank, digit = divmod(rank, 3)
            yield digit - 1
        start += take


def decode_into(spec, codes, output, *, start=0, count=None):
    """Write to an already-owned disjoint byte window; allocate no output.

    Shared built-in buffer roots are refused BEFORE any write, conservatively
    including disjoint slices of one exporter. For arbitrary distinct buffer
    providers, physical aliasing cannot be inferred here: the caller MUST
    ensure disjoint storage (in addition to source pinning/owner locking).
    """
    spec = _spec(spec)
    start, count = _window(spec, start, count)
    codes = _codes(spec, codes)
    output = _view(output, "decoded output", writable=True)
    if len(output) != count:
        raise BasicTernaryError("decoded output must match the exact requested count")
    if _buffer_root(codes) is _buffer_root(output):
        raise BasicTernaryError("decoded output aliases the source buffer root; disjoint storage is required")
    signed = output.cast("b")
    for index, trit in enumerate(iter_unpack_trits(spec, codes, start=start, count=count)):
        signed[index] = trit
    return count


def decode_rows_into(layout, codes, output, *, row_start=0, row_count=1):
    if type(layout) is not BasicOwnerLayout:
        raise BasicTernaryError("row access needs the actual dense data layout")
    _integer(row_start, "row start")
    _integer(row_count, "row count")
    if row_start > layout.rows or row_count > layout.rows - row_start:
        raise BasicTernaryError("row window exceeds the dense shape")
    return decode_into(layout.weights, codes, output, start=row_start * layout.columns, count=row_count * layout.columns)


def replace_group_window(spec, group, window, values):
    """Return only the exact <=27-byte RMW window, preserving neighbor bits.

    No IO/lock/CAS is performed or granted. Caller must compare the ORIGINAL
    covering bytes and atomically commit under its genuine owner transaction;
    independent updates to adjacent groups can otherwise lose their shared
    boundary byte. Scale changes have their separate ownership obligation.
    """
    spec = _spec(spec)
    span, window = group_bit_span(spec, group), _view(window, "group window")
    _group_rank(window, span)
    if group == spec.groups - 1 and spec.code_bits % 8 and window[-1] >> (spec.code_bits % 8):
        raise BasicTernaryError("plain ternary final padding bits must be zero")
    values = iter(values)
    rank = _rank(values, span.trits)
    _ended(values, "replacement trit iterator")
    raw = int.from_bytes(window, "little")
    mask = ((1 << span.rank_bits) - 1) << span.bit_shift
    return ((raw & ~mask) | (rank << span.bit_shift)).to_bytes(span.byte_count, "little")


__all__ = ["MAX_CHUNK_BYTES", "iter_pack_trits", "iter_pack_scales", "validate_plain_streams",
    "iter_unpack_trits", "decode_into", "decode_rows_into", "replace_group_window"]


# Definition-time code metadata only. Bare stdlib DATA loading stays free of
# runtime ownership, Torch, neural constructors and imported-code authority.
if __package__:
    from .exact_prefix_reuse import register_native_pure_helpers as _register_direct_native_helpers
    _register_direct_native_helpers(globals())
