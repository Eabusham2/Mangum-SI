"""Exact bounded packed-byte base tiles; no contact/float matrix decoding.

Callers own their existing tile scratch admission. A paged caller supplies its
ordinary verified stream reader, so this helper cannot bypass page integrity,
reader pins or source ownership. Parallel contacts are deliberately excluded:
the existing projection/adjoint caller handles those independently.
"""
from __future__ import annotations

from .ultra_connections import UltraConnectionMatrix, UltraConnectionError, MAX_TILE_CONTACTS, _integer
from . import ultra_connections as _codec

_STREAMS = (("signs", 2, 0x55), ("strengths", 5, 0), ("resistance", 4, 0))


def packed_base_tile(source_rows, source_columns, read, row, rows, column, columns, *, _first=None):
    """Copy/shift only the requested bits, restoring canonical row padding."""
    _integer(source_rows, "source rows"); _integer(source_columns, "source columns")
    _integer(row, "tile row", 0, source_rows); _integer(column, "tile column", 0, source_columns)
    _integer(rows, "tile rows", 0, source_rows - row); _integer(columns, "tile columns", 0, source_columns - column)
    if rows > MAX_TILE_CONTACTS or columns > MAX_TILE_CONTACTS or rows * columns > MAX_TILE_CONTACTS:
        raise UltraConnectionError("packed tile exceeds the existing bounded contact limit")
    streams = []
    for role, bits, padding in _STREAMS:
        source_stride = (source_columns * bits + 7) // 8
        destination_stride = (columns * bits + 7) // 8
        result = bytearray(rows * destination_stride)
        if destination_stride:
            first_byte, shift = divmod(column * bits, 8)
            count = (shift + columns * bits + 7) // 8
            used = columns * bits % 8
            used_mask = (1 << used) - 1 if used else 255
            # The unaligned path shifts one bounded packed row, not individual
            # coefficients. Aligned normal 256-column tiles avoid this integer.
            mask = (1 << (columns * bits)) - 1 if shift else None
            for index in range(rows):
                data = read(role, (row + index) * source_stride + first_byte, count)
                if not (type(data) is bytes or type(data) is memoryview and data.readonly and data.ndim == 1 and data.contiguous
                        and data.format == "B") or len(data) != count:
                    raise UltraConnectionError("packed tile reader returned different immutable bytes")
                if shift:
                    data = ((int.from_bytes(data, "little") >> shift) & mask).to_bytes(destination_stride, "little")
                start = index * destination_stride
                result[start:start + destination_stride] = data
                if used:
                    final = start + destination_stride - 1
                    result[final] = (result[final] & used_mask) | (padding & (255 ^ used_mask))
        if _first is not None:
            # This cell already completed through the original scalar writer.
            low = (1 << bits) - 1
            result[0] = (result[0] & (255 ^ low)) | _first[len(streams)]
        streams.append(bytes(result))
    return tuple(streams) if _first is not None else UltraConnectionMatrix(rows, columns, *streams)


def resident_base_tile(matrix, row, rows, column, columns, *, callback_codes=()):
    """Exact resident type only; opaque/paged subclasses retain their readers."""
    if type(matrix) is not UltraConnectionMatrix:
        raise TypeError("resident packed slicing requires the exact immutable resident matrix")
    if (_RESIDENT_SLICE_CODES is None or type(callback_codes) is not tuple
            or not _codec._canonical_packed_slice_codec(callback_codes=(*_RESIDENT_SLICE_CODES, *callback_codes))
            or getattr(matrix.contact, "__func__", None) is not UltraConnectionMatrix.contact):
        def contacts(): return (matrix.contact(r, c) for r in range(row, row + rows) for c in range(column, column + columns))
        return UltraConnectionMatrix.from_values(rows, columns, (entry.sign for entry in contacts()),
            (entry.strength for entry in contacts()), (entry.resistance for entry in contacts()))
    def read(role, start, count):
        return memoryview(getattr(matrix, role))[start:start + count]
    return packed_base_tile(matrix.rows, matrix.columns, read, row, rows, column, columns)


_RESIDENT_SLICE_CODES = _codec._slice_instrumentation.callback_code_tree((
    resident_base_tile.__code__, packed_base_tile.__code__))
_COLD_SLICER = packed_base_tile, packed_base_tile.__code__, id(packed_base_tile.__code__), _STREAMS
