"""Ultra-only, versioned 26-level learned contacts over compact byte streams.

This module deliberately imports no neural runtime and does not alter the
ordinary tier's 16-level codec. Signs use the existing little-endian two-bit
codes ``0=-1, 1=0, 2=+1``; code 3 remains invalid. Strength code ``n`` means
``n + 1`` for 0..25, and resistance uses four bits. Streams are independently
byte-aligned at each matrix row. Sign padding encodes zero (01), while strength
and resistance padding bits are zero.

The immutable packed bytes are the learned authority. Reference operations
decode bounded tiles, never a whole floating-point weight matrix. Sparse
parallel contacts retain independent monotonic identities, even when their
endpoints match. Eligibility supplied to local learning is transient activity,
not a persistent floating master-weight copy.
"""

from __future__ import annotations

import builtins as _row_builtins
from _thread import get_ident as _validation_thread
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from functools import partial
import gc
import hashlib
from itertools import islice
import math
from numbers import Integral, Real
import struct
import sys
from types import FunctionType
from typing import Callable, Iterable, Iterator, Mapping, Sequence
from weakref import getweakrefcount as _row_weakrefs

from .acceleration import acceleration_enabled
from . import execution_instrumentation as _slice_instrumentation
from . import jsonl_span_runtime as _slice_runtime
from . import trusted_backend_extensions as _row_extensions

_COLD_RUNTIME = (sys.platform == "darwin" and sys.implementation.name == "cpython" and sys.version_info[:3] == (3, 11, 9))
_COLD_PROFILE, _COLD_TRACE = _slice_runtime.PROFILE, _slice_runtime.TRACE
_cold_profile, _cold_trace = _slice_runtime.profile, _slice_runtime.trace
_COLD_TILE_HANDOFF = object()


ULTRA_CONNECTION_FORMAT = "omni-ultra-connections"
ULTRA_CONNECTION_VERSION = 2
ULTRA_KERNEL_ABI = 2
ULTRA_STRENGTH_CODEBOOK = tuple(range(1, 27))
ULTRA_RESISTANCE_MAX = 15
MAX_TILE_CONTACTS = 65536
MAX_LOCAL_UPDATES = 65536
_MAX_DIMENSION = (1 << 63) - 1
_MAX_CONTACT_ID = (1 << 64) - 1
_CONTACT_ENDPOINT = struct.Struct("<QQQ")
_SNAPSHOT_FIELDS = frozenset({"format", "version", "shape", "strengthCodebook",
    "signs", "strengths", "resistance", "parallel"})
_PARALLEL_FIELDS = frozenset({"nextId", "endpoints", "signs", "strengths", "resistance"})


class UltraConnectionError(ValueError):
    """Malformed geometry, noncanonical packed state or invalid local update."""


def _integer(value, name: str, minimum: int = 0, maximum: int = _MAX_DIMENSION) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise UltraConnectionError(f"{name} must be an integer in {minimum}..{maximum}")
    return value


def _number(value, name: str):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise UltraConnectionError(f"{name} must be a finite real number")
    if not isinstance(value, Integral) and not math.isfinite(value):
        raise UltraConnectionError(f"{name} must be a finite real number")
    return value


def _stride(columns: int, bits: int) -> int:
    return (columns * bits + 7) // 8


def _read(stream: bytes | bytearray, row: int, column: int, columns: int, bits: int) -> int:
    offset = row * _stride(columns, bits) + (column * bits) // 8
    shift = (column * bits) % 8
    value = stream[offset] >> shift
    if shift + bits > 8:
        value |= stream[offset + 1] << (8 - shift)
    return value & ((1 << bits) - 1)


def _write(stream: bytearray, row: int, column: int, columns: int, bits: int, value: int):
    offset = row * _stride(columns, bits) + (column * bits) // 8
    shift = (column * bits) % 8
    mask = (1 << bits) - 1
    stream[offset] = (stream[offset] & ~((mask << shift) & 255)) | ((value << shift) & 255)
    if shift + bits > 8:
        remaining = shift + bits - 8
        stream[offset + 1] = (stream[offset + 1] & ~((1 << remaining) - 1)) | (value >> (8 - shift))


_VALIDATION_READER = (_read, _read.__code__)
_DENSE_VALIDATION_SCOPE = ContextVar("omni_ultra_repeat_tile_dense_validation", default=None)
_DENSE_VALIDATION_BUILTINS = int, range, min, any, memoryview
_DENSE_VALIDATION_FIELDS = ((2, 2, 0x55, "sign"), (5, 25, 0, "strength"), (4, 15, 0, "resistance"))


class _DenseValidationReceipt:
    """A completed check of at most three exact immutable fields in one tile."""
    __slots__ = "rows", "columns", "streams", "checked", "thread"

    def __init__(self, tile):
        self.rows, self.columns = tile.rows, tile.columns
        self.streams = (tile.signs, tile.strengths, tile.resistance)
        self.checked = 0
        self.thread = _validation_thread()


def _dense_validation_role(receipt, stream, rows, columns, bits, largest_code, padding, label, stride):
    # The original wide scan is plain integer/byte work once its old audited
    # codec witnesses have run. A changed builtin or late observer must see
    # that scan, and a differently shaped use cannot borrow the result.
    if (type(receipt) is not _DenseValidationReceipt or receipt.thread != _validation_thread()
            or type(rows) is not int or type(columns) is not int or type(bits) is not int
            or type(largest_code) is not int or type(padding) is not int or type(label) is not str
            or rows != receipt.rows or columns != receipt.columns
            or type(stride) is not int or columns < 128 or stride != (columns * bits + 7) // 8
            or not all(live is original for live, original in zip((int, range, min, any, memoryview), _DENSE_VALIDATION_BUILTINS))
            or sys.getprofile is not _COLD_PROFILE or sys.gettrace is not _COLD_TRACE
            or _cold_profile() is not None or _cold_trace() is not None
            or _row_extensions.ordinary_native_observers_qualified is not _ROW_EXTENSION_WITNESS
            or not _ROW_EXTENSION_WITNESS()):
        return 0
    for index, field in enumerate(_DENSE_VALIDATION_FIELDS):
        if stream is receipt.streams[index] and (bits, largest_code, padding, label) == field:
            return 1 << index
    return 0


def _validate_stream(stream, rows: int, columns: int, bits: int, *, largest_code: int,
                     padding: int, label: str):
    if type(stream) is not bytes or len(stream) != rows * _stride(columns, bits):
        raise UltraConnectionError(f"{label} stream has an invalid byte length or type")
    stride = _stride(columns, bits)
    if columns == 0:
        return
    used = (columns * bits) % 8
    padding_mask = (255 << used) & 255 if used else 0
    canonical_reader = (acceleration_enabled() and _read is _VALIDATION_READER[0]
        and getattr(_read, "__code__", None) is _VALIDATION_READER[1]
        and _canonical_packed_slice_codec is _PACKED_SLICE_CODEC_ENTRY[0]
        and _canonical_packed_slice_codec.__code__ is _PACKED_SLICE_CODEC_ENTRY[1]
        and _canonical_packed_slice_codec())
    receipt = _DENSE_VALIDATION_SCOPE.get() if canonical_reader else None
    verified = (_dense_validation_role(receipt, stream, rows, columns, bits, largest_code, padding, label, stride)
        if receipt is not None else 0)
    if verified and receipt.checked & verified:
        return
    # Whole byte blocks contain an integer number of both lane widths. The
    # geometric sum marks bit0 of each lane; a short final block zero-extends.
    wide = canonical_reader and stride >= 32 and bits in (2, 5)
    block_bytes = 80 if wide else 5
    lane_mask = ((1 << (block_bytes * 8)) - 1) // (3 if bits == 2 else 31) if wide else 0x0842108421
    for row in range(rows):
        if padding_mask and (stream[(row + 1) * stride - 1] & padding_mask) != (padding & padding_mask):
            raise UltraConnectionError(f"{label} stream contains noncanonical row padding")
        start, end = row * stride, (row + 1) * stride
        if canonical_reader and bits == 2 and largest_code == 2:
            if not wide:
                if any(value & (value >> 1) & 0x55 for value in memoryview(stream)[start:end]):
                    raise UltraConnectionError(f"{label} stream contains a reserved code")
                continue
            for offset in range(start, end, block_bytes):
                word = int.from_bytes(stream[offset:min(offset + block_bytes, end)], "little")
                if word & (word >> 1) & lane_mask:
                    raise UltraConnectionError(f"{label} stream contains a reserved code")
            continue
        if canonical_reader and bits == 5 and largest_code == 25:
            # In each 5-bit lane, code>=26 iff bit4 & bit3 & (bit2|bit1).
            # Mask isolates each lane's bit0, so adjacent fields cannot mix.
            for offset in range(start, end, block_bytes):
                word = int.from_bytes(stream[offset:min(offset + block_bytes, end)], "little")
                if (word >> 4) & (word >> 3) & ((word >> 2) | (word >> 1)) & lane_mask:
                    raise UltraConnectionError(f"{label} stream contains a reserved code")
            continue
        if canonical_reader and bits == 4 and largest_code == 15:
            continue  # Every four-bit field is in range; padding checked above.
        for column in range(columns):
            if _read(stream, row, column, columns, bits) > largest_code:
                raise UltraConnectionError(f"{label} stream contains a reserved code")
    if verified:
        receipt.checked |= verified


def _validate_streams(rows: int, columns: int, signs: bytes, strengths: bytes, resistance: bytes):
    _validate_stream(signs, rows, columns, 2, largest_code=2, padding=0x55, label="sign")
    _validate_stream(strengths, rows, columns, 5, largest_code=25, padding=0, label="strength")
    _validate_stream(resistance, rows, columns, 4, largest_code=15, padding=0, label="resistance")


def _pack(rows: int, columns: int, signs: Iterable[int], strengths: Iterable[int] | None,
          resistance: Iterable[int] | None, *, _after_first=None) -> tuple[bytes, bytes, bytes]:
    sign_stream = bytearray([0x55]) * (rows * _stride(columns, 2))
    strength_stream = bytearray(rows * _stride(columns, 5))
    resistance_stream = bytearray(rows * _stride(columns, 4))
    sign_values = iter(signs)
    strength_values = None if strengths is None else iter(strengths)
    resistance_values = None if resistance is None else iter(resistance)
    missing = object()
    first_column = 0
    if _after_first is not None and rows and columns:
        # Only the verified paged reader offers a handoff. Complete the first
        # scalar cell before checking it; ordinary packing has no per-cell
        # handoff condition and a decline resumes at the existing next cell.
        row = column = 0
        sign = next(sign_values, missing)
        strength = 1 if strength_values is None else next(strength_values, missing)
        resist = 0 if resistance_values is None else next(resistance_values, missing)
        _integer(sign, "sign", -1, 1)
        _integer(strength, "strength", 1, 26)
        _integer(resist, "resistance", 0, 15)
        _write(sign_stream, row, column, columns, 2, sign + 1)
        _write(strength_stream, row, column, columns, 5, strength - 1)
        _write(resistance_stream, row, column, columns, 4, resist)
        first_column = 1
        # A cold RAM or disk callback could have installed an observer.
        # Consult only the pinned quiet probes before any additional helper.
        if (_COLD_RUNTIME and sys.getprofile is _COLD_PROFILE and sys.gettrace is _COLD_TRACE
                and _cold_profile() is None and _cold_trace() is None):
            grouped = _after_first((sign_stream[0] & 3, strength_stream[0] & 31, resistance_stream[0] & 15))
            if grouped is not None: return grouped
    for row in range(rows if columns else 0):
        for column in (range(first_column, columns) if first_column else range(columns)):
            sign = next(sign_values, missing)
            strength = 1 if strength_values is None else next(strength_values, missing)
            resist = 0 if resistance_values is None else next(resistance_values, missing)
            _integer(sign, "sign", -1, 1)
            _integer(strength, "strength", 1, 26)
            _integer(resist, "resistance", 0, 15)
            _write(sign_stream, row, column, columns, 2, sign + 1)
            _write(strength_stream, row, column, columns, 5, strength - 1)
            _write(resistance_stream, row, column, columns, 4, resist)
        first_column = 0
    for name, values in (("sign", sign_values), ("strength", strength_values), ("resistance", resistance_values)):
        if values is not None and next(values, missing) is not missing:
            raise UltraConnectionError(f"{name} stream exceeds its declared geometry")
    return bytes(sign_stream), bytes(strength_stream), bytes(resistance_stream)


@dataclass(frozen=True)
class UltraContact:
    row: int
    column: int
    sign: int
    strength: int = 1
    resistance: int = 0
    contact_id: int | None = None

    @property
    def weight(self) -> int:
        return self.sign * self.strength


def _parallel_append_records(contacts, rows, columns, next_id, *, limit):
    """Validate a bounded complete append before publishing any new identity."""
    records = []
    for contact in contacts:
        if len(records) >= limit:
            raise UltraConnectionError("parallel append exceeds the bounded contact limit")
        if type(contact) is not UltraContact or contact.contact_id is not None:
            raise UltraConnectionError("parallel append requires unassigned UltraContact records")
        _integer(contact.row, "row", 0, rows - 1)
        _integer(contact.column, "column", 0, columns - 1)
        _integer(contact.sign, "sign", -1, 1)
        _integer(contact.strength, "strength", 1, 26)
        _integer(contact.resistance, "resistance", 0, 15)
        if next_id + len(records) > _MAX_CONTACT_ID:
            raise UltraConnectionError("parallel identity space is exhausted")
        records.append(contact)
    return records


@dataclass(frozen=True)
class UltraConnectionUpdate:
    """An endpoint-checked replacement; contact_id selects a parallel contact."""

    row: int
    column: int
    sign: int | None = None
    strength: int | None = None
    resistance: int | None = None
    contact_id: int | None = None


@dataclass(frozen=True)
class UltraEligibility:
    """Sparse caller-owned eligibility; outcome credit is applied separately."""

    row: int
    column: int
    value: float
    contact_id: int | None = None


@dataclass(frozen=True)
class UltraParallelContacts:
    """Packed sparse authority; removal never recycles a contact identity.

    Endpoints are little-endian uint64 (id, row, column) records in increasing
    identity order. Sign/strength/resistance encode a one-row contact sequence.
    No contacts are coalesced, including identical or opposing endpoints.
    """

    endpoints: bytes = b""
    signs: bytes = b""
    strengths: bytes = b""
    resistance: bytes = b""
    next_id: int = 0

    def __post_init__(self):
        if type(self.endpoints) is not bytes or len(self.endpoints) % _CONTACT_ENDPOINT.size:
            raise UltraConnectionError("parallel contact endpoints have an invalid length or type")
        _integer(self.next_id, "next contact identity", 0, _MAX_CONTACT_ID + 1)
        _validate_streams(1, len(self), self.signs, self.strengths, self.resistance)
        previous = -1
        for contact_id, _row, _column in _CONTACT_ENDPOINT.iter_unpack(self.endpoints):
            if not previous < contact_id < self.next_id:
                raise UltraConnectionError("parallel contact identities must be unique, ordered and below nextId")
            previous = contact_id

    def __len__(self) -> int:
        return len(self.endpoints) // _CONTACT_ENDPOINT.size

    @property
    def packed_authoritative_bytes(self) -> int:
        return len(self.endpoints) + len(self.signs) + len(self.strengths) + len(self.resistance)

    def iter_contacts(self) -> Iterator[UltraContact]:
        count = len(self)
        for index, (contact_id, row, column) in enumerate(_CONTACT_ENDPOINT.iter_unpack(self.endpoints)):
            yield UltraContact(row, column, _read(self.signs, 0, index, count, 2) - 1,
                ULTRA_STRENGTH_CODEBOOK[_read(self.strengths, 0, index, count, 5)],
                _read(self.resistance, 0, index, count, 4), contact_id)

    def contact(self, contact_id: int) -> UltraContact:
        _integer(contact_id, "parallel contact identity", 0, _MAX_CONTACT_ID)
        for contact in self.iter_contacts():
            if contact.contact_id == contact_id:
                return contact
        raise UltraConnectionError("parallel contact identity does not exist")

    def append(self, row: int, column: int, sign: int, strength: int, resistance: int) -> UltraParallelContacts:
        _integer(row, "parallel row")
        _integer(column, "parallel column")
        _integer(sign, "sign", -1, 1)
        _integer(strength, "strength", 1, 26)
        _integer(resistance, "resistance", 0, 15)
        _integer(self.next_id, "new parallel contact identity", 0, _MAX_CONTACT_ID)
        contacts = self.iter_contacts
        signs, strengths, resist = _pack(1, len(self) + 1,
            (value for source in ((contact.sign for contact in contacts()), (sign,)) for value in source),
            (value for source in ((contact.strength for contact in contacts()), (strength,)) for value in source),
            (value for source in ((contact.resistance for contact in contacts()), (resistance,)) for value in source))
        return UltraParallelContacts(self.endpoints + _CONTACT_ENDPOINT.pack(self.next_id, row, column),
            signs, strengths, resist, self.next_id + 1)

    def remove(self, contact_id: int) -> UltraParallelContacts:
        self.contact(contact_id)  # Fail before allocating any replacement authority.
        remaining = len(self) - 1
        def contacts():
            return (contact for contact in self.iter_contacts() if contact.contact_id != contact_id)
        signs, strengths, resist = _pack(1, remaining, (contact.sign for contact in contacts()),
            (contact.strength for contact in contacts()), (contact.resistance for contact in contacts()))
        endpoints = b"".join(_CONTACT_ENDPOINT.pack(contact.contact_id, contact.row, contact.column) for contact in contacts())
        return UltraParallelContacts(endpoints, signs, strengths, resist, self.next_id)

    def snapshot(self) -> dict:
        return {"nextId": self.next_id, "endpoints": self.endpoints, "signs": self.signs,
            "strengths": self.strengths, "resistance": self.resistance}

    @classmethod
    def from_snapshot(cls, snapshot: Mapping) -> UltraParallelContacts:
        if not isinstance(snapshot, Mapping) or set(snapshot) != _PARALLEL_FIELDS:
            raise UltraConnectionError("parallel snapshot fields are invalid")
        return cls(snapshot["endpoints"], snapshot["signs"], snapshot["strengths"],
            snapshot["resistance"], snapshot["nextId"])


@dataclass(frozen=True)
class UltraConnectionMatrix:
    """Immutable row-major packed authority with streaming bounded arithmetic."""

    rows: int
    columns: int
    signs: bytes
    strengths: bytes
    resistance: bytes
    parallel: UltraParallelContacts = field(default_factory=UltraParallelContacts)

    def __post_init__(self):
        pending = _row_pending() if _COLD_RUNTIME else None
        receipt = None
        if (pending is not None and _cold_profile() is None and _cold_trace() is None
                and _row_type(pending) is _FreshVsaRow and pending.fields is not None
                and pending.matrix is None and _row_type(self) is _PACKED_SLICE_TYPES[0]):
            pending.matrix = self
            receipt = pending
        _integer(self.rows, "rows")
        _integer(self.columns, "columns")
        _validate_streams(self.rows, self.columns, self.signs, self.strengths, self.resistance)
        if not isinstance(self.parallel, UltraParallelContacts):
            raise UltraConnectionError("parallel authority must use UltraParallelContacts")
        if receipt is not None and _cold_profile() is None and _cold_trace() is None:
            if (_fresh_vsa_endpoints is _ROW_ENDPOINT_PROOF[0]
                    and _slice_runtime.matches(_fresh_vsa_endpoints, _ROW_ENDPOINT_PROOF[1])):
                try:
                    endpoints = _fresh_vsa_endpoints(self, receipt)
                except MemoryError:
                    endpoints = None  # Optional proof scratch only.
                if endpoints is not None:
                    receipt.matrix = receipt.parallel = receipt.fields = receipt.dense = None
                    for _contact_id, row, column in _ROW_ENDPOINT_STRUCT.iter_unpack(endpoints):
                        self._endpoint(row, column)
                    return
        for contact in self.parallel.iter_contacts():
            self._endpoint(contact.row, contact.column)

    @classmethod
    def from_values(cls, rows: int, columns: int, signs: Iterable[int],
                    strengths: Iterable[int] | None = None, resistance: Iterable[int] | None = None, *, _after_first=None):
        """Pack exact flattened values once; no complete unpacked matrix retained."""
        _integer(rows, "rows")
        _integer(columns, "columns")
        if _after_first is None:
            return cls(rows, columns, *_pack(rows, columns, signs, strengths, resistance))
        if (type(_after_first) is not tuple or len(_after_first) != 2 or _after_first[0] is not _COLD_TILE_HANDOFF
                or cls is not _PACKED_SLICE_TYPES[0]):
            raise TypeError("packed tile continuation is internal to the verified paged reader")
        streams = _pack(rows, columns, signs, strengths, resistance, _after_first=_after_first[1])
        return cls(rows, columns, *streams)

    @property
    def shape(self) -> tuple[int, int]:
        return self.rows, self.columns

    @property
    def row_strides(self) -> tuple[int, int, int]:
        return tuple(_stride(self.columns, bits) for bits in (2, 5, 4))

    @property
    def learned_contact_bits(self) -> int:
        """Logical sign/strength/resistance bits, excluding padding and endpoints."""
        return 11 * (self.rows * self.columns + len(self.parallel))

    @property
    def packed_authoritative_bytes(self) -> int:
        return len(self.signs) + len(self.strengths) + len(self.resistance) + self.parallel.packed_authoritative_bytes

    @property
    def metadata_allowance_bytes(self) -> int:
        """Admission allowance, not a claim to measure interpreter object size."""
        return 1024

    def accounting(self) -> dict:
        stream_bytes = len(self.signs) + len(self.strengths) + len(self.resistance)
        parallel_stream_bytes = len(self.parallel.signs) + len(self.parallel.strengths) + len(self.parallel.resistance)
        return {"logicalContactCount": self.rows * self.columns + len(self.parallel),
            "learnedContactBits": self.learned_contact_bits,
            "rowPaddingBits": (stream_bytes + parallel_stream_bytes) * 8 - self.learned_contact_bits,
            "packedSignBytes": len(self.signs) + len(self.parallel.signs),
            "packedStrengthBytes": len(self.strengths) + len(self.parallel.strengths),
            "packedResistanceBytes": len(self.resistance) + len(self.parallel.resistance),
            "parallelEndpointBytes": len(self.parallel.endpoints),
            "packedAuthoritativeBytes": self.packed_authoritative_bytes,
            "metadataAllowanceBytes": self.metadata_allowance_bytes}

    def _endpoint(self, row: int, column: int):
        _integer(row, "row", 0, self.rows - 1)
        _integer(column, "column", 0, self.columns - 1)

    def contact(self, row: int, column: int) -> UltraContact:
        self._endpoint(row, column)
        return UltraContact(row, column, _read(self.signs, row, column, self.columns, 2) - 1,
            ULTRA_STRENGTH_CODEBOOK[_read(self.strengths, row, column, self.columns, 5)],
            _read(self.resistance, row, column, self.columns, 4))

    def with_parallel_contact(self, row: int, column: int, *, sign: int, strength: int = 1,
                              resistance: int = 0) -> UltraConnectionMatrix:
        return self.with_parallel_contacts((UltraContact(row, column, sign, strength, resistance),))

    def with_parallel_contacts(self, contacts: Iterable[UltraContact]) -> UltraConnectionMatrix:
        """Atomically append distinct contacts in one bounded authority rebuild.

        Incoming identities must be unassigned. Even identical endpoints get
        independent, monotonic identities; a failed iterable publishes none.
        The caller owns admission for this resident replacement generation.
        """
        records = _parallel_append_records(contacts, self.rows, self.columns,
            self.parallel.next_id, limit=MAX_LOCAL_UPDATES)
        if not records:
            return self
        count = len(self.parallel) + len(records)
        def values(attribute):
            for source in (self.parallel.iter_contacts(), records):
                for contact in source:
                    yield getattr(contact, attribute)
        signs, strengths, resistance = _pack(1, count, values("sign"),
            values("strength"), values("resistance"))
        endpoints = bytearray(self.parallel.endpoints)
        for offset, contact in enumerate(records):
            endpoints.extend(_CONTACT_ENDPOINT.pack(self.parallel.next_id + offset,
                contact.row, contact.column))
        return replace(self, parallel=UltraParallelContacts(bytes(endpoints), signs,
            strengths, resistance, self.parallel.next_id + len(records)))

    def without_parallel_contact(self, contact_id: int) -> UltraConnectionMatrix:
        return replace(self, parallel=self.parallel.remove(contact_id))

    def decode_tile(self, row_start: int, row_count: int, column_start: int, column_count: int):
        """Return base-contact integer weights only; parallel contacts stay distinct."""
        _integer(row_start, "tile row start", 0, self.rows)
        _integer(column_start, "tile column start", 0, self.columns)
        _integer(row_count, "tile rows", 0, self.rows - row_start)
        _integer(column_count, "tile columns", 0, self.columns - column_start)
        if (row_count > MAX_TILE_CONTACTS or column_count > MAX_TILE_CONTACTS
                or row_count * column_count > MAX_TILE_CONTACTS):
            raise UltraConnectionError("decoded tile exceeds the bounded contact limit")
        return tuple(tuple((_read(self.signs, row, column, self.columns, 2) - 1)
            * ULTRA_STRENGTH_CODEBOOK[_read(self.strengths, row, column, self.columns, 5)]
            for column in range(column_start, column_start + column_count))
            for row in range(row_start, row_start + row_count))

    def iter_weight_tiles(self, *, tile_rows: int = 32, tile_columns: int = 256):
        _integer(tile_rows, "tile rows", 1, MAX_TILE_CONTACTS)
        _integer(tile_columns, "tile columns", 1, MAX_TILE_CONTACTS)
        if tile_rows * tile_columns > MAX_TILE_CONTACTS:
            raise UltraConnectionError("decoded tile exceeds the bounded contact limit")
        for row in range(0, self.rows, tile_rows):
            for column in range(0, self.columns, tile_columns):
                yield row, column, self.decode_tile(row, min(tile_rows, self.rows - row),
                    column, min(tile_columns, self.columns - column))

    @staticmethod
    def _vector(values, size: int, name: str):
        if isinstance(values, (str, bytes, bytearray)):
            raise UltraConnectionError(f"{name} must be a vector of finite numbers")
        try:
            # Read at most one excess item. A malformed/infinite row must not
            # allocate an unbounded scratch vector before geometry validation.
            vector = tuple(islice(iter(values), size + 1))
        except TypeError as error:
            raise UltraConnectionError(f"{name} must be a vector of finite numbers") from error
        if len(vector) != size:
            raise UltraConnectionError(f"{name} vector has an invalid width")
        for value in vector:
            _number(value, name)
        return vector

    def iter_forward(self, inputs: Iterable[Sequence[Real]], *, tile_rows: int = 32,
                     tile_columns: int = 256, cancelled: Callable[[], bool] | None = None):
        for values in inputs:
            if cancelled is not None and cancelled():
                raise InterruptedError("Ultra packed forward cancelled at a sample boundary")
            vector = self._vector(values, self.columns, "input")
            output = [0] * self.rows
            for row_start, column_start, tile in self.iter_weight_tiles(tile_rows=tile_rows, tile_columns=tile_columns):
                if cancelled is not None and cancelled():
                    raise InterruptedError("Ultra packed forward cancelled at a tile boundary")
                for offset, weights in enumerate(tile):
                    accumulator = output[row_start + offset]
                    for column, weight in enumerate(weights, column_start):
                        accumulator += vector[column] * weight
                    output[row_start + offset] = accumulator
            self._accumulate_forward_repeats(vector, output, cancelled)
            yield output

    def _accumulate_forward_repeats(self, vector, output, cancelled):
        for index, contact in enumerate(self.parallel.iter_contacts()):
            if index % 1024 == 0 and cancelled is not None and cancelled():
                raise InterruptedError("Ultra packed forward cancelled at a sparse page boundary")
            output[contact.row] += vector[contact.column] * contact.weight

    def forward(self, inputs: Iterable[Sequence[Real]], **options):
        return list(self.iter_forward(inputs, **options))

    def iter_input_gradient(self, gradients: Iterable[Sequence[Real]], *, tile_rows: int = 32,
                            tile_columns: int = 256, cancelled: Callable[[], bool] | None = None):
        for values in gradients:
            if cancelled is not None and cancelled():
                raise InterruptedError("Ultra packed transpose cancelled at a sample boundary")
            vector = self._vector(values, self.rows, "gradient")
            output = [0] * self.columns
            for row_start, column_start, tile in self.iter_weight_tiles(tile_rows=tile_rows, tile_columns=tile_columns):
                if cancelled is not None and cancelled():
                    raise InterruptedError("Ultra packed transpose cancelled at a tile boundary")
                for offset, weights in enumerate(tile):
                    for column, weight in enumerate(weights, column_start):
                        output[column] += vector[row_start + offset] * weight
            for index, contact in enumerate(self.parallel.iter_contacts()):
                if index % 1024 == 0 and cancelled is not None and cancelled():
                    raise InterruptedError("Ultra packed transpose cancelled at a sparse page boundary")
                output[contact.column] += vector[contact.row] * contact.weight
            yield output

    def input_gradient(self, gradients: Iterable[Sequence[Real]], **options):
        return list(self.iter_input_gradient(gradients, **options))

    transpose = input_gradient

    def apply_local_updates(self, updates: Iterable[UltraConnectionUpdate]) -> UltraConnectionMatrix:
        """Validate the entire bounded transaction before creating replacement bytes."""
        staged = []
        targets = set()
        for update in updates:
            if len(staged) == MAX_LOCAL_UPDATES:
                raise UltraConnectionError("local update transaction exceeds its bounded contact limit")
            if not isinstance(update, UltraConnectionUpdate):
                raise UltraConnectionError("local update must use UltraConnectionUpdate")
            self._endpoint(update.row, update.column)
            if update.contact_id is None:
                original = self.contact(update.row, update.column)
                target = ("base", update.row, update.column)
            else:
                original = self.parallel.contact(update.contact_id)
                if (original.row, original.column) != (update.row, update.column):
                    raise UltraConnectionError("parallel update endpoint does not match its contact identity")
                target = ("parallel", update.contact_id)
            if target in targets:
                raise UltraConnectionError("duplicate local update target")
            targets.add(target)
            if update.sign is None and update.strength is None and update.resistance is None:
                raise UltraConnectionError("local update has no replacement values")
            sign = original.sign if update.sign is None else _integer(update.sign, "sign", -1, 1)
            strength = original.strength if update.strength is None else _integer(update.strength, "strength", 1, 26)
            resist = original.resistance if update.resistance is None else _integer(update.resistance, "resistance", 0, 15)
            staged.append(UltraContact(update.row, update.column, sign, strength, resist, update.contact_id))
        if not staged:
            return self
        signs, strengths, resistance = bytearray(self.signs), bytearray(self.strengths), bytearray(self.resistance)
        parallel_signs = bytearray(self.parallel.signs)
        parallel_strengths = bytearray(self.parallel.strengths)
        parallel_resistance = bytearray(self.parallel.resistance)
        positions = {contact.contact_id: index for index, contact in enumerate(self.parallel.iter_contacts())
            if ("parallel", contact.contact_id) in targets}
        for contact in staged:
            if contact.contact_id is None:
                row, column, width = contact.row, contact.column, self.columns
                streams = signs, strengths, resistance
            else:
                row, column, width = 0, positions[contact.contact_id], len(self.parallel)
                streams = parallel_signs, parallel_strengths, parallel_resistance
            for stream, bits, value in zip(streams, (2, 5, 4), (contact.sign + 1, contact.strength - 1, contact.resistance)):
                _write(stream, row, column, width, bits, value)
        parallel = UltraParallelContacts(self.parallel.endpoints, bytes(parallel_signs), bytes(parallel_strengths),
            bytes(parallel_resistance), self.parallel.next_id)
        return replace(self, signs=bytes(signs), strengths=bytes(strengths), resistance=bytes(resistance), parallel=parallel)

    def apply_eligibility(self, eligibility: Iterable[UltraEligibility], *, outcome: Real,
                          learning_rate: Real = 1) -> UltraConnectionMatrix:
        """Apply sparse outcome credit directly to discrete signed magnitudes.

        One level requires ``1 + resistance`` units of credit. Subthreshold
        evidence remains the activity owner's responsibility; this codec does
        not silently store a floating residual or weaken unrelated contacts.
        Saturation stays at 26; growth of extra contacts is an explicit owner
        decision, not an implicit loss of stable contact identity.
        """
        _number(outcome, "outcome")
        _number(learning_rate, "learning rate")
        if learning_rate < 0:
            raise UltraConnectionError("learning rate must be nonnegative")
        updates, targets = [], set()
        for entry in eligibility:
            if len(targets) == MAX_LOCAL_UPDATES:
                raise UltraConnectionError("eligibility transaction exceeds its bounded contact limit")
            if not isinstance(entry, UltraEligibility):
                raise UltraConnectionError("eligibility must use UltraEligibility")
            self._endpoint(entry.row, entry.column)
            _number(entry.value, "eligibility")
            contact = self.contact(entry.row, entry.column) if entry.contact_id is None else self.parallel.contact(entry.contact_id)
            if (contact.row, contact.column) != (entry.row, entry.column):
                raise UltraConnectionError("eligibility endpoint does not match its contact identity")
            target = (entry.row, entry.column, entry.contact_id)
            if target in targets:
                raise UltraConnectionError("duplicate eligibility target")
            targets.add(target)
            drive = entry.value * outcome * learning_rate
            _number(drive, "eligibility credit")
            steps = int(abs(drive) // (contact.resistance + 1))
            if steps:
                magnitude = max(-26, min(26, contact.weight + (steps if drive > 0 else -steps)))
                sign = (magnitude > 0) - (magnitude < 0)
                updates.append(UltraConnectionUpdate(entry.row, entry.column, sign=sign,
                    strength=abs(magnitude) if magnitude else contact.strength, contact_id=entry.contact_id))
        return self.apply_local_updates(updates)

    def snapshot(self) -> dict:
        """Versioned non-executable snapshot; immutable byte values are shared."""
        return {"format": ULTRA_CONNECTION_FORMAT, "version": ULTRA_CONNECTION_VERSION,
            "shape": self.shape, "strengthCodebook": ULTRA_STRENGTH_CODEBOOK,
            "signs": self.signs, "strengths": self.strengths, "resistance": self.resistance,
            "parallel": self.parallel.snapshot()}

    @classmethod
    def from_snapshot(cls, snapshot: Mapping) -> UltraConnectionMatrix:
        if not isinstance(snapshot, Mapping) or set(snapshot) != _SNAPSHOT_FIELDS:
            raise UltraConnectionError("Ultra snapshot fields are invalid")
        if (snapshot["format"] != ULTRA_CONNECTION_FORMAT or type(snapshot["version"]) is not int
                or snapshot["version"] != ULTRA_CONNECTION_VERSION):
            raise UltraConnectionError("Ultra snapshot format or version is unsupported")
        if type(snapshot["shape"]) not in (tuple, list) or len(snapshot["shape"]) != 2:
            raise UltraConnectionError("Ultra snapshot shape must contain two dimensions")
        codebook = snapshot["strengthCodebook"]
        if (type(codebook) not in (tuple, list) or any(type(value) is not int for value in codebook)
                or tuple(codebook) != ULTRA_STRENGTH_CODEBOOK):
            raise UltraConnectionError("Ultra snapshot strength codebook is unsupported")
        return cls(*snapshot["shape"], snapshot["signs"], snapshot["strengths"], snapshot["resistance"],
            UltraParallelContacts.from_snapshot(snapshot["parallel"]))

    def identity(self) -> str:
        """Streaming hash binds dimensions, version, values and stable contacts."""
        digest = hashlib.sha256()
        digest.update(ULTRA_CONNECTION_FORMAT.encode("ascii"))
        digest.update(struct.pack("<IQQQ", ULTRA_CONNECTION_VERSION, self.rows, self.columns, len(self.parallel)))
        digest.update(self.parallel.next_id.to_bytes(9, "little"))
        for stream in (self.signs, self.strengths, self.resistance, self.parallel.endpoints,
                       self.parallel.signs, self.parallel.strengths, self.parallel.resistance):
            digest.update(stream)
        return digest.hexdigest()


# Capture definitions here, not at the first lazy native-kernel import: backend
# extensions may replace a contact reader/codec before that import. Such custom
# semantics must keep their original per-contact path instead of being bypassed
# by a raw-byte optimization. These are identities, not persisted authorities.
_PACKED_SLICE_MODULE_BINDINGS = tuple((name, globals()[name], globals()[name].__code__, globals()[name].__defaults__)
    for name in ("_integer", "_stride", "_read", "_write", "_pack", "_validate_stream", "_validate_streams"))
_PACKED_SLICE_METHOD_BINDINGS = tuple((name, UltraConnectionMatrix.__dict__[name],
    (UltraConnectionMatrix.__dict__[name].__func__ if name == "from_values"
     else UltraConnectionMatrix.__dict__[name]).__code__,
    (UltraConnectionMatrix.__dict__[name].__func__ if name == "from_values"
     else UltraConnectionMatrix.__dict__[name]).__defaults__)
    for name in ("contact", "_endpoint", "from_values", "__init__", "__post_init__"))
_PACKED_SLICE_TYPES = (UltraConnectionMatrix, UltraContact, UltraContact.__init__, UltraContact.__init__.__code__)
_PACKED_SLICE_PARALLEL_TYPE = UltraParallelContacts
_PACKED_SLICE_PARALLEL_BINDINGS = tuple((name, UltraParallelContacts.__dict__[name],
    UltraParallelContacts.__dict__[name].__code__, UltraParallelContacts.__dict__[name].__defaults__)
    for name in ("__init__", "__post_init__", "__len__", "iter_contacts"))
_PACKED_SLICE_CLOSURES = tuple((function, function.__closure__,
    tuple(cell.cell_contents for cell in function.__closure__ or ()))
    for function in (*[function for _name, function, _code, _defaults in _PACKED_SLICE_MODULE_BINDINGS],
        *[(descriptor.__func__ if name == "from_values" else descriptor)
            for name, descriptor, _code, _defaults in _PACKED_SLICE_METHOD_BINDINGS],
        UltraContact.__init__, *[function for _name, function, _code, _defaults in _PACKED_SLICE_PARALLEL_BINDINGS]))
_PACKED_SLICE_CODEBOOK = ULTRA_STRENGTH_CODEBOOK
_PACKED_SLICE_CALLBACK = _slice_instrumentation.python_callbacks_clear
_PACKED_SLICE_CALLBACK_BINDINGS = tuple((name, function, function.__code__, function.__defaults__)
    for name, function in vars(_slice_instrumentation).items()
    if type(function) is FunctionType and function.__module__ == _slice_instrumentation.__name__)
_PACKED_SLICE_ATTRIBUTES = tuple((owner, name, owner.__dict__.get(name))
    for owner, names in ((UltraConnectionMatrix, ("__dict__", "__getattribute__", "__getattr__",
        "rows", "columns", "signs", "strengths", "resistance")),
        (UltraContact, ("__getattribute__", "__getattr__", "row", "column", "sign", "strength", "resistance")),
        (UltraParallelContacts, ("__getattribute__", "__getattr__", "endpoints", "signs", "strengths", "resistance", "next_id")))
    for name in names)


def _packed_slice_callbacks_clear(codes):
    """Fresh observer proof; code metadata never certifies a cached clear state."""
    if type(codes) is not tuple or _PACKED_SLICE_OBSERVER_CODES is None:
        return False
    for name, function, code, defaults in _PACKED_SLICE_CALLBACK_BINDINGS:
        if (vars(_slice_instrumentation).get(name) is not function
                or function.__code__ is not code or function.__defaults__ is not defaults):
            return False
    if _PACKED_SLICE_CALLBACK is not _slice_instrumentation.python_callbacks_clear:
        return False
    return _PACKED_SLICE_CALLBACK((*_PACKED_SLICE_OBSERVER_CODES, *codes))


def _canonical_packed_slice_codec(*, callback_codes=(), _quiet=False):
    if (UltraConnectionMatrix is not _PACKED_SLICE_TYPES[0] or UltraContact is not _PACKED_SLICE_TYPES[1]
            or UltraContact.__init__ is not _PACKED_SLICE_TYPES[2]
            or not (_slice_runtime.matches(UltraContact.__init__, _COLD_CODEC_IDS[_PACKED_SLICE_TYPES[3]]) if _quiet
                    else getattr(UltraContact.__init__, "__code__", None) is _PACKED_SLICE_TYPES[3])
            or UltraParallelContacts is not _PACKED_SLICE_PARALLEL_TYPE
            or ULTRA_STRENGTH_CODEBOOK is not _PACKED_SLICE_CODEBOOK):
        return False
    for owner, name, value in _PACKED_SLICE_ATTRIBUTES:
        if owner.__dict__.get(name) is not value:
            return False
    for name, function, code, defaults in _PACKED_SLICE_MODULE_BINDINGS:
        actual = globals().get(name)
        if (actual is not function or not (_slice_runtime.matches(actual, _COLD_CODEC_IDS[code]) if _quiet
                else getattr(actual, "__code__", None) is code)
                or not (_slice_runtime.matches_defaults(actual, _COLD_CODEC_DEFAULT_IDS[code]) if _quiet
                        else actual.__defaults__ is defaults)):
            return False
    for name, descriptor, code, defaults in _PACKED_SLICE_METHOD_BINDINGS:
        actual = UltraConnectionMatrix.__dict__.get(name)
        if actual is not descriptor:
            return False
        function = actual.__func__ if name == "from_values" else actual
        if (not (_slice_runtime.matches(function, _COLD_CODEC_IDS[code]) if _quiet
                 else getattr(function, "__code__", None) is code)
                or not (_slice_runtime.matches_defaults(function, _COLD_CODEC_DEFAULT_IDS[code]) if _quiet
                        else function.__defaults__ is defaults)):
            return False
    for name, function, code, defaults in _PACKED_SLICE_PARALLEL_BINDINGS:
        if (UltraParallelContacts.__dict__.get(name) is not function
                or not (_slice_runtime.matches(function, _COLD_CODEC_IDS[code]) if _quiet else function.__code__ is code)
                or not (_slice_runtime.matches_defaults(function, _COLD_CODEC_DEFAULT_IDS[code]) if _quiet
                        else function.__defaults__ is defaults)):
            return False
    for function, cells, values in _PACKED_SLICE_CLOSURES:
        if function.__closure__ is not cells:
            return False
        try:
            if any(cell.cell_contents is not value for cell, value in zip(cells or (), values)):
                return False
        except ValueError:
            return False
    if _quiet:
        # This lane was reached from _pack's inline, live 3.11-only proof.
        return (_COLD_RUNTIME and _slice_runtime.configured() and not gc.callbacks
                and sys.getprofile is _COLD_PROFILE and sys.gettrace is _COLD_TRACE
                and _cold_profile() is None and _cold_trace() is None and getattr(sys, "monitoring", None) is None)
    if (_packed_slice_callbacks_clear is not _PACKED_SLICE_OBSERVER_ENTRY[0]
            or _packed_slice_callbacks_clear.__code__ is not _PACKED_SLICE_OBSERVER_ENTRY[1]):
        return False
    return _packed_slice_callbacks_clear(callback_codes)


_PACKED_SLICE_OBSERVER_CODES = _slice_instrumentation.callback_code_tree((
    *(code for _name, _function, code, _defaults in _PACKED_SLICE_MODULE_BINDINGS),
    *(code for _name, _descriptor, code, _defaults in _PACKED_SLICE_METHOD_BINDINGS),
    *(code for _name, _function, code, _defaults in _PACKED_SLICE_PARALLEL_BINDINGS),
    UltraContact.__init__.__code__, UltraConnectionMatrix.__post_init__.__code__,
    _validate_stream.__code__, _validate_streams.__code__,
    _packed_slice_callbacks_clear.__code__, _canonical_packed_slice_codec.__code__,
    *(code for _name, _function, code, _defaults in _PACKED_SLICE_CALLBACK_BINDINGS)))
_PACKED_SLICE_OBSERVER_ENTRY = (_packed_slice_callbacks_clear, _packed_slice_callbacks_clear.__code__)
_PACKED_SLICE_CODEC_ENTRY = (_canonical_packed_slice_codec, _canonical_packed_slice_codec.__code__)
_COLD_CODEC_IDS = {code: id(code) for code in (_PACKED_SLICE_OBSERVER_CODES or ())} if _COLD_RUNTIME else {}
_COLD_CODEC_DEFAULT_IDS = {code: None if defaults is None else id(defaults) for _, _, code, defaults in (
    *_PACKED_SLICE_MODULE_BINDINGS, *_PACKED_SLICE_METHOD_BINDINGS, *_PACKED_SLICE_PARALLEL_BINDINGS)} if _COLD_RUNTIME else {}

# A fresh, invocation-local VSA row decode may prove the discarded contact
# values have no effect. The underlying packed validators still run exactly.
_ROW_ENDPOINT_SCOPE = ContextVar("omni_ultra_fresh_vsa_row_endpoints", default=None)
_row_pending = partial(_ROW_ENDPOINT_SCOPE.get)
_row_type, _row_len, _row_range = type, len, range
_row_refcount = getattr(sys, "getrefcount", None)
_ROW_ENDPOINT_MIN = 256
_row_frombytes = int.from_bytes
_ROW_ENDPOINT_STRUCT = _CONTACT_ENDPOINT
_ROW_STRENGTH_MASK80 = ((1 << 640) - 1) // 31
_ROW_EXTENSION_WITNESS = _row_extensions.ordinary_native_observers_qualified
_ROW_EXTENSION_CODE = id(_ROW_EXTENSION_WITNESS.__code__)
_ROW_CODEC_WITNESS = _canonical_packed_slice_codec
_ROW_CODEC_CODE = id(_ROW_CODEC_WITNESS.__code__)
_ROW_CODEC_KWDEFAULTS = _ROW_CODEC_WITNESS.__kwdefaults__
_ROW_CODEC_KWDEFAULTS_ID = id(_ROW_CODEC_KWDEFAULTS)
_ROW_BUILTIN_BINDINGS = tuple((name, getattr(_row_builtins, name))
    for name in ("type", "len", "int", "bytes", "str", "tuple", "range", "enumerate", "any", "zip", "getattr", "isinstance", "divmod"))
_ROW_EXTRA_CLASS_PINS = tuple((owner, name, owner.__dict__.get(name)) for owner, names in (
    (UltraConnectionMatrix, ("parallel", "__new__", "__setattr__")),
    (UltraParallelContacts, ("__dict__", "__new__", "__setattr__", "__del__")),
    (UltraContact, ("__dict__", "__new__", "__setattr__", "__del__", "contact_id")),
) for name in names)
_ROW_MATRIX_FIELDS = ("rows", "columns", "signs", "strengths", "resistance", "parallel")
_ROW_PARALLEL_FIELDS = ("endpoints", "signs", "strengths", "resistance", "next_id")
# CPython 3.11.9 owned construction: matrix, Parallel, capability, dicts.
# A debugger/observer retaining any of those mutable objects stays literal.
_ROW_REFS = (6, 8, 6, 3, 3)


def _row_object_dict(value):
    return object.__getattribute__(value, "__dict__")


class _FreshVsaRow:
    __slots__ = ("matrix", "parallel", "fields", "dense")

    def __init__(self, parallel, fields, dense):
        self.matrix, self.parallel, self.fields, self.dense = None, parallel, fields, dense


def _fresh_vsa_endpoints(matrix, receipt):
    # Unknown runtime, observers or definitions keep the literal loop. Use the
    # startup-bound quiet witnesses, never inspect audited __code__/defaults.
    if (not _slice_runtime.configured()
            or _row_extensions.ordinary_native_observers_qualified is not _ROW_EXTENSION_WITNESS
            or not _slice_runtime.matches(_ROW_EXTENSION_WITNESS, _ROW_EXTENSION_CODE)
            or not _ROW_EXTENSION_WITNESS() or gc.callbacks
            or _CONTACT_ENDPOINT is not _ROW_ENDPOINT_STRUCT
            or _row_refcount is None or getattr(sys, "getrefcount", None) is not _row_refcount
            or _canonical_packed_slice_codec is not _ROW_CODEC_WITNESS
            or not _slice_runtime.matches(_ROW_CODEC_WITNESS, _ROW_CODEC_CODE)
            or not _slice_runtime.matches_kwdefaults(_ROW_CODEC_WITNESS, _ROW_CODEC_KWDEFAULTS_ID)):
        return None
    for name, value in _ROW_BUILTIN_BINDINGS:
        if _row_builtins.__dict__.get(name) is not value or globals().get(name, value) is not value:
            return None
    if (any(_row_type(key) is not str for key in _ROW_CODEC_KWDEFAULTS)
            or tuple(_ROW_CODEC_KWDEFAULTS) != ("callback_codes", "_quiet")
            or _row_type(_ROW_CODEC_KWDEFAULTS["callback_codes"]) is not tuple
            or _ROW_CODEC_KWDEFAULTS["callback_codes"]
            or _ROW_CODEC_KWDEFAULTS["_quiet"] is not False):
        return None
    for owner, name, value in _ROW_EXTRA_CLASS_PINS:
        if owner.__dict__.get(name) is not value:
            return None
    if not _ROW_CODEC_WITNESS(_quiet=True) or receipt.matrix is not matrix:
        return None
    parallel = receipt.parallel
    if (_row_type(parallel) is not _PACKED_SLICE_PARALLEL_TYPE
            or _row_type(receipt.fields) is not tuple or _row_len(receipt.fields) != 5
            or _row_type(receipt.dense) is not tuple or _row_len(receipt.dense) != 4):
        return None
    endpoints, signs, strengths, resistance, _next = receipt.fields
    width, dense_signs, dense_strengths, dense_resistance = receipt.dense
    row_fields, parallel_fields = _row_object_dict(matrix), _row_object_dict(parallel)
    if (any(_row_type(key) is not str for key in row_fields)
            or any(_row_type(key) is not str for key in parallel_fields)
            or tuple(row_fields) != _ROW_MATRIX_FIELDS or row_fields["parallel"] is not parallel
            or row_fields["rows"] is not _ROW_ONE or row_fields["columns"] is not width
            or row_fields["signs"] is not dense_signs or row_fields["strengths"] is not dense_strengths
            or row_fields["resistance"] is not dense_resistance
            or tuple(parallel_fields) != _ROW_PARALLEL_FIELDS
            or parallel_fields["endpoints"] is not endpoints or parallel_fields["signs"] is not signs
            or parallel_fields["strengths"] is not strengths or parallel_fields["resistance"] is not resistance
            or parallel_fields["next_id"] is not _next):
        return None
    references = (_row_refcount(matrix), _row_refcount(parallel), _row_refcount(receipt),
        _row_refcount(row_fields), _row_refcount(parallel_fields))
    if references != _ROW_REFS or _row_weakrefs(matrix) or _row_weakrefs(parallel):
        return None
    # Stock validation can invoke an audit hook; don't rely on its having
    # seen the same inputs. Independently prove the omitted immutable reads
    # are total. Invalid lanes fall back BEFORE the first _endpoint call.
    if any(_row_type(value) is not bytes for value in receipt.fields[:4]):
        return None
    sizes = _row_len(endpoints), _row_len(signs), _row_len(strengths), _row_len(resistance)
    count, tail = divmod(sizes[0], 24)
    if tail or count < _ROW_ENDPOINT_MIN or sizes[1:] != tuple((count * bits + 7) // 8 for bits in (2, 5, 4)):
        return None
    for offset in _row_range(0, sizes[2], 80):
        word = _row_frombytes(strengths[offset:offset + 80], "little")
        if (word >> 4) & (word >> 3) & ((word >> 2) | (word >> 1)) & _ROW_STRENGTH_MASK80:
            return None
    if gc.callbacks or _cold_profile() is not None or _cold_trace() is not None:
        return None
    return endpoints


_ROW_ENDPOINT_PROOF = (_fresh_vsa_endpoints, id(_fresh_vsa_endpoints.__code__))
_ROW_ONE = 1

_PROJECTION_COUNT_MIN = 4096
_projection_sum, _projection_any, _projection_tuple = sum, any, tuple
_projection_int, _projection_str, _projection_bytes = int, str, bytes
_projection_divmod, _projection_globals = divmod, globals
_projection_object_getattribute = object.__getattribute__
_PROJECTION_MATRIX_DICT = UltraConnectionMatrix.__dict__.get("__dict__")
_PROJECTION_PARALLEL_DICT = UltraParallelContacts.__dict__.get("__dict__")
_PROJECTION_CONTACT_MROS = tuple((cls, cls.__mro__)
    for cls in (UltraConnectionMatrix, UltraParallelContacts, UltraContact))


def _quiet_resident_projection_repeat_count(matrix, row, rows, column, columns):
    """Count the same resident contacts for one original tile RAM grant."""
    if (_row_type(matrix) is not _PACKED_SLICE_TYPES[0]
            or UltraConnectionMatrix is not _PACKED_SLICE_TYPES[0]
            or UltraParallelContacts is not _PACKED_SLICE_PARALLEL_TYPE
            or UltraConnectionMatrix.__dict__.get("__dict__") is not _PROJECTION_MATRIX_DICT
            or UltraParallelContacts.__dict__.get("__dict__") is not _PROJECTION_PARALLEL_DICT
            or _projection_any(_row_type(value) is not _projection_int for value in (row, rows, column, columns))):
        return None
    row_fields = _projection_object_getattribute(matrix, "__dict__")
    if (_projection_any(_row_type(key) is not _projection_str for key in row_fields)
            or _projection_tuple(row_fields) != _ROW_MATRIX_FIELDS):
        return None
    parallel = row_fields["parallel"]
    if _row_type(parallel) is not _PACKED_SLICE_PARALLEL_TYPE:
        return None
    fields = _projection_object_getattribute(parallel, "__dict__")
    if (_projection_any(_row_type(key) is not _projection_str for key in fields)
            or _projection_tuple(fields) != _ROW_PARALLEL_FIELDS):
        return None
    endpoints = fields["endpoints"]
    if _row_type(endpoints) is not _projection_bytes or _row_len(endpoints) < _PROJECTION_COUNT_MIN * 24:
        return None
    if (not _slice_runtime.configured() or gc.callbacks
            or _row_extensions.ordinary_native_observers_qualified is not _ROW_EXTENSION_WITNESS
            or not _slice_runtime.matches(_ROW_EXTENSION_WITNESS, _ROW_EXTENSION_CODE)
            or not _ROW_EXTENSION_WITNESS() or _CONTACT_ENDPOINT is not _ROW_ENDPOINT_STRUCT
            or _canonical_packed_slice_codec is not _ROW_CODEC_WITNESS
            or not _slice_runtime.matches(_ROW_CODEC_WITNESS, _ROW_CODEC_CODE)
            or not _slice_runtime.matches_kwdefaults(_ROW_CODEC_WITNESS, _ROW_CODEC_KWDEFAULTS_ID)):
        return None
    for name, value in _ROW_BUILTIN_BINDINGS:
        if _row_builtins.__dict__.get(name) is not value or _projection_globals().get(name, value) is not value:
            return None
    if (any(_row_type(key) is not str for key in _ROW_CODEC_KWDEFAULTS)
            or tuple(_ROW_CODEC_KWDEFAULTS) != ("callback_codes", "_quiet")
            or _row_type(_ROW_CODEC_KWDEFAULTS["callback_codes"]) is not tuple
            or _ROW_CODEC_KWDEFAULTS["callback_codes"]
            or _ROW_CODEC_KWDEFAULTS["_quiet"] is not False
            or any(cls.__mro__ is not mro for cls, mro in _PROJECTION_CONTACT_MROS)
            or any(owner.__dict__.get(name) is not value for owner, name, value in _ROW_EXTRA_CLASS_PINS)
            or not _ROW_CODEC_WITNESS(_quiet=True)):
        return None
    streams = fields["signs"], fields["strengths"], fields["resistance"]
    if any(_row_type(stream) is not bytes for stream in streams):
        return None
    length, tail = _projection_divmod(_row_len(endpoints), 24)
    if tail or tuple(_row_len(stream) for stream in streams) != tuple((length * bits + 7) // 8 for bits in (2, 5, 4)):
        return None
    # These reads no longer need to run only when the same original packed
    # streams are complete and every omitted strength lookup is total.
    strengths = streams[1]
    for offset in _row_range(0, _row_len(strengths), 80):
        word = _row_frombytes(strengths[offset:offset + 80], "little")
        if (word >> 4) & (word >> 3) & ((word >> 2) | (word >> 1)) & _ROW_STRENGTH_MASK80:
            return None
    if gc.callbacks or _cold_profile() is not None or _cold_trace() is not None:
        return None
    row_end, column_end = row + rows, column + columns
    return _projection_sum(1 for _, r, c in _ROW_ENDPOINT_STRUCT.iter_unpack(endpoints)
                           if row <= r < row_end and column <= c < column_end)

# Definition-time authority for the optional scorer's skipped scalar reads.
_PAGED_SCORE_WEIGHT = UltraContact.__dict__['weight']
_PAGED_SCORE_WEIGHT_CODE = _PAGED_SCORE_WEIGHT.fget.__code__
_PAGED_SCORE_CELLS = UltraContact.__init__.__closure__
_PAGED_SCORE_DEFINITIONS = (UltraConnectionMatrix, UltraContact, ULTRA_STRENGTH_CODEBOOK,
    tuple((namespace, name, namespace[name], namespace[name].__code__, id(namespace[name].__code__))
        for namespace, names in ((globals(), ('_integer', '_read', '_stride')),
            (UltraConnectionMatrix.__dict__, ('contact', '_endpoint')),
            (UltraContact.__dict__, ('__init__',))) for name in names),
    tuple((cls, cls.__mro__, tuple((name, cls.__dict__.get(name)) for name in names))
        for cls, names in ((UltraConnectionMatrix, ('__getattribute__', '__getattr__', '__dict__',
            'rows', 'columns', 'signs', 'strengths', 'resistance')),
            (UltraContact, ('__getattribute__', '__getattr__', '__new__', '__setattr__', '__del__',
                '__dict__', 'row', 'column', 'sign', 'strength', 'resistance', 'contact_id', 'weight')))),
    _PAGED_SCORE_CELLS, tuple(cell.cell_contents for cell in _PAGED_SCORE_CELLS),
    _PAGED_SCORE_WEIGHT, _PAGED_SCORE_WEIGHT_CODE, id(_PAGED_SCORE_WEIGHT_CODE), _integer.__builtins__)
