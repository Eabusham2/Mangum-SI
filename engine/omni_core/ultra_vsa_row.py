"""Ultra-only VSA rows over the actual sign2/strength5/resistance4 codec.

The row is the learned vector authority, not a second memory or an answering
lookup. Repeated coordinates retain independent monotonic contact identities.
Native16 payloads are accepted only by the explicit new-row sign bootstrap,
never by the durable Ultra decoder. No floating learned master is retained.
"""
from __future__ import annotations

import gc as _score_gc
import hashlib
from functools import partial
import json
import math
import struct
import sys as _score_sys

from .acceleration import acceleration_enabled
from . import jsonl_span_runtime as _score_runtime
from . import ultra_connections as _score_contacts
from .ultra_connections import (UltraConnectionMatrix, UltraParallelContacts, UltraConnectionUpdate,
    UltraContact, MAX_LOCAL_UPDATES)


MAGIC = b"\xffOU3"
HEADER = struct.Struct("<4sQQ")
HEADER_BYTES = HEADER.size + 9
FORMAT = "omni-ultra-vsa-row"
_ROW_ENDPOINT_MIN = _score_contacts._ROW_ENDPOINT_MIN
_ROW_ENDPOINT_READY = _score_contacts._COLD_RUNTIME and _score_contacts._row_refcount is not None
_ROW_ENDPOINT_CONTEXT = _score_contacts._ROW_ENDPOINT_SCOPE
_row_scope_set, _row_scope_reset = partial(_ROW_ENDPOINT_CONTEXT.set), partial(_ROW_ENDPOINT_CONTEXT.reset)
_ROW_CONSTRUCTOR = UltraConnectionMatrix
_ROW_PARALLEL = UltraParallelContacts
_ROW_RECEIPT = _score_contacts._FreshVsaRow
_ROW_REFCOUNT, _ROW_WEAKREFS = _score_contacts._row_refcount, _score_contacts._row_weakrefs
_row_tuple = tuple


def matrix_payload(matrix):
    if type(matrix) is not UltraConnectionMatrix or matrix.rows != 1:
        raise ValueError("Ultra VSA row requires one actual resident packed codec row")
    parallel = matrix.parallel
    return (HEADER.pack(MAGIC, matrix.columns, len(parallel)) + parallel.next_id.to_bytes(9, "little")
        + matrix.signs + matrix.strengths + matrix.resistance + parallel.endpoints
        + parallel.signs + parallel.strengths + parallel.resistance)


def row_matrix(payload, dimensions):
    if type(payload) is not bytes or type(dimensions) is not int or dimensions < 1 or len(payload) < HEADER_BYTES:
        raise ValueError("Ultra VSA row payload is incomplete")
    magic, width, count = HEADER.unpack_from(payload)
    if magic != MAGIC or width != dimensions: raise ValueError("Ultra VSA row format/dimensions differ")
    sizes = tuple((dimensions * bits + 7) // 8 for bits in (2, 5, 4)) + (count * 24,) + tuple((count * bits + 7) // 8 for bits in (2, 5, 4))
    if len(payload) != HEADER_BYTES + sum(sizes): raise ValueError("Ultra VSA row closure/length differs")
    next_id = int.from_bytes(payload[HEADER.size:HEADER_BYTES], "little")
    parts, offset = [], HEADER_BYTES
    for size in sizes: parts.append(payload[offset:offset + size]); offset += size
    if (acceleration_enabled() and _ROW_ENDPOINT_READY and count >= _ROW_ENDPOINT_MIN
            and _score_sys.getprofile is _score_runtime.PROFILE and _score_sys.gettrace is _score_runtime.TRACE
            and _score_runtime.profile() is None and _score_runtime.trace() is None
            and not _score_gc.callbacks and _score_runtime.configured()
            and UltraConnectionMatrix is _ROW_CONSTRUCTOR and UltraParallelContacts is _ROW_PARALLEL
            and _score_contacts._row_extensions.ordinary_native_observers_qualified is _score_contacts._ROW_EXTENSION_WITNESS
            and _score_runtime.matches(_score_contacts._ROW_EXTENSION_WITNESS, _score_contacts._ROW_EXTENSION_CODE)
            and _score_contacts._ROW_EXTENSION_WITNESS()):
        # Preserve the literal argument/factory capture before the existing
        # Parallel constructor can invoke any diagnostic audit.
        factory = UltraConnectionMatrix
        try:
            base, fields = _row_tuple(parts[:3]), (*parts[3:], next_id)
        except MemoryError:
            return factory(1, dimensions, *parts[:3], UltraParallelContacts(*parts[3:], next_id))
        parallel = UltraParallelContacts(*fields)
        if (_score_sys.getprofile is _score_runtime.PROFILE and _score_sys.gettrace is _score_runtime.TRACE
                and _score_runtime.profile() is None and _score_runtime.trace() is None
                and not _score_gc.callbacks and _score_sys.getrefcount is _ROW_REFCOUNT
                and _ROW_REFCOUNT(parallel) == 2 and not _ROW_WEAKREFS(parallel)):
            try:
                receipt = _ROW_RECEIPT(parallel, fields, (dimensions, *base))
                token = _row_scope_set(receipt)
            except MemoryError:
                pass
            else:
                try:
                    return factory(1, dimensions, base[0], base[1], base[2], parallel)
                finally:
                    # Reset alone is insufficient for an escaped copy_context().
                    receipt.fields = receipt.parallel = receipt.matrix = receipt.dense = None
                    _row_scope_reset(token)
        return factory(1, dimensions, *base, parallel)
    return UltraConnectionMatrix(1, dimensions, *parts[:3], UltraParallelContacts(*parts[3:], next_id))


def initial_payload(signs, dimensions):
    """Explicit new-row bootstrap from canonical signs, not an old-state load."""
    from .packed_vsa_vectors import _validate_packed_row
    if type(signs) is not bytes: raise ValueError("new Ultra VSA signs must be immutable packed bytes")
    _validate_packed_row(signs, dimensions)
    matrix = UltraConnectionMatrix.from_values(1, dimensions,
        (((signs[index // 4] >> (2 * (index % 4))) & 3) - 1 for index in range(dimensions)))
    return matrix_payload(matrix)


def iter_weighted_levels(payload, dimensions, *, _paged_score=None):
    matrix = row_matrix(payload, dimensions)
    repeats = {}
    for contact in matrix.parallel.iter_contacts(): repeats[contact.column] = repeats.get(contact.column, 0) + contact.weight
    # Keep the original decode and repeat reduction above. Its existing audit
    # hooks may have installed a debugger or changed the dependencies.
    if (acceleration_enabled() and _paged_score is _score_key and _score_legacy and _score_sys.getprofile is _score_runtime.PROFILE
            and _score_sys.gettrace is _score_runtime.TRACE
            and _score_profile() is None and _score_trace() is None):
        try:
            grouped = _score_underlying_reads_are_literal(matrix, dimensions, repeats)
        except MemoryError:
            grouped = False  # Original validation has run. Do not replay it.
        if grouped:
            signs, strengths, resistance = matrix.signs, matrix.strengths, matrix.resistance
            tail = dimensions - dimensions % 8
            for coordinate in range(0, tail, 8):
                sign_at, strength_at, resistance_at = coordinate // 4, coordinate * 5 // 8, coordinate // 2
                try:
                    sign_word = int.from_bytes(signs[sign_at:sign_at + 2], 'little')
                    strength_word = int.from_bytes(strengths[strength_at:strength_at + 5], 'little')
                    resistance_word = int.from_bytes(resistance[resistance_at:resistance_at + 4], 'little')
                except MemoryError:
                    tail = coordinate  # No item from this group has been consumed.
                    break
                for column in range(coordinate, coordinate + 8):
                    matrix._endpoint(0, column)
                    yield _score_contact(0, column, (sign_word & 3) - 1,
                        _score_codebook[strength_word & 31], resistance_word & 15).weight + repeats.get(column, 0)
                    sign_word >>= 2
                    strength_word >>= 5
                    resistance_word >>= 4
            for coordinate in range(tail, dimensions):
                yield matrix.contact(0, coordinate).weight + repeats.get(coordinate, 0)
            return
    for coordinate in range(dimensions): yield matrix.contact(0, coordinate).weight + repeats.get(coordinate, 0)


def weighted_levels(payload, dimensions):
    import torch
    return torch.tensor(tuple(iter_weighted_levels(payload, dimensions)), dtype=torch.int64)


def activity(payload, dimensions):
    import torch
    values = weighted_levels(payload, dimensions).to(torch.float32)
    norm = values.norm()
    return values / norm if float(norm) else values


def adapt_payload(payload, target, rate, dimensions, *, seed, identifier, updates, zero_deadband):
    """The native seeded stochastic blend, with actual per-contact26 levels."""
    import torch
    from .packed_vsa_vectors import quantize_vsa_vector, _splitmix64
    if type(rate) not in (int, float) or not math.isfinite(rate) or not 0 <= rate <= 1:
        raise ValueError("Ultra VSA rate must be finite and within [0,1]")
    matrix = row_matrix(payload, dimensions)
    desired = quantize_vsa_vector(target, dimensions, zero_deadband=zero_deadband)
    raw = torch.as_tensor(target).detach().to(device="cpu", dtype=torch.float64).reshape(-1)
    masked = raw * desired.ne(0).to(torch.float64)
    selected = masked[desired.ne(0)].abs()
    if not selected.numel(): goals = torch.zeros(dimensions, dtype=torch.float64)
    elif bool(selected.eq(selected[0]).all()): goals = desired.to(torch.float64)
    else: goals = masked * (math.sqrt(selected.numel()) / float(masked.norm()))
    previous = weighted_levels(payload, dimensions)
    if rate == 0 or bool((previous.to(torch.float64) - goals).abs().le(1e-12).all()): return payload, False
    by_coordinate = {}
    for contact in matrix.parallel.iter_contacts(): by_coordinate.setdefault(contact.column, []).append(contact)
    digest = hashlib.sha256(json.dumps([seed, identifier, updates], ensure_ascii=False, separators=(",", ":")).encode()).digest()
    random, replacements, additions = int.from_bytes(digest[:8], "little"), [], []
    for coordinate, (old, goal) in enumerate(zip(previous.tolist(), goals.tolist())):
        contacts = [matrix.contact(0, coordinate), *by_coordinate.get(coordinate, ())]
        resistance = min(contact.resistance for contact in contacts)
        expectation = old + float(rate) / (1 + resistance / 16) * (goal - old)
        random, draw = _splitmix64(random)
        lower = math.floor(expectation)
        delta = lower + int(draw < expectation - lower) - old
        if not delta: continue
        contacts.sort(key=lambda contact: (contact.resistance, -1 if contact.contact_id is None else contact.contact_id))
        for contact in contacts:
            updated = max(-26, min(26, contact.weight + delta))
            used = updated - contact.weight
            if not used: continue
            sign = (updated > 0) - (updated < 0)
            replacements.append(UltraConnectionUpdate(0, coordinate, sign=sign, strength=max(1, abs(updated)),
                resistance=min(15, contact.resistance + 1), contact_id=contact.contact_id))
            delta -= used
            if not delta: break
        while delta:
            amount, sign = min(26, abs(delta)), 1 if delta > 0 else -1
            additions.append(UltraContact(0, coordinate, sign, amount, 0))
            delta -= sign * amount
    for start in range(0, len(replacements), MAX_LOCAL_UPDATES): matrix = matrix.apply_local_updates(replacements[start:start + MAX_LOCAL_UPDATES])
    for start in range(0, len(additions), MAX_LOCAL_UPDATES): matrix = matrix.with_parallel_contacts(additions[start:start + MAX_LOCAL_UPDATES])
    return matrix_payload(matrix), True


def accounting(payload, dimensions):
    matrix = row_matrix(payload, dimensions)
    values = matrix.accounting()
    learned = values["packedSignBytes"] + values["packedStrengthBytes"] + values["packedResistanceBytes"]
    return {"baseContacts": dimensions, "repeatedContacts": len(matrix.parallel),
        "learnedBytes": learned, "structuralBytes": HEADER_BYTES + values["parallelEndpointBytes"],
        "allocatedStateBytes": len(payload), "connectionStateBytes": values["packedStrengthBytes"] + values["packedResistanceBytes"],
        "strengthLevels": 26, "strengthBits": 5, "resistanceBits": 4, "parallelNextId": matrix.parallel.next_id}


# Only the owned two-pass paged scorer can request this optional decoder lane.
_score_profile = _score_runtime.profile
_score_trace = _score_runtime.trace
(_score_matrix, _score_contact, _score_codebook, _score_bindings, _score_layouts,
    _score_constructor_cells, _score_constructor_values, _score_weight,
    _score_weight_code, _score_weight_address, _score_type_builtins) = _score_contacts._PAGED_SCORE_DEFINITIONS
_score_namespace = vars(_score_contacts)
_score_int = int
_score_range = range
_score_type = type
_score_bytes = bytes
_score_any, _score_all, _score_len, _score_zip = any, all, len, zip
_score_dict, _score_str = dict, str
_score_gc_callbacks = _score_gc.callbacks


def _score_underlying_reads_are_literal(matrix, dimensions, repeats):
    # The decoder already performed its original parsing, contact validation,
    # and repeated-contact reduction, any of which may have run callbacks.
    # Only skip the original base contact's three scalar byte accessors.
    if (_score_gc.callbacks is not _score_gc_callbacks or _score_gc_callbacks
            or type is not _score_type or int is not _score_int or range is not _score_range or bytes is not _score_bytes
            or _score_type(matrix) is not _score_matrix or _score_type(dimensions) is not _score_int
            or _score_namespace.get('UltraContact') is not _score_contact
            or _score_namespace.get('ULTRA_STRENGTH_CODEBOOK') is not _score_codebook
            or _score_namespace.get('type', _score_type) is not _score_type
            or _score_type_builtins.get('type') is not _score_type):
        return False
    for cls, mro, entries in _score_layouts:
        if cls.__mro__ is not mro or _score_any(cls.__dict__.get(name) is not value for name, value in entries):
            return False
    layout = _score_matrix.__dict__['__dict__'].__get__(matrix, _score_matrix)
    if (_score_type(layout) is not _score_dict or _score_any(_score_type(key) is not _score_str for key in layout)
            or _score_any(key in layout for key in ('_endpoint', 'contact', '__getattribute__', '__getattr__'))
            or _score_any(_score_type(key) is not _score_int or _score_type(value) is not _score_int
                for key, value in repeats.items())):
        return False
    rows, columns = matrix.rows, matrix.columns
    if _score_type(rows) is not _score_int or rows != 1 or _score_type(columns) is not _score_int or columns != dimensions:
        return False
    for stream, bits in ((matrix.signs, 2), (matrix.strengths, 5), (matrix.resistance, 4)):
        if _score_type(stream) is not _score_bytes or _score_len(stream) != (dimensions * bits + 7) // 8:
            return False
    for namespace, name, function, _code, address in _score_bindings:
        if namespace.get(name) is not function or not _score_runtime.matches(function, address):
            return False
    if not _score_runtime.matches(_score_weight.fget, _score_weight_address):
        return False
    if _score_contact.__init__.__closure__ is not _score_constructor_cells:
        return False
    try:
        return _score_all(cell.cell_contents is value for cell, value in
            _score_zip(_score_constructor_cells, _score_constructor_values))
    except ValueError:
        return False



_score_decoder = iter_weighted_levels
_score_decoder_code = _score_decoder.__code__
_score_decoder_address = id(_score_decoder_code)

_score_legacy = _score_runtime.legacy
_score_key = object()
