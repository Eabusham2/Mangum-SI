"""Explicit version3 owned integer activity for disk-backed Torch contacts.

This protocol does not reinterpret resident owner version2 bytes. Connections,
int16 credit, and uint8 row resistance all use one caller-authorized page pool.
Credits bind base row-major coordinates followed by permanent parallel slots,
including tombstones; active enumeration order is never a persistent address.

Learning stages bounded dirty pages and sparse packed update batches, then the
Torch owner publishes the complete generation. Page/vector commits below are
storage stages, not neural publication. No float master or full credit array is
created. Saturation/contact growth is a separate owner topology transition.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import struct

import torch

from .ultra_connections import UltraContact, UltraConnectionUpdate, UltraEligibility, MAX_LOCAL_UPDATES
from .ultra_paged_connections import UltraPagePool, UltraPagedConnectionMatrix
from .ultra_paged_activity import UltraPagedVector
from .ultra_temporal import UltraTemporalCleanupError
from . import ultra_torch as base


FORMAT = "omni-ultra-torch-paged-owner"
VERSION = 3
MODE = "paged-integer-v3"
FIELDS = base._FIELDS | {"storage", "eligibility_binding", "bias_eligibility_binding"}
CREDIT_RANGE = (-32767, 32767)
ROW_RANGE = (0, 15)
_BINDING_FORMAT = "omni-ultra-permanent-contact-credit-binding"
_BINDING_FIELDS = {"format", "version", "shape", "base_row_major", "parallel_slots", "parallel_next_id", "topology_sha256"}


def require_pool(matrix, bias, pool, dirty_limit):
    if type(pool) is not UltraPagePool or type(matrix) is not UltraPagedConnectionMatrix or matrix.pool is not pool:
        raise ValueError("paged owner state requires its explicitly authorized matrix page pool")
    if bias is not None and (type(bias) is not UltraPagedConnectionMatrix or bias.pool is not pool):
        raise ValueError("paged owner bias must use the same explicitly authorized page pool")
    if type(dirty_limit) is not int or not 2 <= dirty_limit <= 64:
        raise ValueError("paged owner dirty page limit must be an integer in [2,64]")


def credit_count(matrix):
    return 0 if matrix is None else matrix.rows * matrix.columns + matrix.parallel.slots


def binding(matrix):
    if matrix is None:
        return None
    digest = hashlib.sha256()
    digest.update(struct.pack("<QQQ", matrix.rows, matrix.columns, matrix.parallel.slots))
    digest.update(matrix.parallel.next_id.to_bytes(9, "little"))
    for slot, identity, row, column, active in matrix.parallel.iter_slot_bindings():
        digest.update(struct.pack("<QQQQB", slot, identity, row, column, int(active)))
    return {"format": _BINDING_FORMAT, "version": 1, "shape": matrix.shape, "base_row_major": True,
        "parallel_slots": matrix.parallel.slots, "parallel_next_id": matrix.parallel.next_id,
        "topology_sha256": digest.hexdigest()}


def _same_binding(value, expected):
    if expected is None:
        if value is not None:
            raise ValueError("paged owner has a binding for an absent bias")
        return
    if type(value) is not dict or set(value) != _BINDING_FIELDS:
        raise ValueError("paged owner contact-credit binding is incomplete")
    if (type(value["version"]) is not int or value["version"] != 1 or value["base_row_major"] is not True or
            type(value["parallel_slots"]) is not int or type(value["parallel_next_id"]) is not int or
            type(value["shape"]) not in (tuple, list) or any(type(extent) is not int for extent in value["shape"]) or
            tuple(value["shape"]) != expected["shape"]):
        raise ValueError("paged owner contact-credit binding geometry or types differ")
    normalized = dict(value)
    normalized["shape"] = tuple(normalized["shape"])
    if normalized != expected:
        raise ValueError("paged owner eligibility belongs to another stable contact topology")


def _vector(value, pool, dtype, length, value_range):
    if (type(value) is not UltraPagedVector or value.pool is not pool or value.dtype != dtype or
            len(value) != length or value.value_range != value_range):
        raise ValueError("paged owner integer vector has another pool, dtype, range or contact count")
    value._check_open()


def initialize_vectors(owner, *, capability):
    owner._require_capability(capability)
    pool, matrix, bias = owner.paged_state_pool, owner.matrix, owner.bias_matrix
    require_pool(matrix, bias, pool, owner._activity_dirty_page_limit)
    # Assign each newly owned reader immediately, so constructor cleanup retains
    # every completed allocation if a later admission fails.
    owner._eligibility = UltraPagedVector.zeros(pool, dtype="int16", length=credit_count(matrix), value_range=CREDIT_RANGE)
    owner._bias_eligibility = UltraPagedVector.zeros(pool, dtype="int16", length=credit_count(bias), value_range=CREDIT_RANGE)
    owner._row_stability = UltraPagedVector.zeros(pool, dtype="uint8", length=matrix.rows, value_range=ROW_RANGE)
    owner._bias_row_stability = UltraPagedVector.zeros(pool, dtype="uint8", length=int(bias is not None), value_range=ROW_RANGE)
    owner._credit_binding, owner._bias_credit_binding = binding(matrix), binding(bias)


def validate_owner(owner):
    pool, matrix, bias = owner.paged_state_pool, owner.matrix, owner.bias_matrix
    require_pool(matrix, bias, pool, owner._activity_dirty_page_limit)
    _vector(owner._eligibility, pool, "int16", credit_count(matrix), CREDIT_RANGE)
    _vector(owner._bias_eligibility, pool, "int16", credit_count(bias), CREDIT_RANGE)
    _vector(owner._row_stability, pool, "uint8", matrix.rows, ROW_RANGE)
    _vector(owner._bias_row_stability, pool, "uint8", int(bias is not None), ROW_RANGE)
    _same_binding(owner._credit_binding, binding(matrix))
    _same_binding(owner._bias_credit_binding, binding(bias))


def accounting(owner):
    matrix, bias = owner.matrix, owner.bias_matrix
    packed = matrix.packed_authoritative_bytes + (0 if bias is None else bias.packed_authoritative_bytes)
    credits = owner._eligibility.nbytes + owner._bias_eligibility.nbytes
    rows = owner._row_stability.nbytes + owner._bias_row_stability.nbytes
    return {"storageMode": MODE, "packedLearnedBytes": packed, "eligibilityBytes": credits,
        "metaplasticityBytes": rows + 16, "ownedPayloadBytes": 16, "metadataReserveBytes": 4096,
        "residentPackedLearnedBytes": 0, "residentEligibilityBytes": 0,
        "residentRowHistoryBytes": 0, "pagedPayloadBytes": packed + credits + rows,
        "sharedPageCacheBytes": owner.paged_state_pool.cached_bytes,
        "sharedPhysicalDiskBytes": owner.paged_state_pool.disk_bytes,
        "pendingRetirements": owner.pending_retirements, "retiredPayloadBytes": owner.retired_bytes}


def snapshot(owner, *, capability):
    owner._require_capability(capability)
    validate_owner(owner)
    return {"format": FORMAT, "version": VERSION, "owner_id": owner.owner_id,
        "storage": {"mode": MODE, "owner_scope": owner.paged_state_pool.owner_scope,
            "page_bytes": owner.paged_state_pool.page_bytes, "dirty_page_limit": owner._activity_dirty_page_limit},
        "matrix": owner.matrix.snapshot(), "bias": None if owner.bias_matrix is None else owner.bias_matrix.snapshot(),
        "eligibility": owner._eligibility.snapshot(), "bias_eligibility": owner._bias_eligibility.snapshot(),
        "row_stability": owner._row_stability.snapshot(), "bias_row_stability": owner._bias_row_stability.snapshot(),
        "eligibility_binding": dict(owner._credit_binding),
        "bias_eligibility_binding": None if owner._bias_credit_binding is None else dict(owner._bias_credit_binding),
        "stability_strength": owner._packed_stability_strength,
        "pending_stability_events": owner._pending_stability_events,
        "scale": owner.scale, "learning_rate": owner.learning_rate, "revision": owner.revision}


def _cleanup(owner, resources, *, capability, committed=False):
    unique = tuple({id(value): value for value in resources if value is not None and callable(getattr(value, "close", None))}.values())
    if unique:
        owner._retire(base._PackedOwnerResources(None, unique), unique, 0,
                      capability=capability, committed=committed)


def credit_candidate(owner, original, old_credits, old_rows, projection, tiles, *, capability):
    """COW integer candidates; only bounded tile/update plans live in memory."""
    owner._require_capability(capability)
    pool = owner.paged_state_pool
    _vector(old_credits, pool, "int16", credit_count(original), CREDIT_RANGE)
    _vector(old_rows, pool, "uint8", original.rows, ROW_RANGE)
    credits = rows = result_credits = result_rows = None
    matrix, updates, growth, changed = original, [], [], 0
    effective = owner._packed_stability_strength
    adaptive = effective > 0
    try:
        credits = old_credits.candidate(dirty_page_limit=owner._activity_dirty_page_limit)
        rows = old_rows.candidate(dirty_page_limit=owner._activity_dirty_page_limit)
        def flush():
            nonlocal matrix
            if updates:
                previous = matrix
                matrix = (matrix.apply_local_updates(updates) if adaptive else matrix.apply_eligibility(updates, outcome=1))
                updates.clear()
                if previous is not original and previous is not matrix:
                    _cleanup(owner, (previous,), capability=capability)
            if growth:
                previous = matrix
                matrix = matrix.with_parallel_contacts(growth)
                growth.clear()
                if previous is not original and previous is not matrix:
                    _cleanup(owner, (previous,), capability=capability)
        for row, column, gradient in tiles:
            if (type(row) is not int or type(column) is not int or row < 0 or column < 0 or
                    not isinstance(gradient, torch.Tensor) or gradient.layout != torch.strided or gradient.ndim != 2 or
                    gradient.dtype not in base._FLOAT_DTYPES or min(gradient.shape) < 1 or
                    gradient.numel() > base._ROW_TILE * base._COLUMN_TILE or
                    row + gradient.shape[0] > original.rows or column + gradient.shape[1] > original.columns or
                    not bool(torch.isfinite(gradient).all().item())):
                raise ValueError("paged owner gradient must be a finite bounded aligned tile")
            height, width = gradient.shape
            targets = ((r * original.columns + c, matrix.contact(r, c), float(gradient[r - row, c - column]))
                       for r in range(row, row + height) for c in range(column, column + width))
            extra = ((original.rows * original.columns + slot, contact,
                      float(gradient[contact.row - row, contact.column - column]))
                     for slot, contact in original.parallel.iter_contact_slots()
                     if row <= contact.row < row + height and column <= contact.column < column + width)
            for source in (targets, extra):
                for index, contact, value in source:
                    drive = (-value * projection.learning_rate / projection.scale if adaptive else
                             -value * projection.scale * projection.learning_rate)
                    if not math.isfinite(drive):
                        raise ValueError("paged owner discrete credit overflows")
                    increment = round(max(-31.999, min(31.999, drive)) * base._CREDIT_UNIT)
                    credit = max(-32767, min(32767, credits[index] + increment))
                    if adaptive:
                        denominator = 1 + contact.resistance * max(effective, 1 / 16)
                        if contact.contact_id is None:
                            denominator *= 1 + effective * old_rows[contact.row]
                        boundary = (32767 if not math.isfinite(denominator) or denominator >= 32767 / base._CREDIT_UNIT else
                                    max(1, round(base._CREDIT_UNIT * denominator)))
                    else:
                        boundary = base._CREDIT_UNIT * (contact.resistance + 1)
                    full_steps = abs(credit) // boundary
                    steps = min(1, full_steps) if adaptive else full_steps
                    if steps:
                        direction = 1 if credit > 0 else -1
                        weight = max(-26, min(26, contact.weight + direction * steps))
                        overflow = max(0, abs(contact.weight + direction * steps) - 26)
                        moved = weight != contact.weight
                        changed += int(moved) + overflow
                        if adaptive and moved:
                            updates.append(UltraConnectionUpdate(contact.row, contact.column,
                                sign=(weight > 0) - (weight < 0), strength=abs(weight) if weight else contact.strength,
                                resistance=min(15, contact.resistance + 1), contact_id=contact.contact_id))
                            if contact.contact_id is None and rows[contact.row] == old_rows[contact.row]:
                                rows[contact.row] = min(15, old_rows[contact.row] + 1)
                        elif not adaptive and moved:
                            updates.append(UltraEligibility(contact.row, contact.column,
                                direction * steps * (contact.resistance + 1), contact.contact_id))
                        for _ in range(overflow):
                            if len(updates) + len(growth) == MAX_LOCAL_UPDATES:
                                flush()
                            growth.append(UltraContact(contact.row, contact.column, direction, 1, 0))
                        # Native adaptive sampling accepts one movement and
                        # consumes completed buckets; it does not accumulate
                        # an unbounded age/fatigue backlog. Allocation refusal
                        # still rolls this entire candidate back unchanged.
                        credit -= direction * full_steps * boundary
                    credits[index] = credit
                    if len(updates) + len(growth) == MAX_LOCAL_UPDATES:
                        flush()
        flush()
        result_credits = credits.commit()
        if len(result_credits) != credit_count(matrix):
            previous = result_credits
            result_credits = result_credits.resized(credit_count(matrix), fill=0)
            _cleanup(owner, (previous,), capability=capability)
        result_rows = rows.commit()
        return matrix, result_credits, result_rows, changed
    except BaseException as error:
        result = getattr(error, "result_owner", None)
        _cleanup(owner, (credits, rows, result_credits, result_rows, result,
            matrix if matrix is not original else None), capability=capability)
        if isinstance(error, UltraTemporalCleanupError):
            error.committed = False
            error.operation = "paged-owner-credit-staging"
        raise


@dataclass
class PreparedPagedState:
    matrix: object
    bias: object
    credits: object
    bias_credits: object
    rows: object
    bias_rows: object
    credit_binding: dict
    bias_credit_binding: object
    scale: float
    rate: float
    strength: float
    events: int
    revision: int
    dirty_page_limit: int


def _header(owner, value):
    if (type(value) is not dict or set(value) != FIELDS or value["format"] != FORMAT or
            type(value["version"]) is not int or value["version"] != VERSION or value["owner_id"] != owner.owner_id):
        raise ValueError("paged Torch owner requires its exact explicit version3 state")
    storage = value["storage"]
    if (type(storage) is not dict or set(storage) != {"mode", "owner_scope", "page_bytes", "dirty_page_limit"} or
            storage["mode"] != MODE or storage["owner_scope"] != owner.paged_state_pool.owner_scope or
            type(storage["page_bytes"]) is not int or storage["page_bytes"] != owner.paged_state_pool.page_bytes):
        raise ValueError("paged Torch restore must use the same authorized pool geometry and owner scope")
    require_pool(owner.matrix, owner.bias_matrix, owner.paged_state_pool, storage["dirty_page_limit"])
    for state, current in ((value["matrix"], owner.matrix), (value["bias"], owner.bias_matrix)):
        if current is None:
            if state is not None:
                raise ValueError("paged owner restore cannot add a bias")
        elif type(state) is not dict or state.get("shape") not in (current.shape, list(current.shape)):
            raise ValueError("paged owner restore cannot change matrix or bias geometry")
    return storage


def prepare_restore(owner, value, *, capability, _restore_source=None):
    owner._require_capability(capability)
    storage = _header(owner, value)
    pool = owner.paged_state_pool
    readers = []
    try:
        matrix = UltraPagedConnectionMatrix.from_snapshot(pool, value["matrix"], _restore_source=_restore_source)
        readers.append(matrix)
        bias = None if value["bias"] is None else UltraPagedConnectionMatrix.from_snapshot(pool, value["bias"], _restore_source=_restore_source)
        readers.append(bias)
        weight_binding, bias_binding = binding(matrix), binding(bias)
        _same_binding(value["eligibility_binding"], weight_binding)
        _same_binding(value["bias_eligibility_binding"], bias_binding)
        specifications = (("eligibility", "int16", credit_count(matrix), CREDIT_RANGE),
            ("bias_eligibility", "int16", credit_count(bias), CREDIT_RANGE),
            ("row_stability", "uint8", matrix.rows, ROW_RANGE),
            ("bias_row_stability", "uint8", int(bias is not None), ROW_RANGE))
        values = []
        for field, dtype, count, limits in specifications:
            state = value[field]
            if type(state) is not dict or type(state.get("length")) is not int or state["length"] != count:
                raise ValueError("paged owner restored activity has another permanent contact count")
            vector = UltraPagedVector.from_snapshot(pool, state, dtype=dtype, value_range=limits, _restore_source=_restore_source)
            readers.append(vector)
            values.append(vector)
        return PreparedPagedState(matrix, bias, *values, weight_binding, bias_binding,
            base._finite(value["scale"], "paged owner scale", positive=True),
            base._finite(value["learning_rate"], "paged owner learning rate"),
            base._finite(value["stability_strength"], "paged owner metaplastic strength"),
            base._counter(value["pending_stability_events"], "paged owner pending events"),
            base._counter(value["revision"], "paged owner revision"), storage["dirty_page_limit"])
    except BaseException as error:
        result = getattr(error, "result_owner", None)
        _cleanup(owner, (*readers, result), capability=capability)
        if isinstance(error, UltraTemporalCleanupError):
            error.committed = False
            error.operation = "paged-owner-restore-staging"
        raise
