"""Bounded exact prefix geometry candidates over real packed26 authority.

This prepares an owned replacement, never mutates the source or publishes a
new shape. A coordinating native geometry transaction must retain all source
fences, compare signatures and publish its views/activity/topology together.
Independent parallel IDs, permanent slots/tombstones and compact credit are
not flattened into a float matrix or silently regenerated.
"""
from __future__ import annotations

from array import array

import torch

from .ultra_connections import UltraConnectionMatrix
from .ultra_paged_connections import UltraPagedConnectionMatrix
from .ultra_paged_activity import UltraPagedVector
from .ultra_torch import UltraTorchMatrixOwner
from . import ultra_torch_paged_state as paged


class UltraProjectionGeometryError(ValueError): pass


class _Retirement:
    def __init__(self, values): self.values = list(values)
    def close(self):
        try:
            while self.values:
                value = self.values[0]
                close = getattr(value, "close", None)
                if callable(close): close()
                else: value.release()
                self.values.pop(0)
        except BaseException as error:
            error.retirement_owner = self
            raise


def _geometry(rows, columns):
    if any(type(size) is not int or not 1 <= size <= (1 << 53) - 1 for size in (rows, columns)):
        raise UltraProjectionGeometryError("native geometry requires positive exact dimensions")


def _slot_count(matrix):
    return matrix.parallel.slots if type(matrix) is UltraPagedConnectionMatrix else len(matrix.parallel)


def _cancel(cancelled):
    if cancelled is not None and cancelled(): raise InterruptedError("native packed geometry staging was cancelled")


def _prefix_values(matrix, rows, columns, field, *, new_signs=None, cancelled=None):
    # One row/256-column decoded tile at a time. The iterator can replay for
    # sign/strength/resistance without retaining the whole logical matrix.
    source_rows, source_columns = matrix.shape
    random = iter(new_signs) if new_signs is not None else None
    for row in range(rows):
        for start in range(0, columns, 256):
            _cancel(cancelled)
            count = min(columns - start, 256)
            existing = min(count, max(0, source_columns - start)) if row < source_rows else 0
            if existing:
                if type(matrix) is UltraPagedConnectionMatrix:
                    # The pool admits the tile's read/decode scratch; the
                    # compact resident value itself is covered by this
                    # geometry stage's retained tile envelope.
                    tile = matrix.resident_tile(row, 1, start, existing)
                    for column in range(existing):
                        yield getattr(tile.contact(0, column), field)
                else:
                    for column in range(existing): yield getattr(matrix.contact(row, start + column), field)
            for _column in range(existing, count):
                yield (next(random) if random is not None else 0) if field == "sign" else 1 if field == "strength" else 0
    if random is not None:
        try: next(random)
        except StopIteration: return
        raise UltraProjectionGeometryError("new-coordinate initialization exceeds its exact geometry")


def _new_signs(matrix, rows, columns, generator):
    count = rows * columns - min(rows, matrix.rows) * min(columns, matrix.columns)
    for start in range(0, count, 4096):
        values = torch.randint(-1, 2, (min(count - start, 4096),), dtype=torch.int8,
            device="cpu", generator=generator)
        yield from values.tolist()


def prefix_matrix(matrix, rows, columns, *, generator=None, initialize_new=False, cancelled=None):
    """Return a separately pinned/owned same-pool packed geometry candidate."""
    _geometry(rows, columns)
    if type(matrix) not in (UltraConnectionMatrix, UltraPagedConnectionMatrix):
        raise UltraProjectionGeometryError("native geometry requires exact packed26 authority")
    if rows < matrix.rows or columns < matrix.columns:
        raise UltraProjectionGeometryError("shrinking requires an explicit retained-coordinate migration, not prefix growth")
    if type(initialize_new) is not bool or initialize_new and (not isinstance(generator, torch.Generator) or generator.device.type != "cpu"):
        raise UltraProjectionGeometryError("new native contacts need an explicit private CPU generator")
    if cancelled is not None and not callable(cancelled): raise TypeError("native geometry cancellation must be callable")
    _cancel(cancelled)
    signs = _prefix_values(matrix, rows, columns, "sign",
        new_signs=_new_signs(matrix, rows, columns, generator) if initialize_new else None, cancelled=cancelled)
    strengths, resistance = (_prefix_values(matrix, rows, columns, field, cancelled=cancelled) for field in ("strength", "resistance"))
    if type(matrix) is UltraConnectionMatrix:
        base = UltraConnectionMatrix.from_values(rows, columns, signs, strengths, resistance)
        return UltraConnectionMatrix(rows, columns, base.signs, base.strengths, base.resistance, matrix.parallel)
    base = combined = None
    try:
        base = UltraPagedConnectionMatrix.from_values(matrix.pool, rows, columns, signs, strengths, resistance)
        # Endpoint and credit addresses are permanent. Only base row strides
        # change; all parallel streams (including tombstones) are reused under
        # an independent candidate pin, not active-contact re-enumeration.
        streams = dict(base._streams)
        for name, stream in matrix._streams.items():
            if name.startswith("parallel_"): streams[name] = stream
        combined = UltraPagedConnectionMatrix._construct(matrix.pool, rows, columns, streams,
            matrix.parallel.slots, len(matrix.parallel), matrix.parallel.next_id)
        _cancel(cancelled)
        return combined
    except BaseException as error:
        if combined is not None: error.retirement_owner = _Retirement((combined,))
        raise
    finally:
        if base is not None:
            try: base.close()
            except BaseException as error:
                error.retirement_owner = _Retirement(tuple(value for value in (base, combined) if value is not None))
                raise


def _prefix_credit(matrix, credits, rows, columns):
    for row in range(rows):
        for column in range(columns):
            yield int(credits[row * matrix.columns + column]) if row < matrix.rows and column < matrix.columns else 0
    before = matrix.rows * matrix.columns
    for slot in range(_slot_count(matrix)): yield int(credits[before + slot])


def prepare_projection_prefix(owner, rows, columns, *, capability, generator=None, initialize_new=False, cancelled=None):
    """Stage actual authority, credits, histories and separate bias together.

    The caller must hold the source owner's explicit mutation capability
    BEFORE any resource callbacks. The returned real owner carries complete
    admission/cleanup; its object/ID must not be published as another expert.
    """
    if type(owner) is not UltraTorchMatrixOwner:
        raise UltraProjectionGeometryError("native projection resize needs the exact owner")
    owner._require_capability(capability)
    _geometry(rows, columns)
    if owner.revision >= (1 << 63) - 1:
        raise UltraProjectionGeometryError("native projection geometry revision is exhausted")
    signature = owner.generation_signature()
    resident = 0
    if type(owner.matrix) is UltraConnectionMatrix:
        resident += rows * sum((columns * bits + 7) // 8 for bits in (2, 5, 4)) + owner.matrix.parallel.packed_authoritative_bytes
    if type(owner.bias_matrix) is UltraConnectionMatrix:
        resident += sum((rows * bits + 7) // 8 for bits in (2, 5, 4)) + owner.bias_matrix.parallel.packed_authoritative_bytes
    if not owner._paged_activity_state:
        resident += 2 * (rows * columns + _slot_count(owner.matrix)) + rows
        if owner.bias_matrix is not None: resident += 2 * (rows + _slot_count(owner.bias_matrix)) + 1
    lease = owner.resources.acquire(131072 + resident * 3, "Ultra bounded packed projection geometry staging")
    matrix = bias = candidate = result = None
    staged_vectors = []
    try:
        matrix = prefix_matrix(owner.matrix, rows, columns, generator=generator, initialize_new=initialize_new, cancelled=cancelled)
        if owner.bias_matrix is not None:
            bias = prefix_matrix(owner.bias_matrix, 1, rows, cancelled=cancelled)
        candidate = UltraTorchMatrixOwner.__new__(UltraTorchMatrixOwner)
        candidate.__init__(owner.owner_id, matrix, bias=bias, scale=owner.scale,
            learning_rate=owner.learning_rate, resources=owner.resources, executor=owner.executor,
            paged_state_pool=owner.paged_state_pool if owner._paged_activity_state else None,
            activity_dirty_page_limit=owner._activity_dirty_page_limit)
        # The constructor takes independent reader pins; these local stages
        # remain separately owned until their explicit retirement below.
        with candidate._mutation("prepare-prefix-geometry") as target_capability:
            if owner._paged_activity_state:
                def vector(dtype, length, values, bounds):
                    result = UltraPagedVector.from_values(owner.paged_state_pool, dtype=dtype,
                        length=length, values=values, value_range=bounds)
                    staged_vectors.append(result)
                    return result
                credits = vector("int16", rows * columns + _slot_count(matrix),
                    _prefix_credit(owner.matrix, owner._eligibility, rows, columns), paged.CREDIT_RANGE)
                bias_credits = (vector("int16", rows + _slot_count(bias),
                    _prefix_credit(owner.bias_matrix, owner._bias_eligibility, 1, rows), paged.CREDIT_RANGE)
                    if bias is not None else vector("int16", 0, (), paged.CREDIT_RANGE))
                history = vector("uint8", rows, (int(owner._row_stability[index]) if index < owner.matrix.rows else 0
                    for index in range(rows)), paged.ROW_RANGE)
                bias_history = vector("uint8", int(bias is not None),
                    (int(owner._bias_row_stability[0]),) if bias is not None else (), paged.ROW_RANGE)
            else:
                credits = array("h", _prefix_credit(owner.matrix, owner._eligibility, rows, columns))
                bias_credits = array("h", _prefix_credit(owner.bias_matrix, owner._bias_eligibility, 1, rows)) if bias is not None else array("h")
                history = array("B", (int(owner._row_stability[index]) if index < owner.matrix.rows else 0 for index in range(rows)))
                bias_history = array("B", owner._bias_row_stability)
            old = (candidate._eligibility, candidate._bias_eligibility, candidate._row_stability, candidate._bias_row_stability)
            candidate._eligibility, candidate._bias_eligibility = credits, bias_credits
            candidate._row_stability, candidate._bias_row_stability = history, bias_history
            staged_vectors.clear()
            candidate._packed_stability_strength = owner._packed_stability_strength
            candidate._pending_stability_events = owner._pending_stability_events
            candidate.revision = owner.revision + 1
            if owner._paged_activity_state:
                from .ultra_torch import _PackedOwnerResources
                candidate._retire(_PackedOwnerResources(None, old), old, 0, capability=target_capability, committed=False)
        if owner.generation_signature() != signature:
            raise UltraProjectionGeometryError("native projection changed before its geometry candidate completed")
        _cancel(cancelled)
        result, candidate = candidate, None
        return result
    except BaseException as error:
        pending = [*staged_vectors]
        if candidate is not None and "_lock" in vars(candidate): pending.append(candidate)
        prior = getattr(error, "retirement_owner", None)
        if type(prior) is _Retirement: pending.append(prior)
        if pending: error.retirement_owner = _Retirement(pending)
        raise
    finally:
        pending = [value for value in (matrix, bias) if type(value) is UltraPagedConnectionMatrix]
        pending.append(lease)
        try: _Retirement(pending).close()
        except BaseException as error:
            if result is not None: error.retirement_owner.values.append(result)
            elif candidate is not None: error.retirement_owner.values.append(candidate)
            raise
