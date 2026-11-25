"""Bounded semantic coordinate staging for isolated native26 geometry.

This is not a live publisher. The native geometry transaction must hold every
canonical source fence, compare its source closure, and exchange all views,
activity and journal fields together. Original source checkpoints remain owned.
"""
from __future__ import annotations

from array import array
import hashlib
import struct

import torch

from .architecture_migration import _validate_axis_segments
from .ultra_connections import UltraConnectionMatrix, UltraParallelContacts, _pack
from . import ultra_paged_connections as pages
from .ultra_paged_activity import UltraPagedVector
from .ultra_torch import UltraTorchMatrixOwner
from . import ultra_torch_paged_state as state
from .ultra_projection_geometry import _Retirement, _cancel, _slot_count


class UltraCoordinateGeometryError(ValueError): pass


class _PoolCleanup:
    """Retry shared-pool cleanup without closing a canonical pool."""
    def __init__(self, pool): self.pool = pool
    def close(self): self.pool.retry_cleanup()


class CoordinateAxis:
    """Small disjoint affine segments, not a per-coordinate Python registry."""
    def __init__(self, before, after, segments):
        if any(type(value) is not int or not 1 <= value <= (1 << 53) - 1 for value in (before, after)):
            raise UltraCoordinateGeometryError("native coordinate axes require positive safe dimensions")
        self.before, self.after = before, after
        self.segments = tuple(tuple(part) for part in _validate_axis_segments(segments, before, after))
        self.copied = sum(part[2] for part in self.segments)

    def source(self, coordinate):
        for old, new, count in self.segments:
            if new <= coordinate < new + count: return old + coordinate - new
        return None

    def destination(self, coordinate):
        for old, new, count in self.segments:
            if old <= coordinate < old + count: return new + coordinate - old
        return None


def _parallel_slots(matrix, rows, columns):
    if type(matrix) is pages.UltraPagedConnectionMatrix:
        for slot, identity, row, column, active in matrix.parallel.iter_slot_bindings():
            target_row, target_column = rows.destination(row), columns.destination(column)
            retained = active and target_row is not None and target_column is not None
            contact = matrix.parallel._contact(slot, identity, row, column) if retained else None
            yield slot, identity, target_row or 0, target_column or 0, retained, contact
    else:
        for slot, contact in enumerate(matrix.parallel.iter_contacts()):
            target_row, target_column = rows.destination(contact.row), columns.destination(contact.column)
            retained = target_row is not None and target_column is not None
            yield slot, contact.contact_id, target_row or 0, target_column or 0, retained, contact if retained else None


def _cells(matrix, rows, columns, generator, initialize_new, cancelled, initial_level=None, zero_new_rows=()):
    # Read at most one row and256 columns. Segment boundaries are explicit so
    # Q/K/V, gate/value and fixed schema axes are never flattened together.
    for target_row in range(rows.after):
        _cancel(cancelled)
        source_row = rows.source(target_row)
        for start in range(0, columns.after, 256):
            end, position = min(columns.after, start + 256), start
            while position < end:
                source_column = columns.source(position)
                if source_row is None or source_column is None:
                    stop = position + 1
                    while stop < end and (source_row is None or columns.source(stop) is None): stop += 1
                    level = 0 if target_row in zero_new_rows else initial_level
                    signs = (torch.randint(-1, 2, (stop - position,), generator=generator, device="cpu", dtype=torch.int8).tolist()
                        if initialize_new and level is None else [0 if level in (None, 0) else 1 if level > 0 else -1] * (stop - position))
                    for sign in signs: yield target_row, position, None, None, sign, max(1, abs(level or 0)), 0; position += 1
                    continue
                stop = position + 1
                while stop < end and columns.source(stop) == source_column + stop - position: stop += 1
                tile = (matrix.resident_tile(source_row, 1, source_column, stop - position)
                    if type(matrix) is pages.UltraPagedConnectionMatrix else None)
                for offset in range(stop - position):
                    contact = tile.contact(0, offset) if tile is not None else matrix.contact(source_row, source_column + offset)
                    yield target_row, position + offset, source_row, source_column + offset, contact.sign, contact.strength, contact.resistance
                position = stop


def _matrix(matrix, rows, columns, *, generator, initialize_new, cancelled, created, initial_level=None, zero_new_rows=()):
    if type(matrix) not in (UltraConnectionMatrix, pages.UltraPagedConnectionMatrix):
        raise UltraCoordinateGeometryError("coordinate staging requires exact native26 packed authority")
    if type(matrix) is pages.UltraPagedConnectionMatrix: matrix._validate()
    proof = {"copiedLogicalContacts": rows.copied * columns.copied,
        "initializedLogicalContacts": rows.after * columns.after - rows.copied * columns.copied,
        "unmappedParentLogicalContacts": rows.before * columns.before - rows.copied * columns.copied,
        "retainedParallelContacts": 0, "unmappedParentParallelContacts": 0,
        "oldShape": (rows.before, columns.before), "newShape": (rows.after, columns.after),
        "rowSegments": rows.segments, "columnSegments": columns.segments,
        "functionPreserved": False, "mappingPolicy": "exact-semantic-packed26-coordinate-overlap-v1",
        "newCoordinateLevel": initial_level, "zeroInitializedNewRowCoordinates": tuple(zero_new_rows)}
    digest = hashlib.sha256()
    if type(matrix) is UltraConnectionMatrix:
        # Only packed bytes and at most256 integer contact values are retained.
        def values(field):
            # Initialization must replay identical private RNG, not consume it
            # once per packed field. The caller publishes its final state once.
            local = torch.Generator(device="cpu"); local.set_state(initial_rng)
            for row, column, old_row, old_column, sign, strength, resistance in _cells(matrix, rows, columns, local, initialize_new, cancelled, initial_level, zero_new_rows):
                if field == 0 and old_row is not None:
                    digest.update(struct.pack("<QQQQbBB", old_row, old_column, row, column, sign, strength, resistance))
                yield (sign, strength, resistance)[field]
            if field == 0: generator.set_state(local.get_state())
        initial_rng = generator.get_state()
        signs, strengths, resistance = _pack(rows.after, columns.after, values(0), values(1), values(2))
        def contacts():
            for slot in _parallel_slots(matrix, rows, columns):
                if slot[4]: yield slot
        retained = sum(1 for _ in contacts())
        ps, pt, pr = _pack(1, retained, (item[5].sign for item in contacts()),
            (item[5].strength for item in contacts()), (item[5].resistance for item in contacts()))
        endpoints = bytearray()
        for _slot, identity, row, column, _active, contact in contacts():
            endpoints.extend(struct.pack("<QQQ", identity, row, column))
            digest.update(struct.pack("<QQQbBB", identity, row, column, contact.sign, contact.strength, contact.resistance))
        parallel = UltraParallelContacts(bytes(endpoints), ps, pt, pr, matrix.parallel.next_id)
        result = UltraConnectionMatrix(rows.after, columns.after, signs, strengths, resistance, parallel)
    else:
        pool, slots = matrix.pool, matrix.parallel.slots
        lengths = (*pages._geometry(rows.after, columns.after), slots * 24, slots,
            *(pages._stride(slots, bits) for bits in (2, 5, 4)))
        with pool._table_temporary(lengths, "Ultra semantic geometry page table"), pool.transaction() as transaction:
            writers = {role: pages._StreamWriter(transaction) for role in pages._ROLES}
            packers = tuple(pages._PackedWriter(writers[role], bits) for role, bits in zip(pages._ROLES[:3], (2, 5, 4)))
            for row, column, old_row, old_column, sign, strength, resistance in _cells(matrix, rows, columns, generator, initialize_new, cancelled, initial_level, zero_new_rows):
                for packer, code in zip(packers, (sign + 1, strength - 1, resistance)): packer.write(code)
                if old_row is not None: digest.update(struct.pack("<QQQQbBB", old_row, old_column, row, column, sign, strength, resistance))
                if column == columns.after - 1:
                    for packer in packers: packer.end_row()
            parallel_packers = tuple(pages._PackedWriter(writers["parallel_" + role], bits)
                for role, bits in zip(("signs", "strengths", "resistance"), (2, 5, 4)))
            retained = 0
            for _slot, identity, row, column, active, contact in _parallel_slots(matrix, rows, columns):
                _cancel(cancelled)
                writers["parallel_endpoints"].write(struct.pack("<QQQ", identity, row, column))
                writers["parallel_flags"].write(bytes((int(active),)))
                sign, strength, resistance = ((contact.sign, contact.strength, contact.resistance) if active else (0, 1, 0))
                for packer, code in zip(parallel_packers, (sign + 1, strength - 1, resistance)): packer.write(code)
                if active:
                    retained += 1
                    digest.update(struct.pack("<QQQbBB", identity, row, column, sign, strength, resistance))
            for packer in parallel_packers: packer.end_row()
            for writer in writers.values(): writer.finish()
            transaction.flush()
            result = pages.UltraPagedConnectionMatrix._construct(pool, rows.after, columns.after,
                {role: writer.resolved() for role, writer in writers.items()}, slots, retained, matrix.parallel.next_id)
            created.append(result)
            try: transaction.commit()
            except BaseException: result.close(); raise
            transaction.result = result
    proof.update(retainedParallelContacts=retained, unmappedParentParallelContacts=len(matrix.parallel) - retained,
        retainedParallelSlots=_slot_count(result), copiedCoordinatesSha256=digest.hexdigest())
    return result, proof


def _credit_values(matrix, credits, rows, columns):
    for row in range(rows.after):
        old_row = rows.source(row)
        for column in range(columns.after):
            old_column = columns.source(column)
            yield int(credits[old_row * matrix.columns + old_column]) if old_row is not None and old_column is not None else 0
    base = matrix.rows * matrix.columns
    for slot, _identity, _row, _column, retained, _contact in _parallel_slots(matrix, rows, columns):
        if retained: yield int(credits[base + slot])
        elif type(matrix) is pages.UltraPagedConnectionMatrix: yield 0


def prepare_projection_coordinates(owner, rows, columns, *, row_segments, column_segments,
        capability, generator, initialize_new=True, initial_level=None, zero_new_rows=(), cancelled=None):
    """Stage real base/parallel authority, separate bias, credit and histories.

    New learned coordinates use only the transaction's private CPU generator.
    The primitive can describe unmapped coordinates for codec/custody tests;
    that is not authorization to promote a lossy geometry. The application
    planner permits only complete retained-coordinate growth/repartition.
    """
    if type(owner) is not UltraTorchMatrixOwner:
        raise UltraCoordinateGeometryError("semantic projection geometry requires its exact canonical owner")
    owner._require_capability(capability)
    if (not isinstance(generator, torch.Generator) or generator.device.type != "cpu" or type(initialize_new) is not bool):
        raise UltraCoordinateGeometryError("semantic projection geometry needs an owned private CPU generator")
    if initial_level is not None and (type(initial_level) is not int or not -26 <= initial_level <= 26):
        raise UltraCoordinateGeometryError("new contact level must be an explicit source-constructor native26 level")
    if type(zero_new_rows) not in (tuple, list) or any(type(row) is not int or not 0 <= row < rows for row in zero_new_rows):
        raise UltraCoordinateGeometryError("new padding-row coordinates must use exact declared row identities")
    if owner.revision >= (1 << 63) - 1: raise UltraCoordinateGeometryError("projection geometry revision is exhausted")
    if type(row_segments) not in (tuple, list) or type(column_segments) not in (tuple, list):
        raise UltraCoordinateGeometryError("coordinate geometry needs closed ordered axis segments")
    lease = owner.resources.acquire(262144 + (len(row_segments) + len(column_segments)) * 1024 + len(zero_new_rows) * 128,
        "Ultra semantic projection coordinate plan and bounded tile")
    payload_lease, initial_rng = None, None
    matrix = bias = candidate = published = None
    vectors, readers = [], []
    failure_retirement = None
    try:
        row_axis, column_axis = CoordinateAxis(owner.matrix.rows, rows, row_segments), CoordinateAxis(owner.matrix.columns, columns, column_segments)
        signature, initial_rng = owner.generation_signature(), generator.get_state()
        retained_bytes = rows * sum((columns * bits + 7) // 8 for bits in (2, 5, 4)) + owner.matrix.parallel.packed_authoritative_bytes
        if owner.bias_matrix is not None: retained_bytes += sum((rows * bits + 7) // 8 for bits in (2, 5, 4)) + owner.bias_matrix.parallel.packed_authoritative_bytes
        if type(owner.matrix) is pages.UltraPagedConnectionMatrix: retained_bytes = 0
        if not owner._paged_activity_state:
            retained_bytes += 2 * (rows * columns + _slot_count(owner.matrix)) + rows
            if owner.bias_matrix is not None: retained_bytes += 2 * (rows + _slot_count(owner.bias_matrix)) + 1
        payload_lease = owner.resources.acquire(retained_bytes * 3, "Ultra packed semantic geometry retained payload")
        matrix, proof = _matrix(owner.matrix, row_axis, column_axis, generator=generator, initialize_new=initialize_new,
            initial_level=initial_level, zero_new_rows=zero_new_rows, created=readers, cancelled=cancelled)
        if owner.bias_matrix is not None:
            bias_rows, bias_columns = CoordinateAxis(1, 1, ((0, 0, 1),)), CoordinateAxis(owner.matrix.rows, rows, row_segments)
            bias, bias_proof = _matrix(owner.bias_matrix, bias_rows, bias_columns,
                generator=generator, initialize_new=False, created=readers, cancelled=cancelled)
            proof["bias"] = bias_proof
        candidate = UltraTorchMatrixOwner.__new__(UltraTorchMatrixOwner)
        candidate.__init__(owner.owner_id, matrix, bias=bias, scale=owner.scale, learning_rate=owner.learning_rate,
            resources=owner.resources, executor=owner.executor, paged_state_pool=owner.paged_state_pool if owner._paged_activity_state else None,
            activity_dirty_page_limit=owner._activity_dirty_page_limit)
        with candidate._mutation("prepare-semantic-geometry") as target_capability:
            def vector(dtype, length, values, bounds):
                result = UltraPagedVector.from_values(owner.paged_state_pool, dtype=dtype, length=length, values=values, value_range=bounds)
                vectors.append(result); return result
            values = _credit_values(owner.matrix, owner._eligibility, row_axis, column_axis)
            bias_values = _credit_values(owner.bias_matrix, owner._bias_eligibility, bias_rows, bias_columns) if bias is not None else ()
            history_values = (int(owner._row_stability[old]) if old is not None else 0 for old in (row_axis.source(row) for row in range(rows)))
            if owner._paged_activity_state:
                credits = vector("int16", rows * columns + _slot_count(matrix), values, state.CREDIT_RANGE)
                bias_credits = vector("int16", 0 if bias is None else rows + _slot_count(bias), bias_values, state.CREDIT_RANGE)
                history = vector("uint8", rows, history_values, state.ROW_RANGE)
                bias_history = vector("uint8", int(bias is not None), (int(owner._bias_row_stability[0]),) if bias is not None else (), state.ROW_RANGE)
            else:
                credits, bias_credits = array("h", values), array("h", bias_values)
                history, bias_history = array("B", history_values), array("B", owner._bias_row_stability)
            previous = candidate._eligibility, candidate._bias_eligibility, candidate._row_stability, candidate._bias_row_stability
            candidate._eligibility, candidate._bias_eligibility, candidate._row_stability, candidate._bias_row_stability = credits, bias_credits, history, bias_history
            vectors.clear()
            candidate._packed_stability_strength, candidate._pending_stability_events = owner._packed_stability_strength, owner._pending_stability_events
            candidate.revision = owner.revision + 1
            if owner._paged_activity_state:
                from .ultra_torch import _PackedOwnerResources
                candidate._retire(_PackedOwnerResources(None, previous), previous, 0, capability=target_capability, committed=False)
        if owner.generation_signature() != signature: raise UltraCoordinateGeometryError("source projection changed during semantic geometry staging")
        _cancel(cancelled)
        published, candidate = candidate, None
        return published, proof
    except BaseException as error:
        if initial_rng is not None: generator.set_state(initial_rng)
        pending = [*vectors]
        if candidate is not None and "_lock" in vars(candidate): pending.append(candidate)
        prior = getattr(error, "retirement_owner", None)
        if prior is not None: pending.append(_PoolCleanup(prior) if type(prior) is pages.UltraPagePool else prior)
        if pending:
            failure_retirement = _Retirement(pending)
            error.retirement_owner = failure_retirement
        raise
    finally:
        pending = list(readers)
        pending.extend(value for value in (payload_lease, lease) if value is not None)
        try: _Retirement(pending).close()
        except BaseException as error:
            if initial_rng is not None: generator.set_state(initial_rng)
            if failure_retirement is not None: error.retirement_owner.values.append(failure_retirement)
            if published is not None: error.retirement_owner.values.append(published)
            elif candidate is not None: error.retirement_owner.values.append(candidate)
            raise


__all__ = ["CoordinateAxis", "UltraCoordinateGeometryError", "prepare_projection_coordinates"]
