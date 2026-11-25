"""Owned prefix candidates for the actual sparse packed26 recurrence.

Only previously allocated block/layer identities are retained. Appended
neurons have zero timing activity and no new recurrent contacts; the normal
native STDP path can claim those coordinates from subsequent experience.
This stages authority and controls but never publishes router geometry.
"""
from __future__ import annotations

import torch

from .sparse_router_state import parse_block_key
from .ultra_spiking import UltraSTDPSynapses, _Block, _CONTROL_SPECS
from .ultra_recurrent_controls import RecurrentControl
from .ultra_paged_connections import UltraPagedConnectionMatrix
from .ultra_projection_geometry import prefix_matrix, _Retirement, _cancel


class UltraRecurrenceGeometryError(ValueError): pass


def _values(control, source_columns, rows, columns, source_rows):
    for row in range(rows):
        for column in range(columns):
            yield control[row * source_columns + column] if row < source_rows and column < source_columns else 0


def prepare_recurrence_prefix(owner, pre_neurons, post_neurons, *, capability, cancelled=None):
    """Stage a complete independently owned same-pool recurrence candidate.

    The caller holds the exact source learned phase before any admissions.
    Block keys, removed-layer epochs, independent contact histories and
    elapsed traces survive verbatim; no float learned-weight master exists.
    """
    if (type(owner) is not UltraSTDPSynapses or not owner._busy or capability is None
            or capability is not getattr(owner, "_learned_capability", None)):
        raise UltraRecurrenceGeometryError("recurrence geometry requires its actual held source phase")
    if any(type(value) is not int or not 1 <= value <= (1 << 53) - 1 for value in (pre_neurons, post_neurons)):
        raise UltraRecurrenceGeometryError("recurrence geometry requires exact positive dimensions")
    if pre_neurons < owner.pre_neurons or post_neurons < owner.post_neurons:
        raise UltraRecurrenceGeometryError("recurrence shrinking requires an explicit retained-coordinate migration")
    if owner.mutation_revision >= (1 << 63) - 1:
        raise UltraRecurrenceGeometryError("recurrence geometry revision is exhausted")
    _cancel(cancelled)
    signature = owner.generation_signature()
    scratch = owner.resources.acquire(131072 + len(owner._blocks) * 1024,
        "Ultra bounded sparse recurrence geometry staging")
    candidate = result = None
    pending = []
    try:
        # Keep a reference even if the constructor fails after taking charge.
        candidate = UltraSTDPSynapses.__new__(UltraSTDPSynapses)
        candidate.__init__(pre_neurons, post_neurons, owner_id=owner.owner_id,
            resources=owner.resources, pool=owner.pool, learning_rate=owner.learning_rate,
            a_plus=owner.a_plus, a_minus=owner.a_minus, metaplasticity_rate=owner.metaplasticity_rate,
            tile_bytes=owner.tile_bytes, dirty_page_limit=owner.dirty_page_limit)
        with candidate._operation():
            candidate.pre_decay, candidate.post_decay = owner.pre_decay, owner.post_decay
            for key, block in sorted(owner._blocks.items()):
                _cancel(cancelled)
                row, column = parse_block_key(key)
                rows, columns = candidate._shape(row, column)
                old_rows, old_columns = block.matrix.shape
                charge = 8192 + (0 if owner.pool else rows * columns * 12 + rows * 8)
                block_lease = owner.resources.acquire(charge, "Ultra resized recurrent block authority and controls")
                matrix, controls = None, {}
                try:
                    matrix = prefix_matrix(block.matrix, rows, columns, cancelled=cancelled)
                    for name, (dtype, bounds) in _CONTROL_SPECS.items():
                        controls[name] = RecurrentControl.from_values(dtype, rows * columns,
                            _values(block.controls[name], old_columns, rows, columns, old_rows),
                            bounds=bounds, pool=owner.pool)
                    candidate._validate_pressure(matrix, controls)
                    candidate._blocks[key] = _Block(matrix, controls, block_lease)
                except BaseException as error:
                    if type(matrix) is UltraPagedConnectionMatrix: pending.append(matrix)
                    pending.extend(controls.values()); pending.append(block_lease)
                    prior = getattr(error, "retirement_owner", None)
                    if type(prior) is _Retirement: pending.append(prior)
                    raise
            candidate._next_layer = dict(owner._next_layer)
            for name, length in (("pre_trace", owner.pre_neurons), ("post_trace", owner.post_neurons)):
                target = candidate._buffers[name]
                original = owner._buffers[name]
                if target.device != original.device:
                    target = target.to(original.device)
                    candidate._buffers[name] = target
                target[:length].copy_(original)
            for name in ("plasticity_events", "decay_cycles"):
                candidate._buffers[name] = owner._buffers[name].clone()
            candidate.mutation_revision = owner.mutation_revision + 1
        _cancel(cancelled)
        if owner.generation_signature() != signature:
            raise UltraRecurrenceGeometryError("source recurrence changed during complete geometry staging")
        result, candidate = candidate, None
        return result
    except BaseException as error:
        if candidate is not None and "_lock" in vars(candidate): pending.append(candidate)
        if pending: error.retirement_owner = _Retirement(pending)
        raise
    finally:
        try: scratch.release()
        except BaseException as error:
            error.retirement_owner = _Retirement((scratch, *pending,
                *(value for value in (candidate, result) if value is not None)))
            raise


__all__ = ["UltraRecurrenceGeometryError", "prepare_recurrence_prefix"]
