"""Opt-in packed26 STDP recurrence for the actual native spiking router.

Allocated64x64 layers retain their native block/layer/contact paths. Absent
blocks and absent slots in a repeated layer are exactzero. No repeated contact
is merged into another, no floating learned weight master is stored, and the
four ordinary tiers/codecs are untouched. Trace/stability/usage floats are
explicit activity controls. Cold matrices and controls share one authorized
UltraPagePool. The native LIF route and feedback algorithms can use this owner.

This component has its own explicit safe snapshot format. Legacy safetensor
router export, neuron/projection resizing, native inspection and full-brain
checkpoint adoption require explicit Ultra adapters; they are not fabricated
as uint8 Tensor getters here. Learned weakening requires retained evidence.
"""
from __future__ import annotations

from array import array
from contextlib import contextmanager
from dataclasses import dataclass
import math
import struct
import sys
import threading

import torch
from torch import nn

from . import ultra_paged_connections as _recurrent_pages, jsonl_span_runtime as _recurrent_count_runtime
from .ultra_connections import UltraConnectionMatrix, UltraConnectionUpdate
from .ultra_paged_connections import UltraPagedConnectionMatrix, UltraPagePool, release_snapshot_readers
from .ultra_recurrent_controls import RecurrentControl
from .ultra_paged_activity import UltraPagedVector, UltraPagedVectorCandidate
from .ultra_temporal import ResourceHooks, UltraTemporalCleanupError, UltraTemporalPause
from .ultra_state_store import VerifiedBlob, UltraStateStore
from .router_state_paging import release_router_tensor_chunk
from .spiking import STDPUpdateSummary, STDPSynapses
from .sparse_router_state import block_key, parse_block_key, block_layer


FORMAT = "omni-ultra-native-stdp-recurrence"
VERSION = 1
BLOCK = 64
_LIMIT = (1 << 63) - 1
_CONTROL_SPECS = {"eligibility": ("int16", (-4095, 4095)),
                  "stability": ("float32", (0.0, 20.0)), "uses": ("float32", (0.0, None))}
_COUNT_BUILTINS = int, next, range, sum, type
_COUNT_QUIET = (_recurrent_pages.quiet_recurrent_count_boundary,
    id(_recurrent_pages.quiet_recurrent_count_boundary.__code__))
_COUNT_WARM = (_recurrent_pages.maybe_warm_recurrent_active_count,
    id(_recurrent_pages.maybe_warm_recurrent_active_count.__code__))


@dataclass
class _Retired:
    resource: object
    payload: object = None


class _SnapshotRetirement:
    def __init__(self, value): self.value = value
    def close(self): release_snapshot_readers(self.value)


class _Block:
    def __init__(self, matrix, controls, lease):
        self.matrix, self.controls, self.lease, self.closed = matrix, controls, lease, False

    def close(self):
        if self.closed: return
        if type(self.matrix) is UltraPagedConnectionMatrix: self.matrix.close()
        for control in self.controls.values(): control.close()
        self.lease.release()
        self.closed = True


class _Edit:
    def __init__(self, owner, block):
        self.owner, self.original, self.matrix, self.owned_matrix = owner, block, block.matrix, False
        self.controls, self.closed = {}, False
        self.lease = owner.resources.acquire(8192 + (0 if owner.pool else block.matrix.packed_authoritative_bytes +
            sum(value.nbytes for value in block.controls.values())) * 3, "Ultra STDP private block candidates")
        try:
            for name, value in block.controls.items():
                self.controls[name] = value.candidate(dirty_page_limit=owner.dirty_page_limit)
        except BaseException as error:
            owner._retain_storage_failure(error)
            owner._retired.append(_Retired(self)); raise

    def replace_matrix(self, value):
        old, owned = self.matrix, self.owned_matrix
        self.matrix, self.owned_matrix = value, value is not self.original.matrix
        if owned and old is not value and type(old) is UltraPagedConnectionMatrix:
            self.owner._retired.append(_Retired(old))

    def update_matrix(self, updates):
        try: value = self.matrix.apply_local_updates(updates)
        except BaseException as error:
            self.owner._retain_storage_failure(error)
            raise
        self.replace_matrix(value)

    def freeze(self):
        controls = {}
        try:
            for name, value in self.controls.items(): controls[name] = value.commit()
            matrix = self.matrix
            if type(matrix) is UltraPagedConnectionMatrix and not self.owned_matrix:
                matrix = matrix.pin()
            result = _Block(matrix, controls, self.lease)
        except BaseException as error:
            self.owner._retain_storage_failure(error)
            for value in controls.values(): self.owner._retired.append(_Retired(value))
            raise
        self.lease, self.owned_matrix, self.closed = None, False, True
        return result

    def close(self):
        if self.closed: return
        for value in self.controls.values(): value.close()
        if self.owned_matrix and type(self.matrix) is UltraPagedConnectionMatrix: self.matrix.close()
        if self.lease is not None: self.lease.release()
        self.closed = True


def _finite(value, label, *, minimum=0):
    if type(value) not in (int, float) or not math.isfinite(value) or value < minimum:
        raise ValueError(label + " must be finite and within its declared range")
    return float(value)


class UltraSTDPSynapses(nn.Module):
    """Same causal/anti-causal sparse STDP, exact26 integer amplitudes."""
    def __init__(self, pre_neurons, post_neurons, *, owner_id, resources=None, pool=None,
                 learning_rate=0.035, tau_pre=8.0, tau_post=8.0, a_plus=1.0, a_minus=1.05,
                 metaplasticity_rate=0.025, tile_bytes=1024 * 1024, dirty_page_limit=2):
        super().__init__()
        if any(type(value) is not int or value < 1 for value in (pre_neurons, post_neurons)):
            raise ValueError("Ultra STDP geometry must be positive integers")
        if type(owner_id) is not str or not owner_id or len(owner_id) > 256 or any(ord(char) < 32 for char in owner_id):
            raise ValueError("Ultra STDP requires a stable owner identity")
        if pool is not None and type(pool) is not UltraPagePool:
            raise TypeError("Ultra recurrence paging needs an authorized actual UltraPagePool")
        if type(tile_bytes) is not int or tile_bytes < 8192 or type(dirty_page_limit) is not int or not 2 <= dirty_page_limit <= 64:
            raise ValueError("Ultra STDP needs bounded admitted tile/dirty-page budgets")
        self.pre_neurons, self.post_neurons, self.owner_id = pre_neurons, post_neurons, owner_id
        self._ultra_native_recurrence = True
        self.pool = pool
        self.resources = resources or (pool.resources if pool is not None else ResourceHooks())
        self.learning_rate = _finite(learning_rate, "STDP learning rate")
        self.pre_decay = math.exp(-1 / max(_finite(tau_pre, "pre timing constant"), 1e-3))
        self.post_decay = math.exp(-1 / max(_finite(tau_post, "post timing constant"), 1e-3))
        self.a_plus, self.a_minus = _finite(a_plus, "causal gain"), _finite(a_minus, "anti-causal gain")
        self.metaplasticity_rate = _finite(metaplasticity_rate, "metaplastic rate")
        self.tile_bytes, self.dirty_page_limit = tile_bytes, dirty_page_limit
        self._lock, self._busy, self._closed = threading.RLock(), True, False
        self._blocks, self._next_layer, self._retired = {}, {}, []
        self._cleanup_committed = None
        self.mutation_revision = 0
        self._epoch = 0
        self._metadata = None
        try:
            self._metadata = self.resources.acquire(8192 + (pre_neurons + post_neurons) * 4 + 16,
                                                    "Ultra STDP vectors and owner metadata")
            self.register_buffer("pre_trace", torch.zeros(pre_neurons, dtype=torch.float32))
            self.register_buffer("post_trace", torch.zeros(post_neurons, dtype=torch.float32))
            self.register_buffer("plasticity_events", torch.zeros((), dtype=torch.long))
            self.register_buffer("decay_cycles", torch.zeros((), dtype=torch.long))
        except BaseException:
            self._closed = True
            if self._metadata is not None:
                self._retired.append(_Retired(self._metadata, tuple(self._buffers.values())))
            self._cleanup(False)
            raise
        finally: self._busy = False

    @contextmanager
    def _operation(self):
        with self._lock:
            if self._closed or self._busy or (self.pool is not None and self.pool._in_callback):
                raise RuntimeError("Ultra STDP owner is closed or cannot reenter a resource callback")
            if self._retired or (self.pool is not None and self.pool.pending_retirements):
                raise self._cleanup_error(bool(self._cleanup_committed))
            self._busy = True
            try: yield
            finally: self._busy = False

    def _cleanup_error(self, committed):
        error = UltraTemporalCleanupError(len(self._retired) + (0 if self.pool is None else self.pool.pending_retirements), committed=committed)
        error.retirement_owner = self
        return error

    def _cleanup(self, committed):
        self._cleanup_committed = committed
        if self.pool is not None and self.pool.pending_retirements:
            try: self.pool.retry_cleanup()
            except Exception as cause: raise self._cleanup_error(committed) from cause
        while self._retired:
            entry = self._retired[0]
            try:
                close = getattr(entry.resource, "close", None)
                close() if callable(close) else entry.resource.release()
            except Exception as cause: raise self._cleanup_error(committed) from cause
            self._retired.pop(0)
        self._cleanup_committed = None

    def _retain_storage_failure(self, error):
        result = getattr(error, "result_owner", None)
        if type(result) in (UltraPagedConnectionMatrix, UltraPagedVector, UltraPagedVectorCandidate):
            if not any(entry.resource is result for entry in self._retired):
                self._retired.append(_Retired(result))

    def retry_cleanup(self):
        if "_lock" not in self.__dict__: return  # No authority was admitted before validation failed.
        with self._lock:
            if self._busy: raise RuntimeError("cannot reenter Ultra STDP cleanup")
            self._busy = True
            try:
                if self.pool is not None: self.pool.retry_cleanup()
                self._cleanup(bool(self._cleanup_committed))
            finally: self._busy = False

    def _shape(self, row, column):
        if type(row) is not int or type(column) is not int or min(row, column) < 0:
            raise ValueError("recurrent block coordinates must be nonnegative integers")
        rows, columns = min(BLOCK, self.post_neurons - row * BLOCK), min(BLOCK, self.pre_neurons - column * BLOCK)
        if min(rows, columns) < 1: raise ValueError("recurrent block lies outside its declared partial-edge geometry")
        return rows, columns

    @staticmethod
    def _validate_pressure(matrix, controls):
        for row in range(matrix.rows):
            for column in range(matrix.columns):
                pressure = controls["eligibility"][row * matrix.columns + column]
                if abs(pressure) > 256 * (1 + matrix.contact(row, column).resistance) - 1:
                    raise ValueError("recurrent eligibility exceeds its own contact resistance threshold")

    def _zero_block(self, row, column):
        rows, columns = self._shape(row, column)
        count = rows * columns
        size = 8192 + (0 if self.pool else count * 12 + rows * 8)
        lease = self.resources.acquire(size, "Ultra STDP allocated block authority and controls")
        matrix, controls = None, {}
        try:
            values = (0 for _ in range(count))
            matrix = (UltraConnectionMatrix.from_values(rows, columns, values) if self.pool is None else
                      UltraPagedConnectionMatrix.from_values(self.pool, rows, columns, values))
            for name, (dtype, bounds) in _CONTROL_SPECS.items():
                controls[name] = RecurrentControl.zeros(dtype, count, bounds=bounds, pool=self.pool)
            return _Block(matrix, controls, lease)
        except BaseException as error:
            self._retain_storage_failure(error)
            if matrix is not None and self.pool is not None: self._retired.append(_Retired(matrix))
            for value in controls.values(): self._retired.append(_Retired(value))
            self._retired.append(_Retired(lease)); raise

    def _tile_ranges(self, rows, columns):
        cells = max(1, (self.tile_bytes - 4096) // 512)
        width = min(columns, cells)
        height = max(1, min(rows, cells // width))
        for r0 in range(0, rows, height):
            for c0 in range(0, columns, width):
                yield r0, min(rows, r0 + height), c0, min(columns, c0 + width)

    @staticmethod
    def _tile(edit, region):
        r0, r1, c0, c1 = region
        matrix = edit.matrix
        contacts = [matrix.contact(row, column) for row in range(r0, r1) for column in range(c0, c1)]
        shape = (r1 - r0, c1 - c0)
        signs = torch.tensor([item.sign for item in contacts], dtype=torch.int8).reshape(shape)
        strengths = torch.tensor([item.strength for item in contacts], dtype=torch.int32).reshape(shape)
        resistance = torch.tensor([item.resistance for item in contacts], dtype=torch.int32).reshape(shape)
        controls = {name: torch.tensor([value[row * matrix.columns + column]
                    for row in range(r0, r1) for column in range(c0, c1)],
                    dtype=torch.int16 if name == "eligibility" else torch.float32).reshape(shape)
                    for name, value in edit.controls.items()}
        return signs, strengths, resistance, controls

    def _update(self, edit, region, timing):
        previous, strengths, resistance, values = self._tile(edit, region)
        active = timing.ne(0)
        stability, uses, eligibility = values["stability"], values["uses"], values["eligibility"]
        delta = (self.learning_rate / (1 + stability)) * timing
        if not bool(torch.isfinite(timing).all()) or not bool(torch.isfinite(delta).all()):
            raise ValueError("Ultra local timing/learning activity overflowed float32 controls")
        agreement = previous.sign().eq(delta.sign()) | previous.eq(0)
        stability.add_(torch.where(agreement, torch.full_like(stability, self.metaplasticity_rate),
                                  torch.full_like(stability, -self.metaplasticity_rate * .25)) * active).clamp_(0, 20)
        uses.add_(active.to(uses.dtype))
        increments = (delta / max(self.learning_rate, 1e-6) * 256).round().clamp(-256, 256).to(torch.int32)
        threshold = 256 * (1 + resistance)
        pressure = eligibility.to(torch.int32) + increments
        transition = torch.where(pressure >= threshold, 1, torch.where(pressure <= -threshold, -1, 0))
        amplitude = previous.to(torch.int32) * strengths
        proposed = amplitude + transition
        overflow = torch.where(proposed.abs() > 26, transition, 0).to(torch.int8)
        updated = proposed.clamp(-26, 26)
        difference = updated - amplitude
        strengthening = difference.ne(0) & amplitude.ne(0) & amplitude.sign().eq(transition.sign())
        weakening = difference.ne(0) & amplitude.ne(0) & ~amplitude.sign().eq(transition.sign())
        resistance = (resistance + strengthening.to(torch.int32) - weakening.to(torch.int32)).clamp(0, 15)
        bound = 256 * (1 + resistance) - 1
        pressure = torch.maximum(-bound, torch.minimum(bound, pressure - transition * threshold)).to(torch.int16)
        r0, r1, c0, c1 = region
        replacements = []
        for row in range(r0, r1):
            for column in range(c0, c1):
                local, index = (row - r0, column - c0), row * edit.matrix.columns + column
                weight = int(updated[local])
                old = edit.matrix.contact(row, column)
                strength = max(1, abs(weight)) if bool(active[local]) else old.strength
                resist = int(resistance[local]) if bool(active[local]) else old.resistance
                sign = (weight > 0) - (weight < 0)
                if (old.sign, old.strength, old.resistance) != (sign, strength, resist):
                    replacements.append(UltraConnectionUpdate(row, column, sign, strength, resist))
                edit.controls["eligibility"][index] = int(pressure[local])
                edit.controls["stability"][index] = float(stability[local])
                edit.controls["uses"][index] = float(uses[local])
        if replacements: edit.update_matrix(replacements)
        return delta, active, difference, overflow, previous, strengths, values

    @staticmethod
    def _present(signs, strengths, resistance, controls):
        return signs.ne(0) | strengths.ne(1) | resistance.ne(0) | controls["eligibility"].ne(0) | controls["stability"].ne(0) | controls["uses"].ne(0)

    @torch.no_grad()
    def step(self, pre_spikes, post_spikes):
        if pre_spikes.numel() != self.pre_neurons or post_spikes.numel() != self.post_neurons:
            raise ValueError("spike vector geometry differs from Ultra recurrence")
        if pre_spikes.device.type != "cpu" or post_spikes.device.type != "cpu" or self.pre_trace.device.type != "cpu":
            from .ultra_device_activity import require_device_activity
            require_device_activity(self.resources)
        with self._operation():
            lease = self.resources.acquire(self.tile_bytes + (self.pre_neurons + self.post_neurons) * 32 + 8192 + len(self._blocks) * 512,
                                           "Ultra whole STDP step staging and bounded tile")
            edits, staged, new_bases = {}, {}, []
            committed = False
            try:
                pre, post = pre_spikes.detach().reshape(-1).cpu().float(), post_spikes.detach().reshape(-1).cpu().float()
                old_pre, old_post = self.pre_trace.detach().cpu().clone(), self.post_trace.detach().cpu().clone()
                if any(not bool(torch.isfinite(value).all()) or bool((value < 0).any()) for value in (pre, post, old_pre, old_post)):
                    raise ValueError("Ultra spike/timing activity must be finite and nonnegative")
                layers = {}
                for key in self._blocks:
                    layers.setdefault(parse_block_key(key), {})[block_layer(key)] = key
                next_layer = dict(self._next_layer)
                absolute = signed = 0.0
                level_abs = level_signed = changed_count = active_count = contact_updates = new_contacts = 0
                def ensure(row, column, layer):
                    if type(layer) is not int or not 0 <= layer < _LIMIT:
                        raise OverflowError("Ultra recurrence stable layer identity exhausted")
                    key = block_key(row, column, layer)
                    if key not in edits:
                        base = self._blocks.get(key)
                        if base is None:
                            base = self._zero_block(row, column); new_bases.append(base)
                        edits[key] = _Edit(self, base)
                        layers.setdefault((row, column), {})[layer] = key
                        next_layer[(row, column)] = max(next_layer.get((row, column), 1), layer + 1)
                    return edits[key]
                for row in range(math.ceil(self.post_neurons / BLOCK)):
                    a = row * BLOCK
                    if not bool(post[a:a + BLOCK].ne(0).any()) and not bool(old_post[a:a + BLOCK].ne(0).any()): continue
                    for column in range(math.ceil(self.pre_neurons / BLOCK)):
                        b = column * BLOCK
                        if not ((bool(post[a:a + BLOCK].ne(0).any()) and bool(old_pre[b:b + BLOCK].ne(0).any())) or
                                (bool(old_post[a:a + BLOCK].ne(0).any()) and bool(pre[b:b + BLOCK].ne(0).any()))): continue
                        rows, columns = self._shape(row, column)
                        for region in self._tile_ranges(rows, columns):
                            r0, r1, c0, c1 = region
                            timing = self.a_plus * (post[a+r0:a+r1, None] * old_pre[None, b+c0:b+c1])
                            timing = timing - self.a_minus * (old_post[a+r0:a+r1, None] * pre[None, b+c0:b+c1])
                            if not bool(timing.ne(0).any()): continue
                            ensure(row, column, 0)
                            growing, changed = torch.zeros_like(timing, dtype=torch.int8), torch.zeros_like(timing, dtype=torch.bool)
                            for layer in sorted(layers[(row, column)]):
                                edit = ensure(row, column, layer)
                                signs, strengths, resistance, controls = self._tile(edit, region)
                                present = self._present(signs, strengths, resistance, controls)
                                local = timing if layer == 0 else timing * present
                                delta, active, difference, overflow, _signs, _strengths, _values = self._update(edit, region, local)
                                absolute += float(delta.abs().double().sum()); signed += float(delta.double().sum())
                                contact_updates += int(active.sum())
                                if layer == 0:
                                    active_count += int(active.sum()); growing = overflow
                                else:
                                    amplitude = signs.int() * strengths + difference
                                    growing = torch.where(present & (amplitude * growing.int() < 26), 0, growing)
                                level_abs += int(difference.abs().sum()); level_signed += int(difference.sum()); changed |= difference.ne(0)
                            if bool(growing.ne(0).any()):
                                count = int(growing.ne(0).sum())
                                candidates = sorted((*[layer for layer in layers[(row, column)] if layer], next_layer.get((row, column), 1)))
                                remaining = growing.clone()
                                for layer in candidates:
                                    if not bool(remaining.ne(0).any()): break
                                    edit = ensure(row, column, layer)
                                    signs, strengths, resistance, controls = self._tile(edit, region)
                                    free = remaining.ne(0) & ~self._present(signs, strengths, resistance, controls)
                                    updates = []
                                    for local_row, local_column in free.nonzero().tolist():
                                        rr, cc = r0 + local_row, c0 + local_column
                                        index = rr * columns + cc
                                        updates.append(UltraConnectionUpdate(rr, cc, int(remaining[local_row, local_column]), 1, 0))
                                        edit.controls["uses"][index] = 1.0
                                        edit.controls["stability"][index] = max(0.0, min(20.0, self.metaplasticity_rate))
                                    if updates: edit.update_matrix(updates)
                                    remaining = torch.where(free, 0, remaining)
                                if bool(remaining.ne(0).any()): raise RuntimeError("Ultra parallel admission did not cover all requested contacts")
                                new_contacts += count; level_abs += count; level_signed += int(growing.int().sum()); changed |= growing.ne(0)
                            changed_count += int(changed.sum())
                for key, edit in edits.items(): staged[key] = edit.freeze()
                trace_pre, trace_post = old_pre.mul_(self.pre_decay).add_(pre), old_post.mul_(self.post_decay).add_(post)
                events = int(self.plasticity_events) + active_count
                if events > _LIMIT or self.mutation_revision >= _LIMIT: raise OverflowError("Ultra recurrence counters exhausted")
                if not bool(torch.isfinite(trace_pre).all()) or not bool(torch.isfinite(trace_post).all()):
                    raise ValueError("Ultra timing traces overflowed their float32 activity state")
                trace_pre, trace_post = trace_pre.to(self.pre_trace.device), trace_post.to(self.post_trace.device)
                event_tensor = torch.tensor(events, dtype=torch.long, device=self.plasticity_events.device)
                updated = dict(self._blocks); updated.update(staged)
                old_blocks = [self._blocks[key] for key in staged if key in self._blocks]
                self._blocks, self._next_layer = updated, next_layer
                self._buffers["pre_trace"], self._buffers["post_trace"] = trace_pre, trace_post
                self._buffers["plasticity_events"] = event_tensor
                self.mutation_revision += 1
                committed = True
                for block in old_blocks: self._retired.append(_Retired(block))
                return STDPUpdateSummary(absolute, signed, level_abs, level_signed, changed_count, active_count, contact_updates, new_contacts)
            except UltraTemporalCleanupError as error:
                error.storage_generation_committed = error.committed
                error.committed, error.retirement_owner = committed, self
                error.phase = "ultra-recurrent-step"
                raise
            finally:
                if not committed:
                    for value in staged.values(): self._retired.append(_Retired(value))
                for value in edits.values():
                    if not value.closed: self._retired.append(_Retired(value))
                for value in new_bases: self._retired.append(_Retired(value))
                self._retired.append(_Retired(lease))
                self._cleanup(committed)

    @torch.no_grad()
    def recurrent(self, inputs):
        if inputs.numel() != self.pre_neurons or not inputs.is_floating_point():
            raise ValueError("Ultra recurrence needs a floating activity vector of declared width")
        with self._operation():
            lease = self.resources.acquire((self.pre_neurons + self.post_neurons) * 32 + self.tile_bytes,
                                           "Ultra recurrent live activity and bounded projection")
            try:
                if inputs.device.type != "cpu":
                    from .ultra_device_recurrence import recurrent
                    return recurrent(self, inputs)
                vector = inputs.detach().reshape(-1).cpu()
                if not bool(torch.isfinite(vector).all()): raise ValueError("Ultra recurrence needs finite activity")
                output = torch.zeros(self.post_neurons, dtype=vector.dtype)
                for key in sorted(self._blocks, key=lambda key: (*parse_block_key(key), block_layer(key))):
                    row, column = parse_block_key(key)
                    matrix = self._blocks[key].matrix
                    values = tuple(float(value) for value in vector[column*BLOCK:column*BLOCK+matrix.columns])
                    projected = matrix.forward((values,), tile_rows=8, tile_columns=64)[0]
                    output[row*BLOCK:row*BLOCK+matrix.rows].add_(torch.tensor(projected, dtype=output.dtype))
                if not bool(torch.isfinite(output).all()): raise ValueError("Ultra recurrence overflowed activity dtype")
                return output.to(inputs.device)
            finally:
                self._retired.append(_Retired(lease)); self._cleanup(False)

    def reset_activity(self):
        if self.pre_trace.device.type != "cpu":
            from .ultra_device_activity import require_device_activity
            require_device_activity(self.resources)
        with self._operation():
            if self.mutation_revision >= _LIMIT: raise OverflowError("Ultra recurrence counter exhausted")
            lease = self.resources.acquire((self.pre_neurons + self.post_neurons) * 4 + 512,
                                           "Ultra recurrent activity-only reset candidates")
            committed = False
            try:
                pre, post = torch.zeros_like(self.pre_trace), torch.zeros_like(self.post_trace)
                self._buffers["pre_trace"], self._buffers["post_trace"] = pre, post
                self.mutation_revision += 1
                committed = True
            finally:
                self._retired.append(_Retired(lease)); self._cleanup(committed)

    def active_synapse_count(self):
        with self._operation(): return self._active_synapse_count()

    def _active_synapse_count(self):
        quiet, quiet_address = _COUNT_QUIET
        if (not self._blocks or self.pool is None or not _recurrent_count_runtime.configured()
                or type(self) is not UltraSTDPSynapses or type(self._blocks) is not dict
                or int is not _COUNT_BUILTINS[0] or next is not _COUNT_BUILTINS[1]
                or range is not _COUNT_BUILTINS[2] or sum is not _COUNT_BUILTINS[3] or type is not _COUNT_BUILTINS[4]
                or _recurrent_pages.quiet_recurrent_count_boundary is not quiet
                or not _recurrent_count_runtime.matches(quiet, quiet_address) or not quiet()):
            return sum(int(block.matrix.contact(row, column).sign != 0)
                       for block in self._blocks.values() for row in range(block.matrix.rows) for column in range(block.matrix.columns))

        total = 0
        warm, warm_address = _COUNT_WARM
        for block in self._blocks.values():
            literal = (int(block.matrix.contact(row, column).sign != 0)
                       for row in range(block.matrix.rows) for column in range(block.matrix.columns))
            matrix = block.matrix
            if (type(block) is _Block and type(matrix) is UltraPagedConnectionMatrix
                    and matrix.pool is self.pool
                    and type(matrix.rows) is int and 1 <= matrix.rows <= 64
                    and type(matrix.columns) is int and 1 <= matrix.columns <= 64
                    and matrix.rows * matrix.columns >= _recurrent_pages._RECURRENT_COUNT_MIN_CELLS):
                # Full literal first cell: cold page admission, Stop and any
                # installed observer execute before the optional warm scan.
                first = next(literal)
                count = (warm(matrix, first) if block.matrix is matrix and matrix.pool is self.pool
                    and _recurrent_pages.maybe_warm_recurrent_active_count is warm
                    and _recurrent_count_runtime.matches(warm, warm_address) else None)
                total += first + sum(literal) if count is None else count
            else:
                total += sum(literal)
        return total

    def stability_mean(self, prefix=None):
        if prefix is not None and (type(prefix) is not int or prefix < 1):
            raise ValueError("stability prefix must be a positive neuron count")
        rows = self.post_neurons if prefix is None else min(self.post_neurons, int(prefix))
        columns = self.pre_neurons if prefix is None else min(self.pre_neurons, int(prefix))
        total = 0.0
        with self._operation():
            for key, block in self._blocks.items():
                a, b = parse_block_key(key)
                for row in range(min(block.matrix.rows, max(0, rows-a*BLOCK))):
                    for column in range(min(block.matrix.columns, max(0, columns-b*BLOCK))):
                        total += block.controls["stability"][row * block.matrix.columns + column]
        return total / max(1, rows * columns)

    def decay_unused(self, amount=1e-4):
        _finite(amount, "requested learned weakening")
        with self._operation():
            return {"changed": False, "reason": "retained-evidence-required", "learnedKnowledgeDecayed": False}

    @property
    def logical_connectivity_count(self): return self.pre_neurons * self.post_neurons
    @property
    def logical_ternary_parameter_count(self):
        return sum(block.matrix.rows * block.matrix.columns for block in self._blocks.values())

    def inventory(self):
        with self._operation():
            return {"format": FORMAT, "version": VERSION, "ownerId": self.owner_id,
                "potentialPairs": self.logical_connectivity_count, "allocatedSlots": self.logical_ternary_parameter_count,
                "liveContacts": self._active_synapse_count(), "allocatedLayers": len(self._blocks),
                "packedLearnedBytes": sum(block.matrix.packed_authoritative_bytes for block in self._blocks.values()),
                "controlBytes": sum(value.nbytes for block in self._blocks.values() for value in block.controls.values()),
                "activityVectorBytes": (self.pre_neurons + self.post_neurons) * 4 + 16,
                "ownerMetadataAllowanceBytes": 8192,
                "blockMetadataAllowanceBytes": 8192 * len(self._blocks),
                "strengthRange": (1, 26), "implicitAbsentSlotsAreZero": True,
                "storage": "shared-ultra-page-pool" if self.pool else "resident-compact-blocks",
                "mutationRevision": self.mutation_revision, "pendingRetirements": len(self._retired),
                "legacyArchiveCompatible": False, "neuronResizeIntegrated": False, "processRssMeasured": False}

    def sparse_state_status(self): return self.inventory()

    @staticmethod
    def _unsupported_legacy_adapter():
        raise RuntimeError("Ultra recurrence requires its explicit safe packed26 snapshot/inspection adapter; legacy16 tensor archives cannot represent it")

    def _save_to_state_dict(self, *args, **kwargs): self._unsupported_legacy_adapter()
    def _load_from_state_dict(self, *args, **kwargs): self._unsupported_legacy_adapter()
    def prepare_bounded_state_load(self, *args, **kwargs): self._unsupported_legacy_adapter()
    def validate_bounded_state_load(self): self._unsupported_legacy_adapter()
    def authoritative_packed_tensors(self): self._unsupported_legacy_adapter()
    def iter_packed_tiles(self, *args, **kwargs): self._unsupported_legacy_adapter()

    def _policy(self):
        return {name: getattr(self, name) for name in ("learning_rate", "pre_decay", "post_decay", "a_plus", "a_minus", "metaplasticity_rate")}

    def generation_signature(self):
        with self._lock:
            return (FORMAT, self.owner_id, id(self), self._epoch, self.mutation_revision,
                    tuple((key, id(block.matrix)) for key, block in sorted(self._blocks.items())), tuple(self._policy().items()),
                    tuple((name, id(value), value._version) for name, value in self._buffers.items()), self._closed)

    @contextmanager
    def _learned_phase(self):
        """Callback-free phase setup for a trusted collective learned hash."""
        with self._operation():
            capability = object()
            self._learned_capability = capability
            try: yield capability
            finally: del self._learned_capability

    @contextmanager
    def learned_read(self, *, chunk_bytes=4096):
        if type(chunk_bytes) is not int or not 64 <= chunk_bytes <= 1024 * 1024:
            raise ValueError("learned recurrence chunks must be between64bytes and1MiB")
        with self._learned_phase() as capability:
            lease = self.resources.acquire(8192 + chunk_bytes * 2 + len(self._blocks) * 512,
                                           "Ultra bounded recurrent learned-state framing")
            try: yield capability
            finally:
                self._retired.append(_Retired(lease)); self._cleanup(False)

    def _iter_learned_chunks(self, *, capability, chunk_bytes=4096):
        """Exact framed learned subset; callers never receive a float master.

        The historical-presence bit records a used zero-sign path without
        hashing its use-count value. Temporary pressure/traces/counters and
        numerical policy are deliberately not part of learned identity.
        """
        if (not self._busy or capability is None or capability is not getattr(self, "_learned_capability", None)
                or type(chunk_bytes) is not int or not 64 <= chunk_bytes <= 1024 * 1024):
            raise RuntimeError("learned recurrence streaming needs its exact active read capability")
        def split(data):
            view = memoryview(data).cast("B")
            for start in range(0, len(view), chunk_bytes): yield view[start:start + chunk_bytes].tobytes()
        def field(name, size, chunks):
            label = name.encode("utf-8")
            yield from split(struct.pack("<IQ", len(label), size) + label)
            total = 0
            for chunk in chunks:
                if type(chunk) is not bytes or not chunk or len(chunk) > chunk_bytes:
                    raise RuntimeError("recurrent learned source violated its bounded byte contract")
                total += len(chunk)
                if total > size: raise RuntimeError("recurrent learned source exceeded its declared length")
                yield chunk
            if total != size: raise RuntimeError("recurrent learned source ended before its declared length")
        yield from field("format:utf8", len(b"ultra-native-stdp-learned-v1"), (b"ultra-native-stdp-learned-v1",))
        yield from field("geometry:u64le", 16, (struct.pack("<QQ", self.post_neurons, self.pre_neurons),))
        def epochs():
            yield struct.pack("<Q", len(self._next_layer))
            for (row, column), value in sorted(self._next_layer.items()): yield struct.pack("<QQQ", row, column, value)
        yield from field("stable-next-layers:u64le", 8 + len(self._next_layer) * 24, epochs())
        for key, block in sorted(self._blocks.items()):
            matrix, prefix = block.matrix, "layer:" + key + ":"
            if len(matrix.parallel) or getattr(matrix.parallel, "slots", 0):
                raise RuntimeError("recurrent layer contains unregistered parallel contacts")
            yield from field(prefix + "geometry:u64le", 16, (struct.pack("<QQ", matrix.rows, matrix.columns),))
            for role in ("signs", "strengths", "resistance"):
                if self.pool is None:
                    data = getattr(matrix, role); size, chunks = len(data), split(data)
                else:
                    stream = matrix._streams[role]
                    size, chunks = stream.length, (part for page in stream.chunks() for part in split(page))
                yield from field(prefix + role + ":packed", size, chunks)
            stability = block.controls["stability"]
            if self.pool is not None:
                stable_chunks = (part for page in stability._data.iter_chunks() for part in split(page))
            elif sys.byteorder == "little": stable_chunks = split(stability._data)
            else:
                def stable():
                    for start in range(0, len(stability), chunk_bytes // 4):
                        data = array("f", stability._data[start:start + chunk_bytes // 4]); data.byteswap()
                        yield data.tobytes()
                stable_chunks = stable()
            yield from field(prefix + "stability:float32le", stability.nbytes, stable_chunks)
            def presence():
                output, bits, value = bytearray(), 0, 0
                for row in range(matrix.rows):
                    for column in range(matrix.columns):
                        index, contact = row * matrix.columns + column, matrix.contact(row, column)
                        present = (contact.sign != 0 or contact.strength != 1 or contact.resistance != 0
                            or stability[index] != 0 or block.controls["uses"][index] > 0)
                        value |= int(present) << bits; bits += 1
                        if bits == 8:
                            output.append(value); bits, value = 0, 0
                        if len(output) == chunk_bytes:
                            yield bytes(output); output.clear()
                if bits: output.append(value)
                if output: yield bytes(output)
            yield from field(prefix + "historical-presence:bits", (matrix.rows * matrix.columns + 7) // 8, presence())

    def iter_learned_chunks(self, *, chunk_bytes=4096):
        with self.learned_read(chunk_bytes=chunk_bytes) as capability:
            yield from self._iter_learned_chunks(capability=capability, chunk_bytes=chunk_bytes)

    @staticmethod
    def _tensor_bytes(value):
        if value.dtype != torch.float32: raise ValueError("Ultra recurrent traces must retain explicit float32 activity")
        data = array("f", (float(item) for item in value.detach().reshape(-1).cpu()))
        if sys.byteorder != "little": data.byteswap()
        return data.tobytes()

    def _snapshot(self):
        snapshot = {"format": FORMAT, "version": VERSION, "ownerId": self.owner_id,
            "shape": (self.post_neurons, self.pre_neurons), "traceEndianness": "little",
            "storage": "paged" if self.pool else "resident",
            "poolOwner": None if self.pool is None else self.pool.owner_scope,
            "policy": self._policy(), "revision": self.mutation_revision,
            "preTrace": self._tensor_bytes(self.pre_trace), "postTrace": self._tensor_bytes(self.post_trace),
            "plasticityEvents": int(self.plasticity_events), "decayCycles": int(self.decay_cycles),
            "nextLayers": tuple((row, column, value) for (row, column), value in sorted(self._next_layer.items())),
            "layers": []}
        try:
            for key, block in sorted(self._blocks.items()):
                entry = {"key": key, "controls": {}}
                snapshot["layers"].append(entry)
                entry["matrix"] = block.matrix.snapshot()
                for name, value in block.controls.items(): entry["controls"][name] = value.snapshot()
            snapshot["layers"] = tuple(snapshot["layers"])
            return snapshot
        except BaseException:
            self._retired.append(_Retired(_SnapshotRetirement(snapshot)))
            raise

    def release_capture(self, value):
        """Retire page-reader pins of a caller-owned capture, not canonical state."""
        if type(value) is not dict or value.get("format") != FORMAT or value.get("ownerId") != self.owner_id:
            raise ValueError("only this recurrence's explicit capture can be released")
        with self._lock:
            if self._busy: raise RuntimeError("cannot reenter Ultra recurrent snapshot retirement")
            self._busy = True
            try:
                self._retired.append(_Retired(_SnapshotRetirement(value)))
                self._cleanup(False)
            finally: self._busy = False

    def capture(self):
        """Caller-owned safe snapshot; never expands implicit potential pairs."""
        with self._operation():
            size = 16384 + len(self._blocks) * 8192 + (self.pre_neurons + self.post_neurons) * 8
            if self.pool is None:
                size += sum(block.matrix.packed_authoritative_bytes + sum(value.nbytes for value in block.controls.values())
                            for block in self._blocks.values()) * 2
            lease = self.resources.acquire(size, "Ultra recurrent complete allocated snapshot admission")
            try: return self._snapshot()
            finally:
                self._retired.append(_Retired(lease)); self._cleanup(False)

    def save(self, store, revision):
        if type(store) is not UltraStateStore: raise TypeError("Ultra recurrence save needs an actual safe StateStore")
        with self._operation():
            size = 32768 + len(self._blocks) * 8192 + (self.pre_neurons + self.post_neurons) * 8
            if self.pool is None:
                size += sum(block.matrix.packed_authoritative_bytes + sum(value.nbytes for value in block.controls.values())
                            for block in self._blocks.values()) * 2
            lease = self.resources.acquire(size, "Ultra recurrent safe snapshot and file transfer admission")
            committed, snapshot = False, None
            try:
                snapshot = self._snapshot()
                result = store.save(snapshot, revision)
                committed = True
                return result
            finally:
                if snapshot is not None: self._retired.append(_Retired(_SnapshotRetirement(snapshot)))
                self._retired.append(_Retired(lease)); self._cleanup(committed)

    @staticmethod
    def _bytes(value, expected):
        if type(value) is VerifiedBlob:
            if value.size != expected: raise ValueError("recurrent byte leaf has another geometry")
            value = value.materialize()
        if type(value) is not bytes or len(value) != expected: raise ValueError("recurrent byte leaf is incomplete")
        return value

    @classmethod
    def _resident_bytes(cls, value, remaining=None):
        if remaining is None: remaining = [BLOCK * BLOCK * 16 + 8192, 1024]
        remaining[1] -= 1
        if remaining[1] < 0: raise ValueError("resident recurrent layer metadata exceeds bounded geometry")
        if type(value) in (VerifiedBlob, bytes):
            size = value.size if type(value) is VerifiedBlob else len(value)
            remaining[0] -= size
            if remaining[0] < 0: raise ValueError("resident recurrent layer bytes exceed bounded geometry")
            return value.materialize() if type(value) is VerifiedBlob else value
        if type(value) is dict:
            if len(value) > remaining[1]: raise ValueError("resident recurrent metadata closure is excessive")
            return {key: cls._resident_bytes(item, remaining) for key, item in value.items()}
        if type(value) in (tuple, list):
            if len(value) > remaining[1]: raise ValueError("resident recurrent metadata closure is excessive")
            result = (cls._resident_bytes(item, remaining) for item in value)
            return tuple(result) if type(value) is tuple else list(result)
        return value

    @classmethod
    def _restore_trace(cls, value, count):
        raw = cls._bytes(value, count * 4)
        data = array("f"); data.frombytes(raw)
        if sys.byteorder != "little": data.byteswap()
        return torch.frombuffer(data, dtype=torch.float32).clone()

    def restore(self, value, *, _restore_source=None):
        if _restore_source is not None: _restore_source.require_candidate(self, value)
        fields = {"format", "version", "ownerId", "shape", "storage", "poolOwner", "policy", "revision",
                  "preTrace", "postTrace", "plasticityEvents", "decayCycles", "nextLayers", "layers", "traceEndianness"}
        if (type(value) is not dict or set(value) != fields or value["format"] != FORMAT
                or type(value["version"]) is not int or value["version"] != VERSION or value["ownerId"] != self.owner_id
                or type(value["shape"]) not in (tuple, list) or tuple(value["shape"]) != (self.post_neurons, self.pre_neurons)
                or value["traceEndianness"] != "little"
                or value["storage"] != ("paged" if self.pool else "resident")
                or value["poolOwner"] != (None if self.pool is None else self.pool.owner_scope)
                or type(value["layers"]) is not tuple or type(value["nextLayers"]) is not tuple
                or type(value["policy"]) is not dict or set(value["policy"]) != set(self._policy())):
            raise ValueError("Ultra recurrence snapshot has another owner, version, storage or geometry")
        policy = {name: _finite(item, "stored recurrent policy") for name, item in value["policy"].items()}
        if any(policy[name] > 1 for name in ("pre_decay", "post_decay")): raise ValueError("stored timing decay is invalid")
        for name in ("revision", "plasticityEvents", "decayCycles"):
            if type(value[name]) is not int or not 0 <= value[name] <= _LIMIT: raise ValueError("stored recurrent counter invalid")
        with self._operation():
            if self._epoch >= _LIMIT: raise OverflowError("Ultra recurrence restore epoch exhausted")
            size = 32768 + len(value["layers"]) * (8192 + (BLOCK * BLOCK * 36 if self.pool is None else 8192))
            size += (self.pre_neurons + self.post_neurons) * 16
            lease = self.resources.acquire(size, "Ultra recurrent all-layer restore candidates")
            staged, next_layers, committed = {}, {}, False
            try:
                for row, column, next_id in value["nextLayers"]:
                    self._shape(row, column)
                    if type(next_id) is not int or not 1 <= next_id <= _LIMIT or (row, column) in next_layers:
                        raise ValueError("recurrent next-layer epoch is invalid or duplicated")
                    next_layers[(row, column)] = next_id
                for entry in value["layers"]:
                    if type(entry) is not dict or set(entry) != {"key", "matrix", "controls"}: raise ValueError("recurrent layer closure differs")
                    key = entry["key"]
                    row, column = parse_block_key(key); layer = block_layer(key)
                    rows, columns = self._shape(row, column)
                    if key in staged or layer >= next_layers.get((row, column), 0): raise ValueError("recurrent stable layer identity is duplicate or recycled")
                    state = self._resident_bytes(entry) if self.pool is None else entry
                    matrix = (UltraConnectionMatrix.from_snapshot(state["matrix"]) if self.pool is None else
                              UltraPagedConnectionMatrix.from_snapshot(self.pool, state["matrix"], _restore_source=_restore_source))
                    controls, block_lease = {}, None
                    try:
                        if matrix.shape != (rows, columns) or len(matrix.parallel) or getattr(matrix.parallel, "slots", 0):
                            raise ValueError("recurrent layer contains wrong partial edges or hidden duplicate contacts")
                        if type(state["controls"]) is not dict or set(state["controls"]) != set(_CONTROL_SPECS):
                            raise ValueError("recurrent control field closure differs")
                        block_lease = self.resources.acquire(8192 + (0 if self.pool else rows * columns * 12 + rows * 8),
                                                              "Ultra restored recurrent block lifetime")
                        for name, (dtype, bounds) in _CONTROL_SPECS.items():
                            controls[name] = RecurrentControl.from_snapshot(state["controls"][name], dtype=dtype,
                                length=rows * columns, bounds=bounds, pool=self.pool, _restore_source=_restore_source)
                        self._validate_pressure(matrix, controls)
                        staged[key] = _Block(matrix, controls, block_lease)
                    except BaseException as error:
                        self._retain_storage_failure(error)
                        if self.pool is not None: self._retired.append(_Retired(matrix))
                        for item in controls.values(): self._retired.append(_Retired(item))
                        if block_lease is not None: self._retired.append(_Retired(block_lease))
                        raise
                for key in staged:
                    row, column = parse_block_key(key)
                    if block_layer(key) and block_key(row, column) not in staged:
                        raise ValueError("parallel recurrence layer lacks its base identity")
                pre = self._restore_trace(value["preTrace"], self.pre_neurons)
                post = self._restore_trace(value["postTrace"], self.post_neurons)
                if any(not bool(torch.isfinite(item).all()) or bool((item < 0).any()) for item in (pre, post)):
                    raise ValueError("stored recurrent trace is invalid")
                pre, post = pre.to(self.pre_trace.device), post.to(self.post_trace.device)
                events = torch.tensor(value["plasticityEvents"], dtype=torch.long, device=self.plasticity_events.device)
                cycles = torch.tensor(value["decayCycles"], dtype=torch.long, device=self.decay_cycles.device)
                old = self._blocks
                self._blocks, self._next_layer = staged, next_layers
                self._buffers.update(pre_trace=pre, post_trace=post, plasticity_events=events, decay_cycles=cycles)
                for name, item in policy.items(): setattr(self, name, item)
                self.mutation_revision = value["revision"]
                self._epoch += 1
                committed = True
                for block in old.values(): self._retired.append(_Retired(block))
            except UltraTemporalCleanupError as error:
                self._retain_storage_failure(error)
                error.storage_generation_committed = error.committed
                error.committed, error.retirement_owner = committed, self
                error.phase = "ultra-recurrent-restore"
                raise
            finally:
                if not committed:
                    for block in staged.values(): self._retired.append(_Retired(block))
                self._retired.append(_Retired(lease)); self._cleanup(committed)

    @classmethod
    def from_native(cls, source, *, owner_id, resources=None, pool=None, **settings):
        if type(source) is not STDPSynapses or not hasattr(source, "_sparse_state") or not source._sparse_state.ready:
            raise ValueError("Ultra recurrence conversion needs an actual ready native sparse STDP owner")
        resources = resources or (pool.resources if pool is not None else ResourceHooks())
        target = cls(source.pre_neurons, source.post_neurons, owner_id=owner_id, resources=resources, pool=pool,
            learning_rate=source.learning_rate, a_plus=source.a_plus, a_minus=source.a_minus,
            metaplasticity_rate=source.metaplasticity_rate, **settings)
        def signature():
            return (source._sparse_state._generation, tuple((key, id(block), tuple((name, id(value), int(value._version))
                for name, value in block._buffers.items())) for key, block in sorted(source.blocks.items())),
                tuple((name, id(source._buffers[name]), int(source._buffers[name]._version))
                      for name in ("pre_trace", "post_trace", "plasticity_events", "decay_cycles")),
                tuple(getattr(source, name) for name in target._policy()))
        before = signature()
        try:
            with source._operation():
                source.validate_bounded_state_load()
                target.pre_decay, target.post_decay = source.pre_decay, source.post_decay
                for key, block in sorted(source.blocks.items()):
                    row, column = parse_block_key(key)
                    rows, columns = target._shape(row, column)
                    if (block.rows, block.columns) != (rows, columns): raise ValueError("native recurrent partial-edge geometry differs")
                    read = resources.acquire(8192 + rows * columns * 96, "Ultra bounded native recurrent block conversion")
                    matrix, controls, lifetime = None, {}, None
                    try:
                        packed = block._packed_weights.detach().cpu()
                        state = block._connection_state.detach().cpu()
                        signs = (((int(packed[r, c // 4]) >> ((c % 4) * 2)) & 3) - 1
                                 for r in range(rows) for c in range(columns))
                        strengths = ((int(state[r, c]) & 15) + 1 for r in range(rows) for c in range(columns))
                        resistance = (int(state[r, c]) >> 4 for r in range(rows) for c in range(columns))
                        lifetime = resources.acquire(8192 + (0 if pool else rows * columns * 12 + rows * 8),
                                                     "Ultra converted recurrent block lifetime")
                        matrix = (UltraConnectionMatrix.from_values(rows, columns, signs, strengths, resistance) if pool is None else
                                  UltraPagedConnectionMatrix.from_values(pool, rows, columns, signs, strengths, resistance))
                        for name, native_name in (("eligibility", "eligibility_accumulator"), ("stability", "stability"), ("uses", "uses")):
                            tensor = getattr(block, native_name)
                            dtype, bounds = _CONTROL_SPECS[name]
                            values = (int(tensor[r, c]) if dtype == "int16" else float(tensor[r, c])
                                      for r in range(rows) for c in range(columns))
                            controls[name] = RecurrentControl.from_values(dtype, rows * columns, values, bounds=bounds, pool=pool)
                        target._blocks[key] = _Block(matrix, controls, lifetime)
                        target._next_layer[(row, column)] = max(target._next_layer.get((row, column), 1), block_layer(key) + 1)
                    except BaseException as error:
                        target._retain_storage_failure(error)
                        if matrix is not None and pool is not None: target._retired.append(_Retired(matrix))
                        for value in controls.values(): target._retired.append(_Retired(value))
                        if lifetime is not None: target._retired.append(_Retired(lifetime))
                        raise
                    finally:
                        for tensor in block._buffers.values():
                            release_router_tensor_chunk(tensor, 0, tensor.numel() * tensor.element_size())
                        read.release()
                target._buffers["pre_trace"] = source.pre_trace.detach().clone()
                target._buffers["post_trace"] = source.post_trace.detach().clone()
                target._buffers["plasticity_events"] = source.plasticity_events.detach().clone()
                target._buffers["decay_cycles"] = source.decay_cycles.detach().clone()
                for name in target._policy(): _finite(getattr(target, name), "native recurrent policy")
                if target.pre_decay > 1 or target.post_decay > 1:
                    raise ValueError("native recurrent timing decay is invalid")
                if signature() != before: raise RuntimeError("native STDP source changed during conversion; new source work retained")
            return target
        except BaseException:
            try: target.close()
            except BaseException as cleanup:
                cleanup.retirement_owner = target; raise
            raise

    def close(self):
        if "_lock" not in self.__dict__: return  # Safe exact owner receipt for failed construction.
        with self._lock:
            if self._busy: raise RuntimeError("cannot close active Ultra recurrence")
            self._busy = True
            try:
                if not self._closed:
                    for value in self._blocks.values(): self._retired.append(_Retired(value))
                    self._blocks = {}
                    if self._metadata is not None:
                        self._retired.append(_Retired(self._metadata, tuple(self._buffers.values())))
                    self._closed = True
                self._cleanup(True)
            finally: self._busy = False


__all__ = ["UltraSTDPSynapses"]


from .exact_prefix_reuse import register_native_pure_module as _register_wave_recurrent_module
_register_wave_recurrent_module(globals())
