"""Explicit packed26 learning in the native runtime, with no float authority.

The native online-step contract is stronger than rollback: every repeated use
must differentiate the same contacts, then each canonical owner receives one
combined derivative. These short-lived CPU derivatives are not learned weights.
Resident owners admit their full arrays; explicitly paged-integer owners use
bounded disk-backed sparse derivative activity on their selected page pool.

Only explicitly registered Ultra trees enter here. Ordinary native projections
retain their original implementation. Mixed legacy/Ultra or floating learned
transactions are rejected before any owner update. Restore, close, policy and
topology changes are not permitted within a deferred learning step.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import threading
import weakref
from typing import Iterator

import torch
from torch import nn

from .ultra_native_runtime import REGISTRY_ATTRIBUTE, ultra_native_owners
from .ultra_torch import UltraProjectionSnapshot, UltraTorchMatrixOwner, _PackedOwnerResources
from .ultra_torch_ops import UltraLearningTransaction
from .ultra_temporal import UltraTemporalCleanupError
from .ultra_paged_gradients import UltraPagedGradientGrid


_ROW_TILE = 32
_COLUMN_TILE = 256
_ACTIVE_STEP = "_ultra_native_deferred_step"
_GRADIENT_CONSUMER = "_ultra_native_gradient_consumer"
_FROZEN_OWNERS = weakref.WeakKeyDictionary()


def _owners(roots) -> tuple[UltraTorchMatrixOwner, ...]:
    # Importing the native source is safe here: model dispatch imports this
    # module lazily only after the actual model module has finished loading.
    from .model import TERNARY_PROJECTION_TYPES

    owners, modules = {}, {}
    for root in roots:
        if not isinstance(root, nn.Module):
            raise TypeError("packed learning requires actual module roots")
        for module in root.modules():
            modules[id(module)] = module
            if hasattr(module, REGISTRY_ATTRIBUTE):
                for owner in ultra_native_owners(module):
                    owners[id(owner)] = owner
    if not owners:
        raise ValueError("Ultra learning requires an explicit canonical owner registry")
    actual = {identity for identity, module in modules.items() if isinstance(module, UltraTorchMatrixOwner)}
    if actual != set(owners):
        raise ValueError("Ultra learning registry omits an actual packed authority")
    from .ultra_connected_ownership import scope_for_roots, stable_identity
    scope = scope_for_roots(roots)
    if len({stable_identity(scope, owner) for owner in owners.values()}) != len(owners):
        raise ValueError("Ultra learning authorities need distinct stable identities")
    for module in modules.values():
        if isinstance(module, TERNARY_PROJECTION_TYPES) or getattr(module, "ternary_eligible", False):
            raise ValueError("mixed legacy or unsupported packed learning is not atomic")
        if any(parameter is not None for parameter in module._parameters.values()):
            raise ValueError("mixed floating learned parameters are not an Ultra packed transaction")
    return tuple(sorted(owners.values(), key=lambda owner: (owner.owner_id, id(owner))))


def ultra_learning_synapses(roots) -> int:
    """Count every registered contact once, including bias and parallel paths."""
    return sum(owner.matrix.rows * owner.matrix.columns + len(owner.matrix.parallel) +
               (0 if owner.bias_matrix is None else owner.bias_matrix.columns + len(owner.bias_matrix.parallel))
               for owner in _owners(tuple(roots)))


def _gradient_tiles(values, scale=1.):
    if isinstance(values, UltraPagedGradientGrid):
        for row, column, value in values.iter_tiles(tile_rows=_ROW_TILE, tile_columns=_COLUMN_TILE):
            yield row, column, value if scale == 1. else value * scale
        return
    for row in range(0, values.shape[0], _ROW_TILE):
        for column in range(0, values.shape[1], _COLUMN_TILE):
            value = values[row:row + _ROW_TILE, column:column + _COLUMN_TILE]
            yield row, column, value if scale == 1. else value * scale


@dataclass
class _DeferredOwner:
    owner: UltraTorchMatrixOwner
    signature: tuple
    snapshot: UltraProjectionSnapshot | None = None
    weight: torch.Tensor | UltraPagedGradientGrid | None = None
    staging_weight: torch.Tensor | UltraPagedGradientGrid | None = None
    bias: torch.Tensor | UltraPagedGradientGrid | None = None
    staging_bias: torch.Tensor | UltraPagedGradientGrid | None = None
    lease: object = None
    calls: int = 0
    bias_used: bool = False


class _DeferredStep:
    def __init__(self, owners, allowance, *, frozen_owners=()):
        if type(allowance) is not int or allowance < 0:
            raise ValueError("Ultra packed scratch allowance must be a nonnegative integer")
        count = sum(owner.matrix.rows * owner.matrix.columns + len(owner.matrix.parallel) +
                    (0 if owner.bias_matrix is None else owner.bias_matrix.columns + len(owner.bias_matrix.parallel))
                    for owner in owners)
        if count > allowance:
            raise ValueError("packed online step exceeds bounded scratch allowance")
        if any(_ACTIVE_STEP in owner.__dict__ or _GRADIENT_CONSUMER in owner.__dict__ or
               "_learn_tiles" in owner.__dict__ for owner in owners):
            raise RuntimeError("Ultra packed owner already has an active or overridden learning step")
        self.entries = tuple(_DeferredOwner(owner, owner.generation_signature()) for owner in owners)
        if (type(frozen_owners) is not tuple or len(set(frozen_owners)) != len(frozen_owners)
                or any(owner not in owners for owner in frozen_owners)):
            raise ValueError("Ultra frozen selection requires distinct actual same-wave owners")
        if frozen_owners: _FROZEN_OWNERS[self] = frozenset(frozen_owners)
        self.phase, self.failed = "preparing", False
        self.committed = False
        self.gradient_scale = 1.
        self.thread_id = threading.get_ident()
        self.transaction = UltraLearningTransaction(owners)
        self.installed = []

    def _check(self, entry):
        if threading.get_ident() != self.thread_id:
            raise RuntimeError("Ultra deferred learning must run on its owning thread")
        if entry.owner.generation_signature() != entry.signature:
            raise RuntimeError("Ultra packed authority or controls changed during deferred learning")

    def _collect_stream(self, target, tiles):
        if isinstance(target, UltraPagedGradientGrid):
            target.add_tiles(tiles)
            return
        for row, column, gradient in tiles:
            if (type(row) is not int or type(column) is not int or row < 0 or column < 0 or
                    not isinstance(gradient, torch.Tensor) or gradient.layout != torch.strided or gradient.ndim != 2 or
                    gradient.dtype not in {torch.float16, torch.bfloat16, torch.float32, torch.float64} or
                    min(gradient.shape) < 1 or row + gradient.shape[0] > target.shape[0] or
                    column + gradient.shape[1] > target.shape[1]):
                raise ValueError("Ultra deferred gradient tile has invalid geometry")
            if gradient.numel() > _ROW_TILE * _COLUMN_TILE:
                raise ValueError("Ultra deferred derivative tile exceeds its bounded transfer")
            values = gradient.detach().to(device="cpu", dtype=torch.float64)
            if not bool(torch.isfinite(values).all().item()):
                raise ValueError("Ultra deferred gradient is nonfinite")
            target[row:row + gradient.shape[0], column:column + gradient.shape[1]].add_(values)
        if not bool(torch.isfinite(target).all().item()):
            raise ValueError("Ultra combined derivative overflows")

    def collect(self, entry, snapshot, tiles, *, bias_tiles=None):
        try:
            self._check(entry)
            if entry.owner in _FROZEN_OWNERS.get(self, ()):
                raise RuntimeError("Ultra frozen slow-memory owner cannot submit ordinary derivatives")
            if self.phase != "collecting":
                raise RuntimeError("cannot recursively learn during Ultra deferred admission or publication")
            if (not isinstance(snapshot, UltraProjectionSnapshot) or snapshot.closed or
                    snapshot.owner_id != entry.owner.owner_id or snapshot.epoch != entry.owner._epoch or
                    snapshot.revision != entry.owner.revision or snapshot.authority_matrix is not entry.owner.matrix or
                    snapshot.authority_bias is not entry.owner.bias_matrix or snapshot.scale != entry.owner.scale or
                    snapshot.learning_rate != entry.owner.learning_rate):
                raise ValueError("Ultra deferred gradient has a stale or foreign projection snapshot")
            if snapshot.learning_committed:
                return 0
            self.phase = "collecting-tile"
            paged = isinstance(entry.staging_weight, UltraPagedGradientGrid)
            entry.staging_weight.clear() if paged else entry.staging_weight.zero_()
            if entry.staging_bias is not None:
                entry.staging_bias.clear() if paged else entry.staging_bias.zero_()
            self._collect_stream(entry.staging_weight, tiles)
            if bias_tiles is not None:
                if entry.staging_bias is None:
                    raise ValueError("Ultra deferred bias credit has no companion")
                self._collect_stream(entry.staging_bias, bias_tiles)
            self._check(entry)
            # Check the sums before publishing even one component of this call.
            # Reuse the staging arrays so failed generators never partially
            # contribute, even if the outer caller catches their exception.
            entry.staging_weight.add_grid(entry.weight) if paged else entry.staging_weight.add_(entry.weight)
            if entry.staging_bias is not None:
                entry.staging_bias.add_grid(entry.bias) if paged else entry.staging_bias.add_(entry.bias)
            if not paged and (not bool(torch.isfinite(entry.staging_weight).all().item()) or
                    (entry.staging_bias is not None and not bool(torch.isfinite(entry.staging_bias).all().item()))):
                raise ValueError("Ultra combined derivative overflows")
            entry.weight, entry.staging_weight = entry.staging_weight, entry.weight
            entry.bias, entry.staging_bias = entry.staging_bias, entry.bias
            entry.calls += 1
            entry.bias_used |= bias_tiles is not None
            object.__setattr__(snapshot, "learning_committed", True)
            return 0
        except BaseException:
            self.failed = True
            raise
        finally:
            if self.phase == "collecting-tile":
                self.phase = "collecting"

    def begin(self):
        try:
            # Install before any external admission callback. Reentrant learning
            # is rejected, not silently credited outside the deferred boundary.
            for entry in self.entries:
                owner = entry.owner
                owner.__dict__[_ACTIVE_STEP] = self
                owner.__dict__[_GRADIENT_CONSUMER] = lambda snapshot, tiles, *, bias_tiles=None, entry=entry: self.collect(
                    entry, snapshot, tiles, bias_tiles=bias_tiles)
                self.installed.append(entry)
            self.transaction.begin()
            with self.transaction._phase_all("native-deferred-admission") as capabilities:
                for entry in self.entries:
                    self._check(entry)
                    owner = entry.owner
                    if owner in _FROZEN_OWNERS.get(self, ()):
                        # The unchanged contact's forward still owns its real
                        # input-adjoint snapshot. No ordinary slow derivative
                        # can be submitted, so do not allocate full gradient
                        # grids/arrays for that frozen memory capacity.
                        continue
                    elements = owner.matrix.rows * owner.matrix.columns + (0 if owner.bias_matrix is None else owner.bias_matrix.columns)
                    paged = owner.activity_state_format == "paged-integer-v3"
                    entry.lease = owner.resources.acquire(8192 + (0 if paged else elements * 24) + _ROW_TILE * _COLUMN_TILE * 16,
                                                         "Ultra native deferred loss-gradient buffers")
                    self._check(entry)
                    if paged:
                        pool = owner.paged_state_pool
                        entry.weight = UltraPagedGradientGrid(pool, *owner.matrix.shape)
                        entry.staging_weight = UltraPagedGradientGrid(pool, *owner.matrix.shape)
                        if owner.bias_matrix is not None:
                            entry.bias = UltraPagedGradientGrid(pool, *owner.bias_matrix.shape)
                            entry.staging_bias = UltraPagedGradientGrid(pool, *owner.bias_matrix.shape)
                    else:
                        entry.weight = torch.zeros(owner.matrix.shape, dtype=torch.float64, device="cpu")
                        entry.staging_weight = torch.zeros_like(entry.weight)
                        if owner.bias_matrix is not None:
                            entry.bias = torch.zeros(owner.bias_matrix.shape, dtype=torch.float64, device="cpu")
                            entry.staging_bias = torch.zeros_like(entry.bias)
                    entry.snapshot = owner._capture_projection_in_phase(capability=capabilities[owner])
                    self._check(entry)
            if self.failed:
                raise RuntimeError("Ultra deferred admission was reentered")
            self.phase = "collecting"
            return self
        except BaseException:
            self.discard()
            raise

    def _uninstall(self):
        for entry in reversed(self.installed):
            entry.owner.__dict__.pop(_GRADIENT_CONSUMER, None)
            entry.owner.__dict__.pop(_ACTIVE_STEP, None)
        self.installed.clear()

    def _release(self):
        failure = None
        for entry in reversed(self.entries):
            payload = (entry.weight, entry.staging_weight, entry.bias, entry.staging_bias)
            entry.weight = entry.staging_weight = entry.bias = entry.staging_bias = None
            if entry.snapshot is not None:
                snapshot, entry.snapshot = entry.snapshot, None
                try:
                    snapshot.close()
                except BaseException as error:
                    failure = failure or error
            if entry.lease is not None:
                lease, entry.lease = entry.lease, None
                grids = tuple({id(value): value for value in payload if isinstance(value, UltraPagedGradientGrid)}.values())
                if grids:
                    lease = _PackedOwnerResources(lease, grids)
                try:
                    entry.owner._release_lease(lease, payload, committed=False)
                except BaseException as error:
                    failure = failure or error
        if failure is not None:
            failure.retirement_owners = self.transaction.owners
            raise failure

    def commit(self):
        if self.failed:
            raise RuntimeError("Ultra deferred learning encountered a failed derivative call")
        self.phase = "publishing"
        for entry in self.entries:
            self._check(entry)
            if entry.calls and entry.owner in _FROZEN_OWNERS.get(self, ()):
                raise RuntimeError("Ultra frozen slow-memory owner cannot publish ordinary updates")
        with self.transaction._phase_all("native-deferred-publication") as capabilities:
            for entry in self.entries:
                if entry.calls:
                    # A private local capability is passed explicitly, never
                    # inherited by resource callbacks from ambient state.
                    consumer = entry.owner.__dict__.pop(_GRADIENT_CONSUMER)
                    try:
                        entry.owner._learn_tiles_in_phase(entry.snapshot, _gradient_tiles(entry.weight, self.gradient_scale),
                            bias_tiles=_gradient_tiles(entry.bias, self.gradient_scale) if entry.bias_used else None,
                            capability=capabilities[entry.owner])
                    finally:
                        entry.owner.__dict__[_GRADIENT_CONSUMER] = consumer
        if self.failed:
            raise RuntimeError("Ultra deferred publication was reentered")
        self._release()
        if self.failed:
            raise RuntimeError("Ultra deferred retirement was reentered")
        try:
            self.transaction.commit()
        except UltraTemporalCleanupError as error:
            # The transaction publishes its outcome before releasing rollback
            # charges. Its committed cleanup error is not a rollback request.
            if not self.transaction.active and error.committed:
                self.committed = True
            raise
        self.committed = True
        self._uninstall()
        self.phase = "finished"

    def finish_without_update(self):
        """Retire a successful derivative capture without a restore/publication.

        ``discard`` deliberately invalidates old activation epochs while
        restoring a failed transaction. A successful read-only capture never
        wrote canonical state, so restoring it would unnecessarily change the
        exact source identity used by subsequent same-state comparisons.
        """
        if self.phase != "collecting" or self.failed:
            raise RuntimeError("Ultra no-update finish requires a successful collecting step")
        for entry in self.entries:
            self._check(entry)
        self.phase = "retiring-without-update"
        self._release()
        if self.failed:
            raise RuntimeError("Ultra no-update retirement was reentered")
        for entry in self.entries:
            self._check(entry)
        try:
            # Commit here retires ONLY the untouched rollback pins. No
            # _learn_tiles_in_phase call or learned publication occurs.
            self.transaction.commit()
        except UltraTemporalCleanupError as error:
            if not self.transaction.active and error.committed:
                self._uninstall()
                self.phase = "finished"
            raise
        self._uninstall()
        self.phase = "finished"

    def discard(self):
        self.phase = "discarding"
        try:
            if self.transaction.active:
                self.transaction.discard()
        finally:
            try:
                self._release()
            finally:
                self._uninstall()
                self.phase = "finished"


@contextmanager
def ultra_packed_online_step(roots, *, max_scratch_synapses: int = 1048576) -> Iterator[None]:
    """Freeze all selected packed owners and publish one exact combined update."""
    roots = tuple(roots)
    if any(not isinstance(root, nn.Module) for root in roots):
        raise TypeError("packed learning requires actual module roots")
    if any(hasattr(module, "_ultra_native_cortical_registry") or getattr(module, "_ultra_cortical_authority", False)
           for root in roots for module in root.modules()):
        from .ultra_native_cortical_learning import UltraNativeLearningStep
        with UltraNativeLearningStep(roots, max_scratch_synapses=max_scratch_synapses) as step:
            yield step
        return
    step = _DeferredStep(_owners(roots), max_scratch_synapses)
    step.begin()
    try:
        yield step
        step.commit()
    except BaseException as error:
        step.discard()
        if isinstance(error, UltraTemporalCleanupError) and not step.committed:
            # Component graph/lease cleanup may have committed while the
            # enclosing all-owner learning transaction was subsequently undone.
            error.committed = False
            error.operation = "native-deferred-learning"
        raise


def ultra_workspace_summary_backward(ctx, summary_gradient):
    """Actual native chunk replay, with one exact all-owner update boundary."""
    from .model import _release_mps_workspace_cache

    inputs, saved_mask, *parameters = ctx.saved_tensors
    if len(parameters) != ctx.parameter_count:
        raise RuntimeError("workspace summary parameter count changed")
    workspace = ctx.workspace
    owners = ultra_native_owners(workspace)
    if not owners:
        raise ValueError("Ultra workspace needs its complete canonical owner registry")
    attention_mask = saved_mask if ctx.has_attention_mask else None
    input_needed = bool(ctx.needs_input_grad[0])
    parameter_needed = tuple(bool(value) for value in ctx.needs_input_grad[3:])
    input_gradient, parameter_gradients = None, [None for _ in parameters]
    scaled = summary_gradient / float(workspace.slots)
    chunk_slots = max(1, int(workspace.query_chunk_slots))
    # No fixed-size approximate fallback: quota denial is a real pause/error.
    synapses = ultra_learning_synapses((workspace,))
    workspace.last_chunk_backward_mode = "exact-ultra-packed-transaction"
    with ultra_packed_online_step((workspace,), max_scratch_synapses=synapses):
        for start in range(0, workspace.slots, chunk_slots):
            replay_inputs = inputs.detach().requires_grad_(input_needed)
            targets, locations = [], []
            if input_needed:
                targets.append(replay_inputs)
                locations.append(("input", -1))
            for index, (parameter, needed) in enumerate(zip(parameters, parameter_needed)):
                if needed:
                    targets.append(parameter)
                    locations.append(("parameter", index))
            # Include the real latent owner (and other canonical triggers), not
            # a fake packed_forward_weight Tensor or a dense table derivative.
            for owner in owners:
                if owner.training and owner.learning_rate > 0:
                    targets.append(owner._autograd_trigger)
                    locations.append(("packed-owner", -1))
            if not targets:
                continue
            with torch.enable_grad():
                contribution = workspace._summary_chunk(replay_inputs, attention_mask, start,
                    min(workspace.slots, start + chunk_slots))
                gradients = torch.autograd.grad(contribution, targets, grad_outputs=scaled,
                    allow_unused=True, create_graph=False)
            for (kind, index), gradient in zip(locations, gradients):
                if gradient is None or kind == "packed-owner":
                    continue
                gradient = gradient.detach()
                if kind == "input":
                    if input_gradient is None:
                        input_gradient = gradient.clone()
                    else:
                        input_gradient.add_(gradient)
                elif parameter_gradients[index] is None:
                    parameter_gradients[index] = gradient.clone()
                else:
                    parameter_gradients[index].add_(gradient)
            del contribution, gradients, replay_inputs, targets, locations
            _release_mps_workspace_cache(inputs.device)
    return (input_gradient, None, None, *parameter_gradients)


__all__ = ["ultra_learning_synapses", "ultra_packed_online_step", "ultra_workspace_summary_backward"]
