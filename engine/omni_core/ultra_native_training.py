"""Actual existing-brain logical learner scope, not a replacement trainer.

The streaming trainer calls this inside its existing retry attempt. All six
native modules participate, including the router's independent STDP/LIF state;
there is one real packed_online_step and one complete mixed rollback boundary.
Ordinary tiers never import this module. Random draws use the held native
domain's private CPU generator, not process-global reseeding/restoration.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import math
from pathlib import Path
import threading
import weakref

import torch

from .offload import ResourcePolicy
from .ultra_torch_cortex import _Reservation


_REQUEST = ContextVar("omni_ultra_native_logical_batch_request", default=None)
_EXPERIENCE = ContextVar("omni_ultra_native_experience_options", default=None)
_ACTIVE_RANDOM = ContextVar("omni_ultra_active_native_learning_randomness", default=None)
_ELEMENT = {torch.float16: 2, torch.bfloat16: 2, torch.float32: 4, torch.float64: 8}


class UltraNativeTrainingCleanupError(RuntimeError):
    """The exact logical update happened; only retained cleanup remains."""
    def __init__(self, metrics, retirement_owner, *, cause):
        self.native_training_committed = True
        self.native_training_metrics = dict(metrics)
        self.native_training_result = self.native_training_metrics
        self.native_training_cleanup_required = True
        self.committed, self.retirement_owner, self.cleanup_cause = True, retirement_owner, cause
        super().__init__("native logical training committed; retained resource cleanup requires explicit retry")

    def retry_cleanup(self):
        return self.retirement_owner.retry_cleanup()


class UltraNativeExperiencePartialCommitError(RuntimeError):
    """An enclosing source snapshot must recover before this source is retried."""
    def __init__(self, error, metrics):
        self.cleanup_error = error
        self.partial_metrics = metrics
        self.remaining_source_not_trained = True
        self.source_records_skipped = False
        super().__init__("native experience stopped after an accepted window; enclosing source recovery is required before retry")


class _BatchRequest:
    def __init__(self, brain, roots):
        self.brain, self.roots, self.claimed = brain, roots, False

    def claim(self, roots):
        if self.claimed or tuple(map(id, roots)) != tuple(map(id, self.roots)):
            raise RuntimeError("native training options belong to one exact nonrecursive all-model attempt")
        self.claimed = True
        policy = self.brain.resource_policy
        if not isinstance(policy, ResourcePolicy) or policy.hardware_tier != "ultra-workstation":
            raise ValueError("native training requires its actual existing per-brain RCC authority")
        best_pick = self.brain.config.best_work_enabled
        if type(best_pick) is not bool: raise ValueError("native Best Pick learning needs its real boolean configuration")
        original = weakref.ref(self)
        def best_pick_policy():
            request = original()
            if (type(request) is not _BatchRequest or _REQUEST.get() is not request or not request.claimed
                    or request.brain.config.best_work_enabled is not best_pick):
                raise RuntimeError("native Best Pick learning lost its original live batch/configuration")
            return best_pick
        experience = _EXPERIENCE.get() or {"learning_rate_scale": 1., "commit_stability": True}
        frozen_modules = ()
        if self.brain.decoder.__dict__.get("_nap_memory_present") is True:
            from .nap_state import ordinary_frozen_nap_modules
            frozen_modules = ordinary_frozen_nap_modules(self.brain.decoder)
        return {"reserve": lambda size: policy.reserve_ram(size, "Ultra complete native logical learning rollback"),
            "disk_directory": Path(self.brain._live_paging_cache_directory) / "ultra-native-logical-learning",
            "disk_reserve": policy.reserve_spill,
            "_native_training_mode": True,
            "_native_frozen_modules": frozen_modules,
            "_best_pick_policy": best_pick_policy,
            "_learning_rate_scale": experience["learning_rate_scale"],
            "_commit_stability": experience["commit_stability"]}


def claim_native_batch_options(roots):
    request = _REQUEST.get()
    return {} if request is None else request.claim(roots)


class _NativeRandomScope:
    """The exact same per-brain RNG covered by the pre-admitted neural journal."""
    def __init__(self, step):
        self.step, self.thread, self._drawing = step, threading.get_ident(), False
        domains = step.execution_domains
        scope = getattr(step, "composite_domain", None)
        if scope is not None:
            from .ultra_connected_ownership import UltraCompositeDomain
            if (type(scope) is not UltraCompositeDomain or tuple(domains) != scope.domains or
                    {id(domain) for domain in domains} != set(step.execution_receipts)):
                raise ValueError("native connected randomness needs its exact complete held domain closure")
            self.domain = scope
        elif len(domains) == 1:
            self.domain = domains[0]
        else:
            raise ValueError("native learning cannot choose a random owner for unrelated domains")
        if type(self.domain.generator) is not torch.Generator or self.domain.generator.device.type != "cpu":
            raise ValueError("native training lost its actual owned CPU generator")

    def check(self):
        if (self._drawing or self.thread != threading.get_ident() or not self.step.active or
                self.step.phase != "collecting" or self.step.inner.phase != "collecting"):
            raise RuntimeError("cannot recursively draw native learner randomness during admission/publication")
        if (any(owner._mutation_phase is not None for owner in self.step.owners) or
                any(region.control_owner._mutation_phase is not None or region.control_owner._readers
                    for region in self.step.regions)):
            raise RuntimeError("resource callbacks cannot inherit native neuron/weight RNG authority")

    @staticmethod
    def transfer(value, device):
        return value.to(device=device, non_blocking=False)

    @contextmanager
    def reserve_conversion(self, size):
        self.check()
        self._drawing = True
        controls = self.step.regions[0].control_owner
        reservation = None
        try:
            lease = controls.resources.acquire(size, "Ultra native learner dtype conversion")
            reservation = _Reservation(controls, lease, size)
            yield None
        except BaseException:
            self.step.random_failed = True
            raise
        finally:
            self._drawing = False
            if reservation is not None:
                reservation.close()

    def draw(self, shape, *, dtype, device, normal=False, generator=None):
        self.check()
        if (generator is not None and generator is not self.domain.generator or dtype not in _ELEMENT or
                type(shape) not in (tuple, list, torch.Size) or any(type(value) is not int or value < 0 for value in shape)):
            raise ValueError("native learner randomness requires its exact owned generator and finite tensor layout")
        self._drawing = True
        controls = self.step.regions[0].control_owner
        size = 8192 + math.prod(shape) * _ELEMENT[dtype]
        reservation = None
        try:
            lease = controls.resources.acquire(size, "Ultra per-brain native learner random activity")
            reservation = _Reservation(controls, lease, size)
            method = torch.randn if normal else torch.rand
            value = method(shape, dtype=dtype, device="cpu", generator=self.domain.generator)
            result = self.transfer(value, torch.device(device))
            # Original draw storage remains charged until its actual Tensor
            # lifetime ends; no list retains all physical microbatch noise.
            value._ultra_native_rng_reservation = reservation
            if result is not value:
                result._ultra_native_rng_source = value
            return result
        except BaseException:
            self.step.random_failed = True
            if reservation is not None:
                reservation.close()
            raise
        finally:
            self._drawing = False

    def integers(self, low, high, shape, *, device):
        self.check()
        if (type(low) is not int or type(high) is not int or not -(1 << 63) <= low < high <= (1 << 63) - 1 or
                type(shape) not in (tuple, list, torch.Size) or any(type(value) is not int or value < 0 for value in shape)):
            raise ValueError("native integer draws need exact int64 bounds and a finite tensor layout")
        self._drawing = True
        controls, reservation = self.step.regions[0].control_owner, None
        size = 8192 + math.prod(shape) * 8
        try:
            lease = controls.resources.acquire(size, "Ultra per-brain native integer random activity")
            reservation = _Reservation(controls, lease, size)
            value = torch.randint(low, high, shape, dtype=torch.int64, device="cpu", generator=self.domain.generator)
            result = self.transfer(value, torch.device(device))
            value._ultra_native_rng_reservation = reservation
            if result is not value: result._ultra_native_rng_source = value
            return result
        except BaseException:
            self.step.random_failed = True
            if reservation is not None: reservation.close()
            raise
        finally: self._drawing = False

    @contextmanager
    def activate(self):
        from .training_randomness import _RANDOM
        # A genuinely qualified external trial already has an explicit private
        # randomness owner. Never reset or silently replace that scope.
        native_token = _ACTIVE_RANDOM.set(self)
        token = None if _RANDOM.get() is not None else _RANDOM.set(self)
        try: yield self
        finally:
            if token is not None: _RANDOM.reset(token)
            _ACTIVE_RANDOM.reset(native_token)


def native_training_random_scope():
    """Strict native modality/learner accessor; never an unscoped RNG fallback."""
    scope = _ACTIVE_RANDOM.get()
    if type(scope) is not _NativeRandomScope:
        raise RuntimeError("native training randomness requires its actual complete all-model learning scope")
    scope.check()
    return scope


def detach_ambient_snapshot(snapshot):
    """Transfer an exact snapshot to a narrower explicit owner, not both."""
    from .optimizers import _BATCH_SNAPSHOTS
    values = _BATCH_SNAPSHOTS.get()
    if values is not None:
        values[:] = [value for value in values if value is not snapshot]


def committed_training_cleanup(brain, error, snapshot, *, measurements, records, physical,
                               sequence_tokens, canonicalization_max_delta):
    """Carry the exact accepted batch result through a cleanup-only failure.

    The source-job caller can finalize its already accepted logical wave and
    retry resource retirement; it must not train those records a second time.
    This is not a durable source receipt by itself: the host records that phase.
    """
    keys = ("loss", "language_loss", "idea_loss", "workspace_loss", "stability_loss")
    denominator = float(max(1, sum(count for _item, count in measurements)))
    result = {key: sum(float(item[key]) * count for item, count in measurements) / denominator for key in keys}
    result.update(records=float(records), optimizer_steps=1., physical_batch_records=float(physical),
        training_sequence_tokens=float(sequence_tokens), canonicalization_max_delta=canonicalization_max_delta)
    brain._optimizer.zero_grad(set_to_none=True)
    brain.counters["training_steps"] += 1
    detach_ambient_snapshot(snapshot)
    selected = error
    try:
        snapshot.close()
    except BaseException as cleanup:
        from .ultra_native_cortical_learning import _NeuralSnapshotRetirement
        controls = brain.decoder._ultra_cortical_region.control_owner
        with controls._lock: controls._queue(_NeuralSnapshotRetirement(snapshot), snapshot)
        selected = cleanup
    host = getattr(brain, "_ultra_native_host", None)
    if host is None or not callable(getattr(host, "retry_cleanup", None)):
        raise RuntimeError("accepted native batch lost its exact host retirement owner") from selected
    raise UltraNativeTrainingCleanupError(result, host, cause=selected) from selected


def optimize_experience(brain, text, vsa_vector, steps, *, learning_rate=None,
                        commit_stability=True, window_source=None):
    """Existing per-window/per-pass causal objective through the actual learner.

    No prompt/source bytes are substituted or sampled away. Every original
    window is still a separate logical update in its original order. A cleanup
    error can count as complete only when that was truly the final window of
    the final requested pass; otherwise the source-level snapshot must recover.
    """
    from .brain import AdaptiveBrain
    from .training_randomness import training_execution, training_private, training_execution_device
    if type(commit_stability) is not bool or window_source is not None and not callable(window_source):
        raise ValueError("native experience needs explicit stability and source-window policies")
    scale = 1.
    if learning_rate is not None:
        if type(learning_rate) not in (int, float) or not math.isfinite(learning_rate):
            raise ValueError("native experience learning rate must be finite")
        base = max(1e-6, min(.02, float(brain.config.learning_rate)))
        scale = max(1e-6, min(.02, float(learning_rate))) / base
    token = _EXPERIENCE.set({"learning_rate_scale": scale, "commit_stability": False})
    keys = ("loss", "language_loss", "idea_loss", "workspace_loss", "stability_loss")
    measured = []
    passes = max(1, int(steps))
    try:
        for ordinal in range(passes):
            windows = iter(window_source() if window_source is not None else brain.tokenizer.window_tensors(text,
                brain.device, max_length=min(brain.config.max_seq_len, brain._runtime_training_max_seq_len),
                add_bos=True, add_eos=True))
            for ids in windows:
                AdaptiveBrain._check_neural_learning_boundary(brain, "experience-learning")
                if (not isinstance(ids, torch.Tensor) or ids.ndim != 2 or ids.shape[0] != 1 or
                        ids.dtype != torch.long):
                    raise ValueError("native experience source windows require exact single-source token rows")
                if ids.shape[1] < 2: continue
                batches = lambda ids=ids: iter((([ids[0]], [vsa_vector]),))
                try:
                    with training_execution(training_execution_device(brain.device), private=training_private(), batches=batches):
                        metrics = brain._optimize_streaming_experience_batch(((text, vsa_vector),), schedule_locked=True)
                except UltraNativeTrainingCleanupError as error:
                    measured.append(dict(error.native_training_metrics))
                    sentinel = object()
                    # Reading one bounded next window is not training or
                    # acknowledgment. Do not claim the rest of a long source
                    # was learned merely because this prefix committed.
                    more = next(windows, sentinel)
                    if more is not sentinel or ordinal + 1 < passes:
                        raise UltraNativeExperiencePartialCommitError(error, tuple(measured)) from error
                    aggregate = {key: sum(item[key] for item in measured) / len(measured) for key in keys}
                    error.native_training_metrics = {**error.native_training_metrics, **aggregate,
                        "optimizer_steps": float(len(measured)), "records": float(len(measured))}
                    error.native_training_result = error.native_training_metrics
                    raise
                measured.append(metrics)
                if learning_rate is None:
                    brain._maintain_neural_state_resources()
        if commit_stability and measured:
            brain._commit_slow_anchors(rate=.08, parameters=brain._streaming_experience_parameters())
        return {key: (sum(item[key] for item in measured) / len(measured) if measured else 0.) for key in keys}
    finally:
        _EXPERIENCE.reset(token)


@contextmanager
def native_training_batch(brain):
    """Lexical scope used by the actual streaming retry loop, including all6."""
    if getattr(brain.config, "hardware_tier", None) != "ultra-workstation":
        raise ValueError("native Ultra logical learning cannot replace another tier")
    if _REQUEST.get() is not None:
        raise RuntimeError("native logical training attempts cannot overlap recursively")
    roots = tuple(brain._trainable_modules())
    if len(roots) != 6 or len({id(root) for root in roots}) != 6:
        raise ValueError("native logical learning requires all six distinct existing brain modules")
    from .ultra_native_learning import ultra_learning_synapses
    from .model import packed_online_step
    from .ultra_native_cortical_learning import UltraNativeLearningStep
    allowance = ultra_learning_synapses(roots)
    token = _REQUEST.set(_BatchRequest(brain, roots))
    try:
        with packed_online_step(roots, max_scratch_synapses=allowance) as step:
            if type(step) is not UltraNativeLearningStep or step.neural_snapshot is None:
                raise RuntimeError("native trainer did not acquire its complete mixed all-model learning transaction")
            with _NativeRandomScope(step).activate():
                yield step
    finally:
        _REQUEST.reset(token)


__all__ = ["native_training_batch", "claim_native_batch_options", "native_training_random_scope",
    "committed_training_cleanup", "UltraNativeTrainingCleanupError", "optimize_experience",
    "UltraNativeExperiencePartialCommitError"]
