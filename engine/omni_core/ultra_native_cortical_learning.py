"""Joined native projection/cortical-control learning, never a second optimizer.

One global frozen projection derivative collector covers the complete supplied
native module closure. Every cortical control candidate is prepared before
publication, and an independent outer projection rollback survives the inner
collector's commit until the complete learned closure is published. Existing
projection-only native learning is not changed by this module.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
import math
import threading

import torch
from torch import nn

from .ultra_torch_cortex import (UltraTorchCorticalRegion, UltraCorticalControlOwner,
    CorticalLearningWave, CONTROL_NAMES, CORTICAL_REGISTRY)
from .ultra_torch_ops import UltraLearningTransaction
from .ultra_paged_gradients import UltraPagedGradientGrid
from .ultra_temporal import UltraTemporalCleanupError


def has_cortical_authority(roots):
    return any(hasattr(module, CORTICAL_REGISTRY) or getattr(module, "_ultra_cortical_authority", False)
        for root in roots for module in root.modules())


def current_cortical_learning(region):
    """Exact joined participant for the real native model training callsite."""
    wave = region._active_wave
    coordinator = None if wave is None else wave._joined_coordinator
    if (type(wave) is not CorticalLearningWave or type(coordinator) is not UltraNativeLearningStep or
            coordinator.phase != "collecting" or not coordinator.active):
        raise RuntimeError("native cortical training requires the complete global packed learning step")
    return coordinator.learning_for(region)


def _regions(roots):
    modules = {id(module): module for root in roots for module in root.modules()}
    regions, actual, declared = {}, {}, {}
    for module in modules.values():
        if isinstance(module, UltraTorchCorticalRegion):
            if type(module) is not UltraTorchCorticalRegion:
                raise ValueError("native cortical learning requires exact supported region owners")
            regions[id(module)] = module
        if isinstance(module, UltraCorticalControlOwner) or getattr(module, "_ultra_cortical_authority", False):
            if type(module) is not UltraCorticalControlOwner:
                raise ValueError("native cortical learned marker has an unsupported authority type")
            actual[id(module)] = module
        if hasattr(module, CORTICAL_REGISTRY):
            values = module.__dict__.get(CORTICAL_REGISTRY)
            if (type(values) is not tuple or not values or any(type(owner) is not UltraCorticalControlOwner for owner in values)
                    or len({id(owner) for owner in values}) != len(values)):
                raise ValueError("native cortical learned registry is malformed")
            descendants = {id(child) for child in module.modules() if type(child) is UltraCorticalControlOwner}
            if {id(owner) for owner in values} != descendants:
                raise ValueError("native cortical registry does not close its actual learned subtree")
            declared.update((id(owner), owner) for owner in values)
        # Plain memory has its own observed-source transaction and cannot be
        # silently included in a module-only derivative participant. Native
        # recurrence/LIF is validated and pre-staged by the exact neural journal
        # BEFORE any learning consumer is installed below.
        if hasattr(module, "_ultra_native_substrate_registry"):
            raise ValueError("plain substrate learning requires its explicit source/memory transaction")
    if not regions or set(actual) != set(declared) or {id(region.control_owner) for region in regions.values()} != set(actual):
        raise ValueError("native joint learning lacks its exact cortical learned lifetime")
    from .ultra_connected_ownership import scope_for_roots, stable_identity
    scope = scope_for_roots(roots)
    if len({stable_identity(scope, owner) for owner in actual.values()}) != len(actual):
        raise ValueError("native cortical controls need distinct stable identities")
    return tuple(sorted(regions.values(), key=lambda region: region.control_owner.owner_id))


class _ControlParticipant:
    """An explicit all-model coordinator capability, not a nested packed step."""
    def __init__(self, region, coordinator):
        self.region, self.wave = region, CorticalLearningWave(region)
        self.wave._joined_coordinator = coordinator
        self._installed = False

    def install(self, *, capability):
        control, region, wave = self.region.control_owner, self.region, self.wave
        control._require_capability(capability)
        if region._active_wave is not None or control._active_wave is not None or control._readers:
            raise RuntimeError("cortical region already belongs to another learning wave")
        if control._epoch >= (1 << 63) - 1:
            raise OverflowError("cortical control rollback epoch is exhausted")
        region._active_wave = control._active_wave = wave
        wave._control_signature = control.signature()
        self._installed = True

    def admit(self, *, capability):
        control, region, wave = self.region.control_owner, self.region, self.wave
        control._require_capability(capability)
        wave.candidate_lease = region.resources.acquire(control.required_bytes(control.width) + 4096,
            "Ultra joint pre-admitted cortical control candidate")
        paged = region.projection_owners[0].activity_state_format == "paged-integer-v3"
        wave.gradient_bytes = 8192 + (0 if paged else 6 * len(CONTROL_NAMES) * region.width * 8)
        wave.gradient_lease = region.resources.acquire(wave.gradient_bytes, "Ultra joint transient cortical derivatives")
        wave.gradients = (UltraPagedGradientGrid(region.projection_owners[0].paged_state_pool,
            6 * len(CONTROL_NAMES), region.width) if paged else
            torch.zeros((6 * len(CONTROL_NAMES), region.width), dtype=torch.float64))
        wave.active, wave.phase = True, "collecting"

    def prepare(self, *, capability):
        control, wave = self.region.control_owner, self.wave
        control._require_capability(capability)
        wave.check()
        if control._readers or any(entry[0]._phase is not None for entry in wave.cursors.values()):
            raise RuntimeError("joint learning cannot publish during an active cortical trajectory")
        wave.phase = "preparing-publication"
        wave._candidate = wave._prepare_controls()
        wave._release_gradients(committed=False)
        # retire() enqueues under the active capability; perform the actual
        # callback here, before ANY projection/control candidate is published.
        control._cleanup(committed=False)
        wave.phase = "prepared"

    def publish(self, *, capability):
        control, wave = self.region.control_owner, self.wave
        control._require_capability(capability)
        if wave.phase != "prepared" or control.signature() != wave._control_signature:
            raise RuntimeError("prepared cortical learned candidate is stale")
        wave.phase = "publishing"
        if wave._candidate is not None:
            wave._old_controls = (control.codes, control.remainders, control._resident_lease,
                control.revision, control._epoch)
            control.codes, control.remainders = wave._candidate
            control._resident_lease, wave.candidate_lease = wave.candidate_lease, None
            control.revision += 1
            wave._published = True

    def rollback(self, *, capability):
        control, wave = self.region.control_owner, self.wave
        control._require_capability(capability)
        wave.phase = "discarding"
        if wave._published:
            replacement = control._resident_lease
            control.codes, control.remainders, control._resident_lease, control.revision, epoch = wave._old_controls
            control._epoch = epoch + 1
            wave.candidate_lease, wave._published = replacement, False
        wave._rollback_cursor_schedules()
        for entry in wave.cursors.values():
            cursor, states, spikes, counts, steps, next_index, receipt, tapes, revision, epoch = entry
            with cursor._lock:
                cursor.states, cursor.spikes, cursor.counts, cursor.steps = states, spikes, counts, steps
                cursor.next_index, cursor._receipt, cursor._tapes = next_index, receipt, list(tapes)
                cursor._revision, cursor._epoch = revision, epoch + 1

    def retire(self, *, committed):
        if not self._installed:
            return
        wave, failures = self.wave, []
        try:
            if committed:
                wave.committed = True
                for entry in wave.cursors.values():
                    entry[0]._detach()
            try:
                wave._release_gradients(committed=committed)
            except BaseException as error:
                failures.append(error)
            try:
                wave._retire_final(committed=committed)
            except BaseException as error:
                failures.append(error)
        finally:
            wave._uninstall()
            self._installed = False
        if failures:
            raise failures[0]


class _NeuralSnapshotRetirement:
    def __init__(self, snapshot): self.snapshot = snapshot
    def release(self):
        if self.snapshot is not None:
            self.snapshot.close()
            self.snapshot = None


class UltraNativeLearningStep:
    """A single actual native projection + cortical-control update boundary."""
    def __init__(self, roots, *, max_scratch_synapses=1048576):
        from .ultra_native_learning import _owners, _DeferredStep
        self.roots = tuple(roots)
        if any(not isinstance(root, nn.Module) for root in self.roots):
            raise TypeError("joint Ultra learning requires actual native module roots")
        self.owners = _owners(self.roots)
        self.regions = _regions(self.roots)
        from .ultra_connected_ownership import scope_for_roots, stable_identity
        self.composite_domain = scope_for_roots(self.roots)
        if len({stable_identity(self.composite_domain, owner) for owner in self.owners} |
                {stable_identity(self.composite_domain, region.control_owner) for region in self.regions}) != len(self.owners) + len(self.regions):
            raise ValueError("joint learned authorities need distinct stable identities")
        self.participants = tuple(_ControlParticipant(region, self) for region in self.regions)
        self.outer = UltraLearningTransaction(self.owners)
        self.thread, self.phase, self.active, self.committed = threading.get_ident(), "new", False, False
        self._operation = None
        self.execution_domains, self.execution_receipts = (), {}
        self.neural_snapshot = None
        self.random_failed = False
        from .ultra_native_training import claim_native_batch_options
        self._neural_options = claim_native_batch_options(self.roots)
        self._best_pick_policy = self._neural_options.pop("_best_pick_policy", None)
        if self._best_pick_policy is not None and not callable(self._best_pick_policy):
            raise ValueError("native Best Pick policy must come from its actual logical batch")
        self.learning_rate_scale = self._neural_options.pop("_learning_rate_scale", 1.)
        self.commit_stability = self._neural_options.pop("_commit_stability", True)
        self._training_mode_requested = self._neural_options.pop("_native_training_mode", False)
        if type(self._training_mode_requested) is not bool:
            raise ValueError("native learner mode request must be explicit boolean")
        frozen_modules = self._neural_options.pop("_native_frozen_modules", ())
        if (type(frozen_modules) is not tuple or len(set(frozen_modules)) != len(frozen_modules)
                or frozen_modules and not self._training_mode_requested):
            raise ValueError("Ultra frozen modules require one exact native logical mode request")
        self._frozen_training_modules = frozenset(frozen_modules)
        self.inner = _DeferredStep(self.owners, max_scratch_synapses,
            frozen_owners=(() if not self._frozen_training_modules else
                tuple(owner for owner in self.owners if owner in self._frozen_training_modules)))
        self._mode_saved, self._mode_closure, self._mode_lease = None, None, None
        self._mode_bytes = 0
        self._needs_neural = bool(self._neural_options) or any(
            hasattr(module, "_ultra_native_recurrence_registry") or getattr(module, "_ultra_native_recurrence", False)
            for root in self.roots for module in root.modules())

    def _thread(self):
        if self.thread != threading.get_ident():
            raise RuntimeError("joint native learning must remain on its owning thread")

    @contextmanager
    def _controls(self, name):
        with ExitStack() as phases:
            capabilities = {participant: phases.enter_context(participant.region.control_owner._phase(name,
                allow_wave=True, allow_pending=name == "joint-native-control-rollback")) for participant in self.participants}
            yield capabilities

    def begin(self):
        self._thread()
        if self.phase != "new":
            raise RuntimeError("joint native learning step cannot be reused")
        self.phase = "admitting"
        try:
            self._begin_operation()
            if self._needs_neural:
                from .ultra_native_neural_state import UltraNativeNeuralMutationSnapshot
                self.neural_snapshot = UltraNativeNeuralMutationSnapshot.capture_in_learning(self.roots,
                    execution_receipts=self.execution_receipts, **self._neural_options)
                from .ultra_native_training import detach_ambient_snapshot
                detach_ambient_snapshot(self.neural_snapshot)
            with ExitStack() as locks:
                for owner in self.outer.owners:
                    owner._lock.acquire()
                    locks.callback(owner._lock.release)
                with self._controls("joint-native-control-admission") as capabilities:
                    for participant in self.participants:
                        participant.install(capability=capabilities[participant])
                    self.outer.begin()
                    self.inner.begin()
                    self.inner.phase = "global-control-admission"
                    for participant in self.participants:
                        participant.admit(capability=capabilities[participant])
                    if self.inner.failed:
                        raise RuntimeError("joint derivative admission was recursively reentered")
                    self.inner.phase = "collecting"
            self.active, self.phase = True, "collecting"
            return self
        except BaseException as error:
            self._discard()
            if isinstance(error, UltraTemporalCleanupError):
                error.committed, error.operation = False, "joint-native-learning-admission"
            raise

    def _begin_operation(self):
        """Hold real registry-domain writer leases over forward/backward/commit."""
        from .ultra_native_factory import UltraRegistryDomain
        from .ultra_connected_ownership import UltraCompositeDomain
        from .ultra_native_learning import _owners
        domains = {}
        for root in self.roots:
            for module in root.modules():
                if "_ultra_native_registry_domain" not in module.__dict__:
                    continue
                domain = module.__dict__["_ultra_native_registry_domain"]
                if type(domain) is UltraCompositeDomain:
                    if domain is not self.composite_domain:
                        raise ValueError("joint native learning has an unrelated composite execution domain")
                    domains.update((id(value), value) for value in domain.domains)
                    continue
                if type(domain) is not UltraRegistryDomain:
                    raise ValueError("joint native learning has a malformed execution domain")
                domains[id(domain)] = domain
        self._operation = ExitStack()
        self.execution_domains = tuple(domain for _identity, domain in sorted(domains.items()))
        for _identity, domain in sorted(domains.items()):
            self.execution_receipts[id(domain)] = self._operation.enter_context(domain.execution_write(kind="learning"))
        if _owners(self.roots) != self.owners or _regions(self.roots) != self.regions:
            raise RuntimeError("joint learned closure changed before execution admission")
        if self._training_mode_requested:
            self._prepare_training_modes()

    def _prepare_training_modes(self):
        """Before journal/signature capture, under every actual domain writer.

        Only exact existing module boolean modes are staged, not learned
        parameters or a proxy learner. Public packed train/restore callbacks
        remain fenced until the complete admitted mode publication is done.
        """
        from .ultra_native_neural_state import _roots, _inspect, _locked, _fenced, _signature
        wrapper, modules = _roots(self.roots)
        if self._frozen_training_modules and not self._frozen_training_modules.issubset(modules):
            raise ValueError("Ultra slow-memory exclusion includes a foreign native module")
        closure = _inspect(wrapper)
        self._mode_closure = closure
        with _locked(closure), _fenced(closure):
            for entry in self.inner.entries: self.inner._check(entry)
            if any(type(module.training) is not bool for module in modules):
                raise ValueError("native module training modes must be exact existing boolean state")
            # A bounded metadata-only preimage is retained before the first
            # callback, so even a callback's partial Module.train recursion can
            # be reversed. Complete module closure metadata is already bounded
            # by _inspect; this is never an unbounded tensor/weight copy.
            self._mode_saved = tuple((module, module.training) for module in modules)
            self._mode_bytes = 8192 + len(modules) * 128
            before = _signature(closure)
            resources = self.owners[0].resources if self.composite_domain is None else self.composite_domain.resources
            self._mode_lease = resources.acquire(self._mode_bytes, "Ultra pre-capture native module training-mode metadata")
            if (_signature(closure) != before or
                    any(module.training is not mode for module, mode in self._mode_saved)):
                raise RuntimeError("native training modes or learned source changed during mode admission")
            # Existing dictionary slots only, no overridable .train callbacks.
            if self._frozen_training_modules:
                for module, _mode in self._mode_saved:
                    module.__dict__["training"] = module not in self._frozen_training_modules
            else:
                for module, _mode in self._mode_saved: module.__dict__["training"] = True
            # The deferred collector has not installed consumers/admitted any
            # derivative or captured a projection yet. Rebind ONLY across this
            # trusted mode publication after its original CAS and whole-source
            # callback checks, never across forward or a learned update.
            for entry in self.inner.entries: entry.signature = entry.owner.generation_signature()

    def _restore_training_modes(self, *, committed):
        if self._mode_saved is None: return
        from .ultra_native_neural_state import _locked, _learning_recovery_fenced
        saved, closure = self._mode_saved, self._mode_closure
        with _locked(closure):
            try:
                for module, mode in saved: module.__dict__["training"] = mode
                if self._mode_lease is not None:
                    controls = self.regions[0].control_owner
                    controls._queue(self._mode_lease, saved, self._mode_bytes)
                    self._mode_lease = None
                    with _learning_recovery_fenced(closure):
                        controls._cleanup(committed=committed)
            finally:
                # A refused public .train() callback may have reached generic
                # container flags before its packed child rejects reentry.
                for module, mode in saved: module.__dict__["training"] = mode
                self._mode_saved, self._mode_closure = None, None

    def learning_for(self, region):
        self._thread()
        if not self.active or self.phase != "collecting":
            raise RuntimeError("joint native step is not collecting derivatives")
        for participant in self.participants:
            if participant.region is region:
                return participant.wave
        raise ValueError("cortical region is outside this joint learned closure")

    def best_pick_for(self, region, wave):
        if self.learning_for(region) is not wave:
            raise ValueError("Best Pick learning belongs to another actual cortical participant")
        value = False if self._best_pick_policy is None else self._best_pick_policy()
        if type(value) is not bool: raise ValueError("native Best Pick learning lost its actual configuration")
        return value

    def set_gradient_scale(self, scale):
        """Normalize the complete native logical objective without dense copies."""
        self._finish_allowed()
        if type(scale) not in (int, float) or not math.isfinite(scale) or scale <= 0:
            raise ValueError("native logical gradient scale must be finite and positive")
        scale = float(scale) * self.learning_rate_scale
        self.inner.gradient_scale = scale
        for participant in self.participants:
            participant.wave.gradient_scale = scale

    def _finish_allowed(self):
        self._thread()
        if not self.active or self.phase != "collecting":
            raise RuntimeError("cannot recursively finish a joint native learning operation")
        for participant in self.participants:
            participant.wave._finish_allowed(_coordinator=self)

    def commit(self):
        self._finish_allowed()
        if self.random_failed:
            self._discard()
            raise RuntimeError("native learner randomness failed; complete attempt was rolled back")
        self.phase = "publishing"
        try:
            with self._controls("joint-native-control-publication") as capabilities:
                self.inner.phase = "global-control-preparation"
                for participant in self.participants:
                    participant.prepare(capability=capabilities[participant])
                self.inner.commit()
                for participant in self.participants:
                    participant.publish(capability=capabilities[participant])
                try:
                    self.outer.commit()
                except UltraTemporalCleanupError as error:
                    if not self.outer.active and error.committed:
                        self.committed = True
                    raise
                self.committed = True
        except BaseException as error:
            if not self.committed:
                self._discard()
                if isinstance(error, UltraTemporalCleanupError):
                    error.committed, error.operation = False, "joint-native-learning"
            else:
                self._retire(committed=True)
            raise
        self._retire(committed=True)

    def _retire(self, *, committed):
        failures = []
        try:
            for participant in reversed(self.participants):
                try:
                    participant.retire(committed=committed)
                except BaseException as error:
                    failures.append(error)
            if self.neural_snapshot is not None:
                snapshot = self.neural_snapshot
                decided = committed
                try:
                    if committed:
                        snapshot.accept_in_learning(self.execution_receipts)
                    else:
                        snapshot.restore_in_learning(self.execution_receipts)
                except BaseException as error:
                    failures.append(error)
                decided = snapshot.learning_restored or snapshot.learning_accepted
                if decided:
                    try:
                        snapshot.close()
                        self.neural_snapshot = None
                    except BaseException as error:
                        controls = self.regions[0].control_owner
                        with controls._lock:
                            controls._queue(_NeuralSnapshotRetirement(snapshot), snapshot)
                        self.neural_snapshot = None
                        failures.append(error)
                else:
                    # The snapshot's real domain recovery fence retains this
                    # prepaid journal and blocks all further reads/writes. It
                    # must remain reachable, never be closed as mere cleanup.
                    for error in failures:
                        error.recovery_owner = snapshot
        finally:
            try:
                self._restore_training_modes(committed=committed)
            except BaseException as error:
                failures.append(error)
            self.active, self.phase = False, "finished"
            if self._operation is not None:
                operation, self._operation = self._operation, None
                operation.__exit__(None, None, None)
        if failures:
            error = failures[0]
            if hasattr(error, "committed"):
                error.committed, error.operation = committed, "joint-native-learning-retirement"
            raise error

    def _discard(self):
        self._thread()
        if self.phase == "finished":
            return
        if self.committed:
            raise RuntimeError("cannot discard committed joint native learning")
        self.phase, failures = "discarding", []
        if self.inner.phase != "finished":
            try:
                self.inner.discard()
            except BaseException as error:
                failures.append(error)
        try:
            with self._controls("joint-native-control-rollback") as capabilities:
                for participant in self.participants:
                    if participant._installed:
                        participant.rollback(capability=capabilities[participant])
                if self.outer.active:
                    try:
                        self.outer.discard()
                    except BaseException as error:
                        failures.append(error)
        except BaseException as error:
            failures.append(error)
        try:
            self._retire(committed=False)
        except BaseException as error:
            failures.append(error)
        if failures:
            error = failures[0]
            if isinstance(error, UltraTemporalCleanupError):
                error.committed, error.operation = False, "joint-native-learning-rollback"
            raise error

    def discard(self):
        self._finish_allowed()
        self._discard()

    def __enter__(self):
        return self.begin()

    def __exit__(self, kind, error, traceback):
        if self.phase == "finished":
            return False
        self.discard() if kind is not None else self.commit()
        return False
