"""Same-brain native sensory feedback, spatial pooling and action prediction.

All learned fields are real native packed module leaves. This owner has no
private learned matrix, independent model, pending-action bag or float master.
Spatial coordinates are numerical activity; their meaning is learned from
actual encoder channels and authenticated outcomes, not assigned to neurons.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
import math

import torch
from torch import nn
from torch.nn import functional as F

from . import model as native
from .ultra_native_regional_layout import regional_head_layout
from .ultra_native_factory import REGISTRY_DOMAIN, UltraRegistryDomain
from .ultra_torch_cortex import _Reservation, _TapeAnchor
from .working_attention_paging import current_working_attention_pager
from .native_sensory_feedback import NativeSensoryFeedback, sensory_output_scope


def _activity_owners(node, owner, *, active_domain=None):
    """Resolve real resources without inventing a cortex in a bridge domain."""
    source = owner.__dict__.get(REGISTRY_DOMAIN)
    if type(source) is not UltraRegistryDomain:
        raise ValueError("native regional activity lost its actual projection domain")
    composite = node.__dict__.get("_ultra_native_composite_domain",
        owner.__dict__.get("_ultra_native_composite_domain"))
    if active_domain is not None and active_domain is not source:
        if composite is not None and composite is not active_domain:
            raise ValueError("native regional activity names another connected brain")
        composite = active_domain
    if composite is not None:
        from .ultra_connected_ownership import UltraCompositeDomain
        if type(composite) is not UltraCompositeDomain or source not in composite.domains:
            raise ValueError("native regional activity has an invalid connected owner domain")
        composite.qualified_address(owner)
        controls = tuple(sorted({id(value): value for domain in composite.domains
            for value in domain.lifetime.cortical_owners}.values(), key=id))
        if not controls:
            raise ValueError("connected native regional activity has no preserved actual cortical controls")
        return composite, controls, composite.resources
    if not source.lifetime.cortical_owners:
        raise ValueError("native regional activity needs its actual same-brain cortical/resource lifetime")
    controls = source.lifetime.cortical_owners[0]
    return source, (controls,), controls.resources


@contextmanager
def _admit_activity(domain, controls, resources, size, purpose):
    # Controls precede registry locks throughout the native lifecycle. All
    # preserved parents are fenced before a global resource callback can run.
    backend = getattr(resources, "backend", None)
    if backend is not None and backend._callback:
        raise RuntimeError("native sensory activity cannot reenter a resource callback")
    for control in controls:
        if control.pending_retirements:
            control.retry_cleanup()
    with ExitStack() as scopes:
        for control in controls:
            scopes.enter_context(control._phase("regional-activity-admission", allow_wave=True))
        if type(domain) is not UltraRegistryDomain:
            scopes.enter_context(domain.registry_read())
        lease = resources.acquire(size, purpose)
        yield _Reservation(controls[0], lease, size)


def _tensor(value, width, label):
    if (not isinstance(value, torch.Tensor) or not value.is_floating_point() or value.ndim != 2
            or value.shape[-1] != width or not bool(torch.isfinite(value).all())):
        raise ValueError("native regional " + label + " has incompatible finite activity")
    return value


class UltraRegionalHeads(NativeSensoryFeedback, nn.Module):
    """Registered native leaves shared by the existing modality components."""

    def __init__(self, idea_dim, channels, action_kinds, *, backend):
        super().__init__()
        from .ultra_native_construction import UltraNativeConstruction
        if type(backend) is not UltraNativeConstruction:
            raise ValueError("regional heads require the actual fresh Ultra constructor")
        if type(action_kinds) is not tuple or not action_kinds or any(type(value) is not str for value in action_kinds):
            raise ValueError("regional action classes must be the existing native action tuple")
        self.idea_dim, self.channels, self.action_kinds = idea_dim, channels, action_kinds
        self.heads = nn.ModuleDict()
        for spec in regional_head_layout(idea_dim, channels, len(action_kinds)):
            projection = native.PackedAdaptiveBitLinear(spec["inputFeatures"], spec["outputFeatures"], bias=True)
            if spec["initialLevel"] is not None:
                backend.initialize_fresh_projection(projection, level=spec["initialLevel"])
            self.heads[spec["name"]] = projection

    def execution_domain(self):
        return _activity_owners(self, self.heads["concept_feedback"].owner)[0]

    @contextmanager
    def _activity(self, size, device):
        owner = self.heads["concept_feedback"].owner
        domain, controls, resources = _activity_owners(self, owner)
        self.retry_sensory_output_custody()
        with domain.execution_read(kind="regional-sensory-action"):
            with _admit_activity(domain, controls, resources, size, "Ultra native spatial and feedback activity") as reservation:
                pass
            with sensory_output_scope(self, reservation) as output:
                pager = current_working_attention_pager()
                if pager is not None:
                    pager.check_cancelled(); pager.admit_compute(device)
                yield output

    @staticmethod
    def _retain(value, reservation):
        return reservation.retain(value)

    def action_logits(self, state):
        return self.heads["action_gate"](_tensor(state, self.idea_dim, "action state"))

    def predict(self, before, argument, *, spatial=None, spatial_valid=False, elapsed=0., simulated=False):
        _tensor(before, self.idea_dim, "before-action state"); _tensor(argument, self.idea_dim, "action argument")
        if (before.shape != argument.shape or before.device != argument.device or type(simulated) is not bool
                or type(spatial_valid) is not bool or type(elapsed) not in (int, float)
                or not math.isfinite(elapsed) or elapsed < 0):
            raise ValueError("regional prediction has invalid causal boundaries")
        batch = before.shape[0]
        if spatial is None: spatial = before.new_zeros((batch, 4))
        _tensor(spatial, 4, "spatial observation")
        if spatial.shape[0] != batch or spatial.device != before.device:
            raise ValueError("regional spatial context is from another batch/device")
        size = 16384 + before.numel() * before.element_size() * 64
        with self._activity(size, before.device) as reservation:
            location = self.heads["spatial_input"](torch.cat((spatial,
                before.new_full((batch, 1), float(spatial_valid))), dim=-1))
            features = torch.cat((before, argument, torch.tanh(location),
                before.new_full((batch, 1), math.log1p(elapsed)), before.new_full((batch, 1), float(simulated))), dim=-1)
            state = self._retain(torch.tanh(before + self.heads["transition"](features)), reservation)
            delta = self._retain(torch.tanh(self.heads["spatial_transition"](features)), reservation)
            return {"state": state, "spatialDelta": delta,
                "verified": False, "simulated": simulated}

    def outcome_loss(self, before, argument, observed, *, action_kind, succeeded,
                     spatial=None, observed_spatial=None, spatial_valid=False, elapsed=0.):
        _tensor(observed, self.idea_dim, "authenticated outcome")
        if action_kind not in self.action_kinds or type(succeeded) is not bool:
            raise ValueError("regional outcome has no actual native action class or result")
        predicted = self.predict(before, argument, spatial=spatial, spatial_valid=spatial_valid, elapsed=elapsed)
        loss = F.mse_loss(predicted["state"], observed.detach())
        gate = self.action_logits(before)[:, self.action_kinds.index(action_kind)]
        loss = loss + F.binary_cross_entropy_with_logits(gate, torch.full_like(gate, float(succeeded)))
        if observed_spatial is not None:
            if not spatial_valid or spatial is None: raise ValueError("spatial outcome needs the same explicitly observed frame")
            _tensor(observed_spatial, 4, "authenticated spatial outcome")
            loss = loss + F.mse_loss(predicted["spatialDelta"], (observed_spatial - spatial).detach().clamp(-1., 1.))
        return loss


def native_media_random(component, reference, *, integer_high=None):
    """Training draws commit privately; no-grad probes clone, never advance."""
    owner = component.encoder_projection.owner
    shape = tuple(reference.shape) if integer_high is None else (reference.shape[0],)
    if torch.is_grad_enabled():
        from .ultra_native_training import native_training_random_scope
        scope = native_training_random_scope()
        if _activity_owners(component, owner, active_domain=scope.domain)[0] is not scope.domain:
            raise ValueError("media learner RNG belongs to another active brain closure")
        return (scope.draw(shape, dtype=reference.dtype, device=reference.device, normal=True)
                if integer_high is None else scope.integers(0, integer_high, shape, device=reference.device))
    domain, controls, resources = _activity_owners(component, owner)
    from .ultra_evolution_random import current_probe
    probe = current_probe(domain)
    size = 4 * 65536 + 8192 + math.prod(shape) * max(8, reference.element_size()) * 2
    reservation = None
    with ExitStack() as scopes:
        supplied = scopes.enter_context(probe.draw(domain)) if probe is not None else None
        scopes.enter_context(domain.execution_read(kind="media-probe-randomness"))
        try:
            with _admit_activity(domain, controls, resources, size, "Ultra private media probe RNG and activity") as reservation:
                generator = domain.generator
                before = generator.get_state()
            private = supplied
            if private is None:
                private = torch.Generator(device="cpu"); private.set_state(before)
            value = (torch.randn(shape, generator=private, dtype=reference.dtype, device="cpu") if integer_high is None else
                     torch.randint(0, integer_high, shape, generator=private, dtype=torch.long, device="cpu"))
            result = value.to(device=reference.device)
            if domain.generator is not generator or not torch.equal(generator.get_state(), before):
                raise ValueError("media probe private RNG source changed during admission")
            result._ultra_native_regional_reservation = reservation
            return result
        except BaseException:
            if reservation is not None: reservation.close()
            raise
@contextmanager
def native_media_training(brain):
    """Train the actual codec step even when preserved parents are in eval.

    The native batch's typed mode participant changes modes under its actual
    all-domain writers BEFORE source signatures and recovery candidates are
    captured. This wrapper validates that contract; it never edits captured
    mode flags or weakens the packed authority's CAS checks.
    """
    from .ultra_native_training import native_training_batch
    with native_training_batch(brain) as step:
        if any(module.training is not True for root in step.roots for module in root.modules()):
            raise RuntimeError("native media training did not acquire its pre-capture module-mode participant")
        yield step


__all__ = ["UltraRegionalHeads", "native_media_random", "native_media_training"]
