"""Shared sensory arithmetic; learned leaves and resource custody stay native.

Both native16 Standard and native26 Ultra supply their actual same-brain
heads, admission scope and retained-output owner. This is not a media model,
global activity cache or an authority to read a different brain's state.
"""
import math
import weakref
from contextlib import contextmanager

import torch
from torch.nn import functional as F

from .working_attention_paging import current_working_attention_pager


class _SensoryLease:
    def __init__(self, reservation): self.reservation = reservation
    def release(self):
        reservation = self.reservation
        # A storage finalizer/status reaper can run inside another admission
        # callback. Preserve the exact guarded lease on its actual control
        # queue; do not recursively invoke that constructor's resource hook.
        from .ultra_torch_cortex import _Reservation
        if type(reservation) is _Reservation and not reservation.closed:
            from .ultra_native_construction import _Lease
            lease = reservation.lease
            if type(lease) is _Lease and lease.backend._callback:
                with reservation.controls._lock:
                    if not reservation.closed:
                        reservation.controls._queue(lease, size=reservation.size)
                        reservation.lease, reservation.closed = None, True
                return
        reservation.close()


class _SensoryGraphHold:
    def __init__(self, owner):
        self.owner = owner
        owner.graphs += 1
    def __del__(self):
        owner, self.owner = self.owner, None
        if owner is not None:
            owner.graphs -= 1
            try: owner.settle()
            except BaseException: pass  # The original promise/lease retains failed cleanup.


class _SensoryAnchor(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, owner):
        ctx.hold = _SensoryGraphHold(owner)
        return value
    @staticmethod
    def backward(ctx, gradient): return gradient, None


class _SensoryOutputCustody:
    def __init__(self, reservation):
        from .generation_history import _HistoryPromise
        self.promise = _HistoryPromise(_SensoryLease(reservation))
        self.open, self.graphs = True, 0
    def retain(self, value):
        if not self.open: raise RuntimeError("sensory output scope is no longer accepting activity")
        self.promise.bind(value)
        return _SensoryAnchor.apply(value, self) if torch.is_grad_enabled() and value.requires_grad else value
    def settle(self):
        if not self.open and not self.graphs: self.promise.close()
    def close(self):
        self.open = False
        self.settle()


@contextmanager
def sensory_output_scope(host, reservation):
    """One actual reservation can retain several outputs and derivative graphs.

    The existing history owner tracks C++ storage, so detach/view aliases do
    not credit live bytes. Graph holders also keep intermediate activity held.
    """
    owner = _SensoryOutputCustody(reservation)
    promises = host.__dict__.setdefault("_sensory_output_promises", weakref.WeakSet())
    promises.add(owner.promise)
    try: yield owner
    finally: owner.close()


def sensory_tensor(value, width, label):
    if (not isinstance(value, torch.Tensor) or not value.is_floating_point() or value.ndim != 2
            or value.shape[-1] != width or not bool(torch.isfinite(value).all())):
        raise ValueError("native regional " + label + " has incompatible finite activity")
    return value


class NativeSensoryFeedback:
    """Exact streaming spatial/temporal salience and concept-error feedback.

    Hosts provide heads, channels, idea_dim, _activity(size, device) and
    _retain(tensor, reservation). No learned tensor is allocated by this mixin.
    """
    def retry_sensory_output_custody(self):
        for promise in tuple(self.__dict__.get("_sensory_output_promises", ())):
            promise.retry_cleanup()

    @staticmethod
    def _coordinates(start, end, spatial, modality, device, dtype):
        ordinal = torch.arange(start, end, device=device, dtype=torch.long)
        shape = tuple(spatial)
        def axis(value, length):
            return value.to(dtype) * (2. / (length - 1)) - 1. if length > 1 else torch.zeros_like(value, dtype=dtype)
        zeros = torch.zeros(end - start, device=device, dtype=dtype)
        if len(shape) == 1:
            return torch.stack((zeros, zeros, zeros, axis(ordinal, shape[0])), dim=-1)
        width, height = shape[-1], shape[-2]
        x, y = axis(ordinal % width, width), axis((ordinal // width) % height, height)
        time = axis(ordinal // (width * height), shape[0]) if len(shape) == 3 else zeros
        return torch.stack((x, y, zeros, time), dim=-1)

    def spatial_embedding(self, modality, latent, base, *, concept=None):
        if modality not in ("vision", "image", "audio", "video"):
            raise ValueError("regional modality is unsupported")
        channels = self.channels * (2 if modality == "vision" else 1)
        dimensions = 3 if modality == "audio" else 5 if modality == "video" else 4
        if (not isinstance(latent, torch.Tensor) or latent.ndim != dimensions or latent.shape[1] != channels
                or not latent.is_floating_point() or any(value < 1 for value in latent.shape)):
            raise ValueError("regional lower encoder channels or geometry differ")
        sensory_tensor(base, self.idea_dim, "shared concept")
        if base.shape[0] != latent.shape[0] or base.device != latent.device:
            raise ValueError("regional lower and shared activity belong to different batches/devices")
        if concept is not None:
            sensory_tensor(concept, self.idea_dim, "top-down concept")
            if concept.shape != base.shape or concept.device != base.device or concept.dtype != base.dtype:
                raise ValueError("regional top-down concept differs from its actual sensory frame")
        batch, positions = latent.shape[0], math.prod(latent.shape[2:])
        size = 16384 + batch * positions * (channels + self.idea_dim + 12) * max(8, latent.element_size()) * 8
        with self._activity(size, latent.device) as reservation:
            flat = latent.reshape(batch, channels, positions)
            maximum = total = weighted = None
            for start in range(0, positions, 64):
                pager = current_working_attention_pager()
                if pager is not None: pager.check_cancelled()
                end = min(positions, start + 64)
                coordinates = self._coordinates(start, end, latent.shape[2:], modality, latent.device, latent.dtype)
                features = torch.cat((flat[:, :, start:end].transpose(1, 2),
                    coordinates.unsqueeze(0).expand(batch, -1, -1)), dim=-1)
                values = torch.tanh(self.heads[modality + "_spatial"](features))
                scores = self.heads[modality + "_salience"](features).squeeze(-1).clamp(-32., 32.)
                if concept is not None:
                    # Actual learned location values interact with the current
                    # shared interpretation before pooling, not just afterward.
                    scores = scores + (values * concept[:, None, :]).sum(-1) / math.sqrt(self.idea_dim)
                local_maximum = scores.max(dim=1, keepdim=True).values
                next_maximum = local_maximum if maximum is None else torch.maximum(maximum, local_maximum)
                weights = torch.exp(scores - next_maximum)
                local_weighted = (weights.unsqueeze(-1) * values).sum(dim=1)
                local_total = weights.sum(dim=1, keepdim=True)
                if maximum is None:
                    weighted, total = local_weighted, local_total
                else:
                    correction = torch.exp(maximum - next_maximum)
                    weighted, total = weighted * correction + local_weighted, total * correction + local_total
                maximum = next_maximum
            spatial = weighted / total.clamp_min(torch.finfo(total.dtype).tiny)
            result = F.normalize(base + spatial, dim=-1)
            if not bool(torch.isfinite(result).all()): raise ValueError("regional spatial integration is nonfinite")
            return self._retain(result, reservation)

    def feedback(self, sensory, concept):
        sensory_tensor(sensory, self.idea_dim, "sensory concept")
        sensory_tensor(concept, self.idea_dim, "feedback concept")
        if sensory.shape != concept.shape or sensory.device != concept.device:
            raise ValueError("regional feedback has different concept boundaries")
        size = 16384 + sensory.numel() * sensory.element_size() * 48
        with self._activity(size, sensory.device) as reservation:
            return self._retain(self._feedback_value(sensory, concept), reservation)

    def _feedback_value(self, sensory, concept):
        predicted = self.heads["sensory_prediction"](concept)
        error = sensory - predicted
        correction = torch.tanh(self.heads["concept_feedback"](torch.cat((concept, error), dim=-1)))
        return F.normalize(sensory + concept + correction, dim=-1)

    def sensory(self, modality, latent, base, concept=None):
        spatial = self.spatial_embedding(modality, latent, base, concept=concept)
        return self.feedback(spatial, base if concept is None else concept)

    def sensory_loss(self, sensory, concept):
        sensory_tensor(sensory, self.idea_dim, "observed sensory")
        sensory_tensor(concept, self.idea_dim, "recorded shared concept")
        if sensory.shape != concept.shape or sensory.device != concept.device:
            raise ValueError("regional sensory loss has different concept boundaries")
        size = 16384 + sensory.numel() * sensory.element_size() * 96
        with self._activity(size, sensory.device) as reservation:
            predicted = self.heads["sensory_prediction"](concept)
            refined = self._feedback_value(sensory, concept)
            loss = F.mse_loss(predicted, sensory.detach()) + 1. - F.cosine_similarity(refined, concept.detach()).mean()
            return self._retain(loss, reservation)


def perceive_native(brain, modality, tensor, *, live_sequence=False):
    """Feed back this brain's retained shared state; never read another model.

    Existing native1/2 paths keep their old call exactly. An attached Standard
    sensory child or actual Ultra regional owner makes context explicit; the
    observation still enters through the original hub and encoder pipeline.
    """
    hub = brain.modalities
    regional = getattr(getattr(brain, "decoder", None), "_modules", {}).get("standard_regional")
    ultra = getattr(hub, "ultra_regional", None)
    connected_standard = ()
    if regional is None and ultra is None:
        if brain.__dict__.get("_connected_regions") is not None:
            # The connected root has no top-level Standard module. Its
            # existing hub already projects THIS root's interpretation into
            # the original leaf widths; require those actual owners/pagers,
            # not a descriptor or copied weak references, before using it.
            from .standard_connected_runtime import require_connected_standard_application
            connected_standard = require_connected_standard_application(brain)
        if not connected_standard:
            return hub.perception_embedding(modality, tensor, **({"live_sequence": True} if live_sequence else {}))
    from .standard_regional import StandardRegionalRevisiting
    from .standard_sensory import StandardSensoryFeedback
    from .ultra_native_regional import UltraRegionalHeads
    has_standard = type(regional) is StandardRegionalRevisiting and type(regional._modules.get("sensory")) is StandardSensoryFeedback
    has_ultra = type(ultra) is UltraRegionalHeads
    if not has_standard and not has_ultra and not connected_standard:
        return hub.perception_embedding(modality, tensor, **({"live_sequence": True} if live_sequence else {}))
    if has_standard:
        owner = regional.sensory
        brain_ref, hub_ref = owner.__dict__.get("_brain"), owner.__dict__.get("_hub")
        if (type(brain_ref) is not weakref.ReferenceType or type(hub_ref) is not weakref.ReferenceType
                or brain_ref() is not brain or hub_ref() is not hub):
            raise ValueError("native perception cannot combine different original brains or modality hubs")
    state = brain.liquid_state
    sensory_tensor(state, brain.config.idea_dim, "retained same-brain interpretation")
    if state.device != tensor.device or state.shape[0] != tensor.shape[0]:
        raise ValueError("native perception interpretation belongs to another batch/device")
    return hub.perception_embedding(modality, tensor, live_sequence=live_sequence, concept=state.detach())


def require_sensory_outputs_retired(root):
    """Close preflight over actual same-root sensory owners, not arbitrary hooks."""
    from .standard_sensory import StandardSensoryFeedback
    from .ultra_native_regional import UltraRegionalHeads
    hub = getattr(root, "modalities", None)
    if not isinstance(hub, torch.nn.Module): return
    for node in hub.modules():
        if type(node) in (StandardSensoryFeedback, UltraRegionalHeads):
            node.retry_sensory_output_custody()
            if any(promise.lease is not None for promise in tuple(node.__dict__.get("_sensory_output_promises", ()))):
                raise RuntimeError("native sensory owner retains live output storage or derivative activity")


__all__ = ["NativeSensoryFeedback", "sensory_tensor", "sensory_output_scope", "perceive_native",
    "require_sensory_outputs_retired"]
