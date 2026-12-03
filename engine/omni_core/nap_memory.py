"""Same-brain native low-rank memory contacts used by explicit Nap growth.

The A/B factorization and ordered update periods follow Sleep sections 3.2--3.3
(https://arxiv.org/pdf/2606.03979v2). Existing Omni native encodings and learned
overlapping routing remain authoritative. Residual identity around each added
memory level is the integration choice that preserves an existing FFN before
its newly constructed B contacts receive learning.

These constructors do NOT grant growth authority, attach themselves to a
brain, initialize a foreign model, or publish learned state. Native growth
must issue exact owner declarations, initialize new B/route contacts, adopt
the complete children, and journal that same operation for restoration.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import threading

import torch
from torch import nn
from torch.nn import functional as F

from .expert_activation import (overlapping_expert_gates, expert_activation_selection,
    _ADDITIONAL_EXPERT_SAMPLING)


_DREAM = _ADDITIONAL_EXPERT_SAMPLING


def validate_update_intervals(intervals):
    """Strict increasing divisible chunk lengths, as assumed in Sleep §2.2."""
    if type(intervals) not in (tuple, list) or not intervals:
        raise ValueError("Nap needs explicit nonempty memory-update intervals")
    values = tuple(intervals)
    if any(type(value) is not int or value < 1 for value in values):
        raise ValueError("Nap memory-update intervals must be positive integers")
    if any(right <= left or right % left for left, right in zip(values, values[1:])):
        raise ValueError("Nap memory-update intervals must increase by integer multiples")
    return values


class NapLowRankExpert(nn.Module):
    """Exactly two native linear factors A: d→r and B: r→d, with no FP master.

    B initialization is performed by the genuine per-format growth issuer,
    never by a public mutation of a newly constructed native owner here.
    """
    _packed_structural_fields = ("width", "rank")

    def __init__(self, width: int, rank: int):
        super().__init__()
        if type(width) is not int or type(rank) is not int or not 1 <= rank <= width:
            raise ValueError("Nap factor rank must fit its positive native feature width")
        from .model import PackedAdaptiveBitLinear
        self.width, self.rank = width, rank
        self.a = PackedAdaptiveBitLinear(width, rank, bias=False)
        self.b = PackedAdaptiveBitLinear(rank, width, bias=False)

    def forward(self, inputs):
        return self.b(self.a(inputs))


class NapMemoryLevel(nn.Module):
    """One receiving memory level, belonging to an existing brain FFN.

    A growth issuer appends paired experts/routes. Every path has the same
    native format as its original parent; these are not independent models.
    ``interval`` is the number of processed input units between base updates,
    not a wall-clock sleep duration or an inference delay.
    """
    _packed_structural_fields = ("width", "rank", "interval", "active_experts",
        "observed_tokens", "last_update_tokens", "reset_count", "temporary_experts")

    def __init__(self, width: int, rank: int, interval: int):
        super().__init__()
        if type(width) is not int or type(rank) is not int or not 1 <= rank <= width:
            raise ValueError("Nap memory rank must fit its positive native width")
        validate_update_intervals((interval,))
        self.width, self.rank, self.interval = width, rank, interval
        self.experts, self.routes = nn.ModuleList(), nn.ModuleList()
        # None is construction/default all-active. A committed reset installs
        # an explicit tuple; no learned contacts are hidden merely by a UI
        # toggle. Only genuinely reset capacity can be made inactive.
        self.active_experts = None
        # Ownership is explicit per slot, never inferred from inactivity or
        # a level-wide reset counter. Legacy contacts default to unowned.
        self.temporary_experts = ()
        self.observed_tokens = self.last_update_tokens = self.reset_count = 0

    def temporary_indices(self):
        indices = self.temporary_experts
        if (type(indices) is not tuple or any(type(index) is not int or not 1 <= index < len(self.experts) for index in indices)
                or tuple(sorted(set(indices))) != indices):
            raise RuntimeError("Nap temporary ownership must name exact non-base native slots")
        return indices

    def train(self, mode=True):
        """Keep added slow contacts frozen between explicit Nap operations.

        Ordinary brain.train() still trains every original FFN/backbone owner.
        Nap's actual selected native writer explicitly sets only its A/B leaf
        owners trainable after the complete graph is put in evaluation mode.
        Eval-mode native contacts retain input adjoints for the original fast
        learner; this does not detach or hide their learned contribution.
        """
        if type(mode) is not bool:
            raise ValueError("training mode is expected to be boolean")
        self.training = False
        for child in self.children(): child.train(False)
        return self

    def active_indices(self):
        indices = tuple(range(len(self.experts))) if self.active_experts is None else self.active_experts
        if (type(indices) is not tuple or any(type(index) is not int or not 0 <= index < len(self.experts) for index in indices)
                or tuple(sorted(set(indices))) != indices):
            raise RuntimeError("Nap memory lost its exact active-expert mask")
        if self.experts and (not indices or indices[0] != 0):
            raise RuntimeError("Nap persistent base slot zero must remain active")
        return indices

    def _check_layout(self):
        if type(self.experts) is not nn.ModuleList or type(self.routes) is not nn.ModuleList:
            raise RuntimeError("Nap memory lost its declared native contact containers")
        if len(self.experts) != len(self.routes):
            raise RuntimeError("Nap expert and route owner counts differ")
        if any(type(expert) is not NapLowRankExpert or expert.width != self.width or expert.rank != self.rank
               for expert in self.experts):
            raise RuntimeError("Nap receiving memory contains a foreign expert geometry")
        self.temporary_indices()

    def forward(self, inputs, *, base=None):
        self._check_layout()
        if (not isinstance(inputs, torch.Tensor) or inputs.ndim not in (2, 3)
                or inputs.shape[-1] != self.width or not inputs.is_floating_point()):
            raise ValueError("Nap memory expects actual native feature activity")
        active = self.active_indices()
        if not active:
            return inputs if base is None else base
        # The same independent overlap policy is applied per actual token,
        # rather than pooling a future suffix into an earlier token's route.
        routing_input = F.normalize(inputs, dim=-1)
        logits = torch.cat([self.routes[index](routing_input) for index in active], dim=-1)
        flat = logits.reshape(-1, len(active))
        gates = overlapping_expert_gates(flat)
        gates = dream_extra_route(self, gates)
        indices, _identity = expert_activation_selection(gates, gradient_enabled=torch.is_grad_enabled())
        gates = gates.reshape(*inputs.shape[:-1], len(active))
        if base is not None and (not isinstance(base, torch.Tensor) or base.shape != inputs.shape
                or base.device != inputs.device or base.dtype != inputs.dtype):
            raise ValueError("Nap receiving FFN base must match its actual input feature geometry")
        output = inputs if base is None else base
        for index in indices:
            output = output + self.experts[active[index]](inputs) * gates[..., index:index + 1]
        return output


def apply_nap_memory(feed_forward, output, *, inputs=None):
    """Run only genuinely installed receiving levels; absence is exact identity.

    The original ``up``/``down`` owners are never moved or replaced. Their
    tensor paths and old checkpoint identities therefore remain intact.
    """
    levels = feed_forward._modules.get("nap_levels")
    if levels is None:
        return output
    if type(levels) is not nn.ModuleList or not levels:
        raise RuntimeError("Nap FFN has no complete declared receiving-memory chain")
    if any(type(level) is not NapMemoryLevel for level in levels):
        raise RuntimeError("Nap FFN contains an unsupported memory-level implementation")
    validate_update_intervals(tuple(level.interval for level in levels))
    for index, level in enumerate(levels):
        # A/B experts join their actual receiving FFN: they consume its input,
        # not its already-transformed output. This also lets new capacity learn
        # when a function-preserving fresh FFN has a zero outward projection.
        output = level(inputs, base=output) if index == 0 and inputs is not None else level(output)
    return output


class _DreamRoutes:
    def __init__(self, participants, draw_index, cancelled):
        participants = tuple(participants)
        if (not participants or len({id(item) for item in participants}) != len(participants)
                or any(not isinstance(item, nn.Module) for item in participants)
                or not callable(draw_index) or cancelled is not None and not callable(cancelled)):
            raise ValueError("Nap dreaming needs its exact router participants and private random source")
        self.participants = participants
        self.draw_index, self.cancelled = draw_index, cancelled
        self.thread, self.active, self.calls, self.draws = threading.get_ident(), True, 0, 0
        self.digest = hashlib.sha256()

    def apply(self, participant, gates):
        if not any(value is participant for value in self.participants):
            return gates
        if not self.active or self.thread != threading.get_ident() or _DREAM.get() is not self:
            raise RuntimeError("Nap dream routing lost its original private sampling scope")
        if torch.is_grad_enabled():
            raise RuntimeError("random extra experts belong to dream generation, not a training forward")
        if (gates.ndim != 2 or not gates.is_floating_point() or gates.shape[1] < 1
                or not bool(torch.isfinite(gates).all()) or bool(((gates < 0) | (gates > 1)).any())):
            raise ValueError("Nap dreaming requires finite original overlapping expert gates")
        result = gates.clone()
        for row in range(result.shape[0]):
            if self.cancelled is not None and self.cancelled():
                raise InterruptedError("Nap dream generation stopped")
            selected = self.draw_index(result.shape[1])
            if (type(selected) is not int or not 0 <= selected < result.shape[1]
                    or not self.active or _DREAM.get() is not self or self.thread != threading.get_ident()):
                raise RuntimeError("Nap random expert draw lost its exact range or sampling scope")
            result[row, selected] = 1.0
            self.digest.update((str(result.shape[1]) + ":" + str(selected) + ";").encode("ascii"))
            self.draws += 1
        self.calls += 1
        return result

    def report(self):
        return {"method": "additional-random-expert", "routingCalls": self.calls,
            "expertDraws": self.draws, "routingDrawSha256": self.digest.hexdigest()}


@contextmanager
def nap_dream_routes(participants, *, draw_index, cancelled=None):
    """Apply Sleep §3.4's extra random expert only during explicit sampling.

    The caller owns the private RNG and its rollback, actual candidate/router
    custody, resources and source isolation. No process-global RNG is used.
    """
    if _DREAM.get() is not None:
        raise RuntimeError("Nap dream routing cannot recursively replace another sampling scope")
    scope = _DreamRoutes(participants, draw_index, cancelled)
    token = _DREAM.set(scope)
    try:
        yield scope
    finally:
        scope.active = False
        _DREAM.reset(token)


def dream_extra_route(participant, gates):
    scope = _DREAM.get()
    return gates if scope is None else scope.apply(participant, gates)


__all__ = ["NapLowRankExpert", "NapMemoryLevel", "validate_update_intervals",
    "apply_nap_memory", "nap_dream_routes", "dream_extra_route"]

from .exact_prefix_reuse import register_native_pure_module as _register_pure_module
_register_pure_module(globals())
