"""Actual LTC Euler activity adjoints and bounded physical-owner derivatives.

Matrix projections use their existing genuine Basic autograd. This closed
specialization saves only actual [h, conductance-logit, reversal-logit, drive]
ACTIVITY packets, never decoded leak/capacitance rows. The SAME complete Step
owns unchanged weights, private RNG, journal, publication and outer fate.
"""
from __future__ import annotations

import threading
import weakref

import torch

from .basic_autograd import BasicBackwardBinding, _KEY as _BINDING_KEY
from .basic_activity import activity_binding
from .basic_ltc import _FRAMES, _Frame, _CoefficientRead, _ACTIVE, _CHILD
from .basic_packed_owner import BasicSourceIntegrityError, _Fence
from .basic_ternary_layout import group_bit_span


_ISSUED = weakref.WeakSet()
_ORIGINS = weakref.WeakKeyDictionary()
_KEY = object()


def require_ltc_binding(value):
    original = _ORIGINS.get(value)
    if (type(value) not in (BasicLtcGuardBinding, BasicLtcStepBinding) or value not in _ISSUED
            or original is None or value.frame not in _FRAMES or value.frame is not original[0]
            or value.owner is not original[1] or value.step is not original[2]
            or value.source is not original[3] or value.owner_state is not original[4]):
        raise TypeError("Basic LTC callback has no actual original frame/Step/owner issuer")
    if type(value) is BasicLtcGuardBinding:
        if value.frame.guard is not value: raise TypeError("Basic LTC input frontier was replaced")
    elif (value not in value.frame.physical_bindings or value.dt is not original[5]
            or value.ordinal is not original[6] or value.owner_states is not original[7]):
        raise TypeError("Basic LTC Euler callback changed its actual physical-step controls")
    return value


class BasicLtcGuardBinding(BasicBackwardBinding):
    def __init__(self, key, step, frame, joined):
        if (key is not _KEY or type(frame) is not _Frame or frame not in _FRAMES or _ACTIVE.get() is not frame
                or _CHILD.get() is not frame.owner or frame.guard is not None):
            raise TypeError("Basic LTC frontier needs its actual unpublished lexical frame issuer")
        frame.require()
        self.frame = frame; frame.guard = self
        _ISSUED.add(self)
        # Base construction calls the closed brand via saved-origin capture.
        self.owner, self.step, self.source = frame.owner, step, step.source_token
        self.owner_state = self.owner._canonical_state
        _ORIGINS[self] = frame, self.owner, step, self.source, self.owner_state
        try: super().__init__(_BINDING_KEY, step, self.owner, joined)
        except BaseException:
            # No prepare/retain/admission has run. Unpublish only our own
            # metadata; never forge a closed flag or abandon a saved lease.
            _ORIGINS.pop(self, None); _ISSUED.discard(self)
            if frame.guard is self: frame.guard = None
            raise
    def require(self, owner):
        require_ltc_binding(self)
        if owner is not self.owner: raise RuntimeError("Basic LTC frontier has another original owner")
        self.step.require_binding(self)
        if self.owner._canonical_state is not self.owner_state or self.step.source_token is not self.source:
            raise BasicSourceIntegrityError("Basic LTC frontier lost unchanged original projection source")
        self.frame.require()
    def activity_identity(self, value):
        return activity_binding(value, allow_grad=True)
    def close(self):
        if not self._closed: self.frame.finish_graph(self.step)
        super().close()
        # Only the returned actual close ACK breaks the global origin's
        # value -> frame -> binding-key cycle. Unknown/pending closes retain
        # their original strong custody until this exact continuation retries.
        _ORIGINS.pop(self, None)


class BasicLtcStepBinding(BasicBackwardBinding):
    def __init__(self, key, frame, packet, dt, ordinal):
        if (key is not _KEY or type(frame) is not _Frame or frame not in _FRAMES or _ACTIVE.get() is not frame
                or _CHILD.get() is not frame.origin[1][3]):
            raise TypeError("Basic LTC Euler binding needs its actual lexical five-owner frame")
        frame.require(bytes=True)
        if (type(ordinal) is not int or not 0 <= ordinal < frame.origin[0].solver_steps
                or type(dt) is not float or dt != frame.elapsed / frame.origin[0].solver_steps):
            raise ValueError("Basic LTC Euler callback needs its exact original solver slot/dt")
        self.frame, self.dt, self.ordinal = frame, dt, ordinal
        self.owner, self.step, self.source = frame.origin[1][3], frame.step, frame.step.source_token
        self.owner_state = self.owner._canonical_state
        self.owner_states = tuple((owner, owner._canonical_state) for owner in frame.origin[1])
        frame.physical_bindings.append(self); _ISSUED.add(self)
        _ORIGINS[self] = frame, self.owner, self.step, self.source, self.owner_state, dt, ordinal, self.owner_states
        try: super().__init__(_BINDING_KEY, self.step, self.owner, packet)
        except BaseException:
            _ORIGINS.pop(self, None); _ISSUED.discard(self)
            for index, value in enumerate(frame.physical_bindings):
                if value is self:
                    del frame.physical_bindings[index]
                    break
            raise
    def require(self, owner):
        require_ltc_binding(self)
        if owner is not self.owner: raise RuntimeError("Basic LTC Euler callback has another primary physical owner")
        self.step.require_binding(self)
        if (self.step.source_token is not self.source
                or any(actual._canonical_state is not state for actual, state in self.owner_states)):
            raise BasicSourceIntegrityError("Basic LTC Euler callback lost its unchanged five-owner source")
        self.frame.require()
    def activity_identity(self, value):
        identity = activity_binding(value, allow_grad=True)
        if identity[3] != (self.frame.inputs.shape[0], 4 * self.frame.origin[0].hidden_size) or not value.numel():
            raise ValueError("Basic LTC Euler activity changed its original exact solver axes")
        return identity
    def close(self):
        super().close()
        _ORIGINS.pop(self, None)  # AFTER the actual saved/lease close ACK only.
    def require_read(self, backward):
        from .basic_learning import current_basic_backward_binding
        self.require(self.owner)
        current = current_basic_backward_binding()
        if backward and current is not self or not backward and current is not None:
            raise RuntimeError("Basic LTC coefficient read cannot replay another original callback")
        if not backward and self.forward_complete:
            raise RuntimeError("Basic LTC Euler cannot replay its actual completed forward")
    def stage(self, source, packet, gradient):
        self.require_read(True)
        if type(source) is not _CoefficientRead or source.binding is not self:
            raise TypeError("Basic LTC derivative lacks its actual completed physical adjoint Source")
        previous, self.step._activities = self.step._activities, (packet, gradient)
        before = tuple(self.step.activity_digest(value) for value in self.step._activities)
        try:
            for owner in self.frame.origin[1][3:]:
                if not self.step.parameter_updates_enabled(owner): continue
                for group in range(owner.layout.weights.groups):
                    span = group_bit_span(owner.layout.weights, group)
                    self.step._reserve(ram_bytes=16384, disk_bytes=0)
                    source.require()
                    with self.frame.activity(): value = source.gradient_group(owner, span, self.dt)
                    digest = self.owner._digest(value)
                    fence = _Fence((value,)); fence.enter()
                    try:
                        self.step.controller.basic_groups.stage_group(owner, "weights", group, value)
                        if self.owner._digest(value) != digest:
                            raise BasicSourceIntegrityError("Basic LTC coefficient derivative changed in journal callback")
                    finally: fence.close(); value = None
            if tuple(self.step.activity_digest(value) for value in self.step._activities) != before:
                raise BasicSourceIntegrityError("Basic LTC actual Euler derivative activity changed")
            source.require(); self.require(self.owner)
        finally: self.step._activities = previous


class _Euler(torch.autograd.Function):
    @staticmethod
    def forward(ctx, packet, trigger, binding):
        binding.require_read(False)
        if binding.activity_identity(packet) != binding.input_identity or binding.step.activity_digest(packet) != binding.input_sha:
            raise BasicSourceIntegrityError("Basic LTC Euler forward has another original activity source")
        ctx.binding = binding; ctx.save_for_backward(packet)
        with torch.no_grad(), _CoefficientRead.prepare(binding.frame, packet, binding=binding) as source:
            with binding.frame.activity(): result = source.forward(binding.dt)
        binding.forward_complete = True
        return result
    @staticmethod
    def backward(ctx, gradient):
        if torch.is_grad_enabled(): raise RuntimeError("Basic LTC higher-order Euler autograd is unqualified")
        binding = ctx.binding
        with binding.activate(binding.owner):
            (packet,) = ctx.saved_tensors
            if binding.step.activity_digest(packet) != binding.input_sha:
                raise BasicSourceIntegrityError("Basic LTC restored physical packet differs from actual forward")
            if activity_binding(gradient, allow_grad=True)[3] != (packet.shape[0], binding.frame.origin[0].hidden_size):
                raise ValueError("Basic LTC downstream changed its exact original Euler axes")
            with binding.step._contiguous(gradient) as actual, torch.no_grad():
                with _CoefficientRead.prepare(binding.frame, packet, actual, binding=binding) as source:
                    with binding.frame.activity(): result = source.backward(binding.dt)
                    binding.stage(source, packet, actual)
            binding.backward_complete = True
            return result, None, None


def capture_ltc_guard(step, frame, joined):
    binding = BasicLtcGuardBinding(_KEY, step, frame, joined)
    step.retain_binding(binding); binding.prepare(joined)
    return binding


def ltc_euler_projection(frame, packet, dt, ordinal):
    owner = frame.origin[1][3]
    with frame.child(owner):
        if frame.step is None or not torch.is_grad_enabled():
            with torch.no_grad(), _CoefficientRead.prepare(frame, packet) as source:
                with frame.activity(): return source.forward(dt)
        binding = BasicLtcStepBinding(_KEY, frame, packet, dt, ordinal)
        frame.step.retain_binding(binding); binding.prepare(packet)
        try:
            with frame.step.forward_source(binding, packet), torch.autograd.graph.saved_tensors_hooks(binding.pack, binding.unpack):
                return _Euler.apply(packet, frame.step.autograd_trigger, binding)
        except BaseException:
            frame.failed()
            raise


__all__ = ["BasicLtcGuardBinding", "BasicLtcStepBinding", "require_ltc_binding", "capture_ltc_guard", "ltc_euler_projection"]
