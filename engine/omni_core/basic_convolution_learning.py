"""Causal convolution dx then flat128 derivatives in the SAME Basic Step.

The binding seals both original canonical owners. Backward computes the true
input adjoint before staging any weight/bias groups; no callback draws RNG,
mutates learned bytes, averages derivatives, creates an optimizer/store or
grants whole-brain coverage. Only the enclosing original Step may publish.
"""
from __future__ import annotations

from contextlib import contextmanager
import threading
from typing import NamedTuple
import weakref

import torch

from .basic_autograd import BasicBackwardBinding, _capture_saved_origin
from .basic_activity import activity_binding
from .basic_convolutions import BasicConvolutionReadSource, require_basic_convolution, convolution_geometry
from .basic_packed_owner import BasicSourceIntegrityError, _Fence
from .basic_ternary_layout import group_bit_span


_KEY = object()
_BINDINGS = weakref.WeakKeyDictionary()


class _BindingOrigin(NamedTuple):
    step: object
    view: object
    origin: object
    owner: object
    source: object
    owner_state: object
    bias_owner: object
    bias_state: object
    input_identity: object
    input_sha: object
    input_shape: object
    output_shape: object


def require_convolution_binding(value, view=None):
    original = _BINDINGS.get(value)
    if (type(value) is not BasicConvolutionBackwardBinding or original is None
            or any(a is not b for a, b in zip((value.step, value.view, value.origin, value.owner,
                value.source, value.owner_state, value.bias_owner, value.bias_state,
                value.input_identity, value.input_sha, value.input_shape, value.output_shape), original))
            or view is not None and value.view is not view
            or require_basic_convolution(value.view) is not value.origin):
        raise TypeError("Basic convolution callback has no actual original forward/role/Step binding")
    return value


class BasicConvolutionBackwardBinding(BasicBackwardBinding):
    def __init__(self, key, step, view, inputs):
        if key is not _KEY:
            raise TypeError("Basic convolution backward has no public/JSON issuer")
        self.step, self.view, self.origin = step, view, require_basic_convolution(view)
        self.owner = self.origin.owner
        self.bias_owner = None if self.origin.bias_origin is None else self.origin.bias_origin[1]
        for owner in (self.owner,) if self.bias_owner is None else (self.owner, self.bias_owner):
            step.require_compute_entry(owner)
        geometry = convolution_geometry(view, inputs, allow_grad=True)
        if not inputs.numel():
            raise ValueError("Basic empty convolution inference is supported; empty causal learning is unqualified")
        self.source, self.owner_state = step.source_token, self.owner._canonical_state
        self.bias_state = None if self.bias_owner is None else self.bias_owner._canonical_state
        self.input_shape = tuple(inputs.shape)
        self.output_shape = (geometry.batch, geometry.declaration.out_channels, *geometry.output_shape)
        self.input_identity, self.input_sha = activity_binding(inputs, allow_grad=True), step.activity_digest(inputs)
        self.saved, self.forward_complete, self.backward_complete = None, False, False
        self._lease, self._saved_stage_lease, self._prepared = None, None, False
        self._closing, self._closed = False, False
        self.forward_thread, self._active_thread = threading.get_ident(), None
        _BINDINGS[self] = _BindingOrigin(step, view, self.origin, self.owner, self.source, self.owner_state,
            self.bias_owner, self.bias_state, self.input_identity, self.input_sha, self.input_shape, self.output_shape)
        _capture_saved_origin(self, inputs)

    def activity_identity(self, inputs):
        geometry = convolution_geometry(self.view, inputs, allow_grad=True)
        if (tuple(inputs.shape) != self.input_shape
                or (geometry.batch, geometry.declaration.out_channels, *geometry.output_shape) != self.output_shape
                or not inputs.numel()):
            raise ValueError("Basic convolution saved activity changed its original logical axes")
        return activity_binding(inputs, allow_grad=True)

    def require(self, owner):
        require_convolution_binding(self)
        if owner is not self.owner:
            raise RuntimeError("Basic convolution callback changed its actual primary weight owner")
        self.step.require_binding(self)
        from .basic_learning import require_basic_learning_step
        if self.bias_owner is not None:
            require_basic_learning_step(self.step, self.bias_owner)
        if (self.source is not self.step.source_token or self.owner._canonical_state is not self.owner_state
                or self.bias_owner is not None and self.bias_owner._canonical_state is not self.bias_state):
            raise RuntimeError("Basic convolution callback lost unchanged original weight/bias/source")

    def require_read(self, backward):
        from .basic_learning import current_basic_backward_binding
        self.require(self.owner)
        current = current_basic_backward_binding()
        if backward and current is not self or not backward and current is not None:
            raise RuntimeError("Basic convolution cannot replay/substitute another original callback")

    @contextmanager
    def downstream(self, gradient):
        self.require(self.owner)
        if activity_binding(gradient, allow_grad=True)[3] != self.output_shape:
            raise ValueError("Basic convolution downstream changed its exact original output axes")
        with self.step._contiguous(gradient) as actual:
            yield actual

    def stage(self, source, inputs, gradient):
        self.require_read(True)
        if type(source) is not BasicConvolutionReadSource or source.binding is not self:
            raise TypeError("Basic convolution derivative has another actual completed dx Source")
        previous, self.step._activities = self.step._activities, (inputs, gradient)
        before = tuple(self.step.activity_digest(value) for value in self.step._activities)
        try:
            source.require()
            with torch.no_grad():
                for owner in (self.owner,) if self.bias_owner is None else (self.owner, self.bias_owner):
                    if not self.step.parameter_updates_enabled(owner): continue
                    for group in range(owner.layout.weights.groups):
                        span = group_bit_span(owner.layout.weights, group)
                        self.step._reserve(ram_bytes=16384, disk_bytes=0)
                        source.require()
                        tile = source.gradient_group(span) if owner is self.owner else source.bias_gradient_group(span)
                        tile_before = self.owner._digest(tile)
                        fence = _Fence((tile,)); fence.enter()
                        try:
                            self.step.controller.basic_groups.stage_group(owner, "weights", group, tile)
                            if self.owner._digest(tile) != tile_before:
                                raise BasicSourceIntegrityError("Basic convolution exact derivative tile changed in journal callback")
                        finally:
                            fence.close(); tile = None
                if tuple(self.step.activity_digest(value) for value in self.step._activities) != before:
                    raise BasicSourceIntegrityError("Basic convolution original derivative activity changed during staging")
                source.require(); self.require(self.owner)
        finally:
            self.step._activities = previous


class _ConvolutionAutograd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, trigger, binding):
        binding.require_read(False)
        if binding.activity_identity(inputs) != binding.input_identity or binding.step.activity_digest(inputs) != binding.input_sha:
            raise BasicSourceIntegrityError("Basic convolution actual forward input source changed")
        ctx.binding = binding
        ctx.save_for_backward(inputs)
        with torch.no_grad(), BasicConvolutionReadSource.prepare(binding.view, inputs, step=binding.step, binding=binding) as source:
            result = source.compute()
        binding.forward_complete = True
        return result

    @staticmethod
    def backward(ctx, gradient):
        if torch.is_grad_enabled():
            raise RuntimeError("Basic convolution higher-order autograd is unqualified")
        binding = ctx.binding
        with binding.activate(binding.owner):
            (inputs,) = ctx.saved_tensors
            if binding.step.activity_digest(inputs) != binding.input_sha:
                raise BasicSourceIntegrityError("Basic convolution restored input differs from original forward")
            with binding.downstream(gradient) as actual, torch.no_grad():
                with BasicConvolutionReadSource.prepare(binding.view, inputs, actual, step=binding.step, binding=binding) as source:
                    result = source.compute()  # ORIGINAL unchanged-weight dx, BEFORE any staging.
                    binding.stage(source, inputs, actual)
            binding.backward_complete = True
            return result, None, None


def convolution_projection(step, view, inputs):
    if not torch.is_grad_enabled():
        with BasicConvolutionReadSource.prepare(view,inputs,step=step)as source:return source.compute()
    binding = BasicConvolutionBackwardBinding(_KEY, step, view, inputs)
    step.retain_binding(binding)
    try:
        binding.prepare(inputs)
        with step.forward_source(binding, inputs), torch.autograd.graph.saved_tensors_hooks(binding.pack, binding.unpack):
            return _ConvolutionAutograd.apply(inputs, step.autograd_trigger, binding)
    except BaseException:
        step.mark_failed()
        raise


__all__ = ["BasicConvolutionBackwardBinding", "require_convolution_binding", "convolution_projection"]
