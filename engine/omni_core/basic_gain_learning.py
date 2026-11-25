"""Actual Basic scalar/RMS autograd in the existing flat128 Step journal."""
from __future__ import annotations

from contextlib import contextmanager
import threading
import weakref

import torch

from .basic_autograd import BasicBackwardBinding, _capture_saved_origin
from .basic_activity import activity_binding, activity_geometry
from .basic_gain_layout import BasicRmsDeclaration
from .basic_gains import BasicGainReadSource, require_basic_gain
from .basic_packed_owner import _Fence
from .basic_ternary_layout import group_bit_span


_KEY = object()
_BINDINGS = weakref.WeakKeyDictionary()


def require_gain_binding(value, view=None):
    original = _BINDINGS.get(value)
    if (type(value) is not BasicGainBackwardBinding or original is None
            or any(a is not b for a, b in zip((value.step, value.view, value.origin, value.owner,
                value.source, value.owner_state, value.input_identity, value.input_sha), original))
            or view is not None and value.view is not view or require_basic_gain(value.view) is not value.origin):
        raise TypeError("Basic gain callback has no actual forward-issued original role/Step binding")
    return value


class BasicGainBackwardBinding(BasicBackwardBinding):
    def __init__(self, key, step, view, inputs):
        if key is not _KEY: raise TypeError("Basic gain binding has no public/JSON issuer")
        self.step, self.view, self.origin = step, view, require_basic_gain(view)
        self.owner, self.source = self.origin[2][1], step.source_token
        step.require_compute_entry(self.owner)
        self.owner_state = self.owner._canonical_state
        self.input_identity = None if inputs is None else self.activity_identity(inputs)
        self.input_sha = None if inputs is None else step.activity_digest(inputs)
        self.saved, self.forward_complete, self.backward_complete = None, False, False
        self._lease, self._saved_stage_lease, self._prepared = None, None, False
        self._closing, self._closed = False, False
        self.forward_thread, self._active_thread = threading.get_ident(), None
        _BINDINGS[self] = step, view, self.origin, self.owner, self.source, self.owner_state, self.input_identity, self.input_sha
        if inputs is not None: _capture_saved_origin(self, inputs)
    def activity_identity(self, inputs):
        declaration = self.origin[0]
        if type(declaration) is not BasicRmsDeclaration: raise RuntimeError("Basic scalar does not invent input activity")
        activity_geometry(inputs, declaration.dimensions, allow_grad=True)
        if not inputs.numel(): raise ValueError("Basic empty RMS inference is supported; empty learning is unqualified")
        return activity_binding(inputs, allow_grad=True)
    def require(self, owner):
        require_gain_binding(self)
        if owner is not self.owner: raise RuntimeError("Basic gain callback has another original canonical owner")
        self.step.require_binding(self)
        if self.source is not self.step.source_token or self.owner._canonical_state is not self.owner_state:
            raise RuntimeError("Basic gain callback lost unchanged forward weights/source")
    def prepare(self, inputs):
        if inputs is not None: return super().prepare(inputs)
        self.require(self.owner)
        if self._prepared or self._lease is not None: raise RuntimeError("Basic scalar binding cannot admit twice")
        fence = _Fence(tuple(value for _name, value in self.owner._canonical())); fence.enter()
        self.step._admitting = True
        try: self._reserve_ram("_lease", 4096, "Basic original scalar backward binding/source framing")
        finally: self.step._admitting = False; fence.close()
        self.require(self.owner); self._prepared = True
    def require_read(self, backward):
        from .basic_learning import current_basic_backward_binding
        self.require(self.owner)
        current = current_basic_backward_binding()
        if backward and current is not self or not backward and current is not None:
            raise RuntimeError("Basic gain read cannot substitute/replay another original callback")
    @contextmanager
    def downstream(self, value):
        self.require(self.owner)
        if self.input_identity is None:
            if value.ndim != 0 or value.dtype != torch.float32 or value.device.type != "cpu":
                raise ValueError("Basic scalar needs its original scalar F32 downstream")
            yield value
            return
        leading, _samples = activity_geometry(value, self.origin[0].dimensions, allow_grad=True)
        if leading != self.input_identity[3][:-1]: raise ValueError("Basic RMS downstream changed original logical axes")
        with self.step._contiguous(value) as actual: yield actual
    def stage(self, source, inputs, downstream, scalar_factor=None):
        self.require_read(True)
        previous = self.step._activities
        # A scalar-shaped zero-copy view keeps the SAME original storage;
        # Source separately retains/validates the original0D geometry.
        self.step._activities = ((downstream.reshape(1),) if inputs is None else (inputs, downstream))
        before = tuple(self.step.activity_digest(value) for value in self.step._activities)
        try:
            source.require()
            with torch.no_grad():
                factor = None if scalar_factor is None else float(scalar_factor)
                for group in range(self.owner.layout.weights.groups):
                    span = group_bit_span(self.owner.layout.weights, group)
                    self.step._reserve(ram_bytes=16384, disk_bytes=0)
                    gradient = (source.gradient_group(span) if inputs is not None else
                        torch.full((span.trits,), factor, dtype=torch.float32))
                    with source.journal_tile(self, span, gradient):
                        self.step.controller.basic_groups.stage_group(self.owner, "weights", group, gradient)
            if tuple(self.step.activity_digest(value) for value in self.step._activities) != before:
                raise RuntimeError("Basic original gain derivative activity changed while staging")
            source.require(); self.require(self.owner)
        finally: self.step._activities = previous


class _RmsAutograd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, trigger, binding):
        binding.require_read(False)
        if binding.activity_identity(inputs) != binding.input_identity or binding.step.activity_digest(inputs) != binding.input_sha:
            raise RuntimeError("Basic RMS forward changed its actual input source")
        ctx.binding = binding; ctx.save_for_backward(inputs)
        with torch.no_grad(), BasicGainReadSource.prepare(binding.view, inputs, step=binding.step, binding=binding) as source:
            result = source.compute()
        binding.forward_complete = True
        return result
    @staticmethod
    def backward(ctx, gradient):
        if torch.is_grad_enabled(): raise RuntimeError("Basic RMS higher-order autograd is unqualified")
        binding = ctx.binding
        result = None
        try:
            with binding.activate(binding.owner):
                (inputs,) = ctx.saved_tensors
                if binding.step.activity_digest(inputs) != binding.input_sha: raise RuntimeError("Basic RMS saved input changed")
                with binding.downstream(gradient) as actual, torch.no_grad():
                    with BasicGainReadSource.prepare(binding.view, inputs, actual, step=binding.step, binding=binding) as source:
                        result = source.compute()
                        if binding.step.parameter_updates_enabled(binding.owner):
                            binding.stage(source, inputs, actual)
                binding.backward_complete = True
                return result, None, None
        except BaseException:
            result = None  # Unreturned adjoint; its actual storage witness still owns any surviving aliases.
            raise


class _ScalarAutograd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, trigger, binding):
        binding.require_read(False); ctx.binding = binding
        with torch.no_grad(), BasicGainReadSource.prepare(binding.view, step=binding.step, binding=binding) as source:
            result = source.compute()
        binding.forward_complete = True
        return result
    @staticmethod
    def backward(ctx, gradient):
        if torch.is_grad_enabled(): raise RuntimeError("Basic scalar higher-order autograd is unqualified")
        binding = ctx.binding
        with binding.activate(binding.owner), binding.downstream(gradient) as actual, torch.no_grad():
            with BasicGainReadSource.prepare(binding.view, gradient=actual, step=binding.step, binding=binding) as source:
                factor = source.compute()
                if binding.step.parameter_updates_enabled(binding.owner):
                    binding.stage(source, None, actual, factor)
                factor = None
            binding.backward_complete = True
            return None, None


def rms_projection(step, view, inputs):
    if not torch.is_grad_enabled():
        with BasicGainReadSource.prepare(view,inputs,step=step)as source:return source.compute()
    binding = BasicGainBackwardBinding(_KEY, step, view, inputs); step.retain_binding(binding)
    try:
        binding.prepare(inputs)
        with step.forward_source(binding, inputs), torch.autograd.graph.saved_tensors_hooks(binding.pack, binding.unpack):
            return _RmsAutograd.apply(inputs, step.autograd_trigger, binding)
    except BaseException: step.mark_failed(); raise


def scalar_projection(step, view):
    if not torch.is_grad_enabled():
        with BasicGainReadSource.prepare(view,step=step)as source:return source.compute()
    binding = BasicGainBackwardBinding(_KEY, step, view, None); step.retain_binding(binding)
    try:
        binding.prepare(None)
        return _ScalarAutograd.apply(step.autograd_trigger, binding)
    except BaseException: step.mark_failed(); raise


__all__ = ["BasicGainBackwardBinding", "require_gain_binding", "rms_projection", "scalar_projection"]
