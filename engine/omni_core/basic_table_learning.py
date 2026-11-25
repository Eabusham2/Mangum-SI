"""Causal TABLE bindings in the SAME Basic flat128 derivative journal.

Gather backward teaches only selected canonical cells (repeated IDs sum;
fixed padding never learns). Score backward returns ONLY activity adjoints:
it does not turn a nearest/softmax activity target into a table update. All
canonical writes/private RNG still belong to the actual complete Basic Step
and its pre-issued beforeimages; this module publishes no Root fate.
"""
from __future__ import annotations

from contextlib import contextmanager
import threading
import weakref

import torch

from .basic_autograd import BasicBackwardBinding, _capture_saved_origin
from .basic_activity import activity_binding, activity_geometry, indices_binding
from .basic_packed_owner import _Fence
from .basic_tables import BasicTableReadSource, require_basic_table
from .basic_ternary_layout import group_bit_span


_KEY = object()
_BINDINGS = weakref.WeakKeyDictionary()


def require_table_binding(value, view=None):
    original = _BINDINGS.get(value)
    if (type(value) is not BasicTableBackwardBinding or original is None
            or any(current is not expected for current, expected in zip((value.step, value.view, value.origin,
                value.owner, value.source, value.owner_state, value.operation, value.input_identity, value.input_sha), original))
            or view is not None and value.view is not view
            or require_basic_table(value.view) is not value.origin):
        raise TypeError("Basic TABLE callback has no actual original privately issued view/role binding")
    return value


class BasicTableBackwardBinding(BasicBackwardBinding):
    """Closed table specialization of the existing saved-activity lifecycle."""
    def __init__(self, key, step, view, inputs, operation):
        if key is not _KEY or operation not in ("gather", "scores"):
            raise TypeError("Basic table binding has no public issuer")
        origin = require_basic_table(view)
        owner = origin[1]
        step.require_compute_entry(owner)
        self.step, self.view, self.origin, self.owner = step, view, origin, owner
        self.source, self.owner_state, self.operation = step.source_token, owner._canonical_state, operation
        self.input_identity, self.input_sha = self.activity_identity(inputs), step.activity_digest(inputs)
        self.saved, self.forward_complete, self.backward_complete = None, False, False
        self._lease, self._saved_stage_lease, self._prepared = None, None, False
        self._closing, self._closed = False, False
        self.forward_thread, self._active_thread = threading.get_ident(), None
        _BINDINGS[self] = (step, view, origin, owner, self.source, self.owner_state, operation, self.input_identity, self.input_sha)
        _capture_saved_origin(self, inputs)

    def activity_identity(self, inputs):
        if self.operation == "gather":
            identity = indices_binding(inputs)
        else:
            activity_geometry(inputs, self.origin[0].dimensions, allow_grad=True)
            identity = activity_binding(inputs, allow_grad=True)
        if inputs.numel() == 0: raise ValueError("Basic empty TABLE inference is supported; empty learning is not qualified")
        return identity

    def require(self, owner):
        require_table_binding(self)
        if owner is not self.owner: raise RuntimeError("Basic table callback changed its exact owner")
        self.step.require_binding(self)
        if self.step.source_token is not self.source or self.owner._canonical_state is not self.owner_state:
            raise RuntimeError("Basic table callback no longer has its unchanged forward weights/source")

    def require_read(self, operation):
        from .basic_learning import current_basic_backward_binding
        self.require(self.owner)
        current = current_basic_backward_binding()
        if operation == "score-adjoint":
            if self.operation != "scores" or current is not self:
                raise RuntimeError("Basic score activity adjoint requires its actual original callback")
        elif operation != self.operation or current is not None:
            raise RuntimeError("Basic table callback cannot replay/substitute another primal operation")

    def native(self, inputs, operation):
        self.require_read(operation)
        with torch.no_grad(), BasicTableReadSource.prepare(self.view, operation, inputs, step=self.step, binding=self) as source:
            return source.compute()

    @contextmanager
    def downstream(self, value):
        self.require(self.owner)
        width = self.origin[0].entries if self.operation == "scores" else self.origin[0].dimensions
        leading, _samples = activity_geometry(value, width, allow_grad=True)
        expected = self.input_identity[3][:-1] if self.operation == "scores" else self.input_identity[3]
        if leading != expected: raise ValueError("Basic table downstream gradient changed its original logical axes")
        with self.step._contiguous(value) as actual: yield actual

    def stage_selected(self, inputs, downstream):
        """Bounded selected-cell scatter, no VxD gradient or one-hot IDs."""
        self.require(self.owner)
        if self.operation != "gather": raise RuntimeError("Basic score backward does not teach canonical table cells")
        if self.step.activity_digest(inputs) != self.input_sha or not inputs.is_contiguous() or not downstream.is_contiguous():
            raise RuntimeError("Basic selected derivative has another actual saved source")
        declaration = self.origin[0]
        samples, width = inputs.numel(), declaration.dimensions
        flat_ids, flat_downstream = inputs.view(-1), downstream.view(samples, width)
        previous, self.step._activities = self.step._activities, (inputs, downstream)
        before = tuple(self.step.activity_digest(value) for value in self.step._activities)
        fence = _Fence(self.step._activities + tuple(value for _name, value in self.owner._canonical()))
        fence.enter()
        try:
            with torch.no_grad():
                for sample in range(samples):
                    selected = int(flat_ids[sample])
                    if not 0 <= selected < declaration.entries: raise IndexError("Basic original selected table ID is out of range")
                    if declaration.padding_index == selected: continue
                    feature = 0
                    while feature < width:
                        logical = (selected * width + feature if declaration.kind == "embedding"
                            else feature * declaration.entries + selected)
                        group = logical // 128
                        span = group_bit_span(self.owner.layout.weights, group)
                        # At most128 F32 cells, under the existing Step window.
                        self.step._reserve(ram_bytes=16384, disk_bytes=0)
                        gradient = torch.zeros((span.trits,), dtype=torch.float32)
                        while feature < width:
                            logical = (selected * width + feature if declaration.kind == "embedding"
                                else feature * declaration.entries + selected)
                            if logical // 128 != group: break
                            gradient[logical - span.logical_start] = flat_downstream[sample, feature]
                            feature += 1
                        self.step.controller.basic_groups.stage_group(self.owner, "weights", group, gradient)
            if tuple(self.step.activity_digest(value) for value in self.step._activities) != before:
                raise RuntimeError("Basic original selected ID/downstream bytes changed while staging")
            self.require(self.owner)
        finally:
            self.step._activities = previous
            fence.close()


class _TableAutograd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, trigger, binding):
        binding.require(binding.owner)
        if binding.activity_identity(inputs) != binding.input_identity or binding.step.activity_digest(inputs) != binding.input_sha:
            raise RuntimeError("Basic TABLE actual forward source changed")
        ctx.binding = binding
        ctx.save_for_backward(inputs)
        result = binding.native(inputs, binding.operation)
        binding.forward_complete = True
        return result

    @staticmethod
    def backward(ctx, downstream):
        if torch.is_grad_enabled(): raise RuntimeError("Basic TABLE higher-order autograd is not qualified")
        binding = ctx.binding
        with binding.activate(binding.owner):
            (inputs,) = ctx.saved_tensors
            if binding.step.activity_digest(inputs) != binding.input_sha:
                raise RuntimeError("Basic TABLE restored backward source differs from actual forward")
            with binding.downstream(downstream) as actual:
                if binding.operation == "scores":
                    result = binding.native(actual, "score-adjoint")
                    # Intentionally no canonical derivative staging here.
                else:
                    if binding.step.parameter_updates_enabled(binding.owner):
                        binding.stage_selected(inputs, actual)
                    result = None
            binding.backward_complete = True
            return result, None, None


def _project(step, view, inputs, operation):
    if not torch.is_grad_enabled():
        with BasicTableReadSource.prepare(view,operation,inputs,step=step)as source:return source.compute()
    binding = BasicTableBackwardBinding(_KEY, step, view, inputs, operation)
    step.retain_binding(binding)
    try:
        binding.prepare(inputs)
        with step.forward_source(binding, inputs), torch.autograd.graph.saved_tensors_hooks(binding.pack, binding.unpack):
            result = _TableAutograd.apply(inputs, step.autograd_trigger, binding)
        step.require_binding(binding)
        return result
    except BaseException:
        step.mark_failed()
        raise


def table_gather_projection(step, view, inputs): return _project(step, view, inputs, "gather")
def table_score_projection(step, view, inputs): return _project(step, view, inputs, "scores")


__all__ = ["BasicTableBackwardBinding", "require_table_binding", "table_gather_projection", "table_score_projection"]
