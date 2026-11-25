"""Owned Standard readout staging; no sampler, synthetic logits or cache grant.

The carrier is issued only by the real Standard generation function while its
original NativeForwardRequest is running.  It retains one normalized row under
that runtime's existing resource custody.  Ordinary forwards never enter the
scope and execute the original head expression.
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
import sys
import threading


_CAPTURE = ContextVar("omni_owned_staged_readout", default=None)
STAGED_HOME_TYPES = frozenset({"cpu", "mps", "cuda"})  # CUDA also names ROCm's Torch interface.


class _CustodyRelease:
    def __init__(self): self.custody = None

    def release(self):
        if self.custody is not None:
            self.custody.close()
            self.custody = None


def retained_readout_promise(runtime, size, purpose):
    """Reuse native-storage lifetime accounting over the real custody owner."""
    from .generation_history import _HistoryPromise
    release = _CustodyRelease()
    promise = _HistoryPromise(release)
    try:
        release.custody = runtime._acquire(size, purpose)
        return promise
    except BaseException:
        promise.close()
        raise


def admit_staged_device(decoder, device, size):
    """Keep speculative device scratch under the original working-cache budget."""
    if device.type == "cpu":
        return
    pager = decoder._working_pager()
    if device.type not in STAGED_HOME_TYPES or pager is None or pager.resource_policy.device_resources is None:
        raise ValueError("staged device readout needs its actual device-resource owner")
    pager.admit_compute(max(1, size), "Standard staged readout device scratch", device=device)


def _graph_signature(decoder):
    """Decline custom effects before computing any speculative body work."""
    import torch
    from . import exact_prefix_reuse as pure
    from .native_core_paging import NativeCorePager, _DEFAULT_OUTPUT_OBSERVER, _DEFAULT_OUTPUT_OBSERVER_CODE
    if (torch.is_grad_enabled() or not pure._global_hooks_clear()
            or pure._autocast_active() or not pure._modes_clear()):
        return None
    from .trusted_backend_extensions import current_backend_fingerprint
    if current_backend_fingerprint() is not None: return None
    result = []
    for name, module in decoder.named_modules():
        if (module.training is not False or any(getattr(module, field, {}) for field in
                ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks"))
                or getattr(module, "_compiled_call_impl", None) is not None
                or any(field in vars(module) or not pure.canonical_pure_method(module, field)
                    for field in pure._PURE_METHODS)):
            return None
        pager = getattr(module, "_native_core_pager", None)
        if pager is not None and (type(pager) is not NativeCorePager
                or "observe_output" in vars(pager)
                or NativeCorePager.observe_output is not _DEFAULT_OUTPUT_OBSERVER
                or _DEFAULT_OUTPUT_OBSERVER.__code__ is not _DEFAULT_OUTPUT_OBSERVER_CODE
                or type(getattr(pager, "_observation_requests", None)) is not dict
                or pager._observation_requests):
            return None
        result.append((name, id(module), id(type(module))))
    from .persistent_prefix_reuse import live_pure_controls
    return tuple(result), pure._execution(), live_pure_controls(decoder)


class DeferredReadout:
    """A real computed row, not a tensor of provisional/fabricated logits."""
    __slots__ = ("capture", "normalized", "trial", "guard", "used", "closed")

    def __init__(self, capture, normalized, trial):
        from .standard_regional_tensor_read import _binding
        self.capture, self.normalized, self.trial = capture, normalized, trial
        self.guard, self.used, self.closed = _binding(normalized), False, False
        capture.promise.bind(normalized)

    def require_current(self):
        from .standard_regional_tensor_read import _binding
        capture = self.capture
        capture.require_current()
        if (self.closed or self.used or capture.row is not self
                or self.trial is not capture.activity.pending or self.trial.closed
                or self.trial.committed or self.guard != _binding(self.normalized)):
            raise ValueError("staged readout lost its original unselected native row")
        return self.normalized

    def finish(self):
        """The unchanged head/shape/epilogue, under the real row's frame."""
        import torch
        from .operation_auto_registry import PRIVATE_OPERATION
        from .parameter_diagnostics import native_parameter_read_only
        from .native_core_paging import suppress_native_activity_observation, suppress_router_transmission_observation
        from .residual_loop import layer_loop_scope
        value = self.require_current()
        request = self.capture.request
        if self.capture.stopped is None:
            raise ValueError("staged readout lost its original pure forward Stop scope")
        pager = request.decoder._working_pager()
        scope = pager.activate(self.capture.stopped) if pager is not None else nullcontext()
        token = PRIVATE_OPERATION.set(True)
        try:
            with (torch.no_grad(), native_parameter_read_only(), suppress_native_activity_observation(),
                    suppress_router_transmission_observation(), scope, layer_loop_scope(request.layer_loop)):
                output = request.decoder.language_head(value)[:, -1]
        finally: PRIVATE_OPERATION.reset(token)
        self.require_current()
        self.used = True
        self.close()
        return output

    def close(self):
        if self.closed: return
        self.normalized = None
        self.capture._release()
        self.closed = True

    def __reduce__(self): raise TypeError("native staged readouts are process-local")


class StandardReadoutCapture:
    """One original private forward's explicit, single-use head boundary."""

    def __init__(self, request):
        import torch
        from .generation_forward import NativeForwardRequest
        from .generation_invocation import current_generation_invocation
        from .model import OmniDecoder, PackedAdaptiveBitLinear
        from .standard_regional_generation import invocation_activity
        from .residual_loop import current_layer_loop_policy
        from .expert_activation import _ADDITIONAL_EXPERT_SAMPLING
        if (type(request) is not NativeForwardRequest or request.running or request.done or request.closed
                or request.invocation is not current_generation_invocation()
                or type(request.decoder) is not OmniDecoder or not request.use_cache
                or request.layer_loop is not None or current_layer_loop_policy() is not None
                or _ADDITIONAL_EXPERT_SAMPLING.get() is not None
                or type(request.window) is not torch.Tensor or request.window.device.type not in STAGED_HOME_TYPES
                or request.window.dtype != torch.long or request.window.ndim != 2
                or request.window.shape[0] != 1
                or type(request.decoder.language_head) is not PackedAdaptiveBitLinear):
            raise ValueError("staged readout needs its original supported Standard request")
        activity = invocation_activity(request.decoder)
        if (activity.source is None or activity.source.window is not request.window
                or activity.source.cue is not request.cue or activity.pending is not None
                or activity.history.__dict__.get("_connected_root_binding") is not None):
            raise ValueError("staged readout needs an unstarted standalone Standard source")
        graph = _graph_signature(request.decoder)
        if graph is None or not request.owner_unchanged():
            raise ValueError("staged readout cannot defer unknown native effects")
        self.request, self.activity, self.source, self.graph = request, activity, activity.source, graph
        self.cue, self.cue_sha = request.cue, activity.source.cue_sha
        self.thread, self.row, self.entered, self.closed = threading.get_ident(), None, False, False
        self.stopped = None
        self.promise = None
        width = request.decoder.config.d_model
        admit_staged_device(request.decoder, request.window.device, int(width) * 8)
        self.promise = retained_readout_promise(activity.runtime, 4096 + int(width) * 8,
            "Standard retained normalized readout")

    def require_current(self):
        from .generation_invocation import current_generation_invocation
        from .standard_regional_generation import ACTIVITY_FIELD
        request, activity = self.request, self.activity
        if (self.closed or threading.get_ident() != self.thread
                or current_generation_invocation() is not request.invocation
                or request.invocation.state_for(request.decoder).get(ACTIVITY_FIELD) is not activity
                or activity.closed or activity.source is not self.source or self.source.window is not request.window
                or request.cue is not self.cue or self.source.cue is not self.cue
                or self.source.cue_sha != self.cue_sha
                or not request.owner_unchanged() or _graph_signature(request.decoder) != self.graph):
            raise ValueError("staged readout changed its exact request/source/effect owner")
        activity.source.validate()

    @contextmanager
    def activate(self):
        self.require_current()
        if self.entered or _CAPTURE.get() is not None:
            raise RuntimeError("staged readout capture cannot be reentered or reused")
        if "_native_staged_readout_capture" in vars(self.request):
            raise RuntimeError("staged readout request already has a private execution binding")
        self.entered = True
        token = _CAPTURE.set(self)
        self.request._native_staged_readout_capture = self
        try: yield self
        finally:
            if vars(self.request).get("_native_staged_readout_capture") is self:
                del self.request._native_staged_readout_capture
            _CAPTURE.reset(token)

    def _issue(self, decoder, normalized, trial, caller):
        import torch
        from . import standard_regional_generation as generation
        self.require_current()
        if (caller.f_code is not generation._GENERATION_STEP_CODE
                or caller.f_globals is not vars(generation)
                or caller.f_locals.get("decoder") is not decoder
                or caller.f_locals.get("normalized") is not normalized
                or caller.f_locals.get("trial") is not trial
                or self.row is not None or not self.request.running or self.request.done
                or decoder is not self.request.decoder or trial is not self.activity.pending
                or type(normalized) is not torch.Tensor or normalized.device != self.request.window.device
                or tuple(normalized.shape) != (1, 1, decoder.config.d_model)
                or not normalized.is_contiguous() or normalized.dtype not in (torch.float32, torch.float64)):
            raise ValueError("only the actual native Standard head boundary can issue its deferred row")
        self.row = DeferredReadout(self, normalized, trial)
        return self.row

    def _release(self):
        if self.promise is not None:
            self.promise.close()
            self.promise = None

    def close(self):
        if self.closed: return
        if self.row is not None: self.row.close()
        self._release()
        self.closed = True
        # The carrier points back at this capture, which still names the
        # request's paid input and COW cache. Break that cycle only once
        # retirement has acknowledged; a refused close must be retryable.
        self.row = None

    def __del__(self):
        try: self.close()
        except BaseException: pass

    def __reduce__(self): raise TypeError("native staged readout capture is process-local")


def standard_readout(decoder, normalized, trial):
    capture = _CAPTURE.get()
    if capture is None: return decoder.language_head(normalized)[:, -1]
    return capture._issue(decoder, normalized, trial, sys._getframe(1))


def bind_running_readout(request, capture, stopped):
    from . import generation_forward as forward
    caller = sys._getframe(1)
    if (type(capture) is not StandardReadoutCapture or _CAPTURE.get() is not capture
            or capture.request is not request or not request.running or request.done
            or caller.f_code is not forward._NATIVE_FORWARD_RUN_CODE
            or forward.NativeForwardRequest.run is not forward._NATIVE_FORWARD_RUN
            or caller.f_locals.get("self") is not request or caller.f_locals.get("stopped") is not stopped
            or caller.f_locals.get("recall_wave") is not None
            or not callable(stopped) or capture.stopped is not None):
        raise ValueError("staged readout Stop binding requires its actual original native run")
    capture.stopped = stopped
