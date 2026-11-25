"""First-layer integer QKV batching over independent Standard cache forks."""
from contextlib import contextmanager, nullcontext


def batched_tree_available(request):
    import torch
    from .generation_forward import NativeForwardRequest
    from .model import DecoderBlock, OmniDecoder, PackedAdaptiveBitLinear, RMSNorm, CausalSelfAttention
    from .residual_loop import current_layer_loop_policy, decoder_layer_loop_policy
    from .staged_readout import STAGED_HOME_TYPES, _graph_signature
    if (type(request) is not NativeForwardRequest or type(request.decoder) is not OmniDecoder
            or not request.use_cache or request.layer_loop is not None
            or type(request.window) is not torch.Tensor or request.window.device.type not in STAGED_HOME_TYPES
            or request.window.dtype != torch.long or request.window.ndim != 2 or request.window.shape[0] != 1
            or request.prefix_coordinates not in (None, (0, 0, None))):
        return False
    decoder = request.decoder
    if (not decoder.blocks or current_layer_loop_policy() is not None
            or decoder_layer_loop_policy(decoder, None) is not None or _graph_signature(decoder) is None):
        return False
    block = decoder.blocks[0]
    return (type(block) is DecoderBlock and type(block.attention_norm) is RMSNorm
            and type(block.attention) is CausalSelfAttention
            and type(block.attention.qkv) is PackedAdaptiveBitLinear)


class _SiblingFrontend:
    """A private one-token workspace append, consumed by the original forward."""

    def __init__(self, request, graph):
        self.request, self.cache, self.graph = request, request.cache, graph
        self.activity = self.source = self.hidden = self.normalized = self.promise = None
        self.bindings, self.used = None, False
        self.stopped = None

    @property
    def capture(self):
        return self  # Same prepared packed-row interface as the head.

    def _require(self):
        from .generation_invocation import current_generation_invocation
        from .model import _DecoderInferenceCache
        from .staged_readout import _graph_signature
        from .standard_regional_generation import ACTIVITY_FIELD
        request, cache = self.request, self.cache
        if (type(cache) is not _DecoderInferenceCache or request.cache is not cache
                or cache.signature != request.signature or cache.length + 1 != request.window.shape[1]
                or current_generation_invocation() is not request.invocation
                or request.invocation.state_for(request.decoder).get(ACTIVITY_FIELD) is not self.activity
                or self.activity.closed or self.activity.source is not self.source
                or self.source.window is not request.window or self.source.cue is not request.cue
                or not request.owner_unchanged() or _graph_signature(request.decoder) != self.graph):
            raise ValueError("staged sibling lost its exact QKV input owner")
        self.source.validate()

    def prepare(self, stopped):
        import torch
        from .native_core_paging import suppress_native_activity_observation, suppress_router_transmission_observation
        from .operation_auto_registry import PRIVATE_OPERATION
        from .parameter_diagnostics import native_parameter_read_only
        from .residual_loop import layer_loop_scope
        from .staged_readout import retained_readout_promise
        from .standard_regional_generation import _standard_frontend, invocation_activity
        from .standard_regional_tensor_read import _binding
        request, cache = self.request, self.cache
        decoder = request.decoder
        pager = decoder._working_pager()
        self.stopped = stopped
        with request.invocation.activate(), torch.no_grad(), layer_loop_scope(None):
            self.activity = invocation_activity(decoder)
            self.source = self.activity.source
            if self.source is None or not batched_tree_available(request):
                raise ValueError("staged sibling is not eligible for packed QKV batching")
            self._require()
            self.promise = retained_readout_promise(self.activity.runtime, 8192 + decoder.config.d_model * 16,
                "Standard staged QKV sibling frontend")
            self._require()
            if stopped(): raise InterruptedError("Standard staged QKV stopped before sibling frontend")
            token = PRIVATE_OPERATION.set(True)
            try:
                with (native_parameter_read_only(), suppress_native_activity_observation(),
                        suppress_router_transmission_observation(), pager.activate(stopped) if pager is not None else nullcontext()):
                    if pager is not None:
                        pager.admit_compute(decoder._prefill_block_bytes(1, 1),
                            "Standard streamed regional prefill block", device=request.window.device)
                    self.hidden = _standard_frontend(decoder, request.window[:, -1:], cache.workspace,
                        cache.memory_hidden, False)
                    self.promise.bind(self.hidden)
                    self.normalized = decoder.blocks[0].attention_norm(self.hidden)
                    self.promise.bind(self.normalized)
            finally:
                PRIVATE_OPERATION.reset(token)
            self.bindings = _binding(self.hidden), _binding(self.normalized)
            self.require_current()

    def require_current(self):
        from .standard_regional_tensor_read import _binding
        self._require()
        if self.bindings != (_binding(self.hidden), _binding(self.normalized)):
            raise ValueError("staged sibling frontend changed before its original-shaped QKV")
        return self.normalized

    @contextmanager
    def activate(self):
        from .standard_regional_generation import _STAGED_QKV_FRONTEND
        if self.used or _STAGED_QKV_FRONTEND.get() is not None:
            raise ValueError("staged sibling frontend may be consumed only once")
        token = _STAGED_QKV_FRONTEND.set(self)
        try:
            yield
        finally:
            _STAGED_QKV_FRONTEND.reset(token)

    def take(self, decoder, window, cue, cache, workspace, position, first):
        if (self.used or first or decoder is not self.request.decoder or window is not self.request.window
                or cue is not self.request.cue or cache is not self.cache or workspace is not cache.workspace
                or position != cache.length):
            raise ValueError("staged sibling can only replace its own cached frontend")
        self.require_current()
        self.used = True
        return self.hidden

    def close(self):
        self.hidden = self.normalized = None
        if self.promise is not None:
            self.promise.close()
            self.promise = None
