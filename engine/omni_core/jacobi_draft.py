"""One private, weight-free Jacobi proposal sweep on Standard's original device."""
from __future__ import annotations

import threading
import traceback


_BYTE_FIRST, _BYTE_END = 3, 259  # UTF-8 byte tokens, not structural tokens.
_MAX_PREFIX = 64  # Optional proposal work, not the target context or reply.


def _literal(token):
    return type(token) is int and _BYTE_FIRST <= token < _BYTE_END


def _stock_stop(stopped, decoder):
    from .reply_execution_planner import ReplyControlFlags
    from .standard_staged_pricing import _Stop

    if type(stopped) is threading.Event:
        return stopped.is_set
    if type(stopped) is not _Stop or type(stopped.event) is not threading.Event:
        return None
    reply = stopped.reply
    if reply is None:
        return stopped.event.is_set
    if (type(reply) is not ReplyControlFlags or reply.brain.decoder is not decoder
            or not reply.current() or type(quiet := reply.session.self_wait_requested) is not threading.Event):
        return None
    return lambda: (stopped.event.is_set() or reply.is_set()
                    or reply.session.self_wait_requested is not quiet or quiet.is_set())


def _argmax_byte(logits, boundary, budget):
    import torch
    from .native_draft_lookup import NATIVE_VOCABULARY
    from .staged_readout import STAGED_HOME_TYPES

    if (type(logits) is not torch.Tensor or logits.device.type not in STAGED_HOME_TYPES
            or tuple(logits.shape) != (1, NATIVE_VOCABULARY) or not logits.is_floating_point()):
        raise ValueError("Jacobi proposal does not have an original native byte readout")
    ids = tuple(token for token in boundary.allowed_token_ids(budget) if _literal(token))
    if not ids:
        return None
    logits = logits[0].index_select(0, torch.tensor(ids, dtype=torch.long, device=logits.device))
    if not bool(torch.isfinite(logits).all()):
        return None
    # Legal IDs are in ascending order; argmax takes the first tied index.
    return ids[int(logits.argmax().item())]


class _Sweep:
    """Own the real scratch, private forward, and append-only cache until close."""

    def __init__(self):
        self.frame = self.request = self.cache = self.rejected_cache = self.promise = None

    def close(self):
        from .generation_history import GenerationHistoryCustodyError

        for name, method in (("request", "close"), ("rejected_cache", "close"), ("cache", "close"),
                ("frame", "close_ultra_activity"), ("promise", "close")):
            value = getattr(self, name)
            if value is not None:
                getattr(value, method)()
                if name == "promise" and value.lease is not None:
                    raise GenerationHistoryCustodyError(value, RuntimeError("private Jacobi window still has a live view"))
                setattr(self, name, None)

    def forward(self, decoder, window, cue, stopped):
        from .generation_forward import NativeForwardRequest
        from .standard_regional_generation import commit_generation_result, invocation_activity

        activity = invocation_activity(decoder)
        activity.prepare(window, generated_length=int(window.shape[1]), cue=cue)
        previous = self.cache
        self.request = NativeForwardRequest(decoder, window, cue, previous, use_cache=True)
        self.request.run(stopped)
        logits, cache, state = self.request.take()
        if (cache is None or cache.length != window.shape[1] or cache.signature != self.request.signature
                or previous is not None and (cache.workspace is not previous.workspace
                    or cache.attention is not previous.attention)):
            if cache is not previous:
                self.rejected_cache = cache
            raise ValueError("private Jacobi target changed its append-only frontier")
        self.cache = cache
        self.request.close()
        self.request = None
        # This commits only the private frame, so the second row has its
        # genuine predecessor's recurrent history, not the revised guess.
        commit_generation_result(state)
        return logits


def jacobi_lookup_path(request, seed, *, boundary, remaining_tokens, stopped):
    """Refine two old guesses once, never run or sample the caller's request.

    The rows read P and P+seed[0], even when argmax(P) changes the first
    token. The pair is proposal data only; stock verification still decides
    every token. Invoke outside an outer TorchDispatch source fence.
    """
    import torch
    from .expert_activation import _ADDITIONAL_EXPERT_SAMPLING
    from .generation_forward import NativeForwardRequest
    from .generation_invocation import GenerationInvocation, current_generation_invocation
    from .model import OmniDecoder
    from .native_core_paging import suppress_router_transmission_observation
    from .native_draft_lookup import _walk_text_lookup, text_lookup_frontier
    from .offload import NeuralStateResourcePause
    from .residual_loop import current_layer_loop_policy
    from .staged_readout import STAGED_HOME_TYPES, _graph_signature, admit_staged_device, retained_readout_promise
    from .standard_regional_generation import ACTIVITY_FIELD, StandardGenerationActivity, invocation_activity
    from .standard_regional_tensor_read import standard_source_read_fence
    from .utf8_text_boundary import Utf8TextBoundary
    from .working_attention_paging import WorkingAttentionCancelled

    if (type(request) is not NativeForwardRequest or request.cache is not None or request.running
            or request.done or request.closed or type(request.invocation) is not GenerationInvocation
            or request.invocation is not current_generation_invocation()
            or not request.use_cache or request.layer_loop is not None or current_layer_loop_policy() is not None
            or request.prefix_coordinates not in (None, (0, 0, None)) or _ADDITIONAL_EXPERT_SAMPLING.get() is not None
            or type(seed) is not tuple or len(seed) != 2 or not all(_literal(token) for token in seed)
            or remaining_tokens is not None and (type(remaining_tokens) is not int or remaining_tokens < 2)):
        return ()
    decoder, window, cue, origin = request.decoder, request.window, request.cue, request.invocation
    if (type(decoder) is not OmniDecoder or "standard_regional" not in decoder._modules
            or type(window) is not torch.Tensor or window.device.type not in STAGED_HOME_TYPES or window.dtype != torch.long
            or not window.is_contiguous() or window.ndim != 2 or window.shape[0] != 1
            or not 3 <= window.shape[1] <= _MAX_PREFIX or window.shape[1] + 2 > decoder.config.max_seq_len
            or decoder.language_head.out_features != 261):
        return ()
    live_activity = origin.state_for(decoder).get(ACTIVITY_FIELD)
    if (type(live_activity) is not StandardGenerationActivity or live_activity.closed or live_activity.root() is not decoder
            or live_activity.binding is not None or live_activity.cycle or live_activity.pending is not None
            or live_activity.history._root is not None or live_activity.source is None):
        return ()
    source = live_activity.source
    if (source.window is not window or source.cue is not cue or source.generated_length != window.shape[1]
            or source.window_start or source.exact_count or source.exact_binding is not None):
        return ()
    stop_probe = _stock_stop(stopped, decoder)
    if stop_probe is None:
        return ()
    scratch = Utf8TextBoundary()
    frontier = text_lookup_frontier(scratch if boundary is None else boundary)
    budget = 4 if remaining_tokens is None else remaining_tokens
    if frontier is None or frontier[3] or _walk_text_lookup((seed,), frontier, budget) != seed:
        return ()
    graph = _graph_signature(decoder)
    if graph is None:
        return ()

    def require_current(*, check_graph=True):
        if stop_probe():
            raise InterruptedError("Standard Jacobi proposal stopped")
        if (current_generation_invocation() is not origin or request.window is not window or request.cue is not cue
                or request.cache is not None or request.running or request.done or request.closed
                or origin.state_for(decoder).get(ACTIVITY_FIELD) is not live_activity or live_activity.closed
                or live_activity.source is not source or live_activity.pending is not None or live_activity.cycle
                or live_activity.history._root is not None
                or boundary is not None and text_lookup_frontier(boundary) != frontier
                or not request.owner_unchanged() or check_graph and _graph_signature(decoder) != graph):
            raise ValueError("Jacobi proposal lost its original source or output frontier")
        source.validate()

    sweep = _Sweep()
    failure = None
    try:
        try:
            require_current()
            with standard_source_read_fence((window,) if cue is None else (window, cue)):
                admit_staged_device(decoder, window.device, (window.numel() + 1) * window.element_size() + 8192)
                sweep.promise = retained_readout_promise(live_activity.runtime,
                    65536 + (window.numel() + 1) * window.element_size() + 512 * len(origin.owners),
                    "Standard private Jacobi proposal scratch")
                require_current(check_graph=False)
                next_window = window.new_empty((1, window.shape[1] + 1))
                sweep.promise.bind(next_window)
                next_window[:, :-1].copy_(window)
                next_window[0, -1] = seed[0]
            # Only a pristine Standard activity is eligible. Start an
            # equivalent empty frame, without cloning unrelated live results
            # or forking an original source we are about to replace.
            sweep.frame = GenerationInvocation(((origin.names[key], owner) for key, owner in origin.owners.items()),
                restored={name: {} for name in origin.names.values()})
            with sweep.frame.activate():
                invocation_activity(decoder)
            sweep.frame.inherit_best_work_branch_from(origin, decoder)
            require_current()
            scratch.remaining, scratch.minimum, scratch.maximum, scratch.ended = frontier
            with sweep.frame.activate(), suppress_router_transmission_observation():
                first = _argmax_byte(sweep.forward(decoder, next_window[:, :-1], cue, stop_probe), scratch, budget)
            require_current()
            scratch.accept(seed[0])  # The OLD first guess, not `first`.
            with sweep.frame.activate(), suppress_router_transmission_observation():
                second = _argmax_byte(sweep.forward(decoder, next_window, cue, stop_probe), scratch, budget - 1)
            require_current()
        except BaseException as error:
            failure = error
            if isinstance(error, (InterruptedError, WorkingAttentionCancelled, ValueError, NeuralStateResourcePause)):
                # Keep the typed error and traceback locations, not tensor
                # views held by unwound private forward stack frames. Those
                # views would otherwise keep the live scratch lease charged
                # after an ordinary refusal returns to the stock decoder.
                traceback.clear_frames(error.__traceback__)
            raise
        finally:
            # Drop our last window reference before testing native retirement.
            # The private owners below drop any remaining views before the
            # scratch promise is closed.
            next_window = None
            try:
                sweep.close()
            except BaseException as cleanup:
                primary = failure if isinstance(failure, (InterruptedError, WorkingAttentionCancelled)) else cleanup
                primary.jacobi_retirement_owner = sweep
                primary.staged_retirement_owner = sweep  # Existing pricing must not swallow a live owner.
                if primary is not cleanup:
                    primary.cleanup_error = cleanup
                    raise primary from cleanup
                raise
        require_current()
    except (ValueError, NeuralStateResourcePause) as refusal:
        if any(getattr(refusal, name, None) is not None for name in (
                "retirement_owner", "staged_retirement_owner", "cleanup_retirement_owner")):
            raise
        return ()
    proposal = (first, second)
    return proposal if all(_literal(token) for token in proposal) and _walk_text_lookup((proposal,), frontier, budget) == proposal else ()
