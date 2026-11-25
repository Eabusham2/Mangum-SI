"""Request-issued one-token PURE feature data, never neural trial authority.

Only existing workspace/transformer operations are prepared. Every real target
still runs its expert/regional transition, original commit and sampler. These
capsules have no persistent format and are not selected by ordinary generation.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import json
import sys
import threading
import types
import weakref

from . import exact_prefix_reuse as common
from .cached_activity_snapshot import fork_decoder_cache
from .connected_prefix_bank import StageOps as _PureCacheProof
from .generation_history import _HistoryPromise
from .prefix_feature_bank import _digest
from .working_attention_paging import PagedTensorSequence, SavedActivityTensor


_PREPARING = ContextVar("omni_data_only_pure_delta_preparation", default=None)
_CONSUMING = ContextVar("omni_data_only_pure_delta_consumption", default=None)
_LOCAL_PINS, _LOCAL_CODES, _LOCAL_CLASSES = (), (), ()


class PureWorkingState:
    """Only pure cache data; deliberately no neural_state/hidden_sum fields."""
    def __init__(self, length, signature, workspace, attention, memory_hidden):
        self.length, self.signature = length, signature
        self.workspace, self.attention, self.memory_hidden = workspace, attention, memory_hidden
        self.closed = False
    def close(self):
        if self.closed: return
        for value in self.workspace: value.close()
        for value in self.attention: value.close()
        self.closed = True
    def __reduce__(self): raise TypeError("pure deltas are not persistent prefill records")


class _PromiseRelease:
    def __init__(self, promise): self.promise, self.unbound = promise, None
    def bind(self, value):
        self.unbound = value
        self.promise.bind(value)
        self.unbound = None
    def release(self):
        # A failed weak-proof bind must not credit a Tensor still retained by
        # its failing frame. This already-owned holder keeps it until retry.
        if self.unbound is not None:
            self.promise.bind(self.unbound)
            self.unbound = None
        self.promise.close()
    def close(self): self.release()


class PureDeltaCleanupError(RuntimeError):
    def __init__(self, owner):
        super().__init__("pure delta retains its actual resource custody for cleanup retry")
        self.retirement_owner = owner


def _preserve_cleanup_stop(active, error, owner):
    """Keep actual cancellation and the failed aggregate's retry custody."""
    stopped = active if isinstance(active, InterruptedError) else error if isinstance(error, InterruptedError) else None
    if stopped is None: return
    try:
        if error is not stopped: stopped.cleanup_error = error
        stopped.retirement_owner = owner
    except BaseException: pass  # Annotation cannot replace the actual Stop.
    if error is stopped: raise stopped
    raise stopped from error


class _RetainedPureRow:
    """One original frontend result, with its actual native storage custody.

    This request-local DATA owner is admitted before frontend allocation. It
    never saves pages, restores an image or issues target/trial authority.
    Ordinary expert/regional consumers read these inputs and create their own
    residuals; their selected-action snapshots retain their own clones.
    """
    def __init__(self):
        self.owner = _PromiseRelease(_HistoryPromise(None))
        self.policy = self.width = self.capacity = self.position = None
        self.values = self.pending = self.bindings = self.digests = None
        self.closed = False
    def admit(self, policy, width):
        if self.closed or self.policy is not None or type(width) is not int or width < 1:
            raise ValueError("pure frontend row needs its original bounded native width")
        self.policy, self.width, self.capacity = policy, width, 2 * width * 8
        # Two float64 one-token storages are the retained upper bound. Full
        # native extents, not merely logical slices, must fit this promise.
        # The remaining envelope owns bounded digest copies and metadata;
        # it stays charged until the LAST native storage view is gone.
        self.owner.promise.lease = policy.reserve_ram(40960 + self.capacity, "pure delta retained frontend row")
    def capture(self, position, hidden, context):
        import torch
        from .standard_regional_tensor_read import _binding
        values = (hidden, context)
        if (self.closed or self.policy is None or self.owner.promise.lease is None or self.values is not None
                or any(type(value) is not torch.Tensor for value in values)):
            raise ValueError("pure frontend row has a retired/foreign native storage owner")
        # Already computed original outputs remain covered even when a later
        # extent/shape proof fails and its traceback retains their storages.
        # Binding establishes lifetime custody, NOT acceptance of the bytes.
        self.values = self.pending = values
        for value in values: self.owner.bind(value)
        self.pending = None
        if (type(position) is not int or position < 0
                or any(value.device.type != "cpu"
                    or tuple(value.shape) != (1, 1, self.width) or not value.is_floating_point()
                    or not value.is_contiguous() for value in values)
                or hidden.dtype != context.dtype):
            raise ValueError("pure frontend row changed its exact native shape/dtype/storage")
        bindings = tuple(_binding(value) for value in values)
        extents = {binding[1]: binding[2] for binding in bindings}
        if sum(extents.values()) > self.capacity:
            raise ValueError("pure frontend native storage exceeds its already admitted retained extent")
        self.position = position
        self.bindings = bindings
        self.digests = tuple(_digest(value) for value in values)
        self.proof()
    def proof(self):
        from .standard_regional_tensor_read import _binding
        if self.closed or self.values is None or self.bindings is None or self.digests is None:
            raise ValueError("pure frontend row is incomplete or retired")
        if (tuple(_binding(value) for value in self.values) != self.bindings
                or tuple(_digest(value) for value in self.values) != self.digests
                or tuple(_binding(value) for value in self.values) != self.bindings):
            raise ValueError("pure frontend row native bindings/bytes changed")
        return id(self), id(self.policy), self.position, 1, self.bindings, self.digests
    def close(self):
        if self.closed: return
        active = sys.exc_info()[1]  # Capture BEFORE a cleanup exception exists.
        try:
            # If any bind failed, custody includes ALL computed values,
            # including those after it. Bind every one before dropping them.
            if self.pending is not None:
                for value in self.pending: self.owner.bind(value)
                self.pending = None
            self.values = None
            self.owner.release()
            self.closed = True
        except BaseException as error:
            _preserve_cleanup_stop(active, error, self)
            raise
    def __reduce__(self): raise TypeError("pure frontend rows are request-local DATA, not saved prefill records")


def _codes():
    from . import generation_forward as forward, standard_regional_generation as generation
    if (generation.generation_step is not generation._GENERATION_STEP
            or generation.generation_step.__code__ is not generation._GENERATION_STEP_CODE): return None
    if any(globals().get(name) is not cls for name, cls in _LOCAL_CLASSES): return None
    for owner, name, function, code, wrapped, expected in _LOCAL_PINS:
        actual = globals().get(name) if owner is None else vars(owner).get(name)
        if actual is not function or function.__code__ is not code or getattr(function, "__wrapped__", None) is not wrapped:
            return None
        state = common._callable_state(function)
        if len(state) != len(expected): return None
        for old, current in zip(expected, state):
            if (old[0]() is not current[0]() or old[1] is not current[1] or old[2:4] != current[2:4]
                    or len(old[4]) != len(current[4])): return None
            for left, right in zip(old[4], current[4]):
                if (left[0] != right[0] or (left[1] != right[1] if left[0] == "literal"
                        else left[1]() is None or left[1]() is not right[1]())): return None
    roots = (generation.generation_step.__code__, forward.NativeForwardRequest.prepare_pure_delta.__code__)
    event, pending = {}, [common._EVENT_IS_SET_CODE]
    while pending:
        code = pending.pop()
        if id(code) in event: continue
        event[id(code)] = code
        pending.extend(value for value in code.co_consts if type(value) is types.CodeType)
    return _LOCAL_CODES + roots + tuple(event.values()) + tuple(value for value in generation.generation_step.__code__.co_consts if type(value) is types.CodeType)


def _callbacks_clear():
    from .execution_instrumentation import python_callbacks_clear
    codes = _codes()
    return codes is not None and python_callbacks_clear(codes)


def _stop_probe(stopped):
    return (type(stopped) is types.MethodType and type(stopped.__self__) is common._EVENT_TYPE
        and stopped.__func__ is common._EVENT_IS_SET and stopped.__func__.__code__ is common._EVENT_IS_SET_CODE
        and common._EVENT_TYPE.__getattribute__ is common._EVENT_GETATTRIBUTE
        and type(stopped.__self__.__dict__.get("_flag")) is bool)


def _event_stopped(stopped):
    if not _callbacks_clear() or not _stop_probe(stopped):
        raise ValueError("pure delta Stop observer has unqualified callbacks")
    return stopped()


def _controls(decoder, pager, policy, code_owner):
    from . import prefix_feature_bank as features
    if (not common._modes_clear() or common._autocast_active() or not common._global_hooks_clear()
            or not _callbacks_clear()): raise ValueError("pure delta has unqualified callbacks/operators")
    # This existing declaration imports permitted operator definitions. Do it
    # before the FIRST code-closure capture, not after capturing a smaller
    # module inventory and then trying to bless its first-use expansion.
    declared = features._prefix_controls(decoder)
    if declared is None: raise ValueError("pure delta has opaque numerical controls")
    with code_owner.activate(): code = common._code(decoder)
    if code is None: raise ValueError("pure delta has unqualified native code")
    for _name, node in common._prefix_nodes(decoder):
        native = getattr(node, "_native_core_pager", None)
        if native is not None and getattr(native, "_observation_requests", None):
            raise ValueError("pure delta cannot forecast requested native observations")
    manager = getattr(policy, "device_resources", None)
    settings = None if manager is None else manager.settings
    if settings is not None and type(settings) is not dict: raise ValueError("pure delta has opaque allocation controls")
    configured = tuple(getattr(policy, field, None) for field in ("configured_ram_reserve", "configured_disk_reserve",
        "configured_system_ram_share_percent", "hardware_tier", "execution_device", "shared_resource_owner_id",
        "shared_storage_pool_bytes"))
    return (code, declared, common._execution(), id(pager), id(policy), configured,
        json.dumps(settings, sort_keys=True, separators=(",", ":"), allow_nan=False))


class _Resources:
    def __init__(self, pager, policy): self.pager, self.policy, self.pending = pager, policy, []
    def close_pending(self):
        while self.pending:
            self.pending[-1].release()
            self.pending.pop()
    def proof(self, state):
        # This method is a DATA-only byte proof; no connected-origin, input,
        # invocation or neural-state publication capability is borrowed.
        if state.memory_hidden is not None: raise ValueError("initial pure deltas require no cue cache")
        return state.length, state.signature, _PureCacheProof.proof(self, state)
    def fork(self, state):
        import torch
        from .model import _WorkspaceInferenceChunk, _AttentionInferenceCache
        def copy(value):
            if type(value) is not torch.Tensor or value.device.type != "cpu": raise ValueError("pure delta requires original CPU statistics")
            promise = _HistoryPromise(None)
            owner = _PromiseRelease(promise)
            self.pending.append(owner)  # Metadata owner exists before quota/allocation.
            promise.lease = self.policy.reserve_ram(value.numel() * value.element_size(), "pure delta COW statistic")
            try:
                result = value.detach().clone(); owner.bind(result)
                return result, owner
            except BaseException:
                owner.release()
                raise
        return fork_decoder_cache(state,
            activity=lambda value: value.fork() if type(value) in (PagedTensorSequence, SavedActivityTensor) else None,
            tensor=copy, workspace=_WorkspaceInferenceChunk, attention=_AttentionInferenceCache,
            decoder=PureWorkingState, pure_only=True,
            reserve_metadata=lambda size: self.policy.reserve_ram(size, "pure delta COW containers"))


class _Origin(_Resources):
    def __init__(self, request, stopped):
        import torch
        from .generation_forward import NativeForwardRequest
        from .generation_invocation import current_generation_invocation
        from .model import OmniDecoder, _DecoderInferenceCache, decoder_layer_loop_policy
        from .standard_regional_generation import invocation_activity
        from . import prefix_feature_bank as features
        from .residual_loop import current_layer_loop_policy
        from .expert_activation import _ADDITIONAL_EXPERT_SAMPLING
        if (type(request) is not NativeForwardRequest or request.invocation is not current_generation_invocation()
                or request.running or request.done or request.closed or not request.use_cache
                or type(request.decoder) is not OmniDecoder or type(request.cache) is not _DecoderInferenceCache
                or request.cue is not None or request.layer_loop is not None or current_layer_loop_policy() is not None
                or decoder_layer_loop_policy(request.decoder, None) is not None
                or _ADDITIONAL_EXPERT_SAMPLING.get() is not None or not _stop_probe(stopped)
                or type(request.window) is not torch.Tensor or request.window.device.type != "cpu"
                or request.window.dtype != torch.long or request.window.ndim != 2 or request.window.shape[0] != 1
                or request.window.shape[1] != request.cache.length + 1 or request.cache.memory_hidden is not None):
            raise ValueError("pure delta needs an actual cached CPU Standard request")
        from .standard_regional_generation import ACTIVITY_FIELD, StandardGenerationActivity
        decoder = request.decoder
        existing = request.invocation.state_for(decoder).get(ACTIVITY_FIELD)
        if type(existing) is not StandardGenerationActivity:
            raise ValueError("pure delta cannot invent an original generation activity")
        activity = invocation_activity(request.decoder)
        source = activity.source
        if (source is None or source.window is not request.window or activity.pending is not None
                or source.window_start or source.exact_count or source.cue is not None
                or source.generated_length != request.window.shape[1]
                or activity.history.source_frontier != request.cache.length):
            raise ValueError("pure delta cannot shift/admit input or skip an original regional boundary")
        pager = decoder._working_pager()
        if pager is None or pager.compute_device.type != "cpu" or not callable(getattr(pager.resource_policy, "reserve_ram", None)):
            raise ValueError("pure delta needs its original working pager/resource owner")
        super().__init__(pager, pager.resource_policy)
        self.request, self.frame, self.activity, self.source, self.stopped = request, request.invocation, activity, source, stopped
        self.cache = request.cache
        self.code_owner = common.PrefixCodeMetadataOwner(self.policy)
        self.thread, self.revoked, self.capsules = threading.get_ident(), False, weakref.WeakSet()
        try:
            self.controls, self.root_sha = _controls(decoder, pager, self.policy, self.code_owner), features._digest(request.window)
            self.require_prepare()
        except BaseException:
            self.code_owner.close()
            raise
    def require_global(self):
        from . import prefix_feature_bank as features
        from .generation_invocation import current_generation_invocation
        if not common._modes_clear() or not _callbacks_clear(): raise ValueError("pure delta instrumentation changed")
        if _event_stopped(self.stopped): raise InterruptedError("pure delta stopped")
        if (self.revoked or threading.get_ident() != self.thread or current_generation_invocation() is not self.frame
                or not self.request.owner_unchanged()
                or self.request.decoder._working_pager() is not self.pager
                or _controls(self.request.decoder, self.pager, self.policy, self.code_owner) != self.controls
                or features._digest(self.request.window) != self.root_sha):
            raise ValueError("pure delta root/source/control frontier changed")
    def require_prepare(self):
        self.require_global()
        from .standard_regional_generation import ACTIVITY_FIELD
        if (self.request.running or self.request.done or self.request.closed
                or self.frame.state_for(self.request.decoder).get(ACTIVITY_FIELD) is not self.activity
                or self.activity.source is not self.source or self.activity.pending is not None):
            raise ValueError("pure delta preparation crossed its original real source")
        self.source.validate()
    def retire(self):
        self.revoked = True
        for capsule in tuple(self.capsules): capsule.close()
        self.maybe_close_metadata()
    def maybe_close_metadata(self):
        if all(capsule.closed for capsule in self.capsules): self.code_owner.close()


class PureDelta:
    def __init__(self, origin, parent, window, input_promise, before, after, frontend):
        from .prefix_feature_bank import _digest
        self.origin, self.parent, self.window, self.input_promise = origin, parent, window, input_promise
        self.before, self.after, self.frontend = before, after, frontend
        self.window_sha = _digest(window)
        self.after_proof, self.frontend_proof = origin.proof(after.cache), frontend.proof()
        self.consumed = self.closed = self.busy = False
        self.delivered_cache = self.trial = self.selected_root = None
        origin.capsules.add(self)
    @contextmanager
    def replay(self, request):
        from .generation_forward import NativeForwardRequest
        from .generation_invocation import current_generation_invocation
        if (self.closed or self.busy or _CONSUMING.get() is not None or type(request) is not NativeForwardRequest
                or request.invocation is not current_generation_invocation() or request.invocation is not self.origin.frame
                or request.running or request.done or request.closed):
            raise ValueError("pure delta replay has a foreign/active owner")
        self.busy = True
        consumer = _Consumer(self, request)
        token = _CONSUMING.set(consumer)
        request._native_pure_delta_consumer = consumer
        try: yield consumer
        finally:
            if vars(request).get("_native_pure_delta_consumer") is consumer: del request._native_pure_delta_consumer
            _CONSUMING.reset(token)
            self.busy = False
    def close(self):
        active = sys.exc_info()[1]
        if self.closed:
            try: self.origin.maybe_close_metadata()
            except BaseException as error:
                _preserve_cleanup_stop(active, error, self)
                raise
            return
        if self.busy: raise RuntimeError("pure delta must finish its borrow before retirement")
        try:
            self._close_payload()
            self.closed = True
            self.origin.maybe_close_metadata()
        except BaseException as error:
            _preserve_cleanup_stop(active, error, self)
            raise
    def _close_payload(self):
        active = sys.exc_info()[1]
        try:
            if self.frontend is not None: self.frontend.close(); self.frontend = None
            if self.after is not None: self.after.close(); self.after = None
            self.window = None
            if self.input_promise is not None: self.input_promise.close(); self.input_promise = None
        except BaseException as error:
            _preserve_cleanup_stop(active, error, self)
            raise
    def __del__(self):
        try: self.close()
        except BaseException: pass
    def __reduce__(self): raise TypeError("pure delta is request-local DATA, not a saved prefill or trial")


class _Producer:
    def __init__(self, request, stopped, parent, token):
        self.request, self.stopped, self.parent, self.token = request, stopped, parent, token
        self.origin = self.fork = self.frontend = self.window = self.input_promise = None
        self.window_sha, self.before_source, self.raw_before = None, None, ()
        self.active, self.seen, self.issued = False, 0, None
    def prepare(self):
        import torch
        if self.parent is None:
            if self.token is not None: raise ValueError("initial pure delta already owns its actual input token")
            self.origin = _Origin(self.request, self.stopped)
            self.window, before = self.request.window, self.request.cache
        else:
            if (type(self.parent) is not PureDelta or self.parent.closed or self.parent.consumed
                    or self.parent.origin.request is not self.request
                    or type(self.token) is not int or not 0 <= self.token < self.request.decoder.embedding.num_embeddings):
                raise ValueError("pure delta successor requires its direct unconsumed data parent")
            self.origin = self.parent.origin; self.origin.require_prepare()
            if self.parent.after_proof != self.origin.proof(self.parent.after.cache):
                raise ValueError("pure delta parent working data changed")
            if self.parent.window.shape[1] >= self.request.decoder.config.max_seq_len:
                raise ValueError("pure delta does not shift the original context window")
            self.input_promise = _PromiseRelease(_HistoryPromise(None))
            self.input_promise.promise.lease = self.origin.policy.reserve_ram((self.parent.window.numel() + 1) * 8 + 4096,
                "pure proposal-prefix data")
            self.window = torch.cat((self.parent.window, torch.tensor([[self.token]], dtype=torch.long)), dim=1)
            self.input_promise.bind(self.window)
            before = self.parent.after.cache
        self.origin.require_prepare()
        from .prefix_feature_bank import _digest
        self.window_sha, self.before_source = _digest(self.window), before
        self.before = self.origin.proof(before)
        self.fork = self.origin.fork(before)
        self.frontend = _RetainedPureRow()
        self.frontend.admit(self.origin.policy, self.request.decoder.config.d_model)
        if self.origin.proof(self.fork.cache) != self.before or self.origin.proof(before) != self.before:
            raise ValueError("pure delta copied a changed BEFORE working frontier")
        raw = [value for chunk in self.fork.cache.workspace for value in (chunk.queries, chunk.mass, chunk.weighted_values)]
        raw += [value for layer in self.fork.cache.attention for value in (layer.key, layer.value)]
        self.raw_before = tuple((value, _digest(value)) for value in raw if type(value) is torch.Tensor)
        self.origin.require_prepare()
    def require(self):
        from .prefix_feature_bank import _digest
        self.origin.require_prepare()
        if (self.window_sha is not None and _digest(self.window) != self.window_sha
                or any(_digest(value) != expected for value, expected in self.raw_before)):
            raise ValueError("pure delta forecast input/immutable statistic changed")
    def capture(self, position, hidden, context):
        from . import standard_regional_generation as generation
        caller = sys._getframe(1)
        self.require()
        codes = tuple(value for value in generation._GENERATION_STEP_CODE.co_consts
            if type(value) is types.CodeType and value.co_name == "chunks")
        if (not self.active or _PREPARING.get() is not self or not any(caller.f_code is code for code in codes)
                or caller.f_globals is not vars(generation) or caller.f_locals.get("preparation") is not self
                or caller.f_locals.get("hidden") is not hidden or caller.f_locals.get("context") is not context
                or self.seen or position != self.fork.cache.length or hidden.shape[1] != 1):
            raise ValueError("pure delta changed its one-token chronological cut")
        self.frontend.capture(position, hidden, context)
        self.seen += 1
    def complete(self, workspace, attention, memory, signature):
        from . import standard_regional_generation as generation
        caller = sys._getframe(1)
        self.require()
        if (not self.active or _PREPARING.get() is not self or caller.f_code is not generation._GENERATION_STEP_CODE
                or caller.f_globals is not vars(generation) or caller.f_locals.get("preparation") is not self
                or caller.f_locals.get("workspace") is not workspace or caller.f_locals.get("attention") is not attention
                or self.seen != 1 or self.frontend.position != int(self.window.shape[1]) - 1
                or self.origin.proof(self.before_source) != self.before):
            raise ValueError("pure delta has incomplete/unissued pure feature coverage")
        self.frontend.proof()
        self.issued = PureWorkingState(int(self.window.shape[1]), signature, workspace, attention, memory)
        return self.issued
    def close(self):
        if self.active: raise RuntimeError("pure preparation must join before retirement")
        active = sys.exc_info()[1]
        try:
            if self.frontend is not None: self.frontend.close(); self.frontend = None
            if self.fork is not None: self.fork.close(); self.fork = None
            self.window = None
            self.raw_before, self.before_source = (), None
            if self.input_promise is not None: self.input_promise.close(); self.input_promise = None
            if self.origin is not None: self.origin.close_pending()
            if self.origin is not None: self.origin.maybe_close_metadata()
        except BaseException as error:
            _preserve_cleanup_stop(active, error, self)
            raise PureDeltaCleanupError(self) from error
        with self.request._lock:
            if vars(self.request).get("_pure_delta_preparation") is self: del self.request._pure_delta_preparation


def prepare_pure_delta(request, stopped, *, parent=None, token=None):
    from . import generation_forward as forward
    from .offload import NeuralStateResourcePause
    caller = sys._getframe(1)
    if (caller.f_code is not forward._NATIVE_PURE_DELTA_CODE or caller.f_locals.get("self") is not request
            or not _callbacks_clear() or not common._modes_clear() or common._autocast_active()
            or not _stop_probe(stopped)): return None
    if _event_stopped(stopped): raise InterruptedError("pure delta stopped before preparation")
    producer = _Producer(request, stopped, parent, token)
    with request._lock:
        if request.running or request.done or request.closed or vars(request).get("_pure_delta_preparation") is not None: return None
        request._pure_delta_preparation = producer
    try:
        import torch
        from . import standard_regional_generation as generation
        from .operation_auto_registry import PRIVATE_OPERATION
        from .parameter_diagnostics import native_parameter_read_only
        from .native_core_paging import suppress_native_activity_observation
        with request.invocation.activate(), torch.no_grad(), native_parameter_read_only(), suppress_native_activity_observation():
            producer.prepare()
            flag, active = PRIVATE_OPERATION.set(True), _PREPARING.set(producer)
            producer.active = True
            try:
                def forecast_stopped(): return _event_stopped(stopped)
                with producer.origin.pager.activate(forecast_stopped):
                    result = generation.generation_step(request.decoder, producer.window, None, producer.fork.cache)
                if result is not producer.issued: raise ValueError("pure delta lost its original pure-body result")
                producer.fork.cache = result
                producer.require()
                capsule = PureDelta(producer.origin, parent, producer.window, producer.input_promise,
                    producer.before, producer.fork, producer.frontend)
                try:
                    producer.require()
                except BaseException:
                    # Until the final proof, the candidate only borrows
                    # these fields. A raised Stop can keep this frame and
                    # candidate alive; leave the producer sole cleanup owner.
                    capsule.frontend = capsule.after = capsule.window = capsule.input_promise = capsule.parent = None
                    capsule.closed = True
                    raise
                producer.input_promise = producer.fork = producer.frontend = None
                return capsule
            finally:
                producer.active = False
                _PREPARING.reset(active); PRIVATE_OPERATION.reset(flag)
    except InterruptedError: raise
    except (ValueError, MemoryError, OSError, NeuralStateResourcePause): return None
    finally:
        producer.close()
        with request._lock:
            if vars(request).get("_pure_delta_preparation") is producer: del request._pure_delta_preparation


def current_preparation(decoder, window, cue, cache):
    value = _PREPARING.get()
    if value is None: return None
    if (type(value) is not _Producer or not value.active or value.request.decoder is not decoder
            or value.window is not window or cue is not None or value.fork.cache is not cache):
        raise ValueError("pure delta body has a foreign source")
    value.require()
    return value


class _Consumer:
    def __init__(self, capsule, request):
        self.capsule, self.request, self.taken, self.eligible = capsule, request, None, False
    def bind_run(self, request, stopped):
        self.eligible = (request is self.request and _stop_probe(stopped)
            and stopped.__self__ is self.capsule.origin.stopped.__self__)
    def current(self, decoder, window, cue, cache, signature):
        import torch
        from .generation_invocation import current_generation_invocation
        from .generation_forward import NativeForwardRequest
        from .standard_regional_generation import invocation_activity
        from .prefix_feature_bank import _digest
        capsule, request, origin = self.capsule, self.request, self.capsule.origin
        if (not self.eligible or _CONSUMING.get() is not self or capsule.closed or capsule.consumed
                or type(request) is not NativeForwardRequest or not request.running or request.done or request.closed
                or request.invocation is not current_generation_invocation() or request.invocation is not origin.frame
                or request.decoder is not decoder or request.window is not window or request.cache is not cache
                or cue is not None or request.cue is not None or request.signature != signature
                or cache is None or cache.length + 1 != window.shape[1] or cache.memory_hidden is not None
                or type(window) is not torch.Tensor or window.shape != capsule.window.shape
                or _digest(window) != capsule.window_sha or _digest(capsule.window) != capsule.window_sha
                or not torch.equal(window, capsule.window)):
            raise ValueError("pure delta does not match the real target input/cache frontier")
        origin.require_global()
        activity = invocation_activity(decoder)
        source = activity.source
        if (source is None or source.window is not window or source.cue is not None or source.window_start or source.exact_count
                or activity.pending is not None or source.generated_length != window.shape[1]
                or activity.history.source_frontier != cache.length):
            raise ValueError("pure delta cannot replace current actual Standard source/activity")
        source.validate()
        parent = capsule.parent
        if parent is None:
            if request is not origin.request or cache is not origin.cache:
                raise ValueError("initial pure delta crossed its original request/cache")
        elif (parent.closed or not parent.consumed or parent.delivered_cache is not cache
                or parent.trial is None or not parent.trial.committed or not parent.trial.closed
                or parent.trial.owner is not activity.history or activity.history._root is not parent.selected_root):
            raise ValueError("pure delta requires its direct genuinely consumed/committed parent")
        if origin.proof(cache) != capsule.before:
            raise ValueError("pure delta BEFORE workspace/KV bytes changed")
    def resolve(self, decoder, window, cue, cache, signature):
        from .offload import NeuralStateResourcePause
        capsule, origin = self.capsule, self.capsule.origin
        if self.taken is not None: raise RuntimeError("pure delta cannot replay a partially consumed target twice")
        if not self.eligible or not _callbacks_clear():
            self.decline()
            return None
        try:
            self.current(decoder, window, cue, cache, signature)
            if (capsule.after is None or type(capsule.frontend) is not _RetainedPureRow
                    or capsule.after_proof != origin.proof(capsule.after.cache)
                    or capsule.frontend_proof != capsule.frontend.proof()):
                raise ValueError("pure delta saved data was changed")
            if (capsule.frontend.position != cache.length
                    or origin.proof(capsule.after.cache) != capsule.after_proof):
                raise ValueError("pure delta retained row changed its exact one-token cut")
            self.current(decoder, window, cue, cache, signature)
            if capsule.frontend_proof != capsule.frontend.proof():
                raise ValueError("pure delta frontend changed across current-source validation")
            return self.take_frontend()
        except InterruptedError: raise
        except (ValueError, MemoryError, OSError, NeuralStateResourcePause):
            # No ordinary cache has changed, and no expert/trial ran. Retire
            # the optional family before the caller executes its original math.
            origin.revoked = True
        self.decline()
        return None
    def take_frontend(self):
        """Single-use DATA custody move; no trial/result/input grant.

        The full caller above has completed every fallible read and proof.
        Construct the actual holder first. Only then replace existing fields;
        no allocation, callback, release or quota operation separates these
        assignments. The original target input cache is untouched here.
        """
        if self.taken is not None or self.capsule.after is None or self.capsule.frontend is None:
            raise RuntimeError("pure delta AFTER data is already borrowed/transferred")
        result = _TakenDelta(self, self.capsule.after, self.capsule.frontend)
        self.taken = result
        self.capsule.after = None
        self.capsule.frontend = None
        return result
    def decline(self):
        capsule, origin = self.capsule, self.capsule.origin
        origin.revoked = True
        for item in tuple(origin.capsules):
            if item is capsule:
                # This exact owner is borrowed by replay(), not another run.
                item._close_payload()
                item.closed = True
            elif not item.busy: item.close()
        origin.maybe_close_metadata()
    def record(self, result):
        if self.taken is None: return
        capsule, request = self.capsule, self.request
        logits, cache, state = result
        from .standard_regional_generation import invocation_activity
        trial = getattr(state, "_standard_regional_trial", None)
        activity = invocation_activity(request.decoder)
        if (not self.taken.delivered or cache.workspace is not self.taken.workspace
                or cache.attention is not self.taken.attention or activity.pending is not trial
                or trial is None or trial.closed or trial.committed or trial.source is not activity.source):
            raise ValueError("pure delta result is not the genuine current target boundary")
        capsule.consumed, capsule.delivered_cache = True, cache
        capsule.trial, capsule.selected_root = trial, trial.candidate


class _TakenDelta:
    def __init__(self, consumer, after, frontend):
        self.consumer, self.after, self.frontend = consumer, after, frontend
        self.workspace, self.attention = after.cache.workspace, after.cache.attention
        self.row = frontend.values
        self.delivered = False
    def deliver(self, original):
        # All reads/proofs completed before the trial. Retire the previous
        # pure cache only after a complete real target/head result exists.
        original.close()
        self.after.take()
        self.delivered = True
    def close(self):
        active = sys.exc_info()[1]
        try:
            self.row = None
            if self.frontend is not None: self.frontend.close()
            if self.after is not None: self.after.close()
        except BaseException as error:
            _preserve_cleanup_stop(active, error, self)
            raise


def take_cached_delta(decoder, window, cue, cache, signature):
    value = _CONSUMING.get()
    if value is None: return None
    return value.resolve(decoder, window, cue, cache, signature)


def record_delta_result(request, result):
    value = vars(request).get("_native_pure_delta_consumer")
    if type(value) is _Consumer and value.request is request: value.record(result)


def bind_delta_run(request, stopped):
    value = vars(request).get("_native_pure_delta_consumer")
    if type(value) is _Consumer and _CONSUMING.get() is value: value.bind_run(request, stopped)


# Actual definition-boundary code, including contextmanager/nested generators.
# Official callback state is queried afresh; only these static identities are
# retained. No prompt, derived Tensor, invocation or callback-clear result.
_LOCAL_CLASSES = tuple((name, value) for name, value in tuple(globals().items())
    if isinstance(value, type) and value.__module__ == __name__)
_pins, _code_ids = [], {}
for _owner, _namespace in ((None, globals()), *((cls, vars(cls)) for _name, cls in _LOCAL_CLASSES)):
    for _name, _function in tuple(_namespace.items()):
        if (type(_function) is not types.FunctionType
                or _function.__module__ != __name__ and not (_owner is None and _name == "_digest")): continue
        _pins.append((_owner, _name, _function, _function.__code__, getattr(_function, "__wrapped__", None),
            common._callable_state(_function)))
        _pending = [_function.__code__]
        _wrapped = getattr(_function, "__wrapped__", None)
        if type(_wrapped) is types.FunctionType: _pending.append(_wrapped.__code__)
        while _pending:
            _code = _pending.pop()
            if id(_code) in _code_ids: continue
            _code_ids[id(_code)] = _code
            _pending.extend(value for value in _code.co_consts if type(value) is types.CodeType)
_LOCAL_PINS, _LOCAL_CODES = tuple(_pins), tuple(_code_ids.values())
del _pins, _code_ids, _owner, _namespace, _name, _function, _pending, _wrapped, _code
