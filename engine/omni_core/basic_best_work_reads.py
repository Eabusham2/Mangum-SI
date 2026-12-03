"""Joined Basic activity, with all native Sources on their issuing host.

Only the closed original decoder body runs in lanes. A lane can request a
declared operand of its actual decoder, not a callable, another model, or
learning/checkpoint/placement authority. The existing Source computes and
retires on the host before returning the result to that lane.
"""
from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
from threading import Event, Lock, get_ident
from types import MappingProxyType


_LANE = ContextVar("omni_basic_best_work_read_lane", default=None)
_KEY = object()


class BasicJoinedReadUnavailable(ValueError):
    """Only a clean optional comparison may fall back after this refusal."""


def basic_read_cleanup_pending(error):
    # Keep source, native-worker and paging cleanup failures terminal even
    # if an outer Stop/capacity wrapper retained them as a chained cause.
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if any(value is not None and (name.endswith("retirement_owner") or name.endswith("cleanup_error"))
                for name, value in vars(error).items()):
            return True
        error = error.__cause__ or error.__context__
    return False


def host_read(kind, module, *operands):
    lane = _LANE.get()
    return NotImplemented if lane is None else lane.read(kind, module, operands)


@contextmanager
def private_basic_ttt_reads(captured=None):
    from . import basic_query_memory, basic_shared_ttt, basic_ttt_memory
    from .exact_prefix_reuse import without_exact_prefix_authority

    query, memory, shared = captured if captured is not None else (
        basic_query_memory._SCOPE.get(), basic_ttt_memory._CHAT.get(), basic_shared_ttt._READ.get())
    query = None if query is None else replace(query)
    memory = None if memory is None else list(memory)
    query_token = basic_query_memory._SCOPE.set(query)
    memory_token = basic_ttt_memory._CHAT.set(memory)
    shared_token = basic_shared_ttt._READ.set(shared)
    # Both timing references and worker lanes are private forwards, not the
    # owner's live prefix request. Even a declined prefix lookup may update
    # pending delivery, so never carry its copied authority into either.
    try:
        with without_exact_prefix_authority(): yield
    finally:
        basic_shared_ttt._READ.reset(shared_token)
        basic_ttt_memory._CHAT.reset(memory_token)
        basic_query_memory._SCOPE.reset(query_token)


def _cpu(value, dtype):
    import torch
    return (type(value) is torch.Tensor and value.dtype is dtype and value.device.type == "cpu"
            and value.layout is torch.strided and not value.requires_grad and not value.is_inference())


def _decoder_methods_current(decoder):
    from .model import OmniDecoder, _BASIC_BEST_WORK_DECODER_METHODS
    from .connected_regions import ConnectedOmniDecoder
    if type(decoder) is ConnectedOmniDecoder:
        from .basic_connected_best_work import connected_methods_current
        return connected_methods_current(decoder)
    if type(decoder) is not OmniDecoder: return False
    return all(field not in vars(decoder) and getattr(OmniDecoder, field) is original and original.__code__ is code
        for field, original, code in _BASIC_BEST_WORK_DECODER_METHODS)


def _ready(decoder, requests):
    import torch
    from .generation_forward import NativeForwardRequest, _NATIVE_FORWARD_RUN, _NATIVE_FORWARD_RUN_CODE
    from .model import _DecoderInferenceCache
    from .connected_regions import ConnectedOmniDecoder, _ConnectedInferenceCache

    if (len(requests) < 2 or NativeForwardRequest.run is not _NATIVE_FORWARD_RUN
            or _NATIVE_FORWARD_RUN.__code__ is not _NATIVE_FORWARD_RUN_CODE
            or not _decoder_methods_current(decoder)
            or any(type(request) is not NativeForwardRequest for request in requests)):
        return False
    caches = tuple(request.cache for request in requests if request.cache is not None)
    cache_type = _ConnectedInferenceCache if type(decoder) is ConnectedOmniDecoder else _DecoderInferenceCache
    return (len({id(request.invocation) for request in requests}) == len(requests)
        and len({id(cache) for cache in caches}) == len(caches)
        and all(request.decoder is decoder
            and not (request.running or request.done or request.closed)
            and not any(name in vars(request) for name in ("run", "_native_staged_readout_capture", "_native_pure_delta_consumer"))
            and request.layer_loop is None
            and (request.cache is None or request.use_cache and type(request.cache) is cache_type)
            and _cpu(request.window, torch.int64) and request.window.ndim == 2 and request.window.shape[0] == 1
            and request.window.shape[1] >= 1
            and (request.cache is None or request.window.shape[1] == request.cache.length + 1
                and request.signature == request.cache.signature)
            and (request.cue is None or _cpu(request.cue, torch.float32)) for request in requests))


def _frontier(brain, domain, requests, *, seal=True):
    import torch
    from .basic_generation import basic_generation_signature
    from .basic_native_factory import basic_brain_binding
    from .basic_optional_execution import basic_projection_device
    from .best_work_wave import _accelerator_join_observers_clear
    from .exact_prefix_reuse import _observers_clear
    from .expert_activation import _ADDITIONAL_EXPERT_SAMPLING
    from .model import OmniDecoder
    from .connected_regions import ConnectedOmniDecoder
    from .staged_readout import _graph_signature
    from . import basic_query_memory, basic_shared_ttt, basic_ttt_memory

    decoder = brain.decoder
    if (type(decoder) not in (OmniDecoder, ConnectedOmniDecoder) or domain._thread != get_ident()
            or (type(decoder) is ConnectedOmniDecoder) != (domain._connected_rng_bank is not None)
            or domain._learning_step is not None or domain._batch_snapshot is not None or domain._namespace is not None
            or basic_brain_binding(domain)[0] is not brain or domain.policy is not brain.resource_policy
            or domain.pager is not brain.core_pager or str(brain.device) != "cpu"
            or basic_projection_device(domain.policy) != "cpu"
            or "standard_regional" in decoder._modules or decoder.training
            or _ADDITIONAL_EXPERT_SAMPLING.get() is not None
            or not _ready(decoder, requests) or not _accelerator_join_observers_clear()
            or not _observers_clear(decoder)):
        return None
    query = basic_query_memory._SCOPE.get()
    memory = basic_ttt_memory._CHAT.get()
    shared = basic_shared_ttt._READ.get()
    if ((query is not None and (type(query) is not basic_query_memory._Run or query.brain is not brain or query.replay))
            or (memory is not None and (type(memory) is not list or len(memory) != 3 or memory[0] is not brain))
            or (shared is not None and (type(shared) is not tuple or len(shared) != 4 or shared[0] is not brain))
            or basic_shared_ttt._REPLAY.get() is not None or basic_shared_ttt._CAPTURE.get() is not None):
        return None
    # RoPE growth is a genuine Basic control publication. It must never be
    # performed for a timing fork. Fresh cached prefills can visit every
    # short prefix; full uncached windows and one-token continuations beyond
    # the RoPE cache use the original local phase arithmetic, with no cache
    # publication to warm or borrow.
    for block in decoder.blocks:
        rope = block.attention.rotary
        needed = max(min(request.window.shape[1], rope.max_cached_tokens)
            if request.use_cache and request.cache is None else request.window.shape[1]
            if request.window.shape[1] <= rope.max_cached_tokens else 0 for request in requests)
        if (rope.cached_seq_len < needed or not _cpu(rope.cos, torch.float32) or not _cpu(rope.sin, torch.float32)):
            return None
    if not seal: return True
    with torch.no_grad(): graph = _graph_signature(decoder)
    if graph is None: return None
    return (graph, basic_generation_signature(decoder), None if query is None else replace(query),
        None if memory is None else tuple(memory), shared)


def basic_joined_ready(brain, domain, flags, requests):
    from .best_work_controls import BestWorkControlFlags
    return (type(flags) is BestWorkControlFlags and flags.brain is brain and flags.current()
            and _frontier(brain, domain, requests, seal=False) is not None)


def run_basic_serial(request, stopped, brain, domain, flags):
    from .basic_measured_projection import warm_basic_best_work_scope
    with warm_basic_best_work_scope(brain, domain, request, flags):
        request.run(stopped)


class _Operand:
    def __init__(self, lane, kind, module, function, args):
        self.lane, self.kind, self.module, self.function, self.args = lane, kind, module, function, args
        self.ready = Event()
        self.output = self.error = None


class _Lane:
    def __init__(self, wave, request, stopped):
        self.wave, self.request, self.stopped, self.thread = wave, request, stopped, get_ident()

    def read(self, kind, module, operands):
        import torch
        from .generation_invocation import current_generation_invocation
        from .operation_auto_registry import PRIVATE_OPERATION

        request, wave = self.request, self.wave
        if (get_ident() != self.thread or self.thread == wave.thread or not request.running
                or current_generation_invocation() is not request.invocation or not PRIVATE_OPERATION.get()
                or torch.is_grad_enabled()):
            raise RuntimeError("Basic operand request lost its actual private no-grad lane")
        if self.stopped(): raise InterruptedError("Basic branch stopped before its native read")
        matched = wave.operations.get((kind, id(module)))
        if matched is None or matched[0] is not module:
            raise BasicJoinedReadUnavailable("Basic branch reached an unadmitted native operand")
        if kind in ("signature", "forward-entry"):
            if operands: raise TypeError("Basic decoder metadata lane has no input operand")
            if wave.closed: raise InterruptedError("Basic native read wave was retired")
            if kind == "signature": return wave.signatures[id(module)]
            if id(module) not in wave.decoders or request.use_cache:
                raise BasicJoinedReadUnavailable("Basic full-forward entry needs its actual uncached decoder request")
            # This is only a boolean about the sealed native no-grad graph.
            # No domain/Step/Source authority ever crosses into the worker.
            return True
        if kind == "region-condition":
            if (len(operands) != 3 or not _cpu(operands[0], torch.float32) or operands[0].ndim != 3
                    or operands[0].shape[0] != 1 or operands[0].shape[1] < 1 or type(operands[2]) is not bool
                    or operands[1] is not None and (type(operands[1]) is not tuple or len(operands[1]) != 3
                        or any(not _cpu(value, torch.float32) or value.ndim != 2 for value in operands[1]))):
                raise BasicJoinedReadUnavailable("Basic regional loan needs exact private CPU neural/recurrent DATA")
        elif kind in ("matrix", "rms", "embedding"):
            if len(operands) != 1 or not _cpu(operands[0], torch.int64 if kind == "embedding" else torch.float32):
                raise BasicJoinedReadUnavailable("Basic read lane needs an actual native CPU operand")
        elif kind == "scalar":
            if operands: raise TypeError("Basic scalar lane has no input operand")
        elif (kind not in ("range", "rotary") or len(operands) != (3 if kind == "range" else 2)
                or any(type(value) is not int for value in operands[:-1])
                or type(operands[-1]) is not torch.device or operands[-1].type != "cpu"):
            raise TypeError("Basic range/rotary lane needs exact CPU coordinates")
        row = _Operand(self, kind, module, matched[1], operands)
        with wave.lock:
            if wave.closed: raise InterruptedError("Basic native read wave was retired")
            wave.queue.append(row)
            wave.wake.set()
        # Even Stop waits until the host has either declined or completed
        # this read; its original tensor may be pinned/fenced in that call.
        row.ready.wait()
        if row.error is not None: raise row.error
        if self.stopped(): raise InterruptedError("Basic branch stopped before native read delivery")
        return row.output


class _ReadWave:
    def __init__(self, key, brain, domain, flags, requests, closure, frontier):
        if key is not _KEY: raise TypeError("Basic read waves have no caller-supplied capability")
        from .basic_brain_controls import basic_rotary_ensure
        from .basic_gains import BasicPackedScalar, BasicRMSNorm
        from .basic_packed_owner import BasicPackedOwner
        from .basic_tables import BasicPackedEmbedding, basic_table_range_rows
        from .basic_generation import basic_generation_signature
        from .connected_regions import NativeRegion
        from .exact_prefix_reuse import canonical_pure_function
        from .model import OmniDecoder, RotaryEmbedding

        self.thread, self.closed = get_ident(), False
        self.brain, self.domain, self.flags, self.frontier = brain, domain, flags, frontier
        from .basic_request_adaptation import read_binding
        self.request_adaptation = read_binding(brain)
        self.requests = tuple(requests)
        self.lock, self.queue, self.wake = Lock(), deque(), Event()
        self.failure = None
        if not all(canonical_pure_function(fn) for fn in (basic_rotary_ensure, basic_table_range_rows)):
            raise BasicJoinedReadUnavailable("Basic ranged read producer is not the original native function")
        routes = {BasicPackedOwner: ("matrix", BasicPackedOwner.forward),
            BasicPackedEmbedding: ("embedding", BasicPackedEmbedding.forward),
            BasicRMSNorm: ("rms", BasicRMSNorm.forward), BasicPackedScalar: ("scalar", BasicPackedScalar.forward),
            RotaryEmbedding: ("rotary", basic_rotary_ensure)}
        self.decoders = MappingProxyType({id(decoder): decoder for _path, decoder in closure["decoders"]})
        self.signatures = MappingProxyType({key: basic_generation_signature(decoder) for key, decoder in self.decoders.items()})
        self.regions = tuple(closure["regions"])
        operations = {(kind, key): (decoder, None) for key, decoder in self.decoders.items()
            for kind in ("signature", "forward-entry")}
        for module in closure["modules"].values():
            route = routes.get(type(module))
            if route is not None: operations[(route[0], id(module))] = (module, route[1])
        for decoder in self.decoders.values():
            if not _decoder_methods_current(decoder):
                raise BasicJoinedReadUnavailable("Basic nested decoder lost its original native computation")
            if type(decoder) is not OmniDecoder: continue
            table = decoder.global_workspace.latent_table
            if type(table) is not BasicPackedEmbedding or ("embedding", id(table)) not in operations:
                raise ValueError("Basic read wave cannot borrow a foreign workspace table")
            operations[("range", id(table))] = (table, basic_table_range_rows)
        for _path, region in self.regions:
            operations[("region-condition", id(region))] = (region, NativeRegion.condition)
        self.operations = MappingProxyType(operations)
        self.recall_frontier = self._recalls()

    def _recalls(self):
        from .basic_connected_best_work import basic_recall_snapshot
        return tuple((path, basic_recall_snapshot(region._recall, self.domain,
            reserve=lambda size: self.domain.policy.reserve_ram(size, "Basic joined actual recall frontier"),
            check_cancelled=self.brain.working_attention_pager.check_cancelled)) for path, region in self.regions)

    def _host(self):
        if get_ident() != self.thread or _LANE.get() is not None:
            raise RuntimeError("Basic reads may be serviced or retired only on their original host")

    @contextmanager
    def worker(self, request, stopped):
        if self.closed or get_ident() == self.thread or _LANE.get() is not None or request not in self.requests:
            raise RuntimeError("foreign Basic branch read lane")
        # Per-lane memo/refresh exactly retains the current durable factors;
        # the shared read-only fast weights remain bound to this same Root.
        from .basic_request_adaptation import private_read_scope
        with private_basic_ttt_reads(self.frontier[2:]), private_read_scope(self.request_adaptation):
            token = _LANE.set(_Lane(self, request, stopped))
            try: yield
            finally: _LANE.reset(token)

    def service_one(self):
        import torch
        from .basic_measured_projection import warm_basic_best_work_scope
        from .native_core_paging import suppress_native_activity_observation
        from .operation_auto_registry import PRIVATE_OPERATION
        from .parameter_diagnostics import native_parameter_read_only

        self._host()
        with self.lock:
            row = self.queue.popleft() if self.queue else None
        if row is None: return False
        try:
            request = row.lane.request
            if row.lane.stopped() or not self.flags.current():
                raise InterruptedError("Basic branch read stopped before its original Source")
            if (not request.running or self.domain._learning_step is not None or self.domain._batch_snapshot is not None
                    or self.brain.decoder is not request.decoder or self.brain.resource_policy is not self.domain.policy):
                raise RuntimeError("Basic branch read lost its original pure frontier")
            if row.kind == "rotary" and row.args[0] > row.module.cached_seq_len:
                raise RuntimeError("Basic branch read cannot publish a rotary control")
            token = PRIVATE_OPERATION.set(True)
            try:
                with (request.invocation.activate(), torch.no_grad(), native_parameter_read_only(),
                        suppress_native_activity_observation(), self.brain.working_attention_pager.activate(row.lane.stopped),
                        warm_basic_best_work_scope(self.brain, self.domain, request, self.flags)):
                    if row.kind == "region-condition":
                        from .basic_connected_best_work import condition_source
                        with condition_source(self.domain, row.module, row.lane.stopped):
                            row.output = row.function(row.module, row.args[0],
                                recurrent_state=row.args[1], return_state=row.args[2])
                    else:
                        row.output = row.function(row.module, *row.args)
            finally: PRIVATE_OPERATION.reset(token)
        except BaseException as error:
            # Publish the real host error before waking the lane. In
            # particular its same-thread retirement receipt must survive.
            self.failure = row.error = error
        finally:
            row.ready.set()
        if self.failure is not None: raise self.failure
        return True

    def abort(self):
        self._host()
        with self.lock:
            self.closed = True
            while self.queue:
                row = self.queue.popleft()
                row.error = InterruptedError("Basic branch read aborted before its original Source")
                row.ready.set()

    def validate(self):
        import torch
        from .basic_generation import basic_generation_signature
        from .best_work_wave import _accelerator_join_observers_clear
        from .exact_prefix_reuse import _observers_clear
        from .staged_readout import _graph_signature
        self._host()
        with torch.no_grad(): graph = _graph_signature(self.brain.decoder)
        if (self.closed or not self.flags.current() or self.failure is not None or self.queue
                or not _accelerator_join_observers_clear() or not _observers_clear(self.brain.decoder)
                or any(not _decoder_methods_current(decoder) or basic_generation_signature(decoder) != self.signatures[key]
                    for key, decoder in self.decoders.items())
                or self._recalls() != self.recall_frontier
                or graph != self.frontier[0]
                or basic_generation_signature(self.brain.decoder) != self.frontier[1]):
            raise RuntimeError("Basic joined wave changed its actual packed/control frontier")


def prepare_basic_best_work_reads(brain, domain, flags, requests):
    from .best_work_controls import BestWorkControlFlags
    from .cached_whole_operation_native import NativeCachedWholeOperationOps
    from .decoder_execution_native import NativeDecoderExecutionOps

    if type(flags) is not BestWorkControlFlags or flags.brain is not brain or not flags.current(): return None
    frontier = _frontier(brain, domain, requests)
    if frontier is None: return None
    ops = NativeCachedWholeOperationOps(brain, NativeDecoderExecutionOps(brain))
    closure = ops._closure()
    if closure.get("basicDomain") is not domain: return None
    try: return _ReadWave(_KEY, brain, domain, flags, requests, closure, frontier)
    except BasicJoinedReadUnavailable: return None  # No lane/Source has entered.


# Preserve ordinary prefix code provenance through the inactive read hook.
from .exact_prefix_reuse import register_native_pure_helpers as _register_pure_helpers
_register_pure_helpers(globals())
