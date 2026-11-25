"""New-Standard invocation activity over the original native16 decoder.

This is not a second decoder or an Ultra marker. Disposable KV prefixes and
the accepted regional frontier have separate owners. Only a completed real
forward's selected boundary commits a private regional candidate.
"""
from __future__ import annotations

from contextvars import ContextVar

from .acceleration import acceleration_enabled
from .cached_activity_snapshot import retire_activity_siblings
from .standard_regional import standard_regional_for, causal_standard_experts, StandardRegionalCleanupError
from .standard_regional_history import (StandardRegionalHistory, StandardRegionalHistoryImage,
    StandardRegionalSource, StandardRegionalTrial)


ACTIVITY_FIELD = "last_generation_standard_activity"
_STAGED_QKV_FRONTEND = ContextVar("omni_standard_staged_qkv_frontend", default=None)
FORMAT = "omni-standard-regional-generation"
VERSION = 3


class StandardBestPickBinding:
    """Invocation-only neural scope, not a saved permission or host grant."""
    def __init__(self, decoder, branch_id):
        import weakref
        if (standard_regional_for(decoder) is None or type(branch_id) is not str or not branch_id or "\0" in branch_id
                or len(branch_id.encode("utf-8")) > 4096):
            raise ValueError("Standard Best Pick requires its actual decoder and bounded branch identity")
        self._decoder, self.branch_id = weakref.ref(decoder), branch_id
        self._seal = (id(decoder), branch_id)
    def require(self, decoder):
        if self._decoder() is not decoder or self._seal != (id(decoder), self.branch_id):
            raise ValueError("Standard Best Pick binding belongs to another exact invocation owner")
        return self.branch_id


def current_best_pick(decoder):
    from .generation_invocation import current_generation_invocation
    frame = current_generation_invocation()
    value = None if frame is None else getattr(frame, "standard_best_pick_binding", None)
    if value is not None:
        if type(value) is not StandardBestPickBinding: raise ValueError("Standard Best Pick scope is not typed")
        value.require(decoder)
    return value


class StandardGenerationActivity:
    def __init__(self, decoder, *, binding=None):
        import weakref
        self._decoder = weakref.ref(decoder)
        self.runtime = standard_regional_for(decoder)
        if self.runtime is None: raise ValueError("Standard activity needs its explicitly constructed regional owner")
        if binding is not None:
            if type(binding) is not StandardBestPickBinding: raise ValueError("Standard branch activity needs its exact typed scope")
            binding.require(decoder)
        self.binding = binding
        self.history, self.source, self.pending, self.cycle = StandardRegionalHistory(self.runtime, best_pick=binding is not None), None, None, 0
        self.closed = False
    def root(self): return self._decoder()
    def prepare(self, window, *, generated_length, window_start=0, exact_count=0, exact_proof=None, cue=None):
        if self.closed: raise RuntimeError("Standard generation activity is closed")
        if self.pending is not None: self.pending.close(); self.pending = None
        if self.source is not None: self.source.close(); self.source = None
        self.source = StandardRegionalSource(self.runtime, window, generated_length=generated_length,
            window_start=window_start, exact_count=exact_count, exact_proof=exact_proof, cue=cue, internal_cycle=self.cycle)
    def trial(self, window, chunks):
        if self.closed or self.source is None or self.source.window is not window:
            raise RuntimeError("Standard forward needs its exact prepared original source frontier")
        if self.pending is not None:
            raise RuntimeError("Standard forward cannot replace an undelivered regional candidate")
        value = self.history.trial_chunks(self.source, chunks)
        self.pending = value
        return value
    def internal_cycle(self):
        if self.closed or self.pending is not None and not self.pending.closed:
            raise RuntimeError("Standard internal time cannot advance unfinished regional work")
        self.cycle += 1
    def fork(self):
        if self.closed: raise RuntimeError("Standard generation activity is closed")
        if self.pending is not None and not self.pending.closed:
            raise RuntimeError("Standard fork must reach a selected boundary before copying unfinished work")
        result = object.__new__(StandardGenerationActivity)
        result._decoder, result.runtime = self._decoder, self.runtime
        result.binding = self.binding
        result.history, result.source, result.pending = self.history.fork(), None, None
        result.cycle, result.closed = self.cycle, False
        try:
            if self.source is not None: result.source = self.source.fork()
            return result
        except BaseException: result.close(); raise

    def fork_pending(self, trial):
        """Fork the genuine computed successor without committing its result."""
        return self._fork_pending_activity(trial, prepared_source=True)

    def fork_pending_unprepared(self, trial):
        """Continuation history only; real prepare is mandatory before work.

        An append-only prospective caller is about to replace the prepared
        source. Do not allocate/hash a clone of the old source merely to close
        it again in prepare(new_window). No source is invented or selected.
        """
        return self._fork_pending_activity(trial, prepared_source=False)

    def _fork_pending_activity(self, trial, *, prepared_source):
        from .generation_invocation import current_generation_invocation
        frame = current_generation_invocation()
        decoder = self.root()
        if (self.closed or frame is None or decoder is None
                or frame.state_for(decoder).get(ACTIVITY_FIELD) is not self
                or type(trial) is not StandardRegionalTrial
                or self.pending is not trial or trial.closed or trial.committed
                or trial.owner is not self.history or trial.source is not self.source):
            raise ValueError("Standard continuation requires its actual invocation-owned pending trial")
        result = object.__new__(StandardGenerationActivity)
        result._decoder, result.runtime, result.binding = self._decoder, self.runtime, self.binding
        result.history, result.source, result.pending = None, None, None
        result.cycle, result.closed = self.cycle, False
        try:
            result.history = self.history.fork_pending(trial)
            if prepared_source: result.source = trial.source.fork()
            if (self.pending is not trial or trial.closed or trial.committed
                    or trial.owner is not self.history or trial.source is not self.source
                    or self.runtime.generation_signature() != trial.signature
                    or frame.state_for(decoder).get(ACTIVITY_FIELD) is not self):
                raise ValueError("Standard invocation changed during pending continuation fork")
            return result
        except BaseException as operation:
            try:
                if result.source is not None: result.source.close(); result.source = None
                if result.history is not None: result.history.close()
                result.closed = True
            except BaseException as cleanup:
                failure = StandardRegionalCleanupError(result, committed=False)
                failure.operation_error = operation
                raise failure from cleanup
            raise
    def proof_record(self):
        """Read-only complete activity, including unselected candidate state."""
        from .standard_regional_history import _root_record
        if self.closed: raise RuntimeError("Standard proof activity is closed")
        source = self.source
        if source is not None: source.validate()
        candidate = None
        if self.pending is not None and not self.pending.closed:
            if self.pending.original is not self.history._root:
                raise RuntimeError("Standard proof candidate lost its exact accepted predecessor")
            candidate = _root_record(self.pending.candidate)
        return {"format": FORMAT + "-proof", "version": VERSION, "cycle": self.cycle,
            "branchId": None if self.binding is None else self.binding.require(self.root()),
            "history": self.history.record(), "candidate": candidate, "prepared": None if source is None else {
                "generatedLength": source.generated_length, "windowStart": source.window_start,
                "exactCount": source.exact_count, "exactBinding": source.exact_binding,
                "cycle": source.internal_cycle, "records": source.records, "cueSha256": source.cue_sha,
                "window": source.window, "cue": source.cue}}
    def proof_signature(self):
        from .standard_regional_history import StandardRegionalHistoryImage, _tensor_sha
        record = self.proof_record()
        history = record["history"]
        reader = self.runtime._source_reader
        candidate = None if record["candidate"] is None else StandardRegionalHistoryImage._signature(
            dict(history, root=record["candidate"]), reader=reader)
        source = self.source
        return (id(self.history._root), self.cycle, record["branchId"], StandardRegionalHistoryImage._signature(history, reader=reader), candidate,
            None if source is None else (source._seal, _tensor_sha(source.window, reader=reader), _tensor_sha(source.cue, reader=reader)))
    def portable(self):
        if self.closed: raise RuntimeError("Standard generation activity is closed")
        history = self.history.portable()
        try:
            return StandardGenerationActivityImage({"format": FORMAT, "version": VERSION,
                "cycle": self.cycle, "history": history, "branchId": None if self.binding is None else self.binding.require(self.root())})
        except BaseException: history.close(); raise
    def close(self):
        if self.closed: return
        if self.pending is not None: self.pending.close(); self.pending = None
        if self.source is not None: self.source.close(); self.source = None
        self.history.close()
        self.closed = True
    def __del__(self):
        try: self.close()
        except BaseException: pass


class StandardGenerationActivityImage:
    def __init__(self, record):
        if (type(record) is not dict or set(record) != {"format", "version", "cycle", "history", "branchId"}
                or record["format"] != FORMAT or type(record["version"]) is not int or record["version"] != VERSION
                or type(record["cycle"]) is not int or record["cycle"] < 0
                or type(record["history"]) is not StandardRegionalHistoryImage
                or record["branchId"] is not None and (type(record["branchId"]) is not str or not record["branchId"]
                    or "\0" in record["branchId"] or len(record["branchId"].encode("utf-8")) > 4096)):
            raise ValueError("Standard generation has another closed regional activity protocol")
        history = record["history"].record()
        if history["bestPick"] != (record["branchId"] is not None):
            raise ValueError("Standard compartment activity lost its original branch mode")
        root = history["root"]
        if root is not None and root["cycle"] > record["cycle"]:
            raise ValueError("Standard generation time precedes its accepted regional frontier")
        self.cycle, self.history, self.branch_id = record["cycle"], record["history"], record["branchId"]
    def record(self):
        if self.history is None: raise ValueError("Standard generation activity image is closed")
        self.history.record()
        return {"format": FORMAT, "version": VERSION, "cycle": self.cycle, "history": self.history, "branchId": self.branch_id}
    def fork(self):
        record = self.record()
        record["history"] = StandardRegionalHistoryImage(self.history.record(), source_reader=self.history._source_reader)
        return StandardGenerationActivityImage(record)
    def bind_verified(self, decoder):
        runtime = standard_regional_for(decoder)
        if runtime is None: raise ValueError("Standard activity cannot bind a decoder without its original regional owners")
        record = self.record()
        result = StandardGenerationActivity(decoder, binding=None if record["branchId"] is None else StandardBestPickBinding(decoder, record["branchId"]))
        result.history = self.history.bind_verified(runtime)
        result.cycle = record["cycle"]
        return result
    def close(self):
        if self.history is not None: self.history.close(); self.history = None
    def __del__(self):
        try: self.close()
        except BaseException: pass


def invocation_activity(decoder):
    from .generation_invocation import current_generation_invocation
    frame = current_generation_invocation()
    if frame is None: raise RuntimeError("Standard regional generation needs an invocation-owned activity frame")
    state = frame.state_for(decoder)
    result = state.get(ACTIVITY_FIELD)
    if result is None:
        result = StandardGenerationActivity(decoder, binding=current_best_pick(decoder))
        state[ACTIVITY_FIELD] = result
    if type(result) is not StandardGenerationActivity or result.root() is not decoder or result.closed:
        raise ValueError("Standard invocation activity belongs to another exact decoder")
    current = current_best_pick(decoder)
    if ((None if current is None else current.require(decoder)) !=
            (None if result.binding is None else result.binding.require(decoder))):
        raise ValueError("Standard invocation cannot silently change its original Best Pick branch")
    return result


def commit_generation_result(state):
    trial = getattr(state, "_standard_regional_trial", None)
    if trial is None: raise RuntimeError("Standard selected neural result lost its private regional candidate")
    trial.commit()
    del state._standard_regional_trial


def standard_activity_source_fields(value):
    """Closed original addresses/metadata before any source admission callback.

    Unlike the admitted portable validator, this inventory executes no Tensor
    arithmetic, device readback, allocation policy or user callback. The normal
    source fingerprint later reads these exact selected storages under its
    separately prepared byte workspace.
    """
    from .standard_regional import StandardRegionalState
    from .standard_regional_history import _HistoryRoot, StandardRegionalTrial
    from .standard_regional_eligibility import StandardRegionalContribution
    def state(item):
        fields = {"owner_id", "geometry", "activity", "position", "_custody", "recent_input", "branches", "_runtime", "_closed"}
        if type(item) is not StandardRegionalState or set(vars(item)) != fields or item._closed:
            raise ValueError("Standard source has unmapped/closed actual regional state")
        return {"owner": item.owner_id, "geometry": item.geometry, "position": item.position,
            "activity": item.activity, "recentInput": item.recent_input, "branches": item.branches}
    def contribution(item):
        fields = {"runtime", "owner", "geometry", "batch", "device", "best_pick", "calls", "factors", "closed", "promise", "valid", "source_tokens", "snapshot"}
        if type(item) is not StandardRegionalContribution or set(vars(item)) != fields or item.closed:
            raise ValueError("Standard source has unmapped/closed actual contribution")
        return {"owner": item.owner, "geometry": item.geometry, "batch": item.batch,
            "bestPick": item.best_pick, "calls": item.calls, "factors": item.factors, "valid": item.valid,
            "sourceTokens": item.source_tokens, "completedSnapshot": item.snapshot}
    def root(item):
        if item is None: return None
        fields = {"state", "predecessor", "readout", "source_frontier", "exact_binding", "records", "cue_sha", "cycle", "revision", "custody", "contribution"}
        if type(item) is not _HistoryRoot or set(vars(item)) != fields:
            raise ValueError("Standard source has unmapped actual history root")
        return {"identity": id(item), "state": state(item.state), "predecessor": state(item.predecessor),
            "readout": item.readout, "sourceFrontier": item.source_frontier, "exactBinding": item.exact_binding,
            "records": item.records, "cueSha256": item.cue_sha, "cycle": item.cycle, "revision": item.revision,
            "contribution": contribution(item.contribution)}
    if type(value) is StandardGenerationActivityImage:
        if (set(vars(value)) != {"cycle", "history", "branch_id"}
                or type(value.history) is not StandardRegionalHistoryImage or value.history._record is None):
            raise ValueError("Standard source image has unmapped or closed activity")
        return {"format": FORMAT, "version": VERSION, "cycle": value.cycle, "branchId": value.branch_id,
            "history": value.history._record, "historySeal": value.history._seal}
    fields = {"_decoder", "runtime", "binding", "history", "source", "pending", "cycle", "closed"}
    if type(value) is not StandardGenerationActivity or set(vars(value)) != fields or value.closed:
        raise ValueError("Standard source has unmapped/closed invocation activity")
    history = value.history
    if type(history) is not StandardRegionalHistory or history._closed or history.runtime is not value.runtime:
        raise ValueError("Standard source history belongs to another actual regional owner")
    source = value.source
    if source is not None and (type(source) is not StandardRegionalSource or source._closed or source.runtime is not value.runtime):
        raise ValueError("Standard source lost its original prepared input authority")
    pending = value.pending
    if pending is not None:
        if type(pending) is not StandardRegionalTrial:
            from .standard_connected_runtime import require_connected_leaf_trial
            require_connected_leaf_trial(pending, history)
        elif pending.owner is not history:
            raise ValueError("Standard source has another actual private candidate")
    return {"format": FORMAT, "version": VERSION, "runtime": id(value.runtime), "cycle": value.cycle,
        "branchId": None if value.binding is None else value.binding.require(value.root()),
        "bestPick": history.best_pick, "accepted": root(history._root),
        "candidate": None if pending is None or pending.closed else root(pending.candidate),
        "candidateSource": None if pending is None or pending.closed else pending.signature,
        "prepared": None if source is None else {"seal": source._seal, "window": source.window, "cue": source.cue,
            "generatedLength": source.generated_length, "windowStart": source.window_start, "exactCount": source.exact_count,
            "exactBinding": source.exact_binding, "cycle": source.internal_cycle, "records": source.records,
            "cueSha256": source.cue_sha, "windowSha256": source.window_sha},
        "retainedRetirementRoots": tuple(id(item) for item in history._retired),
        "retainedRetirementWork": tuple(id(item) for item in history._retired_work)}


class _OwnedStandardPrefill:
    """Fresh Standard frontend plus regional work, held before the real head."""

    def __init__(self, request, stop_event):
        import threading
        import torch
        from .best_work_controls import BestWorkControlFlags
        from .generation_forward import NativeForwardRequest
        from .generation_invocation import current_generation_invocation
        from .model import OmniDecoder
        from .residual_loop import current_layer_loop_policy
        from .staged_readout import _CAPTURE, _graph_signature
        from .standard_regional_tensor_read import _binding
        if (type(request) is not NativeForwardRequest or type(stop_event) not in (threading.Event, BestWorkControlFlags)
                or type(stop_event) is BestWorkControlFlags and (not stop_event.current() or stop_event.brain.decoder is not request.decoder)
                or request.invocation is not current_generation_invocation() or request.cache is not None
                or request.layer_loop is not None or not request.use_cache
                or _CAPTURE.get() is not None or current_layer_loop_policy() is not None or type(request.decoder) is not OmniDecoder
                or request.prefix_coordinates not in (None, (0, 0, None)) or type(request.window) is not torch.Tensor
                or request.window.device.type != "cpu" or request.window.dtype is not torch.long
                or request.window.ndim != 2 or request.window.shape[0] != 1):
            raise ValueError("owned prefill requires a fresh original Standard request")
        activity = invocation_activity(request.decoder)
        source = activity.source
        graph = _graph_signature(request.decoder)
        cue = request.cue
        if (graph is None or source is None or source.window is not request.window or source.cue is not cue
                or cue is not None and (type(cue) is not torch.Tensor or cue.device.type != "cpu"
                    or cue.dtype is not torch.float32 or cue.requires_grad or not cue.is_contiguous())
                or source.window_start or source.exact_count or activity.pending is not None or activity.cycle
                or activity.binding is not current_best_pick(request.decoder) or activity.history._root is not None):
            raise ValueError("owned prefill cannot borrow another cue, branch or active state")
        self.request, self.activity, self.source, self.graph, self.stop = request, activity, source, graph, stop_event
        self._stopped = stop_event.is_set if type(stop_event) is threading.Event else stop_event.computation_stopped
        self.cue, self._cue_guard, self.binding = cue, None if cue is None else _binding(cue), activity.binding
        self.thread, self.pager = threading.get_ident(), request.decoder._working_pager()
        self._reader = self._trial = self._retirement = self._completed = None
        self._adopted_trial = self._block_tokens = None
        self._memory = self._memory_guard = self._memory_promise = None
        self._workspace, self._attention, self._metadata = (), (), {}
        self._busy, self._closed = True, False
        with request._lock:
            if request.running or request.done or request.closed or "_pure_delta_preparation" in vars(request):
                raise RuntimeError("owned prefill lost its unstarted request")
            request.running = True
            request._native_owned_prefill = self
        try:
            with self._scope():
                generation_step(request.decoder, request.window, self.cue, None, _prefill=self)
        except BaseException as error:
            self._busy = False
            self._close_after_error(error)
            raise
        finally:
            self._busy = False

    def _require(self, *, pending=None):
        import threading
        from .generation_invocation import current_generation_invocation
        from .residual_loop import current_layer_loop_policy
        from .staged_readout import _CAPTURE, _graph_signature
        from .standard_regional_tensor_read import _binding
        request = self.request
        if (self._closed or threading.get_ident() != self.thread or current_generation_invocation() is not request.invocation
                or request.running is not True or request.done or request.closed or request.cache is not None
                or vars(request).get("_native_owned_prefill") is not self
                or request.cue is not self.cue or self.source.cue is not self.cue
                or request.layer_loop is not None or not request.use_cache
                or request.prefix_coordinates not in (None, (0, 0, None)) or current_layer_loop_policy() is not None
                or _CAPTURE.get() is not None
                or request.window is not self.source.window or invocation_activity(request.decoder) is not self.activity
                or self.activity.source is not self.source or self.activity.pending is not pending
                or self.activity.binding is not self.binding or current_best_pick(request.decoder) is not self.binding
                or self.activity.cycle != self.source.internal_cycle or self.activity.history._root is not None
                or self.activity.history.best_pick is not (self.binding is not None)
                or request.decoder._working_pager() is not self.pager
                or _graph_signature(request.decoder) != self.graph):
            raise ValueError("owned prefill lost its original source or caller")
        if self._stopped(): raise InterruptedError("owned Standard prefill stopped at its original block boundary")
        if (self.cue is not None and _binding(self.cue) != self._cue_guard
                or self._memory is not None and _binding(self._memory) != self._memory_guard):
            raise ValueError("owned prefill lost its original recall cue or projection")
        if not request.owner_unchanged():
            raise ValueError("owned prefill lost its original source or caller")
        if (self._block_tokens is not None
                and request.decoder._prefill_block_tokens(request.window.shape[0]) != self._block_tokens):
            raise ValueError("owned prefill lost its original admitted block geometry")

    def _scope(self):
        from contextlib import contextmanager, nullcontext
        from .native_core_paging import suppress_native_activity_observation, suppress_router_transmission_observation
        from .operation_auto_registry import PRIVATE_OPERATION
        from .parameter_diagnostics import native_parameter_read_only
        from .staged_readout_round import _STAGED_METADATA

        @contextmanager
        def active():
            self._require()
            record = self.request.invocation.state_for(self.request.decoder)
            before = {field: record[field] for field in _STAGED_METADATA if field in record}
            record.update(self._metadata)
            token = PRIVATE_OPERATION.set(True)
            try:
                with (native_parameter_read_only(), suppress_native_activity_observation(),
                        suppress_router_transmission_observation(),
                        self.pager.activate(self._stopped) if self.pager is not None else nullcontext()):
                    yield
            finally:
                PRIVATE_OPERATION.reset(token)
                self._metadata = {field: record[field] for field in _STAGED_METADATA if field in record}
                for field in _STAGED_METADATA:
                    if field in before: record[field] = before[field]
                    else: record.pop(field, None)
        return active()

    def _issue(self, chunks, workspace, attention, hidden_sum, memory):
        import sys
        from .standard_regional_tensor_read import _binding
        caller = sys._getframe(1)
        if (not self._busy or self._reader is not None or caller.f_code is not _GENERATION_STEP_CODE
                or caller.f_globals is not globals() or caller.f_locals.get("_prefill") is not self
                or caller.f_locals.get("activity") is not self.activity
                or caller.f_locals.get("workspace") is not workspace or caller.f_locals.get("attention") is not attention
                or caller.f_locals.get("memory") is not memory):
            raise ValueError("only the actual Standard producer can issue a block continuation")
        self._require()
        if memory is not None:
            self.source.validate()
            self._memory_promise.bind(memory)
            self._memory, self._memory_guard = memory, _binding(memory)
        self._reader = self.activity.history.begin_trial_blocks(self.source, chunks)
        self._workspace, self._attention, self._hidden_sum = workspace, attention, hidden_sum
        self._block_tokens = caller.f_locals["block_tokens"]

    def _take_ready(self):
        import sys
        caller = sys._getframe(1)
        trial = self._trial
        if (not self._busy or caller.f_code is not _GENERATION_STEP_CODE or caller.f_globals is not globals()
                or caller.f_locals.get("_prefill") is not self or caller.f_locals.get("activity") is not self.activity
                or type(trial) is not StandardRegionalTrial or trial.closed or trial.committed
                or trial.source is not self.source or trial.owner is not self.activity.history
                or trial.original is not trial.owner._root or trial.candidate is None
                or trial.candidate.source_frontier != self.source.generated_length
                or trial.signature != self.activity.runtime.generation_signature()):
            raise ValueError("owned prefill lost its completed original trial")
        self._require()
        self.source.validate()
        retained = trial, self._workspace, self._attention, self._hidden_sum(), self._memory
        self._trial = self._hidden_sum = None
        self._workspace, self._attention = (), ()
        # From here the real epilogue owns the trial and pages, including
        # exceptions. Do not retire those same resources through this owner.
        self.activity.pending = self._adopted_trial = trial
        return retained

    def advance(self):
        """Return one real completed cut; None means fully prefetched, still private."""
        import threading
        from .generation_invocation import current_generation_invocation
        if self._busy or self._reader is None or self._trial is not None or self._retirement is not None:
            raise RuntimeError("owned prefill requires its unfinished original reader")
        if threading.get_ident() != self.thread or current_generation_invocation() is not self.request.invocation:
            raise RuntimeError("owned prefill cannot advance on another caller lane")
        self._busy = True
        try:
            with self._scope():
                result = self._reader.advance()
                if type(result) is StandardRegionalTrial: self._trial = result
            self._require()
            if type(result) is int: return result
            return None
        except BaseException as error:
            self._busy = False
            self._close_after_error(error)
            raise
        finally:
            self._busy = False

    def _close_after_error(self, error):
        try:
            self.close()
        except BaseException as cleanup:
            error.prefill_cleanup_error, error.prefill_retirement_owner = cleanup, self
            raise error from cleanup

    def finish(self):
        """Run the original epilogue once and join the original request."""
        import threading
        from .generation_invocation import current_generation_invocation
        request = self.request
        if (self._busy or self._closed or self._trial is None or self._retirement is not None
                or threading.get_ident() != self.thread or current_generation_invocation() is not request.invocation):
            raise RuntimeError("owned prefill needs the completed reader on its original caller lane")
        self._busy = True
        try:
            with self._scope():
                logits, cache = generation_step(request.decoder, request.window, self.cue, None, _prefill=self)
                state = request.decoder.last_generation_neural_state
                self._completed = logits, cache, state
                self._trial = self._adopted_trial
            self._require(pending=self._trial)
            self.source.validate()
            if (getattr(state, "_standard_regional_trial", None) is not self._trial or cache.length != request.window.shape[1]
                    or cache.memory_hidden is not self._memory):
                raise ValueError("owned prefill epilogue lost the original result")
            if self._memory_promise is not None:
                self._memory_promise.close()
                self._memory_promise = None
                self._require(pending=self._trial)
            self._memory = None
            with request._lock:
                record = request.invocation.state_for(request.decoder)
                record.update(self._metadata)
                request.result = self._completed
                self._completed = self._reader = self._trial = self._adopted_trial = None
                self._metadata = {}
                del request._native_owned_prefill
                request.running, request.done = False, True
                self._closed = True
        except BaseException as error:
            self._busy = False
            self._close_after_error(error)
            raise
        finally:
            self._busy = False

    def close(self):
        import threading
        from .cached_activity_snapshot import ActivitySiblingRetirement
        if self._closed: return
        if self._busy or threading.get_ident() != self.thread:
            raise RuntimeError("owned prefill must retire on its original non-running lane")
        self._busy = True
        try:
            if self._retirement is None:
                cache = None if self._completed is None else self._completed[1]
                self._retirement = ActivitySiblingRetirement((self._reader, self._trial, cache, *self._workspace,
                    *self._attention, self._memory_promise))
                self._completed = None
                self._memory = self._memory_promise = None
                self._reader = self._trial = self._hidden_sum = None
                self._workspace, self._attention, self._metadata = (), (), {}
            self._retirement.close()
            if (self._adopted_trial is not None and self.activity.pending is self._adopted_trial
                    and self._adopted_trial.closed and not self._adopted_trial.committed):
                self.activity.pending = None
            self._adopted_trial = None
            with self.request._lock:
                if vars(self.request).get("_native_owned_prefill") is not self:
                    raise RuntimeError("owned prefill lost its original request retirement")
                del self.request._native_owned_prefill
                self.request.running = False
            self._closed = True
        finally:
            self._busy = False

    def __reduce__(self): raise TypeError("owned Standard prefill blocks are invocation-local")


def _standard_frontend(decoder, tokens, workspace, memory, first):
    hidden = decoder.embedding(tokens)
    summary = (decoder.global_workspace.causal_summaries(hidden, _inference_cache=workspace) if first
                else decoder.global_workspace.causal_step(hidden, workspace))
    hidden = hidden + decoder.workspace_strength() * summary
    return hidden if memory is None else hidden + memory


def generation_step(decoder, window, memory_bias, cache, *, _prefill=None):
    """Actual streamed native prefill + exact private regional transition."""
    import torch
    from .model import _DecoderInferenceCache, decoder_layer_loop_policy, current_layer_loop_policy, run_cached_layer_stack
    if torch.is_grad_enabled() or decoder.training:
        raise RuntimeError("Standard regional generation requires immutable eval/no_grad owners")
    from .pure_generation_delta import current_preparation, take_cached_delta
    preparation = current_preparation(decoder, window, memory_bias, cache)
    activity = None if preparation is not None else invocation_activity(decoder)
    if _prefill is not None:
        if (type(_prefill) is not _OwnedStandardPrefill or not _prefill._busy
                or _prefill._reader is not None and _prefill._trial is None
                or _prefill.request.decoder is not decoder or _prefill.request.window is not window
                or preparation is not None or cache is not None or memory_bias is not _prefill.cue):
            raise ValueError("owned prefill cannot substitute a different Standard source")
        _prefill._require()
    if preparation is None and (activity.source is None or activity.source.window is not window):
        raise RuntimeError("Standard generation has no exact prepared source")
    signature = decoder._generation_signature(memory_bias)
    if signature is None:
        raise ValueError("Standard exact source generation requires versioned native learned owners")
    if window.ndim != 2 or not 0 < window.shape[1] <= decoder.config.max_seq_len:
        raise ValueError("Standard generation window exceeds its admitted context geometry")
    length = int(window.shape[1])
    if preparation is not None and (cache.signature != signature or cache.length + 1 != length):
        raise ValueError("pure delta lost its exact one-token working frontier")
    if preparation is None and cache is not None and (cache.signature != signature or cache.length + 1 != length
            or cache.hidden_sum.shape[0] != window.shape[0]):
        cache.close(); cache = None
    accelerated = acceleration_enabled()
    delta = take_cached_delta(decoder, window, memory_bias, cache, signature) if accelerated and preparation is None and cache is not None else None
    from .prefix_feature_bank import begin_feature_prefill
    features = (begin_feature_prefill(decoder, window, memory_bias, signature, "standard")
                if accelerated and cache is None and _prefill is None else None)
    reused = features is not None and features.reused
    source_cache = delta.after.cache if delta is not None else features.cache if reused else cache
    workspace, attention = ([] if source_cache is None else source_cache.workspace), ([] if source_cache is None else source_cache.attention)
    memory = None if source_cache is None else source_cache.memory_hidden
    if features is not None: features.pure_begin()
    if source_cache is None and memory_bias is not None and (_prefill is None or _prefill._trial is None):
        if _prefill is not None:
            from .staged_readout import retained_readout_promise
            _prefill.source.validate()
            _prefill._memory_promise = retained_readout_promise(activity.runtime,
                4096 + memory_bias.numel() * memory_bias.element_size(), "Standard owned prefill projected recall cue")
            _prefill._require()
            _prefill.source.validate()
        cue = memory_bias.unsqueeze(0) if memory_bias.ndim == 1 else memory_bias
        memory = decoder.memory_strength() * decoder.memory_projection(cue).unsqueeze(1)
    hidden_sum = None if preparation is not None or cache is None or reused else cache.hidden_sum
    first, pager = source_cache is None, decoder._working_pager()
    start = 0 if first else length - 1
    block_tokens = decoder._prefill_block_tokens(window.shape[0])
    policy = decoder_layer_loop_policy(decoder, current_layer_loop_policy())
    staged_frontend = _STAGED_QKV_FRONTEND.get() if accelerated else None
    if policy is not None:
        block_tokens = 1
        if first: attention = [None] * len(decoder.blocks)
    if features is not None: features.pure_end()
    def chunks():
        nonlocal first, hidden_sum
        if reused:
            for position, _count, (hidden, context, _feedback) in features.replay():
                previous = hidden_sum
                contribution = hidden.sum(dim=1)
                hidden_sum = contribution if previous is None else previous + contribution
                value, _routing = causal_standard_experts(decoder, hidden, previous_sum=previous, previous_count=position)
                yield position, value, context
            features.start_tail()
        for position in range(features.prefix_length if reused else start, length, block_tokens):
            if features is not None: features.pure_begin()
            if delta is not None:
                hidden, context = delta.row
            else:
                if staged_frontend is None:
                    if pager is not None:
                        pager.admit_compute(decoder._prefill_block_bytes(window.shape[0], min(block_tokens, length - position)),
                            "Standard streamed regional prefill block", device=window.device)
                    hidden = _standard_frontend(decoder, window[:, position:position + block_tokens], workspace, memory, first)
                else:
                    hidden = staged_frontend.take(decoder, window, memory_bias, cache, workspace, position, first)
                context = hidden
                if policy is not None:
                    def apply_depth(value, index, slots):
                        value, layer = decoder.blocks[index].forward_cached(value, slots.get(0, index))
                        slots.set(0, index, layer)
                        return value
                    hidden = run_cached_layer_stack(decoder, hidden, depth=len(decoder.blocks), groups=[attention],
                        apply_depth=apply_depth, policy=policy, pager=pager)
                else:
                    for index, block in enumerate(decoder.blocks):
                        if (accelerated and not first and hidden.device.type == "cuda" and preparation is None
                                and _prefill is None and not activity.source.window_start and not activity.source.exact_count):
                            from .cached_decoder_native import resident_layer_step
                            hidden, layer = resident_layer_step(decoder, block, hidden, attention[index], signature, memory_bias)
                        else:
                            hidden, layer = block.forward_cached(hidden, None if first else attention[index])
                        if first: attention.append(layer)
                        else: attention[index] = layer
            if features is not None: features.pure_end()
            if preparation is not None:
                preparation.capture(position, hidden, context)
                first = False
                if pager is not None: pager.note_prefill(hidden.shape[1])
                continue
            previous = hidden_sum
            contribution = hidden.sum(dim=1)
            hidden_sum = contribution if previous is None else previous + contribution
            if features is not None:
                features.capture(position, hidden, context=context)
                features.checkpoint(position + hidden.shape[1], workspace, attention, hidden_sum, memory)
            value, _routing = causal_standard_experts(decoder, hidden, previous_sum=previous, previous_count=position)
            first = False
            if pager is not None and delta is None: pager.note_prefill(hidden.shape[1])
            yield position, value, context
    trial = None
    try:
        if preparation is not None:
            for _unused in chunks(): pass
            return preparation.complete(workspace, attention, memory, signature)
        if _prefill is not None:
            if _prefill._trial is None:
                return _prefill._issue(chunks(), workspace, attention, lambda: hidden_sum, memory)
            trial, workspace, attention, hidden_sum, memory = _prefill._take_ready()
        else:
            trial = activity.trial(window, chunks())
        if features is not None: features.finish(workspace, attention, hidden_sum, memory)
        normalized = decoder.final_norm(trial.readout[:, None])
        state = normalized[:, -1].detach().clone()
        state._standard_regional_trial = trial
        from .staged_readout import standard_readout
        logits = standard_readout(decoder, normalized, trial)
        decoder.last_generation_neural_state = state
        result_cache = _DecoderInferenceCache(length, signature, workspace, attention, hidden_sum, memory, state)
        if delta is not None: delta.deliver(cache)
        if features is not None: features.deliver_cache()
    except BaseException as error:
        if preparation is not None:
            # Preparation is not a publishable trial; preserve its existing retirement.
            for item in workspace: item.close()
            for item in attention:
                if item is not None: item.close()
            raise
        # Unconsumed delta and undelivered prefix pages still belong to those
        # original holders. Retire them once, without dropping independent siblings.
        if (delta is not None and delta.after.cache is source_cache
                or reused and features.cache is source_cache and not features._cache_delivered):
            owners = (trial, features, delta)
        else:
            owners = (trial, *workspace, *attention, features, delta)
        retire_activity_siblings(owners, operation_error=error)
        raise
    cleanup = features if features is not None else delta
    if cleanup is not None:
        try:
            cleanup.close()
        except BaseException as error:
            # Tail cleanup interrupted the pending return; keep custody of
            # the private trial and working pages that will not be delivered.
            try:
                deferred_owner = cleanup if getattr(error, "retirement_owner", None) is cleanup else None
            except BaseException:
                deferred_owner = None
            retire_activity_siblings((trial, result_cache), operation_error=error,
                deferred_owner=deferred_owner)
            raise
    return logits, result_cache


_GENERATION_STEP_CODE = generation_step.__code__
_GENERATION_STEP = generation_step


def drive_generation(decoder, iterator, *, binding=None, resume_cursor=None, _staged_owner=None):
    """Activate the private frame per next/close, never across a user yield."""
    from .generation_invocation import GenerationInvocation, GenerationMetadataOwner, current_generation_invocation
    from .connected_execution_owner import current_standard_source
    original_source = current_standard_source(decoder)
    if original_source is not None: original_source.require_live()
    frame = current_generation_invocation()
    owned = frame is None
    if owned:
        frame = GenerationInvocation((name, node) for name, node in decoder.named_modules()
            if isinstance(node, GenerationMetadataOwner))
    if binding is not None:
        if type(binding) is not StandardBestPickBinding: raise ValueError("Standard generation received an untyped Best Pick scope")
        binding.require(decoder)
    if resume_cursor is not None:
        activity = getattr(resume_cursor, "standard_activity", None)
        if type(activity) is not StandardGenerationActivity or activity.root() is not decoder:
            raise ValueError("Standard resumed invocation needs its original verified activity")
        if binding is not None and (activity.binding is None or binding.require(decoder) != activity.binding.require(decoder)):
            raise ValueError("Standard resumed invocation changed its selected Best Pick branch")
        if binding is None: binding = activity.binding
    existing = getattr(frame, "standard_best_pick_binding", None)
    if existing is not None and type(existing) is not StandardBestPickBinding:
        raise ValueError("Standard generation frame has an untyped Best Pick scope")
    if binding is not None:
        if type(binding) is not StandardBestPickBinding: raise ValueError("Standard generation received an untyped Best Pick scope")
        binding.require(decoder)
        if existing is not None and existing.require(decoder) != binding.require(decoder):
            raise ValueError("Standard generation frame already belongs to another Best Pick branch")
        frame.standard_best_pick_binding = binding
    try:
        while True:
            try:
                with frame.activate(): event = next(iterator)
            except StopIteration as stopped:
                from .standard_regional_eligibility import snapshot_standard_contribution, RESULT_FIELD
                if type(stopped.value) not in (tuple, list) or len(stopped.value) != 2:
                    raise ValueError("Standard completed generation lost its exact result protocol")
                snapshot = snapshot_standard_contribution(frame, decoder, stopped.value[0])
                if snapshot is not None: setattr(stopped.value[0], RESULT_FIELD, snapshot)
                return stopped.value
            yield event
    finally:
        try:
            with frame.activate():
                try: iterator.close()
                finally:
                    if _staged_owner is not None and _staged_owner[0] is not None:
                        _staged_owner[0].close()
                        _staged_owner[0] = None
        finally:
            if owned:
                for key, node in frame.owners.items():
                    for name, value in frame.state_for(node).items():
                        if name != ACTIVITY_FIELD: setattr(node, name, value)
                frame.close_ultra_activity()


__all__ = ["StandardGenerationActivity", "StandardGenerationActivityImage", "ACTIVITY_FIELD",
    "StandardBestPickBinding", "current_best_pick", "invocation_activity", "generation_step", "commit_generation_result", "drive_generation",
    "standard_activity_source_fields"]


from .exact_prefix_reuse import register_native_pure_helpers as _register_pure_helpers
_register_pure_helpers(globals())
