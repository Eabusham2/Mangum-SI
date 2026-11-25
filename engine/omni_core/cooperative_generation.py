"""Interleaved same-model inference with private cache and sampling state.

This is cooperative concurrency, not simultaneous GPU batches. A branch never
keeps a ContextVar, pager activation, or cancellation scope entered over a
yield. All decoder metadata is restored after each advance.
"""
from __future__ import annotations

from contextlib import nullcontext

import torch

from .generation_invocation import GenerationInvocation, GenerationMetadataOwner, GENERATION_FIELDS
from .generation_cursor import NativeGenerationSuspended


_ABSENT = object()
_FIELDS = GENERATION_FIELDS


class CooperativeNativeGeneration:
    def __init__(self, decoder, input_ids, *, capture_tokens=False, capture_token_limit=None, staged_forwards=False, restored=None,
                 best_pick_branch_id=None, _best_work_start_slot=None, **options):
        if _best_work_start_slot is not None:
            if (type(self) is not CooperativeNativeGeneration or type(_best_work_start_slot) is not list
                    or len(_best_work_start_slot) != 2 or _best_work_start_slot[0] is not None
                    or not callable(_best_work_start_slot[1])):
                raise TypeError("Best Work startup needs its original preissued branch slot")
            # The scheduler can now retire a partially built session. Set
            # known-empty sides before granting it the actual session.
            self.closed = self.done = False
            self.iterator = self.invocation = self.pending_forward = self.suspended_cursor = None
            self.cache_owner, self._frontier_owner = [None], [None]
            _best_work_start_slot[0] = self
        if input_ids.ndim != 2 or input_ids.shape[1] < 1 or input_ids.shape[1] > decoder.config.max_seq_len:
            raise ValueError("cooperative generation requires an admitted nonempty context")
        if options.get("token_callback") is not None or options.get("conditioning_callback") is not None:
            raise ValueError("private candidates cannot publish tokens or execute world observations")
        self.decoder, self.input_ids = decoder, input_ids
        if type(staged_forwards) is not bool:
            raise ValueError("private forward staging must be a boolean")
        self.staged_forwards, self.pending_forward = staged_forwards, None
        self._freeze_requested, self.suspended_cursor = False, None
        self._frontier_owner = [None]
        self.options = dict(options)
        if restored is not None:
            from .standard_connected_learning import has_standard_learning_owners
            required = {"cursor", "invocation", "logProbabilities", "result", "done"}
            fields = set(restored) if type(restored) is dict else set()
            if (type(restored) is not dict or fields not in (required, required | {"standardContribution"})
                    or "standardContribution" in restored and (not has_standard_learning_owners(decoder)
                        or restored.get("done") is not True or type(restored["standardContribution"]) is not dict)):
                raise ValueError("private generation restoration has unsupported state")
            if not restored["done"]: self.options["resume_cursor"] = restored["cursor"]
        if staged_forwards or self.options.get("suspension_check") is not None:
            original_suspend = self.options.get("suspension_check")
            self.options["suspension_check"] = lambda: self._freeze_requested or bool(original_suspend is not None and original_suspend())
        # Optional private data collector, not an output/world callback. MCP
        # sampling needs complete UTF-8 token boundaries to stop a private
        # completion before returning it for human review. Other branches do
        # not allocate this token list unless requested.
        if type(capture_tokens) is not bool:
            raise ValueError("private token capture must be a boolean")
        if capture_token_limit is not None and (not capture_tokens or type(capture_token_limit) is not int or capture_token_limit < 1):
            raise ValueError("private token capture limit needs a positive bounded owner")
        self.emitted_token_ids = [] if capture_tokens else None
        if capture_tokens:
            def collect(tokens, _step, _entropy):
                self.emitted_token_ids.extend(tokens.reshape(-1).tolist())
                if capture_token_limit is not None and len(self.emitted_token_ids) > capture_token_limit:
                    del self.emitted_token_ids[:-capture_token_limit]
            self.options["token_callback"] = collect
        self.cache_owner = [None]
        self.iterator = decoder._generate_scoped_iter(input_ids, **self.options, _cache_owner=self.cache_owner,
            **({"_defer_forward": True, "_frontier_owner": self._frontier_owner} if staged_forwards else {}))
        self.metadata = {"last_generation_cache_mode": "not-started", "last_generation_stop_reason": "not-started",
                         "last_generation_tool_observations": [], "last_generation_sensory_observations": [],
                         "last_generation_observations": []}
        self.metadata_owners = [owner for owner in decoder.modules()
                                if owner is decoder or any(hasattr(owner, name) for name in _FIELDS)]
        named = decoder.named_modules() if callable(getattr(decoder, "named_modules", None)) else (("", decoder),)
        owners = ((name, owner) for name, owner in named if isinstance(owner, GenerationMetadataOwner))
        restored_invocation = None if restored is None else restored["invocation"]
        self.invocation = (GenerationInvocation(owners, restored=restored_invocation) if _best_work_start_slot is None
            else GenerationInvocation.retained_for_best_work(self, owners, restored=restored_invocation))
        if best_pick_branch_id is not None:
            if type(best_pick_branch_id) is not str or not best_pick_branch_id or len(best_pick_branch_id.encode()) > 4096:
                raise ValueError("Best Pick requires an actual bounded branch identity")
            self.invocation.ultra_best_pick_branch_id = best_pick_branch_id
            if "standard_regional" in getattr(decoder, "_modules", {}):
                from .standard_regional_generation import StandardBestPickBinding
                self.invocation.standard_best_pick_binding = StandardBestPickBinding(decoder, best_pick_branch_id)
            else:
                from .standard_connected_runtime import connected_standard_routes, ConnectedStandardBestPickBinding
                if connected_standard_routes(decoder):
                    self.invocation.connected_standard_best_pick_binding = ConnectedStandardBestPickBinding(decoder, best_pick_branch_id)
        if restored is None and self.options.get("layer_loop") is not None:
            # A fresh candidate must not inherit a previous visible turn's
            # nested-region loop counters. Exact restored invocations keep
            # their existing evidence instead of resetting the frontier.
            for owner in self.invocation.owners.values():
                self.invocation.state_for(owner)["last_generation_layer_loop"] = None
        self.legacy_metadata_owners = [owner for owner in self.metadata_owners if not isinstance(owner, GenerationMetadataOwner)]
        self.concurrent_metadata_safe = not self.legacy_metadata_owners
        if isinstance(decoder, GenerationMetadataOwner):
            if restored is None: self.invocation.state_for(decoder).update(self.metadata)
            self.metadata = self.invocation.state_for(decoder)
        self.regional_metadata = {id(owner): ({name: getattr(owner, name) for name in _FIELDS if hasattr(owner, name)}
                                            if owner is not decoder else self.metadata)
                                  for owner in self.metadata_owners}
        for owner in self.metadata_owners:
            if isinstance(owner, GenerationMetadataOwner):
                self.regional_metadata[id(owner)] = self.invocation.state_for(owner)
        self.log_probabilities = [] if restored is None else list(restored["logProbabilities"])
        self.result = None if restored is None else restored["result"]
        self.done = False if restored is None else restored["done"]
        self._standard_completed_contribution = None if restored is None else restored.get("standardContribution")
        self._standard_completion_binding = None
        if self._standard_completed_contribution is not None:
            if not self.done or type(self.result) not in (tuple, list) or len(self.result) != 2:
                raise ValueError("Standard restored contribution has no original completed result")
            self._standard_completion_binding = (id(self.result), id(self.result[0]), id(self.invocation), self._standard_completed_contribution.get("sha256"))
            self.standard_contribution()
        self.closed = False
        self.admitted = False

    def stop_requested(self):
        return any(callable(self.options.get(name)) and self.options[name]() for name in ("cancelled", "steer_check"))

    @torch.no_grad()
    def advance(self):
        if self.done or self.closed:
            return None
        if self.pending_forward is not None:
            if not self.pending_forward.done:
                raise RuntimeError("private forward must join before advancing its owner")
            self.pending_forward = None
        decoder = self.decoder
        previous = [(owner, {name: getattr(owner, name, _ABSENT) for name in _FIELDS})
                    for owner in self.legacy_metadata_owners]
        # Unknown extension metadata still follows the old serial-only path.
        # Such a session cannot become a concurrent worker candidate.
        for owner in self.legacy_metadata_owners:
            for name in _FIELDS:
                value = self.regional_metadata[id(owner)].get(name, _ABSENT)
                if value is _ABSENT:
                    if hasattr(owner, name):
                        delattr(owner, name)
                else:
                    setattr(owner, name, value)
        pager = decoder._working_pager()
        scope = pager.activate(self.stop_requested) if pager is not None else nullcontext()
        try:
            with self.invocation.activate(), scope:
                if not self.admitted:
                    # The actual shared generation loop grows history under
                    # ResourcePolicy; it is not an attention-tile allocation.
                    self.admitted = True
                try:
                    event = next(self.iterator)
                except StopIteration as stopped:
                    self.result = stopped.value
                    from .standard_connected_learning import has_standard_learning_owners
                    if has_standard_learning_owners(decoder):
                        from .standard_regional_eligibility import take_standard_contribution
                        self._standard_completed_contribution = take_standard_contribution(self.result[0])
                        if self._standard_completed_contribution is not None:
                            self._standard_completion_binding = (id(self.result), id(self.result[0]), id(self.invocation),
                                self._standard_completed_contribution["sha256"])
                    self.done = True
                    return None
                if "forwardRequest" in event:
                    if not self.staged_forwards:
                        raise RuntimeError("ordinary private generation received an unexpected worker request")
                    self.pending_forward = event["forwardRequest"]
                if event.get("internal") is not True:
                    self.log_probabilities.append(float(event["logProbability"]))
                return event
        except NativeGenerationSuspended as suspended:
            # The exception's cursor, not this exhausted generator, owns the
            # cache until its exact private search snapshot has been persisted.
            self.cache_owner[0] = None
            self.suspended_cursor = suspended.cursor
            self.close()
            raise
        except BaseException as error:
            try:
                self.close()
            except BaseException as cleanup:
                # The live session remains the original caller's retirement
                # operand. Do not turn an actual Stop into a branch failure.
                if getattr(error, "cleanup_error", None) is None:
                    error.cleanup_error = cleanup
            raise
        finally:
            for owner, state in previous:
                self.regional_metadata[id(owner)] = {name: getattr(owner, name) for name in _FIELDS if hasattr(owner, name)}
                for name, value in state.items():
                    if value is _ABSENT:
                        if hasattr(owner, name):
                            delattr(owner, name)
                    else:
                        setattr(owner, name, value)
            self.metadata = self.regional_metadata[id(decoder)]
            if self.done:
                self.close()

    @property
    def stop_reason(self):
        return self.metadata.get("last_generation_stop_reason", "unknown")

    def layer_loop_evidence(self):
        """Include genuinely executed nested regions, not just root geometry."""
        reports = {name: state["last_generation_layer_loop"]
            for name, state in self.invocation.metadata_view().items()
            if isinstance(state.get("last_generation_layer_loop"), dict)}
        return {"scope": "private-candidate", "owners": reports, "correctnessProven": False}

    @property
    def mean_log_probability(self):
        count = max(0, int(self.result[0].shape[1] - self.input_ids.shape[1])) if self.result is not None else len(self.log_probabilities)
        values = self.log_probabilities[:count]
        return sum(values) / len(values) if values else None

    def close(self):
        if self.closed:
            # The live iterator may have closed when a cursor was detached,
            # but its original invocation can still fail retirement during
            # the subsequent frozen-snapshot handoff.
            if getattr(self, "_best_work_freeze_invocation_pending", False):
                self.invocation.close_ultra_activity()
                self._best_work_freeze_invocation_pending = False
            return
        if self.pending_forward is not None and self.pending_forward.running:
            raise RuntimeError("private generation must join its forward before cleanup")
        failure = None
        if self.iterator is not None:
            try: self.iterator.close()
            except BaseException as error: failure = error
            else: self.iterator = None
        if self.pending_forward is not None:
            try: self.pending_forward.close()
            except BaseException as error: failure = failure or error
            else: self.pending_forward = None
        live_cache = self.cache_owner[0]
        if live_cache is not None:
            try: live_cache.close()
            except BaseException as error: failure = failure or error
            else: self.cache_owner[0] = None
        if failure is not None: raise failure
        frontier = self._frontier_owner[0]
        if frontier is not None and frontier is not self.suspended_cursor:
            if frontier.retire_discarded_forward_snapshot(live_cache):
                self._frontier_owner[0] = None
        freeze_pending = getattr(self, "_best_work_freeze_invocation_pending", False)
        if self.invocation is not None and (freeze_pending or self.done or self.suspended_cursor is None):
            self.invocation.close_ultra_activity()
            if freeze_pending: self._best_work_freeze_invocation_pending = False
        self.closed = True

    def freeze(self):
        """Transfer the exact joined branch cursor; never replay a prefix."""
        if not self.concurrent_metadata_safe:
            raise ValueError("private search cannot snapshot opaque extension metadata")
        if getattr(self, "_best_work_freeze_started", False):
            raise RuntimeError("private search cannot issue a second copy of its frozen frontier")
        # Allocate the exact recovery record before detaching the first
        # cursor, so no later callback needs to reconstruct the owner.
        captured = {"cursor": None, "invocation": {}}
        self._best_work_freeze_started = True
        try:
            if not self.done and self.suspended_cursor is None:
                if self.pending_forward is not None:
                    if self.pending_forward.running or self.pending_forward.done:
                        raise RuntimeError("completed/in-flight forward must reach its owner activity boundary before snapshot")
                    cursor = self._frontier_owner[0]
                    if cursor is None: raise RuntimeError("ready private forward lost its exact pre-compute frontier")
                    self.suspended_cursor = cursor
                    # Only transfer the slot if the cursor is taking that
                    # exact cache. Ultra instead hands off its separate COW
                    # cache, leaving the original live cache for close().
                    if self.cache_owner[0] is cursor.cache:
                        self.cache_owner[0] = None
                    self.close()
                else:
                    self._freeze_requested = True
                    try:
                        self.advance()
                    except NativeGenerationSuspended:
                        pass
                    if not self.done and self.suspended_cursor is None:
                        raise RuntimeError("private generation did not stop at an exact activity frontier")
            captured["cursor"] = None if self.done else self.suspended_cursor
            self._best_work_freeze_invocation_pending = True
            self.invocation.snapshot_into(captured["invocation"])
            captured["logProbabilities"] = list(self.log_probabilities)
            captured["result"] = self.result if self.done else None
            captured["done"] = self.done
            contribution = self.standard_contribution() if self.done else None
            if contribution is not None: captured["standardContribution"] = contribution
            # Successful handoff acknowledges both live sides, even for a
            # restored, already-done session that never advanced its iterator.
            self.close()
            return captured
        except BaseException as error:
            if not self.done:
                captured["cursor"] = self.suspended_cursor
                if self.suspended_cursor is not None:
                    self._best_work_freeze_invocation_pending = True
            if captured["cursor"] is not None or captured["invocation"]:
                error.best_work_unreturned_frozen = captured
            raise

    def standard_contribution(self):
        """Exact completion cargo survives auto-close; no frame is reopened."""
        contribution = self._standard_completed_contribution
        if contribution is None: return None
        if (not self.done or self.result is None or self._standard_completion_binding !=
                (id(self.result), id(self.result[0]), id(self.invocation), contribution.get("sha256"))):
            raise ValueError("Standard completed contribution lost its original result/frame binding")
        from .standard_regional import standard_regional_for
        from .standard_regional_eligibility import validate_snapshot
        runtime = standard_regional_for(self.decoder)
        if runtime is None:
            from .standard_connected_learning import validate_connected_contribution
            from .standard_connected_runtime import ConnectedStandardBestPickBinding
            validate_connected_contribution(contribution, self.decoder, generated=self.result[0])
            binding = getattr(self.invocation, "connected_standard_best_pick_binding", None)
            if binding is not None and type(binding) is not ConnectedStandardBestPickBinding:
                raise ValueError("connected Standard completion has an untyped private branch")
            branch = None if binding is None else binding.require(self.decoder)
            if any(leaf["snapshot"]["source"]["branchId"] != branch for leaf in contribution["leaves"]):
                raise ValueError("connected Standard completion changed its actual original branch")
            return contribution
        binding = getattr(self.invocation, "standard_best_pick_binding", None)
        if contribution["source"]["branchId"] != (None if binding is None else binding.require(self.decoder)):
            raise ValueError("Standard completion cargo changed its actual original branch")
        import weakref
        reference = getattr(runtime._modules.get("sensory"), "_brain", None)
        brain = reference() if type(reference) is weakref.ReferenceType else None
        return validate_snapshot(contribution, runtime, generated=self.result[0], brain_id=None if brain is None else brain.brain_id)
