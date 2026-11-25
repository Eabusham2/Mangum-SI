"""One owned Ultra lookahead prefix; the real decoder still commits its trial."""
from __future__ import annotations

import threading

import torch

from .generation_invocation import GenerationInvocation, current_generation_invocation
from .ultra_native_cortical_runtime import ACTIVITY_FIELD, UltraForwardTrial, UltraGenerationActivity, _tensor_digest


_READOUT_FIELDS = ("last_region_activity", "last_expert_activation", "last_expert_execution",
                   "last_generation_layer_loop", "last_generation_neural_state")


class UltraLookaheadFrame:
    def __init__(self, root, parent=None):
        origin = current_generation_invocation()
        if (type(origin) is not GenerationInvocation or torch.is_grad_enabled()
                or getattr(origin, "ultra_best_pick_branch_id", None) is not None):
            raise ValueError("Ultra lookahead needs one original read-only visible invocation")
        if parent is None:
            prior = source = origin.state_for(root).get(ACTIVITY_FIELD)
            if type(source) is not UltraGenerationActivity:
                raise ValueError("Ultra lookahead needs its original accepted activity")
            revision, sessions = source._revision, source.sessions
        else:
            if (type(parent) is not UltraLookaheadFrame or parent.root is not root or parent.origin is not origin
                    or parent.closed or parent.delivered or parent.trial is None
                    or parent.trial.closed or parent.trial.committed):
                raise ValueError("Ultra lookahead successor needs its private predecessor trial")
            prior, source = parent.activity, parent.trial.candidate
            revision, sessions = prior._revision + 1, source.sessions
        pending = source.pending
        if (source.root() is not root or source._closed or source._retired or source.branch_id is not None
                or source._phase is not None or source._trial_readers
                or type(pending) is not dict or pending["windowStart"] or pending["exactCount"]
                or pending["exactId"] is not None or pending["observationIds"] or pending["internalCycle"]
                or pending["batch"] != 1 or not sessions
                or any(key not in sessions or sessions[key].frontier != pending["generatedLength"]
                       for key in source.regions)):
            raise ValueError("Ultra lookahead cannot forecast shifted source, internal cycles or observations")
        self.root, self.origin, self.parent = root, origin, parent
        self._thread = threading.get_ident()
        self._prior, self._revision, self._sessions, self._prior_pending = prior, revision, sessions, pending
        self.window = self.cache = self.state = self.trial = self._retired = None
        self.closed = self.delivered = False
        self.frame = GenerationInvocation(((origin.names[key], owner) for key, owner in origin.owners.items()),
            restored={name: {} for name in origin.names.values()})
        self.activity = source.fork()
        self.frame.state_for(root)[ACTIVITY_FIELD] = self.activity

    def _on_thread(self):
        if self.closed or threading.get_ident() != self._thread:
            raise ValueError("Ultra lookahead crossed its original worker")

    def prepare(self, window):
        self._on_thread()
        if (current_generation_invocation() is not self.frame or self.window is not None
                or type(window) is not torch.Tensor or window.dtype != torch.long
                or window.shape != (1, self._prior_pending["generatedLength"] + 1)
                or _tensor_digest(window[:, :-1]) != self._prior_pending["tokenSha256"]):
            raise ValueError("Ultra lookahead requires one next byte at its original source prefix")
        self.activity.prepare(window, generated_length=int(window.shape[1]), window_start=0)
        self.window = window

    def bind(self, window, cache, state):
        self._on_thread()
        trial = getattr(state, "_ultra_cortical_trial", None)
        if (current_generation_invocation() is not self.frame or self.trial is not None
                or self.window is None or window is not self.window or type(trial) is not UltraForwardTrial
                or trial.root is not self.root or trial.activity is not self.activity or trial.window is not window
                or trial.closed or trial.committed or trial.receipt != self.activity.pending
                or getattr(cache, "_ultra_cortical_activity", None) is not self.activity):
            raise ValueError("Ultra lookahead lost its genuine private target result")
        self.cache, self.state, self.trial = cache, state, trial

    def deliver(self, window, cache, state):
        """Publish the chosen trial owner, not its hypothetical activity update."""
        from .ultra_native_runtime import ultra_generation_signature

        self._on_thread()
        if (current_generation_invocation() is not self.origin or self.delivered or self.trial is None
                or cache is not self.cache or state is not self.state
                or getattr(state, "_ultra_cortical_trial", None) is not self.trial
                or getattr(cache, "_ultra_cortical_activity", None) is not self.activity):
            raise ValueError("Ultra lookahead delivery needs its exact result and visible frame")
        live = self.origin.state_for(self.root)
        private = self.frame.state_for(self.root)
        if (self.parent is not None and (not self.parent.delivered or not self.parent.trial.committed)
                or live.get(ACTIVITY_FIELD) is not self._prior or self._prior._closed or self._prior._retired
                or self._prior._phase is not None or self._prior._trial_readers
                or self._prior._revision != self._revision or self._prior.sessions is not self._sessions
                or self._prior.pending is not self._prior_pending
                or private.get(ACTIVITY_FIELD) is not self.activity or self.activity._closed
                or self.trial.closed or self.trial.committed or self.trial.receipt != self.activity.pending
                or ultra_generation_signature(self.root) != self.trial.learned_signature
                or type(window) is not torch.Tensor or window.dtype != torch.long or window.device != self.window.device
                or window.shape != self.window.shape or _tensor_digest(window) != self.trial.receipt["tokenSha256"]
                or _tensor_digest(self.window) != self.trial.receipt["tokenSha256"]):
            raise ValueError("Ultra lookahead no longer matches the accepted predecessor and exact byte prefix")
        source = getattr(self.origin, "ultra_working_source", None)
        if source is not None:
            source.validate(self.root)
        # Plain dictionaries, with no callbacks between source validation and
        # handoff. The old activity remains owned until scoped retirement.
        for field in _READOUT_FIELDS:
            if field in private:
                live[field] = private[field]
        self._retired = self._prior
        live[ACTIVITY_FIELD] = private.pop(ACTIVITY_FIELD)
        self.delivered = True

    def close(self):
        if self.closed:
            return
        self._on_thread()
        if self.trial is not None and not self.trial.committed:
            self.trial.close()
            if self.trial.candidate._retired:
                self.trial.candidate.close()
        self.frame.close_ultra_activity()
        for field in _READOUT_FIELDS:
            self.frame.state_for(self.root).pop(field, None)
        if self._retired is not None:
            self._retired.close()
            self._retired = None
        self.window = self.cache = self.state = None
        self.closed = True
