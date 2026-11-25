"""Actual Standard action-selection transitions, retained as ledger DATA.

These records are not predictions, rewards or learner/permission receipts.
They retain the one regional transition which really preceded an action-head
call. Later observed-association learning must separately acquire the current
same-Root native16 learner and authenticate the saved ledger prefix.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from functools import wraps
import hashlib
import json
import math
import threading
import weakref

import torch

from .standard_regional import StandardRegionalState, standard_regional_for
from .standard_regional_tensor_read import standard_source_read_fence, standard_runtime_source_fence
from .standard_regional_tensor_read import _binding


FORMAT = "omni-standard-action-selection"
ACTION_FORMAT = "omni-standard-selected-action-source"
FIELD = "standardSelection"
_ACTIVE = ContextVar("omni_standard_actual_action_selection", default=None)
_ADMISSION = ContextVar("omni_standard_selection_source_admission", default=None)
_KEY, _SCOPES, _TRANSITIONS = object(), weakref.WeakSet(), weakref.WeakSet()
_TRANSITION_ORIGINS = weakref.WeakKeyDictionary()
_SCOPE_ORIGINS, _CLOSED_SCOPES = weakref.WeakKeyDictionary(), weakref.WeakSet()
_PENDING = "_standard_action_source_custodies"


def data_sha(value):
    digest = hashlib.sha256()
    for part in json.JSONEncoder(sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).iterencode(value):
        digest.update(part.encode("utf-8"))
    return digest.hexdigest()


def metadata_bound(value, parents=None):
    if parents is None: parents = set()
    kind = type(value)
    if kind is str: return 128 + 8 * len(value)
    if value is None or kind in (bool, int): return 128
    if kind is float:
        if not math.isfinite(value): raise ValueError("Standard action source contains nonfinite DATA")
        return 128
    if kind not in (dict, list, tuple) or id(value) in parents:
        raise ValueError("Standard action source is not closed, acyclic DATA")
    parents.add(id(value))
    try:
        if kind is dict:
            if any(type(key) is not str for key in value): raise ValueError("Standard action DATA keys changed")
            return 256 + sum(metadata_bound(key, parents) + metadata_bound(part, parents) for key, part in value.items())
        return 128 + sum(metadata_bound(part, parents) for part in value)
    finally: parents.remove(id(value))


class _SourceAdmission:
    """Pre-return custody for ONLY this canonical ResourcePolicy RAM call."""
    def __init__(self, policy, count, purpose):
        from .offload import ResourcePolicy
        if type(policy) is not ResourcePolicy or type(count) is not int or count < 1:
            raise ValueError("Standard action activity requires its actual bounded policy")
        self.policy, self.count, self.purpose = policy, count, purpose
        self.ledger, self.reserve = policy.shared_ledger, ResourcePolicy.reserve_ram
        self.lease, self.pending, self.error, self.started = None, False, None, False

    def _lower(self, value):
        from .offload import _PolicyResourceLease
        from .shared_resource_ledger import SharedAllocationLease
        if type(value) is _PolicyResourceLease: value = value._lease
        return value if (type(value) is SharedAllocationLease and value.kind == "ram" and value.ledger is self.ledger) else None

    def acquire(self):
        from .offload import NeuralStateResourcePause
        if self.started: raise RuntimeError("Standard action admission cannot reserve twice after an unknown return")
        self.started, self.pending = True, True
        token = _ADMISSION.set(_ACTIVE.get())
        try:
            result = self.reserve(self.policy, self.count, self.purpose)
            self.lease = self._lower(result)
            if self.lease is None: raise ValueError("Standard action RAM returned another original lower lease")
            self.pending = False
        except BaseException as error:
            self.error = error
            trace = error.__traceback__
            while trace is not None:
                frame = trace.tb_frame
                if (frame.f_code is self.reserve.__code__ and frame.f_locals.get("self") is self.policy
                        and frame.f_locals.get("estimated_bytes") == self.count
                        and frame.f_locals.get("operation") == self.purpose):
                    lower = self._lower(frame.f_locals.get("lease"))
                    if lower is not None:
                        self.lease, self.pending = lower, False
                        break  # This original outer admission, never a later nested grant.
                    elif (type(error) is NeuralStateResourcePause and "lease" not in frame.f_locals
                            and type(frame.f_locals.get("status")) is dict
                            and error.status == frame.f_locals["status"] and error.status.get("memoryPressure") is True):
                        self.pending = False
                trace = trace.tb_next
            # The canonical shared-ledger quota checks precede its INSERT.
            # Seeing THAT original typed cause after the real transaction's
            # rollback/close returned proves refusal, not an unknown grant.
            from .shared_resource_ledger import SharedResourceLedger, SharedQuotaPause
            cause = error.__cause__
            trace = cause.__traceback__ if type(cause) is SharedQuotaPause else None
            while trace is not None:
                frame = trace.tb_frame
                if (type(error) is NeuralStateResourcePause and self.lease is None
                        and frame.f_code is SharedResourceLedger.reserve.__code__ and frame.f_locals.get("self") is self.ledger
                        and frame.f_locals.get("owner") == self.policy.shared_resource_owner_id
                        and frame.f_locals.get("kind") == "ram" and frame.f_locals.get("byte_count") == self.count
                        and error.status.get("sharedQuota") == cause.status):
                    self.pending = False
                trace = trace.tb_next
            raise
        finally: _ADMISSION.reset(token)

    def close(self):
        if self.pending:
            error = RuntimeError("Standard action retains unresolved original RAM admission")
            error.retirement_owner, error.operation_error = self, self.error
            raise error
        if self.lease is not None:
            self.lease.release()
            self.lease = None

    def release(self): self.close()


def actual_routes(brain):
    """Only the actual application, never borrowed/inherited contributor DATA."""
    from .connected_execution_owner import current_standard_source, require_not_borrowed_standard_learner
    if current_standard_source(brain.decoder) is not None: return ()
    require_not_borrowed_standard_learner(brain)
    runtime = standard_regional_for(brain.decoder)
    if runtime is not None:
        sensory = runtime._modules.get("sensory")
        if sensory is None: raise ValueError("Standard action source has no original sensory owner")
        sensory._require_runtime()
        reference = sensory.__dict__.get("_brain")
        if (type(reference) is not weakref.ReferenceType or reference() is not brain
                or runtime.working_pager is not brain.working_attention_pager
                or runtime.working_pager.resource_policy is not brain.resource_policy):
            raise ValueError("Standard action source split from its actual Brain/pager")
        return ((None, runtime),)
    from .standard_connected_runtime import require_connected_standard_application
    return tuple((route, route.require(brain.decoder)[1]) for route in require_connected_standard_application(brain))


def _frame():
    from .generation_invocation import current_generation_invocation
    return current_generation_invocation()


class _Transition:
    def __init__(self, key, scope, route, runtime, inputs, state, context, best_pick):
        if key is not _KEY: raise TypeError("Standard transition has no actual selection issuer")
        self.scope, self.route, self.runtime = scope, route, runtime
        self.inputs, self.state, self.context, self.best_pick = inputs, state, context, best_pick
        frame = _frame()
        self.frame = None if frame is None else weakref.ref(frame)
        self.payload, self.closed = None, False
        self.admission = None
        self.promise = None
        _TRANSITIONS.add(self)

    def prepare(self):
        scope, runtime = self.scope.require(), self.runtime
        state = self.state
        if (torch.is_grad_enabled() or type(self.inputs) is not torch.Tensor or self.inputs.shape != (1, runtime.width)
                or type(state) is not StandardRegionalState or not self.inputs.is_floating_point()
                or type(self.best_pick) is not bool or self.context is not None and
                    (type(self.context) is not torch.Tensor or self.context.shape != self.inputs.shape
                     or self.context.device != self.inputs.device or self.context.dtype != self.inputs.dtype)):
            raise ValueError("Standard selected transition differs from its actual one-row inference")
        if self.inputs.device.type == "cpu":
            state.validate(runtime, batch=1, device=self.inputs.device, dtype=self.inputs.dtype)
        self.originals = (self.inputs, state.activity, state.recent_input) + (() if state.branches is None else (state.branches,)) + (() if self.context is None else (self.context,))
        with standard_source_read_fence(self.originals), standard_runtime_source_fence(runtime):
            self.signature = runtime.generation_signature()
            self.bindings = tuple(_binding(value) for value in self.originals)
            source_metadata = {"owner": runtime.owner_id, "geometry": dict(runtime.geometry),
                "route": None if self.route is None else self.route.record(), "dtype": str(self.inputs.dtype),
                "bestPick": self.best_pick, "position": state.position}
            _TRANSITION_ORIGINS[self] = (runtime, self.signature, self.bindings, self.frame, None, data_sha(source_metadata))
            count = sum(value.numel() for value in self.originals) + runtime.width
            scalar_bytes = max(value.element_size() for value in self.originals)
            # Per-token custody is actual typed activity, not future Python
            # floats/JSON. Include the readout and one allocator/copy window.
            typed_bytes = count * max(4, scalar_bytes)
            metadata_bytes = 32768 + 4 * metadata_bound(source_metadata) + 2048 * len(self.originals)
            self.admission = _SourceAdmission(scope.policy, metadata_bytes + 2 * typed_bytes + 65536,
                "Standard actual selected-transition typed activity and bounded metadata")
            self.admission.acquire()
            self._admit_original_device(2 * typed_bytes + 65536, self.originals)
            self.require_original()
            from .generation_history import _HistoryPromise
            self.promise = _HistoryPromise(self.admission)
            def clone(value):
                result = value.detach().clone()
                self.promise.bind(result)
                return result
            # Own ONLY bounded activity clones. Defer device readback/JSON
            # until the real head actually proposes an outward typed effect.
            # No learned tensor/model copy or new live historical frontier.
            self.payload = {"owner": runtime.owner_id, "geometry": dict(runtime.geometry),
                "route": None if self.route is None else self.route.record(), "dtype": str(self.inputs.dtype),
                "bestPick": self.best_pick, "input": clone(self.inputs),
                "context": None if self.context is None else clone(self.context),
                "before": {"position": state.position, "activity": clone(state.activity),
                    "recentInput": clone(state.recent_input),
                    "branches": None if state.branches is None else clone(state.branches)}, "readout": None}
            original = _TRANSITION_ORIGINS[self]
            _TRANSITION_ORIGINS[self] = (*original[:4], tuple(_binding(value) for value in self._values()), original[5])

    def require_original(self, *, finite=True):
        self.scope.require()
        original = _TRANSITION_ORIGINS.get(self)
        if (self not in _TRANSITIONS or self.closed or self.runtime.generation_signature() != self.signature
                or original is None or original[:4] != (self.runtime, self.signature, self.bindings, self.frame)
                or tuple(_binding(value) for value in self.originals) != original[2]):
            raise ValueError("Standard actual action-selection transition changed across admission")
        if finite: self.state.validate(self.runtime, batch=1, device=self.inputs.device, dtype=self.inputs.dtype)
        actual = (self.inputs, self.state.activity, self.state.recent_input) + (
            () if self.state.branches is None else (self.state.branches,)) + (() if self.context is None else (self.context,))
        metadata = {"owner": self.runtime.owner_id, "geometry": dict(self.runtime.geometry),
            "route": None if self.route is None else self.route.record(), "dtype": str(self.inputs.dtype),
            "bestPick": self.best_pick, "position": self.state.position}
        if tuple(_binding(value) for value in actual) != original[2] or data_sha(metadata) != original[5]:
            raise ValueError("Standard selected transition replaced its original input/frontier metadata")

    def _admit_original_device(self, byte_count, values):
        """Existing pager/device policy, before new accelerator allocations."""
        if self.inputs.device.type == "cpu": return  # The held RAM promise remains the CPU admission.
        self.require_original(finite=False)
        pager = self.runtime.working_pager
        original = (pager, pager.compute_device, torch.device(self.scope.brain.device), self.frame)
        with standard_source_read_fence(values), standard_runtime_source_fence(self.runtime), \
                self.runtime._operation("selected-transition-device-admission"):
            token = _ADMISSION.set(self.scope)
            try:
                # No generator is called here. Existing inference/speech RNG
                # remains on its actual invocation; no global RNG snapshot or
                # restoration is introduced by this read-only quota boundary.
                self.runtime._admit_device(byte_count, self.inputs.device)
            finally: _ADMISSION.reset(token)
        if original != (self.runtime.working_pager, pager.compute_device, torch.device(self.scope.brain.device), self.frame):
            raise ValueError("Standard capture changed its actual original device/pager/invocation during admission")
        self.require_original(finite=False)

    def finish(self, output):
        self.require_original(finite=self.inputs.device.type == "cpu")
        if (type(output) is not torch.Tensor or output.shape != (1, self.runtime.width)
                or output.device != self.inputs.device or not output.is_floating_point()):
            raise ValueError("Standard actual selected transition has another readout")
        values = self._values()
        original = _TRANSITION_ORIGINS[self]
        if tuple(_binding(value) for value in values) != original[4]:
            raise ValueError("Standard prepared capture activity changed before its readout allocation")
        with standard_source_read_fence((*self.originals, *values, output)):
            validation_bytes = 2 * sum(value.numel() for value in self.originals)
            self._admit_original_device(65536 + validation_bytes + 2 * output.numel() * output.element_size(),
                (*self.originals, *values, output))
            self.require_original()
            if not bool(torch.isfinite(output).all()): raise ValueError("Standard actual selected readout is nonfinite")
            self.payload["readout"] = output.detach().clone()
            self.promise.bind(self.payload["readout"])
        values = self._values()
        original = _TRANSITION_ORIGINS[self]
        _TRANSITION_ORIGINS[self] = (*original[:4], tuple(_binding(value) for value in values), original[5])
        self.inputs = self.state = self.context = None
        self.originals = ()
        self.scope.adopt(self)

    def _values(self):
        payload = self.payload
        before = payload["before"]
        return (payload["input"], before["activity"], before["recentInput"]) + (
            () if before["branches"] is None else (before["branches"],)) + (
            () if payload["context"] is None else (payload["context"],)) + (
            () if payload["readout"] is None else (payload["readout"],))

    def plain(self):
        self.scope.require()
        original = _TRANSITION_ORIGINS.get(self)
        if (original is None or self.closed or self.payload["readout"] is None
                or original[:4] != (self.runtime, self.signature, self.bindings, self.frame)
                or self.runtime.generation_signature() != self.signature
                or tuple(_binding(value) for value in self._values()) != original[4]):
            raise ValueError("Standard selected transition replaced its original admitted activity")
        payload, before = self.payload, self.payload["before"]
        metadata = {key: payload[key] for key in ("owner", "geometry", "route", "dtype", "bestPick")}
        metadata["position"] = before["position"]
        if data_sha(metadata) != original[5]:
            raise ValueError("Standard selected transition changed its private original geometry/mode/frontier")
        with standard_source_read_fence(self._values()), standard_runtime_source_fence(self.runtime):
            result = {key: payload[key] for key in ("owner", "geometry", "route", "dtype", "bestPick")}
            result.update(input=payload["input"].cpu().tolist(),
                context=None if payload["context"] is None else payload["context"].cpu().tolist(),
                before={"position": before["position"], "activity": before["activity"].cpu().tolist(),
                    "recentInput": before["recentInput"].cpu().tolist(),
                    "branches": None if before["branches"] is None else before["branches"].cpu().tolist()},
                sourceDigests=[self.runtime.source_digest(value) for value in self._values()[:-1]],
                readout=payload["readout"].cpu().tolist())
            result["transitionSha256"] = data_sha(result)
            return result

    def serialization_bound(self):
        """Only the host's actual outward action prepays numerical JSON."""
        self.scope.require()
        original = _TRANSITION_ORIGINS.get(self)
        if (original is None or self.closed or self.payload["readout"] is None
                or tuple(_binding(value) for value in self._values()) != original[4]):
            raise ValueError("Standard action serialization replaced its actual admitted tensors")
        payload = self.payload
        metadata = {key: payload[key] for key in ("owner", "geometry", "route", "dtype", "bestPick")}
        metadata["position"] = payload["before"]["position"]
        if data_sha(metadata) != original[5]: raise ValueError("Standard actual serialization geometry/mode changed")
        return 131072 + 512 * sum(value.numel() for value in self._values()) + 4 * metadata_bound(metadata)

    def close(self):
        self.payload = self.inputs = self.state = self.context = None
        self.originals = ()
        if self.promise is not None: self.promise.close()
        elif self.admission is not None: self.admission.close()
        _TRANSITION_ORIGINS.pop(self, None)
        self.closed = True


class _SelectionScope:
    def __init__(self, key, brain, routes):
        if key is not _KEY: raise TypeError("Standard selection has no actual caller issuer")
        self.brain, self.decoder, self.policy, self.routes = brain, brain.decoder, brain.resource_policy, routes
        self.thread, self.latest, self.pending, self.closed = threading.get_ident(), {}, [], False
        _SCOPES.add(self)
        _SCOPE_ORIGINS[self] = brain, brain.decoder, brain.resource_policy, self.thread

    def require(self):
        from .generation_invocation import GenerationInvocation
        frame = _frame()
        # Existing joined forwards propagate this SAME private ContextVar and
        # activate their actual independent invocation. They may record read-
        # only activity, never publish actions or acquire a learner here.
        pure_joined = (type(frame) is GenerationInvocation
            and any(owner is self.decoder for owner in frame.owners.values()) and not torch.is_grad_enabled())
        if (self not in _SCOPES or self.closed or _ACTIVE.get() is not self
                or _ADMISSION.get() is self
                or threading.get_ident() != self.thread and not pure_joined
                or self.brain.decoder is not self.decoder or self.brain.resource_policy is not self.policy
                or _SCOPE_ORIGINS.get(self) != (self.brain, self.decoder, self.policy, self.thread)
                or tuple((id(route.runtime()) if route is not None else id(runtime), None if route is None else route.record())
                    for route, runtime in self.routes) != tuple((id(runtime), None if route is None else route.record())
                    for route, runtime in actual_routes(self.brain))):
            raise ValueError("Standard selection lost the actual same-Root application/caller")
        return self

    def adopt(self, transition):
        self.require()
        key = transition.runtime, transition.frame
        previous = self.latest.get(key)
        if previous is not None:
            previous.close()
            self.pending.remove(previous)
        self.latest[key] = transition

    def retire_dead_frames(self):
        if threading.get_ident() != self.thread: return  # The actual wave joins before host retirement.
        for key, value in tuple(self.latest.items()):
            if value.frame is not None and value.frame() is None:
                value.close(); self.pending.remove(value); del self.latest[key]

    def close(self):
        if threading.get_ident() != self.thread: raise ValueError("Standard selection cleanup is original-host only")
        while self.pending:
            self.pending[0].close(); self.pending.pop(0)
        self.latest.clear()
        self.closed = True
        _CLOSED_SCOPES.add(self)


def retry_standard_action_cleanup(brain):
    pending = brain.__dict__.get(_PENDING, [])
    while pending_standard_action_selection(brain) is not None:
        pending[0].close(); pending.pop(0)


def pending_standard_action_selection(brain):
    """Actual capture/RAM cleanup only; never a Source or action permission."""
    pending = brain.__dict__.get(_PENDING, [])
    while pending:
        scope = pending[0]
        if type(scope) is not _SelectionScope or scope not in _SCOPES:
            raise ValueError("Standard selection cleanup contains another actual issuer")
        if scope in _CLOSED_SCOPES:
            pending.pop(0); continue
        if _SCOPE_ORIGINS.get(scope) != (brain, brain.decoder, brain.resource_policy, threading.get_ident()):
            raise ValueError("Standard selection cleanup belongs to another actual Root/thread")
        return scope
    return None


def standard_action_lifetime(function):
    @wraps(function)
    def invoke(brain, *args, **kwargs):
        existing = _ACTIVE.get()
        if existing is not None:
            if existing.brain is not brain: raise ValueError("Standard selection scopes cannot borrow another Root")
            existing.require()
            return function(brain, *args, **kwargs)
        from .standard_action_outcome import retry_standard_observed_outcome_cleanup
        retry_standard_observed_outcome_cleanup(brain)
        routes = actual_routes(brain)
        if not routes: return function(brain, *args, **kwargs)
        retry_standard_action_cleanup(brain)
        scope = _SelectionScope(_KEY, brain, routes)
        pending = brain.__dict__.setdefault(_PENDING, [])
        pending.append(scope)  # BEFORE the first transition admission.
        token = _ACTIVE.set(scope)
        try: return function(brain, *args, **kwargs)
        finally:
            try:
                scope.close()
                pending.remove(scope)
            finally: _ACTIVE.reset(token)
    return invoke


@contextmanager
def capture_standard_transition(runtime, inputs, state, *, context=None, best_pick=False):
    scope = _ACTIVE.get()
    if scope is None or torch.is_grad_enabled():
        yield None; return
    scope.require()
    scope.retire_dead_frames()
    route = next((route for route, actual in scope.routes if actual is runtime), None)
    if not any(actual is runtime for _route, actual in scope.routes):
        yield None; return
    transition = _Transition(_KEY, scope, route, runtime, inputs, state, context, best_pick)
    scope.pending.append(transition)  # Pre-return RAM custody, including refusals.
    try:
        transition.prepare()
        yield transition
    except BaseException:
        transition.close()
        scope.pending.remove(transition)
        key = transition.runtime, transition.frame
        if scope.latest.get(key) is transition: del scope.latest[key]
        raise


def _effect(action):
    from .native_action_protocol import action_fingerprint
    if action.get("toolId") == "modality.imagine":
        arguments = dict(action.get("arguments", {}))
        arguments.pop("neuralActionId", None); arguments.pop("chatTurnId", None)
        action = {**action, "arguments": arguments}
    return action_fingerprint(action)


def bind_selection_proposals(brain, actions, cue, *, turn_id):
    """The THREE actual action-head callers invoke this before registration.

    A private proposal is recorded as computation DATA, not an admitted effect.
    Only publish_registered_selection below binds the real emitted action id.
    """
    scope = _ACTIVE.get()
    if scope is None: return
    scope.require()
    if threading.get_ident() != scope.thread: raise ValueError("Standard actual action selection is host-only")
    actions = tuple(action for action in actions if type(action) is dict
        and type(action.get("toolId")) is str and type(action.get("action")) is str and action.get("kind") != "ponder")
    if not actions: return
    if scope.brain is not brain or type(turn_id) is not str or not turn_id:
        raise ValueError("Standard actual selection has another Root/turn")
    frame = _frame()
    frame_key = None if frame is None else weakref.ref(frame)
    transitions = [scope.latest.get((runtime, frame_key)) for _route, runtime in scope.routes]
    if not any(transitions): return  # A latent-only operation did not execute a regional transition.
    if any(value is None or value.payload is None for value in transitions):
        raise ValueError("Standard selected Root omitted an actual retained regional contributor")
    from .conversation_ledger import NeuralConversationLedger
    ledger = brain.conversation
    if type(ledger) is not NeuralConversationLedger or ledger.brain_id != brain.brain_id:
        raise ValueError("Standard action selection has another actual ledger")
    if (type(cue) is not torch.Tensor or cue.shape != (1, brain.config.d_model)
            or not bool(torch.isfinite(cue).all())):
        raise ValueError("Standard action heads lost their actual one-row cue")
    admission = _SourceAdmission(scope.policy, 262144 + cue.numel() * 1024 +
        sum(value.serialization_bound() for value in transitions) + 4 * sum(metadata_bound(action) for action in actions),
        "Standard original action-selection ledger DATA publication")
    scope.pending.append(admission)
    originals = (cue,)
    first = scope.routes[0][1]
    with standard_source_read_fence(originals), standard_runtime_source_fence(first):
        seal = first.source_digest(cue)
        admission.acquire()
        scope.require()
        if first.source_digest(cue) != seal: raise ValueError("Standard selected cue changed during source admission")
        data = {"format": FORMAT, "version": 1, "brainId": brain.brain_id, "turnId": turn_id,
            "cue": cue.detach().cpu().tolist(), "cueSha256": seal,
            "transitions": [value.plain() for value in transitions],
            "selectionBoundary": "actual-action-head-call-before-registration",
            "creditRule": "one-original-regional-transition-current-weights-observed-association-only"}
        identity = data_sha(data)
        identifier = "standard-action-selection:" + identity
        record = {"id": identifier, "kind": FORMAT, "version": 1, "brainId": brain.brain_id,
            "turnId": turn_id, "created_at": datetime.now(timezone.utc).isoformat(),
            "attention_epoch": brain._attention_epoch(), "selection": data, "selectionSha256": identity}
        reference = ledger.entry_reference("trace", identifier)
        if reference is None:
            ledger.append("trace", (record,))
            reference = ledger.entry_reference("trace", identifier)
        if reference is None or reference["sourceDigest"] != NeuralConversationLedger._payload_sha(record):
            # Recorded timestamps may differ on a genuine idempotent revisit.
            stored = ledger.payload_by_id("trace", identifier)
            if stored is None or stored.get("selectionSha256") != identity or data_sha(stored.get("selection")) != identity:
                raise ValueError("Standard actual selection has no exact original ledger acknowledgement")
        for action in actions:
            if type(action) is not dict: raise ValueError("Standard selection proposals are not actual closed actions")
            if type(action.get("toolId")) is str and type(action.get("action")) is str and action.get("kind") != "ponder":
                action[FIELD] = {"format": FORMAT + "-reference", "version": 1,
                    "source": dict(reference), "selectionSha256": identity, "effectSha256": _effect(action)}
    admission.close(); scope.pending.remove(admission)


def publish_registered_selection(brain, action, *, turn_id=None, ledger=None):
    """Bind only the caller's actual registered/selected action, never a reward."""
    reference = action.get(FIELD) if type(action) is dict else None
    if reference is None: return
    scope = _ACTIVE.get()
    if scope is None or scope.brain is not brain:
        raise ValueError("Standard selected action has no original current caller")
    scope.require()
    if threading.get_ident() != scope.thread: raise ValueError("Standard action publication is host-only")
    if (type(reference) is not dict or set(reference) != {"format", "version", "source", "selectionSha256", "effectSha256"}
            or reference["format"] != FORMAT + "-reference" or reference["version"] != 1
            or type(reference["version"]) is not int
            or reference["effectSha256"] != _effect(action)):
        raise ValueError("Standard selected effect changed after its actual action-head call")
    source = reference["source"]
    if (type(source) is not dict or source.get("sourceRef") != "trace:standard-action-selection:" + reference["selectionSha256"]
            or brain.conversation.entry_reference("trace", source["sourceRef"][6:]) != source):
        raise ValueError("Standard emitted action lost its actual original selection source")
    row = brain.conversation.connection.execute("SELECT length(CAST(payload_json AS BLOB)) FROM entries WHERE entry_key=?",
        (source["sourceRef"],)).fetchone()
    if row is None or type(row[0]) is not int or row[0] < 2: raise ValueError("Standard selected source disappeared")
    admission = _SourceAdmission(scope.policy, 262144 + 48 * row[0], "Standard selected action binding and original source read")
    scope.pending.append(admission)
    try:
        admission.acquire(); scope.require()
        original = brain.conversation.payload_by_id("trace", source["sourceRef"][6:])
        if (original is None or original.get("brainId") != brain.brain_id
                or data_sha(original.get("selection")) != reference["selectionSha256"]
                or brain.conversation.entry_reference("trace", source["sourceRef"][6:]) != source):
            raise ValueError("Standard selected action cannot borrow another selection/source")
        actual_turn = original.get("turnId")
        if type(actual_turn) is not str or not actual_turn or turn_id is not None and actual_turn != turn_id:
            raise ValueError("Standard emitted action changed its original turn")
        from .native_action_protocol import NativeActionEmissionLedger, action_fingerprint
        if ledger is not None and (type(ledger) is not NativeActionEmissionLedger or ledger.turn_id != actual_turn
                or not any(value is action for value in ledger.actions.values())):
            raise ValueError("Standard action source is not its actual registered emission")
        identifier = action.get("actionId")
        expected = hashlib.sha256((actual_turn + ":" + action_fingerprint(action)).encode()).hexdigest()[:32]
        if identifier != expected: raise ValueError("Standard action lost the real per-turn emission identity")
        binding_id = "standard-selected-action:" + identifier
        record = {"id": binding_id, "kind": ACTION_FORMAT, "version": 1, "brainId": brain.brain_id,
            "turnId": actual_turn, "actionId": identifier, "selectionSource": dict(source),
            "selectionSha256": reference["selectionSha256"], "effectSha256": reference["effectSha256"],
            "actionKind": action["kind"], "toolId": action["toolId"], "action": action["action"],
            "selectionStep": action["selectionStep"], "selectionPhase": action["selectionPhase"],
            "created_at": datetime.now(timezone.utc).isoformat(), "attention_epoch": brain._attention_epoch()}
        old = brain.conversation.payload_by_id("trace", binding_id)
        if old is None: brain.conversation.append("trace", (record,))
        elif any(old.get(key) != record[key] for key in record if key not in ("created_at", "attention_epoch")):
            raise ValueError("Standard registered action conflicts with its original selected source")
        action.pop(FIELD, None)  # Internal DATA pointer, never a new host wire/permission field.
    finally:
        admission.close(); scope.pending.remove(admission)


def publish_current_registered_selection(action):
    """The existing real emission function covers selected Best Pick replay."""
    scope = _ACTIVE.get()
    if scope is not None and type(action) is dict and FIELD in action:
        publish_registered_selection(scope.brain, action)


__all__ = ["standard_action_lifetime", "capture_standard_transition", "bind_selection_proposals",
    "publish_registered_selection", "actual_routes", "retry_standard_action_cleanup",
    "pending_standard_action_selection", "publish_current_registered_selection"]
