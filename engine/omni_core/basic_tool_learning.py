"""Existing typed tool objectives on the SAME actual plain Basic operation.

Structural route enrollment, counters, native derivatives and private RNG
all belong to the original Root captured before this helper runs. No legacy
optimizer, float master, head backup or local restore is created here.
"""
from __future__ import annotations

import json
import math
import threading
import weakref
from contextvars import ContextVar
from typing import Mapping

import torch
import torch.nn.functional as F

from . import basic_tables as T
from .basic_control_batch import basic_control_counters
from .basic_experience_learning import _ObjectiveStorage, _KEY as _OBJECTIVE_KEY, _scalar
from .basic_learning import (basic_domain_for_brain, basic_operation_scope,
    basic_packed_online_step, _current_brain_operation)
from .basic_packed_owner import _Fence, _safe_bytes, _tensor_binding, BasicSourceIntegrityError


_TOOL_KEY = object()
_ACTIVITIES = weakref.WeakKeyDictionary()
_ARGUMENT_SOURCE = ContextVar("omni_actual_basic_argument_objective", default=None)


def basic_tool_learning_enabled(brain):
    """A real enclosing zero rate disables teaching BEFORE any enrollment."""
    domain = basic_domain_for_brain(brain)
    if domain is None: raise TypeError("Basic tool learning requires its actual native brain")
    operation = _current_brain_operation(brain, domain)
    rate = float(brain.config.learning_rate) if operation is None else operation.step.rate
    if not math.isfinite(rate) or rate < 0: raise ValueError("Basic source learning rate must be finite and nonnegative")
    return rate > 0


def _methods(brain, head):
    from .brain import AdaptiveBrain
    from .model import ToolRouteHead, ActionArgumentHead
    methods = (brain.decoder, brain.memory, head, brain.memory_bridge,
        AdaptiveBrain._idea_model_vector, getattr(brain.memory.vector_for_text, "__func__", None),
        ToolRouteHead.forward_internal, ActionArgumentHead.schema_features,
        ActionArgumentHead.supervised_loss, ActionArgumentHead.forward)
    domain = basic_domain_for_brain(brain)
    if domain._connected_rng_bank is None: return methods
    from .basic_connected_plan import require_basic_connected_forest
    from .connected_regions import (ConnectedToolRouteHead, ConnectedArgumentHead,
        _JoinedArgumentCondition, _JoinedArgumentEmbedding, _JoinedArgumentTransition, _JoinedArgumentOutput)
    roots = require_basic_connected_forest(domain)
    if roots["decoder"] is not brain.decoder: raise BasicSourceIntegrityError("Basic tool graph changed its actual joined Root")
    if type(head) is ConnectedToolRouteHead and brain.decoder.tool_route_head is head:
        if (getattr(head.forward_internal, "__func__", None) is not ConnectedToolRouteHead.forward_internal
                or getattr(head.structural_logits, "__func__", None) is not ConnectedToolRouteHead.structural_logits):
            raise BasicSourceIntegrityError("Basic joined tool objective replaced its actual source methods")
        return (*methods, ConnectedToolRouteHead.forward_internal, ConnectedToolRouteHead.structural_logits)
    if type(head) is ConnectedArgumentHead and brain.decoder.action_argument_head is head:
        if (getattr(head.supervised_loss, "__func__", None) is not ActionArgumentHead.supervised_loss
                or getattr(head.forward, "__func__", None) is not ActionArgumentHead.forward):
            raise BasicSourceIntegrityError("Basic joined argument objective replaced its actual source methods")
        return (*methods, _JoinedArgumentCondition.forward, _JoinedArgumentEmbedding.forward,
            _JoinedArgumentTransition.forward, _JoinedArgumentOutput.forward)
    raise TypeError("Basic joined tool learning requires its actual original registered head")


def _head_geometry(brain, head):
    """Existing real head dimensions; a joined view is not one fake matrix."""
    from .model import ToolRouteHead, ActionArgumentHead
    domain = basic_domain_for_brain(brain)
    if domain._connected_rng_bank is None:
        if type(head) is ToolRouteHead: return int(head.internal_query.in_features), int(head.latent_width)
        if type(head) is ActionArgumentHead: return int(head.dimensions), int(head.dimensions + ToolRouteHead.feature_width)
        raise TypeError("Basic tool geometry requires its actual native head")
    from .connected_regions import ConnectedToolRouteHead, ConnectedArgumentHead
    _methods(brain, head)
    width = sum(brain.decoder.widths)
    if type(head) is ConnectedArgumentHead:
        if head.dimensions != width: raise BasicSourceIntegrityError("Basic joined argument geometry changed")
        return width, width + ToolRouteHead.feature_width
    pending, latent = [head], 0
    while pending:
        current = pending.pop()
        if type(current) is ConnectedToolRouteHead:
            pending.extend(region.decoder.tool_route_head for region in current.regions)
        elif type(current) is ToolRouteHead: latent += int(current.latent_width)
        else: raise TypeError("Basic joined tool budget encountered an unissued head")
    return width, latent


class _ToolActivity:
    """Actual admitted activity/output custody, never learned head storage."""
    def __init__(self, key, brain, operation, head):
        if key is not _TOOL_KEY: raise TypeError("Basic tool activity has no caller/serialized source issuer")
        self.brain, self.operation, self.step, self.head = brain, operation, operation.step, head
        self.methods, self.inputs, self.input_state, self.promise = _methods(brain, head), (), (), None
        self.geometry = _head_geometry(brain, head)
        self.owner = next(iter(self.step.owners.values()))
        _ACTIVITIES[self] = (brain, operation, self.step, head, self.step.source_token, threading.get_ident(),
            self.methods, self.geometry)
        self.require()

    def require(self):
        origin = _ACTIVITIES.get(self)
        if (origin is None or self.brain is not origin[0] or self.operation is not origin[1]
                or self.step is not origin[2] or self.head is not origin[3]
                or self.step.source_token is not origin[4] or threading.get_ident() != origin[5]
                or self.methods is not origin[6] or self.geometry is not origin[7]):
            raise BasicSourceIntegrityError("Basic tool activity lost its original private source/Step token")
        self.operation.require()
        if (_methods(self.brain, self.head) != self.methods or _head_geometry(self.brain, self.head) != self.geometry
                or self.operation.step is not self.step
                or self.operation.sealed or self.brain.working_attention_pager is not self.step.working_pager):
            raise BasicSourceIntegrityError("Basic tool objective changed its original heads/methods/Step")
        controls = self.step.snapshot._controls
        if controls is None: raise RuntimeError("Basic tools require original Root controls before enrollment")
        controls.require(verify_bytes=True)
        if self._signature(self.inputs) != self.input_state:
            raise BasicSourceIntegrityError("Basic typed tool activity changed outside its original objective")

    def _signature(self, values):
        return tuple((_tensor_binding(value), self.owner._digest(value)) for value in values)

    def admit(self, amount, purpose):
        self.require()
        promise = _ObjectiveStorage(_OBJECTIVE_KEY, self.step)
        fence = _Fence(self.inputs); fence.enter()
        try:
            self.step._admitting = True
            try:
                with self.step.snapshot._activity_callback(): T._reserve(promise, _safe_bytes(amount), purpose)
            finally: self.step._admitting = False
            self.require()
            return promise
        except BaseException:
            promise.close()
            raise
        finally: fence.close()

    def begin_inputs(self, amount):
        if self.promise is not None: raise RuntimeError("Basic tool activity cannot replace its original admission")
        self.promise = self.admit(amount, "Basic actual typed tool source activity")

    def hold(self, value):
        self.promise.bind(value)
        return value

    def seal(self, values):
        if self.inputs: raise RuntimeError("Basic tool inputs cannot be silently rebaselined")
        self.inputs = tuple(values)
        self.input_state = self._signature(self.inputs)
        self.require()

    def workspace(self, amount):
        promise = self.admit(amount, "Basic actual typed tool objective activity")
        try:
            self.admit_compute(amount, "Basic original typed tool objective")
            return promise
        except BaseException:
            promise.close()
            raise

    def admit_compute(self, amount, purpose):
        self.require()
        fence = _Fence(self.inputs); fence.enter()
        try:
            self.step._admitting = True
            try:
                with self.step.snapshot._activity_callback():
                    self.step.working_pager.admit_compute(_safe_bytes(amount),
                        purpose, device=torch.device("cpu"))
            finally: self.step._admitting = False
            self.require()
        finally: fence.close()

    def close(self):
        self.inputs, self.input_state = (), ()
        if self.promise is not None: self.promise.close()


def _clip_at_existing_head_rate(activity, target_rate):
    step = activity.step
    if step.rate <= 0: raise RuntimeError("Basic zero-rate tool teaching must stop before enrollment")
    scale = float(target_rate) / step.rate
    if not math.isfinite(scale) or scale <= 0: raise ValueError("Basic typed tool rate exceeds finite source arithmetic")
    step.clip_grad_norm(1.0)  # Clip the original, unscaled objective exactly once.
    step.set_post_clip_update_scale(scale)


def _route_backward(activity, promise, states, labels, anchors, anchor_targets):
    head, pager = activity.head, activity.step.working_pager
    with torch.enable_grad(), pager.activate(), pager.saved_activation_hooks():
        loss = promise.output(F.cross_entropy(head.forward_internal(states), labels))
        if anchor_targets is not None:
            loss = promise.output(loss + 0.25 * F.kl_div(
                head.forward_internal(anchors).log_softmax(-1), anchor_targets, reduction="batchmean"))
        _scalar(loss, "typed internal tool route")
        activity.require()
        loss.backward()
        _clip_at_existing_head_rate(activity, 0.025)


def _route_confidence(activity, promise, states, labels):
    with torch.no_grad(), activity.step.working_pager.activate():
        probabilities = promise.output(activity.head.forward_internal(states).softmax(-1))
        if not bool(torch.isfinite(probabilities).all()): raise RuntimeError("non-finite typed tool confidence")
        confidence = float(probabilities.gather(1, labels[:, None]).min().item())
        activity.require()
        return confidence


def train_basic_tool_route_head(brain, trajectories, *, negative_examples=(), maximum_steps=160, online=False):
    head = brain.decoder.tool_route_head
    if not hasattr(getattr(brain, "memory", None), "vector_for_text"):
        return {"ready": False, "steps": 0, "reason": "neural-state-unavailable"}
    texts, routes = [], []
    for trajectory in trajectories:
        tool_id, action, utterance = trajectory.get("toolId"), trajectory.get("action"), trajectory.get("utterance")
        if not all(isinstance(value, str) and value.strip() for value in (tool_id, action, utterance)):
            raise ValueError("tool route supervision requires typed identity and utterance")
        texts.append(utterance); routes.append((tool_id, action))
    for negative in negative_examples: texts.append(str(negative["utterance"]))
    if not texts: return {"ready": False, "steps": 0, "reason": "no-typed-supervision"}
    if not basic_tool_learning_enabled(brain):
        return {"ready": False, "steps": 0, "reason": "learning-rate-zero"}
    completed, confidence = 0, 0.0
    with basic_operation_scope(brain) as step:
        operation = _current_brain_operation(brain)
        if operation.trainer or step._bindings: raise RuntimeError("Basic tool learning needs its actual completed prefix boundary")
        activity = _ToolActivity(_TOOL_KEY, brain, operation, head)
        width, latent = activity.geometry
        anchors, anchor_targets = None, None
        anchor_rows = 2 * width + 1 if online else 0
        try:
            activity.begin_inputs(131072 + 32 * sum(len(text.encode("utf-8")) for text in texts)
                + 32 * (len(texts) * (width + int(brain.config.vsa_dim)) + 3 * anchor_rows * width
                    + anchor_rows * (int(head.route_keys.shape[0]) + len(routes) + 1)))
            with torch.no_grad(), step.working_pager.activate():
                targets = [head.register_route(tool_id, action) + 1 for tool_id, action in routes]
                targets.extend(0 for _negative in negative_examples)
                labels = activity.hold(torch.tensor(targets, dtype=torch.long, device="cpu"))
                pieces = [activity.hold(brain._idea_model_vector(brain.memory.vector_for_text(text))
                    .detach().reshape(1, -1)) for text in texts]
                states = activity.hold(torch.cat(pieces, dim=0))
                if online:
                    basis = torch.eye(width, device="cpu")
                    anchors = activity.hold(torch.cat((basis, -basis, torch.zeros((1, width), device="cpu")), dim=0))
                    anchor_targets = activity.hold(head.forward_internal(anchors).softmax(-1).detach())
            activity.seal((states, labels) if anchors is None else (states, labels, anchors, anchor_targets))
            # The baseline above is captured AFTER enrollment, BEFORE the first
            # native update, preserving the same online domain-agnostic anchors.
            amount = 131072 + 256 * ((len(texts) + anchor_rows) *
                (width + latent + int(head.route_keys.shape[0]) + 1)
                + (int(head.route_keys.shape[0]) + 1) * head.feature_width)
            for _ in range(max(1, int(maximum_steps))):
                brain._check_neural_learning_boundary("tool-route-learning")
                with basic_packed_online_step(tuple(brain._trainable_modules())) as actual:
                    if actual is not step: raise RuntimeError("Basic tool objective cannot create a late Step")
                    promise = activity.workspace(amount)
                    try: _route_backward(activity, promise, states, labels, anchors, anchor_targets)
                    finally: promise.close()
                completed += 1  # Only after the actual same native prefix RETURN.
                promise = activity.workspace(amount)
                try: confidence = _route_confidence(activity, promise, states, labels)
                finally: promise.close()
                step.retire_completed_derivative_inputs()
                if confidence >= 0.90: break
            with torch.no_grad(), basic_control_counters(head):
                head.internal_training_steps.add_(completed)
                if online: head.experience_updates.add_(len(trajectories))
            brain.counters["training_steps"] += completed
        finally: activity.close()
    return {"ready": confidence >= 0.70, "steps": completed,
        "minimumTrainingTargetProbability": confidence, "minimumInternalTrainingTargetProbability": confidence,
        "records": len(texts), "routeCount": int(head.route_keys.shape[0]),
        "internalTrainingSteps": int(head.internal_training_steps.item()),
        "objective": "typed-internal-route-cross-entropy", "trainingRepresentation": "active-neural-state",
        "generalizationVerified": False}


def basic_argument_teacher_forcing_admission(head, pager, amount):
    """The SAME model method's real internal admission, not a new objective."""
    from .basic_brain_controls import _binding
    binding = _binding(head)
    if binding is None: return False
    source = _ARGUMENT_SOURCE.get()
    if (type(source) is not tuple or len(source) != 2 or type(source[0]) is not _ToolActivity
            or source[0] not in _ACTIVITIES or source[0].head is not head
            or source[0].step.domain is not binding[0] or binding[2][2] != "argument"
            or pager is not source[0].step.working_pager or amount != source[1]):
        raise RuntimeError("Basic argument admission requires its exact original teacher-forcing source")
    source[0].admit_compute(amount, "bounded typed-argument teacher forcing")
    return True


def _argument_backward(activity, promise, state, features, arguments, target_rate, byte_count):
    with torch.enable_grad(), activity.step.working_pager.activate(), activity.step.working_pager.saved_activation_hooks():
        amount = (byte_count + 1) * (12 * activity.head.dimensions + 4 * activity.head.output_count) * 4
        token = _ARGUMENT_SOURCE.set((activity, amount))
        try: loss = promise.output(activity.head.supervised_loss(state, features, arguments))
        finally: _ARGUMENT_SOURCE.reset(token)
        _scalar(loss, "typed argument byte prediction")
        activity.require()
        loss.backward()
        _clip_at_existing_head_rate(activity, target_rate)


def _argument_records(brain, trajectories, normalized):
    """Pure typed metadata checks, before opening a no-op learning phase."""
    from .native_action_protocol import structural_schema, validate_structural_value
    by_id, records, rejected = {str(schema["id"]): schema for schema in normalized}, [], []
    for trajectory in trajectories:
        tool_id, action = str(trajectory.get("toolId", "")), str(trajectory.get("action", ""))
        utterance, arguments = str(trajectory.get("utterance", "")), trajectory.get("arguments")
        schema = by_id.get(tool_id)
        if not utterance.strip() or not isinstance(arguments, Mapping) or schema is None:
            rejected.append("missing-typed-evidence"); continue
        by_action = schema.get("actionInputSchemas")
        typed = by_action.get(action) if isinstance(by_action, Mapping) else schema.get("inputSchema")
        if (schema.get("id") != tool_id or action not in schema.get("actions", ())
                or str(schema.get("grant", "ask")).lower() == "off" or not isinstance(typed, Mapping)
                or not isinstance(typed.get("properties", {}), Mapping)
                or not isinstance(typed.get("required", ()), (list, tuple)) or structural_schema(typed) is None):
            rejected.append("missing-action-schema"); continue
        try:
            encoded = json.dumps(dict(arguments), ensure_ascii=False, sort_keys=True,
                separators=(",", ":"), allow_nan=False).encode("utf-8")
        except (TypeError, ValueError): rejected.append("non-json-arguments"); continue
        if not encoded or len(encoded) > int(brain.config.max_seq_len):
            rejected.append("arguments-exceed-decode-budget"); continue
        typed_input = brain._tool_action_input_schema(schema, action)
        if typed_input is None or not validate_structural_value(arguments, typed_input):
            rejected.append("arguments-reject-structural-schema"); continue
        # Immutable input bytes do not become a head backup or Root grant.
        schema_bytes = json.dumps(dict(schema), ensure_ascii=False, sort_keys=True,
            separators=(",", ":"), allow_nan=False).encode("utf-8")
        records.append((tool_id, action, utterance, encoded, schema_bytes))
    return records, rejected


def train_basic_action_argument_head(brain, trajectories, *, grounded, schemas=None):
    from .capability_rehearsal import structural_capability_schemas
    head = getattr(brain.decoder, "action_argument_head", None)
    if head is None or not hasattr(getattr(brain, "memory", None), "vector_for_text"):
        return {"ready": False, "steps": 0, "reason": "neural-state-unavailable"}
    if not basic_tool_learning_enabled(brain):
        return {"ready": False, "steps": 0, "reason": "learning-rate-zero"}
    normalized = brain._normalize_tool_schemas(schemas if schemas is not None else structural_capability_schemas())
    records, rejected = _argument_records(brain, trajectories, normalized)
    if not records:
        return {"ready": False, "steps": 0, "reason": "no-schema-valid-argument-records", "rejected": rejected}
    samples, completed = [], 0
    with basic_operation_scope(brain) as step:
        operation = _current_brain_operation(brain)
        if operation.trainer or step._bindings: raise RuntimeError("Basic argument learning needs its actual completed prefix boundary")
        activity = _ToolActivity(_TOOL_KEY, brain, operation, head)
        try:
            activity.begin_inputs(131072 + len(records) *
                (128 + 64 * (head.dimensions + activity.geometry[1] + int(brain.config.vsa_dim)))
                + 32 * sum(len(utterance.encode("utf-8")) + len(encoded) + len(schema_bytes)
                    for _tool_id, _action, utterance, encoded, schema_bytes in records))
            with torch.no_grad(), step.working_pager.activate():
                for tool_id, action, utterance, encoded, schema_bytes in records:
                    features = head.schema_features(tool_id, action, json.loads(schema_bytes))
                    if features is None: raise BasicSourceIntegrityError("Basic original typed schema lost its actual feature encoding")
                    activity.hold(features)
                    state = activity.hold(brain._idea_model_vector(brain.memory.vector_for_text(utterance)).detach().reshape(1, -1))
                    route_index = head.register_route(tool_id, action)
                    samples.append((state, activity.hold(features[None]), json.loads(encoded), route_index, len(encoded)))
            activity.seal(value for state, features, _arguments, _index, _size in samples for value in (state, features))
            for _ in range(3 if grounded else 1):
                brain._check_neural_learning_boundary("tool-argument-learning")
                for state, features, arguments, _index, byte_count in samples:
                    amount = 131072 + (byte_count + 1) * (64 * head.dimensions + 24 * head.output_count + 64)
                    with basic_packed_online_step(tuple(brain._trainable_modules())) as actual:
                        if actual is not step: raise RuntimeError("Basic argument objective cannot create a late Step")
                        promise = activity.workspace(amount)
                        try: _argument_backward(activity, promise, state, features, arguments,
                            0.006 if grounded else 0.003, byte_count)
                        finally: promise.close()
                    completed += 1
            with torch.no_grad(), basic_control_counters(head):
                head.training_steps.add_(completed)
                if grounded:
                    head.grounded_steps.add_(completed)
                    for _state, _features, _arguments, index, _size in samples: head.grounded_route_updates[index].add_(1)
            brain.counters["training_steps"] += completed
        finally: activity.close()
    return {"ready": completed > 0, "steps": completed, "grounded": grounded,
        "groundedTrainingSteps": int(head.grounded_steps.item()), "records": len(samples), "rejected": rejected,
        "objective": "typed-argument-byte-prediction", "generalizationVerified": False}


__all__ = ["basic_tool_learning_enabled", "train_basic_tool_route_head", "train_basic_action_argument_head",
    "basic_argument_teacher_forcing_admission"]
