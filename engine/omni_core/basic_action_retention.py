"""Exact-route distillation and current neural replay on the original Basic Step.

This is not starter calibration, a second learner or a rollback issuer. The
finisher's existing fast/slow operation owns every update, private draw and
Root-publication fate. Features and teacher logits are bounded activity only.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from . import basic_tables as T
from .basic_activity import activity_binding, indices_binding, indices_digest
from .basic_action_calibration import _Features, _methods
from .basic_experience_learning import _ObjectiveStorage, _KEY as _OBJECTIVE_KEY, _scalar
from .basic_learning import basic_domain_for_brain, basic_packed_online_step, _current_brain_operation
from .basic_packed_owner import _Fence, _safe_bytes, BasicSourceIntegrityError


def _signature(step, values):
    result = []
    for value in values:
        if value.dtype == torch.long:
            result.append((id(value), indices_binding(value),
                indices_digest(value, step._window, step._window_address)))
        else:
            result.append((id(value), activity_binding(value), step.activity_digest(value)))
    return tuple(result)


class _ExactRoute:
    def __init__(self, brain, operation, supplied, emitted):
        from .brain import ACTION_KINDS, ACTION_KIND_EMISSION_CONFIDENCE
        self.brain, self.operation, self.step = brain, operation, operation.step
        self.methods = _methods(brain)
        self.geometry = int(brain.config.d_model), int(brain.config.idea_dim), len(ACTION_KINDS)
        self.values, self.derived, self.seal, self.decision = None, None, None, None
        self.promise = _ObjectiveStorage(_OBJECTIVE_KEY, self.step)  # Retained BEFORE quota.
        if (type(supplied) is not tuple or len(supplied) != 4 or type(emitted) is not bool
                or any(type(value) is not torch.Tensor or value.device.type != "cpu"
                    or value.dtype != torch.float32 or value.requires_grad for value in supplied)
                or tuple(supplied[0].shape) != (1, self.geometry[2])
                or tuple(supplied[1].shape) != (1, self.geometry[2])
                or tuple(supplied[2].shape) != (1, self.geometry[0])
                or tuple(supplied[3].shape) != (1, self.geometry[1])):
            raise ValueError("Basic exact retention needs its actual single-route CPU F32 teachers/features")
        before = _signature(self.step, supplied)
        fence = _Fence(supplied); fence.enter()
        try:
            amount = _safe_bytes(131072 + 128 * (self.geometry[0] + self.geometry[1] + 8 * self.geometry[2]))
            self.step._admitting = True
            try:
                with self.step.snapshot._activity_callback():
                    T._reserve(self.promise, amount, "Basic original exact-route teacher/feature activity")
            finally: self.step._admitting = False
            self._require_source()
            if _signature(self.step, supplied) != before:
                raise BasicSourceIntegrityError("Basic exact route changed across its actual input admission")
            with torch.no_grad():
                if any(not bool(torch.isfinite(value).all()) for value in supplied):
                    raise ValueError("Basic exact-route teacher/feature activity is non-finite")
                self.values = tuple(value.detach().clone(memory_format=torch.contiguous_format) for value in supplied)
                for value in self.values: self.promise.bind(value)
                if (_signature(self.step, supplied) != before
                        or tuple(self.step.activity_digest(value) for value in self.values) != tuple(row[2] for row in before)):
                    raise BasicSourceIntegrityError("Basic exact-route private copies differ from their actual inputs")
                pre_language, pre_internal, _post_language, _post_internal = self.values
                pre_deployed = self.promise.output(F.softmax(0.35 * pre_language + 0.65 * pre_internal, dim=-1))
                target = pre_deployed.argmax(dim=-1); self.promise.bind(target)
                language_teacher = self.promise.output(F.softmax(pre_language, dim=-1))
                internal_teacher = self.promise.output(F.softmax(pre_internal, dim=-1))
                self.derived = pre_deployed, target, language_teacher, internal_teacher
                index = int(target.item())
                kind, confidence = ACTION_KINDS[index], float(pre_deployed[0, index].item())
                threshold = float(ACTION_KIND_EMISSION_CONFIDENCE[kind])
                required = (max(threshold + 0.02, min(confidence, 0.90))
                    if emitted else max(0.0, confidence - 0.02))
                self.decision = index, kind, confidence, threshold, required, emitted
            self.seal = _signature(self.step, self.values + self.derived)
            self.require()
        finally: fence.close()

    def _require_source(self):
        from .brain import ACTION_KINDS
        self.operation.require()
        if (self.operation.step is not self.step or self.operation.sealed
                or self.brain.working_attention_pager is not self.step.working_pager
                or _methods(self.brain) != self.methods
                or (int(self.brain.config.d_model), int(self.brain.config.idea_dim), len(ACTION_KINDS)) != self.geometry):
            raise BasicSourceIntegrityError("Basic exact retention lost its original heads/geometry/collecting Step")

    def require(self):
        self._require_source()
        if (self.values is None or self.derived is None
                or _signature(self.step, self.values + self.derived) != self.seal):
            raise BasicSourceIntegrityError("Basic exact retention changed its original private route/teacher activity")

    def workspace(self, features):
        self.require(); features.require()
        rows = int(features.values[2].numel()) + 1
        amount = _safe_bytes(131072 + rows * (128 * (self.geometry[0] + self.geometry[1])
            + 512 * self.geometry[2] + 128))
        promise = _ObjectiveStorage(_OBJECTIVE_KEY, self.step)
        protected = self.values + self.derived + features.values
        before = _signature(self.step, protected)
        fence = _Fence(protected); fence.enter()
        try:
            self.step._admitting = True
            try:
                with self.step.snapshot._activity_callback():
                    T._reserve(promise, amount, "Basic exact-route KL/current replay workspace")
                    self.step.working_pager.admit_compute(amount, "Basic original exact-route head activity",
                        device=torch.device("cpu"))
            finally: self.step._admitting = False
            self.require(); features.require()
            if _signature(self.step, protected) != before:
                raise BasicSourceIntegrityError("Basic exact-route activity changed during its actual workspace admission")
            return promise
        except BaseException:
            promise.close()
            raise
        finally: fence.close()

    def close(self):
        self.values, self.derived, self.seal = None, None, None
        if self.promise is not None: self.promise.close()


def _reading_body(route, features, promise):
    from .brain import AdaptiveBrain, ACTION_KINDS
    brain, step = route.brain, route.step
    canonical_language, canonical_internal, canonical_targets = features.values
    post_language, post_internal = route.values[2:]
    target_index, _target_kind, pre_confidence, threshold, required, emitted = route.decision
    with torch.no_grad(), step.working_pager.activate():
        canonical_language_logits = brain.decoder.action_policy(canonical_language)
        canonical_internal_logits = brain.decoder.internal_action_policy(canonical_internal)
        canonical = AdaptiveBrain._action_calibration_reading(canonical_language_logits,
            canonical_internal_logits, canonical_targets)
        actual_language = brain.decoder.action_policy(post_language)
        actual_internal = brain.decoder.internal_action_policy(post_internal)
        actual_probabilities = promise.output(F.softmax(0.35 * actual_language + 0.65 * actual_internal, dim=-1))
        if not bool(torch.isfinite(actual_probabilities).all()):
            raise RuntimeError("non-finite Basic exact-route confidence")
        actual_index = int(actual_probabilities.argmax(dim=-1).item())
        confidence = float(actual_probabilities[0, target_index].item())
        exact_ready = actual_index == target_index and confidence >= required
        if not emitted and threshold > 0.0 and pre_confidence < threshold:
            exact_ready = exact_ready and confidence < threshold
        canonical_ready = all(canonical[key] > 0.0 for key in ("minimumLanguageThresholdMargin",
            "minimumInternalThresholdMargin", "minimumDeployedThresholdMargin"))
        route.require(); features.require()
        return exact_ready, canonical_ready, ACTION_KINDS[actual_index], confidence, canonical


def _read(route, features):
    promise = route.workspace(features)
    try: result = _reading_body(route, features, promise)
    finally: promise.close()
    route.step.retire_completed_derivative_inputs()
    return result


def _backward(route, features, promise):
    brain, step = route.brain, route.step
    canonical_language, canonical_internal, canonical_targets = features.values
    post_language, post_internal = route.values[2:]
    target, language_teacher, internal_teacher = route.derived[1:]
    emitted = route.decision[5]
    with torch.enable_grad(), step.working_pager.activate(), step.working_pager.saved_activation_hooks():
        language = promise.output(torch.cat((canonical_language, post_language), dim=0))
        internal = promise.output(torch.cat((canonical_internal, post_internal), dim=0))
        language_logits = brain.decoder.action_policy(language)
        internal_logits = brain.decoder.internal_action_policy(internal)
        count = int(canonical_targets.numel())
        canonical_loss = promise.output(F.cross_entropy(language_logits[:count], canonical_targets)
            + F.cross_entropy(internal_logits[:count], canonical_targets))
        actual_language, actual_internal = language_logits[-1:], internal_logits[-1:]
        actual_logits = promise.output(0.35 * actual_language + 0.65 * actual_internal)
        hard_loss = promise.output(F.cross_entropy(actual_logits, target) if emitted
            else torch.zeros((), dtype=torch.float32, device=torch.device("cpu")))
        distillation = promise.output(F.kl_div(F.log_softmax(actual_language, dim=-1), language_teacher,
            reduction="batchmean") + F.kl_div(F.log_softmax(actual_internal, dim=-1), internal_teacher,
            reduction="batchmean"))
        loss = promise.output(0.25 * canonical_loss + hard_loss + (0.20 if emitted else 1.0) * distillation)
        _scalar(loss, "exact-route retention")
        route.require(); features.require()
        # Both actual head outputs participate in the real objective. There
        # are no ignored returned auxiliary arms or manufactured adjoints.
        loss.backward()
        route.require(); features.require()
        step.clip_grad_norm(float(brain.config.grad_clip))


def retain_basic_action_policy(brain, *, pre_language_logits, pre_internal_logits, pre_action_emitted,
        post_language_feature, post_internal_feature, exact_route_decoder_forwards=0, max_steps=96):
    """Preserve the distinct exact-route objective inside its original Root."""
    domain = basic_domain_for_brain(brain)
    if domain is None: raise TypeError("Basic exact retention requires its actual six-root brain")
    operation = _current_brain_operation(brain, domain)
    if (operation is None or operation.sealed or operation.trainer or operation.step.phase != "collecting"
            or operation.step._bindings):
        raise RuntimeError("Basic exact retention requires its original fast/slow collecting prefix boundary")
    from .basic_slow_subphase import (BasicRetentionMarginShortfall, retention_margin_shortfall,
        require_basic_slow_subphase, is_basic_retention_margin_shortfall)
    slow = require_basic_slow_subphase(getattr(operation.step, "_slow_subphase", None),
        step=operation.step, snapshot=operation.snapshot)
    if slow.brain is not brain or slow.phase != "active":
        raise RuntimeError("Basic exact retention requires the actual pre-slow subphase, not a late head snapshot")
    operation.require()
    route, features = object.__new__(_ExactRoute), object.__new__(_Features)
    route.promise = route.values = route.derived = route.seal = None
    features.promise = features.values = features.seal = None
    try:
        route.__init__(brain, operation, (pre_language_logits, pre_internal_logits,
            post_language_feature, post_internal_feature), pre_action_emitted)
        # This is ONE current mask-correct neural feature forward, never a
        # substitution of the eligibility caches for today's representations.
        fence = _Fence(route.values + route.derived); fence.enter()
        try: features.__init__(brain, operation, None)
        finally: fence.close()
        route.require(); features.require()
        completed = 0
        exact_ready, canonical_ready, actual_kind, confidence, canonical = _read(route, features)
        for index in range(max(0, min(96, int(max_steps)))):
            if exact_ready and canonical_ready: break
            with basic_packed_online_step(tuple(brain._trainable_modules())) as step:
                if step is not operation.step:
                    raise RuntimeError("Basic exact retention cannot replace its earlier real Step or learning rate")
                promise = route.workspace(features)
                try: _backward(route, features, promise)
                finally: promise.close()
            completed = index + 1  # The SAME real native prefix actually returned.
            brain.counters["training_steps"] += 1
            exact_ready, canonical_ready, actual_kind, confidence, canonical = _read(route, features)
        _target_index, target_kind, pre_confidence, _threshold, required, emitted = route.decision
        ready = exact_ready and canonical_ready
        result = {"mode": "exact-route-self-distillation+current-neural-replay", "calibrated": ready,
            "rolledBack": False, "steps": completed, "attemptedSteps": completed, "applied": completed > 0,
            "exactRouteDecoderForwards": max(0, int(exact_route_decoder_forwards)),
            "canonicalDecoderForwards": 1, "canonicalFeatureVectors": int(features.values[2].numel()),
            "actualPreKind": target_kind, "actualPreConfidence": pre_confidence, "actualPreActionEmitted": emitted,
            "actualPostKind": actual_kind, "actualPostConfidence": confidence, "actualRequiredConfidence": required,
            "actualRoutePreserved": ready, "canonicalReplayReady": canonical_ready, "canonicalReplayMetrics": canonical,
            "mainOptimizerHeadStatesCleared": 0, "syntheticDeployedGuarantee": False}
        if not ready:
            # Only this privately issued finite-confidence result may ask the
            # SAME pre-slow actor to restore experience/dialogue/growth/heads.
            # It is not a generic RuntimeError/resource-cleanup success.
            raise retention_margin_shortfall(brain, operation, result)
        brain.counters["action_retention_checks"] += 1
        brain.counters["action_retention_replays"] += completed
        return result
    except BasicRetentionMarginShortfall as error:
        if not is_basic_retention_margin_shortfall(error, slow): operation.step.mark_failed()
        raise
    except BaseException:
        operation.step.mark_failed()
        raise  # Original Root handles all fast/slow fate; no local head restore.
    finally:
        try: features.close()
        finally: route.close()


__all__ = ["retain_basic_action_policy"]
