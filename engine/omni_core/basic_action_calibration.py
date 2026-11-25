"""Existing two-head action rehearsal on the SAME actual Basic operation.

Feature tensors are activity, not a floating learned master. Only the actual
registered action heads run; the original Root image/journal/private RNG own
all updates and failures. This helper issues no local restore or Root fate.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from . import basic_tables as T
from .basic_activity import activity_binding, indices_binding, indices_digest
from .basic_experience_learning import _ObjectiveStorage, _KEY as _OBJECTIVE_KEY, _scalar
from .basic_learning import (basic_domain_for_brain, basic_operation_scope,
    basic_packed_online_step, _current_brain_operation, _SESSION)
from .basic_packed_owner import _Fence, _safe_bytes, BasicSourceIntegrityError


def _geometry(brain, values):
    if type(values) is not tuple or len(values) != 3:
        raise ValueError("Basic action rehearsal needs its actual three feature tensors")
    language, internal, targets = values
    if (any(type(value) is not torch.Tensor or value.device.type != "cpu" or value.requires_grad for value in values)
            or language.dtype != torch.float32 or internal.dtype != torch.float32 or targets.dtype != torch.long
            or language.ndim != 2 or internal.ndim != 2 or targets.ndim != 1 or targets.numel() < 1
            or tuple(language.shape) != (targets.numel(), brain.config.d_model)
            or tuple(internal.shape) != (targets.numel(), brain.config.idea_dim)):
        raise ValueError("native action feature batch does not match the current Basic geometry")
    return int(targets.numel())


def _signature(step, values):
    return tuple((id(value), activity_binding(value), step.activity_digest(value)) for value in values[:2]) + (
        (id(values[2]), indices_binding(values[2]), indices_digest(values[2], step._window, step._window_address)),)


def _methods(brain):
    from .brain import AdaptiveBrain
    from .model import ActionPolicyHead
    methods = (brain.decoder, brain.decoder.action_policy, brain.decoder.internal_action_policy,
        AdaptiveBrain._starter_action_features, AdaptiveBrain._action_calibration_reading, ActionPolicyHead.forward)
    domain = basic_domain_for_brain(brain)
    if domain._connected_rng_bank is None: return methods
    from .basic_connected_plan import require_basic_connected_forest
    from .connected_regions import _JoinedHead
    roots = require_basic_connected_forest(domain)
    if roots["decoder"] is not brain.decoder:
        raise BasicSourceIntegrityError("Basic action calibration changed its actual joined Root")
    for field in ("action_policy", "internal_action_policy"):
        head = getattr(brain.decoder, field)
        if (type(head) is not _JoinedHead or head.field != field
                or domain._nodes.get("decoder." + field) is not head
                or getattr(head.forward, "__func__", None) is not _JoinedHead.forward):
            raise TypeError("Basic action teaching requires the actual registered borrowed head roles")
    return (*methods, _JoinedHead.forward)


class _Features:
    def __init__(self, brain, operation, supplied):
        from .brain import GROUND_UP_ACTION_EXAMPLES
        self.brain, self.operation, self.step = brain, operation, operation.step
        self.methods, self.values, self.seal, self.promise = _methods(brain), None, None, None
        rows = len(GROUND_UP_ACTION_EXAMPLES) if supplied is None else _geometry(brain, supplied)
        # Existing native outputs have their own real leases. This envelope
        # owns feature/target copies, optional original eligibility caches and
        # the bounded source token/mask containers made by the SAME extractor.
        source_bytes = sum(len(text.encode("utf-8")) + 4 for text, _kind in GROUND_UP_ACTION_EXAMPLES)
        amount = _safe_bytes(131072 + 24 * source_bytes + rows * (32 * (brain.config.d_model + brain.config.idea_dim) + 128))
        self.promise = self.admit(amount, "Basic actual action feature/cache activity", () if supplied is None else supplied)
        try:
            from .brain import AdaptiveBrain, ACTION_KINDS
            with torch.no_grad():
                source = AdaptiveBrain._starter_action_features(brain) if supplied is None else supplied
                _geometry(brain, source)
                if (not bool(torch.isfinite(source[0]).all()) or not bool(torch.isfinite(source[1]).all())
                        or bool((source[2] < 0).any()) or bool((source[2] >= len(ACTION_KINDS)).any())):
                    raise ValueError("Basic action feature/target source is non-finite or outside its actual classes")
                before = _signature(self.step, source)
                fence = _Fence(source); fence.enter()
                try:
                    # Private activity copies prevent a caller's feature/cache
                    # alias from becoming a later step's unapproved new input.
                    self.values = tuple(value.detach().clone(memory_format=torch.contiguous_format) for value in source)
                    for value in self.values: self.promise.bind(value)
                    if _signature(self.step, source) != before:
                        raise BasicSourceIntegrityError("Basic action source changed while its admitted activity was copied")
                    if tuple(self.step.activity_digest(value) for value in self.values[:2]) != tuple(item[2] for item in before[:2]):
                        raise BasicSourceIntegrityError("Basic action feature copy differs from its actual original values")
                    if indices_digest(self.values[2], self.step._window, self.step._window_address) != before[2][2]:
                        raise BasicSourceIntegrityError("Basic action target copy differs from its actual original values")
                finally: fence.close()
                self.seal = _signature(self.step, self.values)
                if brain._starter_action_language_cache is None and getattr(brain, "_connected_regions", None) is None:
                    if brain._starter_action_internal_cache is not None or brain._starter_action_target_cache is not None:
                        raise BasicSourceIntegrityError("Basic action eligibility caches have a partial/foreign original binding")
                    fence = _Fence(self.values); fence.enter()
                    try:
                        caches = tuple(value.clone() for value in self.values)
                        for value in caches: self.promise.bind(value)
                        if (_signature(self.step, self.values) != self.seal
                                or tuple(self.step.activity_digest(value) for value in caches[:2]) != tuple(item[2] for item in self.seal[:2])
                                or indices_digest(caches[2], self.step._window, self.step._window_address) != self.seal[2][2]):
                            raise BasicSourceIntegrityError("Basic action eligibility cache differs from its actual feature values")
                    finally: fence.close()
                    (brain._starter_action_language_cache, brain._starter_action_internal_cache,
                        brain._starter_action_target_cache) = caches
            self.require()
        except BaseException:
            self.close()
            raise

    def require(self):
        self.operation.require()
        if (_methods(self.brain) != self.methods or self.brain.working_attention_pager is not self.step.working_pager
                or self.operation.step is not self.step or self.operation.sealed):
            raise BasicSourceIntegrityError("Basic action rehearsal replaced its actual heads/methods/working Step")
        if self.values is not None and _signature(self.step, self.values) != self.seal:
            raise BasicSourceIntegrityError("Basic action rehearsal changed its original private feature/target activity")

    def admit(self, amount, purpose, protected):
        self.operation.require()
        if _methods(self.brain) != self.methods:
            raise BasicSourceIntegrityError("Basic action source methods changed before admission")
        promise = _ObjectiveStorage(_OBJECTIVE_KEY, self.step)
        before = None if not protected else _signature(self.step, protected)
        fence = _Fence(protected); fence.enter()
        try:
            self.step._admitting = True
            try:
                with self.step.snapshot._activity_callback(): T._reserve(promise, amount, purpose)
            finally: self.step._admitting = False
            self.operation.require()
            if _methods(self.brain) != self.methods or before is not None and _signature(self.step, protected) != before:
                raise BasicSourceIntegrityError("Basic action feature/head binding changed across actual admission")
            return promise
        except BaseException:
            promise.close()
            raise
        finally: fence.close()

    def workspace(self):
        from .brain import ACTION_KINDS
        self.require()
        rows = int(self.values[2].numel())
        amount = _safe_bytes(131072 + rows * (128 * (self.brain.config.d_model + self.brain.config.idea_dim)
            + 256 * len(ACTION_KINDS) + 128))
        promise = self.admit(amount, "Basic actual two-head loss/confidence activity", self.values)
        fence = _Fence(self.values); fence.enter()
        try:
            self.step._admitting = True
            try:
                with self.step.snapshot._activity_callback():
                    self.step.working_pager.admit_compute(amount, "Basic original action-head activity", device=torch.device("cpu"))
            finally: self.step._admitting = False
            self.require()
            return promise
        except BaseException:
            promise.close()
            raise
        finally: fence.close()

    def close(self):
        self.values, self.seal = None, None
        if self.promise is not None: self.promise.close()


def _reading_body(features, promise):
    from .brain import AdaptiveBrain
    language, internal, targets = features.values
    brain, pager = features.brain, features.step.working_pager
    with torch.no_grad(), pager.activate():
        first = brain.decoder.action_policy(language)
        second = brain.decoder.internal_action_policy(internal)
        loss = promise.output(F.cross_entropy(first, targets) + F.cross_entropy(second, targets))
        readings = AdaptiveBrain._action_calibration_reading(first, second, targets)
        features.require()
        return _scalar(loss, "action calibration"), readings


def _read(features):
    promise = features.workspace()
    try: measured = _reading_body(features, promise)
    finally: promise.close()
    features.step.retire_completed_derivative_inputs()
    return measured


def _backward(features, promise):
    language, internal, targets = features.values
    brain, step = features.brain, features.step
    with torch.enable_grad(), step.working_pager.activate(), step.working_pager.saved_activation_hooks():
        first = brain.decoder.action_policy(language)
        second = brain.decoder.internal_action_policy(internal)
        loss = promise.output(F.cross_entropy(first, targets) + F.cross_entropy(second, targets))
        value = _scalar(loss, "action calibration")
        features.require()
        loss.backward()
        features.require()
        step.clip_grad_norm(float(brain.config.grad_clip))
    return value


def _calibrate(brain, operation, max_steps, minimum_steps, strict, supplied):
    from .brain import (GROUND_UP_ACTION_EXAMPLES, ACTION_PROPOSAL_CONFIDENCE,
        NATIVE_ACTION_TARGET_CONFIDENCE, ACTION_KIND_EMISSION_CONFIDENCE)
    if operation.trainer or operation.step._bindings:
        raise RuntimeError("Basic action rehearsal starts only at its actual completed derivative-prefix boundary")
    features = object.__new__(_Features)
    features.promise = features.values = features.seal = None
    try:
        features.__init__(brain, operation, supplied)
        initial_loss, readings = _read(features)
        final_loss, completed = initial_loss, 0
        def calibrated():
            return all(readings[key] > 0.0 for key in ("minimumLanguageThresholdMargin",
                "minimumInternalThresholdMargin", "minimumDeployedThresholdMargin"))
        for index in range(max_steps):
            if calibrated() and completed >= minimum_steps: break
            with basic_packed_online_step(tuple(brain._trainable_modules())) as step:
                if step is not operation.step: raise RuntimeError("Basic action rehearsal cannot create a late/foreign Step")
                promise = features.workspace()
                try: final_loss = _backward(features, promise)
                finally: promise.close()
            completed = index + 1  # Only AFTER the same real journal/prefix ACK.
            _current_loss, readings = _read(features)
            brain.counters["training_steps"] += 1
        ready = calibrated()
        if not ready and strict:
            raise RuntimeError("native action policy did not retain its neural confidence margin "
                "(language=%.4f, internal=%.4f, deployed=%.4f, steps=%d)" %
                (readings["minimumLanguageThresholdMargin"], readings["minimumInternalThresholdMargin"],
                    readings["minimumDeployedThresholdMargin"], completed))
        return {"examples": int(features.values[2].numel()), "trainingVectors": int(features.values[2].numel()) * 2,
            "neuralChannels": ["language-decoder", "internal-assembly"],
            "languageChatFraming": ["bos", "human", "text", "brain"], "steps": completed,
            "attemptedSteps": completed, "featurePasses": 1, "featureVectors": len(GROUND_UP_ACTION_EXAMPLES),
            "featureBatching": "right-padded-mask-correct", "applied": completed > 0,
            "initialLoss": initial_loss, "finalLoss": final_loss,
            "accuracy": 0.5 * (readings["languageAccuracy"] + readings["internalAccuracy"]), **readings,
            "proposalConfidenceThreshold": ACTION_PROPOSAL_CONFIDENCE,
            "requiredTargetConfidence": NATIVE_ACTION_TARGET_CONFIDENCE,
            "perKindEmissionConfidence": ACTION_KIND_EMISSION_CONFIDENCE,
            "deployedBlend": {"language": 0.35, "internal": 0.65},
            "minimumConfidenceMargin": min(readings["minimumLanguageThresholdMargin"],
                readings["minimumInternalThresholdMargin"], readings["minimumDeployedThresholdMargin"]),
            "calibrated": ready, "rolledBack": False, "objective": "structured action trajectory imitation",
            "preferenceLabels": False, "rewardModel": False}
    finally: features.close()


def calibrate_basic_action_policy(brain, *, max_steps, minimum_steps=0, strict=True, feature_batch=None):
    domain = basic_domain_for_brain(brain)
    if domain is None: raise TypeError("Basic action rehearsal needs its actual six-root brain")
    maximum, minimum = max(0, int(max_steps)), max(0, int(minimum_steps))
    if type(strict) is not bool: raise TypeError("Basic action calibration strictness must be its actual caller choice")
    existing, session = _current_brain_operation(brain, domain), _SESSION.get()
    standalone = existing is None and session is None
    # No hardcoded optimizer rate. Nested replay/ingest borrows the exact
    # earlier phase/rate; a standalone phase captures the real config rate.
    with basic_operation_scope(brain):
        operation = _current_brain_operation(brain, domain)
        if operation is None: raise RuntimeError("Basic action rehearsal lost its original early operation")
        try:
            result = _calibrate(brain, operation, maximum, minimum, strict, feature_batch)
            if standalone: brain.save()  # ONE real Root save after ALL local steps; enclosing sessions save in their caller.
            return result
        except BaseException:
            operation.step.mark_failed()
            raise  # SAME enclosing original Root owns all rollback, including strict failures.


__all__ = ["calibrate_basic_action_policy"]
