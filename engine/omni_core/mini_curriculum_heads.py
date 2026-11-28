"""The existing startup action and typed-route objectives on native Mini heads.

Only issued Mini masters enter autograd. Each invocation stages all requested
gradient steps and publishes its participating owners together, after strict
confidence/cancellation checks. QAT uses the deployed hard signs and FP16
scales, not a dense teacher or a reconstructed learned weight.
"""
from __future__ import annotations

from contextlib import contextmanager
import math

import torch
import torch.nn.functional as F

from .mini_native_linear import mini_owner_learning, mini_training_binding


def _host(brain):
    from .basic_brain_factory import BASIC_ROOT_NAMES
    from .brain import AdaptiveBrain
    from .mini_native_host import MiniNativeHost

    host = getattr(brain, "_mini_native_host", None)
    if (type(brain) is not AdaptiveBrain or type(host) is not MiniNativeHost
            or brain.memory is not host.memory or brain.core_pager is not host.memory.pager
            or any(getattr(brain, name) is not getattr(host.forest, name) for name in BASIC_ROOT_NAMES)):
        raise TypeError("Mini curriculum requires its actual application and native host")
    host.owners()
    return host


def _cancelled(brain):
    check = getattr(brain, "_learning_cancel_check", None)
    if check is not None and check():
        raise InterruptedError("Mini curriculum cancelled before publication")


def _boundary(brain, purpose):
    from .brain import AdaptiveBrain

    AdaptiveBrain._check_neural_learning_boundary(brain, purpose)


def _parameters(updates):
    return tuple(parameter for update in updates
        for parameter in ((update.training_state,) if type(update.training_state) is torch.Tensor
                          else tuple(update.training_state.parameters())))


def _scalar(loss):
    value = float(loss.detach())
    if not math.isfinite(value):
        raise RuntimeError("non-finite Mini curriculum loss")
    return value


def _gradient_step(loss_function, parameters, rate, clip, working):
    for parameter in parameters:
        parameter.grad = None
    with working.activate(), working.saved_activation_hooks():
        loss = loss_function()
        _scalar(loss)
        loss.backward()
    torch.nn.utils.clip_grad_norm_(parameters, clip, error_if_nonfinite=True)
    changed = set()
    with torch.no_grad():
        for parameter in parameters:
            if parameter.grad is not None:
                if bool(torch.count_nonzero(parameter.grad)):
                    changed.add(id(parameter))
                parameter.add_(parameter.grad, alpha=-rate)
    return changed


@contextmanager
def _iteration(view):
    # Mini linear QAT reserves graph scratch in its owning learning scope.
    # Retire that iteration's graph grants before building the next one, so
    # 160 actual steps do not retain 160 copies of graph admission.
    reservations = mini_training_binding(view)[1]
    try:
        yield
    finally:
        reservations.close()


def _publish(updates, changed):
    # Only parameters that received a real adjoint are eligible for publication.
    # Zero-valued derivatives do not turn unrelated owners into learned steps.
    for update in updates:
        state = update.training_state
        entries = (state,) if type(state) is torch.Tensor else tuple(state.parameters())
        if any(id(value) in changed for value in entries):
            update.publish()


def _action_values(brain, values):
    from .brain import ACTION_KINDS

    if type(values) is not tuple or len(values) != 3:
        raise ValueError("Mini action rehearsal needs its actual three feature tensors")
    language, internal, targets = values
    if (any(type(value) is not torch.Tensor or value.device.type != "cpu" or value.requires_grad for value in values)
            or language.dtype != torch.float32 or internal.dtype != torch.float32 or targets.dtype != torch.long
            or language.ndim != 2 or internal.ndim != 2 or targets.ndim != 1 or targets.numel() < 1
            or tuple(language.shape) != (targets.numel(), brain.config.d_model)
            or tuple(internal.shape) != (targets.numel(), brain.config.idea_dim)
            or not bool(torch.isfinite(language).all()) or not bool(torch.isfinite(internal).all())
            or bool((targets < 0).any()) or bool((targets >= len(ACTION_KINDS)).any())):
        raise ValueError("Mini action feature batch does not match current geometry/classes")
    return tuple(value.detach().clone() for value in values)


def _action_read(brain, values):
    from .brain import AdaptiveBrain

    with torch.no_grad(), brain.working_attention_pager.activate():
        first = brain.decoder.action_policy(values[0])
        second = brain.decoder.internal_action_policy(values[1])
        loss = _scalar(F.cross_entropy(first, values[2]) + F.cross_entropy(second, values[2]))
        readings = AdaptiveBrain._action_calibration_reading(first, second, values[2])
    return loss, readings


def _calibrated(readings):
    return all(readings[key] > 0 for key in ("minimumLanguageThresholdMargin",
        "minimumInternalThresholdMargin", "minimumDeployedThresholdMargin"))


def calibrate_mini_action_policy(brain, *, max_steps, minimum_steps=0, strict=True, feature_batch=None):
    """Train both existing action channels with their unchanged CE/margin test."""
    from .brain import (AdaptiveBrain, GROUND_UP_ACTION_EXAMPLES, ACTION_PROPOSAL_CONFIDENCE,
        NATIVE_ACTION_TARGET_CONFIDENCE, ACTION_KIND_EMISSION_CONFIDENCE)

    host = _host(brain)
    if type(strict) is not bool:
        raise TypeError("Mini action strictness must be the actual caller choice")
    maximum, minimum = max(0, int(max_steps)), max(0, int(minimum_steps))
    rate = float(brain.config.learning_rate)
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError("Mini action learning requires a positive finite learning rate")
    heads = (brain.decoder.action_policy, brain.decoder.internal_action_policy)
    modes = tuple((module, module.training) for head in heads for module in head.modules())
    _boundary(brain, "Mini action curriculum")
    if feature_batch is not None and (type(feature_batch) is not tuple or len(feature_batch) != 3
            or any(type(value) is not torch.Tensor for value in feature_batch)):
        raise ValueError("Mini action rehearsal needs its actual three feature tensors")
    count = len(GROUND_UP_ACTION_EXAMPLES) if feature_batch is None else int(feature_batch[2].numel())
    scratch = 131072 + count * (128 * (brain.config.d_model + brain.config.idea_dim) + 8192)
    completed = 0
    try:
        with host.memory.policy.reserve_ram(scratch, "Mini action features and objective"):
            with torch.inference_mode(False), torch.no_grad():
                source = AdaptiveBrain._starter_action_features(brain) if feature_batch is None else feature_batch
                values = _action_values(brain, source)
            for head in heads:
                head.eval()
            initial_loss, readings = _action_read(brain, values)
            owners = tuple(owner for owner in host.owners()
                if owner._name.startswith(("decoder.action_policy.", "decoder.internal_action_policy.")))
            if maximum and (not _calibrated(readings) or minimum):
                with torch.inference_mode(False), torch.enable_grad(), mini_owner_learning(brain.core_pager,
                        tuple((owner, owner.revision) for owner in owners)) as updates:
                    parameters, changed = _parameters(updates), set()
                    for _ in range(maximum):
                        if _calibrated(readings) and completed >= minimum:
                            break
                        _boundary(brain, "Mini action curriculum step")
                        with _iteration(heads[0].hidden):
                            changed.update(_gradient_step(lambda: F.cross_entropy(heads[0](values[0]), values[2])
                                + F.cross_entropy(heads[1](values[1]), values[2]), parameters,
                                rate, float(brain.config.grad_clip), brain.working_attention_pager))
                            _, readings = _action_read(brain, values)
                        completed += 1
                    if strict and not _calibrated(readings):
                        raise RuntimeError("native action policy did not retain its neural confidence margin")
                    _publish(updates, changed)
                    _cancelled(brain)
            elif strict and not _calibrated(readings):
                raise RuntimeError("native action policy did not retain its neural confidence margin")
            final_loss, readings = _action_read(brain, values)
            brain.counters["training_steps"] += completed
            if brain._starter_action_language_cache is None:
                (brain._starter_action_language_cache, brain._starter_action_internal_cache,
                 brain._starter_action_target_cache) = values
            return {"examples": int(values[2].numel()), "trainingVectors": int(values[2].numel()) * 2,
                "neuralChannels": ["language-decoder", "internal-assembly"],
                "languageChatFraming": ["bos", "human", "text", "brain"],
                "steps": completed, "attemptedSteps": completed, "featurePasses": 1,
                "featureVectors": len(GROUND_UP_ACTION_EXAMPLES), "featureBatching": "right-padded-mask-correct",
                "applied": completed > 0, "initialLoss": initial_loss, "finalLoss": final_loss,
                "accuracy": .5 * (readings["languageAccuracy"] + readings["internalAccuracy"]), **readings,
                "proposalConfidenceThreshold": ACTION_PROPOSAL_CONFIDENCE,
                "requiredTargetConfidence": NATIVE_ACTION_TARGET_CONFIDENCE,
                "perKindEmissionConfidence": ACTION_KIND_EMISSION_CONFIDENCE,
                "deployedBlend": {"language": .35, "internal": .65},
                "minimumConfidenceMargin": min(readings[key] for key in ("minimumLanguageThresholdMargin",
                    "minimumInternalThresholdMargin", "minimumDeployedThresholdMargin")),
                "calibrated": _calibrated(readings), "rolledBack": False,
                "objective": "structured action trajectory imitation", "preferenceLabels": False,
                "rewardModel": False}
    finally:
        for module, training in modes:
            module.training = training


def train_mini_tool_route_head(brain, trajectories, *, negative_examples=(), maximum_steps=160, online=False):
    """Fit the unchanged typed internal route CE and optional anchor KL loss."""
    host = _host(brain)
    head = brain.decoder.tool_route_head
    texts, routes = [], []
    for trajectory in trajectories:
        values = tuple(trajectory.get(key) for key in ("toolId", "action", "utterance"))
        if not all(isinstance(value, str) and value.strip() for value in values):
            raise ValueError("tool route supervision requires typed identity and utterance")
        tool_id, action, utterance = values
        routes.append((tool_id, action))
        texts.append(utterance)
    for negative in negative_examples:
        texts.append(str(negative["utterance"]))
    if not texts:
        return {"ready": False, "steps": 0, "reason": "no-typed-supervision"}
    rate = float(brain.config.learning_rate)
    if not math.isfinite(rate) or rate < 0:
        raise ValueError("Mini source learning rate must be finite and nonnegative")
    if not rate:
        return {"ready": False, "steps": 0, "reason": "learning-rate-zero"}
    _boundary(brain, "Mini typed route curriculum")
    # These are nonlearned schema/control buffers, not copies of Mini masters.
    controls = {name: head._buffers[name] for name in ("route_keys", "route_features")}
    modes = tuple((module, module.training) for module in head.modules())
    width = int(head.internal_query.in_features)
    anchor_rows = 2 * width + 1 if online else 0
    scratch = 131072 + 256 * ((len(texts) + anchor_rows) * (width + head.latent_width + len(routes)
        + int(head.route_keys.shape[0]) + 1) + (len(routes) + int(head.route_keys.shape[0]) + 1) * head.feature_width)
    completed = 0
    try:
        with host.memory.policy.reserve_ram(scratch, "Mini typed route features and objective"):
            with torch.inference_mode(False), torch.no_grad(), brain.working_attention_pager.activate():
                labels = torch.tensor([head.register_route(tool_id, action) + 1 for tool_id, action in routes]
                    + [0] * len(negative_examples), dtype=torch.long)
                states = torch.cat([brain._idea_model_vector(brain.memory.vector_for_text(text))
                    .detach().reshape(1, -1) for text in texts], dim=0)
                head.eval()
                anchors, anchor_targets = None, None
                if online:
                    basis = torch.eye(width)
                    anchors = torch.cat((basis, -basis, torch.zeros((1, width))), dim=0)
                    anchor_targets = head.forward_internal(anchors).softmax(-1).detach()

            def objective():
                loss = F.cross_entropy(head.forward_internal(states), labels)
                if anchor_targets is not None:
                    loss = loss + .25 * F.kl_div(head.forward_internal(anchors).log_softmax(-1),
                        anchor_targets, reduction="batchmean")
                return loss

            def read():
                with torch.no_grad(), brain.working_attention_pager.activate():
                    loss = _scalar(objective())
                    confidence = float(head.forward_internal(states).softmax(-1).gather(1, labels[:, None]).min())
                    return loss, confidence

            initial_loss, _ = read()
            owners = tuple(owner for owner in host.owners() if owner._name.startswith(
                ("decoder.tool_route_head.internal_query", "decoder.tool_route_head.candidate")))
            with torch.inference_mode(False), torch.enable_grad(), mini_owner_learning(brain.core_pager,
                    tuple((owner, owner.revision) for owner in owners)) as updates:
                parameters, changed = _parameters(updates), set()
                for _ in range(max(1, int(maximum_steps))):
                    _boundary(brain, "Mini typed route curriculum step")
                    with _iteration(head.internal_query):
                        changed.update(_gradient_step(objective, parameters, .025, 1.0, brain.working_attention_pager))
                        _, confidence = read()
                    completed += 1
                    if confidence >= .90:
                        break
                _publish(updates, changed)
                _cancelled(brain)
            final_loss, confidence = read()
            with torch.no_grad():
                head.internal_training_steps.add_(completed)
                if online:
                    head.experience_updates.add_(len(trajectories))
            brain.counters["training_steps"] += completed
            return {"ready": confidence >= .70, "steps": completed,
                "minimumTrainingTargetProbability": confidence, "minimumInternalTrainingTargetProbability": confidence,
                "records": len(texts), "routeCount": int(head.route_keys.shape[0]),
                "internalTrainingSteps": int(head.internal_training_steps.item()),
                "objective": "typed-internal-route-cross-entropy", "trainingRepresentation": "active-neural-state",
                "generalizationVerified": False, "initialLoss": initial_loss, "finalLoss": final_loss}
    except BaseException:
        head._buffers.update(controls)
        raise
    finally:
        for module, training in modes:
            module.training = training


__all__ = ["calibrate_mini_action_policy", "train_mini_tool_route_head"]
