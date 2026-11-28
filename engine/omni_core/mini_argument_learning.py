"""Original typed-byte and exact-route objectives on Mini factor owners.

Only the existing native heads participate. Structural enrollment and control
counters share the publication fate of their actual staged factor updates.
"""
from __future__ import annotations

import json
import math

import torch
import torch.nn.functional as F

from .mini_curriculum_heads import (
    _host, _boundary, _cancelled, _parameters, _gradient_step, _iteration,
    _publish, _scalar, _action_values, _calibrated,
)
from .mini_native_linear import mini_owner_learning


def train_mini_action_argument_head(brain, trajectories, *, grounded, schemas=None):
    """Teacher-force schema-valid argument bytes with the original 1/3 passes."""
    from .basic_tool_learning import _argument_records
    from .capability_rehearsal import structural_capability_schemas

    host = _host(brain)
    head = getattr(brain.decoder, "action_argument_head", None)
    if head is None or not hasattr(brain.memory, "vector_for_text"):
        return {"ready": False, "steps": 0, "reason": "neural-state-unavailable"}
    if type(grounded) is not bool:
        raise TypeError("Mini argument grounding must be the actual caller choice")
    rate = float(brain.config.learning_rate)
    if not math.isfinite(rate) or rate < 0:
        raise ValueError("Mini argument learning rate must be finite and nonnegative")
    if not rate:
        return {"ready": False, "steps": 0, "reason": "learning-rate-zero"}
    normalized = brain._normalize_tool_schemas(schemas if schemas is not None else structural_capability_schemas())
    records, rejected = _argument_records(brain, trajectories, normalized)
    if not records:
        return {"ready": False, "steps": 0, "reason": "no-schema-valid-argument-records", "rejected": rejected}
    _boundary(brain, "Mini typed argument curriculum")
    names = ("route_keys", "grounded_route_updates", "training_steps", "grounded_steps")
    modes = tuple((module, module.training) for module in head.modules())
    controls = None
    counter, completed = brain.counters["training_steps"], 0
    longest = max(len(row[3]) for row in records)
    scratch = (131072 + len(records) * (512 + 128 * (head.dimensions + int(brain.config.vsa_dim)))
        + (longest + 1) * (128 * head.dimensions + 32 * head.output_count + 128)
        + 32 * sum(len(row[2].encode("utf-8")) + len(row[3]) + len(row[4]) for row in records))
    try:
        with host.memory.policy.reserve_ram(scratch, "Mini typed argument source and byte objective"):
            with torch.inference_mode(False), torch.no_grad(), brain.working_attention_pager.activate():
                controls = {name: head._buffers[name].detach().clone() for name in names}
                samples = []
                for tool_id, action, utterance, encoded, schema_bytes in records:
                    features = head.schema_features(tool_id, action, json.loads(schema_bytes))
                    state = brain._idea_model_vector(brain.memory.vector_for_text(utterance)).detach().reshape(1, -1)
                    samples.append((state, features[None], json.loads(encoded), head.register_route(tool_id, action)))
                head.eval()

                def read():
                    return sum(_scalar(head.supervised_loss(state, features, arguments))
                        for state, features, arguments, _index in samples) / len(samples)

                initial_loss = read()
            owners = tuple(owner for owner in host.owners() if owner._name.startswith("decoder.action_argument_head."))
            with torch.inference_mode(False), torch.enable_grad(), mini_owner_learning(brain.core_pager,
                    tuple((owner, owner.revision) for owner in owners)) as updates:
                parameters, changed = _parameters(updates), set()
                for _ in range(3 if grounded else 1):
                    _boundary(brain, "tool-argument-learning")
                    for state, features, arguments, _index in samples:
                        with _iteration(head.condition):
                            changed.update(_gradient_step(lambda: head.supervised_loss(state, features, arguments),
                                parameters, .006 if grounded else .003, 1.0, brain.working_attention_pager))
                        completed += 1
                with _iteration(head.condition), torch.no_grad(), brain.working_attention_pager.activate():
                    final_loss = read()
                _publish(updates, changed)
                _cancelled(brain)
                with torch.no_grad():
                    head.training_steps.add_(completed)
                    if grounded:
                        head.grounded_steps.add_(completed)
                        for _state, _features, _arguments, index in samples:
                            head.grounded_route_updates[index].add_(1)
                brain.counters["training_steps"] += completed
            return {"ready": completed > 0, "steps": completed, "grounded": grounded,
                "groundedTrainingSteps": int(head.grounded_steps.item()), "records": len(samples),
                "rejected": rejected, "objective": "typed-argument-byte-prediction",
                "generalizationVerified": False, "initialLoss": initial_loss, "finalLoss": final_loss}
    except BaseException:
        if controls is not None:
            head._buffers.update(controls)
        brain.counters["training_steps"] = counter
        raise
    finally:
        for module, training in modes:
            module.training = training


def retain_mini_action_policy(brain, *, pre_language_logits, pre_internal_logits,
        pre_action_emitted, post_language_feature, post_internal_feature,
        exact_route_decoder_forwards=0, max_steps=96):
    """Distill the actual routed decision against fresh canonical neural replay.

    Mini has no dense optimizer/stability copies: the factor-owner transaction
    is its rollback boundary. Only recovered confidence margins publish it.
    """
    from .brain import (AdaptiveBrain, ACTION_KINDS, ACTION_KIND_EMISSION_CONFIDENCE,
                        GROUND_UP_ACTION_EXAMPLES, ChatGenerationCancelled)
    from .offload import NeuralStateResourcePause

    host = _host(brain)
    if not AdaptiveBrain._can_retain_native_action_policy(brain):
        return None
    supplied = (pre_language_logits, pre_internal_logits, post_language_feature, post_internal_feature)
    shapes = ((1, len(ACTION_KINDS)), (1, len(ACTION_KINDS)),
              (1, brain.config.d_model), (1, brain.config.idea_dim))
    if (type(pre_action_emitted) is not bool
            or any(type(value) is not torch.Tensor or value.device.type != "cpu"
                or value.dtype != torch.float32 or value.requires_grad or tuple(value.shape) != shape
                or not bool(torch.isfinite(value).all()) for value, shape in zip(supplied, shapes))):
        raise ValueError("Mini retention requires actual single-route CPU F32 teachers/features")
    rate = float(brain.config.learning_rate)
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError("Mini retention requires a positive finite learning rate")
    maximum = max(0, min(96, int(max_steps)))
    route_forwards = max(0, int(exact_route_decoder_forwards))
    _boundary(brain, "Mini exact-route retention")
    modes = tuple((module, module.training) for module in brain.decoder.modules())
    counter = brain.counters["training_steps"]
    completed = 0
    readings, exact_ready, canonical_ready = {}, False, False
    actual_kind, actual_confidence = "talk", 0.0
    heads = brain.decoder.action_policy, brain.decoder.internal_action_policy
    scratch = 131072 + (len(GROUND_UP_ACTION_EXAMPLES) + 1) * (
        128 * (brain.config.d_model + brain.config.idea_dim) + 8192)
    try:
        with host.memory.policy.reserve_ram(scratch, "Mini exact-route teachers and canonical replay"):
            with torch.inference_mode(False), torch.no_grad(), brain.working_attention_pager.activate():
                pre_language, pre_internal, post_language, post_internal = tuple(value.detach().clone() for value in supplied)
                pre_deployed = (.35 * pre_language + .65 * pre_internal).softmax(-1)
                target = pre_deployed.argmax(-1)
                target_index = int(target.item())
                target_kind = ACTION_KINDS[target_index]
                pre_confidence = float(pre_deployed[0, target_index])
                emission_threshold = ACTION_KIND_EMISSION_CONFIDENCE[target_kind]
                required_confidence = (max(emission_threshold + .02, min(pre_confidence, .90))
                    if pre_action_emitted else max(0., pre_confidence - .02))
                # Never substitute the origin's cached features for this current pass.
                canonical_language, canonical_internal, canonical_targets = _action_values(
                    brain, AdaptiveBrain._starter_action_features(brain))
                language_features = torch.cat((canonical_language, post_language), dim=0)
                internal_features = torch.cat((canonical_internal, post_internal), dim=0)
                language_teacher, internal_teacher = pre_language.softmax(-1), pre_internal.softmax(-1)
                for head in heads:
                    head.eval()

            def read():
                nonlocal actual_kind, actual_confidence, readings
                with torch.no_grad(), brain.working_attention_pager.activate():
                    language_logits, internal_logits = heads[0](language_features), heads[1](internal_features)
                    readings = AdaptiveBrain._action_calibration_reading(language_logits[:-1], internal_logits[:-1], canonical_targets)
                    actual_probabilities = (.35 * language_logits[-1:] + .65 * internal_logits[-1:]).softmax(-1)
                    actual_index = int(actual_probabilities.argmax(-1).item())
                    actual_kind = ACTION_KINDS[actual_index]
                    actual_confidence = float(actual_probabilities[0, target_index])
                    exact = actual_index == target_index and actual_confidence >= required_confidence
                    if not pre_action_emitted and emission_threshold > 0 and pre_confidence < emission_threshold:
                        exact = exact and actual_confidence < emission_threshold
                    return exact, _calibrated(readings)

            def objective():
                language_logits, internal_logits = heads[0](language_features), heads[1](internal_features)
                canonical_loss = F.cross_entropy(language_logits[:-1], canonical_targets) + F.cross_entropy(internal_logits[:-1], canonical_targets)
                actual_language, actual_internal = language_logits[-1:], internal_logits[-1:]
                hard_loss = (F.cross_entropy(.35 * actual_language + .65 * actual_internal, target)
                    if pre_action_emitted else torch.zeros(()))
                distillation = (F.kl_div(actual_language.log_softmax(-1), language_teacher, reduction="batchmean")
                    + F.kl_div(actual_internal.log_softmax(-1), internal_teacher, reduction="batchmean"))
                return .25 * canonical_loss + hard_loss + (.20 if pre_action_emitted else 1.) * distillation

            exact_ready, canonical_ready = read()
            owners = tuple(owner for owner in host.owners() if owner._name.startswith(
                ("decoder.action_policy.", "decoder.internal_action_policy.")))
            try:
                if not exact_ready or not canonical_ready:
                    with torch.inference_mode(False), torch.enable_grad(), mini_owner_learning(brain.core_pager,
                            tuple((owner, owner.revision) for owner in owners)) as updates:
                        parameters, changed = _parameters(updates), set()
                        for _ in range(maximum):
                            _boundary(brain, "Mini exact-route retention step")
                            with _iteration(heads[0].hidden):
                                changed.update(_gradient_step(objective, parameters, .02,
                                    float(brain.config.grad_clip), brain.working_attention_pager))
                                exact_ready, canonical_ready = read()
                            completed += 1
                            if exact_ready and canonical_ready:
                                break
                        if not exact_ready or not canonical_ready:
                            raise RuntimeError("exact-route action retention did not recover its margin")
                        _publish(updates, changed)
                        _cancelled(brain)
                        brain.counters["training_steps"] += completed
                else:
                    _cancelled(brain)
                result = {"calibrated": True, "rolledBack": False, "steps": completed,
                    "applied": completed > 0, "actualRoutePreserved": True,
                    "canonicalReplayReady": canonical_ready, "canonicalReplayMetrics": readings,
                    "mainOptimizerHeadStatesCleared": 0}
            except (InterruptedError, ChatGenerationCancelled, NeuralStateResourcePause):
                brain.counters["training_steps"] = counter
                raise
            except Exception as error:
                brain.counters["training_steps"] = counter
                result = {"calibrated": False, "rolledBack": True, "steps": 0, "applied": False,
                    "actualRoutePreserved": False, "canonicalReplayReady": False,
                    "failureType": type(error).__name__, "failure": str(error)[:240]}
            result.update(mode="exact-route-self-distillation+current-neural-replay", attemptedSteps=completed,
                exactRouteDecoderForwards=route_forwards, canonicalDecoderForwards=1,
                canonicalFeatureVectors=int(canonical_targets.numel()), actualPreKind=target_kind,
                actualPreConfidence=pre_confidence, actualPreActionEmitted=pre_action_emitted,
                actualPostKind=actual_kind, actualPostConfidence=actual_confidence,
                actualRequiredConfidence=required_confidence, syntheticDeployedGuarantee=False)
            brain.counters["action_retention_checks"] += 1
            if result["calibrated"]:
                brain.counters["action_retention_replays"] += result["steps"]
            else:
                brain.counters["action_retention_failures"] += 1
            return result
    finally:
        for module, training in modes:
            module.training = training


__all__ = ["train_mini_action_argument_head", "retain_mini_action_policy"]
