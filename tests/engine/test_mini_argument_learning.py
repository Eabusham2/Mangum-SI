import pytest
import torch

from tests.engine.test_mini_curriculum_heads import mini_app


SCHEMAS = [{"id": "fixture.number", "actions": ["set"], "grant": "ask",
    "inputSchema": {"type": "object", "properties": {"x": {"type": "integer"}},
                    "required": ["x"], "additionalProperties": False}}]
TRAJECTORIES = [{"toolId": "fixture.number", "action": "set", "utterance": "Set one.",
                 "arguments": {"x": 1}}]


def _seals(brain):
    return {owner._name: owner._publication for owner in brain._mini_native_host.owners()}


def test_argument_byte_prediction_changes_only_real_argument_owners(mini_app):
    from omni_core.mini_argument_learning import train_mini_action_argument_head

    brain = mini_app
    before = _seals(brain)
    counter = brain.counters["training_steps"]
    result = train_mini_action_argument_head(brain, TRAJECTORIES, grounded=True, schemas=SCHEMAS)
    head = brain.decoder.action_argument_head
    assert result["steps"] == 3 and result["groundedTrainingSteps"] == 3
    assert result["finalLoss"] < result["initialLoss"]
    with torch.no_grad(), brain.working_attention_pager.activate():
        state = brain._idea_model_vector(brain.memory.vector_for_text("Set one.")).reshape(1, -1)
        features = head.schema_features("fixture.number", "set", SCHEMAS[0])[None]
        actual_loss = float(head.supervised_loss(state, features, {"x": 1}))
    assert result["finalLoss"] == pytest.approx(actual_loss, abs=1e-5)
    assert head.training_steps.item() == 3 and head.grounded_for("fixture.number", "set") == 1
    assert brain.counters["training_steps"] == counter + 3
    after = _seals(brain)
    changed = [name for name in before if before[name] != after[name]]
    assert changed and all(name.startswith("decoder.action_argument_head.") for name in changed)
    assert any("token_embedding" in name for name in changed)
    assert not tuple(head.parameters())


def test_argument_cancel_discards_enrollment_counters_and_factor_publications(mini_app):
    from omni_core.mini_argument_learning import train_mini_action_argument_head

    brain = mini_app
    head = brain.decoder.action_argument_head
    before, counter = _seals(brain), brain.counters["training_steps"]
    calls = 0

    def cancel():
        nonlocal calls
        calls += 1
        return calls >= 3

    brain._learning_cancel_check = cancel
    with pytest.raises(InterruptedError):
        train_mini_action_argument_head(brain, TRAJECTORIES, grounded=False, schemas=SCHEMAS)
    assert head.route_keys.shape == (0, 32) and head.grounded_route_updates.numel() == 0
    assert head.training_steps.item() == 0 and head.grounded_steps.item() == 0
    assert brain.counters["training_steps"] == counter and _seals(brain) == before


def test_argument_invalid_schema_and_zero_rate_do_not_enroll_routes(mini_app):
    from omni_core.mini_argument_learning import train_mini_action_argument_head

    brain = mini_app
    before = _seals(brain)
    invalid = [{**TRAJECTORIES[0], "arguments": {"x": "wrong"}}]
    result = train_mini_action_argument_head(brain, invalid, grounded=True, schemas=SCHEMAS)
    assert not result["ready"] and result["rejected"] == ["arguments-reject-structural-schema"]
    brain.config.learning_rate = 0
    result = train_mini_action_argument_head(brain, TRAJECTORIES, grounded=True, schemas=SCHEMAS)
    assert result["reason"] == "learning-rate-zero"
    assert brain.decoder.action_argument_head.route_keys.shape[0] == 0
    assert _seals(brain) == before


def _retention_inputs(brain):
    from omni_core.mini_curriculum_heads import calibrate_mini_action_policy

    values = brain._starter_action_features(indices=(0, 1))
    calibrate_mini_action_policy(brain, max_steps=0, strict=False, feature_batch=values)
    # Explicit test provenance, not a trained-model or deployed-success claim.
    brain._ground_up_action_origin_verified = True
    brain.ground_up_training_manifest = {}
    with torch.no_grad():
        language = brain.decoder.action_policy(values[0][:1])
        internal = brain.decoder.internal_action_policy(values[1][:1])
    return dict(pre_language_logits=language, pre_internal_logits=internal,
                pre_action_emitted=False, post_language_feature=values[0][:1],
                post_internal_feature=values[1][:1])


def test_retention_requires_origin_and_rejects_other_route_geometry(mini_app):
    from omni_core.mini_argument_learning import retain_mini_action_policy

    brain = mini_app
    assert retain_mini_action_policy(brain, pre_language_logits=None, pre_internal_logits=None,
        pre_action_emitted=False, post_language_feature=None, post_internal_feature=None) is None
    inputs = _retention_inputs(brain)
    inputs["post_language_feature"] = torch.zeros(2, brain.config.d_model)
    before = _seals(brain)
    with pytest.raises(ValueError, match="single-route"):
        retain_mini_action_policy(brain, **inputs)
    assert _seals(brain) == before


def test_failed_retention_replays_current_features_and_discards_staged_heads(mini_app):
    from omni_core.brain import GROUND_UP_ACTION_EXAMPLES
    from omni_core.mini_argument_learning import retain_mini_action_policy

    brain = mini_app
    inputs = _retention_inputs(brain)
    before, counter = _seals(brain), brain.counters["training_steps"]
    result = retain_mini_action_policy(brain, **inputs, max_steps=1, exact_route_decoder_forwards=2)
    assert result["rolledBack"] and not result["calibrated"] and result["steps"] == 0
    assert result["attemptedSteps"] == 1
    assert result["canonicalDecoderForwards"] == 1
    assert result["canonicalFeatureVectors"] == len(GROUND_UP_ACTION_EXAMPLES)
    assert result["exactRouteDecoderForwards"] == 2
    assert _seals(brain) == before and brain.counters["training_steps"] == counter
    assert brain.counters["action_retention_checks"] == 1
    assert brain.counters["action_retention_failures"] == 1


def test_retention_cancellation_propagates_without_learning_or_failure_metadata(mini_app):
    from omni_core.brain import ChatGenerationCancelled
    from omni_core.mini_argument_learning import retain_mini_action_policy

    brain = mini_app
    inputs = _retention_inputs(brain)
    before, counters = _seals(brain), dict(brain.counters)
    calls = 0

    def cancel():
        nonlocal calls
        calls += 1
        # Enter the native owner scope before cancelling at its first step.
        return calls >= 2

    brain._learning_cancel_check = cancel
    with pytest.raises((InterruptedError, ChatGenerationCancelled)):
        retain_mini_action_policy(brain, **inputs, max_steps=1)
    assert _seals(brain) == before and brain.counters == counters
