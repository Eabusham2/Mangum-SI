from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F

from omni_core.config import OmniConfig
from omni_core.offload import MIB
from tests.engine.test_mini_descriptor_boundary import descriptor


@pytest.fixture
def mini_app(tmp_path):
    from omni_core.mini_adaptive_application import construct_mini_application

    config = replace(OmniConfig.micro(liquid_steps=4), device="cpu", storage_pool_bytes=64 * MIB,
                     native_architecture=descriptor())
    brain = construct_mini_application("curriculum-fixture", tmp_path / "brain", config)
    try:
        yield brain
    finally:
        brain.close()


def _action_features(brain):
    # The real extractor, framing and two deployed channels; only fixture rows
    # are selected here, not a production curriculum or objective override.
    return brain._starter_action_features(indices=(0, 1))


def test_action_qat_changes_both_actual_heads_and_reduces_packed_loss(mini_app):
    from omni_core.mini_curriculum_heads import calibrate_mini_action_policy

    brain = mini_app
    values = _action_features(brain)
    owners = brain._mini_native_host.owners()
    before = {owner._name: owner.revision for owner in owners}
    counter = brain.counters["training_steps"]
    public_rng = torch.random.get_rng_state().clone()
    result = calibrate_mini_action_policy(brain, max_steps=8, minimum_steps=8,
                                         strict=False, feature_batch=values)
    with torch.no_grad():
        language = brain.decoder.action_policy(values[0])
        internal = brain.decoder.internal_action_policy(values[1])
        loss = F.cross_entropy(language, values[2]) + F.cross_entropy(internal, values[2])
    assert result["steps"] == 8 and brain.counters["training_steps"] == counter + 8
    assert result["finalLoss"] == pytest.approx(float(loss), abs=1e-6)
    assert result["finalLoss"] < result["initialLoss"]
    assert result["minimumInternalTargetConfidence"] > 0
    for owner in owners:
        if owner._name.startswith(("decoder.action_policy.", "decoder.internal_action_policy.")):
            assert owner.revision == before[owner._name] + 1
        else:
            assert owner.revision == before[owner._name]
    assert not tuple(brain.decoder.parameters())
    assert torch.equal(public_rng, torch.random.get_rng_state())


def test_strict_action_failure_discards_all_masters_and_counters(mini_app):
    from omni_core.mini_curriculum_heads import calibrate_mini_action_policy

    brain = mini_app
    values = _action_features(brain)
    seals = {owner._name: owner._publication for owner in brain._mini_native_host.owners()}
    counter = brain.counters["training_steps"]
    with pytest.raises(RuntimeError, match="confidence margin"):
        calibrate_mini_action_policy(brain, max_steps=1, strict=True, feature_batch=values)
    assert seals == {owner._name: owner._publication for owner in brain._mini_native_host.owners()}
    assert brain.counters["training_steps"] == counter


def test_action_cancellation_after_staging_publishes_nothing(mini_app):
    from omni_core.mini_curriculum_heads import calibrate_mini_action_policy

    brain = mini_app
    values = _action_features(brain)
    seals = {owner._name: owner._publication for owner in brain._mini_native_host.owners()}
    counter = brain.counters["training_steps"]
    calls = 0

    def cancel():
        nonlocal calls
        calls += 1
        return calls >= 3

    brain._learning_cancel_check = cancel
    with pytest.raises(InterruptedError):
        calibrate_mini_action_policy(brain, max_steps=1, strict=False, feature_batch=values)
    assert calls == 3
    assert brain.counters["training_steps"] == counter
    assert seals == {owner._name: owner._publication for owner in brain._mini_native_host.owners()}


def test_tool_route_qat_teaches_actual_internal_candidates_not_legacy_query(mini_app):
    from omni_core.brain import GROUND_UP_TOOL_TRAJECTORIES, GROUND_UP_TOOL_NEGATIVE_EXAMPLES
    from omni_core.mini_curriculum_heads import train_mini_tool_route_head

    brain = mini_app
    before = {owner._name: owner.revision for owner in brain._mini_native_host.owners()}
    counter = brain.counters["training_steps"]
    result = train_mini_tool_route_head(brain, GROUND_UP_TOOL_TRAJECTORIES[:2],
        negative_examples=GROUND_UP_TOOL_NEGATIVE_EXAMPLES[:1], maximum_steps=4, online=True)
    assert 1 <= result["steps"] <= 4
    assert result["finalLoss"] < result["initialLoss"]
    assert brain.counters["training_steps"] == counter + result["steps"]
    assert brain.decoder.tool_route_head.internal_training_steps.item() == result["steps"]
    assert brain.decoder.tool_route_head.experience_updates.item() == 2
    assert result["records"] == 3
    for owner in brain._mini_native_host.owners():
        if owner._name.startswith(("decoder.tool_route_head.internal_query", "decoder.tool_route_head.candidate")):
            assert owner.revision == before[owner._name] + 1
        else:
            assert owner.revision == before[owner._name]


def test_tool_failure_rolls_back_structural_enrollment_and_all_weights(mini_app):
    from omni_core.brain import GROUND_UP_TOOL_TRAJECTORIES
    from omni_core.mini_curriculum_heads import train_mini_tool_route_head

    brain = mini_app
    head = brain.decoder.tool_route_head
    seals = {owner._name: owner._publication for owner in brain._mini_native_host.owners()}
    counter = brain.counters["training_steps"]
    calls = 0

    def cancel():
        nonlocal calls
        calls += 1
        return calls >= 3

    brain._learning_cancel_check = cancel
    with pytest.raises(InterruptedError):
        train_mini_tool_route_head(brain, GROUND_UP_TOOL_TRAJECTORIES[:1], maximum_steps=2)
    assert head.route_keys.shape[0] == 0 and head.route_features.shape[0] == 0
    assert head.internal_training_steps.item() == 0
    assert brain.counters["training_steps"] == counter
    assert seals == {owner._name: owner._publication for owner in brain._mini_native_host.owners()}


def test_default_action_path_keeps_every_existing_startup_target(mini_app):
    from omni_core.brain import GROUND_UP_ACTION_EXAMPLES, ACTION_KINDS
    from omni_core.mini_curriculum_heads import calibrate_mini_action_policy

    brain = mini_app
    result = calibrate_mini_action_policy(brain, max_steps=1, strict=False)
    assert result["examples"] == len(GROUND_UP_ACTION_EXAMPLES)
    assert brain._starter_action_target_cache.tolist() == [ACTION_KINDS.index(kind)
        for _, kind in GROUND_UP_ACTION_EXAMPLES]
    assert result["steps"] == 1


def test_invalid_action_source_rejects_before_native_updates(mini_app):
    from omni_core.mini_curriculum_heads import calibrate_mini_action_policy

    brain = mini_app
    seals = {owner._name: owner._publication for owner in brain._mini_native_host.owners()}
    with pytest.raises(ValueError, match="feature"):
        calibrate_mini_action_policy(brain, max_steps=1, strict=False, feature_batch=())
    assert seals == {owner._name: owner._publication for owner in brain._mini_native_host.owners()}


def test_zero_source_rate_does_not_enroll_tool_routes(mini_app):
    from omni_core.brain import GROUND_UP_TOOL_TRAJECTORIES
    from omni_core.mini_curriculum_heads import train_mini_tool_route_head

    brain = mini_app
    brain.config.learning_rate = 0.0
    result = train_mini_tool_route_head(brain, GROUND_UP_TOOL_TRAJECTORIES[:1])
    assert result == {"ready": False, "steps": 0, "reason": "learning-rate-zero"}
    assert brain.decoder.tool_route_head.route_keys.shape[0] == 0


def test_atomic_head_publication_keeps_early_update_when_last_adjoint_is_zero(mini_app):
    from omni_core.mini_curriculum_heads import _parameters, _publish
    from omni_core.mini_native_linear import mini_owner_learning

    brain = mini_app
    owner = brain.decoder.action_policy.hidden.owner
    revision = owner.revision
    with torch.enable_grad(), mini_owner_learning(brain.core_pager, ((owner, revision),)) as updates:
        parameters = _parameters(updates)
        parameter = parameters[0]
        parameter.sum().backward()
        with torch.no_grad():
            parameter.add_(parameter.grad, alpha=-.003)
        # A later objective can have no adjoint for this same factor. It must
        # not erase the prior genuine update at the shared publication edge.
        parameter.grad.zero_()
        _publish(updates, {id(parameter)})
    assert owner.revision == revision + 1


def test_actual_action_worker_dispatches_native_mini_training(mini_app):
    brain = mini_app
    values = _action_features(brain)
    owner = brain.decoder.internal_action_policy.hidden.owner
    before = owner.revision
    result = brain._calibrate_starter_action_policy(max_steps=1, strict=False, _feature_batch=values)
    assert result["steps"] == 1 and result["applied"]
    assert owner.revision == before + 1


def test_actual_tool_worker_dispatches_native_mini_training(mini_app):
    from omni_core.brain import GROUND_UP_TOOL_TRAJECTORIES

    brain = mini_app
    owner = brain.decoder.tool_route_head.internal_query.owner
    before = owner.revision
    result = brain._train_tool_route_head(GROUND_UP_TOOL_TRAJECTORIES[:1], maximum_steps=1)
    assert result["steps"] == 1
    assert owner.revision == before + 1
