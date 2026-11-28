"""Real solo Mini maintenance rehearsal, without a foundation or tool execution."""
import copy

import pytest
import torch

from omni_core import connected_capabilities
from omni_core.capability_rehearsal import CapabilityRehearsalPolicy, rehearse_capabilities
from omni_core.ground_up import (
    GROUND_UP_TOOL_NEGATIVE_EXAMPLES, GROUND_UP_TOOL_TRAJECTORIES, current_ground_up_curriculum_manifest,
)
from omni_core.mini_application_checkpoint import capture_mini_scoped_publications, mini_core_stream_checksums
from tests.engine.test_mini_curriculum_heads import mini_app


_HEADS = ("action_policy", "internal_action_policy", "tool_route_head", "action_argument_head")


@pytest.fixture
def prepared(mini_app, monkeypatch):
    brain = mini_app
    # The actual static source and route registration are sufficient for this
    # maintenance boundary. Do not fake an origin release or train a startup.
    brain.ground_up_training_manifest = current_ground_up_curriculum_manifest()
    extractor = brain._starter_action_features
    monkeypatch.setattr(brain, "_starter_action_features", lambda: extractor(indices=(0, 1)))
    row = next(row for row in GROUND_UP_TOOL_TRAJECTORIES if row["toolId"] == "studio.settings" and not row["arguments"])
    monkeypatch.setattr(connected_capabilities, "GROUND_UP_TOOL_TRAJECTORIES", (row,))
    monkeypatch.setattr(connected_capabilities, "GROUND_UP_TOOL_NEGATIVE_EXAMPLES", GROUND_UP_TOOL_NEGATIVE_EXAMPLES[:1])
    brain.decoder.tool_route_head.register_route(row["toolId"], row["action"])
    return brain, tuple(getattr(brain.decoder, name) for name in _HEADS)


def test_solo_mini_rehearsal_measures_a_real_packed_candidate_then_restores_exact_owner_bytes(prepared):
    mini_app, heads = prepared
    before = capture_mini_scoped_publications(mini_app, heads)
    streams = mini_core_stream_checksums(mini_app)
    rng = torch.random.get_rng_state().clone()
    modes = tuple(module.training for module in mini_app.decoder.modules())
    counters = dict(mini_app.counters)
    cursors = copy.deepcopy(mini_app.ingestion_checkpoints)
    with torch.enable_grad():
        receipt = rehearse_capabilities(mini_app, phase="final", committed_global_waves=1,
            policy=CapabilityRehearsalPolicy(maximum_action_steps=1), baseline_minimum_probability=1.0)
    assert receipt["action"]["attemptedSteps"] == 1
    assert receipt["candidateOwners"] == list(_HEADS) and receipt["argumentStepsAttempted"] == 1
    assert receipt["ownerChecksumCandidate"] != receipt["ownerChecksumBefore"]
    assert receipt["ownerChecksumAfter"] == receipt["ownerChecksumBefore"]
    assert receipt["rollbackVerified"] and not receipt["candidateAccepted"] and not receipt["regressionGatePassed"]
    assert receipt["before"] == receipt["after"] and receipt["parameterSteps"] == 0
    assert receipt["detachedCorticalFeatures"] and not receipt["readinessProbeExecuted"] and not receipt["executedActions"]
    assert capture_mini_scoped_publications(mini_app, heads) == before
    assert mini_core_stream_checksums(mini_app) == streams and torch.equal(torch.random.get_rng_state(), rng)
    assert mini_app.counters["training_steps"] == counters["training_steps"]
    assert mini_app.counters["action_retention_checks"] == counters.get("action_retention_checks", 0) + 1
    assert mini_app.ingestion_checkpoints == cursors and tuple(module.training for module in mini_app.decoder.modules()) == modes


def test_solo_mini_rehearsal_keeps_grounded_and_experience_heads_out_of_gradients(prepared):
    brain, (_action, _internal, route, arguments) = prepared
    route.experience_updates.fill_(1)
    arguments.grounded_steps.fill_(1)
    argument_before = brain._mini_native_host.owners()
    protected = capture_mini_scoped_publications(brain, (route, arguments))
    protected_gradient_calls = []

    def gradient_mode(module, _inputs):
        protected_gradient_calls.append((module, torch.is_grad_enabled()))

    with route.internal_query.register_forward_pre_hook(gradient_mode), arguments.condition.register_forward_pre_hook(gradient_mode):
        receipt = rehearse_capabilities(brain, phase="middle", committed_global_waves=1,
                                      policy=CapabilityRehearsalPolicy(maximum_action_steps=1))
    assert receipt["candidateOwners"] == list(_HEADS[:2])
    assert receipt["protectedOwners"] == {"tool_route_head": "independent-experience-route-learning",
        "action_argument_head": "confirmed-grounded-argument-learning"}
    assert receipt["argumentStepsAttempted"] == 0 and receipt["action"]["attemptedSteps"] == 1
    assert receipt["ownerChecksumCandidate"] != receipt["ownerChecksumBefore"]
    assert receipt["before"]["routeLoss"] == receipt["candidate"]["routeLoss"]
    assert receipt["before"]["argumentLoss"] == receipt["candidate"]["argumentLoss"]
    assert {module for module, _ in protected_gradient_calls} == {route.internal_query, arguments.condition}
    assert not any(enabled for _, enabled in protected_gradient_calls)
    assert capture_mini_scoped_publications(brain, (route, arguments)) == protected
    assert brain._mini_native_host.owners() == argument_before


def test_solo_mini_stop_during_candidate_scoring_restores_the_original_heads(prepared, monkeypatch):
    brain, heads = prepared
    before = capture_mini_scoped_publications(brain, heads)
    streams = mini_core_stream_checksums(brain)
    counters = dict(brain.counters)
    stopped = False
    measurements = 0
    real_measure = connected_capabilities._measure

    def measure_and_deliver_stop(owner, samples):
        nonlocal stopped, measurements
        measured = real_measure(owner, samples)
        measurements += 1
        if measurements == 2:
            assert capture_mini_scoped_publications(owner, heads) != before
            stopped = True
        return measured

    monkeypatch.setattr(connected_capabilities, "_measure", measure_and_deliver_stop)
    monkeypatch.setattr(brain, "_learning_cancel_check", lambda: stopped, raising=False)
    with pytest.raises(InterruptedError):
        rehearse_capabilities(brain, phase="middle", committed_global_waves=1,
            policy=CapabilityRehearsalPolicy(maximum_action_steps=1))
    assert stopped and measurements == 2
    assert capture_mini_scoped_publications(brain, heads) == before
    assert mini_core_stream_checksums(brain) == streams
    assert brain.counters == counters


def test_solo_mini_rehearsal_does_not_replace_live_expert_activity(prepared):
    brain, _heads = prepared
    live = {"policy": "existing generation", "mode": "sparse-batch-union", "scheduledExperts": 3}
    brain.decoder.last_expert_activation = live
    receipt = rehearse_capabilities(brain, phase="middle", committed_global_waves=1,
        policy=CapabilityRehearsalPolicy(maximum_action_steps=1))
    assert receipt["detachedCorticalFeatures"]
    assert brain.decoder.last_expert_activation is live
