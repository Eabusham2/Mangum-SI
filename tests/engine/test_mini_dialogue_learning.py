import math

import pytest
import torch

from omni_core.brain import ChatGenerationCancelled, LOCAL_TYPED_TARGET_WINDOW_POLICY
from omni_core.mini_dialogue_learning import optimize_dialogue_pair
from omni_core.offload import NeuralStateResourcePause
from tests.engine.test_mini_curriculum_heads import mini_app


def _exact(tokens):
    return dict(exact_response_windows=True, exact_training_sequence_tokens=tokens,
                exact_target_window_policy=LOCAL_TYPED_TARGET_WINDOW_POLICY)


def _seals(brain):
    return {owner._name: owner._publication for owner in brain._mini_native_host.owners()}


def _observe_windows(brain, rows, derivatives=None):
    def record(_module, args, kwargs, output):
        logits = output["logits"]
        rows.append((args[0][0].tolist(), kwargs["labels"][0].tolist(), logits.detach()))
        if derivatives is not None:
            logits.register_hook(lambda value: derivatives.append(value.detach()))

    return brain.decoder.register_forward_hook(record, with_kwargs=True)


def test_ordinary_dialogue_keeps_only_the_admitted_response_suffix_and_eos_as_targets(mini_app):
    brain = mini_app
    brain._runtime_training_max_seq_len = 8
    cue = brain.memory.vector_for_text("prefix H")
    before = _seals(brain)
    counter = brain.counters["training_steps"]
    rows = []
    with _observe_windows(brain, rows):
        result = optimize_dialogue_pair(brain, "prefix H", "losté!", cue)

    assert math.isfinite(result["loss"])
    assert len(rows) == 1
    ids, labels, _ = rows[0]
    assert ids == [1, 259, 75, 260, 198, 172, 36, 2]  # BOS HUMAN H BRAIN <é> ! EOS
    assert labels == [0, 0, 0, 0, 198, 172, 36, 2]
    after = _seals(brain)
    assert after["decoder.language_head"].revision == before["decoder.language_head"].revision + 1
    assert after["decoder.language_head"].digests != before["decoder.language_head"].digests
    embedding = brain.decoder.embedding.owner._name
    assert after[embedding].revision == before[embedding].revision + 1
    assert after["memory_bridge"].revision == before["memory_bridge"].revision + 1
    assert all(after[name] == value for name, value in before.items()
               if not name.startswith(("decoder.", "idea_adapter.")) and name != "memory_bridge")
    assert all(after[name] == value for name, value in before.items()
               if name.startswith("decoder.action_policy."))
    assert brain.counters["training_steps"] == counter + 1
    assert not tuple(brain.decoder.parameters())


def test_exact_reply_accumulates_byte_weighted_derivatives_then_clips_and_publishes_once_per_pass(mini_app, monkeypatch):
    brain = mini_app
    brain._runtime_training_max_seq_len = 8  # The frozen schedule allows a nine-token row.
    cue = brain.memory.vector_for_text("human")
    before, counter = _seals(brain), brain.counters["training_steps"]
    rows, derivatives, clips = [], [], []
    actual_clip = torch.nn.utils.clip_grad_norm_

    def observe_clip(parameters, max_norm, **kwargs):
        norm = actual_clip(parameters, max_norm, **kwargs)
        clips.append((float(norm), max_norm))
        return norm

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", observe_clip)
    with _observe_windows(brain, rows, derivatives):
        result = optimize_dialogue_pair(brain, "human", "éA!", cue, steps=2, **_exact(9))

    first_ids = [1, 259, 100, 113, 260, 198, 172]
    last_ids = [1, 259, 100, 113, 260, 172, 68, 36, 2]
    first_labels, last_labels = [0] * 5 + [198, 172], [0] * 6 + [68, 36, 2]
    assert [(ids, labels) for ids, labels, _ in rows] == [
        (first_ids, first_labels), (last_ids, last_labels),
        (first_ids, first_labels), (last_ids, last_labels),
    ]
    assert len(derivatives) == 4
    summed_loss = 0.0
    for (_, labels, logits), gradient in zip(rows, derivatives, strict=True):
        expected = torch.zeros_like(logits)
        for predicts_at, token in enumerate(labels[1:]):
            if token:
                logit = logits[0, predicts_at]
                expected[0, predicts_at] = logit.softmax(dim=-1)
                expected[0, predicts_at, token] -= 1.0
                summed_loss -= float(logit.log_softmax(dim=-1)[token])
        torch.testing.assert_close(gradient, expected / 5, rtol=1e-5, atol=1e-7)
    assert result == {
        "loss": pytest.approx(summed_loss / 10, abs=1e-6),
        "language_loss": pytest.approx(summed_loss / 10, abs=1e-6),
        "target_tokens": 5, "target_windows": 2, "optimizer_steps": 2,
        "target_window_policy": LOCAL_TYPED_TARGET_WINDOW_POLICY,
        "logical_token_weighted_objective": True, "_stability_parameter_names": (),
    }
    assert len(clips) == 2 and all(norm > 0 and limit == brain.config.grad_clip for norm, limit in clips)
    assert _seals(brain)["decoder.language_head"].revision == before["decoder.language_head"].revision + 2
    assert brain.counters["training_steps"] == counter + 2


def test_cancelling_an_exact_reply_discards_the_unfinished_pass(mini_app):
    brain = mini_app
    cue = brain.memory.vector_for_text("human")
    before, counters = _seals(brain), dict(brain.counters)
    rows = []
    brain._learning_cancel_check = lambda: bool(rows)
    with _observe_windows(brain, rows):
        with pytest.raises(ChatGenerationCancelled):
            optimize_dialogue_pair(brain, "human", "éA!", cue, **_exact(9))

    assert len(rows) == 1
    assert _seals(brain) == before and brain.counters == counters


def test_frozen_exact_reply_pauses_when_a_later_window_no_longer_fits(mini_app):
    brain = mini_app
    cue = brain.memory.vector_for_text("human")
    before, counters = _seals(brain), dict(brain.counters)
    brain.working_attention_pager.device_tile_budget_bytes = brain.decoder._forward_window_bytes(1, 8)
    rows = []
    with _observe_windows(brain, rows):
        with pytest.raises(NeuralStateResourcePause):
            optimize_dialogue_pair(brain, "human", "éA!", cue, **_exact(9))

    assert len(rows) == 1
    assert _seals(brain) == before and brain.counters == counters


def test_exact_reply_refuses_an_unfrozen_policy_or_empty_target_without_publishing(mini_app):
    brain = mini_app
    cue = brain.memory.vector_for_text("human")
    before, counters = _seals(brain), dict(brain.counters)
    for policy in ({**_exact(9), "exact_target_window_policy": "other"}, _exact(None)):
        with pytest.raises(ValueError, match="schedule-frozen"):
            optimize_dialogue_pair(brain, "human", "answer", cue, **policy)
    with pytest.raises(ValueError, match="non-empty"):
        optimize_dialogue_pair(brain, "human", "", cue, **_exact(9))
    assert _seals(brain) == before and brain.counters == counters
