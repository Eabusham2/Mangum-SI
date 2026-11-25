"""Real callback/decoder control over inert tensors; no brain is constructed or loaded."""
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from omni_core.best_work_boundary import SelectedEffectBoundary
from omni_core.best_work_feedback import (BEST_WORK_ENDED, BestWorkEndFeedback, defer_best_work_feedback,
    take_pending_best_work_feedback)
from omni_core.brain import AdaptiveBrain
from omni_core.model import OmniDecoder
from omni_core.native_action_protocol import NativeActionEmissionLedger
from omni_core.offload import NeuralStateResourcePause
from omni_core import ultra_action_outcome as ultra_outcome
from tests.engine.test_native_text_conditioning_boundary import ScriptedTokenLoop


class BestWorkEndFeedbackTests(unittest.TestCase):
    def setUp(self):
        self.brain = object.__new__(AdaptiveBrain)
        self.brain.config = SimpleNamespace(vocab_size=261)
        self.brain.resource_policy = SimpleNamespace(reserve_ram=lambda *_: nullcontext())
        self.bias = torch.tensor([[1., 0., 0., 0.]])
        self.cue = torch.tensor([[0., 1., 0., 0.]])
        self.events = []
        self.brain.memory = SimpleNamespace(vector_for_text=self.encode)
        self.brain._idea_model_vector = lambda value: value
        self.brain.idea_adapter = lambda value: value
        self.brain.decoder = SimpleNamespace(internal_action_policy=self.read)
        self.ledger = NativeActionEmissionLedger("best-work-feedback-fixture")

    def encode(self, message):
        self.assertFalse(torch.is_grad_enabled())
        self.events.append(message)
        return self.cue

    def read(self, value):
        self.assertFalse(torch.is_grad_enabled())
        self.events.append(value.clone())

    def activity(self, *, boundary=None, previous=None):
        return self.brain._generation_activity_callback(schemas=(), input_text="fixture", assembly_ids=(),
            organic_state={}, action_cue=self.bias, ledger=self.ledger, seed=7,
            selected_effect_boundary=boundary, continuation_state=previous)

    def test_terminal_text_receives_one_internal_read_without_an_action(self):
        activity = self.activity(boundary=SelectedEffectBoundary(None))
        self.assertIsNone(activity.apply_best_work_feedback(self.bias))
        self.assertEqual(self.events, [])
        self.assertTrue(activity.finish_best_work_feedback(self.bias))
        self.assertEqual(self.events[0], BEST_WORK_ENDED)
        self.assertEqual(len(self.events), 2)
        self.assertTrue(torch.allclose(self.events[1], torch.nn.functional.normalize(self.bias + self.cue, dim=-1)))
        self.assertTrue(activity.finish_best_work_feedback(self.bias))
        self.assertEqual(len(self.events), 2)
        self.assertFalse(self.ledger.actions)

    def test_pinned_text_does_not_deliver_deferred_notice_on_stop_or_consume_it_in_replay(self):
        activity = self.activity(boundary=SelectedEffectBoundary(None))
        defer_best_work_feedback(self.brain)
        self.assertIsNone(activity.apply_best_work_feedback(self.bias))
        self.assertFalse(activity.finish_best_work_feedback(self.bias, interrupted=True))
        self.assertEqual(self.events, [])
        self.assertTrue(activity.finish_best_work_feedback(self.bias))
        self.assertIs(take_pending_best_work_feedback(self.brain, self.bias), self.bias)
        self.assertEqual(len(self.events), 2)
        self.assertEqual(self.events[0], BEST_WORK_ENDED)
        self.assertFalse(self.ledger.actions)

    def test_only_authenticated_handoff_conditions_new_samples_and_survives_checkpoint(self):
        registered = self.ledger.register({"kind": "tool", "toolId": "fixture.files", "action": "read", "arguments": {}},
            step=0, phase="pre-speech")
        boundary = SelectedEffectBoundary(registered)
        activity = self.activity(boundary=boundary)
        self.assertIsNone(activity.apply_best_work_feedback(self.bias))
        boundary.check(registered)
        self.assertTrue(torch.allclose(activity.apply_best_work_feedback(self.bias),
            torch.nn.functional.normalize(self.bias + self.cue, dim=-1)))
        self.assertEqual(self.events, [BEST_WORK_ENDED])
        saved = activity.suspension_state()
        self.assertTrue(saved["bestWorkEndFeedbackDelivered"])
        restored = self.activity(previous=saved)
        self.assertIsNone(restored.apply_best_work_feedback(self.bias))
        self.assertTrue(restored.finish_best_work_feedback(self.bias))
        self.assertEqual(self.events, [BEST_WORK_ENDED])

    def test_ponder_wait_restoration_requires_the_exact_inline_result_marker(self):
        action = self.ledger.register({"kind": "agent", "toolId": "agent.fork", "action": "start",
            "arguments": {"backend": "helper"}}, step=0, phase="pre-speech")
        previous = {"cue": self.bias, "ponderBestWorkWait": action["actionId"]}
        with self.assertRaisesRegex(ValueError, "no real selected action"):
            self.activity(previous=previous)
        action["bestWorkInlineResult"] = True
        activity = self.activity(previous=previous)
        self.assertEqual(activity.peek_best_work_wait(), action["actionId"])
        self.assertEqual(activity.suspension_state()["ponderBestWorkWait"], action["actionId"])
        self.assertEqual(activity.take_best_work_wait(), action["actionId"])
        self.assertIsNone(activity.peek_best_work_wait())
        self.assertNotIn("ponderBestWorkWait", activity.suspension_state())
        action["arguments"]["backend"] = "native"
        with self.assertRaisesRegex(ValueError, "no real selected action"):
            self.activity(previous=previous)

    def test_interruption_defers_and_resource_refusal_preserves_notice_for_live_frontier(self):
        def refuse_encoder(*_args):
            raise NeuralStateResourcePause("fixture", {})
        feedback = BestWorkEndFeedback(self.brain)
        self.assertFalse(feedback.finish(self.bias, interrupted=True))
        self.assertEqual(self.events, [])
        admitted = self.brain.resource_policy.reserve_ram
        self.brain.resource_policy.reserve_ram = refuse_encoder
        self.assertIs(take_pending_best_work_feedback(self.brain, self.bias), self.bias)
        self.brain.resource_policy.reserve_ram = admitted
        self.assertIsNot(take_pending_best_work_feedback(self.brain, self.bias), self.bias)
        self.assertIs(take_pending_best_work_feedback(self.brain, self.bias), self.bias)
        self.assertEqual(self.events, [BEST_WORK_ENDED])

    def test_finished_tool_returns_before_end_notice_conditions_the_scripted_decoder(self):
        action = self.ledger.register({"kind": "tool", "toolId": "fixture.files", "action": "read", "arguments": {}},
            step=0, phase="pre-speech")
        selected = SelectedEffectBoundary(action)
        feedback = BestWorkEndFeedback(self.brain)
        emitted = []
        def activity(_hidden, _step, _entropy):
            if not selected.crossed:
                selected.check(action)
                self.events.append("execute")
            return {}
        activity.peek_best_work_wait = lambda: selected.awaiting
        activity.take_best_work_wait = selected.take_wait
        activity.has_best_work_wait = lambda: selected.awaiting is not None
        activity.apply_best_work_feedback = lambda bias: feedback.apply(bias) if selected.crossed else None
        def pending(*_args):
            return {}
        def result(action_id, *_args, **_kwargs):
            self.assertEqual(action_id, action["actionId"])
            self.events.append("observation")
            return {"memoryBias": torch.ones(1, 4), "observationBindings": [{"observationId": "fixture"}]}
        pending.wait_for_best_work_action = result
        def choose(index, bias):
            if index == 0:
                self.assertTrue(torch.equal(bias, self.bias))
                return ord("A") + 3  # never published before tool evidence
            self.assertTrue(torch.allclose(bias, torch.nn.functional.normalize(torch.ones(1, 4) + self.cue, dim=-1)))
            return ord("B") + 3 if index == 1 else 2
        decoder = ScriptedTokenLoop(choose)
        prompt = torch.tensor([[1, 259, 100, 260]])
        generated, _ = OmniDecoder.generate(decoder, prompt, memory_bias=self.bias, max_new_tokens=3, top_k=1,
            activity_callback=activity, conditioning_callback=pending,
            token_callback=lambda token, *_: emitted.extend(token.reshape(-1).tolist()))
        self.assertEqual(generated[0, prompt.shape[1]:].tolist(), [ord("B") + 3, 2])
        self.assertEqual(emitted, [ord("B") + 3, 2])
        self.assertEqual(self.events, ["execute", "observation", BEST_WORK_ENDED])

    def test_ultra_selected_effect_returns_after_its_activity_owner_closes_once(self):
        self.brain.config.hardware_tier = "ultra-workstation"
        action = {"kind": "tool", "toolId": "fixture.files", "action": "read"}
        events = []
        class OutputCustody:
            def close(self):
                events.append("close")
        @contextmanager
        def activity(*_args):
            scope = OutputCustody()
            try:
                yield scope
            finally:
                scope.close()
        heads = SimpleNamespace(_activity=activity, idea_dim=4, heads={"transition": SimpleNamespace(
            owner=SimpleNamespace(_autograd_trigger=self.bias))})
        def prepare(_brain, proposed, _value):
            proposed[ultra_outcome._PENDING] = {}
        def persist(_brain, selected, *, turn_id):
            self.assertEqual(turn_id, self.ledger.turn_id)
            self.assertEqual(selected[ultra_outcome._PENDING]["predictionBoundary"], "selected-dispatch-before-host-execution")
            selected["ultraPrediction"] = {"verified": False}
            events.append("persist")
        with patch.object(ultra_outcome, "_heads", return_value=heads), \
                patch.object(ultra_outcome, "_prepare_prediction", side_effect=prepare), \
                patch.object(ultra_outcome, "_persist_prediction", side_effect=persist):
            ultra_outcome.publish_prediction(self.brain, action, self.bias, turn_id=self.ledger.turn_id)
        self.assertEqual(events, ["persist", "close"])
        self.assertIn("ultraPrediction", action)
        self.assertNotIn(ultra_outcome._PENDING, action)


if __name__ == "__main__":
    unittest.main()
