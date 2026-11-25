"""The live inbox and token/activity loops over inert readouts, no learned model."""
from contextlib import AbstractContextManager
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from omni_core.best_work_feedback import BEST_WORK_ENDED
from omni_core.brain import AdaptiveBrain
from omni_core.chat_tool_observation import ChatToolObservationInbox
from omni_core.generation_cursor import NativeGenerationSuspended
from omni_core.model import ACTION_KINDS, OmniDecoder
from omni_core.native_action_protocol import NativeActionEmissionLedger
from omni_core.reply_execution_planner import world_callback
from omni_core.tokenizer import ByteTokenizer
from tests.engine.test_chat_tool_observation import observation
from tests.engine.test_native_text_conditioning_boundary import ScriptedTokenLoop


class Lease(AbstractContextManager):
    def release(self):
        pass

    def __exit__(self, *_args):
        self.release()


class Readout(ScriptedTokenLoop):
    def __init__(self, prompt_length, *, uncertain):
        self.prompt_length, self.uncertain = prompt_length, uncertain
        super().__init__(self.choice_for_bias)

    def logits(self, window, memory_bias, cache):
        self.step = int(window.shape[1]) - self.prompt_length
        return super().logits(window, memory_bias, cache)

    def choice_for_bias(self, _index, bias):
        if self.step == 0:
            return ord("A") + 3
        if self.step == 1:
            return ord("C" if bias[0, 0] < 0 else "B") + 3
        return 2

    def internal_action_policy(self, _hidden):
        logits = torch.zeros((1, len(ACTION_KINDS)))
        logits[0, ACTION_KINDS.index("talk")] = .1 if self.uncertain else 30.
        return logits

    action_policy = internal_action_policy


class PostToolBestWorkTests(unittest.TestCase):
    prompt = torch.tensor([[1, 259, 100, 260]], dtype=torch.long)
    bias = torch.tensor([[1., 0., 0., 0.]])

    def setUp(self):
        no_training_domain = patch("omni_core.basic_learning.basic_domain_for_brain", return_value=None)
        no_training_domain.start()
        self.addCleanup(no_training_domain.stop)

    def prepare(self, *, enabled=True, uncertain=True, authenticated=True, pause_at_end=False):
        brain = object.__new__(AdaptiveBrain)
        brain.config = SimpleNamespace(best_work_enabled=enabled, best_work_exploration_branches=1,
            liquid_dynamics=False, spiking_dynamics=True, vocab_size=261)
        brain.brain_id = "brain"
        brain.decoder = Readout(self.prompt.shape[1], uncertain=uncertain)
        brain.idea_adapter = brain._idea_model_vector = lambda value: value
        brain.liquid_state = torch.zeros_like(self.bias)
        brain.memory = SimpleNamespace(vector_for_text=lambda text: torch.tensor(
            [[0., 0., 1., 0.]] if text == BEST_WORK_ENDED else [[0., 1., 0., 0.]]))
        brain._select_structured_actions = lambda *_args, **_options: ({}, [])
        ledger = NativeActionEmissionLedger("turn")
        action = ledger.register({"kind": "tool", "toolId": "web.search", "action": "search", "arguments": {}},
            step=0, phase="pre-speech")
        inbox = ChatToolObservationInbox("brain", "turn", lambda _size: True, wait_seconds=0.)
        inbox.register(action["actionId"], action)
        self.addCleanup(inbox.close)
        receipt = observation(action_id=action["actionId"])
        state = SimpleNamespace(events=[], routes=[], output=[], suspended=False)

        def route(value, *, learn, **_options):
            self.assertFalse(learn)
            state.routes.append(value.clone())
            # Both private candidates genuinely used the delivered result cue.
            self.assertGreater(value[0, 1].item(), .5)
            return torch.tensor([[-1., 1., 0., 0.]]), {}

        brain.resource_policy = SimpleNamespace(reserve_ram=lambda *_args: Lease(), status=lambda: {})
        brain.router = SimpleNamespace(route=route,
            population=SimpleNamespace(membrane=torch.zeros(1), spike_count=torch.zeros(1)))

        def emit(kind, frame):
            state.events.append((kind, frame))
            if (pause_at_end and kind == "cognition-progress" and frame.get("phase") == "best-work" and
                    not frame.get("active") and frame.get("selectedBranch") is not None):
                state.suspended = True

        def token(ids, step, _entropy):
            state.output.extend(ids.reshape(-1).tolist())
            if step == 0:
                self.assertTrue(inbox.offer(receipt)["accepted"])

        def activity(previous=None):
            return brain._generation_activity_callback(schemas=(), input_text="", assembly_ids=(), organic_state={},
                action_cue=self.bias, ledger=ledger, seed=5, emit=emit, allow_best_work_ponder=True,
                continuation_state=previous, suspension_check=lambda: state.suspended)

        def run(active, *, cursor=None, provider=None):
            if provider is None:
                provider = world_callback(inbox) if authenticated else lambda: inbox.drain()
            return OmniDecoder.generate(brain.decoder, self.prompt,
                memory_bias=self.bias if cursor is None else cursor.memory_bias, max_new_tokens=4, top_k=1, seed=5,
                token_callback=token, activity_callback=active, suspension_check=lambda: state.suspended,
                conditioning_callback=brain._generation_observation_callback(provider), resume_cursor=cursor)

        state.brain, state.run, state.activity, state.inbox = brain, run, activity, inbox
        state.receipt, state.action = receipt, action
        return state

    def test_real_new_tool_result_can_change_only_the_unspoken_suffix(self):
        state = self.prepare()
        generated, _ = state.run(state.activity())
        self.assertEqual(ByteTokenizer().decode(generated[0, self.prompt.shape[1]:].tolist()), "AC")
        self.assertEqual(ByteTokenizer().decode(state.output), "AC")
        self.assertEqual(len(state.routes), 2)
        terminal, = [frame for kind, frame in state.events if kind == "cognition-progress" and not frame["active"]]
        self.assertEqual(terminal["phase"], "best-work")
        self.assertEqual(terminal["totalCandidateTokens"], 0)
        self.assertEqual(terminal["completedBranches"], 2)
        self.assertEqual(state.brain.decoder.last_generation_tool_observations[0]["observationId"], state.receipt["observationId"])
        self.assertFalse(any(kind != "cognition-progress" for kind, _ in state.events))

    def test_confident_disabled_or_unowned_binding_does_not_open_a_search(self):
        for options in ({"uncertain": False}, {"enabled": False}, {"authenticated": False}):
            with self.subTest(options=options):
                state = self.prepare(**options)
                state.run(state.activity())
                self.assertEqual(ByteTokenizer().decode(state.output), "AB")
                self.assertEqual(state.routes, [])
                self.assertEqual(state.events, [])

    def test_accepted_post_tool_result_is_not_reconsidered_after_exact_pause(self):
        state = self.prepare(pause_at_end=True)
        activity = state.activity()
        with self.assertRaises(NativeGenerationSuspended) as caught:
            state.run(activity)
        cursor = caught.exception.cursor
        self.addCleanup(cursor.close)
        self.assertEqual(ByteTokenizer().decode(state.output), "A")
        self.assertEqual(len(state.routes), 2)
        previous = activity.suspension_state()
        inbox = ChatToolObservationInbox.from_suspension_state(state.inbox.suspension_state(), "brain", "turn", lambda _size: True)
        self.addCleanup(inbox.close)
        state.suspended = False
        generated, _ = state.run(state.activity(previous), cursor=cursor, provider=world_callback(inbox))
        self.assertEqual(ByteTokenizer().decode(generated[0, self.prompt.shape[1]:].tolist()), "AC")
        self.assertEqual(ByteTokenizer().decode(state.output), "AC")
        self.assertEqual(len(state.routes), 2)
        self.assertEqual(len(state.brain.decoder.last_generation_tool_observations), 1)
