"""Selected/native Ponder control with inert heads; never opens a brain."""
from contextlib import AbstractContextManager
from inspect import unwrap
import json
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from omni_core.acceleration import acceleration_scope
from omni_core.best_work_chat import run_search_chat
from omni_core.best_work_tool import (BEST_WORK_TOOL_ACTION, BEST_WORK_TOOL_DESCRIPTION, BEST_WORK_TOOL_ID,
    selected_best_work_tool)
from omni_core.brain import AdaptiveBrain, ChatGenerationCancelled
from omni_core.execution_rng import capture_execution_rng
from omni_core.execution_state_codec import ExecutionStateReader, ExecutionStateWriter
from omni_core.generation_invocation import GenerationMetadataOwner, current_generation_invocation
from omni_core.model import ACTION_KINDS, OmniDecoder
from omni_core.native_action_protocol import NativeActionEmissionLedger
from omni_core.native_audio_chat import observed_input_sha256
from omni_core.offload import NeuralStateResourcePause
from omni_core.best_work_feedback import BEST_WORK_ENDED, defer_best_work_feedback, has_pending_best_work_feedback, take_pending_best_work_feedback
from omni_core.best_work_ponder_control import PonderBestWorkControl
from omni_core.tokenizer import ByteTokenizer
from tests.engine.test_native_text_conditioning_boundary import ScriptedTokenLoop


class _Lease(AbstractContextManager):
    def __init__(self, policy, purpose):
        self.policy, self.purpose = policy, purpose

    def release(self):
        self.policy.released.append(self.purpose)

    def mark_allocated(self, _bytes):
        # The fixture has no external RAM ledger or deferred RSS sampling.
        self.release()

    def __exit__(self, *_args):
        self.release()


class _PonderReplayDecoder(ScriptedTokenLoop, GenerationMetadataOwner):
    """Script only readout tensors; use the actual staged and live token loops."""
    generate = OmniDecoder.generate
    blocks = ()

    def __init__(self, prompt_length, policy, *, pending_scalar=False):
        super().__init__(lambda *_args: 2)
        self.prompt_length = prompt_length
        self.internal_action_policy = self.action_policy = policy
        self.pending_scalar = pending_scalar
        self.drafts = ("A🙂B", "A🙂D", "A🙃C") if pending_scalar else ("AB", "AD", "AC")
        self.ponder_step = 3 if pending_scalar else 1
        self.losing_effect_step = 6 if pending_scalar else 2

    def modules(self):
        return (self,)

    def train(self, _enabled):
        pass

    def _generation_signature(self, _cue):
        return "unchanged scripted readout"

    def _generation_step(self, window, memory_bias, cache):
        if self.pending_scalar:
            # Use the real continuation but no opaque synthetic cache to encode.
            return self.logits(window, memory_bias, None), None
        return super()._generation_step(window, memory_bias, cache)

    _generation_step_bounded = _generation_step

    def logits(self, window, memory_bias, _cache):
        step = window.shape[1] - self.prompt_length
        lane = getattr(current_generation_invocation(), "ultra_best_pick_branch_id", "")
        alternate = lane.startswith("best-pick:1:")
        signal = float(memory_bias[0, 0])
        self.last_generation_neural_state = torch.tensor([[
            float(step == self.ponder_step and signal == 0.), float(step == self.losing_effect_step and alternate)]])
        readout = torch.full((1, 261), -30.)
        produced = self.drafts[1 if alternate else 2 if signal < 0. else 0].encode("utf-8")
        token = produced[step] + 3 if step < len(produced) else 2
        readout[0, token] = 30.
        return readout


class BestWorkPonderControlTests(unittest.TestCase):
    def setUp(self):
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous_threads)
        self.brain = object.__new__(AdaptiveBrain)
        self.brain.config = SimpleNamespace(best_work_enabled=True, best_work_exploration_branches=2,
            liquid_dynamics=False, spiking_dynamics=True, vocab_size=16)
        self.brain.liquid_state = torch.zeros((1, 2))
        self.brain.idea_adapter = lambda value: value
        self.population = SimpleNamespace(membrane=torch.tensor([.3]), spike_count=torch.tensor([4.]))
        self.brain.router = SimpleNamespace(population=self.population, route=self.route)
        self.policy = SimpleNamespace(status=lambda: {}, reserve_ram=self.reserve, reserved=[], released=[])
        self.brain.resource_policy = self.policy
        self.brain.memory = SimpleNamespace(vector_for_text=self.feedback)
        self.brain._idea_model_vector = lambda cue: cue
        self.schemas = ({"id": "fixture.files", "actions": ["read"], "grant": "ask"},)
        self.brain.decoder = SimpleNamespace(internal_action_policy=self.internal_action, action_policy=self.internal_action,
            tool_route_head=SimpleNamespace(select_internal=self.select_tool))
        self.brain._select_structured_actions = self.select_host_action
        self.events, self.calls, self.routes, self.feedback_texts, self.host_decisions = [], [], [], [], []
        self.automatic, self.manual, self.exit_after_first_route = False, True, False
        self.converge = False
        self.ledger = NativeActionEmissionLedger("native-ponder-fixture")

    def reserve(self, count, purpose):
        self.assertGreater(count, 0)
        self.policy.reserved.append(purpose)
        return _Lease(self.policy, purpose)

    def internal_action(self, vector):
        logits = torch.full((1, len(ACTION_KINDS)), 0. if self.automatic else -20.)
        winner = "ponder" if self.converge else "talk" if self.automatic or vector[0, 0] < 0 else "tool"
        logits[0, ACTION_KINDS.index(winner)] = .5 if self.automatic else 20.
        return logits

    def route(self, driven, *, learn, **_options):
        self.assertFalse(learn, "Ponder must be inference only")
        self.routes.append(driven.clone())
        self.population.membrane.add_(1.)
        self.population.spike_count.add_(1.)
        after_entry = self.exit_after_first_route and len(self.routes) > 1
        return (torch.tensor([[-1., .25]]) if after_entry else driven), {}

    def feedback(self, text):
        self.feedback_texts.append(text)
        self.calls.append(("feedback", text))
        return torch.tensor([[-3., .25]])

    def select_tool(self, state, candidates):
        self.assertEqual(candidates[:-1], self.schemas)
        self.assertEqual(candidates[-1]["id"], BEST_WORK_TOOL_ID)
        self.assertEqual(candidates[-1]["actions"], [BEST_WORK_TOOL_ACTION])
        self.assertEqual(candidates[-1]["description"], BEST_WORK_TOOL_DESCRIPTION)
        self.calls.append(("mode-head", state.clone()))
        return {"selected": {"toolId": BEST_WORK_TOOL_ID, "action": BEST_WORK_TOOL_ACTION} if self.manual else None}

    def select_host_action(self, _logits, *, schemas, neural_state, **_options):
        self.assertEqual(schemas, self.schemas, "Best Work may never enter the host tool schema")
        self.host_decisions.append(neural_state.clone())
        self.calls.append(("host", neural_state.clone()))
        return {}, [{"kind": "tool", "toolId": "fixture.files", "action": "read", "arguments": {}}]

    def ponder(self, *, allow_best_work=True, emit=True):
        initial = torch.tensor([[1., 0.]])
        membrane, spikes, rng = self.population.membrane.clone(), self.population.spike_count.clone(), torch.random.get_rng_state().clone()
        registered = self.ledger.register({"kind": "ponder", "arguments": {}}, step=7, phase="mid-generation")
        result = self.brain._selected_native_ponder(initial, initial, registered=registered, ledger=self.ledger,
            emit=(lambda kind, data: self.events.append((kind, data))) if emit else None, schemas=self.schemas,
            input_text="fixture", assembly_ids=(), organic_state={}, step=7, phase="mid-generation", allow_best_work=allow_best_work,
            seed=719, confidence=.99, noise=0., progress_callback=lambda frame: self.events.append(("progress", frame)))
        self.assertTrue(torch.equal(self.population.membrane, membrane))
        self.assertTrue(torch.equal(self.population.spike_count, spikes))
        self.assertTrue(torch.equal(torch.random.get_rng_state(), rng))
        self.assertCountEqual(self.policy.reserved, self.policy.released)
        return result

    def best_work_terminals(self):
        return [frame for kind, frame in self.events if kind == "progress" and frame["phase"] == "best-work" and not frame["active"]]

    def test_latent_branch_reports_its_own_passes_without_minting_text_tokens(self):
        self.ponder()
        frames = [frame for kind, frame in self.events if kind == "progress" and frame["phase"] == "best-work"]
        self.assertTrue(any(frame["active"] and any(row.get("passes", 0) > 0 and row["state"] == "running"
            for row in frame["branches"]) for frame in frames), "active Ponder branch must report its native passes")
        self.assertTrue(any(row.get("passes", 0) > 0 for row in self.best_work_terminals()[0]["branches"]))
        self.assertTrue(all(frame["totalCandidateTokens"] == 0 for frame in frames))
        self.assertTrue(all("text" not in row for frame in frames for row in frame["branches"]))

    def assert_only_selected_effect(self):
        self.assertEqual(len(self.host_decisions), 1)
        effects = [frame["action"] for kind, frame in self.events if kind == "action"]
        self.assertEqual([(action["toolId"], action["action"]) for action in effects], [("fixture.files", "read")])
        self.assertEqual(effects[0]["selectionStep"], 7)
        self.assertTrue(effects[0]["parentPonderActionId"])

    def test_distinct_entry_and_exit_checkpoints_do_not_dispatch_candidate_actions(self):
        self.automatic, self.manual = True, False
        _, trace = self.ponder()
        self.assertTrue(trace["completed"])
        entry, exit_frame = self.best_work_terminals()
        self.assertNotEqual(entry["episodeId"], exit_frame["episodeId"])
        self.assertEqual((entry["completedBranches"], exit_frame["completedBranches"]), (3, 3))
        self.assertEqual((entry["totalCandidateTokens"], exit_frame["totalCandidateTokens"]), (0, 0))
        self.assertEqual([text for text in self.feedback_texts if "ended" in text], ["Best Work ended. Continue normally."] * 2)
        self.assert_only_selected_effect()

    def replay_fixture(self, *, pending_scalar=False):
        self.automatic, self.manual = True, False
        brain = self.brain
        prompt, cue = torch.tensor([[1, 259, 100, 260]]), torch.zeros((1, 2))
        brain.config.max_seq_len = 64
        brain.decoder = _PonderReplayDecoder(prompt.shape[1], self.internal_action, pending_scalar=pending_scalar)
        brain.tokenizer = ByteTokenizer()
        brain._finish_chat_continuation = lambda context, **_options: context
        schemas = ({**self.schemas[0], "actionInputSchemas": {"read": {"type": "object", "properties": {},
            "additionalProperties": False}}},)

        def choose_action(_logits, *, neural_state, supporting_action_logits, **_options):
            if len(supporting_action_logits) == 2:
                if neural_state[0, 0] > .6:
                    return {}, [{"kind": "ponder", "arguments": {}}]
                if neural_state[0, 1] > .6:
                    return {}, [{"kind": "tool", "toolId": "fixture.files", "action": "read", "arguments": {}}]
            return {}, []

        brain._select_structured_actions = choose_action
        context = {"prompt_ids": prompt, "turn_id": self.ledger.turn_id, "recalled": [], "experience": {"idea_id": "fixture"},
            "seed": 719, "generation_tokens": 8 if pending_scalar else 4, "action_state": {},
            "proposed_actions": [], "normalized_tools": schemas,
            "clean": "fixture", "ponder_steps": 0, "generation_started_at": 0., "decoder_training_before_generation": False,
            "best_work_trace": {"searchActivated": True}, "language_action_logits": cue, "internal_action_logits": cue,
            "native_ponder_trace": {"activated": False}, "ponder_activity_vector": None, "ponder_activity_passes": 0}
        state = {"canonicalLedger": self.ledger.suspension_state(), "internalMemory": cue, "actionCue": cue, "organicNoise": 0.,
            "initialSearchEntropy": .5, "ordinaryTemperature": .65, "explorationBudget": 1, "topK": 1,
            "nativePonderAction": None, "refinementPass": 2}
        return brain, context, state

    def test_winning_text_replay_opens_live_ponder_search_after_the_verified_prefix(self):
        brain, context, state = self.replay_fixture()
        prompt = context["prompt_ids"]
        with acceleration_scope(False):
            result = run_search_chat(brain, context, state, stream_callback=lambda kind, data: self.events.append((kind, data)))

        episodes = [(order, frame) for order, (kind, frame) in enumerate(self.events)
            if kind == "cognition-progress" and frame["phase"] == "best-work" and not frame["active"]]
        selected_order, selected = episodes[0]
        self.assertEqual([branch["text"] for branch in selected["branches"]], ["AB", "AD"])
        self.assertEqual(selected["selectedBranch"], 0)
        losing_proposal = result["candidates"][1]["activityActions"][-1]
        self.assertEqual(losing_proposal["toolId"], "fixture.files")
        self.assertFalse(any(kind == "action" and data["action"].get("kind") == "tool" for kind, data in self.events))
        prefix_order = next(order for order, (kind, data) in enumerate(self.events) if kind == "token" and data["delta"] == "A")
        self.assertLess(selected_order, prefix_order)
        live_entries = [(order, frame) for order, frame in episodes[1:] if any(row.get("passes", 0) > 0 for row in frame["branches"])]
        self.assertTrue(live_entries, "the selected pre-effect Ponder never started a measured Best Work episode")
        first_ponder_order = next(order for order, (kind, frame) in enumerate(self.events)
            if kind == "cognition-progress" and frame["phase"] == "ponder" and frame["active"])
        suffix_order = next(order for order, (kind, data) in enumerate(self.events) if kind == "token" and data["delta"] == "C")
        self.assertLess(prefix_order, live_entries[0][0])
        self.assertLess(live_entries[0][0], first_ponder_order)
        self.assertLess(first_ponder_order, suffix_order)
        self.assertEqual("".join(data["delta"] for kind, data in self.events if kind == "token"), "AC")
        self.assertEqual(brain.tokenizer.decode(result["generated"][0, prompt.shape[1]:].tolist()), "AC")

    def test_suspended_selected_ponder_resumes_an_unprinted_utf8_tail_once(self):
        brain, context, state = self.replay_fixture(pending_scalar=True)
        brain.config.hardware_tier = "micro"
        brain.device = torch.device("cpu")
        brain._activity_now = lambda: None
        context["input_sha256"] = observed_input_sha256({"content": context["clean"]})
        length = context["prompt_ids"].shape[1]
        pause_requested = False

        def emit(kind, data):
            nonlocal pause_requested
            if kind == "ponder-episode" and data["state"] == "finished":
                pause_requested = True
            self.events.append((kind, data))

        def public_text():
            return [data["delta"] for kind, data in self.events if kind == "token" and data["delta"]]

        with TemporaryDirectory(prefix="omni-ponder-utf8-resume-") as directory, acceleration_scope(False):
            writer = ExecutionStateWriter(directory)
            capsule = []

            def suspend(values, cursor, continuation):
                self.assertEqual(continuation["phase"], "selected-replay")
                self.assertEqual(public_text(), ["A"])
                self.assertEqual(cursor.generated[0, length:].tolist(), [68, 243, 162])
                self.assertEqual(cursor.emission_start, length + 1)
                capsule.append(writer.encode({"context": values, "cursor": cursor, "continuation": continuation,
                    "globalRng": capture_execution_rng(brain.device)}))
                return {"suspended": True}

            self.assertEqual(run_search_chat(brain, context, state, stream_callback=emit,
                suspension_check=lambda: pause_requested, suspend_callback=suspend), {"suspended": True})
            reader = ExecutionStateReader(directory, writer.files, pager=None, device=brain.device)
            try:
                restored = reader.decode(json.loads(json.dumps(capsule[0])))
                accepted = restored["continuation"]["activity"]["bestWorkEffect"]
                self.assertEqual(accepted.get("ponderConditionedAt"), 3)
                self.assertEqual(restored["context"]["candidates"][1]["activityActions"][-1]["toolId"], "fixture.files")
                pause_events = len(self.events)
                brain.decoder = _PonderReplayDecoder(length, self.internal_action, pending_scalar=True)
                restored["cursor"].bind_verified_cache(brain.decoder)
                # No learned domains or finalizer are opened; the actual resume
                # body verifies the retained winner, token frontier and cue.
                resume = unwrap(AdaptiveBrain.resume_chat)
                with patch("omni_core.basic_learning.basic_domain_for_brain", return_value=None):
                    resumed = resume(brain, restored, stream_callback=emit)
            finally:
                reader.close()
        self.assertEqual(public_text(), ["A", "🙃", "C"])
        self.assertEqual(brain.tokenizer.decode(resumed["generated"][0, length:].tolist()), "A🙃C")
        self.assertFalse(any(kind == "cognition-progress" and data["phase"] == "best-work"
            for kind, data in self.events[pause_events:]), "the already accepted Ponder search repeated")
        self.assertFalse(any(kind == "action" and data["action"].get("kind") == "tool" for kind, data in self.events))

    def test_deferred_best_work_end_conditions_a_fresh_resumed_owner_once(self):
        brain, context, state = self.replay_fixture(pending_scalar=True)
        brain.config.hardware_tier = "micro"
        brain.device = torch.device("cpu")
        context["input_sha256"] = observed_input_sha256({"content": context["clean"]})
        length = context["prompt_ids"].shape[1]
        public, encoded_notices = [], []

        def emit(kind, data):
            if kind == "token" and data["delta"]:
                public.append(data["delta"])
                if data["delta"] == "🙃":
                    # The genuine selected text-search end cue has already
                    # entered decoding. Defer a separate owed notice before save.
                    defer_best_work_feedback(brain)

        with TemporaryDirectory(prefix="omni-best-work-end-resume-") as directory, acceleration_scope(False):
            writer = ExecutionStateWriter(directory)
            capsule = []

            def suspend(values, cursor, continuation):
                self.assertEqual(continuation["phase"], "selected-replay")
                self.assertTrue(continuation["activity"]["bestWorkEndFeedbackDelivered"])
                self.assertEqual(public, ["A", "🙃"])
                capsule.append(writer.encode({"context": values, "cursor": cursor, "continuation": continuation,
                    "globalRng": capture_execution_rng(brain.device)}))
                return {"suspended": True}

            self.assertEqual(run_search_chat(brain, context, state, stream_callback=emit,
                suspension_check=lambda: len(public) >= 2, suspend_callback=suspend), {"suspended": True})
            fresh = object.__new__(AdaptiveBrain)
            fresh.config, fresh.device, fresh.resource_policy = brain.config, brain.device, brain.resource_policy
            fresh.tokenizer, fresh.idea_adapter, fresh._idea_model_vector = ByteTokenizer(), brain.idea_adapter, brain._idea_model_vector
            fresh._activity_now = lambda: None
            fresh._select_structured_actions = brain._select_structured_actions
            fresh._finish_chat_continuation = brain._finish_chat_continuation
            fresh.decoder = _PonderReplayDecoder(length, self.internal_action, pending_scalar=True)

            def encode_notice(text):
                encoded_notices.append(text)
                return torch.tensor([[0., 4.]])

            fresh.memory = SimpleNamespace(vector_for_text=encode_notice)
            scripted_logits = fresh.decoder.logits

            def logits(window, bias, cache):
                result = scripted_logits(window, bias, cache)
                if window.shape[1] - length == 5 and float(bias[0, 1]) > .5:
                    result[0, ord("T") + 3] = 40.
                return result

            fresh.decoder.logits = logits
            reader = ExecutionStateReader(directory, writer.files, pager=None, device=fresh.device)
            try:
                restored = reader.decode(json.loads(json.dumps(capsule[0])))
                restored["cursor"].bind_verified_cache(fresh.decoder)
                with patch("omni_core.basic_learning.basic_domain_for_brain", return_value=None):
                    result = unwrap(AdaptiveBrain.resume_chat)(fresh, restored, stream_callback=emit)
            finally:
                reader.close()
        self.assertEqual(public, ["A", "🙃", "T"], "the deferred notice did not condition resumed decoding")
        self.assertEqual(fresh.tokenizer.decode(result["generated"][0, length:].tolist()), "A🙃T")
        self.assertEqual(encoded_notices, [BEST_WORK_ENDED])

    def test_stop_on_resumed_pinned_winner_keeps_existing_text_and_defers_notice(self):
        brain, context, state = self.replay_fixture(pending_scalar=True)
        brain.config.hardware_tier = "micro"
        brain.device, brain._activity_now = torch.device("cpu"), lambda: None
        context["input_sha256"] = observed_input_sha256({"content": context["clean"]})
        public = []
        def emit(kind, data):
            if kind == "token" and data["delta"]: public.append(data["delta"])
        with TemporaryDirectory(prefix="omni-best-work-stop-resume-") as directory, acceleration_scope(False):
            writer = ExecutionStateWriter(directory)
            capsules = []
            def suspend(values, cursor, continuation):
                self.assertNotIn("bestWorkEndFeedbackDelivered", continuation["activity"])
                capsules.append(writer.encode({"context": values, "cursor": cursor, "continuation": continuation,
                    "globalRng": capture_execution_rng(brain.device)}))
                return {"suspended": True}
            run_search_chat(brain, context, state, stream_callback=emit,
                suspension_check=lambda: bool(public), suspend_callback=suspend)
            reader = ExecutionStateReader(directory, writer.files, pager=None, device=brain.device)
            try:
                restored = reader.decode(json.loads(json.dumps(capsules[0])))
                restored["cursor"].bind_verified_cache(brain.decoder)
                self.assertFalse(has_pending_best_work_feedback(brain))
                cues_before = list(self.feedback_texts)
                with patch("omni_core.basic_learning.basic_domain_for_brain", return_value=None), \
                        self.assertRaisesRegex(ChatGenerationCancelled, "cancelled"):
                    unwrap(AdaptiveBrain.resume_chat)(brain, restored, stream_callback=emit, cancel_check=lambda: True)
                self.assertEqual(self.feedback_texts, cues_before)
            finally:
                reader.close()
        self.assertEqual(public, ["A"])
        self.assertTrue(has_pending_best_work_feedback(brain))

    def test_exit_checkpoint_also_runs_on_pure_numerical_convergence(self):
        self.automatic, self.manual, self.converge = True, False, True
        _, trace = self.ponder()
        self.assertEqual(trace["stop_reason"], "converged")
        self.assertEqual(len(self.best_work_terminals()), 2)
        self.assertEqual(len(self.feedback_texts), 2)
        self.assertEqual(self.host_decisions, [])
        self.assertFalse(any(kind == "action" for kind, _ in self.events))

    def test_model_second_toggle_ends_manual_search_and_outer_ponder_continues(self):
        _, trace = self.ponder()
        self.assertTrue(trace["completed"])
        self.assertEqual(trace["continuationAction"], "talk")
        self.assertGreater(trace["passes"], 1)
        episode, = self.best_work_terminals()
        self.assertEqual(episode["completedBranches"], 3)
        self.assertGreaterEqual(sum(kind == "mode-head" for kind, _ in self.calls), 2)
        self.assertEqual([text for text in self.feedback_texts if "ended" in text], ["Best Work ended. Continue normally."])
        self.assert_only_selected_effect()

    def test_model_manual_selection_exits_with_ponder_without_requiring_second_toggle(self):
        self.exit_after_first_route = True
        _, trace = self.ponder()
        self.assertTrue(trace["completed"])
        episode, = self.best_work_terminals()
        self.assertEqual(episode["completedBranches"], 3)
        self.assertEqual(sum(kind == "mode-head" for kind, _ in self.calls), 1)
        self.assertEqual([text for text in self.feedback_texts if "ended" in text], ["Best Work ended. Continue normally."])
        self.assert_only_selected_effect()

    def test_disabled_feedback_continues_without_search_and_private_ponder_cannot_route(self):
        self.brain.config.best_work_enabled = False
        _, trace = self.ponder()
        self.assertTrue(trace["completed"])
        self.assertEqual(trace["continuationAction"], "talk")
        self.assertEqual(self.best_work_terminals(), [])
        self.assertEqual(self.feedback_texts, ["Best Work is disabled. Continue normally."])
        self.assert_only_selected_effect()

        other = self.ledger = NativeActionEmissionLedger("new-private-ponder")
        self.calls.clear()
        self.events.clear()
        self.ponder(allow_best_work=False, emit=False)
        self.assertEqual(self.ledger, other)
        self.assertNotIn("mode-head", [kind for kind, _ in self.calls])
        self.assertFalse(any(kind == "action" for kind, _ in self.events))
        self.assertIsNone(self.ledger.active_ponder_action_id)

    def test_manual_resource_decline_is_not_a_fabricated_completion(self):
        value = torch.tensor([[1., 0.]])
        controller = PonderBestWorkControl(self.brain, "turn", "action", self.schemas, {"seed": 719})
        with patch("omni_core.best_work_ponder_control.search_ponder_alternatives", return_value=None):
            _, stop = controller.at_pass(self.internal_action(value), value)
        self.assertFalse(stop)
        self.assertEqual(self.feedback_texts, ["Best Work could not start. Continue normally."])

    def test_interrupted_ponder_defers_end_cue_and_returns_without_more_model_work(self):
        value = torch.tensor([[1., 0.]])
        controller = PonderBestWorkControl(self.brain, "turn", "action", self.schemas, {"seed": 719})
        def interrupted(**options):
            options["progress"]({"active": False, "admittedBranches": 2, "stopReason": "steered"})
        with patch("omni_core.best_work_ponder_control.search_ponder_alternatives", side_effect=interrupted):
            updated, stop = controller.at_pass(self.internal_action(value), value)
        self.assertFalse(stop)
        self.assertIs(updated, value)
        self.assertEqual(self.feedback_texts, [])
        self.assertIsNot(take_pending_best_work_feedback(self.brain, value), value)
        self.assertEqual(self.feedback_texts, [BEST_WORK_ENDED])

    def test_refused_steer_encoding_cannot_score_an_unsteered_ponder_branch(self):
        value = torch.tensor([[1., 0.]])
        controller = PonderBestWorkControl(self.brain, "turn", "action", self.schemas, {"seed": 719})
        def evaluate(**options):
            with self.assertRaisesRegex(NeuralStateResourcePause, "direction could not be applied"):
                options["evaluate"](SimpleNamespace(seed=719), ((1, "Use the attached example"),), lambda _frame: None)
        with patch("omni_core.best_work_ponder_control.search_ponder_alternatives", side_effect=evaluate), \
                patch("omni_core.best_work_ponder_control.best_work_feedback_bias", return_value=None):
            result = controller.at_entry(value)
        self.assertIs(result, value)
        self.assertEqual(self.routes, [])

    def test_only_exact_local_toggle_route_is_accepted(self):
        state = torch.tensor([[1., 0.]])
        self.assertFalse(selected_best_work_tool(None, state, self.schemas))
        for route in (None, {"toolId": BEST_WORK_TOOL_ID, "action": "other"},
                      {"toolId": "fixture.files", "action": BEST_WORK_TOOL_ACTION}):
            head = SimpleNamespace(select_internal=lambda *_args: {"selected": route})
            self.assertFalse(selected_best_work_tool(head, state, self.schemas))
        self.assertTrue(selected_best_work_tool(self.brain.decoder.tool_route_head, state, self.schemas))

    def test_normal_generation_exposes_only_ordinary_host_schema_even_with_mode_enabled(self):
        cue = torch.tensor([[1., 0.]])
        callback = self.brain._generation_activity_callback(schemas=self.schemas, input_text="fixture",
            assembly_ids=(), organic_state={}, action_cue=cue, ledger=self.ledger, seed=719,
            emit=lambda kind, frame: self.events.append((kind, frame)), allow_best_work_ponder=True)
        self.assertFalse(callback(cue, 7, .2)["stop"])
        self.assertNotIn("mode-head", [kind for kind, _ in self.calls])
        self.assertEqual(self.best_work_terminals(), [])
        effects = [frame["action"] for kind, frame in self.events if kind == "action"]
        self.assertEqual([(action["toolId"], action["action"]) for action in effects], [("fixture.files", "read")])
        self.assertNotIn("parentPonderActionId", effects[0])


if __name__ == "__main__":
    unittest.main()
