"""Actual imported emission callback with tiny native heads and inert choices."""
from __future__ import annotations

from contextlib import nullcontext
import importlib
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import test_ultra_action_outcome as F


class NativeEmissionCases(unittest.TestCase):
    setUp = F.NativeOutcomeCases.setUp
    cleanup = F.NativeOutcomeCases.cleanup
    host = F.NativeOutcomeCases.host
    source = F.NativeOutcomeCases.source
    brain = F.NativeOutcomeCases.brain

    def configured(self):
        brain = self.brain()
        brain.config.working_memory_slots = 8
        logits = F.torch.zeros((1, len(F.N.ACTION_KINDS)))
        logits[0, F.N.ACTION_KINDS.index("tool")] = 9.
        # Neural choices are diagnostic inputs here. The REAL selection,
        # registered packed prediction, ledger and outward callback execute.
        brain.decoder.action_policy = lambda _hidden: logits
        brain.decoder.internal_action_policy = lambda _state: logits
        brain.decoder.tool_route_head = SimpleNamespace(select_internal=lambda _state, _schemas: {
            "kind": "inert-fixture-route-winner", "selected": {"toolId": "fixture.digital", "action": "move"}})
        schema = {"id": "fixture.digital", "actions": ["move"], "grant": "ask", "inputSchema": {
            "type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"], "additionalProperties": False}}
        return brain, schema

    def test_private_proposal_has_no_durable_ticket_and_selected_callback_commits_source_before_emit(self):
        brain, schema = self.configured()
        hidden = F.torch.tensor([[.2, -.4, .7, .1]])
        private = F.PROTOCOL.NativeActionEmissionLedger("private-candidate")
        callback = brain._generation_activity_callback(schemas=(schema,), input_text='{"x":1}',
            assembly_ids=(), organic_state={}, action_cue=hidden, ledger=private, seed=7)
        callback(hidden, 0, .2)
        self.assertEqual(len(private.actions), 1)
        proposal = next(iter(private.actions.values()))
        self.assertNotIn(F.A._PENDING, proposal)
        self.assertIsNone(brain.conversation.entry_reference("trace", "ultra-action-prediction:" + proposal["actionId"]))
        selected = F.PROTOCOL.NativeActionEmissionLedger("selected-candidate")
        emitted = []
        def emit(kind, payload):
            if kind != "action": return
            action = payload["action"]
            reference = brain.conversation.entry_reference("trace", "ultra-action-prediction:" + action["actionId"])
            self.assertIsNotNone(reference)
            self.assertEqual(reference["sourceRef"], action["ultraPrediction"]["sourceRef"])
            self.assertFalse(action["ultraPrediction"]["verified"])
            self.assertNotIn(F.A._PENDING, action)
            emitted.append(action)
        callback = brain._generation_activity_callback(schemas=(schema,), input_text='{"x":1}',
            assembly_ids=(), organic_state={}, action_cue=hidden, ledger=selected, seed=7, emit=emit)
        callback(hidden, 0, .2)
        self.assertEqual(len(emitted), 1)
        self.assertEqual(emitted[0]["arguments"]["x"], 1)
        self.assertIsNone(brain.conversation.entry_reference("trace", "ultra-action-prediction:" + proposal["actionId"]))

    def test_actual_selected_best_pick_initial_emission_persists_before_host_callback(self):
        # Private-search/token execution is inert; the real imported selected
        # coordinator, selection, emission ledger and packed prediction execute.
        brain, schema = self.configured()
        hidden = F.torch.tensor([[.2, -.4, .7, .1]])
        logits = brain.decoder.action_policy(hidden)
        _scores, initial = brain._select_structured_actions(logits, schemas=(schema,), input_text='{"x":1}',
            assembly_ids=(), organic_state={}, supporting_action_logits=(logits,), neural_state=hidden)
        self.assertNotIn(F.A._PENDING, initial[0])
        turn = "selected-initial-best-pick"
        private = F.PROTOCOL.NativeActionEmissionLedger(turn)
        private.register(initial[0], step=-1, phase="pre-speech")
        prompt, generated = F.torch.tensor([[1]]), F.torch.tensor([[1, 2]])
        candidate = {"tensor": generated, "entropies": [.2], "seed": 7, "temperature": .65,
            "uncalibratedSupport": .5, "activityActions": list(private.actions.values()),
            "initialActions": initial, "activityOrganic": {}, "initialMemoryBias": hidden,
            "nativeStopReason": "inert-fixture-token-frontier"}
        context = {"prompt_ids": prompt, "turn_id": turn, "recalled": [], "experience": {"idea_id": "fixture"},
            "seed": 7, "generation_tokens": 1, "action_state": {}, "proposed_actions": initial,
            "normalized_tools": (schema,), "clean": '{"x":1}', "ponder_steps": 0,
            "generation_started_at": time.perf_counter(), "decoder_training_before_generation": False,
            "best_work_trace": {}, "language_action_logits": logits, "internal_action_logits": logits,
            "native_ponder_trace": {"activated": False}, "ponder_activity_vector": None, "ponder_activity_passes": 0}
        canonical = F.PROTOCOL.NativeActionEmissionLedger(turn)
        state = {"canonicalLedger": canonical.suspension_state(), "internalMemory": hidden, "actionCue": hidden,
            "organicNoise": 0., "initialSearchEntropy": .5, "ordinaryTemperature": .65,
            "explorationBudget": 1, "topK": 4, "nativePonderAction": None}
        brain.decoder.generate = lambda *_args, **_kwargs: (generated, [.2])
        brain._finish_chat_continuation = lambda value, **_kwargs: value
        coordinator = importlib.import_module(F.PACKAGE + ".best_work_chat")
        emitted = []
        def emit(kind, payload):
            if kind != "action": return
            action = payload["action"]
            self.assertIsNotNone(brain.conversation.entry_reference("trace", "ultra-action-prediction:" + action["actionId"]))
            self.assertIn("ultraPrediction", action)
            self.assertNotIn(F.A._PENDING, action)
            emitted.append(action)
        with patch.object(coordinator, "run_best_work", return_value={"interrupted": None, "candidates": [candidate], "selected": 0}), \
                patch.object(coordinator, "BestWorkWaveExecutor", return_value=SimpleNamespace(close=lambda: None)), \
                patch.object(coordinator, "reply_stage", side_effect=lambda *_args: nullcontext()):
            result = coordinator.run_search_chat(brain, context, state, stream_callback=emit)
        self.assertEqual(len(emitted), 1)
        self.assertEqual(result["proposed_actions"][0]["ultraPrediction"], emitted[0]["ultraPrediction"])

    def test_selected_ponder_child_uses_exact_refined_dispatch_state_while_private_child_keeps_no_payload(self):
        brain, schema = self.configured()
        refined = F.torch.tensor([[.7, -.1, .2, -.6]])
        logits = brain.decoder.action_policy(refined)
        def compute(_combined, internal, *, transition_callback, completion_callback, **_options):
            transition_callback(logits, refined)
            trace = {"activated": True, "activated_by": "learned-action-head", "completed": True,
                "passes": 1, "final_delta": .1, "elapsed_ms": .1, "stop_reason": "learned-action-transition",
                "private": True, "visibleMagicTags": False}
            completion_callback(trace)
            return internal, trace
        brain._native_pre_speech_ponder = compute
        def run(turn, emit):
            ledger = F.PROTOCOL.NativeActionEmissionLedger(turn)
            parent = ledger.register({"kind": "ponder", "arguments": {}}, step=0, phase="pre-speech")
            brain._selected_native_ponder(refined, refined, registered=parent, ledger=ledger, emit=emit,
                schemas=(schema,), input_text='{"x":1}', assembly_ids=(), organic_state={}, step=0, phase="pre-speech")
            return [action for action in ledger.actions.values() if action["kind"] == "tool"]
        private = run("private-ponder", None)
        self.assertEqual(len(private), 1)
        self.assertNotIn(F.A._PENDING, private[0])
        self.assertIsNone(brain.conversation.entry_reference("trace", "ultra-action-prediction:" + private[0]["actionId"]))
        emitted = []
        def emit(kind, payload):
            if kind != "action": return
            action = payload["action"]
            record = brain.conversation.payload_by_id("trace", "ultra-action-prediction:" + action["actionId"])
            self.assertEqual(record["prediction"]["beforeState"], refined.reshape(-1).tolist())
            self.assertEqual(record["prediction"]["predictionBoundary"], "selected-dispatch-before-host-execution")
            self.assertIn("ultraPrediction", action)
            emitted.append(action)
        self.assertEqual(len(run("selected-ponder", emit)), 1)
        self.assertEqual(len(emitted), 1)


if __name__ == "__main__": unittest.main()
