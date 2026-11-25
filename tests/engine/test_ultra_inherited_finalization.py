"""Actual tiny native finalization body; no full brain/decoder constructor.

The initial qualifier stops at an explicit observed-save endpoint, so it is
not a durable inherited reply/CAS proof. Native generation, accepted working
source adoption, counters, receipt construction and operational SQL are real.
"""
from __future__ import annotations

import hashlib
import importlib
import time
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import torch
import test_ultra_connected_complete as components


P = components.P
B = importlib.import_module(P + ".brain")
W = importlib.import_module(P + ".ultra_working_continuation")
K = importlib.import_module(P + ".tokenizer")
PER = importlib.import_module(P + ".persistence")
REC = importlib.import_module(P + ".recent_token_activity")
CHAT = importlib.import_module(P + ".chat_continuation")
AUX = importlib.import_module(P + ".ultra_native_auxiliary")
CONNECTIONS = importlib.import_module(P + ".ultra_connections")
PAGES = importlib.import_module(P + ".ultra_paged_connections")
CONFIG = importlib.import_module(P + ".config")
REGIONAL = importlib.import_module(P + ".ultra_native_regional")
CHECKPOINT = importlib.import_module(P + ".ultra_execution_checkpoint")


class UltraInheritedFinalizationBody(unittest.TestCase):
    def setUp(self):
        self.case = components.ConnectedCompleteCases(
            methodName="test_actual_parent_child_neural_memory_sql_host_publish_through_one_global_cas")
        self.case.setUp(); self.addCleanup(self.case.doCleanups)
        def actual_shell(**values):
            value = object.__new__(B.AdaptiveBrain)
            vars(value).update(values)
            return value
        self.case.Shell = actual_shell

    def fixture(self, *, initial_generation=True, with_chat_heads=False):
        original_source = components.native_source
        def chat_source(host, cfg):
            result = original_source(host, cfg)
            result.modalities.ultra_regional = REGIONAL.UltraRegionalHeads(cfg.idea_dim, cfg.modality_channels,
                components.single.N.ACTION_KINDS, backend=host.backend)
            return result
        with patch.object(components, "native_source", chat_source if with_chat_heads else original_source):
            brain = self.case.fresh(self.case.root / "finalization-body", "finalization-body")
        for name, value in vars(CONFIG.OmniConfig()).items():
            if not hasattr(brain.config, name): setattr(brain.config, name, value)
        brain.device, brain.tokenizer = torch.device("cpu"), K.ByteTokenizer()
        brain.config.online_learning, brain.config.online_steps = False, 0
        brain.config.learn_from_own_messages = False
        brain.config.liquid_dynamics, brain.config.spiking_dynamics = True, True
        brain.config.memory_injection = True
        brain.counters.update(inference_count=0, context_token_evictions=0)
        brain.fresh_attention_boundary, brain.growth_pause = None, None
        brain.recent_token_context, brain.recent_token_activity = [], REC.RecentTokenActivity()
        brain.current_context = {}
        brain.pending_chat_slow_learning, brain.accepted_chat_inputs = [], []
        brain.events = PER.EventLog(brain.engine_path / "events.sqlite3", brain.brain_id)
        self.addCleanup(brain.events.close)
        brain.metrics, brain.runtime_card = lambda: {}, lambda: {}
        clean, turn = "a", "actual-tiny-turn"
        cue = brain.memory.vector_for_text(clean)
        experience = brain._preview_chat_experience(clean, cue, [])
        experience["memory_settling"] = {"afterimageId": "observed-input:actual-tiny-turn", "previouslyAdmittedInput": True}
        prompt_list, history = brain._prompt_with_recent_context(clean)
        prompt = torch.tensor([prompt_list])
        record = W.prepare_working_source(brain, prompt, history, clean, turn_id=turn) if initial_generation else None
        source = W.resolve_working_source(brain, record, prompt) if record is not None else None
        if source is not None: self.addCleanup(source.close)
        brain.decoder.eval()
        # Two actual signed packed contacts supply a deterministic visible
        # byte fixture for either polarity of the real hidden value. This is
        # operator initialization, not learned language/quality evidence.
        head = brain.decoder.language_head.owner
        state = head.get_extra_state()
        original_matrix_snapshot = state["matrix"]
        replacement = head.matrix.apply_local_updates(tuple(CONNECTIONS.UltraConnectionUpdate(row, 0,
            sign=1 if row == brain.tokenizer.byte_offset + ord("A") else -1 if row == brain.tokenizer.byte_offset + ord("B") else 0,
            strength=26 if row in (brain.tokenizer.byte_offset + ord("A"), brain.tokenizer.byte_offset + ord("B")) else 1)
            for row in range(head.matrix.rows)))
        try:
            state["matrix"] = replacement.snapshot()
            head.set_extra_state(state)
        finally:
            replacement.close()
            PAGES.release_snapshot_readers(original_matrix_snapshot)
            PAGES.release_snapshot_readers(state)
        before = brain.parameter_checksum()
        journal = brain._parameter_copy()
        self.addCleanup(journal.close)
        generated, entropies = prompt, []
        if initial_generation:
            with torch.no_grad():
                generated, entropies = brain.decoder.generate(prompt, max_new_tokens=2, top_k=1, seed=17,
                    noise=0., printable_only=True, use_cache=False, _ultra_working_source=source)
        owner = W.working_owner(brain)
        if initial_generation: self.assertIsNotNone(owner.activity)
        human = {"id": "observed-human", "role": "human", "content": clean, "turn_id": turn,
            "created_at": "2026-10-29T00:00:00Z", "attention_epoch": 0}
        brain.messages.append(human)
        brain.conversation.append("message", [human])
        admitted = {"turnId": turn, "humanMessageId": human["id"], "inputSha256": hashlib.sha256(clean.encode()).hexdigest(),
            "afterimageId": experience["memory_settling"]["afterimageId"], "attentionEpoch": 0}
        values = dict(action_scores={"say": 1.}, action_state={}, admitted_human_message=human, admitted_input=admitted,
            before_checksum=before, before_parameters=journal, best_work_trace={}, candidates=[], clean=clean, cue=cue,
            decision_prediction_loss=0., decoder_training_before_generation=False, defer_slow_learning=False,
            entropies=entropies, experience=experience, expert_route=[], generated=generated,
            generation_budget={"source": "caller-limit", "stateCeilingTokens": None, "callerCeilingTokens": 2,
                "explicitConstraint": True, "stateLengthHead": None},
            generation_started_at=time.perf_counter(), generation_tokens=2, input_sha256=admitted["inputSha256"],
            internal_action_logits=torch.zeros(1, 8), language_action_logits=torch.zeros(1, 8),
            native_ponder_trace={"activated": False, "stop_reason": "not-selected"}, normalized_tools=[],
            pending_current_context={"tokenCount": len(prompt_list)}, ponder_activity_passes=0, ponder_activity_vector=None,
            ponder_factors={}, ponder_steps=0, prior_replay=None, private_generation_steered=False, prompt_ids=prompt,
            prompt_token_hash=brain._token_sequence_hash(prompt_list), proposed_actions=[], recall_audit={}, recalled=[],
            recalled_vector=cue, recent_prompt_tokens=[], response_boundary_checksum=before, seed=17, selected_branch=0,
            single_pass_generation=True, temporary_input_audit=None, tool_model=None, transactional_generation=True,
            turn_id=turn, working_memory_used=0, working_model=None, ultra_working_source=record)
        return brain, CHAT.final_context(values), generated, owner

    def test_actual_native_generated_bytes_finalize_into_same_accepted_owner_and_exact_turn_receipt(self):
        brain, context, generated, owner = self.fixture()
        observed_saves = []
        # This records the real method's boundary, not an authoritative CAS.
        brain.save = lambda: observed_saves.append((brain.parameter_checksum(), len(brain.completed_chat_turns)))
        with patch.object(torch, "set_rng_state", side_effect=AssertionError("process RNG restore forbidden")):
            result = B.AdaptiveBrain._finish_chat_continuation(brain, context)
        self.assertTrue(result["turnCommitted"])
        self.assertFalse(result["noReply"])
        self.assertEqual(brain.counters["inference_count"], 1)
        self.assertEqual(len(observed_saves), 1)
        self.assertIs(W.working_owner(brain), owner)
        self.assertEqual(len(brain.completed_chat_turns), 1)
        self.assertEqual(result["turnReceipt"]["inputSha256"], context["input_sha256"])
        self.assertEqual(result["message"]["content"], brain.tokenizer.decode(generated[0, context["prompt_ids"].shape[1]:].tolist()).strip())
        self.assertEqual(tuple(token for _span, pairs in owner.recent_spans for token, _identity in pairs), tuple(brain.recent_token_context))
        self.assertFalse(result["trace"]["slow_mutation_applied"])

    def test_actual_chat_pause_resumes_real_cursor_and_finalizes_without_readmitting_input_or_global_rng(self):
        brain, initial, _generated, owner = self.fixture(initial_generation=False, with_chat_heads=True)
        brain.config.best_work_enabled = False
        brain.working_memory, brain.workspace_items = [], []
        brain.modality_training, brain.installed_modality_packs = {}, {}
        brain.accepted_chat_inputs = [dict(initial["admitted_input"], committed=True)]
        saved, paused, emitted = [], [], []
        brain.save = lambda: saved.append((brain.parameter_checksum(), len(brain.completed_chat_turns)))
        def stream(kind, value):
            if kind == "token": emitted.append(value["delta"])
        def suspend(context, cursor, continuation):
            paused.append((int(cursor.generated.shape[1] - cursor.input_length), len(emitted)))
            self.assertEqual(context["admitted_human_message"]["id"], "observed-human")
            # This is a genuine same-owner live resume boundary, not a saved
            # capsule or invented checkpoint permission.
            return B.AdaptiveBrain.resume_chat(brain, {"context": context, "cursor": cursor,
                "continuation": continuation, "privateRngOwner": CHECKPOINT.private_rng_marker(brain.brain_id)},
                stream_callback=stream, cancel_check=lambda: False)
        with patch.object(torch, "set_rng_state", side_effect=AssertionError("process RNG restore forbidden")):
            result = B.AdaptiveBrain.chat(brain, "a", max_new_tokens=2, seed=17, tool_schemas=[],
                turn_id=initial["turn_id"], defer_slow_learning=False, cancel_check=lambda: False,
                stream_callback=stream, suspension_check=lambda: bool(emitted), suspend_callback=suspend)
        self.assertEqual(len(paused), 1)
        self.assertTrue(result["turnCommitted"])
        self.assertFalse(result["noReply"])
        self.assertEqual(brain.counters["inference_count"], 1)
        self.assertEqual(len(saved), 1)
        self.assertIs(W.working_owner(brain), owner)
        self.assertEqual(len(brain.messages), 2)
        self.assertEqual(brain.messages[0]["id"], "observed-human")
        self.assertEqual(len(brain.completed_chat_turns), 1)

    def test_derived_hidden_rule_is_exact_typed_geometry_not_a_blanket_tensor_exception(self):
        decoder = object.__new__(components.single.N.OmniDecoder)
        torch.nn.Module.__init__(decoder)
        decoder.config = SimpleNamespace(d_model=2)
        valid = torch.zeros(1, 2)
        self.assertTrue(AUX.derived_metadata(decoder, "last_generation_neural_state", valid))
        self.assertFalse(AUX.derived_metadata(decoder, "hidden_float_master", valid))
        self.assertFalse(AUX.derived_metadata(decoder, "last_generation_ultra_activity", valid))
        for value in (torch.zeros(1, 3), torch.zeros(2), torch.zeros(1, 2, dtype=torch.int64),
                torch.nn.Parameter(torch.zeros(1, 2)), torch.ones(1, 2, requires_grad=True) * 2):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "exact detached derived"):
                    AUX.derived_metadata(decoder, "last_generation_neural_state", value)


if __name__ == "__main__": unittest.main()
