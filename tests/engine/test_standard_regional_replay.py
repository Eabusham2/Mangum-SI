"""Actual source-window/native16 replay joins; no full brain/model creation."""
import copy
import hashlib
import importlib
import inspect
from types import MethodType, SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from tests.engine import test_standard_regional_learning as fixture

F = fixture.StandardRegionalLearningCases
P, L, O = fixture.P, fixture.L, fixture.O
R = importlib.import_module(P + ".standard_regional_replay")
V = importlib.import_module(P + ".online_replay")
C = importlib.import_module(P + ".conversation_ledger")


class StandardReplayCases(unittest.TestCase):
    retire, snapshot, assert_snapshot = F.retire, F.snapshot, F.assert_snapshot
    application_shell, dialogue_application_shell = F.application_shell, F.dialogue_application_shell
    def setUp(self):
        F.setUp(self)
        self.brain_type = self.dialogue_application_shell()
        self.brain._runtime_training_max_seq_len = 3
        self.brain.pending_chat_slow_learning, self.brain.completed_chat_slow_learning = [], []
        self.brain.conversation = C.NeuralConversationLedger(self.directory / "conversation.sqlite3", self.brain.brain_id)
        self.scope.callback(self.brain.conversation.connection.close)

    def source(self, text="abc", strength=.25):
        message = dict(id="human-1", turn_id="turn-1", role="human", content=text,
            created_at="2026-10-29T00:00:00+00:00", attention_epoch=1)
        self.brain.conversation.append("message", (message,))
        digest = hashlib.sha256(text.encode()).hexdigest()
        identifier = hashlib.sha256(("%s\0turn-1\0%s\0chat-slow-learning-v1" % (self.brain.brain_id, digest)).encode()).hexdigest()
        record = dict(format="omni-chat-slow-learning-job", formatVersion=1, jobId=identifier, turnId="turn-1",
            inputSha256=digest, humanMessageId="human-1", evidenceRole="human", replayCursor=V.initial_replay_cursor(),
            completedReplayPasses=0, onlineSteps=1, replayStrength=strength, priority=.8, novelty=0.,
            queuedAt=message["created_at"])
        self.brain.pending_chat_slow_learning = [record]
        values, _next, _complete = V.replay_window(text, record["replayCursor"], 3, self.brain.tokenizer)
        return record, message, torch.tensor([values]), torch.tensor([.2, -.1])

    def test_original_queued_source_scales_actual_packed_only_step_without_changing_its_cursor(self):
        record, message, ids, cue = self.source()
        cursor = copy.deepcopy(record["replayCursor"])
        expected, applied = {}, []
        original_step, original_apply = self.brain._optimizer.step, fixture.N._apply_packed_gradient_rows
        def before_commit():
            original_step()
            wave = self.runtime._learning_wave
            for name, start, width, rows, gradient in wave.controller.database.execute(
                    "SELECT owner,row_start,width,rows,gradient FROM derivatives"):
                expected[(id(wave.owners[name]), start)] = torch.frombuffer(bytearray(gradient), dtype=torch.float32).reshape(rows, width)
        def canonical(*arguments, **options):
            if fixture.H.current_packed_derivative_sink() is None:
                key = (id(fixture.H.current_packed_row_owner()), arguments[2])
                if key in expected:
                    self.assertTrue(torch.equal(arguments[3], expected[key] * .25))
                    applied.append(key)
            return original_apply(*arguments, **options)
        self.brain._optimizer.step = before_commit
        with patch.object(fixture.N, "_apply_packed_gradient_rows", side_effect=canonical):
            with R.standard_replay_scope(self.brain, record, message, ids, cue, .25) as source:
                result = self.brain_type._optimize_experience(self.brain, message["content"], cue, steps=1,
                    window_source=lambda: iter((ids,)), commit_stability=False)
        self.assertEqual(self.optimizer_boundaries[0][0], .25)
        self.assertIn("decoder.standard_regional.dynamics.r0", self.optimizer_boundaries[0][2])
        self.assertEqual(self.brain.counters["training_steps"], 1)
        self.assertEqual(record["replayCursor"], cursor)
        self.assertEqual(self.brain.completed_chat_slow_learning, [])
        self.assertEqual(source.description()["source"], self.brain.conversation.entry_reference("message", "human-1"))
        self.assertEqual(source.description()["nativeGradientScale"], .25)
        self.assertEqual(result["regional_learning_cleanup_pending"], 0.)
        self.assertTrue(applied)
        self.assertEqual(set(applied), set(expected))
        self.assertIsNone(R._CURRENT.get())

    def test_wrong_original_window_or_changed_ledger_payload_refuses_before_neural_work(self):
        record, message, ids, cue = self.source()
        before, cursor = self.snapshot(), copy.deepcopy(record["replayCursor"])
        with self.assertRaisesRegex(ValueError, "original causal source cursor"):
            with R.standard_replay_scope(self.brain, record, message, ids + 1, cue, .25):
                self.fail("wrong source window entered learning")
        changed = {**message, "content": "another source"}
        with self.assertRaisesRegex(ValueError, "observed conversation source"):
            with R.standard_replay_scope(self.brain, record, changed, ids, cue, .25):
                self.fail("changed original payload entered learning")
        self.assert_snapshot(before)
        self.assertEqual(self.brain.counters["training_steps"], 0)
        self.assertEqual(record["replayCursor"], cursor)
        self.assertIsNone(self.runtime._learning_wave)

    def test_source_admission_pressure_preserves_queue_cursor_and_original_parameters(self):
        record, message, ids, cue = self.source()
        original, reserve = self.snapshot(), self.runtime.reserve
        def denied(size, purpose):
            if purpose == "Standard observed replay source binding":
                raise O.NeuralStateResourcePause("fixture replay source RAM pressure", {"paused": True, "recoverable": True})
            return reserve(size, purpose)
        with patch.object(self.runtime, "reserve", side_effect=denied), \
                self.assertRaisesRegex(O.NeuralStateResourcePause, "source RAM pressure"):
            with R.standard_replay_scope(self.brain, record, message, ids, cue, .25):
                self.fail("pressure entered neural work")
        self.assert_snapshot(original)
        self.assertEqual(record["replayCursor"], V.initial_replay_cursor())
        self.assertEqual(self.brain.pending_chat_slow_learning, [record])
        self.assertEqual(self.brain.counters["training_steps"], 0)

    def test_source_fence_precedes_callbacks_and_changed_cursor_cannot_be_adopted(self):
        record, message, ids, cue = self.source()
        reserve = self.runtime.reserve
        def observe(size, purpose):
            if purpose == "Standard observed replay source binding":
                with self.assertRaisesRegex(RuntimeError, "read-only"): ids.data.add_(1)
                with self.assertRaisesRegex(RuntimeError, "read-only"): cue.data.add_(1)
            return reserve(size, purpose)
        with patch.object(self.runtime, "reserve", side_effect=observe):
            with R.standard_replay_scope(self.brain, record, message, ids, cue, .25):
                record["replayCursor"] = {"phase": "text", "character": 1, "byte": 0}
                try:
                    with self.assertRaisesRegex(ValueError, "another source|logical learner"):
                        self.brain_type._optimize_experience(self.brain, message["content"], cue, steps=1,
                            window_source=lambda: iter((ids,)), commit_stability=False)
                finally: record["replayCursor"] = V.initial_replay_cursor()
                # The failed source claim made no step; finish the genuine one.
                self.brain_type._optimize_experience(self.brain, message["content"], cue, steps=1,
                    window_source=lambda: iter((ids,)), commit_stability=False)
        self.assertEqual(self.brain.counters["training_steps"], 1)

    def test_actual_queued_replay_body_keeps_utf8_targets_order_and_existing_progress(self):
        record, _message, _ids, cue = self.source(text="é😀")
        brain, kind = self.brain, self.brain_type
        persistence = importlib.import_module(P + ".persistence")
        mutations = importlib.import_module(P + ".optimizers")
        brain.engine_path = self.directory / "inert-host-brain-path"
        brain.mutable_state_manifest = {}
        brain.memory = SimpleNamespace(vector_for_text=lambda _text: cue, persistence_manifest={})
        def checksum(modules):
            return persistence.tensor_checksum(kind._learned_parameter_tensors(modules))
        brain.parameter_checksum = lambda: checksum(brain._slow_transaction_modules().values())
        brain._slow_parameter_checksum = brain.parameter_checksum
        brain._module_parameter_checksum = lambda modules: checksum(modules)
        self.scope.enter_context(self.policy.reserve_ram(2 * O.MIB, "test-owned tiny replay beforeimage/metadata envelope"))
        def snapshot():
            packed = mutations.PackedMutationSnapshot.capture(brain._slow_transaction_modules().values())
            self.scope.callback(packed.close)
            return {"checksum": brain.parameter_checksum(), "packed": packed, "counters": dict(brain.counters)}
        brain._snapshot_slow_transaction_state = snapshot
        def restore(value):
            value["packed"].restore(); brain.counters = dict(value["counters"])
        brain._restore_slow_transaction_state = restore
        brain._optimize_experience = MethodType(kind._optimize_experience, brain)
        brain._maybe_grow = lambda *_args: False
        brain._can_retain_native_action_policy = lambda: False
        brain._cool_recent_dialogue = lambda: None
        saved = []
        brain._save_observed_neural_boundary = lambda *_args: saved.append(copy.deepcopy(brain.pending_chat_slow_learning))
        brain.events = SimpleNamespace(append=lambda *_args, **_kwargs: None)
        method = inspect.unwrap(kind.consolidate_pending_chat_learning)
        visited, calls = 0, 0
        while brain.pending_chat_slow_learning:
            result = method(brain, record["jobId"])
            self.assertTrue(result["processed"])
            self.assertEqual(result["training"]["standardObservedReplay"]["nativeGradientScale"], .25)
            visited += result["replayTargetsVisited"]
            calls += 1
            self.assertLessEqual(calls, 4)
        self.assertEqual(visited, len("é😀".encode()) + 1)
        self.assertEqual(brain.completed_chat_slow_learning, [record["jobId"]])
        self.assertEqual(brain.counters["training_steps"], calls)
        self.assertEqual(len(saved), calls)  # Host publication is explicitly inert, not a saved-brain/restart proof.
        self.assertEqual([row[0] for row in self.optimizer_boundaries], [.25] * calls)
        repeated = method(brain, record["jobId"])
        self.assertFalse(repeated["processed"]); self.assertTrue(repeated["idempotent"])
        self.assertEqual(brain.counters["training_steps"], calls)


if __name__ == "__main__": unittest.main()
