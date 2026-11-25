"""Actual native cues/source order and constructor-free slow orchestration.

The orchestration save/optimizer are explicit inert facades. These tests prove
dispatch, causal cursor and commit/rollback behavior, not full brain training,
real brain.save archival delivery, or model quality.
"""
from __future__ import annotations

import hashlib
import importlib
import inspect
import json
import types
import unittest
from unittest.mock import patch

import torch

import test_ultra_contextual_episodes as F

R = importlib.import_module(F.P + ".ultra_episode_replay")


class EpisodeReplayCases(unittest.TestCase):
    setUpClass = classmethod(lambda cls: torch.set_num_threads(1))
    setUp = F.ContextualEpisodes.setUp
    owner = F.ContextualEpisodes.owner
    cleanup = F.ContextualEpisodes.cleanup

    def brain(self):
        ledger = F.L.NeuralConversationLedger(self.root / "replay-conversation.sqlite3", "fixture-brain")
        self.addCleanup(ledger.close)
        brain = types.SimpleNamespace(brain_id="fixture-brain", config=types.SimpleNamespace(hardware_tier="ultra-workstation"),
            memory=self.memory, conversation=ledger)
        for name in ("_learn_ultra_accepted_episode", "_bind_ultra_queued_episode"):
            setattr(brain, name, types.MethodType(getattr(F.B.AdaptiveBrain, name), brain))
        return brain

    def job(self, brain, number, *, interference=0., novelty=.5):
        identifier = "fixture-message-" + str(number)
        content = "actual observed fixture source " + str(number)
        message = dict(id=identifier, role="human", content=content, turn_id="turn-" + str(number),
            created_at="2026-10-26T18:00:%02dZ" % number, attention_epoch=0)
        brain.conversation.append("message", [message])
        record = dict(jobId=hashlib.sha256(identifier.encode()).hexdigest(), humanMessageId=identifier,
            turnId=message["turn_id"], inputSha256=hashlib.sha256(content.encode()).hexdigest(), evidenceRole="human",
            priority=.6, interference=interference, novelty=novelty, replayCursor={"phase": "bos", "character": 0, "byte": 0})
        brain._bind_ultra_queued_episode(record, self.source)
        return record

    def test_bound_cue_is_actual_packed_contextual_row_and_owned_until_close(self):
        brain = self.brain(); record = self.job(brain, 1)
        held = self.charges.held
        with patch.object(self.memory, "vector_for_text", side_effect=AssertionError("symbolic source cue substituted")):
            view = R.UltraReplayCue(brain, record)
        self.addCleanup(view.close)
        self.assertGreater(self.charges.held, held)
        self.assertTrue(torch.equal(view.cue, self.memory.assembly_vectors[record["ultraEpisode"]["assemblyId"]]))
        self.assertEqual(view.description()["format"], "omni-ultra-contextual-neural-consolidation")
        self.assertFalse(view.description()["sourceTextCopied"])
        view.close(); self.assertEqual(self.charges.held, held)

    def test_forward_and_reverse_episode_waves_never_reverse_causal_bytes_or_history(self):
        brain = self.brain(); first, second = self.job(brain, 1), self.job(brain, 2)
        ledger_head = brain.conversation.summary()
        selected, description, proposal = R.select_job(brain, [second, first])
        self.assertIs(selected, first)
        self.assertFalse(description["originalEventOrderRewritten"])
        self.assertFalse(description["byteTargetsReversed"])
        self.assertNotIn("ultra_replay_wave", vars(brain))
        self.assertEqual(proposal["remainingJobIds"], [second["jobId"]])
        first["interference"], second["interference"] = .9, .9
        first["novelty"], second["novelty"] = .1, .1
        selected, description, _ = R.select_job(brain, [first, second])
        self.assertIs(selected, second)
        self.assertEqual(description["direction"], "reverse-episodes")
        self.assertEqual(brain.conversation.summary(), ledger_head)
        self.assertEqual(first["replayCursor"], {"phase": "bos", "character": 0, "byte": 0})

    def test_new_sources_wait_for_captured_wave_and_partial_windows_resume_without_starvation(self):
        brain = self.brain(); first, second = self.job(brain, 1), self.job(brain, 2)
        selected, _, proposal = R.select_job(brain, [first, second])
        brain.ultra_replay_wave = proposal  # Explicitly simulate the caller's source commit.
        selected["replayCursor"] = {"phase": "text", "character": 2, "byte": 0}
        newest = self.job(brain, 3, interference=.9, novelty=.1)
        selected, _, proposal = R.select_job(brain, [first, second, newest])
        self.assertIs(selected, second)
        self.assertEqual(proposal["remainingJobIds"], [])
        brain.ultra_replay_wave = proposal
        selected, details, _ = R.select_job(brain, [first])
        self.assertTrue(details["resumedCausalWindow"])
        self.assertEqual(selected["replayCursor"]["character"], 2)

    def test_explicit_job_preserves_global_wave_and_source_validation_precedes_cue_allocation(self):
        brain = self.brain(); first, second = self.job(brain, 1), self.job(brain, 2)
        _, _, brain.ultra_replay_wave = R.select_job(brain, [first, second])
        previous = dict(brain.ultra_replay_wave)
        selected, details, proposed = R.select_job(brain, [first], explicit=True)
        self.assertIs(selected, first)
        self.assertEqual(proposed, previous)
        self.assertEqual(details["direction"], "explicit-source")
        held = self.charges.held
        first["ultraEpisode"]["sourceDigest"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "source/context/ordinal changed"):
            R.UltraReplayCue(brain, first)
        self.assertEqual(self.charges.held, held)

    def test_typed_wave_rejects_duplicate_unknown_and_nonintegral_state(self):
        valid = dict(format=R.WAVE_FORMAT, version=1, wave=1, direction="forward-episodes", remainingJobIds=["a" * 64])
        self.assertEqual(R.validate_wave(valid), valid)
        for changes in ({"wave": True}, {"extra": 1}, {"remainingJobIds": ["a" * 64] * 2},
                {"remainingJobIds": ["not-a-source"]}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                R.validate_wave(dict(valid, **changes))

    def test_cleanup_fault_retains_exact_cue_charge_for_explicit_retry(self):
        brain = self.brain(); record = self.job(brain, 1)
        view = R.UltraReplayCue(brain, record)
        self.addCleanup(view.close)
        original = view.lease.release
        with patch.object(view.lease, "release", side_effect=RuntimeError("retryable release fault")):
            held = self.charges.held
            with self.assertRaisesRegex(RuntimeError, "release fault"):
                view.close()
        self.assertEqual(self.charges.held, held)
        self.assertIs(brain._ultra_replay_cleanup[0], view)
        self.assertIsNotNone(view.cue)
        R.retry_cleanup(brain)
        self.assertFalse(brain._ultra_replay_cleanup)
        self.assertIsNone(view.cue)

    def orchestration(self, brain, jobs):
        brain.pending_chat_slow_learning, brain.completed_chat_slow_learning = jobs, []
        brain.config.max_seq_len, brain._runtime_training_max_seq_len = 8, 8
        brain.config.learning_rate = .2
        brain.device, brain.engine_path = torch.device("cpu"), self.root
        brain.tokenizer = types.SimpleNamespace(bos_id=1, eos_id=2, byte_offset=3)
        brain.mutable_state_manifest = {"fixture": "typed-save-facade-only"}
        brain._optimizer = types.SimpleNamespace(param_groups=[{"lr": .2}])
        brain._ensure_optimizer_resident = lambda: None
        brain.parameter_checksum = lambda: "fixture-full-before"
        brain._snapshot_slow_transaction_state = lambda: {"checksum": "fixture-cortex-before"}
        brain._slow_transaction_modules = lambda: {}
        brain._slow_parameter_checksum = lambda: "fixture-cortex-after"
        brain._cool_recent_dialogue = lambda: None
        brain._can_retain_native_action_policy = lambda: False
        brain._idea_model_vector = lambda vector: vector.reshape(1, -1)
        brain._maybe_grow = lambda *_args: False
        brain.events, brain.decoder = types.SimpleNamespace(append=lambda *_args, **_kw: None), types.SimpleNamespace()
        calls, restored = [], []
        def optimize(text, cue, *, steps, window_source, learning_rate=None):
            calls.append((text, cue.clone(), steps, list(window_source()), learning_rate))
            return {"loss": .25, "fixtureOptimizer": True}
        brain._optimize_experience = optimize
        brain._restore_slow_transaction_state = lambda snapshot: restored.append(snapshot)
        def save(_checksum, _job):
            (self.root / "brain.json").write_text(json.dumps(dict(
                completed_chat_slow_learning=brain.completed_chat_slow_learning,
                pending_chat_slow_learning=brain.pending_chat_slow_learning,
                mutable_state=brain.mutable_state_manifest,
                ultra_replay_wave=brain.ultra_replay_wave)))
        brain._save_observed_neural_boundary = save
        return calls, restored, save

    def run_body(self, brain):
        # Actual imported method, explicit inert optimizer/save facades; native
        # gate/snapshot wrappers have their own actual tiny-owner suites.
        with patch.object(F.B, "finish_native_slow_execution"):
            return inspect.unwrap(F.B.AdaptiveBrain.consolidate_pending_chat_learning)(brain)

    def test_actual_slow_body_passes_retained_neural_cue_and_original_causal_source_cursor(self):
        brain = self.brain(); record = self.job(brain, 1)
        calls, restored, _ = self.orchestration(brain, [record])
        result = self.run_body(brain)
        self.assertTrue(result["processed"])
        self.assertFalse(result["jobComplete"])
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0], brain.conversation.payload_by_id("message", record["humanMessageId"])["content"])
        self.assertTrue(torch.equal(calls[0][1], self.memory.assembly_vectors[record["ultraEpisode"]["assemblyId"]]))
        self.assertEqual(calls[0][2], 1)
        self.assertEqual(calls[0][3][0].shape[1], 8)
        self.assertEqual(calls[0][4], .2)
        self.assertEqual(brain.pending_chat_slow_learning[0]["replayCursor"]["character"], 6)
        self.assertEqual(result["ultraEpisodeReplay"]["direction"], "forward-episodes")
        self.assertFalse(restored)
        self.assertEqual(brain._optimizer.param_groups[0]["lr"], .2)

    def test_actual_slow_failure_restores_cursor_wave_and_does_not_mask_original_error(self):
        brain = self.brain(); record = self.job(brain, 1)
        _, restored, _ = self.orchestration(brain, [record])
        def failed(*_args, **_kwargs): raise RuntimeError("explicit fixture learner failed")
        brain._optimize_experience = failed
        with self.assertRaisesRegex(RuntimeError, "fixture learner failed"):
            self.run_body(brain)
        self.assertEqual(len(restored), 1)
        self.assertNotIn("ultra_replay_wave", vars(brain))
        self.assertEqual(brain.pending_chat_slow_learning, [record])

    def test_actual_lost_save_acknowledgement_keeps_same_committed_job_and_wave(self):
        brain = self.brain(); record = self.job(brain, 1)
        calls, restored, save = self.orchestration(brain, [record])
        def saved_then_failed(*args):
            save(*args)
            raise OSError("fixture acknowledgement lost")
        brain._save_observed_neural_boundary = saved_then_failed
        result = self.run_body(brain)
        self.assertIn("acknowledgement lost", result["postCommitFinalizationError"])
        self.assertEqual(len(calls), 1)
        self.assertFalse(restored)
        self.assertEqual(json.loads((self.root / "brain.json").read_text())["ultra_replay_wave"], brain.ultra_replay_wave)

    def test_committed_neural_cleanup_retires_without_repeating_source_learning(self):
        brain = self.brain(); record = self.job(brain, 1)
        calls, restored, _ = self.orchestration(brain, [record])
        optimize, retirements = brain._optimize_experience, []
        training = importlib.import_module(F.P + ".ultra_native_training")
        owner = types.SimpleNamespace(retry_cleanup=lambda: retirements.append("retired"))
        def committed(*args, **kwargs):
            metrics = optimize(*args, **kwargs)
            raise training.UltraNativeTrainingCleanupError(metrics, owner, cause=OSError("lost retirement acknowledgement"))
        brain._optimize_experience = committed
        result = self.run_body(brain)
        self.assertEqual(len(calls), 1)
        self.assertEqual(retirements, ["retired"])
        self.assertFalse(restored)
        self.assertEqual(result["training"], {"loss": .25, "fixtureOptimizer": True})
        self.assertEqual(brain.pending_chat_slow_learning[0]["replayCursor"]["character"], 6)

    def test_persistent_committed_cleanup_failure_uses_outer_source_rollback(self):
        brain = self.brain(); record = self.job(brain, 1)
        calls, restored, _ = self.orchestration(brain, [record])
        optimize, retirements = brain._optimize_experience, []
        training = importlib.import_module(F.P + ".ultra_native_training")
        def failed_retirement():
            retirements.append("retry")
            raise OSError("retirement remains unavailable")
        owner = types.SimpleNamespace(retry_cleanup=failed_retirement)
        def committed(*args, **kwargs):
            metrics = optimize(*args, **kwargs)
            raise training.UltraNativeTrainingCleanupError(metrics, owner, cause=OSError("initial retirement failure"))
        brain._optimize_experience = committed
        with self.assertRaisesRegex(OSError, "retirement remains unavailable"):
            self.run_body(brain)
        self.assertEqual(len(calls), 1)
        self.assertEqual(retirements, ["retry"])
        self.assertEqual(len(restored), 1)
        self.assertEqual(brain.pending_chat_slow_learning, [record])
        self.assertFalse(brain.completed_chat_slow_learning)
        self.assertNotIn("ultra_replay_wave", vars(brain))

    def test_retained_neural_recovery_does_not_leave_an_advanced_source_cursor(self):
        brain = self.brain(); record = self.job(brain, 1)
        calls, _restored, _ = self.orchestration(brain, [record])
        def save_failed(*_args):
            raise OSError("source publication failed before commit")
        def recovery_required(_snapshot):
            self.assertEqual(brain.pending_chat_slow_learning, [record])
            self.assertFalse(brain.completed_chat_slow_learning)
            self.assertNotIn("ultra_replay_wave", vars(brain))
            raise RuntimeError("explicit retained neural recovery")
        brain._save_observed_neural_boundary = save_failed
        brain._restore_slow_transaction_state = recovery_required
        with self.assertRaisesRegex(RuntimeError, "explicit retained neural recovery"):
            self.run_body(brain)
        self.assertEqual(len(calls), 1)
        self.assertEqual(brain.pending_chat_slow_learning, [record])


if __name__ == "__main__": unittest.main()
