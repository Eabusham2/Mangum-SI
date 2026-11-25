"""One tiny numeric native Complete CAS/retirement control, no generation.

This is not the separate inherited saved-reply/root-CAS qualifier. Actual
Complete publication and original-request cleanup execute over tiny packed
components; the completed token Tensor is explicitly numeric test input.
"""
from __future__ import annotations

import importlib
import json
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import test_ultra_inherited_finalization as fixture


P = fixture.P
Q = importlib.import_module(P + ".chat_output_custody")
C = importlib.import_module(P + ".chat_finalization")
E = importlib.import_module(P + ".execution_checkpoint")
H = importlib.import_module(P + ".chat_finalization_checkpoint")
ML = importlib.import_module(P + ".memory_lifecycle")
LC = importlib.import_module(P + ".ultra_live_clock")


class ActualCheckpointHandoffCases(unittest.TestCase):
    def setUp(self):
        self.body = fixture.UltraInheritedFinalizationBody(
            methodName="test_actual_native_generated_bytes_finalize_into_same_accepted_owner_and_exact_turn_receipt")
        self.body.setUp(); self.addCleanup(self.body.doCleanups)
        self.policy = self.body.case.policy
        # Test-only1GiB reserve under actual statfs/RAM readings, not invented
        # free space or a change to the production20GiB/default policy.
        self.policy.reading_provider = None
        self.policy.configured_disk_reserve = fixture.components.O.GIB
        self.policy._adaptive_disk_reserve = lambda _total: fixture.components.O.GIB
        original_shell = self.body.case.shell
        def numeric_shell(storage, brain_id, config):
            # This initializes only a FRESH fixture. The generic file-only
            # helper's unrelated three-wide SQL rows are not numeric host
            # defaults for this declared one-wide source; never publish them
            # and later weaken a loader to accept the mismatch.
            brain = original_shell(storage, brain_id, config)
            brain.replay = fixture.components.O.DurableReplayBuffer(brain.engine_path / "state" / "replay.sqlite3", self.policy)
            brain.paged_working_memory = fixture.components.O.PagedWorkingMemory(brain.engine_path / "state" / "working-memory.sqlite3", self.policy)
            brain.paged_working_memory.bind_activity_clock(lambda: brain._owned_activity_clock().now(), checkpoint_wall_at=12345.)
            brain.working_memory, brain.workspace_items = [], []
            brain.memory_lifecycle = ML.OrganicMemoryLifecycle()
            brain.recent_token_context, brain.recent_token_activity = [], fixture.REC.RecentTokenActivity()
            brain.created_at = brain.updated_at = "2026-10-29T00:00:00+00:00"
            brain.current_context = {"tokenCount": 0, "tokenHash": "", "sensorySlots": 0,
                "updatedAt": brain.created_at}
            brain.fresh_attention_boundary = None
            brain.training_sources, brain.completed_ingestions, brain.completed_chat_slow_learning = [], [], []
            brain.modality_training = {"vision": 0, "image": 0, "audio": 0, "audio_speech_pairs": 0, "video": 0}
            brain.installed_modality_packs, brain.supplementary_capability_receipts = [], {}
            brain.app_observation_frontier = brain.sparse_transfer_head = brain.ultra_refinement_head = None
            brain.distributed_training_seal = brain.ground_up_training_manifest = brain.geometry_holdout_registration = None
            brain.novelty_streak, brain.last_idle_cycle_at, brain.last_idle_visible_action_at = 0, 0., 0.
            brain.last_activity_decay = brain.activity_clock.now()
            brain._starter_action_language_cache = brain._starter_action_internal_cache = brain._starter_action_target_cache = None
            brain._metadata = lambda: self.metadata(brain)
            return brain
        self.body.case.shell = numeric_shell
        self.brain, self.context, _prompt, _owner = self.body.fixture(initial_generation=False)
        # The raw final-context helper deliberately leaves this display
        # descriptor unspecified. This fresh numeric host uses the actual
        # empty constructor descriptor, never a loader-side reinterpretation.
        self.brain.current_context = {"tokenCount": 0, "tokenHash": "", "sensorySlots": 0,
            "updatedAt": self.brain.created_at}
        fixture.components.single.C.validate_retained_host_metadata(self.metadata(self.brain),
            config=self.brain.config, human_id=self.brain.tokenizer.human_id)
        self.brain.decoder.last_generation_stop_reason = "token-budget"
        with self.policy.reserve_ram(4096, "tiny numeric completed frontier test input") as held:
            self.context["generated"] = torch.cat((self.context["prompt_ids"], torch.tensor([[68]])), dim=1)
            held.mark_allocated(self.context["generated"].numel() * self.context["generated"].element_size())
        self.context["entropies"] = [.5]
        self.worker = SimpleNamespace(worker_role="neural", brains={self.brain.brain_id: self.brain},
            _active_request_lock=threading.RLock(), _active_request=("chat", "numeric-original-request"))
        self.scope = Q.issue_chat_output_request(self.worker, self.brain, "numeric-original-request",
            turn_id=self.context["turn_id"], input_sha256=self.context["input_sha256"])
        self.scope.prepare_source_reader()
        self.cursor = C.capture_chat_finalization_cursor(self.brain, self.context)
        self.addCleanup(self.cleanup_source)

    def metadata(self, brain):
        value = self.body.case.metadata(brain)
        for name in ("created_at", "training_sources", "accepted_chat_inputs", "completed_chat_turns", "completed_ingestions",
                "pending_chat_slow_learning", "completed_chat_slow_learning", "fresh_attention_boundary",
                "modality_training", "installed_modality_packs", "supplementary_capability_receipts",
                "app_observation_frontier", "sparse_transfer_head", "ultra_refinement_head", "distributed_training_seal",
                "ground_up_training_manifest", "geometry_holdout_registration", "novelty_streak", "growth_pause",
                "resource_pause", "last_activity_decay", "last_idle_cycle_at", "last_idle_visible_action_at"):
            if hasattr(brain, name): value[name] = getattr(brain, name)
        return value

    def cleanup_source(self):
        self.cursor.close()
        if self.scope.source_reader is not None: self.scope.source_reader.close()
        if self.scope.active: self.scope.leave()

    def test_numeric_host_preflight_has_no_published_capsule_or_model_work(self):
        self.assertFalse((self.brain.engine_path / "brain.json").exists())
        self.assertFalse((self.brain.engine_path / ".execution").exists())
        self.assertEqual(self.brain.replay.checkpoint()["count"], 0)
        self.assertEqual(self.brain.paged_working_memory.checkpoint()["count"], 0)
        self.assertEqual(self.brain.memory_lifecycle.afterimage_vectors, [])
        self.assertEqual(self.brain.memory_lifecycle.afterimage_items, [])
        self.assertEqual(self.brain.liquid_state.shape, (1, self.brain.config.idea_dim))
        self.assertEqual(self.context["generated"].shape[1] - self.context["prompt_ids"].shape[1], 1)
        self.assertIsNone(self.scope.result)
        self.assertFalse(self.cursor._closed)

    def test_real_single_complete_cas_retains_marker_fault_and_retries_cleanup_without_republication(self):
        reserve = self.policy.reserve_ram
        def deny_output(size, purpose, *args, **options):
            if purpose == "ordinary full-output predecode materialization":
                raise fixture.components.O.NeuralStateResourcePause("numeric output admission is deliberately refused", {"paused": True})
            return reserve(size, purpose, *args, **options)
        with patch.object(self.policy, "reserve_ram", deny_output), self.assertRaises(Q.ChatOutputMaterializationPending):
            with Q.chat_output_materialization(self.brain, self.context, finalization_cursor=self.cursor):
                self.fail("no materialization or generated reply is permitted by this control")
        owner = fixture.components.single.C.owned_complete_state(self.brain)
        saves = []
        def save():
            saves.append(True)
            return owner.save_checkpoint()
        self.brain.save = save
        store = E.ExecutionCheckpointStore(self.brain.engine_path, self.brain.brain_id, policy=self.policy)
        state = {"brainId": self.brain.brain_id, "turnId": self.cursor.turn_id,
            "lastStreamSequence": 0, "publishedText": "", "actions": [], "inbox": None}
        with patch.object(LC._BrainClockBoundary, "mark_committed", side_effect=OSError("post-CAS clock acknowledgement lost")), \
                patch.object(torch, "get_rng_state", side_effect=AssertionError("process RNG read forbidden")), \
                patch.object(torch, "set_rng_state", side_effect=AssertionError("process RNG restore forbidden")), \
                self.assertRaises(fixture.components.single.C.UltraCompleteCleanupError) as failed:
            store.save(self.brain, self.context, self.cursor, phase=C.PHASE,
                worker_state=state, journal=self.context["before_parameters"], continuation=self.cursor.continuation())
        receipt = failed.exception.retirement_owner
        self.assertIs(type(receipt), H.UltraFinalizationCheckpointReceipt)
        self.assertTrue(failed.exception.checkpoint_committed)
        self.assertIn("post-CAS clock acknowledgement", str(failed.exception.cause))
        self.assertEqual(receipt._state, "committed")
        self.assertFalse(self.cursor._closed)
        self.assertTrue(self.scope.active)
        selected = store.current(receipt.checkpoint_id)
        self.assertEqual(selected["frontier"]["phase"], C.FRONTIER)
        metadata = json.loads((self.brain.engine_path / "brain.json").read_text())
        fixture.components.single.C.validate_parent(metadata, self.brain.brain_id)
        self.assertEqual(metadata["ultra_execution"], selected)
        with self.assertRaises(Q.ChatOutputCheckpointPending):
            Q.require_no_pending_chat_output_checkpoint(self.brain)
        # The actual CAS is already settled even though its first ordinary
        # post-commit marker threw. Retry may publish the derived capsule
        # pointer ONCE, then a separate original-reader close fault must keep
        # the same retirement owner after cursor disposal.
        published, publish = [], store._publish
        def derived(*args, **kwargs):
            published.append(True)
            return publish(*args, **kwargs)
        lease = self.scope.source_reader._lease
        with patch.object(self.brain, "save", side_effect=AssertionError("must not repeat a CAS")), \
                patch.object(store, "_publish", derived), \
                patch.object(lease, "release", side_effect=OSError("checkpoint source retirement acknowledgement lost")), \
                patch.object(self.policy, "reserve_ram", side_effect=AssertionError("must not allocate another source")), \
                self.assertRaisesRegex(OSError, "retirement acknowledgement") as cleanup:
            receipt.resume_settlement()
        self.assertIs(cleanup.exception.retirement_owner, receipt)
        self.assertTrue(cleanup.exception.checkpoint_committed)
        self.assertEqual(published, [True])
        self.assertEqual(receipt._state, "ready")
        self.assertTrue(self.cursor._closed)
        self.assertTrue(self.scope.active)
        # Exact post-CAS retry: no second save, derived publication, output,
        # decode, new source quota, sampler or finisher is reachable.
        with patch.object(self.brain, "save", side_effect=AssertionError("must not repeat a CAS")), \
                patch.object(store, "_publish", side_effect=AssertionError("derived pointer already acknowledged")), \
                patch.object(self.policy, "reserve_ram", side_effect=AssertionError("must not allocate another source")):
            retired = receipt.retired
            def lost_terminal_ack(scope, cursor):
                retired(scope, cursor)
                raise OSError("checkpoint terminal retirement acknowledgement lost")
            with patch.object(receipt, "retired", side_effect=lost_terminal_ack), \
                    self.assertRaisesRegex(OSError, "terminal retirement acknowledgement") as terminal:
                receipt.resume_settlement()
            self.assertIs(terminal.exception.retirement_owner, receipt)
            self.assertEqual(receipt._state, "retired")
            self.assertFalse(self.scope.active)
            with self.assertRaises(Q.ChatOutputCheckpointPending):
                Q.require_no_pending_chat_output_checkpoint(self.brain)
            result = receipt.resume_settlement()
            self.assertIs(receipt.resume_settlement(), result)
        self.assertTrue(result["checkpointed"])
        self.assertFalse(result["turnCommitted"])
        self.assertEqual(saves, [True])
        self.assertEqual(receipt._state, "retired")
        self.assertFalse(self.scope.active)
        self.assertIsNone(self.scope.source_reader)
        self.assertIsNone(Q.chat_output_finalization_origin(self.brain))
        Q.require_no_pending_chat_output_checkpoint(self.brain)
        self.assertIsNone(self.scope.result)
        self.assertIsNone(self.scope.custodian)


if __name__ == "__main__": unittest.main()
