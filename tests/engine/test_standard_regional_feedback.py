"""Actual tiny native16 activity/credit with synthetic host selector metadata.

No complete brain/decoder is created or loaded. Real source-ledger rows,
ResourcePolicy grants, native operators, shared controller beforeimages and
atomic temporary JSON selectors are used. This is not full checkpoint proof.
"""
import copy
import gc
import ast
import inspect
import hashlib
import importlib
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import tempfile
import weakref

import torch

from tests.engine import test_standard_regional_learning as fixture

P, F = fixture.P, fixture.StandardRegionalLearningCases
E = importlib.import_module(P + ".standard_regional_eligibility")
G = importlib.import_module(P + ".standard_regional_generation")
I = importlib.import_module(P + ".generation_invocation")
J = importlib.import_module(P + ".standard_regional_feedback")
C = importlib.import_module(P + ".conversation_ledger")
S = importlib.import_module(P + ".persistence")


class StandardDelayedFeedbackCases(unittest.TestCase):
    retire, snapshot, assert_snapshot = F.retire, F.snapshot, F.assert_snapshot
    application_shell, dialogue_application_shell = F.application_shell, F.dialogue_application_shell
    def setUp(self):
        F.setUp(self)
        self.brain_type = self.dialogue_application_shell()
        self.brain.engine_path = self.directory
        self.brain.conversation = C.NeuralConversationLedger(self.directory / "conversation.sqlite3", self.brain.brain_id)
        self.scope.callback(self.brain.conversation.connection.close)
        self.brain.parameter_checksum = self.checksum
        self.brain.metrics = lambda: {"componentFixture": True}
        self.brain.ingestion_checkpoints, self.brain.ingestion_joint_generation = {}, {}
        self.brain.mutable_state_manifest = {"fixture": True, "nativeSha256": self.checksum()}
        self.brain.completed_chat_turns = []
        self.frames = []
        self.scope.callback(self.close_frames)
        self.save_mode, self.save_calls = "normal", 0
        self.brain._save_observed_neural_boundary = self.save_boundary

    def close_frames(self):
        for frame in self.frames: frame.close_ultra_activity()

    def checksum(self):
        digest = hashlib.sha256()
        for name, value in self.runtime.named_buffers():
            if "_autograd_trigger" not in name:
                digest.update(name.encode()); digest.update(self.runtime.source_digest(value).encode())
        return digest.hexdigest()

    def selector(self):
        return {"brain_id": self.brain.brain_id, "conversation": self.brain.conversation.summary(),
            "mutable_state": copy.deepcopy(self.brain.mutable_state_manifest),
            "fixtureOnly": "not-a-loadable-brain-checkpoint"}

    def save_boundary(self, _before, _source):
        self.save_calls += 1
        self.brain.mutable_state_manifest = {"fixture": True, "nativeSha256": self.checksum()}
        if self.save_mode == "before": raise RuntimeError("before selector publication")
        S.atomic_write_json(self.directory / "brain.json", self.selector())
        if self.save_mode in ("after", "after-denied"): raise RuntimeError("selector committed; acknowledgement lost")

    @torch.no_grad()
    def earlier_reply(self, *, best_pick=False):
        decoder = self.brain.decoder
        frame = I.GenerationInvocation((name, node) for name, node in decoder.named_modules() if isinstance(node, I.GenerationMetadataOwner))
        self.frames.append(frame)
        with frame.activate():
            if best_pick: frame.standard_best_pick_binding = G.StandardBestPickBinding(decoder, "fixture-selected-branch")
            activity = G.invocation_activity(decoder)
            source = torch.tensor([[1, 3]], device=self.brain.device)
            activity.prepare(source, generated_length=2)
            _logits, cache = decoder._generation_step_bounded(source, None, None)
            try: G.commit_generation_result(decoder.last_generation_neural_state)
            finally: cache.close()
        generated = torch.tensor([[1, 3, 4]], device=self.brain.device)  # Synthetic selection; original regional calls are actual.
        snapshot = E.snapshot_standard_contribution(frame, decoder, generated, brain=self.brain)
        message = {"id": "brain-1", "role": "brain", "content": "fixture reply", "turn_id": "turn-1",
            "created_at": "2026-10-29T00:00:00+00:00", "attention_epoch": 1}
        trace = {"id": "trace-1", "turn_id": "turn-1", "created_at": message["created_at"], "attention_epoch": 1}
        self.brain.conversation.append("message", (message,))
        trace["standardEligibility"] = J.publish_selected_eligibility(self.brain, snapshot, generated, message, trace)
        self.brain.conversation.append("trace", (trace,))
        self.brain.completed_chat_turns = [{"traceId": trace["id"], "brainMessageId": message["id"], "turnId": "turn-1"}]
        S.atomic_write_json(self.directory / "brain.json", self.selector())
        frame.close_ultra_activity(); self.frames.remove(frame)
        return message, trace

    def feedback(self, message, trace, direction="up"):
        return self.brain_type.feedback(self.brain, message["content"], direction,
            trace_id=trace["id"], message_id=message["id"])

    def test_later_explicit_feedback_uses_original_factors_after_neural_state_changes_and_is_idempotent(self):
        message, trace = self.earlier_reply(best_pick=True)
        with torch.no_grad(): self.runtime.query.fill_ternary_(-1)
        self.brain.mutable_state_manifest = {"fixture": True, "nativeSha256": self.checksum()}
        S.atomic_write_json(self.directory / "brain.json", self.selector())
        before = self.checksum(); branch_before = self.runtime.branches["r0"]._connection_state.clone()
        result = self.feedback(message, trace)
        self.assertFalse(result["duplicate"]); self.assertTrue(result["committed"])
        self.assertNotEqual(self.checksum(), before)
        self.assertTrue(result["localEligibility"]["historicalBestPick"])
        self.assertFalse(result["localEligibility"]["historicalBackpropagation"])
        self.assertFalse(torch.equal(branch_before, self.runtime.branches["r0"]._connection_state))
        self.assertEqual(self.brain.counters["training_steps"], 0)
        after, head = self.checksum(), self.brain.conversation.summary()
        duplicate = self.feedback(message, trace)
        self.assertTrue(duplicate["duplicate"])
        self.assertEqual(self.checksum(), after); self.assertEqual(self.save_calls, 1)
        self.assertEqual(self.brain.conversation.summary(), head)

    def test_preselector_failure_restores_actual_bytes_manifest_and_only_uncommitted_ledger_tail(self):
        message, trace = self.earlier_reply()
        before, head, manifest = self.snapshot(), self.brain.conversation.summary(), copy.deepcopy(self.brain.mutable_state_manifest)
        self.save_mode = "before"
        with self.assertRaisesRegex(RuntimeError, "before selector"): self.feedback(message, trace, "down")
        self.assert_snapshot(before); self.assertEqual(self.brain.conversation.summary(), head)
        self.assertEqual(self.brain.mutable_state_manifest, manifest)
        self.assertIsNone(self.runtime._learning_wave)

    def test_actual_committed_selector_lost_ack_never_relearns_or_rolls_back(self):
        message, trace = self.earlier_reply()
        before = self.checksum(); self.save_mode = "after"
        result = self.feedback(message, trace)
        self.assertTrue(result["saveAcknowledgementRecovered"])
        self.assertNotEqual(before, self.checksum())
        saved = S.read_json(self.directory / "brain.json")
        self.assertEqual(saved["conversation"], self.brain.conversation.summary())
        self.assertEqual(saved["mutable_state"], self.brain.mutable_state_manifest)
        duplicate = self.feedback(message, trace)
        self.assertTrue(duplicate["duplicate"]); self.assertEqual(self.save_calls, 1)

    def test_unknown_commit_fate_retains_original_controller_and_pauses_until_exact_retry(self):
        message, trace = self.earlier_reply(); before = self.checksum()
        self.save_mode = "after-denied"
        reserve = self.policy.reserve_ram
        def deny(size, purpose):
            if self.save_calls and "feedback selector metadata" in purpose:
                raise fixture.O.NeuralStateResourcePause("fixture selector read denied", {"paused": True})
            return reserve(size, purpose)
        with patch.object(self.runtime, "reserve", side_effect=deny):
            with self.assertRaises(fixture.O.NeuralStateResourcePause): self.feedback(message, trace)
        wave = self.runtime._learning_wave
        self.assertIsNotNone(wave); self.assertTrue(wave.cleanup_pending)
        self.assertNotEqual(before, self.checksum())
        with self.assertRaises(fixture.O.NeuralStateResourcePause): self.runtime(torch.zeros(1, 1, 2))
        fixture.L.retry_standard_learning_cleanup(self.brain)
        self.assertIsNone(self.runtime._learning_wave)
        duplicate = self.feedback(message, trace)
        self.assertTrue(duplicate["duplicate"]); self.assertEqual(self.save_calls, 1)

    def test_committed_feedback_keeps_exact_cleanup_owner_without_relearning_after_release_failure(self):
        message, trace = self.earlier_reply(); before = self.checksum()
        reserve, failures = self.runtime.reserve, []
        def grant(size, purpose):
            lease = reserve(size, purpose)
            if "feedback publication metadata beforeimage" not in purpose: return lease
            class Release:
                def release(self):
                    if not failures:
                        failures.append(True); raise RuntimeError("metadata release acknowledgement missing")
                    lease.release()
            return Release()
        with patch.object(self.runtime, "reserve", side_effect=grant):
            result = self.feedback(message, trace)
        self.assertTrue(result["committed"]); self.assertTrue(result["regionalLearningCleanupPending"])
        self.assertNotEqual(before, self.checksum()); self.assertTrue(failures)
        self.assertTrue(self.brain.__dict__["_standard_regional_learning_cleanup"])
        head, after = self.brain.conversation.summary(), self.checksum()
        fixture.L.retry_standard_learning_cleanup(self.brain); self.runtime.retry_cleanup()
        self.assertEqual(self.brain.conversation.summary(), head); self.assertEqual(self.checksum(), after)
        self.assertEqual(self.save_calls, 1)

    def test_actual_forward_bound_late_backward_and_reentrant_fate_retry_refuse_after_commit(self):
        message, trace = self.earlier_reply()
        original_stage, original_save, captured = J._stage_original_credit, self.brain._save_observed_neural_boundary, {}
        def stage(step, contribution, sign):
            original_stage(step, contribution, sign)
            output = self.runtime.output(torch.tensor([[.2, -.1]]))
            captured["output"], captured["loss"] = output, output.square().sum()
        def save(before, source):
            step, expected = self.runtime._learning_wave, self.checksum()
            with self.assertRaisesRegex(RuntimeError, "original"):
                captured["loss"].backward()
            with self.assertRaisesRegex(RuntimeError, "original private"):
                step.publication_owner.close()
            self.assertEqual(self.checksum(), expected)
            return original_save(before, source)
        self.brain._save_observed_neural_boundary = save
        try:
            with patch.object(J, "_stage_original_credit", side_effect=stage):
                result = self.feedback(message, trace)
            self.assertTrue(result["committed"])
        finally:
            captured.clear(); gc.collect()

    def test_source_metadata_release_callback_cannot_mutate_committed_native_raw_alias(self):
        message, trace = self.earlier_reply()
        reserve, attempted = self.runtime.reserve, []
        def grant(size, purpose):
            lease = reserve(size, purpose)
            if "bounded earlier-source JSON" not in purpose: return lease
            class Release:
                def release(inner):
                    if self.save_calls and not attempted:
                        attempted.append(True)
                        with self.assertRaisesRegex(RuntimeError, "read-only"):
                            self.runtime.output._connection_state.data.fill_(9)
                    lease.release()
            return Release()
        with patch.object(self.runtime, "reserve", side_effect=grant):
            result = self.feedback(message, trace)
        self.assertTrue(attempted); self.assertTrue(result["committed"])
        self.assertEqual(self.brain.mutable_state_manifest["nativeSha256"], self.checksum())

    def test_actual_canonical_write_failure_restores_original_source_and_never_publishes_feedback_receipt(self):
        message, trace = self.earlier_reply()
        before, head = self.snapshot(), self.brain.conversation.summary()
        apply, written = fixture.N._apply_packed_gradient_rows, []
        def fail(*arguments, **options):
            changed = apply(*arguments, **options)
            if fixture.H.current_packed_derivative_sink() is None:
                written.append(True); raise RuntimeError("actual feedback canonical write failed")
            return changed
        with patch.object(fixture.N, "_apply_packed_gradient_rows", side_effect=fail), \
                self.assertRaisesRegex(RuntimeError, "canonical write failed"):
            self.feedback(message, trace)
        self.assertTrue(written); self.assert_snapshot(before)
        self.assertEqual(self.brain.conversation.summary(), head); self.assertEqual(self.save_calls, 0)

    def test_unknown_preselector_fate_rolls_back_only_after_exact_old_selector_proof(self):
        message, trace = self.earlier_reply()
        before, head = self.snapshot(), self.brain.conversation.summary()
        self.save_mode = "before"
        reserve = self.runtime.reserve
        def deny(size, purpose):
            if self.save_calls and "feedback selector metadata" in purpose:
                raise fixture.O.NeuralStateResourcePause("fixture read denied", {"paused": True})
            return reserve(size, purpose)
        with patch.object(self.runtime, "reserve", side_effect=deny), self.assertRaises(fixture.O.NeuralStateResourcePause):
            self.feedback(message, trace)
        self.assertIsNotNone(self.runtime._learning_wave)
        fixture.L.retry_standard_learning_cleanup(self.brain)
        self.assert_snapshot(before); self.assertEqual(self.brain.conversation.summary(), head)
        self.assertIsNone(self.runtime._learning_wave)

    def test_foreign_selector_body_is_not_accepted_as_unknown_fate_commit_or_rollback(self):
        message, trace = self.earlier_reply(); self.save_mode = "after-denied"
        reserve = self.runtime.reserve
        def deny(size, purpose):
            if self.save_calls and "feedback selector metadata" in purpose:
                raise fixture.O.NeuralStateResourcePause("fixture read denied", {"paused": True})
            return reserve(size, purpose)
        with patch.object(self.runtime, "reserve", side_effect=deny), self.assertRaises(fixture.O.NeuralStateResourcePause):
            self.feedback(message, trace)
        selected = S.read_json(self.directory / "brain.json")
        before = self.checksum()
        S.atomic_write_json(self.directory / "brain.json", {**selected, "mutable_state": {"foreign": "selector"}})
        with self.assertRaises(fixture.O.NeuralStateResourcePause): fixture.L.retry_standard_learning_cleanup(self.brain)
        self.assertEqual(before, self.checksum()); self.assertIsNotNone(self.runtime._learning_wave)
        S.atomic_write_json(self.directory / "brain.json", selected)
        fixture.L.retry_standard_learning_cleanup(self.brain)
        self.assertEqual(before, self.checksum()); self.assertIsNone(self.runtime._learning_wave)

    @torch.no_grad()
    def test_actual_private_done_auto_close_preserves_exact_cargo_through_search_wire_restore(self):
        Q = importlib.import_module(P + ".cooperative_generation")
        K = importlib.import_module(P + ".execution_state_codec")
        V = importlib.import_module(P + ".best_work_frontier")
        # Only the factory-origin weakref is synthetic here. No sensory
        # integration/full birth is claimed; all sampled calls/factors are real.
        origin = torch.nn.Module(); origin._brain = weakref.ref(self.brain)
        origin.retry_sensory_output_custody = lambda: None
        self.runtime.sensory = origin
        self.brain.decoder.language_head.fill_ternary_(0)
        inputs = torch.tensor([[1]])
        options = dict(max_new_tokens=2, temperature=.65, top_k=1, noise=0., seed=13, printable_only=False)
        branch = "best-pick:0:13"
        session = Q.CooperativeNativeGeneration(self.brain.decoder, inputs, best_pick_branch_id=branch, **options)
        try:
            while not session.done:
                if len(session.log_probabilities) >= 2:
                    with patch.object(self.runtime, "reserve", side_effect=AssertionError("new completion quota after sampled output")):
                        session.advance()
                else: session.advance()
            self.assertTrue(session.closed)
            self.assertNotIn(G.ACTIVITY_FIELD, session.invocation.state_for(self.brain.decoder))
            original = session.standard_contribution()
            self.assertIsNotNone(original)
            expected, expected_sha = session.result[0].clone(), original["sha256"]
            actual_chat = importlib.import_module(P + ".best_work_chat")
            functions = {node.name: copy.deepcopy(node) for node in ast.walk(ast.parse(inspect.getsource(actual_chat.run_search_chat)))
                if isinstance(node, ast.FunctionDef) and node.name in ("finish_body", "finish")}
            namespace = {"__package__": P, "brain": self.brain, "prompt": inputs, "context": {"normalized_tools": []}}
            exec(compile(ast.fix_missing_locations(ast.Module(body=[functions["finish_body"], functions["finish"]], type_ignores=[])),
                "actual-private-branch-finisher", "exec"), namespace)
            actions = importlib.import_module(P + ".native_action_protocol").NativeActionEmissionLedger("fixture-turn")
            candidate = namespace["finish"](SimpleNamespace(index=0, seed=13), session,
                {"initial": [], "ledger": actions, "initialMemoryBias": torch.zeros(1, 2), "layerLoop": None, "organic": {}})
            self.assertIs(candidate["standardContribution"], original)
            self.assertEqual(self.brain.conversation.summary()["totalEntries"], 0)
            frozen = session.freeze()
            self.assertIs(frozen["standardContribution"], original)
            scheduler = {"format": "omni-best-work-scheduler", "version": 1, "seed": 13,
                "ordinaryTemperature": .65, "normalizedEntropy": .5, "explorationBudget": 4, "desired": 4,
                "nextIndex": 1, "rounds": 1, "admissionPaused": False, "exploredTemperatures": [],
                "completed": [], "failures": [], "earlyStopped": [], "roundEvents": {}, "roundStarted": False, "execution": {}}
            frontier = V.NativeSearchCursor(inputs, scheduler, [{"spec": {"index": 0, "seed": 13, "temperature": .65,
                "ordinary": True}, "session": frozen, "metadata": {}}])
            frontier.validate()
            with tempfile.TemporaryDirectory(prefix="omni-standard-done-cargo-") as directory:
                writer = K.ExecutionStateWriter(directory)
                encoded = writer.encode(frontier)
                reader = K.ExecutionStateReader(directory, writer.files, pager=None, device="cpu")
                restored = None
                try:
                    decoded = reader.decode(encoded); decoded.validate()
                    saved = decoded.branches[0]["session"]
                    restored = Q.CooperativeNativeGeneration(self.brain.decoder, inputs, restored=saved,
                        best_pick_branch_id=branch, **options)
                    self.assertTrue(restored.done)
                    self.assertIsNone(restored.advance())
                    self.assertTrue(torch.equal(restored.result[0], expected))
                    recovered = restored.standard_contribution()
                    self.assertEqual(recovered["sha256"], expected_sha)
                    for a, b in zip(E.contribution_values(original["contribution"]), E.contribution_values(recovered["contribution"])):
                        self.assertTrue(torch.equal(a, b))
                    restored._standard_completion_binding = (0, 0, 0, expected_sha)
                    with self.assertRaisesRegex(ValueError, "original result/frame"): restored.standard_contribution()
                finally:
                    if restored is not None: restored.close()
                    reader.close()
        finally: session.close()

    @unittest.skipUnless(torch.backends.mps.is_available(), "actual MPS unavailable")
    def test_actual_mps_earlier_activity_delayed_credit_preserves_backend_and_process_rng(self):
        from tests.engine.test_standard_regional_mps import StandardRegionalMpsCases
        self.brain.decoder.to("mps"); self.brain.device = torch.device("mps")
        before_cpu, before_mps = torch.random.get_rng_state().clone(), torch.mps.get_rng_state().clone()
        with StandardRegionalMpsCases.forbid_cpu_arithmetic():
            message, trace = self.earlier_reply(best_pick=True)
            before = self.checksum()
            result = self.feedback(message, trace, "down")
        torch.mps.synchronize()
        self.assertTrue(result["committed"]); self.assertNotEqual(before, self.checksum())
        self.assertEqual(self.runtime.output._connection_state.device.type, "mps")
        self.assertTrue(torch.equal(before_cpu, torch.random.get_rng_state()))
        self.assertTrue(torch.equal(before_mps, torch.mps.get_rng_state()))


if __name__ == "__main__": unittest.main()
