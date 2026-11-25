"""Synthetic host receipts over real tiny native heads; not real tool proof."""
from __future__ import annotations

import copy
import hashlib
import importlib
import json
import uuid
import unittest
from types import SimpleNamespace

from . import test_ultra_native_regional as regional_fixture

PACKAGE, torch, N = regional_fixture.PACKAGE, regional_fixture.torch, regional_fixture.N
A = importlib.import_module(PACKAGE + ".ultra_action_outcome")
TOKEN = importlib.import_module(PACKAGE + ".tokenizer")
LEDGER = importlib.import_module(PACKAGE + ".conversation_ledger")
PROTOCOL = importlib.import_module(PACKAGE + ".native_action_protocol")


class NativeOutcomeCases(unittest.TestCase):
    setUp = regional_fixture.RegionalNativeCases.setUp
    cleanup = regional_fixture.RegionalNativeCases.cleanup
    host = regional_fixture.RegionalNativeCases.host

    def source(self, host):
        root = regional_fixture.RegionalNativeCases.source(self, host)
        root.decoder.action_argument_head = N.ActionArgumentHead(4)
        return root

    def brain(self):
        brain = regional_fixture.RegionalNativeCases.brain(self)
        brain.tokenizer = TOKEN.ByteTokenizer()
        brain.engine_path = self.directory / "engine"
        (brain.engine_path / "action-result-learning" / "evidence").mkdir(parents=True)
        brain.conversation = LEDGER.NeuralConversationLedger(self.directory / "conversation.sqlite3", brain.brain_id)
        self.addCleanup(brain.conversation.close)
        brain._attention_epoch = lambda: 0
        brain.metrics = lambda: {"fixture": True}
        return brain

    def selected(self, brain, *, x=1):
        action = {"kind": "tool", "toolId": "fixture.digital", "action": "move",
            "arguments": {"spatialObservation": {"frame": "fixture-app", "position": [0., 0., 0., 0.]}, "x": x}}
        ledger = PROTOCOL.NativeActionEmissionLedger("fixture-turn")
        registered = ledger.register(action, step=1, phase="mid-generation")
        self.assertIsNone(brain.conversation.entry_reference("trace", "ultra-action-prediction:" + registered["actionId"]))
        A.publish_prediction(brain, registered, torch.tensor([[.2, -.4, .7, .1]]), turn_id=ledger.turn_id)
        self.assertNotIn(A._PENDING, registered)
        self.assertFalse(registered["ultraPrediction"]["verified"])
        return registered

    def evidence(self, brain, action, *, state="complete", frame="fixture-app", change=None,
            dispatch_micros=1_000_000, clock_id="11111111-1111-4111-8111-111111111111"):
        execution = str(uuid.uuid4())
        identifier = hashlib.sha256(execution.encode()).hexdigest()
        provenance = {"format": "omni-completed-action-result-v1", "originBrainId": brain.brain_id,
            "actionEventId": "fixture-event", "neuralActionId": action["actionId"], "chatTurnId": "fixture-turn",
            "toolId": action["toolId"], "action": action["action"], "completedAt": "2026-10-26T12:00:02Z",
            "executionState": state, "dispatchStarted": True,
            "ultraTiming": {"format": "omni-ultra-monotonic-tool-interval", "version": 1, "brainId": brain.brain_id,
                "executionId": execution, "clockId": clock_id, "dispatchMicros": dispatch_micros,
                "completedMicros": dispatch_micros + 2_000_000, "elapsedMicros": 2_000_000}}
        record = {**provenance, "evidenceId": identifier, "executionId": execution,
            "startedAt": "2026-10-26T12:00:00Z", "arguments": action["arguments"], "outputPresent": True,
            "output": {"spatialObservation": {"frame": frame, "position": [.2, -.1, 0., 0.]}, "changed": True}}
        if change is not None: change(record)
        raw = (json.dumps(record, separators=(",", ":"), ensure_ascii=False) + "\n").encode()
        path = brain.engine_path / "action-result-learning" / "evidence" / (identifier + ".jsonl")
        path.write_bytes(raw)
        return {"evidence_id": identifier, "execution_id": execution, "path": path,
            "source_sha": hashlib.sha256(raw).hexdigest(), "provenance": provenance}

    @staticmethod
    def revisions(brain):
        return {owner.owner_id: owner.revision for owner in brain._ultra_native_host.result.owners}

    def apply(self, brain, evidence):
        return A.apply_before_source_commit(brain, content_sha256=evidence["source_sha"], record_count=1,
            partial_window=False, transaction_id="2" * 64, source_identity="3" * 64)

    def test_actual_result_entry_uses_flat_host_receipt_and_updates_before_source_commit_without_duplicate_credit(self):
        brain = self.brain(); selected = self.selected(brain); evidence = self.evidence(brain, selected)
        before = self.revisions(brain)
        committed = []
        def ingest(**arguments):
            self.assertEqual(arguments["expected_hash"], evidence["source_sha"])
            receipt = self.apply(brain, evidence) if not committed else committed[0]
            self.assertNotEqual(self.revisions(brain), before)
            if not committed: committed.append(receipt)
            return {"source": {"completionReceipt": {"transactionId": "2" * 64, "contentHash": evidence["source_sha"],
                "sourceIdentity": "3" * 64}, "ultraActionOutcome": receipt}, "duplicate": len(committed) > 1, "metrics": {}}
        brain.ingest = ingest
        first = brain.learn_action_result(evidence["evidence_id"], evidence["execution_id"], str(evidence["path"]),
            evidence["source_sha"], evidence["provenance"])
        self.assertTrue(first["committed"])
        after = self.revisions(brain)
        # Actual duplicate entry follows existing source receipt, not a second
        # invocation of the native objective. The ingest seam is inert here.
        brain.learn_action_result(evidence["evidence_id"], evidence["execution_id"], str(evidence["path"]),
            evidence["source_sha"], evidence["provenance"])
        self.assertEqual(self.revisions(brain), after)
        self.assertFalse(committed[0]["spatialFrameComparable"])  # proposed operands are not an observed before pose
        self.assertFalse(committed[0]["simulatedEvidenceCredited"])

    def test_resumed_exact_record_credit_binds_source_cursor_and_does_not_repeat_native_gradient(self):
        brain = self.brain(); evidence = self.evidence(brain, self.selected(brain))
        with A.observed_outcome(brain, **evidence):
            receipt = self.apply(brain, evidence)
        after = self.revisions(brain)
        checkpoint = {"transactionId": "2" * 64, "sourceIdentity": "3" * 64, "contentHash": evidence["source_sha"],
            "committedRecords": 1, "ultraOutcomeCredit": receipt}
        with A.observed_outcome(brain, **evidence):
            A.resume_checkpoint_credit(brain, checkpoint)
            self.assertEqual(self.apply(brain, evidence), receipt)
        self.assertEqual(self.revisions(brain), after)
        corrupt = copy.deepcopy(receipt); corrupt["evidenceSha256"] = "4" * 64
        with A.observed_outcome(brain, **evidence):
            with self.assertRaises(ValueError): A.resume_checkpoint_credit(brain, {**checkpoint, "ultraOutcomeCredit": corrupt})

    def test_unexecuted_foreign_or_changed_argument_receipts_refuse_before_native_learning(self):
        brain = self.brain(); action = self.selected(brain); before = self.revisions(brain)
        for evidence in (self.evidence(brain, action, state="pending"),
                self.evidence(brain, action, change=lambda record: record.update(arguments={"x": 99}))):
            with self.assertRaises(ValueError):
                with A.observed_outcome(brain, **evidence): self.fail("not a matching actually executed action")
        evidence = self.evidence(brain, action)
        evidence["provenance"] = {**evidence["provenance"], "originBrainId": "foreign"}
        with self.assertRaises(ValueError):
            with A.observed_outcome(brain, **evidence): self.fail("foreign brain cannot credit a local prediction")
        self.assertEqual(self.revisions(brain), before)

    def test_partial_record_and_mismatched_spatial_frames_do_not_fabricate_observations(self):
        brain = self.brain(); evidence = self.evidence(brain, self.selected(brain), frame="another-frame")
        before = self.revisions(brain)
        with A.observed_outcome(brain, **evidence):
            self.assertIsNone(A.apply_before_source_commit(brain, content_sha256=evidence["source_sha"], record_count=0,
                partial_window=True, transaction_id="2" * 64, source_identity="3" * 64))
            self.assertEqual(self.revisions(brain), before)
            receipt = self.apply(brain, evidence)
        self.assertFalse(receipt["spatialFrameComparable"])

    def test_requested_pose_is_not_evidence_and_later_actual_pose_binds_monotonic_spatial_credit(self):
        brain = self.brain(); first = self.selected(brain)
        selected = brain.conversation.payload_by_id("trace", "ultra-action-prediction:" + first["actionId"])
        self.assertIsNone(selected["prediction"]["spatial"])
        before = self.revisions(brain)
        first_evidence = self.evidence(brain, first)
        with A.observed_outcome(brain, **first_evidence): pass
        self.assertEqual(self.revisions(brain), before)  # retaining an observed source does not learn
        second = self.selected(brain, x=2)
        selected = brain.conversation.payload_by_id("trace", "ultra-action-prediction:" + second["actionId"])
        spatial = selected["prediction"]["spatial"]
        self.assertEqual(spatial["position"], [.2, -.1, 0., 0.])
        self.assertNotEqual(spatial["position"], second["arguments"]["spatialObservation"]["position"])
        captured, original = [], brain.modalities.ultra_regional.outcome_loss
        def observe(*args, **kwargs):
            captured.append(kwargs)
            return original(*args, **kwargs)
        brain.modalities.ultra_regional.outcome_loss = observe
        second_evidence = self.evidence(brain, second, dispatch_micros=4_000_000,
            change=lambda record: record.update(startedAt="2099-01-01T00:00:00Z"))
        with A.observed_outcome(brain, **second_evidence): receipt = self.apply(brain, second_evidence)
        self.assertTrue(receipt["spatialFrameComparable"])
        self.assertEqual(captured[-1]["elapsed"], 2.)  # not the regressed ISO wall clock
        third = self.selected(brain, x=3)
        third_evidence = self.evidence(brain, third, dispatch_micros=8_000_000,
            clock_id="22222222-2222-4222-8222-222222222222")
        with A.observed_outcome(brain, **third_evidence): receipt = self.apply(brain, third_evidence)
        self.assertFalse(receipt["spatialFrameComparable"])  # process clock ticks cannot be compared across owners

    def test_actual_action_selection_adds_learned_gate_but_still_requires_enabled_typed_tool_schema(self):
        brain = self.brain()
        brain.config.working_memory_slots = 8
        heads = brain.modalities.ultra_regional
        state = torch.tensor([[.2, -.4, .7, .1]])
        tool_index = N.ACTION_KINDS.index("tool")
        with torch.no_grad(): old_gate = heads.action_logits(state).clone()
        training = regional_fixture.training_fixture.T
        with training.native_training_batch(brain):
            objective = heads.outcome_loss(state, torch.full((1, 4), .2), torch.full((1, 4), -.4),
                action_kind="tool", succeeded=True)
            (objective * 100.).backward()
        with torch.no_grad(): gate = heads.action_logits(state)
        self.assertGreater(float(gate[0, tool_index]), float(old_gate[0, tool_index]))
        # A diagnostic route winner isolates the REAL post-neural grant/schema
        # check. It is not substituted for a learned router in the application.
        brain.decoder.tool_route_head = SimpleNamespace(select_internal=lambda _state, _schemas: {
            "kind": "inert-fixture-route-winner", "selected": {"toolId": "fixture.digital", "action": "move"}})
        schema = {"id": "fixture.digital", "actions": ["move"], "grant": "ask", "inputSchema": {
            "type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"], "additionalProperties": False}}
        logits = torch.zeros((1, len(N.ACTION_KINDS))); logits[0, tool_index] = 8.
        scores, allowed = brain._select_structured_actions(logits, schemas=(schema,), input_text='{"x":1}',
            assembly_ids=(), organic_state={}, supporting_action_logits=(logits,), neural_state=state)
        self.assertAlmostEqual(scores["tool"], float(torch.softmax(logits + gate.clamp(-8., 8.), dim=-1)[0, tool_index]), places=6)
        self.assertEqual(len(allowed), 1)
        self.assertEqual(allowed[0]["arguments"]["x"], 1)
        _scores, denied = brain._select_structured_actions(logits, schemas=({**schema, "grant": "off"},), input_text='{"x":1}',
            assembly_ids=(), organic_state={}, supporting_action_logits=(logits,), neural_state=state)
        self.assertEqual(denied, [])


if __name__ == "__main__": unittest.main()
