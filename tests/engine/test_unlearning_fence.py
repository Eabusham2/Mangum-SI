"""Fixture-only exclusions/redaction checks; no native brain or user records."""
from contextlib import nullcontext
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

import torch

from omni_core.conversation_ledger import NeuralConversationLedger
from omni_core.offload import DurableReplayBuffer
from omni_core.persistence import atomic_write_json
from omni_core.unlearning_fence import (canonical_sha256, marker_for, read_source_fence, require_brain_source_fence,
    require_snapshot_source_fence, reject_source)
from omni_core.unlearning_ledger import (PLACEHOLDER, prepare_redactions, apply_redactions, assert_native_selections_applied)
from omni_core.unlearning_ledger import record_learning_exclusions
from omni_core.unlearning_private import begin_private_operation, private_operation_request
from omni_core.unlearning_replay import learning_replay, parent_replay_floor
from omni_core.unlearning_sources import prepare_native_source_cleanup, apply_native_source_cleanup


def digest(text): return hashlib.sha256(text.encode()).hexdigest()


def policy(): return SimpleNamespace(require_disk=Mock(), reserve_ram=lambda *_args: nullcontext())


def fence_for(brain_id, *, selected=(), cutoff=None, state="complete"):
    value = {"format": "omni-unlearning-source-fence", "version": 1, "brainId": brain_id, "revision": 2,
        "statusRevision": 3, "operationId": "fixture-operation", "state": state, "chatConsent": "accepted",
        "selected": list(selected), "cutoffs": cutoff or {}, "selectionSha256": "", "hostClean": state == "complete",
        "nativeClean": state == "complete", "unknownReplayState": "unresolved", "createdAt": "2026-01-01T00:00:00Z", "updatedAt": "2026-01-01T00:00:00Z"}
    value["selectionSha256"] = canonical_sha256({key: value[key] for key in ("brainId", "revision", "selected", "cutoffs", "unknownReplayState")})
    return value


def message_selection(ledger, identifier, start, end, **options):
    payload = ledger.payload_by_id("message", identifier)
    raw = ledger._canonical(payload)
    return {"store": "native-message", "id": "message:" + identifier, "logicalId": "message:" + identifier,
        "sha256": digest(raw), "spans": [{"start": start, "end": end, "textSha256": digest(payload["content"][start:end]),
            **({"placeholder": options.pop("placeholder")} if "placeholder" in options else {})}], **options}


class RedactionFenceComponentTests(unittest.TestCase):
    def test_native_apply_uses_canonical_marker_and_retry_does_not_open_another_root(self):
        with tempfile.TemporaryDirectory(prefix="omni-source-apply-component-") as directory, patch.dict(os.environ, {"OMNI_UNLEARNING_SOURCE_FENCE_ROOT": directory}):
            class FixtureOwner: pass
            brain = FixtureOwner(); brain.brain_id = "fixture"; brain.resource_policy = policy()
            brain.engine_path = Path(directory) / "engine"; brain.engine_path.mkdir()
            brain.conversation = NeuralConversationLedger(brain.engine_path / "conversation.sqlite3", brain.brain_id)
            brain.replay = DurableReplayBuffer(brain.engine_path / "replay.sqlite3", brain.resource_policy)
            brain.parameter_checksum = Mock(return_value="a" * 64); brain.config = SimpleNamespace(max_seq_len=64)
            brain.unlearningSourceFence = None; brain.ingestion_checkpoints = {}; brain.connected_executions = None
            brain.accepted_chat_inputs = []; brain.completed_chat_turns = []
            brain.pending_chat_slow_learning = [{"jobId": "selected", "humanMessageId": "request", "inputSha256": digest("unlearn source"), "turnId": "request-turn"},
                {"jobId": "unrelated", "humanMessageId": "other", "inputSha256": digest("keep"), "turnId": "other-turn"}]
            try:
                brain.conversation.append("message", [{"id": "request", "role": "human", "turn_id": "request-turn", "content": "unlearn source"}])
                brain.replay.append(torch.tensor([1., 2.]))
                physical = brain.replay.checkpoint(); head = brain.conversation.summary()
                cutoffs = {"nativeConversation": {"headSequence": head["headSequence"], "headSha256": head["headSha256"], "suffixStartSequence": 1},
                    "nativeReplay": {"count": physical["count"], "maxSequence": physical["highWaterId"], "checkpointSha256": physical["contentSha256"]}}
                selected = message_selection(brain.conversation, "request", 0, len("unlearn source"), turnId="request-turn", collapseGroupId="suffix")
                plan = prepare_native_source_cleanup(brain, {"brainId": brain.brain_id, "requestId": "prepare", "operationId": "fixture-operation",
                    "selected": [selected], "cutoffs": cutoffs})
                self.assertEqual(brain.conversation.payload_by_id("message", "request")["content"], "unlearn source")
                fence = fence_for(brain.brain_id, selected=plan["selected"], cutoff=cutoffs, state="committing")
                fence["hostClean"] = True
                path = Path(directory) / "fixture.json"; atomic_write_json(path, fence)
                def canonical_clear(request_id):
                    atomic_write_json(brain.engine_path / "brain.json", {"unlearningSourceFence": brain.unlearningSourceFence})
                    return {"committed": True, "pagedCleanupPending": False}
                brain.start_fresh_attention = Mock(side_effect=canonical_clear)
                params = {"brainId": brain.brain_id, "requestId": "apply", "fenceSha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                with patch("omni_core.basic_learning.basic_operation_scope", return_value=nullcontext()), \
                        patch("omni_core.ultra_app_activity.native_activity_scope", return_value=nullcontext()):
                    applied = apply_native_source_cleanup(brain, params)
                self.assertTrue(applied["committed"])
                self.assertEqual(applied["pendingLearningRemoved"], 1)
                self.assertEqual([row["jobId"] for row in brain.pending_chat_slow_learning], ["unrelated"])
                self.assertEqual(brain.replay.checkpoint(), physical)
                self.assertEqual(brain.conversation.payload_by_id("message", "request")["content"], PLACEHOLDER)
                with patch("omni_core.basic_learning.basic_operation_scope", side_effect=AssertionError("must not open a fresh Root")):
                    retry = apply_native_source_cleanup(brain, params)
                self.assertEqual(retry["redactedRecords"], 0)
                brain.start_fresh_attention.assert_called_once_with("apply")
            finally: brain.conversation.close()

    def test_basic_and_ultra_marker_restore_assignments_round_trip_without_constructing_a_brain(self):
        from omni_core.basic_host_phase import BasicHostPhase, _FIELDS, _clone
        from omni_core.ultra_complete_state import _SOURCE_FIELDS, _copy
        marker = {"revision": 4, "selectionSha256": "a" * 64}
        root = Path(__file__).resolve().parents[2] / "engine/omni_core"
        self.assertIn("unlearningSourceFence", _FIELDS)
        self.assertIn("unlearningSourceFence", _SOURCE_FIELDS)
        source = SimpleNamespace(unlearningSourceFence=marker, decoder=SimpleNamespace())
        image = _clone(BasicHostPhase._field_values(SimpleNamespace(brain=source)))
        self.assertEqual(image["unlearningSourceFence"], marker)
        self.assertIsNot(image["unlearningSourceFence"], marker)
        for name in ("brain.py", "ultra_complete_state.py"):
            tree = ast.parse((root / name).read_text())
            assignment = next(node for node in ast.walk(tree) if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Attribute) and target.attr == "unlearningSourceFence" for target in node.targets)
                and "metadata.get" in ast.unparse(node.value))
            restored = SimpleNamespace()
            namespace = {"brain": restored, "metadata": {"unlearningSourceFence": marker}, "copy": copy, "_copy": _copy}
            exec(compile(ast.fix_missing_locations(ast.Module(body=[assignment], type_ignores=[])), name, "exec"), namespace)
            self.assertEqual(restored.unlearningSourceFence, marker)
            self.assertIsNot(restored.unlearningSourceFence, marker)

    def test_declared_marker_never_becomes_unfenced_legacy_when_private_policy_is_missing(self):
        marker = {"revision": 2, "selectionSha256": "a" * 64}
        with tempfile.TemporaryDirectory(prefix="omni-missing-private-policy-") as directory, patch.dict(os.environ, {"OMNI_UNLEARNING_SOURCE_FENCE_ROOT": directory}):
            with self.assertRaisesRegex(RuntimeError, "policy is missing"):
                require_snapshot_source_fence("copied-fixture", {"unlearningSourceFence": marker}, Path(directory))
        with patch.dict(os.environ, {"OMNI_UNLEARNING_SOURCE_FENCE_ROOT": ""}):
            with self.assertRaisesRegex(RuntimeError, "trusted installation policy root"):
                require_snapshot_source_fence("copied-fixture", {"unlearningSourceFence": marker})

    def test_eligibility_only_uncertain_row_keeps_exact_bytes_and_blocks_its_actual_turn(self):
        with tempfile.TemporaryDirectory(prefix="omni-eligibility-only-") as directory, patch.dict(os.environ, {"OMNI_UNLEARNING_SOURCE_FENCE_ROOT": directory}):
            ledger = NeuralConversationLedger(Path(directory) / "ledger.sqlite3", "fixture")
            try:
                ledger.append("message", [{"id": "one", "role": "human", "content": "uncertain mixed content", "turn_id": "old-turn"}])
                payload = ledger.payload_by_id("message", "one")
                raw = ledger._canonical(payload)
                row = {"store": "native-message", "id": "message:one", "logicalId": "message:one", "sha256": digest(raw),
                    "turnId": "old-turn", "eligibilityOnly": True, "suppress": True}
                prepared = prepare_redactions(ledger, [row])
                self.assertEqual(prepared[0]["selection"], row)
                self.assertNotIn("replacementSha256", prepared[0]["selection"])
                record_learning_exclusions(ledger, [row], revision=2)
                self.assertEqual(ledger._canonical(ledger.payload_by_id("message", "one")), raw)
                assert_native_selections_applied(ledger, [row])
                fence = fence_for("fixture", selected=[row]); atomic_write_json(Path(directory) / "fixture.json", fence)
                brain = SimpleNamespace(brain_id="fixture", unlearningSourceFence=marker_for(fence), resource_policy=policy(), conversation=ledger)
                with self.assertRaises(RuntimeError): reject_source(brain, turn_ids=("old-turn",))
                reject_source(brain, turn_ids=("new-unrelated-turn",))
                ledger.append("message", [{"id": "late", "role": "brain", "content": "late derivative", "turn_id": "old-turn"}])
                self.assertIsNone(ledger.payload_by_id("message", "late"))
                forged = {**row, "turnId": "other-turn"}
                with self.assertRaisesRegex(ValueError, "different originating turn"): prepare_redactions(ledger, [forged])
            finally: ledger.close()

    def test_declined_chat_cleanup_excludes_learning_without_retroactive_deletion_in_later_policy(self):
        with tempfile.TemporaryDirectory(prefix="omni-declined-source-") as directory:
            ledger = NeuralConversationLedger(Path(directory) / "ledger.sqlite3", "fixture")
            try:
                ledger.append("message", [{"id": "kept", "role": "human", "content": "kept by explicit choice"}])
                old = message_selection(ledger, "kept", 0, len("kept by explicit choice"))
                record_learning_exclusions(ledger, [old], revision=2, retained=True)
                assert_native_selections_applied(ledger, [old])
                ledger.append("message", [{"id": "new", "role": "human", "content": "remove this later"}])
                new = message_selection(ledger, "new", 0, len("remove this later"))
                approved = prepare_redactions(ledger, [new])[0]["selection"]
                apply_redactions(ledger, [approved], revision=4)
                assert_native_selections_applied(ledger, [old, approved])
                self.assertEqual(ledger.payload_by_id("message", "kept")["content"], "kept by explicit choice")
                self.assertEqual(ledger.payload_by_id("message", "new")["content"], PLACEHOLDER)
            finally: ledger.close()

    def test_unicode_spans_suffix_one_marker_and_original_hash_chain_survive_without_raw_payload(self):
        with tempfile.TemporaryDirectory(prefix="omni-redaction-component-") as directory:
            ledger = NeuralConversationLedger(Path(directory) / "ledger.sqlite3", "fixture")
            try:
                messages = [{"id": "one", "role": "human", "content": "unrelated é🧠 SECRET unrelated", "turn_id": "prior",
                    "self_report": "SECRET", "rawInput": {"text": "SECRET"}, "media": [{"path": "SECRET"}], "artifact": "SECRET"},
                    {"id": "two", "role": "human", "content": "unlearn SECRET", "turn_id": "request"},
                    {"id": "three", "role": "brain", "content": "operation SECRET output", "turn_id": "request"}]
                ledger.append("message", messages)
                head = ledger.summary()
                start = messages[0]["content"].index("SECRET")
                selected = [message_selection(ledger, "one", start, start + 6, collapseGroupId="relevant"),
                    message_selection(ledger, "two", 0, len(messages[1]["content"]), collapseGroupId="suffix"),
                    message_selection(ledger, "three", 0, len(messages[2]["content"]), placeholder=False, suppress=True, collapseGroupId="suffix")]
                cutoff = {"headSequence": head["headSequence"], "headSha256": head["headSha256"], "suffixStartSequence": 2}
                prepared = [plan["selection"] for plan in prepare_redactions(ledger, selected, cutoff=cutoff)]
                self.assertEqual(ledger.payload_by_id("message", "two")["content"], "unlearn SECRET")
                result = apply_redactions(ledger, prepared, revision=2, cutoff=cutoff)
                self.assertEqual(result["redactedRecords"], 3)
                self.assertEqual(result["suppressedRecords"], 1)
                self.assertEqual(ledger.integrity(), head)
                self.assertEqual(ledger.payload_by_id("message", "one")["content"], "unrelated é🧠 " + PLACEHOLDER + " unrelated")
                self.assertEqual(set(ledger.payload_by_id("message", "one")), {"id", "role", "turn_id", "content"})
                self.assertEqual(ledger.payload_by_id("message", "two")["content"], PLACEHOLDER)
                self.assertIsNone(ledger.payload_by_id("message", "three"))
                self.assertEqual(len(ledger.page()), 2)
                self.assertIsNone(ledger.entry_reference("message", "one"))
                ledger.backfill(messages, [])  # Old in-memory/backfill input cannot overwrite sanitized rows.
                self.assertNotIn("SECRET", ledger.payload_by_id("message", "one")["content"])
                assert_native_selections_applied(ledger, prepared)
                again = apply_redactions(ledger, prepared, revision=2, cutoff=cutoff)
                self.assertEqual(again["redactedRecords"], 0)
                self.assertNotIn(b"SECRET", Path(directory, "ledger.sqlite3").read_bytes())
            finally: ledger.close()

    def test_native_cas_refuses_wrong_span_hash_or_unapproved_replacement_before_mutating(self):
        with tempfile.TemporaryDirectory(prefix="omni-redaction-cas-") as directory:
            ledger = NeuralConversationLedger(Path(directory) / "ledger.sqlite3", "fixture")
            try:
                ledger.append("message", [{"id": "one", "role": "human", "content": "keep secret"}])
                selected = message_selection(ledger, "one", 5, 11)
                wrong = {**selected, "spans": [{**selected["spans"][0], "textSha256": "a" * 64}]}
                with self.assertRaises(RuntimeError): prepare_redactions(ledger, [wrong])
                planned = prepare_redactions(ledger, [selected])[0]["selection"]
                with self.assertRaisesRegex(RuntimeError, "approved replacement"):
                    apply_redactions(ledger, [{**planned, "replacementSha256": "b" * 64}], revision=2)
                with self.assertRaisesRegex(ValueError, "every exact replacement"):
                    apply_redactions(ledger, [selected], revision=2)
                self.assertEqual(ledger.payload_by_id("message", "one")["content"], "keep secret")
            finally: ledger.close()

    def test_complete_fence_filters_only_old_learning_view_while_new_sources_and_physical_rows_remain(self):
        with tempfile.TemporaryDirectory(prefix="omni-fence-replay-") as directory, patch.dict(os.environ, {"OMNI_UNLEARNING_SOURCE_FENCE_ROOT": directory}):
            class Brain: pass
            brain = Brain(); brain.brain_id = "fixture"; brain.resource_policy = policy()
            brain.conversation = NeuralConversationLedger(Path(directory) / "ledger.sqlite3", brain.brain_id)
            brain.replay = DurableReplayBuffer(Path(directory) / "replay.sqlite3", brain.resource_policy)
            try:
                brain.replay.append(torch.tensor([1., 2.]))
                original = brain.replay.checkpoint()
                cutoff = {"nativeReplay": {"maxSequence": original["highWaterId"], "count": original["count"], "checkpointSha256": original["contentSha256"]}}
                fence = fence_for(brain.brain_id, cutoff=cutoff)
                atomic_write_json(Path(directory) / "fixture.json", fence)
                brain.unlearningSourceFence = marker_for(fence)
                self.assertIsNotNone(require_brain_source_fence(brain))
                self.assertEqual(len(learning_replay(brain)), 0)
                brain.replay.append(torch.tensor([3., 4.]))
                self.assertEqual(len(brain.replay), 2)
                self.assertEqual(len(learning_replay(brain)), 1)
                self.assertEqual(learning_replay(brain)[0].tolist(), [3., 4.])
                brain.replay.verify_checkpoint(original)
                reject_source(brain, hashes=(digest("new unrelated user input"),))
                with self.assertRaisesRegex(RuntimeError, "unresolved source provenance"): parent_replay_floor(brain, "unknown-parent")
                with self.assertRaisesRegex(RuntimeError, "predates"):
                    require_snapshot_source_fence(brain.brain_id, {}, Path(directory))
            finally: brain.conversation.close()

    def test_pending_private_token_cannot_grant_evolution_load_or_old_owner_access(self):
        with tempfile.TemporaryDirectory(prefix="omni-fence-private-") as directory, patch.dict(os.environ, {"OMNI_UNLEARNING_SOURCE_FENCE_ROOT": directory}):
            class Brain: pass
            class Worker: pass
            brain = Brain(); brain.brain_id = "fixture"; brain.resource_policy = policy(); brain.engine_path = Path(directory) / "engine"
            brain.replay = DurableReplayBuffer(Path(directory) / "replay.sqlite3", brain.resource_policy)
            brain.unlearningSourceFence = None
            fence = fence_for(brain.brain_id, state="selecting")
            path = Path(directory) / "fixture.json"; atomic_write_json(path, fence)
            worker = Worker(); worker.brains = {brain.brain_id: brain}
            begun = begin_private_operation(worker, brain, fence["operationId"], hashlib.sha256(path.read_bytes()).hexdigest())
            token = begun["token"]
            with self.assertRaises(RuntimeError): require_brain_source_fence(brain)
            with private_operation_request(worker, token, "weight_program", {"brainId": brain.brain_id}):
                self.assertIsNotNone(require_brain_source_fence(brain))
                with self.assertRaises(RuntimeError): require_snapshot_source_fence(brain.brain_id, {}, brain.engine_path)
            for method in ("evolution_propose", "evolution_promote", "load", "chat", "train"):
                with self.subTest(method=method), self.assertRaises(RuntimeError):
                    with private_operation_request(worker, token, method, {"brainId": brain.brain_id}): pass
            fence["statusRevision"] += 1; atomic_write_json(path, fence)
            with private_operation_request(worker, token, "weight_program", {"brainId": brain.brain_id}): pass
            worker.brains[brain.brain_id] = Brain()
            with self.assertRaises(RuntimeError):
                with private_operation_request(worker, token, "weight_program", {"brainId": brain.brain_id}): pass


if __name__ == "__main__": unittest.main()
