"""Receipt/ledger recovery fixtures only; no AdaptiveBrain construction/forward."""
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str((Path(__file__).resolve().parents[2] / "engine")))
from worker import Worker, RpcFault
from omni_core.conversation_ledger import NeuralConversationLedger


class ReceivedInputRecoveryTests(unittest.TestCase):
    def setUp(self):
        # This fixture exercises the legacy receipt/SQLite recovery branch,
        # not a real Basic domain or its private cleanup association.
        basic_lookup = patch("omni_core.basic_native_factory.basic_brain_cleanup_domain", return_value=None)
        self.basic_lookup = basic_lookup.start()
        self.addCleanup(basic_lookup.stop)
        temporary = tempfile.TemporaryDirectory(prefix="omni-input-recovery-")
        self.addCleanup(temporary.cleanup)
        self.storage = Path(temporary.name) / "brain"
        self.engine = self.storage / "engine"
        self.engine.mkdir(parents=True)
        self.path = self.engine / "conversation.sqlite3"
        self.input = "actual received human fixture input"
        self.sha = hashlib.sha256(self.input.encode()).hexdigest()
        self.human = {"id": "admitted-human", "role": "human", "content": self.input, "turn_id": "turn",
            "created_at": "2026-09-30T12:00:00.000Z", "attention_epoch": 1, "input_accepted_before_reply": True}
        self.receipt = {"turnId": "turn", "inputSha256": self.sha, "humanMessageId": "admitted-human",
            "afterimageId": "a" * 64, "committed": True}
        ledger = NeuralConversationLedger(self.path, "brain")
        ledger.append("message", [{"id": "prior-human", "role": "human", "content": "prior", "created_at": "2026-09-30T11:00:00.000Z", "attention_epoch": 1}])
        self.prior = ledger.summary()
        ledger.append("message", [self.human])
        ledger.append("trace", [{"id": "input-trace", "kind": "chat-input-accepted", "inputAccepted": self.receipt,
            "created_at": self.human["created_at"], "attention_epoch": 1}])
        self.admitted = ledger.summary()
        ledger.append("message", [{"id": "unsaved-assistant", "role": "brain", "content": "actual fixture orphan, not committed", "created_at": self.human["created_at"], "attention_epoch": 1}])
        ledger.close()
        self.brain = SimpleNamespace(brain_id="brain", storage_path=self.storage, close=lambda: None)
        self.worker = Worker.__new__(Worker)
        self.worker.brains = {"brain": self.brain}
        self.worker._discard_inline_generations = lambda _brain: None

    def test_native_cleanup_custody_is_not_popped_closed_or_reloaded(self):
        """Control-boundary stub only, not an issued Basic Source/Brain."""
        self.basic_lookup.return_value = object()
        closed, discarded = [], []
        self.brain.close = lambda: closed.append(True)
        self.worker._discard_inline_generations = lambda _brain: discarded.append(True)
        with patch("worker.AdaptiveBrain.load") as load, patch(
                "omni_core.basic_failure_recovery.retain_basic_failed_operation", return_value=True) as retain:
            self.assertFalse(self.worker._restore_committed_brain_after_failed_chat(self.brain,
                prior_ledger_head=self.prior, turn_id="turn", input_sha256=self.sha))
            load.assert_not_called()
            retain.assert_called_once_with(self.brain)
        self.assertIs(self.worker.brains["brain"], self.brain)
        self.assertEqual(closed, [])
        self.assertEqual(discarded, [])

    def test_pending_standard_dispatch_is_not_popped_closed_or_reloaded(self):
        """Lookup stubs test dispatch only; no Standard Source/Brain is issued."""
        for capture_pending in (True, False):
            with self.subTest(capture_pending=capture_pending):
                closed, discarded = [], []
                self.brain.close = lambda: closed.append(True)
                self.worker._discard_inline_generations = lambda _brain: discarded.append(True)
                with patch("omni_core.standard_action_selection.pending_standard_action_selection",
                        return_value=object() if capture_pending else None), \
                        patch("omni_core.standard_action_outcome.pending_standard_observed_outcome",
                            return_value=None if capture_pending else object()), patch("worker.AdaptiveBrain.load") as load:
                    self.assertFalse(self.worker._restore_committed_brain_after_failed_chat(self.brain,
                        prior_ledger_head=self.prior, turn_id="turn", input_sha256=self.sha))
                    load.assert_not_called()
                self.assertIs(self.worker.brains["brain"], self.brain)
                self.assertEqual(closed, [])
                self.assertEqual(discarded, [])

    def test_basic_snapshot_dispatch_refuses_cleanup_failure_before_any_state_copy(self):
        """Negative dispatch only: JSON is not a valid model/Source fixture."""
        snapshot = self.engine / "snapshots" / "dispatch-data"
        snapshot.mkdir(parents=True)
        (snapshot / "brain.json").write_text(json.dumps({"brain_id": "brain",
            "config": {"native_architecture": {"formatVersion": 6}}}), encoding="utf-8")
        self.worker._require_pending_idle_output_settled = lambda _params: None
        self.worker._brain_id = lambda _params: "brain"
        self.worker._storage = lambda *_args: self.storage
        self.worker._owner_lease = lambda *_args: None
        events = []
        self.worker._discard_inline_generations = lambda _brain: events.append("discard")
        self.brain.close = lambda: events.append("close")
        def unresolved(_brain):
            events.append("retry")
            raise RuntimeError("inert original cleanup still pending")
        with patch("omni_core.basic_failure_recovery.retry_basic_failed_operation", side_effect=unresolved), \
                patch("worker.copy_substrate_snapshot") as substrate, patch("worker.copy_mutable_state_snapshot") as mutable:
            with self.assertRaisesRegex(RuntimeError, "original cleanup still pending"):
                self.worker.restore_snapshot({"snapshotPath": str(snapshot)}, None)
            substrate.assert_not_called(); mutable.assert_not_called()
        self.assertEqual(events, ["retry"])
        self.assertIs(self.worker.brains["brain"], self.brain)

    def test_basic_snapshot_dispatch_rejects_another_brain_before_retirement(self):
        """Malformed recovery DATA never reaches a source/owner installer."""
        snapshot = self.engine / "snapshots" / "foreign-data"
        snapshot.mkdir(parents=True)
        (snapshot / "brain.json").write_text(json.dumps({"brain_id": "other",
            "config": {"native_architecture": {"formatVersion": 6}}}), encoding="utf-8")
        self.worker._require_pending_idle_output_settled = lambda _params: None
        self.worker._brain_id = lambda _params: "brain"
        self.worker._storage = lambda *_args: self.storage
        with patch("omni_core.basic_failure_recovery.retry_basic_failed_operation") as retry, \
                patch("worker.copy_mutable_state_snapshot") as mutable:
            with self.assertRaisesRegex(RpcFault, "another brain"):
                self.worker.restore_snapshot({"snapshotPath": str(snapshot)}, None)
            retry.assert_not_called(); mutable.assert_not_called()
        self.assertIs(self.worker.brains["brain"], self.brain)

    def save(self, receipt):
        (self.engine / "brain.json").write_text(json.dumps({"brain_id": "brain", "completed_chat_turns": [],
            "accepted_chat_inputs": [receipt] if receipt else [], "conversation": self.admitted}), encoding="utf-8")

    def test_failure_after_admission_preserves_exact_human_and_committed_input_head_not_pre_turn_head(self):
        self.save(self.receipt)
        loaded = SimpleNamespace(brain_id="brain", receipt_reused=True)
        with patch("worker.AdaptiveBrain.load", return_value=loaded) as load:
            self.assertTrue(self.worker._restore_committed_brain_after_failed_chat(self.brain,
                prior_ledger_head=self.prior, turn_id="turn", input_sha256=self.sha))
            load.assert_called_once_with(self.storage, expected_brain_id="brain")
        ledger = NeuralConversationLedger(self.path, "brain")
        try:
            self.assertEqual(ledger.payload_by_id("message", "admitted-human"), self.human)
            self.assertIsNotNone(ledger.payload_by_id("message", "prior-human"))
            self.assertIsNone(ledger.payload_by_id("message", "unsaved-assistant"))
            self.assertEqual(ledger.summary()["headSha256"], self.admitted["headSha256"])
        finally: ledger.close()
        self.assertEqual(json.loads((self.engine / "brain.json").read_text())["accepted_chat_inputs"], [self.receipt])

    def test_no_durable_admission_drops_only_uncommitted_new_rows(self):
        self.save(None)
        with patch("worker.AdaptiveBrain.load", return_value=SimpleNamespace(brain_id="brain")):
            self.assertTrue(self.worker._restore_committed_brain_after_failed_chat(self.brain,
                prior_ledger_head=self.prior, turn_id="turn", input_sha256=self.sha))
        ledger = NeuralConversationLedger(self.path, "brain")
        try:
            self.assertIsNone(ledger.payload_by_id("message", "admitted-human"))
            self.assertEqual(ledger.summary()["headSha256"], self.prior["headSha256"])
        finally: ledger.close()

    def test_forged_receipt_for_a_different_human_never_loads_unverified_state(self):
        self.save({**self.receipt, "humanMessageId": "missing"})
        with patch("worker.AdaptiveBrain.load") as load:
            self.assertFalse(self.worker._restore_committed_brain_after_failed_chat(self.brain,
                prior_ledger_head=self.prior, turn_id="turn", input_sha256=self.sha))
            load.assert_not_called()
        self.assertNotIn("brain", self.worker.brains)


if __name__ == "__main__": unittest.main()
