"""Actual selected private source copies; no full brain/model constructor."""
from __future__ import annotations
import importlib
import json
import unittest
from unittest.mock import patch

import test_ultra_complete_state as fixture

P = importlib.import_module(fixture.PACKAGE + ".ultra_private_parent")


class PrivateParentCases(unittest.TestCase):
    def setUp(self):
        self.case = fixture.CompleteStateCases(methodName="test_parent_metadata_tamper_is_rejected_independently_of_valid_child_pointers")
        self.case.setUp(); self.addCleanup(self.case.doCleanups)
        self.case.accepted_working(); self.case.owner.save_checkpoint()

    def test_selected_parent_copy_preserves_actual_sources_rows_and_same_shared_policy_without_model(self):
        source = self.case.engine
        original = (source / "brain.json").read_bytes()
        (source / "unreferenced-test-attempt.txt").write_text("not an admitted source")
        with patch.object(fixture.H.UltraNativeBrainHost, "__init__", side_effect=AssertionError("model construction forbidden")):
            private = P.stage_private_parent_source(source, self.case.root / "private-parent", "left", policy=self.case.policy)
        self.addCleanup(private.close)
        self.assertTrue(private.validate())
        self.assertIs(private.policy, self.case.policy)
        self.assertEqual(private.source_engine, source)
        self.assertEqual(private.parent_id, self.case.brain.brain_id)
        self.assertEqual((private.engine / "brain.json").read_bytes(), original)
        self.assertFalse((private.engine / "unreferenced-test-attempt.txt").exists())
        self.assertEqual((source / "brain.json").read_bytes(), original)
        self.assertEqual(private.metadata["nativeIdentity"], json.loads(original)["nativeIdentity"])
        ledger = fixture.CONVERSATION.NeuralConversationLedger(private.engine / "conversation.sqlite3", private.parent_id)
        try: self.assertEqual(ledger.integrity(), self.case.brain.conversation.summary())
        finally: ledger.close()
        with self.assertRaisesRegex(ValueError, "active staged"): private.require_loader(private.storage_path, private.metadata)
        with self.assertRaisesRegex(ValueError, "actual restored"): _ = private.host
        private.metadata["brain_id"] = "forged"
        with self.assertRaisesRegex(ValueError, "mutated"): private.validate()

    def test_late_original_mutation_rejects_before_source_transfer(self):
        private = P.stage_private_parent_source(self.case.engine, self.case.root / "private-parent", "left", policy=self.case.policy)
        self.addCleanup(private.close)
        path = self.case.engine / "brain.json"; path.write_bytes(path.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "seal|changed"): private.validate()
        self.assertFalse(private._transferred)
        with self.assertRaises(ValueError): P.UltraPrivateParentSource(object(), None, {}, None, "x", "left")


if __name__ == "__main__": unittest.main()
