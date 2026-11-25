"""No-model private receipt refusal; real CAS positive is a separate control."""
import unittest
from types import SimpleNamespace

from omni_core.chat_finalization_checkpoint import (UltraFinalizationCheckpointReceipt,
    prepare_finalization_checkpoint, stage_complete_finalization_checkpoint)


class CheckpointReceiptRefusalCases(unittest.TestCase):
    def test_json_boolean_or_foreign_constructor_cannot_issue_checkpoint_custody(self):
        for key in (None, True, {"committed": True}, object()):
            with self.subTest(key=type(key).__name__), self.assertRaisesRegex(ValueError, "actual Complete"):
                UltraFinalizationCheckpointReceipt(key, None, None, None)

    def test_copied_class_without_private_issuance_cannot_authorize_or_retry_cleanup(self):
        receipt = object.__new__(UltraFinalizationCheckpointReceipt)
        for operation in (lambda: receipt.require(object(), object()),
                lambda: receipt.require_prepared(object(), object()),
                lambda: receipt.require_abandon_prepared(object(), object()),
                lambda: receipt.require_committed_identity(object(), object()),
                lambda: receipt.require_ready(object(), object()),
                lambda: receipt.retired(object(), object()), receipt.resume_settlement):
            with self.assertRaisesRegex(ValueError, "issued"):
                operation()
        self.assertFalse(receipt.actual_commit_known)

    def test_caller_candidate_slot_cannot_stage_a_complete_parent(self):
        for candidate in (True, {"committed": True}, object.__new__(UltraFinalizationCheckpointReceipt)):
            owner = SimpleNamespace(_finalization_checkpoint_candidate=candidate)
            with self.subTest(candidate=type(candidate).__name__), self.assertRaisesRegex(ValueError, "foreign"):
                stage_complete_finalization_checkpoint(owner, {"pointer": {"revision": 1}})

    def test_unrelated_existing_sampling_path_gets_no_new_receipt_or_protocol_fields(self):
        publication = SimpleNamespace(cursor=object())
        before = dict(vars(publication))
        self.assertIsNone(prepare_finalization_checkpoint(publication, object()))
        self.assertEqual(vars(publication), before)


if __name__ == "__main__": unittest.main()
