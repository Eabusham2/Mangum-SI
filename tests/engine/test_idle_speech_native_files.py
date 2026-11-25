"""Real native Single parent + selected file-only idle preservation.

No model construction/load or cognition; the actual cursor and complete native
parent are the same tiny constructor-free owners used by the parent-CAS proof.
"""
import importlib
import unittest

import test_ultra_complete_idle_speech as F


P = importlib.import_module(F.P + ".ultra_private_parent")
REBIND = importlib.import_module(F.P + ".ultra_parent_rebind")
JSON = importlib.import_module(F.P + ".persistence")


class NativeIdleFileCases(unittest.TestCase):
    setUp = F.CompleteIdleSpeechCases.setUp
    cursor_and_continuation = F.CompleteIdleSpeechCases.cursor_and_continuation

    def test_actual_complete_parent_immutable_custody_preserves_selected_idle_files_and_refuses_identity_loss(self):
        cursor, continuation = self.cursor_and_continuation()
        record = F.I.save_idle_speech(self.brain, cursor, continuation)
        source = P._open_immutable_parent_source(self.case.engine, "actual-idle-source", policy=self.case.policy)
        try:
            entries = {name: (path, size, sha) for name, path, size, sha in source.snapshot_files()}
            selected = set(F.I.idle_speech_files(self.case.engine, record))
            self.assertTrue(selected)
            self.assertTrue(selected.issubset(entries))
            source.validate()
            target = self.case.engine.parent / "rebound-idle"
            with self.assertRaisesRegex(ValueError, "original-job provenance"):
                REBIND.stage_rebound_complete_parent(self.case.engine, target, "different-idle-owner", policy=self.case.policy)
            self.assertFalse(target.exists())
            self.assertEqual(F.fixture.C.canonical(JSON.read_json(self.case.engine / "brain.json")["ultra_idle_speech"]),
                F.fixture.C.canonical(record))
            source.validate()
        finally: source.close()

