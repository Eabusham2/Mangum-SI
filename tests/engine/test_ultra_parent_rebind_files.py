"""Actual owned file/CAS guards for native staging, no neural forest."""
from __future__ import annotations

import importlib
import unittest

import test_ultra_sqlite_state as fixture

R = importlib.import_module(fixture.activity.PACKAGE + ".ultra_parent_rebind")


class RebindFileCases(unittest.TestCase):
    def setUp(self):
        self.fixture = fixture.SqliteCases(methodName="test_allocated_gaps_do_not_get_renumbered")
        self.fixture.setUp(); self.addCleanup(self.fixture.doCleanups)
        self.source, self.destination = self.fixture.root / "source-engine", self.fixture.root / "staged-engine"
        self.source.mkdir(); self.destination.mkdir()
        self.stage = R._Stage(self.source, self.destination, self.fixture.policy)
        self.addCleanup(self.stage.close)

    def test_late_target_write_cannot_publish_over_original_owned_byte_seal(self):
        self.stage.write("state/payload.bin", b"original immutable bytes")
        self.stage.validate_sources()
        (self.destination / "state/payload.bin").write_bytes(b"changed untrusted bytes!")
        with self.assertRaisesRegex(ValueError, "seal"):
            self.stage.validate_sources()

    def test_copy_guard_retains_both_source_and_target_closure_without_links(self):
        original = self.source / "candidate.bin"; original.write_bytes(b"source bytes")
        self.stage.copy(original, "candidate.bin")
        self.stage.validate_sources()
        original.write_bytes(b"mutate bytes")
        with self.assertRaisesRegex(ValueError, "seal"):
            self.stage.validate_sources()

    def test_invalid_optional_name_refuses_before_creating_any_fresh_stage(self):
        target = self.fixture.root / "must-stay-absent"
        for value in ("x" * 121, "", " \t", "new\x00brain", 7):
            with self.subTest(value=value), self.assertRaises(ValueError):
                R.stage_rebound_complete_parent(self.source, target, "new-brain", policy=self.fixture.policy, new_brain_name=value)
        self.assertFalse(target.exists())

    def test_faulted_cleanup_keeps_strong_owner_until_one_explicit_retry_succeeds(self):
        class Retiree:
            refused = False
            def release(self):
                if not self.refused:
                    self.refused = True
                    raise OSError("fixture resource release refused")
        self.stage.retain(Retiree())
        with self.assertRaisesRegex(OSError, "release refused"):
            R._close_stage(self.stage)
        self.assertIs(R._RETIREMENTS[str(self.destination)], self.stage)
        R.retry_stage_retirements()
        self.assertNotIn(str(self.destination), R._RETIREMENTS)


if __name__ == "__main__": unittest.main()
