"""Actual retained component save boundary beneath a future global parent."""
from __future__ import annotations
import importlib
import unittest

import test_ultra_complete_state as fixture

G = importlib.import_module(fixture.PACKAGE + ".ultra_complete_group")


class CompleteGroupCases(unittest.TestCase):
    def test_held_actual_family_capabilities_reuse_the_unchanged_canonical_checksum(self):
        case = fixture.CompleteStateCases(methodName="test_parent_metadata_tamper_is_rejected_independently_of_valid_child_pointers")
        case.setUp(); self.addCleanup(case.doCleanups)
        roots = (*[getattr(case.brain, name) for name in fixture.H.MODULE_NAMES], case.brain.memory)
        # Optional reserve is a preflight callback, not a retained lease.
        # Genuine bounded scratch is already leased by the actual owners.
        case.brain.parameter_checksum = lambda: fixture.F.ultra_native_checksum(roots)
        expected = case.brain.parameter_checksum()
        sources = importlib.import_module(fixture.PACKAGE + ".ultra_held_fingerprint")
        with G.UltraCompleteStateGroup((case.owner,)) as group:
            group.stage(case.owner)
            record = group.records[case.owner]
            held = sources.UltraHeldFingerprintSources((record["neuralBoundary"],), (record["memoryBoundary"],))
            actual = fixture.F.ultra_native_checksum(roots, _held_sources=held)
            self.assertEqual(actual, expected)
            self.assertTrue(group.validate())
        with self.assertRaises((ValueError, RuntimeError)): held.validate()

    def test_real_component_fences_receipts_and_host_sources_remain_held_until_global_scope_exits(self):
        case = fixture.CompleteStateCases(methodName="test_parent_metadata_tamper_is_rejected_independently_of_valid_child_pointers")
        case.setUp(); self.addCleanup(case.doCleanups)
        case.accepted_working()
        with G.UltraCompleteStateGroup((case.owner,)) as group:
            receipt = group.stage(case.owner)
            self.assertTrue(receipt["committed"])
            self.assertTrue(case.owner._busy)
            self.assertEqual(case.host.result.registry_domain.execution_status()["exclusiveKind"], "snapshot")
            self.assertIs(group.records[case.owner]["neuralBoundary"]._owner, case.owner.neural)
            self.assertTrue(group.validate())
            with self.assertRaisesRegex(RuntimeError, "publishing"): case.owner.save_checkpoint()
            case.brain.liquid_state.data.add_(1)
            with self.assertRaisesRegex(ValueError, "changed"): group.validate()
        self.assertFalse(case.owner._busy)
        self.assertIsNone(case.host.result.registry_domain.execution_status()["exclusiveKind"])
        with self.assertRaisesRegex(RuntimeError, "expired"): group.validate()


if __name__ == "__main__": unittest.main()
