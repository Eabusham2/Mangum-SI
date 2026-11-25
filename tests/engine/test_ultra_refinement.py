"""Actual tiny cortical topology candidates, never an app or trained brain."""
from __future__ import annotations

import copy
import hashlib
import importlib
import json
from pathlib import Path
import sys
import threading
import types
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "owned_ultra_refinement_fixture"
namespace = types.ModuleType(PACKAGE)
namespace.__path__ = [str(ROOT / "engine/omni_core")]
sys.modules[PACKAGE] = namespace
R = importlib.import_module(PACKAGE + ".ultra_refinement")
C = importlib.import_module(PACKAGE + ".ultra_cortex")
P = importlib.import_module(PACKAGE + ".ultra_connections")


class RefinementFixture:
    """A recorded source sequence and exact, independently identified contacts."""

    def __init__(self, *, signs=(1, -1), owner="cortex:refinement", sequence=None):
        self.region = C.UltraCorticalRegion(owner, 2, seed=13)
        zero = P.UltraConnectionMatrix.from_values(2, 2, (0, 0, 0, 0))
        self.region.replace_connections({key: zero for key in self.region.connections},
                                        expected_revision=self.region.revision)
        key = "IV", "II"
        matrix = self.region.connections[key]
        contacts = []
        for sign in signs:
            contact_id = matrix.parallel.next_id
            matrix = matrix.with_parallel_contact(0, 0, sign=sign, strength=1)
            contacts.append(R.UltraContactRemoval(*key, contact_id))
        self.region.replace_connections({key: matrix}, expected_revision=self.region.revision)
        self.removals = tuple(contacts)
        inputs = sequence or ((0.5, 0.0), (0.0, 0.5), (0.5, 0.5))
        self.source_bytes = {"retained:fixture": json.dumps(inputs, separators=(",", ":")).encode()}
        digest = hashlib.sha256(self.source_bytes["retained:fixture"]).hexdigest()
        self.probes = (R.UltraRetentionProbe("retained:fixture", digest, inputs),)
        self.closed = set(self.removals)
        self.covered = True

    def source_check(self, probe):
        source = self.source_bytes.get(probe.source_id)
        return source is not None and hashlib.sha256(source).hexdigest() == probe.source_sha256

    def closure_check(self, removal):
        return removal in self.closed

    def coverage_check(self, removals, probes):
        return self.covered and tuple(removals) == self.removals and tuple(probes) == self.probes

    def stage(self, **overrides):
        arguments = {"reason": "redundancy", "probes": self.probes, "source_check": self.source_check,
                     "closure_check": self.closure_check, "coverage_check": self.coverage_check}
        arguments.update(overrides)
        return R.stage_ultra_refinement(self.region, self.removals, **arguments)


class UltraRefinementTests(unittest.TestCase):
    def test_opposite_parallel_contacts_stage_without_mutating_canonical_state(self):
        fixture = RefinementFixture()
        before = fixture.region.capture()
        candidate = fixture.stage()
        self.assertEqual(fixture.region.capture(), before)
        receipt = candidate.receipt()
        self.assertEqual(receipt["owner"], fixture.region.owner_id)
        self.assertEqual(receipt["removedContacts"], (("IV", "II", 0), ("IV", "II", 1)))
        self.assertEqual(receipt["retainedCases"][0]["steps"], 3)
        self.assertFalse(receipt["allPossibleKnowledgeProven"])
        self.assertTrue(receipt["recoveryStateRetained"])
        self.assertNotEqual(receipt["beforeSha256"], receipt["afterSha256"])

    def test_promotion_preserves_independent_contact_identity_and_recovery_reverts_exact_state(self):
        fixture = RefinementFixture()
        before = fixture.region.capture()
        candidate = fixture.stage()
        recovery = candidate.recovery_state()
        self.assertEqual(recovery, before)
        recovery["owner"] = "detached:copy"
        self.assertEqual(candidate.recovery_state(), before)
        candidate.promote(fixture.region)
        matrix = fixture.region.connections["IV", "II"]
        self.assertEqual(len(matrix.parallel), 0)
        self.assertEqual(matrix.parallel.next_id, 2)
        self.assertNotEqual(fixture.region.capture(), before)
        promoted = fixture.region.capture()
        candidate.revert(fixture.region)
        restored = fixture.region.capture()
        self.assertEqual(restored["revision"], promoted["revision"] + 1)
        self.assertEqual(restored["topologyCommits"], before["topologyCommits"] + 2)
        comparable = copy.deepcopy(restored)
        for field in ("revision", "topologyCommits"):
            comparable[field] = before[field]
        self.assertEqual(comparable, before)

    def test_false_redundancy_is_rejected_even_when_short_probe_never_exercises_the_contact(self):
        fixture = RefinementFixture(signs=(1,), sequence=((0.5, 0.0),))
        before = fixture.region.capture()
        # The first synchronous boundary cannot yet route new IV activity to
        # II. Exact effective-projection equivalence must catch this anyway.
        with self.assertRaisesRegex(ValueError, "projection function"):
            fixture.stage()
        self.assertEqual(fixture.region.capture(), before)

    def test_retention_checks_all_roles_when_output_v_alone_is_unchanged(self):
        fixture = RefinementFixture(signs=(1,), sequence=((0.5, 0.0), (0.0, 0.0)))
        original, altered = fixture.region.fork(), fixture.region.fork()
        key = "IV", "II"
        altered.replace_connections({key: altered.connections[key].without_parallel_contact(0)},
                                    expected_revision=altered.revision)
        for incoming in fixture.probes[0].inputs:
            baseline = original.advance(incoming)
            changed = altered.advance(incoming)
        self.assertEqual(baseline.activity, changed.activity)
        self.assertNotEqual(baseline.roles[1], changed.roles[1])
        before = fixture.region.capture()
        for reason in ("interference", "allocation-pressure"):
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, "retained activity"):
                fixture.stage(reason=reason)
            self.assertEqual(fixture.region.capture(), before)

    def test_missing_required_source_dependency_and_coverage_evidence_is_refused(self):
        fixture = RefinementFixture()
        before = fixture.region.capture()
        cases = ({"probes": ()}, {"source_check": None}, {"closure_check": None},
                 {"coverage_check": None}, {"source_check": lambda _probe: False},
                 {"closure_check": lambda _contact: False},
                 {"coverage_check": lambda _contacts, _probes: False})
        for changed in cases:
            with self.subTest(changed=tuple(changed)), self.assertRaises(ValueError):
                fixture.stage(**changed)
            self.assertEqual(fixture.region.capture(), before)

    def test_truthy_nonboolean_evidence_is_not_a_confirmation(self):
        fixture = RefinementFixture()
        for argument, callback in (("source_check", lambda _probe: 1), ("closure_check", lambda _contact: "yes"),
                                   ("coverage_check", lambda _contacts, _probes: [True])):
            with self.subTest(check=argument), self.assertRaises(ValueError):
                fixture.stage(**{argument: callback})

    def test_source_dependency_and_coverage_are_rechecked_before_promotion(self):
        for kind in ("source", "dependency", "coverage"):
            with self.subTest(kind=kind):
                fixture = RefinementFixture()
                candidate = fixture.stage()
                before = fixture.region.capture()
                if kind == "source":
                    fixture.source_bytes["retained:fixture"] = b"source changed"
                elif kind == "dependency":
                    fixture.closed.clear()
                else:
                    fixture.covered = False
                with self.assertRaises(ValueError):
                    candidate.promote(fixture.region)
                self.assertEqual(fixture.region.capture(), before)

    def test_neural_work_performed_by_an_evidence_callback_is_not_overwritten(self):
        fixture = RefinementFixture()
        change = False
        committed = []
        def source_check(probe):
            nonlocal change
            if change:
                change = False
                fixture.region.advance([0.25, 0.5])
                committed.append(fixture.region.capture())
            return fixture.source_check(probe)
        candidate = fixture.stage(source_check=source_check)
        change = True
        with self.assertRaises(ValueError):
            candidate.promote(fixture.region)
        self.assertEqual(fixture.region.capture(), committed[0])

    def test_callback_corruption_of_candidate_bytes_is_rechecked_before_restore(self):
        fixture = RefinementFixture()
        pending = [None]
        def source_check(probe):
            if pending[0] is not None:
                # Inject a structurally valid but unproved learned projection.
                # The region's ordinary format validation alone would accept it.
                after = pending[0]._after
                matrix = P.UltraConnectionMatrix.from_snapshot(after["connections"]["VI>VI"])
                changed = matrix.apply_local_updates([P.UltraConnectionUpdate(0, 0, sign=1, strength=26)])
                after["connections"]["VI>VI"] = changed.snapshot()
            return fixture.source_check(probe)
        candidate = fixture.stage(source_check=source_check)
        before = fixture.region.capture()
        pending[0] = candidate
        with self.assertRaisesRegex(ValueError, "callback changed"):
            candidate.promote(fixture.region)
        self.assertEqual(fixture.region.capture(), before)

    def test_stale_parent_after_staging_and_new_work_after_promotion_are_preserved(self):
        fixture = RefinementFixture()
        candidate = fixture.stage()
        fixture.region.advance([0.25, 0.5])
        newer = fixture.region.capture()
        with self.assertRaisesRegex(ValueError, "stale"):
            candidate.promote(fixture.region)
        self.assertEqual(fixture.region.capture(), newer)
        fixture = RefinementFixture()
        candidate = fixture.stage()
        candidate.promote(fixture.region)
        fixture.region.advance([0.25, 0.5])
        newer = fixture.region.capture()
        with self.assertRaisesRegex(ValueError, "newer neural work"):
            candidate.revert(fixture.region)
        self.assertEqual(fixture.region.capture(), newer)

    def test_cancellation_before_or_mid_candidate_never_promotes_partially(self):
        fixture = RefinementFixture()
        before = fixture.region.capture()
        with self.assertRaises(InterruptedError):
            fixture.stage(cancelled=lambda: True)
        self.assertEqual(fixture.region.capture(), before)
        checks = 0
        def cancelled():
            nonlocal checks
            checks += 1
            return checks >= 3
        with self.assertRaises(InterruptedError):
            fixture.stage(cancelled=cancelled)
        self.assertEqual(checks, 3)
        self.assertEqual(fixture.region.capture(), before)

    def test_foreign_owner_cannot_be_promoted_or_reverted(self):
        fixture = RefinementFixture()
        candidate = fixture.stage()
        foreign = RefinementFixture(owner="cortex:foreign").region
        foreign_before = foreign.capture()
        for operation in (candidate.promote, candidate.revert):
            with self.assertRaises(ValueError):
                operation(foreign)
            self.assertEqual(foreign.capture(), foreign_before)

    def test_invalid_removal_probe_and_reason_inputs_do_not_mutate(self):
        fixture = RefinementFixture()
        before = fixture.region.capture()
        for arguments in ({"reason": "age"}, {"tolerance": float("inf")}, {"tolerance": -0.1},
                          {"probes": (object(),)}):
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                fixture.stage(**arguments)
            self.assertEqual(fixture.region.capture(), before)
        with self.assertRaises(ValueError):
            R.UltraContactRemoval("unknown", "II", 0)
        with self.assertRaises(ValueError):
            R.UltraContactRemoval("I", "II", True)
        with self.assertRaises(ValueError):
            R.UltraRetentionProbe("source", "bad digest", ((0.0,),))
        with self.assertRaises(ValueError):
            R.UltraRetentionProbe("source", "f" * 64, ((True,),))

    def test_contact_and_probe_closure_validation_prevents_unknown_or_duplicate_removals(self):
        fixture = RefinementFixture()
        before = fixture.region.capture()
        for removals in ((), fixture.removals * 2, (R.UltraContactRemoval("IV", "II", 99),)):
            with self.subTest(removals=removals), self.assertRaises(ValueError):
                R.stage_ultra_refinement(fixture.region, removals, reason="redundancy", probes=fixture.probes,
                    source_check=lambda _probe: True, closure_check=lambda _removal: True,
                    coverage_check=lambda _removals, _probes: True)
            self.assertEqual(fixture.region.capture(), before)

    def test_receipt_and_recovery_are_detached_from_candidate_authority(self):
        fixture = RefinementFixture()
        candidate = fixture.stage()
        receipt = candidate.receipt()
        receipt["removedContacts"] = ()
        receipt["retainedCases"][0]["steps"] = 999
        recovery = candidate.recovery_state()
        recovery["connections"]["IV>II"]["parallel"]["endpoints"] = b""
        self.assertEqual(len(candidate.receipt()["removedContacts"]), 2)
        self.assertEqual(candidate.receipt()["retainedCases"][0]["steps"], 3)
        candidate.promote(fixture.region)

    def test_public_candidate_metadata_cannot_rebind_the_staged_policy_or_evidence(self):
        for field, value in (("reason", "age"), ("reason", "interference"),
                             ("removals", ()), ("probes", ())):
            with self.subTest(field=field, value=value):
                fixture = RefinementFixture()
                candidate = fixture.stage()
                before = fixture.region.capture()
                try:
                    setattr(candidate, field, value)
                except (AttributeError, TypeError):
                    pass  # Immutable candidate metadata is the preferred boundary.
                else:
                    with self.assertRaises(ValueError):
                        candidate.promote(fixture.region)
                self.assertEqual(fixture.region.capture(), before)

    def test_concurrent_commit_after_last_capture_cannot_be_overwritten_by_promotion(self):
        fixture = RefinementFixture()
        candidate = fixture.stage()
        original_capture = fixture.region.capture
        captures, committed = 0, []
        def capture_with_interleaving():
            nonlocal captures
            snapshot = original_capture()
            captures += 1
            if captures == 2:
                worker = threading.Thread(target=lambda: (fixture.region.advance([0.3, 0.7]),
                                                          committed.append(original_capture())))
                worker.start()
                worker.join(timeout=3)
                self.assertFalse(worker.is_alive())
            return snapshot
        with patch.object(fixture.region, "capture", side_effect=capture_with_interleaving):
            with self.assertRaises(ValueError):
                candidate.promote(fixture.region)
        self.assertTrue(committed)
        self.assertEqual(fixture.region.capture(), committed[0])

    def test_concurrent_commit_after_rollback_capture_cannot_be_overwritten(self):
        fixture = RefinementFixture()
        candidate = fixture.stage()
        candidate.promote(fixture.region)
        original_capture = fixture.region.capture
        committed, interleaved = [], False
        def capture_with_interleaving():
            nonlocal interleaved
            snapshot = original_capture()
            if not interleaved:
                interleaved = True
                worker = threading.Thread(target=lambda: (fixture.region.advance([0.3, 0.7]),
                                                          committed.append(original_capture())))
                worker.start()
                worker.join(timeout=3)
                self.assertFalse(worker.is_alive())
            return snapshot
        with patch.object(fixture.region, "capture", side_effect=capture_with_interleaving):
            with self.assertRaises(ValueError):
                candidate.revert(fixture.region)
        self.assertTrue(committed)
        self.assertEqual(fixture.region.capture(), committed[0])


if __name__ == "__main__":
    unittest.main()
