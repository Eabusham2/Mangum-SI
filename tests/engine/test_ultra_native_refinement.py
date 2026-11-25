"""Actual tiny cortical owners; no brain/decoder constructor or corpus."""
from __future__ import annotations

from array import array
import hashlib
import importlib
from types import SimpleNamespace
import unittest

import torch

import test_ultra_cortical_construction as F

R = importlib.import_module(F.PACKAGE + ".ultra_native_refinement")
P = importlib.import_module(F.PACKAGE + ".ultra_refinement")
N = importlib.import_module(F.PACKAGE + ".ultra_native_cortical_runtime")
PG = importlib.import_module(F.PACKAGE + ".ultra_torch_paged_state")


class NativeRefinementCases(unittest.TestCase):
    setUp = F.CorticalConstructionCases.setUp
    cleanup = F.CorticalConstructionCases.cleanup
    backend = F.CorticalConstructionCases.backend
    build = F.CorticalConstructionCases.build
    pool = F.CorticalConstructionCases.pool
    setUpClass = classmethod(lambda cls: torch.set_num_threads(1))

    def region(self, *, paged=False):
        pool = self.pool() if paged else None
        backend = self.backend(page_pool=pool)
        result = self.build(backend, lambda: backend.construct_cortical_region(2))
        return result.module, result

    def contacts(self, region, *, credit=0, unequal=False):
        owner = region.projections["I_II"].owner
        matrix = owner.matrix.with_parallel_contacts((F.base.C.UltraContact(0, 1, 1, 2, 3),
            F.base.C.UltraContact(0, 1, -1, 1 if unequal else 2, 3)))
        snapshots, readers = [], []
        try:
            state = owner.get_extra_state(); snapshots.append(state)
            value = dict(state); value["matrix"] = matrix.snapshot(); snapshots.append(value["matrix"])
            if owner._paged_activity_state:
                credits = owner._eligibility.resized(PG.credit_count(matrix)); readers.append(credits)
                if credit:
                    staged = credits.candidate()
                    staged.set(4, credit)
                    changed = staged.finish(); readers.append(changed); credits = changed
                value["eligibility"] = credits.snapshot(); snapshots.append(value["eligibility"])
                value["eligibility_binding"] = PG.binding(matrix)
            else:
                values = array("h", owner._eligibility); values.extend((credit, 0))
                value["eligibility"] = F.base.U._credit_bytes(values)
            owner.set_extra_state(value)
        finally:
            R.release_snapshot_readers(snapshots)
            for reader in readers: reader.close()
            if paged := owner._paged_activity_state: matrix.close()
        return owner

    def evaluator(self, region):
        decoder = SimpleNamespace(_ultra_cortical_region=region, training=False)
        def evaluate(_source):
            with torch.no_grad():
                output = N.cortical_hidden(decoder, torch.tensor([[[1., 0.], [0., 1.]]]),
                    feedback=torch.tensor([[[0., 1.], [1., 0.]]]))
                output._ultra_cortical_cursor.close()
        return evaluate

    def stage(self, region, removals=None, **changes):
        source = R.UltraNativeRetentionSource("message:retained", hashlib.sha256(b"retained").hexdigest(),
            "empirical", hashlib.sha256(b"coverage").hexdigest())
        options = dict(reason="redundancy", probes=(source,), source_check=lambda _source: True,
            closure_check=lambda _contact: True, coverage_check=lambda _contacts, _sources: True,
            native_evaluator=self.evaluator(region))
        options.update(changes)
        return P.stage_ultra_refinement(region, R.discover_redundant_contacts(region) if removals is None else removals, **options)

    def test_actual_roles_and_feedback_are_probed_without_canonical_or_context_mutation(self):
        region, result = self.region()
        owner = self.contacts(region)
        before, owner_ids = region.signature(), tuple(map(id, result.owners))
        candidate = self.stage(region)
        self.addCleanup(candidate.close)
        self.assertEqual(region.signature(), before)
        self.assertEqual(tuple(map(id, result.owners)), owner_ids)
        self.assertEqual(len(owner.matrix.parallel), 2)
        self.assertEqual(len(candidate.changed.projections["I_II"].owner.matrix.parallel), 0)
        receipt = candidate.receipt()
        self.assertTrue(receipt["allSixRolesChecked"])
        self.assertEqual(receipt["empiricallyProbed"][0]["tokens"], 2)
        self.assertFalse(receipt["allPossibleKnowledgeProven"])
        self.assertFalse(receipt["futureLearningEquivalent"])

    def test_paged_contacts_keep_permanent_slots_next_id_and_credit_bindings(self):
        region, _result = self.region(paged=True)
        owner = self.contacts(region)
        candidate = self.stage(region); self.addCleanup(candidate.close)
        changed = candidate.changed.projections["I_II"].owner
        self.assertIs(changed.paged_state_pool, owner.paged_state_pool)
        self.assertEqual(changed.matrix.parallel.slots, owner.matrix.parallel.slots)
        self.assertEqual(changed.matrix.parallel.next_id, owner.matrix.parallel.next_id)
        self.assertEqual(len(changed._eligibility), len(owner._eligibility))
        self.assertEqual(changed._credit_binding, PG.binding(changed.matrix))

    def test_pending_credit_and_unequal_projection_cannot_be_pruned(self):
        region, _result = self.region()
        self.contacts(region, credit=7)
        self.assertEqual(R.discover_redundant_contacts(region), ())
        selected = (P.UltraContactRemoval("I", "II", 0), P.UltraContactRemoval("I", "II", 1))
        with self.assertRaisesRegex(ValueError, "pending local credit"): self.stage(region, selected)
        other, _result = self.region()
        self.contacts(other, unequal=True)
        with self.assertRaisesRegex(ValueError, "projection function"): self.stage(other, selected)

    def test_missing_actual_forward_evidence_cancellation_and_stale_source_refuse(self):
        region, _result = self.region()
        self.contacts(region)
        before = region.signature()
        with self.assertRaisesRegex(ValueError, "actual cortical boundary"):
            self.stage(region, native_evaluator=lambda _source: None)
        with self.assertRaises(InterruptedError): self.stage(region, cancelled=lambda: True)
        with self.assertRaisesRegex(ValueError, "source or coverage"):
            self.stage(region, source_check=lambda _source: False)
        self.assertEqual(region.signature(), before)

    def test_private_candidate_corruption_and_new_in_place_credit_are_detected(self):
        region, _result = self.region()
        owner = self.contacts(region)
        candidate = self.stage(region); self.addCleanup(candidate.close)
        changed = candidate.changed.projections["I_II"].owner
        changed._eligibility[0] = 2
        with self.assertRaisesRegex(ValueError, "candidate changed"): candidate.receipt()
        other = self.stage(region); self.addCleanup(other.close)
        owner._eligibility[0] = 3
        with self.assertRaisesRegex(ValueError, "stale"): other.check()


if __name__ == "__main__": unittest.main()
