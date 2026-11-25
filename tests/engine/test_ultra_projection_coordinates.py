"""Real bounded packed26 semantic stages, not a brain or decoder factory."""
import importlib
import unittest

from . import test_ultra_projection_geometry as prefix_fixture
from .test_ultra_torch_cortex import PACKAGE, torch

G = importlib.import_module(PACKAGE + ".ultra_projection_coordinates")
U = importlib.import_module(PACKAGE + ".ultra_torch")
C = importlib.import_module(PACKAGE + ".ultra_connections")
P = importlib.import_module(PACKAGE + ".ultra_paged_connections")


class SemanticProjectionGeometryTests(unittest.TestCase):
    setUp = prefix_fixture.UltraProjectionGeometryTests.setUp
    cleanup = prefix_fixture.UltraProjectionGeometryTests.cleanup

    def owner(self, *, paged=False):
        matrix = C.UltraConnectionMatrix.from_values(6, 2, [-1, 1] * 6, range(1, 13), range(12))
        for row, column in ((0, 1), (3, 0), (5, 1)):
            matrix = matrix.with_parallel_contact(row, column, sign=-1, strength=26, resistance=9)
        bias = C.UltraConnectionMatrix.from_values(1, 6, [1] * 6, range(18, 24), range(6))
        if paged:
            matrix = P.UltraPagedConnectionMatrix.from_resident(self.pool, matrix); self.readers.append(matrix)
            matrix = matrix.without_parallel_contact(1); self.readers.append(matrix)
            bias = P.UltraPagedConnectionMatrix.from_resident(self.pool, bias); self.readers.append(bias)
        owner = U.UltraTorchMatrixOwner("coordinate:source:" + str(len(self.owners)), matrix, bias=bias,
            scale=.2, learning_rate=.03, resources=self.ledger.hooks(), paged_state_pool=self.pool if paged else None)
        self.owners.append(owner)
        owner.configure_packed_stability(enabled=True, strength=.025)
        owner.learn_from_gradient(torch.tensor([[1., 2.]]), torch.tensor([[.1, .2, .3, .4, .5, .6]]), use_bias=True)
        return owner

    def stage(self, source, *, seed=71, rows=12, columns=4, row_segments=((0, 0, 2), (2, 4, 2), (4, 8, 2)),
            column_segments=((0, 0, 1), (1, 2, 1)), cancelled=None):
        rng = torch.Generator(device="cpu").manual_seed(seed)
        with source._mutation("actual-coordinate-fixture") as capability:
            target, proof = G.prepare_projection_coordinates(source, rows, columns, row_segments=row_segments,
                column_segments=column_segments, capability=capability, generator=rng, cancelled=cancelled)
        self.owners.append(target)
        return target, proof, rng

    def exercise(self, paged):
        source = self.owner(paged=paged)
        before, process = source.generation_signature(), torch.get_rng_state().clone()
        target, proof, _rng = self.stage(source)
        row_map, column_map = (0, 1, 4, 5, 8, 9), (0, 2)
        self.assertEqual(source.generation_signature(), before)
        self.assertEqual((target.matrix.shape, target.bias_matrix.shape), ((12, 4), (1, 12)))
        self.assertEqual(proof["copiedLogicalContacts"], 12)
        self.assertEqual(proof["initializedLogicalContacts"], 36)
        self.assertEqual(proof["unmappedParentLogicalContacts"], 0)
        self.assertFalse(proof["functionPreserved"])
        for old_row, row in enumerate(row_map):
            for old_column, column in enumerate(column_map):
                expected, actual = source.matrix.contact(old_row, old_column), target.matrix.contact(row, column)
                self.assertEqual((actual.sign, actual.strength, actual.resistance), (expected.sign, expected.strength, expected.resistance))
                self.assertEqual(target._eligibility[row * 4 + column], source._eligibility[old_row * 2 + old_column])
            expected, actual = source.bias_matrix.contact(0, old_row), target.bias_matrix.contact(0, row)
            self.assertEqual((actual.sign, actual.strength, actual.resistance), (expected.sign, expected.strength, expected.resistance))
            self.assertEqual(target._bias_eligibility[row], source._bias_eligibility[old_row])
            self.assertEqual(target._row_stability[row], source._row_stability[old_row])
        self.assertEqual(target.matrix.parallel.next_id, source.matrix.parallel.next_id)
        for contact in source.matrix.parallel.iter_contacts():
            actual = target.matrix.parallel.contact(contact.contact_id)
            self.assertEqual((actual.row, actual.column), (row_map[contact.row], column_map[contact.column]))
            self.assertEqual((actual.sign, actual.strength, actual.resistance), (contact.sign, contact.strength, contact.resistance))
        if paged:
            self.assertEqual(target.matrix.parallel.slots, source.matrix.parallel.slots)
            self.assertEqual([part[4] for part in target.matrix.parallel.iter_slot_bindings()], [part[4] for part in source.matrix.parallel.iter_slot_bindings()])
        again, proof_again, _ = self.stage(source)
        self.assertEqual(again.matrix.identity(), target.matrix.identity())
        self.assertEqual(proof_again, proof)
        self.assertTrue(torch.equal(process, torch.get_rng_state()))

    def test_actual_resident_segmented_qkv_bias_parallel_and_credit_are_copied_exactly(self): self.exercise(False)
    def test_actual_paged_segmented_qkv_keeps_tombstone_slots_and_independent_contact_ids(self): self.exercise(True)

    def test_narrowing_explicitly_accounts_unmapped_contacts_and_preserves_original_recovery_authority(self):
        source = self.owner(paged=True); before = source.generation_signature()
        target, proof, _ = self.stage(source, rows=2, columns=1, row_segments=((0, 0, 2),), column_segments=((1, 0, 1),))
        self.assertEqual(proof["unmappedParentLogicalContacts"], 10)
        self.assertEqual(proof["retainedParallelContacts"], 1)
        self.assertEqual(proof["unmappedParentParallelContacts"], len(source.matrix.parallel) - 1)
        self.assertEqual(target.matrix.parallel.next_id, source.matrix.parallel.next_id)
        self.assertEqual(tuple(part[1] for part in target.matrix.parallel.iter_slot_bindings()), tuple(part[1] for part in source.matrix.parallel.iter_slot_bindings()))
        self.assertEqual(tuple(part[4] for part in target.matrix.parallel.iter_slot_bindings()), (True, False, False))
        self.assertEqual(source.generation_signature(), before)
        self.assertEqual(source.matrix.parallel.contact(2).strength, 26)

    def test_cancelled_staging_restores_private_rng_and_leaves_canonical_source_unchanged(self):
        source = self.owner(paged=True); before = source.generation_signature()
        rng = torch.Generator(device="cpu").manual_seed(91); original_rng = rng.get_state().clone()
        calls = []
        def cancelled(): calls.append(True); return len(calls) > 3
        with source._mutation("actual-cancelled-coordinate-fixture") as capability:
            with self.assertRaises(InterruptedError) as raised:
                G.prepare_projection_coordinates(source, 12, 4, row_segments=((0, 0, 2), (2, 4, 2), (4, 8, 2)),
                    column_segments=((0, 0, 1), (1, 2, 1)), capability=capability, generator=rng, cancelled=cancelled)
        retirement = getattr(raised.exception, "retirement_owner", None)
        if retirement is not None: retirement.close()
        self.assertEqual(source.generation_signature(), before)
        self.assertTrue(torch.equal(rng.get_state(), original_rng))

    def test_pre_admission_and_recursive_mutation_refusal_keep_source_and_private_rng_intact(self):
        source = self.owner(); before = source.generation_signature()
        rng = torch.Generator(device="cpu").manual_seed(91); original_rng = rng.get_state().clone()
        self.ledger.deny = "coordinate plan"
        with source._mutation("actual-denied-coordinate-fixture") as capability:
            with self.assertRaises(Exception):
                G.prepare_projection_coordinates(source, 8, 4, row_segments=((0, 0, 6),), column_segments=((0, 0, 2),), capability=capability, generator=rng)
        self.ledger.deny = None
        errors = []
        def reenter(_purpose):
            try: source.configure_packed_stability(enabled=False, strength=0)
            except RuntimeError as error: errors.append(error)
        self.ledger.callback = reenter
        self.stage(source)
        self.ledger.callback = None
        self.assertTrue(errors); self.assertEqual(source.generation_signature(), before)
        self.assertTrue(torch.equal(rng.get_state(), original_rng))

    def test_new_normalization_and_padding_coordinates_use_real_source_initializers_without_rewriting_overlap(self):
        source = self.owner(); before = source.generation_signature()
        rng = torch.Generator(device="cpu").manual_seed(111)
        with source._mutation("constructor-level-coordinate-fixture") as capability:
            target, proof = G.prepare_projection_coordinates(source, 8, 4, row_segments=((0, 0, 6),),
                column_segments=((0, 0, 2),), capability=capability, generator=rng, initial_level=-1, zero_new_rows=(0,))
        self.owners.append(target)
        self.assertEqual(target.matrix.contact(0, 3).sign, 0)
        self.assertEqual((target.matrix.contact(7, 3).sign, target.matrix.contact(7, 3).strength), (-1, 1))
        self.assertEqual(target.matrix.contact(0, 1).strength, source.matrix.contact(0, 1).strength)
        self.assertEqual(proof["newCoordinateLevel"], -1)
        self.assertEqual(source.generation_signature(), before)

    def test_failed_paged_stage_cleanup_retains_unreturned_readers_without_closing_shared_source_pool(self):
        source = self.owner(paged=True); before = source.generation_signature()
        self.ledger.release_failure = "semantic geometry page table"
        with source._mutation("coordinate-shared-pool-cleanup") as capability:
            with self.assertRaises(Exception) as raised:
                G.prepare_projection_coordinates(source, 8, 4, row_segments=((0, 0, 6),),
                    column_segments=((0, 0, 2),), capability=capability, generator=torch.Generator().manual_seed(8))
        self.ledger.release_failure = None
        raised.exception.retirement_owner.close()
        self.assertFalse(self.pool._closed)
        self.assertEqual(source.generation_signature(), before)
        self.assertEqual(source.matrix.contact(5, 1).strength, 12)


if __name__ == "__main__": unittest.main()
