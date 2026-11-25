"""Real packed owner geometry stages only; no brain/decoder construction."""
import importlib
from pathlib import Path
import tempfile
import unittest

from .test_ultra_torch_cortex import PACKAGE, torch, Ledger

G = importlib.import_module(PACKAGE + ".ultra_projection_geometry")
U = importlib.import_module(PACKAGE + ".ultra_torch")
C = importlib.import_module(PACKAGE + ".ultra_connections")
P = importlib.import_module(PACKAGE + ".ultra_paged_connections")


class UltraProjectionGeometryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="omni-ultra-projection-geometry-")
        self.addCleanup(self.temporary.cleanup)
        self.ledger = Ledger()
        self.pool = P.UltraPagePool(Path(self.temporary.name).resolve() / "pages", "geometry:pool",
            page_bytes=64, cache_bytes=256, resources=self.ledger.hooks())
        self.owners, self.readers = [], []
        self.addCleanup(self.cleanup)

    def cleanup(self):
        self.ledger.deny = self.ledger.release_failure = self.ledger.callback = None
        for owner in reversed(self.owners): owner.close()
        for reader in self.readers: reader.close()
        self.pool.retry_cleanup(); self.pool.close()
        self.assertFalse(self.ledger.held)

    def owner(self, *, paged=False):
        matrix = C.UltraConnectionMatrix.from_values(2, 2, [-1, 1, 1, 1], [26, 17, 20, 26], [2, 3, 4, 5])
        matrix = matrix.with_parallel_contact(0, 1, sign=1, strength=17, resistance=2)
        matrix = matrix.with_parallel_contact(1, 0, sign=-1, strength=26, resistance=3)
        bias = C.UltraConnectionMatrix.from_values(1, 2, [1, -1], [18, 23], [1, 2])
        if paged:
            matrix = P.UltraPagedConnectionMatrix.from_resident(self.pool, matrix)
            removed = matrix.without_parallel_contact(0)
            self.readers.append(matrix); matrix = removed
            bias = P.UltraPagedConnectionMatrix.from_resident(self.pool, bias)
            self.readers.extend((matrix, bias))
        owner = U.UltraTorchMatrixOwner("geometry:source:" + str(len(self.owners)), matrix, bias=bias,
            scale=.25, learning_rate=.2, resources=self.ledger.hooks(),
            paged_state_pool=self.pool if paged else None)
        self.owners.append(owner)
        owner.configure_packed_stability(enabled=True, strength=.025)
        owner.learn_from_gradient(torch.ones((1, 2)), torch.tensor([[-1., 1.]]), use_bias=True)
        return owner

    def exercise(self, paged):
        source = self.owner(paged=paged)
        before, identity = source.generation_signature(), source.matrix.identity()
        rng, global_before = torch.Generator(device="cpu").manual_seed(71), torch.get_rng_state().clone()
        with source._mutation("fixture-geometry-stage") as capability:
            target = G.prepare_projection_prefix(source, 3, 4, capability=capability, generator=rng, initialize_new=True)
        self.owners.append(target)
        self.assertEqual(source.generation_signature(), before)
        self.assertEqual(source.matrix.identity(), identity)
        self.assertEqual(target.matrix.shape, (3, 4)); self.assertEqual(target.bias_matrix.shape, (1, 3))
        self.assertEqual(target.revision, source.revision + 1)
        self.assertEqual(target.scale, source.scale); self.assertEqual(target.learning_rate, source.learning_rate)
        for row in range(2):
            for column in range(2):
                self.assertEqual(target.matrix.contact(row, column), source.matrix.contact(row, column))
                self.assertEqual(target._eligibility[row * 4 + column], source._eligibility[row * 2 + column])
            self.assertEqual(target._row_stability[row], source._row_stability[row])
            self.assertEqual(target.bias_matrix.contact(0, row), source.bias_matrix.contact(0, row))
            self.assertEqual(target._bias_eligibility[row], source._bias_eligibility[row])
        slots = source.matrix.parallel.slots if paged else len(source.matrix.parallel)
        self.assertEqual(target.matrix.parallel.next_id, source.matrix.parallel.next_id)
        if paged:
            self.assertEqual(tuple(target.matrix.parallel.iter_slot_bindings()), tuple(source.matrix.parallel.iter_slot_bindings()))
        else:
            self.assertEqual(tuple(target.matrix.parallel.iter_contacts()), tuple(source.matrix.parallel.iter_contacts()))
        for slot in range(slots): self.assertEqual(target._eligibility[12 + slot], source._eligibility[4 + slot])
        self.assertEqual(target._row_stability[2], 0)
        self.assertTrue(torch.equal(global_before, torch.get_rng_state()))

    def test_resident_growth_preserves_actual26_contacts_bias_history_and_credit(self): self.exercise(False)
    def test_paged_growth_preserves_permanent_tombstones_ids_and_compact_credit(self): self.exercise(True)

    def test_denied_complete_stage_never_allocates_or_consumes_the_private_generator(self):
        owner = self.owner()
        before = owner.generation_signature()
        rng = torch.Generator(device="cpu").manual_seed(71); state = rng.get_state().clone()
        self.ledger.deny = "geometry staging"
        with owner._mutation("fixture-denied-geometry") as capability:
            with self.assertRaises(Exception): G.prepare_projection_prefix(owner, 3, 4, capability=capability, generator=rng, initialize_new=True)
        self.assertEqual(owner.generation_signature(), before)
        self.assertTrue(torch.equal(rng.get_state(), state))

    def test_poststage_cleanup_failure_retains_the_unreturned_real_candidate_for_retry(self):
        owner = self.owner(paged=True); before = owner.generation_signature()
        self.ledger.release_failure = "geometry staging"
        with owner._mutation("fixture-geometry-cleanup") as capability:
            with self.assertRaises(Exception) as raised: G.prepare_projection_prefix(owner, 3, 4, capability=capability)
        retirement = raised.exception.retirement_owner
        self.assertEqual(owner.generation_signature(), before)
        self.ledger.release_failure = None
        retirement.close()

    def test_cancelled_geometry_candidate_keeps_old_authority_and_owns_every_staged_charge(self):
        owner = self.owner(paged=True); before = owner.generation_signature()
        calls = []
        def cancelled():
            calls.append(True)
            return len(calls) > 3
        with owner._mutation("fixture-geometry-cancel") as capability:
            with self.assertRaises(InterruptedError) as raised:
                G.prepare_projection_prefix(owner, 3, 4, capability=capability, cancelled=cancelled)
        retirement = getattr(raised.exception, "retirement_owner", None)
        if retirement is not None: retirement.close()
        self.assertEqual(owner.generation_signature(), before)


if __name__ == "__main__": unittest.main()
