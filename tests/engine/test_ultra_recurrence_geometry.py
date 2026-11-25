"""Tiny actual sparse recurrence candidates; no brain/decoder creation."""
import importlib
from pathlib import Path
import tempfile
import unittest

from .test_ultra_torch_cortex import PACKAGE, torch, Ledger

G = importlib.import_module(PACKAGE + ".ultra_recurrence_geometry")
U = importlib.import_module(PACKAGE + ".ultra_spiking")
P = importlib.import_module(PACKAGE + ".ultra_paged_connections")


class UltraRecurrenceGeometryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="omni-ultra-recurrence-geometry-")
        self.addCleanup(self.temporary.cleanup)
        self.ledger = Ledger()
        self.pool = P.UltraPagePool(Path(self.temporary.name).resolve() / "pages", "recurrence-geometry:pool",
            page_bytes=64, cache_bytes=256, resources=self.ledger.hooks())
        self.owners = []
        self.addCleanup(self.cleanup)

    def cleanup(self):
        self.ledger.deny = self.ledger.release_failure = self.ledger.callback = None
        for owner in reversed(self.owners): owner.close()
        self.pool.retry_cleanup(); self.pool.close()
        self.assertFalse(self.ledger.held)

    def source(self, *, paged=False):
        source = U.UltraSTDPSynapses(2, 3, owner_id="recurrence:geometry", resources=self.ledger.hooks(),
            pool=self.pool if paged else None)
        self.owners.append(source)
        source.step(torch.tensor([1., 0.]), torch.zeros(3))
        source.step(torch.zeros(2), torch.tensor([0., 1., 0.]))
        state = source.capture()
        try:
            first = state["layers"][0]
            matrix = source._blocks[first["key"]].matrix.apply_local_updates([U.UltraConnectionUpdate(1, 0, 1, 26, 3)])
            first["matrix"] = matrix.snapshot()
            # Removed layer identities remain unavailable for reuse.
            state["nextLayers"] = ((0, 0, 11),)
            source.restore(state)
            if type(matrix) is P.UltraPagedConnectionMatrix: matrix.close()
        finally:
            source.release_capture(state)
        return source

    def exercise(self, paged):
        source = self.source(paged=paged)
        before = source.generation_signature()
        with source._learned_phase() as capability:
            target = G.prepare_recurrence_prefix(source, 4, 5, capability=capability)
        self.owners.append(target)
        self.assertEqual(source.generation_signature(), before)
        self.assertEqual((target.pre_neurons, target.post_neurons), (4, 5))
        self.assertEqual(tuple(target._blocks), tuple(source._blocks))
        self.assertEqual(target._next_layer, source._next_layer)
        self.assertEqual(target.mutation_revision, source.mutation_revision + 1)
        self.assertEqual(target._policy(), source._policy())
        for key, old in source._blocks.items():
            new = target._blocks[key]
            for row in range(new.matrix.rows):
                for column in range(new.matrix.columns):
                    if row < old.matrix.rows and column < old.matrix.columns:
                        self.assertEqual(new.matrix.contact(row, column), old.matrix.contact(row, column))
                        for name in old.controls:
                            self.assertEqual(new.controls[name][row * new.matrix.columns + column],
                                old.controls[name][row * old.matrix.columns + column])
                    else:
                        self.assertEqual(new.matrix.contact(row, column).weight, 0)
                        for control in new.controls.values(): self.assertEqual(control[row * new.matrix.columns + column], 0)
        self.assertTrue(torch.equal(target.pre_trace[:2], source.pre_trace))
        self.assertTrue(torch.equal(target.post_trace[:3], source.post_trace))
        self.assertFalse(bool(target.pre_trace[2:].any())); self.assertFalse(bool(target.post_trace[3:].any()))
        self.assertEqual(int(target.plasticity_events), int(source.plasticity_events))
        self.assertEqual(target.recurrent(torch.tensor([1., 0., 0., 0.])).tolist()[:3],
            source.recurrent(torch.tensor([1., 0.])).tolist())

    def test_resident_prefix_retains26_contacts_and_timing_controls(self): self.exercise(False)
    def test_same_pool_paged_prefix_retains_partial_edges_and_layer_epochs(self): self.exercise(True)

    def test_late_refusal_and_cancellation_keep_source_unchanged_and_cleanup_retryable(self):
        source = self.source(paged=True); before = source.generation_signature()
        self.ledger.deny = "resized recurrent block"
        with source._learned_phase() as capability:
            with self.assertRaises(Exception) as raised:
                G.prepare_recurrence_prefix(source, 4, 5, capability=capability)
        self.ledger.deny = None
        getattr(raised.exception, "retirement_owner").close()
        self.assertEqual(source.generation_signature(), before)
        calls = []
        def cancelled(): calls.append(True); return len(calls) > 2
        with source._learned_phase() as capability:
            with self.assertRaises(InterruptedError) as raised:
                G.prepare_recurrence_prefix(source, 4, 5, capability=capability, cancelled=cancelled)
        retirement = getattr(raised.exception, "retirement_owner", None)
        if retirement is not None: retirement.close()
        self.assertEqual(source.generation_signature(), before)

    def test_no_caller_boolean_or_unheld_source_phase_is_a_geometry_capability(self):
        source = self.source()
        with self.assertRaises(ValueError): G.prepare_recurrence_prefix(source, 4, 5, capability=True)


if __name__ == "__main__": unittest.main()
