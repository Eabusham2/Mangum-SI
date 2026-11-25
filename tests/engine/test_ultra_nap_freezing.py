"""Actual tiny Ultra projections/control components, not a brain run."""
import importlib
import unittest
from unittest.mock import patch

from .test_ultra_native_cortical_learning import G, N, UltraNativeCorticalLearningTests as Fixture
from .test_ultra_torch_cortex import PACKAGE, torch

T = importlib.import_module(PACKAGE + ".ultra_native_training")
L = importlib.import_module(PACKAGE + ".ultra_native_learning")


class UltraNapFreezingCases(unittest.TestCase):
    setUp = Fixture.setUp
    cleanup = Fixture.cleanup
    region = Fixture.region
    sequence = Fixture.sequence

    def root(self):
        backend_type = importlib.import_module(PACKAGE + ".ultra_native_construction").UltraNativeConstruction
        backend = backend_type("nap:ordinary-freeze-components", resources=self.ledger.hooks())
        self.addCleanup(backend.close)
        def construct():
            root = torch.nn.Module()
            root.cortices = torch.nn.ModuleList([backend.construct_cortical_region(1)])
            root.head = N.PackedAdaptiveBitLinear(1, 1, bias=False)
            return root
        result = backend.build(construct)
        self.addCleanup(result.close)
        root = result.module
        return root, tuple(root.cortices), root.head.owner

    def test_mode_publication_keeps_selected_native_contacts_frozen_and_input_adjoints_alive(self):
        root, regions, slow = self.root()
        old_modes = tuple((module, module.training) for module in root.modules())
        before = slow.get_extra_state()
        with patch.object(T, "claim_native_batch_options", return_value={
                "_native_training_mode": True, "_native_frozen_modules": tuple(root.head.modules())}):
            with N.packed_online_step((root,), max_scratch_synapses=100) as step:
                self.assertIs(type(step), G.UltraNativeLearningStep)
                self.assertFalse(root.head.training); self.assertFalse(slow.training)
                self.assertTrue(regions[0].training)
                source = torch.tensor([[[.3], [.4], [.2]]], dtype=torch.float64, requires_grad=True)
                hidden = root.head(source)
                result = self.sequence(regions[0], hidden, learning=G.current_cortical_learning(regions[0]))
                result.output.sum().backward()
                self.assertIsNotNone(source.grad)
                self.assertTrue(bool(torch.isfinite(source.grad).all()))
                self.assertEqual(next(entry for entry in step.inner.entries if entry.owner is slow).calls, 0)
        self.assertEqual(slow.get_extra_state(), before)
        self.assertTrue(all(module.training is mode for module, mode in old_modes))
        self.assertGreater(regions[0].control_owner.revision, 0)

    def test_frozen_collector_independently_refuses_derivative_and_restores_original(self):
        root, regions, slow = self.root()
        before = slow.get_extra_state()
        with self.assertRaisesRegex(RuntimeError, "frozen slow-memory"):
            with patch.object(T, "claim_native_batch_options", return_value={
                    "_native_training_mode": True, "_native_frozen_modules": tuple(root.head.modules())}):
                with N.packed_online_step((root,), max_scratch_synapses=100) as step:
                    entry = next(value for value in step.inner.entries if value.owner is slow)
                    step.inner.collect(entry, entry.snapshot, ((0, 0, torch.ones((1, 1))),))
        self.assertEqual(slow.get_extra_state(), before)


del Fixture

if __name__ == "__main__": unittest.main()
