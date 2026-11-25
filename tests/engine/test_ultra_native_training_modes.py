"""Owned pre-capture modes on tiny native source methods, no brain ctor/load."""
from __future__ import annotations

import unittest
from unittest.mock import patch

from .test_ultra_native_training import UltraNativeTrainingTests as Fixture, T, torch


class UltraNativeTrainingModeTests(unittest.TestCase):
    setUp, cleanup, host = Fixture.setUp, Fixture.cleanup, Fixture.host
    source, brain = Fixture.source, Fixture.brain

    @staticmethod
    def modes(brain):
        modules = {id(module): module for root in brain._trainable_modules() for module in root.modules()}
        return tuple((module, module.training) for module in modules.values())

    def test_eval_modes_become_train_before_journal_and_restore_after_real_backward(self):
        brain = self.brain()
        for root in brain._trainable_modules(): root.eval()
        before = self.modes(brain)
        with T.native_training_batch(brain) as step:
            self.assertTrue(all(module.training for module, _mode in before))
            self.assertTrue(all(entry.owner.training for entry in step.inner.entries))
            value = brain.memory_bridge(torch.ones(1, 16))
            value.sum().backward()
            del value
        self.assertEqual(self.modes(brain), before)

    def test_loss_refusal_restores_original_mixed_modes_with_prepared_neural_recovery(self):
        brain = self.brain()
        brain.decoder.eval()
        before = self.modes(brain)
        with self.assertRaisesRegex(ValueError, "inert loss refused"):
            with T.native_training_batch(brain):
                self.assertTrue(all(module.training for module, _mode in before))
                brain.router.population.step(torch.ones(2))
                raise ValueError("inert loss refused")
        self.assertEqual(self.modes(brain), before)

    def test_mode_admission_callback_cannot_partially_reconfigure_native_tree(self):
        brain = self.brain()
        before, observed = self.modes(brain), []
        original = self.policy.reserve_ram
        def reserve(size, purpose):
            if "training-mode metadata" in purpose:
                with self.assertRaises(RuntimeError): brain.decoder.train(False)
                observed.append(True)
            return original(size, purpose)
        with patch.object(self.policy, "reserve_ram", reserve):
            with self.assertRaisesRegex(RuntimeError, "changed during mode admission"):
                with T.native_training_batch(brain):
                    self.fail("mode-corrupted source cannot reach forward")
        self.assertTrue(observed)
        self.assertEqual(self.modes(brain), before)


del Fixture

if __name__ == "__main__": unittest.main()
