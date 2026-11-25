"""Real tiny native codec/private-noise boundary, no brain/decoder ctor."""
import gc
import importlib
import unittest
from unittest.mock import patch

from . import test_ultra_native_regional as fixture

torch, RG = fixture.torch, fixture.RG
R = importlib.import_module(fixture.PACKAGE + ".ultra_evolution_random")
B = importlib.import_module(fixture.PACKAGE + ".brain")


class NativeEvolutionRandomTests(unittest.TestCase):
    setUp = fixture.RegionalNativeCases.setUp
    cleanup = fixture.RegionalNativeCases.cleanup
    host = fixture.RegionalNativeCases.host
    source = fixture.RegionalNativeCases.source
    brain = fixture.RegionalNativeCases.brain

    def test_paired_window_draws_are_private_sequential_and_independent_of_training_rng_frontier(self):
        with patch.object(B.AdaptiveBrain, "__init__", side_effect=AssertionError("brain constructor forbidden")), \
                patch.object(fixture.N.OmniDecoder, "__init__", side_effect=AssertionError("decoder constructor forbidden")):
            brain = self.brain()
        domain = brain._ultra_native_host.result.registry_domain
        process, original = torch.get_rng_state().clone(), domain.generator.get_state().clone()
        component, reference = brain.modalities.image, torch.zeros((1, 4))
        with torch.no_grad():
            with R.native_holdout_randomness(brain, 83):
                first = RG.native_media_random(component, reference)
                second = RG.native_media_random(component, reference)
            self.assertFalse(torch.equal(first, second))
            # A real owned training RNG draw does not change paired measurement
            # noise. The canonical frontier is NOT reset to obtain that result.
            torch.randn((7,), generator=domain.generator)
            advanced = domain.generator.get_state().clone()
            with R.native_holdout_randomness(brain, 83):
                repeated = RG.native_media_random(component, reference)
                integer = RG.native_media_random(component, reference, integer_high=5)
            self.assertTrue(torch.equal(first, repeated))
            self.assertTrue(bool(((integer >= 0) & (integer < 5)).all()))
            self.assertTrue(torch.equal(advanced, domain.generator.get_state()))
            with R.native_holdout_randomness(brain, 84):
                changed = RG.native_media_random(component, reference)
            self.assertFalse(torch.equal(first, changed))
        self.assertTrue(torch.equal(process, torch.get_rng_state()))
        self.assertFalse(torch.equal(original, domain.generator.get_state()))
        del first, second, repeated, integer, changed; gc.collect()

    def test_probe_rejects_grad_foreign_host_and_resource_callback_reentry_before_rng_draw(self):
        brain = self.brain()
        with self.assertRaisesRegex(RuntimeError, "read-only"):
            with R.native_holdout_randomness(brain, 2): pass
        component, reference, seen = brain.modalities.image, torch.zeros((1, 4)), []
        reserve = self.policy.reserve_ram
        def callback(size, purpose):
            if purpose == "Ultra private media probe RNG and activity":
                with self.assertRaisesRegex(RuntimeError, "busy"):
                    RG.native_media_random(component, reference)
                seen.append(True)
            return reserve(size, purpose)
        with torch.no_grad(), patch.object(self.policy, "reserve_ram", callback):
            with R.native_holdout_randomness(brain, 2):
                value = RG.native_media_random(component, reference)
        self.assertEqual(seen, [True])
        self.assertIsNone(R._ACTIVE.get())
        host, brain._ultra_native_host = brain._ultra_native_host, True
        try:
            with torch.no_grad(), self.assertRaisesRegex(ValueError, "actual open"):
                with R.native_holdout_randomness(brain, 2): pass
        finally: brain._ultra_native_host = host
        del value; gc.collect()


if __name__ == "__main__": unittest.main()
