"""One real tiny cortical/wave numeric check, not whole-brain qualification."""
from pathlib import Path
import unittest

import torch

from omni_core.ultra_connections import UltraConnectionMatrix
from omni_core.ultra_native_cortical_runtime import cortical_training_sequence
from omni_core.ultra_temporal import ResourceHooks
from omni_core.ultra_torch import UltraTorchMatrixOwner
from omni_core.ultra_torch_cortex import CORTICAL_ROLES, CONTROL_NAMES, UltraTorchCorticalRegion


BRANCHES = tuple(name for name in CONTROL_NAMES if name.startswith("branch"))


class _ComponentLedger:
    """Bound actual component grants; this is not an app/device-fit claim."""
    def __init__(self):
        self.held, self.serial, self.peak = {}, 0, 0

    def reserve(self, size, purpose):
        if type(size) is not int or size < 0 or size + sum(self.held.values()) > 16 * 1024 ** 2:
            raise AssertionError("tiny cortical component exceeded 16MiB: " + purpose)
        self.serial += 1
        self.held[self.serial] = size
        self.peak = max(self.peak, sum(self.held.values()))
        return self.serial

    def release(self, token):
        del self.held[token]


class UltraNativeBestPickLearningTests(unittest.TestCase):
    def test_actual_runtime_sequence_learns_branches_only_when_enabled(self):
        import omni_core.ultra_native_cortical_runtime as runtime
        self.assertEqual(Path(runtime.__file__).resolve(),
            Path(__file__).resolve().parents[2] / "engine/omni_core/ultra_native_cortical_runtime.py")
        self.assertEqual(len(BRANCHES), 6)
        original_rng = torch.get_rng_state().clone()
        original_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            for enabled in (False, True):
                with self.subTest(best_pick=enabled):
                    self._check_sequence(enabled)
            self.assertTrue(torch.equal(torch.get_rng_state(), original_rng))
        finally:
            torch.set_num_threads(original_threads)

    def _check_sequence(self, enabled):
        ledger = _ComponentLedger()
        hooks = ResourceHooks(ledger.reserve, ledger.release)
        owners, region, result, baseline = [], None, None, None
        loss = None
        try:
            projections = {}
            for source in CORTICAL_ROLES:
                for target in CORTICAL_ROLES:
                    matrix = UltraConnectionMatrix.from_values(1, 1, [1], [1])
                    owner = UltraTorchMatrixOwner("best-pick-component:" + source + ">" + target,
                        matrix, scale=.15, learning_rate=1., resources=hooks)
                    owners.append(owner)
                    projections[source, target] = owner
            region = UltraTorchCorticalRegion("best-pick-component", projections,
                resources=hooks, seed=7, best_pick_enabled=enabled)
            inputs = torch.tensor([[[.3], [.6], [-.2], [.1], [.4], [.2]]], dtype=torch.float64)
            feedback = torch.tensor([[[.4], [-.1], [.5], [.7], [.2], [.3]]], dtype=torch.float64)
            before = {name: (tuple(region.control_owner.codes["I"][name]),
                tuple(region.control_owner.remainders["I"][name])) for name in BRANCHES}
            # An unscoped/no-wave call must retain the ordinary sequence math,
            # including when this region is capable of Best Pick.
            with torch.no_grad():
                baseline = region.sequence(inputs, feedback=feedback)
                expected = baseline.output.clone()
                baseline.cursor.close()
                baseline.close()
                baseline = None
                result = cortical_training_sequence(region, inputs, None, feedback=feedback)
                self.assertTrue(torch.equal(result.output, expected))
                result.cursor.close()
                result.close()
                result = None
            with region.learning_wave() as wave:
                result = cortical_training_sequence(region, inputs, wave, feedback=feedback)
                if not enabled:
                    self.assertTrue(torch.equal(result.output.detach(), expected))
                loss = result.output.sum() * 4096.
                loss.backward()
                seen = {name for role, name in wave.seen if role == "I" and name in BRANCHES}
                if enabled:
                    self.assertEqual(seen, set(BRANCHES))
                    for name in BRANCHES:
                        row = CORTICAL_ROLES.index("I") * len(CONTROL_NAMES) + CONTROL_NAMES.index(name)
                        self.assertGreater(float(wave.gradients[row].abs().sum()), 0., name)
                else:
                    self.assertFalse(seen)
            self.assertTrue(wave.committed)
            after = {name: (tuple(region.control_owner.codes["I"][name]),
                tuple(region.control_owner.remainders["I"][name])) for name in BRANCHES}
            for name in BRANCHES:
                self.assertNotEqual(after[name], before[name], name) if enabled else self.assertEqual(after[name], before[name], name)
            print("BEST_PICK_COMPONENT", {"enabled": enabled, "learnedBranches": len(seen),
                "peakAdmittedBytes": ledger.peak}, flush=True)
        finally:
            loss = None
            for value in (result, baseline):
                if value is not None:
                    value.close()
            if region is not None:
                region.close()
            for owner in owners:
                owner.close()
        self.assertFalse(ledger.held, "actual component grants must all retire")


if __name__ == "__main__":
    unittest.main()
