import json
import tempfile
import unittest
from pathlib import Path


from omni_core.brain import AdaptiveBrain
from omni_core.config import OmniConfig


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
ARCHITECTURE_PATH = (
    REPOSITORY_ROOT / "architecture" / "omnicortex-ground-up-v1.json"
)


class GroundUpArchitectureContractTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.brains = []

    def tearDown(self):
        for brain in self.brains:
            brain.events.close()
        self.temporary.cleanup()

    def make_brain(self, name, config):
        brain = AdaptiveBrain(name, self.root / name, config)
        self.brains.append(brain)
        return brain

    def test_public_profile_instantiates_the_canonical_native_parameter_count(self):
        architecture = json.loads(ARCHITECTURE_PATH.read_text("utf-8"))
        profile = architecture["profiles"]["micro"]
        items = int(profile["autoWorkingMemoryItems"])
        config = OmniConfig.from_external(
            {
                "hardwareTier": "micro",
                "workingMemoryMode": "auto",
                "workingMemorySlots": items,
                "device": "cpu",
            }
        )
        brain = self.make_brain("profile", config)
        workspace_latents = max(
            int(architecture["workspaceLatentRule"]["minimumLatents"]),
            items
            // int(
                architecture["workspaceLatentRule"][
                    "workingMemoryItemsPerLatent"
                ]
            ),
        )
        expected = int(profile["baseParametersExcludingWorkspaceLatents"]) + (
            workspace_latents * int(profile["dModel"])
        )

        self.assertEqual(config.origin_kind, "ground-up")
        self.assertFalse(hasattr(config, "foundation_model_id"))
        self.assertEqual(
            brain.parameter_accounting()["totalNeuralParameters"], expected
        )
        self.assertEqual(expected, 403_895)
        self.assertEqual(
            brain.parameter_accounting()["floatingTrainableParameters"], 0
        )
        self.assertEqual(
            brain.parameter_accounting()["packedTernaryParameters"], expected
        )

    def test_seeded_packed_weights_are_reproducible_but_not_imported(self):
        first = self.make_brain(
            "first",
            OmniConfig.micro(
                seed=317,
                origin_kind="ground-up",
            ),
        )
        second = self.make_brain(
            "second",
            OmniConfig.micro(
                seed=317,
                origin_kind="ground-up",
            ),
        )
        different = self.make_brain(
            "different",
            OmniConfig.micro(
                seed=318,
                origin_kind="ground-up",
            ),
        )

        self.assertEqual(first.parameter_checksum(), second.parameter_checksum())
        self.assertNotEqual(first.parameter_checksum(), different.parameter_checksum())
        audit = first.runtime_card()["ternary_audit"]
        self.assertEqual(audit["coverage"], 1.0)
        self.assertEqual(audit["violations"], [])
        self.assertEqual(audit["forwardPrecision"], "exact ternary {-1,0,+1}")
        self.assertTrue(set(audit["observedLevels"]).issubset({-1, 0, 1}))
        self.assertEqual(
            first.parameter_accounting()["floatingTrainableParameters"], 0
        )
        self.assertEqual(
            first.parameter_accounting()["packedTernaryParameters"],
            first.parameter_accounting()["mutableDenseParameters"],
        )

if __name__ == "__main__":
    unittest.main()
