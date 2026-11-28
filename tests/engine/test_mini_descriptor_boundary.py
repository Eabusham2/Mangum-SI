import copy
from contextlib import nullcontext
from pathlib import Path
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from omni_core.basic_native_architecture import basic_constructor_plan_from_shape
from omni_core.brain import AdaptiveBrain, _basic_constructor_guard
from omni_core.config import OmniConfig
from omni_core.full_merge import _require_same_merge_architecture, require_saved_full_merge_architecture
from omni_core.native_architecture import native_architecture_sha256, validate_native_architecture


def descriptor():
    shape = {"dModel": 32, "layers": 1, "feedForward": 64, "nHeads": 4,
             "vsaDimensions": 64, "routerNeurons": 24, "modalityChannels": 8,
             "imageSize": 8, "audioSamples": 64, "videoFrames": 2,
             "workingMemoryItems": 128, "workspaceLatents": 32,
             "vocabSize": 261, "liquidMode": "cfc", "maxSequenceLength": 256, "liquidSteps": 4}
    value = {"format": "omni-main-selected-native-architecture", "formatVersion": 8,
             "architecture": "OmniCortex", "architectureChoice": "mini", "hardwareTier": "micro",
             "externalPretrainedWeights": False, "runtimeProfile": "native-mini-littlebit-f16-v1",
             "qualityEvidence": "unmeasured-native-quality-deferred", "shape": shape,
             "sizing": {"referenceBitsPerWeightNumerator": 3, "referenceBitsPerWeightDenominator": 10,
                        "logicalWeightCount": 333687, "referenceBudgetBytes": 12513,
                        "packedCodeBytes": 9934, "scaleBytes": 24458, "codebookBytes": 0,
                        "artifactPayloadBytes": 34392, "trainingMasterBytes": 366720,
                        "minimumPeakTrainingWeightBytes": 401112},
             "constructorPlan": basic_constructor_plan_from_shape(shape)}
    value["sha256"] = native_architecture_sha256(value)
    return value


class MiniDescriptorBoundaryTests(unittest.TestCase):
    def test_fresh_recipe_validates_as_mini_but_not_as_a_basic_alias(self):
        mini = descriptor()
        self.assertEqual(validate_native_architecture(mini)["architectureChoice"], "mini")
        modified = copy.deepcopy(mini)
        modified["architectureChoice"] = "basic"
        modified["sha256"] = native_architecture_sha256(modified)
        with self.assertRaisesRegex(ValueError, "Mini"):
            validate_native_architecture(modified)

    def test_rehashed_recipe_cannot_forge_constructor_topology(self):
        changed = descriptor()
        changed["constructorPlan"]["owners"][0]["rows"] -= 1
        changed["sha256"] = native_architecture_sha256(changed)
        with self.assertRaisesRegex(ValueError, "constructor"):
            validate_native_architecture(changed)

    def test_rehashed_undercount_cannot_lower_training_cost(self):
        changed = descriptor()
        changed["sizing"]["trainingMasterBytes"] -= 4
        changed["sha256"] = native_architecture_sha256(changed)
        with self.assertRaisesRegex(ValueError, "inventory"):
            validate_native_architecture(changed)

    def test_rehashed_unknown_sizing_is_not_part_of_the_cross_language_format(self):
        changed = descriptor()
        changed["sizing"]["extraMemoryBytes"] = 1
        changed["sha256"] = native_architecture_sha256(changed)
        with self.assertRaisesRegex(ValueError, "inventory"):
            validate_native_architecture(changed)

    def test_unwired_runtime_cannot_fall_through_to_an_existing_brain(self):
        mini = descriptor()
        with self.assertRaisesRegex(ValueError, "Mini.*runtime"):
            OmniConfig.from_external({"hardwareTier": "micro"}, native_architecture=mini)
        with self.assertRaisesRegex(ValueError, "Mini.*runtime"):
            OmniConfig.from_external({"architectureChoice": "mini"})

        @_basic_constructor_guard
        def allocate(*args, **kwargs):
            self.fail("a known Mini format reached the existing brain allocator")

        for version in (8, 9):
            config = SimpleNamespace(native_architecture={"formatVersion": version})
            with self.assertRaisesRegex(ValueError, "Mini.*runtime"):
                allocate(None, "fixture", None, config)

    def test_merge_family_classification_uses_format_not_tier_label(self):
        basic = {"native_architecture": {"formatVersion": 6}}
        first = {"native_architecture": {"formatVersion": 8}, "architectureChoice": "basic"}
        other = {"nativeArchitecture": {"formatVersion": 9}}
        self.assertEqual(_require_same_merge_architecture([first, other]), "mini")
        with self.assertRaisesRegex(ValueError, "Mini"):
            _require_same_merge_architecture([first, basic])

    def test_saved_aliases_cannot_switch_mini_to_standard(self):
        for data in ({"architecture_choice": "mini"}, {"architectureChoice": "mini"},
                     {"nativeArchitecture": {"formatVersion": 8}}):
            with self.subTest(data=data), self.assertRaisesRegex(ValueError, "Mini.*runtime"):
                OmniConfig.from_dict(data)

    def test_unavailable_mini_metadata_is_rejected_before_legacy_candidate_recovery(self):
        saved = {"config": {"origin_kind": "ground-up", "native_architecture": {"formatVersion": 8}}}
        with patch("omni_core.brain.read_json", return_value=saved), \
             patch("omni_core.unlearning_fence.require_snapshot_source_fence"), \
             patch.object(AdaptiveBrain, "_recover_interrupted_candidates",
                          side_effect=AssertionError("legacy recovery reached")):
            with self.assertRaisesRegex(ValueError, "Mini.*runtime"):
                AdaptiveBrain._load_impl(Path("unused-metadata-fixture"))

    def test_mini_candidate_cannot_enter_legacy_restore(self):
        saved = {"brain_id": "fixture", "config": {"architectureChoice": "mini"}}
        with patch("omni_core.brain.read_json", return_value=saved), \
             patch("omni_core.unlearning_fence.require_snapshot_source_fence"):
            with self.assertRaisesRegex(ValueError, "Mini.*runtime"):
                AdaptiveBrain._restore_candidate_checkpoint(Path("unused-metadata-fixture"))

    def test_saved_mini_merge_cannot_reach_legacy_descriptor_processing(self):
        saved = {"brain_id": "fixture", "config": {"native_architecture": {"formatVersion": 9}}}
        with patch("omni_core.full_merge._full_merge_metadata", return_value=nullcontext((saved, "unused"))), \
             patch("omni_core.full_merge.validate_connected_descriptor", side_effect=AssertionError("legacy path")):
            with self.assertRaisesRegex(ValueError, "Mini.*runtime"):
                require_saved_full_merge_architecture(Path("unused-metadata-fixture"), "fixture")


if __name__ == "__main__":
    unittest.main()
