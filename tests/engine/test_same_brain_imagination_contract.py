"""Source/metadata only: no neural imports, model construction or generation."""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[2]
CORE = ROOT / "engine" / "omni_core"


def method(path, class_name, method_name):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    owner = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name)
    return next(node for node in owner.body if isinstance(node, ast.FunctionDef) and node.name == method_name)


def plain_function(node):
    node.decorator_list = []
    scope = {}
    tree = ast.Module(body=[ast.parse("from __future__ import annotations").body[0], node], type_ignores=[])
    exec(compile(ast.fix_missing_locations(tree), "same-brain-inert-contract", "exec"), scope)
    return scope[node.name]


class SameBrainImaginationContract(unittest.TestCase):
    def test_historical_pack_receipt_cannot_assert_current_learning(self):
        capabilities = plain_function(method(ROOT / "engine" / "worker.py", "Worker", "_trained_modality_capabilities"))
        brain = SimpleNamespace(config=SimpleNamespace(vision_enabled=True, image_enabled=True, audio_enabled=True, video_enabled=True),
                                modality_training={}, installed_modality_packs=[{"modalities": ["vision", "image", "audio", "video"]}])
        self.assertFalse(any(capabilities(brain).values()))
        brain.modality_training = {name: 1 for name in ("vision", "image", "audio", "video")}
        self.assertTrue(all(capabilities(brain).values()))

    def test_generation_metadata_has_no_pack_override_and_no_quality_claim(self):
        metadata = plain_function(method(CORE / "modalities.py", "ModalityHub", "_scaled_metadata"))
        plan = SimpleNamespace(modality="image", useful_floor_met=True, as_dict=lambda: {"synthetic": True})
        untrained = metadata(plan, training_steps=0, composition="inert")
        trained = metadata(plan, training_steps=1, composition="inert")
        self.assertFalse(untrained["trained"])
        self.assertTrue(trained["trained"])
        self.assertEqual(trained["trainingEvidence"], {"steps": 1, "owner": "same-brain-native-region"})
        self.assertFalse(trained["semanticQualityClaimed"])
        with self.assertRaises(TypeError):
            metadata(plan, training_steps=0, composition="inert", installed_pack_id="not-allowed")


if __name__ == "__main__":
    unittest.main()
