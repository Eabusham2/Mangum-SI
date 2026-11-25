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
    def test_no_native_pack_installer_or_worker_route_remains(self):
        for path in (CORE / "brain.py", ROOT / "engine" / "worker.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            self.assertFalse(any(isinstance(node, ast.FunctionDef) and node.name == "install_modality_pack"
                                 for node in ast.walk(tree)))
        self.assertNotIn('"install_modality_pack"', (ROOT / "engine" / "worker.py").read_text())

    def test_checkpoint_and_core_pager_own_text_and_media_together(self):
        text = ast.unparse(method(CORE / "brain.py", "AdaptiveBrain", "_core_tensors"))
        for name in ("decoder", "memory_bridge", "idea_adapter", "liquid", "modalities"):
            self.assertIn("self." + name, text)
        constructor = ast.unparse(method(CORE / "brain.py", "AdaptiveBrain", "__init__"))
        self.assertIn("self.core_pager.bind_names", constructor)
        self.assertIn("('modalities.', self.modalities)", constructor)
        self.assertIn("ModalityHub(config)", constructor)

    def test_imagination_uses_own_memory_working_state_and_native_regions(self):
        idea = ast.unparse(method(CORE / "brain.py", "AdaptiveBrain", "_modality_idea"))
        for use in ("self.memory", "self.idea_adapter", "self._active_working_memory_vector", "self.liquid_state"):
            self.assertIn(use, idea)
        generated = ast.unparse(method(CORE / "brain.py", "AdaptiveBrain", "generate_modality"))
        self.assertIn("self._modality_idea(prompt, concept_ids)", generated)
        self.assertIn("self.modalities.generate(", generated)
        self.assertIn("self.modalities.generate_scaled(", generated)
        self.assertNotIn("installed_pack_id", generated)

    def test_connected_imagination_keeps_shared_exchange_and_every_region(self):
        generated = ast.unparse(method(CORE / "connected_regions.py", "ConnectedModalityHub", "_generate"))
        self.assertIn("self.connected_decoder.workspace_exchange(idea)", generated)
        self.assertIn("self.connected_decoder.regions", generated)
        self.assertIn("getattr(region.modalities, modality).generate", generated)
        self.assertIn("combined + value", generated)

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

    def test_old_provenance_is_retained_without_a_mutating_importer(self):
        source = (CORE / "brain.py").read_text(encoding="utf-8")
        self.assertIn('metadata.get("installed_modality_packs", [])', source)
        self.assertIn('"installed_modality_packs": self.installed_modality_packs', source)
        self.assertIn('"retained-native-state-unverified"', source)
        self.assertNotIn("self.installed_modality_packs.append(", source)


if __name__ == "__main__":
    unittest.main()
