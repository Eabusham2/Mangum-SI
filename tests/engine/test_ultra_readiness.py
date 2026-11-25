"""Pure gated configuration/profile fixtures; never constructs a brain/model."""
import importlib
import json
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "ultra_readiness_contract"
module = types.ModuleType(PACKAGE); module.__path__ = [str(ROOT / "engine/omni_core")]; sys.modules[PACKAGE] = module
R = importlib.import_module(PACKAGE + ".ultra_readiness")
C = importlib.import_module(PACKAGE + ".config")
A = importlib.import_module(PACKAGE + ".ultra_native_architecture")


class ReadinessCases(unittest.TestCase):
    def test_enabled_source_still_requires_trusted_layout_not_caller_acceptance(self):
        self.assertTrue(R.ultra_workstation_public_ready())
        status = R.ultra_workstation_readiness()
        self.assertEqual(status["requiredMechanisms"], 23); self.assertIs(status["automaticRecommendation"], False)
        self.assertEqual(status["acceptedMechanisms"], 0); self.assertFalse(status["crossCuttingAccepted"])
        with self.assertRaises(TypeError): status["publicAvailability"] = "available"
        for raw in ({"hardwareTier": "ultra-workstation", "ready": True}, {"hardwareTier": "ultra-workstation", "ultraReadiness": {"publicAvailability": "available"}}):
            with self.assertRaisesRegex(ValueError, "trusted native26"): C.OmniConfig.from_external(raw)
        with self.assertRaisesRegex(ValueError, "exact main-selected native26"): C.OmniConfig.from_dict({"hardware_tier": "ultra-workstation"})
    def test_original_four_external_profile_defaults_are_unchanged(self):
        expected = {"micro": (32, 1, 96, 128, 24, 256, 128, 1, 8), "personal": (64, 2, 192, 256, 64, 1024, 256, 2, 4),
            "gpu": (96, 4, 288, 384, 96, 2048, 512, 2, 8), "workstation": (128, 6, 384, 512, 128, 4096, 1024, 1, 16)}
        for tier, values in expected.items():
            config = C.OmniConfig.from_external({"hardwareTier": tier})
            actual = tuple(getattr(config, key) for key in ("d_model", "n_layers", "d_ff", "vsa_dim", "router_neurons", "max_seq_len", "working_memory_slots", "train_batch_size", "gradient_accumulation"))
            self.assertEqual(actual, values); self.assertFalse(config.best_work_enabled)
            self.assertNotIn("ultra_readiness", config.to_dict())
    def test_controlled_config_only_fixture_uses_exact_descriptor3_and_best_pick_default(self):
        shape = json.loads((ROOT / "tests/fixtures/ultra/native-architecture-v3.json").read_text())[0]["shape"]
        descriptor = A.make_ultra_native_architecture(shape, {"baselineContextTokens": 16384})
        with patch.object(R, "require_ultra_workstation_ready", return_value=None):
            config = C.OmniConfig.from_external({"hardwareTier": "ultra-workstation"}, native_architecture=descriptor)
            self.assertEqual(config.hardware_tier, "ultra-workstation"); self.assertTrue(config.best_work_enabled)
            self.assertEqual(config.d_model, shape["dModel"]); self.assertEqual(config.n_layers, shape["layers"])
            self.assertEqual(config.native_architecture, descriptor)
            self.assertFalse(C.OmniConfig.from_external({"hardwareTier": "ultra-workstation", "bestWorkEnabled": False}, native_architecture=descriptor).best_work_enabled)
            with self.assertRaisesRegex(ValueError, "trusted native26"): C.OmniConfig.from_external({"hardwareTier": "ultra-workstation"})
        config.validate()
        self.assertNotIn("torch", sys.modules)


if __name__ == "__main__": unittest.main()
