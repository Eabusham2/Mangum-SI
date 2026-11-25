"""Real config-source comparisons; no neural imports or brain construction.

The config class is executed intact after removing its one top-level relative
native-descriptor import. These cases do not supply native descriptors or
device settings, and therefore never execute the conditional runtime imports.
This proves config preservation only, not generation/learning equivalence.
"""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import sys
import types
import unittest

ROOT = Path(__file__).resolve().parents[2]
BASELINE = json.loads((ROOT / "tests/fixtures/ultra/legacy-config-baseline.json").read_text())


def config_source():
    path = ROOT / "engine/omni_core/config.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    removed = [node for node in tree.body if isinstance(node, ast.ImportFrom) and node.level]
    if len(removed) != 1 or removed[0].module != "native_architecture":
        raise AssertionError("review the constructor-free config fixture's dependencies")
    tree.body = [node for node in tree.body if node not in removed]
    module = types.ModuleType("ultra_legacy_config_source")
    previous = sys.modules.get(module.__name__)
    sys.modules[module.__name__] = module
    try:
        exec(compile(tree, str(path), "exec"), module.__dict__)
    finally:
        if previous is None:
            del sys.modules[module.__name__]
        else:
            sys.modules[module.__name__] = previous
    return module.OmniConfig


class UltraLegacyConfigurationBaselineTests(unittest.TestCase):
    def test_all_four_tiers_match_complete_pre_ultra_configurations(self):
        config_type = config_source()
        for tier, cases in BASELINE["tiers"].items():
            for case in cases:
                with self.subTest(tier=tier, extended=case["extended"]):
                    config = config_type.from_external({
                        "hardwareTier": tier,
                        "extendedWorkingMemory": case["extended"],
                    })
                    payload = json.dumps(config.to_dict(), sort_keys=True,
                                         separators=(",", ":"), allow_nan=False).encode()
                    self.assertEqual(hashlib.sha256(payload).hexdigest(), case["configSha256"])
                    # Geometry/config bytes remain the historical baseline;
                    # the later accepted reform explicitly removes its old
                    # tier-dependent response budgets.
                    self.assertEqual([config.generation_token_budget(d) for d in (0, .5, 1)], [None] * 3)
                    self.assertFalse(config.best_work_enabled)

    def test_standard_round_trip_does_not_add_ultra_state_or_flags(self):
        config_type = config_source()
        for tier in BASELINE["tiers"]:
            with self.subTest(tier=tier):
                payload = config_type.from_external({"hardwareTier": tier}).to_dict()
                self.assertEqual(config_type.from_dict(payload).to_dict(), payload)
                self.assertFalse(any("ultra" in name.lower() for name in payload))

    def test_original_tier_geometry_manifest_has_not_changed(self):
        relative = "architecture/omnicortex-ground-up-v1.json"
        self.assertEqual(hashlib.sha256((ROOT / relative).read_bytes()).hexdigest(),
                         BASELINE["originalSourceSha256"][relative])

    def test_incomplete_ultra_never_silently_becomes_a_personal_brain(self):
        with self.assertRaisesRegex(ValueError, "Ultra Workstation is not available yet"):
            config_source().from_external({"hardwareTier": "ultra-workstation"})

    def test_saved_dictionary_and_direct_constructor_cannot_bypass_incomplete_tier_guard(self):
        config_type = config_source()
        with self.assertRaisesRegex(ValueError, "Ultra Workstation is not available yet"):
            config_type.from_dict({"hardware_tier": "ultra-workstation"})
        with self.assertRaisesRegex(ValueError, "Ultra Workstation is not available yet"):
            config_type(hardware_tier="ultra-workstation").validate()


if __name__ == "__main__":
    unittest.main()
