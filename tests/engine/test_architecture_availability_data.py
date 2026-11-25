"""Production availability function bodies only; no engine/model import.

These checks are product-policy DATA, not a runtime or Source acceptance
fixture. __file__ still points at each actual production policy directory.
"""
import ast
import json
from pathlib import Path
import re
from types import MappingProxyType
import unittest

DIRECTORY = Path(__file__).resolve().parents[2] / "engine" / "omni_core"


def bodies(name, definitions, constants=(), **extra):
    path = DIRECTORY / name
    parsed = ast.parse(path.read_text(), filename=str(path))
    selected = [node for node in parsed.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in definitions
        or isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id in constants for target in node.targets)]
    namespace = {"__file__": str(path), "json": json, "Path": Path, "re": re, "MappingProxyType": MappingProxyType, **extra}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


class ArchitectureAvailabilityDataTests(unittest.TestCase):
    def test_new_basic_source_policy_allows_normal_use_without_acceptance(self):
        functions = bodies("basic_native_architecture.py", {"require_basic_architecture_ready"})
        functions["require_basic_architecture_ready"]()
        value = json.loads((DIRECTORY / "basic_readiness.json").read_text())
        self.assertEqual(value["publicAvailability"], "available")
        self.assertFalse(value["wholeLifecycleAccepted"])
        self.assertIsNone(value["acceptedSourceSha256"])

    def test_new_standard_source_policy_does_not_fabricate_lifecycle_acceptance(self):
        functions = bodies("standard_readiness.py", {"standard_architecture_readiness", "require_standard_architecture_ready"},
            RUNTIME_PROFILE="native-standard16-overlapping-regional-v2")
        functions["require_standard_architecture_ready"]()
        value = functions["standard_architecture_readiness"]()
        self.assertEqual(value["acceptedSharedMechanisms"], 0)
        self.assertFalse(value["wholeLifecycleAccepted"])
        self.assertIsNone(value["acceptedSourceSha256"])

    def test_new_ultra_source_policy_keeps_verification_and_auto_selection_separate(self):
        functions = bodies("ultra_readiness.py", {"_load", "ultra_workstation_readiness", "ultra_workstation_public_ready", "require_ultra_workstation_ready"},
            {"_FIELDS"})
        functions["require_ultra_workstation_ready"]()
        value = functions["ultra_workstation_readiness"]()
        self.assertEqual(value["acceptedMechanisms"], 0)
        self.assertFalse(value["crossCuttingAccepted"])
        self.assertFalse(value["automaticRecommendation"])
        self.assertIsNone(value["acceptedSourceSha256"])
        with self.assertRaises(TypeError): value["crossCuttingAccepted"] = True


if __name__ == "__main__": unittest.main()
