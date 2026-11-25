"""Inert Basic binding DATA contracts; no neural constructor or SDK probes."""
import importlib
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "_omni_basic_projection_continuation_component"
if PACKAGE not in sys.modules:
    package = types.ModuleType(PACKAGE)
    package.__path__ = [str(ROOT / "engine/omni_core")]
    sys.modules[PACKAGE] = package

# The unchanged MSS/actor paths are inert placeholders here; only the actual
# projection runtime binder and its association with continuation DATA run.
def module(name, **values):
    result = types.ModuleType(PACKAGE + "." + name)
    result.__dict__.update(values)
    return result


catalog = module("basic_whole_brain_catalog", basic_catalog_data_digest=lambda record: "domain-sha")
with patch.dict(sys.modules, {catalog.__name__: catalog}):
    B = importlib.import_module(PACKAGE + ".basic_execution_state")
K = importlib.import_module(PACKAGE + ".optional_packed_kernels")
C = module("execution_compatibility", _digest=lambda path: "a" * 64)


class BasicProjectionContinuationContracts(unittest.TestCase):
    def fixture(self):
        row = {"id": "npu:physical", "executionDevice": "npu:0", "memoryGroupId": "npu:physical"}
        policy = types.SimpleNamespace(_basic_projection_device="npu:0",
            device_resources=types.SimpleNamespace(topology=Mock(return_value={"devices": [row]})))
        receipt = types.SimpleNamespace(identity=("npu:0", "torch-build", "sdk-build", "physical-device"),
            operations=frozenset({"basic_f32", "basic_input_gradient_f32"}), cpu_fallback_disabled=True)
        return policy, receipt

    def test_cpu_binding_stays_unchanged_without_probe_or_optional_source_hashes(self):
        policy = types.SimpleNamespace(device_resources=types.SimpleNamespace(topology=Mock()))
        with patch.object(K, "native_packed_capability") as query:
            self.assertIsNone(B.basic_projection_runtime_binding(policy))
            query.assert_not_called()
            policy.device_resources.topology.assert_not_called()

    def test_active_projection_seals_numerics_receipt_and_actual_source_closure(self):
        policy, receipt = self.fixture()
        with patch.dict(sys.modules, {C.__name__: C}), \
                patch.object(K, "native_packed_capability", return_value=receipt) as query, \
                patch.object(K, "qualify_native_packed_backend", side_effect=AssertionError("no qualification during capture")):
            value = B.basic_projection_runtime_binding(policy)
            self.assertEqual(value["targetDevice"], "npu:0")
            self.assertEqual(value["numerics"], "native-f32-accumulate-f32")
            self.assertEqual(value["runtimeIdentity"], list(receipt.identity))
            self.assertTrue({"basic_optional_execution.py", "basic_optional_kernels.py", "optional_packed_kernels.py",
                "optional_projection_library.py", "native_auto_placement.py"}.issubset(value["sourceHashes"]))
            self.assertTrue(all(item == "a" * 64 for item in value["sourceHashes"].values()))
            self.assertTrue(all(call.kwargs["architecture"] == "basic3" for call in query.call_args_list))

    def test_exact_binding_changes_with_projection_target_runtime_or_source_not_just_cpu_device(self):
        policy, receipt = self.fixture()
        brain = types.SimpleNamespace(brain_id="inert-brain", mutable_state_manifest={"activeGeneration": "generation"},
            resource_policy=policy, _attention_epoch=lambda: 7)
        actor = module("basic_learning", basic_domain_for_brain=lambda value: object())
        source = module("basic_ingestion_checkpoint", _current_source=lambda value, pointer: ({}, "core-sha"))
        extension = module("trusted_backend_extensions", current_backend_fingerprint=lambda: None)
        modules = {item.__name__: item for item in (C, actor, source, extension)}
        with patch.dict(sys.modules, modules), patch.object(K, "native_packed_capability", return_value=receipt):
            initial = B.basic_execution_binding(brain, "turn")
            self.assertIn("packedProjectionRuntime", initial)
            receipt.identity = (*receipt.identity, "changed-driver")
            self.assertNotEqual(B.basic_execution_binding(brain, "turn"), initial)
            receipt.identity = initial["packedProjectionRuntime"]["runtimeIdentity"]
            with patch.object(C, "_digest", return_value="b" * 64):
                self.assertNotEqual(B.basic_execution_binding(brain, "turn"), initial)
            policy._basic_projection_device = "cpu"
            cpu = B.basic_execution_binding(brain, "turn")
            self.assertNotIn("packedProjectionRuntime", cpu)
            self.assertNotEqual(cpu, initial)

    def test_missing_receipt_or_target_drift_refuses_instead_of_sealing_cpu_as_native(self):
        policy, receipt = self.fixture()
        with patch.object(K, "native_packed_capability", return_value=None):
            with self.assertRaisesRegex(ValueError, "qualified projection runtime"):
                B.basic_projection_runtime_binding(policy)
        def drift(path):
            policy._basic_projection_device = "cpu"
            return "a" * 64
        with patch.dict(sys.modules, {C.__name__: C}), patch.object(C, "_digest", side_effect=drift), \
                patch.object(K, "native_packed_capability", return_value=receipt):
            with self.assertRaisesRegex(ValueError, "changed while sealing"):
                B.basic_projection_runtime_binding(policy)


if __name__ == "__main__":
    unittest.main()
