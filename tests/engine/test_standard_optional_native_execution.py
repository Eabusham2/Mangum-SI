"""Standard consumer/control-flow DATA tests, not accelerator execution proof.

No brain is created. Real constructor selection and fallback bodies are
extracted unchanged; backend receipts below are explicit test-only inputs.
"""
import ast
import importlib
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "standard_optional_native_consumers"
namespace = ModuleType(PACKAGE); namespace.__path__ = [str(ROOT / "engine/omni_core")]
sys.modules[PACKAGE] = namespace
JOIN = importlib.import_module(PACKAGE + ".optional_native_execution")
AUTO = importlib.import_module(PACKAGE + ".native_auto_placement")
RNG = importlib.import_module(PACKAGE + ".training_randomness")


class Device:
    def __init__(self, value):
        self.name = str(value)
        self.type, _separator, index = self.name.partition(":")
        self.index = int(index) if index else None
    def __str__(self): return self.name


def rng_sdk():
    return SimpleNamespace(device=Device, npu=SimpleNamespace(get_rng_state=Mock(), set_rng_state=Mock()))


def kernel_data(qualified=True):
    module = ModuleType(PACKAGE + ".optional_packed_kernels")
    receipt = object()
    module.qualify_native_packed_backend = Mock(return_value=receipt)
    module.native_packed_capability = Mock(return_value=receipt if qualified else None)
    return module, receipt


def source_method(path, owner, name, symbols):
    tree = ast.parse((ROOT / path).read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == owner)
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == name)
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), method], type_ignores=[])
    symbols = {"__package__": PACKAGE, **symbols}
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), symbols)
    return symbols[name]


class StandardOptionalNativeConsumerCases(unittest.TestCase):
    def test_all_implemented_profiles_publish_only_their_own_matching_receipt(self):
        self.assertEqual(JOIN.IMPLEMENTED_NATIVE_CONSUMERS, {"basic3", "standard16", "ultra26"})
        snapshot = {"executionDevice": "npu:0", "nativeComputeSupported": False}
        for selected in ("basic3", "standard16", "ultra26"):
            kernel, receipt = kernel_data()
            kernel.native_packed_capability.side_effect = lambda *_args, architecture, **_kwargs: receipt if architecture == selected else None
            with patch.dict(sys.modules, {kernel.__name__: kernel}):
                result = JOIN.attach_native_compute_capability(snapshot, torch_module=rng_sdk())
            self.assertTrue(result["nativeComputeSupported"])
            self.assertEqual(result["nativeComputeArchitectures"], [selected])

    def test_discovery_cannot_promote_a_backend_name_without_qualified_architecture(self):
        snapshot = {"executionDevice": "npu:0", "nativeComputeSupported": False, "unavailableReason": "unqualified"}
        unavailable, _receipt = kernel_data(False)
        with patch.dict(sys.modules, {unavailable.__name__: unavailable}):
            result = JOIN.attach_native_compute_capability(snapshot, torch_module=rng_sdk())
        self.assertFalse(result["nativeComputeSupported"])
        self.assertEqual(result["nativeComputeArchitectures"], [])
        available, receipt = kernel_data()
        with patch.dict(sys.modules, {available.__name__: available}), patch.object(JOIN, "IMPLEMENTED_NATIVE_CONSUMERS", frozenset({"standard16"})):
            result = JOIN.attach_native_compute_capability(snapshot, torch_module=rng_sdk())
        self.assertTrue(result["nativeComputeSupported"])
        self.assertEqual(result["nativeComputeArchitectures"], ["standard16"])
        self.assertNotIn("unavailableReason", result)
        self.assertFalse(snapshot["nativeComputeSupported"])
        self.assertIs(available.native_packed_capability.return_value, receipt)

    def test_explicit_target_requires_qualification_then_fresh_matching_identity(self):
        row = {"executionDevice": "npu:0", "id": "npu:physical", "memoryGroupId": "npu:hbm"}
        topology = Mock(return_value={"devices": [row]})
        policy = SimpleNamespace(device_resources=SimpleNamespace(topology=topology, torch=rng_sdk()))
        kernel, receipt = kernel_data()
        cancelled = lambda: False
        with patch.dict(sys.modules, {kernel.__name__: kernel}):
            self.assertIs(JOIN.require_standard_native_target(policy, "npu:0", cancelled=cancelled), receipt)
        kernel.qualify_native_packed_backend.assert_called_once_with(policy, "npu:0", cancelled=cancelled, architecture="standard16")
        topology.assert_called_once_with(fresh=True)
        self.assertEqual(kernel.native_packed_capability.call_args.kwargs["device_snapshot"], row)
        kernel.native_packed_capability.side_effect = [receipt, None]
        with patch.dict(sys.modules, {kernel.__name__: kernel}), self.assertRaisesRegex(RuntimeError, "identity changed"):
            JOIN.require_standard_native_target(policy, "npu:0")

    def test_constructor_device_branch_cannot_substitute_cpu_for_unqualified_optional(self):
        tree = ast.parse((ROOT / "engine/omni_core/brain.py").read_text())
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "AdaptiveBrain")
        init = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "__init__")
        branch = next(node for node in ast.walk(init) if isinstance(node, ast.If) and "directml" in ast.unparse(node.test)
            and "requested_device" in ast.unparse(node.test))
        import re
        row = {"executionDevice": "npu:0"}
        policy = SimpleNamespace(device_resources=SimpleNamespace(topology=lambda **_: {"devices": [row]}, torch=rng_sdk()))
        device = Mock(side_effect=lambda value: SimpleNamespace(type=value.split(":")[0], name=value))
        kernel, _receipt = kernel_data()
        scope = {"__package__": PACKAGE, "re": re, "torch": SimpleNamespace(device=device),
            "self": SimpleNamespace(device_backend="cpu", resource_policy=policy), "requested_device": "npu:0",
            "ultra_native": False, "basic_native": False, "_connected_cancelled": None}
        code = compile(ast.fix_missing_locations(ast.Module(body=[branch], type_ignores=[])), "real-standard-device-selection", "exec")
        with patch.dict(sys.modules, {kernel.__name__: kernel}): exec(code, scope)
        self.assertEqual(scope["self"].device_backend, "npu")
        device.assert_called_once_with("npu:0")
        kernel.native_packed_capability.return_value = None
        device.reset_mock()
        with patch.dict(sys.modules, {kernel.__name__: kernel}), self.assertRaises(NotImplementedError): exec(code, scope)
        device.assert_not_called()

    def test_optional_projection_never_runs_the_legacy_cpu_fallback(self):
        tree = ast.parse((ROOT / "engine/omni_core/model.py").read_text())
        method = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_native_packed_projection")
        symbols = {"acceleration_enabled": importlib.import_module(PACKAGE + ".acceleration").acceleration_enabled}
        exec(compile(ast.Module(body=[method], type_ignores=[]), "real-packed-projection-consumer", "exec"), symbols)
        for backend in ("npu", "tpu", "lpu", "xpu"):
            operation = Mock(side_effect=NotImplementedError("unavailable actual native invocation"))
            activity = SimpleNamespace(device=SimpleNamespace(type=backend))
            with self.assertRaises(NotImplementedError):
                symbols[method.name](operation, activity, object(), object(), 7, 3, SimpleNamespace())
            self.assertEqual(operation.call_count, 1)

    def test_npu_copy_proxy_and_numeric_receipt_do_not_override_automatic_home(self):
        def rate(value, scope="memory-copy"): return {"bytesPerSecond": value, "scope": scope}
        source = {"devices": [{"id": "ram:system", "kind": "ram", "backend": "cpu", "executionDevice": "cpu",
            "nativeComputeSupported": True, "measurement": rate(10)},
            {"id": "npu:physical", "kind": "npu", "backend": "npu", "executionDevice": "npu:0",
                "nativeComputeSupported": True, "nativeComputeArchitectures": ["standard16"], "measurement": rate(1000)}],
            "links": [{"from": "ram:system", "to": "npu:physical", "measurement": rate(1000, "device-transfer")},
                {"from": "npu:physical", "to": "ram:system", "measurement": rate(1000, "device-transfer")}]}
        self.assertEqual(AUTO.choose_measured_native_placement(source, ("cpu", "npu:0"))["targetDevice"], "cpu")
        self.assertEqual(AUTO.choose_measured_native_placement(source, ("cpu", "npu:0"), architecture="ultra26")["targetDevice"], "cpu")
        source["links"][1]["measurement"] = rate(1, "device-transfer")
        self.assertEqual(AUTO.choose_measured_native_placement(source, ("cpu", "npu:0"))["targetDevice"], "cpu")
        self.assertEqual(AUTO.choose_measured_native_placement(source, ("cpu", "npu:0"),
            requested_device="npu:0")["targetDevice"], "npu:0")

    def test_auto_qualification_retries_only_changed_physical_or_main_grant_identity(self):
        row = {"id": "npu:physical", "kind": "npu", "backend": "npu", "executionDevice": "npu:0",
            "memoryGroupId": "npu:hbm", "unifiedMemory": False, "totalBytes": 1 << 30,
            "availableBytes": 1 << 29, "nativeComputeSupported": False}
        topology = {"devices": [row], "links": []}
        grant = {"device_id": row["id"], "memory_group_id": row["memoryGroupId"], "epoch": 1, "ceiling": 1 << 29}
        manager = SimpleNamespace(_topology_revision=1, topology=lambda: topology)
        policy = SimpleNamespace(device_resources=manager, shared_resource_owner_id="fixture",
            shared_ledger=SimpleNamespace(device_grant=lambda *_: dict(grant)))
        config = SimpleNamespace(device="auto", hardware_tier="personal", native_architecture={"formatVersion": 5,
            "inventory": {"maximumProjectionBytes": 1024, "staticNonweightTensorBytes": 512}})
        qualifier = Mock(side_effect=NotImplementedError("SDK numeric operation unavailable"))
        with patch.object(AUTO, "measure_selected_memory_tiers", return_value=topology), \
                patch.object(AUTO, "_admitted", return_value=(["cpu", "npu:0"], {})), \
                patch.object(JOIN, "require_standard_native_target", qualifier):
            AUTO.select_native_auto_placement(config, policy)
            manager._topology_revision += 1
            row["availableBytes"] -= 4096
            AUTO.select_native_auto_placement(config, policy)
            self.assertEqual(qualifier.call_count, 1)
            grant["epoch"] = 2
            AUTO.select_native_auto_placement(config, policy)
            self.assertEqual(qualifier.call_count, 2)
            row["totalBytes"] += 4096
            AUTO.select_native_auto_placement(config, policy)
            self.assertEqual(qualifier.call_count, 3)

    def test_standard_regional_native_gate_requires_current_forward_and_gradient_receipt(self):
        admit = source_method("engine/omni_core/standard_regional.py", "StandardRegionalRevisiting", "_admit_device", {})
        compute = Mock()
        owner = SimpleNamespace(working_pager=SimpleNamespace(admit_compute=compute))
        kernel, _receipt = kernel_data()
        with patch.dict(sys.modules, {kernel.__name__: kernel}): admit(owner, 64, Device("npu:0"))
        self.assertEqual(compute.call_count, 1)
        kernel.native_packed_capability.assert_called_once_with("npu:0", architecture="standard16")
        kernel.native_packed_capability.return_value = None
        with patch.dict(sys.modules, {kernel.__name__: kernel}), self.assertRaisesRegex(RuntimeError, "receipt"):
            admit(owner, 64, Device("npu:0"))

    def test_learner_rng_roundtrip_uses_exact_sdk_state_and_never_invents_cpu_home(self):
        import torch as cpu
        sdk = rng_sdk(); sdk.Tensor, sdk.uint8 = cpu.Tensor, cpu.uint8
        original = cpu.tensor([1, 3, 5, 7], dtype=cpu.uint8)
        sdk.npu.get_rng_state.return_value = original
        kernel, _receipt = kernel_data()
        with patch.dict(sys.modules, {kernel.__name__: kernel}), patch.object(RNG, "torch", sdk):
            state = RNG.current_rng_state("npu:0")
            self.assertTrue(cpu.equal(state, original)); self.assertIsNot(state, original)
            RNG.publish_rng_state("npu:0", state)
            sdk.npu.get_rng_state.assert_called_once_with(0)
            sdk.npu.set_rng_state.assert_called_once_with(state, 0)
            with self.assertRaisesRegex(ValueError, "CPU byte state"):
                RNG.publish_rng_state("npu:0", state.float())
            kernel.native_packed_capability.return_value = None
            with self.assertRaisesRegex(ValueError, "receipt"):
                RNG.current_rng_state("npu:0")
        missing = rng_sdk(); missing.npu = SimpleNamespace()
        self.assertFalse(RNG.standard_rng_protocol_available(missing, "npu:0"))
        with patch.dict(sys.modules, {kernel.__name__: kernel}), patch.object(RNG, "torch", missing), self.assertRaisesRegex(ValueError, "CPU substitution"):
            RNG.current_rng_state("npu:0")

    def test_original_standard_sources_stream_optional_strided_bytes_and_columns_exactly(self):
        import hashlib
        import test_optional_storage_ownership as ownership
        import test_optional_tensor_source_family as source_fixture
        reader_module = importlib.import_module(ownership.PACKAGE + ".standard_regional_tensor_read")
        aliases = source_fixture.OptionalSourceFamilyCases()
        for backend in ("npu", "tpu", "lpu", "xpu"):
            temporary, manager, _policy, _ledger, fake, _observed, _allocated = ownership.OptionalOwnershipCases().fixture(backend, "ultra-workstation")
            with aliases.aliases(fake), patch.object(reader_module, "torch", fake), patch.object(ownership.ByteTensor, "as_strided",
                    lambda value, shape, strides, offset: ownership.ByteTensor(value.value.as_strided(shape, strides, offset), value.device), create=True):
                raw = ownership.CPU.arange(18, dtype=ownership.CPU.float32).reshape(3, 6).t()[1:6:2]
                value = ownership.ByteTensor(raw, backend + ":0")
                buffer = ownership.ByteTensor(ownership.CPU.empty(reader_module.CHUNK_BYTES, dtype=ownership.CPU.uint8))
                admit = Mock()
                reader = reader_module.StandardRegionalTensorReader(buffer, admit_device=admit)
                expected = hashlib.sha256(str((tuple(raw.shape), str(raw.dtype))).encode() + raw.contiguous().numpy().tobytes()).hexdigest()
                self.assertEqual(reader.digest(value), expected)
                expected_columns = tuple(hashlib.sha256(str(((raw.shape[0],), str(raw.dtype))).encode()
                    + raw[:, column].contiguous().numpy().tobytes()).hexdigest() for column in range(raw.shape[1]))
                self.assertEqual(reader.column_digests(value), expected_columns)
                self.assertEqual(admit.call_count, 2)
                reader.close()
                manager.retire_optional_storage()
            temporary.cleanup()

    def test_tpu_rng_uses_public_generic_getter_without_enabling_legacy_sdk_bypass(self):
        import torch as cpu
        state = cpu.tensor([2, 4, 6, 8], dtype=cpu.uint8)
        getter = Mock(return_value=state)
        strict = Mock(side_effect=RuntimeError("strict-internal legacy getter"))
        setter = Mock()
        sdk = SimpleNamespace(device=Device, Tensor=cpu.Tensor, uint8=cpu.uint8,
            tpu=SimpleNamespace(get_rng_state=strict, set_rng_state=setter),
            accelerator=SimpleNamespace(current_accelerator=lambda: SimpleNamespace(type="tpu"),
                random=SimpleNamespace(get_rng_state=getter)))
        kernel, _receipt = kernel_data()
        with patch.dict(sys.modules, {kernel.__name__: kernel}), patch.object(RNG, "torch", sdk):
            observed = RNG.current_rng_state("tpu:3")
            self.assertTrue(cpu.equal(observed, state))
            self.assertEqual(str(getter.call_args.args[0]), "tpu:3")
            strict.assert_not_called()
            RNG.publish_rng_state("tpu:3", observed)
            setter.assert_called_once_with(observed, 3)
            getter.reset_mock()
            sdk.accelerator.current_accelerator = lambda: SimpleNamespace(type="cuda")
            with self.assertRaisesRegex(RuntimeError, "strict-internal"):
                RNG.current_rng_state("tpu:3")
            getter.assert_not_called()


if __name__ == "__main__": unittest.main()
