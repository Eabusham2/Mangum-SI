"""Vendor-neutral LPU control contracts; all numeric tensors are tiny CPU DATA.

Registered providers, dispatch tables and receipts below are inert inputs.
These tests do not register hardware, issue a live qualification, or run a brain.
"""
import importlib
import json
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import Mock, patch

import torch as CPU


ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "vendor_neutral_lpu_contracts"
namespace = types.ModuleType(PACKAGE)
namespace.__path__ = [str(ROOT / "engine/omni_core")]
sys.modules[PACKAGE] = namespace
K = importlib.import_module(PACKAGE + ".optional_packed_kernels")
N = importlib.import_module(PACKAGE + ".packed_native_kernel")
U = importlib.import_module(PACKAGE + ".ultra_device_projection")
R = importlib.import_module(PACKAGE + ".training_randomness")
A = importlib.import_module(PACKAGE + ".accelerator_storage")


class Device:
    def __init__(self, value):
        self.name = str(value)
        self.type, _, ordinal = self.name.partition(":")
        self.index = int(ordinal) if ordinal else None
    def __str__(self): return self.name
    def __eq__(self, other): return self.name == str(other)


def provider():
    module = types.ModuleType("example_logic_vendor.runtime")
    module.__version__ = "7.1"
    return module


def runtime_dispatch(*, native=True, composite=None):
    def has_kernel(name, key):
        return native if key == "PrivateUse1" else key == composite
    return types.SimpleNamespace(_C=types.SimpleNamespace(
        _dispatch_key_for_device=lambda _name: "PrivateUse1",
        _get_privateuse1_backend_name=lambda: "lpu",
        _dispatch_has_kernel_for_dispatch_key=Mock(side_effect=has_kernel)))


class GenericLpuNativeContracts(unittest.TestCase):
    def test_receipt_identity_uses_actual_provider_and_rejects_replaced_or_updated_registration(self):
        sdk = provider()
        row = {"id": "lpu:physical", "memoryGroupId": "lpu:physical", "totalBytes": 65536,
            "backend": "lpu", "executionDevice": "lpu:0"}
        with patch.object(K.torch, "lpu", sdk, create=True), patch.dict(K._REGISTRY, {}, clear=True):
            identity = K._sdk_identity("lpu:0", row)
            self.assertEqual(json.loads(identity[3]), [sdk.__name__, sdk.__version__])
            self.assertEqual(json.loads(json.dumps(list(identity))), list(identity))
            self.assertNotIn("groq", repr(identity).lower())
            receipt = K.NativePackedCapability("lpu:0", identity, ("standard16", "ultra26", "basic3"),
                frozenset(), True, K._KEY, sdk)
            K._REGISTRY["lpu:0"] = receipt
            for architecture in receipt.architectures:
                self.assertIs(K.native_packed_capability("lpu:0", architecture=architecture, device_snapshot=row), receipt)
            self.assertIsNone(K.native_packed_capability("lpu:0", device_snapshot={**row, "totalBytes": 131072}))
            sdk.__version__ = "7.2"
            self.assertIsNone(K.native_packed_capability("lpu:0"))
            sdk.__version__ = "7.1"
            with patch.object(K.torch, "lpu", provider()):
                self.assertIsNone(K.native_packed_capability("lpu:0"))

    def test_native_dispatch_rejects_backend_wide_fallback_but_accepts_native_leaves_and_composites(self):
        operation = CPU.ops.aten.add.Tensor
        self.assertIsNone(K._require_lpu_native_operator(runtime_dispatch(), operation))
        fallback = runtime_dispatch(native=False)
        with self.assertRaisesRegex(K.NativePackedKernelNotQualified, "no native device kernel"):
            K._require_lpu_native_operator(fallback, operation)
        self.assertEqual(K._require_lpu_native_operator(runtime_dispatch(native=False,
            composite="CompositeExplicitAutograd"), operation), "CompositeExplicitAutograd")
        # Immutable storage aliases do no arithmetic and need no artificial
        # native registration; a foreign dispatch key still cannot do math.
        self.assertIsNone(K._require_lpu_native_operator(fallback, CPU.ops.aten.view.default))
        fallback._C._get_privateuse1_backend_name = lambda: "unrelated_vendor"
        with self.assertRaisesRegex(K.NativePackedKernelNotQualified, "does not own"):
            K._require_lpu_native_operator(fallback, operation)

    def test_composite_audit_runs_real_cpu_numeric_leaves_without_accepting_missing_leaf_kernel(self):
        # Deliberately spoof only Python metadata so the LPU audit can be
        # exercised without a registered/physical LPU. The actual operations
        # are CPU kernels and cannot produce an accelerator receipt.
        seen = []
        actual_has = CPU._C._dispatch_has_kernel_for_dispatch_key
        def has_kernel(name, key):
            seen.append((name, key))
            return actual_has(name, "CPU" if key == "PrivateUse1" else key)
        facade = types.SimpleNamespace(Tensor=CPU.Tensor, _C=types.SimpleNamespace(
            _dispatch_key_for_device=lambda _name: "PrivateUse1",
            _get_privateuse1_backend_name=lambda: "lpu",
            _dispatch_has_kernel_for_dispatch_key=has_kernel, DispatchKey=CPU._C.DispatchKey))
        values = CPU.tensor([1.25, -2.5])
        with patch.object(K, "torch", facade), \
                patch.object(CPU.Tensor, "device", property(lambda _self: Device("lpu:0"))):
            with K._lpu_native_dispatch("lpu:0"):
                result = values.to(dtype=CPU.int32) + 4
        self.assertEqual(result.tolist(), [5, 2])
        self.assertIn(("aten::_to_copy", "CompositeExplicitAutograd"), seen)
        self.assertTrue(any(name == "aten::copy_" for name, _key in seen))
        def missing_add(name, key):
            return False if name == "aten::add.Tensor" else has_kernel(name, key)
        facade._C._dispatch_has_kernel_for_dispatch_key = missing_add
        with patch.object(K, "torch", facade), \
                patch.object(CPU.Tensor, "device", property(lambda _self: Device("lpu:0"))):
            with K._lpu_native_dispatch("lpu:0"), self.assertRaisesRegex(K.NativePackedKernelNotQualified, "add.Tensor"):
                values + 4

    def test_standard_dispatch_reaches_same_packed_math_branch_only_with_its_receipt(self):
        home = Device("lpu:0")
        activity = types.SimpleNamespace(device=home, dtype=CPU.int8, ndim=2, shape=(1, 5), is_contiguous=lambda: True)
        signs = types.SimpleNamespace(device=home, dtype=CPU.uint8, shape=(3, 2), is_contiguous=lambda: True)
        with patch.object(K, "native_packed_capability", return_value=object()) as capability, \
                patch.object(K, "validate_packed_streams") as validate, \
                patch.object(K, "packed_i8_limbs", return_value=CPU.tensor([[[7, 0], [-9, -1], [12, 0]]], dtype=CPU.int32)) as numeric, \
                patch.object(N, "_library", side_effect=AssertionError("LPU must not enter the CPU projection")):
            result = N.packed_forward_i8(activity, signs, None, 5, 3)
            self.assertEqual(result.tolist(), [[7, -9, 12]])
            capability.assert_called_once_with(home, architecture="standard16")
            validate.assert_called_once_with(signs, None, codec="standard16", width=5, rows=3)
            numeric.assert_called_once_with(activity, signs, None, codec="standard16", width=5, rows=3)
        with patch.object(K, "native_packed_capability", return_value=None):
            with self.assertRaisesRegex(NotImplementedError, "qualified receipt"):
                N.packed_forward_i8(activity, signs, None, 5, 3)

    def test_ultra_library_and_control_constants_use_generic_lpu_not_metal(self):
        native = importlib.import_module(PACKAGE + ".ultra_device_resources")
        allocator = object.__new__(native.UltraDeviceResources)
        owner = types.SimpleNamespace(resources=types.SimpleNamespace(device_allocator=lambda: allocator))
        facade = types.SimpleNamespace(device=Device, tensor=CPU.tensor, int32=CPU.int32)
        with patch.object(U, "torch", facade), patch.object(K, "native_packed_capability", return_value=object()) as capability:
            self.assertIs(U.allocator_for(owner, "lpu:0"), allocator)
            capability.assert_called_once_with(Device("lpu:0"), architecture="ultra26")
            library = U._library(allocator, Device("lpu:0"))
            self.assertEqual(library.device, "lpu:0")
            control = U._u32(types.SimpleNamespace(from_cpu=lambda value, **_kw: value),
                (2, 3, 1), "lpu:0", "inert LPU coordinates")
            helpers = importlib.import_module(PACKAGE + ".optional_projection_library")
            self.assertEqual(helpers._control(control), (2, 3, 1))

    def test_lpu_rng_uses_its_own_registered_state_protocol_not_cpu_or_other_vendor(self):
        state = CPU.tensor([2, 7, 1, 8], dtype=CPU.uint8)
        sdk = provider()
        sdk.get_rng_state, sdk.set_rng_state = Mock(return_value=state), Mock()
        facade = types.SimpleNamespace(device=Device, Tensor=CPU.Tensor, uint8=CPU.uint8, lpu=sdk)
        with patch.object(R, "torch", facade), patch.object(K, "native_packed_capability", return_value=object()):
            actual = R.current_rng_state("lpu:0")
            R.publish_rng_state("lpu:0", actual)
        self.assertTrue(CPU.equal(actual, state))
        sdk.get_rng_state.assert_called_once_with(0)
        sdk.set_rng_state.assert_called_once_with(actual, 0)
        del sdk.set_rng_state
        self.assertFalse(R.standard_rng_protocol_available(facade, "lpu:0"))

    def test_actual_sqlite_main_grant_still_bounds_lpu_qualification_before_any_numeric_upload(self):
        import test_optional_storage_ownership as fixture
        temporary, manager, policy, ledger, fake, observed, _allocated = fixture.OptionalOwnershipCases().fixture("lpu")
        self.addCleanup(temporary.cleanup)
        fake.__version__ = "inert-cpu-fixture"
        fake.lpu.__name__, fake.lpu.__version__ = "example_logic_vendor.runtime", "7.1"
        with patch.object(fixture.D, "torch", fake), patch.object(K, "torch", fake), \
                patch.object(K, "_lpu_native_dispatch", side_effect=AssertionError("grant refused before arithmetic")), \
                patch.dict(K._REGISTRY, {}, clear=True):
            with self.assertRaises(fixture.O.NeuralStateResourcePause):
                K.qualify_native_packed_backend(policy, "lpu:0", architecture="standard16")
            self.assertFalse(manager.optional_storage_owner()._busy)
            self.assertEqual(ledger.device_status("optional-owner", observed["memoryGroupId"])["ownerDeviceBytes"], 0)
            self.assertIsNone(K.native_packed_capability("lpu:0"))


if __name__ == "__main__": unittest.main()
