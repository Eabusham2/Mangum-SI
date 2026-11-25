"""Read-only APU identity and topology fixtures; no accelerator allocation."""
import ctypes
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from omni_core.integrated_gpu import integrated_gpu_identity
from tests.engine.test_device_topology import fake_torch, reading
from omni_core.device_topology import collect_device_topology


class IntegratedGpuTests(unittest.TestCase):
    def test_runtime_integrated_flag_is_not_a_name_heuristic(self):
        module = SimpleNamespace(version=SimpleNamespace(hip="7.1"))
        self.assertTrue(integrated_gpu_identity(module, 0, SimpleNamespace(is_integrated=True))["integrated"])
        self.assertFalse(integrated_gpu_identity(module, 0, SimpleNamespace(is_integrated=False))["integrated"])
        self.assertIsNone(integrated_gpu_identity(module, 0, SimpleNamespace(name="AMD Ryzen APU"))["integrated"])

    def test_hip_query_uses_the_hip_integrated_attribute(self):
        calls = []
        def query(pointer, attribute, index):
            calls.append((attribute, index))
            ctypes.cast(pointer, ctypes.POINTER(ctypes.c_int))[0] = 1
            return 0
        observed = integrated_gpu_identity(SimpleNamespace(version=SimpleNamespace(hip="7.1")), 2,
            SimpleNamespace(), hip_query=query)
        self.assertEqual(calls, [(16, 2)])
        self.assertEqual(observed, {"integrated": True, "rocm": True, "evidence": "hip-device-attribute"})

    def test_failed_hip_query_does_not_invent_shared_memory(self):
        observed = integrated_gpu_identity(SimpleNamespace(version=SimpleNamespace(hip="7.1")), 0,
            SimpleNamespace(), hip_query=lambda *_args: 1)
        self.assertIsNone(observed["integrated"])

    def test_apu_topology_reuses_ram_and_preserves_runtime_carveout(self):
        module = fake_torch(mps=False)
        module.version = SimpleNamespace(hip="7.1")
        module.cuda.get_device_properties.side_effect = lambda index: SimpleNamespace(uuid=f"apu-{index}",
            name="AMD Radeon", total_memory=8 * 1024 ** 3, is_integrated=True)
        result = collect_device_topology(torch_module=module, host_reading=reading(), native_support={"cpu": True, "cuda": False})
        apus = [row for row in result["devices"] if row["kind"] == "gpu"]
        self.assertEqual(len(apus), 2)
        for row in apus:
            self.assertTrue(row["unifiedMemory"])
            self.assertEqual(row["memoryGroupId"], "ram:system")
            self.assertEqual(row["totalBytes"], reading().total_memory_bytes)
            self.assertEqual(row["recommendedLimitBytes"], 8 * 1024 ** 3)
            self.assertIn("AMD APU / ROCm", row["label"])
            self.assertFalse(row["nativeComputeSupported"])
            self.assertTrue(row["tensorStorageSupported"])
        module.empty.assert_not_called()

    def test_apu_transport_requires_real_capacity_counters_and_synchronization(self):
        for field in ("memory_allocated", "memory_reserved", "synchronize", "mem_get_info"):
            with self.subTest(field=field):
                module = fake_torch(mps=False)
                module.version = SimpleNamespace(hip="7.1")
                module.cuda.get_device_properties.side_effect = lambda index: SimpleNamespace(uuid=f"apu-{index}",
                    name="AMD Radeon", total_memory=8 * 1024 ** 3, is_integrated=True)
                if field == "synchronize":
                    module.cuda.synchronize = None
                elif field == "mem_get_info":
                    module.cuda.mem_get_info.side_effect = RuntimeError("capacity is unavailable")
                else:
                    getattr(module.cuda, field).return_value = None
                result = collect_device_topology(torch_module=module, host_reading=reading(), native_support={"cpu": True, "cuda": False})
                for row in result["devices"][1:]:
                    self.assertFalse(row["tensorStorageSupported"])
                    self.assertFalse(row["nativeComputeSupported"])
                    self.assertIn("awaits measured", row["storageUnavailableReason"])
                module.empty.assert_not_called()

    def test_unknown_rocm_memory_is_not_declared_discrete(self):
        module = fake_torch(mps=False)
        module.version = SimpleNamespace(hip="7.1")
        result = collect_device_topology(torch_module=module, host_reading=reading(), native_support={"cpu": True, "cuda": False})
        for row in result["devices"][1:]:
            self.assertIsNone(row["unifiedMemory"])
            self.assertEqual(row["memoryGroupId"], "rocm:physical-unverified")
            self.assertFalse(row["tensorStorageSupported"])


if __name__ == "__main__": unittest.main()
