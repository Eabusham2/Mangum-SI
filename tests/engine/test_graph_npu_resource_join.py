"""Existing device/RAM admission joins for graph co-processors, no brain."""
import copy
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from omni_core.device_resources import DeviceResourceManager, DeviceResourceAdmissionError
from tests.engine.test_device_resources import allocation, settings, host, fake_torch, GIB


def graph_row():
    return {"id": "graphnpu:intel:0", "executionDevice": "graphnpu:intel:0", "label": "Intel fixture", "kind": "npu",
        "backend": "npu", "memoryGroupId": "ram:system", "unifiedMemory": True, "totalBytes": 16 * GIB,
        "availableBytes": 10 * GIB, "allocatedBytes": None, "reservedBytes": None, "nativeComputeSupported": True,
        "nativeComputeArchitectures": ["standard16"], "projectionOnly": True, "projectionRuntime": "openvino",
        "tensorStorageSupported": False, "allocatorLimitSupported": False}


class GraphNpuResourceJoinTests(unittest.TestCase):
    def fixture(self):
        policy, module, row = SimpleNamespace(), fake_torch(), graph_row()
        manager = DeviceResourceManager(settings(allocation(row["id"], percent=80)), policy=policy,
            torch_module=module, topology_provider=lambda: {"devices": [copy.deepcopy(row)], "links": []})
        status = host(totalMemoryBytes=16 * GIB, availableMemoryBytes=10 * GIB)
        return manager, policy, module, row, status

    def test_graph_admission_uses_exact_owner_receipt_and_existing_shared_ram(self):
        manager, policy, module, row, status = self.fixture()
        with patch("omni_core.graph_npu.discover_graph_npus", return_value=[row]) as discover:
            result = manager.require_device(row["executionDevice"], 4096, "fixture graph projection", status)
        discover.assert_called_with(policy=policy)
        self.assertTrue(result["sharedWithRam"])
        self.assertTrue(result["projectionOnly"])
        self.assertFalse(result["retainedStorageSupported"])
        self.assertFalse(result["allocatorMeasurementVerified"])
        module.cuda.set_per_process_memory_fraction.assert_not_called()
        module.mps.set_per_process_memory_fraction.assert_not_called()

    def test_missing_current_owner_receipt_or_host_ram_measurement_refuses(self):
        manager, _policy, _module, row, status = self.fixture()
        with patch("omni_core.graph_npu.discover_graph_npus", return_value=[]):
            with self.assertRaises(DeviceResourceAdmissionError):
                manager.require_device(row["executionDevice"], 4096, "fixture", status)
        with patch("omni_core.graph_npu.discover_graph_npus", return_value=[row]):
            with self.assertRaises(DeviceResourceAdmissionError):
                manager.require_device(row["executionDevice"], 4096, "fixture", {**status, "ramAdmissionVerified": False})

    def test_graph_allocator_and_retirement_never_touch_torch_npu(self):
        manager, policy, module, row, status = self.fixture()
        module.npu = Mock(side_effect=AssertionError("graph device is not Torch NPU"))
        observed = manager.apply_allocator_limit(row["executionDevice"], status)
        self.assertFalse(observed["applied"])
        self.assertEqual(observed["reason"], "cpu-coprocessor-uses-shared-ram-admission")
        with patch("omni_core.graph_npu.close_graph_npu_runtimes") as close:
            self.assertEqual(manager.retire_optional_storage(), 0)
            close.assert_called_once_with(policy=policy)

    def test_growth_lock_uses_ram_instead_of_demanding_a_fake_vram_grant(self):
        from omni_core.developmental_growth_allocation import developmental_device_status
        manager, policy, _module, row, status = self.fixture()
        policy._developmental_allocation_enabled = True
        policy.device_resources = manager
        with patch("omni_core.graph_npu.discover_graph_npus", return_value=[row]), \
                patch("omni_core.developmental_growth_allocation._developmental_device_reading",
                    side_effect=AssertionError("graph must not demand a separate device grant")):
            self.assertTrue(manager.require_device(row["executionDevice"], 4096, "fixture", status)["projectionOnly"])
            self.assertEqual(developmental_device_status(policy, status)["deviceAllocationReadings"], [])


if __name__ == "__main__": unittest.main()
