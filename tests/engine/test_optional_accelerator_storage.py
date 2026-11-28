"""Registered SDK DATA contracts; no SDK imports, tensors or brain runs."""
import importlib.util
import io
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from contextlib import redirect_stdout, redirect_stderr


ROOT = Path(__file__).resolve().parents[2]


def source(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


package = ModuleType("omni_optional_storage_fixture")
package.__path__ = [str(ROOT / "engine/omni_core")]
sys.modules[package.__name__] = package
H = importlib.import_module(package.__name__ + ".accelerator_storage")
B = source("optional_accelerator_bootstrap", ROOT / "engine/accelerator_bootstrap.py")


def device(value):
    name, index = str(value).split(":")
    return SimpleNamespace(type=name, index=int(index))


def registered(backend="npu", *, shared=False, capacity=1024 * 1024):
    module = SimpleNamespace(is_available=Mock(return_value=True), device_count=Mock(return_value=2),
        get_device_name=Mock(side_effect=lambda index: backend.upper() + " " + str(index)),
        get_device_properties=Mock(side_effect=lambda index: SimpleNamespace(uuid=backend + "-physical-" + str(index), is_integrated=shared)),
        mem_get_info=Mock(return_value=(capacity // 2, capacity)), memory_allocated=Mock(return_value=16),
        memory_reserved=Mock(return_value=32), synchronize=Mock(), set_per_process_memory_fraction=Mock())
    return SimpleNamespace(device=device, **{backend: module}), module


class OptionalStorageContracts(unittest.TestCase):
    def tearDown(self):
        B.configure_accelerator_backend(environment={})

    def test_registered_npu_reports_actual_capacity_without_enabling_packed_math_or_importing_sdk(self):
        runtime, module = registered()
        before = set(sys.modules)
        devices = H.registered_accelerator_devices(runtime)
        self.assertEqual(len(devices), 2)
        self.assertEqual(devices[1]["executionDevice"], "npu:1")
        self.assertEqual(devices[1]["memoryGroupId"], "npu:npu-physical-1")
        self.assertTrue(all(item["tensorStorageSupported"] and item["allocatorLimitSupported"] for item in devices))
        self.assertTrue(all(item["nativeComputeSupported"] is False for item in devices))
        self.assertEqual(set(sys.modules), before)
        H.synchronize_optional_device(runtime, "npu:1")
        module.synchronize.assert_called_once_with(1)
        self.assertTrue(H.optional_allocator_limit(runtime, "npu:1", .5))
        module.set_per_process_memory_fraction.assert_called_once_with(.5, 1)

    def test_public_tpu_apis_only_observe_the_one_assigned_chip_not_device_count_aliases(self):
        public = SimpleNamespace(current_accelerator=lambda: SimpleNamespace(type="tpu"),
            is_available=lambda: True, current_device_index=lambda: 3, device_count=Mock(return_value=8),
            get_memory_info=Mock(return_value=(512, 1024)), memory_allocated=Mock(return_value=16),
            memory_reserved=Mock(return_value=32), synchronize=Mock())
        runtime = SimpleNamespace(device=device, accelerator=public,
            tpu=SimpleNamespace(__name__="torch_tpu._internal.device._device_module"))
        devices = H.registered_accelerator_devices(runtime)
        self.assertEqual(len(devices), 1)
        self.assertEqual(devices[0]["executionDevice"], "tpu:3")
        self.assertEqual(devices[0]["memoryGroupId"], "tpu:physical-unverified")
        self.assertTrue(devices[0]["tensorStorageSupported"])
        self.assertFalse(devices[0]["allocatorLimitSupported"])
        self.assertFalse(devices[0]["unifiedMemory"])
        public.device_count.assert_not_called()
        public.get_memory_info.assert_called_once_with(3)
        self.assertFalse(H.optional_allocator_limit(runtime, "tpu:3", .5))
        H.synchronize_optional_device(runtime, "tpu:3")
        public.synchronize.assert_called_once_with(3)
        with self.assertRaisesRegex(RuntimeError, "assigned"):
            H.optional_device_snapshot(runtime, "tpu:0")

    def test_generic_npu_namespace_does_not_invent_independent_hbm_or_duplicate_shared_ram(self):
        runtime, module = registered(shared=True)
        shared = H.optional_device_snapshot(runtime, "npu:0")
        self.assertTrue(shared["unifiedMemory"])
        self.assertEqual(shared["memoryGroupId"], "ram:system")
        module.get_device_properties = lambda _index: SimpleNamespace(name="custom integrated NPU")
        unknown = H.optional_device_snapshot(runtime, "npu:0")
        self.assertIsNone(unknown["unifiedMemory"])
        self.assertIn("shared", unknown["storageUnavailableReason"])
        self.assertEqual(unknown["memoryGroupId"], "npu:physical-unverified")

    def test_known_ascend_runtime_can_report_hbm_when_sdk_has_no_sharing_property(self):
        runtime, module = registered()
        module.__name__ = "torch_npu.npu"
        module.get_device_properties = lambda _index: SimpleNamespace(name="Ascend")
        self.assertFalse(H.optional_device_snapshot(runtime, "npu:0")["unifiedMemory"])

    def test_missing_or_failed_counters_stay_unknown_and_cannot_enable_storage(self):
        for missing in ("mem_get_info", "memory_allocated", "memory_reserved", "synchronize"):
            runtime, module = registered()
            delattr(module, missing)
            result = H.optional_device_snapshot(runtime, "npu:0")
            self.assertFalse(result["tensorStorageSupported"])
            self.assertFalse(result["nativeComputeSupported"])
        runtime, module = registered()
        module.mem_get_info.side_effect = RuntimeError("SDK is busy")
        self.assertIsNone(H.optional_device_snapshot(runtime, "npu:0")["availableBytes"])

    def test_public_current_backend_never_supplies_another_backends_capacity(self):
        public = SimpleNamespace(current_accelerator=lambda: SimpleNamespace(type="cuda"),
            is_available=lambda: True, current_device_index=lambda: 0, get_memory_info=Mock(return_value=(100, 200)))
        runtime = SimpleNamespace(device=device, accelerator=public)
        self.assertEqual(H.registered_accelerator_devices(runtime), [])
        public.get_memory_info.assert_not_called()

    def test_registered_lpu_needs_actual_tensor_interface_not_api_or_graph_labels(self):
        runtime, _module = registered("lpu")
        result = H.registered_accelerator_devices(runtime)
        self.assertEqual(len(result), 2)
        self.assertTrue(all(item["tensorStorageSupported"] for item in result))
        self.assertTrue(all(item["nativeComputeSupported"] is False for item in result))
        self.assertEqual(H.registered_accelerator_devices(SimpleNamespace(graph_compiler=object(), api_client=object())), [])

    def test_default_bootstrap_and_lpu_selection_do_not_import_conflicting_or_invented_sdks(self):
        importer = Mock()
        self.assertFalse(B.configure_accelerator_backend(environment={}, importer=importer)["activated"])
        result = B.configure_accelerator_backend(environment={"OMNI_TORCH_ACCELERATOR_BACKEND": "lpu"}, importer=importer)
        importer.assert_not_called()
        self.assertIn("selected vendor", result["warnings"][0])
        self.assertNotIn("Groq", result["warnings"][0])

    def test_rocm_bootstrap_does_not_mistake_cpu_torch_for_an_amd_runtime(self):
        settings = {"OMNI_TORCH_ACCELERATOR_BACKEND": "rocm"}
        cpu = SimpleNamespace(version=SimpleNamespace(hip=None))
        self.assertFalse(B.configure_accelerator_backend(environment=settings, importer=lambda _: cpu)["activated"])
        hip = SimpleNamespace(version=SimpleNamespace(hip="7.2"))
        self.assertTrue(B.configure_accelerator_backend(environment=settings, importer=lambda _: hip)["activated"])

    def test_explicit_known_sdk_activation_imports_only_that_sdk_and_missing_sdk_is_nonfatal(self):
        for backend, package in (("npu", "torch_npu"), ("tpu", "torch_tpu"), ("xpu", "torch")):
            importer = Mock()
            result = B.configure_accelerator_backend(environment={"OMNI_TORCH_ACCELERATOR_BACKEND": backend}, importer=importer)
            importer.assert_called_once_with(package)
            self.assertTrue(result["activated"])
        result = B.configure_accelerator_backend(environment={"OMNI_TORCH_ACCELERATOR_BACKEND": "npu"},
            importer=Mock(side_effect=ImportError("not installed")))
        self.assertFalse(result["activated"])
        self.assertIn("saved brains remain unchanged", result["warnings"][0])
        worker = (ROOT / "engine/worker.py").read_text()
        self.assertLess(worker.index("_ACCELERATOR_BOOTSTRAP = configure_accelerator_backend()"), worker.index("\nimport torch\n"))

    def test_sdk_python_banners_are_diagnostics_not_worker_protocol_output(self):
        output, diagnostics = io.StringIO(), io.StringIO()
        with redirect_stdout(output), redirect_stderr(diagnostics):
            B.configure_accelerator_backend(environment={"OMNI_TORCH_ACCELERATOR_BACKEND": "npu"},
                importer=lambda _name: print("SDK startup banner"))
        self.assertEqual(output.getvalue(), "")
        self.assertIn("SDK startup banner", diagnostics.getvalue())

    def test_explicit_sdk_selection_suppresses_conflicting_torch_autoload_only_during_import(self):
        for prior in (None, "1"):
            with patch.dict(os.environ, {}, clear=True):
                if prior is not None: os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = prior
                seen = []
                B.configure_accelerator_backend(environment={"OMNI_TORCH_ACCELERATOR_BACKEND": "tpu"},
                    importer=lambda _name: seen.append(os.environ.get("TORCH_DEVICE_BACKEND_AUTOLOAD")))
                self.assertEqual(seen, ["0"])
                self.assertEqual(os.environ.get("TORCH_DEVICE_BACKEND_AUTOLOAD"), prior)

    def test_npu_cpu_fallback_is_disabled_before_sdk_and_normal_vendor_autoload(self):
        for backend in (None, "npu"):
            with patch.dict(os.environ, {}, clear=True):
                seen = []
                environment = {} if backend is None else {"OMNI_TORCH_ACCELERATOR_BACKEND": backend}
                B.configure_accelerator_backend(environment=environment,
                    importer=lambda _name: seen.append(os.environ.get("TORCH_NPU_FALLBACK_CPU_DISABLE")))
                self.assertEqual(os.environ["TORCH_NPU_FALLBACK_CPU_DISABLE"], "1")
                self.assertEqual(seen, [] if backend is None else ["1"])

    def test_explicit_cpu_fallback_override_is_preserved_not_mislabeled_native(self):
        with patch.dict(os.environ, {}, clear=True):
            seen = []
            B.configure_accelerator_backend(environment={"OMNI_TORCH_ACCELERATOR_BACKEND": "npu",
                "TORCH_NPU_FALLBACK_CPU_DISABLE": "0"},
                importer=lambda _name: seen.append(os.environ.get("TORCH_NPU_FALLBACK_CPU_DISABLE")))
            self.assertEqual(seen, ["0"])


if __name__ == "__main__": unittest.main()
