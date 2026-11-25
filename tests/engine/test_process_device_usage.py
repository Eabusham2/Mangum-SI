"""Pure process-driver DATA/parser checks. No GPU, tensor, model, CUDA or
subprocess provider is invoked; these are not Main grant/worker receipts.
"""
import importlib.util
import ctypes
import ast
from pathlib import Path
import types
import sys
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("omni_process_device_usage_data",
    ROOT / "engine" / "omni_core" / "process_device_usage.py")
DATA = importlib.util.module_from_spec(spec)
spec.loader.exec_module(DATA)
GPU_A = "GPU-12345678-1234-1234-1234-123456789abc"
GPU_B = "GPU-abcdef12-1234-1234-1234-123456789abc"
PID = 314


def grant(uuid=GPU_A, ordinal=0):
    return {"device_id": "cuda:" + uuid, "execution_device": "cuda:%d" % ordinal,
        "memory_group_id": "cuda:" + uuid, "physicalDeviceUuid": uuid}


def process(pid=PID, used="10 MiB", kind="C+G"):
    return "<process_info><pid>%d</pid><type>%s</type><process_name>DATA</process_name><used_memory>%s</used_memory></process_info>" % (pid, kind, used)


def gpu(uuid=GPU_A, rows=None, mode="TCC", mig="Disabled"):
    if rows is None: rows = process()
    return "<gpu><uuid>%s</uuid><driver_model><current_dm>%s</current_dm></driver_model><mig_mode><current_mig>%s</current_mig></mig_mode><processes>%s</processes></gpu>" % (uuid, mode, mig, rows)


def frame(*devices):
    return ("<?xml version='1.0'?><!DOCTYPE nvidia_smi_log SYSTEM 'nvsmi_device_v12.dtd'><nvidia_smi_log><attached_gpus>%d</attached_gpus>%s</nvidia_smi_log>" % (len(devices), "".join(devices))).encode()


class DataFunction:
    def __init__(self, callback): self.callback, self.calls = callback, 0
    def __call__(self, *args): self.calls += 1; return self.callback(*args)


class NvmlDataLibrary:
    """C ABI-shaped metadata only, never a loaded library or GPU object."""
    def __init__(self, compute=(), graphics=()):
        self.selected = GPU_A
        self.nvmlInit_v2 = DataFunction(lambda: 0)
        def handle(uuid, output):
            self.selected = uuid.decode()
            ctypes.cast(output, ctypes.POINTER(ctypes.c_void_p))[0] = ctypes.c_void_p(123)
            return 0
        def uuid(_handle, output, _size): output.value = self.selected.encode(); return 0
        def table(rows):
            def query(_handle, count_pointer, output):
                count = ctypes.cast(count_pointer, ctypes.POINTER(ctypes.c_uint))
                if output is None:
                    count[0] = len(rows)
                    return 7 if rows else 0
                for index, (pid, used) in enumerate(rows):
                    output[index].pid, output[index].usedGpuMemory = pid, used
                    output[index].gpuInstanceId = output[index].computeInstanceId = (1 << 32) - 1
                count[0] = len(rows)
                return 0
            return DataFunction(query)
        self.nvmlDeviceGetHandleByUUID, self.nvmlDeviceGetUUID = DataFunction(handle), DataFunction(uuid)
        self.nvmlDeviceGetComputeRunningProcesses_v3 = table(compute)
        self.nvmlDeviceGetGraphicsRunningProcesses_v3 = table(graphics)


class ProcessDeviceUsageDataTests(unittest.TestCase):
    def optional_runtime(self, backend, *, allocated=10, reserved=20):
        module = types.SimpleNamespace(is_available=lambda: True, mem_get_info=lambda _index: (512, 1024),
            memory_allocated=lambda _index: allocated, memory_reserved=lambda _index: reserved,
            synchronize=lambda _index: None,
            get_device_properties=lambda _index: types.SimpleNamespace(uuid="fixture", unified_memory=False))
        return types.SimpleNamespace(**{backend: module}, device=lambda value: types.SimpleNamespace(type=value.split(":")[0]))

    def test_optional_registered_allocator_reports_are_not_relabelled_as_driver_usage(self):
        package = types.ModuleType("omni_process_optional_storage_checks")
        package.__path__ = [str(ROOT / "engine/omni_core")]
        with patch.dict(sys.modules, {package.__name__: package}), patch.object(DATA, "__package__", package.__name__), patch.object(DATA, "__spec__", None):
            for backend in ("npu", "tpu", "lpu", "xpu"):
                selected = {"deviceId": backend + ":fixture", "executionDevice": backend + ":0", "memoryGroupId": backend + ":fixture"}
                result = DATA.sample_current_process_device(selected, torch_module=self.optional_runtime(backend), now_ns=123,
                    query_runner=lambda: self.fail("Optional allocator must not query the NVIDIA driver"))
                self.assertEqual(result, {**selected, "allocatedBytes": 20, "measuredAtNs": 123,
                    "usageScope": "process-allocator", "verified": True})
                zero = DATA.sample_current_process_device(selected,
                    torch_module=self.optional_runtime(backend, allocated=0, reserved=0), now_ns=123)
                self.assertEqual(zero["allocatedBytes"], 0)

    def test_optional_allocator_unknown_counters_and_foreign_binding_never_emit_zero(self):
        package = types.ModuleType("omni_process_optional_storage_bad_checks")
        package.__path__ = [str(ROOT / "engine/omni_core")]
        selected = {"deviceId": "npu:fixture", "executionDevice": "npu:0", "memoryGroupId": "npu:fixture"}
        with patch.dict(sys.modules, {package.__name__: package}), patch.object(DATA, "__package__", package.__name__), patch.object(DATA, "__spec__", None):
            for invalid in (None, False, -1, 0.5, float("inf"), 1 << 53):
                with self.subTest(invalid=invalid), self.assertRaises(DATA.DeviceDriverUsageUnavailable):
                    DATA.sample_current_process_device(selected,
                        torch_module=self.optional_runtime("npu", allocated=invalid), now_ns=123)
            with self.assertRaises(DATA.DeviceDriverUsageUnavailable):
                DATA.sample_current_process_device({**selected, "memoryGroupId": "npu:foreign"},
                    torch_module=self.optional_runtime("npu"), now_ns=123)
            with self.assertRaises(DATA.DeviceDriverUsageUnavailable):
                DATA.sample_current_process_device(selected, torch_module=object(), now_ns=123)

    def test_metal_uses_process_driver_counter_only_and_preserves_measured_zero(self):
        calls = []
        metal = types.SimpleNamespace(driver_allocated_memory=lambda: calls.append("driver") or 123456)
        module = types.SimpleNamespace(mps=metal)
        selected = {"deviceId": "mps:0", "executionDevice": "mps", "memoryGroupId": "ram:system"}
        result = DATA.sample_current_process_devices([selected], torch_module=module, now_ns=123,
            query_runner=lambda: self.fail("MPS must not run a CUDA query"))
        self.assertEqual(result, [{**selected, "allocatedBytes": 123456, "measuredAtNs": 123,
            "usageScope": "process-driver", "verified": True}])
        self.assertEqual(calls, ["driver"])
        metal.driver_allocated_memory = lambda: 0
        self.assertEqual(DATA.sample_current_process_device(selected, torch_module=module, now_ns=123)["allocatedBytes"], 0)

    def test_missing_or_invalid_metal_readings_never_become_zero(self):
        selected = {"deviceId": "mps:0", "executionDevice": "mps", "memoryGroupId": "ram:system"}
        for invalid in (None, False, -1, 0.5, float("inf"), (1 << 53)):
            module = types.SimpleNamespace(mps=types.SimpleNamespace(driver_allocated_memory=lambda invalid=invalid: invalid))
            with self.assertRaises(DATA.DeviceDriverUsageUnavailable):
                DATA.sample_current_process_devices([selected], torch_module=module, now_ns=123)
        with self.assertRaises(DATA.DeviceDriverUsageUnavailable):
            DATA.sample_current_process_devices([selected], torch_module=object(), now_ns=123)

    def test_cuda_matches_full_uuid_and_current_driver_pid_in_one_bulk_frame(self):
        calls = []
        payload = frame(gpu(GPU_A, process(PID, "100 B", "G")), gpu(GPU_B, process(PID, "2 MiB", "C")))
        with patch.object(DATA, "_driver_pid", return_value=PID):
            result = DATA.sample_current_process_devices([grant(), grant(GPU_B, 1)], now_ns=123,
                torch_module=object(), query_runner=lambda: calls.append("query") or payload)
        self.assertEqual(calls, ["query"])
        self.assertEqual([row["allocatedBytes"] for row in result], [100, 3 * 1024 ** 2])
        self.assertEqual([row["deviceId"] for row in result], ["cuda:" + GPU_A, "cuda:" + GPU_B])
        self.assertTrue(all(row["usageScope"] == "process-driver" and row["verified"] for row in result))

    def test_driver_display_precision_is_conservative_not_claimed_byte_exact(self):
        self.assertEqual(DATA._display_bytes("0 MiB"), 1024 ** 2)
        self.assertEqual(DATA._display_bytes("10 MiB"), 11 * 1024 ** 2)
        self.assertEqual(DATA._display_bytes("10 B"), 10)
        for value in (None, "N/A", "[Not Supported]", "-1 MiB", "nan MiB", "9999999999999999 GiB"):
            with self.assertRaises(DATA.DeviceDriverUsageUnavailable): DATA._display_bytes(value)

    def test_only_a_complete_supported_driver_frame_and_verified_namespace_can_prove_absence(self):
        payload = frame(gpu(rows=process(999)))
        with self.assertRaises(DATA.DeviceDriverUsageUnavailable):
            DATA.parse_driver_process_frame(payload, [GPU_A], pid=PID)
        self.assertEqual(DATA.parse_driver_process_frame(payload, [GPU_A], pid=PID,
            allow_verified_absence=True), {GPU_A: 0})
        self.assertEqual(DATA.parse_driver_process_frame(frame(gpu(rows="")), [GPU_A], pid=PID,
            allow_verified_absence=True), {GPU_A: 0})

    def test_missing_gpu_wrong_uuid_or_malformed_frame_is_unknown_not_zero(self):
        payloads = [b"", b"<nvidia_smi_log>", frame(), frame(gpu(GPU_B)), frame(gpu(), gpu()),
            frame(gpu()).replace(b"<attached_gpus>1", b"<attached_gpus>2"),
            frame(gpu()).replace(b"<processes>", b"<missing>").replace(b"</processes>", b"</missing>"),
            frame(gpu(rows="N/A")), frame(gpu(rows="Unidentified processes found"))]
        for payload in payloads:
            with self.assertRaises(DATA.DeviceDriverUsageUnavailable):
                DATA.parse_driver_process_frame(payload, [GPU_A], pid=PID, allow_verified_absence=True)

    def test_wddm_mig_multi_process_service_and_unreported_memory_are_not_verified(self):
        for device in (gpu(mode="WDDM"), gpu(mig="Enabled"), gpu(rows=process(kind="M")),
                gpu(rows=process(999, kind="M+C")), gpu(rows=process(used="N/A")), gpu(rows=process(kind="N/A"))):
            with self.assertRaises(DATA.DeviceDriverUsageUnavailable):
                DATA.parse_driver_process_frame(frame(device), [GPU_A], pid=PID, allow_verified_absence=True)
        with self.assertRaises(DATA.DeviceDriverUsageUnavailable):
            DATA.parse_driver_process_frame(frame(gpu(mode="N/A", rows="")), [GPU_A], pid=PID,
                allow_verified_absence=True, require_driver_mode=True)

    def test_graphics_compute_overlap_is_not_double_counted_or_ambiguously_maxed(self):
        self.assertEqual(DATA.parse_driver_process_frame(frame(gpu(rows=process(used="7 B", kind="C+G"))), [GPU_A], pid=PID), {GPU_A: 7})
        with self.assertRaises(DATA.DeviceDriverUsageUnavailable):
            DATA.parse_driver_process_frame(frame(gpu(rows=process(used="7 B", kind="C") + process(used="8 B", kind="G"))), [GPU_A], pid=PID)

    def test_grant_aliases_uuid_binding_and_execution_identity_are_strict(self):
        native = grant()
        self.assertEqual(DATA._grant(native), ("cuda:" + GPU_A, "cuda:0", "cuda:" + GPU_A, GPU_A))
        self.assertEqual(DATA._grant({key: value for key, value in native.items() if key != "physicalDeviceUuid"}), DATA._grant(native))
        invalid = [{**native, "deviceId": "cuda:other"}, {**native, "physicalDeviceUuid": GPU_B},
            {"deviceId": "cuda:0", "executionDevice": "cuda:0", "memoryGroupId": "cuda:0"},
            {**native, "execution_device": "cuda"}, {**native, "execution_device": "npu:0"}]
        for value in invalid:
            with self.assertRaises(DATA.DeviceDriverUsageUnavailable): DATA._grant(value)
        with self.assertRaises(DATA.DeviceDriverUsageUnavailable): DATA.sample_current_process_devices([native, native], now_ns=123)

    def test_provider_failure_namespace_ambiguity_or_missing_counter_does_not_emit_partial_coverage(self):
        def failed(): raise OSError("provider unavailable")
        with patch.object(DATA, "_driver_pid", return_value=PID):
            with self.assertRaises(DATA.DeviceDriverUsageUnavailable):
                DATA.sample_current_process_devices([grant()], now_ns=123, query_runner=failed)
        with patch.object(DATA, "_driver_pid", side_effect=DATA.DeviceDriverUsageUnavailable("namespace unknown")):
            with self.assertRaises(DATA.DeviceDriverUsageUnavailable):
                DATA.sample_current_process_devices([grant()], now_ns=123, query_runner=lambda: self.fail("PID identity precedes query"))
        metal = {"deviceId": "mps:0", "executionDevice": "mps", "memoryGroupId": "ram:system"}
        with patch.object(DATA, "_driver_pid", return_value=PID):
            with self.assertRaises(DATA.DeviceDriverUsageUnavailable):
                DATA.sample_current_process_devices([grant(), metal], torch_module=object(), now_ns=123, query_runner=lambda: frame(gpu()))

    def test_bounds_timestamp_and_xml_entity_validation_are_data_only(self):
        for stamp in (0, -1, True, None, 1.2, 1 << 63):
            with self.assertRaises(DATA.DeviceDriverUsageUnavailable): DATA.sample_current_process_devices([], now_ns=stamp)
        with self.assertRaises(DATA.DeviceDriverUsageUnavailable):
            DATA.parse_driver_process_frame(b"x" * (DATA.MAX_DRIVER_OUTPUT_BYTES + 1), [GPU_A], pid=PID)
        with self.assertRaises(DATA.DeviceDriverUsageUnavailable):
            DATA.parse_driver_process_frame(b'<!DOCTYPE nvidia_smi_log [<!ENTITY x "boom">]><nvidia_smi_log/>', [GPU_A], pid=PID)
        source = (ROOT / "engine/omni_core/process_device_usage.py").read_text()
        self.assertIn("query_runner=None", source)
        self.assertNotIn("subprocess", source)
        self.assertNotIn("find_library", source)
        # Documentation URLs are not CUDA operations. Check executable call
        # targets instead of dumping the entire source for an inert link.
        direct_cuda = [ast.unparse(node.func) for node in ast.walk(ast.parse(source))
            if isinstance(node, ast.Call) and ast.unparse(node.func).startswith("torch.cuda.")]
        self.assertEqual(direct_cuda, [])
        self.assertNotIn("memory_reserved(", source)
        self.assertNotIn("memory_allocated(", source)

    def test_default_nvml_process_query_is_byte_exact_and_deduplicates_compute_graphics(self):
        library = NvmlDataLibrary(compute=[(PID, 100)], graphics=[(PID, 125)])
        provider = DATA._NvmlProvider(library)
        with patch.object(DATA, "_driver_pid", return_value=PID), patch.object(DATA, "_NVML_PROVIDER", provider), patch.dict(DATA.os.environ, {}, clear=True):
            result = DATA.sample_current_process_devices([grant()], torch_module=object(), now_ns=123)
        self.assertEqual(result[0]["allocatedBytes"], 125)
        self.assertGreater(library.nvmlDeviceGetComputeRunningProcesses_v3.calls, 0)
        self.assertGreater(library.nvmlDeviceGetGraphicsRunningProcesses_v3.calls, 0)
        if ctypes.sizeof(ctypes.c_void_p) == 8:
            self.assertEqual(ctypes.sizeof(DATA._NvmlProcessInfo), 24)
            self.assertEqual([getattr(DATA._NvmlProcessInfo, name).offset for name in
                ("pid", "usedGpuMemory", "gpuInstanceId", "computeInstanceId")], [0, 8, 16, 20])

    def test_nvml_complete_empty_tables_prove_zero_and_graphics_only_memory_is_included(self):
        provider = DATA._NvmlProvider(NvmlDataLibrary())
        self.assertEqual(provider.sample([GPU_A], PID), {GPU_A: 0})
        provider = DATA._NvmlProvider(NvmlDataLibrary(graphics=[(PID, 1234)]))
        self.assertEqual(provider.sample([GPU_A], PID), {GPU_A: 1234})

    def test_nvml_function_absence_errors_not_available_and_repeated_pid_fail_closed(self):
        missing = NvmlDataLibrary()
        del missing.nvmlDeviceGetGraphicsRunningProcesses_v3
        with self.assertRaises(DATA.DeviceDriverUsageUnavailable): DATA._NvmlProvider(missing)
        for code in (3, 4, 9, 15, 999):
            library = NvmlDataLibrary()
            library.nvmlDeviceGetComputeRunningProcesses_v3 = DataFunction(lambda *_args, code=code: code)
            with self.assertRaises(DATA.DeviceDriverUsageUnavailable): DATA._NvmlProvider(library).sample([GPU_A], PID)
        for rows in ([(PID, (1 << 64) - 1)], [(PID, 3), (PID, 4)]):
            with self.assertRaises(DATA.DeviceDriverUsageUnavailable):
                DATA._NvmlProvider(NvmlDataLibrary(compute=rows)).sample([GPU_A], PID)

    def test_nvml_v2_fallback_has_the_same_pinned_header_abi(self):
        library = NvmlDataLibrary(compute=[(PID, 9)])
        library.nvmlDeviceGetComputeRunningProcesses_v2 = library.nvmlDeviceGetComputeRunningProcesses_v3
        library.nvmlDeviceGetGraphicsRunningProcesses_v2 = library.nvmlDeviceGetGraphicsRunningProcesses_v3
        del library.nvmlDeviceGetComputeRunningProcesses_v3, library.nvmlDeviceGetGraphicsRunningProcesses_v3
        self.assertEqual(DATA._NvmlProvider(library).sample([GPU_A], PID), {GPU_A: 9})

    def test_nvml_count_growth_and_record_limits_are_bounded_not_partial_zero(self):
        def growing(_handle, count_pointer, _output):
            count = ctypes.cast(count_pointer, ctypes.POINTER(ctypes.c_uint))
            count[0] += 1
            return 7
        library = NvmlDataLibrary()
        library.nvmlDeviceGetComputeRunningProcesses_v3 = DataFunction(growing)
        with self.assertRaises(DATA.DeviceDriverUsageUnavailable): DATA._NvmlProvider(library).sample([GPU_A], PID)
        self.assertEqual(library.nvmlDeviceGetComputeRunningProcesses_v3.calls, DATA.NVML_RESIZE_ATTEMPTS + 1)
        def oversized(_handle, count_pointer, _output):
            ctypes.cast(count_pointer, ctypes.POINTER(ctypes.c_uint))[0] = DATA.MAX_NVML_PROCESSES + 1
            return 7
        library = NvmlDataLibrary()
        library.nvmlDeviceGetComputeRunningProcesses_v3 = DataFunction(oversized)
        with self.assertRaises(DATA.DeviceDriverUsageUnavailable): DATA._NvmlProvider(library).sample([GPU_A], PID)

    def test_nvml_uuid_reverification_wddm_and_unavailable_library_remain_unknown(self):
        library = NvmlDataLibrary()
        library.nvmlDeviceGetUUID = DataFunction(lambda _handle, output, _size: setattr(output, "value", GPU_B.encode()) or 0)
        with self.assertRaises(DATA.DeviceDriverUsageUnavailable): DATA._NvmlProvider(library).sample([GPU_A], PID)
        library = NvmlDataLibrary()
        def wddm(_handle, current, pending):
            ctypes.cast(current, ctypes.POINTER(ctypes.c_uint))[0] = 0
            ctypes.cast(pending, ctypes.POINTER(ctypes.c_uint))[0] = 0
            return 0
        library.nvmlDeviceGetDriverModel = DataFunction(wddm)
        with self.assertRaises(DATA.DeviceDriverUsageUnavailable): DATA._NvmlProvider(library).sample([GPU_A], PID, windows=True)
        with patch.object(DATA.ctypes, "CDLL", side_effect=OSError("driver library missing")):
            with self.assertRaises(DATA.DeviceDriverUsageUnavailable): DATA._load_nvml()

    def test_blocked_native_query_cannot_spawn_a_child_or_additional_sampler_work(self):
        DATA._NVML_LOCK.acquire()
        try:
            with self.assertRaises(DATA.DeviceDriverUsageUnavailable): DATA.query_nvml_process_usage([GPU_A], pid=PID)
        finally: DATA._NVML_LOCK.release()


if __name__ == "__main__": unittest.main()
