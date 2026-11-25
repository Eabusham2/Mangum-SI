"""Current-process driver residency, without creating a CUDA context/model.

MPS uses PyTorch's existing process-wide Metal driver counter. CUDA uses the
installed NVML library in-process, without a CUDA context or reporter child.
Metadata buffers/retries are bounded; a native driver call itself cannot be
safely killed. Its daemon reporter must expire stale samples and stop its
join cooperatively rather than claiming OS isolation of a blocked driver.
The optional XML fixture/parser uses conservative display-unit rounding.
Missing/unsupported/ambiguous observations are errors, never invented zero.
Optional registered Torch NPU/TPU/LPU/XPU interfaces report only their current
process allocator's measured reserved/allocated maximum, never driver usage.

Provider references:
https://docs.pytorch.org/docs/stable/generated/torch.mps.driver_allocated_memory.html
https://docs.nvidia.com/deploy/nvidia-smi/#processes
"""
from __future__ import annotations

from collections.abc import Mapping
import os
import ctypes
from pathlib import Path
import re
import threading
import time
import xml.etree.ElementTree as ET

from device_usage_scope import device_usage_source_kind


MAX_DRIVER_OUTPUT_BYTES = 4 * 1024 * 1024
MAX_NVML_PROCESSES = 16384
NVML_RESIZE_ATTEMPTS = 3
MAX_BYTES = (1 << 53) - 1
_UUID = re.compile(r"GPU-[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\Z")
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9:._-]{0,255}\Z")
_NVML_LOCK = threading.Lock()
_NVML_PROVIDER = None


class DeviceDriverUsageUnavailable(RuntimeError):
    """The reporter must keep this process/device unknown, not store zero."""


def _alias(grant, public, native):
    left, right = grant.get(public), grant.get(native)
    if left is not None and right is not None and left != right:
        raise DeviceDriverUsageUnavailable("Conflicting device-grant identities")
    value = left if left is not None else right
    if type(value) is not str or not _ID.fullmatch(value):
        raise DeviceDriverUsageUnavailable("Missing Main device-grant identity")
    return value


def _grant(grant, *, hip=False):
    if not isinstance(grant, Mapping): raise DeviceDriverUsageUnavailable("Invalid Main device grant")
    device = _alias(grant, "deviceId", "device_id")
    execution = _alias(grant, "executionDevice", "execution_device")
    group = _alias(grant, "memoryGroupId", "memory_group_id")
    try: scope = device_usage_source_kind(execution)
    except ValueError as error:
        raise DeviceDriverUsageUnavailable("No verified process driver/allocator provider for the selected device") from error
    if scope == "process-allocator" and not device.startswith(execution.split(":", 1)[0] + ":"):
        raise DeviceDriverUsageUnavailable("Optional allocator device differs from its backend identity")
    uuid = None
    if execution.startswith("cuda:"):
        if hip:
            if not device.startswith("cuda:") or not device[len("cuda:"):]:
                raise DeviceDriverUsageUnavailable("HIP sampling needs its Main-bound physical device identity")
            return device, execution, group, device
        uuid = grant.get("physicalDeviceUuid")
        bound = device[len("cuda:"):] if device.startswith("cuda:") else None
        if uuid is None and type(bound) is str and _UUID.fullmatch(bound): uuid = bound
        if type(uuid) is not str or not _UUID.fullmatch(uuid):
            raise DeviceDriverUsageUnavailable("CUDA sampling needs a Main-bound physical GPU UUID, not an ordinal")
        uuid = "GPU-" + uuid[4:].lower()
        if type(bound) is str and _UUID.fullmatch(bound) and "GPU-" + bound[4:].lower() != uuid:
            raise DeviceDriverUsageUnavailable("CUDA UUID differs from its Main device identity")
    return device, execution, group, uuid


class _NvmlProcessInfo(ctypes.Structure):
    # NVIDIA nvml.h: nvmlProcessInfo_v2_t / nvmlProcessInfo_t (v2/v3 APIs).
    _fields_ = [("pid", ctypes.c_uint), ("usedGpuMemory", ctypes.c_ulonglong),
        ("gpuInstanceId", ctypes.c_uint), ("computeInstanceId", ctypes.c_uint)]


def _api(library, names, arguments):
    for name in names:
        try: function = getattr(library, name)
        except AttributeError: continue
        function.argtypes, function.restype = arguments, ctypes.c_int
        return function
    raise DeviceDriverUsageUnavailable("Installed NVML lacks the required process-driver function")


def _nvml_ok(code):
    if code != 0: raise DeviceDriverUsageUnavailable("NVML process-driver query is unavailable (status %s)" % code)


class _NvmlProvider:
    def __init__(self, library):
        self.library = library
        initialize = _api(library, ("nvmlInit_v2",), [])
        self.handle = _api(library, ("nvmlDeviceGetHandleByUUID",), [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)])
        self.uuid = _api(library, ("nvmlDeviceGetUUID",), [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint])
        arguments = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint), ctypes.POINTER(_NvmlProcessInfo)]
        self.compute = _api(library, ("nvmlDeviceGetComputeRunningProcesses_v3", "nvmlDeviceGetComputeRunningProcesses_v2"), arguments)
        self.graphics = _api(library, ("nvmlDeviceGetGraphicsRunningProcesses_v3", "nvmlDeviceGetGraphicsRunningProcesses_v2"), arguments)
        _nvml_ok(initialize())  # NVML initialization is not CUDA context creation.

    def processes(self, function, handle):
        count = ctypes.c_uint(0)
        code = function(handle, ctypes.byref(count), None)
        if code == 0 and count.value == 0: return {}
        if code not in (0, 7): _nvml_ok(code)  # NVML_ERROR_INSUFFICIENT_SIZE = 7.
        for _attempt in range(NVML_RESIZE_ATTEMPTS):
            if not 0 < count.value <= MAX_NVML_PROCESSES:
                raise DeviceDriverUsageUnavailable("NVML process-list metadata exceeds its bound")
            capacity = min(MAX_NVML_PROCESSES, count.value + 16)
            values = (_NvmlProcessInfo * capacity)()
            count = ctypes.c_uint(capacity)
            code = function(handle, ctypes.byref(count), values)
            if code == 7: continue
            _nvml_ok(code)
            if count.value > capacity: raise DeviceDriverUsageUnavailable("NVML returned an incomplete process list")
            result = {}
            for row in values[:count.value]:
                used = int(row.usedGpuMemory)
                if not 0 < row.pid < (1 << 32) or used > MAX_BYTES:
                    # Includes NVML_VALUE_NOT_AVAILABLE (unsigned -1/WDDM).
                    raise DeviceDriverUsageUnavailable("NVML per-process memory is not available")
                if row.pid in result:
                    raise DeviceDriverUsageUnavailable("NVML repeated an ambiguous process/instance allocation")
                result[row.pid] = used
            return result
        raise DeviceDriverUsageUnavailable("NVML process list kept changing beyond its retry bound")

    def sample(self, uuids, pid, *, windows=False):
        result = {}
        for expected in dict.fromkeys(uuids):
            handle = ctypes.c_void_p()
            _nvml_ok(self.handle(expected.encode("ascii"), ctypes.byref(handle)))
            actual = ctypes.create_string_buffer(96)
            _nvml_ok(self.uuid(handle, actual, len(actual)))
            observed = actual.value.decode("ascii", "strict")
            if not _UUID.fullmatch(observed) or "GPU-" + observed[4:].lower() != expected:
                raise DeviceDriverUsageUnavailable("NVML handle differs from the Main physical UUID")
            if windows:
                mode = _api(self.library, ("nvmlDeviceGetDriverModel_v2", "nvmlDeviceGetDriverModel"),
                    [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint), ctypes.POINTER(ctypes.c_uint)])
                current, pending = ctypes.c_uint(), ctypes.c_uint()
                _nvml_ok(mode(handle, ctypes.byref(current), ctypes.byref(pending)))
                if current.value not in (1, 2): raise DeviceDriverUsageUnavailable("WDDM process-driver memory is unavailable")
            compute = self.processes(self.compute, handle)
            graphics = self.processes(self.graphics, handle)
            # NVIDIA defines usedGpuMemory as all memory used by the app in
            # each list. Compute+graphics overlap is not two allocations.
            matches = [rows[pid] for rows in (compute, graphics) if pid in rows]
            result[expected] = max(matches) if matches else 0
        return result


def _load_nvml():
    if os.name == "nt":
        roots = [Path(os.environ.get("SystemRoot", "C:/Windows")) / "System32/nvml.dll",
            Path(os.environ.get("ProgramW6432", "C:/Program Files")) / "NVIDIA Corporation/NVSMI/nvml.dll"]
    else: roots = ["libnvidia-ml.so.1"]
    for path in roots:
        try: return _NvmlProvider(ctypes.CDLL(str(path)))
        except OSError: continue
    raise DeviceDriverUsageUnavailable("Installed NVML process-driver provider is unavailable")


def query_nvml_process_usage(uuids, *, pid):
    global _NVML_PROVIDER
    if os.environ.get("CUDA_MPS_PIPE_DIRECTORY"):
        raise DeviceDriverUsageUnavailable("CUDA MPS client ownership needs its exact process-driver provider")
    if not _NVML_LOCK.acquire(blocking=False):
        raise DeviceDriverUsageUnavailable("A current native driver query is still running")
    try:
        if _NVML_PROVIDER is None: _NVML_PROVIDER = _load_nvml()
        return _NVML_PROVIDER.sample(uuids, pid, windows=os.name == "nt")
    finally: _NVML_LOCK.release()


def _display_bytes(text):
    match = re.fullmatch(r"\s*([0-9]{1,16})\s+(B|KiB|MiB|GiB)\s*", text or "")
    if match is None: raise DeviceDriverUsageUnavailable("NVIDIA per-process memory is not reported")
    unit = {"B": 1, "KiB": 1024, "MiB": 1024 ** 2, "GiB": 1024 ** 3}[match[2]]
    value = int(match[1]) * unit + (unit if unit > 1 else 0)
    if value > MAX_BYTES: raise DeviceDriverUsageUnavailable("NVIDIA driver byte count exceeds exact accounting")
    return value


def parse_driver_process_frame(payload, physical_uuids, *, pid, allow_verified_absence=False, require_driver_mode=False):
    """Pure complete-frame parser. Empty/missing frames do not prove zero."""
    if type(pid) is not int or not 0 < pid < (1 << 32):
        raise DeviceDriverUsageUnavailable("Process driver PID is unavailable")
    if type(payload) is str: payload = payload.encode("utf8")
    if type(payload) is not bytes or not 0 < len(payload) <= MAX_DRIVER_OUTPUT_BYTES:
        raise DeviceDriverUsageUnavailable("NVIDIA process-driver frame is missing or oversized")
    if b"<!ENTITY" in payload.upper() or re.search(br"<!DOCTYPE[^>]*\[", payload, re.I):
        raise DeviceDriverUsageUnavailable("NVIDIA XML frame contains an unsupported entity definition")
    try: root = ET.fromstring(payload)
    except ET.ParseError as error: raise DeviceDriverUsageUnavailable("NVIDIA process-driver XML is incomplete") from error
    count = root.findtext("attached_gpus")
    devices = root.findall("gpu")
    if root.tag != "nvidia_smi_log" or count is None or not count.isdecimal() or int(count) != len(devices):
        raise DeviceDriverUsageUnavailable("NVIDIA process-driver device coverage is incomplete")
    by_uuid = {}
    for device in devices:
        uuid = device.findtext("uuid")
        if type(uuid) is not str or not _UUID.fullmatch(uuid):
            raise DeviceDriverUsageUnavailable("NVIDIA physical device identity is unavailable")
        uuid = "GPU-" + uuid[4:].lower()
        if uuid in by_uuid: raise DeviceDriverUsageUnavailable("NVIDIA physical device identity is duplicated")
        by_uuid[uuid] = device
    result = {}
    for uuid in physical_uuids:
        device = by_uuid.get(uuid)
        if device is None: raise DeviceDriverUsageUnavailable("Main-selected GPU UUID is absent from the driver frame")
        mode = (device.findtext("driver_model/current_dm") or "").strip().upper()
        if "WDDM" in mode or require_driver_mode and mode not in {"TCC", "MCDM"}:
            raise DeviceDriverUsageUnavailable("WDDM does not provide verified process-driver memory")
        if (device.findtext("mig_mode/current_mig") or "").strip().lower() == "enabled":
            raise DeviceDriverUsageUnavailable("MIG process attribution needs its own exact instance provider")
        lists = device.findall("processes")
        if len(lists) != 1 or (lists[0].text or "").strip():
            raise DeviceDriverUsageUnavailable("NVIDIA process list is not a complete supported frame")
        found = None
        for row in lists[0]:
            process_pid, kind = row.findtext("pid"), row.findtext("type")
            if (row.tag != "process_info" or process_pid is None or not process_pid.isdecimal()
                    or not 0 < int(process_pid) < (1 << 32) or not kind):
                raise DeviceDriverUsageUnavailable("NVIDIA contains an unidentified or malformed process")
            if "M" in kind.upper():
                raise DeviceDriverUsageUnavailable("CUDA Multi-Process Service obscures per-client driver ownership")
            if kind not in {"C", "G", "C+G", "O"}:
                raise DeviceDriverUsageUnavailable("NVIDIA process classification is unavailable")
            used = _display_bytes(row.findtext("used_memory"))
            if int(process_pid) == pid:
                if found is not None: raise DeviceDriverUsageUnavailable("NVIDIA repeats an ambiguous process/context allocation")
                found = used
        if found is None:
            if not allow_verified_absence: raise DeviceDriverUsageUnavailable("Missing PID is not verified zero")
            found = 0  # Only a complete supported frame + verified PID namespace may prove absence.
        result[uuid] = found
    return result


def _driver_pid():
    pid = os.getpid()
    if os.name == "posix" and Path("/proc/self/status").exists():
        try:
            status = Path("/proc/self/status").read_text()
            fields = next((line.split()[1:] for line in status.splitlines() if line.startswith("NSpid:")), [])
            if fields and all(value.isdecimal() for value in fields) and int(fields[-1]) == pid and len(fields) > 1:
                return int(fields[0])
            release = os.uname().release.lower()
            cgroup = Path("/proc/1/cgroup").read_text()
            if (Path("/.dockerenv").exists() or os.environ.get("container") or "microsoft" in release
                    or "wsl" in release or any(name in cgroup for name in ("docker", "kubepods", "containerd", "libpod"))):
                raise DeviceDriverUsageUnavailable("CUDA process-driver PID namespace cannot be verified")
        except OSError as error: raise DeviceDriverUsageUnavailable("CUDA process-driver PID identity is unavailable") from error
    return pid


def native_reservation_counter(torch_module, execution):
    """Native caching allocator's cumulative physical reservation bytes.

    This is CPU allocator metadata, not a driver query or device synchronize.
    cudaMallocAsync does not provide these meaningful native-allocator stats.
    The monotonic counter bounds allocations AFTER a daemon driver sample,
    including A→B→A allocator occupancy changes without subtracting guessed
    simultaneous readings. Unsupported counters are unavailable, never zero.
    https://docs.pytorch.org/docs/2.10/generated/torch.cuda.memory.memory_stats.html
    """
    if not isinstance(execution, str) or re.fullmatch(r"cuda:[0-9]+", execution) is None:
        return None
    if any(os.environ.get(name) not in (None, "0") for name in
            ("PYTORCH_NO_CUDA_MEMORY_CACHING", "PYTORCH_NO_HIP_MEMORY_CACHING")):
        return None
    try:
        cuda = torch_module.cuda
        initialized = getattr(cuda, "is_initialized", None)
        if not callable(initialized) or initialized() is not True: return None
        backend = getattr(getattr(cuda, "memory", None), "get_allocator_backend", None)
        if not callable(backend): backend = getattr(cuda, "get_allocator_backend", None)
        if not callable(backend) or backend() != "native": return None
        stats = cuda.memory_stats(execution)
        value = stats.get("reserved_bytes.all.allocated")
        return value if type(value) is int and 0 <= value <= MAX_BYTES else None
    except (AttributeError, RuntimeError, ValueError, TypeError, OSError):
        return None


def sample_current_process_devices(grants, *, torch_module=None, now_ns=time.time_ns, query_runner=None):
    """Return scope-correct current-process observations, or remain unknown.

    The reporter maps measuredAtNs/verified to its ledger field names. Actual
    Main PID/birth/grant coverage remains the ledger's independent authority.
    """
    if not isinstance(grants, (list, tuple)): raise DeviceDriverUsageUnavailable("Device grants must be an observed list")
    hip = bool(getattr(getattr(torch_module, "version", None), "hip", None))
    selected = [_grant(grant, hip=hip) for grant in grants]
    if len({row[1] for row in selected}) != len(selected):
        raise DeviceDriverUsageUnavailable("Duplicate selected execution-device identity")
    stamp = now_ns() if callable(now_ns) else now_ns
    if type(stamp) is not int or not 0 < stamp < (1 << 63): raise DeviceDriverUsageUnavailable("Driver observation time is unavailable")
    # Captured BEFORE the potentially slow vendor query. A later caller may
    # add every subsequent physical reservation to the measured driver bytes,
    # a conservative upper bound which does not double all resident VRAM.
    reservation_counters = {row[1]: native_reservation_counter(torch_module, row[1]) for row in selected}
    cuda = [row[3] for row in selected if row[3] is not None]
    cuda_usage = {}
    if cuda:
        pid = _driver_pid()
        try:
            if hip:
                if query_runner is not None:
                    raise DeviceDriverUsageUnavailable("NVIDIA XML cannot prove AMD process VRAM ownership")
                from .hip_process_usage import query_amdsmi_process_usage
                cuda_usage = query_amdsmi_process_usage(cuda, pid=pid)
            elif query_runner is None: cuda_usage = query_nvml_process_usage(cuda, pid=pid)
            else:
                payload = query_runner()  # Explicit DATA/manual XML provider only.
                cuda_usage = parse_driver_process_frame(payload, cuda, pid=pid, allow_verified_absence=True,
                    require_driver_mode=os.name == "nt")
        except DeviceDriverUsageUnavailable: raise
        except (OSError, RuntimeError, ValueError) as error:
            raise DeviceDriverUsageUnavailable("NVIDIA process-driver query failed") from error
    metal = None
    if any(row[1] == "mps" for row in selected):
        try: metal = torch_module.mps.driver_allocated_memory()
        except (AttributeError, RuntimeError, OSError, TypeError) as error:
            raise DeviceDriverUsageUnavailable("Metal process-driver residency is unavailable") from error
        if type(metal) is not int or not 0 <= metal <= MAX_BYTES:
            raise DeviceDriverUsageUnavailable("Metal process-driver residency is not an exact byte count")
    result = []
    for device, execution, group, uuid in selected:
        scope = device_usage_source_kind(execution)
        if scope == "process-allocator":
            try:
                from .accelerator_storage import optional_device_snapshot
                snapshot = optional_device_snapshot(torch_module, execution)
            except (AttributeError, RuntimeError, ValueError, OSError, TypeError, ImportError) as error:
                raise DeviceDriverUsageUnavailable("Optional process allocator residency is unavailable") from error
            if (snapshot.get("id") != device or snapshot.get("executionDevice") != execution
                    or snapshot.get("memoryGroupId") != group or snapshot.get("tensorStorageSupported") is not True
                    or any(type(snapshot.get(key)) is not int or not 0 <= snapshot[key] <= MAX_BYTES
                        for key in ("allocatedBytes", "reservedBytes"))):
                raise DeviceDriverUsageUnavailable("Optional allocator sample differs from its Main-bound storage interface")
            used = max(snapshot["allocatedBytes"], snapshot["reservedBytes"])
        else:
            used = metal if execution == "mps" else cuda_usage[uuid]
        counter = reservation_counters[execution]
        result.append({"deviceId": device, "executionDevice": execution, "memoryGroupId": group,
            "allocatedBytes": used, "measuredAtNs": stamp, "usageScope": scope, "verified": True,
            **({"nativeReservationCounter": counter} if counter is not None and scope == "process-driver" else {})})
    return result


def sample_current_process_device(grant, **options):
    return sample_current_process_devices([grant], **options)[0]
