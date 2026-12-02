"""Use the packaged CUDA projection in a CPU-only Torch worker.

NVML observes discrete capacity. Integrated GPUs use the existing host RAM
pool; Windows additionally uses the exact CUDA adapter's live WDDM budget.
"""
import ctypes as C
from pathlib import Path
import sys
from threading import get_ident
from time import monotonic
from uuid import UUID

from .mini_cuda_packed_runtime import (_NATIVE, _activity_allocation, _layout_allocation, _CudaTileUnrepresentable,
    inspect_mini_cuda_artifact, mini_cuda_artifact_identity, mini_cuda_artifact_present)
from .mini_projection_abi import kernel_payload


_ARENA = 8 * 1024 * 1024
_COLD = 384 * 1024 * 1024
_SAFE_BYTES = (1 << 53) - 1
_LIBRARY = None


def direct_artifact():
    """Host ABI presence only; does not open a GPU or initialize a context."""
    global _LIBRARY
    if sys.platform not in ("win32", "linux") or not mini_cuda_artifact_present():
        return None
    import torch

    # Never share/reset a primary CUDA context with a Torch CUDA worker.
    if getattr(torch.version, "cuda", None) or getattr(torch.version, "hip", None):
        return None
    try:
        if _LIBRARY is not None:
            _LIBRARY[1].require_current()
            return _LIBRARY
        artifact = inspect_mini_cuda_artifact(_NATIVE)
        library = C.CDLL(str(artifact.binary))
        artifact.require_current()
        pointer, u32, u64 = C.c_void_p, C.c_uint32, C.c_uint64
        signatures = {
            "abi": [], "devices": [], "uuid": [C.c_int, pointer],
            "open": [C.c_int, C.c_size_t, C.POINTER(pointer)],
            "project": [pointer, pointer, u64, u32, u32, u32, u32, u32, pointer, u64, pointer, u64, u64],
            "close": [pointer],
        }
        if sys.platform in ("linux", "win32"):
            signatures.update(unified_uuid=[C.c_int, pointer], open_unified=[C.c_int, pointer, C.c_size_t, C.POINTER(pointer)])
        if sys.platform == "win32":
            signatures["windows_budget"] = [C.c_int, pointer, C.POINTER(u64), C.POINTER(u64)]
        api = {}
        for key, args in signatures.items():
            call = getattr(library, f"omni_mini_cuda_direct_{key}")
            call.argtypes, call.restype = args, C.c_int
            api[key] = call
        if api["abi"]() != 1:
            return None
        _LIBRARY = api, artifact
        return _LIBRARY
    except (AttributeError, TypeError, ValueError, OSError):
        # Do not DL-reload a previously mapped binary whose source changed.
        return None


class _Memory(C.Structure):
    _fields_ = [(name, C.c_ulonglong) for name in ("total", "free", "used")]


def _bind(library, name, args):
    fn = getattr(library, name)
    fn.argtypes, fn.restype = args, C.c_int
    return fn


def _nvml_library():
    if sys.platform != "win32":
        return C.CDLL("libnvidia-ml.so.1")
    try:
        return C.CDLL("nvml.dll", winmode=0x800)  # DCH: System32 only.
    except OSError:
        # Standard NVIDIA installs can use the NVSMI directory instead.
        # Discover actual Program Files through Windows, never through PATH.
        shell = C.WinDLL("shell32.dll", winmode=0x800)
        folder = shell.SHGetFolderPathW
        folder.argtypes = [C.c_void_p, C.c_int, C.c_void_p, C.c_uint, C.c_wchar_p]
        folder.restype = C.c_long
        target = C.create_unicode_buffer(260)
        if folder(None, 0x26, None, 0, target) != 0 or not Path(target.value).is_absolute():
            raise OSError("Windows Program Files is unavailable")
        library = Path(target.value) / "NVIDIA Corporation" / "NVSMI" / "nvml.dll"
        return C.CDLL(str(library), winmode=0x900)


def _nvml_memory(identifier):
    try:
        library = _nvml_library()
        init = _bind(library, "nvmlInit_v2", [])
        shutdown = _bind(library, "nvmlShutdown", [])
        lookup = _bind(library, "nvmlDeviceGetHandleByUUID", [C.c_char_p, C.POINTER(C.c_void_p)])
        read = _bind(library, "nvmlDeviceGetMemoryInfo", [C.c_void_p, C.POINTER(_Memory)])
        if init():
            return None
        try:
            device, value = C.c_void_p(), _Memory()
            if lookup(identifier.encode("ascii"), C.byref(device)) or read(device, C.byref(value)):
                return None
            if 0 <= value.free <= value.total <= (1 << 53) - 1 and value.total > 0:
                return int(value.free), int(value.total)
        finally:
            shutdown()
    except (AttributeError, OSError, ValueError):
        return None


def _identifier(api, index, *, shared=False):
    if shared and not _shared_backend(api):
        return None
    read = api.get("unified_uuid") if shared else api["uuid"]
    raw = C.create_string_buffer(16)
    if read is None or read(index, C.cast(raw, C.c_void_p)) or not any(raw.raw):
        return None
    return "GPU-" + str(UUID(bytes=raw.raw))


def _shared_memory(total, available):
    if type(total) is int and type(available) is int and 0 < total <= _SAFE_BYTES and 0 <= available <= total:
        return available, total
    return None


def _shared_backend(api):
    return (sys.platform == "linux" or sys.platform == "win32" and callable(api.get("windows_budget")))


def _shared_capacity(api, index, identifier, total, available):
    memory = _shared_memory(total, available)
    if memory is None or not _shared_backend(api):
        return None
    if sys.platform == "linux":
        return (*memory, None, None)
    try:
        expected = UUID(identifier.removeprefix("GPU-")).bytes
        budget, used = C.c_uint64(), C.c_uint64()
        if api["windows_budget"](index, C.c_char_p(expected), C.byref(budget), C.byref(used)):
            return None
        if not 0 <= used.value <= budget.value <= _SAFE_BYTES or not budget.value:
            return None
        # DXGI is a process/adapter limit, not an additional physical pool.
        return min(available, budget.value - used.value), total, min(total, budget.value), used.value
    except (OSError, ValueError, TypeError):
        return None


def direct_cuda_topology(cancelled, *, host_total, host_available):
    available = direct_artifact()
    if available is None:
        return []
    api, _artifact = available
    rows = []
    for index in range(max(0, api["devices"]())):
        if cancelled():
            raise InterruptedError("Mini CUDA device discovery stopped")
        identifier = _identifier(api, index)
        shared = False
        memory = _nvml_memory(identifier) if identifier else None
        windows_limit = None
        if identifier is None:
            identifier = _identifier(api, index, shared=True)
            if identifier is not None:
                capacity = _shared_capacity(api, index, identifier, host_total, host_available)
                if capacity is not None:
                    shared, memory, windows_limit = True, capacity[:2], capacity[2]
        if memory is not None:
            free, total = memory
            physical_id = "cuda:" + identifier
            rows.append({"id": physical_id, "label": "NVIDIA CUDA %d · Mini projection" % index, "kind": "gpu", "backend": "cuda",
                "memoryGroupId": "ram:system" if shared else physical_id, "executionDevice": f"cuda:{index}", "unifiedMemory": shared,
                "totalBytes": total, "availableBytes": free, "allocatedBytes": None, "reservedBytes": None,
                "tensorStorageSupported": False, "allocatorLimitSupported": False,
                "nativeComputeSupported": False, "miniCudaDirect": True,
                **({"miniCudaWindowsUma": True, "recommendedLimitBytes": windows_limit} if windows_limit is not None else {})})
    return rows


class _CudaDirectUnretired(RuntimeError):
    def __init__(self, owner):
        super().__init__("The private Mini CUDA context has not retired")
        self.retirement_owner = owner


def _project_on_direct_handle(api, handle, source, activity):
    import torch

    request = _activity_allocation(source, activity)
    layout, batch = source.layout, activity.shape[0]
    if request.device_tensor_bytes + 7 > _ARENA:
        raise _CudaTileUnrepresentable("Mini CUDA projection exceeds the native arena")
    packed = kernel_payload(layout, source.payload)
    out = torch.empty((batch, layout.rows), dtype=torch.float64, device="cpu")
    status = api["project"](handle, C.cast(C.c_char_p(packed), C.c_void_p), len(packed), layout.rows,
        layout.cols, layout.ranks[0], layout.ranks[1] if len(layout.ranks) == 2 else 0, batch,
        activity.data_ptr(), request.input_elements, out.data_ptr(), request.output_elements, request.scratch_elements)
    return status, out


class _DirectSession:
    def __init__(self, payer, grant, artifact):
        self.payer, self.grant = payer, grant
        self.api, self.artifact = artifact
        self.device = grant["execution_device"]
        self.index = int(self.device.split(":", 1)[1])
        self.owner = payer.shared_resource_owner_id
        self.ledger = payer._shared_ledger_instance
        self.shared = grant.get("shared_with_ram") == 1
        self.windows_shared = self.shared and sys.platform == "win32"
        self.windows_baseline_usage, self.windows_poll_at = None, 0.0
        self.handle, self.lease, self.ram_lease = C.c_void_p(), None, None
        self.opening, self.closing = False, False
        self.thread, self.failed = get_ident(), False

    def _observation(self, expected):
        identifier = _identifier(self.api, self.index, shared=True) if self.shared else _identifier(self.api, self.index)
        if expected != self.grant or identifier is None or expected["device_id"] != "cuda:" + identifier:
            raise ValueError("Mini CUDA device no longer matches its saved physical allocation")
        windows_limit, windows_usage = None, None
        if self.shared:
            # reserve_device calls observe inside its SQLite transaction.
            # This host-only read does not touch ResourcePolicy.status or RCC.
            from .offload import _linux_memory, _windows_memory
            if expected["memory_group_id"] != "ram:system":
                raise ValueError("Integrated Mini CUDA requires the original host RAM group")
            observation = _shared_capacity(self.api, self.index, identifier,
                *(_windows_memory() if self.windows_shared else _linux_memory()))
            memory = None if observation is None else observation[:2]
            if observation is not None:
                windows_limit, windows_usage = observation[2:]
        else:
            memory = _nvml_memory(identifier)
        if memory is None:
            raise ValueError("Mini CUDA cannot measure its physical device budget")
        free, total = memory
        ceiling = min(expected["ceiling"], total - total // 10,
            windows_limit if windows_limit is not None else total)
        return {"deviceId": expected["device_id"], "executionDevice": self.device,
            "memoryGroupId": expected["memory_group_id"], "backend": "cuda", "sharedWithRam": self.shared,
            "enabled": True, "capacityMeasured": True, "nativeComputeSupported": True,
            "ceilingBytes": ceiling, "liveCeilingBytes": ceiling, "remainingBytes": free,
            "windowsUsageBytes": windows_usage}

    def open(self):
        required = _ARENA + _COLD
        # Keep the whole promise active through context retirement. The
        # native arena is bounded; the cold allowance covers context setup.
        if self.shared:
            if (not _shared_backend(self.api) or self.thread != get_ident() or self.ram_lease is not None
                    or self.lease is not None or self.handle or self.opening or self.closing):
                raise ValueError("Mini CUDA cannot start another shared-RAM context")
            # This stays pending: native device pages are not necessarily
            # in managed worker RSS and a newer sample must not retire it.
            self.ram_lease = self.payer.reserve_ram(required, "Mini direct CUDA shared arena and context", _optional_coalesced=True)
        self.lease = self.ledger.reserve_device(self.owner, self.device, required, observe=self._observation)
        self.artifact.require_current()
        before = self._observation(self.grant)
        if self.shared:
            if min(before["remainingBytes"], before["ceilingBytes"]) < required:
                raise ValueError("Mini CUDA no longer has its admitted shared RAM available")
            expected = UUID(self.grant["device_id"].removeprefix("cuda:GPU-")).bytes
            self.opening = True
            status = self.api["open_unified"](self.index, C.c_char_p(expected), _ARENA, C.byref(self.handle))
            if status not in (0, 1) or status == 0 and not self.handle:
                raise _CudaDirectUnretired(self)
            self.opening = False
        else:
            status = self.api["open"](self.index, _ARENA, C.byref(self.handle))
        if status:
            raise ValueError("The optional Mini CUDA context or bounded arena was unavailable")
        after = self._observation(self.grant)
        self.windows_baseline_usage = before["windowsUsageBytes"]
        if (before["remainingBytes"] - after["remainingBytes"] > required or self.windows_shared and
                after["windowsUsageBytes"] - self.windows_baseline_usage > required):
            raise ValueError("The Mini CUDA context exceeded its admitted growth")

    def _check_windows_window(self):
        if not self.windows_shared or monotonic() < self.windows_poll_at:
            return
        try:
            current = self._observation(self.grant)
            fits = (current["ceilingBytes"] >= _ARENA + _COLD and
                    current["windowsUsageBytes"] - self.windows_baseline_usage <= _ARENA + _COLD)
        except (ValueError, TypeError, OSError):
            fits = False
        if not fits:
            self.failed = True
            self.close()  # No fallback once work starts unless retirement acknowledges the exact context.
            raise _CudaTileUnrepresentable("Mini CUDA retired after the WDDM budget changed")
        self.windows_poll_at = monotonic() + 0.1

    def close(self):
        if self.closing or self.opening and not self.handle:
            raise _CudaDirectUnretired(self)  # Lost native acknowledgement is not a retirement.
        if self.handle:
            if self.thread != get_ident():
                raise _CudaDirectUnretired(self)
            self.closing = self.shared
            status = self.api["close"](self.handle)
            if not status:
                self.handle.value = None
                self.opening = False
            if status in (0, 1):
                self.closing = False
            if status:
                raise _CudaDirectUnretired(self)
        if self.lease is not None:
            self.lease.release()
            self.lease = None
        if self.ram_lease is not None:
            self.ram_lease.release()
            self.ram_lease = None

    def project(self, source, activity):
        import torch

        if self.failed or self.thread != get_ident() or not self.handle:
            raise _CudaTileUnrepresentable("Mini CUDA no longer owns its admitted live window")
        from .shared_resource_ledger import SharedQuotaPause
        try:
            current_grant = self.ledger.device_grant(self.owner, self.device)
        except SharedQuotaPause:
            current_grant = None
        if current_grant != self.grant:
            self.failed = True
            self.close()
            raise _CudaTileUnrepresentable("Mini CUDA selection changed before the next tile")
        self._check_windows_window()
        self.artifact.require_current()
        status, out = _project_on_direct_handle(self.api, self.handle, source, activity)
        if status == 3:
            self.failed = True
            self.close()  # A failed GPU fence can never return CPU output until actual retirement.
            raise _CudaTileUnrepresentable("Mini CUDA device execution was retired after a driver failure")
        if status or not bool(torch.isfinite(out).all()):
            raise _CudaTileUnrepresentable("Optional Mini CUDA declined this exact projection")
        return out


class _DirectArena:
    def __init__(self, session, shapes, cancelled):
        self.session, self.shapes, self.cancelled = session, shapes, cancelled

    def project(self, source, activity):
        if self.cancelled is not None and self.cancelled():
            raise InterruptedError("Mini CUDA native projection stopped")
        if (source.layout, activity.shape[0]) not in self.shapes:
            raise _CudaTileUnrepresentable("Mini CUDA tile was not included in the admitted direct window")
        return self.session.project(source, activity)


class DirectCudaForward:
    """Use the existing CUDA decoder and exact/faster selection policy."""

    def _artifact_stamp(self):
        return mini_cuda_artifact_identity()

    def _program_current(self, program, stamp):
        return program == stamp and direct_artifact() is not None

    def _program_id(self, program):
        return program

    def window(self, geometry, body, cancelled, *, live=False):
        if self._grant() != self.grant or cancelled is not None and cancelled():
            if cancelled is not None and cancelled():
                raise InterruptedError("Mini CUDA native window stopped")
            return None
        artifacts = direct_artifact()
        if artifacts is None:
            return None
        stamp = self._artifact_stamp()
        if live and not self._program_current(self.program, stamp):
            return None
        shapes = frozenset(geometry)
        allocations = tuple(_layout_allocation(layout, batch) for layout, batch in shapes)
        if not allocations or any(required.device_tensor_bytes + 7 > _ARENA for required in allocations):
            return None
        with self.payer.reserve_ram(max(required.host_workspace_bytes for required in allocations),
                "Mini direct CUDA host transfer", _optional_coalesced=True):
            session = self.runners.get(self.decoder)
            if session is None:
                session = _DirectSession(self.payer, self.grant, artifacts)
                self.runners[self.decoder] = session
                try:
                    session.open()
                except BaseException:
                    self.close_direct()
                    raise
            if session.failed or session.grant != self.grant:
                return None
            result = body(_DirectArena(session, shapes, cancelled))
            if self.program != stamp:
                self.program = stamp
            return result

    def close_direct(self):
        session = self.runners.get(self.decoder)
        if session is not None:
            session.close()
            del self.runners[self.decoder]
