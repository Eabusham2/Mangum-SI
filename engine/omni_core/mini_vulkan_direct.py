"""Verified host-loader and private, RCC-owned Mini Vulkan projection transport."""
import ctypes as C
import os
from pathlib import Path
import platform
import sys
import sysconfig
from threading import RLock, get_ident
from typing import NamedTuple

from .basic_kernel_bindings import capture_basic_kernel_bindings, require_basic_kernel_bindings
from .linux_vulkan_artifacts import (LINUX_LIBRARY, LINUX_MANIFEST, LINUX_SHADER, WINDOWS_LIBRARY,
    WINDOWS_MANIFEST, WINDOWS_SHADER, file_identity, verify_linux_bundle, verify_windows_bundle)


BUFFER_BYTES = 2 * 1024 * 1024 + 65536
WINDOW_BYTES = 64 * 1024 * 1024 + BUFFER_BYTES
HOST_INITIALIZATION_BYTES = 64 * 1024 * 1024
_ROOT = Path(__file__).resolve().parent
_SOURCES = ("packed_vulkan_integer.h", "packed_vulkan_integer.comp", "packed_vulkan_integer.cpp")
_LOADER_OVERRIDES = ("VK_DRIVER_FILES", "VK_ICD_FILENAMES", "VK_ADD_DRIVER_FILES", "VK_LAYER_PATH",
    "VK_ADD_LAYER_PATH", "VK_INSTANCE_LAYERS", "VK_LOADER_LAYERS_ENABLE", "VK_LOADER_LAYERS_ALLOW")
_ARTIFACT, _LOCK = None, RLock()
_CANCEL = C.CFUNCTYPE(C.c_int, C.c_void_p)
_SAFE = (1 << 53) - 1
_DIRECT, _PACKED = "omni_mini_vulkan_", "omni_vulkan_integer_"
_EXPORTS = (tuple(_DIRECT + name for name in ("query", "create", "inspect", "project_i64"))
    + tuple(_PACKED + name for name in ("allocated_bytes", "destroy")))


class _Device(C.Structure):
    _fields_ = [("uuid", C.c_uint8 * 16), ("driver", C.c_uint8 * 16),
        *((name, C.c_uint32) for name in ("vendor", "kind", "heap", "reserved")),
        *((name, C.c_uint64) for name in ("capacity", "budget", "used", "process_used")), ("name", C.c_char * 256)]

    @property
    def eligible(self):
        return (any(self.uuid) and any(self.driver) and self.vendor > 0 and self.kind in (1, 2)
            and self.heap < 16 and self.reserved == 0 and 0 < self.budget <= self.capacity <= _SAFE
            and self.used <= self.process_used <= _SAFE)

    @property
    def shared(self):
        return self.kind == 1  # VkPhysicalDeviceType: integrated, not discrete.

    @property
    def identifier(self):
        return "vulkan:" + bytes(self.uuid).hex()

    @property
    def identity(self):
        return bytes(self.uuid), bytes(self.driver), self.vendor, self.kind, self.heap, self.capacity

    @property
    def room(self):
        return max(0, self.budget - self.used)


class _Artifact(NamedTuple):
    library: object
    bindings: object
    loader: bytes
    shader: bytes
    fingerprint: tuple
    paths: tuple
    stamps: tuple

    def require_current(self):
        if any(os.environ.get(name) for name in _LOADER_OVERRIDES) or _stamps(self.paths) != self.stamps:
            raise ValueError("Mini Vulkan package or trusted system loader changed")

    def functions(self):
        return require_basic_kernel_bindings(self.bindings, self.library)


def _stamps(paths):
    return tuple(file_identity(path) for path in paths)


def direct_artifact():
    """Map an exact compiled shim, not load an ICD or allocate a GPU context."""
    global _ARTIFACT
    if sys.platform not in ("win32", "linux") or any(os.environ.get(name) for name in _LOADER_OVERRIDES):
        return None
    from .trusted_backend_extensions import ordinary_native_observers_qualified
    from .vulkan_packed_integer import source_identity

    if not ordinary_native_observers_qualified():
        return None
    with _LOCK:
        try:
            if _ARTIFACT is not None:
                _ARTIFACT.require_current()
                return _ARTIFACT
            windows = sys.platform == "win32"
            architecture = sysconfig.get_platform().removeprefix("win-") if windows else platform.machine().lower()
            filenames = ((WINDOWS_LIBRARY, WINDOWS_SHADER, WINDOWS_MANIFEST) if windows else
                (LINUX_LIBRARY, LINUX_SHADER, LINUX_MANIFEST))
            paths = tuple(_ROOT / "native" / name for name in filenames) + tuple(_ROOT / "kernels" / name for name in _SOURCES)
            before = _stamps(paths)
            verify = verify_windows_bundle if windows else verify_linux_bundle
            bundle = verify(_ROOT, architecture, source_identity=source_identity)
            loader = b"" if windows else os.fsencode(bundle.loader)
            library = C.CDLL(str(bundle.binary), **({"winmode": 0x900} if windows else {}))
            abi = library.omni_vulkan_integer_abi
            abi.argtypes, abi.restype = [], C.c_int
            p, u32, u64, i64 = C.c_void_p, C.c_uint32, C.c_uint64, C.c_int64
            for name, args in zip(_EXPORTS, ([p, p, p, u32, p], [p, p, u64, p, u64, p], [p, p],
                    [p, p, p, u64, i64, i64, i64, p, p, p], [p, p], [p])):
                function = getattr(library, name)
                function.argtypes, function.restype = args, C.c_int
            if abi() != 1:
                return None
            artifact = _Artifact(library, capture_basic_kernel_bindings(library, _EXPORTS), loader, bundle.shader,
                bundle.fingerprint, (*paths, bundle.loader), (*before, bundle.loader_identity))
            artifact.require_current()
            _ARTIFACT = artifact
            return artifact
        except (OSError, ValueError, RuntimeError, TypeError, AttributeError):
            return None


def _query(artifact, uuid=None):
    artifact.require_current()
    count = C.c_uint32()
    devices = (_Device * (1 if uuid is not None else 32))()
    identity = None if uuid is None else (C.c_uint8 * 16).from_buffer_copy(uuid)
    if artifact.functions()[0](C.c_char_p(artifact.loader), identity, devices, len(devices), C.byref(count)) or count.value > len(devices):
        return ()
    artifact.require_current()
    return tuple(item for item in devices[:count.value] if item.eligible and (uuid is None or bytes(item.uuid) == uuid))


def direct_vulkan_topology(cancelled, *, excluded_vendors=(), host_total, host_available):
    """Discover on the system driver; no VkDevice, queue, buffer, or shader is created."""
    artifact = direct_artifact()
    if artifact is None:
        return []
    if cancelled():
        raise InterruptedError("Mini Vulkan device discovery stopped")
    try:
        devices = _query(artifact)
    except (OSError, ValueError, RuntimeError, TypeError):
        return []
    rows = []
    for item in devices:
        if cancelled():
            raise InterruptedError("Mini Vulkan device discovery stopped")
        if item.vendor in excluded_vendors or item.room < WINDOW_BYTES:
            continue
        total, available = item.capacity, item.room
        if item.shared:
            if (type(host_total) is not int or type(host_available) is not int or host_total < 1
                    or host_available < WINDOW_BYTES):
                continue
            total, available = host_total, min(host_total, host_available, item.room)
        label = "".join(char for char in item.name.decode("utf-8", errors="replace") if char.isprintable()).strip() or "GPU"
        identity = item.identifier
        rows.append({"id": identity, "label": label + " · Vulkan · Mini projection", "kind": "gpu", "backend": "vulkan",
            "memoryGroupId": "ram:system" if item.shared else identity, "executionDevice": identity, "unifiedMemory": item.shared,
            "totalBytes": total, "availableBytes": available, "recommendedLimitBytes": min(item.budget, total),
            "allocatedBytes": None, "reservedBytes": None, "tensorStorageSupported": False, "allocatorLimitSupported": False,
            "nativeComputeSupported": False, "miniVulkanDirect": True})
    return rows


class VulkanSession:
    """Pending native context, device promise and host escrow are retired together."""
    def __init__(self, payer, grant, artifact):
        self.payer, self.grant, self.artifact = payer, grant, artifact
        self.ledger, self.owner = payer._shared_ledger_instance, payer.shared_resource_owner_id
        self.device, self.thread, self.pid = grant["execution_device"], get_ident(), os.getpid()
        self.handle, self.lease, self.ram, self.observed = C.c_void_p(), None, None, None
        self.issuing, self.destroy_unknown, self.ready = False, False, False

    def _observe(self, grant):
        if grant != self.grant:
            raise ValueError("Mini Vulkan lost its exact Main device grant")
        (device,) = _query(self.artifact, bytes.fromhex(self.device.removeprefix("vulkan:")))
        if device.identifier != self.device or bool(grant["shared_with_ram"]) != device.shared:
            raise ValueError("Mini Vulkan device identity or physical memory class changed")
        self.observed = device
        ceiling = min(grant["ceiling"], device.budget)
        return {"deviceId": self.device, "executionDevice": self.device, "memoryGroupId": grant["memory_group_id"],
            "backend": "vulkan", "sharedWithRam": device.shared, "enabled": True, "capacityMeasured": True,
            "nativeComputeSupported": True, "ceilingBytes": ceiling, "liveCeilingBytes": ceiling,
            "remainingBytes": device.room}

    def open(self):
        if self.ram is not None or self.handle.value or self.issuing:
            raise ValueError("Mini Vulkan context already owns an allocation")
        ram_bytes = HOST_INITIALIZATION_BYTES + (WINDOW_BYTES if self.grant["shared_with_ram"] else 0)
        self.ram = self.payer.reserve_ram(ram_bytes, "Mini Vulkan context and shared-heap escrow", _optional_coalesced=True)
        self.lease = self.ledger.reserve_device(self.owner, self.device, WINDOW_BYTES, observe=self._observe)
        self.artifact.require_current()
        shader = (C.c_uint32 * (len(self.artifact.shader) // 4)).from_buffer_copy(self.artifact.shader)
        _, create, inspect, _, allocated, _ = self.artifact.functions()
        self.ram.mark_allocated()  # Mapping/JIT allocations may survive until the next family RSS sample.
        self.issuing = True
        status = create(C.c_char_p(self.artifact.loader), shader, C.sizeof(shader), C.byref(self.observed),
            WINDOW_BYTES, C.byref(self.handle))
        if status in (1, 2) and not self.handle.value:
            self.issuing = False
            raise ValueError("Mini Vulkan could not initialize the accounted device heap")
        if status or not self.handle.value:
            raise RuntimeError("Mini Vulkan context initialization acknowledgement was lost")
        self.issuing = False
        actual, size = _Device(), C.c_uint64()
        if (inspect(self.handle, C.byref(actual)) or not actual.eligible or actual.identity != self.observed.identity
                or actual.used > actual.budget or actual.process_used - self.observed.process_used > WINDOW_BYTES
                or allocated(self.handle, C.byref(size)) or not 0 < size.value <= BUFFER_BYTES):
            raise ValueError("Mini Vulkan context did not confirm its admitted identity and byte envelope")
        self.artifact.require_current()
        self.ready = True

    def close(self):
        if (self.thread != get_ident() or self.pid != os.getpid() or self.destroy_unknown
                or self.issuing and not self.handle.value):
            raise RuntimeError("Mini Vulkan has unacknowledged native custody")
        if self.handle.value:
            destroy = self.artifact.functions()[5]
            self.destroy_unknown = True
            status = destroy(self.handle)
            if status == 5:
                self.destroy_unknown = False  # Native explicitly retained its fence/objects.
                raise RuntimeError("Mini Vulkan device fence remains pending")
            if status:
                raise RuntimeError("Mini Vulkan destruction acknowledgement was lost")
            self.handle.value = None
            self.issuing = self.destroy_unknown = self.ready = False
        if self.lease is not None:
            self.lease.release()
            self.lease = None
        if self.ram is not None:
            self.ram.release()
            self.ram = None

    def project(self, activity, signs, rows, cancelled):
        from .cooperative_projection import ProjectionRetirementPending
        from .mini_optional_projection import MiniOptionalTileUnavailable
        import numpy as np

        if not self.ready or self.destroy_unknown or self.thread != get_ident() or self.pid != os.getpid():
            raise MiniOptionalTileUnavailable("Mini Vulkan context lost its live owner")
        try:
            self.artifact.require_current()
        except (OSError, ValueError) as error:
            raise MiniOptionalTileUnavailable("Mini Vulkan package identity changed before dispatch") from error
        result = np.empty((activity.shape[0], rows), dtype=np.int64)
        errors = []

        def check(_context):
            try:
                cancelled()
            except BaseException as error:
                errors.append(error)
                return 1
            return 0

        callback = _CANCEL(check)
        try:
            status = self.artifact.functions()[3](self.handle, activity.ctypes.data, C.c_char_p(signs),
                len(signs), activity.shape[0], activity.shape[1], rows, result.ctypes.data, C.cast(callback, C.c_void_p), None)
            if status not in (0, 1, 2, 3, 4):
                raise RuntimeError("Mini Vulkan projection has no verified fence")
        except BaseException as error:
            # A lost status may have submitted work. Do not retry the stock
            # operation until the original native owner actually retires.
            try:
                self.close()
            except BaseException as cleanup:
                if isinstance(error, InterruptedError):
                    error.retirement_owner, error.cleanup_error = self, cleanup
                    raise error from cleanup
                raise ProjectionRetirementPending(self, cleanup) from error
            if not isinstance(error, Exception) or isinstance(error, InterruptedError):
                raise
            raise MiniOptionalTileUnavailable("Mini Vulkan refused and retired the exact projection") from error
        if errors:
            raise errors[0]
        if status == 4:
            raise InterruptedError("Mini Vulkan stopped at a completed tile")
        if status:
            raise MiniOptionalTileUnavailable("Mini Vulkan refused an exact packed integer tile")
        return result
