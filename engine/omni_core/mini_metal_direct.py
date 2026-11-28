"""Direct Intel Metal bindings for Mini's private packed projection only."""
from __future__ import annotations

import ctypes as c
from functools import lru_cache
import hashlib
import platform
import re
import sys


_MAX_BYTES = (1 << 53) - 1
_DEVICE_ID = re.compile(r"mps:mini-(?!0{16}$)[0-9a-f]{16}")
_UINT, _POINTER, _DIMS = c.c_uint64, c.c_void_p, c.POINTER(c.c_uint32)


def intel_metal_host():
    return sys.platform == "darwin" and platform.machine().lower() in {"x86_64", "amd64"}


def intel_metal_device_id(value):
    return type(value) is str and _DEVICE_ID.fullmatch(value) is not None


class _Driver:
    def __init__(self, library, shader_sha256):
        def bind(symbol, arguments, result=c.c_int):
            value = getattr(library, "omni_mini_metal_" + symbol + "_v1")
            value.argtypes, value.restype = arguments, result
            return value

        self.library = library
        self.shader_sha256 = shader_sha256
        if bind("abi", [])() != 1:
            raise RuntimeError("Mini direct Metal ABI mismatch")
        self.read = bind("observe", [_UINT, c.POINTER(_UINT)])
        self.create = bind("create", [_UINT, _POINTER, _UINT, _UINT], _POINTER)
        self.destroy = bind("destroy", [_POINTER], None)
        self.allocate = bind("arena", [_POINTER, _DIMS, _UINT], _POINTER)
        self.free = bind("free_arena", [_POINTER], None)
        self.call = bind("project", [_POINTER, _DIMS, _POINTER, _POINTER, _POINTER])

    def observe(self, device_id=None):
        registry = int(device_id.removeprefix("mps:mini-"), 16) if device_id is not None else 0
        frame = (_UINT * 4)()
        if self.read(registry, frame) != 0:
            return None
        tag, recommended, used, shared = frame
        if not tag or registry not in (0, tag) or not 0 < recommended <= _MAX_BYTES or used > _MAX_BYTES or shared not in (0, 1):
            return None
        return {"id": f"mps:mini-{tag:016x}", "recommendedLimitBytes": recommended, "allocatedBytes": used,
                "unifiedMemory": bool(shared)}


@lru_cache(maxsize=1)
def _installed_driver():
    # The existing macOS Mini dylib is already code-signed and checked against
    # its exact compiler payload/source manifest; no runtime C++ toolchain.
    from .mini_native_kernel import installed_mini_cpu_kernel
    verified = installed_mini_cpu_kernel()
    try:
        return _Driver(verified.library, verified.metal_shader_sha256) if verified is not None and verified.metal_shader_sha256 else None
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
        return None


def native_intel_metal_observation(device_id=None):
    if not intel_metal_host() or device_id is not None and not intel_metal_device_id(device_id):
        return None
    driver = _installed_driver()
    return driver.observe(device_id) if driver is not None else None


class _Program:
    def __init__(self, device_id, source, ceiling):
        driver = _installed_driver()
        self.handle, self.driver = None, driver
        registry = int(device_id.removeprefix("mps:mini-"), 16)
        if driver is None or hashlib.sha256(source).hexdigest() != driver.shader_sha256:
            raise RuntimeError("Mini direct Metal rejected shader bytes outside its installed source seal")
        if not (handle := driver.create(registry, source, len(source), ceiling)):
            raise RuntimeError("selected Intel device did not compile Mini's exact Metal program within its current envelope")
        self.handle = handle

    def __del__(self):
        if self.handle is not None:
            self.driver.destroy(self.handle)


class _Arena:
    def __init__(self, program, counts, ceiling):
        self.program = program
        self.handle = program.driver.allocate(program.handle, (c.c_uint32 * 7)(*counts), ceiling)
        if not self.handle:
            raise RuntimeError("selected Intel Metal device did not allocate the admitted tile arena")

    def project(self, dims, payload, activity, result):
        if not self.handle or self.program.driver.call(self.handle, (c.c_uint32 * 5)(*dims), payload,
                activity.data_ptr(), result.data_ptr()) != 0:
            raise RuntimeError("Intel Metal tile was refused or did not complete its actual device fence")
        return result

    def close(self):
        if self.handle:
            self.program.driver.free(self.handle)
            self.handle = None


class DirectMiniMetalResources:
    """A local adapter; generic MPS placements must still use Torch discovery."""

    def __init__(self, grant):
        self.id, self.group = grant["device_id"], grant["memory_group_id"]
        self.shared, self.maximum = bool(grant["shared_with_ram"]), grant["ceiling"]
        self.command_cap = 0

    def _observe(self):
        reading = native_intel_metal_observation(self.id)
        if reading is None or reading["unifiedMemory"] is not self.shared:
            raise RuntimeError("Mini lost its exact physical Intel Metal observation")
        return reading

    def driver_allocated_bytes(self):
        return self._observe()["allocatedBytes"]

    def _entry(self, device, host, *, fresh=False):
        reading = self._observe()
        recommended, used = reading["recommendedLimitBytes"], reading["allocatedBytes"]
        room = max(0, recommended - used)
        verified = host.get("ramAdmissionVerified") is True
        if self.shared:
            resident, safe, budget = (host.get(name) for name in
                ("admissionResidentMemoryBytes", "availableSafeRamBytes", "systemRamBudgetBytes"))
            verified = verified and all(type(value) is int and value >= 0 for value in (resident, safe, budget))
            if verified:
                room = max(0, min(room, safe, budget - resident))
            if host.get("separateOwnerMemoryAccounting") is True:
                owner, global_room = host.get("ownerRamHeadroomBytes"), host.get("globalRamHeadroomBytes")
                verified = verified and host.get("globalMemoryAccountingVerified") is True and all(
                    type(value) is int and value >= 0 for value in (owner, global_room))
                if verified:
                    room = min(room, owner, global_room)
        if not verified or device != "mps":
            raise RuntimeError("Mini Metal cannot measure the original CPU owner's RAM")
        ceiling = min(self.maximum, recommended)
        live = min(ceiling, used + room)
        row = {"id": self.id, "executionDevice": "mps", "backend": "mps", "memoryGroupId": self.group,
               "unifiedMemory": self.shared, "totalBytes": recommended, "recommendedLimitBytes": recommended,
               "availableBytes": room, "allocatedBytes": 0, "reservedBytes": used}
        # No Torch tensors are owned here; all native bytes count as opaque
        # driver residency, never reusable Torch allocator cache.
        budget = {"deviceId": self.id, "executionDevice": "mps", "memoryGroupId": self.group, "backend": "mps",
                  "sharedWithRam": self.shared, "enabled": True, "capacityMeasured": True, "allocatedBytes": used,
                  "ceilingBytes": ceiling, "liveCeilingBytes": live, "remainingBytes": max(0, live - used),
                  "nativeComputeSupported": True}
        return row, budget

    def device_budget(self, device, host, *, fresh=False):
        return self._entry(device, host, fresh=fresh)[1]

    def set_command_cap(self, ceiling):
        self.command_cap = ceiling
