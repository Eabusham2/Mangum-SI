"""Real process-driver ownership for optional native CUDA/HIP/Vulkan loading.

Reuses Main's PID/birth/device grants, the installed NVML/AMD SMI observers and
the existing per-process device ledger samples. Bound process residency is not
deleted when a brain/runner closes: the ledger reconciles actual process death.
No new device grant, user setting, GPU memory pool or synthetic provider exists.
The selected Metal adapter uses its existing complete local driver counter,
not a fabricated CUDA reservation counter for independent Vulkan allocations.
"""
from __future__ import annotations

import os
from functools import lru_cache
import sys
import threading
import time
from typing import NamedTuple


MODULE_INITIALIZATION_BYTES = 64 * 1024 * 1024
MODULE_HOST_INITIALIZATION_BYTES = 64 * 1024 * 1024
_KEY = object()
_MODULES, _LOCK = {}, threading.RLock()


class NativeModuleResidencyUnavailable(RuntimeError):
    pass


class NativeModuleInitializationRequired(RuntimeError):
    pass


class _ResidentModule(NamedTuple):
    kernel: object
    warm: bool
    after_ns: int = 0


def _module_key(device_id):
    return os.getpid(), device_id


def module_resident(device_id):
    with _LOCK: return _module_key(device_id) in _MODULES


def module_warm(device_id, *, kernel=_KEY):
    with _LOCK:
        current = _MODULES.get(_module_key(device_id))
        return current is not None and current.warm and (kernel is _KEY or current.kernel is kernel)


@lru_cache(maxsize=1)
def _darwin_thermal_reader():
    if sys.platform != "darwin": return None
    import ctypes as c
    try:
        foundation = c.CDLL("/System/Library/Frameworks/Foundation.framework/Foundation")
        objc = c.CDLL("/usr/lib/libobjc.A.dylib")
        name_call = c.CFUNCTYPE(c.c_void_p, c.c_char_p)
        process_type = name_call(("objc_getClass", objc))(b"NSProcessInfo")
        selector = name_call(("sel_registerName", objc))
        process_selector, thermal_selector = selector(b"processInfo"), selector(b"thermalState")
        if not process_type or not process_selector or not thermal_selector: return None
        process = c.CFUNCTYPE(c.c_void_p, c.c_void_p, c.c_void_p)(("objc_msgSend", objc))(process_type, process_selector)
        if not process: return None
        read = c.CFUNCTYPE(c.c_long, c.c_void_p, c.c_void_p)(("objc_msgSend", objc))
        return foundation, objc, read, process, thermal_selector
    except (AttributeError, OSError, TypeError, ValueError):
        return None


def _metal_thermal_pressure():
    binding = _darwin_thermal_reader()
    if binding is None: return False
    _foundation, _objc, read, process, thermal_selector = binding
    # NSProcessInfoThermalState: nominal(0), fair(1), serious(2), critical(3).
    return read(process, thermal_selector) in (2, 3)


def retain_optional_metal_session(runner, *, eligible):
    """Called under the owner's lock, after settling prior submissions."""
    session = runner._vulkan_session
    if (eligible or session is not None) and _metal_thermal_pressure():
        if session is not None:
            # Reuse the actual fence-aware destroy; retain custody if it
            # fails. The normal observer accounts remaining driver memory.
            session.close()
            runner._vulkan_session = None
        return False
    return eligible


class NativeModuleResidency:
    def __init__(self, runner):
        self.runner, self.policy, self.device = runner, runner.policy, runner.device
        self.ledger = self.policy.shared_ledger
        self.owner, self.pid = self.policy.shared_resource_owner_id, os.getpid()
        from .shared_resource_ledger import SharedResourceLedger
        if type(self.ledger) is not SharedResourceLedger:
            raise NativeModuleResidencyUnavailable("native module needs the actual Main resource ledger")
        receipt = self.ledger.process_device_reservation_sample(self.owner, self.device)
        grant = receipt["grant"]
        if grant["device_id"] != runner.row["id"] or grant["memory_group_id"] != runner.row["memoryGroupId"]:
            raise NativeModuleResidencyUnavailable("native module observer lost its Main physical device grant")
        self.grant = dict(grant)
        self.key = _module_key(self.grant["device_id"])
        self.minimum_ns, self.last_reading = 0, receipt

    def reading(self):
        if os.getpid() != self.pid or self.ledger.pid != self.pid:
            raise NativeModuleResidencyUnavailable("native module cannot inherit another process's residency owner")
        with _LOCK:
            current = _MODULES.get(self.key)
            minimum = max(self.minimum_ns, current.after_ns if current is not None else 0)
        try:
            self.last_reading = self.ledger.process_device_reservation_sample(self.owner, self.device,
                expected_grant=self.grant, minimum_ns=minimum)
        except ValueError:
            # Measurements may reconcile an OLD live allocation after a real
            # settings epoch changes. This does not authorize a new allocation:
            # scope() and the Main ledger still require the captured grant.
            reading = self.ledger.process_device_reservation_sample(self.owner, self.device, minimum_ns=minimum)
            if any(reading["grant"].get(key) != self.grant.get(key) for key in
                    ("owner", "device_id", "execution_device", "memory_group_id", "pid", "session")):
                raise NativeModuleResidencyUnavailable("native module measurement changed its actual process/physical identity")
            self.last_reading = reading
        return self.last_reading

    def bytes(self):
        reading = self.reading()
        from .process_device_usage import native_reservation_counter
        current = native_reservation_counter(self.policy.device_resources.torch, self.device)
        prior = reading["nativeReservationCounter"]
        if current is None or current < prior:
            raise NativeModuleResidencyUnavailable("native allocator reservation counter is unavailable or was reset")
        bound = reading["allocatedBytes"] + current - prior
        if bound > (1 << 53) - 1:
            raise NativeModuleResidencyUnavailable("native driver/reservation bound exceeds exact accounting")
        return bound

    def await_after(self, minimum_ns, cancelled=None):
        self.minimum_ns = max(self.minimum_ns, minimum_ns)
        deadline = time.monotonic() + 0.6
        pause = threading.Event()
        while True:
            try: return self.reading()
            except (ValueError, RuntimeError, OSError) as error:
                if time.monotonic() >= deadline or cancelled is not None and cancelled():
                    raise NativeModuleResidencyUnavailable("native module retains its promise until a fresh daemon driver report arrives") from error
                pause.wait(0.01)

    def scope(self, window, cancelled=None):
        from .shared_resource_ledger import SharedDeviceAllocationLease
        native = window.native
        if (window.owner is not self.runner or type(native) is not SharedDeviceAllocationLease
                or native.ledger is not self.ledger or native.released
                or any(native.grant.get(key) != self.grant.get(key) for key in
                    ("owner", "device_id", "execution_device", "memory_group_id", "pid", "session", "epoch", "selection_sha256"))):
            raise NativeModuleResidencyUnavailable("native module needs its exact live Main-issued allocation window")
        value = _NativeModuleScope(self, window, native, dict(native.grant), _KEY, cancelled)
        window.native_module_scope = value
        return value


class MetalModuleResidency(NativeModuleResidency):
    """The existing selected MTLDevice's real process-wide driver counter.

    Unlike CUDA's daemon/cumulative-reservation pair, Metal exposes its
    complete current process allocation directly, including MoltenVK. This
    follows the existing MPS observer; it does not call NVML or invent a Torch
    reservation counter for independently owned Vulkan storage.
    """
    def __init__(self, runner):
        self.runner, self.policy, self.device = runner, runner.policy, runner.device
        self.ledger = self.policy.shared_ledger
        self.owner, self.pid = self.policy.shared_resource_owner_id, os.getpid()
        from .shared_resource_ledger import SharedResourceLedger
        if type(self.ledger) is not SharedResourceLedger or self.device != "mps":
            raise NativeModuleResidencyUnavailable("Vulkan needs the actual selected Metal/Main resource owner")
        self.grant = self.ledger.device_grant(self.owner, self.device)
        if (self.grant["device_id"] != runner.row["id"] or runner.row.get("backend") != "mps"
                or self.grant["memory_group_id"] != runner.row["memoryGroupId"]):
            raise NativeModuleResidencyUnavailable("Vulkan lost its selected Metal physical memory group")
        self.key = _module_key(self.grant["device_id"])
        self.minimum_ns, self.last_reading = 0, None
        self.reading()

    def reading(self):
        if os.getpid() != self.pid or self.ledger.pid != self.pid:
            raise NativeModuleResidencyUnavailable("Vulkan cannot inherit another process's driver residency")
        direct = getattr(self.runner, "direct_mini_metal", None)
        used = (direct.driver_allocated_bytes() if direct is not None
                else self.policy.device_resources.torch.mps.driver_allocated_memory())
        stamp = time.time_ns()
        if type(used) is not int or not 0 <= used <= (1 << 53) - 1 or stamp < self.minimum_ns:
            raise NativeModuleResidencyUnavailable("Metal process-driver residency is unavailable")
        self.last_reading = {"grant": dict(self.grant), "allocatedBytes": used,
            "observedNs": stamp, "usageScope": "process-driver"}
        return self.last_reading

    def bytes(self):
        return self.reading()["allocatedBytes"]

    def await_after(self, minimum_ns, cancelled=None):
        self.minimum_ns = max(self.minimum_ns, minimum_ns)
        return self.reading()  # Called after this session's actual Vulkan fence.


class _NativeModuleScope:
    def __init__(self, observer, window, lease, grant, key, cancelled=None):
        if key is not _KEY: raise TypeError("native module scope requires its real ownership factory")
        self.observer, self.window, self.lease, self.grant, self._key = observer, window, lease, grant, key
        self.kernel, self.launched = None, False
        self.cancelled, self.post_operation_ns = cancelled, 0
        self.loading = False
        self.independent_driver_work = False
        self.cuda_graph = None
        self.cuda_graph_replayed = False

    def require(self):
        if (self._key is not _KEY or self.observer.pid != os.getpid() or self.window.closed
                or self.window.native is not self.lease or self.lease.released or self.lease.grant != self.grant):
            raise NativeModuleResidencyUnavailable("native module's original allocation/observer lifetime changed")

    def loaded(self, kernel):
        self.require()
        self.kernel = kernel
        # Strong library lifetime only: no brain/model/tensor object is stored.
        with _LOCK:
            if len(_MODULES) >= 256 and self.observer.key not in _MODULES:
                raise NativeModuleResidencyUnavailable("native module identity metadata exceeds its admitted envelope")
            previous = _MODULES.get(self.observer.key)
            warm = previous is not None and previous.kernel is kernel and previous.warm and not self.loading
            _MODULES[self.observer.key] = _ResidentModule(kernel, warm,
                previous.after_ns if previous is not None else 0)

    def launched_on_current_stream(self):
        self.require()
        self.launched = True

    def launched_independently_fenced(self):
        self.require()
        self.launched = True

    def begin_independent_driver_work(self):
        self.require()
        self.independent_driver_work = True

    def library_loading(self):
        self.require()
        if (not self.observer.runner._native_qualifying or self.window.native_module_initialization is not True
                or self.lease.allocator_envelope_bytes < MODULE_INITIALIZATION_BYTES or self.window.module_ram is None):
            self.observer.runner._native_kernel_qualified = False
            with _LOCK:
                previous = _MODULES.get(self.observer.key)
                if previous is not None:
                    _MODULES[self.observer.key] = _ResidentModule(previous.kernel, False, previous.after_ns)
            raise NativeModuleInitializationRequired("native library reload needs a new admitted initialization envelope")
        from .cooperative_projection import _native_ram_lease
        ram = _native_ram_lease(self.window.module_ram)
        self.observer.ledger.mark_native_device_module(self.lease.token, expected_grant=self.grant, ram_token=ram.token,
            minimum_ram_bytes=MODULE_HOST_INITIALIZATION_BYTES)
        self.loading = True
        with _LOCK:
            previous = _MODULES.get(self.observer.key)
            _MODULES[self.observer.key] = _ResidentModule(previous.kernel if previous is not None else None, False,
                previous.after_ns if previous is not None else 0)

    def prepare_retirement(self):
        # _Window calls this after its real device fence. The graph holds its
        # operands and host grant until then, even when Stop/launch fails.
        if self.cuda_graph is not None:
            self.cuda_graph.retire()
            self.cuda_graph = None
        if (self.independent_driver_work or (self.loading or self.kernel is not None)
                and not module_warm(self.grant["device_id"], kernel=self.kernel)):
            if not self.post_operation_ns:
                self.post_operation_ns = time.time_ns()
            # Independent Vulkan bytes cannot use the CUDA allocator's
            # cumulative counter as fresh evidence. This is AFTER the real
            # fence; an expired calibration timer cannot settle the lease.
            self.observer.await_after(self.post_operation_ns, None if self.independent_driver_work else self.cancelled)

    def measured_retirement(self):
        # Called only after a fresh full-driver sample has been bound/released
        # through the real operation lease. The process ledger sample keeps
        # the module/code residency charged after that operation/brain ends.
        if self.kernel is not None or self.loading:
            with _LOCK:
                previous = _MODULES.get(self.observer.key)
                after = max(self.post_operation_ns, previous.after_ns if previous is not None else 0)
                if previous is not None and self.kernel is not None and previous.kernel is not self.kernel:
                    # A delayed retirement can still advance the driver
                    # sample fence, but cannot warm or replace a newer library.
                    _MODULES[self.observer.key] = previous._replace(after_ns=after)
                    return
                kernel = self.kernel if self.kernel is not None else previous.kernel if previous is not None else None
                warm = self.launched or (previous is not None and previous.warm and not self.loading)
                _MODULES[self.observer.key] = _ResidentModule(kernel, warm, after)


def require_native_module_scope(value):
    if type(value) is not _NativeModuleScope or value._key is not _KEY:
        raise NativeModuleResidencyUnavailable("native device kernel has no genuine module-residency ownership scope")
    value.require()
    return value


def prepare_native_module(runner, amount, *, eligible=True, implementation=None, module_kernel=None):
    """Optional candidate selection only; never change a configured budget."""
    if (implementation == "mini-packed-f64" and not runner.device.startswith("cuda:")
            or implementation == "mini-metal-f64" and runner.device != "mps"):
        return False, 0
    if runner.device.startswith("cuda:"):
        observer_type = NativeModuleResidency
        if implementation == "vulkan-linux":
            from .vulkan_packed_integer import linux_artifact_present as artifact_present, needs_initialization
            new_session = needs_initialization(runner)
        elif implementation == "mini-packed-f64":
            from .mini_cuda_packed_runtime import mini_cuda_artifact_present as artifact_present
            # Another operator's existing warm module is not evidence for
            # this optional Mini image. Only reuse this exact process handle.
            new_session = module_kernel is None or not module_warm(runner.row["id"], kernel=module_kernel)
        else:
            from .cuda_packed_integer import artifact_present
            new_session = False
    elif runner.device == "mps":
        observer_type = MetalModuleResidency
        if implementation == "mini-metal-f64":
            from .mini_metal_packed_runtime import shader_present as artifact_present
            # A warm Vulkan or Torch pipeline is not this shader's code/JIT.
            new_session = module_kernel is None or not module_warm(runner.row["id"], kernel=module_kernel)
        else:
            from .vulkan_packed_integer import artifact_present, needs_initialization
            new_session = needs_initialization(runner)
    else:
        return False, 0
    resident = module_resident(runner.row["id"])
    if not eligible and not resident: return False, 0
    present = artifact_present()
    if not resident and not present: return False, 0
    try:
        observer = observer_type(runner)
        runner.native_module_observer = observer
        sampled = runner.sample()
        # Do not reuse a previously unavailable/stale observer's used count.
        used = max(sampled["used"], observer.bytes())
        host = sampled["host"]
        budget = runner.policy.device_resources.device_budget(runner.device, host, fresh=True)
        grant = runner.policy.shared_ledger.device_grant(runner.policy.shared_resource_owner_id, runner.device)
        extra = MODULE_INITIALIZATION_BYTES if new_session or not module_warm(runner.row["id"]) else 0
        if not eligible or not present:
            runner.native_module_observer = observer
            return False, 0
        if extra:
            ram_room = host.get("ownerRamHeadroomBytes")
            if type(ram_room) is not int:
                total, resident_ram = host.get("systemRamBudgetBytes"), host.get("admissionResidentMemoryBytes")
                ram_room = total - resident_ram if type(total) is int and type(resident_ram) is int else None
            safe = host.get("availableSafeRamBytes")
            required_ram = MODULE_HOST_INITIALIZATION_BYTES + (amount + extra if runner.row["memoryGroupId"] == "ram:system" else 0)
            if (host.get("ramAdmissionVerified") is not True or type(ram_room) is not int or type(safe) is not int
                    or required_ram > min(ram_room, safe)
                    or host.get("separateOwnerMemoryAccounting") is True and
                        (host.get("globalMemoryAccountingVerified") is not True or type(host.get("globalRamHeadroomBytes")) is not int
                            or required_ram > host["globalRamHeadroomBytes"])):
                if not resident: runner.native_module_observer = None
                return False, 0
        if (grant["device_id"] != runner.row["id"] or budget.get("capacityMeasured") is not True
                or not budget.get("enabled") or type(budget.get("remainingBytes")) is not int
                or amount + extra > min(budget["remainingBytes"], max(0, grant["ceiling"] - used))):
            if resident:
                runner.native_module_observer = observer
            else:
                runner.native_module_observer = None
            return False, 0
        runner.native_module_observer = observer
        return True, extra
    except Exception as error:
        if resident:
            # Known persistent native memory cannot silently disappear from
            # accounting when telemetry becomes unavailable. Existing device
            # selection/recovery handles this unknown candidate; no new native
            # allocation or guessed zero is authorized.
            raise NativeModuleResidencyUnavailable("loaded native module awaits its current process-driver observation") from error
        runner.native_module_observer = None
        return False, 0
