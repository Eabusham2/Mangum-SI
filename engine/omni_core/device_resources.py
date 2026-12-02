"""Per-device selections and allocator admission for the native runtime.

RAM retains ResourcePolicy's measured family ceiling. CUDA/MPS add their
allocator-specific process limits; neither is advertised as global OS RSS
isolation. One physical pool may have several compute interfaces.
"""

from __future__ import annotations

import copy
import math
import re
import threading
import time
from pathlib import Path

from .device_topology import collect_device_topology
from .regional_execution import canonical_device, validate_regional_execution_settings
from .demand_allocation import MAX_SAFE, demand_allocation_increase
from .accelerator_storage import (OPTIONAL_STORAGE_BACKENDS, optional_allocator_limit,
                                  optional_device_snapshot, optional_storage_execution)


DEVICE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9:._-]{0,255}\Z")


def validate_device_resource_settings(value):
    if not isinstance(value, dict) or value.get("version") != 1 or type(value.get("version")) is not int:
        raise ValueError("unsupported device resource settings")
    fields = {"version", "allocations", "allowStorageSpill", "autoIncreaseStorage", "storageDirectories"}
    if set(value) - (fields | {"regionalExecution"}) or not fields.issubset(value):
        raise ValueError("device resource settings contain unsupported fields")
    if not isinstance(value["allocations"], list) or not isinstance(value["storageDirectories"], list):
        raise ValueError("device allocations and storage directories must be lists")
    if type(value["allowStorageSpill"]) is not bool or type(value["autoIncreaseStorage"]) is not bool:
        raise ValueError("device resource switches must be booleans")
    seen = set()
    for entry in value["allocations"]:
        if not isinstance(entry, dict) or set(entry) != {"deviceId", "enabled", "mode", "percent", "autoIncrease"}:
            raise ValueError("device allocation must contain its exact settings")
        identifier = entry["deviceId"]
        if not isinstance(identifier, str) or not DEVICE_ID.fullmatch(identifier) or identifier in seen:
            raise ValueError("device allocation identity is invalid or duplicated")
        seen.add(identifier)
        if (type(entry["enabled"]) is not bool or type(entry["autoIncrease"]) is not bool
                or type(entry["mode"]) is not str or entry["mode"] not in {"auto", "manual"}):
            raise ValueError("device allocation policy is invalid")
        percent = entry["percent"]
        minimum = 30 if identifier == "ram:system" else 1
        if type(percent) not in (int, float) or not math.isfinite(percent) or not minimum <= percent <= 100:
            raise ValueError("device allocation percentage is invalid")
    for path in value["storageDirectories"]:
        if not isinstance(path, str) or not path or "\0" in path:
            raise ValueError("selected storage directory is invalid")
    if len(set(value["storageDirectories"])) != len(value["storageDirectories"]):
        raise ValueError("selected storage directories must be unique")
    if "regionalExecution" in value:
        regional = validate_regional_execution_settings(value["regionalExecution"])
        if regional["enabled"] and any(not any(item["deviceId"] == route["deviceId"] and item["enabled"]
                                              for item in value["allocations"]) for route in regional["routes"]):
            raise ValueError("each regional route requires an explicitly enabled device allocation")
    return copy.deepcopy(value)


def device_tensor_transport_supported(device):
    """Measured byte transport for closed operations, not native placement."""
    backend, execution = device.get("backend"), device.get("executionDevice", "")
    if device.get("projectionOnly") or not isinstance(execution, str):
        return False
    identity = (device.get("kind") == "gpu" and execution == "mps" if backend == "mps" else
        (backend in {"cuda", "xpu"} and device.get("kind") == "gpu"
         or backend in {"npu", "tpu", "lpu"} and device.get("kind") == backend)
        and re.fullmatch(re.escape(str(backend)) + r":[0-9]+", execution) is not None)
    shared = device.get("unifiedMemory")
    grouping = (shared is True and device.get("memoryGroupId") == "ram:system"
        or shared is False and device.get("memoryGroupId") != "ram:system")
    capacity = device.get("totalBytes")
    if capacity is None and backend == "mps":
        capacity = device.get("recommendedLimitBytes")
    return bool(identity and grouping and device.get("tensorStorageSupported") is True
        and type(capacity) is int and 0 < capacity <= MAX_SAFE
        and all(type(device.get(key)) is int and 0 <= device[key] <= MAX_SAFE
                for key in ("availableBytes", "allocatedBytes", "reservedBytes")))


def effective_device_allocations(topology, settings):
    """Resolve the existing UI/budget defaults without changing preferences.

    Explicit selections, including disabled or currently missing identities,
    remain authoritative. A default-enabled verified interface is a selection,
    not a new arithmetic receipt or an independently granted memory pool.
    """
    return _effective_device_allocations(topology, validate_device_resource_settings(settings))


def _effective_device_allocations(topology, settings):
    """Resolve an already validated settings snapshot without revalidation."""
    selected = {entry["deviceId"]: entry for entry in settings["allocations"]}
    observed = set()
    result = []
    for device in topology["devices"]:
        identifier = device["id"]
        observed.add(identifier)
        result.append(dict(selected.get(identifier, {
            "deviceId": identifier,
            "enabled": (device["kind"] in {"ram", "storage"} or device["nativeComputeSupported"]
                        or device_tensor_transport_supported(device)),
            "mode": "auto", "percent": 90, "autoIncrease": False,
        })))
    result.extend(dict(entry) for entry in settings["allocations"]
                  if entry["deviceId"] not in observed)
    return result


def device_resource_budgets(topology, settings, *, system_ram_budget_bytes, disk_reserve_bytes):
    """Physical ceilings; current free bytes affect admission, not saved shape."""
    settings = validate_device_resource_settings(settings)
    selections = {entry["deviceId"]: entry for entry in _effective_device_allocations(topology, settings)}
    budgets = []
    for device in topology["devices"]:
        selection = selections[device["id"]]
        capacity = device["totalBytes"]
        reserve = 0
        if device["kind"] == "ram":
            ceiling = min(int(capacity or 0), max(0, int(system_ram_budget_bytes)))
            reserve = max(0, int(capacity or 0) - ceiling)
            if selection["mode"] == "manual":
                ceiling = min(ceiling, int(int(capacity or 0) * selection["percent"] / 100))
        elif device["kind"] == "storage":
            reserve = max(0, int(disk_reserve_bytes))
            capacity = device["availableBytes"]
            ceiling = int(max(0, int(capacity or 0) - reserve) * selection["percent"] / 100)
        else:
            capacity = capacity if capacity is not None else device.get("recommendedLimitBytes")
            reserve = max(0, int(capacity or 0) // 10)
            ceiling = int(max(0, int(capacity or 0) - reserve) * selection["percent"] / 100)
            if device["memoryGroupId"] == "ram:system":
                ceiling = min(ceiling, max(0, int(system_ram_budget_bytes)))
            if device.get("recommendedLimitBytes") is not None:
                ceiling = min(ceiling, device["recommendedLimitBytes"])
        enabled = bool(selection["enabled"]) and not (device["kind"] == "storage" and (not settings["allowStorageSpill"] or device.get("readOnly")))
        budgets.append({"deviceId": device["id"], "memoryGroupId": device["memoryGroupId"], "kind": device["kind"],
            "enabled": enabled, "capacityBytes": capacity, "ceilingBytes": ceiling if enabled else 0,
            "currentlyAvailableBytes": device["availableBytes"], "reserveBytes": reserve,
            "selection": selection["mode"], "autoIncrease": bool(selection["autoIncrease"]),
            **({"reason": "capacity-unavailable"} if capacity is None else {})})
    return budgets


class DeviceResourceAdmissionError(RuntimeError):
    def __init__(self, message, status):
        super().__init__(message)
        self.status = status


class DeviceResourceManager:
    def __init__(self, settings, *, policy, torch_module=None, topology_provider=None):
        self.settings = validate_device_resource_settings(settings)
        self.policy = policy
        if torch_module is None:
            import torch as torch_module
        self.torch = torch_module
        self.topology_provider = topology_provider
        self._lock = threading.RLock()
        self._topology = None
        self._topology_revision = 0
        self._performance_topology = None
        self._sampled_at = float("-inf")
        self._limits = {}
        self._demands = {}
        self._allocator_limits = {}
        self._drive_pool = None
        self._optional_storage_owner = None
        self.regional_execution_provider = None

    def optional_storage_owner(self):
        from .ultra_device_resources import optional_tensor_storage_owner
        return optional_tensor_storage_owner(self.policy)

    def retire_optional_storage(self):
        from .graph_npu import close_graph_npu_runtimes
        if self.policy is not None:
            close_graph_npu_runtimes(policy=self.policy)
            from .cooperative_projection import close_cooperative_projection
            close_cooperative_projection(self.policy)
        if self._optional_storage_owner is not None:
            from .ultra_device_resources import retire_optional_tensor_storage_owner
            return retire_optional_tensor_storage_owner(self)
        return 0

    def _spill_manager(self):
        from .drive_pool import DrivePoolManager
        with self._lock:
            if self._drive_pool is None:
                self._drive_pool = DrivePoolManager(self.policy, self.settings)
            return self._drive_pool

    def require_selected_spill_drives(self):
        self._spill_manager().require_selected()

    def allocate_spill_file(self, byte_count, operation, suffix, *, cancelled=None, prefer_external=False):
        return self._spill_manager().allocate(byte_count, operation, suffix, cancelled=cancelled,
            **({"prefer_external": True} if prefer_external else {}))

    def topology(self, *, fresh=False):
        with self._lock:
            if fresh or self._topology is None or time.monotonic() - self._sampled_at >= 1.0:
                self._topology = (self.topology_provider() if self.topology_provider is not None else collect_device_topology(
                    policy=self.policy, storage_paths=self.settings["storageDirectories"], torch_module=self.torch))
                if self._performance_topology is not None:
                    self._merge_performance_measurements(self._topology)
                self._topology_revision += 1
                self._sampled_at = time.monotonic()
            return self._topology

    def effective_allocations(self, *, observed_topology=None):
        topology = self.topology() if observed_topology is None else observed_topology
        return _effective_device_allocations(topology, self.settings)

    @staticmethod
    def _performance_identity(device):
        # Rates can survive a fresh free-space sample, never a changed device
        # index, physical group, backend or capacity identity.
        return tuple(device.get(key) for key in ("id", "kind", "backend", "executionDevice",
            "memoryGroupId", "unifiedMemory", "totalBytes"))

    def _merge_performance_measurements(self, topology):
        measured = {row["id"]: row for row in self._performance_topology.get("devices", [])}
        matching = set()
        for row in topology["devices"]:
            previous = measured.get(row["id"])
            if previous is not None and self._performance_identity(row) == self._performance_identity(previous):
                matching.add(row["id"])
                if isinstance(previous.get("measurement"), dict):
                    row["measurement"] = copy.deepcopy(previous["measurement"])
        links = {(row["from"], row["to"]): row for row in self._performance_topology.get("links", [])}
        for row in topology["links"]:
            previous = links.get((row["from"], row["to"]))
            if previous is not None and row["from"] in matching and row["to"] in matching and isinstance(previous.get("measurement"), dict):
                row["measurement"] = copy.deepcopy(previous["measurement"])

    def record_performance_measurements(self, topology):
        """Retain only in-process admitted probe evidence, not config input.

        The optional probe calls this after retiring its actual allocation
        promises. Capacities and admission observations still come from fresh
        discovery, never this timing snapshot.
        """
        with self._lock:
            self._performance_topology = copy.deepcopy(topology)
            if self._topology is not None:
                self._merge_performance_measurements(self._topology)

    def record_demand(self, device_id, required_total_bytes, *, authorized_maximum_bytes):
        """Record measured total demand inside an existing reviewed bound.

        This does not probe, allocate, issue a ledger grant or change settings.
        Callers must supply actual usage plus the next operation, without
        adding a second operating margin. A larger Main grant requires the
        existing reviewed handoff; this method cannot mint one.
        """
        if (not isinstance(device_id, str) or not DEVICE_ID.fullmatch(device_id)
                or type(required_total_bytes) is not int or not 0 <= required_total_bytes <= MAX_SAFE
                or type(authorized_maximum_bytes) is not int or not 0 <= authorized_maximum_bytes <= MAX_SAFE):
            raise ValueError("device demand requires an exact selected identity and nonnegative bytes")
        selection = next((entry for entry in self.settings["allocations"] if entry["deviceId"] == device_id), None)
        if selection is None or not selection["enabled"] or not selection["autoIncrease"]:
            return False
        if device_id.startswith("storage:") and (not self.settings["allowStorageSpill"] or not self.settings["autoIncreaseStorage"]):
            return False
        with self._lock:
            self._demands[device_id] = {"requiredBytes": required_total_bytes,
                "authorizedMaximumBytes": authorized_maximum_bytes}
        return True

    def host_ram_demand(self, host_status, *, authorized_maximum_bytes):
        """Effective RAM selection inside Main's actual owner grant only.

        ResourcePolicy calls this after its verified shared-ledger observation,
        never from a ledger observer. No settings/ledger mutation or probing.
        """
        if host_status.get("ramAdmissionVerified") is not True:
            return None
        required = host_status.get("projectedProcessMemoryBytes")
        capacity = host_status.get("safeRamPoolBytes")
        baseline = host_status.get("systemRamBudgetBytes")
        if any(type(value) is not int or not 0 <= value <= MAX_SAFE
               for value in (required, capacity, baseline, authorized_maximum_bytes)):
            return None
        if not self.record_demand("ram:system", required, authorized_maximum_bytes=authorized_maximum_bytes):
            return None
        with self._lock:
            current = max(baseline, self._limits.get("ram:system", 0))
            result = demand_allocation_increase(current_ceiling_bytes=current,
                capacity_bytes=capacity, authorized_maximum_bytes=authorized_maximum_bytes,
                required_bytes=required, enabled=True, auto_increase=True)
            self._limits["ram:system"] = result["ceilingBytes"]
            return result

    def budgets(self, host_status, *, fresh=False, observed_topology=None, demand_by_device=None):
        if demand_by_device is not None:
            if not isinstance(demand_by_device, dict):
                raise ValueError("device demand must be an exact identity map")
            for identifier, demand in demand_by_device.items():
                if not isinstance(demand, dict) or set(demand) != {"requiredBytes", "authorizedMaximumBytes"}:
                    raise ValueError("device demand requires measured bytes and its reviewed maximum")
                self.record_demand(identifier, demand["requiredBytes"], authorized_maximum_bytes=demand["authorizedMaximumBytes"])
        topology = self.topology(fresh=fresh) if observed_topology is None else observed_topology
        proposed = device_resource_budgets(topology, self.settings,
            system_ram_budget_bytes=int(host_status["systemRamBudgetBytes"]), disk_reserve_bytes=int(host_status["diskReserveBytes"]))
        devices = {entry["id"]: entry for entry in topology["devices"]}
        with self._lock:
            for budget in proposed:
                identifier = budget["deviceId"]
                selected = self._limits.get(identifier)
                proposed_limit = budget["ceilingBytes"]
                allow_increase = budget["autoIncrease"] and (budget["kind"] != "storage" or self.settings["autoIncreaseStorage"])
                if selected is None or allow_increase and proposed_limit > selected:
                    self._limits[identifier] = proposed_limit
                demand = self._demands.get(identifier)
                if demand is not None and allow_increase and budget["enabled"]:
                    device = devices[identifier]
                    if budget["kind"] == "ram":
                        capacity = host_status.get("safeRamPoolBytes", host_status["systemRamBudgetBytes"])
                    elif budget["kind"] == "storage":
                        capacity = max(0, int(budget["capacityBytes"] or 0) - budget["reserveBytes"])
                    else:
                        capacity = max(0, int(budget["capacityBytes"] or 0) - budget["reserveBytes"])
                        if device.get("recommendedLimitBytes") is not None:
                            capacity = min(capacity, int(device["recommendedLimitBytes"]))
                    authorized = demand["authorizedMaximumBytes"]
                    if budget["kind"] == "ram" or device["memoryGroupId"] == "ram:system":
                        authorized = min(authorized, int(host_status["systemRamBudgetBytes"]))
                    result = demand_allocation_increase(current_ceiling_bytes=self._limits[identifier],
                        capacity_bytes=int(capacity), authorized_maximum_bytes=authorized,
                        required_bytes=demand["requiredBytes"], enabled=True, auto_increase=True)
                    self._limits[identifier] = result["ceilingBytes"]
                    budget.update(baselineCeilingBytes=proposed_limit,
                        authorizedMaximumBytes=authorized, effectivePercent=result["effectivePercent"],
                        demandAutoIncrease=result)
                    # These are effective operational ceilings, not a new
                    # saved percentage or Source grant. Live physical and
                    # allocator/ledger checks still fence every operation.
                    budget["ceilingBytes"] = result["ceilingBytes"]
                    continue
                # A temporarily occupied volume does not shrink its selected
                # quota. Every write still checks its actual remaining space.
                budget["ceilingBytes"] = (self._limits[identifier] if budget["kind"] == "storage"
                    else min(self._limits[identifier], proposed_limit)) if budget["enabled"] else 0
        return proposed

    def _entry(self, execution_device, host_status, *, fresh=False):
        name = canonical_device(execution_device)
        if name == "cuda":
            name = "cuda:%d" % self.torch.cuda.current_device()
        topology = self.topology()
        device = next((entry for entry in topology["devices"] if entry.get("executionDevice") == name), None)
        if device is None:
            raise DeviceResourceAdmissionError("The selected execution device is unavailable", {"executionDevice": name})
        # Mutable readings belong to this observation, not the identity cache.
        # A failed fresh probe must not poison or silently reuse another call's
        # successful allocation observation.
        device = dict(device)
        if fresh and device.get("projectionOnly"):
            from .graph_npu import discover_graph_npus
            current = next((entry for entry in discover_graph_npus(policy=self.policy)
                if entry.get("executionDevice") == name and entry.get("id") == device["id"]), None)
            if current is None or not current.get("nativeComputeSupported"):
                device.update(availableBytes=None, nativeComputeSupported=False, nativeComputeArchitectures=[])
            else:
                device.update(nativeComputeSupported=True, nativeComputeArchitectures=current["nativeComputeArchitectures"],
                    totalBytes=host_status.get("totalMemoryBytes"), availableBytes=host_status.get("availableMemoryBytes"))
        elif fresh and device["backend"] == "cuda":
            try:
                free, total = self.torch.cuda.mem_get_info(name)
                shared = device.get("unifiedMemory") is True and device["memoryGroupId"] == "ram:system"
                if shared:
                    device["recommendedLimitBytes"] = int(total)
                device.update(totalBytes=host_status.get("totalMemoryBytes", device["totalBytes"]) if shared else int(total),
                              availableBytes=min(int(free), host_status.get("availableMemoryBytes", int(free))) if shared else int(free),
                              allocatedBytes=int(self.torch.cuda.memory_allocated(name)),
                              reservedBytes=int(self.torch.cuda.memory_reserved(name)))
            except (AttributeError, RuntimeError, ValueError):
                device.update(availableBytes=None, allocatedBytes=None, reservedBytes=None)
        elif fresh and device["backend"] == "mps":
            try:
                recommended = int(self.torch.mps.recommended_max_memory())
                driver = int(self.torch.mps.driver_allocated_memory())
                device.update(recommendedLimitBytes=recommended, availableBytes=max(0, recommended-driver),
                              allocatedBytes=int(self.torch.mps.current_allocated_memory()), reservedBytes=driver)
            except (AttributeError, RuntimeError, ValueError):
                device.update(availableBytes=None, allocatedBytes=None, reservedBytes=None)
        elif fresh and device["backend"] in OPTIONAL_STORAGE_BACKENDS:
            try:
                from .optional_native_execution import attach_native_compute_capability
                observed_optional = optional_device_snapshot(self.torch, name)
                if any(observed_optional[key] != device[key] for key in ("id", "executionDevice", "memoryGroupId")):
                    raise RuntimeError("optional accelerator identity changed after discovery")
                observed_optional = attach_native_compute_capability(observed_optional, torch_module=self.torch)
                device.update({key: observed_optional[key] for key in ("totalBytes", "availableBytes", "allocatedBytes", "reservedBytes",
                    "tensorStorageSupported", "allocatorLimitSupported")})
                device.update(nativeComputeSupported=observed_optional["nativeComputeSupported"],
                    nativeComputeArchitectures=observed_optional["nativeComputeArchitectures"])
            except (AttributeError, RuntimeError, ValueError, TypeError, OSError):
                device.update(availableBytes=None, allocatedBytes=None, reservedBytes=None, tensorStorageSupported=False,
                    nativeComputeSupported=False, nativeComputeArchitectures=[])
        observed = {**topology, "devices": [device if entry["id"] == device["id"] else entry for entry in topology["devices"]]}
        budget = next(item for item in self.budgets(host_status, observed_topology=observed) if item["deviceId"] == device["id"])
        return device, budget

    def device_budget(self, execution_device, host_status, *, fresh=False):
        device, budget = self._entry(execution_device, host_status, fresh=fresh)
        allocated, reserved = device.get("allocatedBytes"), device.get("reservedBytes")
        allocator_measured = (type(allocated) is int and allocated >= 0
                              and type(reserved) is int and reserved >= 0)
        used = max(int(device.get("allocatedBytes") or 0), int(device.get("reservedBytes") or 0))
        available = device["availableBytes"]
        limit = budget["ceilingBytes"]
        if available is not None:
            limit = min(limit, max(0, int(available) - budget["reserveBytes"]) + used)
        measured = available is not None
        if device["backend"] == "cuda" and device.get("unifiedMemory") is None and device["memoryGroupId"] == "rocm:physical-unverified":
            measured = False
            limit = 0
        if device["memoryGroupId"] == "ram:system":
            # MPS and CPU do not own two independent memory pools. Account for
            # renderer/worker/other model residency as well as Metal's allocator,
            # using the same fresh family observation as host allocation checks.
            resident = host_status.get("admissionResidentMemoryBytes")
            safe = host_status.get("availableSafeRamBytes")
            measured = (measured and host_status.get("ramAdmissionVerified") is True
                        and type(resident) is int and type(safe) is int)
            global_room, owner_room = host_status.get("globalRamHeadroomBytes"), host_status.get("ownerRamHeadroomBytes")
            separate = host_status.get("separateOwnerMemoryAccounting") is True
            if separate:
                measured = (measured and host_status.get("globalMemoryAccountingVerified") is True
                            and type(global_room) is int and type(owner_room) is int)
            if measured:
                if device["backend"] == "cpu":
                    used = max(used, resident)
                room = max(0, min(int(host_status["systemRamBudgetBytes"]) - resident, safe))
                if separate:
                    room = min(room, max(0, global_room), max(0, owner_room))
                limit = min(limit, used + room)
            else:
                limit = 0
        return {**budget, "executionDevice": device["executionDevice"], "allocatedBytes": used,
            "liveCeilingBytes": max(0, limit), "remainingBytes": max(0, limit - used),
            "nativeComputeSupported": device["nativeComputeSupported"], "backend": device["backend"],
            **({"projectionOnly": True, "projectionRuntime": device.get("projectionRuntime")}
                if device.get("projectionOnly") else {}),
            **({"nativeComputeArchitectures": list(device.get("nativeComputeArchitectures", []))}
                if device["backend"] in OPTIONAL_STORAGE_BACKENDS else {}),
            "retainedStorageSupported": (device.get("unifiedMemory") is False and device["memoryGroupId"] != "ram:system"
                and (device["kind"] == "gpu" and device["backend"] == "cuda"
                    and re.fullmatch(r"cuda:[0-9]+", device["executionDevice"]) is not None
                    or device.get("tensorStorageSupported") is True and optional_storage_execution(device["executionDevice"]))),
            "tensorStorageSupported": device.get("tensorStorageSupported", device["backend"] in {"cuda", "mps"}),
            "allocatorLimitSupported": device.get("allocatorLimitSupported", device["backend"] in {"cuda", "mps"}),
            "sharedWithRam": device["memoryGroupId"] == "ram:system", "capacityMeasured": measured,
            # These are PROCESS counters, not a claim of per-brain ownership.
            # Ownership/grant enrichment must happen outside this ledger-free
            # probe (Ultra calls it inside its atomic ledger observation).
            "allocatorMeasurementVerified": allocator_measured,
            "allocatorUsageScope": "process", "allocatorAllocatedBytes": used if allocator_measured else None,
            "allocatorSampleAgeSeconds": 0.0 if fresh else max(0.0, time.monotonic() - self._sampled_at)}

    def require_device(self, execution_device, byte_count, operation, host_status):
        if type(byte_count) is not int or byte_count < 0:
            raise ValueError("device reservation requires a nonnegative byte count")
        status = self.device_budget(execution_device, host_status, fresh=True)
        if getattr(self.policy, "_developmental_allocation_enabled", False):
            from .developmental_growth_allocation import require_developmental_device_allocation
            status = require_developmental_device_allocation(self.policy, status, byte_count, operation, host_status)
        if not status["enabled"] or not status["capacityMeasured"] or byte_count > status["remainingBytes"]:
            raise DeviceResourceAdmissionError(operation + " awaits the selected device budget", status)
        if not status.get("projectionOnly") and status["backend"] in {"cuda", "mps"} | OPTIONAL_STORAGE_BACKENDS:
            self.apply_allocator_limit(execution_device, host_status, fresh=True)
        return status

    def apply_allocator_limit(self, execution_device, host_status, *, fresh=False):
        device, budget = self._entry(execution_device, host_status, fresh=fresh)
        name = device["executionDevice"]
        if device.get("projectionOnly"):
            return {"applied": False, "reason": "cpu-coprocessor-uses-shared-ram-admission",
                "executionDevice": name, "ceilingBytes": budget["ceilingBytes"], "osPhysicalReservation": False}
        if fresh and device["backend"] in {"cuda", "mps"} and device["availableBytes"] is None:
            # A failed live probe is unknown, not evidence of zero residency.
            raise DeviceResourceAdmissionError("The device allocator's current capacity could not be measured", {
                **budget, "executionDevice": name, "capacityMeasured": False,
                "allocatorMeasurementVerified": False, "allocatorLimitApplied": False,
            })
        ceiling = budget["ceilingBytes"]
        denominator = device.get("recommendedLimitBytes") if device["backend"] == "mps" or (
            device["backend"] == "cuda" and device.get("unifiedMemory") is True and device.get("recommendedLimitBytes") is not None) else device["totalBytes"]
        if ceiling <= 0 or denominator is None or denominator <= 0:
            raise DeviceResourceAdmissionError("Device allocation is disabled or its capacity is unknown", budget)
        used = max(int(device.get("allocatedBytes") or 0), int(device.get("reservedBytes") or 0))
        if device["backend"] in OPTIONAL_STORAGE_BACKENDS:
            floor = self.policy.shared_ledger.process_read_allocator_floor(self.policy.shared_resource_owner_id,
                name, observed_allocated_bytes=used)
            if floor is not None:
                if floor["minimumProcessCeilingBytes"] > min(floor["mainProcessCeilingBytes"], denominator):
                    raise DeviceResourceAdmissionError("retained read headroom exceeds the current Main device bound", floor)
                ceiling = min(floor["mainProcessCeilingBytes"], max(ceiling, floor["minimumProcessCeilingBytes"]))
        if used > ceiling:
            raise DeviceResourceAdmissionError("Existing device allocations exceed the selected ceiling; unload or increase the allocation", {**budget, "allocatedBytes": used})
        fraction = min(1.0, ceiling / denominator)
        # On MPS zero disables the limit. It must never represent a disabled device.
        if not 0.0 < fraction <= 1.0:
            raise DeviceResourceAdmissionError("The selected allocator fraction is invalid", budget)
        with self._lock:
            # Torch's ceiling is process-global. Another loaded instance can
            # have applied its own choice since our previous operation; a
            # per-manager cache is not proof that our limit remains installed.
            try:
                if device["backend"] == "cuda":
                    self.torch.cuda.set_per_process_memory_fraction(fraction, name)
                elif device["backend"] == "mps":
                    self.torch.mps.set_per_process_memory_fraction(fraction)
                elif device["backend"] in OPTIONAL_STORAGE_BACKENDS:
                    if not optional_allocator_limit(self.torch, name, fraction):
                        return {"applied": False, "reason": "cooperative-measured-admission-no-allocator-cap-api",
                            "executionDevice": name, "ceilingBytes": ceiling, "osPhysicalReservation": False}
                else:
                    return {"applied": False, "reason": "allocator-limit-api-unavailable"}
            except (AttributeError, RuntimeError, ValueError, OSError) as error:
                raise DeviceResourceAdmissionError("The selected device allocator limit could not be applied", {
                    **budget, "executionDevice": name, "allocatorLimitApplied": False,
                }) from error
            self._allocator_limits[name] = fraction
        return {"applied": True, "executionDevice": name, "fraction": fraction,
            "ceilingBytes": ceiling, "scope": "pytorch-process-allocator", "osPhysicalReservation": False}

    def status(self, host_status):
        if self._optional_storage_owner is not None:
            from .ultra_device_resources import retry_optional_tensor_storage_cleanup
            retry_optional_tensor_storage_cleanup()
        topology = self.topology()
        budgets = self.budgets(host_status)
        groups = {}
        for budget in budgets:
            if budget["enabled"]:
                groups[budget["memoryGroupId"]] = max(groups.get(budget["memoryGroupId"], 0), budget["ceilingBytes"])
        regional = self.regional_execution_provider() if callable(self.regional_execution_provider) else None
        regional_active = bool(regional and regional["active"])
        regional_gpus = {item["executionDevice"] for item in regional["routes"]
                         if item["executionDevice"].startswith("cuda:")} if regional_active else set()
        return {"version": 1, "budgets": budgets, "physicalGroupCeilings": groups,
            "allocatorLimits": dict(self._allocator_limits), "topologyMeasuredAt": topology["measuredAt"],
            "unifiedMemoryCountedOnce": True, "multiGpuComputeScheduling": len(regional_gpus) > 1,
            "executionPlacement": "manual-decoder-regions-with-admitted-activation-roundtrips" if regional_active else "current-operation-device-with-per-device-admission",
            "regionalExecution": regional,
            "spillPlacement": {"active": self._drive_pool is not None,
                "scope": "authorized-ephemeral-native-and-attention-pages",
                "checkpointRelocation": False,
                "demandAutoIncreaseProposals": self._drive_pool.demand_proposals() if self._drive_pool is not None else {},
                "physicalGroups": self.policy.shared_ledger.drive_usage(self.policy.shared_resource_owner_id)
                    if self._drive_pool is not None else []}}


# Native definition-boundary code metadata only; no owner, grant or Torch probe.
from .exact_prefix_reuse import _register_canonical_pure as _register_direct_activity_resource
_DIRECT_ACTIVITY_RESOURCE_METHODS = ("_entry","_merge_performance_measurements","_performance_identity","apply_allocator_limit","budgets","device_budget","record_demand","status","topology")
_register_direct_activity_resource(DeviceResourceManager, fields=_DIRECT_ACTIVITY_RESOURCE_METHODS)

from .exact_prefix_reuse import register_native_pure_helpers as _register_direct_native_helpers
_register_direct_native_helpers(globals())


