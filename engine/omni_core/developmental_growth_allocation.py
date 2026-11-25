"""Selected-allocation locks and owner-qualified device observations.

Capacity is not chosen here. These checks admit the next actual operation
under the existing selected grants, keeping ten percent of those grants
available for subsequent work. OS swap is not an additional RCC grant.
"""
from __future__ import annotations

from collections.abc import Mapping


def uses_developmental_allocation_lock(config):
    descriptor = getattr(config, "native_architecture", None)
    # Basic's separate plain-ternary lifecycle retains its existing policy.
    return not (isinstance(descriptor, Mapping) and descriptor.get("formatVersion") in (6, 7))


def _bytes(value):
    return value if type(value) is int and value >= 0 else None


def _threshold(value, fallback=None):
    declared, headroom = value.get("lockThresholdPercent"), value.get("headroomPercent")
    if type(declared) is int and 0 < declared <= 100:
        return declared
    if type(headroom) is int and 0 <= headroom < 100:
        return 100 - headroom
    return fallback


def _record(budget, used, *, increase=None, threshold=90, pending=None, base=None):
    result = {"selectedBudgetBytes": budget, "projectedUsageBytes": used,
        "recommendedBudgetBytes": used * 10 // 9 + 1, "lockThresholdPercent": threshold}
    if increase is not None:
        result["allocationIncreaseObserved"] = increase
    if pending is not None:
        result["pendingOperationBytes"] = pending
    if base is not None:
        result["observedUsageBytes"] = base
    return result


def _projection(budget, projected, pending):
    pending = _bytes(pending)
    return budget, projected, pending, (projected - pending if pending is not None and projected >= pending else None)


def _held_pending(previous, key, record):
    held = _bytes(record.get("pendingOperationBytes"))
    if held is not None:
        return held
    # Earlier locks did not split current residency from held work. Recover a
    # delta only from the original matching policy snapshot, never assume0.
    source = previous.get("readings", previous)
    if not isinstance(source, Mapping):
        return None
    if key in {"ram", "global-ram"}:
        field = "projectedProcessMemoryBytes" if key == "ram" else "projectedGlobalMemoryBytes"
        if source.get(field) == record.get("projectedUsageBytes"):
            direct = _bytes(source.get("estimatedRamBytes"))
            return direct if direct is not None else _bytes(previous.get("estimatedGrowthBytes"))
    elif key == "storage":
        quota, write = source.get("sharedQuota"), _bytes(source.get("estimatedWriteBytes"))
        if write is None:
            growth = _bytes(previous.get("estimatedGrowthBytes"))
            write = None if growth is None else growth * 2
        if isinstance(quota, Mapping) and write is not None:
            used, queued = _bytes(quota.get("physicalSpillUsageBytes")), _bytes(quota.get("pendingSpillBytes"))
            if used is not None and queued is not None and used + queued + write == record.get("projectedUsageBytes"):
                return write
    elif key.startswith("gpu:"):
        rows = source.get("deviceAllocationReadings")
        if isinstance(rows, (list, tuple)):
            for row in rows:
                if (isinstance(row, Mapping) and "gpu:" + str(row.get("deviceId")) == key
                        and row.get("ownerUsageVerified") is True
                        and row.get("projectedUsageBytes") == record.get("projectedUsageBytes")):
                    return _bytes(row.get("requestedBytes"))
    return None


def developmental_allocation_lock(status, previous=None):
    """Return a DATA-only lock or None; never raise, allocate or resize.

    A held operation resumes when verified current usage plus its retained
    pending allocation fits below the ninety-percent boundary. Freed agent
    headroom and increased grants are both valid; pending work is not dropped.
    Earlier eighty-percent locks are reviewed against their ORIGINAL pending
    projection under the new ninety-percent threshold, never idle usage alone.
    Missing/unverified physical readings remain the resource policy's own
    admission failure; they are not invented selected-allocation usage.
    """
    resources = {}
    if status.get("ramAdmissionVerified") is True:
        for key, budget_key, used_key in (
            ("ram", "systemRamBudgetBytes", "projectedProcessMemoryBytes"),
            ("global-ram", "globalRamCeilingBytes", "projectedGlobalMemoryBytes"),
        ):
            budget, used = _bytes(status.get(budget_key)), _bytes(status.get(used_key))
            if budget is not None and budget > 0 and used is not None:
                resources[key] = _projection(budget, used, status.get("estimatedRamBytes"))
    quota = status.get("sharedQuota")
    if isinstance(quota, Mapping):
        budget = _bytes(quota.get("largestConfiguredPoolBytes"))
        used, pending = _bytes(quota.get("physicalSpillUsageBytes")), _bytes(quota.get("pendingSpillBytes"))
        write = _bytes(status.get("estimatedWriteBytes"))
        if budget is not None and budget > 0 and used is not None and pending is not None and write is not None:
            resources["storage"] = _projection(budget, used + pending + write, write)
    # Device rows are independently verified constraints, not extra RAM. In
    # particular an MPS/unified row must never be summed into host residency.
    devices = status.get("deviceAllocationReadings")
    if isinstance(devices, (tuple, list)):
        seen = set()
        for row in devices:
            if not isinstance(row, Mapping) or any(row.get(key) is not True for key in (
                    "enabled", "capacityMeasured", "deviceGrantVerified", "ownerUsageVerified")):
                continue
            identifier, group = row.get("deviceId"), row.get("memoryGroupId")
            if not isinstance(identifier, str) or not identifier or not isinstance(group, str) or not group:
                continue
            address = (identifier, group)
            if address in seen:
                continue
            seen.add(address)
            budget, used = _bytes(row.get("selectedBudgetBytes")), _bytes(row.get("projectedUsageBytes"))
            if budget is not None and budget > 0 and used is not None:
                resources["gpu:" + identifier] = _projection(budget, used, row.get("requestedBytes"))
    locked = {}
    for key, (budget, used, pending, base) in resources.items():
        if used * 10 >= budget * 9:
            locked[key] = _record(budget, used, pending=pending, base=base)
    prior_resources = previous.get("allocationResources") if isinstance(previous, Mapping) else None
    prior_threshold = _threshold(previous) if isinstance(previous, Mapping) else None
    if isinstance(prior_resources, Mapping):
        for key, record in prior_resources.items():
            if not isinstance(record, Mapping):
                continue
            old = _bytes(record.get("selectedBudgetBytes"))
            current = resources.get(key)
            prior_usage = _bytes(record.get("projectedUsageBytes"))
            held = _held_pending(previous, key, record)
            record_threshold = _threshold(record, prior_threshold)
            legacy_threshold = record_threshold is not None and record_threshold < 90
            if old is None:
                continue
            if current is None:
                locked[key] = _record(old, prior_usage or 0, pending=held,
                    threshold=record_threshold if legacy_threshold else 90)
                continue
            budget, projected, new_pending, base = current
            if held is not None and new_pending is not None and base is not None:
                pending = max(held, new_pending)
                used = base + pending
            else:
                # Legacy unseparated peaks retain their original requirement
                # until an actual matching pending delta can be recovered.
                pending = held
                used = max(projected, prior_usage or 0)
            if used * 10 >= budget * 9:
                locked[key] = _record(budget, used, pending=pending, base=base,
                    increase=budget > old)
    if not locked:
        return None
    return {"mode": "developmental-growth-allocation-lock", "paused": True,
        "recoverable": True, "rccAllocationLocked": True,
        "allocationIncreaseRequired": False, "allocationReviewRequired": True,
        "headroomRecoveryAllowed": True, "requiresUserAction": True,
        "lockPolicyVersion": 3, "lockThresholdPercent": 90,
        "headroomPercent": 10, "allocationResources": locked,
        "capacityPersistsAcrossPressure": True, "configuredCapacityPreserved": True,
        "sourceRecordsSkipped": False, "topologyMutationStarted": False,
        "waitForMemory": False, "retryAfterSeconds": 0,
        "userAction": "Free capacity by stopping/reducing agents or increase this brain's RCC allocation; pending work and learned capacity are retained."}


def _exclusive_device_family(policy, host_status, current_pid):
    """A process allocator is attributable only to its proved actor family."""
    actor = getattr(policy, "_trusted_memory_actor", None)
    return (isinstance(actor, str) and bool(actor) and actor == getattr(policy, "shared_resource_owner_id", None)
        and host_status.get("managedMemoryScope") == "managed-brain-worker-process-family"
        and host_status.get("memoryAccountingVerified") is True
        and host_status.get("ramAdmissionVerified") is True
        and type(host_status.get("managedMemoryRootPid")) is int
        and host_status.get("managedMemoryRootPid") == current_pid
        and type(host_status.get("managedMemoryProcessCount")) is int
        and host_status.get("managedMemoryProcessCount") == 1
        and type(host_status.get("managedOwnerInventorySequence")) is int
        and host_status["managedOwnerInventorySequence"] > 0)


def _developmental_device_reading(policy, observation, requested_bytes, host_status, *, owner_resources=None, expected_grant=None):
    """Observe owner/grant DATA outside the ledger's atomic probe callback."""
    import os
    from .device_resources import DeviceResourceAdmissionError

    def unavailable(reason):
        raise DeviceResourceAdmissionError(reason, {**observation, "paused": True, "recoverable": True,
            "deviceOwnershipMeasurementRequired": True, "ownerUsageVerified": False,
            "userAction": "Retry after the selected device and its owning process family are measured; allocation controls remain available."})

    if type(requested_bytes) is not int or requested_bytes < 0:
        raise ValueError("developmental device projection requires actual nonnegative allocation bytes")
    if any(observation.get(key) is not True for key in ("capacityMeasured", "allocatorMeasurementVerified")):
        unavailable("The GPU allocator measurement is unavailable; no owner usage was invented")
    age = observation.get("allocatorSampleAgeSeconds")
    if type(age) not in (int, float) or not 0 <= age <= 1.0:
        unavailable("The GPU allocator measurement is stale; retry a fresh device admission")
    ledger, owner = policy.shared_ledger, policy.shared_resource_owner_id
    device = observation["executionDevice"]
    grant = ledger.device_grant(owner, device)
    if (expected_grant is not None and grant != expected_grant or grant.get("owner") != owner
            or grant.get("device_id") != observation.get("deviceId")
            or grant.get("memory_group_id") != observation.get("memoryGroupId")
            or bool(grant.get("shared_with_ram")) is not observation.get("sharedWithRam")):
        unavailable("The GPU measurement does not match its current Main-issued owner grant")
    exclusive = _exclusive_device_family(policy, host_status, os.getpid())
    owned_native = owned_optional = False
    if not exclusive and owner_resources is not None:
        from .ultra_device_resources import OptionalTensorStorageResources, UltraDeviceResources
        from .accelerator_storage import optional_storage_execution
        owned_optional = (type(owner_resources) is OptionalTensorStorageResources
            and optional_storage_execution(device)
            and owner_resources.manager is policy.device_resources
            and getattr(policy.device_resources, "_optional_storage_owner", None) is owner_resources)
        owned_native = ((type(owner_resources) is UltraDeviceResources or owned_optional)
            and owner_resources.policy is policy and not owner_resources._closed)
    family = None
    family_pids = host_status.get("managedMemoryProcessPids")
    family_sequence = host_status.get("managedOwnerInventorySequence")
    if not exclusive:
        getter = getattr(ledger, "device_family_usage", None)
        actor = getattr(policy, "_trusted_memory_actor", None)
        eligible = (actor == owner and host_status.get("managedMemoryScope") == "managed-brain-worker-process-family"
            and host_status.get("memoryAccountingVerified") is True and host_status.get("ramAdmissionVerified") is True
            and isinstance(family_pids, (tuple, list)) and family_pids
            and type(host_status.get("managedMemoryProcessCount")) is int
            and host_status["managedMemoryProcessCount"] == len(family_pids)
            and type(family_sequence) is int and family_sequence > 0)
        if callable(getter) and eligible:
            try:
                family = getter(owner, device, expected_grant=grant,
                    expected_inventory_sequence=family_sequence, expected_owned_pids=tuple(family_pids))
                from .device_family_accounting import require_family_device_usage
                require_family_device_usage(family, grant, owner=owner, expected_inventory_sequence=family_sequence,
                    expected_owned_pids=tuple(family_pids), now_ns=ledger.now_ns())
            except (ValueError, RuntimeError, OSError) as error:
                if not owned_native:
                    unavailable("GPU family measurement awaits every live owned process: " + str(error))
                family = None
        if family is None and not owned_native:
            unavailable("Accelerator family measurement requires the actual Main-owned PID frame and fresh scope-correct process reports")

    def usage(actual):
        if exclusive:
            used = _bytes(actual.get("allocatorAllocatedBytes"))
            if actual.get("allocatorMeasurementVerified") is not True or used is None:
                unavailable("The owning GPU process has no measured allocator residency")
            return used, "main-issued-single-process-family"
        if family is not None:
            from .device_family_accounting import require_family_device_usage, family_usage_with_current_process
            try:
                require_family_device_usage(family, grant, owner=owner, expected_inventory_sequence=family_sequence,
                    expected_owned_pids=tuple(family_pids), now_ns=ledger.now_ns())
                fresh = _bytes(actual.get("allocatorAllocatedBytes"))
                if actual.get("allocatorMeasurementVerified") is not True or fresh is None:
                    unavailable("The current GPU process lost its fresh allocator lower bound")
                used = family_usage_with_current_process(family, current_pid=os.getpid(), current_allocated_bytes=fresh)
            except (ValueError, RuntimeError, OSError) as error:
                unavailable("GPU family measurement changed before allocation: " + str(error))
            return used, ("main-owned-process-family-driver-reports" if family.source_kind == "process-driver"
                else "main-owned-process-family-allocator-reports")
        current = ledger.device_status(owner, observation["memoryGroupId"])
        used = _bytes(current.get("ownerDeviceBytes"))
        if current.get("atomicDeviceReservations") is not True or used is None:
            unavailable("Native GPU owned storage lifetimes are not accounted")
        return used, ("optional-owner-storage-lifetimes-and-promises" if owned_optional
            else "native-owner-storage-lifetimes-and-promises")

    used, basis = usage(observation)
    manager = policy.device_resources
    selection = next((entry for entry in manager.settings["allocations"]
        if entry["deviceId"] == observation["deviceId"]), None)
    demand = getattr(manager, "record_demand", None)
    if selection is not None and selection["enabled"] and selection["autoIncrease"] and callable(demand):
        # Demand is actual owned usage plus the next allocation. The shared
        # Auto rule adds operating headroom within the genuine Main maximum.
        demand(observation["deviceId"], used + requested_bytes, authorized_maximum_bytes=grant["ceiling"])
        updated = manager.device_budget(device, host_status, fresh=True)
        if any(updated.get(key) != observation.get(key) for key in ("deviceId", "executionDevice", "memoryGroupId")):
            unavailable("The GPU identity changed during automatic allocation review")
        if updated.get("capacityMeasured") is not True or updated.get("allocatorMeasurementVerified") is not True:
            unavailable("The GPU became unmeasured during automatic allocation review")
        observation = updated
        used, basis = usage(observation)
    if ledger.device_grant(owner, device) != grant:
        unavailable("The Main-issued GPU grant changed during allocation observation")
    ceiling = _bytes(observation.get("ceilingBytes"))
    if ceiling is None or _bytes(grant.get("ceiling")) is None:
        unavailable("The selected GPU ceiling is unavailable")
    reading = {"deviceId": observation["deviceId"], "executionDevice": device,
        "memoryGroupId": observation["memoryGroupId"], "enabled": observation["enabled"],
        "capacityMeasured": True, "deviceGrantVerified": True, "ownerUsageVerified": True,
        "selectedBudgetBytes": min(ceiling, grant["ceiling"]), "projectedUsageBytes": used + requested_bytes,
        "ownerAllocatedBytes": used, "requestedBytes": requested_bytes, "usageBasis": basis,
        "sharedWithRam": observation["sharedWithRam"], "ownerId": owner,
        "grantEpoch": grant["epoch"], "selectionSha256": grant["selection_sha256"]}
    return observation, reading


def require_developmental_device_allocation(policy, observation, requested_bytes, operation, host_status, *,
                                          owner_resources=None, expected_grant=None):
    """Actual next-allocation boundary; called only outside ledger callbacks."""
    if observation.get("projectionOnly"):
        # Graph co-processors use the ordinary Main-issued RAM owner/grant.
        # They must not demand a nonexistent independent VRAM ledger grant.
        return observation
    if not getattr(policy, "_developmental_allocation_enabled", False) or observation.get("backend") not in {"cuda", "mps", "xpu", "npu", "tpu", "lpu"}:
        return observation
    if observation.get("enabled") is not True:
        return observation
    # A CUDA device can store retained context without a qualified native
    # packed-compute kernel. This is memory admission only: the original
    # compute-support flag and every downstream kernel/permission gate remain.
    from .device_resources import DeviceResourceAdmissionError
    observation, reading = _developmental_device_reading(policy, observation, requested_bytes, host_status,
        owner_resources=owner_resources, expected_grant=expected_grant)
    status = {**host_status, "deviceAllocationReadings": [reading]}
    if reading["sharedWithRam"] and reading["memoryGroupId"] == "ram:system":
        # This is ONLY the ninety-percent DATA projection. Actual ledger/device
        # admission still receives its original unprojected host headroom.
        # An existing projection may already include this shared operation.
        prior = _bytes(status.get("estimatedRamBytes"))
        projected = [_bytes(status.get(key)) for key in
            ("projectedProcessMemoryBytes", "projectedGlobalMemoryBytes")]
        if prior is None or any(value is None or value < prior for value in projected):
            raise DeviceResourceAdmissionError(operation + " awaits a verified shared-RAM allocation projection",
                {**status, "paused": True, "recoverable": True, "unifiedRamProjectionVerified": False})
        pending = max(prior, requested_bytes)
        for key, value in zip(("projectedProcessMemoryBytes", "projectedGlobalMemoryBytes"), projected):
            status[key] = value + pending - prior
        status["estimatedRamBytes"] = pending
        status["unifiedRamProjectionVerified"] = True
    lock = developmental_allocation_lock(status)
    if lock is not None:
        raise DeviceResourceAdmissionError(operation + " is paused near the selected RCC allocation; free agent capacity or increase RCC to continue",
            {**status, **lock, "operation": operation})
    return observation


def developmental_device_status(policy, host_status, *, owner_resources=None):
    """Cached setup/active-boundary observations, never a permission grant."""
    import time
    manager = getattr(policy, "device_resources", None)
    if manager is None or not getattr(policy, "_developmental_allocation_enabled", False):
        return host_status
    key = (id(policy), id(manager.settings), host_status.get("managedOwnerInventorySequence"))
    cached = manager.__dict__.get("_developmental_device_readings_cache")
    if cached is not None and cached[0] == key and 0 <= time.monotonic() - cached[1] < 1.0:
        return {**host_status, "deviceAllocationReadings": cached[2]}
    rows = []
    seen = set()
    try:
        devices = manager.topology()["devices"]
    except (RuntimeError, ValueError, OSError) as error:
        return {**host_status, "deviceAllocationReadings": [], "deviceAllocationMeasurementError": str(error)}
    for device in devices:
        execution = device.get("executionDevice")
        if (device.get("projectionOnly") or device.get("kind") not in {"gpu", "npu", "tpu", "lpu"}
                or device.get("backend") not in {"cuda", "mps", "xpu", "npu", "tpu", "lpu"} or execution in seen):
            continue
        seen.add(execution)
        selection = next((entry for entry in manager.settings["allocations"] if entry["deviceId"] == device["id"]), None)
        if selection is not None and selection["enabled"] is not True:
            continue
        observation = None
        try:
            observation = manager.device_budget(execution, host_status, fresh=False)
            if not observation["enabled"]:
                continue
            _observation, reading = _developmental_device_reading(policy, observation, 0, host_status, owner_resources=owner_resources)
        except (RuntimeError, ValueError, OSError) as error:
            reading = {"deviceId": device["id"], "executionDevice": execution,
                "memoryGroupId": device["memoryGroupId"], "enabled": True,
                "capacityMeasured": observation is not None and observation.get("capacityMeasured") is True,
                "deviceGrantVerified": False, "ownerUsageVerified": False, "reason": str(error)}
        rows.append(reading)
    manager.__dict__["_developmental_device_readings_cache"] = (key, time.monotonic(), rows)
    return {**host_status, "deviceAllocationReadings": rows}

from .exact_prefix_reuse import register_native_pure_helpers as _register_direct_native_helpers
_register_direct_native_helpers(globals())

