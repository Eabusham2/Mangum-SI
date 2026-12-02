"""Borrow the reviewed, transient Main MPS allocation without altering Mini's CPU payer."""
from __future__ import annotations

import os
from pathlib import Path
import sqlite3

from .acceleration import acceleration_enabled
from .device_resources import DeviceResourceManager
from .mini_connected_load_authority import _ledger_identity, _open_ledger
from .mini_metal_direct import DirectMiniMetalResources, intel_metal_device_id, intel_metal_host, native_intel_metal_observation
from .mini_metal_packed_runtime import shader_present
from .mini_projection_preferences import mini_cpu_policy_can_borrow_projection, mini_regional_projection_grant_matches
from .offload import ResourcePolicy
from .shared_resource_ledger import SharedResourceLedger


def _supported_metal_host():
    return shader_present()


def _selected_grant(payer):
    if (not acceleration_enabled() or type(payer) is not ResourcePolicy or payer.execution_device != "cpu"
            or not mini_cpu_policy_can_borrow_projection(payer) or not _supported_metal_host()):
        return None
    owner = payer.shared_resource_owner_id
    session, main_text = os.environ.get("OMNI_MEMORY_OWNER_SESSION"), os.environ.get("OMNI_MEMORY_OWNER_PID", "")
    worker_pid = os.getpid()
    path, ledger = os.environ.get("OMNI_SHARED_RESOURCE_LEDGER"), payer._shared_ledger_instance
    if (payer._trusted_memory_actor != owner or os.environ.get("OMNI_MEMORY_OWNER_SCOPE") != "brain-worker-family"
            or os.environ.get("OMNI_MEMORY_BRAIN_WORKER_PID") != str(worker_pid)
            or not main_text.isascii() or not main_text.isdecimal() or not 1 <= len(main_text) <= 10
            or not path or type(ledger) is not SharedResourceLedger or ledger.path != Path(path) or ledger.pid != worker_pid):
        return None
    main_pid = int(main_text)
    if main_pid == worker_pid:
        return None
    try:
        identity = _ledger_identity(ledger.path)
        with _open_ledger(ledger.path, identity, "ro") as db:
            db.execute("BEGIN")
            grants = ledger._device_grants(db, owner=owner)
            if len(grants) != 1 or not ledger._valid_device_grant(grants[0]):
                return None
            grant = grants[0]
            if not mini_regional_projection_grant_matches(payer, db, grant):
                return None
            if (grant["pid"], grant["session"], grant["execution_device"]) != (main_pid, session, "mps"):
                return None
            physical = grant["device_id"]
            if intel_metal_host():
                if not intel_metal_device_id(physical):
                    return None
                seen = native_intel_metal_observation(physical)
                if seen is None or bool(grant["shared_with_ram"]) != seen["unifiedMemory"]:
                    return None
                if grant["memory_group_id"] != ("ram:system" if seen["unifiedMemory"] else "mps:0"):
                    return None
            elif (physical, grant["memory_group_id"], grant["shared_with_ram"]) != ("mps:0", "ram:system", 1):
                return None
            ram = db.execute("SELECT budget FROM active_runtime_ram WHERE owner=? AND epoch=? AND pid=? AND session=?",
                (owner, grant["epoch"], main_pid, session)).fetchone()
            if (ram is None or type(ram[0]) is not int or ram[0] <= 0 or grant["ceiling"] <= 0
                    or grant["shared_with_ram"] and grant["ceiling"] > ram[0]):
                return None
            return grant
    except (ValueError, OSError, sqlite3.Error):
        # Unavailable/stale optional authority is not another device grant.
        return None


class _ChatProjectionBudget:
    """Device-only facade; status and RAM lease remain the loaded CPU owner's."""

    def __init__(self, payer, grant):
        self.shared_ledger, self.shared_resource_owner_id = payer._shared_ledger_instance, payer.shared_resource_owner_id
        self.status, self.reserve_ram = payer.status, payer.reserve_ram
        if intel_metal_device_id(grant["device_id"]):
            self.device_resources = DirectMiniMetalResources(grant)
            return
        self.device_resources = DeviceResourceManager({"version": 1, "allocations": [
            {"deviceId": "mps:0", "enabled": True, "mode": "manual", "percent": 100, "autoIncrease": False}],
            "allowStorageSpill": False, "autoIncreaseStorage": False, "storageDirectories": []}, policy=payer)
        # The device manager can further limit this ceiling from its actual
        # Metal driver and RAM readings; it cannot enlarge Main's decision.
        self.device_resources._limits["mps:0"] = grant["ceiling"]

    def require_device(self, device, amount, operation):
        self.status(estimated_ram_bytes=amount, fresh_memory_sample=True)
        if type(self.device_resources) is DirectMiniMetalResources:
            return self.device_resources.device_budget(device, self.status(fresh_memory_sample=True))
        return self.device_resources.require_device(device, amount, operation, self.status(fresh_memory_sample=True))


def _selected_runner(payer, grant):
    if type(grant) is not dict or _selected_grant(payer) != grant:
        return None
    from .cooperative_projection import _GpuRunner

    budget = _ChatProjectionBudget(payer, grant)
    return _GpuRunner(budget, {"id": grant["device_id"], "backend": "mps",
        "executionDevice": grant["execution_device"], "memoryGroupId": grant["memory_group_id"],
        "unifiedMemory": bool(grant["shared_with_ram"])},
        direct_mini_metal=budget.device_resources if type(budget.device_resources) is DirectMiniMetalResources else None)
