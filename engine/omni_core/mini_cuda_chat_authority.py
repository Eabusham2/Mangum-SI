"""Borrow only the original managed CPU owner's optional physical CUDA grant."""
from __future__ import annotations

import os
from pathlib import Path
import re
import sqlite3
import sys

from .acceleration import acceleration_enabled
from .device_resources import DeviceResourceManager
from .mini_connected_load_authority import _ledger_identity, _open_ledger
from .mini_cuda_packed_runtime import _cuda_backend_available, mini_cuda_artifact_present
from .mini_projection_preferences import (is_mini_projection_device_id, match_mini_regional_cuda_projection_cohort,
    mini_cpu_policy_can_borrow_projection, mini_regional_projection_grant_matches)
from .offload import ResourcePolicy
from .shared_resource_ledger import SharedResourceLedger


_CUDA_EXECUTION = re.compile(r"cuda:[0-9]+")


def _managed_projection_coordinates(payer):
    owner, worker_pid = payer.shared_resource_owner_id, os.getpid()
    session, main_text = os.environ.get("OMNI_MEMORY_OWNER_SESSION"), os.environ.get("OMNI_MEMORY_OWNER_PID", "")
    path, ledger = os.environ.get("OMNI_SHARED_RESOURCE_LEDGER"), payer._shared_ledger_instance
    if (payer._trusted_memory_actor != owner or os.environ.get("OMNI_MEMORY_OWNER_SCOPE") != "brain-worker-family"
            or os.environ.get("OMNI_MEMORY_BRAIN_WORKER_PID") != str(worker_pid)
            or not main_text.isascii() or not main_text.isdecimal() or not 1 <= len(main_text) <= 10
            or not path or type(ledger) is not SharedResourceLedger or ledger.path != Path(path) or ledger.pid != worker_pid):
        return None
    main_pid = int(main_text)
    return (owner, session, main_pid, ledger) if 0 < main_pid < 2**31 and main_pid != worker_pid else None


def selected_mini_cuda_chat_grant(payer):
    if (not acceleration_enabled() or type(payer) is not ResourcePolicy or payer.execution_device != "cpu"
            or not mini_cpu_policy_can_borrow_projection(payer) or not mini_cuda_artifact_present()):
        return None
    cuda_torch = _cuda_backend_available()
    shared_direct = False
    if not cuda_torch:
        from .mini_cuda_direct import direct_artifact
        from .trusted_backend_extensions import ordinary_native_observers_qualified

        artifact = direct_artifact() if ordinary_native_observers_qualified() else None
        if artifact is None:
            return None
        shared_direct = sys.platform == "linux" or sys.platform == "win32" and "windows_budget" in artifact[0]
    selected = _managed_projection_coordinates(payer)
    if selected is None:
        return None
    owner, session, main_pid, ledger = selected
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
            shared = bool(grant["shared_with_ram"])
            if ((grant["pid"], grant["session"]) != (main_pid, session)
                    or not _CUDA_EXECUTION.fullmatch(grant["execution_device"])
                    or not grant["device_id"].startswith("cuda:") or not is_mini_projection_device_id(grant["device_id"])
                    or grant["memory_group_id"] != ("ram:system" if shared else grant["device_id"])
                    or shared and not shared_direct):
                return None
            row = db.execute("SELECT budget FROM active_runtime_ram WHERE owner=? AND epoch=? AND pid=? AND session=?",
                (owner, grant["epoch"], main_pid, session)).fetchone()
            if row is None or type(row[0]) is not int or row[0] <= 0 or grant["ceiling"] <= 0 or shared and grant["ceiling"] > row[0]:
                return None
            return grant
    except (ValueError, OSError, sqlite3.Error):
        return None


def selected_mini_cuda_chat_cohort(payer):
    """One complete dedicated Torch-CUDA cohort, not the solo selector."""
    if (not acceleration_enabled() or type(payer) is not ResourcePolicy or payer.execution_device != "cpu"
            or getattr(payer, "_mini_regional_cuda_projection_cohort", None) is None
            or not mini_cpu_policy_can_borrow_projection(payer)
            or not _cuda_backend_available() or not mini_cuda_artifact_present()):
        return None
    selected = _managed_projection_coordinates(payer)
    if selected is None:
        return None
    owner, session, main_pid, ledger = selected
    try:
        with _open_ledger(ledger.path, _ledger_identity(ledger.path), "ro") as db:
            db.execute("BEGIN")
            cohort = match_mini_regional_cuda_projection_cohort(payer, db)
            if cohort is None or any((row["pid"], row["session"]) != (main_pid, session) for row in cohort):
                return None
            row = db.execute("SELECT budget FROM active_runtime_ram WHERE owner=? AND epoch=? AND pid=? AND session=?",
                             (owner, cohort[0]["epoch"], main_pid, session)).fetchone()
            if row is None or type(row[0]) is not int or row[0] <= 0:
                return None
            return cohort
    except (ValueError, OSError, sqlite3.Error):
        return None


class _CudaProjectionBudget:
    def __init__(self, payer, grant):
        self.shared_ledger, self.shared_resource_owner_id = payer._shared_ledger_instance, payer.shared_resource_owner_id
        self.status, self.reserve_ram = payer.status, payer.reserve_ram
        self.device_resources = DeviceResourceManager({"version": 1, "allocations": [
            {"deviceId": grant["device_id"], "enabled": True, "mode": "manual", "percent": 100, "autoIncrease": False}],
            "allowStorageSpill": False, "autoIncreaseStorage": False, "storageDirectories": []}, policy=payer)
        self.device_resources._limits[grant["device_id"]] = grant["ceiling"]

    def require_device(self, device, amount, operation):
        return self.device_resources.require_device(device, amount, operation, self.status(fresh_memory_sample=True))


def mini_cuda_chat_runner(payer):
    """Private runner only, not numerical/performance qualification."""
    grant = selected_mini_cuda_chat_grant(payer)
    if grant is None or grant["shared_with_ram"]:
        return None
    return _torch_cuda_runner(payer, grant, lambda: selected_mini_cuda_chat_grant(payer) == grant)


def mini_cuda_cohort_runner(payer, cohort, device_id):
    if selected_mini_cuda_chat_cohort(payer) != cohort:
        return None
    grant = next((item for item in cohort or () if item["device_id"] == device_id), None)
    if grant is None:
        return None
    return _torch_cuda_runner(payer, grant, lambda: selected_mini_cuda_chat_cohort(payer) == cohort)


def _torch_cuda_runner(payer, grant, confirm):
    from .cooperative_projection import _GpuRunner

    device = grant["execution_device"]
    try:
        budget = _CudaProjectionBudget(payer, grant)
        actual, _ = budget.device_resources._entry(device, budget.status(fresh_memory_sample=True), fresh=True)
    except (ValueError, OSError, RuntimeError):
        return None  # No device window has been acquired at this boundary.
    if ((actual.get("id"), actual.get("executionDevice"), actual.get("memoryGroupId"), actual.get("unifiedMemory"), actual.get("backend"))
            != (grant["device_id"], device, grant["memory_group_id"], False, "cuda")
            or not actual.get("tensorStorageSupported") or type(actual.get("totalBytes")) is not int
            or not 0 < grant["ceiling"] <= actual["totalBytes"]
            or not confirm()):
        return None
    return _GpuRunner(budget, actual)
