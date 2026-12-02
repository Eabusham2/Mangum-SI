"""Consume one Main-owned CPU format-9 Load, inside the original Worker lease.

Only the private launch environment and its existing installation ledger can
authorize this operation. Neither RPC parameters nor a decoded descriptor do.
"""
from __future__ import annotations

from contextlib import closing, contextmanager
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import stat

from .brain_lease import BrainOwnerLease
from .mini_connected_adoption import MiniConnectedLoadPlan, admit_mini_connected_load
from .mini_connected_application import _validate_root
from .mini_connected_layout import validate_mini_connected_architecture
from .mini_projection_preferences import (checked_mini_regional_cuda_projection_cohort, checked_mini_regional_projection,
    selected_mini_storage_policy_sha256)
from .mini_connected_sources import _MANIFEST, _WINDOW, _record, _unique_json
from .mini_creation_origin import _owned_file
from .offload import ResourcePolicy
from .owner_process_inventory import read_owner_process_inventory
from .ultra_whole_brain_catalog import _identity as _file_identity


_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_REQUEST_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}")
_SESSION = re.compile(r"[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}")
_PID = re.compile(r"[1-9][0-9]{0,9}")
_HASH = re.compile(r"[a-f0-9]{64}")
_CHECKPOINT = re.compile(r"[a-f0-9]{32}")
_FIELDS = {"format", "version", "operation", "executionDevice", "hardwareTier", "requestId", "brainId",
    "storageDirectory", "filesystemDeviceId", "architectureSha256", "selectedRootSha256", "mainPid", "mainSession",
    "ramEpoch", "ramBudgetBytes", "requiredRamBytes", "storagePoolBytes", "requiredStorageBytes", "pager"}
_PAGER = {"cpuHotBytes", "residentBytes", "tileBytes", "pageTokens", "scratchBytes"}
_RESUME = {"checkpointId", "manifestSha256"}
_RAM = {"mode", "startPercent", "automaticIncrease"}
_KV = {"storageSettings", "regions"}
_TRAINING = {"workingRamBytes", "privateStorageBytes", "activationStorageBytes", "allocationUnitBytes"}
_HANDOFF_LIMIT = 16 * 1024
_NO_HANDOFF = "Connected Mini Load needs its exact one-shot Main handoff"
_WHERE = "owner=? AND main_pid=? AND main_session=? AND request_id=? AND worker_pid=?"


def _int(value):
    return type(value) is int and 0 < value < (1 << 53)


def _text(value, pattern):
    return type(value) is str and pattern.fullmatch(value) is not None


def _nonfinite(_value):
    raise ValueError("Connected Mini JSON cannot contain a nonfinite number")


def _json(raw):
    try:
        return json.loads(raw, object_pairs_hook=_unique_json, parse_constant=_nonfinite)
    except (UnicodeError, ValueError, RecursionError) as error:
        raise ValueError("Connected Mini needs exact bounded JSON") from error


def _launch_identity(worker, storage, request_id, lease):
    if (not _text(request_id, _REQUEST_ID) or worker.worker_role != "neural"
            or os.environ.get("OMNI_WORKER_ROLE") != "neural"
            or os.environ.get("OMNI_MEMORY_OWNER_SCOPE") != "brain-worker-family"
            or os.environ.get("OMNI_MEMORY_BRAIN_OWNER_ID") != storage.name or not _text(storage.name, _ID)
            or not storage.is_absolute() or storage.resolve(strict=True) != storage or not storage.is_dir()
            or type(lease) is not BrainOwnerLease or lease.storage_path != storage
            or worker._brain_leases.get(storage.name) is not lease
            or storage.name in worker.brains or storage.name in worker._mini_connected_retirements):
        raise ValueError("Connected Mini Load requires its exact managed Worker, saved owner, and original lease")
    lease.assert_exclusive()
    with worker._active_request_lock:
        if worker._active_request != ("load", request_id) or worker._cooperative_cancel.is_set():
            raise ValueError("Connected Mini needs its original live Worker Load request")
    pid_text = os.environ.get("OMNI_MEMORY_OWNER_PID")
    session = os.environ.get("OMNI_MEMORY_OWNER_SESSION")
    worker_pid = os.getpid()
    established_worker_pid = os.environ.get("OMNI_MEMORY_BRAIN_WORKER_PID")
    if (not _text(pid_text, _PID) or not _text(session, _SESSION) or not 0 < worker_pid <= 0x7fffffff
            or (established_worker_pid is not None and established_worker_pid != str(worker_pid))
            or not 0 < int(pid_text) <= 0x7fffffff or int(pid_text) == worker_pid):
        raise ValueError("Connected Mini Load requires its actual Main launch and separate Worker PID")
    return storage.name, int(pid_text), session, request_id, worker_pid


def _ledger_identity(path):
    if not path.is_absolute() or path.is_symlink():
        raise ValueError("Connected Mini Load requires its private installation ledger")
    info = path.lstat()
    if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
            or (os.name != "nt" and (info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) & 0o077))):
        raise ValueError("Connected Mini Load requires its private installation ledger")
    return info.st_dev, info.st_ino


@contextmanager
def _open_ledger(path, identity, mode):
    if _ledger_identity(path) != identity:
        raise ValueError("Connected Mini Load installation ledger changed")
    with closing(sqlite3.connect(path.resolve(strict=True).as_uri() + f"?mode={mode}", uri=True, timeout=0.25)) as db:
        if _ledger_identity(path) != identity:
            raise ValueError("Connected Mini Load installation ledger changed")
        yield db


def _descriptor(raw, epoch, launch, storage, filesystem):
    value = _json(raw)
    if (type(value) is not dict or set(value).difference({"resume", "ramPreference", "kvPlacement", "regionalProjection", "cudaProjectionCohort", "trainingSpill", "trainingStorage"}) != _FIELDS
            or value["format"] != "omni-main-mini-connected-load-handoff"
            or type(value["version"]) is not int or value["version"] != 1 or value["operation"] != "load"
            or value["executionDevice"] != "cpu" or value["hardwareTier"] not in ("micro", "personal", "gpu", "workstation")
            or (value["brainId"], value["mainPid"], value["mainSession"], value["requestId"]) != launch[:4]
            or type(value["mainPid"]) is not int or value["storageDirectory"] != str(storage)
            or value["filesystemDeviceId"] != str(filesystem)
            or not _text(value["architectureSha256"], _HASH) or not _text(value["selectedRootSha256"], _HASH)
            or any(not _int(value[key]) for key in ("ramEpoch", "ramBudgetBytes", "requiredRamBytes", "storagePoolBytes", "requiredStorageBytes"))
            or not _int(epoch) or value["ramEpoch"] != epoch or value["requiredRamBytes"] > value["ramBudgetBytes"]
            or value["requiredStorageBytes"] > value["storagePoolBytes"]):
        raise ValueError("Connected Mini Load handoff does not match its exact Main request, CPU owner or primary volume")
    if "trainingSpill" in value:
        training = value["trainingSpill"]
        if (type(training) is not dict or set(training) != _TRAINING or any(not _int(n) for n in training.values())
                or training["allocationUnitBytes"] < 65536 or training["allocationUnitBytes"] % 4096
                or any(training[key] % training["allocationUnitBytes"] for key in ("privateStorageBytes", "activationStorageBytes"))
                or training["workingRamBytes"] > value["requiredRamBytes"]
                or training["privateStorageBytes"] + training["activationStorageBytes"] >= value["requiredStorageBytes"]):
            raise ValueError("Connected Mini training spill exceeds its exact reviewed allocation")
    if "trainingStorage" in value:
        from .device_resources import validate_device_resource_settings

        settings = validate_device_resource_settings(value["trainingStorage"])
        if ("trainingSpill" not in value or "regionalExecution" in settings or not settings["allowStorageSpill"]
                or not settings["storageDirectories"] or any(not Path(path).is_absolute() for path in settings["storageDirectories"])
                or any(not row["deviceId"].startswith("storage:") for row in settings["allocations"])
                or "kvPlacement" in value and settings != value["kvPlacement"]["storageSettings"]):
            raise ValueError("Connected Mini training storage cannot authorize another device domain")
    if "resume" in value:
        resume = value["resume"]
        if (type(resume) is not dict or set(resume) != _RESUME or not _text(resume["checkpointId"], _CHECKPOINT)
                or not _text(resume["manifestSha256"], _HASH)):
            raise ValueError("Connected Mini Load must identify its exact Root-selected resume manifest")
    if "ramPreference" in value:
        ram = value["ramPreference"]
        if (type(ram) is not dict or set(ram) != _RAM or ram["automaticIncrease"] is not True
                or type(ram["startPercent"]) not in (int, float) or not math.isfinite(ram["startPercent"])
                or (ram["startPercent"] != 0 if ram["mode"] == "auto" else
                    ram["mode"] != "manual" or not 30 <= ram["startPercent"] <= 100)):
            raise ValueError("Connected Mini Load has another RAM preference")
    if "kvPlacement" in value:
        kv = value["kvPlacement"]
        if (type(kv) is not dict or set(kv) != _KV or type(kv["regions"]) is not list or not 2 <= len(kv["regions"]) <= 256):
            raise ValueError("Connected Mini Load needs its original retained KV region map")
        from .device_resources import validate_device_resource_settings

        settings = validate_device_resource_settings(kv["storageSettings"])
        if ("regionalExecution" in settings or not settings["allowStorageSpill"] or not settings["storageDirectories"]
                or any(not Path(path).is_absolute() for path in settings["storageDirectories"])
                or any(not row["deviceId"].startswith("storage:") for row in settings["allocations"])):
            raise ValueError("Connected Mini Load retained KV storage settings cannot authorize another domain")
        if (any(type(row) is not dict or set(row) != {"regionId", "scratchBytes"} or row["regionId"] != f"mini-region-{index}"
                or type(row["scratchBytes"]) is not int or row["scratchBytes"] < 0 or row["scratchBytes"] % 4096
                for index, row in enumerate(kv["regions"]))
                or not 0 < sum(row["scratchBytes"] for row in kv["regions"]) < value["requiredStorageBytes"]):
            raise ValueError("Connected Mini Load retained KV caps exceed or do not match their exact region map")
    if "regionalProjection" in value:
        checked_mini_regional_projection(value["regionalProjection"])
    if "cudaProjectionCohort" in value:
        if "regionalProjection" in value:
            raise ValueError("Connected Mini cannot use a single projection scope with a CUDA cohort")
        checked_mini_regional_cuda_projection_cohort(value["cudaProjectionCohort"])
    pager = value["pager"]
    if (type(pager) is not dict or set(pager) - {"regionCpuHotBytes", "regionResidentBytes"} != _PAGER
            or any(not _int(pager[key]) for key in _PAGER - {"scratchBytes"})
            or type(pager["scratchBytes"]) is not int or pager["scratchBytes"] != 0 or pager["pageTokens"] > 256
            or 2 * (pager["cpuHotBytes"] + pager["residentBytes"]) + pager["tileBytes"] > value["requiredRamBytes"]):
        raise ValueError("Connected Mini Load needs its exact bounded CPU pager without scratch or accelerator")
    if "regionCpuHotBytes" in pager:
        hot = pager["regionCpuHotBytes"]
        if type(hot) is not list or not 2 <= len(hot) <= 256 or any(not _int(n) for n in hot) or sum(hot) > pager["cpuHotBytes"]:
            raise ValueError("Connected Mini regional weight budgets exceed the admitted CPU pager")
    if "regionResidentBytes" in pager:
        resident = pager["regionResidentBytes"]
        if (type(resident) is not list or not 2 <= len(resident) <= 256
                or any(not _int(n) for n in resident) or sum(resident) > pager["residentBytes"]
                or "kvPlacement" in value and len(resident) != len(value["kvPlacement"]["regions"])):
            raise ValueError("Connected Mini regional context budgets exceed the admitted resident pager")
        if "regionCpuHotBytes" in pager and len(resident) != len(pager["regionCpuHotBytes"]):
            raise ValueError("Connected Mini regional weight and context maps must name the same ordered owners")
    if ("kvPlacement" in value and "regionCpuHotBytes" in pager
            and len(pager["regionCpuHotBytes"]) != len(value["kvPlacement"]["regions"])):
        raise ValueError("Connected Mini regional weight and retained KV maps must name the same ordered owners")
    return value


def _require_current_grant(db, launch, value):
    # The active grant retains Main pid/session. A real Worker can update the
    # owner's usage mirror while preserving that grant's exact budget and pool.
    row = db.execute("""SELECT r.budget,r.maximum,r.mode,o.pool,EXISTS (
        SELECT 1 FROM active_runtime_devices d WHERE d.owner=r.owner AND d.epoch=r.epoch
    ) FROM active_runtime_ram r JOIN owners o ON o.owner=r.owner AND o.ram=r.budget
    WHERE r.owner=? AND r.pid=? AND r.session=? AND r.epoch=?""", (*launch[:3], value["ramEpoch"])).fetchone()
    if (row is None or row[0] != value["ramBudgetBytes"] or not _int(row[1]) or row[0] > row[1]
            or row[2] not in (("auto",) if "ramPreference" in value else ("auto", "manual"))
            or row[3] != value["storagePoolBytes"] or row[4] != 0):
        raise ValueError("Connected Mini Load needs its exact current Main CPU resource grant")


def _load_resource_policy(engine, owner, value):
    ram = value.get("ramPreference")
    kv = value.get("kvPlacement")
    settings = None
    training_storage = value.get("trainingStorage")
    if ram is not None or kv is not None or training_storage is not None:
        settings = ({"version": 1, "allowStorageSpill": "trainingSpill" in value, "autoIncreaseStorage": False, "storageDirectories": [], "allocations": []}
                    if kv is None and training_storage is None else
                    {**(kv["storageSettings"] if kv is not None else training_storage),
                     "allocations": list((kv["storageSettings"] if kv is not None else training_storage)["allocations"])})
        if ram is not None:
            settings["allocations"].append({"deviceId": "ram:system", "enabled": True, "mode": ram["mode"],
                "percent": ram["startPercent"] if ram["mode"] == "manual" else 90, "autoIncrease": True})
    payer = ResourcePolicy(engine, shared_resource_owner_id=owner, shared_storage_pool_bytes=value["storagePoolBytes"],
        hardware_tier=value["hardwareTier"], execution_device="cpu", include_accelerator_memory=False,
        device_resource_settings=settings)
    if ram is not None:
        payer._mini_projection_reviewed_ram = (ram["mode"], ram["startPercent"] if ram["mode"] == "manual" else 90)
    if kv is not None:
        payer._mini_projection_reviewed_kv_drives = selected_mini_storage_policy_sha256(kv["storageSettings"])
    if "regionalProjection" in value:
        # It is placement intent until the live per-request device grant
        # carries this same scope; the payer itself still owns only CPU.
        payer._mini_regional_projection = checked_mini_regional_projection(value["regionalProjection"])
    if "cudaProjectionCohort" in value:
        payer._mini_regional_cuda_projection_cohort = checked_mini_regional_cuda_projection_cohort(value["cudaProjectionCohort"])
    return payer


@contextmanager
def _load_record(engine, relative, payer, reviewed_bytes):
    file = _owned_file(engine, relative)
    stat_before = file.lstat()
    # Keep the native reader's parse charge within the reviewed envelope as
    # well as its independent current ResourcePolicy reservation.
    if stat_before.st_size <= 0 or 12 * stat_before.st_size + _WINDOW > reviewed_bytes:
        raise ValueError("Connected Mini selected Load metadata exceeds its reviewed RAM envelope")
    with _record(engine, relative, payer) as pair:
        if _file_identity(file.lstat()) != _file_identity(stat_before):
            raise ValueError("Connected Mini selected Load metadata changed while reading")
        yield pair


def _selected_storage(engine, owner, value, payer):
    from .mini_connected_execution_selection import FIELD, require_mini_connected_execution_manifest

    with _load_record(engine, "brain.json", payer, value["requiredRamBytes"]) as (selected, digest):
        _validate_root(selected, owner)
        if digest != value["selectedRootSha256"] or selected["architectureSha256"] != value["architectureSha256"]:
            raise ValueError("Connected Mini Load selected another saved Root")
        restore_bytes = sum(image["bytes"] for image in selected.get("applicationState", {}).values())
        selector, resume = selected.get(FIELD), value.get("resume")
        if (selector is None) != (resume is None) or (selector is not None and
                (selector["checkpointId"] != resume["checkpointId"] or selector["manifestSha256"] != resume["manifestSha256"])):
            raise ValueError("Connected Mini Load handoff does not own the selected retained cursor")
        if selector is not None:
            relative = f".execution/{selector['checkpointId']}/m-{selector['manifestSha256']}.json"
            if 12 * (selector["bytes"] + _owned_file(engine, "brain.json").stat().st_size) + 2 * _WINDOW > value["requiredRamBytes"]:
                raise ValueError("Connected Mini Load grant omitted its selected cursor metadata")
            with _load_record(engine, relative, payer, value["requiredRamBytes"]) as (manifest, manifest_sha):
                if manifest_sha != selector["manifestSha256"]:
                    raise ValueError("Connected Mini Load lost its exact selected cursor file")
                require_mini_connected_execution_manifest(selected, manifest)
            del manifest
        del selected
    if restore_bytes > value["requiredStorageBytes"]:
        raise ValueError("Connected Mini Load grant omitted the writable restore of its selected application state")
    with _load_record(engine, f"mini-connected-sources/{_MANIFEST}", payer, value["requiredRamBytes"]) as (manifest, _):
        architecture = validate_mini_connected_architecture(manifest)
        if (architecture["graphId"] != owner or architecture["sha256"] != value["architectureSha256"]
                or architecture["hardwareTier"] != value["hardwareTier"]):
            raise ValueError("Connected Mini Load selected another saved native architecture")
        regions, pager = len(architecture["regions"]), value["pager"]
        if "regionalProjection" in value:
            checked_mini_regional_projection(value["regionalProjection"], regions)
        if "cudaProjectionCohort" in value:
            checked_mini_regional_cuda_projection_cohort(value["cudaProjectionCohort"], regions)
        if pager["cpuHotBytes"] < regions or pager["residentBytes"] < regions:
            raise ValueError("Connected Mini Load CPU pager cannot cover every original region")
        if "regionCpuHotBytes" in pager and len(pager["regionCpuHotBytes"]) != regions:
            raise ValueError("Connected Mini Load lost its original regional CPU weight budget map")
        if "regionResidentBytes" in pager and len(pager["regionResidentBytes"]) != regions:
            raise ValueError("Connected Mini Load lost its original regional CPU context budget map")
    return restore_bytes


@contextmanager
def admit_main_mini_connected_load(worker, storage, request_id, lease):
    """After the real owner lease, wrap its existing borrow + load, not lease acquisition."""
    storage = Path(storage)
    launch = _launch_identity(worker, storage, request_id, lease)
    engine = storage / "engine"
    info = engine.lstat()
    if not stat.S_ISDIR(info.st_mode):
        raise ValueError("Connected Mini Load needs its own primary engine volume")
    ledger = Path(os.environ.get("OMNI_SHARED_RESOURCE_LEDGER", ""))
    identity = _ledger_identity(ledger)
    inventory = read_owner_process_inventory(path=ledger, session=launch[2], actor=launch[0], root_pid=launch[1])
    if any(launch[4] in pids for actor, pids in inventory.owners.items() if actor != launch[0]):
        raise ValueError("Connected Mini Load Worker belongs to another Main launch actor")
    try:
        with _open_ledger(ledger, identity, "ro") as db:
            db.execute("BEGIN")
            rows = db.execute(f"SELECT ram_epoch,descriptor_json FROM mini_connected_load_handoffs WHERE {_WHERE} "
                "AND typeof(descriptor_json)='text' AND length(CAST(descriptor_json AS BLOB)) BETWEEN 1 AND ? LIMIT 2",
                (*launch, _HANDOFF_LIMIT)).fetchall()
            if len(rows) != 1:
                raise ValueError(_NO_HANDOFF)
            epoch, raw = rows[0]
            value = _descriptor(raw, epoch, launch, storage, info.st_dev)
            _require_current_grant(db, launch, value)
        # Normal native metering, not an injected measurement provider or a
        # descriptor override of the current Main ceiling.
        payer = _load_resource_policy(engine, launch[0], value)
        if "kvPlacement" in value:
            payer.require_retained_kv_drive_placement()
        restore_bytes = _selected_storage(engine, launch[0], value, payer)
        if _launch_identity(worker, storage, request_id, lease) != launch:
            raise ValueError(_NO_HANDOFF)
        with _open_ledger(ledger, identity, "rw") as db, db:
            db.execute("BEGIN IMMEDIATE")
            _require_current_grant(db, launch, value)
            current_engine = engine.lstat()
            if not stat.S_ISDIR(current_engine.st_mode) or (current_engine.st_dev, current_engine.st_ino) != (info.st_dev, info.st_ino):
                raise ValueError("Connected Mini Load primary engine volume changed before claim")
            if db.execute(f"DELETE FROM mini_connected_load_handoffs WHERE {_WHERE} AND ram_epoch=? AND descriptor_json=?",
                          (*launch, epoch, raw)).rowcount != 1:
                raise ValueError(_NO_HANDOFF)
            if _ledger_identity(ledger) != identity:
                raise ValueError("Connected Mini Load installation ledger changed")
    except sqlite3.Error as error:
        raise ValueError(_NO_HANDOFF) from error

    # No retry/replay, even if the original bounded mount now pauses.
    if restore_bytes:
        payer.require_disk(restore_bytes, "Connected Mini selected mutable application restore")
    if "trainingSpill" in value:
        def require_training_current():
            if worker._brain_leases.get(storage.name) is not lease or os.getpid() != launch[4]:
                raise ValueError("Connected Mini training lost its original Worker lease")
            lease.assert_exclusive()
            current_engine = engine.lstat()
            if (current_engine.st_dev, current_engine.st_ino) != (info.st_dev, info.st_ino):
                raise ValueError("Connected Mini training lost its original primary volume")
            with _open_ledger(ledger, identity, "ro") as db:
                _require_current_grant(db, launch, value)
        require_training_current()
        payer._mini_training_spill_budget = dict(value["trainingSpill"])
        payer._mini_training_spill_require_current = require_training_current
    pager = value["pager"]
    resume = value.get("resume")
    kv = tuple(row["scratchBytes"] for row in value["kvPlacement"]["regions"]) if "kvPlacement" in value else ()
    plan = MiniConnectedLoadPlan(payer, value["selectedRootSha256"], pager["cpuHotBytes"], pager["residentBytes"],
        pager["scratchBytes"], pager["tileBytes"], pager["pageTokens"],
        (resume["checkpointId"], resume["manifestSha256"]) if resume is not None else None, kv,
        tuple(pager.get("regionCpuHotBytes", ())), tuple(pager.get("regionResidentBytes", ())))
    with admit_mini_connected_load(worker, storage, plan):
        yield plan
