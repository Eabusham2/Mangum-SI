"""Consume one exact Main-authorized CPU-only connected Mini archive stage."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import os
from pathlib import Path
import sqlite3
import stat

from .brain_lease import BrainOwnerLease
from .mini_connected_application import _STAGE, _validate_root
from .mini_connected_layout import _TIERS, is_mini_connected_digest, is_mini_connected_id, validate_mini_connected_architecture
from .mini_connected_load_authority import (
    _PID, _REQUEST_ID, _SESSION, _WHERE, _int, _json, _ledger_identity, _load_record, _open_ledger, _require_current_grant, _text,
)
from .mini_connected_sources import _MANIFEST
from .offload import ResourcePolicy
from .owner_process_inventory import read_owner_process_inventory
from .ultra_whole_brain_catalog import _identity as _file_identity


ROLE = "mini-rebind-stage"
METHOD = "stage_mini_connected_pair_rebind"
_PREFIX = ".connected-mini-import-"
_NO_HANDOFF = "Connected Mini identity staging needs its exact one-shot Main handoff"
_HANDOFF_LIMIT = 16384
_FIELDS = {"format", "version", "operation", "executionDevice", "brainId", "sourceBrainId", "storageDirectory",
    "sourceCurrentRootSha256", "sourceOriginRootSha256", "filesystemDeviceId", "hardwareTier", "mainPid", "mainSession",
    "requestId", "ramEpoch", "workerPid", "ramBudgetBytes", "requiredRamBytes", "storagePoolBytes", "requiredStorageBytes"}
_SELECT = f"SELECT ram_epoch,descriptor_json FROM mini_connected_rebind_handoffs WHERE {_WHERE} " \
    "AND typeof(descriptor_json)='text' AND length(CAST(descriptor_json AS BLOB)) BETWEEN 1 AND ? LIMIT 2"


@dataclass(frozen=True, slots=True)
class MiniConnectedRebindStage:
    destination: Path
    current_storage: Path
    origin_storage: Path
    current_root_sha256: str
    origin_root_sha256: str
    policy: ResourcePolicy


def _destination(params):
    if (type(params) is not dict or set(params) != {"brainId", "storagePath"} or not is_mini_connected_id(params.get("brainId"))
            or type(params.get("storagePath")) is not str or not 0 < len(params["storagePath"]) <= 4096 or "\0" in params["storagePath"]):
        raise ValueError("Connected Mini identity staging accepts only its exact brainId and storagePath")
    target = Path(params["storagePath"])
    stage = target.parent.parent
    if (not target.is_absolute() or str(target) != params["storagePath"] or target.name != params["brainId"] or target.parent.name != "rebound"
            or not stage.name.startswith(_PREFIX) or not is_mini_connected_id(stage.name[len(_PREFIX):])):
        raise ValueError("Connected Mini identity staging needs its exact unpublished private import path")
    return target, stage


def _launch(worker, destination, request_id):
    from worker import Worker

    main_pid = os.environ.get("OMNI_MEMORY_OWNER_PID")
    session = os.environ.get("OMNI_MEMORY_OWNER_SESSION")
    worker_pid = os.getpid()
    if (type(worker) is not Worker or worker.worker_role != ROLE or os.environ.get("OMNI_WORKER_ROLE") != ROLE
            or os.environ.get("OMNI_MEMORY_OWNER_SCOPE") != "brain-worker-family"
            or os.environ.get("OMNI_MEMORY_BRAIN_OWNER_ID") != destination.name or worker.brains
            or not _text(request_id, _REQUEST_ID) or not _text(main_pid, _PID) or not _text(session, _SESSION)
            or not 0 < int(main_pid) <= 0x7fffffff or not 0 < worker_pid <= 0x7fffffff or int(main_pid) == worker_pid
            or os.environ.get("OMNI_MEMORY_BRAIN_WORKER_PID", str(worker_pid)) != str(worker_pid)):
        raise ValueError("Connected Mini identity staging needs its exact managed Main launch and separate CPU Worker")
    with worker._active_request_lock:
        if worker._active_request != (METHOD, request_id) or worker._mini_rebind_consumed:
            raise ValueError(_NO_HANDOFF)
        if worker._cooperative_cancel.is_set():
            raise InterruptedError("Connected Mini identity staging was cancelled")
    return destination.name, int(main_pid), session, request_id, worker_pid


def _pin(path, device, *, directory, private=False):
    try:
        info = path.lstat()
        real = path.resolve(strict=True)
    except (OSError, RuntimeError) as error:
        raise ValueError("Connected Mini rebind lost its exact privately staged path") from error
    kind = stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode) and info.st_nlink == 1
    if (not kind or real != path or info.st_dev != device or os.name != "nt" and
            (info.st_uid != os.getuid() or private and stat.S_IMODE(info.st_mode) & 0o077)):
        raise ValueError("Connected Mini rebind refuses linked, foreign-volume or unowned staged data")
    return (info.st_dev, info.st_ino) if directory else _file_identity(info)


def _handoff(raw, epoch, launch, destination, device):
    value = _json(raw)
    if (type(value) is not dict or set(value) != _FIELDS or value["format"] != "omni-main-mini-connected-rebind-handoff"
            or type(value["version"]) is not int or value["version"] != 1 or value["operation"] != "rebind" or value["executionDevice"] != "cpu"
            or value["hardwareTier"] not in _TIERS or (value["brainId"], value["mainPid"], value["mainSession"],
                  value["requestId"], value["workerPid"]) != launch
            or type(value["mainPid"]) is not int or type(value["workerPid"]) is not int
            or value["storageDirectory"] != str(destination) or value["filesystemDeviceId"] != str(device)
            or not is_mini_connected_id(value["sourceBrainId"]) or value["sourceBrainId"] == destination.name
            or not all(is_mini_connected_digest(value[key]) for key in ("sourceCurrentRootSha256", "sourceOriginRootSha256"))
            or not _int(epoch) or not all(_int(value[key]) for key in ("ramEpoch", "ramBudgetBytes", "requiredRamBytes", "storagePoolBytes", "requiredStorageBytes"))
            or value["ramEpoch"] != epoch or value["requiredRamBytes"] > value["ramBudgetBytes"] or value["requiredStorageBytes"] > value["storagePoolBytes"]):
        raise ValueError("Connected Mini identity staging handoff differs from its exact Main CPU owner, request or primary volume")
    return value


def _require_grant(db, launch, value):
    try:
        _require_current_grant(db, launch, value)
    except ValueError as error:
        raise ValueError("Connected Mini identity staging needs its exact current Main CPU resource grant") from error


@contextmanager
def admit_main_mini_connected_rebind(worker, params, request_id):
    """Bind a closed RPC to the original roots, process and temporary CPU epoch."""
    target, stage = _destination(params)
    launch = _launch(worker, target, request_id)
    try:
        device = stage.lstat().st_dev
    except OSError as error:
        raise ValueError("Connected Mini identity staging awaits its exact private import directory") from error
    pins = {}

    def pin(path, *, directory=True, private=False):
        pins[path] = (directory, private, _pin(path, device, directory=directory, private=private))

    def require_pins():
        if any(_pin(path, device, directory=directory, private=private) != identity
               for path, (directory, private, identity) in pins.items()):
            raise ValueError("Connected Mini identity staging lost an exact private import path or selected Root")

    def require_absent():
        if os.path.lexists(target):
            raise ValueError("Connected Mini identity staging requires its original absent target")

    pin(stage.parent)
    pin(stage, private=True)
    pin(target.parent)
    ledger = Path(os.environ.get("OMNI_SHARED_RESOURCE_LEDGER", ""))
    ledger_identity = _ledger_identity(ledger)
    try:
        inventory = read_owner_process_inventory(path=ledger, session=launch[2], actor=launch[0], root_pid=launch[1])
        if any(launch[4] in processes for actor, processes in inventory.owners.items() if actor != launch[0]):
            raise ValueError("Connected Mini identity staging Worker belongs to another Main actor")
        with _open_ledger(ledger, ledger_identity, "ro") as db:
            db.execute("BEGIN")
            rows = db.execute(_SELECT, (*launch, _HANDOFF_LIMIT)).fetchall()
            if len(rows) != 1:
                raise ValueError(_NO_HANDOFF)
            epoch, raw = rows[0]
            value = _handoff(raw, epoch, launch, target, device)
            _require_grant(db, launch, value)
    except sqlite3.Error as error:
        raise ValueError(_NO_HANDOFF) from error

    require_absent()
    payer = ResourcePolicy(target.parent, shared_resource_owner_id=launch[0], shared_storage_pool_bytes=value["storagePoolBytes"],
        hardware_tier=value["hardwareTier"], execution_device="cpu", include_accelerator_memory=False)
    old = value["sourceBrainId"]
    hashes = value["sourceCurrentRootSha256"], value["sourceOriginRootSha256"]
    current, origin = stage / "current" / old, stage / "origin" / old
    original_graph = None
    for storage, wanted in zip((current, origin), hashes, strict=True):
        for directory in (storage.parent, storage, storage / "engine", storage / "engine" / _STAGE):
            pin(directory)
        engine = storage / "engine"
        pin(engine / "brain.json", directory=False)
        pin(engine / _STAGE / _MANIFEST, directory=False)
        with _load_record(engine, "brain.json", payer, value["requiredRamBytes"]) as (root, digest), \
                _load_record(engine / _STAGE, _MANIFEST, payer, value["requiredRamBytes"]) as (wire, _):
            _validate_root(root, old)
            if digest != wanted:
                raise ValueError("Connected Mini identity staging differs from its exact original Root")
            graph = validate_mini_connected_architecture(wire)
            if (graph["graphId"] != old or graph["sha256"] != root["architectureSha256"] or graph["hardwareTier"] != value["hardwareTier"]
                    or original_graph is not None and graph["sha256"] != original_graph
                    or any(region["sourceId"] == target.name for region in graph["regions"])
                    or storage == origin and (root.get("selectedRegions") and not graph.get("inheritedModalitySelectors")
                        or "applicationState" not in root)):
                raise ValueError("Connected Mini identity staging lost its exact original native graph or birth selection")
            original_graph = graph["sha256"]

    require_pins()
    require_absent()
    with BrainOwnerLease(target) as lease:
        try:
            with _open_ledger(ledger, ledger_identity, "rw") as db, db:
                db.execute("BEGIN IMMEDIATE")
                _require_grant(db, launch, value)
                require_pins()
                require_absent()
                lease.assert_exclusive()
                if (_launch(worker, target, request_id) != launch or lease.storage_path != target or
                        db.execute(f"DELETE FROM mini_connected_rebind_handoffs WHERE {_WHERE} AND ram_epoch=? AND descriptor_json=?",
                            (*launch, epoch, raw)).rowcount != 1 or _ledger_identity(ledger) != ledger_identity):
                    raise ValueError(_NO_HANDOFF)
        except sqlite3.Error as error:
            raise ValueError(_NO_HANDOFF) from error
        worker._mini_rebind_consumed = True
        payer.require_disk(value["requiredStorageBytes"], "Connected Mini authorized private identity staging")
        yield MiniConnectedRebindStage(target, current, origin, *hashes, payer)
        require_pins()
        lease.assert_exclusive()
        try:
            with _open_ledger(ledger, ledger_identity, "ro") as db:
                _require_grant(db, launch, value)
        except sqlite3.Error as error:
            raise ValueError("Connected Mini identity staging lost its exact CPU grant during the operation") from error
