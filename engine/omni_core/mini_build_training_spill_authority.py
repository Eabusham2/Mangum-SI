"""Consume Main's exact fresh-Build model/training storage admission.

No saved Root is required or invented. The real managed Worker/lease consumes
one installation row before configuration or ResourcePolicy construction. A
later constructor must still prove the actual Mini Build attempt's custody.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import stat
import struct
import threading
import weakref

from .brain_lease import BrainOwnerLease
from .mini_connected_load_authority import (_HASH, _ID, _REQUEST_ID, _SESSION, _PID,
    _int, _json, _ledger_identity, _open_ledger, _require_current_grant, _text)
from .owner_process_inventory import read_owner_process_inventory


_TABLE = "mini_build_training_spill_handoffs"
_WHERE = "owner=? AND main_pid=? AND main_session=? AND request_id=? AND worker_pid=?"
_COLUMNS = ("owner", "main_pid", "main_session", "request_id", "ram_epoch", "worker_pid", "descriptor_json")
_FIELDS = {"format", "version", "requestId", "brainId", "storageDirectory", "filesystemDeviceId", "storageDirectoryInode",
    "nativeArchitectureSha256", "attempt", "documentSha256", "documentBytes", "documentConfigSha256",
    "initializationSha256", "initializationBytes", "foundationSha256", "builderConfigSha256", "training", "storagePoolBytes",
    "mainPid", "mainSession", "ramEpoch", "ramBudgetBytes"}
_BUDGET = {"workingRamBytes", "privateStorageBytes", "activationStorageBytes", "allocationUnitBytes"}
_TRAINING = _BUDGET | {"modelStorageBytes", "maximumOwnerBytes", "residentTrainingRamBytes", "residentControlBytes", "maximumOperatorRamBytes"}
_CURRENT = ContextVar("omni_mini_build_training_spill_authority", default=None)
_ERROR = "Mini Build model/training spill requires its exact private Main admission"


def _sha(value):
    def sealed(part):
        if part is None: return ["null"]
        if type(part) is bool: return ["boolean", part]
        if type(part) in (int, float): return ["number", struct.pack(">d", float(part)).hex()]
        if type(part) is str: return ["string", part]
        if type(part) is list: return ["array", [sealed(item) for item in part]]
        if type(part) is dict: return ["object", [[key, sealed(part[key])] for key in sorted(part)]]
        raise ValueError("Mini Build source contains non-data values")
    return hashlib.sha256(json.dumps(sealed(value), separators=(",", ":"),
        ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()


def _storage_stamp(storage):
    info = storage.lstat()
    if not stat.S_ISDIR(info.st_mode) or storage.resolve(strict=True) != storage:
        raise ValueError(_ERROR)
    return str(info.st_dev), str(info.st_ino)


def _launch(worker, storage, request_id, lease, *, beginning=False):
    if (not _text(request_id, _REQUEST_ID) or worker.worker_role != "neural"
            or os.environ.get("OMNI_WORKER_ROLE") != "neural"
            or os.environ.get("OMNI_MEMORY_OWNER_SCOPE") != "brain-worker-family"
            or os.environ.get("OMNI_MEMORY_BRAIN_OWNER_ID") != storage.name or not _text(storage.name, _ID)
            or not storage.is_absolute() or storage.resolve(strict=True) != storage
            or type(lease) is not BrainOwnerLease or lease.storage_path != storage
            or worker._brain_leases.get(storage.name) is not lease):
        raise ValueError(_ERROR)
    lease.assert_exclusive()
    if beginning:
        with worker._active_request_lock:
            if worker._active_request != ("create", request_id) or worker._cooperative_cancel.is_set():
                raise ValueError(_ERROR)
        if storage.name in worker.brains:
            raise ValueError("Mini Build storage cannot replace an already loaded brain")
    main_pid = os.environ.get("OMNI_MEMORY_OWNER_PID")
    session = os.environ.get("OMNI_MEMORY_OWNER_SESSION")
    pid = os.getpid()
    if (not _text(main_pid, _PID) or not _text(session, _SESSION) or not 0 < int(main_pid) <= 0x7fffffff
            or not 0 < pid <= 0x7fffffff or int(main_pid) == pid
            or os.environ.get("OMNI_MEMORY_BRAIN_WORKER_PID", str(pid)) != str(pid)):
        raise ValueError(_ERROR)
    return storage.name, int(main_pid), session, request_id, pid


def _table(db):
    columns = db.execute(f"PRAGMA table_xinfo({_TABLE})").fetchall()
    if (len(columns) != len(_COLUMNS) or any(row[1] != _COLUMNS[index]
            or row[2] != ("INTEGER" if index in (1, 4, 5) else "TEXT") or row[3] != 1
            or row[4] is not None or row[5] != (index + 1 if index < 4 else 0) or row[6] != 0
            for index, row in enumerate(columns)) or db.execute(
                "SELECT 1 FROM sqlite_schema WHERE type='trigger' AND tbl_name=? LIMIT 1", (_TABLE,)).fetchone()):
        raise ValueError(_ERROR)


def _source(path, extent, digest=None):
    if not _int(extent):
        raise ValueError(_ERROR)
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    with os.fdopen(descriptor, "rb") as stream:
        before = os.fstat(stream.fileno())
        if (not stat.S_ISREG(before.st_mode) or before.st_nlink != 1 or before.st_size != extent
                or path.is_symlink()):
            raise ValueError(_ERROR)
        raw = stream.read(extent + 1)
        after = os.fstat(stream.fileno())
    version = lambda info: (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_nlink)
    if len(raw) != extent or version(before) != version(after) or version(after) != version(path.lstat()):
        raise ValueError("Mini Build source changed during its exact private admission")
    if digest is not None and hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Mini Build source differs from its sealed Main review")
    value = _json(raw)
    if type(value) is not dict:
        raise ValueError(_ERROR)
    return value


def _sources(storage, value, *, original=False):
    document = _source(storage / "brain.json", value["documentBytes"], value["documentSha256"]) if original else None
    initialization = _source(storage / "initialization.json", value["initializationBytes"], value["initializationSha256"]) if original else None
    if not original:
        # Progress and task-state writes are legitimate after Create starts;
        # they cannot change the original resource selection or born geometry.
        paths = (storage / "brain.json", storage / "initialization.json")
        sizes = [path.lstat().st_size for path in paths]
        if any(not _int(size) or size * 32 > value["ramBudgetBytes"] for size in sizes):
            raise ValueError(_ERROR)
        document, initialization = (_source(path, size) for path, size in zip(paths, sizes))
    readiness, config = document.get("readiness"), document.get("config")
    recovery = readiness.get("recovery") if type(readiness) is dict else None
    foundation = initialization.get("foundation")
    if (document.get("id") != value["brainId"] or type(readiness) is not dict
            or readiness.get("state") != "initializing" or readiness.get("attempt") != value["attempt"]
            or type(config) is not dict or _sha(config) != value["documentConfigSha256"]
            or type(config.get("nativeArchitecture")) is not dict
            or config["nativeArchitecture"].get("sha256") != value["nativeArchitectureSha256"]
            or type(recovery) is not dict or type(recovery.get("foundation")) is not dict
            or initialization.get("brainId") != value["brainId"] or initialization.get("phase") not in ("foundation", "initial-learning")
            or type(foundation) is not dict or _sha(foundation) != value["foundationSha256"]
            or foundation.get("origin") != "ground-up"
            or recovery["foundation"].get("origin") != "ground-up"
            or recovery["foundation"].get("hardwareTier") != foundation.get("hardwareTier")
            or recovery["foundation"].get("modalities") != foundation.get("modalities")
            or config["nativeArchitecture"].get("hardwareTier") != foundation.get("hardwareTier")):
        raise ValueError("Mini Build storage lost its original initializing document or native birth plan")


def _sources_stamp(storage):
    result = []
    for name in ("brain.json", "initialization.json"):
        info = (storage / name).lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError(_ERROR)
        result.append((info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_nlink))
    return tuple(result)


def _descriptor(raw, epoch, launch, storage, params):
    value = _json(raw)
    if (type(value) is not dict or set(value) != _FIELDS
            or value["format"] != "omni-main-mini-build-training-spill-handoff" or type(value["version"]) is not int or value["version"] != 1
            or (value["brainId"], value["mainPid"], value["mainSession"], value["requestId"]) != launch[:4]
            or type(value["mainPid"]) is not int or value["storageDirectory"] != str(storage)
            or any(not _text(value[key], _HASH) for key in ("nativeArchitectureSha256", "documentSha256", "documentConfigSha256",
                "initializationSha256", "foundationSha256", "builderConfigSha256"))
            or any(not _int(value[key]) for key in ("attempt", "documentBytes", "initializationBytes", "storagePoolBytes", "ramEpoch", "ramBudgetBytes"))
            or not _int(epoch) or value["ramEpoch"] != epoch or _sha(params.get("config")) != value["builderConfigSha256"]
            or (value["filesystemDeviceId"], value["storageDirectoryInode"]) != _storage_stamp(storage)):
        raise ValueError(_ERROR)
    training = value["training"]
    if (type(training) is not dict or set(training) != _TRAINING or any(not _int(part) for part in training.values())
            or training["allocationUnitBytes"] < 65536 or training["allocationUnitBytes"] % 4096
            or training["workingRamBytes"] > value["ramBudgetBytes"]
            or sum(training[key] for key in ("modelStorageBytes", "privateStorageBytes", "activationStorageBytes")) > value["storagePoolBytes"]
            or any(training[key] % training["allocationUnitBytes"] for key in ("modelStorageBytes", "privateStorageBytes", "activationStorageBytes"))
            or max(value["documentBytes"], value["initializationBytes"]) * 32 > value["ramBudgetBytes"]):
        raise ValueError("Mini Build storage exceeds its sealed model/training allocation")
    from .mini_native_architecture import validate_mini_native_architecture
    native = validate_mini_native_architecture(params.get("nativeArchitecture"))
    raw_config = params.get("config")
    if (native["sha256"] != value["nativeArchitectureSha256"] or type(raw_config) is not dict
            or raw_config.get("memoryOffloadBytes") != 0 or raw_config.get("contextOffloadBudgetBytes") != 0
            or type(raw_config.get("deviceResources")) is not dict or raw_config["deviceResources"].get("allowStorageSpill") is not True
            or raw_config.get("nativeArchitecture") != params.get("nativeArchitecture")):
        raise ValueError("Mini Build model/training storage cannot grant another architecture or inference KV mode")
    _sources(storage, value, original=True)
    return value


class _BuildAuthority:
    def __init__(self, worker, storage, request_id, lease, launch, value, ledger, identity):
        self.worker, self.storage, self.request_id, self.lease = weakref.ref(worker), storage, request_id, lease
        self.launch, self.value, self.ledger, self.identity = launch, value, ledger, identity
        self.thread, self.brain, self.payer = threading.get_ident(), None, None
        self._sources_stamp = None

    def require_current(self):
        worker = self.worker()
        if (worker is None
                or _launch(worker, self.storage, self.request_id, self.lease) != self.launch
                or _storage_stamp(self.storage) != (self.value["filesystemDeviceId"], self.value["storageDirectoryInode"])):
            raise ValueError(_ERROR)
        if self.brain is not None:
            brain = self.brain()
            if brain is None or getattr(brain, "_mini_build_training_spill_owner", None) is not self:
                raise ValueError(_ERROR)
            if worker.brains.get(self.launch[0]) is not brain and _CURRENT.get() is not self:
                raise ValueError(_ERROR)
            if hasattr(brain, "resource_policy") and brain.resource_policy is not self.payer:
                raise ValueError(_ERROR)
        if self.payer is not None:
            if (self.payer.shared_storage_pool_bytes != self.value["storagePoolBytes"] or self.payer.execution_device != "cpu"
                    or self.payer._mini_training_spill_budget != {key: self.value["training"][key] for key in _BUDGET}
                    or self.payer._mini_training_spill_require_current != self.require_current):
                raise ValueError("Mini Build storage changed its original authenticated payer or budget")
        stamp = _sources_stamp(self.storage)
        if stamp != self._sources_stamp:
            _sources(self.storage, self.value)
            if _sources_stamp(self.storage) != stamp:
                raise ValueError("Mini Build source changed during its current-policy review")
            self._sources_stamp = stamp
        with _open_ledger(self.ledger, self.identity, "ro") as db:
            _require_current_grant(db, self.launch, self.value)


@contextmanager
def mini_build_training_spill_scope(worker, storage, request_id, lease, params):
    """Wrap the original Mini config parse and Create under its real lease."""
    raw = params.get("config")
    selected = type(raw) is dict and type(raw.get("deviceResources")) is dict and raw["deviceResources"].get("allowStorageSpill") is True
    if not selected:
        yield None
        return
    storage = Path(storage)
    if _CURRENT.get() is not None:
        raise ValueError(_ERROR)
    launch = _launch(worker, storage, request_id, lease, beginning=True)
    ledger = Path(os.environ.get("OMNI_SHARED_RESOURCE_LEDGER", ""))
    identity = _ledger_identity(ledger)
    try:
        inventory = read_owner_process_inventory(path=ledger, session=launch[2], actor=launch[0], root_pid=launch[1])
        if any(launch[4] in pids for actor, pids in inventory.owners.items() if actor != launch[0]):
            raise ValueError(_ERROR)
        with _open_ledger(ledger, identity, "rw") as db, db:
            db.execute("BEGIN IMMEDIATE")
            _table(db)
            rows = db.execute(f"SELECT ram_epoch,descriptor_json FROM {_TABLE} WHERE {_WHERE} AND typeof(descriptor_json)='text' "
                "AND length(CAST(descriptor_json AS BLOB)) BETWEEN 1 AND 16384 LIMIT 2", launch).fetchall()
            if len(rows) != 1:
                raise ValueError(_ERROR)
            epoch, encoded = rows[0]
            value = _descriptor(encoded, epoch, launch, storage, params)
            _require_current_grant(db, launch, value)
            if _launch(worker, storage, request_id, lease, beginning=True) != launch or db.execute(
                    f"DELETE FROM {_TABLE} WHERE {_WHERE} AND ram_epoch=? AND descriptor_json=?", (*launch, epoch, encoded)).rowcount != 1:
                raise ValueError(_ERROR)
        owner = _BuildAuthority(worker, storage, request_id, lease, launch, value, ledger, identity)
    except sqlite3.Error as error:
        raise ValueError(_ERROR) from error
    token = _CURRENT.set(owner)
    try:
        owner.require_current()
        yield owner
    finally:
        _CURRENT.reset(token)


def mini_build_training_spill_config_allowed(value=None):
    owner = _CURRENT.get()
    if owner is None or owner.thread != threading.get_ident():
        return False
    if value is not None:
        raw = type(value) is dict
        native = value.get("nativeArchitecture") if raw else getattr(value, "native_architecture", None)
        if native is not None and (type(native) is not dict or native.get("sha256") != owner.value["nativeArchitectureSha256"]):
            return False
        memory = value.get("memoryOffloadBytes", 0) if raw else getattr(value, "memory_offload_bytes", None)
        context = value.get("contextOffloadBudgetBytes", 0) if raw else getattr(value, "working_attention_scratch_budget_bytes", None)
        if memory != 0 or context != 0:
            return False
    owner.require_current()
    return True


def bind_mini_build_training_spill(brain_id, path, config, brain, attempt=None, *, core_path=None):
    """Only the original authenticated Build attempt can issue a live payer."""
    owner = _CURRENT.get()
    if owner is None:
        return None
    from .mini_adaptive_application import _BUILD_LEASE, _MiniBuildAttempt
    binding = _BUILD_LEASE.get()
    if (owner.brain is not None or brain_id != owner.launch[0] or Path(path) != owner.storage
            or binding != (owner.lease, threading.get_ident())
            or not mini_build_training_spill_config_allowed(config)):
        raise ValueError(_ERROR)
    if core_path is None:
        if (type(attempt) is not _MiniBuildAttempt or attempt.lease is not owner.lease
                or attempt.storage.path != owner.storage or attempt.engine.path != owner.storage / "engine"):
            raise ValueError(_ERROR)
        attempt.assert_proof()
    elif (attempt is not None or not isinstance(core_path, Path) or core_path.is_symlink()
            or not core_path.is_file() or not core_path.resolve(strict=True).is_relative_to(owner.storage / "engine")):
        raise ValueError("Mini Build resume lost its existing authenticated native generation")
    from .offload import ResourcePolicy
    payer = ResourcePolicy(owner.storage / "engine", shared_resource_owner_id=brain_id,
        shared_storage_pool_bytes=config.storage_pool_bytes, hardware_tier=config.hardware_tier,
        ram_reserve_bytes=config.ram_reserve_bytes, disk_reserve_bytes=config.disk_reserve_bytes,
        system_ram_share_percent=config.system_ram_share_percent, storage_bytes_per_second=config.storage_bytes_per_second,
        device_resource_settings=config.device_resource_settings, execution_device="cpu", include_accelerator_memory=False)
    if config.storage_pool_bytes != owner.value["storagePoolBytes"]:
        raise ValueError("Mini Build storage selected another shared pool")
    owner.brain, owner.payer = weakref.ref(brain), payer
    brain._mini_build_training_spill_owner = owner
    payer._mini_training_spill_budget = {key: owner.value["training"][key] for key in _BUDGET}
    payer._mini_training_spill_require_current = owner.require_current
    owner.require_current()
    return payer


__all__ = ["mini_build_training_spill_scope", "mini_build_training_spill_config_allowed", "bind_mini_build_training_spill"]
