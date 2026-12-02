"""The managed one-shot authority for a solo Mini's primary KV allocation."""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import os
from pathlib import Path
import sqlite3
import stat
import threading
import weakref

from .mini_connected_load_authority import (
    _HANDOFF_LIMIT, _HASH, _WHERE, _int, _json, _launch_identity, _ledger_identity,
    _load_record, _open_ledger, _require_current_grant, _text,
)
from .offload import ResourcePolicy
from .owner_process_inventory import read_owner_process_inventory
from .ultra_whole_brain_catalog import _identity


_TABLE = "mini_primary_kv_load_handoffs"
_NO_HANDOFF = "Mini primary KV Load needs its exact one-shot Main handoff for spill"
_FIELDS = {"format", "version", "requestId", "brainId", "storageDirectory", "filesystemDeviceId", "engineDirectoryInode",
    "selectedRootSha256", "nativeArchitectureSha256", "contextTokens", "coldPageBudgetBytes", "primaryStoragePoolBytes",
    "mainPid", "mainSession", "ramEpoch", "ramBudgetBytes"}
_SELECTED_STORAGE_FIELD = "selectedStoragePolicySha256"
_TRAINING_FIELD = "trainingSpill"
_TRAINING = {"workingRamBytes", "privateStorageBytes", "activationStorageBytes", "allocationUnitBytes"}
_WIRE = {"brainId", "storagePath", "config"}
_REQUEST = ContextVar("mini_primary_kv_load_request", default=None)


def requests_primary_kv(raw, saved=None):
    return ((isinstance(raw, Mapping) and any(raw.get(key) not in (None, 0)
             for key in ("contextOffloadBudgetBytes", "memoryOffloadBytes")))
            or (isinstance(saved, Mapping) and any(saved.get(key) not in (None, 0)
                for key in ("working_attention_scratch_budget_bytes", "memory_offload_bytes")))
            or isinstance(raw, Mapping) and isinstance(raw.get("deviceResources"), Mapping)
                and raw["deviceResources"].get("allowStorageSpill") is True
            or isinstance(saved, Mapping) and isinstance(saved.get("device_resource_settings"), Mapping)
                and saved["device_resource_settings"].get("allowStorageSpill") is True)


@dataclass
class _Request:
    worker: object
    storage: Path
    request_id: str
    lease: object
    wire: dict
    runtime: object
    thread: int
    owner: object = None
    config: object = None


@contextmanager
def mini_primary_kv_load_request(worker, storage, request_id, lease, wire, runtime):
    """Enter the original Load only; ordinary/foreign selection consumes nothing."""
    if _REQUEST.get() is not None:
        raise ValueError(_NO_HANDOFF)
    request = _Request(worker, storage, request_id, lease, wire, runtime, threading.get_ident())
    token = _REQUEST.set(request)
    try:
        yield
    finally:
        _REQUEST.reset(token)


def require_primary_kv_request(storage, runtime):
    request = _REQUEST.get()
    if (request is None or request.thread != threading.get_ident() or request.storage != storage
            or request.runtime is not runtime or request.owner is not None or type(runtime) is not dict
            or set(request.wire) != _WIRE or request.wire["brainId"] != storage.name
            or request.wire["storagePath"] != str(storage) or request.wire["config"] is not runtime):
        raise ValueError(_NO_HANDOFF)
    try:
        launch = _launch_identity(request.worker, storage, request.request_id, request.lease)
    except (OSError, ValueError) as error:
        raise ValueError(_NO_HANDOFF) from error
    return request, launch


def _engine_stamp(storage):
    engine = storage / "engine"
    info = engine.lstat()
    if not stat.S_ISDIR(info.st_mode) or engine.resolve(strict=True) != engine:
        raise ValueError("Mini primary KV Load needs its exact primary engine directory")
    return info.st_dev, info.st_ino


def _grant(db, launch, value):
    try:
        _require_current_grant(db, launch, {"ramEpoch": value["ramEpoch"],
            "ramBudgetBytes": value["ramBudgetBytes"], "storagePoolBytes": value["primaryStoragePoolBytes"]})
    except ValueError as error:
        raise ValueError("Mini primary KV Load needs its exact current Main CPU resource grant") from error


def _descriptor(raw, epoch, launch, storage, engine):
    value = _json(raw)
    if (type(value) is not dict or set(value) - {_SELECTED_STORAGE_FIELD, _TRAINING_FIELD} != _FIELDS
            or _SELECTED_STORAGE_FIELD in value and not _text(value[_SELECTED_STORAGE_FIELD], _HASH)
            or value["format"] != "omni-main-mini-primary-kv-load-handoff"
            or type(value["version"]) is not int or value["version"] != 1
            or (value["brainId"], value["mainPid"], value["mainSession"], value["requestId"]) != launch[:4]
            or type(value["mainPid"]) is not int or value["storageDirectory"] != str(storage)
            or any(not _text(value[key], _HASH) for key in ("selectedRootSha256", "nativeArchitectureSha256"))
            or any(not _int(value[key]) for key in ("contextTokens", "primaryStoragePoolBytes",
                                                    "ramEpoch", "ramBudgetBytes"))
            or type(value["coldPageBudgetBytes"]) is not int or value["coldPageBudgetBytes"] < 0
            or not _int(epoch) or value["ramEpoch"] != epoch or value["contextTokens"] < 8
            or value["coldPageBudgetBytes"] > value["primaryStoragePoolBytes"]):
        raise ValueError(_NO_HANDOFF)
    if _TRAINING_FIELD in value:
        training = value[_TRAINING_FIELD]
        if (type(training) is not dict or set(training) != _TRAINING or any(not _int(n) for n in training.values())
                or training["allocationUnitBytes"] < 65536 or training["allocationUnitBytes"] % 4096
                or training["workingRamBytes"] > value["ramBudgetBytes"]
                or training["privateStorageBytes"] + training["activationStorageBytes"] > value["primaryStoragePoolBytes"]
                or any(training[key] % training["allocationUnitBytes"] for key in ("privateStorageBytes", "activationStorageBytes"))):
            raise ValueError("Mini model/training spill exceeds its reviewed allocation")
    if (value["filesystemDeviceId"], value["engineDirectoryInode"]) != tuple(map(str, engine)):
        raise ValueError("Mini primary KV Load selected another primary engine directory")
    unit = 4096
    if _SELECTED_STORAGE_FIELD not in value:
        try:
            unit = max(4096, int(os.statvfs(storage / "engine").f_frsize))
        except (AttributeError, OSError):
            unit = 65536
    if value["coldPageBudgetBytes"] % unit:
        raise ValueError("Mini primary KV Load cap is not rounded for its selected primary filesystem")
    return value


def _require_review(config, runtime, value):
    from .mini_native_architecture import require_mini_working_memory_selection
    from .mini_projection_preferences import selected_mini_storage_policy_sha256

    require_mini_working_memory_selection(config.working_memory_mode, config.extended_working_memory,
        memory_offload_bytes=config.memory_offload_bytes, context_offload_bytes=config.working_attention_scratch_budget_bytes,
        device_resources=config.device_resource_settings, allow_primary_kv=True, allow_model_spill=True)
    cold = value["coldPageBudgetBytes"]
    if (cold > 0 and (config.working_memory_mode != "extended" or config.extended_working_memory is not True
            or runtime.get("workingMemoryMode") != "extended" or runtime.get("extendedWorkingMemory") is not True)
            or config.device.lower() not in {"auto", "cpu", "cpu:0"} or runtime.get("device", config.device) not in {"cpu", "cpu:0", "auto"}
            or config.disk_state_offload is not True
            or (config.device_resource_settings is not None and config.device_resource_settings["allowStorageSpill"] is not True)
            or any(type(runtime.get(key)) is not int or runtime[key] != expected for key, expected in (
                ("contextWindowTokens", config.max_seq_len), ("contextOffloadBudgetBytes", config.working_attention_scratch_budget_bytes),
                ("memoryOffloadBytes", config.memory_offload_bytes), ("storagePoolBytes", config.storage_pool_bytes)))
            or type(config.memory_offload_bytes) is not int or config.memory_offload_bytes < 0
            or config.memory_offload_bytes > value["primaryStoragePoolBytes"]
            or (config.max_seq_len, config.working_attention_scratch_budget_bytes, config.storage_pool_bytes) != (
                value["contextTokens"], value["coldPageBudgetBytes"], value["primaryStoragePoolBytes"])
            or config.native_architecture["sha256"] != value["nativeArchitectureSha256"]
            or selected_mini_storage_policy_sha256(config.device_resource_settings) != value.get(_SELECTED_STORAGE_FIELD)):
        raise ValueError("Mini primary KV Load differs from its exact reviewed Extended CPU configuration")


def _require_resident_reopen(request, launch, storage, metadata, config):
    """Reopen former spill DATA without inheriting it as live allocation authority."""
    from .connected_execution import validated_connected_executions
    from .execution_checkpoint import ExecutionCheckpointStore
    from .mini_native_architecture import require_mini_working_memory_selection

    if (config.memory_offload_bytes != 0 or config.working_attention_scratch_budget_bytes != 0
            or config.device.lower() not in {"auto", "cpu", "cpu:0"}):
        raise ValueError("Mini resident reopen needs an explicit CPU selection with both spill budgets off")
    require_mini_working_memory_selection(config.working_memory_mode, config.extended_working_memory,
        memory_offload_bytes=config.memory_offload_bytes, context_offload_bytes=config.working_attention_scratch_budget_bytes,
        device_resources=config.device_resource_settings)

    engine = storage / "engine"
    root = engine / "brain.json"
    engine_identity, root_identity = _engine_stamp(storage), _identity(root.lstat())
    ledger = Path(os.environ.get("OMNI_SHARED_RESOURCE_LEDGER", ""))
    ledger_identity = _ledger_identity(ledger)
    try:
        with _open_ledger(ledger, ledger_identity, "ro") as db:
            row = db.execute("SELECT epoch,budget FROM active_runtime_ram WHERE owner=? AND pid=? AND session=?", launch[:3]).fetchone()
            if row is None or not all(_int(value) for value in row):
                raise ValueError("Mini resident reopen needs its current Main CPU resource grant")
            grant = {"ramEpoch": row[0], "ramBudgetBytes": row[1], "storagePoolBytes": config.storage_pool_bytes}
            _require_current_grant(db, launch, grant)
        payer = ResourcePolicy(engine, shared_resource_owner_id=launch[0], shared_storage_pool_bytes=config.storage_pool_bytes,
            hardware_tier=config.hardware_tier, ram_reserve_bytes=config.ram_reserve_bytes,
            disk_reserve_bytes=config.disk_reserve_bytes, system_ram_share_percent=config.system_ram_share_percent,
            storage_bytes_per_second=config.storage_bytes_per_second, execution_device="cpu", include_accelerator_memory=False)
        with _load_record(engine, "brain.json", payer, row[1]) as (selected, _digest):
            if selected != metadata or selected["brain_id"] != launch[0]:
                raise ValueError("Mini resident reopen selected another saved Root")
        execution = ExecutionCheckpointStore(engine, launch[0], policy=payer).current()
        inherited = validated_connected_executions(metadata.get("connected_executions"))["entries"]
        if (execution is not None and execution["status"] == "suspended"
                or any(entry["status"] in {"queued", "suspended"} for entry in inherited)):
            raise ValueError("Finish or stop the retained Mini turn before switching off storage-backed context")
        if (_launch_identity(request.worker, storage, request.request_id, request.lease) != launch
                or _engine_stamp(storage) != engine_identity or _identity(root.lstat()) != root_identity):
            raise ValueError("Mini resident reopen lost its original Load request or saved Root")
        with _open_ledger(ledger, ledger_identity, "ro") as db:
            _require_current_grant(db, launch, grant)
    except sqlite3.Error as error:
        raise ValueError("Mini resident reopen needs its current Main CPU resource grant") from error


class _Owner:
    def __init__(self, request, launch, value, payer, ledger, identity, engine, root_identity, config):
        self.worker, self.lease = weakref.ref(request.worker), request.lease
        self.storage, self.launch = request.storage, launch
        self.ledger, self.identity, self.engine, self.root_identity = ledger, identity, engine, root_identity
        self.payer, self.value = payer, value
        self.context, self.capacity, self.pool = value["contextTokens"], value["coldPageBudgetBytes"], value["primaryStoragePoolBytes"]
        self.config = (config.native_architecture["sha256"], config.memory_offload_bytes, config.max_seq_len, config.working_memory_slots)
        self.brain = None

    def require_current(self):
        worker = self.worker()
        if (worker is None or worker._brain_leases.get(self.launch[0]) is not self.lease or os.getpid() != self.launch[4]
                or _engine_stamp(self.storage) != self.engine or self.payer.shared_storage_pool_bytes != self.pool
                or self.payer.execution_device != "cpu"):
            raise ValueError("Mini primary KV spill lost its exact managed owner or primary engine")
        self.lease.assert_exclusive()
        try:
            with _open_ledger(self.ledger, self.identity, "ro") as db:
                _grant(db, self.launch, self.value)
        except sqlite3.Error as error:
            raise ValueError("Mini primary KV Load needs its exact current Main CPU resource grant") from error
        return worker

    def require_selected_root(self):
        if _identity((self.storage / "engine/brain.json").lstat()) != self.root_identity:
            raise ValueError("Mini primary KV Load selected Root changed before adoption")

    def require_brain(self, brain):
        worker = self.require_current()
        request = _REQUEST.get()
        if (self.brain is None or self.brain() is not brain or brain._mini_primary_kv_owner is not self
                or brain.resource_policy is not self.payer or brain.storage_path != self.storage
                or worker.brains.get(self.launch[0]) is not brain and (request is None or request.owner is not self)
                or self.capacity > 0 and (brain.config.working_memory_mode != "extended" or brain.config.extended_working_memory is not True)
                or (brain.config.native_architecture["sha256"], brain.config.memory_offload_bytes,
                    brain.config.max_seq_len, brain.config.working_memory_slots) != self.config
                or brain.config.working_attention_scratch_budget_bytes != self.capacity
                or brain.config.storage_pool_bytes != self.pool):
            raise ValueError("Mini primary KV requires its original bound Worker and reviewed capacity")

    def require_settings(self, brain, raw):
        self.require_brain(brain)
        config = brain.config
        for key, current in (("contextWindowTokens", self.context), ("workingMemorySlots", config.working_memory_slots),
                ("workingMemoryMode", config.working_memory_mode), ("extendedWorkingMemory", config.extended_working_memory), ("contextOffloadBudgetBytes", self.capacity),
                ("memoryOffloadBytes", config.memory_offload_bytes), ("storagePoolBytes", self.pool),
                ("deviceResources", config.device_resource_settings), ("memoryResidentItems", config.memory_resident_items)):
            if key in raw and (type(raw[key]) is not type(current) or raw[key] != current):
                raise ValueError("Mini primary KV resource changes require Unload and a fresh reviewed Load")

    def acknowledgement(self, brain):
        self.require_brain(brain)
        self.require_selected_root()
        pager = brain.working_attention_pager
        placement = "selected-drives" if _SELECTED_STORAGE_FIELD in self.value else "primary-volume"
        if (self.capacity > 0 and pager.retained_kv_storage_placement != placement or pager.scratch_budget_bytes != self.capacity
                or pager.resource_policy is not self.payer):
            raise ValueError("Mini retained KV Load did not adopt its exact reviewed pager capacity")
        return {"selectedRootSha256": self.value["selectedRootSha256"],
                "coldPageBudgetBytes": self.capacity, "contextTokens": self.context}


def adopt_selected_primary_kv(storage, metadata, config, runtime):
    request, launch = require_primary_kv_request(storage, runtime)
    # The authenticated Root may record a former allocation. Only a complete
    # explicit zero selection can reopen it without a live spill owner; an
    # omitted/partial selection follows the original positive-handoff path.
    if ((runtime.get("deviceResources") or {}).get("allowStorageSpill") is not True
            and requests_primary_kv(None, metadata["config"]) and all(
            type(runtime.get(key)) is int and runtime[key] == 0
            for key in ("memoryOffloadBytes", "contextOffloadBudgetBytes"))):
        _require_resident_reopen(request, launch, storage, metadata, config)
        return
    engine = _engine_stamp(storage)
    ledger = Path(os.environ.get("OMNI_SHARED_RESOURCE_LEDGER", ""))
    identity = _ledger_identity(ledger)
    try:
        inventory = read_owner_process_inventory(path=ledger, session=launch[2], actor=launch[0], root_pid=launch[1])
        if any(launch[4] in pids for actor, pids in inventory.owners.items() if actor != launch[0]):
            raise ValueError("Mini primary KV Worker belongs to another Main actor")
        with _open_ledger(ledger, identity, "ro") as db:
            db.execute("BEGIN")
            rows = db.execute(f"SELECT ram_epoch,descriptor_json FROM {_TABLE} WHERE {_WHERE} "
                "AND typeof(descriptor_json)='text' AND length(CAST(descriptor_json AS BLOB)) BETWEEN 1 AND ? LIMIT 2",
                (*launch, _HANDOFF_LIMIT)).fetchall()
            if len(rows) != 1:
                raise ValueError(_NO_HANDOFF)
            epoch, raw = rows[0]
            value = _descriptor(raw, epoch, launch, storage, engine)
            _grant(db, launch, value)
        _require_review(config, runtime, value)
        payer = ResourcePolicy(storage / "engine", shared_resource_owner_id=launch[0],
            shared_storage_pool_bytes=value["primaryStoragePoolBytes"], hardware_tier=config.hardware_tier,
            ram_reserve_bytes=config.ram_reserve_bytes, disk_reserve_bytes=config.disk_reserve_bytes,
            system_ram_share_percent=config.system_ram_share_percent, storage_bytes_per_second=config.storage_bytes_per_second,
            device_resource_settings=config.device_resource_settings, execution_device="cpu", include_accelerator_memory=False)
        root = storage / "engine/brain.json"
        root_identity = _identity(root.lstat())
        with _load_record(storage / "engine", "brain.json", payer, value["ramBudgetBytes"]) as (selected, digest):
            if (digest != value["selectedRootSha256"] or selected != metadata or selected["brain_id"] != launch[0]
                    or _identity(root.lstat()) != root_identity):
                raise ValueError("Mini primary KV Load selected another saved Root")
        if _SELECTED_STORAGE_FIELD in value and value["coldPageBudgetBytes"] > 0:
            payer.require_retained_kv_drive_placement()
        else:
            payer.require_disk(value["coldPageBudgetBytes"], "Mini primary retained KV Load cap")
        owner = _Owner(request, launch, value, payer, ledger, identity, engine, root_identity, config)
        if _TRAINING_FIELD in value:
            payer._mini_training_spill_budget = dict(value[_TRAINING_FIELD])
            payer._mini_training_spill_require_current = owner.require_current
        if _launch_identity(request.worker, storage, request.request_id, request.lease) != launch:
            raise ValueError(_NO_HANDOFF)
        with _open_ledger(ledger, identity, "rw") as db, db:
            db.execute("BEGIN IMMEDIATE")
            _grant(db, launch, value)
            owner.require_selected_root()
            if _engine_stamp(storage) != engine:
                raise ValueError("Mini primary KV Load engine directory changed before claim")
            if db.execute(f"DELETE FROM {_TABLE} WHERE {_WHERE} AND ram_epoch=? AND descriptor_json=?",
                          (*launch, epoch, raw)).rowcount != 1 or _ledger_identity(ledger) != identity:
                raise ValueError(_NO_HANDOFF)
    except sqlite3.Error as error:
        raise ValueError(_NO_HANDOFF) from error
    request.config, request.owner = config, owner


def primary_kv_constructor_owner(brain_id, storage, config):
    request = _REQUEST.get()
    if (request is None or request.owner is None or request.config is not config or request.storage != storage
            or request.storage.name != brain_id or request.thread != threading.get_ident() or request.owner.brain is not None):
        raise ValueError(_NO_HANDOFF)
    request.owner.require_current()
    request.owner.require_selected_root()
    return request.owner


def bind_primary_kv_constructor(owner, brain):
    owner.brain = weakref.ref(brain)
    brain._mini_primary_kv_owner = owner
    owner.payer._mini_primary_kv_owner = owner
