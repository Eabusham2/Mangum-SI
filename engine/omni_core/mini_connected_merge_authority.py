"""Consume one Main-owned, CPU-only Mini Merge operation under its original lease.

The private Main installation ledger authorizes the operation. The RPC's
ordered declarations can only agree with that grant, never supply authority.
"""
from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import sqlite3
import stat

from .brain_lease import BrainOwnerLease
from .mini_connected_application import _STAGE, _validate_root
from .mini_connected_layout import _TIERS, is_mini_connected_digest, is_mini_connected_id, validate_mini_connected_architecture
from .mini_connected_load_authority import (
    _PAGER, _PID, _REQUEST_ID, _SESSION, _WHERE, _int, _json, _ledger_identity, _load_record, _open_ledger,
    _require_current_grant, _text,
)
from .mini_connected_merge import MiniConnectedAssemblyPlan, MiniConnectedParentSource, _retained_merge_parents, admit_mini_connected_assembly
from .mini_connected_sources import _MANIFEST
from .mini_native_architecture import FRESH_RUNTIME_PROFILES, FRESH_VERSION
from .offload import ResourcePolicy
from .owner_process_inventory import read_owner_process_inventory
from .ultra_whole_brain_catalog import _identity as _file_identity
from .unlearning_fence import SourceCleanupRequired, read_source_fence, require_snapshot_source_fence


_FIELDS = {"format", "version", "operation", "executionDevice", "hardwareTier", "requestId", "brainId",
    "storageDirectory", "filesystemDeviceId", "mainPid", "mainSession", "ramEpoch", "ramBudgetBytes",
    "requiredRamBytes", "storagePoolBytes", "requiredStorageBytes", "pager", "parents", "selectedRootSha256"}
_PARENT_FIELDS = {"brainId", "enginePath", "generationSha256", "rootSha256"}
_HANDOFF_LIMIT = 65536
_NO_HANDOFF = "Connected Mini Merge needs its exact one-shot Main handoff"


def _launch_identity(worker, storage, request_id, lease, operation):
    from worker import Worker

    if (operation not in ("assemble", "verify") or not _text(request_id, _REQUEST_ID) or type(worker) is not Worker
            or worker.worker_role != "neural" or os.environ.get("OMNI_WORKER_ROLE") != "neural"
            or os.environ.get("OMNI_MEMORY_OWNER_SCOPE") != "brain-worker-family"
            or os.environ.get("OMNI_MEMORY_BRAIN_OWNER_ID") != storage.name or not is_mini_connected_id(storage.name)
            or not storage.is_absolute() or storage.resolve(strict=True) != storage or not storage.is_dir()
            or storage.parent.name != "target" or not is_mini_connected_id(storage.parent.parent.name)
            or storage.parent.parent.parent.name != ".full-merges"
            or type(lease) is not BrainOwnerLease or lease.storage_path != storage
            or worker._brain_leases.get(storage.name) is not lease
            or storage.name in worker.brains or storage.name in worker._mini_connected_retirements):
        raise ValueError("Connected Mini Merge needs its exact managed Worker, private destination, and original lease")
    lease.assert_exclusive()
    with worker._active_request_lock:
        if worker._active_request != (f"full_merge_{operation}", request_id):
            raise ValueError("Connected Mini Merge needs its original active Worker Merge request")
        if worker._cooperative_cancel.is_set():
            raise InterruptedError("Connected Mini Merge request was cancelled")
    pid_text = os.environ.get("OMNI_MEMORY_OWNER_PID")
    session = os.environ.get("OMNI_MEMORY_OWNER_SESSION")
    worker_pid = os.getpid()
    established_worker_pid = os.environ.get("OMNI_MEMORY_BRAIN_WORKER_PID")
    if (not _text(pid_text, _PID) or not _text(session, _SESSION) or not 0 < worker_pid <= 0x7fffffff
            or (established_worker_pid is not None and established_worker_pid != str(worker_pid))
            or not 0 < int(pid_text) <= 0x7fffffff or int(pid_text) == worker_pid):
        raise ValueError("Connected Mini Merge needs its actual Main launch and separate Worker PID")
    return storage.name, int(pid_text), session, request_id, worker_pid


def _descriptor(raw, epoch, launch, storage, filesystem, operation, declarations, config):
    value = _json(raw)
    if (type(value) is not dict or set(value) != _FIELDS or value["format"] != "omni-main-mini-connected-merge-handoff"
            or type(value["version"]) is not int or value["version"] != 1 or value["operation"] != operation
            or value["executionDevice"] != "cpu" or value["hardwareTier"] not in _TIERS
            or (value["brainId"], value["mainPid"], value["mainSession"], value["requestId"]) != launch[:4]
            or type(value["mainPid"]) is not int or value["storageDirectory"] != str(storage)
            or value["filesystemDeviceId"] != str(filesystem)
            or any(not _int(value[key]) for key in ("ramEpoch", "ramBudgetBytes", "requiredRamBytes", "storagePoolBytes", "requiredStorageBytes"))
            or not _int(epoch) or value["ramEpoch"] != epoch or value["requiredRamBytes"] > value["ramBudgetBytes"]
            or value["requiredStorageBytes"] > value["storagePoolBytes"]):
        raise ValueError("Connected Mini Merge handoff differs from its exact Main request, CPU owner, or primary volume")
    selected = value["selectedRootSha256"]
    if not is_mini_connected_digest(selected) and (selected is not None or operation != "assemble"):
        raise ValueError("Connected Mini Merge handoff must name the exact selected Root for verification")
    parents, pager = value["parents"], value["pager"]
    if type(parents) is not list or len(parents) < 2:
        raise ValueError("Connected Mini Merge needs its exact ordered approved parents")
    if (type(pager) is not dict or set(pager) != _PAGER
            or any(not _int(pager[key]) for key in _PAGER - {"scratchBytes"})
            or type(pager["scratchBytes"]) is not int or pager["scratchBytes"] != 0 or pager["pageTokens"] > 256
            or min(pager["cpuHotBytes"], pager["residentBytes"]) < len(parents)
            or 2 * (pager["cpuHotBytes"] + pager["residentBytes"]) + pager["tileBytes"] > value["requiredRamBytes"]):
        raise ValueError("Connected Mini Merge needs its exact bounded CPU pager without scratch or accelerator")
    identities = {storage.name}
    sources, expected = [], []
    for parent in parents:
        if (type(parent) is not dict or set(parent) != _PARENT_FIELDS or not is_mini_connected_id(parent["brainId"])
                or parent["brainId"] in identities or parent["enginePath"] != f"merge/parents/{parent['brainId']}/engine"
                or not is_mini_connected_digest(parent["generationSha256"]) or not is_mini_connected_digest(parent["rootSha256"])):
            raise ValueError("Connected Mini Merge needs distinct ordered approved parents at their exact private locations")
        identity = parent["brainId"]
        identities.add(identity)
        sources.append(MiniConnectedParentSource(identity, parent["enginePath"], parent["generationSha256"], parent["rootSha256"]))
        expected.append({key: parent[key] for key in ("brainId", "enginePath", "generationSha256")})
    if operation == "assemble":
        if type(declarations) is not list or declarations != expected:
            raise ValueError("Connected Mini Merge request differs from its ordered approved private parents")
        if type(config) is not dict or config != {"architectureChoice": "mini"}:
            raise ValueError("Connected Mini Merge accepts no RPC-supplied CPU policy or config overrides")
    elif declarations is not None or config is not None:
        raise ValueError("Connected Mini Merge Verify uses only its exact staged parents and Main-reviewed CPU policy")
    return value, tuple(sources)


def _path_identity(path, filesystem, *, directory=False, optional=False):
    try:
        info = path.lstat()
    except FileNotFoundError:
        if optional:
            return None
        raise ValueError("Connected Mini Merge is missing selected owned storage") from None
    right_kind = stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode) and info.st_nlink == 1
    if not right_kind or info.st_dev != filesystem or path.resolve(strict=True) != path:
        raise ValueError("Connected Mini Merge cannot borrow linked, foreign-volume, or special selected storage")
    return (info.st_dev, info.st_ino) if directory else _file_identity(info)


def _parent_root(root, source, value, payer, pin):
    # The archive generation is Main's frozen host identity. Recheck its
    # actual native Root; assembly verifies the complete selected role closure.
    with _load_record(root.parent, root.name, payer, value["requiredRamBytes"]) as (metadata, digest):
        if metadata.get("format") == "omni-mini-connected-engine":
            _validate_root(metadata, source.brain_id)
            if digest != source.root_sha256 or "connectedExecution" in metadata or "applicationState" not in metadata:
                raise ValueError("Connected Mini nested Merge needs the exact quiet selected parent Root")
            engine = root.parent
            stage = engine / _STAGE
            pin(stage, directory=True); pin(stage / _MANIFEST)
            with _load_record(stage, _MANIFEST, payer, value["requiredRamBytes"]) as (manifest, _):
                graph = validate_mini_connected_architecture(manifest)
                if graph["graphId"] != source.brain_id or graph["sha256"] != metadata["architectureSha256"]:
                    raise ValueError("Connected Mini nested Merge needs the exact frozen parent descriptor")
            require_snapshot_source_fence(source.brain_id, metadata, engine, policy=payer)
            return graph["hardwareTier"], 9
        config = metadata.get("config")
        native = config.get("native_architecture") if type(config) is dict else None
        if (metadata.get("brain_id") != source.brain_id or digest != source.root_sha256
                or metadata.get("release_format") != "stable-1.0" or type(native) is not dict
                or type(native.get("formatVersion")) is not int or native["formatVersion"] != FRESH_VERSION
                or native.get("architectureChoice") != "mini" or native.get("runtimeProfile") not in FRESH_RUNTIME_PROFILES
                or config.get("origin_kind") != "ground-up" or config.get("hardware_tier") not in _TIERS
                or native.get("hardwareTier") != config["hardware_tier"]):
            raise ValueError("Connected Mini Merge parent differs from its exact format-8 LittleBit Root")
        require_snapshot_source_fence(source.brain_id, metadata)
        return config["hardware_tier"], 8


def _selected_storage(worker, storage, engine, filesystem, value, sources, payer):
    pins = {}

    def pin(path, *, directory=False, optional=False):
        identity = _path_identity(path, filesystem, directory=directory, optional=optional)
        pins[path] = directory, optional, identity
        return identity

    root, stage = engine / "brain.json", engine / _STAGE
    root_pin, stage_pin = pin(root, optional=True), pin(stage, directory=True, optional=True)
    if (root_pin is None) != (value["selectedRootSha256"] is None) or (root_pin is not None and stage_pin is None):
        raise ValueError("Connected Mini Merge destination differs from its reviewed selected Root or unpublished stage")
    if read_source_fence(storage.name, policy=payer) is not None:
        raise SourceCleanupRequired("Connected Mini Merge cannot write or reopen a destination under installed source cleanup")
    restore_bytes, output_architecture = 0, None
    if root_pin is not None:
        with _load_record(engine, "brain.json", payer, value["requiredRamBytes"]) as (selected, digest):
            _validate_root(selected, storage.name)
            if digest != value["selectedRootSha256"]:
                raise ValueError("Connected Mini Merge destination differs from its exact selected Root")
            output_architecture = selected["architectureSha256"]
            restore_bytes = sum(image["bytes"] for image in selected.get("applicationState", {}).values())
        if value["operation"] == "verify" and restore_bytes > value["requiredStorageBytes"]:
            raise ValueError("Connected Mini Merge grant omitted the selected application-state restore")

    if stage_pin is not None:
        pin(stage / _MANIFEST)
        with _load_record(stage, _MANIFEST, payer, value["requiredRamBytes"]) as (manifest, _):
            graph = validate_mini_connected_architecture(manifest)
            expected = tuple((source.brain_id, source.root_sha256) for source in sources)
            if (graph["graphId"] != storage.name or graph["hardwareTier"] != value["hardwareTier"]
                    or (output_architecture is not None and graph["sha256"] != output_architecture)
                    or _retained_merge_parents(graph) != expected):
                raise ValueError("Connected Mini Merge retained parents differ from the ordered Main selection or selected Root")
            inputs = tuple((storage / source.engine_path, None) for source in sources) if graph.get("inheritedModalitySelectors") else \
                tuple((stage / region["path"], region["hardwareTier"]) for region in graph["regions"])
    else:
        inputs = tuple((storage / source.engine_path, None) for source in sources)

    tiers = []
    for (parent_engine, retained_tier), source in zip(inputs, sources, strict=True):
        if worker._cooperative_cancel.is_set():
            raise InterruptedError("Connected Mini Merge request was cancelled")
        pin(parent_engine, directory=True)
        path = parent_engine / "brain.json"
        pin(path)
        tier, _ = _parent_root(path, source, value, payer, pin)
        if retained_tier is not None and tier != retained_tier:
            raise ValueError("Connected Mini Merge changed the hardware tier of a retained parent Root")
        tiers.append(tier)
    if max(tiers, key=_TIERS.index) != value["hardwareTier"]:
        raise ValueError("Connected Mini Merge CPU policy differs from the ordered parent hardware tiers")
    return pins, restore_bytes


def _require_merge_grant(db, launch, value):
    try:
        _require_current_grant(db, launch, value)
    except ValueError as error:
        raise ValueError("Connected Mini Merge needs its exact current Main CPU resource grant") from error


@contextmanager
def admit_main_mini_connected_merge(worker, storage, request_id, lease, *, operation, declarations=None, config=None):
    """Wrap existing native assembly or verification after the exact owner lease is held."""
    storage = Path(storage)
    launch = _launch_identity(worker, storage, request_id, lease, operation)
    engine = storage / "engine"
    filesystem = engine.lstat().st_dev
    engine_identity = _path_identity(engine, filesystem, directory=True)
    storage_identity = _path_identity(storage, filesystem, directory=True)
    ledger = Path(os.environ.get("OMNI_SHARED_RESOURCE_LEDGER", ""))
    ledger_identity = _ledger_identity(ledger)
    try:
        inventory = read_owner_process_inventory(path=ledger, session=launch[2], actor=launch[0], root_pid=launch[1])
        if any(launch[4] in pids for actor, pids in inventory.owners.items() if actor != launch[0]):
            raise ValueError("Connected Mini Merge Worker belongs to another Main launch actor")
        with _open_ledger(ledger, ledger_identity, "ro") as db:
            db.execute("BEGIN")
            rows = db.execute(f"SELECT ram_epoch,descriptor_json FROM mini_connected_merge_handoffs WHERE {_WHERE} "
                "AND typeof(descriptor_json)='text' AND length(CAST(descriptor_json AS BLOB)) BETWEEN 1 AND ? LIMIT 2",
                (*launch, _HANDOFF_LIMIT)).fetchall()
            if len(rows) != 1:
                raise ValueError(_NO_HANDOFF)
            epoch, raw = rows[0]
            value, sources = _descriptor(raw, epoch, launch, storage, filesystem, operation, declarations, config)
            _require_merge_grant(db, launch, value)

        # No injected readings, spill or budget overrides. The real native
        # payer retains the same Main CPU grant and primary storage owner.
        payer = ResourcePolicy(engine, shared_resource_owner_id=launch[0], shared_storage_pool_bytes=value["storagePoolBytes"],
            hardware_tier=value["hardwareTier"], execution_device="cpu", include_accelerator_memory=False)
        pager = value["pager"]
        plan = MiniConnectedAssemblyPlan(payer, sources, pager["cpuHotBytes"], pager["residentBytes"],
            pager["scratchBytes"], pager["tileBytes"], pager["pageTokens"])
        plan.require(storage)
        pins, restore_bytes = _selected_storage(worker, storage, engine, filesystem, value, sources, payer)

        with _open_ledger(ledger, ledger_identity, "rw") as db, db:
            db.execute("BEGIN IMMEDIATE")
            _require_merge_grant(db, launch, value)
            if (_path_identity(storage, filesystem, directory=True) != storage_identity
                    or _path_identity(engine, filesystem, directory=True) != engine_identity
                    or any(_path_identity(path, filesystem, directory=directory, optional=optional) != identity
                           for path, (directory, optional, identity) in pins.items())):
                raise ValueError("Connected Mini Merge staged storage or selected Root changed before claim")
            if _launch_identity(worker, storage, request_id, lease, operation) != launch:
                raise ValueError(_NO_HANDOFF)
            if db.execute(f"DELETE FROM mini_connected_merge_handoffs WHERE {_WHERE} AND ram_epoch=? AND descriptor_json=?",
                          (*launch, epoch, raw)).rowcount != 1 or _ledger_identity(ledger) != ledger_identity:
                raise ValueError(_NO_HANDOFF)
    except sqlite3.Error as error:
        raise ValueError(_NO_HANDOFF) from error

    # A consumed row remains spent even if the live disk payer or a native
    # operation pauses; Main must issue a fresh reviewed grant for another RPC.
    if operation == "verify" and restore_bytes:
        payer.require_disk(restore_bytes, "Connected Mini Merge selected application-state verification")
    with admit_mini_connected_assembly(worker, storage, plan):
        yield plan
        if value["selectedRootSha256"] is not None:
            root = engine / "brain.json"
            if _path_identity(root, filesystem) != pins[root][2]:
                raise ValueError("Connected Mini Merge operation lost its reviewed selected Root")
