"""Format-8 Worker recovery points select native files, never ternary exports."""

from contextlib import closing, contextmanager
import hashlib
import os
from pathlib import Path
import shutil
import sqlite3
import tempfile

from .mini_application_checkpoint import _read_mini_application_selection
from .mini_creation_origin import _owned_file
from .offload import ResourcePolicy, copy_mutable_state_snapshot
from .persistence import _file_sha256, atomic_write_json, read_json, snapshot_files
from .unlearning_fence import require_snapshot_source_fence


_WORKING = "state/working-memory.sqlite3"
_CONVERSATION = "conversation.sqlite3"
_DATABASES = ("state/replay.sqlite3", _WORKING, _CONVERSATION)
_SIDECARS = ("-wal", "-shm", "-journal")


def _selection(engine, metadata):
    if metadata.get("connected_regions") is not None or metadata.get("nap_memory") is not None:
        raise ValueError("Mini recovery points require a supported solo native checkpoint")
    _owned_file(engine, "brain.json")
    _owned_file(engine, "state/" + metadata["mutable_state"]["generationManifest"])
    config, _core, generation, _occupied = _read_mini_application_selection(engine, metadata)
    if set(generation["roles"]) != {"core", "plasticity", "optimizer"}:
        raise ValueError("Mini recovery point contains another generation role")
    for role in generation["roles"].values():
        _owned_file(engine, "state/" + role["path"])
    files = metadata["files"]
    if (files.get("core") != "state/" + generation["roles"]["core"]["path"]
            or files.get("substrate") != files["core"]
            or files.get("plasticity") != "state/" + generation["roles"]["plasticity"]["path"]):
        raise ValueError("Mini recovery point does not name its actual selected role files")
    return config, generation


def _database(engine, relative):
    path = _owned_file(engine, relative)
    for suffix in _SIDECARS:
        sidecar = path.with_name(path.name + suffix)
        if sidecar.is_symlink() or (sidecar.exists() and not sidecar.is_file()):
            raise ValueError("Mini recovery point has an unsafe SQLite journal")
    return path


def _copy_database(source, target):
    # Working memory uses WAL. Copying only its base file can drop a selected
    # page/activity baseline while still producing a valid SQLite database.
    with closing(sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True)) as reader, \
         closing(sqlite3.connect(target)) as writer:
        reader.backup(writer, pages=128)
        if writer.execute("PRAGMA journal_mode=DELETE").fetchone() != ("delete",):
            raise ValueError("Mini recovery point could not seal its SQLite image")
        if writer.execute("PRAGMA quick_check").fetchone() != ("ok",):
            raise ValueError("Mini recovery point has a corrupt SQLite image")


def _check_sqlite_selection(engine, metadata):
    with closing(sqlite3.connect((engine / _CONVERSATION).resolve().as_uri() + "?mode=ro", uri=True)) as ledger:
        identity = ledger.execute("SELECT value FROM meta WHERE key='brain_id'").fetchone()
        head = ledger.execute("SELECT sequence,row_sha256 FROM entries ORDER BY sequence DESC LIMIT 1").fetchone()
    conversation = metadata["conversation"]
    if (identity != (metadata["brain_id"],) or (head or (0, "0" * 64)) !=
            (conversation["headSequence"], conversation["headSha256"])):
        raise ValueError("Mini recovery point conversation differs from its selected head")

    head, count, digest = 0, 0, hashlib.sha256()
    with closing(sqlite3.connect((engine / _WORKING).resolve().as_uri() + "?mode=ro", uri=True)) as pages:
        for head, page, sha in pages.execute("SELECT sequence,page_id,sha256 FROM working_pages ORDER BY sequence"):
            count += 1
            digest.update(f"{head}\0{page}\0{sha}\n".encode("ascii"))
    working = metadata["paged_working_memory"]
    if (count, head, digest.hexdigest()) != (working["count"], working["highWaterId"], working["contentSha256"]):
        raise ValueError("Mini recovery point cold pages differ from their selected checkpoint")


def copy_mini_snapshot_state(source, destination, metadata, *, policy=None):
    """Copy the selected native MSS closure and its two supporting SQL owners."""
    _config, generation = _selection(source, metadata)
    databases = {name: _database(source, name) for name in _DATABASES}
    if policy is not None:
        disk_bytes = sum(role["bytes"] for role in generation["roles"].values())
        for path in databases.values():
            disk_bytes += path.stat().st_size
            wal = path.with_name(path.name + "-wal")
            if wal.is_file():
                disk_bytes += wal.stat().st_size
        policy.require_disk(disk_bytes * 2 + 65536, "selected Mini native snapshot closure")
    require_snapshot_source_fence(metadata["brain_id"], metadata, source)
    copy_mutable_state_snapshot(source, destination, metadata=metadata)
    # A sealed replay image must stay read-only even when opened without a WAL.
    with closing(sqlite3.connect(destination / _DATABASES[0])) as replay:
        if replay.execute("PRAGMA journal_mode=DELETE").fetchone() != ("delete",):
            raise ValueError("Mini recovery point could not seal its replay database")
    for name in (_WORKING, _CONVERSATION):
        _copy_database(databases[name], destination / name)
    _check_sqlite_selection(destination, metadata)


def _snapshot_facts(directory, metadata):
    databases = {}
    for name in _DATABASES:
        path = _database(directory, name)
        if any(path.with_name(path.name + suffix).exists() for suffix in _SIDECARS):
            raise ValueError("Mini recovery point is not a sealed SQLite image")
        databases[name] = _file_sha256(path)
    return {"checkpoint": metadata["mini_application_checkpoint"], "sqliteSha256": databases}


def publish_mini_snapshot(brain, destination, *, snapshot_id, label, created_at):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.parent.is_symlink():
        raise ValueError("Mini recovery point parent cannot be linked")
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".mini-snapshot-") as temporary:
        selected = Path(temporary) / "selected"
        snapshot_files(brain.engine_path, selected, resource_policy=brain.resource_policy)
        metadata = read_json(selected / "brain.json")
        result = {"id": snapshot_id, "brainId": brain.brain_id, "label": label, "createdAt": created_at,
            "path": str(destination), "checksum": _file_sha256(selected / "brain.json"),
            "miniState": _snapshot_facts(selected, metadata), "metrics": brain.metrics()}
        atomic_write_json(selected / "snapshot.json", result)
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(destination)
        os.rename(selected, destination)
    return result


class MiniSnapshotRetirementPending(RuntimeError):
    """An unacknowledged rollback retains the exact original checkpoint files."""


def _install_catalog(engine, selected, metadata, policy):
    from .whole_brain_catalog import InspectionScratch, iter_catalog_files, iter_catalog_lineage_files

    # Reinstall only staged, authenticated immutable files. Never exchange the
    # catalog directory: both the previous Root and retained history may own
    # existing entries, including when the final Root rename is refused.
    with InspectionScratch(policy.reserve_ram) as scratch:
        files = []
        admit = lambda size, label: scratch.admit(size + len(files) * 1024, label)
        for iterator in (iter_catalog_files, iter_catalog_lineage_files):
            for row in iterator(selected, metadata, admit=admit):
                admit(1024, "Mini restore's selected catalog file descriptors")
                files.append(row)
        # Finish all read witnesses before linking: a link changes the
        # staged index's ctime even though its entire contents are unchanged.
        for relative, size, checksum in files:
            source = _owned_file(selected, relative)
            parent = engine
            for part in Path(relative).parts[:-1]:
                parent = parent / part
                if parent.is_symlink() or parent.exists() and not parent.is_dir():
                    raise ValueError("Mini catalog restore cannot replace an unsafe directory")
                parent.mkdir(exist_ok=True)
            try:
                # Staging was copied independently into the live engine
                # filesystem; the link vanishes with staging retirement.
                os.link(source, engine / relative)
            except FileExistsError:
                pass
            target = _owned_file(engine, relative)
            if target.stat().st_size != size or _file_sha256(target) != checksum:
                raise ValueError("Mini catalog restore conflicts with an existing immutable file")


def _install(engine, selected, previous, checksum, policy):
    from .app_observation_audit import copy_app_observation_audit_snapshot

    metadata = read_json(selected / "brain.json")
    copy_app_observation_audit_snapshot(selected, engine, metadata)
    _install_catalog(engine, selected, metadata, policy)
    entries = ("state", _CONVERSATION, *(_CONVERSATION + suffix for suffix in _SIDECARS))
    for name in entries:
        live = engine / name
        if live.is_symlink() or live.exists() and not (live.is_dir() if name == "state" else live.is_file()):
            raise ValueError("Mini restore destination contains an unsafe checkpoint owner")
    previous.mkdir()
    candidate_root = selected / "brain.json"
    try:
        for name in entries:
            live, candidate = engine / name, selected / name
            if live.exists():
                os.replace(live, previous / name)
            if candidate.exists():
                os.replace(candidate, live)
        os.replace(candidate_root, engine / "brain.json")
    except BaseException as operation:
        try:
            if not candidate_root.exists():
                # The actual Root rename may have reached disk before an
                # exception. Never restore older SQL under a selected Root.
                if _file_sha256(_owned_file(engine, "brain.json")) == checksum:
                    return
                raise ValueError("Mini restore Root replacement cannot be proved")
            for name in reversed(entries):
                live, saved = engine / name, previous / name
                if name in ("state", _CONVERSATION) and not (selected / name).exists():
                    os.replace(live, selected / name)
                if saved.exists():
                    os.replace(saved, live)
        except BaseException as rollback:
            raise MiniSnapshotRetirementPending(f"Mini restore retained its unacknowledged checkpoint at {previous.parent}") from rollback
        raise operation


@contextmanager
def stage_mini_snapshot_restore(lease, snapshot, brain_id, *, policy=None):
    """Verify/copy the selected recovery point before retiring the warm host."""
    lease.assert_exclusive()
    engine = lease.storage_path / "engine"
    if engine.is_symlink() or snapshot.parent != engine / "snapshots" or snapshot.parent.is_symlink():
        raise ValueError("Mini recovery point is outside the selected engine snapshot directory")
    root = _owned_file(snapshot, "brain.json")
    metadata, receipt = read_json(root), read_json(_owned_file(snapshot, "snapshot.json"))
    if metadata.get("brain_id") != brain_id or receipt.get("brainId") != brain_id or receipt.get("id") != snapshot.name:
        raise ValueError("Mini recovery point belongs to another brain or snapshot identity")
    if (engine / "brain.json").exists() or (engine / "brain.json").is_symlink():
        live = read_json(_owned_file(engine, "brain.json"))
        if (live.get("brain_id") != brain_id
                or any(live["config"].get(key) != metadata["config"].get(key) for key in ("native_architecture", "seed"))):
            raise ValueError("Mini recovery point has another born application identity")
    checksum = receipt.get("checksum")
    if _file_sha256(root) != checksum or _snapshot_facts(snapshot, metadata) != receipt.get("miniState"):
        raise ValueError("Mini recovery point files differ from their captured checksum")
    staging = Path(tempfile.mkdtemp(dir=engine, prefix=".mini-snapshot-restore-"))
    retain = False
    try:
        selected = staging / "selected"
        policy = policy or ResourcePolicy(engine)
        snapshot_files(snapshot, selected, resource_policy=policy)
        if (_file_sha256(selected / "brain.json") != checksum or _file_sha256(root) != checksum
                or _snapshot_facts(snapshot, metadata) != receipt["miniState"]):
            raise ValueError("Mini recovery point changed while preparing restore")

        def install():
            lease.assert_exclusive()
            _install(engine, selected, staging / "previous", checksum, policy)

        yield install
    except MiniSnapshotRetirementPending:
        retain = True
        raise
    finally:
        if not retain:
            shutil.rmtree(staging)
