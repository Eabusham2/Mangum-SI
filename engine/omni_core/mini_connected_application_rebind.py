"""Stage one exact fresh-owner application cohort without publishing a Root."""
from __future__ import annotations

from collections.abc import Callable
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
import stat
import uuid

from .joint_generation import _fsync_directory
from .mini_connected_application import _storage, _validate_root
from .mini_connected_application_state import _ROOT, _SIDECARS, _assert_database_role, validate_application_state
from .mini_connected_layout import is_mini_connected_digest, is_mini_connected_id
from .mini_connected_sources import _check, _record, _unique_json
from .mini_connected_working_clock import DDL as _WORKING_CHECKPOINT_DDL, TABLE as _WORKING_CHECKPOINT_TABLE, read_mini_connected_working_clock
from .mini_creation_origin import _owned_file
from .offload import ResourcePolicy
from .ultra_whole_brain_catalog import _owned_fd
from .unlearning_fence import read_source_fence


_WINDOW = 65536
_OWNER_FIELDS = {"brainid", "graphid", "ownerid", "ownerbrainid", "rootbrainid", "targetbrainid", "sourcebrainid"}


def _sql(value):
    return None if value is None else "".join(value.lower().split())


def _schema(*entries):
    return {name: (kind, table, _sql(wire)) for kind, name, table, wire in entries}


_SEQUENCE = ("table", "sqlite_sequence", "sqlite_sequence", "CREATE TABLE sqlite_sequence(name,seq)")
_REPLAY = _schema(_SEQUENCE,
    ("table", "replay", "replay", """CREATE TABLE replay (sequence INTEGER PRIMARY KEY AUTOINCREMENT,
        created_at REAL NOT NULL, sha256 TEXT NOT NULL, dtype TEXT NOT NULL, shape_json TEXT NOT NULL, payload BLOB NOT NULL)"""),
    ("index", "replay_sha", "replay", "CREATE INDEX replay_sha ON replay(sha256)"))
_WORKING = _schema(_SEQUENCE,
    ("table", "working_pages", "working_pages", """CREATE TABLE working_pages (
        sequence INTEGER PRIMARY KEY AUTOINCREMENT, page_id TEXT NOT NULL UNIQUE, assembly_id TEXT NOT NULL,
        metadata_json TEXT NOT NULL, sha256 TEXT NOT NULL, dtype TEXT NOT NULL, shape_json TEXT NOT NULL,
        payload BLOB NOT NULL, updated_at REAL NOT NULL)"""),
    ("index", "sqlite_autoindex_working_pages_1", "working_pages", None),
    ("index", "working_pages_assembly", "working_pages", "CREATE INDEX working_pages_assembly ON working_pages(assembly_id)"),
    ("index", "working_pages_updated", "working_pages", "CREATE INDEX working_pages_updated ON working_pages(updated_at)"))
_CLOCK = _schema(("table", "working_activity_clock", "working_activity_clock", "CREATE TABLE working_activity_clock("
    "singleton INTEGER PRIMARY KEY CHECK(singleton=1),format TEXT NOT NULL,version INTEGER NOT NULL,activity_at REAL NOT NULL,wall_at REAL)"))
_SELECTED_CLOCK = _schema(("table", _WORKING_CHECKPOINT_TABLE, _WORKING_CHECKPOINT_TABLE, _WORKING_CHECKPOINT_DDL))


@dataclass(frozen=True)
class MiniConnectedApplicationRebind:
    source_brain_id: str
    target_brain_id: str
    source_root_sha256: str
    application_state: dict


@dataclass(frozen=True)
class _Image:
    path: Path
    fd: int
    bytes: int
    sha256: str


def _directory(path):
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or path.resolve(strict=True) != path:
        raise ValueError("Connected Mini application rebind needs an unlinked owned directory")
    return info.st_dev, info.st_ino


def _no_sidecars(path):
    if any(os.path.lexists(str(path) + suffix) for suffix in _SIDECARS):
        raise ValueError("Connected Mini application rebind needs a standalone sealed SQLite image")


@contextmanager
def _held_image(directory, receipt):
    path = _owned_file(directory, receipt["path"])
    _no_sidecars(path)
    with _owned_fd(directory, receipt["path"], receipt["bytes"]) as fd:
        yield _Image(path, fd, receipt["bytes"], receipt["sha256"])
        _no_sidecars(path)


def _stream(image, payer, cancelled, output=None):
    with payer.reserve_ram(2 * _WINDOW, "Connected Mini application rebind SQLite transfer window"):
        os.lseek(image.fd, 0, os.SEEK_SET)
        prefix = os.read(image.fd, 100)
        if len(prefix) != 100 or prefix[:16] != b"SQLite format 3\0" or prefix[18:20] != b"\x01\x01":
            raise ValueError("Connected Mini application rebind needs a standalone rollback-mode SQLite image")
        digest, copied = sha256(prefix), len(prefix)
        if output is not None:
            output.write(prefix)
        while copied < image.bytes:
            _check(cancelled)
            chunk = os.read(image.fd, min(_WINDOW, image.bytes - copied))
            if not chunk:
                raise ValueError("Connected Mini application rebind selected SQLite extent changed")
            copied += len(chunk)
            digest.update(chunk)
            if output is not None:
                output.write(chunk)
        if os.read(image.fd, 1) or digest.hexdigest() != image.sha256:
            raise ValueError("Connected Mini application rebind SQLite checksum or extent differs")


def _require_neutral_working(db, source_id, extent, payer, cancelled):
    read_mini_connected_working_clock(db)
    rows = db.execute("SELECT sequence,length(CAST(assembly_id AS BLOB)),length(CAST(metadata_json AS BLOB)) FROM working_pages ORDER BY sequence")
    try:
        for sequence, key_bytes, metadata_bytes in rows:
            _check(cancelled)
            if (type(sequence) is not int or sequence < 1 or any(type(n) is not int or not 0 <= n <= extent
                    for n in (key_bytes, metadata_bytes)) or metadata_bytes == 0 or key_bytes + metadata_bytes > extent):
                raise ValueError("Connected Mini working page metadata exceeds its sealed image extent")
            with payer.reserve_ram(16 * (key_bytes + metadata_bytes) + _WINDOW, "Connected Mini working-page owner identity census"):
                assembly, raw = db.execute("SELECT assembly_id,metadata_json FROM working_pages WHERE sequence=?", (sequence,)).fetchone()
                if type(assembly) is not str or type(raw) is not str or len(assembly.encode()) != key_bytes or len(raw.encode()) != metadata_bytes:
                    raise ValueError("Connected Mini working page metadata changed during inspection")
                metadata = json.loads(raw, object_pairs_hook=_unique_json)
                if type(metadata) is not dict or metadata.get("assemblyId", "") != assembly:
                    raise ValueError("Connected Mini working page lost its exact assembly metadata")
                if assembly == source_id or assembly.startswith((source_id + "/", source_id + ":")):
                    raise ValueError("Connected Mini working_pages.assembly_id is owner-qualified and needs explicit re-sealing")
                entries = [metadata]
                while entries:
                    value = entries.pop()
                    if type(value) is dict:
                        for key, child in value.items():
                            field = key.lower().replace("_", "").replace("-", "")
                            if field in _OWNER_FIELDS or (field in {"owner", "sourceid"} and child == source_id):
                                raise ValueError("Connected Mini working_pages.metadata_json is owner-qualified and needs explicit re-sealing")
                            if type(child) in (dict, list):
                                entries.append(child)
                    elif type(value) is list:
                        entries.extend(child for child in value if type(child) in (dict, list))
    finally:
        rows.close()


def _role(image, role, owner, payer, cancelled):
    from .mini_connected_lifecycle_store import DDL as _LIFECYCLE_DDL, TABLE as _LIFECYCLE_TABLE
    from .mini_connected_merge_afterimages import _DDL as _AFTERIMAGE_DDL, _TABLE as _AFTERIMAGE_TABLE
    from .mini_connected_resident_working import _ARCHIVE_DDL, _ARCHIVE_TABLE, _DDL as _RESIDENT_DDL, _TABLE as _RESIDENT_TABLE

    _no_sidecars(image.path)
    with payer.reserve_ram(2 * 1024 * 1024, "Connected Mini application rebind SQLite role verification"), \
            closing(sqlite3.connect(image.path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        db.executescript("PRAGMA query_only=ON; PRAGMA trusted_schema=OFF; PRAGMA cache_size=-256; PRAGMA mmap_size=0;")
        _assert_database_role(db, role, owner)
        if db.execute("PRAGMA quick_check(1)").fetchone() != ("ok",):
            raise ValueError("Connected Mini application rebind SQLite integrity differs")
        if role != "conversation":
            # Read bounded object declarations before allowing opaque byte copies.
            # Fetch one object beyond the largest known working-role schema
            # so an extra table cannot hide behind the bounded census.
            records = db.execute("SELECT type,name,tbl_name,sql FROM sqlite_schema LIMIT 13").fetchall()
            actual = _schema(*records)
            expected = _REPLAY if role == "replay" else {**_WORKING,
                **(_CLOCK if "working_activity_clock" in actual else {}),
                **(_SELECTED_CLOCK if _WORKING_CHECKPOINT_TABLE in actual else {}),
                **(_schema(("table", _AFTERIMAGE_TABLE, _AFTERIMAGE_TABLE, _AFTERIMAGE_DDL),
                    ("index", f"sqlite_autoindex_{_AFTERIMAGE_TABLE}_1", _AFTERIMAGE_TABLE, None))
                    if _AFTERIMAGE_TABLE in actual else {}),
                **(_schema(("table", _RESIDENT_TABLE, _RESIDENT_TABLE, _RESIDENT_DDL)) if _RESIDENT_TABLE in actual else {}),
                **(_schema(("table", _ARCHIVE_TABLE, _ARCHIVE_TABLE, _ARCHIVE_DDL)) if _ARCHIVE_TABLE in actual else {}),
                **(_schema(("table", _LIFECYCLE_TABLE, _LIFECYCLE_TABLE, _LIFECYCLE_DDL)) if _LIFECYCLE_TABLE in actual else {})}
            if (len(records) != len(expected) or actual != expected or db.execute("PRAGMA user_version").fetchone() != (0,)
                    or db.execute("PRAGMA application_id").fetchone() != (0,) or db.execute(
                    "SELECT 1 FROM sqlite_sequence WHERE name IS NOT ? LIMIT 1", ("replay" if role == "replay" else "working_pages",)).fetchone()):
                raise ValueError(f"Connected Mini {role} SQLite schema is not a known owner-neutral role; explicit re-sealing is required")
            if role == "working":
                _require_neutral_working(db, owner, image.bytes, payer, cancelled)
                if _AFTERIMAGE_TABLE in actual and db.execute(
                        f"SELECT 1 FROM {_AFTERIMAGE_TABLE} WHERE source_brain_id=? LIMIT 1", (owner,)).fetchone():
                    raise ValueError("Connected Mini saved afterimage receipt cannot belong to the joint working owner")
                if _ARCHIVE_TABLE in actual and db.execute(
                        f"SELECT 1 FROM {_ARCHIVE_TABLE} WHERE source_graph_id=? LIMIT 1", (owner,)).fetchone():
                    raise ValueError("Connected Mini dormant resident payload cannot belong to the joint working owner")
                if _LIFECYCLE_TABLE in actual and db.execute(
                        f"SELECT 1 FROM {_LIFECYCLE_TABLE} WHERE source_id=? LIMIT 1", (owner,)).fetchone():
                    raise ValueError("Connected Mini regional lifecycle cannot belong to the joint working owner")
    _no_sidecars(image.path)


def stage_mini_connected_application_rebind(
    source_storage: Path, target_storage: Path, rekeyed_conversation: Path, *, expected_root_sha256: str,
    expected_conversation_sha256: str, policy: ResourcePolicy, cancelled: Callable[[], bool] | None = None,
) -> MiniConnectedApplicationRebind:
    """Bind one old selected cohort and a verified new-owner conversation image.

    Allocation and copying occur only in an unpublished target. The caller
    remains responsible for deriving the new conversation from the old rows.
    """
    if (type(policy) is not ResourcePolicy or not is_mini_connected_digest(expected_root_sha256)
            or not is_mini_connected_digest(expected_conversation_sha256) or cancelled is not None and not callable(cancelled)):
        raise ValueError("Connected Mini application rebind needs its exact source Root and rebound conversation receipts")
    _check(cancelled)
    source, target = _storage(source_storage), _storage(target_storage)
    old_owner, new_owner = source.parent.name, target.parent.name
    if (old_owner == new_owner or not is_mini_connected_id(new_owner) or source.is_relative_to(target.parent)
            or target.is_relative_to(source.parent)):
        raise ValueError("Connected Mini application rebind needs distinct original and unpublished owners")
    rebound = Path(rekeyed_conversation).absolute()
    if rebound.resolve(strict=True) != rebound:
        raise ValueError("Connected Mini application rebind needs an unlinked rebound conversation image")
    rebound_info = rebound.lstat()
    if not stat.S_ISREG(rebound_info.st_mode) or rebound_info.st_size < 100:
        raise ValueError("Connected Mini application rebind needs an owned rebound conversation image")
    expected_rebound = {"path": rebound.name, "bytes": rebound_info.st_size, "sha256": expected_conversation_sha256}
    destination_parent = target / _ROOT
    watched = {path: _directory(path) for path in (target.parent, target)}
    parent_created, cohort, cohort_owner, created = False, None, None, []

    def require_target():
        _check(cancelled)
        if (any(_directory(path) != stamp for path, stamp in watched.items()) or
                any(os.path.lexists(target / name) for name in ("brain.json", "mini-connected-origin.json"))):
            raise ValueError("Connected Mini application rebind lost its unpublished target")

    def require_no_source_exclusions():
        if any(read_source_fence(owner, policy=policy) is not None for owner in (old_owner, new_owner)):
            raise ValueError("Connected Mini application rebind cannot transport an installation-private source exclusion")

    try:
        require_target()
        with _record(source, "brain.json", policy) as (root, source_root), ExitStack() as holds:
            if source_root != expected_root_sha256:
                raise ValueError("Connected Mini application rebind selected source Root is stale")
            _validate_root(root, old_owner)
            require_no_source_exclusions()
            if "applicationState" not in root:
                raise ValueError("Connected Mini application rebind needs its original Root-selected SQLite cohort")
            old = validate_application_state(root["applicationState"])
            images = {role: holds.enter_context(_held_image(source, receipt)) for role, receipt in old.items()}
            for role, image in images.items():
                _stream(image, policy, cancelled)
                _role(image, role, old_owner, policy, cancelled)
            new_book = holds.enter_context(_held_image(rebound.parent, expected_rebound))
            _stream(new_book, policy, cancelled)
            _role(new_book, "conversation", new_owner, policy, cancelled)
            images["conversation"] = new_book
            policy.require_disk(sum(image.bytes for image in images.values()) + _WINDOW, "Connected Mini rebound application cohort")
            require_target()
            if not os.path.lexists(destination_parent):
                destination_parent.mkdir(mode=0o700)
                parent_created = True
            watched[destination_parent] = _directory(destination_parent)
            cohort = destination_parent / uuid.uuid4().hex
            cohort.mkdir(mode=0o700)
            cohort_owner = _directory(cohort)
            watched[cohort] = cohort_owner
            receipts = {}
            for role, image in images.items():
                require_target()
                path = cohort / f"{role}.sqlite3"
                descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
                with os.fdopen(descriptor, "wb") as output:
                    info = os.fstat(output.fileno())
                    created.append((path, (info.st_dev, info.st_ino)))
                    _stream(image, policy, cancelled, output)
                    output.flush()
                    os.fsync(output.fileno())
                receipt = {"path": path.relative_to(target).as_posix(), "bytes": image.bytes, "sha256": image.sha256}
                copied = holds.enter_context(_held_image(target, receipt))
                _stream(copied, policy, cancelled)
                _role(copied, role, new_owner if role == "conversation" else old_owner, policy, cancelled)
                receipts[role] = receipt
            require_target()
            for directory in (cohort, destination_parent, target):
                _fsync_directory(directory)
            result = MiniConnectedApplicationRebind(old_owner, new_owner, source_root, validate_application_state(receipts))
        require_target()
        require_no_source_exclusions()
        return result
    except BaseException:
        if cohort_owner is not None:
            try:
                if _directory(cohort) == cohort_owner:
                    for path, stamp in reversed(created):
                        info = path.lstat()
                        if (info.st_dev, info.st_ino) == stamp:
                            path.unlink()
                    cohort.rmdir()
            except (ValueError, OSError):
                pass  # Lost custody is not permission to remove a foreign file.
        try:
            if parent_created and _directory(destination_parent) == watched.get(destination_parent):
                destination_parent.rmdir()
        except (ValueError, OSError):
            pass
        raise
