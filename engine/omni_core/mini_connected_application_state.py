"""Root-selected SQLite state for the connected Mini controller."""
from contextlib import closing, contextmanager, nullcontext
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
import os
from pathlib import Path
import re
import sqlite3
import stat
import uuid

from .conversation_ledger import NeuralConversationLedger
from .joint_generation import _fsync_directory
from .mini_connected_controller_state import capture_mini_connected_controller_state, write_mini_connected_controller_state
from .mini_connected_layout import is_mini_connected_digest
from .mini_connected_sources import _check, _record
from .mini_creation_origin import _owned_file
from .offload import DurableReplayBuffer, PagedWorkingMemory, ResourcePolicy
from .persistence import EventLog
from .ultra_whole_brain_catalog import _owned_fd


_ROOT = "mini-connected-state"
_ROLES = {"conversation": "entries", "replay": "replay", "working": "working_pages"}
_SIDECARS = ("-wal", "-shm", "-journal")
_PATH = re.compile(r"mini-connected-state/([a-f0-9]{32})/(conversation|replay|working)\.sqlite3")
_WINDOW = 65536
_EVENT_LOG_SCHEMA_VERSION = 1
_EVENT_LOG_SCHEMA = {
    "events": ("table", "events", "create table events ( sequence integer primary key autoincrement, "
        "event_id text not null unique, created_at real not null, kind text not null, brain_id text not null, "
        "job_id text, payload_json text not null, payload_sha256 text not null )"),
    "events_no_delete": ("trigger", "events", "create trigger events_no_delete before delete on events "
        "begin select raise(abort, 'events are append-only'); end"),
    "events_no_update": ("trigger", "events", "create trigger events_no_update before update on events "
        "begin select raise(abort, 'events are append-only'); end"),
    "sqlite_autoindex_events_1": ("index", "events", None),
}


def validate_application_state(value):
    if type(value) is not dict or set(value) != set(_ROLES):
        raise ValueError("Connected Mini needs its three selected application SQLite roles")
    cohort = None
    for role, record in value.items():
        match = _PATH.fullmatch(record["path"]) if (type(record) is dict
            and set(record) == {"path", "bytes", "sha256"} and type(record["path"]) is str) else None
        if (not match or match[2] != role or cohort not in (None, match[1])
                or type(record["bytes"]) is not int or record["bytes"] < 100
                or not is_mini_connected_digest(record["sha256"])):
            raise ValueError("Connected Mini selected application SQLite receipt is invalid")
        cohort = match[1]
    return value


def _process_image(engine, role, record, payer, cancelled, *, target=None):
    relative = record["path"]
    path = _owned_file(engine, relative)
    if any(os.path.lexists(str(path) + suffix) for suffix in _SIDECARS):
        raise ValueError("Connected Mini selected application SQLite is not sealed")
    if target is not None:
        payer.require_disk(record["bytes"], "Connected Mini writable controller state")
    digest = sha256()
    with payer.reserve_ram(2 * _WINDOW, "Connected Mini selected application SQLite"), \
            _owned_fd(engine, relative, record["bytes"]) as fd, \
            os.fdopen(os.dup(fd), "rb") as source, \
            (target.open("xb") if target is not None else nullcontext()) as output:
        header = source.read(16)
        if header != b"SQLite format 3\x00":
            raise ValueError("Connected Mini selected application SQLite header is invalid")
        digest.update(header)
        if output is not None:
            output.write(header)
        for chunk in iter(lambda: source.read(_WINDOW), b""):
            _check(cancelled)
            digest.update(chunk)
            if output is not None:
                output.write(chunk)
        if digest.hexdigest() != record["sha256"]:
            raise ValueError(f"Connected Mini selected application SQLite checksum differs: {role}")


def verify_application_state(engine, value, payer, cancelled):
    for role, record in validate_application_state(value).items():
        _process_image(engine, role, record, payer, cancelled)


def verify_mini_connected_source_exclusions(engine, selected_root, selected, *, policy=None):
    """Use only the Root-selected sealed conversation, never writable scratch."""
    from types import SimpleNamespace
    from .offload import ResourcePolicy
    from .unlearning_ledger import assert_native_selections_applied

    if not any(item["store"].startswith("native-") for item in selected):
        return
    owner = selected_root["brain_id"]
    record = validate_application_state(selected_root["applicationState"])["conversation"]
    path = _owned_file(engine, record["path"])
    payer = policy if policy is not None else ResourcePolicy(engine, include_accelerator_memory=False)
    with _owned_fd(engine, record["path"], record["bytes"]), payer.reserve_ram(262144, "Connected Mini source exclusion replay fence"):
        _process_image(engine, "conversation", record, payer, None)
        try:
            with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as database:
                database.execute("PRAGMA query_only=ON")
                database.execute("PRAGMA trusted_schema=OFF")
                database.execute("PRAGMA cache_size=-128")
                _assert_database_role(database, "conversation", owner)
                assert_native_selections_applied(SimpleNamespace(connection=database), selected)
        except sqlite3.Error as error:
            raise RuntimeError("Connected Mini selected conversation predates its private source proof") from error


def _assert_event_log_schema(db, *, allow_uninitialized=False):
    rows = db.execute("SELECT type,name,tbl_name,sql FROM sqlite_schema "
        "WHERE lower(tbl_name)='events' OR lower(name) IN ('events','events_no_delete','events_no_update')")
    actual = {name: (kind, table, None if sql is None else " ".join(sql.split()).lower())
        for kind, name, table, sql in rows}
    version, = db.execute("PRAGMA user_version").fetchone()
    if allow_uninitialized and version == 0 and not actual:
        return False  # A pre-event image migrates only in the mutable copy.
    if version != _EVENT_LOG_SCHEMA_VERSION or actual != _EVENT_LOG_SCHEMA:
        raise ValueError("Connected Mini selected conversation event log schema differs")
    return True


def _assert_database_role(db, role, brain_id, *, require_event_log=False):
    table = db.execute("SELECT type FROM sqlite_schema WHERE name=?", (_ROLES[role],)).fetchone()
    if table != ("table",):
        raise ValueError("Connected Mini selected application SQLite role differs")
    if role == "conversation":
        metadata = dict(db.execute("SELECT key,value FROM meta WHERE key IN ('brain_id','format')"))
        if metadata != {"brain_id": brain_id, "format": NeuralConversationLedger.FORMAT}:
            raise ValueError("Connected Mini selected conversation belongs to another owner")
        _assert_event_log_schema(db, allow_uninitialized=not require_event_log)


@dataclass(frozen=True)
class _ApplicationStores:
    engine: Path
    directory: Path
    directory_id: tuple[int, int]
    policy: ResourcePolicy
    conversation_ledger: NeuralConversationLedger
    events: EventLog
    replay: DurableReplayBuffer
    paged_working_memory: PagedWorkingMemory
    selected_controller_state: object = None
    genesis: bool = False


def _require_directory(directory, identity):
    info = directory.lstat()
    if not stat.S_ISDIR(info.st_mode) or (info.st_dev, info.st_ino) != identity:
        raise ValueError("Connected Mini controller scratch changed ownership")


def _retire_directory(directory, identity):
    _require_directory(directory, identity)
    for role in _ROLES:
        for suffix in ("", *_SIDECARS):
            (directory / f"{role}.sqlite3{suffix}").unlink(missing_ok=True)
    directory.rmdir()


def _application_directory(storage, directory, payer):
    engine = Path(storage).resolve(strict=True) / "engine"
    directory = Path(directory).absolute()
    if (type(payer) is not ResourcePolicy or engine != engine.resolve(strict=True)
            or directory.parent != directory.parent.resolve(strict=True)
            or not directory.is_relative_to(engine) or directory == engine):
        raise ValueError("Connected Mini application needs its owned private working directory")
    return engine, directory


@contextmanager
def open_mini_connected_application_stores(storage, selected_root, directory, payer, *, cancelled=None):
    """Open actual mutable controller databases from the selected generation."""
    engine, directory = _application_directory(storage, directory, payer)
    with _record(engine, "brain.json", payer) as (current, _):
        if (current != selected_root or current.get("format") != "omni-mini-connected-engine"
                or current.get("brain_id") != engine.parent.name):
            raise ValueError("Connected Mini application requires the current selected Root")
    selected = validate_application_state(selected_root["applicationState"]) if "applicationState" in selected_root else None
    with _open_application_stores(engine, directory, payer, selected,
                                  cancelled=cancelled) as stores:
        yield stores


def _require_genesis_root(engine):
    if os.path.lexists(engine / "brain.json"):
        raise ValueError("Connected Mini genesis stores require an unpublished Root")


@contextmanager
def _open_mini_connected_genesis_stores(storage, directory, payer, *, cancelled=None):
    """Privately initialize real empty stores for an admitted first Root."""
    engine, directory = _application_directory(storage, directory, payer)
    if directory.parent.parent != engine or not directory.parent.name.startswith(".mini-assembly-"):
        raise ValueError("Connected Mini genesis needs the original private assembly scratch")
    _require_genesis_root(engine)
    _check(cancelled)
    payer.require_disk(512 * 1024, "Connected Mini genesis SQLite schema and initial journals")
    with _open_application_stores(engine, directory, payer, None, genesis=True, cancelled=cancelled) as stores:
        _require_genesis_root(engine)
        yield stores


@contextmanager
def _open_application_stores(engine, directory, payer, selected, *, genesis=False, cancelled=None):
    directory.mkdir(mode=0o700)
    info = directory.lstat()
    identity = (info.st_dev, info.st_ino)
    ledger = events = selected_controller_state = None
    try:
        if selected is not None:
            for role, receipt in selected.items():
                path = directory / f"{role}.sqlite3"
                _process_image(engine, role, receipt, payer, cancelled, target=path)
                with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
                    _assert_database_role(db, role, engine.parent.name)
                    if role == "conversation":
                        selected_controller_state = capture_mini_connected_controller_state(db, engine.parent.name,
                            payer, receipt["bytes"])
        _check(cancelled)
        with payer.reserve_ram(2 * 1024 * 1024, "Connected Mini owned SQLite startup"):
            ledger = NeuralConversationLedger(directory / "conversation.sqlite3", engine.parent.name)
            initialized = _assert_event_log_schema(ledger.connection, allow_uninitialized=True)
            if not initialized:
                payer.require_disk(_WINDOW, "Connected Mini conversation event log schema")
            # The ledger commits schema setup before the second connection
            # switches the same mutable image to WAL. The snapshot includes
            # both writers and is sealed back to DELETE by the existing path.
            events = EventLog(ledger.path, engine.parent.name)
            if not initialized:
                events.connection.execute("PRAGMA user_version=" + str(_EVENT_LOG_SCHEMA_VERSION))
            _assert_event_log_schema(events.connection)
            replay = DurableReplayBuffer(directory / "replay.sqlite3", payer)
            working = PagedWorkingMemory(directory / "working.sqlite3", payer)
        yield _ApplicationStores(engine, directory, identity, payer, ledger, events, replay, working,
            selected_controller_state=selected_controller_state, genesis=genesis)
    finally:
        try:
            if events is not None:
                events.close()
        finally:
            if ledger is not None:
                ledger.close()
        _retire_directory(directory, identity)


def save_application_state(engine, stores, payer, cancelled):
    if (type(stores) is not _ApplicationStores or stores.engine != engine or stores.policy is not payer
            or stores.conversation_ledger.brain_id != engine.parent.name
            or type(stores.events) is not EventLog or stores.events.brain_id != engine.parent.name
            or stores.events.path != stores.conversation_ledger.path
            or stores.replay.policy is not payer or stores.paged_working_memory.policy is not payer):
        raise ValueError("Connected Mini cannot checkpoint another controller's application state")
    _require_directory(stores.directory, stores.directory_id)
    if stores.genesis:
        _require_genesis_root(engine)
    parent = engine / _ROOT
    if parent.is_symlink():
        raise ValueError("Connected Mini cannot use a linked application state directory")
    parent.mkdir(exist_ok=True)
    cohort = parent / uuid.uuid4().hex
    cohort.mkdir(mode=0o700)
    info = cohort.lstat()
    try:
        selected = _snapshot_databases(engine, cohort, stores, payer, cancelled)
        for path in (cohort, parent, engine):
            _fsync_directory(path)
        return validate_application_state(selected)
    except BaseException:
        _retire_directory(cohort, (info.st_dev, info.st_ino))
        raise


def _snapshot_databases(engine, cohort, stores, payer, cancelled):
    from .mini_connected_working_clock import write_mini_connected_working_clock

    sources = {"conversation": stores.conversation_ledger.path, "replay": stores.replay.path,
               "working": stores.paged_working_memory.path}
    selected = {}
    for role, source in sources.items():
        _check(cancelled)
        elapsed = None
        if role == "working" and stores.paged_working_memory.activity_clock_bound:
            stores.paged_working_memory.persist_activity_baseline()
            elapsed = stores.paged_working_memory._ranking_now()
        if (source != stores.directory / f"{role}.sqlite3"
                or _owned_file(engine, source.relative_to(engine).as_posix()) != source):
            raise ValueError("Connected Mini lost its writable application store")
        for suffix in _SIDECARS:
            sidecar = source.with_name(source.name + suffix)
            if os.path.lexists(sidecar):
                _owned_file(engine, sidecar.relative_to(engine).as_posix())
        destination = cohort / source.name
        with payer.reserve_ram(2 * 1024 * 1024, "Connected Mini application SQLite backup"), \
                closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as reader:
            reader.execute("PRAGMA cache_size=-256")
            size = reader.execute("PRAGMA page_count").fetchone()[0] * reader.execute("PRAGMA page_size").fetchone()[0]
            payer.require_disk(2 * size + _WINDOW, "Connected Mini application SQLite backup")
            with closing(sqlite3.connect(destination)) as writer:
                writer.execute("PRAGMA cache_size=-256")
                reader.backup(writer, pages=16, progress=lambda *_: _check(cancelled))
                if writer.execute("PRAGMA journal_mode=DELETE").fetchone() != ("delete",):
                    raise ValueError("Connected Mini could not seal its application SQLite backup")
                if elapsed is not None:
                    payer.require_disk(_WINDOW, "Connected Mini selected working clock")
                    with writer:
                        writer.execute("BEGIN IMMEDIATE")
                        write_mini_connected_working_clock(writer, elapsed)
                _assert_database_role(writer, role, engine.parent.name, require_event_log=True)
        with payer.reserve_ram(2 * _WINDOW, "Connected Mini application SQLite digest"), destination.open("rb") as file:
            digest = sha256()
            for chunk in iter(lambda: file.read(_WINDOW), b""):
                _check(cancelled)
                digest.update(chunk)
            os.fsync(file.fileno())
        selected[role] = {"path": destination.relative_to(engine).as_posix(), "bytes": destination.stat().st_size,
                          "sha256": digest.hexdigest()}
    return selected


def _completed_turn_trace_id(brain_id, turn_id):
    from .brain import AdaptiveBrain
    from .mini_connected_layout import is_mini_connected_id

    if (not is_mini_connected_id(brain_id) or type(turn_id) is not str or not turn_id
            or AdaptiveBrain._validated_chat_turn_id(turn_id) != turn_id):
        raise ValueError("Connected Mini completed turn needs its exact owner and turn identity")
    return sha256((brain_id + "\0" + turn_id + "\0completed-turn-v1").encode("utf-8")).hexdigest()


def mini_connected_completed_turn_trace(brain_id, receipt, *, attention_epoch):
    """Build the stock completed-turn receipt's buffered, same-owner trace row."""
    from .brain import AdaptiveBrain

    value, = AdaptiveBrain._validated_completed_chat_turns([receipt])
    if type(attention_epoch) is not int or attention_epoch < 0 or type(value["formatVersion"]) is not int:
        raise ValueError("Connected Mini completed turn needs its exact native receipt and attention epoch")
    return {"id": _completed_turn_trace_id(brain_id, value["turnId"]), "kind": "chat-turn-completed",
        "turn_id": value["turnId"], "created_at": value["committedAt"], "attention_epoch": attention_epoch,
        "turnCompleted": deepcopy(value)}


@contextmanager
def _require_completed_turn_mount(brain):
    mount = getattr(brain, "_mini_connected_mount", None)
    if (mount is None or mount.retiring or mount.checkpoint is None or mount.application_stores is None
            or mount.request.worker.brains.get(brain.brain_id) is not brain
            or mount.application_stores.conversation_ledger is not brain.conversation
            or mount.request.plan.policy is not brain.resource_policy):
        raise ValueError("Connected Mini completed turn needs its original live Worker mount")
    mount.require_owner()
    yield mount
    mount.require_owner()


@contextmanager
def _open_completed_turn_image(engine, brain_id, root, payer, cancelled):
    from .unlearning_fence import require_snapshot_source_fence

    # Format 9 cannot select an ordinary ledger or an installed cleanup
    # generation. Check the current fence against this Root before opening
    # only its selected image.
    require_snapshot_source_fence(brain_id, root)
    if "applicationState" not in root:
        yield None, 0
        return
    image = validate_application_state(root["applicationState"])["conversation"]
    path = _owned_file(engine, image["path"])
    # Keep the exact source inode held across the content hash and the
    # SQLite lookup; neither constructor nor a writable WAL is permitted.
    with (
        _owned_fd(engine, image["path"], image["bytes"]),
        payer.reserve_ram(2 * 1024 * 1024, "Connected Mini selected completed turn"),
    ):
        _process_image(engine, "conversation", image, payer, cancelled)
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
            db.execute("PRAGMA cache_size=-256")
            db.execute("PRAGMA query_only=ON")
            db.execute("PRAGMA trusted_schema=OFF")
            _assert_database_role(db, "conversation", brain_id)
            ledger = NeuralConversationLedger.__new__(NeuralConversationLedger)
            ledger.path, ledger.brain_id, ledger.connection = path, brain_id, db
            yield ledger, image["bytes"]
        if any(os.path.lexists(str(path) + suffix) for suffix in _SIDECARS):
            raise ValueError("Connected Mini selected completed turn ledger is no longer sealed")


@contextmanager
def _open_selected_completed_turn_ledger(brain):
    """Authenticate and hold the selected immutable ledger, not writable scratch."""
    with _require_completed_turn_mount(brain) as mount:
        engine, payer = mount.request.storage / "engine", brain.resource_policy
        cancelled = mount.request.worker._cooperative_cancel.is_set
        with _record(engine, "brain.json", payer) as (root, stamp):
            if stamp != mount.root_sha256 or root != mount.checkpoint.selected_root:
                raise ValueError("Connected Mini completed turn Root selection changed")
            with _open_completed_turn_image(engine, brain.brain_id, root, payer, cancelled) as selected:
                yield selected


def _selected_turn_payload(ledger, payer, extent, kind, identifier):
    row = ledger.connection.execute("SELECT length(CAST(payload_json AS BLOB)) FROM entries WHERE entry_key=?",
        (kind + ":" + identifier,)).fetchone()
    if row is None:
        return None
    size = row[0]
    if type(size) is not int or not 0 < size <= extent:
        raise ValueError("Connected Mini selected completed turn payload extent is invalid")
    with payer.reserve_ram(12 * size + _WINDOW, "Connected Mini selected completed turn ledger row"):
        payload = ledger.payload_by_id(kind, identifier, learning=True)
    if payload is None:
        raise ValueError("Connected Mini selected completed turn ledger row is excluded or invalid")
    return payload


def _lookup_selected_turn(ledger, brain_id, payer, extent, turn_id, input_sha256):
    key = _completed_turn_trace_id(brain_id, turn_id)
    if not is_mini_connected_digest(input_sha256):
        raise ValueError("Connected Mini completed turn input checksum is invalid")
    row = None if ledger is None else _selected_turn_payload(ledger, payer, extent, "trace", key)
    if row is None:
        return None
    receipt = row.get("turnCompleted")
    if (mini_connected_completed_turn_trace(brain_id, receipt, attention_epoch=row.get("attention_epoch")) != row
            or receipt["turnId"] != turn_id or receipt["inputSha256"] != input_sha256):
        raise ValueError("Connected Mini completed turn identity conflicts with this retry")
    return row


def lookup_mini_connected_completed_turn(brain, turn_id, input_sha256):
    """Return a stock v1 receipt only from the exact selected conversation image."""
    with _open_selected_completed_turn_ledger(brain) as (ledger, extent):
        row = _lookup_selected_turn(ledger, brain.brain_id, brain.resource_policy, extent, turn_id, input_sha256)
        return None if row is None else row["turnCompleted"]


def mini_connected_completed_turn_rows(brain, receipt):
    """Resolve the original response references for the stock reply builder."""
    from .brain import AdaptiveBrain

    expected, = AdaptiveBrain._validated_completed_chat_turns([receipt])
    with _open_selected_completed_turn_ledger(brain) as (ledger, extent):
        row = _lookup_selected_turn(ledger, brain.brain_id, brain.resource_policy, extent, expected["turnId"], expected["inputSha256"])
        if row is None or row["turnCompleted"] != expected:
            raise ValueError("Connected Mini completion does not match the selected turn receipt")
        return _selected_completed_messages(ledger, brain.resource_policy, extent, row)


def _selected_completed_messages(ledger, payer, extent, row):
    receipt = row["turnCompleted"]
    names = ("humanMessageId", "brainMessageId", "traceId")
    human, assistant, trace = (_selected_turn_payload(ledger, payer, extent, kind, receipt[name])
        for kind, name in zip(("message", "message", "trace"), names, strict=True))
    if (human is None or assistant is None or trace is None
            or human.get("role") != "human" or assistant.get("role") != "brain"
            or any(payload.get("id") != receipt[name] or payload.get("attention_epoch", 0) != row["attention_epoch"]
                for payload, name in zip((human, assistant, trace), names, strict=True))):
        raise RuntimeError("Connected Mini completed turn references missing or divergent selected state")
    return human, assistant, trace


def read_mini_connected_chat_receipt(storage, brain_id, turn_id, input_sha256, minimum_inference,
                                    payer, *, brain=None, cancelled=None):
    """Selected controller count and exact quote; mounting is never needed."""
    from .mini_connected_application import _STAGE, _storage, _validate_root
    from .mini_connected_layout import validate_mini_connected_architecture
    from .mini_connected_sources import _MANIFEST

    engine = _storage(storage)
    if engine.parent.name != brain_id or brain is not None and (
            brain.storage_path != engine.parent or brain.brain_id != brain_id or brain.resource_policy is not payer):
        raise ValueError("Connected Mini chat receipt needs its exact storage owner")
    owner = _require_completed_turn_mount(brain) if brain is not None else nullcontext()
    with owner as mount, _record(engine, "brain.json", payer) as (root, stamp):
        _validate_root(root, brain_id)
        if mount is not None:
            if stamp != mount.root_sha256 or root != mount.checkpoint.selected_root:
                raise ValueError("Connected Mini completed turn Root selection changed")
            stage = nullcontext()
        else:
            stage = _record(engine / _STAGE, _MANIFEST, payer)
        with stage as source:
            if source is not None:
                descriptor = validate_mini_connected_architecture(source[0])
                if descriptor["graphId"] != brain_id or descriptor["sha256"] != root["architectureSha256"]:
                    raise ValueError("Connected Mini cold receipt Root differs from its retained architecture")
            with _open_completed_turn_image(engine, brain_id, root, payer, cancelled) as (ledger, extent):
                _check(cancelled)
                selected = capture_mini_connected_controller_state(ledger.connection, brain_id, payer, extent) if ledger else None
                count = selected.row[2] if selected is not None else 0
                row = _lookup_selected_turn(ledger, brain_id, payer, extent, turn_id, input_sha256)
                if row is None or row["turnCompleted"]["inferenceCount"] != count or count != minimum_inference + 1:
                    return count, None
                response = _selected_completed_messages(ledger, payer, extent, row)
                _check(cancelled)
                proof = {"formatVersion": 9, "architectureSha256": root["architectureSha256"],
                         "selectedRootSha256": stamp, "conversationSha256": root["applicationState"]["conversation"]["sha256"]}
                return count, (row["turnCompleted"], *response, proof)
