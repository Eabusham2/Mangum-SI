"""Re-key the selected native conversation in a private, unpublished copy."""
from __future__ import annotations

from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
from shutil import rmtree
import sqlite3
from tempfile import mkdtemp

from .conversation_ledger import NeuralConversationLedger, ZERO_HASH
from .mini_connected_application import _STAGE, _storage, _validate_root
from .mini_connected_application_state import (
    _assert_database_role, _completed_turn_trace_id, _open_completed_turn_image,
    _process_image, mini_connected_completed_turn_trace,
)
from .mini_connected_controller_state import capture_mini_connected_controller_state
from .mini_connected_layout import is_mini_connected_digest, is_mini_connected_id, validate_mini_connected_architecture
from .mini_connected_replay_rekey import _Book, _job_id, _passive, _turn, plan_mini_connected_replay_queue_rekey
from .mini_connected_app_observation import APP_HISTORY_TABLE, APP_STATE_TABLE, _schema as _app_schema
from .mini_connected_sources import _MANIFEST, _check, _record, _unique_json
from .native_audio_chat import observed_input_sha256
from .offload import ResourcePolicy
from .unlearning_fence import read_source_fence


_WINDOW = 65536
_HEAD = ("sequence", "entry_key", "kind", "created_at", "attention_epoch", "payload_sha256", "previous_sha256", "row_sha256")
_EXCLUSIONS = ("unlearning_redactions", "unlearning_selections", "unlearning_learning_exclusions")
_TABLES = {"meta", "entries", "events", "sqlite_sequence", "mini_connected_conversation_sources",
    "mini_connected_controller_state", "mini_connected_replay_queue", APP_STATE_TABLE, APP_HISTORY_TABLE, *_EXCLUSIONS}
_PROVENANCE_COLUMNS = ("architecture_sha256", "parent_id", "source_sequence", "kind", "original_id", "target_id",
    "source_payload_sha256", "source_row_sha256")


@dataclass(frozen=True, slots=True)
class MiniConnectedConversationRekey:
    path: Path
    bytes: int
    sha256: str
    source_brain_id: str
    target_brain_id: str
    source_root_sha256: str
    source_conversation_sha256: str


def _require_no_exclusions(db, owner, target, policy):
    if (read_source_fence(owner, policy=policy) is not None or read_source_fence(target, policy=policy) is not None
            or any(db.execute(f"SELECT 1 FROM {name} LIMIT 1").fetchone() for name in _EXCLUSIONS)):
        raise ValueError("Connected Mini conversation re-key does not transport excluded source state")


def _accepted_id(owner, turn):
    return sha256((owner + "\0" + turn + "\0accepted-input-v1").encode()).hexdigest()


def _mapped_payload(kind, payload, book, target):
    # Parent observations and original event evidence are historical. They
    # cannot become active receipts of either the old or the new local owner.
    if _passive(payload):
        return payload
    value = dict(payload)
    for key in ("brain_id", "brainId"):
        if value.get(key) == book.owner:
            value[key] = target
    if kind != "trace":
        return value
    if payload.get("kind") == "chat-input-accepted":
        receipt = payload.get("inputAccepted")
        turn = receipt.get("turnId") if type(receipt) is dict else None
        message_id = receipt.get("humanMessageId") if type(receipt) is dict else None
        if not _turn(turn) or type(message_id) is not str or payload.get("id") != _accepted_id(book.owner, turn):
            raise ValueError("Connected Mini re-key has an invalid local accepted-input marker")
        with book.payload("message", message_id) as human:
            if human is None or not book.was_accepted(human, turn, observed_input_sha256(human)):
                raise ValueError("Connected Mini re-key cannot rebind an unproven local accepted input")
        value["id"] = _accepted_id(target, turn)
        if "slowJobId" in receipt:
            value["inputAccepted"] = {**receipt, "slowJobId": _job_id(target, turn, receipt["inputSha256"])}
    elif payload.get("kind") == "chat-turn-completed":
        receipt = payload.get("turnCompleted")
        turn = receipt.get("turnId") if type(receipt) is dict else None
        reply_id = receipt.get("brainMessageId") if type(receipt) is dict else None
        if not _turn(turn) or type(reply_id) is not str or payload != mini_connected_completed_turn_trace(
                book.owner, receipt, attention_epoch=payload.get("attention_epoch")):
            raise ValueError("Connected Mini re-key has an invalid local completed-turn marker")
        with book.payload("message", reply_id) as reply:
            if reply is None or not book.was_completed(reply, turn):
                raise ValueError("Connected Mini re-key cannot rebind an unproven completed reply")
        value["id"] = _completed_turn_trace_id(target, turn)
    job = payload.get("slow_learning_job")
    if job is not None:
        turn, trace_turn = job.get("turnId") if type(job) is dict else None, payload.get("turn_id")
        digest = job.get("inputSha256") if type(job) is dict else None
        if (not _turn(trace_turn) or turn not in (trace_turn, trace_turn + ":self") or not is_mini_connected_digest(digest)
                or job.get("jobId") != _job_id(book.owner, turn, digest)):
            raise ValueError("Connected Mini re-key cannot authenticate the trace's replay job identity")
        value["slow_learning_job"] = {**job, "jobId": _job_id(target, turn, digest)}
    return value


def _rekey_entries(book, db, target):
    ledger = book.ledger
    raw = book.db.execute("SELECT " + ",".join(_HEAD) + ",length(CAST(payload_json AS BLOB)) FROM entries ORDER BY sequence")
    old_head = new_head = ZERO_HASH
    largest = 0
    try:
        for sequence, row in enumerate(raw, 1):
            _check(book.cancelled)
            head = dict(zip(_HEAD, row[:-1], strict=True))
            size, kind = row[-1], head["kind"]
            if (head["sequence"] != sequence or kind not in ("message", "trace", "action") or head["previous_sha256"] != old_head
                    or type(head["attention_epoch"]) is not int or head["attention_epoch"] < 0
                    or type(size) is not int or not 0 < size <= book.extent or not is_mini_connected_digest(head["payload_sha256"])
                    or ledger._row_sha(head) != head["row_sha256"]):
                raise ValueError("Connected Mini re-key original conversation chain differs")
            largest = max(largest, size)
            with book.payer.reserve_ram(_WINDOW + 16 * size, "Connected Mini original conversation re-key row"):
                (payload_json,) = book.db.execute("SELECT payload_json FROM entries WHERE sequence=?", (sequence,)).fetchone()
                if type(payload_json) is not str or len(payload_json.encode()) != size or sha256(payload_json.encode()).hexdigest() != head["payload_sha256"]:
                    raise ValueError("Connected Mini re-key original conversation payload differs")
                value = json.loads(payload_json, object_pairs_hook=_unique_json)
                if (type(value) is not dict or ledger._canonical(value) != payload_json or ledger._key(kind, value) != head["entry_key"]
                        or str(value.get("created_at", value.get("createdAt", ""))) != head["created_at"]
                        or value.get("attention_epoch", value.get("attentionEpoch", 0)) != head["attention_epoch"]):
                    raise ValueError("Connected Mini re-key original conversation payload disagrees with its header")
                mapped = _mapped_payload(kind, value, book, target)
                mapped_json, key = ledger._canonical(mapped), ledger._key(kind, mapped)
                digest = sha256(mapped_json.encode()).hexdigest()
                new_sha = ledger._row_sha({**head, "entry_key": key, "payload_sha256": digest, "previous_sha256": new_head})
                if new_sha != head["row_sha256"]:
                    db.execute("""UPDATE entries SET entry_key=?,payload_json=?,payload_sha256=?,previous_sha256=?,row_sha256=?
                        WHERE sequence=?""", (key, mapped_json, digest, new_head, new_sha, sequence))
                old_head, new_head = head["row_sha256"], new_sha
    finally:
        raw.close()
    return largest


def _rewrite_book(db, book, target, original_architecture, new_architecture, replay):
    db.execute("PRAGMA trusted_schema=OFF")
    db.execute("PRAGMA cache_size=-256")
    _assert_database_role(db, "conversation", book.owner)
    schema = db.execute("SELECT type,name FROM sqlite_schema ORDER BY name").fetchall()
    if any(kind not in ("table", "index", "trigger") or kind == "table" and name not in _TABLES or
            kind == "trigger" and name not in ("events_no_update", "events_no_delete") for kind, name in schema):
        raise ValueError("Connected Mini conversation re-key has unrecognized application schema")
    if set(dict(db.execute("SELECT key,value FROM meta"))) != {"brain_id", "format"}:
        raise ValueError("Connected Mini conversation re-key has unrecognized owner metadata")
    _require_no_exclusions(db, book.owner, target, book.payer)
    controller = capture_mini_connected_controller_state(db, book.owner, book.payer, book.extent)
    original_app_state = _app_schema(db)
    with db:
        largest = _rekey_entries(book, db, target)
        db.execute("UPDATE meta SET value=? WHERE key='brain_id'", (target,))
        if controller is not None:
            db.execute("UPDATE mini_connected_controller_state SET brain_id=? WHERE slot=1", (target,))
        if original_app_state:
            # Historical message/replay evidence remains attributed to its
            # real App. A new brain cannot take over the original App queue.
            db.execute("DROP TABLE " + APP_STATE_TABLE)
        if ("table", "mini_connected_conversation_sources") in schema:
            columns = tuple(row[1] for row in db.execute("PRAGMA table_info(mini_connected_conversation_sources)"))
            if columns != _PROVENANCE_COLUMNS or db.execute(
                    "SELECT 1 FROM mini_connected_conversation_sources WHERE architecture_sha256<>? LIMIT 1", (original_architecture,)).fetchone():
                raise ValueError("Connected Mini re-key original retained history has another architecture")
            db.execute("UPDATE mini_connected_conversation_sources SET architecture_sha256=?", (new_architecture,))
        if replay is not None:
            if db.execute("UPDATE mini_connected_replay_queue SET payload=? WHERE singleton=1", (replay.payload_json,)).rowcount != 1:
                raise ValueError("Connected Mini re-key lost its original replay queue")
        elif ("table", "mini_connected_replay_queue") in schema:
            raise ValueError("Connected Mini re-key has no authenticated replay plan")
        _check(book.cancelled)
    _assert_database_role(db, "conversation", target)
    selected = capture_mini_connected_controller_state(db, target, book.payer, book.extent)
    if (selected is None) != (controller is None) or selected is not None and selected.row != (target, *controller.row[1:]):
        raise ValueError("Connected Mini re-key changed selected controller state")
    ledger = NeuralConversationLedger.__new__(NeuralConversationLedger)
    ledger.connection, ledger.brain_id = db, target
    with book.payer.reserve_ram(_WINDOW + 12 * largest, "Connected Mini re-keyed conversation integrity"):
        ledger.integrity()


def stage_mini_connected_rekey_conversation(source_storage: Path, target_storage: Path, *, expected_root_sha256: str,
    policy: ResourcePolicy, cancelled: Callable[[], bool] | None = None) -> MiniConnectedConversationRekey | None:
    """Stage an authenticated current application ledger, never Load or publish a Root."""
    if type(policy) is not ResourcePolicy or not is_mini_connected_digest(expected_root_sha256):
        raise ValueError("Connected Mini conversation re-key needs its exact original Root and policy")
    source, target = _storage(source_storage), _storage(target_storage)
    owner, fresh = source.parent.name, target.parent.name
    target_info = target.stat(follow_symlinks=False)
    if (source == target or not is_mini_connected_id(fresh) or source.stat().st_dev != target_info.st_dev
            or os.path.lexists(target / "brain.json")):
        raise ValueError("Connected Mini conversation re-key needs a private fresh owner on the same primary volume")
    scratch: Path | None = None
    scratch_identity: tuple[int, int] | None = None

    def require_target():
        current = target.stat(follow_symlinks=False)
        if (target.is_symlink() or (current.st_dev, current.st_ino) != (target_info.st_dev, target_info.st_ino)
                or os.path.lexists(target / "brain.json")):
            raise ValueError("Connected Mini conversation re-key lost its unpublished target owner")

    _check(cancelled)
    try:
        with _record(source, "brain.json", policy) as (root, stamp), _record(source / _STAGE, _MANIFEST, policy) as (prior, _), \
                _record(target / _STAGE, _MANIFEST, policy) as (candidate, _):
            if stamp != expected_root_sha256:
                raise ValueError("Connected Mini conversation re-key selected a stale Root")
            _validate_root(root, owner)
            original = validate_mini_connected_architecture(prior)
            fresh_descriptor = validate_mini_connected_architecture(candidate)
            roles = lambda descriptor: {key: value for key, value in descriptor.items() if key not in ("graphId", "sha256")}
            if (original["graphId"] != owner or original["sha256"] != root["architectureSha256"] or fresh_descriptor["graphId"] != fresh
                    or roles(original) != roles(fresh_descriptor)):
                raise ValueError("Connected Mini conversation re-key selected a different retained graph")
            with _open_completed_turn_image(source, owner, root, policy, cancelled) as (ledger, extent):
                if ledger is None:
                    return None
                _require_no_exclusions(ledger.connection, owner, fresh, policy)
                replay = plan_mini_connected_replay_queue_rekey(source_storage, fresh,
                    expected_root_sha256=stamp, policy=policy, cancelled=cancelled)
                receipt = root["applicationState"]["conversation"]
                if replay and (replay.source_root_sha256 != stamp or replay.source_conversation_sha256 != receipt["sha256"]
                        or replay.source_brain_id != owner or replay.target_brain_id != fresh):
                    raise ValueError("Connected Mini re-key replay evidence came from another selected image")
                policy.require_disk(3 * extent + _WINDOW, "Connected Mini private re-keyed conversation")
                require_target()
                scratch = Path(mkdtemp(prefix=".mini-connected-rekey-conversation-", dir=target))
                created = scratch.stat(follow_symlinks=False)
                scratch_identity = (created.st_dev, created.st_ino)
                output = scratch / "conversation.sqlite3"
                _process_image(source, "conversation", receipt, policy, cancelled, target=output)
                book = _Book(ledger, extent, policy, cancelled, len(original["regions"]))
                with closing(sqlite3.connect(output)) as db:
                    _rewrite_book(db, book, fresh, original["sha256"], fresh_descriptor["sha256"], replay)
                _require_no_exclusions(ledger.connection, owner, fresh, policy)
                require_target()
                digest = sha256()
                with policy.reserve_ram(_WINDOW, "Connected Mini re-keyed application image"), output.open("r+b") as selected:
                    for chunk in iter(lambda: selected.read(_WINDOW), b""):
                        _check(cancelled)
                        digest.update(chunk)
                    os.fsync(selected.fileno())
                return MiniConnectedConversationRekey(output, output.stat().st_size, digest.hexdigest(), owner, fresh, stamp, receipt["sha256"])
    except BaseException:
        if scratch is not None:
            try:
                remaining = scratch.stat(follow_symlinks=False)
                if not scratch.is_symlink() and (remaining.st_dev, remaining.st_ino) == scratch_identity:
                    rmtree(scratch)
            except FileNotFoundError:
                pass
        raise
