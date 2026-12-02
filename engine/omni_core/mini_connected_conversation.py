"""Adopt only the eligible conversation prefix sealed by Mini format-9 parents."""
from contextlib import ExitStack, closing
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
import tempfile

from .connected_runtime import _readonly
from .conversation_ledger import NeuralConversationLedger, ZERO_HASH
from .mini_connected_layout import is_mini_connected_digest, validate_mini_connected_architecture
from .mini_connected_sources import _MANIFEST, _record, verify_mini_connected_sources
from .mini_creation_origin import _owned_file
from .offload import ResourcePolicy
from .unlearning_fence import SourceCleanupRequired, read_source_fence, require_snapshot_source_fence


_DB = "conversation.sqlite3"
_WINDOW = 65536
_KINDS = ("message", "trace", "action")
_ROLES = ("entries", "unlearning_redactions", "unlearning_learning_exclusions", "unlearning_selections")
_HEADER = ("sequence", "entry_key", "kind", "created_at", "attention_epoch",
           "payload_sha256", "previous_sha256", "row_sha256")
_SKIPS = ("suppressed", "redacted", "learningExcluded", "sourceExcluded", "duplicate")


def _stop(cancelled):
    if cancelled is not None and cancelled():
        raise InterruptedError("Mini connected conversation adoption stopped")


def _sha(text):
    return sha256(text.encode("utf-8")).hexdigest()


def _stamp(path):
    info = path.stat(follow_symlinks=False)
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _database(engine):
    path = _owned_file(engine, _DB)
    if any(os.path.lexists(str(path) + suffix) for suffix in ("-wal", "-shm", "-journal")):
        raise ValueError("Mini connected conversation source database is not sealed")
    return path


def _stage_proof(stage, descriptor, payer, cancelled):
    engines = [stage / region["path"] for region in descriptor["regions"]]
    proofs = {stage / _MANIFEST: _stamp(_owned_file(stage, _MANIFEST))}
    maximum_row = private = 0
    for region, engine in zip(descriptor["regions"], engines, strict=True):
        _stop(cancelled)
        for relative in ("brain.json", _DB):
            file = _owned_file(stage, region["path"] + "/" + relative)
            proofs[file] = _stamp(file)
        # The shared stage verifier checks existing approved redaction proofs
        # itself; admit its possible single-row read before invoking it.
        examined = (engine, engine / "origin") if region["originRootSha256"] is not None else (engine,)
        for scope in examined:
            with payer.reserve_ram(2 * 1024 * 1024, "Mini conversation SQL extent inspection"), _readonly(_database(scope)) as db:
                maximum_row = max(maximum_row, db.execute(
                    "SELECT COALESCE(MAX(length(CAST(payload_json AS BLOB))),0) FROM entries").fetchone()[0])
        configured = os.environ.get("OMNI_UNLEARNING_SOURCE_FENCE_ROOT")
        if configured and Path(configured).is_absolute() and not Path(configured).is_symlink():
            path = Path(configured) / (region["sourceId"] + ".json")
            try:
                private = max(private, path.stat(follow_symlinks=False).st_size)
            except FileNotFoundError:
                pass
    with payer.reserve_ram(16 * (maximum_row + private) + 2 * 1024 * 1024,
                           "Mini connected conversation sealed source and policy proof"):
        actual = verify_mini_connected_sources(stage, descriptor["sha256"], policy=payer, cancelled=cancelled)
    if actual != tuple(engines):
        raise ValueError("Mini connected conversation resolved another source stage")
    _require_unchanged(proofs)
    return engines, proofs


def _require_unchanged(proofs):
    if any(_stamp(path) != expected for path, expected in proofs.items()):
        raise ValueError("Mini connected conversation source changed during adoption")


def _source_ledger(db, path, region):
    owner = dict(db.execute("SELECT key,value FROM meta WHERE key IN ('brain_id','format')"))
    if owner != {"brain_id": region["sourceId"], "format": NeuralConversationLedger.FORMAT} or any(
            db.execute("SELECT type FROM sqlite_schema WHERE name=?", (name,)).fetchone() != ("table",)
            for name in _ROLES):
        raise ValueError("Mini connected conversation lost its original ledger identity or eligibility schema")
    ledger = NeuralConversationLedger.__new__(NeuralConversationLedger)
    ledger.path, ledger.brain_id, ledger.connection = path, region["sourceId"], db
    return ledger  # No initialize, migrations, or writer on this original.


def _collect_blocks(index, ledger, payer, cancelled):
    """Only opaque hashes leave another parent's exclusion table."""
    def block(kind, digest):
        if digest is None:
            return
        if not is_mini_connected_digest(digest):
            raise ValueError("Mini connected conversation source exclusion checksum is invalid")
        payer.require_disk(4096, "Mini connected conversation exclusion index")
        index.execute("INSERT OR IGNORE INTO blocked VALUES(?,?)", (kind, digest))

    db = ledger.connection
    for (digest,) in db.execute("SELECT e.payload_sha256 FROM entries e JOIN unlearning_redactions r ON r.entry_key=e.entry_key"):
        _stop(cancelled)
        block("payload", digest)
    for table in ("unlearning_learning_exclusions", "unlearning_selections"):
        for payload_sha, text_sha in db.execute(f"SELECT source_sha256,source_text_sha256 FROM {table}"):
            _stop(cancelled)
            block("payload", payload_sha)
            block("text", text_sha)
    fence = read_source_fence(ledger.brain_id, policy=payer)
    if fence is not None:
        for selection in fence["selected"]:
            _stop(cancelled)
            if selection.get("turnId"):
                block("turn", _sha(selection["turnId"]))


def _blocked(index, kind, digest):
    return index.execute("SELECT 1 FROM blocked WHERE kind=? AND digest=?", (kind, digest)).fetchone() is not None


_EFFECTIVE = """FROM entries e LEFT JOIN unlearning_redactions r ON r.entry_key=e.entry_key
  WHERE e.sequence=? AND COALESCE(r.suppressed,0)=0 AND r.entry_key IS NULL
  AND NOT EXISTS(SELECT 1 FROM unlearning_learning_exclusions x WHERE x.entry_key=e.entry_key)"""


def _read_effective(ledger, sequence, expected_sha, payer, cancelled):
    """Size and decode one exact eligible row, never a suppressed payload."""
    db = ledger.connection
    _stop(cancelled)
    size = db.execute("SELECT length(CAST(e.payload_json AS BLOB)) " + _EFFECTIVE, (sequence,)).fetchone()
    if size is None or type(size[0]) is not int or size[0] < 2:
        raise ValueError("Mini connected conversation lost its exact eligible payload")
    return _effective_row(db, sequence, size[0], expected_sha, payer, cancelled)


from contextlib import contextmanager


@contextmanager
def _effective_row(db, sequence, size, expected_sha, payer, cancelled):
    with payer.reserve_ram(_WINDOW + 20 * size, "Mini connected conversation one effective payload"):
        _stop(cancelled)
        row = db.execute("SELECT e.payload_json,COALESCE(r.current_sha256,e.payload_sha256) " + _EFFECTIVE,
                         (sequence,)).fetchone()
        if (row is None or row[1] != expected_sha or type(row[0]) is not str
                or len(row[0].encode("utf-8")) != size or _sha(row[0]) != expected_sha):
            raise ValueError("Mini connected conversation effective payload checksum differs")
        payload = json.loads(row[0])
        if type(payload) is not dict or NeuralConversationLedger._canonical(payload) != row[0]:
            raise ValueError("Mini connected conversation effective payload is not a canonical object")
        yield payload


def _plan_parent(index, number, ledger, head, counts, payer, cancelled):
    db = ledger.connection
    previous, seen = ZERO_HASH, 0
    headers = db.execute("""SELECT e.sequence,e.entry_key,e.kind,e.created_at,e.attention_epoch,
        e.payload_sha256,e.previous_sha256,e.row_sha256,r.entry_key,COALESCE(r.suppressed,0),
        EXISTS(SELECT 1 FROM unlearning_learning_exclusions x WHERE x.entry_key=e.entry_key)
        FROM entries e LEFT JOIN unlearning_redactions r ON r.entry_key=e.entry_key ORDER BY e.sequence""")
    for values in headers:
        _stop(cancelled)
        row = dict(zip(_HEADER, values[:8], strict=True))
        seen += 1
        sequence, kind, digest = row["sequence"], row["kind"], row["payload_sha256"]
        if (sequence != seen or sequence > head["headSequence"] or row["previous_sha256"] != previous
                or kind not in _KINDS or not is_mini_connected_digest(digest)
                or NeuralConversationLedger._row_sha(row) != row["row_sha256"]):
            raise ValueError("Mini connected conversation source chain differs")
        previous = row["row_sha256"]
        counts["original"] += 1
        skip = ("suppressed" if values[9] else "redacted" if values[8] is not None else
                "learningExcluded" if values[10] else "sourceExcluded" if _blocked(index, "payload", digest) else None)
        if skip is not None:
            counts["skipped"][skip] += 1
            continue
        with _read_effective(ledger, sequence, digest, payer, cancelled) as payload:
            if NeuralConversationLedger._key(kind, payload) != row["entry_key"]:
                raise ValueError("Mini connected conversation source lost its exact entry key")
            turn, content = payload.get("turn_id", payload.get("turnId")), payload.get("content")
            if (type(turn) is str and _blocked(index, "turn", _sha(turn)) or
                    kind == "message" and type(content) is str and _blocked(index, "text", _sha(content))):
                counts["skipped"]["sourceExcluded"] += 1
                continue
            target = _sha(NeuralConversationLedger._canonical(["merged-conversation-v1", kind, digest]))
            original = str(payload.get("id", ""))
            payer.require_disk(8192 + 8 * (len(original) + len(row["created_at"])), "Mini conversation source provenance descriptors")
            inserted = index.execute("INSERT OR IGNORE INTO targets VALUES(?,?,?,?,?,?)",
                (target, number, sequence, kind, row["created_at"], digest)).rowcount
            counts["skipped"]["duplicate"] += 1 - inserted
            index.execute("INSERT INTO origins VALUES(?,?,?,?,?,?,?)",
                (ledger.brain_id, sequence, kind, original, target, digest, previous))
    if seen != head["headSequence"] or previous != head["headSha256"]:
        raise ValueError("Mini connected conversation did not reach its exact committed head")


def _require_destination(destination, payer):
    db = destination.connection
    if db.in_transaction:
        raise ValueError("Mini connected conversation needs a quiescent destination ledger")
    if dict(db.execute("SELECT key,value FROM meta WHERE key IN ('brain_id','format')")) != {
            "brain_id": destination.brain_id, "format": destination.FORMAT}:
        raise ValueError("Mini connected conversation destination belongs to another owner")
    _require_no_destination_exclusions(destination, payer)


def _require_no_destination_exclusions(destination, payer):
    if read_source_fence(destination.brain_id, policy=payer) is not None or any(destination.connection.execute(
            f"SELECT 1 FROM {name} LIMIT 1").fetchone() is not None for name in _ROLES[1:]):
        raise SourceCleanupRequired("Mini conversation adoption cannot bypass destination source exclusions")


def _append_rows(destination, index, readers, descriptor, counts, payer, cancelled):
    """Use the native ledger wire and row hash inside one owned SQLite commit."""
    db = destination.connection
    db.execute("""CREATE TABLE IF NOT EXISTS mini_connected_conversation_sources(
        architecture_sha256 TEXT NOT NULL, parent_id TEXT NOT NULL, source_sequence INTEGER NOT NULL, kind TEXT NOT NULL,
        original_id TEXT NOT NULL, target_id TEXT NOT NULL, source_payload_sha256 TEXT NOT NULL,
        source_row_sha256 TEXT NOT NULL, PRIMARY KEY(parent_id,source_sequence))""")
    architecture_sha = descriptor["sha256"]
    if db.execute("SELECT 1 FROM mini_connected_conversation_sources WHERE architecture_sha256<>? LIMIT 1",
                  (architecture_sha,)).fetchone() is not None:
        raise ValueError("Mini connected conversation destination already names another retained parent selection")
    head = destination.summary()
    sequence, previous = head["headSequence"], head["headSha256"]
    for target, number, position, kind, _created, source_sha in index.execute(
            "SELECT * FROM targets ORDER BY created_at,target_id"):
        _stop(cancelled)
        with _read_effective(readers[number], position, source_sha, payer, cancelled) as original:
            payload = {**original, "id": target, "mergeOriginal": {"id": original.get("id"), "payloadSha256": source_sha}}
            for name in ("brainId", "brain_id"):
                if name in payload:
                    payload[name] = destination.brain_id
            raw, key = destination._canonical(payload), destination._key(kind, payload)
            checksum = _sha(raw)
            old = db.execute("SELECT payload_sha256 FROM entries WHERE entry_key=?", (key,)).fetchone()
            if old is not None:
                if old != (checksum,):
                    raise ValueError("Mini connected conversation destination idempotency conflict")
            else:
                payer.require_disk(65536 + 3 * len(raw.encode("utf-8")), "Mini connected destination conversation row")
                epoch = payload.get("attention_epoch", payload.get("attentionEpoch", 0))
                if type(epoch) is not int or epoch < 0:
                    raise ValueError("Mini connected conversation attention epoch is invalid")
                sequence += 1
                created = str(payload.get("created_at", payload.get("createdAt", "")))
                row = dict(zip(_HEADER[:7], (sequence, key, kind, created, epoch, checksum, previous), strict=True))
                head_sha = destination._row_sha(row)
                db.execute("""INSERT INTO entries(sequence,entry_key,kind,created_at,attention_epoch,payload_json,
                    payload_sha256,previous_sha256,row_sha256) VALUES(?,?,?,?,?,?,?,?,?)""",
                    (sequence, key, kind, created, epoch, raw, checksum, previous, head_sha))
                previous = head_sha
                counts["inserted"] += 1
            counts["imported"] += 1
    for row in index.execute("SELECT * FROM origins ORDER BY parent_id,source_sequence"):
        _stop(cancelled)
        value = (architecture_sha, *row)
        old = db.execute("SELECT * FROM mini_connected_conversation_sources WHERE parent_id=? AND source_sequence=?",
                         row[:2]).fetchone()
        if old is not None and old != value:
            raise ValueError("Mini connected conversation provenance idempotency conflict")
        if old is None:
            payer.require_disk(4096 + 8 * len(row[3]), "Mini connected destination conversation source proof")
            db.execute("INSERT INTO mini_connected_conversation_sources VALUES(?,?,?,?,?,?,?,?)", value)


def _adopt_checked_conversations(destination, descriptor, sources, proof, checked_head, require_current, payer, cancelled, *,
                                 stage_extra=None):
    destination_path = _owned_file(destination.path.parent, destination.path.name).resolve()
    database_path = destination.connection.execute("PRAGMA database_list").fetchone()[2]
    if destination_path != Path(database_path).resolve() or destination_path.is_relative_to(proof):
        raise ValueError("Mini conversation adoption cannot write a retained source ledger")
    _require_destination(destination, payer)
    destination_stamp = _stamp(destination_path)[:2]
    if any(_stamp(path)[:2] == destination_stamp for path, _region in sources):
        raise ValueError("Mini conversation destination aliases a source ledger")
    counts = {"original": 0, "imported": 0, "inserted": 0, "skipped": {name: 0 for name in _SKIPS}}
    payer.require_disk(2 * _WINDOW, "Mini conversation adoption private descriptors")
    with ExitStack() as stack:
        stack.enter_context(payer.reserve_ram(2 * 1024 * 1024 * (1 + len(sources)), "Mini conversation bounded SQLite caches"))
        scratch = stack.enter_context(tempfile.TemporaryDirectory(prefix=".mini-conversation-", dir=destination_path.parent))
        index = stack.enter_context(closing(sqlite3.connect(Path(scratch) / "descriptors.sqlite3")))
        index.executescript("""PRAGMA cache_size=-128; PRAGMA temp_store=FILE;
          CREATE TABLE blocked(kind TEXT,digest TEXT,PRIMARY KEY(kind,digest));
          CREATE TABLE targets(target_id TEXT PRIMARY KEY, region INTEGER, seq INTEGER, kind TEXT, created_at TEXT, digest TEXT);
          CREATE TABLE origins(parent_id TEXT,source_sequence INTEGER,kind TEXT,original_id TEXT,target_id TEXT,
            source_payload_sha256 TEXT,source_row_sha256 TEXT,PRIMARY KEY(parent_id,source_sequence));""")
        readers = []
        for path, region in sources:
            _stop(cancelled)
            db = stack.enter_context(_readonly(path))
            readers.append(_source_ledger(db, path, region))
            _collect_blocks(index, readers[-1], payer, cancelled)
        for number, reader in enumerate(readers):
            _plan_parent(index, number, reader, checked_head(number, reader), counts, payer, cancelled)
        index.commit()
        require_current()
        _require_destination(destination, payer)
        db = destination.connection
        db.execute("BEGIN IMMEDIATE")
        try:
            _append_rows(destination, index, readers, descriptor, counts, payer, cancelled)
            if stage_extra is not None:
                stage_extra(db, readers)
            require_current()
            if _stamp(destination_path)[:2] != destination_stamp:
                raise ValueError("Mini conversation destination changed ownership")
            _require_no_destination_exclusions(destination, payer)
            _stop(cancelled)
            db.commit()
        except BaseException:
            db.rollback()
            raise
    return {"format": "omni-mini-connected-conversation-adoption", "version": 1,
            "brainId": destination.brain_id, "architectureSha256": descriptor["sha256"], "counts": counts}


def adopt_mini_connected_conversation(destination, architecture, stage, *, payer, cancelled=None):
    """Copy safe history into an actual target ledger; no execution/adoption authority."""
    from .mini_connected_merge_app import stage_initial_mini_app_observations

    descriptor = validate_mini_connected_architecture(architecture)
    stage = Path(stage).absolute()
    if (type(destination) is not NeuralConversationLedger or type(payer) is not ResourcePolicy
            or destination.brain_id != descriptor["graphId"] or stage.is_symlink()
            or cancelled is not None and not callable(cancelled)):
        raise ValueError("Mini conversation adoption needs its exact destination and selected source stage")
    stage = stage.resolve(strict=True)
    engines, proofs = _stage_proof(stage, descriptor, payer, cancelled)
    sources = [(_database(engine), region) for engine, region in zip(engines, descriptor["regions"], strict=True)]

    def checked_head(index, reader):
        region = descriptor["regions"][index]
        with _record(engines[index], "brain.json", payer) as (root, digest):
            head = root.get("conversation")
            if digest != region["rootSha256"] or root.get("brain_id") != region["sourceId"] or head != reader.summary():
                raise ValueError("Mini connected conversation differs from its exact selected parent head")
            return head

    def require_current():
        for engine, region in zip(engines, descriptor["regions"], strict=True):
            _stop(cancelled)
            with _record(engine, "brain.json", payer) as (root, _):
                require_snapshot_source_fence(region["sourceId"], root)
        _require_unchanged(proofs)

    return _adopt_checked_conversations(destination, descriptor, sources, stage, checked_head, require_current, payer, cancelled,
        stage_extra=lambda db, readers: stage_initial_mini_app_observations(db, descriptor, stage, readers,
            policy=payer, cancelled=cancelled))


def adopt_nested_mini_connected_conversation(destination, plan, parents, *, payer, cancelled=None):
    """Adopt the immediate parents' committed conversation rows as passive data.

    Their actual Root-selected SQLite images own the rows learned after their
    own assembly. Their old leaf ledgers cannot substitute that history.
    """
    from .mini_connected_application_state import _process_image
    from .mini_connected_merge_sources import MiniConnectedFlattenedPlan

    if (type(destination) is not NeuralConversationLedger or type(payer) is not ResourcePolicy
            or type(plan) is not MiniConnectedFlattenedPlan or type(parents) is not dict
            or set(parents) != {item.brain_id for item in plan.parents}
            or destination.brain_id != plan.architecture["graphId"] or cancelled is not None and not callable(cancelled)):
        raise ValueError("Mini nested conversation needs its exact grouped birth and private selected parents")
    descriptor = validate_mini_connected_architecture(plan.architecture)
    sources, proofs = [], {}
    for original in plan.parents:
        engine = Path(parents[original.brain_id])
        if (engine.resolve(strict=True) != engine or engine.name != "engine" or engine.parent.name != original.brain_id
                or destination.path.resolve().is_relative_to(engine.parent)):
            raise ValueError("Mini nested conversation source is not the exact private original owner")
        receipt = original.application_state["conversation"]
        path = _owned_file(engine, receipt["path"])
        proofs[path] = _stamp(path)
        _process_image(engine, "conversation", receipt, payer, cancelled)
        sources.append((path, {"sourceId": original.brain_id}))

    def require_current():
        for original in plan.parents:
            engine = Path(parents[original.brain_id])
            _stop(cancelled)
            with _record(engine, "brain.json", payer) as (root, digest):
                if digest != original.root_sha256 or root != original.selected_root:
                    raise ValueError("Mini nested conversation source changed its original selected Root")
                require_snapshot_source_fence(original.brain_id, root, engine, policy=payer)
        _require_unchanged(proofs)

    require_current()
    def checked_head(index, ledger):
        original = plan.parents[index]
        observed = ledger.summary()
        if original.solo is not None and observed != original.selected_root.get("conversation"):
            raise ValueError("Mixed Mini conversation lost the solo Root's exact committed head")
        return observed

    # Incoming ledgers' own ownership and immutable checksums authenticate
    # the exact chain. A format-9 Root binds the image rather than an inline head.
    return _adopt_checked_conversations(destination, descriptor, sources, sources[0][0].parent,
        checked_head, require_current, payer, cancelled)
