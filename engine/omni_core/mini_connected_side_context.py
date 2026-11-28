"""Return one Main-sealed temporary side suffix into the real format-9 ring."""
from contextlib import closing
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
import struct
import uuid

from .mini_connected_application import MiniConnectedPublicationUncertain, _current, _observed_commit, _validate_root
from .mini_connected_application_state import (_ROOT, _SIDECARS, _assert_database_role, _fsync_directory,
    _process_image, _retire_directory, validate_application_state)
from .mini_connected_controller_state import _DDL, _json, _schema, _validate_state, capture_mini_connected_controller_state
from .mini_connected_layout import is_mini_connected_digest
from .mini_connected_sources import _check, _record
from .mini_creation_origin import _owned_file
from .persistence import atomic_write_json
from .recent_token_activity import RecentTokenActivity, token_hash
from .side_chat import TURN_ID, _owned_rows, finished_turn, require_side_owner
from .unlearning_fence import reject_source, require_snapshot_source_fence


def _digest_file(path, policy, cancelled):
    digest = sha256()
    with policy.reserve_ram(131072, "Connected Mini side-context SQLite verification"), path.open("rb") as source:
        for chunk in iter(lambda: source.read(65536), b""):
            _check(cancelled)
            digest.update(chunk)
        os.fsync(source.fileno())
    return digest.hexdigest()


def _stage_conversation(engine, cohort, selected, brain, before, tokens, activity, context, cancelled):
    policy = brain.resource_policy
    result = {}
    for role, record in selected.items():
        target = cohort / f"{role}.sqlite3"
        _process_image(engine, role, record, policy, cancelled, target=target)
        if role == "conversation":
            with policy.reserve_ram(2 * 1024 * 1024, "Connected Mini side-context SQLite writer"), \
                    closing(sqlite3.connect(target)) as db:
                db.execute("PRAGMA trusted_schema=OFF")
                db.execute("PRAGMA cache_size=-256")
                db.execute("PRAGMA synchronous=FULL")
                _assert_database_role(db, role, brain.brain_id)
                if db.execute("PRAGMA journal_mode").fetchone() != ("delete",):
                    raise ValueError("Connected Mini side-context needs a standalone selected conversation image")
                raw = capture_mini_connected_controller_state(db, brain.brain_id, policy, record["bytes"])
                old_tokens, old_activity, old_context = before
                count = brain.counters["inference_count"]
                if raw is None:
                    if old_tokens or count:
                        raise ValueError("Connected Mini side-context lost its selected parent controller row")
                elif raw.row != (brain.brain_id, brain.config.max_seq_len, count,
                        struct.pack("<" + "H" * len(old_tokens), *old_tokens), _json(old_activity.metadata(old_tokens)), _json(old_context)):
                    raise ValueError("Connected Mini side-context parent activity changed outside its selected checkpoint")
                token_bytes = struct.pack("<" + "H" * len(tokens), *tokens)
                spans = activity.metadata(tokens)
                _validate_state(brain, tokens, spans, context, count)
                spans, metadata = _json(spans), _json(context)
                policy.require_disk(record["bytes"] + 65536 + 3 * (len(token_bytes) + len(spans) + len(metadata)),
                    "Connected Mini selected side-context SQLite update")
                with db:
                    db.execute("BEGIN IMMEDIATE")
                    if not _schema(db):
                        db.execute(_DDL)
                    db.execute("INSERT OR REPLACE INTO mini_connected_controller_state VALUES (1,1,?,?,?,?,?,?)",
                        (brain.brain_id, brain.config.max_seq_len, count, token_bytes, spans, metadata))
        if any(os.path.lexists(str(target) + suffix) for suffix in _SIDECARS):
            raise ValueError("Connected Mini side-context image is not immutable")
        digest = _digest_file(target, policy, cancelled)
        size = target.stat().st_size
        if role != "conversation" and (digest != record["sha256"] or size != record["bytes"]):
            raise RuntimeError("Connected Mini side-context return would change replay or working memory")
        result[role] = {"path": target.relative_to(engine).as_posix(), "bytes": size, "sha256": digest}
    for path in (cohort, cohort.parent, engine):
        _fsync_directory(path)
    return validate_application_state(result)


def _plan(brain, child_id, rows):
    before = brain.recent_token_context, brain.recent_token_activity, brain.current_context
    tokens, activity, _context = before
    seen, offset = {}, 0
    for span in activity.metadata(tokens)["spans"]:
        end = offset + span["tokenCount"]
        identifier = span["afterimageId"]
        if identifier:
            if identifier in seen:
                raise ValueError("Connected Mini parent context has a duplicate native span")
            seen[identifier] = tokens[offset:end]
        offset = end
    next_tokens, next_spans, duplicate = list(tokens), [dict(span) for span in activity.spans], 0
    for row in rows:
        # The stock ID could exceed a format-9 afterimage on a long turn ID.
        # Hash the typed, exact source identity, not its text or array position.
        identity = "side:" + sha256((child_id + "\0" + row["id"]).encode("utf-8")).hexdigest()
        if identity in seen:
            if seen[identity] != row["tokens"]:
                raise ValueError("Connected Mini side-context source already has different selected tokens")
            duplicate += len(row["tokens"])
            continue
        next_tokens.extend(row["tokens"])
        next_spans.append({"tokenCount": len(row["tokens"]), "afterimageId": identity, "retainUntilCapacity": True})
    if len(next_tokens) > brain.config.max_seq_len:
        raise ValueError("Retained context exceeds the parent's current context capacity. Neither context was dropped.")
    return before, next_tokens, RecentTokenActivity(next_spans), duplicate


def apply_connected_mini_side_context(worker, brain, params, request_id):
    from .brain import _iso_now

    keys = {"brainId", "storagePath", "childId", "childStoragePath", "expectedParentRootSha256", "expectedChildRootSha256", "sealSha256"}
    if (type(params) is not dict or set(params) != keys or params["brainId"] != brain.brain_id
            or type(params["storagePath"]) is not str or Path(params["storagePath"]) != brain.storage_path
            or not all(is_mini_connected_digest(params[key]) for key in ("expectedParentRootSha256", "expectedChildRootSha256", "sealSha256"))
            or type(params["childId"]) is not str or type(params["childStoragePath"]) is not str):
        raise ValueError("Connected Mini side-context return needs the exact original Main request")
    child_id, seal_sha = params["childId"], params["sealSha256"]
    require_side_owner(child_id)
    if brain.brain_id.startswith("sidechat-"):
        raise ValueError("A temporary side chat cannot receive another side context")
    storage = brain.storage_path.parent / child_id
    if storage != Path(params["childStoragePath"]) or storage.resolve(strict=True) != storage:
        raise ValueError("Connected Mini side-context needs its exact owned temporary sibling")
    engine, child_engine = brain.engine_path, storage / "engine"
    mount, policy = brain._mini_connected_mount, brain.resource_policy
    cancelled = worker._request_cancel_check(request_id)
    selected, previous = mount.checkpoint.selected_root, mount.root_sha256
    if "connectedExecution" in selected:
        raise ValueError("Connected Mini side-context cannot replace a retained parent turn")
    mount.require_checkpoint_authority(worker, brain, seal_sha)
    with _record(storage, "brain.json", policy) as (child, _):
        if (child.get("id") != child_id or child.get("name") != "Temporary side chat"
                or type(child.get("lineage")) is not dict or child["lineage"].get("parentId") != brain.brain_id):
            raise ValueError("Connected Mini side-context seal has a different controlling parent")
    with _record(child_engine, "brain.json", policy) as (child_root, root_sha):
        _validate_root(child_root, child_id)
        require_snapshot_source_fence(child_id, child_root, child_engine)
        if root_sha != params["expectedChildRootSha256"] or "connectedExecution" in child_root:
            raise ValueError("The original temporary side-chat checkpoint changed")
    relative = f".side-context/{seal_sha}.json"
    if _owned_file(child_engine, relative).stat().st_size > 65536 + 48 * brain.config.max_seq_len:
        raise ValueError("Connected Mini side-context seal exceeds the parent context envelope")

    def receipt(root, prior, added, duplicate):
        return {"format": "omni-mini-side-context-return", "version": 1, "brainId": brain.brain_id,
            "childId": child_id, "sealSha256": seal_sha, "previousRootSha256": params["expectedParentRootSha256"],
            "selectedRootSha256": root, "priorTokens": prior, "addedTokens": added, "duplicateTokens": duplicate,
            "parameterStateUnchanged": True, "replayChanged": False}

    with _record(child_engine, relative, policy) as (seal, digest):
        if (digest != seal_sha or set(seal) != {"format", "version", "parentId", "childId", "childRootSha256", "turns"}
                or seal["format"] != "omni-mini-side-context-seal" or type(seal["version"]) is not int or seal["version"] != 1
                or seal["parentId"] != brain.brain_id or seal["childId"] != child_id or seal["childRootSha256"] != root_sha
                or type(seal["turns"]) is not list or not seal["turns"] or len(seal["turns"]) > brain.config.max_seq_len):
            raise ValueError("Connected Mini side-context return needs its original sealed selected side turns")
        with policy.reserve_ram(65536 + 768 * brain.config.max_seq_len, "Connected Mini selected side-context overlay"):
            rows, hashes = [], []
            for row in seal["turns"]:
                _check(cancelled)
                if (type(row) is not dict or set(row) != {"id", "input", "output", "tokens"} or type(row["id"]) is not str
                        or not TURN_ID.fullmatch(row["id"]) or type(row["tokens"]) is not list):
                    raise ValueError("Connected Mini side-context seal contains an invalid original turn")
                actual = finished_turn(brain.tokenizer, row["id"], row["input"], row["output"])
                if actual["tokens"] != row["tokens"]:
                    raise ValueError("Connected Mini side-context seal did not keep complete canonical turns")
                rows.append(actual)
                hashes.extend(sha256(row[key].encode("utf-8")).hexdigest() for key in ("input", "output"))
            _owned_rows(brain.tokenizer, rows, brain.config.max_seq_len)
            reject_source(brain, hashes=hashes, turn_ids=[row["id"] for row in rows])
            before, tokens, activity, duplicate = _plan(brain, child_id, rows)
            prior, added = len(before[0]), len(tokens) - len(before[0])
            if not added:
                return receipt(previous, prior, 0, duplicate)
            if previous != params["expectedParentRootSha256"]:
                raise ValueError("The selected parent Root changed before the original side-context return")
            old_app = validate_application_state(selected.get("applicationState"))
            state_path = engine / _ROOT
            if not state_path.is_dir() or state_path.resolve(strict=True) != state_path:
                raise ValueError("Connected Mini side-context lost its owned application-state directory")
            context = {**before[2], "recentTokenCount": len(tokens), "recentTokenHash": token_hash(tokens), "updatedAt": _iso_now()}
            policy.require_disk(sum(record["bytes"] for record in old_app.values()) + 65536, "Connected Mini selected side-context cohort")
            cohort = state_path / uuid.uuid4().hex
            cohort.mkdir(mode=0o700)
            info = cohort.lstat()
            keep = False
            try:
                app = _stage_conversation(engine, cohort, old_app, brain, before, tokens, activity, context, cancelled)
                next_root = {**selected, "applicationState": app}
                _validate_root(next_root, brain.brain_id)
                encoded = json.dumps(next_root, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
                proposed = sha256(encoded).hexdigest()
                policy.require_disk(len(encoded), "Connected Mini selected side-context Root")
                _check(cancelled)
                mount.require_checkpoint_authority(worker, brain, seal_sha)
                if _current(engine, policy)[1] != previous:
                    raise ValueError("Connected Mini side-context parent changed before its publication")
                try:
                    try:
                        atomic_write_json(engine / "brain.json", next_root)
                    except BaseException:
                        observed = _observed_commit(engine, policy, proposed, previous)
                        if observed is None:
                            raise
                    else:
                        observed = _observed_commit(engine, policy, proposed, previous)
                except MiniConnectedPublicationUncertain:
                    keep, mount.retiring = True, True
                    raise
                if observed is None:
                    raise RuntimeError("Connected Mini side-context Root was not selected")
                keep = True
                try:
                    _fsync_directory(engine)
                except OSError as error:
                    mount.retiring = True
                    raise MiniConnectedPublicationUncertain("Connected Mini side-context Root could not confirm durable selection") from error
                # Only the selected ring changes in the live controller. The
                # next ordinary checkpoint writes this same ring to its store.
                brain.recent_token_context, brain.recent_token_activity, brain.current_context = tokens, activity, context
                mount.root_sha256 = observed.root_sha256
                mount.checkpoint = replace(mount.checkpoint, selected_root=observed.root)
                return receipt(observed.root_sha256, prior, added, duplicate)
            finally:
                if not keep:
                    _retire_directory(cohort, (info.st_dev, info.st_ino))
