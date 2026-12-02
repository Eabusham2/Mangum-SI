"""Admit bounded native latent replay in its original group feature coordinates."""
from contextlib import ExitStack, closing, contextmanager
from functools import cache
from hashlib import sha256
import json
import math
from pathlib import Path
import sqlite3
import struct
from types import SimpleNamespace

from .conversation_ledger import NeuralConversationLedger
from .mini_connected_application_rebind import _held_image, _role, _stream
from .mini_connected_application_state import _assert_database_role
from .mini_connected_layout import is_mini_connected_digest, is_mini_connected_id
from .mini_connected_merge_sources import MiniConnectedFlattenedPlan
from .mini_connected_sources import _check, _record
from .offload import DurableReplayBuffer, ResourcePolicy
from .unlearning_fence import read_source_fence, require_snapshot_source_fence


_DTYPE = "torch.float32"
_WINDOW = 65536


def _idle_queue(owner, training_steps):
    if not is_mini_connected_id(owner) or type(training_steps) is not int or not 0 <= training_steps < (1 << 53):
        raise ValueError("Connected Mini nested training counter exceeds its exact native range")
    return {"version": 1, "brainId": owner, "pending": [], "completed": [], "trainingSteps": training_steps}


def stage_nested_mini_training_counter(destination, owner, training_steps, *, policy):
    """Retain completed training count, not permission to run another owner's job."""
    value = _idle_queue(owner, training_steps)
    _write_nested_queue(destination, owner, value if training_steps else None, policy)


def _write_nested_queue(destination, owner, value, policy):
    from .mini_connected_replay_queue import _DDL, _table_exists
    from .mini_connected_replay_rekey import _canonical

    if type(destination) is not NeuralConversationLedger or destination.brain_id != owner or type(policy) is not ResourcePolicy:
        raise ValueError("Connected Mini nested training counter needs its original private destination")
    db = destination.connection
    _assert_database_role(db, "conversation", owner)
    if db.in_transaction or _table_exists(db):
        raise ValueError("Connected Mini nested training counter needs a fresh local queue")
    if value is not None:
        payload = _canonical(value)
        policy.require_disk(_WINDOW + 3 * len(payload), "Connected Mini nested training counter publication")
        with db:
            db.execute("BEGIN IMMEDIATE")
            db.execute(_DDL)
            db.execute("INSERT INTO mini_connected_replay_queue VALUES(1,?)", (payload,))


def verify_nested_mini_training_counter(engine, owner, receipt, expected, *, policy, cancelled=None):
    from .mini_connected_replay_rekey import _queue

    value = _idle_queue(owner, expected)
    with _held_image(engine, receipt) as image:
        _stream(image, policy, cancelled)
        _role(image, "conversation", owner, policy, cancelled)
        with policy.reserve_ram(2 * 1024 * 1024, "Connected Mini nested training counter reader"), \
                closing(sqlite3.connect(image.path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
            db.executescript("PRAGMA query_only=ON; PRAGMA trusted_schema=OFF; PRAGMA cache_size=-256; PRAGMA mmap_size=0;")
            with _queue(SimpleNamespace(connection=db), receipt["bytes"], policy) as selected:
                if selected != (value if expected else None):
                    raise ValueError("Connected Mini selected application changed its exact nested training counter")


def _has_source_exclusions(db):
    return any(db.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone() is not None for table in (
        "unlearning_redactions", "unlearning_selections", "unlearning_learning_exclusions"))


def _adopted_replay_evidence(ledger, target, architecture, kind, identifier):
    # Resolve the adopted identity without opening any redacted or excluded
    # payload. Adoption also filters matching source hashes across parents.
    row = ledger.connection.execute("""SELECT sequence,payload_sha256,row_sha256 FROM entries e
        WHERE entry_key=? AND kind=?
        AND NOT EXISTS(SELECT 1 FROM unlearning_redactions r WHERE r.entry_key=e.entry_key)
        AND NOT EXISTS(SELECT 1 FROM unlearning_learning_exclusions x WHERE x.entry_key=e.entry_key)""",
        (kind + ":" + identifier, kind)).fetchone()
    if row is None:
        return None
    sequence, payload, chain = row
    mapping = target.connection.execute("""SELECT target_id FROM mini_connected_conversation_sources
        WHERE architecture_sha256=? AND parent_id=? AND source_sequence=? AND original_id=? AND kind=?
        AND source_payload_sha256=? AND source_row_sha256=?""",
        (architecture, ledger.brain_id, sequence, identifier, kind, payload, chain)).fetchone()
    return (*mapping, sequence, payload, chain) if mapping is not None else None


def _source_job(ledger, book, descriptor, job, owner, root_sha, target, architecture, policy):
    from .mini_connected_inherited_replay import FIELD, completed_inherited_origin, require_inherited_replay_message, require_inherited_text_job
    from .mini_connected_replay_rekey import _passive

    admitted = _adopted_replay_evidence(ledger, target, architecture, "message", job["humanMessageId"])
    if admitted is None:
        raise ValueError("Connected Mini inherited replay source was excluded or not adopted into the selected target history")
    mapped, sequence, payload, chain = admitted
    if FIELD in job:
        original = completed_inherited_origin(job)
        message = require_inherited_replay_message(ledger, descriptor, job, job[FIELD], policy=policy)
        require_inherited_text_job(message, job)
    else:
        original = {"sourceGraphId": owner, "sourceRootSha256": root_sha, "sourceJobId": job["jobId"]}
        with book.payload("message", job["humanMessageId"]) as message:
            turn = require_inherited_text_job(message, job)
            # Reviewed App text uses the accepted human transport row; its
            # attribution must match that original receipt, not a new frontier.
            proven = (not _passive(message) and (book.was_accepted(message, turn, job["inputSha256"])
                      if message["role"] == "human" else book.was_completed(message, turn)))
            if not proven:
                raise ValueError("Connected Mini inherited replay lost its exact accepted original turn")
    return mapped, {**original, "evidenceParentId": owner, "sourceSequence": sequence,
        "sourcePayloadSha256": payload, "sourceRowSha256": chain}


def _replay_proof(value, training_steps):
    from .mini_connected_replay_rekey import _canonical

    return {"trainingSteps": training_steps, "pending": len(value["pending"]) if value else 0,
            "sha256": sha256(_canonical(value).encode()).hexdigest()}


def stage_nested_mini_replay_queue(destination, plan, parents, expected_training_steps, *, policy, cancelled=None):
    """Transfer only exact selected text work, with separate old group authority."""
    from .mini_connected_application import _STAGE
    from .mini_connected_application_state import _open_completed_turn_image
    from .mini_connected_inherited_replay import FIELD, checked_inherited_queue, inherited_job_id, require_inherited_replay_message, require_inherited_text_job
    from .mini_connected_layout import validate_mini_connected_architecture
    from .mini_connected_replay_rekey import _Book, _canonical, _queue, _request_jobs
    from .mini_connected_sources import _MANIFEST

    if (type(plan) is not MiniConnectedFlattenedPlan or type(destination) is not NeuralConversationLedger
            or destination.brain_id != plan.architecture["graphId"] or type(policy) is not ResourcePolicy or type(parents) is not dict
            or set(parents) != {parent.brain_id for parent in plan.parents}):
        raise ValueError("Connected Mini inherited replay needs its original private destination and frozen parent groups")
    target, count = destination.brain_id, 0
    architecture = plan.architecture["sha256"]
    value = _idle_queue(target, expected_training_steps)
    streaks, completed = {}, {}
    allowed = _allow_live_payload(plan, policy)
    next_db = Path(destination.connection.execute("PRAGMA database_list").fetchone()[2]).resolve(strict=True)
    if destination.path.resolve(strict=True) != next_db or destination.path.is_symlink() or destination.connection.in_transaction:
        raise ValueError("Connected Mini inherited replay lost its exact private conversation destination")

    class _AdoptedBook(_Book):
        @contextmanager
        def payload(self, kind, identifier):
            _check(self.cancelled)
            # A job's accepted/completed receipt and all supporting rows must
            # pass the same original-source eligibility as the replay text.
            if _adopted_replay_evidence(self.ledger, destination, architecture, kind, identifier) is None:
                yield None
                return
            with super().payload(kind, identifier) as value:
                yield value

    with ExitStack() as held:
        for parent in plan.parents:
            _check(cancelled)
            source = Path(parents[parent.brain_id])
            if (source.resolve(strict=True) != source or source.name != "engine" or source.parent.name != parent.brain_id
                    or next_db.is_relative_to(source.parent)):
                raise ValueError("Connected Mini inherited replay source is not its exact frozen parent")
            if parent.solo is not None:
                with _record(source, "brain.json", policy) as (root, stamp):
                    if stamp != parent.root_sha256 or root != parent.selected_root or root.get("pending_chat_slow_learning") != []:
                        raise ValueError("Mixed Mini Merge changed its quiet solo replay owner")
                    require_snapshot_source_fence(parent.brain_id, root, source, policy=policy)
                    count += root["counters"]["training_steps"]
                continue
            with _record(source, "brain.json", policy) as (root, stamp), _record(source / _STAGE, _MANIFEST, policy) as (saved, _):
                if stamp != parent.root_sha256 or root != parent.selected_root or "connectedExecution" in root:
                    raise ValueError("Connected Mini inherited replay source changed its quiet selected Root")
                descriptor = validate_mini_connected_architecture(saved)
                if descriptor["graphId"] != parent.brain_id or descriptor["sha256"] != parent.architecture_sha256:
                    raise ValueError("Connected Mini inherited replay changed its original source architecture")
                require_snapshot_source_fence(parent.brain_id, root, source, policy=policy)
                with _open_completed_turn_image(source, parent.brain_id, root, policy, cancelled) as (ledger, extent):
                    with _queue(ledger, extent, policy) as queue:
                        if queue is None:
                            continue
                        _request_jobs(parent.brain_id, queue, descriptor)
                        prior = checked_inherited_queue(queue, descriptor, parent.brain_id)
                        count += queue.get("trainingSteps", 0)
                        held.enter_context(policy.reserve_ram(_WINDOW + 8 * len(_canonical(queue).encode()), "Connected Mini retained replay queue candidate"))
                        if streaks.keys() & prior["streaks"].keys():
                            raise ValueError("Connected Mini inherited replay groups share an original novelty scope")
                        streaks.update(prior["streaks"])
                        # The list, not the canonically key-sorted map, owns FIFO order.
                        for old_key in queue["completed"]:
                            original = prior["completed"].get(old_key)
                            if original is None:
                                continue
                            key = inherited_job_id(target, original)
                            if key in completed:
                                raise ValueError("Connected Mini inherited replay has duplicate original tombstones")
                            completed[key] = original
                        if queue["pending"] and not allowed:
                            raise ValueError("Connected Mini inherited replay requires grouped source exclusions before continuing pending work")
                        book = _AdoptedBook(ledger, extent, policy, cancelled, parent.region_count)
                        for job in queue["pending"]:
                            _check(cancelled)
                            mapped, origin = _source_job(ledger, book, descriptor, job, parent.brain_id, stamp, destination, architecture, policy)
                            if FIELD not in job:
                                streaks.setdefault(parent.brain_id, (root.get("expertGrowth") or {}).get("noveltyStreak", 0))
                            value["pending"].append({**job, "jobId": inherited_job_id(target, origin), "humanMessageId": mapped, FIELD: origin})
                require_snapshot_source_fence(parent.brain_id, root, source, policy=policy)
        if count != expected_training_steps:
            raise ValueError("Connected Mini inherited replay changed its original training count")
        if value["pending"] and (not _allow_live_payload(plan, policy) or _has_source_exclusions(destination.connection)):
            raise ValueError("Connected Mini inherited replay requires grouped source exclusions before continuing pending work")
        if streaks:
            value.update(version=2, completed=list(completed), **{FIELD: {"streaks": streaks, "completed": completed}})
        _request_jobs(target, value, plan.architecture)
        for job in value["pending"]:
            message = require_inherited_replay_message(destination, plan.architecture, job, job[FIELD], policy=policy)
            require_inherited_text_job(message, job)
        if not streaks and not count:
            value = None
        _check(cancelled)
        _write_nested_queue(destination, target, value, policy)
        return _replay_proof(value, count)


def verify_nested_mini_replay_queue(engine, descriptor, receipt, expected, *, policy, cancelled=None):
    from .mini_connected_application_state import _process_image
    from .mini_connected_inherited_replay import FIELD, require_inherited_replay_message, require_inherited_text_job
    from .mini_connected_replay_rekey import _queue, _request_jobs

    owner = descriptor["graphId"]
    with _held_image(engine, receipt) as image:
        _process_image(engine, "conversation", receipt, policy, cancelled)
        with policy.reserve_ram(2 * 1024 * 1024, "Connected Mini inherited replay selected receipt"), \
                closing(sqlite3.connect(image.path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
            db.executescript("PRAGMA query_only=ON; PRAGMA trusted_schema=OFF; PRAGMA cache_size=-256; PRAGMA mmap_size=0;")
            ledger = NeuralConversationLedger.__new__(NeuralConversationLedger)
            ledger.brain_id, ledger.path, ledger.connection = owner, image.path, db
            with _queue(ledger, image.bytes, policy) as value:
                count = value.get("trainingSteps", 0) if value else 0
                if _replay_proof(value, count) != expected:
                    raise ValueError("Connected Mini selected application changed its exact inherited replay queue")
                if value is not None:
                    _request_jobs(owner, value, descriptor)
                    for job in value["pending"]:
                        message = require_inherited_replay_message(ledger, descriptor, job, job[FIELD], policy=policy)
                        require_inherited_text_job(message, job)


def _seal(width, payload):
    digest = sha256(f"{_DTYPE}\0{json.dumps([width])}\0".encode("ascii"))
    digest.update(payload)
    return digest.hexdigest()


def _checked_rows(engine, owner, receipt, width, policy, cancelled, *, allow_payload=None):
    with _held_image(engine, receipt) as image:
        _stream(image, policy, cancelled)
        _role(image, "replay", owner, policy, cancelled)
        with policy.reserve_ram(2 * 1024 * 1024, "Connected Mini latent replay reader"), \
                closing(sqlite3.connect(image.path.as_uri() + "?mode=ro&immutable=1", uri=True)) as source:
            source.executescript("PRAGMA query_only=ON; PRAGMA trusted_schema=OFF; PRAGMA cache_size=-256; PRAGMA mmap_size=0;")
            yield from _replay_rows(source, width, policy, cancelled, allow_payload=allow_payload)


def _replay_rows(db, width, policy, cancelled, *, allow_payload=None):
    if type(width) is not int or width < 1:
        raise ValueError("Connected Mini replay needs its original feature width")
    shape, extent = json.dumps([width]), width * 4
    prior = 0
    rows = db.execute("SELECT sequence, created_at, sha256, dtype, shape_json, length(payload) FROM replay ORDER BY sequence")
    for sequence, created, digest, dtype, geometry, length in rows:
        _check(cancelled)
        if allow_payload is not None and not allow_payload():
            raise ValueError("Connected Mini nested Merge requires grouped latent replay exclusions before adopting this retained replay")
        if (type(sequence) is not int or sequence <= prior or type(created) not in (float, int) or not math.isfinite(created)
                or not is_mini_connected_digest(digest) or dtype != _DTYPE or geometry != shape or length != extent):
            raise ValueError("Connected Mini nested Merge cannot adopt replay outside its exact original F32 feature group")
        prior = sequence
        with policy.reserve_ram(4 * extent + _WINDOW, "Connected Mini exact original latent replay row"):
            actual = db.execute("SELECT payload FROM replay WHERE sequence=?", (sequence,)).fetchone()
            payload = actual[0] if actual else None
            if (type(payload) is not bytes or len(payload) != extent or _seal(width, payload) != digest
                    or any(not math.isfinite(value[0]) for value in struct.iter_unpack("<f", payload))):
                raise ValueError("Connected Mini inherited latent replay row differs from its exact original checksum")
            yield sequence, created, digest, payload


def _proof_add(digest, sequence, created, checksum):
    digest.update(f"{sequence}\0{float(created).hex()}\0{checksum}\n".encode("ascii"))


def _allow_live_payload(plan, policy):
    # Latent rows do not identify their original source text or action. A
    # local exclusion may therefore affect an untraceable prefix or another
    # parent's equivalent latent. Keep all those images dormant until there
    # is an authenticated grouped replay cutoff; do not read their data.
    declarations = {item.brain_id: item.selected_root.get("unlearningSourceFence") for item in plan.parents}
    for group in plan.architecture.get("inheritedModalitySelectors", ()):
        declarations.setdefault(group["sourceGraphId"], None)
    for entry in plan.regions:
        declarations.setdefault(entry.ancestor["sourceId"], None)
    return not any(read_source_fence(owner, marker=marker, policy=policy) is not None for owner, marker in declarations.items())


def nested_mini_opaque_payload_guard(plan, parents, policy, cancelled):
    """Check all frozen local policies once, before staging the first opaque vector."""
    @cache
    def allowed():
        if not _allow_live_payload(plan, policy):
            return False
        for group in plan.parents:
            _check(cancelled)
            engine = Path(parents[group.brain_id])
            if engine.resolve(strict=True) != engine or engine.name != "engine" or engine.parent.name != group.brain_id:
                raise ValueError("Connected Mini opaque admission needs the exact frozen parent")
            with _held_image(engine, group.application_state["conversation"]) as image:
                _stream(image, policy, cancelled)
                with policy.reserve_ram(2 * 1024 * 1024, "Connected Mini grouped opaque source policy"), \
                        closing(sqlite3.connect(image.path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
                    db.executescript("PRAGMA query_only=ON; PRAGMA trusted_schema=OFF; PRAGMA cache_size=-256; PRAGMA mmap_size=0;")
                    _assert_database_role(db, "conversation", group.brain_id)
                    for table in ("unlearning_redactions", "unlearning_selections", "unlearning_learning_exclusions"):
                        if db.execute("SELECT type FROM sqlite_schema WHERE name=?", (table,)).fetchone() != ("table",):
                            raise ValueError("Connected Mini opaque source exclusion schema differs")
                        if db.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone() is not None:
                            return False
        return True
    return allowed


def require_nested_mini_latent_replay_inputs(plan, parents, *, policy, cancelled=None):
    widths = [region.ancestor["dModel"] for region in plan.regions]
    allowed = nested_mini_opaque_payload_guard(plan, parents, policy, cancelled)
    for group in plan.parents:
        width = sum(widths[group.first_region:group.first_region + group.region_count])
        for _ in _checked_rows(parents[group.brain_id], group.brain_id, group.application_state["replay"], width, policy, cancelled,
                allow_payload=allowed):
            pass


def adopt_nested_mini_latent_replay(destination, plan, parents, *, policy, cancelled=None):
    """Zero-extend each selected vector, preserving its feature bits and age.

    The app owner is new, but original data never enters another parent's
    feature block. No queued training job or host action is dispatched.
    """
    if (type(destination) is not DurableReplayBuffer or destination.policy is not policy or destination.read_only
            or type(policy) is not ResourcePolicy or type(plan) is not MiniConnectedFlattenedPlan
            or type(parents) is not dict or set(parents) != {group.brain_id for group in plan.parents}):
        raise ValueError("Connected Mini latent replay needs its exact private grouped target and original sources")
    closure = destination.path.resolve(strict=True)
    for owner, value in parents.items():
        source = Path(value)
        if source.resolve(strict=True) != source or source.name != "engine" or source.parent.name != owner or closure.is_relative_to(source.parent):
            raise ValueError("Connected Mini latent replay source is not its exact frozen parent")
    widths = [region.ancestor["dModel"] for region in plan.regions]
    width = sum(widths)
    allowed = nested_mini_opaque_payload_guard(plan, parents, policy, cancelled)
    census, count = sha256(), 0
    with closing(destination._connect()) as target:
        target.execute("BEGIN IMMEDIATE")
        try:
            if target.execute("SELECT 1 FROM replay LIMIT 1").fetchone() or target.execute("SELECT 1 FROM sqlite_sequence WHERE name='replay'").fetchone():
                raise ValueError("Connected Mini latent replay requires its empty private genesis store")
            for group in plan.parents:
                engine = Path(parents[group.brain_id])
                start, stop = group.first_region, group.first_region + group.region_count
                left, right = sum(widths[:start]), sum(widths[stop:])
                original_width = width - left - right
                with _record(engine, "brain.json", policy) as (root, digest):
                    if digest != group.root_sha256 or root != group.selected_root:
                        raise ValueError("Connected Mini latent replay source changed its exact selected Root")
                    require_snapshot_source_fence(group.brain_id, root, engine, policy=policy)
                    for _sequence, created, _digest, payload in _checked_rows(engine, group.brain_id, group.application_state["replay"],
                            original_width, policy, cancelled, allow_payload=allowed):
                        reserve = max(_WINDOW, 3 * width * 4)
                        policy.require_disk(reserve, "Connected Mini remapped private latent replay")
                        with policy.reserve_ram(_WINDOW + 16 * width, "Connected Mini region-scoped latent replay vector"):
                            exact = bytes(left * 4) + payload + bytes(right * 4)
                            checksum = _seal(width, exact)
                            cursor = target.execute("INSERT INTO replay(created_at,sha256,dtype,shape_json,payload) VALUES(?,?,?,?,?)",
                                (created, checksum, _DTYPE, json.dumps([width]), sqlite3.Binary(exact)))
                            count += 1
                            if cursor.lastrowid != count:
                                raise ValueError("Connected Mini nested replay lost a unique new private sequence")
                            _proof_add(census, count, created, checksum)
                    require_snapshot_source_fence(group.brain_id, root, engine, policy=policy)
            _check(cancelled)
            if count and not _allow_live_payload(plan, policy):
                raise ValueError("Connected Mini grouped latent replay source policy changed before selection")
            target.commit()
        except BaseException:
            target.rollback()
            raise
    return {"rows": count, "sha256": census.hexdigest()}


def verify_nested_mini_latent_replay(engine, owner, receipt, width, expected, *, policy, cancelled=None):
    count, census = 0, sha256()
    for sequence, created, checksum, _payload in _checked_rows(engine, owner, receipt, width, policy, cancelled):
        count += 1
        if sequence != count:
            raise ValueError("Connected Mini selected nested replay stage changed its private sequence")
        _proof_add(census, sequence, created, checksum)
    if {"rows": count, "sha256": census.hexdigest()} != expected:
        raise ValueError("Connected Mini selected nested replay stage changed its exact projected rows")
