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


def _require_local_completion_witnesses(book, target, architecture, keys):
    """Prove local negative receipts before minting inherited tombstones."""
    from .mini_connected_replay_rekey import _job_id, _passive, _sha, _turn

    if not keys:
        return
    if target.connection.execute("SELECT type FROM sqlite_schema WHERE name='mini_connected_conversation_sources'").fetchone() != ("table",):
        raise ValueError("Connected Mini replay completion has no exact adopted conversation evidence")
    found = set()
    with closing(target.connection.execute("""SELECT original_id FROM mini_connected_conversation_sources
            WHERE architecture_sha256=? AND parent_id=? AND kind='message' ORDER BY source_sequence""",
            (architecture, book.owner))) as candidates:
        for (identifier,) in candidates:
            _check(book.cancelled)
            with book.payload("message", identifier) as message:
                if message is None or _passive(message):
                    continue
                role, turn, text = (message.get(field) for field in ("role", "turn_id", "content"))
                if role not in ("human", "brain") or not _turn(turn) or type(text) is not str or not text:
                    continue
                digest = _sha(text)
                key = _job_id(book.owner, turn if role == "human" else turn + ":self", digest)
                if key not in keys:
                    continue
                if any(field in message for field in ("native_audio_input", "nativeAudioInput", "inputProvenance")):
                    raise ValueError("Connected Mini replay completion needs its original local text evidence")
                if not (book.was_accepted(message, turn, digest) if role == "human" else book.was_completed(message, turn)):
                    continue
                if key in found:
                    raise ValueError("Connected Mini replay completion has ambiguous original local evidence")
                found.add(key)
    if found != keys:
        raise ValueError("Connected Mini replay completion lost its exact adopted local evidence")


def _replay_proof(value, training_steps):
    from .mini_connected_replay_rekey import _canonical
    from .mini_connected_inherited_replay import checked_mini_replay_app_source

    pending = value["pending"] if value else ()
    app_owners = sorted({source["sourceBrainId"] for job in pending
                         if (source := checked_mini_replay_app_source(job)) is not None})
    return {"trainingSteps": training_steps, "pending": len(pending),
            "sha256": sha256(_canonical(value).encode()).hexdigest(),
            **({"appSourceOwners": app_owners} if app_owners else {})}


def checked_solo_pending_replay(root):
    """Retain the committed text cursor and pass count with the solo leaf."""
    from .mini_connected_replay_afterimage import require_solo_replay_afterimage
    from .mini_connected_replay_rekey import _request_jobs
    from .online_replay import initial_replay_cursor, validate_replay_cursor

    pending = root.get("pending_chat_slow_learning")
    if type(pending) is not list:
        raise ValueError("Mixed Mini Merge needs its original saved solo replay queue")
    if not pending:
        return None
    owner = root["brain_id"]
    queue = {**_idle_queue(owner, root["counters"]["training_steps"]), "pending": pending,
             "completed": root.get("completed_chat_slow_learning", [])}
    _request_jobs(owner, queue)
    streak, patience = root.get("novelty_streak", 0), root["config"].get("growth_patience")
    if type(streak) is not int or type(patience) is not int or not 0 <= streak < patience:
        raise ValueError("Mixed Mini Merge solo replay lost its original growth frontier")
    for job in pending:
        cursor = validate_replay_cursor(job["replayCursor"])
        progressed = cursor != initial_replay_cursor() or job["completedReplayPasses"] > 0
        # Both consumers use replay_window with a one-token overlap. This
        # position carries no hidden state, and the selected leaf already
        # includes earlier committed windows. Never restart a started pass.
        if (job["evidenceRole"] not in {"human", "brain", "mcp-app"}
                or job["replayCursor"] != cursor or cursor["phase"] == "done"
                or progressed and "lastProgressAt" not in job
                or job["candidateCheckpoint"] != "last-atomic-neural-generation"):
            raise ValueError("Mixed Mini Merge needs solo replay with an exact saved text frontier")
        require_solo_replay_afterimage(root, job)
    return queue


def _require_replay_pinned_dialogue(ledger, descriptor, jobs, extent, policy, lifecycle_episodes, *, allow_new_inactive=False):
    from .mini_connected_controller_state import capture_mini_connected_controller_state
    from .mini_connected_replay_afterimage import PIN_STATE, inherited_replay_afterimage_reference
    from .mini_connected_sources import _unique_json
    from .recent_token_activity import RecentTokenActivity
    from .tokenizer import ByteTokenizer

    pins = [(job, ref) for job in jobs if (ref := inherited_replay_afterimage_reference(job, descriptor)) is not None]
    if not pins:
        return
    selected = capture_mini_connected_controller_state(ledger.connection, ledger.brain_id, policy, extent)
    if selected is None or type(lifecycle_episodes) is not dict:
        raise ValueError("Connected Mini replay lost its complete selected lifecycle or afterimage dialogue")
    data, activity = selected.row[3:5]
    with policy.reserve_ram(_WINDOW + 12 * (len(data) + len(activity)), "Connected Mini replay pin dialogue proof"):
        tokens = list(struct.unpack(f"<{len(data) // 2}H", data))
        raw = json.loads(activity, object_pairs_hook=_unique_json)
        fitted = RecentTokenActivity.from_state(raw, tokens, human_id=ByteTokenizer.human_id)
        if fitted.metadata(tokens) != raw:
            raise ValueError("Connected Mini replay pin needs exact selected dialogue metadata")
        retained = {(span.get("lifecycleScope"), span["afterimageId"]) for span in fitted.spans}
        for job, (scope, episode) in pins:
            in_ring = (scope, episode) in retained
            in_lifecycle = episode in lifecycle_episodes.get(scope, ())
            if (in_ring and not in_lifecycle
                    or in_lifecycle and not in_ring and job["evidenceRole"] != "brain"):
                raise ValueError("Connected Mini replay pin has only one of its selected dialogue or lifecycle bindings")
            if not in_ring and allow_new_inactive:
                job[PIN_STATE] = "inactive"
            if (job.get(PIN_STATE) == "inactive") == in_ring:
                raise ValueError("Connected Mini replay pin activity differs from its exact selected lifecycle and dialogue")


def stage_nested_mini_replay_queue(destination, plan, parents, expected_training_steps, *, policy, cancelled=None,
                                  lifecycle_episodes=None):
    """Transfer only exact selected text work, with separate old group authority."""
    from .mini_connected_application import _STAGE
    from .mini_connected_application_state import _open_completed_turn_image
    from .mini_connected_inherited_replay import FIELD, checked_inherited_queue, inherited_job_id, require_inherited_replay_message, require_inherited_text_job
    from .mini_connected_layout import validate_mini_connected_architecture
    from .mini_connected_replay_afterimage import PIN_STATE, require_solo_replay_afterimage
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
    witnessed_local = False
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

    class _SoloAdoptedBook(_AdoptedBook):
        def set_selected_root(self, root):
            from .brain import AdaptiveBrain

            self.receipts = AdaptiveBrain._validated_completed_chat_turns(root["completed_chat_turns"])
            self.accepted = root["accepted_chat_inputs"]
            self.inferences = root["counters"]["inference_count"]

        def _proves_turn(self, turn, message_id, role, digest=None):
            from .chat_self_wait import validate_self_wait_turn
            from .chat_steering import validate_no_reply_turn
            from .native_audio_chat import observed_input_sha256
            from .mini_connected_replay_rekey import _passive

            field = "humanMessageId" if role == "human" else "brainMessageId"
            receipts = [receipt for receipt in self.receipts if receipt["turnId"] == turn and receipt[field] == message_id
                        and (digest is None or receipt["inputSha256"] == digest)]
            if len(receipts) != 1:
                return False
            receipt, = receipts
            provenance = receipt.get("inputProvenance")
            has_audio = "nativeAudioInput" in receipt
            audio = receipt.get("nativeAudioInput")
            # Audio input itself is not a portable text replay. Its already
            # committed text reply is a separate self job with its own hash.
            if (has_audio and (role != "brain" or audio is None or provenance is not None)
                    or receipt["inferenceCount"] > self.inferences
                    or not any(all(item.get(key) == receipt[key] for key in ("turnId", "inputSha256", "humanMessageId"))
                        and item.get("committed") is True and type(item.get("afterimageId")) is str
                        and ("nativeAudioInput" in item) == has_audio and item.get("nativeAudioInput") == audio
                        and item.get("inputProvenance") == provenance
                        for item in self.accepted)):
                return False
            with self.payload("message", receipt["humanMessageId"]) as human, \
                    self.payload("message", receipt["brainMessageId"]) as reply, self.payload("trace", receipt["traceId"]) as trace:
                if any(value is None or _passive(value) or value.get("turn_id") != turn for value in (human, reply, trace)):
                    return False
                validate_no_reply_turn(human, reply, trace, receipt)
                validate_self_wait_turn(reply, trace, receipt)
                return (human.get("role") == "human" and reply.get("role") == "brain"
                        and human.get("input_accepted_before_reply") is True
                        and ("native_audio_input" in human) == has_audio and human.get("native_audio_input") == audio
                        and human.get("input_provenance") == provenance
                        and observed_input_sha256(human) == trace.get("input_sha256") == receipt["inputSha256"]
                        and trace.get("parameter_checksum_after") == receipt["parameterChecksumAfter"])

        def was_accepted(self, message, turn, digest):
            return self._proves_turn(turn, message["id"], "human", digest)

        def was_completed(self, message, turn):
            return self._proves_turn(turn, message["id"], "brain")

    with ExitStack() as held:
        for parent in plan.parents:
            _check(cancelled)
            source = Path(parents[parent.brain_id])
            if (source.resolve(strict=True) != source or source.name != "engine" or source.parent.name != parent.brain_id
                    or next_db.is_relative_to(source.parent)):
                raise ValueError("Connected Mini inherited replay source is not its exact frozen parent")
            if parent.solo is not None:
                with _record(source, "brain.json", policy) as (root, stamp):
                    if stamp != parent.root_sha256 or root != parent.selected_root:
                        raise ValueError("Mixed Mini Merge changed its quiet solo replay owner")
                    require_snapshot_source_fence(parent.brain_id, root, source, policy=policy)
                    count += root["counters"]["training_steps"]
                    queue = checked_solo_pending_replay(root)
                    if queue is not None:
                        if not allowed or _has_source_exclusions(destination.connection):
                            raise ValueError("Mixed Mini solo replay requires grouped source exclusions")
                        owner = parent.brain_id
                        held.enter_context(policy.reserve_ram(_WINDOW + 8 * len(_canonical(queue).encode()),
                            "Connected Mini retained solo replay candidate"))
                        with _held_image(source, parent.application_state["conversation"]) as image:
                            _stream(image, policy, cancelled)
                            _role(image, "conversation", owner, policy, cancelled)
                            with policy.reserve_ram(2 * 1024 * 1024, "Connected Mini original solo replay evidence"), \
                                    closing(sqlite3.connect(image.path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
                                db.executescript("PRAGMA query_only=ON; PRAGMA trusted_schema=OFF; PRAGMA cache_size=-256; PRAGMA mmap_size=0;")
                                ledger = NeuralConversationLedger.__new__(NeuralConversationLedger)
                                ledger.brain_id, ledger.path, ledger.connection = owner, image.path, db
                                if ledger.summary() != root["conversation"]:
                                    raise ValueError("Mixed Mini original solo replay ledger differs from its selected head")
                                book = _SoloAdoptedBook(ledger, image.bytes, policy, cancelled, 1)
                                book.set_selected_root(root)
                                if queue["completed"]:
                                    _require_local_completion_witnesses(book, destination, architecture, set(queue["completed"]))
                                streaks[owner] = root.get("novelty_streak", 0)
                                for old_key in queue["completed"]:
                                    original = {"sourceGraphId": owner, "sourceRootSha256": stamp, "sourceJobId": old_key}
                                    key = inherited_job_id(target, original)
                                    if key in completed:
                                        raise ValueError("Mixed Mini inherited replay has duplicate original tombstones")
                                    completed[key] = original
                                pin_states = {job["jobId"]: require_solo_replay_afterimage(root, job) for job in queue["pending"]}
                                if "inactive" in pin_states.values():
                                    from .mini_connected_lifecycle_source import read_mini_connected_lifecycle_source

                                    # Absence is authoritative only after the entire native
                                    # F32 role and full original ring are authenticated.
                                    with read_mini_connected_lifecycle_source(source, owner, stamp, root["config"]["d_model"],
                                            policy=policy, cancelled=cancelled):
                                        pass
                                for job in queue["pending"]:
                                    _check(cancelled)
                                    mapped, origin = _source_job(ledger, book, None, job, owner, stamp, destination, architecture, policy)
                                    inactive = {PIN_STATE: "inactive"} if pin_states[job["jobId"]] == "inactive" else {}
                                    value["pending"].append({**job, **inactive, "jobId": inherited_job_id(target, origin),
                                        "humanMessageId": mapped, FIELD: origin})
                        require_snapshot_source_fence(owner, root, source, policy=policy)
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
                        book = _AdoptedBook(ledger, extent, policy, cancelled, parent.region_count)
                        local_completions = set(queue["completed"]) - prior["completed"].keys()
                        if local_completions:
                            if not allowed or _has_source_exclusions(destination.connection):
                                raise ValueError("Connected Mini replay completion requires grouped source exclusions")
                            _require_local_completion_witnesses(book, destination, architecture, local_completions)
                            witnessed_local = True
                        # The list, not the canonically key-sorted map, owns FIFO order.
                        for old_key in queue["completed"]:
                            original = prior["completed"].get(old_key)
                            if original is None:
                                original = {"sourceGraphId": parent.brain_id, "sourceRootSha256": stamp, "sourceJobId": old_key}
                                streaks.setdefault(parent.brain_id, (root.get("expertGrowth") or {}).get("noveltyStreak", 0))
                            key = inherited_job_id(target, original)
                            if key in completed:
                                raise ValueError("Connected Mini inherited replay has duplicate original tombstones")
                            completed[key] = original
                        if queue["pending"] and not allowed:
                            raise ValueError("Connected Mini inherited replay requires grouped source exclusions before continuing pending work")
                        pending = [dict(job) for job in queue["pending"]]
                        _require_replay_pinned_dialogue(ledger, descriptor, pending, extent, policy, lifecycle_episodes,
                            allow_new_inactive=True)
                        for job in pending:
                            _check(cancelled)
                            mapped, origin = _source_job(ledger, book, descriptor, job, parent.brain_id, stamp, destination, architecture, policy)
                            if FIELD not in job:
                                streaks.setdefault(parent.brain_id, (root.get("expertGrowth") or {}).get("noveltyStreak", 0))
                            value["pending"].append({**job, "jobId": inherited_job_id(target, origin), "humanMessageId": mapped, FIELD: origin})
                require_snapshot_source_fence(parent.brain_id, root, source, policy=policy)
        if count != expected_training_steps:
            raise ValueError("Connected Mini inherited replay changed its original training count")
        if (value["pending"] or witnessed_local) and (not _allow_live_payload(plan, policy) or _has_source_exclusions(destination.connection)):
            raise ValueError("Connected Mini inherited replay requires grouped source exclusions before selecting witnessed work")
        if streaks:
            value.update(version=2, completed=list(completed), **{FIELD: {"streaks": streaks, "completed": completed}})
        _request_jobs(target, value, plan.architecture)
        for job in value["pending"]:
            message = require_inherited_replay_message(destination, plan.architecture, job, job[FIELD], policy=policy)
            require_inherited_text_job(message, job)
        if any(job["afterimageId"] for job in value["pending"]):
            db = destination.connection
            # The private SQLite writer may not have checkpointed its pages
            # to the main file yet. Bound by its current main schema extent.
            extent = db.execute("PRAGMA main.page_count").fetchone()[0] * db.execute("PRAGMA main.page_size").fetchone()[0]
            _require_replay_pinned_dialogue(destination, plan.architecture, value["pending"], extent, policy, lifecycle_episodes)
        if not streaks and not count:
            value = None
        _check(cancelled)
        _write_nested_queue(destination, target, value, policy)
        return _replay_proof(value, count)


def verify_nested_mini_replay_queue(engine, descriptor, receipt, expected, *, policy, cancelled=None,
                                   lifecycle_episodes=None):
    from .mini_connected_application_state import _process_image
    from .mini_connected_inherited_replay import FIELD, checked_inherited_queue, require_inherited_replay_message, require_inherited_text_job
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
                    _require_replay_pinned_dialogue(ledger, descriptor, value["pending"], receipt["bytes"], policy, lifecycle_episodes)
                    completed = checked_inherited_queue(value, descriptor, owner)["completed"]
                    return frozenset(origin["sourceGraphId"] for origin in completed.values())
                return frozenset()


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
