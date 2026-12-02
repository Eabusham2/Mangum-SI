"""The original chat-learning queue in the Root-selected format-9 SQLite image."""

from hashlib import sha256
from copy import deepcopy
import json
import math

from .mini_connected_layout import is_mini_connected_digest
from .mini_connected_inherited_replay import (FIELD as _INHERITED, append_mini_replay_completion, checked_inherited_queue,
    completed_inherited_origin, empty_inherited_replay, inherited_scope_settings, require_inherited_job_identity,
    require_inherited_replay_message, require_inherited_text_job, require_mini_replay_completion_capacity)
from .native_audio_chat import observed_input_sha256
from .online_replay import initial_replay_cursor, replay_window, validate_replay_cursor
from .unlearning_fence import reject_source


_TABLE = "mini_connected_replay_queue"
_DDL = "CREATE TABLE mini_connected_replay_queue (singleton INTEGER PRIMARY KEY CHECK(singleton=1), payload TEXT NOT NULL)"
_NUMBERS = ("priority", "replayStrength", "retentionScore", "reinforcementDrive", "unfinishedScore", "interference", "fadePressure", "novelty")
_FIELDS = {"format", "formatVersion", "jobId", "turnId", "inputSha256", "humanMessageId", "evidenceRole", "afterimageId",
    "replayCursor", "completedReplayPasses", "queuedAt", "onlineSteps", "retentionEvidence", "retentionReasons",
    "fastEpisodePolicy", "candidateCheckpoint", *_NUMBERS}
_OPTIONAL = {"lastProgressAt", "inputProvenance", "afterimagePinState"}


def _replay_app_source(role, digest, provenance):
    if role == "mcp-app":
        from .app_chat_input import validate_app_input_provenance
        return validate_app_input_provenance(provenance, input_sha256=digest)
    if provenance is not None:
        raise ValueError("Connected Mini non-App replay cannot claim App attribution")
    return None


def _database(brain, stores):
    mount = brain._mini_connected_mount
    mount.require_owner()
    if mount.retiring or mount.application_stores is not stores or brain.conversation is not stores.conversation_ledger:
        raise ValueError("Connected Mini replay queue lost its selected application owner")
    return stores.conversation_ledger.connection


def _table_exists(db):
    found = db.execute("SELECT type,sql FROM sqlite_schema WHERE name=?", (_TABLE,)).fetchone()
    if found is not None and found != ("table", _DDL):
        raise ValueError("Connected Mini replay queue has a different SQLite schema")
    return found is not None


def _validate(brain, value, *, ledger=None):
    from .brain import COMPLETED_CHAT_SLOW_LEARNING

    fields = {"version", "brainId", "pending", "completed"}
    if (type(value) is not dict or not fields <= set(value) <= fields | {"trainingSteps", _INHERITED}
            or value["brainId"] != brain.brain_id
            or type(value["pending"]) is not list or type(value["completed"]) is not list
            or type(value.get("trainingSteps", 0)) is not int or not 0 <= value.get("trainingSteps", 0) <= (1 << 53) - 1
            or not all(is_mini_connected_digest(item) for item in value["completed"])):
        raise ValueError("Connected Mini replay queue has another identity or layout")
    descriptor = brain._mini_connected_cortex._descriptor if value["version"] == 2 else None
    inherited = checked_inherited_queue(value, descriptor, brain.brain_id)
    require_mini_replay_completion_capacity(value["completed"], inherited["completed"], per_scope=COMPLETED_CHAT_SLOW_LEARNING)
    if inherited["streaks"]:
        configs = tuple(region.config for region in brain.decoder.regions)
        if any(streak >= inherited_scope_settings(descriptor, owner, configs).growth_patience
               for owner, streak in inherited["streaks"].items()):
            raise ValueError("Connected Mini replay queue has a stale inherited growth streak")
    ledger = brain.conversation if ledger is None else ledger
    seen = set(value["completed"])
    if len(seen) != len(value["completed"]):
        raise ValueError("Connected Mini replay queue has duplicate completed work")
    for job in value["pending"]:
        if (type(job) is not dict or not _FIELDS <= set(job) <= _FIELDS | _OPTIONAL | {_INHERITED}
                or job["format"] != "omni-chat-slow-learning-job" or type(job["formatVersion"]) is not int or job["formatVersion"] != 1
                or not is_mini_connected_digest(job["jobId"]) or job["jobId"] in seen
                or not is_mini_connected_digest(job["inputSha256"]) or job["evidenceRole"] not in ("human", "brain", "mcp-app")
                or (job["evidenceRole"] == "mcp-app") != ("inputProvenance" in job)
                or "afterimagePinState" in job and _INHERITED not in job
                or type(job["turnId"]) is not str or not 0 < len(job["turnId"]) <= 133 or "\0" in job["turnId"]
                or type(job["humanMessageId"]) is not str or not 0 < len(job["humanMessageId"]) <= 128
                or type(job["onlineSteps"]) is not int or type(job["completedReplayPasses"]) is not int
                or not 0 <= job["completedReplayPasses"] < job["onlineSteps"]
                or any(type(job[name]) not in (int, float) or not math.isfinite(job[name]) for name in _NUMBERS)):
            raise ValueError("Connected Mini replay queue has an invalid original job")
        validate_replay_cursor(job["replayCursor"])
        origin = None if _INHERITED not in job else require_inherited_job_identity(job, inherited, descriptor, brain.brain_id)
        key = (sha256((brain.brain_id + "\0" + job["turnId"] + "\0" + job["inputSha256"] + "\0chat-slow-learning-v1").encode()).hexdigest()
               if origin is None else job["jobId"])
        source = _replay_app_source(job["evidenceRole"], job["inputSha256"], job.get("inputProvenance"))
        role = "human" if source is not None else job["evidenceRole"]
        message = (ledger.payload_by_id("message", job["humanMessageId"], learning=True) if origin is None else
                   require_inherited_replay_message(ledger, descriptor, job, origin, policy=brain.resource_policy))
        if origin is not None:
            require_inherited_text_job(message, job)
        observed_turn = message.get("turn_id") if message is not None else None
        echo_turn = observed_turn + ":self" if isinstance(observed_turn, str) and job["evidenceRole"] == "brain" else observed_turn
        if (job["jobId"] != key or message is None or message.get("role") != role
                or origin is None and ("mergeOriginal" in message or "mergeSource" in message or message.get("historicalOnly") is True)
                or ("input_provenance" in message) != (source is not None)
                or message.get("input_provenance") != source or message.get("native_audio_input") is not None
                or echo_turn != job["turnId"] or observed_input_sha256(message) != job["inputSha256"]):
            raise ValueError("Connected Mini replay job lost its exact observed message")
        hashes = (job["inputSha256"],) + (() if source is None else (source["recordSha256"], source["dataSha256"]))
        reject_source(brain, logical_ids=("message:" + job["humanMessageId"],), hashes=hashes, turn_ids=(observed_turn,))
        seen.add(key)
    return value


def _live_inherited_replay(brain):
    return getattr(brain, "_mini_connected_replay_origins", None) or empty_inherited_replay()


def write_mini_connected_replay_queue(brain, stores):
    db = _database(brain, stores)
    exists = _table_exists(db)
    training_steps = brain.counters["training_steps"]
    inherited = _live_inherited_replay(brain)
    if not exists and not brain.pending_chat_slow_learning and not brain.completed_chat_slow_learning and not training_steps and not inherited["streaks"]:
        return
    size_hint = 65536 + 8192 * len(brain.pending_chat_slow_learning) + 512 * (len(brain.completed_chat_slow_learning) + len(inherited["streaks"]))
    with stores.policy.reserve_ram(size_hint, "Connected Mini replay queue publication"):
        value = _validate(brain, {"version": 2 if inherited["streaks"] else 1, "brainId": brain.brain_id,
            "pending": brain.pending_chat_slow_learning, "completed": brain.completed_chat_slow_learning,
            "trainingSteps": training_steps, **({_INHERITED: inherited} if inherited["streaks"] else {})})
        payload = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        stores.policy.require_disk(3 * len(payload.encode("utf-8")) + 65536, "Connected Mini replay queue")
        with db:
            if not exists:
                db.execute(_DDL)
            db.execute("INSERT INTO mini_connected_replay_queue VALUES(1,?) ON CONFLICT(singleton) DO UPDATE SET payload=excluded.payload", (payload,))


def _read(db, policy):
    if not _table_exists(db):
        return None
    size = db.execute("SELECT length(CAST(payload AS BLOB)) FROM mini_connected_replay_queue WHERE singleton=1").fetchone()
    if size is None or type(size[0]) is not int or size[0] <= 0:
        raise ValueError("Connected Mini selected replay queue has no exact payload")
    with policy.reserve_ram(65536 + 12 * size[0], "Connected Mini replay queue restore"):
        payload, = db.execute("SELECT payload FROM mini_connected_replay_queue WHERE singleton=1").fetchone()
        return json.loads(payload)


def restore_mini_connected_replay_queue(brain, stores):
    """Called only during Load on the freshly verified copy, before Worker registration."""
    payload = _read(_database(brain, stores), stores.policy)
    if payload is not None:
        restored = _validate(brain, payload)
        brain.pending_chat_slow_learning = restored["pending"]
        brain.completed_chat_slow_learning = restored["completed"]
        brain.counters["training_steps"] = restored.get("trainingSteps", 0)
        brain._mini_connected_replay_origins = deepcopy(restored.get(_INHERITED, empty_inherited_replay()))


def consolidate_mini_connected_replay(brain, job_id, cancel_check):
    """Advance one stock cursor using the selected source and original Mini owners."""
    from contextlib import nullcontext
    import torch
    from .brain import ChatGenerationCancelled, COMPLETED_CHAT_SLOW_LEARNING, _iso_now
    from .mini_connected_application_state import _open_selected_completed_turn_ledger
    from .mini_connected_growth import connected_mini_completed_replay_growth
    from .mini_connected_learning import learn_mini_connected_replay_window
    from .offload import NeuralStateResourcePause

    mount = brain._mini_connected_mount
    worker = mount.request.worker
    if "connectedExecution" in mount.checkpoint.selected_root or getattr(brain, "_native_execution_restore_required", False):
        raise ValueError("Connected Mini replay cannot advance while a selected turn is suspended")
    requested = str(job_id or "").strip()
    if requested and not is_mini_connected_digest(requested):
        raise ValueError("Connected Mini replay needs its original job digest")

    def stopped():
        return worker._cooperative_cancel.is_set() or (cancel_check is not None and cancel_check())

    if stopped():
        raise ChatGenerationCancelled("background chat learning was cancelled")
    with _open_selected_completed_turn_ledger(brain) as (ledger, _extent):
        raw = _read(ledger.connection, brain.resource_policy) if ledger is not None else None
        selected = _validate(brain, raw, ledger=ledger) if raw is not None else {"pending": [], "completed": []}
        if (selected["pending"] != brain.pending_chat_slow_learning or selected["completed"] != brain.completed_chat_slow_learning
                or selected.get("trainingSteps", 0) != brain.counters["training_steps"]
                or selected.get(_INHERITED, empty_inherited_replay()) != _live_inherited_replay(brain)):
            raise ValueError("Connected Mini replay cannot use an unselected queue")
        matching = [job for job in selected["pending"] if not requested or job["jobId"] == requested]
        from .unlearning_replay import eligible_chat_replay_jobs
        try:
            matching = eligible_chat_replay_jobs(brain, matching, ledger=ledger, cancelled=stopped)
        except InterruptedError as error:
            if stopped():
                raise ChatGenerationCancelled("background chat learning was cancelled") from error
            raise
        if not matching:
            return {"brainId": brain.brain_id, "processed": False, "pending": len(selected["pending"]),
                    "idempotent": bool(requested and requested in selected["completed"])}
        record = min(matching, key=lambda item: (item.get("lastProgressAt", item["queuedAt"]), -item["priority"]))
        text = ledger.payload_by_id("message", record["humanMessageId"], learning=True)["content"]

    operation = record["jobId"]
    descriptor = mount.require_checkpoint_authority(worker, brain, operation)
    regions = tuple(brain.decoder.regions)
    scope = (None if _INHERITED not in record else inherited_scope_settings(descriptor, record[_INHERITED]["sourceGraphId"],
        tuple(region.config for region in regions)))
    targets, bound = (regions, min(brain.config.max_seq_len, brain._runtime_training_max_seq_len)) if scope is None else (
        tuple(regions[index] for index in scope.indices), scope.context_tokens)
    maximum = min(bound, *(min(region.decoder.config.max_seq_len, region.decoder.maximum_forward_tokens(1)) for region in targets))
    if maximum < 2:
        raise NeuralStateResourcePause("Connected Mini replay needs room for a bounded two-token window",
            {"paused": True, "recoverable": True, "inputTruncated": False, "maximumForwardTokens": maximum})
    values, cursor, pass_complete = replay_window(text, record["replayCursor"], maximum, brain.tokenizer)
    ids = torch.tensor([values], dtype=torch.long, device="cpu")
    cue = brain.memory.vector_for_text(text)
    before = brain._slow_parameter_checksum()
    replay_strength = max(.02, min(1., float(record["replayStrength"])))
    if stopped():
        raise ChatGenerationCancelled("background chat learning was cancelled")
    try:
        scoped = {"replay_scope": scope} if scope is not None else {}
        training = learn_mini_connected_replay_window(brain, ids, cue, replay_strength=replay_strength, cancelled=stopped, **scoped)
        if training["applied"] is not True:
            return {"brainId": brain.brain_id, "processed": False, "jobComplete": False, "jobId": operation,
                    "pending": len(brain.pending_chat_slow_learning), "reason": "no-learned-change"}
        passes = record["completedReplayPasses"] + int(pass_complete)
        complete = passes >= record["onlineSteps"]
        progressed = {**record, "replayCursor": initial_replay_cursor() if pass_complete else cursor,
                      "completedReplayPasses": passes, "lastProgressAt": _iso_now()}
        pinned_replay = scope is not None and bool(record["afterimageId"])
        if not pinned_replay:
            brain._cool_recent_dialogue()
        growth = (connected_mini_completed_replay_growth(brain, record, cue, replay_strength, cancelled=stopped, **scoped)
                  if complete else nullcontext(False))
        with growth as grew:
            brain.pending_chat_slow_learning = [progressed if job["jobId"] == operation else job
                for job in brain.pending_chat_slow_learning if job["jobId"] != operation or not complete]
            if complete:
                inherited = _live_inherited_replay(brain)
                origin = completed_inherited_origin(record) if scope is not None else None
                brain.completed_chat_slow_learning, inherited["completed"] = append_mini_replay_completion(
                    brain.completed_chat_slow_learning, inherited["completed"], operation, origin,
                    per_scope=COMPLETED_CHAT_SLOW_LEARNING)
            if pinned_replay:
                # The original solo law sees the progressed queue: on the
                # last pass its pin releases before the same Root is sealed.
                brain._cool_recent_dialogue()
            mount.commit_checkpoint(worker, brain, operation, cancelled=stopped)
        after = brain._slow_parameter_checksum()
    except BaseException as error:
        mount.retiring = True  # A partially applied window may not continue warm.
        if isinstance(error, InterruptedError):
            raise ChatGenerationCancelled("background chat learning was cancelled") from error
        raise
    return {"brainId": brain.brain_id, "processed": True, "jobComplete": complete,
        "jobId": operation, "turnId": record["turnId"], "priority": record["priority"], "replayStrength": replay_strength,
        "replayTargetsVisited": len(values) - 1, "completedReplayPasses": passes, "replayCursor": progressed["replayCursor"],
        "corticalParameterChecksumBefore": before, "corticalParameterChecksumAfter": after,
        "parameterChecksumBefore": before, "parameterChecksumAfter": after, "corticalParametersUpdated": before != after,
        "training": training, "expertGrew": grew, "actionCalibration": None,
        "pending": len(brain.pending_chat_slow_learning),
        "nextPriority": max((item["priority"] for item in brain.pending_chat_slow_learning), default=0.0),
        "transaction": "atomic-candidate-promoted"}
