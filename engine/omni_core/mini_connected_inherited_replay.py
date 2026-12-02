"""Data contract for a replay job that still belongs to its original Mini graph."""
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
import math

from .app_chat_input import validate_app_input_provenance
from .mini_connected_layout import is_mini_connected_digest, is_mini_connected_id
from .unlearning_fence import read_source_fence


FIELD = "inheritedReplay"
_SAFE = (1 << 53) - 1
_ORIGIN = {"sourceGraphId", "sourceRootSha256", "sourceJobId"}
_EVIDENCE = {"evidenceParentId", "sourceSequence", "sourcePayloadSha256", "sourceRowSha256"}
_TEXT_ROLES = ("human", "brain", "mcp-app")


@dataclass(frozen=True, slots=True)
class InheritedMiniReplayScope:
    graph_id: str
    root_sha256: str
    indices: tuple[int, ...]
    seed_index_offset: int
    context_tokens: int
    learning_rate: float
    growth_threshold: float
    growth_patience: int


def _count(value, minimum=0):
    return type(value) is int and minimum <= value <= _SAFE


def _number(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _group(descriptor, identity):
    if not is_mini_connected_id(identity) or not isinstance(descriptor, dict):
        raise ValueError("Connected Mini replay scope needs its original retained graph")
    matches = [row for row in descriptor.get("inheritedModalitySelectors", ()) if row["sourceGraphId"] == identity]
    if not matches:
        # A saved solo job owns exactly its retained leaf. A synthetic
        # modality selector would change routing just to name this scope.
        matches = [{"sourceGraphId": identity, "sourceRootSha256": row["rootSha256"],
                    "firstRegion": index, "regionCount": 1}
                   for index, row in enumerate(descriptor.get("regions", ())) if row["sourceId"] == identity]
    if len(matches) != 1:
        raise ValueError("Connected Mini replay scope is not one exact retained group")
    return matches[0]


def inherited_scope_settings(descriptor, source_graph, regional_configs):
    group = _group(descriptor, source_graph)
    first, count = group["firstRegion"], group["regionCount"]
    if len(regional_configs) != len(descriptor["regions"]) or not 0 <= first < first + count <= len(regional_configs):
        raise ValueError("Connected Mini replay lost its original native regional settings")
    original = regional_configs[first]
    contexts = [item.max_seq_len for item in regional_configs[first:first + count]]
    rate, threshold, patience = original.learning_rate, original.growth_novelty_threshold, original.growth_patience
    if (not all(_count(value, 8) for value in contexts) or not _number(rate) or rate <= 0
            or not _number(threshold) or not _count(patience, 1)):
        raise ValueError("Connected Mini replay has invalid original scope settings")
    return InheritedMiniReplayScope(source_graph, group["sourceRootSha256"], tuple(range(first, first + count)), first,
        min(contexts), float(rate), float(threshold), patience)


def inherited_novelty_progress(streaks, scope, novelty, *, grew):
    if type(scope) is not InheritedMiniReplayScope or type(streaks) is not dict:
        raise ValueError("Connected Mini replay needs its exact inherited novelty scope")
    old = streaks.get(scope.graph_id)
    if not _count(old) or old >= scope.growth_patience or not _number(novelty):
        raise ValueError("Connected Mini replay scope lost its selected novelty streak")
    after = old + 1 if novelty >= scope.growth_threshold else max(0, old - 1)
    threshold = after >= scope.growth_patience
    if grew is not None and (type(grew) is not bool or not threshold):
        raise ValueError("Connected Mini replay growth result does not belong to this scope frontier")
    if threshold:
        after = 0 if grew is True else old
    return ({**streaks, scope.graph_id: after}, threshold and grew is None)


def _hash(*parts):
    return sha256("\0".join(parts).encode("utf-8")).hexdigest()


def inherited_job_id(owner, origin):
    return _hash(owner, origin["sourceGraphId"], origin["sourceRootSha256"], origin["sourceJobId"], "mini-inherited-replay-v1")


def inherited_growth_evidence(origin):
    return _hash(origin["sourceGraphId"], origin["sourceRootSha256"], origin["sourceJobId"], "mini-inherited-expert-v1")


def _origin_group(origin, descriptor, *, pending):
    if (type(origin) is not dict or set(origin) != (_ORIGIN | _EVIDENCE if pending else _ORIGIN)
            or not all(is_mini_connected_digest(origin[key]) for key in ("sourceRootSha256", "sourceJobId"))):
        raise ValueError("Connected Mini replay lost its closed original job authority")
    source = _group(descriptor, origin["sourceGraphId"])
    if origin["sourceRootSha256"] != source["sourceRootSha256"]:
        raise ValueError("Connected Mini replay scope references a stale original Root")
    if pending:
        parent = _group(descriptor, origin["evidenceParentId"])
        if (not _count(origin["sourceSequence"], 1)
                or not all(is_mini_connected_digest(origin[key]) for key in ("sourcePayloadSha256", "sourceRowSha256"))
                or not parent["firstRegion"] <= source["firstRegion"]
                or source["firstRegion"] + source["regionCount"] > parent["firstRegion"] + parent["regionCount"]):
            raise ValueError("Connected Mini replay lost its exact original message scope")
    return source


def empty_inherited_replay():
    return {"streaks": {}, "completed": {}}


def _replay_completion_group(key, origins):
    origin = origins.get(key)
    return None if origin is None else origin["sourceGraphId"]


def require_mini_replay_completion_capacity(completed, origins, *, per_scope):
    """The local owner and each checked inherited group have independent limits."""
    counts = {}
    for key in completed:
        group = _replay_completion_group(key, origins)
        counts[group] = counts.get(group, 0) + 1
        if counts[group] > per_scope:
            raise ValueError("Connected Mini completed replay history exceeds its original scope limit")


def append_mini_replay_completion(completed, origins, key, origin, *, per_scope):
    """Apply the existing FIFO budget within one scope without evicting another."""
    group = None if origin is None else origin["sourceGraphId"]
    scoped = [item for item in completed if _replay_completion_group(item, origins) == group]
    evicted = set(scoped[:max(0, len(scoped) + 1 - per_scope)])
    retained = {item: value for item, value in origins.items() if item not in evicted}
    if origin is not None:
        retained[key] = origin
    return [*(item for item in completed if item not in evicted), key], retained


def checked_inherited_queue(value, descriptor, owner):
    """Separate original local queue authority from the inherited job namespace."""
    if type(value) is not dict or type(value.get("version")) is not int:
        raise ValueError("Connected Mini replay needs its original queue version")
    version = value["version"]
    if version == 1 and FIELD not in value:
        return empty_inherited_replay()
    scopes = value.get(FIELD)
    if (version != 2 or type(scopes) is not dict or set(scopes) != {"streaks", "completed"}
            or type(scopes["streaks"]) is not dict or not scopes["streaks"] or type(scopes["completed"]) is not dict
            or type(value.get("pending")) is not list or type(value.get("completed")) is not list):
        raise ValueError("Connected Mini replay lost its closed inherited queue")
    for group, streak in scopes["streaks"].items():
        _group(descriptor, group)
        if not _count(streak):
            raise ValueError("Connected Mini replay has an invalid inherited novelty streak")
    if not all(is_mini_connected_digest(key) for key in value["completed"]):
        raise ValueError("Connected Mini replay has an invalid completed job ID")
    completed = set(value["completed"])
    for key, origin in scopes["completed"].items():
        _origin_group(origin, descriptor, pending=False)
        if key != inherited_job_id(owner, origin) or key not in completed or origin["sourceGraphId"] not in scopes["streaks"]:
            raise ValueError("Connected Mini replay inherited tombstone lost its exact owner")
    return scopes


def require_inherited_job_identity(job, scopes, descriptor, owner):
    origin = job.get(FIELD)
    _origin_group(origin, descriptor, pending=True)
    if (origin["sourceGraphId"] not in scopes["streaks"] or job.get("evidenceRole") not in _TEXT_ROLES
            or (job["evidenceRole"] == "mcp-app") != ("inputProvenance" in job)
            or job.get("candidateCheckpoint") != "last-atomic-neural-generation"
            or origin["sourceJobId"] != _hash(origin["sourceGraphId"], job["turnId"], job["inputSha256"], "chat-slow-learning-v1")
            or job["jobId"] != inherited_job_id(owner, origin)):
        raise ValueError("Connected Mini inherited replay job lost its original scope or exact native checkpoint")
    if job.get("afterimageId") != "" or "afterimagePinState" in job:
        from .mini_connected_replay_afterimage import inherited_replay_afterimage_reference

        inherited_replay_afterimage_reference(job, descriptor)
    return origin


def checked_mini_replay_app_source(job):
    if job["evidenceRole"] not in _TEXT_ROLES or (job["evidenceRole"] == "mcp-app") != ("inputProvenance" in job):
        raise ValueError("Connected Mini inherited replay lost its original text attribution")
    if job["evidenceRole"] != "mcp-app":
        return None
    source = validate_app_input_provenance(job["inputProvenance"], input_sha256=job["inputSha256"])
    if job["turnId"] != "app-" + source["observationId"] or not is_mini_connected_id(source["sourceBrainId"]):
        raise ValueError("Connected Mini inherited replay lost its original App text attribution")
    return source


def require_inherited_replay_message(ledger, descriptor, job, origin, *, policy):
    """Checked passive provenance is for this replay only; never mint old turn receipts."""
    source = _origin_group(origin, descriptor, pending=True)
    start, end = source["firstRegion"], source["firstRegion"] + source["regionCount"]
    owners = {origin["sourceGraphId"], origin["evidenceParentId"]}
    owners.update(leaf["sourceId"] for leaf in descriptor["regions"][start:end])
    owners.update(group["sourceGraphId"] for group in descriptor.get("inheritedModalitySelectors", ())
                  if group["firstRegion"] < end and start < group["firstRegion"] + group["regionCount"])
    app_source = checked_mini_replay_app_source(job)
    if app_source is not None:
        # A re-key can change the immediate graph owner, not the historical App source.
        owners.add(app_source["sourceBrainId"])
    if any(read_source_fence(identity, policy=policy) is not None for identity in owners):
        raise ValueError("Connected Mini inherited replay is blocked by an original source exclusion")
    if ledger.connection.execute("SELECT type FROM sqlite_schema WHERE name='mini_connected_conversation_sources'").fetchone() != ("table",):
        raise ValueError("Connected Mini inherited replay needs the original message provenance table")
    mapped = ledger.connection.execute("""SELECT original_id,source_payload_sha256,source_row_sha256
         FROM mini_connected_conversation_sources WHERE architecture_sha256=? AND parent_id=? AND source_sequence=? AND kind='message' AND target_id=?""",
         (descriptor["sha256"], origin["evidenceParentId"], origin["sourceSequence"], job["humanMessageId"])).fetchone()
    message = ledger.payload_by_id("message", job["humanMessageId"], learning=True)
    if (mapped is None or mapped[1:] != (origin["sourcePayloadSha256"], origin["sourceRowSha256"]) or message is None
            or message.get("mergeOriginal") != {"id": mapped[0], "payloadSha256": mapped[1]}):
        raise ValueError("Connected Mini inherited replay lost its exact selected original message")
    return message


def require_inherited_text_job(message, job):
    from .native_audio_chat import observed_input_sha256
    from .online_replay import replay_window
    from .tokenizer import ByteTokenizer

    source = checked_mini_replay_app_source(job)
    role = "human" if source is not None else job["evidenceRole"]
    turn = message.get("turn_id") if message is not None else None
    if (type(turn) is not str or not 0 < len(turn) <= 128 or turn != turn.strip() or any(c in turn for c in "\0\r\n")
            or job["turnId"] != (turn + ":self" if role == "brain" else turn) or message.get("role") != role
            or ("input_provenance" in message) != (source is not None) or message.get("input_provenance") != source
            or any(field in message for field in ("native_audio_input", "nativeAudioInput", "inputProvenance"))
            or type(message.get("content")) is not str or not message["content"] or observed_input_sha256(message) != job["inputSha256"]):
        raise ValueError("Connected Mini inherited replay needs its exact observed original text message")
    for name in ("queuedAt", "lastProgressAt"):
        stamp = job.get(name)
        if name == "lastProgressAt" and name not in job:
            continue
        try:
            if type(stamp) is not str or not 0 < len(stamp) <= 64 or datetime.fromisoformat(stamp.replace("Z", "+00:00")).tzinfo is None:
                raise ValueError
        except ValueError:
            raise ValueError("Connected Mini inherited replay needs its original queue timestamps") from None
    values, _, _ = replay_window(message["content"], job["replayCursor"], 2, ByteTokenizer)
    if len(values) != 2:
        raise ValueError("Connected Mini inherited replay cursor no longer reaches an unconsumed target")
    return turn


def completed_inherited_origin(job):
    return {key: job[FIELD][key] for key in _ORIGIN}
