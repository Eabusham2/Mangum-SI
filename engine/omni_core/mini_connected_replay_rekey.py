"""Read-only re-key planning for an exact, selected connected Mini replay queue."""
from __future__ import annotations

from collections.abc import Callable
from contextlib import closing, contextmanager
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
import re

from .conversation_ledger import NeuralConversationLedger, ZERO_HASH
from .mini_connected_application import _STAGE, _storage, _validate_root
from .mini_connected_application_state import (
    _completed_turn_trace_id, _open_completed_turn_image, mini_connected_completed_turn_trace,
)
from .mini_connected_layout import is_mini_connected_digest, is_mini_connected_id, validate_mini_connected_architecture
from .mini_connected_inherited_replay import (FIELD as _INHERITED, checked_inherited_queue, inherited_job_id,
    require_inherited_job_identity, require_inherited_replay_message, require_inherited_text_job,
    require_mini_replay_completion_capacity)
from .mini_connected_replay_queue import _FIELDS, _NUMBERS, _OPTIONAL, _replay_app_source, _table_exists
from .mini_connected_sources import _MANIFEST, _check, _record, _unique_json
from .native_audio_chat import observed_input_sha256, validate_native_audio_receipt
from .offload import ResourcePolicy
from .online_replay import validate_replay_cursor
from .unlearning_fence import read_source_fence


_WINDOW = 65536
_SAFE = (1 << 53) - 1
_HEADER = ("sequence", "entry_key", "kind", "created_at", "attention_epoch", "payload_sha256", "previous_sha256")
_ASSEMBLY = re.compile(r"[a-f0-9]{24}\Z")
_ACCEPTED = {"turnId", "inputSha256", "humanMessageId", "afterimageId", "createdAt", "attentionEpoch", "committed", "miniRegionalAdmissions"}


@dataclass(frozen=True)
class MiniConnectedReplayQueueRekey:
    source_brain_id: str
    target_brain_id: str
    source_root_sha256: str
    source_conversation_sha256: str
    payload_json: str
    job_ids: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class _Evidence:
    role: str
    turn: str
    digest: str
    message_id: str
    app_source: dict | None = None


def _sha(text):
    return sha256(text.encode("utf-8")).hexdigest()


def _job_id(owner, turn, digest):
    return _sha("\0".join((owner, turn, digest, "chat-slow-learning-v1")))


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _count(value):
    return type(value) is int and 0 <= value <= _SAFE


def _finite(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _turn(value):
    return isinstance(value, str) and 0 < len(value) <= 128 and value == value.strip() and not any(c in value for c in "\0\r\n")


def _message_id(value):
    return type(value) is str and 0 < len(value) <= 128 and value == value.strip() and "\0" not in value


def _passive(row):
    return "mergeOriginal" in row or "mergeSource" in row or row.get("historicalOnly") is True


def _request_jobs(owner, value, descriptor=None):
    from .brain import COMPLETED_CHAT_SLOW_LEARNING

    fields = {"version", "brainId", "pending", "completed"}
    if (type(value) is not dict or not fields <= set(value) <= fields | {"trainingSteps", _INHERITED}
            or value["brainId"] != owner
            or type(value["pending"]) is not list or type(value["completed"]) is not list
            or not _count(value.get("trainingSteps", 0))
            or any(not is_mini_connected_digest(item) for item in value["completed"])):
        raise ValueError("Connected Mini replay re-key needs the original selected queue and owner")
    inherited = checked_inherited_queue(value, descriptor, owner)
    require_mini_replay_completion_capacity(value["completed"], inherited["completed"], per_scope=COMPLETED_CHAT_SLOW_LEARNING)
    wanted = {}
    for job in value["pending"]:
        if (type(job) is not dict or not _FIELDS <= set(job) <= _FIELDS | _OPTIONAL | {_INHERITED}
                or job["format"] != "omni-chat-slow-learning-job" or type(job["formatVersion"]) is not int or job["formatVersion"] != 1
                or not is_mini_connected_digest(job["jobId"]) or not is_mini_connected_digest(job["inputSha256"])
                or job["jobId"] in wanted or job["evidenceRole"] not in ("human", "brain", "mcp-app") or not _message_id(job["humanMessageId"])
                or (job["evidenceRole"] == "mcp-app") != ("inputProvenance" in job)
                or "afterimagePinState" in job and _INHERITED not in job
                or type(job["turnId"]) is not str or not 0 < len(job["turnId"]) <= 133 or "\0" in job["turnId"]
                or type(job["onlineSteps"]) is not int or type(job["completedReplayPasses"]) is not int
                or not 0 <= job["completedReplayPasses"] < job["onlineSteps"]
                or any(not _finite(job[name]) for name in _NUMBERS)
                or _INHERITED not in job and job["jobId"] != _job_id(owner, job["turnId"], job["inputSha256"])):
            raise ValueError("Connected Mini replay re-key found an invalid original pending job")
        if _INHERITED in job:
            require_inherited_job_identity(job, inherited, descriptor, owner)
        validate_replay_cursor(job["replayCursor"])
        source = _replay_app_source(job["evidenceRole"], job["inputSha256"], job.get("inputProvenance"))
        wanted[job["jobId"]] = _Evidence(job["evidenceRole"], job["turnId"], job["inputSha256"], job["humanMessageId"], source)
    for job_id in value["completed"]:
        if job_id in wanted:
            raise ValueError("Connected Mini replay re-key found duplicate original jobs or tombstones")
        wanted[job_id] = None
    return wanted


@contextmanager
def _queue(ledger, extent, payer):
    db = ledger.connection
    if not _table_exists(db):
        yield None
        return
    rows = db.execute("SELECT singleton,length(CAST(payload AS BLOB)) FROM mini_connected_replay_queue LIMIT 2").fetchall()
    if len(rows) != 1 or rows[0][0] != 1 or type(rows[0][1]) is not int or not 0 < rows[0][1] <= extent:
        raise ValueError("Connected Mini replay re-key found no exact selected payload extent")
    size = rows[0][1]
    with payer.reserve_ram(_WINDOW + 24 * size, "Connected Mini replay re-key selected queue, mapping and output"):
        (raw,) = db.execute("SELECT payload FROM mini_connected_replay_queue WHERE singleton=1").fetchone()
        if type(raw) is not str or len(raw.encode("utf-8")) != size:
            raise ValueError("Connected Mini replay re-key found another selected payload")
        value = json.loads(raw, object_pairs_hook=_unique_json)
        if _canonical(value) != raw:
            raise ValueError("Connected Mini replay re-key requires its canonical selected queue")
        yield value


class _Book:
    def __init__(self, ledger, extent, payer, cancelled, region_count):
        self.ledger, self.db, self.owner = ledger, ledger.connection, ledger.brain_id
        self.extent, self.payer, self.cancelled, self.region_count = extent, payer, cancelled, region_count

    @contextmanager
    def payload(self, kind, identifier):
        _check(self.cancelled)
        key = kind + ":" + identifier
        row = self.db.execute("SELECT kind,length(CAST(payload_json AS BLOB)),payload_sha256,created_at,attention_epoch FROM entries WHERE entry_key=?", (key,)).fetchone()
        if row is None:
            yield None
            return
        actual_kind, size, digest, created, epoch = row
        if actual_kind != kind or type(size) is not int or not 0 < size <= self.extent or not is_mini_connected_digest(digest):
            raise ValueError("Connected Mini replay re-key found an invalid original ledger row extent")
        with self.payer.reserve_ram(_WINDOW + 16 * size, "Connected Mini replay re-key original evidence row"):
            (raw,) = self.db.execute("SELECT payload_json FROM entries WHERE entry_key=?", (key,)).fetchone()
            if type(raw) is not str or len(raw.encode("utf-8")) != size or _sha(raw) != digest:
                raise ValueError("Connected Mini replay re-key original evidence payload checksum differs")
            payload = json.loads(raw, object_pairs_hook=_unique_json)
            if type(payload) is not dict or _canonical(payload) != raw or self.ledger._key(kind, payload) != key:
                raise ValueError("Connected Mini replay re-key original evidence key or payload differs")
            if (str(payload.get("created_at", payload.get("createdAt", ""))) != created or
                    payload.get("attention_epoch", payload.get("attentionEpoch", 0)) != epoch):
                raise ValueError("Connected Mini replay re-key evidence payload disagrees with its original ledger header")
            yield payload

    def messages(self):
        # Check the independently authenticated image's complete row chain,
        # while materializing at most one ordinary message at a time.
        if self.db.execute("""SELECT 1 FROM entries WHERE length(CAST(entry_key AS BLOB))>2048 OR length(CAST(created_at AS BLOB))>256
                               OR length(payload_sha256)<>64 OR length(previous_sha256)<>64 OR length(row_sha256)<>64 LIMIT 1""").fetchone():
            raise ValueError("Connected Mini replay re-key ledger headers exceed their typed bounds")
        rows = self.db.execute("SELECT " + ",".join(_HEADER) + ",row_sha256 FROM entries ORDER BY sequence")
        previous = ZERO_HASH
        try:
            for sequence, values in enumerate(rows, start=1):
                _check(self.cancelled)
                head = dict(zip(_HEADER, values[:-1], strict=True))
                digest = values[-1]
                if (head["sequence"] != sequence or not _count(head["attention_epoch"]) or head["previous_sha256"] != previous
                        or head["kind"] not in {"message", "trace", "action"} or not is_mini_connected_digest(head["payload_sha256"])
                        or not is_mini_connected_digest(digest) or self.ledger._row_sha(head) != digest):
                    raise ValueError("Connected Mini replay re-key original conversation row chain differs")
                previous = digest
                if head["kind"] == "message":
                    key = head["entry_key"]
                    if not isinstance(key, str) or not key.startswith("message:"):
                        raise ValueError("Connected Mini replay re-key original message key differs")
                    with self.payload("message", key[len("message:"):]) as payload:
                        if payload is None:
                            raise ValueError("Connected Mini replay re-key original message disappeared")
                        yield payload
        finally:
            rows.close()

    def was_accepted(self, human, turn, digest):
        key = _sha(self.owner + "\0" + turn + "\0accepted-input-v1")
        with self.payload("trace", key) as trace:
            if trace is None or _passive(trace) or _passive(human):
                return False
            receipt = trace.get("inputAccepted")
            if (trace.get("kind") != "chat-input-accepted" or type(receipt) is not dict
                    or not _ACCEPTED <= set(receipt) <= _ACCEPTED | {"slowJobId", "inputProvenance", "nativeAudioInput"} or receipt["turnId"] != turn
                    or not _message_id(receipt["humanMessageId"]) or not is_mini_connected_digest(receipt["inputSha256"])
                    or receipt["committed"] is not True or receipt["afterimageId"] != ""
                    or type(receipt["createdAt"]) is not str or not receipt["createdAt"] or not _count(receipt["attentionEpoch"])
                    or trace.get("created_at") != receipt["createdAt"] or trace.get("attention_epoch") != receipt["attentionEpoch"]):
                raise ValueError("Connected Mini replay re-key local accepted-input receipt differs")
            if receipt["humanMessageId"] != human.get("id"):
                return False  # An ordinary second display row is not the accepted message.
            source = _replay_app_source("mcp-app" if "inputProvenance" in receipt else "human", digest,
                receipt.get("inputProvenance"))
            audio = validate_native_audio_receipt(receipt["nativeAudioInput"], input_sha256=digest) if "nativeAudioInput" in receipt else None
            if (receipt["inputSha256"] != digest or human.get("role") != "human" or human.get("turn_id") != turn
                    or human.get("input_accepted_before_reply") is not True or human.get("created_at") != receipt["createdAt"]
                    or human.get("attention_epoch") != receipt["attentionEpoch"] or human.get("native_audio_input") != audio
                    or (audio is not None and (source is not None or "slowJobId" in receipt))
                    or ("input_provenance" in human) != (source is not None) or human.get("input_provenance") != source
                    or ("slowJobId" in receipt and receipt["slowJobId"] != _job_id(self.owner, turn, digest))):
                raise ValueError("Connected Mini replay re-key accepted input lost its exact local human message")
            admissions = receipt["miniRegionalAdmissions"]
            if type(admissions) is not list or len(admissions) != self.region_count:
                raise ValueError("Connected Mini replay re-key accepted input lost its original regional receipts")
            for i, admission in enumerate(admissions):
                region = f"mini-region-{i}"
                if (type(admission) is not dict or set(admission) != {"regionId", "assemblyId"} or admission["regionId"] != region
                        or type(admission["assemblyId"]) is not str or not admission["assemblyId"].startswith(region + "/")
                        or not _ASSEMBLY.fullmatch(admission["assemblyId"][len(region) + 1:])):
                    raise ValueError("Connected Mini replay re-key accepted input lost its original regional receipts")
            if audio is not None:
                from .mini_connected_chat_audio import audio_assembly_id
                local = audio_assembly_id(digest)
                if audio["assemblyId"] != local or any(row["assemblyId"] != row["regionId"] + "/" + local for row in admissions):
                    raise ValueError("Connected Mini replay re-key lost the original audio assemblies")
            return True

    def was_completed(self, reply, turn):
        from .chat_self_wait import validate_self_wait_turn
        from .chat_steering import validate_no_reply_turn

        with self.payload("trace", _completed_turn_trace_id(self.owner, turn)) as completion:
            if completion is None or _passive(completion):
                return False
            receipt = completion.get("turnCompleted")
            epoch = completion.get("attention_epoch")
            if (mini_connected_completed_turn_trace(self.owner, receipt, attention_epoch=epoch) != completion
                    or receipt["turnId"] != turn):
                raise ValueError("Connected Mini replay re-key original completed reply receipt differs")
            if receipt["brainMessageId"] != reply.get("id"):
                return False
            with self.payload("message", receipt["humanMessageId"]) as human, self.payload("trace", receipt["traceId"]) as trace:
                if human is None or trace is None or _passive(human) or _passive(trace):
                    return False
                if (reply.get("role") != "brain" or any(row.get("turn_id") != turn or row.get("attention_epoch", 0) != epoch
                        for row in (human, reply, trace)) or observed_input_sha256(human) != receipt["inputSha256"]
                        or trace.get("input_sha256") != receipt["inputSha256"] or
                        trace.get("parameter_checksum_after") != receipt["parameterChecksumAfter"]
                        or human.get("input_provenance") != receipt.get("inputProvenance")
                        or human.get("native_audio_input") != receipt.get("nativeAudioInput")):
                    raise ValueError("Connected Mini replay re-key completed reply lost its exact local source")
                validate_no_reply_turn(human, reply, trace, receipt)
                validate_self_wait_turn(reply, trace, receipt)
                return self.was_accepted(human, turn, receipt["inputSha256"])


def _rekey(book, value, target, descriptor=None):
    complete = _request_jobs(book.owner, value, descriptor)
    inherited = checked_inherited_queue(value, descriptor, book.owner)
    origins = dict(inherited["completed"])
    for job in value["pending"]:
        if _INHERITED in job:
            origin = job[_INHERITED]
            message = require_inherited_replay_message(book.ledger, descriptor, job, origin, policy=book.payer)
            require_inherited_text_job(message, job)
            origins[job["jobId"]] = origin
    wanted = {key: evidence for key, evidence in complete.items() if key not in origins}
    found = {}
    if wanted:
        with closing(book.messages()) as messages:
            for message in messages:
                role, turn, identity, text = (message.get(name) for name in ("role", "turn_id", "id", "content"))
                if (_passive(message) or role not in ("human", "brain") or not _turn(turn) or not _message_id(identity)
                        or type(text) is not str or not text):
                    continue
                digest = _sha(text)
                job_turn = turn if role == "human" else turn + ":self"
                key = _job_id(book.owner, job_turn, digest)
                if key not in wanted:
                    continue
                if any(field in message for field in ("native_audio_input", "nativeAudioInput", "inputProvenance")):
                    raise ValueError("Connected Mini replay re-key needs its original local text evidence")
                proven = book.was_accepted(message, turn, digest) if role == "human" else book.was_completed(message, turn)
                if not proven:
                    continue
                evidence_role = "mcp-app" if role == "human" and "input_provenance" in message else role
                source = _replay_app_source(evidence_role, digest, message.get("input_provenance"))
                witness = _Evidence(evidence_role, job_turn, digest, identity, source)
                if key in found:
                    raise ValueError("Connected Mini replay re-key found ambiguous original local evidence for a job")
                found[key] = witness
        if found.keys() != wanted.keys():
            raise ValueError("Connected Mini replay re-key is missing exact local evidence for a pending job or completed tombstone")
        if any(expected is not None and expected != found[key] for key, expected in wanted.items()):
            raise ValueError("Connected Mini replay re-key pending job belongs to another local message or role")
    mapping = {key: (inherited_job_id(target, origins[key]) if key in origins else _job_id(target, found[key].turn, found[key].digest))
        for key in complete}
    if len(set(mapping.values())) != len(mapping):
        raise ValueError("Connected Mini replay re-key produced ambiguous fresh-owner job IDs")
    rebound = {**value, "brainId": target,
        "pending": [{**job, "jobId": mapping[job["jobId"]]} for job in value["pending"]],
        "completed": [mapping[job_id] for job_id in value["completed"]]}
    if inherited["streaks"]:
        rebound[_INHERITED] = {**inherited, "completed": {mapping[key]: origin for key, origin in inherited["completed"].items()}}
    return _canonical(rebound), tuple(mapping.items())


def plan_mini_connected_replay_queue_rekey(
    source_storage: Path, target_brain_id: str, *, expected_root_sha256: str, policy: ResourcePolicy,
    cancelled: Callable[[], bool] | None = None,
) -> MiniConnectedReplayQueueRekey | None:
    """Authenticate and plan the selected original queue; do not write or train."""
    if (type(policy) is not ResourcePolicy or not is_mini_connected_id(target_brain_id)
            or not is_mini_connected_digest(expected_root_sha256) or cancelled is not None and not callable(cancelled)):
        raise ValueError("Connected Mini replay re-key needs its exact selected Root and resource scope")
    _check(cancelled)
    engine = _storage(source_storage)
    owner = engine.parent.name
    if target_brain_id == owner:
        raise ValueError("Connected Mini replay re-key needs a fresh graph owner")
    with _record(engine, "brain.json", policy) as (root, root_sha):
        if root_sha != expected_root_sha256:
            raise ValueError("Connected Mini replay re-key selected Root is stale")
        _validate_root(root, owner)
        with _record(engine / _STAGE, _MANIFEST, policy) as (saved, _):
            descriptor = validate_mini_connected_architecture(saved)
            if descriptor["graphId"] != owner or descriptor["sha256"] != root["architectureSha256"] or any(
                    region["sourceId"] == target_brain_id for region in descriptor["regions"]):
                raise ValueError("Connected Mini replay re-key selected another graph or retained parent")
            with _open_completed_turn_image(engine, owner, root, policy, cancelled) as (ledger, extent):
                if ledger is None:
                    return None
                with _queue(ledger, extent, policy) as value:
                    if value is None:
                        return None

                    def require_no_exclusions():
                        if (read_source_fence(owner, policy=policy) is not None or read_source_fence(target_brain_id, policy=policy) is not None
                                or any(ledger.connection.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone() is not None for table in (
                                    "unlearning_redactions", "unlearning_selections", "unlearning_learning_exclusions"))):
                            raise ValueError("Connected Mini replay re-key does not transport excluded source evidence")

                    require_no_exclusions()
                    book = _Book(ledger, extent, policy, cancelled, len(descriptor["regions"]))
                    payload, mapping = _rekey(book, value, target_brain_id, descriptor)
                    require_no_exclusions()
                    _check(cancelled)
                    return MiniConnectedReplayQueueRekey(owner, target_brain_id, root_sha,
                        root["applicationState"]["conversation"]["sha256"], payload, mapping)
