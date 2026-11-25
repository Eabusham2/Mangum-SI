"""Closed inherited imagination DATA records; parsing grants no execution.

Live issuers additionally require the original retained session, selected
ledger and exact CURRENT Complete source. No saved permission flag, cue list,
PID or file descriptor is an owner/capability.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from pathlib import PurePosixPath
import re
import stat
import struct
import weakref


CHOICE_FORMAT = "omni-ultra-inherited-imagination-choice"
INTENT_FORMAT = "omni-ultra-inherited-imagination-intent"
ARTIFACT_FORMAT = "omni-ultra-inherited-imagination-artifact"
_SHA = re.compile(r"[a-f0-9]{64}")
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_ACTION = re.compile(r"[a-f0-9]{32}")
_MAX = (1 << 53) - 1
_PENDING_MEDIA = re.compile(r"(?:[a-f0-9]{32}|[a-f0-9]{64})\.(?:png|wav|mp4)")
_PENDING_TEMPORARY = re.compile(r"\.(?:[a-f0-9]{32}|[a-f0-9]{64})\.(?:png|wav|mp4)\.[a-f0-9]{32}\.tmp")
_NO_BACKING_FILE = re.compile(r"pending-no-backing\.([a-f0-9]{64})\.json")
_PENDING_CENSUSES = weakref.WeakSet()
_SPILL_ADMISSION_KEY, _SPILL_ADMISSIONS = object(), weakref.WeakSet()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


class _PendingMediaSpillAdmission:
    """Exact original pre-return spill custody for this media DATA lane only."""
    def __init__(self, key, owner, policy, byte_count, purpose, *, stage=None):
        from .offload import ResourcePolicy
        from .shared_resource_ledger import SharedResourceLedger
        if key is not _SPILL_ADMISSION_KEY or type(policy) is not ResourcePolicy:
            raise TypeError("pending media spill needs its actual original resource owner")
        if stage is None:
            from .ultra_inherited_imagination_job import require_native_media_storage_registration
            if require_native_media_storage_registration(owner).policy is not policy: raise ValueError("media spill has another actual registration")
        else:
            from .ultra_parent_rebind import _Stage
            if type(owner) is not _PendingImaginationCensus or owner not in _PENDING_CENSUSES or type(stage) is not _Stage or stage.resources.policy is not policy:
                raise TypeError("pending DATA copy spill has no actual destination stage")
        self.owner, self.policy, self.stage = owner, policy, stage
        self.byte_count, self.purpose, self.ledger = byte_count, purpose, policy.shared_ledger
        self.reserve, self.lower_reserve, self.disk_check = ResourcePolicy.reserve_spill, SharedResourceLedger.reserve, ResourcePolicy.require_disk
        self.value = self.lower = self.status = self.error = None
        self.phase = "new"
        self.origin = owner, policy, stage, byte_count, purpose, self.ledger
        _SPILL_ADMISSIONS.add(self)

    def _require(self):
        if self not in _SPILL_ADMISSIONS or self.origin != (self.owner, self.policy, self.stage, self.byte_count, self.purpose, self.ledger):
            raise ValueError("pending media spill changed its actual original admission")
        if self.stage is not None and self.stage.resources._closed: raise ValueError("pending DATA destination resources are closed")

    def _lower(self, value):
        from .offload import _PolicyResourceLease
        from .shared_resource_ledger import SharedAllocationLease
        if type(value) is _PolicyResourceLease: value = value._lease
        return value if type(value) is SharedAllocationLease and value.kind == "spill" and value.ledger is self.ledger else None

    def _resolve(self):
        from .shared_resource_ledger import SharedQuotaPause
        from .offload import NeuralStateResourcePause
        if self.phase != "unknown" or self.error is None: return
        held = self._lower(self.value) or self._lower(self.lower)
        if held is not None:
            self.lower, self.phase, self.error = held, "held", None
            if self.value is not None: self.status = self.value.status
            return
        trace, policy_seen = self.error.__traceback__, False
        while trace is not None:
            frame = trace.tb_frame
            if (frame.f_code is getattr(self.reserve, "__code__", None) and frame.f_locals.get("self") is self.policy
                    and frame.f_locals.get("estimated_bytes") == self.byte_count and frame.f_locals.get("operation") == self.purpose):
                policy_seen = True
                lower = self._lower(frame.f_locals.get("lease"))
                if lower is not None:
                    self.lower, self.status, self.phase, self.error = lower, frame.f_locals.get("status"), "held", None
                    return
            if (policy_seen and frame.f_code is getattr(self.disk_check, "__code__", None) and frame.f_locals.get("self") is self.policy
                    and frame.f_locals.get("estimated_write_bytes") == self.byte_count and frame.f_locals.get("operation") == self.purpose
                    and type(self.error) is NeuralStateResourcePause and frame.f_locals.get("status") == self.error.status
                    and self.error.status.get("diskPressure") is True):
                self.phase, self.error = "refused", None  # Actual canonical pre-grant disk refusal, not an unknown return.
                return
            trace = trace.tb_next
        cause = self.error.__cause__
        trace = cause.__traceback__ if policy_seen and type(cause) is SharedQuotaPause else None
        while trace is not None:
            frame = trace.tb_frame
            if (frame.f_code is getattr(self.lower_reserve, "__code__", None) and frame.f_locals.get("self") is self.ledger
                    and frame.f_locals.get("owner") == self.policy.shared_resource_owner_id and frame.f_locals.get("kind") == "spill"
                    and frame.f_locals.get("byte_count") == self.byte_count and frame.f_locals.get("status") == cause.status):
                self.phase, self.error = "refused", None  # Canonical refusal precedes INSERT; rollback already returned.
                return
            trace = trace.tb_next

    def acquire(self):
        from .offload import _PolicyResourceLease
        self._require(); self._resolve()
        if self.phase == "retired": raise ValueError("a retired original media admission is not a new allocation grant")
        if self.phase in ("pending", "unknown"):
            raise RuntimeError("original pending media spill admission is unresolved; do not reserve a second token") from self.error
        if self.phase == "held":
            with self.ledger._transaction() as db:
                row = db.execute("SELECT owner,kind,pid,session FROM leases WHERE token=?", (self.lower.token,)).fetchone()
            if row != (self.policy.shared_resource_owner_id, "spill", self.ledger.pid, self.ledger.session):
                raise ValueError("original media spill return ACK has no same actual current lease")
            if self.value is None:
                if type(self.status) is not dict: raise RuntimeError("original spill wrapper status remains uncertain")
                self.value = _PolicyResourceLease(self.lower, self.purpose, self.status)
            return self.value
        self.phase = "pending"  # BEFORE either canonical lower grant or wrapper-return callback.
        try:
            self.value = (self.policy.reserve_spill(self.byte_count, self.purpose) if self.stage is None else
                self.stage.resources.reserve_spill(self.byte_count, self.purpose))
            self.lower = self._lower(self.value)
            if self.lower is None: raise ValueError("pending media spill returned another actual lower owner")
            self.status, self.phase = self.value.status, "held"
            return self.value
        except BaseException as error:
            self.error, self.phase = error, "unknown"
            self._resolve()
            raise

    def release(self):
        self._require(); self._resolve()
        if self.phase == "retired": return
        if self.phase in ("pending", "unknown"):
            raise RuntimeError("pending media cleanup retains its original unresolved spill admission") from self.error
        if self.lower is not None: self.lower.release()
        self.value = self.lower = self.status = self.error = None
        self.phase = "retired"


def _literal(value, pattern, label):
    if type(value) is not str or pattern.fullmatch(value) is None:
        raise ValueError("inherited imagination has another " + label)
    return value


def _closed(value, fields, label):
    if type(value) is not dict or set(value) != set(fields):
        raise ValueError("inherited imagination has another closed " + label)
    return value


def validate_reference(value):
    _closed(value, ("sequence", "sourceRef", "sourceDigest", "rowDigest", "attentionEpoch", "recordedAt"), "ledger reference")
    if (type(value["sequence"]) is not int or not 0 < value["sequence"] <= _MAX
            or type(value["attentionEpoch"]) is not int or not 0 <= value["attentionEpoch"] <= _MAX
            or type(value["sourceRef"]) is not str or not value["sourceRef"].startswith("trace:")
            or type(value["recordedAt"]) is not str or not value["recordedAt"] or "\0" in value["recordedAt"]):
        raise ValueError("inherited imagination lost its exact original trace address")
    for key in ("sourceDigest", "rowDigest"): _literal(value[key], _SHA, key)
    return value


def _cue(value):
    _closed(value, ("dtype", "shape", "values", "sha256"), "original cue")
    shape, values = value["shape"], value["values"]
    if (value["dtype"] != "float32" or type(shape) is not list or len(shape) != 2 or shape[0] != 1
            or type(shape[1]) is not int or not 0 < shape[1] <= _MAX // 4
            or type(values) is not list or len(values) != shape[1]):
        raise ValueError("inherited imagination cue has another exact source geometry")
    checksum = hashlib.sha256()
    for number in values:
        if type(number) not in (int, float) or not math.isfinite(number):
            raise ValueError("inherited imagination cue is not finite original activity")
        try: raw = struct.pack("<f", number)
        except (OverflowError, struct.error) as error: raise ValueError("inherited imagination cue is outside F32") from error
        if struct.unpack("<f", raw)[0] != number:
            raise ValueError("inherited imagination cue is not its exact recorded F32 value")
        checksum.update(raw)
    if checksum.hexdigest() != _literal(value["sha256"], _SHA, "cue checksum"):
        raise ValueError("inherited imagination original cue checksum failed")
    return value


def _rng(value):
    _closed(value, ("backend", "seed", "stateHex", "sha256"), "original private RNG")
    # These are the TWO CPU Generator state protocols Torch accepts, not a
    # response/output cap. Device generators require a different real owner.
    state = value["stateHex"]
    if (value["backend"] != "cpu" or type(value["seed"]) is not int or not 0 <= value["seed"] < (1 << 31)
            or type(state) is not str or len(state) not in (5048 * 2, 5056 * 2)
            or re.fullmatch(r"[a-f0-9]+", state) is None
            or hashlib.sha256(bytes.fromhex(state)).hexdigest() != _literal(value["sha256"], _SHA, "RNG checksum")):
        raise ValueError("inherited imagination lost its original CPU RNG bytes")
    return value


def validate_choice(value):
    fields = {"format", "version", "sourceBrainId", "sourceTurnId", "fingerprint", "action", "cue", "generationCue", "rng"}
    if type(value) is not dict or set(value) not in (fields, fields | {"generationFamily"}):
        raise ValueError("inherited imagination has another closed original choice")
    if value["format"] != CHOICE_FORMAT or type(value["version"]) is not int or value["version"] != 1:
        raise ValueError("inherited imagination original choice has another version")
    for key in ("sourceBrainId", "sourceTurnId"): _literal(value[key], _ID, key)
    _literal(value["fingerprint"], _SHA, "original effect fingerprint")
    action = _closed(value["action"], ("kind", "toolId", "action", "arguments", "confidence"), "original proposal")
    if (action["kind"] != "imagine" or action["toolId"] != "modality.imagine" or action["action"] != "generate"
            or type(action["arguments"]) is not dict or action["arguments"].get("modality") not in ("image", "audio", "video")
            or type(action["confidence"]) not in (int, float) or not math.isfinite(action["confidence"])):
        raise ValueError("inherited imagination record has another original media proposal")
    from .native_action_protocol import action_fingerprint
    if action_fingerprint(action) != value["fingerprint"]:
        raise ValueError("inherited imagination original proposal fingerprint changed")
    _cue(value["cue"]); _cue(value["generationCue"]); _rng(value["rng"])
    if value["cue"]["shape"] != value["generationCue"]["shape"]:
        raise ValueError("inherited imagination selected and generation cues have different owners")
    if "generationFamily" in value:
        family = validate_media_family(value["generationFamily"])
        if family["sourceBrainId"] != value["sourceBrainId"] or family["layout"]["modality"] != action["arguments"]["modality"]:
            raise ValueError("original media family changed its selected source/modality")
    return value


def validate_media_family(value):
    fields = {"format", "version", "sourceBrainId", "layout", "owners", "modules", "controls"}
    if type(value) is not dict or set(value) not in (fields, fields | {"controlSeals"}):
        raise ValueError("original media family has another closed DATA shape")
    if value["format"] != "omni-ultra-original-media-family" or type(value["version"]) is not int or value["version"] != 1:
        raise ValueError("original media family has another DATA version")
    _literal(value["sourceBrainId"], _ID, "original family source")
    layout = _closed(value["layout"], ("idea_dim", "modality_channels", "image_size", "audio_samples", "video_frames",
        "modality", "companionAudio", "trainingSteps"), "original media layout")
    if (layout["modality"] not in ("image", "audio", "video") or type(layout["companionAudio"]) is not bool
            or layout["companionAudio"] and layout["modality"] != "video"
            or any(type(layout[name]) is not int or not 0 < layout[name] <= _MAX for name in
                ("idea_dim", "modality_channels", "image_size", "audio_samples", "video_frames"))
            or type(layout["trainingSteps"]) is not dict
            or set(layout["trainingSteps"]) != {layout["modality"], *(["audio"] if layout["companionAudio"] else [])}
            or any(type(count) is not int or count < 0 for count in layout["trainingSteps"].values())):
        raise ValueError("original media layout changed its actual selected geometry/control decision")
    def address(item):
        if (type(item) is not list or len(item) != 2 or any(type(part) is not str or not part or "\0" in part
                or len(part.encode("utf-8")) > 4096 for part in item)):
            raise ValueError("original media family lost a qualified dependency address")
    if type(value["owners"]) is not list or not value["owners"] or type(value["controls"]) is not list:
        raise ValueError("original media family needs its exact native dependency lists")
    for row in value["owners"]:
        if type(row) is not list or len(row) != 2: raise ValueError("original media owner seal is not closed")
        address(row[0]); _literal(row[1], _SHA, "original packed family checksum")
    for item in value["controls"]: address(item)
    if "controlSeals" in value:
        seals = value["controlSeals"]
        if type(seals) is not list or len(seals) != len(value["controls"]):
            raise ValueError("original media control-byte inventory changed its exact family")
        for control, item in zip(value["controls"], seals):
            if type(item) is not list or len(item) != 2 or item[0] != control:
                raise ValueError("original media control-byte seal has another qualified author")
            _literal(item[1], _SHA, "original media control bytes")
    if type(value["modules"]) is not list or not value["modules"]:
        raise ValueError("original media family has no actual operator inventory")
    for row in value["modules"]:
        if (type(row) is not list or len(row) != 3 or any(type(part) is not str or not part or "\0" in part for part in row[:2])
                or type(row[2]) is not dict): raise ValueError("original media operator record has another closed DATA shape")
        canonical(row[2])  # Closed JSON, never a class/function/tensor deserializer.
    return value


def validate_intent(value):
    _closed(value, ("format", "version", "sourceBrainId", "sourceTurnId", "sourceActionId", "rootBrainId",
        "rootTurnId", "rootExecutionId", "rootActionId", "actionSha256", "arguments", "predictionRef",
        "predictionSha256", "choiceRef", "choiceSha256", "cue", "generationCue", "rng",
        "effectPermission", "artifactCreated"), "selected intent")
    if (value["format"] != INTENT_FORMAT or type(value["version"]) is not int or value["version"] != 1
            or value["effectPermission"] is not False or value["artifactCreated"] is not False
            or type(value["arguments"]) is not dict):
        raise ValueError("saved imagination intent cannot grant an effect or invent an artifact")
    for key in ("sourceBrainId", "sourceTurnId", "rootBrainId", "rootTurnId"): _literal(value[key], _ID, key)
    for key in ("sourceActionId", "rootActionId"): _literal(value[key], _ACTION, key)
    for key in ("rootExecutionId", "actionSha256", "predictionSha256", "choiceSha256"): _literal(value[key], _SHA, key)
    validate_reference(value["predictionRef"]); validate_reference(value["choiceRef"])
    _cue(value["cue"]); _cue(value["generationCue"]); _rng(value["rng"])
    if value["cue"]["shape"] != value["generationCue"]["shape"]:
        raise ValueError("inherited imagination intent changed original source dimensions")
    from .connected_execution import inherited_action_id
    if value["rootActionId"] != inherited_action_id(value["rootBrainId"], value["rootExecutionId"], value["sourceActionId"]):
        raise ValueError("inherited imagination intent has another exact root alias")
    return value


def validate_artifact(value):
    _closed(value, ("format", "version", "sourceActionId", "rootActionId", "intentSha256", "authorizationExecutionId", "path",
        "bytes", "sha256", "mimeType", "modality", "resultPath", "resultBytes", "resultSha256", "randomness"), "artifact receipt")
    if value["format"] != ARTIFACT_FORMAT or type(value["version"]) is not int or value["version"] != 1:
        raise ValueError("inherited imagination artifact has another version")
    for key in ("sourceActionId", "rootActionId"): _literal(value[key], _ACTION, key)
    for key in ("intentSha256", "sha256", "resultSha256"): _literal(value[key], _SHA, key)
    if (type(value["authorizationExecutionId"]) is not str
            or re.fullmatch(r"[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}", value["authorizationExecutionId"], re.I) is None):
        raise ValueError("inherited imagination artifact lost its actual Main authorization execution")
    path = value["path"]
    if (type(path) is not str or "\\" in path or "\0" in path or PurePosixPath(path).as_posix() != path
            or len(PurePosixPath(path).parts) != 5 or PurePosixPath(path).parts[0] != "inherited-imagination"
            or _SHA.fullmatch(PurePosixPath(path).parts[1]) is None
            or PurePosixPath(path).parts[2] != value["rootActionId"] or PurePosixPath(path).parts[3] != "artifacts"
            or PurePosixPath(path).parts[4] not in {value["sha256"] + suffix for suffix in (".png", ".wav", ".mp4")}
            or type(value["bytes"]) is not int or not 0 < value["bytes"] <= _MAX
            or value["mimeType"] not in ("image/png", "image/apng", "audio/wav", "video/mp4")
            or value["modality"] not in ("image", "audio", "video")
            or value["modality"] == "image" and value["mimeType"] != "image/png"
            or value["modality"] == "audio" and value["mimeType"] != "audio/wav"
            or value["modality"] == "video" and value["mimeType"] not in ("video/mp4", "image/apng")
            or value["resultPath"] != "/".join(PurePosixPath(path).parts[:3]) + "/result.json"
            or type(value["resultBytes"]) is not int or not 0 < value["resultBytes"] <= _MAX):
        raise ValueError("inherited imagination artifact escaped its exact immutable file/result")
    random = _closed(value["randomness"], ("home", "draws", "generators", "sha256"), "actual media randomness")
    if (random["home"] != "cpu" or any(type(random[key]) is not int or random[key] < 0 for key in ("draws", "generators"))):
        raise ValueError("inherited imagination artifact has another actual random home")
    _literal(random["sha256"], _SHA, "actual randomness checksum")
    return value


def validate_choice_pointer(value):
    _closed(value, ("fingerprint", "choiceSha256", "sourceRef"), "choice pointer")
    _literal(value["fingerprint"], _SHA, "choice fingerprint")
    _literal(value["choiceSha256"], _SHA, "choice digest")
    validate_reference(value["sourceRef"])
    return value


def validate_intent_pointer(value):
    fields = {"sourceActionId", "intentSha256", "sourceRef", "rootRef", "artifact"}
    if type(value) is not dict or not fields <= set(value) or set(value) - fields - {"participant", "attempt"}:
        raise ValueError("inherited imagination has another closed intent pointer")
    _literal(value["sourceActionId"], _ACTION, "intent action")
    _literal(value["intentSha256"], _SHA, "intent digest")
    validate_reference(value["sourceRef"]); validate_reference(value["rootRef"])
    if value["artifact"] is not None:
        validate_artifact(value["artifact"])
        if (value["artifact"]["sourceActionId"] != value["sourceActionId"]
                or value["artifact"]["intentSha256"] != value["intentSha256"]):
            raise ValueError("inherited imagination artifact names another exact intent")
    if value.get("participant") is not None:
        participant = validate_selected_participant(value["participant"])
        if (participant["sourceActionId"] != value["sourceActionId"] or participant["intentSha256"] != value["intentSha256"]
                or participant["sourceIntentRef"] != value["sourceRef"] or participant["rootIntentRef"] != value["rootRef"]):
            raise ValueError("inherited participant data names another exact original intent")
    if value.get("attempt") is not None:
        attempt = validate_attempt_pointer(value["attempt"])
        if (attempt["record"]["sourceActionId"] != value["sourceActionId"]
                or attempt["record"]["intentSha256"] != value["intentSha256"]
                or attempt["record"]["sourceIntentRef"] != value["sourceRef"]
                or attempt["record"]["rootIntentRef"] != value["rootRef"]):
            raise ValueError("inherited media attempt changed its original selected intent/ledger authors")
        if value["artifact"] is not None and (value["artifact"]["authorizationExecutionId"] != attempt["record"]["authorizationExecutionId"]
                or value["artifact"]["rootActionId"] != attempt["record"]["rootActionId"]):
            raise ValueError("inherited artifact changed its actual original started operation")
    return value


def validate_continuation_request(value):
    """Routing DATA only; no serialized Source, cue, settings or permission."""
    _closed(value, ("brainId", "storagePath", "streamId", "neuralActionId", "authorizationExecutionId", "ownerNonce", "intentSha256"),
        "normal-serial continuation")
    for name in ("brainId", "streamId"): _literal(value[name], _ID, name)
    for name in ("neuralActionId", "ownerNonce"): _literal(value[name], _ACTION, name)
    _literal(value["intentSha256"], _SHA, "original continuation intent")
    if (type(value["authorizationExecutionId"]) is not str
            or re.fullmatch(r"[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}", value["authorizationExecutionId"], re.I) is None
            or type(value["storagePath"]) is not str or "\0" in value["storagePath"] or not Path(value["storagePath"]).is_absolute()):
        raise ValueError("normal-serial media continuation changed its original Main intent/private directory")
    return value


def validate_attempt(value):
    _closed(value, ("format", "version", "rootBrainId", "rootExecutionId", "rootTurnId", "rootActionId", "sourceBrainId", "sourceTurnId",
        "sourceActionId", "intentSha256", "choiceSha256", "generationFamilySha256", "authorizationExecutionId", "authorizationIntentSha256",
        "operationId", "stage", "sourceIntentRef", "rootIntentRef"), "original media started-attempt DATA")
    if value["format"] != "omni-ultra-inherited-imagination-attempt" or type(value["version"]) is not int or value["version"] != 1 or value["stage"] != "started":
        raise ValueError("original media attempt has another closed protocol/fate")
    for name in ("rootBrainId", "rootTurnId", "sourceBrainId", "sourceTurnId"): _literal(value[name], _ID, name)
    for name in ("rootActionId", "sourceActionId"): _literal(value[name], _ACTION, name)
    for name in ("rootExecutionId", "intentSha256", "choiceSha256", "generationFamilySha256", "authorizationIntentSha256", "operationId"):
        _literal(value[name], _SHA, name)
    authorization = value["authorizationExecutionId"]
    from .connected_execution import inherited_action_id
    if (type(authorization) is not str or re.fullmatch(r"[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}", authorization, re.I) is None
            or value["rootActionId"] != inherited_action_id(value["rootBrainId"], value["rootExecutionId"], value["sourceActionId"])
            or native_data_operation_id(value["rootBrainId"], value["rootExecutionId"], value["rootActionId"], authorization) != value["operationId"]):
        raise ValueError("original media attempt changed its actual durable operation correlation")
    for name, action in (("sourceIntentRef", value["sourceActionId"]), ("rootIntentRef", value["rootActionId"])):
        if validate_reference(value[name])["sourceRef"] != "trace:ultra-inherited-imagination-intent:" + action:
            raise ValueError("original media attempt changed its retained original intent author")
    return value


def validate_attempt_pointer(value):
    _closed(value, ("record", "sourceRef", "rootRef"), "started-attempt pointer")
    record = validate_attempt(value["record"])
    for name, action in (("sourceRef", record["sourceActionId"]), ("rootRef", record["rootActionId"])):
        if validate_reference(value[name])["sourceRef"] != "trace:ultra-inherited-imagination-attempt:" + action:
            raise ValueError("original media started-attempt lost its actual ledger row")
    return value


def pending_imagination_namespace(value):
    """The original attempt declares DATA scope, never filesystem authority."""
    record = validate_attempt_pointer(value)["record"]
    return "inherited-imagination/" + record["rootExecutionId"] + "/" + record["rootActionId"]


def validate_storage_data(value, attempt):
    """Closed portable descriptor DATA; never local tokens/paths/permission."""
    record = validate_attempt_pointer(attempt)["record"]
    fields = {"format", "version", "operationId", "intentSha256", "ordinal", "role", "state", "logicalPath"}
    if type(value) is not dict or set(value) not in (fields, fields | {"retirement"}):
        raise ValueError("pending media storage DATA has another closed shape")
    if (value["format"] != "omni-ultra-native-media-storage-data" or type(value["version"]) is not int or value["version"] != 1
            or value["operationId"] != record["operationId"] or value["intentSha256"] != record["intentSha256"]
            or type(value["ordinal"]) is not int or not 0 <= value["ordinal"] <= _MAX
            or value["role"] not in ("canvas", "encoded", "artifact")
            or value["state"] not in ("planned", "reserved", "bound", "retired")
            or value["logicalPath"] != (None if value["role"] == "artifact" else "intermediates/" + str(value["ordinal"]) + ".activity")):
        raise ValueError("pending media storage DATA changed its original operation/logical address")
    if "retirement" in value:
        retirement = _closed(value["retirement"], ("format", "version", "kind", "executionId", "intentSha256", "targetSha256", "discardNonce"), "actual storage retirement DATA")
        if (value["state"] != "retired" or retirement["format"] != "omni-ultra-native-media-retirement" or retirement["version"] != 1
                or retirement["kind"] != "operator-discard" or type(retirement["executionId"]) is not str
                or re.fullmatch(r"[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}", retirement["executionId"], re.I) is None):
            raise ValueError("pending media retirement DATA changed its actual explicit-discard correlation")
        for name in ("intentSha256", "targetSha256"): _literal(retirement[name], _SHA, "discard retirement digest")
        _literal(retirement["discardNonce"], _ACTION, "discard retirement nonce")
    return value


def validate_no_backing_data(value, attempt, declarations):
    """Explicit backup absence DATA, never a live grant/zero-byte allocation."""
    record = validate_attempt_pointer(attempt)["record"]
    _closed(value, ("format", "version", "operationId", "intentSha256", "storageDataSha256", "entries"), "no-backing snapshot DATA")
    if (value["format"] != "omni-ultra-native-media-no-backing" or type(value["version"]) is not int or value["version"] != 1
            or value["operationId"] != record["operationId"] or value["intentSha256"] != record["intentSha256"]
            or type(value["entries"]) is not list or not value["entries"]):
        raise ValueError("pending media no-backing DATA changed its original snapshot correlation")
    _literal(value["storageDataSha256"], _SHA, "original pending descriptor bytes")
    previous = -1
    for entry in value["entries"]:
        _closed(entry, ("ordinal", "role", "logicalPath"), "no-backing logical entry")
        original = declarations.get(entry["ordinal"]) if type(entry["ordinal"]) is int else None
        if (original is None or entry["ordinal"] <= previous or entry["role"] not in ("canvas", "encoded")
                or entry["role"] != original["role"] or entry["logicalPath"] != original["logicalPath"]):
            raise ValueError("pending media no-backing DATA changed its original logical descriptor")
        previous = entry["ordinal"]
    return value


def validate_discard_target(value):
    """Reviewed routing DATA only; the private original holder is required."""
    _closed(value, ("format", "version", "brainId", "streamId", "neuralActionId", "operationId", "authorizationExecutionId",
        "intentSha256", "ownerNonce", "discardNonce", "temporaryFiles", "temporaryBytes", "preservedArtifactFiles", "preservedArtifactBytes", "targetSha256"), "explicit discard target")
    if value["format"] != "omni-ultra-native-media-discard-target" or type(value["version"]) is not int or value["version"] != 1:
        raise ValueError("native discard target has another DATA version")
    for name in ("brainId", "streamId"): _literal(value[name], _ID, name)
    for name in ("neuralActionId", "ownerNonce", "discardNonce"): _literal(value[name], _ACTION, name)
    for name in ("operationId", "intentSha256", "targetSha256"): _literal(value[name], _SHA, name)
    if (type(value["authorizationExecutionId"]) is not str or re.fullmatch(r"[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}", value["authorizationExecutionId"]) is None
            or any(type(value[name]) is not int or not 0 <= value[name] <= _MAX for name in
                ("temporaryFiles", "temporaryBytes", "preservedArtifactFiles", "preservedArtifactBytes"))
            or digest({key: item for key, item in value.items() if key != "targetSha256"}) != value["targetSha256"]):
        raise ValueError("native discard target changed its reviewed exact counts/correlation")
    return value


def _pending_identity(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_nlink


def _pending_unsafe(info):
    return stat.S_ISLNK(info.st_mode) or bool(int(getattr(info, "st_file_attributes", 0)) & 0x400)


class _PendingImaginationCensus:
    """Existing immutable-source stage owns this bounded DATA read/cleanup.

    A valid empty/absent namespace is represented by its ORIGINAL attempt;
    no new file, Parent, source grant or execution progress is manufactured.
    """
    def __init__(self, source, attempt):
        from .ultra_private_parent import UltraPrivateParentSource
        if type(source) is not UltraPrivateParentSource:
            raise TypeError("pending media DATA needs actual selected immutable-source custody")
        source.validate()
        self.root, self.namespace, self.stage = source.engine, pending_imagination_namespace(attempt), source._stage
        self.source, self.policy = source, source.policy
        self._source_origin = source, source._key, source.policy, source.engine, source._stage, source._thread
        self.attempt_sha256 = digest(validate_attempt_pointer(attempt))
        self.attempt = attempt
        self.storage_rows = {}
        self.external = {}  # ordinal -> [original row|None, original identity|None, raw SHA|None]
        self.no_backing, self.generated = set(), {}
        self.directories, self.missing, self.files = [], [], []
        self.active_file = [None, None]  # Original raw FD/FileIO custody, before any hash/read callback.
        self.copy_output = [None, None]
        self.copy_admissions = {}
        self.phase = "collecting"
        _PENDING_CENSUSES.add(self)
        self.stage.retain(self, "close")  # Before descriptors/admission, including failed collection cleanup.
        self.stage._source_guards.append(self)

    def _admit(self, byte_count, purpose):
        # Reuse the actual stage's retained high-water catalog custody. New
        # retained descriptors add to it; no temporary callback-only lease.
        self.stage.admit_catalog(self.stage._catalog_high_water + byte_count, purpose)

    def require_external_context(self, ledger):
        if (self not in _PENDING_CENSUSES or self.phase not in ("collecting", "complete")
                or self._source_origin != (self.source, self.source._key, self.source.policy, self.source.engine, self.source._stage, self.source._thread)
                or self.source._closed or self.source._transferred or self.policy is not self.source.policy
                or self.stage is not self.source._stage or self.policy.shared_ledger is not ledger
                or digest(validate_attempt_pointer(self.attempt)) != self.attempt_sha256):
            raise ValueError("pending media lost its original issued file-source census")
        record = self.attempt["record"]
        # The genuine existing source names the original DATA author. The
        # destination's real RCC may belong to a new Root and provides only
        # budget, never folder permission or an old token/PID revival.
        if self.source.parent_id != record["rootBrainId"]:
            raise ValueError("pending external media changed its actual original file-source author")
        self._directories_current()
        return record

    def _external_access(self, row):
        from .drive_pool import DrivePoolManager
        from .ultra_state_store import _safe_ancestors
        ledger = self.policy.shared_ledger
        record = self.require_external_context(ledger)
        if (type(row) is not tuple or len(row) != 13 or row[1:5] !=
                (record["rootBrainId"], record["operationId"], record["intentSha256"], self.namespace)
                or row[5] not in self.storage_rows or row[6] != self.storage_rows[row[5]]["role"]
                or row[6] not in ("canvas", "encoded") or row[12] not in ("prepared", "bound")):
            raise ValueError("pending media retained DATA has another original allocation descriptor")
        path = Path(row[8])
        if not path.is_absolute(): raise ValueError("pending media retained DATA has no real local path")
        if row[7] is not None:
            grant = next((value for value in ledger.authorized_drive_pools(record["rootBrainId"]) if value["pool_id"] == row[7]), None)
            if grant is None or path.parent.parent != Path(grant["backing_path"]):
                raise ValueError("pending media requires its CURRENT installation-local folder grant")
            DrivePoolManager.verify_grant(grant)
        else:
            try: local = path.relative_to(self.root).as_posix()
            except ValueError as error: raise ValueError("pending media local DATA escaped its original selected engine") from error
            if re.fullmatch(r"state/live-substrate-cache/[a-f0-9]{32}/media-(?:codec|activity)/[a-f0-9]{32}\.activity", local) is None:
                raise ValueError("pending media local DATA is outside its actual original activity namespace")
        _safe_ancestors(path.parent)
        parent = path.parent.lstat()
        if (_pending_unsafe(parent) or not stat.S_ISDIR(parent.st_mode) or (str(parent.st_dev), str(parent.st_ino)) != row[9:11]):
            raise ValueError("pending media lost its original retained backing directory")
        if ledger.native_media_data_record(self, row[5], expected=row) != row:
            raise ValueError("pending media original retained DATA row changed before read")
        return path

    def _external_hash(self, row, expected=None, checksum=None):
        if self.active_file[0] is not None: raise RuntimeError("pending external media cannot replace an active original read")
        path = self._external_access(row)
        try: before = path.lstat()
        except FileNotFoundError:
            if row[12] == "prepared" and row[11] is None and expected is None: return None, None
            raise
        identity = _pending_identity(before)
        if (_pending_unsafe(before) or not stat.S_ISREG(before.st_mode) or before.st_nlink != 1 or not 0 <= before.st_size <= _MAX
                or row[12] != "bound" or row[11] != "%d:%d" % identity[:2] or expected is not None and expected != identity):
            raise ValueError("pending external DATA is uncertain/unaliased rather than its original bound file")
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        self.active_file[0] = descriptor
        try:
            self.active_file[1] = os.fdopen(descriptor, "rb", buffering=0)
            if _pending_identity(os.fstat(descriptor)) != identity: raise ValueError("pending external DATA changed before its bounded read")
            raw_sha, remaining = hashlib.sha256(), before.st_size
            while remaining:
                self._external_access(row)  # CURRENT permission; an old retained token is never the grant.
                block = os.read(descriptor, min(65536, remaining))
                if not block: raise ValueError("pending external DATA ended before its original extent")
                raw_sha.update(block); remaining -= len(block)
            self._external_access(row)
            value = raw_sha.hexdigest()
            if (_pending_identity(os.fstat(descriptor)) != identity or _pending_identity(path.lstat()) != identity
                    or checksum is not None and checksum != value):
                raise ValueError("pending external DATA differs from its original bounded census")
            return identity, value
        finally: self._close_active_file()

    def _external_storage(self):
        local = {(directory.path / name).relative_to(self.root / self.namespace).as_posix() for directory, name, _before, _sha in self.files}
        local.update(self.no_backing)
        for ordinal, value in self.storage_rows.items():
            if value["logicalPath"] is None or value["logicalPath"] in local: continue
            ledger = self.policy.shared_ledger
            row = ledger.native_media_data_record(self, ordinal, original=True)
            self.external[ordinal] = [row, None, None]  # BEFORE any FS/open/read callback.
            if row is None:
                if value["state"] in ("planned", "retired"): continue
                raise ValueError("pending external media has no current local backing custody; retain, never omit original bytes")
            identity, checksum = self._external_hash(row)
            self.external[ordinal][1:] = [identity, checksum]

    def _no_backing_data(self, directory):
        storage = next((row for row in self.files if row[0] is directory and row[1] == "pending-files.jsonl"), None)
        for parent, name, before, checksum in self.files:
            match = _NO_BACKING_FILE.fullmatch(name) if parent is directory else None
            if match is None: continue
            if match.group(1) != checksum: raise ValueError("pending no-backing DATA changed its own content address")
            self._admit(before[2] * 24 + 196608, "pending media no-backing DATA parse")
            self._directories_current()
            descriptor = directory.open(name); self.active_file[0] = descriptor
            try:
                self.active_file[1] = os.fdopen(descriptor, "rb", buffering=0)
                if _pending_identity(os.fstat(descriptor)) != before: raise ValueError("no-backing DATA changed before its admitted read")
                raw = self.active_file[1].read(before[2] + 1)
                if (len(raw) != before[2] or hashlib.sha256(raw).hexdigest() != checksum
                        or _pending_identity(os.fstat(descriptor)) != before or _pending_identity(directory.stat(name)) != before):
                    raise ValueError("no-backing DATA changed across its original immutable census")
                value = validate_no_backing_data(json.loads(raw.decode("utf-8")), self.attempt, self.storage_rows)
                if storage is not None and value["storageDataSha256"] == storage[3]:
                    for entry in value["entries"]:
                        if self.storage_rows[entry["ordinal"]]["state"] != "reserved":
                            raise ValueError("no-backing DATA cannot replace a bound/unknown original allocation")
                        self.no_backing.add(entry["logicalPath"])
                # Historical DATA stays in the file inventory, never current permission.
            finally: self._close_active_file()

    def _generate_no_backing_data(self, directory):
        absent = [(ordinal, row) for ordinal, (row, before, _checksum) in self.external.items()
            if row is not None and before is None]
        if not absent: return
        storage = next((row for row in self.files if row[0] is directory and row[1] == "pending-files.jsonl"), None)
        if storage is None or any(row[12] != "prepared" or row[11] is not None or self.storage_rows[ordinal]["state"] != "reserved" for ordinal, row in absent):
            raise ValueError("no-backing DATA has no actual original reserved/prepared absence custody")
        self._admit(196608 + len(absent) * 4096, "pending media generated no-backing snapshot DATA")
        for ordinal, row in absent:
            if self.policy.shared_ledger.native_media_data_record(self, ordinal, expected=row) != row or self._external_hash(row) != (None, None):
                raise ValueError("no-backing DATA changed before its original snapshot")
        value = validate_no_backing_data({"format": "omni-ultra-native-media-no-backing", "version": 1,
            "operationId": self.attempt["record"]["operationId"], "intentSha256": self.attempt["record"]["intentSha256"],
            "storageDataSha256": storage[3], "entries": [{"ordinal": ordinal, "role": row[6],
                "logicalPath": self.storage_rows[ordinal]["logicalPath"]} for ordinal, row in sorted(absent)]}, self.attempt, self.storage_rows)
        data = (canonical(value) + "\n").encode("utf-8")
        checksum = hashlib.sha256(data).hexdigest()
        self.generated[self.namespace + "/pending-no-backing." + checksum + ".json"] = data, checksum

    def _directory(self, directory, *, membership=False):
        value = directory.stat()
        if _pending_unsafe(value) or not stat.S_ISDIR(value.st_mode):
            raise ValueError("pending media source is not a real selected directory")
        self.directories.append((directory, _pending_identity(value), membership))
        self._admit(4096 + len(str(directory.path)) * 8, "pending media retained directory descriptor")
        self._directories_current()
        return directory

    def _directories_current(self):
        for directory, before, membership in self.directories:
            current, named = directory.stat(), directory.path.lstat()
            if (_pending_unsafe(named) or not stat.S_ISDIR(named.st_mode)
                    or _pending_identity(current)[:2] != before[:2] or _pending_identity(named)[:2] != before[:2]
                    or membership and (_pending_identity(current) != before or _pending_identity(named) != before)):
                raise ValueError("declared pending media directory changed during DATA capture")
        for directory, name in self.missing:
            try: directory.stat(name)
            except FileNotFoundError: continue
            raise ValueError("declared pending media namespace changed after its empty/absent census")

    def _hash(self, directory, name, expected=None):
        if self.active_file[0] is not None: raise RuntimeError("pending media DATA read cannot recursively replace its original descriptor")
        self._directories_current()
        before = directory.stat(name)
        if (_pending_unsafe(before) or not stat.S_ISREG(before.st_mode) or before.st_nlink != 1
                or not 0 <= before.st_size <= _MAX or expected is not None and _pending_identity(before) != expected):
            raise ValueError("pending media DATA is not its exact unaliased regular file")
        descriptor = directory.open(name)
        self.active_file[0] = descriptor
        try:
            self.active_file[1] = os.fdopen(descriptor, "rb", buffering=0)
            if _pending_identity(os.fstat(descriptor)) != _pending_identity(before):
                raise ValueError("pending media DATA changed before bounded read")
            checksum, remaining = hashlib.sha256(), before.st_size
            while remaining:
                raw = os.read(descriptor, min(65536, remaining))
                if not raw: raise ValueError("pending media DATA ended before its exact census extent")
                checksum.update(raw); remaining -= len(raw)
            self._directories_current()
            if (_pending_identity(os.fstat(descriptor)) != _pending_identity(before)
                    or _pending_identity(directory.stat(name)) != _pending_identity(before)):
                raise ValueError("pending media DATA changed during bounded read")
            return _pending_identity(before), checksum.hexdigest()
        finally: self._close_active_file()

    def _close_active_file(self):
        descriptor, file = self.active_file
        if file is not None: file.close()
        elif descriptor is not None: os.close(descriptor)
        self.active_file[:] = [None, None]  # AFTER exact original close return ACK.

    def _storage_data(self, directory):
        """Read only bounded complete DATA rows; trailing partial bytes stay raw."""
        try: before = directory.stat("pending-files.jsonl")
        except FileNotFoundError: return
        if (_pending_unsafe(before) or not stat.S_ISREG(before.st_mode) or before.st_nlink != 1
                or not 0 <= before.st_size <= _MAX):
            raise ValueError("pending storage DATA descriptor is not its original regular file")
        descriptor = directory.open("pending-files.jsonl")
        self.active_file[0] = descriptor
        try:
            self.active_file[1] = os.fdopen(descriptor, "rb", buffering=0)
            original = _pending_identity(before)
            def current():
                self._directories_current()
                if (_pending_identity(os.fstat(descriptor)) != original
                        or _pending_identity(directory.stat("pending-files.jsonl")) != original):
                    raise ValueError("pending storage DATA descriptor changed during bounded parsing")
            current()
            pending, remaining = b"", before.st_size
            order = {"planned": 0, "reserved": 1, "bound": 2, "retired": 3}
            while remaining:
                block = os.read(descriptor, min(65536, remaining))
                if not block: raise ValueError("pending storage DATA descriptor ended before its original extent")
                remaining -= len(block)
                offset = 0
                while True:
                    newline = block.find(b"\n", offset)
                    if newline < 0:
                        pending += block[offset:]
                        if len(pending) > 65536:
                            raise ValueError("closed pending storage DATA row exceeds its bounded schema workspace")
                        break
                    part, pending = pending + block[offset:newline], b""
                    offset = newline + 1
                    if len(part) > 65536:
                        raise ValueError("closed pending storage DATA row exceeds its bounded schema workspace")
                    self.stage.admit_catalog(max(self.stage._catalog_high_water, len(part) * 24 + 196608),
                        "pending media closed DATA row parse workspace")
                    current()
                    value = validate_storage_data(json.loads(part.decode("utf-8")), self.attempt)
                    previous = self.storage_rows.get(value["ordinal"])
                    if previous is None:
                        if value["state"] != "planned": raise ValueError("pending storage DATA lost its original preallocation declaration")
                        self._admit(4096, "pending media portable storage DATA row")
                        current()
                    elif (previous["role"] != value["role"] or previous["logicalPath"] != value["logicalPath"]
                            or order[value["state"]] < order[previous["state"]]):
                        raise ValueError("pending storage DATA changed its original ordinal/role")
                    self.storage_rows[value["ordinal"]] = value
            current()  # A partial final row is raw retained DATA, never a permission or a completed step.
        finally: self._close_active_file()

    def collect(self):
        from .ultra_state_store import _Directory
        self._admit(196608, "pending media bounded DATA census/hash workspace")
        directory = self._directory(_Directory.root(self.root))
        components = self.namespace.split("/")
        for index, name in enumerate(components):
            self._directories_current()
            try: before = directory.stat(name)
            except FileNotFoundError:
                self.missing.append((directory, name)); self.phase = "complete"; self.validate(); return
            if _pending_unsafe(before) or not stat.S_ISDIR(before.st_mode):
                raise ValueError("pending media namespace traverses an unowned/reparse ancestor")
            directory = self._directory(directory.child(name), membership=index == len(components) - 1)

        self._storage_data(directory)

        def walk(current, kind):
            self._directories_current()
            with os.scandir(current.fd if current.fd is not None else current.path) as entries:
                for entry in entries:
                    name = entry.name
                    self._directories_current()
                    before = current.stat(name)
                    if kind == "root" and name in ("artifacts", "intermediates"):
                        if _pending_unsafe(before) or not stat.S_ISDIR(before.st_mode):
                            raise ValueError("pending media artifact directory is not a real owned child")
                        walk(self._directory(current.child(name), membership=True), name)
                        continue
                    if kind == "root": allowed = name in ("result.json", "pending-files.jsonl") or _NO_BACKING_FILE.fullmatch(name) is not None
                    elif kind == "artifacts": allowed = _PENDING_MEDIA.fullmatch(name) is not None or _PENDING_TEMPORARY.fullmatch(name) is not None
                    else: allowed = any(value["logicalPath"] == "intermediates/" + name for value in self.storage_rows.values())
                    if not allowed or _pending_unsafe(before) or not stat.S_ISREG(before.st_mode):
                        raise ValueError("unknown/reparse/special file in declared pending media namespace")
                    self._admit(4096 + len(str(current.path / name)) * 8, "pending media retained DATA file seal")
                    identity, checksum = self._hash(current, name)
                    self.files.append((current, name, identity, checksum))
            self._directories_current()

        walk(directory, "root")
        self._no_backing_data(directory)
        if self.storage_rows: self._external_storage()
        self._generate_no_backing_data(directory)
        self.phase = "complete"
        self.validate()

    def validate(self):
        if self.phase != "complete": raise ValueError("pending media DATA census is unfinished or retiring")
        self._directories_current()
        for directory, name, before, checksum in self.files:
            if self._hash(directory, name, before)[1] != checksum:
                raise ValueError("pending media DATA bytes changed after their original census")
        for ordinal, (row, before, checksum) in self.external.items():
            current = self.policy.shared_ledger.native_media_data_record(self, ordinal, expected=row)
            if current != row: raise ValueError("pending external DATA changed its original row/no-backing census")
            if row is not None and self._external_hash(row, before, checksum) != (before, checksum):
                raise ValueError("pending external DATA changed after its original census")
        self._directories_current()

    def entries(self):
        self.validate()
        for directory, name, before, checksum in self.files:
            path = directory.path / name
            yield path.relative_to(self.root).as_posix(), path, before[2], checksum
        for ordinal, (row, before, checksum) in self.external.items():
            if row is not None and before is not None:
                yield self.namespace + "/" + self.storage_rows[ordinal]["logicalPath"], Path(row[8]), before[2], checksum

    def generated_entries(self):
        self.validate()
        for name, (data, checksum) in self.generated.items():
            if type(data) is not bytes or hashlib.sha256(data).hexdigest() != checksum:
                raise ValueError("pending generated DATA changed its original immutable bytes")
            yield name, data, checksum

    def copy_external(self, stage, relative, physical, checksum):
        """SAME census/current access at the actual post-admission byte copy."""
        from .ultra_parent_rebind import _Stage
        from .ultra_state_store import _safe_ancestors
        if type(stage) is not _Stage or self.phase != "complete" or self.active_file[0] is not None or self.copy_output[0] is not None:
            raise ValueError("pending DATA copy needs its actual idle destination stage/census")
        selected = next(((ordinal, row, before, sha) for ordinal, (row, before, sha) in self.external.items()
            if row is not None and before is not None and Path(row[8]) == Path(physical)), None)
        if selected is None: raise ValueError("pending DATA copy has no original issued external file binding")
        ordinal, row, before, sha = selected
        prefix = self.root.relative_to(stage.source).as_posix()
        logical = self.namespace + "/" + self.storage_rows[ordinal]["logicalPath"]
        if relative != (prefix + "/" if prefix != "." else "") + logical or checksum != sha:
            raise ValueError("pending DATA copy changed its original logical source/checksum")
        self.validate()
        target = stage.destination / relative
        target.parent.mkdir(parents=True, exist_ok=True); _safe_ancestors(target.parent)
        admission = self.copy_admissions.get((stage, relative))
        if admission is None:
            admission = _PendingMediaSpillAdmission(_SPILL_ADMISSION_KEY, self, stage.resources.policy, before[2] + 65536,
                "pending native DATA private snapshot " + relative, stage=stage)
            self.copy_admissions[(stage, relative)] = admission
            stage.retain(admission)  # BEFORE the canonical lower grant/RETURN callback, including unknown admission.
        lease = admission.acquire()
        lease.bind_path(target)
        self._external_access(row)  # Recheck CURRENT access after the destination RCC callback.
        descriptor = os.open(physical, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)); self.active_file[0] = descriptor
        try:
            self.active_file[1] = os.fdopen(descriptor, "rb", buffering=0)
            if _pending_identity(os.fstat(descriptor)) != before:
                raise ValueError("pending DATA copy lost its exact original source FD")
            output = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
            self.copy_output[0] = output
            self.copy_output[1] = os.fdopen(output, "wb", buffering=0)
            digest, remaining = hashlib.sha256(), before[2]
            while remaining:
                self._external_access(row)
                block = os.read(descriptor, min(65536, remaining))
                if not block: raise ValueError("pending DATA source ended before its original copy extent")
                digest.update(block); remaining -= len(block)
                view = memoryview(block)
                while view:
                    written = self.copy_output[1].write(view)
                    if not written: raise OSError("pending DATA snapshot made no write progress")
                    view = view[written:]
            self.copy_output[1].flush(); os.fsync(output)
            self._external_access(row)
            if (digest.hexdigest() != sha or _pending_identity(os.fstat(descriptor)) != before
                    or _pending_identity(Path(physical).lstat()) != before):
                raise ValueError("pending DATA changed its original bytes during private snapshot")
        finally:
            self._close_copy_output()
            self._close_active_file()
        lease.commit(path=target)
        if self not in stage._source_guards: stage._source_guards.append(self)
        stage.remember(relative, expected=sha)

    def _close_copy_output(self):
        descriptor, file = self.copy_output
        if file is not None: file.close()
        elif descriptor is not None: os.close(descriptor)
        self.copy_output[:] = [None, None]

    def close(self):
        if self.phase == "closed": return
        self.phase = "retiring"
        self._close_copy_output()
        self._close_active_file()
        while self.directories:
            self.directories[-1][0].close(); self.directories.pop()
        self.files.clear(); self.missing.clear()
        self.storage_rows.clear(); self.attempt = None
        self.external.clear(); self.source = self.policy = self._source_origin = None
        self.no_backing.clear(); self.generated.clear()
        self.copy_admissions.clear()  # Actual destination stages retain their original admission/cleanup actors.
        self.stage = None
        self.phase = "closed"


def pending_imagination_snapshot_entries(source, attempt):
    """DATA-only inventory of the ORIGINAL declared, possibly empty scope."""
    namespace = pending_imagination_namespace(attempt)
    cache = source.__dict__.setdefault("_inherited_imagination_data_censuses", {})
    value = cache.get(namespace)
    if value is None:
        value = _PendingImaginationCensus(source, attempt)
        cache[namespace] = value
        value.collect()
    elif value.attempt_sha256 != digest(validate_attempt_pointer(attempt)):
        raise ValueError("pending media DATA census cannot replace its original attempt/operation binding")
    yield from value.entries()


def pending_imagination_file_census(source, physical):
    """Route ONLY an original privately captured external DATA binding."""
    from .ultra_private_parent import UltraPrivateParentSource
    if type(source) is not UltraPrivateParentSource: raise TypeError("pending DATA routing needs its actual immutable file source")
    stack, seen = [source], set()
    while stack:
        current = stack.pop()
        if id(current) in seen: continue
        seen.add(id(current)); current._require()
        for census in current.__dict__.get("_inherited_imagination_data_censuses", {}).values():
            if (type(census) is not _PendingImaginationCensus or census not in _PENDING_CENSUSES
                    or census.source is not current): raise ValueError("pending DATA lost its actual original census issuer")
            if any(row is not None and before is not None and Path(row[8]) == Path(physical) for row, before, _sha in census.external.values()):
                census.validate(); return census
        stack.extend(current._nested_copies); stack.extend(current._proof_copies)
    return None


def pending_imagination_generated_entries(source):
    """Derived no-backing DATA, materialized only in the NEW destination."""
    from .ultra_private_parent import UltraPrivateParentSource
    if type(source) is not UltraPrivateParentSource: raise TypeError("pending generated DATA needs its actual immutable source")
    source._require()
    for census in source.__dict__.get("_inherited_imagination_data_censuses", {}).values():
        if type(census) is not _PendingImaginationCensus or census not in _PENDING_CENSUSES or census.source is not source:
            raise ValueError("pending generated DATA lost its original issued census")
        yield from census.generated_entries()


def validate_selected_participant(value):
    """Closed original source DATA; never constructs a LIVE participant."""
    _closed(value, ("format", "version", "rootBrainId", "rootExecutionId", "rootTurnId", "sourceBrainId", "sourceTurnId",
        "sourceActionId", "rootActionId", "predictionRef", "predictionSha256", "intentSha256", "sourceIntentRef",
        "rootIntentRef", "sourceParent", "sourceMetadataSha256", "sourceConversation", "contributorAddresses"), "selected participant source")
    if value["format"] != "omni-ultra-selected-participant-source" or type(value["version"]) is not int or value["version"] != 1:
        raise ValueError("Ultra selected participant has another original data format")
    for name in ("rootBrainId", "rootTurnId", "sourceBrainId", "sourceTurnId"): _literal(value[name], _ID, name)
    for name in ("rootExecutionId", "predictionSha256", "intentSha256", "sourceMetadataSha256"): _literal(value[name], _SHA, name)
    for name in ("sourceActionId", "rootActionId"): _literal(value[name], _ACTION, name)
    expected = digest(["inherited-new-effect-1", value["rootBrainId"], value["rootExecutionId"], value["sourceActionId"]])[:32]
    if value["rootActionId"] != expected: raise ValueError("Ultra participant changed its actual Root/source action correlation")
    for name, suffix in (("predictionRef", "ultra-action-prediction:" + value["sourceActionId"]),
            ("sourceIntentRef", "ultra-inherited-imagination-intent:" + value["sourceActionId"]),
            ("rootIntentRef", "ultra-inherited-imagination-intent:" + value["rootActionId"])):
        reference = validate_reference(value[name])
        if reference["sourceRef"] != "trace:" + suffix: raise ValueError("Ultra participant changed its original trace author")
    from .ultra_connected_complete_header import _parent
    _parent(value["sourceParent"], value["sourceBrainId"])
    conversation = _closed(value["sourceConversation"], ("format", "formatVersion", "totalEntries", "messageCount", "actionCount",
        "traceCount", "attentionEpoch", "headSequence", "headSha256"), "selected participant original ledger head")
    if (conversation["format"] != "omni-neural-conversation-ledger" or type(conversation["formatVersion"]) is not int
            or conversation["formatVersion"] != 1
            or any(type(conversation[name]) is not int or not 0 <= conversation[name] <= _MAX for name in
                ("totalEntries", "messageCount", "actionCount", "traceCount", "attentionEpoch", "headSequence"))
            or conversation["totalEntries"] != conversation["headSequence"]
            or sum(conversation[name] for name in ("messageCount", "actionCount", "traceCount")) != conversation["totalEntries"]
            or any(value[name]["sequence"] > conversation["headSequence"] or value[name]["attentionEpoch"] > conversation["attentionEpoch"]
                for name in ("predictionRef", "sourceIntentRef"))):
        raise ValueError("Ultra participant original rows are outside their actual committed source head")
    _literal(conversation["headSha256"], _SHA, "selected source ledger head SHA")
    addresses = value["contributorAddresses"]
    if (type(addresses) is not list or not addresses or any(type(address) is not list or len(address) != 2
            or any(type(part) is not str or not part or "\0" in part or len(part.encode("utf-8")) > 4096 for part in address)
            for address in addresses) or len({tuple(address) for address in addresses}) != len(addresses)):
        raise ValueError("Ultra selected participant lost its exact original qualified contributor addresses")
    return value


def validate_delivery(value):
    _closed(value, ("format", "version", "brainId", "inheritedExecutionId", "turnId", "rootActionId", "sourceBrainId",
        "sourceTurnId", "sourceActionId", "intentSha256", "artifactSha256", "resultSha256", "authorizationExecutionId",
        "jobId", "artifactPath", "artifactBytes"), "delivery target")
    if value["format"] != "omni-ultra-inherited-imagination-delivery" or type(value["version"]) is not int or value["version"] != 1:
        raise ValueError("inherited imagination delivery has another protocol version")
    for key in ("brainId", "turnId", "sourceBrainId", "sourceTurnId", "jobId"): _literal(value[key], _ID, key)
    for key in ("inheritedExecutionId", "intentSha256", "artifactSha256", "resultSha256"): _literal(value[key], _SHA, key)
    for key in ("rootActionId", "sourceActionId"): _literal(value[key], _ACTION, key)
    if (type(value["authorizationExecutionId"]) is not str
            or re.fullmatch(r"[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}", value["authorizationExecutionId"], re.I) is None
            or value["artifactPath"] not in {"artifacts/" + value["artifactSha256"] + suffix for suffix in (".png", ".wav", ".mp4")}
            or type(value["artifactBytes"]) is not int or not 0 < value["artifactBytes"] <= _MAX):
        raise ValueError("inherited imagination delivery changed its actual execution/output identity")
    return value


def native_data_operation_id(brain_id, execution_id, action_id, authorization_id):
    """Stable DATA correlation only; this digest never issues a live owner."""
    _literal(brain_id, _ID, "original root")
    _literal(execution_id, _SHA, "original inherited execution")
    _literal(action_id, _ACTION, "original root action")
    if type(authorization_id) is not str or re.fullmatch(r"[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}", authorization_id, re.I) is None:
        raise ValueError("native data operation has another original Main authorization")
    return digest(["native-inherited-imagination-data-1", brain_id, execution_id, action_id, authorization_id])


def native_tool_claim_id(brain_id, turn_id, action_id):
    """Same existing Main native claim locator; not permission/owner proof."""
    _literal(brain_id, _ID, "claim root"); _literal(turn_id, _ID, "claim turn"); _literal(action_id, _ACTION, "claim action")
    value = digest(["omni-main-native-effect-1", brain_id, turn_id, action_id])[:32]
    return value[:8] + "-" + value[8:12] + "-8" + value[13:16] + "-" + format(8 + int(value[16], 16) % 4, "x") + value[17:20] + "-" + value[20:]


def checked_data_file(path, *, size, sha256, policy):
    """Declared data artifact only: hardlink aliases are NOT Store grants."""
    from .ultra_state_store import _safe_ancestors, _unsafe_link
    path = Path(path); _safe_ancestors(path.parent)
    before = path.lstat()
    identity = lambda value: (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns)
    if not stat.S_ISREG(before.st_mode) or _unsafe_link(before) or before.st_size != size:
        raise ValueError("declared native artifact/result is not its exact regular data file")
    with os.fdopen(os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)), "rb", buffering=0) as handle:
        if identity(os.fstat(handle.fileno())) != identity(before): raise ValueError("native data source changed before open")
        with policy.reserve_ram(131072, "native inherited artifact bounded file-protocol hash window"):
            if identity(os.fstat(handle.fileno())) != identity(before) or identity(path.lstat()) != identity(before):
                raise ValueError("native data source changed across its file-protocol admission")
            checksum = hashlib.sha256()
            for block in iter(lambda: handle.read(65536), b""): checksum.update(block)
            if (checksum.hexdigest() != sha256 or identity(os.fstat(handle.fileno())) != identity(before)
                    or identity(path.lstat()) != identity(before)):
                raise ValueError("native data source lost its original declared hash/identity")
    return identity(before), sha256


__all__ = ["CHOICE_FORMAT", "INTENT_FORMAT", "ARTIFACT_FORMAT", "canonical", "digest", "validate_reference",
    "validate_choice", "validate_intent", "validate_artifact", "validate_choice_pointer", "validate_intent_pointer", "validate_delivery", "checked_data_file",
    "native_data_operation_id", "native_tool_claim_id"]
