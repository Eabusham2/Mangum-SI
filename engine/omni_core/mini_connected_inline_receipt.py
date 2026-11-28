"""Same-owner terminal media recovery, independent of the live neural draft."""

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

from .mini_connected_sources import _record
from .persistence import atomic_write_bytes
from .ultra_inherited_imagination_files import native_tool_claim_id
from .ultra_state_store import _safe_ancestors
from .ultra_whole_brain_catalog import _identity, _owned_fd


DIRECTORY = ".mini-connected-inline-receipts"
FORMAT = "omni-mini-connected-inline-artifact"
_UUID = r"[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}"
_ID = r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}"
_HASH = r"[a-f0-9]{64}"
_LIMIT = 65536
_ASSET = {("image", "image/png"): ".png", ("audio", "audio/wav"): ".wav",
    ("video", "video/mp4"): ".mp4", ("video", "image/apng"): ".png"}
_FIELDS = ("brainId", "modality", "mimeType", "artifactSha256", "shape", "seed", "randomlyInitialized",
    "initialization", "trainingSteps", "ideaSeed", "qualityNote", "mediaOutputPlan", "mediaOutput", "containerFallback",
    "synchronizedAudio", "mediaTimeline", "generationPerformance", "inlineExecutionDevice", "authoritativeAcceleratorIsolated",
    "neuralActionId", "generatedDuringChat")


def _valid(value, expression):
    return type(value) is str and re.fullmatch(expression, value) is not None


def _intent_record(engine, filename, policy):
    relative = "operational-tool-intents/" + filename
    path = Path(engine) / relative
    _safe_ancestors(path.parent)
    before = path.lstat()
    if before.st_nlink != 1 or not 1 <= before.st_size <= _LIMIT:
        raise ValueError("Connected Mini authorization is not bounded owned metadata")
    with _record(engine, relative, policy) as (value, stamp):
        if _identity(path.lstat()) != _identity(before):
            raise ValueError("Connected Mini authorization changed its original file")
        return value, stamp


def previously_claimed_inline_effect(engine, brain_id, turn_id, action_id):
    """Presence blocks a second producer; it does not prove success or grant anything."""
    try:
        directory = Path(engine) / "operational-tool-intents"
        _safe_ancestors(directory)
        claim = directory / (native_tool_claim_id(brain_id, turn_id, action_id) + ".json")
        claim.lstat()
        return True
    except FileNotFoundError:
        return False
    except (ValueError, OSError):
        return True  # Unknown prior custody is not a safe replay boundary.


def checked_inline_intent(engine, brain_id, turn_id, action_id, execution_id, request_id, arguments_sha, policy):
    """Return original pre-effect binding only after the exact Main claim verifies."""
    if not _valid(execution_id, _UUID) or not _valid(request_id, _ID) or not _valid(arguments_sha, _HASH):
        raise ValueError("Connected Mini inline intent lost its original Main authorization")
    claim_id = native_tool_claim_id(brain_id, turn_id, action_id)
    original, stamp = _intent_record(engine, execution_id + ".json", policy)
    claim, _ = _intent_record(engine, claim_id + ".json", policy)
    expected = {"format": "omni-authorized-tool-intent", "formatVersion": 1,
        "state": "authorized-before-side-effects", "id": execution_id, "brainId": brain_id, "requestId": request_id,
        "toolId": "modality.imagine", "action": "generate", "argumentSha256": arguments_sha,
        "chatTurnId": turn_id, "neuralActionId": action_id, "rawArgumentValuesRetained": False}
    binding = original.get("nativeEffect")
    retained = {"format": "omni-main-native-tool-intent", "version": 1, "brainId": brain_id,
        "chatTurnId": turn_id, "nativeActionId": action_id}
    if (execution_id == claim_id or any(original.get(key) != value for key, value in expected.items())
            or type(original.get("formatVersion")) is not int or original.get("rawArgumentValuesRetained") is not False
            or original.get("nativeClaim") is not None or original.get("resolvedPlugin") is not None
            or original.get("permission") not in ("ask", "auto", "full") or type(binding) is not dict
            or set(binding) != set(retained) | {"actionEventId", "invocationSha256"} or type(binding.get("version")) is not int
            or any(binding.get(key) != value for key, value in retained.items())
            or not _valid(binding.get("actionEventId"), _ID) or not _valid(binding.get("invocationSha256"), _HASH)
            or claim != {**original, "id": claim_id, "nativeClaim": {"format": "omni-main-native-tool-intent-claim",
                "version": 1, "executionId": execution_id, "intentSha256": stamp}}):
        raise ValueError("Connected Mini authorization does not own the exact original inline effect")
    return {"executionId": execution_id, "requestId": request_id, "argumentSha256": arguments_sha,
        "intentSha256": stamp, "binding": binding}


def prepare_inline_receipt(brain, mount, original, destination, result, identity, job_id):
    graph = mount.checkpoint.selected_root.get("architectureSha256")
    epoch = brain._attention_epoch()
    asset = _ASSET.get((result.get("modality"), result.get("mimeType")))
    if (not _valid(graph, _HASH) or type(epoch) is not int or not 0 <= epoch < 2**53
            or not _valid(job_id, _ID) or asset is None or not _valid(destination.name, r"(?:[a-f0-9]{32}|[a-f0-9]{64})" + re.escape(asset))
            or destination.parent != brain.engine_path / "artifacts" or not 0 < identity[2] < 2**53):
        raise ValueError("Connected Mini inline receipt lost its original graph/job/artifact")
    return {"format": FORMAT, "version": 1, "executionId": original["executionId"],
        "intentSha256": original["intentSha256"], "binding": original["binding"], "architectureSha256": graph,
        "attentionEpoch": epoch, "jobId": job_id, "artifactPath": "artifacts/" + destination.name,
        "artifactBytes": identity[2], "artifactIdentity": [str(identity[0]), str(identity[1]), str(identity[3])],
        "output": {key: result[key] for key in _FIELDS if key in result}}


def _sync_directory(path):
    if os.name == "nt":  # Windows does not support a CRT directory FD for fsync.
        return
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def commit_inline_receipt(brain, mount, original, receipt, artifact, identity):
    """Commit after the actual rename/audit. A retry can only settle these bytes."""
    mount.require_owner()
    binding = original["binding"]
    if (receipt["architectureSha256"] != mount.checkpoint.selected_root.get("architectureSha256")
            or receipt["attentionEpoch"] != brain._attention_epoch()
            or checked_inline_intent(brain.engine_path, brain.brain_id, binding["chatTurnId"], binding["nativeActionId"],
                original["executionId"], original["requestId"], original["argumentSha256"], brain.resource_policy) != original):
        raise ValueError("Connected Mini terminal artifact lost its original graph/epoch/intent")
    receipt.setdefault("finishedAt", datetime.now(timezone.utc).isoformat(timespec="milliseconds"))
    raw = json.dumps(receipt, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    if len(raw) > _LIMIT:
        raise ValueError("Connected Mini inline output metadata is not bounded")
    root = brain.engine_path / DIRECTORY
    _safe_ancestors(brain.engine_path)
    _safe_ancestors(artifact.parent)
    root.mkdir(mode=0o700, exist_ok=True)
    _safe_ancestors(root)
    path = root / (original["executionId"] + ".json")
    with _owned_fd(brain.engine_path, receipt["artifactPath"], identity[2]) as fd:
        if _identity(os.fstat(fd))[:4] != identity or artifact != brain.engine_path / receipt["artifactPath"]:
            raise ValueError("Connected Mini terminal artifact changed before syncing")
        if os.name == "nt":
            # The CRT commit on Windows uses a writable handle; do not alter its bytes.
            writable = os.open(artifact, os.O_RDWR | getattr(os, "O_BINARY", 0))
            try:
                if _identity(os.fstat(writable))[:4] != identity:
                    raise ValueError("Connected Mini terminal artifact changed before its writable sync")
                os.fsync(writable)
            finally:
                os.close(writable)
        else:
            os.fsync(fd)
    _sync_directory(artifact.parent)
    if os.path.lexists(path):
        with _owned_fd(brain.engine_path, DIRECTORY + "/" + path.name, len(raw)) as fd:
            if os.read(fd, len(raw) + 1) != raw:
                raise ValueError("Connected Mini terminal artifact receipt has another original outcome")
    else:
        # The exclusive native owner is the only writer; the receipt is never
        # borrowed by another Worker to resume work or regenerate an artifact.
        atomic_write_bytes(path, raw)
    _sync_directory(root)
    _sync_directory(brain.engine_path)
