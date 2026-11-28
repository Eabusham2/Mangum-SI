"""Installation-private source exclusions, never restored from brain backups."""
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import re
import stat


_SHA = re.compile(r"[a-f0-9]{64}\Z")
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
_MAX = (1 << 53) - 1
STORES = {"host-message", "host-trace", "host-action", "host-evidence", "activity-journal",
    "native-message", "native-trace", "native-action"}


class SourceCleanupRequired(RuntimeError):
    def __init__(self, message):
        self.data = {"sourceCleanupRequired": True, "automaticRelearningBlocked": True,
            "ordinaryLoadAllowed": False, "cleanupOnlyColdRecoveryAvailable": False}
        super().__init__(message)


def canonical_sha256(value):
    digest = hashlib.sha256()
    for part in json.JSONEncoder(sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).iterencode(value):
        digest.update(part.encode("utf-8"))
    return digest.hexdigest()


def _integer(value, minimum=0):
    if type(value) is not int or not minimum <= value <= _MAX: raise ValueError("invalid private unlearning extent")
    return value


def _sha(value):
    if type(value) is not str or not _SHA.fullmatch(value): raise ValueError("invalid private unlearning checksum")
    return value


def _text(value):
    if (type(value) is not str or not value or any(ord(c) < 32 or ord(c) == 127 or 0xD800 <= ord(c) <= 0xDFFF for c in value)):
        raise ValueError("invalid private unlearning source identity")
    return value


def validate_selection(row):
    fields = {"store", "id", "logicalId", "sha256", "replacementSha256", "spans", "suppress", "collapseGroupId", "turnId", "eligibilityOnly"}
    if (type(row) is not dict or not {"store", "id", "logicalId", "sha256"} <= set(row)
            or set(row) - fields or row["store"] not in STORES):
        raise ValueError("invalid private unlearning source selection")
    _text(row["id"]); _text(row["logicalId"]); _sha(row["sha256"])
    if "turnId" in row: _text(row["turnId"])
    if "eligibilityOnly" in row and (row["eligibilityOnly"] is not True or "replacementSha256" in row
            or "spans" in row or row.get("suppress") is not True):
        raise ValueError("eligibility-only sources cannot authorize a physical replacement")
    if "replacementSha256" in row: _sha(row["replacementSha256"])
    if "suppress" in row and row["suppress"] is not True: raise ValueError("invalid private source suppression")
    if "collapseGroupId" in row and not _ID.fullmatch(_text(row["collapseGroupId"])):
        raise ValueError("invalid private collapse group")
    if "spans" in row:
        spans = row["spans"]
        if type(spans) is not list or not spans: raise ValueError("private source spans must be explicit")
        previous = 0
        for span in spans:
            if (type(span) is not dict or not {"start", "end", "textSha256"} <= set(span)
                    or set(span) - {"start", "end", "textSha256", "placeholder"}):
                raise ValueError("invalid private source span")
            start, end = _integer(span["start"]), _integer(span["end"])
            if start < previous or end <= start: raise ValueError("private source spans overlap or are empty")
            previous = end; _sha(span["textSha256"])
            if "placeholder" in span and type(span["placeholder"]) is not bool: raise ValueError("invalid private source placeholder")
    if not row.get("suppress") and not row.get("spans"): raise ValueError("private source selection has no removal")
    return row


def validate_cutoffs(value):
    if type(value) is not dict or set(value) - {"hostConversation", "nativeConversation", "nativeReplay", "nativeReplaySources"}:
        raise ValueError("invalid private source cutoffs")
    for key in ("hostConversation", "nativeConversation"):
        if key not in value: continue
        row = value[key]
        if (type(row) is not dict or not {"headSequence", "headSha256"} <= set(row)
                or set(row) - {"headSequence", "headSha256", "suffixStartSequence"}): raise ValueError("invalid private conversation cutoff")
        _integer(row["headSequence"]); _sha(row["headSha256"])
        if "suffixStartSequence" in row and not 1 <= _integer(row["suffixStartSequence"]) <= row["headSequence"]:
            raise ValueError("invalid private suffix cutoff")
    rows = ([value["nativeReplay"]] if "nativeReplay" in value else [])
    parents = value.get("nativeReplaySources", [])
    if type(parents) is not list: raise ValueError("invalid private parent replay cutoffs")
    seen = set()
    for row in parents:
        source = _text(row.get("sourceId") if type(row) is dict else None)
        if source in seen: raise ValueError("duplicate private parent replay cutoff")
        seen.add(source)
    for row in (*rows, *parents):
        if (type(row) is not dict or not {"maxSequence", "checkpointSha256", "count"} <= set(row)
                or set(row) - {"maxSequence", "checkpointSha256", "count", "sourceId"}): raise ValueError("invalid private replay cutoff")
        _integer(row["maxSequence"]); _integer(row["count"]); _sha(row["checkpointSha256"])
    return value


def validate_fence(value, brain_id):
    required = {"format", "version", "brainId", "revision", "statusRevision", "operationId", "state", "chatConsent",
        "selected", "cutoffs", "selectionSha256", "hostClean", "nativeClean", "unknownReplayState", "createdAt", "updatedAt"}
    if (type(value) is not dict or set(value) != required or value["format"] != "omni-unlearning-source-fence"
            or type(value["version"]) is not int or value["version"] != 1 or value["brainId"] != brain_id
            or value["state"] not in ("selecting", "committing", "complete", "blocked")
            or value["chatConsent"] not in ("pending", "accepted", "declined")
            or value["unknownReplayState"] not in ("none", "unresolved", "resolved")
            or type(value["hostClean"]) is not bool or type(value["nativeClean"]) is not bool
            or type(value["selected"]) is not list): raise ValueError("invalid installation-private unlearning fence")
    _integer(value["revision"], 1); _integer(value["statusRevision"], 1)
    if not _ID.fullmatch(_text(value["operationId"])): raise ValueError("invalid private unlearning operation")
    for row in value["selected"]: validate_selection(row)
    validate_cutoffs(value["cutoffs"]); _text(value["createdAt"]); _text(value["updatedAt"])
    expected = canonical_sha256({key: value[key] for key in ("brainId", "revision", "selected", "cutoffs", "unknownReplayState")})
    if _sha(value["selectionSha256"]) != expected: raise ValueError("private unlearning selection checksum mismatch")
    if value["state"] == "complete" and (not value["hostClean"] or not value["nativeClean"] or value["chatConsent"] == "pending"):
        raise ValueError("private unlearning completion is uncommitted")
    return value


def read_source_fence(brain_id, *, policy=None, expected_file_sha256=None, marker=None):
    if type(brain_id) is not str or not _ID.fullmatch(brain_id): raise ValueError("invalid private fence owner")
    root = os.environ.get("OMNI_UNLEARNING_SOURCE_FENCE_ROOT")
    if not root:
        if marker is not None: raise SourceCleanupRequired("saved unlearning exclusions require their trusted installation policy root")
        return None
    directory = Path(root)
    if not directory.is_absolute() or directory.is_symlink(): raise ValueError("private unlearning root is unsafe")
    path = directory / (brain_id + ".json")
    try: before = path.stat(follow_symlinks=False)
    except FileNotFoundError:
        if marker is not None or expected_file_sha256 is not None: raise SourceCleanupRequired("private unlearning policy is missing")
        return None
    if not stat.S_ISREG(before.st_mode) or path.is_symlink(): raise ValueError("private unlearning policy is not a regular file")
    reserve = getattr(policy, "reserve_ram", None)
    with reserve(before.st_size * 16 + 65536, "Installation-private unlearning source policy") if callable(reserve) else nullcontext():
        raw = path.read_bytes()
        after = path.stat(follow_symlinks=False)
        signature = lambda value: (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns)
        if signature(before) != signature(after): raise RuntimeError("private unlearning policy changed during its read")
        if expected_file_sha256 is not None and hashlib.sha256(raw).hexdigest() != _sha(expected_file_sha256):
            raise RuntimeError("private unlearning file differs from its exact approved bytes")
        value = json.loads(raw)
        return validate_fence(value, brain_id)


def marker_for(fence):
    return {"revision": fence["revision"], "selectionSha256": fence["selectionSha256"]}


def validate_source_fence_marker(value):
    if type(value) is not dict or set(value) != {"revision", "selectionSha256"}:
        raise ValueError("saved unlearning exclusion marker is not exact")
    _integer(value["revision"], 1)
    _sha(value["selectionSha256"])
    return dict(value)


def require_brain_source_fence(brain):
    marker = getattr(brain, "unlearningSourceFence", None)
    if marker is None and not os.environ.get("OMNI_UNLEARNING_SOURCE_FENCE_ROOT"): return None
    fence = read_source_fence(brain.brain_id, policy=getattr(brain, "resource_policy", None), marker=marker)
    if fence is None: return None
    from .unlearning_private import permits_brain
    if permits_brain(brain, fence): return fence
    if (fence["state"] != "complete" or not fence["hostClean"] or not fence["nativeClean"]
            or marker != marker_for(fence)):
        raise SourceCleanupRequired("this neural operation waits for its exact committed unlearning source cleanup")
    from .unlearning_ledger import assert_native_selections_applied
    try: assert_native_selections_applied(brain.conversation, fence["selected"])
    except RuntimeError as error: raise SourceCleanupRequired(str(error)) from error
    return fence


def require_snapshot_source_fence(brain_id, metadata, engine_path=None, *, policy=None):
    marker = metadata.get("unlearningSourceFence")
    fence = read_source_fence(brain_id, marker=marker, policy=policy)
    if fence is None: return
    if (fence["state"] != "complete" or not fence["hostClean"] or not fence["nativeClean"] or marker != marker_for(fence)):
        raise SourceCleanupRequired("saved state predates committed unlearning source exclusions; explicit source cleanup is required")
    if engine_path is not None:
        from .unlearning_ledger import assert_persisted_native_selections_applied
        try:
            if metadata.get("format") == "omni-mini-connected-engine":
                from .mini_connected_application_state import verify_mini_connected_source_exclusions
                verify_mini_connected_source_exclusions(Path(engine_path), metadata, fence["selected"], policy=policy)
            else:
                assert_persisted_native_selections_applied(Path(engine_path) / "conversation.sqlite3", fence["selected"])
        except RuntimeError as error: raise SourceCleanupRequired(str(error)) from error
    return fence


def source_blocked(brain, *, logical_ids=(), hashes=(), turn_ids=()):
    fence = require_brain_source_fence(brain)
    if fence is None: return False
    ids, digests, turns = set(logical_ids), set(hashes), set(turn_ids)
    matched = any(row["id"] in ids or row["logicalId"] in ids or row["sha256"] in digests or row.get("turnId") in turns
        or any(span["textSha256"] in digests for span in row.get("spans", ())) for row in fence["selected"])
    if matched: return True
    ledger = getattr(brain, "conversation", None)
    if ledger is not None:
        for digest in digests:
            if ledger.connection.execute("SELECT 1 FROM unlearning_learning_exclusions WHERE source_text_sha256=? LIMIT 1", (digest,)).fetchone() is not None:
                return True
    return False


def reject_source(brain, *, logical_ids=(), hashes=(), turn_ids=()):
    if source_blocked(brain, logical_ids=logical_ids, hashes=hashes, turn_ids=turn_ids):
        raise RuntimeError("this source was excluded by an explicit unlearning request and cannot be learned automatically")


__all__ = ["canonical_sha256", "validate_selection", "validate_cutoffs", "validate_fence", "read_source_fence",
    "marker_for", "require_brain_source_fence", "require_snapshot_source_fence", "source_blocked", "reject_source", "SourceCleanupRequired"]
