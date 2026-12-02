"""The selected format-9 bounded dialogue ring, never reconstructed from text."""

from dataclasses import dataclass
from datetime import datetime
import json
import re
import struct

from .mini_connected_layout import is_mini_connected_digest
from .recent_token_activity import RecentTokenActivity, token_hash


_DDL = """CREATE TABLE mini_connected_controller_state (
    slot INTEGER PRIMARY KEY CHECK (slot=1), schema_version INTEGER NOT NULL CHECK (schema_version=1),
    brain_id TEXT NOT NULL, max_seq_len INTEGER NOT NULL, inference_count INTEGER NOT NULL,
    tokens BLOB NOT NULL, activity TEXT NOT NULL, current_context TEXT NOT NULL
)"""
_TABLE = "mini_connected_controller_state"
_SAFE = (1 << 53) - 1
_AFTERIMAGE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}\Z")


def _schema(db):
    rows = db.execute("SELECT type,name,sql FROM sqlite_schema WHERE lower(name)=? OR lower(tbl_name)=?",
        (_TABLE, _TABLE)).fetchall()
    if not rows:
        return False
    if (len(rows) != 1 or rows[0][:2] != ("table", _TABLE) or not isinstance(rows[0][2], str)
            or " ".join(rows[0][2].split()) != " ".join(_DDL.split())):
        raise ValueError("Connected Mini controller state table schema differs")
    return True


def _int(value, maximum=_SAFE):
    return type(value) is int and 0 <= value <= maximum


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


@dataclass
class _SelectedControllerState:
    # Clear the verified raw row immediately after attachment so old tokens
    # cannot become a second retained ring after the live controller cools.
    row: tuple | None


def capture_mini_connected_controller_state(db, brain_id, policy, extent):
    """Capture only from the already verified selected SQLite clone, before writers open."""
    if not _schema(db):
        return None
    record = db.execute("SELECT slot,schema_version,brain_id,max_seq_len,inference_count,"
        "length(tokens),length(CAST(activity AS BLOB)),length(CAST(current_context AS BLOB)) "
        "FROM mini_connected_controller_state LIMIT 2").fetchall()
    if len(record) != 1:
        raise ValueError("Connected Mini controller state requires exactly one selected row")
    slot, version, owner, capacity, count, token_bytes, activity_bytes, context_bytes = record[0]
    if ((slot, version) != (1, 1) or owner != brain_id or not _int(capacity) or capacity < 8 or not _int(count)
            or not _int(token_bytes, min(extent, capacity * 2)) or token_bytes % 2
            or not _int(activity_bytes, min(extent, 512 + 256 * (token_bytes // 2)))
            or not _int(context_bytes, min(extent, 2048))):
        raise ValueError("Connected Mini controller state owner, capacity or selected extent differs")
    with policy.reserve_ram(65536 + 4 * (token_bytes + activity_bytes + context_bytes), "Connected Mini selected controller row"):
        payload = db.execute("SELECT tokens,activity,current_context FROM mini_connected_controller_state WHERE slot=1").fetchone()
    if payload is None or tuple(type(value) for value in payload) != (bytes, str, str):
        raise ValueError("Connected Mini selected controller state payload fields differ")
    return _SelectedControllerState((owner, capacity, count, *payload))


def _require_controller(brain, stores):
    mount = brain._mini_connected_mount
    mount.require_owner()
    if (mount.retiring or stores is not mount.application_stores or brain.conversation is not stores.conversation_ledger
            or brain.paged_working_memory is not stores.paged_working_memory
            or brain.resource_policy is not stores.policy or brain.brain_id != stores.conversation_ledger.brain_id
            or brain.brain_id != stores.engine.parent.name or brain.decoder is not mount.checkpoint.decoder
            or not _int(brain.config.max_seq_len) or brain.config.max_seq_len != brain.decoder.config.max_seq_len
            or brain.config.max_seq_len < 8 or brain.config.vocab_size != brain.tokenizer.vocab_size):
        raise ValueError("Connected Mini controller state needs its original owner and exact runtime context capacity")
    return mount


def _validate_state(brain, tokens, raw_activity, current, count):
    config = brain.config
    if (type(tokens) is not list or len(tokens) > config.max_seq_len
            or any(not _int(token, config.vocab_size - 1) for token in tokens) or not _int(count)):
        raise ValueError("Connected Mini controller state tokens or inference count are invalid")
    activity = RecentTokenActivity.from_state(raw_activity, tokens, human_id=brain.tokenizer.human_id)
    if (type(raw_activity) is not dict or raw_activity.get("rawTextStored") is not False
            or raw_activity.get("rawTokenIdsStored") is not False or activity.metadata(tokens) != raw_activity
            or any(span["afterimageId"] and not _AFTERIMAGE.fullmatch(span["afterimageId"]) for span in activity.spans)):
        raise ValueError("Connected Mini controller state needs exact stock recent token activity")
    required = {"tokenCount", "tokenHash", "sensorySlots", "updatedAt"}
    recent_keys = {"recentTokenCount", "recentTokenHash"}
    keys = set(current) if type(current) is dict else set()
    if (not required <= keys <= required | recent_keys | {"freshAttentionEpoch"}
            or not _int(current["tokenCount"], config.max_seq_len)
            or (current["tokenHash"] != "" if current["tokenCount"] == 0 else not is_mini_connected_digest(current["tokenHash"]))
            or not _int(current["sensorySlots"], config.working_memory_slots)
            or ("freshAttentionEpoch" in current and (not _int(current["freshAttentionEpoch"])
                or current["freshAttentionEpoch"] != brain._attention_epoch()))):
        raise ValueError("Connected Mini controller state current context bindings differ")
    if (recent_keys & keys or tokens) and (not recent_keys <= keys
            or not _int(current["recentTokenCount"], len(tokens)) or current["recentTokenCount"] != len(tokens)
            or current["recentTokenHash"] != token_hash(tokens)):
        raise ValueError("Connected Mini controller state current context bindings differ")
    stamp = current["updatedAt"]
    try:
        if (type(stamp) is not str or not 1 <= len(stamp) <= 64
                or datetime.fromisoformat(stamp.replace("Z", "+00:00")).tzinfo is None):
            raise ValueError
    except ValueError:
        raise ValueError("Connected Mini controller state needs its actual context timestamp") from None
    return activity


def write_mini_connected_controller_state(brain, stores, *, cancelled=None):
    """Stage the current bounded ring in the mutable image before Root selection."""
    from .mini_connected_lifecycle_runtime import regional_lifecycles_for_dialogue, stage_regional_lifecycles
    from .mini_connected_resident_working import stage_mini_connected_resident_working

    mount = _require_controller(brain, stores)
    if mount.request.worker.brains.get(brain.brain_id) is not brain or type(brain.recent_token_activity) is not RecentTokenActivity:
        raise ValueError("Connected Mini controller state staging needs the actual mounted stock activity")
    tokens, current = brain.recent_token_context, brain.current_context
    if type(tokens) is not list or len(tokens) > brain.config.max_seq_len:
        raise ValueError("Connected Mini controller state exceeds the selected bounded ring")
    regional_lifecycles_for_dialogue(brain, brain.recent_token_activity)
    with stores.policy.reserve_ram(65536 + 384 * len(tokens), "Connected Mini controller state stage"):
        count = brain.counters["inference_count"]
        activity = brain.recent_token_activity.metadata(tokens)
        _validate_state(brain, tokens, activity, current, count)
        data, spans, metadata = struct.pack("<" + "H" * len(tokens), *tokens), _json(activity), _json(current)
        stores.policy.require_disk(65536 + 3 * (len(data) + len(spans) + len(metadata)), "Connected Mini controller SQLite write")
        db = stores.conversation_ledger.connection
        if db.in_transaction:
            raise RuntimeError("Connected Mini controller staging needs a quiescent conversation ledger")
        with db:
            db.execute("BEGIN IMMEDIATE")
            if not _schema(db):
                db.execute(_DDL)
            db.execute("INSERT OR REPLACE INTO mini_connected_controller_state VALUES (1,1,?,?,?,?,?,?)",
                (brain.brain_id, brain.config.max_seq_len, count, data, spans, metadata))
    stage_mini_connected_resident_working(brain, stores, cancelled=cancelled)
    stage_regional_lifecycles(brain, stores, cancelled=cancelled)


def restore_mini_connected_controller_state(brain, stores):
    """Restore once from the verified selected row, never from mutable scratch or history."""
    _require_controller(brain, stores)
    selected = stores.selected_controller_state
    if selected is None:
        return False
    row, selected.row = selected.row, None
    if row is None:
        raise RuntimeError("Connected Mini selected controller state was already consumed")
    owner, capacity, count, data, spans, current = row
    if owner != brain.brain_id or capacity != brain.config.max_seq_len or len(data) > 2 * capacity:
        raise ValueError("Connected Mini controller state restored another owner or context capacity")
    with stores.policy.reserve_ram(65536 + 12 * (len(data) + len(spans) + len(current)), "Connected Mini selected controller restore"):
        tokens = list(struct.unpack("<" + "H" * (len(data) // 2), data))
        raw_activity, metadata = json.loads(spans), json.loads(current)
        if _json(raw_activity) != spans or _json(metadata) != current:
            raise ValueError("Connected Mini selected controller state metadata is not canonical")
        activity = _validate_state(brain, tokens, raw_activity, metadata, count)
        brain.recent_token_context, brain.recent_token_activity = tokens, activity
        brain.current_context = metadata
        brain.counters["inference_count"] = count
    return True
