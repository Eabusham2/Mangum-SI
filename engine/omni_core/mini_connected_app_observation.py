"""Reviewed App text and its regional evidence in the selected format-9 book."""
from hashlib import sha256
import json
import re

from .app_observation import (AppObservationCommitError, _integer, frontier_sha256,
    native_app_observation_frontier, observation_successor, parse_app_observation, raw_sha256, validate_frontier_head)
from .mini_connected_sources import _unique_json
from .unlearning_fence import reject_source


APP_STATE_TABLE = "mini_connected_app_observation"
APP_HISTORY_TABLE = "mini_connected_inherited_app_observations"
_DDL = "CREATE TABLE mini_connected_app_observation (slot INTEGER PRIMARY KEY CHECK(slot=1), payload TEXT NOT NULL)"
_FIELDS = {"version", "brainId", "head", "attentionEpoch", "experienceCount", "regionalAdmissions"}
_ASSEMBLY = re.compile(r"[a-f0-9]{24}\Z")


def _schema(db):
    rows = db.execute("SELECT type,sql FROM sqlite_schema WHERE lower(name)=? OR lower(tbl_name)=?",
        (APP_STATE_TABLE, APP_STATE_TABLE)).fetchall()
    if rows and rows != [("table", _DDL)]:
        raise ValueError("Connected Mini App observation database schema differs")
    return bool(rows)


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _checked_state(brain, state):
    return _checked_state_for_owner(state, brain.brain_id, brain._attention_epoch(), brain._mini_connected_cortex.region_ids)


def _checked_state_for_owner(state, owner, maximum_epoch, region_ids):
    if (type(state) is not dict or set(state) != _FIELDS or state["brainId"] != owner
            or type(state["version"]) is not int or state["version"] != 1):
        raise ValueError("Connected Mini App observation state has another owner or version")
    epoch, count = _integer(state["attentionEpoch"]), _integer(state["experienceCount"])
    if epoch > maximum_epoch:
        raise ValueError("Connected Mini App observation belongs to a future attention epoch")
    head = validate_frontier_head(state["head"])
    if head is None or "content" in head:
        raise ValueError("Connected Mini App observation needs its text-only native head")
    rows, learning = state["regionalAdmissions"], head["learning"]
    expected = region_ids if learning is not None else ()
    if type(rows) is not list or len(rows) != len(expected):
        raise ValueError("Connected Mini App observation lost its original regional admissions")
    local_ids = []
    for row, region in zip(rows, expected, strict=True):
        if (type(row) is not dict or set(row) != {"regionId", "assemblyId"} or row["regionId"] != region
                or type(row["assemblyId"]) is not str or not row["assemblyId"].startswith(region + "/")
                or not _ASSEMBLY.fullmatch(row["assemblyId"][len(region) + 1:])):
            raise ValueError("Connected Mini App observation has a different regional assembly")
        local_ids.append(row["assemblyId"][len(region) + 1:])
    if learning is not None and (learning["experienceCountAfter"] != count or not local_ids
            or learning["assemblyId"] != local_ids[0] or learning["afterimageId"] != ""):
        raise ValueError("Connected Mini App observation did not retain its original assembly and count")
    return state


def _read(brain, ledger, extent):
    if ledger is None:
        return None
    selected = read_mini_connected_app_observation(ledger.connection, brain.brain_id, brain._attention_epoch(),
        brain._mini_connected_cortex.region_ids, brain.resource_policy, extent)
    return None if selected is None else selected[1]


def read_mini_connected_app_observation(db, owner, epoch, region_ids, policy, extent):
    if not _schema(db):
        return None
    sizes = db.execute("SELECT slot,length(CAST(payload AS BLOB)) FROM mini_connected_app_observation LIMIT 2").fetchall()
    if (len(sizes) != 1 or sizes[0][0] != 1 or type(sizes[0][1]) is not int
            or not 0 < sizes[0][1] <= min(extent, 65536 + len(region_ids) * 512)):
        raise ValueError("Connected Mini App observation selected extent differs")
    with policy.reserve_ram(65536 + sizes[0][1] * 12, "Connected Mini selected App observation"):
        raw, = db.execute("SELECT payload FROM mini_connected_app_observation WHERE slot=1").fetchone()
        return raw, check_mini_connected_app_observation_wire(raw, owner, epoch, region_ids)


def check_mini_connected_app_observation_wire(raw, owner, epoch, region_ids):
    state = json.loads(raw, object_pairs_hook=_unique_json)
    if _json(state) != raw:
        raise ValueError("Connected Mini App observation selected payload is not canonical")
    return _checked_state_for_owner(state, owner, epoch, region_ids)


def restore_mini_connected_app_observation(brain, stores):
    """Restore only the owned working copy of the newly verified selected book."""
    mount = brain._mini_connected_mount
    mount.require_owner()
    if (mount.retiring or mount.application_stores is not stores or stores.conversation_ledger is not brain.conversation
            or stores.policy is not brain.resource_policy):
        raise ValueError("Connected Mini App observation restore requires its original selected book")
    state = _read(brain, brain.conversation, brain.conversation.path.stat().st_size)
    if state is not None:
        brain.app_observation_frontier = state["head"]
        brain.counters["experiences"] = state["experienceCount"]


def _selected(brain):
    from .mini_connected_application_state import _open_selected_completed_turn_ledger

    with _open_selected_completed_turn_ledger(brain) as (ledger, extent):
        chosen = _read(brain, ledger, extent)
    if (None if chosen is None else chosen["head"]) != brain.app_observation_frontier:
        raise ValueError("Connected Mini App observation has no matching selected native frontier")
    return chosen


def selected_mini_connected_app_frontier(brain):
    _selected(brain)
    return native_app_observation_frontier(brain)


def _stage(brain, state):
    raw = _json(_checked_state(brain, state))
    brain.resource_policy.require_disk(65536 + 3 * len(raw.encode("utf-8")), "Connected Mini App observation SQLite write")
    db = brain.conversation.connection
    if db.in_transaction:
        raise RuntimeError("Connected Mini App observation needs a quiet book writer")
    with db:
        db.execute("BEGIN IMMEDIATE")
        if not _schema(db):
            db.execute(_DDL)
        db.execute("INSERT OR REPLACE INTO mini_connected_app_observation VALUES (1,?)", (raw,))


def admit_mini_connected_app_observation(worker, brain, params, *, cancelled):
    """Admit one reviewed text observation before, and separately from, Chat."""
    mount = brain._mini_connected_mount
    raw_count = sum(len(params.get(key, "")) for key in ("recordJson", "dataJson") if isinstance(params.get(key), str))
    with brain.resource_policy.reserve_ram(65536 + raw_count * 16, "Connected Mini reviewed App observation parsing"):
        approved = parse_app_observation(params, brain.brain_id)
        if approved.extended:
            raise ValueError("Connected Mini App observation supports native text/structured context only; no media was dropped")
        record = approved.record
        operation = sha256((brain.brain_id + "\0" + approved.record_sha256 + "\0connected-app-observation-v1").encode()).hexdigest()
        mount.require_checkpoint_authority(worker, brain, operation)
        current = _selected(brain)
        previous = None if current is None else current["head"]
        candidate = observation_successor(approved, previous)
        hashes = (approved.record_sha256, approved.data_sha256) + (() if approved.text is None else (raw_sha256(approved.text),))
        reject_source(brain, hashes=hashes, turn_ids=("app-" + record["id"],))
        if candidate is None:
            return {**native_app_observation_frontier(brain), "duplicate": True}
        if cancelled():
            raise InterruptedError("Connected Mini App observation stopped before mutation")
        state = {"version": 1, "brainId": brain.brain_id, "head": candidate,
            "attentionEpoch": brain._attention_epoch(), "experienceCount": 0 if current is None else current["experienceCount"],
            "regionalAdmissions": []}
        try:
            if approved.disposition == "observe":
                inherited_lifecycles = bool(getattr(brain, "_mini_connected_regional_lifecycles", None))
                if inherited_lifecycles:
                    from .mini_connected_lifecycle_runtime import require_regional_lifecycle_sources, settle_regional_admissions

                    require_regional_lifecycle_sources(brain, brain._mini_connected_cortex._descriptor)
                source = "reviewed-mcp-app:" + record["source"]["serverId"] + "/" + record["artifactId"]
                learned = brain.memory._learn_admitted_app_text(approved.text, source_label=source, cancelled=cancelled)
                if inherited_lifecycles:
                    cue = brain.memory.vector_for_text(approved.text)
                    if brain.config.vector_symbolic_memory:
                        _, hits = brain.memory.recall_vector(cue, workspace_slots=brain.config.working_memory_slots,
                            record_activity=False, cancelled=cancelled)
                    else:
                        hits = ()
                    experience = brain._preview_chat_experience(approved.text, cue, hits)
                    settle_regional_admissions(brain, learned, experience, source="mcp-app", importance=.7, cancelled=cancelled)
                state["regionalAdmissions"] = [{"regionId": row["regionId"], "assemblyId": row["assembly_id"]} for row in learned]
                before = state["experienceCount"]
                state["experienceCount"] += 1
                candidate["learning"] = {"kind": "experience", "source": "mcp-app", "sourceLabel": source, "steps": 0,
                    "experienceCountBefore": before, "experienceCountAfter": state["experienceCount"],
                    "assemblyId": state["regionalAdmissions"][0]["assemblyId"].split("/", 1)[1], "afterimageId": "",
                    "textSha256": raw_sha256(approved.text), "textBytes": len(approved.text.encode("utf-8"))}
            _stage(brain, state)
            mount.commit_checkpoint(worker, brain, operation, cancelled=cancelled)
            brain.app_observation_frontier = candidate
            brain.counters["experiences"] = state["experienceCount"]
        except Exception as error:
            mount.retiring = True  # Never retry against a half-learned working copy.
            raise AppObservationCommitError("Connected Mini App observation requires explicit Load of the selected checkpoint before retry",
                committed=None) from error
        return {**native_app_observation_frontier(brain), "duplicate": False}


def require_mini_app_source(brain, turn_id, input_sha256, provenance):
    from .app_chat_input import validate_app_input_provenance

    source = validate_app_input_provenance(provenance, input_sha256=input_sha256)
    if source["sourceBrainId"] != brain.brain_id or turn_id != "app-" + source["observationId"]:
        raise ValueError("Connected Mini App source belongs to another brain or turn")
    reject_source(brain, hashes=(input_sha256, source["recordSha256"], source["dataSha256"]), turn_ids=(turn_id,))
    return source


def selected_mini_app_admissions(brain, turn_id, input_sha256, provenance):
    """Resolve, never relearn, the exact App observation that supplied this input."""
    source = require_mini_app_source(brain, turn_id, input_sha256, provenance)
    selected = _selected(brain)
    head = None if selected is None else selected["head"]
    if (head is None or head["state"] != "observed" or selected["attentionEpoch"] != brain._attention_epoch()
            or source["nativeFrontierSha256"] != frontier_sha256(head) or head["learning"]["textSha256"] != input_sha256
            or any(source[field] != head[field] for field in ("recordSha256", "dataSha256", "streamId", "ordinal"))):
        raise ValueError("Connected Mini App input has no exact selected observation in this attention epoch")
    return selected["regionalAdmissions"]
