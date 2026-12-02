"""Preserve exact selected App receipts without reissuing an App frontier."""
from hashlib import sha256
import json
from pathlib import Path

from .app_observation import _integer
from .app_observation_audit import app_observation_audit_snapshot_files
from .conversation_ledger import NeuralConversationLedger
from .mini_connected_app_observation import (APP_HISTORY_TABLE, _json, _schema, check_mini_connected_app_observation_wire,
    read_mini_connected_app_observation)
from .mini_connected_application import _STAGE
from .mini_connected_application_state import _assert_database_role
from .mini_connected_layout import mini_connected_selector_sources, mini_region_engine_path
from .mini_connected_merge_dialogue import _controller_image, _has_exclusion
from .mini_connected_merge_replay import _allow_live_payload
from .mini_connected_merge_solo import _require_quiet_controller, check_solo_mini_app_observation, selected_solo_mini_app_observation
from .mini_connected_merge_sources import MiniConnectedFlattenedPlan
from .mini_connected_sources import _check, _record, _unique_json
from .offload import ResourcePolicy
from .unlearning_fence import read_source_fence, require_snapshot_source_fence


_DDL = (f"CREATE TABLE {APP_HISTORY_TABLE}(source_graph_id TEXT PRIMARY KEY NOT NULL,source_root_sha256 TEXT NOT NULL,"
        "source_attention_epoch INTEGER NOT NULL,payload TEXT NOT NULL)")
_WINDOW = 65536


def _history_schema(db):
    rows = db.execute("SELECT type,name,sql FROM sqlite_schema WHERE lower(name)=? OR lower(tbl_name)=? ORDER BY type,name",
        (APP_HISTORY_TABLE, APP_HISTORY_TABLE)).fetchall()
    if rows and rows != [("index", f"sqlite_autoindex_{APP_HISTORY_TABLE}_1", None), ("table", APP_HISTORY_TABLE, _DDL)]:
        raise ValueError("Connected Mini inherited App observation schema differs")
    return bool(rows)


def _region_ids(count):
    return tuple(f"mini-region-{index}" for index in range(count))


def _history_groups(descriptor):
    groups = {group["sourceGraphId"]: group for group in mini_connected_selector_sources(descriptor)}
    groups.update((region["sourceId"], {"sourceRootSha256": region["rootSha256"], "firstRegion": index, "regionCount": 1})
        for index, region in enumerate(descriptor["regions"]))
    return groups


def _epoch(root):
    return _integer((root.get("fresh_attention_boundary") or {}).get("epoch", 0))


def _require_retained_solo_observation(source, index, owner, stamp, epoch, value, policy):
    engine = Path(source) / _STAGE / mini_region_engine_path(index)
    with _record(engine, "brain.json", policy) as (root, digest):
        if (stamp != digest or root.get("brain_id") != owner or _epoch(root) != epoch
                or selected_solo_mini_app_observation(root) != value):
            raise ValueError("Connected Mini App evidence differs from its exact retained solo Root")
        require_snapshot_source_fence(owner, root, engine, policy=policy)
        app_observation_audit_snapshot_files(engine, root, policy=policy)


def _history_rows(db, groups, extent, policy, cancelled, *, solo_source=None):
    if not _history_schema(db):
        return
    rows = db.execute(f"SELECT source_graph_id,source_root_sha256,source_attention_epoch,length(CAST(payload AS BLOB))"
        f" FROM {APP_HISTORY_TABLE} ORDER BY source_graph_id")
    for owner, stamp, epoch, size in rows:
        _check(cancelled)
        group = groups.get(owner)
        epoch = _integer(epoch)
        if (group is None or stamp != group["sourceRootSha256"] or type(size) is not int
                or not 0 < size <= min(extent, _WINDOW + group["regionCount"] * 512)):
            raise ValueError("Connected Mini inherited App observation lost its exact original group or extent")
        with policy.reserve_ram(_WINDOW + 12 * size, "Connected Mini inherited App observation evidence"):
            raw, = db.execute(f"SELECT payload FROM {APP_HISTORY_TABLE} WHERE source_graph_id=?", (owner,)).fetchone()
            if group["regionCount"] == 1:
                value = json.loads(raw, object_pairs_hook=_unique_json)
                if _json(value) != raw:
                    raise ValueError("Connected Mini inherited solo App observation payload is not canonical")
                check_solo_mini_app_observation(value, owner)
                if solo_source is not None:
                    source, offset = solo_source
                    _require_retained_solo_observation(source, group["firstRegion"] - offset, owner, stamp, epoch, value, policy)
            else:
                check_mini_connected_app_observation_wire(raw, owner, epoch, _region_ids(group["regionCount"]))
            yield owner, stamp, epoch, raw


def _proof(db, groups, extent, policy, cancelled, *, solo_source=None):
    census, count = sha256(), 0
    for row in _history_rows(db, groups, extent, policy, cancelled, solo_source=solo_source):
        census.update((_json(row) + "\n").encode())
        count += 1
    return {"rows": count, "sha256": census.hexdigest()}


def stage_initial_mini_app_observations(db, descriptor, stage, readers, *, policy, cancelled=None):
    """In the ordinary Mini Merge's conversation transaction, retain solo receipts as history."""
    if not db.in_transaction or descriptor.get("inheritedModalitySelectors") or _schema(db):
        raise ValueError("Initial Mini App observations require the quiet private conversation transaction")
    present, checked_policy, count = _history_schema(db), False, 0
    for region, reader in zip(descriptor["regions"], readers, strict=True):
        _check(cancelled)
        owner, stamp = region["sourceId"], region["rootSha256"]
        engine = stage / region["path"]
        with _record(engine, "brain.json", policy) as (root, digest):
            if digest != stamp or root.get("brain_id") != owner or reader.brain_id != owner:
                raise ValueError("Initial Mini App evidence differs from the exact retained solo Root")
            value = selected_solo_mini_app_observation(root)
            if value is None:
                continue
            if not checked_policy:
                # The passive head cannot identify every related excluded turn.
                # Check the entire selected group, as for nested App history.
                for source in readers:
                    _check(cancelled)
                    if _has_exclusion(source.connection) or read_source_fence(source.brain_id, policy=policy) is not None:
                        raise ValueError("Initial Mini Merge requires grouped source exclusions before adopting App observations")
                checked_policy = True
            app_observation_audit_snapshot_files(engine, root, policy=policy)
            row = (owner, stamp, _epoch(root), _json(value))
            if not present:
                policy.require_disk(_WINDOW, "Initial Mini passive App observation table")
                db.execute(_DDL)
                present = True
            old = db.execute(f"SELECT * FROM {APP_HISTORY_TABLE} WHERE source_graph_id=?", (owner,)).fetchone()
            if old is None:
                policy.require_disk(_WINDOW + 3 * len(row[3].encode()), "Initial Mini passive App observation")
                db.execute(f"INSERT INTO {APP_HISTORY_TABLE} VALUES(?,?,?,?)", row)
            elif old != row:
                raise ValueError("Initial Mini passive App observation changed on repeat adoption")
            count += 1
    if present and db.execute(f"SELECT COUNT(*) FROM {APP_HISTORY_TABLE}").fetchone() != (count,):
        raise ValueError("Initial Mini conversation has App evidence outside its exact parent selection")


def stage_nested_mini_app_observations(destination, plan, parents, *, policy, cancelled=None):
    """Retain the exact local and previously inherited receipts as passive data."""
    if (type(destination) is not NeuralConversationLedger or type(plan) is not MiniConnectedFlattenedPlan
            or destination.brain_id != plan.architecture["graphId"] or type(policy) is not ResourcePolicy
            or type(parents) is not dict or set(parents) != {parent.brain_id for parent in plan.parents}):
        raise ValueError("Connected Mini inherited App observations need their exact private destination")
    db, path = destination.connection, destination.path.resolve(strict=True)
    groups = _history_groups(plan.architecture)
    _assert_database_role(db, "conversation", destination.brain_id)
    if (Path(db.execute("PRAGMA database_list").fetchone()[2]).resolve(strict=True) != path or destination.path.is_symlink()
            or db.in_transaction or _schema(db) or _history_schema(db)):
        raise ValueError("Connected Mini inherited App observations need a fresh private book")
    allowed = _allow_live_payload(plan, policy)
    copied, excluded = False, False

    def add(row):
        nonlocal copied
        if not allowed or excluded:
            raise ValueError("Connected Mini nested Merge requires grouped source exclusions before adopting App observations")
        policy.require_disk(_WINDOW + 3 * len(row[3].encode()), "Connected Mini passive App observation evidence")
        if not copied:
            db.execute(_DDL)
            copied = True
        db.execute(f"INSERT INTO {APP_HISTORY_TABLE} VALUES(?,?,?,?)", row)

    with db:
        db.execute("BEGIN IMMEDIATE")
        for parent in plan.parents:
            _check(cancelled)
            engine = Path(parents[parent.brain_id])
            if (engine.resolve(strict=True) != engine or engine.name != "engine" or engine.parent.name != parent.brain_id
                    or path.is_relative_to(engine.parent)):
                raise ValueError("Connected Mini inherited App observations need the exact frozen parent")
            receipt = parent.application_state["conversation"]
            with _record(engine, "brain.json", policy) as (root, stamp):
                if stamp != parent.root_sha256 or root != parent.selected_root or "connectedExecution" in root:
                    raise ValueError("Connected Mini inherited App observation changed its original quiet Root")
                require_snapshot_source_fence(parent.brain_id, root, engine, policy=policy)
                epoch = _epoch(root)
                if parent.solo is not None:
                    value = _require_quiet_controller(engine, root, policy=policy, cancelled=cancelled)
                    if value is not None:
                        with _controller_image(engine, parent.brain_id, receipt, policy, cancelled) as source:
                            excluded |= _has_exclusion(source)
                            if allowed and not excluded:
                                app_observation_audit_snapshot_files(engine, root, policy=policy)
                            add((parent.brain_id, stamp, epoch, _json(value)))
                    require_snapshot_source_fence(parent.brain_id, root, engine, policy=policy)
                    continue
                with _controller_image(engine, parent.brain_id, receipt, policy, cancelled) as source:
                    excluded |= _has_exclusion(source)
                    if (excluded or not allowed) and (_schema(source) or _history_schema(source)):
                        raise ValueError("Connected Mini nested Merge requires grouped source exclusions before adopting App observations")
                    current = read_mini_connected_app_observation(source, parent.brain_id, epoch, _region_ids(parent.region_count),
                        policy, receipt["bytes"])
                    if current is not None:
                        add((parent.brain_id, stamp, epoch, current[0]))
                    # Each previously inherited group must still lie wholly
                    # within this immediate parent's original feature range.
                    start, stop = parent.first_region, parent.first_region + parent.region_count
                    inherited = {owner: group for owner, group in groups.items() if owner != parent.brain_id and
                        start <= group["firstRegion"] and group["firstRegion"] + group["regionCount"] <= stop}
                    for row in _history_rows(source, inherited, receipt["bytes"], policy, cancelled, solo_source=(engine, start)):
                        add(row)
                require_snapshot_source_fence(parent.brain_id, root, engine, policy=policy)
        _check(cancelled)
        if copied and (excluded or _has_exclusion(db) or not _allow_live_payload(plan, policy)):
            raise ValueError("Connected Mini nested Merge source policy changed before retaining App observations")
        extent = db.execute("PRAGMA page_count").fetchone()[0] * db.execute("PRAGMA page_size").fetchone()[0]
        proof = _proof(db, groups, extent, policy, cancelled)
    return proof


def verify_nested_mini_app_observations(engine, descriptor, receipt, expected, *, policy, cancelled=None):
    groups = _history_groups(descriptor)
    with _controller_image(engine, descriptor["graphId"], receipt, policy, cancelled) as db:
        if _schema(db) or _proof(db, groups, receipt["bytes"], policy, cancelled, solo_source=(engine, 0)) != expected:
            raise ValueError("Connected Mini selected application changed its exact passive App observations")
