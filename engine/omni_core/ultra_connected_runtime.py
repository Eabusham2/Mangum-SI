"""Actual privately restored Ultra parent activity for common merge adoption.

No legacy tensor archive, source-brain write, cursor rename or separate model
is used. The existing connected runtime algorithm still owns history/job
mapping; this provides its exact typed native activity and source custody.
"""
from __future__ import annotations

from contextlib import contextmanager

from .ultra_connected_host import UltraConnectedBrainHost
from .ultra_pending_ownership import validate_native_pending_ownership
from .ultra_private_parent import UltraPrivateParentSource


def runtime_sources(brain, snapshots, sources):
    if type(sources) is not tuple or not sources or any(type(source) is not UltraPrivateParentSource for source in sources):
        raise ValueError("Ultra runtime adoption needs every exact privately restored parent custody")
    host = brain.__dict__.get("_ultra_native_host")
    if type(host) is not UltraConnectedBrainHost or host.resources.policy is not brain.resource_policy:
        raise ValueError("Ultra runtime adoption lost its same-allocation connected host")
    by_region = {source.region_id: source for source in sources}
    if len(by_region) != len(sources) or set(by_region) != {parent.component.region_id for parent in host.result.parents}:
        raise ValueError("Ultra runtime adoption omitted or duplicated an exact deduplicated parent")
    for parent, parent_host in zip(host.result.parents, host.parent_hosts):
        source = by_region[parent.component.region_id]
        # Before connected_runtime creates its destination SQLite/history:
        # copied/imported ancestors cannot own a second overlapping cursor.
        validate_native_pending_ownership(source.metadata)
        validate_native_pending_ownership(source.original_metadata)
        source.validate()
        if (source.policy is not brain.resource_policy or source.host is not parent_host or
                source.host.result is not parent.component.result or source.brain is None):
            raise ValueError("Ultra runtime parent is not the registered private same-brain learned lifetime")
    canonical_regions = set()
    for snapshot in snapshots:
        source = by_region.get(snapshot.region_id)
        # Several identical complete states may share one current region, but
        # all source aliases/proofs remain in the global component descriptor.
        if source is None or snapshot.metadata_sha256 != source.metadata_sha256:
            raise ValueError("Ultra runtime source provenance differs from its authenticated snapshot")
        if snapshot.parent_id == source.parent_id:
            canonical_regions.add(snapshot.region_id)
    if canonical_regions != set(by_region):
        raise ValueError("Ultra runtime aliases omitted an actual original pending-source owner")
    return by_region


def source_working(source):
    working, items = source.brain.working_memory, source.brain.workspace_items
    if type(working) is not list or type(items) is not list or len(working) != len(items):
        raise ValueError("native parent hot working activity lost its actual metadata alignment")
    return working, items


@contextmanager
def _source_sql(source, kind):
    """Hold an actual restored Store2 host owner, not a legacy source file.

    Selected native source copies need not contain standalone replay SQLite:
    its exact ordered rows are authenticated leaves of the complete host Store
    and restored into the private LIVE owner. The source binding must agree
    before any destination row is written, and its read protection precedes
    quota callbacks. WAL rows are read from that held transaction, never an
    ``immutable=1`` view of a mutable private database.
    """
    from .offload import DurableReplayBuffer, PagedWorkingMemory
    from .ultra_complete_state import (MEMORY_COMPONENT, NEURAL_COMPONENT, component_pointer,
        owned_complete_state, validate_ingestion_binding, validate_ingestion_joint)
    from .ultra_sqlite_state import sqlite_source_boundary
    if type(source) is not UltraPrivateParentSource or kind not in ("replay", "working"):
        raise ValueError("native SQL adoption requires its exact private parent custody and declared row kind")
    source.validate()
    host, brain = source.host, source.brain
    field, filename, expected_type = (("replay", "replay.sqlite3", DurableReplayBuffer) if kind == "replay"
        else ("paged_working_memory", "working-memory.sqlite3", PagedWorkingMemory))
    owner = getattr(brain, field)
    joint = source.metadata.get("ingestion_joint_generation")
    if (type(owner) is not expected_type or owner.path != source.engine / "state" / filename
            or owner.policy is not source.policy or brain.resource_policy is not source.policy
            or brain.ingestion_joint_generation != joint):
        raise ValueError("native SQL owner lost its private path, resource authority, or committed source binding")
    with host.result.registry_domain.execution_read(kind="merge-" + kind):
        with sqlite_source_boundary(owner, kind, resources=host.resources.hooks()) as boundary:
            # Source SQL is reconstructed from the selected host Store, not
            # carried as an independently authoritative raw SQLite snapshot.
            saved = owned_complete_state(brain).host_store.load(source.pointer, lazy=True)
            binding = validate_ingestion_binding(saved["binding"])
            if (saved["brainId"] != source.parent_id
                    or saved["metadata"] != {key: value for key, value in source.metadata.items() if key != "ultra_state"}
                    or component_pointer(binding["neural"], NEURAL_COMPONENT)
                        != component_pointer(source.metadata["mutable_state"], NEURAL_COMPONENT)
                    or component_pointer(binding["memory"], MEMORY_COMPONENT)
                        != component_pointer(source.metadata["substrate"]["persistence"], MEMORY_COMPONENT)):
                raise ValueError("native SQL source is not the actual selected complete host/learned generation")
            # A no-ingestion checkpoint intentionally has joint=None. Its SQL
            # authority is still the selected full host Store above. Existing
            # parser jobs, when present, must retain their separate exact join.
            validate_ingestion_joint(brain, source.metadata, binding)
            record = saved[kind]
            keys = ("count", "highWaterId", "allocationSequence", "rowSha256")
            if ({key: record[key] for key in keys} != binding[kind]
                    or boundary.baseline != record["activityBaseline"]):
                raise ValueError("native restored SQL lost its exact complete row/time source binding")
            source.validate()
            yield boundary, binding[kind], host.resources.hooks()
            boundary.validate()
            source.validate()
            if (source.brain is not brain or source.host is not host or getattr(brain, field) is not owner
                    or brain.ingestion_joint_generation != joint):
                raise ValueError("native SQL owner changed during exact runtime adoption")


def _adopt_held_replay(brain, boundary, expected, region_id, offset, parent_width, *, resources,
        cancelled=None, after_sequence=0):
    """Bounded row adoption from an exact already-held native SQL source."""
    import sqlite3
    from .connected_runtime import _canonical, _check, _digest, _embed
    from .offload import DurableReplayBuffer, _tensor_bytes, _tensor_sha256
    from .ultra_sqlite_state import SqliteSourceBoundary
    if (type(boundary) is not SqliteSourceBoundary or boundary.kind != "replay"
            or type(boundary.owner) is not DurableReplayBuffer or type(brain.replay) is not DurableReplayBuffer
            or brain.replay is boundary.owner or brain.replay.path == boundary.owner.path
            or brain.replay.policy is not brain.resource_policy or boundary.owner.policy is not brain.resource_policy):
        raise ValueError("native replay needs distinct actual source and destination replay owners")
    width = brain.config.idea_dim
    if (any(type(value) is not int for value in (width, offset, parent_width))
            or width <= 0 or offset < 0 or parent_width <= 0 or offset + parent_width > width
            or type(after_sequence) is not int or after_sequence < 0):
        raise ValueError("native replay coordinate geometry is invalid")
    from .unlearning_replay import eligible_replay_filter, parent_replay_floor
    excluded_floor = parent_replay_floor(brain, region_id, source_engine=boundary.owner.path.parent.parent,
        replay_connection=boundary.connection, cancelled=cancelled)
    after_sequence = max(after_sequence, excluded_floor)
    condition, arguments = eligible_replay_filter(after_sequence, excluded_floor)
    keys = ("count", "highWaterId", "allocationSequence", "rowSha256")
    def validate():
        boundary.validate()
        actual = {"count": boundary.count, "highWaterId": boundary.high_water,
            "allocationSequence": boundary.sequence, "rowSha256": boundary.before[3]}
        if (type(expected) is not dict or set(expected) != set(keys)
                or any(type(expected[key]) is not int for key in keys[:3])
                or type(expected["rowSha256"]) is not str or {key: actual[key] for key in keys} != expected
                or after_sequence > boundary.high_water):
            raise ValueError("native restored replay differs from its committed complete source")
    validate()
    # The global embedded vector can be wider than the parent row. Charge its
    # decode/embed/hash/SQLite scratch explicitly; no corpus is materialized.
    lease = resources.acquire(max(65536, width * 8 * 4),
        "Ultra merged replay bounded global-coordinate row scratch")
    count = 0
    try:
        validate()
        with brain.replay._connect() as target:
            target.execute("CREATE TABLE IF NOT EXISTS merge_origins(origin_sha256 TEXT PRIMARY KEY, sequence INTEGER NOT NULL UNIQUE)")
            for row in boundary.connection.execute(f"SELECT sequence,created_at,sha256,dtype,shape_json,payload FROM replay AS candidate WHERE {condition} ORDER BY sequence", arguments):
                _check(cancelled)
                value = DurableReplayBuffer._decode((row[0], row[2], row[3], row[4], row[5]))
                origin = _digest([region_id, row[0], row[1], row[2], row[3], row[4]])
                value = _embed(value, brain.config.idea_dim, offset, parent_width)
                payload = _tensor_bytes(value)
                brain.resource_policy.require_disk(max(65536, len(payload) * 3), "merged latent replay")
                # A resource callback cannot make newly changed rows part of
                # the committed source just because the held read is older.
                if boundary._file_source() != boundary._initial_files:
                    raise ValueError("native replay source changed during destination row admission")
                target.execute("BEGIN IMMEDIATE")
                try:
                    if target.execute("SELECT 1 FROM merge_origins WHERE origin_sha256=?", (origin,)).fetchone() is None:
                        cursor = target.execute("INSERT INTO replay(created_at,sha256,dtype,shape_json,payload) VALUES(?,?,?,?,?)",
                            (row[1], _tensor_sha256(value), str(value.dtype), _canonical(list(value.shape)), sqlite3.Binary(payload)))
                        target.execute("INSERT INTO merge_origins VALUES(?,?)", (origin, cursor.lastrowid))
                    target.execute("COMMIT")
                except BaseException:
                    if target.in_transaction: target.execute("ROLLBACK")
                    raise
                count += 1
        validate()
        return count
    finally:
        try: lease.release()
        except BaseException as error:
            error.retirement_owner = lease
            raise


def adopt_source_replay(brain, source, region_id, offset, parent_width, cancelled=None):
    if type(source) is not UltraPrivateParentSource or type(region_id) is not str or region_id != source.region_id:
        raise ValueError("native replay source is not its actual deduplicated region")
    with _source_sql(source, "replay") as (boundary, expected, resources):
        return _adopt_held_replay(brain, boundary, expected, region_id, offset, parent_width,
            resources=resources, cancelled=cancelled)


def _adopt_held_working(brain, boundary, expected, region_id, offset, parent_width, *, resources,
        source_activity_now, source_activity_baseline=None, cancelled=None):
    from .connected_runtime import _address, _adopt_working_page, _check, _digest, _embed
    from .offload import PagedWorkingMemory
    from .ultra_sqlite_state import SqliteSourceBoundary
    from .working_activity import page_activity_at
    if (type(boundary) is not SqliteSourceBoundary or boundary.kind != "working"
            or type(boundary.owner) is not PagedWorkingMemory or type(brain.paged_working_memory) is not PagedWorkingMemory
            or boundary.owner is brain.paged_working_memory or boundary.owner.path == brain.paged_working_memory.path
            or boundary.owner.policy is not brain.resource_policy or brain.paged_working_memory.policy is not brain.resource_policy):
        raise ValueError("native cold working needs distinct actual source and destination owners")
    width = brain.config.idea_dim
    if (any(type(value) is not int for value in (width, offset, parent_width))
            or width <= 0 or offset < 0 or parent_width <= 0 or offset + parent_width > width):
        raise ValueError("native cold working coordinate geometry is invalid")
    def validate():
        boundary.validate()
        actual = {"count": boundary.count, "highWaterId": boundary.high_water,
            "allocationSequence": boundary.sequence, "rowSha256": boundary.before[3]}
        if type(expected) is not dict or actual != expected:
            raise ValueError("native cold working differs from its committed complete source")
    validate()
    lease = resources.acquire(max(65536, width * 8 * 4), "Ultra merged cold working bounded global-coordinate row scratch")
    try:
        validate()
        baseline = boundary.baseline or source_activity_baseline
        count = 0
        for row in boundary.connection.execute("SELECT sequence,page_id,assembly_id,metadata_json,sha256,dtype,shape_json,payload,updated_at FROM working_pages ORDER BY sequence"):
            _check(cancelled)
            value, item = PagedWorkingMemory._decode_page_row(row)
            prior_path = item.get("mergeRegionPath", [item["mergeRegionId"]] if item.get("mergeRegionId") else [])
            item["assemblyId"] = _address(region_id, item.get("assemblyId"))
            item["mergeRegionId"], item["mergeRegionPath"] = region_id, [region_id, *prior_path]
            source_at = page_activity_at(item, row[8], baseline) if source_activity_now is not None else None
            _adopt_working_page(brain, _digest([region_id, "cold", row[1], row[4]]),
                _embed(value, width, offset, parent_width), item, row[8],
                source_activity_now=source_activity_now, source_activity_at=source_at)
            if boundary._file_source() != boundary._initial_files:
                raise ValueError("native cold working source changed during destination row admission")
            count += 1
        validate()
        return count
    finally:
        try: lease.release()
        except BaseException as error:
            error.retirement_owner = lease
            raise


def adopt_source_working_pages(brain, source, region_id, offset, parent_width, *,
        source_activity_now, source_activity_baseline=None, cancelled=None):
    if type(source) is not UltraPrivateParentSource or type(region_id) is not str or region_id != source.region_id:
        raise ValueError("native cold working source is not its actual deduplicated region")
    with _source_sql(source, "working") as (boundary, expected, resources):
        return _adopt_held_working(brain, boundary, expected, region_id, offset, parent_width, resources=resources,
            source_activity_now=source_activity_now, source_activity_baseline=source_activity_baseline, cancelled=cancelled)


def join_accepted_working(brain, snapshots, sources):
    from .ultra_connected_activity import compose_working_continuation
    from .ultra_working_continuation import working_owner
    host = brain._ultra_native_host
    ordered, seen = [], set()
    for parent in sorted(snapshots, key=lambda parent: (str(sources[parent.region_id].metadata.get("updated_at", "")), parent.parent_id)):
        if parent.region_id in seen: continue
        seen.add(parent.region_id)
        original = sources[parent.region_id].brain
        source = working_owner(original)
        source.recent_pairs(original.recent_token_context, original.recent_token_activity)
        ordered.append((parent.region_id, source))
    result = compose_working_continuation(host.result, tuple(ordered), owner_id="working:" + brain.brain_id)
    try:
        result.recent_pairs(brain.recent_token_context, brain.recent_token_activity)
        prior = brain.__dict__.get("_ultra_working_continuation")
        if prior is not None and (prior.activity is not None or prior.recent_spans or prior._requests):
            raise ValueError("new connected birth cannot overwrite existing accepted working activity")
        brain._ultra_working_continuation = result
        host._working_continuations.append(result)
        if prior is not None: prior.close()
        return {"acceptedWorkingJoined": True, "originalCursorIdentitiesPreserved": True,
            "parentSourceIdentitiesPreserved": True, "sharedRccAuthority": True,
            "ownershipSha256": host.result.domain.descriptor()["sha256"]}
    except BaseException:
        if brain.__dict__.get("_ultra_working_continuation") is not result: result.close()
        raise


__all__ = ["runtime_sources", "source_working", "adopt_source_replay", "adopt_source_working_pages", "join_accepted_working"]
