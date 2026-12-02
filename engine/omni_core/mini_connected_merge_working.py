"""Carry exact working pages and known active-time ages into a flattened Mini graph."""
from contextlib import closing, contextmanager
from datetime import datetime
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sqlite3
import struct

from .mini_connected_application_rebind import _held_image, _role, _stream
from .mini_connected_layout import is_mini_connected_digest
from .mini_connected_merge_replay import _DTYPE, _allow_live_payload, _seal, nested_mini_opaque_payload_guard
from .mini_connected_merge_sources import MiniConnectedFlattenedPlan, nested_original_region_engine
from .mini_connected_sources import _check, _record, _unique_json
from .mini_connected_working_clock import read_mini_connected_working_clock, write_mini_connected_working_clock
from .offload import PagedWorkingMemory, ResourcePolicy
from .unlearning_fence import require_snapshot_source_fence
from .working_activity import ACTIVITY_FIELD, checkpoint_activity_time, page_activity_at, rebase_page_activity


_ID = re.compile(r"[a-f0-9]{32}\Z")
_ASSEMBLY = re.compile(r"mini-region-(0|[1-9][0-9]*)/([a-f0-9]{24})\Z")
_SOLO_ASSEMBLY = re.compile(r"[a-f0-9]{24}\Z")
_STOCK_KEYS = {"id", "assemblyId", "source", "salience", "rehearsals", "enteredAt", "lastActiveAt"}
_OPTIONAL = {"retentionScore", "strength"}
_CLOCK_KEYS = {ACTIVITY_FIELD, "activityRecencyUnknown"}
_WINDOW = 65536


def _audit_time(value):
    if type(value) is not str or not 0 < len(value) <= 64:
        return False
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).tzinfo is not None
    except ValueError:
        return False


def _metadata(raw, assembly, regions, *, solo=False, clocked=False):
    value = json.loads(raw, object_pairs_hook=_unique_json)
    matched = _ASSEMBLY.fullmatch(assembly)
    region = (0, assembly) if solo and _SOLO_ASSEMBLY.fullmatch(assembly) else (
        (int(matched[1]), matched[2]) if not solo and matched else None)
    if (type(value) is not dict or not _STOCK_KEYS <= set(value) <= _STOCK_KEYS | _OPTIONAL | (_CLOCK_KEYS if clocked else set())
            or not all(_audit_time(value[key]) for key in ("enteredAt", "lastActiveAt")) or value["assemblyId"] != assembly
            or type(value["id"]) is not str or _ID.fullmatch(value["id"]) is None
            or type(value["source"]) is not str or not 0 < len(value["source"]) <= 128 or "\0" in value["source"]
            or type(value["rehearsals"]) is not int or not 0 <= value["rehearsals"] < (1 << 53)
            or assembly and (region is None or region[0] >= regions)
            or any(type(value[key]) not in (int, float) or not 0 <= value[key] <= 1 for key in (_OPTIONAL | {"salience"}) & value.keys())):
        raise ValueError("Connected Mini nested Merge cannot adopt a working page with unknown activity or region metadata")
    return value, region


@contextmanager
def _working_image(engine, owner, receipt, policy, cancelled):
    with _held_image(engine, receipt) as image:
        _stream(image, policy, cancelled)
        _role(image, "working", owner, policy, cancelled)
        with policy.reserve_ram(2 * 1024 * 1024, "Connected Mini original working-page reader"), \
                closing(sqlite3.connect(image.path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
            db.executescript("PRAGMA query_only=ON; PRAGMA trusted_schema=OFF; PRAGMA cache_size=-256; PRAGMA mmap_size=0;")
            yield db


def _checked_pages(db, width, regions, policy, cancelled, *, allow_payload=None, solo_root=None, proved_resident=False):
    from .mini_connected_resident_working import _schema as _resident_working_schema

    if _resident_working_schema(db) and not proved_resident:
        raise ValueError("Connected Mini nested Merge cannot yet adopt its selected resident working activity")
    shape, extent = json.dumps([width]), width * 4
    baseline, elapsed = read_mini_connected_working_clock(db)
    if solo_root is not None and solo_root.get("activity_clock") is not None and baseline is not None:
        elapsed = checkpoint_activity_time(solo_root)
        if elapsed < baseline["activityAt"]:
            raise ValueError("Mixed Mini selected working clock moved before its baseline")
    source_now = elapsed if elapsed is not None else None if baseline is None else baseline["activityAt"]
    rows = db.execute("SELECT sequence, length(CAST(page_id AS BLOB)), length(CAST(assembly_id AS BLOB)), "
        "length(CAST(metadata_json AS BLOB)), dtype, sha256, shape_json, length(payload), updated_at FROM working_pages ORDER BY sequence")
    prior = 0
    for sequence, ids, assembly_bytes, meta_bytes, dtype, checksum, geometry, size, updated in rows:
        _check(cancelled)
        if allow_payload is not None and not allow_payload():
            raise ValueError("Connected Mini nested Merge requires grouped working-page exclusions before adopting these pages")
        if (type(sequence) is not int or sequence <= prior or ids != 32 or type(assembly_bytes) is not int or not 0 <= assembly_bytes <= 64
                or type(meta_bytes) is not int or not 0 < meta_bytes <= 4096 or type(updated) not in (float, int)
                or not math.isfinite(updated) or updated < 0 or not is_mini_connected_digest(checksum)
                or dtype != _DTYPE or geometry != shape or size != extent):
            raise ValueError("Connected Mini nested Merge cannot adopt a working page outside its original F32 feature group")
        prior = sequence
        with policy.reserve_ram(_WINDOW + 4 * extent + 16 * meta_bytes, "Connected Mini exact original working page"):
            row = db.execute("SELECT page_id,assembly_id,metadata_json,payload FROM working_pages WHERE sequence=?", (sequence,)).fetchone()
            if row is None:
                raise ValueError("Connected Mini nested Merge lost its original selected working page")
            page, assembly, raw, payload = row
            if (type(page) is not str or _ID.fullmatch(page) is None or type(assembly) is not str or type(raw) is not str
                    or type(payload) is not bytes or len(payload) != extent or _seal(width, payload) != checksum
                    or any(not math.isfinite(value[0]) for value in struct.iter_unpack("<f", payload))):
                raise ValueError("Connected Mini nested working page differs from its exact original typed receipt")
            metadata, region = _metadata(raw, assembly, regions, solo=solo_root is not None, clocked=baseline is not None)
            source_at = page_activity_at(metadata, updated, baseline)
            if source_at is not None and source_at > source_now:
                if elapsed is not None:
                    raise ValueError("Connected Mini working page belongs to a future activity coordinate")
                # Legacy format-9s can prove the initial baseline but not a later
                # selected clock. Do not mistake a later stamp for zero age.
                source_at = None
            yield sequence, page, updated, payload, checksum, raw, metadata, region, source_now, source_at


def _windows(plan):
    widths = [region.ancestor["dModel"] for region in plan.regions]
    for group in plan.parents:
        start, stop = group.first_region, group.first_region + group.region_count
        yield group, sum(widths[:start]), sum(widths[start:stop]), sum(widths[stop:])


def require_nested_mini_working_inputs(plan, parents, maximum_pages, *, policy, cancelled=None, resident_sources=None):
    from .mini_connected_merge_resident import proved_mini_resident_slots

    allowed, count = nested_mini_opaque_payload_guard(plan, parents, policy, cancelled), 0
    for group, _left, width, _right in _windows(plan):
        with _working_image(parents[group.brain_id], group.brain_id, group.application_state["working"], policy, cancelled) as db:
            for _ in _checked_pages(db, width, group.region_count, policy, cancelled, allow_payload=allowed,
                    solo_root=None if group.solo is None else group.selected_root,
                    proved_resident=proved_mini_resident_slots(group, resident_sources) is not None):
                count += 1
                if count > maximum_pages:
                    raise ValueError("Connected Mini nested Merge cannot preserve all working pages in the selected fixed workspace")


def nested_mini_working_slots(plan, parents, *, policy, cancelled=None):
    total = 0
    for entry in plan.regions:
        _check(cancelled)
        retained = nested_original_region_engine(plan, parents, entry)
        with _record(retained, "brain.json", policy) as (root, digest):
            slots = root.get("config", {}).get("working_memory_slots")
            if digest != entry.ancestor["rootSha256"] or root.get("brain_id") != entry.ancestor["sourceId"] or type(slots) is not int or slots < 1:
                raise ValueError("Connected Mini nested Merge needs each retained regional workspace capacity")
            total += slots
    if not 0 < total < (1 << 53):
        raise ValueError("Connected Mini nested Merge workspace total exceeds its exact native extent")
    return total


def _append_proof(digest, sequence, page, updated, checksum, raw):
    header = (sequence, page, float(updated).hex(), checksum, sha256(raw.encode("utf8")).hexdigest())
    digest.update((json.dumps(header, separators=(",", ":")) + "\n").encode("ascii"))


def adopt_nested_mini_cold_working(destination, plan, parents, maximum_pages, *, policy, cancelled=None, resident_sources=None):
    from .mini_connected_merge_resident import proved_mini_resident_slots

    if (type(destination) is not PagedWorkingMemory or destination.policy is not policy or destination.activity_clock_bound
            or type(policy) is not ResourcePolicy or type(plan) is not MiniConnectedFlattenedPlan or type(maximum_pages) is not int
            or maximum_pages < 0 or type(parents) is not dict or set(parents) != {group.brain_id for group in plan.parents}):
        raise ValueError("Connected Mini nested working pages need their exact private grouped workspace and original sources")
    closure, count, census, clocked = destination.path.resolve(strict=True), 0, sha256(), False
    allowed = nested_mini_opaque_payload_guard(plan, parents, policy, cancelled)
    with closing(destination._connect()) as target:
        target.execute("BEGIN IMMEDIATE")
        try:
            if (read_mini_connected_working_clock(target) != (None, None) or target.execute("SELECT 1 FROM working_pages LIMIT 1").fetchone()
                    or target.execute("SELECT 1 FROM sqlite_sequence WHERE name='working_pages'").fetchone()):
                raise ValueError("Connected Mini nested working pages require an empty private genesis store")
            for group, left, width, right in _windows(plan):
                source = Path(parents[group.brain_id])
                if (source.resolve(strict=True) != source or source.name != "engine" or source.parent.name != group.brain_id
                        or closure.is_relative_to(source.parent)):
                    raise ValueError("Connected Mini nested working pages source is not its exact frozen parent")
                with _record(source, "brain.json", policy) as (root, digest):
                    if digest != group.root_sha256 or root != group.selected_root:
                        raise ValueError("Connected Mini working-page source changed its exact selected Root")
                    require_snapshot_source_fence(group.brain_id, root, source, policy=policy)
                    with _working_image(source, group.brain_id, group.application_state["working"], policy, cancelled) as db:
                        for _, old_page, updated, data, _, _, metadata, region, source_now, source_at in _checked_pages(
                                db, width, group.region_count, policy, cancelled, allow_payload=allowed, solo_root=None if group.solo is None else root,
                                proved_resident=proved_mini_resident_slots(group, resident_sources) is not None):
                            count += 1
                            if count > maximum_pages:
                                raise ValueError("Connected Mini nested Merge cannot preserve all working pages in the selected fixed workspace")
                            prefix = f"{group.brain_id}\0{digest}\0{old_page}\0nested-working-v1\0".encode()
                            page = sha256(prefix + b"page").hexdigest()[:32]
                            metadata["id"] = sha256(prefix + metadata["id"].encode()).hexdigest()[:32]
                            if region is not None:
                                metadata["assemblyId"] = f"mini-region-{group.first_region + region[0]}/{region[1]}"
                            if source_now is not None:
                                clocked = True
                                metadata = rebase_page_activity(metadata, source_now=source_now, source_at=source_at, target_now=0.0)
                            raw = json.dumps(metadata, sort_keys=True, separators=(",", ":"), allow_nan=False)
                            joined = left + width + right
                            policy.require_disk(max(_WINDOW, 12 * joined + 3 * len(raw)), "Connected Mini remapped private cold working page")
                            with policy.reserve_ram(_WINDOW + 16 * joined, "Connected Mini region-scoped working-memory vector"):
                                payload = bytes(left * 4) + data + bytes(right * 4)
                                checksum = _seal(joined, payload)
                                cursor = target.execute("INSERT INTO working_pages(page_id,assembly_id,metadata_json,sha256,dtype,shape_json,payload,updated_at) "
                                    "VALUES(?,?,?,?,?,?,?,?)", (page, metadata["assemblyId"], raw, checksum, _DTYPE, json.dumps([joined]), sqlite3.Binary(payload), updated))
                                if cursor.lastrowid != count:
                                    raise ValueError("Connected Mini nested working pages lost their unique new sequences")
                                _append_proof(census, count, page, updated, checksum, raw)
                    require_snapshot_source_fence(group.brain_id, root, source, policy=policy)
            _check(cancelled)
            if count and not _allow_live_payload(plan, policy):
                raise ValueError("Connected Mini nested working page source policy changed before selection")
            if clocked:
                policy.require_disk(_WINDOW, "Connected Mini private grouped working clock")
                write_mini_connected_working_clock(target, 0.0, genesis=True)
            target.commit()
        except BaseException:
            target.rollback()
            raise
    return {"rows": count, "sha256": census.hexdigest(), "clockBound": clocked}


def verify_nested_mini_cold_working(engine, owner, receipt, width, regions, expected, *, policy, cancelled=None, proved_resident=False):
    count, census = 0, sha256()
    with _working_image(engine, owner, receipt, policy, cancelled) as db:
        baseline, elapsed = read_mini_connected_working_clock(db)
        if baseline is not None and (baseline != {"activityAt": 0.0, "wallAt": None} or elapsed != 0.0):
            raise ValueError("Connected Mini selected nested working state changed its private clock genesis")
        for sequence, page, updated, _payload, checksum, raw, *_details in _checked_pages(db, width, regions, policy, cancelled,
                proved_resident=proved_resident):
            count += 1
            if sequence != count:
                raise ValueError("Connected Mini selected nested working state changed its private sequence")
            _append_proof(census, sequence, page, updated, checksum, raw)
    if {"rows": count, "sha256": census.hexdigest(), "clockBound": baseline is not None} != expected:
        raise ValueError("Connected Mini selected nested working state changed its exact projected pages")
