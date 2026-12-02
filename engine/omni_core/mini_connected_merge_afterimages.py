"""Root-selected custody of detached, saved format-8 afterimages.

The working image selects a receipt into an already retained immutable leaf.
No latent bytes, activity clock, or transient identity are projected into the
joint owner. The dormant afterimages never condition Chat or reissue an action.
"""
from contextlib import closing, contextmanager
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import struct

import torch

from .activity_clock import ActivityClock
from .bounded_tensor_io import BoundedTensorFile
from .mini_connected_layout import is_mini_connected_digest, mini_region_engine_path
from .mini_connected_link_checkpoint import _digest
from .mini_connected_sources import _check, _record
from .mini_creation_origin import _owned_file
from .offload import PagedWorkingMemory, ResourcePolicy
from .ultra_whole_brain_catalog import _owned_fd
from .unlearning_fence import read_source_fence, require_snapshot_source_fence


_WINDOW = 65536
_SAFE = (1 << 53) - 1
_ITEM = re.compile(r"[a-f0-9]{32}\Z")
_ASSEMBLY = re.compile(r"[a-f0-9]{24}\Z")
_NAMES = ("memory_lifecycle.afterimage_vectors", "memory_lifecycle.scratch_vectors")
_TABLE = "mini_connected_saved_afterimages"
_DDL = (f"CREATE TABLE {_TABLE}(source_brain_id TEXT PRIMARY KEY NOT NULL,source_root_sha256 TEXT NOT NULL,"
        "lifecycle_cycle INTEGER NOT NULL,row_count INTEGER NOT NULL,tensor_sha256 TEXT NOT NULL)")


def _count(value, limit=_SAFE):
    return type(value) is int and 0 <= value <= limit


def checked_solo_afterimage_metadata(root):
    """Prove exact detached lifecycle rows; do not claim attached focus or slots."""
    life = root.get("memory_lifecycle")
    if (type(life) is not dict or type(life.get("afterimageItems")) is not list
            or type(life.get("scratchItems")) is not list or life["afterimageItems"] != life["scratchItems"]
            or life.get("activeFocus") != []):
        raise ValueError("Mixed Mini Merge cannot transfer unproved solo focus or afterimages")
    items = life["afterimageItems"]
    if not items:
        return life
    cycle = life.get("cycle")
    if (life.get("schema") != "organic-memory-lifecycle-2" or not _count(cycle)
            or life.get("rawTextStored") is not False or life.get("rawTokenIdsStored") is not False):
        raise ValueError("Mixed Mini Merge afterimages need their original lifecycle and cycle")
    clock = root.get("activity_clock")
    if clock is not None:
        ActivityClock.from_state(clock)  # Validate without advancing or using this clock for another owner.
    ids = set()
    for item in items:
        if (type(item) is not dict or type(item.get("id")) is not str or not _ITEM.fullmatch(item["id"]) or item["id"] in ids
                or type(item.get("assemblyId")) is not str or item["assemblyId"] and not _ASSEMBLY.fullmatch(item["assemblyId"])
                or not all(_count(item.get(key), cycle) for key in ("introducedCycle", "lastActiveCycle", "lastRescoredCycle",
                    "lastSettledCycle", "ageCycles", "inactiveCycles"))
                or item["introducedCycle"] > item["lastActiveCycle"]):
            raise ValueError("Mixed Mini Merge afterimage lost its original episode identity or cycle coordinates")
        unfinished = item.get("unfinishedScore")
        if item.get("unfinished") is not False or type(unfinished) not in (int, float) or not 0 <= unfinished < 0.35:
            raise ValueError("Mixed Mini Merge cannot deactivate an unfinished solo afterimage")
        ids.add(item["id"])
    return life


@contextmanager
def _solo_plasticity(engine, root, role, policy, cancelled):
    life = checked_solo_afterimage_metadata(root)
    rows = life["afterimageItems"]
    relative = "state/" + role["path"]
    path = _owned_file(engine, relative)
    with _owned_fd(engine, relative, role["bytes"]) as fd, os.fdopen(os.dup(fd), "rb") as stream:
        prefix = stream.read(8)
        size = struct.unpack("<Q", prefix)[0] if len(prefix) == 8 else 0
        if not 0 < size <= min(100_000_000, role["bytes"] - 8):
            raise ValueError("Mixed Mini Merge cannot read the solo owner's typed activity header")
        with policy.reserve_ram(3 * _WINDOW + 8 * size, "Mixed Mini selected solo activity header"):
            if rows and _digest(stream, cancelled) != role["sha256"]:
                raise ValueError("Mixed Mini Merge afterimage plasticity checksum differs")
            reader = BoundedTensorFile(path, chunk_bytes=_WINDOW)
            if reader._identity != reader._source_identity(os.fstat(fd)) or len(reader.specs) != role["tensorCount"]:
                raise ValueError("Mixed Mini Merge afterimage plasticity lost its original typed file")
            resident = reader.specs.get("state.working_memory")
            if resident is not None and resident.byte_count:
                if not root.get("workspace_items"):
                    raise ValueError("Mixed Mini Merge cannot drop unrepresented solo workspace tensors")
                from .mini_connected_solo_resident import read_mini_solo_resident_working

                with _record(engine, "brain.json", policy) as (selected_root, root_sha):
                    if selected_root != root:
                        raise ValueError("Mixed Mini Merge changed the selected solo resident Root")
                    with read_mini_solo_resident_working(engine, root, role, policy=policy, cancelled=cancelled,
                            expected_root_sha256=root_sha) as selected_resident:
                        if selected_resident is None:
                            raise ValueError("Mixed Mini Merge lost the selected solo workspace tensors")
            candidates = tuple((name, reader.specs[name]) for name in _NAMES if name in reader.specs and reader.specs[name].byte_count)
            if not rows and not candidates:
                yield None
                return
            config = root.get("config", {})
            width = config.get("d_model")
            if (not rows or len(candidates) != 1 or not _count(width) or width < 1 or config.get("idea_dim") != width
                    or candidates[0][1].dtype is not torch.float32 or candidates[0][1].shape != (len(rows), width)):
                raise ValueError("Mixed Mini Merge afterimages need their exact original F32 tensor and idea width")
            name, spec = candidates[0]
            if any(alias != name and alias in reader.specs for alias in _NAMES):
                raise ValueError("Mixed Mini Merge found ambiguous afterimage tensor roles")
            digest = sha256()
            stream.seek(spec.offset)
            remaining = spec.byte_count
            while remaining:
                _check(cancelled)
                size = min(remaining, _WINDOW)
                raw = stream.read(size)
                if len(raw) != size or any(not math.isfinite(value[0]) for value in struct.iter_unpack("<f", raw)):
                    raise ValueError("Mixed Mini Merge afterimage tensor has invalid F32 activity")
                digest.update(raw)
                remaining -= size
            reader._require_source(stream)
            yield life, width, digest.hexdigest(), spec.offset, stream
            reader._require_source(stream)
            if reader._identity != reader._source_identity(path.lstat()):
                raise ValueError("Mixed Mini Merge afterimage lost its exact retained activation file")


def require_frozen_solo_afterimage_bank(engine, root, role, *, policy, cancelled=None):
    with _solo_plasticity(engine, root, role, policy, cancelled):
        pass


@contextmanager
def _leaf(engine, region, policy, cancelled):
    with _record(engine, "brain.json", policy) as (root, stamp):
        owner = region["sourceId"]
        if (root.get("brain_id") != owner or stamp != region["rootSha256"] or root.get("format") != "omni-cortex-engine"
                or root.get("release_format") != "stable-1.0"):
            raise ValueError("Connected Mini afterimage lost its exact retained solo Root")
        require_snapshot_source_fence(owner, root, engine, policy=policy)
        config, pointer = root.get("config"), root.get("mutable_state")
        native = config.get("native_architecture") if type(config) is dict else None
        generation_id, role = region["stateGeneration"], region["roles"]["plasticity"]
        manifest = f"generations/{generation_id}/manifest.json"
        if (type(native) is not dict or native.get("formatVersion") != 8 or native.get("sha256") != region["nativeArchitectureSha256"]
                or config.get("d_model") != region["dModel"] or type(pointer) is not dict
                or pointer.get("activeGeneration") != generation_id or pointer.get("contentSha256") != generation_id
                or pointer.get("generationManifest") != manifest or pointer.get("generationManifestSha256") != region["generationManifestSha256"]):
            raise ValueError("Connected Mini afterimage lost its exact selected regional plasticity")
        # Only this typed role is read again. Do not scan every unrelated
        # packed core/optimizer tensor for each dormant afterimage owner.
        with _record(engine, "state/" + manifest, policy) as (generation, manifest_sha):
            if (manifest_sha != region["generationManifestSha256"] or generation.get("brainId") != owner
                    or generation.get("contentSha256") != generation_id or generation.get("roles") != region["roles"]):
                raise ValueError("Connected Mini afterimage lost its exact selected regional generation")
        with _solo_plasticity(engine, root, role, policy, cancelled) as selected:
            if selected is None:
                yield None
            else:
                life, width, digest, offset, stream = selected
                row = (owner, stamp, life["cycle"], len(life["afterimageItems"]), digest)
                yield row, root.get("activity_clock"), life, width, offset, stream
        require_snapshot_source_fence(owner, root, engine, policy=policy)


def _schema(db):
    entries = db.execute("SELECT type,name,sql FROM sqlite_schema WHERE lower(name)=? OR lower(tbl_name)=? ORDER BY type,name",
        (_TABLE, _TABLE)).fetchall()
    if entries and entries != [("index", f"sqlite_autoindex_{_TABLE}_1", None), ("table", _TABLE, _DDL)]:
        raise ValueError("Connected Mini selected afterimage receipt schema differs")
    return bool(entries)


def retire_mini_connected_saved_afterimages(store):
    """Fresh Attention discards selection receipts, never edits frozen leaves."""
    if type(store) is not PagedWorkingMemory:
        raise ValueError("Connected Mini afterimage retirement needs its owned working store")
    with closing(store._connect()) as db, db:
        db.execute("BEGIN IMMEDIATE")
        if not _schema(db):
            return 0
        count = 0
        for value, in db.execute(f"SELECT row_count FROM {_TABLE}"):
            if not _count(value) or not value or count + value > _SAFE:
                raise ValueError("Connected Mini saved afterimage retirement lost its exact row count")
            count += value
        db.execute(f"DROP TABLE {_TABLE}")
        return count


@contextmanager
def _scoped_receipts(db, engine, regions, policy, cancelled):
    from .mini_connected_application import _STAGE

    exists = _schema(db)

    def selected():
        if not exists:
            return
        for index, region in enumerate(regions):
            _check(cancelled)
            expected = db.execute(f"SELECT * FROM {_TABLE} WHERE source_brain_id=?", (region["sourceId"],)).fetchone()
            if expected is None:
                continue
            if (expected[1] != region["rootSha256"] or not _count(expected[2]) or not _count(expected[3]) or not expected[3]
                    or not is_mini_connected_digest(expected[4])):
                raise ValueError("Connected Mini selected afterimage receipt changed its original owner or clock")
            leaf = engine / _STAGE / mini_region_engine_path(index)
            if leaf.resolve(strict=True) != leaf:
                raise ValueError("Connected Mini saved afterimage cannot read a linked retained leaf")
            with _leaf(leaf, region, policy, cancelled) as record:
                if record is None or record[0] != expected:
                    raise ValueError("Connected Mini selected afterimage receipt differs from its exact retained payload")
                yield index, record

    if exists:
        if db.execute(f"SELECT COUNT(*) FROM {_TABLE}").fetchone()[0] != sum(
                db.execute(f"SELECT 1 FROM {_TABLE} WHERE source_brain_id=?", (region["sourceId"],)).fetchone() is not None
                for region in regions):
            raise ValueError("Connected Mini selected afterimage receipts include an unknown leaf owner")
    with closing(selected()) as receipts:
        yield receipts


def _proof(rows):
    checksum, count, owners = sha256(), 0, 0
    for row in rows:
        checksum.update(json.dumps(row, separators=(",", ":"), ensure_ascii=True).encode("ascii") + b"\n")
        count += row[3]
        owners += 1
    return {"owners": owners, "rows": count, "sha256": checksum.hexdigest()}


def stage_nested_mini_saved_afterimages(destination, plan, parents, *, policy, cancelled=None, lifecycle_proof=None):
    from .mini_connected_merge_lifecycles import lifecycle_bindings
    from .mini_connected_merge_replay import _allow_live_payload, nested_mini_opaque_payload_guard
    from .mini_connected_merge_sources import MiniConnectedFlattenedPlan
    from .mini_connected_merge_working import _working_image

    if (type(destination) is not PagedWorkingMemory or destination.policy is not policy or type(policy) is not ResourcePolicy
            or type(plan) is not MiniConnectedFlattenedPlan or type(parents) is not dict
            or set(parents) != {group.brain_id for group in plan.parents}):
        raise ValueError("Connected Mini afterimages need the exact private working image and original selection")
    path = destination.path
    if (path.resolve(strict=True) != path or path.name != "working.sqlite3" or len(path.parents) < 4
            or path.parents[2].name != "engine" or path.parents[3].name != plan.architecture["graphId"]
            or not path.parents[1].name.startswith(".mini-assembly-") or os.path.lexists(path.parents[2] / "brain.json")):
        raise ValueError("Connected Mini afterimages require the original unpublished working-image owner")
    allow_payload = nested_mini_opaque_payload_guard(plan, parents, policy, cancelled)

    def source_rows():
        for parent in plan.parents:
            _check(cancelled)
            engine = Path(parents[parent.brain_id])
            if (engine.resolve(strict=True) != engine or engine.name != "engine" or engine.parent.name != parent.brain_id
                    or path.is_relative_to(engine.parent)):
                raise ValueError("Connected Mini afterimages need their exact frozen parent")
            regions = plan.architecture["regions"][parent.first_region:parent.first_region + parent.region_count]
            if parent.solo is not None and (not parent.selected_root["memory_lifecycle"]["afterimageItems"]
                    or lifecycle_bindings(lifecycle_proof, parent.brain_id)):
                continue
            with _record(engine, "brain.json", policy) as (root, stamp):
                if stamp != parent.root_sha256 or root != parent.selected_root or "connectedExecution" in root:
                    raise ValueError("Connected Mini afterimage source changed its exact quiet Root")
                require_snapshot_source_fence(parent.brain_id, root, engine, policy=policy)
                if parent.solo is not None:
                    if not allow_payload():
                        raise ValueError("Connected Mini nested Merge requires grouped afterimage exclusions")
                    with _leaf(engine, regions[0], policy, cancelled) as record:
                        if record is None:
                            raise ValueError("Connected Mini selected solo afterimages lost their original bank")
                        yield record[0]
                else:
                    with _working_image(engine, parent.brain_id, parent.application_state["working"], policy, cancelled) as db:
                        if _schema(db) and not allow_payload():
                            raise ValueError("Connected Mini nested Merge requires grouped afterimage exclusions")
                        with _scoped_receipts(db, engine, regions, policy, cancelled) as receipts:
                            for _, record in receipts:
                                yield record[0]
                require_snapshot_source_fence(parent.brain_id, root, engine, policy=policy)

    with closing(destination._connect()) as target, target:
        target.execute("BEGIN IMMEDIATE")
        if _schema(target) or destination.path.is_symlink() or Path(target.execute("PRAGMA database_list").fetchone()[2]).resolve() != path:
            raise ValueError("Connected Mini afterimages require a fresh private working-image extension")

        def stage():
            with closing(source_rows()) as rows:
                exists = False
                for row in rows:
                    policy.require_disk(_WINDOW, "Connected Mini inherited dormant afterimage receipt")
                    if not exists:
                        target.execute(_DDL)
                        exists = True
                    target.execute(f"INSERT INTO {_TABLE} VALUES(?,?,?,?,?)", row)
                    yield row

        proof = _proof(stage())
        _check(cancelled)
        if proof["owners"] and not _allow_live_payload(plan, policy):
            raise ValueError("Connected Mini grouped afterimage exclusions changed at publication")
    return proof


def verify_nested_mini_saved_afterimages(engine, descriptor, receipt, expected, *, policy, cancelled=None):
    from .mini_connected_merge_working import _working_image

    with (_working_image(engine, descriptor["graphId"], receipt, policy, cancelled) as db,
          _scoped_receipts(db, engine, descriptor["regions"], policy, cancelled) as receipts):
        if _proof(record[0] for _, record in receipts) != expected:
            raise ValueError("Connected Mini afterimage publication changed its exact selected receipts")


def iter_mini_connected_saved_afterimages(engine, expected_root_sha256, *, policy, cancelled=None):
    """Read only the exact currently selected afterimage rows; never activate them."""
    from .mini_connected_application import _STAGE, _validate_root
    from .mini_connected_layout import mini_connected_selector_sources, validate_mini_connected_architecture
    from .mini_connected_merge_dialogue import _controller_image, _has_exclusion
    from .mini_connected_merge_working import _working_image
    from .mini_connected_sources import _MANIFEST

    engine = Path(engine)
    owner = engine.parent.name
    if (type(policy) is not ResourcePolicy or not is_mini_connected_digest(expected_root_sha256)
            or engine.name != "engine" or engine.resolve(strict=True) != engine):
        raise ValueError("Connected Mini afterimage reader needs its original owned Root")
    with _record(engine, "brain.json", policy) as (root, stamp):
        _validate_root(root, owner)
        if stamp != expected_root_sha256 or "applicationState" not in root or "connectedExecution" in root:
            raise ValueError("Connected Mini afterimage reader needs its exact quiet selected Root")
        receipts = root["applicationState"]
        with _record(engine / _STAGE, _MANIFEST, policy) as (descriptor, _):
            descriptor = validate_mini_connected_architecture(descriptor)
            if descriptor["graphId"] != owner or descriptor["sha256"] != root["architectureSha256"]:
                raise ValueError("Connected Mini afterimage reader lost its selected architecture")
            with _working_image(engine, owner, receipts["working"], policy, cancelled) as db:
                if not _schema(db):
                    return
                groups = (*[row["sourceId"] for row in descriptor["regions"]],
                    *[group["sourceGraphId"] for group in mini_connected_selector_sources(descriptor)])
                if (read_source_fence(owner, marker=root.get("unlearningSourceFence"), policy=policy) is not None
                        or any(read_source_fence(source, policy=policy) is not None for source in groups)):
                    raise ValueError("Connected Mini saved afterimages require grouped source exclusions")
                with _controller_image(engine, owner, receipts["conversation"], policy, cancelled) as book:
                    if _has_exclusion(book):
                        raise ValueError("Connected Mini saved afterimages require grouped source exclusions")
                with _scoped_receipts(db, engine, descriptor["regions"], policy, cancelled) as selected:
                    for index, (row, clock, life, width, start, stream) in selected:
                        stream.seek(start)
                        with policy.reserve_ram(_WINDOW + 8 * width, "Connected Mini exact saved afterimage row"):
                            for item in life["afterimageItems"]:
                                _check(cancelled)
                                data = stream.read(4 * width)
                                if len(data) != 4 * width:
                                    raise ValueError("Connected Mini saved afterimage ended before its native width")
                                yield {"sourceBrainId": row[0], "sourceRootSha256": row[1], "regionIndex": index,
                                    "lifecycleCycle": row[2], "activityClock": None if clock is None else dict(clock),
                                    "item": item, "tensorBytes": data}
