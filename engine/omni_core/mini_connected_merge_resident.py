"""Dormant resident workspaces from exact format-9 parent application images."""
from contextlib import closing, contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path

import torch

from .mini_connected_layout import is_mini_connected_digest, mini_connected_selector_sources, validate_mini_connected_architecture
from .mini_connected_merge_dialogue import _controller_image, _has_exclusion
from .mini_connected_merge_replay import _allow_live_payload, nested_mini_opaque_payload_guard
from .mini_connected_merge_sources import MiniConnectedFlattenedPlan, nested_original_region_engine
from .mini_connected_merge_working import _working_image
from .mini_connected_resident_working import (MiniConnectedResidentWorkingBinding, _ARCHIVE_DDL, _ARCHIVE_TABLE, _archive_schema,
    _integer, _json, _resident_header, _schema as _native_schema, _seal, _Selection, WORKING_SCOPE,
    read_mini_connected_resident_working, resident_scope_catalog, validate_resident_scope_custody, write_mini_connected_resident_working)
from .mini_connected_sources import _MANIFEST, _check, _record, _unique_json
from .offload import PagedWorkingMemory, ResourcePolicy, _tensor_bytes
from .unlearning_fence import read_source_fence, require_snapshot_source_fence


_WINDOW = 65536
_GENESIS_CLOCK = {"format": "omni-native-activity-clock", "version": 1, "elapsed": 0.0, "paused": False}


def _region_binding(regions):
    return tuple((row["sourceId"], row["stateGeneration"], row["dModel"]) for row in regions)


def _sensory_slots(engine, parent, policy, cancelled):
    from .mini_connected_controller_state import capture_mini_connected_controller_state

    receipt = parent.application_state["conversation"]
    with _controller_image(engine, parent.brain_id, receipt, policy, cancelled) as db:
        selected = capture_mini_connected_controller_state(db, parent.brain_id, policy, receipt["bytes"])
        if selected is None:
            return None
        wire = selected.row[-1]
        context = json.loads(wire, object_pairs_hook=_unique_json)
        slots = context.get("sensorySlots") if type(context) is dict else None
        if not _integer(slots) or _json(context) != wire:
            raise ValueError("Connected Mini resident archive needs its exact saved sensory context")
        return slots


def _native_binding(plan, parents, parent, slots, policy, cancelled):
    start = parent.first_region
    epoch = (parent.selected_root.get("fresh_attention_boundary") or {}).get("epoch", 0)
    return _working_binding(plan, parents, start, start + parent.region_count, slots, epoch, policy, cancelled)


def _working_binding(plan, parents, start, end, slots, epoch, policy, cancelled):
    total, resident = 0, None
    for index, entry in enumerate(plan.regions[start:end]):
        _check(cancelled)
        leaf = nested_original_region_engine(plan, parents, entry)
        if leaf.resolve(strict=True) != leaf:
            raise ValueError("Connected Mini resident archive cannot borrow a linked retained region")
        with _record(leaf, "brain.json", policy) as (root, stamp):
            owner = entry.ancestor["sourceId"]
            config = root.get("config", {})
            width = entry.ancestor["dModel"]
            if (stamp != entry.ancestor["rootSha256"] or root.get("brain_id") != owner or type(config) is not dict
                    or not _integer(config.get("working_memory_slots"), 1)
                    or config.get("d_model") != width or config.get("idea_dim") != width):
                raise ValueError("Connected Mini resident archive lost its exact original regional width or capacity")
            require_snapshot_source_fence(owner, root, leaf, policy=policy)
            total += config["working_memory_slots"]
            if index == 0:
                resident = config.get("memory_resident_items")
    if not _integer(total, 1) or not _integer(resident) or not _integer(slots) or slots > total:
        raise ValueError("Connected Mini resident archive has no exact native workspace or sensory selection")
    return MiniConnectedResidentWorkingBinding(_region_binding(plan.architecture["regions"][start:end]),
        max(1, min(total, resident)), epoch, slots)


def _archived(db, descriptor, extent, policy, cancelled):
    if not _archive_schema(db):
        return
    census = 0
    groups = sorted(resident_scope_catalog(descriptor).values(), key=lambda group: (group["firstRegion"], -group["regionCount"]))
    for group in groups:
        _check(cancelled)
        origin = (group["sourceGraphId"], group["sourceRootSha256"])
        if db.execute(f"SELECT 1 FROM {_ARCHIVE_TABLE} WHERE source_graph_id=? AND slot=0", origin[:1]).fetchone() is None:
            continue
        header, _ = _resident_header(db, policy=policy, extent=extent, origin=origin)
        start, count = group["firstRegion"], group["regionCount"]
        binding = MiniConnectedResidentWorkingBinding(_region_binding(descriptor["regions"][start:start + count]),
            header.get("capacity"), header.get("attentionEpoch"), header.get("sensorySlots"))
        selected = read_mini_connected_resident_working(db, binding, policy=policy, extent=extent, cancelled=cancelled, origin=origin)
        if selected is None or selected.legacy_slots_unproved:
            raise ValueError("Connected Mini dormant resident archive lost its exact original sensory selection")
        census += 1 + len(selected.vectors)
        yield origin, tuple(range(start, start + count)), selected
    if not census or db.execute(f"SELECT COUNT(*) FROM {_ARCHIVE_TABLE}").fetchone() != (census,):
        raise ValueError("Connected Mini resident archive contains rows outside its original selected groups")


def _sources(plan, parents, native, policy, cancelled):
    from .mini_connected_application import _STAGE

    if (type(plan) is not MiniConnectedFlattenedPlan or type(policy) is not ResourcePolicy or type(parents) is not dict
            or set(parents) != {parent.brain_id for parent in plan.parents}):
        raise ValueError("Connected Mini resident archive needs its exact frozen source set")
    allowed = nested_mini_opaque_payload_guard(plan, parents, policy, cancelled)
    for parent in plan.parents:
        _check(cancelled)
        engine = Path(parents[parent.brain_id])
        if engine.resolve(strict=True) != engine or engine.name != "engine" or engine.parent.name != parent.brain_id:
            raise ValueError("Connected Mini resident archive needs its original frozen parent engine")
        with _record(engine, "brain.json", policy) as (root, stamp):
            if stamp != parent.root_sha256 or root != parent.selected_root or "connectedExecution" in root:
                raise ValueError("Connected Mini resident archive cannot transfer an unselected or paused owner")
            require_snapshot_source_fence(parent.brain_id, root, engine, policy=policy)
            if parent.solo is not None:
                if root.get("workspace_items") == []:
                    context = root.get("current_context")
                    if type(context) is dict and context.get("sensorySlots") == 0:
                        continue
                    raise ValueError("Connected Mini nested Merge cannot adopt solo sensory slots without selected resident rows")
                from .mini_connected_solo_resident import read_mini_solo_resident_working
                from .mini_snapshot_transport import _selection

                if not allowed():
                    raise ValueError("Connected Mini nested Merge requires grouped resident working exclusions")
                _, generation = _selection(engine, root)
                with read_mini_solo_resident_working(engine, root, generation["roles"]["plasticity"], policy=policy,
                        cancelled=cancelled, expected_root_sha256=stamp) as solo:
                    if solo is None:
                        raise ValueError("Connected Mini nested Merge lost its selected solo resident bytes")
                    binding = _native_binding(plan, parents, parent, solo.sensory_slots, policy, cancelled)
                    if (binding.regions != (solo.region,) or binding.capacity != solo.capacity
                            or binding.attention_epoch != solo.attention_epoch):
                        raise ValueError("Connected Mini solo resident geometry differs from its original retained region")
                    header = _json({**binding.header(), "rows": len(solo.vectors), "activityClock": solo.activity_clock,
                        "legacySlotsUnproved": False})
                    native[parent.brain_id] = (stamp, parent.application_state["working"]["sha256"], solo.sensory_slots, len(solo.vectors))
                    yield (parent.brain_id, stamp), (parent.first_region,), _Selection(solo.vectors, solo.metadata,
                        solo.activity_clock, header, False)
                continue
            slots = _sensory_slots(engine, parent, policy, cancelled)
            receipt = parent.application_state["working"]
            with _working_image(engine, parent.brain_id, receipt, policy, cancelled) as db:
                active, archived = _native_schema(db), _archive_schema(db)
                if (active or archived) and not allowed():
                    raise ValueError("Connected Mini nested Merge requires grouped resident working exclusions")
                if not active and slots not in (0, None):
                    raise ValueError("Connected Mini nested Merge cannot adopt sensory slots without selected resident bytes")
                if active:
                    if slots is None:
                        raise ValueError("Connected Mini resident archive cannot adopt payload without its selected sensory context")
                    binding = _native_binding(plan, parents, parent, slots, policy, cancelled)
                    state = read_mini_connected_resident_working(db, binding, policy=policy, extent=receipt["bytes"], cancelled=cancelled)
                    if state is None or state.legacy_slots_unproved:
                        raise ValueError("Connected Mini nested Merge cannot adopt inherited unproved legacy sensory slots")
                    native[parent.brain_id] = (stamp, receipt["sha256"], slots, len(state.vectors))
                    yield (parent.brain_id, stamp), tuple(range(parent.first_region, parent.first_region + parent.region_count)), state
                if archived:
                    with _record(engine / _STAGE, _MANIFEST, policy) as (descriptor, _):
                        descriptor = validate_mini_connected_architecture(descriptor)
                        if descriptor["graphId"] != parent.brain_id or descriptor["sha256"] != parent.architecture_sha256:
                            raise ValueError("Connected Mini resident archive selected a different original parent graph")
                        for origin, indices, state in _archived(db, descriptor, receipt["bytes"], policy, cancelled):
                            yield origin, tuple(index + parent.first_region for index in indices), state
            require_snapshot_source_fence(parent.brain_id, root, engine, policy=policy)


def _rows(state):
    yield 0, "", state.header_wire, b"", _seal(0, "", state.header_wire, b"")
    for slot, (item, vector) in enumerate(zip(state.metadata, state.vectors, strict=True), 1):
        wire, data, assembly = _json(item), _tensor_bytes(vector), item["assemblyId"]
        yield slot, assembly, wire, data, _seal(slot, assembly, wire, data)


def _proof(groups, descriptor, policy, cancelled, *, write=None):
    census, count = {}, 0
    scopes = {group["sourceGraphId"]: (group["sourceRootSha256"], tuple(range(group["firstRegion"], group["firstRegion"] + group["regionCount"])))
              for group in resident_scope_catalog(descriptor).values()}
    for origin, indices, state in groups:
        _check(cancelled)
        owner, stamp = origin
        if owner in census or scopes.get(owner) != (stamp, indices):
            raise ValueError("Connected Mini resident archive lost a unique original Root or region scope")
        digest = sha256(_json(origin).encode())
        with policy.reserve_ram(_WINDOW + 8 * state.vectors[0].numel(), "Connected Mini inherited resident activity row"):
            for row in _rows(state):
                _check(cancelled)
                if write is not None:
                    write(origin, row)
                digest.update(row[-1].encode("ascii"))
        count += len(state.vectors)
        census[owner] = digest.hexdigest()
    return {"owners": len(census), "rows": count, "sha256": sha256(_json(census).encode()).hexdigest()}


def nested_mini_resident_archive_proof(plan, parents, *, policy, cancelled=None):
    native = {}
    with closing(_sources(plan, parents, native, policy, cancelled)) as groups:
        proof = _proof(groups, plan.architecture, policy, cancelled)
    if proof["owners"] and not _allow_live_payload(plan, policy):
        raise ValueError("Connected Mini grouped resident working exclusions changed at review")
    return proof, native


def proved_mini_resident_slots(parent, sources):
    binding = None if sources is None else sources.get(parent.brain_id)
    if binding is None:
        return None
    if (type(binding) is not tuple or len(binding) != 4 or not _integer(binding[2]) or not _integer(binding[3], 1)
            or binding[:2] != (parent.root_sha256, parent.application_state["working"]["sha256"])):
        raise ValueError("Connected Mini resident proof does not belong to the selected parent Root and working bank")
    return binding[2]


def nested_mini_active_resident_sensory_slots(plan, sources):
    slots = sum(proved_mini_resident_slots(parent, sources) or 0 for parent in plan.parents)
    if not _integer(slots):
        raise ValueError("Connected Mini active resident slots exceed their exact joined range")
    return slots


def nested_mini_active_resident_count(plan, sources):
    total = 0
    for parent in plan.parents:
        if proved_mini_resident_slots(parent, sources) is not None:
            total += sources[parent.brain_id][3]
    return total


def stage_nested_mini_resident_archive(destination, plan, parents, *, policy, cancelled=None):
    if (type(destination) is not PagedWorkingMemory or destination.policy is not policy or type(plan) is not MiniConnectedFlattenedPlan
            or type(parents) is not dict):
        raise ValueError("Connected Mini resident archive needs its exact unpublished working store")
    path = destination.path
    if (path.resolve(strict=True) != path or path.name != "working.sqlite3" or len(path.parents) < 4
            or path.parents[2].name != "engine" or path.parents[3].name != plan.architecture["graphId"]
            or not path.parents[1].name.startswith(".mini-assembly-") or os.path.lexists(path.parents[2] / "brain.json")
            or any(path.is_relative_to(Path(engine).parent) for engine in parents.values())):
        raise ValueError("Connected Mini resident archive needs the original private destination")
    native, exists = {}, False
    with closing(destination._connect()) as target, target:
        target.execute("BEGIN IMMEDIATE")
        if _archive_schema(target) or _native_schema(target):
            raise ValueError("Connected Mini resident archive needs a clean owner and cannot activate inherited cues")

        def write(origin, row):
            nonlocal exists
            policy.require_disk(3 * (len(row[2].encode()) + len(row[3])) + _WINDOW, "Connected Mini dormant resident activity")
            if not exists:
                target.execute(_ARCHIVE_DDL)
                exists = True
            target.execute(f"INSERT INTO {_ARCHIVE_TABLE} VALUES(?,?,?,?,?,?,?)", (*origin, *row))

        with closing(_sources(plan, parents, native, policy, cancelled)) as groups:
            proof = _proof(groups, plan.architecture, policy, cancelled, write=write)
        _check(cancelled)
        if proof["owners"] and not _allow_live_payload(plan, policy):
            raise ValueError("Connected Mini grouped resident working exclusions changed before selection")
    return proof, native


def verify_nested_mini_resident_archive(engine, descriptor, receipt, expected, *, policy, cancelled=None):
    with (_working_image(engine, descriptor["graphId"], receipt, policy, cancelled) as db,
          closing(_archived(db, descriptor, receipt["bytes"], policy, cancelled)) as groups):
        if _proof(groups, descriptor, policy, cancelled) != expected:
            raise ValueError("Connected Mini resident archive differs from the original selected parent workspaces")


@contextmanager
def _projected_residents(db, plan, parents, sources, extent, policy, cancelled):
    count = nested_mini_active_resident_count(plan, sources)
    if not count:
        yield None
        return
    slots = nested_mini_active_resident_sensory_slots(plan, sources)
    joined = _working_binding(plan, parents, 0, len(plan.regions), slots, 0, policy, cancelled)
    if count > joined.capacity:
        raise ValueError("Connected Mini active resident rows exceed the original joined resident capacity; no rows were dropped")
    if not _archive_schema(db):
        raise ValueError("Connected Mini active residents lost their exact original archive")
    widths = [row[2] for row in joined.regions]
    with policy.reserve_ram(_WINDOW + count * (8 * joined.width + 16384), "Connected Mini exactly projected active residents"):
        vectors, metadata, used = [], [], set()
        for parent in plan.parents:
            _check(cancelled)
            original_slots = proved_mini_resident_slots(parent, sources)
            if original_slots is None:
                continue  # An archived ancestor is not evidence of current activity.
            owner, stamp = parent.brain_id, parent.root_sha256
            original = _native_binding(plan, parents, parent, original_slots, policy, cancelled)
            state = read_mini_connected_resident_working(db, original, policy=policy, extent=extent, cancelled=cancelled,
                origin=(owner, stamp))
            if state is None or state.legacy_slots_unproved or len(state.vectors) != sources[owner][3]:
                raise ValueError("Connected Mini active residents differ from their selected archived rows")
            first, amount = parent.first_region, parent.region_count
            offset = sum(widths[:first])
            for source_vector, original_item in zip(state.vectors, state.metadata, strict=True):
                _check(cancelled)
                projected = torch.zeros(joined.width, dtype=torch.float32)
                # Copy the F32 bits, including signed zero, without converting or mixing the data.
                projected[offset:offset + original.width].view(torch.int32).copy_(source_vector.view(torch.int32))
                item = dict(original_item)
                if item["assemblyId"]:
                    if parent.solo is not None:
                        item["assemblyId"] = f"mini-region-{first}/{item['assemblyId']}"
                    else:
                        region, _, local = item["assemblyId"].partition("/")
                        item["assemblyId"] = f"mini-region-{first + int(region.removeprefix('mini-region-'))}/{local}"
                prior = item.get(WORKING_SCOPE)
                item[WORKING_SCOPE] = ({"firstRegion": first, "regionCount": amount, "sourceGraphId": owner, "sourceRootSha256": stamp}
                    if prior is None else {**prior, "firstRegion": first + prior["firstRegion"]})
                if item["id"] in used:
                    # Only the joined storage key is disambiguated; the exact source item ID stays in the archive.
                    item["id"] = sha256(_json([owner, stamp, item["id"]]).encode()).hexdigest()[:32]
                    if item["id"] in used:
                        raise ValueError("Connected Mini active resident original item identities cannot be disambiguated")
                used.add(item["id"])
                vectors.append(projected)
                metadata.append(item)
        validate_resident_scope_custody(metadata, plan.architecture)
        if len(vectors) != count:
            raise ValueError("Connected Mini active residents lost an exact original row")
        yield joined, vectors, metadata


def stage_nested_mini_active_residents(destination, plan, parents, sources, *, policy, cancelled=None):
    if (type(destination) is not PagedWorkingMemory or destination.policy is not policy
            or type(plan) is not MiniConnectedFlattenedPlan or type(sources) is not dict):
        raise ValueError("Connected Mini active residents need their original staged owner")
    if not sources:
        return
    if not _allow_live_payload(plan, policy):
        raise ValueError("Connected Mini active residents require grouped source exclusions")
    with closing(destination._connect()) as db:
        if _native_schema(db):
            raise ValueError("Connected Mini active residents must not overwrite an existing live bank")
        extent = db.execute("PRAGMA page_count").fetchone()[0] * db.execute("PRAGMA page_size").fetchone()[0]
        with _projected_residents(db, plan, parents, sources, extent, policy, cancelled) as active:
            if active is not None:
                binding, vectors, metadata = active
                write_mini_connected_resident_working(destination, binding, vectors, metadata, _GENESIS_CLOCK, cancelled=cancelled)
    if not _allow_live_payload(plan, policy):
        raise ValueError("Connected Mini active resident policy changed while staging the exact rows")


def verify_nested_mini_active_residents(engine, receipt, plan, parents, sources, *, policy, cancelled=None):
    with _working_image(engine, plan.architecture["graphId"], receipt, policy, cancelled) as db:
        with _projected_residents(db, plan, parents, sources, receipt["bytes"], policy, cancelled) as expected:
            if expected is None:
                if _native_schema(db):
                    raise ValueError("Connected Mini selected unproved active residents")
                return
            binding, vectors, metadata = expected
            state = read_mini_connected_resident_working(db, binding, policy=policy, extent=receipt["bytes"], cancelled=cancelled)
            if (state is None or state.legacy_slots_unproved or state.activity_clock != _GENESIS_CLOCK or state.metadata != metadata
                    or len(state.vectors) != len(vectors) or any(_tensor_bytes(left) != _tensor_bytes(right)
                        for left, right in zip(state.vectors, vectors, strict=True))):
                raise ValueError("Connected Mini selected active residents differ from the exact original coordinates")


def iter_mini_connected_resident_archive(engine, expected_root_sha256, *, policy, cancelled=None):
    """Read selected dormant cues, never as the joined controller's working rows."""
    from .mini_connected_application import _STAGE, _validate_root

    engine = Path(engine)
    owner = engine.parent.name
    if (type(policy) is not ResourcePolicy or engine.name != "engine" or engine.resolve(strict=True) != engine
            or not is_mini_connected_digest(expected_root_sha256)):
        raise ValueError("Connected Mini resident archive needs its original selected Root")
    with _record(engine, "brain.json", policy) as (root, stamp):
        _validate_root(root, owner)
        if stamp != expected_root_sha256 or "connectedExecution" in root or "applicationState" not in root:
            raise ValueError("Connected Mini resident archive needs its exact quiet selected Root")
        with _record(engine / _STAGE, _MANIFEST, policy) as (source, _):
            descriptor = validate_mini_connected_architecture(source)
            if descriptor["graphId"] != owner or descriptor["sha256"] != root["architectureSha256"]:
                raise ValueError("Connected Mini resident archive lost its exact selected architecture")
        declarations = [(owner, root.get("unlearningSourceFence"))]
        declarations.extend((row["sourceId"], None) for row in descriptor["regions"])
        declarations.extend((row["sourceGraphId"], None) for row in mini_connected_selector_sources(descriptor))

        def allowed():
            if any(read_source_fence(source, marker=marker, policy=policy) is not None for source, marker in declarations):
                raise ValueError("Connected Mini dormant resident archive requires grouped source exclusions")

        receipt = root["applicationState"]["working"]
        with _working_image(engine, owner, receipt, policy, cancelled) as db:
            if not _archive_schema(db):
                return
            allowed()
            with _controller_image(engine, owner, root["applicationState"]["conversation"], policy, cancelled) as book:
                if _has_exclusion(book):
                    raise ValueError("Connected Mini dormant resident archive requires grouped source exclusions")
            with closing(_archived(db, descriptor, receipt["bytes"], policy, cancelled)) as groups:
                for (source_id, source_root), indices, state in groups:
                    allowed()
                    header = json.loads(state.header_wire)
                    for item, tensor in zip(state.metadata, state.vectors, strict=True):
                        _check(cancelled)
                        with policy.reserve_ram(_WINDOW + 8 * tensor.numel(), "Connected Mini dormant resident exact row"):
                            yield {"sourceGraphId": source_id, "sourceRootSha256": source_root, "targetRegions": indices,
                                "regionWidths": tuple(descriptor["regions"][index]["dModel"] for index in indices),
                                "attentionEpoch": header["attentionEpoch"], "sensorySlots": header["sensorySlots"],
                                "activityClock": dict(state.activity_clock), "item": item, "tensorBytes": _tensor_bytes(tensor)}
            allowed()


def retire_mini_connected_resident_archive(store):
    if type(store) is not PagedWorkingMemory:
        raise ValueError("Connected Mini resident archive retirement needs its original working store")
    with closing(store._connect()) as db, db:
        db.execute("BEGIN IMMEDIATE")
        if not _archive_schema(db):
            return 0
        count, = db.execute(f"SELECT COUNT(*) FROM {_ARCHIVE_TABLE} WHERE slot>0").fetchone()
        db.execute(f"DROP TABLE {_ARCHIVE_TABLE}")
        return count
