"""Original format-9 resident workspace in its Root-selected working image.

The context counter is checked as diagnostics, never used to create evidence
of sensory payload. The selected SQLite cohort owns the exact native F32 rows.
"""
from contextlib import closing
from dataclasses import dataclass
from hashlib import sha256
import json
import math
import struct
import sys

import torch

from .activity_clock import ActivityClock
from .mini_connected_layout import is_mini_connected_digest, is_mini_connected_id
from .mini_connected_sources import _check, _unique_json
from .offload import PagedWorkingMemory, ResourcePolicy, _tensor_bytes


_WINDOW = 65536
_SAFE = (1 << 53) - 1
_ROW_BYTES = 4096
_TABLE = "mini_connected_resident_working"
_DDL = (f"CREATE TABLE {_TABLE}(slot INTEGER PRIMARY KEY CHECK(slot>=0),assembly_id TEXT NOT NULL,"
        "metadata_json TEXT NOT NULL,payload BLOB NOT NULL,sha256 TEXT NOT NULL)")
_ARCHIVE_TABLE = "mini_connected_inherited_resident_working"
_ARCHIVE_DDL = (f"CREATE TABLE {_ARCHIVE_TABLE}(source_graph_id TEXT NOT NULL,source_root_sha256 TEXT NOT NULL,"
    "slot INTEGER NOT NULL CHECK(slot>=0),assembly_id TEXT NOT NULL,metadata_json TEXT NOT NULL,payload BLOB NOT NULL,"
    "sha256 TEXT NOT NULL,PRIMARY KEY(source_graph_id,slot)) WITHOUT ROWID")
WORKING_SCOPE = "connectedMiniWorkingScope"


def _integer(value, minimum=0):
    return type(value) is int and minimum <= value <= _SAFE


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


@dataclass(frozen=True, slots=True)
class MiniConnectedResidentWorkingBinding:
    regions: tuple[tuple[str, str, int], ...]  # Original regional owner, generation, width, in decoder order.
    capacity: int
    attention_epoch: int
    sensory_slots: int

    def __post_init__(self):
        if (type(self.regions) is not tuple or not self.regions
                or any(type(row) is not tuple or len(row) != 3 or not is_mini_connected_id(row[0])
                    or not is_mini_connected_digest(row[1]) or not _integer(row[2], 1) for row in self.regions)
                or not _integer(self.width, 1) or len({row[0] for row in self.regions}) != len(self.regions)
                or not _integer(self.capacity, 1) or not _integer(self.attention_epoch) or not _integer(self.sensory_slots)):
            raise ValueError("Connected Mini resident working binding needs its exact regional geometry and attention")

    @property
    def width(self):
        return sum(row[2] for row in self.regions)

    def header(self):
        # Region identities do not change when only the *joint* owner is
        # legitimately rekeyed. That new Root still selects its own cohort.
        return {"version": 1, "dtype": "F32", "width": self.width, "capacity": self.capacity,
            "regionSha256": sha256(_json(self.regions).encode()).hexdigest(),
            "attentionEpoch": self.attention_epoch, "sensorySlots": self.sensory_slots}


@dataclass(slots=True)
class _Selection:
    vectors: list[torch.Tensor]
    metadata: list[dict]
    activity_clock: dict
    header_wire: str
    legacy_slots_unproved: bool


def _known_schema(db, table, ddl):
    rows = db.execute("SELECT type,name,sql FROM sqlite_schema WHERE lower(name)=? OR lower(tbl_name)=? LIMIT 2",
        (table, table)).fetchall()
    if rows and rows != [("table", table, ddl)]:
        raise ValueError("Connected Mini resident working schema differs")
    return bool(rows)


def _schema(db):
    return _known_schema(db, _TABLE, _DDL)


def _archive_schema(db):
    return _known_schema(db, _ARCHIVE_TABLE, _ARCHIVE_DDL)


def _seal(slot, assembly_id, wire, payload):
    digest = sha256(_json([slot, assembly_id, wire]).encode())
    digest.update(payload)
    return digest.hexdigest()


def _item(wire, assembly_id, binding):
    from .mini_connected_merge_working import _metadata

    if type(assembly_id) is not str or len(assembly_id) > 64 or type(wire) is not str:
        raise ValueError("Connected Mini resident working item lost its original assembly or metadata")
    original = json.loads(wire, object_pairs_hook=_unique_json)
    if type(original) is not dict or _json(original) != wire:
        raise ValueError("Connected Mini resident working item metadata is not canonical")
    plain = {key: value for key, value in original.items() if key != WORKING_SCOPE}
    _, region = _metadata(_json(plain), assembly_id, len(binding.regions), solo=len(binding.regions) == 1)
    if WORKING_SCOPE in original:
        scope = original[WORKING_SCOPE]
        if (type(scope) is not dict or set(scope) != {"sourceGraphId", "sourceRootSha256", "firstRegion", "regionCount"}
                or not is_mini_connected_id(scope["sourceGraphId"]) or not is_mini_connected_digest(scope["sourceRootSha256"])
                or not _integer(scope["firstRegion"]) or not _integer(scope["regionCount"], 1)
                or scope["firstRegion"] + scope["regionCount"] > len(binding.regions)
                or region is not None and not scope["firstRegion"] <= region[0] < scope["firstRegion"] + scope["regionCount"]):
            raise ValueError("Connected Mini resident working lost its exact ordered source scope")
    return original


def resident_scope_catalog(descriptor):
    from .mini_connected_layout import mini_connected_selector_sources

    origins = {row["sourceGraphId"]: row for row in mini_connected_selector_sources(descriptor)}
    for index, region in enumerate(descriptor["regions"]):
        owner = region["sourceId"]
        if owner in origins:
            raise ValueError("Connected Mini resident working has an ambiguous original region owner")
        origins[owner] = {"sourceGraphId": owner, "sourceRootSha256": region["rootSha256"], "firstRegion": index, "regionCount": 1}
    return origins


def validate_resident_scope_custody(metadata, descriptor):
    origins = resident_scope_catalog(descriptor)
    for item in metadata:
        if WORKING_SCOPE not in item:
            continue
        scope = item[WORKING_SCOPE]
        group = origins.get(scope["sourceGraphId"])
        if group is None or any(scope[key] != group[key] for key in ("sourceRootSha256", "firstRegion", "regionCount")):
            raise ValueError("Connected Mini resident working scope is not part of its selected Root")


def _require_scoped_bytes(data, item, binding):
    scope = item.get(WORKING_SCOPE)
    if scope is not None:
        start, stop = scope["firstRegion"], scope["firstRegion"] + scope["regionCount"]
        bounds = tuple(sum(row[2] for row in binding.regions[:at]) * 4 for at in (start, stop))
        raw = memoryview(data)
        if any(raw[:bounds[0]]) or any(raw[bounds[1]:]):
            raise ValueError("Connected Mini resident working has data outside its exact regional coordinates")


def write_mini_connected_resident_working(store, binding, vectors, metadata, clock, *, legacy_slots_unproved=False, cancelled=None):
    """Write only the actual resident vectors, or retire the previous selection."""
    if (type(store) is not PagedWorkingMemory or type(store.policy) is not ResourcePolicy
            or type(binding) is not MiniConnectedResidentWorkingBinding or type(vectors) is not list or type(metadata) is not list
            or len(vectors) != len(metadata) or len(vectors) > binding.capacity or sys.byteorder != "little"
            or type(legacy_slots_unproved) is not bool or legacy_slots_unproved and binding.sensory_slots == 0):
        raise ValueError("Connected Mini resident working needs the original admitted workspace")
    _check(cancelled)
    width = binding.width
    if vectors:
        ActivityClock.from_state(clock)
        if clock is None:
            raise ValueError("Connected Mini resident working needs its original activity coordinate")
        store.policy.require_disk(_WINDOW + 3 * len(vectors) * (_ROW_BYTES + 4 * width), "Connected Mini resident working SQLite write")
    with (store.policy.reserve_ram(_WINDOW + 12 * width + 16 * _ROW_BYTES, "Connected Mini original resident workspace row"),
          closing(store._connect()) as db, db):
        db.execute("BEGIN IMMEDIATE")
        if _schema(db):
            db.execute(f"DROP TABLE {_TABLE}")
        if not vectors:
            return
        db.execute(_DDL)
        header = _json({**binding.header(), "rows": len(vectors), "activityClock": clock, "legacySlotsUnproved": legacy_slots_unproved})

        def insert(slot, assembly, wire, payload):
            db.execute(f"INSERT INTO {_TABLE} VALUES(?,?,?,?,?)", (slot, assembly, wire, payload, _seal(slot, assembly, wire, payload)))

        insert(0, "", header, b"")
        ids = set()
        for slot, (vector, item) in enumerate(zip(vectors, metadata, strict=True), 1):
            _check(cancelled)
            if (type(vector) is not torch.Tensor or vector.dtype is not torch.float32 or vector.device.type != "cpu"
                    or tuple(vector.shape) != (width,) or not bool(torch.isfinite(vector).all()) or type(item) is not dict):
                raise ValueError("Connected Mini resident working needs finite native F32 vector rows")
            wire = _json(item)
            if len(wire.encode()) > _ROW_BYTES:
                raise ValueError("Connected Mini resident working metadata exceeds its bounded row")
            item = _item(wire, item.get("assemblyId"), binding)
            if item["id"] in ids:
                raise ValueError("Connected Mini resident working item identities overlap")
            ids.add(item["id"])
            payload = _tensor_bytes(vector)
            _require_scoped_bytes(payload, item, binding)
            insert(slot, item["assemblyId"], wire, payload)
        _check(cancelled)


def _scope(origin):
    if origin is None:
        return _TABLE, "", ()
    if (type(origin) is not tuple or len(origin) != 2 or not is_mini_connected_id(origin[0])
            or not is_mini_connected_digest(origin[1])):
        raise ValueError("Connected Mini resident working needs its exact original Root and owner")
    return _ARCHIVE_TABLE, " AND source_graph_id=? AND source_root_sha256=?", origin


def _resident_header(db, *, policy, extent, origin=None):
    table, scope, args = _scope(origin)
    head = db.execute(f"SELECT length(CAST(assembly_id AS BLOB)),length(CAST(metadata_json AS BLOB)),length(payload) FROM {table} WHERE slot=0{scope}", args).fetchone()
    if head is None or head[0] != 0 or not _integer(head[1], 1) or head[1] > min(extent, 2048) or head[2] != 0:
        raise ValueError("Connected Mini resident working lost its exact bounded header")
    with policy.reserve_ram(_WINDOW, "Connected Mini selected resident workspace header"):
        assembly, wire, payload, seal = db.execute(f"SELECT assembly_id,metadata_json,payload,sha256 FROM {table} WHERE slot=0{scope}", args).fetchone()
        if assembly != "" or type(wire) is not str or payload != b"" or seal != _seal(0, assembly, wire, payload):
            raise ValueError("Connected Mini resident working header checksum differs")
        record = json.loads(wire, object_pairs_hook=_unique_json)
        if type(record) is not dict or _json(record) != wire:
            raise ValueError("Connected Mini resident working header is not canonical")
        return record, wire


def read_mini_connected_resident_working(db, binding, *, policy, extent, cancelled=None, origin=None):
    """Read only from the caller's already verified selected working image."""
    if not (_schema(db) if origin is None else _archive_schema(db)):
        return None  # Older saves may have a nonzero context counter but no vectors.
    if (type(binding) is not MiniConnectedResidentWorkingBinding or type(policy) is not ResourcePolicy
            or not _integer(extent, 100) or sys.byteorder != "little"):
        raise ValueError("Connected Mini resident working needs its verified selected image and binding")
    table, scope, args = _scope(origin)
    record, header_wire = _resident_header(db, policy=policy, extent=extent, origin=origin)
    expected = binding.header()
    fields = set(expected) | {"rows", "activityClock"}
    if (not fields <= record.keys() <= fields | {"legacySlotsUnproved"}
            or _json({key: record[key] for key in expected}) != _json(expected)):
        raise ValueError("Connected Mini resident working lost its exact original binding")
    legacy = record.get("legacySlotsUnproved", binding.sensory_slots > 0)
    rows, clock = record["rows"], record["activityClock"]
    width = binding.width
    if (type(legacy) is not bool or legacy and binding.sensory_slots == 0 or not _integer(rows, 1) or rows > binding.capacity
            or rows * 4 * width > extent or clock is None or db.execute(f"SELECT COUNT(*) FROM {table} WHERE 1{scope}", args).fetchone() != (1 + rows,)):
        raise ValueError("Connected Mini resident working rows or clock differ from the selected extent")
    ActivityClock.from_state(clock)
    vectors, metadata, ids = [], [], set()
    with policy.reserve_ram(_WINDOW + 12 * width + rows * (4 * width + 16 * _ROW_BYTES), "Connected Mini selected resident workspace readback"):
        for slot in range(1, rows + 1):
            _check(cancelled)
            sizes = db.execute(f"SELECT length(CAST(assembly_id AS BLOB)),length(CAST(metadata_json AS BLOB)),length(payload) FROM {table} WHERE slot=?{scope}", (slot, *args)).fetchone()
            if (sizes is None or not _integer(sizes[0]) or not _integer(sizes[1], 1) or sizes[0] > 64
                    or sizes[1] > _ROW_BYTES or sizes[2] != 4 * width):
                raise ValueError("Connected Mini resident working row lost its original typed extent")
            assembly, wire, payload, seal = db.execute(f"SELECT assembly_id,metadata_json,payload,sha256 FROM {table} WHERE slot=?{scope}", (slot, *args)).fetchone()
            if (type(assembly) is not str or type(wire) is not str or type(payload) is not bytes or len(payload) != 4 * width
                    or seal != _seal(slot, assembly, wire, payload)
                    or any(not math.isfinite(value[0]) for value in struct.iter_unpack("<f", payload))):
                raise ValueError("Connected Mini resident working row checksum or F32 activity differs")
            item = _item(wire, assembly, binding)
            _require_scoped_bytes(payload, item, binding)
            if item["id"] in ids:
                raise ValueError("Connected Mini resident working item identities overlap")
            ids.add(item["id"])
            metadata.append(item)
            vectors.append(torch.frombuffer(bytearray(payload), dtype=torch.float32))
    return _Selection(vectors, metadata, clock, header_wire, legacy)


def resident_working_binding_for_controller(brain):
    regions = tuple((region.identity.parent_id, region.identity.generation_sha256, region.config.d_model) for region in brain.decoder.regions)
    binding = MiniConnectedResidentWorkingBinding(regions,
        max(1, min(brain.config.working_memory_slots, brain.config.memory_resident_items)),
        brain._attention_epoch(), brain.current_context["sensorySlots"])
    if binding.width != brain.config.idea_dim:
        raise ValueError("Connected Mini resident working width differs from its actual controller")
    return binding


def stage_mini_connected_resident_working(brain, stores, *, cancelled=None):
    # The checkpoint writer has already verified its mounted Worker owner.
    owner = brain._owned_activity_clock()
    clock = owner.snapshot()
    basis = getattr(brain, "_mini_connected_resident_working_clock", None)
    if basis is not None:
        original, opened_at, saved_at = basis
        if owner is not original:
            raise ValueError("Connected Mini resident working lost its restored clock owner")
        clock["elapsed"] = saved_at + max(0.0, clock["elapsed"] - opened_at)
    binding = resident_working_binding_for_controller(brain)
    legacy = binding.sensory_slots > 0 and getattr(brain, "_mini_connected_legacy_unbound_sensory", False)
    write_mini_connected_resident_working(stores.paged_working_memory, binding, brain.working_memory, brain.workspace_items,
        clock, legacy_slots_unproved=legacy, cancelled=cancelled)
    brain._mini_connected_legacy_unbound_sensory = legacy


def restore_mini_connected_resident_working(brain, stores, *, cancelled=None):
    """Attach once before the verified application clone enters the Worker."""
    from .mini_connected_controller_state import _require_controller

    mount = _require_controller(brain, stores)
    state = None
    with closing(stores.paged_working_memory._connect()) as db:
        archive = _archive_schema(db)
        if _schema(db):
            if (stores.selected_controller_state is None or brain.working_memory or brain.workspace_items
                    or hasattr(brain, "_mini_connected_resident_working_clock")):
                raise ValueError("Connected Mini resident working cannot replace another controller or lost its selected context")
            extent = mount.checkpoint.selected_root["applicationState"]["working"]["bytes"]
            state = read_mini_connected_resident_working(db, resident_working_binding_for_controller(brain),
                policy=stores.policy, extent=extent, cancelled=cancelled)
    scoped = state is not None and any(WORKING_SCOPE in item for item in state.metadata)
    if scoped or archive:
        from .mini_connected_application import _STAGE
        from .mini_connected_layout import mini_connected_selector_sources, validate_mini_connected_architecture
        from .mini_connected_sources import _MANIFEST, _record
        from .unlearning_fence import read_source_fence

        with _record(stores.engine / _STAGE, _MANIFEST, stores.policy) as (value, _):
            descriptor = validate_mini_connected_architecture(value)
            root = mount.checkpoint.selected_root
            if descriptor["graphId"] != brain.brain_id or descriptor["sha256"] != root["architectureSha256"]:
                raise ValueError("Connected Mini resident working lost its exact assembled owner")
            if scoped:
                validate_resident_scope_custody(state.metadata, descriptor)
            origins = [row["sourceGraphId"] for row in mini_connected_selector_sources(descriptor)]
            leaves = [row["sourceId"] for row in descriptor["regions"]]
            if scoped and (read_source_fence(brain.brain_id, marker=root.get("unlearningSourceFence"), policy=stores.policy) is not None
                    or any(read_source_fence(owner, policy=stores.policy) is not None for owner in (*origins, *leaves))):
                raise ValueError("Connected Mini active resident cues require grouped source exclusions")
            brain._mini_connected_working_origin_ids = tuple(sorted(set(origins + leaves)))
    if state is None:
        brain._mini_connected_legacy_unbound_sensory = brain.current_context["sensorySlots"] > 0
        return
    brain.working_memory, brain.workspace_items = state.vectors, state.metadata
    brain._mini_connected_legacy_unbound_sensory = state.legacy_slots_unproved
    owner = brain._owned_activity_clock()
    brain._mini_connected_resident_working_clock = owner, owner.now(), state.activity_clock["elapsed"]
