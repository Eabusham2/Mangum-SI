"""Live owner-local OrganicMemoryLifecycle state in the selected F9 working image.

The application Root authenticates the whole SQLite image. This extension
additionally seals each versioned regional snapshot to its original leaf Root
and width. It does not read detached receipts or admit dialogue/text payloads.
"""
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from itertools import groupby
import json
import math
import re
import sqlite3
import struct
import sys

import torch

from .memory_lifecycle import OrganicMemoryLifecycle
from .mini_connected_layout import is_mini_connected_digest, is_mini_connected_id
from .offload import PagedWorkingMemory, ResourcePolicy, _tensor_bytes


TABLE = "mini_connected_regional_lifecycle"
DDL = (f"CREATE TABLE {TABLE}(source_id TEXT NOT NULL,root_sha256 TEXT NOT NULL,width INTEGER NOT NULL CHECK(width>0),"
       "slot INTEGER NOT NULL CHECK(slot>=0),metadata_json BLOB NOT NULL,payload BLOB NOT NULL,sha256 TEXT NOT NULL,"
       "PRIMARY KEY(source_id,slot)) WITHOUT ROWID")
_QUALIFIED = f"main.{TABLE}"
_VERSION = 1
_WINDOW = 65536
_SQLITE_RAM = 2 * 1024 * 1024
_ROW_BYTES = 4096
_SAFE = (1 << 53) - 1
_EPISODE = re.compile(r"[a-f0-9]{32}")
_ASSEMBLY = re.compile(r"[a-f0-9]{24}")
_SOURCE = re.compile(r"[a-z][a-z0-9-]{0,127}")
_TIME = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z")
_COUNTERS = {"cycle": "cycle", "settledExperiences": "settled_experiences", "settledRestCycles": "settled_rest_cycles",
             "expiredAfterimages": "expired_afterimages", "reinforcementEvents": "reinforcement_events"}
_CLOCK = {**_COUNTERS, "lastSettledAt": "last_settled_at", "lastSource": "last_source"}
_STOCK = {"schema": OrganicMemoryLifecycle.SCHEMA, "fixedStages": False, "scoresRecomputedEachCycle": True,
          "rawTextStored": False, "rawTokenIdsStored": False}
_HEADER = {"version", "schema", "dtype", "afterimageCount", "focusCount", "rowsSha256", *_CLOCK}
_ITEM_CYCLES = {"introducedCycle", "lastActiveCycle", "lastRescoredCycle", "lastSettledCycle", "ageCycles", "inactiveCycles"}
_ITEM_SCORES = {"strength", "salience", "novelty", "predictionError", "retentionScore", "activityScore", "plasticityScore",
                "reinforcementDrive", "unfinishedScore"}
_ITEM = {"id", "assemblyId", "source", "rehearsals", "signals", "unfinished", *_ITEM_CYCLES, *_ITEM_SCORES}
_SIGNALS = {"activation", "recurrence", "reuse", "salience", "stability", "interference", "decayPressure"}
_FOCUS = {"assemblyId", "activation", "currentlyFiring"}
_ROW_DOMAIN = b"omni-mini-connected-regional-lifecycle-row-1\0"
_ROWS_DOMAIN = b"omni-mini-connected-regional-lifecycle-ordered-rows-1\0"
_BLOB_LENGTHS = ("CASE WHEN typeof(metadata_json)='blob' THEN length(metadata_json) END,"
                 "CASE WHEN typeof(payload)='blob' THEN length(payload) END")


def _invalid(reason):
    return ValueError(f"Connected Mini regional lifecycle {reason}")


def _check(cancelled):
    if cancelled is not None and cancelled():
        raise InterruptedError("Connected Mini regional lifecycle selection was cancelled")


def _integer(value, minimum=0, maximum=_SAFE):
    return type(value) is int and minimum <= value <= maximum


def _matches(pattern, value):
    return type(value) is str and pattern.fullmatch(value) is not None


@dataclass(frozen=True, slots=True)
class LifecycleScope:
    source_id: str
    root_sha256: str
    width: int

    def __post_init__(self):
        if (not is_mini_connected_id(self.source_id) or not is_mini_connected_digest(self.root_sha256)
                or not _integer(self.width, 1)):
            raise _invalid("requires its exact original owner, Root and width")


def _scopes(scopes):
    by_owner = {}
    for scope in scopes:
        if type(scope) is not LifecycleScope or scope.source_id in by_owner:
            raise _invalid("has an unknown or duplicate trusted scope")
        by_owner[scope.source_id] = scope
    return by_owner


def _timestamp(value):
    if type(value) is not str or not value:
        return type(value) is str
    if _TIME.fullmatch(value) is None:
        return False
    try:
        datetime.fromisoformat(value[:-1] + "+00:00")
    except ValueError:
        return False
    return True


def _clock(record):
    source = record["lastSource"]
    if (not all(_integer(record[key]) for key in _COUNTERS) or not _timestamp(record["lastSettledAt"])
            or type(source) is not str or source and not _matches(_SOURCE, source)):
        raise _invalid("has a malformed stock clock or source label")


def _unit(value):
    return type(value) in (int, float) and 0 <= value <= 1


def _item(item, cycle, seen):
    if (type(item) is not dict or item.keys() != _ITEM or not _matches(_EPISODE, item["id"])
            or seen is not None and item["id"] in seen
            or item["assemblyId"] != "" and not _matches(_ASSEMBLY, item["assemblyId"])
            or not _matches(_SOURCE, item["source"]) or not _integer(item["rehearsals"], 1)
            or type(item["signals"]) is not dict or not item["signals"].keys() <= _SIGNALS
            or not all(_unit(value) for value in item["signals"].values())
            or not all(_unit(item[key]) for key in _ITEM_SCORES)
            or item["unfinished"] is not (item["unfinishedScore"] >= 0.35)
            or not all(_integer(item[key], maximum=cycle) for key in _ITEM_CYCLES)
            or item["introducedCycle"] > item["lastActiveCycle"]):
        raise _invalid("has malformed or non-stock afterimage metadata")
    if seen is not None:
        seen.add(item["id"])


def _focus(item, seen):
    if (type(item) is not dict or item.keys() != _FOCUS or not _matches(_ASSEMBLY, item["assemblyId"])
            or item["assemblyId"] in seen or not _unit(item["activation"]) or type(item["currentlyFiring"]) is not bool):
        raise _invalid("has malformed or non-stock regional focus metadata")
    seen.add(item["assemblyId"])


def validate_lifecycle_metadata(metadata, *, cancelled=None):
    """Check the closed stock metadata shared with F8 source admission."""
    _check(cancelled)
    if (type(metadata) is not dict or metadata.keys() != {*_STOCK, *_CLOCK, "afterimageItems", "scratchItems", "activeFocus"}
            or metadata["schema"] != _STOCK["schema"] or any(metadata[key] is not _STOCK[key] for key in _STOCK if key != "schema")
            or any(type(metadata[key]) is not list for key in ("afterimageItems", "scratchItems", "activeFocus"))
            or len(metadata["afterimageItems"]) != len(metadata["scratchItems"])):
        raise _invalid("requires closed stock OrganicMemoryLifecycle metadata")
    _clock(metadata)
    episodes, focus = set(), set()
    for item, alias in zip(metadata["afterimageItems"], metadata["scratchItems"]):
        _check(cancelled)
        _item(item, metadata["cycle"], episodes)
        _item(alias, metadata["cycle"], None)
        if _json(item) != _json(alias):
            raise _invalid("has an inconsistent stock afterimage alias")
    for item in metadata["activeFocus"]:
        _check(cancelled)
        _focus(item, focus)


def _schema(db):
    rows = db.execute("SELECT type,name,tbl_name,sql FROM main.sqlite_schema "
        "WHERE lower(name)=? OR lower(tbl_name)=? LIMIT 2", (TABLE, TABLE)).fetchall()
    if rows and rows != [("table", TABLE, TABLE, DDL)]:
        raise _invalid("SQLite schema differs")
    return bool(rows)


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _unique(pairs):
    output = {}
    for key, value in pairs:
        if key in output:
            raise _invalid("metadata contains duplicate fields")
        output[key] = value
    return output


def _seal(scope, slot, wire, payload):
    digest = sha256(_ROW_DOMAIN)
    digest.update(_json([scope.source_id, scope.root_sha256, scope.width, slot]).encode("ascii"))
    digest.update(b"\0")
    digest.update(wire)
    digest.update(b"\0")
    digest.update(payload)
    return digest.hexdigest()


def _finite(payload, cancelled):
    raw = memoryview(payload)
    for start in range(0, len(raw), _WINDOW):
        _check(cancelled)
        if any(not math.isfinite(value[0]) for value in struct.iter_unpack("<f", raw[start:start + _WINDOW])):
            raise _invalid("contains a non-finite F32 afterimage")


def _payload(value, width, cancelled):
    if (type(value) is not torch.Tensor or value.dtype is not torch.float32 or value.device.type != "cpu"
            or value.layout is not torch.strided or tuple(value.shape) != (width,)):
        raise _invalid("requires exact owner-local CPU F32 afterimages")
    payload = _tensor_bytes(value)
    _finite(payload, cancelled)
    return payload


def _insert(db, scope, slot, record, payload=b""):
    wire = _json(record).encode("ascii")
    if not 0 < len(wire) <= _ROW_BYTES:
        raise _invalid("exceeds the bounded metadata row extent")
    seal = _seal(scope, slot, wire, payload)
    db.execute(f"INSERT INTO {_QUALIFIED} VALUES(?,?,?,?,?,?,?)",
        (scope.source_id, scope.root_sha256, scope.width, slot, wire, payload, seal))
    return bytes.fromhex(seal)


def _write_scope(db, scope, life, cancelled):
    clock = {key: getattr(life, attr) for key, attr in _CLOCK.items()}
    _clock(clock)
    episodes, focus, digest = set(), set(), sha256(_ROWS_DOMAIN)
    afterimage_count = len(life.afterimage_items)
    for slot, (item, vector) in enumerate(zip(life.afterimage_items, life.afterimage_vectors), 1):
        _check(cancelled)
        _item(item, life.cycle, episodes)
        digest.update(_insert(db, scope, slot, item, _payload(vector, scope.width, cancelled)))
    for slot, item in enumerate(life.active_focus, afterimage_count + 1):
        _check(cancelled)
        _focus(item, focus)
        digest.update(_insert(db, scope, slot, item))
    _insert(db, scope, 0, {**clock, "version": _VERSION, "schema": OrganicMemoryLifecycle.SCHEMA, "dtype": "F32",
                         "afterimageCount": afterimage_count, "focusCount": len(life.active_focus), "rowsSha256": digest.hexdigest()})


def _retirement_bytes(db, cancelled):
    page_size, = db.execute("PRAGMA main.page_size").fetchone()
    if not _integer(page_size, 512, 65536):
        raise _invalid("requires a valid working SQLite page size")
    pages = 4
    with closing(db.execute(f"SELECT {_BLOB_LENGTHS} FROM {_QUALIFIED}")) as rows:
        for metadata, payload in rows:
            _check(cancelled)
            if not _integer(metadata, 1, _ROW_BYTES) or not _integer(payload):
                raise _invalid("old SQLite row exceeds the bounded retirement extent")
            # One row leaf, an index page allowance and any overflow pages.
            pages += 2 + (256 + metadata + payload) // (page_size - 64)
    return 2 * page_size * pages


def write_regional_lifecycles(store, states, *, cancelled=None):
    """Atomically replace the private working image's regional stock, or retire it with {}."""
    if (type(store) is not PagedWorkingMemory or type(store.policy) is not ResourcePolicy or type(states) is not dict
            or sys.byteorder != "little"):
        raise _invalid("requires an owned working store and original F32 stock")
    _check(cancelled)
    _scopes(states)
    disk, width, largest_rows = _WINDOW, 0, 0
    for scope, life in states.items():
        if (type(life) is not OrganicMemoryLifecycle
                or any(type(value) is not list for value in (life.afterimage_vectors, life.afterimage_items, life.active_focus))
                or len(life.afterimage_vectors) != len(life.afterimage_items)):
            raise _invalid("afterimage vectors and metadata do not align")
        rows = len(life.afterimage_items) + len(life.active_focus)
        disk += 3 * ((rows + 1) * (_ROW_BYTES + 256) + 4 * scope.width * len(life.afterimage_items))
        largest_rows = max(largest_rows, rows)
        if life.afterimage_vectors:
            width = max(width, scope.width)
    with (store.policy.reserve_ram(_SQLITE_RAM + _WINDOW + 12 * width + 16 * _ROW_BYTES + 256 * largest_rows,
                                  "Connected Mini regional lifecycle row write"), closing(store._connect()) as db, db):
        db.execute("BEGIN IMMEDIATE")
        _check(cancelled)
        replace = _schema(db)
        if replace or states:
            disk += _retirement_bytes(db, cancelled) if replace else 0
            store.policy.require_disk(disk, "Connected Mini regional lifecycle SQLite write")
        if replace:
            # A SQLite backup can copy freelist pages. Do not carry the old
            # live rows in a new selection after replacement/Fresh Attention.
            if db.execute("PRAGMA main.secure_delete=ON").fetchone() != (1,):
                raise _invalid("cannot retire the previous live rows")
            db.execute(f"DROP TABLE {_QUALIFIED}")
        if states:
            db.execute(DDL)
            for scope, life in states.items():
                _check(cancelled)
                _write_scope(db, scope, life, cancelled)
        _check(cancelled)


@contextmanager
def _read_view(db):
    # Keep the small length census and later payload reads in one snapshot even
    # when the caller opens a mutable SQLite copy instead of the sealed image.
    db.execute("SAVEPOINT mini_lifecycle_read")
    try:
        yield
    finally:
        db.execute("RELEASE mini_lifecycle_read")


def _measure(db, scopes, extent, cancelled):
    total, cost = 0, _WINDOW
    payload_limit = min(extent, max((4 * scope.width for scope in scopes.values()), default=0))
    # SQLite can check the byte length of a BLOB without loading its data.
    # Don't let a large TEXT value force decoding before this census.
    with closing(db.execute(f"SELECT length(CAST(source_id AS BLOB)),length(CAST(root_sha256 AS BLOB)),"
                            f"{_BLOB_LENGTHS},length(CAST(sha256 AS BLOB)) FROM {_QUALIFIED}")) as rows:
        for owner, root, metadata, payload, seal in rows:
            _check(cancelled)
            if (not _integer(owner, 1, 128) or root != 64 or not _integer(metadata, 1, _ROW_BYTES)
                    or not _integer(payload, maximum=payload_limit) or seal != 64):
                raise _invalid("row exceeds its bounded selected extent")
            total += owner + root + metadata + payload + seal
            if total > extent:
                raise _invalid("rows exceed the selected SQLite extent")
            cost += 16 * metadata + 2 * payload + 1024
    return cost


def _read_row(row, scope, slot, size):
    owner, root, width, position, wire, payload, seal = row
    if (owner != scope.source_id or root != scope.root_sha256 or not _integer(width, scope.width, scope.width)
            or not _integer(position, slot, slot)):
        raise _invalid("row differs from its trusted regional owner, Root, width or order")
    if (type(wire) is not bytes or not wire.isascii() or not 0 < len(wire) <= _ROW_BYTES or type(payload) is not bytes
            or len(payload) != size or not is_mini_connected_digest(seal) or seal != _seal(scope, slot, wire, payload)):
        raise _invalid("row checksum or typed extent differs")
    try:
        record = json.loads(wire, object_pairs_hook=_unique)
        if type(record) is dict and _json(record).encode("ascii") == wire:
            return record, payload, bytes.fromhex(seal)
    except (ValueError, RecursionError) as error:
        raise _invalid("metadata is not canonical stock JSON") from error
    raise _invalid("metadata is not canonical stock JSON")


def _read_scope(rows, scope, extent, cancelled):
    header, _, _ = _read_row(next(rows), scope, 0, 0)
    if (header.keys() != _HEADER or type(header["version"]) is not int or header["version"] != _VERSION
            or header["schema"] != OrganicMemoryLifecycle.SCHEMA or header["dtype"] != "F32"
            or not is_mini_connected_digest(header["rowsSha256"])):
        raise _invalid("has an unsupported stock format or version")
    _clock(header)
    afterimages, focus_rows = header["afterimageCount"], header["focusCount"]
    if (not _integer(afterimages) or not _integer(focus_rows) or afterimages * 4 * scope.width + focus_rows > extent):
        raise _invalid("has impossible regional row counts")
    life = OrganicMemoryLifecycle(**{attr: header[key] for key, attr in _CLOCK.items()})
    episodes, focus, digest = set(), set(), sha256(_ROWS_DOMAIN)
    slot = 0
    for slot, row in enumerate(rows, 1):
        _check(cancelled)
        if slot > afterimages + focus_rows:
            raise _invalid("includes extra rows outside its sealed counts")
        afterimage = slot <= afterimages
        record, payload, seal = _read_row(row, scope, slot, 4 * scope.width if afterimage else 0)
        digest.update(seal)
        if afterimage:
            _item(record, life.cycle, episodes)
            _finite(payload, cancelled)
            life.afterimage_items.append(record)
            life.afterimage_vectors.append(torch.frombuffer(bytearray(payload), dtype=torch.float32))
        else:
            _focus(record, focus)
            life.active_focus.append(record)
    if slot != afterimages + focus_rows or digest.hexdigest() != header["rowsSha256"]:
        raise _invalid("regional row count or snapshot checksum differs")
    return life


def read_regional_lifecycles(db, scopes, *, policy, extent, cancelled=None):
    """Restore a verified working selection; never infer state from the retained leaf."""
    if (not isinstance(db, sqlite3.Connection) or type(policy) is not ResourcePolicy
            or not _integer(extent, 100) or sys.byteorder != "little"):
        raise _invalid("requires its exact selected SQLite extent and resource policy")
    _check(cancelled)
    scopes = _scopes(scopes)
    with policy.reserve_ram(_SQLITE_RAM, "Connected Mini regional lifecycle SQLite reader"), _read_view(db):
        if not _schema(db):
            return {}
        cost = _measure(db, scopes, extent, cancelled)
        with (policy.reserve_ram(cost, "Connected Mini restored regional lifecycle stock"),
              closing(db.execute(f"SELECT * FROM {_QUALIFIED} ORDER BY source_id,slot")) as rows):
            scoped_lifecycles = {}
            for owner, group in groupby(rows, key=lambda row: row[0]):
                _check(cancelled)
                scope = scopes.get(owner)
                if scope is None:
                    raise _invalid("contains an owner outside the trusted regional selection")
                scoped_lifecycles[scope] = _read_scope(group, scope, extent, cancelled)
            _check(cancelled)
            if not scoped_lifecycles:
                raise _invalid("SQLite extension has no sealed scopes")
            return scoped_lifecycles
