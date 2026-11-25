"""Closed construction records for actual append-only native Ultra growth.

These are construction frontiers, not a substitute for learned neural state.
Byte RNG states belong to a private CPU generator; none is a process RNG.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import re


FORMAT = "omni-ultra-native-growth-history"
VERSION = 1
MAX_INTEGER = (1 << 53) - 1
MAX_RNG_BYTES = 65536
_NAMESPACE = re.compile(r"growth:[0-9a-f]{64}\Z")
_PATH = re.compile(r"(?:[A-Za-z_][A-Za-z_0-9]*|[0-9]+)(?:\.(?:[A-Za-z_][A-Za-z_0-9]*|[0-9]+))*\Z")


@dataclass(frozen=True)
class GrowthRecord:
    ordinal: int
    target: str
    kind: str
    count: int
    experts_before: int
    depth_before: int
    namespace: str
    geometry: tuple
    constructor_counter: int
    rng_before: bytes
    rng_construction: bytes
    rng_after: bytes
    prototype_levels: bytes
    prototype_random: bool
    # (FFN index, receiving level, update interval, factor rank, expert index).
    # Empty for the byte-identical expert/depth wire representation.
    nap_memory: tuple = ()


_WIRE = (
    ("ordinal", "ordinal"), ("targetPath", "target"), ("kind", "kind"), ("count", "count"),
    ("expertsBefore", "experts_before"), ("depthBefore", "depth_before"), ("namespace", "namespace"),
    ("geometry", "geometry"), ("constructorCounter", "constructor_counter"),
    ("rngBefore", "rng_before"), ("rngConstruction", "rng_construction"), ("rngAfter", "rng_after"),
    ("prototypeLevels", "prototype_levels"), ("prototypeRandom", "prototype_random"))
_BINARY = {"rng_before", "rng_construction", "rng_after", "prototype_levels"}


def _integer(value, label, minimum=0):
    if type(value) is not int or not minimum <= value <= MAX_INTEGER:
        raise ValueError("Ultra growth " + label + " is not a bounded integer")


def validate_record(record):
    if type(record) is not GrowthRecord:
        raise ValueError("Ultra growth requires an exact immutable construction record")
    for field in ("ordinal", "experts_before", "depth_before"):
        _integer(getattr(record, field), field)
    for field in ("count", "constructor_counter"):
        _integer(getattr(record, field), field, 1)
    if (type(record.target) is not str or len(record.target) > 4096
            or (record.target and _PATH.fullmatch(record.target) is None)):
        raise ValueError("Ultra growth target path is invalid")
    if type(record.namespace) is not str or _NAMESPACE.fullmatch(record.namespace) is None:
        raise ValueError("Ultra growth namespace is invalid")
    if record.kind not in ("expert", "depth", "nap-expert") or type(record.kind) is not str:
        raise ValueError("Ultra growth operation is unsupported")
    if type(record.geometry) is not tuple or len(record.geometry) != 5:
        raise ValueError("Ultra growth geometry has another schema")
    width, hidden, heads, context, dropout = record.geometry
    for value in (width, hidden, heads, context): _integer(value, "geometry", 1)
    if width % heads or (width // heads) % 2:
        raise ValueError("Ultra growth attention geometry is invalid")
    if type(dropout) not in (int, float) or not math.isfinite(dropout) or not 0 <= dropout < 1:
        raise ValueError("Ultra growth dropout is invalid")
    for field in ("rng_before", "rng_construction", "rng_after"):
        value = getattr(record, field)
        if type(value) is not bytes or not 1 <= len(value) <= MAX_RNG_BYTES:
            raise ValueError("Ultra growth private RNG frontier is invalid")
    if type(record.prototype_levels) is not bytes or type(record.prototype_random) is not bool:
        raise ValueError("Ultra growth prototype has another representation")
    if type(record.nap_memory) is not tuple:
        raise ValueError("Ultra growth Nap frontier must remain immutable")
    if record.kind == "nap-expert":
        if type(record.nap_memory) is not tuple or len(record.nap_memory) != 5:
            raise ValueError("Nap growth needs its exact receiving FFN/level/rank frontier")
        ffn, level, interval, rank, expert = record.nap_memory
        for field in (ffn, level, expert): _integer(field, "Nap frontier")
        _integer(interval, "Nap interval", 1); _integer(rank, "Nap rank", 1)
        if (ffn >= record.depth_before or rank > width or record.count != 1
                or record.prototype_levels or record.prototype_random):
            raise ValueError("Nap growth exceeds its existing FFN or native factor geometry")
    elif record.nap_memory:
        raise ValueError("ordinary growth cannot claim a Nap memory frontier")
    elif record.kind == "expert":
        if record.count != 1 or len(record.prototype_levels) != width or any(value not in (0, 1, 255) for value in record.prototype_levels):
            raise ValueError("Ultra growth prototype is not its exact initial ternary route")
    elif record.prototype_levels or record.prototype_random:
        raise ValueError("depth growth cannot carry an expert prototype")
    return record


def record_reserve(record):
    validate_record(record)
    return 8192 + len(record.target) * 4 + sum(len(getattr(record, key)) * 2 for key in _BINARY)


def history_reserve(history):
    if type(history) is not tuple:
        raise ValueError("Ultra growth journal is not immutable")
    return 1024 + sum(record_reserve(record) + 64 for record in history)


def encode_record(record):
    validate_record(record)
    result = {wire: (getattr(record, field).hex() if field in _BINARY else
                   list(record.geometry) if field == "geometry" else getattr(record, field))
            for wire, field in _WIRE}
    if record.kind == "nap-expert":
        result["napMemory"] = {"format": "omni-nap-native-contact-growth", "version": 1,
            **dict(zip(("feedForward", "level", "updateInterval", "rank", "expert"), record.nap_memory))}
    return result


def wire_record_reserve(value):
    """Check the closed wire shape before allocating decoded RNG/code bytes."""
    fields = {wire for wire, _field in _WIRE}
    if type(value) is not dict or set(value) != (fields | {"napMemory"} if value.get("kind") == "nap-expert" else fields):
        raise ValueError("Ultra growth record has missing or extra fields")
    if value["kind"] == "nap-expert":
        _nap_wire(value["napMemory"])
    geometry = value["geometry"]
    if type(geometry) is not list or len(geometry) != 5:
        raise ValueError("Ultra growth geometry has another schema")
    for part in geometry[:4]: _integer(part, "geometry", 1)
    size = 8192
    for wire, field in _WIRE:
        part = value[wire]
        if field in _BINARY:
            limit = MAX_RNG_BYTES if field != "prototype_levels" else geometry[0]
            if type(part) is not str or len(part) > limit * 2 or len(part) % 2:
                raise ValueError("Ultra growth byte field is not bounded hexadecimal")
            size += len(part) * 4
        elif type(part) is str:
            if len(part) > 4096: raise ValueError("Ultra growth metadata string is unbounded")
            size += len(part) * 4
    return size


def decode_record(value):
    wire_record_reserve(value)
    fields = {}
    for wire, field in _WIRE:
        part = value[wire]
        if field in _BINARY:
            if any(char not in "0123456789abcdef" for char in part):
                raise ValueError("Ultra growth byte field is not canonical bounded hexadecimal")
            part = bytes.fromhex(part)
        elif field == "geometry":
            if type(part) is not list or len(part) != 5:
                raise ValueError("Ultra growth geometry has another schema")
            part = tuple(part)
        fields[field] = part
    if value["kind"] == "nap-expert": fields["nap_memory"] = _nap_wire(value["napMemory"])
    return validate_record(GrowthRecord(**fields))


def _nap_wire(value):
    names = ("feedForward", "level", "updateInterval", "rank", "expert")
    if (type(value) is not dict or set(value) != {"format", "version", *names}
            or value["format"] != "omni-nap-native-contact-growth" or type(value["version"]) is not int or value["version"] != 1):
        raise ValueError("Nap native contact growth has another closed versioned schema")
    result = tuple(value[name] for name in names)
    for name, part in zip(names, result): _integer(part, "Nap " + name, 1 if name in ("updateInterval", "rank") else 0)
    return result


def nap_history_layout(records):
    """Validate complete ordered per-FFN receiving-memory append frontiers."""
    result = {}
    for record in records:
        validate_record(record)
        if record.kind != "nap-expert": continue
        ffn, level, interval, rank, expert = record.nap_memory
        levels = result.setdefault(ffn, [])
        if level > len(levels): raise ValueError("Nap growth skipped a receiving-memory level")
        if level == len(levels):
            if expert != 0 or levels and (interval <= levels[-1][0] or interval % levels[-1][0]):
                raise ValueError("Nap growth lost its ordered divisible memory-update intervals")
            levels.append([interval, rank, 0])
        current = levels[level]
        if current != [interval, rank, expert]:
            raise ValueError("Nap growth changed a level geometry or skipped its exact expert frontier")
        current[2] += 1
    return {ffn: tuple(tuple(level) for level in levels) for ffn, levels in result.items()}


__all__ = ["FORMAT", "VERSION", "GrowthRecord", "validate_record", "record_reserve", "history_reserve", "encode_record", "decode_record", "wire_record_reserve", "nap_history_layout"]
