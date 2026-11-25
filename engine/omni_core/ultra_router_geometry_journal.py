"""Closed construction-only router growth history; never learned weights."""
from __future__ import annotations

from dataclasses import dataclass

FORMAT = "omni-ultra-native-router-geometry"
VERSION = 1
MAX_INTEGER = (1 << 53) - 1
MAX_RNG_BYTES = 65536


@dataclass(frozen=True)
class RouterGeometryRecord:
    ordinal: int
    before: int
    after: int
    before_ends: tuple
    region_sizes: tuple
    rng_before: bytes
    rng_after: bytes


_WIRE = (("ordinal", "ordinal"), ("neuronsBefore", "before"), ("neuronsAfter", "after"),
    ("regionEndsBefore", "before_ends"), ("regionSizes", "region_sizes"),
    ("rngBefore", "rng_before"), ("rngAfter", "rng_after"))
FIELDS = {"format", "version", "domainOwner", "targetPaths", "inputOwnerId", "outputOwnerId",
    "recurrenceOwnerId", "baseNeurons", "baseRegionEnds", "neurons", "regionEnds", "records"}


def _integer(value, minimum=0):
    if type(value) is not int or not minimum <= value <= MAX_INTEGER:
        raise ValueError("native router geometry requires bounded exact integers")
    return value


def _ends(value, neurons):
    if type(value) is not tuple or not value:
        raise ValueError("native router geometry needs ordered region endpoints")
    previous = 0
    for end in value:
        _integer(end, 1)
        if not previous < end <= neurons: raise ValueError("native router region endpoints are unordered or out of range")
        previous = end
    if previous != neurons: raise ValueError("native router region endpoints do not cover its actual neurons")
    return value


def validate_record(record):
    if type(record) is not RouterGeometryRecord:
        raise ValueError("native router geometry needs an exact immutable construction record")
    _integer(record.ordinal); _integer(record.before, 1); _integer(record.after, 1)
    _ends(record.before_ends, record.before)
    if (record.after <= record.before or type(record.region_sizes) is not tuple or not record.region_sizes
            or any(type(size) is not int or not 1 <= size <= MAX_INTEGER for size in record.region_sizes)
            or sum(record.region_sizes) != record.after - record.before):
        raise ValueError("native router additions do not cover their exact geometry")
    for state in (record.rng_before, record.rng_after):
        if type(state) is not bytes or not 1 <= len(state) <= MAX_RNG_BYTES:
            raise ValueError("native router geometry lost its bounded private RNG frontier")
    return record


def record_ends(record):
    validate_record(record)
    values, current = list(record.before_ends), record.before
    for count in record.region_sizes: current += count; values.append(current)
    return tuple(values)


def record_reserve(record):
    validate_record(record)
    return 8192 + (len(record.before_ends) + len(record.region_sizes)) * 128 + 4 * (len(record.rng_before) + len(record.rng_after))


def encode_record(record):
    validate_record(record)
    return {wire: (getattr(record, field).hex() if field.startswith("rng_") else
        list(getattr(record, field)) if field in ("before_ends", "region_sizes") else getattr(record, field))
        for wire, field in _WIRE}


def decode_record(value):
    if type(value) is not dict or set(value) != {wire for wire, _field in _WIRE}:
        raise ValueError("native router geometry record has missing or extra fields")
    fields = {}
    for wire, field in _WIRE:
        part = value[wire]
        if field.startswith("rng_"):
            if (type(part) is not str or not 2 <= len(part) <= MAX_RNG_BYTES * 2 or len(part) % 2
                    or any(char not in "0123456789abcdef" for char in part)):
                raise ValueError("native router RNG history is not bounded canonical hexadecimal")
            part = bytes.fromhex(part)
        elif field in ("before_ends", "region_sizes"):
            if type(part) is not list: raise ValueError("native router geometry vectors have another representation")
            part = tuple(part)
        fields[field] = part
    return validate_record(RouterGeometryRecord(**fields))


def validate_router_geometry(value, *, initial_neurons=None):
    if (type(value) is not dict or set(value) != FIELDS or value["format"] != FORMAT
            or type(value["version"]) is not int or value["version"] != VERSION):
        raise ValueError("native router geometry header has another closed schema")
    for key in ("domainOwner", "inputOwnerId", "outputOwnerId", "recurrenceOwnerId"):
        part = value[key]
        if type(part) is not str or not part or len(part.encode("utf-8")) > 4096 or "\0" in part:
            raise ValueError("native router geometry owner is invalid")
    paths = value["targetPaths"]
    if (type(paths) is not list or not paths or len(set(paths)) != len(paths)
            or any(type(path) is not str or len(path) > 4096 or "\0" in path or "/" in path
                or path and any(not component or not component.replace("_", "a").isalnum() for component in path.split("."))
                for path in paths)):
        raise ValueError("native router geometry paths are invalid")
    base, neurons = _integer(value["baseNeurons"], 1), _integer(value["neurons"], 1)
    if initial_neurons is not None and base != _integer(initial_neurons, 1):
        raise ValueError("native router growth must retain its actual original construction geometry")
    if type(value["baseRegionEnds"]) is not list or type(value["regionEnds"]) is not list:
        raise ValueError("native router geometry endpoints have another representation")
    ends = _ends(tuple(value["baseRegionEnds"]), base)
    if type(value["records"]) is not list or not value["records"]:
        raise ValueError("native router geometry header needs its real construction history")
    current = base
    for ordinal, item in enumerate(value["records"]):
        record = decode_record(item)
        if (record.ordinal, record.before, record.before_ends) != (ordinal, current, ends):
            raise ValueError("native router geometry history lost its original order or endpoints")
        current, ends = record.after, record_ends(record)
    if (current, ends) != (neurons, tuple(value["regionEnds"])):
        raise ValueError("native router geometry history does not reach its actual current shape")
    return value


__all__ = ["FORMAT", "VERSION", "RouterGeometryRecord", "validate_record", "record_ends", "record_reserve",
    "encode_record", "decode_record", "validate_router_geometry"]
