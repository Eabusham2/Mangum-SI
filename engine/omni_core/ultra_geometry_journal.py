"""Closed chronological native26 construction geometry, never learned state.

Expert, depth, router and width records keep their real commit order.  Width
does not reseal a birth descriptor, infer an order from final counts, or grant
authority to discard a coordinate.  The actual constructor/publication owner
provides custody; this module only validates immutable data.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
import hashlib
import json

from . import ultra_native_growth_journal as growth
from . import ultra_router_geometry_journal as router


FORMAT = "omni-ultra-native-geometry-timeline"
VERSION = 1
GEOMETRY_FIELDS = ("d_model", "d_ff", "n_heads", "idea_dim")
_MAX = (1 << 53) - 1
_WIDTH_FIELDS = {"ordinal", "scope", "targetPath", "before", "after", "parentWidthsBefore",
    "parentWidthsAfter", "coordinateSegments", "planSha256", "rngBefore", "rngAfter"}
FIELDS = {"format", "version", "domainOwner", "scope", "targetPath", "birthGeometry", "currentGeometry",
    "baseExperts", "baseDepth", "baseRouterNeurons", "baseRegionEnds", "birthParentWidths",
    "currentParentWidths", "events", "sha256"}


def _integer(value, minimum=0):
    if type(value) is not int or not minimum <= value <= _MAX:
        raise ValueError("native geometry journal needs bounded exact integers")
    return value


def _text(value, *, empty=False):
    if type(value) is not str or (not empty and not value) or len(value.encode("utf-8")) > 4096 or "\0" in value:
        raise ValueError("native geometry journal identity is invalid")
    return value


def _sha(value):
    if type(value) is not str or len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
        raise ValueError("native geometry journal digest is invalid")
    return value


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def digest(value): return hashlib.sha256(canonical(value)).hexdigest()


def geometry(value, *, scope="single"):
    if type(value) is dict and set(value) == set(GEOMETRY_FIELDS):
        value = tuple(value[key] for key in GEOMETRY_FIELDS)
    if type(value) is not tuple or len(value) != 4:
        raise ValueError("native geometry needs its exact four dimensions")
    for part in value: _integer(part, 1)
    if value[3] != value[0]: raise ValueError("native geometry must retain its shared idea width")
    if scope == "single" and (value[0] % value[2] or (value[0] // value[2]) % 2):
        raise ValueError("native leaf geometry needs divisible even attention heads")
    if scope not in ("single", "bridge"): raise ValueError("native geometry journal scope is invalid")
    return value


def geometry_dict(value): return dict(zip(GEOMETRY_FIELDS, value))


def axis_segments(before, after, value):
    """A complete injective old-coordinate embedding; never a shrink policy."""
    _integer(before, 1); _integer(after, 1)
    if after < before or type(value) not in (tuple, list) or not value:
        raise ValueError("native geometry requires complete growth-only coordinate coverage")
    result = []
    for part in value:
        if type(part) not in (tuple, list) or len(part) != 3:
            raise ValueError("native coordinate segment has another closed schema")
        old, new, count = part
        _integer(old); _integer(new); _integer(count, 1)
        if old + count > before or new + count > after:
            raise ValueError("native coordinate segment exceeds its actual axis")
        result.append((old, new, count))
    current = 0
    for old, _new, count in sorted(result):
        if old != current: raise ValueError("native coordinate map omits or duplicates an original coordinate")
        current += count
    if current != before: raise ValueError("native coordinate map does not cover every original coordinate")
    end = 0
    for _old, new, count in sorted(result, key=lambda item: item[1]):
        if new < end: raise ValueError("native coordinate destinations overlap")
        end = new + count
    return tuple(result)


def _parents(value):
    if type(value) is not tuple: raise ValueError("native parent widths must be immutable and ordered")
    for width in value: _integer(width, 1)
    return value


def canonical_axis_embedding(before, after, value):
    """Semantic normal form; segment boundaries alone are not provenance."""
    result = []
    for old, new, count in sorted(axis_segments(before, after, value)):
        if result and result[-1][0] + result[-1][2] == old and result[-1][1] + result[-1][2] == new:
            a, b, length = result[-1]; result[-1] = (a, b, length + count)
        else: result.append((old, new, count))
    return tuple(result)


def parent_axis_embeddings(before, after, embeddings=()):
    before, after = _parents(before), _parents(after)
    if (not before or len(before) != len(after) or any(old > new for old, new in zip(before, after))
            or type(embeddings) is not tuple or embeddings and len(embeddings) != len(before)):
        raise ValueError("native parent embeddings lost their exact ordered growing axes")
    maps = tuple(((0, 0, old),) for old in before) if not embeddings else tuple(
        canonical_axis_embedding(old, new, mapping) for old, new, mapping in zip(before, after, embeddings))
    if any(old == new and mapping != ((0, 0, old),) for old, new, mapping in zip(before, after, maps)):
        raise ValueError("unchanged native parent widths must retain coordinate identity")
    segments, old_offset, new_offset = [], 0, 0
    for old, new, mapping in zip(before, after, maps):
        segments.extend((old_offset + a, new_offset + b, size) for a, b, size in mapping)
        old_offset += old; new_offset += new
    return maps, tuple(segments)


@dataclass(frozen=True)
class WidthRecord:
    ordinal: int
    scope: str
    target: str
    before: tuple
    after: tuple
    parent_before: tuple
    parent_after: tuple
    segments: tuple
    plan_sha256: str
    rng_before: bytes
    rng_after: bytes
    parent_segments: tuple = ()


@dataclass(frozen=True)
class GeometryEvent:
    kind: str
    receiving_width: int
    record: object


def validate_width(record):
    if type(record) is not WidthRecord: raise ValueError("native width needs its exact immutable construction record")
    _integer(record.ordinal); _text(record.target, empty=True); _sha(record.plan_sha256)
    before, after = geometry(record.before, scope=record.scope), geometry(record.after, scope=record.scope)
    if any(after[index] < before[index] for index in (0, 1, 3)):
        raise ValueError("native width cannot lose learned model/feed-forward coordinates")
    if type(record.segments) is not tuple or any(type(part) is not tuple for part in record.segments):
        raise ValueError("native width coordinate segments must be immutable")
    segments = axis_segments(before[0], after[0], record.segments)
    parent_before, parent_after = _parents(record.parent_before), _parents(record.parent_after)
    if (type(record.parent_segments) is not tuple or any(type(mapping) is not tuple
            or any(type(part) is not tuple for part in mapping) for mapping in record.parent_segments)):
        raise ValueError("native parent coordinate embeddings must remain immutable")
    if record.scope == "single":
        if parent_before or parent_after or record.parent_segments or segments != ((0, 0, before[0]),):
            raise ValueError("native leaf width needs its exact retained prefix, not a parent permutation")
    else:
        if (not parent_before or len(parent_before) != len(parent_after) or
                sum(parent_before) != before[0] or sum(parent_after) != after[0] or
                any(old > new for old, new in zip(parent_before, parent_after))):
            raise ValueError("native bridge axes do not preserve all real parent coordinates")
        _maps, expected = parent_axis_embeddings(parent_before, parent_after, record.parent_segments)
        if segments != expected: raise ValueError("native bridge map differs from its actual ordered parent embeddings")
    if before == after and all(old == new for old, new, _count in segments):
        raise ValueError("native width construction record cannot describe a no-op")
    for value in (record.rng_before, record.rng_after):
        if type(value) is not bytes or not 1 <= len(value) <= growth.MAX_RNG_BYTES:
            raise ValueError("native width lost its bounded private RNG frontier")
    return record


def width_embedding(records, current_width, before, after):
    """The exact historical embedding between two proven native frontiers."""
    if type(records) is not tuple: raise ValueError("native parent width proof must remain immutable")
    _integer(current_width, 1); _integer(before, 1); _integer(after, 1)
    if not before <= after <= current_width:
        raise ValueError("native parent coordinates exceed their actual retained frontier")
    for record in records: validate_width(record)
    if (any(left.after[0] != right.before[0] for left, right in zip(records, records[1:]))
            or records and records[-1].after[0] != current_width):
        raise ValueError("native parent width chronology has another current geometry")
    known = {current_width, *(record.before[0] for record in records), *(record.after[0] for record in records)}
    if before not in known or after not in known:
        raise ValueError("native parent width has no authenticated original coordinate frontier")
    if before == after: return ((0, 0, before),)
    active, width, mapping = False, before, ((0, 0, before),)
    for record in records:
        if not active:
            if record.before[0] != before: continue
            active = True
        if record.before[0] != width or record.after[0] > after:
            raise ValueError("native parent coordinate proof skips its requested original frontier")
        result = []
        for old, middle, count in mapping:
            for source, target, length in record.segments:
                start, end = max(middle, source), min(middle + count, source + length)
                if start < end: result.append((old + start - middle, target + start - source, end - start))
        width = record.after[0]
        mapping = canonical_axis_embedding(before, width, tuple(result))
        if width == after: return mapping
    raise ValueError("native parent has no complete coordinate history between selected frontiers")


def encode_width(record):
    validate_width(record)
    result = {"ordinal": record.ordinal, "scope": record.scope, "targetPath": record.target,
        "before": geometry_dict(record.before), "after": geometry_dict(record.after),
        "parentWidthsBefore": list(record.parent_before), "parentWidthsAfter": list(record.parent_after),
        "coordinateSegments": [list(part) for part in record.segments], "planSha256": record.plan_sha256,
        "rngBefore": record.rng_before.hex(), "rngAfter": record.rng_after.hex()}
    # Preserve the exact old leaf/flat representation. Only an actual nested
    # internal insertion needs this additional closed parent-coordinate proof.
    if record.parent_segments:
        result["parentCoordinateSegments"] = [[list(part) for part in mapping] for mapping in record.parent_segments]
    return result


def _rng_hex(value):
    if (type(value) is not str or not 2 <= len(value) <= growth.MAX_RNG_BYTES * 2 or len(value) % 2
            or any(char not in "0123456789abcdef" for char in value)):
        raise ValueError("native width RNG is not bounded canonical hexadecimal")
    return bytes.fromhex(value)


def decode_width(value):
    if type(value) is not dict or set(value) not in (_WIDTH_FIELDS, _WIDTH_FIELDS | {"parentCoordinateSegments"}):
        raise ValueError("native width construction record has missing or extra fields")
    if any(type(value[key]) is not list for key in ("parentWidthsBefore", "parentWidthsAfter", "coordinateSegments")):
        raise ValueError("native width coordinate vectors have another representation")
    parent_segments = value.get("parentCoordinateSegments")
    if "parentCoordinateSegments" in value and (type(parent_segments) is not list or not parent_segments
            or any(type(mapping) is not list or not mapping or any(type(part) is not list for part in mapping) for mapping in parent_segments)):
        raise ValueError("native parent-coordinate embeddings have another exact representation")
    return validate_width(WidthRecord(value["ordinal"], value["scope"], value["targetPath"],
        geometry(value["before"], scope=value["scope"]), geometry(value["after"], scope=value["scope"]),
        tuple(value["parentWidthsBefore"]), tuple(value["parentWidthsAfter"]),
        tuple(tuple(part) for part in value["coordinateSegments"]), value["planSha256"],
        _rng_hex(value["rngBefore"]), _rng_hex(value["rngAfter"]),
        () if parent_segments is None else tuple(tuple(tuple(part) for part in mapping) for mapping in parent_segments)))


def validate_event(event):
    if type(event) is not GeometryEvent: raise ValueError("native chronology requires exact immutable events")
    _integer(event.receiving_width, 1)
    if event.kind in ("expert", "depth", "nap-expert"):
        record = growth.validate_record(event.record)
        if record.kind != event.kind or record.geometry[0] != event.receiving_width:
            raise ValueError("native growth event has another actual receiving geometry")
    elif event.kind == "router": router.validate_record(event.record)
    elif event.kind == "width":
        if validate_width(event.record).before[0] != event.receiving_width:
            raise ValueError("native width event has another receiving axis")
    else: raise ValueError("unsupported native geometry construction event")
    return event


def event_reserve(event):
    validate_event(event)
    if event.kind in ("expert", "depth", "nap-expert"): return growth.record_reserve(event.record) + 512
    if event.kind == "router": return router.record_reserve(event.record) + 512
    item = event.record
    return 16384 + 4 * (len(item.rng_before) + len(item.rng_after)) + 512 * (
        len(item.segments) + len(item.parent_before) + sum(len(mapping) for mapping in item.parent_segments))


def history_reserve(events):
    if type(events) is not tuple: raise ValueError("native geometry history must remain immutable")
    return 1024 + sum(event_reserve(event) for event in events)


def encode_event(event, ordinal):
    validate_event(event); _integer(ordinal)
    encode = growth.encode_record if event.kind in ("expert", "depth", "nap-expert") else router.encode_record if event.kind == "router" else encode_width
    return {"ordinal": ordinal, "kind": event.kind, "receivingWidth": event.receiving_width, "record": encode(event.record)}


def decode_event(value, ordinal):
    if (type(value) is not dict or set(value) != {"ordinal", "kind", "receivingWidth", "record"}
            or type(value["ordinal"]) is not int or value["ordinal"] != ordinal):
        raise ValueError("native chronology lost an exact construction ordinal")
    kind = value["kind"]
    decode = growth.decode_record if kind in ("expert", "depth", "nap-expert") else router.decode_record if kind == "router" else decode_width if kind == "width" else None
    if decode is None: raise ValueError("unsupported native geometry construction event")
    return validate_event(GeometryEvent(kind, value["receivingWidth"], decode(value["record"])))


def history_signature(events):
    """Independent primitive values, not aliases of frozen record __dict__s."""
    if type(events) is not tuple: raise ValueError("native geometry chronology must be immutable")
    result = []
    for event in events:
        validate_event(event)
        result.append((event.kind, event.receiving_width,
            tuple(getattr(event.record, field.name) for field in fields(type(event.record)))))
    return tuple(result)


def append_event(domain, kind, record, receiving_width):
    history = domain._geometry_history
    history_reserve(history)
    event = validate_event(GeometryEvent(kind, receiving_width, record))
    # Old experimental histories without chronology cannot be reordered by
    # guessing.  Every actual commit after this mechanism records itself.
    if tuple(item.record for item in history if item.kind in ("expert", "depth", "nap-expert")) != domain._growth_history:
        raise ValueError("native construction order is incomplete for existing expert/depth growth")
    if tuple(item.record for item in history if item.kind == "router") != domain._router_geometry_history:
        raise ValueError("native construction order is incomplete for existing router growth")
    return history + (event,)


def validate_timeline(value):
    if (type(value) is not dict or set(value) != FIELDS or value["format"] != FORMAT
            or type(value["version"]) is not int or value["version"] != VERSION):
        raise ValueError("native geometry timeline has another closed schema")
    _text(value["domainOwner"]); _text(value["targetPath"], empty=True); _sha(value["sha256"])
    scope = value["scope"]
    current = geometry(value["birthGeometry"], scope=scope)
    final = geometry(value["currentGeometry"], scope=scope)
    experts, depth = _integer(value["baseExperts"]), _integer(value["baseDepth"])
    neurons = _integer(value["baseRouterNeurons"], 1)
    if type(value["baseRegionEnds"]) is not list: raise ValueError("native timeline router endpoints have another representation")
    ends = router._ends(tuple(value["baseRegionEnds"]), neurons)
    if type(value["birthParentWidths"]) is not list or type(value["currentParentWidths"]) is not list:
        raise ValueError("native timeline parent axes have another representation")
    parents = _parents(tuple(value["birthParentWidths"]))
    if scope == "single" and parents or scope == "bridge" and (not parents or sum(parents) != current[0]):
        raise ValueError("native timeline birth parent axes disagree with its actual scope")
    counts = {"growth": 0, "router": 0, "width": 0}
    namespaces = set()
    if type(value["events"]) is not list or not value["events"]: raise ValueError("native geometry needs its real chronology")
    for ordinal, raw in enumerate(value["events"]):
        event, record = decode_event(raw, ordinal), None
        record = event.record
        if event.receiving_width != current[0]: raise ValueError("native event order crosses a different receiving width")
        if event.kind in ("expert", "depth", "nap-expert"):
            if (scope != "single" or record.ordinal != counts["growth"] or record.target != value["targetPath"]
                    or record.geometry[:3] != current[:3] or (record.experts_before, record.depth_before) != (experts, depth)
                    or record.namespace in namespaces):
                raise ValueError("native timeline growth geometry, order or namespace is inconsistent")
            namespaces.add(record.namespace); counts["growth"] += 1
            if event.kind == "expert": experts += 1
            elif event.kind == "depth": depth += record.count
        elif event.kind == "router":
            if (record.ordinal, record.before, record.before_ends) != (counts["router"], neurons, ends):
                raise ValueError("native timeline router order/frontier is inconsistent")
            counts["router"] += 1; neurons, ends = record.after, router.record_ends(record)
        else:
            if (record.ordinal, record.scope, record.target, record.before, record.parent_before) != (
                    counts["width"], scope, value["targetPath"], current, parents):
                raise ValueError("native timeline width order/parent geometry is inconsistent")
            counts["width"] += 1; current, parents = record.after, record.parent_after
    if not counts["width"] or current != final or parents != tuple(value["currentParentWidths"]):
        raise ValueError("native timeline does not reach its exact saved width geometry")
    growth.nap_history_layout(tuple(decode_event(raw, ordinal).record for ordinal, raw in enumerate(value["events"])
        if raw["kind"] in ("expert", "depth", "nap-expert")))
    if digest({key: part for key, part in value.items() if key != "sha256"}) != value["sha256"]:
        raise ValueError("native geometry timeline digest disagrees with its exact records")
    return value


__all__ = ["FORMAT", "VERSION", "FIELDS", "GEOMETRY_FIELDS", "WidthRecord", "GeometryEvent", "geometry",
    "geometry_dict", "axis_segments", "canonical_axis_embedding", "parent_axis_embeddings", "width_embedding", "validate_width", "encode_width", "decode_width", "validate_event",
    "event_reserve", "history_reserve", "encode_event", "decode_event", "history_signature", "append_event",
    "validate_timeline", "canonical", "digest"]
