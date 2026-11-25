"""Explicit versioned same-brain Nap topology for preserved Basic contacts.

This is inert DATA validation. It grants no constructor/learning authority.
Never infer cadence from tensor names: every receiving level is declared and
checked against the original plain-ternary A/B/route owner inventory.
"""
from __future__ import annotations

import re

from .basic_ternary_layout import MAX_SAFE_INTEGER


FORMAT = "omni-basic-nap-memory-layout"
VERSION = 1
_FFN = re.compile(r"decoder(?:\.regions\.(?:0|[1-9][0-9]*)\.decoder)*\.blocks\.(?:0|[1-9][0-9]*)\.feed_forward\Z")


def _integer(value, *, minimum=1):
    if type(value) is not int or not minimum <= value <= MAX_SAFE_INTEGER:
        raise ValueError("Basic Nap layout needs bounded exact positive integer geometry")
    return value


def validate_basic_nap_layout(value, owners, *, connected=False):
    from .basic_connected_layout import parse_owner
    parsed = tuple(parse_owner(owner) for owner in owners)
    by_name = {owner.name: owner for owner in parsed}
    if len(by_name) != len(parsed): raise ValueError("Basic Nap layout cannot bind aliased owner names")
    actual = {name for name in by_name if ".nap_levels." in name}
    if value is None:
        if actual: raise ValueError("Basic receiving-memory owners lack their explicit cadence/rank layout")
        return None
    if (type(value) is not dict or set(value) != {"format", "version", "feedForwards"}
            or value["format"] != FORMAT or type(value["version"]) is not int or value["version"] != VERSION
            or type(value["feedForwards"]) is not list or not value["feedForwards"]):
        raise ValueError("Basic Nap layout has another closed versioned schema")
    result, expected, previous = [], set(), ""
    for row in value["feedForwards"]:
        if type(row) is not dict or set(row) != {"modulePath", "width", "levels"}:
            raise ValueError("Basic Nap FFN declaration has another closed schema")
        path = row["modulePath"]
        if (type(path) is not str or not _FFN.fullmatch(path) or path <= previous
                or connected and not path.startswith("decoder.regions.")):
            raise ValueError("Basic Nap FFN paths must be sorted distinct actual decoder locations")
        width = _integer(row["width"])
        up, down = by_name.get(path + ".up"), by_name.get(path + ".down")
        if (up is None or down is None or up.layout.columns != width or down.layout.rows != width
                or up.layout.bias or down.layout.bias):
            raise ValueError("Basic Nap receiving memory has no matching original FFN contacts")
        if type(row["levels"]) is not list or not row["levels"]:
            raise ValueError("Basic Nap FFN must declare all receiving levels")
        levels, last_interval = [], 0
        for level_index, level in enumerate(row["levels"]):
            if type(level) is not dict or set(level) != {"updateInterval", "rank", "experts"}:
                raise ValueError("Basic Nap receiving level has another closed schema")
            interval, rank, count = (_integer(level[field]) for field in ("updateInterval", "rank", "experts"))
            if (rank > width or last_interval and (interval <= last_interval or interval % last_interval)
                    or count > len(actual) // 3):
                raise ValueError("Basic Nap level exceeds its real capacity or ordered divisible cadence")
            base = path + ".nap_levels." + str(level_index)
            for expert in range(count):
                prefix = base + ".experts." + str(expert)
                for name, rows, columns in ((prefix + ".a", rank, width), (prefix + ".b", width, rank),
                        (base + ".routes." + str(expert), 1, width)):
                    owner = by_name.get(name)
                    if owner is None or (owner.layout.rows, owner.layout.columns, owner.layout.bias) != (rows, columns, False):
                        raise ValueError("Basic Nap A/B/route does not match its original plain-ternary owner geometry")
                    expected.add(name)
            levels.append(dict(level)); last_interval = interval
        result.append({"modulePath": path, "width": width, "levels": levels}); previous = path
    if actual != expected:
        raise ValueError("Basic Nap layout omits or invents receiving-memory contact owners")
    return {"format": FORMAT, "version": VERSION, "feedForwards": result}


def nap_layout_by_leaf(value):
    """Validated descriptor DATA grouped by actual decoder and FFN index."""
    result = {}
    for row in (() if value is None else value["feedForwards"]):
        leaf, suffix = row["modulePath"].rsplit(".blocks.", 1)
        index = int(suffix.partition(".")[0])
        result.setdefault(leaf, {})[index] = tuple((level["updateInterval"], level["rank"], level["experts"])
            for level in row["levels"])
    return result


def current_basic_nap_layout(metadata, record, owners):
    """Combine explicit birth topology and authenticated subsequent append DATA."""
    from .basic_brain_growth_layout import parse_basic_growth_entry, basic_nap_growth_layout
    descriptor = metadata["config"]["native_architecture"]
    born = descriptor.get("napMemory")
    # Born metadata may cover fewer owners than the current post-growth head;
    # full current closure is validated after applying the recorded appends.
    if born is not None: validate_basic_nap_layout(born, descriptor["owners"], connected=True)
    leaves = nap_layout_by_leaf(born)
    widths = {row["modulePath"].rsplit(".blocks.", 1)[0]: row["width"] for row in (() if born is None else born["feedForwards"])}
    growth = record.get("growth")
    if descriptor["formatVersion"] == 6:
        entries = tuple(parse_basic_growth_entry(row) for row in (() if growth is None else growth["entries"]))
        leaves["decoder"] = basic_nap_growth_layout(entries)
        widths["decoder"] = metadata["config"]["d_model"]
    else:
        for leaf in (() if growth is None else growth["leaves"]):
            path = leaf["modulePath"]
            entries = tuple(parse_basic_growth_entry(row) for row in leaf["entries"])
            leaves[path] = basic_nap_growth_layout(entries, initial=leaves.get(path, {}))
            if path not in widths and leaves[path]:
                name = path + ".blocks." + str(next(iter(leaves[path]))) + ".feed_forward.down"
                matches = [owner for owner in owners if owner["name"] == name]
                if len(matches) != 1: raise ValueError("Basic Nap current leaf has no exact native width witness")
                widths[path] = matches[0]["rows"]
    rows = [{"modulePath": path + ".blocks." + str(index) + ".feed_forward", "width": widths[path],
        "levels": [{"updateInterval": interval, "rank": rank, "experts": count} for interval, rank, count in levels]}
        for path, ffns in leaves.items() for index, levels in ffns.items()]
    value = None if not rows else {"format": FORMAT, "version": VERSION, "feedForwards": sorted(rows, key=lambda row: row["modulePath"])}
    return validate_basic_nap_layout(value, owners, connected=descriptor["formatVersion"] == 7)


def prefix_basic_nap_layouts(layouts):
    """Namespace only: preserve every actual parent's declared memory level."""
    rows = []
    for index, value in enumerate(layouts):
        for row in (() if value is None else value["feedForwards"]):
            rows.append({**row, "modulePath": "decoder.regions." + str(index) + "." + row["modulePath"],
                "levels": [dict(level) for level in row["levels"]]})
    return None if not rows else {"format": FORMAT, "version": VERSION,
        "feedForwards": sorted(rows, key=lambda row: row["modulePath"])}


__all__ = ["FORMAT", "VERSION", "validate_basic_nap_layout", "nap_layout_by_leaf",
    "current_basic_nap_layout", "prefix_basic_nap_layouts"]
