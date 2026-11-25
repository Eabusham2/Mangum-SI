"""Closed Basic decoder append DATA; never a construction/Root grant.

The immutable born six-root recipe remains unchanged. Actual learned bytes,
private RNG and later mutations still belong to the SAME domain/MSS head.
Only ordinary TernaryExpert/DecoderBlock append geometry is described here.
"""
from __future__ import annotations

import math
from typing import NamedTuple

from .basic_ternary_layout import BasicOwnerLayout, MAX_SAFE_INTEGER
from .basic_gain_layout import BasicRmsDeclaration, gain_leaf
from .basic_table_layout import validate_table_declaration


FORMAT = "omni-basic-decoder-growth"
VERSION = 1


class BasicBrainGrowthEntry(NamedTuple):
    kind: str
    first: int
    count: int
    context_tokens: int
    nap_memory: tuple = ()


def _integer(value, *, minimum=0):
    if type(value) is not int or not minimum <= value <= MAX_SAFE_INTEGER:
        raise ValueError("Basic growth needs exact safe integer frontiers")
    return value


def empty_basic_brain_growth(plan):
    from .basic_brain_factory import require_basic_brain_plan
    require_basic_brain_plan(plan)
    layers = dict(plan.shape)["layers"]
    return {"format": FORMAT, "version": VERSION, "bornLayers": layers,
        "experts": 0, "layers": layers, "entries": [], "owners": []}


def basic_growth_entry_record(entry):
    if type(entry) is not BasicBrainGrowthEntry:
        raise TypeError("Basic growth entries need their exact immutable DATA type")
    if entry.kind not in ("expert", "depth", "nap-expert"):
        raise ValueError("Basic growth has no replacement/router/top-k operation")
    _integer(entry.first); _integer(entry.count, minimum=1); _integer(entry.context_tokens, minimum=8)
    if entry.kind in ("expert", "nap-expert") and entry.count != 1:
        raise ValueError("An ordinary expert append creates one expert and one packed route")
    _integer(entry.first + entry.count)
    record = {"kind": entry.kind, "first": entry.first, "count": entry.count, "contextTokens": entry.context_tokens}
    if type(entry.nap_memory) is not tuple:
        raise ValueError("Basic Nap growth needs immutable receiving-memory coordinates")
    if entry.kind == "nap-expert":
        if len(entry.nap_memory) != 4:
            raise ValueError("Basic Nap growth lacks its receiving FFN/level/cadence/rank")
        ffn, level, interval, rank = entry.nap_memory
        _integer(ffn); _integer(level); _integer(interval, minimum=1); _integer(rank, minimum=1)
        record["napMemory"] = {"format": "omni-basic-nap-contact-growth", "version": 1,
            "feedForward": ffn, "level": level, "updateInterval": interval, "rank": rank}
    elif entry.nap_memory:
        raise ValueError("ordinary Basic growth cannot claim receiving-memory coordinates")
    return record


def parse_basic_growth_entry(item):
    fields = {"kind", "first", "count", "contextTokens"}
    if type(item) is not dict or set(item) != (fields | {"napMemory"} if item.get("kind") == "nap-expert" else fields):
        raise ValueError("Basic saved append entry is not closed DATA")
    nap = ()
    if item["kind"] == "nap-expert":
        value = item["napMemory"]
        names = ("feedForward", "level", "updateInterval", "rank")
        if (type(value) is not dict or set(value) != {"format", "version", *names}
                or value["format"] != "omni-basic-nap-contact-growth" or type(value["version"]) is not int or value["version"] != 1):
            raise ValueError("Basic Nap contact growth has another closed versioned schema")
        nap = tuple(value[name] for name in names)
    entry = BasicBrainGrowthEntry(item["kind"], item["first"], item["count"], item["contextTokens"], nap)
    basic_growth_entry_record(entry)
    return entry


def basic_nap_growth_layout(entries, *, initial=None):
    result = {} if initial is None else {ffn: [list(level) for level in levels] for ffn, levels in initial.items()}
    for ffn, levels in result.items():
        _integer(ffn)
        previous = 0
        for level in levels:
            if len(level) != 3: raise ValueError("Basic born Nap level has another exact geometry")
            interval, rank, count = level
            _integer(interval, minimum=1); _integer(rank, minimum=1); _integer(count, minimum=1)
            if previous and (interval <= previous or interval % previous):
                raise ValueError("Basic born Nap cadence is not ordered and divisible")
            previous = interval
    for entry in entries:
        basic_growth_entry_record(entry)
        if entry.kind != "nap-expert": continue
        ffn, level, interval, rank = entry.nap_memory
        levels = result.setdefault(ffn, [])
        if level > len(levels): raise ValueError("Basic Nap growth skipped a receiving memory")
        if level == len(levels):
            if entry.first != 0 or levels and (interval <= levels[-1][0] or interval % levels[-1][0]):
                raise ValueError("Basic Nap intervals must form an ordered divisible memory hierarchy")
            levels.append([interval, rank, 0])
        if levels[level] != [interval, rank, entry.first]:
            raise ValueError("Basic Nap growth changed an existing rank/cadence or skipped an expert")
        levels[level][2] += 1
    return {ffn: tuple(tuple(level) for level in levels) for ffn, levels in result.items()}


def basic_nap_entry_roots(entry, prefix="decoder"):
    basic_growth_entry_record(entry)
    if entry.kind != "nap-expert": raise ValueError("Basic Nap roots require their actual receiving-memory entry")
    ffn, level, _interval, _rank = entry.nap_memory
    chain = prefix + ".blocks." + str(ffn) + ".feed_forward.nap_levels"
    if entry.first == 0:
        return (chain if level == 0 else chain + "." + str(level),)
    base = chain + "." + str(level)
    return (base + ".experts." + str(entry.first), base + ".routes." + str(entry.first))


def basic_growth_record(plan, entries):
    record = empty_basic_brain_growth(plan)
    if type(entries) is not tuple:
        raise TypeError("Basic growth history needs its immutable ordered append chain")
    for entry in entries:
        item = basic_growth_entry_record(entry)
        if entry.kind == "nap-expert":
            record["version"] = 2
            if entry.nap_memory[0] >= record["layers"]:
                raise ValueError("Basic Nap append refers to an unconstructed FFN")
        else:
            field = "experts" if entry.kind == "expert" else "layers"
            if entry.first != record[field]:
                raise ValueError("Basic append history skipped/replaced an existing expert/depth frontier")
            record[field] = _integer(entry.first + entry.count)
        record["entries"].append(item)
        record["owners"].extend(recipe.declaration.qualified_name for recipe in basic_growth_entry_recipe(plan, entry)[1])
    basic_nap_growth_layout(entries)
    return record


def parse_basic_growth_entries(record, born_plan):
    empty = empty_basic_brain_growth(born_plan)
    if record is None: return ()  # Older missing DATA can represent ONLY no append.
    if (type(record) is not dict or set(record) != set(empty) or record["format"] != FORMAT
            or type(record["version"]) is not int or record["version"] not in (VERSION, 2)
            or type(record["bornLayers"]) is not int or record["bornLayers"] != empty["bornLayers"]
            or type(record["entries"]) is not list or type(record["owners"]) is not list):
        raise ValueError("Basic saved growth differs from its exact immutable birth/append schema")
    experts = _integer(record["experts"]); layers = _integer(record["layers"], minimum=empty["bornLayers"])
    naps = sum(type(item) is dict and item.get("kind") == "nap-expert" for item in record["entries"])
    count = _integer(4 * experts + 6 * (layers - empty["bornLayers"]) + 3 * naps)
    if len(record["owners"]) != count or any(type(name) is not str for name in record["owners"]):
        raise ValueError("Basic saved growth omits its actual proportional owner-name closure")
    # Refuse an enormous claimed frontier before any shape-driven recipe
    # loop unless the actual supplied bounded record already closes it.
    if len(record["entries"]) > experts + layers - empty["bornLayers"] + naps:
        raise ValueError("Basic growth has more records than actual appended capacity")
    entries = []
    for item in record["entries"]:
        entries.append(parse_basic_growth_entry(item))
    entries = tuple(entries)
    if basic_growth_record(born_plan, entries) != record:
        raise ValueError("Basic saved growth does not exactly close its ordered current frontiers")
    return entries


def basic_growth_entry_recipe(plan, entry):
    """Exact real-constructor request/owner/nonweight order for one append."""
    from .basic_native_factory import BasicMatrixDeclaration
    from .basic_brain_factory import (require_basic_brain_plan, BasicBrainRequest, BasicBrainOwnerRecipe,
        BasicBrainBufferSpec, _scale)
    require_basic_brain_plan(plan); basic_growth_entry_record(entry)
    shape = dict(plan.shape); d, ff, heads = shape["dModel"], shape["feedForward"], shape["nHeads"]
    requests, recipes, buffers = [], [], []
    def linear(path, incoming, outgoing, *, level=None, scale=None):
        declaration = BasicMatrixDeclaration(path, BasicOwnerLayout(outgoing, incoming, False),
            _scale(math.sqrt(3. / (incoming + outgoing)) if scale is None else scale))
        requests.append(BasicBrainRequest(path, "linear", declaration, level))
        recipes.append(BasicBrainOwnerRecipe(declaration, level, None))
    def norm(path):
        declaration = BasicRmsDeclaration(path, d)
        name, layout, raw = validate_table_declaration(gain_leaf(declaration))
        import struct
        owner = BasicMatrixDeclaration(name, layout, struct.unpack("<e", raw)[0])
        requests.append(BasicBrainRequest(path, "rms", declaration, 0))
        recipes.append(BasicBrainOwnerRecipe(owner, 0, None))
    if entry.kind == "nap-expert":
        ffn, level, _interval, rank = entry.nap_memory
        if rank > d: raise ValueError("Basic Nap factor rank exceeds its native feature width")
        base = "decoder.blocks.%d.feed_forward.nap_levels.%d" % (ffn, level)
        path = base + ".experts." + str(entry.first)
        linear(path + ".a", d, rank)
        linear(path + ".b", rank, d, level=0)
        linear(base + ".routes." + str(entry.first), d, 1, level=0)
    elif entry.kind == "expert":
        path, hidden = "decoder.experts." + str(entry.first), max(16, ff // 2)
        norm(path + ".norm")
        linear(path + ".network.up", d, 2 * hidden)
        linear(path + ".network.down", hidden, d, level=0)
        linear("decoder.expert_prototypes." + str(entry.first), d, 1, scale=math.sqrt(3. / (2. * d)))
    else:
        for index in range(entry.first, entry.first + entry.count):
            path = "decoder.blocks." + str(index)
            norm(path + ".attention_norm")
            linear(path + ".attention.qkv", d, 3 * d)
            linear(path + ".attention.output", d, d, level=0)
            for name, extent in (("inverse_frequency", (d // heads // 2,)),
                    ("cos", (0, d // heads // 2)), ("sin", (0, d // heads // 2))):
                buffers.append(BasicBrainBufferSpec(path + ".attention.rotary." + name, "F32", extent, False))
            norm(path + ".feed_forward_norm")
            linear(path + ".feed_forward.up", d, 2 * ff)
            linear(path + ".feed_forward.down", ff, d, level=0)
    return tuple(requests), tuple(recipes), tuple(buffers)


def parse_basic_brain_growth(record, born_plan):
    """Additional declarations only; no owner, RNG or neural module is made."""
    entries = parse_basic_growth_entries(record, born_plan)
    return tuple(recipe.declaration for entry in entries for recipe in basic_growth_entry_recipe(born_plan, entry)[1])


__all__ = ["FORMAT", "VERSION", "BasicBrainGrowthEntry", "empty_basic_brain_growth", "basic_growth_entry_record",
    "basic_growth_record", "parse_basic_growth_entries", "basic_growth_entry_recipe", "parse_basic_brain_growth",
    "parse_basic_growth_entry", "basic_nap_growth_layout", "basic_nap_entry_roots"]
