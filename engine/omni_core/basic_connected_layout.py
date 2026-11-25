"""Merged-Basic descriptor7 DATA; solo descriptor6 remains byte-compatible.

The current parent records and the actual new bridge inventory are explicit.
Validation grants no constructor, source, RNG or public execution authority.
Only the real connected source may turn these declarations into one domain.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import struct
from typing import NamedTuple

from .basic_ternary_layout import BasicOwnerLayout, MAX_SAFE_INTEGER


VERSION = 7
RUNTIME_PROFILE = "native-basic-connected-radix3-g128-f16-v1"
FORMAT = "omni-main-selected-native-architecture"
PLAN_FORMAT = "omni-basic-connected-constructor-plan"
_HASH = re.compile(r"[a-f0-9]{64}")
_NAME = re.compile(r"[A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)*")
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")


class BasicConnectedOwner(NamedTuple):
    name: str
    layout: BasicOwnerLayout
    scale_bits: int
    stream: str
    source_name: str | None
    initial_level: int | None


def _int(value, name, minimum=0):
    if type(value) is not int or not minimum <= value <= MAX_SAFE_INTEGER:
        raise ValueError("Basic connected " + name + " must be an exact bounded integer")
    return value


def _fields(value, fields, name):
    if type(value) is not dict or set(value) != set(fields):
        raise ValueError("Basic connected " + name + " has another closed DATA schema")
    return value


def _hash(value, name):
    if type(value) is not str or not _HASH.fullmatch(value): raise ValueError("Invalid Basic connected " + name)
    return value


def _scale_bits(value):
    _int(value, "FP16 scale bits")
    if value > 65535 or not math.isfinite(struct.unpack("<e", struct.pack("<H", value))[0]) or struct.unpack("<e", struct.pack("<H", value))[0] <= 0:
        raise ValueError("Basic connected owners need finite positive original FP16 scale DATA")
    return value


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def mapped_stream_id(region_id, source_stream):
    """Bounded namespace only, NEVER a seed or replacement RNG state."""
    if any(type(value) is not str or not _ID.fullmatch(value) for value in (region_id, source_stream)):
        raise ValueError("Basic connected RNG namespace has another source identity")
    return "s" + hashlib.sha256((region_id + "\0" + source_stream).encode()).hexdigest()[:32]


def owner_record(owner):
    if type(owner) is not BasicConnectedOwner: raise TypeError("Basic connected owner DATA has another exact declaration type")
    return {"name": owner.name, "rows": owner.layout.rows, "columns": owner.layout.columns, "bias": owner.layout.bias,
        "scaleBits": owner.scale_bits, "rngStream": owner.stream, "sourceName": owner.source_name, "initialLevel": owner.initial_level}


def parse_owner(value):
    _fields(value, ("name", "rows", "columns", "bias", "scaleBits", "rngStream", "sourceName", "initialLevel"), "owner")
    if (type(value["name"]) is not str or not _NAME.fullmatch(value["name"]) or type(value["bias"]) is not bool
            or type(value["rngStream"]) is not str or not _ID.fullmatch(value["rngStream"])
            or value["sourceName"] is not None and (type(value["sourceName"]) is not str or not _NAME.fullmatch(value["sourceName"]))
            or value["initialLevel"] is not None and (type(value["initialLevel"]) is not int or value["initialLevel"] not in (-1, 0, 1))):
        raise ValueError("Basic connected owner has another qualified role/source/initializer")
    return BasicConnectedOwner(value["name"], BasicOwnerLayout(_int(value["rows"], "rows", 1), _int(value["columns"], "columns", 1), value["bias"]),
        _scale_bits(value["scaleBits"]), value["rngStream"], value["sourceName"], value["initialLevel"])


def prefixed_owners(region_index, region_id, source_owners):
    """Namespace DATA only. Source raw code/scale bytes are never repacked."""
    _int(region_index, "region index")
    if type(region_id) is not str or not _ID.fullmatch(region_id) or type(source_owners) is not tuple:
        raise ValueError("Basic connected region namespace needs its finite actual owner tuple")
    prefix = "decoder.regions." + str(region_index) + "."
    result, seen = [], set()
    for value in source_owners:
        owner = parse_owner(value)
        if owner.name in seen: raise ValueError("Basic connected source owner is duplicated")
        seen.add(owner.name)
        result.append(BasicConnectedOwner(prefix + owner.name, owner.layout, owner.scale_bits, mapped_stream_id(region_id,owner.stream), owner.name, None))
    return tuple(result)


def exchange_owners(widths):
    """Exact THREE existing RegionExchange sets in real constructor order."""
    if type(widths) is not tuple or not widths: raise ValueError("Basic connected exchange needs actual preserved widths")
    for value in widths: _int(value, "regional width", 1)
    result = []
    for role in ("action_argument_head.transition.exchange","workspace_exchange", "cortical_exchange"):
        for target, rows in enumerate(widths):
            for source, columns in enumerate(widths):
                if source == target: continue
                bits = struct.unpack("<H", struct.pack("<e", math.sqrt(3. / (rows + columns))))[0]
                _scale_bits(bits)
                result.append(BasicConnectedOwner("decoder." + role + ".bridges.r" + str(source) + "_to_r" + str(target),
                    BasicOwnerLayout(rows, columns, False), bits, "root", None, 0))
    return tuple(result)


def recall_owner(region_index, width, dimensions):
    _int(region_index, "region index"); _int(width, "regional width", 1); _int(dimensions, "regional VSA width", 1)
    bits = struct.unpack("<H", struct.pack("<e", math.sqrt(3. / (width + dimensions))))[0]
    return BasicConnectedOwner("decoder.regions." + str(region_index) + ".recall_projection",
        BasicOwnerLayout(dimensions, width, False), _scale_bits(bits), "root", None, None)


_SOURCE_FIELDS = {"regionId", "sourceId", "formatVersion", "metadataSha256", "stateGeneration", "generationManifestSha256",
    "domainSha256", "birthSha256", "completeStateSha256", "constructorSha256", "rngStreams",
    "dModel", "vsaDimensions", "owners"}
_SHAPE_FIELDS = {"dModel", "vsaDimensions", "vocabSize", "regions", "newRootLayers", "newRootFeedForward",
    "newRootHeads", "routerNeurons", "workingMemoryItems", "maxSequenceLength", "liquidSteps", "liquidMode",
    "modalityChannels", "imageSize", "audioSamples", "videoFrames", "seed"}
_FIELDS = {"format", "formatVersion", "architecture", "architectureChoice", "externalPretrainedWeights", "hardwareTier",
    "runtimeProfile", "qualityEvidence", "connectedDescriptorSha256", "shape", "regions", "parents", "owners", "rngBank", "sizing", "sha256"}


def descriptor_sha256(value):
    return _digest({key: item for key, item in value.items() if key != "sha256"})


def root_integration_owners(shape):
    """Only the existing root memory/idea/router/liquid constructor leaves.

    Decoder/modalities are borrowed from ConnectedOmniDecoder and the actual
    regional constructors; their dense aggregate DATA never becomes owners.
    Fresh Basic linear biases retain the original exact zero initialization.
    """
    from .basic_liquid_layout import BasicCfCDeclaration,cfc_owner_declarations
    from .basic_ltc_layout import BasicLtcDeclaration,ltc_owner_recipes
    d,v,n=shape["dModel"],shape["vsaDimensions"],shape["routerNeurons"]
    for value in(d,v,n):_int(value,"root integration width",1)
    result=[]
    def add(name,rows,columns,bias,scale,level=None):
        bits=_scale_bits(struct.unpack("<H",struct.pack("<e",scale))[0])
        result.append(BasicConnectedOwner(name,BasicOwnerLayout(rows,columns,bias),bits,"root",None,level))
    add("memory_bridge",d,v,True,math.sqrt(3./(d+v)))
    add("idea_adapter.0",2*d,d,True,math.sqrt(3./(3*d)))
    add("idea_adapter.2",d,2*d,True,math.sqrt(3./(3*d)))
    add("router.input_projection",n,d,True,math.sqrt(3./(d+n)))
    add("router.output_projection",d,n,True,math.sqrt(3./(d+n)))
    if shape["liquidMode"]=="cfc":
        for name,layout,scale in cfc_owner_declarations(BasicCfCDeclaration("liquid.cell",d,d)):
            add(name,layout.rows,layout.columns,layout.bias,scale)
    elif shape["liquidMode"]=="ltc":
        for recipe in ltc_owner_recipes(BasicLtcDeclaration("liquid.cell",d,d,shape["liquidSteps"])):
            add(recipe.qualified_name,recipe.layout.rows,recipe.layout.columns,recipe.layout.bias,recipe.shared_scale,recipe.weight_initial_level)
    else:raise ValueError("Basic connected root has another liquid family")
    add("liquid.controls",4,d,True,math.sqrt(3./(d+4)))
    return tuple(result)


def modality_selector_owner(shape):
    """The ONE existing ConnectedModalityHub learned regional selector."""
    d,regions=shape["dModel"],shape["regions"]
    _int(d,"shared imagination input width",1);_int(regions,"retained imagination regions",1)
    bits=_scale_bits(struct.unpack("<H",struct.pack("<e",math.sqrt(3./(d+regions))))[0])
    return BasicConnectedOwner("modalities.selector",BasicOwnerLayout(regions,d,True),bits,"root",None,None)


def make_basic_connected_architecture(*, connected_descriptor_sha256, shape, regions, parents, hardware_tier, sizing, nap_memory=None):
    """Closed DATA builder; real source/constructor issuers are separate."""
    inherited = tuple(owner for index, source in enumerate(regions)
        for owner in prefixed_owners(index, source["regionId"], tuple(source["owners"])))
    new = tuple(recall_owner(index, source["dModel"], source["vsaDimensions"]) for index, source in enumerate(regions))
    new += exchange_owners(tuple(source["dModel"] for source in regions)) + root_integration_owners(shape)+(modality_selector_owner(shape),)
    value = {"format": FORMAT, "formatVersion": VERSION, "architecture": "OmniCortex", "architectureChoice": "basic",
        "externalPretrainedWeights": False, "hardwareTier": hardware_tier, "runtimeProfile": RUNTIME_PROFILE,
        "qualityEvidence": "unmeasured-native-quality-deferred", "connectedDescriptorSha256": connected_descriptor_sha256,
        "shape": shape, "regions": regions, "parents": parents, "owners": [owner_record(owner) for owner in (*inherited, *new)],
        "rngBank": {"format": "omni-basic-connected-rng-bank", "version": 1, "root": "state.basic_private_rng",
            "regions": [{"regionId": source["regionId"], "sourceStream": item["streamId"],
                "streamId": mapped_stream_id(source["regionId"],item["streamId"]),
                "key": "state.basic_connected_rng." + mapped_stream_id(source["regionId"],item["streamId"]),
                "bytes": item["bytes"], "sha256": item["sha256"]} for source in regions for item in source["rngStreams"]]}, "sizing": sizing}
    if nap_memory is not None: value["napMemory"] = nap_memory
    value["sha256"] = descriptor_sha256(value)
    return validate_basic_connected_architecture(value)


def validate_basic_connected_architecture(value):
    _fields(value, _FIELDS | ({"napMemory"} if type(value) is dict and "napMemory" in value else set()), "descriptor7")
    if (value["format"] != FORMAT or type(value["formatVersion"]) is not int or value["formatVersion"] != VERSION
            or value["architecture"] != "OmniCortex" or value["architectureChoice"] != "basic" or value["externalPretrainedWeights"] is not False
            or value["hardwareTier"] not in ("micro", "personal", "gpu", "workstation") or value["runtimeProfile"] != RUNTIME_PROFILE
            or value["qualityEvidence"] != "unmeasured-native-quality-deferred"):
        raise ValueError("Basic connected descriptor7 has another architecture/profile identity")
    _hash(value["connectedDescriptorSha256"], "preserved-parent descriptor hash")
    shape = _fields(value["shape"], _SHAPE_FIELDS, "connected root shape")
    for key in _SHAPE_FIELDS - {"liquidMode"}: _int(shape[key], key, 0 if key == "seed" else 1)
    if (shape["vocabSize"] != 261 or shape["maxSequenceLength"] < 8 or shape["liquidMode"] not in ("cfc", "ltc")
            or shape["dModel"] % shape["newRootHeads"] or (shape["dModel"] // shape["newRootHeads"]) % 2):
        raise ValueError("Basic connected root has incompatible existing sampler/head geometry")
    regions, parents, owners = value["regions"], value["parents"], value["owners"]
    if type(regions) is not list or not regions or len(regions) != shape["regions"] or type(parents) is not list or len(parents) < 2 or type(owners) is not list:
        raise ValueError("Basic connected descriptor omits its finite real region/parent/owner inventory")
    supplied=sum(len(source.get("owners",()))for source in regions if type(source)is dict and type(source.get("owners"))is list)
    if len(owners)!=supplied+len(regions)+3*len(regions)*(len(regions)-1)+(10 if shape["liquidMode"]=="cfc" else 12):
        raise ValueError("Basic connected owner DATA does not bound its exact preserved/bridge recipe before shape-driven loops")
    ids, source_ids, expected, streams = set(), set(), [], {"root"}
    width = dimensions = 0
    for index, source in enumerate(regions):
        _fields(source, _SOURCE_FIELDS, "parent region")
        if (type(source["regionId"]) is not str or not _ID.fullmatch(source["regionId"]) or source["regionId"] in ids or source["regionId"] == "root"
                or type(source["sourceId"]) is not str or not _ID.fullmatch(source["sourceId"]) or source["sourceId"] in source_ids
                or type(source["formatVersion"]) is not int or source["formatVersion"] not in (6, 7)
                or type(source["owners"]) is not list or not source["owners"]):
            raise ValueError("Basic connected region source is duplicated or belongs to another architecture")
        ids.add(source["regionId"]); source_ids.add(source["sourceId"])
        for field in _SOURCE_FIELDS - {"regionId", "sourceId", "formatVersion", "rngStreams", "dModel", "vsaDimensions", "owners"}: _hash(source[field], field)
        if type(source["rngStreams"]) is not list or not source["rngStreams"]:
            raise ValueError("Basic connected source omitted its complete private RNG bank")
        local_streams=set()
        for item in source["rngStreams"]:
            _fields(item,("streamId","bytes","sha256"),"original private RNG stream")
            if type(item["streamId"])is not str or not _ID.fullmatch(item["streamId"])or item["streamId"]in local_streams:
                raise ValueError("Basic connected source aliased an original learning stream")
            local_streams.add(item["streamId"]);_int(item["bytes"],"regional U8 RNG extent",1);_hash(item["sha256"],"regional RNG hash")
            if item["bytes"]>65536:raise ValueError("Basic connected RNG stream exceeds its actual bounded CPU extent")
            streams.add(mapped_stream_id(source["regionId"],item["streamId"]))
        if "root"not in local_streams or source["formatVersion"]==6 and local_streams!={"root"}:
            raise ValueError("Basic connected source omitted/reseeded its original Root stream")
        if any(parse_owner(owner).stream not in local_streams for owner in source["owners"]):
            raise ValueError("Basic retained owner changed its actual original RNG stream membership")
        width += _int(source["dModel"], "regional width", 1); dimensions += _int(source["vsaDimensions"], "regional VSA width", 1)
        expected.extend(owner_record(owner) for owner in prefixed_owners(index, source["regionId"], tuple(source["owners"])))
    if width != shape["dModel"] or dimensions != shape["vsaDimensions"]:
        raise ValueError("Basic connected root does not preserve every original regional coordinate width")
    parent_ids = set()
    for parent in parents:
        _fields(parent, ("parentId", "regionId", "generationSha256"), "parent alias")
        if type(parent["parentId"]) is not str or not _ID.fullmatch(parent["parentId"]) or parent["parentId"] in parent_ids or parent["regionId"] not in ids:
            raise ValueError("Basic connected aliases lost distinct parent histories")
        parent_ids.add(parent["parentId"]); _hash(parent["generationSha256"], "complete parent seal")
    parsed = tuple(parse_owner(owner) for owner in owners)
    if len({owner.name for owner in parsed}) != len(parsed) or any(owner.stream not in streams for owner in parsed):
        raise ValueError("Basic connected owner aliases or RNG stream roles are not closed")
    inherited = [owner_record(owner) for owner in parsed if owner.source_name is not None]
    if inherited != expected: raise ValueError("Basic connected descriptor changed a retained source shape/namespace/scale declaration")
    new = {owner.name: owner for owner in parsed if owner.source_name is None}
    bridges = exchange_owners(tuple(source["dModel"] for source in regions))
    recalls = tuple(recall_owner(index, source["dModel"], source["vsaDimensions"]) for index, source in enumerate(regions))
    for owner in (*bridges, *recalls):
        if new.get(owner.name) != owner: raise ValueError("Basic connected descriptor omitted/changed an existing graph integration connection")
    actual_new = (*recalls,*bridges,*root_integration_owners(shape),modality_selector_owner(shape))
    if tuple(owner for owner in parsed if owner.source_name is None) != actual_new:
        raise ValueError("Basic connected new owners differ from the exact existing bridge/root constructor recipe")
    bank = _fields(value["rngBank"], ("format", "version", "root", "regions"), "RNG bank")
    if (bank["format"] != "omni-basic-connected-rng-bank" or type(bank["version"]) is not int or bank["version"] != 1
            or bank["root"] != "state.basic_private_rng" or type(bank["regions"]) is not list
            or bank["regions"] != [{"regionId": source["regionId"], "sourceStream": item["streamId"],
                "streamId": mapped_stream_id(source["regionId"],item["streamId"]),
                "key": "state.basic_connected_rng." + mapped_stream_id(source["regionId"],item["streamId"]),
                "bytes": item["bytes"], "sha256": item["sha256"]} for source in regions for item in source["rngStreams"]]):
        raise ValueError("Basic connected RNG bank lost/reseeded an original private source stream")
    sizing = value["sizing"]
    from .basic_nap_layout import validate_basic_nap_layout
    validate_basic_nap_layout(value.get("napMemory"), owners, connected=True)
    if type(sizing) is not dict or any(type(key) is not str or type(item) not in (str, bool, int) and item is not None
            or type(item) is int and abs(item) > MAX_SAFE_INTEGER for key, item in sizing.items()):
        raise ValueError("Basic connected sizing is not bounded flat DATA")
    if descriptor_sha256(value) != _hash(value["sha256"], "descriptor checksum"):
        raise ValueError("Basic connected descriptor7 canonical hash differs")
    return value
