"""Closed ordered recursive complete2 header, without model construction.

The global neural3 Store owns current qualified learned bytes. Each current
child complete parent closes its own actual memory/activity/RNG/SQL/growth;
the separate original source parent remains immutable execution provenance.
"""
from __future__ import annotations
import hashlib
import json
import re

FORMAT = "omni-ultra-connected-complete-components"
VERSION = 1
FIELD = "ultra_connected"
_SHA = re.compile(r"[a-f0-9]{64}\Z")
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
_GENERATION = re.compile(r"gen-[a-f0-9]{32}\Z")
_PARENT_FIELDS = {"regionId", "parentIds", "sourceBrainId", "sourceEnginePath", "sourceOriginalParent",
    "sourceMetadataSha256", "currentBrainId", "currentEnginePath", "currentParent", "currentMetadataSha256"}


def _sha(value):
    if type(value) is not str or _SHA.fullmatch(value) is None: raise ValueError("connected complete state needs an exact SHA256")
    return value


def _region(value):
    if type(value) is not str or not value or "\0" in value or len(value.encode("utf-8")) > 4096:
        raise ValueError("connected complete state has an invalid bounded original region identity")
    return value


def component_engine_path(region_id, role, generation=None):
    _region(region_id)
    if role not in ("source", "current"): raise ValueError("connected component engine role is closed")
    if role == "current" and (type(generation) is not str or _GENERATION.fullmatch(generation) is None):
        raise ValueError("connected current child must use its immutable actual parent generation")
    if role == "source" and generation is not None: raise ValueError("original source path does not invent a mutable generation alias")
    return "ultra-connected/" + hashlib.sha256(region_id.encode("utf-8")).hexdigest() + "/" + role + ("/" + generation if role == "current" else "") + "/engine"


def _parent(value, brain_id):
    from .ultra_state_store import StatePointer
    if (type(brain_id) is not str or _ID.fullmatch(brain_id) is None or type(value) is not dict
            or set(value) != {"format", "version", "pointer", "metadataSha256"}
            or value["format"] != "omni-ultra-complete-brain-state" or type(value["version"]) is not int or value["version"] != 1):
        raise ValueError("connected child must name its actual closed complete parent")
    _sha(value["metadataSha256"])
    pointer = StatePointer.from_record(value["pointer"])
    if pointer.owner_scope != "brain-ultra-complete:" + hashlib.sha256(brain_id.encode()).hexdigest():
        raise ValueError("connected child complete parent belongs to another runtime brain")
    return pointer


def _current_generation(parent):
    current = parent.get("currentParent")
    pointer = current.get("pointer") if type(current) is dict else None
    return pointer.get("generation") if type(pointer) is dict else None


def _component(value, role):
    from .ultra_state_store import StatePointer
    fields = {"format", "version", "pointer"} | ({"counts"} if role == "memory" else set())
    if (type(value) is not dict or set(value) != fields or value["format"] != "omni-ultra-native-" + role + "-component"
            or type(value["version"]) is not int or value["version"] != 1):
        raise ValueError("connected complete state has another native component pointer")
    if role == "memory" and (type(value["counts"]) is not dict or set(value["counts"]) != {"neurons", "assemblies", "synapses"}
            or any(type(count) is not int or not 0 <= count <= (1 << 53) - 1 for count in value["counts"].values())):
        raise ValueError("connected memory counts have another exact closed format")
    return StatePointer.from_record(value["pointer"])


def validate_connected_ownership(value):
    # Actual in-process descriptors use tuples; their durable JSON form uses
    # lists. Normalize only that closed metadata, never tensors/byte payloads.
    try: ownership = json.loads(json.dumps(value, allow_nan=False, separators=(",", ":")))
    except (TypeError, ValueError, OverflowError) as error: raise ValueError("connected ownership is not closed JSON metadata") from error
    if (type(ownership) is not dict or set(ownership) != {"format", "version", "bridgeRegionId", "components", "sha256"}
            or ownership["format"] != "omni-ultra-connected-ownership" or type(ownership["version"]) is not int
            or ownership["version"] != 2 or type(ownership["components"]) is not list):
        raise ValueError("connected complete state needs its actual qualified ownership descriptor2")
    _region(ownership["bridgeRegionId"])
    body = {key: item for key, item in ownership.items() if key != "sha256"}
    if hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest() != _sha(ownership["sha256"]):
        raise ValueError("connected complete ownership descriptor checksum differs")
    regions, addresses = set(), set()
    for component in ownership["components"]:
        if (type(component) is not dict or set(component) != {"regionId", "parentIds", "completeSha256", "runtimeSha256", "nativeOwnerIds", "qualifiedOwnerAddresses"}
                or component["regionId"] in regions or type(component["parentIds"]) is not list
                or type(component["nativeOwnerIds"]) is not list or type(component["qualifiedOwnerAddresses"]) is not list
                or len(component["nativeOwnerIds"]) != len(component["qualifiedOwnerAddresses"])):
            raise ValueError("connected complete owner component is malformed, repeated or unqualified")
        _region(component["regionId"]); regions.add(component["regionId"])
        _sha(component["completeSha256"]); _sha(component["runtimeSha256"])
        for original, address in zip(component["nativeOwnerIds"], component["qualifiedOwnerAddresses"]):
            _region(original)
            if type(address) is not list or len(address) != 2 or address[1] != original: raise ValueError("qualified learned owner lost its original native identity")
            _region(address[0])
            if tuple(address) in addresses: raise ValueError("qualified learned owner appears twice in connected ownership")
            addresses.add(tuple(address))
    if ownership["bridgeRegionId"] not in regions: raise ValueError("connected ownership has no actual new bridge component")
    return ownership


def validate_connected_complete_header(value, *, metadata=None):
    if (type(value) is not dict or set(value) != {"format", "version", "ownership", "neural", "bridge", "parents"}
            or value["format"] != FORMAT or type(value["version"]) is not int or value["version"] != VERSION
            or type(value["parents"]) is not list or not value["parents"]):
        raise ValueError("connected complete components require their explicit closed ordered header")
    from .ultra_native_identity import validate_native_identity, native_namespace
    neural = _component(value["neural"], "neural")
    bridge = value["bridge"]
    if type(bridge) is not dict or set(bridge) != {"nativeIdentity", "memory"}:
        raise ValueError("connected bridge must name its actual native construction and plain memory")
    identity = validate_native_identity(bridge["nativeIdentity"])
    _component(bridge["memory"], "memory")
    if neural.owner_scope != native_namespace(identity): raise ValueError("global neural3 Store has another bridge construction owner")
    ownership = validate_connected_ownership(value["ownership"])
    components = [component for component in ownership["components"] if component["regionId"] != ownership["bridgeRegionId"]]
    if len(components) != len(value["parents"]):
        raise ValueError("connected complete parents do not close the actual non-bridge components")
    for parent, component in zip(value["parents"], components):
        if (type(parent) is not dict or set(parent) != _PARENT_FIELDS or parent["regionId"] != component["regionId"]
                or type(parent["parentIds"]) is not list or not parent["parentIds"] or parent["parentIds"] != component["parentIds"]
                or len(set(parent["parentIds"])) != len(parent["parentIds"])
                or any(type(identifier) is not str or _ID.fullmatch(identifier) is None for identifier in parent["parentIds"])
                or parent["sourceEnginePath"] != component_engine_path(parent["regionId"], "source")
                or parent["currentEnginePath"] != component_engine_path(parent["regionId"], "current", _current_generation(parent))):
            raise ValueError("connected source/current parent order or isolated engine paths differ")
        _parent(parent["sourceOriginalParent"], parent["sourceBrainId"])
        _parent(parent["currentParent"], parent["currentBrainId"])
        if parent["sourceBrainId"] != parent["currentBrainId"] or parent["sourceBrainId"] not in parent["parentIds"]:
            raise ValueError("connected child runtime ownership cannot be silently renamed")
        if _sha(parent["sourceMetadataSha256"]) != component["completeSha256"]:
            raise ValueError("connected original source parent differs from its transferred component")
        _sha(parent["currentMetadataSha256"])
    if metadata is not None and (metadata.get(FIELD) != value or metadata.get("mutable_state") != value["neural"]
            or (metadata.get("substrate") or {}).get("persistence") != bridge["memory"] or metadata.get("nativeIdentity") != bridge["nativeIdentity"]):
        raise ValueError("connected complete header differs from its global neural3 and actual bridge components")
    return value


__all__ = ["FIELD", "FORMAT", "VERSION", "component_engine_path", "validate_connected_ownership", "validate_connected_complete_header"]
