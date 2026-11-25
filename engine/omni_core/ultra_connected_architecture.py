"""Closed descriptor4 for actual preserved native forests + new bridges.

Parent inventories are authenticated CURRENT persisted-source census values,
not fresh-model estimates at the summed width. The main-owned source producer
verifies their files/proofs; this pure validator binds that immutable census,
recursive architecture and complete pointer into the selected descriptor.
"""
from __future__ import annotations

import hashlib
from collections.abc import Mapping

from .native_architecture import native_architecture_sha256, validate_native_shape
from .ultra_connected_layout import connected_bridge_inventory
from .ultra_state_store import StatePointer


VERSION = 4
PROFILE = "native-ultra26-connected-v1"
ACTUAL_INVENTORY_FIELDS = (
    "projectionOwners", "recurrentOwners", "corticalOwners", "activityOwners", "logicalProjectionParameters",
    "allocatedConnectionSlots", "parallelContactSlots", "activeParallelContacts", "packedSignBytes",
    "packedStrengthBytes", "packedResistanceBytes", "parallelEndpointBytes", "creditRemainderBytes",
    "rowStabilityBytes", "learnedCellControlBytes", "recurrentControlAndTraceBytes", "fixedActivityBytes",
    "neuralLogicalBinaryBytes", "memoryLogicalBinaryBytes", "hostLogicalBinaryBytes", "physicalPayloadBytes",
    "metadataReserveBytes", "residentUnpagedBytes", "maximumPackedOwnerBytes", "minimumPackedTileBytes",
    "minimumPackedTileScratchBytes", "corticalReadoutBytesPerToken")
PARENT_FIELDS = {"regionId", "parentIds", "sourceBrainId", "architecture", "sourceMetadataSha256",
    "sourceComplete", "sourceCatalogSha256", "actualInventory"}
CURRENT_FIELDS = {"format", "version", "scope", "geometry", "geometryTimelineSha256"}
GEOMETRY_FIELDS = ("d_model", "d_ff", "n_heads", "idea_dim")
_FIELDS = {"format", "formatVersion", "architecture", "externalPretrainedWeights", "hardwareTier", "shape",
    "inventory", "sizing", "qualityEvidence", "runtimeProfile", "connected", "sha256"}
_MAX = (1 << 53) - 1
_FLOORS = {"maximumPackedOwnerBytes", "minimumPackedTileBytes", "minimumPackedTileScratchBytes"}


def _id(value):
    if type(value) is not str or not value or len(value.encode()) > 4096 or "\0" in value:
        raise ValueError("connected architecture lost a bounded exact source identity")
    return value


def _sha(value):
    if type(value) is not str or len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
        raise ValueError("connected architecture lost an exact source proof digest")


def _actual(value):
    if (type(value) is not dict or set(value) != set(ACTUAL_INVENTORY_FIELDS) or
            any(type(number) is not int or not 0 <= number <= _MAX for number in value.values())):
        raise ValueError("connected parent requires its exact actual persisted resource census")
    if value["activeParallelContacts"] > value["parallelContactSlots"] or not value["projectionOwners"] or not value["corticalOwners"]:
        raise ValueError("connected native census has invalid actual owner/contact closure")
    return value


def _birth_geometry(parent):
    shape = parent["architecture"]["shape"]
    return dict(d_model=shape["dModel"], d_ff=shape["feedForward"], n_heads=shape["nHeads"], idea_dim=shape["dModel"])


def connected_parent_geometry(parent):
    """Pure four-axis binding; source verification remains a separate owner."""
    birth = _birth_geometry(parent)
    if "currentGeometry" not in parent: return birth
    record = parent["currentGeometry"]
    scope = "bridge" if parent["architecture"]["formatVersion"] == 4 else "single"
    if (type(record) is not dict or set(record) != CURRENT_FIELDS
            or record["format"] != "omni-ultra-current-parent-geometry"
            or type(record["version"]) is not int or record["version"] != 1 or record["scope"] != scope):
        raise ValueError("connected current parent geometry has another closed native scope")
    geometry = record["geometry"]
    if (type(geometry) is not dict or set(geometry) != set(GEOMETRY_FIELDS)
            or any(type(value) is not int or not 1 <= value <= _MAX for value in geometry.values())
            or geometry["idea_dim"] != geometry["d_model"] or geometry["d_model"] < birth["d_model"]
            or geometry["d_ff"] < birth["d_ff"]
            or scope == "single" and (geometry["d_model"] % geometry["n_heads"]
                or (geometry["d_model"] // geometry["n_heads"]) % 2)):
        raise ValueError("connected current parent geometry must preserve its original shared growing axes")
    _sha(record["geometryTimelineSha256"])
    return geometry


def _current_parent_shape(parent):
    current = connected_parent_geometry(parent)
    return dict(parent["architecture"]["shape"], dModel=current["d_model"],
        feedForward=current["d_ff"], nHeads=current["n_heads"])


def require_connected_parent_geometry(parent, metadata):
    """Called with actual selected-source custody before native construction."""
    from .ultra_geometry_journal import validate_timeline
    config = metadata["config"]
    actual = {name: config[name] for name in GEOMETRY_FIELDS}
    current = connected_parent_geometry(parent)
    if actual != current or any(type(value) is not int for value in actual.values()):
        raise ValueError("selected current parent dimensions differ from their authenticated source config")
    if "currentGeometry" in parent:
        timeline = validate_timeline(metadata["ultra_geometry_timeline"])
        record = parent["currentGeometry"]
        if (timeline["scope"] != record["scope"] or timeline["currentGeometry"] != current
                or timeline["domainOwner"] != metadata["mutable_state"]["pointer"]["owner"]
                or timeline["birthGeometry"] != _birth_geometry(parent)
                or timeline["sha256"] != record["geometryTimelineSha256"]):
            raise ValueError("selected current parent dimensions differ from their actual immutable source journal")
    return current


def connected_architecture_inventory(parents, bridge):
    actual = {key: (max(parent["actualInventory"][key] for parent in parents) if key in _FLOORS else
        sum(parent["actualInventory"][key] for parent in parents)) for key in ACTUAL_INVENTORY_FIELDS}
    if any(value > _MAX for value in actual.values()): raise ValueError("connected parent census exceeds safe exact arithmetic")
    result = {"parentActualInventory": actual, "bridgeInventory": bridge,
        "projectionOwners": actual["projectionOwners"] + bridge["projectionOwners"],
        "logicalProjectionParameters": actual["logicalProjectionParameters"] + bridge["logicalParameters"],
        "corticalOwners": actual["corticalOwners"],
        "maximumPackedOwnerBytes": max(actual["maximumPackedOwnerBytes"], bridge["maximumPackedOwnerBytes"]),
        "minimumPackedTileBytes": max(actual["minimumPackedTileBytes"], bridge["minimumPackedTileBytes"]),
        "minimumPackedTileScratchBytes": max(actual["minimumPackedTileScratchBytes"], bridge["minimumPackedTileScratchBytes"]),
        "corticalReadoutBytesPerToken": actual["corticalReadoutBytesPerToken"],
        "newRootPersistedPhysicalPayloadBytes": None}
    if any(type(value) is int and value > _MAX for value in result.values()):
        raise ValueError("connected native prospective inventory exceeds safe arithmetic")
    return result


def validate_connected_native_architecture(value, *, _depth=0, _budget=None):
    _budget = [0] if _budget is None else _budget
    _budget[0] += 1
    if _depth > 16 or _budget[0] > 100000:
        raise ValueError("connected descriptor metadata exceeds its explicit bounded validation envelope")
    if (not isinstance(value, Mapping) or set(value) != _FIELDS or
            value["format"] != "omni-main-selected-native-architecture" or type(value["formatVersion"]) is not int or value["formatVersion"] != VERSION or
            value["architecture"] != "OmniCortex" or value["hardwareTier"] != "ultra-workstation" or
            value["externalPretrainedWeights"] is not False or value["runtimeProfile"] != PROFILE or
            value["qualityEvidence"] != "unmeasured-native-quality-deferred"):
        raise ValueError("connected descriptor4 cannot name another architecture or measured quality")
    shape, connected = validate_native_shape(value["shape"]), value["connected"]
    if (type(connected) is not dict or set(connected) != {"format", "version", "parents", "bridgeShape", "bridgeInventory"} or
            connected["format"] != "omni-ultra-connected-architecture" or type(connected["version"]) is not int or connected["version"] != 1 or
            type(connected["parents"]) not in (list, tuple) or not 1 <= len(connected["parents"]) <= 1024):
        raise ValueError("connected descriptor needs its exact ordered preserved-parent closure")
    parents, regions, aliases = connected["parents"], set(), set()
    from .ultra_native_architecture import validate_ultra_native_architecture
    for parent in parents:
        if type(parent) is not dict or set(parent) not in (PARENT_FIELDS, PARENT_FIELDS | {"currentGeometry"}):
            raise ValueError("connected descriptor parent source fields differ")
        region = _id(parent["regionId"])
        if region in regions: raise ValueError("connected descriptor repeats a deduplicated region")
        regions.add(region)
        ids = parent["parentIds"]
        if type(ids) not in (list, tuple) or not ids or len(set(ids)) != len(ids):
            raise ValueError("connected parent aliases are not exact distinct original identities")
        for identifier in ids:
            _id(identifier)
            if identifier in aliases: raise ValueError("connected descriptor repeats a historical source alias")
            aliases.add(identifier)
        if _id(parent["sourceBrainId"]) not in ids: raise ValueError("connected representative is not an original parent alias")
        for key in ("sourceMetadataSha256", "sourceCatalogSha256"): _sha(parent[key])
        complete = parent["sourceComplete"]
        if (type(complete) is not dict or set(complete) != {"format", "version", "pointer", "metadataSha256"} or
                complete["format"] != "omni-ultra-complete-brain-state" or type(complete["version"]) is not int or complete["version"] != 1):
            raise ValueError("connected source requires its actual globally committed complete parent header")
        _sha(complete["metadataSha256"])
        pointer = StatePointer.from_record(complete["pointer"])
        if pointer.owner_scope != "brain-ultra-complete:" + hashlib.sha256(parent["sourceBrainId"].encode()).hexdigest():
            raise ValueError("connected complete source pointer belongs to another original brain")
        architecture = parent["architecture"]
        if isinstance(architecture, Mapping) and architecture.get("formatVersion") == VERSION:
            validate_connected_native_architecture(architecture, _depth=_depth + 1, _budget=_budget)
        else:
            validate_ultra_native_architecture(architecture)
        _actual(parent["actualInventory"])
        connected_parent_geometry(parent)
    native_shapes = [_current_parent_shape(parent) for parent in parents]
    if (shape["dModel"] != sum(parent["dModel"] for parent in native_shapes) or
            shape["vsaDimensions"] != sum(parent["vsaDimensions"] for parent in native_shapes) or
            shape["routerNeurons"] != sum(parent["routerNeurons"] for parent in native_shapes) or
            shape["feedForward"] != sum(parent["feedForward"] for parent in native_shapes) or
            shape["layers"] != max(parent["layers"] for parent in native_shapes) or
            any(parent["vocabSize"] != shape["vocabSize"] for parent in native_shapes)):
        raise ValueError("connected selected shape omits or reinterprets original native geometry")
    bridge_shape = {"ideaDimensions": shape["dModel"], "vsaDimensions": shape["vsaDimensions"],
        "routerNeurons": shape["routerNeurons"], "modalityChannels": shape["modalityChannels"], "liquidMode": shape["liquidMode"]}
    bridge = connected_bridge_inventory(tuple({"dModel": parent["dModel"], "vsaDimensions": parent["vsaDimensions"]}
        for parent in native_shapes), bridge_shape)
    if connected["bridgeShape"] != bridge_shape or connected["bridgeInventory"] != bridge:
        raise ValueError("connected exact new bridge inventory differs from the native constructors")
    if value["inventory"] != connected_architecture_inventory(parents, bridge):
        raise ValueError("connected selected census/bridge aggregate differs")
    sizing = value["sizing"]
    if not isinstance(sizing, Mapping) or any(type(key) is not str or type(item) not in (str, bool, int, type(None)) or
            type(item) is int and abs(item) > _MAX for key, item in sizing.items()):
        raise ValueError("connected sizing requires bounded flat canonical primitives")
    if value["sha256"] != native_architecture_sha256(value): raise ValueError("connected native architecture hash mismatch")
    return dict(value)


def make_connected_native_architecture(shape, parents, sizing):
    shape, parents = validate_native_shape(shape), list(parents)
    bridge_shape = {"ideaDimensions": shape["dModel"], "vsaDimensions": shape["vsaDimensions"],
        "routerNeurons": shape["routerNeurons"], "modalityChannels": shape["modalityChannels"], "liquidMode": shape["liquidMode"]}
    bridge = connected_bridge_inventory(tuple({"dModel": connected_parent_geometry(parent)["d_model"],
        "vsaDimensions": parent["architecture"]["shape"]["vsaDimensions"]} for parent in parents), bridge_shape)
    value = {"format": "omni-main-selected-native-architecture", "formatVersion": VERSION, "architecture": "OmniCortex",
        "externalPretrainedWeights": False, "hardwareTier": "ultra-workstation", "shape": shape,
        "inventory": connected_architecture_inventory(parents, bridge), "sizing": dict(sizing),
        "qualityEvidence": "unmeasured-native-quality-deferred", "runtimeProfile": PROFILE,
        "connected": {"format": "omni-ultra-connected-architecture", "version": 1, "parents": parents,
            "bridgeShape": bridge_shape, "bridgeInventory": bridge}}
    value["sha256"] = native_architecture_sha256(value)
    return validate_connected_native_architecture(value)


__all__ = ["ACTUAL_INVENTORY_FIELDS", "PARENT_FIELDS", "connected_architecture_inventory",
    "make_connected_native_architecture", "validate_connected_native_architecture", "connected_parent_geometry",
    "require_connected_parent_geometry"]
