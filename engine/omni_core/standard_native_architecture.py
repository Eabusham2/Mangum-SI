"""Pure explicit new-Standard birth descriptor; never an old-format upgrade.

Mirrors main/standardNativeArchitecture.ts. This file imports no Torch and
does not establish runtime availability, trained quality or device readiness.
"""
from __future__ import annotations

import copy
import hashlib
import json

from .native_architecture import native_core_inventory, validate_native_shape
from .standard_regional_layout import standard_regional_geometry, standard_regional_inventory
from .standard_sensory_layout import standard_sensory_inventory


VERSION = 5
RUNTIME_PROFILE = "native-standard16-overlapping-regional-v2"
SAFE_INTEGER = (1 << 53) - 1
FIELDS = {"format", "formatVersion", "architecture", "externalPretrainedWeights", "hardwareTier",
    "shape", "regional", "inventory", "sizing", "qualityEvidence", "runtimeProfile", "sha256"}
_LINEAGE_FIELDS = {"format", "formatVersion", "rootArchitectureSha256", "parentArchitectureSha256", "rootShape",
    "mutations", "normalizationAndHeadGeometryChanged", "qualityVerified"}
_MUTATIONS = {"grow-experts": ("addExperts",), "grow-depth": ("addLayers",), "grow-router": ("addNeurons",),
    "grow-regions": ("addRegions", "neuronsPerRegion"), "resize-width": ("dModel", "feedForward", "nHeads"),
    "repartition-heads": ("nHeads",)}


def _canonical(value):
    def check(node):
        if node is None or type(node) is bool:
            return
        if type(node) is str:
            node.encode("utf-8")
            return
        if type(node) is int and abs(node) <= SAFE_INTEGER:
            return
        if type(node) is list:
            for child in node: check(child)
            return
        if type(node) is not dict or any(type(key) is not str for key in node):
            raise ValueError("Standard descriptor needs closed JSON objects and safe primitive values")
        for key, child in node.items():
            key.encode("utf-8")
            check(child)
    check(value)
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def standard_native_architecture_sha256(value):
    if type(value) is not dict:
        raise ValueError("Standard descriptor hash needs a closed object")
    return hashlib.sha256(_canonical({key: entry for key, entry in value.items() if key != "sha256"}).encode("utf-8")).hexdigest()


def standard_fresh_inventory(value, regions=2, revisits=2):
    shape = validate_native_shape(value)
    base = native_core_inventory(shape, "block-sparse-v1", inventory_version=2)
    regional = standard_regional_inventory(shape["dModel"], regions, revisits)
    sensory = standard_sensory_inventory(shape["dModel"], shape["modalityChannels"])
    result = dict(base,
        logicalParameters=base["logicalParameters"] + regional["logicalContacts"] + sensory["logicalContacts"],
        projectionParameters=base["projectionParameters"] + regional["logicalContacts"] + sensory["logicalContacts"],
        packedWeightBytes=base["packedWeightBytes"] + regional["packedSignBytes"] + sensory["packedSignBytes"],
        resistanceBytes=base["resistanceBytes"] + regional["rowResistanceBytes"] + sensory["rowResistanceBytes"],
        packedOwners=base["packedOwners"] + regional["owners"] + sensory["owners"],
        maximumProjectionBytes=max(base["maximumProjectionBytes"], regional["maximumProjectionBytes"], sensory["maximumProjectionBytes"]),
        gainAndRateBytes=base["gainAndRateBytes"] + regional["gainAndRateBytes"] + sensory["gainAndRateBytes"],
        staticNonweightTensorBytes=base["staticNonweightTensorBytes"] + regional["rowResistanceBytes"]
            + regional["gainAndRateBytes"] + regional["parallelTopologyControlBytes"] + sensory["rowResistanceBytes"]
            + sensory["gainAndRateBytes"] + sensory["parallelTopologyControlBytes"],
        maximumUpdateScratchBytes=max(base["maximumUpdateScratchBytes"], regional["maximumUpdateScratchBytes"], sensory["maximumUpdateScratchBytes"]),
        connectionStateBytes=base["connectionStateBytes"] + regional["connectionStateBytes"] + sensory["connectionStateBytes"],
        packedLearnedStateBytes=base["packedLearnedStateBytes"] + regional["packedLearnedStateBytes"] + sensory["packedLearnedStateBytes"],
        parallelTopologyControlBytes=base["parallelTopologyControlBytes"] + regional["parallelTopologyControlBytes"] + sensory["parallelTopologyControlBytes"],
        regionalProjectionOwners=regional["owners"], regionalLogicalParameters=regional["logicalContacts"],
        regionalMinimumStateBytes=regional["regionalStateBytes"], regionalMinimumCandidateBytes=regional["regionalCandidateBytes"],
        regionalRetainedPredecessorBytes=regional["retainedPredecessorBytes"], regionalRetainedReadoutBytes=regional["retainedReadoutBytes"],
        regionalTransitionScratchReserveBytes=regional["transitionScratchReserveBytes"],
        regionalMetadataReserveBytes=regional["metadataReserveBytes"],
        sensoryProjectionOwners=sensory["owners"], sensoryLogicalParameters=sensory["logicalContacts"],
        sensoryMetadataReserveBytes=sensory["metadataReserveBytes"])
    if any(type(number) is not int or not 0 <= number <= SAFE_INTEGER for number in result.values()):
        raise ValueError("Standard fresh inventory exceeds exact safe integer accounting")
    return result


def standard_shape_inventory(value):
    """Recompute current shape DATA without dropping retained Standard leaves."""
    regional = value["regional"]
    geometry = standard_regional_geometry(value["shape"]["dModel"], regional["regions"], regional["revisits"])
    geometry.pop("projectionScale")
    value["regional"] = geometry
    value["inventory"] = standard_fresh_inventory(value["shape"], geometry["regions"], geometry["revisits"])


def _lineage_mutation(value):
    if type(value) is not dict or type(value.get("mutation")) is not str or value["mutation"] not in _MUTATIONS:
        raise ValueError("Standard lineage has an unsupported mutation")
    kind, fields = value["mutation"], _MUTATIONS[value["mutation"]]
    required = {"mutation", "dModel"} if kind == "resize-width" else {"mutation", *fields}
    if not required <= set(value) or set(value) - {"mutation", *fields}:
        raise ValueError("Standard lineage mutation fields are not canonical")
    if any(type(number) is not int or not 1 <= number <= SAFE_INTEGER for key, number in value.items() if key != "mutation"):
        raise ValueError("Standard lineage mutation dimensions must be positive safe integers")
    return dict(value)


def _validate_lineage(current):
    if "evolutionLineage" not in current:
        return
    lineage = current["evolutionLineage"]
    if (type(lineage) is not dict or set(lineage) != _LINEAGE_FIELDS
            or type(lineage["formatVersion"]) is not int
            or (lineage["format"], lineage["formatVersion"]) not in {
                ("omni-compatible-architecture-lineage", 1), ("omni-native-candidate-architecture-lineage", 2)}
            or type(lineage["normalizationAndHeadGeometryChanged"]) is not bool or lineage["qualityVerified"] is not False
            or type(lineage["mutations"]) is not list or not lineage["mutations"]):
        raise ValueError("Standard descriptor needs its exact existing evolution lineage")
    for key in ("rootArchitectureSha256", "parentArchitectureSha256"):
        digest = lineage[key]
        if type(digest) is not str or len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
            raise ValueError("Standard lineage has an invalid original descriptor hash")
    root = copy.deepcopy(current)
    root.pop("evolutionLineage")
    root["shape"] = validate_native_shape(lineage["rootShape"])
    standard_shape_inventory(root)
    root["sha256"] = standard_native_architecture_sha256(root)
    if root["sha256"] != lineage["rootArchitectureSha256"]:
        raise ValueError("Standard lineage does not reconstruct its original birth descriptor")
    previous, history, geometry = root, [], False
    for payload in lineage["mutations"]:
        mutation = _lineage_mutation(payload)
        history.append(mutation)
        step = copy.deepcopy(root)
        shape = step["shape"] = dict(previous["shape"])
        kind = mutation["mutation"]
        if kind == "grow-depth": shape["layers"] += mutation["addLayers"]
        elif kind == "grow-router": shape["routerNeurons"] += mutation["addNeurons"]
        elif kind == "grow-regions": shape["routerNeurons"] += mutation["addRegions"] * mutation["neuronsPerRegion"]
        elif kind == "resize-width":
            shape.update(dModel=mutation["dModel"], feedForward=mutation.get("feedForward", shape["feedForward"]),
                nHeads=mutation.get("nHeads", shape["nHeads"]))
        elif kind == "repartition-heads": shape["nHeads"] = mutation["nHeads"]
        validate_native_shape(shape)
        standard_shape_inventory(step)
        geometry = geometry or kind in {"resize-width", "repartition-heads"}
        step["evolutionLineage"] = {"format": "omni-native-candidate-architecture-lineage" if geometry else "omni-compatible-architecture-lineage",
            "formatVersion": 2 if geometry else 1, "rootArchitectureSha256": root["sha256"],
            "parentArchitectureSha256": previous["sha256"], "rootShape": dict(root["shape"]), "mutations": list(history),
            "normalizationAndHeadGeometryChanged": geometry, "qualityVerified": False}
        step["sha256"] = standard_native_architecture_sha256(step)
        previous = step
    if previous != current:
        raise ValueError("Standard lineage shape, inventory or original parent chain is invalid")


def validate_standard_native_architecture(value):
    if (type(value) is not dict or set(value) not in (FIELDS, FIELDS | {"evolutionLineage"})
            or value["format"] != "omni-main-selected-native-architecture"
            or type(value["formatVersion"]) is not int or value["formatVersion"] != VERSION
            or value["architecture"] != "OmniCortex" or value["externalPretrainedWeights"] is not False
            or type(value["hardwareTier"]) is not str or value["hardwareTier"] not in {"micro", "personal", "gpu", "workstation"}
            or value["runtimeProfile"] != RUNTIME_PROFILE or value["qualityEvidence"] != "unmeasured-native-quality-deferred"):
        raise ValueError("Standard descriptor5 needs its exact native16 identity and unmeasured-quality closure")
    shape = validate_native_shape(value["shape"])
    supplied = value["regional"]
    if (type(supplied) is not dict or set(supplied) != {"format", "version", "width", "regions", "revisits"}
            or any(type(supplied[key]) is not int for key in ("version", "width", "regions", "revisits"))):
        raise ValueError("Standard descriptor lacks exact original regional geometry")
    regional = standard_regional_geometry(shape["dModel"], supplied["regions"], supplied["revisits"])
    regional.pop("projectionScale")
    if supplied != regional:
        raise ValueError("Standard descriptor regional geometry differs from actual native owners")
    inventory = standard_fresh_inventory(shape, regional["regions"], regional["revisits"])
    if (type(value["inventory"]) is not dict or value["inventory"] != inventory
            or any(type(number) is not int for number in value["inventory"].values())):
        raise ValueError("Standard descriptor inventory differs from actual native16 owner closure")
    sizing = value["sizing"]
    if type(sizing) is not dict or any(entry is not None and type(entry) not in (str, bool)
            and not (type(entry) is int and abs(entry) <= SAFE_INTEGER) for entry in sizing.values()):
        raise ValueError("Standard descriptor sizing needs flat safe canonical primitives")
    sha = value["sha256"]
    if (type(sha) is not str or len(sha) != 64 or any(char not in "0123456789abcdef" for char in sha)
            or standard_native_architecture_sha256(value) != sha):
        raise ValueError("Standard descriptor hash mismatch")
    result = dict(value, shape=shape, regional=regional, inventory=inventory, sizing=dict(sizing))
    if "evolutionLineage" in value:
        _validate_lineage(result)
        result["evolutionLineage"] = copy.deepcopy(value["evolutionLineage"])
    return result


def make_standard_native_architecture(shape, hardware_tier, sizing, regions=2, revisits=2):
    selected = validate_native_shape(shape)
    regional = standard_regional_geometry(selected["dModel"], regions, revisits)
    regional.pop("projectionScale")
    value = {"format": "omni-main-selected-native-architecture", "formatVersion": VERSION,
        "architecture": "OmniCortex", "externalPretrainedWeights": False, "hardwareTier": hardware_tier,
        "shape": selected, "regional": regional, "inventory": standard_fresh_inventory(selected, regions, revisits),
        "sizing": sizing, "qualityEvidence": "unmeasured-native-quality-deferred", "runtimeProfile": RUNTIME_PROFILE}
    value["sha256"] = standard_native_architecture_sha256(value)
    return validate_standard_native_architecture(value)


__all__ = ["VERSION", "RUNTIME_PROFILE", "standard_fresh_inventory", "standard_native_architecture_sha256",
    "standard_shape_inventory", "validate_standard_native_architecture", "make_standard_native_architecture"]
