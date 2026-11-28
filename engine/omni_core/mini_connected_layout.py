"""Format 9 preserves Mini regions; its DATA never grants a runnable merge."""
from __future__ import annotations

from copy import deepcopy
import re

from .mini_littlebit import choose_layout
from .mini_native_architecture import CONNECTED_VERSION, FRESH_VERSION
from .native_architecture import native_architecture_sha256


FORMAT = "omni-main-selected-native-architecture"
RUNTIME_PROFILE = "native-mini-connected-littlebit-f16-v1"
_TIERS = ("micro", "personal", "gpu", "workstation")
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_SHA = re.compile(r"[a-f0-9]{64}")
_SAFE = (1 << 53) - 1
_FIELDS = {"format", "formatVersion", "architecture", "architectureChoice", "hardwareTier",
           "externalPretrainedWeights", "runtimeProfile", "qualityEvidence", "graphId", "shape",
           "regions", "links", "modalitySelector", "sha256"}
_SELECTOR_GROUPS = "inheritedModalitySelectors"
_SELECTOR_SOURCE = {"sourceGraphId", "sourceArchitectureSha256", "sourceRootSha256", "firstRegion", "regionCount"}
_REGION_FIELDS = {"sourceId", "sourceFormatVersion", "path", "hardwareTier", "dModel", "vsaDimensions",
                  "nativeArchitectureSha256", "rootSha256", "stateGeneration", "generationManifestSha256",
                  "parameterChecksum", "originRootSha256", "roles", "closureSha256", "fileCount"}


def is_mini_connected_id(value):
    return type(value) is str and _ID.fullmatch(value) is not None


def is_mini_connected_digest(value):
    return type(value) is str and _SHA.fullmatch(value) is not None


def mini_region_engine_path(index):
    return f"regions/{index}/engine"


def _positive(value):
    return type(value) is int and 0 < value <= _SAFE


def _shape(regions):
    return {"regions": len(regions), "dModel": sum(row["dModel"] for row in regions),
            "vsaDimensions": sum(row["vsaDimensions"] for row in regions), "vocabSize": 261}


def _link(kind, name, source, target, rows, columns, *, zero):
    layout = choose_layout(rows, columns)
    return {"kind": kind, "name": name, "source": source, "target": target,
            "rows": rows, "columns": columns, "bias": False, "ranks": list(layout.ranks),
            "payloadBytes": layout.payload_bytes,
            "initialization": "littlebit-zero-v1" if zero else "littlebit-dual-svid-f16-v1"}


def _links(regions):
    links = [_link("regional-recall", f"decoder.regions.{i}.recall_projection", i, i,
                   row["vsaDimensions"], row["dModel"], zero=False) for i, row in enumerate(regions)]
    # Same directed topology/role names as the existing connected model.
    # No Basic learned payload, ternary representation, or RNG is reused.
    for kind, path in (("action-argument", "action_argument_head.transition.exchange"),
                       ("workspace", "workspace_exchange"), ("cortical", "cortical_exchange")):
        for target, incoming in enumerate(regions):
            for source, outgoing in enumerate(regions):
                if source != target:
                    links.append(_link(kind, f"decoder.{path}.bridges.r{source}_to_r{target}", source, target,
                                       incoming["dModel"], outgoing["dModel"], zero=True))
    return links


def _modality_selector(shape, *, name="modalities.selector", zero=False):
    rows, columns = shape["regions"], shape["dModel"]
    layout = choose_layout(rows, columns)
    return {"kind": "modality-selector", "name": name,
            "rows": rows, "columns": columns, "bias": True, "ranks": list(layout.ranks),
            "payloadBytes": layout.payload_bytes + 2 * rows,
            "initialization": "littlebit-zero-v1" if zero else "littlebit-dual-svid-f16-v1"}


def mini_connected_selector_sources(descriptor):
    return tuple({**{key: group[key] for key in _SELECTOR_SOURCE},
                   "zeroInitialization": group["selector"]["initialization"] == "littlebit-zero-v1"}
                 for group in descriptor.get(_SELECTOR_GROUPS, ()))


def _inherited_selectors(graph_id, regions, sources):
    groups, seen, spans = [], {graph_id.upper()}, set()
    for index, source in enumerate(sources):
        if (type(source) is not dict or set(source) != _SELECTOR_SOURCE | {"zeroInitialization"}
                or not is_mini_connected_id(source["sourceGraphId"]) or source["sourceGraphId"].upper() in seen
                or not all(is_mini_connected_digest(source[key]) for key in ("sourceArchitectureSha256", "sourceRootSha256"))
                or type(source["firstRegion"]) is not int or source["firstRegion"] < 0
                or type(source["regionCount"]) is not int or not 2 <= source["regionCount"] < len(regions)
                or source["firstRegion"] + source["regionCount"] > len(regions) or type(source["zeroInitialization"]) is not bool):
            raise ValueError("Connected Mini inherited modality selector lost its exact original geometry or identity")
        first, count = source["firstRegion"], source["regionCount"]
        last = first + count
        if (first, last) in spans or any(a < first < b < last or first < a < last < b for a, b in spans):
            raise ValueError("Connected Mini inherited modality selector groups cannot cross or duplicate original regions")
        spans.add((first, last)); seen.add(source["sourceGraphId"].upper())
        shape = _shape(regions[first:last])
        selector = _modality_selector(shape, name=f"modalities.inherited_selectors.{index}", zero=source["zeroInitialization"])
        groups.append({**{key: source[key] for key in _SELECTOR_SOURCE}, "selector": selector})
    return groups


def mini_connected_connection_roles(descriptor):
    """The complete bank census, with the existing decoder views unchanged."""
    return (*descriptor["links"], descriptor["modalitySelector"],
            *(group["selector"] for group in descriptor.get(_SELECTOR_GROUPS, ())))


def _same_data(left, right):
    # Closed canonical equality distinguishes exact scalar types (e.g. false / 0).
    return native_architecture_sha256({"value": left}) == native_architecture_sha256({"value": right})


def validate_mini_connected_architecture(value):
    if (type(value) is not dict or set(value) not in (_FIELDS, _FIELDS | {_SELECTOR_GROUPS}) or value["format"] != FORMAT
            or type(value["formatVersion"]) is not int or value["formatVersion"] != CONNECTED_VERSION
            or value["architecture"] != "OmniCortex" or value["architectureChoice"] != "mini"
            or value["runtimeProfile"] != RUNTIME_PROFILE or value["externalPretrainedWeights"] is not False
            or value["qualityEvidence"] != "unmeasured-native-quality-deferred"
            or not is_mini_connected_id(value["graphId"])):
        raise ValueError("Mini connected format-9 descriptor has another closed architecture identity")
    regions, links = value["regions"], value["links"]
    if (type(regions) is not list or len(regions) < 2 or type(links) is not list
            or len(links) != len(regions) + 3 * len(regions) * (len(regions) - 1)):
        raise ValueError("Mini format-9 requires each distinct region and its complete directed link inventory")
    identities = {value["graphId"]}
    tiers = []
    for index, region in enumerate(regions):
        if (type(region) is not dict or set(region) != _REGION_FIELDS
                or type(region["sourceFormatVersion"]) is not int or region["sourceFormatVersion"] != FRESH_VERSION
                or not is_mini_connected_id(region["sourceId"]) or region["sourceId"] in identities
                or region["path"] != mini_region_engine_path(index) or region["hardwareTier"] not in _TIERS
                or any(not _positive(region[key]) for key in ("dModel", "vsaDimensions", "fileCount"))
                or any(not is_mini_connected_digest(region[key]) for key in ("nativeArchitectureSha256", "rootSha256",
                    "stateGeneration", "generationManifestSha256", "parameterChecksum", "closureSha256"))
                or region["originRootSha256"] is not None and not is_mini_connected_digest(region["originRootSha256"])):
            raise ValueError("Mini format-9 region lost a distinct format-8 source and its selected seals")
        identities.add(region["sourceId"])
        tiers.append(region["hardwareTier"])
        roles = region["roles"]
        if type(roles) is not dict or set(roles) != {"core", "plasticity", "optimizer"}:
            raise ValueError("Mini format-9 region lost its exact MSS role closure")
        for role in roles.values():
            if (type(role) is not dict or set(role) != {"path", "bytes", "sha256", "tensorCount"}
                    or not is_mini_connected_digest(role["sha256"])
                    or role["path"] != f"blobs/{role['sha256']}.safetensors"
                    or not _positive(role["bytes"]) or type(role["tensorCount"]) is not int
                    or not 0 <= role["tensorCount"] <= _SAFE):
                raise ValueError("Mini format-9 has an invalid content-addressed role descriptor")
    shape = _shape(regions)
    if (not all(_positive(item) for item in shape.values()) or not _same_data(value["shape"], shape)
            or value["hardwareTier"] != max(tiers, key=_TIERS.index)
            or not _same_data(links, _links(regions))):
        raise ValueError("Mini format-9 changed the original widths or a directed LittleBit link")
    groups = value.get(_SELECTOR_GROUPS)
    if _SELECTOR_GROUPS in value:
        if (type(groups) is not list or not groups or any(type(group) is not dict or set(group) != _SELECTOR_SOURCE | {"selector"}
                or type(group["selector"]) is not dict or group["selector"].get("initialization") not in
                ("littlebit-zero-v1", "littlebit-dual-svid-f16-v1") for group in groups)):
            raise ValueError("Connected Mini inherited modality selector inventory is not closed")
        expected = _inherited_selectors(value["graphId"], regions, mini_connected_selector_sources(value))
        if not _same_data(groups, expected):
            raise ValueError("Connected Mini inherited modality selector differs from its exact regional shape")
    if not _same_data(value["modalitySelector"], _modality_selector(shape, zero=bool(groups))):
        raise ValueError("Mini format-9 changed the joint LittleBit modality selector")
    if value["sha256"] != native_architecture_sha256(value):
        raise ValueError("Mini format-9 descriptor seal differs from its canonical contents")
    return deepcopy(value)


def make_mini_connected_architecture(graph_id, regions, *, inherited_selector_sources=()):
    """Describe only sources already checked by the Mini stage issuer."""
    shape = _shape(regions)
    value = {"format": FORMAT, "formatVersion": CONNECTED_VERSION, "architecture": "OmniCortex",
             "architectureChoice": "mini", "hardwareTier": max((row["hardwareTier"] for row in regions), key=_TIERS.index),
             "externalPretrainedWeights": False, "runtimeProfile": RUNTIME_PROFILE,
             "qualityEvidence": "unmeasured-native-quality-deferred", "graphId": graph_id,
             "shape": shape, "regions": regions, "links": _links(regions),
             "modalitySelector": _modality_selector(shape, zero=bool(inherited_selector_sources))}
    if inherited_selector_sources:
        value[_SELECTOR_GROUPS] = _inherited_selectors(graph_id, regions, inherited_selector_sources)
    value["sha256"] = native_architecture_sha256(value)
    return validate_mini_connected_architecture(value)
