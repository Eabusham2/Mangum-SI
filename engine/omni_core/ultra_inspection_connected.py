"""Pure metadata proof of qualified connected Ultra neural format3.

This does not restore a region or equate a lineage entry with live activity.
The unchanged single-native format2 has no connected ownership descriptor.
"""
import hashlib
import json

_BASE = {"format", "version", "ownerScope", "revision", "projections", "recurrences", "cortical", "activity", "views"}


def _text(value, maximum=4096):
    if type(value) is not str or not value or len(value.encode()) > maximum or "\0" in value: raise ValueError("invalid qualified Ultra source identity")
    return value


def _sha(value):
    if type(value) is not str or len(value) != 64 or any(char not in "0123456789abcdef" for char in value): raise ValueError("invalid qualified Ultra source digest")
    return value


def canonical_address(value): return json.dumps(value, separators=(",", ":"))


def connected_neural_metadata(state):
    if state.get("format") != "omni-ultra-native-neural-state" or type(state.get("version")) is not int:
        raise ValueError("invalid native neural inspection format")
    if state["version"] == 2:
        if set(state) != _BASE: raise ValueError("single-native format2 cannot carry connected ownership")
        return None, {}
    if state["version"] != 3 or set(state) != _BASE | {"connectedOwnership"}:
        raise ValueError("unsupported qualified native neural inspection version")
    descriptor = state["connectedOwnership"]
    if (type(descriptor) is not dict or set(descriptor) != {"format", "version", "bridgeRegionId", "components", "sha256"}
            or descriptor["format"] != "omni-ultra-connected-ownership" or type(descriptor["version"]) is not int or descriptor["version"] != 2
            or type(descriptor["components"]) not in (list, tuple) or not descriptor["components"]): raise ValueError("invalid qualified native ownership descriptor")
    checksum = hashlib.sha256(json.dumps({key: value for key, value in descriptor.items() if key != "sha256"},
        sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    if _sha(descriptor["sha256"]) != checksum: raise ValueError("qualified native ownership checksum differs")
    components = {}
    for component in descriptor["components"]:
        if type(component) is not dict or set(component) != {"regionId", "parentIds", "completeSha256", "runtimeSha256", "nativeOwnerIds", "qualifiedOwnerAddresses"}:
            raise ValueError("qualified native component fields differ")
        region = _text(component["regionId"])
        if region in components: raise ValueError("qualified native components duplicate a region")
        for field in ("parentIds", "nativeOwnerIds"):
            if type(component[field]) not in (tuple, list): raise ValueError("qualified native component identities are invalid")
            for value in component[field]: _text(value)
        _sha(component["completeSha256"]); _sha(component["runtimeSha256"]); components[region] = component
    if descriptor["bridgeRegionId"] not in components: raise ValueError("qualified native bridge region is outside its descriptor")
    def region_component(region):
        if region in components: return region
        try: path = json.loads(region)
        except (TypeError, ValueError): raise ValueError("qualified native nested region has no actual root component")
        if (type(path) is not list or len(path) != 2 or any(type(item) is not str for item in path)
                or canonical_address(path) != region or path[0] not in components or not path[1]):
            raise ValueError("qualified native nested region path is invalid")
        return path[0]
    learned_addresses = set()
    for region, component in components.items():
        paths = component["qualifiedOwnerAddresses"]
        if type(paths) not in (tuple, list) or len(paths) != len(component["nativeOwnerIds"]):
            raise ValueError("qualified native component address inventory differs")
        for original, path in zip(component["nativeOwnerIds"], paths):
            if (type(path) not in (tuple, list) or len(path) != 2 or _text(path[1]) != original
                    or region_component(_text(path[0])) != region or tuple(path) in learned_addresses):
                raise ValueError("qualified native component learned address differs")
            learned_addresses.add(tuple(path))
    addresses = {}
    for family, inner_key in (("projections", "owner_id"), ("recurrences", "ownerId"), ("cortical", "owner_id"), ("activity", None)):
        entries = state[family]
        if type(entries) not in (tuple, list): raise ValueError("qualified native owner family is invalid")
        for entry in entries:
            if type(entry) is not dict: raise ValueError("qualified native owner entry is invalid")
            identifier = _text(entry.get("ownerId"), 65536)
            try: address = json.loads(identifier)
            except (TypeError, ValueError): raise ValueError("qualified native owner address is invalid")
            if type(address) is not list or len(address) != 2 or any(type(item) is not str or not item for item in address) or canonical_address(address) != identifier or identifier in addresses:
                raise ValueError("qualified native owner address is noncanonical or duplicated")
            component = region_component(address[0])
            if inner_key is not None and (entry["state"].get(inner_key) != address[1] or tuple(address) not in learned_addresses):
                raise ValueError("qualified native owner differs from its exact original component")
            addresses[identifier] = {"regionId": address[0], "componentId": component, "originalOwnerId": address[1]}
    return descriptor, addresses


def connected_neural_topology(state, descriptor, addresses):
    """Read only explicit native decoder/exchange views, never path guesses.

    These records were captured from the actual executed operators. Validate
    their exact endpoint/owner/geometry closure before exposing map links.
    A nested NativeRegion is distinct from its containing ownership component.
    """
    if descriptor is None: return {}, []
    from .ultra_inspection_memory_sources import qualified_scope
    def path(value):
        if type(value) not in (list, tuple): raise ValueError("native connected region path differs")
        return tuple(_text(part) for part in value)
    def positive(value):
        if type(value) is not int or value < 1: raise ValueError("native connected region geometry differs")
        return value
    regions, decoders, exchanges = {}, {}, []
    for view in state["views"]:
        if view.get("aliasOf") != view.get("path") or view.get("type") not in ("ConnectedOmniDecoder", "RegionExchange"): continue
        _text(view.get("path")); config = view.get("configuration")
        if type(config) is not dict or config.get("type") != view["type"]: raise ValueError("native connected topology view differs")
        prefix = path(config.get("regionPath"))
        if view["type"] == "RegionExchange":
            if set(config) != {"type", "kind", "regionPath", "widths", "edges"}: raise ValueError("native exchange view fields differ")
            exchanges.append(config); continue
        if (set(config) != {"type", "regionPath", "regions", "oneAutoregressiveSampler"}
                or config["oneAutoregressiveSampler"] is not True or prefix in decoders
                or type(config["regions"]) not in (tuple, list) or not config["regions"]):
            raise ValueError("native connected decoder view closure differs")
        # The typed native forest/Complete2 protocol permits one retained
        # parent plus its genuinely new bridge. Its three exchange families
        # then have zero edges, still validated below. Public FullMerge and
        # selected-source BirthPlan keep their separate two-source minimum.
        selected = []
        for region in config["regions"]:
            if type(region) is not dict or set(region) != {"regionPath", "parentId", "sourceGenerationSha256", "dModel", "ideaDimensions", "vsaDimensions"}:
                raise ValueError("native connected regional view fields differ")
            address = path(region["regionPath"])
            if len(address) != len(prefix) + 1 or address[:-1] != prefix or address in regions:
                raise ValueError("native connected regional views overlap or leave their decoder")
            _text(region["parentId"]); _sha(region["sourceGenerationSha256"])
            for name in ("dModel", "ideaDimensions", "vsaDimensions"): positive(region[name])
            if address[0] not in {component["regionId"] for component in descriptor["components"]}:
                raise ValueError("native connected regional view has no actual root component")
            regions[address] = {**region, "regionPath": address, "nativeRegionId": qualified_scope(address)}
            selected.append(address)
        decoders[prefix] = tuple(selected)
    if () not in decoders or any(prefix and prefix not in regions for prefix in decoders):
        raise ValueError("native connected decoder views omit their exact regional hierarchy")
    projections = {entry["ownerId"]: entry for entry in state["projections"]}
    result, seen, used_owners = [], set(), set()
    for config in exchanges:
        prefix, kind = path(config["regionPath"]), config["kind"]
        if prefix not in decoders or kind not in ("workspace", "cortical", "argument") or (prefix, kind) in seen:
            raise ValueError("native exchange view has no unique actual decoder")
        seen.add((prefix, kind)); selected = decoders[prefix]
        if (type(config["widths"]) not in (tuple, list) or tuple(config["widths"]) != tuple(regions[item]["dModel"] for item in selected)
                or type(config["edges"]) not in (tuple, list) or len(config["edges"]) != len(selected) * (len(selected) - 1)):
            raise ValueError("native exchange view geometry/edge closure differs")
        pairs = set()
        for edge in config["edges"]:
            if type(edge) is not dict or set(edge) != {"sourceRegionPath", "targetRegionPath", "projectionSlot", "projectionOwner", "nativeOwnerId", "inputFeatures", "outputFeatures"}:
                raise ValueError("native exchange endpoint view fields differ")
            left, right = path(edge["sourceRegionPath"]), path(edge["targetRegionPath"])
            if left not in selected or right not in selected or left == right or (left, right) in pairs:
                raise ValueError("native exchange endpoints are outside its actual decoder")
            pairs.add((left, right)); identity = _text(edge["projectionOwner"], 65536)
            entry, address = projections.get(identity), addresses.get(identity)
            if (entry is None or address is None or identity in used_owners or address["originalOwnerId"] != edge["nativeOwnerId"]
                    or edge["projectionSlot"] != f"r{selected.index(left)}_to_r{selected.index(right)}"):
                raise ValueError("native exchange does not name one exact projection owner/slot")
            used_owners.add(identity); matrix = entry["state"]["matrix"]
            if (entry["state"]["bias"] is not None or positive(edge["inputFeatures"]) != regions[left]["dModel"]
                    or positive(edge["outputFeatures"]) != regions[right]["dModel"]
                    or tuple(matrix["shape"]) != (edge["outputFeatures"], edge["inputFeatures"])):
                raise ValueError("native exchange owner geometry differs from its actual endpoints")
            result.append({**edge, "sourceRegionPath": left, "targetRegionPath": right, "regionPath": prefix, "kind": kind})
    if seen != {(prefix, kind) for prefix in decoders for kind in ("workspace", "cortical", "argument")}:
        raise ValueError("native connected topology omits an actual exchange family")
    return regions, result
