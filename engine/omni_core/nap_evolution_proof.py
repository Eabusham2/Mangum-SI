"""Strict, source-bound evidence for the isolated Nap evolution candidate.

This grants no learning or promotion authority. Live capture checks actual
native classes, owner registries, birth/growth declarations and byte geometry.
Seals are immutable DATA to be retained by the existing independently protected
evolution baseline/evaluation. A self-hash alone is not authentication: callers
must keep the proof-file hash in that existing custody chain.
"""
from __future__ import annotations

from contextlib import nullcontext
import hashlib
import json
import math
import re


METHOD = "google-sleep-v2"
BASELINE_FORMAT = "omni-nap-evolution-baseline"
PROOF_FORMAT = "omni-nap-evolution-proof"
VERSION = 4
_SAFE = (1 << 53) - 1
_HASH = re.compile(r"[a-f0-9]{64}\Z")
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
_ROOTS = ("decoder", "memory_bridge", "idea_adapter", "router", "liquid", "modalities")
_FFN = re.compile(r"decoder(?:\.regions\.(?:0|[1-9][0-9]*)\.decoder)*\.blocks\.(?:0|[1-9][0-9]*)\.feed_forward\Z")
_NAP_CONTACT = re.compile(r"decoder(?:\.regions\.(?:0|[1-9][0-9]*)\.decoder)*\.blocks\.[0-9]+\.feed_forward\.nap_levels\.[0-9]+\.(?:experts\.[0-9]+\.[ab]|routes\.[0-9]+)(?:\.owner)?\Z")


def _hash(value, label):
    if type(value) is not str or _HASH.fullmatch(value) is None:
        raise ValueError("Nap proof needs an exact " + label + " SHA256")
    return value


def _integer(value, label, minimum=0):
    if type(value) is not int or not minimum <= value <= _SAFE:
        raise ValueError("Nap proof needs a finite exact " + label)
    return value


def _finite(value, label):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("Nap proof needs a finite " + label)
    return value


def _json_size(value):
    """Closed JSON metadata only; count bytes without a whole encoded copy."""
    stack = [(value, 0)]
    while stack:
        item, depth = stack.pop()
        if depth > 128: raise ValueError("Nap proof metadata nesting exceeds its bounded DATA protocol")
        if type(item) is dict:
            if any(type(key) is not str for key in item): raise ValueError("Nap proof object keys must be strings")
            stack.extend((child, depth + 1) for child in item.values())
        elif type(item) in (list, tuple): stack.extend((child, depth + 1) for child in item)
        elif type(item) is int:
            if not -_SAFE <= item <= _SAFE: raise ValueError("Nap proof integer exceeds exact JSON range")
        elif type(item) is float: _finite(item, "metadata number")
        elif item is not None and type(item) not in (str, bool): raise ValueError("Nap proof contains non-DATA authority")
    return sum(len(part.encode("utf-8")) for part in json.JSONEncoder(sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False).iterencode(value))


def proof_sha256(value):
    _json_size(value)
    digest = hashlib.sha256()
    for part in json.JSONEncoder(sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).iterencode(value):
        digest.update(part.encode("utf-8"))
    return digest.hexdigest()


def _copy(value, policy=None):
    size = _json_size(value)
    with policy.reserve_ram(65536 + size * 8, "Nap bounded immutable proof DATA") if policy is not None else nullcontext():
        return json.loads(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False))


def _seal(body, policy=None):
    value = _copy(body, policy)
    return {**value, "sha256": proof_sha256(value)}


def _require_seal(value, format, fields):
    if (type(value) is not dict or set(value) != set(fields) | {"format", "version", "sha256"}
            or value["format"] != format or type(value["version"]) is not int or value["version"] != VERSION):
        raise ValueError("Nap proof has another closed schema or version")
    _hash(value["sha256"], "seal")
    if proof_sha256({key: item for key, item in value.items() if key != "sha256"}) != value["sha256"]:
        raise ValueError("Nap immutable proof seal differs from its retained DATA")
    return value


def _recipe(value):
    from .nap import NapRecipe
    from dataclasses import fields
    if value is None: return _copy(NapRecipe().validate().evidence())
    if type(value) is NapRecipe: return _copy(value.validate().evidence())
    if type(value) is not dict: raise ValueError("Nap proof recipe must be exact published evidence")
    names = {field.name for field in fields(NapRecipe)}
    if not names.issubset(value): raise ValueError("Nap proof recipe omitted an actual operation setting")
    kwargs = {name: value[name] for name in names}
    for field in fields(NapRecipe):
        if type(field.default) is tuple and type(kwargs[field.name]) is list:
            kwargs[field.name] = tuple(kwargs[field.name])
    expected = _copy(NapRecipe(**kwargs).validate().evidence())
    if _copy(value) != expected: raise ValueError("Nap recipe evidence does not match the actual supported method")
    return expected


def _tensor_spec(value):
    return {"shape": list(value.shape), "dtype": str(value.dtype).removeprefix("torch.")}


def _standard_tensor_layouts(path, owner):
    """Enumerate exact native16 buffers, including genuine endpoint pages."""
    from .packed_connections import PooledParallelConnections, PackedContactPage
    from torch import nn
    result = {}
    for relative, node in owner.named_modules():
        if relative and type(node) not in (PooledParallelConnections, PackedContactPage, nn.ModuleDict):
            raise ValueError("Nap native16 projection contains an undeclared learned child")
        expected_buffers = ({"_packed_forward_weight", "_packed_forward_bias", "_packed_forward_scale", "_online_learning_rate",
            "_autograd_trigger", "_connection_state", "_bias_connection_state", "_row_stability", "_bias_row_stability"}
            if not relative else {"_next_page"} if type(node) is PooledParallelConnections else
            {"_packed_sign", "_connection_state", "_record_meta", "_sort_order"} if type(node) is PackedContactPage else set())
        if set(node._buffers) != expected_buffers:
            raise ValueError("Nap native16 contact contains an undeclared persistent tensor")
        pager = getattr(node, "_native_core_pager", None)
        cold = {} if pager is None or node not in pager._owners else pager._owners[node].cold
        for name, current in node._buffers.items():
            if name in node._non_persistent_buffers_set: continue
            value = current if current is not None else cold.get(name)
            if value is None: continue
            key = "core:" + path + ("." + relative if relative else "") + "." + name
            result[key] = _tensor_spec(value)
    return result


def _owner(projection):
    from .ultra_torch import UltraPackedLinear, UltraPackedEmbedding
    return projection.owner if type(projection) in (UltraPackedLinear, UltraPackedEmbedding) else projection


def _unselected_roots(roots, selected):
    """Maximal real learned subtrees disjoint from selected native owners."""
    from .basic_packed_owner import BasicPackedOwner
    selected = {id(owner) for owner in selected}
    contains, learned, visiting = {}, {}, set()
    def inspect(node):
        identity = id(node)
        if identity in visiting: raise ValueError("Nap original module graph is cyclic")
        if identity in contains: return contains[identity], learned[identity]
        visiting.add(identity)
        child_states = [inspect(child) for child in node._modules.values() if child is not None]
        own = (type(node) is BasicPackedOwner or any(value is not None for value in node._parameters.values())
            or callable(getattr(node, "authoritative_packed_tensors", None))
            or any(node.__dict__.get(key) for key in ("_ultra_native_owner_registry", "_ultra_native_recurrence_registry",
                "_ultra_native_cortical_registry", "_ultra_native_substrate_registry")))
        contains[identity] = identity in selected or any(value[0] for value in child_states)
        learned[identity] = own or any(value[1] for value in child_states)
        visiting.remove(identity)
        return contains[identity], learned[identity]
    for root in roots: inspect(root)
    result, seen = [], set()
    def choose(node):
        identity = id(node)
        if identity in seen or identity in selected: return
        seen.add(identity)
        if not contains[identity] and learned[identity]:
            result.append(node); return
        for child in node._modules.values():
            if child is not None: choose(child)
    for root in roots: choose(root)
    return tuple(result)


def _unselected_sha256(brain, roots, selected, family):
    """Only learned bytes: not RNG, mutation epochs, residency or activity."""
    from .brain import AdaptiveBrain
    reserve = getattr(brain, "_reserve_core_diagnostic_state", None)
    if family == "mini":
        from .mini_nap_recycling import mini_unselected_checksum
        return mini_unselected_checksum(brain, selected)
    if family == "ultra":
        from .ultra_native_fingerprint import ultra_native_checksum_except_projections
        from .ultra_evolution_random import actual_native_host
        memories = actual_native_host(brain).result.substrate_owners
        return ultra_native_checksum_except_projections((*roots, *memories), selected, reserve=reserve)
    remaining = _unselected_roots(roots, selected)
    if family == "basic":
        from .basic_parameter_accounting import basic_parameter_checksum
        if not remaining: raise ValueError("Nap Basic proof lost its unselected whole-brain ownership")
        value = basic_parameter_checksum(remaining, include_memory=True, reserve=reserve)
        if value is None: raise ValueError("Nap Basic unselected proof lost its actual native domain")
        return value
    return AdaptiveBrain._module_parameter_checksum(brain, remaining, reserve=reserve)


def _live_geometry(brain):
    """Capture actual unchanged model topology and selected native plasticity."""
    from .nap_core_targets import select_nap_core_targets, require_nap_core_targets
    from .nap_gradients import _inventory
    from .nap_state import capture_nap_state
    from .packed_connections import PooledParallelConnections
    from .basic_packed_owner import BasicPackedOwner
    from .ultra_torch import UltraTorchMatrixOwner
    from .nap_memory import NapMemoryLevel
    roots = tuple(brain._trainable_modules())
    if len(roots) != len(_ROOTS) or any(root is not getattr(brain, name) for name, root in zip(_ROOTS, roots)):
        raise ValueError("Nap proof needs the actual existing six-root model closure")
    targets = require_nap_core_targets(brain, select_nap_core_targets(brain))
    count = sum(1 for root in roots for _node in root.modules())
    with brain.resource_policy.reserve_ram(65536 + count * 8192, "Nap existing native model proof"):
        _roots, _modules, family, entries, _schema, _parallel = _inventory(brain, tuple(projection for _path, projection in targets))
        selected = tuple(owner for _name, owner, _rows, _columns, _bias in entries)
        descriptors = sorted(({"name": name, "shape": [rows, columns], "bias": bias, "family": family}
            for name, _owner, rows, columns, bias in entries), key=lambda value: value["name"])
        selected_ids = {id(owner) for owner in selected}
        paths, graph, mutable_tensors, plastic_pages, protected_plastic = {}, [], {}, set(), {}
        pools = {id(owner.parallel_connections.pages) for owner in selected if family == "standard"}
        for root_name, root in zip(_ROOTS, roots):
            for relative, node in root.named_modules(remove_duplicate=False):
                path = root_name + ("." + relative if relative else "")
                paths.setdefault(id(node), []).append(path)
                if id(node) in pools: plastic_pages.add(path)
                prefix, separator, _suffix = path.partition(".parallel_connections.pages.")
                if separator and prefix + ".parallel_connections.pages" in plastic_pages: continue
                fields = {}
                for name in ("in_features", "out_features", "dimensions", "embedding_dim", "num_embeddings",
                        "n_heads", "head_dim", "width", "rank", "input_size", "hidden_size", "neurons", "idea_dim",
                        "weight_shape", "bias_columns"):
                    value = vars(node).get(name)
                    if type(value) in (int, str, bool, tuple, list): fields[name] = value
                graph.append({"path": path, "type": type(node).__module__ + "." + type(node).__qualname__,
                    "children": [] if id(node) in pools else list(node._modules), "geometry": fields})
                if type(node) is PooledParallelConnections and id(node.pages) not in pools:
                    # Existing nonselected/legacy contacts are immutable too.
                    node.validate_bounded_state_load()
                    protected_plastic[path] = {"weightShape": list(node.weight_shape), "biasColumns": node.bias_columns,
                        "pages": sorted(node.pages)}
        native = []
        if family == "basic":
            from .basic_learning import basic_domain_for_brain
            from .basic_brain_growth import basic_brain_growth_record
            domain = basic_domain_for_brain(brain)
            if domain is None: raise ValueError("Nap Basic proof has no actual original whole-brain domain")
            growth = basic_brain_growth_record(domain)
            for name, owner in domain._inventory():
                native.append({"name": name, "paths": sorted(paths.get(id(owner), [name])),
                    "shape": [owner.layout.rows, owner.layout.columns], "bias": owner.layout.bias,
                    "format": "plain-ternary"})
        elif family == "ultra":
            from .ultra_evolution_random import actual_native_host
            from .ultra_connected_ownership import encoded_identity, scope_for_roots
            from .ultra_native_factory import REGISTRY_DOMAIN
            host, scope = actual_native_host(brain), scope_for_roots(roots)
            domains = {id(node.__dict__[REGISTRY_DOMAIN]): node.__dict__[REGISTRY_DOMAIN]
                for root in roots for node in root.modules() if REGISTRY_DOMAIN in node.__dict__}
            growth = {}
            for domain in domains.values():
                domain._current()
                from .ultra_native_growth_journal import encode_record
                growth[str(domain.lifetime._receipt["owner"])] = [encode_record(record) for record in domain._growth_history]
            for owner in host.result.owners:
                native.append({"name": encoded_identity(scope, owner), "paths": sorted(paths.get(id(owner), [])),
                    "shape": list(owner.matrix.shape), "biasShape": None if owner.bias_matrix is None else list(owner.bias_matrix.shape),
                    "format": owner.activity_state_format})
                if id(owner) not in selected_ids:
                    protected_plastic[encoded_identity(scope, owner)] = [
                        None if matrix is None else {"parallelCount": len(matrix.parallel), "nextId": str(matrix.parallel.next_id)}
                        for matrix in (owner.matrix, owner.bias_matrix)]
        elif family == "mini":
            from .mini_paged_owner import MiniPagedProjection
            from .mini_paged_vector import MiniPagedVector
            growth, seen = None, set()
            for root in roots:
                for node in root.modules():
                    if type(node) not in (MiniPagedProjection, MiniPagedVector) or id(node) in seen: continue
                    seen.add(id(node))
                    shape = [node.layout.rows, node.layout.cols] if type(node) is MiniPagedProjection else [1, node.length]
                    native.append({"name": paths[id(node)][0], "paths": sorted(paths[id(node)]),
                        "shape": shape, "bias": False, "format": "mini-littlebit"})
        else:
            from .model import PackedAdaptiveBitLinear
            growth = None
            seen = set()
            for root in roots:
                for node in root.modules():
                    if type(node) is PackedAdaptiveBitLinear and id(node) not in seen:
                        seen.add(id(node))
                        native.append({"name": paths[id(node)][0], "paths": sorted(paths[id(node)]),
                            "shape": [node.out_features, node.in_features], "bias": node.has_bias, "format": "native16"})
            for owner in selected:
                owner.parallel_connections.validate_bounded_state_load()
                for path in paths[id(owner)]:
                    for key, value in _standard_tensor_layouts(path, owner).items():
                        if ".parallel_connections.pages." in key: mutable_tensors[key] = value
        # These are outer-boundary byte checks. No full-model checksum is
        # introduced into the per-rollout or per-step learning hot path.
        nap_projections, protected_nap = [], []
        for level in brain.decoder.modules():
            if type(level) is not NapMemoryLevel: continue
            for index, (expert, route) in enumerate(zip(level.experts, level.routes)):
                projections = (expert.a, expert.b, route)
                nap_projections.extend(_owner(projection) for projection in projections)
                if index > 0 and index in level.active_indices(): protected_nap.extend(projections)
        # New/reset temporary capacity is not an original protected owner.
        # Existing active legacy Nap experts remain independently byte-bound.
        unselected = _unselected_sha256(brain, roots, (*selected, *nap_projections), family)
        if protected_nap:
            from .nap_gradients import _selected_sha256
            _r, _m, _f, protected_entries, _s, _p = _inventory(brain, tuple(protected_nap))
            protected_nap_sha = _selected_sha256(brain, family, protected_entries, None)
        else: protected_nap_sha = proof_sha256([])
        if family == "mini":
            from .mini_nap_recycling import mini_nap_slot_data
            mini_slots = mini_nap_slot_data(brain.decoder)
        else: mini_slots = []
        return {"family": family, "modelGraph": graph, "nativeOwners": sorted(native, key=lambda value: value["name"]),
            "targetPaths": [path for path, _projection in targets], "selectedOwners": descriptors,
            "targetOwnerNames": [name for name, _owner, _rows, _columns, _bias in entries],
            "targetAliases": sorted({path for _qualified, projection in targets for path in paths[id(projection)]}),
            "selectedParallelTensors": mutable_tensors, "protectedParallelLayouts": protected_plastic,
            "growth": growth, "legacyNapState": capture_nap_state(brain), "unselectedParameterSha256": unselected,
            "protectedNapOwnersSha256": protected_nap_sha, "miniNapSlots": mini_slots}


def _spec_equal(left, right):
    return (type(left) is dict and type(right) is dict and set(left) == set(right) == {"shape", "dtype"}
        and list(left["shape"]) == list(right["shape"])
        and str(left["dtype"]).removeprefix("torch.") == str(right["dtype"]).removeprefix("torch."))


def _target_paths(value):
    if (type(value) is not list or not value or any(type(path) is not str or not path.startswith("decoder.")
            or (".nap_levels" in path and not re.search(r"\.nap_levels\.[0-9]+\.(?:experts\.0\.[ab]|routes\.0)\Z", path))
            or any(ord(char) < 32 for char in path) for path in value)
            or value != sorted(set(value))):
        raise ValueError("Nap requires exact unique durable decoder target paths; temporary senders cannot be durable targets")
    return value


def _validate_geometry_data(value):
    fields = {"family", "modelGraph", "nativeOwners", "targetPaths", "selectedOwners", "targetOwnerNames", "targetAliases", "selectedParallelTensors",
        "protectedParallelLayouts", "growth", "legacyNapState", "unselectedParameterSha256", "protectedNapOwnersSha256", "miniNapSlots"}
    if type(value) is not dict or set(value) != fields or value["family"] not in ("basic", "standard", "ultra", "mini"):
        raise ValueError("Nap direct-core geometry has another closed schema")
    if type(value["modelGraph"]) is not list or type(value["nativeOwners"]) is not list:
        raise ValueError("Nap direct-core proof omitted original model/owner geometry")
    _target_paths(value["targetPaths"]); _hash(value["unselectedParameterSha256"], "unselected learned source")
    _hash(value["protectedNapOwnersSha256"], "established active Nap owners")
    if type(value["miniNapSlots"]) is not list or value["family"] != "mini" and value["miniNapSlots"]:
        raise ValueError("Nap temporary Mini ownership belongs only to its actual native family")
    slot_paths = set()
    for slot in value["miniNapSlots"]:
        if (type(slot) is not dict or set(slot) != {"modulePath", "state", "resetCount", "ownerPaths"}
                or type(slot["modulePath"]) is not str
                or re.fullmatch(r"decoder(?:\.regions\.[0-9]+\.decoder)*\.experts\.[0-9]+", slot["modulePath"]) is None
                or slot["modulePath"] in slot_paths or type(slot["state"]) is not int or slot["state"] not in (1, 2)
                or type(slot["ownerPaths"]) is not list or not slot["ownerPaths"]
                or slot["ownerPaths"] != sorted(set(slot["ownerPaths"]))):
            raise ValueError("Nap Mini slot must bind an explicitly owned actual expert cohort")
        _integer(slot["resetCount"], "Mini reset count")
        slot_paths.add(slot["modulePath"])
    if (type(value["targetAliases"]) is not list or any(type(path) is not str or not path for path in value["targetAliases"])
            or value["targetAliases"] != sorted(set(value["targetAliases"])) or not set(value["targetPaths"]) <= set(value["targetAliases"])):
        raise ValueError("Nap selected native aliases do not preserve their exact existing target paths")
    owners = value["selectedOwners"]
    if type(owners) is not list or not owners: raise ValueError("Nap omitted its actual selected existing native owners")
    names = []
    for owner in owners:
        if (type(owner) is not dict or set(owner) != {"name", "shape", "bias", "family"}
                or type(owner["name"]) is not str or not owner["name"] or type(owner["shape"]) is not list
                or len(owner["shape"]) != 2 or any(type(size) is not int or not 1 <= size <= _SAFE for size in owner["shape"])
                or type(owner["bias"]) is not bool or owner["family"] != value["family"]):
            raise ValueError("Nap selected native inventory has a foreign owner or representation")
        names.append(owner["name"])
    if names != sorted(set(names)): raise ValueError("Nap selected native owner names are not unique canonical identities")
    if (type(value["targetOwnerNames"]) is not list or len(value["targetOwnerNames"]) != len(value["targetPaths"])
            or any(type(name) is not str for name in value["targetOwnerNames"])
            or len(set(value["targetOwnerNames"])) != len(value["targetOwnerNames"])
            or set(value["targetOwnerNames"]) != set(names)):
        raise ValueError("Nap target paths lost their actual one-to-one native owner identity mapping")
    if type(value["selectedParallelTensors"]) is not dict or type(value["protectedParallelLayouts"]) is not dict:
        raise ValueError("Nap native parallel contact inventory is malformed")
    if value["family"] != "standard" and value["selectedParallelTensors"]:
        raise ValueError("Only actual Standard native contact pages have tensor additions")
    aliases = set(value["targetAliases"])
    for name, spec in value["selectedParallelTensors"].items():
        match = re.fullmatch(r"core:(.+)\.parallel_connections\.pages\.([^.]+)\.(_packed_sign|_connection_state|_record_meta)", name) if type(name) is str else None
        if (match is None or match.group(1) not in aliases or type(spec) is not dict or set(spec) != {"shape", "dtype"}
                or type(spec["shape"]) is not list or str(spec["dtype"]).removeprefix("torch.") != "uint8"):
            raise ValueError("Nap allowed only genuine native contact-page tensors under selected existing owners")
        from .packed_connections import PooledParallelConnections, CONTACT_PAGE_CAPACITY
        PooledParallelConnections.parse_page_key(match.group(2))
        expected = {"_packed_sign": [1, CONTACT_PAGE_CAPACITY // 4], "_connection_state": [1, CONTACT_PAGE_CAPACITY],
            "_record_meta": [CONTACT_PAGE_CAPACITY, 10]}[match.group(3)]
        if spec["shape"] != expected: raise ValueError("Nap parallel page changed the native encoded layout")
    return value


def _compatible(before, after, old_signature, signature, recipe):
    _validate_geometry_data(before); _validate_geometry_data(after)
    for key in ("family", "unselectedParameterSha256", "protectedNapOwnersSha256"):
        if before[key] != after[key]: raise ValueError("Nap changed an established unselected native owner")
    old_nodes = {node["path"]: node for node in before["modelGraph"]}
    nodes = {node["path"]: node for node in after["modelGraph"]}
    mini_paths = {slot["modulePath"] for slot in after["miniNapSlots"]}
    mini_owner_paths = {path for slot in after["miniNapSlots"] for path in slot["ownerPaths"]}
    def added_path(path):
        return ".feed_forward.nap_levels" in path or any(path == root or path.startswith(root + ".")
            for root in mini_paths) or any(path == owner or owner.startswith(path + ".") for owner in mini_owner_paths)
    for path, node in old_nodes.items():
        current = nodes.get(path)
        if current is None or any(node[key] != current[key] for key in ("type", "geometry")):
            raise ValueError("Nap replaced an established native module")
        old_children, children = node["children"], current["children"]
        extras = [child for child in children if child not in old_children]
        allowed = ".nap_levels" in path or (_FFN.fullmatch(path) and extras == ["nap_levels"]) or (
            after["family"] == "mini" and all(added_path(path + "." + child) for child in extras))
        if [child for child in children if child in old_children] != old_children or extras and not allowed:
            raise ValueError("Nap changed original native connectivity outside receiving FFN capacity")
    if any(not added_path(path) for path in nodes.keys() - old_nodes.keys()):
        raise ValueError("Nap added a module outside its existing regional FFNs")
    old_owners = {owner["name"]: owner for owner in before["nativeOwners"]}
    owners = {owner["name"]: owner for owner in after["nativeOwners"]}
    if any(owners.get(name) != owner for name, owner in old_owners.items()):
        raise ValueError("Nap removed or changed an original native owner geometry")
    for name in owners.keys() - old_owners.keys():
        if not owners[name]["paths"] or any(_NAP_CONTACT.fullmatch(path) is None and path not in mini_owner_paths
                for path in owners[name]["paths"]):
            raise ValueError("Nap added a native owner outside its declared A/B/route capacity")
    if not set(before["targetPaths"]).issubset(after["targetPaths"]):
        raise ValueError("Nap omitted an established durable target")
    if any(".nap_levels." not in path for path in set(after["targetPaths"]) - set(before["targetPaths"])):
        raise ValueError("Nap introduced a durable target outside its native receiving levels")
    def growth_extends(old, current):
        if type(old) is dict and type(current) is dict and set(old) == set(current):
            return all(growth_extends(value, current[key]) or key == "version" and value == 1 and current[key] == 2
                for key, value in old.items())
        if type(old) is list and type(current) is list:
            if current and all(type(item) is dict and "modulePath" in item for item in current):
                prior = {item["modulePath"]: item for item in old}
                now = {item["modulePath"]: item for item in current}
                return all(path in now and growth_extends(item, now[path]) for path, item in prior.items()) and all(
                    all(entry.get("kind") == "nap-expert" for entry in now[path].get("entries", ()))
                    and all(".nap_levels." in name for name in now[path].get("owners", ()))
                    for path in now.keys() - prior.keys())
            return current[:len(old)] == old and all(
                type(item) is dict and item.get("kind") == "nap-expert"
                or type(item) is str and ".nap_levels." in item for item in current[len(old):])
        return old == current
    if not growth_extends(before["growth"], after["growth"]):
        raise ValueError("Nap growth is not an append-only native Nap contact declaration")
    def protected(geometry):
        nap_names = {owner["name"] for owner in geometry["nativeOwners"]
            if any(".nap_levels." in path for path in owner["paths"])}
        return {name: value for name, value in geometry["protectedParallelLayouts"].items()
            if ".nap_levels." not in name and name not in nap_names}
    if protected(before) != protected(after): raise ValueError("Nap changed established unselected plastic contacts")
    if set(old_signature) != set(signature): raise ValueError("Nap changed its native saved-signature schema")
    for key, value in old_signature.items():
        if key in ("fixedTensors", "tensorInventory"): continue
        current = signature[key]
        if key == "expertCount" and after["family"] == "mini":
            if current != value + len(after["miniNapSlots"]) - len(before["miniNapSlots"]):
                raise ValueError("Nap Mini added an expert outside its owned temporary cohort")
            continue
        if key == "projections" and before["family"] == "ultra":
            old_rows = {row["ownerId"]: row for row in value}
            rows = {row["ownerId"]: row for row in current}
            if any(rows.get(name) != row for name, row in old_rows.items()) or any(
                    any(_NAP_CONTACT.fullmatch(path) is None for path in rows[name]["paths"])
                    for name in rows.keys() - old_rows.keys()):
                raise ValueError("Nap changed original Ultra projections or added foreign contacts")
            continue
        if key == "nativeArchitecture":
            value = {name: item for name, item in value.items() if name not in ("napMemory", "sha256")}
            current = {name: item for name, item in current.items() if name not in ("napMemory", "sha256")}
        if value != current: raise ValueError("Nap changed original model dimensions or protected controls")
    if before["family"] != "ultra":
        old_pages, pages = before["selectedParallelTensors"], after["selectedParallelTensors"]
        for field in ("fixedTensors", "tensorInventory"):
            old, current = old_signature[field], signature[field]
            for name, spec in old.items():
                if name in old_pages:
                    if name in current and (name not in pages or not _spec_equal(current[name], pages[name])):
                        raise ValueError("Nap changed a selected native page outside its actual validated layout")
                elif name not in current or not _spec_equal(spec, current[name]):
                    raise ValueError("Nap changed or removed an original model tensor")
            if any((name not in pages or not _spec_equal(spec, pages[name])) and not added_path(name.removeprefix("core:").rsplit(".", 1)[0])
                    for name, spec in current.items() if name not in old):
                raise ValueError("Nap added a model tensor, not genuine plastic contacts in an existing selected owner")
        if any(name not in signature["tensorInventory"] or not _spec_equal(spec, signature["tensorInventory"][name])
                for name, spec in pages.items()):
            raise ValueError("Nap saved signature omitted actual native contact pages")
    return True


_BASE_FIELDS = {"brainId", "parentParameterSha256", "sourceTextSha256", "inputTokens", "developmentSha256",
    "finalHoldoutBenchmarkSha256", "recipe", "signature", "nativeGeometry", "timescaleGroups"}
_PROOF_FIELDS = {"candidateId", "baselineSha256", "trainingSha256", "parentParameterSha256", "candidateParameterSha256",
    "candidateStateSha256", "candidateMetadataSha256", "recipeSha256", "developmentSha256", "finalHoldoutBenchmarkSha256",
    "signature", "nativeGeometry", "currentNapStateSha256", "learningUpdates", "changedLearningUpdates", "independentEvaluationRequired"}


def _groups(value, geometry, recipe):
    """Immutable partition of the actual preexisting decoder owner inventory."""
    intervals = recipe.get("update_intervals")
    if (type(intervals) is not list or len(intervals) != 3
            or any(type(period) is not int or not 1 <= period <= _SAFE for period in intervals)
            or intervals[0] != 1 or any(right <= left or right % left for left, right in zip(intervals, intervals[1:]))):
        raise ValueError("Nap parameter periods must be positive ordered divisible operation-only cadences")
    if type(value) is not list or not 2 <= len(value) <= 3:
        raise ValueError("Nap needs at least two actual nonempty parameter timescale groups")
    bands, covered, prior, result = {name: (index, period) for index, (name, period) in enumerate(zip(("fast", "medium", "slow"), intervals))}, set(), -1, {}
    paths, names = geometry["targetPaths"], geometry["targetOwnerNames"]
    owners = {owner["name"]: owner for owner in geometry["selectedOwners"]}
    for group in value:
        if (type(group) is not dict or set(group) != {"groupId", "period", "targetIndices"}
                or type(group["groupId"]) is not str or group["groupId"] not in bands):
            raise ValueError("Nap timescale group has another closed actual-owner schema")
        group_id = group["groupId"]; band, period = bands[group_id]
        indices = group["targetIndices"]
        if (band <= prior or type(group["period"]) is not int or group["period"] != period
                or type(indices) is not list or not indices or any(type(index) is not int or not 0 <= index < len(paths) for index in indices)
                or indices != sorted(set(indices)) or covered.intersection(indices)):
            raise ValueError("Nap groups overlap, are empty, or differ from their actual cadence declaration")
        selected_paths = [paths[index] for index in indices]
        selected_owners = sorted((owners[names[index]] for index in indices), key=lambda owner: owner["name"])
        result[group_id] = {"period": period, "targetPathsSha256": proof_sha256(selected_paths),
            "selectedOwnersSha256": proof_sha256(selected_owners), "targetIndices": tuple(indices)}
        covered.update(indices); prior = band
    if "fast" not in result or covered != set(range(len(paths))):
        raise ValueError("Nap timescale groups omit original owners or the fast observation group")
    membership = {index: group_id for group_id, group in result.items() for index in group["targetIndices"]}
    path_indices = {path: index for index, path in enumerate(paths)}
    for node in geometry["modelGraph"]:
        if type(node) is dict and str(node.get("type", "")).endswith(".SwiGLU"):
            pair = [path_indices.get(node["path"] + "." + name) for name in ("up", "down")]
            if all(index is not None for index in pair) and membership[pair[0]] != membership[pair[1]]:
                raise ValueError("Nap timescale partition split an original FFN up/down pair")
    return result


def _capture_groups(brain, geometry, recipe):
    from .nap_core_targets import build_nap_parameter_groups
    groups = _copy(build_nap_parameter_groups(brain, tuple(recipe["update_intervals"])), brain.resource_policy)
    _groups(groups, geometry, recipe)
    return groups


def _baseline(value):
    _require_seal(value, BASELINE_FORMAT, _BASE_FIELDS)
    if type(value["brainId"]) is not str or not value["brainId"]: raise ValueError("Nap baseline omitted the real parent identity")
    for name in ("parentParameterSha256", "developmentSha256", "finalHoldoutBenchmarkSha256"): _hash(value[name], name)
    hashes = value["sourceTextSha256"]
    if type(hashes) is not list or any(type(item) is not str for item in hashes) or hashes != sorted(set(hashes)):
        raise ValueError("Nap baseline context identities are malformed")
    for digest in hashes: _hash(digest, "context")
    _integer(value["inputTokens"], "baseline observed tokens", 1 if hashes else 0)
    if not hashes and value["inputTokens"]: raise ValueError("Nap empty context cannot claim observed source tokens")
    recipe = _recipe(value["recipe"]); _validate_geometry_data(value["nativeGeometry"])
    _groups(value["timescaleGroups"], value["nativeGeometry"], recipe)
    return value


def capture_nap_baseline(brain, signature, prepared, *, recipe=None):
    policy = brain.resource_policy
    source = brain.parameter_checksum()
    _hash(source, "parent parameter")
    hashes = sorted(prepared["textSha256"])
    if len(set(hashes)) != len(hashes): raise ValueError("Nap proof requires actual distinct learning contexts")
    for digest in hashes: _hash(digest, "context")
    texts = prepared.get("texts", ())
    if type(texts) not in (tuple, list) or any(type(text) is not str for text in texts):
        raise ValueError("Nap baseline contexts are not actual prepared literal text")
    actual_hashes = sorted({hashlib.sha256(text.encode("utf-8")).hexdigest() for text in texts})
    if actual_hashes != hashes: raise ValueError("Nap baseline context fingerprints differ from actual prepared source text")
    development = prepared["development"]
    dev = _hash(development["developmentSha256"], "development")
    holdout = _hash(prepared["holdoutBenchmarkSha256"], "final holdout")
    if development["holdoutBenchmarkSha256"] != holdout: raise ValueError("Nap development belongs to another protected benchmark")
    geometry = _live_geometry(brain)
    recipe_evidence = _recipe(recipe)
    body = {"format": BASELINE_FORMAT, "version": VERSION, "brainId": brain.brain_id,
        "parentParameterSha256": source, "sourceTextSha256": hashes,
        "inputTokens": _integer(prepared["inputTokens"], "observed source tokens", 1 if hashes else 0),
        "developmentSha256": dev, "finalHoldoutBenchmarkSha256": holdout, "recipe": recipe_evidence,
        "signature": signature, "nativeGeometry": geometry,
        "timescaleGroups": _capture_groups(brain, geometry, recipe_evidence)}
    result = _seal(body, policy)
    _baseline(result)
    if brain.parameter_checksum() != source: raise ValueError("Nap baseline inspection changed its original learned source")
    return result


def _update(value, expected):
    required = {"loss", "terms", "applied", "sourceSha256", "beforeSelectedSha256", "afterSelectedSha256", "changed",
        "targetPathsSha256", "selectedOwnersSha256"}
    if type(value) is not dict or set(value) != required:
        raise ValueError("Nap stage omitted its exact existing-native update receipt")
    _finite(value["loss"], "native surrogate"); _integer(value["terms"], "native terms", 1)
    if value["applied"] is not True: raise ValueError("Nap stage did not apply its genuine native update")
    _hash(value["sourceSha256"], "native step source identity")
    if any(value[name] != digest for name, digest in expected.items()):
        raise ValueError("Nap update targeted a different path or pre-existing native owner inventory")
    before, after = _hash(value["beforeSelectedSha256"], "selected contacts before"), _hash(value["afterSelectedSha256"], "selected contacts after")
    changed = before != after
    if type(value["changed"]) is not bool or value["changed"] != changed:
        raise ValueError("Nap changed flag disagrees with actual native selected bytes")
    return int(changed)


_CHAIN_SEED = hashlib.sha256(b"omni-nap-issued-observation-chain-v1\0").hexdigest()


def _clock(value, groups, *, clock_id, role, phases, source_hashes, teacher_hashes, policy_hashes=None):
    fields = {"clockId", "role", "observations", "captures", "commits", "completed", "pendingObservations"}
    if (type(value) is not dict or set(value) != fields or value["clockId"] != clock_id or value["role"] != role
            or value["completed"] is not True or type(value["pendingObservations"]) is not int or value["pendingObservations"] != 0):
        raise ValueError("Nap clock is incomplete or belongs to another operation role")
    observations = _integer(value["observations"], "clock observations", 1)
    if observations != len(phases) or len(source_hashes) != observations or len(teacher_hashes) != observations:
        raise ValueError("Nap clock logical observations differ from its actual stage recipe")
    captures, commits = value["captures"], value["commits"]
    if type(captures) is not list or len(captures) != observations or type(commits) is not list:
        raise ValueError("Nap clock omitted actual captured observations or native commits")
    allowed = {"fast": groups["fast"]} if role == "teacher" else groups
    expected_commit_count = sum((observations + group["period"] - 1) // group["period"] for group in allowed.values())
    if len(commits) != expected_commit_count:
        raise ValueError("Nap clock dropped or invented a due/final-partial native publication")
    seen, contribution_rows, expected_order = set(), {name: [] for name in allowed}, []
    chains, sources = {name: _CHAIN_SEED for name in allowed}, {}
    capture_fields = {"observation", "phase", "sourceSha256", "teacherSourceSha256", "captureId", "captureDigestSha256",
        "captureSourceSha256", "loss", "terms", "contributions"}
    for index, capture in enumerate(captures, 1):
        if (type(capture) is not dict or set(capture) != capture_fields
                or _integer(capture["observation"], "observation index", 1) != index or capture["phase"] != phases[index - 1]
                or capture["sourceSha256"] != source_hashes[index - 1] or capture["teacherSourceSha256"] != teacher_hashes[index - 1]):
            raise ValueError("Nap captured a different phase/source/teacher or skipped an observation")
        _hash(capture["sourceSha256"], "observation source"); _hash(capture["captureSourceSha256"], "captured native policy")
        _hash(capture["captureDigestSha256"], "issued actual derivative")
        if capture["teacherSourceSha256"] is not None: _hash(capture["teacherSourceSha256"], "frozen teacher")
        if policy_hashes is not None and policy_hashes[index - 1] is not None and capture["captureSourceSha256"] != policy_hashes[index - 1]:
            raise ValueError("Nap derivative was not captured from its actual current-policy rollout")
        identity = capture["captureId"]
        if type(identity) is not str or _ID.fullmatch(identity) is None or identity in seen:
            raise ValueError("Nap counted one issued gradient observation more than once")
        seen.add(identity); _finite(capture["loss"], "captured objective"); _integer(capture["terms"], "captured terms", 1)
        contributions = capture["contributions"]
        if type(contributions) is not list or len(contributions) != len(allowed):
            raise ValueError("Nap omitted a parameter group's share of the same logical observation")
        for contribution, (group_id, group) in zip(contributions, allowed.items()):
            required = {"groupId", "selectedSourceSha256", "observationCount", "accumulatedSourcesSha256"}
            if type(contribution) is not dict or set(contribution) != required or contribution["groupId"] != group_id:
                raise ValueError("Nap observation has a foreign or duplicated group contribution")
            count = (index - 1) % group["period"] + 1
            if _integer(contribution["observationCount"], "accumulated observation count", 1) != count:
                raise ValueError("Nap did not accumulate every actual observation until the due boundary")
            before = _hash(contribution["selectedSourceSha256"], "unchanged receiving owner bytes")
            if count == 1:
                chains[group_id] = _CHAIN_SEED; sources[group_id] = before
            elif sources[group_id] != before:
                raise ValueError("Nap nondue parameter group changed before its declared publication boundary")
            chains[group_id] = hashlib.sha256((chains[group_id] + identity + capture["captureDigestSha256"]).encode()).hexdigest()
            if contribution["accumulatedSourcesSha256"] != chains[group_id]:
                raise ValueError("Nap accumulated-source chain omits, duplicates or reorders actual captures")
            contribution_rows[group_id].append(contribution)
        for group_id, group in allowed.items():
            if index % group["period"] == 0: expected_order.append((group_id, index, False))
    for group_id, group in allowed.items():
        if observations % group["period"]: expected_order.append((group_id, observations, True))
    frontier, after_source, results = {name: 0 for name in allowed}, {}, {name: {"publications": 0, "changedPublications": 0,
        "transferPublications": 0, "changedTransferPublications": 0} for name in allowed}
    commit_fields = {"groupId", "firstObservation", "lastObservation", "observationCount", "partialFlush", "captureIds",
        "accumulatedSourcesSha256", "accumulatedGradientSha256", "teacherSources", "nativeUpdate"}
    for commit, (group_id, end, partial) in zip(commits, expected_order):
        if (type(commit) is not dict or set(commit) != commit_fields or commit["groupId"] != group_id
                or type(commit["partialFlush"]) is not bool or commit["partialFlush"] is not partial
                or _integer(commit["lastObservation"], "publication observation", 1) != end):
            raise ValueError("Nap wrote a nondue group, reordered native publication, or invented a flush")
        first, count = frontier[group_id] + 1, end - frontier[group_id]
        if (_integer(commit["firstObservation"], "window start", 1) != first
                or _integer(commit["observationCount"], "window observation count", 1) != count):
            raise ValueError("Nap native update does not cover its exact accumulated observation window")
        window = captures[first - 1:end]
        if commit["captureIds"] != [capture["captureId"] for capture in window]:
            raise ValueError("Nap native publication omitted or invented a live-issued captured derivative")
        final = contribution_rows[group_id][end - 1]
        if commit["accumulatedSourcesSha256"] != final["accumulatedSourcesSha256"]:
            raise ValueError("Nap published a different accumulated source window")
        _hash(commit["accumulatedGradientSha256"], "actual summed native gradient")
        teachers = sorted({capture["teacherSourceSha256"] for capture in window if capture["teacherSourceSha256"] is not None})
        if commit["teacherSources"] != teachers:
            raise ValueError("Nap transfer labels do not match actual frozen-teacher gradient observations")
        expected = {key: groups[group_id][key] for key in ("targetPathsSha256", "selectedOwnersSha256")}
        changed = _update(commit["nativeUpdate"], expected)
        update = commit["nativeUpdate"]
        before = contribution_rows[group_id][first - 1]["selectedSourceSha256"]
        if update["beforeSelectedSha256"] != before or group_id in after_source and before != after_source[group_id]:
            raise ValueError("Nap receiving owners changed outside their actual scheduled native publications")
        terms, loss = 0, 0.
        for capture in window:
            terms += capture["terms"]; loss = math.fsum((loss, capture["loss"]))
        _integer(terms, "summed native terms", 1)
        if update["terms"] != terms or update["loss"] != loss:
            raise ValueError("Nap native update is not the actual accumulated objective window")
        frontier[group_id] = end; after_source[group_id] = update["afterSelectedSha256"]
        results[group_id]["publications"] += 1; results[group_id]["changedPublications"] += changed
        results[group_id]["transferPublications"] += bool(teachers)
        results[group_id]["changedTransferPublications"] += changed if teachers else 0
    if any(value != observations for value in frontier.values()):
        raise ValueError("Nap completion left uncaptured or uncommitted observations")
    return results


def _timescales(value, baseline, *, teacher, consolidation, dream):
    fields = {"completed", "scope", "mechanism", "ordinaryLearningChanged", "recyclingPerformed", "groups", "clocks",
        "groupResults", "transferQualityVerified"}
    if (type(value) is not dict or set(value) != fields or value["completed"] is not True or value["scope"] != "nap-only"
            or value["mechanism"] != "accumulated-native-gradients" or value["ordinaryLearningChanged"] is not False
            or value["recyclingPerformed"] is not True or value["transferQualityVerified"] is not False
            or value["groups"] != baseline["timescaleGroups"]):
        raise ValueError("Nap timescales changed ordinary learning or lack actual transfer/recycling accumulation")
    groups = _groups(value["groups"], baseline["nativeGeometry"], baseline["recipe"])
    clocks = value["clocks"]
    if type(clocks) is not list or len(clocks) != 1 + len(dream["innerTrials"]):
        raise ValueError("Nap omitted an independently owned candidate/trial clock")
    by_id = {}
    for clock in clocks:
        if type(clock) is not dict or type(clock.get("clockId")) is not str or clock["clockId"] in by_id:
            raise ValueError("Nap clock identities are duplicated or malformed")
        by_id[clock["clockId"]] = clock
    expected_ids = {"candidate"} | {"trial:" + str(trial["sampleIndex"]) for trial in dream["innerTrials"]}
    if set(by_id) != expected_ids: raise ValueError("Nap clock belongs to an unrelated or missing execution branch")
    def extent(clock, expected):
        _integer(expected, "expected clock observations", 1)
        if type(clock.get("captures")) is not list or len(clock["captures"]) != expected:
            raise ValueError("Nap claimed clock extent exceeds its actual captured observation inventory")
    count, generator_steps = consolidation["steps"], dream["generatorSftSteps"]
    extent(by_id["candidate"], count + generator_steps)
    positive = [trial["sampleSha256"] for trial in dream["innerTrials"] if trial["reward"] == 1]
    result = _clock(by_id["candidate"], groups, clock_id="candidate", role="candidate",
        phases=["integration"] * count + ["dream-sft"] * generator_steps,
        source_hashes=consolidation["sampleSources"] + [proof_sha256(positive)] * generator_steps,
        teacher_hashes=[teacher["frozenSourceSha256"]] * count + [None] * generator_steps,
        policy_hashes=consolidation["samplePolicySources"] + [None] * generator_steps)
    for trial in dream["innerTrials"]:
        number = trial["steps"]
        extent(by_id[trial["clockId"]], number)
        _clock(by_id[trial["clockId"]], groups, clock_id=trial["clockId"], role="trial",
            phases=["dream-trial"] * number, source_hashes=[trial["sampleSha256"]] * number, teacher_hashes=[None] * number)
    expected_results = [{"groupId": name, **counts} for name, counts in result.items()]
    if type(value["groupResults"]) is not list:
        raise ValueError("Nap group publication totals must be exact DATA")
    for row in value["groupResults"]:
        if type(row) is not dict or set(row) != {"groupId", "publications", "changedPublications", "transferPublications", "changedTransferPublications"}:
            raise ValueError("Nap group publication totals have another schema")
        for key in ("publications", "changedPublications", "transferPublications", "changedTransferPublications"):
            _integer(row[key], key)
    if value["groupResults"] != expected_results:
        raise ValueError("Nap per-group publication/transfer totals do not match actual candidate commits")
    if not any(item["changedTransferPublications"] for item in result.values()):
        raise ValueError("Nap changed no original parameters in a teacher-bearing accumulated window")
    return sum(item["publications"] for item in result.values()), sum(item["changedPublications"] for item in result.values())


def _recycling(nap, before, after):
    """Bind reset receipts to only new or previously inactive native slots."""
    value = nap["recycling"]
    fields = {"completed", "temporaryExpertsReset", "records", "permanentBaseReset", "existingActiveExpertsReset",
        "capacityRetainedForReuse", "extraRetentionGate"}
    if (type(value) is not dict or set(value) != fields or value["completed"] is not True
            or value["permanentBaseReset"] is not False or value["existingActiveExpertsReset"] is not False
            or value["capacityRetainedForReuse"] is not True or value["extraRetentionGate"] is not False
            or type(value["records"]) is not list
            or _integer(value["temporaryExpertsReset"], "temporary reset count", 1) != len(value["records"])):
        raise ValueError("Nap recycling lacks its exact temporary-only native reset receipts")
    if after["family"] == "mini":
        prior = {slot["modulePath"]: slot for slot in before["miniNapSlots"]}
        current = {slot["modulePath"]: slot for slot in after["miniNapSlots"]}
        seen, senders = set(), []
        for record in value["records"]:
            if type(record) is not dict or record.get("format") != "omni-mini-nap-reset":
                raise ValueError("Nap Mini reset needs its original native cohort receipt")
            path = record.get("modulePath")
            now, old = current.get(path), prior.get(path)
            if (now is None or path in seen or now["state"] != 2 or old is not None and old["state"] != 2
                    or record.get("resetCount") != now["resetCount"]
                    or now["resetCount"] != (0 if old is None else old["resetCount"]) + 1
                    or record.get("transferCompleted") is not True or record.get("reusable") is not True
                    or record.get("establishedConnectionsReset") is not False
                    or record.get("newAllocation") is not (old is None)):
                raise ValueError("Nap Mini reset an established or foreign expert instead of its owned temporary cohort")
            _hash(record.get("beforeSlotSha256"), "Mini native sender before reset")
            _hash(record.get("afterSlotSha256"), "Mini native sender after reset")
            _integer(record.get("packedBytes"), "Mini packed reset bytes", 1)
            _integer(record.get("masterBytes"), "Mini authoritative factor master bytes", 1)
            senders.extend(now["ownerPaths"]); seen.add(path)
        if sorted(senders) != nap["teacherAdaptation"]["targetPaths"]:
            raise ValueError("Nap Mini reset cohort is not the actual source-adapted sender")
        if any(current.get(path) != slot for path, slot in prior.items() if path not in seen):
            raise ValueError("Nap Mini changed a temporary slot outside this invocation")
        if any(path not in seen for path in current.keys() - prior.keys()):
            raise ValueError("Nap Mini added undeclared expert capacity")
        descriptors = nap["teacherAdaptation"]["selectedOwners"]
        expected = {owner["name"]: owner for owner in after["nativeOwners"] if owner["name"] in senders}
        if (type(descriptors) is not list or len(descriptors) != len(senders) or len(expected) != len(senders)
                or any(type(row) is not dict or set(row) != {"name", "shape", "bias", "family"}
                    or row["name"] not in expected or row["family"] != "mini" or row["bias"] is not False
                    or row["shape"] != expected[row["name"]]["shape"] for row in descriptors)):
            raise ValueError("Nap Mini sender census differs from its actual authoritative factor owners")
        if len({row["name"] for row in descriptors}) != len(descriptors):
            raise ValueError("Nap Mini sender aliases a native owner instead of its complete cohort")
        return
    def states(geometry):
        state = geometry["legacyNapState"]
        return {} if state is None else {(row["modulePath"], index): level
            for row in state["feedForwards"] for index, level in enumerate(row["levels"])}
    prior, current, seen, sender_paths = states(before), states(after), set(), []
    for record in value["records"]:
        if type(record) is not dict: raise ValueError("Nap reset receipt must be native DATA")
        path = record.get("modulePath")
        match = re.fullmatch(r"(.+\.feed_forward)\.nap_levels\.([0-9]+)", path) if type(path) is str else None
        expert = _integer(record.get("expert"), "temporary sender index", 1)
        if match is None or record.get("format") != {"basic": "omni-basic-nap-reset", "standard": "omni-standard-nap-reset", "ultra": "omni-ultra-nap-reset"}[after["family"]]:
            raise ValueError("Nap reset does not name its genuine native receiving slot")
        key = match.group(1), int(match.group(2))
        if key in seen or key not in current or record.get("active") is not False or record.get("fpWeightMaster") is not False:
            raise ValueError("Nap reset reused a foreign/duplicate receiving level or floating master")
        old, now = prior.get(key), current[key]
        if expert not in now.get("temporaryExperts", ()) or record.get("temporaryExpert") is not True:
            raise ValueError("Nap reset an expert without its explicit persisted temporary ownership")
        existed = any(path + ".experts." + str(expert) + ".a" in
            tuple(owner_path.removesuffix(".owner") for owner_path in owner["paths"])
            for owner in before["nativeOwners"])
        if existed and (old is None or expert not in old.get("temporaryExperts", ())):
            raise ValueError("Nap cannot relabel an established inactive expert as temporary")
        if tuple(now.get("temporaryExperts", ())) != tuple(sorted(set(() if old is None else old.get("temporaryExperts", ())) | {expert})):
            raise ValueError("Nap changed temporary ownership outside its exact issued sender")
        if expert in now["activeExperts"] or old is not None and expert in old["activeExperts"]:
            raise ValueError("Nap reset an established active expert or left recycled capacity active")
        if record.get("resetCount") != now["resetCount"]:
            raise ValueError("Nap reset receipt does not match its actual saved reset frontier")
        for name in ("stateBeforeSha256", "stateAfterSha256", "constructorRngBeforeSha256", "constructorRngAfterSha256"):
            _hash(record.get(name), "native reset " + name)
        sender_paths.extend((path + ".experts." + str(expert) + ".a", path + ".experts." + str(expert) + ".b",
            path + ".routes." + str(expert)))
        seen.add(key)
    if sorted(sender_paths) != nap["teacherAdaptation"]["targetPaths"]:
        raise ValueError("Nap reset slots are not exactly the source-adapted temporary senders")
    descriptors = nap["teacherAdaptation"]["selectedOwners"]
    if type(descriptors) is not list or len(descriptors) != len(sender_paths):
        raise ValueError("Nap sender omitted its actual native owner census")
    native = {owner["name"]: owner for owner in after["nativeOwners"]}
    path_owners = {path: owner for owner in after["nativeOwners"] for path in owner["paths"]}
    seen_owners = set()
    for owner in descriptors:
        if (type(owner) is not dict or set(owner) != {"name", "shape", "bias", "family"}
                or owner["family"] != after["family"] or type(owner["name"]) is not str):
            raise ValueError("Nap sender substituted a foreign native family")
        name = owner["name"]
        actual = native.get(name) if after["family"] == "ultra" else path_owners.get(
            "decoder." + name[2:] if name.startswith("0.") else name)
        if (actual is None or name in seen_owners or list(actual["shape"]) != owner["shape"]
                or not any(path.removesuffix(".owner") in sender_paths for path in actual["paths"])
                or owner["bias"] is not False):
            raise ValueError("Nap sender receipt differs from its actual native temporary owner")
        seen_owners.add(name)
    for key, old in prior.items():
        now = current.get(key)
        if now is None or now["activeExperts"] != old["activeExperts"]:
            raise ValueError("Nap changed established active native memory contacts")
        if any(now[name] != old[name] for name in ("observedTokens", "lastUpdateTokens")):
            raise ValueError("Nap reset changed an established observation/update frontier")
        if key not in seen and now != old: raise ValueError("Nap reset a level outside its issued temporary capacity")
    for key, now in current.items():
        if key not in prior and (key not in seen or now["activeExperts"] != [0]):
            raise ValueError("Nap added an undeclared non-recycled receiving-memory level")


def _completed_training(training, baseline, geometry):
    recipe = _recipe(baseline["recipe"])
    if not baseline["sourceTextSha256"] or baseline["inputTokens"] < 1:
        raise ValueError("Nap without learning-eligible contexts is a no-op, not completed training")
    if (type(training) is not dict or training.get("mode") != METHOD or training.get("promoted") is not True
            or training.get("allRequestedWindowsCompleted") is not True
            or any(training.get(key) for key in ("disabled", "cancelled", "canceled", "paused", "incomplete", "resourcePaused"))
            or training.get("status") in {"failed", "partial", "paused", "cancelled", "canceled"}):
        raise ValueError("Nap training is incomplete, paused, cancelled or a no-op")
    if training.get("parameterChecksumBefore") != baseline["parentParameterSha256"]:
        raise ValueError("Nap training changed its immutable original brain source")
    after = _hash(training.get("parameterChecksumAfter"), "candidate parameter")
    if after == baseline["parentParameterSha256"]: raise ValueError("Nap did not change the original native core")
    nap = training.get("nap")
    fields = {"method", "completed", "sameBrain", "finalHoldoutsUntouched", "recipe", "seed", "teacherAdaptation",
        "consolidation", "dreaming", "developmentSha256", "finalHoldoutBenchmarkSha256", "practiceTextSha256",
        "originalBrainPublished", "improvementEstablished", "publicationRequiresIndependentEvaluation", "placement",
        "modelTopologyPreserved", "addedMemoryLayerCount", "addedExpertCount", "existingParametersUpdated", "targetPaths", "timescales", "recycling"}
    if (type(nap) is not dict or set(nap) != fields or nap["method"] != METHOD or nap["placement"] != "existing-regional-FFN-temporary-native-experts"
            or any(nap[name] is not True for name in ("completed", "sameBrain", "finalHoldoutsUntouched",
                "publicationRequiresIndependentEvaluation", "existingParametersUpdated"))
            or type(nap["modelTopologyPreserved"]) is not bool
            or type(nap["addedMemoryLayerCount"]) is not int or nap["addedMemoryLayerCount"] < 0
            or type(nap["addedExpertCount"]) is not int or nap["addedExpertCount"] < 0
            or nap["modelTopologyPreserved"] != (nap["addedExpertCount"] == 0)
            or nap["originalBrainPublished"] is not False or nap["improvementEstablished"] is not False):
        raise ValueError("Nap completion is not the operation-only existing-core timescale method")
    if _target_paths(nap["targetPaths"]) != geometry["targetPaths"]:
        raise ValueError("Nap targets differ from its actual durable native candidate")
    old_geometry = baseline["nativeGeometry"]
    new_owners = len(geometry["nativeOwners"]) - len(old_geometry["nativeOwners"])
    per_expert = 4 if geometry["family"] == "mini" else 3
    def level_count(data):
        state = data["legacyNapState"]
        return 0 if state is None else sum(len(row["levels"]) for row in state["feedForwards"])
    if (new_owners != nap["addedExpertCount"] * per_expert
            or level_count(geometry) - level_count(old_geometry) != nap["addedMemoryLayerCount"]):
        raise ValueError("Nap reported growth differs from its authoritative native owner/level inventory")
    if (_recipe(nap["recipe"]) != recipe or nap["developmentSha256"] != baseline["developmentSha256"]
            or nap["finalHoldoutBenchmarkSha256"] != baseline["finalHoldoutBenchmarkSha256"]):
        raise ValueError("Nap recipe/development/final-holdout identity changed")
    _integer(nap["seed"], "sampling seed")
    practice = nap["practiceTextSha256"]
    if type(practice) is not list or not practice or any(type(item) is not str for item in practice) or practice != sorted(set(practice)):
        raise ValueError("Nap practice needs its actual distinct source fingerprints")
    for digest in practice: _hash(digest, "generated practice")
    teacher = nap["teacherAdaptation"]
    if (type(teacher) is not dict or set(teacher) != {"completed", "steps", "placement", "targetPaths", "sourceParameterSha256", "frozenSourceSha256", "nativeUpdates", "selectedOwners"}
            or teacher["completed"] is not True or teacher["placement"] != "explicitly-temporary-native-FFN-sender"
            or _integer(teacher["steps"], "teacher logical observations", 1) != recipe["teacher_steps"]
            or type(teacher["nativeUpdates"]) is not list or len(teacher["nativeUpdates"]) != teacher["steps"]):
        raise ValueError("Nap teacher adaptation lost its actual temporary sender source")
    _hash(teacher["sourceParameterSha256"], "native post-growth teacher source")
    _hash(teacher["frozenSourceSha256"], "adapted frozen teacher")
    _recycling(nap, baseline["nativeGeometry"], geometry)
    prior_groups = _groups(baseline["timescaleGroups"], baseline["nativeGeometry"], recipe)
    current_groups = _groups(nap["timescales"]["groups"], geometry, recipe)
    def membership(groups, data):
        return {data["targetPaths"][index]: name for name, group in groups.items() for index in group["targetIndices"]}
    prior_members, members = membership(prior_groups, baseline["nativeGeometry"]), membership(current_groups, geometry)
    if any(members.get(path) != name for path, name in prior_members.items()) or any(
            name != "slow" for path, name in members.items() if path not in prior_members):
        raise ValueError("Nap changed an established owner's cadence or omitted its new durable slow target")
    expected_sender = {"targetPathsSha256": proof_sha256(teacher["targetPaths"]),
        "selectedOwnersSha256": proof_sha256(sorted(teacher["selectedOwners"], key=lambda item: item["name"]))}
    for update in teacher["nativeUpdates"]: _update(update, expected_sender)
    transfer = nap["consolidation"]
    required = {"completed", "steps", "clockId", "firstObservation", "lastObservation", "teacherSamples", "onPolicyRollouts",
        "sampledTokens", "semanticJudgments", "meanImitationReward", "meanGradientSurrogate", "existingCoreParametersUpdated",
        "samplePolicyRecheckedBeforeEachStep", "teacherFrozen", "sampleSources", "samplePolicySources"}
    if (type(transfer) is not dict or set(transfer) != required or transfer["clockId"] != "candidate"
            or any(transfer[name] is not True for name in ("completed", "existingCoreParametersUpdated", "samplePolicyRecheckedBeforeEachStep", "teacherFrozen"))):
        raise ValueError("Nap consolidation is not a complete same-candidate frozen-teacher transfer")
    for name in ("steps", "teacherSamples", "onPolicyRollouts", "semanticJudgments", "firstObservation", "lastObservation"):
        _integer(transfer[name], name, 1)
    if (transfer["steps"] != recipe["consolidation_steps"] or transfer["onPolicyRollouts"] != recipe["consolidation_steps"]
            or transfer["semanticJudgments"] != recipe["consolidation_steps"] or transfer["teacherSamples"] != recipe["teacher_samples"]
            or transfer["firstObservation"] != 1 or transfer["lastObservation"] != transfer["steps"]):
        raise ValueError("Nap consolidation skipped or changed its actual logical observation range")
    for name in ("sampleSources", "samplePolicySources"):
        if type(transfer[name]) is not list or len(transfer[name]) != transfer["steps"]:
            raise ValueError("Nap consolidation omitted an actual current-policy sample identity")
        for digest in transfer[name]: _hash(digest, name)
    _integer(transfer["sampledTokens"], "sampled tokens", transfer["steps"])
    reward = _finite(transfer["meanImitationReward"], "imitation reward")
    if not 0 <= reward <= 1: raise ValueError("Nap imitation reward exceeds its definition")
    _finite(transfer["meanGradientSurrogate"], "consolidation surrogate")

    dream = nap["dreaming"]
    required = {"completed", "generated", "selected", "greedySelected", "randomSelected", "accepted", "innerTrials", "generatorSftSteps",
        "generatorUpdateReason", "selectionUsesActualNativeGradients", "developmentSha256", "finalHoldoutsUsedForSelection",
        "generatorClockId", "generatorFirstObservation", "generatorLastObservation", "routingMode", "extraExpertDraws"}
    if (type(dream) is not dict or set(dream) != required or dream["completed"] is not True
            or dream["selectionUsesActualNativeGradients"] is not True or dream["finalHoldoutsUsedForSelection"] is not False
            or dream["developmentSha256"] != baseline["developmentSha256"]):
        raise ValueError("Nap dreaming changed its native selection/development boundary")
    for name in ("generated", "selected", "greedySelected", "randomSelected", "accepted", "generatorSftSteps", "extraExpertDraws"):
        _integer(dream[name], "dream " + name)
    if (dream["generated"] != recipe["dream_candidates"] or dream["greedySelected"] != recipe["dream_greedy"]
            or dream["randomSelected"] != recipe["dream_random"] or dream["selected"] != recipe["dream_greedy"] + recipe["dream_random"]):
        raise ValueError("Nap selected a different finite dream recipe")
    if not ((dream["routingMode"] == "single-existing-path" and dream["extraExpertDraws"] == 0)
            or (dream["routingMode"] == "existing-expert-mixture" and dream["extraExpertDraws"] >= dream["generated"])):
        raise ValueError("Nap invented or omitted its actual existing expert routing")
    trials = dream["innerTrials"]
    if type(trials) is not list or len(trials) != dream["selected"]: raise ValueError("Nap omitted actual independent dream trials")
    accepted, seen = 0, set()
    for trial in trials:
        if type(trial) is not dict or set(trial) != {"sampleIndex", "sampleSha256", "baselineLoss", "trialLoss", "reward", "steps", "clockId"}:
            raise ValueError("Nap dream trial lacks its exact independent optimization clock")
        _hash(trial["sampleSha256"], "dream trajectory")
        index = _integer(trial["sampleIndex"], "selected dream index")
        if index >= dream["generated"] or index in seen: raise ValueError("Nap repeated or invented a selected candidate index")
        seen.add(index)
        prior, current = _finite(trial["baselineLoss"], "trial baseline"), _finite(trial["trialLoss"], "trial loss")
        if type(trial["reward"]) is not int or trial["reward"] != int(current < prior): raise ValueError("Nap ReSTEM reward differs from its measured development outcome")
        if _integer(trial["steps"], "inner logical observations", 1) != recipe["inner_steps"] or trial["clockId"] != "trial:" + str(index):
            raise ValueError("Nap private inner optimization reused another branch's clock or recipe")
        accepted += trial["reward"]
    expected_steps = recipe["generator_steps"] if accepted else 0
    reason = "positive-performance-reward-trajectories" if accepted else "no-positive-dreams;ReSTEM-retains-generator"
    if (dream["accepted"] != accepted or dream["generatorSftSteps"] != expected_steps or dream["generatorUpdateReason"] != reason
            or dream["generatorClockId"] != "candidate"):
        raise ValueError("Nap generator learning does not follow its actual positive-reward trials on the candidate clock")
    first = transfer["lastObservation"] + 1 if expected_steps else None
    last = transfer["lastObservation"] + expected_steps if expected_steps else None
    if dream["generatorFirstObservation"] != first or dream["generatorLastObservation"] != last:
        raise ValueError("Nap generator learning reset, skipped or invented candidate observations")
    if expected_steps:
        _integer(dream["generatorFirstObservation"], "generator first observation", 1)
        _integer(dream["generatorLastObservation"], "generator last observation", 1)
    operation = {**baseline, "nativeGeometry": geometry, "timescaleGroups": nap["timescales"]["groups"]}
    updates, changes = _timescales(nap["timescales"], operation, teacher=teacher, consolidation=transfer, dream=dream)
    if not changes: raise ValueError("Nap only changed a helper; actual candidate publications were a no-op")
    updates += teacher["steps"]
    changes += sum(update["changed"] for update in teacher["nativeUpdates"])
    if _integer(training.get("steps"), "actual candidate native publications", 1) != updates:
        raise ValueError("Nap candidate step count includes helper work or omits actual due/final-flush publications")
    _finite(training.get("meanLoss"), "reported final surrogate")
    return updates, changes


def seal_nap_training(candidate, signature, training, baseline_proof, *, candidate_id, state_checksum, metadata_sha256):
    _baseline(baseline_proof)
    if type(candidate_id) is not str or _ID.fullmatch(candidate_id) is None: raise ValueError("Nap proof candidate ID is invalid")
    geometry = _live_geometry(candidate)
    updates, changes = _completed_training(training, baseline_proof, geometry)
    if _capture_groups(candidate, geometry, baseline_proof["recipe"]) != training["nap"]["timescales"]["groups"]:
        raise ValueError("Nap changed the actual durable owner grouping during the operation")
    _compatible(baseline_proof["nativeGeometry"], geometry, baseline_proof["signature"], signature, baseline_proof["recipe"])
    parameter = candidate.parameter_checksum()
    if parameter != training["parameterChecksumAfter"]: raise ValueError("Nap candidate no longer matches its actual completed training")
    body = {"format": PROOF_FORMAT, "version": VERSION, "candidateId": candidate_id,
        "baselineSha256": baseline_proof["sha256"], "trainingSha256": proof_sha256(training),
        "parentParameterSha256": baseline_proof["parentParameterSha256"], "candidateParameterSha256": parameter,
        "candidateStateSha256": _hash(state_checksum, "candidate state"), "candidateMetadataSha256": _hash(metadata_sha256, "candidate metadata"),
        "recipeSha256": proof_sha256(baseline_proof["recipe"]), "developmentSha256": baseline_proof["developmentSha256"],
        "finalHoldoutBenchmarkSha256": baseline_proof["finalHoldoutBenchmarkSha256"], "signature": signature,
        "nativeGeometry": geometry, "currentNapStateSha256": proof_sha256(geometry["legacyNapState"]),
        "learningUpdates": updates, "changedLearningUpdates": changes, "independentEvaluationRequired": True}
    result = _seal(body, candidate.resource_policy)
    if candidate.parameter_checksum() != parameter: raise ValueError("Nap proof capture changed its candidate source")
    return result


def verify_nap_proof_bindings(training, baseline_proof, proof, *, candidate_id, state_checksum, metadata_sha256):
    _baseline(baseline_proof); _require_seal(proof, PROOF_FORMAT, _PROOF_FIELDS)
    updates, changes = _completed_training(training, baseline_proof, proof["nativeGeometry"])
    expected = {"candidateId": candidate_id, "baselineSha256": baseline_proof["sha256"], "trainingSha256": proof_sha256(training),
        "parentParameterSha256": baseline_proof["parentParameterSha256"], "candidateParameterSha256": training["parameterChecksumAfter"],
        "candidateStateSha256": _hash(state_checksum, "candidate state"), "candidateMetadataSha256": _hash(metadata_sha256, "candidate metadata"),
        "recipeSha256": proof_sha256(baseline_proof["recipe"]), "developmentSha256": baseline_proof["developmentSha256"],
        "finalHoldoutBenchmarkSha256": baseline_proof["finalHoldoutBenchmarkSha256"], "learningUpdates": updates,
        "changedLearningUpdates": changes, "independentEvaluationRequired": True}
    if any(proof[key] != value for key, value in expected.items()): raise ValueError("Nap proof lost its independently protected source/candidate binding")
    if proof["currentNapStateSha256"] != proof_sha256(proof["nativeGeometry"]["legacyNapState"]): raise ValueError("Nap proof existing legacy memory state changed")
    _compatible(baseline_proof["nativeGeometry"], proof["nativeGeometry"], baseline_proof["signature"], proof["signature"], baseline_proof["recipe"])
    return True


def verify_nap_training(candidate, signature, training, baseline_proof, proof, *, candidate_id, state_checksum, metadata_sha256):
    verify_nap_proof_bindings(training, baseline_proof, proof, candidate_id=candidate_id,
        state_checksum=state_checksum, metadata_sha256=metadata_sha256)
    actual = _live_geometry(candidate)
    if _capture_groups(candidate, actual, baseline_proof["recipe"]) != training["nap"]["timescales"]["groups"]:
        raise ValueError("Nap reloaded candidate no longer has its original actual parameter groups")
    if (candidate.parameter_checksum() != proof["candidateParameterSha256"] or _copy(signature) != proof["signature"]
            or _copy(actual) != proof["nativeGeometry"]):
        raise ValueError("Nap retained proof differs from the actual reloaded native candidate")
    return True


def read_legacy_nap_proof(value):
    """Read historical Nap proof DATA without issuing current authority."""
    if type(value) is not dict or type(value.get("version")) is not int or value["version"] not in (1, 2, 3):
        raise ValueError("This is not a historical Nap proof")
    fields = (_BASE_FIELDS if value["version"] == 3 else _BASE_FIELDS - {"timescaleGroups"}) if value.get("format") == BASELINE_FORMAT else _PROOF_FIELDS if value.get("format") == PROOF_FORMAT else None
    if fields is None or set(value) != fields | {"format", "version", "sha256"}:
        raise ValueError("Historical Nap proof has another closed schema")
    _hash(value["sha256"], "historical seal")
    if proof_sha256({key: item for key, item in value.items() if key != "sha256"}) != value["sha256"]:
        raise ValueError("Historical Nap proof DATA changed")
    return {"placement": "legacy-added-memory" if value["version"] == 1 else "existing-core-before-timescale-proof",
        "promotable": False, "proof": _copy(value)}


__all__ = ["capture_nap_baseline", "seal_nap_training", "verify_nap_training", "verify_nap_proof_bindings", "proof_sha256", "read_legacy_nap_proof"]
