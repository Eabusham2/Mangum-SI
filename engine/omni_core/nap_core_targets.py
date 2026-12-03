"""Exact existing native decoder projections for direct-core Nap updates.

No constructors, growth declarations or persistent modules are installed.
The same ownership traversal includes connected regional FFNs and bridges.
Permanent slot zero of genuinely installed Nap memory is a durable transfer
target. Temporary senders are selected separately by their invocation owner.
"""
from __future__ import annotations

import hashlib
import json


def _owner(projection):
    from .ultra_torch import UltraPackedLinear
    from .mini_native_linear import MiniNativeLinear
    return projection.owner if type(projection) in (UltraPackedLinear, MiniNativeLinear) else projection


def select_nap_core_targets(brain):
    from .model import PackedAdaptiveBitLinear, SwiGLU
    from .basic_packed_owner import BasicPackedOwner
    from .ultra_torch import UltraPackedLinear, UltraTorchMatrixOwner
    from .mini_native_linear import MiniNativeLinear
    from .mini_paged_owner import MiniPagedProjection
    from .mini_paged_vector import MiniPagedVector
    supported = {PackedAdaptiveBitLinear, BasicPackedOwner, UltraPackedLinear, UltraTorchMatrixOwner,
        MiniNativeLinear, MiniPagedProjection, MiniPagedVector}
    mini = any(type(node) is MiniNativeLinear for node in brain.decoder.modules())
    if mini:
        from .mini_nap_recycling import mini_nap_temporary_owner_ids
        temporary = mini_nap_temporary_owner_ids(brain.decoder)
    else: temporary = set()
    from .nap_memory import NapMemoryLevel
    durable = {id(_owner(projection)) for level in brain.decoder.modules()
        if type(level) is NapMemoryLevel and level.experts
        for projection in (level.experts[0].a, level.experts[0].b, level.routes[0])}
    targets, owners, ffns, families = [], set(), [], set()
    for path, module in brain.decoder.named_modules():
        qualified = "decoder" + ("." + path if path else "")
        in_memory = ".nap_levels." in qualified or qualified.endswith(".nap_levels")
        if in_memory and (type(module) not in supported or id(_owner(module)) not in durable): continue
        if type(module) is SwiGLU: ffns.append((qualified, module))
        if type(module) not in supported: continue
        owner = _owner(module)
        if id(owner) in temporary: continue
        if id(owner) in owners: continue
        owners.add(id(owner))
        families.add("standard" if type(module) is PackedAdaptiveBitLinear else
            "basic" if type(module) is BasicPackedOwner else
            "mini" if type(module) in (MiniNativeLinear, MiniPagedProjection, MiniPagedVector) else "ultra")
        targets.append((qualified + ".owner", owner) if type(module) is MiniNativeLinear else (qualified, module))
    if not targets or len(families) != 1:
        raise ValueError("Nap requires existing projections in one actual native brain family")
    if not ffns:
        raise ValueError("Nap requires the existing decoder's actual native FFN core")
    for path, ffn in ffns:
        if all(id(_owner(projection)) in temporary for projection in (ffn.up, ffn.down)): continue
        if any(type(projection) not in supported or id(_owner(projection)) not in owners
               for projection in (ffn.up, ffn.down)):
            raise ValueError("Nap cannot omit or substitute an existing FFN up/down owner: " + path)
    return tuple(sorted(targets, key=lambda item: item[0]))


def require_nap_core_targets(brain, targets):
    if type(targets) is not tuple or not targets:
        raise ValueError("Nap needs exact existing native target identities")
    actual = select_nap_core_targets(brain)
    if (len(actual) != len(targets) or any(type(expected) is not tuple or len(expected) != 2
            or path != expected[0] or projection is not expected[1]
            for (path, projection), expected in zip(actual, targets))):
        raise ValueError("Nap target paths or native owner identities changed")
    return targets


def resolve_nap_core_targets(brain, paths):
    actual = select_nap_core_targets(brain)
    if tuple(path for path, _projection in actual) != tuple(paths):
        raise ValueError("Nap private copy does not preserve its original native projection paths")
    return actual


def nap_target_paths_sha256(targets):
    paths = [path for path, _projection in targets]
    return hashlib.sha256(json.dumps(paths, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()


def nap_selected_owners_sha256(owners):
    digest = hashlib.sha256()
    ordered = sorted(owners, key=lambda owner: owner["name"])
    for part in json.JSONEncoder(sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).iterencode(ordered):
        digest.update(part.encode("utf-8"))
    return digest.hexdigest()


def validate_nap_update_intervals(intervals):
    if (type(intervals) not in (tuple, list) or len(intervals) != 3
            or any(type(value) is not int or not 1 <= value <= (1 << 53) - 1 for value in intervals)
            or intervals[0] != 1
            or any(right <= left or right % left for left, right in zip(intervals, intervals[1:]))):
        raise ValueError("Nap needs three positive divisible update periods beginning with one")
    return tuple(intervals)


def build_nap_parameter_groups(brain, intervals=(1, 4, 20)):
    """Partition existing owners; no layer, parameter or persistent mode added.

    Relative FFN depth bands are an explicit Omni integration default, not a
    biological claim or a grouping specified by the Sleep paper. Every FFN's
    up/down pair stays together. Existing attention/head/bridge projections
    remain fast. A shallow region's sole complete FFN is slow. Tied owners
    join one component and use its slowest requested band, never two clocks.
    """
    intervals = validate_nap_update_intervals(intervals)
    targets = select_nap_core_targets(brain)
    return _build_nap_groups(brain.decoder, targets, intervals, _owner)


def _build_nap_groups(decoder, targets, intervals, owner_of):
    """Partition the caller's already-authenticated native owner targets."""
    from .model import SwiGLU

    identities = tuple(id(owner_of(projection)) for _path, projection in targets)
    parent = {identity: identity for identity in identities}
    requested = {identity: 0 for identity in identities}
    def find(identity):
        while parent[identity] != identity:
            parent[identity] = parent[parent[identity]]; identity = parent[identity]
        return identity
    def pair(ffn, band):
        owners = tuple(id(owner_of(projection)) for projection in (ffn.up, ffn.down))
        if any(identity not in parent for identity in owners):
            raise ValueError("Nap cadence cannot invent an unselected FFN projection")
        first, second = map(find, owners)
        if first != second: parent[second] = first
        for identity in owners: requested[identity] = max(requested[identity], band)
    for path, node in decoder.named_modules():
        if ".nap_levels." not in "." + path and type(node) is SwiGLU:
            if all(id(owner_of(projection)) not in parent for projection in (node.up, node.down)): continue
            pair(node, 0)
    def regional(decoder, ancestry):
        if id(decoder) in ancestry:
            raise ValueError("Nap cadence cannot traverse a cyclic regional decoder")
        regions = tuple(getattr(decoder, "regions", ()))
        if regions:
            for region in regions: regional(region.decoder, ancestry | {id(decoder)})
            return
        blocks = tuple(getattr(decoder, "blocks", ()))
        for index, block in enumerate(blocks):
            ffn = getattr(block, "feed_forward", None)
            if type(ffn) is not SwiGLU:
                raise ValueError("Nap cadence needs the actual existing regional FFN pairs")
            band = 2 if len(blocks) == 1 else index + 1 if len(blocks) == 2 else min(2, index * 3 // len(blocks))
            pair(ffn, band)
    regional(decoder, set())
    # The new durable target receives transferred sender knowledge on the
    # slow cadence; temporary experts never enter this permanent partition.
    for path, projection in targets:
        if ".nap_levels." in path:
            requested[id(owner_of(projection))] = 2
    component_band = {}
    for identity in identities:
        representative = find(identity)
        component_band[representative] = max(component_band.get(representative, 0), requested[identity])
    buckets = [[], [], []]
    for index, identity in enumerate(identities): buckets[component_band[find(identity)]].append(index)
    if not buckets[0] or sum(bool(bucket) for bucket in buckets) < 2:
        raise ValueError("Nap needs distinct existing fast and slow parameter groups; no model layers were added")
    names = ("fast", "medium", "slow")
    return tuple({"groupId": names[index], "period": intervals[index], "targetIndices": indices}
        for index, indices in enumerate(buckets) if indices)


__all__ = ["select_nap_core_targets", "require_nap_core_targets", "resolve_nap_core_targets", "nap_target_paths_sha256",
    "nap_selected_owners_sha256", "validate_nap_update_intervals", "build_nap_parameter_groups"]
