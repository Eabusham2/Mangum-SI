"""Explicit native16 Nap topology, restored before ordinary bounded core load.

The original FFN up/down owners and their saved paths never change. Added
contacts are normal packed Standard projections, so the existing parameter,
checkpoint, ternary and paging collectors count their actual registered bytes.
No layout is inferred from parameter names, and no FP learned master is added.
"""
from __future__ import annotations

from contextlib import nullcontext
import hashlib
import json
import re

import torch
from torch import nn

from .model import PackedAdaptiveBitLinear, SwiGLU, native_packed_initialization
from .nap_memory import NapLowRankExpert, NapMemoryLevel, validate_update_intervals


FORMAT = "omni-standard-nap-memory"
VERSION = 1
PRESENT = "_standard_nap_memory_present"
_PATH = re.compile(r"(?:regions\.(?:0|[1-9][0-9]*)\.decoder\.)*blocks\.(?:0|[1-9][0-9]*)\.feed_forward\Z")
_SAFE = (1 << 53) - 1


def _integer(value, label, minimum=1):
    if type(value) is not int or not minimum <= value <= _SAFE:
        raise ValueError("Standard Nap " + label + " must be an exact positive integer")
    return value


def _ffns(decoder):
    return {path: module for path, module in decoder.named_modules() if _PATH.fullmatch(path)}


def _width(ffn):
    if (type(ffn) is not SwiGLU or type(ffn.up) is not PackedAdaptiveBitLinear
            or type(ffn.down) is not PackedAdaptiveBitLinear
            or ffn.up.has_bias or ffn.down.has_bias
            or ffn.up.in_features != ffn.down.out_features
            or ffn.up.out_features != 2 * ffn.down.in_features):
        raise ValueError("Standard Nap requires an actual original native16 FFN")
    return ffn.up.in_features


def _level_controls(level):
    result = {key: _integer(getattr(level, attribute, 0), key, 0) for key, attribute in
        (("observedTokens", "observed_tokens"), ("lastUpdateTokens", "last_update_tokens"), ("resetCount", "reset_count"))}
    if result["lastUpdateTokens"] > result["observedTokens"]:
        raise ValueError("Standard Nap update counter exceeds its observed source tokens")
    return result


def _levels(ffn):
    levels = ffn._modules.get("nap_levels")
    if levels is None:
        return None
    if type(levels) is not nn.ModuleList or not levels:
        raise ValueError("Standard Nap receiving-memory chain is incomplete")
    width = _width(ffn)
    for level in levels:
        if type(level) is not NapMemoryLevel or level.width != width:
            raise ValueError("Standard Nap memory level has a foreign native geometry")
        level._check_layout()
        level.active_indices()
        _level_controls(level)
        if not level.experts:
            raise ValueError("Standard Nap saved memory level has no native expert")
        for expert, route in zip(level.experts, level.routes):
            if (type(expert.a) is not PackedAdaptiveBitLinear or type(expert.b) is not PackedAdaptiveBitLinear
                    or type(route) is not PackedAdaptiveBitLinear
                    or (expert.a.in_features, expert.a.out_features, expert.a.has_bias) != (width, level.rank, False)
                    or (expert.b.in_features, expert.b.out_features, expert.b.has_bias) != (level.rank, width, False)
                    or (route.in_features, route.out_features, route.has_bias) != (width, 1, False)):
                raise ValueError("Standard Nap A/B/route owners changed native16 geometry")
    validate_update_intervals(tuple(level.interval for level in levels))
    return levels


def standard_nap_metadata(decoder):
    rows, registered = [], set()
    for path, ffn in sorted(_ffns(decoder).items()):
        levels = _levels(ffn)
        if levels is None:
            continue
        for child in levels.modules():
            if id(child) in registered:
                raise ValueError("Standard Nap receiving memory aliases another FFN")
            registered.add(id(child))
        rows.append({"modulePath": path, "width": _width(ffn), "levels": [
            {"rank": level.rank, "updateInterval": level.interval, "experts": len(level.experts),
                "activeExperts": list(level.active_indices()), **_level_controls(level),
                **({"temporaryExperts": list(level.temporary_indices())} if level.temporary_indices() else {})}
            for level in levels]})
    actual = {id(module) for module in decoder.modules() if type(module) in (NapMemoryLevel, NapLowRankExpert)}
    if not actual.issubset(registered):
        raise ValueError("Standard Nap has receiving memory outside its declared FFN paths")
    return None if not rows else {"format": FORMAT, "version": VERSION, "feedForwards": rows}


def validate_standard_nap_metadata(value, decoder, *, core_specs=None, prefix="decoder."):
    if (type(value) is not dict or set(value) != {"format", "version", "feedForwards"}
            or value["format"] != FORMAT or type(value["version"]) is not int or value["version"] != VERSION
            or type(value["feedForwards"]) is not list or not value["feedForwards"]):
        raise ValueError("Standard Nap metadata has another closed versioned layout")
    targets, rows, expected, previous = _ffns(decoder), [], set(), ""
    actual = None if core_specs is None else {name for name in core_specs
        if name.startswith(prefix) and ".nap_levels." in name and name.endswith("._packed_forward_weight")}
    for row in value["feedForwards"]:
        if type(row) is not dict or set(row) != {"modulePath", "width", "levels"}:
            raise ValueError("Standard Nap FFN metadata has an unknown field")
        path = row["modulePath"]
        if type(path) is not str or not _PATH.fullmatch(path) or path <= previous or path not in targets:
            raise ValueError("Standard Nap FFN paths must identify sorted distinct actual modules")
        width = _integer(row["width"], "width")
        if _width(targets[path]) != width or type(row["levels"]) is not list or not row["levels"]:
            raise ValueError("Standard Nap declaration differs from its original FFN")
        levels = []
        for index, level in enumerate(row["levels"]):
            fields = {"rank", "updateInterval", "experts", "activeExperts", "observedTokens", "lastUpdateTokens", "resetCount"}
            if type(level) is not dict or set(level) not in (fields, fields | {"temporaryExperts"}):
                raise ValueError("Standard Nap level metadata has an unknown field")
            rank, interval, experts = (_integer(level[key], key) for key in ("rank", "updateInterval", "experts"))
            if rank > width or actual is not None and experts > len(actual) // 3:
                raise ValueError("Standard Nap declaration exceeds its exact source owner inventory")
            active = level["activeExperts"]
            if (type(active) is not list or not active or active[0] != 0
                    or any(type(slot) is not int or not 0 <= slot < experts for slot in active)
                    or sorted(set(active)) != active):
                raise ValueError("Standard Nap active experts must be a sorted unique subset including persistent base slot zero")
            counters = {key: _integer(level[key], key, 0) for key in ("observedTokens", "lastUpdateTokens", "resetCount")}
            if counters["lastUpdateTokens"] > counters["observedTokens"]:
                raise ValueError("Standard Nap update counter exceeds its observed source tokens")
            temporary = level.get("temporaryExperts", [])
            if (type(temporary) is not list or any(type(slot) is not int or not 1 <= slot < experts for slot in temporary)
                    or temporary != sorted(set(temporary))):
                raise ValueError("Standard Nap temporary ownership has a foreign/base expert")
            for expert in range(experts):
                base = prefix + path + ".nap_levels." + str(index)
                owners = ((base + ".experts." + str(expert) + ".a", rank, width),
                          (base + ".experts." + str(expert) + ".b", width, rank),
                          (base + ".routes." + str(expert), 1, width))
                for name, height, columns in owners:
                    expected.add(name + "._packed_forward_weight")
                    if core_specs is None:
                        continue
                    for suffix, shape, dtype in (("_packed_forward_weight", (height, (columns + 3) // 4), torch.uint8),
                            ("_connection_state", (height, columns), torch.uint8), ("_row_stability", (height,), torch.uint8),
                            ("_packed_forward_scale", (), torch.float32), ("_online_learning_rate", (), torch.float32)):
                        spec = core_specs.get(name + "." + suffix)
                        if spec is None or tuple(spec.shape) != shape or spec.dtype != dtype:
                            raise ValueError("Standard Nap saved contact shape/dtype disagrees with its declared native16 owner")
            levels.append({"rank": rank, "updateInterval": interval, "experts": experts,
                "activeExperts": list(active), **counters,
                **({"temporaryExperts": list(temporary)} if temporary else {})})
        validate_update_intervals(tuple(level["updateInterval"] for level in levels))
        rows.append({"modulePath": path, "width": width, "levels": levels}); previous = path
    if actual is not None and actual != expected:
        raise ValueError("Standard Nap metadata omits or invents saved A/B/route owners")
    return {"format": FORMAT, "version": VERSION, "feedForwards": rows}


def _append_native16(ffn, level_index, interval, rank, *, generator, pager=None, restoring=False):
    """Component constructor; the caller owns the enclosing growth/load transaction."""
    width = _width(ffn)
    _integer(level_index, "level index", 0); _integer(rank, "rank"); _integer(interval, "interval")
    if rank > width or not isinstance(generator, torch.Generator) or generator.device.type != "cpu":
        raise ValueError("Standard Nap growth requires bounded rank and a private CPU constructor generator")
    if any(owner._native_core_pager is not pager for owner in (ffn.up, ffn.down)):
        raise ValueError("Standard Nap cannot replace the original FFN's storage owner")
    levels = _levels(ffn)
    count = 0 if levels is None else len(levels)
    if level_index > count:
        raise ValueError("Standard Nap levels cannot have undeclared gaps")
    if level_index < count:
        level = levels[level_index]
        if (level.rank, level.interval) != (rank, interval):
            raise ValueError("Standard Nap cannot reinterpret an existing receiving level")
    else:
        validate_update_intervals(tuple(item.interval for item in (() if levels is None else levels)) + (interval,))
        level = NapMemoryLevel(width, rank, interval)
    before = generator.get_state()
    old_levels = None if levels is None else dict(levels._modules)
    old_experts, old_routes = dict(level.experts._modules), dict(level.routes._modules)
    old_active = level.active_experts
    try:
        with pager.construction(from_checkpoint=restoring) if pager is not None else nullcontext():
            with native_packed_initialization(generator):
                expert = NapLowRankExpert(width, rank)
                route = PackedAdaptiveBitLinear(width, 1, bias=False)
            if any(type(owner) is not PackedAdaptiveBitLinear for owner in (expert.a, expert.b, route)):
                raise ValueError("Standard Nap construction cannot adopt another native format")
            if not restoring or pager is None:
                expert.b.fill_ternary_(0); route.fill_ternary_(0)
            device = ffn.up._native_compute_device if pager is not None else ffn.up._packed_forward_weight.device
            expert.to(device); route.to(device)
            # Added slow contacts never inherit ordinary fast-learning mode.
            # Only nap_gradient_step's actual selected leaf partition enables
            # their native updates, restoring this frozen state afterwards.
            expert.eval(); route.eval()
            if level_index == count:
                level.train(ffn.training)
            # No global module-registration hooks can substitute learned owners.
            index = str(len(level.experts))
            level.experts._modules[index], level.routes._modules[index] = expert, route
            if old_active is not None:
                level.active_experts = tuple(sorted((*old_active, int(index))))
            if levels is None:
                levels = nn.ModuleList(); ffn._modules["nap_levels"] = levels
            if level_index == count:
                levels._modules[str(level_index)] = level
            _levels(ffn)
            return expert, route, level
    except BaseException:
        generator.set_state(before)
        level.experts._modules.clear(); level.experts._modules.update(old_experts)
        level.routes._modules.clear(); level.routes._modules.update(old_routes)
        level.active_experts = old_active
        if old_levels is None:
            ffn._modules.pop("nap_levels", None)
        else:
            levels._modules.clear(); levels._modules.update(old_levels)
        raise


def restore_standard_nap_memory(decoder, value, *, core_specs, core_pager=None):
    """Construct exactly the declared destination owners, before loading bytes."""
    clean = validate_standard_nap_metadata(value, decoder, core_specs=core_specs)
    targets = _ffns(decoder)
    existing = standard_nap_metadata(decoder)
    requested = {row["modulePath"]: row for row in clean["feedForwards"]}
    for row in (() if existing is None else existing["feedForwards"]):
        target = requested.get(row["modulePath"])
        if target is None or len(row["levels"]) > len(target["levels"]):
            raise ValueError("Standard Nap restore would remove inherited receiving memory")
        for old, new in zip(row["levels"], target["levels"]):
            if old["rank"] != new["rank"] or old["updateInterval"] != new["updateInterval"] or old["experts"] > new["experts"]:
                raise ValueError("Standard Nap restore would reinterpret inherited receiving memory")
    generator = torch.Generator(device="cpu").manual_seed(0)
    for row in clean["feedForwards"]:
        ffn = targets[row["modulePath"]]
        for index, declaration in enumerate(row["levels"]):
            levels = ffn._modules.get("nap_levels")
            have = len(levels[index].experts) if levels is not None and index < len(levels) else 0
            for _ in range(have, declaration["experts"]):
                _append_native16(ffn, index, declaration["updateInterval"], declaration["rank"],
                    generator=generator, pager=core_pager, restoring=True)
            ffn.nap_levels[index].active_experts = tuple(declaration["activeExperts"])
            ffn.nap_levels[index].temporary_experts = tuple(declaration.get("temporaryExperts", ()))
            for key, attribute in (("observedTokens", "observed_tokens"), ("lastUpdateTokens", "last_update_tokens"), ("resetCount", "reset_count")):
                setattr(ffn.nap_levels[index], attribute, declaration[key])
    if standard_nap_metadata(decoder) != clean:
        raise ValueError("Standard Nap restoration did not construct its complete declared layout")
    decoder.__dict__[PRESENT] = True
    if core_pager is not None:
        core_pager.bind_names((("decoder.", decoder),))
    return clean


def prepare_standard_nap_geometry(source, target, *, core_pager, core_specs=None):
    """Retain exact Nap topology/controls in an isolated resized destination.

    The existing geometry migrator copies/validates every learned tensor and
    semantic coordinate afterwards. This constructs only matching native16
    destination owners; it does not copy weights, infer lost capacity, or
    replace the original FFN. The enclosing migration owns rollback/RCC.
    """
    saved = standard_nap_metadata(source)
    if saved is None:
        return None
    targets = _ffns(target)
    rows = []
    for row in saved["feedForwards"]:
        ffn = targets.get(row["modulePath"])
        if ffn is None:
            raise ValueError("Standard geometry removed a Nap receiving FFN")
        width = _width(ffn)
        if any(level["rank"] > width for level in row["levels"]):
            raise ValueError("Standard width cannot discard an existing Nap factor rank")
        rows.append({**row, "width": width})
    changed = {**saved, "feedForwards": rows}
    restore_standard_nap_memory(target, changed, core_specs=None, core_pager=core_pager)
    # Persistent parallel contacts are learned native owners too. Recreate
    # their exact page topology before the migrator compares module/tensor
    # inventories; their bytes/coordinate checks still belong to that copier.
    from .packed_connections import PooledParallelConnections
    specs = core_specs if core_specs is not None else {"decoder." + name: value for name, value in source.state_dict().items()}
    for path, child in tuple(target.named_modules()):
        if ".nap_levels." in path and type(child) is PooledParallelConnections:
            child.prepare_bounded_state_load(specs, "decoder." + path + ".")
    return changed


def _triplet_digest(expert, route):
    digest = hashlib.sha256(json.dumps(["native16-nap-slot-v1", expert.width, expert.rank]).encode())
    for prefix, module in (("expert.", expert), ("route.", route)):
        for name, value in sorted(module.state_dict().items()):
            digest.update(json.dumps([prefix + name, str(value.dtype), list(value.shape)], separators=(",", ":")).encode())
            flat = value.detach().reshape(-1)
            for start in range(0, flat.numel(), 4096):
                digest.update(flat[start:start + 4096].cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


class StandardNapRetirement:
    """Exact replaced slot owners; cleanup never replays learning/reset."""
    def __init__(self, pager, owners):
        self.pager, self.owners = pager, list(owners)

    def close(self):
        while self.owners:
            self.pager.retire(self.owners[0])
            self.owners.pop(0)

    retry_cleanup = close


def _reset_native16(ffn, level_index, expert_index, *, generator, pager=None, activate=False):
    """Replace one quiescent Nap slot with fresh native initialization + zero B.

    Fresh A from the original native initializer (not the historical A) is an
    explicit implementation choice; Sleep does not prescribe its exact draw.
    No model state or global RNG is borrowed as a hidden initialization source.
    """
    width, levels = _width(ffn), _levels(ffn)
    _integer(level_index, "level index", 0); _integer(expert_index, "expert index", 0)
    if expert_index == 0:
        raise ValueError("Standard Nap persistent base slot zero cannot be reset or reused")
    if levels is None or level_index >= len(levels) or expert_index >= len(levels[level_index].experts):
        raise ValueError("Standard Nap reset must name an existing real slot")
    if type(activate) is not bool or not isinstance(generator, torch.Generator) or generator.device.type != "cpu":
        raise ValueError("Standard Nap reset needs an explicit activation choice and private CPU RNG")
    level = levels[level_index]
    old, old_route = level.experts[expert_index], level.routes[expert_index]
    old_active = level.active_indices()
    old_controls = _level_controls(level)
    if old_controls["resetCount"] >= _SAFE:
        raise ValueError("Standard Nap reset counter exceeds exact metadata range")
    owners = tuple(node for root in (old, old_route) for node in root.modules()
        if getattr(node, "_native_core_pager", None) is pager and pager is not None and node in pager._owners)
    if any(node._native_core_pager is not pager for node in (old.a, old.b, old_route)):
        raise ValueError("Standard Nap reset changed its slot's actual pager")
    if pager is not None:
        for node in owners:
            if pager._owners[node].pins:
                raise RuntimeError("Standard Nap reset waits for existing native activity to finish")
            pager.evict(node)
    before, rng = _triplet_digest(old, old_route), generator.get_state().clone()
    try:
        with pager.construction(from_checkpoint=False) if pager is not None else nullcontext():
            with native_packed_initialization(generator):
                expert = NapLowRankExpert(width, level.rank)
                route = PackedAdaptiveBitLinear(width, 1, bias=False)
            if any(type(node) is not PackedAdaptiveBitLinear for node in (expert.a, expert.b, route)):
                raise ValueError("Standard Nap reset cannot substitute a different native format")
            expert.b.fill_ternary_(0); route.fill_ternary_(0)
            device = ffn.up._native_compute_device if pager is not None else ffn.up._packed_forward_weight.device
            expert.to(device); route.to(device); expert.eval(); route.eval()
            after = _triplet_digest(expert, route)
            with pager._lock if pager is not None else nullcontext():
                if (level.experts[expert_index] is not old or level.routes[expert_index] is not old_route
                        or level.active_indices() != old_active
                        or _level_controls(level) != old_controls
                        or pager is not None and any(pager._owners[node].pins for node in owners)):
                    raise RuntimeError("Standard Nap slot changed during reset preparation")
                level.experts._modules[str(expert_index)], level.routes._modules[str(expert_index)] = expert, route
                level.active_experts = tuple(sorted(set(old_active) | {expert_index})) if activate else tuple(index for index in old_active if index != expert_index)
                level.reset_count = old_controls["resetCount"] + 1
                if pager is not None:
                    # Slot identity/path is unchanged, including if old-page
                    # retirement later requires an explicit retry.
                    for fresh, previous in ((expert.a, old.a), (expert.b, old.b), (route, old_route)):
                        pager._owners[fresh].name = pager._owners[previous].name
    except BaseException:
        generator.set_state(rng)
        raise
    record = {"format": "omni-standard-nap-reset", "version": 1, "level": level_index, "expert": expert_index,
        "active": activate, "constructor": "fresh-original-native16-distribution-zero-B-and-route",
        "constructorRngBeforeSha256": hashlib.sha256(rng.numpy().tobytes()).hexdigest(),
        "constructorRngAfterSha256": hashlib.sha256(generator.get_state().numpy().tobytes()).hexdigest(),
        "stateBeforeSha256": before, "stateAfterSha256": after, "fpWeightMaster": False}
    record["resetCount"] = level.reset_count
    record["temporaryExpert"] = expert_index in level.temporary_indices()
    result = {"a": expert.a, "b": expert.b, "route": route, "expert": expert, "level": level, "feedForward": ffn, "record": record}
    if pager is not None:
        retirement = StandardNapRetirement(pager, owners)
        try: retirement.close()
        except BaseException as error:
            error.retirement_owner = retirement
            error.napResetCommitted, error.nap_receipt = True, result
            raise
    return result


def reset_standard_nap_expert(brain, decoder, feed_forward_index, level_index, expert_index, generator, *, activate=False):
    from .architecture_migration import assert_architecture_quiescent
    from .model import OmniDecoder
    if type(decoder) is not OmniDecoder or not any(owner is decoder for owner in brain.decoder.modules()):
        raise ValueError("Standard Nap reset requires the brain's actual existing decoder")
    _integer(expert_index, "expert index", 0)
    if expert_index == 0:
        raise ValueError("Standard Nap persistent base slot zero cannot be reset or reused")
    _integer(feed_forward_index, "FFN index", 0)
    if feed_forward_index >= len(decoder.blocks): raise ValueError("Standard Nap FFN index is invalid")
    ffn = decoder.blocks[feed_forward_index].feed_forward
    levels = _levels(ffn)
    _integer(level_index, "level index", 0)
    if levels is None or level_index >= len(levels): raise ValueError("Standard Nap reset level is invalid")
    assert_architecture_quiescent(brain)
    width, rank = _width(ffn), levels[level_index].rank
    shapes = ((rank, width), (width, rank), (1, width))
    scratch = 65536 + sum(min(64, rows) * columns * 16 for rows, columns in shapes)
    storage = sum(rows * ((columns + 3) // 4) + rows * columns + rows + 16 for rows, columns in shapes)
    if not brain._allow_substrate_growth(storage + scratch):
        from .offload import NeuralStateResourcePause
        raise NeuralStateResourcePause("Standard Nap reset waits for its existing RCC allocation",
            {"paused": True, "recoverable": True, "sourcePreserved": True, "operation": "nap-native16-reset"})
    with brain.resource_policy.reserve_ram(scratch, "Standard Nap reset native constructor scratch"):
        result = _reset_native16(ffn, level_index, expert_index, generator=generator, pager=brain.core_pager, activate=activate)
    brain.core_pager.bind_names((("decoder.", brain.decoder),))
    brain._configure_packed_stability(); brain._replace_optimizer(); brain._sync_stability_state()
    return result


def grow_standard_nap_expert(brain, decoder, feed_forward_index, level_index, interval, rank, generator):
    """Append native memory to an actual owned decoder under its existing RCC."""
    from .model import OmniDecoder
    from .architecture_migration import assert_architecture_quiescent
    if type(decoder) is not OmniDecoder or not isinstance(brain.decoder, nn.Module):
        raise ValueError("Standard Nap growth needs its actual existing decoder")
    paths = [path for path, owner in brain.decoder.named_modules() if owner is decoder]
    if len(paths) != 1 or getattr(decoder, "_ultra_native_owner_registry", None) is not None:
        raise ValueError("Standard Nap growth cannot adopt a foreign decoder")
    _integer(feed_forward_index, "FFN index", 0)
    if feed_forward_index >= len(decoder.blocks):
        raise ValueError("Standard Nap FFN index is outside the actual decoder")
    ffn = decoder.blocks[feed_forward_index].feed_forward
    width = _width(ffn); _integer(rank, "rank")
    if rank > width: raise ValueError("Standard Nap rank exceeds its actual FFN width")
    _integer(level_index, "level index", 0)
    levels = _levels(ffn)
    if levels is not None and level_index < len(levels):
        level = levels[level_index]
        if (level.rank, level.interval) != (rank, interval):
            raise ValueError("Standard Nap growth cannot reinterpret an existing memory level")
        inactive = [index for index in level.temporary_indices()
            if index not in level.active_indices() and level.reset_count > 0]
        if inactive:
            result = reset_standard_nap_expert(brain, decoder, feed_forward_index, level_index, inactive[0], generator, activate=True)
            result["record"]["reusedSlot"] = True
            return result
    assert_architecture_quiescent(brain)
    pager = brain.core_pager
    if decoder.native_core_pager is not pager:
        raise ValueError("Standard Nap growth lost the brain's existing storage owner")
    shapes = ((rank, width), (width, rank), (1, width))
    storage = sum(rows * ((columns + 3) // 4) + rows * columns + rows + 16 for rows, columns in shapes)
    scratch = 65536 + sum(min(64, rows) * columns * 16 for rows, columns in shapes)
    if not brain._allow_substrate_growth(storage + scratch):
        from .offload import NeuralStateResourcePause
        raise NeuralStateResourcePause("Standard Nap growth waits for the existing RCC allocation",
            {"paused": True, "recoverable": True, "sourcePreserved": True, "operation": "nap-native16-growth"})
    with brain.resource_policy.reserve_ram(scratch, "Standard Nap native16 construction scratch"):
        if not any(owner is decoder for owner in brain.decoder.modules()) or decoder.blocks[feed_forward_index].feed_forward is not ffn:
            raise ValueError("Standard Nap source changed during resource admission")
        expert, route, level = _append_native16(ffn, level_index, interval, rank, generator=generator, pager=pager)
    decoder.__dict__[PRESENT] = True; brain.decoder.__dict__[PRESENT] = True
    pager.bind_names((("decoder.", brain.decoder),))
    brain._configure_packed_stability()
    brain._replace_optimizer(); brain._sync_stability_state()
    path = (paths[0] + "." if paths[0] else "") + "blocks." + str(feed_forward_index) + ".feed_forward"
    record = {"format": "omni-standard-nap-growth", "version": 1, "modulePath": path,
        "level": level_index, "expert": len(level.experts) - 1, "rank": rank, "updateInterval": interval,
        "logicalParameters": sum(owner.logical_ternary_parameter_count for owner in (expert.a, expert.b, route)),
        "packedStateBytes": sum(value.numel() * value.element_size() for owner in (expert.a, expert.b, route)
            for value in owner.state_dict().values()), "fpWeightMaster": False}
    return {"a": expert.a, "b": expert.b, "route": route, "expert": expert, "level": level, "feedForward": ffn, "record": record}


__all__ = ["FORMAT", "VERSION", "PRESENT", "standard_nap_metadata", "validate_standard_nap_metadata",
    "restore_standard_nap_memory", "grow_standard_nap_expert", "reset_standard_nap_expert"]
