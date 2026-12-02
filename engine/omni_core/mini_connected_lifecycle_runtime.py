"""Mount original local lifecycle owners with the same selected Mini Root."""
from __future__ import annotations

from contextlib import closing
from hashlib import sha256
import math

from .mini_connected_layout import mini_connected_selector_sources
from .unlearning_fence import read_source_fence


_LIVE = "_mini_connected_regional_lifecycles"


def lifecycle_scope_id(source_id, root_sha256):
    # A local afterimage ID belongs to exactly this original leaf, even
    # when another leaf used the same ID or the group is merged again.
    return sha256(b"omni-mini-regional-lifecycle-v1\0" + source_id.encode("ascii") + b"\0" + root_sha256.encode("ascii")).hexdigest()


def _expected_scopes(descriptor):
    from .mini_connected_lifecycle_store import LifecycleScope

    return tuple(LifecycleScope(row["sourceId"], row["rootSha256"], row["dModel"]) for row in descriptor["regions"])


def _scope_bindings(activity, states):
    bindings = {lifecycle_scope_id(scope.source_id, scope.root_sha256): (state.afterimage_items, state.cycle)
        for scope, state in states.items()}
    if len(bindings) != len(states) or any(
            "lifecycleScope" in span and span["lifecycleScope"] not in bindings for span in activity.spans):
        raise ValueError("Connected Mini dialogue lost its original regional lifecycle owner")
    return bindings


def require_regional_lifecycle_sources(brain, descriptor):
    root = brain._mini_connected_mount.checkpoint.selected_root
    if descriptor["graphId"] != brain.brain_id or descriptor["sha256"] != root["architectureSha256"]:
        raise ValueError("Connected Mini lifecycle lost its original selected architecture")
    policy = brain.resource_policy
    if (read_source_fence(brain.brain_id, policy=policy, marker=root.get("unlearningSourceFence")) is not None
            or any(read_source_fence(owner, policy=policy) is not None for owner in _source_ids(descriptor))):
        raise ValueError("Connected Mini regional lifecycle requires grouped source exclusions")


def _source_ids(descriptor):
    return tuple(sorted({row["sourceId"] for row in descriptor["regions"]} |
        {row["sourceGraphId"] for row in mini_connected_selector_sources(descriptor)}))


def regional_lifecycles_for_dialogue(brain, activity):
    states = getattr(brain, _LIVE, {})
    if states or any("lifecycleScope" in span for span in activity.spans):
        require_regional_lifecycle_sources(brain, brain._mini_connected_cortex._descriptor)
        return _scope_bindings(activity, states)
    return None


def restore_regional_lifecycles(brain, stores, descriptor, *, cancelled=None):
    from .mini_connected_controller_state import _require_controller
    from .mini_connected_lifecycle_store import read_regional_lifecycles

    mount = _require_controller(brain, stores)
    if hasattr(brain, _LIVE):
        raise ValueError("Connected Mini regional lifecycle may only attach once")
    with closing(stores.paged_working_memory._connect()) as db:
        states = read_regional_lifecycles(db, _expected_scopes(descriptor), policy=stores.policy,
            extent=mount.checkpoint.selected_root["applicationState"]["working"]["bytes"], cancelled=cancelled)
    _scope_bindings(brain.recent_token_activity, states)
    if states:
        require_regional_lifecycle_sources(brain, descriptor)
        setattr(brain, _LIVE, states)
        brain._mini_connected_working_origin_ids = _source_ids(descriptor)


def stage_regional_lifecycles(brain, stores, *, cancelled=None):
    from .mini_connected_lifecycle_store import write_regional_lifecycles

    states = getattr(brain, _LIVE, {})
    regional_lifecycles_for_dialogue(brain, brain.recent_token_activity)
    if states:
        descriptor = brain._mini_connected_cortex._descriptor
        if not states.keys() <= set(_expected_scopes(descriptor)):
            raise ValueError("Connected Mini lifecycle no longer belongs to its original region")
        write_regional_lifecycles(stores.paged_working_memory, states, cancelled=cancelled)


def retire_regional_lifecycles(brain, stores, *, cancelled=None):
    from .mini_connected_lifecycle_store import write_regional_lifecycles

    states = getattr(brain, _LIVE, {})
    if not states:
        return 0, 0
    afterimages = sum(len(lifecycle.afterimage_items) for lifecycle in states.values())
    focus = sum(len(lifecycle.active_focus) for lifecycle in states.values())
    write_regional_lifecycles(stores.paged_working_memory, {}, cancelled=cancelled)
    delattr(brain, _LIVE)
    return afterimages, focus


def settle_regional_text_admissions(brain, admitted, experience, *, cancelled=None):
    return settle_regional_admissions(brain, admitted, experience, source="conversation", importance=.7, cancelled=cancelled)


def settle_regional_admissions(brain, admitted, experience, *, source, importance, resting=False, sensory=False, cancelled=None):
    """Apply the original lifecycle law to verified same-owner observations or rest."""
    import torch

    states = getattr(brain, _LIVE, {})
    if not states or not admitted:
        return ()
    if (type(source) is not str or not 0 < len(source) <= 96 or not source.isascii()
            or not source.replace("-", "").isalnum() or type(importance) not in (int, float) or not 0. <= importance <= 1.
            or type(resting) is not bool or type(sensory) is not bool or resting != (source == "rest") or resting and sensory):
        raise ValueError("Connected Mini regional lifecycle needs its admitted input or rest provenance")
    mount, cortex = brain._mini_connected_mount, brain._mini_connected_cortex
    mount.require_owner()
    if mount.retiring:
        raise ValueError("Connected Mini regional lifecycle owner is retiring")
    descriptor = cortex._descriptor
    require_regional_lifecycle_sources(brain, descriptor)
    expected = _expected_scopes(descriptor)
    regions, memories = tuple(cortex._require()), tuple(brain.memory.iter_memories())
    widths = tuple(cortex.widths)
    if (len(regions) != len(memories) or len(regions) != len(expected) or widths != tuple(scope.width for scope in expected)
            or not states.keys() <= set(expected) or type(admitted) is not tuple):
        raise ValueError("Connected Mini lifecycle lost its original regional learning owners")
    owners = {}
    for index, (region, (region_id, memory), scope) in enumerate(zip(regions, memories, expected, strict=True)):
        if region_id != region.identity.region_id or region_id in owners:
            raise ValueError("Connected Mini lifecycle needs unique admitted regional memory")
        owners[region_id] = (index, region, memory, scope)
    vector = experience["idea"]
    spiking = experience["spiking"]
    loss = None if sensory else float(experience["training"]["loss"])
    if (not isinstance(vector, torch.Tensor) or vector.shape != (1, sum(widths)) or vector.device.type != "cpu"
            or vector.dtype is not torch.float32 or (loss is not None and (not math.isfinite(loss) or loss < 0))):
        raise ValueError("Connected Mini regional lifecycle needs the actual measured new input activity")
    if brain.config.spiking_dynamics:
        measured = spiking.get("regions")
        if type(measured) is not tuple or tuple(row["regionId"] for row in measured) != tuple(owners):
            raise ValueError("Connected Mini lifecycle input did not measure each original regional router")
        spikes = {row["regionId"]: float(row["spike_rate"]) for row in measured}
        if any(not math.isfinite(value) or not 0. <= value <= 1. for value in spikes.values()):
            raise ValueError("Connected Mini lifecycle input spike activity is invalid")
    else:
        spikes = dict.fromkeys(owners, 0.)
    prediction = None if loss is None else 1. - math.exp(-loss)
    plan, seen = [], set()
    for effect in admitted:
        region_id, assembly = effect.get("regionId"), effect.get("assembly_id")
        if region_id in seen or region_id not in owners or type(assembly) is not str:
            raise ValueError("Connected Mini lifecycle cannot replay or borrow a different regional effect")
        seen.add(region_id)
        index, region, memory, scope = owners[region_id]
        prefix, separator, local = assembly.partition("/")
        if not separator or prefix != region_id or effect.get("sourceParentId") != scope.source_id or local not in memory.assembly_by_id:
            raise ValueError("Connected Mini lifecycle needs its actual admitted assembly")
        if scope in states:
            novelty = float(effect["novelty"])
            if not math.isfinite(novelty):
                raise ValueError("Connected Mini lifecycle input novelty is not finite")
            plan.append((index, region, memory, scope, local, novelty, spikes[region_id]))
    if not plan:
        return ()

    def check():
        if cancelled is not None and cancelled():
            raise InterruptedError("Connected Mini regional lifecycle stopped before selection")
        require_regional_lifecycle_sources(brain, descriptor)

    results = []
    advanced_scopes = set()
    try:
        with brain.resource_policy.reserve_ram(131072 + 32 * sum(widths), "Connected Mini regional input lifecycle"), torch.no_grad():
            if not bool(torch.isfinite(vector).all()):
                raise ValueError("Connected Mini regional lifecycle input activity is not finite")
            pieces = vector.split(widths, dim=-1)
            for index, region, memory, scope, local, novelty, spike in plan:
                check()
                state = states[scope]
                salience = max(0., min(1., .4 * novelty + .35 * importance + .25 * spike))
                with memory.learning():
                    result = state.settle(memory=memory, router=region.router, vector=pieces[index], assembly_id=local,
                        source=source, salience=salience, novelty=novelty, prediction_error=novelty if sensory else prediction,
                        importance=importance, spike_rate=spike, forgetting_rate=region.config.forgetting_rate,
                        long_term_threshold=region.config.long_term_threshold, resting=resting)
                recurring = result.get("recurringAssemblyId")
                if recurring:
                    for item, afterimage in zip(state.afterimage_items, state.afterimage_vectors, strict=True):
                        if item["assemblyId"] == recurring:
                            item["lastActiveCycle"] = state.cycle
                            projected = torch.zeros(sum(widths), dtype=torch.float32)
                            offset = sum(widths[:index])
                            projected[offset:offset + scope.width].view(torch.int32).copy_(afterimage.reshape(-1).view(torch.int32))
                            brain._append_working_memory(projected, assembly_id=f"{region.identity.region_id}/{recurring}",
                                source="unfinished-memory", salience=max(.35, float(item["salience"])),
                                _regional_scope={"firstRegion": index, "regionCount": 1, "sourceGraphId": scope.source_id,
                                    "sourceRootSha256": scope.root_sha256})
                            break
                results.append({"regionId": region.identity.region_id, "cycle": state.cycle})
                advanced_scopes.add(lifecycle_scope_id(scope.source_id, scope.root_sha256))
            check()
            # Rest and background observations don't replace a region's
            # newest dialogue turn, even when they advance its actual clock.
            if source in ("conversation", "conversation-audio"):
                brain._recent_token_activity().supersede_lifecycle_scopes(advanced_scopes)
            brain._cool_recent_dialogue()
            check()
    except BaseException:
        # An earlier original region may already have settled. Never retry
        # it in this warm mount after any partial or unselected update.
        mount.retiring = True
        raise
    return tuple(results)
