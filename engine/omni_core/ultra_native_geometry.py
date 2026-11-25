"""Actual native geometry chronology through the verified Complete boundary.

Construction descriptors remain immutable birth provenance.  A typed journal
replays the real expert/depth/router/width order before learned bytes restore;
final counts or UI geometry never substitute for that order.
"""
from __future__ import annotations

from contextlib import nullcontext

import torch

from . import ultra_geometry_journal as journal
from .ultra_native_factory import UltraRegistryDomain, REGISTRY_DOMAIN


class UltraNativeGeometryError(ValueError): pass


def _domain(brain):
    domain = brain.router.__dict__.get(REGISTRY_DOMAIN)
    if type(domain) is not UltraRegistryDomain:
        raise UltraNativeGeometryError("native geometry requires its exact local learned-owner domain")
    return domain


def _geometry(config): return journal.geometry({name: getattr(config, name) for name in journal.GEOMETRY_FIELDS}, scope="bridge")


def _parents(brain):
    from .connected_regions import ConnectedOmniDecoder
    return tuple(region.config.d_model for region in brain.decoder.regions) if type(brain.decoder) is ConnectedOmniDecoder else ()


def _history(domain):
    events = domain._geometry_history
    journal.history_reserve(events)
    if tuple(event.record for event in events if event.kind in ("expert", "depth", "nap-expert")) != domain._growth_history:
        raise UltraNativeGeometryError("native geometry lost its exact expert/depth chronology")
    if tuple(event.record for event in events if event.kind == "router") != domain._router_geometry_history:
        raise UltraNativeGeometryError("native geometry lost its exact router chronology")
    return events


def geometry_timeline_signature(brain):
    """Callback-free primitive source frontier for the Complete final CAS."""
    domain = _domain(brain)
    events = _history(domain)
    history = journal.history_signature(events)
    # Untouched old checkpoints need no new configuration read or geometry
    # reinterpretation. Exact view/router guards already cover that boundary.
    if not any(event.kind == "width" for event in events): return id(domain), history
    return (id(domain), history, _geometry(brain.config), _parents(brain))


def capture_geometry_timeline(brain):
    domain = _domain(brain)
    if not (domain._execution_gate.owns("snapshot") or domain._execution_gate.owns("slow")):
        raise UltraNativeGeometryError("geometry capture needs its actual held complete snapshot/slow writer")
    events = _history(domain)
    widths = tuple(event.record for event in events if event.kind == "width")
    if not widths: return None
    scope, parent_widths = widths[0].scope, _parents(brain)
    if (scope == "single") != (not parent_widths):
        raise UltraNativeGeometryError("geometry chronology has another actual single/connected scope")
    before = geometry_timeline_signature(brain)
    reserve = 65536 + journal.history_reserve(events) * 4
    lease = domain.resources.acquire(reserve, "Ultra closed chronological native geometry capture")
    try:
        growths = tuple(event.record for event in events if event.kind in ("expert", "depth", "nap-expert"))
        routers = tuple(event.record for event in events if event.kind == "router")
        from .ultra_native_router_geometry import _actual
        _source, _router_history, n, _d, ends = _actual(brain.router)
        result = {"format": journal.FORMAT, "version": journal.VERSION,
            "domainOwner": domain.lifetime._receipt["owner"], "scope": scope, "targetPath": widths[0].target,
            "birthGeometry": journal.geometry_dict(widths[0].before), "currentGeometry": journal.geometry_dict(_geometry(brain.config)),
            "baseExperts": growths[0].experts_before if growths else len(brain.decoder.experts) if scope == "single" else 0,
            "baseDepth": growths[0].depth_before if growths else len(brain.decoder.blocks) if scope == "single" else 0,
            "baseRouterNeurons": routers[0].before if routers else n,
            "baseRegionEnds": list(routers[0].before_ends if routers else ends),
            "birthParentWidths": list(widths[0].parent_before), "currentParentWidths": list(parent_widths),
            "events": [journal.encode_event(event, ordinal) for ordinal, event in enumerate(events)]}
        result["sha256"] = journal.digest(result)
        journal.validate_timeline(result)
        if geometry_timeline_signature(brain) != before:
            raise UltraNativeGeometryError("native geometry changed during its chronological capture admission")
        return result
    finally:
        domain._retired.append((lease, None, reserve)); domain._cleanup(committed=False)


def width_constructor_config(body):
    """Validated birth config only; never weaken ordinary descriptor checks.

    The caller has already authenticated the Complete parent.  No bytes or
    owner IDs are changed and no learned model is reconstructed here.
    """
    if type(body) is not dict or type(body.get("config")) is not dict:
        raise UltraNativeGeometryError("native geometry constructor needs exact Complete metadata")
    value = body.get("ultra_geometry_timeline")
    if value is None: return body["config"]
    journal.validate_timeline(value)
    config = body["config"]
    if (config.get("hardware_tier") != "ultra-workstation" or
            journal.geometry({key: config.get(key) for key in journal.GEOMETRY_FIELDS}, scope=value["scope"]) !=
                journal.geometry(value["currentGeometry"], scope=value["scope"]) or
            (value["scope"] == "bridge") != (body.get("ultra_connected") is not None)):
        raise UltraNativeGeometryError("native timeline does not bind its actual saved config/scope")
    from .ultra_native_architecture import validate_ultra_native_architecture
    try:
        descriptor = validate_ultra_native_architecture(config.get("native_architecture"))
    except (TypeError, ValueError) as error:
        raise UltraNativeGeometryError("native timeline needs its immutable validated construction descriptor") from error
    shape = descriptor["shape"]
    birth = value["birthGeometry"]
    # Both descriptor3 and descriptor4 name the shared receiving/idea axis
    # dModel.  ideaDimensions belongs to descriptor4's bridge inventory, not
    # its native shape; inventing that shape field refuses authentic parents.
    if (tuple(shape[key] for key in ("dModel", "feedForward", "nHeads", "dModel")) !=
            tuple(birth[key] for key in journal.GEOMETRY_FIELDS)):
        raise UltraNativeGeometryError("native timeline birth differs from immutable construction provenance")
    result = dict(config); result.update(birth)
    return result


def _decoded(value, domain):
    journal.validate_timeline(value)
    reserve = 65536 + sum(16384 + len(journal.canonical(item)) * 8 for item in value["events"])
    lease = domain.resources.acquire(reserve, "Ultra exact mixed geometry reconstruction and private RNG validation")
    try:
        events = tuple(journal.decode_event(item, ordinal) for ordinal, item in enumerate(value["events"]))
        check = torch.Generator(device="cpu")
        for event in events:
            record = event.record
            states = (record.rng_before, record.rng_after)
            if event.kind in ("expert", "depth", "nap-expert"): states += (record.rng_construction,)
            for state in states: check.set_state(torch.frombuffer(bytearray(state), dtype=torch.uint8))
        return events, lease, reserve
    except BaseException:
        domain._retired.append((lease, None, reserve)); domain._cleanup(committed=False)
        raise


def _replay(brain, root, value, domain, events, *, restore_plan, require, bridge=False):
    from .ultra_native_growth import _GrowthReplay, grow_ultra_expert, grow_ultra_depth, grow_ultra_nap_expert, _path
    from .ultra_native_router_geometry import _grow_owned_router
    from .ultra_native_width import _apply_owned_width
    from .ultra_native_width_layout import plan_single_width, plan_bridge_width
    if (domain._geometry_history or domain._growth_history or domain._router_geometry_history or domain._growth_counter
            or value["domainOwner"] != domain.lifetime._receipt["owner"]):
        raise UltraNativeGeometryError("mixed replay requires the exact fresh unpublished domain")
    if not bridge and value["targetPath"] != _path(domain, brain.decoder):
        raise UltraNativeGeometryError("mixed replay has a different actual decoder path")
    if _geometry(brain.config) != journal.geometry(value["birthGeometry"], scope=value["scope"]):
        raise UltraNativeGeometryError("mixed replay did not start from its actual birth geometry")
    from .ultra_native_router_geometry import _actual
    _original_domain, _routers, neurons, _width, ends = _actual(brain.router)
    if (neurons, ends) != (value["baseRouterNeurons"], tuple(value["baseRegionEnds"])):
        raise UltraNativeGeometryError("mixed replay has another actual birth router frontier")
    if not bridge and (len(brain.decoder.experts), len(brain.decoder.blocks)) != (value["baseExperts"], value["baseDepth"]):
        raise UltraNativeGeometryError("mixed replay has another actual birth expert/depth frontier")
    # A one-parent bridge has genuinely empty exchange containers. They are
    # not independent learned closures; inspect the exact whole factory-owned
    # neural component instead. Its typed wrapper preserves the original
    # domain/owners without including the separately fenced plain memory.
    if bridge:
        from .ultra_native_neural_state import component_neural_root
        roots = (component_neural_root(domain.lifetime),)
    else:
        roots = tuple(brain._trainable_modules())
    with domain.quiescent_growth():
        for event in events:
            require()
            if event.kind in ("expert", "depth", "nap-expert"):
                replay = _GrowthReplay(restore_plan, brain.decoder, event.record)
                if event.kind == "expert": grow_ultra_expert(brain.decoder, _restore=replay)
                elif event.kind == "depth": grow_ultra_depth(brain.decoder, event.record.count, _restore=replay)
                else:
                    ffn, level, interval, rank, _expert = event.record.nap_memory
                    grow_ultra_nap_expert(brain.decoder, ffn, level, interval=interval, rank=rank, _restore=replay)
            elif event.kind == "router":
                record = event.record
                _grow_owned_router(brain.router, roots, record.after - record.before,
                    region_sizes=record.region_sizes, replay=record)
            else:
                record = event.record
                plan = (plan_bridge_width(root, journal.geometry_dict(record.before), journal.geometry_dict(record.after),
                    record.parent_before, record.parent_after, parent_segments=record.parent_segments) if bridge else
                    plan_single_width(root, journal.geometry_dict(record.after)))
                _apply_owned_width(brain, ((domain, plan),), roots=roots,
                    parent_axes={id(domain): (record.parent_before, record.parent_after)},
                    parent_coordinates={id(domain): record.parent_segments} if record.parent_segments else None,
                    replay_records={id(domain): record}, activity=False)
    require()
    if (journal.history_signature(domain._geometry_history) != journal.history_signature(events) or
            _geometry(brain.config) != journal.geometry(value["currentGeometry"], scope=value["scope"])):
        raise UltraNativeGeometryError("mixed reconstruction did not reach its exact recorded construction frontier")


def restore_geometry_timeline(brain, value, *, restore_plan):
    from .ultra_private_restore import UltraCompleteRestorePlan
    if type(restore_plan) is not UltraCompleteRestorePlan:
        raise UltraNativeGeometryError("single mixed replay needs its exact verified Complete restore plan")
    domain = _domain(brain)
    require = lambda: restore_plan.require_geometry_restore(brain, domain)
    require()
    if value is None or value.get("scope") != "single": raise UltraNativeGeometryError("single mixed replay has no actual timeline")
    events, lease, reserve = _decoded(value, domain)
    try:
        _replay(brain, domain.root, value, domain, events, restore_plan=restore_plan, require=require)
        restore_plan.mark_geometry_restored(brain, domain)
        return {"chronologicalGeometryEntriesRestored": len(events), "exactConstructionOrder": True,
            "learnedNeuralStateRestored": False, "sourceLearningReplayed": False, "birthDescriptorPreserved": True}
    finally:
        domain._retired.append((lease, None, reserve)); domain._cleanup(committed=False)


def restore_bridge_geometry_timeline(brain, root, config, value, *, restore_plan, backend, result, parents):
    """Replay only the real birth bridge before any Composite views publish."""
    from .ultra_connected_restore import UltraConnectedRestorePlan
    from types import SimpleNamespace
    if type(restore_plan) is not UltraConnectedRestorePlan:
        raise UltraNativeGeometryError("bridge mixed replay needs its exact connected Complete plan")
    domain = result.registry_domain
    require = lambda: restore_plan.require_bridge_geometry_restore(brain, parents, backend, result)
    require()
    if value is None or value.get("scope") != "bridge": raise UltraNativeGeometryError("bridge replay has no actual mixed timeline")
    facade = SimpleNamespace(config=config, router=root.router)
    events, lease, reserve = _decoded(value, domain)
    try:
        for event in events:
            if event.kind == "width": validate_parent_coordinate_history(event.record, parents)
        _replay(facade, root, value, domain, events, restore_plan=restore_plan, require=require, bridge=True)
        restore_plan.mark_bridge_geometry_restored(brain, parents, backend, result)
        return {"chronologicalGeometryEntriesRestored": len(events), "bridgeOnlyReplay": True,
            "currentParentsUnchanged": True, "learnedNeuralStateRestored": False}
    finally:
        domain._retired.append((lease, None, reserve)); domain._cleanup(committed=False)


def validate_parent_coordinate_history(record, parents):
    """Bind bridge embeddings to actual restored CURRENT parent journals."""
    from .ultra_connected_native import UltraNativeParent, UltraNativeConnectedForest
    from .ultra_native_factory import UltraNativeFactoryResult
    parents = tuple(parents)
    journal.validate_width(record)
    if (record.scope != "bridge" or len(parents) != len(record.parent_before)
            or any(type(parent) is not UltraNativeParent for parent in parents)):
        raise UltraNativeGeometryError("bridge coordinates require their exact ordered original parents")
    maps, _segments = journal.parent_axis_embeddings(record.parent_before, record.parent_after, record.parent_segments)
    for parent, before, after, mapping in zip(parents, record.parent_before, record.parent_after, maps):
        result = parent.component.result
        if type(result) not in (UltraNativeFactoryResult, UltraNativeConnectedForest):
            raise UltraNativeGeometryError("bridge coordinate proof lost an actual native parent lifetime")
        domain = result.bridge_result.registry_domain if type(result) is UltraNativeConnectedForest else result.registry_domain
        records = tuple(event.record for event in _history(domain) if event.kind == "width")
        expected = journal.width_embedding(records, parent.config.d_model, before, after)
        if journal.canonical_axis_embedding(before, after, mapping) != expected:
            raise UltraNativeGeometryError("bridge coordinates differ from actual retained parent width history")
    return True


def install_restored_history_geometry(brain, metadata, *, restore_plan):
    """Only after the real raw SQL restore, before the unpublished host exits."""
    from .ultra_private_restore import UltraCompleteRestorePlan
    from .ultra_connected_restore import UltraConnectedRestorePlan
    from .ultra_history_geometry import issue_history_geometry, ATTRIBUTE
    if (type(restore_plan) not in (UltraCompleteRestorePlan, UltraConnectedRestorePlan)
            or not restore_plan._geometry_restored or restore_plan.brain is not brain):
        raise UltraNativeGeometryError("historical coordinates need actual mixed Complete replay custody")
    restore_plan._require_live(restore_plan.host)
    value = journal.validate_timeline(metadata["ultra_geometry_timeline"])
    domain = _domain(brain)
    events = _history(domain)
    if (journal.history_signature(events) != journal.history_signature(tuple(journal.decode_event(raw, ordinal)
            for ordinal, raw in enumerate(value["events"]))) or _geometry(brain.config) != journal.geometry(value["currentGeometry"], scope=value["scope"])):
        raise UltraNativeGeometryError("restored row mapping differs from its actual authenticated construction history")
    records, stages = tuple(event.record for event in events if event.kind == "width"), []
    try:
        for name in ("replay", "paged_working_memory"):
            owner = getattr(brain, name)
            if owner.__dict__.get(ATTRIBUTE) is not None:
                raise UltraNativeGeometryError("raw SQL restore already has a coordinate adapter")
            mapper = issue_history_geometry(owner, records, domain.resources)
            stages.append((owner, mapper))
        restore_plan._require_live(restore_plan.host)
        parent = domain.lifetime
        retained = parent._metadata_leases + tuple(mapper for _owner, mapper in stages)
        size = parent._metadata_bytes + sum(mapper.required_bytes for _owner, mapper in stages)
        for owner, mapper in stages: owner.__dict__[ATTRIBUTE] = mapper
        parent._metadata_leases, parent._metadata_bytes = retained, size
    except BaseException:
        for _owner, mapper in stages:
            try: mapper.close()
            except BaseException as error: error.retirement_owner = mapper; raise
        raise
    return {"historicalRowsUnchanged": True, "actualStoreTypesPreserved": True, "coordinateChronologyValidated": True}


__all__ = ["UltraNativeGeometryError", "capture_geometry_timeline", "geometry_timeline_signature",
    "width_constructor_config", "restore_geometry_timeline", "restore_bridge_geometry_timeline", "validate_parent_coordinate_history", "install_restored_history_geometry"]
