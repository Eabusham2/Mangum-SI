"""Atomic native router/region growth for isolated Ultra evolution.

The original architecture descriptor remains construction provenance. The
closed geometry journal reconstructs the actual wider router before native
neural restoration. No legacy16 Tensor aliases or full floating weight copy
are used. All owner/view identities and independently learned contacts stay
the same; newly appended output coordinates are exactzero.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager, nullcontext
import threading

import torch

from .spiking import AssociativeSpikingRouter, LIFPopulation
from .ultra_torch import UltraPackedLinear
from .ultra_spiking import UltraSTDPSynapses
from .ultra_native_factory import UltraRegistryDomain, REGISTRY_DOMAIN
from .ultra_native_checkpoint import _SWAP_FIELDS
from . import ultra_native_neural_state as neural
from .ultra_projection_geometry import prepare_projection_prefix, _Retirement, _cancel
from .ultra_recurrence_geometry import prepare_recurrence_prefix
from .ultra_router_geometry_journal import (FORMAT, VERSION, RouterGeometryRecord,
    record_reserve, record_ends, encode_record, decode_record, validate_record, validate_router_geometry)

_RECURRENT_FIELDS = neural._RECURRENT_FIELDS + ("pre_neurons", "post_neurons")
_MAX = (1 << 63) - 1


class UltraRouterGeometryError(ValueError): pass


class _GeometryRetirement:
    def __init__(self, values): self.retirement = _Retirement(values)
    def release(self): self.retirement.close()


def _domain(router):
    domain = router.__dict__.get(REGISTRY_DOMAIN)
    if (type(router) is not AssociativeSpikingRouter or type(domain) is not UltraRegistryDomain
            or type(router.population) is not LIFPopulation or type(router.synapses) is not UltraSTDPSynapses
            or type(router.input_projection) is not UltraPackedLinear or type(router.output_projection) is not UltraPackedLinear
            or router.synapses not in domain.lifetime.recurrence_owners
            or any(view.owner not in domain.lifetime.owners for view in (router.input_projection, router.output_projection))):
        raise UltraRouterGeometryError("router geometry needs exact same-domain native packed26 owners")
    return domain


def _paths(domain, router):
    paths = tuple(path for path, module in domain.root.named_modules(remove_duplicate=False) if module is router)
    if not paths: raise UltraRouterGeometryError("router is not an actual descendant of its owned domain")
    return paths


def _history(domain):
    history = domain._router_geometry_history
    if type(history) is not tuple: raise UltraRouterGeometryError("router geometry history is not immutable")
    for ordinal, record in enumerate(history):
        validate_record(record)
        if record.ordinal != ordinal: raise UltraRouterGeometryError("router geometry construction order changed")
        if ordinal and (record.before, record.before_ends) != (history[ordinal - 1].after, record_ends(history[ordinal - 1])):
            raise UltraRouterGeometryError("router geometry construction frontier is discontinuous")
    return history


def _history_signature(domain):
    # Frozen dataclasses are not a sandbox against raw __dict__ writes.
    # Preserve independent immutable field values for source/CAS comparison.
    return tuple((item.ordinal, item.before, item.after, tuple(item.before_ends), tuple(item.region_sizes),
        item.rng_before, item.rng_after) for item in _history(domain))


def _actual(router):
    domain = _domain(router)
    n, d = router.neurons, router.idea_dim
    if any(type(value) is not int or value < 1 for value in (n, d)):
        raise UltraRouterGeometryError("router actual geometry is invalid")
    if (router.population.neurons != n or (router.synapses.pre_neurons, router.synapses.post_neurons) != (n, n)
            or router.input_projection.owner.matrix.shape != (n, d)
            or router.output_projection.owner.matrix.shape != (d, n)):
        raise UltraRouterGeometryError("router projections, recurrence and population do not share one actual geometry")
    neural._validate_activity(router, values=True); neural._validate_activity(router.population, values=True)
    ends = tuple(int(value) for value in router.region_ends.detach().cpu())
    history = _history(domain)
    if history and (history[-1].after, record_ends(history[-1])) != (n, ends):
        raise UltraRouterGeometryError("router actual population differs from its retained construction journal")
    return domain, history, n, d, ends


@contextmanager
def _locked(closure, memories):
    entries = {identity: (key, identity, lock) for key, identity, lock in neural._lock_entries(closure)}
    for owner in memories:
        entries[id(owner)] = ("z-control:" + owner.owner_id, id(owner), owner._lock)
    with ExitStack() as locks:
        for _key, _identity, lock in sorted(entries.values(), key=lambda item: item[:2]): locks.enter_context(lock)
        for domain in closure.domains: locks.enter_context(domain.registry_read())
        yield


@contextmanager
def _resident_memory_fence(owner):
    """Fresh private bridge replay precedes normal substrate paging."""
    with owner._learned_phase():
        activity = owner._activity()
        # Attention uses the already held original substrate source lock.
        if activity._busy: raise UltraRouterGeometryError("resident native memory activity is not quiescent")
        activity._busy = True
        try: yield
        finally: activity._busy = False


def _roots(domain, roots):
    root, modules = neural._roots(tuple(roots))
    closure = neural._inspect(root)
    if domain not in closure.domains:
        raise UltraRouterGeometryError("router geometry omitted its owning native domain")
    actual = {id(owner) for owner in (*closure.projections, *closure.recurrences, *closure.cortical)}
    expected = {id(owner) for source in closure.domains for owner in
        (*source.lifetime.owners, *source.lifetime.recurrence_owners, *source.lifetime.cortical_owners)}
    if actual != expected:
        raise UltraRouterGeometryError("router geometry requires the complete actual learned domain closure")
    return root, modules, closure


def _grow_owned_router(router, roots, add_neurons, *, region_sizes=None, cancelled=None, replay=None):
    """Internal complete-owner transaction; caller holds genuine topology leases.

    Used by the issued private-candidate adapter and verified constructor
    replay. It does not claim an in-place slow topology rollback protocol for
    an unrelated live caller or accept a `quiescent=True` shortcut.
    """
    domain, history, old_n, dimensions, old_ends = _actual(router)
    if (domain._boundary_thread != threading.get_ident() or not domain._execution_gate.owns("topology")
            or domain._execution_gate._writer_stack != ["topology"]):
        raise UltraRouterGeometryError("isolated router geometry needs its genuine non-nested exclusive topology boundary")
    if type(add_neurons) is not int or not 1 <= add_neurons <= (1 << 53) - 1 - old_n:
        raise UltraRouterGeometryError("router additions must be exact positive neurons")
    sizes = (add_neurons,) if region_sizes is None else tuple(region_sizes)
    if (not sizes or any(type(value) is not int or value < 1 for value in sizes) or sum(sizes) != add_neurons):
        raise UltraRouterGeometryError("appended router regions must cover every new neuron")
    if getattr(router.population, "_native_spike_observer", None) is not None:
        raise UltraRouterGeometryError("router geometry awaits the active spike/learning observer; no retained evidence was deleted")
    root, modules, closure = _roots(domain, roots)
    new_n, incoming, outgoing, recurrence = old_n + add_neurons, router.input_projection.owner, router.output_projection.owner, router.synapses
    if any(owner._epoch >= _MAX for owner in (incoming, outgoing, recurrence)) or domain._mutation_revision >= _MAX:
        raise UltraRouterGeometryError("router geometry publication epoch is exhausted")
    memories = tuple({id(owner): owner for source in closure.domains for owner in source.lifetime.substrate_owners}.values())
    memory_group = None
    paged_memories = tuple(owner for owner in memories if owner._paged_authority is not None)
    if paged_memories:
        from .ultra_substrate_mutation_group import UltraMemoryMutationGroup
        memory_group = UltraMemoryMutationGroup(paged_memories, domain.root.__dict__.get("_ultra_unused_geometry_path", "."))
    views = tuple(module for module in root.modules() if getattr(module, "owner", None) in (incoming, outgoing))
    if any(type(view) is not UltraPackedLinear for view in views):
        raise UltraRouterGeometryError("resized router projection has a non-linear alias requiring a different geometry adapter")
    _cancel(cancelled)
    with domain.stage() as ticket:
        with _locked(closure, memories), neural._fenced(closure) as capabilities, ExitStack() as scopes:
            if memory_group is not None: scopes.enter_context(memory_group.fence("router-geometry"))
            for owner in memories:
                if owner._paged_authority is None: scopes.enter_context(_resident_memory_fence(owner))
            if domain._device_adapter is not None: scopes.enter_context(domain._device_adapter.domain_activity())
            source = neural._signature(closure)
            memory_signatures = tuple(owner.generation_signature() for owner in memories)
            before = (domain._mutation_revision, domain._current()[1], domain.generator,
                domain.generator.get_state().numpy().tobytes(), _history_signature(domain))
            reserve = 131072 + (old_n + new_n) * 128 + (len(old_ends) + len(sizes)) * 256
            lease = domain.resources.acquire(reserve, "Ultra complete router geometry source, views and activity staging")
            stages, auxiliary_lease, registry_lease = [], None, None
            committed = False
            retired = []
            try:
                if replay is not None:
                    validate_record(replay)
                    if (replay.ordinal, replay.before, replay.after, replay.before_ends, replay.region_sizes) != (
                            len(history), old_n, new_n, old_ends, sizes):
                        raise UltraRouterGeometryError("router constructor replay has another exact geometry frontier")
                    ticket.generator.set_state(torch.frombuffer(bytearray(replay.rng_before), dtype=torch.uint8))
                rng_before = ticket.generator.get_state().numpy().tobytes()
                staged_in = prepare_projection_prefix(incoming, new_n, dimensions, capability=capabilities[id(incoming)],
                    generator=ticket.generator, initialize_new=True, cancelled=cancelled)
                stages.append(staged_in)
                staged_out = prepare_projection_prefix(outgoing, dimensions, new_n, capability=capabilities[id(outgoing)], cancelled=cancelled)
                stages.append(staged_out)
                staged_recurrence = prepare_recurrence_prefix(recurrence, new_n, new_n,
                    capability=capabilities[id(recurrence)], cancelled=cancelled)
                stages.append(staged_recurrence)
                record = RouterGeometryRecord(len(history), old_n, new_n, old_ends, sizes,
                    rng_before, ticket.generator.get_state().numpy().tobytes())
                validate_record(record)
                if replay is not None and replay != record:
                    raise UltraRouterGeometryError("router exact private initialization RNG disagrees with its construction journal")
                future_history = history + (record,)
                from .ultra_geometry_journal import append_event, history_reserve as geometry_reserve
                geometry_history = append_event(domain, "router", record, dimensions)
                auxiliary_size = 65536 + 8 * new_n + 8 * (len(old_ends) + len(sizes))
                auxiliary_lease = domain.resources.acquire(auxiliary_size, "Ultra resized native LIF and region activity lifetime")
                population_buffers = dict(router.population._buffers)
                for name in ("membrane", "spike_count"):
                    original = router.population._buffers[name]
                    value = torch.zeros(new_n, dtype=original.dtype, device=original.device)
                    value[:old_n].copy_(original)
                    population_buffers[name] = value
                router_buffers = dict(router._buffers)
                router_buffers["region_ends"] = torch.tensor(record_ends(record), dtype=torch.long, device=router.region_ends.device)
                # A replacement registry charge retains the immutable journal;
                # all authoritative object identities/aliases stay canonical.
                registry_size = (domain._registry_bytes + 32768 + sum(record_reserve(item) for item in future_history)
                    + geometry_reserve(geometry_history))
                registry_lease = domain.resources.acquire(registry_size, "Ultra atomic router geometry registry and journal")
                _cancel(cancelled)
                if (neural._signature(closure) != source
                        or tuple(owner.generation_signature() for owner in memories) != memory_signatures
                        or (domain._mutation_revision, domain._current()[1], domain.generator,
                            domain.generator.get_state().numpy().tobytes(), _history_signature(domain)) != before):
                    raise UltraRouterGeometryError("native source changed before atomic router geometry publication")
                changes = []
                def change(target, key, value): changes.append((target, key, key in target, target.get(key), value))
                for canonical, candidate in ((incoming, staged_in), (outgoing, staged_out), (recurrence, staged_recurrence)):
                    fields = _RECURRENT_FIELDS if canonical is recurrence else _SWAP_FIELDS + (
                        ("_credit_binding", "_bias_credit_binding", "_activity_dirty_page_limit") if canonical._paged_activity_state else ())
                    for field in fields:
                        old, new = canonical.__dict__[field], candidate.__dict__[field]
                        change(canonical.__dict__, field, new); change(candidate.__dict__, field, old)
                    change(canonical.__dict__, "_epoch", canonical._epoch + 1)
                for view in views:
                    change(view.__dict__, "in_features", dimensions if view.owner is incoming else new_n)
                    change(view.__dict__, "out_features", new_n if view.owner is incoming else dimensions)
                change(router.__dict__, "neurons", new_n)
                change(router.population.__dict__, "neurons", new_n)
                change(router.__dict__, "_buffers", router_buffers)
                change(router.population.__dict__, "_buffers", population_buffers)
                parent = domain.lifetime
                change(parent.__dict__, "_buffer_leases", parent._buffer_leases + (auxiliary_lease,))
                change(parent.__dict__, "_auxiliary_bytes", parent._auxiliary_bytes + auxiliary_size)
                old_registry = domain._registry_lease
                if old_registry is not None: retired.append((old_registry, None, domain._registry_bytes))
                change(domain.__dict__, "generator", ticket.generator)
                change(domain.__dict__, "_router_geometry_history", future_history)
                change(domain.__dict__, "_geometry_history", geometry_history)
                change(domain.__dict__, "_registry_lease", registry_lease)
                change(domain.__dict__, "_registry_bytes", registry_size)
                change(domain.__dict__, "_mutation_revision", domain._mutation_revision + 1)
                # All allocations, source callbacks and shape validation have
                # completed. These are only existing object/dictionary writes.
                try:
                    for target, key, _exists, _old, value in changes: target[key] = value
                except BaseException:
                    for target, key, existed, old, _value in reversed(changes):
                        if existed: target[key] = old
                        else: target.pop(key, None)
                    raise
                committed = ticket.committed = True
                auxiliary_lease = registry_lease = None
                return {"neuronsBefore": old_n, "neuronsAfter": new_n, "regionEnds": record_ends(record),
                    "ownerIdentitiesPreserved": True, "existingContactsPreserved": True,
                    "newOutputCoordinatesAreZero": True, "constructionRecord": encode_record(record)}
            except BaseException as error:
                prior = getattr(error, "retirement_owner", None)
                if type(prior) is _Retirement: retired.append((_GeometryRetirement((prior,)), prior, reserve))
                raise
            finally:
                pending = [*stages, *(value for value in (auxiliary_lease, registry_lease, lease) if value is not None)]
                if pending: retired.append((_GeometryRetirement(pending), (router_buffers, population_buffers) if committed else None, reserve))
                domain._retired.extend(retired)
                # Retire under the same peer fences. A late release refusal
                # retains the exact staged/old ownership and committed status.
                domain._cleanup(committed=committed)


def grow_private_router(custody, add_neurons, *, region_sizes=None, cancelled=None):
    from .ultra_evolution_custody import UltraEvolutionPrivateStage
    if type(custody) is not UltraEvolutionPrivateStage:
        raise UltraRouterGeometryError("evolution router growth needs issued private CompleteState custody")
    brain = custody.begin_mutation()
    from .architecture_migration import assert_architecture_quiescent
    assert_architecture_quiescent(brain)
    router, domain = brain.router, _domain(brain.router)
    roots = tuple(brain._trainable_modules())
    from .ultra_connected_ownership import composite_domain
    ownership = composite_domain(brain.decoder)
    boundary = ownership if ownership is not None else domain
    with boundary.quiescent_growth(cancelled=cancelled):
        result = _grow_owned_router(router, roots, add_neurons, region_sizes=region_sizes, cancelled=cancelled)
    custody.validate()
    # Names are operational references to unchanged canonical owners. A budget
    # refusal after publication pauses the candidate; it does not repeat grow.
    brain.core_pager.refresh_budget(force=True)
    return result


def capture_router_geometry(brain):
    """Closed actual geometry under the real complete snapshot writer."""
    router = brain.router
    domain, history = _domain(router), _history(_domain(router))
    if not (domain._execution_gate.owns("snapshot") or domain._execution_gate.owns("slow")):
        raise UltraRouterGeometryError("router geometry capture needs the actual complete snapshot/slow boundary")
    if not history:
        # Untouched saves (including MPS) need no new device readback. The
        # existing joint native adapter owns/validates actual activity bytes.
        if (router.neurons != brain.config.router_neurons or router.population.neurons != router.neurons
                or (router.synapses.pre_neurons, router.synapses.post_neurons) != (router.neurons, router.neurons)
                or router.input_projection.owner.matrix.shape != (router.neurons, router.idea_dim)
                or router.output_projection.owner.matrix.shape != (router.idea_dim, router.neurons)):
            raise UltraRouterGeometryError("actual router geometry changed without its construction journal")
        return None
    domain, history, neurons, _dimensions, ends = _actual(router)
    before = router_geometry_signature(brain)
    size = 32768 + sum(record_reserve(item) for item in history) * 4
    lease = domain.resources.acquire(size, "Ultra closed actual router geometry journal capture")
    try:
        result = {"format": FORMAT, "version": VERSION, "domainOwner": domain.lifetime._receipt["owner"],
            "targetPaths": list(_paths(domain, router)), "inputOwnerId": router.input_projection.owner.owner_id,
            "outputOwnerId": router.output_projection.owner.owner_id, "recurrenceOwnerId": router.synapses.owner_id,
            "baseNeurons": history[0].before, "baseRegionEnds": list(history[0].before_ends),
            "neurons": neurons, "regionEnds": list(ends), "records": [encode_record(item) for item in history]}
        validate_router_geometry(result, initial_neurons=brain.config.router_neurons)
        if router_geometry_signature(brain) != before:
            raise UltraRouterGeometryError("actual router geometry changed during its closed journal admission")
        return result
    finally:
        domain._retired.append((lease, None, size))
        domain._cleanup(committed=False)


def router_geometry_signature(brain):
    """No resource callback; suitable for final complete-parent source CAS."""
    router, domain = brain.router, _domain(brain.router)
    return (id(router), id(router.population), router.neurons, router.population.neurons,
        tuple((name, id(value), value._version) for name, value in router._buffers.items()),
        tuple((name, id(value), value._version) for name, value in router.population._buffers.items()),
        _paths(domain, router), _history_signature(domain),
        router.input_projection.owner.generation_signature(), router.output_projection.owner.generation_signature(),
        router.synapses.generation_signature())


def restore_router_geometry(brain, value, *, restore_plan):
    """Constructor-only shape replay before any learned neural bytes restore."""
    if value is None: return {"routerGeometryEntriesRestored": 0}
    validate_router_geometry(value, initial_neurons=brain.config.router_neurons)
    domain = _domain(brain.router)
    # The loader owns this method and validates its exact private plan class,
    # host/root/thread/capability, never a public boolean unpublished claim.
    from .ultra_private_restore import UltraCompleteRestorePlan
    from .ultra_connected_restore import UltraConnectedRestorePlan
    require = getattr(restore_plan, "require_router_geometry_restore", None)
    if type(restore_plan) not in (UltraCompleteRestorePlan, UltraConnectedRestorePlan) or not callable(require):
        raise UltraRouterGeometryError("router reconstruction needs its exact native complete restore plan")
    require(brain, domain)
    if (_history(domain) or value["domainOwner"] != domain.lifetime._receipt["owner"]
            or tuple(value["targetPaths"]) != _paths(domain, brain.router)
            or (value["inputOwnerId"], value["outputOwnerId"], value["recurrenceOwnerId"]) != (
                brain.router.input_projection.owner.owner_id, brain.router.output_projection.owner.owner_id, brain.router.synapses.owner_id)
            or tuple(int(part) for part in brain.router.region_ends) != tuple(value["baseRegionEnds"])):
        raise UltraRouterGeometryError("router geometry replay has another actual fresh owner closure")
    records = tuple(decode_record(item) for item in value["records"])
    roots = tuple(brain._trainable_modules())
    from .ultra_connected_ownership import composite_domain
    boundary = composite_domain(brain.decoder) or domain
    with boundary.quiescent_growth():
        for record in records:
            require(brain, domain)
            _grow_owned_router(brain.router, roots, record.after - record.before,
                region_sizes=record.region_sizes, replay=record)
    require(brain, domain)
    if router_geometry_signature(brain)[2] != value["neurons"]:
        raise UltraRouterGeometryError("router replay did not reach its exact saved geometry")
    return {"routerGeometryEntriesRestored": len(records), "learnedNeuralStateRestored": False,
        "sourceLearningReplayed": False, "originalDescriptorPreserved": True}


__all__ = ["UltraRouterGeometryError", "grow_private_router", "capture_router_geometry",
    "restore_router_geometry", "router_geometry_signature"]
